"""Late-delivery analysis and leakage-aware Spark MLlib classifiers."""

from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from pyspark.ml import Pipeline
from pyspark.ml.classification import (
    LogisticRegression,
    RandomForestClassifier,
)
from pyspark.ml.evaluation import (
    BinaryClassificationEvaluator,
    MulticlassClassificationEvaluator,
)
from pyspark.ml.feature import OneHotEncoder, StringIndexer, VectorAssembler
from pyspark.ml.pipeline import PipelineModel
from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from scipy.stats import t as student_t

NUMERIC_FEATURES = (
    "customer_seller_distance_km",
    "freight_value",
    "total_product_weight_g",
    "total_product_volume_cm3",
    "item_count",
    "purchase_month",
    "purchase_weekday",
    "same_state",
    "estimated_delivery_days",
)
CATEGORICAL_FEATURES = ("customer_state", "seller_state", "product_category")


@dataclass(frozen=True)
class DeliveryAnalysis:
    """Aggregated delivery results and model-ready delivered-order features."""

    features: DataFrame
    rate_by_dimension: dict[str, DataFrame]
    review_comparison: DataFrame
    late_rate_pct: float
    review_test: dict[str, float]


@dataclass(frozen=True)
class DeliveryModelResult:
    """Fitted baseline and ensemble models with held-out diagnostics."""

    models: dict[str, PipelineModel]
    metrics: DataFrame
    feature_importance: DataFrame
    split_month: datetime


def build_delivery_features(order_fact: DataFrame) -> DataFrame:
    """Label delivered orders and derive features available at purchase time."""
    required = {
        "order_status",
        "order_purchase_timestamp",
        "order_delivered_customer_date",
        "order_estimated_delivery_date",
        "customer_state",
        "seller_state",
        "customer_latitude",
        "customer_longitude",
        "seller_latitude",
        "seller_longitude",
        "freight_value",
        "total_product_weight_g",
        "total_product_volume_cm3",
        "item_count",
        "product_category",
    }
    missing = required.difference(order_fact.columns)
    if missing:
        raise ValueError(
            f"Order fact is missing delivery fields: {', '.join(sorted(missing))}"
        )

    latitude_delta = F.radians(
        F.col("seller_latitude") - F.col("customer_latitude")
    )
    longitude_delta = F.radians(
        F.col("seller_longitude") - F.col("customer_longitude")
    )
    haversine = (
        F.pow(F.sin(latitude_delta / 2), 2)
        + F.cos(F.radians("customer_latitude"))
        * F.cos(F.radians("seller_latitude"))
        * F.pow(F.sin(longitude_delta / 2), 2)
    )
    distance = F.lit(6371.0) * 2 * F.asin(F.sqrt(F.least(F.lit(1.0), haversine)))
    labeled = order_fact.filter(
        (F.col("order_status") == "delivered")
        & F.col("order_delivered_customer_date").isNotNull()
        & F.col("order_estimated_delivery_date").isNotNull()
        & F.col("order_purchase_timestamp").isNotNull()
    )
    return (
        labeled.withColumn(
            "late",
            (
                F.col("order_delivered_customer_date")
                > F.col("order_estimated_delivery_date")
            ).cast("int"),
        )
        .withColumn(
            "customer_seller_distance_km",
            F.when(
                F.col("customer_latitude").isNotNull()
                & F.col("customer_longitude").isNotNull()
                & F.col("seller_latitude").isNotNull()
                & F.col("seller_longitude").isNotNull(),
                distance,
            ),
        )
        .withColumn("purchase_month", F.month("order_purchase_timestamp"))
        .withColumn("purchase_weekday", F.dayofweek("order_purchase_timestamp"))
        .withColumn(
            "same_state",
            F.when(
                F.col("customer_state").isNull() | F.col("seller_state").isNull(),
                F.lit(0.0),
            )
            .when(F.col("customer_state") == F.col("seller_state"), F.lit(1.0))
            .otherwise(F.lit(0.0)),
        )
        .withColumn(
            "estimated_delivery_days",
            F.datediff(
                F.to_date("order_estimated_delivery_date"),
                F.to_date("order_purchase_timestamp"),
            ),
        )
        .withColumn(
            "freight_bucket",
            F.when(F.col("freight_value").isNull(), "Unknown")
            .when(F.col("freight_value") < 10, "Under 10")
            .when(F.col("freight_value") < 20, "10 to under 20")
            .when(F.col("freight_value") < 40, "20 to under 40")
            .otherwise("40 or more"),
        )
        .withColumn(
            "purchase_month_label",
            F.date_format("order_purchase_timestamp", "yyyy-MM"),
        )
        .withColumn(
            "customer_seller_distance_km",
            F.coalesce(F.col("customer_seller_distance_km"), F.lit(-1.0)),
        )
        .withColumn("freight_value", F.coalesce(F.col("freight_value"), F.lit(0.0)))
        .withColumn(
            "total_product_weight_g",
            F.coalesce(F.col("total_product_weight_g"), F.lit(0.0)),
        )
        .withColumn(
            "total_product_volume_cm3",
            F.coalesce(F.col("total_product_volume_cm3"), F.lit(0.0)),
        )
        .withColumn("item_count", F.coalesce(F.col("item_count"), F.lit(0)))
        .withColumn(
            "product_category", F.coalesce(F.col("product_category"), F.lit("Unknown"))
        )
        .withColumn("customer_state", F.coalesce(F.col("customer_state"), F.lit("Unknown")))
        .withColumn("seller_state", F.coalesce(F.col("seller_state"), F.lit("Unknown")))
    )


def _rate_by_dimension(features: DataFrame, column_name: str) -> DataFrame:
    """Calculate order counts and late percentages for one dimension."""
    return (
        features.withColumn(
            column_name,
            F.coalesce(F.col(column_name).cast("string"), F.lit("Unknown")),
        )
        .groupBy(column_name)
        .agg(
            F.count("*").alias("order_count"),
            F.sum("late").alias("late_orders"),
            F.round(F.avg("late") * 100.0, 2).alias("late_rate_pct"),
        )
        .orderBy(F.col("late_rate_pct").desc(), F.col("order_count").desc())
    )


def _review_test(features: DataFrame) -> tuple[DataFrame, dict[str, float]]:
    """Compare review scores and calculate a Welch t-test and confidence interval."""
    if "review_score" not in features.columns:
        raise ValueError("Delivery features are missing review_score")
    review_data = features.filter(F.col("review_score").isNotNull())
    grouped = review_data.groupBy("late").agg(
        F.count("review_score").alias("sample_size"),
        F.avg("review_score").alias("mean_review_score"),
        F.var_samp("review_score").alias("sample_variance"),
    )
    stats_by_late = {int(row["late"]): row for row in grouped.collect()}
    if 0 not in stats_by_late or 1 not in stats_by_late:
        raise ValueError("Both late and on-time orders with review scores are required")
    on_time = stats_by_late[0]
    late = stats_by_late[1]
    n_on_time = int(on_time["sample_size"])
    n_late = int(late["sample_size"])
    if n_on_time < 2 or n_late < 2:
        raise ValueError("At least two reviews in each delivery class are required")
    var_on_time = float(on_time["sample_variance"] or 0.0)
    var_late = float(late["sample_variance"] or 0.0)
    mean_on_time = float(on_time["mean_review_score"])
    mean_late = float(late["mean_review_score"])
    standard_error_squared = var_on_time / n_on_time + var_late / n_late
    if standard_error_squared == 0:
        raise ValueError("Review score variance is zero; a t-test is not defined")
    degrees_freedom = standard_error_squared**2 / (
        (var_on_time / n_on_time) ** 2 / (n_on_time - 1)
        + (var_late / n_late) ** 2 / (n_late - 1)
    )
    standard_error = math.sqrt(standard_error_squared)
    difference = mean_late - mean_on_time
    critical_value = float(student_t.ppf(0.975, degrees_freedom))
    ci_margin = critical_value * standard_error
    from scipy.stats import ttest_ind_from_stats

    test_result = ttest_ind_from_stats(
        mean1=mean_late,
        std1=math.sqrt(var_late),
        nobs1=n_late,
        mean2=mean_on_time,
        std2=math.sqrt(var_on_time),
        nobs2=n_on_time,
        equal_var=False,
    )
    results = {
        "late_mean": mean_late,
        "on_time_mean": mean_on_time,
        "mean_difference_late_minus_on_time": difference,
        "difference_ci_95_low": difference - ci_margin,
        "difference_ci_95_high": difference + ci_margin,
        "welch_t_statistic": float(test_result.statistic),
        "welch_p_value": float(test_result.pvalue),
        "late_sample_size": float(n_late),
        "on_time_sample_size": float(n_on_time),
    }
    return grouped.orderBy("late"), results


def analyze_deliveries(order_fact: DataFrame) -> DeliveryAnalysis:
    """Compute overall and dimensional late rates plus review-score impact."""
    features = build_delivery_features(order_fact)
    if not features.limit(1).count():
        raise ValueError("No delivered orders with valid delivery dates are available")
    late_rate_pct = float(features.agg(F.avg("late") * 100).first()[0])
    rate_dimensions = {
        "customer_state": _rate_by_dimension(features, "customer_state"),
        "seller_state": _rate_by_dimension(features, "seller_state"),
        "product_category": _rate_by_dimension(features, "product_category"),
        "month": _rate_by_dimension(features, "purchase_month_label"),
        "freight_bucket": _rate_by_dimension(features, "freight_bucket"),
    }
    review_comparison, review_test = _review_test(features)
    return DeliveryAnalysis(
        features=features,
        rate_by_dimension=rate_dimensions,
        review_comparison=review_comparison,
        late_rate_pct=late_rate_pct,
        review_test=review_test,
    )


def _feature_names(dataframe: DataFrame) -> list[str]:
    """Read assembled vector feature names from Spark ML metadata."""
    attributes = dataframe.schema["features"].metadata.get("ml_attr", {}).get(
        "attrs", {}
    )
    flattened = [
        attribute
        for attribute_group in attributes.values()
        for attribute in attribute_group
    ]
    return [
        str(attribute.get("name", f"feature_{attribute['idx']}"))
        for attribute in sorted(flattened, key=lambda value: value["idx"])
    ]


def _pipeline(model: Any) -> Pipeline:
    """Create preprocessing and classifier stages for a delivery model."""
    indexers = [
        StringIndexer(
            inputCol=column_name,
            outputCol=f"{column_name}_index",
            handleInvalid="keep",
        )
        for column_name in CATEGORICAL_FEATURES
    ]
    encoder = OneHotEncoder(
        inputCols=[f"{name}_index" for name in CATEGORICAL_FEATURES],
        outputCols=[f"{name}_encoded" for name in CATEGORICAL_FEATURES],
        handleInvalid="keep",
    )
    assembler = VectorAssembler(
        inputCols=[
            *NUMERIC_FEATURES,
            *(f"{name}_encoded" for name in CATEGORICAL_FEATURES),
        ],
        outputCol="features",
        handleInvalid="error",
    )
    return Pipeline(stages=[*indexers, encoder, assembler, model])


def train_late_delivery_models(
    features: DataFrame, test_fraction: float = 0.2
) -> DeliveryModelResult:
    """Train weighted logistic and random-forest models with a monthly time split."""
    if not 0 < test_fraction < 0.5:
        raise ValueError("test_fraction must be greater than 0 and less than 0.5")
    required = {
        "order_purchase_timestamp",
        "late",
        *NUMERIC_FEATURES,
        *CATEGORICAL_FEATURES,
    }
    missing = required.difference(features.columns)
    if missing:
        raise ValueError(f"Delivery features missing model fields: {', '.join(sorted(missing))}")
    months = [
        row["split_month"]
        for row in features.select(
            F.date_trunc("month", "order_purchase_timestamp").alias("split_month")
        )
        .distinct()
        .orderBy("split_month")
        .collect()
    ]
    if len(months) < 2:
        raise ValueError("At least two purchase months are required for a time split")
    split_index = max(1, min(len(months) - 1, math.floor(len(months) * (1 - test_fraction))))
    split_month = months[split_index]
    train = features.filter(
        F.date_trunc("month", "order_purchase_timestamp") < F.lit(split_month)
    ).cache()
    test = features.filter(
        F.date_trunc("month", "order_purchase_timestamp") >= F.lit(split_month)
    ).cache()
    models: dict[str, PipelineModel] = {}
    metric_rows: list[dict[str, float | str]] = []
    feature_importance: DataFrame | None = None
    try:
        train_counts = {
            int(row["late"]): int(row["count"])
            for row in train.groupBy("late").count().collect()
        }
        if len(train_counts) != 2 or not train_counts[0] or not train_counts[1]:
            raise ValueError("The training period must contain both delivery classes")
        test_counts = {
            int(row["late"]): int(row["count"])
            for row in test.groupBy("late").count().collect()
        }
        if len(test_counts) != 2:
            raise ValueError(
                "The test period must contain both delivery classes to score PR-AUC"
            )
        negative_count = train_counts[0]
        positive_count = train_counts[1]
        weighted_train = train.withColumn(
            "class_weight",
            F.when(
                F.col("late") == 1,
                F.lit(negative_count / positive_count),
            ).otherwise(F.lit(positive_count / negative_count)),
        )
        classifiers = {
            "logistic_regression": LogisticRegression(
                labelCol="late",
                featuresCol="features",
                weightCol="class_weight",
                maxIter=50,
                regParam=0.01,
            ),
            "random_forest": RandomForestClassifier(
                labelCol="late",
                featuresCol="features",
                weightCol="class_weight",
                numTrees=80,
                maxDepth=8,
                seed=42,
            ),
        }
        pr_evaluator = BinaryClassificationEvaluator(
            labelCol="late", rawPredictionCol="rawPrediction", metricName="areaUnderPR"
        )
        for model_name, classifier in classifiers.items():
            fitted = _pipeline(classifier).fit(weighted_train)
            models[model_name] = fitted
            predictions = fitted.transform(test)
            precision = MulticlassClassificationEvaluator(
                labelCol="late",
                predictionCol="prediction",
                metricName="precisionByLabel",
                metricLabel=1.0,
            ).evaluate(predictions)
            recall = MulticlassClassificationEvaluator(
                labelCol="late",
                predictionCol="prediction",
                metricName="recallByLabel",
                metricLabel=1.0,
            ).evaluate(predictions)
            f1 = MulticlassClassificationEvaluator(
                labelCol="late",
                predictionCol="prediction",
                metricName="fMeasureByLabel",
                metricLabel=1.0,
            ).evaluate(predictions)
            metric_rows.append(
                {
                    "model": model_name,
                    "precision": float(precision),
                    "recall": float(recall),
                    "f1": float(f1),
                    "pr_auc": float(pr_evaluator.evaluate(predictions)),
                    "train_rows": float(sum(train_counts.values())),
                    "test_rows": float(sum(test_counts.values())),
                }
            )
            if model_name == "random_forest":
                classifier_model = fitted.stages[-1]
                names = _feature_names(predictions)
                importances = classifier_model.featureImportances.toArray().tolist()
                importance_rows = [
                    (names[index] if index < len(names) else f"feature_{index}", float(value))
                    for index, value in enumerate(importances)
                ]
                importance_schema = ["feature", "importance"]
                feature_importance = features.sparkSession.createDataFrame(
                    importance_rows, importance_schema
                ).orderBy(F.col("importance").desc())
        if feature_importance is None:
            raise RuntimeError("Random forest feature importance was not produced")
        metrics = features.sparkSession.createDataFrame(metric_rows).orderBy("model")
        return DeliveryModelResult(
            models=models,
            metrics=metrics,
            feature_importance=feature_importance,
            split_month=split_month.replace(tzinfo=timezone.utc),
        )
    finally:
        train.unpersist()
        test.unpersist()
