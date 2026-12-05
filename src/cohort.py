"""Monthly customer cohort retention calculations."""

from __future__ import annotations

from dataclasses import dataclass

from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.window import Window


@dataclass(frozen=True)
class CohortAnalysis:
    """Aggregated cohort retention results and the overall repeat rate."""

    matrix: DataFrame
    monthly_retention: DataFrame
    repeat_purchase_rate: float
    customer_count: int


def compute_cohort_retention(
    order_fact: DataFrame, max_months: int = 12
) -> CohortAnalysis:
    """Compute cohort month retention and customer-level repeat purchase rate."""
    required = {
        "customer_unique_id",
        "order_id",
        "order_purchase_timestamp",
    }
    missing = required.difference(order_fact.columns)
    if missing:
        raise ValueError(f"Order fact is missing cohort fields: {', '.join(sorted(missing))}")
    if max_months < 1:
        raise ValueError("max_months must be at least 1")

    customer_orders = (
        order_fact.filter(
            F.col("customer_unique_id").isNotNull()
            & F.col("order_id").isNotNull()
            & F.col("order_purchase_timestamp").isNotNull()
        )
        .select(
            "customer_unique_id",
            "order_id",
            F.trunc("order_purchase_timestamp", "month").alias("order_month"),
        )
        .distinct()
    )
    if not customer_orders.limit(1).count():
        raise ValueError("No valid customer purchase records are available for cohorts")

    cohort_window = Window.partitionBy("customer_unique_id")
    cohort_orders = customer_orders.withColumn(
        "cohort_month", F.min("order_month").over(cohort_window)
    )
    monthly_customers = (
        cohort_orders.select(
            "customer_unique_id",
            "cohort_month",
            "order_month",
            (
                (F.year("order_month") - F.year("cohort_month")) * 12
                + F.month("order_month")
                - F.month("cohort_month")
            ).alias("month_number"),
        )
        .distinct()
        .filter(F.col("month_number").between(0, max_months))
    )
    cohort_sizes = cohort_orders.groupBy("cohort_month").agg(
        F.countDistinct("customer_unique_id").alias("cohort_size")
    )
    monthly_retention = (
        monthly_customers.groupBy("cohort_month", "month_number")
        .agg(F.countDistinct("customer_unique_id").alias("retained_customers"))
        .join(cohort_sizes, "cohort_month")
        .withColumn(
            "retention_pct",
            F.round(
                F.col("retained_customers") / F.col("cohort_size") * F.lit(100.0), 2
            ),
        )
    )
    matrix_expressions = [
        F.max(
            F.when(F.col("month_number") == month_number, F.col("retention_pct"))
        ).alias(f"month_{month_number}")
        for month_number in range(1, max_months + 1)
    ]
    matrix = cohort_sizes.join(
        monthly_retention.groupBy("cohort_month").agg(*matrix_expressions),
        "cohort_month",
    ).orderBy("cohort_month")

    customer_frequency = cohort_orders.groupBy("customer_unique_id").agg(
        F.countDistinct("order_id").alias("order_count")
    )
    totals = customer_frequency.agg(
        F.count("*").alias("customer_count"),
        F.sum(F.when(F.col("order_count") > 1, 1).otherwise(0)).alias("repeat_count"),
    ).first()
    customer_count = int(totals["customer_count"])
    repeat_count = int(totals["repeat_count"] or 0)
    return CohortAnalysis(
        matrix=matrix,
        monthly_retention=monthly_retention,
        repeat_purchase_rate=repeat_count / customer_count * 100.0,
        customer_count=customer_count,
    )
