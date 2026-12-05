"""Spark-native recency, frequency, monetary scoring and segmentation."""

from __future__ import annotations

from pyspark.sql import DataFrame
from pyspark.sql import functions as F
from pyspark.sql.window import Window


def score_rfm(order_fact: DataFrame) -> DataFrame:
    """Calculate RFM values and deterministic 1-to-5 scores per customer."""
    required = {
        "customer_unique_id",
        "order_id",
        "order_purchase_timestamp",
        "payment_value",
    }
    missing = required.difference(order_fact.columns)
    if missing:
        raise ValueError(f"Order fact is missing RFM fields: {', '.join(sorted(missing))}")
    valid_orders = order_fact.filter(
        F.col("customer_unique_id").isNotNull()
        & F.col("order_id").isNotNull()
        & F.col("order_purchase_timestamp").isNotNull()
    )
    max_purchase = valid_orders.agg(F.max("order_purchase_timestamp")).first()[0]
    if max_purchase is None:
        raise ValueError("No purchase timestamps are available for RFM scoring")

    rfm = (
        valid_orders.groupBy("customer_unique_id")
        .agg(
            F.datediff(
                F.to_date(F.lit(max_purchase)),
                F.to_date(F.max("order_purchase_timestamp")),
            ).alias("recency_days"),
            F.countDistinct("order_id").alias("frequency"),
            F.sum(F.coalesce(F.col("payment_value"), F.lit(0.0))).alias("monetary"),
        )
    )
    if not rfm.limit(1).count():
        raise ValueError("No customer records are available for RFM scoring")
    recency_window = Window.orderBy(
        F.col("recency_days").asc(), F.col("customer_unique_id").asc()
    )
    frequency_window = Window.orderBy(
        F.col("frequency").desc(), F.col("customer_unique_id").asc()
    )
    monetary_window = Window.orderBy(
        F.col("monetary").desc_nulls_last(), F.col("customer_unique_id").asc()
    )
    scored = (
        rfm.withColumn("_recency_tile", F.ntile(5).over(recency_window))
        .withColumn("_frequency_tile", F.ntile(5).over(frequency_window))
        .withColumn("_monetary_tile", F.ntile(5).over(monetary_window))
        .withColumn("r_score", (F.lit(6) - F.col("_recency_tile")).cast("int"))
        .withColumn("f_score", (F.lit(6) - F.col("_frequency_tile")).cast("int"))
        .withColumn("m_score", (F.lit(6) - F.col("_monetary_tile")).cast("int"))
        .drop("_recency_tile", "_frequency_tile", "_monetary_tile")
    )
    return scored.withColumn(
        "segment",
        F.when(
            (F.col("r_score") >= 4)
            & (F.col("f_score") >= 4)
            & (F.col("m_score") >= 4),
            "Champions",
        )
        .when((F.col("r_score") <= 2) & (F.col("f_score") >= 4), "Can't Lose")
        .when(F.col("f_score") >= 4, "Loyal")
        .when((F.col("r_score") <= 2) & (F.col("f_score") >= 2), "At Risk")
        .when((F.col("r_score") >= 4) & (F.col("f_score") >= 2), "Potential Loyalists")
        .when((F.col("r_score") >= 4) & (F.col("f_score") == 1), "New Customers")
        .when((F.col("r_score") == 3) & (F.col("f_score") <= 2), "Promising")
        .when((F.col("r_score") <= 2) & (F.col("f_score") <= 1), "Hibernating")
        .otherwise("Needs Attention"),
    )


def summarize_segments(scored_customers: DataFrame) -> DataFrame:
    """Summarize segment customer counts, revenue, and revenue share."""
    segment_totals = scored_customers.groupBy("segment").agg(
        F.countDistinct("customer_unique_id").alias("customer_count"),
        F.sum("monetary").alias("revenue"),
    )
    total_revenue = F.sum("revenue").over(Window.partitionBy())
    return (
        segment_totals.withColumn("total_revenue", total_revenue)
        .withColumn(
            "revenue_share_pct",
            F.when(
                F.col("total_revenue") != 0,
                F.round(F.col("revenue") / F.col("total_revenue") * 100.0, 2),
            ).otherwise(F.lit(0.0)),
        )
        .drop("total_revenue")
        .orderBy(F.col("revenue").desc_nulls_last())
    )
