"""Tests for source table cleaning rules."""

from pyspark.sql import Row
from pyspark.sql import SparkSession
from pyspark.sql.types import StringType, StructField, StructType

from src.clean import clean_tables, delivered_orders


def test_clean_tables_deduplicates_and_preserves_unique_customer_bridge(
    spark: SparkSession,
) -> None:
    """Drop duplicate records while keeping each order-level customer link."""
    customer_schema = StructType(
        [
            StructField("customer_id", StringType(), True),
            StructField("customer_unique_id", StringType(), True),
            StructField("customer_city", StringType(), True),
        ]
    )
    customers = spark.createDataFrame(
        [
            Row("order-customer-1", "person-1", "Recife"),
            Row("order-customer-1", "person-1", "Recife"),
            Row("order-customer-2", "person-1", "Recife"),
            Row(None, "person-invalid", "Recife"),
        ],
        schema=customer_schema,
    )

    cleaned = clean_tables({"customers": customers})

    assert cleaned["customers"].count() == 2
    assert cleaned["unique_customers"].count() == 1
    assert cleaned["unique_customers"].first()["customer_unique_id"] == "person-1"


def test_clean_tables_parses_approved_at_timestamp(spark: SparkSession) -> None:
    """Parse timestamp columns whose source names end in the suffix _at."""
    orders = spark.createDataFrame(
        [("order-1", "customer-1", "delivered", "2018-01-02 03:04:05")],
        ["order_id", "customer_id", "order_status", "order_approved_at"],
    )

    cleaned = clean_tables({"orders": orders})["orders"]

    assert cleaned.schema["order_approved_at"].dataType.typeName() == "timestamp"
    assert cleaned.first()["order_approved_at"].year == 2018


def test_delivered_orders_excludes_non_delivered_statuses(spark: SparkSession) -> None:
    """Limit the delivery-analysis input to delivered orders."""
    orders = spark.createDataFrame(
        [
            ("delivered-1", "delivered"),
            ("cancelled-1", "canceled"),
        ],
        ["order_id", "order_status"],
    )

    result = delivered_orders(orders)

    assert [row["order_id"] for row in result.collect()] == ["delivered-1"]
