"""Explicit-schema ingestion for the nine Olist CSV source tables."""

from __future__ import annotations

import logging
from collections.abc import Mapping

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql.functions import month, to_timestamp, year
from pyspark.sql.types import (
    DoubleType,
    IntegerType,
    StringType,
    StructField,
    StructType,
)

from src.config import PROCESSED_DATA_DIR, RAW_DATA_DIR, join_data_path

LOGGER = logging.getLogger(__name__)

CSV_FILES: Mapping[str, str] = {
    "customers": "olist_customers_dataset.csv",
    "geolocation": "olist_geolocation_dataset.csv",
    "order_items": "olist_order_items_dataset.csv",
    "order_payments": "olist_order_payments_dataset.csv",
    "order_reviews": "olist_order_reviews_dataset.csv",
    "orders": "olist_orders_dataset.csv",
    "products": "olist_products_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
    "category_translation": "product_category_name_translation.csv",
}

TABLE_SCHEMAS: Mapping[str, StructType] = {
    "customers": StructType(
        [
            StructField("customer_id", StringType(), True),
            StructField("customer_unique_id", StringType(), True),
            StructField("customer_zip_code_prefix", IntegerType(), True),
            StructField("customer_city", StringType(), True),
            StructField("customer_state", StringType(), True),
        ]
    ),
    "geolocation": StructType(
        [
            StructField("geolocation_zip_code_prefix", IntegerType(), True),
            StructField("geolocation_lat", DoubleType(), True),
            StructField("geolocation_lng", DoubleType(), True),
            StructField("geolocation_city", StringType(), True),
            StructField("geolocation_state", StringType(), True),
        ]
    ),
    "order_items": StructType(
        [
            StructField("order_id", StringType(), True),
            StructField("order_item_id", IntegerType(), True),
            StructField("product_id", StringType(), True),
            StructField("seller_id", StringType(), True),
            StructField("shipping_limit_date", StringType(), True),
            StructField("price", DoubleType(), True),
            StructField("freight_value", DoubleType(), True),
        ]
    ),
    "order_payments": StructType(
        [
            StructField("order_id", StringType(), True),
            StructField("payment_sequential", IntegerType(), True),
            StructField("payment_type", StringType(), True),
            StructField("payment_installments", IntegerType(), True),
            StructField("payment_value", DoubleType(), True),
        ]
    ),
    "order_reviews": StructType(
        [
            StructField("review_id", StringType(), True),
            StructField("order_id", StringType(), True),
            StructField("review_score", IntegerType(), True),
            StructField("review_comment_title", StringType(), True),
            StructField("review_comment_message", StringType(), True),
            StructField("review_creation_date", StringType(), True),
            StructField("review_answer_timestamp", StringType(), True),
        ]
    ),
    "orders": StructType(
        [
            StructField("order_id", StringType(), True),
            StructField("customer_id", StringType(), True),
            StructField("order_status", StringType(), True),
            StructField("order_purchase_timestamp", StringType(), True),
            StructField("order_approved_at", StringType(), True),
            StructField("order_delivered_carrier_date", StringType(), True),
            StructField("order_delivered_customer_date", StringType(), True),
            StructField("order_estimated_delivery_date", StringType(), True),
        ]
    ),
    "products": StructType(
        [
            StructField("product_id", StringType(), True),
            StructField("product_category_name", StringType(), True),
            StructField("product_name_length", IntegerType(), True),
            StructField("product_description_length", IntegerType(), True),
            StructField("product_photos_qty", IntegerType(), True),
            StructField("product_weight_g", DoubleType(), True),
            StructField("product_length_cm", DoubleType(), True),
            StructField("product_height_cm", DoubleType(), True),
            StructField("product_width_cm", DoubleType(), True),
        ]
    ),
    "sellers": StructType(
        [
            StructField("seller_id", StringType(), True),
            StructField("seller_zip_code_prefix", IntegerType(), True),
            StructField("seller_city", StringType(), True),
            StructField("seller_state", StringType(), True),
        ]
    ),
    "category_translation": StructType(
        [
            StructField("product_category_name", StringType(), True),
            StructField("product_category_name_english", StringType(), True),
        ]
    ),
}

PARTITION_COLUMNS: Mapping[str, tuple[str, ...]] = {
    "orders": ("purchase_year", "purchase_month"),
    "geolocation": ("geolocation_state",),
}


def read_csv_tables(
    spark: SparkSession, raw_dir: str = RAW_DATA_DIR
) -> dict[str, DataFrame]:
    """Read each Olist CSV with its declared schema and no inference."""
    tables: dict[str, DataFrame] = {}
    for table_name, filename in CSV_FILES.items():
        path = join_data_path(raw_dir, filename)
        tables[table_name] = (
            spark.read.option("header", True)
            .option("mode", "PERMISSIVE")
            .option("enforceSchema", True)
            .schema(TABLE_SCHEMAS[table_name])
            .csv(path)
        )
    return tables


def write_parquet_tables(
    tables: Mapping[str, DataFrame], output_dir: str = PROCESSED_DATA_DIR
) -> dict[str, int]:
    """Write ingested tables to Parquet and return logged row counts."""
    row_counts: dict[str, int] = {}
    for table_name, dataframe in tables.items():
        row_count = dataframe.count()
        write_frame = dataframe
        partition_columns = PARTITION_COLUMNS.get(table_name, ())
        if table_name == "orders":
            write_frame = (
                dataframe.withColumn(
                    "purchase_year", year(to_timestamp("order_purchase_timestamp"))
                )
                .withColumn(
                    "purchase_month", month(to_timestamp("order_purchase_timestamp"))
                )
            )
        destination = join_data_path(output_dir, table_name)
        writer = write_frame.write.mode("overwrite")
        if partition_columns:
            writer = writer.partitionBy(*partition_columns)
        writer.parquet(destination)
        row_counts[table_name] = row_count
        LOGGER.info("Ingested %s rows from %s", row_count, table_name)
    return row_counts


def ingest_all(
    spark: SparkSession,
    raw_dir: str = RAW_DATA_DIR,
    output_dir: str = PROCESSED_DATA_DIR,
) -> tuple[dict[str, DataFrame], dict[str, int]]:
    """Read all CSVs, persist them as Parquet, and return tables and counts."""
    tables = read_csv_tables(spark, raw_dir)
    row_counts = write_parquet_tables(tables, output_dir)
    return tables, row_counts
