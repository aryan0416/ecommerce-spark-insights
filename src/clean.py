"""Reusable cleaning rules for source tables and delivery analysis."""

from __future__ import annotations

import logging
from collections.abc import Mapping

from pyspark.sql import DataFrame
from pyspark.sql import Window
from pyspark.sql.functions import col, row_number, to_timestamp

LOGGER = logging.getLogger(__name__)

REQUIRED_KEYS: Mapping[str, tuple[str, ...]] = {
    "customers": ("customer_id", "customer_unique_id"),
    "geolocation": ("geolocation_zip_code_prefix",),
    "order_items": ("order_id", "order_item_id", "product_id", "seller_id"),
    "order_payments": ("order_id", "payment_sequential"),
    "order_reviews": ("review_id", "order_id"),
    "orders": ("order_id", "customer_id", "order_status"),
    "products": ("product_id",),
    "sellers": ("seller_id",),
    "category_translation": ("product_category_name",),
}


def _log_removed(table_name: str, rule: str, before: int, after: int) -> None:
    """Log the number of records removed by a named cleaning rule."""
    LOGGER.info(
        "Cleaned %s: removed %s rows for %s", table_name, before - after, rule
    )


def _drop_exact_duplicates(table_name: str, dataframe: DataFrame) -> DataFrame:
    """Remove identical rows and report the removed count."""
    before = dataframe.count()
    cleaned = dataframe.dropDuplicates()
    _log_removed(table_name, "exact duplicates", before, cleaned.count())
    return cleaned


def _drop_missing_keys(
    table_name: str, dataframe: DataFrame, required_columns: tuple[str, ...]
) -> DataFrame:
    """Drop rows with a null required key and report the removed count."""
    missing_columns = set(required_columns).difference(dataframe.columns)
    if missing_columns:
        raise ValueError(
            f"{table_name} is missing required columns: "
            f"{', '.join(sorted(missing_columns))}"
        )
    if not required_columns:
        return dataframe
    before = dataframe.count()
    cleaned = dataframe.dropna(subset=list(required_columns))
    _log_removed(table_name, "null required keys", before, cleaned.count())
    return cleaned


def _parse_timestamps(table_name: str, dataframe: DataFrame) -> DataFrame:
    """Parse date and timestamp columns and log malformed non-null values."""
    cleaned = dataframe
    for column_name in dataframe.columns:
        if not (
            column_name.endswith("_date")
            or column_name.endswith("_timestamp")
            or column_name.endswith("_at")
        ):
            continue
        invalid_count = cleaned.filter(
            col(column_name).isNotNull()
            & to_timestamp(col(column_name)).isNull()
        ).count()
        before = cleaned.filter(col(column_name).isNotNull()).count()
        cleaned = cleaned.withColumn(column_name, to_timestamp(col(column_name)))
        if invalid_count:
            LOGGER.warning(
                "Cleaned %s: %s non-null values in %s could not be parsed",
                table_name,
                invalid_count,
                column_name,
            )
        LOGGER.info(
            "Parsed %s timestamps in %s (%s invalid values)",
            before - invalid_count,
            table_name,
            invalid_count,
        )
    return cleaned


def clean_tables(tables: Mapping[str, DataFrame]) -> dict[str, DataFrame]:
    """Deduplicate, validate keys, and parse timestamps in each source table."""
    cleaned: dict[str, DataFrame] = {}
    for table_name, dataframe in tables.items():
        frame = _drop_exact_duplicates(table_name, dataframe)
        frame = _drop_missing_keys(
            table_name, frame, REQUIRED_KEYS.get(table_name, ())
        )
        cleaned[table_name] = _parse_timestamps(table_name, frame)

    customer_bridge = cleaned.get("customers")
    if customer_bridge is not None:
        if "customer_id" in customer_bridge.columns:
            before = customer_bridge.count()
            customer_bridge = customer_bridge.dropDuplicates(["customer_id"])
            _log_removed(
                "customers", "duplicate order-level customer_id", before,
                customer_bridge.count()
            )
            cleaned["customers"] = customer_bridge
        if "customer_unique_id" in customer_bridge.columns:
            before = customer_bridge.count()
            profile_window = Window.partitionBy("customer_unique_id").orderBy(
                col("customer_id").asc()
            )
            cleaned["unique_customers"] = (
                customer_bridge.withColumn(
                    "_customer_rank", row_number().over(profile_window)
                )
                .filter(col("_customer_rank") == 1)
                .drop("_customer_rank")
            )
            _log_removed(
                "unique_customers", "duplicate customer_unique_id", before,
                cleaned["unique_customers"].count()
            )
    return cleaned


def delivered_orders(orders: DataFrame) -> DataFrame:
    """Return orders with delivered status for delivery-only analyses."""
    if "order_status" not in orders.columns:
        raise ValueError("Orders DataFrame is missing order_status")
    return orders.filter(col("order_status") == "delivered")
