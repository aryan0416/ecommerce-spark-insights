"""Build an order-grain fact table without multiplying orders in joins."""

from __future__ import annotations

from collections.abc import Mapping

from pyspark.sql import DataFrame
from pyspark.sql import functions as F


def _require_tables(
    tables: Mapping[str, DataFrame], required: tuple[str, ...]
) -> None:
    """Raise a clear error when a required source table is unavailable."""
    missing = [table_name for table_name in required if table_name not in tables]
    if missing:
        raise ValueError(f"Missing required source tables: {', '.join(missing)}")


def _aggregate_items(tables: Mapping[str, DataFrame]) -> DataFrame:
    """Join item-level dimensions and aggregate to one row per order."""
    items = tables["order_items"]
    products = tables["products"]
    sellers = tables["sellers"]
    translations = tables["category_translation"]
    geolocation = tables["geolocation"]
    zip_geo = geolocation.groupBy("geolocation_zip_code_prefix").agg(
        F.avg("geolocation_lat").alias("seller_latitude"),
        F.avg("geolocation_lng").alias("seller_longitude"),
    )
    seller_geo = sellers.join(
        zip_geo,
        sellers["seller_zip_code_prefix"] == zip_geo["geolocation_zip_code_prefix"],
        "left",
    ).drop("geolocation_zip_code_prefix")

    enriched = (
        items.join(products, "product_id", "left")
        .join(translations, "product_category_name", "left")
        .join(seller_geo, "seller_id", "left")
    )
    category = F.coalesce(
        F.col("product_category_name_english"), F.col("product_category_name")
    )
    item_volume = (
        F.col("product_length_cm")
        * F.col("product_height_cm")
        * F.col("product_width_cm")
    )
    return enriched.groupBy("order_id").agg(
        F.countDistinct("order_item_id").alias("item_count"),
        F.sum("price").alias("item_price_total"),
        F.sum("freight_value").alias("freight_value"),
        F.sum("product_weight_g").alias("total_product_weight_g"),
        F.sum(item_volume).alias("total_product_volume_cm3"),
        F.min(category).alias("product_category"),
        F.min("seller_state").alias("seller_state"),
        F.avg("seller_latitude").alias("seller_latitude"),
        F.avg("seller_longitude").alias("seller_longitude"),
    )


def _aggregate_payments(payments: DataFrame) -> DataFrame:
    """Aggregate payment records to one total and method set per order."""
    return payments.groupBy("order_id").agg(
        F.sum("payment_value").alias("payment_value"),
        F.count("*").alias("payment_count"),
        F.sort_array(F.collect_set("payment_type")).alias("payment_types"),
    )


def _aggregate_reviews(reviews: DataFrame) -> DataFrame:
    """Aggregate review rows to one score summary per order."""
    return reviews.groupBy("order_id").agg(
        F.avg("review_score").alias("review_score"),
        F.count("review_score").alias("review_count"),
    )


def _customer_locations(tables: Mapping[str, DataFrame]) -> DataFrame:
    """Attach averaged geolocation coordinates to order-level customers."""
    customers = tables["customers"]
    geolocation = tables["geolocation"]
    zip_geo = geolocation.groupBy("geolocation_zip_code_prefix").agg(
        F.avg("geolocation_lat").alias("customer_latitude"),
        F.avg("geolocation_lng").alias("customer_longitude"),
    )
    return customers.join(
        zip_geo,
        customers["customer_zip_code_prefix"]
        == zip_geo["geolocation_zip_code_prefix"],
        "left",
    ).drop("geolocation_zip_code_prefix")


def build_order_fact(tables: Mapping[str, DataFrame]) -> DataFrame:
    """Join source tables into an order-grain fact table and assert its grain."""
    _require_tables(
        tables,
        (
            "orders",
            "customers",
            "order_items",
            "order_payments",
            "order_reviews",
            "products",
            "sellers",
            "category_translation",
            "geolocation",
        ),
    )
    orders = tables["orders"]
    expected_order_count = orders.select("order_id").distinct().count()
    fact = (
        orders.join(_customer_locations(tables), "customer_id", "left")
        .join(_aggregate_items(tables), "order_id", "left")
        .join(_aggregate_payments(tables["order_payments"]), "order_id", "left")
        .join(_aggregate_reviews(tables["order_reviews"]), "order_id", "left")
    )
    final_row_count = fact.count()
    final_order_count = fact.select("order_id").distinct().count()
    if final_row_count != expected_order_count or final_order_count != expected_order_count:
        raise AssertionError(
            "Order fact grain violated: "
            f"expected {expected_order_count} rows for distinct orders, "
            f"got {final_row_count} rows and {final_order_count} distinct orders"
        )
    return fact
