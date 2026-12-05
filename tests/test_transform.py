"""Tests for order-level fact table join integrity."""

from pyspark.sql import DataFrame, SparkSession

from src.transform import build_order_fact


def test_order_fact_aggregates_one_to_many_tables_before_join(
    spark: SparkSession,
) -> None:
    """Keep the one-row-per-order grain when items and payments are multiple."""
    tables: dict[str, DataFrame] = {
        "orders": spark.createDataFrame(
            [("o1", "c1", "delivered"), ("o2", "c2", "delivered")],
            ["order_id", "customer_id", "order_status"],
        ),
        "customers": spark.createDataFrame(
            [("c1", "u1", 100, "Recife", "PE"), ("c2", "u2", 200, "Sao Paulo", "SP")],
            [
                "customer_id",
                "customer_unique_id",
                "customer_zip_code_prefix",
                "customer_city",
                "customer_state",
            ],
        ),
        "order_items": spark.createDataFrame(
            [
                ("o1", 1, "p1", "s1", 10.0, 2.0),
                ("o1", 2, "p2", "s1", 20.0, 3.0),
                ("o2", 1, "p1", "s1", 5.0, 1.0),
            ],
            ["order_id", "order_item_id", "product_id", "seller_id", "price", "freight_value"],
        ),
        "products": spark.createDataFrame(
            [
                ("p1", "books", 100.0, 2.0, 3.0, 4.0),
                ("p2", "toys", 200.0, 5.0, 6.0, 7.0),
            ],
            [
                "product_id",
                "product_category_name",
                "product_weight_g",
                "product_length_cm",
                "product_height_cm",
                "product_width_cm",
            ],
        ),
        "sellers": spark.createDataFrame(
            [("s1", 300, "Sao Paulo", "SP")],
            ["seller_id", "seller_zip_code_prefix", "seller_city", "seller_state"],
        ),
        "category_translation": spark.createDataFrame(
            [("books", "books"), ("toys", "toys")],
            ["product_category_name", "product_category_name_english"],
        ),
        "order_payments": spark.createDataFrame(
            [("o1", 1, "credit_card", 1, 15.0), ("o1", 2, "voucher", 1, 20.0), ("o2", 1, "credit_card", 1, 6.0)],
            ["order_id", "payment_sequential", "payment_type", "payment_installments", "payment_value"],
        ),
        "order_reviews": spark.createDataFrame(
            [("r1", "o1", 5), ("r2", "o1", 3), ("r3", "o2", 4)],
            ["review_id", "order_id", "review_score"],
        ),
        "geolocation": spark.createDataFrame(
            [(100, -8.0, -34.0), (200, -23.0, -46.0), (300, -23.5, -46.6)],
            ["geolocation_zip_code_prefix", "geolocation_lat", "geolocation_lng"],
        ),
    }

    fact = build_order_fact(tables)
    rows = {row["order_id"]: row for row in fact.collect()}

    assert fact.count() == 2
    assert rows["o1"]["item_count"] == 2
    assert rows["o1"]["payment_value"] == 35.0
    assert rows["o1"]["review_score"] == 4.0
