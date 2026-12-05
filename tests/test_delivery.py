"""Tests for delivery labels and purchase-time features."""

from datetime import datetime

from pyspark.sql import DataFrame, SparkSession

from src.delivery import build_delivery_features


def test_delivery_features_label_late_and_exclude_non_delivered(
    spark: SparkSession,
) -> None:
    """Use actual versus estimated dates for the label and delivered orders only."""
    schema = [
        "order_id",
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
    ]
    data: list[tuple[object, ...]] = [
        (
            "late",
            "delivered",
            datetime(2023, 1, 1),
            datetime(2023, 1, 12),
            datetime(2023, 1, 10),
            "SP",
            "RJ",
            -23.5,
            -46.6,
            -22.9,
            -43.2,
            12.0,
            500.0,
            200.0,
            2,
            "books",
        ),
        (
            "on-time",
            "delivered",
            datetime(2023, 2, 1),
            datetime(2023, 2, 8),
            datetime(2023, 2, 10),
            "SP",
            "SP",
            -23.5,
            -46.6,
            -23.5,
            -46.6,
            5.0,
            200.0,
            50.0,
            1,
            "books",
        ),
        (
            "cancelled",
            "canceled",
            datetime(2023, 3, 1),
            None,
            datetime(2023, 3, 10),
            "SP",
            "SP",
            -23.5,
            -46.6,
            -23.5,
            -46.6,
            5.0,
            200.0,
            50.0,
            1,
            "books",
        ),
    ]
    orders: DataFrame = spark.createDataFrame(data, schema)

    features = build_delivery_features(orders)
    rows = {row["order_id"]: row for row in features.collect()}

    assert set(rows) == {"late", "on-time"}
    assert rows["late"]["late"] == 1
    assert rows["on-time"]["late"] == 0
    assert rows["late"]["freight_bucket"] == "10 to under 20"
    assert rows["on-time"]["same_state"] == 1.0
    assert rows["late"]["customer_seller_distance_km"] > 0
