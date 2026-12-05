"""Tests for customer cohort assignment and RFM scoring."""

from datetime import datetime

from pyspark.sql import DataFrame, SparkSession

from src.cohort import compute_cohort_retention
from src.rfm import score_rfm


def test_cohort_retention_assigns_first_purchase_month_and_repeat_rate(
    spark: SparkSession,
) -> None:
    """Assign cohort month from the first customer order and count repeaters."""
    purchases = spark.createDataFrame(
        [
            ("u1", "o1", datetime(2023, 1, 10)),
            ("u1", "o2", datetime(2023, 2, 10)),
            ("u2", "o3", datetime(2023, 1, 20)),
        ],
        ["customer_unique_id", "order_id", "order_purchase_timestamp"],
    )

    result = compute_cohort_retention(purchases, max_months=2)
    january = result.matrix.filter(
        result.matrix.cohort_month == datetime(2023, 1, 1).date()
    ).first()

    assert result.customer_count == 2
    assert result.repeat_purchase_rate == 50.0
    assert january["cohort_size"] == 2
    assert january["month_1"] == 50.0


def test_rfm_scores_are_within_one_to_five(spark: SparkSession) -> None:
    """Produce valid RFM scores and one segment for each unique customer."""
    orders: DataFrame = spark.createDataFrame(
        [
            ("u1", "o1", datetime(2023, 1, 1), 10.0),
            ("u1", "o2", datetime(2023, 3, 1), 20.0),
            ("u2", "o3", datetime(2023, 2, 1), 5.0),
            ("u3", "o4", datetime(2023, 1, 5), 1.0),
        ],
        [
            "customer_unique_id",
            "order_id",
            "order_purchase_timestamp",
            "payment_value",
        ],
    )

    scored = score_rfm(orders)
    rows = scored.collect()

    assert len(rows) == 3
    assert all(1 <= row["r_score"] <= 5 for row in rows)
    assert all(1 <= row["f_score"] <= 5 for row in rows)
    assert all(1 <= row["m_score"] <= 5 for row in rows)
    assert all(row["segment"] for row in rows)
