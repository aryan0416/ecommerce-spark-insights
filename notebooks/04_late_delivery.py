# Databricks notebook source
"""Analyze late deliveries, review impact, and train time-split MLlib models."""

import logging

from src.config import PROCESSED_DATA_DIR, get_spark, join_data_path
from src.delivery import analyze_deliveries, train_late_delivery_models
from src.viz import plot_feature_importance, plot_late_rate_by_state, plot_review_comparison

logger = logging.getLogger(__name__)
spark = get_spark("olist-late-delivery")
order_fact = spark.read.parquet(join_data_path(PROCESSED_DATA_DIR, "order_fact"))
delivery = analyze_deliveries(order_fact)
models = train_late_delivery_models(delivery.features)

logger.info("Overall late-delivery rate: %.2f%%", delivery.late_rate_pct)
display(delivery.rate_by_dimension["customer_state"])
display(delivery.review_comparison)
display(models.metrics)
plot_late_rate_by_state(delivery.rate_by_dimension["customer_state"])
plot_review_comparison(delivery.review_comparison, delivery.review_test)
plot_feature_importance(models.feature_importance)
