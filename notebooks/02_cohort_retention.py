# Databricks notebook source
"""Calculate monthly cohort retention from the order fact table."""

import logging

from src.cohort import compute_cohort_retention
from src.config import PROCESSED_DATA_DIR, get_spark, join_data_path
from src.viz import plot_retention_heatmap

logger = logging.getLogger(__name__)
spark = get_spark("olist-cohort-retention")
order_fact = spark.read.parquet(join_data_path(PROCESSED_DATA_DIR, "order_fact"))
cohort = compute_cohort_retention(order_fact)

logger.info("Overall repeat-purchase rate: %.2f%%", cohort.repeat_purchase_rate)
display(cohort.matrix)
plot_retention_heatmap(cohort.matrix)
