# Databricks notebook source
"""Score and summarize customer RFM segments."""

from src.config import PROCESSED_DATA_DIR, get_spark, join_data_path
from src.rfm import score_rfm, summarize_segments
from src.viz import plot_rfm_segments

spark = get_spark("olist-rfm")
order_fact = spark.read.parquet(join_data_path(PROCESSED_DATA_DIR, "order_fact"))
customers = score_rfm(order_fact)
segments = summarize_segments(customers)

display(segments)
plot_rfm_segments(segments)
