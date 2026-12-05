# Databricks notebook source
"""Inspect source-table row counts and data completeness."""

import logging

from src.clean import clean_tables
from src.config import RAW_DATA_DIR, get_spark
from src.ingest import read_csv_tables

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
spark = get_spark("olist-eda")
tables = read_csv_tables(spark, RAW_DATA_DIR)
cleaned = clean_tables(tables)

for table_name, dataframe in cleaned.items():
    logger.info("%s: %s rows", table_name, dataframe.count())
    display(dataframe.limit(10))
