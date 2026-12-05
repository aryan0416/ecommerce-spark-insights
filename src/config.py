"""Project paths and Spark session configuration."""

from __future__ import annotations

import os
import posixpath
from pathlib import Path

from pyspark.sql import SparkSession

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
RAW_DATA_DIR = os.environ.get("OLIST_RAW_DATA_DIR", str(DATA_DIR / "raw"))
PROCESSED_DATA_DIR = os.environ.get(
    "OLIST_PROCESSED_DATA_DIR", str(DATA_DIR / "processed")
)


def join_data_path(base: str | Path, *parts: str) -> str:
    """Join local filesystem paths and DBFS URIs without corrupting either."""
    base_string = str(base)
    if "://" in base_string or base_string.startswith("dbfs:/"):
        return posixpath.join(base_string.rstrip("/"), *parts)
    return str(Path(base_string).joinpath(*parts))


def get_spark(app_name: str = "olist-ecommerce-pyspark-analytics") -> SparkSession:
    """Create or reuse a Spark session for local PySpark or Databricks."""
    builder = SparkSession.builder.appName(app_name)
    master = os.environ.get("OLIST_SPARK_MASTER")
    is_databricks = "DATABRICKS_RUNTIME_VERSION" in os.environ
    if master:
        builder = builder.master(master)
    elif not is_databricks:
        builder = builder.master("local[*]")

    builder = builder.config(
        "spark.sql.shuffle.partitions",
        os.environ.get("OLIST_SHUFFLE_PARTITIONS", "8"),
    ).config("spark.sql.session.timeZone", "UTC")
    return builder.getOrCreate()
