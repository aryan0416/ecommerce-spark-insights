# Olist E-Commerce Analytics with PySpark

An end-to-end PySpark project for analyzing customer retention, customer value,
and delivery performance in Olist's Brazilian E-Commerce dataset. Spark
DataFrames handle ingestion, cleaning, joins, cohort analysis, RFM scoring, and
MLlib models; pandas is used only to render small aggregate result tables and
charts.

## Key findings

<!-- PIPELINE_FINDINGS_START -->
Not yet calculated. The raw Kaggle data is not included in this repository, so
no outcome metrics are asserted here. Put the source CSVs in `data/raw/` and run
`python run_pipeline.py`. The pipeline writes measured results to
`reports/pipeline_summary.json` and replaces this block with actual findings.
<!-- PIPELINE_FINDINGS_END -->

## Architecture

```mermaid
flowchart TD
    A[Kaggle CSV files] --> B[Explicit-schema Spark ingestion]
    B --> C[Cleaning and Parquet tables]
    C --> D[Order-grain fact joins]
    D --> E[Monthly cohort retention]
    D --> F[RFM customer segments]
    D --> G[Delivery analysis and review impact]
    G --> H[Time-split Spark MLlib models]
    E --> I[Aggregated reports and charts]
    F --> I
    G --> I
    H --> I
```

Text alternative: Kaggle CSV files enter Spark through explicit schemas. The
ingestion stage writes Parquet tables, then cleaning rules remove duplicates,
discard rows with missing required keys, and parse timestamps. The transform
stage aggregates item, payment, and review records before joining them to
orders, producing one row per order. That fact table feeds three analyses:
monthly customer cohorts, RFM customer segments, and delivered-order lateness
with review impact. Purchase-time features from the delivery analysis feed a
time-based train/test split for logistic-regression and random-forest models.
Aggregated outputs are saved as reports and labeled charts.

## Project layout

| Path | Purpose |
| --- | --- |
| `src/config.py` | Portable local and Databricks paths and Spark session |
| `src/ingest.py` | Nine explicit CSV schemas and Parquet ingestion |
| `src/clean.py` | Duplicate, key, and timestamp cleaning |
| `src/transform.py` | Order-grain fact table and row-count integrity check |
| `src/cohort.py` | Monthly retention matrix and repeat-purchase rate |
| `src/rfm.py` | RFM scores, named segments, and segment summaries |
| `src/delivery.py` | Late rates, review impact, features, and MLlib models |
| `src/viz.py` | Labeled PNG charts from small aggregate tables |
| `notebooks/` | Thin Databricks source notebooks |
| `tests/` | Synthetic Spark tests |
| `reports/figures/` | Pipeline-generated PNG charts |

## Local setup and run

Use Python 3.11 and Java 17. Confirm that `JAVA_HOME` points to the JDK 17
installation, then create an environment and install the project dependencies:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Download and place the CSV files as described in [`data/README.md`](data/README.md).
Then run the full workflow from the repository root:

```powershell
python run_pipeline.py
```

The pipeline logs each stage and its duration. It saves cleaned and fact-table
Parquet data under `data/processed/`, reports under `reports/`, and charts under
`reports/figures/`. To use different data folders, set `OLIST_RAW_DATA_DIR` or
`OLIST_PROCESSED_DATA_DIR`. The `OLIST_SPARK_MASTER` environment variable can
override the default local Spark master.

## Databricks Community Edition

Import or clone this repository into the Databricks workspace, attach the
notebooks under `notebooks/` to a running cluster, and install the packages in
`requirements.txt` on that cluster. Upload the source CSV files to a DBFS
directory, for example `dbfs:/FileStore/olist/raw`, keeping their original
filenames. Set `OLIST_RAW_DATA_DIR` to that DBFS path and set
`OLIST_PROCESSED_DATA_DIR` to a writable DBFS path such as
`dbfs:/FileStore/olist/processed` before running the ingestion notebook.

Run `01_eda.py` to inspect and clean the source data. Run the pipeline from an
environment that has the repository root on `PYTHONPATH`, or run the analysis
notebooks after the fact table has been written. The cohort, RFM, and delivery
notebooks call the same functions as the local pipeline. The Spark session
builder detects Databricks and reuses its attached session rather than
overriding the cluster's master.

## Tests

Install the requirements, then run the test suite from the repository root:

```powershell
python -m pytest
```

The tests use small synthetic Spark DataFrames and do not require the Olist
download.

## Charts

Charts are generated only after a successful pipeline run on the downloaded
dataset.

![Monthly cohort retention heatmap. Rows show first-purchase cohorts and columns show months since first purchase.](reports/figures/cohort_retention.png)

![Customer RFM segment sizes and share of revenue.](reports/figures/rfm_segments.png)

![Late-delivery rate by customer state.](reports/figures/late_rate_by_state.png)

![Average review score for late and on-time deliveries, with a confidence interval for the mean difference.](reports/figures/review_late_vs_on_time.png)

![Random-forest feature importance for delivery lateness.](reports/figures/delivery_feature_importance.png)

## Limitations

- Repeat purchases can be sparse. The reported rate is calculated from the
  supplied data and should not be inferred from an expected value.
- This dataset covers one country's marketplace and does not establish that the
  patterns generalize to other countries or platforms.
- The estimated delivery date defines the late-delivery label. It is an
  operational promise threshold, not an independent measure of shipping
  quality.
- Seller locations and customer locations are approximate averages by postal
  code prefix. Missing geolocation is marked as unavailable for the distance
  feature.
- The delivery model uses only information intended to be available at order
  time. Offline metrics do not establish causal drivers of lateness.
