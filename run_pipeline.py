"""Run ingestion, cleaning, fact construction, analyses, models, and charts."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import TypeVar

from pyspark.sql import DataFrame, SparkSession

from src.clean import clean_tables
from src.cohort import CohortAnalysis, compute_cohort_retention
from src.config import (
    FIGURES_DIR,
    PROCESSED_DATA_DIR,
    PROJECT_ROOT,
    RAW_DATA_DIR,
    REPORTS_DIR,
    get_spark,
    join_data_path,
)
from src.delivery import (
    DeliveryAnalysis,
    DeliveryModelResult,
    analyze_deliveries,
    train_late_delivery_models,
)
from src.ingest import ingest_all
from src.rfm import score_rfm, summarize_segments
from src.transform import build_order_fact
from src.viz import (
    plot_feature_importance,
    plot_late_rate_by_state,
    plot_retention_heatmap,
    plot_review_comparison,
    plot_rfm_segments,
)

LOGGER = logging.getLogger("olist_pipeline")
T = TypeVar("T")


def _timed_stage(stage_name: str, operation: Callable[[], T]) -> T:
    """Run one pipeline stage and log its elapsed duration."""
    started = time.perf_counter()
    LOGGER.info("Starting stage: %s", stage_name)
    try:
        return operation()
    finally:
        LOGGER.info(
            "Finished stage: %s in %.2f seconds",
            stage_name,
            time.perf_counter() - started,
        )


def _write_parquet(dataframe: DataFrame, path: str) -> None:
    """Write one Spark DataFrame to an overwrite-mode Parquet destination."""
    dataframe.write.mode("overwrite").parquet(path)


def _write_csv(dataframe: DataFrame, filename: str) -> Path:
    """Collect a small aggregate result and save it as a report CSV."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    destination = REPORTS_DIR / filename
    dataframe.toPandas().to_csv(destination, index=False)
    return destination


def _top_features(dataframe: DataFrame, count: int = 5) -> list[dict[str, float | str]]:
    """Return a short list of the highest random-forest feature importances."""
    return [
        {"feature": str(row["feature"]), "importance": float(row["importance"])}
        for row in dataframe.limit(count).collect()
    ]


def _update_readme_findings(summary: dict[str, object]) -> None:
    """Replace the README findings block with metrics from this pipeline run."""
    readme = PROJECT_ROOT / "README.md"
    if not readme.exists():
        LOGGER.warning("README.md was not found; findings remain in the JSON report")
        return
    content = readme.read_text(encoding="utf-8")
    start_marker = "<!-- PIPELINE_FINDINGS_START -->"
    end_marker = "<!-- PIPELINE_FINDINGS_END -->"
    if start_marker not in content or end_marker not in content:
        raise ValueError("README.md is missing the pipeline findings markers")
    model_metrics = summary["delivery_models"]
    assert isinstance(model_metrics, list)
    model_lines = "\n".join(
        (
            f"- **{str(row['model']).replace('_', ' ').title()}:** "
            f"precision {row['precision']:.3f}, recall {row['recall']:.3f}, "
            f"F1 {row['f1']:.3f}, PR-AUC {row['pr_auc']:.3f}."
        )
        for row in model_metrics
    )
    findings = (
        f"<!-- PIPELINE_FINDINGS_START -->\n"
        f"- **Overall repeat-purchase rate:** "
        f"{summary['repeat_purchase_rate_pct']:.2f}% across "
        f"{summary['customer_count']:,} unique customers.\n"
        f"- **Late-delivery rate:** {summary['late_delivery_rate_pct']:.2f}%.\n"
        f"- **Review impact:** late orders averaged "
        f"{summary['late_review_mean']:.3f}/5 versus "
        f"{summary['on_time_review_mean']:.3f}/5 for on-time orders; "
        f"late-minus-on-time 95% CI "
        f"[{summary['review_difference_ci_95_low']:.3f}, "
        f"{summary['review_difference_ci_95_high']:.3f}], "
        f"Welch p={summary['review_welch_p_value']:.3g}.\n"
        f"{model_lines}\n"
        f"<!-- PIPELINE_FINDINGS_END -->"
    )
    updated = content.replace(
        content[content.index(start_marker) : content.index(end_marker) + len(end_marker)],
        findings,
        1,
    )
    readme.write_text(updated, encoding="utf-8")


def _persist_clean_tables(
    tables: dict[str, DataFrame], processed_dir: str
) -> None:
    """Write cleaned tables to their dedicated Parquet directories."""
    for table_name, dataframe in tables.items():
        _write_parquet(
            dataframe, join_data_path(processed_dir, "cleaned", table_name)
        )


def _save_cohort_outputs(cohort: CohortAnalysis) -> Path:
    """Persist cohort outputs and create the retention heatmap."""
    _write_csv(cohort.matrix, "cohort_retention.csv")
    _write_csv(cohort.monthly_retention, "cohort_retention_long.csv")
    return plot_retention_heatmap(cohort.matrix)


def _save_rfm_outputs(order_fact: DataFrame) -> DataFrame:
    """Score customers, persist segment summaries, and create the RFM chart."""
    scored = score_rfm(order_fact)
    summary = summarize_segments(scored)
    _write_parquet(scored, join_data_path(PROCESSED_DATA_DIR, "rfm_customers"))
    _write_csv(summary, "rfm_segments.csv")
    plot_rfm_segments(summary)
    return summary


def _save_delivery_outputs(
    delivery: DeliveryAnalysis, model_result: DeliveryModelResult
) -> None:
    """Persist delivery reports and draw the delivery and model charts."""
    for dimension, rates in delivery.rate_by_dimension.items():
        _write_csv(rates, f"late_rate_by_{dimension}.csv")
    _write_csv(delivery.review_comparison, "review_comparison.csv")
    _write_csv(model_result.metrics, "delivery_model_metrics.csv")
    _write_csv(model_result.feature_importance, "delivery_feature_importance.csv")
    plot_late_rate_by_state(delivery.rate_by_dimension["customer_state"])
    plot_review_comparison(delivery.review_comparison, delivery.review_test)
    plot_feature_importance(model_result.feature_importance)
    for model_name, model in model_result.models.items():
        model.write().overwrite().save(
            join_data_path(PROCESSED_DATA_DIR, "models", model_name)
        )


def run_pipeline(
    spark: SparkSession | None = None,
    raw_dir: str = RAW_DATA_DIR,
    processed_dir: str = PROCESSED_DATA_DIR,
) -> dict[str, object]:
    """Execute the full Olist workflow and return actual measured findings."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    owns_spark = spark is None
    session = spark or get_spark()
    try:
        source_tables, ingest_counts = _timed_stage(
            "ingest",
            lambda: ingest_all(session, raw_dir, processed_dir),
        )
        cleaned_tables = _timed_stage(
            "clean", lambda: clean_tables(source_tables)
        )
        _timed_stage(
            "write_cleaned_tables",
            lambda: _persist_clean_tables(cleaned_tables, processed_dir),
        )
        order_fact = _timed_stage(
            "transform",
            lambda: build_order_fact(cleaned_tables),
        ).cache()
        try:
            _write_parquet(order_fact, join_data_path(processed_dir, "order_fact"))
            cohort = _timed_stage(
                "cohort_retention", lambda: compute_cohort_retention(order_fact)
            )
            _timed_stage(
                "cohort_reports_and_chart", lambda: _save_cohort_outputs(cohort)
            )
            rfm_summary = _timed_stage(
                "rfm_segmentation", lambda: _save_rfm_outputs(order_fact)
            )
            delivery = _timed_stage(
                "delivery_analysis", lambda: analyze_deliveries(order_fact)
            )
            model_result = _timed_stage(
                "delivery_models",
                lambda: train_late_delivery_models(delivery.features),
            )
            _timed_stage(
                "delivery_reports_and_charts",
                lambda: _save_delivery_outputs(delivery, model_result),
            )
            model_metrics = [
                {
                    "model": str(row["model"]),
                    "precision": float(row["precision"]),
                    "recall": float(row["recall"]),
                    "f1": float(row["f1"]),
                    "pr_auc": float(row["pr_auc"]),
                    "train_rows": int(row["train_rows"]),
                    "test_rows": int(row["test_rows"]),
                }
                for row in model_result.metrics.collect()
            ]
            summary: dict[str, object] = {
                "generated_at_utc": datetime.now(timezone.utc).isoformat(),
                "source_row_counts": ingest_counts,
                "order_fact_rows": order_fact.count(),
                "customer_count": cohort.customer_count,
                "repeat_purchase_rate_pct": cohort.repeat_purchase_rate,
                "late_delivery_rate_pct": delivery.late_rate_pct,
                "late_review_mean": delivery.review_test["late_mean"],
                "on_time_review_mean": delivery.review_test["on_time_mean"],
                "review_difference_ci_95_low": delivery.review_test[
                    "difference_ci_95_low"
                ],
                "review_difference_ci_95_high": delivery.review_test[
                    "difference_ci_95_high"
                ],
                "review_welch_p_value": delivery.review_test["welch_p_value"],
                "delivery_models": model_metrics,
                "delivery_model_split_month": model_result.split_month.isoformat(),
                "top_delivery_features": _top_features(
                    model_result.feature_importance
                ),
                "rfm_segments": [
                    {
                        "segment": str(row["segment"]),
                        "customer_count": int(row["customer_count"]),
                        "revenue": float(row["revenue"] or 0.0),
                        "revenue_share_pct": float(row["revenue_share_pct"] or 0.0),
                    }
                    for row in rfm_summary.collect()
                ],
                "figures": sorted(
                    path.name for path in FIGURES_DIR.glob("*.png")
                ),
            }
            summary_path = REPORTS_DIR / "pipeline_summary.json"
            summary_path.write_text(
                json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8"
            )
            _update_readme_findings(summary)
            LOGGER.info("Pipeline results written to %s", summary_path)
            return summary
        finally:
            order_fact.unpersist()
    finally:
        if owns_spark:
            session.stop()


def main() -> None:
    """Configure console logging and execute the end-to-end pipeline."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    run_pipeline()


if __name__ == "__main__":
    main()
