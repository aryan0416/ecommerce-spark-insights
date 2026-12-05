"""Publication-ready charts from small aggregated Spark result tables."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from pyspark.sql import DataFrame

from src.config import FIGURES_DIR

sns.set_theme(style="whitegrid", context="talk")


def _save_figure(figure: plt.Figure, output_path: str | Path) -> Path:
    """Save and close a figure, creating its parent directory when needed."""
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(destination, dpi=180, bbox_inches="tight")
    plt.close(figure)
    return destination


def _to_nonempty_pandas(dataframe: DataFrame, label: str) -> pd.DataFrame:
    """Collect a small aggregated result table or raise when it is empty."""
    result = dataframe.toPandas()
    if result.empty:
        raise ValueError(f"No {label} results are available to chart")
    return result


def plot_retention_heatmap(
    matrix: DataFrame, output_path: str | Path | None = None
) -> Path:
    """Save a labeled cohort-retention heatmap."""
    result = _to_nonempty_pandas(matrix, "cohort retention")
    month_columns = sorted(
        (column for column in result.columns if column.startswith("month_")),
        key=lambda column: int(column.split("_")[1]),
    )
    if not month_columns:
        raise ValueError("The cohort matrix has no month retention columns")
    values = result.set_index("cohort_month")[month_columns]
    figure, axis = plt.subplots(figsize=(max(10, len(month_columns)), 8))
    sns.heatmap(
        values,
        mask=values.isna(),
        cmap="YlGnBu",
        vmin=0,
        vmax=100,
        annot=True,
        fmt=".1f",
        linewidths=0.4,
        cbar_kws={"label": "Customers retained (%)"},
        ax=axis,
    )
    axis.set_title("Monthly customer cohort retention")
    axis.set_xlabel("Months since first purchase")
    axis.set_ylabel("First-purchase cohort")
    axis.set_xticklabels(
        [column.split("_")[1] for column in month_columns], rotation=0
    )
    figure.tight_layout()
    return _save_figure(
        figure, output_path or FIGURES_DIR / "cohort_retention.png"
    )


def plot_rfm_segments(
    segment_summary: DataFrame, output_path: str | Path | None = None
) -> Path:
    """Save segment sizes with revenue share on a secondary axis."""
    result = _to_nonempty_pandas(segment_summary, "RFM segment")
    result = result.sort_values("customer_count", ascending=True)
    figure, axis = plt.subplots(figsize=(12, max(6, len(result) * 0.55)))
    axis.barh(result["segment"], result["customer_count"], color="#2f6f9f")
    axis.set_xlabel("Customers")
    axis.set_ylabel("RFM segment")
    axis.set_title("Customer value segments and revenue share")
    revenue_axis = axis.twiny()
    revenue_axis.plot(
        result["revenue_share_pct"],
        result["segment"],
        color="#bd542e",
        marker="o",
        linewidth=2,
    )
    revenue_axis.set_xlabel("Revenue share (%)")
    figure.tight_layout()
    return _save_figure(figure, output_path or FIGURES_DIR / "rfm_segments.png")


def plot_late_rate_by_state(
    state_rates: DataFrame, output_path: str | Path | None = None
) -> Path:
    """Save customer-state late rates with order counts in the labels."""
    result = _to_nonempty_pandas(state_rates, "state delivery-rate")
    result = result.sort_values("late_rate_pct", ascending=True)
    result["state_label"] = result.apply(
        lambda row: f"{row['customer_state']} (n={int(row['order_count']):,})",
        axis=1,
    )
    figure, axis = plt.subplots(figsize=(11, max(6, len(result) * 0.35)))
    axis.barh(result["state_label"], result["late_rate_pct"], color="#c55a45")
    axis.set_title("Late-delivery rate by customer state")
    axis.set_xlabel("Late orders (%)")
    axis.set_ylabel("Customer state (delivered orders)")
    figure.tight_layout()
    return _save_figure(figure, output_path or FIGURES_DIR / "late_rate_by_state.png")


def plot_review_comparison(
    review_comparison: DataFrame,
    review_test: dict[str, float],
    output_path: str | Path | None = None,
) -> Path:
    """Save review-score means and annotate the late versus on-time test."""
    result = _to_nonempty_pandas(review_comparison, "review comparison")
    labels = [
        "On-time" if int(value) == 0 else "Late" for value in result["late"]
    ]
    means = result["mean_review_score"].tolist()
    counts = result["sample_size"].tolist()
    figure, axis = plt.subplots(figsize=(8, 6))
    bars = axis.bar(labels, means, color=["#2f6f9f", "#c55a45"], width=0.58)
    axis.bar_label(
        bars,
        labels=[f"{mean:.2f} (n={count:,})" for mean, count in zip(means, counts)],
        padding=5,
    )
    axis.set_ylim(0, 5)
    axis.set_ylabel("Average review score (1 to 5)")
    axis.set_title("Review scores are lower for late deliveries")
    axis.text(
        0.5,
        0.97,
        (
            "Late minus on-time mean: "
            f"{review_test['mean_difference_late_minus_on_time']:.3f}; "
            f"95% CI [{review_test['difference_ci_95_low']:.3f}, "
            f"{review_test['difference_ci_95_high']:.3f}], "
            f"Welch p={review_test['welch_p_value']:.3g}"
        ),
        transform=axis.transAxes,
        ha="center",
        va="top",
        fontsize=10,
        wrap=True,
    )
    figure.tight_layout()
    return _save_figure(
        figure, output_path or FIGURES_DIR / "review_late_vs_on_time.png"
    )


def plot_feature_importance(
    importances: DataFrame,
    top_n: int = 20,
    output_path: str | Path | None = None,
) -> Path:
    """Save the top random-forest feature importances."""
    if top_n < 1:
        raise ValueError("top_n must be at least 1")
    result = _to_nonempty_pandas(
        importances.orderBy("importance", ascending=False).limit(top_n),
        "feature-importance",
    ).sort_values("importance", ascending=True)
    figure, axis = plt.subplots(figsize=(12, max(6, len(result) * 0.4)))
    axis.barh(result["feature"], result["importance"], color="#4d8061")
    axis.set_title("Random-forest feature importance")
    axis.set_xlabel("Importance")
    axis.set_ylabel("Purchase-time feature")
    figure.tight_layout()
    return _save_figure(
        figure, output_path or FIGURES_DIR / "delivery_feature_importance.png"
    )
