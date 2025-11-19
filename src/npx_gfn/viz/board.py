"""Generate training metric dashboards."""

from __future__ import annotations

import base64
import io
import math
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def _load_metrics(path: str | Path) -> pd.DataFrame:
    df = pd.read_json(path, lines=True)
    return df


def _plot_column(ax, df, col, title):
    if col not in df.columns:
        ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
    else:
        sub = df[["step", col]].dropna()
        if sub.empty:
            ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
        else:
            ax.plot(sub["step"], sub[col], marker="o")
    ax.set_title(title)
    ax.set_xlabel("Step")


def _plot_reward_quantiles(ax, df):
    required = {"reward_p25", "reward_p50", "reward_p75"}
    if not required.issubset(df.columns):
        ax.text(0.5, 0.5, "No quantiles", ha="center", va="center", transform=ax.transAxes)
        ax.set_title("Reward Quantiles")
        ax.set_xlabel("Step")
        return
    sub = df[["step", "reward_p25", "reward_p50", "reward_p75"]].dropna()
    if sub.empty:
        ax.text(0.5, 0.5, "No quantiles", ha="center", va="center", transform=ax.transAxes)
    else:
        ax.plot(sub["step"], sub["reward_p50"], label="Median", color="C0")
        ax.fill_between(sub["step"], sub["reward_p25"], sub["reward_p75"], alpha=0.3, color="C0", label="P25-P75")
        ax.legend()
    ax.set_title("Reward Quantiles")
    ax.set_xlabel("Step")


def build_board(metrics_path: str | Path, output_html: str | Path) -> Path:
    df = _load_metrics(metrics_path)
    if df.empty:
        raise ValueError("Metrics file is empty.")
    panels = [
        ("valid_fraction", "Valid Fraction"),
        ("unique_fraction", "Unique Fraction"),
        ("avg_reward", "Average Reward"),
        ("reward_std", "Reward Std"),
        ("kl_global", "KL (Global)"),
        ("kl_context", "KL (Context)"),
        ("filtered_rate", "Filtered Rate"),
        ("rejected_rate", "Rejected Rate"),
    ]
    # determine number of subplots (panels + quantiles)
    num_panels = len(panels) + 1  # +1 for quantile plot
    cols = 2
    rows = math.ceil(num_panels / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(12, 4 * rows))
    axes = axes.flatten()
    idx = 0
    for col, title in panels:
        if idx >= len(axes):
            break
        _plot_column(axes[idx], df, col, title)
        idx += 1
    if idx < len(axes):
        _plot_reward_quantiles(axes[idx], df)
        idx += 1
    # any leftover axes hide
    while idx < len(axes):
        axes[idx].axis("off")
        idx += 1
    fig.tight_layout()
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png", bbox_inches="tight")
    plt.close(fig)
    buffer.seek(0)
    encoded = base64.b64encode(buffer.read()).decode("ascii")
    html = f"""
<html>
  <head><title>Training Metrics</title></head>
  <body>
    <h1>Training Metrics</h1>
    <img src="data:image/png;base64,{encoded}" alt="metrics">
  </body>
</html>
"""
    output_path = Path(output_html)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(html, encoding="utf-8")
    return output_path
