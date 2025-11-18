"""Generate training metric dashboards."""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import pandas as pd


def _load_metrics(path: str | Path) -> pd.DataFrame:
    df = pd.read_json(path, lines=True)
    return df


def build_board(metrics_path: str | Path, output_html: str | Path) -> Path:
    df = _load_metrics(metrics_path)
    if df.empty:
        raise ValueError("Metrics file is empty.")
    fig, axes = plt.subplots(2, 2, figsize=(10, 6))
    axes = axes.flatten()
    cols = [
        ("valid_fraction", "Valid Fraction"),
        ("unique_fraction", "Unique Fraction"),
        ("avg_reward", "Average Reward"),
        ("kl_global", "KL (Global)"),
    ]
    for ax, (col, title) in zip(axes, cols):
        if col in df.columns:
            ax.plot(df["step"], df[col], marker="o")
        ax.set_title(title)
        ax.set_xlabel("Step")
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
