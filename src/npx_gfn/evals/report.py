"""Markdown report assembly."""

from __future__ import annotations

from pathlib import Path

from npx_gfn.evals.distribution import PropertyStats
from npx_gfn.evals.diversity import DiversityStats


def build_markdown_report(props: PropertyStats, diversity: DiversityStats) -> str:
    lines = [
        "# Evaluation Report",
        "",
        "## Property Statistics",
        f"- Samples: {props.count}",
        f"- MolWt mean ± std: {props.molwt_mean:.2f} ± {props.molwt_std:.2f}",
        f"- LogP mean ± std: {props.logp_mean:.2f} ± {props.logp_std:.2f}",
        "",
        "## Diversity",
        f"- Mean Tanimoto similarity: {diversity.mean_similarity:.3f}",
        f"- Min Tanimoto similarity: {diversity.min_similarity:.3f}",
        f"- Unique fraction: {diversity.unique_fraction:.3f}",
    ]
    return "\n".join(lines)


def save_report(markdown: str, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(markdown, encoding="utf-8")
    return path
