"""Smoke tests for evaluation utilities."""

from __future__ import annotations

from pathlib import Path

from npx_gfn.evals.distribution import compute_property_stats
from npx_gfn.evals.diversity import pairwise_tanimoto
from npx_gfn.evals.report import build_markdown_report, save_report


def test_eval_pipeline(tmp_path: Path) -> None:
    smiles = ["c1ccccc1", "c1ccncc1", "CCO"]
    props = compute_property_stats(smiles)
    diversity = pairwise_tanimoto(smiles)
    report = build_markdown_report(props, diversity)
    path = save_report(report, tmp_path / "report.md")
    assert path.exists()
