"""Tests for training visualization board."""

from __future__ import annotations

from pathlib import Path

from npx_gfn.viz.board import build_board


def test_build_board_produces_html(tmp_path: Path) -> None:
    metrics_path = tmp_path / "metrics.jsonl"
    metrics_path.write_text(
        '\n'.join(
            [
                '{"step": 1, "valid_fraction": 0.5, "unique_fraction": 0.4, "avg_reward": 0.8, "kl_global": 0.1}',
                '{"step": 2, "valid_fraction": 0.6, "unique_fraction": 0.5, "avg_reward": 0.9, "kl_global": 0.05}',
            ]
        ),
        encoding="utf-8",
    )
    output = build_board(metrics_path, tmp_path / "board.html")
    assert output.exists()
    content = output.read_text(encoding="utf-8")
    assert "<img" in content
