"""Tests for training visualization board."""

from __future__ import annotations

import json
from pathlib import Path

from npx_gfn.viz.board import build_board


def test_build_board_produces_html(tmp_path: Path) -> None:
    metrics_path = tmp_path / "metrics.jsonl"
    entries = [
        {
            "step": 1,
            "valid_fraction": 0.5,
            "unique_fraction": 0.4,
            "avg_reward": 0.8,
            "reward_std": 0.1,
            "kl_global": 0.1,
            "kl_context": 0.12,
            "filtered_rate": 0.2,
            "rejected_rate": 0.1,
            "reward_p25": 0.7,
            "reward_p50": 0.8,
            "reward_p75": 0.9,
        },
        {
            "step": 2,
            "valid_fraction": 0.6,
            "unique_fraction": 0.5,
            "avg_reward": 0.9,
            "reward_std": 0.15,
            "kl_global": 0.05,
            "kl_context": 0.08,
            "filtered_rate": 0.15,
            "rejected_rate": 0.08,
            "reward_p25": 0.75,
            "reward_p50": 0.9,
            "reward_p75": 1.05,
        },
    ]
    metrics_path.write_text("\n".join(json.dumps(e) for e in entries), encoding="utf-8")
    output = build_board(metrics_path, tmp_path / "board.html")
    assert output.exists()
    content = output.read_text(encoding="utf-8")
    assert "<img" in content
