"""Docking and PoseBusters stub tests."""

from __future__ import annotations

from npx_gfn.evals.posebusters import check_pose_validity
from npx_gfn.rewards.docking import DockingRunner


def test_docking_runner_returns_deterministic_scores(tmp_path) -> None:
    runner = DockingRunner(cache_dir=tmp_path)
    res1 = runner.run(["c1ccccc1"])
    res2 = runner.run(["c1ccccc1"])
    assert res1[0].cnnscore == res2[0].cnnscore


def test_posebusters_check() -> None:
    report = check_pose_validity("c1ccccc1O")
    assert "embedded" in report
    assert isinstance(report["is_valid"], bool)
