"""Tests for halogen bond reward proxies."""

from __future__ import annotations

from npx_gfn.rewards.geometry import HalogenBondReward


def test_halogen_bond_reward_prefers_halogenated() -> None:
    reward = HalogenBondReward(num_confs=5)
    halogen = "Clc1ccccc1O"
    plain = "c1ccccc1O"
    assert reward(halogen) >= 0.0
    assert reward(halogen) >= reward(plain)
