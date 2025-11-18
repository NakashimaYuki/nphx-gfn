"""Reward component tests."""

from __future__ import annotations

from npx_gfn.priors.refdist import ReferenceDistribution
from npx_gfn.rewards.composer import RewardComposer
from npx_gfn.rewards.nplike import np_likeness_score
from npx_gfn.rewards.prior_align import RefDistributionReward
from npx_gfn.rewards.sa import sa_score


def test_prior_refdist_reward_positive() -> None:
    ref = ReferenceDistribution(alpha=0.1)
    env_key = {"is_ring": True, "degree": 2, "is_aromatic": True}
    for _ in range(5):
        ref.update(env_key, "C")
    reward_fn = RefDistributionReward(ref)
    val = reward_fn("c1ccccc1")
    assert 0 < val <= 1


def test_np_sa_scores_range() -> None:
    smiles = "c1ccccc1O"
    np_score = np_likeness_score(smiles)
    sa = sa_score(smiles)
    assert 0 <= np_score <= 1
    assert 0 < sa <= 1


def test_reward_composer_product() -> None:
    composer = RewardComposer()
    reward = composer.combine({"prior": 0.8, "sa": 0.9}, weights={"prior": 1.0, "sa": 0.5})
    assert 0 < reward <= 1
