import numpy as np
import pytest

from adaptivelab.off_policy.estimators import LoggedBanditData, evaluate_all, ips, snips


def test_ips_matches_manual_formula():
    data = LoggedBanditData(
        contexts=np.zeros((2, 1)),
        actions=np.array([0, 1]),
        rewards=np.array([1.0, 0.0]),
        propensities=np.array([0.5, 0.5]),
        n_arms=2,
    )

    def target(_ctx):
        return np.array([0.8, 0.2])

    expected = np.mean([0.8 / 0.5 * 1.0, 0.2 / 0.5 * 0.0])
    assert ips(data, target) == pytest.approx(expected)
    assert snips(data, target) == pytest.approx(0.8)


def test_zero_propensity_rejected():
    data = LoggedBanditData(
        contexts=np.zeros((1, 1)),
        actions=np.array([0]),
        rewards=np.array([1.0]),
        propensities=np.array([0.0]),
        n_arms=2,
    )
    with pytest.raises(ValueError):
        data.validate()


def test_invalid_target_distribution_rejected():
    data = LoggedBanditData(
        contexts=np.zeros((1, 1)),
        actions=np.array([0]),
        rewards=np.array([1.0]),
        propensities=np.array([0.5]),
        n_arms=2,
    )
    with pytest.raises(ValueError):
        ips(data, lambda _ctx: np.array([0.2, 0.2]))


def test_all_estimators_run_together():
    rng = np.random.default_rng(0)
    n = 80
    data = LoggedBanditData(
        contexts=rng.normal(size=(n, 3)),
        actions=rng.integers(0, 2, size=n),
        rewards=rng.random(n),
        propensities=np.full(n, 0.5),
        n_arms=2,
    )
    result = evaluate_all(data, lambda _ctx: np.array([0.6, 0.4]))
    assert "dr" in result and result["diagnostics"]["effective_sample_size"] > 0
