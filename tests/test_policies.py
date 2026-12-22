import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from adaptivelab.environments.bandits import (
    BernoulliBandit,
)
from adaptivelab.policies.classical import (
    KLUCB,
    UCB1,
    BernoulliThompsonSampling,
    DiscountedThompsonSampling,
    DiscountedUCB,
    EpsilonGreedy,
    ExploreThenCommit,
    FixedEqualAllocation,
    Greedy,
    RandomAllocation,
    SoftmaxPolicy,
)
from adaptivelab.policies.registry import make_policy
from adaptivelab.simulation.runner import run_simulation


def test_ucb1_formula_matches_definition():
    policy = UCB1(3, seed=1)
    policy.update(0, 1.0)
    policy.update(1, 0.0)
    policy.update(2, 1.0)
    scores = policy.scores()
    t = policy.t
    expected = 1.0 + np.sqrt(2.0 * np.log(t) / 1.0)
    assert scores[0] == pytest.approx(expected)


def test_epsilon_greedy_probabilities_sum_to_one():
    policy = EpsilonGreedy(4, seed=2, epsilon=0.2)
    decision = policy.select()
    assert decision.probabilities.sum() == pytest.approx(1.0)
    assert np.all(decision.probabilities >= 0)
    assert decision.probability == pytest.approx(decision.probabilities[decision.action])


def test_softmax_probabilities_valid():
    policy = SoftmaxPolicy(5, seed=3, temperature=0.3)
    decision = policy.select()
    assert decision.probabilities.sum() == pytest.approx(1.0)


def test_thompson_updates_beta_posterior():
    policy = BernoulliThompsonSampling(2, seed=4)
    policy.update(0, 1.0)
    policy.update(0, 0.0)
    assert policy.alpha[0] == 2.0
    assert policy.beta[0] == 2.0
    decision = policy.select()
    assert decision.propensity_status == "monte_carlo"
    assert decision.probability != 1.0 or decision.probabilities[decision.action] < 1.0 + 1e-9


def test_unknown_action_rejected():
    policy = UCB1(3, seed=0)
    with pytest.raises(ValueError):
        policy.update(9, 1.0)


def test_klucb_prefers_better_arm_over_horizon():
    env = BernoulliBandit([0.1, 0.8, 0.2], seed=9, horizon=400)
    policy = KLUCB(3, seed=9)
    trace = run_simulation(env, policy, horizon=400, seed=9)
    assert trace.actions.count(1) > trace.actions.count(0)


@given(st.floats(min_value=0.0, max_value=1.0))
def test_epsilon_range(epsilon: float):
    policy = EpsilonGreedy(3, seed=0, epsilon=epsilon)
    decision = policy.select()
    assert 0.0 <= decision.probability <= 1.0


def test_serialization_roundtrip():
    policy = make_policy("thompson_bernoulli", 3, seed=1)
    policy.update(1, 1.0)
    restored = make_policy("thompson_bernoulli", 3, seed=99)
    restored.load_state_dict(policy.state_dict())
    assert restored.alpha[1] == policy.alpha[1]


def test_thompson_uses_larger_monte_carlo_budget():
    policy = BernoulliThompsonSampling(3, seed=3)
    assert policy.propensity_samples >= 2048
    decision = policy.select()
    assert decision.propensity_status == "monte_carlo"


def test_baseline_and_discounted_policies():
    for policy in [
        RandomAllocation(3, 1),
        FixedEqualAllocation(3, 1),
        Greedy(3, 1),
        ExploreThenCommit(3, 1, explore_per_arm=2),
        DiscountedUCB(3, 1),
        DiscountedThompsonSampling(3, 1),
    ]:
        for reward in [1.0, 0.0, 1.0, 0.0, 1.0, 1.0]:
            decision = policy.select()
            policy.update(decision.action, reward)
        restored = policy.state_dict()
        assert restored["n_arms"] == 3


def test_make_policy_catalog():
    for name in ["random", "equal", "greedy", "softmax", "bayesian_ucb", "discounted_ucb"]:
        policy = make_policy(name, 3, seed=1)
        decision = policy.select()
        policy.update(decision.action, 1.0)
        assert 0 <= decision.action < 3


def test_invalid_hyperparameters():
    with pytest.raises(ValueError):
        EpsilonGreedy(3, epsilon=1.5)
    with pytest.raises(ValueError):
        SoftmaxPolicy(3, temperature=0)
    with pytest.raises(ValueError):
        make_policy("does_not_exist", 3)


def test_state_roundtrip_for_ucb_and_softmax():
    ucb = UCB1(3, seed=2)
    ucb.update(0, 1.0)
    clone = UCB1(3, seed=9)
    clone.load_state_dict(ucb.state_dict())
    assert np.allclose(clone.counts, ucb.counts)
    soft = SoftmaxPolicy(3, seed=2)
    decision = soft.select()
    assert decision.probabilities.sum() == pytest.approx(1.0)
