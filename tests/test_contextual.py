import numpy as np
import pandas as pd
import pytest

from adaptivelab.contextual.features import default_ecommerce_pipeline
from adaptivelab.contextual.policies import (
    ContextualEpsilonGreedy,
    ContextualSoftmax,
    LinearThompsonSampling,
    LinUCB,
    LinUCBEpsilon,
    LogisticContextualBandit,
    SupervisedRewardExplorer,
)
from adaptivelab.environments.bandits import (
    ContextualBandit,
)
from adaptivelab.neural.policy import (
    BootstrappedNeuralPolicy,
)
from adaptivelab.simulation.runner import run_simulation


def test_linucb_score_uses_documented_formula():
    policy = LinUCB(2, context_dim=3, seed=0, alpha=0.5)
    x = np.array([1.0, 0.2, -0.1])
    policy.update(0, 1.0, x)
    scores, means = policy.scores(x)
    theta = np.linalg.solve(policy.A[0], policy.b[0])
    inv_x = np.linalg.solve(policy.A[0], x)
    expected = float(theta @ x + 0.5 * np.sqrt(x @ inv_x))
    assert scores[0] == pytest.approx(expected)
    assert means[0] == pytest.approx(float(theta @ x))


def test_linucb_runs_on_contextual_environment():
    env = ContextualBandit(seed=4, horizon=150)
    policy = LinUCB(env.n_arms, env.context_dim, seed=4)
    trace = run_simulation(env, policy, horizon=150, seed=4)
    assert trace.summary()["horizon"] == 150


def test_feature_pipeline_handles_missing_and_unknown():
    pipe = default_ecommerce_pipeline()
    frame = pd.DataFrame(
        {
            "customer_tenure_days": [10, None, 30],
            "purchase_frequency": [1, 2, 3],
            "historical_spending": [100, 200, 300],
            "cart_value": [40, 50, 60],
            "previous_campaign_response": [0.1, 0.2, 0.3],
            "session_activity": [0.4, 0.5, 0.6],
            "device_type": ["mobile", "desktop", "mobile"],
            "customer_segment": ["new", "returning", "loyal"],
            "country": ["TR", "DE", "US"],
            "customer_age_group": ["18-24", "25-34", "35-44"],
        }
    )
    pipe.fit(frame)
    vec = pipe.transform_row({"device_type": "tablet", "customer_segment": None})
    assert np.all(np.isfinite(vec))
    assert "customer_age_group" not in pipe.allowed_features()[1]


def test_missing_context_rejected():
    policy = LinUCB(2, 3, seed=0)
    with pytest.raises(ValueError):
        policy.select(None)


def test_policy_update_uses_decision_context_not_a_redraw():
    env = ContextualBandit(seed=8, horizon=5)
    policy = LinUCB(env.n_arms, env.context_dim, seed=8)
    env.reset(8)
    context = env.context()
    decision = policy.select(context)
    result = env.step(decision.action, context=context)
    policy.update(decision.action, result.reward, context)
    restored = policy.b[decision.action]
    assert np.allclose(restored, result.reward * context)


def test_contextual_softmax_probabilities_are_deterministic():
    policy = ContextualSoftmax(3, 4, seed=3)
    context = np.array([1.0, 0.1, 0.2, -0.4])
    first = policy.action_probabilities(context)
    second = policy.action_probabilities(context)
    assert np.allclose(first, second)
    assert np.isclose(first.sum(), 1.0)


def test_linucb_epsilon_probabilities_are_exact():
    policy = LinUCBEpsilon(3, 4, seed=1, epsilon=0.2)
    context = np.array([1.0, 0.2, -0.1, 0.4])
    probs = policy.action_probabilities(context)
    decision = policy.select(context)
    assert np.isclose(probs.sum(), 1.0)
    assert decision.probability == probs[decision.action]
    assert decision.propensity_status == "exact"


def test_contextual_policy_family():
    env = ContextualBandit(n_arms=3, context_dim=4, seed=8, horizon=40)
    policies = [
        LinearThompsonSampling(3, 4, seed=8, propensity_samples=16),
        ContextualEpsilonGreedy(3, 4, seed=8),
        ContextualSoftmax(3, 4, seed=8),
        LogisticContextualBandit(3, 4, seed=8),
        SupervisedRewardExplorer(3, 4, seed=8),
        BootstrappedNeuralPolicy(3, 4, seed=8, members=2),
    ]
    for policy in policies:
        trace = run_simulation(env, policy, horizon=24, seed=8)
        assert trace.summary()["horizon"] == 24
