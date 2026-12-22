import numpy as np
import pytest

from adaptivelab.neural.policy import (
    LastLayerNeuralUCB,
    NeuralEpsilonGreedy,
    resolve_device,
)


def test_neural_policy_runs_on_cpu_or_mps():
    policy = NeuralEpsilonGreedy(3, context_dim=4, seed=1, epsilon=0.2)
    context = np.array([1.0, 0.2, -0.1, 0.4])
    decision = policy.select(context)
    assert decision.probabilities.sum() == pytest.approx(1.0)
    policy.update(decision.action, 1.0, context)
    assert resolve_device() in {"cpu", "mps"}


def test_neural_state_roundtrip_restores_predictions():
    policy = NeuralEpsilonGreedy(3, 4, seed=1)
    context = np.array([1.0, 0.2, -0.1, 0.3])
    for _ in range(20):
        decision = policy.select(context)
        policy.update(decision.action, 1.0, context)
    clone = NeuralEpsilonGreedy(3, 4, seed=99)
    clone.load_state_dict(policy.state_dict())
    assert np.allclose(policy.predict_means(context), clone.predict_means(context))


def test_last_layer_neural_ucb_runs():
    policy = LastLayerNeuralUCB(3, 4, seed=2)
    context = np.array([1.0, 0.0, 0.5, -0.2])
    decision = policy.select(context)
    policy.update(decision.action, 1.0, context)
    assert 0 <= decision.action < 3
    features = policy.last_layer_features(context, decision.action)
    assert features.shape[0] == policy.feature_dim
