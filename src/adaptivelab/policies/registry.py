"""Policy factory used by simulation, serving, and benchmarks."""

from __future__ import annotations

from typing import Any

from adaptivelab.contextual.policies import (
    ContextualEpsilonGreedy,
    ContextualSoftmax,
    LinearThompsonSampling,
    LinUCB,
    LinUCBEpsilon,
    LogisticContextualBandit,
    SupervisedRewardExplorer,
)
from adaptivelab.policies.base import Policy
from adaptivelab.policies.classical import (
    KLUCB,
    UCB1,
    BayesianUCB,
    BernoulliThompsonSampling,
    DiscountedThompsonSampling,
    DiscountedUCB,
    EpsilonGreedy,
    ExploreThenCommit,
    FixedEqualAllocation,
    GaussianThompsonSampling,
    Greedy,
    RandomAllocation,
    SlidingWindowUCB,
    SoftmaxPolicy,
)

POLICY_CATALOG: dict[str, dict[str, Any]] = {
    "random": {"family": "baseline", "contextual": False},
    "equal": {"family": "baseline", "contextual": False},
    "explore_then_commit": {"family": "baseline", "contextual": False},
    "greedy": {"family": "baseline", "contextual": False},
    "epsilon_greedy": {"family": "classical", "contextual": False},
    "decaying_epsilon_greedy": {"family": "classical", "contextual": False},
    "ucb1": {"family": "classical", "contextual": False},
    "thompson_bernoulli": {"family": "classical", "contextual": False, "unit_rewards": True},
    "thompson_gaussian": {"family": "classical", "contextual": False},
    "bayesian_ucb": {"family": "classical", "contextual": False, "unit_rewards": True},
    "softmax": {"family": "classical", "contextual": False},
    "kl_ucb": {"family": "classical", "contextual": False, "unit_rewards": True},
    "sliding_window_ucb": {"family": "nonstationary", "contextual": False},
    "discounted_ucb": {"family": "nonstationary", "contextual": False},
    "discounted_thompson": {"family": "nonstationary", "contextual": False, "unit_rewards": True},
    "linucb": {"family": "contextual", "contextual": True},
    "linucb_epsilon": {"family": "contextual", "contextual": True},
    "linear_thompson": {"family": "contextual", "contextual": True},
    "contextual_epsilon_greedy": {"family": "contextual", "contextual": True},
    "contextual_softmax": {"family": "contextual", "contextual": True},
    "logistic_contextual": {"family": "contextual", "contextual": True, "unit_rewards": True},
    "supervised_explorer": {"family": "contextual", "contextual": True},
    "neural_epsilon_greedy": {"family": "neural", "contextual": True},
    "bootstrapped_neural": {"family": "neural", "contextual": True},
    "last_layer_neural_ucb": {"family": "neural", "contextual": True},
    "neural_ucb": {"family": "neural", "contextual": True},
    "neural_thompson": {"family": "neural", "contextual": True},
}


def requires_unit_rewards(name: str) -> bool:
    """Policies built on a Bernoulli model only make sense for rewards in [0, 1]."""
    return bool(POLICY_CATALOG.get(name, {}).get("unit_rewards", False))


def make_policy(
    name: str,
    n_arms: int,
    seed: int = 0,
    context_dim: int | None = None,
    **kwargs: Any,
) -> Policy:
    if name == "random":
        return RandomAllocation(n_arms, seed)
    if name == "equal":
        return FixedEqualAllocation(n_arms, seed)
    if name == "explore_then_commit":
        return ExploreThenCommit(n_arms, seed, explore_per_arm=int(kwargs.get("explore_per_arm", 20)))
    if name == "greedy":
        return Greedy(n_arms, seed)
    if name == "epsilon_greedy":
        return EpsilonGreedy(n_arms, seed, epsilon=float(kwargs.get("epsilon", 0.1)))
    if name == "decaying_epsilon_greedy":
        return EpsilonGreedy(
            n_arms,
            seed,
            epsilon=float(kwargs.get("epsilon", 0.2)),
            decay=float(kwargs.get("decay", 0.01)),
        )
    if name == "ucb1":
        return UCB1(n_arms, seed, c=float(kwargs.get("c", 1.0)))
    if name == "thompson_bernoulli":
        return BernoulliThompsonSampling(
            n_arms,
            seed,
            alpha0=float(kwargs.get("alpha0", 1.0)),
            beta0=float(kwargs.get("beta0", 1.0)),
        )
    if name == "thompson_gaussian":
        return GaussianThompsonSampling(n_arms, seed)
    if name == "bayesian_ucb":
        return BayesianUCB(n_arms, seed)
    if name == "softmax":
        return SoftmaxPolicy(n_arms, seed, temperature=float(kwargs.get("temperature", 0.2)))
    if name == "kl_ucb":
        return KLUCB(n_arms, seed)
    if name == "sliding_window_ucb":
        return SlidingWindowUCB(n_arms, seed, window=int(kwargs.get("window", 100)))
    if name == "discounted_ucb":
        return DiscountedUCB(n_arms, seed, gamma=float(kwargs.get("gamma", 0.99)))
    if name == "discounted_thompson":
        return DiscountedThompsonSampling(n_arms, seed, gamma=float(kwargs.get("gamma", 0.99)))
    if context_dim is None:
        raise ValueError(f"{name} requires context_dim")
    if name == "linucb":
        return LinUCB(n_arms, context_dim, seed, alpha=float(kwargs.get("alpha", 0.8)))
    if name == "linucb_epsilon":
        return LinUCBEpsilon(
            n_arms,
            context_dim,
            seed,
            alpha=float(kwargs.get("alpha", 0.8)),
            epsilon=float(kwargs.get("epsilon", 0.1)),
        )
    if name == "linear_thompson":
        return LinearThompsonSampling(n_arms, context_dim, seed)
    if name == "contextual_epsilon_greedy":
        return ContextualEpsilonGreedy(n_arms, context_dim, seed, epsilon=float(kwargs.get("epsilon", 0.1)))
    if name == "contextual_softmax":
        return ContextualSoftmax(n_arms, context_dim, seed)
    if name == "logistic_contextual":
        return LogisticContextualBandit(n_arms, context_dim, seed)
    if name == "supervised_explorer":
        return SupervisedRewardExplorer(n_arms, context_dim, seed)
    if name == "neural_epsilon_greedy":
        from adaptivelab.neural.policy import NeuralEpsilonGreedy

        return NeuralEpsilonGreedy(n_arms, context_dim, seed, epsilon=float(kwargs.get("epsilon", 0.1)))
    if name == "bootstrapped_neural":
        from adaptivelab.neural.policy import BootstrappedNeuralPolicy

        return BootstrappedNeuralPolicy(n_arms, context_dim, seed)
    if name == "last_layer_neural_ucb":
        from adaptivelab.neural.policy import LastLayerNeuralUCB

        return LastLayerNeuralUCB(n_arms, context_dim, seed, alpha=float(kwargs.get("alpha", 0.6)))
    if name == "neural_ucb":
        from adaptivelab.neural.policy import NeuralUCB

        # Same exploration scale as LinUCB, and below the same as linear Thompson sampling.
        return NeuralUCB(n_arms, context_dim, seed, nu=float(kwargs.get("alpha", 0.8)))
    if name == "neural_thompson":
        from adaptivelab.neural.policy import NeuralThompsonSampling

        return NeuralThompsonSampling(n_arms, context_dim, seed, nu=float(kwargs.get("nu", 0.25)))
    raise ValueError(f"unknown policy {name}")
