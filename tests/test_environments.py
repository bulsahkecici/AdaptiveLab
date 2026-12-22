import numpy as np
import pytest

from adaptivelab.environments.bandits import (
    BudgetConstrainedBandit,
    ContextualBandit,
    DelayedRewardBandit,
    DriftSchedule,
    EcommerceOfferEnv,
    GaussianBandit,
    HeavyTailedBandit,
    NewsRecommendationEnv,
    NonStationaryBandit,
)
from adaptivelab.environments.base import BanditEnvironment
from adaptivelab.policies.classical import (
    GaussianThompsonSampling,
    OraclePolicy,
    SlidingWindowUCB,
)
from adaptivelab.policies.registry import POLICY_CATALOG, make_policy
from adaptivelab.simulation.runner import run_simulation


class MisreportedBandit(BanditEnvironment):
    """Pays real rewards, but can report its true means upside down."""

    def __init__(self, flip: bool) -> None:
        super().__init__(n_arms=3, seed=4, horizon=60)
        self.flip = flip

    def context(self):
        return self.rng.normal(size=4)

    def _means(self, context):
        return 0.2 + 0.6 / (1.0 + np.exp(-3.0 * context[:3]))

    def expected_rewards(self, context=None):
        means = self._means(context)
        return 1.0 - means if self.flip else means

    def sample_reward(self, action, context=None):
        return float(self.rng.random() < self._means(context)[action])


def _actions(flip, build):
    env = MisreportedBandit(flip)
    return run_simulation(env, build(env), horizon=60, seed=4).actions


@pytest.mark.parametrize("name", sorted(POLICY_CATALOG))
def test_policies_never_use_the_true_means(name):
    """A policy that read the simulator's means would act differently when they are misreported."""
    if POLICY_CATALOG[name]["family"] == "neural":
        pytest.importorskip("torch")
    honest, flipped = (_actions(flip, lambda env: make_policy(name, 3, seed=5, context_dim=4)) for flip in (False, True))
    assert honest == flipped


def test_the_oracle_does_use_the_true_means():
    """Shows that the check above can fail."""
    honest, flipped = (_actions(flip, lambda env: OraclePolicy(3, expected_fn=env.expected_rewards, seed=5)) for flip in (False, True))
    assert honest != flipped


def test_oracle_beats_random_on_ecommerce():
    env = EcommerceOfferEnv(seed=2, horizon=200, reward_type="conversion")
    oracle = OraclePolicy(5, expected_fn=lambda ctx: env.expected_rewards(ctx), seed=2)
    trace = run_simulation(env, oracle, horizon=200, seed=2)
    assert trace.summary()["optimal_action_rate"] == pytest.approx(1.0)


def test_delayed_rewards_are_not_immediate():
    env = DelayedRewardBandit([0.2, 0.8], max_delay=3, seed=1, horizon=10)
    env.reset(1)
    result = env.step(1)
    assert result.info["observed_reward"] is None


def test_budget_exhaustion():
    env = BudgetConstrainedBandit([0.5, 0.5], costs=[1.0, 2.0], budget=2.0, seed=0)
    env.reset(0)
    env.step(1)
    with pytest.raises(RuntimeError):
        env.step(1)


def test_news_scenario_generalises():
    env = NewsRecommendationEnv(seed=3, horizon=30)
    ctx = env.context()
    assert env.expected_rewards(ctx).shape == (6,)
    assert np.all(env.expected_rewards(ctx) > 0)


def test_step_reuses_observed_context():
    env = ContextualBandit(seed=4, horizon=3)
    env.reset(4)
    context = env.context()
    result = env.step(0, context=context)
    assert np.allclose(result.context, context)


def test_oracle_is_optimal_when_context_is_held_fixed():
    env = EcommerceOfferEnv(seed=2, horizon=40, reward_type="conversion")
    oracle = OraclePolicy(5, expected_fn=lambda ctx: env.expected_rewards(ctx), seed=2)
    trace = run_simulation(env, oracle, horizon=40, seed=2)
    assert trace.summary()["optimal_action_rate"] == 1.0
    env.reset(2)
    context = env.context()
    decision = oracle.select(context)
    result = env.step(decision.action, context=context)
    assert np.allclose(result.context, context)
    assert result.expected_reward == result.optimal_expected_reward


def test_delayed_rewards_keep_original_context():
    env = DelayedRewardBandit([0.2, 0.8], max_delay=0, seed=1, horizon=3)
    env.reset(1)
    env.step(1)
    ready = env.pop_ready_rewards()
    assert ready
    action, reward, context = ready[0]
    assert action == 1
    assert reward in (0.0, 1.0)
    assert context is None


def test_gaussian_and_heavy_tailed_environments():
    gauss = GaussianBandit([0.0, 1.0], seed=2, horizon=40)
    trace = run_simulation(gauss, GaussianThompsonSampling(2, seed=2), horizon=40, seed=2)
    assert trace.summary()["horizon"] == 40
    heavy = HeavyTailedBandit([1.0, 1.5], seed=3)
    heavy.reset(3)
    assert heavy.step(1).reward > 0


def test_sliding_window_runs_on_a_drifting_bandit():
    env = NonStationaryBandit(
        [0.7, 0.2],
        DriftSchedule(kind="abrupt", change_points=[20], means_after=[[0.2, 0.8]]),
        seed=5,
        horizon=40,
    )
    trace = run_simulation(env, SlidingWindowUCB(2, seed=5, window=10), horizon=40, seed=5)
    assert len(trace.actions) == 40
