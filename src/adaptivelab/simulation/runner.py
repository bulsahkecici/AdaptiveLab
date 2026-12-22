"""Online simulation loop."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from adaptivelab.environments.bandits import BudgetExhausted, DelayedRewardBandit
from adaptivelab.environments.base import BanditEnvironment
from adaptivelab.policies.base import Policy


@dataclass
class SimulationTrace:
    rewards: list[float] = field(default_factory=list)
    expected: list[float] = field(default_factory=list)
    optimal: list[float] = field(default_factory=list)
    actions: list[int] = field(default_factory=list)
    regrets: list[float] = field(default_factory=list)
    exploration: list[bool] = field(default_factory=list)
    contexts: list[list[float] | None] = field(default_factory=list)
    probabilities: list[float] = field(default_factory=list)
    stopped_early: bool = False

    def summary(self) -> dict[str, Any]:
        rewards = np.asarray(self.rewards, dtype=float)
        regrets = np.asarray(self.regrets, dtype=float)
        actions = np.asarray(self.actions, dtype=int)
        n_arms = int(actions.max() + 1) if len(actions) else 0
        freq = np.bincount(actions, minlength=n_arms).astype(float)
        if freq.sum():
            freq = freq / freq.sum()
        return {
            "horizon": len(self.rewards),
            "stopped_early": self.stopped_early,
            "cumulative_reward": float(rewards.sum()) if len(rewards) else 0.0,
            "mean_reward": float(rewards.mean()) if len(rewards) else 0.0,
            "cumulative_pseudo_regret": float(regrets.sum()) if len(regrets) else 0.0,
            "optimal_action_rate": float(
                np.mean(np.isclose(self.expected, self.optimal)) if self.expected else 0.0
            ),
            "exploration_rate": float(np.mean(self.exploration)) if self.exploration else 0.0,
            "action_frequency": freq.tolist(),
            "cumulative_reward_curve": np.cumsum(rewards).tolist() if len(rewards) else [],
            "cumulative_regret_curve": np.cumsum(regrets).tolist() if len(regrets) else [],
        }


def run_simulation(
    env: BanditEnvironment,
    policy: Policy,
    horizon: int | None = None,
    seed: int | None = None,
) -> SimulationTrace:
    env.reset(seed)
    steps = horizon or env.horizon
    trace = SimulationTrace()
    delayed = env if isinstance(env, DelayedRewardBandit) else None
    for _ in range(steps):
        context = env.context()
        decision = policy.select(context)
        try:
            result = env.step(decision.action, context=context)
        except BudgetExhausted:
            trace.stopped_early = True
            break
        if delayed is not None:
            for action, reward, delayed_context in delayed.pop_ready_rewards():
                policy.update(action, reward, delayed_context)
        else:
            policy.update(decision.action, result.reward, context)
        regret = result.optimal_expected_reward - result.expected_reward
        trace.rewards.append(result.reward)
        trace.expected.append(result.expected_reward)
        trace.optimal.append(result.optimal_expected_reward)
        trace.actions.append(decision.action)
        trace.regrets.append(regret)
        trace.exploration.append(decision.exploration)
        trace.contexts.append(None if context is None else context.tolist())
        trace.probabilities.append(decision.probability)
    # Rewards still in flight at the end stay pending. They are not written as zero.
    return trace
