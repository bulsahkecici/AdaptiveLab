import json

import numpy as np
import pytest

from adaptivelab.monitoring.drift import RewardDriftMonitor
from adaptivelab.policies.registry import make_policy
from adaptivelab.safety.guardrails import (
    ALL_EXPERIMENTS,
    GuardrailConfig,
    GuardrailEngine,
    with_exploration_floor,
)
from adaptivelab.serving.rollout import (
    CANDIDATE,
    CHAMPION,
    GateClosed,
    LoggedDecision,
    StagedRollout,
    guardrail_validation,
    offline_evaluation,
    rehearse,
    synthetic_validation,
)


def test_a_clear_breach_stops_only_that_experiment():
    engine = GuardrailEngine(GuardrailConfig(min_conversion=0.2))
    reasons = [engine.record_reward(False, None, "a") for _ in range(60)]
    assert reasons.count("conversion") == 1
    assert engine.check_action("free_shipping", 1.0, "a") == (False, "conversion")
    assert engine.check_action("free_shipping", 1.0, "b") == (True, "ok")
    engine.reset("a")
    assert engine.stopped("a") is None
    assert engine.record_reward(False, None, "a") is None


def test_losing_money_and_slow_decisions_stop_serving():
    engine = GuardrailEngine(GuardrailConfig(min_net_profit=-1.0, max_latency_ms=100))
    rng = np.random.default_rng(0)
    for value in rng.normal(-5, 2, 60):
        engine.record_reward(None, float(value), "a")
    assert engine.stopped("a") == "net_profit"
    assert engine.stopped("b") is None
    for _ in range(60):
        engine.record_decision("no_discount", False, 500.0, 0.0)
    assert engine.stopped("b") == "latency"
    engine.reset(ALL_EXPERIMENTS)
    assert engine.stopped("b") is None


def test_guardrail_state_survives_json():
    engine = GuardrailEngine()
    engine.record_decision("coupon", True, 3.0, 5.0)
    engine.record_reward(True, 12.0, "a")
    copy = GuardrailEngine()
    copy.load_state_dict(json.loads(json.dumps(engine.state_dict())))
    assert copy.status() == engine.status()
    assert copy.state == engine.state


def test_exploration_floor_logs_the_probability_it_samples_with():
    rng = np.random.default_rng(0)
    one_hot, allowed = np.array([0.0, 1.0, 0.0, 0.0]), np.array([True, True, True, False])
    draws = [with_exploration_floor(1, one_hot, allowed, 0.3, rng) for _ in range(40_000)]
    probabilities = draws[0][1]
    assert np.allclose(probabilities, [0.1, 0.8, 0.1, 0.0])
    served = np.bincount([action for action, _, _ in draws], minlength=4) / len(draws)
    assert np.allclose(served, probabilities, atol=0.01)
    # A policy that already explores enough is left alone.
    enough = np.array([0.1, 0.8, 0.1, 0.0])
    assert with_exploration_floor(1, enough, allowed, 0.3, rng) == (1, pytest.approx(enough), False)


def test_drift_monitor_state_survives_json():
    rng = np.random.default_rng(1)
    monitor, copy = RewardDriftMonitor(), RewardDriftMonitor()
    for value in rng.random(200):
        monitor.update(value)
    copy.load_state_dict(json.loads(json.dumps(monitor.state_dict())))
    tail = [0.0] * 200
    assert [monitor.update(v).detected for v in tail] == [copy.update(v).detected for v in tail]
    assert copy.status() == monitor.status()


def test_customers_keep_their_policy_and_shares_match():
    rollout = StagedRollout("r")
    assert {rollout.assign(str(i)) for i in range(1000)} == {CHAMPION}
    rollout._start_stage("canary")
    first = [rollout.assign(str(i)) for i in range(20_000)]
    assert first == [rollout.assign(str(i)) for i in range(20_000)]
    assert first.count(CANDIDATE) / len(first) == pytest.approx(0.1, abs=0.01)
    # Whoever had the candidate in the canary keeps it in the ramp.
    rollout._start_stage("ramp")
    assert all(rollout.assign(str(i)) == CANDIDATE for i, variant in enumerate(first) if variant == CANDIDATE)


def test_rollout_waits_for_evidence_and_drops_a_bad_candidate():
    rng = np.random.default_rng(0)
    rollout = StagedRollout("r", min_outcomes=100)
    with pytest.raises(GateClosed, match="0 of 100"):
        rollout.advance()
    for _ in range(100):
        rollout.record_outcome(CHAMPION, float(rng.random() < 0.3))
    assert rollout.advance() == "canary"
    rollout = StagedRollout.from_state(json.loads(json.dumps(rollout.state_dict())))
    rolled_back = False
    for _ in range(400):
        rollout.record_outcome(CHAMPION, float(rng.random() < 0.4))
        rolled_back = rolled_back or rollout.record_outcome(CANDIDATE, 0.0)
        if rolled_back:
            break
    assert rolled_back and rollout.stage == "rolled_back" and not rollout.active
    assert [entry["stage"] for entry in rollout.history] == ["shadow", "canary"]
    with pytest.raises(GateClosed):
        rollout.advance()


def test_offline_evaluation_rejects_a_bad_policy_and_admits_when_it_cannot_tell():
    rng = np.random.default_rng(0)
    value = np.array([0.8, 0.1, 0.1, 0.1, 0.1])

    def log(probabilities):
        actions = rng.choice(5, 4000, p=probabilities)
        return [LoggedDecision(None, int(a), float(rng.random() < value[a]), float(probabilities[a])) for a in actions]

    mostly_best = np.array([0.6, 0.1, 0.1, 0.1, 0.1])
    bad = offline_evaluation(lambda: make_policy("equal", 5), log(mostly_best))
    good = offline_evaluation(lambda: make_policy("greedy", 5), log(mostly_best))
    assert not bad["passed"] and "worse" in bad["reason"]
    assert good["passed"] and good["conclusive"]
    assert good["estimate"][0] == pytest.approx(0.8, abs=0.05)
    never_best = np.array([0.002, 0.2495, 0.2495, 0.2495, 0.2495])
    unknown = offline_evaluation(lambda: make_policy("greedy", 5), log(never_best))
    assert unknown["passed"] and not unknown["conclusive"]
    first_half = [LoggedDecision(None, i % 5, float(i % 5 == 0), 0.2) for i in range(200)]
    without_best = [LoggedDecision(None, 1 + i % 4, 0.0, 0.2) for i in range(200)]
    no_overlap = offline_evaluation(lambda: make_policy("greedy", 5), first_half + without_best)
    assert no_overlap["effective_rows"] == 0 and no_overlap["passed"] and not no_overlap["conclusive"]
    assert not offline_evaluation(lambda: make_policy("greedy", 5), log(mostly_best)[:50])["passed"]


def test_validation_separates_a_learner_from_random_offers():
    assert synthetic_validation("linucb", "conversion", seeds=8, customers=1500)["passed"]
    assert not synthetic_validation("random", "conversion", seeds=8, customers=500)["passed"]
    assert guardrail_validation("linucb", "conversion")["passed"]


def test_rehearsal_runs_every_stage_or_says_where_it_stopped():
    good = rehearse("linucb", reward_type="conversion")
    assert good["completed"], good
    assert {stage["status"] for stage in good["stages"]} <= {"passed", "inconclusive"}
    bad = rehearse("random", reward_type="conversion")
    assert not bad["completed"]
    statuses = [stage["status"] for stage in bad["stages"]]
    assert "failed" in statuses
    assert set(statuses[statuses.index("failed") + 1 :]) == {"not_run"}


def test_rollout_study_catches_a_bad_candidate_and_spares_an_equal_one():
    from adaptivelab.evaluation import rollout_validation as study

    ends = {effect: [study._rollout(("conversion", effect, seed))[0] for seed in range(12)] for effect in (0.0, -0.5)}
    assert ends[0.0].count("completed") >= 10
    assert ends[-0.5].count("rolled_back") == 12
    assert [study._guardrail((2.0, seed)) for seed in range(10)] == [None] * 10
    assert all(study._guardrail((0.25, seed)) for seed in range(10))


def test_guardrail_budget_and_kill_switch():
    engine = GuardrailEngine(GuardrailConfig(max_discount_budget=5.0))
    engine.state.spent = 5.0
    allowed, reason = engine.check_action("discount_10", 2.0)
    assert allowed is False
    assert reason == "budget"
    engine.config.kill_switch = True
    allowed, reason = engine.check_action("no_discount", 0.0)
    assert reason == "kill_switch"
