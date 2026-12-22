"""Each test here pins a modelling or evaluation bug that was once real."""

import json

import numpy as np
import pytest

from adaptivelab.causal import uplift as uplift_module
from adaptivelab.causal.uplift import (
    DoublyRobustLearner,
    SLearner,
    TLearner,
    qini_curve,
    qini_interval,
    split_half,
    uplift_calibration,
)
from adaptivelab.contextual.features import SENSITIVE_FEATURES
from adaptivelab.contextual.policies import LinearThompsonSampling
from adaptivelab.environments.bandits import (
    OFFERS,
    BernoulliBandit,
    ContextualBandit,
    EcommerceOfferEnv,
    InteractionBandit,
    NewsRecommendationEnv,
)
from adaptivelab.evaluation.benchmark import mean_interval, run_benchmark
from adaptivelab.evaluation.drift_validation import run_drift_validation
from adaptivelab.evaluation.objective_study import run_objective_study
from adaptivelab.evaluation.ope_validation import run_ope_validation
from adaptivelab.fairness.audit import segment_audit
from adaptivelab.monitoring.drift import PageHinkley, RewardDriftMonitor
from adaptivelab.off_policy.estimators import standard_error
from adaptivelab.off_policy.open_bandit import CampaignLog, evaluate_random_to_bts, exposure_table
from adaptivelab.policies.classical import ExploreThenCommit
from adaptivelab.policies.registry import POLICY_CATALOG, make_policy
from adaptivelab.rewards.engine import RewardSpec, compute_reward
from adaptivelab.safety.guardrails import executed_probabilities
from adaptivelab.simulation.runner import run_simulation


def test_policy_and_environment_do_not_share_a_random_stream():
    """With one shared stream, random allocation on S1 collected far more than its mean of 0.35."""
    means = [0.2, 0.35, 0.5, 0.4, 0.3]
    rewards = []
    for seed in range(60):
        trace = run_simulation(BernoulliBandit(means, seed=seed), make_policy("random", 5, seed=seed), 200, seed)
        rewards.append(np.mean(trace.rewards))
    assert np.mean(rewards) == pytest.approx(0.35, abs=0.02)


def test_simulator_and_reward_engine_agree_on_offer_economics():
    env = EcommerceOfferEnv(seed=3)
    env.reset(3)
    for _ in range(20):
        context = env.context()
        cart = context[env.FEATURES.index("cart_value")] * env.CART_SCALE
        simulated = env.expected_rewards(context) / env.conversion_probs(context)
        engine = [compute_reward(RewardSpec("net_profit"), offer, True, cart) for offer in OFFERS]
        assert np.allclose(simulated, engine)


def test_an_unconverted_order_costs_nothing():
    for reward_type in ("net_profit", "cost_adjusted"):
        assert compute_reward(RewardSpec(reward_type), "discount_10", False, 100.0) == 0.0


@pytest.mark.parametrize("reward_type", ["conversion", "net_profit"])
def test_offers_need_personalisation(reward_type):
    env = EcommerceOfferEnv(seed=1, reward_type=reward_type)
    env.reset(1)
    values = np.array([env.expected_rewards(env.context()) for _ in range(3000)])
    share = np.bincount(values.argmax(axis=1), minlength=len(OFFERS)) / len(values)
    assert share.max() < 0.7
    assert np.sum(share > 0.05) >= 4


def test_offer_context_has_no_sensitive_features():
    assert not set(EcommerceOfferEnv().feature_names) & (SENSITIVE_FEATURES | {"age", "country"})


def test_fairness_gap_sees_opposite_treatment():
    rows = [{"customer_segment": "a", "selected_action": "discount_10", "reward": 1.0}] * 5
    rows += [{"customer_segment": "b", "selected_action": "no_discount", "reward": 1.0}] * 5
    assert segment_audit(rows)["allocation_disparity"] == 1.0
    same = [{"customer_segment": s, "selected_action": "discount_10", "reward": None} for s in "ab"]
    assert segment_audit(same)["allocation_disparity"] == 0.0
    assert segment_audit([])["allocation_disparity"] == 0.0


def _uplift_data(n=6000):
    rng = np.random.default_rng(0)
    x = rng.normal(size=(n, 3))
    t = rng.integers(0, 2, size=n)
    y = 0.5 + t * (x[:, 0] > 0) + rng.normal(0, 0.3, size=n)
    return x, t, y


def test_random_scores_get_no_qini_credit():
    x, t, y = _uplift_data()
    random = qini_curve(np.random.default_rng(1).random(len(y)), t, y)
    assert random["auuc"] > 500  # the raw area looks impressive on its own
    assert abs(random["qini_coefficient"]) < 0.01
    train, test = split_half(len(y))
    model = TLearner().fit(x[train], t[train], y[train]).predict_uplift(x[test])
    assert qini_curve(model, t[test], y[test])["qini_coefficient"] > 0.05
    low, high = qini_interval(model, t[test], y[test], n_boot=40)
    assert 0 < low < high


def test_s_learner_effect_varies_with_x():
    x, t, y = _uplift_data()
    pred = SLearner().fit(x, t, y).predict_uplift(x)
    assert np.corrcoef(pred, x[:, 0])[0, 1] > 0.9


def test_calibration_reports_missing_groups_as_missing():
    rows = uplift_calibration(np.arange(4.0), np.array([1, 1, 0, 1]), np.ones(4), bins=2)
    assert rows[0]["observed"] is None
    assert rows[1]["observed"] == 0.0


def test_blocked_probability_moves_to_the_fallback():
    probs = np.array([0.1, 0.2, 0.3, 0.4])
    assert np.allclose(executed_probabilities(probs, [True, False, True, False], 0), [0.7, 0, 0.3, 0])
    assert np.allclose(executed_probabilities(probs, [False] * 4, 0), [1, 0, 0, 0])
    assert np.allclose(executed_probabilities(probs, [True] * 4, 0), probs)


@pytest.mark.parametrize("name", sorted(POLICY_CATALOG))
def test_every_policy_resumes_exactly_where_it_stopped(name):
    contextual = POLICY_CATALOG[name]["contextual"]
    dim = 4 if contextual else None
    rng = np.random.default_rng(0)
    contexts = [rng.normal(size=4) if contextual else None for _ in range(45)]
    policy = make_policy(name, 3, seed=1, context_dim=dim)
    for i, context in enumerate(contexts[:40]):
        policy.update(policy.select(context).action, float(i % 2), context)
    clone = make_policy(name, 3, seed=99, context_dim=dim)
    clone.load_state_dict(json.loads(json.dumps(policy.state_dict())))
    for i, context in enumerate(contexts[40:]):
        expected, resumed = policy.select(context), clone.select(context)
        assert expected.action == resumed.action
        assert expected.probability == pytest.approx(resumed.probability, abs=1e-5)
        assert expected.expected_reward == pytest.approx(resumed.expected_reward, abs=1e-5)
        # Keep learning: a lost optimizer state only shows up after the next updates.
        for copy in (policy, clone):
            copy.update(expected.action, float(i % 2), context)


def test_linear_thompson_scores_match_the_full_posterior():
    policy = LinearThompsonSampling(2, 3, seed=0, v=0.5)
    rng = np.random.default_rng(2)
    for _ in range(30):
        policy.update(int(rng.integers(2)), float(rng.random()), rng.normal(size=3))
    x = np.array([1.0, -0.5, 0.3])
    means, stds = policy._score_posterior(x)
    covariance = 0.25 * np.linalg.inv(policy.A[0])
    draws = rng.multivariate_normal(np.linalg.solve(policy.A[0], policy.b[0]), covariance, size=40_000) @ x
    assert means[0] == pytest.approx(draws.mean(), abs=0.01)
    assert stds[0] == pytest.approx(draws.std(), rel=0.03)


def test_benchmark_writes_only_when_asked(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = run_benchmark(["S1", "S4", "S6", "S8", "S11"], seeds=[1, 2], horizon=30)
    assert list(tmp_path.iterdir()) == []
    for scenario in ("S1", "S4", "S6", "S8", "S11"):
        rows = [row for row in result["rows"] if row["scenario"] == scenario]
        assert sum(row["best"] for row in rows) == 1
        best = next(row for row in rows if row["best"])
        assert best["mean_regret"] == min(row["mean_regret"] for row in rows)
        assert best["tied_with_best"]
    run_benchmark(["S1"], seeds=[1], horizon=10, output_dir=tmp_path / "out")
    assert (tmp_path / "out" / "benchmark_results.csv").exists()


def test_benchmark_separates_a_clear_winner():
    result = run_benchmark(["S3"], ["random", "thompson_bernoulli"], seeds=list(range(8)), horizon=300)
    row = {r["policy"]: r for r in result["rows"]}
    assert row["thompson_bernoulli"]["best"]
    assert not row["random"]["tied_with_best"]


def test_mean_interval_matches_a_known_value():
    mean, low, high = mean_interval(np.array([1.0, 2.0, 3.0]))
    assert mean == 2.0
    assert high - mean == pytest.approx(4.302653 / np.sqrt(3), rel=1e-5)
    assert mean - low == pytest.approx(high - mean)


def test_ope_validation_measures_error_against_the_simulator():
    result = run_ope_validation(replications=3)
    rows = {(r["training"], r["overlap"], r["n"], r["estimator"]): r for r in result["summary"]}
    assert len(rows) == 2 * 2 * 3 * 5
    good, poor = rows[("held_out", "good", 4000, "dr")], rows[("held_out", "poor", 4000, "dr")]
    assert good["rmse"] < 0.05
    assert poor["mean_ess_ratio"] < good["mean_ess_ratio"]


def test_random_to_bts_recovers_a_known_click_rate():
    rng = np.random.default_rng(0)
    n, items = 150_000, 6
    click_rate = np.array([0.02, 0.04, 0.06, 0.08, 0.10, 0.12])
    policy = np.array([0.02, 0.03, 0.05, 0.10, 0.30, 0.50])

    def log(probs):
        item = rng.choice(items, size=n, p=probs)
        return CampaignLog(
            hour=rng.integers(0, 168, size=n),
            item=item,
            position=rng.integers(0, 3, size=n),
            click=(rng.random(n) < click_rate[item]).astype(int),
            propensity=probs[item],
        )

    random, bts = log(np.full(items, 1 / items)), log(policy)
    assert np.allclose(exposure_table(bts, items).sum(axis=2), 1.0)
    result = evaluate_random_to_bts(random, bts)
    truth = float(policy @ click_rate)
    assert result["true_bts_click_rate"]["value"] == pytest.approx(truth, rel=0.03)
    for name in ("ips", "snips", "dr"):
        assert result["estimates"][name]["value"] == pytest.approx(truth, rel=0.05)
    assert result["estimates"]["assume_no_change"]["relative_error"] < -0.2


def test_page_hinkley_does_not_alarm_on_its_first_noisy_value():
    rng = np.random.default_rng(0)
    alarms = 0
    for _ in range(20):
        detector = PageHinkley(delta=0.05, threshold=12.0)
        alarms += any(detector.update(float(rng.random() < 0.3)).detected for _ in range(300))
    assert alarms <= 2


def test_drift_monitor_is_scale_free_and_knows_direction():
    rng = np.random.default_rng(1)
    base = np.concatenate([rng.normal(1.0, 0.5, 300), rng.normal(0.4, 0.5, 200)])
    runs = []
    for scale in (1.0, 250.0):
        monitor = RewardDriftMonitor()
        for value in base * scale:
            monitor.update(value)
        runs.append(monitor.status())
    assert [a["t"] for a in runs[0]["alarms"]] == [a["t"] for a in runs[1]["alarms"]]
    assert runs[0]["alarms"][0]["direction"] == "drop"
    assert runs[0]["alarms"][0]["t"] > 300


def test_drift_monitor_waits_for_a_baseline_with_spread():
    monitor = RewardDriftMonitor(warmup=10)
    for _ in range(100):
        assert not monitor.update(0.0).detected
    assert monitor.status()["state"] == "warming_up"


CONTEXT_ENVS = [ContextualBandit, NewsRecommendationEnv, InteractionBandit, EcommerceOfferEnv]


@pytest.mark.parametrize("make_env", CONTEXT_ENVS)
def test_sampled_rewards_average_to_the_declared_mean(make_env):
    """Regret is computed from the declared means, so rewards must really have them."""
    env = make_env(seed=2)
    context = env.context()
    expected = env.expected_rewards(context)
    for action in range(env.n_arms):
        draws = np.array([env.sample_reward(action, context) for _ in range(4000)])
        assert draws.mean() == pytest.approx(expected[action], abs=4.5 * draws.std() / np.sqrt(len(draws)) + 1e-9)


@pytest.mark.parametrize("make_env", [ContextualBandit, NewsRecommendationEnv, InteractionBandit])
def test_expected_rewards_for_a_batch_match_single_contexts(make_env):
    env = make_env(seed=5)
    contexts = env.sample_contexts(20)
    assert np.allclose(env.expected_rewards(contexts), [env.expected_rewards(x) for x in contexts])


def _regret_of_best_linear_policy(env):
    train, test = env.sample_contexts(4000), env.sample_contexts(4000)
    weights = np.linalg.lstsq(train, env.expected_rewards(train), rcond=None)[0]
    rewards = env.expected_rewards(test)
    chosen = rewards[np.arange(len(test)), (test @ weights).argmax(axis=1)]
    return float(np.mean(rewards.max(axis=1) - chosen))


def test_interaction_scenario_cannot_be_solved_by_a_linear_policy():
    """S5 and S13 are nonlinear in name, but a linear policy is nearly optimal on them."""
    assert _regret_of_best_linear_policy(ContextualBandit(seed=1, nonlinear=True)) < 0.02
    assert _regret_of_best_linear_policy(InteractionBandit(seed=1)) > 0.08


def test_doubly_robust_learner_never_scores_its_own_training_rows(monkeypatch):
    class Recorder:
        def __init__(self, **_):
            self.seen = set()

        def fit(self, x, y):
            self.seen = set(x[:, 0])
            return self

        def predict(self, x):
            assert not self.seen & set(x[:, 0])
            return np.zeros(len(x))

    monkeypatch.setattr(uplift_module, "GradientBoostingRegressor", Recorder)
    x, t, y = _uplift_data(300)
    pred = DoublyRobustLearner().fit(x, t, y).predict_uplift(x)
    assert np.isfinite(pred).all()


def test_clustered_error_sees_repeated_rows():
    values = np.random.default_rng(0).normal(size=400)
    repeated, groups = np.repeat(values, 9), np.repeat(np.arange(400), 9)
    assert standard_error(repeated) == pytest.approx(standard_error(values) / 3, rel=0.01)
    assert standard_error(repeated, groups) == pytest.approx(standard_error(values), rel=0.01)
    with pytest.raises(ValueError):
        standard_error(values, np.zeros(400))


def test_drift_study_reports_alarms_before_the_change():
    rows = run_drift_validation(replications=2)["rows"]
    assert all(0.0 <= row["early_alarm_rate"] <= 1.0 for row in rows)


def test_objective_study_judges_both_learners_on_both_measures(monkeypatch):
    monkeypatch.setattr("adaptivelab.evaluation.objective_study.HORIZONS", (40, 80))
    result = run_objective_study(replications=2)
    at = {(row["horizon"], row["policy"]): row for row in result["rows"]}
    assert at[(80, "best_net_profit")]["profit"][0] >= at[(80, "best_conversion")]["profit"][0]
    assert at[(80, "best_conversion")]["conversion"][0] >= at[(80, "best_net_profit")]["conversion"][0]


def test_causal_forest_gives_the_same_answer_every_time():
    pytest.importorskip("econml")
    from adaptivelab.causal.uplift import CausalForestProxy

    rng = np.random.default_rng(0)
    x = rng.normal(size=(20_000, 8))
    treatment = rng.integers(0, 2, len(x))
    y = (rng.random(len(x)) < 0.1 + 0.05 * treatment * (x[:, 0] > 0)).astype(float)
    first, *repeats = [CausalForestProxy().fit(x, treatment, y).predict_uplift(x[:500]) for _ in range(3)]
    for again in repeats:
        assert np.array_equal(first, again)


@pytest.mark.parametrize("name", sorted(POLICY_CATALOG))
def test_history_saved_in_steps_equals_the_full_state(name):
    """The API saves the compact state plus the new rows, and another process follows along."""
    contextual = POLICY_CATALOG[name]["contextual"]
    dim = 4 if contextual else None
    rng = np.random.default_rng(0)
    policy, follower = (make_policy(name, 3, seed=seed, context_dim=dim) for seed in (1, 99))
    lengths: list[int] = []
    for i in range(60):
        context = rng.normal(size=4) if contextual else None
        decision = policy.select(context)
        assert decision.estimates.shape == (3,)
        assert decision.expected_reward == decision.estimates[decision.action]
        policy.update(decision.action, float(i % 2), context)
        if i % 20 == 19:
            added = json.loads(json.dumps(policy.history_since(lengths)))
            lengths = [old + len(rows) for old, rows in zip(lengths or [0] * len(added), added, strict=True)]
            follower.load_state_dict(json.loads(json.dumps(policy.compact_state())))
            follower.extend_history(added)
            assert json.dumps(follower.state_dict()) == json.dumps(policy.state_dict())
            context = rng.normal(size=4) if contextual else None
            assert np.array_equal(follower.select(context).estimates, policy.select(context).estimates)


@pytest.mark.parametrize("name", [name for name in POLICY_CATALOG if name != "equal"])
@pytest.mark.parametrize("rewards", [[], [1.0, 1.0, 1.0, 1.0], [1.0, 1.0, 0.0, 0.0]])
def test_logged_probability_is_how_often_the_arm_is_drawn(name, rewards):
    """Tied arms are drawn at random, so the log may not claim the drawn one was certain."""
    context = np.array([1.0, 0.3, -0.2, 0.5])
    policy = make_policy(name, 4, seed=5, context_dim=4)
    for action, reward in enumerate(rewards):
        policy.update(action, reward, context)
    draws = 1500
    counts = np.zeros(4)
    for _ in range(draws):
        decision = policy.select(context)
        counts[decision.action] += 1
        assert decision.probability == decision.probabilities[decision.action]
    assert np.allclose(counts / draws, decision.probabilities, atol=0.06)


def test_explore_then_commit_logs_the_draw_that_breaks_a_tie():
    policy = ExploreThenCommit(3, seed=1, explore_per_arm=1)
    for action, reward in enumerate([1.0, 0.0, 1.0]):
        policy.update(action, reward)
    commit, later = policy.select(), policy.select()
    assert commit.probabilities.tolist() == [0.5, 0.0, 0.5]
    assert later.action == commit.action and later.probability == 1.0
