"""Each test here pins a serving bug that was once real."""

from concurrent.futures import ThreadPoolExecutor

import pytest

from app.api import routes
from app.core.db import SessionLocal
from app.models.entities import Decision, MonitoringEvent, RewardEvent
from app.services import runtime

API = "/api/v1"
CONTEXT = {
    "customer_tenure_days": 180,
    "purchase_frequency": 4,
    "cart_value": 100.0,
    "device_type": "mobile",
    "customer_segment": "returning",
    "historical_spending": 800,
    "previous_campaign_response": 0.4,
    "session_activity": 0.7,
}


def start(client, policy="linucb_epsilon", reward_type="net_profit"):
    response = client.post(
        f"{API}/experiments", json={"name": "t", "policy_name": policy, "reward_type": reward_type}
    )
    assert response.status_code == 200, response.text
    experiment_id = response.json()["id"]
    client.post(f"{API}/experiments/{experiment_id}/start")
    return experiment_id


def decide(client, experiment_id, **extra):
    response = client.post(
        f"{API}/decisions",
        json={"experiment_id": experiment_id, "user_id": "u", "context": CONTEXT, **extra},
    )
    assert response.status_code == 200, response.text
    return response.json()


def reward(client, decision, **body):
    return client.post(f"{API}/decisions/{decision['decision_id']}/reward", json=body)


def test_concurrent_duplicate_rewards_update_the_policy_once(client):
    experiment_id = start(client, "ucb1")
    for _ in range(5):
        decision = decide(client, experiment_id)
        with ThreadPoolExecutor(8) as pool:
            futures = [pool.submit(reward, client, decision, converted=True, revenue=100) for _ in range(8)]
            responses = [future.result() for future in futures]
        assert {r.status_code for r in responses} == {200}
        assert [r.json()["status"] for r in responses].count("accepted") == 1
    assert runtime.ACTIVE_POLICIES[experiment_id].t == 5


def test_concurrent_requests_with_one_key_make_one_decision(client):
    experiment_id = start(client, "random")
    with ThreadPoolExecutor(8) as pool:
        ids = set(pool.map(lambda _: decide(client, experiment_id, idempotency_key="k")["decision_id"], range(8)))
    assert len(ids) == 1


def test_idempotency_keys_belong_to_one_experiment(client):
    first, second = start(client, "random"), start(client, "random")
    a = decide(client, first, idempotency_key="k")
    b = decide(client, second, idempotency_key="k")
    assert a["decision_id"] != b["decision_id"]


@pytest.mark.parametrize("body", [{}, {"clicked": True}, {"converted": True}])
def test_incomplete_outcome_leaves_the_reward_pending(client, body):
    experiment_id = start(client)
    decision = decide(client, experiment_id)
    assert reward(client, decision, **body).status_code == 422
    with SessionLocal() as db:
        assert db.query(RewardEvent).count() == 0
    assert client.get(f"{API}/monitoring/metrics").json()["pending_rewards"] == 1
    # The real outcome can still arrive later.
    assert reward(client, decision, converted=False).json() == {
        "status": "accepted",
        "reward": 0.0,
        "drift_detected": False,
    }


def test_exhausted_budget_logs_the_fallback_with_probability_one(client):
    experiment_id = start(client, "random")
    runtime.GUARDRAILS.state.spent = runtime.GUARDRAILS.config.max_discount_budget
    decisions = [decide(client, experiment_id) for _ in range(40)]
    assert {d["selected_action"] for d in decisions} == {"no_discount"}
    assert {d["action_probability"] for d in decisions} == {1.0}
    assert {d["decision_reason"] for d in decisions} == {"random", "guardrail_budget"}


def test_partly_blocked_offers_add_their_probability_to_the_fallback(client):
    experiment_id = start(client, "random")
    # 4.5 left: the loyalty reward (4.0) fits, everything dearer does not.
    config = runtime.GUARDRAILS.config
    seen = {}
    for _ in range(60):
        runtime.GUARDRAILS.state.spent = config.max_discount_budget - 4.5
        decision = decide(client, experiment_id)
        seen[decision["selected_action"]] = decision["action_probability"]
    assert seen == {"no_discount": pytest.approx(0.8), "loyalty_reward": pytest.approx(0.2)}


def test_budget_survives_a_restart(client):
    experiment_id = start(client, "random")
    for _ in range(20):
        decide(client, experiment_id)
    spent = runtime.GUARDRAILS.state.spent
    assert spent > 0
    runtime.reset_memory()
    with SessionLocal() as db:
        runtime.restore_guardrails(db)
    assert runtime.GUARDRAILS.state.spent == pytest.approx(spent)
    assert runtime.GUARDRAILS.state.decisions == 20


@pytest.mark.parametrize(
    "body",
    [
        {"policy_name": "nope"},
        {"policy_name": "thompson_bernoulli", "reward_type": "net_profit"},
        {"policy_name": "linucb", "reward_type": "nope"},
        {"name": "   "},
    ],
)
def test_impossible_experiments_are_rejected_up_front(client, body):
    assert client.post(f"{API}/experiments", json={"name": "x", **body}).status_code == 422


def test_unit_reward_policy_rejects_a_raw_reward_above_one(client):
    experiment_id = start(client, "thompson_bernoulli", "conversion")
    decision = decide(client, experiment_id)
    assert reward(client, decision, reward=40.0).status_code == 422
    assert reward(client, decision, converted=True).json()["reward"] == 1.0


@pytest.mark.parametrize("policy", ["logistic_contextual", "supervised_explorer", "bootstrapped_neural"])
def test_learned_state_survives_a_restart(client, policy):
    experiment_id = start(client, policy, "conversion")
    for i in range(30):
        reward(client, decide(client, experiment_id), converted=i % 3 == 0)
    before = runtime.ACTIVE_POLICIES[experiment_id]
    runtime.reset_memory()
    decide(client, experiment_id)
    after = runtime.ACTIVE_POLICIES[experiment_id]
    assert after is not before
    assert after.t == before.t == 30
    if policy == "bootstrapped_neural":
        assert [len(m.buffer_y) for m in after.members] == [len(m.buffer_y) for m in before.members]
    else:
        assert after.ys == before.ys


def _send_rewards(client, experiment_id, values):
    return [reward(client, decide(client, experiment_id), reward=v).json()["drift_detected"] for v in values]


def test_drift_detector_watches_the_real_reward_stream(client):
    experiment_id = start(client, "random", "conversion")
    assert client.get(f"{API}/monitoring/drift").json() == {
        "detected": False,
        "experiments": [],
        "note": client.get(f"{API}/monitoring/drift").json()["note"],
    }
    good = [1.0, 0.0] * 60
    assert not any(_send_rewards(client, experiment_id, good))
    assert client.get(f"{API}/monitoring/drift").json()["experiments"][0]["state"] == "stable"

    assert any(_send_rewards(client, experiment_id, [0.0] * 60))
    report = client.get(f"{API}/monitoring/drift", params={"experiment_id": experiment_id}).json()
    assert report["detected"]
    row = report["experiments"][0]
    assert row["state"] == "drift_drop"
    assert row["alarms"][0]["t"] > 120
    assert row["series"][-1]["rolling_mean"] < row["series"][0]["rolling_mean"]
    events = client.get(f"{API}/monitoring/alerts").json()["drift"]
    assert events[0]["experiment_id"] == experiment_id
    assert events[0]["direction"] == "drop"

    # A restart rebuilds the detector from stored rewards and does not repeat the alert.
    runtime.reset_memory()
    again = client.get(f"{API}/monitoring/drift", params={"experiment_id": experiment_id}).json()
    assert again["experiments"][0] == row
    with SessionLocal() as db:
        assert db.query(MonitoringEvent).count() == 1
        assert db.query(Decision).count() == db.query(RewardEvent).count()


def test_dashboard_benchmark_does_not_touch_published_results(client, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    run = client.post(f"{API}/evaluation/benchmark", json={"scenarios": ["S1"], "horizon": 40, "seeds": [1, 2]}).json()
    assert client.get(f"{API}/evaluation/benchmark/{run['id']}").json()["status"] == "completed"
    assert not (tmp_path / "artifacts").exists()
    assert client.post(f"{API}/evaluation/benchmark", json={"scenarios": ["S99"]}).status_code == 422


def test_simulation_inputs_are_checked(client):
    def simulate(**body):
        return client.post(f"{API}/simulations", json={"horizon": 60, **body})

    assert simulate(algorithm="nope").status_code == 422
    assert simulate(algorithm="linucb", environment="bernoulli").status_code == 422
    assert simulate(algorithm="kl_ucb", environment="ecommerce", reward_type="net_profit").status_code == 422
    assert simulate(horizon=10**9).status_code == 422
    spent = simulate(algorithm="ucb1", environment="budget", budget=5)
    assert spent.status_code == 200
    assert spent.json()["results"]["stopped_early"]


def test_simulated_drift_turns_the_best_option_into_the_worst(client, monkeypatch):
    """Reversing the default rates left the best option in the middle, so nothing changed for it."""
    after = []
    real = routes.DriftSchedule
    monkeypatch.setattr(routes, "DriftSchedule", lambda **kwargs: after.extend(kwargs["means_after"]) or real(**kwargs))
    before = [0.2, 0.35, 0.5, 0.4, 0.3]
    body = {"algorithm": "ucb1", "drift": "abrupt", "horizon": 60, "means": before}
    assert client.post(f"{API}/simulations", json=body).status_code == 200
    assert after[0].index(min(after[0])) == before.index(max(before))
    assert after[0].index(max(after[0])) == before.index(min(before))


def test_off_policy_endpoint_reports_the_true_value(client):
    body = client.post(f"{API}/evaluation/off-policy", json={"n": 1000, "seed": 4}).json()
    assert body["diagnostics"]["ess_ratio"] < 0.99  # the target differs from the logging policy
    low, high = body["intervals"]["dr"]
    assert low < body["dr"] < high
    assert abs(body["dr"] - body["true_value"]) < 0.1


def test_uplift_endpoint_scores_held_out_rows(client):
    body = client.post(f"{API}/evaluation/uplift", json={"n": 2000}).json()
    assert body["n_held_out"] == 1000
    assert body["qini_coefficient"] > 0


def test_neural_policies_are_refused_without_pytorch(client, monkeypatch):
    """The Docker image has no PyTorch. Simulations and off-policy runs used to answer 500 there."""
    monkeypatch.setattr("adaptivelab.neural.policy.torch", None)
    name = "neural_epsilon_greedy"
    for path, body in (
        ("/experiments", {"name": "t", "policy_name": name}),
        ("/simulations", {"algorithm": name, "environment": "contextual", "horizon": 20}),
        ("/evaluation/off-policy", {"target_policy": name}),
    ):
        response = client.post(f"{API}{path}", json=body)
        assert response.status_code == 422, path
        assert "PyTorch" in response.json()["detail"]


@pytest.mark.parametrize("value", ["inf", "-inf", "nan", "abc", [1]])
def test_unusable_numbers_are_refused(client, value):
    """Non-finite text used to pass the feature pipeline and crash the policy with a 500."""
    body = {"experiment_id": start(client, "linucb"), "user_id": "u", "context": {**CONTEXT, "cart_value": value}}
    assert client.post(f"{API}/decisions", json=body).status_code == 422


def test_one_absurd_customer_does_not_break_the_experiment(client):
    experiment_id = start(client, "linucb_epsilon")
    body = {"experiment_id": experiment_id, "user_id": "u", "context": {**CONTEXT, "cart_value": 1e308}}
    decision = client.post(f"{API}/decisions", json=body).json()
    assert reward(client, decision, reward=1e308).status_code == 422
    assert reward(client, decision, reward=10.0).status_code == 200
    for _ in range(10):
        assert abs(decide(client, experiment_id)["expected_reward"]) < 100


def test_guardrails_do_not_alarm_on_a_handful_of_customers(client):
    def alerts():
        return client.get(f"{API}/monitoring/alerts").json()["alerts"]

    experiment_id = start(client, "random", "conversion")
    reward(client, decide(client, experiment_id), converted=False)
    for _ in range(60):
        reward(client, decide(client, experiment_id), converted=False)
    # With a limit of 2%, 60 customers without a sale are still plausible.
    assert "conversion" not in alerts()


def test_clicks_do_not_count_as_lost_orders(client):
    """A click experiment never reports orders. Unknown is not the same as not converted."""
    experiment_id = start(client, "random", "ctr")
    for _ in range(60):
        reward(client, decide(client, experiment_id), clicked=True)
    status = client.get(f"{API}/monitoring/alerts").json()
    assert "conversion" not in status["alerts"]
    assert status["guardrails"]["conversion"] is None


def test_outcome_counters_survive_a_restart(client):
    profit, clicks = start(client, "random"), start(client, "random", "ctr")
    for i in range(12):
        reward(client, decide(client, profit), converted=i % 2 == 0, revenue=100)
        reward(client, decide(client, profit), reward=float(i % 3))
        reward(client, decide(client, clicks), clicked=True)
    before = runtime.GUARDRAILS.state
    runtime.reset_memory()
    with SessionLocal() as db:
        runtime.restore_guardrails(db)
    after = runtime.GUARDRAILS.state
    row = after.outcomes[profit]
    assert (row.conversions, row.conversions_known, row.profits_known) == (6 + 8, 24, 24)
    assert after.outcomes[clicks].conversions_known == 0
    assert row.profit == pytest.approx(before.outcomes[profit].profit)
    assert row.breach(runtime.GUARDRAILS.config) == before.outcomes[profit].breach(runtime.GUARDRAILS.config)


def test_age_and_country_never_reach_the_policy(client):
    """They may be sent for a fairness check, but the served decision must not depend on them."""
    base = runtime.PIPE.transform_row(CONTEXT)
    for extra in ({"country": "DE"}, {"country": "TR", "customer_age_group": "18-24"}, {"customer_age_group": "65+"}):
        assert (runtime.PIPE.transform_row({**CONTEXT, **extra}) == base).all()


def test_api_benchmarks_are_recorded_in_mlflow(client, tmp_path, monkeypatch):
    """The old default store was refused by MLflow, and the failure was only visible in the log."""
    mlflow = pytest.importorskip("mlflow")
    uri = f"sqlite:///{tmp_path}/mlflow.db"
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("app.core.config.settings.mlflow_tracking_uri", uri)
    run = client.post(f"{API}/evaluation/benchmark", json={"scenarios": ["S1"], "horizon": 20, "seeds": [1]}).json()
    mlflow.set_tracking_uri(uri)
    logged = mlflow.search_runs(search_all_experiments=True)
    assert logged["tags.mlflow.runName"].tolist() == [run["id"]]
    assert "metrics.regret_S1_random" in logged.columns


def test_default_tracking_store_is_one_mlflow_accepts():
    from app.core.config import Settings

    assert Settings.model_fields["mlflow_tracking_uri"].default.startswith("sqlite:")
