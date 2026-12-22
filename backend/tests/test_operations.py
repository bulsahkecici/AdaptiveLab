"""Guardrail limits, policy validation, staged rollout, API keys, and several processes."""

import json
from itertools import count
from types import SimpleNamespace

import fakeredis
import numpy as np
import pytest
from test_serving_regressions import API, CONTEXT, decide, reward, start

from app.core.config import Settings, settings
from app.core.db import SessionLocal
from app.models.entities import (
    Decision,
    MonitoringEvent,
    PolicyHistory,
    PolicyState,
    RolloutDecision,
)
from app.services import runtime
from app.services.coordination import LocalCoordinator, RedisCoordinator, StateUnavailable

ADMIN, SERVING = "a" * 32, "s" * 32


def restart():
    runtime.reset_memory()
    with SessionLocal() as db:
        runtime.restore_guardrails(db)


# --- guardrails ---------------------------------------------------------------


def test_limits_and_kill_switch_are_set_through_the_api_and_survive_a_restart(client):
    experiment_id = start(client, "random")
    assert client.put(f"{API}/guardrails", json={}).status_code == 422
    assert client.put(f"{API}/guardrails", json={"min_conversion": 2}).status_code == 422
    client.put(f"{API}/guardrails", json={"max_discount_budget": 123.0})
    status = client.put(f"{API}/guardrails", json={"kill_switch": True}).json()
    assert status["breaches"] == ["kill_switch"]
    restart()
    assert client.get(f"{API}/guardrails").json()["limits"]["max_discount_budget"] == 123.0
    stopped = [decide(client, experiment_id) for _ in range(10)]
    assert {(d["selected_action"], d["action_probability"], d["decision_reason"]) for d in stopped} == {
        ("no_discount", 1.0, "guardrail_kill_switch")
    }
    client.put(f"{API}/guardrails", json={"kill_switch": False})
    assert len({decide(client, experiment_id)["selected_action"] for _ in range(30)}) > 1


def test_a_failing_experiment_is_stopped_until_someone_resets_it(client):
    client.put(f"{API}/guardrails", json={"min_conversion": 0.2})
    failing, healthy = start(client, "random", "conversion"), start(client, "random", "conversion")
    for _ in range(60):
        reward(client, decide(client, failing), converted=False)
    assert client.get(f"{API}/monitoring/alerts").json()["guardrails"]["tripped"] == {failing: "conversion"}
    for _ in range(2):  # before and after a restart
        assert decide(client, failing)["decision_reason"] == "guardrail_conversion"
        assert not decide(client, healthy)["decision_reason"].startswith("guardrail")
        restart()
    assert client.post(f"{API}/guardrails/reset", json={"scope": healthy}).status_code == 422
    assert client.post(f"{API}/guardrails/reset", json={"scope": failing}).json()["tripped"] == {}
    for _ in range(2):  # old outcomes must not trip it again, not even together with a new one
        decision = decide(client, failing)
        assert not decision["decision_reason"].startswith("guardrail")
        reward(client, decision, converted=False)
        restart()
    assert client.get(f"{API}/guardrails").json()["tripped"] == {}
    with SessionLocal() as db:
        assert db.query(MonitoringEvent).filter_by(kind="guardrail_trip").count() == 1


def test_a_deterministic_policy_still_logs_usable_probabilities(client):
    experiment_id = start(client, "linucb", "conversion")
    # Before any reward the five offers are tied, so each one is drawn equally often.
    assert decide(client, experiment_id)["action_probability"] == pytest.approx(0.2)
    for _ in range(40):
        decision = decide(client, experiment_id)
        reward(client, decision, converted=decision["selected_action"] == "no_discount")
    decisions = [decide(client, experiment_id) for _ in range(150)]
    # 5% spread over five offers, and the rest on the policy's own choice.
    assert {round(d["action_probability"], 4) for d in decisions} == {0.96, 0.01}
    assert {d["decision_reason"] for d in decisions} == {"policy", "exploration_floor"}


# --- registry and rollout -------------------------------------------------------


@pytest.fixture()
def quick_validation(monkeypatch):
    """The real check takes seconds and has its own test. Here only its verdict matters.

    The rollout id decides who gets the candidate. Fixed ids keep chance out of these tests.
    """
    verdict = {"passed": True}
    ids = (SimpleNamespace(hex=f"{i:010d}") for i in count())
    monkeypatch.setattr("app.services.rollouts.uuid", SimpleNamespace(uuid4=lambda: next(ids)))
    monkeypatch.setattr(
        "app.services.rollouts.validate_policy", lambda name, reward_type: {**verdict, "reward_type": reward_type}
    )
    return verdict


def register(client, name, reward_type="conversion"):
    policy = client.post(f"{API}/policies", json={"name": name}).json()
    response = client.post(f"{API}/policies/{policy['id']}/validate", json={"reward_type": reward_type})
    assert response.status_code == 200, response.text
    return policy["id"]


def serve(client, experiment_id, n, sold=lambda decision, i: i % 4 == 0):
    decisions = []
    for i in range(n):
        body = {"experiment_id": experiment_id, "user_id": f"u{i}", "context": CONTEXT}
        decision = client.post(f"{API}/decisions", json=body).json()
        reward(client, decision, converted=bool(sold(decision, i)))
        decisions.append(decision)
    return decisions


def begin(client, candidate="ucb1", champion="random"):
    experiment_id = start(client, champion, "conversion")
    serve(client, experiment_id, 220)
    policy_id = register(client, candidate)
    response = client.post(f"{API}/experiments/{experiment_id}/rollout", json={"policy_id": policy_id, "min_outcomes": 50, "margin": 1})
    assert response.status_code == 200, response.text
    return experiment_id, policy_id


def move(client, experiment_id, action):
    return client.post(f"{API}/experiments/{experiment_id}/rollout/{action}")


def status_of(client, policy_id):
    return client.get(f"{API}/policies/{policy_id}").json()["status"]


def test_validation_runs_for_real_and_rejects_random_offers(client):
    policy_id = register(client, "random")
    body = client.get(f"{API}/policies/{policy_id}").json()
    assert body["status"] == "REJECTED"
    assert body["evaluation"]["checks"]["guardrail_validation"]["passed"]
    assert not body["evaluation"]["checks"]["synthetic_validation"]["passed"]
    assert client.post(f"{API}/policies", json={"name": "nope"}).status_code == 422


def test_a_policy_cannot_skip_a_step(client, quick_validation):
    experiment_id = start(client, "random", "conversion")
    draft = client.post(f"{API}/policies", json={"name": "ucb1"}).json()["id"]
    url = f"{API}/experiments/{experiment_id}/rollout"

    def refused(policy_id):
        response = client.post(url, json={"policy_id": policy_id})
        assert response.status_code == 409
        return response.json()["detail"]

    assert "validate" in refused(draft)
    assert "validated for net_profit" in refused(register(client, "ucb1", "net_profit"))
    assert "already serves" in refused(register(client, "random"))
    assert "0 of 200" in refused(register(client, "ucb1"))
    quick_validation["passed"] = False
    assert "validate" in refused(register(client, "ucb1"))
    assert client.get(url).json() is None
    assert move(client, experiment_id, "advance").status_code == 409


def test_a_good_candidate_goes_through_every_stage_and_can_be_undone(client, quick_validation):
    experiment_id, policy_id = begin(client)
    assert status_of(client, policy_id) == "ROLLING_OUT"
    assert client.post(f"{API}/policies/{policy_id}/validate", json={}).status_code == 409
    assert "0 of 50" in move(client, experiment_id, "advance").json()["detail"]

    shadow = serve(client, experiment_id, 60)
    assert {d["policy_version"] for d in shadow} == {"random_v1"}
    with SessionLocal() as db:
        links = db.query(RolloutDecision).all()
        assert len(links) == 60 and all(link.candidate_action for link in links)
    assert move(client, experiment_id, "advance").json()["stage"] == "canary"

    canary = serve(client, experiment_id, 700)
    share = np.mean([d["policy_version"] == "ucb1_v1" for d in canary])
    assert 0.05 < share < 0.15
    assert move(client, experiment_id, "advance").json()["stage"] == "ramp"

    restart()
    ramp = serve(client, experiment_id, 200)
    assert 0.35 < np.mean([d["policy_version"] == "ucb1_v1" for d in ramp]) < 0.65
    with SessionLocal() as db:
        candidate = json.loads(db.get(PolicyState, f"{experiment_id}:candidate").state_json)
    assert candidate["t"] == 220 + 60 + 700 + 200  # it learned from every outcome
    assert move(client, experiment_id, "advance").json()["stage"] == "completed"
    assert status_of(client, policy_id) == "ACTIVE"
    assert {d["policy_version"] for d in serve(client, experiment_id, 10)} == {"ucb1_v1"}
    assert client.get(f"{API}/experiments/{experiment_id}").json()["policy_name"] == "ucb1"

    assert move(client, experiment_id, "rollback").json()["stage"] == "rolled_back"
    assert status_of(client, policy_id) == "ROLLED_BACK"
    assert {d["policy_version"] for d in serve(client, experiment_id, 10)} == {"random_v1"}
    assert move(client, experiment_id, "rollback").status_code == 409


def test_a_bad_candidate_is_rolled_back_without_anyone_asking(client, quick_validation):
    experiment_id, policy_id = begin(client)
    serve(client, experiment_id, 60)
    move(client, experiment_id, "advance")
    serve(client, experiment_id, 1200, sold=lambda d, i: d["policy_version"] == "random_v1" and i % 2 == 0)
    report = client.get(f"{API}/experiments/{experiment_id}/rollout").json()
    assert report["stage"] == "rolled_back"
    assert "clearly less" in report["reason"]
    assert status_of(client, policy_id) == "ROLLED_BACK"
    assert {d["policy_version"] for d in serve(client, experiment_id, 20)} == {"random_v1"}
    with SessionLocal() as db:
        assert db.query(MonitoringEvent).filter_by(kind="rollout_rolled_back").count() == 1


def test_a_crashing_candidate_never_reaches_a_customer(client, quick_validation, monkeypatch):
    experiment_id, _ = begin(client)

    def broken(self, context=None):
        raise RuntimeError("boom")

    monkeypatch.setattr("adaptivelab.policies.classical.UCB1.select", broken)
    assert decide(client, experiment_id)["policy_version"] == "random_v1"
    report = client.get(f"{API}/experiments/{experiment_id}/rollout").json()
    assert report["stage"] == "rolled_back" and "boom" in report["reason"]


def test_a_stopped_experiment_cannot_advance(client, quick_validation):
    experiment_id, _ = begin(client)
    serve(client, experiment_id, 60)
    client.put(f"{API}/guardrails", json={"kill_switch": True})
    assert "guardrail" in move(client, experiment_id, "advance").json()["detail"]


def test_rehearsal_runs_through_the_api(client):
    run = client.post(f"{API}/rollout/simulate", json={"candidate": "random"}).json()
    assert client.get(f"{API}/simulations/{run['id']}").json()["status"] == "completed"
    result = client.get(f"{API}/simulations/{run['id']}/results").json()
    assert result["production_deployment"] is False
    assert len(result["stages"]) == 7 and not result["completed"]
    assert client.post(f"{API}/rollout/simulate", json={"candidate": "nope"}).status_code == 422


# --- API keys -------------------------------------------------------------------


def test_every_route_needs_the_right_key(client, monkeypatch):
    experiment_id = start(client, "random")
    monkeypatch.setattr(settings, "admin_api_key", ADMIN)
    monkeypatch.setattr(settings, "serving_api_key", SERVING)
    open_to_serving = {("post", f"{API}/decisions"), ("post", f"{API}/decisions/{{decision_id}}/reward")}
    checked = 0
    for path, methods in client.get("/openapi.json").json()["paths"].items():
        if not path.startswith(API) or path == f"{API}/health":
            continue
        for method in methods:
            for key, expected in ((None, 401), ("x" * 32, 401), ("ü", 401), (SERVING, 403)):
                if key == SERVING and (method, path) in open_to_serving:
                    continue
                headers = {} if key is None else {"X-API-Key": key.encode()}
                response = client.request(method, path.replace("{", "").replace("}", ""), headers=headers)
                assert response.status_code == expected, (method, path, key)
                checked += 1
    assert checked > 100
    assert client.get(f"{API}/health").status_code == 200
    body = {"experiment_id": experiment_id, "user_id": "u", "context": CONTEXT}
    decision = client.post(f"{API}/decisions", json=body, headers={"X-API-Key": SERVING})
    assert decision.status_code == 200
    url = f"{API}/decisions/{decision.json()['decision_id']}/reward"
    assert client.post(url, json={"converted": False}, headers={"X-API-Key": SERVING}).status_code == 200
    assert client.get(f"{API}/experiments", headers={"X-API-Key": ADMIN}).status_code == 200


@pytest.mark.parametrize(
    "values",
    [
        {"adaptivelab_env": "production"},
        {"admin_api_key": "short"},
        {"serving_api_key": SERVING},
        {"admin_api_key": ADMIN, "serving_api_key": ADMIN},
    ],
)
def test_unsafe_key_settings_stop_the_api_from_starting(values):
    with pytest.raises(RuntimeError):
        Settings(_env_file=None, **values).check_keys()


def test_safe_key_settings_are_accepted():
    Settings(_env_file=None).check_keys()
    Settings(_env_file=None, adaptivelab_env="production", admin_api_key=ADMIN, serving_api_key=SERVING).check_keys()


# --- several processes ------------------------------------------------------------


class Process:
    """The in-memory half of one API process. `run` swaps it in, like a request landing there."""

    def __init__(self, server):
        self.state = RedisCoordinator(fakeredis.FakeRedis(server=server, decode_responses=True))
        self.policies, self.monitors, self.guardrails = {}, {}, runtime.GuardrailEngine()

    def run(self, monkeypatch, action):
        with monkeypatch.context() as patch:
            patch.setattr(runtime, "STATE", self.state)
            patch.setattr(runtime, "ACTIVE_POLICIES", self.policies)
            patch.setattr(runtime, "DRIFT_MONITORS", self.monitors)
            patch.setattr(runtime, "GUARDRAILS", self.guardrails)
            return action()


def test_two_processes_with_redis_learn_as_one(client, monkeypatch):
    """Without shared state the second process would overwrite what the first has learned."""
    experiment_id = start(client, "ucb1", "conversion")
    server = fakeredis.FakeServer()
    processes = [Process(server), Process(server)]
    for i in range(80):
        decision = processes[i % 2].run(monkeypatch, lambda: decide(client, experiment_id))
        processes[(i // 2) % 2].run(monkeypatch, lambda d=decision, n=i: reward(client, d, converted=n % 3 == 0))
    with SessionLocal() as db:
        stored = json.loads(db.get(PolicyState, experiment_id).state_json)
        spent = sum(runtime.offer_cost(row.selected_action, 100.0) for row in db.query(Decision))
    assert stored["t"] == 80
    status = processes[0].run(monkeypatch, lambda: client.get(f"{API}/guardrails").json())
    assert status == processes[1].run(monkeypatch, lambda: client.get(f"{API}/guardrails").json())
    assert status["spent"] == pytest.approx(spent)
    drift = [p.run(monkeypatch, lambda: client.get(f"{API}/monitoring/drift").json()) for p in processes]
    assert drift[0] == drift[1] and drift[0]["experiments"][0]["rewards_seen"] == 80

    # A limit changed in one process holds in the other, also after Redis has lost its data.
    processes[0].run(monkeypatch, lambda: client.put(f"{API}/guardrails", json={"kill_switch": True}))
    assert processes[1].run(monkeypatch, lambda: decide(client, experiment_id))["decision_reason"] == "guardrail_kill_switch"
    processes[0].state._client.flushall()
    assert processes[0].run(monkeypatch, lambda: decide(client, experiment_id))["decision_reason"] == "guardrail_kill_switch"
    assert processes[1].run(monkeypatch, lambda: client.get(f"{API}/guardrails").json())["spent"] == pytest.approx(spent)


def test_an_update_is_not_saved_after_the_shared_lock_is_lost(client, monkeypatch):
    experiment_id = start(client, "random")
    process = Process(fakeredis.FakeServer())
    original = RedisCoordinator.before_commit

    def lose_lock(self, *names):
        self._client.delete("adaptivelab:lock")
        original(self, *names)

    monkeypatch.setattr(RedisCoordinator, "before_commit", lose_lock)
    body = {"experiment_id": experiment_id, "user_id": "u", "context": CONTEXT}
    response = process.run(monkeypatch, lambda: client.post(f"{API}/decisions", json=body))
    assert response.status_code == 503
    with SessionLocal() as db:
        assert db.query(Decision).count() == 0


def test_an_unreachable_redis_answers_503(client, monkeypatch):
    server = fakeredis.FakeServer()
    process = Process(server)
    server.connected = False
    assert process.run(monkeypatch, lambda: client.get(f"{API}/guardrails")).status_code == 503


def test_a_single_process_needs_no_redis():
    assert not LocalCoordinator().changed("anything")
    assert issubclass(StateUnavailable, RuntimeError)
    assert type(runtime.STATE) is LocalCoordinator


# --- learned history ----------------------------------------------------------

HISTORY_POLICIES = ["logistic_contextual", "bootstrapped_neural"]


def learn(client, experiment_id, rounds):
    for i in range(rounds):
        reward(client, decide(client, experiment_id), converted=i % 3 == 0)


def history_rows(experiment_id):
    with SessionLocal() as db:
        history = json.loads(db.get(PolicyState, experiment_id).state_json)["history"]
        stored = db.query(PolicyHistory).filter(PolicyHistory.history_id == history["id"]).count()
        assert stored == sum(history["lengths"])
        return history["id"], stored


@pytest.mark.parametrize("policy", HISTORY_POLICIES)
def test_saving_a_policy_adds_rows_instead_of_rewriting_its_history(client, policy):
    experiment_id = start(client, policy, "conversion")
    learn(client, experiment_id, 20)
    first = history_rows(experiment_id)
    decide(client, experiment_id)
    assert history_rows(experiment_id) == first  # a decision teaches nothing
    restart()
    learn(client, experiment_id, 20)
    history_id, count = history_rows(experiment_id)
    assert history_id == first[0] and count > first[1]
    if policy == "logistic_contextual":
        assert (first[1], count) == (20, 40)


@pytest.mark.parametrize("policy", HISTORY_POLICIES)
def test_two_processes_share_a_growing_history(client, monkeypatch, policy):
    experiment_id = start(client, policy, "conversion")
    server = fakeredis.FakeServer()
    processes = [Process(server), Process(server)]
    for i in range(40):
        processes[(i // 3) % 2].run(monkeypatch, lambda: learn(client, experiment_id, 1))
    history_rows(experiment_id)
    for process in processes:
        process.run(monkeypatch, lambda: decide(client, experiment_id))
    learned = [p.policies[experiment_id].history_since() for p in processes]
    assert learned[0] == learned[1]
    assert processes[0].policies[experiment_id].t == 40


def test_undoing_a_rollout_deletes_the_history_of_the_candidate(client, quick_validation):
    experiment_id, _ = begin(client, candidate="logistic_contextual")
    assert history_rows(f"{experiment_id}:candidate")[1] == 220
    move(client, experiment_id, "rollback")
    with SessionLocal() as db:
        assert db.query(PolicyHistory).count() == 0


def test_a_failed_save_leaves_no_rows_behind(client, monkeypatch):
    experiment_id = start(client, "logistic_contextual", "conversion")
    learn(client, experiment_id, 5)
    decision = decide(client, experiment_id)
    with monkeypatch.context() as patch:
        patch.setattr(runtime.STATE, "before_commit", lambda *names: (_ for _ in ()).throw(RuntimeError("disk full")))
        with pytest.raises(RuntimeError):
            reward(client, decision, converted=True)
    assert history_rows(experiment_id)[1] == 5
    assert reward(client, decision, converted=True).json()["status"] == "accepted"
    assert history_rows(experiment_id)[1] == 6


def test_a_state_saved_before_the_history_table_still_loads(client):
    experiment_id = start(client, "logistic_contextual", "conversion")
    learn(client, experiment_id, 12)
    old = runtime.ACTIVE_POLICIES[experiment_id].state_dict()
    with SessionLocal() as db:
        db.get(PolicyState, experiment_id).state_json = json.dumps(old)
        db.query(PolicyHistory).delete()
        db.commit()
    restart()
    learn(client, experiment_id, 1)
    assert history_rows(experiment_id)[1] == 13


def test_expected_reward_belongs_to_the_offer_that_was_served(client):
    experiment_id = start(client, "linucb", "conversion")
    for _ in range(60):  # only an offer that costs money sells
        decision = decide(client, experiment_id)
        reward(client, decision, converted=decision["selected_action"] == "discount_10")
    assert client.put(f"{API}/guardrails", json={"max_discount_budget": 0.0}).status_code == 200
    decision = decide(client, experiment_id)
    assert (decision["decision_reason"], decision["selected_action"]) == ("guardrail_budget", "no_discount")
    _, means = runtime.ACTIVE_POLICIES[experiment_id].scores(runtime.PIPE.transform_row(CONTEXT))
    served = runtime.OFFERS.index(decision["selected_action"])
    assert decision["expected_reward"] == pytest.approx(means[served])
    assert means[served] < means.max()
