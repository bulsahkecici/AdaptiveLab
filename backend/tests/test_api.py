from app.core.db import SessionLocal
from app.models.entities import PolicyState
from app.services.runtime import ACTIVE_POLICIES

CUSTOMER = {
    "customer_tenure_days": 180,
    "purchase_frequency": 4,
    "cart_value": 120.5,
    "device_type": "mobile",
    "customer_segment": "returning",
    "historical_spending": 800,
    "previous_campaign_response": 0.4,
    "session_activity": 0.7,
}


def test_health(client):
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_decision_and_reward_update(client):
    exp = client.post("/api/v1/experiments", json={"name": "offers", "policy_name": "linucb"}).json()
    client.post(f"/api/v1/experiments/{exp['id']}/start")
    payload = {
        "experiment_id": exp["id"],
        "user_id": "u1",
        "context": CUSTOMER,
        "idempotency_key": "abc",
    }
    first = client.post("/api/v1/decisions", json=payload).json()
    second = client.post("/api/v1/decisions", json=payload).json()
    assert first["decision_id"] == second["decision_id"]
    assert first["selected_action"]
    reward = client.post(
        f"/api/v1/decisions/{first['decision_id']}/reward",
        json={"converted": True, "revenue": 120.5},
    ).json()
    duplicate = client.post(
        f"/api/v1/decisions/{first['decision_id']}/reward",
        json={"converted": True, "revenue": 120.5},
    ).json()
    assert reward["status"] == "accepted"
    assert duplicate["status"] == "duplicate"


def test_simulation_endpoint(client):
    response = client.post(
        "/api/v1/simulations",
        json={"algorithm": "ucb1", "horizon": 80, "n_arms": 5, "seed": 3},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["results"]["horizon"] == 80
    assert "cumulative_pseudo_regret" in body["results"]


def test_experiment_lifecycle(client):
    exp = client.post("/api/v1/experiments", json={"name": "life", "policy_name": "contextual_softmax"}).json()
    assert client.get(f"/api/v1/experiments/{exp['id']}").status_code == 200
    client.post(f"/api/v1/experiments/{exp['id']}/start")
    client.post(f"/api/v1/experiments/{exp['id']}/pause")
    client.post(f"/api/v1/experiments/{exp['id']}/stop")
    sim = client.post(
        "/api/v1/simulations",
        json={"algorithm": "linucb", "environment": "contextual", "horizon": 30, "n_arms": 5, "seed": 2},
    ).json()
    assert client.get(f"/api/v1/simulations/{sim['id']}").json()["status"] == "completed"
    assert "cumulative_reward" in client.get(f"/api/v1/simulations/{sim['id']}/results").json()
    assert client.get("/api/v1/monitoring/alerts").status_code == 200
    missing = client.get("/api/v1/decisions/does-not-exist")
    assert missing.status_code == 404


def test_evaluations(client):
    uplift = client.post("/api/v1/evaluation/uplift", json={"n": 400, "learner": "t_learner"})
    assert uplift.status_code == 200
    ope = client.post("/api/v1/evaluation/off-policy", json={"n": 120, "seed": 2})
    assert ope.status_code == 200
    assert "ips" in ope.json()
    bench = client.post("/api/v1/evaluation/benchmark", json={"scenarios": ["S1"], "horizon": 60, "seeds": [11]})
    assert bench.status_code == 200
    status = client.get(f"/api/v1/evaluation/benchmark/{bench.json()['id']}")
    assert status.status_code == 200
    assert status.json()["status"] == "completed"
    assert client.get("/api/v1/monitoring/drift").status_code == 200
    assert client.get("/api/v1/fairness/audit").status_code == 200
    assert client.get("/api/v1/algorithms").json()["offers"]


def test_policy_state_survives_process_memory_reset(client):
    experiment = client.post(
        "/api/v1/experiments",
        json={"name": "restart", "policy_name": "linucb"},
    ).json()
    client.post(f"/api/v1/experiments/{experiment['id']}/start")
    payload = {
        "experiment_id": experiment["id"],
        "user_id": "u-restart",
        "context": CUSTOMER,
    }
    decision = client.post("/api/v1/decisions", json=payload).json()
    client.post(
        f"/api/v1/decisions/{decision['decision_id']}/reward",
        json={"converted": True, "revenue": 120.5},
    )
    db = SessionLocal()
    stored = db.get(PolicyState, experiment["id"])
    db.close()
    assert stored is not None
    ACTIVE_POLICIES.clear()
    second = client.post("/api/v1/decisions", json=payload).json()
    assert second["selected_action"]
    assert experiment["id"] in ACTIVE_POLICIES


def test_a_conversion_experiment_pays_one_per_sale(client):
    experiment = client.post(
        "/api/v1/experiments",
        json={"name": "conversion-exp", "policy_name": "linucb_epsilon", "reward_type": "conversion"},
    ).json()
    client.post(f"/api/v1/experiments/{experiment['id']}/start")
    decision = client.post(
        "/api/v1/decisions",
        json={
            "experiment_id": experiment["id"],
            "user_id": "u2",
            "context": {**CUSTOMER, "customer_segment": "new", "cart_value": 80},
        },
    ).json()
    assert 0.0 < decision["action_probability"] <= 1.0
    reward = client.post(
        f"/api/v1/decisions/{decision['decision_id']}/reward",
        json={"converted": True, "revenue": 80},
    ).json()
    assert reward["reward"] == 1.0
