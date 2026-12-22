from __future__ import annotations

import json
import logging
import uuid
from typing import Any

import numpy as np
from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from sqlalchemy import func
from sqlalchemy.orm import Session

from adaptivelab.causal.uplift import TLearner, XLearner, qini_curve, split_half, uplift_calibration
from adaptivelab.environments.bandits import (
    OFFERS,
    BernoulliBandit,
    BudgetConstrainedBandit,
    ContextualBandit,
    DriftSchedule,
    EcommerceOfferEnv,
    NonStationaryBandit,
)
from adaptivelab.environments.base import BanditEnvironment
from adaptivelab.evaluation.benchmark import SCENARIOS, run_benchmark
from adaptivelab.evaluation.ope_validation import evaluate_synthetic
from adaptivelab.fairness.audit import segment_audit
from adaptivelab.policies.registry import POLICY_CATALOG, make_policy, requires_unit_rewards
from adaptivelab.serving.rollout import rehearse
from adaptivelab.simulation.runner import run_simulation
from app.core.auth import require_admin, require_serving
from app.core.config import settings
from app.core.db import SessionLocal, get_db
from app.models.entities import (
    BenchmarkRun,
    Decision,
    EvaluationResult,
    Experiment,
    MonitoringEvent,
    PolicyRecord,
    RewardEvent,
    Simulation,
)
from app.schemas.api import (
    BenchmarkRequest,
    DecisionRequest,
    ExperimentCreate,
    GuardrailLimits,
    GuardrailReset,
    OffPolicyRequest,
    PolicyCreate,
    RehearsalRequest,
    RewardRequest,
    RolloutCreate,
    SimulationRequest,
    UpliftRequest,
    ValidationRequest,
)
from app.services import rollouts, runtime

# Three levels: open, serving key, admin key. See app/core/auth.py.
public = APIRouter()
serving = APIRouter(dependencies=[Depends(require_serving)])
router = APIRouter(dependencies=[Depends(require_admin)])
logger = logging.getLogger(__name__)


@public.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "adaptivelab"}


@router.post("/experiments")
def create_experiment(payload: ExperimentCreate, db: Session = Depends(get_db)) -> dict[str, Any]:
    runtime.validate_experiment(payload.policy_name, payload.reward_type)
    experiment = Experiment(
        id=f"exp_{uuid.uuid4().hex[:10]}",
        name=payload.name,
        scenario=payload.scenario,
        policy_name=payload.policy_name,
        reward_type=payload.reward_type,
        status="draft",
    )
    db.add(experiment)
    db.commit()
    return {"id": experiment.id, "status": experiment.status, "policy_name": experiment.policy_name}


@router.get("/experiments")
def list_experiments(db: Session = Depends(get_db)) -> list[dict[str, Any]]:
    rows = db.query(Experiment).all()
    return [
        {
            "id": row.id,
            "name": row.name,
            "status": row.status,
            "policy_name": row.policy_name,
            "reward_type": row.reward_type,
        }
        for row in rows
    ]


@router.get("/experiments/{experiment_id}")
def get_experiment(experiment_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    row = db.get(Experiment, experiment_id)
    if row is None:
        raise HTTPException(404, "experiment not found")
    return {"id": row.id, "name": row.name, "status": row.status, "policy_name": row.policy_name}


def _set_status(experiment_id: str, status: str, db: Session) -> dict[str, Any]:
    row = db.get(Experiment, experiment_id)
    if row is None:
        raise HTTPException(404, "experiment not found")
    row.status = status
    db.commit()
    return {"id": row.id, "status": row.status}


@router.post("/experiments/{experiment_id}/start")
def start_experiment(experiment_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    return _set_status(experiment_id, "running", db)


@router.post("/experiments/{experiment_id}/pause")
def pause_experiment(experiment_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    return _set_status(experiment_id, "paused", db)


@router.post("/experiments/{experiment_id}/stop")
def stop_experiment(experiment_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    return _set_status(experiment_id, "stopped", db)


@serving.post("/decisions")
def create_decision(payload: DecisionRequest, db: Session = Depends(get_db)) -> dict[str, Any]:
    experiment = db.get(Experiment, payload.experiment_id)
    if experiment is None:
        raise HTTPException(404, "experiment not found")
    if experiment.status not in {"running", "draft"}:
        raise HTTPException(409, "experiment is not accepting decisions")
    record = runtime.recommend(db, experiment, payload.user_id, payload.context, payload.idempotency_key)
    return {
        "decision_id": record.id,
        "selected_action": record.selected_action,
        "expected_reward": record.expected_reward,
        "action_probability": record.selection_probability,
        "policy_version": record.policy_version,
        "decision_reason": record.decision_reason,
        "propensity_status": record.propensity_status,
        "exploration": record.exploration,
        "feature_version": record.feature_version,
    }


@router.get("/decisions/{decision_id}")
def get_decision(decision_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    row = db.get(Decision, decision_id)
    if row is None:
        raise HTTPException(404, "decision not found")
    return {
        "decision_id": row.id,
        "selected_action": row.selected_action,
        "action_probability": row.selection_probability,
        "policy_version": row.policy_version,
        "context": json.loads(row.context_json),
    }


@serving.post("/decisions/{decision_id}/reward")
def post_reward(decision_id: str, payload: RewardRequest, db: Session = Depends(get_db)) -> dict[str, Any]:
    row = db.get(Decision, decision_id)
    if row is None:
        raise HTTPException(404, "decision not found")
    return runtime.apply_reward(db, row, payload.model_dump())


@router.get("/algorithms")
def algorithms() -> dict[str, Any]:
    return {"algorithms": POLICY_CATALOG, "offers": OFFERS}


@router.post("/policies")
def create_policy(payload: PolicyCreate, db: Session = Depends(get_db)) -> dict[str, Any]:
    if payload.name not in POLICY_CATALOG:
        raise HTTPException(422, f"unknown policy {payload.name}")
    record = PolicyRecord(id=f"pol_{uuid.uuid4().hex[:8]}", name=payload.name, family=POLICY_CATALOG[payload.name]["family"])
    db.add(record)
    db.commit()
    return _policy(db, record)


def _policy(db: Session, row: PolicyRecord) -> dict[str, Any]:
    evaluation = rollouts.latest_evaluation(db, row.id)
    return {
        "id": row.id,
        "name": row.name,
        "family": row.family,
        "status": row.status,
        "version": row.version,
        "evaluation": None if evaluation is None else json.loads(evaluation.result_json),
    }


def _find_policy(db: Session, policy_id: str) -> PolicyRecord:
    row = db.get(PolicyRecord, policy_id)
    if row is None:
        raise HTTPException(404, "policy not found")
    return row


@router.get("/policies")
def list_policies(db: Session = Depends(get_db)) -> list[dict[str, Any]]:
    return [_policy(db, row) for row in db.query(PolicyRecord).all()]


@router.get("/policies/{policy_id}")
def get_policy(policy_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    return _policy(db, _find_policy(db, policy_id))


@router.post("/policies/{policy_id}/validate")
def validate_policy(
    policy_id: str, payload: ValidationRequest, background: BackgroundTasks, db: Session = Depends(get_db)
) -> dict[str, Any]:
    """Test the policy in the simulator. Poll GET /policies/{id} for the verdict."""
    row = _find_policy(db, policy_id)
    if row.status not in rollouts.FREE:
        raise HTTPException(409, f"the policy is {row.status}")
    runtime.validate_experiment(row.name, payload.reward_type)
    row.status = "VALIDATING"
    db.commit()
    background.add_task(rollouts.run_validation, policy_id, payload.reward_type)
    return {"id": row.id, "status": row.status}


def _find_experiment(db: Session, experiment_id: str) -> Experiment:
    row = db.get(Experiment, experiment_id)
    if row is None:
        raise HTTPException(404, "experiment not found")
    return row


@router.post("/experiments/{experiment_id}/rollout")
def start_rollout(experiment_id: str, payload: RolloutCreate, db: Session = Depends(get_db)) -> dict[str, Any]:
    experiment = _find_experiment(db, experiment_id)
    return rollouts.start(db, experiment, payload.policy_id, payload.margin, payload.min_outcomes)


@router.get("/experiments/{experiment_id}/rollout")
def get_rollout(experiment_id: str, db: Session = Depends(get_db)) -> dict[str, Any] | None:
    _find_experiment(db, experiment_id)
    try:
        return rollouts.report(db, experiment_id)
    except rollouts.Conflict:
        return None


@router.post("/experiments/{experiment_id}/rollout/advance")
def advance_rollout(experiment_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    return rollouts.advance(db, _find_experiment(db, experiment_id))


@router.post("/experiments/{experiment_id}/rollout/rollback")
def roll_back(experiment_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    return rollouts.roll_back(db, _find_experiment(db, experiment_id))


@router.get("/guardrails")
def guardrails(db: Session = Depends(get_db)) -> dict[str, Any]:
    return runtime.guardrail_status(db)


@router.put("/guardrails")
def set_guardrails(payload: GuardrailLimits, db: Session = Depends(get_db)) -> dict[str, Any]:
    changes = payload.model_dump(exclude_none=True)
    if not changes:
        raise HTTPException(422, "send at least one limit")
    return runtime.update_guardrails(db, changes)


@router.post("/guardrails/reset")
def reset_guardrail(payload: GuardrailReset, db: Session = Depends(get_db)) -> dict[str, Any]:
    return runtime.reset_guardrail(db, payload.scope)


@router.post("/simulations")
def create_simulation(payload: SimulationRequest, db: Session = Depends(get_db)) -> dict[str, Any]:
    sim_id = f"sim_{uuid.uuid4().hex[:10]}"
    if payload.algorithm not in POLICY_CATALOG:
        raise HTTPException(422, f"unknown policy {payload.algorithm}")
    env: BanditEnvironment
    context_dim: int | None = None
    if payload.environment == "ecommerce":
        env = EcommerceOfferEnv(seed=payload.seed, horizon=payload.horizon, reward_type=payload.reward_type)
        context_dim = env.context_dim
        if payload.reward_type == "net_profit" and requires_unit_rewards(payload.algorithm):
            raise HTTPException(422, f"{payload.algorithm} needs a reward in [0, 1], not net_profit")
    elif payload.environment == "contextual" or payload.contextual:
        env = ContextualBandit(n_arms=payload.n_arms, seed=payload.seed, horizon=payload.horizon)
        context_dim = env.context_dim
    elif payload.environment == "budget" or payload.budget is not None:
        means = payload.means[: payload.n_arms]
        budget = payload.budget if payload.budget is not None else float(payload.horizon)
        env = BudgetConstrainedBandit(
            means,
            costs=[0.0] + [1.0] * (len(means) - 1),
            budget=budget,
            seed=payload.seed,
            horizon=payload.horizon,
        )
    elif payload.drift == "abrupt":
        means = payload.means[: payload.n_arms]
        # Mirror the rates, so the best option becomes the worst. Reversing the list can leave the best one in place.
        mirrored = [min(means) + max(means) - mean for mean in means]
        env = NonStationaryBandit(
            means,
            DriftSchedule(kind="abrupt", change_points=[payload.horizon // 2], means_after=[mirrored]),
            seed=payload.seed,
            horizon=payload.horizon,
        )
    else:
        env = BernoulliBandit(payload.means[: payload.n_arms], seed=payload.seed, horizon=payload.horizon)
    contextual = POLICY_CATALOG[payload.algorithm].get("contextual", False)
    if contextual and context_dim is None:
        raise HTTPException(422, f"{payload.algorithm} needs a contextual environment")
    policy = make_policy(
        payload.algorithm,
        env.n_arms,
        seed=payload.seed,
        context_dim=context_dim if contextual else None,
        epsilon=payload.epsilon,
        alpha=payload.alpha,
        alpha0=payload.alpha0,
        beta0=payload.beta0,
    )
    trace = run_simulation(env, policy, horizon=payload.horizon, seed=payload.seed)
    result = trace.summary()
    result["actions"] = trace.actions
    result["rewards"] = trace.rewards
    result["oracle_note"] = "Pseudo-regret uses the simulator's expected rewards."
    row = Simulation(id=sim_id, status="completed", config_json=payload.model_dump_json(), result_json=json.dumps(result))
    db.add(row)
    db.commit()
    return {"id": sim_id, "status": "completed", "results": result}


@router.get("/simulations/{simulation_id}")
def get_simulation(simulation_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    row = db.get(Simulation, simulation_id)
    if row is None:
        raise HTTPException(404, "simulation not found")
    return {"id": row.id, "status": row.status}


@router.get("/simulations/{simulation_id}/results")
def simulation_results(simulation_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    row = db.get(Simulation, simulation_id)
    if row is None:
        raise HTTPException(404, "simulation not found")
    return json.loads(row.result_json)


@router.post("/evaluation/off-policy")
def off_policy(payload: OffPolicyRequest, db: Session = Depends(get_db)) -> dict[str, Any]:
    if payload.target_policy not in POLICY_CATALOG:
        raise HTTPException(422, f"unknown policy {payload.target_policy}")
    result = evaluate_synthetic(payload.n, payload.seed, payload.target_policy, payload.clip)
    row = EvaluationResult(id=f"ope_{uuid.uuid4().hex[:8]}", kind="ope", result_json=json.dumps(result))
    db.add(row)
    db.commit()
    return result


@router.post("/evaluation/uplift")
def uplift(payload: UpliftRequest, db: Session = Depends(get_db)) -> dict[str, Any]:
    rng = np.random.default_rng(payload.seed)
    x = rng.normal(size=(payload.n, 4))
    treatment = rng.integers(0, 2, size=payload.n)
    tau = 0.4 * (x[:, 0] > 0) - 0.15 * (x[:, 1] < -0.5)
    y = 0.2 + 0.1 * x[:, 2] + treatment * tau + rng.normal(0, 0.1, size=payload.n)
    learner = XLearner() if payload.learner == "x_learner" else TLearner()
    # Score customers the learner has not seen. Training rows would flatter it.
    train, test = split_half(payload.n, seed=payload.seed)
    learner.fit(x[train], treatment[train], y[train])
    pred = learner.predict_uplift(x[test])
    curve = qini_curve(pred, treatment[test], y[test])
    result = {
        "learner": payload.learner,
        "n_held_out": len(test),
        "qini_coefficient": curve["qini_coefficient"],
        "auuc": curve["auuc"],
        "random_auuc": curve["random_auuc"],
        "qini": {"fraction": curve["fraction"], "qini": curve["qini"], "random": curve["random"]},
        "calibration": uplift_calibration(pred, treatment[test], y[test]),
        "mean_predicted_uplift": float(pred.mean()),
        "note": "The learner estimates heterogeneous effects. Individual persuadable labels are unobserved.",
    }
    db.add(EvaluationResult(id=f"upl_{uuid.uuid4().hex[:8]}", kind="uplift", result_json=json.dumps(result)))
    db.commit()
    return result


def _run_benchmark_job(run_id: str, payload: BenchmarkRequest) -> None:
    try:
        result = run_benchmark(scenario_ids=payload.scenarios, seeds=payload.seeds, horizon=payload.horizon)
        status = "completed"
    except Exception as exc:
        logger.exception("benchmark %s failed", run_id)
        result, status = {"error": str(exc), "rows": []}, "failed"
    with SessionLocal() as db:
        row = db.get(BenchmarkRun, run_id)
        if row is not None:
            row.status = status
            row.result_json = json.dumps(result)
            db.commit()
    if status == "completed":
        _track_benchmark(run_id, payload, result)


def _track_benchmark(run_id: str, payload: BenchmarkRequest, result: dict[str, Any]) -> None:
    """Record the run in MLflow. Tracking is optional, so a failure is only logged."""
    try:
        import mlflow

        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
        with mlflow.start_run(run_name=run_id):
            mlflow.log_params({"horizon": payload.horizon, "scenarios": ",".join(payload.scenarios)})
            for row in result["rows"]:
                mlflow.log_metric(f"regret_{row['scenario']}_{row['policy']}", row["mean_regret"])
    except Exception:
        logger.warning("MLflow tracking failed for %s", run_id, exc_info=True)


@router.post("/evaluation/benchmark")
def benchmark(payload: BenchmarkRequest, background: BackgroundTasks, db: Session = Depends(get_db)) -> dict[str, Any]:
    unknown = sorted(set(payload.scenarios) - set(SCENARIOS))
    if unknown:
        raise HTTPException(422, f"unknown scenarios: {', '.join(unknown)}")
    run_id = f"bm_{uuid.uuid4().hex[:8]}"
    row = BenchmarkRun(id=run_id, status="queued", result_json="{}")
    db.add(row)
    db.commit()
    background.add_task(_run_benchmark_job, run_id, payload)
    return {"id": run_id, "status": "queued"}


@router.get("/evaluation/benchmark/{run_id}")
def benchmark_status(run_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    row = db.get(BenchmarkRun, run_id)
    if row is None:
        raise HTTPException(404, "benchmark not found")
    return {"id": row.id, "status": row.status, "results": json.loads(row.result_json)}


@router.get("/monitoring/metrics")
def metrics(db: Session = Depends(get_db)) -> dict[str, Any]:
    total_decisions = db.query(Decision).count()
    explored = db.query(Decision).filter(Decision.exploration.is_(True)).count()
    total_rewards = db.query(RewardEvent).count()
    latest = db.query(Decision).order_by(Decision.created_at.desc()).first()
    return {
        "active_experiments": db.query(Experiment).filter(Experiment.status == "running").count(),
        "total_decisions": total_decisions,
        "total_rewards": total_rewards,
        "reward_sum": float(db.query(func.sum(RewardEvent.reward)).scalar() or 0.0),
        "exploration_rate": explored / total_decisions if total_decisions else 0.0,
        "pending_rewards": total_decisions - total_rewards,
        "guardrails": runtime.guardrail_status(db),
        "current_policy": latest.policy_version if latest else None,
    }


@router.get("/monitoring/alerts")
def alerts(db: Session = Depends(get_db)) -> dict[str, Any]:
    status = runtime.guardrail_status(db)
    events = (
        db.query(MonitoringEvent)
        .filter(MonitoringEvent.kind == "reward_drift")
        .order_by(MonitoringEvent.id.desc())
        .limit(20)
        .all()
    )
    drift_events = [{**json.loads(row.payload_json), "created_at": row.created_at.isoformat()} for row in events]
    return {"alerts": status["breaches"], "drift": drift_events, "guardrails": status}


@router.get("/monitoring/drift")
def drift(experiment_id: str | None = None, db: Session = Depends(get_db)) -> dict[str, Any]:
    """Drift status of the rewards each experiment has received."""
    if experiment_id is not None:
        row = db.get(Experiment, experiment_id)
        if row is None:
            raise HTTPException(404, "experiment not found")
        experiments = [row]
    else:
        experiments = (
            db.query(Experiment)
            .filter(Experiment.id.in_(db.query(Decision.experiment_id).join(RewardEvent, RewardEvent.decision_id == Decision.id)))
            .order_by(Experiment.created_at.desc())
            .limit(20)
            .all()
        )
    reports = [runtime.drift_report(db, row) for row in experiments]
    return {
        "detected": any(report["alarms"] for report in reports),
        "experiments": reports,
        "note": "A rise is often the policy learning. A drop means offers stopped working as well as they did.",
    }


@router.get("/fairness/audit")
def fairness(db: Session = Depends(get_db)) -> dict[str, Any]:
    decisions = db.query(Decision).all()
    rewards = {row.decision_id: row.reward for row in db.query(RewardEvent).all()}
    records = []
    for row in decisions:
        context = json.loads(row.context_json)
        records.append(
            {
                "customer_segment": context.get("customer_segment", "unknown"),
                "selected_action": row.selected_action,
                "reward": rewards.get(row.id),
            }
        )
    return segment_audit(records)


@router.get("/overview")
def overview(db: Session = Depends(get_db)) -> dict[str, Any]:
    return metrics(db)


def _run_rehearsal_job(run_id: str, payload: RehearsalRequest) -> None:
    try:
        result, status = rehearse(payload.candidate, payload.champion, payload.reward_type, payload.seed), "completed"
    except Exception as exc:
        logger.exception("rehearsal %s failed", run_id)
        result, status = {"error": str(exc), "stages": []}, "failed"
    with SessionLocal() as db:
        row = db.get(Simulation, run_id)
        if row is not None:
            row.status, row.result_json = status, json.dumps(result)
            db.commit()


@router.post("/rollout/simulate")
def simulate_rollout(payload: RehearsalRequest, background: BackgroundTasks, db: Session = Depends(get_db)) -> dict[str, Any]:
    """Run every rollout stage on simulated customers. Poll GET /simulations/{id}, then read its results."""
    for name in (payload.candidate, payload.champion):
        runtime.validate_experiment(name, payload.reward_type)
    run_id = f"reh_{uuid.uuid4().hex[:10]}"
    db.add(Simulation(id=run_id, status="queued", config_json=payload.model_dump_json(), result_json="{}"))
    db.commit()
    background.add_task(_run_rehearsal_job, run_id, payload)
    return {"id": run_id, "status": "queued"}
