"""Moves a registered policy from validation to serving an experiment."""

from __future__ import annotations

import json
import logging
import uuid
from typing import Any

from sqlalchemy.orm import Session

from adaptivelab.environments.bandits import OFFERS
from adaptivelab.serving.rollout import (
    GateClosed,
    LoggedDecision,
    StagedRollout,
    offline_evaluation,
    train_on_log,
    validate_policy,
)
from app.core.db import SessionLocal
from app.models.entities import (
    AuditLog,
    Decision,
    Experiment,
    PolicyEvaluation,
    PolicyRecord,
    PolicyState,
    RewardEvent,
    Rollout,
)
from app.services import runtime

logger = logging.getLogger(__name__)
# States in which a policy is not tied to an experiment, so a new validation may change its status.
FREE = ("DRAFT", "VALIDATING", "VALIDATED", "REJECTED", "ROLLED_BACK", "RETIRED")
# A longer log would hold up other requests while the candidate learns from it.
LOG_LIMIT = 5000


class Conflict(ValueError):
    """The request is valid, but not in the current state. The API answers 409."""


def run_validation(policy_id: str, reward_type: str) -> None:
    """Background job behind POST /policies/{id}/validate."""
    with SessionLocal() as db:
        policy = db.get(PolicyRecord, policy_id)
        if policy is None:
            return
        try:
            result = validate_policy(policy.name, reward_type)
        except Exception as exc:
            logger.exception("validation of %s failed", policy_id)
            result = {"passed": False, "reward_type": reward_type, "error": f"{type(exc).__name__}: {exc}"}
        policy.status = "VALIDATED" if result["passed"] else "REJECTED"
        db.add(PolicyEvaluation(policy_id=policy_id, reward_type=reward_type, passed=result["passed"], result_json=json.dumps(result)))
        db.commit()


def latest_evaluation(db: Session, policy_id: str) -> PolicyEvaluation | None:
    return (
        db.query(PolicyEvaluation).filter(PolicyEvaluation.policy_id == policy_id).order_by(PolicyEvaluation.id.desc()).first()
    )


def _log(db: Session, experiment_id: str, contextual: bool) -> list[LoggedDecision]:
    rows = (
        db.query(Decision, RewardEvent.reward)
        .join(RewardEvent, RewardEvent.decision_id == Decision.id)
        .filter(Decision.experiment_id == experiment_id, Decision.selection_probability > 0)
        .order_by(RewardEvent.id.desc())
        .limit(LOG_LIMIT)
        .all()
    )
    return [
        LoggedDecision(
            runtime.PIPE.transform_row(json.loads(row.context_json)) if contextual else None,
            OFFERS.index(row.selected_action),
            reward,
            row.selection_probability,
        )
        for row, reward in reversed(rows)
        if not runtime._policy_was_stopped(row.decision_reason)
    ]


def start(db: Session, experiment: Experiment, policy_id: str, margin: float, min_outcomes: int) -> dict[str, Any]:
    policy = db.get(PolicyRecord, policy_id)
    if policy is None:
        raise runtime.InvalidRequest("unknown policy_id")
    runtime.validate_experiment(policy.name, experiment.reward_type)
    with runtime.STATE.lock():
        runtime.sync(db, experiment.id)
        db.refresh(experiment)
        db.refresh(policy)
        if experiment.status != "running":
            raise Conflict("start the experiment first")
        if runtime.active_rollout(db, experiment.id)[0] is not None:
            raise Conflict("this experiment already has a rollout")
        if policy.name == experiment.policy_name:
            raise Conflict(f"{policy.name} already serves this experiment")
        evaluation = latest_evaluation(db, policy.id)
        if policy.status != "VALIDATED" or evaluation is None:
            raise Conflict("validate the policy first")
        if evaluation.reward_type != experiment.reward_type:
            raise Conflict(f"the policy was validated for {evaluation.reward_type}, this experiment uses {experiment.reward_type}")
        log = _log(db, experiment.id, runtime.is_contextual(policy.name))
        offline = offline_evaluation(lambda: runtime.new_policy(policy.name, seed=12), log)
        if not offline["passed"]:
            raise Conflict(f"offline evaluation: {offline['reason']}")
        candidate = runtime.new_policy(policy.name, seed=12)
        train_on_log(candidate, log)
        key = f"roll_{uuid.uuid4().hex[:10]}"
        rollout = StagedRollout(key, margin, min_outcomes, runtime.GUARDRAILS.config.max_latency_ms)
        db.add(
            Rollout(
                id=key,
                experiment_id=experiment.id,
                policy_id=policy.id,
                candidate=policy.name,
                champion=experiment.policy_name,
                stage=rollout.stage,
                state_json=json.dumps(rollout.state_dict()),
                offline_json=json.dumps(offline),
            )
        )
        runtime.persist_policy(db, runtime.candidate_key(experiment.id), candidate)
        policy.status = "ROLLING_OUT"
        _audit(db, "rollout_start", experiment.id, policy.id)
        _commit(db, experiment.id)
    return report(db, experiment.id)


def _commit(db: Session, experiment_id: str) -> None:
    try:
        runtime.commit(db, experiment_id)
    finally:
        # The next request reads the policies this change left in the database.
        runtime.forget_policies(experiment_id)


def _audit(db: Session, action: str, experiment_id: str, policy_id: str) -> None:
    db.add(AuditLog(action=action, payload_json=json.dumps({"experiment_id": experiment_id, "policy_id": policy_id})))


def _latest(db: Session, experiment_id: str) -> Rollout | None:
    return db.query(Rollout).filter(Rollout.experiment_id == experiment_id).order_by(Rollout.created_at.desc()).first()


def report(db: Session, experiment_id: str) -> dict[str, Any]:
    row = _latest(db, experiment_id)
    if row is None:
        raise Conflict("this experiment has no rollout")
    rollout = StagedRollout.from_state(json.loads(row.state_json))
    return {
        "id": row.id,
        "experiment_id": experiment_id,
        "policy_id": row.policy_id,
        "candidate": row.candidate,
        "champion": row.champion,
        "stage": rollout.stage,
        "reason": rollout.reason,
        "margin": rollout.margin,
        "min_outcomes": rollout.min_outcomes,
        "offline_evaluation": json.loads(row.offline_json),
        "gate": rollout.gate(),
        "history": rollout.history,
    }


def _move_state(db: Session, source: str, target: str) -> None:
    """Replace the state under `target` with the one under `source`."""
    old, new = db.get(PolicyState, target), db.get(PolicyState, source)
    if old is not None:
        runtime.delete_policy_state(db, old)
        db.flush()
    if new is not None:
        db.add(PolicyState(experiment_id=target, policy_name=new.policy_name, state_json=new.state_json))
        db.delete(new)
        db.flush()


def advance(db: Session, experiment: Experiment) -> dict[str, Any]:
    with runtime.STATE.lock():
        runtime.sync(db, experiment.id)
        db.refresh(experiment)
        row, rollout = runtime.active_rollout(db, experiment.id)
        if row is None or rollout is None:
            raise Conflict("this experiment has no active rollout")
        stopped = runtime.GUARDRAILS.stopped(experiment.id)
        if stopped:
            raise Conflict(f"a guardrail has stopped this experiment: {stopped}")
        try:
            rollout.advance()
        except GateClosed as exc:
            raise Conflict(str(exc)) from exc
        runtime.save_rollout(db, row, rollout)
        if rollout.stage == "completed":
            _move_state(db, experiment.id, runtime.previous_key(experiment.id))
            _move_state(db, runtime.candidate_key(experiment.id), experiment.id)
            experiment.policy_name = row.candidate
            _set_status(db, row.policy_id, "ACTIVE")
            for earlier in db.query(Rollout).filter(Rollout.experiment_id == experiment.id, Rollout.stage == "completed", Rollout.id != row.id):
                _set_status(db, earlier.policy_id, "RETIRED")
        _audit(db, f"rollout_{rollout.stage}", experiment.id, row.policy_id)
        _commit(db, experiment.id)
    return report(db, experiment.id)


def _set_status(db: Session, policy_id: str, status: str) -> None:
    policy = db.get(PolicyRecord, policy_id)
    if policy is not None:
        policy.status = status


def roll_back(db: Session, experiment: Experiment) -> dict[str, Any]:
    """Stop a rollout, or undo the last one if it has completed."""
    with runtime.STATE.lock():
        runtime.sync(db, experiment.id)
        db.refresh(experiment)
        row = _latest(db, experiment.id)
        if row is None or row.stage == "rolled_back":
            raise Conflict("there is no rollout to undo")
        rollout = StagedRollout.from_state(json.loads(row.state_json))
        completed = rollout.stage == "completed"
        rollout.roll_back("requested by an operator")
        if completed:
            _move_state(db, runtime.previous_key(experiment.id), experiment.id)
            experiment.policy_name = row.champion
        runtime.save_rollout(db, row, rollout)
        _audit(db, "rollout_rolled_back", experiment.id, row.policy_id)
        _commit(db, experiment.id)
    return report(db, experiment.id)
