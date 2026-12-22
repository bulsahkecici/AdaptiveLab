"""In-process policy runtime with persistence and idempotent updates."""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any
from weakref import WeakKeyDictionary

import numpy as np
import pandas as pd
from sqlalchemy import delete, func, insert
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from adaptivelab.contextual.features import default_ecommerce_pipeline
from adaptivelab.environments.bandits import OFFERS
from adaptivelab.monitoring.drift import RewardDriftMonitor
from adaptivelab.policies.registry import POLICY_CATALOG, make_policy, requires_unit_rewards
from adaptivelab.rewards.engine import (
    MONEY_REWARD_TYPES,
    REWARD_TYPES,
    UNIT_REWARD_TYPES,
    RewardSpec,
    compute_reward,
    offer_cost,
)
from adaptivelab.safety.guardrails import (
    ALL_EXPERIMENTS,
    STOP_REASONS,
    GuardrailConfig,
    GuardrailEngine,
    GuardrailState,
    executed_probabilities,
    with_exploration_floor,
)
from adaptivelab.serving.rollout import CANDIDATE, CHAMPION, StagedRollout
from app.core.config import settings
from app.models.entities import (
    AuditLog,
    Decision,
    Experiment,
    GuardrailSettings,
    GuardrailTrip,
    MonitoringEvent,
    PolicyHistory,
    PolicyRecord,
    PolicyState,
    RewardEvent,
    Rollout,
    RolloutDecision,
)
from app.services.coordination import LocalCoordinator, RedisCoordinator

STATE: LocalCoordinator = RedisCoordinator.from_url(settings.redis_url) if settings.redis_url else LocalCoordinator()
PIPE = default_ecommerce_pipeline()
GUARDRAILS = GuardrailEngine()
ACTIVE_POLICIES: dict[str, Any] = {}
DRIFT_MONITORS: dict[str, RewardDriftMonitor] = {}


@dataclass
class SavedHistory:
    """How much of a policy's training history is in the database."""

    history_id: str
    lengths: list[int]
    stale: bool = False  # another process has saved a newer state


SAVED_HISTORY: WeakKeyDictionary[Any, SavedHistory] = WeakKeyDictionary()


class InvalidRequest(ValueError):
    """The request cannot be served as sent. The API answers 422."""


def reset_memory() -> None:
    """Drop everything held in process. Call `restore_guardrails` before serving again."""
    ACTIVE_POLICIES.clear()
    DRIFT_MONITORS.clear()
    GUARDRAILS.state = GuardrailState()
    STATE.forget()


def candidate_key(experiment_id: str) -> str:
    """Where the challenger of a rollout keeps its state, next to the serving policy."""
    return f"{experiment_id}:candidate"


def previous_key(experiment_id: str) -> str:
    return f"{experiment_id}:previous"


def sync(db: Session, experiment_id: str | None = None) -> None:
    """Drop what another process has changed. Call it right after taking the lock."""
    if experiment_id is not None:
        if STATE.changed(f"policy:{experiment_id}"):
            for key in (experiment_id, candidate_key(experiment_id)):
                policy = ACTIVE_POLICIES.get(key)
                if policy is None:
                    continue
                if policy in SAVED_HISTORY:
                    SAVED_HISTORY[policy].stale = True  # keep the rows it has, and fetch only the new ones
                else:
                    del ACTIVE_POLICIES[key]
        if STATE.changed(f"drift:{experiment_id}"):
            DRIFT_MONITORS.pop(experiment_id, None)
    if STATE.changed("guardrails"):
        shared = STATE.load("guardrails")
        if shared is None:
            restore_guardrails(db)
        else:
            GUARDRAILS.load_state_dict(shared)


def forget_policies(experiment_id: str) -> None:
    ACTIVE_POLICIES.pop(experiment_id, None)
    ACTIVE_POLICIES.pop(candidate_key(experiment_id), None)


def _recover(db: Session, experiment_id: str) -> None:
    """After a failed commit, memory is ahead of the database. Go back to what is stored."""
    db.rollback()
    forget_policies(experiment_id)
    DRIFT_MONITORS.pop(experiment_id, None)
    restore_guardrails(db)


def commit(db: Session, experiment_id: str | None = None, drift: bool = False) -> None:
    """Announce the change to other processes, then save it."""
    names = ["guardrails"]
    if experiment_id is not None:
        names.append(f"policy:{experiment_id}")
        if drift:
            names.append(f"drift:{experiment_id}")
    STATE.before_commit(*names)
    db.commit()
    if STATE.shared:
        STATE.store("guardrails", GUARDRAILS.state_dict())
        if drift and experiment_id in DRIFT_MONITORS:
            STATE.store(f"drift:{experiment_id}", DRIFT_MONITORS[experiment_id].state_dict())


def validate_experiment(policy_name: str, reward_type: str) -> None:
    if policy_name not in POLICY_CATALOG:
        raise InvalidRequest(f"unknown policy {policy_name}")
    if reward_type not in REWARD_TYPES:
        raise InvalidRequest(f"unknown reward type {reward_type}")
    if requires_unit_rewards(policy_name) and reward_type not in UNIT_REWARD_TYPES:
        raise InvalidRequest(f"{policy_name} needs a reward in [0, 1], and {reward_type} is not bounded")
    new_policy(policy_name)  # raises if PyTorch is missing


def fit_pipeline() -> None:
    rng = np.random.default_rng(0)
    frame = pd.DataFrame(
        {
            "customer_tenure_days": rng.integers(1, 1200, size=200),
            "purchase_frequency": rng.integers(0, 20, size=200),
            "historical_spending": rng.uniform(10, 4000, size=200),
            "cart_value": rng.uniform(20, 400, size=200),
            "previous_campaign_response": rng.random(200),
            "session_activity": rng.random(200),
            "device_type": rng.choice(["mobile", "desktop"], size=200),
            "customer_segment": rng.choice(["new", "returning", "loyal"], size=200),
            "country": rng.choice(["TR", "DE", "US"], size=200),
            "customer_age_group": rng.choice(["18-24", "25-34", "35-44"], size=200),
        }
    )
    PIPE.fit(frame)


def _context_dim() -> int:
    return int(PIPE.transform_row({}).shape[0]) if PIPE.fitted else 1


def new_policy(name: str, seed: int = 11):
    contextual = is_contextual(name)
    return make_policy(name, n_arms=len(OFFERS), seed=seed, context_dim=_context_dim() if contextual else None)


def is_contextual(name: str) -> bool:
    return bool(POLICY_CATALOG.get(name, {}).get("contextual", False))


def load_policy(db: Session, key: str, name: str):
    """The policy stored under this key, or a new one when nothing is stored yet."""
    policy = ACTIVE_POLICIES.pop(key, None)  # put back only once it is known to be complete
    saved = None if policy is None else SAVED_HISTORY.get(policy)
    if policy is None or (saved is not None and saved.stale):
        policy = _read_policy(db, key, name, policy, saved)
    ACTIVE_POLICIES[key] = policy
    return policy


def _read_policy(db: Session, key: str, name: str, policy: Any, saved: SavedHistory | None):
    row = db.get(PolicyState, key)
    state = json.loads(row.state_json) if row is not None else None
    stored = None if state is None else state.pop("history", None)
    if saved is None or stored is None or saved.history_id != stored["id"]:
        policy, saved = new_policy(name), None
    if state is not None:
        policy.load_state_dict(state)
    if stored is not None:
        known = saved.lengths if saved is not None else [0] * len(stored["lengths"])
        policy.extend_history(_history_rows(db, stored["id"], known, stored["lengths"]))
        SAVED_HISTORY[policy] = SavedHistory(stored["id"], stored["lengths"])
    return policy


def _history_rows(db: Session, history_id: str, known: list[int], lengths: list[int]) -> list[list[list[float]]]:
    streams = []
    for stream, (start, end) in enumerate(zip(known, lengths, strict=True)):
        rows = [] if start == end else (
            db.query(PolicyHistory.row_json)
            .filter(
                PolicyHistory.history_id == history_id,
                PolicyHistory.stream == stream,
                PolicyHistory.position >= start,
                PolicyHistory.position < end,
            )
            .order_by(PolicyHistory.position)
            .all()
        )
        if len(rows) != end - start:
            raise RuntimeError(f"the stored history {history_id} is incomplete")
        streams.append([json.loads(value) for (value,) in rows])
    return streams


def persist_policy(db: Session, key: str, policy) -> None:
    """Save what the policy has learned. Its history is not rewritten, only the new rows are added."""
    state = policy.compact_state()
    saved = SAVED_HISTORY.get(policy)
    added = policy.history_since(saved.lengths if saved is not None else ())
    if added:
        if saved is None:
            saved = SavedHistory(uuid.uuid4().hex, [0] * len(added))
        rows = [
            {"history_id": saved.history_id, "stream": stream, "position": start + i, "row_json": json.dumps(row)}
            for stream, (start, new) in enumerate(zip(saved.lengths, added, strict=True))
            for i, row in enumerate(new)
        ]
        if rows:
            db.execute(insert(PolicyHistory), rows)
        lengths = [start + len(new) for start, new in zip(saved.lengths, added, strict=True)]
        SAVED_HISTORY[policy] = SavedHistory(saved.history_id, lengths)
        state["history"] = {"id": saved.history_id, "lengths": lengths}
    payload = json.dumps(state)
    row = db.get(PolicyState, key)
    if row is None:
        db.add(PolicyState(experiment_id=key, policy_name=policy.name, state_json=payload))
    else:
        row.state_json = payload
        row.policy_name = policy.name
        row.updated_at = datetime.now(UTC).replace(tzinfo=None)


def delete_policy_state(db: Session, row: PolicyState) -> None:
    history = json.loads(row.state_json).get("history")
    if history is not None:
        db.execute(delete(PolicyHistory).where(PolicyHistory.history_id == history["id"]))
    db.delete(row)


def active_rollout(db: Session, experiment_id: str) -> tuple[Rollout | None, StagedRollout | None]:
    row = (
        db.query(Rollout)
        .filter(Rollout.experiment_id == experiment_id, Rollout.stage.not_in(("completed", "rolled_back")))
        .one_or_none()
    )
    return (None, None) if row is None else (row, StagedRollout.from_state(json.loads(row.state_json)))


def save_rollout(db: Session, row: Rollout, rollout: StagedRollout) -> None:
    row.stage = rollout.stage
    row.state_json = json.dumps(rollout.state_dict())
    if rollout.stage != "rolled_back":
        return
    stored = db.get(PolicyState, candidate_key(row.experiment_id))
    if stored is not None:
        delete_policy_state(db, stored)
    ACTIVE_POLICIES.pop(candidate_key(row.experiment_id), None)
    policy = db.get(PolicyRecord, row.policy_id)
    if policy is not None:
        policy.status = "ROLLED_BACK"
    db.add(
        MonitoringEvent(
            kind="rollout_rolled_back",
            payload_json=json.dumps({"experiment_id": row.experiment_id, "candidate": row.candidate, "reason": rollout.reason}),
        )
    )


def _order_value(context: dict) -> float:
    try:
        value = float(context.get("cart_value") or 0.0)
    except (TypeError, ValueError):
        return 0.0
    return value if np.isfinite(value) and value > 0 else 0.0


def _find_by_key(db: Session, experiment_id: str, key: str) -> Decision | None:
    return (
        db.query(Decision)
        .filter(Decision.experiment_id == experiment_id, Decision.idempotency_key == key)
        .one_or_none()
    )


def _candidate_choice(db: Session, experiment_id: str, row: Rollout, rollout: StagedRollout, vector):
    """Ask the candidate. If it fails, roll it back and let the current policy serve."""
    start = time.perf_counter()
    try:
        policy = load_policy(db, candidate_key(experiment_id), row.candidate)
        decision = policy.select(vector if is_contextual(row.candidate) else None)
        if not np.isfinite(decision.probabilities).all():
            raise ValueError("probabilities are not finite")
    except Exception as exc:
        rollout.roll_back(f"the candidate failed: {type(exc).__name__}: {exc}")
        return None, None
    rollout.record_latency((time.perf_counter() - start) * 1000)
    return policy, decision


def recommend(db: Session, experiment: Experiment, user_id: str, context: dict, idem: str | None) -> Decision:
    start = time.perf_counter()
    with STATE.lock():
        sync(db, experiment.id)
        db.refresh(experiment)  # a rollout may have changed the policy while this request waited
        if idem and (existing := _find_by_key(db, experiment.id, idem)) is not None:
            return existing
        row, rollout = active_rollout(db, experiment.id)
        needs_context = is_contextual(experiment.policy_name) or (row is not None and is_contextual(row.candidate))
        try:
            vector = PIPE.transform_row(context) if needs_context else None
        except ValueError as exc:
            raise InvalidRequest(str(exc)) from exc
        try:
            record = _decide(db, experiment, user_id, context, vector, row, rollout)
            record.idempotency_key = idem
            order_cost = offer_cost(record.selected_action, _order_value(context))
            latency_ms = (time.perf_counter() - start) * 1000
            tripped = GUARDRAILS.record_decision(record.selected_action, record.exploration, latency_ms, order_cost)
            if tripped:
                _store_trip(db, ALL_EXPERIMENTS, tripped)
            db.add(record)
            commit(db, experiment.id)
        except IntegrityError:
            # Another process stored the same idempotency key first.
            _recover(db, experiment.id)
            existing = _find_by_key(db, experiment.id, idem) if idem else None
            if existing is None:
                raise
            return existing
        except Exception:
            _recover(db, experiment.id)
            raise
        db.refresh(record)
        return record


def _decide(
    db: Session,
    experiment: Experiment,
    user_id: str,
    context: dict,
    vector: np.ndarray | None,
    row: Rollout | None,
    rollout: StagedRollout | None,
) -> Decision:
    decision_id = str(uuid.uuid4())
    fallback = OFFERS.index(GUARDRAILS.config.fallback_action)

    def build(name: str, action: int, probability: float, status: str, expected: float, exploration: bool, reason: str):
        return Decision(
            id=decision_id,
            experiment_id=experiment.id,
            user_id=user_id,
            context_json=json.dumps(context),
            candidate_actions=json.dumps(OFFERS),
            selected_action=OFFERS[action],
            selection_probability=probability,
            propensity_status=status,
            policy_version=f"{name}_v1",
            feature_version=PIPE.version,
            expected_reward=expected,
            exploration=exploration,
            decision_reason=reason,
        )

    stopped = GUARDRAILS.stopped(experiment.id)
    if stopped is not None:
        # The policy is not asked at all, so a slow or broken one cannot hold customers up.
        return build(experiment.policy_name, fallback, 1.0, "exact", 0.0, False, f"guardrail_{stopped}")

    key, policy, decision, variant = experiment.id, None, None, CHAMPION
    if row is not None and rollout is not None:
        variant = rollout.assign(user_id)
        if variant == CANDIDATE or rollout.stage == "shadow":
            policy, decision = _candidate_choice(db, experiment.id, row, rollout, vector)
            if policy is not None:
                persist_policy(db, candidate_key(experiment.id), policy)
        if rollout.active:
            picked = None if decision is None else OFFERS[decision.action]
            db.add(RolloutDecision(decision_id=decision_id, rollout_id=row.id, stage=rollout.stage, variant=variant, candidate_action=picked))
        save_rollout(db, row, rollout)
    if variant == CANDIDATE and policy is not None:
        key = candidate_key(experiment.id)
    else:
        policy = load_policy(db, experiment.id, experiment.policy_name)
        decision = policy.select(vector if is_contextual(experiment.policy_name) else None)
    assert decision is not None

    order_value = _order_value(context)
    checks = [GUARDRAILS.check_action(offer, offer_cost(offer, order_value), experiment.id) for offer in OFFERS]
    allowed = np.array([ok for ok, _ in checks])
    allowed[fallback] = True  # it is free, so nothing short of a stop can block it
    GUARDRAILS.state.budget_short = not allowed.all()
    # Log what was actually served: a blocked offer's probability moves to the fallback.
    executed = executed_probabilities(decision.probabilities, allowed, fallback)
    served, reason, exploration = decision.action, decision.reason, decision.exploration
    if not allowed[served]:
        served, reason, exploration = fallback, f"guardrail_{checks[served][1]}", False
    served, executed, forced = with_exploration_floor(
        served, executed, allowed, GUARDRAILS.config.min_exploration_rate, policy.rng
    )
    if forced:
        reason, exploration = "exploration_floor", True
    persist_policy(db, key, policy)
    status = "exact" if allowed.sum() == 1 else decision.propensity_status
    expected = float(decision.estimates[served])
    return build(policy.name, served, float(executed[served]), status, expected, exploration, reason)


def _reward_value(experiment: Experiment, decision: Decision, payload: dict, policies: list[str]) -> float:
    """Turn an outcome report into a reward. An empty report is an error."""
    reward = payload.get("reward")
    reward_type = experiment.reward_type
    if reward is None:
        field = {"ctr": "clicked", "retention": "retained"}.get(reward_type, "converted")
        if payload.get(field) is None:
            raise InvalidRequest(
                f"send `reward` or `{field}` for a {reward_type} experiment. Without it the reward stays pending"
            )
        if reward_type in MONEY_REWARD_TYPES and payload.get("converted") and payload.get("revenue") is None:
            raise InvalidRequest(f"a converted order needs `revenue` for a {reward_type} experiment")
        reward = compute_reward(
            RewardSpec(reward_type=reward_type),
            decision.selected_action,
            converted=bool(payload.get("converted")),
            revenue=float(payload.get("revenue") or 0.0),
            clicked=bool(payload.get("clicked")),
            retained=bool(payload.get("retained")),
        )
    value = float(reward)
    for name in policies:
        if requires_unit_rewards(name) and not 0.0 <= value <= 1.0:
            raise InvalidRequest(f"{name} needs a reward in [0, 1]")
    return value


def _converted(reward_type: str, reward: float, reported: bool | None) -> bool:
    """Whether an order happened. A bare reward implies it for conversion and money rewards."""
    if reported is not None:
        return reported
    return reward_type not in {"ctr", "retention"} and reward != 0.0


def _record_outcome(engine: GuardrailEngine, experiment_id: str, reward_type: str, reward: float, converted: bool) -> str | None:
    measures_orders = reward_type not in {"ctr", "retention"}
    return engine.record_reward(
        converted if measures_orders else None, reward if reward_type == "net_profit" else None, experiment_id
    )


def _policy_was_stopped(decision_reason: str) -> bool:
    """Outcomes of a stopped experiment say nothing about its policy."""
    return decision_reason.removeprefix("guardrail_") in STOP_REASONS


def _store_trip(db: Session, scope: str, reason: str) -> None:
    row = db.get(GuardrailTrip, scope) or GuardrailTrip(scope=scope, outcomes_after=0)
    row.reason, row.active = reason, True
    db.add(row)
    db.add(MonitoringEvent(kind="guardrail_trip", payload_json=json.dumps({"scope": scope, "reason": reason})))


def drift_monitor(db: Session, experiment_id: str) -> RewardDriftMonitor:
    """Detector for one experiment. After a restart it is rebuilt from the stored rewards."""
    monitor = DRIFT_MONITORS.get(experiment_id)
    if monitor is None:
        monitor = RewardDriftMonitor()
        shared = STATE.load(f"drift:{experiment_id}")
        if shared is not None:
            monitor.load_state_dict(shared)
        else:
            for (value,) in _reward_rows(db, experiment_id):
                monitor.update(value)
        DRIFT_MONITORS[experiment_id] = monitor
    return monitor


def _reward_rows(db: Session, experiment_id: str):
    return (
        db.query(RewardEvent.reward)
        .join(Decision, Decision.id == RewardEvent.decision_id)
        .filter(Decision.experiment_id == experiment_id)
        .order_by(RewardEvent.id)
        .all()
    )


def drift_report(db: Session, experiment: Experiment, window: int = 50) -> dict[str, Any]:
    """Detector status plus a rolling mean of the reward for the dashboard."""
    with STATE.lock():
        sync(db, experiment.id)
        status = drift_monitor(db, experiment.id).status()
        rewards = np.array([value for (value,) in _reward_rows(db, experiment.id)], dtype=float)
    series: list[dict[str, float]] = []
    if len(rewards) >= window:
        totals = np.cumsum(np.insert(rewards, 0, 0.0))
        rolling = (totals[window:] - totals[:-window]) / window
        step = max(1, len(rolling) // 300)
        series = [{"t": i + window, "rolling_mean": float(rolling[i])} for i in range(0, len(rolling), step)]
    return {
        "experiment_id": experiment.id,
        "name": experiment.name,
        "policy_name": experiment.policy_name,
        "reward_type": experiment.reward_type,
        "window": window,
        "series": series,
        **status,
    }


def apply_reward(db: Session, decision: Decision, payload: dict) -> dict:
    experiment = db.get(Experiment, decision.experiment_id)
    if experiment is None:
        raise InvalidRequest("the experiment for this decision no longer exists")
    with STATE.lock():
        sync(db, experiment.id)
        db.refresh(experiment)
        existing = db.query(RewardEvent).filter(RewardEvent.decision_id == decision.id).one_or_none()
        if existing is not None:
            return {"status": "duplicate", "reward": existing.reward}
        row, rollout = active_rollout(db, experiment.id)
        names = [experiment.policy_name, *([row.candidate] if row is not None else [])]
        reward = _reward_value(experiment, decision, payload, names)
        converted = _converted(experiment.reward_type, reward, payload.get("converted"))
        monitor = drift_monitor(db, experiment.id)
        try:
            # The unique constraint also stops a second process, so claim the row before learning.
            db.add(RewardEvent(decision_id=decision.id, reward=reward, converted=converted))
            db.flush()
            context = json.loads(decision.context_json)
            vector = PIPE.transform_row(context) if any(map(is_contextual, names)) else None
            action = OFFERS.index(decision.selected_action)
            policy = load_policy(db, experiment.id, experiment.policy_name)
            policy.update(action, reward, vector if is_contextual(experiment.policy_name) else None)
            persist_policy(db, experiment.id, policy)
            if row is not None and rollout is not None:
                _teach_candidate(db, decision.id, row, rollout, action, reward, vector)
            alert = monitor.update(reward)
            if alert.detected:
                db.add(
                    MonitoringEvent(
                        kind="reward_drift",
                        payload_json=json.dumps({"experiment_id": experiment.id, **monitor.alarms[-1]}),
                    )
                )
            if not _policy_was_stopped(decision.decision_reason):
                tripped = _record_outcome(GUARDRAILS, experiment.id, experiment.reward_type, reward, converted)
                if tripped:
                    _store_trip(db, experiment.id, tripped)
            commit(db, experiment.id, drift=True)
        except Exception as exc:
            _recover(db, experiment.id)
            if isinstance(exc, IntegrityError):
                stored = db.query(RewardEvent).filter(RewardEvent.decision_id == decision.id).one_or_none()
                if stored is not None:
                    return {"status": "duplicate", "reward": stored.reward}
            raise
    return {"status": "accepted", "reward": reward, "drift_detected": alert.detected}


def _teach_candidate(
    db: Session, decision_id: str, row: Rollout, rollout: StagedRollout, action: int, reward: float, vector: np.ndarray | None
) -> None:
    """The candidate learns from every outcome. Only outcomes of this stage are compared."""
    key = candidate_key(row.experiment_id)
    try:
        candidate = load_policy(db, key, row.candidate)
        candidate.update(action, reward, vector if is_contextual(row.candidate) else None)
        persist_policy(db, key, candidate)
    except Exception as exc:
        rollout.roll_back(f"the candidate failed: {type(exc).__name__}: {exc}")
    link = db.get(RolloutDecision, decision_id)
    if rollout.active and link is not None and link.rollout_id == row.id and link.stage == rollout.stage:
        rollout.record_outcome(link.variant, reward)
    save_rollout(db, row, rollout)


def restore_guardrails(db: Session) -> None:
    """Rebuild limits, trips, spend, and outcome counters, so a restart changes nothing."""
    limits = db.get(GuardrailSettings, 1)
    GUARDRAILS.config = GuardrailConfig(**json.loads(limits.limits_json)) if limits else GuardrailConfig()
    state = GuardrailState()
    GUARDRAILS.state = state
    for action, context_json, exploration in db.query(
        Decision.selected_action, Decision.context_json, Decision.exploration
    ):
        state.decisions += 1
        state.explorations += int(exploration)
        state.exposures[action] = state.exposures.get(action, 0) + 1
        state.spent += offer_cost(action, _order_value(json.loads(context_json)))
    trips = {row.scope: row for row in db.query(GuardrailTrip)}
    outcomes = (
        db.query(
            RewardEvent.id, Experiment.id, Experiment.reward_type, RewardEvent.reward, RewardEvent.converted, Decision.decision_reason
        )
        .join(Decision, Decision.id == RewardEvent.decision_id)
        .join(Experiment, Experiment.id == Decision.experiment_id)
        .order_by(RewardEvent.id)
    )
    for event_id, experiment_id, reward_type, reward, converted, reason in outcomes:
        trip = trips.get(experiment_id)
        if not _policy_was_stopped(reason) and (trip is None or event_id > trip.outcomes_after):
            _record_outcome(GUARDRAILS, experiment_id, reward_type, reward, converted)
    # The stored trips decide. Replaying old outcomes under new limits must not add or drop one.
    state.tripped = {scope: row.reason for scope, row in trips.items() if row.active}


def guardrail_status(db: Session) -> dict[str, Any]:
    with STATE.lock():
        sync(db)
        return GUARDRAILS.status()


def update_guardrails(db: Session, changes: dict[str, Any]) -> dict[str, Any]:
    with STATE.lock():
        sync(db)
        limits = {**vars(GUARDRAILS.config), **changes}
        row = db.get(GuardrailSettings, 1) or GuardrailSettings(id=1)
        row.limits_json = json.dumps(limits)
        db.add(row)
        db.add(AuditLog(action="guardrail_limits", payload_json=json.dumps(changes)))
        GUARDRAILS.config = GuardrailConfig(**limits)
        GUARDRAILS.state.budget_short = False
        try:
            commit(db)
        except Exception:
            db.rollback()
            restore_guardrails(db)
            raise
        return GUARDRAILS.status()


def reset_guardrail(db: Session, scope: str) -> dict[str, Any]:
    """Let a tripped experiment serve again and judge it on new outcomes only."""
    with STATE.lock():
        sync(db)
        row = db.get(GuardrailTrip, scope)
        if row is None or not row.active:
            raise InvalidRequest(f"{scope} is not tripped")
        row.active = False
        row.outcomes_after = db.query(func.max(RewardEvent.id)).scalar() or 0
        db.add(AuditLog(action="guardrail_reset", payload_json=json.dumps({"scope": scope, "reason": row.reason})))
        GUARDRAILS.reset(scope)
        commit(db)
        return GUARDRAILS.status()
