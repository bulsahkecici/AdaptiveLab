from __future__ import annotations

from datetime import UTC, datetime

from sqlalchemy import Boolean, DateTime, Float, Integer, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column

from app.core.db import Base


def _now() -> datetime:
    """Naive UTC, which is how the columns store time."""
    return datetime.now(UTC).replace(tzinfo=None)


class Experiment(Base):
    __tablename__ = "experiments"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(200))
    scenario: Mapped[str] = mapped_column(String(64), default="ecommerce")
    status: Mapped[str] = mapped_column(String(32), default="draft")
    policy_name: Mapped[str] = mapped_column(String(64), default="linucb")
    reward_type: Mapped[str] = mapped_column(String(64), default="net_profit")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)


class PolicyRecord(Base):
    __tablename__ = "policies"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(64))
    family: Mapped[str] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(String(32), default="DRAFT")
    version: Mapped[str] = mapped_column(String(64), default="v1")


class Decision(Base):
    __tablename__ = "decisions"
    __table_args__ = (UniqueConstraint("experiment_id", "idempotency_key", name="uq_decision_idempotency"),)
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    experiment_id: Mapped[str] = mapped_column(String(64), index=True)
    user_id: Mapped[str] = mapped_column(String(128), index=True)
    idempotency_key: Mapped[str | None] = mapped_column(String(128), nullable=True)
    context_json: Mapped[str] = mapped_column(Text)
    candidate_actions: Mapped[str] = mapped_column(Text)
    selected_action: Mapped[str] = mapped_column(String(64))
    selection_probability: Mapped[float] = mapped_column(Float)
    propensity_status: Mapped[str] = mapped_column(String(32), default="exact")
    policy_version: Mapped[str] = mapped_column(String(64))
    feature_version: Mapped[str] = mapped_column(String(64), default="features_v1")
    expected_reward: Mapped[float] = mapped_column(Float, default=0.0)
    exploration: Mapped[bool] = mapped_column(Boolean, default=False)
    decision_reason: Mapped[str] = mapped_column(String(64), default="policy")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)


class RewardEvent(Base):
    __tablename__ = "reward_events"
    __table_args__ = (UniqueConstraint("decision_id", name="uq_reward_decision"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    decision_id: Mapped[str] = mapped_column(String(64), index=True)
    reward: Mapped[float] = mapped_column(Float)
    converted: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)


class PolicyState(Base):
    __tablename__ = "policy_states"
    experiment_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    policy_name: Mapped[str] = mapped_column(String(64))
    state_json: Mapped[str] = mapped_column(Text)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=_now)


class PolicyHistory(Base):
    """Training rows of a policy. They are only ever added, so saving a policy does not rewrite them."""

    __tablename__ = "policy_history"
    history_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    stream: Mapped[int] = mapped_column(Integer, primary_key=True)
    position: Mapped[int] = mapped_column(Integer, primary_key=True)
    row_json: Mapped[str] = mapped_column(Text)


class Simulation(Base):
    __tablename__ = "simulations"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    status: Mapped[str] = mapped_column(String(32), default="queued")
    config_json: Mapped[str] = mapped_column(Text)
    result_json: Mapped[str] = mapped_column(Text, default="{}")


class BenchmarkRun(Base):
    __tablename__ = "benchmark_runs"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    status: Mapped[str] = mapped_column(String(32), default="queued")
    result_json: Mapped[str] = mapped_column(Text, default="{}")


class EvaluationResult(Base):
    __tablename__ = "evaluation_results"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    kind: Mapped[str] = mapped_column(String(64))
    result_json: Mapped[str] = mapped_column(Text)


class MonitoringEvent(Base):
    __tablename__ = "monitoring_events"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    kind: Mapped[str] = mapped_column(String(64))
    payload_json: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)


class AuditLog(Base):
    __tablename__ = "audit_logs"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    action: Mapped[str] = mapped_column(String(64))
    payload_json: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)


class PolicyEvaluation(Base):
    """One validation run of a registered policy, with its evidence."""

    __tablename__ = "policy_evaluations"
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    policy_id: Mapped[str] = mapped_column(String(64), index=True)
    reward_type: Mapped[str] = mapped_column(String(64))
    passed: Mapped[bool] = mapped_column(Boolean)
    result_json: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)


class Rollout(Base):
    __tablename__ = "rollouts"
    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    experiment_id: Mapped[str] = mapped_column(String(64), index=True)
    policy_id: Mapped[str] = mapped_column(String(64), index=True)
    candidate: Mapped[str] = mapped_column(String(64))
    champion: Mapped[str] = mapped_column(String(64))
    stage: Mapped[str] = mapped_column(String(32))
    state_json: Mapped[str] = mapped_column(Text)
    offline_json: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_now)


class RolloutDecision(Base):
    """Which policy served a decision, and what the candidate would have picked."""

    __tablename__ = "rollout_decisions"
    decision_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    rollout_id: Mapped[str] = mapped_column(String(64), index=True)
    stage: Mapped[str] = mapped_column(String(32))
    variant: Mapped[str] = mapped_column(String(32))
    candidate_action: Mapped[str | None] = mapped_column(String(64), nullable=True)


class GuardrailSettings(Base):
    __tablename__ = "guardrail_settings"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    limits_json: Mapped[str] = mapped_column(Text)


class GuardrailTrip(Base):
    """The last trip of one experiment, or of all of them (`*`)."""

    __tablename__ = "guardrail_trips"
    scope: Mapped[str] = mapped_column(String(64), primary_key=True)
    reason: Mapped[str] = mapped_column(String(32))
    active: Mapped[bool] = mapped_column(Boolean, default=True)
    # Outcomes up to this reward were already judged, so a restart must not count them again.
    outcomes_after: Mapped[int] = mapped_column(Integer, default=0)
