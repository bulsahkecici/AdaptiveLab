from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, StringConstraints, model_validator


class ExperimentCreate(BaseModel):
    name: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]
    scenario: str = "ecommerce"
    policy_name: str = "linucb_epsilon"
    reward_type: str = "net_profit"


class DecisionRequest(BaseModel):
    experiment_id: str
    user_id: str = Field(min_length=1, max_length=128)
    context: dict[str, Any]
    idempotency_key: str | None = Field(default=None, max_length=128)


class RewardRequest(BaseModel):
    """An observed outcome. Leave out what was not observed. Omitted fields are not zeros."""

    reward: float | None = Field(default=None, ge=-1e9, le=1e9, allow_inf_nan=False)
    converted: bool | None = None
    revenue: float | None = Field(default=None, ge=0, le=1e9, allow_inf_nan=False)
    clicked: bool | None = None
    retained: bool | None = None


class PolicyCreate(BaseModel):
    name: str


class ValidationRequest(BaseModel):
    reward_type: str = "net_profit"


class RolloutCreate(BaseModel):
    policy_id: str
    # The ramp ends once a loss larger than this share of the current reward is ruled out.
    margin: float = Field(default=0.2, gt=0, le=1)
    min_outcomes: int = Field(default=200, ge=50, le=1_000_000)


class RehearsalRequest(BaseModel):
    candidate: str = "linucb"
    champion: str = "linucb_epsilon"
    reward_type: Literal["conversion", "net_profit"] = "conversion"
    seed: int = Field(default=0, ge=0)


class GuardrailLimits(BaseModel):
    """Send only the limits to change."""

    max_discount_budget: float | None = Field(default=None, ge=0, le=1e12, allow_inf_nan=False)
    min_exploration_rate: float | None = Field(default=None, ge=0, le=1)
    min_conversion: float | None = Field(default=None, ge=0, lt=1)
    min_net_profit: float | None = Field(default=None, ge=-1e9, le=1e9, allow_inf_nan=False)
    max_latency_ms: float | None = Field(default=None, gt=0, le=1e6, allow_inf_nan=False)
    kill_switch: bool | None = None


class GuardrailReset(BaseModel):
    # An experiment id, or "*" for a latency trip, which stops all of them.
    scope: str


class SimulationRequest(BaseModel):
    algorithm: str = "thompson_bernoulli"
    n_arms: int = Field(default=5, ge=2, le=20)
    horizon: int = Field(default=300, ge=1, le=20_000)
    seed: int = Field(default=7, ge=0)
    epsilon: float = Field(default=0.1, ge=0, le=1)
    alpha: float = Field(default=0.8, ge=0)
    environment: Literal["bernoulli", "contextual", "ecommerce", "budget"] = "bernoulli"
    means: list[Annotated[float, Field(ge=0, le=1)]] = Field(default_factory=lambda: [0.2, 0.35, 0.5, 0.4, 0.3])
    contextual: bool = False
    drift: Literal["stationary", "abrupt"] = "stationary"
    budget: float | None = Field(default=None, ge=0)
    alpha0: float = Field(default=1.0, gt=0)
    beta0: float = Field(default=1.0, gt=0)
    reward_type: Literal["conversion", "net_profit"] = "conversion"

    @model_validator(mode="after")
    def enough_means(self) -> "SimulationRequest":
        if self.environment in {"bernoulli", "budget"} and not self.contextual and len(self.means) < self.n_arms:
            raise ValueError("means must list one value per arm")
        return self


class OffPolicyRequest(BaseModel):
    n: int = Field(default=800, ge=50, le=20_000)
    seed: int = Field(default=3, ge=0)
    clip: float = Field(default=20.0, gt=0)
    # The log comes from contextual_softmax. Scoring that same policy would prove nothing.
    target_policy: str = "linucb_epsilon"


class UpliftRequest(BaseModel):
    n: int = Field(default=2000, ge=200, le=100_000)
    seed: int = Field(default=5, ge=0)
    learner: Literal["t_learner", "x_learner"] = "t_learner"


class BenchmarkRequest(BaseModel):
    scenarios: list[str] = Field(default_factory=lambda: ["S1", "S4", "S6"], min_length=1)
    horizon: int = Field(default=500, ge=1, le=5000)
    seeds: list[Annotated[int, Field(ge=0)]] = Field(default_factory=lambda: [11, 23], min_length=1, max_length=50)
