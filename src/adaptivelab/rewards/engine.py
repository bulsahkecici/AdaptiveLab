"""Configurable reward definitions and pending-feedback handling."""

from __future__ import annotations

from dataclasses import dataclass

PRODUCT_COST_RATE = 0.45

# What each offer costs the shop per converted order, on top of the product cost.
# Shoppers normally pay for delivery, so shipping is a cost only when it is waived.
# The simulator, the reward engine, and the budget guardrail all read this table.
OFFER_COSTS: dict[str, dict[str, float]] = {
    "no_discount": {"fixed": 0.0, "rate": 0.0},
    "free_shipping": {"fixed": 6.0, "rate": 0.0},
    "discount_10": {"fixed": 0.0, "rate": 0.10},
    "loyalty_reward": {"fixed": 4.0, "rate": 0.0},
    "next_purchase_coupon": {"fixed": 5.0, "rate": 0.0},
}

UNIT_REWARD_TYPES = frozenset({"conversion", "ctr", "retention"})
MONEY_REWARD_TYPES = frozenset({"revenue", "gross_profit", "net_profit", "cost_adjusted"})
REWARD_TYPES = UNIT_REWARD_TYPES | MONEY_REWARD_TYPES


def offer_cost(action: str, order_value: float) -> float:
    """Cost of honouring an offer on an order of the given value."""
    cost = OFFER_COSTS[action]
    return cost["fixed"] + cost["rate"] * order_value


@dataclass
class RewardSpec:
    reward_type: str = "net_profit"
    product_cost_rate: float = PRODUCT_COST_RATE
    clip_min: float | None = None
    clip_max: float | None = None


def compute_reward(
    spec: RewardSpec,
    action: str,
    converted: bool,
    revenue: float,
    clicked: bool = False,
    retained: bool = False,
) -> float:
    promo_cost = offer_cost(action, revenue)
    if spec.reward_type == "conversion":
        value = float(converted)
    elif spec.reward_type == "revenue":
        value = float(revenue if converted else 0.0)
    elif spec.reward_type == "gross_profit":
        value = float((revenue * (1 - spec.product_cost_rate)) if converted else 0.0)
    elif spec.reward_type == "net_profit":
        if not converted:
            value = 0.0
        else:
            value = revenue * (1 - spec.product_cost_rate) - promo_cost
    elif spec.reward_type == "ctr":
        value = float(clicked)
    elif spec.reward_type == "retention":
        value = float(retained)
    elif spec.reward_type == "cost_adjusted":
        value = float(revenue - promo_cost) if converted else 0.0
    else:
        raise ValueError(f"unknown reward type {spec.reward_type}")
    if spec.clip_min is not None:
        value = max(spec.clip_min, value)
    if spec.clip_max is not None:
        value = min(spec.clip_max, value)
    return float(value)


class PendingRewardStore:
    def __init__(self) -> None:
        self.pending: dict[str, dict] = {}
        self.completed: dict[str, float] = {}

    def register(self, decision_id: str, payload: dict) -> None:
        if decision_id in self.completed or decision_id in self.pending:
            return
        self.pending[decision_id] = payload

    def complete(self, decision_id: str, reward: float) -> bool:
        if decision_id in self.completed:
            return False
        if decision_id not in self.pending:
            raise KeyError(decision_id)
        self.completed[decision_id] = reward
        del self.pending[decision_id]
        return True

    def missing_rate(self) -> float:
        total = len(self.pending) + len(self.completed)
        return 0.0 if total == 0 else len(self.pending) / total
