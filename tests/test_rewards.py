import pytest

from adaptivelab.rewards.engine import PendingRewardStore, RewardSpec, compute_reward


def test_reward_types_remain_configurable():
    conversion = compute_reward(RewardSpec(reward_type="conversion"), "free_shipping", True, 90.0)
    profit = compute_reward(RewardSpec(reward_type="net_profit"), "free_shipping", True, 90.0)
    assert conversion == 1.0
    assert profit != conversion


@pytest.mark.parametrize(
    "reward_type", ["conversion", "revenue", "gross_profit", "ctr", "retention", "cost_adjusted"]
)
def test_every_reward_type_gives_a_value(reward_type):
    spec = RewardSpec(reward_type=reward_type)
    assert compute_reward(spec, "free_shipping", True, 80.0, True, True) is not None


def test_a_discount_lowers_the_profit_of_a_sale():
    spec = RewardSpec(reward_type="net_profit")
    assert compute_reward(spec, "no_discount", True, 100.0) > compute_reward(spec, "discount_10", True, 100.0)


def test_missing_reward_is_not_zero():
    store = PendingRewardStore()
    store.register("d1", {"action": "free_shipping"})
    assert store.missing_rate() == 1.0
    assert "d1" not in store.completed
    assert store.complete("d1", 3.2) is True
    assert store.complete("d1", 3.2) is False
