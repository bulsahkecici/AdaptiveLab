"""Headline replay and real customers. The downloads stay out of Git, so these tests write small copies."""

import zipfile

import numpy as np
import pandas as pd
import pytest

from adaptivelab.environments import retail
from adaptivelab.environments.bandits import EcommerceOfferEnv
from adaptivelab.evaluation import real_customers
from adaptivelab.evaluation.headline_tests import (
    HeadlineTest,
    replay_test,
    run_headline_study,
    select_tests,
)
from adaptivelab.policies.registry import make_policy

# --- Upworthy ---


def _package(test, created, viewers=2000, clicks=20, headline="a", image="x"):
    return {
        "clickability_test_id": test, "created_at": created, "impressions": viewers,
        "clicks": clicks, "headline": headline, "eyecatcher_id": image,
    }  # fmt: skip


def test_only_reliable_and_large_enough_headline_tests_are_replayed():
    good, bad = "2014-05-01 10:00:00.123", "2013-09-01 10:00:00"
    rows = [
        _package("good", good), _package("good", good, clicks=30, headline="b"),
        _package("repeat", good), _package("repeat", good),
        _package("doubtful", bad), _package("doubtful", bad, viewers=3000, headline="b"),
        _package("straddles", "2013-06-24 23:00:00"), _package("straddles", "2013-06-25 01:00:00", headline="b"),
        _package("small", good), _package("small", good, viewers=999, headline="b"),
        _package("alone", good),
    ]  # fmt: skip
    tests, summary = select_tests(pd.DataFrame(rows))
    assert [test.has_repeats for test in tests] == [False, True]
    assert tests[0].clicks.tolist() == [20, 30] and tests[0].horizon == 1600
    assert summary["tests_in_archive"] == 6
    assert (summary["unreliable_period"], summary["too_small"], summary["tests_used"]) == (2, 2, 2)
    assert summary["imbalanced_share"]["unreliable"] == 0.5


def _tests_with_rates(rates, count, viewers=1500, seed=0):
    rng = np.random.default_rng(seed)
    size = np.full(len(rates), viewers)
    return [HeadlineTest(size, rng.binomial(size, rates)) for _ in range(count)]


def test_replay_finds_no_gain_when_all_headlines_are_equally_good():
    """Observed rates differ by luck. Treating them as the truth would invent a gain here."""
    tests = _tests_with_rates([0.03] * 5, 250)
    observed = np.mean([(t.clicks / t.viewers).max() / (t.clicks / t.viewers).mean() for t in tests])
    assert observed > 1.1  # what picking the observed winner would claim
    for row in run_headline_study(tests, ("random", "explore_then_commit", "thompson_bernoulli"))["rows"]:
        assert row["extra_clicks"][1] - 0.02 < 0 < row["extra_clicks"][2] + 0.02, row
        assert row["kept_headline"][1] - 0.02 < 0 < row["kept_headline"][2] + 0.02, row


def _live(rates, horizon, policy_name, seed, batch=50):
    """The same policy on fresh visitors with known click rates."""
    rng = np.random.default_rng([seed, 9])
    rates, policy = rng.permutation(rates), make_policy(policy_name, len(rates), seed=seed)
    shown, clicks = np.zeros(len(rates)), 0
    for _ in range(horizon // batch):
        counts = rng.multinomial(batch, policy.select().probabilities)
        for arm in np.flatnonzero(counts):
            for outcome in rng.random(counts[arm]) < rates[arm]:
                policy.update(int(arm), float(outcome))
                clicks += int(outcome)
        shown += counts
    return clicks / horizon, rates[int(np.argmax(shown))]


@pytest.mark.parametrize("name", ["epsilon_greedy", "thompson_bernoulli"])
def test_replay_matches_a_live_run_with_the_same_click_rates(name):
    rates = np.array([0.02, 0.05, 0.1])
    tests = _tests_with_rates(rates, 300, seed=1)
    replayed = [replay_test(test, name, seed) for seed, test in enumerate(tests)]
    live = np.array([_live(rates, tests[0].horizon, name, seed) for seed in range(300)])
    clicks = np.array([run["clicks"] for run in replayed]) / tests[0].horizon
    kept = np.array([run["kept_rate"] for run in replayed])
    for ours, truth in ((clicks, live[:, 0]), (kept, live[:, 1])):
        error = np.sqrt(ours.var() / len(ours) + truth.var() / len(truth))
        assert abs(ours.mean() - truth.mean()) < 3 * error + 1e-4
    assert clicks.mean() > 1.2 * rates.mean()  # it does learn


def test_the_position_of_a_headline_gives_nothing_away():
    """In the archive the first headline is better than average. Trying it first must not count as skill."""
    tests = _tests_with_rates([0.2, 0.05, 0.05, 0.05], 300)
    paths = [replay_test(test, "explore_then_commit", seed)["path"] for seed, test in enumerate(tests)]
    assert np.mean([path[1] for path in paths]) / 100 == pytest.approx(0.0875, abs=0.02)  # 100 viewers, nothing learned


def test_an_outcome_is_never_used_twice():
    """One headline is always clicked, the other never, so clicks count how often it was shown."""
    test = HeadlineTest(np.array([1000, 1200]), np.array([0, 1200]))
    result = replay_test(test, "epsilon_greedy", seed=0, batch=50)
    assert test.horizon == 800
    assert 600 < result["clicks"] <= 800 and len(result["path"]) == 16
    assert (result["kept_rate"], result["average_rate"]) == (1.0, 0.5)
    assert replay_test(test, "epsilon_greedy", seed=0, batch=50) == result


# --- Online Retail II ---


def _line(invoice, customer, day, quantity=1, price=10.0, code="85048"):
    return {
        "Invoice": invoice, "StockCode": code, "Quantity": quantity,
        "InvoiceDate": pd.Timestamp(day), "Price": price, "Customer ID": customer,
    }  # fmt: skip


LINES = [
    _line("500001", 1.0, "2010-01-01", quantity=3),
    _line("500002", 1.0, "2010-12-02", quantity=5),
    _line("500002", 1.0, "2010-12-02", price=2.5, code="22423A"),
    _line("500002", 1.0, "2010-12-02", price=9.0, code="POST"),
    _line("C500003", 1.0, "2010-12-03", quantity=-5),
    _line("500004", np.nan, "2010-12-03"),
    _line("500005", 2.0, "2010-12-04", price=0.0),
    _line("500006", 2.0, "2010-12-05", quantity=2),
    _line("500007", 1.0, "2010-12-12", quantity=4),
]


def test_orders_carry_the_history_before_them_and_nothing_else():
    orders = retail.orders_from_lines(pd.DataFrame(LINES))
    assert orders.value.tolist() == [52.5, 20.0, 40.0]
    assert orders.previous_orders.tolist() == [1, 0, 2]
    assert orders.previous_spending.tolist() == [30.0, 0.0, 82.5]
    assert orders.tenure_days.tolist() == [335, 0, 345]


def test_orders_in_both_sheets_of_the_workbook_count_once(tmp_path):
    pytest.importorskip("openpyxl")
    workbook, archive = tmp_path / "online_retail_II.xlsx", tmp_path / "retail.zip"
    with pd.ExcelWriter(workbook) as writer:
        pd.DataFrame(LINES[:4]).to_excel(writer, sheet_name="Year 2009-2010", index=False)
        pd.DataFrame(LINES[1:]).to_excel(writer, sheet_name="Year 2010-2011", index=False)
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.write(workbook, workbook.name)
    orders = retail.load_orders(archive, tmp_path / "cache")
    assert orders.value.tolist() == [52.5, 20.0, 40.0]
    archive.unlink()  # the second read comes from the cache
    assert retail.load_orders(archive, tmp_path / "cache").previous_spending.tolist() == [30.0, 0.0, 82.5]


def _orders(n=6000, seed=0):
    rng = np.random.default_rng(seed)
    previous = rng.integers(0, 30, n).astype(float)
    return retail.Orders(rng.lognormal(5.7, 0.8, n), previous, previous * 300, previous * 20)


def test_real_customers_replace_only_what_the_data_contains():
    orders = _orders()
    real, generated = retail.RetailOfferEnv(orders, seed=4), EcommerceOfferEnv(seed=4)
    for env in (real, generated):
        env.reset(4)
    a, b = np.array([real.context() for _ in range(1000)]), np.array([generated.context() for _ in range(1000)])
    column = {name: i for i, name in enumerate(real.FEATURES)}
    for name in ("device_mobile", "previous_response", "session_activity"):
        assert np.array_equal(a[:, column[name]], b[:, column[name]])
    # Consecutive orders, in the sequence of the data.
    returning = (orders.previous_orders > 0).astype(float)
    windows = [np.array_equal(returning[i : i + 1000], a[:, column["returning"]]) for i in range(len(orders) - 999)]
    assert sum(windows) == 1
    assert np.median(a[:, column["cart_value"]]) * real.CART_SCALE == pytest.approx(np.exp(4.4), rel=0.1)
    assert a.min() >= 0 and a.max() <= 1
    # The response to an offer is the simulator's own.
    assert np.array_equal(real.conversion_probs(a[0]), generated.conversion_probs(a[0]))


def test_a_run_needs_enough_real_orders():
    with pytest.raises(ValueError, match="cannot fill"):
        retail.RetailOfferEnv(_orders(100), horizon=1000)


def test_real_customer_study_compares_both_kinds_of_customers(monkeypatch):
    monkeypatch.setattr(real_customers, "HORIZONS", (50, 400))
    result = real_customers.run_real_customer_study(_orders(), replications=3, policies=["linucb", "epsilon_greedy"])
    assert len(result["baselines"]) == 8 and len(result["rows"]) == 16
    for row in result["baselines"]:
        assert row["random"][0] < row["best_single_offer"][0] <= row["best_offer_per_customer"][0]
        assert 0 < row["single_offer_share"] <= 1
    for row in result["rows"]:
        assert row["gain_share"][0] <= 1 and row["mean_regret"] >= 0
        assert "regret_by_seed" not in row


def test_references_and_policies_meet_the_same_customers(monkeypatch):
    """Regret compares the two, so a policy must never beat the best offer per customer."""
    monkeypatch.setattr(real_customers, "HORIZONS", (300,))
    monkeypatch.setattr(real_customers, "_orders", _orders())
    for customers in real_customers.CUSTOMERS:
        for reward in real_customers.REWARDS:
            reference = real_customers._run_references((customers, reward, 5))["earned"][300]
            run = real_customers._run_policy((customers, reward, 5, "linucb"))
            env = real_customers._make_env(customers, reward, 5)
            env.reset(5)
            optimal = []
            for _ in range(300):
                context = env.context()
                optimal.append(env.expected_rewards(context).max())
                env.sample_reward(1, context)
            assert reference["best_offer_per_customer"] == pytest.approx(np.mean(optimal))
            assert run["earned"][300] < reference["best_offer_per_customer"]
