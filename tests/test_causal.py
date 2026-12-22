import numpy as np

from adaptivelab.causal.uplift import (
    CausalForestProxy,
    DoublyRobustLearner,
    OfferEconomics,
    SLearner,
    TLearner,
    TwoModelUplift,
    XLearner,
    cost_sensitive_action,
    one_vs_control_effects,
    qini_curve,
)


def test_t_learner_recovers_positive_uplift_direction():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(600, 3))
    t = rng.integers(0, 2, size=600)
    y = 0.2 + t * 0.5 + rng.normal(0, 0.05, size=600)
    learner = TLearner().fit(x, t, y)
    pred = learner.predict_uplift(x)
    assert pred.mean() > 0.2
    curve = qini_curve(pred, t, y)
    assert "auuc" in curve


def test_cost_sensitive_policy_can_reject_expensive_offer():
    action = cost_sensitive_action(
        {"discount_10": 0.05, "free_shipping": 0.04},
        {
            "discount_10": OfferEconomics(conversion_value=20, cost=8),
            "free_shipping": OfferEconomics(conversion_value=20, cost=0.2),
        },
    )
    assert action == "free_shipping"


def _xy():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(240, 3))
    t = rng.integers(0, 2, size=240)
    y = 0.1 + 0.3 * t + 0.05 * x[:, 0] + rng.normal(0, 0.05, size=240)
    return x, t, y


def test_all_uplift_learners_fit():
    x, t, y = _xy()
    for learner in [TwoModelUplift(), SLearner(), XLearner(), DoublyRobustLearner(), CausalForestProxy()]:
        pred = learner.fit(x, t, y).predict_uplift(x)
        assert pred.shape == (len(x),)
    effects = one_vs_control_effects(x, t, y, control=0)
    assert 1 in effects
