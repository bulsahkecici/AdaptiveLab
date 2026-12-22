"""Compare the implementations with separately written computations of the same quantity."""

import numpy as np
import pytest
from scipy import integrate, optimize, stats
from sklearn.linear_model import Ridge

from adaptivelab.causal.uplift import qini_curve
from adaptivelab.contextual.policies import LinUCB
from adaptivelab.off_policy import estimators as ope
from adaptivelab.policies.classical import KLUCB, UCB1, BernoulliThompsonSampling


def test_ucb1_index():
    policy = UCB1(3)
    policy.counts, policy.sums, policy.t = np.array([5.0, 9.0, 20.0]), np.array([2.0, 5.0, 9.0]), 34
    assert np.allclose(policy.scores(), policy.sums / policy.counts + np.sqrt(2 * np.log(34) / policy.counts))


def test_kl_ucb_index_solves_its_equation():
    mean, n, t = 0.3, 17, 90
    budget = (np.log(t) + 3 * np.log(np.log(t))) / n

    def excess(q):
        return mean * np.log(mean / q) + (1 - mean) * np.log((1 - mean) / (1 - q)) - budget

    assert KLUCB(2)._index(mean, n, t) == pytest.approx(optimize.brentq(excess, mean, 1 - 1e-12), abs=1e-6)


def test_thompson_propensity_matches_the_posterior_integral():
    policy = BernoulliThompsonSampling(3, propensity_samples=200_000)
    policy.alpha, policy.beta = np.array([3.0, 5.0, 2.0]), np.array([4.0, 3.0, 6.0])
    posterior = [stats.beta(a, b) for a, b in zip(policy.alpha, policy.beta, strict=True)]
    exact = [
        integrate.quad(lambda x, i=i: posterior[i].pdf(x) * np.prod([p.cdf(x) for j, p in enumerate(posterior) if j != i]), 0, 1)[0]
        for i in range(3)
    ]
    assert np.allclose(policy._monte_carlo_probs(), exact, atol=0.006)


def test_linucb_is_ridge_regression_plus_a_confidence_width():
    rng = np.random.default_rng(0)
    policy = LinUCB(2, 4, alpha=0.8)
    rows: list[list[np.ndarray]] = [[], []]
    rewards: list[list[float]] = [[], []]
    for _ in range(200):
        arm, x, y = int(rng.integers(2)), rng.normal(size=4), float(rng.random())
        policy.update(arm, y, x)
        rows[arm].append(x)
        rewards[arm].append(y)
    x = rng.normal(size=4)
    scores, means = policy.scores(x)
    for arm in (0, 1):
        design = np.array(rows[arm])
        ridge = Ridge(alpha=1.0, fit_intercept=False).fit(design, rewards[arm]).predict([x])[0]
        width = 0.8 * np.sqrt(x @ np.linalg.inv(np.eye(4) + design.T @ design) @ x)
        assert means[arm] == pytest.approx(ridge)
        assert scores[arm] == pytest.approx(ridge + width)


@pytest.fixture(scope="module")
def logged():
    """A log over three contexts and four actions whose target value is known exactly."""
    rng = np.random.default_rng(0)
    q, weight = rng.random((3, 4)), np.array([0.2, 0.5, 0.3])
    logging, target = rng.dirichlet(np.ones(4) * 3, 3), rng.dirichlet(np.ones(4), 3)
    n = 200_000
    s = rng.choice(3, n, p=weight)
    action = (rng.random(n)[:, None] > logging.cumsum(axis=1)[s]).sum(axis=1).clip(0, 3)
    reward = (rng.random(n) < q[s, action]).astype(float)
    data = ope.LoggedBanditData(np.eye(3)[s], action, reward, logging[s, action], 4)
    return data, target[s], float((weight[:, None] * target * q).sum()), q[s], rng.random((3, 4))[s]


def test_weighted_estimators_hit_the_exact_value_even_with_a_wrong_model(logged):
    data, target, value, _, wrong_model = logged
    estimates = ope.estimate_with_intervals(data, target, reward_hat=wrong_model)
    for name in ("ips", "snips", "dr"):
        error = (estimates[name]["high"] - estimates[name]["low"]) / 3.92
        assert abs(estimates[name]["value"] - value) < 4 * error
    assert abs(estimates["dm"]["value"] - value) > 0.02


def test_doubly_robust_survives_wrong_propensities_with_a_right_model(logged):
    data, target, value, true_model, _ = logged
    wrong = ope.LoggedBanditData(data.contexts, data.actions, data.rewards, np.full(len(data.actions), 0.25), 4)
    assert ope.doubly_robust(wrong, target, reward_hat=true_model) == pytest.approx(value, abs=0.01)
    assert abs(ope.ips(wrong, target) - value) > 0.02


def test_single_estimators_agree_with_the_combined_one(logged):
    data, target, _, _, model = logged
    combined = ope.estimate_with_intervals(data, target, reward_hat=model, tau=1.5)
    assert ope.direct_method(data, target, model) == pytest.approx(combined["dm"]["value"])
    assert ope.ips(data, target) == pytest.approx(combined["ips"]["value"])
    assert ope.snips(data, target) == pytest.approx(combined["snips"]["value"])
    assert ope.doubly_robust(data, target, reward_hat=model) == pytest.approx(combined["dr"]["value"])
    assert ope.switch_dr(data, target, tau=1.5, reward_hat=model) == pytest.approx(combined["switch_dr"]["value"])


def test_qini_coefficient_matches_a_plain_loop():
    rng = np.random.default_rng(3)
    score, y = rng.random(9), rng.integers(0, 2, 9).astype(float)
    t = np.array([1, 0, 1, 0, 1, 1, 0, 0, 1])
    order, gains = np.argsort(-score), []
    for k in range(1, 10):
        top = order[:k]
        treated = t[top].sum()
        control = k - treated
        gains.append(y[top][t[top] == 1].sum() - (y[top][t[top] == 0].sum() * treated / control if control else 0.0))
    share = np.arange(1, 10) / 9
    expected = (np.trapezoid(gains, share) - np.trapezoid(gains[-1] * share, share)) / 9
    assert qini_curve(score, t, y)["qini_coefficient"] == pytest.approx(expected)


def _trained_neural(name):
    pytest.importorskip("torch")
    from adaptivelab.policies.registry import make_policy

    rng = np.random.default_rng(1)
    policy = make_policy(name, 3, seed=2, context_dim=4)
    history = []
    for _ in range(40):
        x, arm = rng.normal(size=4), int(rng.integers(3))
        policy.update(arm, float(rng.random()), x)
        history.append((x, arm))
    return policy, rng.normal(size=4)


def test_neural_gradients_match_autograd():
    import torch

    policy, x = _trained_neural("neural_ucb")
    means, gradient = policy.output_and_gradient(x)
    for arm in range(3):
        policy.model.zero_grad()
        output = policy.model(torch.tensor(policy._features(x, arm), dtype=torch.float32))
        output.backward()
        expected = np.concatenate([p.grad.numpy().reshape(-1) for p in policy.model.parameters()])
        assert means[arm] == pytest.approx(output.item(), abs=1e-5)
        assert np.allclose(gradient[arm], expected, atol=1e-5)


def test_neural_ucb_and_thompson_use_the_published_width():
    """sigma^2 = lambda * sum(g^2 / U), with U = lambda + the sum of squared gradients seen."""
    from adaptivelab.policies.registry import make_policy

    policy, x = _trained_neural("neural_thompson")
    _, gradient = policy.output_and_gradient(x)
    means, width = policy.mean_and_width(x)
    assert np.allclose(width, policy.nu * np.sqrt(policy.reg * (gradient**2 / policy.U).sum(axis=1)))

    fresh = make_policy("neural_ucb", 3, seed=2, context_dim=4)
    before = fresh.U.copy()
    assert (before == fresh.reg).all()
    fresh.update(1, 1.0, x)
    assert np.allclose(fresh.U - before, fresh.output_and_gradient(x)[1][1] ** 2)
    assert fresh.mean_and_width(x)[1][1] < np.sqrt((fresh.output_and_gradient(x)[1][1] ** 2).sum()) * fresh.nu

    draws = np.random.default_rng(0).normal(means, width, size=(400_000, 3))
    expected = np.bincount(draws.argmax(axis=1), minlength=3) / len(draws)
    observed = np.mean([policy.select(x).probabilities for _ in range(100)], axis=0)
    assert np.allclose(observed, expected, atol=0.01)
