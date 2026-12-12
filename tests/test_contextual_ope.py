import itertools

import numpy as np
import pytest

from bandit_lab.contextual import (GreedyLinear, LinearSoftmax, LinThompson, LinUCB,
                                   sherman_morrison)
from bandit_lab.environments import LinearContextualBandit
from bandit_lab.ope import (LoggedData, collect, direct_method, doubly_robust, dr_terms,
                            effective_sample_size, fit_ridge_reward_model, ips, ips_terms,
                            replay, snips, true_value)
from bandit_lab.simulate import run_contextual


def test_sherman_morrison_matches_inverse():
    rng = np.random.default_rng(0)
    a = np.eye(4) * 2.0
    a_inv = np.linalg.inv(a)
    for _ in range(30):
        x = rng.standard_normal(4)
        a += np.outer(x, x)
        a_inv = sherman_morrison(a_inv, x)
    assert np.allclose(a_inv, np.linalg.inv(a), atol=1e-10)


def test_linucb_theta_equals_closed_form_ridge():
    rng = np.random.default_rng(1)
    pol = LinUCB(alpha=0.5, lam=0.7)
    pol.reset(2, 3)
    xs = {0: [], 1: []}
    rs = {0: [], 1: []}
    for _ in range(40):
        x = rng.standard_normal(3)
        a = int(rng.integers(2))
        r = float(rng.standard_normal())
        pol.update(x, a, r)
        xs[a].append(x)
        rs[a].append(r)
    theta = pol.theta_hat()
    for a in (0, 1):
        X, y = np.array(xs[a]), np.array(rs[a])
        assert np.allclose(theta[a], np.linalg.solve(X.T @ X + 0.7 * np.eye(3), X.T @ y))
    probs = pol.probabilities(rng.standard_normal(3))
    assert probs.sum() == pytest.approx(1.0)


@pytest.mark.parametrize("make", [lambda: LinUCB(alpha=1.0, seed=0), lambda: LinThompson(v=0.3, seed=0)])
def test_contextual_policies_learn(make):
    env = LinearContextualBandit.random(5, 6, noise=0.1, seed=4)
    res = run_contextual(env, make(), 2000)
    # uniform play has regret ~ 0.5 per round here; learners must do far better
    uniform = []
    rng = np.random.default_rng(0)
    for _ in range(2000):
        mu = env.expected(env.context())
        uniform.append(mu.max() - mu[rng.integers(5)])
    assert res.final_regret < 0.1 * np.sum(uniform)
    late = np.diff(res.regret[-500:]).mean()
    early = res.regret[499] / 500
    assert late < 0.25 * early


# off policy evaluation

def _finite_problem():
    """3 contexts, 3 actions; expected reward table r(x, a) known exactly."""
    contexts = np.array([[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]])
    p_x = np.array([0.5, 0.3, 0.2])
    logger = LinearSoftmax(np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.5]]), beta=1.5)
    target = LinearSoftmax(np.array([[2.0, -1.0], [0.0, 2.0], [0.5, 0.5]]), beta=3.0)
    r = np.array([[0.9, 0.1, 0.4], [0.2, 0.7, 0.3], [0.5, 0.5, 0.8]])
    return contexts, p_x, logger, target, r


def _exact_expectation(term_fn, q_hat=None):
    """E[term] under x ~ p_x, a ~ mu(.|x), with reward = r(x, a).

    Because the estimators are linear in the reward, plugging in the expected
    reward gives the exact expectation; no sampling.
    """
    contexts, p_x, logger, target, r = _finite_problem()
    total, truth = 0.0, 0.0
    for i, x in enumerate(contexts):
        mu = logger.probabilities(x)
        pi = target.probabilities(x)
        truth += p_x[i] * (pi @ r[i])
        for a in range(3):
            data = LoggedData(x[None], np.array([a]), np.array([r[i, a]]), np.array([mu[a]]))
            args = (data, pi[None]) if q_hat is None else (data, pi[None], q_hat[i][None])
            total += p_x[i] * mu[a] * term_fn(*args)[0]
    return total, truth


def test_ips_is_exactly_unbiased():
    est, truth = _exact_expectation(ips_terms)
    assert est == pytest.approx(truth, abs=1e-12)


@pytest.mark.parametrize("q_hat", [np.zeros((3, 3)), np.full((3, 3), 5.0),
                                   np.array([[0.8, 0.2, 0.4], [0.1, 0.9, 0.3], [0.5, 0.4, 0.6]])])
def test_dr_is_exactly_unbiased_for_any_reward_model(q_hat):
    est, truth = _exact_expectation(dr_terms, q_hat)
    assert est == pytest.approx(truth, abs=1e-12)


def _ope_setup(n=6000, seed=0):
    env = LinearContextualBandit.random(4, 5, noise=0.1, seed=seed)
    rng = np.random.default_rng(seed + 7)
    logger = LinearSoftmax(rng.standard_normal((4, 5)), beta=1.0, seed=seed)
    target = GreedyLinear(env.thetas + 0.3 * rng.standard_normal(env.thetas.shape))
    data = collect(env, logger, n)
    return env, logger, target, data


def test_estimators_recover_true_value():
    env, logger, target, data = _ope_setup()
    truth = true_value(env, target, n=30000, seed=1)
    q = fit_ridge_reward_model(data, 4)
    ests = [ips(data, target), snips(data, target), direct_method(data, target, q),
            doubly_robust(data, target, q)]
    for e in ests:
        assert abs(e.value - truth) < 4 * e.stderr + 0.01, e
    # DR should be far more precise than plain IPS with a good reward model
    assert ests[3].stderr < 0.5 * ests[0].stderr
    ess = effective_sample_size(data, target)
    assert 0 < ess < len(data)


def test_snips_invariant_to_reward_shift_ips_is_not():
    _, _, target, data = _ope_setup(n=2000)
    shifted = LoggedData(data.contexts, data.actions, data.rewards + 10.0, data.propensities)
    assert snips(shifted, target).value == pytest.approx(snips(data, target).value + 10.0)
    assert ips(shifted, target).value != pytest.approx(ips(data, target).value + 10.0, abs=0.05)


def test_replay_on_uniform_log():
    env = LinearContextualBandit.random(3, 4, noise=0.1, seed=2)
    uniform = LinearSoftmax(np.zeros((3, 4)), seed=0)
    data = collect(env, uniform, 30000)
    fixed = GreedyLinear(env.thetas)
    est = replay(data, fixed, learn=False)
    truth = true_value(env, fixed, n=30000, seed=3)
    assert abs(est.value - truth) < 4 * est.stderr + 0.01
    # a learning LinUCB evaluated by replay should approach the optimal value
    pol = LinUCB(alpha=0.5, seed=0)
    pol.reset(3, 4)
    learned = replay(data, pol, learn=True)
    assert learned.value > 0.8 * truth
    with pytest.raises(ValueError):
        replay(_ope_setup(n=50)[3], fixed)


def test_logged_data_validation():
    with pytest.raises(ValueError):
        LoggedData(np.zeros((2, 1)), np.array([0, 1]), np.array([1.0]), np.array([0.5, 0.5]))
    with pytest.raises(ValueError):
        LoggedData(np.zeros((1, 1)), np.array([0]), np.array([1.0]), np.array([0.0]))
