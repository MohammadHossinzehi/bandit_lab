import math

import numpy as np
import pytest

from bandit_lab.bounds import (exp3_tuned_gamma, kl_bernoulli, kl_gaussian,
                               kl_ucb_index, lai_robbins_constant, ucb1_regret_bound)


def test_kl_basic_properties():
    assert kl_bernoulli(0.3, 0.3) == pytest.approx(0.0, abs=1e-12)
    assert kl_bernoulli(0.3, 0.6) > 0
    # closed form check at a point
    p, q = 0.2, 0.7
    expected = p * math.log(p / q) + (1 - p) * math.log((1 - p) / (1 - q))
    assert kl_bernoulli(p, q) == pytest.approx(expected)
    # Pinsker: kl >= 2 (p - q)^2
    for p in np.linspace(0.01, 0.99, 15):
        for q in np.linspace(0.01, 0.99, 15):
            assert kl_bernoulli(p, q) >= 2 * (p - q) ** 2 - 1e-12
    assert kl_gaussian(1.0, 3.0, sigma=2.0) == pytest.approx(0.5)


def test_kl_handles_endpoints():
    assert math.isfinite(kl_bernoulli(0.0, 0.5))
    assert math.isfinite(kl_bernoulli(1.0, 0.5))
    assert kl_bernoulli(0.0, 0.5) == pytest.approx(math.log(2), rel=1e-9)


@pytest.mark.parametrize("mean,n,t", [(0.1, 5, 100), (0.5, 50, 1000), (0.9, 3, 10), (0.0, 10, 50)])
def test_kl_ucb_matches_grid_search(mean, n, t):
    idx = kl_ucb_index(mean, n, t)
    budget = math.log(t) / n
    grid = np.linspace(mean, 1.0, 200001)
    feasible = grid[[kl_bernoulli(mean, q) <= budget for q in grid]]
    assert idx == pytest.approx(feasible.max(), abs=1e-5)
    assert n * kl_bernoulli(mean, idx) <= math.log(t) + 1e-6


def test_kl_ucb_monotone_and_tighter_than_hoeffding():
    t = 1000
    prev = 1.0
    for n in [1, 2, 5, 10, 50, 200, 1000]:
        idx = kl_ucb_index(0.2, n, t)
        assert idx <= prev + 1e-12
        prev = idx
        # Pinsker implies the KL index never exceeds the Hoeffding (UCB) index
        assert idx <= 0.2 + math.sqrt(math.log(t) / (2 * n)) + 1e-9
    assert kl_ucb_index(0.3, 0, 10) == 1.0


def test_lai_robbins_constant():
    means = [0.5, 0.4]
    assert lai_robbins_constant(means) == pytest.approx(0.1 / kl_bernoulli(0.4, 0.5))
    assert lai_robbins_constant([0.5, 0.5]) == 0.0
    # closer gaps are harder
    assert lai_robbins_constant([0.5, 0.49]) > lai_robbins_constant([0.5, 0.4])


def test_ucb1_bound_and_gamma():
    assert ucb1_regret_bound([0.5, 0.5], 1000) == 0.0
    assert ucb1_regret_bound([0.6, 0.5], 1000) == pytest.approx(
        8 * math.log(1000) / 0.1 + (1 + math.pi ** 2 / 3) * 0.1)
    assert 0 < exp3_tuned_gamma(5, 10000) < 1
    assert exp3_tuned_gamma(5, 1) == 1.0
