"""Information theoretic quantities for stochastic bandits.

Everything here is a pure function of numbers, so it is easy to test against
brute force: Bernoulli KL divergence, the KL UCB index (found by bisection),
the Lai and Robbins asymptotic regret constant and the finite time UCB1 bound
from Auer, Cesa Bianchi and Fischer (2002).
"""
from __future__ import annotations

import math
from typing import Sequence

_EPS = 1e-15


def kl_bernoulli(p: float, q: float) -> float:
    """KL(Ber(p) || Ber(q)), with both arguments clipped into (0, 1)."""
    p = min(max(p, _EPS), 1.0 - _EPS)
    q = min(max(q, _EPS), 1.0 - _EPS)
    return p * math.log(p / q) + (1.0 - p) * math.log((1.0 - p) / (1.0 - q))


def kl_gaussian(p: float, q: float, sigma: float = 1.0) -> float:
    """KL between two Gaussians with equal variance sigma**2."""
    return (p - q) ** 2 / (2.0 * sigma * sigma)


def kl_ucb_index(mean: float, pulls: int, t: int, c: float = 0.0,
                 tol: float = 1e-9) -> float:
    """Largest q in [mean, 1] with pulls * kl(mean, q) <= log t + c log log t.

    The left hand side is increasing in q on [mean, 1], so bisection finds the
    boundary to within ``tol``. This is the index of Garivier and Cappe (2011).
    """
    if pulls <= 0:
        return 1.0
    budget = math.log(max(t, 1))
    if c > 0 and t > math.e:
        budget += c * math.log(math.log(t))
    budget /= pulls
    lo, hi = mean, 1.0
    if kl_bernoulli(mean, hi) <= budget:
        return 1.0
    while hi - lo > tol:
        mid = 0.5 * (lo + hi)
        if kl_bernoulli(mean, mid) <= budget:
            lo = mid
        else:
            hi = mid
    return lo


def lai_robbins_constant(means: Sequence[float]) -> float:
    """C such that any uniformly good policy has regret >= (C - o(1)) log T.

    For Bernoulli arms C = sum over suboptimal a of gap_a / kl(mu_a, mu_star).
    """
    best = max(means)
    total = 0.0
    for mu in means:
        if mu < best:
            total += (best - mu) / kl_bernoulli(mu, best)
    return total


def ucb1_regret_bound(means: Sequence[float], horizon: int) -> float:
    """Theorem 1 of Auer et al. (2002): an upper bound on UCB1 expected regret."""
    best = max(means)
    total = 0.0
    for mu in means:
        gap = best - mu
        if gap > 0:
            total += 8.0 * math.log(horizon) / gap + (1.0 + math.pi ** 2 / 3.0) * gap
    return total


def exp3_regret_bound(n_arms: int, horizon: int) -> float:
    """Corollary 3.2 of Auer et al. (2002b) for EXP3 with the tuned gamma."""
    return 2.0 * math.sqrt(math.e - 1.0) * math.sqrt(horizon * n_arms * math.log(n_arms))


def exp3_tuned_gamma(n_arms: int, horizon: int) -> float:
    """The exploration rate that minimises the EXP3 bound for gains <= horizon."""
    return min(1.0, math.sqrt(n_arms * math.log(n_arms) / ((math.e - 1.0) * horizon)))
