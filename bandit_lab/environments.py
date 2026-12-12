"""Reward environments: stochastic, adversarial and linear contextual."""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np


class BernoulliBandit:
    """K arms, arm a pays 1 with probability means[a] and 0 otherwise."""

    def __init__(self, means: Sequence[float], seed: Optional[int] = None):
        self.means = np.asarray(means, dtype=float)
        if self.means.ndim != 1 or len(self.means) < 2:
            raise ValueError("need at least two arms")
        if np.any((self.means < 0) | (self.means > 1)):
            raise ValueError("Bernoulli means must lie in [0, 1]")
        self.rng = np.random.default_rng(seed)

    @property
    def n_arms(self) -> int:
        return len(self.means)

    @property
    def gaps(self) -> np.ndarray:
        return self.means.max() - self.means

    def pull(self, arm: int) -> float:
        return float(self.rng.random() < self.means[arm])


class GaussianBandit(BernoulliBandit):
    """K arms with Gaussian rewards N(means[a], sigma**2)."""

    def __init__(self, means: Sequence[float], sigma: float = 1.0,
                 seed: Optional[int] = None):
        self.means = np.asarray(means, dtype=float)
        if self.means.ndim != 1 or len(self.means) < 2:
            raise ValueError("need at least two arms")
        self.sigma = float(sigma)
        self.rng = np.random.default_rng(seed)

    def pull(self, arm: int) -> float:
        return float(self.means[arm] + self.sigma * self.rng.standard_normal())


class AdversarialBandit:
    """An oblivious adversary: the whole T x K reward table is fixed up front.

    Regret is measured against the best single arm in hindsight on this table,
    which is the benchmark EXP3 style guarantees are stated for.
    """

    def __init__(self, table: np.ndarray):
        self.table = np.asarray(table, dtype=float)
        if self.table.ndim != 2:
            raise ValueError("table must be T x K")
        if np.any((self.table < 0) | (self.table > 1)):
            raise ValueError("rewards must lie in [0, 1]")
        self.t = 0

    @property
    def n_arms(self) -> int:
        return self.table.shape[1]

    @property
    def horizon(self) -> int:
        return self.table.shape[0]

    def pull(self, arm: int) -> float:
        r = float(self.table[self.t, arm])
        self.t += 1
        return r

    def best_fixed_total(self, upto: Optional[int] = None) -> float:
        upto = self.horizon if upto is None else upto
        return float(self.table[:upto].sum(axis=0).max())

    @classmethod
    def switching(cls, horizon: int, n_arms: int, period: int,
                  seed: Optional[int] = None) -> "AdversarialBandit":
        """A table whose best arm rotates every ``period`` rounds.

        Greedy stochastic algorithms lock on to the first good arm and suffer
        here; one arm is slightly better on average so the hindsight benchmark
        is not trivial.
        """
        rng = np.random.default_rng(seed)
        table = rng.uniform(0.0, 0.4, size=(horizon, n_arms))
        for t in range(horizon):
            table[t, (t // period) % n_arms] = rng.uniform(0.6, 1.0)
        table[:, 0] = np.minimum(1.0, table[:, 0] + 0.05)
        return cls(table)

    @classmethod
    def trap(cls, policy, horizon: int, n_arms: int) -> "AdversarialBandit":
        """A table built to defeat one specific policy.

        The adversary simulates ``policy`` (after reset, so a seeded policy
        replays exactly) and pays 0 for whatever it is about to play and 1 for
        every other arm. Replaying the same policy on the table earns nothing,
        while the best fixed arm earns at least T (K - 1) / K. Any policy whose
        choices are predictable can be trapped this way; that is the reason
        adversarial algorithms such as EXP3 must randomise.
        """
        table = np.ones((horizon, n_arms))
        policy.reset(n_arms)
        for t in range(1, horizon + 1):
            a = policy.select(t)
            table[t - 1, a] = 0.0
            policy.update(a, 0.0)
        return cls(table)


class LinearContextualBandit:
    """Disjoint linear model: E[r | x, a] = x . theta[a], Gaussian noise.

    Contexts are drawn uniformly from the unit sphere in R^d, so every
    expected reward lies in [-|theta_a|, |theta_a|].
    """

    def __init__(self, thetas: np.ndarray, noise: float = 0.1,
                 seed: Optional[int] = None):
        self.thetas = np.asarray(thetas, dtype=float)
        if self.thetas.ndim != 2:
            raise ValueError("thetas must be K x d")
        self.noise = float(noise)
        self.rng = np.random.default_rng(seed)

    @property
    def n_arms(self) -> int:
        return self.thetas.shape[0]

    @property
    def dim(self) -> int:
        return self.thetas.shape[1]

    @classmethod
    def random(cls, n_arms: int, dim: int, noise: float = 0.1,
               seed: Optional[int] = None) -> "LinearContextualBandit":
        rng = np.random.default_rng(seed)
        thetas = rng.standard_normal((n_arms, dim))
        thetas /= np.linalg.norm(thetas, axis=1, keepdims=True)
        return cls(thetas, noise=noise, seed=None if seed is None else seed + 1)

    def context(self) -> np.ndarray:
        x = self.rng.standard_normal(self.dim)
        return x / np.linalg.norm(x)

    def expected(self, x: np.ndarray) -> np.ndarray:
        return self.thetas @ x

    def pull(self, x: np.ndarray, arm: int) -> float:
        return float(self.thetas[arm] @ x + self.noise * self.rng.standard_normal())
