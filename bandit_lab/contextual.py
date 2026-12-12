"""Linear contextual bandits: LinUCB and linear Thompson sampling.

Both keep one ridge regression per arm (the "disjoint" model of Li et al.
2010). Instead of inverting A_a = lambda I + sum x x^T each round we maintain
A_a^{-1} directly with the Sherman Morrison rank one update, which makes a
round O(K d^2) instead of O(K d^3).

Protocol:

    policy.reset(n_arms, dim)
    arm = policy.select(x)
    policy.update(x, arm, reward)

``probabilities(x)`` returns the action distribution the policy would use for
context x. Deterministic policies return a one hot vector, which is what
off policy estimators need.
"""
from __future__ import annotations

from typing import Optional

import numpy as np


def sherman_morrison(a_inv: np.ndarray, x: np.ndarray) -> np.ndarray:
    """(A + x x^T)^{-1} given A^{-1}, for symmetric A."""
    ax = a_inv @ x
    return a_inv - np.outer(ax, ax) / (1.0 + x @ ax)


class _RidgeArms:
    def __init__(self, lam: float = 1.0, seed: Optional[int] = None):
        self.lam = lam
        self.seed = seed
        self.rng = np.random.default_rng(seed)

    def reset(self, n_arms: int, dim: int) -> None:
        self.rng = np.random.default_rng(self.seed)
        self.a_inv = np.stack([np.eye(dim) / self.lam for _ in range(n_arms)])
        self.b = np.zeros((n_arms, dim))
        self.counts = np.zeros(n_arms, dtype=np.int64)

    @property
    def n_arms(self) -> int:
        return self.b.shape[0]

    def theta_hat(self) -> np.ndarray:
        return np.einsum("kij,kj->ki", self.a_inv, self.b)

    def update(self, x: np.ndarray, arm: int, reward: float) -> None:
        self.a_inv[arm] = sherman_morrison(self.a_inv[arm], x)
        self.b[arm] += reward * x
        self.counts[arm] += 1

    def _pick(self, scores: np.ndarray) -> int:
        best = np.flatnonzero(scores == scores.max())
        return int(best[0] if len(best) == 1 else self.rng.choice(best))


class LinUCB(_RidgeArms):
    """score_a = x . theta_a + alpha * sqrt(x^T A_a^{-1} x)."""

    name = "LinUCB"

    def __init__(self, alpha: float = 1.0, lam: float = 1.0,
                 seed: Optional[int] = None):
        super().__init__(lam, seed)
        self.alpha = alpha

    def scores(self, x: np.ndarray) -> np.ndarray:
        mean = self.theta_hat() @ x
        width = np.sqrt(np.einsum("i,kij,j->k", x, self.a_inv, x))
        return mean + self.alpha * width

    def select(self, x: np.ndarray) -> int:
        return self._pick(self.scores(x))

    def probabilities(self, x: np.ndarray) -> np.ndarray:
        s = self.scores(x)
        best = s == s.max()
        return best / best.sum()


class LinThompson(_RidgeArms):
    """Sample theta_a ~ N(theta_hat_a, v^2 A_a^{-1}) and play the best sample."""

    name = "LinTS"

    def __init__(self, v: float = 0.5, lam: float = 1.0,
                 seed: Optional[int] = None):
        super().__init__(lam, seed)
        self.v = v

    def select(self, x: np.ndarray) -> int:
        theta = self.theta_hat()
        # Only the scalar x . theta_a matters, and it is Gaussian with mean
        # x . theta_hat and variance v^2 x^T A^{-1} x, so sample that directly.
        mean = theta @ x
        sd = self.v * np.sqrt(np.einsum("i,kij,j->k", x, self.a_inv, x))
        return self._pick(mean + sd * self.rng.standard_normal(self.n_arms))


class LinearSoftmax:
    """A fixed stochastic policy pi(a | x) proportional to exp(beta x . w_a).

    Used as the logging policy for off policy evaluation, because every
    action has positive probability and the propensities are known exactly.
    """

    def __init__(self, weights: np.ndarray, beta: float = 1.0,
                 seed: Optional[int] = None):
        self.weights = np.asarray(weights, dtype=float)
        self.beta = beta
        self.rng = np.random.default_rng(seed)

    @property
    def n_arms(self) -> int:
        return self.weights.shape[0]

    def probabilities(self, x: np.ndarray) -> np.ndarray:
        z = self.beta * (self.weights @ x)
        z -= z.max()
        p = np.exp(z)
        return p / p.sum()

    def select(self, x: np.ndarray) -> int:
        return int(self.rng.choice(self.n_arms, p=self.probabilities(x)))


class GreedyLinear:
    """Deterministic target policy: argmax_a x . w_a (ties to lowest index)."""

    def __init__(self, weights: np.ndarray):
        self.weights = np.asarray(weights, dtype=float)

    @property
    def n_arms(self) -> int:
        return self.weights.shape[0]

    def select(self, x: np.ndarray) -> int:
        return int(np.argmax(self.weights @ x))

    def probabilities(self, x: np.ndarray) -> np.ndarray:
        p = np.zeros(self.n_arms)
        p[self.select(x)] = 1.0
        return p
