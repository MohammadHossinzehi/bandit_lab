"""Multi armed bandit policies.

Every policy follows the same three call protocol so the simulator and the
tests can treat them uniformly:

    policy.reset(n_arms)
    arm = policy.select(t)        # t counts rounds from 1
    policy.update(arm, reward)

Ties in an argmax are broken uniformly at random using the policy's own
generator, which keeps runs reproducible from a seed and avoids the subtle
bias toward low arm indices that ``np.argmax`` introduces.
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np

from .bounds import kl_ucb_index


def _argmax_random(values: np.ndarray, rng: np.random.Generator) -> int:
    best = np.flatnonzero(values == values.max())
    return int(best[0] if len(best) == 1 else rng.choice(best))


class Policy:
    name = "policy"

    def __init__(self, seed: Optional[int] = None):
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.counts = np.zeros(0, dtype=np.int64)
        self.sums = np.zeros(0)

    def reset(self, n_arms: int) -> None:
        self.rng = np.random.default_rng(self.seed)
        self.counts = np.zeros(n_arms, dtype=np.int64)
        self.sums = np.zeros(n_arms)

    @property
    def n_arms(self) -> int:
        return len(self.counts)

    @property
    def means(self) -> np.ndarray:
        return np.divide(self.sums, self.counts, out=np.zeros_like(self.sums),
                         where=self.counts > 0)

    def _unplayed(self) -> Optional[int]:
        idx = np.flatnonzero(self.counts == 0)
        return int(idx[0]) if len(idx) else None

    def select(self, t: int) -> int:  # pragma: no cover (interface)
        raise NotImplementedError

    def update(self, arm: int, reward: float) -> None:
        self.counts[arm] += 1
        self.sums[arm] += reward

    def __repr__(self) -> str:
        return self.name


class UniformRandom(Policy):
    name = "uniform"

    def select(self, t: int) -> int:
        return int(self.rng.integers(self.n_arms))


class EpsilonGreedy(Policy):
    """Explore with probability eps_t, else exploit the best empirical mean.

    With ``decay`` set, eps_t = min(1, decay * K / t), the schedule from Auer
    et al. (2002) that gives logarithmic regret when decay is tuned to the gap.
    """

    def __init__(self, epsilon: float = 0.1, decay: Optional[float] = None,
                 seed: Optional[int] = None):
        super().__init__(seed)
        self.epsilon = epsilon
        self.decay = decay
        self.name = f"eps greedy({'decay=' + str(decay) if decay else epsilon})"

    def select(self, t: int) -> int:
        arm = self._unplayed()
        if arm is not None:
            return arm
        eps = min(1.0, self.decay * self.n_arms / t) if self.decay else self.epsilon
        if self.rng.random() < eps:
            return int(self.rng.integers(self.n_arms))
        return _argmax_random(self.means, self.rng)


class UCB1(Policy):
    """mean + sqrt(2 log t / n). Requires rewards in [0, 1]."""

    name = "UCB1"

    def __init__(self, c: float = 2.0, seed: Optional[int] = None):
        super().__init__(seed)
        self.c = c

    def indices(self, t: int) -> np.ndarray:
        return self.means + np.sqrt(self.c * math.log(t) / self.counts)

    def select(self, t: int) -> int:
        arm = self._unplayed()
        if arm is not None:
            return arm
        return _argmax_random(self.indices(t), self.rng)


class MOSS(Policy):
    """Minimax optimal strategy in the stochastic case (Audibert and Bubeck).

    Needs the horizon: index = mean + sqrt(max(log(T / (K n)), 0) / n).
    Its worst case regret is O(sqrt(KT)) with no log factor.
    """

    name = "MOSS"

    def __init__(self, horizon: int, seed: Optional[int] = None):
        super().__init__(seed)
        self.horizon = horizon

    def select(self, t: int) -> int:
        arm = self._unplayed()
        if arm is not None:
            return arm
        k = self.n_arms
        bonus = np.sqrt(np.maximum(np.log(self.horizon / (k * self.counts)), 0.0) / self.counts)
        return _argmax_random(self.means + bonus, self.rng)


class KLUCB(Policy):
    """KL UCB for Bernoulli rewards; asymptotically matches Lai and Robbins."""

    name = "KL UCB"

    def __init__(self, c: float = 0.0, seed: Optional[int] = None):
        super().__init__(seed)
        self.c = c

    def indices(self, t: int) -> np.ndarray:
        m = self.means
        return np.array([kl_ucb_index(m[a], int(self.counts[a]), t, self.c)
                         for a in range(self.n_arms)])

    def select(self, t: int) -> int:
        arm = self._unplayed()
        if arm is not None:
            return arm
        return _argmax_random(self.indices(t), self.rng)


class ThompsonBernoulli(Policy):
    """Beta(1, 1) prior, sample each posterior, play the largest sample.

    Rewards in [0, 1] that are not binary are handled with the Agrawal and
    Goyal trick: replace r by a Bernoulli(r) draw before updating.
    """

    name = "Thompson Beta"

    def reset(self, n_arms: int) -> None:
        super().reset(n_arms)
        self.alpha = np.ones(n_arms)
        self.beta = np.ones(n_arms)

    def select(self, t: int) -> int:
        return _argmax_random(self.rng.beta(self.alpha, self.beta), self.rng)

    def update(self, arm: int, reward: float) -> None:
        super().update(arm, reward)
        if reward not in (0.0, 1.0):
            reward = float(self.rng.random() < reward)
        self.alpha[arm] += reward
        self.beta[arm] += 1.0 - reward


class ThompsonGaussian(Policy):
    """Gaussian Thompson sampling with known noise sigma and a flat prior."""

    name = "Thompson Gauss"

    def __init__(self, sigma: float = 1.0, seed: Optional[int] = None):
        super().__init__(seed)
        self.sigma = sigma

    def select(self, t: int) -> int:
        arm = self._unplayed()
        if arm is not None:
            return arm
        draws = self.means + self.sigma / np.sqrt(self.counts) * self.rng.standard_normal(self.n_arms)
        return _argmax_random(draws, self.rng)


class EXP3(Policy):
    """Exponential weights for exploration and exploitation (Auer et al. 2002b).

    Works against an adversary. Rewards must lie in [0, 1]. Weights are kept
    in log space so long runs never overflow.
    """

    name = "EXP3"

    def __init__(self, gamma: float = 0.1, seed: Optional[int] = None):
        super().__init__(seed)
        if not 0 < gamma <= 1:
            raise ValueError("gamma must be in (0, 1]")
        self.gamma = gamma

    def reset(self, n_arms: int) -> None:
        super().reset(n_arms)
        self.log_w = np.zeros(n_arms)
        self._p = np.full(n_arms, 1.0 / n_arms)

    def probabilities(self) -> np.ndarray:
        w = np.exp(self.log_w - self.log_w.max())
        return (1.0 - self.gamma) * w / w.sum() + self.gamma / self.n_arms

    def select(self, t: int) -> int:
        self._p = self.probabilities()
        return int(self.rng.choice(self.n_arms, p=self._p))

    def update(self, arm: int, reward: float) -> None:
        super().update(arm, reward)
        xhat = reward / self._p[arm]
        self.log_w[arm] += self.gamma * xhat / self.n_arms


class EXP3IX(Policy):
    """EXP3 with implicit exploration (Neu 2015).

    Works on losses l = 1 - r, with estimator l / (p + gamma). The bias toward
    optimism removes the need for explicit uniform mixing and gives high
    probability regret bounds, not only bounds in expectation.
    """

    name = "EXP3 IX"

    def __init__(self, eta: float = 0.05, gamma: Optional[float] = None,
                 seed: Optional[int] = None):
        super().__init__(seed)
        self.eta = eta
        self.gamma = eta / 2.0 if gamma is None else gamma

    def reset(self, n_arms: int) -> None:
        super().reset(n_arms)
        self.log_w = np.zeros(n_arms)
        self._p = np.full(n_arms, 1.0 / n_arms)

    def probabilities(self) -> np.ndarray:
        w = np.exp(self.log_w - self.log_w.max())
        return w / w.sum()

    def select(self, t: int) -> int:
        self._p = self.probabilities()
        return int(self.rng.choice(self.n_arms, p=self._p))

    def update(self, arm: int, reward: float) -> None:
        super().update(arm, reward)
        loss_hat = (1.0 - reward) / (self._p[arm] + self.gamma)
        self.log_w[arm] -= self.eta * loss_hat

    @staticmethod
    def tuned_eta(n_arms: int, horizon: int) -> float:
        return math.sqrt(2.0 * math.log(n_arms) / (n_arms * horizon))
