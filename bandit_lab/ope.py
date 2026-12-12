"""Off policy evaluation: estimate how a new policy would have done using
only data logged by an old one.

Logged data is a set of tuples (x_i, a_i, r_i, mu_i) where mu_i is the
probability the logging policy gave to a_i. The target policy is anything
with ``probabilities(x) -> np.ndarray``.

Estimators are written as per sample "terms" whose mean is the estimate.
That makes standard errors trivial (std / sqrt(n)) and, more importantly,
makes unbiasedness testable exactly: on a finite context space the true
expectation of a term is a weighted sum we can enumerate, no sampling needed.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np


@dataclass
class LoggedData:
    contexts: np.ndarray      # n x d
    actions: np.ndarray       # n, ints
    rewards: np.ndarray       # n
    propensities: np.ndarray  # n, mu(a_i | x_i)

    def __len__(self) -> int:
        return len(self.actions)

    def __post_init__(self) -> None:
        n = len(self.actions)
        if not (len(self.contexts) == len(self.rewards) == len(self.propensities) == n):
            raise ValueError("all logged arrays must have the same length")
        if np.any(self.propensities <= 0):
            raise ValueError("propensities must be strictly positive")


@dataclass
class Estimate:
    value: float
    stderr: float
    name: str

    def interval(self, z: float = 1.96) -> tuple:
        return (self.value - z * self.stderr, self.value + z * self.stderr)


def collect(env, logger, n: int) -> LoggedData:
    """Run a stochastic logging policy in a contextual environment."""
    xs, acts, rs, ps = [], [], [], []
    for _ in range(n):
        x = env.context()
        p = logger.probabilities(x)
        a = int(logger.rng.choice(len(p), p=p))
        xs.append(x)
        acts.append(a)
        rs.append(env.pull(x, a))
        ps.append(p[a])
    return LoggedData(np.array(xs), np.array(acts), np.array(rs), np.array(ps))


def target_matrix(policy, contexts: np.ndarray) -> np.ndarray:
    """n x K matrix of pi(a | x_i)."""
    return np.array([policy.probabilities(x) for x in contexts])


def importance_weights(data: LoggedData, pi: np.ndarray) -> np.ndarray:
    return pi[np.arange(len(data)), data.actions] / data.propensities


def _summarise(terms: np.ndarray, name: str) -> Estimate:
    n = len(terms)
    se = float(terms.std(ddof=1) / np.sqrt(n)) if n > 1 else float("inf")
    return Estimate(float(terms.mean()), se, name)


# per sample terms

def ips_terms(data: LoggedData, pi: np.ndarray) -> np.ndarray:
    return importance_weights(data, pi) * data.rewards


def dm_terms(data: LoggedData, pi: np.ndarray, q_hat: np.ndarray) -> np.ndarray:
    """q_hat is n x K: the reward model's prediction for every action."""
    return (pi * q_hat).sum(axis=1)


def dr_terms(data: LoggedData, pi: np.ndarray, q_hat: np.ndarray) -> np.ndarray:
    idx = np.arange(len(data))
    w = importance_weights(data, pi)
    return dm_terms(data, pi, q_hat) + w * (data.rewards - q_hat[idx, data.actions])


# estimators

def ips(data: LoggedData, policy) -> Estimate:
    """Inverse propensity scoring. Unbiased, high variance."""
    return _summarise(ips_terms(data, target_matrix(policy, data.contexts)), "IPS")


def snips(data: LoggedData, policy) -> Estimate:
    """Self normalised IPS: sum(w r) / sum(w).

    Biased but consistent, invariant to adding a constant to rewards, and
    much lower variance when weights are heavy tailed. The standard error is
    the delta method approximation.
    """
    pi = target_matrix(policy, data.contexts)
    w = importance_weights(data, pi)
    value = float((w * data.rewards).sum() / w.sum())
    resid = w * (data.rewards - value) / w.mean()
    n = len(data)
    return Estimate(value, float(resid.std(ddof=1) / np.sqrt(n)), "SNIPS")


def direct_method(data: LoggedData, policy, q_model: Callable) -> Estimate:
    pi = target_matrix(policy, data.contexts)
    return _summarise(dm_terms(data, pi, q_model(data.contexts)), "DM")


def doubly_robust(data: LoggedData, policy, q_model: Callable) -> Estimate:
    """DM plus an importance weighted correction of the model's residual.

    Unbiased whenever the propensities are right, whatever the reward model,
    and lower variance than IPS when the model is decent.
    """
    pi = target_matrix(policy, data.contexts)
    return _summarise(dr_terms(data, pi, q_model(data.contexts)), "DR")


def effective_sample_size(data: LoggedData, policy) -> float:
    """Kish ESS of the importance weights: (sum w)^2 / sum w^2."""
    w = importance_weights(data, target_matrix(policy, data.contexts))
    return float(w.sum() ** 2 / (w ** 2).sum()) if w.any() else 0.0


def fit_ridge_reward_model(data: LoggedData, n_arms: int,
                           lam: float = 1.0) -> Callable[[np.ndarray], np.ndarray]:
    """One ridge regression per arm on the logged data, as a q_hat function."""
    d = data.contexts.shape[1]
    thetas = np.zeros((n_arms, d))
    for a in range(n_arms):
        m = data.actions == a
        x, r = data.contexts[m], data.rewards[m]
        thetas[a] = np.linalg.solve(x.T @ x + lam * np.eye(d), x.T @ r)
    return lambda contexts: np.asarray(contexts) @ thetas.T


def replay(data: LoggedData, policy, learn: bool = True,
           uniform_check: bool = True) -> Estimate:
    """The replay method of Li, Chu, Langford and Wang (2011).

    Walk the log in order; whenever the evaluated policy picks the logged
    action, count the reward (and, if ``learn``, let the policy update). For
    a log collected uniformly at random this is an unbiased evaluation of a
    *learning* policy, which IPS style estimators cannot do directly.
    """
    if uniform_check:
        k = policy.n_arms
        if not np.allclose(data.propensities, 1.0 / k):
            raise ValueError("replay requires a uniformly random logging policy")
    rewards = []
    for x, a, r in zip(data.contexts, data.actions, data.rewards):
        if policy.select(x) == a:
            rewards.append(r)
            if learn:
                policy.update(x, a, r)
    if not rewards:
        return Estimate(float("nan"), float("inf"), "replay")
    return _summarise(np.array(rewards), "replay")


def true_value(env, policy, n: int = 20000, seed: Optional[int] = None) -> float:
    """Monte Carlo ground truth for a fixed policy using expected rewards."""
    rng = np.random.default_rng(seed)
    total = 0.0
    for _ in range(n):
        x = rng.standard_normal(env.dim)
        x /= np.linalg.norm(x)
        total += float(policy.probabilities(x) @ env.expected(x))
    return total / n
