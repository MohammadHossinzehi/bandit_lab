"""Experiment runner: regret curves averaged over independent seeds."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List

import numpy as np

from .environments import AdversarialBandit


@dataclass
class RunResult:
    actions: np.ndarray
    rewards: np.ndarray
    regret: np.ndarray  # cumulative, length T

    @property
    def final_regret(self) -> float:
        return float(self.regret[-1])


def run_stochastic(env, policy, horizon: int) -> RunResult:
    """One run; regret is pseudo regret, sum of gaps of the arms played.

    Pseudo regret removes reward noise from the curve, so differences between
    algorithms show up with far fewer repetitions.
    """
    policy.reset(env.n_arms)
    gaps = env.gaps
    actions = np.empty(horizon, dtype=np.int64)
    rewards = np.empty(horizon)
    for t in range(1, horizon + 1):
        a = policy.select(t)
        r = env.pull(a)
        policy.update(a, r)
        actions[t - 1] = a
        rewards[t - 1] = r
    return RunResult(actions, rewards, np.cumsum(gaps[actions]))


def run_adversarial(env: AdversarialBandit, policy) -> RunResult:
    """Regret against the best fixed arm in hindsight, at every prefix."""
    policy.reset(env.n_arms)
    env.t = 0
    T = env.horizon
    actions = np.empty(T, dtype=np.int64)
    rewards = np.empty(T)
    for t in range(1, T + 1):
        a = policy.select(t)
        r = env.pull(a)
        policy.update(a, r)
        actions[t - 1] = a
        rewards[t - 1] = r
    best_prefix = np.cumsum(env.table, axis=0).max(axis=1)
    return RunResult(actions, rewards, best_prefix - np.cumsum(rewards))


def run_contextual(env, policy, horizon: int) -> RunResult:
    """Contextual pseudo regret: sum of (best expected - chosen expected)."""
    policy.reset(env.n_arms, env.dim)
    actions = np.empty(horizon, dtype=np.int64)
    rewards = np.empty(horizon)
    inst = np.empty(horizon)
    for t in range(horizon):
        x = env.context()
        mu = env.expected(x)
        a = policy.select(x)
        r = env.pull(x, a)
        policy.update(x, a, r)
        actions[t], rewards[t], inst[t] = a, r, mu.max() - mu[a]
    return RunResult(actions, rewards, np.cumsum(inst))


@dataclass
class Comparison:
    names: List[str]
    mean: Dict[str, np.ndarray]
    stderr: Dict[str, np.ndarray]

    def final(self) -> Dict[str, tuple]:
        return {n: (float(self.mean[n][-1]), float(self.stderr[n][-1])) for n in self.names}


def compare(env_factory: Callable[[int], object],
            policy_factories: Dict[str, Callable[[int], object]],
            horizon: int, runs: int = 10, seed: int = 0) -> Comparison:
    """Average stochastic regret curves; run i of every policy shares env seed i.

    Sharing environment seeds across policies is a common random numbers
    design: it removes environment noise from the comparison.
    """
    mean, se = {}, {}
    for name, make in policy_factories.items():
        curves = np.stack([run_stochastic(env_factory(seed + i), make(seed + 1000 + i),
                                          horizon).regret for i in range(runs)])
        mean[name] = curves.mean(axis=0)
        se[name] = curves.std(axis=0, ddof=1) / np.sqrt(runs) if runs > 1 else np.zeros(horizon)
    return Comparison(list(policy_factories), mean, se)
