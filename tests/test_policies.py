import math

import numpy as np
import pytest

from bandit_lab import bounds
from bandit_lab.environments import AdversarialBandit, BernoulliBandit, GaussianBandit
from bandit_lab.policies import (EXP3, EXP3IX, KLUCB, MOSS, UCB1, EpsilonGreedy,
                                 ThompsonBernoulli, ThompsonGaussian, UniformRandom)
from bandit_lab.simulate import compare, run_adversarial, run_stochastic

MEANS = [0.7, 0.5, 0.4, 0.2]
T = 3000


def all_policies(seed=0):
    return [UniformRandom(seed), EpsilonGreedy(0.1, seed=seed), EpsilonGreedy(decay=5, seed=seed),
            UCB1(seed=seed), MOSS(T, seed=seed), KLUCB(seed=seed), ThompsonBernoulli(seed),
            ThompsonGaussian(0.5, seed=seed), EXP3(0.1, seed=seed), EXP3IX(0.05, seed=seed)]


@pytest.mark.parametrize("policy", all_policies(), ids=repr)
def test_protocol_and_bookkeeping(policy):
    env = BernoulliBandit(MEANS, seed=1)
    res = run_stochastic(env, policy, 500)
    assert policy.counts.sum() == 500
    assert np.all(np.bincount(res.actions, minlength=4) == policy.counts)
    for a in range(4):
        assert policy.sums[a] == pytest.approx(res.rewards[res.actions == a].sum())
    assert np.all(np.diff(res.regret) >= -1e-12)


@pytest.mark.parametrize("cls", [UCB1, KLUCB, MOSS, EpsilonGreedy, ThompsonGaussian])
def test_index_policies_try_every_arm_first(cls):
    pol = cls(T, seed=0) if cls is MOSS else cls(seed=0)
    res = run_stochastic(BernoulliBandit(MEANS, seed=0), pol, 4)
    assert sorted(res.actions.tolist()) == [0, 1, 2, 3]


def test_runs_are_reproducible_from_seed():
    a = run_stochastic(BernoulliBandit(MEANS, seed=3), ThompsonBernoulli(seed=9), 400)
    b = run_stochastic(BernoulliBandit(MEANS, seed=3), ThompsonBernoulli(seed=9), 400)
    assert np.array_equal(a.actions, b.actions)


def test_ucb1_index_formula():
    p = UCB1(seed=0)
    p.reset(2)
    p.update(0, 1.0); p.update(0, 0.0); p.update(1, 1.0)
    idx = p.indices(10)
    assert idx[0] == pytest.approx(0.5 + math.sqrt(2 * math.log(10) / 2))
    assert idx[1] == pytest.approx(1.0 + math.sqrt(2 * math.log(10) / 1))


def test_thompson_posterior_counts():
    p = ThompsonBernoulli(seed=0)
    p.reset(3)
    for a, r in [(0, 1), (0, 1), (0, 0), (2, 0)]:
        p.update(a, float(r))
    assert p.alpha.tolist() == [3, 1, 1]
    assert p.beta.tolist() == [2, 1, 2]


def test_learning_policies_beat_uniform_and_respect_ucb1_bound():
    comp = compare(lambda s: BernoulliBandit(MEANS, seed=s), {
        "uniform": lambda s: UniformRandom(s),
        "UCB1": lambda s: UCB1(seed=s),
        "KL UCB": lambda s: KLUCB(seed=s),
        "TS": lambda s: ThompsonBernoulli(s),
        "MOSS": lambda s: MOSS(T, seed=s),
    }, T, runs=8, seed=0)
    final = {k: v[0] for k, v in comp.final().items()}
    uniform_expected = T * np.mean(np.max(MEANS) - np.array(MEANS))
    assert final["uniform"] == pytest.approx(uniform_expected, rel=0.05)
    for name in ("UCB1", "KL UCB", "TS", "MOSS"):
        assert final[name] < 0.15 * final["uniform"], name
    assert final["UCB1"] < bounds.ucb1_regret_bound(MEANS, T)
    # KL UCB and Thompson are asymptotically optimal; UCB1 is not
    assert final["KL UCB"] < final["UCB1"]
    assert final["TS"] < final["UCB1"]


def test_regret_grows_logarithmically_for_thompson():
    """Regret over [T, 4T] should grow by about C log 4, not by a factor of 4."""
    curves = np.stack([run_stochastic(BernoulliBandit(MEANS, seed=s), ThompsonBernoulli(100 + s),
                                      8000).regret for s in range(6)]).mean(axis=0)
    assert curves[7999] < 2.0 * curves[1999]


def test_gaussian_thompson_on_gaussian_arms():
    env_means = [1.0, 0.0, -0.5]
    res = np.mean([run_stochastic(GaussianBandit(env_means, 1.0, seed=s),
                                  ThompsonGaussian(1.0, seed=s), 2000).final_regret for s in range(5)])
    assert res < 0.05 * 2000


def test_exp3_probabilities_valid():
    p = EXP3(gamma=0.2, seed=0)
    p.reset(4)
    for t in range(1, 200):
        a = p.select(t)
        probs = p.probabilities()
        assert probs.sum() == pytest.approx(1.0)
        assert np.all(probs >= 0.2 / 4 - 1e-12)
        p.update(a, 1.0 if a == 2 else 0.0)
    assert np.argmax(p.probabilities()) == 2


def test_exp3_log_weights_never_overflow():
    p = EXP3(gamma=1.0, seed=0)
    p.reset(2)
    for t in range(1, 20000):
        a = p.select(t)
        p.update(a, 1.0 if a == 0 else 0.0)
    assert np.all(np.isfinite(p.probabilities()))


def test_exp3_within_regret_bound_on_switching_adversary():
    K, H = 5, 4000
    gamma = bounds.exp3_tuned_gamma(K, H)
    regs = [run_adversarial(AdversarialBandit.switching(H, K, 400, seed=s), EXP3(gamma, seed=s)).final_regret
            for s in range(5)]
    assert np.mean(regs) < bounds.exp3_regret_bound(K, H)


def test_trap_defeats_deterministic_index_policy_but_not_exp3():
    K, H = 4, 3000
    trap = AdversarialBandit.trap(UCB1(seed=5), H, K)
    assert trap.best_fixed_total() >= H * (K - 1) / K
    ucb = run_adversarial(trap, UCB1(seed=5))
    assert ucb.rewards.sum() == 0.0
    assert ucb.final_regret == trap.best_fixed_total()
    for pol in (EXP3(bounds.exp3_tuned_gamma(K, H), seed=1), EXP3IX(EXP3IX.tuned_eta(K, H), seed=1)):
        assert run_adversarial(trap, pol).final_regret < bounds.exp3_regret_bound(K, H)


def test_environment_validation():
    with pytest.raises(ValueError):
        BernoulliBandit([0.5])
    with pytest.raises(ValueError):
        BernoulliBandit([0.5, 1.5])
    with pytest.raises(ValueError):
        AdversarialBandit(np.array([[2.0, 0.0]]))
    with pytest.raises(ValueError):
        EXP3(gamma=0)
