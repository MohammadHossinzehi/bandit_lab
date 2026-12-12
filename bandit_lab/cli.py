"""Command line demos.

    python -m bandit_lab stochastic --horizon 5000 --runs 20
    python -m bandit_lab adversarial --horizon 5000
    python -m bandit_lab contextual --horizon 3000
    python -m bandit_lab ope --n 5000
"""
from __future__ import annotations

import argparse
import math
from typing import List, Optional

import numpy as np

from . import bounds
from .contextual import GreedyLinear, LinearSoftmax, LinThompson, LinUCB
from .environments import AdversarialBandit, BernoulliBandit, LinearContextualBandit
from .ope import (collect, direct_method, doubly_robust, effective_sample_size,
                  fit_ridge_reward_model, ips, snips, true_value)
from .policies import (EXP3, EXP3IX, KLUCB, MOSS, UCB1, EpsilonGreedy,
                       ThompsonBernoulli, UniformRandom)
from .simulate import compare, run_adversarial, run_contextual


def _table(rows: List[tuple], header: tuple) -> str:
    widths = [max(len(str(r[i])) for r in rows + [header]) for i in range(len(header))]
    line = lambda r: "  ".join(str(c).ljust(w) for c, w in zip(r, widths))
    return "\n".join([line(header), line(tuple("=" * w for w in widths))] + [line(r) for r in rows])


def cmd_stochastic(args) -> None:
    means = [float(m) for m in args.means.split(",")]
    T = args.horizon
    policies = {
        "uniform": lambda s: UniformRandom(seed=s),
        "eps greedy 0.1": lambda s: EpsilonGreedy(0.1, seed=s),
        "eps greedy decay": lambda s: EpsilonGreedy(decay=5.0, seed=s),
        "UCB1": lambda s: UCB1(seed=s),
        "MOSS": lambda s: MOSS(T, seed=s),
        "KL UCB": lambda s: KLUCB(seed=s),
        "Thompson": lambda s: ThompsonBernoulli(seed=s),
    }
    comp = compare(lambda s: BernoulliBandit(means, seed=s), policies, T, args.runs, args.seed)
    rows = [(n, f"{m:.1f}", f"{s:.1f}") for n, (m, s) in comp.final().items()]
    print(f"Bernoulli arms {means}, horizon {T}, {args.runs} runs\n")
    print(_table(rows, ("policy", "regret", "stderr")))
    lr = bounds.lai_robbins_constant(means)
    print(f"\nLai and Robbins asymptotic rate C log T = {lr:.2f} * {math.log(T):.2f} = {lr * math.log(T):.1f}"
          " (binding only as T grows; small gaps keep finite T regret below it)")
    print(f"UCB1 finite time upper bound = {bounds.ucb1_regret_bound(means, T):.1f}")


def cmd_adversarial(args) -> None:
    K, T = args.arms, args.horizon
    rows = []
    for name, make in [
        ("UCB1", lambda s: UCB1(seed=s)),
        ("Thompson", lambda s: ThompsonBernoulli(seed=s)),
        ("EXP3", lambda s: EXP3(bounds.exp3_tuned_gamma(K, T), seed=s)),
        ("EXP3 IX", lambda s: EXP3IX(EXP3IX.tuned_eta(K, T), seed=s)),
    ]:
        regs = [run_adversarial(AdversarialBandit.switching(T, K, args.period, seed=args.seed + i),
                                make(args.seed + 100 + i)).final_regret for i in range(args.runs)]
        rows.append((name, f"{np.mean(regs):.1f}", f"{np.std(regs):.1f}"))
    print(f"Switching adversary: K={K}, T={T}, best arm rotates every {args.period} rounds\n")
    print(_table(rows, ("policy", "regret vs best fixed arm", "sd")))
    print("(negative regret is possible: tracking the rotation beats every fixed arm)")

    trap = AdversarialBandit.trap(UCB1(seed=args.seed), T, K)
    rows = []
    for name, pol in [("UCB1 (the trapped policy)", UCB1(seed=args.seed)),
                      ("Thompson", ThompsonBernoulli(seed=args.seed + 1)),
                      ("EXP3", EXP3(bounds.exp3_tuned_gamma(K, T), seed=args.seed + 1)),
                      ("EXP3 IX", EXP3IX(EXP3IX.tuned_eta(K, T), seed=args.seed + 1))]:
        rows.append((name, f"{run_adversarial(trap, pol).final_regret:.1f}"))
    print(f"\nTrap table built against seeded UCB1 (best fixed arm earns {trap.best_fixed_total():.0f})\n")
    print(_table(rows, ("policy", "regret vs best fixed arm")))
    print(f"\nEXP3 expected regret bound = {bounds.exp3_regret_bound(K, T):.1f}")


def cmd_contextual(args) -> None:
    rows = []
    for name, make in [
        ("uniform", None),
        ("LinUCB a=1", lambda s: LinUCB(alpha=1.0, seed=s)),
        ("LinTS v=0.3", lambda s: LinThompson(v=0.3, seed=s)),
    ]:
        regs = []
        for i in range(args.runs):
            env = LinearContextualBandit.random(args.arms, args.dim, seed=args.seed + 10 * i)
            if make is None:
                rng = np.random.default_rng(i)
                total = 0.0
                for _ in range(args.horizon):
                    mu = env.expected(env.context())
                    total += mu.max() - mu[rng.integers(env.n_arms)]
                regs.append(total)
            else:
                regs.append(run_contextual(env, make(i), args.horizon).final_regret)
        rows.append((name, f"{np.mean(regs):.1f}"))
    print(f"Disjoint linear bandit: K={args.arms}, d={args.dim}, T={args.horizon}\n")
    print(_table(rows, ("policy", "pseudo regret")))


def cmd_ope(args) -> None:
    env = LinearContextualBandit.random(args.arms, args.dim, noise=0.1, seed=args.seed)
    rng = np.random.default_rng(args.seed + 7)
    logger = LinearSoftmax(rng.standard_normal((args.arms, args.dim)), beta=1.0, seed=args.seed)
    target = GreedyLinear(env.thetas + 0.3 * rng.standard_normal(env.thetas.shape))
    data = collect(env, logger, args.n)
    q = fit_ridge_reward_model(data, args.arms)
    truth = true_value(env, target, n=40000, seed=args.seed)
    print(f"Logging: softmax policy; target: noisy greedy policy; n={args.n}")
    print(f"ground truth value {truth:.4f}, effective sample size {effective_sample_size(data, target):.0f}\n")
    rows = []
    for est in (ips(data, target), snips(data, target), direct_method(data, target, q),
                doubly_robust(data, target, q)):
        lo, hi = est.interval()
        rows.append((est.name, f"{est.value:.4f}", f"{est.stderr:.4f}",
                     f"{est.value - truth:+.4f}", "yes" if lo <= truth <= hi else "no"))
    print(_table(rows, ("estimator", "value", "stderr", "error", "95% CI covers")))


def main(argv: Optional[List[str]] = None) -> None:
    p = argparse.ArgumentParser(prog="bandit_lab", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("stochastic")
    s.add_argument("--means", default="0.5,0.45,0.4,0.3")
    s.add_argument("--horizon", type=int, default=5000)
    s.add_argument("--runs", type=int, default=20)
    s.add_argument("--seed", type=int, default=0)
    a = sub.add_parser("adversarial")
    a.add_argument("--arms", type=int, default=5)
    a.add_argument("--horizon", type=int, default=5000)
    a.add_argument("--period", type=int, default=500)
    a.add_argument("--runs", type=int, default=10)
    a.add_argument("--seed", type=int, default=0)
    c = sub.add_parser("contextual")
    c.add_argument("--arms", type=int, default=5)
    c.add_argument("--dim", type=int, default=8)
    c.add_argument("--horizon", type=int, default=3000)
    c.add_argument("--runs", type=int, default=5)
    c.add_argument("--seed", type=int, default=0)
    o = sub.add_parser("ope")
    o.add_argument("--arms", type=int, default=4)
    o.add_argument("--dim", type=int, default=5)
    o.add_argument("--n", type=int, default=5000)
    o.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)
    {"stochastic": cmd_stochastic, "adversarial": cmd_adversarial,
     "contextual": cmd_contextual, "ope": cmd_ope}[args.cmd](args)


if __name__ == "__main__":
    main()
