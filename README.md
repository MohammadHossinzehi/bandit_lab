# bandit_lab

Multi armed bandits from first principles in NumPy: stochastic index policies (UCB1, MOSS, KL UCB, Thompson sampling), adversarial algorithms (EXP3, EXP3 IX), linear contextual bandits (LinUCB, linear Thompson sampling) and the off policy evaluation estimators you need to judge a new policy from old logs (IPS, SNIPS, direct method, doubly robust, replay). About 1100 lines of documented library code, one dependency, 47 tests.

## Why this exists

Bandits are the math behind A/B tests that stop wasting traffic, recommendation slots, ad selection, clinical trial allocation and hyperparameter search. Most libraries hand you a `choose()` method and a regret plot. This one is written so you can read every algorithm next to the paper it comes from, and so every claim the README makes is checked by a test:

* KL UCB and Thompson sampling really do beat UCB1, as the Lai and Robbins lower bound predicts they should.
* UCB1 really does stay under its Auer, Cesa Bianchi and Fischer finite time bound.
* A deterministic index policy really can be driven to linear regret by an adversary, and EXP3 really cannot.
* IPS and doubly robust estimators are *exactly* unbiased, checked by enumeration rather than sampling.

## Quick start

```bash
pip install numpy pytest
python -m bandit_lab stochastic        # regret of 7 policies on Bernoulli arms
python -m bandit_lab adversarial       # EXP3 vs stochastic algorithms against adversaries
python -m bandit_lab contextual        # LinUCB and LinTS on a disjoint linear bandit
python -m bandit_lab ope               # estimate a new policy's value from logged data
python -m pytest                       # full test suite, about 5 seconds
```

Every subcommand takes `--seed`, `--horizon` and similar flags; `python -m bandit_lab stochastic --means 0.9,0.8,0.5 --runs 50` for example. `pip install .` installs a `bandit_lab` console script too.

## What the demos show

**Stochastic arms** (means 0.5, 0.45, 0.4, 0.3, horizon 5000, 20 seeds, pseudo regret):

```
policy            regret  stderr
uniform           436.6   1.2
eps greedy 0.1    91.6    13.9
eps greedy decay  44.6    17.4
UCB1              158.4   5.0
MOSS              54.2    4.1
KL UCB            71.4    5.5
Thompson          44.8    4.5
```

UCB1 uses a Hoeffding bonus that is loose for means near 0.5, so it over explores. KL UCB replaces the bonus with the exact Bernoulli KL confidence set and Thompson sampling uses the posterior directly; both are asymptotically optimal. A well tuned decaying epsilon greedy looks good here but its schedule needs the gap, which you never know in practice, and its standard error shows how often it locks on to the wrong arm.

**Adversarial rewards.** Two experiments. On a table where the best arm rotates every 500 rounds, UCB1 and Thompson actually get *negative* regret against the best fixed arm, because chasing the rotation beats committing to any one arm. That is a fact about the benchmark, not a failure of EXP3. The second experiment is the important one: `AdversarialBandit.trap` simulates a seeded UCB1 and writes a 0 under every arm it is about to pick and a 1 everywhere else.

```
policy                     regret vs best fixed arm
UCB1 (the trapped policy)  4000.0
Thompson                   26.0
EXP3                       11.0
EXP3 IX                    12.0
```

UCB1 earns nothing out of 5000 rounds. Any policy you can predict can be trapped like this, which is why EXP3 randomises and why its guarantee (bound 525.9 here) holds against every table.

**Off policy evaluation** (softmax logging policy, greedy target policy, 5000 logged rounds, effective sample size 682, ground truth 0.4421):

```
estimator  value   stderr  error    95% CI covers
IPS        0.4225  0.0178  -0.0196  yes
SNIPS      0.4437  0.0111  +0.0016  yes
DM         0.4356  0.0039  -0.0066  yes
DR         0.4339  0.0052  -0.0083  yes
```

IPS is unbiased but noisy, the direct method is precise but only as good as its reward model, and doubly robust keeps unbiasedness while borrowing most of the model's precision.

## Library tour

* `bounds.py`: Bernoulli and Gaussian KL, the KL UCB index by bisection, Lai and Robbins constant, UCB1 and EXP3 regret bounds
* `environments.py`: Bernoulli, Gaussian, oblivious adversarial (switching and trap tables), disjoint linear contextual
* `policies.py`: uniform, epsilon greedy (fixed and decaying), UCB1, MOSS, KL UCB, Beta and Gaussian Thompson sampling, EXP3, EXP3 IX
* `contextual.py`: LinUCB, linear Thompson sampling, softmax logging policy, greedy target policy, Sherman Morrison update
* `ope.py`: logged data container, IPS, SNIPS, direct method, doubly robust, replay, Kish effective sample size, ridge reward model
* `simulate.py`: stochastic, adversarial and contextual runners, multi seed comparison with common random numbers

A minimal use:

```python
from bandit_lab import BernoulliBandit, ThompsonBernoulli, run_stochastic

env = BernoulliBandit([0.05, 0.04, 0.03], seed=1)       # three ad creatives
result = run_stochastic(env, ThompsonBernoulli(seed=2), horizon=20000)
print(result.final_regret, result.actions[-10:])
```

All stochastic policies share a three call protocol (`reset(n_arms)`, `select(t)`, `update(arm, reward)`); contextual ones take the context instead of `t`. Anything with a `probabilities(x)` method can be evaluated off policy.

## Design decisions

* **Pseudo regret, common random numbers.** The stochastic runner charges the gap of the arm played instead of the noisy reward difference, and run *i* of every policy sees environment seed *i*. Both remove noise that has nothing to do with the algorithms, so 20 runs give tight comparisons.
* **Random tie breaking everywhere.** `np.argmax` silently prefers low indices. With index policies that start with many ties that bias is measurable, so every argmax breaks ties with the policy's own seeded generator. Runs stay bit for bit reproducible.
* **Log space weights.** EXP3 and EXP3 IX store log weights and normalise with a max shift, so a 10^6 round run cannot overflow. There is a test that pushes `gamma = 1` for 20000 rounds.
* **Rank one inverses.** LinUCB and LinTS maintain each arm's inverse Gram matrix with Sherman Morrison, which is O(d^2) per round instead of O(d^3). LinTS samples the scalar `x . theta` directly instead of the full parameter vector, since only that scalar matters.
* **Estimators as per sample terms.** Every OPE estimator is built from a vector of terms whose mean is the estimate. Standard errors fall out as `std / sqrt(n)`, and unbiasedness can be tested exactly.

## Testing

`tests/` has 47 tests in three files.

* **Oracles.** The KL UCB index is compared to a 200001 point grid search; Sherman Morrison is compared to `np.linalg.inv`; LinUCB's parameter estimate is compared to the closed form ridge solution.
* **Exact unbiasedness.** On a problem with three contexts and three actions the tests enumerate every (context, action) pair with its probability and check that the expected IPS and DR terms equal the true policy value to 1e-12. DR is checked with three reward models, including absurd ones, because it is supposed to be unbiased regardless.
* **Theory as assertions.** UCB1 under its finite time bound; KL UCB and Thompson below UCB1; Thompson regret growing roughly logarithmically (quadrupling the horizon less than doubles regret); EXP3 under its bound on a switching adversary; the trap table driving UCB1's reward to exactly zero while EXP3 stays under its bound.
* **Bookkeeping.** For every policy, counts and reward sums match the trajectory, regret is non decreasing and seeded runs are identical.

Seeds are fixed, so the statistical tests are deterministic, and their thresholds leave generous margins over the observed values.

## References

* Auer, Cesa Bianchi, Fischer. Finite time analysis of the multiarmed bandit problem. 2002.
* Auer, Cesa Bianchi, Freund, Schapire. The nonstochastic multiarmed bandit problem. 2002.
* Garivier, Cappe. The KL UCB algorithm for bounded stochastic bandits and beyond. 2011.
* Audibert, Bubeck. Minimax policies for adversarial and stochastic bandits. 2009.
* Agrawal, Goyal. Analysis of Thompson sampling for the multi armed bandit problem; Thompson sampling for contextual bandits with linear payoffs. 2012, 2013.
* Neu. Explore no more: improved high probability regret bounds for nonstochastic bandits. 2015.
* Li, Chu, Langford, Schapire. A contextual bandit approach to personalized news article recommendation. 2010.
* Li, Chu, Langford, Wang. Unbiased offline evaluation of contextual bandit based news article recommendation algorithms. 2011.
* Dudik, Langford, Li. Doubly robust policy evaluation and learning. 2011.
* Lattimore, Szepesvari. Bandit Algorithms. 2020.

## License

MIT
