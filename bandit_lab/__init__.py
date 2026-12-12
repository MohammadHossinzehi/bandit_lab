"""bandit_lab: multi armed, adversarial and contextual bandits plus off policy
evaluation, from first principles in NumPy."""
from .bounds import (kl_bernoulli, kl_gaussian, kl_ucb_index, lai_robbins_constant,
                     ucb1_regret_bound, exp3_regret_bound, exp3_tuned_gamma)
from .environments import (BernoulliBandit, GaussianBandit, AdversarialBandit,
                           LinearContextualBandit)
from .policies import (UniformRandom, EpsilonGreedy, UCB1, MOSS, KLUCB,
                       ThompsonBernoulli, ThompsonGaussian, EXP3, EXP3IX)
from .contextual import LinUCB, LinThompson, LinearSoftmax, GreedyLinear, sherman_morrison
from .ope import (LoggedData, Estimate, collect, ips, snips, direct_method,
                  doubly_robust, replay, effective_sample_size,
                  fit_ridge_reward_model, true_value)
from .simulate import run_stochastic, run_adversarial, run_contextual, compare

__version__ = "0.1.0"
