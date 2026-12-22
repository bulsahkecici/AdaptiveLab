# Bandit algorithms

## All 27 policies

| Family | Policies |
| --- | --- |
| Baselines | `random`, `equal`, `explore_then_commit`, `greedy` |
| Classical | `epsilon_greedy`, `decaying_epsilon_greedy`, `softmax`, `ucb1`, `kl_ucb`, `bayesian_ucb`, `thompson_bernoulli`, `thompson_gaussian` |
| For changing rewards | `sliding_window_ucb`, `discounted_ucb`, `discounted_thompson` |
| [Contextual](CONTEXTUAL_BANDITS.md) | `linucb`, `linucb_epsilon`, `linear_thompson`, `contextual_epsilon_greedy`, `contextual_softmax`, `logistic_contextual`, `supervised_explorer` |
| [Neural](NEURAL_BANDITS.md) | `neural_epsilon_greedy`, `neural_ucb`, `neural_thompson`, `last_layer_neural_ucb`, `bootstrapped_neural` |

## UCB1

Auer, Cesa-Bianchi, and Fischer (2002):

```text
UCB_i(t) = mean_i + sqrt(2 log(t) / n_i)
```

Unplayed arms are taken first. Given the same history, the choice is deterministic unless arms are tied. A tie is broken at random, and the logged probability is shared between the tied arms.

## Thompson sampling

Bernoulli Thompson sampling keeps a Beta posterior, samples each arm, and plays the largest draw. The exact action probability is an integral over that posterior, so the logged value is a Monte Carlo estimate (2048 draws by default).

Gaussian Thompson sampling uses a normal-normal update for continuous rewards. It assumes unit-variance rewards and a standard normal prior, so rescale currency rewards before using it.

Policies built on a Bernoulli model (`thompson_bernoulli`, `discounted_thompson`, `bayesian_ucb`, `kl_ucb`, `logistic_contextual`) need rewards in [0, 1]. The API refuses to pair them with a profit reward.

## KL-UCB

Garivier and Cappé (2011) replace the Hoeffding bonus with a KL upper confidence index. This implementation uses Bernoulli KL and binary search.

## Softmax and epsilon-greedy

These policies return exact action probabilities, so they are the usual logging policies for OPE.

## Non-stationary variants

Sliding-window UCB and discounted UCB follow Garivier and Moulines (ALT 2011). Discounted Thompson sampling down-weights older Beta counts.
