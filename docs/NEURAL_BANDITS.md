# Neural policies

All of them predict reward with the same small MLP, trained by one minibatch Adam step per reward. They differ in how they explore.

| Policy | Exploration |
| --- | --- |
| `neural_epsilon_greedy` | a random offer 10% of the time |
| `neural_ucb` | adds an uncertainty width to each prediction ([Zhou et al., 2020](https://arxiv.org/abs/1911.04462)) |
| `neural_thompson` | samples around each prediction with that width ([Zhang et al., 2021](https://arxiv.org/abs/2010.00827)) |
| `last_layer_neural_ucb` | LinUCB-style bonus on the last hidden layer |
| `bootstrapped_neural` | disagreement within an ensemble |

NeuralUCB and Neural Thompson sampling measure uncertainty with the gradient of the network output over all weights. This implementation differs from the papers in three ways, so their regret bounds do not carry over:

- The uncertainty matrix is reduced to its diagonal. The authors did the same in their experiments.
- The network takes one step per reward instead of being refitted.
- The arm is a one-hot input instead of one copy of the context per arm.

Their exploration scales are those of LinUCB (0.8) and linear Thompson sampling (0.25). They were not tuned.

Last-layer UCB is a heuristic: its features change while the network trains, and its matrix is not recomputed.

The nets run on CPU. `ADAPTIVELAB_DEVICE=mps` moves them to an Apple GPU, which is slower at this size.
