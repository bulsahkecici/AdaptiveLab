# Performance

Time for one `select` call on the offer simulator, with nine features and five offers. This is the policy alone, without HTTP or the database.

<!-- BEGIN GENERATED latency -->
Darwin arm64, 500 calls per policy after 500 updates.

| Policy | P50 ms | P95 ms | P99 ms |
| --- | --- | --- | --- |
| `random` | 0.004 | 0.004 | 0.005 |
| `equal` | 0.001 | 0.001 | 0.001 |
| `explore_then_commit` | 0.002 | 0.002 | 0.002 |
| `greedy` | 0.012 | 0.013 | 0.013 |
| `epsilon_greedy` | 0.015 | 0.016 | 0.020 |
| `decaying_epsilon_greedy` | 0.015 | 0.016 | 0.017 |
| `ucb1` | 0.023 | 0.024 | 0.028 |
| `thompson_bernoulli` | 0.202 | 0.219 | 0.241 |
| `thompson_gaussian` | 0.108 | 0.116 | 0.129 |
| `bayesian_ucb` | 0.039 | 0.041 | 0.046 |
| `softmax` | 0.014 | 0.016 | 0.019 |
| `kl_ucb` | 0.592 | 0.622 | 0.643 |
| `sliding_window_ucb` | 0.034 | 0.037 | 0.040 |
| `discounted_ucb` | 0.020 | 0.022 | 0.024 |
| `discounted_thompson` | 0.216 | 0.228 | 0.246 |
| `linucb` | 0.040 | 0.048 | 0.049 |
| `linucb_epsilon` | 0.061 | 0.065 | 0.070 |
| `linear_thompson` | 0.113 | 0.126 | 0.135 |
| `contextual_epsilon_greedy` | 0.043 | 0.047 | 0.054 |
| `contextual_softmax` | 0.057 | 0.061 | 0.065 |
| `logistic_contextual` | 0.161 | 0.172 | 0.208 |
| `supervised_explorer` | 0.125 | 0.133 | 0.158 |
| `neural_epsilon_greedy` | 0.039 | 0.041 | 0.049 |
| `bootstrapped_neural` | 0.090 | 0.096 | 0.104 |
| `last_layer_neural_ucb` | 0.187 | 0.200 | 0.234 |
| `neural_ucb` | 0.057 | 0.064 | 0.070 |
| `neural_thompson` | 0.144 | 0.156 | 0.168 |
<!-- END GENERATED latency -->

Every policy answers in under a millisecond. The slower ones spend their time on Monte Carlo propensities (Thompson sampling) or on a numeric search (KL-UCB).

Regenerate with `make reproduce`. Timings depend on the machine.
