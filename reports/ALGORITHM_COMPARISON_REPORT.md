# Algorithm comparison

Every policy plays the same seeds. The tables show cumulative pseudo-regret, so lower is better.

"Not separable" means a paired t-test over seeds, with a Holm correction across the policies in that scenario, does not find a difference from the lowest mean at the 5% level. It does not mean the policies are equal.

Hyperparameters are the package defaults in every scenario. Nothing was tuned per scenario.

The lowest mean is picked from the same runs that test it, which flatters the winner a little. As a check, the whole benchmark was repeated on 50 other seeds. Every policy listed as lowest was again the lowest or not separable from it, but the lists of ties changed in six of the thirteen scenarios that existed then.

<!-- BEGIN GENERATED benchmark-summary -->
50 seeds, 1,000 rounds, config `4022aa1c2f64`.

| Scenario | Lowest regret | Mean regret [95% CI] | Not separable from it | Random |
| --- | --- | --- | --- | --- |
| S1 Stationary Bernoulli | `thompson_bernoulli` | 33.6 [29.7, 37.5] | none | 150.2 |
| S2 Small gaps | `epsilon_greedy` | 16.4 [13.7, 19.2] | `thompson_bernoulli`, `kl_ucb`, `explore_then_commit`, `ucb1`, `random` | 20.0 |
| S3 Large gaps | `thompson_bernoulli` | 14.7 [13.8, 15.6] | none | 500.1 |
| S4 Linear context | `linucb` | 50.2 [47.4, 53.0] | none | 300.4 |
| S5 Mildly nonlinear context | `linucb` | 52.8 [50.0, 55.5] | none | 301.6 |
| S6 Abrupt drift at t=400 | `kl_ucb` | 45.9 [42.3, 49.6] | none | 378.4 |
| S7 Gradual common decline | `epsilon_greedy` | 32.6 [25.9, 39.2] | `thompson_bernoulli` | 99.0 |
| S8 Delayed rewards | `thompson_bernoulli` | 32.0 [29.0, 35.0] | `epsilon_greedy`, `explore_then_commit` | 140.2 |
| S9 One clear winner | `thompson_bernoulli` | 32.3 [29.0, 35.7] | none | 180.1 |
| S10 Offers, net profit | `neural_thompson` | 1,255.5 [1,120.0, 1,391.1] | `neural_epsilon_greedy`, `linucb_epsilon`, `neural_ucb`, `linucb`, `epsilon_greedy`, `linear_thompson`, `ucb1` | 1,535.8 |
| S11 Heavy-tailed rewards | `ucb1` | 114.0 [29.2, 198.8] | none | 1,800.6 |
| S12 Offers, conversion | `linucb` | 26.6 [25.4, 27.8] | `linucb_epsilon`, `epsilon_greedy`, `linear_thompson`, `explore_then_commit`, `thompson_bernoulli` | 34.4 |
| S13 Larger context | `linucb` | 71.2 [68.7, 73.8] | none | 348.2 |
| S14 Feature interaction | `linucb` | 103.9 [98.6, 109.2] | none | 201.3 |
<!-- END GENERATED benchmark-summary -->

![Cumulative pseudo-regret by scenario](../docs/figures/benchmark.png)

## Observations

LinUCB has the lowest regret on S4, S5, S13, and S14, where the best arm depends on the context. On S4 its regret is about a quarter of the best non-contextual policy's, or less. On the offer scenarios S10 and S12, contextual and simple policies overlap after 1,000 customers, because the differences between offers are small compared with the noise in who buys.

The neural policies have more than twice LinUCB's regret on S4, S5, and S13, which are nearly linear problems. S14 is not linear, and LinUCB still leads there at this horizon. With ten times the data NeuralUCB and Neural Thompson sampling draw level, as the [scientific report](SCIENTIFIC_VALIDATION_REPORT.md) shows. In S10 Neural Thompson sampling has the lowest mean, but seven other policies cannot be separated from it.

After the abrupt change in S6, KL-UCB and UCB1 both beat sliding-window UCB, which keeps exploring for the whole run. Discounted Thompson sampling did beat plain Thompson sampling.

In S2 the arms differ by only 0.01, and no policy can be separated from random allocation in 1,000 rounds. Gaussian Thompson sampling does badly on profit (S10), since it assumes unit-variance rewards and profit is measured in tens.

## All policies

<!-- BEGIN GENERATED benchmark-detail -->
### S1 Stationary Bernoulli

| Policy | Mean regret [95% CI] | Best or tied | Mean reward |
| --- | --- | --- | --- |
| `thompson_bernoulli` | 33.6 [29.7, 37.5] | yes | 465.8 |
| `epsilon_greedy` | 46.5 [36.5, 56.4] |  | 455.0 |
| `explore_then_commit` | 56.4 [39.7, 73.1] |  | 445.2 |
| `kl_ucb` | 57.5 [54.4, 60.5] |  | 442.8 |
| `ucb1` | 80.1 [77.1, 83.1] |  | 419.3 |
| `random` | 150.2 [149.5, 150.9] |  | 350.2 |

### S2 Small gaps

| Policy | Mean regret [95% CI] | Best or tied | Mean reward |
| --- | --- | --- | --- |
| `epsilon_greedy` | 16.4 [13.7, 19.2] | yes | 484.4 |
| `thompson_bernoulli` | 16.6 [15.2, 17.9] | yes | 484.0 |
| `kl_ucb` | 18.0 [17.4, 18.6] | yes | 482.8 |
| `explore_then_commit` | 18.2 [14.4, 22.0] | yes | 483.1 |
| `ucb1` | 18.4 [18.0, 18.9] | yes | 482.2 |
| `random` | 20.0 [19.9, 20.1] | yes | 480.7 |

### S3 Large gaps

| Policy | Mean regret [95% CI] | Best or tied | Mean reward |
| --- | --- | --- | --- |
| `thompson_bernoulli` | 14.7 [13.8, 15.6] | yes | 785.5 |
| `kl_ucb` | 28.8 [27.4, 30.2] |  | 772.2 |
| `explore_then_commit` | 50.0 [50.0, 50.0] |  | 749.9 |
| `epsilon_greedy` | 62.8 [57.3, 68.2] |  | 736.8 |
| `ucb1` | 64.1 [61.9, 66.3] |  | 735.6 |
| `random` | 500.1 [498.1, 502.2] |  | 298.8 |

### S4 Linear context

| Policy | Mean regret [95% CI] | Best or tied | Mean reward |
| --- | --- | --- | --- |
| `linucb` | 50.2 [47.4, 53.0] | yes | 739.2 |
| `linear_thompson` | 56.0 [52.7, 59.2] |  | 735.2 |
| `linucb_epsilon` | 71.0 [68.9, 73.1] |  | 719.5 |
| `neural_epsilon_greedy` | 136.4 [130.1, 142.7] |  | 655.0 |
| `neural_ucb` | 149.5 [141.2, 157.7] |  | 639.2 |
| `neural_thompson` | 159.5 [154.8, 164.2] |  | 630.0 |
| `thompson_bernoulli` | 198.6 [184.0, 213.2] |  | 591.7 |
| `epsilon_greedy` | 202.4 [187.8, 217.1] |  | 588.4 |
| `kl_ucb` | 214.9 [201.3, 228.5] |  | 576.3 |
| `explore_then_commit` | 217.2 [197.2, 237.3] |  | 572.8 |
| `ucb1` | 233.9 [221.3, 246.4] |  | 555.9 |
| `random` | 300.4 [290.8, 310.0] |  | 490.6 |

### S5 Mildly nonlinear context

| Policy | Mean regret [95% CI] | Best or tied | Mean reward |
| --- | --- | --- | --- |
| `linucb` | 52.8 [50.0, 55.5] | yes | 739.8 |
| `linear_thompson` | 60.1 [56.4, 63.9] |  | 731.8 |
| `linucb_epsilon` | 73.4 [70.9, 75.9] |  | 718.1 |
| `neural_epsilon_greedy` | 135.5 [129.4, 141.6] |  | 654.6 |
| `neural_ucb` | 151.0 [143.1, 159.0] |  | 640.2 |
| `neural_thompson` | 161.8 [157.6, 166.1] |  | 629.8 |
| `thompson_bernoulli` | 205.4 [191.2, 219.5] |  | 585.7 |
| `epsilon_greedy` | 206.3 [192.6, 220.0] |  | 584.9 |
| `kl_ucb` | 217.8 [204.6, 231.0] |  | 572.1 |
| `explore_then_commit` | 222.2 [201.5, 242.8] |  | 567.8 |
| `ucb1` | 238.4 [226.4, 250.5] |  | 551.8 |
| `random` | 301.6 [292.2, 311.1] |  | 489.6 |

### S6 Abrupt drift at t=400

| Policy | Mean regret [95% CI] | Best or tied | Mean reward |
| --- | --- | --- | --- |
| `kl_ucb` | 45.9 [42.3, 49.6] | yes | 684.9 |
| `ucb1` | 80.6 [76.9, 84.3] |  | 650.9 |
| `discounted_thompson` | 95.7 [92.9, 98.6] |  | 634.1 |
| `thompson_bernoulli` | 132.4 [114.4, 150.5] |  | 597.2 |
| `sliding_window_ucb` | 135.2 [131.8, 138.6] |  | 594.7 |
| `epsilon_greedy` | 213.6 [192.9, 234.4] |  | 515.1 |
| `discounted_ucb` | 239.5 [237.4, 241.6] |  | 489.2 |
| `explore_then_commit` | 363.0 [363.0, 363.0] |  | 366.1 |
| `random` | 378.4 [376.7, 380.2] |  | 351.2 |

### S7 Gradual common decline

| Policy | Mean regret [95% CI] | Best or tied | Mean reward |
| --- | --- | --- | --- |
| `epsilon_greedy` | 32.6 [25.9, 39.2] | yes | 518.4 |
| `thompson_bernoulli` | 33.1 [29.1, 37.1] | yes | 518.1 |
| `kl_ucb` | 50.6 [48.4, 52.8] |  | 500.2 |
| `explore_then_commit` | 54.1 [42.1, 66.1] |  | 495.7 |
| `ucb1` | 63.1 [61.4, 64.9] |  | 486.4 |
| `discounted_thompson` | 64.7 [62.9, 66.6] |  | 486.1 |
| `sliding_window_ucb` | 74.0 [72.5, 75.5] |  | 476.2 |
| `discounted_ucb` | 86.9 [86.1, 87.7] |  | 462.5 |
| `random` | 99.0 [98.3, 99.6] |  | 450.7 |

### S8 Delayed rewards

| Policy | Mean regret [95% CI] | Best or tied | Mean reward |
| --- | --- | --- | --- |
| `thompson_bernoulli` | 32.0 [29.0, 35.0] | yes | 415.6 |
| `epsilon_greedy` | 36.8 [27.5, 46.2] | yes | 412.3 |
| `explore_then_commit` | 46.8 [30.4, 63.2] | yes | 400.7 |
| `kl_ucb` | 58.6 [55.5, 61.8] |  | 388.9 |
| `ucb1` | 83.0 [80.3, 85.8] |  | 366.8 |
| `random` | 140.2 [139.5, 141.0] |  | 307.0 |

### S9 One clear winner

| Policy | Mean regret [95% CI] | Best or tied | Mean reward |
| --- | --- | --- | --- |
| `thompson_bernoulli` | 32.3 [29.0, 35.7] | yes | 519.3 |
| `explore_then_commit` | 52.2 [34.6, 69.8] |  | 500.0 |
| `epsilon_greedy` | 54.6 [41.8, 67.4] |  | 497.0 |
| `kl_ucb` | 55.0 [51.8, 58.2] |  | 496.6 |
| `ucb1` | 86.0 [82.5, 89.4] |  | 464.2 |
| `random` | 180.1 [179.2, 181.0] |  | 371.0 |

### S10 Offers, net profit

| Policy | Mean regret [95% CI] | Best or tied | Mean reward |
| --- | --- | --- | --- |
| `neural_thompson` | 1,255.5 [1,120.0, 1,391.1] | yes | 10,696.1 |
| `neural_epsilon_greedy` | 1,291.7 [1,199.6, 1,383.9] | yes | 10,645.5 |
| `linucb_epsilon` | 1,295.5 [1,186.7, 1,404.3] | yes | 10,726.4 |
| `neural_ucb` | 1,315.0 [1,187.1, 1,443.0] | yes | 10,620.4 |
| `linucb` | 1,333.5 [1,197.3, 1,469.7] | yes | 10,634.9 |
| `epsilon_greedy` | 1,394.0 [1,261.7, 1,526.2] | yes | 10,562.2 |
| `linear_thompson` | 1,427.9 [1,279.1, 1,576.7] | yes | 10,486.1 |
| `ucb1` | 1,433.4 [1,242.3, 1,624.6] | yes | 10,527.0 |
| `random` | 1,535.8 [1,520.4, 1,551.2] |  | 10,485.0 |
| `explore_then_commit` | 1,569.8 [1,410.6, 1,729.1] |  | 10,403.4 |
| `thompson_gaussian` | 1,682.9 [1,511.5, 1,854.3] |  | 10,277.3 |

### S11 Heavy-tailed rewards

| Policy | Mean regret [95% CI] | Best or tied | Mean reward |
| --- | --- | --- | --- |
| `ucb1` | 114.0 [29.2, 198.8] | yes | 5,253.9 |
| `epsilon_greedy` | 579.9 [436.8, 723.0] |  | 4,803.9 |
| `thompson_gaussian` | 779.4 [526.5, 1,032.4] |  | 4,587.7 |
| `explore_then_commit` | 1,033.2 [751.0, 1,315.4] |  | 4,344.0 |
| `random` | 1,800.6 [1,793.3, 1,808.0] |  | 3,570.2 |

### S12 Offers, conversion

| Policy | Mean regret [95% CI] | Best or tied | Mean reward |
| --- | --- | --- | --- |
| `linucb` | 26.6 [25.4, 27.8] | yes | 246.7 |
| `linucb_epsilon` | 27.3 [26.5, 28.0] | yes | 246.6 |
| `epsilon_greedy` | 27.3 [25.2, 29.4] | yes | 247.2 |
| `linear_thompson` | 27.3 [26.0, 28.6] | yes | 246.2 |
| `explore_then_commit` | 28.3 [24.6, 32.0] | yes | 245.8 |
| `thompson_bernoulli` | 28.4 [27.5, 29.3] | yes | 245.5 |
| `neural_epsilon_greedy` | 29.6 [28.3, 30.8] |  | 243.8 |
| `neural_ucb` | 30.0 [28.5, 31.6] |  | 243.4 |
| `kl_ucb` | 30.3 [29.6, 31.0] |  | 243.4 |
| `neural_thompson` | 30.7 [29.9, 31.4] |  | 242.7 |
| `ucb1` | 31.6 [31.0, 32.2] |  | 242.0 |
| `random` | 34.4 [34.1, 34.7] |  | 240.4 |

### S13 Larger context

| Policy | Mean regret [95% CI] | Best or tied | Mean reward |
| --- | --- | --- | --- |
| `linucb` | 71.2 [68.7, 73.8] | yes | 773.3 |
| `linear_thompson` | 80.3 [77.2, 83.5] |  | 765.1 |
| `linucb_epsilon` | 100.9 [98.0, 103.8] |  | 742.8 |
| `neural_epsilon_greedy` | 168.9 [162.1, 175.7] |  | 675.2 |
| `neural_ucb` | 191.3 [183.5, 199.2] |  | 652.8 |
| `neural_thompson` | 202.3 [197.1, 207.5] |  | 642.5 |
| `thompson_bernoulli` | 246.6 [231.7, 261.5] |  | 596.6 |
| `epsilon_greedy` | 257.2 [241.4, 272.9] |  | 587.7 |
| `explore_then_commit` | 265.1 [244.6, 285.6] |  | 580.0 |
| `kl_ucb` | 267.9 [253.3, 282.5] |  | 579.0 |
| `ucb1` | 288.4 [277.1, 299.6] |  | 557.9 |
| `random` | 348.2 [340.9, 355.4] |  | 496.6 |

### S14 Feature interaction

| Policy | Mean regret [95% CI] | Best or tied | Mean reward |
| --- | --- | --- | --- |
| `linucb` | 103.9 [98.6, 109.2] | yes | 591.0 |
| `linear_thompson` | 115.1 [108.3, 121.9] |  | 579.3 |
| `neural_epsilon_greedy` | 118.1 [114.0, 122.3] |  | 577.0 |
| `linucb_epsilon` | 123.8 [117.2, 130.3] |  | 570.2 |
| `neural_ucb` | 125.5 [119.4, 131.6] |  | 570.1 |
| `neural_thompson` | 134.7 [129.8, 139.6] |  | 560.2 |
| `epsilon_greedy` | 180.8 [174.4, 187.3] |  | 513.7 |
| `thompson_bernoulli` | 183.0 [177.3, 188.8] |  | 512.8 |
| `explore_then_commit` | 184.4 [176.2, 192.7] |  | 511.4 |
| `kl_ucb` | 190.4 [186.1, 194.7] |  | 503.7 |
| `ucb1` | 190.7 [186.4, 195.0] |  | 504.8 |
| `random` | 201.3 [196.6, 206.0] |  | 495.7 |
<!-- END GENERATED benchmark-detail -->

Regenerate with `make benchmark`. Raw numbers, including the regret of every seed, are in `artifacts/benchmarks/benchmark_results.json`.
