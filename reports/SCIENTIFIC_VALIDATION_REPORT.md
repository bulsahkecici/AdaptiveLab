# Scientific validation

This page answers the project's seven research questions from the generated results, plus one that was added later. The setup and full tables are in the linked reports.

## RQ1. When do bandits beat random allocation?

When the gaps between arms are large enough for the horizon. On S3, Thompson sampling has about 3% of the regret of random allocation. On S2, with gaps of 0.01, no policy can be separated from random in 1,000 rounds. See [Algorithm comparison](ALGORITHM_COMPARISON_REPORT.md).

## RQ2. When do contextual bandits help?

When the best arm depends on context strongly enough. LinUCB clearly wins S4, S5, S13, and S14. On the offer scenarios (S10, S12) the best offer also differs by customer, but the differences are small, and after 1,000 customers LinUCB cannot be separated from epsilon-greedy.

## RQ3. Are the neural policies worth the extra complexity?

Not on these problems. S4, S5, and S13 are close to linear: the best linear policy loses almost nothing there, so they favour LinUCB by design. In S14 the best arm depends on the product of two features, which a linear model cannot represent.

LinUCB still wins S14 at 1,000 and 3,000 rounds, because the networks need more data than that to learn the interaction. By 10,000 rounds NeuralUCB and Neural Thompson sampling have a lower mean, but the difference from LinUCB is not significant. The neural policy that explores at random falls just behind them. None of the networks was tuned.

<!-- BEGIN GENERATED neural-horizon -->
S14, 20 seeds.

| Rounds | Policy | Mean regret [95% CI] | Best or tied |
| --- | --- | --- | --- |
| 1,000 | `random` | 200.6 [195.2, 205.9] |  |
| 1,000 | `linucb` | 98.1 [90.5, 105.6] | yes |
| 1,000 | `linear_thompson` | 116.5 [104.9, 128.1] |  |
| 1,000 | `neural_epsilon_greedy` | 117.8 [110.9, 124.7] |  |
| 1,000 | `neural_ucb` | 125.4 [115.7, 135.1] |  |
| 1,000 | `neural_thompson` | 136.5 [126.6, 146.5] |  |
| 3,000 | `random` | 600.0 [581.5, 618.4] |  |
| 3,000 | `linucb` | 230.4 [203.6, 257.2] | yes |
| 3,000 | `linear_thompson` | 280.1 [249.7, 310.5] |  |
| 3,000 | `neural_epsilon_greedy` | 271.9 [260.7, 283.1] |  |
| 3,000 | `neural_ucb` | 281.5 [261.1, 301.8] |  |
| 3,000 | `neural_thompson` | 291.6 [270.2, 313.0] |  |
| 10,000 | `random` | 2,001.3 [1,940.6, 2,062.0] |  |
| 10,000 | `linucb` | 639.2 [547.5, 730.9] | yes |
| 10,000 | `linear_thompson` | 774.4 [677.6, 871.3] |  |
| 10,000 | `neural_epsilon_greedy` | 650.8 [630.1, 671.4] |  |
| 10,000 | `neural_ucb` | 614.8 [573.5, 656.1] | yes |
| 10,000 | `neural_thompson` | 584.4 [549.9, 619.0] | yes |
<!-- END GENERATED neural-horizon -->

## RQ4. How quickly do non-stationary methods adapt?

The hypothesis was that sliding-window UCB would recover faster than UCB1 after an abrupt change. Over the full S6 run it did worse: constant exploration cost more than faster recovery saved. This measures total regret, not recovery time alone, and the window of 100 was not tuned.

## RQ5. How do the off-policy estimators behave?

IPS, SNIPS, and doubly robust are unbiased with close to nominal coverage in the simulator. The direct method is overconfident. On real traffic the first three land within 6% on two campaigns and about 12% too high on the third, where the truth is at the edge of their intervals. See [Off-policy evaluation](OFF_POLICY_EVALUATION_REPORT.md).

## RQ6. Does a profit-aware policy beat a conversion-oriented policy?

Not measurably on this simulator. Two copies of `linucb_epsilon` served the same customers, one rewarded for sales and one for net profit. The profit learner gives up some conversions, as it should, but its gain in profit is too small to tell from zero.

There is little to gain here. Even a policy that knows the true probabilities earns only about 2% more by optimising profit instead of conversion, because the offers cost little compared with the margin on an order.

<!-- BEGIN GENERATED objective -->
50 runs of `linucb_epsilon`. Values are expected amounts per customer, with 95% intervals.

| Customers | Policy | Net profit | Conversion |
| --- | --- | --- | --- |
| 1,000 | Random offers | 10.37 [10.31, 10.43] | 23.59% [23.55%, 23.63%] |
| 1,000 | Learns from conversions | 10.60 [10.51, 10.68] | 24.29% [24.16%, 24.42%] |
| 1,000 | Learns from net profit | 10.62 [10.52, 10.72] | 24.04% [23.93%, 24.15%] |
| 1,000 | Oracle for conversion | 11.62 [11.55, 11.69] | 27.01% [26.97%, 27.06%] |
| 1,000 | Oracle for net profit | 11.89 [11.82, 11.97] | 26.37% [26.33%, 26.42%] |
| 5,000 | Random offers | 10.41 [10.39, 10.44] | 23.61% [23.59%, 23.63%] |
| 5,000 | Learns from conversions | 10.86 [10.81, 10.91] | 24.91% [24.83%, 24.99%] |
| 5,000 | Learns from net profit | 10.93 [10.86, 11.00] | 24.56% [24.45%, 24.66%] |
| 5,000 | Oracle for conversion | 11.68 [11.65, 11.70] | 27.03% [27.01%, 27.05%] |
| 5,000 | Oracle for net profit | 11.95 [11.92, 11.98] | 26.39% [26.36%, 26.41%] |

Profit learner minus conversion learner, paired by run:

| Customers | Net profit | Conversion |
| --- | --- | --- |
| 1,000 | 0.02 [-0.05, 0.10] | -0.25 pp [-0.40, -0.10] |
| 5,000 | 0.07 [-0.00, 0.15] | -0.35 pp [-0.48, -0.22] |
<!-- END GENERATED objective -->

## RQ7. Does decision latency limit the choice of policy?

No. Every policy decides in under a millisecond. The slowest one, KL-UCB, takes about 0.6 ms and wins S6. LinUCB wins the contextual scenarios at about 0.04 ms. See [Performance](PERFORMANCE_REPORT.md).

## Added later: can a drop in reward be noticed while serving?

A 70% loss of sales is noticed after roughly 100 rewards. A 30% loss is often missed within 1,000. See [Drift detection](DRIFT_DETECTION_REPORT.md).

## Limits of these results

The simulators are simple by design, and the offer simulator's response rates were chosen by hand. Hyperparameters were not tuned. See [Known limitations](KNOWN_LIMITATIONS.md).
