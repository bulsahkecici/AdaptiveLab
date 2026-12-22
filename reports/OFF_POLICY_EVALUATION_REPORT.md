# Off-policy evaluation

These two checks estimate the value of a policy from another policy's log and compare the estimate with a known value.

## 1. Against the simulator's true value

Each replication draws a new contextual problem. A softmax logging policy and a target policy are trained on 500 rounds and then frozen. The logging policy collects a fresh log, the estimators score the target on it, and the simulator supplies the true value.

With good overlap, the target resembles the logging policy. With poor overlap, it is much greedier, so the log says less about it.

![Bias, RMSE, and interval coverage](../docs/figures/ope_validation.png)

The direct method has the narrowest intervals, about three times too narrow, because they treat the fitted reward model as exact. The model is also linear while the true rewards are not, which adds a bias that more data does not remove. The 95% interval contains the truth about half the time with good overlap, and 25% of the time with poor overlap and 4,000 rounds.

IPS, SNIPS, and doubly robust show no bias that can be told apart from zero, and their intervals cover the truth 92% to 96% of the time. With poor overlap, the RMSE of IPS is almost twice that of the other two. Switch-DR gives the same results as doubly robust, because importance weights rarely exceed its threshold here.

### Scoring a policy on its own training log

![Leakage bias](../docs/figures/ope_leakage.png)

If the target keeps training on the log that later scores it, the estimates come out too high. With 250 rounds and poor overlap, doubly robust overstates the value by 0.09 and its interval covers the truth only 40% of the time. The bias shrinks as the log grows, but at 4,000 rounds it is still there for IPS, SNIPS, and doubly robust.

## 2. Against real traffic: Open Bandit Dataset

ZOZOTOWN served a uniform random policy and Bernoulli Thompson sampling (BTS) side by side for a week. The click rate of BTS is estimated from the random policy's clicks alone and then compared with the clicks BTS really got.

BTS kept learning during the week, so its action probabilities are read from its exposures by hour and slot. Its clicks are not used in any estimate.

![Open Bandit results](../docs/figures/open_bandit.png)

<!-- BEGIN GENERATED open-bandit -->
| Campaign | Random rows | Clicks | BTS rows | Clicks | ESS ratio | Largest weight |
| --- | --- | --- | --- | --- | --- | --- |
| all | 1,374,327 | 4,768 | 12,357,200 | 61,208 | 0.12 | 66 |
| men | 452,949 | 2,321 | 4,077,727 | 27,495 | 0.18 | 22 |
| women | 864,585 | 4,163 | 7,765,497 | 49,539 | 0.17 | 39 |

| Campaign | Estimator | Click rate | 95% interval | Relative error | Interval overlaps the truth |
| --- | --- | --- | --- | --- | --- |
| all | **What BTS really got** | 0.495% | [0.491%, 0.499%] |  |  |
| all | Baseline: assume BTS = random | 0.347% | [0.333%, 0.361%] | -30.0% | no |
| all | Direct method | 0.497% | [0.491%, 0.502%] | +0.3% | yes |
| all | IPS | 0.524% | [0.469%, 0.579%] | +5.8% | yes |
| all | SNIPS | 0.523% | [0.469%, 0.577%] | +5.6% | yes |
| all | Doubly robust | 0.523% | [0.469%, 0.577%] | +5.6% | yes |
| all | Switch-DR | 0.500% | [0.475%, 0.524%] | +0.9% | yes |
| men | **What BTS really got** | 0.674% | [0.666%, 0.682%] |  |  |
| men | Baseline: assume BTS = random | 0.512% | [0.474%, 0.551%] | -24.0% | no |
| men | Direct method | 0.625% | [0.621%, 0.628%] | -7.3% | no |
| men | IPS | 0.666% | [0.567%, 0.765%] | -1.1% | yes |
| men | SNIPS | 0.678% | [0.579%, 0.776%] | +0.6% | yes |
| men | Doubly robust | 0.682% | [0.585%, 0.779%] | +1.2% | yes |
| men | Switch-DR | 0.684% | [0.609%, 0.760%] | +1.5% | yes |
| women | **What BTS really got** | 0.638% | [0.632%, 0.644%] |  |  |
| women | Baseline: assume BTS = random | 0.482% | [0.456%, 0.507%] | -24.5% | no |
| women | Direct method | 0.638% | [0.633%, 0.642%] | -0.0% | yes |
| women | IPS | 0.712% | [0.634%, 0.790%] | +11.6% | yes |
| women | SNIPS | 0.713% | [0.635%, 0.791%] | +11.8% | yes |
| women | Doubly robust | 0.713% | [0.635%, 0.792%] | +11.8% | yes |
| women | Switch-DR | 0.703% | [0.641%, 0.765%] | +10.2% | yes |

Relative RMSE of SNIPS when only part of the random log is used (200 resamples):

| Campaign | Small sample | Medium | Full log |
| --- | --- | --- | --- |
| all | 46% (n=10,000) | 13% (n=100,000) | 7% (n=1,374,327) |
| men | 29% (n=10,000) | 9% (n=100,000) | 4% (n=452,949) |
| women | 32% (n=10,000) | 16% (n=100,000) | 12% (n=864,585) |
<!-- END GENERATED open-bandit -->

Assuming that BTS clicks like random is 24% to 30% too low. IPS, SNIPS, and doubly robust land within 6% on `all` and about 1% on `men`.

On `women` they are 10% to 12% too high, and the truth sits at the edge of their intervals. This log cannot show whether that is chance or a small bias. The direct method is close on `women` but 7% off on `men`.

Rows are not independent, since one page view fills three slots and visitors come back. Intervals clustered by hour are 1.5 to 1.8 times as wide as intervals that assume independence. With the narrower ones, the `women` estimates would have counted as a clear miss.

On 10,000 rows, the size of the official sample, the typical error is 29% to 46%, as large as the improvement being measured.

## 3. Yahoo R6A

<!-- BEGIN GENERATED yahoo -->
Not run. The data needs a Webscope agreement. The replay code is ready and tested on generated files.
<!-- END GENERATED yahoo -->

## Full simulator tables

<!-- BEGIN GENERATED ope-validation -->
300 random problems per row.

### Target trained on earlier data

| Overlap | Rounds | Estimator | Bias ± 95% | RMSE | Coverage | Interval width | ESS ratio |
| --- | --- | --- | --- | --- | --- | --- | --- |
| good | 250 | Direct method | -0.0031 ± 0.0035 | 0.0312 | 49% | 0.042 | 0.89 |
| good | 250 | IPS | -0.0007 ± 0.0045 | 0.0398 | 94% | 0.148 | 0.89 |
| good | 250 | SNIPS | -0.0011 ± 0.0036 | 0.0315 | 94% | 0.119 | 0.89 |
| good | 250 | Doubly robust | -0.0006 ± 0.0036 | 0.0317 | 94% | 0.117 | 0.89 |
| good | 250 | Switch-DR | -0.0006 ± 0.0036 | 0.0317 | 94% | 0.117 | 0.89 |
| good | 1,000 | Direct method | -0.0023 ± 0.0017 | 0.0150 | 47% | 0.019 | 0.89 |
| good | 1,000 | IPS | +0.0002 ± 0.0023 | 0.0201 | 94% | 0.074 | 0.89 |
| good | 1,000 | SNIPS | +0.0001 ± 0.0018 | 0.0161 | 92% | 0.059 | 0.89 |
| good | 1,000 | Doubly robust | +0.0002 ± 0.0017 | 0.0150 | 93% | 0.056 | 0.89 |
| good | 1,000 | Switch-DR | +0.0002 ± 0.0017 | 0.0150 | 93% | 0.056 | 0.89 |
| good | 4,000 | Direct method | -0.0031 ± 0.0008 | 0.0079 | 44% | 0.009 | 0.89 |
| good | 4,000 | IPS | -0.0005 ± 0.0011 | 0.0097 | 95% | 0.037 | 0.89 |
| good | 4,000 | SNIPS | -0.0005 ± 0.0009 | 0.0078 | 93% | 0.030 | 0.89 |
| good | 4,000 | Doubly robust | -0.0005 ± 0.0008 | 0.0073 | 93% | 0.028 | 0.89 |
| good | 4,000 | Switch-DR | -0.0005 ± 0.0008 | 0.0073 | 93% | 0.028 | 0.89 |
| poor | 250 | Direct method | -0.0119 ± 0.0039 | 0.0363 | 52% | 0.052 | 0.44 |
| poor | 250 | IPS | +0.0017 ± 0.0080 | 0.0702 | 93% | 0.270 | 0.44 |
| poor | 250 | SNIPS | -0.0004 ± 0.0046 | 0.0407 | 93% | 0.153 | 0.44 |
| poor | 250 | Doubly robust | -0.0007 ± 0.0049 | 0.0429 | 93% | 0.157 | 0.44 |
| poor | 250 | Switch-DR | -0.0007 ± 0.0049 | 0.0429 | 93% | 0.157 | 0.44 |
| poor | 1,000 | Direct method | -0.0098 ± 0.0019 | 0.0197 | 40% | 0.022 | 0.44 |
| poor | 1,000 | IPS | +0.0004 ± 0.0042 | 0.0368 | 92% | 0.135 | 0.44 |
| poor | 1,000 | SNIPS | +0.0002 ± 0.0023 | 0.0199 | 95% | 0.077 | 0.44 |
| poor | 1,000 | Doubly robust | +0.0004 ± 0.0022 | 0.0192 | 96% | 0.076 | 0.44 |
| poor | 1,000 | Switch-DR | +0.0004 ± 0.0022 | 0.0192 | 96% | 0.076 | 0.44 |
| poor | 4,000 | Direct method | -0.0104 ± 0.0010 | 0.0138 | 25% | 0.010 | 0.44 |
| poor | 4,000 | IPS | -0.0008 ± 0.0020 | 0.0176 | 94% | 0.067 | 0.44 |
| poor | 4,000 | SNIPS | -0.0007 ± 0.0011 | 0.0101 | 94% | 0.039 | 0.44 |
| poor | 4,000 | Doubly robust | -0.0007 ± 0.0011 | 0.0096 | 94% | 0.038 | 0.44 |
| poor | 4,000 | Switch-DR | -0.0007 ± 0.0011 | 0.0096 | 94% | 0.038 | 0.44 |

### Target trained on the log that scores it

| Overlap | Rounds | Estimator | Bias ± 95% | RMSE | Coverage | Interval width | ESS ratio |
| --- | --- | --- | --- | --- | --- | --- | --- |
| good | 250 | Direct method | +0.0566 ± 0.0042 | 0.0677 | 17% | 0.045 | 0.75 |
| good | 250 | IPS | +0.0481 ± 0.0050 | 0.0656 | 83% | 0.178 | 0.75 |
| good | 250 | SNIPS | +0.0544 ± 0.0041 | 0.0652 | 55% | 0.119 | 0.75 |
| good | 250 | Doubly robust | +0.0608 ± 0.0043 | 0.0715 | 48% | 0.122 | 0.75 |
| good | 250 | Switch-DR | +0.0608 ± 0.0043 | 0.0715 | 48% | 0.122 | 0.75 |
| good | 1,000 | Direct method | +0.0117 ± 0.0018 | 0.0196 | 37% | 0.019 | 0.84 |
| good | 1,000 | IPS | +0.0136 ± 0.0023 | 0.0245 | 90% | 0.079 | 0.84 |
| good | 1,000 | SNIPS | +0.0138 ± 0.0019 | 0.0217 | 81% | 0.060 | 0.84 |
| good | 1,000 | Doubly robust | +0.0143 ± 0.0018 | 0.0212 | 81% | 0.057 | 0.84 |
| good | 1,000 | Switch-DR | +0.0143 ± 0.0018 | 0.0212 | 81% | 0.057 | 0.84 |
| good | 4,000 | Direct method | +0.0007 ± 0.0008 | 0.0074 | 41% | 0.009 | 0.86 |
| good | 4,000 | IPS | +0.0032 ± 0.0011 | 0.0103 | 93% | 0.038 | 0.86 |
| good | 4,000 | SNIPS | +0.0030 ± 0.0009 | 0.0083 | 92% | 0.030 | 0.86 |
| good | 4,000 | Doubly robust | +0.0030 ± 0.0008 | 0.0078 | 94% | 0.028 | 0.86 |
| good | 4,000 | Switch-DR | +0.0030 ± 0.0008 | 0.0078 | 94% | 0.028 | 0.86 |
| poor | 250 | Direct method | +0.0778 ± 0.0050 | 0.0895 | 11% | 0.049 | 0.37 |
| poor | 250 | IPS | +0.0747 ± 0.0089 | 0.1085 | 88% | 0.312 | 0.37 |
| poor | 250 | SNIPS | +0.0844 ± 0.0052 | 0.0960 | 40% | 0.147 | 0.37 |
| poor | 250 | Doubly robust | +0.0911 ± 0.0055 | 0.1033 | 40% | 0.157 | 0.37 |
| poor | 250 | Switch-DR | +0.0915 ± 0.0056 | 0.1039 | 40% | 0.156 | 0.37 |
| poor | 1,000 | Direct method | +0.0113 ± 0.0022 | 0.0222 | 38% | 0.021 | 0.41 |
| poor | 1,000 | IPS | +0.0215 ± 0.0041 | 0.0421 | 93% | 0.144 | 0.41 |
| poor | 1,000 | SNIPS | +0.0202 ± 0.0024 | 0.0293 | 79% | 0.075 | 0.41 |
| poor | 1,000 | Doubly robust | +0.0215 ± 0.0023 | 0.0297 | 79% | 0.075 | 0.41 |
| poor | 1,000 | Switch-DR | +0.0215 ± 0.0023 | 0.0297 | 79% | 0.075 | 0.41 |
| poor | 4,000 | Direct method | -0.0055 ± 0.0011 | 0.0112 | 33% | 0.010 | 0.42 |
| poor | 4,000 | IPS | +0.0050 ± 0.0020 | 0.0183 | 95% | 0.070 | 0.42 |
| poor | 4,000 | SNIPS | +0.0045 ± 0.0011 | 0.0106 | 92% | 0.038 | 0.42 |
| poor | 4,000 | Doubly robust | +0.0047 ± 0.0010 | 0.0102 | 93% | 0.037 | 0.42 |
| poor | 4,000 | Switch-DR | +0.0047 ± 0.0010 | 0.0102 | 93% | 0.037 | 0.42 |
<!-- END GENERATED ope-validation -->

Regenerate with `make ope` and `make public-data`.
