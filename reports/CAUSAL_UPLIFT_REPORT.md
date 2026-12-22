# Causal uplift

Each learner is fit on a random half of the customers and scored on the other half. The Qini coefficient is the area between the learner's curve and random targeting, per customer. Zero means no better than random. Intervals are bootstrapped over held-out customers.

The raw area under the curve is not reported. On Hillstrom, random scores reach about 88% of the raw area of a trained model, because that number mostly reflects sample size and the average effect.

<!-- BEGIN GENERATED uplift -->
### Hillstrom email experiment

Trained on 32,000 customers, scored on 32,000 others. Outcome: visit. Average effect 0.0609 [0.0554, 0.0663] (0.1670 treated, 0.1062 control).

| Learner | Qini coefficient ×1000 | 95% interval | Mean predicted uplift |
| --- | --- | --- | --- |
| s learner | 3.64 | [2.17, 5.22] | 0.0604 |
| t learner | 3.64 | [2.17, 5.22] | 0.0604 |
| x learner | 3.64 | [2.17, 5.22] | 0.0604 |
| doubly robust | 3.65 | [2.19, 5.15] | 0.0605 |
| causal forest | 0.93 | [-0.62, 2.53] | 0.0599 |
| random scores | -0.90 | [-2.41, 0.41] |  |

### Criteo Uplift v2.1, full file

Trained on 6,989,796 customers, scored on 6,989,796 others. Outcome: visit. Average effect 0.0103 [0.0101, 0.0106] (0.0485 treated, 0.0382 control).

| Learner | Qini coefficient ×1000 | 95% interval | Mean predicted uplift |
| --- | --- | --- | --- |
| s learner | 2.96 | [2.83, 3.11] | 0.0077 |
| t learner | 2.96 | [2.83, 3.11] | 0.0077 |
| x learner | 2.96 | [2.83, 3.11] | 0.0077 |
| doubly robust | 2.98 | [2.86, 3.14] | 0.0074 |
| causal forest | 2.44 | [2.29, 2.57] | 0.0072 |
| random scores | -0.02 | [-0.11, 0.09] |  |
<!-- END GENERATED uplift -->

The S-, T-, X-, and doubly robust learners rank customers better than random on both datasets, with intervals that exclude zero. Their estimates are nearly identical, so the simplest one is enough here.

The causal forest does worse with these settings (80 trees, not tuned). It beats random targeting on Criteo, but by less than the others, and on Hillstrom its interval includes zero.

On Criteo, the eighth of customers with the highest S-learner scores brings about 79% of the extra visits. The predicted effects themselves are less accurate than the ranking: the S-learner expects the lowest eighth to visit less when shown ads (-0.7 points), while their measured effect is close to zero.

Both files are randomized campaigns. Treatment for Hillstrom is any email versus no email. Regenerate with `make public-data`. The full Criteo file takes about 45 minutes and was run once.
