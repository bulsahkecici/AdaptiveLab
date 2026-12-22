# Rollout and guardrail rules

A rollout looks at its data after every outcome and can stop at any time. So can a guardrail. Repeated looks raise the chance of a wrong decision, so the error rates below were measured on simulated outcomes with a known truth.

<!-- BEGIN GENERATED rollout -->
400 simulated rollouts per row, from the canary on. The current policy converts 24%. The gate is checked every 100 customers.

| Reward | Candidate's true effect | Rolled out | Rolled back | Median customers until the decision | Of those, served by the candidate |
| --- | --- | --- | --- | --- | --- |
| conversion | +10% | 100.0% | 0.0% | 2,700 | 502 |
| conversion | equal | 97.8% | 2.2% | 3,100 | 713 |
| conversion | -10% | 73.5% | 26.5% | 4,530 | 1,381 |
| conversion | -20% | 5.2% | 94.8% | 4,163 | 979 |
| conversion | -50% | 0.0% | 100.0% | 1,240 | 125 |
| net profit | +10% | 99.8% | 0.2% | 2,800 | 578 |
| net profit | equal | 97.5% | 2.5% | 3,400 | 882 |
| net profit | -10% | 75.8% | 24.2% | 5,250 | 1,709 |
| net profit | -20% | 11.8% | 88.2% | 5,660 | 1,672 |
| net profit | -50% | 0.0% | 100.0% | 1,990 | 199 |

Conversion guardrail with a limit of 2%, over 5,000 outcomes:

| True conversion | Stopped | Median outcomes until the stop |
| --- | --- | --- |
| 4.0% | 0.0% |  |
| 3.0% | 0.0% |  |
| 2.0% | 1.2% | 3,663 |
| 1.0% | 100.0% | 1,380 |
| 0.5% | 100.0% | 557 |
<!-- END GENERATED rollout -->

A candidate that loses half the sales or profit was always rolled back, after serving fewer than 200 customers in the median run. An equal candidate is rejected in 2% to 3% of rollouts.

A small loss usually gets through. By default the ramp only rules out a loss above 20%, so a candidate that is 10% worse passes about three times out of four. A smaller `margin` is stricter and needs more customers.

The conversion guardrail never stopped an experiment that converted at 1.5 times the limit or more. It always stopped one at half the limit, but needed about 1,400 outcomes.

The simulated customers are independent and their behaviour does not change. Regenerate with `make rollout`.
