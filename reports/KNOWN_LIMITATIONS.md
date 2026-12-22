# Known limitations

## Method

- The offer simulator's conversion rates are invented, also when it serves [real customers](REAL_CUSTOMERS_REPORT.md). It shows how policies behave, not what a shop would earn.
- The [headline replay](HEADLINE_REPLAY_REPORT.md) uses real clicks, but it covers only 80% of the smallest group's viewers per test. It has no visitor features, so contextual policies cannot be tested on it.
- Hyperparameters are defaults. A tuned sliding window or a rescaled Gaussian Thompson sampler could rank differently.
- Thompson sampling probabilities are Monte Carlo estimates from 2,048 draws.
- In the simulator, plain LinUCB logs probability 1 for its choice, except when offers are tied. The API adds a minimum exploration, which makes its log usable.
- S5 and S13 are nonlinear only in form. A linear policy is nearly optimal on them. S14 is the one scenario where it is not.
- NeuralUCB and Neural Thompson sampling use a diagonal uncertainty matrix and one training step per reward. The regret bounds of the papers do not cover that.
- Off-policy estimates on the Open Bandit `women` campaign are 10% to 12% too high. The truth is at the edge of the intervals, so this may be chance or a small bias.
- Direct-method intervals ignore the uncertainty of the fitted reward model and are far too narrow.
- "Not separable" lists in the benchmark depend on the seeds. The leaders were stable on a second set of seeds, the ties were not.
- Yahoo R6A was not run, because it needs a Webscope agreement. Its code has only seen generated files.

## Serving

- Several API processes need Redis. All requests that change state wait for one lock, so extra processes do not speed up decisions.
- Access control is two API keys. There are no user accounts, no rate limit, and no TLS.
- A rollout lets a policy that is 10% worse through about three times out of four, because by default it only rules out a loss above 20%. A 20% worse policy still passes 5% to 12% of the time. See the [rollout report](ROLLOUT_VALIDATION_REPORT.md).
- During a rollout both policies learn from every outcome, so a candidate that learns badly from its own choices would not show it.
- A rollout compares customers as if they were independent. Customers who return often count several times.
- The API's feature pipeline is fitted on generated customers, not on real ones.
- `logistic_contextual`, `supervised_explorer`, and the neural policies keep every outcome in memory and reload all of them after a restart. The first two also refit on the full history of an offer after each outcome.
