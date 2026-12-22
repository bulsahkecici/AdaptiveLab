# AdaptiveLab

[Dashboard](#dashboard) · [Results](#results) · [Run it](#run-it) · [How it works](#how-it-works) · [Limitations](reports/KNOWN_LIMITATIONS.md)

AdaptiveLab is a sandbox for adaptive experiments. Instead of a fixed A/B split, a policy watches the outcome of each offer it serves and shifts traffic toward what works.

The main use case is e-commerce offers: no discount, free shipping, 10% off, a loyalty reward, or a next-purchase coupon. The default score is net profit, so a policy that buys conversions with expensive discounts does not automatically look good.

The repository contains:

- [27 bandit policies](docs/BANDIT_ALGORITHMS.md), from epsilon-greedy to LinUCB and NeuralUCB
- a decision API with guardrails, which logs the probability of every choice and keeps its state across restarts
- a staged rollout for replacing a policy, with validation, shadow and canary stages, and automatic rollback
- drift alarms on the live reward stream
- off-policy estimators and uplift models, compared with known values

The methods are also tested on [five public datasets](docs/DATASETS.md): Open Bandit, Upworthy headline tests, Online Retail II, Hillstrom, and Criteo Uplift with all 14 million rows.

![Overview page with a drift alarm, live figures, and the share of each offer](screenshots/overview.png)

## Dashboard

The pages below show simulated customers.

| | |
| --- | --- |
| ![Offers page](screenshots/offers.png) | ![Rollout page](screenshots/rollout.png) |
| Offers: pick a customer and see which offer the policy chooses, how likely that choice was, and the API response. | Rollout: a new policy first decides in the background, then serves 10%, half, and finally all customers. Each stage has to pass a check. |
| ![Drift alarms page](screenshots/drift-alarms.png) | ![Lab page](screenshots/bandit-laboratory.png) |
| Drift alarms: sales fall by 70% after customer 500, and the alarm comes at customer 615. | Lab: run one policy in the simulator and watch its reward and regret grow. |

Other pages cover experiments, rewards, fairness between customer groups, safety limits with a kill switch, uplift, and benchmarks.

## Results

### Off-policy estimates against known values

Off-policy evaluation predicts how a new policy would do from another policy's log. In the simulator the true value is known, so the error of each estimator can be measured.

![Bias, RMSE, and coverage of off-policy estimators](docs/figures/ope_validation.png)

The direct method has the narrowest intervals, and they contain the truth only 25% to 52% of the time. IPS, SNIPS, and doubly robust stay unbiased, with coverage close to 95%.

On real traffic from the [Open Bandit Dataset](docs/DATASETS.md), those three predicted the click rate of a Thompson sampling policy from up to 1.4 million randomly served items. They came within 6% on the largest campaign, about 1% on `men`, and 12% on `women`, with the real click rate inside or at the edge of every interval. Details are in the [off-policy report](reports/OFF_POLICY_EVALUATION_REPORT.md).

![Predicted and real click rates](docs/figures/open_bandit.png)

### Bandits on real A/B tests

Upworthy published the clicks from thousands of headline tests. AdaptiveLab replays 25,410 of them with bandits.

![Extra clicks and quality of the kept headline](docs/figures/headline_tests.png)

Thompson sampling earns 5.4% more clicks during the test and still ends up with a headline as good as the A/B test's pick. Epsilon-greedy earns 7.1% more, but the headline it keeps is weaker. UCB1 gains almost nothing at click rates near 1%. The [replay report](reports/HEADLINE_REPLAY_REPORT.md) describes how the replay avoids rewarding headlines that were only lucky.

### Regret by scenario

The best policy depends on the problem. In many scenarios several policies cannot be told apart.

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

Mean cumulative pseudo-regret, lower is better. "Not separable" policies do not differ significantly from the lowest one in a paired test. The [full comparison](reports/ALGORITHM_COMPARISON_REPORT.md) has every policy.

More results: [offer policies on real customers](reports/REAL_CUSTOMERS_REPORT.md), [uplift modelling](reports/CAUSAL_UPLIFT_REPORT.md), [drift detection](reports/DRIFT_DETECTION_REPORT.md), [rollout rules](reports/ROLLOUT_VALIDATION_REPORT.md), [latency](reports/PERFORMANCE_REPORT.md).

## Run it

You need Python 3.12 and Node 22 or newer.

```bash
make setup
make test
make demo      # API on :8020, dashboard on :5176
make traffic   # in a second terminal: simulated customers, with a drop in sales halfway
```

Or run `make docker-up`. The image leaves out PyTorch, so the neural policies are not available there. `make docker-scale` starts four API processes that share their state through Redis.

`make test` runs the Python and frontend tests. Browser tests click through every dashboard page. They are described in the [test notes](reports/TEST_REPORT.md).

The API is open by default, for local use. [docs/SECURITY.md](docs/SECURITY.md) explains the API keys.

- Dashboard: http://127.0.0.1:5176
- API docs: http://127.0.0.1:8020/docs

`make reproduce` regenerates every number, table, and figure. The public datasets are optional and have to be downloaded first, as described in [docs/DATASETS.md](docs/DATASETS.md).

## How it works

```text
React dashboard
      |
FastAPI  -- decision --> guardrails, rollout --> log action and propensity
      |  -- reward ----> policy update + drift detector
      |
src/adaptivelab: policies, simulators, off-policy evaluation, uplift
      |
SQLite or PostgreSQL, plus Redis for several processes
```

| Path | Contents |
| --- | --- |
| `src/adaptivelab` | simulators, policies, uplift, off-policy evaluation |
| `backend` | decision API and its database |
| `frontend` | dashboard |
| `scripts` | reproduce the results, simulate traffic |
| `docs` | notes on the methods, with [references](docs/REFERENCES.md) |
| `reports` | results, with generated tables |

Policies never see the simulator's true means. A missing reward stays pending, and the log stores the probability that was used for the choice.

## License

Project code is MIT. Downloaded datasets keep their original terms; see [docs/DATASETS.md](docs/DATASETS.md).
