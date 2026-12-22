# Changelog

## Unreleased

Added

- Off-policy validation against known true values: bias, RMSE, and interval coverage
- Random-to-BTS evaluation on the full Open Bandit Dataset
- Live drift alarms on the reward stream of each experiment, and `make traffic` to see them
- A scenario where the best arm depends on a feature interaction (S14), and a study of learning from profit instead of conversions
- NeuralUCB and Neural Thompson sampling
- Policy validation and staged rollout with shadow, canary, and ramp stages, automatic rollback, and a rehearsal in the simulator
- Guardrails that act instead of warn, with limits and a kill switch in the API and dashboard
- API keys, with a separate one that may only serve decisions
- Several API processes through Redis, and `make docker-scale`
- Uplift results on the full Criteo file
- Replay evaluation for Yahoo R6A, for anyone who has access to the data
- Replay of bandits on 25,410 real A/B tests from the Upworthy Research Archive
- The offer simulator with real orders from Online Retail II, compared with generated customers
- Browser tests for every dashboard page
- A redesigned dashboard with grouped pages, a phone layout, and one name and colour per offer
- `make reproduce`, which regenerates every published number, table, and figure

Fixed

- Policies and environments with the same seed shared one random stream, which tied the chosen arm to its reward
- Simultaneous copies of one reward updated the policy more than once
- An empty reward report was stored as a zero
- The logged probability was wrong when a guardrail swapped the offer
- A policy that broke a tie at random logged its pick as certain. The probability is now shared between the tied options
- Several policies lost what they had learned after a restart
- The simulator and the reward engine disagreed on what offers cost
- One offer was best for every simulated customer, so personalisation could not help
- The fairness gap was zero for segments treated in opposite ways
- Uplift models were scored on their own training data
- Running the tests overwrote the published benchmark
- Open Bandit intervals assumed independent rows and were too narrow
- The doubly robust uplift learner scored customers with models trained on them
- The causal forest gave slightly different uplift results on every run
- Non-finite numbers in a decision context crashed the API, and one extreme value could ruin a model
- Guardrails raised a conversion alarm after a single click or lost sale
- The rollout page reported steps as completed that never ran
- Several API processes starting together failed while creating the tables
- Neural and history-based policies slowed down as an experiment grew. With 8,000 outcomes a NeuralUCB decision took 26 ms and now takes 5 ms
- The rollout page could show another experiment, or an outdated answer, right after a click
- Starting a rollout failed with HTTP 500 when the log held none of the offers the candidate would pick
- `expected_reward` described the policy's own pick when a guardrail had served another offer
- Benchmarks started through the API were not recorded in MLflow
- The dashboard hid API errors on most pages, and the offer page restarted stopped experiments
- The drift simulation in the dashboard reversed the options, which left the best one in place. It now turns the best option into the worst
- The lab rejected more than 11 options, and its limited budget was too large to ever run out
- A long experiment name pushed the buttons off the screen, and a blank name was accepted

## 0.1.0

First local version. Includes the offer simulator, bandit policies, decision API, and dashboard.
