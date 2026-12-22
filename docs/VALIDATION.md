# Validation

Every published number comes from `scripts/reproduce.py`. Each study writes one file to `artifacts/benchmarks`, and the report tables and figures are generated from those files.

- Benchmark: 14 scenarios, 50 seeds, 1,000 rounds. Policies share seeds, so differences are tested in pairs.
- Off-policy evaluation: 300 random problems with a known true value, plus the full Open Bandit Dataset.
- Uplift: held-out customers, compared with random targeting.
- Rollout and guardrail rules: 400 simulated runs per condition, to count wrong decisions.
- Headline replay: 25,410 real A/B tests. An equal split serves as a check and comes out at zero gain.
- Real customers: 50 runs on orders from Online Retail II, next to the same runs on generated customers.
- Drift: 300 runs per condition, with and without a change.

When a method does poorly, that result stays in the report.
