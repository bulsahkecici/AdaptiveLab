# Off-policy evaluation

IPS:

```text
V_IPS = (1/N) sum_t [ pi(a_t | x_t) / mu(a_t | x_t) ] r_t
```

SNIPS divides by the sum of importance weights. The direct method averages the reward model under the target policy. Doubly robust estimation adds an importance-weighted residual to the direct method. Switch-DR drops residual terms whose weights exceed a threshold.

Every estimate comes with a 95% interval built from the spread of its per-row terms. The interval covers sampling noise. It does not cover a wrong reward model, and it treats the fitted model as if it were known exactly. That is why direct-method intervals are far too narrow.

Rows are treated as independent by default. On the Open Bandit logs they are not, so those intervals are clustered by hour.

A usable log needs context, action, reward, logging propensity, candidate actions, timestamp, and policy version. If a propensity is missing, it is treated as missing. Diagnostics report overlap, effective sample size, extreme weights, and clipping sensitivity.

## How the estimators are checked

- In the simulator, `make ope` draws random problems, estimates a target policy from a log, and compares the estimate with the true value that only the simulator knows.
- On the Open Bandit Dataset, `make public-data` estimates the click rate of Bernoulli Thompson sampling from the uniform-random log. BTS ran on the same site in the same week, so its real click rate is known.

Results are in [the off-policy report](../reports/OFF_POLICY_EVALUATION_REPORT.md).
