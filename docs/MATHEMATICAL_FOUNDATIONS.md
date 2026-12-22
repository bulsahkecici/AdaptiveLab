# Mathematical notes

Pseudo-regret at horizon T is

```text
R_T = sum_t [ mu*(x_t) - mu_{a_t}(x_t) ]
```

`mu` is the conditional expected reward. The realized reward is a noisy observation. Regret is computed from the hidden means after the run.

A fixed A/B split supports classical inference under that design. Adaptive logs generally do not. This project does not attach a fixed-horizon A/B p-value to adaptively collected traffic.
