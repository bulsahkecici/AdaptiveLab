# Contextual bandits

LinUCB scores an arm by

```text
score_a(x) = theta_a^T x + alpha * sqrt(x^T A_a^{-1} x)
```

The feature pipeline fills missing numeric values with training medians, scales numeric columns, and one-hot encodes categoricals. Unknown categories map to `unknown`. Age, country, and similar fields stay out of the treatment features unless a fairness check needs them. Training and inference use the same fitted pipeline.

Plain LinUCB logs probability 1 for the chosen arm, except when arms are tied. That is a poor logging policy for IPS. `linucb_epsilon` mixes in epsilon exploration so the propensity is defined.
