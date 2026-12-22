# Local tracking

MLflow writes to `MLFLOW_TRACKING_URI=sqlite:///./artifacts/mlflow.db` by default. Current MLflow releases refuse the older `file:` store. Tracking is optional: if it fails, the API logs a warning and the benchmark result is kept.

Benchmarks started through the API are logged there. The published benchmark does not use MLflow; its results are in `artifacts/benchmarks`.

The policy registry is separate from MLflow and lives in the application database. A policy moves from DRAFT to VALIDATED or REJECTED, then ROLLING_OUT, then ACTIVE or ROLLED_BACK. An ACTIVE policy becomes RETIRED when another one replaces it. [Policy serving](POLICY_SERVING.md) describes each step.
