# Architecture

The scientific code lives in `src/adaptivelab`. FastAPI and the React dashboard call that package. They do not reimplement the policies.

```text
React dashboard
    |
    v
FastAPI  /api/v1
    |
    +-- decision engine --> guardrails, staged rollout --> adaptivelab policies
    +-- reward ingestion --> policy update + drift monitor
    +-- simulation / OPE / uplift / benchmark jobs
    |
    v
SQLite (PostgreSQL optional) + local MLflow database
Redis (optional) keeps several API processes in step
```

## Layers

- `src/adaptivelab`: environments, policies, features, causal models, OPE, guardrails, rollout rules, monitoring
- `backend`: HTTP API, persistence, idempotency, restart recovery
- `frontend`: laboratory pages that read API responses

## Rules that the rest of the code depends on

- The simulator knows expected rewards. The policy does not.
- Oracle policies are only for the benchmark harness.
- Decision logs store the probability used when the action was chosen.
- Policy state is written after updates and restored when the process starts.
- A policy can only replace another through validation and a staged rollout.
- Guardrails can replace an action with the fallback offer before the response is returned. The logged probability is the one after that replacement.
- Numbers in a decision context must be finite. Values far outside the training range are capped at 10 standard deviations, so one bad row cannot take over a model.
- Policies and environments draw from separate random streams, even with the same seed.

## Default runtime

Local work uses SQLite, in-process caches, and CPU inference. Set `ADAPTIVELAB_DEVICE=mps` to run the neural policies on an Apple GPU. For nets this small the CPU is faster.

Each API process caches policies in memory. With `REDIS_URL` set, processes share a lock and reload what another one has changed. Without it, run a single process. See [Policy serving](POLICY_SERVING.md).
