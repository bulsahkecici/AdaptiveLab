# API

Base path: `/api/v1`

- `GET /health`
- `POST /experiments`, `GET /experiments`, `GET /experiments/{id}`
- `POST /experiments/{id}/start|pause|stop`
- `POST /decisions`, `GET /decisions/{id}`, `POST /decisions/{id}/reward`
- `GET /algorithms`
- `POST /policies`, `GET /policies`, `GET /policies/{id}`
- `POST /policies/{id}/validate`
- `POST /experiments/{id}/rollout`, `GET /experiments/{id}/rollout`
- `POST /experiments/{id}/rollout/advance`, `POST /experiments/{id}/rollout/rollback`
- `GET /guardrails`, `PUT /guardrails`, `POST /guardrails/reset`
- `POST /simulations`, `GET /simulations/{id}`, `GET /simulations/{id}/results`
- `POST /evaluation/off-policy`, `/evaluation/uplift`, `/evaluation/benchmark`
- `GET /evaluation/benchmark/{run_id}`
- `POST /rollout/simulate`, then poll `GET /simulations/{id}`
- `GET /monitoring/metrics|alerts|drift`
- `GET /fairness/audit`
- `GET /overview`

When the API runs with keys, send yours in the `X-API-Key` header. See [Security](SECURITY.md).

OpenAPI UI: `/docs`
