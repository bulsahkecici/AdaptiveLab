# Security

## API keys

Without keys the API is open. That is only allowed with `ADAPTIVELAB_ENV=local`. With any other value it refuses to start until `ADMIN_API_KEY` is set.

| Key | May do |
| --- | --- |
| `ADMIN_API_KEY` | everything, including the dashboard |
| `SERVING_API_KEY` | request decisions and report outcomes, nothing else |

Clients send the key in the `X-API-Key` header. Give the shop's backend the serving key, so a leak there cannot change limits or policies. Keys need at least 24 characters and must differ. `GET /health`, `/`, and the OpenAPI pages stay open.

The dashboard asks for the admin key when the API refuses a request, and keeps it in that browser tab only.

## Before exposing the API

Keys are not enough for a public deployment. The API speaks plain HTTP, has no rate limit, and has no user accounts. Put it behind a proxy that adds TLS and rate limiting. `docker-compose.yml` publishes its ports on 127.0.0.1 only.

## Data

Decision contexts are stored as they were sent, so do not send names or addresses. Secrets belong in `.env`, which is gitignored. Downloaded datasets stay out of version control.
