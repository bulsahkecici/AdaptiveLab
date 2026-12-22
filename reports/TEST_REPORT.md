# Tests

```bash
make test                          # Python tests with coverage, then the frontend tests
make lint                          # ruff and mypy
make dev                           # then, in two other terminals:
make traffic                       # simulated customers with a drop in sales
cd frontend && npx playwright test # browser tests against the live API
```

`tests/test_science_regressions.py` and `backend/tests/test_serving_regressions.py` pin bugs that were found and fixed, one test per bug. `tests/test_reference_formulas.py` compares the algorithms with separate computations of the same quantity. Backend tests use a temporary database and never write to `artifacts/`.

CI runs the linters, the type checker, the Python tests, and the frontend tests and build. The browser tests need a running API and are not part of CI.
