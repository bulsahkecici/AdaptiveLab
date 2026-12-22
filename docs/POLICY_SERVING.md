# Policy serving

`POST /api/v1/decisions` returns the action, expected reward, probability, and policy version. `POST /api/v1/decisions/{id}/reward` updates policy state once per decision. A duplicate reward, even one sent at the same moment, changes nothing.

Idempotency keys belong to one experiment and stop duplicate decisions. Policy state is stored in `policy_states` and reloaded after a restart. Policies that train on past outcomes add them to `policy_history` row by row, so saving takes the same time however long an experiment runs.

## Guardrails

Every guardrail changes what is served. Limits are set with `PUT /api/v1/guardrails` or on the Safety page, and they survive a restart.

| Guardrail | Effect |
| --- | --- |
| Kill switch | every customer gets the fallback offer |
| Budget | an offer that no longer fits is replaced by the fallback |
| Exploration | every allowed offer keeps a minimum probability |
| Conversion, net profit | an experiment clearly below its limit is stopped |
| P95 latency | all experiments are stopped, because they share the process |

"Clearly below" means a one-sided test at the 0.1% level, after at least 50 outcomes. A stopped experiment serves the fallback until someone resets it with `POST /api/v1/guardrails/reset`. It is then judged on new outcomes only.

The logged probability is the probability of what was served. When an offer is blocked, its probability moves to the fallback. The exploration floor is part of it too, so even a deterministic policy such as LinUCB leaves a log that off-policy evaluation can use.

`expected_reward` is the policy's estimate for the offer that was served, also when a guardrail or the exploration floor chose it. While an experiment is stopped its policy is not asked, and `expected_reward` is 0.

## Replacing a policy

1. Register and validate the policy (`POST /policies`, then `/policies/{id}/validate`). The policy has to beat random offers over 20 simulated runs, and has to keep working with blocked offers and after its state is reloaded.
2. Start a rollout (`POST /experiments/{id}/rollout`). The candidate is first scored on the log of the experiment, which needs 200 outcomes. This step can only reject. With too little overlap it is inconclusive.
3. Shadow: the candidate decides for every customer, and nothing it picks is served.
4. Canary: it serves 10% of customers. The stage ends unless the candidate earns significantly less.
5. Ramp: it serves half. The stage ends once a loss of more than 20% can be ruled out. Set `margin` to change that.
6. Completed: it serves everyone. `rollback` brings the earlier policy back.

`POST .../rollout/advance` moves on, or answers 409 with what is missing. A candidate that earns clearly less, or that raises an error, is rolled back automatically.

Customers are assigned by a hash of their id and keep their policy. Both policies learn from every outcome, so the comparison is about how they decide and not about how much data each has seen. Error rates of these rules are in the [rollout report](../reports/ROLLOUT_VALIDATION_REPORT.md).

`POST /rollout/simulate` runs the whole path on simulated customers.

## Several API processes

One process needs nothing extra. For more, set `REDIS_URL`. Redis then holds a shared lock and a version for each policy, so a process reloads what another one has changed. The database stays the source of truth, and losing Redis data only costs a reload. If Redis cannot be reached, the API answers 503.

`make docker-scale` starts four processes with Redis. Without `REDIS_URL`, run a single process: several would overwrite each other's learning.
