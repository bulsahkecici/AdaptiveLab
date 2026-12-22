# Drift detection

The API checks every reward with a Page-Hinkley detector per experiment. This report measures how often it alarms on the offer simulator, with and without a real change. After the change, a share of buyers walks away and nothing else differs. The policy does not get to react to the drop.

<!-- BEGIN GENERATED drift -->
300 runs per row. The change comes after 500 rewards and lasts for 1,000. Warm-up 50, delta 0.1, threshold 30.0.

| Policy | Reward | Change | Drop alarm before the change | Drop alarm after it | Median delay (rewards) |
| --- | --- | --- | --- | --- | --- |
| `random` | conversion | none | 1% | 4% |  |
| `random` | conversion | 30% fewer sales | 1% | 51% | 282 |
| `random` | conversion | 50% fewer sales | 1% | 97% | 156 |
| `random` | conversion | 70% fewer sales | 1% | 100% | 97 |
| `random` | net_profit | none | 0% | 4% |  |
| `random` | net_profit | 30% fewer sales | 0% | 35% | 282 |
| `random` | net_profit | 50% fewer sales | 0% | 80% | 194 |
| `random` | net_profit | 70% fewer sales | 0% | 97% | 121 |
| `linucb` | conversion | none | 1% | 2% |  |
| `linucb` | conversion | 30% fewer sales | 1% | 48% | 289 |
| `linucb` | conversion | 50% fewer sales | 1% | 95% | 156 |
| `linucb` | conversion | 70% fewer sales | 1% | 98% | 94 |
| `linucb` | net_profit | none | 1% | 3% |  |
| `linucb` | net_profit | 30% fewer sales | 1% | 35% | 290 |
| `linucb` | net_profit | 50% fewer sales | 1% | 82% | 197 |
| `linucb` | net_profit | 70% fewer sales | 1% | 97% | 120 |

Runs with a `rise` alarm when nothing changed:

| Policy | Reward | Runs |
| --- | --- | --- |
| `random` | conversion | 14% |
| `random` | net_profit | 20% |
| `linucb` | conversion | 16% |
| `linucb` | net_profit | 22% |
<!-- END GENERATED drift -->

A 70% loss of sales is found in at least 97% of runs, after roughly 100 rewards. A 30% loss is found in only a third to a half of runs within 1,000 rewards. Conversion rates near 25% are noisy, and a more sensitive threshold would raise more false alarms.

Without a change, a drop alarm occurs in about 1% of runs in the first 500 rewards and in 2% to 4% in the next 1,000.

`rise` alarms are less reliable. They occur in 14% to 22% of runs without any change, even for the random policy, which does not learn. Sales are rare, large values in the stream, so upward noise is larger than downward noise. A rise alone is no reason to act.

The threshold was chosen on separate synthetic streams before this run. Regenerate with `make drift`.
