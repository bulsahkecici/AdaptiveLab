# Offer policies on real customers

The offer simulator generates its customers. This report repeats its policy comparison with real ones.

[Online Retail II](../docs/DATASETS.md) holds two years of orders from a UK online gift shop. Here, its order values, purchase histories, and arrival order replace the generated ones. The same policies then serve both kinds of customers.

The offers are still simulated. The data does not say how anyone responds to a discount, so the conversion rates remain invented and the amounts are no forecast for a shop.

![Policies on generated and real customers](../docs/figures/real_customers.png)

The ranking for conversions stays the same: the three linear contextual policies lead with both kinds of customers, and UCB1 and explore-then-commit come last.

For net profit it changes more. `linucb_epsilon` is among the best with both. Plain `linucb` ties for the lead with generated customers and falls to 21% of the possible gain with real ones, while epsilon-greedy goes from 25% to 48%. `linucb` and `linucb_epsilon` differ only in the 10% of random offers. Real order values vary more, so an unlucky start probably misleads plain `linucb` for longer.

One offer for everybody already reaches 59% of the possible gain in conversions and 80% in profit, against 46% and 69% with generated customers. That leaves less room for personalisation. After 5,000 customers the best policies reach just under half of the possible gain.

<!-- BEGIN GENERATED real-customers -->
18,402 real orders. 91% come from customers who had ordered before. 50 runs per row.

Value per customer without any learning, over 5,000 customers:

| Reward | Customers | Random offers | Best single offer | Best offer for each customer | Share of the gain a single offer reaches |
| --- | --- | --- | --- | --- | --- |
| conversion | Generated | 23.6% [23.6%, 23.6%] | 25.2% [25.1%, 25.2%] | 27.0% [27.0%, 27.0%] | 46% |
| conversion | Real | 26.3% [26.3%, 26.4%] | 28.7% [28.6%, 28.8%] | 30.3% [30.2%, 30.4%] | 59% |
| net profit | Generated | 10.39 [10.37, 10.42] | 11.46 [11.43, 11.49] | 11.93 [11.89, 11.96] | 69% |
| net profit | Real | 13.54 [13.34, 13.74] | 15.82 [15.56, 16.08] | 16.39 [16.12, 16.66] | 80% |

Share of the possible gain over random offers that each policy reaches while it learns:

### Conversion, 1,000 customers

| Policy | Generated | Best or tied | Real | Best or tied |
| --- | --- | --- | --- | --- |
| `linucb_epsilon` | 18% [15%, 22%] | yes | 25% [22%, 29%] | yes |
| `linear_thompson` | 22% [18%, 26%] | yes | 24% [20%, 28%] | yes |
| `epsilon_greedy` | 14% [5%, 23%] | yes | 23% [17%, 30%] | yes |
| `linucb` | 22% [18%, 25%] | yes | 23% [19%, 27%] | yes |
| `neural_epsilon_greedy` | 14% [10%, 17%] |  | 21% [17%, 25%] | yes |
| `thompson_bernoulli` | 19% [16%, 21%] | yes | 20% [16%, 25%] | yes |
| `neural_thompson` | 10% [8%, 12%] |  | 14% [11%, 16%] |  |
| `explore_then_commit` | 9% [-5%, 22%] | yes | 14% [1%, 26%] | yes |
| `neural_ucb` | 10% [6%, 15%] |  | 14% [9%, 18%] |  |
| `kl_ucb` | 11% [8%, 13%] |  | 13% [11%, 16%] |  |
| `ucb1` | 7% [6%, 9%] |  | 8% [6%, 10%] |  |

### Conversion, 5,000 customers

| Policy | Generated | Best or tied | Real | Best or tied |
| --- | --- | --- | --- | --- |
| `linear_thompson` | 44% [40%, 47%] | yes | 47% [44%, 50%] | yes |
| `linucb` | 41% [38%, 44%] | yes | 45% [42%, 48%] | yes |
| `linucb_epsilon` | 37% [34%, 40%] |  | 43% [40%, 46%] | yes |
| `epsilon_greedy` | 28% [23%, 32%] |  | 36% [31%, 40%] |  |
| `thompson_bernoulli` | 28% [27%, 30%] |  | 32% [28%, 35%] |  |
| `neural_epsilon_greedy` | 21% [18%, 23%] |  | 30% [27%, 32%] |  |
| `neural_thompson` | 18% [16%, 20%] |  | 24% [22%, 26%] |  |
| `kl_ucb` | 19% [18%, 21%] |  | 24% [23%, 25%] |  |
| `neural_ucb` | 18% [15%, 20%] |  | 21% [19%, 24%] |  |
| `ucb1` | 13% [12%, 14%] |  | 16% [14%, 17%] |  |
| `explore_then_commit` | 9% [-5%, 24%] |  | 15% [2%, 29%] |  |

### Net profit, 1,000 customers

| Policy | Generated | Best or tied | Real | Best or tied |
| --- | --- | --- | --- | --- |
| `linucb_epsilon` | 19% [13%, 26%] | yes | 32% [26%, 39%] | yes |
| `neural_epsilon_greedy` | 14% [7%, 20%] | yes | 26% [18%, 34%] | yes |
| `epsilon_greedy` | 10% [1%, 20%] | yes | 25% [14%, 37%] | yes |
| `linear_thompson` | 10% [1%, 18%] | yes | 23% [12%, 34%] | yes |
| `explore_then_commit` | 15% [3%, 27%] | yes | 19% [4%, 34%] | yes |
| `neural_thompson` | 10% [2%, 17%] | yes | 19% [7%, 30%] | yes |
| `neural_ucb` | 10% [3%, 18%] | yes | 14% [4%, 25%] | yes |
| `kl_ucb` | 4% [2%, 6%] |  | 9% [5%, 13%] |  |
| `linucb` | 20% [11%, 29%] | yes | 8% [-2%, 19%] |  |
| `thompson_gaussian` | 1% [-9%, 12%] | yes | -7% [-24%, 10%] |  |
| `ucb1` | -13% [-21%, -4%] |  | -10% [-25%, 5%] |  |

### Net profit, 5,000 customers

| Policy | Generated | Best or tied | Real | Best or tied |
| --- | --- | --- | --- | --- |
| `epsilon_greedy` | 25% [17%, 33%] |  | 48% [41%, 55%] | yes |
| `linucb_epsilon` | 39% [34%, 44%] | yes | 48% [43%, 53%] | yes |
| `linear_thompson` | 19% [10%, 27%] |  | 40% [30%, 49%] | yes |
| `neural_thompson` | 20% [13%, 26%] |  | 38% [29%, 47%] | yes |
| `neural_epsilon_greedy` | 23% [18%, 27%] |  | 38% [32%, 43%] |  |
| `neural_ucb` | 22% [16%, 28%] |  | 29% [21%, 38%] |  |
| `explore_then_commit` | 16% [4%, 29%] |  | 21% [4%, 37%] |  |
| `linucb` | 31% [21%, 40%] | yes | 21% [11%, 31%] |  |
| `kl_ucb` | 8% [6%, 10%] |  | 20% [17%, 22%] |  |
| `thompson_gaussian` | 1% [-10%, 11%] |  | -9% [-27%, 8%] |  |
| `ucb1` | -13% [-22%, -4%] |  | -9% [-25%, 6%] |  |
<!-- END GENERATED real-customers -->

## How the real customers are used

- Each run starts at a random order and serves the following 5,000 in their real sequence. The runs draw from the same 18,402 orders, so they overlap, and the intervals do not cover a different shop.
- Many buyers are wholesalers. The median order is 302 pounds, almost four times the median of the simulator, so all amounts are divided by one constant that makes the medians agree. After that, 8% of the orders are below the simulator's smallest cart and 4% above its largest. They are set to those limits.
- Everyone in the data bought something. Visitors who left without buying are missing.
- Device, session activity, and earlier campaign response are not in the data and are still generated.

Regenerate with `make public-data`, or `python scripts/reproduce.py real-customers` for this study alone (about seven minutes).
