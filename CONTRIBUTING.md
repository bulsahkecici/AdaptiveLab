# Contributing

Keep algorithm code in `src/adaptivelab`. The API and dashboard should call that package rather than reimplementing policies.

A few rules that are easy to break:

- Do not let a policy read the simulator's true means.
- A missing reward stays pending. Do not write it as zero.
- Log the probability that was actually used when the action was chosen.
- Leave age, country, and similar fields out of the treatment features unless a fairness check needs them.
- Do not commit raw public datasets.

Useful commands: `make setup`, `make test`, `make demo`.
