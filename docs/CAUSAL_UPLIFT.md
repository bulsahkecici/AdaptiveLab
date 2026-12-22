# Causal uplift

Persuadables, sure things, lost causes, and do-not-disturbs are potential-outcome types. They are not labels in the data.

Implemented learners: two-model baseline, S-learner, T-learner, X-learner, doubly robust learner, and a causal-forest path. EconML `CausalForestDML` is used when it is installed; otherwise a random-forest proxy is used.

The doubly robust learner cross-fits its outcome and propensity models, so no customer is scored by a model trained on that customer.

Learners are fit on one random half and scored on the other. The raw area under the uplift curve grows with sample size and average effect, so even random scores get a large value. Reports use the Qini coefficient instead: the area above random targeting, per customer.

Multi-treatment analysis starts with one-vs-control comparisons. Cost-sensitive selection picks the offer with the largest estimated incremental value after cost.
