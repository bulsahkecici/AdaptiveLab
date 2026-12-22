# Reward engineering

The reward can be conversion, revenue, gross profit, net profit, CTR, retention, or a cost-adjusted score. The serving path uses the experiment's configured type.

## Offer costs

One table in `rewards/engine.py` sets what each offer costs. The simulator, the reward engine, and the budget guardrail all read it.

| Offer | Cost per converted order |
| --- | --- |
| No discount | 0 |
| Free shipping | 6, because the shop pays the carrier instead of the customer |
| 10% off | 10% of the order |
| Loyalty reward | 4 |
| Next-purchase coupon | 5 |

An offer that does not convert costs nothing. The budget guardrail is stricter: it reserves the cost when the offer is made.

## Missing outcomes

A decision without a reward stays pending. The policy is not updated with a zero. An outcome report that leaves out the field its reward type needs is refused with a 422, so an empty request cannot turn into a zero. A second copy of the same reward event is ignored.
