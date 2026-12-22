# Bandits on real A/B tests

Upworthy, a news site, tested its headlines on random groups of readers and published [the results](../docs/DATASETS.md). This report reruns 25,410 of those tests with bandits, on the recorded clicks, to see whether they would have earned more than an equal split.

![Extra clicks and quality of the kept headline](../docs/figures/headline_tests.png)

Thompson sampling earns 5.4% more clicks than an equal split during the test, and the headline it ends up with is as good as the one a full A/B test picks. Its lead grows with traffic, from 0.6% after 500 viewers to 4.9% after 3,000.

Epsilon-greedy gets the most clicks (7.1% more), but its final headline beats the average one by 9.2%, against 12.9% for the A/B test. It often settles on a good headline before it has found the best one.

UCB1 barely improves on an equal split. Its exploration bonus is made for rewards anywhere between 0 and 1, and at click rates near 1% it is much larger than the differences between headlines. KL-UCB adapts to low rates and gains 3.1%.

<!-- BEGIN GENERATED headlines -->
| Tests | Number |
| --- | --- |
| Tests in the archive | 32,487 |
| Left out: unreliable randomization, 25 June 2013 to 10 January 2014 | 7,017 |
| Left out: a headline with fewer than 1,000 viewers | 58 |
| Replayed | 25,410 |

122,108 headlines and 69,450,465 replayed viewers, 2,423 in the median test. An equal split earns a click rate of 1.340%. In 45% of the tests the headlines differ at the 5% level.

| Method | Click rate | Extra clicks over an equal split | Kept headline over the average one | Extra clicks, tests without repeated headlines |
| --- | --- | --- | --- | --- |
| Equal split (A/B test) | 1.340% | +0.0% [-0.2%, +0.2%] | +12.9% [+12.5%, +13.2%] | +0.0% [-0.2%, +0.2%] |
| A/B test on half, then the winner | 1.405% | +4.8% [+4.6%, +5.1%] | +10.7% [+10.3%, +11.0%] | +5.9% [+5.6%, +6.2%] |
| Epsilon-greedy | 1.434% | +7.1% [+6.8%, +7.3%] | +9.2% [+8.8%, +9.6%] | +8.6% [+8.3%, +9.0%] |
| UCB1 | 1.349% | +0.7% [+0.5%, +0.8%] | +11.7% [+11.4%, +12.1%] | +0.8% [+0.6%, +1.0%] |
| KL-UCB | 1.381% | +3.1% [+2.9%, +3.3%] | +13.1% [+12.8%, +13.5%] | +3.8% [+3.5%, +4.0%] |
| Thompson sampling | 1.413% | +5.4% [+5.2%, +5.7%] | +12.7% [+12.3%, +13.1%] | +6.6% [+6.3%, +6.9%] |

Extra clicks by the number of viewers so far, in the 7,305 tests with at least 3,000:

| Method | 500 | 1,000 | 1,500 | 2,000 | 2,500 | 3,000 |
| --- | --- | --- | --- | --- | --- | --- |
| Equal split (A/B test) | -1.0% | -0.6% | -0.2% | -0.2% | -0.4% | -0.4% |
| A/B test on half, then the winner | -0.1% | +0.1% | +0.1% | +0.4% | +1.9% | +3.3% |
| Epsilon-greedy | +2.2% | +3.7% | +4.7% | +5.5% | +6.3% | +6.7% |
| UCB1 | -0.6% | -0.3% | +0.1% | +0.2% | +0.2% | +0.3% |
| KL-UCB | -0.2% | +0.8% | +1.5% | +1.9% | +2.3% | +2.5% |
| Thompson sampling | +0.6% | +1.9% | +3.0% | +3.9% | +4.4% | +4.9% |

Share of tests whose split is too uneven for a random one (p < 0.001): 70% in the period left out, 0.5% in the rest.
<!-- END GENERATED headlines -->

## How the replay works

Each headline's clicks and non-clicks are shuffled into a stack. When a policy shows a headline, it gets the next outcome from that stack, and never sees one twice. If viewers arrive in random order, the policy earns what it would have earned live. No click rate is estimated along the way.

The best observed headline was partly lucky. A simulation that uses the observed click rates as true rates counts that luck as a gain: with five equally good headlines it reports more than 10%. The replay reports none.

- A replay stops after 80% of the viewers of the smallest headline, so that no stack can run out.
- The outcomes left over score the headline that a policy keeps. The equal split keeps the one with the best click rate, and a bandit keeps the one it showed most.
- Policies learn after every 50 viewers. On an eighth of the tests, learning after 10 or 200 viewers gave Thompson sampling the same gain within 0.2 points. Epsilon-greedy lost about a point at 200.
- Headlines are put in random order. In the archive, the first one is 6% better than the average, and some policies start with the first.

## What it does not show

- The real tests had several times more viewers than a replay can use. The gain with all of them is unknown, though it was still growing at 3,000.
- The archive does not say when a click happened. If a headline works better in the morning, the replay cannot show how a bandit copes with that.
- The archive has no data about single readers, so contextual policies cannot be tested.
- In 21% of the tests, some versions share the same headline and image, so a bandit has less to find. The last column leaves those tests out.
- All policies use their default settings.

Regenerate with `make public-data`, or `python scripts/reproduce.py headlines` for this study alone (about four minutes).
