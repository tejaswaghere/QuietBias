# How stable are the strongest feature pairs?

[Run data](stability-v1.json) · [Driver](../../benchmarks/stability.py) · [Previous comparison](review-and-transfer.md)

The earlier replication showed that searching every pair on one sample can still disagree with the strongest pairs on another sample. Here we separate the effect of changing the donor shuffle from the combined effect of changing the evaluation rows and the shuffle.

## Design

For each of seeds 400–419, use three NumPy streams spawned from [560, seed] and the [continuous mixture generator](../../benchmarks/transfer.py). Fit logistic regression and a depth-six, 32-tree random forest on 2,000 examples. For each fitted model, make three sets of five exhaustive rankings.

- A and B use exactly the same 384 rows and independent permutations.
- C uses another 384 independent rows and new permutations.
- Within each ranking the eight individual edits and 28 pairs share one donor permutation. Rank by mean absolute four-way class-1 probability contrast. We reject ties across either cutoff in this experiment. None occurred.
- Compare the first permutation of A with the first of B or C. Then compare rankings after averaging each pair's contrast over all five permutations within each set. Single-shuffle observations are included in the five-shuffle estimates.

Each ranking costs 37 full-batch predictions including the original. Five rankings cost 185 calls. The complete benchmark used 22,200 calls, 8,524,800 evaluated rows and 35.2 seconds locally, excluding imports and serialization. This is a repeatability experiment with different costs. It is not an equal-budget search comparison.

## What changed?

Agreement on first place counts fits out of 20. Top-two overlap is the fraction of 40 pair slots retained. Retained contrast is the sum of the two pairs selected in A, scored in B or C, divided by the best two-pair sum in that comparison set. Average the ratios across fits.

| Classifier | Rows | Shuffles | Same first pair | Top-two overlap | Retained contrast |
| --- | --- | ---: | ---: | ---: | ---: |
| Logistic | Same | 1 | 11/20 | 72.5% | 98.21% |
| Logistic | Same | 5 | 13/20 | 85.0% | 99.70% |
| Logistic | Fresh | 1 | 9/20 | 65.0% | 96.52% |
| Logistic | Fresh | 5 | 11/20 | 72.5% | 98.37% |
| Forest | Same | 1 | 12/20 | 75.0% | 98.27% |
| Forest | Same | 5 | 15/20 | 85.0% | 99.72% |
| Forest | Fresh | 1 | 12/20 | 77.5% | 98.08% |
| Forest | Fresh | 5 | 17/20 | 90.0% | 99.71% |

For fixed rows the top-two overlap increased by 12.5 percentage points for logistic regression (paired 95% bootstrap interval −2.5 to 27.5) and 10 points for the forest (−2.5 to 22.5). Fresh-row gains were 7.5 points (−5 to 20) and 12.5 points (0 to 25). Intervals use 5,000 resamples of the 20 per-fit differences with seed 42. They all include zero. These exploratory results do not establish a general effect of adding shuffles.

A rank can change while the selected pairs retain almost all the contrast. Show the runner-up, contrast estimates and variation across shuffles before declaring a single leading pair. This experiment describes these fitted classifiers and synthetic distributions. It does not explain the earlier reversal by itself or establish that any feature is spurious.

## Reproduce

Run `uv run --locked python -m benchmarks.stability` from the repository root. Compare artifacts/stability.json with the recorded file excluding seconds. This experiment uses the original exhaustive benchmark implementation. The [public example](../../examples/rank.py) instead reuses one prediction of the original batch across shuffles, so its cost for eight features and five shuffles is 181 calls.
