# Do influential pairs transfer across wine types?

A classifier trained on one type of wine can assign very different importance to pairs on another. With two sulfur measurements held fixed, staged screening recovered **71 of 80 top-two slots** on fresh samples of the same type and **26 of 80** on the opposite type. Full discovery also fell from 73 to 27. Spending more on the original population did little to solve the shift.

[Original results](wine-v1.json) · [Restricted follow-up](wine-restricted-v1.json) · [Driver](../../benchmarks/wine.py) · [Scoring method](budget.md)

## Design

Use [UCI Wine Quality](../research/data.md). Exclude every row whose 11-feature vector appears more than once across the two files, without considering the score. This leaves 1,138 red and 3,187 white observations. Define the positive class as a sensory score of at least six. For each direction and seed 1200–1209, use RNG [1215, seed] to set aside 384 source examples for discovery and another 384 for same-type verification. Fit on the remaining 370 red or 2,419 white rows. Draw 384 verification examples from the other type without fitting on them.

Fit standardized logistic regression and a depth-six 32-tree random forest. Use the same classifiers on both verification sets. For each of 40 fits, select two pairs with one shared donor order and compare against independent exhaustive rankings averaged across three permutations per verification sample (seed + 20000). Score by mean absolute class-1 probability contrast. Random selects two pairs without discovery inference. Uniform scores all pairs on a subset. Staging refines four candidates. Full scores all pairs on all discovery rows.

## Failure analysis

The initial search allowed every column. Among 3,840 red discovery observations across seeds, free sulfur dioxide exceeded total sulfur dioxide in zero originals, 557 free-only permutations, 567 total-only permutations and zero joint permutations. On white samples those counts were 0, 27, 26 and 0. Each donor order was shared across models and counted once. These checks describe the full discovery order, not the smaller prefixes each strategy scored.

A valid joint edit does not make a four-way contrast valid when its individual conditions are impossible. The **post hoc restricted run** excluded both sulfur columns from candidate edits and checked the inequality before scoring. The fitted models still receive the original sulfur values. This prevents that one violation only. Other dependencies may remain. The two runs have different candidate sets and budgets. Their difference does not measure a causal effect of validation.

## Results

Recall counts selected slots that occur in the verification top two. Retained contrast divides those selected pairs' combined verification score by the best two-pair score. Average over fits with equal weight for both model families and directions.

| Candidates | Search | Mean rows per discovery | Same-type recall | Opposite-type recall | Opposite-type retained contrast |
| --- | --- | ---: | ---: | ---: | ---: |
| All 55 pairs | Random | 0 | 2.50% | 7.50% | 20.67% |
| All 55 pairs | Uniform | 7,638 | 78.75% | 28.75% | 66.07% |
| All 55 pairs | Staged | 6,892.80 | 87.50% | 25.00% | 61.42% |
| All 55 pairs | Full | 25,728 | 88.75% | 23.75% | 61.81% |
| Restricted 36 | Random | 0 | 6.25% | 3.75% | 29.06% |
| Restricted 36 | Uniform | 5,290 | 86.25% | 36.25% | 69.32% |
| Restricted 36 | Staged | 5,284.95 | 88.75% | 32.50% | 66.38% |
| Restricted 36 | Full | 17,664 | 91.25% | 33.75% | 67.32% |

For the restricted staged method, averaging the four fits per seed gave ranges of 62.5–100% within type and 12.5–50% across types. The same observations recur across seeds. These ranges describe repeatability. They do not establish population intervals or superiority. Across types uniform screening retained more contrast than staging in both runs. The red-trained forest's average classification accuracy declined from 73.85% to 69.09%, while restricted staged pair recall fell from 90% to 15%. Pair rankings and predictive accuracy measure different properties.

The original run capped uniform and staged discovery at 7,680 rows. The restricted cap was 5,290. Fewer rows may be needed when all recipients are exhausted. Across all methods including reference and accuracy calls, the original experiment used 22,337 calls on 7,754,352 rows. The follow-up used 15,440 calls on 5,338,198 rows.

## Reproduction

Save [wine+quality.zip](https://archive.ics.uci.edu/static/public/186/wine+quality.zip) at data/wine.zip. The driver verifies its digest. Run from the root with locked dependencies and one BLAS and OpenMP thread.

```sh
uv run --locked python -m benchmarks.wine
uv run --locked python -m benchmarks.wine --restricted
```

Compare artifacts/wine.json and artifacts/wine-restricted.json with the versioned results excluding seconds. For application work, [validate edits](../budget.md#block-invalid-permutations) and verify rankings in the intended deployment population.
