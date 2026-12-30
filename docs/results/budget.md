# Can a smaller pair search retain the strongest effects?

[First run](budget-v1.json) · [Fresh seeds](budget-repeat-v1.json) · [Benchmark](../../benchmarks/budget.py) · [Python example](../../examples/budget.py)

Scoring every pair on a small sample and then refining four candidates retained **98.47% of the strongest two pairs' combined probability contrast** on the fresh random forest runs. It used 4,224 prediction rows versus 14,208 for full discovery, a 70.27% reduction. Uniform screening retained 97.97% at nearly the same budget. The staged advantage over uniform was uncertain on the repeat and reversed on a separate rare-signal control.

## Design

Use the [continuous mixture experiment](review-and-transfer.md) with seeds 1000–1039 and then 1100–1139, 40 fits per classifier per run. Spawn independent train, discovery and verification streams from [1177, seed] with 2,000, 384 and 768 rows. Fit logistic regression and a depth-six 32-tree random forest. Screen eight numeric columns, giving 28 pairs. Each shuffle uses the same donor for each single and joint substitution on a row. Measure mean absolute four-way contrast in class-1 probability.

Freeze the top two discovery choices before evaluating all pairs on independent verification rows with three donor permutations seeded by 10000 + seed. The reference uses 109 calls scoring 83,712 rows per fitted model. It estimates a ranking with sampling error. Discovery recall counts how many of the two verification leaders were selected, averaged over 40 fits. Retained contrast divides the selected pairs' verification contrast sum by that of the two verification leaders, then averages the ratios. These quantities measure ranking transfer, not semantic validity or error reduction.

| Method | Discovery allocation per fit | Rows | Calls |
| --- | --- | ---: | ---: |
| Random | Two uniformly chosen pairs without scoring | 0 | 0 |
| Sensitivity | All 384 rows for original, eight singles and two selected pairs | 4,224 | 17 |
| Uniform | All pairs on 114 recipients | 4,218 | 17 |
| Staged | All pairs on 57 recipients, four finalists refined to 292 here | 4,224 | 18 |
| Full | All pairs on all 384 recipients | 14,208 | 56 |

Sensitivity ranks pairs by the smaller of their two mean absolute single changes. Uniform, staged and full share one donor order and one recipient order per seed. Discovery batches hold at most 256 rows. The constrained approaches share a row cap, not a call count. Uniform spends six fewer rows. Across both model families, all methods and the reference together used 17,360 calls and 8,846,880 rows per run.

## Top-two recall

| Method | Logistic first | Logistic repeat | Forest first | Forest repeat |
| --- | ---: | ---: | ---: | ---: |
| Random | 3.75% | 3.75% | 3.75% | 8.75% |
| Sensitivity | 50% | 60% | 61.25% | 57.5% |
| Uniform | 60% | 56.25% | 67.5% | 77.5% |
| Staged | 60% | 62.5% | 78.75% | 80% |
| Full | 63.75% | 70% | 80% | 82.5% |

Paired percentile intervals use 5,000 resamples of seed differences with RNG seed 42. Forest staged minus uniform was +11.25 percentage points [2.5, 20] initially and +2.5 [−5, 10] on repeat. The repeat difference versus sensitivity was +22.5 [10, 33.78]. For logistic regression the repeat difference versus uniform was +6.25 [−1.25, 13.75]. No adjustment across comparisons. These data support testing direct pair probes on this family of forests. They do not establish an overall winner.

## Rare-effect control

A fixed predictor has a strong product term for columns 1 and 2 only when an independent context feature is below 0.01. The inputs are independent uniforms. Six weak products between columns 3–6 compete on every row. Each trial has 384 examples with RNG [1178, seed]. Count first-place recovery of the known target over 100 trials per run (1000–1099 and 1100–1199). This endpoint differs from the trained-model top-two comparison.

| Method | First | Repeat |
| --- | ---: | ---: |
| Uniform | 63/100 | 67/100 |
| Staged | 44/100 | 46/100 |
| Full | 98/100 | 94/100 |

The first 57 observations have a 0.99^57 ≈ 56% chance of missing the context entirely. With 114 it is about 32%. A dropped pair never receives more observations. The controls used 9,100 calls per run, scoring 2,264,832 and 2,264,820 rows respectively. If exposure is rare, use larger or stratified samples before pruning.

## Reproduce

No download required. From the root with one BLAS and OpenMP thread, run

```sh
uv run --locked python -m benchmarks.budget
uv run --locked python -m benchmarks.budget artifacts/budget-repeat.json 1100
```

Compare artifacts/budget.json and artifacts/budget-repeat.json with the versioned results excluding seconds. [Algorithm and limits](../decisions/011-budget.md) · [Guide](../budget.md)
