# When should a team act on an error pattern?

**Keep the original text.** Removing two common words fixed some false positives and caused additional missed spam. Training on labeled examples from the intended channel helped more on real SMS. These checks are exploratory. The two leads were selected in an earlier [transfer study](coverage.md) and failed correction across all its runs.

## Recheck the two leads

[Probe results](confounding-v1.json) · [Driver](../../benchmarks/confounding.py) · [Adjustment method](../decisions/007-adjustment.md)

Rebuild the original word TF-IDF logistic models from UCI YouTube, excluding the Psy video for the first lead and LMFAO for the second. Use the same author and text exclusions as before. The prior groups came from distinct 500-message SMS blocks. The follow-up pools five disjoint 500-message reference blocks. Their text informed the coverage strategy, but their labels were unused in the earlier ranking comparison. These messages are from the same corpus and have appeared in other work. This is a within-corpus follow-up. All 20 private punctuation review candidates remain excluded.

For legitimate messages compare the false positive rate with both words against the largest of the three other rates. Each value below is in percentage points. Length uses 0–9, 10–19, 20–39 and 40+ word tokens. The topic proxy is four K-means clusters on TF-IDF (minimum document frequency five, excluding the four cue words, seed 919, ten initializations), fitted on the five earlier verification blocks without labels. Cluster IDs can reflect style, topic or vocabulary coverage. Prior rows participate in that fit.

| Words and split | Both flagged / legitimate with both | Raw gap | Retained gap | Adjusted gap | Retained legitimate rows |
| --- | ---: | ---: | ---: | ---: | ---: |
| the + i, prior | 17/37 | +25.1 | +14.1 | +6.3 | 180/442 |
| the + i, follow-up | 57/189 | +2.3 | +0.4 | −4.1 | 1,880/2,190 |
| to + you, prior | 24/50 | +23.8 | +30.1 | +26.7 | 176/424 |
| to + you, follow-up | 91/215 | +8.7 | +11.5 | +7.0 | 1,801/2,190 |

Retain length-by-cluster strata with at least five messages in every cell, then standardize to their pooled mix. Conditional 95% simultaneous bounds for the follow-up gaps were −37.3 to +46.8 and −33.0 to +51.9 points, respectively. Neither estimate establishes an excess after adjustment. The JSON also reports length alone, cluster alone and class adjustment on all messages.

## Probe what the model can read

On legitimate messages containing both words, replace every matching whole word with a space, separately and together. Recompute TF-IDF and classify as spam for logit > 0. Independently subtract the fitted coefficient times its original TF-IDF value from the original logit, leaving the other coordinates fixed. The latter is a model diagnostic with no text renormalization. The appended out-of-vocabulary control changed no decision.

- **the + i.** The fitted model ignores one-letter tokens. Removing i produced zero logit shift. Removing both increased follow-up false positives from 57 to 64. No change required both words.
- **to + you.** Removing the first, second and both changed 27, 20 and 41 of 215 decisions respectively. Fourteen changed only under joint removal. With coordinates zeroed directly, 13 changed only jointly. The mean joint logit shift was −0.3223, the sum of the two single shifts. A linear score crossing a decision threshold explains how this can happen without a learned interaction term.

The probes use 20 classifier calls scoring 7,964 rows, plus four cluster assignments for the legitimate subsets. Subtraction reuses the existing logit. Word deletion can change meaning. Neither the class labels of altered texts nor the undesirability of a dependency have been established.

## Compare proposed fixes on unchanged labeled inputs

[Paired results](mitigation-v1.json) · [Driver](../../benchmarks/mitigation.py) · [Usage](../diagnostics.md)

Use the second model trained on 1,322 YouTube comments as baseline. Compare removing both words wherever present at inference, removing them in training and inference, and fitting the same pipeline on 2,500 labeled SMS messages from the earlier verification blocks with original wording. No threshold tuning. The last comparison changes training size as well as domain. The UCI follow-up was already inspected, so the comparisons are descriptive.

| Method on 2,500 UCI SMS | False positives / 2,190 | Missed spam / 310 | Errors | Fixed / broken vs baseline | Balanced error |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline | 470 | 159 | 629 | — | 36.38% |
| Remove at inference | 367 | 176 | 543 | 103 / 17 | 36.77% |
| Retrain without words | 436 | 162 | 598 | 71 / 40 | 36.08% |
| Train on SMS | 3 | 110 | 113 | 565 / 49 | 17.81% |

Balanced error averages the two class error rates equally. Removal at inference looks better on overall errors but slightly worse on balanced error. Under this observed mix, if one missed spam costs more than 103/17 ≈ 6.06 false positives, even the total cost rises. No deployment costs were assumed.

### Generated stress test

The [Mendeley corpus](../research/data.md) is LLM-generated from a source linked to the UCI collection. It cannot serve as an independent natural sample. After removing normalized matches to either original corpus, collapsing repeats and excluding conflicting labels, 3,954 of 10,191 messages remained. The original label balance was lost. Treat spam and smishing as positive. Inspect class-specific rates before comparing totals.

| Method | False positives / 371 | Missed positives / 3,583 | Errors | Fixed / broken vs baseline |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 77 | 1,700 | 1,777 | — |
| Remove at inference | 62 | 2,079 | 2,141 | 15 / 379 |
| Retrain without words | 67 | 1,954 | 2,021 | 45 / 289 |
| Train on SMS | 1 | 1,744 | 1,745 | 927 / 895 |

The in-domain model's small net improvement on generated messages hides 1,822 changed correctness outcomes (two-sided paired exact p ≈ 0.468). Repeated templates can violate independent sampling assumptions. All p-values in the artifact are unadjusted. Across both evaluations, four prediction batches per dataset scored 25,816 rows in eight calls. The generated study used a separate CSV and made no model service requests.

## Reproduce

Follow the [archive setup](coverage.md#reproduce) for UCI SMS and YouTube. Save [Dataset_10191.csv](https://data.mendeley.com/public-files/datasets/vmg875v4xs/files/f167b0a7-c411-45d4-9cbc-ee06c3b42753/file_downloaded) as data/balanced.csv for the second command. Inputs are digest checked. Use a single OpenMP and BLAS thread for stable clustering.

```sh
uv run --locked python -m benchmarks.confounding
uv run --locked python -m benchmarks.mitigation
```

Compare artifacts/confounding.json and artifacts/mitigation.json against the versioned results excluding seconds.
