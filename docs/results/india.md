# Does the SMS result transfer to another collection?

**The UCI-trained model missed 621 of 627 spam messages.** The same model missed 110 of 310 on the earlier UCI follow-up. On this collection, the YouTube baseline missed 150 of 627. Training on data from the same channel did not guarantee transfer to a different source.

[Data and rights](../research/data.md) · [Study design](../decisions/008-external.md) · [Frozen comparison](india-v1.json) · [Labeling budgets](adaptation-v1.json) · [Surface controls](style-transfer-v1.json)

## Which messages counted?

The Indian Telecom SMS collection contained 2,267 messages. We screened against 17,306 earlier documents before fitting on any Indian labels. Normalization linked 21 rows to earlier data. Masked templates and near matches at 0.8 added no further reference links. Within the evaluation set, grouping produced 1,923 groups, the largest with 35 members. No remaining group had conflicting labels. The first unlinked representative from each group yielded **1,920 messages, 1,293 legitimate and 627 spam**. Including repeats yielded 2,246 messages. The screen cannot rule out shared provenance, authors or paraphrases.

## Frozen models

The deterministic [external driver](../../benchmarks/india.py) follows the [earlier study](confounding.md). Models use word TF-IDF and logistic regression. The baseline uses 1,322 YouTube comments excluding the LMFAO video. The SMS alternative uses the same 2,500 UCI labels as before. Balanced error averages the false positive and missed-spam rates, weighting each class equally.

| Policy | False positives / 1,293 | Missed spam / 627 | Errors / 1,920 | Fixed / broken | Balanced error |
| --- | ---: | ---: | ---: | ---: | ---: |
| YouTube baseline | 205 | 150 | 355 | — | 19.89% |
| Remove to and you at inference | 166 | 175 | 341 | 39 / 25 | 20.37% |
| Retrain without both words | 197 | 153 | 350 | 35 / 30 | 19.82% |
| Train on UCI SMS | 1 | 621 | 622 | 206 / 473 | 49.56% |

Removing the words lowered total errors by 14 while raising the missed-spam rate by 3.99 percentage points. It harmed balanced error. Exact paired two-sided p-values for **net** changes were .103, .620 and below .001 respectively, without correction across comparisons. Including repeats in the same order gave 413, 400, 409 and 738 errors out of 2,246. This check preserves the direction of the changes. Unknown dependencies between senders and templates limit statistical interpretation.

### Do the word pairs still matter?

Among legitimate messages, the raw gap compares false positive rate with both words against the largest rate among the other three groups. For adjustment use the [same length bands](../diagnostics.md) and pooled weights on 1,207 of 1,293 messages with sufficient support. These gaps do not adjust for topic.

| Pair and original model | False positives containing both | Raw gap | Length-adjusted gap | Conditional 95% bounds | Joint-only flips from word removal |
| --- | ---: | ---: | ---: | ---: | ---: |
| the + i, Psy excluded | 39/101 | +14.5 pp | +2.5 pp | −36.0 to +64.3 pp | 0 |
| to + you, LMFAO excluded | 28/58 | +6.5 pp | +17.0 pp | −54.8 to +72.8 pp | 3 |

The first model still ignored i. On the second pair, removing to, you and both changed 8, 2 and 11 decisions respectively. Three changed only jointly, compared with two joint-only flips from zeroing the original coordinates without renormalizing. The appended unknown-token control produced no flips. The broad intervals include zero. No semantic review establishes that deleting these words preserves the intended task. The frozen runs used 13 prediction calls and 11,866 scored rows in total.

## What if some local labels are available?

This [exploratory comparison](../../benchmarks/adaptation.py) reuses the Indian collection after inspecting the frozen results. Each of ten seeds 925–934 partitions the 1,920 representatives into five stratified folds. Inside each training fold, take nested random prefixes of a permutation seeded by [seed, fold, 924]. Budgets are labels **per fitted model**, not the total annotation cost of running the study. Refit all vocabularies using training rows alone.

- Threshold tuning maximizes local training balanced accuracy with the fixed YouTube model. Ties favor a threshold closest to zero.
- Local training uses only the sampled Indian rows.
- Pooled training adds those same rows to the 1,322 YouTube examples with equal weight per example.

Mean balanced error in percent, with minimum–maximum across ten out-of-fold runs. The unchanged YouTube model scored 19.89%.

| Labels | Tune threshold | Train locally | Pool YouTube and local |
| ---: | ---: | ---: | ---: |
| 25 | 20.74 (19.47–22.92) | 42.49 (29.87–49.68) | 15.82 (14.86–16.51) |
| 100 | 20.37 (19.75–21.09) | 24.30 (12.76–32.22) | 8.40 (7.87–9.33) |
| 400 | 19.73 (19.23–20.45) | 6.90 (5.78–7.69) | 4.19 (3.93–4.68) |

At 100 labels, pooled training averaged 107.1 false positives and 53.4 missed spam messages per 1,920 predictions. Local training averaged just 1.6 false positives but 304 misses. This is a reason to test pooling on new data. The curves do not establish an optimal budget. The splits overlap and their ranges describe split variability only. The driver reused source logits across budgets and scored 134,400 rows in 310 calls.

### How much can style alone predict?

On the same 100-label samples, [logistic controls](../../benchmarks/style_transfer.py) used training-only standardization. Character count alone gave 35.25% mean balanced error (27.86–45.46%). Nine surface features gave 16.59% (13.89–20.69%). They were character and whitespace-delimited word counts, fractions of digits, uppercase letters, non-ASCII characters, whitespace and punctuation or symbols, plus edge whitespace and newline indicators. No word identities were used.

The 50 fitted style models averaged 20.24% balanced error on the same earlier UCI follow-up (8.11–44.81% across models). These are correlated checks on reused data. The style signal warrants investigating collection effects, but the pooled and style models also differ in training data and features. Their difference cannot isolate a causal contribution. The controls used 150 calls and 163,400 scored rows.

## Reproduce locally

Prepare the three previous archives or CSV as in the [SMS follow-up](confounding.md#reproduce). Save the [pinned Indian SMS CSV](https://raw.githubusercontent.com/junioralive/india-spam-sms-classification/09137cc677a7d8d24caef0817de41f55a6b3ed44/dataset/spam_ham_india.csv) at data/india.csv. Use the locked environment and one BLAS and OpenMP thread. The drivers check digests and exclude the private review sample from UCI splits without opening the review file.

```sh
uv run --locked python -m benchmarks.india
uv run --locked python -m benchmarks.adaptation
uv run --locked python -m benchmarks.style_transfer
```

Compare artifacts/india.json, artifacts/adaptation.json and artifacts/style-transfer.json to the versioned files linked above, excluding seconds.
