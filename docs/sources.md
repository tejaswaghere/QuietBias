# Can dataset source predict the label?

Run this control before interpreting a binary classifier's pooled accuracy or ROC AUC. It works with images, audio, text or tabular datasets using only metadata.

```sh
uv run --locked quietbias sources examples/sources-train.csv examples/sources-test.csv
```

Use UTF-8 CSVs with id (unique example), group (the independent unit such as speaker or recording session), source (collection or site) and label (0 or 1). Evaluation can include a finite score increasing toward class 1 on every row. Use a stable identifier across files. Reused IDs and groups across splits fail validation. Different IDs for duplicates can still leak. Both splits need both classes. Choose the source field on development data and keep evaluation labels separate.

In this deliberately small example, a score that only identifies the collection achieves **0.833 pooled AUC and 0.500 within-source AUC**. Four of six positive-negative pairs compare different collections. Only two pairs can test ranking within a collection. See [the method](decisions/012-sources.md).

## Reading the JSON

- `source_correct` counts correct predictions out of `n` using training prevalence by source at a threshold of 0.5 inclusive. `source_balanced_accuracy` averages the two class recalls. `source_auc` ranks by that prevalence. `unseen_rows` counts fallback predictions using the overall training prevalence.
- `model_auc` uses all positive-negative pairs. `within_model_auc` uses only pairs sharing a source. Both are null without evaluation scores. With zero within-source pairs the latter remains null.
- Check `mixed_sources`, `within_pairs` and `total_pairs` before interpreting a gap. A single negative row can participate in many pairs. Pair counts cannot be used as independent sample sizes.

High source predictability warns that the dataset permits a shortcut. A model can still learn useful within-source distinctions. Check matched examples, collect both labels at each site and test on independent groups before inferring reliance. No model calls, tuning or random draws occur. Output omits identifiers and source names. These are descriptive estimates without confidence intervals.

Python users can call `audit_sources(train, evaluation)` with sequences of `SourceRow(id, group, source, label, score=None)`. Exit 0 means the diagnostic ran and exit 2 indicates invalid input. There is no universal passing threshold.
## Do repeated observations dominate the result?

```sh
uv run --locked quietbias sources examples/sources-train.csv examples/sources-groups.csv --threshold 0.5
```

In this six-row example two of three positives are missed. Both misses come from one group. The miss rate is 66.7% per row and 50% when each positive-bearing group has equal weight. Dropping one group at a time gives a range of 0% to 100%. This flags a fragile estimate. It does not justify dropping that group's data.

Use a cutoff fixed on development data. A score equal to the cutoff counts as positive in this command. The cutoff only affects model decisions. Source prevalence still uses 0.5. Without an explicit cutoff, `misses` and `false_alarms` are null. In Python use `audit_sources(train, evaluation, threshold=0.5)`.

- `misses` uses all rows labeled 1. `false_alarms` uses all rows labeled 0. Each reports rows, groups, errors, groups with errors and the largest error count in one group.
- `row_rate` weights every row equally. `mean_group_rate` averages rates across groups containing that class. A group spanning multiple sources still counts once here.
- `omit_one_min` and `omit_one_max` show the extreme row rates after omitting each group containing the class in turn. Both are null for a single group. These are sensitivity checks, not confidence intervals.
- `matched_model_auc` counts only positive-negative pairs that share **both** source and group. Check `matched_pairs` and `mixed_source_groups` for support. If each speaker or subject has only one label, there may be no eligible pairs. In that case the AUC is null even if pooled AUC is high.
