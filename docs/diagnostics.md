# Investigate a finding and check a proposed fix

## Could group composition explain the gap?

Start with an independent log in the [discovery format](discover.md). Choose cue names, groups and support on development data. Use the exact feature names from the private discovery report. The example uses two ordinary unigrams.

```sh
uv run quietbias adjust artifacts/check.jsonl --cue gram:to --cue gram:you --by label-length --minimum 5
```

Use one --cue for a single. Omit sensitive names from shell history by using Python instead. The command reads text, label and prediction. It emits aggregate JSON. The default grouping combines true label with word-count bands 0–9, 10–19, 20–39 and 40+. Use --by label or --by length to isolate one factor. The minimum applies in each cell of each stratum. Insufficient overlap gives null estimates and exit 2. Compare these values in order.

1. **original.gap** compares error rates across the full sample.
2. **retained.gap** repeats the comparison on strata with enough data in every cell. Check retained_rows before drawing conclusions.
3. **adjusted_gap** compares those cells at the same pooled distribution of retained strata. Multiply by 100 for percentage points. A positive value means the target still has more errors than the worst comparison group. Check interval_95 for uncertainty.

For custom factors, pass a deterministic function returning an integer, a nonblank string or a tuple of those values. The example assumes labeled Example records and a previously frozen cue pair.

```python
from quietbias import adjust_errors, length_band

check = adjust_errors(
    rows,
    ("gram:to", "gram:you"),
    group_by=lambda r: (r.label, length_band(r)),
    min_support=5,
)
print(check.to_json())
```

Use a separate model probe to check actual reliance. An ignored word can identify a difficult group. A word the model uses may still be valid evidence. [SMS case study](results/confounding.md)

## Did the change introduce new mistakes?

The [example file](../examples/decisions.jsonl) contains four invented cases. One row per example needs a unique nonblank string id and three classes of the same type, integers or nonblank strings. Use the same inputs and class definitions for both models. No message text is required.

```json
{"id":"ticket1","label":"support","before":"billing","after":"support"}
```

```sh
uv run quietbias compare examples/decisions.jsonl --minimum 4 --max-error-increase 0 --max-broken 0.25
```

Two fixes and one break produce an error change of −0.25. One of four rows broke, meeting the inclusive 0.25 limit. Both limits use fractions of all rows. An invalid file, invalid threshold or too few examples exits 2. Exceeding either limit exits 1. Otherwise the command exits 0. Set thresholds before looking at evaluation results. Check high-cost classes separately.

```python
from quietbias import compare_decisions

result = compare_decisions(["a", "b", "c"], ["b", "b", "b"], ["a", "a", "c"])
print(result.fixed, result.broken, result.error_change)
```

To prevent an aggregate improvement from hiding a regression, add `--max-class-increase 0`. This deliberately fails on the example above because the billing case was newly broken. Use `--minimum-per-class 20` on larger datasets to require at least 20 examples for every observed true class. The check cannot detect a class missing entirely from the ground truth. Verify the expected class set separately.

The JSON summary reports the largest signed change in class error rate, the smallest observed class count and the number of observed classes. No class names are exported. Use Python to inspect each class locally.

```python
from quietbias import compare_by_class

changes = compare_by_class(["a", "b", "a"], ["b", "b", "a"], ["a", "a", "a"])
print(changes["b"].error_change)
```

The Python API requires sequences in identical example order. Both tools run locally without calling a model. The [method note](decisions/007-adjustment.md) explains uncertainty and assumptions.

## Check each group

Add a nonblank string field named group to each aligned row. Choose groups before evaluating a new model. The [example](../examples/grouped.jsonl) fixes two urgent email cases but breaks one urgent chat case. This command exits 1 even though each class improved or stayed level overall.

```sh
uv run quietbias compare examples/grouped.jsonl --by-group --max-class-increase 0
```

With --by-group, the minimum, maximum broken fraction and maximum error increase apply globally and within each group. Class limits apply to each observed true class across the log and within each group. Missing classes or too few rows give exit 2 before regression limits are evaluated. A whole group or class missing from the file cannot be inferred, so check the expected inventory separately.

Public output lists groups in first appearance order. Each class_index is assigned by first appearance of a true class across the full log. Missing classes are counted and excluded from rate calculations. Add `--private artifacts/group-report.json` to create a new file with names. Protect small-group counts when sharing reports.

```python
from quietbias import compare_groups

report = compare_groups(truth, before, after, channels)
for part in report.groups:
    print(part.group, part.change.fixed, part.change.broken)
status = report.exit_code(minimum_per_class=20, max_class_increase=0.02)
```

The limits in this example are illustrative. Choose them on development data. [Research notes](results/group-shift.md) explain how missing classes affected an SMS evaluation.
