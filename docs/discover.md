# Find groups with elevated error rates

Start here if you have ground truth and saved predictions from one fixed classifier. If you have no labels, use the [text scanner](text.md) to measure sensitivity instead.

Run `uv run --locked python examples/discover.py` to find the 25 misrouted email tickets from the south in [invented logs](../examples/discover.py).

## Bring two logs

Keep training separate. Use one labeled sample to find candidates and an independent sample to check them. Split by customer, author or other dependency group before running. Use one representative per independent observation. The command rejects repeated text after case folding, whitespace normalization and repeated ! or ? collapse, including repeats within either sample. It cannot detect related users or paraphrases.

Each private UTF-8 JSON Lines file needs one object per line. Use consistent integer classes or consistent nonblank string classes across both files. Multiple classes work.

```json
{"text":"email ticket42 south","label":"support","prediction":"billing"}
```

```sh
uv run quietbias discover artifacts/dev.jsonl artifacts/test.jsonl --minimum 10 --features 100 --top 5 --private artifacts/cues.json
```

Standard output contains aggregate JSON. The optional new private file adds cue names, which can contain sensitive words. Keep it local. The same command without --private processes the logs without writing a file. A successful scan can return an empty list. Invalid input or an existing output path exits with code 2.

In Python, build each sample as a list of `Example(text, label, prediction)` records.

```python
from quietbias import Example, discover_errors

report = discover_errors(dev, test, min_support=10, max_features=100, top_k=5)
for finding in report.findings:
    if finding.holm is not None and finding.holm <= 0.05:
        print(finding.cues, finding.verification.gap)  # private
        inspect_locally = [
            row
            for row in test
            if finding.matches(row.text) and row.prediction != row.label
        ]
```

## Choose how to rank candidates

Use the default `--ranking gap` to focus on large discovery error differences. Choose `--ranking support` when many pairs lack enough examples to verify. It favors larger comparison groups and can miss rare failures.

If you have an independent sample of text resembling the destination, use one JSON object such as `{"text":"email ticket73 north"}` per line. No labels or predictions are needed for this sample.

```sh
uv run quietbias discover artifacts/dev.jsonl artifacts/test.jsonl --ranking coverage --coverage artifacts/reference.jsonl --private artifacts/local.json
```

Coverage gives first priority to candidates with at least the minimum count in each reference cell. Other candidates can fill unused slots. Check `coverage_counts` in cell order for each result. Keep all three samples disjoint. A poor reference can hide important failures. Decide on one ranking before inspecting verification outcomes.

For a private breakdown of the same four groups by true class in Python, use

```python
report = discover_errors(dev, test, ranking="coverage", coverage=reference_texts)
for finding in report.findings:
    for label, group in finding.by_label(test, min_support=report.minimum).items():
        print(label, group.cells, group.gap)
```

These class-specific gaps are descriptive. A missing gap means too few examples in at least one cell of that class. See the [SMS case study](results/coverage.md) for an example where legitimate messages were frequently marked as spam.

## Read a result

- Cells give errors and total rows. Singles compare present with absent. Pairs compare both with A only, B only and neither. The gap is the target error rate minus the highest comparison rate. A gap of 0.12 means 12 percentage points.
- Each cell must reach the minimum. A null verification gap means insufficient data. A negative gap means at least one comparison group did worse. Neither justifies removing a cue.
- The shortlist uses discovery alone. The verification p-value asks whether the target error rate is higher than every comparison rate. Holm adjusts across the frozen singles and pairs within one scan. Use independent rows and a fresh holdout for new searches. Changing limits after seeing the result invalidates a confirmatory reading.
- Check label mix, annotation quality and source differences. For example, if a region receives unusually difficult tickets, the region may predict errors without the model reading it. Review plausible changes before testing [model sensitivity](text.md). Evaluate fixes on new data and track both overall and group performance.

[Method and trade-offs](decisions/005-slices.md) · [Results](results/slices.md)
