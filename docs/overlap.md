# Check evaluation data before scoring a model

Run this first if you are combining datasets or testing on logs where messages may repeat. The overlap check needs only text, uses no model and never changes the input files.

```sh
uv run --locked quietbias overlap examples/reference.jsonl examples/evaluation.jsonl
```

The invented example finds one repeated order template and one normalized match. Both files are UTF-8 JSON Lines, with one object containing a text field per row. Extra fields are ignored.

For your own test, combine training, tuning and any previous assessment texts in the reference. Keep the new evaluation rows separate. Save both under a private directory. This command creates a new private file and exits 1 if any evaluation row links to the reference.

```sh
uv run quietbias overlap artifacts/reference.jsonl artifacts/evaluation.jsonl --max-linked 0 --private artifacts/groups.jsonl
```

## Read the report

- **direct** gives counts by the first matching rule, in priority order. Normalized matches ignore case, whitespace runs and repeated identical ! or ? marks. Templates mask runs of digits and URL tokens starting with http://, https:// or www. and compare word sequences without punctuation. Near matches use Jaccard similarity between sets of consecutive three-word sequences after masking.
- Templates and near matches require at least six masked tokens on each side. Shorter strings still receive the normalized check. The default similarity threshold is 0.8 inclusive. Choose a value in (0, 1] with --similarity before evaluation. A threshold of 1 still checks masked templates.
- **groups** counts connected components among evaluation rows. A chain of similar messages can connect two different endpoints. **repeated_rows** counts all evaluation rows beyond the first in each group, including linked groups.
- **linked_rows** includes every member of an evaluation group if any member matches the reference. Its denominator is evaluation_rows. The optional --max-linked limit is inclusive and ranges from 0 to 1. Invalid input, an existing private output path or an invalid threshold exits 2.

The optional JSONL output maps zero-based evaluation row to group, linked status and direct reason. Group IDs are the earliest row number in each component. A linked row with a null direct reason is connected through another evaluation row. Keep this mapping local. Public output excludes text, group IDs and row numbers.

## Python

```python
from quietbias import audit_overlap

report = audit_overlap(reference_texts, test_texts)
print(report.to_json())
representatives = [
    i for i, group in enumerate(report.group_ids) if i == group and not report.linked[i]
]
```

Inspect potential matches locally before dropping examples. Shared boilerplate may be legitimate and repeated traffic may matter to deployment. Flag inconsistent labels and report results both with repeats and with one representative per group. Masking is a comparison heuristic, never a privacy guarantee. Text similarity cannot certify source independence, detect all translations or replace a split by author, customer or time. The in-memory index can become expensive for very large collections with common phrases.

See the [method](decisions/008-external.md), the [Indian SMS study](results/india.md) and the [model comparison guide](diagnostics.md).
