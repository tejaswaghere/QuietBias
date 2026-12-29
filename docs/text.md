# Audit a text classifier

Use this when a prediction might depend on two replaceable cues. Start with a development sample and choose edits that make sense for the task. The [offline ticket router](../examples/text_scan.py) shows how to read results.

```sh
uv run --locked python examples/text_scan.py
```

## Python

Pass a deterministic function accepting a list of strings and returning predictions in order. This example assumes a fitted classifier and a list of documents.

```python
from quietbias import plan_text

plan = plan_text(documents, min_support=20)
print(len(plan.requests))
report = plan.run(model.predict_proba, batch_size=64, max_rows=5000)
print(report.to_markdown())
for f in report.findings:
    if f.joint_only:
        flagged = set(f.joint_only_rows)
        private_cases = [c for c in plan.cases(f.edits) if c.row in flagged]
        print(f.edits, len(private_cases))
```

The budget counts distinct strings. If the plan exceeds it, no model calls occur. The whole plan lives in memory and candidate pairs grow quadratically with edit count. Use a small set of edits first. Reusing identical strings assumes no stochastic, session or batch effects. Repeated rows retain their weight in the report.

- Supply a finite probability matrix with fixed class order and row sums within 0.000001 of one, or a vector of binary class-1 probabilities. Argmax ties go to the first class.
- For deployed thresholds or labels alone use `plan.run(model.predict, output="labels")`. Return strings or integers. Probability metrics are unavailable.
- For precomputed outputs use `plan.score(values)` in exact request order. For one call use `scan_text(model.predict_proba, documents)` from quietbias.

The defaults lowercase, collapse repeated identical ! or ? marks and normalize whitespace including line breaks. For structured inputs, replace these with task-specific functions. For example, given fixed headers and pre-reviewed row indices for this exact pair, use

```python
edits = {
    "region": lambda s: s.replace("[west] ", "", 1),
    "channel": lambda s: s.replace("[email] ", "", 1),
}
plan = plan_text(documents, edits, validate=lambda case: case.row in approved_rows)
```

Inspect original, a, b and both for each candidate. Check both plausibility and whether the correct decision should remain unchanged. Review a random sample before seeing scores. Only approve rows for the tested edit policy.

## External models

Save UTF-8 JSON Lines under a private directory such as the ignored artifacts folder. Each line needs a text field, for example `{"text":"URGENT reset password!!"}`. Use the same file and minimum throughout. These commands use a minimum of two for illustration.

```sh
uv run quietbias text artifacts/docs.jsonl --minimum 2
uv run quietbias text artifacts/docs.jsonl --minimum 2 --requests artifacts/requests.jsonl
```

The first command estimates cost. The second creates one record per distinct string with id and text. Run those records through your own model, preserving each id. Return exactly one record per id, in any order. Substitute the actual id in one of these formats throughout the file.

```json
{"id":"...","probabilities":[0.1,0.2,0.7]}
```

```json
{"id":"...","label":"urgent"}
```

```sh
uv run quietbias text artifacts/docs.jsonl --minimum 2 --predictions artifacts/scores.jsonl --format json --review artifacts/flagged.jsonl
```

Omit --review to skip private export. New request and review paths must be unused. The review file holds zero-based source row, edit names and four strings for joint-only flips. Treat all input, score and review files as sensitive. SHA-256 identifiers enable joins and can reveal predictable texts. QuietBias makes no network calls. External scoring shows zero local prediction calls. Log external cost separately. Invalid input or no supported pairs exits with code 2.

## Interpreting the report

For each pair, skip unchanged singles, blank strings, order-dependent edits, collisions between the four strings and validation failures. JSON gives counts by first applicable reason. Pairs below minimum support (default 10) remain unmeasured. These checks cannot establish meaning preservation.

All flip counts compare with the original decision on that pair's eligible rows. Joint only means both singles retain the decision and AB changes it. Cancellation means both singles change it and AB restores it. Denominators can differ across pairs. For probability vectors, mean joint TV averages half the L1 distance from original to AB. Mean contrast averages half the L1 norm of p(original) − p(A) − p(B) + p(AB). Contrast can reach 2. Neither metric proves a causal mechanism.

JSON and Markdown omit document text, predictions and row identities. Choose non-sensitive edit names. A flagged-only review is useful for debugging but biased for estimating validity. Compare against matched controls, freeze the policy and verify on fresh examples with task labels. See [evidence and limitations](results/text-scan.md).
