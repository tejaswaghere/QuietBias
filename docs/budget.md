# Screen numeric pairs under a prediction budget

Run `uv run --locked python examples/budget.py` for a known interaction between columns 1 and 3. Use a fitted classifier and an independent development matrix to try your own.

```python
from quietbias import screen_pairs

result = screen_pairs(
    lambda batch: classifier.predict_proba(batch)[:, 1],
    development,
    columns=range(8),
    max_rows=4224,
    keep=4,
    batch_size=256,
    seed=15,
)
print(result.evaluated_rows, result.calls, result.cutoff_tied)
for pair in result.finalists:
    print(pair.columns, pair.initial_contrast, pair.mean_contrast)
```

Pass a finite numeric NumPy matrix. The callback must return one probability in [0, 1] per row in order. Use the same class throughout. The model must be deterministic and independent of batch composition. No labels are required. QuietBias makes no network requests itself.

With k columns, one complete observation costs 1 + k + k(k−1)/2 prediction rows for the original, all singles and all pairs. The preflight rejects a budget below two complete observations without calling the model. With eight columns the minimum is 74. A viable statistical sample can be much larger.

- **max_rows** is a hard cap on rows submitted to the callback. Each call has at most batch_size rows. Use rank_pairs when the binding constraint is calls and you need repeated full shuffles.
- **keep** controls the number of finalists. Set it to at least the pair count to spread the budget uniformly. With enough budget to score every recipient, all pairs use all rows before truncation.
- **initial_examples** is the number of recipients scored for every pair. **final_examples** includes these plus any extra recipients scored for each finalist. Additional recipients use just the distinct columns required by the shortlist. Some budget can remain unused.
- **cutoff_tied** flags a near tie at the initial selection boundary. Exact ties use a seeded shuffle. Recheck with more rows when the cutoff is unstable.

## Block invalid permutations

Use a validator when edits must satisfy domain rules. For example, suppose columns 5 and 6 contain a component and its total. Exclude both from the search and check the invariant on each batch.

```python
report = screen_pairs(
    predict,
    development,
    columns=[0, 1, 2, 3, 4, 7, 8, 9, 10],
    max_rows=5290,
    validate=lambda batch: batch[:, 5] <= batch[:, 6],
)
```

Return a Boolean vector with one value per input. An invalid batch raises ValueError before the predictor receives it. Previous valid batches may already have incurred cost. The validator does not silently filter rows or make arbitrary permutations meaningful. See the [wine experiment](results/wine.md).

The score averages the magnitude of p(original) − p(A) − p(B) + p(AB). Use a fresh evaluation sample to check the shortlist. If rare subpopulations matter, reserve examples from each one or use a larger uniform screen. A missed rare effect cannot be recovered by rescoring only the survivors. [Research results](results/budget.md) · [Design](decisions/011-budget.md)
