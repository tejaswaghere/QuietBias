# Running a paired audit

Choose two edits A and B and a task rule that says which outputs should stay stable. For each example collect the original input, A alone, B alone and both. Decide what to do if the edits conflict. Exclude invalid cases before prediction, record how many were excluded and declare whether the audit covers all rows or only affected ones. The four input sequences must have matching order.

## Inputs

- `audit(original, a, b, both, *, labels=None, threshold=0.5)` consumes four one-dimensional vectors of class-1 probabilities. Values must be finite and in [0, 1]. Pass labels encoded as 0 and 1 if the edits preserve the task label.
- `audit_model(predict, original, a, b, both, *, labels=None, threshold=0.5, batch_size=256)` consumes four sliceable input sequences. The callback receives one slice and must return one class-1 probability per example in order. For scikit-learn, check the positive class in classes_ before choosing a column. [Live example](../examples/live.py).
- `quietbias audit file.csv` accepts UTF-8 data with unique nonblank id values, original, a, b and both columns, plus optional label. Extra columns are ignored. The CLI checks row IDs but cannot verify that the predictions represent the intended edits.

The decision is 1 exactly when p exceeds the threshold. Ties are assigned to 0. Probability estimates may be uncalibrated. If your classifier uses another decision rule, an audit of these thresholded probabilities may differ from its predicted labels.

## Report interpretation

Every row contributes to the denominator, including unchanged inputs. Flips are relative to original decisions. A joint-only flip requires both individual edits to preserve the label while their combination changes it. A cancellation requires both individuals to flip it and their combination to restore it. Other patterns contribute to overall flip rates.

The mean absolute contrast averages |original − A − B + AB| across paired rows, separately for probabilities and decisions. It can be positive even when the classifier's underlying margin is additive. A probability contrast and the rate of joint-only flips are different quantities.

Two-sided 95% Clopper–Pearson intervals apply to marginal flip counts and joint-only flips under independent, identically distributed Bernoulli trials. They are descriptive, with no adjustment for selecting edits or testing multiple pairs. Repeated authors, clustered rows or post-selection require a separate analysis. Macro-F1 is omitted when the reference labels contain a single class.

Use `report.to_json()` or `report.to_markdown()`. Calls and evaluated_rows cover only predictor work performed by QuietBias. For precomputed scores both are zero. With live predictions, the report counts callback invocations and four times the input length. Any work internal to the callback is outside this count.

## Ranking numeric pairs

Use `from quietbias import rank_pairs` with a deterministic function returning one class-1 probability per input row, a finite two-dimensional NumPy matrix, and distinct integer column indices. No labels are needed. See [examples/rank.py](../examples/rank.py).

For each repeat, randomly permute rows and move the selected columns together using the same donor order for both single edits and the pair. Score the mean absolute probability contrast across all rows. Each PairScore includes the average contrast, the sample standard deviation across shuffles, and the number of unique wins. A winning contrast must exceed 1e-12. Ties within NumPy isclose tolerances (relative 1e-10, absolute 1e-12) count as no unique winner.

The cost for k columns and r repeats is 1 + r × (k + k(k−1)/2) full-batch calls. The original batch is reused. Defaults are five repeats, seed 0 and a 200-call cap. The function checks this cost before inference. Select a small set of candidates on discovery data and verify promising groups on separate rows.

Permutation preserves relationships inside the edited pair but may create implausible combinations with other columns. Shuffle variation measures uncertainty from random donors conditional on the data and model. It does not account for new samples or retraining. See [stability results](results/stability.md).

## CI policy

- `--minimum N` requires at least N aligned examples. Insufficient evidence has priority over a threshold failure.
- `--max-flip F` sets a cap on each of A, B and AB compared with the original.
- `--max-joint-only F` considers flips missed by both individual edits.
- `--threshold T` changes the classification boundary for all four conditions.
- `--format json` writes a machine-readable aggregate report. `--output PATH` writes a new file. Supply an existing parent directory.

Limits apply to observed rates. An exact equality passes. The CLI emits a report even if a rate exceeds a limit. A low flip rate can also arise from a constant classifier, so evaluate utility separately. See [experimental replay](reproduction.md) for private pytest export and comparison against a baseline model.
