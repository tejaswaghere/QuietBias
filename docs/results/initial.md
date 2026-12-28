# Redundant metadata can hide reliance from label flips

[Run artifact](initial.json) · [Driver](../../benchmarks/synthetic.py) · [Environment](../../uv.lock)

After [setup](../../README.md), run `.\.venv\Scripts\python.exe -m benchmarks.synthetic artifacts/repeat.json`. Compare records excluding timings. This is a descriptive demonstration, with no model selection, significance test or search claim.

## Design

For seeds 0 through 4, NumPy SeedSequence spawns separate training and evaluation streams. Per split draw independent Bernoulli(0.5) labels, encode their signs as −1 or +1, then independently keep the sign with probability 0.75 for content and 0.96 for metadata, otherwise negate it. Use zero, one or two copies of that same metadata draw. The intended task permits content and declares metadata unstable. Each seed has 2,000 training and 200 held-out rows. Reusing the same rows across scenarios and edits gives paired comparisons. Do not count scenarios as independent evidence.

Fit default-regularized logistic regression (LBFGS, 1,000 iteration limit) and a depth-two decision tree per scenario. The fixed comparator scores content + 3A, omitting A when absent and ignoring B. Its sigmoid is a response scale without a calibration guarantee. Positive scores predict class 1. Tree probabilities are leaf frequencies and no raw margin is reported.

Mask means replace with zero without refitting. Zero never occurs during training, and single masking breaks copy equality. These probes measure functional sensitivity outside observed support. Reversal negates all metadata on held-out rows together while retaining labels, content and copy equality. It is a paired shift, not an additional independent sample.

## Observations

Each condition below covers all 1,000 held-out rows across five fits or fixed evaluations. Every targeted value changes. Accuracy and flip rates pool counts. Macro-F1 is the arithmetic mean across seeds. Δp is the mean absolute change in class 1 probability from the original. JSON also gives signed true-class changes, counts and per-seed results.

| Model with two copies | Condition | Accuracy | Macro-F1 | Flips / 1,000 | Δp |
|---|---|---:|---:|---:|---:|
| Logistic | Original | 97.1% | .9710 | 0 | 0 |
| Logistic | Mask A | 97.1% | .9710 | 0 | .1068 |
| Logistic | Mask B | 97.1% | .9710 | 0 | .1068 |
| Logistic | Mask both | 75.2% | .7510 | 263 | .3378 |
| Logistic | Reverse both | 2.9% | .0289 | 1,000 | .8750 |
| Tree | Original | 97.1% | .9710 | 0 | 0 |
| Tree | Mask A | 79.2% | .7236 | 197 | .1707 |
| Tree | Mask B | 68.4% | .5827 | 301 | .2637 |
| Tree | Mask both | 50.5% | .3354 | 498 | .4344 |
| Tree | Reverse both | 2.9% | .0289 | 1,000 | .8763 |
| Fixed | Original | 97.1% | .9710 | 0 | 0 |
| Fixed | Mask A or both | 75.2% | .7510 | 263 | .3459 |
| Fixed | Mask B | 97.1% | .9710 | 0 | 0 |
| Fixed | Reverse both | 2.9% | .0289 | 1,000 | .8628 |

With content alone all three classifiers reached 75.2% accuracy. With one metadata cue all reached 97.1% and fell to 2.9% under reversal. Masking that single cue flipped 263 logistic predictions, 498 tree predictions and 263 fixed predictions. Sampling agreement independently explains why observed rates differ from nominal probabilities and the preliminary example. Joint logistic flips by seed were 52, 53, 55, 49 and 54 out of 200. Accuracy fell by 219 correct answers because some flips fixed mistakes.

## How to explain this result

For score s = b + wc C + wa A + wb B, the contrast s − s(A masked) − s(B masked) + s(both masked) cancels algebraically. Largest across-seed mean absolute score contrast was below 5 × 10⁻¹⁶. The sigmoid and class threshold are nonlinear. The same contrast averaged about .1241 in absolute probability and .263 on binary labels. One remaining copy held decisions on the same side of zero even as probabilities moved. The evidence supports joint decision sensitivity without a nonlinear score interaction.

The tree chose A in two fits and B in three. A zero follows the lower branch at a zero split, so masking both does not recover a content-only model. Averaging individual effects hides which copy each fit used. The fixed model gives the sharpest control. B has identical label agreement to A but zero effect. Conversely, masking legitimate content in the content-only logistic model flipped 509 predictions. Influence by itself cannot determine legitimacy.

The run used 180 model calls in 180 batches, 36,000 evaluated rows, no caching and 0.397 seconds for generation, fitting and evaluation excluding imports and serialization. The original batch is reused for each comparison. CPU timing is local and includes metric computation. No matched nuisance intervention, confidence intervals, realistic missingness model or independent confirmatory study yet.
