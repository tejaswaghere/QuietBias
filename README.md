# QuietBias

[![Checks](https://github.com/tejaswaghere/QuietBias/actions/workflows/check.yml/badge.svg)](https://github.com/tejaswaghere/QuietBias/actions/workflows/check.yml)
[![Python 3.12](https://img.shields.io/badge/python-3.12-3776ab)](pyproject.toml)
[![License MIT](https://img.shields.io/badge/license-MIT-26876a)](LICENSE)

**Your model is accurate. Is it accurate for the right reasons?**

QuietBias tests how a classifier responds when two cues change together. Scan text with a binary or multiclass model, supply labels from an external service, or audit four sets of binary probabilities. See which decisions change only when both cues are edited.

## Why test pairs?

A logistic classifier trained with two copies of an unreliable metadata field scored 97.1% on held-out synthetic data. Each copy looked harmless when we counted label flips in isolation.

| Edit | Label flips out of 1,000 | Mean absolute change in class-1 probability |
| --- | ---: | ---: |
| Mask A | 0 | 10.68 percentage points |
| Mask B | 0 | 10.68 percentage points |
| Mask both | **263** | **33.78 percentage points** |

Each remaining copy kept the classifier on the same side of its decision boundary. Its raw score was still additive. Masking creates inputs outside the training distribution, so this is a sensitivity experiment. [Five-seed analysis](docs/results/initial.md) · [Raw results](docs/results/initial.json)

## Try it in a minute

Install [uv](https://docs.astral.sh/uv/) and use Python 3.12. Run from a clone of this repository. QuietBias is a research preview available from source.

```sh
git clone https://github.com/tejaswaghere/QuietBias.git
cd QuietBias
uv sync --locked
uv run --locked quietbias demo
```

The demo trains one CPU-only logistic classifier locally. It uses seed 0 and reproduces **52 joint-only flips out of 200 examples** from the [recorded experiment](docs/results/initial.json). No external dataset, GPU or API key is needed.

## Find feature pairs under a prediction budget

Run `uv run --locked python examples/budget.py` to screen numeric pairs and refine a shortlist. The [guide](docs/budget.md) explains how to cap prediction rows. On [simulated forest models](docs/results/budget.md), staging used 70% fewer rows than full discovery. Uniform sampling did better when an interaction was rare. The [wine study](docs/results/wine.md) shows how a ranking can fail on a new population.

## Check whether inputs reveal the answer

In the [hourly rental study](docs/results/bike.md), two columns summed to the target. A classifier with those columns scored 99.26% on the next calendar year. Replacing the unavailable values with training medians reduced accuracy to 51.42%. Check for [exact copies, sums and differences](docs/totals.md) without fitting a model.

```sh
uv run --locked quietbias totals examples/counts-dev.csv examples/counts-check.csv --target orders --minimum 4
```

## Could the dataset source explain a high score?

Run `uv run --locked quietbias sources examples/sources-train.csv examples/sources-test.csv` to compare a source-only baseline with model ranking within each collection. The [example](docs/sources.md) scores 0.833 AUC overall and 0.500 within collections. Add `--threshold 0.5` for a model that predicts positive at 0.5 or above to check whether misses or false alarms concentrate in one group.

## Check for overlap before evaluation

Run `uv run --locked quietbias overlap examples/reference.jsonl examples/evaluation.jsonl` to find repeated messages and templates without model access. See the [overlap guide](docs/overlap.md) and the [Indian SMS transfer study](docs/results/india.md). One model that worked well on UCI messages missed 621 of 627 spam messages on this sample.

## Find where a classifier fails

Have labeled predictions but no suspected cue? Run `uv run --locked python examples/discover.py`. The [discovery guide](docs/discover.md) shows how to search one log for high-error groups and verify them on another without model access. The [cross-source study](docs/results/slices.md) documents how often findings failed to transfer. When too few examples remain on another source, see the [ranking comparison](docs/results/coverage.md) for support and unlabeled coverage options.

## Check a finding and compare fixes

Use [adjust and compare](docs/diagnostics.md) to check how much of an error gap remains after accounting for class mix and length, then count new mistakes separately from fixes. The [SMS study](docs/results/confounding.md) found that deleting two words fixed 103 mistakes while introducing 17 missed spam messages.

```sh
uv run --locked quietbias compare examples/decisions.jsonl --minimum 4 --max-broken 0.25
```

For multiple channels or environments, [compare decisions by group](docs/diagnostics.md#check-each-group). In the [training coverage experiment](docs/results/group-shift.md), every link-marked SMS was labeled spam. A group check exposes the missing legitimate examples.

## Scan text with your own model

Run `uv run --locked python examples/text_scan.py` for an offline three-class ticket router. With your own fitted classifier and documents, start with

```python
from quietbias import plan_text

plan = plan_text(documents, min_support=10)
print(len(plan.requests))  # unique strings before any inference
report = plan.run(model.predict_proba, max_rows=5000)
print(report.to_markdown())
```

For labels alone use `plan.run(model.predict, output="labels")`. The [text guide](docs/text.md) covers custom edits, JSONL exchange, skipped cases and private review. [Experiments on reviews and YouTube](docs/results/text-scan.md) show where pairs add information and where they found nothing.

## Audit binary predictions

Export one row per example. Use the same positive class throughout. The [example CSV](examples/paired.csv) contains hand-written probabilities.

```csv
id,original,a,b,both,label
joint-only,0.90,0.70,0.65,0.30,1
cancellation,0.20,0.80,0.75,0.20,0
```

The first prediction changes only when both edits apply. In the second row, each edit flips the label and combining them restores it. QuietBias counts these patterns separately.

```sh
uv run quietbias audit examples/paired.csv
uv run quietbias audit examples/paired.csv --format json --output report.json
```

IDs must be unique. The four probability columns are required. The optional binary label enables accuracy and macro-F1. Reports contain aggregate metrics and omit IDs. Output files are created exclusively to avoid overwriting earlier results.

### Use Python

```python
from quietbias import audit

report = audit(
    original=[0.90, 0.20],
    a=[0.70, 0.80],
    b=[0.65, 0.75],
    both=[0.30, 0.20],
    labels=[1, 0],
)
print(report.joint_only_flips)  # 1
print(report.cancellation_flips)  # 1
```

For live predictions, [run the scikit-learn example](examples/live.py) with `uv run python examples/live.py`. Pass a function that returns one positive-class probability per input to `audit_model`. Keep inputs aligned across all four conditions.

### Find pairs to investigate

Run `uv run python examples/rank.py` to see a [known interaction](examples/rank.py) recovered from four numeric features. For your own fitted classifier, call `rank_pairs(predict, x, columns=[0, 1, 2, 3], repeats=5, max_calls=51)`. The function scores every requested pair and reports variation across shuffles. See the [cost and interpretation guide](docs/audit.md#ranking-numeric-pairs).

### Check regressions in CI

```sh
uv run quietbias audit examples/paired.csv --minimum 4 --max-joint-only 0.25
```

This illustrates an inclusive limit on a toy fixture. Choose thresholds on development data and freeze them before evaluating a new model.

| Exit | Meaning |
| --- | --- |
| 0 | Report generated and supplied limits satisfied |
| 1 | Joint-only rate or any edit's flip rate exceeded its limit |
| 2 | Invalid input, insufficient examples or report write error |

[Audit reference](docs/audit.md) · [Reproduce the experiments](docs/reproduction.md) · [Contributing](CONTRIBUTING.md)

## Evidence and limits

- [Shuffle stability](docs/results/stability.md) shows why rankings can change while measured effects remain similar.
- [Search on trained models](docs/results/review-and-transfer.md) found that a promising pair-ranking advantage reversed on new seeds. We include the unsuccessful replication.
- [Unseen-video spam detection](docs/results/youtube.md) tested real text across five video groups. Two comments flipped only after both edits. Whether the edits preserved meaning remains open.
- [Controlled metadata and XOR](docs/results/controls-and-text.md) show why association, model sensitivity and undesirable behavior need different evidence.

QuietBias cannot determine whether an edit preserves the true label. Validate changes for your task, check matched controls and evaluate on independent data before calling a dependency a shortcut.

[Research review](docs/research/related_work.md) · [Roadmap](ROADMAP.md) · [MIT license](LICENSE) · [Dataset credits](docs/research/data.md)
