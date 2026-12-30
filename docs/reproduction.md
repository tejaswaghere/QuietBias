# Reproducing QuietBias experiments

See the [wine transfer experiment](results/wine.md#reproduction) for numeric pair rankings across populations.

See the [row-budget experiment](results/budget.md#reproduce) for staged discovery and the rare-signal control.

See the [hourly bike study](results/bike.md#reproduce) for the integer target check and chronological test.

See the [training coverage study](results/group-shift.md#reproducibility-and-scope) for held-out types, matched controls and reweighting.

See the [external SMS study](results/india.md#reproduce) for the Indian collection, adaptation budgets and style controls.

See the [SMS follow-up](results/confounding.md#reproduce) for standardization and paired mitigation experiments.

See the [coverage comparison](results/coverage.md#reproduce) for ranking and transfer to SMS.

See the [error discovery study](results/slices.md#reproduce) for independent log verification.

See the [text scan study](results/text-scan.md#reproduction) for the held-out YouTube replay and review benchmarks.

Run commands from the repository root. Saved reports live in [results](results/). Local reruns write into the ignored artifacts folder.

## Run in VS Code

Open the repository root in VS Code and use a PowerShell terminal. Install Python 3.12 and uv first. These commands keep the cache in the project and require no script activation.

~~~powershell
$env:UV_CACHE_DIR = "$PWD\.cache\uv"
$env:UV_PYTHON_DOWNLOADS = "never"
uv sync --locked --python 3.12
~~~

For offline use after setup, run directly from the environment.

~~~powershell
$env:OMP_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\ruff.exe check .
.\.venv\Scripts\ruff.exe format --check .
.\.venv\Scripts\python.exe -m benchmarks.synthetic
$r = Get-Content -Raw .\artifacts\synthetic.json | ConvertFrom-Json
$r.records[2].models.logistic.effects | Format-List
~~~

The last command shows seed 0 with two copies. Each record holds one seed and scenario. The optional output argument replaces the default JSON path. Use a new filename to preserve previous runs. Select .venv\Scripts\python.exe for the VS Code interpreter. Where local scripts are enabled, dot-sourcing env.ps1 also configures future model caches.

On Linux with uv and Python 3.12 use `UV_CACHE_DIR=.cache/uv uv sync --locked` then `.venv/bin/python -m benchmarks.synthetic`.

See [status](../STATUS.md) for the next case study. No PyPI package has been published.

## Follow-up experiments

Run from the project root after setup. The SMS benchmark requires the UCI archive. On a new machine the conditional download fetches the [attributed SMS corpus](research/data.md).

~~~powershell
.\.venv\Scripts\python.exe -m benchmarks.controls
.\.venv\Scripts\python.exe -m benchmarks.search
if (!(Test-Path data/sms.zip)) {
    New-Item -ItemType Directory -Force data | Out-Null
    Invoke-WebRequest -UseBasicParsing -Uri 'https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip' -OutFile data/sms.zip
}
.\.venv\Scripts\python.exe -m benchmarks.sms
.\.venv\Scripts\python.exe -m quietbias.check artifacts/sms.json --mode body_only --minimum 1000 --max-flip 0 --max-dp 0
.\.venv\Scripts\python.exe -m benchmarks.review
~~~

The example gate checks strict synthetic metadata invariance on every reported seed, with 1,000 required examples per edit. Use --mode full to see a deliberate failure. Exit 0 passes, 1 indicates a threshold violation and 2 reports invalid or insufficient evidence. The gate expects the SMS report schema, including fully applicable edits. It does not verify input provenance. See [review instructions](research/data.md) before editing local verdicts.

## Reviewed edits and trained-model search

The transfer studies generate their own data. The punctuation study and live replay require our private completed review JSON and the original UCI archive. The aggregate reports omit message text. The transfer commands work on a clean checkout. Only run the punctuation and replay commands after completing the private review.

~~~powershell
.\.venv\Scripts\python.exe -m benchmarks.transfer
.\.venv\Scripts\python.exe -m benchmarks.transfer artifacts/replication.json 200
.\.venv\Scripts\python.exe -m benchmarks.punctuation
$env:QUIETBIAS_REVIEW = "artifacts/punctuation-review.json"
if (!(Test-Path artifacts/test_reviewed.py)) {
    .\.venv\Scripts\python.exe -m quietbias.regression $env:QUIETBIAS_REVIEW artifacts/test_reviewed.py --minimum 18 --max-flip 0 --max-dp 1 --max-regression 0
}
.\.venv\Scripts\python.exe -m pytest -q -p benchmarks.fixtures artifacts/test_reviewed.py
~~~

The export refuses to overwrite a file. Its digest pins the accepted pairs. A changed digest requires explicit review before exporting to a new path. The generated test uses the predict_spam and baseline_spam pytest fixtures. Supply callables returning one finite class-1 probability per string in order. The demo compares normalized against ordinary character TF-IDF. A probability strictly above 0.5 predicts class 1. The policy sets an absolute flip limit, a mean absolute probability change limit and an optional increase in flip rate relative to baseline. In this example 1 permits any probability change. This is a demonstration, not a production tolerance.

## Unseen-video benchmark

This independent [YouTube spam study](results/youtube.md) uses the [UCI collection](https://doi.org/10.24432/C58885) without external model weights.

~~~powershell
if (!(Test-Path data/youtube.zip)) {
    New-Item -ItemType Directory -Force data | Out-Null
    Invoke-WebRequest -UseBasicParsing -Uri https://archive.ics.uci.edu/static/public/380/youtube+spam+collection.zip -OutFile data/youtube.zip
}
.\.venv\Scripts\python.exe -m benchmarks.youtube
~~~

## Optional ISOT input checks

With the original local train and test CSVs available, use UTF-8 columns title, text and label. Preserve the original label codes. The following command accepts alternate paths as well.

~~~powershell
.\.venv\Scripts\python.exe -m benchmarks.isot data/isot/train.csv data/isot/test.csv
~~~

Exit 0 means no case- and whitespace-normalized exact article or body overlap. Exit 1 flags overlap for review. Exit 2 flags invalid input. Inspect within-split duplicates too. The checker reports descriptive Fisher tests for a leading (Reuters) credit followed by a dash within the initial dateline. It assumes independent rows, which duplicates can violate. It cannot rule out paraphrases, time leakage or source confounding. No classifier is run. Provide the exact preprocessing and label mapping before evaluating trained weights.
