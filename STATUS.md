# QuietBias status | 2026-12-29

[Coverage ranking and label diagnostics](docs/results/coverage.md) are available locally. Support ranking made 36/40 earlier pairs testable versus 14/40 for gap. On SMS, support and coverage made 19/25 and 20/25 pairs testable. Two distinct leads failed correction across runs. All 140 tests passed locally and both new studies reproduced excluding timings. A misleading reference lost every planted target. The default remains gap.

[Error discovery](docs/discover.md) now screens labeled prediction logs and checks single cues and pairs on an independent sample. The [transfer study](docs/results/slices.md) recovered the planted pair in 30/30 runs, with no passing findings in 30 null runs. No pair passed across the eight natural source rotations. Low joint support is the main limitation. Local work only.

The [text scanner](docs/text.md) supports multiclass and hard-label models, inference budgets and local JSONL exchange. The [study](docs/results/text-scan.md) reproduced the two YouTube cases, found 487 joint-only flips for planted fields versus seven for noise and found none on supported natural sentiment pairs. Both new artifacts and the synthetic baseline reproduced excluding timings. 120 tests passed locally.

Added the public paired audit API, CSV command, Markdown and JSON reports, an offline demo and CI limits. Run `uv run quietbias demo` or see the [audit guide](docs/audit.md). GitHub Actions passed on Windows and Linux for the paired CLI. The [stability study](docs/results/stability.md) reproduced on a second run. Use `uv run python examples/rank.py` for a budgeted numeric pair audit.

Completed the punctuation pilot, trained-model search comparison, independent replication, local pytest export and ISOT input checker. See [results](docs/results/review-and-transfer.md), [prior experiments](docs/results/controls-and-text.md), [roadmap](ROADMAP.md) and [run commands](README.md).

The private review contains 18 accepted, 2 unsure, 0 rejected and 0 pending. It was validated without modifying the file. Exclude unsure pairs. No classifier changed any accepted label. Only one example was spam and every classifier missed it. The overlap advantage for logistic regression reversed in the replication. Maintain sensitivity as a simple comparator.

Local Python 3.12.10 and uv on D, CPU only. At the previous milestone 88 unit/integration tests plus a separate private generated pytest replay passed. Ruff checks passed. Initial synthetic, punctuation and both transfer artifacts reproduced excluding timings. Earlier controls, SMS and search runs were verified at the previous milestone. The GitHub repository is tejaswaghere/QuietBias. The source code uses the MIT license.

The [YouTube pilot](docs/results/youtube.md) uses public data and independently trained classifiers. It reproduces decisions and counts. ISOT is optional. Recreating the previous MuRIL experiment would require its original split and model. Use the README preflight before inference. Confirm label mapping and exact title/body preprocessing, then obtain the original trusted checkpoint and tokenizer or equivalent local predictor. Do not treat a new split as the original. No actual ISOT results yet.

QuietBias uses the quietbias distribution and import name. Use QUIETBIAS_REVIEW for the private replay. The local checkout remains at D:\Shortcut. Other open items include stability on real datasets, more diverse reviewed samples and broader data licensing. No PyPI publication is authorized.
