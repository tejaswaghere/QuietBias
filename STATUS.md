# QuietBias status | 2027-01-01

[Repeated observations](docs/sources.md#do-repeated-observations-dominate-the-result) now report class error concentration, group deletion ranges and ROC AUC within source and group. Direct enumeration agreed across five seeds. All 242 tests passed locally and the initial synthetic benchmark reproduced excluding timings.

[Source diagnostics](docs/sources.md) compare training prevalence by source with pooled and within-source ranking on disjoint groups. The synthetic example shows how collection differences inflate apparent ranking. All 230 tests passed locally and the initial synthetic benchmark reproduced excluding timings.

[Wine transfer](docs/results/wine.md) checked numeric pair rankings on separate samples. After holding both sulfur columns fixed, staged recall was 88.75% on the same type and 32.50% on the opposite type. The validation callback blocks invalid batches. Both runs are exploratory.

[Budgeted numeric screening](docs/budget.md) now measures all pairs on a subset before refining survivors. In the [fresh-seed experiment](docs/results/budget.md), staged forest recall was 80% versus 77.5% for uniform at comparable row cost. The difference was uncertain and staging missed more rare effects. Both reports reproduced excluding timings.

[Integer target checks](docs/totals.md) now verify exact arithmetic on separate tables. In the [bike study](docs/results/bike.md) an unavailable count pair reproduced the target and produced 806 joint-only flips under median replacement on 2012 hours. The archived results reproduced excluding timings.

[Grouped comparisons](docs/diagnostics.md#check-each-group) now enforce per-group and per-class limits on the same decisions. The [coverage stress test](docs/results/group-shift.md) reproduced the 100-label baseline, found substantial sensitivity to class mix and showed where reweighting fails. Both artifacts reproduced excluding timings.

[External SMS evaluation](docs/results/india.md) found severe missed-spam regressions for the UCI model on the Indian collection. Pooled training with 100 local examples per fit reached 8.40% mean balanced error in exploratory cross-validation. This collection is now used and should not serve as a new final test for these choices. The [overlap checker](docs/overlap.md) and [per-class comparison](docs/diagnostics.md) work on local logs without model calls. All 178 tests passed locally, both CLI checks ran from the built wheel and all three new studies and the original synthetic baseline reproduced excluding timings.

[Adjustment and paired decision checks](docs/diagnostics.md) are available locally. The [SMS follow-up](docs/results/confounding.md) found that the classifier ignored one cue and showed 14 joint-only decision changes for the other pair on legitimate messages. Error gaps weakened and adjusted intervals included zero. Inference-time word removal introduced 17 new missed spam messages. Training with SMS labels reduced total errors on this sample but still missed 110 of 310 positives. No mitigation was applied to a deployed model. Both studies and the synthetic baseline reproduced excluding timings. All 163 local tests passed. The built wheel ran both new commands.

[Coverage ranking and label diagnostics](docs/results/coverage.md) are available locally. Support ranking made 36/40 earlier pairs testable versus 14/40 for gap. On SMS, support and coverage made 19/25 and 20/25 pairs testable. Two distinct leads failed correction across runs. All 140 tests passed locally and both new studies reproduced excluding timings. A misleading reference lost every planted target. The default remains gap.

[Error discovery](docs/discover.md) now screens labeled prediction logs and checks single cues and pairs on an independent sample. The [transfer study](docs/results/slices.md) recovered the planted pair in 30/30 runs, with no passing findings in 30 null runs. No pair passed across the eight natural source rotations. Low joint support is the main limitation. Local work only.

The [text scanner](docs/text.md) supports multiclass and hard-label models, inference budgets and local JSONL exchange. The [study](docs/results/text-scan.md) reproduced the two YouTube cases, found 487 joint-only flips for planted fields versus seven for noise and found none on supported natural sentiment pairs. Both new artifacts and the synthetic baseline reproduced excluding timings. 120 tests passed locally.

Added the public paired audit API, CSV command, Markdown and JSON reports, an offline demo and CI limits. Run `uv run quietbias demo` or see the [audit guide](docs/audit.md). GitHub Actions passed on Windows and Linux for the paired CLI. The [stability study](docs/results/stability.md) reproduced on a second run. Use `uv run python examples/rank.py` for a budgeted numeric pair audit.

Completed the punctuation pilot, trained-model search comparison, independent replication, local pytest export and ISOT input checker. See [results](docs/results/review-and-transfer.md), [prior experiments](docs/results/controls-and-text.md), [roadmap](ROADMAP.md) and [run commands](README.md).

The private review contains 18 accepted, 2 unsure, 0 rejected and 0 pending. It was validated without modifying the file. Exclude unsure pairs. No classifier changed any accepted label. Only one example was spam and every classifier missed it. The overlap advantage for logistic regression reversed in the replication. Maintain sensitivity as a simple comparator.

Local Python 3.12.10 and uv on D, CPU only. At the previous milestone 88 unit/integration tests plus a separate private generated pytest replay passed. Ruff checks passed. Initial synthetic, punctuation and both transfer artifacts reproduced excluding timings. Earlier controls, SMS and search runs were verified at the previous milestone. The GitHub repository is tejaswaghere/QuietBias. The source code uses the MIT license.

The [YouTube pilot](docs/results/youtube.md) uses public data and independently trained classifiers. It reproduces decisions and counts. ISOT is optional. Recreating the previous MuRIL experiment would require its original split and model. Use the README preflight before inference. Confirm label mapping and exact title/body preprocessing, then obtain the original trusted checkpoint and tokenizer or equivalent local predictor. Do not treat a new split as the original. No actual ISOT results yet.

QuietBias uses the quietbias distribution and import name. Use QUIETBIAS_REVIEW for the private replay. The local checkout remains at D:\Shortcut. Other open items include stability on real datasets, more diverse reviewed samples and broader data licensing. No PyPI publication is authorized.
