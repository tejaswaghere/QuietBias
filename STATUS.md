# Status | 2026-12-29

Completed the punctuation pilot, trained-model search comparison, independent replication, local pytest export and ISOT input checker. See [results](docs/results/review-and-transfer.md), [prior experiments](docs/results/controls-and-text.md), [roadmap](ROADMAP.md) and [run commands](README.md).

The private review contains 18 accepted, 2 unsure, 0 rejected and 0 pending. It was validated without modifying the file. Exclude unsure pairs. No classifier changed any accepted label. Only one example was spam and every classifier missed it. The overlap advantage for logistic regression reversed in the replication. Maintain sensitivity as a simple comparator.

Local Python 3.12.10 and uv on D, CPU only. 57 unit/integration tests plus a separate private generated pytest replay passed. Ruff checks passed. Initial synthetic, punctuation and both transfer artifacts reproduced excluding timings. Earlier controls, SMS and search runs were verified at the previous milestone. Local Git main. No remote, publication or hosted CI run.

The [YouTube pilot](docs/results/youtube.md) uses public data and independently trained classifiers. It reproduces decisions and counts. ISOT is optional. Recreating the previous MuRIL experiment would require its original split and model. Use the README preflight before inference. Confirm label mapping and exact title/body preprocessing, then obtain the original trusted checkpoint and tokenizer or equivalent local predictor. Do not treat a new split as the original. No actual ISOT results yet.

Other open items include permutation stability, more diverse reviewed samples, broader data licensing, and a distinct release name. The PyPI name shortcut is already used. No public release is authorized.
