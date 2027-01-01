# Milestones and acceptance criteria

| Phase | State | Acceptance gate |
| --- | --- | --- |
| 0 · Foundation | Complete for initial scope | Local Git, locked CPU setup, reproducible checks, focused review and decision record. |
| 1 · Synthetic | Initial milestone complete | Compare zero, one and two cues including an unused copy and reversal across trained and known models. Verify effects, costs and reproducible JSON. |
| 1 · Broader controls | Implemented | Add nuisance, rare and weak cues, partial redundancy, complementary and XOR controls. Verify known effects, matched edits, seed uncertainty and additional model families. |
| 2 · Discovery | SMS association and independent text error discovery implemented | Extract interpretable text candidates. Validate support, effect sizes, multiple testing and ranking on independent splits including nulls. |
| 3 · Text edits | Budgeted paired text scanner implemented, punctuation pilot reviewed | Preserve provenance, reject invalid edits and estimate validity using matched controls and sampled human review. |
| 4 · Search | Staged and uniform budgets compared on synthetic seeds and red/white wine transfer | Compare random, exhaustive and adaptive recovery at equal budgets. Measure precision, recall, false discoveries, time and peak memory. |
| 5 · Real evaluation | SMS, YouTube, cross-domain sentiment and chronological bike pilots complete, ISOT optional | Verify licenses, start with 20 Newsgroups, then ISOT and reviews. Compare traditional and transformer models on held-out shifts and groups. |
| 6 · Verification and mitigation | Confounding checks, paired decision changes and mitigation stress tests | Paired uncertainty, independent replication, ablations and before/after transfer results including failures. |
| 7 · Developer tools | Group deletion checks, source-only baselines and matched ranking, integer target reconstruction, overlap screening, grouped and class-level regression checks, error discovery from labeled logs, multiclass text scan, private review, JSONL exchange, paired API, CSV CLI, reports, pytest export and baseline comparison | Reviewed findings produce repeatable pytest checks, version comparisons, reports and documented CLI exit codes. |
| 8 · Release preparation | QuietBias selected, release pending | Audited licenses, GitHub and PyPI name checks, reproducible demo, complete documentation and explicit release approval. |

Compared gap, support and unlabeled reference coverage on a fixed feature pool, including a cross-channel test and label diagnostics. Checked length and topic proxies on separate SMS blocks. Evaluated fixed policies on the separately published Indian SMS corpus after overlap screening. Ran local labeling budgets and style controls. Stress-tested missing message types with matched class counts and reweighting. Next, freeze a policy and class-specific error limits before testing on a fresh sender- or time-separated sample with known provenance. Keep ranking choices separate from final verification.

Consider multimodal work only after text evaluation matures.
