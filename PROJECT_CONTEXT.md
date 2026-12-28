# QuietBias | project context

Tejas Waghere's speech classifier lost substantial accuracy moving from RAVDESS to CREMA-D. Near-perfect ISOT fake news performance also raised questions about Reuters style. Both motivate testing whether benchmark success survives changes in incidental cues. Neither observation proves a specific mechanism.

**Research question.** Can we recover influential groups missed by individual tests with fewer evaluations than exhaustive search? The envisioned workflow discovers candidates, validates edits, measures reliance, then turns reviewed task violations into repeatable regression tests. Start with binary synthetic and text classifiers. Audio and images are deferred.

Association concerns the dataset. Reliance concerns a fitted model under a specified edit. Calling reliance undesirable requires a task rule and valid label-preserving changes. Copies can be redundant, complementary signals can matter only together, and additive scores can cross a threshold after joint edits. Report the four-condition contrast separately for scores, probabilities and labels. Opposite effects may cancel. Never assume calibrated probabilities.

Separate training, discovery, tuning and final verification. Compare screening recall, random and exhaustive baselines at comparable costs. Test controls and multiple seeds before interpreting generalization, mitigation or novelty. See [UNMASK](https://arxiv.org/html/2608.09209v1), [grouped importance](https://arxiv.org/abs/2104.11688), [Alteron](https://github.com/shazzad5709/alteron) and the [review](docs/research/related_work.md).
