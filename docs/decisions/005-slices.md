# 005 · Search for error concentrations before proposing edits

[Slice Finder](https://arxiv.org/abs/1807.06068) and [SliceLine](https://sliceline.readthedocs.io/) establish prior work on finding high-error groups. We use a restricted text feature family and hold out an independent log. No novelty or speed claim.

Use case-folded word unigrams and bigrams, simple field values and the existing length, uppercase, digit and punctuation flags. Rank by the smaller of present and absent counts, resolving ties lexically. This label-blind cap controls quadratic pair search and can miss rare cues. Tokenization can perform poorly for scripts without whitespace. No model queries or editing are required.

Keep positive gaps in decreasing order, breaking ties by cue names. Reserve separate slots for singles and pairs. A pair must exceed every other cell, which prevents a strong single alone from justifying a pair in the population. This also misses patterns where both and neither have equally high error. It does not estimate an interaction coefficient.

For each frozen candidate use the maximum of the one-sided Fisher exact p-values comparing the target to each other cell. Under the composite null at least one comparison is null, so rejecting only when all comparisons pass is conservative. Then use [Holm's step-down procedure](https://www.jstor.org/stable/4615733) across all frozen candidates, counting unsupported checks as p=1 while displaying them as missing. Overlapping candidates are allowed. The tests assume independent observations and valid within-comparison sampling. They cannot repair leakage, repeated holdout use or clustered errors.

The key engineering distinction is that discovery needs only logs and can locate failures even when safe edits are unknown. It cannot establish reliance on the detected words. Keep the interpretation separate from [paired perturbations](004-text.md).
