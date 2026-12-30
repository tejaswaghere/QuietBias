# 009 · Compare decisions within predefined groups

A class-wide check can hide regressions concentrated in one source, language or ticket channel. Use an explicit partition chosen before evaluating the replacement. Each example belongs to exactly one group. Count fixes and breaks on identical rows using the [paired comparison method](007-adjustment.md). Check globally and by group. A class limit also applies within each group. A missing true class blocks a passing result. No error rate is imputed for an empty cell.

Keep counts for observed cells only and use stable integer class indices in public output. Omit names by default. Groups can be small enough to identify people even with names removed. These are operational thresholds, not tests of statistical significance. The individual paired p-values are descriptive and unadjusted for searching across groups.

## Training stress test

Hold out one local type at a time to measure sensitivity to coverage. Keep the external source fixed. Removing a type also changes the proportion of local positives. Redraw a comparison sample with exactly those class counts from the full training fold to separate these effects. That control requires already labeled data and does not simulate a random 100-label acquisition process. Weighting is a follow-up analysis using the same training examples. Freeze the original study and store the follow-up separately.

An overall increase in error during this stress test cannot by itself establish reliance on digits, length or link text. A missing class cannot be repaired by reweighting that class. See [results](../results/group-shift.md).
