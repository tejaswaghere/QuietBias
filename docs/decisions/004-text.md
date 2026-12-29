# 004 · Plan text edits before prediction

A team with a deployed classifier may have access only to its labels and a batch interface. Separate planning from inference so it can check cost, reuse exact strings across pairs and join shuffled outputs. Retain the original row weight and count unsupported pairs explicitly. Require two distinct single edits and an identical joint string in either order. This excludes valid sequential transformations where order matters. Use the paired audit with explicitly prepared variants for those binary cases.

For multiclass decisions, use equality with the original prediction. Total variation reduces to the absolute class-1 difference for binary probabilities. The probability contrast is scale dependent. A decision threshold can create a joint-only flip even with additive raw scores.

Keep raw examples local and opt in to flagged exports. Human review of flagged cases can explain a failure. Estimating semantic validity requires an independently sampled review.

The engineering trade-off is memory for inference cost. Compare against identical eligible cases when measuring savings. Filtering rows changes the question. [Results](../results/text-scan.md) and [workflow](../text.md).
