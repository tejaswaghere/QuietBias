# 012 - Measure source predictability and ranking separately

Fit one prevalence per collection on training rows. The independent evaluation set determines support and metrics only. A new collection receives the training prior, so an entirely unseen population gives a constant baseline. Report fallback coverage.

Use the probability interpretation of [ROC AUC](https://pubmed.ncbi.nlm.nih.gov/7063747/). For each source with both labels, multiply its AUC by its count of positive rows times its count of negative rows. Divide the sum by the total number of these pairs. Ties earn half credit. This answers how well scores order a randomly drawn same-source positive-negative pair. It gives larger mixed sources more influence than small ones. Sources with only one label contribute no eligible pairs.

Keep the source baseline and pooled model AUC visible. Conditional ranking alone can discard most of the population. A gap can reflect case mix or legitimate prevalence differences. Neither the baseline nor conditioning establishes reliance or a task violation. Check source-specific error rates at the operating threshold separately. Group IDs prevent declared split overlap but correlated rows still affect uncertainty. Keep this first report descriptive. See the [worked control](../sources.md).

## Repeated observations

Extend the same pair weighting to cells defined jointly by source and group. A large cell can dominate this conditional estimate. Sorting each cell and counting lower-scoring negatives and tied negatives avoids materializing all pairs. Check the optimized count against direct enumeration with ties across five fixed seeds. For threshold decisions, subtract a group's errors and row count from the class totals to obtain its deletion estimate without rescoring. Report the extremes across all eligible deletions. The [six-row control](../sources.md#do-repeated-observations-dominate-the-result) illustrates complete concentration. Every observation is retained in the main report. No held-out rows guide threshold selection.
