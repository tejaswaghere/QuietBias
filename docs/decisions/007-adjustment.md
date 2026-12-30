# 007 · Check composition, model response and replacement cost separately

A feature in the [discovery tokenizer](../../src/quietbias/discovery.py) may be absent from a classifier's vocabulary. An error gap can also reflect class mix or length. First compare like groups, then probe the actual model. Finally compare candidate models on the same unmodified labeled rows. Each question needs different evidence.

## Common support and direct standardization

Use fixed strata such as true class crossed with length band. The [direct standardization method](https://pmc.ncbi.nlm.nih.gov/articles/PMC7171905/) applies group-specific rates to one shared population. Here every retained stratum must have at least the minimum number of rows in every cue cell. Report the original gap, the unweighted-by-stratum gap after exclusions and the standardized gap. This separates changes from exclusions and changes from reweighting.

For retained stratum s, weight every cell's observed error rate by the stratum's fraction of all retained rows. Sum across strata by cell. Subtract the largest standardized comparison rate from the target rate. A pair uses both, A only, B only and neither. A single uses present and absent. No estimates are imputed where a comparison is missing.

Conditional on observed cell sizes and independent binomial trials, form exact Clopper–Pearson bounds per cell and stratum with tail probability 0.025 divided by the number of retained cell-stratum combinations. Bonferroni gives simultaneous coverage of at least 95% for one frozen analysis. Weight bounds as for rates. Subtract the maximum comparison upper bound from the target lower bound and conversely for the upper endpoint. These intervals can be very wide, particularly for sparse data. They do not account for discovery, fitted strata, repeated analyses, shared senders or retraining. No causal claim follows from adjustment. Grouping by an outcome or a variable created by the prediction can introduce bias.

## Paired model comparison

Use one ground truth per row. A fix changes wrong to right. A break changes right to wrong. A wrong decision that changes to another wrong class counts as neither. Net error change equals (broken − fixed) / total. The two-sided [exact conditional McNemar test](https://doi.org/10.1186/1471-2288-13-91) compares fixed and broken counts against an equal split among discordant rows. With no discordance return p = 1. The test can be conservative. It assumes independent pairs and has no adjustment across reports.

A candidate can fix more messages than it breaks yet be unsuitable if the new errors are costly. Set independent limits for overall change and newly broken rows before evaluation. Review effects by class and deployment population. See [results](../results/confounding.md).
