# Do error patterns transfer?

[Driver](../../benchmarks/slices.py) · [Current results](slices-v2.json) · [First pass](slices-v1.json) · [Method](../decisions/005-slices.md)

## Cross-source evaluation

Across eight source rotations, only 14 of 40 shortlisted pairs retained enough examples for verification. Seven had a positive gap. **No pair passed Holm at 0.05.** Of 40 singles, 24 had support, 19 had positive gaps and two passed within a single rotation.

On the Psy video, after discovery on Katy Perry, the word http marked 13 errors in 38 comments versus 36 in 302 others (22.29 percentage points higher, adjusted p = 0.00861). The overlapping bigram http www marked 9/22 versus 40/318 (28.33 points, adjusted p = 0.01351). These are related leads. They could reflect class balance, link conventions or ambiguous labels. Neither survives an additional Bonferroni correction over eight runs. No automatic deletion or deployment recommendation follows.

Use [UCI reviews and YouTube](../research/data.md), with no invented fields. For each source in sorted order, verify on it, discover on the next cyclic source and train on the remaining source(s). Fit a fresh word TF-IDF logistic classifier per run. The deterministic split uses no random seed. Process training, discovery and verification in that order, retaining only the first occurrence of a normalized text or nonempty YouTube author and excluding later repeats. This prioritizes keeping training and discovery independent of later inputs. The first pass prioritized verification during deduplication and also found zero passing pairs. The two analyses share data and are exploratory.

Use up to 100 features, five proposals per order, ten rows minimum in every cell. Measure incorrect decisions divided by cell size against the worst comparison cell. Exact tests and per-run adjustments reflect sampling uncertainty subject to the assumptions in the method. The rotations overlap. Total inference was 16 batch calls scoring 9,176 rows. The scan itself requires zero predictions.

## Positive and negative controls

For seeds 0–29 use independent discovery and verification streams [703, seed, split], 800 rows each, 16 independent binary cues with prevalence 25%, and unique separator tokens. Class is fixed. Error probabilities are 90% for both planted cues, 0% for either alone and 30% for neither. Each planted cue therefore has the same 22.5% marginal error rate present and absent. The null uses 22.5% everywhere. Predictions are simulated with zero model calls.

The search examined all 120 pairs per run. It shortlisted and verified the planted pair in 30/30 trials. The five highest positive single gaps contained both cues in 3/30. Uniformly drawing five pairs without replacement would include the target with probability 5/120. No null run had any passing finding (0/30). Exact two-sided 95% binomial intervals for 30/30 and 0/30 are approximately 88.4–100% and 0–11.6%. These are deliberately strong controls with known truth. The single shortlist costs less computation and the natural study shows much weaker transfer.

## Reproduce

Prepare both archives as in the [text study](text-scan.md#reproduction). Run `uv run --locked python -m benchmarks.slices` from the root. Compare artifacts/slices.json against slices-v2.json excluding seconds. The aggregate files omit cue names and raw documents.
