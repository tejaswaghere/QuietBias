# Human-reviewed SMS edits and pair search on trained classifiers

2026-12-29 · [Reproduction commands](../../README.md) · [Data and license](../research/data.md)

## Punctuation pilot

[Aggregate report](punctuation-v1.json) · [Driver](../../benchmarks/punctuation.py)

One reviewer accepted 18 of 20 proposed edits, marked two unsure and rejected none. Reasons for uncertainty were blank. Both unsure examples were excluded from inference. The review recorded judgments before model evaluation. The sample covered a single repeated run of ! or ? collapsed to one character, with contact filters. Acceptance was 90% (exact binomial 95% interval 68.3–98.8% under an independent sampling assumption). This measures one reviewer's acceptance on a narrow sample. It cannot establish universal semantic equivalence or inter-rater agreement.

The original review sample excluded the five earlier metadata test sets. For this new pilot, all 20 reviews and any punctuation-normalized matches were withheld from training and ordinary testing. The remaining messages were stratified into 4,111 training and 1,028 test examples using seed 907. This reuses a known corpus. Each TF-IDF representation feeds default-regularized logistic regression. Character features use lengths 2–4 with minimum document frequency 2. The normalized model lowercases and collapses repeated ! and ? before vectorization.

| Representation | Ordinary test accuracy | Reviewed flips | Mean absolute spam probability change | Maximum |
| --- | ---: | ---: | ---: | ---: |
| Word | 96.21% | 0/18 | 0 | 0 |
| Character | 97.18% | 0/18 | 0.0634 pp | 0.5566 pp |
| Normalized character | 97.18% | 0/18 | 0 | 0 |

All 18 character probabilities changed by more than 1e-12. A word tokenizer drops these marks and normalization explicitly removes the difference. Each model predicted ham throughout the accepted set, which contained 17 ham and only one spam message. All three missed the spam message. Accuracy on this slice was 94.44% with macro-F1 0.486. Even with an independent-binomial model, zero flips in 18 leaves a two-sided 95% upper bound of 18.53%. The results give little information about spam-specific behavior. Do not pool the three runs as independent reviews. Each model used three inference calls for 1,064 rows.

A separate live pytest replay uses the same accepted pairs for the raw and normalized character models. Its example policy checks zero flips and no increased flip rate, with probability change recorded but unrestricted. It demonstrates the mechanics. It is not an approved deployment threshold.

## Do the synthetic search rankings transfer?

[Initial seeds 0–19](transfer-v1.json) · [Replication seeds 200–219](transfer-replication-v1.json) · [Generator](../../benchmarks/transfer.py) · [Ranking](../../src/quietbias/permutation.py)

The earlier context switch separated the rows influenced by each planted pair. Here two noisy channels both contribute evidence on every row, with weights w and 1−w for w uniform from .15 to .85. Each channel produces two correlated measurements sharing a latent noise term, plus independent noise. Four nuisance variables complete eight candidates. A ninth content feature stays fixed. Each run trains logistic regression and a 32-tree depth-six forest on 2,000 rows. Search uses 384 independent rows. Verification uses another 768, from separate spawned streams.

Joint permutation moves both columns using the same donor row. Within a split all probes share a permutation so single and joint comparisons are aligned. The verification target ranks all 28 pairs by the mean absolute four-term **class-1 probability contrast**. This measures the fitted model on a defined perturbation. It does not designate injected pairs as ground truth, establish illegitimacy, or imply nonlinear score interactions. A single random permutation per split contributes noise.

Each limited method gets 11 discovery calls and 4,224 scored rows. Random, singleton sensitivity, overlap and diversity use one baseline, eight individual probes and two joint probes. Singleton sensitivity ranks by the smaller mean absolute probability change. Overlap ranks by the mean of row-wise minima. Diversity chooses the second pair to avoid sharing columns with the first. The grouped permutation baseline uses one original and ten random joint permutations, retaining the two largest Brier loss increases. This optimizes a different quantity. Exhaustive discovery gets 37 calls and 14,208 rows. Verification uses a further 37 calls and 28,416 rows shared across methods per fit. Each call scores one batch without caching.

Each table cell is the fraction of 40 held-out top-two pair slots recovered across 20 fits. Precision@2 equals recall@2 here.

| Method | Logistic first | Logistic repeat | Forest first | Forest repeat |
| --- | ---: | ---: | ---: | ---: |
| Random | 5% | 7.5% | 2.5% | 5% |
| Grouped permutation loss | 27.5% | 52.5% | 30% | 35% |
| Individual sensitivity | 40% | 72.5% | 52.5% | 55% |
| Probability overlap | 62.5% | 57.5% | 30% | 40% |
| Diverse overlap | 52.5% | 52.5% | 20% | 7.5% |
| Exhaustive discovery | 62.5% | 72.5% | 82.5% | 85% |

Overlap minus sensitivity, paired by seed, was +22.5 points for logistic regression initially and −15 points on replication. Forest differences were −22.5 and −15 points. Replication percentile intervals were [−27.5, −2.5] and [−30, 0] points respectively (5,000 bootstrap samples of seed differences, RNG seed 42). These are exploratory comparisons without family-wide error control.

**The initial logistic gain failed to replicate.** Keep individual sensitivity as a baseline. Exhaustive discovery itself does not perfectly recover a different sample's top pairs. Near-ties matter. On replication, individual sensitivity retained 97.5% of the ideal top-two contrast sum for logistic and 93.0% for forests. The artifact's mass_ratio is this sum divided by the optimal held-out sum, averaged over fits. Future comparisons should vary permutation repeats and quantify ranking stability before proposing a search contribution.
