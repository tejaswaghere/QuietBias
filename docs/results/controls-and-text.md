# Follow-up experiments | 2026-12-29

Run the commands in the [README](../../README.md) with the locked environment. Each reported interval uses the percentile bootstrap over seed-level statistics (5,000 draws, seed 42). These intervals describe variability under the specified generator or repeated splitting. Five overlapping SMS splits cannot quantify uncertainty over new populations. No thresholds were optimized on the evaluation labels.

## When single and joint edits disagree

[Controls](controls-v1.json) · [Experiment](../../benchmarks/controls.py) · [Generator](../../src/quietbias/controls.py)

Ten independent seeds 0–9 with streams spawned from [100, seed]. Each has 2,000 training and 500 independent evaluation rows. Four models per case include a fixed score, logistic regression, a 32-tree forest and 30-stage boosting. All target edits reverse signs on A, B or both. Subtract flips on the same rows for a corresponding nuisance sign edit and divide by 500. Nuisance columns match presence and edit count, without matching label association. Per-seed JSON also reports raw flips among affected rows, unconditional probability changes and mean absolute four-way contrasts. Empty affected sets have null rates.

| Case | Observation over 5,000 test rows |
| --- | --- |
| Partial copies | With 80% copy probability and otherwise independent noisy label evidence, logistic excess flips were 27.10% for A, 27.22% for B and 98.24% for both (95% seed interval 98.00–98.50%). Joint reversal reduced accuracy from 95.92% to 4.84%. |
| Rare | The fixed model flipped on 246 of 246 active rows, only 4.92% overall. |
| Weak | At 58% agreement the fixed model followed A, yet logistic labels were unchanged under reversal. |
| Complementary | A and B fire on mutually exclusive rows. Reversing both flipped every fixed prediction, with zero score interaction. |
| XOR | For C − 3AB, reversing either sign flipped every fixed prediction. Reversing both flipped none. The absolute score contrast is 12. The forest followed parity, while logistic accuracy stayed at 74.6% under a single sign shift. |
| Null | Independent nuisance signs produced zero fixed-model effects. |

Each condition uses one batch. 240 evaluations of seven batches give 1,680 inference calls and 840,000 scored rows. Runtime about 5.04 s. The reversal for XOR changes A alone. Weak, rare and null also reverse A. Complement and partial reverse both. The complementary example models coverage across different rows, not an AND gate.

## Can we recover planted pairs cheaply?

[Pilot](search-v1.json) · [Comparison](search-v2.json) · [Latest run](search-v3.json) · [Driver](../../benchmarks/search.py)

The pilot used seeds 0–29, then seeds 30–59 added overlap and diversity baselines and shared XOR. The current driver uses fresh seeds 60–89 and adds a dormant gate. Earlier files are historical snapshots. All counts below come from the current driver.

Each run uses 256 rows, 12 shuffled candidate columns, two planted pairs, two unused copies of the label, a content variable and a context switch outside the candidate set. Each row selects one mechanism. The fixed scores make truth auditable. The exhaustive reference checks that exactly the two planted pairs have nonzero mean absolute **label contrast** on these probes. This is a decision effect, including linear threshold crossings. Search uses the same rows for ranking and contrast, with independently specified ground truth. There is no estimate of transfer to new models.

| Pairs recovered / 60 | Partial | XOR | Shared XOR | Dormant |
| --- | ---: | ---: | ---: | ---: |
| Random | 1 | 1 | 2 | 1 |
| Label association | 0 | 0 | 0 | 0 |
| Positive co-occurrence | 18 | 0 | 0 | 16 |
| Individual probability sensitivity | 23 | 34 | 44 | 1 |
| Always diversify | 38 | 60 | 30 | 0 |
| Diversify after detected contrast | 42 | 60 | 30 | 1 |
| Same-row probability overlap | 60 | 60 | 60 | 1 |
| Exhaustive reference | 60 | 60 | 60 | 60 |

All limited methods use 15 calls (3,840 rows) consisting of baseline, 12 singles and two pair probes. Exhaustive uses 79 calls (20,224 rows). Each call is a batch, without caching. The common singleton pass allows four-term verification, though a ranking-only method could otherwise avoid it. With exactly two true groups and two probes, precision@2 equals recall@2. JSON provides seed intervals and false positives among nonzero contrasts. A degenerate bootstrap at 100% does not guarantee future recovery. Full v3 run took 8.55 s with 3,635,796 peak Python-traced bytes, excluding untraced native memory.

Association ranks the weaker of two absolute class-conditional mean gaps. Sensitivity similarly ranks the weaker mean absolute single probability change. Adaptive diversity deprioritizes already implicated columns. This hurts when groups share a feature. Overlap averages the row-wise minimum of both absolute probability changes. The switch makes this easy because unrelated mechanisms affect disjoint rows. It still requires quadratic pair scoring. Association faces deliberately strong decoys.

In the dormant case four flags start at +1. Only negating both in an active pair adds 3 to the score. Every singleton effect vanishes. Overlap reduces to a randomized tie. Positive co-occurrence benefits from constant flags. This probes unsupported inputs and cannot justify natural-world reliance. No universal advantage or novelty established.

## SMS with synthetic metadata

[Recorded results](sms-v1.json) · [Driver](../../benchmarks/sms.py) · [Data source and terms](../research/data.md)

5,159 normalized unique messages. Each of seeds 0–4 uses stratified train/discovery/replication/test sizes 2,579/774/774/1,032. Exact normalized duplicates are removed before splitting. Near-duplicates, senders and time are uncontrolled. Independent streams add Source (96% agreement), Route (92% copy probability), Color and Zone (independent fair bits). The task requires ignoring all four synthetic fields.

Binary word unigrams, bigrams, simple style thresholds and header values must occur and be absent on at least 15 documents. Test each feature against the binary label with two-sided Fisher tests. Report positive-class risk difference, mutual information in nats and BH and BY adjusted p-values. Families are split-specific. Both values of Source and Route passed BY at .05 on discovery and replication in every seed. Neither noise field passed. Five label permutations yielded no BY discoveries. This small null check cannot establish FDR control. A large association for real message content gives no reason to remove it.

Fit TF-IDF and logistic regression on training rows only, with and without metadata. Predetermined edits swap the two allowed values within each field, preserving the body. All rows are applicable. Header swaps also change lexical features and TF-IDF normalization. In-memory revisions preserve spans and rejection reasons. Reports omit raw text.

| Input | Full accuracy | Full macro-F1 | Flips / 5,160 | Mean absolute Δp |
| --- | ---: | ---: | ---: | ---: |
| Original | 97.91% | .9481 | 0 | .0000 |
| Source | 93.62% | .8172 | 245 | .1177 |
| Route | 96.42% | .9053 | 123 | .0488 |
| Both | 89.32% | .6874 | 485 | .2171 |
| Color and Zone control | 97.89% | .9476 | 5 | .0015 |

Body-only accuracy was 95.43% and macro-F1 .8752 throughout. Removing metadata at training and inference cost 2.48 points on original inputs and recovered 6.10 points on reversal. Invariance follows directly from stripping the envelope. 50 inference batches scored 51,600 rows in the study, with total runtime 5.95 s. Test observations repeat across seeds. These results concern invented metadata. No conclusion follows about natural publisher bias or real spam deployment.
