# Text scan study · v1

## What a pair test adds

On 3,000 held-out reviews with planted metadata, removing two informative fields changed **487 decisions that neither removal changed alone**. Two irrelevant fields also produced seven joint-only flips. A nonzero count alone is weak evidence. In the separate natural sentiment task, no supported formatting pair produced a joint-only flip.

### Controlled source prediction

Use [UCI Sentiment Labelled Sentences](../research/data.md) to predict which of three sites supplied a sentence. Source is a derived target. The headers are artificial. Group the 2,979 distinct bodies after lowercasing, collapsing repeated ! and ? and normalizing whitespace. Use five stratified group folds (seed 611), each with 600 held-out rows. Fit word TF-IDF and logistic regression per fold. Generate independent training and evaluation streams from seed 611 and fold index 0–4. Two fields independently agree with the target with probability 0.92. Two others are uniform noise. Independently omit each field in 10% of training cases. Start every evaluation with all fields present.

| Fields removed | A flips | B flips | Both edited, flips | Joint only |
| --- | ---: | ---: | ---: | ---: |
| Route and queue | 174 | 178 | 561 | 487 |
| Route and color | 174 | 13 | 177 | 7 |
| Route and batch | 174 | 11 | 177 | 5 |
| Queue and color | 178 | 13 | 179 | 3 |
| Queue and batch | 178 | 11 | 182 | 5 |
| Color and batch | 13 | 11 | 20 | 7 |

Each denominator is 3,000. Joint-only counts for route and queue ranged from 79 to 105 per fold. The difference versus color and batch was 16.0 percentage points (95% paired percentile interval 14.70–17.30, resampling normalized body groups 2,000 times with seed 612). This exploratory interval holds out-of-fold predictions fixed. It excludes retraining and new metadata draws. The planted fields are also visible in single-edit counts. Pair testing finds extra affected rows here without establishing a better search strategy.

| Source accuracy | Original | Cycle both informative codes one step |
| --- | ---: | ---: |
| Full input | 97.27% | 10.73% |
| Retrain and serve with body only | 84.33% | 84.33% |

The body-only model had zero flips for every field pair. Removing metadata sacrifices original accuracy and protects against this particular stress test. The rotation is deliberately severe. It does not estimate likely production drift.

Per model across folds the probability scan scored 32,968 strings in 130 calls. A separate hard-label replay used the same budget and agreed on joint-only rows and AB flip counts. Original and rotated accuracy required another 6,000 rows in 10 calls per model. Batch limit 256 for scans.

### Natural sentiment transfer

Train on two sources and hold out the third, excluding matching normalized bodies from training. Preserve raw input spacing and use the supplied binary labels. Each test has 1,000 rows. Compare word features with case-sensitive character 2–4 grams.

| Held out | Word accuracy | Character accuracy | Supported pair | Eligible | Character A / B / AB flips |
| --- | ---: | ---: | --- | ---: | ---: |
| Amazon | 79.5% | 77.6% | Case and punctuation | 19 | 1 / 1 / 1 |
| IMDb | 70.9% | 68.1% | Case and whitespace | 980 | 40 / 6 / 38 |
| Yelp | 77.0% | 77.0% | Case and punctuation | 27 | 2 / 0 / 2 |

Word features produced zero flips. The six other source/pair combinations per model missed the ten-row minimum. All 1,000 IMDb rows had leading or trailing whitespace, compared with none in the other two sources. Only two IMDb rows had internal whitespace changed by normalization after stripping. The observed coverage largely reflects file formatting. Small eligible sets, three domains and unreviewed edits limit generalization. Each model scored 4,096 strings in 18 scan calls plus 3,000 original predictions in three calls. [Aggregate results including macro F1](reviews-v1.json).

### Inference cost on YouTube

Replay the [held-out videos](youtube.md) with three fitted representations per video. Use minimum support one for diagnostic equivalence. The case-sensitive model recovered both joint-only flips among 171 eligible case and punctuation edits. Scoring only eligible examples used 1,980 rows in 15 calls across models versus 23,472 rows in 60 calls in the broader study. This narrower analysis cannot estimate full-test accuracy.

For a matched comparison, test all three formatting pairs on identical eligible rows. A dense reference scored 7,488 strings in 168 calls. Reuse reduced this to 6,504 in 33 calls, **13.14% fewer scored strings**. Batch packing also affects calls. All five flip counts agreed and mean probability contrasts matched within 1e-12. The reference shares edit generation, so this checks scoring and reuse only. [Aggregate results](text-scan-v1.json).

## Reproduction

From the repository root after locked setup, prepare data/youtube.zip as in the [YouTube study](youtube.md). Save the [review archive](https://archive.ics.uci.edu/static/public/331/sentiment+labelled+sentences.zip) unchanged at data/sentences.zip. Both benchmarks verify input digests. Keep data private.

```sh
uv run --locked python -m benchmarks.text_scan
uv run --locked python -m benchmarks.reviews
```

Compare artifacts/text-scan.json and artifacts/reviews.json with the versioned results excluding seconds. No model or threshold was selected using the test scores. [Design decisions](../decisions/004-text.md).
