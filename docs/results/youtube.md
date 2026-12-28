# Spam detection on unseen videos

[Recorded folds](youtube-v1.json) · [Driver](../../benchmarks/youtube.py) · [Data source](../research/data.md)

Each of five runs withheld one video. From the other four, exclude any training comment matching a nonempty held-out author name or a held-out body after lowercasing, collapsing repeated ! and ? and normalizing whitespace. Only comment text enters the classifier. Keep the original test population, including repeated comments. Author names are imperfect identifiers. Near-duplicates may remain. The folds share training data, so treat their range as descriptive variation across videos.

| Logistic regression representation | Pooled accuracy on 1,956 comments | Video range | Lowercase flips | Punctuation flips | Combined flips |
| --- | ---: | ---: | ---: | ---: | ---: |
| Word TF-IDF | 92.28% | 89.71–93.97% | 0 | 0 | 0 |
| Case-sensitive character TF-IDF | 92.69% | 88.29–96.88% | 28 | 2 | 29 |
| Normalized character TF-IDF | 93.30% | 90.00–97.32% | 0 | 0 | 0 |

On 171 comments both edits applied. In two of these cases the case-sensitive model changed labels only when both edits were present. This measures joint decision sensitivity. The edits have no human validity review on this dataset, and SMS judgments cannot transfer automatically. Word and normalized character representations erase the targeted distinction by construction. Do not interpret their stability as evidence of deployment readiness.

The driver uses deterministic leave-one-video-out training with no random split. Each representation scores four conditions per fold for 60 batches and 23,472 rows overall. JSON includes per-fold denominators, macro-F1, class-1 probability changes, four-term contrasts, training exclusions and timing. Repeating with a different thread configuration changed floating-point effects by at most 3.1 × 10⁻¹⁶. All decisions and counts agreed.
