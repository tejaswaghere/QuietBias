# Can we verify more error patterns after a source change?

[Ranking decision](../decisions/006-coverage.md) · [Original study](slices.md) · [Replay and simulations](coverage-v1.json) · [Cross-channel results](cross-channel-v2.json)

## Matched comparison

The same fitted word TF-IDF logistic classifiers, saved decisions in memory and top five pairs per run were shared across strategies. Single-cue proposals also consume five slots per run and enter the same Holm family. Each method uses the same pool of up to 100 discovery features. A pair is testable when at least ten verification rows occur in each of both, A alone, B alone and neither. Positive means the error fraction with both cues exceeds the largest other cell's error fraction. Each table entry counts shortlist slots, including repeats across runs.

| Ranking | Earlier sources testable / 40 | Positive | SMS testable / 25 | Positive | SMS within-run Holm ≤ .05 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gap | 14 | 7 | 7 | 5 | 0 |
| Support | 36 | 14 | 19 | 13 | 2 |
| Coverage | 24 | 12 | 20 | 10 | 1 |

On the three review and five video rotations the unlabeled reference was the training text, excluding discovery and verification. Gap matched every archived report exactly. The support rule tied or improved testable counts in every rotation (3–5 per rotation versus 0–5 for gap). No pair passed within-run Holm. Median range of true class-1 proportions across the four cells for positive pairs was 49.2, 23.9 and 26.0 percentage points respectively. These reused rotations are exploratory. The deterministic replay used 16 prediction calls and 9,176 scored rows shared by all methods.

## YouTube to SMS

For each of five videos in sorted order train on the other four and discover on that video. Use the [same text and author exclusions](slices.md). Keep strategies fixed before checking SMS. Shuffle the deduplicated [UCI SMS corpus](../research/data.md) with seed 918. Exclude all normalized matches to YouTube and all 20 punctuation review examples. Take the first 5,000 unique remaining bodies as five disjoint blocks. In each block use 500 messages as a text-only reference and the next 500 as verification. The SMS data has been used previously in other experiments. The task definition and prevalence can differ across channels.

The models made 615 errors on 2,500 SMS messages (75.4% accuracy). Discovery and verification used ten calls and 4,095 scored rows. No calls were made for reference texts. Support produced 3–5 testable pairs per rotation, coverage 3–5 and gap 0–3. The one-slot aggregate advantage of coverage over support gives little reason to prefer one universally.

**Two distinct leads** passed within-run checks. The [initial aggregate](cross-channel-v1.json) preceded this descriptive breakdown by ground-truth label. Both words can occur anywhere in a message.

| Words | Errors with both | Other three error counts in order A only, B only, neither | False positives with both | False positive gap |
| --- | ---: | --- | ---: | ---: |
| the + i | 17/37 | 9/52, 35/160, 59/251 | 17/37 | +25.1 points |
| to + you | 32/64 | 26/92, 20/83, 41/261 | 24/50 | +23.8 points |

The first appeared under support (adjusted p=.0384). The second appeared under support (.0430) and coverage (.0383) on the same messages. Neither survives an extra Bonferroni correction over 15 method and video combinations. There were no spam examples with both words for the first pair. For the second, 8/14 spam messages were missed, a 4.8 point gap. These are post hoc diagnostics. Message length, topic and other differences could explain the concentration. Do not remove common words on this evidence. The strategies share test rows and the training sets overlap across rotations, so the shortlist slots cannot be treated as independent trials.

## Reference quality stress test

Thirty paired seeds 0–29, generator streams [917, seed, part] with 500 rows per split and 12 independent binary cues of prevalence .30 before shifts. The single true class is fixed. Error probabilities for the target pair are .75 with both, .02 with only one and .28 with neither. Discovery (part 0) also always fails if at least two of four distractors appear. Those four cues vanish from verification (part 1) and the representative reference (part 2). The misleading reference (part 3) retains distractors and lacks both target cues. No inference calls. The same discovery and verification rows are used in both scenarios.

| Ranking | Target passed with representative reference | Target passed with misleading reference |
| --- | ---: | ---: |
| Gap | 11/30 | 11/30 |
| Support | 7/30 | 7/30 |
| Coverage | 29/30 | 0/30 |

Exact marginal 95% binomial intervals for 11, 7, 29 and 0 successes are 19.9–56.1%, 9.9–42.3%, 82.8–99.9% and 0–11.6%. These describe this generator only. A misleading sample can demote the true pair out of all five slots. Requiring support alone also sacrificed detection despite improving testability.

## Reproduce

Prepare the [review and YouTube archives](text-scan.md#reproduction) and save the [UCI SMS archive](https://archive.ics.uci.edu/static/public/228/sms+spam+collection.zip) at data/sms.zip. Digests are verified locally. The review sample is reconstructed from its seed without reading or changing the private verdicts.

```sh
uv run --locked python -m benchmarks.coverage
uv run --locked python -m benchmarks.cross_channel
```

Compare artifacts/coverage.json and artifacts/cross-channel.json with the linked versions excluding seconds. The v2 cross-channel report adds followup counts only.
