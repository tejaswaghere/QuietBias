# When local training misses a message type

The [previous experiment](india.md) found 8.40% balanced error with 100 mixed local examples per model. That average depended on how the local labels were sampled. **Matching the class counts reproduced much of the degradation even when all message types were eligible.** This is an exploratory stress test on reused data.

[First experiment](group-shift-v1.json) · [Weighting follow-up](reweight-v1.json) · [Decision note](../decisions/009-groups.md)

## Matched comparisons

Start with the same 1,920 Indian SMS representatives and 1,322 YouTube comments. Each run scores all 1,293 legitimate and 627 spam messages out of fold. Balanced error gives equal weight to the two class error rates. The unchanged source model scores 19.89%. Every adapted fit combines the source with 100 local examples from its training fold. Word TF-IDF and logistic regression are refitted each time.

- **Mixed** draws uniformly without replacement from the training fold. The archived error counts matched for all ten seeds.
- **Excluded** scores each message with a model whose local sample omits that message's type. For instance, digit-containing messages receive a model trained locally on messages without digits, and vice versa. Source examples are unrestricted.
- **Matched** restores eligibility for all local types while drawing the same number of spam and legitimate examples as excluded. A matching sample may still omit the target type. Class counts come from training only.
- **Reweighted** uses the same excluded examples. Each local class receives total weight 50 when both occur. Otherwise unit weights are retained. Source weights remain one. This changes the logistic loss, leaving vocabulary and IDF unchanged. This follow-up was designed after seeing the first results.

Mean balanced error in percent with the range across ten seeds in parentheses. Each row uses separate group-specific fits, not one production model.

| Partition | Mixed | Excluded | Matched | Reweighted |
| --- | ---: | ---: | ---: | ---: |
| Digit present or absent | 8.40 (7.87–9.33) | 26.25 (24.01–28.07) | 27.59 (25.53–30.14) | 14.00 (12.44–15.04) |
| Link marker present or absent | 8.40 (7.87–9.33) | 16.08 (15.89–16.35) | 16.36 (15.99–16.77) | 15.85 (15.65–16.35) |
| Length band | 8.40 (7.87–9.33) | 20.67 (18.30–23.07) | 19.27 (14.91–22.60) | 10.22 (9.30–11.22) |

## What failed?

- **Digits.** The digit group contained 574 spam and 184 legitimate messages. Its excluded training draws averaged 4.76 spam examples out of 100. Excluding this group caused an average of 229.2 missed spam messages in that group. Matching training class counts produced 243.7 misses there. These results do not isolate a learned rule about digits.
- **Links.** All 145 messages containing http://, https:// or www. were labeled spam. When predicting messages without these markers, every one of 50 excluded local draws contained only spam. Reweighting cannot supply missing legitimate examples. There is no basis for estimating false positives on legitimate messages containing links in this collection.
- **Length.** The 20–39 word band contained 512 of 627 spam messages. Its excluded draws averaged 9.7 spam examples. Weighting reduced average misses over all bands from 191.2 to 54.0 but raised false positives from 140.3 to 153.0. The other bands are 0–9, 10–19 and at least 40 words.

## Reproducibility and scope

Use the [India setup](india.md#reproduce). Run from the project root with one BLAS and OpenMP thread.

```sh
uv run --locked python -m benchmarks.group_shift
uv run --locked python -m benchmarks.reweight
```

Compare artifacts/group-shift.json and artifacts/reweight.json with the versioned files excluding seconds. The [first driver](../../benchmarks/group_shift.py) used 851 calls and 136,320 scored rows. The [follow-up](../../benchmarks/reweight.py) added 400 calls and 57,600 rows. Ten repeated five-fold stratified partitions use seeds 925–934. Mixed draws reuse the earlier seeds. Excluded draws use [seed, fold, partition index, sorted group index, 945]. Matched draws append 1. Counts can be fractional when averaged. The same rows recur across seeds, so ranges measure split variability only. None of these splits measures performance on future senders.

[Check groups in CI](../diagnostics.md#check-each-group)
