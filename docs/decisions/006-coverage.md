# 006 · Choose a shortlist before checking the destination log

The [first discovery study](../results/slices.md) often lacked ten observations in each verification cell. Preserve the [existing feature cap and verification tests](005-slices.md) and compare three fixed rules on identical candidates. Each requires positive discovery gap and minimum discovery counts in every cell. Keep up to five singles and five pairs by default.

- **Gap** orders by decreasing error gap. This remains the default for compatibility.
- **Support** orders by decreasing size of the smallest discovery cell. This can displace rare failures.
- **Coverage** puts candidates meeting the same minimum in every cell of a separate unlabeled reference sample first. It fills remaining slots from the rest. Reference sample size matters because the rule uses counts. Inspect coverage_counts to identify fallbacks.

Break ties in both new rules by larger discovery gap, then lexical cue order. Do not train, tune or select a shortlist using the verification sample. Reject normalized duplicates within and across all supplied samples. One extra text index costs memory and tokenization time with zero model calls. Keep reference words out of public reports. The reference can only reorder the discovery shortlist candidates. It cannot recover a cue missing from discovery.

The [transfer study](../results/coverage.md) illustrates why optimizing the number of testable groups and optimizing detection are different objectives. An unrepresentative reference can prioritize failures unique to the wrong source. Choose the policy using development data. Verify once on independent logs and reserve new data for any proposed fix.
