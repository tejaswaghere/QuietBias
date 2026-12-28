# Data access and review

Almeida, T. and Hidalgo, J. (2011). [SMS Spam Collection](https://doi.org/10.24432/C5CC84). UCI Machine Learning Repository. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Downloaded from UCI on 2026-12-29. Local adaptations include deduplication, synthetic headers, field swaps and proposed punctuation edits. The archive digest is pinned in benchmarks/sms.py. Do not publish message bodies. The shared SMS results contain aggregate statistics and invented field values only. The private punctuation pilot now has [review results](../results/review-and-transfer.md).

20 Newsgroups remains a priority. The [scikit-learn loader](https://github.com/scikit-learn/scikit-learn/blob/main/sklearn/datasets/_twenty_newsgroups.py) establishes availability. Redistribution terms for the bydate corpus remain unresolved. Alberto, T. and Lochter, J. (2015). [YouTube Spam Collection](https://doi.org/10.24432/C58885). UCI Machine Learning Repository. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The YouTube pilot uses local comment text and author names for split filtering, applies case and punctuation edits and records aggregate results only. The archive stays outside Git.

## Human validity review

Run `python -m benchmarks.review` in the environment, then open artifacts/punctuation-review.json locally. Keep the file private. Do not follow links or contact numbers in messages. Each proposed edit collapses one repeated run of question marks or exclamation marks. The sample excludes all five SMS test sets and filters some contact patterns, without guaranteeing anonymity. Its 20 cases are a pilot for this narrow edit.

For each pair decide whether the edited message is plausible and preserves the same spam/ham judgment and communicative intent. Set verdict to accept, reject or unsure. Give a short reason for rejection. A note for uncertainty is optional. Leave pending for unreviewed pairs. Rerun the command to check answers without overwriting them. The model is intentionally absent from this decision. Record disagreements before expanding the edit policy. Use fresh data for a confirmatory study.
