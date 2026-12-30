# A time split still allowed 99.26% accuracy with unavailable features

We asked whether a Capital Bikeshare hour would reach at least 200 rentals **before the hour began**. The prediction time and threshold are study choices. The [UCI data dictionary](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset) identifies casual and registered as counts of rentals during that hour. They cannot be supplied at prediction time.

[Recorded results](bike-v1.json) · [Driver](../../benchmarks/bike.py) · [Exact check](../totals.md)

## Check the table before the final test

The archive contains 17,379 observed hours. Verify that timestamps are strictly increasing. Keep recorded rows without filling missing hours. The four chronological windows were fixed by calendar boundaries.

| Period | Hours | Purpose |
| --- | ---: | --- |
| January–August 2011 | 5,725 | Fit preprocessing, medians and models |
| September–October 2011 | 1,460 | Search for copies, sums and differences of integer columns |
| November–December 2011 | 1,460 | Verify every discovery match |
| All of 2012 | 8,734 | Score fixed models and interventions |

QuietBias searched ten varying integer features and ignored one constant. One formula matched every discovery and verification row, **casual + registered = cnt**. It needed no model calls. We chose this dataset because its documentation describes a known identity. This is a positive control for detection, not evidence of prevalence across other datasets.

## Test the decision-time inputs

Fit logistic regression on one-hot calendar fields (hour, weekday, working day, holiday and month) with unknown categories ignored. Add standardized same-hour counts for deliberately compromised comparisons. The first eight training months do not cover every month. There are 4,243 positive hours in 2012. Balanced error averages the two class error rates.

| Inputs | Accuracy | Balanced error | Errors / 8,734 |
| --- | ---: | ---: | ---: |
| Calendar only | 69.12% | 31.63% | 2,697 |
| Calendar and casual | 83.72% | 16.72% | 1,422 |
| Calendar and registered | 96.46% | 3.51% | 309 |
| Calendar and both | 99.26% | 0.76% | 65 |
| Same two-count model with both counts replaced by training medians | 51.42% | 50.00% | 4,243 |

The apparent accuracy advantage of both counts over calendar alone was 30.14 percentage points (approximate paired 95% interval 27.60–32.78). When both were unavailable, the imputed model scored 17.70 points below calendar alone (13.68–21.70). A chronological split did not ensure that row-level inputs were available. Retrain with information known at forecast time. The calendar-only model is a baseline, not an optimized forecast.

## What individual probes missed

Compare the two-count model with its original predictions. Replace casual with 15, registered with 83, or both with their training medians. The separate replacements changed 637 and 3,357 decisions. Replacing both changed 4,188 decisions, including **806 that neither single replacement changed**. These counts describe model sensitivity to an unavailable-input simulation. They do not establish a multiplicative interaction. A linear score can cross its threshold only when both inputs change.

Training and splits are deterministic. Intervals resample consecutive seven-day blocks of paired error differences from January 1, retaining the final partial block, 5,000 draws with seed 951. They are conditional on the fitted models and cannot capture all seasonal changes. Seven prediction batches scored 61,138 rows. Counts reflect observed hours and are not independent.

## Reproduce

Save the [UCI ZIP](https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip) unchanged at data/bike.zip. The driver verifies its digest. Use the locked environment and a single BLAS thread.

```sh
uv run --locked python -m benchmarks.bike
```

Compare artifacts/bike.json against bike-v1.json excluding seconds. Only aggregate results are distributed.
