"""Explore every pair without scoring every pair on every row."""

import numpy as np

from quietbias import screen_pairs


def predict(batch: np.ndarray) -> np.ndarray:
    return batch[:, 1] * batch[:, 3]


if __name__ == "__main__":
    x = np.random.default_rng(9).uniform(size=(384, 8))
    report = screen_pairs(predict, x, range(8), max_rows=4224, keep=4, seed=15)
    print(
        f"Screened {report.pairs_screened} pairs on {report.initial_examples} rows each."
    )
    print(f"Refined {len(report.finalists)} on {report.final_examples} rows each.")
    print(f"Used {report.evaluated_rows} prediction rows in {report.calls} calls.")
    print("Top pair", report.finalists[0].columns)
    if report.cutoff_tied:
        print("Initial shortlist boundary tied. Treat the cutoff as unstable.")
