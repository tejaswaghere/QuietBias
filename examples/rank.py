"""Rank pairs using a model with one known probability interaction."""

import numpy as np

from quietbias import rank_pairs


def probability(batch: np.ndarray) -> np.ndarray:
    return batch[:, 0] * batch[:, 3]


def main() -> None:
    x = np.random.default_rng(7).random((200, 4))
    ranking = rank_pairs(probability, x, columns=[0, 1, 2, 3], repeats=5, max_calls=51)
    print("Columns    Mean contrast    Shuffle SD    Wins")
    for pair in ranking.pairs:
        print(
            f"{pair.columns!s:10} {pair.mean_contrast:13.5f} {pair.shuffle_sd:13.5f}   {pair.unique_wins}/{ranking.repeats}"
        )
    print(
        f"{ranking.calls} calls, {ranking.evaluated_rows} rows, {ranking.tied_or_inactive} ties or inactive rounds"
    )


if __name__ == "__main__":
    main()
