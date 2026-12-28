"""Repeated pair ranking for small, explicitly selected numeric feature sets."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from quietbias.audit import _vector
from quietbias.permutation import permute


@dataclass(frozen=True)
class PairScore:
    columns: tuple[int, int]
    mean_contrast: float
    shuffle_sd: float
    unique_wins: int


@dataclass(frozen=True)
class Ranking:
    pairs: tuple[PairScore, ...]
    repeats: int
    tied_or_inactive: int
    calls: int
    evaluated_rows: int


def rank_pairs(
    predict: Callable[[np.ndarray], Sequence[float]],
    x: np.ndarray,
    columns: Sequence[int],
    *,
    repeats: int = 5,
    seed: int = 0,
    max_calls: int = 200,
) -> Ranking:
    """Rank by mean absolute probability contrast using aligned column permutations.

    This exhaustive diagnostic measures shuffle variability conditional on x and
    the fitted predictor. It does not estimate population uncertainty.
    """
    if (
        x.ndim != 2
        or len(x) < 2
        or x.dtype.kind not in "fiub"
        or not np.isfinite(x).all()
    ):
        raise ValueError("Expected a finite numeric matrix with at least two rows")
    columns = tuple(columns)
    if (
        len(columns) < 2
        or any(
            isinstance(i, bool)
            or not isinstance(i, (int, np.integer))
            or not 0 <= i < x.shape[1]
            for i in columns
        )
        or len(set(columns)) != len(columns)
    ):
        raise ValueError("Choose at least two different column indices")
    if (
        type(repeats) is not int
        or repeats < 2
        or type(max_calls) is not int
        or max_calls < 1
    ):
        raise ValueError("Set at least two repeats and a positive integer call budget")
    k = len(columns)
    required = 1 + repeats * (k + k * (k - 1) // 2)
    if required > max_calls:
        raise ValueError(
            f"Need {required} calls, budget is {max_calls}. Reduce columns or repeats, or raise max_calls"
        )
    rng = np.random.default_rng(seed)
    pairs = list(combinations(sorted(columns), 2))
    scores = np.empty((repeats, len(pairs)))
    wins = np.zeros(len(pairs), dtype=int)
    base = _vector(predict(x), len(x)).copy()
    for r in range(repeats):
        order = rng.permutation(len(x))

        def probe(indices: tuple[int, ...], donors: np.ndarray = order) -> np.ndarray:
            return _vector(predict(permute(x, indices, donors)), len(x)).copy()

        singles = {i: probe((i,)) for i in columns}
        for j, (a, b) in enumerate(pairs):
            scores[r, j] = np.abs(base - singles[a] - singles[b] + probe((a, b))).mean()
        best = scores[r].max()
        leaders = np.flatnonzero(np.isclose(scores[r], best, rtol=1e-10, atol=1e-12))
        if best > 1e-12 and len(leaders) == 1:
            wins[leaders[0]] += 1
    estimates = [
        PairScore(
            pair,
            float(scores[:, j].mean()),
            float(scores[:, j].std(ddof=1)),
            int(wins[j]),
        )
        for j, pair in enumerate(pairs)
    ]
    return Ranking(
        tuple(sorted(estimates, key=lambda item: -item.mean_contrast)),
        repeats,
        repeats - int(wins.sum()),
        required,
        required * len(x),
    )
