"""Two-stage numeric pair screening under a hard prediction-row limit."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from itertools import combinations

import numpy as np

from quietbias.audit import _vector

Pair = tuple[int, int]


@dataclass(frozen=True)
class Candidate:
    columns: Pair
    initial_contrast: float
    mean_contrast: float


@dataclass(frozen=True)
class Screening:
    finalists: tuple[Candidate, ...]
    pairs_screened: int
    initial_examples: int
    final_examples: int
    cutoff_tied: bool
    calls: int
    evaluated_rows: int


def _stage(
    predict: Callable,
    x: np.ndarray,
    ids: np.ndarray,
    donors: np.ndarray,
    pairs: list[Pair],
    batch_size: int,
    validate: Callable[[np.ndarray], Sequence[bool]] | None,
) -> tuple[dict[Pair, float], int, int]:
    columns = sorted({i for pair in pairs for i in pair})
    costs = 1 + len(columns) + len(pairs)
    scores = np.empty(costs * len(ids))
    calls = 0
    # Pack conditions in contiguous blocks. Bound each request by batch_size.
    edits = [(), *((i,) for i in columns), *pairs]
    for start in range(0, len(scores), batch_size):
        stop = min(start + batch_size, len(scores))
        offset = np.arange(start, stop)
        positions = offset % len(ids)
        batch = x[ids[positions]].copy()
        for block in range(start // len(ids), (stop - 1) // len(ids) + 1):
            cols = edits[block]
            if cols:
                lo = max(0, block * len(ids) - start)
                hi = min(stop - start, (block + 1) * len(ids) - start)
                source = donors[positions[lo:hi]]
                batch[lo:hi, cols] = x[source[:, None], cols]
        if validate is not None:
            valid = np.asarray(validate(batch.copy()))
            if valid.dtype.kind != "b" or valid.shape != (len(batch),):
                raise ValueError("Validator must return one boolean per input row")
            if not valid.all():
                raise ValueError(
                    f"Blocked batch with {int((~valid).sum())} invalid input rows"
                )
        scores[start:stop] = _vector(predict(batch), len(batch))
        calls += 1
    matrix = scores.reshape(costs, len(ids))
    singles = {k: matrix[j + 1] for j, k in enumerate(columns)}
    joint = matrix[1 + len(columns) :]
    sums = {
        (a, b): float(np.abs(matrix[0] - singles[a] - singles[b] + both).sum())
        for (a, b), both in zip(pairs, joint, strict=True)
    }
    return sums, calls, len(scores)


def screen_pairs(
    predict: Callable[[np.ndarray], Sequence[float]],
    x: np.ndarray,
    columns: Sequence[int],
    *,
    max_rows: int,
    keep: int = 4,
    batch_size: int = 256,
    seed: int = 0,
    validate: Callable[[np.ndarray], Sequence[bool]] | None = None,
) -> Screening:
    """Estimate probability contrasts for all pairs and refine a fixed shortlist.

    One common random donor order spans both stages. Scores of survivors include
    their discovery observations and require verification on independent data.
    """
    if (
        not isinstance(x, np.ndarray)
        or x.ndim != 2
        or len(x) < 2
        or x.dtype.kind not in "fiub"
        or not np.isfinite(x).all()
    ):
        raise ValueError("Expected a finite real numeric matrix with at least two rows")
    cols = tuple(columns)
    if (
        len(cols) < 2
        or any(
            isinstance(i, bool)
            or not isinstance(i, (int, np.integer))
            or not 0 <= i < x.shape[1]
            for i in cols
        )
        or len(set(cols)) != len(cols)
    ):
        raise ValueError("Supply distinct valid column indices")
    if any(type(v) is not int or v < 1 for v in (max_rows, keep, batch_size)):
        raise ValueError("Use positive integers for max_rows, keep and batch_size")
    count = len(cols) * (len(cols) - 1) // 2
    width = 1 + len(cols) + count
    if max_rows < 2 * width:
        raise ValueError(
            f"Need at least {2 * width} prediction rows to screen {count} pairs"
        )
    rng = np.random.default_rng(seed)
    donors = rng.permutation(len(x))
    ids = rng.permutation(len(x))
    pairs = list(combinations(sorted(map(int, cols)), 2))
    rng.shuffle(pairs)
    full = min(len(x), max_rows // width)
    first = full if keep >= count or full == len(x) else max(2, full // 2)
    initial, calls, spent = _stage(
        predict, x, ids[:first], donors[ids[:first]], pairs, batch_size, validate
    )
    pairs.sort(key=initial.get, reverse=True)
    tied = keep < count and bool(
        np.isclose(
            initial[pairs[keep - 1]], initial[pairs[keep]], rtol=1e-10, atol=1e-12
        )
    )
    chosen = pairs[:keep]
    cost = 1 + len({i for p in chosen for i in p}) + len(chosen)
    end = min(len(x), first + (max_rows - spent) // cost)
    sums = initial.copy()
    if end > first:
        extra, batches, used = _stage(
            predict,
            x,
            ids[first:end],
            donors[ids[first:end]],
            chosen,
            batch_size,
            validate,
        )
        for p in chosen:
            sums[p] += extra[p]
        calls += batches
        spent += used
    chosen.sort(key=sums.get, reverse=True)
    return Screening(
        tuple(Candidate(p, initial[p] / first, sums[p] / end) for p in chosen),
        count,
        first,
        end,
        tied,
        calls,
        spent,
    )
