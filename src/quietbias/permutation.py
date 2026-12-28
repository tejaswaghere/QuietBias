"""Rank feature pairs using a common donor permutation for aligned contrasts."""

from itertools import combinations

import numpy as np

from quietbias.measurement import Adapter, interaction


def permute(x: np.ndarray, columns: tuple[int, ...], order: np.ndarray) -> np.ndarray:
    if (
        x.ndim != 2
        or not x.size
        or not columns
        or len(set(columns)) != len(columns)
        or min(columns) < 0
        or max(columns) >= x.shape[1]
        or order.dtype.kind not in "iu"
        or not np.array_equal(np.sort(order), np.arange(len(x)))
    ):
        raise ValueError("Expected distinct columns and one permutation of all rows")
    changed = x.copy()
    changed[:, columns] = x[order][:, columns]
    return changed


def rank_pairs(
    model: Adapter,
    x: np.ndarray,
    y: np.ndarray,
    columns: tuple[int, ...],
    method: str,
    seed: int,
) -> dict[tuple[int, int], float]:
    """One baseline and either ten group probes or eight single and two pair probes."""
    if (
        len(set(columns)) != 8
        or len(columns) != 8
        or x.ndim != 2
        or min(columns) < 0
        or max(columns) >= x.shape[1]
    ):
        raise ValueError("This comparison requires eight distinct candidate columns")
    if method not in {
        "random",
        "group_loss",
        "sensitivity",
        "overlap",
        "diverse",
        "exhaustive",
    }:
        raise ValueError("Unknown strategy")
    if y.shape != (len(x),) or set(y) != {0, 1}:
        raise ValueError("Need both classes")
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(y))
    pairs = list(combinations(sorted(columns), 2))
    rng.shuffle(pairs)
    base = model(x)
    if method == "group_loss":
        # Joint importance by increase in Brier loss, preserving within-pair correlation.
        loss = np.mean((base.probability - y) ** 2)
        result = {}
        for pair in pairs[:10]:
            p = model(permute(x, pair, order))
            result[pair] = float(np.mean((p.probability - y) ** 2) - loss)
        return result
    single = {i: model(permute(x, (i,), order)) for i in columns}
    delta = {i: np.abs(p.probability - base.probability) for i, p in single.items()}
    if method in {"overlap", "diverse"}:
        pairs.sort(key=lambda ij: -np.mean(np.minimum(delta[ij[0]], delta[ij[1]])))
    if method == "sensitivity":
        pairs.sort(key=lambda ij: -min(delta[i].mean() for i in ij))
    if method == "diverse":
        pairs[1:] = sorted(pairs[1:], key=lambda ij: len(set(ij) & set(pairs[0])))
    result = {}
    for i, j in pairs if method == "exhaustive" else pairs[:2]:
        joint = model(permute(x, (i, j), order))
        result[i, j] = interaction(base, single[i], single[j], joint)["probability"]
    return result
