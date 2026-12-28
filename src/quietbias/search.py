"""Budgeted binary sign probes. Pair ranking is specific to the declared output."""

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from quietbias.measurement import Adapter, interaction
from quietbias.synthetic import edit


@dataclass(frozen=True)
class Pair:
    columns: tuple[int, int]
    flips: float
    probability: float
    score_contrast: float | None
    label_contrast: float


def search(
    model: Adapter,
    x: np.ndarray,
    y: np.ndarray,
    columns: tuple[int, ...],
    budget: int,
    strategy: str,
    seed: int,
) -> list[Pair]:
    """Charge the baseline and all singleton calls to each strategy."""
    if (
        x.ndim != 2
        or len(set(columns)) != len(columns)
        or len(columns) < 2
        or min(columns) < 0
        or max(columns) >= x.shape[1]
    ):
        raise ValueError("Require distinct valid columns")
    if y.shape != (len(x),) or set(y) != {0, 1}:
        raise ValueError("Need both classes")
    pairs = list(combinations(sorted(columns), 2))
    n = budget - len(columns) - 1
    if not 1 <= n <= len(pairs) or strategy not in {
        "random",
        "association",
        "cooccurrence",
        "sensitivity",
        "adaptive",
        "diverse",
        "overlap",
    }:
        raise ValueError("Invalid strategy or call budget")
    rng = np.random.default_rng(seed)
    rng.shuffle(pairs)
    base = model(x)
    individual = {i: model(edit(x, (i,), reverse=True)) for i in columns}
    importance = {
        i: float(np.abs(p.probability - base.probability).mean())
        for i, p in individual.items()
    }
    if strategy == "association":
        importance = {
            i: abs(x[y == 1, i].mean() - x[y == 0, i].mean()) for i in columns
        }
    if strategy == "overlap":
        # Same-row co-sensitivity, independent of target labels.
        delta = {
            i: np.abs(p.probability - base.probability) for i, p in individual.items()
        }
        pairs.sort(key=lambda pair: -np.minimum(delta[pair[0]], delta[pair[1]]).mean())
    elif strategy == "cooccurrence":
        pairs.sort(key=lambda pair: -np.mean((x[:, pair[0]] > 0) & (x[:, pair[1]] > 0)))
    elif strategy != "random":
        pairs.sort(key=lambda pair: -min(importance[i] for i in pair))
    results = []
    used = set()
    for _ in range(n):
        # Diversify after observing a nonzero decision contrast.
        if strategy in {"adaptive", "diverse"}:
            pairs.sort(key=lambda pair: len(used.intersection(pair)))
        i, j = pairs.pop(0)
        p = model(edit(x, (i, j), reverse=True))
        c = interaction(base, individual[i], individual[j], p)
        results.append(
            Pair(
                (i, j),
                float(np.mean(base.label != p.label)),
                float(np.abs(base.probability - p.probability).mean()),
                c["score"],
                c["label"],
            )
        )
        if strategy == "diverse" or c["label"] > 0:
            used.update((i, j))
    return results
