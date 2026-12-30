"""Compare frozen text groups at a common distribution of observed factors."""

import json
import re
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass

from scipy.stats import beta

from quietbias.slices import Comparison, Counts, Example, _compare, _index


@dataclass(frozen=True)
class AdjustedGap:
    cell_order: tuple[str, ...]
    minimum: int
    strata: int
    retained_strata: int
    rows: int
    retained_rows: int
    original: Comparison
    retained: Comparison
    adjusted_rates: tuple[float, ...] | None
    adjusted_gap: float | None
    interval_95: tuple[float, float] | None

    def to_json(self) -> str:
        """No row identifiers, cue names, labels or stratum keys."""
        return json.dumps(asdict(self), indent=2, allow_nan=False) + "\n"


def length_band(row: Example) -> int:
    """Word-count bands 0–9, 10–19, 20–39 and 40+."""
    count = len(re.findall(r"\w+", row.text))
    return sum(count >= t for t in (10, 20, 40))


def _pool(groups: list[tuple[Counts, ...]], width: int, minimum: int) -> Comparison:
    totals = tuple(
        Counts(sum(g[i].errors for g in groups), sum(g[i].n for g in groups))
        for i in range(width)
    )
    if min(c.n for c in totals) < minimum:
        return Comparison(totals, None)
    rates = [c.errors / c.n for c in totals]
    return Comparison(totals, rates[0] - max(rates[1:]))


def _standardize(
    groups: list[tuple[Counts, ...]], n: int
) -> tuple[tuple[float, ...], float, tuple[float, float]]:
    width = len(groups[0])
    tail = 0.025 / (len(groups) * width)
    estimates = [0.0] * width
    lower = [0.0] * width
    upper = [0.0] * width
    for cells in groups:
        weight = sum(c.n for c in cells) / n
        for i, cell in enumerate(cells):
            k, m = cell.errors, cell.n
            estimates[i] += weight * k / m
            if k:
                lower[i] += weight * float(beta.ppf(tail, k, m - k + 1))
            upper[i] += weight * (
                1.0 if k == m else float(beta.isf(tail, k + 1, m - k))
            )
    interval = (lower[0] - max(upper[1:]), upper[0] - max(lower[1:]))
    return tuple(estimates), estimates[0] - max(estimates[1:]), interval


def _valid_key(key: object) -> bool:
    if isinstance(key, tuple):
        return bool(key) and all(_valid_key(v) for v in key)
    return type(key) is int or isinstance(key, str) and bool(key.strip())


def adjust_errors(
    rows: Sequence[Example],
    cues: tuple[str, ...],
    *,
    group_by: Callable[[Example], object],
    min_support: int = 5,
) -> AdjustedGap:
    """Directly standardize a fixed single or pair against pooled retained strata."""
    if type(min_support) is not int or min_support < 1:
        raise ValueError("Use a positive integer minimum")
    if (
        not isinstance(cues, tuple)
        or len(cues) not in (1, 2)
        or any(not isinstance(c, str) or not c.strip() for c in cues)
        or len(set(cues)) != len(cues)
    ):
        raise ValueError("Provide one or two distinct cue names as a tuple")
    if not rows or not callable(group_by):
        raise ValueError("Provide labeled rows and a grouping function")
    order = (
        ("present", "absent")
        if len(cues) == 1
        else ("both", "a_only", "b_only", "neither")
    )
    strata: dict[object, list[Example]] = {}
    for row in rows:
        if not isinstance(row, Example) or not isinstance(row.text, str):
            raise TypeError("Expected Example records with text")
        key = group_by(row)
        if not _valid_key(key):
            raise ValueError("Use integer, nonblank string or tuple stratum keys")
        strata.setdefault(key, []).append(row)
    seen: set[str] = set()
    types: set[type] = set()
    groups = [
        _compare(_index(g, seen, types, set(cues)), cues, min_support)
        for g in strata.values()
    ]
    original = _pool([g.cells for g in groups], len(order), min_support)
    kept = [g.cells for g in groups if g.gap is not None]
    retained = _pool(kept, len(order), min_support)
    n = sum(c.n for c in retained.cells)
    rates, gap, interval = _standardize(kept, n) if n else (None, None, None)
    return AdjustedGap(
        order,
        min_support,
        len(groups),
        len(kept),
        len(rows),
        n,
        original,
        retained,
        rates,
        gap,
        interval,
    )
