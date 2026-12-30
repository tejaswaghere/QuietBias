"""Paired classification error changes for aligned decisions."""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy.stats import binomtest


@dataclass(frozen=True)
class DecisionChange:
    n: int
    errors_before: int
    errors_after: int
    fixed: int
    broken: int
    error_change: float
    discordance_p: float


def compare_decisions(
    truth: Sequence[str | int], before: Sequence[str | int], after: Sequence[str | int]
) -> DecisionChange:
    """Compare two classifiers on the same rows. Negative error change is better."""
    n = len(truth)
    if not n or any(
        isinstance(v, (str, bytes)) or len(v) != n for v in (truth, before, after)
    ):
        raise ValueError("Require three aligned nonempty decision sequences")

    def kind(value: object) -> type:
        if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
            return int
        if isinstance(value, str) and value.strip():
            return str
        raise ValueError("Use integer or nonblank string classes")

    if len({kind(x) for seq in (truth, before, after) for x in seq}) != 1:
        raise ValueError("Use the same class type for every decision")
    old = np.asarray(before, dtype=object) != np.asarray(truth, dtype=object)
    new = np.asarray(after, dtype=object) != np.asarray(truth, dtype=object)
    fixed = int((old & ~new).sum())
    broken = int((new & ~old).sum())
    p = float(binomtest(fixed, fixed + broken).pvalue) if fixed + broken else 1.0
    return DecisionChange(
        n, int(old.sum()), int(new.sum()), fixed, broken, (broken - fixed) / n, p
    )
