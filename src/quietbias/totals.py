"""Find exact copies and two-column reconstructions of an integer target."""

import csv
import json
import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from numbers import Integral
from pathlib import Path

Table = Mapping[str, Sequence[int]]


@dataclass(frozen=True)
class Identity:
    operation: str
    columns: tuple[str, ...]
    verified_rows: int


@dataclass(frozen=True)
class TotalsReport:
    discovery_rows: int
    verification_rows: int
    eligible_columns: int
    ignored_constants: int
    candidates: tuple[Identity, ...] = field(repr=False)

    @property
    def confirmed(self) -> tuple[Identity, ...]:
        return tuple(
            c for c in self.candidates if c.verified_rows == self.verification_rows
        )

    def to_json(self) -> str:
        return (
            json.dumps(
                {
                    "discovery_rows": self.discovery_rows,
                    "verification_rows": self.verification_rows,
                    "eligible_columns": self.eligible_columns,
                    "ignored_constants": self.ignored_constants,
                    "confirmed": len(self.confirmed),
                    "candidates": [
                        {
                            "operation": c.operation,
                            "columns": c.columns,
                            "verified_rows": c.verified_rows,
                        }
                        for c in self.candidates
                    ],
                },
                indent=2,
            )
            + "\n"
        )


def _table(data: Table, target: str, minimum: int) -> dict[str, tuple[int, ...]]:
    if (
        not isinstance(data, Mapping)
        or target not in data
        or len(data) < 2
        or any(not isinstance(k, str) or not k.strip() for k in data)
    ):
        raise ValueError("Provide a named target and at least one other named column")
    n = len(data[target])
    if n < minimum:
        raise ValueError("Too few rows for target reconstruction")
    result = {}
    for name, values in data.items():
        if len(values) != n or any(
            isinstance(v, bool) or not isinstance(v, Integral) for v in values
        ):
            raise ValueError("Require aligned integer columns without missing values")
        result[name] = tuple(int(v) for v in values)
    if len(set(result[target])) < 2:
        raise ValueError("Target must vary in each split")
    return result


def _subtract(a: Sequence[int], b: Sequence[int]) -> tuple[int, ...]:
    return tuple(x - y for x, y in zip(a, b, strict=True))


def audit_totals(
    discovery: Table, verification: Table, *, target: str, min_rows: int = 30
) -> TotalsReport:
    """Find exact integer identities on discovery only. Verify every candidate."""
    if type(min_rows) is not int or min_rows < 2:
        raise ValueError("Use an integer minimum of at least two rows per split")
    dev = _table(discovery, target, min_rows)
    check = _table(verification, target, min_rows)
    if dev.keys() != check.keys():
        raise ValueError("Use the same column names in both splits")
    if len(dev[target]) == len(check[target]):
        keys = sorted(dev)
        if Counter(zip(*(dev[k] for k in keys), strict=True)) == Counter(
            zip(*(check[k] for k in keys), strict=True)
        ):
            raise ValueError("Discovery and verification contain the same rows")
    y = dev.pop(target)
    expected = check.pop(target)
    index = defaultdict(list)
    active = []
    for name in sorted(dev):
        if len(set(dev[name])) > 1:
            index[dev[name]].append(name)
            active.append(name)
    candidates = []
    for left in active:
        if dev[left] == y:
            candidates.append(("copy", (left,)))
        for right in index.get(_subtract(y, dev[left]), ()):
            if left < right:
                candidates.append(("sum", (left, right)))
        for right in index.get(_subtract(dev[left], y), ()):
            if left != right:
                candidates.append(("difference", (left, right)))
    findings = []
    for op, cols in candidates:
        values = check[cols[0]]
        if op == "sum":
            values = tuple(a + b for a, b in zip(values, check[cols[1]], strict=True))
        elif op == "difference":
            values = _subtract(values, check[cols[1]])
        matches = sum(v == w for v, w in zip(values, expected, strict=True))
        findings.append(Identity(op, cols, matches))
    return TotalsReport(
        len(y), len(expected), len(active), len(dev) - len(active), tuple(findings)
    )


def read_totals(path: Path) -> dict[str, list[int]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        header = next(reader, [])
        if (
            not header
            or len(set(header)) != len(header)
            or any(not name.strip() for name in header)
        ):
            raise ValueError("Require unique nonempty CSV headers")
        result = {name: [] for name in header}
        for number, row in enumerate(reader, 2):
            if len(row) != len(header) or any(
                not re.fullmatch(r"[+-]?[0-9]+", s.strip()) for s in row
            ):
                raise ValueError(f"Expected one integer per column on row {number}")
            for name, s in zip(header, row, strict=True):
                result[name].append(int(s))
    return result
