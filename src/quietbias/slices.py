"""Discover error concentrations in held-out classifier logs."""

import json
import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from itertools import combinations

from scipy.stats import fisher_exact

from quietbias.discovery import features


@dataclass(frozen=True)
class Example:
    text: str = field(repr=False)
    label: str | int
    prediction: str | int


@dataclass(frozen=True)
class Counts:
    errors: int
    n: int


@dataclass(frozen=True)
class Comparison:
    cells: tuple[Counts, ...]
    gap: float | None


@dataclass(frozen=True)
class Slice:
    cues: tuple[str, ...] = field(repr=False)
    discovery: Comparison
    verification: Comparison
    p: float | None
    holm: float | None

    def matches(self, text: str) -> bool:
        """Match the target group locally, using the discovery tokenizer."""
        return features(text).issuperset(self.cues)


@dataclass(frozen=True)
class SliceReport:
    discovery: Counts
    verification: Counts
    minimum: int
    available_features: int
    searched_features: int
    supported_pairs: int
    findings: tuple[Slice, ...]

    def to_json(self, *, include_cues: bool = False) -> str:
        data = asdict(self)
        for row in data["findings"]:
            row["order"] = len(row["cues"])
            row["cell_order"] = (
                ["present", "absent"]
                if row["order"] == 1
                else ["both", "a_only", "b_only", "neither"]
            )
            if not include_cues:
                del row["cues"]
        return json.dumps(data, indent=2, allow_nan=False) + "\n"


@dataclass
class _Index:
    n: int
    errors: set[int]
    hits: dict[str, set[int]]


def _index(
    rows: Sequence[Example],
    seen: set[str],
    types: set[type],
    keep: set[str] | None = None,
) -> _Index:
    if not rows:
        raise ValueError("Each split requires labeled predictions")
    errors = set()
    hits = defaultdict(set)
    for i, row in enumerate(rows):
        if not isinstance(row, Example) or not isinstance(row.text, str):
            raise TypeError("Expected Example records with text")
        for value in (row.label, row.prediction):
            if (
                type(value) not in (int, str)
                or isinstance(value, str)
                and not value.strip()
            ):
                raise ValueError("Use integer or nonblank string classes")
            types.add(type(value))
        if len(types) > 1:
            raise ValueError("Use one class type throughout both splits")
        key = " ".join(re.sub(r"([!?])\1+", r"\1", row.text.casefold()).split())
        if key in seen:
            raise ValueError("Duplicate normalized text within or across splits")
        seen.add(key)
        if row.label != row.prediction:
            errors.add(i)
        for name in features(row.text):
            if keep is None or name in keep:
                hits[name].add(i)
    return _Index(len(rows), errors, dict(hits))


def _compare(index: _Index, cues: tuple[str, ...], minimum: int) -> Comparison:
    a = index.hits.get(cues[0], set())
    errors, n = index.errors, index.n
    if len(cues) == 1:
        e = len(errors & a)
        cells = (Counts(e, len(a)), Counts(len(errors) - e, n - len(a)))
    else:
        b = index.hits.get(cues[1], set())
        both = a & b
        e = len(errors & both)
        ea, eb = len(errors & a) - e, len(errors & b) - e
        cells = (
            Counts(e, len(both)),
            Counts(ea, len(a) - len(both)),
            Counts(eb, len(b) - len(both)),
            Counts(len(errors) - e - ea - eb, n - len(a) - len(b) + len(both)),
        )
    gap = None
    if min(c.n for c in cells) >= minimum:
        rates = [c.errors / c.n for c in cells]
        gap = rates[0] - max(rates[1:])
    return Comparison(cells, gap)


def _probability(result: Comparison) -> float | None:
    if result.gap is None:
        return None
    target, *others = result.cells
    return max(
        float(
            fisher_exact(
                [[target.errors, target.n - target.errors], [c.errors, c.n - c.errors]],
                alternative="greater",
            ).pvalue
        )
        for c in others
    )


def _holm(values: list[float | None]) -> list[float | None]:
    out: list[float | None] = [None] * len(values)
    prev = 0.0
    for rank, i in enumerate(
        sorted(range(len(values)), key=lambda i: 1 if values[i] is None else values[i])
    ):
        if (p := values[i]) is not None:
            prev = min(1.0, max(prev, (len(values) - rank) * p))
            out[i] = prev
    return out


def discover_errors(
    discovery: Sequence[Example],
    verification: Sequence[Example],
    *,
    min_support: int = 10,
    max_features: int = 100,
    top_k: int = 5,
) -> SliceReport:
    """Freeze up to top_k singles and top_k pairs before checking verification data."""
    if any(type(v) is not int or v < 1 for v in (min_support, max_features, top_k)):
        raise ValueError(
            "Use positive integer support, feature limit and shortlist size"
        )
    seen: set[str] = set()
    types: set[type] = set()
    dev = _index(discovery, seen, types)
    eligible = [
        name
        for name, h in dev.hits.items()
        if min(len(h), dev.n - len(h)) >= min_support
    ]
    names = sorted(
        eligible,
        key=lambda name: (-min(len(dev.hits[name]), dev.n - len(dev.hits[name])), name),
    )[:max_features]
    selected = []
    supported_pairs = 0
    for order in (1, 2):
        ranked = []
        for cues in combinations(names, order):
            result = _compare(dev, cues, min_support)
            if result.gap is None:
                continue
            supported_pairs += int(order == 2)
            if result.gap > 0:
                ranked.append((-result.gap, cues, result))
        selected.extend(sorted(ranked)[:top_k])
    test = _index(
        verification, seen, types, {cue for _, cues, _ in selected for cue in cues}
    )
    checks = [_compare(test, cues, min_support) for _, cues, _ in selected]
    p = [_probability(check) for check in checks]
    findings = tuple(
        Slice(cues, initial, check, raw, adjusted)
        for (_, cues, initial), check, raw, adjusted in zip(
            selected, checks, p, _holm(p), strict=True
        )
    )
    return SliceReport(
        Counts(len(dev.errors), dev.n),
        Counts(len(test.errors), test.n),
        min_support,
        len(eligible),
        len(names),
        supported_pairs,
        findings,
    )
