"""Plan valid four-way text probes before spending a prediction budget."""

import json
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from itertools import combinations
from typing import Literal

import numpy as np

Edit = Callable[[str], str]
Output = Literal["probabilities", "labels"]


def formatting_edits() -> dict[str, Edit]:
    """Candidate probes only. No assumption that these preserve intent."""
    return {
        "lowercase": str.lower,
        "punctuation": lambda s: re.sub(r"([!?])\1+", r"\1", s),
        "whitespace": lambda s: " ".join(s.split()),
    }


@dataclass(frozen=True)
class Case:
    row: int
    original: str = field(repr=False)
    a: str = field(repr=False)
    b: str = field(repr=False)
    both: str = field(repr=False)


@dataclass(frozen=True)
class _Group:
    edits: tuple[str, str]
    skipped: dict[str, int]
    eligible: int
    # Original row index, followed by four positions in the inference batch.
    rows: tuple[tuple[int, int, int, int, int], ...] = field(repr=False)


@dataclass(frozen=True)
class TextFinding:
    edits: tuple[str, str]
    eligible: int
    skipped: dict[str, int]
    status: str
    a_flips: int | None = None
    b_flips: int | None = None
    both_flips: int | None = None
    joint_only: int | None = None
    cancellations: int | None = None
    joint_only_rate: float | None = None
    mean_joint_tv: float | None = None
    mean_contrast: float | None = None
    joint_only_rows: tuple[int, ...] = field(default=(), repr=False)


@dataclass(frozen=True)
class TextReport:
    n: int
    minimum: int
    output: Output
    calls: int
    evaluated_rows: int
    reused_rows: int
    findings: tuple[TextFinding, ...]

    def to_json(self) -> str:
        """Aggregate export omits source text, predictions and row indices."""
        data = asdict(self)
        for finding in data["findings"]:
            finding.pop("joint_only_rows")
        return json.dumps(data, indent=2, allow_nan=False) + "\n"

    def to_markdown(self) -> str:
        lines = [
            "# QuietBias text scan",
            "",
            f"{self.n} input rows, {self.evaluated_rows} unique inputs. QuietBias prediction calls: {self.calls}. Minimum support {self.minimum}.",
            "",
            "| Edits | Eligible | A flips | B flips | AB flips | Joint only | Cancelled | Contrast |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for f in self.findings:
            prefix = f"| {' + '.join(f.edits)} | {f.eligible} |"
            if f.status == "insufficient":
                lines.append(prefix + " - | - | - | insufficient | - | - |")
            else:
                contrast = (
                    "n/a" if f.mean_contrast is None else f"{f.mean_contrast:.5f}"
                )
                lines.append(
                    prefix
                    + f" {f.a_flips} | {f.b_flips} | {f.both_flips} | {f.joint_only} ({f.joint_only_rate:.2%}) | {f.cancellations} | {contrast} |"
                )
        return (
            "\n".join(lines)
            + "\n\nRates use eligible rows for that pair. Check edit validity before interpreting sensitivity.\n"
        )


def _batch(values: object, n: int, output: Output) -> np.ndarray:
    if output == "labels":
        labels = np.asarray(values, dtype=object)
        if labels.shape != (n,) or any(
            not isinstance(v, (str, int, np.integer)) or v == "" for v in labels
        ):
            raise ValueError("Return one nonempty string or integer label per input")
        return labels
    p = np.asarray(values, dtype=float)
    if p.ndim == 1:
        p = np.column_stack((1 - p, p))
    if (
        p.ndim != 2
        or p.shape[0] != n
        or p.shape[1] < 2
        or not np.isfinite(p).all()
        or np.any((p < 0) | (p > 1))
        or not np.allclose(p.sum(axis=1), 1, atol=1e-6, rtol=0)
    ):
        raise ValueError(
            "Return class-1 probabilities or a finite matrix with rows summing to one"
        )
    return p.copy()


def _measure(group: _Group, labels: np.ndarray, p: np.ndarray | None) -> TextFinding:
    if not group.rows:
        return TextFinding(group.edits, group.eligible, group.skipped, "insufficient")
    rows, base, a, b, ab = np.asarray(group.rows).T
    fa, fb, fab = (labels[i] != labels[base] for i in (a, b, ab))
    joint = ~fa & ~fb & fab
    tv = contrast = None
    if p is not None:
        tv = float(np.abs(p[base] - p[ab]).sum(axis=1).mean() / 2)
        contrast = float(np.abs(p[base] - p[a] - p[b] + p[ab]).sum(axis=1).mean() / 2)
    return TextFinding(
        group.edits,
        group.eligible,
        group.skipped,
        "measured",
        int(fa.sum()),
        int(fb.sum()),
        int(fab.sum()),
        int(joint.sum()),
        int((fa & fb & ~fab).sum()),
        float(joint.mean()),
        tv,
        contrast,
        tuple(rows[joint].tolist()),
    )


@dataclass(frozen=True)
class TextPlan:
    n: int
    minimum: int
    requests: tuple[str, ...] = field(repr=False)
    groups: tuple[_Group, ...]

    def cases(self, edits: tuple[str, str]) -> list[Case]:
        """Return private local examples in original order for a supported pair."""
        for group in self.groups:
            if group.edits == edits:
                return [
                    Case(row, *(self.requests[i] for i in ids))
                    for row, *ids in group.rows
                ]
        raise KeyError(edits)

    def score(self, values: object, *, output: Output = "probabilities") -> TextReport:
        """Analyze predictions in request order. No model is called here."""
        if output not in ("labels", "probabilities"):
            raise ValueError("Expected labels or probabilities")
        size = len(self.requests)
        if not size and np.asarray(values).size:
            raise ValueError("No requests expected")
        scores = _batch(values, size, output) if size else np.empty((0, 2))
        p = scores if output == "probabilities" else None
        labels = scores.argmax(axis=1) if p is not None else scores
        findings = tuple(_measure(group, labels, p) for group in self.groups)
        return TextReport(
            self.n,
            self.minimum,
            output,
            0,
            size,
            4 * sum(len(g.rows) for g in self.groups) - size,
            findings,
        )

    def run(
        self,
        predict: Callable,
        *,
        output: Output = "probabilities",
        batch_size: int = 256,
        max_rows: int | None = None,
    ) -> TextReport:
        if (
            output not in ("probabilities", "labels")
            or type(batch_size) is not int
            or batch_size < 1
        ):
            raise ValueError(
                "Choose probabilities or labels and a positive integer batch_size"
            )
        size = len(self.requests)
        if max_rows is not None and (type(max_rows) is not int or max_rows < size):
            raise ValueError(f"Need {size} scored rows, budget is {max_rows}")
        batches = []
        for start in range(0, size, batch_size):
            inputs = list(self.requests[start : start + batch_size])
            result = _batch(predict(inputs), len(inputs), output)
            if batches and result.shape[1:] != batches[0].shape[1:]:
                raise ValueError("Number of classes changed between batches")
            batches.append(result)
        scores = np.concatenate(batches) if batches else np.empty((0, 2))
        return replace(self.score(scores, output=output), calls=len(batches))


def plan_text(
    texts: Sequence[str],
    edits: Mapping[str, Edit] | None = None,
    *,
    min_support: int = 10,
    validate: Callable[[Case], bool] | None = None,
) -> TextPlan:
    """Generate commuting, distinct paired edits. Callbacks must be deterministic."""
    if (
        isinstance(texts, (str, bytes))
        or not len(texts)
        or any(not isinstance(t, str) or not t.strip() for t in texts)
    ):
        raise ValueError("Supply a nonempty sequence of nonblank strings")
    if type(min_support) is not int or min_support < 1:
        raise ValueError("min_support must be a positive integer")
    ops = formatting_edits() if edits is None else dict(edits)
    if len(ops) < 2 or any(
        not isinstance(k, str)
        or not re.fullmatch(r"[\w .-]+", k)
        or not k.strip()
        or not callable(v)
        for k, v in ops.items()
    ):
        raise ValueError(
            "Provide at least two named edits using letters, numbers, spaces, dots, underscores or hyphens"
        )

    def apply(name: str, value: str) -> str:
        result = ops[name](value)
        if not isinstance(result, str):
            raise TypeError("Text edits must return a string")
        return result

    singles = {name: [apply(name, t) for t in texts] for name in ops}
    index = {}
    groups = []
    for first, second in combinations(ops, 2):
        skipped = dict.fromkeys(
            ("unchanged", "blank", "order_dependent", "collision", "rejected"), 0
        )
        valid = []
        for i, (s, a, b) in enumerate(
            zip(texts, singles[first], singles[second], strict=True)
        ):
            if s in (a, b):
                skipped["unchanged"] += 1
                continue
            if not a.strip() or not b.strip():
                skipped["blank"] += 1
                continue
            ab = apply(second, a)
            if ab != apply(first, b):
                skipped["order_dependent"] += 1
            elif not ab.strip():
                skipped["blank"] += 1
            elif len({s, a, b, ab}) != 4:
                skipped["collision"] += 1
            elif validate is not None and not validate(Case(i, s, a, b, ab)):
                skipped["rejected"] += 1
            else:
                valid.append((i, s, a, b, ab))
        rows = []
        if len(valid) >= min_support:
            for i, s, a, b, ab in valid:
                rows.append(
                    (
                        i,
                        *(
                            index.setdefault(value, len(index))
                            for value in (s, a, b, ab)
                        ),
                    )
                )
        groups.append(_Group((first, second), skipped, len(valid), tuple(rows)))
    return TextPlan(len(texts), min_support, tuple(index), tuple(groups))


def scan_text(
    predict: Callable,
    texts: Sequence[str],
    edits: Mapping[str, Edit] | None = None,
    *,
    min_support: int = 10,
    validate: Callable[[Case], bool] | None = None,
    output: Output = "probabilities",
    batch_size: int = 256,
    max_rows: int | None = None,
) -> TextReport:
    """Plan and score all eligible edit pairs locally."""
    return plan_text(texts, edits, min_support=min_support, validate=validate).run(
        predict, output=output, batch_size=batch_size, max_rows=max_rows
    )
