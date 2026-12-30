"""Local JSON Lines exchange for externally hosted or non-Python classifiers."""

import json
from collections.abc import Iterator
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

from quietbias.decisions import DecisionChange, compare_decisions
from quietbias.slices import Example
from quietbias.text import TextPlan, TextReport, plan_text


def _read(path: Path) -> Iterator[dict]:
    with path.open(encoding="utf-8-sig") as stream:
        for i, line in enumerate(stream, 1):
            try:
                record = json.loads(line)
            except ValueError:
                raise ValueError(f"Invalid JSON on line {i}") from None
            if not isinstance(record, dict):
                raise TypeError(f"Expected an object on line {i}")
            yield record


def compare_file(path: Path) -> DecisionChange:
    return compare_decisions(*read_decisions(path))


def read_decisions(path: Path) -> tuple[list, list, list]:
    return read_grouped_decisions(path)[:3]


def read_grouped_decisions(path: Path) -> tuple[list, list, list, list]:
    truth, before, after, groups = [], [], [], []
    ids = set()
    for i, row in enumerate(_read(path), 1):
        key = row.get("id")
        if not isinstance(key, str) or not key.strip() or key in ids:
            raise ValueError(f"Require a unique nonblank string id on line {i}")
        ids.add(key)
        truth.append(row.get("label"))
        before.append(row.get("before"))
        after.append(row.get("after"))
        groups.append(row.get("group"))
    return truth, before, after, groups


def read_texts(path: Path) -> list[str]:
    return [row.get("text") for row in _read(path)]


def read_examples(path: Path) -> list[Example]:
    return [
        Example(row.get("text"), row.get("label"), row.get("prediction"))
        for row in _read(path)
    ]


def read_plan(path: Path, minimum: int) -> TextPlan:
    return plan_text([item.get("text") for item in _read(path)], min_support=minimum)


def _key(text: str) -> str:
    return sha256(text.encode("utf8")).hexdigest()


def write_requests(plan: TextPlan, path: Path) -> None:
    with path.open("x", encoding="utf8") as stream:
        for text in plan.requests:
            stream.write(json.dumps({"id": _key(text), "text": text}) + "\n")


def score_file(plan: TextPlan, path: Path) -> TextReport:
    keys = {_key(t): i for i, t in enumerate(plan.requests)}
    scores = [None] * len(keys)
    kind = None
    for i, row in enumerate(_read(path), 1):
        key = row.get("id")
        if not isinstance(key, str) or key not in keys or scores[keys[key]] is not None:
            raise ValueError(f"Unknown or duplicate request ID on line {i}")
        fields = set(row) & {"label", "probabilities"}
        if len(fields) != 1 or (kind and kind not in fields):
            raise ValueError("Supply either label or probabilities consistently")
        kind = fields.pop()
        value = row[kind]
        if kind == "probabilities" and (
            not isinstance(value, list)
            or len(value) < 2
            or any(type(p) not in (float, int) for p in value)
        ):
            raise ValueError("Expected a numeric probability vector for each request")
        if value is None:
            raise ValueError("Missing prediction")
        scores[keys[key]] = value
    if any(v is None for v in scores):
        raise ValueError("Missing predictions for one or more requests")
    return plan.score(scores, output="labels" if kind == "label" else "probabilities")


def write_review(plan: TextPlan, report: TextReport, path: Path) -> None:
    """Export private joint-only examples for local error analysis."""
    with path.open("x", encoding="utf8") as stream:
        for finding in report.findings:
            selected = set(finding.joint_only_rows)
            if selected:
                for case in plan.cases(finding.edits):
                    if case.row in selected:
                        stream.write(
                            json.dumps({"edits": finding.edits, **asdict(case)}) + "\n"
                        )
