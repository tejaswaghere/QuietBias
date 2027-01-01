"""Binary source-only baseline and within-source ranking on a separate split."""

import csv
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

from sklearn.metrics import roc_auc_score


@dataclass(frozen=True)
class SourceRow:
    id: str
    group: str
    source: str
    label: int
    score: float | None = None


@dataclass(frozen=True)
class SourceReport:
    n: int
    positives: int
    sources: int
    unseen_rows: int
    source_correct: int
    source_balanced_accuracy: float
    source_auc: float
    mixed_sources: int
    within_pairs: int
    total_pairs: int
    model_auc: float | None
    within_model_auc: float | None


def read_sources(path: Path) -> list[SourceRow]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        header = reader.fieldnames or []
        if len(header) != len(set(header)) or not {
            "id",
            "group",
            "source",
            "label",
        } <= set(header):
            raise ValueError("Require unique headers including id,group,source,label")
        rows = []
        for r in reader:
            if None in r or None in r.values() or r["label"] not in ("0", "1"):
                raise ValueError(f"Invalid source row on line {reader.line_num}")
            try:
                score = float(r["score"]) if "score" in r else None
            except ValueError:
                raise ValueError(f"Invalid score on line {reader.line_num}") from None
            rows.append(
                SourceRow(r["id"], r["group"], r["source"], int(r["label"]), score)
            )
        return rows


def _partition(rows: Iterable[SourceRow], ids: set[str]) -> dict[str, list[SourceRow]]:
    parts = defaultdict(list)
    labels = set()
    for row in rows:
        if any(
            not isinstance(x, str) or not x.strip() or x != x.strip()
            for x in (row.id, row.group, row.source)
        ):
            raise ValueError(
                "Use nonempty IDs, groups and sources without outer whitespace"
            )
        if row.id in ids:
            raise ValueError("Duplicate ID within or across splits")
        ids.add(row.id)
        if type(row.label) is not int or row.label not in (0, 1):
            raise ValueError("Use integer labels 0 and 1")
        if row.score is not None and (
            isinstance(row.score, bool) or not isfinite(row.score)
        ):
            raise ValueError("Require finite numeric scores")
        labels.add(row.label)
        parts[row.source].append(row)
    if len(labels) != 2:
        raise ValueError("Both classes required on each split")
    return parts


def _auc(rows: list[SourceRow]) -> float:
    return float(roc_auc_score([r.label for r in rows], [r.score for r in rows]))


def audit_sources(
    train: Iterable[SourceRow], evaluation: Iterable[SourceRow]
) -> SourceReport:
    """Use only training labels for source prevalence and unknown-source fallback."""
    fit, test = list(train), list(evaluation)
    ids: set[str] = set()
    known = _partition(fit, ids)
    blocks = _partition(test, ids)
    if {r.group for r in fit}.intersection(r.group for r in test):
        raise ValueError("Group overlap across splits")
    scored = test[0].score is not None
    if any((r.score is not None) != scored for r in test):
        raise ValueError("Supply scores for all evaluation rows or none")
    rates = {s: sum(r.label for r in block) / len(block) for s, block in known.items()}
    prior = sum(r.label for r in fit) / len(fit)
    baseline = [rates.get(r.source, prior) for r in test]
    labels = [r.label for r in test]
    n = len(test)
    pos = sum(labels)
    tp = tn = 0
    for y, p in zip(labels, baseline, strict=True):
        tp += int(y == 1 and p >= 0.5)
        tn += int(y == 0 and p < 0.5)
    mixed = pairs = 0
    credit = 0.0
    for block in blocks.values():
        k = sum(r.label for r in block)
        weight = k * (len(block) - k)
        if weight:
            mixed += 1
            pairs += weight
            if scored:
                credit += weight * _auc(block)
    return SourceReport(
        n,
        pos,
        len(blocks),
        sum(r.source not in known for r in test),
        tp + tn,
        (tp / pos + tn / (n - pos)) / 2,
        float(roc_auc_score(labels, baseline)),
        mixed,
        pairs,
        pos * (n - pos),
        _auc(test) if scored else None,
        credit / pairs if scored and pairs else None,
    )
