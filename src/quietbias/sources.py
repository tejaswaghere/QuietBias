"""Binary source-only baseline and within-source ranking on a separate split."""

import csv
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import groupby
from math import fsum, isfinite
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
class GroupErrors:
    rows: int
    groups: int
    errors: int
    groups_with_errors: int
    most_errors_in_one_group: int
    row_rate: float
    mean_group_rate: float
    omit_one_min: float | None
    omit_one_max: float | None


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
    mixed_source_groups: int
    matched_pairs: int
    matched_model_auc: float | None
    threshold: float | None
    misses: GroupErrors | None
    false_alarms: GroupErrors | None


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


def _errors(rows: list[SourceRow], label: int, threshold: float) -> GroupErrors:
    # Accumulate one count per declared unit, even if it spans sources.
    counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for row in rows:
        if row.label == label and row.score is not None:
            cell = counts[row.group]
            cell[0] += 1
            cell[1] += int((row.score >= threshold) != label)
    n = sum(size for size, _ in counts.values())
    errors = sum(k for _, k in counts.values())
    remaining = [(errors - k) / (n - size) for size, k in counts.values() if size < n]
    return GroupErrors(
        rows=n,
        groups=len(counts),
        errors=errors,
        groups_with_errors=sum(k > 0 for _, k in counts.values()),
        most_errors_in_one_group=max(k for _, k in counts.values()),
        row_rate=errors / n,
        mean_group_rate=fsum(k / size for size, k in counts.values()) / len(counts),
        omit_one_min=min(remaining, default=None),
        omit_one_max=max(remaining, default=None),
    )


def _twice_credit(block: list[SourceRow]) -> int:
    """Count two points per correctly ranked pair and one per tie."""
    ordered = sorted((r.score, r.label) for r in block)
    lower_negatives = points = 0
    for _, tied in groupby(ordered, key=lambda item: item[0]):
        positives = negatives = 0
        for _, label in tied:
            positives += label
            negatives += 1 - label
        points += positives * (2 * lower_negatives + negatives)
        lower_negatives += negatives
    return points


def _ranking(
    blocks: Iterable[list[SourceRow]], scored: bool
) -> tuple[int, int, float | None]:
    mixed = pairs = 0
    credit = 0
    for block in blocks:
        k = sum(r.label for r in block)
        weight = k * (len(block) - k)
        if weight:
            mixed += 1
            pairs += weight
            if scored:
                credit += _twice_credit(block)
    return mixed, pairs, credit / (2 * pairs) if scored and pairs else None


def audit_sources(
    train: Iterable[SourceRow],
    evaluation: Iterable[SourceRow],
    *,
    threshold: float | None = None,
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
    if threshold is not None and (
        not scored or isinstance(threshold, bool) or not isfinite(threshold)
    ):
        raise ValueError("A finite threshold requires evaluation scores")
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
    mixed, pairs, within = _ranking(blocks.values(), scored)
    cells: dict[tuple[str, str], list[SourceRow]] = defaultdict(list)
    for row in test:
        cells[row.source, row.group].append(row)
    matched, count, auc = _ranking(cells.values(), scored)
    return SourceReport(
        n=n,
        positives=pos,
        sources=len(blocks),
        unseen_rows=sum(r.source not in known for r in test),
        source_correct=tp + tn,
        source_balanced_accuracy=(tp / pos + tn / (n - pos)) / 2,
        source_auc=float(roc_auc_score(labels, baseline)),
        mixed_sources=mixed,
        within_pairs=pairs,
        total_pairs=pos * (n - pos),
        model_auc=_auc(test) if scored else None,
        within_model_auc=within,
        mixed_source_groups=matched,
        matched_pairs=count,
        matched_model_auc=auc,
        threshold=threshold,
        misses=_errors(test, 1, threshold) if threshold is not None else None,
        false_alarms=_errors(test, 0, threshold) if threshold is not None else None,
    )
