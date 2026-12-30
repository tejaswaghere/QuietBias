"""Label-blind overlap audit for two document collections."""

import json
import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field

Tokens = tuple[str, ...]


@dataclass(frozen=True)
class OverlapReport:
    reference_rows: int
    evaluation_rows: int
    threshold: float
    direct: dict[str, int]
    linked_rows: int
    groups: int
    repeated_rows: int
    largest_group: int
    group_ids: tuple[int, ...] = field(repr=False)
    linked: tuple[bool, ...] = field(repr=False)
    reasons: tuple[str | None, ...] = field(repr=False)

    def to_json(self) -> str:
        return (
            json.dumps(
                {
                    k: v
                    for k, v in vars(self).items()
                    if k not in ("group_ids", "linked", "reasons")
                },
                indent=2,
                allow_nan=False,
            )
            + "\n"
        )


def _signature(text: str) -> tuple[str, Tokens, frozenset[Tokens]]:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Supply nonblank strings")
    normalized = " ".join(re.sub(r"([!?])\1+", r"\1", text.casefold()).split())
    masked = re.sub(r"(?:https?://|www\.)\S+", " <url> ", normalized)
    masked = re.sub(r"\d+", " <num> ", masked)
    tokens = tuple(re.findall(r"<url>|<num>|\w+", masked))
    if len(tokens) < 6:
        return normalized, (), frozenset()
    return (
        normalized,
        tokens,
        frozenset(tokens[i : i + 3] for i in range(len(tokens) - 2)),
    )


def audit_overlap(
    reference: Sequence[str], evaluation: Sequence[str], *, threshold: float = 0.8
) -> OverlapReport:
    """Count reference matches and connect similar evaluation rows transitively."""
    if any(isinstance(s, (str, bytes)) or not len(s) for s in (reference, evaluation)):
        raise ValueError("Require two nonempty text collections")
    if type(threshold) not in (int, float) or not 0 < threshold <= 1:
        raise ValueError("Use a similarity threshold in (0, 1]")
    parents = list(range(len(evaluation)))

    def root(i: int) -> int:
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    exact: dict[str, int] = {}
    local: dict[str, int] = {}
    templates: dict[Tokens, int] = {}
    # One posting per distinct template per side is enough. Templates with the
    # same masked words have identical neighbors, including transitive links.
    local_templates: dict[Tokens, int] = {}
    postings: dict[Tokens, list[int]] = defaultdict(list)
    sizes: dict[int, int] = {}
    reasons: list[str | None] = [None] * len(evaluation)

    def match(i: int, j: int, reason: str) -> None:
        if j < 0:
            if reasons[i] is None:
                reasons[i] = reason
        else:
            a, b = root(i), root(j)
            parents[max(a, b)] = min(a, b)

    for texts, source in [(reference, True), (evaluation, False)]:
        for row, text in enumerate(texts):
            i = -row - 1 if source else row
            normalized, tokens, grams = _signature(text)
            if not source:
                if normalized in local:
                    match(i, local[normalized], "normalized")
                local.setdefault(normalized, i)
                if normalized in exact:
                    match(i, exact[normalized], "normalized")
                if tokens in templates:
                    match(i, templates[tokens], "template")
                if tokens in local_templates:
                    first = local_templates[tokens]
                    match(i, first, "template")
                    if reasons[i] is None:
                        reasons[i] = reasons[first]
                    continue
                if tokens:
                    local_templates[tokens] = i
                shared = Counter(j for g in grams for j in postings.get(g, ()))
                for j, n in shared.items():
                    if n / (len(grams) + sizes[j] - n) >= threshold:
                        match(i, j, "near")
            if source:
                exact.setdefault(normalized, i)
                if tokens in templates:
                    continue
                if tokens:
                    templates[tokens] = i
            if tokens:
                sizes[i] = len(grams)
                for g in grams:
                    postings[g].append(i)
    ids = tuple(root(i) for i in range(len(parents)))
    touched = {k for k, r in zip(ids, reasons, strict=True) if r}
    linked = tuple(k in touched for k in ids)
    counts = Counter(ids)
    return OverlapReport(
        len(reference),
        len(evaluation),
        threshold,
        {k: reasons.count(k) for k in ("normalized", "template", "near")},
        sum(linked),
        len(counts),
        len(ids) - len(counts),
        max(counts.values()),
        ids,
        linked,
        tuple(reasons),
    )
