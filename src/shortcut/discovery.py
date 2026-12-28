"""Binary document features and support-filtered association screening."""

import re
from collections import defaultdict
from dataclasses import dataclass

import numpy as np
from scipy.stats import false_discovery_control, fisher_exact
from sklearn.metrics import mutual_info_score


@dataclass(frozen=True)
class Finding:
    feature: str
    rows: tuple[int, ...]
    risk_difference: float
    mi_nats: float
    p: float
    bh: float
    by: float


def features(text: str, max_order: int = 2) -> set[str]:
    if not isinstance(text, str) or not text.strip() or max_order < 1:
        raise ValueError("Supply nonblank text and positive n-gram order")
    tokens = re.findall(r"\w+", text.casefold())
    result = {
        "gram:" + " ".join(tokens[i : i + k])
        for k in range(1, max_order + 1)
        for i in range(len(tokens) - k + 1)
    }
    for field, value in re.findall(
        r"^([A-Za-z-]+): ([\w.-]+)$", text, flags=re.MULTILINE
    ):
        result.add(f"field:{field.casefold()}={value.casefold()}")
    if len(text) >= 160:
        result.add("style:long")
    if sum(c.isupper() for c in text) / len(text) > 0.25:
        result.add("style:uppercase")
    if sum(c.isdigit() for c in text) >= 5:
        result.add("style:digits")
    if re.search(r"[!?]{2,}", text):
        result.add("style:punctuation")
    return result


def screen(
    documents: list[str], labels: np.ndarray, min_support: int = 10, max_order: int = 2
) -> list[Finding]:
    """Index rows locally. Test one family after a label-blind support filter."""
    if min_support < 1 or labels.shape != (len(documents),) or set(labels) != {0, 1}:
        raise ValueError(
            "Require aligned data with both binary classes and positive support"
        )
    index = defaultdict(list)
    for i, doc in enumerate(documents):
        for feature in features(doc, max_order):
            index[feature].append(i)
    positive = int(labels.sum())
    results = []
    for name, rows in index.items():
        n = len(rows)
        rest = len(labels) - n
        if min(n, rest) < min_support:
            continue
        a = int(labels[rows].sum())
        c = positive - a
        table = np.array([[a, n - a], [c, rest - c]])
        results.append(
            (
                name,
                tuple(rows),
                a / n - c / rest,
                float(mutual_info_score(None, None, contingency=table)),
                float(fisher_exact(table).pvalue),
            )
        )
    if not results:
        return []
    p = [r[-1] for r in results]
    tests = [
        Finding(*r, float(bh), float(by))
        for r, bh, by in zip(
            results,
            false_discovery_control(p),
            false_discovery_control(p, method="by"),
            strict=True,
        )
    ]
    return sorted(tests, key=lambda r: (r.p, -abs(r.risk_difference), r.feature))
