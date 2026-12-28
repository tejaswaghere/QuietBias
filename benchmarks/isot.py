"""Offline preflight for the original article split. Never loads a model."""

import argparse
import csv
import json
import re
from collections import Counter
from hashlib import sha256
from pathlib import Path

from scipy.stats import fisher_exact

CREDIT = re.compile(r"^[^()\r\n]{0,100}\(Reuters\)\s*[-–—]\s*", re.IGNORECASE)


def key(value: str) -> str:
    return sha256(" ".join(value.casefold().split()).encode()).hexdigest()


def inspect_split(path: Path) -> tuple[dict, dict[str, set[str]], dict[str, str]]:
    title_body = set()
    body_only = set()
    labels = {}
    counts = Counter()
    credits = Counter()
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        headers = reader.fieldnames or []
        if len(set(headers)) != len(headers) or not {"title", "text", "label"} <= set(
            headers
        ):
            raise ValueError(
                "Require unique CSV headers including title, text and label"
            )
        for row in reader:
            if None in row or any(row[k] is None for k in headers):
                raise ValueError(f"Malformed article ending at line {reader.line_num}")
            title, body, label = (row[k].strip() for k in ("title", "text", "label"))
            if not body or not label:
                raise ValueError(f"Missing text or label at line {reader.line_num}")
            identity = key(title) + "." + key(body)
            if identity in labels and labels[identity] != label:
                raise ValueError("Conflicting labels for duplicate article")
            labels[identity] = label
            counts[label] += 1
            credits[label] += int(bool(CREDIT.match(body)))
            title_body.add(identity)
            body_only.add(key(body))
    if len(counts) != 2:
        raise ValueError("Need two label values per split")
    table = [[credits[k], counts[k] - credits[k]] for k in sorted(counts)]
    total = counts.total()
    report = {
        "n": total,
        "class_counts": dict(counts),
        "credit_counts": dict(credits),
        "credit_fisher_p": float(fisher_exact(table).pvalue)
        if 0 < credits.total() < total
        else None,
        "duplicate_articles": total - len(title_body),
        "duplicate_bodies": total - len(body_only),
        "sha256": sha256(path.read_bytes()).hexdigest(),
    }
    return report, {"article": title_body, "body": body_only}, labels


def audit(train: Path, test: Path) -> dict:
    a, keys_a, labels_a = inspect_split(train)
    b, keys_b, labels_b = inspect_split(test)
    if set(a["class_counts"]) != set(b["class_counts"]):
        raise ValueError("Label codes differ across splits")
    overlap = {k: len(keys_a[k] & keys_b[k]) for k in keys_a}
    conflicts = sum(
        labels_a[i] != labels_b[i] for i in keys_a["article"] & keys_b["article"]
    )
    return {
        "train": a,
        "test": b,
        "overlap": overlap,
        "conflicting_articles": conflicts,
        "status": "review_overlap" if any(overlap.values()) else "no_exact_overlap",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("test", type=Path)
    args = parser.parse_args()
    try:
        report = audit(args.train, args.test)
    except (OSError, ValueError, csv.Error) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, allow_nan=False))
    return int(report["status"] == "review_overlap")


if __name__ == "__main__":
    raise SystemExit(main())
