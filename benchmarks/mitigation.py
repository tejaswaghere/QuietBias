"""Stress-test word suppression against retraining with in-domain examples."""

import csv
import json
import sys
from collections import Counter
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks import sms, youtube
from benchmarks.confounding import remove
from benchmarks.cross_channel import key, sms_splits
from benchmarks.punctuation import classifier
from benchmarks.slices import unique
from quietbias import Example, compare_decisions
from quietbias.discovery import features

DIGEST = "68f464b4276d6c7e6967fccadb48e443cf3330dd529bd750ff237db98c33d08e"
WORDS = ("to", "you")


def generated(path: Path, blocked: set[str]) -> tuple[list[Example], dict]:
    if sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Unexpected Mendeley CSV")
    labels = {}
    bodies = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            text = row["TEXT"]
            name = row["LABEL"]
            if name not in ("ham", "spam", "smishing") or not text.strip():
                raise ValueError("Unexpected label or empty message")
            k = key(text)
            labels.setdefault(k, set()).add(name)
            bodies[k] = text
    chosen = [
        (bodies[k], next(iter(v)))
        for k, v in labels.items()
        if len(v) == 1 and k not in blocked
    ]
    return [Example(text, int(name != "ham"), 0) for text, name in chosen], dict(
        Counter(name for _, name in chosen)
    )


def summarize(
    y: np.ndarray, old: np.ndarray, new: np.ndarray, pair: np.ndarray
) -> dict:
    result = {}
    for name, mask in [
        ("all", np.ones(len(y), dtype=bool)),
        ("ham", y == 0),
        ("spam", y == 1),
        ("pair_ham", pair & (y == 0)),
        ("pair_spam", pair & (y == 1)),
    ]:
        result[name] = (
            asdict(compare_decisions(y[mask], old[mask], new[mask]))
            if mask.any()
            else None
        )
    return result


def main(path: Path) -> None:
    start = perf_counter()
    comments = youtube.load(Path("data/youtube.zip"))
    splits = sms_splits(comments)
    target_train = [r for sample in splits[1::2] for r in sample]
    target_test = [r for sample in splits[::2] for r in sample]
    disallowed = {key(t) for t in sms.corpus(Path("data/sms.zip"))[0]} | {
        key(r.text) for r in comments
    }
    external, counts = generated(Path("data/balanced.csv"), disallowed)
    video = sorted({c.video for c in comments})[2]
    source = unique([[r for r in comments if r.video != video]])[0]
    base = classifier("word").fit([r.text for r in source], [r.label for r in source])
    stripped = classifier("word").fit(
        [remove(r.text, WORDS) for r in source], [r.label for r in source]
    )
    local = classifier("word").fit(
        [r.text for r in target_train], [r.label for r in target_train]
    )
    result = {
        "source_train": len(source),
        "local_train": len(target_train),
        "external_counts": counts,
        "video": video,
    }
    print(counts)
    for name, rows in [("sms", target_test), ("generated", external)]:
        x = [r.text for r in rows]
        y = np.array([r.label for r in rows])
        pair = np.array([features(t).issuperset({"gram:to", "gram:you"}) for t in x])
        modified = [remove(t, WORDS) for t in x]
        old = base.predict(x)
        result[name] = {}
        for mode, new in [
            ("suppress", base.predict(modified)),
            ("retrain", stripped.predict(modified)),
            ("in_domain", local.predict(x)),
        ]:
            report = summarize(y, old, new, pair)
            result[name][mode] = report
            print(
                name,
                mode,
                [
                    (
                        k,
                        r["n"],
                        r["errors_before"],
                        r["errors_after"],
                        r["fixed"],
                        r["broken"],
                    )
                    for k, r in report.items()
                    if r
                ],
            )
    result.update(
        calls=8,
        rows=4 * (len(external) + len(target_test)),
        seconds=perf_counter() - start,
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "artifacts/mitigation.json"))
