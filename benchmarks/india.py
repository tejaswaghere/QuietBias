"""External transfer with fixed classifiers and a label-blind overlap screen."""

import csv
import json
import sys
from collections import defaultdict
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks import sms, youtube
from benchmarks.confounding import LEADS, probe, remove
from benchmarks.cross_channel import sms_splits
from benchmarks.mitigation import DIGEST as GENERATED_DIGEST
from benchmarks.mitigation import WORDS, summarize
from benchmarks.punctuation import classifier
from benchmarks.slices import unique
from quietbias import Example, adjust_errors, audit_overlap, length_band
from quietbias.discovery import features

DIGEST = "e6a28126d1c4ec9d805a10cd89f2de2bb63650532102e9f35ab05c909c3a79f3"


def load(path: Path) -> tuple[list[str], np.ndarray]:
    if sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Unexpected Indian SMS CSV")
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if len(rows) != 2267 or any(
        r["Label"] not in ("spam", "ham") or not r["Msg"].strip() for r in rows
    ):
        raise ValueError("Unexpected label or message")
    return [r["Msg"] for r in rows], np.array([int(r["Label"] == "spam") for r in rows])


def reference(comments: list[youtube.Comment]) -> list[str]:
    path = Path("data/balanced.csv")
    if sha256(path.read_bytes()).hexdigest() != GENERATED_DIGEST:
        raise ValueError("Unexpected Mendeley CSV")
    with path.open(encoding="utf-8-sig", newline="") as f:
        generated = [r["TEXT"] for r in csv.DictReader(f)]
    return [c.text for c in comments] + sms.corpus(Path("data/sms.zip"))[0] + generated


def screen(
    prior: list[str], texts: list[str], labels: np.ndarray
) -> tuple[dict, np.ndarray, np.ndarray]:
    links = audit_overlap(prior, texts)
    groups = defaultdict(set)
    for group, label in zip(links.group_ids, labels, strict=True):
        groups[group].add(int(label))
    unlinked = ~np.array(links.linked)
    clean = unlinked & np.array([len(groups[g]) == 1 for g in links.group_ids])
    representative = clean & (np.array(links.group_ids) == np.arange(len(texts)))
    stats = json.loads(links.to_json())
    stats.update(
        conflicting_rows=int((unlinked & ~clean).sum()),
        representatives=int(representative.sum()),
    )
    return stats, clean, representative


def evaluate(
    x: list[str], y: np.ndarray, primary: np.ndarray, comments: list[youtube.Comment]
) -> dict:
    """Score all unlinked, consistent rows once. Subset decisions for the primary test."""
    videos = sorted({r.video for r in comments})
    leads = []
    calls = cost = 0
    for index, words in LEADS:
        train = unique([[r for r in comments if r.video != videos[index]]])[0]
        model = classifier("word").fit(
            [r.text for r in train], [r.label for r in train]
        )
        logits = model.decision_function(x)
        calls += 1
        cost += len(x)
        cues = tuple("gram:" + w for w in words)
        pairs = np.array([features(t).issuperset(cues) for t in x])
        legitimate = primary & (y == 0)
        rows = [
            Example(x[i], 0, int(logits[i] > 0)) for i in np.flatnonzero(legitimate)
        ]
        gap = adjust_errors(rows, cues, group_by=length_band, min_support=5)
        ids = np.flatnonzero(legitimate & pairs)
        effect = (
            probe(model, [x[i] for i in ids], logits[ids], words) if len(ids) else None
        )
        if effect:
            calls += effect["calls"]
            cost += effect["scored_rows"]
        leads.append(
            {
                "words": words,
                "video": videos[index],
                "gap": asdict(gap),
                "probe": effect,
            }
        )
        if words == WORDS:
            base, old, source, pair = model, (logits > 0).astype(int), train, pairs
    splits = sms_splits(comments)
    target = [r for block in splits[1::2] for r in block]
    local = classifier("word").fit([r.text for r in target], [r.label for r in target])
    stripped = classifier("word").fit(
        [remove(r.text, WORDS) for r in source], [r.label for r in source]
    )
    modified = [remove(t, WORDS) for t in x]
    policies = {
        "suppress": base.predict(modified),
        "retrain": stripped.predict(modified),
        "uci": local.predict(x),
    }
    comparisons = {}
    for name, keep in [
        ("primary", primary),
        ("including_repeats", np.ones(len(x), dtype=bool)),
    ]:
        comparisons[name] = {
            method: summarize(y[keep], old[keep], new[keep], pair[keep])
            for method, new in policies.items()
        }
    return {
        "leads": leads,
        "comparisons": comparisons,
        "calls": calls + 3,
        "scored_rows": cost + 3 * len(x),
    }


def main(path: Path) -> None:
    start = perf_counter()
    comments = youtube.load(Path("data/youtube.zip"))
    texts, labels = load(Path("data/india.csv"))
    stats, keep, primary = screen(reference(comments), texts, labels)
    print(stats)
    report = evaluate(
        [texts[i] for i in np.flatnonzero(keep)], labels[keep], primary[keep], comments
    )
    report.update(screen=stats, seconds=perf_counter() - start)
    print(report["calls"], report["scored_rows"])
    for lead in report["leads"]:
        print(
            lead["words"],
            lead["gap"]["original"],
            lead["gap"]["adjusted_gap"],
            lead["probe"] and lead["probe"]["word_removal"],
        )
    for name, methods in report["comparisons"].items():
        for method, values in methods.items():
            print(
                name,
                method,
                [
                    (k, v["n"], v["errors_before"], v["errors_after"])
                    for k, v in values.items()
                    if v
                ],
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "artifacts/india.json"))
