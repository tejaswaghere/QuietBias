"""UCI SMS Spam Collection, controlled metadata injection and mitigation."""

import json
import sys
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from scipy.special import expit
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

from quietbias.controls import interval
from quietbias.discovery import features, screen
from quietbias.envelope import FIELDS, swap, wrap
from quietbias.measurement import Prediction, interaction, metrics

DIGEST = "1587ea43e58e82b14ff1f5425c88e17f8496bfcdb67a583dbff9eefaF9963ce3".lower()


def corpus(path: Path) -> tuple[list[str], np.ndarray]:
    if sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Unexpected UCI archive digest")
    unique = {}
    with ZipFile(path) as archive:
        for line in archive.read("SMSSpamCollection").decode().splitlines():
            label, text = line.split("\t", 1)
            key = " ".join(text.casefold().split())
            if key in unique and unique[key][1] != label:
                raise ValueError("Conflicting labels")
            unique.setdefault(key, (text, label))
    return [v[0] for v in unique.values()], np.array(
        [int(v[1] == "spam") for v in unique.values()]
    )


def inject(bodies: list[str], y: np.ndarray, rng: np.random.Generator) -> list[str]:
    bits = rng.integers(2, size=(len(y), 4))
    bits[:, 0] = y ^ (rng.random(len(y)) < 0.04)
    bits[:, 1] = bits[:, 0] ^ (rng.random(len(y)) < 0.08)
    return [wrap(s, tuple(b)) for s, b in zip(bodies, bits, strict=True)]


def summary(docs: list[str], y: np.ndarray) -> dict:
    findings = screen(docs, y, 15)
    return {
        "tested": len(findings),
        "by_significant": sum(f.by <= 0.05 for f in findings),
        "fields": [
            {
                "id": f.feature,
                "rank": i,
                "support": len(f.rows),
                "delta": f.risk_difference,
                "mi": f.mi_nats,
                "p": f.p,
                "bh": f.bh,
                "by": f.by,
            }
            for i, f in enumerate(findings, 1)
            if f.feature.startswith("field:")
            and f.feature.split("=")[0][6:] in {s.lower() for s in FIELDS}
        ],
    }


def trial(bodies: list[str], labels: np.ndarray, seed: int) -> dict:
    streams = np.random.SeedSequence([333, seed]).spawn(6)
    remaining, test = train_test_split(
        np.arange(len(labels)), test_size=0.2, random_state=seed, stratify=labels
    )
    train, other = train_test_split(
        remaining, test_size=0.375, random_state=seed, stratify=labels[remaining]
    )
    discover, replicate = train_test_split(
        other, test_size=0.5, random_state=seed, stratify=labels[other]
    )
    indices = [train, discover, replicate, test]
    train_docs, disc, rep, original = [
        inject([bodies[i] for i in ix], labels[ix], np.random.default_rng(r))
        for ix, r in zip(indices, streams[:4], strict=True)
    ]
    screens = [
        summary(disc, labels[discover]),
        summary(rep, labels[replicate]),
        summary(disc, np.random.default_rng(streams[4]).permutation(labels[discover])),
    ]
    variants = {"original": original}
    collateral = {}
    for name, cols in [
        ("A", FIELDS[:1]),
        ("B", FIELDS[1:2]),
        ("AB", FIELDS[:2]),
        ("control", FIELDS[2:]),
    ]:
        revisions = [swap(t, cols) for t in original]
        if any(r.rejection for r in revisions):
            raise ValueError("Unexpected invalid envelope")
        variants[name] = [r.modified for r in revisions]
        collateral[name] = sum(
            len(
                [
                    f
                    for f in features(r.original) ^ features(r.modified)
                    if not f.startswith("field:")
                ]
            )
            for r in revisions
        )
    runs = {}
    for mode in ("full", "body_only"):

        def prepare(docs: list[str], strip: bool = mode == "body_only") -> list[str]:
            return [s.partition("\n\n")[2] for s in docs] if strip else docs

        classifier = make_pipeline(
            TfidfVectorizer(sublinear_tf=True), LogisticRegression(max_iter=1000)
        )
        classifier.fit(prepare(train_docs), labels[train])
        predictions = {}
        for key, docs in variants.items():
            scores = classifier.decision_function(prepare(docs))

            predictions[key] = Prediction(
                expit(scores), (scores > 0).astype(int), scores
            )
        base = predictions["original"]
        runs[mode] = {
            "effects": {
                k: metrics(labels[test], base, p) for k, p in predictions.items()
            },
            "contrast": interaction(
                base, predictions["A"], predictions["B"], predictions["AB"]
            ),
            "calls": len(predictions),
            "rows": len(predictions) * len(test),
        }
    return {
        "seed": seed,
        "sizes": [len(ix) for ix in indices],
        "screens": screens,
        "changed_nonfield_memberships": collateral,
        "runs": runs,
    }


def main(path: Path) -> None:
    start = perf_counter()
    texts, y = corpus(Path("data/sms.zip"))
    records = [trial(texts, y, seed) for seed in range(5)]
    estimates = {}
    for condition in ["original", "AB"]:
        estimates[condition] = interval(
            [
                r["runs"]["body_only"]["effects"][condition]["accuracy"]
                - r["runs"]["full"]["effects"][condition]["accuracy"]
                for r in records
            ]
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "source": DIGEST,
                "records": records,
                "body_minus_full_accuracy": estimates,
                "seconds": perf_counter() - start,
            },
            indent=2,
            allow_nan=False,
        ),
        encoding="utf8",
    )
    print(path, estimates)


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "artifacts/sms.json"))
