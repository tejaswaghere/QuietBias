"""Review-domain shift and controlled three-class metadata probes."""

import json
import sys
from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold

from benchmarks.punctuation import classifier, normalize
from quietbias import plan_text

DIGEST = "afc26626d710899948693e1a61405dce197f57ffa719fa1130d346b4cc095343"
SOURCES = ("amazon_cells", "imdb", "yelp")
FIELDS = ("route", "queue", "color", "batch")


@dataclass(frozen=True)
class Review:
    text: str
    source: int
    sentiment: int

    @property
    def key(self) -> str:
        return " ".join(normalize(self.text).split())


def load(path: Path) -> list[Review]:
    if sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Unexpected UCI Sentiment Labelled Sentences archive")
    rows = []
    with ZipFile(path) as z:
        for label, source in enumerate(SOURCES):
            raw = z.read(f"sentiment labelled sentences/{source}_labelled.txt")
            lines = raw.splitlines()
            if len(lines) != 1000:
                raise ValueError("Expected 1000 records per source")
            for line in lines:
                text, y = line.decode("utf8").rsplit("\t", 1)
                if not text.strip() or y.strip() not in ("0", "1"):
                    raise ValueError("Invalid sentiment record")
                rows.append(Review(text, label, int(y)))
    return rows


def performance(y: np.ndarray, pred: np.ndarray) -> dict:
    return {
        "n": len(y),
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro")),
    }


def sentiment(rows: list[Review], held_out: int, mode: str) -> dict:
    test = [r for r in rows if r.source == held_out]
    excluded = {r.key for r in test}
    train = [r for r in rows if r.source != held_out and r.key not in excluded]
    model = classifier(mode)
    if mode == "character":
        model.set_params(tfidfvectorizer__lowercase=False)
    model.fit([r.text for r in train], [r.sentiment for r in train])
    texts = [r.text for r in test]
    y = np.array([r.sentiment for r in test])
    variants = plan_text(texts, min_support=10)
    raw = variants.run(model.predict_proba)
    return {
        "train": len(train),
        "original": performance(y, model.predict(texts)),
        "original_calls": 1,
        "formatting": json.loads(raw.to_json()),
    }


def inject(rows: list[Review], rng: np.random.Generator, training: bool) -> list[str]:
    labels = np.array([r.source for r in rows])
    codes = rng.integers(3, size=(len(rows), 4))
    for i in (0, 1):
        codes[:, i] = (
            labels
            + np.where(rng.random(len(rows)) < 0.92, 0, rng.integers(1, 3, len(rows)))
        ) % 3
    if training:
        codes[rng.random(codes.shape) < 0.1] = -1
    return [
        " ".join(
            f"qb{field}{v}" for field, v in zip(FIELDS, values, strict=True) if v >= 0
        )
        + "\n"
        + row.text
        for values, row in zip(codes, rows, strict=True)
    ]


def drop(text: str, field: str) -> str:
    header, body = text.split("\n", 1)
    return (
        " ".join(
            token for token in header.split() if not token.startswith("qb" + field)
        )
        + "\n"
        + body
    )


def rotate(text: str) -> str:
    header, body = text.split("\n", 1)
    codes = header.split()
    for i in (0, 1):
        codes[i] = codes[i][:-1] + str((int(codes[i][-1]) + 1) % 3)
    return " ".join(codes) + "\n" + body


def paired_interval(keys: list[str], differences: list[int]) -> list[float]:
    """Resample normalized groups, conditional on fixed out-of-fold predictions."""
    _, group = np.unique(keys, return_inverse=True)
    sums = np.bincount(group, weights=differences)
    sizes = np.bincount(group)
    rng = np.random.default_rng(612)
    means = []
    for _ in range(2000):
        draw = rng.integers(len(sizes), size=len(sizes))
        means.append(sums[draw].sum() / sizes[draw].sum())
    return np.quantile(means, [0.025, 0.975]).tolist()


def fold(train: list[Review], test: list[Review], seed: int) -> tuple[dict, list[int]]:
    if {r.key for r in train} & {r.key for r in test}:
        raise ValueError("Normalized body leaked across splits")
    streams = np.random.SeedSequence([611, seed]).spawn(2)
    train_docs = inject(train, np.random.default_rng(streams[0]), True)
    original = inject(test, np.random.default_rng(streams[1]), False)
    rotated = [rotate(t) for t in original]
    edits = {name: lambda text, key=name: drop(text, key) for name in FIELDS}
    plan = plan_text(original, edits, min_support=10)
    y = np.array([r.source for r in test])
    results = {}
    differences = []
    for mode in ("full", "body_only"):

        def prepare(docs: list[str], strip: bool = mode == "body_only") -> list[str]:
            return [s.split("\n", 1)[1] for s in docs] if strip else docs

        model = classifier("word").fit(prepare(train_docs), [r.source for r in train])

        def predict(batch: list[str], estimator=model, transform=prepare) -> np.ndarray:
            return estimator.predict_proba(transform(batch))

        scan = plan.run(predict)

        def label_only(
            batch: list[str], estimator=model, transform=prepare
        ) -> np.ndarray:
            return estimator.predict(transform(batch))

        hard = plan.run(label_only, output="labels")
        for left, right in zip(scan.findings, hard.findings, strict=True):
            if (
                left.joint_only_rows != right.joint_only_rows
                or left.both_flips != right.both_flips
            ):
                raise AssertionError("Decision API disagrees with probability argmax")
        if mode == "full":
            signal = set(scan.findings[0].joint_only_rows)
            noise = set(scan.findings[-1].joint_only_rows)
            differences = [int(i in signal) - int(i in noise) for i in range(len(test))]
        results[mode] = {
            "original": performance(y, label_only(original)),
            "rotated": performance(y, label_only(rotated)),
            "scan": json.loads(scan.to_json()),
            "validation_calls": hard.calls + 2,
            "validation_rows": hard.evaluated_rows + 2 * len(test),
        }
    return {"seed": seed, "train": len(train), "models": results}, differences


def main(path: Path) -> None:
    start = perf_counter()
    rows = load(Path("data/sentences.zip"))
    groups = [r.key for r in rows]
    labels = [r.source for r in rows]
    splits = StratifiedGroupKFold(5, shuffle=True, random_state=611).split(
        groups, labels, groups
    )
    folds = []
    keys, differences = [], []
    for seed, (train, test) in enumerate(splits):
        record, diff = fold([rows[i] for i in train], [rows[i] for i in test], seed)
        folds.append(record)
        keys.extend(groups[i] for i in test)
        differences.extend(diff)
    domains = {
        s: {mode: sentiment(rows, i, mode) for mode in ("word", "character")}
        for i, s in enumerate(SOURCES)
    }
    result = {
        "digest": DIGEST,
        "counts": dict(Counter(labels)),
        "unique_groups": len(set(groups)),
        "routing": folds,
        "joint_only_signal_minus_noise_95": paired_interval(keys, differences),
        "sentiment": domains,
        "seconds": perf_counter() - start,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    for mode in ("full", "body_only"):
        models = [f["models"][mode] for f in folds]
        print(
            mode,
            [
                sum(m[k]["n"] * m[k]["accuracy"] for m in models) / len(rows)
                for k in ("original", "rotated")
            ],
        )
        for fs in zip(*(m["scan"]["findings"] for m in models), strict=True):
            print(
                fs[0]["edits"],
                [
                    sum(f[k] for f in fs)
                    for k in (
                        "eligible",
                        "a_flips",
                        "b_flips",
                        "both_flips",
                        "joint_only",
                    )
                ],
            )
    print(result["joint_only_signal_minus_noise_95"])
    for s, models in domains.items():
        for mode, r in models.items():
            print(
                s,
                mode,
                r["original"],
                [
                    (
                        f["eligible"],
                        f["a_flips"],
                        f["b_flips"],
                        f["both_flips"],
                        f["joint_only"],
                    )
                    for f in r["formatting"]["findings"]
                ],
            )


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "artifacts/reviews.json"))
