"""Frozen YouTube to SMS coverage study. No review file is required."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks import review, sms, youtube
from benchmarks.coverage import METHODS, compare
from benchmarks.punctuation import classifier, normalize
from benchmarks.slices import unique
from quietbias import Example


def key(text: str) -> str:
    return " ".join(normalize(text.casefold()).split())


def sms_splits(comments: list[youtube.Comment]) -> list[list[Example]]:
    texts, y = sms.corpus(Path("data/sms.zip"))
    seen = {key(r.text) for r in comments}
    seen.update(key(row["original"]) for row in review.sample(texts, y))
    rows = []
    for i in np.random.default_rng(918).permutation(len(texts)):
        k = key(texts[i])
        if k and k not in seen:
            seen.add(k)
            rows.append(Example(texts[i], int(y[i]), 0))
    if len(rows) < 5000:
        raise ValueError("Need ten disjoint samples of 500")
    return [rows[i : i + 500] for i in range(0, 5000, 500)]


def run(
    comments: list[youtube.Comment], video: str, ref: list[Example], test: list[Example]
) -> dict:
    train, dev = unique(
        [
            [r for r in comments if r.video != video],
            [r for r in comments if r.video == video],
        ]
    )
    model = classifier("word").fit([r.text for r in train], [r.label for r in train])

    def score(rows: list) -> list[Example]:
        labels = model.predict([r.text for r in rows])
        return [
            Example(r.text, r.label, int(p)) for r, p in zip(rows, labels, strict=True)
        ]

    discovery, verification = score(dev), score(test)
    return {
        "video": video,
        "train": len(train),
        "dev": len(dev),
        "coverage": len(ref),
        "test": len(test),
        "calls": 2,
        "rows": len(dev) + len(test),
        "sms_errors": sum(r.label != r.prediction for r in verification),
        "results": compare(
            [r.text for r in ref], discovery, verification, diagnostics=True
        ),
    }


def main(path: Path) -> None:
    start = perf_counter()
    comments = youtube.load(Path("data/youtube.zip"))
    splits = sms_splits(comments)
    runs = [
        run(comments, v, splits[2 * i], splits[2 * i + 1])
        for i, v in enumerate(sorted({c.video for c in comments}))
    ]
    for method in METHODS:
        print(
            method,
            [
                [r["results"][method][k] for k in ("supported", "positive", "holm")]
                for r in runs
            ],
        )
    print(sum(r["rows"] for r in runs), sum(r["sms_errors"] for r in runs))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {"runs": runs, "seconds": perf_counter() - start}, indent=2, allow_nan=False
        )
        + "\n",
        encoding="utf8",
    )


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "artifacts/cross-channel.json"))
