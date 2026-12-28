"""Leave one UCI video out. No raw comments or author names in reports."""

import csv
import io
import json
import re
import sys
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from scipy.special import expit

from benchmarks.punctuation import classifier, normalize
from quietbias.measurement import Prediction, interaction, metrics

DIGEST = "bd6182891adb3cfc8334b82c062176dfbebc563bf0ba07e31c2645f916865a0a"


@dataclass(frozen=True)
class Comment:
    video: str
    author: str
    text: str
    label: int

    @property
    def key(self) -> str:
        return " ".join(normalize(self.text).split())


def load(path: Path) -> list[Comment]:
    if sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Unexpected UCI YouTube archive digest")
    rows = []
    with ZipFile(path) as z:
        for name in sorted(z.namelist()):
            if name.startswith("Youtube") and name.endswith(".csv"):
                for row in csv.DictReader(
                    io.StringIO(z.read(name).decode("utf-8-sig"))
                ):
                    rows.append(
                        Comment(
                            Path(name).stem,
                            row["AUTHOR"].strip().casefold(),
                            row["CONTENT"],
                            int(row["CLASS"]),
                        )
                    )
    if (
        len(rows) != 1956
        or len({r.video for r in rows}) != 5
        or {r.label for r in rows} != {0, 1}
    ):
        raise ValueError("Unexpected dataset layout")
    return rows


def split(rows: list[Comment], video: str) -> tuple[list[Comment], list[Comment]]:
    test = [r for r in rows if r.video == video]
    authors = {r.author for r in test if r.author}
    texts = {r.key for r in test}
    train = [
        r
        for r in rows
        if r.video != video and r.author not in authors and r.key not in texts
    ]
    if not test or not train:
        raise ValueError("Need held-out and training videos")
    return train, test


def probe(train: list[Comment], test: list[Comment], mode: str) -> dict:
    model = classifier("character" if mode == "case_sensitive" else mode)
    if mode == "case_sensitive":
        model.set_params(tfidfvectorizer__lowercase=False)
    model.fit([r.text for r in train], [r.label for r in train])
    y = np.array([r.label for r in test])
    x = [r.text for r in test]
    lower = [s.lower() for s in x]
    punct = [re.sub(r"([!?])\1+", r"\1", s) for s in x]
    both = [normalize(s) for s in x]
    outputs = []
    effects = {}
    for key, batch in zip(
        ("original", "lower", "punctuation", "both"),
        (x, lower, punct, both),
        strict=True,
    ):
        score = model.decision_function(batch)
        p = Prediction(expit(score), (score > 0).astype(int), score)
        outputs.append(p)
        changed = np.array(batch) != np.array(x)
        effects[key] = {
            **metrics(y, outputs[0], p),
            "affected": int(changed.sum()),
            "affected_flip_rate": float((p.label != outputs[0].label)[changed].mean())
            if changed.any()
            else None,
        }
    base, a, b, ab = outputs
    eligible = (np.array(x) != np.array(lower)) & (np.array(x) != np.array(punct))
    joint_only = (
        (base.label == a.label) & (base.label == b.label) & (base.label != ab.label)
    )
    return {
        "effects": effects,
        "both_applicable": int(eligible.sum()),
        "joint_only_flips": int((eligible & joint_only).sum()),
        "mean_abs_contrast": interaction(*outputs),
        "calls": len(outputs),
        "rows": len(y) * len(outputs),
    }


def main(path: Path) -> None:
    start = perf_counter()
    rows = load(Path("data/youtube.zip"))
    folds = {}
    for video in sorted({r.video for r in rows}):
        train, test = split(rows, video)
        folds[video] = {
            "train": len(train),
            "test": len(test),
            "excluded": len(rows) - len(test) - len(train),
            "models": {
                m: probe(train, test, m)
                for m in ("word", "case_sensitive", "normalized_character")
            },
        }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {"source": DIGEST, "folds": folds, "seconds": perf_counter() - start},
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf8",
    )
    for m in ("word", "case_sensitive", "normalized_character"):
        runs = [f["models"][m] for f in folds.values()]
        print(
            m,
            [round(r["effects"]["original"]["accuracy"], 4) for r in runs],
            sum(
                r["effects"]["original"]["accuracy"] * r["effects"]["original"]["n"]
                for r in runs
            )
            / len(rows),
            [
                sum(r["effects"][k]["flips"] for r in runs)
                for k in ("lower", "punctuation", "both")
            ],
            sum(r["both_applicable"] for r in runs),
            sum(r["joint_only_flips"] for r in runs),
        )


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "artifacts/youtube.json"))
