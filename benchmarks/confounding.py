"""Follow frozen SMS signals through standardization and direct model probes."""

import json
import re
import sys
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline, make_pipeline

from benchmarks import youtube
from benchmarks.cross_channel import sms_splits
from benchmarks.punctuation import classifier
from benchmarks.slices import unique
from quietbias import Example, adjust_errors, length_band
from quietbias.discovery import features

LEADS = ((0, ("the", "i")), (2, ("to", "you")))


def remove(text: str, words: tuple[str, ...]) -> str:
    return re.sub(
        r"\b(?:" + "|".join(map(re.escape, words)) + r")\b",
        " ",
        text,
        flags=re.IGNORECASE,
    )


def changes(base: np.ndarray, edits: list[np.ndarray]) -> dict:
    flips = [(z > 0) != (base > 0) for z in edits]
    return {
        "flips": [int(f.sum()) for f in flips],
        "joint_only": int((flips[2] & ~flips[0] & ~flips[1]).sum()),
        "mean_logit_shift": [float((z - base).mean()) for z in edits],
        "mean_abs_shift": [float(np.abs(z - base).mean()) for z in edits],
        "false_positives": [int((z > 0).sum()) for z in edits],
    }


def probe(
    model: Pipeline, texts: list[str], base: np.ndarray, words: tuple[str, str]
) -> dict:
    vectorizer, lr = model.steps[0][1], model.steps[1][1]
    x = vectorizer.transform(texts)
    columns = [vectorizer.vocabulary_.get(w) for w in words]
    contributions = [
        x[:, j].toarray().ravel() * lr.coef_[0, j]
        if j is not None
        else np.zeros(len(texts))
        for j in columns
    ]
    a, b = contributions
    direct = [base - a, base - b, base - a - b]
    removed = [
        model.decision_function([remove(t, subset) for t in texts])
        for subset in [(words[0],), (words[1],), words]
    ]
    # Append a token outside the fitted vocabulary as a negative control.
    ghost = "qbabsenttermxyz"
    if ghost in vectorizer.vocabulary_:
        raise ValueError("Control token appeared in training")
    control = model.decision_function([t + " " + ghost for t in texts])
    if not np.allclose(control, base, rtol=0, atol=1e-12):
        raise AssertionError("Out-of-vocabulary control affected the model")
    return {
        "rows": len(texts),
        "calls": 4,
        "scored_rows": 4 * len(texts),
        "active": [j is not None for j in columns],
        "original_false_positives": int((base > 0).sum()),
        "feature_zero": changes(base, direct),
        "word_removal": changes(base, removed),
        "control_flips": int(((control > 0) != (base > 0)).sum()),
    }


def score(
    model: Pipeline, rows: list[Example], words: tuple[str, str], topics: Pipeline
) -> dict:
    texts = [r.text for r in rows]
    logits = model.decision_function(texts)
    examples = [
        Example(r.text, r.label, int(z > 0)) for r, z in zip(rows, logits, strict=True)
    ]
    legitimate = [r for r in examples if r.label == 0]
    cues = tuple("gram:" + w for w in words)
    selected = [
        i
        for i, r in enumerate(examples)
        if r.label == 0 and features(r.text).issuperset(cues)
    ]
    topic_ids = topics.predict([r.text for r in legitimate])
    lookup = {r.text: int(t) for r, t in zip(legitimate, topic_ids, strict=True)}
    adjustments = {}
    for name, group in [
        ("label", lambda r: r.label),
        ("length", length_band),
        ("topic", lambda r: lookup[r.text]),
        ("joint", lambda r: (length_band(r), lookup[r.text])),
    ]:
        adjustments[name] = asdict(
            adjust_errors(
                examples if name == "label" else legitimate,
                cues,
                group_by=group,
                min_support=5,
            )
        )
    return {
        "rows": len(rows),
        "legitimate": len(legitimate),
        "adjustments": adjustments,
        "probe": probe(model, [texts[i] for i in selected], logits[selected], words),
    }


def main(path: Path) -> None:
    start = perf_counter()
    comments = youtube.load(Path("data/youtube.zip"))
    splits = sms_splits(comments)
    videos = sorted({r.video for r in comments})
    replication = [r for block in splits[::2] for r in block]
    calibration = [r.text for block in splits[1::2] for r in block]
    topics = make_pipeline(
        TfidfVectorizer(min_df=5, stop_words=["the", "i", "to", "you"]),
        KMeans(n_clusters=4, random_state=919, n_init=10),
    )
    topics.fit(calibration)
    results = []
    for index, words in LEADS:
        train = unique([[r for r in comments if r.video != videos[index]]])[0]
        model = classifier("word").fit(
            [r.text for r in train], [r.label for r in train]
        )
        for name, rows in [
            ("prior", splits[2 * index + 1]),
            ("replication", replication),
        ]:
            result = score(model, rows, words, topics)
            results.append(
                {"words": words, "video": videos[index], "split": name, **result}
            )
            print(
                words,
                name,
                [
                    (
                        k,
                        v["retained_rows"],
                        *[
                            round(v[m]["gap"], 3) if v[m]["gap"] is not None else None
                            for m in ("original", "retained")
                        ],
                        v["adjusted_gap"],
                    )
                    for k, v in result["adjustments"].items()
                ],
            )
            print(result["probe"])
    report = {
        "runs": results,
        "calls": sum(1 + r["probe"]["calls"] for r in results),
        "scored_rows": sum(r["rows"] + r["probe"]["scored_rows"] for r in results),
        "seconds": perf_counter() - start,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "artifacts/confounding.json"))
