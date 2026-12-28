"""Directly evaluate only accepted edits, with no metadata injection."""

import json
import re
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.special import expit
from scipy.stats import binomtest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline, make_pipeline

from benchmarks.review import sample, validate
from benchmarks.sms import DIGEST, corpus
from quietbias.measurement import Prediction, metrics


def normalize(text: str) -> str:
    return re.sub(r"([!?])\1+", r"\1", text.lower())


def partitions(
    texts: list[str], labels: np.ndarray, review: list[dict]
) -> tuple[np.ndarray, np.ndarray]:
    blocked = {" ".join(normalize(r["original"]).split()) for r in review}
    available = np.array(
        [
            i
            for i, s in enumerate(texts)
            if " ".join(normalize(s).split()) not in blocked
        ]
    )
    return train_test_split(
        available, test_size=0.2, random_state=907, stratify=labels[available]
    )


def bounds(k: int, n: int) -> list[float]:
    return list(binomtest(k, n).proportion_ci(method="exact"))


def classifier(mode: str) -> Pipeline:
    if mode not in ("word", "character", "normalized_character"):
        raise ValueError("Unknown representation")
    opts = (
        {}
        if mode == "word"
        else {"analyzer": "char", "ngram_range": (2, 4), "min_df": 2}
    )
    if mode == "normalized_character":
        opts["preprocessor"] = normalize
    model = make_pipeline(
        TfidfVectorizer(sublinear_tf=True, **opts),
        LogisticRegression(max_iter=1000),
    )
    return model


def evaluate(texts: list[str], labels: np.ndarray, review: list[dict]) -> dict:
    start = perf_counter()
    counts = validate(sample(texts, labels), review)
    accepted = [r for r in review if r["verdict"] == "accept"]
    if not accepted or counts["pending"]:
        raise ValueError("Need a completed review with accepted pairs")
    train, test = partitions(texts, labels, review)
    y = labels[[r["row"] for r in accepted]]
    models = {}
    for mode in ("word", "character", "normalized_character"):
        model = classifier(mode)
        model.fit([texts[i] for i in train], labels[train])

        def predict(batch: list[str], estimator=model) -> Prediction:
            score = estimator.decision_function(batch)
            return Prediction(expit(score), (score > 0).astype(int), score)

        reference = predict([texts[i] for i in test])
        original = predict([r["original"] for r in accepted])
        edited = predict([r["modified"] for r in accepted])
        effect = metrics(y, original, edited)
        delta = np.abs(edited.probability - original.probability)
        models[mode] = {
            "test": metrics(labels[test], reference, reference),
            "before": metrics(y, original, original),
            "edited": effect,
            "flip_ci95": bounds(effect["flips"], len(y)),
            "max_abs_dp": float(delta.max()),
            "changed_over_1e_12": int((delta > 1e-12).sum()),
            "calls": 3,
            "rows": len(test) + 2 * len(y),
        }
    return {
        "source": DIGEST,
        "review": counts,
        "accept_ci95": bounds(len(y), len(review)),
        "train": len(train),
        "test": len(test),
        "test_seed": 907,
        "accepted_spam": int(y.sum()),
        "models": models,
        "seconds": perf_counter() - start,
    }


def main(path: Path) -> None:
    review = json.loads(
        Path("artifacts/punctuation-review.json").read_text(encoding="utf-8-sig")
    )
    result = evaluate(*corpus(Path("data/sms.zip")), review)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    for name, m in result["models"].items():
        print(
            name,
            m["test"]["accuracy"],
            m["edited"],
            m["max_abs_dp"],
            m["changed_over_1e_12"],
        )


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "artifacts/punctuation.json"))
