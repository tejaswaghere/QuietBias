"""Exploratory local labeling budgets after the frozen India transfer test."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.model_selection import StratifiedKFold

from benchmarks import india, youtube
from benchmarks.punctuation import classifier
from benchmarks.slices import unique


def threshold(logits: np.ndarray, y: np.ndarray) -> float:
    """Maximize balanced accuracy on development labels, breaking ties toward zero."""
    if set(y) != {0, 1} or logits.shape != y.shape or not np.isfinite(logits).all():
        raise ValueError("Need aligned finite scores with both classes")
    candidates = np.unique(np.r_[0.0, logits, np.nextafter(logits.min(), -np.inf)])
    predictions = logits[:, None] > candidates
    positive = predictions[y == 1].sum(axis=0)
    negative = (~predictions[y == 0]).sum(axis=0)
    criterion = positive * (y == 0).sum() + negative * (y == 1).sum()
    best = candidates[criterion == criterion.max()]
    return float(best[np.argmin(abs(best))])


def errors(y: np.ndarray, p: np.ndarray) -> list[int]:
    return [int(((y == 0) & (p == 1)).sum()), int(((y == 1) & (p == 0)).sum())]


def run(x: np.ndarray, y: np.ndarray, source: list[youtube.Comment], seed: int) -> dict:
    train_x = [r.text for r in source]
    train_y = [r.label for r in source]
    base = classifier("word").fit(train_x, train_y)
    scores = base.decision_function(x)
    result = {
        "seed": seed,
        "source": errors(y, scores > 0),
        "calls": 1,
        "rows": len(x),
        "budgets": {},
    }
    splits = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(x, y))
    for budget in (25, 100, 400):
        pred = {
            mode: np.zeros(len(y), dtype=int)
            for mode in ("threshold", "local", "pooled")
        }
        fallback = 0
        for fold, (train, test) in enumerate(splits):
            if budget > len(train):
                raise ValueError("Budget exceeds training split")
            ids = np.random.default_rng([seed, fold, 924]).permutation(train)[:budget]
            dx, dy = x[ids].tolist(), y[ids].tolist()
            if len(set(dy)) == 1:
                fallback += 1
                pred["threshold"][test] = scores[test] > 0
                pred["local"][test] = dy[0]
            else:
                pred["threshold"][test] = scores[test] > threshold(scores[ids], y[ids])
                pred["local"][test] = classifier("word").fit(dx, dy).predict(x[test])
                result["calls"] += 1
                result["rows"] += len(test)
            pred["pooled"][test] = (
                classifier("word").fit(train_x + dx, train_y + dy).predict(x[test])
            )
            result["calls"] += 1
            result["rows"] += len(test)
        result["budgets"][str(budget)] = {
            "single_class_folds": fallback,
            "errors": {m: errors(y, p) for m, p in pred.items()},
        }
    return result


def main(path: Path) -> None:
    start = perf_counter()
    comments = youtube.load(Path("data/youtube.zip"))
    video = sorted({c.video for c in comments})[2]
    train = unique([[c for c in comments if c.video != video]])[0]
    texts, labels = india.load(Path("data/india.csv"))
    _, _, mask = india.screen(india.reference(comments), texts, labels)
    x, y = np.array(texts, dtype=object)[mask], labels[mask]
    runs = [run(x, y, train, seed) for seed in range(925, 935)]
    counts = np.bincount(y)
    print(counts, runs[0]["source"])
    for budget in runs[0]["budgets"]:
        for mode in ("threshold", "local", "pooled"):
            e = np.array([r["budgets"][budget]["errors"][mode] for r in runs])
            ber = (e / counts).mean(axis=1) * 100
            print(budget, mode, e.mean(axis=0), ber.mean(), ber.min(), ber.max())
    result = {
        "class_counts": counts.tolist(),
        "runs": runs,
        "calls": sum(r["calls"] for r in runs),
        "scored_rows": sum(r["rows"] for r in runs),
        "seconds": perf_counter() - start,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "artifacts/adaptation.json"))
