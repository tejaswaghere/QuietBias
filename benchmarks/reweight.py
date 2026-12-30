"""Post hoc sensitivity to the local training class mix in group-shift folds."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.model_selection import StratifiedKFold

from benchmarks import india, youtube
from benchmarks.adaptation import errors
from benchmarks.group_shift import BUDGET, draws, partitions
from benchmarks.punctuation import classifier
from benchmarks.slices import unique


def local_weights(y: np.ndarray) -> np.ndarray:
    if y.ndim != 1 or not len(y) or not set(y) <= {0, 1}:
        raise ValueError("Expected nonempty binary labels")
    if len(set(y)) == 1:
        return np.ones(len(y))
    return len(y) / (2 * np.bincount(y)[y])


def run(x: np.ndarray, y: np.ndarray, source: list[youtube.Comment], seed: int) -> dict:
    sx, sy = [r.text for r in source], [r.label for r in source]
    groups = partitions(x)
    pred = {k: np.full(len(x), -1) for k in groups}
    counts = {
        k: {str(target): [] for target in np.unique(g)} for k, g in groups.items()
    }
    calls = 0
    for fold, (train, test) in enumerate(
        StratifiedKFold(5, shuffle=True, random_state=seed).split(x, y)
    ):
        for i, (name, g) in enumerate(groups.items()):
            for j, target in enumerate(np.unique(g)):
                held = test[g[test] == target]
                if not held.size:
                    continue
                ids, _ = draws(train, y, g, target, [seed, fold, i, j, 945])
                counts[name][str(target)].append(int(y[ids].sum()))
                weights = np.r_[np.ones(len(sx)), local_weights(y[ids])]
                model = classifier("word").fit(
                    sx + x[ids].tolist(),
                    sy + y[ids].tolist(),
                    logisticregression__sample_weight=weights,
                )
                pred[name][held] = model.predict(x[held])
                calls += 1
    if any(p.min() < 0 for p in pred.values()):
        raise AssertionError("Missing held-out predictions")
    return {
        "seed": seed,
        "calls": calls,
        "rows": len(groups) * len(y),
        "positives": counts,
        "errors": {k: errors(y, v) for k, v in pred.items()},
    }


def main(path: Path) -> None:
    start = perf_counter()
    comments = youtube.load(Path("data/youtube.zip"))
    video = sorted({c.video for c in comments})[2]
    source = unique([[c for c in comments if c.video != video]])[0]
    texts, labels = india.load(Path("data/india.csv"))
    _, _, mask = india.screen(india.reference(comments), texts, labels)
    x, y = np.array(texts, dtype=object)[mask], labels[mask]
    prior = json.loads(
        Path("docs/results/group-shift-v1.json").read_text(encoding="utf8")
    )
    if prior["budget"] != BUDGET:
        raise ValueError("Mismatch with group-shift budgets")
    runs = [run(x, y, source, prev["seed"]) for prev in prior["runs"]]
    for name in runs[0]["errors"]:
        e = np.array([r["errors"][name] for r in runs])
        ber = (e / np.bincount(y)).mean(axis=1) * 100
        print(name, e.mean(axis=0), ber.mean(), ber.min(), ber.max())
        for target in runs[0]["positives"][name]:
            n = [k for r in runs for k in r["positives"][name][target]]
            print(target, min(n), np.mean(n), max(n), n.count(0) + n.count(BUDGET))
    result = {
        "calls": sum(r["calls"] for r in runs),
        "rows": sum(r["rows"] for r in runs),
        "seconds": perf_counter() - start,
        "runs": runs,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "artifacts/reweight.json"))
