"""Top-two recovery at a matched prediction-row cap on held-out mixtures."""

import json
import sys
from collections.abc import Callable
from itertools import combinations
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from benchmarks.transfer import generate
from quietbias import rank_pairs, screen_pairs
from quietbias.controls import interval
from quietbias.permutation import permute

COLS = tuple(range(1, 9))
CAP = 4224


def sensitivity(predict: Callable, x: np.ndarray, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(x))
    rng.permutation(len(x))
    pairs = list(combinations(COLS, 2))
    rng.shuffle(pairs)
    calls = 0

    def score(inputs: list[np.ndarray]) -> np.ndarray:
        nonlocal calls
        rows = np.vstack(inputs)
        batches = [predict(rows[i : i + 256]) for i in range(0, len(rows), 256)]
        calls += len(batches)
        return np.concatenate(batches).reshape(len(inputs), len(x))

    singles = score([x] + [permute(x, (i,), order) for i in COLS])
    delta = np.abs(singles - singles[0]).mean(axis=1)
    pairs.sort(key=lambda p: -min(delta[p[0]], delta[p[1]]))
    top = pairs[:2]
    joint = score([permute(x, p, order) for p in top])
    values = [
        float(np.abs(singles[0] - singles[a] - singles[b] + ab).mean())
        for (a, b), ab in zip(top, joint, strict=True)
    ]
    return {"selected": top, "discovery": values, "calls": calls, "rows": 11 * len(x)}


def trial(seed: int, kind: str) -> dict:
    streams = np.random.SeedSequence([1177, seed]).spawn(3)
    z, y = generate(streams[0], 2000)
    x, _ = generate(streams[1], 384)
    v, _ = generate(streams[2], 768)
    estimator = (
        LogisticRegression(max_iter=1000)
        if kind == "logistic"
        else RandomForestClassifier(n_estimators=32, max_depth=6, random_state=seed)
    )
    estimator.fit(z, y)

    def predict(batch: np.ndarray) -> np.ndarray:
        return estimator.predict_proba(batch)[:, 1]

    pairs = list(combinations(COLS, 2))
    rng = np.random.default_rng(seed)
    rng.shuffle(pairs)
    methods = {
        "random": {"selected": pairs[:2], "rows": 0, "calls": 0},
        "sensitivity": sensitivity(predict, x, seed),
    }
    for name, limit, keep in [
        ("uniform", CAP, 28),
        ("staged", CAP, 4),
        ("full", 37 * len(x), 28),
    ]:
        result = screen_pairs(predict, x, COLS, max_rows=limit, keep=keep, seed=seed)
        methods[name] = {
            "selected": [f.columns for f in result.finalists[:2]],
            "rows": result.evaluated_rows,
            "calls": result.calls,
            "first": result.initial_examples,
            "end": result.final_examples,
            "tie": result.cutoff_tied,
        }
    ref = rank_pairs(predict, v, COLS, repeats=3, seed=seed + 10000)
    truth = {r.columns: r.mean_contrast for r in ref.pairs}
    best = [p.columns for p in ref.pairs[:2]]
    if np.isclose(ref.pairs[1].mean_contrast, ref.pairs[2].mean_contrast):
        raise ValueError("Tied verification cutoff")
    for r in methods.values():
        r["recall"] = len(set(best) & set(r["selected"])) / 2
        r["retained"] = sum(truth[p] for p in r["selected"]) / sum(
            truth[p] for p in best
        )
    return {
        "seed": seed,
        "methods": methods,
        "reference": {"best": best, "calls": ref.calls, "rows": ref.evaluated_rows},
    }


def rare(seed: int) -> dict:
    rng = np.random.default_rng([1178, seed])
    x = rng.uniform(size=(384, 9))

    def predict(r: np.ndarray) -> np.ndarray:
        # A strong effect on rare rows competes with six small, common effects.
        weak = sum(r[:, i] * r[:, j] for i, j in combinations(range(3, 7), 2))
        return 0.05 + 0.8 * (r[:, 0] < 0.01) * r[:, 1] * r[:, 2] + 0.0001 * weak

    results = {}
    for name, cap, k in [
        ("uniform", CAP, 28),
        ("staged", CAP, 4),
        ("full", 37 * len(x), 28),
    ]:
        report = screen_pairs(predict, x, COLS, max_rows=cap, keep=k, seed=seed)
        results[name] = {
            "hit": report.finalists[0].columns == (1, 2),
            "rows": report.evaluated_rows,
            "calls": report.calls,
        }
    return results


def main(path: Path, start_seed: int = 1000) -> None:
    start = perf_counter()
    data = {}
    for name in ("logistic", "forest"):
        runs = [trial(i, name) for i in range(start_seed, start_seed + 40)]
        summary = {}
        for method in runs[0]["methods"]:
            records = [r["methods"][method] for r in runs]
            summary[method] = {
                k: float(np.mean([r[k] for r in records]))
                for k in ("rows", "calls", "recall", "retained")
            }
        for method in ("uniform", "sensitivity"):
            summary["staged_minus_" + method] = {
                k: interval(
                    [r["methods"]["staged"][k] - r["methods"][method][k] for r in runs]
                )
                for k in ("recall", "retained")
            }
        print(name, summary)
        data[name] = {"runs": runs, "summary": summary}
    data["rare"] = [rare(i) for i in range(start_seed, start_seed + 100)]
    print({m: sum(r[m]["hit"] for r in data["rare"]) for m in data["rare"][0]})
    data["seconds"] = perf_counter() - start
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    main(
        Path(sys.argv[1] if len(sys.argv) > 1 else "artifacts/budget.json"),
        int(sys.argv[2]) if len(sys.argv) > 2 else 1000,
    )
