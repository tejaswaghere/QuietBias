"""Verify a frozen pair shortlist on other wines of the same and opposite type."""

import argparse
import json
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from quietbias import rank_pairs, screen_pairs
from quietbias.permutation import permute

DIGEST = "3ed56667f4b828242bd732d7d1dd7f2861e54432239d7fa63877014cbb0304d4"
COLS = tuple(range(11))
TYPES = ("red", "white")


def load(path: Path) -> dict:
    if sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Unexpected UCI Wine Quality archive")
    data = {}
    with ZipFile(path) as z:
        for name in TYPES:
            with z.open(f"winequality-{name}.csv") as f:
                matrix = np.loadtxt(f, delimiter=";", skiprows=1)
                if (
                    matrix.shape != (1599 if name == "red" else 4898, 12)
                    or not np.isfinite(matrix).all()
                ):
                    raise ValueError("Unexpected Wine Quality records")
                data[name] = matrix
    return data


def dedup(data: dict) -> dict:
    counts = {}
    for matrix in data.values():
        for row in matrix:
            key = tuple(row[:-1])
            counts[key] = counts.get(key, 0) + 1
    return {
        k: np.array([r for r in rows if counts[tuple(r[:-1])] == 1])
        for k, rows in data.items()
    }


def trial(
    source: np.ndarray,
    target: np.ndarray,
    seed: int,
    model_name: str,
    restricted: bool = False,
) -> dict:
    rng = np.random.default_rng([1215, seed])
    order = rng.permutation(len(source))
    train = source[order[768:]]
    dev = source[order[:384], :-1]
    same = source[order[384:768]]
    other = target[rng.permutation(len(target))[:384]]
    estimator = (
        make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        if model_name == "logistic"
        else RandomForestClassifier(n_estimators=32, max_depth=6, random_state=seed)
    )
    estimator.fit(train[:, :-1], train[:, -1] >= 6)

    cols = tuple(i for i in COLS if not restricted or i not in (5, 6))

    def valid(x: np.ndarray) -> np.ndarray:
        return x[:, 5] <= x[:, 6]

    def predict(x: np.ndarray) -> np.ndarray:
        if restricted and not valid(x).all():
            raise ValueError("Inconsistent sulfur measurements")
        return estimator.predict_proba(x)[:, 1]

    donor = np.random.default_rng(seed).permutation(len(dev))
    violations = [
        int((b[:, 5] > b[:, 6]).sum())
        for b in (
            dev,
            permute(dev, (5,), donor),
            permute(dev, (6,), donor),
            permute(dev, (5, 6), donor),
        )
    ]
    methods = {}
    pairs = list(combinations(cols, 2))
    rng.shuffle(pairs)
    methods["random"] = {"chosen": pairs[:2], "calls": 0, "rows": 0}
    limit = 5290 if restricted else 7680
    for method, cap, keep in [
        ("uniform", limit, len(pairs)),
        ("staged", limit, 4),
        ("full", 384 * (1 + len(cols) + len(pairs)), len(pairs)),
    ]:
        report = screen_pairs(
            predict,
            dev,
            cols,
            max_rows=cap,
            keep=keep,
            seed=seed,
            validate=valid if restricted else None,
        )
        methods[method] = {
            "chosen": [c.columns for c in report.finalists[:2]],
            "calls": report.calls,
            "rows": report.evaluated_rows,
        }
    reference = {}
    for split, rows in (("same", same), ("other", other)):
        ranking = rank_pairs(predict, rows[:, :-1], cols, repeats=3, seed=seed + 20000)
        scores = {r.columns: r.mean_contrast for r in ranking.pairs}
        leaders = [r.columns for r in ranking.pairs[:2]]
        if np.isclose(ranking.pairs[1].mean_contrast, ranking.pairs[2].mean_contrast):
            raise ValueError("Ambiguous reference")
        total = sum(scores[p] for p in leaders)
        for method in methods.values():
            picks = method["chosen"]
            method[split] = {
                "recall": len(set(picks) & set(leaders)) / 2,
                "retained": sum(scores[p] for p in picks) / total,
            }
        pred = estimator.predict(rows[:, :-1])
        reference[split] = {
            "accuracy": float(np.mean(pred == (rows[:, -1] >= 6))),
            "best": leaders,
            "calls": ranking.calls + 1,
            "rows": ranking.evaluated_rows + len(rows),
        }
    return {
        "seed": seed,
        "train": len(train),
        "methods": methods,
        "reference": reference,
        "violations": violations,
    }


def main(path: Path, restricted: bool = False) -> None:
    start = perf_counter()
    data = dedup(load(Path("data/wine.zip")))
    print({k: len(v) for k, v in data.items()})
    result = {}
    for name, other in (TYPES, TYPES[::-1]):
        for model_name in ("logistic", "forest"):
            runs = [
                trial(data[name], data[other], seed, model_name, restricted)
                for seed in range(1200, 1210)
            ]
            result[name + "_" + model_name] = runs
            print(name, model_name, np.sum([r["violations"] for r in runs], axis=0))
            for split in ("same", "other"):
                print(
                    split,
                    np.mean([r["reference"][split]["accuracy"] for r in runs]),
                    {
                        method: [
                            round(
                                float(
                                    np.mean(
                                        [r["methods"][method][split][k] for r in runs]
                                    )
                                ),
                                4,
                            )
                            for k in ("recall", "retained")
                        ]
                        for method in runs[0]["methods"]
                    },
                )
    result["seconds"] = perf_counter() - start
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", nargs="?", type=Path)
    parser.add_argument("--restricted", action="store_true")
    args = parser.parse_args()
    default = (
        "artifacts/wine-restricted.json" if args.restricted else "artifacts/wine.json"
    )
    main(args.output or Path(default), args.restricted)
