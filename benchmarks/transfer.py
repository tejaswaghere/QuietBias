"""Evaluate pair recovery on new rows of independently trained models."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from quietbias.controls import interval
from quietbias.measurement import Adapter
from quietbias.permutation import rank_pairs

METHODS = ("random", "group_loss", "sensitivity", "overlap", "diverse", "exhaustive")


def generate(stream: np.random.SeedSequence, n: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(stream)
    y = rng.integers(2, size=n)
    sign = 2 * y - 1
    x = rng.normal(size=(n, 9))
    x[:, 0] += 0.65 * sign
    # Both channels contribute to every row, with continuously varying strengths.
    weight = rng.uniform(0.15, 0.85, n)
    for col, w in [(1, weight), (3, 1 - weight)]:
        signal = w * sign + 0.45 * rng.normal(size=n)
        x[:, col : col + 2] += (1.5 * signal)[:, None]
    return x, y


def trial(seed: int, name: str) -> dict:
    start = perf_counter()
    train, discover, verify = np.random.SeedSequence([1001, seed]).spawn(3)
    z, t = generate(train, 2000)
    x, y = generate(discover, 384)
    v, w = generate(verify, 768)
    estimator = (
        LogisticRegression(max_iter=1000)
        if name == "logistic"
        else RandomForestClassifier(n_estimators=32, max_depth=6, random_state=seed)
    )
    estimator.fit(z, t)

    def adapter() -> Adapter:
        return (
            Adapter.from_score(estimator.decision_function)
            if name == "logistic"
            else Adapter.from_tree(estimator)
        )

    columns = tuple(range(1, 9))
    runs = {}
    for method in METHODS:
        model = adapter()
        before = perf_counter()
        scores = rank_pairs(model, x, y, columns, method, seed)
        runs[method] = {
            "chosen": sorted(scores, key=scores.get, reverse=True)[:2],
            "calls": model.calls,
            "rows": model.rows,
            "seconds": perf_counter() - before,
        }
    reference = adapter()
    truth = rank_pairs(reference, v, w, columns, "exhaustive", 10000 + seed)
    order = sorted(truth, key=truth.get, reverse=True)
    top = order[:2]
    total = sum(truth[p] for p in top)
    if total <= 0 or truth[order[1]] == truth[order[2]]:
        raise ValueError("Ambiguous reference ranking")
    for run in runs.values():
        chosen = run["chosen"]
        run["recall"] = len(set(chosen) & set(top)) / 2
        run["mass_ratio"] = sum(truth[p] for p in chosen) / total
    return {
        "seed": seed,
        "runs": runs,
        "verification": {
            "top": top,
            "mean_abs_contrasts": [[p, truth[p]] for p in order],
            "calls": reference.calls,
            "rows": reference.rows,
        },
        "seconds": perf_counter() - start,
    }


def main(path: Path, first_seed: int = 0) -> None:
    start = perf_counter()
    output = {}
    for name in ("logistic", "forest"):
        records = [trial(i, name) for i in range(first_seed, first_seed + 20)]
        summary = {
            m: {
                key: interval([r["runs"][m][key] for r in records])
                for key in ["recall", "mass_ratio"]
            }
            for m in METHODS
        }
        difference = interval(
            [
                r["runs"]["overlap"]["recall"] - r["runs"]["sensitivity"]["recall"]
                for r in records
            ]
        )
        output[name] = {
            "records": records,
            "summary": summary,
            "paired_overlap_minus_sensitivity": difference,
        }
        print(
            name,
            {
                k: [v["recall"]["mean"], v["mass_ratio"]["mean"]]
                for k, v in summary.items()
            },
            difference,
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {"models": output, "seconds": perf_counter() - start}, allow_nan=False
        ),
        encoding="utf8",
    )


if __name__ == "__main__":
    main(
        Path(sys.argv[1] if len(sys.argv) > 1 else "artifacts/transfer.json"),
        int(sys.argv[2]) if len(sys.argv) > 2 else 0,
    )
