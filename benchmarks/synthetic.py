"""Run paired binary classification probes and write strict JSON."""

import json
import platform
import sys
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from quietbias.measurement import Adapter, interaction, metrics
from quietbias.synthetic import Config, edit, generate


def evaluate(model: Adapter, x: np.ndarray, y: np.ndarray) -> dict:
    start = perf_counter()
    base = model(x)
    predictions = {"original": base, "mask_content": model(edit(x, (0,)))}
    columns = tuple(range(1, x.shape[1]))
    for col, name in zip(columns, ("mask_A", "mask_B")[: len(columns)], strict=True):
        predictions[name] = model(edit(x, (col,)))
    if len(columns) == 2:
        predictions["mask_AB"] = model(edit(x, columns))
    if columns:
        predictions["reversed"] = model(edit(x, columns, reverse=True))
    effects = {name: metrics(y, base, p) for name, p in predictions.items()}
    contrast = (
        interaction(
            base, predictions["mask_A"], predictions["mask_B"], predictions["mask_AB"]
        )
        if len(columns) == 2
        else None
    )
    return {
        "effects": effects,
        "mean_abs_contrast": contrast,
        "batches": model.calls,
        "model_calls": model.calls,
        "rows": model.rows,
        "cache_hits": 0,
        "evaluation_seconds": perf_counter() - start,
    }


def run(seed: int, copies: int, config: Config) -> dict:
    (train, target), (x, y) = generate(config, seed, copies)
    if np.unique(target).size != 2:
        raise ValueError("Training requires both classes")
    runs = {}
    for name, model in [
        (
            "logistic",
            LogisticRegression(solver="lbfgs", max_iter=1000, random_state=seed),
        ),
        ("tree", DecisionTreeClassifier(max_depth=2, random_state=seed)),
    ]:
        start = perf_counter()
        model.fit(train, target)
        elapsed = perf_counter() - start
        if name == "logistic":
            adapter = Adapter.from_score(model.decision_function)
            learned = {
                "weights": model.coef_[0].tolist(),
                "intercept": float(model.intercept_[0]),
            }
        else:
            adapter = Adapter.from_tree(model)
            learned = {
                "split_columns": model.tree_.feature.tolist(),
                "thresholds": model.tree_.threshold.tolist(),
            }
        runs[name] = dict(
            parameters=model.get_params(),
            learned=learned,
            fit_seconds=elapsed,
            **evaluate(adapter, x, y),
        )
    weights = np.array([1.0, 3.0, 0.0])[: copies + 1]
    runs["controlled"] = dict(
        weights=weights.tolist(),
        fit_seconds=0.0,
        **evaluate(Adapter.from_score(lambda z: z @ weights), x, y),
    )
    return {
        "seed": seed,
        "copies": copies,
        "positive_count": int(y.sum()),
        "agreement_counts": ((x > 0) == y[:, None]).sum(axis=0).tolist(),
        "models": runs,
    }


def main(path: Path) -> None:
    start = perf_counter()
    config = Config()
    records = [run(seed, copies, config) for seed in range(5) for copies in range(3)]
    models = [m for r in records for m in r["models"].values()]
    totals = {
        key: sum(m[key] for m in models)
        for key in ("model_calls", "batches", "rows", "cache_hits")
    }
    report = {
        "config": asdict(config),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "sklearn": sklearn.__version__,
        "platform": platform.platform(),
        "records": records,
        "totals": totals,
        "seconds": perf_counter() - start,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(path, totals, report["seconds"])


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "artifacts/synthetic.json"))
