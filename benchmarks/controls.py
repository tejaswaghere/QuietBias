"""Compare paired sign changes against edits of equally many noise columns."""

import json
import sys
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from quietbias.controls import Scenario, interval
from quietbias.measurement import Adapter, interaction
from quietbias.synthetic import edit

CASES = [
    Scenario("partial", copy_probability=0.8),
    Scenario("weak", 0.58),
    Scenario("rare", coverage=0.05),
    Scenario("complement"),
    Scenario("xor"),
    Scenario("null", 0.5),
]


def evaluate(model: Adapter, case: Scenario, x: np.ndarray, y: np.ndarray) -> dict:
    base = model(x)
    predictions = {
        cols: model(edit(x, cols, reverse=True))
        for cols in [(1,), (2,), (1, 2), (3,), (4,), (3, 4)]
    }
    effects = {}
    for cols, name in [((1,), "A"), ((2,), "B"), ((1, 2), "AB")]:
        changed = np.any(x[:, cols] != 0, axis=1)
        p = predictions[cols]
        control = predictions[tuple(i + 2 for i in cols)]
        flip = p.label != base.label
        noise = control.label != base.label
        effects[name] = {
            "affected": int(changed.sum()),
            "flips": int(flip.sum()),
            "affected_rate": float(flip[changed].mean()) if changed.any() else None,
            "rate": float(flip.mean()),
            "dp": float(np.abs(p.probability - base.probability).mean()),
            "matched_flips": int(noise[changed].sum()),
            "excess": float((flip.sum() - noise[changed].sum()) / len(x)),
        }
    return {
        "n": len(y),
        "calls": model.calls,
        "rows": model.rows,
        "accuracy": float((base.label == y).mean()),
        "shift_accuracy": float((predictions[case.shift].label == y).mean()),
        "effects": effects,
        "contrast": interaction(
            base, predictions[1,], predictions[2,], predictions[1, 2]
        ),
    }


def trial(case: Scenario, seed: int) -> dict:
    train, test = np.random.SeedSequence([100, seed]).spawn(2)
    z, t = case.draw(2000, np.random.default_rng(train))
    x, y = case.draw(500, np.random.default_rng(test))
    models = {"fixed": Adapter.from_score(case.score)}
    for name, estimator in [
        ("logistic", LogisticRegression(max_iter=1000)),
        (
            "forest",
            RandomForestClassifier(n_estimators=32, max_depth=5, random_state=seed),
        ),
        (
            "boost",
            GradientBoostingClassifier(n_estimators=30, max_depth=3, random_state=seed),
        ),
    ]:
        estimator.fit(z, t)
        models[name] = (
            Adapter.from_score(estimator.decision_function)
            if name != "forest"
            else Adapter.from_tree(estimator)
        )
    return {k: evaluate(m, case, x, y) for k, m in models.items()}


def main(path: Path) -> None:
    start = perf_counter()
    output = {}
    for case in CASES:
        records = [trial(case, seed) for seed in range(10)]
        summary = {}
        for model in records[0]:
            rows = [r[model] for r in records]
            summary[model] = {
                key: interval([r[key] for r in rows])
                for key in ["accuracy", "shift_accuracy"]
            }
            for key in ["A", "B", "AB"]:
                summary[model][key] = interval(
                    [r["effects"][key]["excess"] for r in rows]
                )
        output[case.kind] = {
            "config": asdict(case),
            "shift": case.shift,
            "summary": summary,
            "records_by_seed": records,
        }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {"cases": output, "seconds": perf_counter() - start}, allow_nan=False
        ),
        encoding="utf8",
    )
    print(path, perf_counter() - start)


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "artifacts/controls.json"))
