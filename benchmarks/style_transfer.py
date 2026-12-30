"""Can surface features predict labels within and outside one collection?"""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from benchmarks import india, youtube
from benchmarks.adaptation import errors
from benchmarks.cross_channel import sms_splits


def style(t: str) -> list[float]:
    n = max(len(t), 1)
    return [
        float(n),
        float(len(t.split())),
        sum(c.isdigit() for c in t) / n,
        sum(c.isupper() for c in t) / n,
        sum(not c.isascii() for c in t) / n,
        sum(c.isspace() for c in t) / n,
        sum(not (c.isalnum() or c.isspace()) for c in t) / n,
        float(t != t.strip()),
        float("\n" in t),
    ]


def run(x: np.ndarray, y: np.ndarray, z: np.ndarray, w: np.ndarray, seed: int) -> dict:
    splits = StratifiedKFold(5, shuffle=True, random_state=seed).split(x, y)
    output = {name: np.zeros(len(y), dtype=int) for name in ("length", "style")}
    external = []
    for fold, (train, test) in enumerate(splits):
        ids = np.random.default_rng([seed, fold, 924]).permutation(train)[:100]
        for name, d in [("length", 1), ("style", x.shape[1])]:
            model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
            model.fit(x[ids, :d], y[ids])
            output[name][test] = model.predict(x[test, :d])
            if name == "style":
                external.append(errors(w, model.predict(z)))
    return {
        "seed": seed,
        "india": {name: errors(y, p) for name, p in output.items()},
        "uci": external,
    }


def main(path: Path) -> None:
    start = perf_counter()
    comments = youtube.load(Path("data/youtube.zip"))
    texts, labels = india.load(Path("data/india.csv"))
    _, _, mask = india.screen(india.reference(comments), texts, labels)
    x, y = np.array([style(t) for t in texts])[mask], labels[mask]
    rows = [r for block in sms_splits(comments)[::2] for r in block]
    z, w = np.array([style(r.text) for r in rows]), np.array([r.label for r in rows])
    runs = [run(x, y, z, w, seed) for seed in range(925, 935)]
    for name, counts in [
        ("length", np.bincount(y)),
        ("style", np.bincount(y)),
        ("uci", np.bincount(w)),
    ]:
        e = np.array(
            [r["uci"] if name == "uci" else r["india"][name] for r in runs]
        ).reshape(-1, 2)
        ber = (e / counts).mean(axis=1) * 100
        print(name, e.mean(axis=0), ber.mean(), ber.min(), ber.max())
    result = {
        "india_counts": np.bincount(y).tolist(),
        "uci_counts": np.bincount(w).tolist(),
        "runs": runs,
        "calls": 15 * len(runs),
        "scored_rows": len(runs) * (2 * len(y) + 5 * len(w)),
        "seconds": perf_counter() - start,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "artifacts/style-transfer.json"))
