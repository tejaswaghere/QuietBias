"""Known disjoint and overlapping pairs hidden among associated decoys and noise."""

import json
import sys
import tracemalloc
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np

from quietbias.controls import interval
from quietbias.measurement import Adapter
from quietbias.search import search


def trial(seed: int, kind: str) -> dict:
    rng = np.random.default_rng([912, seed])
    n = 256
    x = rng.choice([-1.0, 1.0], (n, 13))
    y = rng.integers(2, size=n)
    sign = 2 * y - 1
    x[:, 0] = sign * np.where(rng.random(n) < 0.75, 1, -1)
    columns = tuple(range(1, 13))
    a, b, c, d, u, v = map(int, rng.permutation(columns)[:6])
    x[:, [u, v]] = sign[:, None]
    if kind == "shared_xor":
        c = a
    for i, j in [(a, b), (c, d)]:
        signal = sign * np.where(rng.random(n) < 0.9, 1, -1)
        if kind.endswith("xor"):
            x[:, j] = -x[:, i] * signal
        else:
            x[:, i] = signal
            x[:, j] = signal * np.where(rng.random(n) < 0.1, -1, 1)
    if kind == "dormant":
        # Neither branch activates until both originally positive flags change.
        x[:, [a, b, c, d]] = 1
    # A fixed contextual switch assigns each row to one of two mechanisms.
    gate = rng.integers(2, size=n)
    x = np.column_stack([x, gate])

    def score(z: np.ndarray) -> np.ndarray:
        def term(i: int, j: int) -> np.ndarray:
            if kind == "dormant":
                return 3 * ((z[:, i] < 0) & (z[:, j] < 0))
            return (
                -3 * z[:, i] * z[:, j]
                if kind.endswith("xor")
                else 2 * (z[:, i] + z[:, j])
            )

        return z[:, 0] + np.where(z[:, -1] > 0, term(a, b), term(c, d))

    truth = {tuple(sorted(pair)) for pair in [(a, b), (c, d)]}
    runs = {}
    for strategy in [
        "exhaustive",
        "random",
        "association",
        "cooccurrence",
        "sensitivity",
        "adaptive",
        "diverse",
        "overlap",
    ]:
        model = Adapter.from_score(score)
        start = perf_counter()
        exhaustive = strategy == "exhaustive"
        pairs = search(
            model,
            x,
            y,
            columns,
            79 if exhaustive else 15,
            "random" if exhaustive else strategy,
            seed,
        )
        found = {p.columns for p in pairs if p.label_contrast > 0}
        if exhaustive and found != truth:
            raise AssertionError("Decision contrast and planted pairs disagree")
        hits = len(found & truth)
        runs[strategy] = {
            "calls": model.calls,
            "rows": model.rows,
            "seconds": perf_counter() - start,
            "recall": hits / 2,
            "precision_at_2": hits / 2 if not exhaustive else None,
            "false_positives": len(found - truth),
            "probes": [
                asdict(p) for p in pairs if not exhaustive or p.label_contrast > 0
            ],
        }
    return {"seed": seed, "truth": sorted(truth), "runs": runs}


def main(path: Path) -> None:
    start = perf_counter()
    tracemalloc.start()
    output = {}
    for kind in ["partial", "xor", "shared_xor", "dormant"]:
        records = [trial(i, kind) for i in range(60, 90)]
        summary = {
            k: interval([r["runs"][k]["recall"] for r in records])
            for k in records[0]["runs"]
        }
        output[kind] = {"records": records, "summary": summary}
        print(kind, summary)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "cases": output,
                "seconds": perf_counter() - start,
                "peak_traced_python_bytes": peak,
            },
            allow_nan=False,
        ),
        encoding="utf8",
    )


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "artifacts/search-v3.json"))
