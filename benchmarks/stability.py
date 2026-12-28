"""Measure how often permutation and row sampling change the leading pairs."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from benchmarks.transfer import generate
from quietbias.controls import interval
from quietbias.measurement import Adapter
from quietbias.permutation import rank_pairs

Pair = tuple[int, int]
Scores = dict[Pair, float]


def average(runs: list[Scores]) -> Scores:
    if not runs or not runs[0] or any(r.keys() != runs[0].keys() for r in runs):
        raise ValueError("Require matching nonempty candidate sets")
    return {p: float(np.mean([r[p] for r in runs])) for p in sorted(runs[0])}


def top(scores: Scores, k: int) -> list[Pair]:
    ordered = sorted(scores, key=scores.get, reverse=True)
    if not 0 < k < len(ordered) or scores[ordered[k - 1]] == scores[ordered[k]]:
        raise ValueError("Ambiguous ranking at cutoff")
    return ordered[:k]


def compare(first: Scores, second: Scores) -> dict:
    if first.keys() != second.keys():
        raise ValueError("Compare the same candidate pairs")
    a, b = top(first, 2), top(second, 2)
    return {
        "same_winner": int(top(first, 1) == top(second, 1)),
        "top_two_overlap": len(set(a) & set(b)) / 2,
        "contrast_ratio": sum(second[p] for p in a) / sum(second[p] for p in b),
    }


def trial(seed: int, model_name: str) -> dict:
    train, one, two = np.random.SeedSequence([560, seed]).spawn(3)
    z, t = generate(train, 2000)
    x, y = generate(one, 384)
    v, w = generate(two, 384)
    if model_name == "logistic":
        estimator = LogisticRegression(max_iter=1000).fit(z, t)
        model = Adapter.from_score(estimator.decision_function)
    elif model_name == "forest":
        forest = RandomForestClassifier(
            n_estimators=32, max_depth=6, random_state=seed
        ).fit(z, t)
        model = Adapter.from_tree(forest)
    else:
        raise ValueError("Unknown model")
    panels = []
    for i, (inputs, labels) in enumerate([(x, y), (x, y), (v, w)]):
        runs = [
            rank_pairs(
                model,
                inputs,
                labels,
                tuple(range(1, 9)),
                "exhaustive",
                seed * 100 + i * 10 + j,
            )
            for j in range(5)
        ]
        panels.append(runs)
    comparisons = {}
    for count in (1, 5):
        a, b, c = [average(panel[:count]) for panel in panels]
        comparisons[f"fixed_rows_{count}"] = compare(a, b)
        comparisons[f"fresh_rows_{count}"] = compare(a, c)
    return {
        "seed": seed,
        "calls": model.calls,
        "rows": model.rows,
        "comparisons": comparisons,
        "panels": [
            [{"winner": top(run, 1)[0], "top_two": top(run, 2)} for run in panel]
            for panel in panels
        ],
    }


def main(path: Path) -> None:
    start = perf_counter()
    output = {}
    for name in ("logistic", "forest"):
        records = [trial(seed, name) for seed in range(400, 420)]
        summary = {
            condition: {
                metric: interval([r["comparisons"][condition][metric] for r in records])
                for metric in measures
            }
            for condition, measures in records[0]["comparisons"].items()
        }
        gain = {
            condition: interval(
                [
                    r["comparisons"][condition + "_5"]["top_two_overlap"]
                    - r["comparisons"][condition + "_1"]["top_two_overlap"]
                    for r in records
                ]
            )
            for condition in ("fixed_rows", "fresh_rows")
        }
        output[name] = {
            "summary": summary,
            "paired_top_two_gain": gain,
            "records": records,
        }
        print(
            name,
            {
                k: [
                    v["same_winner"]["mean"],
                    v["top_two_overlap"]["mean"],
                    v["contrast_ratio"]["mean"],
                ]
                for k, v in summary.items()
            },
            gain,
            flush=True,
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {"models": output, "seconds": perf_counter() - start}, allow_nan=False
        ),
        encoding="utf8",
    )


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "artifacts/stability.json"))
