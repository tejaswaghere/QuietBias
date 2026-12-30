"""Hold out local message types and compare against mixed local training."""

import json
import re
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.model_selection import StratifiedKFold

from benchmarks import india, youtube
from benchmarks.adaptation import errors
from benchmarks.punctuation import classifier
from benchmarks.slices import unique
from quietbias import Example, compare_groups, length_band

BUDGET = 100


def partitions(texts: np.ndarray) -> dict[str, np.ndarray]:
    return {
        "digits": np.array(
            ["digit" if re.search(r"\d", s) else "no_digit" for s in texts]
        ),
        "links": np.array(
            [
                "link" if re.search(r"https?://|www\.", s, re.IGNORECASE) else "no_link"
                for s in texts
            ]
        ),
        "length": np.array([str(length_band(Example(s, 0, 0))) for s in texts]),
    }


def draws(
    train: np.ndarray,
    y: np.ndarray,
    g: np.ndarray,
    target: str,
    seed: list[int],
    budget: int = BUDGET,
) -> tuple[np.ndarray, np.ndarray]:
    """Equal local training class counts, without inspecting held-out labels."""
    order = np.random.default_rng(seed).permutation(train)
    outside = order[g[order] != target][:budget]
    if len(outside) < budget:
        raise ValueError("Too few out-of-group training rows")
    pool = np.random.default_rng([*seed, 1]).permutation(train)
    matched = np.concatenate(
        [
            pool[y[pool] == c][: int((y[outside] == c).sum())]
            for c in np.unique(y[outside])
        ]
    )
    return outside, matched


def run(
    x: np.ndarray,
    y: np.ndarray,
    source: list[youtube.Comment],
    base: np.ndarray,
    seed: int,
) -> dict:
    sx, sy = [r.text for r in source], [r.label for r in source]
    groups = partitions(x)
    calls = cost = 0

    def predict(ids: np.ndarray, test: np.ndarray) -> np.ndarray:
        nonlocal calls, cost
        if np.intersect1d(ids, test).size:
            raise AssertionError("Fold contamination")
        model = classifier("word").fit(sx + x[ids].tolist(), sy + y[ids].tolist())
        calls += 1
        cost += len(test)
        return model.predict(x[test])

    mixed = np.full(len(x), -1)
    predictions = {k: [np.full(len(x), -1) for _ in range(2)] for k in groups}
    split = StratifiedKFold(5, shuffle=True, random_state=seed).split(x, y)
    for fold, (train, test) in enumerate(split):
        ids = np.random.default_rng([seed, fold, 924]).permutation(train)[:BUDGET]
        mixed[test] = predict(ids, test)
        for i, (name, g) in enumerate(groups.items()):
            for j, target in enumerate(np.unique(g)):
                held = test[g[test] == target]
                if not held.size:
                    continue
                outside, matched = draws(train, y, g, target, [seed, fold, i, j, 945])
                for dest, idx in zip(
                    predictions[name], (outside, matched), strict=True
                ):
                    dest[held] = predict(idx, held)
    result = {}
    for name, (outside, matched) in predictions.items():
        if min(outside.min(), matched.min(), mixed.min()) < 0:
            raise AssertionError("Missing held-out decision")
        g = groups[name]
        modes = {"source": base, "mixed": mixed, "outside": outside, "matched": matched}
        report = compare_groups(y, matched, outside, g)
        result[name] = {
            "total": {k: errors(y, v) for k, v in modes.items()},
            "groups": {
                str(c.group): {
                    "counts": np.bincount(y[g == c.group], minlength=2).tolist(),
                    "fixed": c.change.fixed,
                    "broken": c.change.broken,
                    **{
                        k: errors(y[g == c.group], v[g == c.group])
                        for k, v in modes.items()
                    },
                }
                for c in report.groups
            },
        }
    return {"seed": seed, "calls": calls, "rows": cost, "results": result}


def main(path: Path) -> None:
    start = perf_counter()
    comments = youtube.load(Path("data/youtube.zip"))
    video = sorted({c.video for c in comments})[2]
    source = unique([[c for c in comments if c.video != video]])[0]
    texts, labels = india.load(Path("data/india.csv"))
    _, _, mask = india.screen(india.reference(comments), texts, labels)
    x, y = np.array(texts, dtype=object)[mask], labels[mask]
    base = (
        classifier("word")
        .fit([r.text for r in source], [r.label for r in source])
        .predict(x)
    )
    prior = json.loads(
        Path("docs/results/adaptation-v1.json").read_text(encoding="utf8")
    )
    runs = []
    for old in prior["runs"]:
        record = run(x, y, source, base, old["seed"])
        if (
            record["results"]["digits"]["total"]["mixed"]
            != old["budgets"]["100"]["errors"]["pooled"]
        ):
            raise AssertionError("Pooled comparison differs from archived study")
        runs.append(record)
    counts = np.bincount(y)
    for name in runs[0]["results"]:
        print(name)
        for method in ("mixed", "outside", "matched"):
            e = np.array([r["results"][name]["total"][method] for r in runs])
            ber = 100 * (e / counts).mean(axis=1)
            print(method, e.mean(axis=0), ber.mean(), ber.min(), ber.max())
        for group in runs[0]["results"][name]["groups"]:
            records = [r["results"][name]["groups"][group] for r in runs]
            print(
                group,
                records[0]["counts"],
                *[
                    np.mean([r[m] for r in records], axis=0)
                    for m in ("outside", "matched")
                ],
            )
    result = {
        "budget": BUDGET,
        "calls": 1 + sum(r["calls"] for r in runs),
        "rows": len(x) + sum(r["rows"] for r in runs),
        "seconds": perf_counter() - start,
        "runs": runs,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "artifacts/group-shift.json"))
