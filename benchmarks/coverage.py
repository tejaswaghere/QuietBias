"""Fixed comparison of error gap, discovery support and reference coverage."""

import json
import sys
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks import reviews, youtube
from benchmarks.slices import prepare
from quietbias import Example, discover_errors
from quietbias.discovery import features

METHODS = ("gap", "support", "coverage")


def compare(
    reference: list[str],
    dev: list[Example],
    test: list[Example],
    prior: dict | None = None,
    *,
    simulated: bool = False,
    diagnostics: bool = False,
) -> dict:
    result = {}
    # Only diagnostics use the verification labels.
    index = [(features(r.text), r.label) for r in test] if not simulated else []
    for method in METHODS:
        report = discover_errors(
            dev,
            test,
            ranking=method,
            coverage=reference if method == "coverage" else None,
        )
        if prior and method == "gap" and json.loads(report.to_json()) != prior:
            raise AssertionError("Historical shortlist changed")
        pairs = [f for f in report.findings if len(f.cues) == 2]
        checked = [f for f in pairs if f.verification.gap is not None]
        positive = [f for f in checked if f.verification.gap > 0]
        mix = []
        if not simulated:
            for f in positive:
                a, b = f.cues
                cells = [[] for _ in range(4)]
                for words, y in index:
                    cells[int(a not in words) * 2 + int(b not in words)].append(y)
                proportions = [sum(c) / len(c) for c in cells]
                mix.append(max(proportions) - min(proportions))
        result[method] = {
            "pairs": len(pairs),
            "supported": len(checked),
            "positive": len(positive),
            "holm": sum(f.holm <= 0.05 for f in checked),
            "label_prevalence_ranges": mix,
            "target": sum(
                set(f.cues) == {"gram:cue0", "gram:cue1"} and f.holm <= 0.05
                for f in checked
            )
            if simulated
            else None,
        }
        if diagnostics:
            result[method]["followup"] = [
                {
                    "holm": f.holm,
                    "pooled": asdict(f.verification),
                    "by_label": {
                        str(k): asdict(v) for k, v in f.by_label(test).items()
                    },
                }
                for f in checked
                if f.holm <= 0.05
            ]
    return result


def sample(seed: int, part: int) -> list[Example]:
    rng = np.random.default_rng([917, seed, part])
    x = rng.random((500, 12)) < 0.3
    if part in (1, 2):
        x[:, 2:6] = False
    if part == 3:
        x[:, :2] = False
    a, b = x[:, 0], x[:, 1]
    risk = np.where(a & b, 0.75, np.where(a | b, 0.02, 0.28))
    # Discovery-only failure patterns with stronger gaps.
    if part == 0:
        risk[np.sum(x[:, 2:6], axis=1) >= 2] = 1
    errors = rng.random(len(x)) < risk
    out = []
    for i, row in enumerate(x):
        key = f"p{part}x{i}"
        words = " ".join(f"cue{j} {key}v{j}" for j in np.flatnonzero(row))
        out.append(Example(f"{key} {words}", 0, int(errors[i])))
    return out


def main(path: Path) -> None:
    start = perf_counter()
    prior = json.loads(Path("docs/results/slices-v2.json").read_text(encoding="utf8"))
    results = {}
    for name, load, archive, attr in [
        ("reviews", reviews.load, "sentences", "source"),
        ("youtube", youtube.load, "youtube", "video"),
    ]:
        groups = {}
        for r in load(Path("data") / (archive + ".zip")):
            groups.setdefault(str(getattr(r, attr)), []).append(r)
        runs = []
        for i, old in enumerate(prior[name]):
            source, target, ref, dev, test = prepare(groups, i)
            runs.append(
                {
                    "discovery": source,
                    "test": target,
                    "coverage": len(ref),
                    "calls": 2,
                    "rows": len(dev) + len(test),
                    "results": compare(ref, dev, test, old["report"]),
                }
            )
        results[name] = runs
    for name, part in [("aligned", 2), ("misleading", 3)]:
        results[name] = [
            {
                "seed": i,
                "results": compare(
                    [r.text for r in sample(i, part)],
                    sample(i, 0),
                    sample(i, 1),
                    simulated=True,
                ),
            }
            for i in range(30)
        ]
    for name, runs in results.items():
        for method in METHODS:
            print(
                name,
                method,
                [
                    sum(run["results"][method][k] or 0 for run in runs)
                    for k in ("pairs", "supported", "positive", "holm", "target")
                ],
            )
    results["seconds"] = perf_counter() - start
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "artifacts/coverage.json"))
