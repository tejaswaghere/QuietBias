"""Natural transfer and controlled error discovery with a frozen shortlist."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks import reviews, youtube
from benchmarks.punctuation import classifier
from quietbias import Example, discover_errors


def simulate(seed: int, planted: bool, split: int) -> list[Example]:
    rng = np.random.default_rng([703, seed, split])
    x = rng.random((800, 16)) < 0.25
    a, b = x[:, 0], x[:, 1]
    risk = np.where(a & b, 0.9, np.where(a | b, 0.0, 0.3)) if planted else 0.225
    errors = rng.random(len(x)) < risk
    out = []
    for i, row in enumerate(x):
        # Unique opaque separators prevent reusable adjacent word pairs.
        text = " ".join(
            f"cue{j} id{split}x{i}y{j}" for j, value in enumerate(row) if value
        )
        out.append(Example(f"item{split}x{i} " + text, 0, int(errors[i])))
    return out


def controlled(seed: int, planted: bool) -> dict:
    report = discover_errors(
        simulate(seed, planted, 0), simulate(seed, planted, 1), max_features=16
    )
    target = {"gram:cue0", "gram:cue1"}
    singles = {f.cues[0] for f in report.findings if len(f.cues) == 1}
    pairs = [f for f in report.findings if len(f.cues) == 2]
    return {
        "seed": seed,
        "pairs": report.supported_pairs,
        "marginal": target <= singles,
        "shortlisted": any(set(f.cues) == target for f in pairs),
        "verified": any(
            set(f.cues) == target and f.holm is not None and f.holm <= 0.05
            for f in pairs
        ),
        "any_pass": any(f.holm is not None and f.holm <= 0.05 for f in report.findings),
    }


def unique(parts: list[list[reviews.Review | youtube.Comment]]) -> list[list]:
    seen, authors = set(), set()
    result = []
    for part in parts:
        keep = []
        for r in part:
            author = getattr(r, "author", "")
            key = reviews.normalize(r.text.casefold())
            key = " ".join(key.split())
            if key not in seen and (not author or author not in authors):
                keep.append(r)
            seen.add(key)
            if author:
                authors.add(author)
        result.append(keep)
    return result


def prepare(
    groups: dict[str, list], start: int
) -> tuple[str, str, list[str], list[Example], list[Example]]:
    names = sorted(groups)
    test, dev = names[start], names[(start + 1) % len(names)]
    train = [r for name in names if name not in (dev, test) for r in groups[name]]
    training, discovery, verification = unique([train, groups[dev], groups[test]])

    def label(r: reviews.Review | youtube.Comment) -> int:
        return r.sentiment if isinstance(r, reviews.Review) else r.label

    model = classifier("word").fit(
        [r.text for r in training], [label(r) for r in training]
    )

    def predict(rows: list) -> list[Example]:
        y = model.predict([r.text for r in rows])
        return [Example(r.text, label(r), int(p)) for r, p in zip(rows, y, strict=True)]

    return (
        dev,
        test,
        [r.text for r in training],
        predict(discovery),
        predict(verification),
    )


def transfer(groups: dict[str, list], start: int) -> dict:
    dev, test, training, discovery, verification = prepare(groups, start)
    report = discover_errors(discovery, verification)
    return {
        "dev": dev,
        "test": test,
        "train": len(training),
        "calls": 2,
        "rows": len(discovery) + len(verification),
        "report": json.loads(report.to_json()),
    }


def main(path: Path) -> None:
    start = perf_counter()
    data = {}
    for name, load, archive, attr in [
        ("reviews", reviews.load, "sentences", "source"),
        ("youtube", youtube.load, "youtube", "video"),
    ]:
        groups = {}
        for r in load(Path("data") / (archive + ".zip")):
            groups.setdefault(str(getattr(r, attr)), []).append(r)
        runs = [transfer(groups, i) for i in range(len(groups))]
        data[name] = runs
        for run in runs:
            report = run["report"]
            print(
                name,
                run["test"],
                run["train"],
                run["rows"],
                report["supported_pairs"],
                [
                    (
                        k,
                        len(fs),
                        sum(f["p"] is not None for f in fs),
                        sum((f["verification"]["gap"] or 0) > 0 for f in fs),
                        sum(f["holm"] is not None and f["holm"] <= 0.05 for f in fs),
                    )
                    for k in (1, 2)
                    for fs in [[f for f in report["findings"] if f["order"] == k]]
                ],
            )
    for planted in (True, False):
        results = [controlled(i, planted) for i in range(30)]
        data["planted" if planted else "null"] = results
        print(planted, {k: sum(r[k] for r in results) for k in results[0]})
    data["seconds"] = perf_counter() - start
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf8")


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "artifacts/slices.json"))
