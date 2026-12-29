"""Compare a sparse plan with an independent dense four-way reference."""

import json
import sys
from collections.abc import Callable
from pathlib import Path
from time import perf_counter

import numpy as np

from benchmarks.punctuation import classifier
from benchmarks.youtube import load, split
from quietbias import TextPlan, formatting_edits, plan_text


def check_dense(plan: TextPlan, predict: Callable, batch_size: int = 256) -> dict:
    """Check eligible edits in both implementations on the same fitted model."""
    prediction = plan.run(predict, batch_size=batch_size)
    dense_rows = dense_calls = 0
    for finding in prediction.findings:
        cases = plan.cases(finding.edits)
        if not cases:
            continue
        outputs = []
        for name in ("original", "a", "b", "both"):
            texts = [getattr(c, name) for c in cases]
            chunks = []
            for i in range(0, len(texts), batch_size):
                chunk = texts[i : i + batch_size]
                chunks.append(predict(chunk))
                dense_rows += len(chunk)
                dense_calls += 1
            outputs.append(np.concatenate(chunks))
        x, a, b, ab = outputs
        base = x.argmax(axis=1)
        fa, fb, fab = [p.argmax(axis=1) != base for p in (a, b, ab)]
        observed = [
            int(m.sum()) for m in (fa, fb, fab, ~fa & ~fb & fab, fa & fb & ~fab)
        ]
        expected = [
            finding.a_flips,
            finding.b_flips,
            finding.both_flips,
            finding.joint_only,
            finding.cancellations,
        ]
        if observed != expected or not np.isclose(
            finding.mean_contrast,
            np.mean(np.linalg.norm(x - a - b + ab, ord=1, axis=1)) / 2,
            rtol=0,
            atol=1e-12,
        ):
            raise AssertionError(f"Dense mismatch on {finding.edits}")
    return {
        "scan": json.loads(prediction.to_json()),
        "dense_calls": dense_calls,
        "dense_rows": dense_rows,
    }


def main(path: Path) -> None:
    start = perf_counter()
    data = load(Path("data/youtube.zip"))
    prior = json.loads(Path("docs/results/youtube-v1.json").read_text(encoding="utf8"))
    records = []
    for video in sorted({r.video for r in data}):
        train, test = split(data, video)
        texts = [r.text for r in test]
        edits = formatting_edits()
        plans = [
            plan_text(
                texts,
                {k: edits[k] for k in ("lowercase", "punctuation")},
                min_support=1,
            ),
            plan_text(texts, edits, min_support=1),
        ]
        for mode in ("word", "case_sensitive", "normalized_character"):
            model = classifier("character" if mode == "case_sensitive" else mode)
            if mode == "case_sensitive":
                model.set_params(tfidfvectorizer__lowercase=False)
            model.fit([r.text for r in train], [r.label for r in train])
            original = prior["folds"][video]["models"][mode]
            replay = plans[0].run(model.predict_proba)
            pair = replay.findings[0]
            if (
                pair.eligible != original["both_applicable"]
                or pair.joint_only != original["joint_only_flips"]
            ):
                raise AssertionError("Earlier joint-only findings changed")
            records.append(
                {
                    "video": video,
                    "model": mode,
                    "replay": json.loads(replay.to_json()),
                    "original_rows": original["rows"],
                    "original_calls": original["calls"],
                    **check_dense(plans[1], model.predict_proba),
                }
            )
    for key in ["replay", "scan"]:
        print(
            key,
            [
                (k, sum(r[key][k] for r in records))
                for k in ["calls", "evaluated_rows", "reused_rows"]
            ],
        )
    print(
        {
            k: sum(r[k] for r in records)
            for k in ["original_calls", "original_rows", "dense_calls", "dense_rows"]
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {"records": records, "seconds": perf_counter() - start},
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf8",
    )


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "artifacts/text-scan.json"))
