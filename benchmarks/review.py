"""Local, model-blind review of proposed punctuation edits. No inference."""

import json
import re
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from benchmarks.sms import corpus


def proposal(text: str) -> dict | None:
    hits = list(re.finditer(r"!{2,}|\?{2,}", text))
    if len(hits) != 1 or re.search(r"https?://|www\.|@|\d{6,}", text, re.IGNORECASE):
        return None
    hit = hits[0]
    return {
        "original": text,
        "modified": text[: hit.start()] + hit[0][0] + text[hit.end() :],
        "span": [hit.start(), hit.end()],
        "verdict": "pending",
        "reason": "",
    }


def sample(texts: list[str], labels: np.ndarray, count: int = 20) -> list[dict]:
    excluded = set()
    for seed in range(5):
        _, test = train_test_split(
            np.arange(len(labels)), test_size=0.2, random_state=seed, stratify=labels
        )
        excluded.update(test)
    rows = []
    for i in np.random.default_rng(872).permutation(len(texts)):
        if i in excluded:
            continue
        row = proposal(texts[i])
        if row:
            rows.append({"row": int(i), **row})
            if len(rows) == count:
                break
    if not rows:
        raise ValueError("No eligible edits")
    return rows


def validate(expected: list[dict], actual: list[dict]) -> dict:
    counts = dict.fromkeys(["pending", "accept", "reject", "unsure"], 0)
    for a, b in zip(expected, actual, strict=True):
        if not isinstance(b, dict) or not {"reason", "verdict"} <= b.keys():
            raise ValueError("Missing review fields")
        if {**a, "verdict": b["verdict"], "reason": b["reason"]} != b or b[
            "verdict"
        ] not in counts:
            raise ValueError("Only edit verdict and reason using supported values")
        if not isinstance(b["reason"], str) or (
            b["verdict"] == "reject" and not b["reason"].strip()
        ):
            raise ValueError("Use text for notes and explain rejected examples")
        counts[b["verdict"]] += 1
    return counts


def main() -> None:
    rows = sample(*corpus(Path("data/sms.zip")))
    path = Path("artifacts/punctuation-review.json")
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        with path.open("x", encoding="utf8") as f:
            json.dump(rows, f, ensure_ascii=False, indent=2)
    print(path, validate(rows, json.loads(path.read_text(encoding="utf-8-sig"))))


if __name__ == "__main__":
    main()
