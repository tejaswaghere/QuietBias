"""CI invariance checks for reviewed, fully applicable paired interventions."""

import argparse
import json
import math
from pathlib import Path


def assess(
    report: dict, mode: str, minimum: int, max_flip: float, max_dp: float
) -> list[dict]:
    if minimum < 1 or not all(0 <= v <= 1 for v in (max_flip, max_dp)):
        raise ValueError("Invalid count or threshold")
    rows = []
    seen = set()
    for record in report["records"]:
        seed = record["seed"]
        if seed in seen:
            raise ValueError("Duplicate seed")
        seen.add(seed)
        effects = record["runs"][mode]["effects"]
        n = effects["original"]["n"]
        if type(n) is not int or n < 1:
            raise ValueError("Invalid denominator")
        for condition in ("A", "B", "AB", "control"):
            e = effects[condition]
            flips, rate, dp = e["flips"], e["flip_rate"], e["mean_abs_dp"]
            if (
                e["n"] != n
                or type(flips) is not int
                or not 0 <= flips <= n
                or not math.isclose(flips / n, rate)
                or not 0 <= dp <= 1
            ):
                raise ValueError("Inconsistent metrics")
            state = (
                "insufficient"
                if n < minimum
                else "fail"
                if rate > max_flip or dp > max_dp
                else "pass"
            )
            rows.append(
                {
                    "seed": seed,
                    "condition": condition,
                    "status": state,
                    "n": n,
                    "rate": rate,
                    "dp": dp,
                }
            )
    if not rows:
        raise ValueError("No records")
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("--mode", choices=("body_only", "full"), required=True)
    parser.add_argument("--minimum", type=int, required=True)
    parser.add_argument("--max-flip", type=float, required=True)
    parser.add_argument("--max-dp", type=float, required=True)
    args = parser.parse_args()
    try:
        rows = assess(
            json.loads(args.report.read_text(encoding="utf8")),
            args.mode,
            args.minimum,
            args.max_flip,
            args.max_dp,
        )
    except (OSError, TypeError, ValueError, KeyError, OverflowError) as exc:
        parser.error(str(exc))
    print(json.dumps(rows, allow_nan=False))
    if any(r["status"] == "insufficient" for r in rows):
        return 2
    return int(any(r["status"] == "fail" for r in rows))


if __name__ == "__main__":
    raise SystemExit(main())
