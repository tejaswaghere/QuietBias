"""A three-class routing model with a known dependence on two formatting cues."""

import numpy as np

from quietbias import plan_text


def predict(batch: list[str]) -> np.ndarray:
    scores = []
    for text in batch:
        # Simulate a ticket router with redundant urgency cues.
        urgent = "!!" in text or text.startswith("URGENT")
        if "billing" in text.lower():
            scores.append([0.1, 0.8, 0.1])
        elif urgent:
            scores.append([0.1, 0.1, 0.8])
        else:
            scores.append([0.8, 0.1, 0.1])
    return np.asarray(scores)


def main() -> None:
    tickets = [
        "URGENT reset password!!",
        "URGENT billing!!",
        "Already resolved",
        "URGENT resend  receipt!!",
    ]
    plan = plan_text(tickets, min_support=2)
    print(f"Scoring {len(plan.requests)} unique strings")
    report = plan.run(predict, max_rows=20)
    print(report.to_markdown())
    for result in report.findings:
        if result.joint_only:
            print(f"Inspect rows {result.joint_only_rows} for {result.edits}")


if __name__ == "__main__":
    main()
