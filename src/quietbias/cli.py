"""Audit paired predictions without loading a serialized model."""

import argparse
import csv
from pathlib import Path

from quietbias.audit import AuditReport, audit, audit_model


def demo(threshold: float = 0.5) -> AuditReport:
    from sklearn.linear_model import LogisticRegression

    from quietbias.synthetic import Config, edit, generate

    (train, target), (x, y) = generate(Config(), 0, 2)
    model = LogisticRegression(max_iter=1000).fit(train, target)
    return audit_model(
        lambda batch: model.predict_proba(batch)[:, 1],
        x,
        edit(x, (1,)),
        edit(x, (2,)),
        edit(x, (1, 2)),
        labels=y,
        threshold=threshold,
    )


def read_csv(path: Path, threshold: float = 0.5) -> AuditReport:
    fields = ("original", "a", "b", "both")
    columns = {key: [] for key in fields}
    ids = set()
    labels = []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        header = reader.fieldnames or []
        if len(header) != len(set(header)) or not {"id", *fields} <= set(header):
            raise ValueError(
                "Require unique CSV headers including id,original,a,b,both"
            )
        for row in reader:
            if None in row or None in row.values():
                raise ValueError(f"Wrong column count on line {reader.line_num}")
            key = row["id"].strip()
            if not key or key in ids:
                raise ValueError(f"Missing or duplicate ID on line {reader.line_num}")
            ids.add(key)
            try:
                for field in fields:
                    columns[field].append(float(row[field]))
                if "label" in header:
                    labels.append(int(row["label"]))
            except ValueError:
                raise ValueError(f"Invalid number on line {reader.line_num}") from None
    return audit(**columns, labels=labels or None, threshold=threshold)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="quietbias", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="predict 1 strictly above this probability",
    )
    common.add_argument("--format", choices=["markdown", "json"], default="markdown")
    common.add_argument(
        "--output", type=Path, help="new UTF-8 report file (default stdout)"
    )
    common.add_argument(
        "--minimum", type=int, default=1, help="minimum number of examples"
    )
    common.add_argument(
        "--max-joint-only",
        type=float,
        help="fail above this fraction of joint-only flips",
    )
    common.add_argument(
        "--max-flip", type=float, help="fail when any edit exceeds this flip rate"
    )
    sub.add_parser(
        "demo", parents=[common], help="train a CPU-only synthetic logistic classifier"
    )
    csv_parser = sub.add_parser(
        "audit", parents=[common], help="score a CSV of aligned probabilities"
    )
    csv_parser.add_argument("csv", type=Path)
    args = parser.parse_args(argv)
    if not 0 < args.threshold < 1:
        parser.error("Use a threshold strictly between 0 and 1")
    if args.minimum < 1 or any(
        v is not None and not 0 <= v <= 1 for v in (args.max_joint_only, args.max_flip)
    ):
        parser.error("Use a positive minimum and limits between 0 and 1")
    try:
        result = (
            demo(args.threshold)
            if args.command == "demo"
            else read_csv(args.csv, args.threshold)
        )
        body = result.to_json() if args.format == "json" else result.to_markdown()
        if args.output:
            with args.output.open("x", encoding="utf8") as out:
                out.write(body)
        else:
            print(body, end="")
    except (ValueError, OSError, csv.Error) as exc:
        parser.error(str(exc))
    if result.n < args.minimum:
        parser.exit(2, f"Insufficient evidence ({result.n} < {args.minimum})\n")
    if (
        args.max_joint_only is not None
        and result.joint_only_flips / result.n > args.max_joint_only
    ):
        parser.exit(1, "Joint-only flip rate exceeds limit\n")
    if args.max_flip is not None and any(
        e.flip_rate > args.max_flip for e in result.effects.values()
    ):
        parser.exit(1, "Flip rate exceeds limit\n")
    return 0
