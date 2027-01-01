"""Audit paired predictions without loading a serialized model."""

import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path

from quietbias.adjustment import adjust_errors, length_band
from quietbias.audit import AuditReport, audit, audit_model
from quietbias.decisions import compare_by_class, compare_decisions
from quietbias.exchange import (
    read_decisions,
    read_examples,
    read_grouped_decisions,
    read_plan,
    read_texts,
    score_file,
    write_requests,
    write_review,
)
from quietbias.groups import compare_groups
from quietbias.overlap import audit_overlap
from quietbias.slices import discover_errors
from quietbias.sources import audit_sources, read_sources
from quietbias.totals import audit_totals, read_totals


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
    text_parser = sub.add_parser(
        "text", help="prepare text probes or join external predictions"
    )
    text_parser.add_argument(
        "input", type=Path, help="JSONL with one text field per row"
    )
    text_parser.add_argument("--minimum", type=int, default=10)
    text_parser.add_argument(
        "--format", choices=["json", "markdown"], default="markdown"
    )
    text_parser.add_argument(
        "--review",
        type=Path,
        help="with --predictions, write private joint-only cases to a new JSONL file",
    )
    action = text_parser.add_mutually_exclusive_group()
    action.add_argument(
        "--requests", type=Path, help="write a new private JSONL file containing text"
    )
    action.add_argument(
        "--predictions", type=Path, help="JSONL with id and label or probabilities"
    )
    slices = sub.add_parser(
        "discover", help="verify text error patterns on independent prediction logs"
    )
    slices.add_argument("discovery", type=Path)
    slices.add_argument("verification", type=Path)
    slices.add_argument(
        "--ranking", choices=["gap", "support", "coverage"], default="gap"
    )
    slices.add_argument(
        "--coverage", type=Path, help="separate text-only JSONL for coverage ranking"
    )
    slices.add_argument("--minimum", type=int, default=10)
    slices.add_argument("--features", type=int, default=100)
    slices.add_argument("--top", type=int, default=5)
    slices.add_argument(
        "--private", type=Path, help="new local JSON with potentially sensitive words"
    )
    adjust = sub.add_parser(
        "adjust",
        help="compare a fixed cue group at a shared label or length distribution",
    )
    adjust.add_argument("input", type=Path)
    adjust.add_argument(
        "--cue",
        action="append",
        required=True,
        help="a discovered feature name, repeat for a pair",
    )
    adjust.add_argument(
        "--by", choices=("label", "length", "label-length"), default="label-length"
    )
    adjust.add_argument("--minimum", type=int, default=5)
    compare = sub.add_parser(
        "compare", help="compare aligned classifier decisions from JSONL"
    )
    compare.add_argument("input", type=Path)
    compare.add_argument(
        "--by-group",
        action="store_true",
        help="also enforce limits within each group and require every observed class",
    )
    compare.add_argument(
        "--private",
        type=Path,
        help="with --by-group, save a new JSON report with group and class names",
    )
    compare.add_argument("--minimum", type=int, default=1)
    compare.add_argument(
        "--max-broken",
        type=float,
        help="maximum fraction of all rows newly misclassified",
    )
    compare.add_argument(
        "--max-error-increase",
        type=float,
        help="maximum absolute increase in error rate",
    )
    compare.add_argument(
        "--max-class-increase",
        type=float,
        help="maximum error rate increase in any observed true class",
    )
    compare.add_argument(
        "--minimum-per-class",
        type=int,
        default=1,
        help="minimum rows for each observed true class",
    )
    overlap = sub.add_parser(
        "overlap", help="check two text JSONL files for overlap before evaluation"
    )
    overlap.add_argument("reference", type=Path)
    overlap.add_argument("evaluation", type=Path)
    overlap.add_argument("--similarity", type=float, default=0.8)
    overlap.add_argument("--max-linked", type=float)
    overlap.add_argument(
        "--private", type=Path, help="new local JSONL of row numbers and groups"
    )
    totals = sub.add_parser(
        "totals",
        help="check whether integer features reconstruct a target on two CSV splits",
    )
    totals.add_argument("discovery", type=Path)
    totals.add_argument("verification", type=Path)
    totals.add_argument("--target", required=True)
    totals.add_argument("--minimum", type=int, default=30)
    totals.add_argument("--fail-on-match", action="store_true")
    sources = sub.add_parser(
        "sources", help="Check binary label association with dataset source"
    )
    sources.add_argument("train", type=Path)
    sources.add_argument("evaluation", type=Path)
    sources.add_argument(
        "--threshold",
        type=float,
        help="count model scores at or above this cutoff as positive",
    )
    args = parser.parse_args(argv)
    if args.command == "sources":
        try:
            report_sources = audit_sources(
                read_sources(args.train),
                read_sources(args.evaluation),
                threshold=args.threshold,
            )
            print(json.dumps(asdict(report_sources), indent=2, allow_nan=False))
            return 0
        except (csv.Error, ValueError, TypeError, OSError) as exc:
            parser.error(str(exc))
    if args.command == "totals":
        try:
            result = audit_totals(
                read_totals(args.discovery),
                read_totals(args.verification),
                target=args.target,
                min_rows=args.minimum,
            )
            print(result.to_json(), end="")
            return int(args.fail_on_match and bool(result.confirmed))
        except (csv.Error, ValueError, TypeError, OSError) as exc:
            parser.error(str(exc))
    if args.command == "overlap":
        if args.max_linked is not None and not 0 <= args.max_linked <= 1:
            parser.error("--max-linked must be between 0 and 1")
        try:
            links = audit_overlap(
                read_texts(args.reference),
                read_texts(args.evaluation),
                threshold=args.similarity,
            )
            if args.private:
                with args.private.open("x", encoding="utf8") as stream:
                    for i, g in enumerate(links.group_ids):
                        stream.write(
                            json.dumps(
                                {
                                    "row": i,
                                    "group": g,
                                    "linked": links.linked[i],
                                    "direct": links.reasons[i],
                                }
                            )
                            + "\n"
                        )
            print(links.to_json(), end="")
            return int(
                args.max_linked is not None
                and links.linked_rows / links.evaluation_rows > args.max_linked
            )
        except (TypeError, ValueError, OSError) as exc:
            parser.error(str(exc))
    if args.command == "compare":
        if (
            args.minimum < 1
            or args.minimum_per_class < 1
            or any(
                v is not None and not 0 <= v <= 1
                for v in (
                    args.max_broken,
                    args.max_error_increase,
                    args.max_class_increase,
                )
            )
        ):
            parser.error("Use a positive minimum and limits between 0 and 1")
        try:
            if args.by_group:
                grouped = compare_groups(*read_grouped_decisions(args.input))
                code = grouped.exit_code(
                    minimum=args.minimum,
                    minimum_per_class=args.minimum_per_class,
                    max_broken=args.max_broken,
                    max_class_increase=args.max_class_increase,
                    max_error_increase=args.max_error_increase,
                )
                if args.private:
                    with args.private.open("x", encoding="utf8") as stream:
                        stream.write(grouped.to_json(include_names=True))
                print(grouped.to_json(), end="")
                return code
            if args.private:
                parser.error("--private requires --by-group")
            decisions = read_decisions(args.input)
            change = compare_decisions(*decisions)
            classes = compare_by_class(*decisions)
            smallest = min(c.n for c in classes.values())
            worst = max(c.error_change for c in classes.values())
        except (TypeError, ValueError, OSError) as exc:
            parser.error(str(exc))
        print(
            json.dumps(
                {
                    **asdict(change),
                    "observed_classes": len(classes),
                    "smallest_class": smallest,
                    "worst_class_change": worst,
                },
                indent=2,
            )
        )
        if change.n < args.minimum or smallest < args.minimum_per_class:
            return 2
        return int(
            (args.max_class_increase is not None and worst > args.max_class_increase)
            or (
                args.max_broken is not None
                and change.broken / change.n > args.max_broken
            )
            or (
                args.max_error_increase is not None
                and change.error_change > args.max_error_increase
            )
        )
    if args.command == "adjust":
        group = {
            "label": lambda r: r.label,
            "length": length_band,
            "label-length": lambda r: (r.label, length_band(r)),
        }[args.by]
        try:
            comparison = adjust_errors(
                read_examples(args.input),
                tuple(args.cue),
                group_by=group,
                min_support=args.minimum,
            )
            print(comparison.to_json(), end="")
            return 0 if comparison.retained_rows else 2
        except (TypeError, ValueError, OSError) as exc:
            parser.error(str(exc))
    if args.command == "discover":
        try:
            report = discover_errors(
                read_examples(args.discovery),
                read_examples(args.verification),
                min_support=args.minimum,
                max_features=args.features,
                top_k=args.top,
                ranking=args.ranking,
                coverage=read_texts(args.coverage) if args.coverage else None,
            )
            if args.private:
                with args.private.open("x", encoding="utf8") as out:
                    out.write(report.to_json(include_cues=True))
            print(report.to_json(), end="")
            return 0
        except (ValueError, TypeError, OSError) as exc:
            parser.error(str(exc))
    if args.command == "text":
        try:
            if args.review and not args.predictions:
                parser.error("--review requires --predictions")
            plan = read_plan(args.input, args.minimum)
            if not plan.requests:
                parser.exit(
                    2, "No pair meets minimum support. No predictions needed.\n"
                )
            if args.predictions:
                report = score_file(plan, args.predictions)
                if args.review:
                    write_review(plan, report, args.review)
                print(
                    report.to_json() if args.format == "json" else report.to_markdown(),
                    end="",
                )
            else:
                if args.requests:
                    write_requests(plan, args.requests)
                print(
                    f"{plan.n} documents, {len(plan.requests)} unique predictions required"
                )
            return 0
        except (ValueError, TypeError, OSError, OverflowError) as exc:
            parser.error(str(exc))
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
