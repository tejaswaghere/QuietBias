import json
import random
from pathlib import Path

import pytest

from quietbias import SourceRow, audit_sources
from quietbias.cli import main
from quietbias.sources import read_sources

TRAIN = read_sources(Path("examples/sources-train.csv"))
TEST = read_sources(Path("examples/sources-test.csv"))


def test_source_only(capsys):
    assert (
        main(["sources", "examples/sources-train.csv", "examples/sources-test.csv"])
        == 0
    )
    out = json.loads(capsys.readouterr().out)
    assert out["source_correct"] == 4
    assert out["within_pairs"] == 2 and out["total_pairs"] == 6
    assert out["model_auc"] == pytest.approx(5 / 6)
    assert out["source_auc"] == out["model_auc"]
    assert out["within_model_auc"] == 0.5
    assert "north" not in str(out)


def test_perfect_separation_has_no_within_estimate():
    report = audit_sources(TRAIN, [TEST[0], TEST[-1]])
    assert report.source_auc == 1 and report.mixed_sources == 0
    assert report.within_model_auc is None


def test_unseen_uses_train_prior():
    out = audit_sources(
        TRAIN[:3], [SourceRow(str(i + 10), "z", "new", int(i == 0)) for i in range(4)]
    )
    assert out.unseen_rows == 4 and out.source_correct == 1
    assert out.source_auc == 0.5 and out.model_auc is None


def test_weighted_reversed_source():
    out = audit_sources(
        TRAIN,
        [
            *TEST,
            SourceRow("10", "k", "south", 1, 0),
            SourceRow("11", "l", "south", 1, 0),
        ],
    )
    assert out.within_model_auc == pytest.approx(1 / 6)
    assert out.source_auc == pytest.approx(7 / 12)


@pytest.mark.parametrize(
    "row",
    [
        SourceRow("1", "v", "north", 1),
        SourceRow("x", "a", "north", 1),
        SourceRow("x", "v", "north", 1),
        SourceRow("x", "v", "north", 1, float("nan")),
        SourceRow("x", "v", "north", True, 0.1),
        SourceRow("x", "v", " ", 1, 0.1),
        TEST[0],
    ],
)
def test_invalid(row):
    with pytest.raises(ValueError):
        audit_sources(TRAIN, [*TEST, row])


def test_empty_class():
    with pytest.raises(ValueError):
        audit_sources(TRAIN, TEST[:2])


@pytest.mark.parametrize(
    "text",
    [
        "id,group,label",
        "id,group,label,source,source",
        "id,group,label,source\n1,g,1",
        "id,group,label,source,score\n1,g,0,s,bad",
    ],
)
def test_csv_errors(tmp_path, text):
    path = tmp_path / "bad.csv"
    path.write_text(text)
    with pytest.raises(SystemExit) as err:
        main(["sources", str(path), "examples/sources-test.csv"])
    assert err.value.code == 2


def test_concentrated_misses_and_boundary():
    rows = [
        SourceRow("10", "u", "s", 1, 0.1),
        SourceRow("11", "u", "s", 1, 0.1),
        SourceRow("12", "u", "s", 0, 0.1),
        SourceRow("13", "v", "s", 1, 0.5),
        SourceRow("14", "v", "s", 0, 0.5),
        SourceRow("15", "v", "s", 0, 0.6),
    ]
    out = audit_sources(TRAIN, rows, threshold=0.5)
    assert out.matched_pairs == 4 and out.mixed_source_groups == 2
    assert out.matched_model_auc == pytest.approx(1.5 / 4)
    assert out.misses.errors == 2 and out.misses.groups_with_errors == 1
    assert out.misses.most_errors_in_one_group == 2
    assert out.misses.row_rate == pytest.approx(2 / 3)
    assert out.misses.mean_group_rate == 0.5
    assert (out.misses.omit_one_min, out.misses.omit_one_max) == (0, 1)
    assert out.false_alarms.errors == 2
    assert audit_sources(TRAIN, reversed(rows), threshold=0.5) == out


def test_one_group_per_class_across_sources():
    rows = [SourceRow("10", "z", "s", 1, 0.6), SourceRow("11", "z", "t", 0, 0.2)]
    out = audit_sources(TRAIN, rows, threshold=0.5)
    assert out.matched_pairs == 0 and out.matched_model_auc is None
    assert out.misses.omit_one_min is None and out.false_alarms.omit_one_max is None
    assert out.misses.groups_with_errors == 0
    assert out.misses.most_errors_in_one_group == 0


def test_no_scores_still_counts_matched_pairs():
    rows = [SourceRow("10", "g", "x", 1), SourceRow("11", "g", "x", 0)]
    out = audit_sources(TRAIN, rows)
    assert out.matched_pairs == 1 and out.matched_model_auc is None
    assert out.misses is None and out.false_alarms is None
    with pytest.raises(ValueError):
        audit_sources(TRAIN, rows, threshold=0.5)


@pytest.mark.parametrize("threshold", [float("inf"), float("nan"), True])
def test_invalid_threshold(threshold):
    with pytest.raises(ValueError):
        audit_sources(TRAIN, TEST, threshold=threshold)


def test_threshold_cli(capsys):
    assert (
        main(
            [
                "sources",
                "examples/sources-train.csv",
                "examples/sources-test.csv",
                "--threshold",
                "0.9",
            ]
        )
        == 0
    )
    data = json.loads(capsys.readouterr().out)
    assert data["false_alarms"]["errors"] == 1
    assert data["misses"]["errors"] == 0
    assert data["matched_model_auc"] is None


@pytest.mark.parametrize("seed", range(5))
def test_against_explicit_pairs_and_group_deletions(seed):
    rng = random.Random(seed)
    rows = [
        SourceRow(
            str(i + 10),
            str(rng.randrange(6)),
            str(rng.randrange(3)),
            i % 2,
            rng.randrange(4),
        )
        for i in range(50)
    ]
    out = audit_sources(TRAIN, rows, threshold=2)
    pairs = [
        (p, n)
        for p in rows
        for n in rows
        if p.label and not n.label and p.source == n.source
    ]
    matched = [(p, n) for p, n in pairs if p.group == n.group]
    for subset, count, auc in (
        (pairs, out.within_pairs, out.within_model_auc),
        (matched, out.matched_pairs, out.matched_model_auc),
    ):
        assert count == len(subset)
        assert auc == sum(
            (p.score > n.score) + 0.5 * (p.score == n.score) for p, n in subset
        ) / len(subset)
    for label, stats in enumerate((out.false_alarms, out.misses)):
        selected = [r for r in rows if r.label == label]
        rates = []
        for group in {r.group for r in selected}:
            left = [r for r in selected if r.group != group]
            rates.append(sum((r.score >= 2) != label for r in left) / len(left))
        assert (stats.omit_one_min, stats.omit_one_max) == (min(rates), max(rates))
