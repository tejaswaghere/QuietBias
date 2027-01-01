import json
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
