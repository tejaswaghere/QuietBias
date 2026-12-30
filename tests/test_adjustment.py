import json
from dataclasses import asdict

import pytest

from benchmarks.confounding import remove
from quietbias import Example, adjust_errors, length_band
from quietbias.cli import main


def fixture() -> list[Example]:
    rows = []
    for label in (0, 1):
        for present in (0, 1):
            for i in range(18 if label == present else 6):
                rows.append(
                    Example(
                        f"private{label}{present}x{i} "
                        + ("alpha" if present else "other"),
                        label,
                        0,
                    )
                )
    return rows


def test_label_mix_alone():
    result = adjust_errors(fixture(), ("gram:alpha",), group_by=lambda r: r.label)
    assert result.original.gap == result.retained.gap == 0.5
    assert result.adjusted_rates == (0.5, 0.5)
    assert result.adjusted_gap == 0
    assert result.interval_95[0] < 0 < result.interval_95[1]
    assert "alpha" not in result.to_json() and "private" not in result.to_json()


def test_common_support():
    rows = fixture()
    rows.extend(Example(f"new{i} alpha", 1, 0) for i in range(10))
    result = adjust_errors(
        rows,
        ("gram:alpha",),
        group_by=lambda r: (r.label, int(r.text.startswith("new"))),
    )
    assert result.retained_rows == 48 and result.rows == 58
    assert result.retained_strata == 2 and result.strata == 3
    assert result.retained.gap == 0.5 and result.original.gap > 0.5
    result = adjust_errors(rows, ("gram:alpha", "gram:other"), group_by=length_band)
    assert result.retained_rows == 0 and result.interval_95 is None
    assert result.original.gap is result.adjusted_gap is None


def test_pair_order_and_pooled_weights():
    rows = []
    for label, size in [(0, 5), (1, 15)]:
        for j, (a, b) in enumerate(
            [("left", "right"), ("left", ""), ("", "right"), ("", "")]
        ):
            for i in range(size):
                error = j == 0 or (label == 1 and j == 1)
                rows.append(
                    Example(f"{a} x{label}y{j}z{i} {b}", label, label ^ int(error))
                )
    result = adjust_errors(
        rows, ("gram:left", "gram:right"), group_by=lambda r: r.label
    )
    assert result.adjusted_rates == (1, 0.75, 0, 0)
    assert result.adjusted_gap == 0.25
    assert result.interval_95[0] <= 0.25 <= result.interval_95[1]


@pytest.mark.parametrize(
    "cues,group,minimum",
    [
        ((), 0, 1),
        (("a", "a"), 0, 1),
        (("a",), None, 1),
        (("a",), [], 1),
        (("a",), 0, True),
        (("a",), 0, 0),
    ],
)
def test_bad_arguments(cues, group, minimum):
    with pytest.raises(ValueError):
        adjust_errors(fixture(), cues, group_by=lambda _: group, min_support=minimum)


def test_duplicate_across_strata():
    rows = fixture()
    with pytest.raises(ValueError, match="Duplicate"):
        adjust_errors(
            rows + [Example(rows[0].text, 1, 0)],
            ("gram:alpha",),
            group_by=lambda r: r.label,
        )


def test_cli(tmp_path, capsys):
    path = tmp_path / "labels.jsonl"
    path.write_text(
        "".join(json.dumps(asdict(r)) + "\n" for r in fixture()), encoding="utf8"
    )
    args = ["adjust", str(path), "--cue", "gram:alpha"]
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)["adjusted_gap"] == 0
    assert main(args + ["--cue", "gram:other"]) == 2
    assert json.loads(capsys.readouterr().out)["retained_rows"] == 0


def test_edit_and_length_boundaries():
    assert remove("You youth To today", ("to", "you")).split() == ["youth", "today"]
    assert [length_band(Example("x " * i, 0, 0)) for i in (9, 10, 19, 20, 39, 40)] == [
        0,
        1,
        1,
        2,
        2,
        3,
    ]
