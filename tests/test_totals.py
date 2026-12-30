import json
from datetime import date
from itertools import combinations, permutations

import numpy as np
import pytest

from benchmarks.bike import split, week_interval
from quietbias import audit_totals
from quietbias.cli import main


def table(offset=0):
    a = [1 + offset, 3, 4, 7]
    b = [3, 5, 13, 10]
    total = [x + y for x, y in zip(a, b, strict=True)]
    return {
        "a": a,
        "b": b,
        "total": total,
        "copy": total.copy(),
        "constant": [0] * 4,
        "minus": [-x for x in b],
    }


def test_known_answers_and_discovery_only():
    dev, check = table(), table(4)
    check["copy"][1] = 0
    check["new"] = check["total"].copy()
    dev["new"] = [1, 2, 3, 4]
    result = audit_totals(
        dev, dict(reversed(check.items())), target="total", min_rows=4
    )
    assert {(c.columns, c.operation) for c in result.confirmed} == {
        (("a", "b"), "sum"),
        (("a", "minus"), "difference"),
    }
    assert result.ignored_constants == 1
    assert [c.verified_rows for c in result.candidates if c.operation == "copy"] == [3]
    assert len(result.candidates) == 3


def test_safe_integers():
    n = 2**63

    def sample(base):
        return {
            "a": np.array([base, base + 1], dtype=np.uint64),
            "b": [11, 12],
            "target": [base + 11, base + 13],
        }

    result = audit_totals(sample(n), sample(n + 10), target="target", min_rows=2)
    assert result.confirmed[0].columns == ("a", "b")
    wrong = sample(n)
    wrong["target"][0] += 1
    assert not audit_totals(
        wrong, sample(n + 10), target="target", min_rows=2
    ).candidates


def test_index_matches_bruteforce():
    rng = np.random.default_rng(180)

    def create():
        x = {str(i): rng.integers(-5, 6, 40) for i in range(20)}
        x["y"] = x["3"] + x["6"]
        x["duplicate"] = x["6"]
        x["reverse"] = -x["3"]
        return x

    x = create()
    items = [k for k in x if k != "y"]
    expected = {
        ("sum", (a, b))
        for a, b in combinations(sorted(items), 2)
        if np.array_equal(x[a] + x[b], x["y"])
    }
    expected.update(
        ("difference", (a, b))
        for a, b in permutations(items, 2)
        if np.array_equal(x[a] - x[b], x["y"])
    )
    found = audit_totals(x, create(), target="y")
    assert {(f.operation, f.columns) for f in found.candidates} == expected


def test_duplicate_split_and_invalid_types():
    d = table()
    with pytest.raises(ValueError, match="same rows"):
        audit_totals(d, {k: v[::-1] for k, v in d.items()}, target="total", min_rows=2)
    for change in [
        {"a": [0] * 2},
        {"a": [False] * 4},
        {"a": [1.0] * 4},
        {"total": [0] * 4},
        {"extra": [1] * 4},
    ]:
        with pytest.raises(ValueError):
            audit_totals(d, table(2) | change, target="total", min_rows=2)
    with pytest.raises(ValueError):
        audit_totals(d, table(2), target="total")


def test_gate(capsys):
    args = [
        "totals",
        "examples/counts-dev.csv",
        "examples/counts-check.csv",
        "--target",
        "orders",
        "--minimum",
        "4",
    ]
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)["confirmed"] == 1
    assert main(args + ["--fail-on-match"]) == 1


@pytest.mark.parametrize("content", ["x,x\n1,2", "x,y\n1", "x,y\n1,2.5", "x,y\n,3"])
def test_bad_file(tmp_path, content):
    p = tmp_path / "input.csv"
    p.write_text(content)
    with pytest.raises(SystemExit) as exc:
        main(["totals", str(p), str(p), "--target", "x"])
    assert exc.value.code == 2


def test_time_boundaries():
    days = np.array(
        [
            date.fromisoformat(s).toordinal()
            for s in ("2011-08-31", "2011-09-01", "2011-11-01", "2012-01-01")
        ]
    )
    assert np.array_equal(split(days), np.eye(4, dtype=bool))
    assert week_interval(np.ones(21), np.arange(21)) == [1, 1]
