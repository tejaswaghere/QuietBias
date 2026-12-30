import json

import numpy as np
import pytest

from benchmarks.group_shift import draws, partitions
from benchmarks.reweight import local_weights
from quietbias import compare_groups
from quietbias.cli import main


def example():
    return compare_groups(
        ["urgent", "urgent", "routine", "urgent", "routine"],
        ["routine", "routine", "routine", "urgent", "routine"],
        ["urgent", "urgent", "routine", "routine", "routine"],
        ["email"] * 3 + ["chat"] * 2,
    )


def test_regression_hidden_globally():
    r = example()
    assert r.overall.error_change == -0.2
    assert r.classes["urgent"].error_change < 0
    assert r.exit_code() == 0
    assert r.exit_code(max_class_increase=0) == 1
    assert r.exit_code(max_error_increase=0.5, max_broken=0.5) == 0
    assert r.exit_code(max_error_increase=0.49) == 1
    assert r.exit_code(max_broken=0.49) == 1
    assert r.exit_code(minimum=3, max_broken=0) == 2
    assert r.exit_code(minimum_per_class=2, max_broken=0) == 2
    assert "urgent" not in repr(r) + r.to_json()
    assert "email" not in r.to_json()
    assert json.loads(r.to_json(include_names=True))["groups"][1]["group"] == "chat"


def test_missing_true_class_in_one_group():
    r = compare_groups([0, 1, 0], [1, 0, 1], [0, 1, 0], ["x", "x", "y"])
    assert r.exit_code() == 2
    assert json.loads(r.to_json())["groups"][1]["missing_classes"] == 1


@pytest.mark.parametrize("names", [[], [""], [None], ["  "], ["x", "y"], "x"])
def test_groups_invalid(names):
    with pytest.raises(ValueError):
        compare_groups([0], [0], [0], names)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"minimum": True},
        {"minimum_per_class": 0},
        {"max_class_increase": float("nan")},
        {"max_broken": -1},
    ],
)
def test_limits(kwargs):
    with pytest.raises(ValueError):
        example().exit_code(**kwargs)


def test_cli(tmp_path, capsys):
    args = ["compare", "examples/grouped.jsonl", "--max-class-increase", "0"]
    assert main(args) == 0
    capsys.readouterr()
    out = tmp_path / "private.json"
    args += ["--by-group", "--private", str(out)]
    assert main(args) == 1
    public = capsys.readouterr().out
    assert "urgent" not in public and "chat" not in public
    assert "chat" in out.read_text()
    with pytest.raises(SystemExit):
        main(args)
    with pytest.raises(SystemExit):
        main(["compare", "examples/decisions.jsonl", "--by-group"])


def test_draws_match_without_leaking():
    train = np.arange(24)
    y = np.arange(30) % 2
    g = np.array(["a"] * 12 + ["b"] * 18)
    a, b = draws(train, y, g, "a", [1, 2], 10)
    assert len(set(a)) == len(set(b)) == 10
    assert set(a) <= set(train) and set(b) <= set(train)
    assert set(g[a]) == {"b"}
    assert y[a].sum() == y[b].sum()
    y[24:] = 1 - y[24:]
    aa, bb = draws(train, y, g, "a", [1, 2], 10)
    assert np.array_equal(a, aa) and np.array_equal(b, bb)
    with pytest.raises(ValueError):
        draws(train, y, g, "a", [1], 13)


def test_partition_boundaries():
    g = partitions(np.array(["visit WWW.test", "digits 17", "word " * 20]))
    assert list(g["links"]) == ["link", "no_link", "no_link"]
    assert list(g["digits"]) == ["no_digit", "digit", "no_digit"]
    assert list(g["length"]) == ["0", "0", "2"]


def test_weights():
    w = local_weights(np.array([0, 0, 0, 1]))
    assert w.sum() == 4 and w[-1] == w[:3].sum() == 2
    assert list(local_weights(np.array([1, 1]))) == [1, 1]
    with pytest.raises(ValueError):
        local_weights(np.array([2, 1]))
