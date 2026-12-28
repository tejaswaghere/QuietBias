import pytest

from benchmarks.youtube import Comment, probe, split


def test_filter():
    rows = [
        Comment("a", "x", "HELLO!!", 1),
        Comment("b", "x", "a", 0),
        Comment("b", "y", "hello!", 1),
        Comment("b", "z", "keep", 0),
    ]
    assert split(rows, "a") == ([rows[-1]], rows[:1])
    with pytest.raises(ValueError):
        split(rows, "missing")


def test_invariance():
    rows = [Comment("a", "", s, i % 2) for i, s in enumerate(["hello", "offer"] * 5)]
    test = [Comment("b", "", "Hello!!", 0), Comment("b", "", "offer", 1)]
    r = probe(rows, test, "normalized_character")
    assert r["both_applicable"] == 1 and r["rows"] == 8
    assert r["effects"]["both"]["mean_abs_dp"] == 0
    assert r["effects"]["both"]["affected_flip_rate"] == 0
    assert r["joint_only_flips"] == 0
