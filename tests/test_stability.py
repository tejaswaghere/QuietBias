import pytest

from benchmarks.stability import average, compare, top, trial


def test_align_by_pair():
    a = {(1, 2): 0.5, (1, 3): 0.4, (2, 3): 0.1}
    b = {(2, 3): 0.6, (1, 3): 0.3, (1, 2): 0.1}
    averaged = average([a, b])
    assert averaged[(1, 2)] == pytest.approx(0.3)
    r = compare(a, b)
    assert r["same_winner"] == 0
    assert r["top_two_overlap"] == 0.5
    assert r["contrast_ratio"] == pytest.approx(4 / 9)
    with pytest.raises(ValueError):
        average([a, {}])
    with pytest.raises(ValueError):
        top({(0, 1): 0.5, (0, 2): 0.5}, 1)


def test_design():
    r = trial(9, "logistic")
    assert r["calls"] == 3 * 5 * 37
    assert r["rows"] == 384 * r["calls"]
    assert len(r["panels"]) == 3
    assert all(0 <= c["contrast_ratio"] <= 1 for c in r["comparisons"].values())
