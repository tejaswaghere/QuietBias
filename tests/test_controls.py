import numpy as np
import pytest

from benchmarks.controls import CASES, evaluate
from quietbias.controls import Scenario, interval
from quietbias.measurement import Adapter


@pytest.mark.parametrize("case", CASES)
def test_truth(case):
    x, y = case.draw(1000, np.random.default_rng(12))
    assert np.array_equal(x[:, 1:3] != 0, x[:, 3:] != 0)
    r = evaluate(Adapter.from_score(case.score), case, x, y)
    e = r["effects"]
    assert r["rows"] == 7000
    assert all(m["matched_flips"] == 0 for m in e.values())
    if case.kind == "xor":
        assert e["A"]["rate"] == e["B"]["rate"] == 1
        assert e["AB"]["rate"] == 0
        assert r["contrast"]["score"] == 12
    else:
        assert r["contrast"]["score"] == 0
    if case.kind == "null":
        assert r["accuracy"] == r["shift_accuracy"]
        assert e["AB"]["dp"] == 0
    if case.kind == "rare":
        assert 0 < e["A"]["rate"] < 0.1
        assert e["A"]["affected_rate"] == 1
    if case.kind == "complement":
        assert e["A"]["flips"] + e["B"]["flips"] == e["AB"]["flips"] == 1000


def test_zero_and_interval():
    case = Scenario("rare", coverage=0)
    x, y = case.draw(10, np.random.default_rng(0))
    assert (
        evaluate(Adapter.from_score(case.score), case, x, y)["effects"]["A"][
            "affected_rate"
        ]
        is None
    )
    assert interval([1, 1])["ci95"] == [1, 1]
    with pytest.raises(ValueError):
        interval([0])
