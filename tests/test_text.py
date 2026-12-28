import numpy as np
import pytest

from quietbias.discovery import features, screen
from quietbias.envelope import swap, wrap


def test_fisher():
    r = screen(["one one"] * 5 + ["two"] * 5, np.array([1] * 5 + [0] * 5), 2, 1)
    assert len(r) == 2
    assert r[0].p == pytest.approx(2 / 252)
    assert r[0].bh == pytest.approx(r[0].p)
    assert r[0].by == pytest.approx(1.5 * r[0].p)
    assert r[0].mi_nats == pytest.approx(np.log(2))
    assert r[0].risk_difference == 1 and r[0].rows == tuple(range(5))


def test_null():
    assert screen(["a", "a", "a", "a"], np.array([0, 1, 0, 1]), 1) == []
    assert screen(["a", "b", "b", "b"], np.array([0, 1, 0, 1]), 2) == []
    assert screen(["a", "b"] * 2, np.array([0, 0, 1, 1]), 1)[0].p == 1
    with pytest.raises(ValueError):
        screen(["a"], np.array([0]))
    assert {"style:punctuation", "gram:one two", "field:source=azure"} <= features(
        "Source: azure\n\none two!!"
    )


def test_envelope():
    body = "Source: azure\n\nkeep me unchanged"
    original = wrap(body, (1, 0, 1, 0))
    r = swap(original, ("Source", "Route"))
    assert r.rejection is None
    assert r.modified == wrap(body, (0, 1, 1, 0))
    assert [original[i:j] for i, j in r.spans] == ["azure", "north"]
    assert swap(r.modified, r.targets).modified == original
    for text, cols in [
        (body, ("Source",)),
        (original, ("body",)),
        (original, ("Route", "Route")),
        (original.replace("north", "other"), ("Route",)),
    ]:
        assert swap(text, cols).rejection
