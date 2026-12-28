import numpy as np
import pytest

from benchmarks.search import trial
from quietbias.measurement import Adapter
from quietbias.search import search


def test_budget():
    x = np.ones((4, 4))
    model = Adapter.from_score(lambda z: z[:, 0])
    with pytest.raises(ValueError):
        search(model, x, np.array([1, 1, 0, 0]), (1, 2, 3), 4, "adaptive", 1)
    assert model.calls == 0
    pairs = search(model, x, np.array([1, 1, 0, 0]), (1, 2, 3), 6, "adaptive", 1)
    assert len({p.columns for p in pairs}) == 2 and model.calls == 6
    assert all(p.label_contrast == 0 for p in pairs)


@pytest.mark.parametrize("kind", ["partial", "xor", "shared_xor", "dormant"])
def test_exhaustive(kind):
    r = trial(7, kind)
    assert r["runs"]["exhaustive"]["recall"] == 1
    for k, v in r["runs"].items():
        assert v["calls"] == (79 if k == "exhaustive" else 15)
        assert v["rows"] == 256 * v["calls"]
        assert v["false_positives"] == 0
