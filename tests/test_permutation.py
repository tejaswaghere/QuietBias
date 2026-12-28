import numpy as np
import pytest

from benchmarks.transfer import METHODS, generate
from quietbias.measurement import Adapter
from quietbias.permutation import permute, rank_pairs


def test_group():
    x = np.arange(12).reshape(4, 3)
    order = np.array([2, 0, 3, 1])
    result = permute(x, (0, 2), order)
    assert np.array_equal(result[:, 1], x[:, 1])
    assert np.array_equal(result[:, [0, 2]], x[order][:, [0, 2]])
    assert np.array_equal(x, np.arange(12).reshape(4, 3))
    with pytest.raises(ValueError):
        permute(x, (0, 1), np.zeros(4, int))


@pytest.mark.parametrize("method", METHODS)
def test_equal_cost(method):
    x, y = generate(np.random.SeedSequence(42), 128)
    model = Adapter.from_score(lambda z: z[:, 1] * z[:, 2])
    r = rank_pairs(model, x, y, tuple(range(1, 9)), method, 17)
    assert model.calls == (37 if method == "exhaustive" else 11)
    assert model.rows == 128 * model.calls
    if method in {"overlap", "exhaustive", "sensitivity", "diverse"}:
        assert r[1, 2] > 0.01
        assert all(abs(v) < 1e-14 for k, v in r.items() if k != (1, 2))


def test_no_labels_leak_into_overlap():
    x, y = generate(np.random.SeedSequence(4), 80)
    model = Adapter.from_score(lambda z: z[:, 1] + z[:, 3])

    def run(t):
        return rank_pairs(model, x, t, tuple(range(1, 9)), "overlap", 0)

    assert run(y) == run(1 - y)
