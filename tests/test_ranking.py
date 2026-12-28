import numpy as np
import pytest

from quietbias import rank_pairs


def test_product_recovery():
    x = np.random.default_rng(4).random((80, 4))
    calls = []

    def predict(z):
        calls.append(len(z))
        return z[:, 0] * z[:, 3]

    first = rank_pairs(predict, x, [0, 1, 2, 3], repeats=5)
    assert first.calls == len(calls) == 51
    assert first.evaluated_rows == sum(calls)
    assert first.pairs[0].columns == (0, 3)
    assert first.pairs[0].unique_wins == 5
    assert all(p.mean_contrast < 1e-12 for p in first.pairs[1:])
    assert first == rank_pairs(predict, x, [3, 2, 1, 0], repeats=5)


def test_additive_no_winner():
    x = np.random.default_rng(2).random((10, 4))
    result = rank_pairs(lambda z: z.mean(axis=1), x, [0, 1, 2, 3])
    assert result.tied_or_inactive == result.repeats
    assert sum(p.unique_wins for p in result.pairs) == 0


@pytest.mark.parametrize(
    "options",
    [
        {"max_calls": 30},
        {"columns": [1, 1]},
        {"columns": [0, 4]},
        {"columns": [True, 2]},
        {"repeats": 1},
    ],
)
def test_before_call(options):
    options.setdefault("columns", [0, 1, 2])
    with pytest.raises(ValueError):
        rank_pairs(
            lambda _: pytest.fail("unexpected inference"), np.zeros((5, 4)), **options
        )


def test_invalid_predictor():
    with pytest.raises(ValueError):
        rank_pairs(lambda x: x, np.zeros((5, 2)), [0, 1])
