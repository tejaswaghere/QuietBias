import numpy as np
import pytest

from quietbias import screen_pairs


def model(batch):
    return batch[:, 1] * batch[:, 3]


def test_measured_cost_and_refinement():
    x = np.random.default_rng(9).uniform(size=(100, 5))
    original = x.copy()
    calls = []

    def bounded(batch):
        calls.append(len(batch))
        assert len(batch) <= 17
        return model(batch)

    r = screen_pairs(
        bounded, x, [1, 2, 3, 4], max_rows=540, keep=1, seed=15, batch_size=17
    )
    assert r.calls == len(calls) and r.evaluated_rows == sum(calls) <= 540
    assert r.pairs_screened == 6 and r.initial_examples == 24
    assert r.final_examples == 93 and r.evaluated_rows == 24 * 11 + 69 * 4
    assert np.array_equal(original, x)
    assert r.finalists[0].columns == (1, 3)
    rng = np.random.default_rng(15)
    donor = rng.permutation(len(x))
    order = rng.permutation(len(x))
    expected = np.abs((x[:, 1] - x[donor, 1]) * (x[:, 3] - x[donor, 3]))
    assert r.finalists[0].initial_contrast == pytest.approx(expected[order[:24]].mean())
    assert r.finalists[0].mean_contrast == pytest.approx(expected[order[:93]].mean())


def test_independent_dense_equivalence():
    x = np.random.default_rng(91).random((36, 5))

    def probability(z):
        return (model(z) + z[:, 0] * z[:, 4]) / 2

    for size in (1, 15, 36, 37, 3000):
        r = screen_pairs(
            probability,
            x,
            [4, 1, 3, 0],
            max_rows=1000,
            keep=6,
            batch_size=size,
            seed=111,
        )
        assert r.evaluated_rows == 396 and r.initial_examples == r.final_examples == 36
        donor = np.random.default_rng(111).permutation(36)

        def score(cols, donor=donor):
            batch = x.copy()
            batch[:, cols] = x[donor][:, cols]
            return probability(batch)

        for c in r.finalists:
            i, j = c.columns
            expected = np.abs(
                probability(x) - score([i]) - score([j]) + score([i, j])
            ).mean()
            assert c.mean_contrast == pytest.approx(expected)


def test_null_tie_seed():
    x = np.ones((20, 5))
    a = screen_pairs(model, x, range(5), max_rows=120, keep=2)
    b = screen_pairs(model, x, range(5), max_rows=120, keep=2)
    assert a == b and a.cutoff_tied and a.finalists[0].mean_contrast == 0


@pytest.mark.parametrize(
    "params",
    [
        {"max_rows": 31},
        {"keep": 0},
        {"batch_size": -1},
        {"max_rows": False},
        {"keep": 1.1},
    ],
)
def test_budget_preflight(params):
    with pytest.raises(ValueError):
        screen_pairs(
            lambda x: pytest.fail("should not predict"),
            np.ones((20, 5)),
            range(5),
            **({"max_rows": 100} | params),
        )


def test_impossible_row_guard():
    x = np.array([[1, 2], [9, 10], [7, 8]], dtype=float)

    def fail(_):
        pytest.fail("Blocked batch must not reach the classifier")

    with pytest.raises(ValueError, match="Blocked"):
        screen_pairs(
            fail, x, [0, 1], max_rows=12, seed=0, validate=lambda r: r[:, 0] <= r[:, 1]
        )
    with pytest.raises(ValueError, match="boolean"):
        screen_pairs(fail, x, [0, 1], max_rows=12, validate=lambda r: True)

    def guard(r):
        r[:] = 0
        return np.ones(len(r), dtype=bool)

    z = np.random.default_rng(14).random((50, 5))
    assert screen_pairs(
        model, z, range(5), max_rows=120, validate=guard
    ) == screen_pairs(model, z, range(5), max_rows=120)


def test_invalid_rows():
    with pytest.raises(ValueError):
        screen_pairs(model, np.full((3, 5), np.nan), [1, 3], max_rows=20)
    with pytest.raises(ValueError):
        screen_pairs(model, np.ones((3, 5)), [1, 1], max_rows=20)
    with pytest.raises(ValueError):
        screen_pairs(
            lambda x: np.ones(len(x)) * 1.01, np.ones((3, 5)), [1, 3], max_rows=20
        )
