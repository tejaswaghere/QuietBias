import numpy as np
import pytest
from sklearn.tree import DecisionTreeClassifier

from benchmarks.synthetic import evaluate, run
from quietbias.measurement import Adapter, Prediction, metrics
from quietbias.synthetic import Config, edit, generate


def test_generation():
    cfg = Config(train=100, evaluation=100)
    (train, _), (x, y) = generate(cfg, 7, 2)
    assert not np.array_equal(train, x)
    assert np.array_equal(x[:, 1], x[:, 2])
    assert np.array_equal(x, generate(cfg, 7, 2)[1][0])
    assert np.array_equal(x[:, :1], generate(cfg, 7, 0)[1][0])
    assert not np.array_equal(y, generate(cfg, 8, 2)[1][1])


def test_known_agreements_and_shift():
    x, y = generate(Config(content=1, metadata=0), 3, 2)[1]
    flipped = edit(x, (1, 2), reverse=True)
    assert np.all(flipped == (2 * y[:, None] - 1))
    assert np.all(x[:, 1] == -x[:, 0])
    assert np.all(edit(x, (1,))[:, 1] == 0)


@pytest.mark.parametrize("cols", [(), (-1,), (3,), (1, 1)])
def test_invalid_edit(cols):
    with pytest.raises(ValueError):
        edit(np.ones((2, 3)), cols)


@pytest.mark.parametrize(
    "x", [np.empty((0, 1)), np.array([[np.nan]]), np.array([[np.inf]])]
)
def test_invalid_batch(x):
    with pytest.raises(ValueError):
        Adapter.from_score(lambda z: z[:, 0])(x)


def test_boundary_and_product():
    x = np.array([[-1.0, 1, 1], [1, -1, -1]])
    y = np.array([1, 0])
    linear = evaluate(Adapter.from_score(lambda z: z @ np.array([1.0, 2, 2])), x, y)
    e = linear["effects"]
    assert e["mask_A"]["flips"] == e["mask_B"]["flips"] == 0
    assert e["mask_A"]["mean_abs_dp"] > 0
    assert e["mask_AB"]["flips"] == 2
    assert linear["mean_abs_contrast"]["score"] == 0
    assert linear["mean_abs_contrast"]["label"] == 1
    product = evaluate(Adapter.from_score(lambda z: z[:, 1] * z[:, 2]), x, y)
    assert product["mean_abs_contrast"]["score"] == 1


def test_metrics():
    a = Prediction(np.array([0.1, 0.9]), np.array([0, 1]))
    b = Prediction(np.array([0.6, 0.7]), np.array([1, 1]))
    m = metrics(a.label, a, b)
    assert m["flip_rate"] == m["accuracy"] == 0.5
    assert m["macro_f1"] == pytest.approx(1 / 3)
    assert m["mean_abs_dp"] == pytest.approx(0.35)
    assert m["mean_true_dp"] == pytest.approx(-0.35)
    assert metrics(np.ones(2), a, b)["macro_f1"] is None


def test_rare_and_constant():
    x = np.ones((100, 1))
    y = np.zeros(100, dtype=int)
    y[0] = 1
    tree = DecisionTreeClassifier().fit(x, y)
    p = Adapter.from_tree(tree)(x)
    assert np.allclose(p.probability, 0.01)
    assert metrics(y, p, p)["macro_f1"] == pytest.approx(99 / 199)
    with pytest.raises(ValueError):
        run(0, 1, Config(positive=1))


def test_reversed_class_order():
    class Tree:
        classes_ = np.array([1, 0])

        def predict_proba(self, x):
            return np.array([[0.8, 0.2], [0.1, 0.9]])

    p = Adapter.from_tree(Tree())(np.ones((2, 1)))
    assert p.probability.tolist() == [0.8, 0.1]
    assert p.label.tolist() == [1, 0]


def test_extreme_scores():
    p = Adapter.from_score(lambda x: x[:, 0])(np.array([[-1000.0], [1000.0]]))
    assert p.probability.tolist() == [0.0, 1.0]


def test_end_to_end():
    r = run(11, 2, Config())
    assert r["agreement_counts"][1] == r["agreement_counts"][2]
    m = r["models"]
    control = m["controlled"]["effects"]
    assert control["mask_B"]["mean_abs_dp"] == 0
    assert control["mask_A"]["mean_abs_dp"] > 0
    assert m["tree"]["mean_abs_contrast"]["score"] is None
    assert m["logistic"]["mean_abs_contrast"]["score"] < 1e-12
    for model in m.values():
        assert model["rows"] == 1200
        assert model["model_calls"] == 6
        assert (
            model["effects"]["original"]["accuracy"]
            > model["effects"]["reversed"]["accuracy"]
        )
