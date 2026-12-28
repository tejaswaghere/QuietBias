"""One inference call per batch, paired by row."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from scipy.special import expit
from sklearn.metrics import accuracy_score, f1_score
from sklearn.tree import DecisionTreeClassifier


@dataclass(frozen=True)
class Prediction:
    probability: np.ndarray
    label: np.ndarray
    score: np.ndarray | None = None


class Adapter:
    def __init__(self, predict: Callable[[np.ndarray], Prediction]):
        self.predict = predict
        self.calls = 0
        self.rows = 0

    @classmethod
    def from_score(cls, function: Callable[[np.ndarray], np.ndarray]) -> "Adapter":
        def predict(x: np.ndarray) -> Prediction:
            s = np.asarray(function(x), dtype=float)
            return Prediction(expit(s), (s > 0).astype(int), s)

        return cls(predict)

    @classmethod
    def from_tree(cls, tree: DecisionTreeClassifier) -> "Adapter":
        classes = np.asarray(tree.classes_)
        if classes.shape != (2,) or set(classes) != {0, 1}:
            raise ValueError("Expected classes 0 and 1")

        def predict(x: np.ndarray) -> Prediction:
            p = tree.predict_proba(x)
            return Prediction(p[:, classes == 1].ravel(), classes[p.argmax(axis=1)])

        return cls(predict)

    def __call__(self, x: np.ndarray) -> Prediction:
        if x.ndim != 2 or not x.size or not np.isfinite(x).all():
            raise ValueError("Expected a nonempty finite matrix")
        self.calls += 1
        self.rows += len(x)
        out = self.predict(x)
        for v in (out.label, out.probability, out.score):
            if v is not None and (v.shape != (len(x),) or not np.isfinite(v).all()):
                raise ValueError("Expected finite vectors aligned with inputs")
        if not np.isin(out.label, [0, 1]).all() or np.any(
            (out.probability < 0) | (out.probability > 1)
        ):
            raise ValueError("Invalid labels or probabilities")
        return out


def metrics(y: np.ndarray, base: Prediction, edited: Prediction) -> dict:
    if (
        not y.size
        or y.shape != base.label.shape
        or y.shape != edited.label.shape
        or not np.isin(y, [0, 1]).all()
    ):
        raise ValueError("Expected aligned nonempty binary labels")
    flips = int(np.count_nonzero(base.label != edited.label))
    delta = edited.probability - base.probability
    return {
        "n": len(y),
        "flips": flips,
        "flip_rate": flips / len(y),
        "mean_abs_dp": float(np.abs(delta).mean()),
        "mean_true_dp": float(np.where(y == 1, delta, -delta).mean()),
        "accuracy": float(accuracy_score(y, edited.label)),
        "macro_f1": float(
            f1_score(y, edited.label, labels=[0, 1], average="macro", zero_division=0)
        )
        if np.unique(y).size == 2
        else None,
    }


def interaction(
    base: Prediction, a: Prediction, b: Prediction, both: Prediction
) -> dict:
    """Aggregate magnitudes to avoid cancellation across opposite-signed rows."""
    result = {}
    for key in ("score", "probability", "label"):
        values = [getattr(p, key) for p in (base, a, b, both)]
        if any(v is None for v in values):
            result[key] = None
            continue
        f, fa, fb, fab = np.stack(values).astype(float)
        if f.ndim != 1 or not f.size:
            raise ValueError("Expected nonempty aligned vectors")
        result[key] = float(np.abs(f - fa - fb + fab).mean())
    return result
