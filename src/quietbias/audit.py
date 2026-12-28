"""Four-way paired audits of binary classifier outputs."""

import json
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, replace

import numpy as np
from scipy.stats import binomtest

from quietbias.measurement import Prediction, interaction, metrics


@dataclass(frozen=True)
class Effect:
    flips: int
    flip_rate: float
    flip_ci95: tuple[float, float]
    mean_abs_dp: float
    accuracy: float | None
    macro_f1: float | None


@dataclass(frozen=True)
class AuditReport:
    n: int
    threshold: float
    effects: dict[str, Effect]
    joint_only_flips: int
    joint_only_ci95: tuple[float, float]
    cancellation_flips: int
    probability_contrast: float
    label_contrast: float
    calls: int
    evaluated_rows: int

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, allow_nan=False) + "\n"

    def to_markdown(self) -> str:
        lines = [
            "# QuietBias paired audit",
            "",
            f"{self.n:,} aligned examples. Predict class 1 when p > {self.threshold:g}.",
            "",
            "| Condition | Flips | Flip rate | 95% interval | Mean absolute change in p | Accuracy | Macro-F1 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for name, e in self.effects.items():
            low, high = e.flip_ci95
            ci = "n/a" if name == "original" else f"{low:.2%} to {high:.2%}"
            acc = "n/a" if e.accuracy is None else f"{e.accuracy:.2%}"
            f1 = "n/a" if e.macro_f1 is None else f"{e.macro_f1:.4f}"
            lines.append(
                f"| {name} | {e.flips} | {e.flip_rate:.2%} | {ci} | {e.mean_abs_dp:.5f} | {acc} | {f1} |"
            )
        lo, hi = self.joint_only_ci95
        lines.extend(
            [
                "",
                f"**Only the joint edit flipped the label** on {self.joint_only_flips}/{self.n} examples ({self.joint_only_flips / self.n:.2%}, 95% interval {lo:.2%} to {hi:.2%}).",
                "",
                f"Each edit alone flipped the label and combining them restored it on {self.cancellation_flips}/{self.n} examples.",
                "",
                f"Mean absolute four-way contrast was {self.probability_contrast:.6f} on probabilities and {self.label_contrast:.6f} on decisions.",
                "",
                f"QuietBias made {self.calls} prediction calls covering {self.evaluated_rows} rows.",
                "",
                "Exact binomial intervals assume independent examples. Sensitivity alone cannot establish edit validity, shortcut learning or a nonlinear raw score.",
            ]
        )
        return "\n".join(lines) + "\n"


def _bounds(count: int, n: int) -> tuple[float, float]:
    ci = binomtest(count, n).proportion_ci(method="exact")
    return float(ci.low), float(ci.high)


def _vector(values: Sequence[float], n: int) -> np.ndarray:
    p = np.asarray(values, dtype=float)
    if p.shape != (n,) or not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Supply one finite class-1 probability in [0,1] per row")
    return p


def audit(
    original: Sequence[float],
    a: Sequence[float],
    b: Sequence[float],
    both: Sequence[float],
    *,
    labels: Sequence[int] | None = None,
    threshold: float = 0.5,
) -> AuditReport:
    """Compare precomputed class-1 probabilities in matching row order."""
    n = len(original)
    y = _validate(n, threshold, labels)
    return _summarize(original, a, b, both, threshold, y)


def _validate(
    n: int, threshold: float, labels: Sequence[int] | None
) -> np.ndarray | None:
    if n == 0 or not 0 < threshold < 1:
        raise ValueError("Need nonempty data and a threshold strictly between 0 and 1")
    y = None if labels is None else np.asarray(labels)
    if y is not None and (y.shape != (n,) or not np.isin(y, [0, 1]).all()):
        raise ValueError("Supply one binary label per row")
    return y


def _summarize(
    original: Sequence[float],
    a: Sequence[float],
    b: Sequence[float],
    both: Sequence[float],
    threshold: float,
    y: np.ndarray | None,
) -> AuditReport:
    n = len(original)
    predictions = []
    effects = {}
    for name, values in zip(
        ("original", "A", "B", "AB"), (original, a, b, both), strict=True
    ):
        p = _vector(values, n)
        pred = Prediction(p, (p > threshold).astype(int))
        predictions.append(pred)
        base = predictions[0]
        flips = int(np.count_nonzero(pred.label != base.label))
        performance = metrics(y, base, pred) if y is not None else {}
        effects[name] = Effect(
            flips,
            flips / n,
            _bounds(flips, n) if name != "original" else (0.0, 0.0),
            float(np.abs(p - base.probability).mean()),
            performance.get("accuracy"),
            performance.get("macro_f1"),
        )
    fa, fb, fab = [pred.label != base.label for pred in predictions[1:]]
    joint = int((~fa & ~fb & fab).sum())
    cancel = int((fa & fb & ~fab).sum())
    contrast = interaction(*predictions)
    return AuditReport(
        n,
        float(threshold),
        effects,
        joint,
        _bounds(joint, n),
        cancel,
        contrast["probability"],
        contrast["label"],
        0,
        0,
    )


def audit_model(
    predict: Callable,
    original: Sequence,
    a: Sequence,
    b: Sequence,
    both: Sequence,
    *,
    labels: Sequence[int] | None = None,
    threshold: float = 0.5,
    batch_size: int = 256,
) -> AuditReport:
    """Call a class-1 probability function on four pre-aligned input batches."""

    n = len(original)
    if (
        type(batch_size) is not int
        or batch_size < 1
        or not n
        or any(len(v) != n for v in (a, b, both))
    ):
        raise ValueError(
            "Need four aligned nonempty inputs and positive integer batch_size"
        )
    y = _validate(n, threshold, labels)
    calls = 0
    outputs = []
    for values in (original, a, b, both):
        chunks = []
        for start in range(0, n, batch_size):
            batch = values[start : start + batch_size]
            chunks.append(_vector(predict(batch), len(batch)).copy())
            calls += 1
        outputs.append(np.concatenate(chunks))
    return replace(
        _summarize(*outputs, threshold, y),
        calls=calls,
        evaluated_rows=4 * n,
    )
