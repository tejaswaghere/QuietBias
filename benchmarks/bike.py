"""A chronological demand classification check with unavailable count components."""

import csv
import io
import json
import sys
from datetime import date
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from quietbias import audit_totals, compare_decisions

DIGEST = "b70182d0d0508e9abbb79306ce5c0cec34869000f8220175ac83d11dbe845401"
CALENDAR = ("hr", "weekday", "workingday", "holiday", "mnth")
PARTS = ("casual", "registered")
FIELDS = (*CALENDAR, *PARTS, "instant", "season", "yr", "weathersit", "cnt")


def load(path: Path) -> tuple[dict[str, np.ndarray], np.ndarray]:
    if sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Unexpected UCI Bike Sharing archive")
    with ZipFile(path) as z:
        rows = list(csv.DictReader(io.StringIO(z.read("hour.csv").decode("utf8"))))
    data = {k: np.array([int(r[k]) for r in rows]) for k in FIELDS}
    days = np.array([date.fromisoformat(r["dteday"]).toordinal() for r in rows])
    if not np.all(np.diff(days * 24 + data["hr"]) > 0):
        raise ValueError("Expected unique ordered hourly observations")
    return data, days


def split(days: np.ndarray) -> list[np.ndarray]:
    boundaries = [date(2011, 9, 1), date(2011, 11, 1), date(2012, 1, 1)]
    periods = np.searchsorted([d.toordinal() for d in boundaries], days, side="right")
    return [periods == i for i in range(4)]


def week_interval(delta: np.ndarray, days: np.ndarray) -> list[float]:
    """Paired seven-day block resampling conditional on fixed predictions."""
    ids = (days - days.min()) // 7
    sums = np.bincount(ids, weights=delta)
    sizes = np.bincount(ids)
    draws = np.random.default_rng(951).integers(len(sizes), size=(5000, len(sizes)))
    return np.quantile(
        sums[draws].sum(axis=1) / sizes[draws].sum(axis=1), [0.025, 0.975]
    ).tolist()


def metrics(
    y: np.ndarray, p: np.ndarray, reference: np.ndarray, days: np.ndarray
) -> dict:
    errors = (p != y).astype(int)
    delta = errors - (reference != y)
    change = compare_decisions(y, reference, p)
    return {
        "errors": change.errors_after,
        "fixed": change.fixed,
        "broken": change.broken,
        "accuracy": float(1 - errors.mean()),
        "balanced_error": float(np.mean([errors[y == c].mean() for c in (0, 1)])),
        "error_change": change.error_change,
        "interval_95": week_interval(delta, days),
    }


def study(data: dict[str, np.ndarray], days: np.ndarray) -> dict:
    train, dev, verify, test = split(days)
    screen = audit_totals(
        {k: v[dev] for k, v in data.items()},
        {k: v[verify] for k, v in data.items()},
        target="cnt",
    )
    y = (data["cnt"] >= 200).astype(int)
    x = np.column_stack([data[k] for k in (*CALENDAR, *PARTS)])
    outputs = {}
    models = {}
    fitted = {}
    for name, components in [
        ("calendar", []),
        ("casual", [5]),
        ("registered", [6]),
        ("both", [5, 6]),
    ]:
        transform = ColumnTransformer(
            [
                (
                    "date",
                    OneHotEncoder(handle_unknown="ignore"),
                    list(range(len(CALENDAR))),
                ),
                ("counts", StandardScaler(), components),
            ]
        )
        model = make_pipeline(transform, LogisticRegression(max_iter=1000)).fit(
            x[train], y[train]
        )
        fitted[name] = model
        outputs[name] = model.predict(x[test])
        models[name] = metrics(y[test], outputs[name], outputs["calendar"], days[test])
    medians = np.median(x[train, -2:], axis=0)
    changes = []
    for name, cols in [
        ("missing_a", [5]),
        ("missing_b", [6]),
        ("missing_both", [5, 6]),
    ]:
        batch = x[test].astype(float)
        batch[:, cols] = medians[np.array(cols) - 5]
        predicted = fitted["both"].predict(batch)
        changes.append(predicted != outputs["both"])
        models[name] = metrics(y[test], predicted, outputs["calendar"], days[test])
    a, b, both = changes
    return {
        "screen": json.loads(screen.to_json()),
        "splits": [int(s.sum()) for s in (train, dev, verify, test)],
        "positives": int(y[test].sum()),
        "medians": medians.tolist(),
        "models": models,
        "flips": [int(d.sum()) for d in changes],
        "joint_only": int((~a & ~b & both).sum()),
        "calls": len(models),
        "rows": len(models) * int(test.sum()),
    }


def main(path: Path) -> None:
    start = perf_counter()
    report = study(*load(Path("data/bike.zip")))
    report["seconds"] = perf_counter() - start
    print(report)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "artifacts/bike.json"))
