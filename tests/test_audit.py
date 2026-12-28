import json
from pathlib import Path

import numpy as np
import pytest

from quietbias import audit, audit_model
from quietbias.cli import demo, main, read_csv

CSV = Path(__file__).resolve().parents[1] / "examples" / "paired.csv"


def test_example():
    report = read_csv(CSV)
    assert report.n == 4 and report.calls == report.evaluated_rows == 0
    assert report.effects["AB"].flips == 2
    assert report.joint_only_flips == report.cancellation_flips == 1
    assert report.effects["A"].accuracy == 0.5
    assert report.effects["AB"].macro_f1 == 0.5
    assert report.label_contrast == 0.75
    assert report.probability_contrast == pytest.approx((0.15 + 1.15 + 0 + 0) / 4)
    assert report.effects["B"].mean_abs_dp == pytest.approx(
        (0.25 + 0.55 + 0.1 + 0.1) / 4
    )
    assert report.to_markdown().isascii()
    assert "stable" not in report.to_json()


def test_batching():
    calls = []

    def predict(values):
        calls.append(len(values))
        return np.array(values)

    p = [0.1, 0.5, 0.9]
    result = audit_model(predict, p, p, p, [0.9, 0.6, 0.9], batch_size=2)
    assert calls == [2, 1] * 4
    assert result.calls == 8 and result.evaluated_rows == 12
    assert result.joint_only_flips == 2
    assert result.effects["AB"].accuracy is None
    assert result.joint_only_ci95[0] < 2 / 3 < result.joint_only_ci95[1]
    assert audit(p, p, p, p, labels=[1] * 3).effects["AB"].macro_f1 is None


@pytest.mark.parametrize(
    "kwargs",
    [{"batch_size": 0}, {"threshold": float("nan")}, {"labels": [2]}, {"labels": []}],
)
def test_reject_before_inference(kwargs):
    audit_inputs = ([0.5],) * 4
    with pytest.raises(ValueError):
        audit_model(
            lambda _: pytest.fail("Unexpected inference"), *audit_inputs, **kwargs
        )


@pytest.mark.parametrize(
    "p", [[float("inf")], [np.nan], [-0.001], [1.1], [[0.2]], [], [0, 0]]
)
def test_bad_probability(p):
    with pytest.raises(ValueError):
        audit([0.1], p, [0.2], [0.3])


def test_cli(tmp_path, capsys):
    out = tmp_path / "report.json"
    args = ["audit", str(CSV), "--format", "json"]
    assert main(args + ["--max-joint-only", ".25"]) == 0
    assert json.loads(capsys.readouterr().out)["joint_only_flips"] == 1
    for flags, expected in [
        (["--max-joint-only", ".24"], 1),
        (["--minimum", "5"], 2),
        (["--max-flip", ".49"], 1),
    ]:
        with pytest.raises(SystemExit) as e:
            main(args + flags)
        assert e.value.code == expected
    assert main(args + ["--output", str(out)]) == 0
    with pytest.raises(SystemExit) as err:
        main(args + ["--output", str(out)])
    assert err.value.code == 2
    assert json.loads(out.read_text())["n"] == 4


@pytest.mark.parametrize(
    "data",
    [
        "x,.1,.2,.3,.4\\nx,.1,.2,.3,.4",
        "x,1,2,3",
        ",.1,.2,.3,.4",
        "x,bad,.2,.3,.4",
        "x,.1,.2,.3,.4,5",
        "",
    ],
)
def test_csv_invalid(tmp_path, data):
    path = tmp_path / "scores.csv"
    path.write_text("id,original,a,b,both\n" + data.replace("\\n", "\n"))
    with pytest.raises(ValueError):
        read_csv(path)


def test_demo_matches_seed_zero():
    result = demo()
    assert result.effects["A"].flips == result.effects["B"].flips == 0
    assert result.joint_only_flips == 52
    assert result.evaluated_rows == 800
