import numpy as np
import pytest

from benchmarks.sms import trial
from quietbias.check import assess


def test_live_invariance():
    y = np.arange(400) % 2
    r = trial([f"message unique{i}" for i in range(400)], y, 4)
    report = {"records": [r]}
    assert all(v["status"] == "pass" for v in assess(report, "body_only", 80, 0, 0))
    assert all(
        v["status"] == "insufficient" for v in assess(report, "body_only", 81, 0, 0)
    )
    assert any(v["status"] == "fail" for v in assess(report, "full", 80, 0, 0))
    r["runs"]["body_only"]["effects"]["A"]["flips"] = 1
    with pytest.raises(ValueError):
        assess(report, "body_only", 1, 0, 0)


def test_invalid():
    with pytest.raises(ValueError):
        assess({"records": []}, "body_only", 1, 0, 0)
