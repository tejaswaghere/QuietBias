import json

import numpy as np
import pytest

from quietbias.regression import Policy, Suite, export


def test_thresholds():
    suite = Suite((("a!", "a"), ("b!", "b")))

    def same(docs):
        return np.full(len(docs), 0.6)

    def changing(docs):
        return np.array([0.8 if d == "a!" else 0.4 for d in docs])

    assert Policy(3, 0, 0).check(suite, changing)["status"] == "insufficient"
    result = Policy(2, 0.5, 1, 0.25).check(suite, changing, same)
    assert result["status"] == "fail" and result["flip_rate_change"] == 0.5
    assert result["mean_abs_dp_change"] == pytest.approx(0.2)
    assert Policy(2, 0.5, 0.2).check(suite, changing)["status"] == "pass"
    with pytest.raises(ValueError):
        Policy(2, 1, 1, 0).check(suite, same)


@pytest.mark.parametrize("bad", [[1], [0, 2], [np.nan, 0.3], [[0.3], [0.4]]])
def test_bad_predictions(bad):
    with pytest.raises(ValueError):
        Suite((("a", "b"),)).measure(lambda _: bad)


def test_generated(tmp_path, monkeypatch):
    path = tmp_path / "review.json"
    rows = [
        {"original": "private!!", "modified": "private!", "verdict": "accept"},
        {"verdict": "unsure"},
    ]
    path.write_text(json.dumps(rows))
    out = tmp_path / "test_generated.py"
    export(path, out, Policy(1, 0, 0, 0))
    assert "private" not in out.read_text()
    with pytest.raises(FileExistsError):
        export(path, out, Policy(1, 0, 0))
    monkeypatch.setenv("QUIETBIAS_REVIEW", str(path))
    import runpy

    check = runpy.run_path(str(out))["test_reviewed_pairs"]
    check(lambda _: [0, 0], lambda _: [0, 0])
    with pytest.raises(AssertionError):
        check(lambda _: [0, 1], lambda _: [0, 0])
    rows[0]["modified"] = "different"
    path.write_text(json.dumps(rows))
    with pytest.raises(AssertionError):
        check(lambda _: [0, 0], lambda _: [0, 0])
    path.write_text(json.dumps(rows * 2))
    with pytest.raises(ValueError):
        Suite.read(path)
