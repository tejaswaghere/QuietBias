import json

import numpy as np
import pytest

from quietbias import audit, plan_text, scan_text


def test_multiclass_and_private_cases():
    texts = ["PRIVATE!!", "ok", "PRIVATE!!"]
    plan = plan_text(texts, min_support=2)
    assert len(plan.requests) == 4
    assert "PRIVATE" not in repr(plan)
    cases = plan.cases(("lowercase", "punctuation"))
    assert [c.row for c in cases] == [0, 2]
    assert cases[0].both == "private!"
    calls = []

    def predict(batch):
        calls.append(len(batch))
        return [[0.1, 0.1, 0.8] if t == "private!" else [0.1, 0.8, 0.1] for t in batch]

    report = plan.run(predict, batch_size=3, max_rows=4)
    assert calls == [3, 1]
    assert report.evaluated_rows == 4 and report.reused_rows == 4
    f = report.findings[0]
    assert f.joint_only == 2 and f.joint_only_rate == 1
    assert f.joint_only_rows == (0, 2) and f.skipped["unchanged"] == 1
    assert f.mean_joint_tv == pytest.approx(0.7)
    assert f.mean_contrast == pytest.approx(0.7)
    assert "PRIVATE" not in report.to_json() + report.to_markdown() + repr(cases)
    assert "joint_only_rows" not in json.loads(report.to_json())["findings"][0]
    assert report.findings[1].status == "insufficient"
    assert report.findings[1].joint_only is None


def test_label_only():
    def classify(batch):
        return ["new" if t in ("hello!!", "HELLO!") else "old" for t in batch]

    f = scan_text(classify, ["HELLO!!"], min_support=1, output="labels").findings[0]
    assert f.cancellations == 1 and f.both_flips == 0
    assert f.mean_contrast is f.mean_joint_tv is None


def test_binary_equivalence():
    mapping = {"HELLO!!": 0.8, "hello!!": 0.7, "HELLO!": 0.6, "hello!": 0.5}
    f = scan_text(
        lambda batch: [mapping[t] for t in batch], ["HELLO!!"], min_support=1
    ).findings[0]
    expected = audit(*([v] for v in mapping.values()))
    assert f.mean_contrast == pytest.approx(expected.probability_contrast)
    assert f.joint_only == expected.joint_only_flips == 1


def test_unsupported_and_over_budget():
    def fail(_):
        pytest.fail("Inference must not run")

    assert scan_text(fail, ["abc"]).calls == 0
    with pytest.raises(ValueError, match="Need 4"):
        scan_text(fail, ["ABC!!"], min_support=1, max_rows=3)
    result = scan_text(fail, ["ABC!!"], min_support=1, validate=lambda c: False)
    assert result.findings[0].skipped["rejected"] == 1


@pytest.mark.parametrize(
    ("edit", "reason"),
    [
        (lambda t: t + "A", "order_dependent"),
        (str.lower, "collision"),
        (lambda _: "", "blank"),
    ],
)
def test_bad_edit(edit, reason):
    plan = plan_text(["Test"], {"a": str.lower, "b": edit}, min_support=1)
    assert not plan.requests and plan.groups[0].skipped[reason] == 1


@pytest.mark.parametrize(
    "bad",
    [[], ["a"], [[0.8, 0.8]] * 4, [[1, 0, -1]] * 4, [np.nan] * 4, [1.1] * 4, [0.2] * 3],
)
def test_invalid_predictions(bad):
    with pytest.raises(ValueError):
        scan_text(lambda _: bad, ["HI!!"], min_support=1)


@pytest.mark.parametrize("texts", [[], [""], [None], "not a batch"])
def test_bad_inputs(texts):
    with pytest.raises(ValueError):
        plan_text(texts)


def test_cross_pair_reuse():
    plan = plan_text(["AB  CD!!"], min_support=1)
    r = plan.run(lambda batch: np.zeros(len(batch)))
    assert len(r.findings) == 3
    assert r.evaluated_rows == 7 and r.reused_rows == 5
    assert all(f.eligible == 1 for f in r.findings)
