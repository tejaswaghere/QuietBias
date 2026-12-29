import numpy as np
import pytest

from benchmarks.reviews import Review, drop, fold, inject, paired_interval, rotate
from benchmarks.text_scan import check_dense
from quietbias import plan_text


def test_controls():
    rows = [Review("qbroute0 QB!!", 1, 0)]
    doc = inject(rows, np.random.default_rng(1), False)[0]
    header, body = doc.split("\n")
    assert body == rows[0].text
    assert rotate(rotate(rotate(doc))) == doc
    assert rotate(doc).split()[:2] != header.split()[:2]
    assert rotate(doc).split()[2:] == doc.split()[2:]
    assert drop(drop(doc, "route"), "queue") == drop(drop(doc, "queue"), "route")
    assert drop(doc, "route").endswith(body)
    with pytest.raises(ValueError, match="leaked"):
        fold(rows, [Review("qbroute0 qb!", 2, 1)], 2)


def test_paired_groups():
    assert paired_interval(["a", "a", "b", "b"], [1, 0, 0, 1]) == [0.5, 0.5]


def test_dense_replay():
    plan = plan_text(["HELP!!  Me"] * 2, min_support=2)

    def model(batch):
        return np.array([[0, 1, 0] if t == "help!  me" else [0, 0, 1] for t in batch])

    report = check_dense(plan, model, batch_size=3)
    assert report["dense_rows"] == 24
    assert report["scan"]["evaluated_rows"] == 7
    assert report["scan"]["findings"][0]["joint_only"] == 2
