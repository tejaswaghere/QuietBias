import json
from itertools import combinations

import numpy as np
import pytest

from benchmarks.adaptation import threshold
from benchmarks.india import screen
from benchmarks.style_transfer import style
from quietbias import audit_overlap, compare_by_class
from quietbias.cli import main


def test_exact_template_and_private():
    template = "Secret visit https://example.org/b to see order 456"
    r = audit_overlap(
        ["Hi!!!", template],
        [" hi! ", "HI!!", "secret visit www.test.us to see order 100", "bye"],
    )
    assert r.reasons == ("normalized", "normalized", "template", None)
    assert r.group_ids == (0, 0, 2, 3)
    assert r.linked_rows == 3 and r.groups == 3
    assert "Secret" not in repr(r) + r.to_json()
    assert "group_ids" not in r.to_json()
    assert audit_overlap(["Code 123"], ["code 456"]).linked_rows == 0


def test_transitive_links_and_boundary():
    t = ["a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l"]
    a, b, c, d = [" ".join(t[i : i + 9]) for i in range(4)]
    r = audit_overlap([a], [d, b, c], threshold=0.75)
    assert r.reasons == (None, "near", None)
    assert r.group_ids == (0, 0, 0)
    assert r.linked_rows == 3
    assert audit_overlap([a], [b], threshold=0.751).linked_rows == 0


def test_repeated_template_retains_direct_reasons():
    reference = ["order number 555 is now ready today"]
    texts = ["order number 222 is now ready today", *reference] * 100
    r = audit_overlap(reference, texts)
    assert r.direct == {"normalized": 100, "template": 100, "near": 0}
    assert r.groups == 1 and r.linked_rows == r.largest_group == 200
    r = audit_overlap(["order number 333 is now ready today later"], texts)
    assert r.direct["near"] == 200


def test_against_all_pairs():
    rng = np.random.default_rng(112)
    texts = [" ".join(rng.choice(list("abcd"), size=11)) for _ in range(32)]

    def grams(s):
        x = s.split()
        return {tuple(x[i : i + 3]) for i in range(len(x) - 2)}

    groups = [{i} for i in range(len(texts))]
    for i, j in combinations(range(len(texts)), 2):
        a, b = grams(texts[i]), grams(texts[j])
        if len(a & b) / len(a | b) >= 0.23:
            union = groups[i] | groups[j]
            for k in union:
                groups[k] = union
    assert audit_overlap(["none"], texts, threshold=0.23).group_ids == tuple(
        min(g) for g in groups
    )


def test_conflicts():
    stats, keep, one = screen(
        ["hi"], ["HI", "A", "a", "b", "b"], np.array([0, 0, 1, 1, 1])
    )
    assert stats["conflicting_rows"] == 2
    assert keep.tolist() == [False, False, False, True, True]
    assert one.tolist() == [False, False, False, True, False]


@pytest.mark.parametrize(
    "texts,value",
    [
        ([], 1),
        ([" "], 1),
        ("abc", 1),
        (["ok"], True),
        (["ok"], 0),
        (["ok"], np.nan),
        (["ok"], 1.1),
    ],
)
def test_invalid(texts, value):
    with pytest.raises(ValueError):
        audit_overlap(["original"], texts, threshold=value)


def test_cli(tmp_path, capsys):
    src = tmp_path / "src"
    src.write_text('{"text":"unshared"}\n')
    out = tmp_path / "groups"
    args = ["overlap", str(src), str(src), "--max-linked", "0", "--private", str(out)]
    assert main(args) == 1
    assert "unshared" not in capsys.readouterr().out + out.read_text()
    assert json.loads(out.read_text())["linked"]
    with pytest.raises(SystemExit):
        main(args)


def test_class_regression(capsys):
    result = compare_by_class(["a", "b", "a"], ["b", "b", "a"], ["a", "a", "a"])
    assert result["a"].error_change == -0.5 and result["b"].error_change == 1
    args = ["compare", "examples/decisions.jsonl"]
    assert main(args + ["--max-class-increase", "0"]) == 1
    summary = json.loads(capsys.readouterr().out)
    assert summary["worst_class_change"] == 1 and summary["error_change"] < 0
    assert main(args + ["--minimum-per-class", "2"]) == 2


def test_threshold_and_style():
    assert threshold(np.array([-3.0, -2.0, -1.0, 0.0]), np.array([0, 0, 1, 1])) == -2.0
    assert threshold(np.zeros(2), np.array([0, 1])) == 0.0
    with pytest.raises(ValueError):
        threshold(np.zeros(2), np.zeros(2))
    assert style("item 123!") == style("word 456!")
