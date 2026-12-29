import json
from dataclasses import asdict

import pytest

from quietbias import Example, discover_errors
from quietbias.cli import main


def logs(prefix: str) -> list[Example]:
    return [
        Example(
            f"{'alpha' if a else ''} {prefix}{i}x{a}{b}{c} {'beta' if b else ''} sep{prefix}{i}x{a}{b}{c} {'gamma' if c else ''}",
            0,
            int(a and (b or (c and i < 6))),
        )
        for a in range(2)
        for b in range(2)
        for c in range(2)
        for i in range(10)
    ]


def test_prioritize_and_keep_fallback():
    dev, test = logs("d"), logs("t")
    ref = [r.text for r in logs("r") if "beta" not in r.text]
    old = discover_errors(dev, test)
    assert old.findings[3].cues == ("gram:alpha", "gram:beta")
    report = discover_errors(dev, test, ranking="coverage", coverage=ref)
    pairs = [f for f in report.findings if len(f.cues) == 2]
    assert pairs[0].cues == ("gram:alpha", "gram:gamma")
    assert pairs[0].coverage_counts == (10, 10, 10, 10)
    assert pairs[1].coverage_counts == (0, 20, 0, 20)
    assert report.coverage_rows == 40
    assert "gamma" not in report.to_json()
    changed = discover_errors(dev, test[:20], ranking="coverage", coverage=ref)
    assert [f.cues for f in report.findings] == [f.cues for f in changed.findings]
    assert all(f.holm is None for f in changed.findings if len(f.cues) == 2)


def test_class_breakdown():
    f = discover_errors(logs("d"), logs("t")).findings[3]
    rows = [
        Example(r.text, "yes" if "beta" in r.text else "no", "no") for r in logs("t")
    ]
    groups = f.by_label(rows)
    assert [c.n for c in groups["yes"].cells] == [20, 0, 20, 0]
    assert [c.errors for c in groups["no"].cells] == [0, 0, 0, 0]
    assert all(g.gap is None for g in groups.values())
    assert f.by_label(logs("t"))[0] == f.verification
    with pytest.raises(ValueError):
        f.by_label(rows, min_support=0)
    with pytest.raises(ValueError):
        f.by_label(rows + [Example(rows[0].text, "yes", "no")])


def test_support_ranking():
    dev = logs("d")
    dev.extend(r for r in logs("e") if "beta" not in r.text)
    report = discover_errors(dev, logs("t"), ranking="support")
    pairs = [f for f in report.findings if len(f.cues) == 2]
    assert pairs[0].cues == ("gram:alpha", "gram:gamma")
    assert pairs[0].coverage_counts is None


@pytest.mark.parametrize(
    "ranking,ref",
    [
        ("gap", ["abc"]),
        ("coverage", None),
        ("coverage", []),
        ("coverage", "abc"),
        ("coverage", [" "]),
        ("coverage", ["HI!!", "hi!"]),
        ("bad", None),
    ],
)
def test_invalid_reference(ranking, ref):
    with pytest.raises(ValueError):
        discover_errors(logs("d"), logs("t"), ranking=ranking, coverage=ref)


def test_reference_leakage():
    for prefix in ("d", "t"):
        with pytest.raises(ValueError, match="Duplicate"):
            discover_errors(
                logs("d"),
                logs("t"),
                ranking="coverage",
                coverage=[logs(prefix)[0].text],
            )


def test_cli_text_only(tmp_path, capsys):
    args = ["discover"]
    for prefix in ("dev", "test", "ref"):
        path = tmp_path / f"{prefix}.jsonl"
        items = [
            asdict(r) if prefix != "ref" else {"text": r.text} for r in logs(prefix)
        ]
        path.write_text("".join(json.dumps(r) + "\n" for r in items), encoding="utf8")
        if prefix == "ref":
            args.extend(["--ranking", "coverage", "--coverage"])
        args.append(str(path))
    assert main(args) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["ranking"] == "coverage"
    assert report["coverage_rows"] == 80
    assert report["findings"][0]["coverage_counts"] == [40, 40]
