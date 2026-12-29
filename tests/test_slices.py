import json
from dataclasses import asdict
from math import comb

import pytest

from quietbias import Example, discover_errors
from quietbias.cli import main
from quietbias.slices import _holm


def sample(prefix: str, target: int = 3) -> list[Example]:
    return [
        Example(
            f"{'secret' if i & 1 else ''} {prefix}{j}x{i} {'zone' if i & 2 else ''}",
            "good",
            "bad" if i == target else "good",
        )
        for i in range(4)
        for j in range(20)
    ]


def test_pair_known_cells_and_adjustment():
    report = discover_errors(sample("a"), sample("b"))
    assert report.supported_pairs == 1
    f = report.findings[-1]
    assert f.cues == ("gram:secret", "gram:zone")
    assert f.matches("SECRET in zone") and not f.matches("secret")
    assert [c.errors for c in f.verification.cells] == [20, 0, 0, 0]
    assert f.verification.gap == 1
    assert f.p == pytest.approx(1 / comb(40, 20), abs=1e-18)
    assert f.holm == pytest.approx(3 / comb(40, 20), abs=1e-18)
    assert "secret" not in repr(report) + report.to_json()
    assert "secret" in report.to_json(include_cues=True)


def test_frozen_shortlist_and_missing_support():
    a = sample("a")
    original = discover_errors(a, sample("b"))
    reverse = discover_errors(a, sample("b", 1))
    missing = discover_errors(a, sample("b")[:60])
    for r in (reverse, missing):
        assert [(f.cues, f.discovery) for f in r.findings] == [
            (f.cues, f.discovery) for f in original.findings
        ]
    assert reverse.findings[-1].verification.gap == -1
    assert reverse.findings[-1].p == 1
    assert missing.findings[-1].verification.gap is None
    assert missing.findings[-1].holm is None
    assert _holm([0.02, None, 0.01, 0.8]) == [0.06, None, 0.04, 1.0]
    assert not discover_errors(sample("a", -1), sample("b")).findings
    assert discover_errors(a, sample("b"), max_features=1).supported_pairs == 0


def test_tied_strongest_control():
    rows = [
        Example(r.text, "good", "bad" if "zone" in r.text else "good")
        for r in sample("b")
    ]
    f = discover_errors(sample("a"), rows).findings[-1]
    assert f.verification.gap == 0 and f.p == 1


@pytest.mark.parametrize(
    "kwargs", [{"min_support": False}, {"max_features": 0}, {"top_k": -1}]
)
def test_options(kwargs):
    with pytest.raises(ValueError):
        discover_errors(sample("a"), sample("b"), **kwargs)


def test_invalid_data():
    rows = [Example("HELLO!!", 1, 2)]
    for other in (
        [],
        [Example(" hello! ", 0, 0)],
        [Example("y", True, 1)],
        [Example("z", 1, "1")],
        [Example(" ", 1, 0)],
        rows * 2,
    ):
        with pytest.raises(ValueError):
            discover_errors(rows, other)


def test_cli(tmp_path, capsys):
    args = ["discover"]
    for prefix in ("a", "b"):
        path = tmp_path / f"{prefix}.jsonl"
        path.write_text(
            "".join(json.dumps(asdict(r)) + "\n" for r in sample(prefix)),
            encoding="utf8",
        )
        args.append(str(path))
    local = tmp_path / "private.json"
    args.extend(["--private", str(local)])
    assert main(args) == 0
    output = capsys.readouterr().out
    assert "secret" not in output
    assert json.loads(output)["findings"][-1]["order"] == 2
    assert "secret" in local.read_text()
    with pytest.raises(SystemExit):
        main(args)
