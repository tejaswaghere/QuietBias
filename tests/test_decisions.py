import json
from pathlib import Path

import numpy as np
import pytest

from benchmarks.mitigation import generated, summarize
from quietbias import compare_decisions
from quietbias.cli import main


def test_paired_decisions():
    result = compare_decisions([0] * 8, np.ones(8, dtype=int), [0] * 8)
    assert result.fixed == 8 and result.broken == 0 and result.error_change == -1
    assert result.discordance_p == pytest.approx(2 / 256)
    same = compare_decisions(["x"], ["y"], ["z"])
    assert same.fixed == same.broken == 0 and same.discordance_p == 1


@pytest.mark.parametrize(
    "y,a,b",
    [
        ([], [], []),
        ([1], [1, 1], [1]),
        ([1], [True], [1]),
        (["a"], [""], ["a"]),
        (["a"], ["a"], [1]),
        ([1], [2.0], [1]),
        ("x", "y", "z"),
    ],
)
def test_invalid_inputs(y, a, b):
    with pytest.raises(ValueError):
        compare_decisions(y, a, b)


def test_compare_cli(capsys):
    args = ["compare", "examples/decisions.jsonl"]
    assert main(args + ["--max-error-increase", "0", "--max-broken", ".25"]) == 0
    output = capsys.readouterr().out
    assert "ticket" not in output and "billing" not in output
    result = json.loads(output)
    assert (
        result["fixed"] == 2
        and result["broken"] == 1
        and result["error_change"] == -0.25
    )
    assert main(args + ["--max-broken", ".24"]) == 1
    assert main(args + ["--minimum", "5"]) == 2
    with pytest.raises(SystemExit):
        main(args + ["--max-broken", "nan"])


def test_repeat_id_and_bad_archive(tmp_path):
    src = tmp_path / "data"
    src.write_text(
        (Path("examples/decisions.jsonl").read_text().splitlines()[0] + "\n") * 2
    )
    with pytest.raises(SystemExit):
        main(["compare", str(src)])
    with pytest.raises(ValueError, match="Unexpected"):
        generated(src, set())


def test_opposite_changes():
    result = summarize(
        np.array([0, 1]),
        np.ones(2, dtype=int),
        np.zeros(2, dtype=int),
        np.array([True, False]),
    )
    assert result["all"]["error_change"] == 0 and result["pair_spam"] is None
    assert result["ham"]["fixed"] == result["spam"]["broken"] == 1
