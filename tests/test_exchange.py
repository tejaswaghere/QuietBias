import json

import pytest

from quietbias.cli import main


def write(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf8")


@pytest.fixture
def files(tmp_path):
    src = tmp_path / "input.jsonl"
    write(src, [{"text": "HEllo!!"}, {"text": "ab"}])
    requests = tmp_path / "requests.jsonl"
    args = ["text", str(src), "--minimum", "1"]
    assert main(args + ["--requests", str(requests)]) == 0
    items = [json.loads(line) for line in requests.read_text().splitlines()]
    assert len(items) == 4
    return args, items, tmp_path / "pred.jsonl"


@pytest.mark.parametrize("labels", [True, False])
def test_reorder(files, capsys, labels):
    args, items, path = files
    capsys.readouterr()
    rows = []
    for item in reversed(items):
        positive = item["text"] == "hello!"
        data = (
            {"label": "high" if positive else "low"}
            if labels
            else {"probabilities": [0, 1, 0] if positive else [1, 0, 0]}
        )
        rows.append({"id": item["id"], **data})
    write(path, rows)
    assert main(args + ["--predictions", str(path), "--format", "json"]) == 0
    output = capsys.readouterr().out
    assert "hello" not in output.lower()
    report = json.loads(output)
    assert report["calls"] == 0
    assert report["findings"][0]["joint_only"] == 1


@pytest.mark.parametrize(
    "case",
    [
        "unknown",
        "duplicate",
        "missing",
        "mixed",
        "invalid",
        "overwrite",
        "insufficient",
    ],
)
def test_reject(files, case):
    args, items, path = files
    rows = [{"id": r["id"], "label": 0} for r in items]
    match case:
        case "unknown":
            rows[0]["id"] = "other"
        case "duplicate":
            rows.append(rows[0])
        case "missing":
            rows.pop()
        case "mixed":
            rows[0] = {"id": rows[0]["id"], "probabilities": [0.1, 0.9]}
        case "invalid":
            rows[0]["label"] = None
        case "insufficient":
            args[-1] = "2"
    write(path, rows)
    before = path.read_bytes()
    with pytest.raises(SystemExit) as exc:
        main(
            args + ["--requests" if case == "overwrite" else "--predictions", str(path)]
        )
    assert exc.value.code == 2 and path.read_bytes() == before


def test_private_review(files):
    args, items, path = files
    review = path.with_name("review.jsonl")
    write(path, [{"id": r["id"], "label": int(r["text"] == "hello!")} for r in items])
    args += ["--review", str(review)]
    with pytest.raises(SystemExit):
        main(args)
    assert not review.exists()
    args += ["--predictions", str(path)]
    assert main(args) == 0
    with pytest.raises(SystemExit):
        main(args)
    assert json.loads(review.read_text()) == {
        "edits": ["lowercase", "punctuation"],
        "row": 0,
        "original": "HEllo!!",
        "a": "hello!!",
        "b": "HEllo!",
        "both": "hello!",
    }
