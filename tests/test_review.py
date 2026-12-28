import pytest

from benchmarks.review import proposal, validate


def test_review():
    row = proposal("Hi!! See you")
    assert row["modified"] == "Hi! See you"
    assert row["span"] == [2, 4]
    assert proposal("Wait?? Really!!") is None
    assert proposal("https://example.org!!") is None
    assert validate([row], [{**row, "verdict": "accept"}])["accept"] == 1
    assert validate([row], [{**row, "verdict": "unsure"}])["unsure"] == 1
    for edit in [{"original": "changed"}, {"verdict": "reject"}, {"verdict": "ok"}]:
        with pytest.raises(ValueError):
            validate([row], [{**row, **edit}])
