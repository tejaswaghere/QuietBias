import numpy as np
import pytest

from benchmarks.punctuation import bounds, evaluate, normalize, partitions
from benchmarks.review import sample


def test_normalized_holdout():
    docs = ["Hi!!", "hi!", "HI!!!"] + [f"row{i}" for i in range(100)]
    train, test = partitions(docs, np.arange(len(docs)) % 2, [{"original": docs[0]}])
    assert set(train).isdisjoint(test)
    assert set(train) | set(test) == set(range(3, len(docs)))
    assert normalize("Wait!!!??") == "wait!?"
    assert 0.18 < bounds(0, 18)[1] < 0.19


def test_review_exclusion():
    docs = [f"row{i}!! category{i % 2}" for i in range(400)]
    labels = np.arange(400) % 2
    review = sample(docs, labels)
    with pytest.raises(ValueError):
        evaluate(docs, labels, review)
    for r in review:
        r["verdict"] = "accept"
    review[0]["verdict"] = "unsure"
    result = evaluate(docs, labels, review)
    assert result["models"]["word"]["edited"]["n"] == 19
    assert result["models"]["normalized_character"]["max_abs_dp"] == 0
    assert result["train"] + result["test"] == 380
