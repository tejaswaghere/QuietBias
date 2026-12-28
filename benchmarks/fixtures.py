"""Optional pytest fixtures for private SMS review replay."""

import json
import os
from pathlib import Path

import pytest

from benchmarks.punctuation import classifier, partitions
from benchmarks.review import sample, validate
from benchmarks.sms import corpus
from quietbias.regression import Predict


def fit(mode: str) -> Predict:
    texts, y = corpus(Path("data/sms.zip"))
    review = json.loads(
        Path(os.environ["QUIETBIAS_REVIEW"]).read_text(encoding="utf-8-sig")
    )
    validate(sample(texts, y), review)
    train, _ = partitions(texts, y, review)
    estimator = classifier(mode).fit([texts[i] for i in train], y[train])
    return lambda batch: estimator.predict_proba(batch)[:, 1]


@pytest.fixture(scope="session")
def predict_spam() -> Predict:
    return fit("normalized_character")


@pytest.fixture(scope="session")
def baseline_spam() -> Predict:
    return fit("character")
