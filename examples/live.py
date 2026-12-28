"""Run with uv run python examples/live.py. No downloads."""

from sklearn.linear_model import LogisticRegression

from quietbias import audit_model
from quietbias.synthetic import Config, edit, generate


def main() -> None:
    (train, target), (x, y) = generate(Config(), seed=0, copies=2)
    model = LogisticRegression(max_iter=1000).fit(train, target)
    positive = list(model.classes_).index(1)
    report = audit_model(
        lambda batch: model.predict_proba(batch)[:, positive],
        x,
        edit(x, (1,)),
        edit(x, (2,)),
        edit(x, (1, 2)),
        labels=y,
        batch_size=64,
    )
    print(report.to_markdown())


if __name__ == "__main__":
    main()
