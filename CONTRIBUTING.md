# Contributing to QuietBias

Open an issue describing the behavior, expected result and a minimal synthetic reproduction. Keep private text, tokens, weights, downloaded datasets and reviewed examples out of issues and commits.

Use Python 3.12 and uv. From a clone run the following.

```sh
uv sync --locked
uv run ruff check .
uv run ruff format --check .
uv run python -m pytest -q
uv run quietbias demo
```

Keep library code in src/quietbias and experiment drivers in benchmarks. Add an independently checkable example for each new metric. Test degenerate inputs, single-class data, deterministic behavior, unavailable outputs and inference costs where relevant.

For scientific changes run `uv run python -m benchmarks.synthetic` and compare artifacts/synthetic.json against docs/results/initial.json excluding timing fields. Keep earlier results intact. State whether an edit is supported by the data, how rows were paired, what the classifier outputs mean, and which data were used to choose thresholds. Report negative results and control comparisons as well as successes.

See [reproduction notes](docs/reproduction.md) and [data credits](docs/research/data.md). Private replay fixtures are optional. The standard tests require no private data.
