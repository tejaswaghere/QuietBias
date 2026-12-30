# Can two columns reveal the answer?

Check integer totals before fitting a classifier or regressor. For example, suppose a team forecasts tomorrow's orders from a table that includes tomorrow's online and walk-in sales. Neither column equals the total, but adding them gives the answer.

```sh
uv run --locked quietbias totals examples/counts-dev.csv examples/counts-check.csv --target orders --minimum 4
```

This example returns one confirmed sum, online plus walk_in. The four-row minimum is for the toy example only. The default is 30 rows per split.

1. Choose a discovery period and a separate verification period. Reserve a later test period for the model.
2. Export two UTF-8 CSV files with matching unique headers, the integer target and the integer columns you want checked. Column order may differ. Remove date strings, floats, identifiers and free text before export. Keep row alignment within each table. Missing values are rejected.
3. Review candidate formulas and when each feature becomes available. A difference is first column minus second column. An identity must hold on every discovery row to be reported. Compare verified_rows with verification_rows. Partial verification remains visible.
4. For a production build that must reject confirmed matches, add --fail-on-match. A full match then exits 1, invalid input exits 2 and a successful check otherwise exits 0. The JSON contains column names and counts. Use non-sensitive headers.

```python
from quietbias import audit_totals

report = audit_totals(discovery_columns, verification_columns, target="orders")
for finding in report.confirmed:
    print(finding.operation, finding.columns)
```

Both inputs are mappings from names to aligned integer sequences. No model or service is called. Use the numeric target before binning it into a class. The exact checker can miss even a one-row discrepancy on discovery. See [limits](decisions/010-totals.md) and [results on hourly rentals](results/bike.md).
