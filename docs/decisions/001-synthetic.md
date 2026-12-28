# 001 · Measure reliance before building discovery

Accepted for the initial prototype, 2026-12-29.

The first question is whether label flips miss a known dependence. Starting with text would mix edit validity with model behavior. A large plugin interface would also commit us to unknown requirements.

Use NumPy signed cues and paired interventions in src/quietbias/synthetic.py. Keep prediction adapters and scale-specific measurements in measurement.py. Use benchmarks/synthetic.py for fitting, configuration and reporting. One binary score or tree probability call produces each batch. The fixed score gives a known unused copy independently of fitting. Reuse original predictions and retain model parameters and per-seed outcomes.

Masking isolates coefficients for a linear score but creates unsupported inputs. Reversal supplies a complementary supported stress test. Conditional resampling cannot vary one exact copy while holding the other fixed. Tree routing at zero exposes why missingness needs model-specific interpretation. See the [evidence](../results/initial.md).

This design defers multiclass, pipelines, calibrated confidence, text provenance and caching until tests define their contracts.
