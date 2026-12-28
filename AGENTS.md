# Working on QuietBias

Read PROJECT_CONTEXT.md, STATUS.md, ROADMAP.md and the relevant decision and result notes before editing. The user authorized continued local work. The 20 punctuation edits were reviewed. Preserve the private verdicts and exclude unsure cases. Respect the user's current scope.

* Keep the environment, artifacts, data and caches in the project on D. No global setup changes. See README.md for PowerShell setup without script activation. Use Python 3.12 and uv.lock. Avoid untrusted model files and never commit weights, downloaded corpora or credentials.
* From the root run .\.venv\Scripts\python.exe -m pytest -q, .\.venv\Scripts\ruff.exe check . and .\.venv\Scripts\ruff.exe format --check . after changes. For scientific changes rerun .\.venv\Scripts\python.exe -m benchmarks.synthetic and compare against docs/results/initial.json excluding timings.
* Use typed, small Python functions. Keep experiment orchestration outside src. Add tests with known answers, adverse controls, failure cases and reproducible seeds. Preserve existing results under versioned paths.
* Label the scale, reference edit, denominator, split, seed, uncertainty and actual inference cost. Distinguish association, model sensitivity and task violations. Never select on final evaluation data. Report negative results.
* Update STATUS.md and ROADMAP.md at milestones. Document decisions, primary references, failure analysis and runnable commands. Explain trade-offs and interview takeaways for Tejas.
* No public repositories, pushes, paid services or publication without explicit approval. Verify project name, dependency licenses and dataset rights before release.
