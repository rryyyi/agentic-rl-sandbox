# Verification record

This record describes actual local execution, not a prediction of CI results.

## Test and build results

- Python 3.14.4: `python -m pytest -v` → **38 passed in 1.53s**.
- Python 3.11.15: `.venv/Scripts/python.exe -m pytest -q` → **38 passed in 1.32s**. Exact editable import hook verified in the original non-ASCII Windows checkout.
- Python 3.12.12: isolated virtual environment with a built package; full suite → **38 passed in 1.43s**.
- `python -m ruff check .` → **All checks passed!**
- `python -m ruff format --check .` → **22 files already formatted**.
- `python -m pip wheel . --no-deps --no-build-isolation -w dist` → exit 0; wheel built.
- Editable installation, installed console entry point and module entry point exercised successfully.

The tests were developed before the corresponding components. Additional failing regression tests exposed and verified fixes for cancellation handling, factory initialization isolation, SFT tool observations and nested memory aliasing.

## Required sequential execution

The following chain completed successfully in this order:

```bash
python -m pytest -v
python scripts/generate_visuals.py
agentic-rl-sandbox benchmark --tasks 24 --group-size 4 --seed 42 --output outputs/demo
```

The figure generation used 160 tasks, task seeds 42–201, group size 6, and the configuration committed in `assets/benchmark_results.json`.

| Artifact | Bytes | Pixel dimensions | PNG DPI metadata |
|:--|--:|:--|:--|
| policy_benchmark.png | 149,322 | 3520 × 1320 | 219.9894 × 219.9894 |
| grpo_reward_distribution.png | 307,028 | 3300 × 1320 | 219.9894 × 219.9894 |
| failure_attribution.png | 191,365 | 3080 × 1320 | 219.9894 × 219.9894 |

The script requests 220 DPI; PNG stores integer pixels per meter, which explains the metadata rounding. All images were opened and visually inspected for label layout. All three were generated from actual sample results, with no fabricated failures added to zero-count categories.

CLI demo output: 24 matched tasks, 96 group candidates, **53 SFT / 24 DPO / 96 GRPO** records. The full 160-task visual experiment produced **543 SFT / 160 DPO / 960 GRPO** records. JSONL files were parsed by the tests; source metrics are committed while full regenerated traces live under ignored `outputs/`.

## Review

Final review: **self-review (no subagent tool available)**, using the code-review checklist against the approved design, implementation plan and whole project. An author's self-review is weaker than independent review.

Review checked strict action bounds, matched-task grouping, bounded private memories, cancellation semantics, failure precedence, recovered timeouts, actual exhausted episodes, reward decomposition, constant-group normalization, preference direction, SFT observations, CLI argument rejection and empty exports. No unresolved critical or important findings were retained.

Implementation decisions: the requested empty directory is the delivery workspace; the project was built there on a feature branch before initial publication. Normal Python tool installation used already available dependencies. Two additional modules (`benchmark.py`, `__main__.py`) centralize experiment logic and provide the module entry point. Full candidate sampling cost is reported alongside selected-path metrics.

## Local limitations

Docker CLI was present, but its Linux engine was not running. `docker version` could not connect to the engine; no local container build/run success is claimed. The repository supplies a non-root Dockerfile and a CI job that builds and smoke-tests it.

Remote validation completed after publication: [GitHub Actions run 47501856132](https://github.com/rryyyi/agentic-rl-sandbox/actions/runs/47501856132) passed all three jobs: `test (3.11)`, `test (3.13)` and `docker`. The Python jobs run lint, format checks, 38 tests, figure generation and CLI sampling/export; the Docker job built and ran the image. Python 3.13 was executed remotely, not locally. Initial published source commit: `f64880315867332a660209ab40fe717c469fad12`. Remote README and benchmark PNG were also fetched successfully.

The default benchmark is a behavioral simulator and best-of-N selection experiment. Connecting a real LLM, implementing a Judge and integrating an online RL trainer require explicit endpoints or framework bridges; default execution needs none of them.
