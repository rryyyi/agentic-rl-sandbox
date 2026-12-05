# Agentic RL Sandbox Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Deliver the approved offline-first multi-agent rollout and verification framework, measured visualizations, bilingual documentation and GitHub source.

**Architecture:** Validated actions drive a seeded dependency-task simulator. Isolated policies execute through an async engine; a deterministic verifier scores trajectories and exporters prepare training records. CLI and plotting share one benchmark implementation.

**Tech Stack:** Python 3.11+, Pydantic v2, asyncio, dataclasses, httpx, pytest, ruff, matplotlib.

**Spec:** docs/superpowers/specs/2026-12-05-agentic-rl-sandbox-design.md

## Global Constraints

- Python 3.11+; no API keys required for the default path.
- Strict action validation and typed public interfaces.
- No unfinished functions or pending-work markers.
- Real experiments at 220 DPI; matched tasks, explicit selection cost.
- Preserve remote history; do not store credentials.

## Review Focus

- Invalid numeric and extra-field actions: test rejection in Task 1.
- Shared state and scheduling dependence: test deterministic concurrent batches in Task 2.
- Cancellation and adapter errors: test propagated cancellation and isolated failures in Task 2.
- Singleton/constant reward groups and unrelated prompts: test zero advantages and task-safe pairs in Task 3.
- Empty export sets and invalid CLI arguments: test valid empty files and nonzero argument failures in Task 4.

### Task 1: Typed environment contracts

**Files:** pyproject.toml, src/agentic_rl_sandbox/{__init__,schemas,env}.py, tests/test_schemas.py, tests/test_env_rollout.py.
**Interfaces:** ActionSpace.validate(value) -> Action; TaskEnvironment(config, seed); reset() -> Observation; step(action) -> StepRecord. Config includes max_steps, timeout_probability, obstacle_probability. Terminal success requires checked completion and answer.

- [ ] Write schema boundary tests and environment dependency/timeout/recovery tests.
- [ ] Run tests; expected missing-module failure before implementation.
- [ ] Implement validated models and seeded state transitions.
- [ ] Run focused tests; expected all pass. Commit deliverable.

### Task 2: Policies and asynchronous multi-agent sampling

**Files:** src/agentic_rl_sandbox/{policies,rollout}.py; tests/test_env_rollout.py; tests/test_policies.py.
**Interfaces:** BasePolicy.act(observation, memory, persona) -> action dictionary; PolicyConfig; Memory; Persona. AsyncRolloutEngine(policy_factory, env_config, concurrency, decision_timeout).run(task_seeds, group_size=1) -> list[Trajectory].

- [ ] Write tests for reproducibility, groups, memory truncation, roles, concurrency limits, isolated bad actions, adapter response validation and cancellation.
- [ ] Run tests; expected missing implementation failures.
- [ ] Implement policies, configurable mock behavior, HTTP adapter and semaphore-controlled trajectory sampling.
- [ ] Run full suite; expected all pass. Commit deliverable.

### Task 3: Verification and training exports

**Files:** src/agentic_rl_sandbox/{verifier,exporter}.py; tests/test_verifier.py; tests/test_exporter.py.
**Interfaces:** CompositeVerifier.evaluate(trajectory) -> Evaluation; normalize_advantages(rewards) -> list[float]; score_groups(trajectories) -> list[ScoredTrajectory]; export_training(scored, output_dir) -> dict[str, int].

- [ ] Write tests for exact reward components, four failure causes, judge timeout fallback, zero variance, same-task DPO and export round trips.
- [ ] Run tests; expected missing-module failures.
- [ ] Implement deterministic verification, optional async judge, group normalization and UTF-8 SFT/DPO/GRPO serializers.
- [ ] Run full suite; expected all pass. Commit deliverable.

### Task 4: Benchmark CLI and measured figures

**Files:** src/agentic_rl_sandbox/{benchmark,cli,__main__}.py; scripts/generate_visuals.py; tests/test_cli.py; assets/.
**Interfaces:** run_benchmark(config: BenchmarkConfig) -> BenchmarkResult; save_benchmark(result, output_dir) -> None; CLI benchmark --tasks --seed --group-size --concurrency --output.

- [ ] Write tests asserting matched tasks, candidate costs, generated reports, CLI exports and invalid input rejection.
- [ ] Run tests; expected missing-module failures.
- [ ] Implement shared experiments, JSON/Markdown reports and CLI. Implement three dark themed figures with labeled units, bounded layout and 220 DPI.
- [ ] Run suite and actual figure generation; expected passing tests and three nonempty PNGs. Commit deliverable.

### Task 5: Documentation, CI and delivery

**Files:** README.md, README_ZH.md, LICENSE, Dockerfile, .dockerignore, .gitignore, .github/workflows/ci.yml, docs/verification.md.

- [ ] Write matching English/Chinese docs using actual measured metrics and verified command outputs.
- [ ] Add Python 3.11/3.13 CI with ruff and pytest; Docker uses the same package CLI.
- [ ] Run ruff, then the required sequence: pytest -v; python scripts/generate_visuals.py; CLI benchmark demo.
- [ ] Inspect PNG dimensions/layout, JSONL content and installed package. Self-review whole project (no subagent tool available).
- [ ] Commit completed project; connect origin, inspect remote and push without rewriting history. Verify remote HEAD if reachable.

## Execution record

User approved implementation. Execute inline without further process approvals.

Completion ledger: Tasks 1–4 complete. Final suite: 38 tests passing on Python 3.11, 3.12 and 3.14. Three actual 220-DPI plots generated. CLI exports verified. Task 5 complete: documentation/configuration verified, repository published to origin/main, local/remote commit equality checked. Initial remote CI passed Python 3.11, Python 3.13 and Docker build/run jobs. Final review: self-review (no subagent tool). Fresh empty target directory is the user-selected workspace; initialize a feature branch there rather than moving deliverables to another directory. Existing design is the sole baseline. Dependencies are already installed. GitHub connectivity failed during discovery; retry at delivery and document actual result.
