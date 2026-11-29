# Changelog

Every release of agent-trader has an entry here and a manifest under
`deploy/releases/<version>/` (blueprint ENG-09; process in
[docs/release-process.md](docs/release-process.md)).

Convention:

- Versions follow [Semantic Versioning](https://semver.org/): the version is
  `[project] version` in `pyproject.toml`. Bump the minor version for a
  change to behaviour or configuration (policy, prompts, model policy,
  migrations), the patch version for a fix with no configuration change,
  and the major version for a change that needs a migration that cannot be
  rolled back.
- Each entry is a level-two heading `## [x.y.z] - YYYY-MM-DD`, newest first,
  with the subsections that apply: **Added**, **Changed**, **Fixed**,
  **Removed**, **Security**, and **Configuration** (anything a rollback
  switches: policy preset hashes, prompt pins, model policy version).
- Work not yet released goes under `## [Unreleased]`. Cutting a release
  renames that heading, then runs `python scripts/release/make_release.py`.
- An entry is never edited after its release was promoted to staging.

## [Unreleased]

## [0.1.0] - 2026-11-29

First versioned release: the state at the end of blueprint Phase 5 plus the
Phase 6 reliability and release work below.

### Added

- Release manifests (`deploy/releases/<version>/release.json`), staged
  deployment (`deploy/stages/`, `config/stages/`), signed promotion records
  (`deploy/promotions.jsonl`) and rollback by configuration version with a
  drill (`scripts/release/`). (ENG-09)
- Backend: bounded, best-effort trace writes; per-route handler timeouts
  (504); bounded Redis streams with a monitored dead-letter stream; drain on
  shutdown; circuit-breaker state shared across workers through Redis;
  alert rules in `ops/alerts/backend.rules.yml`. (REL-05)

### Changed

- Backend liveness (`/health/live`, `/healthz`) no longer depends on the
  trace store; a trace-store outage reports `trace_store: degraded` in
  readiness instead of failing every request with 503. (REL-05)
- A task interrupted by shutdown while waiting to retry is requeued instead
  of being marked failed. (REL-05)

### Configuration

- Policy presets, live prompt pin `live-r2` and model policy
  `2026-11-29.2` as recorded in `deploy/releases/0.1.0/release.json`.
