# E2E harness

Read [rules](HARNESS.md) and [run guide](CONTRIBUTING.md) before editing. Keep this file short.

## Hard Rules

Use a live local proxy via `PROXY_BASE_URL`. Assert state and enforcement. Report gaps in the PR.
Fail on missing credentials or provider errors unless documented. No mocks or unit tests.
Use replica URLs only for pod reads. Document cross-replica miss odds.
Create models via management APIs. Use unique markers and register `resources.defer` immediately.

Use suite clients and typed Pydantic schemas. Only `e2e_http.py` calls `requests`.
Use SDK fixtures in `llm_translation/`. Pass `make lint-e2e-basedpyright`.

Mark tests `@pytest.mark.e2e`, put `@meta` below `@pytest.mark.covers`, and mark actions `@step`.
Follow [coverage names](HARNESS.md#naming-grammar-per-module). Document [suites](HARNESS.md#suite-folders).

## Codex compatibility table

Use a fresh `CODEX_COMPAT_RESULTS_PATH`. Only [Codex](HARNESS.md#codex-compatibility-table) allows strict xfail for `MissingFeature`.

## Record and replay fixtures

[Record and replay](HARNESS.md#record-and-replay-fixtures) require a live proxy.
