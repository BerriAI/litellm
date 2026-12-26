# E2E harness conventions

Before editing tests, read the [full harness rules](HARNESS.md) and [run guide](CONTRIBUTING.md).
Keep this summary short. Codex shares its instruction budget with both parent directories.

## Hard Rules

Exercise a real user scenario against a live local proxy. Assert both recorded state and enforced
behavior. Report product gaps in the PR. Keep unit tests, mocks, and monkeypatches out of this suite.
Test harness plumbing in `tests/e2e_harness/`. Fail on missing credentials or provider errors unless the suite documents an exception.

Use `PROXY_BASE_URL` for scenarios. Reserve replica URLs for per-pod reads. For cross-replica
checks, document the miss probability for independent calls. Create models through management
endpoints, use unique markers, and register cleanup with `resources.defer` at creation.

Use the suite client and shared transport. Only `e2e_http.py` calls `requests` directly.
Use the SDK fixture for LLM endpoints in `llm_translation/`. Model bodies with typed Pydantic
schemas. Run `make lint-e2e-basedpyright` with zero errors.

Mark live tests with `@pytest.mark.e2e`. Put `@meta` below `@pytest.mark.covers` and `@step` on
public helpers that perform actions. Follow the [coverage naming rules](HARNESS.md#naming-grammar-per-module).
Document new suites in [Suite folders](HARNESS.md#suite-folders).

## Codex compatibility table

Use a fresh `CODEX_COMPAT_RESULTS_PATH` per run. Only the Codex suite may use strict xfail
for known `MissingFeature` gaps via `with_expected_failures`. See the [table guide](HARNESS.md#codex-compatibility-table).

## Record and replay fixtures

`E2E_FIXTURE_MODE` defaults to `live`. Both `record` and `replay` still require the live proxy.
Read the [fixture rules](HARNESS.md#record-and-replay-fixtures) before recording or replaying.
