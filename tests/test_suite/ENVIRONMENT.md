# Test environment

The test suite runs against real local services (no mocks). Run everything through the single
entry point: `cargo test --profile release-fast --test test_suite`.

## Required services

| Service | Requirement |
|---|---|
| PostgreSQL | >= 15 (local: 16). Shared instance, socket `/tmp`, port 5432. |
| Redis | 7.x (>= 7.0), single node, no password (or a password only inside the URL environment variable). Local: Homebrew 8.10.3 accepted; tests use only Redis 7.0 commands; production target 7.2 (adr_007). |
| Redis Cluster (optional) | 7.x, >= 3 primaries, for cluster tests. |
| libpq CLI | `psql`, `createdb`, `dropdb` on `PATH` (Homebrew: `/opt/homebrew/opt/libpq/bin`). |
| sqlx-cli | 0.8.6 |

## Environment variables

| Variable | Example / meaning |
|---|---|
| `LITELLM_TEST_PG_ADMIN_URL` | `postgres:///litellm_rust_test?host=/tmp&port=5432&user=litellm_rust` — points at the dedicated maintenance database `litellm_rust_test` (never the `postgres` database). Required. |
| `LITELLM_TEST_REDIS_URL` | `redis://127.0.0.1:6379`. Required. |
| `LITELLM_TEST_REDIS_CLUSTER_URLS` | Optional comma-separated cluster node URLs. |
| `LITELLM_TEST_MODE` | `local` (default), `release` or `record`. |
| `LITELLM_TEST_NETWORK` | `1` enables tests that need outbound network. The SDK half (`sdk::*_parsed`, `*_402`, `*_401`, `*_400_names_param`) needs it set explicitly plus `node` and `npm`: without them it is skipped per E-LIVE-1 (recorded in `skipped.tsv`), and release and record runs must set it. It installs the locked official SDKs into `tests/test_suite/sdk` with `npm ci --ignore-scripts` and sends only test keys to the local test gateway. |
| Cloud credential variables | Defined by the AWS / GCP / Azure / secret-backend tests (Tasks 12, 16, 17). |
| `LITELLM_TEST_PG_FAILOVER_ADMIN_URL` | P2 live (Task 9, 21): admin URL of a disposable PostgreSQL instance a test may restart through `LITELLM_TEST_PG_FAILOVER_CMD`. Never the shared instance. |
| `LITELLM_TEST_PG_FAILOVER_CMD` | P2 live: command that triggers the PostgreSQL failover/restart for that disposable instance. |
| `LITELLM_TEST_REDIS_FAILOVER_CMD` | P2 live: command that triggers the Redis primary switch of a disposable Redis (never the shared one). |
| `LITELLM_BENCH_*` | P2 live (Task 9, 11): benchmark driver parameters (`billing_probe`, `bench_hot_account`); see each task. |
| `LITELLM_TEST_PKCS11_MODULE` | P6 live (Task 11): path of the PKCS#11 module (for example `libsofthsm2.so`). |
| `LITELLM_TEST_PKCS11_TOKEN_LABEL` | P6 live: label of the token holding the Ed25519 test key. |
| `LITELLM_TEST_PKCS11_PIN` | P6 live: user PIN of that token. |
| `LITELLM_TEST_PKCS11_KEY_LABEL` | P6 live: `CKA_LABEL` of the Ed25519 key pair (non-extractable, sensitive private key). |
| `LITELLM_TEST_KEYCLOAK_URL` | P6 live (Task 1, 20, 21, 23, 28, 30): base URL of a locally running Keycloak 26.x (JDK 21), for example `http://127.0.0.1:8180`. Used by `keycloak::KeycloakAdmin`. |
| `LITELLM_TEST_KEYCLOAK_ADMIN_USER` | P6 live: administrator of the `master` realm (admin REST, `admin-cli` password grant). |
| `LITELLM_TEST_KEYCLOAK_ADMIN_PASSWORD` | P6 live: password of that administrator. Never printed or logged. |
| `LITELLM_TEST_MCP_PUBLIC_URL` | P7 live (Task 10): URL of a public streamable HTTP MCP server that needs no authentication. Used by `infra_mcp::upstream::live_public_server_roundtrip` through `UrlPolicy::public_only`. |
| `LITELLM_TEST_IDP_EXCHANGE_URL`, `LITELLM_TEST_IDP_CLIENT_ID`, `LITELLM_TEST_IDP_CLIENT_SECRET`, `LITELLM_TEST_IDP_SUBJECT_TOKEN` | P7 live (Task 14): RFC 8693 token exchange endpoint of an Okta or Entra tenant, the client credentials of the gateway's registration there and a subject token to exchange. All four are needed by `infra_mcp::oauth::live_okta_or_entra_token_exchange`. Optional: `LITELLM_TEST_IDP_AUDIENCE`, and `LITELLM_TEST_IDP_PROFILE=entra_obo` to run the on-behalf-of profile instead of RFC 8693. Never printed or logged. |
| `LITELLM_TEST_DOCKER` | P7 live (Task 35, register G18): `1` when a Docker daemon is reachable and the container back-end cases may run. Read by the two `sandbox_runner::backends::docker_*` live cases. The Docker back-end is waived for this launch and refused at start (ruling 95, 2026-12-06), so with the variable set those cases fail on the waiver until follow-up D8 builds the back-end. |
| `LITELLM_TEST_K8S_KUBECONFIG` | P7 live (Task 35, register G19): path of a kubeconfig for a disposable namespace. Read by the two `sandbox_runner::backends::kubernetes_*` live cases. The Kubernetes back-end is waived for this launch and refused at start (ruling 95, 2026-12-06), so with the variable set those cases fail on the waiver until follow-up D8 builds the back-end. |

Missing PG or Redis variables fail the test. Missing live (cloud credential) variables skip the
test in `local` mode and fail it in `release`/`record` mode.

## PostgreSQL role and database rules

- Role `litellm_rust`: LOGIN and CREATEDB only; not superuser, not CREATEROLE.
- The maintenance database `litellm_rust_test` is used only to run `createdb`/`dropdb`. It does
  not match the owned-name pattern and tests must never drop it.
- Tests create and drop only databases named
  `^litellm_rust_[0-9a-f]{8}_(dev|tpl|t_[0-9a-z]{26})$` (`litellm_rust_<workspace tag>_dev|tpl|t_<ulid>`;
  the tag is the first 8 hex digits of the SHA-256 of the canonical workspace path).
  `xtask::db::assert_owned_name` refuses every other name; no other database is ever read,
  modified or dropped.
- Each `TestDb` is handed to a background drop queue when it goes out of scope (four workers end
  the role's own sessions, then `dropdb --if-exists`), so a test never waits for the checkpoint
  `DROP DATABASE` forces. The queue does not outlive the process: the first `TestDb` of a process
  queues every case database of its workspace whose ULID is more than one hour old.
- `TestDb::fresh(case)` takes a clone of the template (`..._tpl`) that holds `scripts/schema.sql`
  from up to four clones two background workers keep ready, or clones on the test thread when none
  is ready; the first call in a process rebuilds the template. `TestDb::empty(case)` creates an
  empty database. `TestDb::pool()` returns a pool of at most two connections.
- The template rebuild lock is a `Mutex` inside one process. Run the suite as a single process
  (`cargo test`, not nextest, which starts one process per test and races on the template).
- `cargo run --profile release-fast -p xtask -- db-reset <dev|tpl>` drops and recreates the dev or
  template database from `scripts/schema.sql`.
- `cargo run --profile release-fast -p xtask -- sqlx-prepare [--check]` regenerates (or verifies)
  the `.sqlx/` offline metadata against the dev database.

## Redis rules

Every test key lives under `lgwtest:<workspace tag>:<case>:<ulid>:`. `TestRedis` removes its own
prefix on drop (`SCAN MATCH` + `UNLINK`); no other key is touched.

## `dist/test_suite/skipped.tsv`

Each test process truncates it on first use and then appends one `<test>\tmissing: A,B` line per
skipped live test. It therefore lists only the skips of the current run. A skip in `local` mode is
not a pass.

## PostgreSQL connection budget

The shared server needs `max_connections = 300` (Homebrew `postgresql.conf`, restart required);
other projects use it too. Rules:

- `TestDb::pool()` uses `max_connections = 2`.
- Test `PgPools` always use `litellm_test_suite::pg::test_pool_sizes()`, which returns a
  `PoolSizes` of auth 1, admission 2, admin 1, jobs 1, analytics 1 (`min_connections` stays 1).
  That is about 6 connections per test, plus one LISTEN and one lock connection. Server subprocess test configs use the same small
  `[postgres.pools]` values.
- These groups run mutually exclusive via `#[serial_test::serial(pg_heavy)]`: `server::*`,
  `app::config_reload::*`, `app::scheduler::*`, `app::kek_rotation::*`, `app::dek_shred::*`,
  `app::catalog_refresh::*`, `infra_postgres::jobs::*`, `infra_postgres::billing::concurrency::*`,
  `app::billing::{recovery,crash}::*`, `app::jobs_p2::*`, `app::admission::e2e::*`, `bench*`, and
  every case that starts child processes (a `litellm-server`, a drill probe, the sandbox runner
  harness, `node`/`npm` or vitest). All other PG tests run in parallel. Measured at 11 threads
  (2026-12-03): one test database holds up to 22 connections and `api_http::*` alone peaks at 175,
  so the budget is threads × 22 plus headroom, which 300 covers on an 11-CPU machine.
- On `too many clients`, rerun with `RUST_TEST_THREADS=4`.

## Server subprocess tests

`server::*` runs the prebuilt `target/release-fast/litellm-server` as a child process (the suite
must not depend on the server crate). Build it first with
`cargo build --profile release-fast -p litellm-server`; `litellm_test_suite::server::binary_path()`
fails with `StaleServerBinary` when a file in a crate the server links (its normal and build
dependencies in `cargo metadata`), the root `Cargo.toml`, `Cargo.lock` or `scripts/schema.sql`
is newer than the binary. `xtask sqlx-prepare` touches the crate roots of the crates that use the
`sqlx` macros (`crates/server/src/main.rs` among them), so build the binary after it. Each child gets only the
environment the test passes (PostgreSQL URL and KEK by `secret://env/...` reference), a `TestDb::fresh` database, the
test's Redis key prefix and a free loopback port; it is killed and reaped when its
`ServerProcess` is dropped, before the database (declare the `ServerProcess` after the `TestDb`).

## Fault-injection helpers (own resources only)

- `pg::terminate_own_backends(db, application_name)` terminates only backends of `db` itself
  (`datname = current_database()`, `usename = current_user`, matching `application_name`,
  never its own session) and refuses unless the connected database is the owned `db`.
- `TestDb::close_to_new_connections()` sets `CONNECTION LIMIT 0` on the owned case database over
  one held connection and terminates every other backend of the current role in it (same
  filters); `ClosedDb::reopen()` lifts the limit. Refuses for any other database and for a
  superuser role (the limit would not bind it).
- `redis::kill_client(redis, id)` issues `CLIENT KILL ID <id>` for a connection the test opened
  (id from `CLIENT ID`); `redis::unlink_case_keys(redis)` deletes only keys under the case's own
  `lgwtest:<wstag>:...` prefix via `SCAN MATCH` + `UNLINK`. Never `KEYS`, `FLUSHDB`, `FLUSHALL`,
  `SCRIPT FLUSH`, `CONFIG SET` or `CLIENT KILL` by address/type/user.
- `spans::SpanCapture::install()` captures closed-span fields on the current thread. Any other
  thread-local capture (for example an fmt subscriber writing to a `LogBuf`) is installed with
  `spans::set_thread_default(subscriber)`, never `tracing::subscriber::set_default` or
  `with_default`: it pins a process-wide dispatcher so a callsite first hit on another test
  thread cannot cache `never` interest and drop the capture's events.

## Keycloak realm and browser rules (P6)

- `KeycloakAdmin::connect(case)` returns `None` and records `case` in `skipped.tsv` when the three
  Keycloak variables are missing in `local` mode; in `release`/`record` mode it fails.
- Every case works in its own realm `lgwtest-<workspace tag>-<case>` (case lowercased, every
  character outside `[a-z0-9]` replaced by `-`) and ends with an explicit `Realm::delete().await`.
  A `Realm` dropped undeleted only logs a WARN with the realm name left behind. Only realms with
  that prefix are ever created or deleted; the `master` realm is only read for the admin token.
- Keycloak is reached only on loopback (`127.0.0.0/8`, `::1`); `UrlPolicy` refuses every other
  internal address.
- `browser::Browser` follows redirects by hand (at most 10 hops), keeps cookies per host and can
  reach only the networks passed to `Browser::new`. Pages and downloads are untrusted data and are
  capped at 4 MiB.
- License test keys (`fixtures/license/test_keys.toml`) are test-only and public. They are never
  referenced from `crates/` or `xtask/` and `TrustedKeys::embedded()` must not contain them
  (`harness::test_keys_sign_and_verify`, `xtask license-keys --check`).
## MCP gateway and sandbox-runner (plan P7)

The environment has no external MCP server, no IdP credentials, no Docker daemon and no Kubernetes
cluster, so the protocol peers below are local, written by the tests, and sit in `tests/test_suite/`
only (plan decision D2, a narrow exception: they speak a protocol, they never return a provider's
business response, and they claim nothing about the bytes a real peer sends):

- `mcp_fixture::FakeMcpUpstream`: an rmcp streamable HTTP server with the tools `echo`, `whoami`,
  `emit`, `slow`, `elicit`, `sample`, `readonly`; protocol version, transport, authentication
  requirement and session behavior are configurable. `bin/stdio_mcp_fixture.rs` is the rmcp stdio
  server used by the runner cases.
- `oauth_fixture::FakeOAuthServer`: RFC 8414, 9728, 7591, 6749, 7523 and 8693 metadata and
  endpoints for upstream-OAuth and authorization-server cases; it can serve hostile metadata and a
  signed id_token. Cases that can run on Keycloak run on it too when it is configured.
- `runner_harness`: a sandbox-runner started inside the test process over a real PostgreSQL
  schema `sandbox`, a private CA and real mutual TLS. The `local` back-end is real; `docker` and
  `kubernetes` are tested only as manifest generators (register G18, G19).

Rules for these cases:

- Multi-instance session cases (`infra_mcp::sessions`, `http_mcp::sessions`) run several
  `GatewaySessionManager` instances in one process on separate loopback ports over the real Redis,
  each case under its own `lgwtest:<wstag>:...` key prefix. They cannot show process death or a
  real SIGTERM; `fault_injection` cases (plan Task 42, in `tests/test_suite/suite/infra_mcp/fault_injection.rs`, merged in the tree at 989c3bd317, not yet run there) start `litellm-server`
  processes through `ServerProcess` and kill only processes the case started.
- Redis Cluster cases (`infra_redis::mcp::cluster_*`, `infra_mcp::sessions::s1_to_s8_on_redis_cluster`)
  need `LITELLM_TEST_REDIS_CLUSTER_URLS`; without it they skip in `local` mode and fail in
  `release`/`record` mode.
- Keycloak cases of the upstream OAuth client (`infra_mcp::oauth::keycloak_*`) use the Keycloak
  realm rules of the previous section. The OAuth server in the gateway is covered against
  `FakeOAuthServer` and a local fake IdP only; Okta and Entra cases are the `LITELLM_TEST_IDP_*` row
  above.
- The `sandbox` schema privilege case needs a test account with `CREATEROLE`; without it the case
  skips and is recorded in `skipped.tsv`.
- `sandbox_runner` resource limits (rlimit through the `exec-limited` helper) are enforced on Linux
  only. On any other host `sandbox_runner::backends::resource_limits_are_enforced_on_linux`
  records a skip (`missing: a Linux host`) in `local` mode and fails in `release`; it is never
  counted as passed. It needs the built `sandbox-runner` binary.

## Ollama (plan Task 32, E-LIVE-1)

The `*_live` cases of `infra_providers::ollama` and `e2e::ollama` run against a real Ollama named
by `LITELLM_TEST_OLLAMA_URL` (base URL, no `/v1`), `LITELLM_TEST_OLLAMA_MODEL` (a chat model that
the price catalog lists) and, for `embeddings_live`, `LITELLM_TEST_OLLAMA_EMBED_MODEL`. Without
them, `LITELLM_TEST_MODE=local` skips the case and records it in `skipped.tsv`; `release` and
`record` fail it. The URL's host must be reachable under `[http.egress] allow_private_cidrs`
(the cases allow the URL's own IP, or `127.0.0.0/8` for a host name).

`fake_ollama::FakeOllama` is a local server for the cases that must run everywhere (narrow D2
exception): its replies are written by the tests, to drive the adapter's mapping and bounds, the
pipeline's settlement and the process's drain through a real socket. It claims nothing about the
bytes a real Ollama sends.

## Pinned Hugging Face tokenizers (plan P5 Task 6)

`infra_tokenizer::p5_hf` reads `gpt2/tokenizer.json` from the directory named by
`LITELLM_TEST_HF_TOKENIZER_DIR`. The file is not in the tree: download it from the pinned URL in
`fixtures/tokenizer/hf/gpt2/SOURCE.md` into a new empty directory outside the tree and check the
SHA-256 recorded there. Without the variable, `LITELLM_TEST_MODE=local` skips the cases and records
them in `skipped.tsv`, `release` and `record` fail them.

## Console browser tests (plan P10 Task 45)

`console_e2e::*` drive `console/e2e/*.spec.ts` with Playwright's Chromium against a gateway
process that serves `console/dist`. They need `LITELLM_TEST_BROWSER=1`, `LITELLM_TEST_NETWORK=1`,
`node`, `npm` and the browser: `cd console && npx playwright install chromium` (only Chromium,
into `~/Library/Caches/ms-playwright`). Without them `LITELLM_TEST_MODE=local` skips the cases
and records `missing: LITELLM_TEST_BROWSER,playwright_browsers` in `skipped.tsv`; `release` and
`record` fail them.

## Disaster recovery drill variables

The live drills in `e2e::drills` (runbook: `docs/release/dr-drills.md`) skip in `local` mode and fail in
`release` mode when their variables are missing. Files hold the secrets, never the variables.

| Variable | Meaning |
|---|---|
| `LITELLM_TEST_DRILL_GATEWAY_URL`, `LITELLM_TEST_DRILL_CANARY_BODY`, `LITELLM_TEST_DRILL_CANARY_KEY_FILE` | The drill gateway and its billed canary request (key read from a file). |
| `LITELLM_TEST_DRILL_DB_URL`, `LITELLM_TEST_DRILL_ATTESTATION`, `LITELLM_TEST_DRILL_CONFIRM` | The drill database (`litellm_drill_<suffix>`), the attestation file and the database name again. |
| `LITELLM_TEST_DRILL_GATEWAY_CONFIG` | Bootstrap configuration of the drill gateway, checked with `check-config`. |
| `LITELLM_TEST_DRILL_LOAD_CMD`, `LITELLM_TEST_DRILL_RTO_SECS`, `LITELLM_TEST_DRILL_SETTLE_SECS` | Optional: background load command (must `exec`), frozen RTO in seconds, settle window in seconds. |
| `LITELLM_TEST_REDIS_CLUSTER_URLS`, `LITELLM_TEST_REDIS_FAILOVER_CMD` | The Redis Cluster drill (disposable cluster only). |
| `LITELLM_TEST_PREVIOUS_SERVER_BIN` | Absolute path of the `litellm-server` binary of the previous release, for the binary swap drill. |

The local drills need `redis-server`, `pg_dump` and `pg_restore`. A missing binary is a recorded skip in
`local` mode and a failure in `release` mode. `redis-server` is taken from `PATH`. `pg_dump` and `pg_restore` are
taken from `pg_client_bin_dir` in the `[drills]` table of `tests/test_suite/environment.toml` (the suite's machine
settings file, not environment variables), or from `PATH` when that key or the file is absent. They must be of the
test server's major version (a newer client writes settings an older server refuses, for example
`transaction_timeout`); the dump and restore drills check this first and fail naming the program and both versions.
On a Homebrew machine with a PostgreSQL 16 server, set it to `/opt/homebrew/opt/postgresql@16/bin`.
