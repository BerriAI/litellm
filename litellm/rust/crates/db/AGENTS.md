# Database crate

The connection side of the Rust database layer: `ConnectOptions`, `Pools`, error classification, `observe`, `within`, `Statements` and `health_check`. It holds no queries. Every static query, its row type and its tests live in `crates/repositories`, one folder per repository, and run only through that repository. Read `crates/repositories/README.md` before adding a query. Rust does not create or migrate the database

- Never add a query, a row type or a `.sql` file here. A query needs a repository, so it goes in `crates/repositories`
- Keep tests inline in their owning module and reuse the database fixture in `test_support`

Database integration tests are ignored by default, but still compile in workspace checks. Run them explicitly against a local database already migrated by Prisma. Missing or invalid database configuration must fail the selected tests:

```sh
DATABASE_URL=postgresql://... cargo test -p litellm-db --locked -- --include-ignored
```

A pooler in front of Postgres refuses startup parameters a direct connection accepts, so the pool's startup packet is judged by real poolers. `crates/repositories/tests/pooler.rs` reads a virtual key through PgBouncer 1.19.1 with no `ignore_startup_parameters` and through Supavisor, each in session and transaction mode, on containers from `litellm-db-testing`, with the tables in `public` and in a custom `schema`. Run it after a sqlx bump or a change to `connect_options`:

```sh
cargo test -p litellm-repositories --test pooler --locked
```

# Boundary with the hosts

The Python gateway and the Rust gateway both host this crate during the migration, so it takes only what both can hand it:

- Pool size is a plain `max_connections`. How a worker's `connection_limit` is split between Prisma and SQLx is decided by the Python host (`litellm/proxy/db/connection_budget.py`) and disappears with Prisma. Never add budget or Prisma knowledge here
- Credentials arrive as a password (`set_writer_password`). Each process runs one token refresh loop owned by its host, so this crate never mints or refreshes a token on its own. When the Rust gateway needs IAM or Entra tokens, the minting logic moves here as a function the host's loop calls, and the Python loop switches to it, so the resolution logic exists once

# Parity with the Python Prisma stack

Python and SQLx run side by side until every repository operation is native, so the SQLx pool must honor every database setting Python honors. Both hosts resolve `ConnectOptions` with `db-resolve`: the Python host hands its final `DATABASE_URL` to `interpret` through `DatabaseEndpoint.resolve`, and the Rust gateway reads its settings with `resolve`. This crate never reads `DATABASE_*` env vars or parses a URL. When `litellm/proxy/db/` gains a setting or behavior, add it here

| Python behavior | Where | Native status |
| --- | --- | --- |
| URL assembled from `DATABASE_*`, token minted, libpq TLS translated | `db_url_settings.py` | Inherited: the native endpoint reads the final URL |
| `host` Unix socket directory | URL param | `ConnectOptions::socket` |
| `sslmode`, `sslaccept=strict`, `sslcert` | `db_url_settings.py` | `strict` is `verify-full` with `sslcert` as the root, or `verify-ca` when the url asked for libpq's `verify-ca` (kept as `libpq_sslmode=verify-ca` through the Prisma rewrite); without it nothing is verified, so `sslcert` is dropped. `prefer` + `strict` asks the server once at startup and pins `verify-full` or `disable` |
| `sslidentity`, `sslpassword` | URL params | Python opens the PKCS#12 file and hands the client certificate and key over as PEM |
| `connection_limit` | `proxy_cli.py`, `connection_budget.py` | Split, not added: `ConnectionBudget.split` gives the Rust pool the hard-coded `RUST_RESERVED_CONNECTIONS` and Prisma the rest, so an upgrade never grows the budget. No setting names Rust, SQLx or Prisma. The reserve is 2, for the auth reads the Rust stores answer on a cache miss, and the writer's grows by `SPEND_LOG_WRITER_RESERVED_CONNECTIONS` (2) for the Rust spend log writer while it runs (the spend logs ledger on). Prisma connections are tagged `application_name=litellm-prisma` and native ones `litellm-native` |
| `pool_timeout`, `max_idle_connection_lifetime` | `proxy_cli.py`, `db_url_settings.py` | `PoolLimits`, with Prisma's 10s default. `pool_timeout=0` waits forever |
| `socket_timeout` | `proxy_cli.py` | `PoolLimits::socket_timeout_seconds`, a deadline on each native operation |
| `connect_timeout` | `proxy_cli.py` | `PoolLimits::connect_timeout_seconds`, with Prisma's 5s default. `connect_timeout=0` never times out. SQLx has no per-connect timeout, so an acquire that has waited 100ms dials the server on a socket of its own, like the refusal check, and fails as unreachable when the TCP handshake is not answered within the timeout. A server that answers TCP and then stalls TLS or startup still fails at `pool_timeout`, until sqlx bounds its own connect |
| `options` (`statement_timeout`, `lock_timeout`, `idle_in_transaction_session_timeout`) | `proxy_cli.py` | `ConnectOptions::options`, sent as startup `-c` settings. Tokens that are not `-c name=value` are logged at boot and dropped |
| `schema` | URL param | `ConnectOptions::schema` is applied inside each repository transaction and stays out of the startup packet. Without an explicit schema, Prisma model operations use `public` and unqualified raw queries use the connection default |
| `statement_cache_size`, `pgbouncer=true`, `DATABASE_DISABLE_PREPARED_STATEMENTS` | URL params, `db_url_settings.py` | `statement_cache_capacity`: `statement_cache_size` (Prisma's default 100), 0 under `pgbouncer=true`. Repositories run every query through `Statements::new(executor, endpoint.names_statements())`, via the repository transaction, so a 0 capacity sends unnamed statements like Prisma, until a sqlx release carries transact-rs/sqlx#4337 |
| `application_name` | URL param | A value the operator set is used on both pools; Prisma's `litellm-prisma` default becomes `litellm-native` |
| Rotating RDS IAM / Entra token | `token_auth.py`, `PrismaWrapper` | Python mints per side, `RustDatabase.set_writer_password` / `set_reader_password` swap connect options |
| In-container PgBouncer | `pgbouncer.py` | Inherited: the pooled URL carries PgBouncer's credential |
| Startup connection budget | `postgres_connection_budget_message` | Counts the Rust writer and reader pools' shares |
| Read replica routing | `routing_prisma_wrapper.py`, `DATABASE_URL_READ_REPLICA` | `Pools`: callers pick `writer()`, `read()` or `read_after_write()`. `read()` prefers the reader and `read_after_write()` the writer (`WriterPinnedClient`); either falls back to the other side when its pool cannot connect and skips that side for 30s, so reads keep working on the reader while the writer is down. Writes have no fallback |
| Error classification | `exception_handler.py` | `Error::kind`, `is_unavailable`, `is_requeue_safe`. The bridge raises `RustDatabaseFailure` with the kind and both answers, and `is_database_connection_error` and `db_write_failure_is_requeue_safe` return them instead of classifying the error again |
| Recreate the client after 25006 (writer became read-only) or a stale cached plan | `exception_handler.py`, `_query_first_with_cached_plan_fallback` | `Pools::recycle_after` drops every pooled connection opened before the error, so the next acquire reconnects and prepares fresh. Callers retry a `StalePlan` once |
| `ServiceTypes.DB` events per round trip | `db_span.py`, `log_db_metrics.py`, `prometheus_services.py`, `otel/model/spans.py` | Python host only. Wrap each native operation in `observe` with the call type and table its Prisma version uses, and the bridge forwards events to `ServiceLoggingEvents`. Nesting under an outer Python `db_span` is not detected. The Rust gateway's observer (`DatabaseEvents` in `gateway/src/services.rs`) records the Prometheus names below when `service_callback` is `[prometheus_system]`, and emits no OTel span yet |
| Auth lookup gate, fail open on DB outage, reader choice per query | `db_lookup_gate.py`, `allow_requests_on_db_unavailable` | The Python caller keeps the gate and deadline around each Python repository call over `litellm-repositories`; reads use `Pools::read` and `check_db_only` reads `read_after_write`; `RustDatabaseFailure.unavailable` drives the fail-open check |
| Connect at boot, so a database that cannot be reached is reported before traffic | `PrismaClient.connect` | The pool is built lazy, so `Database.open` opens no connection. Startup then runs `refuse_unreachable`, which pings the writer through `health_check` next to Prisma's own ping, each within `BOOT_PING_DEADLINE_SECONDS`. A pool that cannot connect fails boot, unless the failure is a connection error and `allow_requests_on_db_unavailable` is on. A rejected TLS handshake fails boot even then. `DISABLE_PRISMA_HEALTH_CHECK_ON_STARTUP` skips both pings. `/health/readiness` runs the same two pings and reports the database as disconnected when either pool fails |
| Health watchdog, engine reaper, drain tracker, engine recreation | `utils.py`, `query_engine_reaper.py`, `prisma_client.py` | Not needed: SQLx pools reconnect per connection and `close` waits for checked-out connections |
| Migrations, `check_migration`, views | `prisma_client.py`, `create_views.py` | Prisma keeps them until the SQLx cutover |

## DB event names a Rust host sink must match

Prometheus and OTel dashboards aggregate across the Python proxy and any Rust server, so a Rust sink emits the same names and labels Python does, pinned by inline cases on both sides

- Prometheus
  - `litellm_postgres_latency`, a histogram with label `postgres="postgres"`
  - `litellm_postgres_total_requests`
  - `litellm_postgres_failed_requests`, adding `error_class` (`NativeDatabaseError` for native failures) and `function_name` (the call type)
- OTel span name, from `service_span_name`
  - `postgres.{verb} {table}` when the call type maps to a known Prisma helper and its table resolves
  - `postgres.{verb}` for targetless verbs, for example `postgres.ping` for `health_check`
  - `postgres {call_type}` otherwise
