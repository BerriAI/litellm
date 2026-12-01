# Repositories

`litellm-repositories` holds every static query the Rust side runs against the Postgres schema Prisma migrates, reads and writes alike, and the repository that is the only way to run each one. `litellm-db` underneath it holds the connection side only: pools, endpoints, errors, `observe`, `within`, `Statements` and `health_check`. It has no queries.

## Layout

One folder per repository, named after the object it reads or writes:

```
crates/repositories/
  .sqlx/                      # generated query metadata for the whole crate
  src/
    lib.rs                    # mod declarations and the public re-exports
    database.rs               # Database, Side, Session, Connections, Transaction: what every repository runs through
    inserted.rs               # Inserted: how an insert that can lose to a concurrent one ended
    raw_json.rs               # row helpers shared by more than one repository
    utc_timestamp.rs
    test_support.rs           # the database_pool fixture and shared fixture inserts
    jwt_key_mapping/
      mod.rs                  # mod lines and pub use of the public types, nothing else
      repository.rs           # the public repository
      queries.rs              # pub(super) query functions, row types and their database tests
      queries/
        find_mapped_token.sql
        mapped_claims_for_tokens.sql
    key/
      mod.rs
      repository.rs
      memory.rs               # a repository's own memory tier gets its own file
      queries.rs
      queries/...
    spend_log/
      mod.rs
      record.rs               # the typed log, delivery and write the spend log writer hands in
      repository.rs           # the window sums, and one transaction for the rows and their ledger deliveries
      queries.rs
      queries/...
```

## Rules

- Queries are private to their folder. Query functions and row types in `queries.rs` are `pub(super)`, so only that folder's `repository.rs` can call them, and not other repositories or other crates. Only a row type that a public repository method returns as is gets `pub` and a re-export from `mod.rs`, like `MappedClaim`
- Every query runs inside `Database::run` with a `Call`. `run` reports the operation, applies the socket deadline, and recycles the pools and retries once on a stale prepared plan. A query called outside it skips all three. The `Call`'s `call_type` and `table` are the names the Prisma version of the same read reported, so DB dashboards keep one series across both. For a read Python wrapped in `@log_db_metrics`, that is the decorated function's name with `table: None`, like `_get_team_db_check`
- Take a connection with `Database::session(side)` and pass `session.executor()` to the query, so statements stay unnamed under PgBouncer. `Side::Read` prefers the replica. `Side::Writer` is for every write and for reads that must see the latest commit. A read that should see the latest commit but must keep working through a writer outage, like the model and credential reads a boot depends on, takes `Database::writer_preferred_session()` instead, which falls back to the replica only while the writer is marked down
- A write that must commit several queries together runs in `Database::transaction` (see below). Only a transaction that needs a deadline of its own takes the session's connection with `Session::connection()`, opens the transaction on it, and passes `Session::names_statements()` to `Statements::new` for each query inside, as the `spend_log` ledger does with its `transaction_timeout`. Either way the whole transaction runs inside one `Database::run`
- `repository.rs` holds the policy around the queries: the side, the `Call`, short-circuits that skip the round trip (an empty input list), fallbacks between queries, memory tiers, and shaping rows into the types the caller takes. Shaping that SQL can do, such as `COALESCE` defaults and joins, goes in the SQL so the row comes out ready
- Each query is one `.sql` file in its folder's `queries/`, read with `sqlx::query_file!`, `query_file_as!` or `query_file_scalar!`. The path is relative to the crate root, not the source file: `"src/key/queries/find_key_view.sql"`. The workspace `clippy.toml` bans the unchecked `sqlx::query` family outside test fixtures
- One exception to the `.sql` file rule: a query that differs only in which column it filters on, chosen from a short closed list, may be one runtime `sqlx::query`, `query_as` or `query_scalar` under `#[expect(clippy::disallowed_methods, reason = ...)]` instead of one file per column. The column must come from a `match` on an enum in the same function whose arms are `&'static str` SQL built with `concat!` from literals, never `format!` (sqlx only takes static SQL without `AssertSqlSafe`, which stays off limits), every value still goes through `.bind()`, and the `reason` names the enum. It gives up the compile-time check and the `.sqlx` entry, so the database tests must run the query once per arm. `spend_log::queries::window_spend` is the example
- A write returns the row it stored in the shape that object's read returns, from the same statement with `RETURNING`, so the host can cache it again. Cache writes and evictions stay with the host
- A write sets `created_at` and `updated_at` itself, as `NOW() AT TIME ZONE 'UTC'`. Prisma stamps both in UTC from its engine, there is no trigger behind `@updatedAt`, and a bare `CURRENT_TIMESTAMP` follows the session's time zone. The same goes for every other timestamp a write stores, and for a column default such as `DEFAULT CURRENT_TIMESTAMP`, which a write must not lean on. The timestamp columns carry no zone, and sqlx always opens its sessions in UTC while Prisma and Python's raw SQL run in the server's zone, so a value one side stamps with the session clock and the other compares against is hours off on any server outside UTC. #53995 fixed that for the spend log ledger, where deliveries looked 8 hours in the future and spent keys were never locked out. CI's Postgres runs in UTC, so a database test that writes a timestamp calls `test_support::leave_utc` first
- An id Prisma generates, such as `@default(uuid())`, has no default in the database either, so the insert writes it (`gen_random_uuid()`), and so do the other values Prisma fills in on the client. Prisma also reads a NULL `text[]` as `[]`, which the query matches with `COALESCE`
- A read selects every column the Python model it replaces reads. A column left out does not fail, because the model's default fills in for it, which is how `find_object_permission.sql` read every object permission's `apps` as empty. A write that replaces Prisma's open `data=` dict stores every column the dict could carry, and logs the keys it skips on purpose (#52756). A column added to a table later goes into every query that selects or returns that row in the same PR as the migration
- A row nested in another with `to_jsonb(row)` skips the `COALESCE` and `NULLIF` shaping of the query that reads the row on its own, so its defaults are also set on the Rust row type (`DefaultOnNull`), as `object_permission` does. A row type shared like this ties every query that nests it together: a column added to it changes each of their tests and the cache entries built from them
- An insert that a concurrent one can beat uses `ON CONFLICT DO NOTHING` and returns `Inserted`. The row that won is read in a second statement, because the insert cannot see a row committed after it began. The same goes for an `UPDATE ... RETURNING` with a fallback read: a fallback `SELECT` in the same statement shares its snapshot and finds nothing when a concurrent write won (#54823). Its database test opens two connections
- An operation of more than one statement takes its connections through `Connections`, so its database test can run every step on one transaction
- A write of more than one statement runs in `Database::transaction`, inside `Database::run`. It commits when the steps return `Ok` and rolls back otherwise, so the retry `run` makes on a stale plan starts from nothing
- A write to a team's roster takes `pg_advisory_xact_lock(hashtext(team_id))` first, then any user row, the order the Python management endpoints lock in. The roster is a JSON column both sides rewrite, so skipping the lock loses updates and another order can deadlock
- Row types use `#[macro_rules_attribute::apply(crate::db_row)]` for the shared derives. Add `Serialize` by hand only when a row goes to the host unchanged, with `utc_timestamp` on its timestamp fields and `RawJson` for JSON columns the host parses itself
- A helper used by more than one repository lives at the crate root as `pub(crate)`. Anything used by one repository stays in its folder
- When two repositories need the same row, prefer each owning the query it needs. Raise a row type to `pub(crate)` only when both really run the same query

## Tests

- Database tests sit inline in `queries.rs` (or in `repository.rs` for policy that spans several queries, such as a transaction), use the `database_pool` fixture from `test_support`, are `#[ignore]`d with the reason `requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database`, and run inside a transaction they never commit, so their fixture rows roll back
- Policy that needs no database (memory tiers, row shaping) is tested inline in the file that holds it, without the database
- Run the database tests against a database Prisma has migrated:

```sh
DATABASE_URL=postgresql://... cargo test -p litellm-repositories --locked -- --include-ignored
```

- `test_support` also holds `OneTransaction`, which runs every step of a `Connections` operation on the test's transaction, and `leave_utc`, which moves the session off UTC so a write that stamps with the session clock fails
- Pin what Prisma stores by running Python's own code path against a migrated database once and keeping the row it stored (`row_to_json`, with the capture date) as a constant the Rust write is compared to, as the team membership tests do. That is how the NULL `text[]`, the missing uuid default and the client-side defaults above were found
- CI: `test-rust-db.yml` runs these ignored tests and `cargo sqlx prepare --check` on every PR that touches this crate, `crates/db` or the migrations. The `rust-test` and `rust-wheel` jobs in `test-rust.yml`, which run the other crates' tests, auth-store's tests over these rows among them, and build the wheel, only run on a PR with the `rust-tests` label, so add it to any PR that changes a row type, the bridge or a query another crate reads. `tests/integration/database` runs on a schedule or with the `run-ci` label

## Query metadata

`.sqlx/` at the crate root holds the checked metadata for every query in every folder. The macros read it offline, so a build needs no database. After adding or changing a query, refresh it against a migrated Postgres container from the repository root:

```sh
make rust-sqlx-prepare
```

CI runs `cargo sqlx prepare --check` in this crate and fails when the metadata is stale

## Adding a repository

1. `src/<object>/` with `mod.rs`, `repository.rs`, `queries.rs` and `queries/*.sql`, following the rules above
2. `mod <object>;` and the `pub use` of the repository in `lib.rs`
3. `make rust-sqlx-prepare`, and commit the new `.sqlx` files
4. When Python calls it:
   - a pyclass in `crates/python-bridge/src/db_repository/<object>.rs`, each method inside `crate::db::for_caller` so the database events stay under the request's span, and JSON crossing the boundary through `litellm_host_python::json_dumps` and `json_parse`, never `serde_json`, which the bridge's `marshal_boundary` test refuses
   - the pyclass registered in `db_repository/mod.rs`, in the `#[pymodule_export]` list of `crates/python-bridge/src/lib.rs`, and in the exported names test in the same file
   - its stub in `litellm/rust_bridge/_native.pyi`, with the name added to the sorted `__all__`
   - a Python repository in `litellm/repositories/<object>_repository.py` that owns every call to it and decodes into a frozen model, and a `banned-api` line for the class under `[tool.ruff.lint.flake8-tidy-imports.banned-api]` in `pyproject.toml`. TID251 rejects only the classes listed there one by one, so a class with no line can be imported anywhere
   - the callers switched, and a fake of the repository in `tests/unit/proxy/rust_auth_stores.py` for the unit tests that went through Prisma before. Integration tests that matched Prisma's SQL text match what Rust sends, which has no `"public".` schema prefix
   - when the port replaces a Prisma `.in` read, its line removed from `tests/code_coverage_tests/unbounded_in_baseline.txt`, which fails on a stale line too
5. Check the connection budget below

## Connection budget

Every query here runs on the Rust share of a worker's `connection_limit`, which `litellm/proxy/db/connection_budget.py` carves out of the limit rather than adding on top (see `crates/db/AGENTS.md`). That share is small: 2 connections per pool, and 2 more on the writer while the spend log ledger runs, cut down at small limits so Prisma always keeps one. A port moves load from Prisma's share onto it

- Say in the PR how long the port holds a Rust connection per request and what sits in front of it. A short read behind a cache fits the share, which is why the auth reads went in without a change to it
- A port that holds connections for long or in parallel, such as a transaction, a lock wait or a background writer, gets a reserve of its own while it runs, like `SPEND_LOG_WRITER_RESERVED_CONNECTIONS`. The toggle goes through the CLI split, the gateway entrypoint, `rust_connections`, `pool_limit_for_prisma` and `crates/db/AGENTS.md` together
- Never hold a session while calling another repository or `Database::run`. With a share of one connection that waits on itself until `pool_timeout`, which is why multi-step operations take `Connections`
- Prisma bounded a transaction's wait for a connection with its own `max_wait` (2s by default). A Rust transaction waits up to `pool_timeout`, so a ported transaction that relied on failing fast sets its own bound
- An integration test that holds Prisma connections on purpose sizes its proxy with `pool_limit_for_prisma(n)` from `tests/integration/_support/process.py`, never a copy of the split, which goes stale the next time a reserve changes
