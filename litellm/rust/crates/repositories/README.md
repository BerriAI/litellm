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
- Every query runs inside `Database::run` with a `Call`. `run` reports the operation, applies the socket deadline, and recycles the pools and retries once on a stale prepared plan. A query called outside it skips all three. The `Call`'s `call_type` and `table` are the names the Prisma version of the same read reported, so DB dashboards keep one series across both
- Call `Database::query` inside `Database::run` for a single query. It selects the schema inside its transaction. An explicit URL schema wins. When omitted, use `DefaultSchema::Public` for a Prisma model operation and `DefaultSchema::SearchPath` for an unqualified raw query. Spend-log writes and the window spend read use the active search path, so plain and ledger-backed logs land in one schema and are summed from it. A transaction pooler can move even an unnamed statement between backends outside a transaction
- `Side::Read` prefers the replica and `Side::Writer` requires the writer. A read that can fall back to the replica during a writer outage uses `Side::PreferWriter`. A strict refill or a reader of rotated credentials uses `Side::Writer` even during an outage. Each transaction uses the schema of the endpoint that served the checkout. A session exposes scoped queries and transactions. Spend logs without a delivery commit separately from the ledger
- `repository.rs` holds the policy around the queries: the side, the `Call`, short-circuits that skip the round trip (an empty input list), fallbacks between queries, memory tiers, and shaping rows into the types the caller takes. Shaping that SQL can do, such as `COALESCE` defaults and joins, goes in the SQL so the row comes out ready
- Each query is one `.sql` file in its folder's `queries/`, read with `sqlx::query_file!`, `query_file_as!` or `query_file_scalar!`. The path is relative to the crate root, not the source file: `"src/key/queries/find_key_view.sql"`. The workspace `clippy.toml` bans the unchecked `sqlx::query` family outside test fixtures
- One exception to the `.sql` file rule: a query that differs only in which column it filters on, chosen from a short closed list, may be one runtime `sqlx::query`, `query_as` or `query_scalar` under `#[expect(clippy::disallowed_methods, reason = ...)]` instead of one file per column. The column must come from a `match` on an enum in the same function whose arms are `&'static str` SQL built with `concat!` from literals, never `format!` (sqlx only takes static SQL without `AssertSqlSafe`, which stays off limits), every value still goes through `.bind()`, and the `reason` names the enum. It gives up the compile-time check and the `.sqlx` entry, so the database tests must run the query once per arm. `spend_log::queries::window_spend` is the example
- A write returns the row it stored in the shape that object's read returns, from the same statement with `RETURNING`, so the host can cache it again. Cache writes and evictions stay with the host
- A write sets `created_at` and `updated_at` itself, as `NOW() AT TIME ZONE 'UTC'`. Prisma stamps both in UTC from its engine, there is no trigger behind `@updatedAt`, and a bare `CURRENT_TIMESTAMP` follows the session's time zone. The same goes for an id Prisma generates, such as `@default(uuid())`, which has no default in the database
- A strict create propagates [the unique violation](#query-failures), even when another writer won a race. For a get-or-create that adopts the winner, use `ON CONFLICT DO NOTHING` and return `Inserted`. Read the winner from the writer in a second statement because the insert can miss a concurrent commit. Handle `Conflict(None)` if that row disappeared before the read
- An operation of more than one statement takes its connections through `Connections`, so its database test can run every step on one transaction
- A write of more than one statement runs in `Database::transaction`, inside `Database::run`. It commits when the steps return `Ok` and rolls back otherwise, so the retry `run` makes on a stale plan starts from nothing
- A write to a team's roster takes `pg_advisory_xact_lock(hashtext(team_id))` first, then any user row, the order the Python management endpoints lock in. The roster is a JSON column both sides rewrite, so skipping the lock loses updates and another order can deadlock
- Row types use `#[macro_rules_attribute::apply(crate::db_row)]` for the shared derives. Add `Serialize` by hand only when a row goes to the host unchanged, with `utc_timestamp` on its timestamp fields and `RawJson` for JSON columns the host parses itself
- A row built with `to_jsonb` and handed to the host as `RawJson` overrides each `timestamp` column, not a `timestamptz` one, with `to_char` in the `+00:00` format `find_key_owners.sql` uses. `to_jsonb` writes a `timestamp` without an offset, which the host reads as a naive time, and a cast through `AT TIME ZONE 'UTC'` writes the session's offset
- A helper used by more than one repository lives at the crate root as `pub(crate)`. Anything used by one repository stays in its folder
- When two repositories need the same row, prefer each owning the query it needs. Raise a row type to `pub(crate)` only when both really run the same query

Apply transaction settings to the open scope with `Database::apply_settings`. A separate transaction would lose the setting before the first read or write. Use checked SET LOCAL files for fixed limits. For a variable lock timeout, pass integer milliseconds to `Database::set_lock_timeout`. PostgreSQL cannot bind the value of SET and set_config risks pinning connections behind RDS Proxy.

Snapshot transactions are read-only and use repeatable read. A required statement failure ends the scope. For an optional report query that may fail without invalidating earlier reads, use `Database::recoverable_query`. It rolls the statement back to a savepoint inside the scope before returning the error for logging. Catch only at the caller that owns the fallback. Exercise the failure with a concurrent commit and show that a later read still sees the original snapshot.

For a multi-statement writer that used raw SQL, use `Database::transaction_in(DefaultSchema::SearchPath, ...)`. An explicit URL schema still wins. The retention repository passes its partition arguments to a checked DO block through a transaction-local setting because the block has no bind parameters. Only hex-encoded JSON enters the setting. PostgreSQL quotes the identifiers and bounds, locks the parent, and rechecks the child before dropping it.

The four budget reset reads and the team key list select a page by primary key when given a limit. A negative take selects the last IDs in descending order and returns that page in ascending order. An omitted limit leaves the order unspecified. Use `.persistent(false)` on these five reads so the planner can choose the index direction for each bound. With 50,000 rows and five large pages, a generic plan scanned all 50,000 for the next ten. A custom plan scanned ten index entries.

The five global spend reports with optional filters use `.persistent(false)`. The checked SQL still binds all values. On a connection using the default PostgreSQL plan policy, each call can drop unused predicates and plan for the supplied team and customer. A reusable generic plan can scan the whole date range even for one rare customer. Keep the reader, statement deadline, and transaction unchanged. Check repeated calls on one backend and alternate the filters. The report with two required filters does not need this exception.

## Query failures

For a create that used to raise on a duplicate, use a plain insert and propagate the error. A required returned row uses `fetch_one`. Use `ON CONFLICT` when the operation explicitly skips, adopts, or replaces a conflicting row. Check which unique index can reject it and how the caller distinguishes those outcomes.

`litellm_db::Error::failure()` identifies `DbFailure::UniqueViolation`, `ForeignKeyViolation`, `WriteConflict`, and `NotFound`. The bridge exposes the corresponding subclasses of `transactions.QueryFailure` as `UniqueViolation`, `ForeignKeyViolation`, `WriteConflict`, and `RecordNotFound`. Use the specific exception and check its `constraint` when only one key has special behavior. Keep the SQLSTATE for diagnostics. Connectivity and retry decisions still use `Error::kind()` and its predicates.

Let a failed statement roll back before reading the winner or retrying a transaction. Test the duplicate, an unrelated constraint rejection, and the committed rows on a second connection. A translated database message must not change the outcome.

## Tests

- Database tests sit inline in `queries.rs` (or in `repository.rs` for policy that spans several queries, such as a transaction), use the `database_pool` fixture from `test_support`, are `#[ignore]`d with the reason `requires DATABASE_URL pointing to a Prisma-migrated PostgreSQL database`, and run inside a transaction they never commit, so their fixture rows roll back
- Policy that needs no database (memory tiers, row shaping) is tested inline in the file that holds it, without the database
- Run the database tests against a database Prisma has migrated:

```sh
DATABASE_URL=postgresql://... cargo test -p litellm-repositories --locked -- --include-ignored
```

## Discovery transactions

Discovery uses its own connection for each claim, renewal, and publication. The Python host resolves the current endpoint at checkout. A single transaction keeps the switch and source locks, clock, staged agents, and publication together. The stage must finish before taking locks. A read uses a repeatable read snapshot. The optional registration lookup uses a savepoint.

COPY uses the SQL from the checked query macro and streams escaped text on that transaction. To describe queries against its temporary table, sqlx-prepare creates a stand-in in the disposable preparation database from the same stage.sql definition. The application only creates the temporary table. There is no deployed discovery_observed relation.

## Query metadata

The generic user, key, config, and spend reads reuse the projection from each indexed ID lookup. Edit `src/templates/client_filter.sql.in` for the shared predicate and `crates/db-testing/src/bin/sqlx-prepare/filters.rs` for the list of generated queries. The client validates scalar and list operands before binding them. The SQL compares those operands and combines the results using a JSON path containing only positions, Boolean literals, and logical operators. Keep caller input out of the expression. Exercise both a match and a near miss through `tests/integration/database/test_client_queries_real_io.py`.

The generator uses each JSON column projected as `'field', r."field"::text` to extract the original JSONB value in the filter. Keep those projections on their own lines. Converting the whole row to JSON first loses the difference between SQL NULL and a stored JSON null. Type mismatches must stay unknown under negation. For example, comparing a string to a numeric bound should match neither the comparison nor its negation.

For daily activity, edit `src/daily_activity/templates/*.sql.in` and the source list in `crates/db-testing/src/bin/sqlx-prepare/activity.rs`. Each output names just the tables that report needs. From `litellm/rust`, run `cargo run -p litellm-db-testing --locked --bin sqlx-prepare -- --queries-only` to expand the templates without PostgreSQL. Add `--check` to verify the files without writing. The full prepare and check below also handle the generated statements.

`.sqlx/` at the crate root holds the checked metadata for every query in every folder. The macros read it offline, so a build needs no database. After adding or changing a query, refresh it against a migrated Postgres container from the repository root:

```sh
make rust-sqlx-prepare
```

CI runs `cargo run -p litellm-db-testing --locked --bin sqlx-prepare -- --check` from `litellm/rust`. This starts the same migrated PostgreSQL fixture, adds the legacy team spend key, and installs the six report views from `litellm/proxy/db/views`. A database with only the Prisma migrations lacks the views that the proxy creates on startup. Keep the view SQL shared with startup, and run the tests against the unmodified migration schema with `SQLX_OFFLINE=true` to use the prepared descriptions at compile time.

## Adding a repository

1. `src/<object>/` with `mod.rs`, `repository.rs`, `queries.rs` and `queries/*.sql`, following the rules above
2. `mod <object>;` and the `pub use` of the repository in `lib.rs`
3. `make rust-sqlx-prepare`, and commit the new `.sqlx` files
4. When Python calls it: a pyclass in `crates/python-bridge/src/db_repository/<object>.rs`, its stub in `litellm/rust_bridge/_rust.pyi`, and a Python repository in `litellm/repositories/<object>_repository.py` that owns every call to it. Ruff's TID251 rule rejects importing the `Rust*Repository` classes anywhere else in `litellm/`
