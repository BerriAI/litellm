---
name: rust-prisma-port
description: Port a Prisma query to a sqlx repository in litellm-rust, or change a query that already lives in crates/repositories. Use when replacing a prisma-client-py call (find_unique, find_many, create, update, upsert, query_raw, a transaction) with a Rust repository, when a schema change adds or renames a column a ported query reads or writes, when a ported query behaves differently from its Prisma version (time zone, NULL arrays, JSON shape, a pooler, a replica), or when writing the proof for such a PR
metadata:
  internal: true
---

# Porting a Prisma query to a Rust repository

`crates/repositories/README.md` is the rulebook for the layout, `Database`, and the test and metadata workflow, and `crates/db/AGENTS.md` holds the connection parity table. Read both first. This skill is the procedure around them and the traps the ports so far fell into. Each trap names the PR that hit it, so the reasoning can be read there

Read the reference for the part you are touching before editing

- [what Prisma did for you](references/prisma-semantics.md)
  - Prisma's engine stamps times, generates ids, reads NULL arrays as `[]`, and wraps statements for a pooler. sqlx does none of it, so each one is spelled out in the SQL or in `Database`
- [writes](references/writes.md)
  - One transaction, the Python lock order, `RETURNING` in the read's shape, and every check before the first write
- [proof](references/proof.md)
  - Database tests with hand breaks, a differential run against the Python path, and a live leg in the setup CI does not have (a non-UTC database, a replica, a transaction pooler)
- [schema changes](references/schema-changes.md)
  - What a new column or table has to touch once its query also lives in Rust, and which CI jobs will not tell you

## Scope of a port PR

- A port PR replaces a Prisma call with a `litellm-repositories` query, plus the bridge method, the stub, the Python repository method, and the tests that needs. Nothing else rides along
- Keep Python's behavior, quirks included. A behavior change, even a clearly correct one, is its own `fix` PR on top of the port, with a regression test that fails on the port below it. A port is never titled `fix`
- No Prisma fallback for a ported query. When the Rust pool cannot connect, the lookup fails the way a lookup with no database does. Leave an existing `strict_cache_refill()` branch in a Python repository as it is
- Decisions stay with the host: the auth cache and its lease, `bounded_db_lookup`, `db_lookup_gate`, `allow_requests_on_db_unavailable`, cache writes and evictions, audit log scheduling, and gauges. The repository returns the facts those need, such as the row as stored, a roster before and after, or the ids it deleted
- When a clean port would need a Python rule moved too (key minting, `resolve_member_budget_id`, a license check), keep that piece in Python and say in the PR body what stays split
- A divergence you choose on purpose, such as not creating a missing user, is listed in the PR body as a difference, never left for review to find

## Before writing SQL

Find out what the Prisma call really did. Reading the Python call site is not enough, because the engine adds behavior the call site never shows

1. Trace the caller to the Prisma call and note which client it used. The reader, the writer, or `WriterPinnedClient` decides the `Side` (see below)
2. Run the Python path against a scratch database with `log_statement = 'all'` and read the statements. Prisma's are named `sN` under `application_name=litellm-prisma`. Note the `WHERE`, the joins an `include` makes, `take`, and that `find_many` sends no `ORDER BY`
3. Capture what it stored or returned. For a write, `row_to_json` of the row less ids and times becomes the golden in the database test. For a read, the target is what `Model.model_validate_json(row)` accepts and what `model_dump(mode="json")` produces
4. Note the name the call reported to DB metrics (`@log_db_metrics`, `db_span`). That is the `Call`
5. List the edge rows and run Python's model on each before deciding the Rust type: a NULL `text[]`, JSON `null` in a NOT NULL JSON column, JSON stored as a string by `json.dumps`, a legacy `{}` where a list is expected, a missing nested row, and pydantic's lax values such as `"5"` or `100.0`

## Steps

1. `src/<object>/queries/<name>.sql`, one statement per file, shaped so the row comes out ready (`COALESCE` defaults, joins, `to_jsonb` for a nested row)
2. A `pub(super)` function and row type in `queries.rs`, with its database tests inline
3. A method on the repository in `repository.rs` holding the policy: the side, the `Call`, short-circuits, and fallbacks between queries
4. `make rust-sqlx-prepare` from the repository root, and commit the `.sqlx` files. The check CI runs is `cargo run -p litellm-db-testing --bin sqlx-prepare -- --check` from `litellm/rust`
5. When Python calls it
   - a pyclass method in `crates/python-bridge/src/db_repository/<object>.rs`, wrapped in `crate::db::for_caller` and `map_error`, returning JSON text through `super::json`, `json_list`, or `inserted_json`
   - a new pyclass is also registered in `python-bridge/src/lib.rs`, in both the import list and the exported names
   - its stub in `litellm/rust_bridge/_rust.pyi`, with `@final`, the `__all__` entry, and defaults that match the pyo3 signature
   - a method on the Python repository in `litellm/repositories/<object>_repository.py`, using `rust_database.required_repository` and `rust_database.decode`
   - a new `Rust*Repository` gets its line under `[tool.ruff.lint.flake8-tidy-imports.banned-api]` in `pyproject.toml`
   - its fake in `tests/unit/proxy/rust_auth_stores.py`, replacing the Prisma mocks in the caller's tests
   - remove `@log_db_metrics` from the Python function once the repository reports the event, or it is counted twice
6. When the row is an auth object the cache holds, shape it into its record in `crates/auth-store`, never in the repository or the host. See `crates/auth-store/AGENTS.md`

## Running the query

- Every query runs as `Database::run(CALL, || database.query(side, default_schema, ...))`. `run` reports the event, applies `socket_timeout`, and retries once on a stale plan. `query` opens a transaction even for one read. Outside a transaction a transaction pooler can put the prepare and the execute on different backends, which answered 401 on a share of cold key reads (#56466)
- `Call.call_type` and `table` are the names the Prisma version reported, so dashboards keep one series. One Prisma-decorated call can become several events, and each covers only its round trip
- Pick the `Side` from the client Python used
  - `Side::Read` for a reader-client call. It prefers the replica
  - `Side::Writer` for a `check_db_only` read or any read that decides on fresh data. It never falls back to a replica. The first key read did, so a revoked key could be served from a lagging replica (#52173)
  - `writer_preferred_session()` only where Python used `WriterPinnedClient` and must keep answering through a writer outage
- `DefaultSchema::Public` for what was a Prisma model operation and `DefaultSchema::SearchPath` for what was an unqualified raw query. An explicit URL `schema` wins over both. The schema is set per transaction because session state set at connect does not survive a transaction pooler (#56466)
- Prisma `get_data`'s three-try backoff is gone on purpose. Only the stale-plan retry remains. Do not add another
- Return early without a round trip on an empty input list. An empty table reads as an empty list and a missing row as `None`
- Anything about pools, TLS, timeouts, startup parameters, or error kinds belongs in `crates/db`, with its row in that crate's parity table

## Rows handed to Python

- A row crosses the bridge as JSON text from `litellm_host_python::json_dumps`, and Python runs `model_validate_json`. `serde_json::to_string` and `serde_json::from_str` in the bridge fail `python-bridge/tests/marshal_boundary.rs`, which broke main twice (#53922, #56574)
- JSON columns are `RawJson`, never `serde_json::Value`, in signatures. Its `Debug` redacts the value
- Timestamps go out with a `+00:00` offset through `utc_timestamp`. Python 3.10's `fromisoformat` rejects `Z`
- Select only the columns the caller reads. Review removed a 70-field duplicate row type and a selected column nothing used (#52173)
- A value Python derives across a join has to be derived in the SQL too. The first key view lost the team's organization until the query read `COALESCE(v.organization_id, t.organization_id)` (#52173)
- A datetime bound from Python is made UTC and cut to the millisecond in the Python wrapper, as Prisma's serializer does (#52661)
- A future the bridge returns is boxed when it holds sqlx connect state. An unboxed one overflowed the worker's stack in a debug build (#49810)
- Work that must outlive the call is spawned with `litellm_call_scope::spawn_in_call`, so the caller's span and logging context come along

## Before you push

- Database tests pass against a Prisma-migrated Postgres, and each query was broken by hand once to see a test fail
- `.sqlx` is refreshed and the check passes
- `SQLX_OFFLINE=true` is exported when building from a checkout nested under one whose `.env` has a `DATABASE_URL`, or the macros check against that live database
- The `rust-tests` label is on the PR when it touches `python-bridge`, `_rust.pyi`, `auth-store`, or a golden in another crate. `test-rust-db.yml` runs only `litellm-db` and `litellm-repositories`, and the rest of the Rust jobs run on a schedule or with that label
- The PR body lists the statements moved, the proof from [proof](references/proof.md), what stays in Python, and every difference from the Prisma version
