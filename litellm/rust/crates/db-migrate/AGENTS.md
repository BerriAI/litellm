# PostgreSQL migration engine

This crate is a close-parity port of the proxy's migration tooling in `litellm/proxy-extras`. Rust runs migrations end to end on its own, with no Python in the path. The Python proxy and the migration job are callers through `_native`, and the gateway calls the crate directly

## Boundaries

- A host gives the engine connections through `Connector` and `Session`, and the migrations through `MigrationSource`. Every statement, rule and decision lives here, never in a host
- Pure decisions (checksum policy, failure settlement, recovery verdicts, placeholder detection) are plain functions with unit tests. Code that talks to PostgreSQL stays a thin protocol around them
- A job still in Python (data checks, dry run, request-log indexes, replica identity, lock-holder logs, recovery leftovers, legacy rename checks) is ported here as a step over `Session`, and the PR that ports it deletes the Python copy. No new migration logic goes into Python

## Transport

- The only production transport is `SqlxConnector`, built from the connect options a host resolved, for example `litellm_db::Endpoint::connect_options` from `db-resolve`. No libpq, no `pq-sys`, no loading a C library at runtime, and no psycopg host
- A setting SQLx cannot enforce is refused before connecting, never ignored. `refuse_unenforceable` covers `channel_binding=require`, `require_auth`, `gssencmode=require`, `target_session_attrs`, `service`, libpq host lists, and the `PG*` variables SQLx would read on its own. Every host calls it on the URL it migrates with
- `channel_binding=require` is the one setting main's `prisma migrate deploy` enforces itself (checked against Prisma 5.4.2 on 2026-12-01). It stays refused until a connector that can bind lands behind the same trait in its own PR. The other refused settings main ignores, so refusing them is stricter than main on purpose

## Compatibility

- History is Prisma's `_prisma_migrations` table, with its columns and each migration's full folder name, under Prisma's advisory lock `72707369`. Prisma, older LiteLLM builds and this engine must keep reading and writing the same history
- `data/released_migration_checksums.txt` and `data/replayable_indexes.json` describe shipped migrations. The tests in `src/policy.rs` fail when a migration changes without its entry
- Schema drift repair and `prisma db push` need Prisma's schema engine. They are not ported, and the Rust path does not offer them (decided 2026-12-01)
