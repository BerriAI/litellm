# PostgreSQL migration engine

This crate is a close-parity port of the proxy's migration tooling in `litellm/proxy-extras`. Rust runs migrations end to end on its own, with no Python in the path. The Python proxy and the migration job are callers through `_native`, and the gateway calls the crate directly

## Boundaries

- A host gives the engine connections through `Connector` and `Session`, and the migrations through `MigrationSource`. Every statement, rule and decision lives here, never in a host
- Pure decisions (checksum policy, failure settlement, recovery verdicts, placeholder detection) are plain functions with unit tests. Code that talks to PostgreSQL stays a thin protocol around them
- `run_startup` is the one entry point a host calls at boot. It owns the newer-build warning, creating a missing database through `Maintenance`, the deploy retries and recovery, and the post-deploy steps the host asks for. `decide` classifies each deploy failure once, and only a failure that leaves an operator something to do stops startup. No migration logic goes into Python
- `Timeouts::from_env` is the one reader of the migration timeout variables (`LITELLM_PRISMA_MIGRATE_DEPLOY_TIMEOUT`, `LITELLM_PRISMA_COMMAND_TIMEOUT`, `LITELLM_MIGRATION_LOCK_TIMEOUT`, `LITELLM_MIGRATION_DATA_CHECK_TIMEOUT`). Hosts pass it their environment and never read or pass a timeout themselves. The names keep the ones deployments already set
- Messages that tests, docs or operators match on (`UnverifiedCompletion`, `PermissionDenied`, `NoProgress`, `BaselineRequired`) live in `#[error]` on `Error`, so a host shows them as they are
- The post-deploy steps (`build_request_log_indexes`, `repair_invalid_indexes`, `apply_replica_identity_full`) never fail a deploy. Each logs what it skipped and returns whether everything is in place, so the migration job can be rerun
- Index builds and repairs hold the coordinator lock (`llm_mig2` read as a big-endian integer) at session level, one DDL statement at a time, so two replicas never build or repair the same index at once. Migrations take only Prisma's lock and never wait for an index build

## Transport

- The only production transport is `SqlxConnector`, built from the connect options a host resolved, for example `litellm_db::Endpoint::connect_options` from `db-resolve`. No libpq, no `pq-sys`, no loading a C library at runtime, and no psycopg host
- A setting SQLx cannot enforce is refused before connecting, never ignored. `refuse_unenforceable` covers `channel_binding=require`, `require_auth`, `gssencmode=require`, `target_session_attrs`, `service`, libpq host lists, and the `PG*` variables SQLx would read on its own. Every host calls it on the URL it migrates with
- `channel_binding=require` is the one setting main's `prisma migrate deploy` enforces itself (checked against Prisma 5.4.2 on 2026-12-01). It stays refused until a connector that can bind lands behind the same trait in its own PR. The other refused settings main ignores, so refusing them is stricter than main on purpose

## Compatibility

- History is Prisma's `_prisma_migrations` table, with its columns and each migration's full folder name, under Prisma's advisory lock `72707369`. Prisma, older LiteLLM builds and this engine must keep reading and writing the same history
- `data/released_migration_checksums.txt` and `data/replayable_indexes.json` describe shipped migrations. The tests in `src/policy.rs` fail when a migration changes without its entry
- Schema drift repair and `prisma db push` need Prisma's schema engine. They are not ported, and the Rust path does not offer them (decided 2026-12-01)
