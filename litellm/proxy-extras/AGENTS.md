# litellm-proxy-extras

This package ships the proxy's PostgreSQL migrations. The rules that apply them live in the Rust migration engine, `litellm/rust/crates/db-migrate`, which runs end to end without Python. Read its `AGENTS.md` before changing how migrations run

- Python is a caller only. `sql_migrations.py` hands `DATABASE_URL`, `DIRECT_URL` and the decoded client certificate to `litellm.rust_bridge._native` and maps the failure it gets back. It never opens a database connection, reads a migration timeout or decides anything about history. This package imports no database driver and declares no dependencies of its own
- `ProxyExtrasDBManager.setup_database` and `run_migration_job` are one `_native.migration_setup` call each. The engine runs the whole startup (the newer-build warning, creating a missing database, deploy with retries and recovery, lock-holder logs, the post-deploy steps), so its retry counts, messages and recovery rules are changed in Rust only
- Add no new migration logic in Python. A new check or step goes into the engine as a step over its `Session`
- The request-log index build, the invalid index repair and REPLICA IDENTITY FULL run in the engine. Their index list is `REQUEST_LOG_INDEXES` in `litellm/rust/crates/db-migrate/src/request_log_indexes.rs`, which Python and tests read through `_native.migration_request_log_indexes`
- Schema drift repair, `prisma db push`, the legacy resolver and automatic baselining were dropped, not ported, because they depend on Prisma's schema engine (decided 2026-12-01). A database with tables but no migration history is refused with the engine's `BASELINE_REQUIRED` text (`_native.MIGRATION_BASELINE_REQUIRED`), and nothing here may baseline it on its own
