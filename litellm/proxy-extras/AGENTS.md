# litellm-proxy-extras

This package ships the proxy's PostgreSQL migrations. The rules that apply them live in the Rust migration engine, `litellm/rust/crates/db-migrate`, which runs end to end without Python. Read its `AGENTS.md` before changing how migrations run

- Python is a caller only. `sql_migrations.py` hands `DATABASE_URL`, `DIRECT_URL` and the decoded client certificate to `litellm.rust_bridge._native` and maps the failure it gets back. It never opens the migration connection or decides anything about history
- Add no new migration logic in Python. A new check or step goes into the engine as a step over its `Session`
- The jobs still here over psycopg (data checks, dry run, request-log indexes, replica identity, lock-holder logs, recovery leftovers, legacy rename checks) are ported one per PR. The PR that ports a job deletes its Python copy and its psycopg-only URL handling in the same change
- Schema drift repair and `prisma db push` depend on Prisma's schema engine and are being dropped, not ported (decided 2026-12-01)
