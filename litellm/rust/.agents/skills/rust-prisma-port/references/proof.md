# Proof

Every serious bug in the ported layer passed the database tests and CI. Each lived in a setup CI does not have: a non-UTC database, a lagging replica, a strict or transaction-mode pooler, or a certificate rustls reads more strictly than OpenSSL. Proof for a port is the database tests plus the leg that matches the risk the query carries

## Database tests

- Inline in `queries.rs`, `#[rstest]`, `#[ignore]`d with the README's reason, inside a transaction that is never committed. Fixture rows go in through unchecked `sqlx::query` under `#[expect(clippy::disallowed_methods, reason = ...)]`
- Expected values come from Python. Run the Python path on a migrated database and inline `row_to_json` of what it stored, less ids and times (#54845, #54846). For a cached record, the literal is `CacheCodec.serialize(Model.model_validate_json(row))`, never typed by hand
- Call `leave_utc(&mut tx)` first in any test of a write that stamps a time or a read that prints one. A session-local stamp then shows up hours off. For a `to_jsonb` row, assert that no value parses as a naive datetime (#57760)
- Insert bystander rows. A `WHERE` widened to every row passed until the test also checked a second user and team that must not change (#52766)
- A race needs two connections. Asserting on `pg_locks` inside one transaction proves the lock was taken, not that the loser behaves (#52766, #54823)
- A runtime query under the closed-enum exception runs once per arm
- Do not pin sqlx's error wording

Run them from `litellm/rust`

```sh
DATABASE_URL=postgresql://... SQLX_OFFLINE=true cargo test -p litellm-repositories --locked -- --include-ignored
```

## Hand breaks

Break each query once and see a named test fail. The ports ran between 3 and 28 breaks each

- Cargo does not rebuild when only a `.sql` file changed. Touch `crates/repositories/src/lib.rs` after each edit and after each restore, or the test runs the old query and the break looks caught or missed for the wrong reason
- A break has to compile. Check it with `SQLX_OFFLINE=false` against a migrated database, where a compile error means the break is invalid, not caught
- Keep that database separate from the one the tests run on. After a test run, nullability inference on the test database can drift and untouched queries stop compiling

## Differential run against Python

Run the old path from the merge base and the new path over one input matrix and report the count of differences, which has to be zero

- Compare every field, its type, and its repr, not a few chosen ones. The key read compared all 102 fields of `UserAPIKeyAuth` (#52173)
- Cover present, absent, and missing ids in combination. The owner prefetch ran 72 combinations (#53452)
- Read the value the port produced, not a later one. Python reads some rows again after auth and stamps the token a second time, which hides a field the port dropped
- Build the before leg from `git archive <merge-base>`. With a shared `CARGO_TARGET_DIR` it can silently reuse the tip's artifacts, so check the built extension for a string only one side has

## Statement attribution

Show which pool sent what, with `log_statement = 'all'` on the scratch database

- Rust statements are named `sqlx_s_N` and Prisma's `sN`. `pg_stat_activity` shows `application_name` as `litellm-native` or `litellm-prisma`
- A finished port of one flow ends with zero Prisma statements for it (#52766, #52779)
- Under a pooler, count the statements that ran outside `BEGIN`. There should be none (#56466)

## Live legs

The root `AGENTS.md` sets the base: a live proxy with two workers and one Redis, before and after, with the commands in the PR body. The exception for a mechanical change covers a repository method that has no caller yet. Review did not accept database parity tests in place of a live proxy for an auth read (#52173, #53452). Add the leg for what the query does

| The query | Leg | Why |
| --- | --- | --- |
| stamps or compares a time | a database whose time zone is not UTC, written by Rust and read by Python, and the reverse | #53995 |
| is a writer read | a reader and a writer holding different rows, showing the read never lands on the reader | #52173 |
| is on a path operators run behind a pooler | `cargo test -p litellm-repositories --test pooler --locked`, and a live run with more client connections than pooler backends. One client that keeps reusing one backend proves nothing | #56231, #56466 |
| shares rows with a Python management endpoint | concurrent first requests, then rounds mixing the Rust write with the Python endpoint, and the Python endpoint undoing what Rust wrote | #52756, #52766 |
| is the first Rust query on a path | the path's TLS and timeout settings from the parity table, against a database that is stopped, paused, and silent | #56043, #56427, #56443 |
| changes a hot read's plan | `EXPLAIN (ANALYZE, BUFFERS)` for the old and new statement | #57543, #57760 |

A fault is easiest to inject with a small TCP forwarder between the proxy and Postgres that delays or stalls only connections whose startup packet carries `application_name=litellm-native`
