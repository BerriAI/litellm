# Schema changes after a port

Prisma followed `schema.prisma` on its own. A ported query is hand-written SQL with a hand-written row type, a cached record, a bridge signature, and a stub, so a new column on a ported table now has more places to land. Missing one either breaks main in a job your PR never ran, or silently leaves the column out of what the Rust side reads

## What a new column touches

Grep the table name across `crates/repositories/src/*/queries/` and walk the list

- Every `.sql` that projects the table. Each write repeats the read's projection in its `RETURNING`, so a user column is in `find_user`, `find_user_by_email`, `find_user_with_stored_email`, `insert_user`, and `set_user_role` (#53309)
- Hand-listed copies. `archive_and_delete_member_keys.sql` names every key column in its `INSERT` list and its `SELECT`, and an array needs `COALESCE(col, '{}')` there (#57543)
- `to_jsonb` rows pick a column up by themselves, but a `timestamp` column needs its `to_char(col, utc.format)` line and an array its `COALESCE(to_jsonb(col), '[]'::jsonb)` line, as in `find_key_owners.sql` (#57760)
- Queries that embed another object's row. The end user read nests the object permission, so a permission column changes the expected JSON in `end_user/queries.rs` too (#53663, #56124)
- The row struct, its fixtures, and its goldens. When Python omits the key for an unset value, the field needs `skip_serializing_if`, or every golden that compares against Python's output gains a `null` (#56574)
- `.sqlx`, through `make rust-sqlx-prepare`
- The cached record, when the object is one the auth cache holds: `auth-store/src/<object>.rs`, the type under `redis-store/src/auth_cache/types/`, and the three pinned tests (`auth-store/tests/<object>.rs`, `redis-store/tests/auth_cache_<object>.rs`, `tests/unit/redis/stores/test_auth_cache_<object>.py`). A new `UserAPIKeyAuth` field fails `test_auth_cache_key.py` until the Rust record names it (#53325)
- The bridge signature or tuple, `_rust.pyi` with its `__all__`, and the Python type the repository returns (#56063)
- For a spend log column, `insert_spend_log_rows.sql`, `SpendLogRecord`, and the `spend-log-row` goldens (#55775)

## What CI will and will not tell you

- `test-rust-db.yml` runs on any PR touching `schema.prisma`, the migrations, `crates/db`, or `crates/repositories`. It catches stale `.sqlx` and a failing database test, which means a missed column only where a checked query or a golden reads it
- Everything else Rust (`python-bridge`, the stub check, `auth-store`, `redis-store`, `spend-log-row`) runs on a schedule or with the `rust-tests` label. A feature PR that skipped those jobs merged green and left main red in three places at once (#55775, cleared by #56574, and #53922 before it). Put the label on any PR that changes a ported table or the bridge
- The bridge refuses `serde_json::from_str` and `serde_json::to_string` outside its interop module. Use `litellm_host_python::json_parse` and `json_dumps`
- A pyo3 default has to match the stub's, and a new pyclass needs `@final` and its `__all__` entry

## Rolling upgrades

Pods on the previous version keep running their SQL against the new schema during a rollout. A migration must leave every statement the previous release sends valid, including the unique key under each `ON CONFLICT (cols)`. Changing one made the old pods' writes fail with `42P10` and forced a revert (#57584)
