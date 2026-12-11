# What Prisma did for you

A Prisma call is a Python method, a query engine, and a driver. The engine fills in values and shapes results that never appear at the call site, and the driver talks to Postgres differently from sqlx. A port that copies only the visible `where` and `data` drops all of that. Each row below is something a port or a later incident found missing

## The stack under the query changes

| Layer | Prisma | Rust repository |
| --- | --- | --- |
| Wire driver | query engine over its own Postgres driver | `sqlx-postgres` |
| TLS | native-tls, the OS store or OpenSSL | rustls on aws-lc-rs |
| Statements | named `sN`, or wrapped per operation under `pgbouncer=true` | named `sqlx_s_N`, or unnamed through `Statements` |
| Session tag | `application_name=litellm-prisma` | `litellm-native` |
| Connect | at boot, fails at once on a refusal, `connect_timeout` 5s | lazy pool, with the boot ping, refusal probe, and connect timeout added in `crates/db` |

The connection rows are already solved in `crates/db` and `crates/db-resolve`. A port does not solve them again, but it does move a surface onto them. When a port sends the first query of some path to the Rust pool, that path now depends on rustls accepting the certificate (#56043), on a strict pooler accepting the startup packet (#56231), and on the pool being up at boot (#56427). Check the parity table in `crates/db/AGENTS.md` for the settings the surface's operators use

## Values the engine wrote

| Prisma did | Left alone, sqlx gives you | Write it as | Found in |
| --- | --- | --- | --- |
| Stamped `@default(now())` and `@updatedAt` in UTC from the engine. No trigger exists | `updated_at` never moves. A column default or bare `CURRENT_TIMESTAMP` follows the session's zone | `NOW() AT TIME ZONE 'UTC'` for both columns on every write, and in every comparison against them | #52756, #53995 |
| Generated `@default(uuid())` ids in the engine. The column has no database default | a NOT NULL failure, or a NULL id | generate the id in Rust, or `gen_random_uuid()::text` | #52756, #54845 |
| Stored every field the Python `data` dict carried | whatever the new typed insert happens to name | list the columns Prisma stored from a captured row. The first `NewUserDefaults` dropped `user_alias`, `object_permission_id`, and `model_max_budget` | #52756 |
| Took JSON columns as JSON text and refused other input | a bind that accepts more or less than before | bind `$n::jsonb`, and `COALESCE($n::jsonb, '{}')` where the stored default was `{}` | #52756, #52779 |
| Serialized a bound datetime as UTC to the millisecond | microseconds, or a naive value read in another zone | convert to UTC and truncate in the Python wrapper before the call | #52661 |

`#53995` is the one to remember. The writer stamped through a column default from a UTC session, a reader compared against `CURRENT_TIMESTAMP` in the server's zone, and on a database set to `America/Los_Angeles` every row looked eight hours in the future, so spend read as zero and budgets never locked. CI's Postgres is UTC, which hid it

## Values the engine read

| Prisma did | Left alone, sqlx gives you | Write it as | Found in |
| --- | --- | --- | --- |
| Read a NULL `text[]` as `[]` | `None`, or a decode error on a non-optional field | `COALESCE(col, '{}') AS "col!"`, or `COALESCE(to_jsonb(col), '[]'::jsonb)` inside a `to_jsonb` row | #54696, #54845 |
| Returned `timestamp` columns as UTC-aware datetimes | `to_jsonb(row)` prints them with no offset, which Python reads as naive | `utc_timestamp` on a typed row's fields. In a `to_jsonb` row, one `to_char(col, utc.format)` line per timestamp column, as `find_key_owners.sql` does. A new nullable timestamp column needs its own line | #57760 |
| Nested a relation through `include` | nothing | a `to_jsonb` subselect typed `"name?: Json<Row>"`, or a second query whose failure policy is decided in `auth-store` | #52173, #53325 |
| Matched text case-insensitively through an escaped `ILIKE` | a case-sensitive `=` | `lower(col) = lower($1)`, which uses the existing index | #52170 |
| Sent `find_many` with no `ORDER BY` | the same, which is nondeterministic under `LIMIT` | add `ORDER BY <id> LIMIT 2` where the caller counts the rows to refuse an ambiguous alias. Keep no order where nothing observes it | #52176, #54020 |
| Filled model defaults when pydantic validated the row | a missing key decoded as null | give the Rust record the Python model's default. `model_spend` is `{}` there, not null | #54641 |
| Omitted a key the model did not set | `"key": null` in the JSON | `skip_serializing_if = "Option::is_none"` where a golden or cached shape omits it | #56574 |

## JSON columns hold more than their type says

Run the Python model on each of these before choosing the Rust reader, since the Python model is what decided the old behavior

- A NOT NULL JSON column can hold JSON `null`. Read it as optional wherever the Python field is `X | None` (#54616)
- A column can hold a JSON string that itself contains JSON, written by `json.dumps`. Parse the text only where the Python model has a `mode="before"` validator that runs `json.loads`, which is what `nullable_or_text` in `auth-store/src/column.rs` is for. Elsewhere Python dropped or refused the value, and Rust must do the same. A string-encoded `mcp_tool_permissions` failed the whole key where Python only dropped the permission (#53325)
- A list column can hold a legacy `{}`. The roster append treats anything that is not an array as empty (#52766)
- A row is refused only where the Python model would refuse it, with the column named in the error and nested rows prefixed, such as `litellm_budget_table.budget_limits` (#54616)
- Other writers put the same cache keys in other shapes. The auth prefetch writes times without an offset and `[]` for a NULL `allowed_models`, and `team_membership:{user_id}:{team_id}` can hold the `"__no_team_membership__"` sentinel (#54635, #54638)

## Behavior around the statement

| Prisma did | sqlx | Where it is handled | Found in |
| --- | --- | --- | --- |
| Under `pgbouncer=true`, wrapped each operation in a transaction and sent unnamed statements | sqlx 0.9 names statements even at cache capacity 0, and sends prepare and execute as two exchanges a pooler can split | `Statements`, and a transaction per operation in `Database::query`. Never run a query on a bare pool connection | #49798, #51549, #56466 |
| Qualified ORM queries with the URL `schema`, while raw queries used the search path | unqualified table names | `DefaultSchema`, applied with a transaction-local `set_config`. A session-level set leaks across pooled clients | #56466 |
| Retried `get_data` three times with backoff | no retry | on purpose. Only the stale-plan retry in `Database::run` exists | #52173 |
| Classified errors in `PrismaDBExceptionHandler` | raw sqlx errors | `Error::kind`, raised to Python as `RustDatabaseFailure` with `kind`, `unavailable`, and `requeue_safe`. Never match on sqlx message text, and never raise a `ValueError`, which broke `allow_requests_on_db_unavailable` | #49801 |
| Held its own connections under `connection_limit` | a second pool | the Rust share is carved out of `connection_limit`, never added. A port that adds a steady consumer checks `RUST_RESERVED_CONNECTIONS` in `connection_budget.py` | #49798, #52173 |
| Reported one DB event per decorated call | one event per `Database::run` | name each `Call` after the Prisma one and drop the Python decorator | #52170, #52176 |
