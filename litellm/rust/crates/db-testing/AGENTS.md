# Database test fixtures

Keep reusable PostgreSQL and pooler setup here. Keep the query, expected result, and assertions in the crate that owns the behavior. Use the [repository test guide](../repositories/README.md#tests) for cases that fit in a single rollback transaction.

## Choose the clock

Use `#[tokio::test(start_paused = true)]` for a deadline or retry driven entirely by Tokio timers. It requires the current-thread runtime and the `test-util` feature. Use real time when PostgreSQL, Docker, or a pooler must make progress. Tokio can advance to the next timer while the external process is still working. See the [Tokio test options](https://docs.rs/tokio-macros/latest/tokio_macros/attr.test.html) and [how paused time advances](https://docs.rs/tokio/latest/tokio/time/fn.pause.html).

## Prove a concurrent write waited

Hold the first write open in a transaction. Use `tokio::join!` with two branches. One proposes a different value for the same row on another connection. The other calls `wait_until_blocking` on the first transaction before committing or rolling back. Keep one contender per fixture so the observed wait is unambiguous. A timeout fails the test. Elapsed time alone never proves contention.

Where the outcome depends on the first transaction, cover commit and rollback as named `rstest` cases. Check both the caller's result and the persisted row from an independent connection.

## Make a wrong route visible

| Invariant | Setup and proof |
| --- | --- |
| A writer read sees its write while the reader lags | Seed the same ID with different values in each half of `DatabasePair`. After writing, check both read paths. The databases are independent, so this simulates lag without replicating data. |
| A write changes only the intended schema | Use `MigratedPostgres::start_with_shadow_schema`. Mirror the relevant tables in `"Other Schema"`, which precedes `public` on new sessions. Exercise omitted, explicit public, and custom URL schemas. Read both tables by qualified name. |
| The next pooled operation sees its own state | Run PgBouncer with one backend to force reuse. Check the next operation after both success and failure. Use several backends when testing rotation. |

Use `PoolMode` to select session or transaction pooling in PgBouncer or Supavisor. The URL parameter `pgbouncer=true` separately selects unnamed statements on the client. Pass each endpoint through the same URL parser the Python host uses.

## Run the tests

Run from `litellm/rust` with Docker available. The fixtures apply the bundled Prisma migrations to disposable databases.

```sh
cargo test --locked -p litellm-db-testing
cargo test --locked -p litellm-repositories --test routing --test pooler
```
