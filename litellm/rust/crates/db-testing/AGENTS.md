# Database test fixtures

Keep reusable PostgreSQL and pooler setup here. Keep the query, expected result, and assertions in the crate that owns the behavior. Use the [repository test guide](../repositories/README.md#tests) for cases that fit in a single rollback transaction.

## Choose the clock

Use `#[tokio::test(start_paused = true)]` for a deadline or retry driven entirely by Tokio timers. It requires the current-thread runtime and the `test-util` feature. Use real time when PostgreSQL, Docker, or a pooler must make progress. Tokio can advance to the next timer while the external process is still working. See the [Tokio test options](https://docs.rs/tokio-macros/latest/tokio_macros/attr.test.html) and [how paused time advances](https://docs.rs/tokio/latest/tokio/time/fn.pause.html).

## Prove a concurrent write waited

Hold the first write open in a transaction. Pass it to `run_contended` with `FirstWrite::Commit` or `FirstWrite::Rollback` and the competing repository call on another connection. Keep one contender per fixture so the observed wait is unambiguous. The helper releases the first transaction only after PostgreSQL reports the wait. Early completion and timeouts fail the test.

Exercise the exact method the Python bridge calls. For example, `backfill_email` returns an email, while `backfill_email_returning` reads a full row and can issue another statement. Testing one leaves the other unverified.

Compare sequential execution, a competing commit, and a competing rollback. Use named `rstest` cases. Different candidate values distinguish the winner. Repeated identical values check retries. Assert the returned value and read the persisted row independently. A correct stored row can still leave the caller with an empty result.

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
cargo test --locked -p litellm-repositories --test routing --test pooler --test contention
```

The Rust DB workflow separately runs two known failing assertions on the Python email backfill return value. Run them locally with `cargo test --locked -p litellm-repositories --test contention -- --ignored email_backfill_returns_the_concurrent_winner::`. After the query is fixed, remove their `#[ignore]`, the workflow filter, and the separate diagnostic. Keep the assertions.
