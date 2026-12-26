# Database test fixtures

Keep reusable PostgreSQL and pooler setup here. Keep the query, expected result, and assertions in the crate that owns the behavior. Use the [repository test guide](../repositories/README.md#tests) for cases that fit in a single rollback transaction.

## Choose the clock

Use `#[tokio::test(start_paused = true)]` for a deadline or retry driven entirely by Tokio timers. It requires the current-thread runtime and the `test-util` feature. Use real time when PostgreSQL, Docker, or a pooler must make progress. Tokio can advance to the next timer while the external process is still working. See the [Tokio test options](https://docs.rs/tokio-macros/latest/tokio_macros/attr.test.html) and [how paused time advances](https://docs.rs/tokio/latest/tokio/time/fn.pause.html).

## Prove a concurrent write waited

Hold the first write open in a transaction. Pass it to `run_contended` with `FirstWrite::Commit` or `FirstWrite::Rollback` and the competing repository call on another connection. Keep one contender per fixture so the observed wait is unambiguous. The helper releases the first transaction only after PostgreSQL reports the wait. Early completion and timeouts fail the test.

Exercise the exact method the Python bridge calls. Two methods that write the same row can issue different follow-up reads and return different values.

Compare sequential execution, a competing commit, and a competing rollback. Use named `rstest` cases. Different candidate values distinguish the winner. Repeated identical values check retries. Assert the returned value and read the persisted row independently. A correct stored row can still leave the caller with an empty result.

## Make a wrong route visible

| Invariant | Setup and proof |
| --- | --- |
| A writer read sees its write while the reader lags | Seed the same ID with different values in each half of `DatabasePair`. After writing, check both read paths. The databases are independent, so this simulates lag without replicating data. |
| A write changes only the intended schema | Use `MigratedPostgres::start_with_shadow_schema`. Mirror the relevant tables in `"Other Schema"`, which precedes `public` on new sessions. Exercise omitted, explicit public, and custom URL schemas. Read both tables by qualified name. |
| The next pooled operation sees its own state | Run PgBouncer with one backend to force reuse. Check the next operation after both success and failure. Use several backends when testing rotation. |

Use `PoolMode` to select session or transaction pooling in PgBouncer or Supavisor. The URL parameter `pgbouncer=true` separately selects unnamed statements on the client. Pass each endpoint through the same URL parser the Python host uses.

## Apply the fixtures to a repository

Use the smallest setup that exposes the behavior. Keep SQL, test rows, and expected results with the repository. A new query needs no workflow changes.

| Query behavior | Fixture |
| --- | --- |
| Filters, joins, aggregates, null handling, or row decoding | Seed rows in the rollback transaction from `database_pool`. Include a row that must be excluded. |
| Several statements on the same connection | Use `OneTransaction` for the steps. It ignores the selected side, so it cannot prove routing. |
| Committed writes, retries, or separate sessions | Use `MigratedPostgres::start()` and the repository test helper `support::database`. Check the final state through the fixture pool. |
| Reads that must see the writer despite replica lag | Import `support::with_replica` and inject `#[future(awt)] with_replica: (DatabasePair, Database)`. Pass the `Database` to the repository and keep the pair alive for setup and verification. |

## Run the tests

Run from `litellm/rust` with Docker available. The fixtures apply the bundled Prisma migrations to disposable databases.

```sh
cargo test --locked -p litellm-db-testing
cargo test --locked -p litellm-repositories --test routing --test pooler --test contention
```
