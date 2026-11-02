# ADR 007: Performance gates and benchmark baseline are frozen before the first billing transaction

Status: Accepted

Amended by: `adr_022_g3_early_transaction_level_measurement.md` (§6 G3 measurement method and timing, and the "blocks P2's exit" sentence of §7). Read it together with §5, §6 G3 and §7 below; the body of this ADR is unchanged.

## Context

Design §14 has no ADR number for this decision. It freezes what design §10 (non-functional targets and the critical-path round-trip tables), §11 (压力验收), §15 (hot budget accounts, three synchronous commits per billed request, outbox single writer), and §17 leave to the plan stage, as roadmap item R3, which gates the entry to P2 (before the first PostgreSQL billing transaction is written). It builds on design §4.1 (deployment and durability preconditions), §8.2 (admission and lock order), §8.18.5 (Session turns), §8.18.6.3 (AsyncJob polling), §8.19.3 (outbox sequencer, 5000-row batch), §13.1 (PG durability through synchronous replication), and design ADR-013 and ADR-035. No code implements it yet; the benchmark harness is built in P2.

§10 withdrew the old target of p50 < 1 ms and p99 < 5 ms at 2,000 RPS, because a billed request now makes three synchronously replicated PG commits (admission, dispatch, settlement) and every request of one organization locks the same org and team `budget_accounts` rows. §11 forbids lowering a threshold after testing and forbids subtracting database time. The numbers therefore have to be fixed now, as formulas over measured network and database primitives plus a processing budget, so that P2 can measure against them and a failure leads to a design decision rather than a relaxed number.

The sources cannot answer the concrete values. Under the user's authorization every value the designer chose is marked **[设计方决定]**. After the first P2 measurement these values, and the measurement method, may only be changed by a superseding ADR; they are never relaxed silently, by configuration, or by changing how a quantity is measured.

## Decision

### 1. Round-trip budget per shape (derived from §10)

Notation: `R` network RTT between hosts in the AZ, `r` one serial Redis round trip, `p` one PG statement round trip through the pooler, `C` one synchronously replicated commit (the COMMIT round trip, including primary WAL flush and standby flush), `P` gateway processing. §10 counts each transaction as one PG round trip; this ADR reads that column as "one synchronous commit" and budgets the statements inside a transaction separately as `n_tx · p`, so a transaction costs `n_tx · p + C`. The statement caps below include `BEGIN` and exclude `COMMIT`; exceeding a cap is a new round trip and needs design review (§10) **[设计方决定]**.

| Transaction | Statement cap `n_tx` | Cap on statements after the `budget_accounts` lock |
|---|---|---|
| Admission (operation, attachments, parts; §8.2 lock order) | 5 (6 for batch create, which reads `batch_input_bounds` first) | 1 |
| Dispatch | 2 | not applicable |
| Settlement (batch, including outbox row) | 6 | 2 |
| `accept_async` | 3 | not applicable |
| Background Responses admission + queued row | 6 | 1 |
| Resource state write (`creating`/`active`, `deleting`/`deleted`) | 2 | not applicable |
| Session merged transaction (settle N + admit N+1 + dispatch N+1) | 10 | 2 |
| Resource read (no transaction) | 1 statement, no commit | not applicable |

Mandatory synchronous critical path per shape, from the §10 tables (conditional rows excluded; each is measured separately in §11 runs but is not part of these gates):

| Shape and operation | Redis serial | PG statements | Sync commits | Upstream on path |
|---|---|---|---|---|
| Call, non-stream and stream completion (steps 1a, 3, 5, 6, 8) | 2 | 5 + 2 + 6 = 13 | 3 | 1 |
| Call, stream first content (steps 1a, 3, 5, 6) | 2 | 5 + 2 = 7 | 2 | first content event |
| Background Responses create (returns `queued`) | 2 | 6 | 1 | 0 |
| Background Responses poll GET | 1 | 1 | 0 | 0 |
| Session turn boundary (merged transaction) | 0 | 10 | 1 | 0 (blocks the next `response.create`) |
| AsyncJob create (1–6 + `accept_async`) | 2 | 6 + 2 + 3 = 11 | 3 | 1 (submit) |
| AsyncJob poll (background) | 0 | claim (amortized over the claim batch) + advance 2 | 1 per advance | 1 (poll) |
| Resource GET (cache miss) | 1 | 1 | 0 | 0 |
| Resource create (1:1 upload) | 2 | 2 + 2 = 4 | 2 | 1 |

### 2. Hardware profile and topology **[设计方决定]**

All hosts in one availability zone, one VPC subnet, 10 Gbps networking, x86_64 Linux.

| Role | Count | Size | Notes |
|---|---|---|---|
| Gateway (`litellm-server --role all`) | 2 | 4 vCPU, 8 GiB (cgroup limits equal), compute-optimized class | Built with `cargo build --profile release-fast`; tokio worker threads = 4; plain HTTP/1.1 keep-alive inbound (TLS terminates in front of the gateway) |
| PgBouncer | 1 | 2 vCPU, 4 GiB | `pool_mode = transaction`, `default_pool_size = 80`, `max_client_conn = 1000`; the `LISTEN` connection uses the direct DSN (§4.1) |
| PostgreSQL primary | 1 | 8 vCPU, 64 GiB, SSD volume with `pg_test_fsync` fdatasync 8 kB average ≤ 0.5 ms | PostgreSQL 15 (the §4.1 floor), latest minor |
| PostgreSQL synchronous standby | 1 | identical to the primary | the only failover candidate |
| Redis | 3 primaries + 3 replicas, cluster mode | 2 vCPU, 8 GiB each | Redis 7.2, `appendonly no` (Redis holds no financial fact, §13.1) |
| Mock upstream and mock destination | 1 | 8 vCPU | see §4 |
| Load generator and probe | 1 | 16 vCPU | see §5 |

PostgreSQL settings that affect commit latency: `synchronous_commit = on` (waits for standby flush, matching §13.1 "a replica containing every confirmed WAL"), `synchronous_standby_names = 'FIRST 1 (standby1)'`, `fsync = on`, `full_page_writes = on`, `wal_sync_method` platform default (`fdatasync`), `wal_level = replica`, `commit_delay = 0`, `wal_buffers = 64MB`, `shared_buffers = 16GB`, `max_wal_size = 16GB`, `checkpoint_timeout = 15min`, `checkpoint_completion_target = 0.9`, `wal_compression = off`, `max_connections = 200`, autovacuum on with defaults; standby `hot_standby = on`. Only the request-log writer may use `SET LOCAL synchronous_commit = off` (§8.26.3); no billing, outbox, or async-job transaction may.

Gateway pool quotas per instance: admission and settlement 32, authentication 4, admin 4, background tasks 16, request logging 4 (§8.26.3 default). AsyncJob polling: claim `LIMIT 64`, at most 64 polls in flight per instance. These are the production defaults the gates apply to.

### 3. Calibration primitives and their envelope **[设计方决定]**

Each run measures the primitives at idle before warm-up and again after the load stops, from the gateway hosts, and uses the larger value of each. Percentiles are nearest-rank (the value at rank `ceil(q·N)` of the sorted raw samples).

| Primitive | Tool and method (60 s each) | Envelope p50 | Envelope p99 |
|---|---|---|---|
| `R` | `sockperf ping-pong` over TCP, load generator to gateway and gateway to mock; larger of the two | 0.25 ms | 0.80 ms |
| `r` | `memtier_benchmark --cluster-mode --command="PING" --clients=1 --threads=1 --print-percentiles 50,99` | 0.30 ms | 1.00 ms |
| `p` | `pgbench -n -c 1 -j 1 -M extended -T 60 --log` running `SELECT 1` through PgBouncer | 0.40 ms | 1.20 ms |
| `C` | the same `pgbench` invocation running one autocommit `INSERT INTO pgbench_history …` (one round trip that includes the synchronous commit), in a separate database initialized by `pgbench -i` | 1.50 ms | 4.00 ms |

A primitive outside its envelope makes the environment non-conforming: the run is invalid (neither pass nor fail), the environment is fixed, and the run is repeated. A run whose primitives are inside the envelope cannot be declared invalid after the fact. The ceilings below use the measured primitives, so a faster environment gets tighter ceilings; the envelope values give each ceiling's largest concrete number.

### 4. Load model **[设计方决定]**

The mock upstream is a performance benchmark tool, not test data: it returns fixed-latency, fixed-size responses so that gateway overhead can be separated from provider latency. No correctness, parity, or billing acceptance uses it; those use real providers and recorded pairs (§11, §13).

Mock upstream behavior: non-stream chat answers after 50 ms with 128 output tokens and complete usage; streaming chat sends the first content event at 30 ms, 31 more at 5 ms intervals, then the usage chunk and `[DONE]`; background Responses stream 32 events at 10 ms intervals; file upload answers after 20 ms; batch submit after 50 ms; batch poll after 100 ms and stays `in_progress`; realtime sessions run over WebSocket, each turn produces `response.done` with usage 2 s after `response.create`. For non-stream and upload calls the mock returns `x-bench-upstream-us`, its own time from receiving the request headers to writing the response. The mock destination for outbox delivery is one webhook answering 200 after 5 ms.

Tenant dataset: 1,000 organizations × 5 teams × 4 keys (20,000 keys); hard budgets on every organization and team and on 10% of keys, with limits large enough never to reject; rate limits high enough never to return 429; 20 model groups, each with 2 deployments on the mock; prices from the embedded catalog. One organization is the hot organization.

Request bodies: chat input about 1 KiB in 2 messages with `max_tokens = 256`; uploads 64 KiB with one binding; batch creates reference files uploaded through the gateway so `batch_input_bounds` exist.

Mixed scenario, open-loop arrival rate 1,000 requests/s per gateway instance (2,000/s total):

| Operation | Share |
|---|---|
| Call chat, non-stream | 38% |
| Call chat, stream | 42% |
| Background Responses create | 4% |
| Background Responses poll GET (recently created ids) | 4% |
| Resource GET | 8.5% |
| Resource create | 3% |
| AsyncJob create (batch) | 0.5% |

Billed requests (Call, background, AsyncJob, 84.5%) go 5% to the hot organization (about 84.5 req/s) and 95% to the other 999 organizations by Zipf with s = 1.0; inside an organization, teams and keys are uniform. In parallel: 200 realtime sessions per instance, 20% of them in the hot organization, each with 3 s think time after `response.done`; and an outbox injector that inserts `usage` rows of the same shape as settlement rows so that the total outbox ingress is 5,000 events/s, the rate §8.19.3 uses for its throughput comparison (the injected rows are benchmark load, not test data).

### 5. Measurement method

Tools: k6 (exact version recorded in each run report) with the `constant-arrival-rate` executor drives all HTTP and WebSocket load. It is open-loop, so a slow gateway cannot slow the arrival rate and hide latency (coordinated omission), and it supports scenario mixes and WebSocket; §11 names it. k6 cannot timestamp the first content event of an SSE stream, so a Rust probe in `xtask` (hyper, HdrHistogram at 3 significant digits) sends 20 streaming requests/s through the gateway and 20/s directly to the mock during the same window and records time to the first content event. Session merged transactions and outbox batches are measured from raw spans (`billing.session_turn_txn`, `outbox.sequencer_batch`) exported at 100% sampling to an OpenTelemetry Collector file exporter, never from Prometheus histogram buckets. AsyncJob claims and outbox lag are counted in SQL after the run. Raw samples are kept with the run report and percentiles are computed from them by nearest rank.

Run protocol: rebuild the database from `scripts/schema.sql` and seed the dataset; calibrate; 120 s warm-up at full rate (discarded); 600 s sampling window; calibrate again. Every gate is run 3 times on fresh state and every run must pass. A failed or timed-out request (anything other than the expected 2xx or 101) counts as an infinite latency in the percentile and the error ratio must be ≤ 0.01%; any k6 `dropped_iterations` fails the run, since it means the gateway did not keep up with the offered rate. Requests to the hot organization stay in the mixed samples; nothing is excluded or subtracted except what each formula below names.

### 6. Release gates **[设计方决定]**

For `q ∈ {50, 99}`, each primitive in a formula is taken at the same percentile `q`. Summing per-primitive percentiles bounds the percentile of the sum from above, so the p99 ceilings carry slack; the statement caps of §1 keep that slack from hiding extra round trips. `P_q` is 1.0 ms at p50 and 5.0 ms at p99 (the withdrawn targets, now only the processing term, with all database and network time added on top rather than subtracted). Concrete numbers are at the envelope.

**G1. End-to-end gateway overhead, mixed scenario.** Per request, `overhead_i = E2E_i − U_i` where `U_i` is `x-bench-upstream-us`; both network legs (client to gateway, gateway to mock) stay in the overhead. For streams, background creates and polls, and Resource GET, which carry no per-request upstream time, overhead is `Q_q(E2E via gateway) − Q_q(E2E direct to mock)` for the same request (one network leg added), or plain `Q_q(E2E)` where there is no upstream on the path. Pass when `Q_q(overhead_s) ≤ Ceil_s,q` for every row and both percentiles:

| Shape `s` | `Ceil_s,q` | p50 at envelope | p99 at envelope |
|---|---|---|---|
| Call non-stream (per-request `U_i`) | `2R + 2r + 13p + 3C + P` | 11.8 ms | 36.2 ms |
| Call stream, completion to the final success event (quantile difference) | `R + 2r + 13p + 3C + P` | 11.55 ms | 35.4 ms |
| AsyncJob create (per-request `U_i`) | `2R + 2r + 11p + 3C + P` | 11.0 ms | 33.8 ms |
| Resource create (per-request `U_i`) | `2R + 2r + 4p + 2C + P` | 6.7 ms | 21.4 ms |
| Background Responses create (plain E2E) | `R + 2r + 6p + C + P` | 5.75 ms | 19.0 ms |
| Background Responses poll GET, Resource GET (plain E2E) | `R + r + p + P` | 1.95 ms | 8.0 ms |

**G2. Streaming first-byte added latency.** `added_q = Q_q(TTFB via gateway) − Q_q(TTFB direct to mock)`, both from the probe, where TTFB is the time to the first content event (§8.3 commit point). Pass when `added_q ≤ R + 2r + 7p + 2C + P'_q`, with `P'` 0.8 ms at p50 and 4.0 ms at p99: 7.45 ms at p50 and 23.2 ms at p99 at the envelope.

**G3. Same-tenant hot-account throughput.** The scenario offers 150 billed requests/s (stream and non-stream 50/50) to the hot organization alone, while the other organizations run at 500 req/s per instance with the mixed shares. One request holds the org row twice, so with lock hold times `H_adm = (1 + 1)·p + C` and `H_set = (1 + 2)·p + C` (the lock round trip, the capped statements after the lock, and the commit), the physical ceiling of one hot row is `Θ_max = 1 / (H_adm + H_set)`, 200 req/s at the p50 envelope. Pass when, in every run, the completed rate is ≥ 0.99 × 150 req/s, the error ratio is ≤ 0.01%, and the hot organization's overhead satisfies `Q50 ≤ Ceil_call,50 + 2·(H_adm + H_set)` and `Q99 ≤ Ceil_call,99 + 8·(H_adm + H_set)` with `H` at p50 (21.8 ms and 76.2 ms for non-stream at the envelope). Each run also steps the hot rate up from 50 req/s by 25 req/s every 120 s until the gate conditions fail and reports the last passing rate `Θ_hot` and the efficiency `Θ_hot / Θ_max`.

**G4. Session merged-transaction latency.** Raw span duration of the turn-boundary transaction in the mixed scenario. Pass when `Q_q ≤ 10p + C + T_q`, with transaction-local processing `T` 0.3 ms at p50 and 1.0 ms at p99: 5.8 ms at p50 and 17.0 ms at p99 at the envelope.

**G5. AsyncJob poll throughput.** Seed 100,000 `running` jobs due now, split over all organizations, with the mixed scenario at 50% rate. A job counts when it is claimed and its advance transaction commits. Pass when the smallest one-minute bucket of the sampling window is ≥ 12,000 jobs per instance per minute. For comparison, the run reports the model `60 · 64 / (L_poll + 2p + C)` with `L_poll = 100 ms` (about 37,500 per minute at the p50 envelope).

**G6. Outbox sequencer.**
- G6a, 5000-row transaction latency: prefill 1,000,000 outbox rows with no other load, so every batch is full; from the `outbox.sequencer_batch` spans, pass when p50 ≤ 50 ms (the §8.19.3 estimate) and p99 ≤ 150 ms
- G6b, saturated throughput: in the same run, rows moved into `event_log` divided by the drain time over 5 minutes must be ≥ 40,000 events/s (8 times the 5,000 events/s ingress, so a 30 s leader failover backlog drains in about 4 s)
- G6c, lag at the target rate: in the mixed scenario at 5,000 events/s ingress, lag per event = `event_log` sequencing time − outbox insert time, both from `clock_timestamp()` on the primary; pass when p50 ≤ 250 ms and p99 ≤ 1,000 ms

**G7. Idle memory.** Each instance with role `all`, the benchmark dataset loaded into its configuration snapshot, PG and Redis connected, no traffic. After 60 s settling, sample `VmRSS` from `/proc/<pid>/status` every second for 300 s. Pass when the maximum sample is < 150,000,000 bytes (150 MB, §10).

**G8. Startup.** A wrapper records the time immediately before `exec` of the binary, and a poller hits `/health/ready` every 10 ms; startup is the time to the first 200 (configuration loaded and a durable PG transaction possible, §4.1), with the catalog snapshot embedded and the benchmark dataset in the database. 20 cold starts; pass when the maximum is < 2.0 s.

**G9. Pending-operation backlog (§11).** After each mixed run, with no fault injected: zero `uncertain` operations and zero non-terminal operations older than 10 minutes. Recovery time and reservation-to-actual ratio (§15) are reported, not gated.

### 7. When a gate fails

A failed gate blocks P2's exit and the cut-over (§13 gate 3). A failure is fixed in the implementation or decided by a design review. It is never resolved by asynchronous bookkeeping, by merging `reserved` and `dispatched` (§15), by turning off or weakening synchronous commit or synchronous replication for billing, outbox, or async-job transactions, by dropping the `budget_accounts` locks, by subtracting database time, or by changing a number or method outside a superseding ADR.

For G3, and for G1 failures confined to the hot organization's requests: if the efficiency `Θ_hot / Θ_max` is below 0.7, lock hold time exceeds the model and the implementation is fixed first (statements after the lock, pool waits, lock order). If efficiency is ≥ 0.7 and the gate still fails, the limit is the row itself, and the §15 fallback applies: account sharding (one logical account split into k sub-accounts with per-shard quota and rebalancing) goes to a separate design review, because it changes the §8.2 admission predicate; it is not adopted before that review.

## Alternatives Considered

**Fixed absolute targets such as p99 < 5 ms**. They either subtract database time, which §10 forbids, or ignore that three synchronous commits cost more than that in one AZ

**Measure the gate and then set the threshold**. §11 forbids lowering thresholds after testing, and a threshold set from the measurement decides nothing about account sharding

**Count a transaction as one round trip**. A multi-statement transaction costs one round trip per statement through the pooler, so the budget would understate latency and lock hold time, and an implementation could add statements without anyone noticing

**Measure percentiles from Prometheus histograms**. Bucket interpolation blurs the p99 by up to a bucket width, which here is about the size of the ceilings

**Closed-loop load (oha with a fixed connection count)**. A slow gateway lowers the offered rate, so tail latency is hidden

**A real provider as upstream**. Its latency variance is much larger than the gateway overhead being gated, so the gates could not be decided

## Consequences

Benefits:

- Every gate has a number, a method, and a pass formula P2 can run without interpretation, and the ceilings scale with the measured environment
- A G3 failure separates an implementation defect from the physical limit of one hot row, so the account-sharding review is triggered by evidence

Costs:

- G3 is the gate most likely to fail: at the envelope a hot organization tops out near 200 billed req/s and 150 req/s needs utilization about 0.75; a failure triggers the §15 sharding review
- The concrete numbers hold only for the same-AZ topology; a production deployment with the synchronous standby in another AZ has a larger `C`, the formulas still apply after calibration, and G3 may fail there, which is again the §15 review
- Statement caps constrain how P2 writes the transactions, and changing a cap needs design review
- The probe and harness are extra tooling in `xtask` and k6 scripts, kept outside the production crates
- The gates are measured on the `release-fast` profile; the shipped `release` profile (fat LTO) is expected to be no slower, so passing is conservative

Discrepancies found in the design, to be resolved by the P0-R integration task:

- §10's "PG 往返" column counts a transaction as one round trip; this ADR reads it as one synchronous commit and budgets statements separately (§1)
- The background Responses table lists no Redis round trip for poll GET, while the Resource table counts 1 (the gate) for GET and §4.2 lists both steps 1a and 3 for the Resource shape; this ADR budgets 1 Redis round trip for poll GET and Resource GET, following the Resource table
- The 5,000 events/s outbox target comes from the example in the §8.19.3 comparison table; §10 names a "target throughput" without a number
