# adr_007 gates G1 to G9 result record

Template. Copy it to `docs/bench/results/<yyyy-mm-dd>/report.md` next to the files the tools write. Method and numbers: adr_007 section 5 and section 6, amended by adr_022. This template never changes a number or a method, a change needs a superseding ADR.

A run is not a verdict unless `environment` is `conforming`. A run on any other environment is recorded as `non_conforming` and carries no pass or fail. A run whose calibration is inside the envelope cannot be declared invalid afterwards.

## Result layout

```
docs/bench/results/<yyyy-mm-dd>/
  verdict.toml       the serialized gates::verdict::Verdict (the xtask bench-verdict command that writes it is not in the tree yet)
  attestation.toml   the operator statement of the adr_007 section 2 topology
  calibration/       the sockperf, memtier_benchmark and pgbench outputs, before and after every run
  raw/               raw samples of every run, percentiles are computed from them by nearest rank
```

Compare two result directories of the same attested environment with `xtask bench-compare --base <verdict.toml> --head <verdict.toml>`. The comparison only reports how much of each gate margin is left. The gate result comes from `verdict.toml` alone.

## Run record

| Field | Value |
|---|---|
| Date (UTC) | |
| Source tip (last commit that touched a source path, plan D10) | |
| Gateway build | `cargo build --profile release-fast -p litellm-server` |
| k6 version (`k6 version`) | |
| `xtask` commit | |
| `environment` | `conforming` or `non_conforming` |
| Reason when `non_conforming` | |
| Hot organization id | |

## Environment record (adr_007 section 2)

| Role | Count | vCPU | Memory GiB | Instance type | Notes |
|---|---|---|---|---|---|
| Gateway | | | | | tokio worker threads, cgroup limits |
| PgBouncer | | | | | `pool_mode`, `default_pool_size`, `max_client_conn` |
| PostgreSQL primary | | | | | version, `synchronous_commit`, `pg_test_fsync` fdatasync 8 kB average |
| PostgreSQL synchronous standby | | | | | |
| Redis | | | | | version, cluster mode |
| Mock upstream | | | | | |
| Load generator and probe | | | | | |

Single availability zone, single subnet, 10 Gbps, x86_64 Linux: yes or no.

## Calibration (adr_007 section 3)

Measured at idle before warm-up and again after the load stops, from the gateway hosts. Each cell uses the larger of the two values. A value outside its envelope makes the run `non_conforming`. One table per run.

| Primitive | Tool | p50 before | p50 after | p50 used | Envelope p50 | p99 before | p99 after | p99 used | Envelope p99 |
|---|---|---|---|---|---|---|---|---|---|
| `R` | `sockperf ping-pong` | | | | 0.25 ms | | | | 0.80 ms |
| `r` | `memtier_benchmark` | | | | 0.30 ms | | | | 1.00 ms |
| `p` | `pgbench` `SELECT 1` through PgBouncer | | | | 0.40 ms | | | | 1.20 ms |
| `C` | `pgbench` autocommit insert | | | | 1.50 ms | | | | 4.00 ms |

## Ceilings

`P_q` is 1.0 ms at p50 and 5.0 ms at p99 and `P'_q` is 0.8 ms and 4.0 ms. Each primitive of a ceiling is taken at the same percentile `q`. `H_adm` and `H_set` are always taken at p50, also in the G3 `Q99` bound. Never put a p99 `H` into that bound, that would silently relax the gate.

| Quantity | Formula | Computed from the used calibration | Envelope |
|---|---|---|---|
| G1 call non-stream | `2R + 2r + 13p + 3C + P_q` | | 11.8 ms and 36.2 ms |
| G1 call stream | `R + 2r + 13p + 3C + P_q` | | 11.55 ms and 35.4 ms |
| G1 AsyncJob create | `2R + 2r + 11p + 3C + P_q` | | 11.0 ms and 33.8 ms |
| G1 Resource create | `2R + 2r + 4p + 2C + P_q` | | 6.7 ms and 21.4 ms |
| G1 Background Responses create | `R + 2r + 6p + C + P_q` | | 5.75 ms and 19.0 ms |
| G1 poll GET and Resource GET | `R + r + p + P_q` | | 1.95 ms and 8.0 ms |
| G2 added first-byte latency | `R + 2r + 7p + 2C + P'_q` | | 7.45 ms and 23.2 ms |
| G3 `H_adm + H_set` (p50) | `5p + 2C` | | 5.0 ms |
| G3 `Q50` and `Q99` bound, non-stream | `Ceil_call,50 + 2(H_adm + H_set)` and `Ceil_call,99 + 8(H_adm + H_set)` | | 21.8 ms and 76.2 ms |
| G4 session merged transaction | `10p + C + T_q`, `T` 0.3 ms and 1.0 ms | | 5.8 ms and 17.0 ms |
| G5 model, for comparison only | `60 * 64 / (L_poll + 2p + C)`, `L_poll` 100 ms | | about 37,500 per minute |

## Gate runs

Every gate is run three times on fresh state and every run must pass. A failed or timed-out request counts as infinite latency, the error ratio must be at most 0.01 percent, and any `dropped_iterations` fails the run.

| Gate | Measured | Bound | Run 1 | Run 2 | Run 3 | Result |
|---|---|---|---|---|---|---|
| G1 per shape | `Q50` and `Q99` of the overhead | G1 ceiling of the shape | | | | |
| G2 | added first-byte latency `Q50` and `Q99` | G2 ceiling | | | | |
| G3 | completed rate, hot `Q50` and `Q99`, error ratio | at least 148.5 req/s, G3 bounds, at most 0.01 percent | | | | |
| G4 | span duration `Q50` and `Q99` | G4 ceiling | | | | |
| G5 | smallest one-minute bucket per instance | at least 12,000 jobs per minute | | | | |
| G6a | batch span `p50` and `p99` | 50 ms and 150 ms | | | | |
| G6b | events moved per second over 5 minutes | at least 40,000 | | | | |
| G6c | lag `p50` and `p99` | 250 ms and 1,000 ms | | | | |
| G7 | maximum `VmRSS` over 300 s | below 150,000,000 bytes | | | | |
| G8 | maximum of 20 cold starts | below 2.0 s | | | | |
| G9 | `uncertain` operations and non-terminal operations older than 10 minutes | zero and zero | | | | |

G6 passes only when G6a, G6b and G6c all pass.

## G3 throughput report

Each run steps the hot rate up from 50 req/s by 25 req/s every 120 s until the gate conditions fail.

| Run | `Θ_hot` (req/s) | `Θ_max` (req/s) | Efficiency `Θ_hot / Θ_max` |
|---|---|---|---|
| 1 | | | |
| 2 | | | |
| 3 | | | |

A failed G3 with efficiency below 0.7 means the implementation is fixed first. A failed G3 with efficiency at or above 0.7 means the limit is the row itself, and account sharding goes to a separate design review.

## Conditional rows

Each conditional row of the adr_007 section 1 table is measured separately and is not part of the gates. Record them here.

| Row (conditional.js item) | Round-trip budget (design section 10) | p50 ms | p99 ms | Error rate |
|---|---|---|---|---|
| auth_origin_fetch | PG 0 or 1 on connection setup | | | |
| end_user_policy | Call shape table | | | |
| responses_history_expansion | Call shape table | | | |
| managed_resource_reference | Call shape table | | | |
| multimodal_image_fetch | Call shape table | | | |
| exact_input_count | Call shape table | | | |
| embeddings_fan_out | Call shape table | | | |
| cancel_background_response | PG 1 including NOTIFY | | | |
| streamed_response_resume | subscription 1, PG 1 plus 1 per wake | | | |
| batch_cancel | PG 1 | | | |
| provider_view_resource_get | upstream 0 or 1 | | | |
| rate_limit_compensation | Redis 1 | | | |
| cooldown_probe | Redis 1 (SET NX) | | | |
| pre_attached_dispatch | PG 1, upstream 1 to k | | | |
| rebound | PG 1 | | | |
| l2_exact_cache | Redis 1 | | | |
| lease_renewal | PG 1 per TTL/5 | | | |
| post_guardrail | upstream 1 to k | | | |
| retry_fallback | Redis +1, PG +2, upstream +1 per retry | | | |
| transcription_guardrail_turn | Session shape table | | | |

A row whose owning phase has not delivered the path is written as "owning phase not delivered", never left empty. `xtask/bench/conditional.js` lists such rows under `not_measured`. The rows from rate_limit_compensation on need operator configuration: a key with a token limit (RATE_LIMITED_API_KEYS), or a model group set up for that path (COOLDOWN_MODEL, ATTACHED_MODEL, REBOUND_MODEL, CACHE_MODEL, LONG_STREAM_MODEL, POST_GUARDRAIL_MODEL, FALLBACK_MODEL, TRANSCRIPTION_GUARDRAIL_MODEL). A name left unset leaves the row under `not_measured`. The transcription row times one realtime turn from `response.create` to `response.done`, which includes the upstream turn time (2 s on the mock).

## Conclusion

Verdict per gate (pass, fail, or `non_conforming` with no verdict):

Failure handling follows adr_007 section 7. A failed gate is fixed in the implementation or decided by a design review. It is never resolved by asynchronous bookkeeping, by weakening synchronous commit, by dropping account locks, by subtracting database time, or by changing a number or method outside a superseding ADR.
