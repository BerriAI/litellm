# ADR 042: P8 的 G6 测量记录（本机非合规环境，未取得判定数据，G6c 混合模式已于 2026-12-02 实现但无测量数据）

Status: Accepted **[设计方决定]**（P8 计划 Task 72 Step 2，编号见计划 D38）

Supersedes in part: 无。`adr_007` G6 的门槛与方法不变，本 ADR 只记录 P8 阶段收尾时这三项的实际状态

## Context

`adr_007` G6 要求三项测量：G6a（预填 1 000 000 行 `event_outbox` 后，`outbox.sequencer_batch` span 的 5000 行事务 p50 不超过 50 ms、p99 不超过 150 ms）、G6b（同一次运行里排空吞吐不低于 40 000 events/s）、G6c（混合模式下 5 000 events/s 持续注入，入口到 `event_log` 的滞后 p50 不超过 250 ms、p99 不超过 1 000 ms）。`adr_007` §2 规定了测量环境。P8 阶段收尾（计划 Task 72 Step 2）要求把结果写进 ADR，并规定本机环境不符合 §2 时按 `adr_035` 的先例记为 `non_conforming`，结果只作冒烟，不构成判定，也不得为通过而放宽阈值。

实现现状：`xtask bench-sequencer` 的纯逻辑与 test-suite 的 `bench_sequencer` 二进制（`tests/test_suite/src/sequencer_bench.rs`）覆盖预填与排空，即 G6a 与 G6b 的数据来源；`bench_outbox` 注入器（G3 的 5 000 events/s 档位）已存在，但二者没有并发运行的模式，也没有"入口时间到 `event_log.sequenced_at`"的逐事件滞后采集。Task 10 的裁定把 G6c 混合模式留给 Task 72。**以上是 P8 收尾时的状态；G6c 混合模式此后已实现（2026-12-02，见"实现更新"一节），仍没有任何 G6a、G6b、G6c 的测量数据。**

## Decision

**本阶段不产出 G6 的判定数据。** 三项都记为"未判定"，原因分别是：

- 本机不是 `adr_007` §2 的测量环境：开发机同时运行多个轨道的编译与测试（测量期间负载均值在 9 到 29 之间），任何数值都会混入争用，按 `adr_035` 的先例只能记为 `non_conforming`。本阶段的有限机器时间用于代码与验收用例，没有为一次必然 `non_conforming` 的冒烟占用 100 万行预填与排空。
- （P8 收尾时的状态，已于 2026-12-02 实现，见"实现更新"）G6c 的并发注入档位与逐事件滞后采集没有实现。实现需要：在 `bench_sequencer` 上增加并发注入参数（复用 `bench_outbox` 的批次计划与 `insert_batch`），注入侧记录每批的入口时间，排空循环在 outbox 为空时按短间隔继续轮询直到注入结束，结束后按 `event_id` 读取 `event_log.sequenced_at` 并算滞后分位数；输出格式沿用现有稳定的 `batch`、`summary` 行并增加滞后行。这是一个有新 SQL（`query!`，需要重新生成 `.sqlx`）与新二进制参数的独立改动，不属于"不新增功能"的收尾范围，登记为欠账。

**阈值不放宽，结论不外推。** 正式环境的 G6a、G6b、G6c 测量登记为欠账，由用户决定环境与时点后补，补测结果写入本 ADR 的后续修订，不另开编号。`bench_hot_account --content redacted` 档位（D28）同样未跑，随正式测量一起补。

## Alternatives Considered

**在本机跑 G6a、G6b 并记为 `non_conforming`**。冒烟能早发现数量级错误，但此刻机器在多轨道并行负载下，数值的方差大于要探测的偏差，得到的信号弱于它占用的时间，推迟到有独立环境时与正式测量一起做

**用较低的混合注入速率实现 G6c 以便通过**。违反"不得为通过而放宽阈值"，也会让通过结论失去含义

**把 G6c 并入 Task 10 后补**。Task 10 已关闭，且并发注入需要新的 SQL 与二进制参数，应单独评审

## Consequences

Benefits:

- 阶段收尾没有伪造的性能数字，欠账与实现缺口在一处可查
- G6c 需要的具体改动已列出，补做时无需重新设计

Costs:

- 排序器的吞吐与滞后在 P8 退出时没有任何测量证据，`adr_007` G6 在切换门禁前必须补测
- 在补测之前，`adr_007` 对 G6 的依赖（30 秒主切换积压在约 4 秒内排空）只是设计估算

## 实现更新（2026-12-02）

G6c 的并发注入档位与逐事件滞后采集已实现（`xtask/src/bench_sequencer.rs` 的 `--inject-rate`、`--inject-duration`、`--readback-batch`、`--memory-ceiling-mib`，驱动在 `tests/test_suite/src/sequencer_bench.rs`；用例 `bench_g6::mixed_mode_sequences_every_injected_event_and_reports_its_lag`、`mixed_mode_with_a_prefill_measures_only_the_injected_events`、`lag_quantiles_are_nearest_rank_over_the_raw_values`、`a_tiny_readback_batch_gives_the_same_lags_as_one_unbatched_read`；本机小规模用例通过，未编译验证前不算已验证；没有任何 G6 判定数据）：`bench_sequencer` 增加 `--inject-rate N --inject-duration DUR`，`--prefill 0` 只在有注入时允许。注入侧复用 `bench_outbox` 的开环批次计划（`Schedule`，`TICK_PERIOD`、`due_after`），每批以 `INSERT … RETURNING` 取回每个事件的 `event_outbox.created_at`（主库 `clock_timestamp()`）并留在注入器内存里；排空循环在 outbox 为空而注入未结束时每 5 ms 轮询，注入结束后再排空一次；结束后读取 `event_log.sequenced_at`（`seq` 大于运行前水位），逐事件相减，nearest-rank 取 p50 与 p99，输出在原有 `batch` 与 `summary` 行之后追加一行 `lag events=… p50_ms=… p99_ms=…`。任何注入事件没有进入 `event_log`、或排序时间早于入口时间，整次运行失败，不会漏算。正式测量仍须在 adr_007 §2 环境运行，状态保持"未判定、BLOCKED-LIVE"。
