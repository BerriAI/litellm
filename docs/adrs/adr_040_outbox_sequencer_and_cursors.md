# ADR 040: 事件投递用单写者排序器加每目的地游标，而不是每 (event, destination) 一行投递状态

Status: Accepted **[设计方决定]**（设计 ADR-035，P8 计划 Task 9、10、11、12、62）

## Context

设计 §14 的编号为 ADR-035，仓库内的编号按 `docs/adrs/` 的实际序列取 040（见 D38，映射在设计 §14）。依据：设计 §8.19.3、§8.22、§10、`adr_007` G6。实现位置：`crates/app/src/integrations/sequencer.rs`、`delivery.rs`、`crates/infra-postgres/src/event_log.rs`、`integrations.rs`、`scripts/schema.sql`（`event_outbox`、`event_log`、`event_log_watermark`、`integration_cursors`、`integration_dlq`、`integration_gaps`）。

结算事务必须只写一行事件，不能随目的地数量放大。N 个目的地的批量、退避、熔断与积压要互不影响，至少一次投递，接收方用 `event_id` 去重。并发事务的提交顺序与 `nextval` 顺序不一致，消费者直接按序列读会跳过已分配但未提交的号。

## Decision

业务事务只写一行 `event_outbox`。选主的 `outbox_sequencer`（`leader_epoch` 围栏）在单事务内按 `created_seq` 取一批（默认 5 000 行，`FOR UPDATE SKIP LOCKED`），写入 `event_log` 并分配稠密 `seq`，删除 outbox 行，推进 `event_log_watermark`，提交后 `pg_notify`。每个目的地一个游标（`integration_cursors`，`lease_owner` 与 `lease_epoch`），所有数据面实例竞争租约，一个目的地同时只有一个持有者。成功在同一事务内推进游标并校验租约代数，可重试失败退避不推进，不可重试的单事件失败写 `integration_dlq` 并推进，批量失败无法定位时二分拆批。游标落后超过保留期的目的地标 `stalled`，分区丢弃时在 `integration_gaps` 记录跳过的区间，不静默丢失。熔断按目的地独立。内置消费者（告警路由）是 `kind = internal` 的一行，走同一套游标与租约。

## Alternatives Considered

**每 (event, destination) 一行投递状态**。5 000 events/s 乘 6 个目的地是 30 000 行每秒，加上状态更新翻倍，按 id 扫描未投递行有行级锁竞争，新增目的地要为历史事件补行

**消费者直接按 `event_outbox` 的序列读**。提交顺序与序列顺序不一致，会永久跳过晚提交的行

**用 Kafka 或其他外部队列做扇出**。引入新的运维依赖，且事务内写一行 outbox 的原子性要靠额外的 outbox 模式补回

## Consequences

Benefits:

- 写放大与目的地数量无关，回放与回填是移动游标
- `(cursor, watermark]` 区间没有事后补入的空洞，leader 切换期间事件只在 outbox 堆积
- 单个目的地的故障、慢速与毒事件只影响它自己

Costs:

- 单写者排序器是吞吐上限，上限由 `adr_007` G6 的三项门槛约束（见 `adr_042`）
- 需要 DLQ、`stalled` 与 `integration_gaps` 三套机制处理毒事件与落后目的地
- `dedup_key` 只在行仍在 `event_outbox` 时去重，跨批的去重由消费者的 `event_id` 完成
