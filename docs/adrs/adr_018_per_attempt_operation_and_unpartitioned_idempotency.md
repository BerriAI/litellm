# ADR 018: 每次 attempt 使用独立 operation_id，不分区的幂等记录守护分区账本

Status: Accepted

## Context

设计 §14 ADR-005；设计 §8.2（每 attempt 新 operation、周期固定）、§8.7（operation 唯一键、spend_events 分区、墓碑）、§8.7.1（墓碑围栏与归档）、§8.16（分区预创建与清理、billing 归档）、§9（`billing_operations`、`billing_operations_archive`、`spend_events`）。实现位置：`scripts/schema.sql`（`billing_operations`、`billing_operations_archive`、`billing_operation_tombstones`、`spend_events` 与分区函数）、`crates/domain/src/billing/operation.rs`（状态机与终态约定）、`crates/infra-postgres/src/billing/{admit.rs, settle.rs, archive.rs}`、`crates/infra-postgres/src/partitions.rs`、`crates/app/src/jobs/{partitions.rs, archive.rs}`。P2 计划 D6、D23、D25（M2）、R9、E-T12-1、E-T22-1。

PostgreSQL 分区表上的唯一约束必须包含分区键。`spend_events` 按 `event_at` 月分区以便按保留期整月删除，于是无法在它上面以 `request_id` 或 `operation_id` 做全局唯一；如果幂等也放在分区表上，跨月重投或重试换了 `event_at` 就会产生第二条事件。同时，一个请求的重试与 fallback 可能各自产生费用，前一次的费用不能被后一次"抵扣"

## Decision

**每个 attempt 一个新 operation。** operation 的唯一键是 `(request_id, attempt_index, part_index, slot)`：`attempt_index` 是重试/fallback 序号，`part_index` 是 fan-out 子调用序号（`adr_021`），`slot` 区分主调用（0）与附属 operation。每个 attempt 重新准入、重新预占，前一次已经产生或无法确认的费用不转给下一次

**幂等记录不分区。** `billing_operations` 不分区，主键 `id`、唯一 `(request_id, attempt_index, part_index, slot)`，全局去重由 operation 的终态转换保证：每个 operation 只允许一次终态结算，`settled`/`cancelled` 上的任何事件返回已有结果，不再累加账户或 rollup。终态重复由 domain 返回 `AlreadyFinal`，`app::billing` 一律当作幂等成功返回已有结果；其他状态机的 `InvalidTransition` 原样上抛（D25 / M2）

**分区账本键值固定。** `spend_events` 按 `event_at` 月 RANGE 分区并有 DEFAULT 分区，主键 `(event_at, event_id)`；`event_id` 与 `event_at` 在准入时写入 operation，结算只读取它们，从不按当前时间重算分区键或预算周期（D6）。周期锚点：根请求第一个准入事务以 `transaction_timestamp()` 为锚，同一 `request_id` 之后的 attempt/part/slot 在 S1 内读取已有 operation 的 `period_anchor`，不接受调用方传入的时间

**固定期间计提的例外（E-T22-1，[设计方决定]）。** 只有 `accrue`（PTU 等按日固定成本）接受调用方给出的期间锚点（被计提那一天的 UTC 起点），预算周期与分区按该锚点确定，`event_at` 仍取 PG 时间。仓库校验锚点不晚于当前 PG 时间、不早于回溯窗口下限，否则 `InvalidBatch`；窗口外的重放因此返回 `InvalidBatch` 而不是已有结果，这是有意的语义（PTU 的回溯窗口总在仓库窗口内）。admit 与 settle 不接受调用方时间

**归档与墓碑（D23、R9、E-T12-1）。** 终态且超过围栏期限、其 spend 明细所在月份已过保留期的 operation，由 `billing_archive` 任务移入按 `request_month`（`request_id` ULID 时间戳所在 UTC 月）月分区的 `billing_operations_archive`（主键 `(request_month, operation_id)`、唯一 `(request_month, request_id, attempt_index, part_index, slot)`），同事务写不分区的 `billing_operation_tombstones(operation_id)`。准入 S1 以 `request_month` 裁剪到单分区检查归档表，结算在主表未命中时以主键查墓碑（重放路径 `BEGIN` + S1 + S1b = 3 条，不加账户锁）。归档候选按 `terminal_at < LEAST(now − older_than, 保留分区下界)` 并 `ORDER BY terminal_at` 走部分索引，在 jobs 池执行。**不变量**：任何重放或补算的 request id 时间不得早于 `now − older_than`，否则归档与同键准入/计提重叠时会重新插入；因此 PTU 回溯窗口必须小于 `older_than`，P3 的 request_id 来源同样遵守

**分区清理不越过未决。** 清理的 cutoff = `least(now − spend_events.retention, 最早未终态 operation 的 event_at 所在月初)`；容量上限（`spend_events_max_bytes`）的删除边界 = `min(当月, 最早未决 operation 所在月)` 再扣除跨月余量，永不删除当月与未决月份。DEFAULT 分区有行即 `ops` 告警（按日去重）

## Alternatives Considered

**同一请求的全部 attempt 共用一个 operation**。重试会覆盖或合并前一次的费用证据，前一次已执行的上游费用可能被"抵扣"掉；fallback 涨价无法单独预占

**在 `spend_events` 上做唯一约束去重**。分区表唯一约束必须含分区键，换了 `event_at` 的重投就绕过约束；把 `event_at` 改为准入时间之外的值会让跨月重投写入另一分区

**`billing_operations` 也按月分区**。按 operation_id 结算时无法裁剪到单分区，需要扫描全部分区或额外索引表；主表只保留近期与未决记录、归档表按月分区更简单

**归档时不留墓碑**。迟到的结算或证据提交在主表未命中时无法区分"从未存在"与"已归档"，会重新扣费

## Consequences

Benefits:

- 跨月重试、ACK 丢失重放与恢复竞态只产生一次账户转换与一条事件（`app::billing::recovery::ack_loss_replay_and_recovery_race_settle_once`、`app::jobs_p2::replay_after_archive_is_rejected_by_tombstone`）
- `spend_events` 可按月整块删除，主表不随时间无限膨胀

Costs:

- 墓碑表与归档表永久增长（每行很小），清理受"未决分区不得删除"约束
- 归档围栏引入一条跨阶段不变量：重放/补算的 request id 时间下限，P3 起的 request_id 来源与任何回溯窗口都必须遵守
- `accrue` 的锚点例外使"调用方不能决定周期"不再是无条件规则，新增按固定期间计提的调用方必须经同一仓库窗口校验
