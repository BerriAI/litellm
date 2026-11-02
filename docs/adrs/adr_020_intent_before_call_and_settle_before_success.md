# ADR 020: 调用前持久化意图，提交结算后才返回最终成功，outbox 只传播已提交事实

Status: Accepted

## Context

设计 §14 ADR-012；设计 §4.2（第 5、6、8、10 步）、§8.7（租约、恢复、积压隔离、崩溃不静默结案）、§8.7.1（迁移表、人工核对）、§8.16（billing 恢复）、§8.19.3（业务事务写 outbox）、§11（kill -9、ACK 丢失、PG 故障切换、积压隔离）。实现位置：`crates/domain/src/billing/operation.rs`（`transition`、`fencing`、`TakeOver`、`take_over`）、`crates/ports/src/billing.rs`（`dispatch`、`renew`、`claim_expired`、`expire`、`submit_evidence`、`take_over`、`resolve`、`resolve_not_executed`、`backlog`、`contract_pauses`）、`crates/infra-postgres/src/billing/{lease.rs, settle.rs}`、`crates/app/src/billing/{lease.rs, recovery.rs}`（`LeaseKeeper`、`RecoveryLoop`）、`crates/app/src/admission/backlog.rs`（`BacklogGuard`）、`crates/app/src/ops/pg_health.rs`（`PgHealthFeed`）。P2 计划 D7、D8、D9、D10、D11、D21、R8、E-T10-2、E-T10-4、E-T11-1。

网关与 provider 之间没有分布式事务。进程可能在上游执行期间、收到响应后尚未结算时崩溃；PG 可能在提交结果不明时故障切换。旧系统在调用后异步记账，崩溃即丢失费用，或在不确定时静默按零费用结案。网关必须做到：发送上游之前已有持久的调用意图；无法证明上游未执行的责任永不静默释放；客户端看到最终成功时结算已提交

## Decision

**三段提交。** 准入提交 operation（`reserved`）与预占 → dispatch 把 operation 转为 `dispatched` 并取得租约，**提交确认后**才发送上游 → 上游返回或中断后结算事务把 operation 转为终态并写 spend 事件、rollup 与 outbox → **提交确认后**才向客户端发送最终成功。不合并 reserved 与 dispatched：合并后崩溃时无法区分"未发送"与"可能已执行"。PG 不可用或提交结果不明时不发送新的上游请求，不能被任何 `fail_open` 配置绕过；提交结果不明时先按 operation_id 查询权威状态，不生成新 id 再写一次

**outbox 只传播已提交事实（D21）。** 业务事务（结算、管理写、告警）在同一事务中写一行 `event_outbox`（`event_id` 唯一、可空 `dedup_key` 的唯一部分索引）；P2 的 kind 为 `usage`、`usage_failed`、`budget_alert`、`key_lifecycle`、`admin_audit`、`uncertain_backlog`、`failed_tracking_spend`、`contract_overage`、`end_user_capacity`、`ops`。outbox 不负责财务结算，投递失败不影响已完成的结算；排序器与投递在 P8

**租约（D7）。** 租约时间一律取 PG `clock_timestamp()`，避免实例时钟偏差；`billing.lease_ttl` 默认 600 s、续约间隔 `ttl/5`，配置校验 `lease_ttl > billing.pg_failover_rto`（默认 120 s），否则启动失败。dispatch 设置 `lease_owner`、`lease_generation + 1`、`lease_until`；准入在既有 INSERT 中同时设置 `lease_until`（语句数不变）。`LeaseKeeper` 续约本请求的全部 operation（含尚为 reserved 的附属 operation）；续约 0 行即 `LeaseLost`，调用方停止续约，结算时以 `submit_evidence` 提交。所有写入以 `lease_generation` CAS 围栏，`submit_evidence` 例外（校验证据而非 generation）

**恢复是每实例本地循环（D8、E-T11-1）。** 每个 data-plane/all 实例每 60 s 运行 `RecoveryLoop`（不经 JobScheduler 选主），以 `FOR UPDATE SKIP LOCKED LIMIT 100` 领取租约已过期的 reserved/dispatched 行；领取只是建议性的，世代 CAS 是唯一权威，多实例争用可接受。接管规则在 domain：`TakeOver { Resolution, Recovery { lease_expired } }`，`Recovery` 允许租约过期的 `reserved` → `cancelled`（释放预占，因为上游只有在 dispatched 提交后才会被调用）与 `dispatched` → `uncertain`（保留预占，不自动重放）。**宽限**：本实例启动后、以及本实例观测到 PG 由不可用恢复为可用后的一个 `lease_ttl` 内不接管 dispatched（reserved 照常取消）；PG 健康信号来自 `PgHealthFeed`（server `probe_loop` 发送），当前健康非 `Ok` 也视同宽限，宽限计时用单调 `Instant`

**不静默结案。** dispatched 的过期租约只转 `uncertain`，不能证明上游未执行，不能因 TTL 到期释放预算。旧 generation 的 worker 若之后取得权威用量，可经 `submit_evidence` 把 uncertain 转为 settled。人工核对（`resolve` / `resolve_not_executed`）只作用于 `uncertain`：对 dispatched 在接管前即拒绝、零写入、不递增 generation，防止截断在途结算（E-T10-2）；核对先接管租约（generation + 1）再写入；master key 与无属主的 key 一律 `Forbidden`（`billing_resolutions.actor_user_id NOT NULL`）；核对为金额只支持带 deployment 的模型组 operation，其他 uncertain operation 只能 `resolve_not_executed`

**积压隔离（D9、E-T10-4）。** `billing_backlog(org_id, deployment_id, uncertain_count)` 在进入/离开 uncertain 的同一事务中增减，恢复与结算走同一结算引擎维护计数。准入不在 PG 事务中读取它（不增加语句）：每实例 `BacklogGuard` 每 10 s 加载被阻断的 `(org, deployment)` 与 deployment 集合（阈值默认 100 与 1000），准入前在内存判定，越线返回 503 `billing_backlog_exceeded`。阻断生效延迟 ≤ 10 s，是安全阀而非财务约束；单个租户不能让全局共享 deployment 对其他租户停用

**超出契约上界的上游用量（R8、E-T10-1 ⑪）。** 结算照实记账；domain `cost::bound::exceeds` 按上游上限族比较（不比较 requests 与 server-tool 次数），仅在 `Authoritative` + `metered` 契约 + 有 deployment 时判超额；超额时在 S4 同语句写 `contract_overage` outbox 与 `deployment_contract_pauses`，`BacklogGuard` 加载暂停集合，只拒绝带硬预算作用域的准入，直至管理员 `clear_contract_pause`（无暂停时为无审计的 no-op）

**崩溃时点测试（D10、D11）。** test-suite 的 `[[bin]] billing_probe` 在 reserved、dispatched、上游完成三个时点打印 `READY` 后阻塞，测试以 SIGKILL 终止它；PG 连接中断在本地以只终止本用例后端的方式模拟，真实同步副本故障切换与 Redis 主从切换为 live 组

## Alternatives Considered

**调用后异步记账**。崩溃丢失费用，预算可被超支，且无法回答"某次调用是否已计费"

**合并 reserved 与 dispatched 为一次提交**。省一次同步提交，但崩溃后无法区分未发送与可能已执行的意图，只能全部当作 uncertain 或全部释放

**dispatched 租约过期即按零费用或按上界结案**。前者漏计已执行的上游费用，后者在上游未执行时多计；两者都把未知伪装成已知

**恢复任务经 JobScheduler 选主**。单 leader 成为恢复吞吐瓶颈且故障切换期间暂停恢复；以 `SKIP LOCKED` 与 generation CAS 保证互斥即可多实例并行

**准入事务内读取积压计数**。每次准入多一条语句，超出 adr_007 的准入上限

## Consequences

Benefits:

- 三个时点 kill -9 后，未发送的意图可安全取消，可能已执行的意图保留 uncertain 与预占，恢复不会重复调用或静默丢掉责任（`app::billing::crash::*`）
- PG 故障切换期间在途长流的租约不过期，流结束后以原 generation 结算；被接管时旧 worker 以 `submit_evidence` 补交（`app::billing::recovery::*`）
- 积压与契约违约只影响相关组织或 deployment

Costs:

- 每个计费请求 3 次同步提交，计入 adr_007 往返预算
- uncertain 需要人工核对落地面（HTTP 与 RBAC 端点在 P10），积压告警投递在 P8
- `worker_is_gone`（人工释放前置判定）的 DB 输入（前任属主、接管时刻）归 P10；dispatched 且租约丢失的 reserved 附属 operation 由在线网关拒绝派发（失败关闭）
- 必然失败的行（非模型组的价格契约）在 MCP 阶段之前可能反复被恢复循环领取，需在 MCP 阶段处理
