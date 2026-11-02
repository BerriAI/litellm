# ADR 021: fan-out 子调用以 part_index 区分，一次准入、一次派发、一次结算

Status: Accepted

## Context

设计 §14 ADR-027；设计 §7.2（子批失败按整体失败）、§8.7（fan-out 批量 2+1 次事务）、§8.18.1（`AdmissionBatch`、`OperationKey`、`Slot`）、§8.18.8（附属 operation）、§11（embeddings 2048 条经 max_batch=1 的 provider 只有 2+1 次 PG 事务）。实现位置：`crates/ports/src/billing.rs`（`OperationKey`、`AdmissionBatch`、`OperationSpec`、`SettlementBatch`）、`crates/infra-postgres/src/billing/{admit.rs, settle.rs}`（`unnest` 数组绑定的单语句批量写入）、`crates/app/src/billing/mod.rs`。P2 计划 D3、D32、D33、re-review #6。

一个请求可能拆成多个上游调用：embeddings 超过 provider 的 `max_batch` 时按子批调用（Bedrock Titan 的 2048 条输入在 max_batch=1 时是 2048 次上游调用），会话回合与 tool bridge 轮次也是同一请求下的多次调用。若每个子调用各走一遍准入、派发、结算事务，PG 往返次数与子批数量成正比，单个请求就能耗尽热点账户的锁预算（adr_007 G3）

## Decision

**part_index 区分子调用。** operation 唯一键 `(request_id, attempt_index, part_index, slot)` 中，`part_index` 是 fan-out 子调用、会话回合或 tool bridge 轮次序号（非 fan-out 调用固定为 0），`slot` 区分主调用（0）与附属 operation。每个 part 是独立的 operation，有自己的上界、预占、证据与终态

**一次准入、一次派发、一次结算。** 主调用、附属 operation 与全部 fan-out part 由**一个**准入事务批量建立与预占（`AdmissionBatch.ops`），一个事务批量转为 dispatched，一个事务批量结算（`SettlementBatch`）。往返次数与子批数量无关。批量写入一律 `unnest($1::uuid[], …)` 绑定数组的单条语句，不拼 `VALUES` 列表，因此语句数与批量大小无关，仍在 adr_007 §1 的上限内（`adr_017`）；同一批次部分 operation 已归档、部分仍在主表时，结算 = `BEGIN` + S1 + S1b + S2 + S3 + S4 = 6 条，等于结算上限，加锁后仍为 2 条

**整体失败。** 子批失败不单独走 Router 重试，按 §7.2 整体失败；已成功子批的费用照常结算（它们的 operation 各自终态），整体失败不释放已执行子批的责任

**ports 层的批次形态（D32、D33）。** `ports::billing::AdmissionBatch { request_id, anchor: PeriodAnchor, attribution: Attribution, budgets: Vec<BudgetScope>, ops: Vec<OperationSpec> }` 不携带 `Principal`：app 由 `Principal` 与快照解析出生效的预算作用域（含策略版本）与归属，仓储只做事务，不理解 Principal 组装规则。设计 §8.18.1 的 `AdmissionBatch { principal, period, ops }` 是 app 层形态，由 app 单向转换为 ports 形态。ports trait 方法返回 `impl Future + Send`（不引入 `async_trait`）；§8.18.1 的 `BillingService` 是 app 中的具体类型 `Billing<R: BillingRepo>`；`accept_async` 随 P4 的 `AsyncJobRepo` 加入，P2 的 `BillingRepo` 不预留空方法

## Alternatives Considered

**每个子调用独立准入与结算**。往返次数与子批数量线性增长，2048 条输入就是 6144 次同步提交，热点组织的账户锁被单个请求长时间占用

**整个 fan-out 请求只建一个 operation**。部分子批成功、部分失败时无法分别记录证据与终态，结算依据矩阵（每个 operation 一种依据）不再成立，崩溃恢复也无法知道哪些子批已执行

**以多行 `VALUES` 拼接批量 SQL**。违反"禁止动态拼接 SQL"，也无法经 `query!` 编译期校验

**ports 批次直接携带 `Principal`**。infra 需要理解 Principal 组装与作用域展开规则，违反 §5.2 的分层（规则在 domain、编排在 app）

## Consequences

Benefits:

- fan-out 请求的 PG 往返恒为 2+1 次事务，与子批数量无关
- 每个 part 有独立的终态与证据，部分成功的请求可以准确计费与恢复

Costs:

- 单个准入事务的预占金额是全部 part 上界之和，大批量请求更容易在硬预算作用域被整体拒绝（402），而不是部分执行
- 单条批量语句的执行时间随批量大小增长，计入锁持有时间；超大批次可能拉长热点账户的锁持有
- §11 embeddings 2048 行的计费部分由 P2 Task 21 验收：`app::admission::e2e::attached_and_fan_out_ops_share_transactions` 在一个请求中准入、派发、结算 2051 个 operation（主调用、附属与 fan-out part），事务数为 2+1，语句数为准入 5/1、dispatch 2、结算 5/2；子批拆分与整体失败的映射随端点与 provider 在 P3
