# ADR 017: PostgreSQL 是预算与账本的唯一权威，预占与结算各在一个事务内转换

Status: Accepted

## Context

设计 §14 ADR-004；设计 §8.2（硬预算、锁顺序）、§8.7（Spend 账本）、§8.7.1（结算依据矩阵与迁移表）、§8.11.3（budget-adjustments）、§9（`budget_accounts`、`budget_reservations`、`budget_adjustments`、`spend_events`、`spend_rollups`、`event_outbox`）、§11（不提供内存版 `BillingRepo`）、§15（热点账户争用）。实现位置：`scripts/schema.sql`（账本表）、`crates/domain/src/limits/{account.rs, budget.rs, period.rs, policy.rs}`（账户确定性 id、预占判定、周期）、`crates/domain/src/billing/`（状态机、结算依据）、`crates/ports/src/billing.rs`（`BillingRepo`）、`crates/infra-postgres/src/billing/{admit.rs, settle.rs}`（准入、结算、rebound、accrue、限额副本刷新）、`crates/app/src/billing/mod.rs`（`Billing<R: BillingRepo>`）。P2 计划 D3、D4、D5、D21、D22、D25、E-T10-1、E-T10-3。

旧系统的预算判定分散在 Redis 计数、内存队列与批量写库的 spend 字段上：先检查再计费，多实例并发可以超支；`reset_budget` 定时清零；spend 增量经 `update_spend` 队列异步落库，进程退出时可丢失。网关要在多实例、可崩溃的前提下保证"成功预占的总额不超过剩余额度"和"每次调用只结算一次"，这两条只能由一个支持行锁与事务的权威存储保证

## Decision

**PG 是唯一权威。** 调用意图（`billing_operations`）、硬预算账户（`budget_accounts`）、预占（`budget_reservations`）与结算产物（`spend_events`、`spend_rollups`、`event_outbox`）都在 PostgreSQL 中，每个 `BillingRepo` 方法是一个完整事务。Redis 只承载限流与并发许可，不保存 spend、reservation 或唯一计费事件；Redis 丢失不改变财务状态。不提供内存版 `BillingRepo` 或任何财务语义的第二份实现（§11）

**准入一个事务、结算一个事务。** 准入在同一事务中建立或读取 operation 幂等记录、按主键顺序锁全部适用账户、以 domain `check_reservation` 判定 `settled + reserved + upper_bound ≤ hard_limit + adjustments`、写 reservation 并增加 `reserved`；任一作用域失败整笔回滚。结算在同一事务中锁 operation 与账户（与准入同序），把预占转为 `settled`，写唯一 `spend_events`、按主键序 upsert 的 `spend_rollups`、`event_outbox` 与 operation 终态。读者只能看到转换前或转换后

**语句结构固定（D3，adr_007 §1 上限，含 `BEGIN` 不含 `COMMIT`）。** 准入 = `BEGIN` + S1（单语句 CTE 写/读 operation，含归档表围栏）+ S2（新周期账户 `INSERT … ON CONFLICT DO NOTHING`，按 id 排序）+ S3（`FOR UPDATE` 按 id 排序加锁）+ S4（单语句 CTE：reserved、限额副本、`budget_reservations`），共 5 条、加锁后 1 条；无预算作用域时 2 条。dispatch = 2 条。结算最多 5 条、加锁后最多 2 条（S2 只在有计费预占需要结算或释放时执行，S4 只在有 outbox 行或契约暂停要写时执行）；命中已归档 operation 的重放 = 3 条且不加账户锁；部分已归档的混合批次 = 6 条，等于 adr_007 结算上限。rebound 4/1，accrue 6/2（E-T10 实测）。每个事务的 span 记录 `db.statements`、`db.statements_after_lock`、`db.lock_held_us`

**账户 id 由自然键确定性生成（D4）。** `budget_accounts.id = domain::limits::account::account_id(AccountKey)`：自然键规范文本 `"{scope_kind}|{scope_id}|{resource_kind|-}|{resource_id|-}|{period_type}|{YYYY-MM-DD}"` 的 sha256 前 16 字节，按 UUIDv8 置版本位与 variant。插入前即可排序，新周期账户的 upsert 与加锁同序，并发首笔准入不死锁、每个自然键恰一行。同一派生函数 `derived_id` 也用于 PTU 计提的幂等 request id

**账户携带限额副本与策略版本（D5）。** 账户行保存 `hard_limit`、`soft_limit`、`policy_version`（所属实体的 `version`；EndUser 为 `end_user.version + organizations.version`，E-T20-2）。准入在锁内比较：快照版本更高 → S4 同时写入新副本；否则以账户行为准。限额写入（`TenancyRepo::set_limit_policy`）在同一事务内按 id 序锁定该实体当前周期的全部账户并刷新副本。降额到"已用 + 预占"之下只阻止新准入，不撤销已有预占

**预算调整写账户（E-T10-1 ⑨）。** `adjust_budget` 在账户锁内把 `adjustments` 加上贷记额，同事务写 `budget_adjustments`、`audit_log` 与 `admin_audit` outbox；不递增实体策略版本（准入在同一把锁下读到它），不建账户，金额 > 0，理由 1..1000 字符。账本不可变，不提供"清零"

**金额与价格。** `numeric` ↔ `rust_decimal::Decimal`，不出现 f64。operation 在准入时固定价格版本；账本拒绝标注为其他价格版本的成本。P2 没有覆盖价格簿，因此调用方传入的 `Prices` 与入场版本是否一致不由账本校验，引入价格簿的阶段改为账本按 `PriceVersion` 自行解析（E-T10-3）

**计费政策。** `MeteredOnly` 不计入预算账户与计费 spend，rollup 只加 `metered_only_cost` 与用量列；`requests` 只计 `origin = user`（D22）

## Alternatives Considered

**Redis 计数或 Stream 承载预算，PG 异步对账**。Redis 不是持久的财务存储，主从切换与清空会丢失或回退计数；"先在 Redis 判定、后在 PG 落账"需要两阶段一致，崩溃窗口内会超支或双计

**先检查后计费（旧 `model_max_budget_limiter` 方式）**。并发请求都通过检查后各自计费，必然超支（附录 A.3.3.1 D-B2）

**账户 id 用随机 UUID**。插入前无法按主键排序，新周期首笔准入的 upsert 隐式加锁顺序不可控，会死锁或为同一自然键插两行

**准入时只比较实体策略版本、不在账户上保存副本**。配置写入与准入之间没有共同的锁，降额与在途准入无法串行化；账户行本身是锁内唯一能读到的最新状态

**预算调整递增实体策略版本**。调整只影响当前周期的一个账户，递增实体版本会让同实体所有周期的账户在下一次准入时重写副本，且准入在同一锁下已能看到 `adjustments`

## Consequences

Benefits:

- 硬预算由一个事务原子判定，并发竞争最后一份预算不会超发（`infra_postgres::billing::concurrency::last_budget_race_never_overcommits`），Redis 故障不影响财务真相
- 每次调用只有一次账户转换、一条 spend 事件、一次 rollup 增量
- 语句数固定且可观测，adr_007 的往返预算可以逐事务核对

Costs:

- 同一组织的每个计费请求在准入与结算时都锁同一组 org/team 账户行，热点组织的吞吐受单行锁持有时间限制（adr_007 G3，测量见 `adr_022`）；若实测不达标，备选是 §15 的账户分片评审
- 每个计费请求 3 次同步提交（准入、dispatch、结算），计入 §10 的往返预算，不合并 reserved 与 dispatched
- 软预算告警的 `dedup_key` 只在行仍在 `event_outbox` 时去重，P8 必须把去重迁到 `event_log`（D21）
- 实现者改动准入或结算事务体时必须同步核对 span 断言的语句数；超过 adr_007 上限是新的往返，需要设计评审
