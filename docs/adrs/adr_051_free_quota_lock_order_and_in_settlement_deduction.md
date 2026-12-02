# ADR 051: 免费额度的扣减在结算事务内、按固定锁顺序进行

Status: Accepted **[设计方决定，控制方签字，用户可否决]**（无设计 ADR 编号，同 `adr_034`；原编号 037 与 `adr_037_p4_endpoint_families` 同号，2026-12-02 改为 051，见设计 §14）

## Context

设计 §8.2（锁顺序把 `free_quota_counters` 排在 `budget_accounts` 之后）、§8.23.9（搜索与免费额度）、§6.4（服务单位）；计划 P5 的 OD-14 与 Task 4。免费额度的扣减量决定结算金额，而结算金额又进入账户 delta，§8.2 约束的是加锁顺序，不是数据依赖，`settle.rs` 头注释写明账户 delta 在账户锁之后计算，两者在含免费额度 claim 的结算里相互冲突

## Decision

含 claim 的结算在 `lock_operations` 之后、`lock_accounts` 之前，按主键锁定免费额度计数行（只对非终态行加锁与扣减），折扣之后再计算金额，顺序是①②④③，无环：只有结算事务拿计数行，拿了它之后只拿账户锁，没有事务先持有账户锁再请求计数行，准入事务不拿计数行。设计 §8.2 与 §8.23.9 各补一句，`concurrency.rs` 既有用例不受影响，另补含 claim 的交错用例

## Alternatives Considered

- 保持原顺序 ①③④，在结算的 S2 之后追加 S2b 锁计数行，再回改 Applied 金额、usage event 与 `SettleOutcome`：改动面大，三处金额必须一致，不采用
- 把免费额度放到准入阶段扣减：准入的上界与结算的实际量不同，会在回退时产生两次修正，不采用

## Consequences

结算事务多持一类行锁，只有结算路径受影响，准入路径的锁集合不变；免费额度的折扣在结算金额里一次算定，账本、usage event 与 `SettleOutcome` 看到同一个数。搜索路由不使用免费额度（§8.23.9），本批搜索适配器不调用 claim
