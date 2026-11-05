# ADR 035: G3 在 P3 的延迟测量使用省略 P4、P5 端点的后台负载，其结论是临时结论并须重测

Status: Accepted **[设计方决定]**（P3 计划执行期裁定 E-T31-1、E-T31-2、E-T31-3）

Supersedes in part: adr_022（"含 HTTP 项的延迟两项在 P3 以 k6 测量"一段的测量条件）与 adr_007 §4（G3 后台负载）、§5（预热与取样）中与本 ADR 冲突的部分。adr_022 与 adr_007 的其余内容不变

## Context

无设计编号（与 `adr_007`、`adr_022` 一样冻结的是计划阶段的门槛与方法）。依据：设计 §10、§11、§13 门禁 3；`adr_007` §4、§5、§7（方法变更须经 ADR）；`adr_022`（G3 延迟两项在 P3 由 k6 测量）；P3 计划 D31、E-T31-1 至 E-T31-3；路线图 P3 节 G3 条目。实现位置：`xtask`（`bench-upstream`、`ttfb-probe`、后台负载与 outbox 注入的纯逻辑）、`tests/test_suite/bin/bench_outbox.rs`、`xtask/bench/g3_hot_account.js`。

`adr_007` G3 的后台负载包含 Background Responses、Resource、AsyncJob 与并行 realtime 会话。这些端点在 P4、P5 才存在，P3 的网关没有对应的路径可以施加负载。`adr_007` 规定测量方法的变更必须经 ADR，不能在测量时静默改变

## Decision

**P3 的 G3 延迟测量用降级的后台负载运行。** 热点组织与其他组织各自运行 chat 负载，另有 outbox 注入器，数值与推导见路线图 P3 节"P3 的测量方法偏差"一条，本 ADR 不重复数字。省略的端点族份额以 chat 负载代替，并行 realtime 会话省略。outbox 注入器是 `bench_outbox`（test-suite 的 `[[bin]]`，与 `bench_hot_account` 并列），只写入显式 `--db-url` 指定的基准库，拒绝维护库与非基准库，不得缺省取测试环境。xtask 不含 sqlx `query!`，只保留参数解析、目标库检查与速率计算等纯逻辑

**P3 的结论是临时结论。** 在 P4、P5 端点就绪后，最迟在切换前（§13 门禁 3），以 `adr_007` 原文的完整混合负载重测，重测结果取代 P3 结论。重测失败的处理规则仍按 `adr_007` §7。P3 的临时结论通过不构成 G3 延迟两项的最终通过

**测量口径在首次测量前冻结。** 探针对失败与超时按无穷大延迟计入分位数，原始样本随报告保存，分位数按 nearest-rank，使用 keep-alive 连接池，计时从计划的 tick 时刻起算以消除 coordinated omission。k6 的完成率阈值按扣除预热后的稳态窗口计算，失败迭代不算完成。离线计算只取 `scenario=sample` 的样本，直连基线只取 `scenario=direct_stream`，预热样本丢弃。流式 overhead 增加直连 mock 的流式测量。两个上限公式都用 p50 的 H，不得代入 p99 的 H

## Alternatives Considered

**等 P4、P5 端点齐全后再首次测量 G3 延迟**。`adr_022` 要求在 P3 首个端到端路径可运行时测量，等待会让延迟类问题很晚才暴露

**在 P3 临时搭建 P4、P5 端点的假负载**。没有对应的生产路径，测得的数值不代表真实网关，也违反"不伪造"原则

**静默省略后台负载并把结果当作最终结论**。违反 `adr_007` 对方法变更的要求，并会让未经完整负载验证的结论进入切换决策

## Consequences

Benefits:

- G3 延迟两项在 P3 就能得到早期信号，失败时返工范围仍然较小
- 偏差、临时性与重测时点有正式记录，切换前不会误把临时结论当最终结论

Costs:

- G3 延迟要测量两次，P4、P5 之后的重测仍可能失败并阻塞切换
- P3 的临时结论对 Background Responses、Resource、AsyncJob 与 realtime 的争用没有覆盖
