# ADR 052: 平台子调用只有三条入口，任何入口都不跳过准入与硬预算

Status: Accepted **[设计方决定，控制方签字，用户可否决]**（设计 ADR-034 的平台部分；P9 计划 D3、D12、D14，Task 5、5b、56；本记录写于 2026-12-02，记录的是已在代码里的决定，不是新决定）

## Context

平台特性（guardrail、智能路由分类器与 embedding、语义缓存 embedding、RAG 的 embedding 与 rerank、compaction、skills 搜索、agents 搜索、policy template assist、harness）都要在主调用之外再调用模型。旧系统让这些调用走各自的捷径，其中 guardrail 在内部调用时剥离预占，等于免费且不受硬预算约束。设计 §8.18.8 与 §8.23 通用约定要求每个子调用都是独立的 billing operation，经 §8.2 准入并按 §8.7 结算。

依据：设计 §8.18.8、§8.23 通用约定"子调用"、§8.24.8 子调用计费、§6.4（`origin`）；ADR-021（`adr_021`：fan-out part 与批次准入）。

## Decision

子调用只有三条入口，没有第四条：

1. `CallPipeline::run_internal`（`crates/app/src/inference/pipeline.rs:456`）：独立请求，作为调用者、作为父 operation 的子，**只跳过认证**；闸门、准入、预算与限流照常，调用方请求的 guardrail 不在该调用上再跑一遍。
2. 附属 operation（`AttachedPlan`，`crates/app/src/inference/attached.rs`）：在冻结阶段（§4.2 第 2 步）确定，与主调用同一准入事务预占，pre-call 的先执行，其余随主调用，全部在结算主调用的同一事务里结算。计划 D3 写作 `SubCallRunner::attached`，代码里没有这个名字：附属 operation 的执行体由 `AttachedPlan::freeze` 与 `expand`（`attached.rs:149`、`231`）和各使用者的执行路径承接，本记录以代码为准.
3. 同请求 part（`SubCallShape::SamePart { part_index }`，`crates/app/src/subcall/runner.rs:83`）：同一 `request_id` 下递增 `part_index` 的 operation，请求作为一个整体结算，每个 part 各有用量事件。part 0 是请求自己的 operation。

由此固定的规则：

- 子调用一次尝试、无 fallback、不流式，受超时与父请求的 deadline 和取消约束（`SubCallOpts` 只开放 `timeout` 与 `shape`）。
- 准入被拒的失败与其他失败分开（`SubCallError::BudgetDenied(AdmissionFailure)`），调用方决定"被拒"对自己意味着什么，永远不在 runner 里吞掉。
- 维护类 embedding（路由表、skills、agents 的写入）以 `SubCallParent::system` 为父，全局资源计 `platform-system`，私有资源计 `org-system`（D12）。
- 插件在准入之后运行，没有附属 operation 替它结算，所以插件内的模型调用（compression 的 embedding 打分）走按调用者计费的子调用（`UsageOrigin::Compaction`，`crates/app/src/plugins/runtime.rs:116`），不走 `embed_unbooked`：未入账的 embedding 等于免费。
- `embed_unbooked` 与 `rerank_unbooked` 只用于已有附属 operation 随请求一起准入的场景，调用方对金额负责（`crates/app/src/mcp/semantic_filter.rs:674`）。
- skills 的代码执行循环与 compression 的检索重跑循环复用 P7 的同请求 `part_index` 机制，不另造循环框架（D14）。

## Alternatives Considered

- 允许内部调用剥离预占（旧系统做法）：子调用不受硬预算约束，不采用。
- 子调用作为插件：插件不能改 `model`，也看不到准入，不采用。
- 每个特性自带"内部 HTTP 调用"：绕过 `CallPipeline` 的授权与账本，不采用。

## Consequences

所有附属与子调用的钱都经账本，`origin` 与 `role` 标明来源，`requests` 指标只数 `origin = user`。代价：每个子调用占一次准入，P99 受 §10 的关键路径预算约束；超过 `part_index` 范围的递增由调用方负责。

当前状态（树 `989c3bd317`，未编译未运行）：入口 1 与 3 的类型与调用点见上；智能路由的分类器、embedding 与 adaptive 反馈的运行时接线属 `feature/smart-routing-runtime`，**pending lane**。
