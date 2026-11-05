# ADR 028: 候选选择只有一种顺序，cooldown 只有熔断器 FSM 一种模型，二者的规则都在 domain

Status: Accepted **[设计方决定]**

## Context

设计 §14 ADR-017；设计 §8.3（Router）、§6.3（解析与 fallback 重新授权）、§10（热路径往返预算）、§11（算法单一实现、覆盖率 100%）。实现位置：`crates/domain/src/router/{select,strategy,cooldown,health,affinity,continuity,fallback,retry,timeouts,unavailable,error_class,policy}.rs`、`crates/app/src/router/{candidates,health,load,provenance,mod}.rs`、`crates/ports/src/health.rs`（`HealthStore`）、`crates/infra-redis`（共享健康态）。P3 计划 D16、D21、D43、D44、E-T6-1、E-T7-1、E-T15-1、E-T16-1。

旧系统的候选过滤、策略选择、冷却和亲和散落在 `router.py` 与多个 `pre_call_checks` 里，顺序靠调用次序隐含，冷却同时有"allowed_fails 计数"与"熔断"两套近似的状态。顺序不固定会带来具体后果：先做策略再做授权，可能选中调用方无权使用的 deployment；亲和在容量过滤之前，可能把请求钉在已经限流的 deployment 上；连续性域在最后才检查，加密 reasoning 会被送到无法解密它的上游

## Decision

**候选选择的唯一顺序：授权、连续性域、健康与容量、过滤器、亲和、策略。** ① principal 可用的 deployment（授权），② 连续性域限制（有约束时只保留同域，`adr_030`），③ enabled、cooldown 与容量过滤，④ 协议、tags、region、context_window 过滤，⑤ 亲和，⑥ 策略选择。fallback 目标重新执行授权与独立预占。选择是 domain 纯函数，输入是已带上共享健康态与用量的候选快照，输出是候选或不可用原因

**策略集合。** `weighted_random`、`least_busy`、`lowest_latency`、`usage_based`（v1 与 v2，按剩余 tpm 最大排序并跳过已耗尽的部署，rpm 的 `remaining == 0` 边界与参考实现不同）、`lowest_cost`，各自是 domain 函数。随机抽样经 `ports::clock::RandomDraw`（D43），domain 没有 RNG，测试可以给定固定抽样。标签过滤只做"匹配任一"，不移植参考实现的 "default" 标签池与正则标签（E-T6-1）。`least_busy` 的在途数保持实例本地，崩溃不会残留（E-T16-1）

**cooldown 只有熔断器 FSM 一种模型。** 每个 deployment 一个熔断器（`Closed`、`Open`、`HalfOpen`），迁移函数、触发规则（`should_cooldown`）与租户归因（`cooldown_scope`）都在 domain，app 只读写共享状态。共享状态存 Redis，Open 到期后由 `SET NX` 取得唯一探测权的实例放行一个真实请求。候选因冷却被滤光的组按限流处理，计入 `all_rate_limited` 并返回 429，与触发冷却的原因无关，禁用与冷却混合的组按 503（E-T6-1）。重试类别默认包含 `Auth`（401、403），connect 超时默认 5 秒，与参考实现对等（E-T9-1）

**亲和读取与限流脚本并发发出（D21）。** 亲和映射读取（`HealthStore`）与准入第 3 步的限流脚本（`RateLimiter`）是两个不同 port，经 `tokio::join!` 并发发出，而不是放进同一个 Redis pipeline。往返仍是 1 轮，满足 §10 的预算。并发性在管道层观察

**fallback 链取替代而不是拼接。** 分类链（context_window、content_policy）非空时只用分类链，为空才用通用链，`BadRequest` 无 fallback，每组只尝试一次（E-T7-1）。重试的抖动因子在封顶之后相乘，`Retry-After` 只作下限，预算判定为严格的 `now + ceil(delay) < deadline`

## Alternatives Considered

**让亲和先于容量过滤，以提高上游 prompt cache 命中率**。命中率提升的前提是目标仍可用，亲和目标不在 ③④ 之后的候选集里时应当被忽略并在选出新目标后更新映射，否则会把请求钉在冷却或限流的 deployment 上

**cooldown 同时保留 allowed_fails 计数器与熔断器**。两套状态对同一个 deployment 给出不同结论，测试要覆盖两者的交互。`allowed_fails` 保留为熔断触发规则的参数，而不是第二套状态机

**把亲和读取并入限流 Lua 脚本或同一个 pipeline**。两者是不同的 port（`HealthStore` 与 `RateLimiter`），放进同一个 pipeline 要让其中一个 port 了解另一个的键空间与失败语义，而并发发出两个调用同样只有 1 轮往返

**候选选择放在 app 层，按需组合各步骤**。步骤顺序会随调用点分叉，无法用 100% 覆盖的 domain 测试固定

## Consequences

Benefits:

- 选择顺序、冷却触发与重试规则是可表驱动测试的纯函数，覆盖率可以做到 100%（§11）
- 授权先于一切，连续性域先于健康过滤，不会出现把请求送到无权或无法解密的上游

Costs:

- 每次路由需要读取共享健康态与用量（与状态同批读取，共用 1 秒本地缓存），陈旧窗口最长约 1 秒，健康态是建议性的
- 多实例下部署级熔断依赖 Redis，Redis 不可达时沿用上一次已知状态（无则视为健康）并按每键可达性变化记 WARN
