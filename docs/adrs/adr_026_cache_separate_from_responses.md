# ADR 026: 推理缓存与 Responses 资源分离，命中逐次授权，输出检查先于发送

Status: Accepted **[设计方决定]**

## Context

设计 §14 ADR-015；设计 §8.5（响应缓存）、§8.15（Responses 状态存储）、§8.13（team 级 DEK）、§8.6（输出插件）、§11（缓存授权与 Responses 缓存行）。实现位置：`crates/ports/src/cache.rs`（`CacheStore`、`CacheKey`、`CacheEntry`）、`crates/infra-cache-memory/src/lib.rs`（L1）、`crates/infra-redis`（L2）、`crates/app/src/cache/{mod,key}.rs`（`ResponseCache`、缓存键与授权）、`crates/app/src/secrets`（`TeamSealer`）、`crates/app/src/inference/pipeline.rs`（缓存先于路由）。P3 计划 D41、E-T14-1、E-T19-1、E-T22-1 ⑥、E-T22b-1。

两个问题容易混在一起。其一，缓存的是"可复用的推理结果"，而 Responses 是有生命周期、有所有者、有删除语义的网关资源，每次请求都必须生成新的 `resp_` id 与 `created_at`，删除一个 response 不能影响另一个同内容的资源。其二，同 team 的两个 key 权限不同（X、Y 与仅 X），第一个 key 的请求 fallback 到 Y 并写入缓存，第二个 key 若直接命中，就读到了自己无权使用的模型的输出。缓存命中还会绕过上游调用，因此任何依赖"上游调用前后的检查"的约束都要在命中路径上重新成立

## Decision

**缓存只保存可复用的推理结果，不保存完整 HTTP 响应或 Responses 资源。** 可缓存 chat、messages、embeddings 以及 §8.15 允许重建的 Responses 文本结果。失败、partial、工具副作用、无法独立重放的 provider 状态与 reasoning 项不缓存。命中后走与未命中相同的输出插件、当前请求字段封装和资源创建，每次生成独立的 response id 与 metadata。流式请求在 P3 不读不写缓存，因为还没有把 chunk 聚合为完整响应的聚合器（E-T22-1 ⑥）。续写拼接而成的响应来自两个 deployment，不满足单一来源授权记录，因此不写缓存（`adr_029`），这条绊线在流式缓存写入出现时仍必须成立

**缓存默认关闭，按 model group 显式开启。** 对 `temperature > 0` 等非确定性请求默认缓存语义上是错的，由管理员按组判断。`CachePolicy` 是 domain 类型，jsonb 列只经它读写。零 TTL 按"不可缓存"在调用方处理，不调用 `put`（E-T14-1）

**缓存键只剔除确认仅影响投递的字段（E-T19-1）。** 键由规范化请求、protocol、`model_group_id`、路由配置版本与插件策略版本的 canonical JSON 摘要构成，namespace 按 team 隔离。`litellm` 对象中只有 `cache`、`trace`、`metadata`、`spend_metadata`、`logging`、`end_user`、`session_id`、`timeout`、`stream_timeout`、`keepalive_seconds`、`priority`、`num_retries` 不进键，其余一律进键（`drop_params`、`drop`、`upstream_headers`、`response.*`、`search_tool`、`deployment_id`、`region`、`tags`、`fallbacks*`，以及只出现在请求头的 `semantic_filter*`、`min_quality_tier`）。`credentials` 永不进键。携带 `credentials`、`mock`、`fault_injection` 的请求既不读也不写缓存。控制项不同的请求因此不共用条目，命中率下降，换取没有跨主体的缓存投毒。插件影响结果的值走摘要中专用的类型化槽位，不与客户端 body 同命名空间

**命中逐次授权。** 条目保存 `requested_group_id`、`served_group_id`、`deployment_id` 与该次 fallback 路径上需要授权的模型组。每次 L1 或 L2 命中后，都按当前请求的 principal 与配置快照重新检查这些组的 `allowed_models`、grants、租户归属与 deployment 的可用配置，并复核 pinned 的 `deployment_id`、`region`、`tags`，使用与 Router 相同的授权规则。来源记录缺失、资源已删除或禁用、当前权限不满足时视为 miss，不返回条目内容。team 隔离与配置版本不能替代逐请求授权

**L2 加密在 app 层，存储只存不透明字节（D41）。** `CacheStore` 的 `CacheEntry.payload` 是不透明字节，L1 进程内存中为明文，L2 Redis 中为 `app::secrets::TeamSealer` 用 team 级 DEK 加密的密文。Redis 中不保存明文提示与输出，infra-redis 也不需要持有任何团队密钥。`CacheEntry.ttl_s` 在 `get` 时是剩余存活秒数，L2 命中提升到 L1 时不会使存活期翻倍（E-T14-1）

**输出检查先于发送，写缓存晚于账本提交。** 缓存保存的是输出插件处理前的可复用结果，存储前按组织数据保留规则限定条目 TTL（见 Consequences），每次命中仍执行当前输出插件。只在输出检查与账本提交成功之后写缓存，对已存在的结算结果（`SettleOutcome::Existing`）不写，缓存写失败不影响已提交结果。命中产生独立的零费用 operation 与 UsageEvent，`cache_hit = true`，非命中的 LLM 结算写 `cache_hit = false` 并带 group id

## Alternatives Considered

**把 Responses 资源直接当作缓存条目**。命中会复用 id、时间戳与 metadata，删除语义无法成立，也无法保证已删除的父 id 不能经缓存继续引用

**缓存键整体丢弃 `litellm` 对象**。控制项（例如 `drop_params`、`region`、`response.*`）会改变上游请求或响应形态，不进键意味着一个主体的控制设置会污染另一个主体的命中

**命中后只靠 team 隔离与配置版本，不重新授权**。同一 team 内权限不同的两个 key 之间仍会泄漏 fallback 目标的输出

**L2 由 infra-redis 自己加密**。infra-redis 需要依赖团队 DEK 的来源，把 infra 之间的依赖拉乱，且加密点会有两处

## Consequences

Benefits:

- 缓存命中不会让任何主体读到其权限之外的模型的输出，撤销 grant 或禁用来源 deployment 后条目立即失效
- 加密点只有 app 层一处，两级缓存与存储后端都不接触明文密钥

Costs:

- 命中需要一次额外的授权检查，换取不泄漏
- 缓存键更保守，带不同控制项的相同请求不共用条目，命中率下降
- 组织数据保留以缓存条目 TTL 上限的形式生效（用户决定，2026-11-05）：写入时取缓存 TTL、组织请求日志保留期与 team 的 body_retention_days 三者的最小值，保留期为 0 即不缓存，读取时不再检查。该规则由 P3 Task 45b 接入，在此之前 P3 的缓存写入不受保留设置约束
