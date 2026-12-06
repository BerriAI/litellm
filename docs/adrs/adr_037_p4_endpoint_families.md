# ADR 037: P4 端点族的形态、服务划分与托管资源

Status: Accepted **[设计方决定]**（P4 计划执行期裁定 E-T1-1 至 E-T27-8 汇总）

## Context

设计 §4.2、§8.15、§8.18 把端点分为 Call、Session、Resource、AsyncJob 四种形态。P3 只落地了 Call 形态（`CallEndpoint`、`CallPipeline`、`PipelineServices`）。P4 要在不复制认证、准入、计费、路由与插件逻辑的前提下加入其余三种形态、Responses 状态、托管资源与 passthrough。实现位置：`crates/app/src/{responses,session,resources,jobs,passthrough}`、`crates/server/src/p4_wiring.rs`。

## Decision

1. **账本编排只有一个入口。** `AdmissionService` 仍是准入与结算的唯一入口。准入事务经 `AdmitEffect` 锁父 Responses（`FOR SHARE`），结算事务经 `SettleEffect` 在同一事务保存 Responses、激活派生资源、登记作业终态并释放额度。`accept_async` 完成 dispatched 到 async_pending，`settle_and_arm` 在一个事务内结算一个回合并武装下一个。`AdmissionService::settle` 的签名因此改变，锁序固定为 operations、responses、accounts。
2. **Responses 由网关自存。** `store=false` 直接调上游，每次请求新 id。`store=true` 的资源、items、events 存 PG，归属按 team 与创建者校验，不存在、已删除、过期、跨 team 与旧系统 id 一律同一个 404。background 只由网关执行，事件逐条持久化，执行者丢失时 operation 转 uncertain，资源转 failed 或 cancelled。
3. **Session 与 passthrough 不是 `CallEndpoint`。** `SessionPipeline` 持有会话许可并按回合武装窗口，`PassthroughService` 与 `PassthroughSockets` 是专用服务，沿用同一 admit、dispatch、settle 生命周期，但不经过 provider 端口与模型路由。P3 没有 `SessionEndpoint` 与 `ResourceEndpoint` 这类 trait，计划里的这些名字以实际类型为准。
4. **托管资源 1:N。** 网关 id 对应每个目标 deployment 上的一份 provider 副本，provider id 用 team 数据密钥封存。创建先写 `creating`，低于最小绑定数则补偿删除，超过重试预算转 `orphaned` 并告警。路由只选有 `active` 绑定的 deployment。
5. **异步作业只有一个轮询者框架。** `AsyncJobPoller` 在每个接收请求的实例上本地运行，不选主，按 `poll_generation` 围栏，终态结算走唯一的 settle-or-abandon 出口。gateway 执行的 batch 经 `ExecutedBatchRunner` 分片准入。
6. **多租户安全判据。** 私有 deployment 缺少自己的凭证时绝不回退到宿主身份或平台凭证。客户端给出的 URL 或文件指针不得原样透传给带网关凭证的上游，客户端文档 URL 只经 public-only 策略。识别类逻辑一律白名单加 fail closed。
7. **WebSocket 认证。** 升级请求的密钥来自头部或 SDK 的 `openai-insecure-api-key.` 子协议 token，其余同头部密钥的查找与限流路径，握手只选无密钥的子协议。
8. **配置键。** 新键按 `[responses]`、`[realtime]`、`[resources]`、`[jobs]`、`[passthrough]`、`[uploads]` 分节，未知键启动失败（退出码 2）。入站体积限制对 multipart 上传与 passthrough 命中请求豁免，其余不变。
9. **passthrough 的请求推导上界。** 声明了解析器而没有 `max_cost_per_request` 的 Anthropic messages 端点，上界由请求本身推导：输入取请求体字节数（假设一个输入 token 至少占一个字节），输出取 `max_tokens`，按目录价计，结算额以该上界封顶并在证据记 `capped_from`。含 `cache_control`、`service_tier`、`inference_geo`、`speed`、provider 自跑工具或没有正数 `max_tokens` 的请求不推导，保持不可界定。
10. **向量库搜索是可计费的准入 operation。** 形态 `VECTOR_STORE_SEARCH`，上界与结算用量都是每个查询字符串一个 `SearchQueries` 加查询文本字节数的 embedding 输入上界。`rewrite_query: true` 或非文本查询不可界定。目录里没有 `SearchQueries` 单价时，硬预算作用域拒绝，其余作用域放行并留待恢复（用户裁定 E-T14b-1）。真实 embedding token 计量推迟到 P9。
11. **同一文件在同一向量库只挂载一次由唯一索引保证。** 冲突映射为 `Duplicate`，再映射为 400 `InvalidRequest`，并发挂载恰有一次成功。
12. **FileCopier 由 files 端点实现，经请求扩展注入。** 只复制调用者拥有的、有 `active` 绑定的文件，字节经与上传相同的检查单分支流式写到向量库的 deployment，字节数与记录不符即删除。副本用 `adopt_binding` 绑定（仅当文件仍为 `active` 且该 deployment 无绑定或只有 `failed` 绑定），任何失败路径都删除已上传的副本。组织私有 deployment 绝不回退到宿主或平台凭证，客户端 URL 与文件指针不进入复制。
13. **删除 team 的级联把 active 托管资源转 `deleting`。** `retire_team` 在软删除 team 的同一事务内把该 team 的 active 资源及其 active 绑定转 `deleting`（`TeamDeleted` 事件落地），provider 侧删除由每实例补偿循环异步完成，成功为 `deleted`，超重试预算为 `orphaned` 并告警，之后 DEK shred 才放行。只动该 team 自己的行，重复执行是空操作，有未决 operation 的 team 在级联前已被 409 拒绝。

## Alternatives Considered

**把 Session、passthrough 做成 `CallEndpoint` 的变体。** 它们没有 provider 端口与模型组，强行套用会让 `CallEndpoint` 的关联函数风格承载与之无关的钩子。

**Responses 沿用旧系统的 Redis 轮询缓存。** 旧实现按整体重写、TTL 过期，无法跨实例续传与精确取消，也无法在执行者丢失时给出结算结局。

## Consequences

Benefits:

- 四种形态共用同一条结算路径，崩溃与断开的结局由 operation 状态决定
- 跨租户与 SSRF 的两条判据在装配层有行为测试与变异覆盖

Costs:

- `AdmissionService::settle` 的签名变化让所有结算调用点同步修改
- 跨实例的托管资源缓存失效没有通知通道，只由 `cache_ttl_seconds` 界定
- passthrough 路由表没有跨实例通知，其他实例的写入在 `route_reload_seconds` 内可见

## 未决项（待用户裁定，未实现）

- provider 内置 passthrough 通配路由（`/openai/{endpoint}` 等）没有目标解析实现
- 已裁定并实现（2026-11-10）：删除 team 的级联把 active 托管资源转 `deleting`（决定 13），因此已删除 team 的资源经补偿删除后 shred 放行。
- 已裁定并实现（2026-11-10）：`FileCopier` 的注入与实现、Anthropic 请求推导上界、向量库搜索计费、重复挂载错误映射，见决定 9 至 12 与设计 §8.18.10 后续回写。
- 已裁定（2026-11-09）：官方 SDK 的 WebSocket 把密钥放在子协议 `openai-insecure-api-key.<key>` 里，所有 WebSocket 路由除头部外也接受该形态（头部优先，精确前缀，空或不一致即 401，握手不回显密钥）。
- 已裁定并实现（2026-11-10）：DEK crypto-shred 由 `deferred_effects` 表加 leader 任务 `dek_crypto_shred` 承担。级联删除在同一事务登记效果，任务在单事务内检查前置条件（team 已删除、无未决 operation、托管资源全为 `deleted` 或 `orphaned`）并销毁 `team_deks` 行，已删除 team 不再生成新数据密钥。剩余边界：组织私有凭证的销毁未实现，其他实例的数据密钥缓存在 300 秒内仍可解密，备份不受影响，见设计 §6.1。
- 已实现（2026-12-06，实现期回写，审计 G4）：组织私有凭证的 crypto-shred 由同一任务处理 `deferred_effects` 的 `org_credential_shred` 效果，在该组织全部 team 的 DEK shred 完成后清空其 `credentials` 行的密文与包裹密钥，见设计 §6.1 回写。
