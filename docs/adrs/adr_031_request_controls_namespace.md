# ADR 031: 请求级控制参数只经 litellm 命名空间与 x-litellm-* 头传入，强类型解析并带静态放行规则

Status: Accepted **[设计方决定]**

## Context

设计 §14 ADR-036；设计 §8.4.1（请求级参数、BYOK、管道位置）、附录 A.3.13（请求级参数清单，旧字段到新参数的迁移表）、§7.1（不支持参数的策略）、§8.9（被拒绝控制参数的指标）。实现位置：`crates/domain/src/controls/{mod,rules,legacy}.rs`（`RequestControls`、`ControlContext`、`ControlError`、`is_never_forwarded`）、`crates/app/src/inference/controls.rs`、`crates/app/src/inference/pipeline.rs`（冻结）。P3 计划 D9、D17、E-T8-1、E-T9-1 ②、E-T19-1、E-T21-1 M3、E-T22-2。

旧系统把网关控制参数与 provider 线协议参数混放在同一个请求体里，靠 `_BANNED_REQUEST_BODY_PARAMS`、根级与 metadata 级的两份不可信字段清单、按 key 或 team 元数据开关放行的字段，以及 `metadata` 同时是 OpenAI 线协议参数和 LiteLLM 控制容器的约定来维持安全。每新增一个 provider 参数或控制字段，都要同步更新这些清单，漏一处就是越权，注释里明确写着漏剥会污染进程全局回调、伪造 agentic loop 状态，或让调用方的超时冷却其他租户的 deployment

## Decision

**控制参数只有两个入口，二者等价。** 请求头 `x-litellm-<name>`（仅标量与逗号列表），或请求体顶层的 `litellm` 对象（官方 SDK 用 `extra_body` 传入）。同一参数同时出现在头与体中且值不同返回 400。`litellm` 对象在转发上游前整体移除，永远不进入 provider 请求，`FrozenRequest.raw` 也不保留含 `litellm`、BYOK key 与未收紧 `max_tokens` 的原始字节

**不再识别散落字段。** 请求体顶层的旧控制字段（`num_retries`、`fallbacks`、`mock_response`、`api_base`、`langfuse_*` 等）作为普通未知参数进入参数支持检查，默认 `reject` 返回 400，错误信息指出后继的新参数名。"漏剥"因此不存在，未知字段要么被参数矩阵拒绝，要么被 deployment 显式 drop。`metadata` 归还线协议，网关元数据放在 `litellm.metadata`。请求标签的白名单就是 key 与 team 的 `allowed_tags`，没有 group 级的第二份（E-T9-1 ②）

**强类型解析与静态放行规则。** `litellm` 对象反序列化为 domain 的 `RequestControls`（`deny_unknown_fields`，未知字段 400）。每个字段带一条静态规则：`Open`（任何调用方可用）、`Narrow`（只能收窄，放宽被拒绝而不是静默截断）、`Capability(c)`（需要 key 或其 team 拥有 RBAC 能力）、`GroupOpt(f)`（需要目标 group 的 `RoutingPolicy` 开启开关）、`Rejected`（任何情况 400）。`priority` 的"放宽"以 `effective_class(team, key, key_allowed, shares) != requested` 判定，因此合法的降级不被拒绝（E-T8-1）。头部专用字段（`x-litellm-min-quality-tier`、adaptive router 模型、agent id、语义过滤头）按类型解析，不忽略。P3 对 A.3.13 的 13.1 至 13.4、13.6 至 13.9 每一行实现解析、放行规则与拒绝，效果的消费方在后续阶段的行记"实现中（解析已验收，效果归 Pn）"（D17）。`RequestControls` 在认证后解析，与 principal、model group 一起冻结，插件只读。fallback 到其他 group 时，`GroupOpt` 类参数按目标 group 重新判定，不满足的参数对该目标失效并写 trace

**安全底线与长度上限。** `is_never_forwarded` 是唯一的头黑名单，管理员白名单也不能突破：逐跳头、`proxy-*`、`x-forwarded-*`、`forwarded`、`via`、`x-real-ip`、`content-type`、`content-encoding`、各云与厂商的鉴权与计费头（`openai-organization`、`openai-project`、`x-goog-*`、`x-amz-*`、`x-ms-*`、`ocp-apim-subscription-key`、`anthropic-api-key`、`cookie2` 等），并拒绝非 token 头名与含 CR、LF、NUL 的值。转发头当且仅当在 deployment 白名单且不在黑名单。长度上限取保守值并失败关闭：`trace.metadata` 不超过 4 KiB，tags 不超过 32 个，单个 tag、`end_user`、`session_id` 不超过 256 字节，超出返回 400。参考实现与 A.3.13 均无规定，这是本项目的设定。`ControlError::Invalid` 只带字段路径，不带值，`Debug` 不打印 BYOK 的 userinfo 与 query。被拒绝的控制参数计入 `litellm_request_control_rejected_total{control}`，未知名一律折为 `other`，不让客户端放大指标基数（E-T21-1 M3）

**BYOK 只支持 `credentials = { api_key, api_base? }`。** 放行规则为 `Capability(byok_request)` 且 deployment 开启 `clientside_credentials`，出站必须经 `UrlPolicy::public_only`，来源与出站目的地绑定，请求自带 `api_key` 时不使用 deployment 存储的凭证，请求凭证永不落库、不写日志、不进缓存键（`adr_026`）

## Alternatives Considered

**继续在请求体顶层识别旧控制字段，并维护更全的拒绝清单**。清单永远追不上新增的 provider 参数，这正是旧系统的失败模式

**用 `metadata` 同时承载线协议元数据与网关控制**。`metadata` 是 OpenAI 与 Anthropic 的线协议参数，混用让转发与剥离无法同时正确

**只提供请求头入口**。结构化控制（`credentials`、`fallbacks`、`response.*`）不适合编码为标量头，官方 SDK 通过 `extra_body` 传结构化值是现成的路径

**给每个控制参数一个运行时开关**。放行规则是静态的、写在类型上，每个字段只有一条，评审与测试可以穷举，运行时开关会让规则分散到配置里

## Consequences

Benefits:

- 新增 provider 参数不需要更新任何控制字段清单，越权只可能发生在 `RequestControls` 的声明里，那是一个可穷举测试的 domain 类型
- 客户端看到的是明确的 400 与迁移提示，而不是被静默忽略的控制字段

Costs:

- 依赖旧顶层控制字段的客户端必须迁移到 `litellm` 对象或 `x-litellm-*` 头，这是 §2.1 明确不兼容旧接口的部分
- `x-litellm-disable-callbacks` 等效果在后续阶段落地的参数，解析已在 P3 验收，消费方必须经本模块解析而不是直接读取原始头（P8）
