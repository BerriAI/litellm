# ADR 025: 管道插件为编译期 trait 与 webhook，不做动态加载

Status: Accepted **[设计方决定]**

## Context

设计 §14 ADR-008（不是 `adr_008`，后者是 MCP 会话恢复）；设计 §8.6（插件扩展点）、§6.6（`PluginOutcome` 与超时折算）、§8.19、§8.20（webhook 与 CEL）、§11（"post_call/on_stream_chunk 拒绝"一行）。实现位置：`crates/ports/src/plugin.rs`（`Plugin`、`HookSet`、`CallContextView`、`ResponseView`、`ChunkView`、`PluginOutcome`、`PluginError`）、`crates/app/src/plugins/mod.rs`（`PluginChain`、`PluginBinding`）。P3 计划 D20、P-13、E-T18-1、E-T22-1 ⑧、E-T22-2。

旧系统允许用户用 Python 写 callback、custom guardrail 与自定义认证，这些代码在网关进程内执行。本项目零 Python（设计 §2.4），也不希望网关进程执行任何租户代码。动态加载（WASM、dylib）能保留"用户代码在进程内"的模型，但引入 ABI 稳定性、沙箱逃逸面、版本校验与热插拔的完整问题，而全量对等需要的扩展点，用 webhook 与 CEL 都能覆盖

## Decision

**插件是编译期注册的 trait 实现。** `ports::plugin::Plugin` 只有管道 hook：`pre_call`、`during_call`、`post_call`、`on_stream_chunk`，插件声明自己订阅哪些 hook。内置插件（压缩、cache control 注入、拦截类能力）和 webhook 插件都是该 trait 的实现，经由 server 组合根显式注册，不使用 `inventory` 或 `linkme` 之类的隐式注册，也不做动态加载。用户自定义逻辑由 webhook 与 CEL 承担

**`PluginChain` 拥有对插件裁决的全部决定权。** 它负责每个插件的超时，按 `failure_mode`（`FailOpen`、`FailClosed`）折叠插件自身的失败，在 `pre_call` 前后比较上下文而不是信任插件的自述，只交出整条链都接受的值。插件的 panic 在所有 hook 上都被捕获并折入 `PluginError` 路径，`monitoring` 模式的插件永不阻断请求（E-T18-1）。授权比较覆盖历史与参数：principal、group、model、tags 改变时要求重新授权，请求历史或参数改变时链返回 `RequestModified`，管道必须重算准入上界后才能继续，不得静默提交。插件拒绝的状态码限定在 400 至 599，插件给出的 code 与 message 限长、去控制字符，且不得与保留 code 相同。错误与日志不携带插件详情或请求内容

**流式有额外约束。** 流式请求带 `requires_full_response` 的插件在准入前就以 400 拒绝，不做 holdback 缓冲（E-T22-1 ⑥）。`on_stream_chunk` 作用于封装后的 chunk 字节，被拒绝的 chunk 不成帧，提交点处冲出的打开帧同样经插件，拒绝时状态码已是 200，以协议错误结束（E-T22-1 ⑧）

**窄例外：没有事务语义的 port 可以在 test-suite 中实现（D20，P-13）。** P3 没有生产的插件实现（webhook 与内置插件在 P8），因此 `PluginChain` 的语义用 test-suite 中实现 `Plugin` 的测试插件验证。设计 §11 "只有 `Clock`、`IdGen` 可替换"针对的是财务语义的 port（`BillingRepo` 等），这条窄例外只覆盖"没有事务语义、且本阶段没有生产实现"的 port，测试插件只放在 `tests/test_suite`。§11 中"post_call/on_stream_chunk 拒绝"一行因此保持"实现中"，直到 P8 的真实驱动通过

## Alternatives Considered

**WASM 或 dylib 动态加载**。需要稳定的插件 ABI、沙箱与资源限制、签名与版本校验，攻击面远大于 webhook 出站（出站已经统一经 `UrlPolicy`，§8.14），而且 webhook 与 CEL 已经覆盖旧系统的全部用户扩展点

**保留用户 Python 代码执行**。违反零 Python 范围（§2.4），网关进程不应执行租户代码，需要隔离时由独立的 sandbox-runner 承担（设计 ADR-038）

**插件只返回"允许或拒绝"，不允许改写**。压缩、cache control 注入等内置能力必须改写请求，所以改写被保留，但每次改写都受授权比较与准入重算约束

## Consequences

Benefits:

- 插件的失败、超时与 panic 都有唯一的折叠规则，不会因为单个插件拖垮管道或绕过授权
- 没有动态加载，发布产物是单一二进制，插件集合在编译期可审计

Costs:

- 新增内置插件需要重新编译发布，租户不能在运行时安装自己的 Rust 代码，只能用 webhook 与 CEL
- P3 到 P8 之间 `PluginChain` 只被测试插件验证，post_call 与 on_stream_chunk 拒绝的发布矩阵行要到 P8 才能改记"已验收"
