# ADR 038: 非对话服务由 spec 的 `[services.*]` 声明，非 OpenAI 形的由编译期注册表里的 native 实现承接

Status: Accepted **[设计方决定，控制方确认]**（无设计 ADR 编号，补充 `adr_032`；编号待控制方确认）

## Context

设计 §7.4.2（`[services.*]` 与 `native`）、§7.4.6、§7.3.8；`adr_032`（声明式 provider spec）。很多 provider 同时提供 rerank、转写、语音、图片、搜索、文件与批处理，它们的线格式或是 OpenAI 或 Cohere 形，或完全不同。`adr_032` 只覆盖对话类协议，每个非对话端点各写一个适配器会重复传输、用量与费用上界的处理

## Decision

spec 用 `[services.<name>]` 声明服务及其计量单位（`units`），端点路径写在 `[endpoint.paths]`。OpenAI 或 Cohere 形的服务由通用适配器直接执行。线格式不同的服务在 `[services.<name>] native = "<id>"` 引用一个编译期注册的 `ServiceImpl`（`infra-providers-core::native_services::SERVICE_IMPLS` 的 `phf` 表），实现只做 JSON 到 JSON 的请求与响应映射，不接触传输、限流、计费与路由。内置 spec 才能引用 native 实现，校验期核对引用已注册。搜索类按 `json_search` 的一张表声明查询字段、数量字段与上限、可透传字段、固定字段与结果指针，表外字段在发送前拒绝，所以一个按查询次数计的平价单位不会被让厂商自己价格升高的字段绕开

## Alternatives Considered

- 每个非对话端点一个独立适配器：重复传输与计费处理，每份复制都可能各自漏掉费用上界
- 把服务映射放进运行时加载的脚本或配置：违反 §2.4（不执行用户代码），也绕开编译期校验

## Consequences

新增一个服务只改 spec 与（必要时）一份 native 实现与注册行；引擎不能表达的线形态（multipart 的非 OpenAI 形、返回 URL 的轮询、XML 请求体、websocket、查询参数轮询）不会被偷偷塞进 native 实现，它们是登记的"未实现"，扩引擎需另行裁定
