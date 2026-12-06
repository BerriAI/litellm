# ADR 024: 协议族加显式桥接，不用 OpenAI chat 作为中枢格式

Status: Accepted **[设计方决定]**

## Context

设计 §14 ADR-002；设计 §7.1（协议族与桥接）、§7.5（网关级桥接矩阵，唯一权威表）、§5.3（大请求体只解析一次）、§11（桥接器测试）。实现位置：`crates/protocol/src/{chat,messages,responses,completions,embeddings,generate_content,interactions,a2a,models,extra,nullable}.rs`、`crates/app/src/bridge/{b1..b9,select,lossy}.rs`（b10 已按 ruling 72 删除）。P3 计划 D18、D19、E-T3-1、E-T4-1、E-T4-2、E-T12-1、E-T13-1 至 E-T13-3。

旧 LiteLLM 把所有请求先转成 OpenAI chat 再转成目标格式。这是一个 hub 模型，信息经过中枢必然有损：Anthropic 的 thinking `signature`、`cache_control` 的 TTL、Responses 的 reasoning item 与 `previous_response_id` 语义、Gemini 的 `thoughtSignature` 都没有 chat 中的对应字段。两个协议族本来可以直接对应（messages 与 Bedrock Invoke 的 Anthropic 形态完全一致），经 chat 绕一圈却两次丢信息。旧系统的 responses 到 messages 就是先 B5 再 B1 的链式调用，损失叠加

## Decision

**每个协议族有自己的强类型，provider 原生实现它真正支持的协议。** `litellm-protocol` 为 chat、messages、responses、completions、embeddings 定义完整类型，为 generateContent、interactions、a2a 只定义桥接器 B8 至 B10 需要的请求与响应子集（D19；B10 已按 ruling 72 删除，a2a 子集现只服务 §8.23.7.1 文本契约），未知字段保留在 `extra`。该 crate 只依赖 `util`，不含业务语义。线格式以官方文档与设计为准，不得自造字段（E-T4-1）。按 §5.3 只解析一次：大字段保持 `Box<RawValue>`，需要判别的结构先读 `type` 再从文本构造，`RawValue` 不放进 internally tagged 或 untagged 枚举（E-T3-1、E-T4-1）。上游缺失的 usage 计数保持 `Option<u64>`，可选字段的显式 `null` 在响应方向原样保留，网关不对客户端编造计数

**协议不匹配时走 `app::bridge` 的显式桥接器。** 七个对话类协议之间原定 18 个桥接器（B1 至 B10；按下文 ruling 72 删除 B10a–c 后为 15 个，B1 至 B9），每个是一对纯函数（请求方向、响应与流方向）加有损字段表。桥接器对每个源字段给出 `Exact`、`Mapped`、`Lossy`、`Unsupported` 之一，`Unsupported` 按 deployment 的 `unsupported_params` 处理（`reject` 返回 400 并给出字段名，`drop` 丢弃并写 `x-litellm-dropped-params`），`Lossy` 照常转换并写 trace 与 `litellm_bridge_lossy_total{bridge, field}`（R5）。provider 适配器不含任何跨协议桥接代码，桥接器放在 app 是因为它需要 domain 的 `Usage` 归一化与有损字段记录。必然导致上游 400 的映射一律在请求方向修正，不留给上游报错（E-T12-1）

**[用户裁定 2026-12-06：ruling 72]** B10 a2a↔chat 桥接已删除，现为 15 个桥接器（B1 至 B9）。a2a 不是桥接源协议，A2A 请求只进入 `AgentCaller`，a2a→chat 由设计 §8.23.7.1 的文本契约实现（设计 §7.5.2 矩阵后条目）。

**测试拆成两半（D18）。** 请求方向（客户端请求到目标请求、有损报告、R5 的 reject 与 drop）用本项目编写的客户端请求在 Part A 测试。响应与流方向只能用真实上游录制测试（设计 §7.5.5），归 Part B 的 Task 40。这不是降低要求，而是把"真实录制"约束放在它能约束的东西上，即上游字节

## Alternatives Considered

**以 OpenAI chat 为中枢**。信息经中枢两次有损，且新增任何协议都要同时写到 chat 与从 chat 的两个方向，桥接数量与协议数量同阶，却无法表达 chat 没有的语义

**让 provider 适配器各自实现跨协议转换**。同一个 B1 会在 anthropic、bedrock、vertex 三处各写一份，有损字段表分叉，新增 provider 的成本变成协议数量的倍数

**用动态映射表或配置驱动字段转换**。字段映射带语义（档位换算、system 合并、tool id 规范化），声明式表达能力不足，且不能用类型系统保证每个源字段都被分类

## Consequences

Benefits:

- 同族调用零桥接，常见组合（chat 到 chat、messages 到 messages）不经过任何转换
- 每个桥接器的有损字段集中在一张表里，可以逐行测试，也可以经指标看到真实的有损频率

Costs:

- 15 个桥接器（原定 18 个，ruling 72 删除 B10a–c）的代码量与测试量远大于一个中枢加两个方向的做法，Part A 只验证请求方向，响应与流方向要等录制才能验收
- `litellm-protocol` 对 generateContent、interactions、a2a 只有子集，完整端点类型随 P4、P9 扩展同一模块时需要保持向后兼容
