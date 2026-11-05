# ADR 027: 桥接可达性按矩阵推导，单跳、禁止链式，对话中途的有损 fallback 默认禁止

Status: Accepted **[设计方决定]**

## Context

设计 §14 ADR-016；设计 §7.1（桥接规则）、§7.5.1（R1 至 R5）、§7.5.2（矩阵）、§8.3（候选选择第 ④ 步的协议过滤、fallback 重新授权）。实现位置：`crates/app/src/bridge/select.rs`（目标选择）、`crates/app/src/router/candidates.rs`（协议过滤）、`crates/app/src/inference/attempt.rs`、`crates/api-http/src/error.rs`（`BridgeUnavailable` 映射）。P3 计划 D18、E-T12-1、E-T21-1 S2、E-T24-1。`adr_024` 决定了桥接器存在及其形态，本 ADR 决定哪些组合允许发生。

允许任意长度的链式桥接，等于把 hub 模型藏在运行时：每多一跳，有损字段累积一次，而且字段表无法描述链的整体行为。旧系统中 generateContent 打到 responses-only 模型就是经 chat 的链式转换。另一类风险来自 fallback。对话进行到一半时，请求历史里可能已经含有 thinking `signature`、加密 reasoning 或 provider 专有 item，fallback 到一个需要有损桥接的目标，会丢掉这些状态而继续让模型回答，结果难以察觉地变差

## Decision

**一次调用最多经过一个桥接器（R3）。** 矩阵中没有直接桥接的组合，该 deployment 视为不支持此协议，从候选集剔除。外围协议（text_completion、generateContent、interactions、a2a）只作为源协议，不作桥接目标（R2），原生协议若是外围协议的适配器，必须同时实现一个核心协议，这类适配器内的实现计入能力声明，不算桥接

**原生优先，其次按源协议偏好选目标（R1、R4）。** deployment 原生支持客户端协议时不桥接。原生支持多个核心协议时，按矩阵给出的偏好顺序选择损失最小者，选择结果写入 trace。偏好顺序是表，不是按 deployment 配置的开关

**需要桥接的目标只排除该部署。** 一次调用的某个候选需要桥接而桥接不可用时，只把该 deployment 排除并继续选择，不使整次调用失败（E-T21-1 S2）。所有候选都被排除且原因是桥接不可用时，响应为 501，`server_error`，code `bridge_unavailable`，501 不带 `Retry-After`，因为这个条件是永久的（E-T24-1）。桥接转换本身遇到畸形输入映射为 400

**对话中途的有损跨协议 fallback 默认禁止。** 请求历史含 thinking signature、加密 reasoning、provider 专有 item 时，fallback 到需要有损桥接的目标会被跳过，group 可以显式开启"允许有损 fallback"。该规则对全部桥接器生效

**`n > 1` 不允许 drop。** 目标协议不支持 `n` 时（如 messages），`n` 一律 400，桥接器不得静默返回 1 个 choice

## Alternatives Considered

**允许链式桥接，用有损字段表的并集描述**。并集会把"经 chat 绕一圈"的损失变成不可见的常态，新增协议时可达组合爆炸，测试无法穷举

**fallback 时总是允许有损桥接**。多轮会话的状态在 fallback 后静默消失，客户端看到的是质量下降而不是错误，违反"有损必须可见"的原则

**把桥接不可用映射为 400**。这个条件由部署配置决定而不是客户端请求，400 会让客户端误以为自己的请求有问题，也会被 SDK 当作不可重试的客户端错误而掩盖运维问题

## Consequences

Benefits:

- 每个调用的转换损失只来自一个桥接器的字段表，可以用 `litellm_bridge_lossy_total` 观察
- 候选集的协议过滤是静态可推导的，Router 不需要在运行时探索转换路径

Costs:

- 某些理论上可以经两跳到达的组合（例如 interactions 到只有 messages 的 deployment 以外的目标）直接不可用，需要新增直接桥接器才能支持
- 默认禁止有损 fallback 会让部分请求在主 deployment 全部不可用时返回错误而不是降级答复，运维需要为这类 group 明确选择是否允许
