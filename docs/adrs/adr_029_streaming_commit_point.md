# ADR 029: 流式提交点为第一个携带内容的事件，此前缓冲元事件并允许重试，开启时提交点后可换 deployment 续写

Status: Accepted **[设计方决定]**，提交点之后的中途续写为 **[用户决定]**（2026-11-02，P3 计划 P-18，"P3 就实现"），其细节为 **[设计方决定]**（D46）

## Context

设计 §14 ADR-018；设计 §8.3（流式提交点）、§8.4（客户端断开、流式 usage）、§8.5（续写响应不写缓存）、§8.7.1（结算依据矩阵）、§11（提交点前后失败行）、附录 A.3.6（continuation_prefill）、A.3.13.1（`fastest_response`）。实现位置：`crates/domain/src/router/{commit,continuation}.rs`（`EventKind`、`CommitAction`、`continuation::eligible`）、`crates/app/src/inference/{stream,continuation,hedge}.rs`、`crates/infra-providers-core/src/stream.rs`。P3 计划 D2、D39、D46、P-18、E-T5-2、E-T22-1、E-T22-2、E-T22b-1、E-T22c-1。

流式响应一旦把第一个内容 chunk 写给客户端，HTTP 状态码已经是 200，客户端也已经开始消费，网关就失去了"换一个上游重来"的机会。但很多上游失败发生在内容之前，例如 Anthropic 先发 `message_start` 再发 `overloaded_error`。如果把任何字节都视为提交，这类失败就只能原样暴露给客户端，而它们本来完全可以重试或 fallback。反过来，提交之后的失败，不同协议有各自的流内错误写法，处理不当会让官方 SDK 把一个失败的流当成成功完成

## Decision

**提交点是第一个携带内容的事件，即文本、tool call 或 reasoning 的 delta。** 在此之前，`message_start`、`ping`、`response.created` 等元事件由网关缓冲，不写给客户端，因此提交点之前的上游失败仍可重试或 fallback，重试时被缓冲的元事件整体丢弃。事件分类（`Meta`、`Content`、`Usage`、`Error`、`Terminal`）与动作（`Buffer`、`FlushAndEmit`、`Emit`、`Drop`）是 domain 的状态机，适配器与管道共用同一个 `carries_content` 判定（由 protocol 类型给出）。首个 token 时间 `ttft` 只由内容事件满足，Anthropic 的 `ping` 不能满足 ttft（E-T5-2）。chat 流的 `finish_reason` chunk 之后还有 usage chunk，因此它不是终结事件（E-T22-1 ③）

**提交点之后上游失败，按协议写错误后结束，不重试，不 fallback。** Anthropic messages 写 `event: error`，Responses 写 `response.failed`，OpenAI chat 因协议没有流内错误事件，写一行 `data: {"error":{...}}` 后关闭连接，不发 `[DONE]`。结束标记 `[DONE]` 在结算确认之后才写（`adr_020`），结算失败时写协议错误而不写 `[DONE]`。先 drop 上游流再结算再写错误帧，因为适配器不读取上游取消令牌，drop 是唯一的上游取消。向客户端写出设有超时，写阻塞超过 `stream_write_timeout` 视为客户端已离开，避免长期占用票据、预占、并发许可与上游连接（E-T22-2）

**`mid_stream_continuation` 为 group 级开关，默认关闭，请求不能开启（D46）。** 开启且 domain `continuation::eligible` 全部满足时，上游失败不以协议错误结束，而在另一个 deployment 上以已写出的文本作 assistant 预填继续，客户端看到一条不中断的流。资格要求已写出纯文本且非空，没有写出 tool call、reasoning、音频、图片、annotations 或 server tool 块，错误类别为 `RateLimited`、`Overloaded`、`Server`、`Timeout`、`Connection`，请求不约束输出，没有 blocking `post_call` 或 `requires_full_response` 插件，收紧后的输出上界减去已写出 tokens 仍大于 0。候选先取同组其余 deployment（排除失败者），再取 group 的 fallback 链（重新授权，连续性域规则不变），只保留 `Capabilities.assistant_prefill` 为真且目录 `supports_assistant_prefill` 为真的 deployment，经桥接的目标不可用（`adr_027`）。续写次数有显式上限（默认 2），已尝试过的 deployment 跨次累积排除，不得出现 A 到 B 再到 A 的往返。续写耗时计入剩余 `request_budget`，计为一次 fallback attempt

**续写的账本与拼接规则。** 被切断的 attempt 按 `PartialEvidence` 结算，续写是新 attempt、新 operation，独立 `admit`、`dispatch`、结算，输出上界取收紧后的上界减去已写出 tokens，账本规则与事务语句数不变。续写的 chunk 沿用首个流的 `id`、`created` 与唯一的 role delta，丢弃预填回显与重发的末尾空白，客户端要求 usage 时末尾 usage 为各 attempt 账本用量之和，结束 chunk 之前先输出拼接缝上残余的文本。没有候选、续写准入被预算或限流拒绝、续写 attempt 在写出内容前失败时，仍按原错误以协议错误结束。续写拼接的响应不写缓存（`adr_026`）。P3 支持的客户端协议为 chat 与 messages，responses 随 `/v1/responses` 在 P4

**对冲（`fastest_response`）复用提交点作为胜负判据（D39）。** 对冲 attempt 各自有独立 operation 与预占，首个越过提交点者胜出，落败者先 drop 流，再按计费语义结算（流式落败者 `PartialReason::HedgeLost`，非流式在开连接中被取消者为 `NoEvidence`，见设计 A.3.13.1）

## Alternatives Considered

**任何字节都算提交**。元事件之前的失败本来可重试，却被迫暴露给客户端

**提交之后也一律不续写**。参考系统只在 Router 级 `enable_mid_stream_fallback_continuation`（默认关）下走跨组 fallback 路径续写，附录 A 对等是用户决定，用户选择在 P3 实现而不是标"不适用"

**请求级开启续写**。续写会改变计费路径与输出拼接，由请求方决定等于把运维风险交给调用方，因此只在 group 上由管理员开启

**续写与 fallback 链并成一个"下一个目标"循环**。续写先试同组其余 deployment，再走 fallback 链，与 retry 到 fallback 的单一 attempt 循环一致，参考实现只走 fallback 是两者的差异点

## Consequences

Benefits:

- 提交点之前的失败对客户端不可见，由重试或 fallback 自愈
- 提交点之后的失败在三种协议上都以官方 SDK 可识别的形式暴露，chat 流不会出现误导性的 `[DONE]`

Costs:

- 一个 operation 序列可能包含被切断的 attempt、续写 attempt 与对冲败者，对账与 UsageEvent 汇总必须按 operation 而不是按请求理解
- 续写受剩余 `request_budget` 约束，从请求起算的截止时间会让很长的流较少被续写
- 真实字节的中途续写端到端验证要等录制（Task 42）与 Ollama 的 live 用例（E-LIVE-1），此前只有 domain 与 Committer 层断言和经 compat 的续写出站请求
