# ADR 023: provider 为直接的对象安全 async trait 加 Stream，不用 host、CallMachine 或 coroutine

Status: Accepted **[设计方决定]**（P3 计划 D42、D44 为实现期补充）

## Context

设计 §14 ADR-001；设计 §7.2（Provider 端口）、§5.2（`ports` trait 全表）、§8.18.1（`ProviderPorts`）。实现位置：`crates/ports/src/provider.rs`（`Provider`、`ChatProvider`、`MessagesProvider`、`ResponsesProvider`、`CompletionProvider`、`EmbeddingsProvider`、`CountTokensProvider`、`ModelListingProvider`、`CostBoundProvider`、`ProviderRegistry`、`Call`、`Outcome`、`UpstreamError`、`Capabilities`）、`crates/infra-providers-{core,openai,compat,anthropic,aws,google,azure-ai,native}`。P3 计划 D42、D44、P-4、P-6。

官方 Rust 实现把一次 provider 调用表达为 `host` 提供的 `CallMachine` 状态机，由 coroutine 驱动，适配器只能逐步让出控制权。这套模型服务于"同一个适配器既跑在网关里又跑在 SDK 里"的目标，本项目没有这个目标（设计 §2.2：只有 `litellm-client` 对外发布）。它带来的代价是调用栈无法用普通的 `async`/`?`/`select!` 阅读，取消、超时与流的背压都要经 host 转译，错误信息在状态机边界丢失。适配器需要做的事其实很少：把强类型请求转成上游请求，发出去，把响应或事件流转回强类型结果，并报告用量与错误类别

## Decision

**provider 是直接的 async trait，返回结果或事件流。** 每个协议族一个 port（`ChatProvider::chat`、`MessagesProvider::messages` 等），入参是 `Call<'a, Req>`（请求、`DeploymentView`、`ResolvedCredentials`、`Timeouts`、请求级预算截止点、`CancellationToken`、`span`、`attempt_index`、调用方 `session_id`），返回 `Outcome::Complete(resp, usage)` 或 `Outcome::Stream(BoxStream<StreamItem>)`，流的末尾产出 `StreamItem::Usage`。取消靠 drop 流与 `CancellationToken`，超时由 `infra-providers-core` 的统一辅助函数执行，适配器不自写 ttft、idle、`total_non_stream` 与请求预算逻辑

**方法返回 `BoxFuture`（D42）。** `ProviderRegistry` 要按 `ProviderId` 在运行时动态分派到 deployment 对应的适配器，因此 port 必须对象安全。设计 §7.2 示例中的 `#[async_trait]` 只表达同一意图，实现不引入 `async-trait` 宏，其余新 port 沿用 P1 的 `impl Future + Send`

**适配器只做协议转换与上游通信。** 计费、限流、路由、重试与 fallback 都在 app 层。适配器通过 `Provider::capabilities(&DeploymentView) -> Capabilities` 声明原生协议集、参数支持矩阵、各协议的 usage 来源、`max_batch`、tokenizer 名、`count_tokens_native` 与 `assistant_prefill`，通过 `proven_zero_statuses` 声明提交点前可证明零计费的状态集，通过 `CostBoundProvider` 给出硬预算费用上界。适配器之间不互相依赖，只依赖 `infra-providers-core` 与公共 infra（§5.2）

**共享的分类类型只定义一次（D44）。** `UpstreamErrorClass`、`Timeouts`、`FallbackPolicy`、`ContinuityDomain`、`WildcardPolicy` 定义在 domain，ports 与 app 引用，防止 ports 与 domain 各有一套同义枚举。app 只读 `Capabilities`，不依赖 `infra-providers-core`（P-6），例如 tokenizer 名经 `Capabilities.tokenizer` 暴露

## Alternatives Considered

**沿用官方 `host`/`CallMachine`/`coroutine`**。网关不需要跨宿主复用适配器，状态机让取消、背压与错误链都更难推理，适配器测试也要先搭 host

**所有 provider 共用一个 `Provider::call(ProtocolRequest)` 大接口**。适配器必须处理自己不支持的协议变体，"不支持"从编译期错误变成运行期分支，`CostBoundProvider` 与能力声明也失去与协议的一一对应

**`async-trait` 宏**。每次调用多一次装箱的位置不可控，且与其余 port 的 `impl Future + Send` 形成两种风格。直接返回 `BoxFuture` 把装箱点显式放在需要对象安全的 provider port 上

**让 app 直接依赖具体适配器**。违反 §5.2 的依赖方向，`xtask deps` 会拒绝

## Consequences

Benefits:

- 调用路径是普通的 async 代码，取消靠 drop，错误靠 `Result`，可以用 `FaultProxy` 在网络层做故障注入而不需要 host 桩
- 新增 provider 只需实现需要的 port 与 `capabilities`，桥接可达性由矩阵自动推导（`adr_024`）

Costs:

- 每次 provider 调用有一次 future 装箱，与上游网络往返相比可以忽略
- 与官方 crate 的适配器代码不能直接复制，移植时要把 host 交互改写为直接调用
