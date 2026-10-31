# LiteLLM 纯 Rust 重构整体架构设计

| 项 | 值 |
|---|---|
| 状态 | Draft（待审） |
| 日期 | 2026-10-31 |
| 分支 / worktree | `feature/rust-rewrite` @ `.worktrees/rust-rewrite`，基线 `main` = `a713ed6bab` |
| 参考源（只读） | 主 checkout `/Users/aidenpan/RustroverProjects/litellm`（`main`）：Python `litellm/`、官方 `litellm-rust/crates/` |
| 标注约定 | **[决定]** = 用户已拍板；**[设计方决定]** = 本文作者的技术决定，审阅时可推翻；**[待定]** = 需要用户回答 |

---

## 1. 意图与背景

LiteLLM 当前是约 **103 万行 Python**（`litellm/`，其中 `proxy/` 42 万、`llms/` 25.8 万、`integrations/` 7 万）加一个渐进替换的 Rust core（`litellm-rust/crates/`，73 crate、约 16.7 万行）。官方走的是绞杀者模式：`litellm/rust_bridge/catalog.py` 的 `RULES` 按路由逐条把调用切到 Rust，截至基线只有 `OCR`、`messages+anthropic`（opt-in）、`transcription+bedrock` 三条路径走 Rust，其余全部 `PYTHON_ONLY`。推理链路建立在为 Python 宿主设计的 `host`/`CallMachine` + `coroutine` 抽象之上。

本项目的意图：**用一次性重构得到一个架构干净、纯 Rust、无 Python 包袱的 LLM 网关**，而不是继续渐进替换。

## 2. 目标 / 非目标 / 反目标

### 2.1 目标（V1 = 一刀切上线版本）

1. **[决定]** 纯 Rust 实现，零 Python（运行时、构建、测试均不依赖 Python）。
2. **[决定]** 全新设计，不兼容旧 LiteLLM 的管理 API、`config.yaml`、Prisma schema、Dashboard。只遵守外部标准协议（OpenAI / Anthropic 线协议）。
3. **[决定]** V1 功能范围 = **完整网关核心**：
   - 数据面：`/v1/chat/completions`、`/v1/messages`、`/v1/messages/count_tokens`、`/v1/responses`（含 `GET`/`DELETE /v1/responses/{id}`）、`/v1/embeddings`、`GET /v1/models`、`GET /v1/models/{id}`，全部支持 streaming（embeddings、count_tokens 除外）。**[设计方决定]** 不提供不带 `/v1` 前缀的路径别名；`anthropic-beta` 头按白名单透传（白名单在引导配置中维护）。
   - **[决定]** `/v1/responses` 有状态语义由网关自存（§8.15）：支持 `store`、`previous_response_id`、`GET/DELETE`；不做 `background` 模式与 `conversation` 对象。
   - Provider：首批 15 个（§7.3）+ 一个配置驱动的 OpenAI 兼容通用适配器。**[决定]** 15 个 provider 的真实凭证均由用户提供，用于录制与 live 测试。
   - Router：负载均衡策略、fallback、按错误类型的重试、cooldown、健康状态。
   - 管理面：组织 / 团队 / 用户 / virtual key / end-user、RBAC、预算（硬/软）、限流（rpm/tpm/并发）、成本计算与 spend 记账、审计日志。
   - 响应缓存（内存 + Redis）、OTel trace + Prometheus metrics、MCP 网关、管理 REST API + 新管理 UI。
4. **[决定]** 未纳入 V1 的能力（guardrails、长尾 callback、batches/files/fine-tuning/realtime/images/audio、A2A/agent harness、enterprise 功能）**通过插件扩展点留口**，后续版本实现。
5. **[决定]** 官方 Rust crate **按新架构筛选移植**：无 Python 耦合、质量合格的代码改写进新分层；带 Python 耦合的一律不要。

### 2.2 非目标

- 不提供 Python SDK / PyO3 绑定（**[设计方决定]**：核心以 Rust library crate 形式存在，可作为 Rust SDK 使用）。
- 不提供与旧 LiteLLM 的数据自动迁移、双写、影子流量。
- V1 不做语义缓存、S3/GCS/Azure Blob 缓存、ClickHouse spend 存储（扩展点保留，§9）。
- V1 不做上游 MCP 的 OAuth2 / DCR / BYOK（§8.10）。

### 2.3 反目标（技术上能跑但视为失败）

- 新代码里出现任何"为兼容 Python 行为"而存在的语义（`repr`、Python 真值、`os.environ/` 字符串协议、Prisma 表名）。
- 同一能力多实现并存（如两套 router、两套 cache key 计算）。
- 业务逻辑泄漏进 `api`/`infra`/`util` 层；`app` 直接依赖具体基础设施。
- 热路径上的阻塞 IO、进程全局锁或重复查询配置。**[设计方决定，审阅修订]** 每次可能产生费用的调用必须访问 PostgreSQL，持久化意图、预占预算并结算，接受这一正确性成本，延迟目标按 §10 重新验证
- 计费责任在进程崩溃时静默消失。上游调用前必须存在持久化意图，已确认结算不可丢失，无法确认的费用必须保留为待核对项，不能当作零费用或释放其预算

## 3. 约束

| 类别 | 约束 | 来源 |
|---|---|---|
| 流程 | 先设计 → 三轮 Review → 计划 → 设计↔计划匹配审查 → 实现 | 用户全局规范 |
| 分层 | `domain / app / ports / infra / api / util`，依赖方向 `api→app→domain`、`app→ports`、`infra→ports`；禁止 `domain` 依赖 `infra/api` | 用户全局规范 |
| 构建 | `Cargo.toml` 定义 `[profile.release-fast]`；所有 build/test/run 带 `--profile release-fast`；迭代期只用 `cargo check` | 用户全局规范 |
| 测试 | 唯一入口 `cargo test --profile release-fast --test test_suite`；测试代码与生产代码分离；不用模拟数据（provider 测试使用录制的真实响应或 live 测试） | 用户全局规范 |
| 代码 | `#![deny(warnings)]` + clippy `-D warnings`；生产代码禁止 `unwrap/expect/panic!`；禁止 `let _ = fallible()` | 用户全局规范 |
| DB | `scripts/schema.sql` 为唯一 DDL（SSOT），不使用迁移机制；`sqlx::query!`/`query_as!` 编译期校验；禁止动态 SQL、`SELECT *` | 用户全局规范 |
| 配置 | 参数外部化（TOML）；关键参数支持热更新 | 用户全局规范 |
| 工具链 | 仓库 `rust-toolchain` 固定为 1.98.0；edition 2024 | 仓库现状 |
| License | 移植来源为官方仓库非 `enterprise/` 目录（MIT） | `LICENSE` |

## 4. 总体架构

### 4.1 部署形态 **[设计方决定]**

```
                 ┌──────────────── 客户端 ────────────────┐
                 │ OpenAI SDK / Anthropic SDK / Claude Code │
                 │ Codex / 任意 HTTP 客户端 / 管理 UI        │
                 └───────────────┬──────────────────────────┘
                                 │ HTTPS
                     ┌───────────▼────────────┐   N 个无状态实例，横向扩展
                     │   litellm-server (bin) │   graceful shutdown 排空 stream
                     │ ┌────────────────────┐ │
                     │ │ api: inference /   │ │
                     │ │ admin / mcp / ui   │ │
                     │ ├────────────────────┤ │
                     │ │ app: pipelines     │ │
                     │ ├────────────────────┤ │
                     │ │ domain             │ │
                     │ └────────────────────┘ │
                     └──┬────────┬─────────┬──┘
          计数/限流/缓存 │        │ 持久数据 │ 出站（唯一 HTTP 客户端，SSRF 策略）
                 ┌──────▼──┐ ┌───▼──────┐ ┌▼──────────────────────────┐
                 │  Redis  │ │PostgreSQL│ │ LLM providers / MCP 上游   │
                 └─────────┘ └──────────┘ └───────────────────────────┘
                 OTel Collector ◄── traces      Prometheus ◄── /metrics
```

- 实例无本地持久状态，Redis 保存限流、cooldown、缓存和会话，PostgreSQL 保存业务配置、调用意图、预算账户、Responses 状态和账本。Redis 不承载唯一一份计费事实
- 单二进制 `litellm-server`；管理 UI 为静态资源，由同一进程托管（可关闭）。启动参数 `--role all | data-plane | admin` 支持数据面与管理面分开部署（故障隔离），默认 `all`。
- **[设计方决定] 基础设施约束**，生产部署必须满足以下持久性条件：
  - 实例运行在 K8s，只有临时盘（不依赖本地持久化）。
  - Redis 可能是 Cluster 模式：不依赖跨 slot 的多 key 原子操作。
  - PostgreSQL 前可能有 PgBouncer（transaction pooling）：业务连接走 pooler DSN；`LISTEN/NOTIFY` 走单独配置的**直连 DSN**（`postgres.listen_url`）。
  - PostgreSQL ≥ 15。生产持久性要求 WAL 落盘和同步复制到故障切换候选节点，禁止提升未包含已确认提交的副本。单节点开发环境只用于功能验证，不提供节点丢失保证。同步副本不可用时暂停新调用，不能自动退回异步提交
- 健康检查使用 `/health/live` 与 `/health/ready`。ready 要求配置已加载且 PG 可完成持久化事务，Redis 依赖按 §8.2 的降级策略处理。SIGTERM 后停止接收新请求，在 `shutdown_grace` 内排空流和结算任务，再关闭连接。超过期限的未决调用保留在 PG，由恢复任务接管，不依赖内存队列排空成功
- 入站保护：请求体大小上限（默认 32 MiB）、header 超时、全局并发上限，均可配置。
- **连接与查询隔离**：认证回源、准入/结算事务、管理写、后台任务各自使用独立的连接池配额，互不挤占。spend/audit 分析查询走可选的只读副本 DSN（`postgres.read_replica_url`），未配置时走主库但受独立池与 `statement_timeout` 限制，避免大查询拖慢准入与结算。
- **CORS**：数据面与管理面分别配置允许的 origin 列表，默认均为空（不允许浏览器跨域）；console 与 server 同源托管时无需放开。

### 4.2 一次推理请求的生命周期

```
HTTP 入口
  1 Authenticate，固定 principal 与配置版本
  2 Resolve、授权、展开 Responses 历史、pre_call，改写后重新验证并冻结请求
  3 Admission，取得各作用域的限流与并发许可
  4 Cache.lookup，命中后重新授权实际服务模型及 deployment，校验失败视为未命中，由 Router 选择候选 deployment
  5 PG 事务持久化调用意图及全部预算预占，缓存命中使用零费用意图
  6 未命中时调用 provider，每次 retry/fallback 均重新授权并持久化独立 attempt
  7 非流式先执行 post_call，流式先检查每个 chunk 再写出
  8 PG 事务结算账本及预算，必要时保存本次 Responses 资源
  9 提交成功后返回非流式响应或流式最终成功事件
 10 限流结算、并发释放、可选缓存写入，旁路通知从 PG outbox 投递
```

PG 准入和结算均在成功响应的关键路径上。流式内容可以在最终结算前发送，但必须先有持久化意图，结算失败不能发送最终成功事件。缓存命中也经过输出插件和资源创建。所有退出路径都执行限流与并发清理，财务预占仅能按 §8.7 的状态转换释放

### 4.3 请求标识与响应头

- `request_id` 一律由服务端生成（ULID）。客户端传入的 `x-request-id` 只作为 `client_request_id` 关联字段记录，不参与任何去重，避免两个不同请求被合并而漏计费。
- 入站接收 W3C `traceparent`/`tracestate` 作为 trace 父上下文，出站到 provider 时传播（provider 不接受的头不发送）。
- 统一响应头：`x-request-id`、`x-litellm-model-group`（实际服务的组）、`x-litellm-deployment`（deployment id，不暴露上游 URL）、`x-litellm-fallback`（是否发生 fallback）、`x-litellm-dropped-params`；限流头 `x-ratelimit-limit-requests/tokens`、`x-ratelimit-remaining-requests/tokens`、`x-ratelimit-reset-requests/tokens` 取所有作用域中最紧的一个；429/503 同时返回 `Retry-After` 与 `retry-after-ms`（OpenAI SDK 读取后者）。

## 5. Workspace 与分层

### 5.1 最终目录结构 **[设计方决定]**

在本分支中，Phase 0 删除旧实现（参考代码通过主 checkout 的 `main` 读取，不在分支内并存——避免多版本并存）。**[设计方决定]** 删除范围：除 `LICENSE`、`docs/superpowers/`、`docs/adrs/` 外的全部内容（`litellm/`、`litellm-rust/`、`ui/`、`enterprise/`、`docs/` 中上述目录之外的部分、`tests/`、`gateway/`、helm/terraform/Docker 文件等）。`model_prices_and_context_window.json` 移入 `crates/infra-catalog/data/` 作为内嵌快照来源；`.githooks` 中同步价格文件的 hook 改写为指向新路径。最终仓库：

```
/
├── Cargo.toml                    # workspace，定义 [profile.release-fast]
├── rust-toolchain.toml
├── clippy.toml                   # 继承官方禁令：reqwest 只能在 infra-http 构建；禁止非 query! SQL
├── config/
│   └── litellm.example.toml      # 引导配置示例
├── scripts/
│   └── schema.sql                # 唯一 DDL
├── crates/
│   ├── util/                     # litellm-util：Report 错误链、SecretValue、redaction、SSE/AWS event-stream framer
│   ├── domain/                   # litellm-domain：纯业务模型与规则（无 IO、无 async runtime 依赖）
│   ├── protocol/                 # litellm-protocol：OpenAI/Anthropic 线协议类型（无业务语义）
│   ├── ports/                    # litellm-ports：trait 契约
│   ├── app/                      # litellm-app：用例编排（推理管道、admin 用例、MCP 用例）
│   ├── infra-http/               # 唯一出站 HTTP 客户端（连接池、TLS、代理、SSRF UrlPolicy）
│   ├── infra-providers-core/     # 适配器公共件：错误分类、SSE 解析、参数支持矩阵（桥接器在 app::bridge，见 §7.1）
│   ├── infra-providers-openai/   # openai、azure（OpenAI）、openai_compat 通用适配器
│   ├── infra-providers-anthropic/# anthropic
│   ├── infra-providers-aws/      # bedrock（Converse + Invoke）
│   ├── infra-providers-google/   # vertex_ai（Gemini + Claude）、gemini AI Studio
│   ├── infra-providers-azure-ai/ # azure_ai
│   ├── infra-providers-misc/     # cohere 等有独立协议的 provider
│   │                             # （拆分理由：单 crate 将超 3 万行；server 通过 feature 选择编译哪些家族）
│   ├── infra-cloud-auth/         # AWS SigV4 / GCP / Azure AD 凭证链
│   ├── infra-postgres/           # 业务 repository、预算结算事务与 outbox
│   ├── infra-redis/              # 计数器、限流、cooldown、缓存、pub/sub
│   ├── infra-cache-memory/       # moka 内存缓存
│   ├── infra-secrets/            # 环境变量 / AWS SM / GCP SM / Azure KV / Vault；凭证加密
│   ├── infra-telemetry/          # OTel exporter、Prometheus registry、tracing 订阅器
│   ├── infra-mcp/                # rmcp 上游客户端（streamable HTTP / stdio）
│   ├── infra-catalog/            # 模型价格目录加载与刷新
│   ├── infra-tokenizer/          # tiktoken / HF tokenizers（token 估算）
│   ├── infra-plugins/            # 内置插件实现（webhook），实现 ports::plugin
│   ├── api-http/                 # axum：推理路由、admin 路由、MCP 服务端、UI 静态资源
│   └── server/                   # 唯一 bin：组合根（读取配置、装配依赖、启动）
├── console/                      # 新管理 UI（TS + React + Vite，独立构建，产物由 server 托管）
└── tests/
    └── test_suite/               # 唯一测试入口（集成 + 单元测试模块，按 crate 分目录）
```

### 5.2 依赖规则（由 CI 中的 `cargo deny`/自定义检查固化）

依赖白名单矩阵（行依赖列，✓ = 允许，其余一律禁止；CI 中的检查脚本解析 `cargo metadata` 强制执行）：

| crate ↓ 依赖 → | util | protocol | domain | ports | app | infra-* | api-http |
|---|---|---|---|---|---|---|---|
| util | — | | | | | | |
| protocol | ✓ | — | | | | | |
| domain | ✓ | | — | | | | |
| ports | ✓ | ✓ | ✓ | — | | | |
| app | ✓ | ✓ | ✓ | ✓ | — | | |
| infra-* | ✓ | ✓ | ✓ | ✓ | | 仅按下文的 infra 依赖规则 | |
| api-http | ✓ | ✓ | ✓ | | ✓ | | — |
| server | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ | ✓ |

- `domain` 只依赖 `util`（以及 `serde`/`time`/`rust_decimal` 等纯库），不依赖 `protocol`：领域规则不感知线协议。
- `api-http` **不得**依赖任何 `infra-*` 与 `ports`，通过 `app` 暴露的服务接口工作；依赖 `protocol` 仅用于请求与响应的序列化。
- 协议桥接器放在 `app::bridge`（需要 domain 的 `Usage` 归一化与有损字段记录）；provider 适配器不依赖桥接器。

infra 内部允许依赖 `infra-http`、`infra-cloud-auth`、`infra-secrets`，禁止自依赖与环。额外仅允许具体的 `infra-providers-{openai,anthropic,aws,google,azure-ai,misc}` 依赖 `infra-providers-core`，core 不得反向依赖任何具体适配器。CI 同时校验这些有向边和整张 crate 图无环，不能把 `infra-providers-*` 全部互相放行

- 可见性默认 `pub(crate)`，跨 crate API 显式 `pub`；测试所需的 pub 边界见 §11。

**`ports` trait 全表**：

| trait | 职责 | 实现 crate |
|---|---|---|
| `ChatProvider` / `MessagesProvider` / `ResponsesProvider` / `EmbeddingsProvider` / `CountTokensProvider` | provider 调用（§7.2） | infra-providers-* |
| `PrincipalRepo` | key hash → Principal 回源 | infra-postgres |
| `TenancyRepo` / `ModelRepo` / `CredentialRepo` / `McpRepo` / `GrantRepo` / `PluginRepo` / `AuditRepo` / `IdempotencyRepo` | 管理面实体读写，每个方法是一个完整事务 | infra-postgres |
| `BillingRepo` | 准入事务、dispatched 转换、结算事务、恢复查询（§8.7） | infra-postgres |
| `ResponseStore` | Responses 资源（§8.15） | infra-postgres |
| `SpendQueryRepo` | spend 查询与导出（只读副本） | infra-postgres |
| `OutboxRepo` | outbox 领取、确认与接管 | infra-postgres |
| `SnapshotSource` | 配置快照全量/增量加载与变更订阅 | infra-postgres |
| `CatalogStore` | 价格目录版本的持久化与读取（§8.8） | infra-postgres |
| `JobLock` | 后台任务选主（§8.16） | infra-postgres |
| `RateLimiter` / `ConcurrencyLimiter` | 限流与并发许可 | infra-redis |
| `HealthStore` | deployment cooldown/健康态与亲和映射共享 | infra-redis |
| `CacheStore` | L1/L2 响应缓存 | infra-cache-memory、infra-redis |
| `SessionStore` | UI 会话 | infra-redis |
| `SecretResolver` / `Envelope` | secret 引用解析、DEK/KEK 加解密 | infra-secrets |
| `Tokenizer` | token 估算 | infra-tokenizer |
| `CatalogSource` | 价格目录远程拉取 | infra-catalog |
| `McpUpstream` | MCP 上游调用 | infra-mcp |
| `Plugin` | 插件 | infra-plugins |
| `Clock` / `IdGen` | 时间与 ID | app 内默认实现，测试可替换 |

### 5.3 运行时并发模型

- tokio 多线程 runtime；每请求一个 task；CPU 密集（token 计数、大 JSON 转换）> 阈值时 `spawn_blocking`。
- **大请求体**（Claude Code / Codex 常见 ~1 MB、10 万 token 以上）只反序列化一次，透传字段保留为 `Box<RawValue>`。重试复用同一份已序列化的上游请求体，只在换 deployment 或经过桥接时重新序列化。cache key 只在该 model group 启用缓存时计算。字节数只用于选择 CPU 工作是否进入 `spawn_blocking`，不得作为硬预算 token 上界。准入采用 §8.2 按模型与模态验证的费用上界，不以估算值是否接近预算来决定是否验证。图片 URL、文件引用、工具 schema 与消息封装的计费输入不能由请求字节数推导。参见 [OpenAI token 计数说明](https://developers.openai.com/api/docs/guides/token-counting)，核对日期为 2026-10-31
- 只读配置快照按组织分片：`ArcSwap<Snapshot>`，`Snapshot { global: Arc<GlobalSnapshot>, orgs: im::HashMap<OrgId, Arc<OrgSnapshot>> }`（持久化 map，结构共享），单个实体变更只重建对应的 `OrgSnapshot`，不整体克隆。快照中凭证只保存密文与引用，首次使用时解密，明文放入带 TTL 的 `zeroize` 缓存，不常驻全部租户明文。
- 有界 `tokio::mpsc` 仅用于任务唤醒和可丢弃的缓存写入，不能保存唯一一份计费或管理审计事件
- server 是 SQLx pool 与 LISTEN 连接的唯一生命周期所有者，repository 借用句柄，构造时不做 IO，不按请求连接或关闭 pool。app 通过 ports 调用包含完整事务的业务操作，api 不接触数据库句柄。请求固定配置版本，连接配置变更通过重启生效，关闭 pool 前排空请求和后台任务

## 6. 领域模型（`litellm-domain`）

### 6.1 租户与身份

```
Organization 1──* Team 1──* ApiKey
     │              │          │ (owner: User | Service)
     │              *          │
     └──* Membership *──1 User
EndUser（请求中 `user` 字段标识的外部客户，归属于 Organization）
Tag（经管理 API 注册的标签，归属于 Organization）
```

- **EndUser 自动创建 [设计方决定]**，请求带未知 `user` 时先绑定组织的默认 EndUser `LimitPolicy`，参与限流与预算检查，不能按缺少 EndUser 处理。组织可关闭自动创建，关闭后未知 user 返回 403。每个组织设 EndUser 数量上限，默认 100,000，达到上限时未知 user 返回 403 `end_user_capacity_exceeded` 并告警，已有 EndUser 仍按其策略准入。自动创建在 §8.2 的准入事务内完成，先锁组织行，再检查 `(org_id, user)` 是否已存在，只有新身份才检查数量上限并插入。所有创建与删除入口遵循相同锁顺序，组织锁先于预算账户锁，避免并发请求越过上限。事务失败时释放已经取得的 Redis 许可，不调用上游
- **EndUser 识别来源 [设计方决定]**：来源与优先级按 team（可被 key 覆盖）配置，候选为 `x-litellm-end-user` 头、请求体 `user`、Anthropic `metadata.user_id`、Responses `safety_identifier`。默认只认前两者：Claude Code 的 `metadata.user_id` 每个会话都不同，默认采纳会导致 EndUser 数量爆炸。
- **Tag 可信性 [设计方决定]**：tag 必须先注册（`tags` 表，带 `LimitPolicy`）。请求携带的 tag 只有在 key 或 team 的 `allowed_tags` 内才生效，否则请求被拒绝（400），防止换 tag 名绕过预算或滥用 tag 路由。key 可绑定默认 tag（自动附加）。

| 实体 | 关键属性 |
|---|---|
| `Organization` | id、name、allowed_models、`LimitPolicy` |
| `Team` | id、org_id、name、allowed_models、model_aliases、`LimitPolicy`、blocked |
| `User` | id、email、idp_subject、status；平台角色 |
| `Membership` | (user, org/team)、role、成员级 `LimitPolicy`（团队内个人额度） |
| `ApiKey` | id、team_id（必填）、owner、name、hash（SHA-256）、prefix（展示用）、scopes、allowed_models、allowed_tags、default_tags、`LimitPolicy`、expires_at、status、rotation 元数据 |
| `EndUser` | id（外部标识）、org_id、`LimitPolicy`、blocked |
| `LimitPolicy` | 值对象：`budget: Option<Budget>`、`rate: Option<RateLimits>`、`model_budgets: Map<ModelGroupId, Budget>` |
| `Budget` | `hard_limit`、`soft_limit`、`period`（`Day/Week/Month/Total`，UTC 日历对齐，`Week` 按 ISO-8601 周；**[设计方决定]** V1 只支持 UTC，不支持按时区对齐） |
| `RateLimits` | `rpm`、`tpm`、`max_concurrency`、`tpd` |

**[设计方决定]** 与旧系统的差异（为"干净"而简化）：
- 预算统一用 `LimitPolicy` 值对象挂在实体上，取代旧系统一半内联、一半 `BudgetTable` 的混用。
- 预算周期用**日历对齐的周期 ID**（如 `2026-10`）做计数键，不需要"reset job"，也没有 `budget_reset_at` 漂移问题。周期由准入事务中的 PG 事务时间（`transaction_timestamp()`）决定，不用实例本地时钟，避免实例间时钟偏差导致午夜前后写入不同周期。
- `LimitPolicy` 校验（domain 纯函数，管理写入时执行）：`None` 表示不限；`hard_limit = 0` 表示禁止调用；负数非法；`soft_limit ≤ hard_limit`；`Total` 周期的账户 `period_start` 固定为纪元起点。
- `Project`、访问组（access group）、JWT→key 映射不进 V1；模型访问控制统一为 `allowed_models`（支持 model group 名与通配）。
- Key 必须属于 Team（旧系统允许游离 key），使权限与计费归属总是确定的。
- **Key 轮换**，手动 `rotate` 锁定并要求前任 key 为 active，在事务中生成新 key，只持久化 hash 与 prefix，同时吊销前任已有的 pending_claim 记录。提交成功后向本次调用返回一次明文，旧 key 同时进入 `rotating`，在宽限期内仍可用，默认 24h。不能用不同幂等键再次轮换已 rotating 的前任。周期自动轮换只创建 `pending_claim` 记录，包含新 key id、前任 key id 与领取截止时间，此时不生成 secret，hash 与 prefix 为空。每个前任 key 最多有一条有效待领取记录，任务重试不重复创建。outbox 的 `KeyLifecycle` 事件仅含 id 与时间

owner 通过受审计的 `POST /admin/v1/keys/{id}/claim` 领取。事务锁定前任与待领取记录，重新检查 owner/team/org 可用、前任仍为 active、记录未过期以及当前授权，才生成 secret、保存 hash/prefix、将新 key 置为 active 并启动旧 key 的宽限期。未领取到期只使待领取记录 expired，不改变旧 key。进程在领取前重启不会损失 secret，因为尚未生成。创建、rotate、claim 的明文仅存在于本次请求内存和首次响应，禁止写入日志、审计、outbox、插件、webhook 与幂等响应缓存。提交成功但响应丢失时不承诺再次领取，恢复方式见 §8.11

**生命周期级联矩阵 [设计方决定]**：

| 操作 | 规则 |
|---|---|
| 删除 Team（有 active key） | 默认拒绝（409，列出 key 数）；`?cascade=revoke` 时同一事务内吊销全部 key 后软删除 team |
| 删除 Organization | 必须先删除其全部 team；随后软删除组织私有 ModelGroup/Deployment/McpServer、吊销 grants；组织私有凭证执行 crypto-shred（删除 wrapped DEK，密文不可恢复）；Responses 资源立即不可访问并进入清理；账本与审计保留 |
| 移除团队成员 | 该成员拥有的、属于该 team 的 key 同一事务内吊销 |
| 禁用 User | active key 进入 blocked，pending_claim 记录吊销，其余 key 保持状态和原有到期时间但均因 owner 禁用而拒绝认证与领取，UI 会话失效 |
| 删除全局资源 | 有 grant 引用时拒绝（409），先撤销 grant；被 fallback 链引用时拒绝 |
| 删除 Credential | 有 deployment 引用时拒绝（409） |

`grants` 不使用多态外键：表中每种资源一个可空外键列（`model_group_id`、`mcp_server_id`），用 `CHECK (num_nonnulls(model_group_id, mcp_server_id) = 1)` 保证恰好引用一个，由数据库保证引用完整性。

### 6.2 RBAC

| 角色 | 作用域 | 能力 |
|---|---|---|
| `platform_admin` | 全局 | 一切 |
| `platform_viewer` | 全局 | 只读一切 |
| `org_admin` | 组织 | 管理本组织 teams/users/keys/tags/预算，以及**本组织私有**的模型组、deployments、凭证、MCP server；把全局资源授权给本组织的 team |
| `team_admin` | 团队 | 管理本团队成员与 keys |
| `member` | 团队 | 创建/轮换/删除自己的 keys，看自己的用量 |
| `viewer` | 团队 | 只读 |

Key 带 `scopes`：`inference`、`mcp`、`admin:read`、`admin:write`。推理 key 默认只有 `inference`。授权判定是纯函数 `domain::authz::authorize(principal, action, resource) -> Decision`。

### 6.3 模型与路由域

| 概念 | 说明 |
|---|---|
| `ModelGroup` | 对外模型名（如 `gpt-4o`、`claude-sonnet`），客户端请求的就是它；含别名；`owner_org: Option<OrgId>`（见下） |
| `Deployment` | 一个可调用的上游：provider、upstream model id、endpoint、credential 引用、权重、rpm/tpm 容量、超时、region、tags、`enabled`（管理态，与 §8.3 的健康态是两个独立维度）、provider 参数（region/project/location 等部署位置信息放在 deployment，身份信息放在 credential） |
| `RoutingPolicy` | 每个 group：strategy、retry policy、fallback 链（generic / context_window / content_policy，**按 `model_group_id` 引用**，不按名字）、cooldown 参数、亲和策略（§8.3） |
| `ModelSpec` | 来自价格目录：上下文窗口、能力标志、定价 |

**资源归属 [决定]：全局 + 组织私有。**
- `ModelGroup`、`Deployment`、`Credential`、`McpServer` 均带 `owner_org: Option<OrgId>`：`None` = 全局资源（只有 `platform_admin` 可管理），`Some(org)` = 组织私有资源（该组织的 `org_admin` 可管理，只对该组织可见，即 BYOK）。
- 唯一性：`(owner_org, name)` 唯一，全局资源与各组织私有资源可同名。
- 解析顺序（第一个命中即停止）：① team 的 `model_aliases`（别名 → `model_group_id`）；② 调用方组织私有 ModelGroup 的名字与别名；③ 已授权给调用方的全局 ModelGroup 的名字与别名。解析结果始终是 `model_group_id`，此后路由、fallback、缓存、预算都只用 id。fallback 目标按 id 引用，因此组织私有的同名组不会遮蔽全局链中的目标；fallback 目标仍需通过 key/team 的 `allowed_models` 与 grants 校验，未通过则跳过该目标。
- UsageEvent 同时记录 `requested_group`（客户端请求解析出的组）与 `served_group`（实际服务的组）。模型级预算（`model_budgets`）按 `served_group` 计入：费用由实际服务的模型产生。
- 使用授权：全局资源需通过 `grants`（resource → org / team）显式授权才可用；组织私有资源默认对本组织所有 team 可见，可再用 team 级 `allowed_models` 收窄。
- 私有 Deployment 只能引用同组织的 Credential，不能引用全局或其他组织的 Credential。组织使用全局资源时只能调用获 grant 授权的全局 ModelGroup/Deployment，不能复制其 Credential 引用或修改其 endpoint
- Credential 绑定允许的 provider 和规范化 endpoint origin，写入配置及每次出站前均验证。全局绑定仅由 platform_admin 修改，组织不能通过 grant 获得全局凭证明文或重新绑定权。携带凭证的请求禁止自动重定向，避免将认证信息发往其他 origin
- 计费：私有 deployment 照常计算成本并计入组织 spend（BYOK 场景下成本用于展示与预算，组织可将价格覆盖为 0）。

### 6.4 用量与成本

- `Usage` 是**互不相交**的计量字段集合，任何 token 只计入一个字段：`input_uncached`、`cache_read`、`cache_write_5m`、`cache_write_1h`、`output_text`、`output_reasoning`、`audio_in`、`audio_out`、`image_in`、`image_out`、`server_tool_calls{kind → count}`（如 web search）、`requests`；另有 `service_tier` 与 `usage_source`（`upstream` / `estimated`）。各 provider 的归一化映射写进 domain 的映射表并有测试：

  | provider 报告 | 归一化 |
  |---|---|
  | Anthropic `input_tokens`（不含缓存）、`cache_read_input_tokens`、`cache_creation.ephemeral_5m/1h_input_tokens` | 直接映射到 `input_uncached`、`cache_read`、`cache_write_5m/1h` |
  | OpenAI `prompt_tokens`（**包含** `cached_tokens`）、`completion_tokens`（包含 `reasoning_tokens`） | `input_uncached = prompt − cached`；`output_text = completion − reasoning` |
  | Gemini `promptTokenCount`、`cachedContentTokenCount`、`thoughtsTokenCount`（单独计） | `input_uncached = prompt − cached`；`output_reasoning = thoughts` |
  | Bedrock Converse `inputTokens`、`cacheReadInputTokens`、`cacheWriteInputTokens` | 直接映射 |

- `Price`：从目录解析（§8.8），支持阈值分层（`_above_Nk_tokens`）、cache 读写价格（含 1h 写入）、reasoning 价格、service tier（flex/priority）价格、server tool 按次价格（如 `search_context_cost_per_query`）。目录缺少某计量字段的价格而该字段非零时，结算标记 `price_missing` 并告警，不按 0 计费静默通过；硬预算作用域下该组合在准入时即拒绝。
- `Cost = price.apply(usage)`，用 `rust_decimal::Decimal`（禁止 f64 记账）。
- `UsageEvent` 包含 event_id、operation_id、request_id、attempt_index、principal、team/org/user/end_user、tags、model_group、deployment、provider、usage、cost、status、时延、cache_hit。每次可能计费的 attempt 独立结算，以 operation_id 幂等，request_id 用于聚合整次请求，不能丢弃失败尝试产生的费用
- provider 专有用量随 Usage 保留，经桥接与流聚合传到成本计算，不用隐藏字段旁路传递。遵循既有 [usage ADR](../../adrs/adr_001_provider_usage_fields_ride_as_usage_extras.md) 的信息保留原则，计价前由对应适配器验证扩展字段

### 6.5 领域错误

`DomainError`：`Unauthenticated`、`Forbidden`、`BudgetExceeded{scope}`、`RateLimited{scope, retry_after}`、`ModelNotFound`、`ModelNotAllowed`、`ContextWindowExceeded`、`ContentPolicy`、`UpstreamError{class}`、`InvalidRequest`。`api-http` 按调用协议（OpenAI vs Anthropic 错误格式）映射为 HTTP 响应。

### 6.6 状态机

每类状态在 domain 中定义为 enum，合法迁移由纯函数 `transition(from, event) -> Result<to, InvalidTransition>` 判定，测试覆盖完整迁移表。

| 对象 | 状态 | 合法迁移 |
|---|---|---|
| `ApiKey` | `active`、`pending_claim`、`rotating`、`expired`、`revoked`、`blocked` | pending_claim -> active（claim）或 expired/revoked（未领取到期或取消）。active -> rotating（rotate），rotating -> expired（宽限期到）。active/rotating/blocked -> revoked，active <-> blocked，active -> expired。expired、revoked 为终态，pending_claim 从不参与认证 |
| `Deployment` 管理态 | `enabled`、`disabled` | 管理员切换 |
| `Deployment` 健康态 | `healthy`、`cooling_down`、`probing` | 见 §8.3 |
| 请求 | `accepted`→`admitted`→`dispatched`→`streaming`→`completed`；任一阶段可→`rejected`（准入前）、`failed`、`client_cancelled`、`aborted_by_plugin` | 终态之后不可迁移 |
| `billing_operations` | `reserved`、`dispatched`、`uncertain`、`settled`、`cancelled` | 见 §8.7 |
| `Response`（§8.15） | `in_progress`、`completed`、`failed`、`incomplete`、`deleted`、`expired` | in_progress -> completed/failed/incomplete。上述三个生成终态均可 -> deleted/expired，均可在授权与保留期内 GET，只有 completed 可续接。deleted、expired 不可访问 |
| `PluginOutcome`（§8.6） | `Continue`、`Modify`、`Reject{status, message}`、`Error` | 超时按插件的 `failure_mode` 折算：`fail_open`→Continue，`fail_closed`→Reject |

UsageEvent 的计费规则：`completed`、`failed`（已产生上游费用）、`client_cancelled`、`aborted_by_plugin` 都按实际用量计费；`rejected` 不产生上游调用，不计费。

## 7. Provider 层

### 7.1 协议族 + 显式桥接 **[设计方决定]**

不采用"所有请求先转成 OpenAI chat 再转出"的 hub 模型（旧 LiteLLM 的做法，信息有损）。采用：

- `litellm-protocol` 为每个协议族定义强类型：`chat`、`messages`、`responses`、`embeddings`（来源：移植 `llms-types`，补 embeddings），未知字段保留在 `extra` 以便透传。
- 每个 provider 适配器**原生实现**它真正支持的协议族。
- 协议不匹配时走 `app::bridge` 中的**显式桥接器**，桥接器声明自己有损的字段，有损转换写入 trace attribute。`previous_response_id` 的历史展开在 §4.2 第 2 步完成（与协议无关），桥接器拿到的已是完整 input。
- **桥接矩阵**（源协议 = 客户端调用的端点，目标协议 = deployment 原生支持的协议）：

  | 源 \ 目标 | chat | messages | responses |
  |---|---|---|---|
  | chat | — | ✓ | ✓（Responses-only 模型，如 codex/pro 系列） |
  | messages | ✓ | — | ✓（Claude Code 接 OpenAI Responses-only 模型） |
  | responses | ✓ | ✓ | — |

  - **禁止链式桥接**：一次调用最多经过一个桥接器；矩阵中没有直接桥接的组合，该 deployment 视为不支持此协议，从候选集剔除。
  - 每个桥接器附有损字段表并有测试，重点映射：`reasoning_effort` ↔ `thinking.budget_tokens`（按目标模型的档位表换算）；Anthropic thinking `signature` 只能回传给同一 provider，跨 provider 时剥离 thinking 块并记录有损；chat 流的 `reasoning_content` ↔ messages 的 `thinking_delta` ↔ responses 的 `reasoning` item；`cache_control` ↔ Bedrock `cachePoint`（Gemini 无对应语义时记录有损）；tool call id 格式按目标 provider 规范化并在响应中还原。
  - **对话中途的有损跨协议 fallback 默认禁止**：请求历史中含 thinking signature、加密 reasoning、provider 专有 item 时，fallback 到需要有损桥接的目标会被跳过；group 可显式开启"允许有损 fallback"。
- **不支持参数的策略 [设计方决定]**：每个 deployment 配置 `unsupported_params = reject | drop`（默认 `reject` → 400，明确报出参数名）。`drop` 时被丢弃的参数名写入 trace attribute 与响应头 `x-litellm-dropped-params`。参数支持矩阵来自适配器声明 + 目录能力标志。

### 7.2 Provider 端口（`litellm-ports::provider`）

```rust
pub trait Provider: Send + Sync {
    fn id(&self) -> ProviderId;
    fn capabilities(&self, deployment: &Deployment) -> ProtocolSet;
}

#[async_trait]
pub trait ChatProvider: Provider {
    async fn chat(&self, call: Call<'_, chat::Request>) -> Result<Outcome<chat::Response, chat::Chunk>, UpstreamError>;
}
// MessagesProvider / ResponsesProvider / EmbeddingsProvider 同形

pub enum Outcome<R, C> {
    Complete(R, Usage),
    Stream(BoxStream<'static, Result<StreamItem<C>, UpstreamError>>), // 末尾产出 StreamItem::Usage
}

pub struct Call<'a, Req> {
    pub request: Req,
    pub deployment: &'a Deployment,
    pub credentials: &'a ResolvedCredentials,
    pub deadline: Instant,
    pub cancel: CancellationToken,
    pub span: &'a tracing::Span,
}
```

- `UpstreamError` 带分类（`RateLimited`、`Auth`、`Timeout`、`ContextWindow`、`ContentPolicy`、`BadRequest`、`Server`、`Connection`），供 router 决策重试/cooldown/fallback。
- `CountTokensProvider`：anthropic、bedrock（CountTokens API）、vertex_ai（countTokens）原生实现；其余 provider 不实现，由 app 用 `Tokenizer` 估算并在响应头标注 `x-litellm-token-count: estimated`。
- `EmbeddingsProvider` 声明 `max_batch`（如 Cohere 96、Vertex 250、Bedrock Titan 1）、支持的 `encoding_format` 与 `dimensions`。app 层统一拆分超限批次、并发调用、按原顺序合并结果并求和 usage；任一子批失败则整次请求失败，不返回残缺结果（已成功子批的费用照常结算）。`base64`/`float` 的互转由 app 完成。
- 每个适配器声明各协议的 **usage 来源**：上游可报告（`upstream`），或需估算（`estimated`，如不支持 `stream_options` 的 openai_compat 上游）；结果写入 `Usage.usage_source`。
- 适配器只做协议转换与上游通信；不做计费、限流、路由（这些在 app 层）。
- 移除官方 `host`/`CallMachine`/`coroutine` 模型，改为直接 `async` + `Stream`（ADR-001）。

### 7.3 V1 Provider 清单

| # | Provider | 协议族 | 认证 | 来源 |
|---|---|---|---|---|
| 1 | openai | chat、responses、embeddings | Bearer | 移植 openai/openai_like + 新写 embeddings |
| 2 | azure（OpenAI） | chat、responses、embeddings | api-key / Azure AD | **新写**（复用 infra-cloud-auth） |
| 3 | azure_ai | chat、messages | api-key / Azure AD | 移植 + 补 chat |
| 4 | anthropic | messages、chat（原生） | x-api-key | 移植（6.3k 行，最成熟） |
| 5 | bedrock | chat（Converse）、messages（Invoke） | SigV4 | 移植 |
| 6 | vertex_ai | chat（Gemini）、messages（Claude）、embeddings | GCP OAuth | 移植 Claude 部分 + **新写 Gemini** |
| 7 | gemini（AI Studio） | chat、embeddings | API key | **新写**（与 vertex Gemini 共享转换） |
| 8 | mistral | chat、embeddings | Bearer | openai_compat 配置 + 差异钩子 |
| 9 | cohere | chat、embeddings | Bearer | **新写**（v2 chat 协议） |
| 10 | deepseek | chat、messages | Bearer | 移植 messages + openai_compat chat |
| 11 | xai | chat | Bearer | openai_compat 配置 |
| 12 | groq | chat | Bearer | openai_compat 配置 |
| 13 | fireworks_ai | chat、embeddings | Bearer | openai_compat 配置 |
| 14 | together_ai | chat、embeddings | Bearer | openai_compat 配置 |
| 15 | ollama | chat、embeddings | 无 | openai_compat 配置（/v1 兼容端点） |
| + | openai_compat | chat、embeddings | Bearer/自定义头 | 通用适配器；provider 由 TOML 声明（base_url、auth 头、参数差异） |

## 8. 关键模块设计

### 8.1 认证（app::auth + infra）

- API key 格式为 `sk-<prefix8>-<secret32>`（base62）。已签发 key 的 DB 记录只存 `sha256(key)` 与 prefix，比较用常量时间。未签发的 pending_claim 及其过期、吊销记录没有 secret/hash/prefix，不能参与认证，约束见 §6.1
- 解析顺序：Bearer / `x-api-key` 头 → 查内存 `moka` 缓存（TTL 60s，容量可配）→ 回源 Postgres → 组装 `Principal{key, team, org, user, scopes, effective limits}`。
- 失效按 §8.12 的事务 revision 与 `LISTEN/NOTIFY` 执行。key/team/org 的已知变更可按 team/org 到 key 的反向索引精确驱逐，user、membership、grant 等无法精确定位的授权变更清空 Principal 缓存。LISTEN 断开立即清空缓存，重新订阅并全量加载完成前停止使用旧快照准入。正常传播延迟取决于通知与重载耗时，不能承诺最大延迟仅为通知延迟。漏通知由默认 60s 的 revision 校验兜底，重载失败或无法在配置的同步期限内确认版本时 ready=false 并拒绝新准入。管理操作按当前角色授权，不依赖过期的 Principal 角色
- 无效 key 防护：hash 不存在的 key 做短 TTL（10s）负缓存；按来源 IP 与 key 前缀统计认证失败，超过阈值返回 429，防止随机 key 洪泛回源 PG。
- **管理面 bootstrap 状态机**：`uninitialized` →（用 `master_key` 调用 `POST /admin/v1/bootstrap` 创建首个 `platform_admin` 用户）→ `initialized`。进入 `initialized` 后 `master_key` 自动降级为 **break-glass**：默认禁用，只有引导配置显式开启 `break_glass = true` 时可用，每次使用写审计并发告警事件。`master_key` 任何时候都不能调用推理。
- **管理调用的角色来源**：带 `admin:*` scope 的 key 以其 owner user 的当前角色执行（权限随用户角色变化）；Service 所有的 key 必须在创建时显式绑定一个角色，且不得高于创建者的角色。
- 管理 UI 登录：OIDC（授权码 + PKCE）+ 本地管理员（argon2 密码）兜底；会话为服务端 session（Redis）。OIDC 首次登录 JIT 开户；IdP 组到平台角色/组织角色的映射在引导配置中声明，未映射的用户只获得登录资格、不获得任何角色。基于 cookie 的会话启用 CSRF 防护（双提交 token + `SameSite=Strict`）。

### 8.2 准入控制（Admission）

对请求涉及的每个作用域 `{key, team, membership, org, end_user, tag*}` 拒绝 blocked/expired 实体，模型权限取各层 allowed_models 的交集，空值继承上级，并为各实体实际配置的 `model_budgets` 增加对应的模型作用域。插件改写和历史展开完成后才能估算、预占，fallback 必须重新检查目标模型与 deployment 的授权

**限流与并发**继续使用 Redis。每个作用域**一个** Lua 脚本，一次完成该作用域的 rpm、tpm、tpd 与并发许可的检查和预占（hash tag 保证同 slot 原子）；各作用域的脚本**并行发出**，任一失败时对已成功的作用域发补偿脚本。准入前段的 Redis 串行往返因此为 1 轮（加失败时的 1 轮补偿）。完成后的结算与并发释放同样每作用域一个脚本，用 pipeline 异步执行，不阻塞响应。补偿失败依赖窗口或租约过期恢复，并告警。

- `rpm/tpm/tpd` 使用滑动窗口计数器；`tpd` 按 UTC 日历日计。tpm 计入哪些 token 按作用域配置：`input`、`output` 或 `total`（默认 `total`）。
- TPM/TPD 预占完整输入与受限输出；`n > 1` 时输出部分按 `n` 倍预占。完成后结算差额：预占所在窗口仍在当前滑动范围内时回调该窗口；已滑出时只把正差额计入当前窗口，负差额丢弃（不产生负计数）。
- 并发许可使用独立 request token 和 TTL，按 TTL/3 续约，释放与续约均校验 token，防止释放其他请求的许可。
- `/v1/messages/count_tokens` 只计入 rpm，不计 tpm、并发与预算，不创建 billing operation。

**硬预算**必须在 PostgreSQL 内原子检查并预占，不能关闭预占。选定 deployment 后，repository 在同一事务中先建立或读取 operation 幂等记录，再按固定主键顺序锁定所有适用的 `budget_accounts` 行，验证最新策略版本以及 `settled + reserved + upper_bound <= hard_limit`，插入调用意图与各作用域的 reservation，并增加 reserved。任一作用域失败则整笔事务回滚，不调用上游。硬预算拒绝返回 402，限流或并发拒绝返回 429 及 Retry-After，持久化不可用返回 503。重复准入只读取已有 operation，不重复增加 reserved。配置更新也锁定相关账户并更新策略版本，降低额度到已用及预占之下时阻止新准入，不撤销已有责任

`upper_bound` 包括展开后的输入、输出、reasoning、cache 写入和其他启用的计费单元，使用该次调用固定的价格版本及可执行的 provider 上限。适配器能力矩阵必须按模型与模态注明上界依据，覆盖文本、图片、文件、工具 schema 与消息封装。必须将输出和工具调用等限制实际传给上游，普通 tokenizer 点估计不能充当硬上界。无法取得可信输入 token 上界时用已验证的上下文容量作保守上界，独立计费的图像、工具等单元仍须分别界定，仍无法界定费用的模型或功能在硬预算作用域下拒绝调用。桥接、fallback 或请求内容改变后重新计算，不能复用另一种输入或模型的上界。超出目录契约的上游用量仍如实记账并告警，暂停该 deployment 的硬预算准入，不把供应商违约隐藏为保证成立

每个 attempt 使用新的 operation_id 并重新预占。前一次调用已经产生或无法确认的费用不得转给下一次尝试抵扣。预算周期固定为根请求准入时的 UTC 周期，跨日流和重试在该周期结算，不能把释放与扣费分散到两个周期。未知费用一直占用原 reservation，恢复规则见 §8.7

软预算越线在结算事务中创建去重的 `BudgetAlert` outbox 事件，同一作用域、周期和阈值仅创建一次。通知失败不影响已完成结算，不能用 Redis `SET NX` 代替可靠投递

Redis 故障时只有限流可显式配置 `fail_open`，此时降级为进程内近似计数并告警。并发上限默认 `fail_closed`，续约失败后取消对应调用，保留财务责任。硬预算和调用意图始终依赖 PG，PG 不可用或提交结果不明时不发送新的上游请求，不能被任何 `fail_open` 配置绕过。仅涉及允许降级的 Redis 功能时实例仍可 ready，否则拒绝对应请求

### 8.3 Router（app::router）

- **策略**（V1）：`weighted_random`（按权重/容量）、`least_busy`（在途数）、`lowest_latency`（EWMA 时延 / TTFT）、`usage_based`（剩余 rpm/tpm 容量最大）、`lowest_cost`。另有过滤器：`tags`（请求 tag 匹配 deployment tag）、`region`、`context_window`（预估 token 超窗口的 deployment 剔除）、`protocol`（无原生协议且无直接桥接的剔除，§7.1）。
- **候选集**：group 内 `enabled` 且未处于 cooldown、容量未满的 deployments → 硬钉选（见下）→ 过滤器 → 亲和 → 策略选择。
- **硬钉选（pinning）**：请求历史中含加密 reasoning（`reasoning.encrypted_content`，绑定上游 org）或 provider 专有 item 时，必须路由回产生它的 deployment（来源记录见 §8.15）。原 deployment 不可用时按 group 配置二选一：`strip`（剥离这些 item 后按正常候选集路由，记录有损）或 `fail`（默认，返回 409 并说明原因）。依据：`litellm/router_utils/pre_call_checks/encrypted_content_affinity_check.py`。
- **亲和（affinity）**：为提升上游 prompt cache 命中率，group 可开启亲和，亲和键可选 `key`、`session`（请求头 `x-litellm-session-id`）或 `prompt_prefix`（前 N 个 message 的 hash），映射 `亲和键 → deployment` 存 Redis，TTL 可配（默认 5 分钟）。亲和目标处于 cooldown、disabled 或容量已满时忽略亲和，并在选出新 deployment 后更新映射。优先级：硬钉选 > cooldown/enabled 过滤 > 亲和 > 策略。
- **重试**：`RetryPolicy` 按 `UpstreamError` 分类配置次数与退避（指数 + 抖动，尊重上游 `Retry-After`）；每次重试可换 deployment。
- **Cooldown（单一模型：熔断器 FSM）**：每个 deployment 一个熔断器（移植 `circuit-breaker`）：`Closed`（healthy）→ `Open`（cooling_down，持续 `cooldown_secs`，默认 5s）→ `HalfOpen`（probing，放行一个真实请求作为探测；成功回 Closed，失败回 Open）。状态存 Redis 跨实例共享，本地缓存 1s 刷新。成功/失败计数先在本地累加，每秒批量上报 Redis，不为每个请求增加 Redis 往返。**触发规则**写成 domain 纯函数，逐条对应旧系统实际行为（`litellm/router_utils/cooldown_handlers.py:487-548`），并有测试表：
  - 可触发的错误：429、401、402、404、408、5xx；其他 4xx 与连接错误不触发。
  - "孤立 deployment" = 所在 group 只有一个 deployment **且**没有 fallback 组。
  - 孤立 deployment：不因 429 熔断，不因 402 熔断，不适用失败率规则；只有本分钟失败率 100% 且请求数 ≥ 1000 时熔断。
  - 非孤立 deployment：429 立即熔断；本分钟失败率 > 50% 且请求数 ≥ 5 时熔断。
  - 每个 deployment 可配置 `allowed_fails` 覆盖上述规则。
- **全组不可用**：候选集为空（全部 cooldown 或 disabled）时，不再等待，直接进入 fallback；没有 fallback 时返回 429（全部因限流熔断）或 503（其他原因），`Retry-After` 取最早恢复时间。依据：`litellm/router.py:17054`。
- **主动探活（可选）**：group 可开启后台探活，由 §8.16 的选主任务按间隔对 cooling_down 的 deployment 发最小请求，结果写入共享健康态；探活请求按真实调用计费并标记 `probe`。
- **Fallback**：重试耗尽后按 group 的 fallback 链（按 `model_group_id`）切换；`context_window_fallbacks` / `content_policy_fallbacks` 按错误分类匹配，优先于通用 fallback。每个 fallback 目标重新执行授权（§6.3）与独立预占（§8.2）。
- **截止时间**：拆为四个超时，均可按 group 配置：`connect`（建连）、`ttft`（首个内容事件）、`idle`（流内两次事件的最大间隔）、`total_non_stream`（非流式整次请求）。流式请求不设总时长上限，避免切断长推理流；重试与 fallback 的累计时间受 `ttft` 预算约束。
- **流式提交点**：提交点 = 第一个**携带内容**的事件（文本、tool call、reasoning 的 delta）。在此之前，`message_start`、`ping`、`response.created` 等元事件由网关缓冲、不写给客户端，因此上游在提交点之前失败（例如 Anthropic 先发 `message_start` 再发 `overloaded_error`）仍可重试或 fallback。提交点之后上游失败，按协议写错误后结束：
  - Anthropic messages：`event: error`；
  - Responses：`response.failed`；
  - OpenAI chat（协议没有流内错误事件）：写一个 `data: {"error":{...}}` 后关闭连接，**不发** `[DONE]`。该行为由官方 SDK 契约测试验证（§11）。

### 8.4 推理管道（app::inference）

`InferencePipeline<P: Protocol>` 泛型实现 §4.2 的 10 步；四个协议族共享同一管道，差异只在协议适配（`Protocol` trait：如何从请求里取 model / max_tokens / stream 标志、如何从响应里取 usage、如何生成错误事件）。

- **客户端断开**：流式请求取消上游连接，保留已确认用量，标记 partial；缺失用量的估算不能覆盖真实上游账单，按 §8.7 保留 uncertain 和预占，由恢复流程处理。**非流式请求不因客户端断开而取消上游**：继续等待上游完成并按完整用量结算（上游会对完整生成计费，取消只会把精确账单变成 uncertain），结果丢弃。
- **流式 usage**：OpenAI chat 及 openai_compat 上游默认不在流中返回 usage，网关对上游**一律**注入 `stream_options.include_usage = true`；客户端自己没有请求 usage 时，网关在转发前剥离末尾的 usage chunk。上游不支持 `stream_options` 时（适配器声明），用 tokenizer 估算并标记 `usage_source = estimated`。依据：`litellm/router_utils/stream_usage_injection.py`。
- **Codex 加密 reasoning**：对 OpenAI/Azure 的 Responses 调用，网关一律带 `include: ["reasoning.encrypted_content"]`（网关以 `store=false` 调上游，不带它则存下的 reasoning 无法回放），客户端未请求时在响应中剥离。
- **embeddings 分批**与 **count_tokens** 见 §7.2；count_tokens 不经过 Router 的重试/fallback，失败直接返回。
- 所有步骤包在一个 `tracing` span 下（§8.9）。

### 8.5 响应缓存（app::cache + infra）

**缓存默认关闭，按 model group 显式开启 [设计方决定]**：对 `temperature > 0` 等非确定性请求默认缓存在语义上是错误的，因此由管理员按组判断是否适合缓存。L2（Redis）中的缓存内容用 team 级 DEK 加密存储（§8.13），Redis 中不保存明文提示与输出。

缓存仅保存可复用的推理结果，不保存完整 HTTP 响应或 Responses 资源。可缓存 chat/messages/embeddings，以及 §8.15 允许重建的 Responses 文本结果，流式请求只缓存成功完成的聚合结果。失败、partial、工具副作用、无法独立重放的 provider 状态或 reasoning 项不缓存

Cache key 使用规范化请求、protocol、model_group_id、路由配置版本和插件策略版本的 canonical JSON 哈希，namespace 按 team 隔离。`user` 或 metadata 如果被插件用于影响结果，其影响必须进入 key，否则该插件禁用缓存。`stream_options` 只影响当前输出封装，不得从命中响应中继承。L1 使用 moka，L2 使用 Redis，TTL 和请求级缓存控制延续原定配置

缓存条目还保存 `requested_group_id`、`served_group_id`、`deployment_id` 及该次 fallback 路径上需要授权的模型组。每次 L1/L2 命中后都按当前请求的 principal 和配置快照，重新检查这些组的 allowed_models、grants、租户归属及实际 deployment 的可用配置，与 Router 使用同一授权规则。来源记录缺失、资源已删除或禁用、当前权限不满足时视为 miss，不返回条目内容，走当前请求正常路由。零费用 UsageEvent 的 requested/served group 保留该来源，不把 fallback 结果改记成原请求模型。team 隔离与配置版本不能替代逐请求授权

Responses 查缓存之前先验证 `previous_response_id` 的存在、有效期、删除状态与 team 所有权，再取得完整历史作为 key 输入，不能靠缓存绕过这些检查。命中后走与未命中相同的输出插件、当前请求字段封装和 §8.15 资源创建。每次创建独立的 response ID、created_at、metadata 与 store 语义，删除一个 response 不会删除另一个同内容资源

缓存保存的是输出插件处理前的可复用结果，存储前经过组织的数据保留策略检查，每次命中仍执行当前输出插件。只在输出检查及账本提交成功后写缓存，缓存写失败不影响已提交结果。命中产生独立的零费用 operation 和 UsageEvent，`cache_hit=true`，仍按约定结算限流 token

### 8.6 插件扩展点（ports::plugin）**[设计方决定]**

```rust
#[async_trait]
pub trait Plugin: Send + Sync {
    fn id(&self) -> &str;
    fn hooks(&self) -> HookSet;                       // 声明订阅哪些 hook
    async fn pre_call(&self, ctx: &mut CallContext) -> PluginResult { Ok(Continue) }
    async fn during_call(&self, ctx: &CallContext) -> PluginResult { Ok(Continue) }   // 与上游并发；失败可中止
    async fn post_call(&self, ctx: &CallContext, out: &mut ResponseView) -> PluginResult { Ok(Continue) }
    async fn on_stream_chunk(&self, ctx: &CallContext, chunk: &mut ChunkView) -> PluginResult { Ok(Continue) }
    async fn on_event(&self, event: &DomainEvent) -> PluginResult;
}
```

插件按配置有序执行，各自配置 failure_mode 与超时。pre_call 不能修改 principal 或扩大权限，任何模型、历史、参数或 tag 改写都必须重新授权和计算准入边界，冻结后禁止在调用中改写。返回最终成功前等待所有 during_call 检查完成，fail_closed 的失败或超时必须阻止最终成功

非流式 post_call 在 HTTP headers 和 body 发出前执行，可以修改输出或拒绝。拒绝仍需结算已经产生的上游费用，不能缓存被拒绝结果。流式 on_stream_chunk 在每个 chunk 发出前执行，拒绝的 chunk 不得泄漏，流开始后终止使用协议错误事件。流式结束后的 post_call 只接收结束摘要，不能改写已经发送的内容，其失败可阻止最终成功事件。需要完整内容检查的插件必须声明 requires_full_response，流式请求默认拒绝，只有显式配置且有容量上限的完整缓冲模式才允许执行

`PluginResult = Result<PluginOutcome, PluginError>`，`PluginOutcome` 的变体与超时折算见 §6.6。`DomainEvent` 是枚举：`Usage(UsageEvent)`、`BudgetAlert`、`KeyLifecycle`（创建、轮换待领取、吊销、到期，不含明文）、`AdminAudit`（管理写操作摘要）。on_event 经 outbox 旁路投递，返回结果仅决定重试，不改变已完成的 HTTP 响应

- `during_call` 与上游并发执行，按插件配置选择模式：`monitoring`（不阻塞输出，失败只记录与告警）或 `blocking`（fail_closed 语义：首个内容事件写出前失败则取消上游并返回错误；流已开始后失败则按 §8.3 的协议错误写法结束流，UsageEvent 标记 `aborted_by_plugin`）。
- V1 内置插件只有 `webhook`（把 hook 调用 POST 到外部服务，实现外部 guardrail / 审计 / 通知），实现在 `infra-plugins`。OTel 与 Prometheus **不是插件**，只由 `infra-telemetry` 实现（§8.9），避免同一能力两条路径。
- guardrails、长尾 callback（Langfuse、Datadog…）后续作为插件实现，不修改管道。
- V1 不做动态加载（WASM/dylib），插件编译期注册。

### 8.7 Spend 账本（可靠计费）

**[设计方决定，审阅修订]** PostgreSQL 同时承载调用意图、硬预算账户和结算，不再使用 Redis Stream 或 confirmed/pending 计数判定预算。所有相关写入封装在同一个 repository 事务中，Redis 丢失不改变财务状态

```text
准备调用
  PG 准入事务，创建 operation、reservations，原子增加各账户 reserved
  PG 将 operation 从 reserved 改为 dispatched，提交确认后才发送上游
  provider 返回或中断
  PG 结算事务，锁定 operation 及各账户
    转移 reserved 到 settled
    写 spend_events、spend_rollups 和通知 outbox
    保存需要 store 的 Responses 资源
    将 operation 标记为 settled
  提交确认后发送最终成功响应
```

`billing_operations` 是不分区的持久化幂等记录，主键 operation_id，另有唯一 `(request_id, attempt_index)`。记录固定的 event_id、event_at、价格版本、费用上界、所属 team 及 response_id、租约 owner/generation、上游关联信息及 `reserved/dispatched/uncertain/settled/cancelled` 状态。每个调用只允许一次终态结算，重复结算返回已有结果，不再累加账户或 rollup

租约通过 PG 条件更新续约，恢复者取得新的 generation，原 worker 后续写入必须校验 generation。过期且仍为 reserved 的操作可以在锁内取消并释放预算，因为发送上游必须先成功转换成 dispatched。dispatched 的过期租约只转为 uncertain，不能证明上游未执行，不能因 TTL 到期释放预算或自动重放请求。提交结果不明时先按 operation_id 查询权威状态，不能生成新 ID 再写一次

调用完成时，在同一事务内锁定 operation，再按与准入相同的顺序锁定全部预算账户，扣除该 operation 的 reserved 并增加实际 settled，写入唯一事件、rollup、outbox 及终态。读者只能看见转换前或转换后，不存在对账延迟造成的漏计或双计。缓存命中使用同一流程的零费用 operation，不发送上游。软预算通知与管理写操作审计也写入各自业务事务

进程在上游处理期间崩溃，或收到响应后尚未结算就崩溃，PG 中仍存在未决责任。恢复任务按 provider 支持的查询或用量账单核对，获取可靠结果后幂等结算。不支持查询的 provider 必须由授权管理员在审计下处理，记录证据和 estimated/verified 标记，不能静默按零费用结案。客户端断开后只有确认上游已结束且取得完整权威用量才能正常结算，部分已知值可记录为证据，不能提前释放剩余预占。只有估算值或执行状态未知时保留 uncertain 及预算占用。人工释放之前还必须确认原 worker 已终止且上游不会继续执行，不能只凭租约失效认定费用已结束。待核对量超过配置阈值时停止该 deployment 的新调用并告警

PG 故障期间不接收新的计费调用。在途响应不能成功提交结算时不返回最终成功，内存重试仅用于缩短恢复时间，不能代替 PG 中的责任记录。这里保证已提交事实不丢、未知责任可追踪，并不声称能与外部 provider 组成分布式事务或自动重建其精确账单。PG 节点故障保证以 §4.1 的同步持久化及安全提升策略为前提，见 [PostgreSQL 同步复制文档](https://www.postgresql.org/docs/15/warm-standby.html)，核对日期为 2026-10-31

`spend_events` 以固定 event_at 按月 RANGE 分区，主键 `(event_at, event_id)`，事件关联 billing_operations。全局去重由不分区的 operation 终态转换保证，不使用分区表上的单列 `ON CONFLICT(request_id)`。重试保留原 event_at，跨月不能重新生成分区键。PostgreSQL 的分区唯一约束必须包含分区键，见 [官方限制](https://www.postgresql.org/docs/15/ddl-partitioning.html#DDL-PARTITIONING-DECLARATIVE-LIMITATIONS)，核对日期为 2026-10-31

spend_events 明细默认保留 13 个月，spend_rollups 永久保留。未决 operation 及其分区不得清理，已结算 operation 在详情过期后保留不含正文和 secret 的最小幂等墓碑，防止迟到任务重新扣费。rollup 主键包含 scope、period_type、period_start、model_group、provider，各行按固定主键顺序写入。预算账户按原始 operation/reservation 及账本审计核对，不从过期明细或 Redis 重建财务真相，不在线覆盖正在写入的账户

PG outbox 工作者至少一次投递插件通知，使用独立 event_id 供接收方去重。通知发送后才标记已投递，失败可重试，过期任务可接管。它只传播已提交事实，不负责财务结算。请求/响应正文默认不入账，按 team 开启时经过 redaction，Responses 正文保留规则由 §8.15 独立控制

### 8.8 成本与模型目录

- 移植 `cost`（Decimal 定价、分层价格）与 `model-catalog`（解析 `model_prices_and_context_window.json`、精确/大小写不敏感查找）。
- 目录来源：编译期内嵌快照 + 定时从配置 URL 刷新（移植 `model-catalog-refresh` 策略）+ DB 中按 deployment 的价格覆盖（自定义/私有模型）。
- 去掉旧目录中与 Python 实现绑定的字段解释，只解析 V1 需要的定价与能力字段；未识别字段忽略并在加载报告中计数。
- **刷新由单点执行**，§8.16 的选主任务拉取远程目录并执行完整性校验（沿用官方规则，至少 50 个模型、条目数相对上一版收缩不超过 50%，参考 `model-catalog-refresh/src/policy.rs`）。通过后在同一事务写入 `catalog_versions`、递增 §8.12 的 revision 并发出通知。各实例按配置同步规则加载新版本，不承诺同一时刻切换，每个 operation 固定所用价格版本。失败保留 last-good 版本并告警，重载超出同步期限按 §8.1 停止新准入
- 每次准入固定当前 `price_version`（§8.7 已写入 billing operation），结算与事后核对都用该版本，可重算。
- **供应链信任**：官方默认源是 GitHub raw 上的 `BerriAI/litellm` main 分支。V1 默认**不开启**远程刷新；开启时 URL 必须显式配置，并可配置期望的内容签名或固定 commit。

### 8.9 可观测性

- **Trace**：OTel（OTLP gRPC/HTTP），遵循 GenAI semconv：`gen_ai.operation.name`、`gen_ai.provider.name`、`gen_ai.request.model`、`gen_ai.response.id`、`gen_ai.usage.input_tokens/output_tokens` 等；span 结构：`request` → `admission` / `router.attempt[n]` → `provider.call`。
- **Metrics**（Prometheus `/metrics`，命名 `litellm_*`；**标签基数约束**：只用 `model_group`、`provider`、`deployment`、`status_class`、`protocol` 等随部署规模而非租户规模增长的标签；`org` 仅对引导配置中列出的白名单组织输出，其余聚合为 `other`；**禁止**以 team、key、user、end_user、request_id 作标签——这些维度通过 spend 查询与 trace 获得）：
  - 请求：请求数/失败数、端到端与上游时延、TTFT、网关自身开销、tokens、spend、缓存命中、deployment 状态/cooldown/fallback、亲和命中率、桥接有损次数（按桥接器）、MCP tool 调用数。
  - 计费：未决 operation 数与最老年龄（按状态 reserved/dispatched/uncertain）、恢复任务滞后、outbox 积压与最老年龄、`price_missing` 次数、准入/结算事务时延与锁等待时间。
  - 配置传播：每实例的快照版本与年龄、NOTIFY 端到端延迟、LISTEN 重连次数。
  - 后台任务：每个任务的最近成功时间、失败次数、当前 leader。
  - 上述每类均配 SLO 告警规则（随部署产物提供）。
- **日志**：`tracing` JSON 结构化日志；移植官方 `tracing` crate 的 `SecretRedactor`，所有 `SecretValue` 在 `Debug`/日志中自动脱敏。
- **审计**：所有管理面写操作写 `audit_log`（谁、何时、对象、前后差异）。

### 8.10 MCP 网关（app::mcp + infra-mcp）

- 移植 `gateway-mcp` 的 native 部分（基于 `rmcp`）：streamable HTTP 客户端侧、streamable HTTP / stdio 上游、多 server 聚合 + tool 名前缀、静态认证（bearer / api_key / basic / 自定义头）、per-server `allowed_tools`。丢弃 `legacy.rs`。
- 按 key/team 授权可见的 server 与 tool，每次可能计费的工具调用同样经过 §8.2 与 §8.7，独立持久化意图、预占及结算。固定每次调用价格也必须先预占，未知执行结果不能自动重放有副作用的工具

MCP server 定义由管理 API 维护并存 DB。组织管理员只可创建本组织的 streamable HTTP 上游，使用同组织凭证并遵循 endpoint 绑定及 SSRF 策略

stdio 仅允许 platform_admin 注册为全局资源，组织通过 grant 使用，不能修改 command、args、env、cwd 或 executable。注册项只能引用部署镜像内预装的可执行文件，不执行 shell 拼接或运行时包下载。子进程使用显式环境变量白名单，不继承网关的 DB、KEK、云凭证或挂载目录，部署配置将其放在独立受限执行环境中并限制文件、网络和资源访问。未配置该隔离能力时禁用 stdio，不在网关进程权限下退化执行。此限制基于 [MCP stdio 子进程语义](https://modelcontextprotocol.io/specification/2025-06-18/basic/transports)，核对日期为 2026-10-31

- **会话模型 [设计方决定]**：官方 `gateway-mcp/src/sessions.rs` 使用进程内的 `LocalSessionManager`，`Mcp-Session-Id` 落到其他实例会失效，与无状态多实例部署冲突。V1 网关对客户端使用 streamable HTTP 的**无状态模式**（不签发 `Mcp-Session-Id`），每个请求独立完成；上游会话按调用建立或由实例内连接池复用，不跨实例共享。因此 V1 不支持依赖服务端会话的能力（服务端主动通知、sampling、elicitation），与 §2.2 的范围一致。
- **工具计费事件**：`UsageEvent` 分为 `LlmUsage` 与 `ToolUsage` 两个变体；`ToolUsage` 记录 server、tool、调用次数与单价。rollup 的 `model_group` 维度对工具事件使用固定哨兵值 `mcp:<server_id>`，保证主键非空。
- **tools/list 过滤**：聚合后的工具清单按 principal 的授权过滤；按 `(server 集合版本, principal 授权版本)` 缓存，任一 grant、server 或 allowed_tools 变更通过 §8.12 的快照版本使缓存失效。
- V1 不做：上游 OAuth2/DCR/BYOK、SSE 上游、OpenAPI→MCP 生成（扩展点保留）。

### 8.11 管理 API（api-http::admin）

- 前缀 `/admin/v1`，资源：`organizations`、`teams`、`users`、`memberships`、`keys`（含 `rotate`）、`end-users`、`tags`、`model-groups`、`deployments`、`credentials`、`mcp-servers`、`grants`、`plugins`、`spend`（查询/聚合）、`audit-logs`。
- `GET /v1/models` 与 `GET /v1/models/{id}`（数据面）只返回调用方 principal 可访问的模型组（组织私有 + 已授权的全局 − key/team 收窄）。
- 约定：JSON；游标分页；乐观并发（`version` 字段 + `If-Match`）；OpenAPI 3.1 由 `utoipa` 从代码生成，作为 console 的类型来源。
- **幂等**，写操作支持 `Idempotency-Key`，存 `idempotency_keys` 表，`(principal_id, key)` 唯一，保留 24 小时。同 key 不同请求摘要返回 422，查询和重放均重新验证当前权限。记录与业务写入在同一事务内完成，普通响应可以重放。请求摘要不保存原始敏感字段，含密钥明文的响应禁止入表

key 创建、rotate、claim 必须带 `Idempotency-Key`，记录只保存请求摘要、完成标志与资源 id。只有成功提交该次签发事务的调用可返回明文一次，其他并发调用、重试及重复 claim 返回 409 `secret_already_issued` 与当前授权下可见的 key id，不再生成或返回 secret。事务回滚则允许以原幂等键重试。提交结果未知时查询该记录，已提交按 409 处理，确认未提交才可重新执行。调用方若丢失首次响应，通过仍可用的旧 key 或管理登录撤销新 key，再以新幂等键重新签发，不延长或恢复旧 key 的宽限期。即使幂等记录过期，已 active 的记录也不能再次 claim
- 授权：每个 handler 通过 `app` 用例调用 `domain::authz`，不在 handler 里写权限判断。删除操作遵循 §6.1 的级联矩阵。
- **spend 查询**：`GET /admin/v1/spend` 参数为 `scope_type`、`scope_id`、`from`/`to`（闭开区间，UTC）、`granularity`（day/month）、`group_by`（model_group、provider、tag 中的若干）与游标分页，结果来自 `spend_rollups`；`GET /admin/v1/spend/events?request_id=` 按请求查明细（来自 `spend_events`，可见范围受 RBAC 限制）。
- **导出**：`POST /admin/v1/spend/exports` 创建异步导出任务（CSV 或 Parquet，按组织与时间区间），由 §8.16 的任务执行，产物通过有时效的下载链接获取；导出走只读副本。

### 8.12 配置与热更新

- **引导配置**（TOML，启动时读取，文件变更热加载可热更新部分）：监听地址、Postgres/Redis 连接、secret 后端、KEK 引用、OTel 端点、日志级别、默认限流/超时、启用的插件及其参数、openai_compat provider 声明。
- **业务配置**（DB，经管理 API 修改）：模型组、deployments、凭证、组织/团队/key、预算、MCP server。
- 变更传播使用单行 `config_revision`。所有影响配置快照或 Principal 的写入，包括删除、级联、后台任务与 seed，在同一 repository 事务中更新实体、递增 revision 并执行 `pg_notify('litellm_config', payload)`，事务提交后由 PG 投递。payload 只包含 revision 和受影响范围，不含 secret。递增使用受行锁保护的事务更新，不以 sequence 或各实体的 `max(version)` 代替，事务回滚时 revision 也回滚

各实例在直连 DSN 的专用连接上先执行并提交 LISTEN，再用新的一致性读事务加载快照及其 revision，加载期间缓冲通知。单实例只运行一个重载任务，连续 revision 可只重建受影响组织或全局部分，缺号、范围不完整或读取时数据库 revision 已超过该通知时全量重载。快照和已应用 revision 一起原子发布，不能用某个组织的局部重载冒充更高全局 revision 已全部应用。Principal 缓存项绑定其配置 generation，不能被使用新 generation 的请求复用，防止驱逐期间旧回源结果重新入缓存。旧通知可以忽略，失败不推进 revision。每 60s 从主库读取这一个 revision，不同即全量重载并清空 Principal 缓存，开销不随组织数增长。断线重连遵循相同的先订阅后快照流程，准入与 ready 规则见 §8.1

以上顺序与提交语义依据 [PostgreSQL LISTEN](https://www.postgresql.org/docs/15/sql-listen.html) 和 [NOTIFY](https://www.postgresql.org/docs/15/sql-notify.html)，核对日期为 2026-10-31
- 可选 `seed` 文件（TOML）：首次启动声明式导入模型组与 deployments（便于 GitOps），之后以 DB 为准。导入在 advisory lock 下执行，并记录 `seed_hash`，同一 hash 只导入一次，多实例同时启动不会重复导入。
- **启动校验**：`schema_meta` 表保存 `schema.sql` 的内容 hash，二进制在编译期嵌入同一 hash；启动时不一致即拒绝启动，避免新旧二进制与 schema 混用。`litellm-server check-config <file>` 子命令离线校验引导配置与 seed 文件（语法、引用完整性、secret 引用格式），供发布前使用。
- **启动顺序**，读取并校验引导配置，初始化 secret 后端与 KEK，连接 PG 并校验 `schema_meta`，连接 Redis（失败按 §8.2 的降级策略处理），建立并提交 LISTEN，再从一致性快照加载价格目录 last-good 版本、业务配置和 revision，处理加载期间积压的变更，启动后台任务调度器，最后监听端口并置 ready

### 8.13 凭证与 Secret

- provider 凭证遵守 §6.3 的 owner 与 endpoint 绑定，私有 deployment 禁止使用网关宿主默认云身份，必须使用同组织的显式凭证或受限身份。凭证存 `credentials` 表，信封加密：每条记录随机 DEK（AES-256-GCM）加密明文，DEK 被 KEK 包裹；KEK 来自 env 或外部 secret manager。
- 也可只存外部引用：`secret://aws-sm/<name>`、`secret://gcp-sm/...`、`secret://azure-kv/...`、`secret://vault/...`（移植 `secrets-*` 后端，去掉 `compatibility.rs`、`PythonSecretRead`）。
- 云凭证链（SigV4 / GCP ADC / Azure AD）移植 `auth-aws/gcp/azure`，令牌缓存与提前刷新。
- **外部引用与宿主身份的权限**：`secret://` 外部引用与宿主默认云身份（IRSA、GCP ADC 等）只允许 `platform_admin` 在全局凭证中使用；组织凭证只能以内联加密方式存储。否则组织管理员可借网关自身的身份读取平台或其他租户的 secret。
- **凭证类型**：`credential_kind` 为枚举，每种有自己的结构校验：`api_key`、`aws`（access key / secret / session token / role ARN + external id）、`gcp_service_account`（SA JSON）、`azure_client_secret`（tenant / client id / secret）、`azure_api_key`。部署位置信息（region、project、location）属于 deployment，不放在 credential。
- **KEK 轮换**：KEK 带 `kek_id`，可同时配置多个（一个 active，其余只用于解密）。轮换流程：配置新 KEK 为 active → §8.16 的后台任务分批将所有 wrapped DEK 用新 KEK 重新包裹（rewrap，不触碰密文）→ 全部完成后旧 KEK 可下线。KEK 丢失等于该 KEK 包裹的全部凭证不可恢复，因此 KEK 必须存放在有备份的外部 secret manager 中，灾备见 §13。
- **其他静态加密**：Responses 正文（§8.15）与 L2 缓存内容（§8.5）使用 team 级 DEK 加密，team 级 DEK 同样由 KEK 包裹；删除组织时 crypto-shred 其 DEK。

### 8.14 出站 HTTP

- 移植官方 `http` crate：唯一 reqwest 构建点（clippy 禁令保留）、连接池按 (provider, endpoint, TLS 配置) 复用、HTTP/2、代理、`UrlPolicy`（禁止访问私网/元数据地址，防 SSRF，用于用户可控的 URL，如图片 URL、组织私有 deployment 的自定义 base_url 校验；平台管理员可为特定全局 deployment 放行内网地址，如 ollama）。

### 8.15 Responses 状态存储 **[决定，网关自存]**

所有 provider 都以 `store=false` 调上游，由网关维护 Responses 资源。每次请求，包括缓存命中，都生成新的 `resp_` + ULID，响应封装使用本次请求的 metadata、store 和 created_at，不复用缓存中的 ID 或时间戳

`store=true` 时保存 `{id, team_id, owner_user_id, key_id, model_group_id, origin_deployment_id, previous_response_id, input_snapshot, output_items, response_envelope, usage, created_at, expires_at}`。input_snapshot 是本次实际使用的完整历史快照，续接只读取父响应的 snapshot 加其 output 和本次 input，不再遍历并重复拼接祖先。response_envelope 保留 status、error、incomplete_details 及允许交付的部分 output，completed、failed、incomplete 都是可保存和读取的生成终态

**存储去重**：完整快照会让存储随对话轮数平方增长（100 轮约 5,050 份 item 拷贝，大块 tool 输出被反复复制）。因此 item 正文按内容 hash 存入 `response_items`（team 内去重，team 级 DEK 加密），`input_snapshot` 与 `output_items` 只保存 item hash 的有序列表。续接读取仍是一次查询（父响应的引用列表 + 批量取 item），存储按"每轮新增 item"线性增长，引用列表本身很小。item 按引用计数在清理任务中回收。

**来源记录**：含加密 reasoning 或 provider 专有状态的 output item 记录 `origin_deployment_id`，供 §8.3 的硬钉选使用。

**数据保留控制**：team 可配置 `store_policy`：`honor`（尊重客户端，默认）、`force_false`（一律不保存正文，OpenAI SDK 默认 `store=true` 时也不保存）、或缩短保留期上限。depth 由父响应加一并检查上限，展开后的大小和 token 上限在准入前检查。instructions 按协议单独处理，不隐式继承父请求的顶层 instructions

previous_response_id、GET 和 DELETE 均做两层校验，同一 team，且调用方是创建者（同一 owner user，Service 所有的 key 则要求同一 key），team_admin 及以上角色可访问本团队全部资源。不满足、跨 team、已删除、过期或 store=false 的 ID 一律返回 404，不泄漏存在性。参考路径为 `litellm/proxy/hooks/responses_id_security.py:175-210`，实现尚待 CodeGraph 索引可用后核验。GET 返回已保存生成终态的完整协议封装，包括 failed/incomplete 的原因与部分 output。只有 completed 可作为 previous_response_id，其他生成终态在授权检查后返回 400 `previous_response_not_completed`，不把读取权限等同于续接资格。尚在生成的资源通过 operation.response_id 及同样的 team/创建者校验识别，返回明确的未完成错误。续接准入时锁定父资源并检查状态，以该次检查为删除并发的先后边界，DELETE 成功后不得开始新的引用，已通过检查的请求可完成

非流式响应与流式最终成功事件必须等待响应资源及最终 operation 结算的同一 PG 事务提交。已得到可信终态及用量的 incomplete/failed 同样在结算事务中保存资源。费用仍 uncertain 时可单独持久化已确认的 Response 终态，不能因此释放预算或将 operation 标为 settled，后续结算复用同一 response_id。输出插件拒绝的内容不得进入可读取的正文。流式 response.created 只表示 ID 已分配，不能承诺完整内容已经可取。store=false 时不保存正文资源，仍保存必要计费事实，GET/DELETE/续接不可用。GET 不暴露数据库内部字段

DELETE 对 completed/failed/incomplete 均执行软删除并立即禁止读取与后续引用。保留期默认 30 天，可按 team 配置，所有读取都检查 expires_at，不能仅等待后台清理。后台分批清理这三个生成终态中已删除或过期的资源，回收 item 引用，不删除账本或释放 uncertain 预占。账务恢复不得重建已经保存过的 Response 正文，资源是否已保存记录在 operation 中并保留至幂等墓碑，避免迟到结算复活被删除或过期的资源。V1 不对 responses 分区。incomplete 可以由输出上限触发并带部分输出，参见 [OpenAI reasoning 文档](https://developers.openai.com/api/docs/guides/reasoning)，核对日期为 2026-10-31

provider 的 opaque item 和 reasoning 状态不能假定跨 provider 可移植。适配器保存续接所需的自包含状态，对不支持的桥接或 fallback 在调用前明确拒绝，不静默丢弃。V1 的 Responses 缓存仅允许无此类状态、无工具副作用的文本输出，命中重建资源后再持久化。background=true 和 conversation 对象仍返回 400

Codex 的典型用法是客户端 `store=false` 并自己携带包含 `encrypted_content` 的完整 input（不依赖网关存储）。这类请求同样按 §8.3 的硬钉选路由：网关在返回给客户端的加密 item 中编码 `origin_deployment_id`（包裹格式在网关内部定义，转发上游前还原为原始密文），下一次请求据此路由回原 deployment，无需查库。

### 8.16 后台任务与选主

所有需要单实例执行的周期任务由统一的 `JobScheduler` 管理。选主使用 PG advisory lock，**必须**在 `postgres.listen_url` 直连上获取（PgBouncer transaction 模式下会话级 advisory lock 不可用）；持锁实例断线即自动释放，其他实例接管。每个任务记录最近成功时间与失败次数（§8.9）。

| 任务 | 周期 | 说明 |
|---|---|---|
| 分区预创建 | 每日 | `spend_events` 提前创建未来 3 个月分区；另建 DEFAULT 分区兜底，DEFAULT 分区中出现数据即告警 |
| 分区清理 | 每日 | 按保留期 DETACH + DROP `spend_events` 过期分区（未决 operation 引用的分区跳过） |
| billing 恢复 | 每分钟 | 处理过期租约的 operation（§8.7） |
| outbox 投递 | 持续 | 多实例可并行领取（`FOR UPDATE SKIP LOCKED`），不需要选主 |
| Responses 清理 | 每小时 | 分批删除过期与已删除的资源，回收无引用的 `response_items` |
| key 生命周期 | 每分钟 | 宽限期到期、到期失效、周期自动轮换 |
| 目录刷新 | 可配（默认关闭） | §8.8 |
| KEK rewrap | 按需 | §8.13 |
| spend 导出 | 按需 | §8.11 |
| 幂等记录清理 | 每小时 | `idempotency_keys` 过期行；billing 墓碑按 §8.7 规则保留 |
| 主动探活 | 按 group 配置 | §8.3 |

## 9. 数据模型（`scripts/schema.sql` 概要）

| 表 | 说明 |
|---|---|
| `organizations`、`teams`、`users`、`memberships`、`api_keys`、`end_users`、`tags` | 租户与身份；`limit_policy` 列为 JSONB（由 domain 校验结构） |
| `api_keys` 签发约束 | 已签发记录必须有 hash/prefix，未签发的 pending_claim 及其 expired/revoked 记录均为空，含 predecessor_key_id、claim_expires_at，每个前任最多一条 pending_claim 记录 |
| `model_groups`、`deployments`、`model_price_overrides` | 路由与定价；`owner_org` 可空，唯一约束 `(owner_org, name)`（用 `NULLS NOT DISTINCT`） |
| `credentials` | 加密凭证及 owner_org、allowed_provider、allowed_origins，跨组织引用规则见 §6.3 |
| `mcp_servers` | MCP 定义；`owner_org` 可空 |
| `grants` | 全局资源 → org/team 的使用授权；每种资源一个可空外键列（`model_group_id`、`mcp_server_id`）+ `CHECK (num_nonnulls(...) = 1)`，grantee 同理（`org_id`、`team_id`），由外键保证引用完整性（§6.1） |
| `responses` | V1 使用不分区表保证 id 全局唯一，含 expires_at 索引，对 completed/failed/incomplete 的已删除或到期资源分批物理清理，含 owner_user_id、key_id、origin_deployment_id |
| `response_items` | `(team_id, content_hash)` 主键，加密的 item 正文与引用计数（§8.15） |
| `team_deks` | team 级 DEK（被 KEK 包裹），用于 Responses 正文与 L2 缓存加密 |
| `idempotency_keys` | `(principal_id, key)` 唯一，请求摘要、完成标志、资源 id、过期时间，只有不含 secret 的普通响应可保存并重放，密钥签发按 §8.11 处理 |
| `config_revision` | 单行事务递增版本，随所有影响快照或 Principal 的变更同事务更新，供通知与定期一致性校验使用（§8.12） |
| `catalog_versions` | 价格目录版本、内容 hash、来源、生效时间（§8.8） |
| `spend_exports` | 导出任务状态与产物位置（§8.11） |
| `schema_meta` | `schema.sql` 内容 hash（§8.12） |
| `job_runs` | 后台任务最近执行记录（§8.16） |
| `plugins` | 插件实例配置（启用、顺序、参数） |
| `billing_operations` | 不分区，operation_id 主键，唯一 (request_id, attempt_index)，持久化意图、租约、终态及最小去重墓碑 |
| `budget_accounts` | 按 scope、可选 model_group、period_type、period_start 唯一，保存 settled、reserved、策略版本 |
| `budget_reservations` | (operation_id, account_id) 主键，保存费用上界及结算状态 |
| `spend_events` | 按固定 event_at 月分区，主键 (event_at, event_id)，通过 operation 终态保证全局幂等 |
| `spend_rollups` | (scope_type, scope_id, period_type, period_start, model_group, provider) 主键的聚合 |
| `event_outbox` | 已提交通知及投递状态，event_id 唯一，软预算告警另有 scope/period/threshold 去重键 |
| `audit_log` | 管理审计 |
| `ui_sessions` | 不建表，放 Redis |

可变业务实体含 created_at、updated_at、version，追加账本与事件使用各自不可变标识，不套用实体更新规则。keys/teams/users/orgs/responses 支持 deleted_at，账本和幂等墓碑不得经管理删除接口移除

Redis 键空间统一前缀 `lgw:`，同一限流作用域使用 hash tag `{scope:id}`，包括 `rl:{scope:id}:{window}`、`conc:{scope:id}`、`cd:{deployment}`、`aff:{group}:{affinity_key}`、`cache:{ns}:{hash}`（加密内容）、`sess:{id}`、`authfail:{ip}`。不保存权威 spend、财务 reservation 或唯一计费事件。`spend_events` 另建 DEFAULT 分区兜底（§8.16）

**DDL 变更流程**（遵循用户规范：`schema.sql` 为 SSOT、不用迁移机制、删除重建）：开发环境直接重建；生产环境每次 DDL 变更必须附带数据转换脚本，流程为"全量备份 → 重建 → 用转换脚本恢复数据 → 校验行数与 spend 汇总一致"，在维护窗口执行，并保留回滚预案（恢复备份）。

## 10. 非功能需求 **[设计方决定，待基准验证]**

| 指标 | 目标 |
|---|---|
| 网关自身开销 | 原 p50 < 1 ms、p99 < 5 ms @ 2,000 RPS 目标撤回，计划阶段测量含 PG 同步提交的端到端开销并冻结发布门槛，禁止扣除 DB 时间 |
| 流式首字节附加时延 | 包含准入和 dispatched 提交，计划阶段按数据库 RTT 与同租户账户争用实测并冻结门槛 |
| 关键路径往返预算 | 一次未命中缓存的计费请求在上游调用前：Redis 串行往返 ≤ 2 轮（限流并行脚本 + 可能的补偿，§8.2）；PG 同步提交事务 2 次（准入、dispatched），上游返回后 1 次（结算）。计划阶段按此预算建模延迟，超出视为设计回归 |
| 单实例内存 | 空载 < 150 MB |
| 计费责任 | 已确认提交不丢，每次上游尝试均有 PG 意图，未知结果保留 uncertain 及预占，恢复不能重复结算，依赖 §4.1 的 PG 持久性条件 |
| 可用性 | 实例无本地权威状态，Redis 故障按功能降级，PG 无法持久提交时停止新计费调用，优先保证预算和账本正确性 |
| 启动 | < 2 s 可服务（目录快照内嵌） |

## 11. 测试策略

- **入口**：唯一 `cargo test --profile release-fast --test test_suite`；`tests/test_suite/` 按 crate 分模块，覆盖单元与集成测试；生产代码中无 `#[cfg(test)]` 模块。因此测试只能经由 pub API：domain 的规则函数设计为 pub 纯函数；app 层用例通过 ports trait 注入测试用的基础设施实现（替换的是基础设施，例如内存版 Repo，不伪造业务数据）。
- **凭证与录制 [决定]**：15 个 provider 的真实凭证由用户提供，计划中设"凭证配置 + 真实响应录制"前置里程碑；录制文件脱敏后入库。
- **单元**：domain（authz、限额判定、成本计算、周期计算、Usage 归一化、状态迁移、cooldown 触发规则、滑动窗口算法）要求 100% 覆盖（关键业务模块）；app（管道、router、admission）≥ 90%。
- **算法单一实现**：限流滑动窗口、cooldown 触发、预算判定的算法只在 domain 中实现一次（pub 纯函数）。Redis Lua 脚本只做原子封装，用同一组表驱动用例在 testcontainers 的真实 Redis 上运行，与 domain 结果逐项对照；Redis 降级时的进程内计数器直接调用 domain 算法。不允许出现第三套独立实现。
- **pub 边界**：测试只经 pub API。除 domain 纯函数外，app 内部需要单独验证的组件（router 选择、桥接器）通过 `litellm-app::testing` 模块显式暴露，该模块在文档中列出且不被 server 使用。

**Provider 与发布门禁**。本地模式允许缺凭证的 live 用例标记 skipped，必须在结果中列出原因，不能算通过。发布仍使用唯一 cargo test 入口，通过 `LITELLM_TEST_MODE=release` 选择严格模式，预检 15 个 provider、通用适配器、其声明的每个协议族、流式与非流式能力。适用的 live 用例、官方 SDK 契约测试或故障恢复测试缺依赖、缺凭证、跳过或失败，入口均返回非零。能力不适用项由受审阅的矩阵声明，不能运行时静默跳过。发布报告记录 tip SHA、镜像摘要、配置版本、SDK 锁定版本、模型目录版本与每项实际执行结果

**协议一致性**。Rust test_suite 启动网关并调用独立 Node 测试进程，使用真实的 [OpenAI TypeScript SDK](https://developers.openai.com/api/docs/libraries) 和 [Anthropic TypeScript SDK](https://platform.claude.com/docs/en/cli-sdks-libraries/sdks/typescript)，版本固定在锁文件中，不依赖 Python。HTTP 请求录制回放只是适配器测试，不能替代 SDK 的反序列化、流解析、工具循环、取消和 Responses 续接验证。SDK 支持情况核对日期为 2026-10-31

**集成与故障注入**。testcontainers 启动真实 PG 和 Redis，通过公共 HTTP/API 观察行为。provider 正常输入输出使用脱敏录制或 live 数据，故障由网络代理、进程终止及基础设施暂停注入，不伪造 provider 业务响应。以下验收必须进入发布矩阵，设计修订不等于这些测试已经执行

| 场景 | 必须观察到的结果 |
|---|---|
| 私有 deployment 引用全局凭证，或修改已绑定 origin | 管理写入或调用被拒绝，攻击方 endpoint 未收到共享凭证，重定向不能携带认证信息离开绑定 origin |
| org_admin 提交 stdio command/env 或修改全局注册项 | 请求被拒绝且不启动进程，受允许的执行环境无法读取网关 secret 或其他租户文件 |
| 两次相同 Responses 请求命中缓存 | 返回不同 ID 和各自 metadata，删除其中一个不影响另一个，store=false 不产生可取资源，已删除父 ID 不能经缓存继续引用 |
| 并发请求竞争最后一份硬预算 | 成功预占总额不超过剩余额度，长输入、fallback 涨价、跨周期结束和未知费用都不能绕过预算 |
| reserved 提交后、dispatched 提交后、上游完成后分别 kill -9 | 未发送的意图可安全取消，可能已执行的意图保留 uncertain 与 reservation，恢复不会重复调用或静默丢掉责任 |
| 结算提交成功但 ACK 丢失，重复恢复且跨月重投 | 只有一次账户转换、事件及 rollup 增量，原 event_at 不变，明细清理后墓碑仍阻止重复结算 |
| Redis 清空、PG 中断、PG 安全故障切换 | Redis 不影响财务真相，PG 无法提交时不发新上游调用，所有已确认终态可恢复 |
| post_call 拒绝非流式结果，on_stream_chunk 拒绝指定内容 | 客户端收不到被拒绝的 body/chunk，已发生费用仍记账，不能写入可命中的成功缓存 |
| 使用官方 SDK 创建、流式解析、续接、GET、DELETE 与取消 | 协议结果、错误和状态可见性与 §8.15 一致 |
| 带既有 Responses ID 的回滚演练 | 按 §13 排空或显式重建历史，不能把新 ID 发送给旧系统，无法保留上下文时明确告知客户端 |
| Codex 风格 `store=false` + 加密 reasoning 的多轮对话，期间原 deployment 熔断 | 续接请求总是回到原 deployment；原 deployment 不可用时按 `strip`/`fail` 配置执行，不出现 `invalid_encrypted_content` |
| Claude Code 多轮会话开启亲和 | 同一会话命中同一 deployment，上游 cache_read 用量可见；亲和目标熔断后切换并更新映射 |
| 提交点之前上游失败（先 message_start 后 overloaded_error） | 客户端看不到失败的元事件，请求被重试或 fallback 成功 |
| 提交点之后上游失败（chat / messages / responses 三种协议） | 官方 SDK 按 §8.3 的写法收到可识别的错误，chat 流不出现 `[DONE]` |
| 组内全部 deployment 熔断，有/无 fallback | 有 fallback 时切换；无 fallback 时 429/503 且 Retry-After 为最早恢复时间 |
| OpenAI chat 流式请求客户端未要求 usage | 账本有上游真实 usage，客户端收不到 usage chunk |
| embeddings 超过 provider max_batch | 结果顺序与输入一致，usage 为各子批之和；任一子批失败时整体失败且已成功子批照常计费 |
| 月初零点附近持续写入 | 分区已预创建，DEFAULT 分区无数据，写入无失败 |
| 吊销 key 后 LISTEN 断线重连 | 重连后被吊销的 key 立即不可用 |
| 删除组织 | 私有凭证 DEK 被删除且密文不可解，Responses 不可访问，账本与审计保留 |
| 非资源创建者读取同 team 的 Response | 返回 404；team_admin 可读取 |
| KEK 轮换 | rewrap 完成前后所有凭证均可解密，旧 KEK 下线后服务正常 |
| EndUser 数量上限前后请求未知 user，并发争抢最后一个名额 | 默认零预算始终无法调用上游，达到上限返回 end_user_capacity_exceeded，不省略 EndUser 作用域，同一身份不重复占名额，总数不越界，失败释放 Redis 许可 |
| 自动轮换待领取期间重启，并发 claim，签发事务回滚或提交后响应丢失 | 待领取记录没有 secret，重启后可领取，最多一次提交签发，重试返回 secret_already_issued 与 key id，回滚可重试，日志与幂等表没有明文，丢失响应可撤销后重新签发 |
| 同团队两个 key 分别拥有 X/Y 与仅 X 权限，第一个请求 X 后 fallback 到 Y 并填充 L1/L2 缓存 | 第二个请求不收到缓存的 Y 结果，重新路由后若无可授权候选则失败，撤销 grant 或禁用来源 deployment 后也不能返回该缓存 |
| 短图片 URL、文件引用、工具 schema、桥接及 fallback 的硬预算准入 | 每种支持输入的费用上界覆盖适配器契约中的全部计费单元，不依赖字节估算触发阈值，无法界定的硬预算调用在发送前拒绝 |
| 低版本行更新但表的 max(version) 与行数不变，删除后插入保持行数，丢通知，启动加载期间并发更新 | 事务 revision 均递增，回滚不递增，所有实例经通知或定期校验收敛，局部重载不得跳过其他组织变更，重载失败时不推进已应用 revision |
| PITR 恢复点之后存在已结算与未决调用，provider 无逐请求查询能力 | 新库在维护模式拒绝计费调用，按原时间线恢复租户归属、预占及幂等记录，重复导入不双计，证据不足保持阻断，恢复后不会复活已吊销 key 或已删除资源 |
| SDK 读取已保存的 incomplete 部分输出与 failed 原因，随后 DELETE 或到期，再执行迟到结算 | GET 保留状态、原因与允许交付的正文，续接只允许 completed，删除与过期后返回 404，迟到结算不重建正文且不因删除释放未决预算 |
| crate 依赖检查的允许图与禁止图 | provider 适配器依赖 infra-providers-core 可通过，core 反向依赖具体适配器、无关 infra 依赖 core 及任意循环均失败 |

**压力验收**。使用 oha/k6 测量包含 PG 同步提交的端到端开销，覆盖同组织热点账户和多组织负载。计划阶段先冻结目标、硬件、数据库 RTT、同步复制拓扑及负载模型，再决定是否通过发布门槛，不能测试后降低阈值。另检查未决 operation 的数量、最老年龄和恢复耗时，确保容量限制与告警能阻止无限积压

## 12. 移植矩阵（官方 crate → 新 crate）

| 新 crate | 来源（官方 crate） | 处理 |
|---|---|---|
| util | error、secret-value、tracing（redactor 部分）、framer | PORT |
| protocol | llms-types | PORT，补 embeddings；去掉 `serde_compat` 中的 Python 兼容 |
| infra-http | http | PORT |
| infra-providers-{core,openai,anthropic,aws,google,azure-ai,misc} | llms（按 provider 家族拆分） | REWORK：去 `host`/`coroutine`/`python-compat`，改实现 ports trait |
| infra-cloud-auth | auth、auth-types、auth-aws、auth-gcp、auth-azure | PORT |
| infra-secrets | secrets、secrets-types、secrets-{aws,google,azure,hashicorp} | REWORK：删 `compatibility.rs`、`PythonSecretRead`、`os.environ/` 协议 |
| infra-redis | redis-client、cache-redis | PORT/REWORK |
| infra-cache-memory | cache-memory | PORT |
| infra-catalog | model-catalog、model-catalog-refresh | PORT/REWORK |
| infra-tokenizer | token-counter、token-counter-{fast,tiktoken,huggingface} | REWORK：删 `python_json.rs` |
| domain::cost | cost | PORT |
| app::router | circuit-breaker（FSM） | PORT FSM；router 本体新写 |
| infra-mcp / app::mcp | gateway-mcp（native、relay、sessions） | REWORK：删 `legacy.rs` |
| api-http | gateway、gateway-inference、gateway-auth（形状参考） | REWORK |
| app::inference + infra-providers-* | inference、inference-chat、inference-messages、inference-responses | REWORK：provider 分发逻辑并入适配器与 Router；`inference-responses/src/ids.rs` 的 id 编码思路参考用于 §8.15 的来源编码；`websocket.rs`（Responses WebSocket）V1 DROP |
| — | host、host-http、host-native、host-python、python-bridge、python-compat、callbacks-legacy-python、coroutine、testkit、litellm、router、router-core、router-types、config、core-utils、db、gateway-management、gateway-ui、cache（trait 面过宽）、cache-disk、cache-response、cache-azure-blob、cache-gcs、cache-s3、cache-qdrant-semantic、cache-redis-semantic、cache-valkey-semantic、spend-clickhouse、storage-clickhouse、inference-ocr、inference-transcription、secrets-cyberark | DROP（V1）；`router` 依赖 `os.environ/` 与 pydantic 布尔解析，不移植。对象存储缓存、语义缓存、ClickHouse、CyberArk 在后续版本按新接口重新引入 |
| — | cache-testing、db-testing、redis-testing、inference-testing | DROP；测试辅助在 `tests/test_suite` 中按 §11 的规则重写 |

本矩阵覆盖官方 workspace 全部 73 个 crate（逐一核对官方 `litellm-rust/crates/` 目录）。

## 13. 一刀切上线

新系统使用独立 PG 和 Redis 命名空间，建立组织、团队、模型及凭证并签发新 key。切换前完成 §11 的严格发布门禁、内部流量验证和包含同步提交的压测，保存旧 URL/key 的安全恢复配置，验证旧服务、凭证和配额仍能处理流量。回滚窗口内旧系统保持可服务，不能提前改成仅能查账的只读系统

正常切换由客户端同时更新 base URL 和 key。Responses 客户端需要记录每个会话所属入口，继续请求必须带该入口对应的 key，不能按响应 ID 格式猜测其来源

回滚时先停止向新系统创建新的根会话，新会话切回旧系统。如果新服务仍可安全运行，已持有新 Responses ID 的会话继续使用新入口、新 key 及原有授权完成排空，GET/DELETE 也留在新系统。排空模式仅允许切换前已有根会话的续接，并设置明确截止时间，不能通过创建新的根会话延长回滚窗口

如果新系统不可用或继续运行不安全，客户端只能把其持有的完整、可移植历史提交给旧系统，省略新 previous_response_id，并使用旧 key。历史不完整或含无法移植的 opaque/reasoning 状态时，必须明确要求重开会话，不能声称无损回滚或静默丢弃上下文。截止时间内未排空的会话也适用这一规则，客户端不支持该行为时不得进入一刀切发布

新系统的 PG、账本和恢复任务在回滚后继续保留，处理未决 operation、查询和删除请求，不能因入口切回而释放未知费用预占。发布演练必须覆盖一次已创建新 response 的真实续接，以及新服务不可用时的显式重开流程。只有排空结束、未决费用处理完成且数据保留义务满足后，才关闭新入口或最终下线旧系统

### 13.1 灾备

| 组件 | RPO | RTO（目标，计划阶段按环境冻结） | 恢复方式 |
|---|---|---|---|
| PostgreSQL 节点故障 | 0，仅限满足 §4.1 的已确认提交 | 分钟级 | 安全故障切换到包含已确认 WAL 的同步副本 |
| PostgreSQL 逻辑损坏与 PITR | 不承诺 0，恢复点至停写点的数据必须另行核对 | 取决于证据恢复与核对，不能沿用分钟级承诺 | 保留原时间线和 WAL，在隔离副本提取责任记录，按下文恢复门禁处理 |
| Redis | 不保证（不保存财务事实） | 秒级 | 全部丢失时：限流窗口与并发许可清零（短时间内可能放宽，告警）、cooldown 与亲和重建、缓存冷启动、UI 会话失效需重新登录；账本与预算不受影响 |
| KEK | 0（必须存于有备份的外部 secret manager） | 取决于 secret manager | KEK 丢失且无备份 = 其包裹的凭证、Responses 正文、缓存不可恢复：凭证需重新录入，Responses 视为过期，不影响账本 |
| 实例 | 无状态 | 秒级 | 重新调度；未决 operation 由恢复任务接管（§8.7） |

PITR 前先停用所有数据面与旧恢复 worker 的写入及上游调用能力，确认旧 worker 已终止，保留原集群快照、完整可用 WAL、timeline history 与备份，不能在恢复新库后覆盖这些证据。PITR 只恢复指定时间点的数据库状态，不会撤销之后发生的上游费用。原时间线须在隔离环境恢复，经过损坏范围检查后提取恢复点到停写点的 operation、reservation、价格版本、租户归属、结算和幂等墓碑，不能仅按 provider 账单创建缺少本地归属的新记录。时间点与时间线语义参见 [PostgreSQL PITR 文档](https://www.postgresql.org/docs/15/continuous-archiving.html)，核对日期为 2026-10-31

新库在核对完成前保持维护模式，禁止新计费调用与自动恢复重放。用原 operation/event id 幂等导入可信记录，在隔离状态重建并核对预算账户与 rollup，保留可能已发送调用的 uncertain 责任及预占。provider 账单仅作为用量证据，必须能关联到本地 operation，汇总金额不能替代租户归属。证据不足或原时间线无法恢复时保持阻断并升级人工处理，不能默认零费用、释放未知预占或承诺无损恢复。恢复门禁还要核对恢复点之后的 key 吊销、权限收窄与资源删除，避免旧权限或已删除正文复活。只有责任记录、预算、去重与授权状态均核对完成并留存审计，才允许解除维护模式

V1 为单区域部署；跨区域主备不在 V1 范围，扩展点为 PG 跨区域副本与只读的跨区域入口。

## 14. ADR 清单（实现阶段写入 `docs/adrs/`）

下表编号仅用于本设计引用，正式 ADR 编号接续已有目录，不覆盖既有 usage ADR

| ADR | 决定 |
|---|---|
| 001 | 去除 host/CallMachine/coroutine，provider 为直接 async trait + Stream |
| 002 | 协议族 + 显式桥接，不用 OpenAI chat 作为中枢格式 |
| 003 | 预算周期以日历对齐的周期 ID 计数，无 reset job |
| 004 | PG 是预算与账本的唯一权威，预占和结算在同一事务内转换 |
| 005 | 每次 attempt 使用独立 operation_id，非分区幂等记录守护分区账本 |
| 006 | 业务配置存 DB，经 LISTEN/NOTIFY + ArcSwap 热更新；引导配置用 TOML |
| 007 | 凭证信封加密（DEK + KEK） |
| 008 | 插件为编译期 trait + webhook，不做动态加载 |
| 009 | 本分支删除旧实现（除 LICENSE、docs/superpowers 与 docs/adrs），参考代码从 `main` 读取 |
| 010 | 资源归属：全局 + 组织私有，`(owner_org, name)` 唯一，私有优先解析 |
| 011 | Responses 状态由网关统一存储，上游一律 `store=false` |
| 012 | 调用前持久化意图，提交结算后发送最终成功，outbox 只传播已提交事实 |
| 013 | 临时盘、Redis Cluster、PgBouncer 下运行，PG 同步持久化为财务保证的部署前提 |
| 014 | 凭证 owner/origin 绑定，stdio 仅平台注册并在受限环境执行 |
| 015 | 推理缓存与 Responses 资源分离，输出检查先于发送，回滚保留会话归属 |
| 016 | 桥接矩阵：单跳桥接、禁止链式，对话中途有损 fallback 默认禁止 |
| 017 | 路由优先级：硬钉选 > 健康过滤 > 亲和 > 策略；cooldown 只用熔断器 FSM 一种模型 |
| 018 | 流式提交点为第一个内容事件，此前缓冲元事件并允许重试 |
| 019 | MCP 对客户端使用无状态 streamable HTTP，V1 不支持服务端会话能力 |
| 020 | 后台任务统一调度，选主用直连 DSN 上的 advisory lock |
| 021 | Usage 为互不相交的计量字段集合，各 provider 显式映射 |
| 022 | Responses item 按内容 hash 去重存储，访问校验为 team + 创建者两层 |

## 15. 风险

| 风险 | 影响 | 缓解 |
|---|---|---|
| Provider 边角行为（参数差异、流式事件格式）重写后回归 | 高 | 优先移植官方已有转换代码；录制真实响应回放；live 测试 |
| 一刀切切换窗口内暴露未知缺陷 | 高 | 灰度期内部流量 + 契约测试 + 保留旧系统可回切 |
| Gemini / Azure OpenAI / Cohere / embeddings 需新写 | 中 | 排在 provider 阶段前部；参考 Python 实现的行为（只读参考，不复刻其结构） |
| Responses 状态链展开放大 input（长链 → 大请求、高成本） | 中 | 快照深度与输入容量限制，硬预算按 §8.2 的费用上界预占 |
| "删除重建"DDL 规范与生产账本保留的张力 | 中 | §9 DDL 变更流程：备份 → 重建 → 转换脚本恢复 → 校验 |
| 多实例下限流/预算的并发正确性 | 高 | 限流使用 Redis Lua，财务使用 PG 事务，验证并发及崩溃恢复 |
| 同租户预算账户争用与同步复制延迟 | 高 | 在计划阶段实测并冻结性能门槛，不以异步记账绕过。同一组织的每个计费请求在准入和结算时都要锁 org/team 级 `budget_accounts` 行，高并发下在热行上串行化。若实测不达标，备选方向是账户分片（一个逻辑账户拆为 k 个子账户，额度按片切分并在片间再平衡），该方案会改变 §8.2 的判定逻辑，需单独设计评审后才能采用 |
| 每个计费请求 3 次同步复制的 PG 事务 | 高 | 计入 §10 的往返预算并在压测中单列；不合并 reserved 与 dispatched（合并后崩溃时无法区分"未发送"与"可能已执行"） |
| Codex 加密 reasoning 与跨 deployment 路由 | 中 | §8.3 硬钉选 + 来源编码；原 deployment 不可用时按配置剥离或报错 |
| MCP 无状态模式限制 | 低 | V1 范围内不需要服务端会话能力；后续如需要，会话状态外置到 Redis |
| 无上游查询能力的未知费用 | 高 | 保留预占及审计核对流程，积压超阈值停止新调用 |
| 删除 Python 代码后参考不便 | 低 | 主 checkout 保持 `main`；移植矩阵逐项注明来源路径 |

## 16. 设计 Review 记录（三轮）

2026-10-31 的补充审阅发现 8 个 P1、2 个 P2。本次修订覆盖下表，状态仅表示设计已修改，不表示实现、测试或发布已经通过。原记录中 Redis Stream 保证不丢账、confirmed/pending 已解决竞态及配置回切即可回滚的结论撤回，以本版正文为准

| 轮次 | 问题 | 修订位置与验收契约 |
|---|---|---|
| 一 | P1 共享凭证可发往租户 endpoint | §6.3、§8.13，禁止私有引用全局凭证，绑定 provider/origin，禁止携密重定向 |
| 一 | P1 stdio 配置越过租户权限 | §8.10，仅平台预注册且隔离执行，组织只可管理 HTTP 上游 |
| 一 | P1 缓存重放 Responses 资源 ID | §8.5、§8.15，缓存仅复用结果，每次独立创建并持久化资源 |
| 二 | P1 崩溃或 Redis 故障丢账 | §4.1、§8.7，调用前 PG 意图，未知责任留存，最终成功等待提交 |
| 二 | P1 confirmed/pending 漏计或双计 | §8.2、§8.7，删除该方案，以 PG 原子账户转换替代 |
| 二 | P1 分区表单列唯一键不可实现 | §8.7、§9，非分区 operation 去重，事件主键包含固定分区键 |
| 二 | P1 硬预算缺少并发上界 | §8.2，强制预占全部可计费单元，无法界定上界则拒绝，重试独立预占 |
| 三 | P1 输出已发送才执行插件 | §4.2、§8.6，非流式与 chunk 检查先于发送，完整检查需缓冲或拒绝流式 |
| 三 | P2 缺凭证及模拟 SDK 可误报通过 | §11，发布模式任何适用项 skipped 都失败，执行真实官方 SDK |
| 三 | P2 新 Responses 状态不能直接回切 | §13，既有会话排空或显式重建，不能迁移时明确重开 |

前序审阅已补充的模型过滤、key 轮换、软预算告警、健康检查、参数策略、EndUser/tag、资源归属、crate 拆分、metrics 基数和部署角色继续保留。逐作用域补偿仅适用于 Redis 限流许可，硬预算已改为 PG 事务，不沿用原补偿方案

**第三次审阅（2026-10-31，独立 reviewer，三轮顺序执行）**：共 53 项发现（功能完整性 20、逻辑一致性 21、架构质量 12），引用的参考代码证据已逐项抽查属实。其中分区唯一键、计费可靠性、准入顺序、硬预算、ready 依赖、fail_open、凭证越权、stdio、Responses 缓存等已由上表的修订覆盖；其余 33 项本次修订如下：

| 轮次 | 问题 | 修订位置 |
|---|---|---|
| 一 | 缺 chat/messages→responses 桥接、桥接矩阵、thinking/cache 映射 | §7.1 |
| 一 | Codex 加密 reasoning 绑定上游 org | §8.3 硬钉选、§8.4、§8.15 |
| 一 | 无 prompt cache 亲和路由 | §8.3 |
| 一 | 流式 usage 未注入；usage 来源 | §7.2、§8.4 |
| 一 | count_tokens 语义 | §7.2、§8.2、§8.4 |
| 一 | embeddings 分批与格式 | §7.2 |
| 一 | EndUser 识别来源与数量上限 | §6.1 |
| 一 | request_id 来源、traceparent、响应头 | §4.3 |
| 一 | 状态机未枚举 | §6.6 |
| 一 | 生命周期级联与 grants 引用完整性 | §6.1、§9 |
| 一 | 管理面 bootstrap、master_key、admin key 角色、OIDC、CSRF、幂等存储 | §8.1、§8.11 |
| 一 | KEK 轮换、凭证类型、外部引用权限 | §8.13 |
| 一 | 目录刷新选主、版本、供应链 | §8.8 |
| 一 | 后台任务与选主、分区预创建 | §8.16 |
| 一 | 全组熔断、enabled 管理态、主动探活 | §6.3、§8.3 |
| 一 | MCP 会话与多实例冲突、工具计费事件、tools/list 缓存 | §8.10 |
| 一 | spend 查询、明细、导出 | §8.11 |
| 一 | Usage 归一化与计量字段 | §6.4 |
| 一 | 灾备 | §13.1 |
| 一 | 移植矩阵未覆盖全部 crate | §12 |
| 二 | TPM 计量口径、n>1、跨窗口结算、tpd | §8.2 |
| 二 | cooldown 两套模型、旧规则转述不准 | §8.3 |
| 二 | 总 deadline 切断长流、提交点未定义 | §8.3 |
| 二 | fallback 命名空间、requested/served group、别名优先级 | §6.3、§7.1 |
| 二 | Responses 平方级存储、只校验 team | §8.15 |
| 二 | key 吊销时延、负缓存 | §8.1 |
| 二 | 周期时间源、ISO 周、策略校验 | §6.1 |
| 二 | 缓存默认开启 | §8.5 |
| 二 | PluginOutcome、KeyLifecycle 事件、during_call 描述重复 | §6.6、§8.6 |
| 二 | 非流式请求被客户端中断 | §8.4 |
| 二 | chat 流内错误写法 | §8.3 |
| 二 | seed 并发导入、全量校验成本 | §8.12 |
| 三 | 轮换明文经 webhook、master_key 常驻、正文明文存储 | §6.1、§8.1、§8.13、§8.15 |
| 三 | Redis 往返次数 | §8.2、§10 |
| 三 | 热点账户与 PG 事务次数 | §15 |
| 三 | 大请求体处理成本 | §5.3 |
| 三 | 分层矛盾、ports 全表、插件 crate、遥测双路径 | §5.1、§5.2、§8.6 |
| 三 | 测试 pub 边界与算法多实现 | §11 |
| 三 | 可观测性缺口与标签基数 | §8.9 |
| 三 | schema 版本校验、check-config、启动顺序 | §8.12 |
| 三 | 管理查询与数据面共用连接池 | §4.1 |
| 三 | 快照规模与明文凭证常驻 | §5.3 |

**后续三轮审阅修订，2026-10-31**。在上述补充版本上发现的 6 项 P1 与 2 项 P2 已修改正文，原有冲突规则由下表对应章节替代。§11 补入逐项验收场景，状态仅表示设计修订完成，尚未实现或执行验收

| 轮次 | 问题 | 修订位置与行为 |
|---|---|---|
| 一 | P1 EndUser 上限后跳过默认策略 | §6.1、§8.2，未知身份仍绑定默认策略，满额拒绝，并发创建在组织锁内检查 |
| 一 | P1 密钥领取、hash 存储与幂等响应冲突 | §6.1、§6.6、§8.1、§8.11、§9，领取时才生成 secret，敏感响应不入幂等表，重复签发返回冲突并提供撤销恢复路径 |
| 一 | P1 缓存绕过 fallback 授权 | §4.2、§8.5，缓存记录实际来源，命中后重新授权，失败按 miss 处理 |
| 二 | P1 字节估算不构成硬预算上界 | §5.3、§8.2，按模型与模态验证全部计费单元，无法界定则拒绝硬预算调用 |
| 二 | P1 配置更新漏通知后无法收敛 | §8.1、§8.12、§9，事务 revision 与 NOTIFY，先 LISTEN 后快照，定期校验兜底 |
| 二 | P1 PITR 不能靠 provider 账单恢复归属 | §13.1，拆分故障类型的 RPO/RTO，保留原时间线，核对责任与授权状态后解除维护模式 |
| 三 | P2 Responses 非 completed 的读取与清理缺失 | §6.6、§8.15、§9，三个生成终态都可读取、删除及过期，续接单独限制，迟到结算不复活资源 |
| 三 | P2 provider 公共层不在依赖白名单 | §5.2，仅允许具体 provider 适配器依赖 core，禁止反向边与环 |

实现计划必须把 §11 的验收场景映射到具体任务和发布证据，并在设计与计划匹配审查时核对。本次未读取源码，worktree 无 CodeGraph 索引，移植来源的实现质量仍需在索引可用后验证

## 17. 留给实现者的事项

- 各 crate 内部模块划分、私有类型命名。
- 具体退避参数默认值、缓存容量默认值（需写入示例配置并文档化）。
- console 的页面结构与组件库（遵循 OpenAPI 生成的类型）。
- 压测工具与脚本的具体选择，PG 拓扑和性能门槛须在实现计划批准前冻结
- provider 费用上界与未知用量核对能力矩阵，必须在对应适配器实现前确认，不得以普通估算代替硬预算契约
