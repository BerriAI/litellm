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

### 4.2 一次推理请求的生命周期

```
HTTP 入口
  1 Authenticate，固定 principal 与配置版本
  2 Resolve、授权、展开 Responses 历史、pre_call，改写后重新验证并冻结请求
  3 Admission，取得各作用域的限流与并发许可
  4 Cache.lookup，命中取得可复用结果，未命中由 Router 选择候选 deployment
  5 PG 事务持久化调用意图及全部预算预占，缓存命中使用零费用意图
  6 未命中时调用 provider，每次 retry/fallback 均重新授权并持久化独立 attempt
  7 非流式先执行 post_call，流式先检查每个 chunk 再写出
  8 PG 事务结算账本及预算，必要时保存本次 Responses 资源
  9 提交成功后返回非流式响应或流式最终成功事件
 10 限流结算、并发释放、可选缓存写入，旁路通知从 PG outbox 投递
```

PG 准入和结算均在成功响应的关键路径上。流式内容可以在最终结算前发送，但必须先有持久化意图，结算失败不能发送最终成功事件。缓存命中也经过输出插件和资源创建。所有退出路径都执行限流与并发清理，财务预占仅能按 §8.7 的状态转换释放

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
│   ├── infra-providers-core/     # 适配器公共件：错误分类、SSE 解析、参数策略、桥接器注册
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
│   ├── api-http/                 # axum：推理路由、admin 路由、MCP 服务端、UI 静态资源
│   └── server/                   # 唯一 bin：组合根（读取配置、装配依赖、启动）
├── console/                      # 新管理 UI（TS + React + Vite，独立构建，产物由 server 托管）
└── tests/
    └── test_suite/               # 唯一测试入口（集成 + 单元测试模块，按 crate 分目录）
```

### 5.2 依赖规则（由 CI 中的 `cargo deny`/自定义检查固化）

```
api-http ──► app ──► domain
   │          │        ▲
   │          ▼        │
   │        ports ─────┘ (ports 只依赖 domain + protocol + util)
   │          ▲
   │      infra-* ──► ports, domain, protocol, util
   ▼
server（唯一允许同时依赖 api/app/infra 的 crate）
protocol, util：叶子，不依赖任何内部 crate（protocol 可依赖 util）
```

- `domain` 只依赖 `util`（以及 `serde`/`time`/`rust_decimal` 等纯库）。
- `api-http` **不得**依赖任何 `infra-*`；它通过 `app` 暴露的服务接口工作。
- 可见性默认 `pub(crate)`；跨 crate API 显式 `pub`。

### 5.3 运行时并发模型

- tokio 多线程 runtime；每请求一个 task；CPU 密集（token 计数、大 JSON 转换）> 阈值时 `spawn_blocking`。
- 只读配置快照通过 `ArcSwap<Snapshot>` 共享，热更新原子替换，热路径无锁。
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

- **EndUser 自动创建 [设计方决定]**：请求带未知 `user` 时自动创建，继承组织的默认 EndUser `LimitPolicy`；组织可关闭自动创建（关闭后未知 user → 403）。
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
| `Budget` | `hard_limit`、`soft_limit`、`period`（`Day/Week/Month/Total`，UTC 日历对齐；**[设计方决定]** V1 只支持 UTC，不支持按时区对齐） |
| `RateLimits` | `rpm`、`tpm`、`max_concurrency`、`tpd` |

**[设计方决定]** 与旧系统的差异（为"干净"而简化）：
- 预算统一用 `LimitPolicy` 值对象挂在实体上，取代旧系统一半内联、一半 `BudgetTable` 的混用。
- 预算周期用**日历对齐的周期 ID**（如 `2026-10`）做计数键，不需要"reset job"，也没有 `budget_reset_at` 漂移问题。
- `Project`、访问组（access group）、JWT→key 映射不进 V1；模型访问控制统一为 `allowed_models`（支持 model group 名与通配）。
- Key 必须属于 Team（旧系统允许游离 key），使权限与计费归属总是确定的。
- **Key 轮换**：`rotate` 生成新 key 并返回明文一次；旧 key 进入 `rotating` 状态，在宽限期（默认 24h，可配）内仍可用，到期自动失效。可配置周期自动轮换（新 key 通过插件事件投递，例如 webhook）。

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
| `Deployment` | 一个可调用的上游：provider、upstream model id、endpoint、credential 引用、权重、rpm/tpm 容量、超时、region、tags |
| `RoutingPolicy` | 每个 group：strategy、retry policy、fallback 链（generic / context_window / content_policy）、cooldown 参数 |
| `ModelSpec` | 来自价格目录：上下文窗口、能力标志、定价 |

**资源归属 [决定]：全局 + 组织私有。**
- `ModelGroup`、`Deployment`、`Credential`、`McpServer` 均带 `owner_org: Option<OrgId>`：`None` = 全局资源（只有 `platform_admin` 可管理），`Some(org)` = 组织私有资源（该组织的 `org_admin` 可管理，只对该组织可见，即 BYOK）。
- 唯一性：`(owner_org, name)` 唯一，全局资源与各组织私有资源可同名。
- 解析顺序：请求的模型名先在调用方组织的私有 ModelGroup 中查找，找不到再查全局。
- 使用授权：全局资源需通过 `grants`（resource → org / team）显式授权才可用；组织私有资源默认对本组织所有 team 可见，可再用 team 级 `allowed_models` 收窄。
- 私有 Deployment 只能引用同组织的 Credential，不能引用全局或其他组织的 Credential。组织使用全局资源时只能调用获 grant 授权的全局 ModelGroup/Deployment，不能复制其 Credential 引用或修改其 endpoint
- Credential 绑定允许的 provider 和规范化 endpoint origin，写入配置及每次出站前均验证。全局绑定仅由 platform_admin 修改，组织不能通过 grant 获得全局凭证明文或重新绑定权。携带凭证的请求禁止自动重定向，避免将认证信息发往其他 origin
- 计费：私有 deployment 照常计算成本并计入组织 spend（BYOK 场景下成本用于展示与预算，组织可将价格覆盖为 0）。

### 6.4 用量与成本

- `Usage`：input/output/reasoning/cache_read/cache_write tokens、音频/图片单元、请求次数；各 provider 返回统一归一化为它。
- `Price`：从目录解析（§8.8），支持阈值分层（`_above_Nk_tokens`）、cache 读写价格、reasoning 价格、service tier。
- `Cost = price.apply(usage)`，用 `rust_decimal::Decimal`（禁止 f64 记账）。
- `UsageEvent` 包含 event_id、operation_id、request_id、attempt_index、principal、team/org/user/end_user、tags、model_group、deployment、provider、usage、cost、status、时延、cache_hit。每次可能计费的 attempt 独立结算，以 operation_id 幂等，request_id 用于聚合整次请求，不能丢弃失败尝试产生的费用
- provider 专有用量随 Usage 保留，经桥接与流聚合传到成本计算，不用隐藏字段旁路传递。遵循既有 [usage ADR](../../adrs/adr_001_provider_usage_fields_ride_as_usage_extras.md) 的信息保留原则，计价前由对应适配器验证扩展字段

### 6.5 领域错误

`DomainError`：`Unauthenticated`、`Forbidden`、`BudgetExceeded{scope}`、`RateLimited{scope, retry_after}`、`ModelNotFound`、`ModelNotAllowed`、`ContextWindowExceeded`、`ContentPolicy`、`UpstreamError{class}`、`InvalidRequest`。`api-http` 按调用协议（OpenAI vs Anthropic 错误格式）映射为 HTTP 响应。

## 7. Provider 层

### 7.1 协议族 + 显式桥接 **[设计方决定]**

不采用"所有请求先转成 OpenAI chat 再转出"的 hub 模型（旧 LiteLLM 的做法，信息有损）。采用：

- `litellm-protocol` 为每个协议族定义强类型：`chat`、`messages`、`responses`、`embeddings`（来源：移植 `llms-types`，补 embeddings），未知字段保留在 `extra` 以便透传。
- 每个 provider 适配器**原生实现**它真正支持的协议族。
- 协议不匹配时走 `app::bridge` 中的**显式桥接器**（`messages→chat`、`responses→chat`、`chat→messages`），桥接器声明自己有损的字段，有损转换写入 trace attribute。`responses→chat` 桥接器在调用前由 §8.15 的状态存储展开 `previous_response_id` 为完整历史。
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

- API key 格式：`sk-<prefix8>-<secret32>`（base62）。DB 只存 `sha256(key)` 与 prefix；比较用常量时间。
- 解析顺序：Bearer / `x-api-key` 头 → 查内存 `moka` 缓存（TTL 60s，容量可配）→ 回源 Postgres → 组装 `Principal{key, team, org, user, scopes, effective limits}`。
- 失效：key/team/org 变更时经 Postgres `LISTEN/NOTIFY` 广播，各实例精确驱逐缓存（§8.12）。
- Bootstrap：配置中的 `master_key`（通过 secret 引用）仅用于首次创建 `platform_admin` 与管理操作，不可调用推理（职责分离）。
- 管理 UI 登录：OIDC（授权码 + PKCE）+ 本地管理员（argon2 密码）兜底；会话为服务端 session（Redis）。

### 8.2 准入控制（Admission）

对请求涉及的每个作用域 `{key, team, membership, org, end_user, tag*}` 拒绝 blocked/expired 实体，模型权限取各层 allowed_models 的交集，空值继承上级，并为各实体实际配置的 `model_budgets` 增加对应的模型作用域。插件改写和历史展开完成后才能估算、预占，fallback 必须重新检查目标模型与 deployment 的授权

**限流与并发**继续使用 Redis。逐作用域执行 Lua 检查并预占，使用 hash tag 保证该作用域的原子性，失败时补偿已取得的许可。`rpm/tpm/tpd` 使用滑动窗口计数器，TPM/TPD 预占完整输入与受限输出，完成后结算差额。并发许可使用独立 request token 和 TTL，按 TTL/3 续约，释放与续约均校验 token，防止释放其他请求的许可。补偿失败依赖窗口或租约过期恢复，并告警

**硬预算**必须在 PostgreSQL 内原子检查并预占，不能关闭预占。选定 deployment 后，repository 在同一事务中先建立或读取 operation 幂等记录，再按固定主键顺序锁定所有适用的 `budget_accounts` 行，验证最新策略版本以及 `settled + reserved + upper_bound <= hard_limit`，插入调用意图与各作用域的 reservation，并增加 reserved。任一作用域失败则整笔事务回滚，不调用上游。硬预算拒绝返回 402，限流或并发拒绝返回 429 及 Retry-After，持久化不可用返回 503。重复准入只读取已有 operation，不重复增加 reserved。配置更新也锁定相关账户并更新策略版本，降低额度到已用及预占之下时阻止新准入，不撤销已有责任

`upper_bound` 包括展开后的输入、输出、reasoning、cache 写入和其他启用的计费单元，使用该次调用固定的价格版本及可执行的 provider 上限。必须将输出和工具调用等限制实际传给上游，普通 tokenizer 点估计不能充当硬上界。无法取得可信输入 token 上界时用已验证的上下文容量作保守上界，仍无法界定费用的模型或功能在硬预算作用域下拒绝调用。超出目录契约的上游用量仍如实记账并告警，暂停该 deployment 的硬预算准入，不把供应商违约隐藏为保证成立

每个 attempt 使用新的 operation_id 并重新预占。前一次调用已经产生或无法确认的费用不得转给下一次尝试抵扣。预算周期固定为根请求准入时的 UTC 周期，跨日流和重试在该周期结算，不能把释放与扣费分散到两个周期。未知费用一直占用原 reservation，恢复规则见 §8.7

软预算越线在结算事务中创建去重的 `BudgetAlert` outbox 事件，同一作用域、周期和阈值仅创建一次。通知失败不影响已完成结算，不能用 Redis `SET NX` 代替可靠投递

Redis 故障时只有限流可显式配置 `fail_open`，此时降级为进程内近似计数并告警。并发上限默认 `fail_closed`，续约失败后取消对应调用，保留财务责任。硬预算和调用意图始终依赖 PG，PG 不可用或提交结果不明时不发送新的上游请求，不能被任何 `fail_open` 配置绕过。仅涉及允许降级的 Redis 功能时实例仍可 ready，否则拒绝对应请求

### 8.3 Router（app::router）

- **策略**（V1）：`weighted_random`（按权重/容量）、`least_busy`（在途数）、`lowest_latency`（EWMA 时延 / TTFT）、`usage_based`（剩余 rpm/tpm 容量最大）、`lowest_cost`。另有过滤器：`tags`（请求 tag 匹配 deployment tag）、`region`、`context_window`（预估 token 超窗口的 deployment 剔除）。
- **候选集**：group 内未处于 cooldown、容量未满的 deployments → 过滤器 → 策略选择。
- **重试**：`RetryPolicy` 按 `UpstreamError` 分类配置次数与退避（指数 + 抖动，尊重上游 `Retry-After`）；每次重试可换 deployment。
- **Cooldown**：每个 deployment 一个熔断器（移植 `circuit-breaker` 的 FSM：Closed → Open → HalfOpen），状态存 Redis（跨实例共享）+ 本地缓存（1s 刷新）。触发规则移植旧语义：429/401/402/404/408/5xx 可触发；失败率 > 50% 且本分钟 ≥ 5 次请求；单 deployment 的 group 不因 429 熔断。参数可按 group 配置。
- **Fallback**：重试耗尽后按 group 的 fallback 链切换到其他 group；`context_window_fallbacks` / `content_policy_fallbacks` 按错误分类匹配，优先于通用 fallback。
- **流式约束**：首个字节写给客户端之前允许重试/fallback；之后上游失败 → 在流中写协议规定的错误事件并结束。
- **截止时间**：整次请求一个总 deadline，单次尝试有各自超时；重试不突破总 deadline。

### 8.4 推理管道（app::inference）

`InferencePipeline<P: Protocol>` 泛型实现 §4.2 的 10 步；四个协议族共享同一管道，差异只在协议适配（`Protocol` trait：如何从请求里取 model / max_tokens / stream 标志、如何从响应里取 usage、如何生成错误事件）。

- 客户端断开后取消上游连接，保留已确认用量，标记 partial。缺失用量的估算不能覆盖真实上游账单，按 §8.7 保留 uncertain 和预占，由恢复流程处理
- 所有步骤包在一个 `tracing` span 下（§8.9）。

### 8.5 响应缓存（app::cache + infra）

缓存仅保存可复用的推理结果，不保存完整 HTTP 响应或 Responses 资源。可缓存 chat/messages/embeddings，以及 §8.15 允许重建的 Responses 文本结果，流式请求只缓存成功完成的聚合结果。失败、partial、工具副作用、无法独立重放的 provider 状态或 reasoning 项不缓存

Cache key 使用规范化请求、protocol、model_group_id、路由配置版本和插件策略版本的 canonical JSON 哈希，namespace 按 team 隔离。`user` 或 metadata 如果被插件用于影响结果，其影响必须进入 key，否则该插件禁用缓存。`stream_options` 只影响当前输出封装，不得从命中响应中继承。L1 使用 moka，L2 使用 Redis，TTL 和请求级缓存控制延续原定配置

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

DomainEvent 包括 UsageEvent 与 BudgetAlert，on_event 经 outbox 旁路投递，返回结果仅决定重试，不改变已完成的 HTTP 响应

- `during_call` 与上游并发执行：若在首字节写出前失败（fail_closed），取消上游并返回错误；若在流已开始后失败，在流中写入协议规定的错误事件并结束流，UsageEvent 标记 `aborted_by_plugin`。
- V1 内置插件：`webhook`（把 hook 调用 POST 到外部服务，实现外部 guardrail / 审计）、`otel`、`prometheus`。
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
- 目录来源：编译期内嵌快照 + 启动/定时从配置 URL 刷新（移植 `model-catalog-refresh` 策略）+ DB 中按 deployment 的价格覆盖（自定义/私有模型）。
- 去掉旧目录中与 Python 实现绑定的字段解释，只解析 V1 需要的定价与能力字段；未识别字段忽略并在加载报告中计数。

### 8.9 可观测性

- **Trace**：OTel（OTLP gRPC/HTTP），遵循 GenAI semconv：`gen_ai.operation.name`、`gen_ai.provider.name`、`gen_ai.request.model`、`gen_ai.response.id`、`gen_ai.usage.input_tokens/output_tokens` 等；span 结构：`request` → `admission` / `router.attempt[n]` → `provider.call`。
- **Metrics**（Prometheus `/metrics`，命名 `litellm_*`；**标签基数约束**：只用 `org`、`team`、`model_group`、`provider`、`deployment`、`status_class` 等有界标签，**禁止**以 key、user、end_user、request_id 作标签——这些维度通过 spend 查询获得）：请求数/失败数、端到端与上游时延、TTFT、网关自身开销、tokens、spend、缓存命中、deployment 状态/cooldown/fallback、剩余预算与限流余量、MCP tool 调用数。
- **日志**：`tracing` JSON 结构化日志；移植官方 `tracing` crate 的 `SecretRedactor`，所有 `SecretValue` 在 `Debug`/日志中自动脱敏。
- **审计**：所有管理面写操作写 `audit_log`（谁、何时、对象、前后差异）。

### 8.10 MCP 网关（app::mcp + infra-mcp）

- 移植 `gateway-mcp` 的 native 部分（基于 `rmcp`）：streamable HTTP 客户端侧、streamable HTTP / stdio 上游、多 server 聚合 + tool 名前缀、静态认证（bearer / api_key / basic / 自定义头）、per-server `allowed_tools`。丢弃 `legacy.rs`。
- 按 key/team 授权可见的 server 与 tool，每次可能计费的工具调用同样经过 §8.2 与 §8.7，独立持久化意图、预占及结算。固定每次调用价格也必须先预占，未知执行结果不能自动重放有副作用的工具

MCP server 定义由管理 API 维护并存 DB。组织管理员只可创建本组织的 streamable HTTP 上游，使用同组织凭证并遵循 endpoint 绑定及 SSRF 策略

stdio 仅允许 platform_admin 注册为全局资源，组织通过 grant 使用，不能修改 command、args、env、cwd 或 executable。注册项只能引用部署镜像内预装的可执行文件，不执行 shell 拼接或运行时包下载。子进程使用显式环境变量白名单，不继承网关的 DB、KEK、云凭证或挂载目录，部署配置将其放在独立受限执行环境中并限制文件、网络和资源访问。未配置该隔离能力时禁用 stdio，不在网关进程权限下退化执行。此限制基于 [MCP stdio 子进程语义](https://modelcontextprotocol.io/specification/2025-06-18/basic/transports)，核对日期为 2026-10-31

- V1 不做：上游 OAuth2/DCR/BYOK、SSE 上游、OpenAPI→MCP 生成（扩展点保留）。

### 8.11 管理 API（api-http::admin）

- 前缀 `/admin/v1`，资源：`organizations`、`teams`、`users`、`memberships`、`keys`（含 `rotate`）、`end-users`、`tags`、`model-groups`、`deployments`、`credentials`、`mcp-servers`、`grants`、`plugins`、`spend`（查询/聚合）、`audit-logs`。
- `GET /v1/models` 与 `GET /v1/models/{id}`（数据面）只返回调用方 principal 可访问的模型组（组织私有 + 已授权的全局 − key/team 收窄）。
- 约定：JSON；游标分页；乐观并发（`version` 字段 + `If-Match`）；写操作支持 `Idempotency-Key`；OpenAPI 3.1 由 `utoipa` 从代码生成，作为 console 的类型来源。
- 授权：每个 handler 通过 `app` 用例调用 `domain::authz`，不在 handler 里写权限判断。

### 8.12 配置与热更新

- **引导配置**（TOML，启动时读取，文件变更热加载可热更新部分）：监听地址、Postgres/Redis 连接、secret 后端、KEK 引用、OTel 端点、日志级别、默认限流/超时、启用的插件及其参数、openai_compat provider 声明。
- **业务配置**（DB，经管理 API 修改）：模型组、deployments、凭证、组织/团队/key、预算、MCP server。
- 变更传播：写事务提交后 `NOTIFY litellm_config, '<entity>:<id>'`；各实例经**直连 DSN 上的专用连接** `LISTEN`（PgBouncer transaction 模式下 LISTEN 不可用）→ 增量重建 `Snapshot` → `ArcSwap` 原子替换。断线重连后做一次全量重载；另有周期性（默认 60s）全量校验作为兜底。
- 可选 `seed` 文件（TOML）：首次启动声明式导入模型组与 deployments（便于 GitOps），之后以 DB 为准。

### 8.13 凭证与 Secret

- provider 凭证遵守 §6.3 的 owner 与 endpoint 绑定，私有 deployment 禁止使用网关宿主默认云身份，必须使用同组织的显式凭证或受限身份。凭证存 `credentials` 表，信封加密：每条记录随机 DEK（AES-256-GCM）加密明文，DEK 被 KEK 包裹；KEK 来自 env 或外部 secret manager。
- 也可只存外部引用：`secret://aws-sm/<name>`、`secret://gcp-sm/...`、`secret://azure-kv/...`、`secret://vault/...`（移植 `secrets-*` 后端，去掉 `compatibility.rs`、`PythonSecretRead`）。
- 云凭证链（SigV4 / GCP ADC / Azure AD）移植 `auth-aws/gcp/azure`，令牌缓存与提前刷新。

### 8.14 出站 HTTP

- 移植官方 `http` crate：唯一 reqwest 构建点（clippy 禁令保留）、连接池按 (provider, endpoint, TLS 配置) 复用、HTTP/2、代理、`UrlPolicy`（禁止访问私网/元数据地址，防 SSRF，用于用户可控的 URL，如图片 URL、组织私有 deployment 的自定义 base_url 校验；平台管理员可为特定全局 deployment 放行内网地址，如 ollama）。

### 8.15 Responses 状态存储 **[决定，网关自存]**

所有 provider 都以 `store=false` 调上游，由网关维护 Responses 资源。每次请求，包括缓存命中，都生成新的 `resp_` + ULID，响应封装使用本次请求的 metadata、store 和 created_at，不复用缓存中的 ID 或时间戳

`store=true` 时保存 `{id, team_id, model_group_id, previous_response_id, input_snapshot, output_items, response_envelope, usage, created_at, expires_at}`。input_snapshot 是本次实际使用的完整历史快照，续接只读取父响应的 snapshot 加其 output 和本次 input，不再遍历并重复拼接祖先。depth 由父响应加一并检查上限，展开后的大小和 token 上限在准入前检查。instructions 按协议单独处理，不隐式继承父请求的顶层 instructions

previous_response_id、GET 和 DELETE 均验证同一 team，跨 team、已删除、过期或 store=false 的 ID 返回 404。客户端只可在父响应成功完成后续接，尚在生成的资源通过同 team 的 operation.response_id 识别并返回明确的未完成错误。续接准入时锁定父资源并检查状态，以该次检查为删除并发的先后边界，DELETE 成功后不得开始新的引用，已通过检查的请求可完成

非流式响应与流式最终成功事件必须等待响应资源及最终 operation 结算的同一 PG 事务提交。流式 response.created 只表示 ID 已分配，不能承诺完整内容已经可取。store=false 时不保存正文资源，仍保存必要计费事实，GET/DELETE/续接不可用。GET 返回对应协议的完整响应封装，不暴露数据库内部字段

DELETE 为软删除并立即禁止后续引用。保留期默认 30 天，可按 team 配置，所有读取都检查 expires_at，不能仅等待后台清理。后台分批清理已完成且过期的资源，V1 不对 responses 分区，避免 ID 唯一性和可变保留期产生额外约束

provider 的 opaque item 和 reasoning 状态不能假定跨 provider 可移植。适配器保存续接所需的自包含状态，对不支持的桥接或 fallback 在调用前明确拒绝，不静默丢弃。V1 的 Responses 缓存仅允许无此类状态、无工具副作用的文本输出，命中重建资源后再持久化。background=true 和 conversation 对象仍返回 400

## 9. 数据模型（`scripts/schema.sql` 概要）

| 表 | 说明 |
|---|---|
| `organizations`、`teams`、`users`、`memberships`、`api_keys`、`end_users`、`tags` | 租户与身份；`limit_policy` 列为 JSONB（由 domain 校验结构） |
| `model_groups`、`deployments`、`model_price_overrides` | 路由与定价；`owner_org` 可空，唯一约束 `(owner_org, name)`（用 `NULLS NOT DISTINCT`） |
| `credentials` | 加密凭证及 owner_org、allowed_provider、allowed_origins，跨组织引用规则见 §6.3 |
| `mcp_servers` | MCP 定义；`owner_org` 可空 |
| `grants` | 全局资源 → org/team 的使用授权（resource_type、resource_id、grantee_type、grantee_id） |
| `responses` | V1 使用不分区表保证 id 全局唯一，含 expires_at 索引，分批物理清理到期且已完成的资源 |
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

Redis 键空间统一前缀 `lgw:`，同一限流作用域使用 hash tag `{scope:id}`，包括 `rl:{scope:id}:{window}`、`conc:{scope:id}`、`cd:{deployment}`、`cache:{ns}:{hash}`、`sess:{id}`。不保存权威 spend、财务 reservation 或唯一计费事件

**DDL 变更流程**（遵循用户规范：`schema.sql` 为 SSOT、不用迁移机制、删除重建）：开发环境直接重建；生产环境每次 DDL 变更必须附带数据转换脚本，流程为"全量备份 → 重建 → 用转换脚本恢复数据 → 校验行数与 spend 汇总一致"，在维护窗口执行，并保留回滚预案（恢复备份）。

## 10. 非功能需求 **[设计方决定，待基准验证]**

| 指标 | 目标 |
|---|---|
| 网关自身开销 | 原 p50 < 1 ms、p99 < 5 ms @ 2,000 RPS 目标撤回，计划阶段测量含 PG 同步提交的端到端开销并冻结发布门槛，禁止扣除 DB 时间 |
| 流式首字节附加时延 | 包含准入和 dispatched 提交，计划阶段按数据库 RTT 与同租户账户争用实测并冻结门槛 |
| 单实例内存 | 空载 < 150 MB |
| 计费责任 | 已确认提交不丢，每次上游尝试均有 PG 意图，未知结果保留 uncertain 及预占，恢复不能重复结算，依赖 §4.1 的 PG 持久性条件 |
| 可用性 | 实例无本地权威状态，Redis 故障按功能降级，PG 无法持久提交时停止新计费调用，优先保证预算和账本正确性 |
| 启动 | < 2 s 可服务（目录快照内嵌） |

## 11. 测试策略

- **入口**：唯一 `cargo test --profile release-fast --test test_suite`；`tests/test_suite/` 按 crate 分模块，覆盖单元与集成测试；生产代码中无 `#[cfg(test)]` 模块。因此测试只能经由 pub API：domain 的规则函数设计为 pub 纯函数；app 层用例通过 ports trait 注入测试用的基础设施实现（替换的是基础设施，例如内存版 Repo，不伪造业务数据）。
- **凭证与录制 [决定]**：15 个 provider 的真实凭证由用户提供，计划中设"凭证配置 + 真实响应录制"前置里程碑；录制文件脱敏后入库。
- **单元**：domain（authz、限额判定、成本计算、周期计算）要求 100% 覆盖（关键业务模块）；app（管道、router、admission）≥ 90%。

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
| — | host、host-http、host-native、host-python、python-bridge、python-compat、callbacks-legacy-python、coroutine、testkit、litellm、router-core、router-types、config、core-utils、db、gateway-management、gateway-ui、cache（trait 面过宽）、cache-disk、cache-response、各语义/对象存储缓存、spend-clickhouse、storage-clickhouse、inference-ocr、inference-transcription | DROP（V1）；对象存储缓存与 ClickHouse 在后续版本按新接口重新引入 |

## 13. 一刀切上线

新系统使用独立 PG 和 Redis 命名空间，建立组织、团队、模型及凭证并签发新 key。切换前完成 §11 的严格发布门禁、内部流量验证和包含同步提交的压测，保存旧 URL/key 的安全恢复配置，验证旧服务、凭证和配额仍能处理流量。回滚窗口内旧系统保持可服务，不能提前改成仅能查账的只读系统

正常切换由客户端同时更新 base URL 和 key。Responses 客户端需要记录每个会话所属入口，继续请求必须带该入口对应的 key，不能按响应 ID 格式猜测其来源

回滚时先停止向新系统创建新的根会话，新会话切回旧系统。如果新服务仍可安全运行，已持有新 Responses ID 的会话继续使用新入口、新 key 及原有授权完成排空，GET/DELETE 也留在新系统。排空模式仅允许切换前已有根会话的续接，并设置明确截止时间，不能通过创建新的根会话延长回滚窗口

如果新系统不可用或继续运行不安全，客户端只能把其持有的完整、可移植历史提交给旧系统，省略新 previous_response_id，并使用旧 key。历史不完整或含无法移植的 opaque/reasoning 状态时，必须明确要求重开会话，不能声称无损回滚或静默丢弃上下文。截止时间内未排空的会话也适用这一规则，客户端不支持该行为时不得进入一刀切发布

新系统的 PG、账本和恢复任务在回滚后继续保留，处理未决 operation、查询和删除请求，不能因入口切回而释放未知费用预占。发布演练必须覆盖一次已创建新 response 的真实续接，以及新服务不可用时的显式重开流程。只有排空结束、未决费用处理完成且数据保留义务满足后，才关闭新入口或最终下线旧系统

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

## 15. 风险

| 风险 | 影响 | 缓解 |
|---|---|---|
| Provider 边角行为（参数差异、流式事件格式）重写后回归 | 高 | 优先移植官方已有转换代码；录制真实响应回放；live 测试 |
| 一刀切切换窗口内暴露未知缺陷 | 高 | 灰度期内部流量 + 契约测试 + 保留旧系统可回切 |
| Gemini / Azure OpenAI / Cohere / embeddings 需新写 | 中 | 排在 provider 阶段前部；参考 Python 实现的行为（只读参考，不复刻其结构） |
| Responses 状态链展开放大 input（长链 → 大请求、高成本） | 中 | 快照深度与输入容量限制，硬预算按 §8.2 的费用上界预占 |
| "删除重建"DDL 规范与生产账本保留的张力 | 中 | §9 DDL 变更流程：备份 → 重建 → 转换脚本恢复 → 校验 |
| 多实例下限流/预算的并发正确性 | 高 | 限流使用 Redis Lua，财务使用 PG 事务，验证并发及崩溃恢复 |
| 同租户预算账户争用与同步复制延迟 | 高 | 在计划阶段实测并冻结性能门槛，不以异步记账绕过 |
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

实现计划必须把 §11 的验收场景映射到具体任务和发布证据，并在设计与计划匹配审查时核对。本次未读取源码，worktree 无 CodeGraph 索引，移植来源的实现质量仍需在索引可用后验证

## 17. 留给实现者的事项

- 各 crate 内部模块划分、私有类型命名。
- 具体退避参数默认值、缓存容量默认值（需写入示例配置并文档化）。
- console 的页面结构与组件库（遵循 OpenAPI 生成的类型）。
- 压测工具与脚本的具体选择，PG 拓扑和性能门槛须在实现计划批准前冻结
- provider 费用上界与未知用量核对能力矩阵，必须在对应适配器实现前确认，不得以普通估算代替硬预算契约
