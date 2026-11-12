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

本项目的意图：**用一次性重构得到一个架构干净、纯 Rust、无 Python 包袱的 LLM 网关，完整替换 Python LiteLLM**，而不是继续渐进替换。

**[决定] 完整替换，零遗留**：新系统与 Python LiteLLM 达到**全部能力对等**（附录 A 的对等矩阵逐项验收）后一刀切；切换后仓库、构建、测试、CI、部署与运维环境中不再存在任何 Python 代码或 Python 运行实例，也不保留回退到 Python 系统的路径（§13）。

## 2. 目标 / 非目标 / 反目标

### 2.1 目标（V1 = 一刀切上线版本 = 全量能力对等）

1. **[决定]** 纯 Rust 实现，零 Python（范围见 §2.4）。
2. **[决定]** 全新设计，不兼容旧 LiteLLM 的管理 API、`config.yaml`、Prisma schema、Dashboard。只遵守外部标准协议（OpenAI / Anthropic / Gemini 等 provider 线协议）。"不兼容"指接口形态与数据格式，**能力必须对等**。
3. **[决定]** V1 功能范围 = **与 Python LiteLLM 全部能力对等**，以附录 A 为唯一权威清单：
   - 附录 A.1：全部 provider（四个来源并集中的 215 个 provider，§7.3.1）× 其原生端点；桥接可达性由 §7.5 推导。
   - 附录 A.2：旧 proxy 的全部 HTTP 能力（908 条已接入路由、49 个能力域，按能力对等，不要求路径相同）。
   - 附录 A.3：全部非路由能力，包括 callback 集成、guardrail、proxy hooks、缓存后端、secret 管理、路由策略与智能路由、鉴权方式（含 SSO/SAML/SCIM/JWT/OAuth2）、告警、平台功能（prompt 管理、策略引擎、decisions、skills、memory、harness/sandbox、A2A、agents、RAG、search、vector stores、压缩）、定时任务、管理 UI 全部页面、企业能力、请求级参数（A.3.13）。
   - 附录 A.4：交付物与客户端（CLI、部署产物、VS Code 扩展、Terraform provider）及 Python SDK 函数的替代（A.4.1）。
   - 矩阵中每一项必须为"已验收"或经审阅记为"不适用（附理由）"，例如被新架构取代的旧机制（`reset_budget` 被日历周期替代）。不允许以"推迟到以后"为理由留空。
   - 下列核心数据面细节是对等范围中已经完成详细设计的部分，其余端点族的设计见 §8.18。
   - 数据面：`/v1/chat/completions`、`/v1/messages`、`/v1/messages/count_tokens`、`/v1/responses`（含 `GET`/`DELETE /v1/responses/{id}`）、`/v1/embeddings`、`GET /v1/models`、`GET /v1/models/{id}`，全部支持 streaming（embeddings、count_tokens 除外）。**[设计方决定]** 不提供不带 `/v1` 前缀的路径别名；`anthropic-beta` 头按白名单透传（白名单在引导配置中维护）。
   - **[决定]** `/v1/responses` 有状态语义由网关自存（§8.15）：支持 `store`、`previous_response_id`、`GET/DELETE`；**[决定，全量对等修订]** background 模式（后台执行、轮询与断点续读）、`cancel`、`input_items`、WebSocket 形式的 `/responses` 全部纳入（§8.18.4）；`conversation` 参数的处理见 §8.18.4.6。
   - Provider：附录 A.1 全部 provider，按家族实现（§7.3）。最早完成详细设计与凭证确认的是 15 个主流 provider（§7.3.8 表），**[决定]** 全部 provider（含样板之外的约 200 个）的真实凭证均由用户提供（§11）。
   - Router：负载均衡策略、fallback、按错误类型的重试、cooldown、健康状态，以及智能路由（§8.24）。
   - 管理面：组织 / 团队 / 项目 / 用户 / virtual key / end-user、RBAC、预算（硬/软）、限流（rpm/tpm/并发）、成本计算与 spend 记账、审计日志，以及附录 A.2 的全部管理能力。
   - 全部缓存后端（含语义缓存与对象存储缓存）、OTel trace + Prometheus metrics、全部 callback 集成与 guardrail、MCP 网关（含 OAuth2/DCR/BYOK）、管理 REST API + 新管理 UI（覆盖旧 UI 全部页面能力）。
4. **[决定]** 企业能力全部纳入，由新系统自己的**授权机制**按授权开放（§8.17）。
5. **[决定]** 官方 Rust crate **按新架构筛选移植**：无 Python 耦合、质量合格的代码改写进新分层；带 Python 耦合的一律不要。

### 2.2 非目标

- 不提供 Python SDK / PyO3 绑定，**不发布任何 Python 包**，这是"零 Python"的直接结果（§2.4）。Python LiteLLM 作为 SDK（`import litellm`）的能力（直接调用全部 provider、统一协议、路由、计费）由**网关**提供，客户端使用任意语言的官方 OpenAI/Anthropic SDK 访问网关；逐个 SDK 函数的替代见附录 A.4.1。**[设计方决定]** 不提供"像 `import litellm` 那样不依赖基础设施、进程内带路由与计费"的 Rust crate：网关的路由与计费依赖 PG 与 Redis，再写一套无 PG 的实现会违反 §2.3 的"同一能力多实现"。
- **对外契约 [设计方决定]**：唯一的稳定对外契约是网关的 HTTP API（数据面协议与 `/admin/v1` 管理 API，OpenAPI 3.1 由代码生成）。对外发布的 Rust crate 只有 `litellm-client`（管理 API 与数据面的类型化 HTTP 客户端，§8.27.1，CLI 与 Rust 用户使用）；`litellm-domain`、`litellm-protocol`、`litellm-app`、`infra-*` 等是内部 crate，`publish = false`，不承诺 Rust API 稳定。**[设计方决定，经用户授权代决 2026-11-01]** `litellm-client` 按 semver 发布：其主版本与 HTTP API 的主版本绑定，HTTP API 的破坏性变更同步提升 crate 主版本；内部 crate 不承诺稳定。
- 不提供与旧 LiteLLM 的数据自动迁移与双写；租户、模型与凭证在新系统中重新建立（§13）。切换前的离线回放只用于验收（§13），不构成运行时依赖。
- 不复制 `enterprise/` 目录（及 `litellm/proxy/enterprise/` 镜像）中的任何代码（§2.4）。

### 2.3 反目标（技术上能跑但视为失败）

- 新代码里出现任何"为兼容 Python 行为"而存在的语义（`repr`、Python 真值、`os.environ/` 字符串协议、Prisma 表名）。
- 同一能力多实现并存（如两套 router、两套 cache key 计算）。
- 业务逻辑泄漏进 `api`/`infra`/`util` 层；`app` 直接依赖具体基础设施。
- 热路径上的阻塞 IO、进程全局锁或重复查询配置。**[设计方决定，审阅修订]** 每次可能产生费用的调用必须访问 PostgreSQL，持久化意图、预占预算并结算，接受这一正确性成本，延迟目标按 §10 重新验证
- 计费责任在进程崩溃时静默消失。上游调用前必须存在持久化意图，已确认结算不可丢失，无法确认的费用必须保留为待核对项，不能当作零费用或释放其预算
- 切换后任何环节仍依赖 Python：仓库中残留 `.py` 文件、构建或 CI 调用 Python、测试或工具脚本使用 Python、部署镜像包含 Python 运行时、运维流程需要旧 Python 系统配合。
- 附录 A 中存在既未验收、也没有审阅过的"不适用"理由的条目时进行切换。

### 2.4 零 Python 范围与许可证约束

**[决定] 零 Python 约束网关自身**：本系统的代码、构建、测试、工具与网关镜像。**用户提供、在独立隔离执行环境（sandbox-runner，§8.23）中运行的工作负载不在此列**，可以是 Python，例如 Deep Agents harness、Python 编写的 MCP server、code interpreter 中执行的用户代码；这些工作负载的镜像由 sandbox-runner 管理，不进入网关镜像，网关进程从不执行它们。

下表范围由 CI 门禁逐项检查（§11），任何一项不满足都不得上线：

| 范围 | 要求 | 检查方式 |
|---|---|---|
| 仓库 | 不存在 `.py`、`pyproject.toml`、`requirements*.txt`、`poetry.lock`、`Pipfile`、`tox.ini`、`.python-version`、`*.ipynb` 等任何 Python 文件 | CI 脚本按扩展名与文件名扫描，命中即失败 |
| 构建 | Cargo 构建与 console 构建（Node）不调用 Python；`build.rs` 不执行外部 Python | CI 在不含 Python 解释器的镜像中执行完整构建 |
| 测试 | 唯一入口为 Rust `test_suite`；SDK 契约测试使用 Node 的官方 SDK（§11）；不使用 Python SDK 或 Python 工具做任何验证 | 同上，测试镜像不含 Python |
| 工具与脚本 | 代码生成、目录刷新、数据导出、运维脚本一律用 Rust（`xtask` 或 server 子命令）或 shell | 仓库扫描 |
| Git hooks | 原 `.githooks` 中的 Python 依赖改写为 Rust/shell | 仓库扫描 |
| 部署 | 容器镜像基于不含 Python 的基础镜像（如 distroless）；helm/terraform 不引用 Python 组件 | 镜像扫描（检查 `python*` 可执行文件与包） |
| 运行与运维 | 切换后环境中不存在 Python LiteLLM 实例；回滚只在 Rust 系统内进行（§13） | 切换检查单 |
| 文档与配置 | 不再提供 Python 用法示例或 `config.yaml` 兼容说明 | 文档审阅 |

**许可证约束**：`enterprise/` 目录与 `litellm/proxy/enterprise/` 镜像使用 BerriAI Enterprise License（`enterprise/LICENSE.md`），**代码不得复制、移植或作为改写蓝本**。其对应能力（附录 A 中标 `[ENT]` 的项）只能依据公开文档、接口行为与黑盒验收重新设计和实现，实现者不得以逐行对照的方式参考该目录。MIT 部分（`enterprise/` 以外）可按 §12 的规则筛选移植。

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
- 单二进制 `litellm-server`；管理 UI 为静态资源，由同一进程托管（可关闭）。启动参数 `--role all | data-plane | admin` 支持数据面与管理面分开部署（故障隔离），默认 `all`。各 role 运行的组件：

  | 组件 | data-plane | admin | all |
  |---|---|---|---|
  | 推理 API、MCP 网关及其 OAuth 授权服务器端点（§8.10.12） | ✓ | | ✓ |
  | 管理 API、console | | ✓ | ✓ |
  | outbox 排序器（选主，§8.19.3）、集成投递 worker、billing 恢复、异步作业轮询（§8.18.6.3）、托管资源补偿（§8.18.7.2）、请求日志写入器（§8.26.3） | ✓ | | ✓ |
  | 其他选主后台任务（§8.16，含告警检测器与报表、FinOps 导出、外部配置同步、模型发现） | | ✓ | ✓ |
  | realtime 与 Responses WebSocket、background Responses 执行 | ✓ | | ✓ |
  | SCIM、SSO 回调 | | ✓ | ✓ |
  | sandbox-runner（§8.10.13） | 独立服务，不属于任何 role | | |
  | LISTEN、配置快照 | ✓ | ✓ | ✓ |

  分开部署时必须至少有一个 data-plane 与一个 admin 实例存活，否则对应后台任务停止（有 §8.9 告警）。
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

下列步骤适用于 Call 形态（§8.18.1）；Session、AsyncJob、Resource 形态的差异在清单后说明。

```
HTTP 入口（multipart 路由先进入流式解析，文本字段读完后才进入第 1 步，文件 part 在第 6 步才开始转发）
  1  Authenticate，固定 principal 与配置版本；解析请求级控制参数（§8.4.1）
  1a 轻量闸门：key 与 team 的 rpm 与并发（与第 3 步同一 Lua 脚本的预检形式，计入 §10），
     防止已超限的调用方触发第 2 步的昂贵操作（pre_call webhook、历史展开、取图）
  2  Resolve、授权、展开 Responses 历史、解析并授权托管资源引用、pre_call 插件（不含付费 guardrail 的上游调用）、
     多模态取图（§8.4），改写后重新验证并冻结请求与"附属计划"
     （付费 guardrail、智能路由分类器与 embedding、语义缓存 embedding、RAG 子调用及其 slot，§8.18.8）
  3  Admission：Redis 各作用域限流与并发许可
  4  Router 候选集计算（授权、连续性域、资源绑定、能力、健康），选定 deployment；
     有智能路由时主调用上界取候选模型组上界最大值
  5  PG 准入事务：主调用、附属 operation、fan-out part 一次建立并预占
  5a 有前置附属 operation 时：PG dispatch 事务（前置附属批量），执行智能路由 → 选定模型组；
     语义缓存 embedding → L2 语义查找；pre_call guardrail 上游调用；改写导致上界变大时 rebound
  5b Cache.lookup（精确缓存；语义缓存已在 5a），命中后重新授权实际服务模型及 deployment，校验失败视为未命中；
     命中则主 operation cache_hit_settle（零费用）
  6  PG dispatch 事务（主调用 + during/post 附属），未命中时调用 provider；每次 retry/fallback 重新授权并持久化独立 attempt
  7  非流式先执行 post_call（含付费 post guardrail），流式先检查每个 chunk 再写出
  8  PG 结算事务：主调用、全部附属、fan-out part 批量结算，必要时保存 Responses 资源 / 登记 async job / 更新托管资源
  9  提交成功后返回非流式响应或流式最终成功事件
 10  限流结算、并发释放、可选缓存写入；旁路通知由 PG outbox 经排序器投递（§8.19.3）；请求日志异步入队（§8.26.3）
```

- 候选集在查缓存之前计算（第 4 步先于 5b），因为语义缓存需要在准入后的 5a 中执行付费 embedding，精确缓存也需要知道是否有附属计划。**实现期回写（P3 Task 21，E-T21-3）**：当前没有前置附属计划，实现的顺序是第 3、5 步准入（Redis 限流与 PG 预占，第 3 步与亲和读取并发）→ 5b 精确缓存查找 → 第 4 步 Router 选定 → 第 6 步 dispatch。缓存命中发生在 PG 预占之后，所以主 operation 由已建立的预占经 `cache_hit_settle` 零费用结算，满足 5b 的语义；与上文不同的只是 Router 选定晚于缓存查找。原因：选定 deployment 时 Router 可能取得探测权，命中缓存后丢弃该决定会使探测权滞留到其 TTL。准入时尚未选定 deployment，第一个 attempt 的 operation 不带 deployment，之后每个 attempt（重试、fallback）选定后重新准入并建立带 deployment 的 operation。出现必须先选定 deployment 的附属计划（语义缓存 embedding、智能路由）时，查找回到第 4 步之后。精确缓存命中仍不调用上游，主 operation 零费用；附属 operation 中未执行的以 `settle_not_invoked` 结算（§8.7.1）。
- **Session 形态**：建立时执行 1、1a、2（会话级解析）、3、4，然后执行"回合 0 的 5+6 合并事务"（准入并 dispatch 武装窗口）；每个回合结束执行"结算 N + 准入 N+1 + dispatch N+1"一个合并事务；关闭时执行一次结算事务（§8.18.5）。WebSocket `/v1/responses` 的每个回合执行完整的 2–9 步（无武装，因为回合由客户端帧发起）。
- **AsyncJob 形态**：创建请求执行 1–6；第 6 步 provider 接受后执行 `accept_async`（替代第 8 步）；轮询者在作业终态执行结算事务（§8.18.6）。
- **Resource 形态**：执行 1、1a、2（所有权校验）、3（只计 rpm）；需要 provider 调用的写操作在 PG 中先写资源/绑定状态（`creating`/`deleting`），再调用 provider，完成后更新状态；不经过第 5–9 步（container 创建等有价格的操作按 Call 形态处理，§8.18.7）。

PG 准入和结算均在成功响应的关键路径上。流式内容可以在最终结算前发送，但必须先有持久化意图，结算失败不能发送最终成功事件。缓存命中也经过输出插件和资源创建。所有退出路径都执行限流与并发清理，财务预占仅能按 §8.7 的状态转换释放

### 4.3 请求标识与响应头

- `request_id` 一律由服务端在入口生成，格式为 `req_` + ULID（可从 ULID 推出时间戳，供 §8.26 的分区裁剪使用），经 `x-request-id` 响应头返回。客户端传入的 `x-request-id` 只作为 `client_request_id` 关联字段记录，不参与任何去重，避免两个不同请求被合并而漏计费。
- 入站接收 W3C `traceparent`/`tracestate` 作为 trace 父上下文，出站到 provider 时传播（provider 不接受的头不发送）。
- 统一响应头：`x-request-id`、`x-litellm-model-group`（实际服务的组）、`x-litellm-deployment`（deployment id，不暴露上游 URL）、`x-litellm-fallback`（是否发生 fallback）、`x-litellm-dropped-params`、`x-litellm-response-cost`（计入 spend 的费用合计，含附属 operation，§8.20.5）；限流头 `x-ratelimit-limit-requests/tokens`、`x-ratelimit-remaining-requests/tokens`、`x-ratelimit-reset-requests/tokens` 取所有作用域中最紧的一个；429/503 同时返回 `Retry-After` 与 `retry-after-ms`（OpenAI SDK 读取后者）。**实现期回写（P3，计划 D10、E-T10-1 ③、E-T24-1）**：402 的 `error.code` 区分两种原因，预算不足为 `budget_exceeded`，硬预算作用域下费用无法界定（`Unboundable`，失败关闭）为 `cost_unbounded`，二者的映射与其余准入错误码见 §6.5；流式响应不写 `x-litellm-response-cost`（流结束前费用未定）。

## 5. Workspace 与分层

### 5.1 最终目录结构 **[设计方决定]**

在本分支中，Phase 0 删除旧实现（参考代码通过主 checkout 的 `main` 读取，不在分支内并存——避免多版本并存）。**[设计方决定]** 删除范围：除 `LICENSE`、`docs/superpowers/`、`docs/adrs/` 外的全部内容（`litellm/`、`litellm-rust/`、`ui/`、`enterprise/`、`docs/` 中上述目录之外的部分、`tests/`、`gateway/`、helm/terraform/Docker 文件等）。`model_prices_and_context_window.json` 移入 `crates/infra-catalog/data/` 作为内嵌快照来源；`provider_endpoints_support.json` 不保留（其内容由附录 A.1 与各适配器的能力声明取代）；`.githooks` 中同步价格文件的 hook 改写为 shell 或 Rust `xtask`，不得调用 Python（§2.4）。最终仓库中不含任何 Python 文件：

```
/
├── Cargo.toml                    # workspace，定义 [profile.release-fast]
├── rust-toolchain.toml
├── clippy.toml                   # 继承官方禁令：reqwest 只能在 infra-http 构建（唯一例外 client，§5.2）；禁止非 query! SQL
├── config/
│   └── litellm.example.toml      # 引导配置示例
├── scripts/
│   └── schema.sql                # 唯一 DDL
├── xtask/                        # Rust 编写的开发/运维工具（目录刷新、对等矩阵核对、零 Python 扫描等），替代全部 Python 脚本
├── crates/
│   ├── util/                     # litellm-util：Report 错误链、SecretValue、redaction、SSE/AWS event-stream framer
│   ├── domain/                   # litellm-domain：纯业务模型与规则（无 IO、无 async runtime 依赖）
│   ├── protocol/                 # litellm-protocol：OpenAI/Anthropic 线协议类型（无业务语义）
│   ├── ports/                    # litellm-ports：trait 契约
│   ├── app/                      # litellm-app：用例编排（推理管道、admin 用例、MCP 用例）
│   ├── infra-http/               # 唯一出站 HTTP 客户端（连接池、TLS、代理、SSRF UrlPolicy）
│   ├── infra-providers-core/     # 适配器公共件：错误分类、SSE 解析、参数支持矩阵（桥接器在 app::bridge，见 §7.1）
│   ├── infra-providers-openai/   # openai、azure（OpenAI）
│   ├── infra-providers-compat/   # OpenAI 兼容家族：声明式 spec（specs/*.toml，§7.4）驱动的通用适配器 + 差异钩子（§7.3）
│   ├── infra-providers-anthropic/# anthropic
│   ├── infra-providers-aws/      # bedrock（Converse/Invoke/mantle）、sagemaker、amazon_nova、polly、s3_vectors 等
│   ├── infra-providers-google/   # vertex_ai（Gemini/Claude/agent engine）、gemini AI Studio、google_pse
│   ├── infra-providers-azure-ai/ # azure_ai（含 doc-intelligence、agents）
│   ├── infra-providers-native/   # 自有协议的 provider：cohere、ai21、replicate、huggingface、watsonx、oci、snowflake、databricks、cloudflare 等
│   ├── infra-providers-media/    # 媒体类：图像、音频（转写/TTS）、视频、OCR、rerank、embeddings 专用 provider
│   ├── infra-providers-search/   # search provider（tavily、serper、exa 等 18 个）
│   ├── infra-providers-vector/   # 向量库与 RAG：milvus、pg_vector、mongodb、valkey、opensearch、ragflow
│   ├── infra-providers-agents/   # A2A 与 agent 框架类 provider（langgraph、langflow 等，§7.3.2）
│   │                             # （拆分理由：按家族隔离编译单元与依赖。[设计方决定] 发布与测试只针对一个全量构件，
│   │                             #   feature 仅用于开发期缩短编译，不发布、不测试裁剪组合，避免 feature 组合爆炸；
│   │                             #   crate 边界按依赖重量划分，CI 使用共享编译缓存）
│   ├── infra-integrations-core/  # 集成驱动公共件、manifest.toml（§8.19.6）
│   ├── infra-integrations-{tracing,logs,sinks,metrics,finops}/  # 租户出站集成驱动，按族拆分（§8.19）
│   ├── infra-guardrails-core/    # guardrail 驱动公共件、manifest.toml、CEL 求值器（§8.20）
│   ├── infra-guardrails-{hosted-api,cloud,local}/  # guardrail 驱动，按族拆分（§8.20.10）
│   ├── infra-identity/           # OIDC、SAML、SCIM v2、JWT 校验、OAuth2 introspection（§8.21）
│   ├── infra-alerting/           # Slack、MS Teams、email（SMTP/SendGrid/Resend）、PagerDuty、webhook（§8.22）
│   ├── infra-license/            # 授权与吊销列表的验签、内嵌公钥集合（§8.17）
│   ├── infra-a2a/                # A2A 协议客户端与 agent card 拉取（§8.23.7）
│   ├── infra-sandbox-client/     # sandbox-runner 的 mTLS 客户端（§8.10.13、§8.23.6）
│   ├── infra-cache-semantic/     # redis/valkey/qdrant 语义缓存（§8.5）
│   ├── infra-cache-object/       # s3、gcs、azure-blob 缓存（§8.5）
│   ├── infra-clickhouse/         # ClickHouse spend 存储（对等 clickhouse 集成）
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
│   ├── server/                   # 网关唯一 bin `litellm-server`：组合根（读取配置、装配依赖、启动；registry_gen.rs 由 xtask 生成）
│   ├── sandbox-runner/           # 独立服务 bin：stdio MCP、harness、code interpreter 的隔离执行（§8.10.13），不依赖 app
│   ├── client/                   # litellm-client：管理 API 与数据面的类型化 HTTP 客户端（§8.27.1，唯一对外发布的 crate，§2.2）
│   ├── cli/                      # litellm-cli，bin `litellm`：终端客户端（§8.27.1），只依赖 client
│   └── license-signer/           # 授权签发工具，只用于离线签发环境，不进入 server 依赖图与发布镜像（§8.17.11）
├── console/                      # 新管理 UI（TS + React + Vite，独立构建，产物由 server 托管，§8.25）
├── clients/
│   ├── vscode/                   # VS Code 扩展（TS，§8.27.2）
│   └── terraform-provider-litellm/  # Terraform provider（Go，§8.27.3）
├── deploy/
│   ├── docker/                   # Dockerfile（distroless）、Dockerfile.cli（§8.27.4）
│   ├── helm/litellm/             # Helm chart（含 db-init Job）
│   ├── compose/                  # 本地试用：server + PG 15 + Redis + 可选 OTel Collector
│   ├── terraform/{aws,gcp}/      # 部署模块
│   └── homebrew/litellm.rb       # Homebrew tap formula（CLI）
└── tests/
    └── test_suite/               # package `litellm-test-suite`，唯一 [[test]] test_suite（§11）
```

bin 共三个：网关 `litellm-server`、独立服务 `sandbox-runner`、客户端 `litellm`；三者的依赖图互不包含（§5.2）。

**实现期回写（P3，计划 D12、P-12）** **[设计方决定]**：**不建 `litellm-test-support`**。`app::router` 与 `app::bridge` 是 `litellm-app` 的 pub 模块，test-suite 本来就依赖 app，test-support 只会是同一路径的第二个入口。router 与 bridge 的纯入口就是 `app` 的 pub API，确有非 pub 访问需求时再建（届时同步恢复本节目录树与 §5.2 依赖矩阵的对应行）。P3 新建的 crate 为 `litellm-protocol`、`litellm-infra-providers-{core,openai,compat,anthropic,aws,google,azure-ai,native}` 与 `litellm-infra-cache-memory`，`infra-plugins` 与 `infra-providers-{media,search,vector,agents}` 不在 P3 建立。

**`litellm-app` 的模块布局 [设计方决定]**（与附录 A.2 的"Rust 归属"列一一对应，每个模块是一组用例，依赖 domain 与 ports）：

| 模块 | 职责 |
|---|---|
| `app::auth`、`app::admission`、`app::billing`、`app::cache` | 认证（§8.1）、准入（§8.2）、计费（§8.7）、响应缓存（§8.5） |
| `app::router`、`app::router::smart` | Router（§8.3）与智能路由（§8.24） |
| `app::bridge` | 协议桥接器（§7.5） |
| `app::inference::{services,chat,completions,messages,responses,realtime,embeddings,moderations,rerank,images,audio,video,ocr,files,batches,fine_tuning,vector_stores,rag,search,assistants,containers,evals,gemini_native,interactions,utils}` | 四种管道形态与各端点族（§8.18，§8.4.1，附录 A.4.1 的 `/v1/utils/*`） |
| `app::passthrough` | provider 与配置定义的透传（§8.18.9） |
| `app::mcp` | MCP 网关（§8.10） |
| `app::guardrails`、`app::policy`、`app::prompts` | guardrail（§8.20）、策略引擎（§8.23.2）、prompt 管理（§8.23.1） |
| `app::agents`、`app::sandbox` | A2A 与 agent registry（§8.23.7）、harness 会话编排（§8.23.6） |
| `app::platform::{skills,memory,workflows,decisions,traces,lens,telemetry,claude_code_gateway,claude_code_marketplace,public_catalog,subscription_accounts,ui_plugins,compliance}` | 平台功能（§8.23） |
| `app::identity`、`app::identity::onboarding` | 身份、SSO、SCIM、授权服务器（§8.21、§8.10.12），邀请与 onboarding（§8.23.23） |
| `app::license` | 授权评估与受控写入判定（§8.17） |
| `app::integrations`、`app::integrations::{finops,connectors}` | 集成配置与投递（§8.19），FinOps 导出，外部连接器（Moyai 等，§8.23.24） |
| `app::alerting` | 告警路由与检测（§8.22） |
| `app::admin::{tenancy,keys,models,catalog,routing,pricing,cache,limits,spend,audit,tools,settings}` | 管理 API 用例（§8.11） |
| `app::ops` | 健康、请求日志查询、部署告警（§8.26） |

`api-http` 内按入口拆分：`api-http::inference`、`api-http::admin`、`api-http::mcp`、`api-http::a2a`、`api-http::ops`（健康、metrics、调试）、`api-http::console`（控制台静态资源、品牌与 `/ui/v1`）。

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
| sandbox-runner | ✓ | | ✓ | ✓（仅 `ports::sandbox`） | | 仅 `infra-http`、`infra-secrets` | |
| client | ✓ | ✓ | | | | | |
| cli | ✓ | | | | | | |
| license-signer（工具） | ✓ | | ✓ | | | 仅 `infra-license` | |
| test-suite（dev-only） | 可依赖除 server 以外的全部 crate；任何生产 crate 都不得依赖它（**实现期回写（P3，P-12、D12）**：不建 `litellm-test-support`，见 §11） | | | | | | |

- `cli` 只依赖 `client` 与 `util`；`client` 只依赖 `protocol`、`util` 与 reqwest（clippy 的 reqwest 禁令对 client 是唯一例外，因为它不在 server 依赖图中）。`server` 与 `sandbox-runner` 不得依赖 `client`、`cli`、`license-signer`；`client`、`cli` 不得依赖 `app`、`infra-*`、`api-http`、`server`。
- `sandbox-runner` 不依赖 `app`、`api-http` 与除上表外的任何 `infra-*`，与网关只共享 `domain` 与 `ports::sandbox` 契约（§8.10.13）。
- `license-signer` 只用于离线签发环境；CI 检查发布镜像与 `litellm-server` 的依赖图中不存在它（§8.17.11）。

- `domain` 只依赖 `util`（以及 `serde`/`time`/`rust_decimal` 等纯库），不依赖 `protocol`：领域规则不感知线协议。
- **`ConfigScope` 的位置（实现期回写，P1，D37）**：`ConfigScope { Global, Org(OrgId) }` 只定义一次，位于 `domain::scope`（`domain::credential::validate_scope` 需要它，而 domain 不能依赖 ports）；`ports::config` 以 `pub use` 重导出，凭证作用域与 revision 作用域共用这一个类型，不另设 `CredentialScope`。
- `api-http` **不得**依赖任何 `infra-*` 与 `ports`，通过 `app` 暴露的服务接口工作；依赖 `protocol` 仅用于请求与响应的序列化。
- 协议桥接器放在 `app::bridge`（需要 domain 的 `Usage` 归一化与有损字段记录）；provider 适配器不依赖桥接器。

infra 内部允许依赖 `infra-http`、`infra-cloud-auth`、`infra-secrets`，禁止自依赖与环。额外仅允许以下有向边：具体的 `infra-providers-{openai,compat,anthropic,aws,google,azure-ai,native,media,search,vector,agents}` 依赖 `infra-providers-core`；`infra-integrations-{tracing,logs,sinks,metrics,finops}` 依赖 `infra-integrations-core`；`infra-guardrails-{hosted-api,cloud,local}` 依赖 `infra-guardrails-core`；`infra-integrations-core`、`infra-guardrails-core` 依赖 `infra-plugins` 的公共件。任何 core 都不得反向依赖具体的族 crate，族 crate 之间不得互相依赖。`infra-sandbox-client`、`infra-a2a`、`infra-identity`、`infra-license`、`infra-alerting` 只使用上述公共 infra 依赖。需要 embedding 的 infra（语义缓存）不得依赖 provider crate，embedding 由 app 层通过 `EmbeddingsProvider` port 计算后作为参数传入缓存接口。CI 同时校验这些有向边和整张 crate 图无环，不能把 `infra-providers-*` 全部互相放行

- 可见性默认 `pub(crate)`，跨 crate API 显式 `pub`；测试所需的 pub 边界见 §11。

**`ports` trait 全表**：

| trait | 职责 | 实现 crate |
|---|---|---|
| `ChatProvider` / `MessagesProvider` / `ResponsesProvider` / `EmbeddingsProvider` / `CountTokensProvider` | provider 调用（§7.2） | infra-providers-* |
| `CompletionProvider` / `ImagesProvider` / `AudioProvider` / `ModerationsProvider` / `RerankProvider` / `OcrProvider` / `SearchProvider` / `VideoProvider` / `RealtimeProvider` / `FilesProvider` / `BatchesProvider` / `FineTuningProvider` / `AssistantsProvider` / `ContainersProvider` / `EvalsProvider` / `VectorStoresProvider` / `SkillsProvider` / `InteractionsProvider` / `GeminiGenerateProvider` / `CompactProvider`，以及按 deployment 暴露端口集合的 `ProviderPorts` | 各端点族的 provider 调用（§8.18.1） | infra-providers-* |
| `ModelListingProvider` | 上游模型列表（§8.4.2） | infra-providers-* |
| `CostBoundProvider` | 硬预算费用上界（§7.2、§7.4.5） | infra-providers-*（spec 驱动的通用实现在 infra-providers-compat） |
| `PrincipalRepo` | key hash → Principal 回源 | infra-postgres |
| `TenancyRepo` / `ModelRepo` / `CredentialRepo` / `McpRepo` / `GrantRepo` / `PluginRepo` / `AuditRepo` / `IdempotencyRepo` / `IdentityRepo` / `LicenseRepo` / `PlatformRepo` | 管理面实体读写，每个方法是一个完整事务 | infra-postgres |
| `BillingRepo` | 准入、dispatch、rebound、结算、`accept_async`、`accrue`、恢复查询（§8.7、§8.18.1 的 `BillingService` 由 app 基于它实现） | infra-postgres |
| `ResponseStore` | Responses 资源与 background 事件（`response_events`，§8.15、§8.18.4） | infra-postgres |
| `AsyncJobRepo` / `ManagedResourceRepo` | 异步作业领取与 fencing、托管资源与绑定状态（§8.18.6、§8.18.7） | infra-postgres |
| `SpendQueryRepo` | spend 查询与导出（只读副本） | infra-postgres |
| `OutboxRepo` / `EventLogRepo` | outbox 写入、排序器搬运、目的地游标领取与推进（§8.19.3） | infra-postgres |
| `RequestLogSink` / `RequestLogQuery` | 请求日志非阻塞入队与批量写入、查询（§8.26） | infra-postgres |
| `SnapshotSource` | 配置快照全量/增量加载与变更订阅 | infra-postgres |
| `CatalogStore` | 价格目录版本的持久化与读取（§8.8） | infra-postgres |
| `JobLock` | 后台任务选主（§8.16） | infra-postgres |
| `RateLimiter` / `ConcurrencyLimiter` | 限流与并发许可 | infra-redis |
| `HealthStore` | deployment cooldown/健康态与亲和映射共享 | infra-redis |
| `CacheStore` | L1/L2 响应缓存 | infra-cache-memory、infra-redis、infra-cache-semantic、infra-cache-object |
| `SessionStore` | UI 会话、OAuth/SSO 一次性状态 | infra-redis |
| `McpSessionStore` / `McpEventBus` / `UpstreamConnector` / `UpstreamCredentialStore` / `OAuthStateStore` / `EmbeddingIndex`（`ports::mcp`） | MCP 会话、事件转交、上游连接、按用户凭证、OAuth 状态、语义检索（§8.10.3） | infra-mcp、infra-redis、infra-postgres |
| `SandboxRunner`（`ports::sandbox`） | 与 sandbox-runner 的实例与会话契约（§8.10.13、§8.23.6） | infra-sandbox-client |
| `OidcClient` / `SamlVerifier` / `JwksSource` / `TokenIntrospector` / `AuthWebhookClient`（`ports::identity`） | 外部身份协议（§8.21） | infra-identity |
| `LicenseVerifier` | 授权与吊销列表验签（§8.17） | infra-license |
| `LicenseRepo`（`ports::license`）与 P6 身份 ports：`IdentityRepo`、`LoginRepo`、`ScimRepo`、`DomainRepo`、`UserIdentityRepo`、`InvitationRepo`、`IdentityAlerts`（`ports::identity`）；`SessionStore`、`FlowStore`、`ReplayGuard`、`LoginThrottle`（`ports::sessions`）；`OidcClient`、`OidcCredentials`、`OidcProbe`、`JwksSource`、`JwtProbe`、`TokenIntrospector`、`SamlVerifier`、`SamlCredentials`、`AuthWebhookClient`、`SsoWebhookClient`、`WebhookCredentials`、`PasswordHasher`、`BreachedPasswords`、`DnsTxtResolver`、`InvitationDelivery`（`ports::identity`）；`SubkeySource`（`ports::secrets`） | **实现期回写（P6，计划 Task 10 至 31，D8、D34、E-T10-1、E-T12-1、E-T15-1、E-T16-1、E-T17-1、E-T21-5、E-T31-1）**，方法返回 `impl Future + Send`，每个仓储方法一个完整事务（选主任务的写方法带 `&LeaderLease`，围栏在 infra 内）。`LicenseRepo`：`import_license`、`remove_license`、`import_srl`、`record_rejection`、`load_inputs`、`clock_reading`、`tick_clock`、`record_state`、`startup_high_water`、`reconcile_usage`、`clear_over_limit`、`record_gated_write`、`record_feature_alert`，`record_state` 以 `RecordOutcome { Written, Unchanged, Stale }` 报告，`LicenseRepoError` 区分 `Duplicate`、`IdConflict`、`SrlRollback`、`NotFound`、`IdempotencyMismatch`、`Fenced`、`Persistence`；`TenancyRepo::{create_org, create_team, create_user}` 增加 `limit: &LimitContext` 参数，在实体事务内执行 limits。仓储实现在 `infra-postgres`（`PgIdentityRepo`、`PgLoginRepo`、`PgScimRepo`、`PgDomainRepo`、`PgUserIdentityRepo`、`PgInvitationRepo`、`PgLicenseRepo`）；协议客户端在 `infra-identity`（`OpenIdClient`、`JwtVerifier`、`HttpIntrospector`、`BergshamraSamlVerifier`、`HttpWebhookClient`、`Argon2Hasher`、`HibpClient`）；`SessionStore`、`FlowStore`、`ReplayGuard`、`LoginThrottle` 在 `infra-redis`；`DnsTxtResolver` 的 `TxtResolver` 在 `infra-http`（经 `UrlPolicy`）；`SubkeySource` 的 `KeyRingSubkeys` 在 `infra-secrets`，随全局失效读取 KEK 状态；`InvitationDelivery` 的生产实现是 fail closed 的 `WithheldDelivery`（在 server），P8 邮件通道替换；`OidcCredentials`、`SamlCredentials`、`WebhookCredentials` 由 `app::identity::api_auth::ProviderSecrets` 实现。依赖边：`infra-license` 只依赖公共 infra 依赖，`license-signer` 只依赖 `util`、`domain`、`infra-license`，`xtask deps` 的测试断言所有运行时层都不得依赖 `license-signer`，且 signer 不得依赖 `ports` 与其他 infra；route-facing trait（`SsoFlows`、`LocalFlows`、`ProviderFlows` 等）定义在 `app`，不在 `api-http`（§8.21.14） | infra-postgres、infra-identity、infra-redis、infra-http、infra-secrets、server |
| `IntegrationDriver` / `ExportDriver`（`ports::integration`） | 租户出站集成与 FinOps 导出（§8.19.6） | infra-integrations-* |
| `GuardrailDriver`（`ports::guardrail`） | guardrail 检查（§8.20.1） | infra-guardrails-* |
| `AlertChannel` | 告警渠道发送（§8.22.3） | infra-alerting |
| `A2aClient`（`ports::platform`） | A2A 调用与 agent card 拉取（§8.23.7） | infra-a2a |
| `SecretResolver` / `Envelope` | secret 引用解析、DEK/KEK 加解密 | infra-secrets |
| `Tokenizer` | token 估算 | infra-tokenizer |
| `CatalogSource` | 价格目录远程拉取 | infra-catalog |
| `SpendSink` | ClickHouse spend 存储（对等 clickhouse 集成） | infra-clickhouse |
| `Plugin` | 推理管道插件（只有管道 hook，§8.6） | infra-plugins |
| `Clock` / `IdGen` | 时间与 ID | app 内默认实现，测试可替换 |
| `InstanceRegistry` / `KekStore` / `WrappedDekRepo` / `SeedRepo` / `JobRunRepo` / `CredentialRepo` | **实现期回写（P1，计划 D15、D41）**：实例心跳注册与过期清理（`instance_heartbeats`，§8.13、§8.16）；active KEK 状态与轮换阶段（`kek_state`）；wrapped DEK 的分批取行与 CAS 替换（rewrap，`credentials`、`team_deks`）；seed 一次性导入（`seed_imports`）；任务最近执行记录（`job_runs`，带 `leader_epoch` 围栏）；凭证密文的 `insert` 与带所有者守卫的 `replace_sealed(id, expected_version, owner: &CredentialOwner, sealed)`（上表管理面行中的 `CredentialRepo` 在 P1 落地的是这一子集，其余管理面方法在 P2 起补充） | infra-postgres |
| `PrincipalRepo` / `TenancyRepo`（P2 子集）/ `KeyRepo` / `IdempotencyRepo` / `EndUserRepo` / `BillingRepo`（P2 方法集）/ `PtuRepo` / `PartitionMaintenanceRepo` | **实现期回写（P2，计划 D8、D15、D28、D32、D33、R3、E-T10-1、E-T11-1、E-T12-1、E-T16-1、E-T19-1/5、E-T20-3/4、E-T22-1）**，方法均返回 `impl Future + Send`，每个方法一个完整事务（任务类写方法带 `&LeaderLease`，围栏在 infra 内）：`PrincipalRepo`（`ports::auth`）`by_hash`、`bootstrap_state`、`bootstrap`、`record_break_glass`；`TenancyRepo`（`ports::tenancy`）`create_org`、`create_team`、`create_project`、`create_user`、`add_membership`、`create_service_account`、`create_tag`、`grant`、`revoke_grant`、`set_limit_policy`、`load_target`、`member_grants`、`membership_user`、`model_group_owner`、`load_grant`、`delete_team`、`delete_org`、`remove_member`、`disable_user`、`delete_model_group`、`delete_credential`、`user_orgs`、`credential_owner`（其余管理面方法随 P6/P10）；`KeyRepo`（`ports::keys`，新增）`load`、`service_account`、`create`、`rotate`、`due_keys`、`create_pending`、`claim`、`revoke`、`block`、`unblock`、`apply_lifecycle`；`IdempotencyRepo`（`ports::idempotency`）`lookup`、`delete_expired`（幂等记录的写入在各业务方法的同一事务内）；`EndUserRepo`（`ports::end_users`，新增）`get`、`resolve_end_user`（准入前的独立短事务，D15）、`block`（EndUser 策略的唯一写入方是 `TenancyRepo::set_limit_policy(LimitTarget::EndUser)`，E-T20-4）；`BillingRepo`（`ports::billing`）P2 方法集 `admit`、`dispatch`、`settle`、`rebound`、`abort_before_dispatch`、`accrue`、`submit_evidence`、`take_over`、`resolve`、`resolve_not_executed`、`adjust_budget`、`contract_pauses`、`clear_contract_pause`、`operation_scope`、`renew`、`claim_expired`、`expire`、`backlog`、`archive_batch`，以及 `alert(AdmissionAlert)`（E-T21-3：单条非事务 `INSERT … ON CONFLICT (dedup_key) DO NOTHING` 写 `event_outbox`，`AdmissionAlert { UncertainBacklog { org: Option<OrgId>, deployment }, RateLimitDegraded { instance } }`，`dedup_key = <kind>:<subject>:<PG UTC 小时>`）；`AdmitError` 另有 `TeamDeleted`（E-T21-3）（上表 `BillingRepo` 行中的 `accept_async` 随 P4 的 `AsyncJobRepo` 加入，P2 不预留空方法，D33）；`PtuRepo`（`ports::billing`，新增）`ptu_inventory`、`report_failed_ptu`；`PartitionMaintenanceRepo`（`ports::partitions`，新增）`ensure`、`drop_before`、`default_rows`、`report_default_rows`、`sizes`、`open_operation_floor`，`PartitionedTable::ALL` 是分区表清单的唯一来源（E-T23-2；启动时的无围栏预创建是 infra 方法 `PgPartitionMaintenance::ensure_unfenced`，由 server 组装根调用，不是 port 方法） | infra-postgres |
| `RateLimiter` / `ConcurrencyLimiter`（P2 方法集） | **实现期回写（P2，计划 D12、D13、D34、D39、E-T17-1、E-T18-1）**（`ports::limits`）：`RateLimiter` `admit`（每作用域一个 Lua，含并发许可的取得）、`settle`（窗口与 tpd 日期只取 Redis `TIME`）、`compensate`、`hit_counter`（认证失败计数，`AuthFailureScope { Ip, KeyPrefix }`）、`incr_iterations`、`upstream_pressure`（`hs:{deployment:<id>}:fail` 的只读判定）；`ConcurrencyLimiter` `renew`、`release`。Redis 降级时的 `LocalLimiter`（进程内计数，直接调用 domain 算法）在 app 中，不是 port 的第二份实现 | infra-redis |
| `SecretRng` | **实现期回写（P2，计划 D18）**（`ports::clock`）：`fill(&mut [u8])`，key 明文的随机源；默认实现 `app::OsSecretRng`（`OsRng`），测试同样使用它，不可替换为确定性实现（与 `Clock`/`IdGen` 不同） | app 内默认实现 |
| `ports::{provider, cache, health, plugin, continuity, telemetry}` 与 `PricingRepo`、`DiscoveryRepo`、`TeamDekRepo`、`RandomDraw` | **实现期回写（P3，计划 D29、D33、D37、D38、D41、D42、D43、D44、P-2、P-6、P-7）** **[设计方决定]**：`provider`（`Provider`、各协议族 port、`ModelListingProvider`、`CostBoundProvider`、`PriceLookup`、`ProviderRegistry`，方法返回 `BoxFuture`，§7.2）实现在 infra-providers-*；`cache`（`CacheStore`：`get`/`put`/`delete`，只存不透明字节，§8.5）实现在 infra-cache-memory 与 infra-redis；`health`（`HealthStore`：`snapshot`、`report`、`usage`、`try_probe`、`affinity_get`、`affinity_set`，§8.3）实现在 infra-redis；`plugin`（`Plugin`，§8.6）P3 只有 test-suite 中的测试实现（§11 窄例外），生产实现在 P8；`continuity`（`ProvenanceSealer`：`seal`/`open`，§8.15）实现在 infra-secrets；`telemetry`（`Metrics`：`request`、`routing`、`bridge_lossy`、`control_rejected`、`cache`，§8.9）实现在 infra-telemetry，`/metrics` 端点在 P8；`ports::billing::PricingRepo`（`latest_overrides`、`missing_since`、`apply_adjustments`、`mark_revision`，补价重算，§8.4.2.3）与 `ports::models::DiscoveryRepo`（`discovered`、`record`，§8.4.2.4）实现在 infra-postgres，任务类写方法带 `&LeaderLease`；`ports::secrets::TeamDekRepo`（读写 `team_deks`，供 app 的 `TeamSealer` 加密 L2 缓存，D41）实现在 infra-postgres；`ports::clock::RandomDraw`（`draw() -> u64`，Router 的随机抽样，D43）默认实现 `app::OsRandom`（`OsRng`），测试可替换（非事务 port，§11 窄例外）。`ports` 不依赖 infra，`UpstreamErrorClass`、`Timeouts`、`ContinuityDomain` 等共享类型只在 domain 定义一次（D44） | infra-providers-*、infra-cache-memory、infra-redis、infra-secrets、infra-telemetry、infra-postgres、app 内默认实现 |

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

- **EndUser 自动创建 [设计方决定]**，请求带未知 `user` 时先绑定组织的默认 EndUser `LimitPolicy`，参与限流与预算检查，不能按缺少 EndUser 处理。组织可关闭自动创建，关闭后未知 user 返回 403。每个组织设 EndUser 数量上限，默认 100,000，达到上限时未知 user 返回 403 `end_user_capacity_exceeded` 并告警，已有 EndUser 仍按其策略准入。自动创建在 §8.2 的准入事务内完成（已被下文实现期回写 D15/R1 修订：改为准入之前的独立短事务）：先**无锁**查询 `(org_id, user)` 是否存在，已存在则不加任何锁；只有插入路径才对独立的 `org_end_user_quota` 行加锁并检查计数（不锁组织行，避免同组织所有计费请求在组织行上串行化），再 `INSERT … ON CONFLICT DO NOTHING`，冲突即说明并发请求已创建，按已存在处理且不计数。锁顺序见 §8.2。事务失败时释放已经取得的 Redis 许可，不调用上游
- **组织默认 EndUser 策略**：未配置时为"不限预算、不限速率"（即只受 key/team/org 等其他作用域约束），因此自动创建默认可用；组织可设置具体默认值。
- **EndUser 策略读取路径**：EndUser 不进入配置快照、不递增 `config_revision`。§4.2 第 3 步的 Redis 限流需要的 end_user 策略与 blocked 状态从实例内独立 moka 缓存读取（TTL 60s，EndUser 变更经 NOTIFY 精确驱逐）；缓存未命中时一次无锁的 PG 主键查询（计入 §10）；缓存与无锁主键查询都未命中的身份由 `EndUserRepo::resolve_end_user` 在准入事务之外的独立短事务中创建（继承组织默认策略，见下方实现期回写，D15、E-T20-1、E-T20-5）。
- **EndUser 识别来源 [设计方决定]**：来源与优先级按 team（可被 key 覆盖）配置，候选为 `x-litellm-end-user` 头、请求体 `user`、Anthropic `metadata.user_id`、Responses `safety_identifier`。默认只认前两者：Claude Code 的 `metadata.user_id` 每个会话都不同，默认采纳会导致 EndUser 数量爆炸。
- **实现期回写（P2，计划 D15/R1、D16/R5、E-T20-1、E-T20-2、E-T20-3、E-T20-4、E-T20-5）** **[设计方决定]**，修订上文"自动创建在 §8.2 的准入事务内完成"：
  - **独立的短事务**：EndUser 由 `EndUserRepo::resolve_end_user(org, ext)` 在 Redis 第 3 步与准入事务 S1 之前创建或取得（仅当实例缓存与无锁主键查询都未命中时），返回真实 `EndUserId`，此后 Redis 键、准入批次的归属、operation 的 `end_user_id` 与 end_user 预算账户都用该 id。准入事务因此不含 EndUser 语句，始终在 adr_007 的语句上限内。编排顺序：先做 key/project/team/membership/org/tag 的 blocked/expired 与模型权限检查，再解析 EndUser，被拒的调用方不会创建 EndUser 行。
  - **语句结构（E-T20-1）**：`BEGIN` + S1 单语句 CTE（先对存活组织行 `FOR KEY SHARE` 并重查 `deleted_at`，并发删除的组织不创建、不计数；再按 §6.1 级联加锁顺序"组织 → 其配额行"对 `org_end_user_quota` 行 `FOR UPDATE`，`used < end_user_cap` 时插入并计数一次）。未插入时：组织不存在或已删除 → `NotFound`（映射为 `Forbidden`）；否则 S2 按 `(org_id, external_id)` 查询——**达到上限时同样先查**，同一身份抢最后一个名额的落败方得到已有行而不是 `CapacityExceeded`；仍未找到且 `used >= cap` → S3 写 `end_user_capacity` outbox（`dedup_key = end_user_capacity:<org>:<UTC 小时>`）后提交并返回 403 `end_user_capacity_exceeded`（此时尚未取得任何 Redis 许可）。语句数 ≤ 3，告警路径 4。`org_end_user_quota` 行由 `organizations` 插入触发器创建。代价：自动创建的 EndUser 即使随后准入失败也保留名额（同一身份不重复占名额）。
  - **继承默认策略（E-T20-2，D15-a）**：自动创建的 EndUser 存 `limit_policy = NULL`（继承），有效策略在使用时计算 `own.or(org_default)`（domain `admission::end_user::effective_policy`），账户限额副本的 `policy_version = end_user.version + organizations.version`（两者单调递增，继承与显式切换、组织默认值变更都使其增大，准入据此采纳新副本；部分过期的视图可能平局，但任何完全新鲜的视图都大于全部过期视图，因此在下一次新鲜准入时收敛）。组织默认值的写入方（P10）必须同事务递增 `organizations.version`；EndUser 删除（P10）必须同事务递减 `org_end_user_quota.used`。
  - **读取与失效（D16、R5、E-T20-3、E-T20-4）**：实例内 moka 缓存（TTL 60 s，按 `(org_id, external_id)`）；EndUser 策略的唯一写入方是 `TenancyRepo::set_limit_policy(LimitTarget::EndUser)`，`EndUserRepo::block` 只改 blocked（值未变时不写、不审计、不通知）；两者同事务写审计并 `pg_notify('litellm_end_users', …)`，不 bump 配置 revision。缓存先插入再复查 epoch，`evict`/`clear` 先递增 epoch 再失效；LISTEN 断开时清空 EndUser 缓存。通知 payload 含外部身份（PII），不可读的通知只记录错误种类与 payload 长度。频道分派见 §8.12。
  - **达到上限后的代价（E-T20-5）**：每个未知身份都执行一次 `resolve_end_user`（配额行锁 + 一次查询，告警按小时去重）；准入编排为此在 EndUser 缓存中加按组织的"已满额"负缓存（键为 `(org, organizations.version)`，TTL 10 s），命中时不再执行 `resolve_end_user`（实现期回写，P2，Task 21）。
  - **解析时点与来源（E-T21-1 ①、E-T21-4）**：准入编排接收请求中的身份候选（`CallPlan.end_user: RequestIdentities`），在全部非 end-user 检查之后、在 `admit` 内解析 EndUser，调用方不预先解析；识别来源先取 key 的 `end_user_sources`（为空时用 team 的）；`EndUserError` 显式映射：`NotFound`（组织不存在或已删除）→ 403 `Forbidden`，`AutoCreateDisabled` → 403，`CapacityExceeded` → `end_user_capacity_exceeded`。
- **Tag 可信性 [设计方决定]**：tag 必须先注册（`tags` 表，带 `LimitPolicy`）。请求携带的 tag 只有在 key 或 team 的 `allowed_tags` 内才生效，否则请求被拒绝（400），防止换 tag 名绕过预算或滥用 tag 路由。key 可绑定默认 tag（自动附加）。

| 实体 | 关键属性 |
|---|---|
| `Organization` | id、name、allowed_models、`LimitPolicy` |
| `Team` | id、org_id、name、allowed_models、model_aliases、`LimitPolicy`、blocked |
| `User` | id、email、status；平台角色；外部身份经 `user_identities` 链接，不在 User 上存 `idp_subject`（§9） |
| `Membership` | (user, org/team)、role、成员级 `LimitPolicy`（团队内个人额度） |
| `ApiKey` | id、team_id（必填）、owner、name、hash（SHA-256）、prefix（展示用）、scopes、allowed_models、allowed_tags、default_tags、`LimitPolicy`、expires_at、status、rotation 元数据 |
| `EndUser` | id（外部标识）、org_id、`LimitPolicy`、blocked |
| `LimitPolicy` | 值对象：`budget: Option<Budget>`、`rate: Option<RateLimits>`、`resource_budgets: Map<(ResourceKind, ResourceId), Budget>`（ResourceKind = `model_group` 或 `mcp_server`） |
| `Budget` | `hard_limit`、`soft_limit`、`period`（`Day/Week/Month/Total`，UTC 日历对齐，`Week` 按 ISO-8601 周；**[设计方决定]** V1 只支持 UTC，不支持按时区对齐） |
| `RateLimits` | `rpm`、`tpm`、`tpm_basis`（`input` / `output` / `total`，默认 `total`）、`max_concurrency`、`tpd` |
| `ServiceAccount` | id、team_id、name、role（不高于创建者）、status。Service 所有的 key 的 owner 即为 ServiceAccount；Service 所有的资源（如 Responses）按 ServiceAccount 校验归属，不按单个 key |

**实现期回写（P2，计划 D12、D14、D30、D38、C1）** **[设计方决定]**：
- `LimitPolicy` 增加 `resource_rates: BTreeMap<ResourceRef, RateLimits>`（按 key/team/org/project 的模型级限额，`serde_pairs` 形态，默认空）；`RateLimits` 增加 `enforce: Always | OnUpstreamPressure`（默认 `Always`）与 `count_cache_read: bool`（默认 false）。均为加法变更。`RateLimits` 有上限校验：`rpm`、`tpm`、`tpd` ≤ 10_000_000_000，`max_concurrency` ≤ 1_000_000（使 Redis Lua 的 double 中间值精确，§8.2）。
- `Team` 另有 `allowed_tags`、`default_tags`、`end_user_sources`（默认 `{header, body_user}`）、`priority_class`、`is_system`、`ptu_share`（0 < x ≤ 1，A.3.3.1 D-PTU1）；`Organization` 另有 `is_system`、`end_user_auto_create`（默认 true）、`end_user_cap`（默认 100 000）、`end_user_default_policy`；`Project` 与 `ApiKey` 另有 `priority_class`（team 优先于 key，§8.24.8）。
- **system team（D30）**：bootstrap 创建平台组织 `platform-system` 与其 team `platform-system`；每个组织创建时同事务创建 `org-system` team（`is_system = true`，不可删除、不可加成员）。PTU 等平台/组织级固定成本计入 deployment owner 的 system team（全局 → `platform-system`，组织私有 → 该组织的 `org-system`）。系统组织不可删除。
- **用户级写入（C1）**：禁用、改 email、删除用户只能由 platform_admin 执行，或对该用户在**全部**组织中的角色逐一通过 `authz::may_manage_member`；P2 的创建用户只允许 platform_admin（组织级开通随 SSO/SCIM 在 P6）。租户用例一律先授权再做存在性与归属检查：`org`/`team` 与 DB 行不符 → `Forbidden`；对非平台写入者，缺失的行同样报 `Forbidden`（不暴露其他租户的 id 是否存在）。成员关系的限额写入同样经 `may_manage_member`。

**[设计方决定]** 与旧系统的差异（为"干净"而简化）：
- 预算统一用 `LimitPolicy` 值对象挂在实体上，取代旧系统一半内联、一半 `BudgetTable` 的混用。
- 预算周期用**日历对齐的周期 ID**（如 `2026-10`）做计数键，不需要"reset job"，也没有 `budget_reset_at` 漂移问题。周期由准入事务中的 PG 事务时间（`transaction_timestamp()`）决定，不用实例本地时钟，避免实例间时钟偏差导致午夜前后写入不同周期。（实现期回写，P2，计划 D6、E-T22-1：同一请求后续的 attempt/part/slot 沿用根请求第一个准入事务的锚点；唯一例外是固定期间计提 `accrue`，其锚点为被计提那一天的 UTC 起点，见 §8.2。）
- `LimitPolicy` 校验（domain 纯函数，管理写入时执行）：`None` 表示不限；`hard_limit = 0` 表示禁止调用；负数非法；`soft_limit ≤ hard_limit`；`Total` 周期的账户 `period_start` 固定为纪元起点。
- **[全量对等修订]** `Project`（team 与 key 之间的层级，含项目模型配额）、访问组（access group，把一组模型组、MCP server、agent 打包授权，§8.11.2）、JWT→key 映射均在范围内。模型访问控制以 `allowed_models` 为基础（支持 model group 名、通配 group 与访问组名，§8.4.2）。Project 是可选层级：key 可以直接属于 team，也可以属于 team 下的某个 project；project 有自己的 `LimitPolicy` 与 `allowed_models`，作为准入作用域之一（§8.2），RBAC 增加 `project_admin`（§6.2）。JWT→key 映射见 §8.21.8。
- **ApiKey 的种类与来源**：`kind ∈ {standard, sandbox_session（harness 与 stdio 实例的会话级临时 key，§8.10.13）, oauth_session（授权服务器为"代理 API"签发的短期 key，§8.10.12）}`；`origin ∈ {manual, cli_login, jwt_mapping}`（§8.21）；可选 `agent_id`（agent key，§8.23.7）与 `allowed_cidrs`（§8.21.9）。临时类 key 与其绑定对象（会话、grant）一同吊销。
- Key 必须属于 Team（旧系统允许游离 key），使权限与计费归属总是确定的。
- **Key 轮换**，手动 `rotate` 锁定并要求前任 key 为 active，在事务中生成新 key，只持久化 hash 与 prefix，同时吊销前任已有的 pending_claim 记录。提交成功后向本次调用返回一次明文，旧 key 同时进入 `rotating`，在宽限期内仍可用，默认 24h。不能用不同幂等键再次轮换已 rotating 的前任。周期自动轮换只创建 `pending_claim` 记录，包含新 key id、前任 key id 与领取截止时间，此时不生成 secret，hash 与 prefix 为空。每个前任 key 最多有一条有效待领取记录，任务重试不重复创建。outbox 的 `KeyLifecycle` 事件仅含 id 与时间

**ServiceAccount 的领取**：ServiceAccount 无法交互登录，因此由其前任 key 领取：前任 key 自动带有仅能调用自身 claim 的 `key:claim_self` scope（不能用于其他管理操作），也可由有权为该 ServiceAccount 签发 key 的管理员（角色不低于其绑定角色）代领。因每个 ServiceAccount key 都带有 `key:claim_self`，ServiceAccount 的管理型 key 不能代领同队其他 key（有意为之）。平台级自动化使用每个部署自动创建的 `platform-system` team 下的 ServiceAccount，其 spend 计入该系统 team。

owner 通过受审计的 `POST /admin/v1/keys/{id}/claim` 领取；有权为该 owner 签发 key 的管理员也可代领（`keys:claim` 与 `keys:write` 对齐：member 只限自己的 key，org_admin、team_admin、project_admin 在其作用域内，且须满足对 owner 的角色上限 `may_manage_member`）。**实现期回写（P2，裁定 D27-a）**。事务锁定前任与待领取记录，重新检查 owner/team/org 可用、前任仍为 active、记录未过期以及当前授权，才生成 secret、保存 hash/prefix、将新 key 置为 active 并启动旧 key 的宽限期。未领取到期只使待领取记录 expired，不改变旧 key。进程在领取前重启不会损失 secret，因为尚未生成。创建、rotate、claim 的明文仅存在于本次请求内存和首次响应，禁止写入日志、审计、outbox、插件、webhook 与幂等响应缓存。提交成功但响应丢失时不承诺再次领取，恢复方式见 §8.11

**实现期回写（P2，计划 D27、D27-a、D36、E-T16-1、C2）** **[设计方决定]**：
- key 生命周期默认值：轮换宽限 `keys.rotation_grace` 24 h、领取期限 `keys.claim_window` 7 天；周期自动轮换由 key 的 `rotation_interval`（可空）与 `next_rotation_at` 驱动，创建 pending_claim 时把前任的 `next_rotation_at` 前移一个间隔。业务时间（宽限、领取期限、到期、轮换）取 `Clock`，SQL 以参数传入。
- 用户 owner 必须为 active，且有覆盖该 key 所在 team/project 的成员关系；没有成员关系的 platform_admin 不能拥有 key。claim 在事务内重查 owner、父实体存活与状态，但不在事务内重查调用方自身授权（授权在用例层基于 DB 行完成，与租户用例一致）。
- revoke/block/unblock 同样经对 owner 的角色上限检查；unblock 不走 owner 本人路径（owner 不能解除管理员对自己 key 的封禁，须由高于 owner 的管理员解除）。ServiceAccount 绑定角色为 project_admin 时，角色上限按 key 所在 project 判定，无 project 的 key 拒绝。
- 生命周期任务的写入（`create_pending`、`apply_lifecycle`）只记 `key_lifecycle` outbox 事件，不写 `audit_log`；状态变化时 bump 组织 revision。
- key 签发、轮换、领取的事务遵循下文级联矩阵的全局加锁顺序（C2）。
- **key 谱系根（实现期回写（P2，E-FR-1 ②））** **[设计方决定]**：`api_keys.lineage_root_id`（NOT NULL，自引用外键；首个 key 取自身 id，successor 继承 predecessor 的值）。key 级预算账户（D4 `AccountKey`）与限流作用域 `rl:{key:<root>}` 都按谱系根归属，轮换与领取不会重置 key 级 spend 与计数；key 作用域的拒绝（blocked、expired、budget exceeded）报出谱系根 id。key 限额是谱系属性（E-FR-2）：`limit_policy` 与独立的 `limit_version` 只存在谱系根行，认证按 `lineage_root_id` 读取；轮换、领取不复制限额，状态变更不递增 `limit_version`，限额写入锁根行并递增 `limit_version`。
- **key 标签受 team 约束（实现期回写（P2，E-FR-1 ③））** **[设计方决定]**：签发、轮换、领取（领取会为 successor 签发带复制标签的密钥）时，key 的 `allowed_tags` 与 `default_tags` 必须是所属 team `allowed_tags` 的子集，且每个标签都已在组织注册；否则拒绝。
- **成员关系覆盖 key（实现期回写（P2，E-FR-1 ⑧））**：规则只在 domain 中定义一处，SQL 实现与之以测试对照。

**生命周期级联矩阵 [设计方决定]**：

| 操作 | 规则 |
|---|---|
| 删除 Team（有 active key） | 默认拒绝（409，列出 key 数）；`?cascade=revoke` 时同一事务内吊销全部 key 与 ServiceAccount 后软删除 team；Responses 立即不可访问，L2 缓存 namespace 作废，team DEK 进入延迟 crypto-shred（责任结清后执行，见下） |
| 删除 Team / Organization 时存在未决 operation | 该 team/组织下存在 reserved、dispatched、async_pending 或 uncertain 的 operation 时拒绝（409，列出数量），先完成或人工核对（§8.7.1）；`cancel_async_jobs=true` 与托管资源的处理见 §8.18.6.7 |
| 删除 Organization | 必须先删除其全部 team；随后软删除组织私有 ModelGroup/Deployment/McpServer、吊销 grants；组织私有凭证与 team DEK 进入**延迟 crypto-shred**：前置条件是不存在未决 operation（上一行），shred 前凭证仅供恢复任务使用；Responses 资源立即不可访问并进入清理；账本与审计保留 |
| 移除团队成员 | 该成员拥有的、属于该 team 的 key 同一事务内吊销（实现期回写 C2：扩展为移除任一成员关系时按其作用域吊销，见下方回写） |
| 禁用 User | active key 进入 blocked，pending_claim 记录吊销，其余 key 保持状态和原有到期时间但均因 owner 禁用而拒绝认证与领取，UI 会话失效（`session_epoch` 递增），授权服务器上的全部 grant（CLI、MCP 客户端）吊销 |
| 删除全局资源 | 有 grant 引用时拒绝（409），先撤销 grant；被 fallback 链引用时拒绝 |
| 删除 Credential | 有 deployment 引用时拒绝（409）；被 async_pending 作业或 active 托管资源绑定引用时拒绝（§8.18.6.7） |
| 删除 Deployment | 存在 async_pending 作业或 active 托管资源绑定时拒绝（409），可先禁用（§8.18.6.7） |

**实现期回写（P2，计划 D26、R4、C2、C3）** **[设计方决定]**：
- **阶段归属**：P2 落地除"删除 Deployment"外的各行（其判定对象 `async_jobs`、`managed_resource_bindings` 在 P4 建立，**"删除 Deployment"整行归 P4**，P2 不提供 deployment 删除用例，R4）。各行的后续阶段效果（Responses 不可访问 P4、L2 namespace 作废 P3、延迟 crypto-shred P4、授权服务器 grant 吊销 P6、async/托管资源引用 P4）在 P2 以级联结果中的"待后续阶段处理"列表返回，不做空实现。"删除全局资源：被 fallback 链引用时拒绝"归 P3/P4（P2 无 fallback 表，C3）。
- **软删除（R4）**：`model_groups`、`deployments` 有 `deleted_at`，名称唯一改为只在存活行中成立的部分唯一索引，快照查询过滤已删除行。删除 model group 时同事务软删除其 deployment（C3）；别名指向已删除的 model group 时解析为 `None`，不回退到后续解析步骤（有意为之，§6.3）。
- **全局加锁顺序（C2）**：组织 → team → project → model group → key。级联删除对父行 `FOR UPDATE`，子行写入对父行 `FOR KEY SHARE` 并重查存活；key 按 id 序加锁。所有写入入口（含 key 签发/轮换/领取、EndUser 创建的"组织 → 配额行"）遵守同一顺序。
- **409 计数**：删除 Team 的 active key 计数包括全部 live key（pending_claim、active、rotating、blocked，C3）。
- **移除成员关系（C2/S1）**：移除**任一**成员关系（含组织级）同事务吊销该用户在该成员关系作用域内的 live key（组织级 → 该组织内全部 live key），除非该用户的其他成员关系仍覆盖该 key 所在 team/project。
- **禁用用户（C2）**：仓储在锁住用户行后重算其组织集合，与用例授权所用集合不同 → `Forbidden`；已禁用用户再次禁用为无操作（不递增 `session_epoch`、不 bump revision、不审计）。
- 系统组织与 system team 不可删除（`Validation`，D30）。

`grants` 不使用多态外键：表中每种可授予资源一个可空外键列（`model_group_id`、`mcp_server_id`、`mcp_toolset_id`、`access_group_id`、`agent_id`、`search_tool_id`、`vector_store_id`、`guardrail_id`、`passthrough_endpoint_id`、`claude_code_plugin_id`、`sandbox_profile_id`、`router_profile_id`），用 `CHECK (num_nonnulls(...) = 1)` 覆盖全部资源列，保证恰好引用一个；授予对象同理（`org_id`、`team_id`、`project_id`）。由数据库保证引用完整性。

**实现期回写（P2，计划 D19、PF10）** **[设计方决定]**：资源列逐阶段增长——资源表尚不存在时无法建外键，P2 只建 `model_group_id` 资源列与三个被授予列（`CHECK (num_nonnulls(model_group_id) = 1)`、`CHECK (num_nonnulls(org_id, team_id, project_id) = 1)`），后续阶段随资源表增加可空外键列，并在同一 `chore(db)` 中把资源 CHECK 扩展到全部资源列。租户一致性由复合外键保证：`teams` 有 `UNIQUE (id, org_id)`，`api_keys`、`projects`、`memberships`、`service_accounts`、`billing_operations` 以 `(team_id, org_id)` 引用；用例构造授权 `Target` 一律取自 DB 行。

### 6.2 RBAC

| 角色 | 作用域 | 能力 |
|---|---|---|
| `platform_admin` | 全局 | 一切 |
| `platform_viewer` | 全局 | 只读一切 |
| `org_admin` | 组织 | 管理本组织 teams/users/keys/tags/预算，以及**本组织私有**的模型组、deployments、凭证、MCP server（http、sse、openapi；stdio 只能是全局资源，§8.10.13）；把全局资源授权给本组织的 team |
| `team_admin` | 团队 | 管理本团队成员与 keys |
| `project_admin` | 项目 | 管理本项目的 keys 与项目级限额 |
| `member` | 团队 | 创建/轮换/删除自己的 keys，看自己的用量 |
| `viewer` | 团队 | 只读 |
| `billing_admin` | 全局（由 platform_admin 委派） | 查看与人工核对 uncertain operation（`billing:resolve`，§8.7.1），查看全部 spend；不能管理租户与资源 |

插件权限：全局插件只由 `platform_admin` 配置；组织私有插件由 `org_admin` 配置（§8.6）。

角色到细粒度权限（`<resource>:<action>`）的映射是 domain 中的静态表（§8.11 的权限模型）；MCP 能力（§8.10.7）、身份与 SSO 相关权限（§8.21.12）是本表的扩展，按同一判定函数执行。

Key 带 `scopes`：`inference`、`mcp`、`admin:read`、`admin:write`、`guardrails:apply`（§8.20.7）、`workflows:write`（§8.23.14）、`key:claim_self`（仅 ServiceAccount 前任 key 自动带有）。推理 key 默认只有 `inference`。授权判定是纯函数 `domain::authz::authorize(principal, action, resource) -> Decision`。

### 6.3 模型与路由域

| 概念 | 说明 |
|---|---|
| `ModelGroup` | 对外模型名（如 `gpt-4o`、`claude-sonnet`），客户端请求的就是它；含别名；`kind = exact \| wildcard`（通配 group 见 §8.4.2）；`owner_org: Option<OrgId>`（见下） |
| `Deployment` | 一个可调用的上游：provider（及 `protocol`/variant，§7.3.4）、upstream model id、`endpoint`（带类型的值对象：`Url{base_url}` 或 `K8sService{…}`，后者只允许 platform_admin 用于全局 deployment，§8.14.1）、credential 引用、权重、rpm/tpm 容量、超时、region、tags、`enabled`（管理态，与 §8.3 的健康态是两个独立维度）、provider 参数（region/project/location 等部署位置信息放在 deployment，身份信息放在 credential）、`unsupported_params`、`extra_endpoints`（§7.3.3）、`forward_headers`（§8.4.1）、`clientside_credentials`（§8.4.1.3）、`prompt_template`（§7.5.1 R2）、`subscription_account_id`（§8.23.20） |
| `RoutingPolicy` | 每个 group：strategy、retry policy、fallback 链（generic / context_window / content_policy，**按 `model_group_id` 引用**，不按名字）、cooldown 参数、亲和策略（§8.3）；**实现期回写（P3，计划 D26、D27、D46）**：domain 类型（serde，`deny_unknown_fields`，缺失字段取默认值）的字段为 `strategy`、`retry`、`fallbacks`、`cooldown`、`affinity`、`timeouts`、`continuity_unavailable`（`strip` 或 `fail`）、`allow_lossy_fallback`、`flags`（`GroupFlag`）、`fastest_response`（`Hedge { max_parallel, hedge_delay_ms }`，`max_parallel` 2 至 5，`hedge_delay_ms` 不超过 600 000 ms，E-T22c-1 S1）、`probe_interval_s`，以及 **`mid_stream_continuation`**（默认 `false`，提交点之后的中途续写开关，§8.3，请求不能开启）。`model_groups.routing_policy`、`cache_policy`、`wildcard` 三个 jsonb 列只经 domain 的 `RoutingPolicy`、`CachePolicy`、`WildcardPolicy` 读写，deployment 的 `params` 只经 `DeploymentParams` 读写（含 `embeddings_max_batch: Option<u32>`，只能小于等于适配器 `Capabilities.max_batch`，§7.4.7） |
| `ModelSpec` | 来自价格目录：上下文窗口、能力标志、定价 |

**资源归属 [决定]：全局 + 组织私有。**
- `ModelGroup`、`Deployment`、`Credential`、`McpServer` 均带 `owner_org: Option<OrgId>`：`None` = 全局资源（只有 `platform_admin` 可管理），`Some(org)` = 组织私有资源（该组织的 `org_admin` 可管理，只对该组织可见，即 BYOK）。
- 唯一性：`(owner_org, name)` 唯一，全局资源与各组织私有资源可同名。
- 解析顺序（第一个命中即停止）：① team 的 `model_aliases`（别名 → `model_group_id`）；② 调用方组织私有 exact ModelGroup 的名字与别名；③ 已授权给调用方的全局 exact ModelGroup 的名字与别名；④ 组织私有 wildcard group；⑤ 已授权全局 wildcard group（通配匹配规则见 §8.4.2.2）。解析结果始终是 `model_group_id`（通配时另带 `captured_model`），此后路由、fallback、缓存、预算都只用 id。fallback 目标按 id 引用，因此组织私有的同名组不会遮蔽全局链中的目标；fallback 目标仍需通过 key/team 的 `allowed_models` 与 grants 校验，未通过则跳过该目标。
- UsageEvent 同时记录 `requested_group`（客户端请求解析出的组）与 `served_group`（实际服务的组）。模型级预算（`resource_budgets` 中 kind 为 `model_group` 的项）按 `served_group` 计入：费用由实际服务的模型产生。
- 使用授权：全局资源需通过 `grants`（resource → org / team）显式授权才可用；组织私有资源默认对本组织所有 team 可见，可再用 team 级 `allowed_models` 收窄。
- 私有 Deployment 只能引用同组织的 Credential，不能引用全局或其他组织的 Credential。组织使用全局资源时只能调用获 grant 授权的全局 ModelGroup/Deployment，不能复制其 Credential 引用或修改其 endpoint
- Credential 绑定允许的 provider 和规范化 endpoint origin，写入配置及每次出站前均验证。全局绑定仅由 platform_admin 修改，组织不能通过 grant 获得全局凭证明文或重新绑定权。携带凭证的请求禁止自动重定向，避免将认证信息发往其他 origin
- 计费：私有 deployment 照常计算成本并计入组织 spend（BYOK 场景下成本用于展示与预算，组织可将价格覆盖为 0）。
- **实现期回写（P2，计划 D14、D20、E-T19-6、C3）** **[设计方决定]**：`allowed_models` 在 DB 中存 model group **名字**（`text[]`，空 = 继承上级）；解析后为 `AllowedModels { Inherit, Only(BTreeSet<ModelGroupId>) }`，非空列表中的名字全部失效时为空集（不允许任何模型），交集按解析后的 id 计算。上述解析顺序 ①–③ 在 P2 落地为 domain `admission::models::resolve_model_group`，④⑤（通配 group）与访问组名在 P3/P10 扩展同一函数。别名指向已删除的 group 时解析为 `None`，不回退到后续步骤（有意为之）。model group 另有 `admission`（jsonb，domain `GroupAdmission { priority_reservation, default_priority = 0.25, saturation_threshold = 0.50, default_max_output_tokens }`，经快照下发）与 `aliases`；deployment 另有可空的 `rpm`、`tpm`（group 容量 = 已启用 deployment 之和，任一缺失则该维度容量未知，§8.24.8）与 `ptu_count`、`cost_per_ptu_per_hour`（§8.16 PTU 分摊）。

### 6.4 用量与成本

- `Usage` 是**互不相交**的计量字段集合，任何 token 只计入一个字段：`input_uncached`、`cache_read`、`cache_write_5m`、`cache_write_1h`、`output_text`、`output_reasoning`、`audio_in`、`audio_out`、`image_in`、`image_out`、`server_tool_calls{kind → count}`（如 web search）、`requests`；另有 `service_tier` 与 `usage_source`（`upstream` / `estimated`）。各 provider 的归一化映射写进 domain 的映射表并有测试：

  | provider 报告 | 归一化 |
  |---|---|
  | Anthropic `input_tokens`（不含缓存）、`cache_read_input_tokens`、`cache_creation.ephemeral_5m/1h_input_tokens` | 直接映射到 `input_uncached`、`cache_read`、`cache_write_5m/1h` |
  | OpenAI `prompt_tokens`（**包含** `cached_tokens`）、`completion_tokens`（包含 `reasoning_tokens`） | `input_uncached = prompt − cached`；`output_text = completion − reasoning` |
  | Gemini `promptTokenCount`、`cachedContentTokenCount`、`thoughtsTokenCount`（单独计） | `input_uncached = prompt − cached`；`output_reasoning = thoughts` |
  | Gemini `toolUsePromptTokenCount`（**实现期回写，P3，E-T10-1 ⑤**：计入总量，Google 文档 G1，见 §7.3.8 矩阵证据表）；OpenAI chat `prompt_tokens_details.cache_write_tokens`（新增字段，OpenAI 文档 O1 的 usage 定义） | 适配器映射表必须把它们计入某个 `Usage` 字段，不得丢弃；归入哪个字段在 Part B 的 vertex_ai、gemini、openai 适配器映射表中随录制确认 |
  | Bedrock Converse `inputTokens`、`cacheReadInputTokens`、`cacheWriteInputTokens` | 直接映射；`cacheWriteInputTokens` 不区分 TTL，按请求中 `cachePoint` 设置的 TTL 归入 5m/1h（未设置为 5m） |
  | Bedrock Invoke（Anthropic 模型）、Vertex AI（Claude） | 与 Anthropic 行相同（返回 Anthropic 格式） |
  | OpenAI Responses `input_tokens`、`input_tokens_details.cached_tokens`、`output_tokens_details.reasoning_tokens` | 同 OpenAI chat 行的减法规则 |
  | DeepSeek `prompt_cache_hit_tokens`、`prompt_cache_miss_tokens` | `cache_read = hit`；`input_uncached = miss` |
  | Cohere v2 `meta.billed_units.input_tokens/output_tokens` | **以 billed_units 为准**（而非 `tokens`），映射到 `input_uncached`、`output_text` |

  其余 openai_compat provider 按 OpenAI chat 行处理；适配器若发现上游字段偏离该格式，必须在自己的映射表中声明。逐 provider × 协议的映射是适配器验收项（§11）。

- `Price`：从目录解析（§8.8），支持阈值分层（`_above_Nk_tokens`）、cache 读写价格（含 1h 写入）、reasoning 价格、service tier（flex/priority）价格、server tool 按次价格（如 `search_context_cost_per_query`）。目录缺少某计量字段的价格而该字段非零时，结算标记 `price_missing` 并告警，不按 0 计费静默通过；硬预算作用域下该组合在准入时即拒绝。
- `Cost = price.apply(usage)`，用 `rust_decimal::Decimal`（禁止 f64 记账）。
- `UsageEvent` 与服务计量见下文。每次可能计费的 attempt 独立结算，以 operation_id 幂等，request_id 用于聚合整次请求，不能丢弃失败尝试产生的费用
- provider 专有用量随 Usage 保留，经桥接与流聚合传到成本计算，不用隐藏字段旁路传递。遵循既有 [usage ADR](../../adrs/adr_001_provider_usage_fields_ride_as_usage_extras.md) 的信息保留原则，计价前由对应适配器验证扩展字段

**Usage 的服务计量扩展**

`Usage` 保持"互不相交的计量字段"原则，在 token 类字段之外增加服务计量：

```rust
pub struct Usage {
    // 既有 token 字段（§6.4）：input_uncached, cache_read, cache_write_5m, cache_write_1h,
    // output_text, output_reasoning, audio_in, audio_out, image_in, image_out, server_tool_calls, requests
    pub video_in: u64,                                  // 输入视频 token（Gemini 等）
    pub cache_read_audio: u64,                          // 从 audio_in 中拆出的缓存读（目录有独立价格）
    pub cache_read_image: u64,                          // 从 image_in 中拆出的缓存读
    pub cache_write_12h: u64,                           // 目录 `_above_12hr` 写入价
    pub citation: u64,                                  // Perplexity citation tokens（从 output 中拆出）
    pub service: BTreeMap<ServiceUnit, Quantity>,       // 非 token 计量
    pub service_tier: ServiceTier,                      // Standard | Batch | Flex | Priority | Ultrafast | Balanced | Decisions
    pub region_class: Option<RegionClass>,              // Eu | Us | Regional，用于 uplift multiplier
    pub usage_source: UsageSource,
}

/// Quantity 为非负 Decimal（秒、页、GB·天可为小数）。
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
pub enum ServiceUnit {
    ImageCount { size: ImageSize, quality: ImageQuality },   // size/quality 由适配器规范化为目录档位
    ImagePixels,                                             // input/output_cost_per_pixel
    AudioInSeconds,
    AudioOutSeconds,                                         // output_cost_per_second（音频）
    TtsCharacters,
    VideoOutSeconds { resolution: VideoResolution },         // output_cost_per_second_{480p,720p,768p,1080p,2k,4k} / per_video_per_second
    VideoInSeconds,                                          // input_cost_per_video_per_second（含 _above_8s/_15s 区间）
    OcrPages, OcrAnnotationPages, OcrCredits,
    SearchQueries { tier: Option<SearchTier> },              // input_cost_per_query / search_context_size / tiered_pricing
    RerankQueries,                                           // input_cost_per_query（rerank mode）
    RerankSearchUnits,                                       // Cohere billed search_units
    StorageGbDays { kind: StorageKind },                     // vector_store | file_search | container
    CodeInterpreterSessions,
    FileSearchCalls,                                         // file_search_cost_per_1k_calls
    ComputerUseTokensIn, ComputerUseTokensOut,               // computer_use_*_cost_per_1k_tokens
    TrainingTokens,
    GuardrailUnits { unit: GuardrailUnitName },              // Bedrock *Units 名称、Azure Prompt Shield 文本记录
    TextMessages,                                            // input_cost_per_text_message（xAI realtime）
    SandboxSeconds, SandboxSessions,                         // sandbox_profiles.price_per_second / price_per_session（§8.23.6，价格来自覆盖价）
    ProvisionedSeconds,                                      // cost_per_second（Bedrock provisioned/commitment）
    DbuTokensIn, DbuTokensOut,                               // Databricks DBU 计价（与 token 价格二选一，由适配器声明）
}
```

`requests` 字段继续表示按次计价（`input_cost_per_request`）。`server_tool_calls{kind}` 保留 web search、google maps grounding 等**随模型调用发生**的工具；独立端点的查询（search 端点）用 `SearchQueries`，二者不重叠。

**UsageEvent**

`UsageEvent` 是**一个**类型。公共字段为 event_id、operation_id、request_id、attempt_index、part_index、`slot`、principal、team/org/project/user/end_user、tags、cost、status、settlement_basis、price_version、时延，以及 `role: OperationRole`（主调用、附属、存储计量，§8.18.1）、`origin`（业务来源：`user`、`router_classifier`、`router_embedding`、`compaction`、`shadow_eval`、`judge`、`harness`、`rag_subcall`、`estimator`、`probe`、`system`，§8.24.8；`requests` 计数只统计 `origin = user`）、`parent_operation_id: Option`、`parent_request_id: Option`（运行中产生的子调用，§8.18.8）、`resource: (ResourceKind, ResourceId)`、`family: EndpointFamily`、`charge: ChargePolicy`、`session_id: Option`、`job_id: Option`、`controls_used`、`credential_source`（§8.4.1）。明细枚举：

```rust
pub enum UsageDetail {
    Llm { requested_group, served_group, deployment, provider, usage: Usage, cache_hit: bool },
    Service { family: EndpointFamily, target: TargetRef, deployment: Option<DeploymentId>, provider, usage: Usage },
    Tool { mcp_server, tool, calls: u32 },                       // MCP 工具调用，§8.10.16
    Storage { resource: ManagedResourceId, day: NaiveDate, usage: Usage },
}
```

**实现期回写（P3，计划 D6、E-T24-1）** **[设计方决定]**：`EndpointFamily` 增加 `Provisioned`（持久化名 `provisioned`），专用于 PTU 固定成本计提（§8.16）的 `UsageDetail::Service`，使按端点族的统计不再把固定成本计入 chat；这是加法变更，无存量数据（库删除重建）。

**ResourceKind**

`ResourceKind = model_group | mcp_server | mcp_tool | search_tool | vector_store | guardrail | agent | passthrough | container | sandbox_profile`。`resource_budgets`、`budget_accounts`、`spend_rollups` 的 `(resource_kind, resource_id)` 按此枚举，不使用哨兵字符串；MCP 工具调用的 rollup 维度为 `(mcp_tool, mcp_tools.id)`，server 级预算与聚合用 `(mcp_server, id)`（§8.10.16）。可授予资源的外键列见 §6.1 的 `grants`。`container` 与 `mcp_tool` 的资源 id 只用于预算或统计维度，不进入 grants。

**目录字段 → 计量单位映射**

以下映射表在 domain 中实现为单一表并有测试；表外字段计入加载报告的"未识别"计数（§8.8）。后缀规则：`_batches`/`_flex`/`_priority`/`_ultrafast`/`_balanced`/`_decisions` → `service_tier` 价格档；`_above_{N}k_tokens` → 按输入 token 总量的阈值分层；`_above_1hr`/`_above_12hr` → 缓存写入 TTL 档；可组合（如 `cache_creation_input_token_cost_above_12hr_above_272k_tokens_priority`）。组合解析是纯函数 `PriceKey::parse(field) -> (BaseField, Tier, Threshold, Ttl)`。

| 目录字段（基名） | 计量字段 / 单位 | 备注 |
|---|---|---|
| `input_cost_per_token`、`input_cost_per_token_cache_hit` | `input_uncached`；`cache_hit` 为 DeepSeek 等的缓存读价（等价 `cache_read`） | |
| `output_cost_per_token`、`output_cost_per_reasoning_token` | `output_text`、`output_reasoning`（缺 reasoning 价时按 output 价） | |
| `cache_read_input_token_cost`、`explicit_cache_read_input_token_cost` | `cache_read`（explicit 为 Gemini 显式缓存，由请求是否使用 cachedContent 决定） | |
| `cache_creation_input_token_cost`、`…_above_1hr`、`…_above_12hr` | `cache_write_5m`、`cache_write_1h`、`cache_write_12h` | |
| `cache_read_input_audio_token_cost`、`cache_creation_input_audio_token_cost`、`cache_read_input_image_token_cost` | `cache_read_audio`、`cache_write_*`（音频）、`cache_read_image` | 音频缓存写入目前不区分 TTL，按 5m 档 |
| `input_cost_per_audio_token`、`output_cost_per_audio_token` | `audio_in`、`audio_out` | |
| `input_cost_per_image_token`、`output_cost_per_image_token` | `image_in`、`image_out` | |
| `input_cost_per_video_token`、`output_cost_per_video_token` | `video_in`；视频输出 token 由适配器换算为 `VideoOutSeconds` 或按 token 计入 `service` 的专用单位，二者只能声明其一 | 目录中视频输出 token 价只有 6 个条目 |
| `input_cost_per_image`、`output_cost_per_image`、`output_cost_per_image_{512,1024,1536,0.5K,1K,2K,4K}` | `ImageCount{size,quality}`（输入图片计次映射为 `image_in` 计次价，由适配器声明） | 尺寸档位键规范化 |
| `input_cost_per_pixel`、`output_cost_per_pixel` | `ImagePixels` | 像素 = 宽 × 高 × 张数 |
| `input_cost_per_second`、`input_cost_per_audio_per_second` | `AudioInSeconds` | `input_cost_per_second` 在 realtime/transcription 模式下指音频 |
| `output_cost_per_second` | `AudioOutSeconds` 或 `VideoOutSeconds`（按 mode） | |
| `output_cost_per_second_{480p,720p,768p,1080p,2k,4k}`、`output_cost_per_video_per_second` | `VideoOutSeconds{resolution}` | **[设计方决定]**（实现期回写）：`output_cost_per_video_per_second` 是不分分辨率的价格；带分辨率的用量在该分辨率无专门价时回退到它，二者都缺才进入 `price_missing` |
| `input_cost_per_video_per_second`（含 `_above_8s_interval`/`_above_15s_interval`） | `VideoInSeconds`（区间分层） | |
| `input_cost_per_character`、`output_cost_per_character` | `TtsCharacters`（输出字符为少数 provider 的翻译/语音输出，适配器声明） | **实现期回写（Phase 0 Task 17）**：chat 文本按字符计价的条目（Vertex gemma、medlm 等）与 `Usage` 当前无来源的计量（输入图片张数、输出字符/像素、`BrowserOpen`、`AdditionalResult`、输出视频 token）在 Phase 0 一律进入 `price_missing`；由 provider 阶段的 Usage schema 任务补充文本输入/输出字符等计量单位，各适配器填充，列入附录 A 对等矩阵门禁 |
| `input_cost_per_query` | `SearchQueries`（search/vector_store mode）或 `RerankQueries`（rerank mode） | |
| `search_context_cost_per_query{low,medium,high}` | `server_tool_calls{web_search}` 按 `search_context_size` 档 | |
| `google_maps_grounding_cost_per_query` | `server_tool_calls{google_maps}` | |
| `web_search_billing_unit` | 决定 web search 按 query 还是按请求计次 | 计价规则，不是计量字段。**[设计方决定]**（实现期回写）：字段缺省时按 query 计次（计上报的 `server_tool_calls{web_search}` 次数，Anthropic/Bedrock/xAI/OpenAI Responses 均如此）；仅当条目写明 `per_prompt`，或 provider 为 Gemini（含 vertex_ai 上的 Gemini）且字段缺省时按请求计 1 次；OpenAI chat 的“至少计 1 次”由适配器上报，不在 `apply` 中处理 |
| `search_free_requests{count, period, shared_group}` | 免费额度：按 `(credential, shared_group, period_start)` 在 PG 计数（结算事务内更新 `free_quota_counters`，锁顺序见 §8.2），上界不扣减免费额度 | |
| `ocr_cost_per_page`、`annotation_cost_per_page`、`ocr_cost_per_credit` | `OcrPages`、`OcrAnnotationPages`、`OcrCredits` | annotation 缺价时按 page 价（对等 `cost_calculator.py:2590-2667`） |
| `input_cost_per_request` | `requests` | `requests` 是附加费：条目无此价时不计入 `price_missing`（唯一例外，其余非零计量缺价一律进入 `price_missing`） |
| `input_cost_per_text_message` | `TextMessages` | |
| `citation_cost_per_token` | `citation` | |
| `cost_per_second` | `ProvisionedSeconds`（按调用耗时） | Bedrock commitment 型号；chat 模式下同一条目的 `input_cost_per_second` 视为 `cost_per_second` 的另一写法（值必须一致，否则拒绝该条目） |
| `input_dbu_cost_per_token`、`output_dbu_cost_per_token` | `DbuTokensIn/Out`（Databricks） | |
| `code_interpreter_cost_per_session` | `CodeInterpreterSessions` | |
| `file_search_cost_per_1k_calls`、`file_search_cost_per_gb_per_day` | `FileSearchCalls`、`StorageGbDays{file_search}` | 对等 `tool_call_cost_tracking.py:690-745` |
| `vector_store_cost_per_gb_per_day` | `StorageGbDays{vector_store}` | |
| `computer_use_input/output_cost_per_1k_tokens` | `ComputerUseTokensIn/Out` | |
| `guardrail_cost_per_unit{unit → price}` | `GuardrailUnits{unit}` | 按 region 解析（对等 `guardrail_cost.py:68`） |
| `tiered_pricing[{range, …}]` | 按输入 token 总量（chat）或 `max_results`（search）选档 | 区间语义由 mode 决定 |
| `off_peak_pricing{windows, …}` | 价格档选择：按 operation 的 `event_at`（UTC）落入窗口则用 off-peak 价 | 上界按非 off-peak 价（较高者）计算；off-peak 价在价格查找内替换 tier/band 价，计量回退（如 reasoning → output、cache read → input）取同一时段的价 |
| `regional_endpoint_uplift_multiplier`、`regional_processing_uplift_multiplier_{eu,us}` | 金额乘数，由 deployment 的 region 配置决定 `region_class` | |
| （新增，仅价格覆盖）`training_cost_per_token` | `TrainingTokens` | 目录无此字段，fine-tuning 必须配置覆盖价，否则 `price_missing` |

**CostBound 规则（按单位）**

| 单位 | 上界来源 |
|---|---|
| token 类 | §7.2 既有规则（精确计数 → tokenizer → 上下文容量；输出 = 下发的上限 × n） |
| `ImageCount` | 请求 `n` × 所选档单价；`auto` 档取最高档 |
| `ImagePixels` | `n × 宽 × 高`（auto 取模型最大尺寸） |
| `AudioInSeconds` | 容器头时长；否则字节数 ÷ 8 kbps，且 ≤ provider 最大时长 |
| `TtsCharacters` | 请求字符数（精确） |
| `VideoOutSeconds` | 请求 `seconds`；缺省取模型最大时长 |
| `OcrPages`/`OcrAnnotationPages` | 请求 `pages` 数；内联 PDF 解析页数；否则 `max_pages_per_request` |
| `OcrCredits` | 页数上界 × provider 声明的每页最大 credit |
| `SearchQueries`、`RerankQueries` | 请求中的查询数（精确） |
| `RerankSearchUnits` | `ceil(documents / 100)` × 查询数（provider 规则表） |
| `StorageGbDays` | 不预占（`accrue`，§8.18.7.5） |
| `CodeInterpreterSessions` | 1（创建 container 时） |
| `FileSearchCalls` | 请求中 file_search 工具的最大调用次数（`max_tool_calls`，未设置时取 provider 声明的单次响应上限；无法界定时硬预算拒绝） |
| `TrainingTokens` | 训练文件 token 上界 × 最大 epoch |
| `GuardrailUnits` | 被检查文本字符数 ÷ 单位字符数（Bedrock 1000）向上取整 × 检查次数上界 |
| `TextMessages` | 回合窗口内消息数上限（会话配置） |
| `SandboxSeconds`、`SandboxSessions` | 会话创建时按 profile 的 `max_session_seconds` 与 1 个会话预占（§8.23.6） |
| `ProvisionedSeconds` | `total_non_stream` 超时（非流式）；流式不可界定 → 硬预算拒绝 |
| `requests` | 1 |

**实现期回写（P2，D24-a / D24-b）** **[设计方决定]**：

- `BoundUnit` 覆盖 `Usage` 全部 token 字段与全部 `ServiceUnit` 种类，另含 `ServerToolCalls`。
- **共享上限的 token 组（D24-a）**：同组成员共享一个上游上限，整个上限记在"计价后总费用最高"的成员上——对每个候选分配用 `price_upper_bound`（非 off-peak、按请求的服务档与输入总量决定的 prompt 价格带）计价，取最高者，平局取组内第一个成员，参与分配的成员无价格则整组 `Unboundable`。输出组 = text + reasoning（请求允许该模态时再加 audio / image 输出 token）共享 `output_cap × n`；输入组 = uncached + cache_write 共享 `input_tokens`；cache_read 只会降低费用，按 0 界定。
- **暂无规则的单位**：`AudioIn`、`ImageIn`、`VideoIn`、`Citation`、`AudioOutSeconds`、`VideoInSeconds`、`ComputerUseTokensIn/Out`、`DbuTokensIn/Out` 返回 `Unboundable { reason: "no_rule" }`，由 P3/P5 适配器补规则；调用方必须为请求携带的其余模态逐一调用 `unit_upper_bound`，否则它们不进入上界。
- **server tool（D24-b，fail-closed）**：按目录行的 `web_search_billing_unit` 决定——按 prompt 计价的行，每个声明的工具记 1 次；按 query 计价的行取请求的 `server_tool_max_calls`，缺失则 `Unboundable { reason: "missing_input" }`（硬预算下拒绝）。调用方在 `price_upper_bound` 前把次数写入每个声明工具的 `usage.server_tool_calls`。`file_search` 是服务单位，沿用 `FileSearchCalls` 规则。
- `Auto` 图片档在入口全部基础档在线单价（分档与扁平 `output_cost_per_image`）中取最高；`Unboundable.unit` 对 price_missing 使用每个 InputUnit / OutputUnit / Feature 变体的静态标签。

### 6.5 领域错误

`DomainError`（领域规则错误）：`Unauthenticated`、`Forbidden`、`BudgetExceeded{scope}`、`RateLimited{scope, retry_after}`、`ModelNotFound`、`ModelNotAllowed`、`ContextWindowExceeded`、`ContentPolicy`、`InvalidRequest`、`EndUserCapacityExceeded`、`PreviousResponseNotCompleted`、`PinnedTargetUnavailable`、`SecretAlreadyIssued`、`CascadeConflict`、`IdempotencyMismatch`。

`AppError`（app 层，包含 `DomainError` 与基础设施类错误）另有：`PersistenceUnavailable`、`Upstream(UpstreamError)`、`PayloadTooLarge`、`NotFound`（Responses 等不泄漏存在性的资源统一使用）。

全量对等新增：`LicenseRequired{feature_id}`（403，§8.17.5）、`GuardrailBlocked{…}`（默认 400，形态与字段见 §8.20.6）、`GuardrailUnavailable`（503，§8.20.4）、`UnsupportedMediaType`、`ResourceNotReady`、`JobNotCancellable`、`BackgroundRequiresStore`、`SessionLimitReached`、`Unboundable`（§8.18.2，映射见下表）、`McpError`（按 MCP JSON-RPC 错误码返回，§8.10.8）。这些错误同样进入下表的协议映射。

`api-http` 按调用协议映射（domain 不感知 HTTP）：

| 错误 | HTTP | OpenAI `error.type` | Anthropic `error.type` |
|---|---|---|---|
| Unauthenticated | 401 | `authentication_error` | `authentication_error` |
| Forbidden / ModelNotAllowed | 403 | `permission_error` | `permission_error` |
| EndUserCapacityExceeded | 403 | `permission_error`（code `end_user_capacity_exceeded`） | `permission_error` |
| ModelNotFound / NotFound | 404 | `not_found_error` | `not_found_error` |
| PinnedTargetUnavailable / SecretAlreadyIssued / CascadeConflict / ResourceNotReady / JobNotCancellable | 409 | `conflict`（code 区分：`resource_not_ready`、`job_not_cancellable` 等） | `invalid_request_error` |
| BudgetExceeded / Unboundable | 402 | `insufficient_quota`，code 区分两种原因：`BudgetExceeded` 为 `budget_exceeded`（预算不足），`Unboundable` 为 `cost_unbounded`（硬预算作用域下费用无法界定，失败关闭，§17；**实现期回写（P3，E-T10-1 ③、E-T24-1）**：原 §8.2 失败类别中 `unboundable` 的 400 作废，一律 402） | `billing_error` |
| LicenseRequired | 403 | `permission_error`（code `license_required`，带 feature_id） | `permission_error` |
| UnsupportedMediaType | 415 | `invalid_request_error`（code `unsupported_file_type`） | `invalid_request_error` |
| GuardrailUnavailable | 503 | `server_error`（code `guardrail_unavailable`） | `api_error` |
| PayloadTooLarge | 413 | `invalid_request_error` | `request_too_large` |
| IdempotencyMismatch | 422 | `invalid_request_error` | `invalid_request_error` |
| InvalidRequest / ContextWindowExceeded / PreviousResponseNotCompleted / BackgroundRequiresStore | 400 | `invalid_request_error`（code 区分，如 `background_requires_store`） | `invalid_request_error` |
| RateLimited | 429 | `rate_limit_error`，code 为 `rate_limited`，限额配置为 0 时为 `limit_is_zero`（**实现期回写（P3，E-T24-1）**：附录 A.3.3.1 原文的 `rate_limit_exceeded` 是旧 Python 实现体内的状态字符串，本系统以 `rate_limited` 为准） | `rate_limit_error` |
| PersistenceUnavailable | 503 | `server_error` | `api_error` |
| Bridge（桥接转换遇到畸形输入，`AppError::Bridge`） | 400 | `invalid_request_error`（code 取参数名） | `invalid_request_error` |
| BridgeUnavailable（所有可用候选都因目标协议无直接桥接而被排除，`AppError::BridgeUnavailable`，实现期回写 P3，E-T24-1） | 501 | `server_error`（code `bridge_unavailable`，条件是永久的，501 不带 `Retry-After`） | `api_error` |
| Upstream | 按类别映射，保留上游状态码中可安全暴露的部分 | — | — |

**实现期回写（P3，计划 D10、P-22、P-26、E-T21-1、E-T24-1）** **[设计方决定]**：状态码与 code 只由 `api_http::error::status_and_code(&AppError)` 一个函数给出。`AdmissionFailure::code()` 是准入类错误码的唯一来源：429 `rate_limited`、`limit_is_zero`，402 `budget_exceeded`、`cost_unbounded`，403 `blocked`、`expired`、`model_not_allowed`、`forbidden`、`end_user_capacity_exceeded`、`end_user_auto_create_disabled`，400 `tag_not_allowed`、`request_exceeds_ptu_share`，503 类（`billing_backlog_exceeded`、`deployment_contract_paused`、`concurrency_unavailable`、`ratelimit_unavailable`、`persistence_unavailable`、`not_ready`、`lease_lost`），`InvalidPlan` 为调用方缺陷，映射 500 并记 ERROR `invalid_plan`。认证类：`LicenseRequired` 403 `license_required`（带 `feature_id`），`Unavailable` 503 `auth_unavailable`，`CsrfFailed` 403 `csrf_failed`。`Upstream` 按类别：`RateLimited` 429，`Auth` 与 `PaymentRequired` 502（平台凭证问题，不让客户端误以为自己的 key 无效），`NotFound` 404，`BadRequest`、`ContextWindow`、`ContentPolicy` 400，`Timeout` 504，`Overloaded` 503（Anthropic 为 `overloaded_error`），`Server`、`Connection` 502，OpenAI 的 `code` 为 `upstream_<class>`，`context_window_exceeded` 与 `content_policy_violation` 沿用 OpenAI 惯用 code。429 与 503 写 `Retry-After`（整数秒，向上取整）与 `retry-after-ms`，429 另写 `rate_limit_type` 与 `reset_at` 响应头，`x-ratelimit-*` 取最紧作用域，`limit_is_zero` 不写 `Retry-After` 与 `x-ratelimit-reset-*`；全组不可用且没有恢复时间时不写 `Retry-After`。插件拒绝的 code 限长 64、message 限长 512 并去控制字符，与保留 code 相同时改为 `plugin_rejected`；`uncertain` 积压对外用通用文案，细节只进日志。

`SessionLimitReached` 在 WebSocket 内以 `error` 事件（code `session_limit_reached`）返回后以 close 1008 关闭；`GuardrailBlocked` 的 HTTP 形态与 `ContentFilter` 形态见 §8.20.6。映射表是 api-http 的单一实现，契约测试（§11）用官方 SDK 验证错误能被正确解析。

### 6.6 状态机

每类状态在 domain 中定义为 enum，合法迁移由纯函数 `transition(from, event) -> Result<to, InvalidTransition>` 判定，测试覆盖完整迁移表。

| 对象 | 状态 | 合法迁移 |
|---|---|---|
| `ApiKey` | `active`、`pending_claim`、`rotating`、`expired`、`revoked`、`blocked` | pending_claim -> active（claim）或 expired/revoked（未领取到期或取消）。active -> rotating（rotate），rotating -> expired（宽限期到）。active/rotating/blocked -> revoked，active <-> blocked，active -> expired。**[设计方决定]**（Phase 0 终审回写）：rotating 收到 block（owner 禁用或管理员封禁）直接 -> revoked——前任 key 已被继任 key 取代，无需恢复语义，且不得在宽限期内继续认证。expired、revoked 为终态，pending_claim 从不参与认证 |
| `Deployment` 管理态 | `enabled`、`disabled` | 管理员切换 |
| `Deployment` 健康态 | `healthy`、`cooling_down`、`probing` | 见 §8.3 |
| 请求（Call 形态） | `accepted`→`admitted`→`dispatched`→`streaming`→`completed`；任一阶段可→`rejected`（准入前）、`failed`、`client_cancelled`、`aborted_by_plugin` | 终态之后不可迁移；附属 operation 不改变请求状态 |
| `billing_operations` | `reserved`、`dispatched`、`async_pending`、`uncertain`、`settled`、`cancelled` | 完整迁移表见 §8.7.1 |
| `RealtimeSession` / `WsResponsesSession` | `connecting`、`open`、`closing`、`closed` | connecting → open（认证、准入、上游连接成功）或 closed（失败，不建 operation）。open → closing（客户端断开、上游断开、时长/idle/回合上限、准入 N+1 失败、SIGTERM）。closing → closed（上游已关闭且全部窗口已结算或已交给恢复任务）。closed 为终态 |
| `SessionTurn`（每个回合窗口一行内存状态，持久化部分即其 operation） | `armed`、`active`、`settling`、`settled` | armed → active（观测到 `response.created` 或转写开始）；armed/active → settling（`response.done`、转写完成、窗口到期、会话关闭）；settling → settled（结算提交）。armed 在会话关闭时直接 settling（按 8.18.5.4 Z 或 A） |
| `AsyncJob` | `submitting`、`running`、`cancelling`、`finalizing`、`finished`、`failed_to_submit`、`timed_out`、`lost` | 见 8.18.6.2；`finished`、`failed_to_submit` 为终态；`timed_out`、`lost` 可经 `submit_evidence` → finished |
| `ManagedResource` | `creating`、`active`、`deleting`、`deleted`、`orphaned` | 见 8.18.7.2；deleted 为终态 |
| `ManagedResourceBinding` | `creating`、`active`、`deleting`、`deleted`、`failed` | creating → active/failed；active → deleting → deleted；deleting 失败保持 deleting（attempts+1）；failed、deleted 为终态 |
| 授权状态（§8.17.10） | `community`、`pending`、`valid`、`expiring`、`grace`、`over_limit_grace`、`lapsed` | 见 §8.17.10 的状态机 |
| `McpSession`（§8.10.5） | `active`、`terminated` | 管理员终止后保留墓碑至空闲超时 |
| `Response`（§8.15） | `queued`、`in_progress`、`completed`、`failed`、`incomplete`、`cancelled`、`deleted`、`expired` | **非 background**：in_progress 仍是派生状态（无行），→ completed/failed/incomplete。**background**：queued（行已插入）→ in_progress（首个内容事件）→ completed/failed/incomplete/cancelled；queued → cancelled/failed（取消或执行者丢失）。四个生成终态（completed、failed、incomplete、cancelled）均可 → deleted/expired；只有 completed 可续接；cancelled 可 GET（含部分 output） |
| `PluginOutcome`（§8.6） | `Continue`、`Modify`、`Reject{status, message}` | 插件自身故障走 `PluginError`（不再有 `Error` 变体）。`PluginError` 与超时都按插件的 `failure_mode` 折算：`fail_open`→Continue，`fail_closed`→Reject |
| `ApiKey.block_reasons` | 集合：`admin`、`owner_disabled` | blocked 当且仅当集合非空。禁用 User 只加入 `owner_disabled`，恢复 User 只移除它；管理员单独封禁的 `admin` 原因不受影响。blocked 的 key 到期时 -> expired |

UsageEvent 的计费依据由 §8.7.1 的结算依据矩阵决定：`rejected`（准入前拒绝）不产生上游调用、不计费；其余结果按矩阵分类结算，只有矩阵判为 `Unknown` 的才进入 uncertain。

## 7. Provider 层

### 7.1 协议族 + 显式桥接 **[设计方决定]**

不采用"所有请求先转成 OpenAI chat 再转出"的 hub 模型（旧 LiteLLM 的做法，信息有损）。采用：

- `litellm-protocol` 为每个协议族定义强类型：`chat`、`messages`、`responses`、`embeddings`（来源：移植 `llms-types`，补 embeddings），未知字段保留在 `extra` 以便透传。
- 每个 provider 适配器**原生实现**它真正支持的协议族。
- 协议不匹配时走 `app::bridge` 中的**显式桥接器**，桥接器声明自己有损的字段，有损转换写入 trace attribute。`previous_response_id` 的历史展开在 §4.2 第 2 步完成（与协议无关），桥接器拿到的已是完整 input。
- **桥接矩阵**（源协议 = 客户端调用的端点，目标协议 = deployment 原生支持的协议）覆盖 chat、messages、responses、text_completion、generateContent、interactions、a2a 七个对话类协议，共 18 个桥接器；矩阵、目标选择规则与逐桥接器的有损字段表见 §7.5（唯一权威表）。以下规则适用于全部桥接器：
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
// MessagesProvider / ResponsesProvider / EmbeddingsProvider 同形；其他端点族的 port 与 ProviderPorts 见 §8.18.1

pub enum Outcome<R, C> {
    Complete(R, Usage),
    Stream(BoxStream<'static, Result<StreamItem<C>, UpstreamError>>), // 末尾产出 StreamItem::Usage
}

pub struct Call<'a, Req> {
    pub request: Req,
    pub deployment: &'a Deployment,
    pub credentials: &'a ResolvedCredentials,
    pub timeouts: Timeouts,        // connect / ttft / idle / total_non_stream（单次 attempt），§8.3
    pub request_budget: Instant,   // 整个请求的累计 ttft 预算截止点，重试与 fallback 共享
    pub cancel: CancellationToken,
    pub span: &'a tracing::Span,
}

pub trait CostBoundProvider: Provider {
    /// 硬预算准入的费用上界（§8.2）。规则随 price_version 版本化（§8.8）。
    fn bound(&self, deployment: &Deployment, request: &FrozenRequest, price: &PriceVersion)
        -> Result<UpperBound, Unboundable>;
}
```

- `UpstreamError { class, status: Option<u16>, provider_code: Option<String>, retry_after }`：类别（`RateLimited`、`Auth`、`PaymentRequired`、`NotFound`、`Timeout`、`ContextWindow`、`ContentPolicy`、`BadRequest`、`Server`、`Overloaded`、`Connection`）供 router 决策重试/fallback，原始 `status` 供 cooldown 规则使用（§8.3 按状态码判定），二者都保留，避免信息丢失。
- **费用上界来源**：`CostBoundProvider` 由每个适配器实现。输入上界优先使用 provider 的精确计数（anthropic、bedrock、vertex_ai 的 count_tokens，免费），其次使用公开 tokenizer，再次使用已验证的上下文容量；输出上界为实际下发给上游的 `max_tokens × n`；图片、工具等独立计费单元分别界定。上界规则表随 `catalog_versions` 一起版本化。使用 count_tokens 时多出的一次上游 RTT 计入 §10。
- **`n > 1`**：目标 provider 不支持 `n` 时（如 Anthropic），`n` 参数**不允许** `drop`，一律 400；桥接器不得静默返回 1 个 choice。
- `CountTokensProvider`：anthropic、bedrock（CountTokens API）、vertex_ai（countTokens）原生实现；其余 provider 不实现，由 app 用 `Tokenizer` 估算并在响应头标注 `x-litellm-token-count: estimated`。**实现期回写（P3，计划 D33、E-T10-1 ①⑤、E-T23-1）** **[设计方决定]**：countTokens 免费只对 anthropic、bedrock、vertex_ai 成立（依据与核对日期见 §7.3.8 矩阵），且 Anthropic 与 Vertex 对多模态输入的计数是估算，不能直接当硬上界，因此输入上界取自这类"估算类"计数时加默认 10% 的安全余量（`[cost_bound] estimate_margin_permille`，默认 100，范围 0 至 1000，全部上界实现统一调用 `domain::cost::bound::apply_estimate_margin`，向上取整），真实用量超出上界时账本照实结算（R8），余量只影响预占量。openai（`/v1/responses/input_tokens`）、gemini（countTokens）、xai（`/v1/tokenize-text`）有计数端点，但免费性文档未写，暂不作为 `count_tokens_native`。`/v1/messages/count_tokens` 取组内首个原生 deployment，不做健康、cooldown 与亲和选择，失败即返回，不经重试与 fallback（D33），平台凭证的原生计数只占 rpm，不计 tpm、并发与预算，不建 operation。非原生时 tokenizer 名经 `Capabilities.tokenizer` 暴露，映射表在 `infra-providers-core::params`，响应带 `x-litellm-token-count: estimated`。
- `EmbeddingsProvider` 声明 `max_batch`（如 Cohere 96、Vertex 250、Bedrock Titan 1）、支持的 `encoding_format` 与 `dimensions`。app 层统一拆分超限批次、并发调用、按原顺序合并结果并求和 usage；任一子批失败则整次请求失败，不返回残缺结果（已成功子批的费用照常结算）。`base64`/`float` 的互转由 app 完成。**实现期回写（P3，计划 D32、D45、E-T23-1、E-T26-3）** **[设计方决定]**：各子批是同一请求的 fan-out part（`adr_021`），主调用准入事务一次建立全部 part，每个 part 独立 key，各自一次 admit、dispatch、结算，根 operation（part 0）为零费用 `NotInvoked` 事件（按 part 统计的消费方须过滤 part 0）；fan-out 不参与对冲（`fastest_response`）；部分成功后不重试、不 fallback，已成功 part 的用量照常计费。批大小取组内各 deployment `max_batch` 的最小值（embeddings 按 token 计费，多调用只增加延迟与 rpm），deployment 级可经 `DeploymentParams.embeddings_max_batch` 收窄（只能小于等于适配器 `Capabilities.max_batch`，§7.4.7，D45）。合并时要求每个 part 返回的 `index` 恰为 `0..len` 的一个排列，乱序、重复或缺项按 malformed 处理，用量照计，不重试。单次请求的输入条数不超过 `[inference] embeddings_max_inputs`（默认 2048，范围 1 至 8192），part 并发由 `[inference] part_concurrency`（默认 8，范围 1 至 64）限制，因此**单请求的上游并发上限 = 其持有的并发许可数 × `part_concurrency`**。mock 对 N 条输入返回 N 个零向量。
- 每个适配器声明各协议的 **usage 来源**：上游可报告（`upstream`），或需估算（`estimated`，如不支持 `stream_options` 的 openai_compat 上游）；结果写入 `Usage.usage_source`。
- 适配器只做协议转换与上游通信；不做计费、限流、路由（这些在 app 层）。
- 移除官方 `host`/`CallMachine`/`coroutine` 模型，改为直接 `async` + `Stream`（ADR-001）。
- **实现期回写（P3，计划 D42、D33、D46、E-T5、P-4、P-6）** **[设计方决定]**：provider 端口方法返回 `BoxFuture`（对象安全），因为 `ProviderRegistry` 要按 `ProviderId` 动态分派，不引入 `async_trait` 宏，上面的 `#[async_trait]` 只表达同一意图；`Provider::capabilities(&DeploymentView)` 返回 `Capabilities { native: ProtocolSet, params: ParamMatrix, usage_source, max_batch, tokenizer: Option<&'static str>, count_tokens_native, assistant_prefill }`，`Call` 持有 `&DeploymentView`（适配器所需的只读视图，由 `app` 从快照构造）、`ResolvedCredentials`、`attempt_index` 与 `session_id`。`Capabilities.tokenizer` 是 provider 到公开 tokenizer 名的映射，由适配器填写（映射表在 `infra-providers-core::params`），app 只读 `Capabilities`、从不依赖 infra-providers-core（P-6）。`Capabilities.assistant_prefill` 表示适配器能为其服务的协议编码"assistant 预填"，从而在流于提交点后被切断时可在该 deployment 上续写（§8.3 提交点后续写，D46）；模型是否接受预填另看目录的 `supports_assistant_prefill`，两者都为真才算可作续写目标。

**`Capabilities` 与 `Provider::proven_zero_statuses`**：适配器还声明提交点前"可证明零计费"的 HTTP 状态集（§8.7.1 `ProvenZero`），集合外的状态不能证明零（E-T21-1 M1、E-T10-1 ②）。

### 7.3 Provider 覆盖策略

#### 7.3.1 盘点口径

provider 名单取四个来源的并集，逐个读代码确认，不以 JSON 声明为准：

| 来源 | 条目数 | 说明 |
|---|---|---|
| `provider_endpoints_support.json` 的 `providers` | 208 | 端点标志为文档用途，存在系统性偏差（见 7.3.3） |
| `litellm/llms/openai_like/providers.json` | 41 | 纯配置 OpenAI 兼容 provider，由 `JSONProviderRegistry`（`litellm/llms/openai_like/json_loader.py`）加载 |
| `LlmProviders` 枚举（`litellm/types/utils.py`） | 187 | 另有 `SearchProviders`（22）、`SandboxProviders`（2）枚举，成员已包含在目录或 JSON 中 |
| `litellm/llms/` 子目录 | 164 | 含基类、HTTP 客户端、harness 等非 provider 目录 |
| **并集** | **232 个名称** | 其中 **215 个是 provider**，**17 个不是 provider**（7.3.7） |

端点的判定依据，按优先级：

1. `ProviderConfigManager`（`litellm/utils.py:9505` 起）中各 `get_provider_*_config` 方法实际返回配置的 provider（chat、embedding、rerank、messages、responses、audio_transcription、text_to_speech、image_generation、image_edit、image_variation、video、files、batches、vector_stores、realtime、container、skills、evals、decisions、extraction、passthrough、search、sandbox、generateContent、model_info 共 30 个方法）。
2. `litellm/main.py`、`litellm/images/main.py` 中按 `custom_llm_provider` 的直接分派。
3. provider 目录下的端点子目录（`chat/`、`embed/`、`rerank/`、`ocr/` 等）。
4. 官方 Rust crate `litellm-rust/crates/llms/src/`：旧系统的 OCR（aws_textract、azure_ai、cohere、mistral、reducto、vertex_ai）与部分 messages/responses 已由 `litellm/rust_bridge` 调用该 crate 实现（`litellm/ocr/dispatch.py`），Python 侧没有对应实现。

#### 7.3.2 家族与判定规则 **[设计方决定]**

| 家族 | 判定规则（按代码） | 数量 | 实现方式 |
|---|---|---|---|
| OpenAI 兼容·纯配置 | 线协议是 OpenAI 形；旧代码中的全部差异都能用 §7.4 的 spec 字段表达（基址、鉴权头、参数支持表、改名、钳制、内容扁平化、cache_control 剥离、强制 `store=false`、静态头、模型级端点） | 68 | 只写 TOML spec，编译期内嵌 |
| OpenAI 兼容·有差异 | 线协议是 OpenAI 形，但旧代码覆盖了 `transform_request`/`transform_response`/流解析/鉴权流程/URL 计算中任一项，且无法用 spec 字段表达 | 50 | spec + 一个 `CompatQuirks` 钩子模块（§7.4.4） |
| 原生协议 | 线协议不是 OpenAI 形（Anthropic、Gemini、Cohere v2、Ollama 原生、Replicate 预测、SAP 编排等），或是 OpenAI 协议本身（openai 作为参考实现） | 20 | 完整协议适配器 |
| 云鉴权 | 需要 SigV4、GCP OAuth、Azure AD、OCI 请求签名、IBM IAM 令牌交换、GDCH 服务账号中任一种 | 18 | 适配器 + `infra-cloud-auth` 凭证链 |
| 媒体与工具类 | 主要端点不是对话类：图像、音频、视频、OCR、embedding/rerank 专用、search、vector store、decisions、sandbox、A2A/agent、仅透传 | 59 | 按端点类型的 port（§8.18）；A2A/agent 类（含 langgraph、langflow、microsoft_365_copilot 等非 OpenAI 线协议的 agent 平台）归此族 |
| 合计 | | **215** | |

- 一个 provider 只归一个家族，按其**主端点**归属；它的其他端点由同一 crate 内对应的 port 实现。例如 `mistral` 归"有差异"，其 OCR 由同 crate 的 OCR port 实现；`aiml` 归媒体，其 chat 仍由 compat spec 描述。
- 家族归属变化（例如某个纯配置 provider 新增必须写代码的差异）只改该行的家族与实现，不新建平行适配器。
- crate 分布：infra-providers-compat 118、media 21、search 18、native 17、aws 11、agents 7、openai 6、google 5、vector 5、azure-ai 3、anthropic 2，另有 e2b、opensandbox 2 个 sandbox 后端位于 sandbox-runner（§8.10.13，网关不持有其凭证）。完整逐行分配见附录 A.1（重新生成）。附录 A.1 是 provider 清单的唯一权威表，本节不再重复逐行内容。

#### 7.3.3 provider 原生端点与网关桥接的区分

JSON 的端点标志不能直接作为 provider 能力：

1. **网关桥接标志**：JSON `endpoints` 段中 `a2a`、`messages`、`generateContent`、`interactions`、`responses`、`text_completion` 六项带 `bridges_to_chat_completion: true`。凡是 `chat_completions` 为 true 的 provider，这六项基本都被一并置 true（208 个中 94 个七项同时为 true），表示"网关可以把这些协议桥接到该 provider 的 chat"，不是 provider 原生支持。附录 A.1 的"原生端点"列只列代码中真实存在的 provider 侧实现，桥接可达性由 §7.5 的矩阵统一推导，不在每个 provider 上重复验收。
2. **JSON 漏标**：约 60 个 provider 的 JSON 端点全为 false（例如 `langgraph`、`typesafe`、`nace`、`langflow`），代码中却有实现；`brave`、`fastcrw`、`searchapi` 有 search 实现但 JSON 未标。
3. **JSON 多标**：`cloudflare` 标 audio_transcriptions，`meta` 标 image_generations/image_edits/audio_transcriptions，`fireworks_ai` 标 image_generations/audio_transcriptions，均无专门实现。
4. **旧系统的隐式通用转发**：`openai_compatible_providers`（`litellm/constants.py`）中的任意 provider，在 images（`litellm/images/main.py:560`）、speech（`litellm/main.py:8986`）、transcription（`litellm/main.py:8662`，`OPENAI_AUDIO_TRANSCRIPTION_PROVIDERS`）、embeddings（`litellm/main.py:6540`）上都会被当作 OpenAI 形上游直接转发，不论上游是否真的支持。新系统不保留这种隐式放行 **[设计方决定]**：spec 必须显式声明端点（§7.4.2 `[protocols]`）；对 spec 未声明而管理员确认上游支持的端点，在 deployment 上声明 `extra_endpoints`，并且必须同时具备该端点计费单元的价格（目录或覆盖价），否则配置写入被拒绝。这样做的能力覆盖不小于旧系统，且不会把未定价的端点送进计费路径。**实现期回写（P5 Task 11，E-P5T11-2）**：校验是 `domain::router::policy::check_extra_endpoints(params, priced)`，第一个无价的端点返回 `PolicyError::ExtraEndpointUnpriced(family)`；写入 API（P10）调用它，`priced` 由目录与覆盖价给出。它不替代地址检查，组织私有 deployment 的内部地址仍由 `Endpoint::validate` 与连接期 `UrlPolicy` 拒绝。

#### 7.3.4 变体与别名

旧系统用不同 provider 名表达同一上游的不同路由（`cohere_chat`、`ai21_chat`、`ollama_chat`、`sagemaker_chat`、`sagemaker_nova`、`anthropic_text`、`azure_text`、`watsonx_text`、`text-completion-openai`、`text-completion-codestral`、`text-completion-inception`、`vertex_ai_beta`、`databricks_agent`、`qwencloud`、`qwen_ai_platform`），以及同一上游的两个登记名（`nanogpt`/`nano-gpt`、`venice`/`veniceai`），另有传输层变体 `aiohttp_openai`、通用别名 `custom_openai`。

**[设计方决定]** 新系统中 `ProviderId` 只对应一个适配器，变体表达为 deployment 的 `protocol` 字段（选择该适配器的哪个原生协议）或适配器内的 `variant` 枚举；别名只存在于 provider 别名表（用于管理 API 输入与 `/v1/models` 展示），不产生第二个适配器。附录 A.1 仍为每个变体保留一行，验收内容是"该变体的路由在父适配器中可用"。**实现期回写（P5 Task 13，E-P5T13-1）**：别名表是 `app::providers::aliases::AliasTable`，由各适配器声明的 `Declared { provider, aliases, variants }` 构建（`from_adapters`），别名与任一 provider id 相同或被两个适配器同时声明时拒绝；`variants` 把变体名映射到父适配器的原生 `Protocol`，查询用 `AliasTable::target`。`ProviderRegistry::with_aliases` 接收表的 `providers()` 并拒绝与 id 相同的别名或指向未注册 provider 的别名，`ProviderRegistry::resolve` 先按 id 再按别名取父适配器的端口，别名从不产生注册项。内置 spec 目前没有声明任何别名（`alias_rows_resolve_through_the_alias_table` 随第一个别名行出现时加入台账测试，现在写出来只会是空转断言）。

#### 7.3.5 非常规鉴权的凭证类型扩展 **[设计方决定]**

§8.13 的 `credential_kind` 目前只有 `api_key`、`aws`、`gcp_service_account`、`azure_client_secret`、`azure_api_key`。代码核实后，以下 provider 需要额外类型才能对等：

| 新增 `credential_kind` | provider | 依据 | 设计 |
|---|---|---|---|
| `oauth_device` | chatgpt、github_copilot、xai（OAuth 模式） | `chatgpt/authenticator.py`、`github_copilot/authenticator.py`、`xai/oauth.py` | 管理员在管理 API 发起 device flow，网关保存 refresh token（信封加密），由 §8.16 任务刷新 access token。旧系统的 per-user 订阅连接（`github_copilot/per_user_auth.py`）改为"用户自有凭证"：组织私有 credential，`owner_user_id` 非空时只有该用户的 key 能路由到引用它的 deployment |
| `oauth_client_credentials` | sap、gigachat、databricks（M2M）、microsoft_365_copilot（Graph） | `sap/credentials.py`、`gigachat/authenticator.py`、`databricks/common_utils.py` | token endpoint、client id/secret、scope；令牌缓存与提前刷新复用 `infra-cloud-auth` 的缓存框架 |
| `ibm_iam` | watsonx、watsonx_text | `watsonx/common_utils.py`（`iam.cloud.ibm.com/identity/token`） | API key 换 Bearer |
| `oci_api_key` | oci | `oci/chat/transformation.py` 的 `sign_request` | tenancy/user/fingerprint/私钥；按 OCI 规范对请求签名 |
| `gdch_service_account` | gdc | `gdc/chat/transformation.py` | 服务账号 JSON + audience |
| `workload_identity` | anthropic、openai（federation） | `AnthropicFederationConnection`、`OpenAIFederationConnection`（`litellm/types/litellm_params.py`） | 只允许 platform_admin 在全局凭证中使用，与 §8.13 对宿主身份的限制一致 |

- **实现期回写（P5 Task 14、15，E-P5T14-1 至 E-P5T14-4）**：① `infra-cloud-auth::token_http::TokenEgress` 是 OAuth 类令牌请求的唯一出口：端点必须 `https`，只有当调用方的 `UrlPolicy` 列出了私网段（运维声明该路径可信）时才接受 `http`，地址检查在发送前与连接时各做一次，组织凭证用 `Egress::Direct` 与 `public_only`。错误只给类别（状态码、超时、被策略拒绝），不含 URL、请求体与响应体。② `ClientCredentialsAuth` 把 client id 与 secret 放在表单体；`DatabricksM2mAuth` 的端点固定为凭证 `host` 的 `/oidc/v1/token`，用 HTTP Basic 与 `scope=all-apis`；`IbmIamAuth` 的端点是常量 `https://iam.cloud.ibm.com/identity/token`，凭证载荷里的 `iam_endpoint` 不被读取。令牌只在进程内 `TokenCache`（单飞、提前刷新、失败时在未过期期内继续服务缓存）。表单体与 Basic 两种客户端认证方式哪家接受哪种只有真实服务能证实，登记 live。③ `GdchAuth` 用 ES256 签 JWT，exp 为 iat 加 3600 秒，向服务账号文件的 `token_uri`（经 `UrlPolicy`）做 RFC 8693 交换。服务账号文件的 `ca_cert_path` 未使用（出站客户端只信任平台根证书），私有 CA 的 GDCH 会连接失败而不是退到不安全连接。EC 签名走 `p256`，其依赖 `crypto-bigint 0.5.5` 受 RUSTSEC-2026-0387（常数时间问题）影响，`deny.toml` 的原因文字已记录这一处唯一的 EC 签名路径。④ `workload_identity` 的令牌交换未实现：`WorkloadIdentityPayload { provider, audience, token_file }` 不含联合交换所需的字段（Anthropic 的 federation rule id、organization id、service account id，OpenAI 的 identity provider id、service account id），见 Task 14 报告的裁定请求。⑤ `ports::provider::OciSigner` 与 `ResolvedCredentials::OciSignature`：OCI 签名对 `(request-target)`、`date`、`host` 签名，POST、PUT、PATCH 另签 `x-content-sha256`、`content-length`、`content-type`，缺省的 `date`、`host`、`content-type` 由签名器补上，已有的头按原值签名。私钥只接受无口令的 PKCS#8 或 PKCS#1 RSA PEM。
- **实现期回写（P5 Task 16，E-P5T16-1 至 E-P5T16-4，对应 ① 至 ④；E-P5T16-5 见 §8.9）**：① device flow 是 `infra-cloud-auth::device_flow::DeviceFlow::{start, poll, await_grant}`：轮询间隔取 provider 给的值并夹在 1 至 60 秒（缺省 5 秒），`slow_down` 加 5 秒并封顶 60 秒，设备码有效期缺省 900 秒、上限 1800 秒，`user_code` 与 `device_code` 的 `Debug` 不输出，`verification_uri` 经 `UrlPolicy`，错误只给类别。授权结果是 refresh token，provider 不发 refresh token 时是 access token。管理 API 发起 device flow 仍归 P10。② 令牌存放：refresh token 只存在 `credentials` 密文里，access token（含 Copilot 令牌）存 Redis，键为 `KeySpace::scoped("oauth", "credential", <credential_id>, [<version>])`，值用该凭证的 DEK 加密，AAD 为 `oauth_token:<credential_id>:<version>`，TTL 为剩余寿命减 300 秒刷新窗口（寿命不足 600 秒时取一半）。键含凭证 `version`，轮换后旧键自然不可达。调用路径只经 `OauthTokenVault::load` 读 Redis，读不到返回 `OauthTokenError::NotStored`，不在请求线程内刷新、不访问 provider。把 `load` 接到 `Provider::credentials_for` 与 `TokenSources` 注册随各家族批（Task 18 起）。③ 刷新：`app::jobs::OauthRefreshJob`（`Schedule::Every(60s)`，`admin_only`，选主）是 refresh token 的唯一使用者。每次交换前先 `ensure_leader` 做 `leader_epoch` 围栏，围栏失败则不使用 refresh token。provider 轮换出新 refresh token 时，先以 `version + 1` 在围栏事务里写入新密文（要求当前活动 KEK，条件含 `NOT reauth_required` 与期望版本），成功后才存放对应的 access token；写入失败时新 token 留在内存，下一轮最先重试，期间该凭证不再被交换。写入遇到版本冲突（已被他人替换）只记警告并放弃。`invalid_grant`（Copilot 流程为 GitHub 返回 401、403、404）把凭证置 `reauth_required = true` 并删除已存的 access token，调用失败关闭，凭证不进入下一轮 `refreshable`，直到管理员以新密文替换（替换时清除该标志并使 `version` 加一）。GitHub Copilot 凭证按 `allowed_provider = "github_copilot"` 选 GitHub 令牌换 Copilot 令牌的流程，该流程不轮换。refresh token 必须是内联值才能被轮换。④ `owner_user_id` 过滤：`router::candidates::credential_owner_allows` 在候选构造、mock 应答选取、`group_deployments` 与 `origin_provider` 四处共用，凭证带 `owner_user_id` 时只有 `principal.user` 等于该用户的 key 才能路由，缺失 owner 的凭证对所有 key 开放，不存在回退到其他 owner 凭证的路径。**实现期回写（E-P5T16-6，用户裁定）**：deployment 引用的凭证行不在其作用域（全局或 owner org）的快照里时，`credential_owner_allows` 失败关闭，该 deployment 对所有 key 都不可路由，不再按"无 owner"放行。配置 `[oauth] refresh`（缺省 true）与 `copilot_token_url`（缺省 GitHub.com），令牌请求走 `TokenEgress` 与全局 URL 策略，`Egress::Direct`。live 用例 `e2e::p5_device_live::{chatgpt, github_copilot, xai_oauth}` 需要人工在浏览器确认，按 E-LIVE-1 skip 并登记。

#### 7.3.6 不适用部分

| 项 | 理由 |
|---|---|
| `vllm` 的进程内推理（`litellm/llms/vllm/completion/handler.py:29` 导入 `vllm` Python 库在网关进程内加载模型） | 零 Python，且网关不托管模型。`vllm` 的 HTTP 部分（passthrough、model_info）照常实现，进程内推理的等价能力是 deployment 指向 vLLM 服务（`hosted_vllm`） |
| `petals` 的本地库模式（`petals/completion/handler.py:90`） | 同上；HTTP `api_base` 模式照常实现 |
| `custom`（Python `CustomLLM` 注册，`litellm/main.py:6648`） | 零 Python；能力由追加 spec（§7.4.6）与 webhook 取代，在附录 A.1 外按 §8.19 的"由 webhook 取代"规则验收 |
| `deprecated_providers`（aleph_alpha、palm） | 不在 `LlmProviders` 中，旧代码不可达 |

#### 7.3.7 非 provider 的条目

下列 17 个名称出现在来源中，但不是推理 provider，不进入附录 A.1 的 provider 表， A.1 末尾的"非 provider 条目"表，包括：基类与 HTTP 客户端目录（`base_llm`、`custom_httpx`、`pass_through`）、harness（`claude_code`、`codex`、`deepagents`、`pi`、`tool_loop`、`opencode` 目录）、prompt 管理与日志集成（`dotprompt`、`humanloop`、`langfuse`、`litellm_agent`）、内部标签（`a2a_agent`）、路由策略（`auto_router`）、用户 Python 扩展（`custom`）、已废弃（`deprecated_providers`）。

#### 7.3.8 验收

每个 provider 行的验收内容：每个原生端点、流式与非流式、错误映射、usage 归一化（§6.4）、费用上界（§7.2）、结算契约（§7.4.5）。纯配置 provider 的验收由 spec 驱动的通用测试矩阵完成（同一套用例按 spec 参数化），有差异 provider 额外覆盖其钩子声明的每个改写点。下表是最早完成详细设计、用户已确认凭证的 15 个主流 provider，作为各家族的样板实现，用于确定首批实现顺序：

| # | Provider | 协议族 | 认证 | 来源 |
|---|---|---|---|---|
| 1 | openai | chat、responses、embeddings | Bearer | 移植 openai/openai_like + 新写 embeddings |
| 2 | azure（OpenAI） | chat、responses、embeddings | api-key / Azure AD | **新写**（复用 infra-cloud-auth） |
| 3 | azure_ai | chat、messages | api-key / Azure AD | 移植 + 补 chat |
| 4 | anthropic | messages、chat（原生） | x-api-key | 移植（6.3k 行，最成熟） |
| 5 | bedrock | chat（Converse）、messages（Invoke） | SigV4 | 移植 |
| 6 | vertex_ai | chat（Gemini）、messages（Claude）、embeddings | GCP OAuth | 移植 Claude 部分 + **新写 Gemini** |
| 7 | gemini（AI Studio） | chat、embeddings | API key | **新写**（与 vertex Gemini 共享转换） |
| 8 | mistral | chat、embeddings | Bearer | OpenAI 兼容·有差异：spec + quirks 钩子（D13） |
| 9 | cohere | chat、embeddings | Bearer | **新写**（v2 chat 协议） |
| 10 | deepseek | chat、messages | Bearer | OpenAI 兼容·有差异：spec + quirks 钩子（D13），messages 走 `/anthropic` |
| 11 | xai | chat、responses | Bearer | OpenAI 兼容·有差异：spec + quirks 钩子（D13） |
| 12 | groq | chat | Bearer | OpenAI 兼容·有差异：spec + quirks 钩子（D13） |
| 13 | fireworks_ai | chat、embeddings | Bearer | OpenAI 兼容·有差异：spec + quirks 钩子（D13） |
| 14 | together_ai | chat、embeddings | Bearer | OpenAI 兼容·有差异：spec + quirks 钩子（D13） |
| 15 | ollama | chat、embeddings（原生端点另有 tc） | 无 | **原生协议**（`infra-providers-native`：`/api/chat`、`/api/generate`、`/api/embed` NDJSON，不走 `/v1` 兼容端点，D13） |
| + | openai_compat | chat、embeddings | Bearer/自定义头 | 通用适配器；provider 由 TOML 声明（base_url、auth 头、参数差异） |

**实现期回写（P3，计划 D13、D14、P-14）** **[设计方决定]**：上表原把 xai、groq、fireworks_ai、together_ai 归为"openai_compat 配置"、ollama 归为 `/v1` 兼容端点，与 §7.3.2"附录 A.1 是唯一权威表"矛盾。以 A.1 为准修正：xai、groq、fireworks_ai、together_ai、mistral、deepseek 为"OpenAI 兼容·有差异"（spec 加 quirks 钩子，P3 在 `infra-providers-compat` 交付六份内置 spec 与六个钩子），ollama 为原生协议（`infra-providers-native`，`/api/chat`、`/api/generate`、`/api/embed` 的 NDJSON，usage 来自 `prompt_eval_count`/`eval_count`，模型列表来自 `/api/tags`）。样板 provider 的 P3 验收范围为附录 A.1"原生端点"列与 Call 端点 {chat、msg、tc、emb、ct} 的交集，另加 resp（openai、azure、xai 的原生 resp 在 P3 作为桥接器 B2、B4 的目标验收，`/v1/responses` 端点在 P4），其余原生端点（img、stt、batch、files 等）随 P4 端点族验收，行状态在全部端点验收前保持"实现中"并在备注列出已验收端点。因此新增的验收归属为 fireworks_ai、together_ai 的 tc，xai 的 resp，ollama 与 openai、azure 的 tc。

**实现期回写（P3 Part B，Task 32 至 40，E-T32-2、E-T36-1、E-T38-1、E-T39-1，各任务报告见 `.superpowers/sdd/2026-11-02-rust-rewrite-p3-inference-router-providers/`）** **[设计方决定]**：

1. **客户端头通道**：`Call.client_headers: ClientHeaders { api_version, anthropic_beta }`（默认为空，类型里只有这两个值，其他客户端头进不了适配器）。Azure OpenAI 的客户端 `api-version` 仅当取值在 deployment 的 `client_api_versions` 白名单内才使用，不在白名单则未发送即 BadRequest，未给则用 deployment 自己的版本。Anthropic 的 beta 头是 deployment 参数 `anthropic_beta` 与客户端值的并集，客户端值只在 deployment 的 `forward_headers` 含 `anthropic-beta` 时参与，并经引导配置 `BetaPolicy` 过滤。
2. **凭证与宿主身份**：适配器从不读取宿主身份或环境密钥。组织私有 deployment 没有凭证或凭证种类不符时未发送即以 `Auth` 拒绝，只有 `owner_org = None` 的全局 deployment 可走默认链。组织凭证里的 `secret://` 引用被拒绝，`secret_of` 是 payload 字段变成值的唯一位置。`CloudIdentities` 以长度前缀字段的 sha256 为键缓存 `AwsAuth` 与 `AzureAuth`（上限 1024 项，闲置 1 小时），轮换密钥或改角色不会复用旧实例，组织的 AWS 凭证没有自己的静态密钥时拒绝，不回落宿主链。
3. **令牌只发往固定主机**：Azure AD 令牌只发往 https 的 `.openai.azure.com`、`.cognitiveservices.azure.com`、`.services.ai.azure.com`（core 的 `ad_host_allowed` 是唯一实现，openai 与 azure_ai 共用）。Vertex 访问令牌只发往 https 的 `aiplatform.googleapis.com`、`{region}-aiplatform.googleapis.com`、`aiplatform.{geo}.rep.googleapis.com`（无端口、无 userinfo）。组织私有的 Bedrock deployment 只能指向官方 `bedrock-runtime[-fips].<region>.amazonaws.com[.cn]`，且 `region` 参数与主机一致，全局 deployment 可覆盖（D23）。
4. **客户端媒体门（E-T38-1）**：任何带网关凭证到达上游的路径，在构造请求之前先过 `client_media`（compat 引擎的 chat、Responses、Messages 与 count_tokens）或 `gate_content`（anthropic、Bedrock InvokeModel 与 CountTokens、Vertex Claude、cohere 等非引擎入口）：只放行 `https` 与 `data:`，`http`、`file:`、内网主机、`gs://`、`s3://` 与任何客户端 `file_id`（归属无法证明）一律拒绝。Bedrock Converse、Gemini、ollama 只接受内联 `data:`。把客户端 `file_id` 映射为上游文件引用，须等 P4 Task 21e 的托管文件归属证明之后再开放。
5. **count_tokens 原生集合**：anthropic、bedrock、vertex_ai（Claude）与 azure_ai 的 Claude 路由。gemini 的 countTokens 存在但免费性文档未写，不作为原生（`count_tokens_native = false`），gemini 的 `ct` 不进录制计划。azure_ai 的 Claude `ct` 以矩阵行为准保留，用户若裁定其不是原生则移出。
6. **按原生协议声明能力**：azure_ai 的 claude 模型是原生 Messages 加 count_tokens，不是原生 Chat，Chat 到 Messages 的转换归桥接器，provider crate 不复制 anthropic 转换器。
7. **hook 契约补充（E-T39-1）**：`UsageMapping::Xai`（`domain/usage/normalize.rs`）在总数等于输入加输出加推理时把推理计入输出之外，已折叠的用量（总数等于输入加输出）按 OpenAI 方式读，两者都不符则拒绝，总数缺失按文档的分开记账读。`usage_extras` 由核心适配器调用：hook 返回的计量项替换同名项，spec 未列出的名字或不是计量项的名字关闭失败，spec 校验拒绝不是计量项的 extras。`CompatQuirks` 增加选择加入的原始体预解析 hook（`rewrites_raw`、`rewrite_raw`，用于响应与流事件，仅 mistral 使用：`text` 片段并入 content，`thinking` 片段并入 `reasoning_content`，其他片段或形状拒绝）。response format 转成的工具使用保留名 `litellm_json_response`，groq 与 fireworks 在发送前拒绝租户的同名工具，fireworks 的流式 schema 工具请求以非流式发送、在完整响应上还原。`UpstreamError.provider_code` 只保留 1 至 64 个 `[a-z0-9_.-]` 字符的取值，否则取类别名。
8. **用量与上界（Task 37）**：Gemini 的 `toolUsePromptTokenCount` 计入 `input_uncached`，模态拆分仅在没有缓存时应用，用量自相矛盾则以 `Usage::estimated()` 结算，`webSearchQueries` 的数量计为 `server_tool_calls[WebSearch{Medium}]`。AI Studio 的 thinking 计入输出上限而 Vertex 不计，所以 Vertex 的推理为 `Unboundable`。`thoughtSignature` 以 `gemini1:` 标签离开适配器，只有带标签的值才会回传，别家的签名不会被重放。
9. **Bedrock 事件流**：帧长上限 16 MiB（含 prelude 与消息 CRC 校验），单个事件载荷上限 1 MiB，流在 `metadata` 或 `message_stop` 之前结束为 Connection 失败且 `sent = true`（不估算）。
10. **桥接器响应与流方向（Task 40a、40b）**：响应对象里的未知字段记 Lossy 且不拒绝（响应已被计费）。未知内容类型随 `unsupported_params`：reject 返回 `Unsupported`（流为 `StreamFault::Unsupported`），drop 记 Unsupported 与 Lossy。签名、redacted 数据与 `encrypted_content` 只在源协议能重放处携带（b1 的 `thinking_blocks`、b2 的 `reasoning_items`、b3 带签名的 `thinking_blocks`），经连续性封装器密封，其余一律记 Lossy，不进入别的协议字段。`reasoning_items` 是 chat 客户端协议的扩展字段名，由本实现选定，仅在 `same_provider_family` 时回放，否则 Lossy。上游 item id（`fc_`、`msg_`、`rs_`）不到客户端，b2 与 b5 用 `call_id`。`web_search_call` 在 b2、b4 的 Responses 输出中为 `Unsupported`（只有请求方向为 Mapped）。fan-out 的某个 part 缺 usage 时合并用量为缺失并记 Lossy `usage`，不报部分和，parts 必须恰为 `0..n`。上游错误文本不到客户端，`StreamFault` 是固定文本，类别取自白名单。b3 流的 `message_start` 计数为零，总数在 `message_delta`。
11. **本节仍待办或待核实**：流式 fan-out 合并未实现（只有响应体合并）。b8 在目标返回推理时一律发 `thought: true` 片段，不看请求是否要求。Foundry 的 gpt-5 与 o 系列需要 `max_completion_tokens`，azure_ai 的 spec 对所有非 Claude 模型改名为 `max_tokens`。cohere 错误 498 暂归 BadRequest。azure_ai 上 Cohere embed 模型的 `max_batch` 未设。Anthropic 官方示例用 `anthropic-version: 2026-10-21`，适配器发 2023-06-01，待真实凭证核对。anthropic、google、ollama、aws 仍各有一份私有的请求发送辅助代码，core 的 `Sender` 目前只有 cohere 使用。以上均记入计划 E-T45-2，不在此处裁定。

##### 样板 provider 费用上界与未知用量核对能力矩阵（实现期回写，P3）

本小节落实 §17"provider 费用上界与未知用量核对能力矩阵"（计划 D30）。适配器的 `CostBoundProvider::bound`、`Capabilities { tokenizer, count_tokens_native, usage_source }` 与 compat spec 的 `[cost_bound]`、`[settlement]` 只能引用本表的值（§7.2、§7.4.2、§7.4.5、§8.2）；本表未给出依据的格一律按 `Unboundable` 或"未核实"处理，不得在实现中自行补值。

**口径**：
- 协议范围按计划 D14（附录 A.1 原生端点 ∩ Call 端点 {chat, msg, tc, emb, ct}，另加 openai、azure、xai 的 resp），家族按 D13（附录 A.1 为准）。每行是 provider × 协议，模态（文本、图片、文件/PDF、工具 schema、server tool）分列。`ct` 不单列行，体现在"输入上界"列；`ct` 本身按 §8.2 不建 billing operation。
- 全部核对日期为 **2026-11-02**，依据为官方文档；格内 `[Xn]` 指向下文证据表，证据表每条给出 URL 与核对日期。"推导"表示由文档规则机械计算得出、文档未直接给出该数值。
- `output_cap_enforced = true` 只在证据表有原文引用时成立。`reasoning 计入` 只在文档明说推理 token 计入该上限时为"是"；未声明时为"未声明"，此时推理模型（或开启推理的请求）的输出上界为 `Unboundable`，非推理请求不受影响。
- `proven_zero` 只列文档中出现、且语义为"请求在执行前被拒绝"的 4xx。**全部 15 个 provider 的文档都没有"错误请求不计费"的明文**，因此 5xx（含 Anthropic 529、OpenAI 503）一律不列入（`proven_zero_5xx = []`），408、499 与提交点之后的错误按 §7.4.3 规则 7 排除。
- 自托管上游（ollama）的价格来自 deployment 覆盖价，目录价为 0 时上界恒为 0；下表规则只在有价格时生效。

**矩阵**：

| provider · 协议 | 输入上界来源 | 输出上限参数 / `output_cap_enforced` / reasoning 计入 | 图片输入 | 文件 / PDF | 工具 schema 开销 | server tool 计费单元与可界定性 | 流式 usage 来源 | 提交点前 `proven_zero` | 未知用量核对手段 |
|---|---|---|---|---|---|---|---|---|---|
| openai · chat | `tokenizer:o200k_base`（gpt-4o/4.1/5/o 系列前缀映射 [O11]；映射外的新模型名回落 `context_window`）；含图片/文件/工具时 tokenizer 不能计数 [O10]，回落 `context_window` | `max_completion_tokens` / true [O1] / 是 [O1]；上界 = cap × `n`（n 按全部 choice 计费 [O1]）；`prediction` 的 rejected tokens 计入输出与上限 [O1] | `per_image_tokens` 按模型与 `detail`：patch 族 = ⌈patch 预算 × 模型系数⌉（high 2,500、original 10,000，系数 1.2–2.46）；tile 族 = base + tile × 8（推导：2048 内缩放且短边 768 时最多 8 块）；low = base [O5] | `Unboundable`：文本与逐页图像都计入，文档无每页规则、无页数上限 [O6]；仅 `context_window` 兜底 | tokenizer 计 schema 文本；系统封装开销未公开 [O10] → 由 `context_window` 兜底 | `web_search_options`：$10/1k 次调用 + 搜索内容 token [O7]；chat 无调用次数上限参数 → `Unboundable` | `stream_options.include_usage`（中断时可能收不到 [O1]） | [400, 401, 403, 404, 429]（文档仅列拒绝原因，无不计费明文）[O8] | 聚合导出：`/v1/organization/usage/completions`，1m 桶，可按 `api_key_id`/`model` 分组 [O9]；逐请求：无（网关下发 `store=false`） |
| openai · resp | 同 chat；另有 `POST /v1/responses/input_tokens` 可计入图片、文件与工具 [O10]，**是否收费文档未写**，未核实前不作为 `count_tokens_native` | `max_output_tokens` / true [O2] / 是 [O2] | 同 chat | 同 chat | 同 chat | 内置工具：`max_tool_calls` 限定总调用次数 [O2]，次数可界定；web search 内容 token 计入输入且无上限 → token 部分 `Unboundable`（gpt-4o-mini/4.1-mini 非 preview 版为每次固定 8,000 输入 token [O7]） | upstream（`response.completed` 事件的 usage） | 同 chat | 同 chat；`store=true` 时可 `GET /v1/responses/{id}`，网关固定 `store=false`，故无 |
| openai · tc | `tokenizer:o200k_base`/`cl100k_base` 按模型 [O11] | `max_tokens`（默认 16）/ true [O3] / 不适用；上界 = cap × max(`n`, `best_of`) × prompt 数（`prompt` 可为数组，`best_of` 在服务端生成 [O3]，推导） | 不适用 | 不适用 | 不适用 | 无 | `stream_options.include_usage` [O3]；`best_of` 不可流式 | 同 chat | 同 chat |
| openai · emb | `tokenizer:cl100k_base`（text-embedding-3/ada [O11]）；硬上限：单条 8,192、单请求合计 300,000 token [O4] | 无输出 | 不适用 | 不适用 | 不适用 | 无 | 无流 | 同 chat | 同 chat |
| azure · chat / resp / tc / emb | 同 openai 对应行（参数定义与 OpenAI 一致 [Z1]） | chat：`max_completion_tokens` / true [Z1] / 是 [Z1]；resp、tc：本次只读到 Azure chat 参考页，未取得 Azure 侧原文 → false → `Unboundable`（录制或取得 Azure 原文后改为 openai 行的值 [O2][O3]）；PTU deployment 不按 token 计费（§8.16 固定成本） | 同 openai | 同 openai | 同 openai | Azure 侧内置工具未核实 → `Unboundable` | `stream_options.include_usage`（中断时可能收不到 [Z1]） | [400]（prompt 被内容过滤返回 400 [Z2]）；429 等未在所读文档出现，录制核实后补入 | Azure Monitor 平台指标与诊断日志（聚合，按资源/deployment）[Z3]；逐请求：无 |
| azure_ai · chat（Model Inference） | `context_window`（第三方模型无公开 tokenizer） | `max_tokens` / **false**：chat completions 参考页链接 404，未取得原文 [Z4] → `Unboundable` | `unbounded` | `Unboundable` | `context_window` 兜底 | 未核实 → `Unboundable` | 未核实 → `estimated` | [400（content_filter）、422（parameter_not_supported）][Z4] | Azure Monitor（聚合）[Z3] |
| azure_ai · msg / ct（Claude on Foundry） | `count_tokens`（Anthropic token counting 列 Foundry 为支持平台并声明免费 [A2]；Foundry 计费页未单列）；误差见 anthropic 行 | 同 anthropic · msg | 同 anthropic | 同 anthropic | 同 anthropic | Azure 托管 deployment 只支持 `web_search_20250305` 基础版 [A10]；计费同 anthropic | 同 anthropic | [400, 401, 403, 429]（Foundry 排障列出 [A10]）∪ anthropic 4xx 语义 | Admin API 在 Foundry 不可用 [A10]；Azure Monitor / Cost Management，CCU 按小时计量（聚合）[A10]；逐请求：无 |
| azure_ai · emb | `context_window` | 无输出 | `unbounded`（图片 embedding 未核实） | 不适用 | 不适用 | 无 | 无流 | 同 azure_ai · chat | 同 azure_ai · chat |
| anthropic · msg / chat（适配器转换） / ct | `count_tokens`，免费、独立限流 [A2]；**是估算**，"might differ by a small amount" [A2]，不得直接当硬上界，需加安全余量或取 `context_window`（余量值未由文档给出，见注 1）；server tool、MCP connector、`url`/`file` 来源的图片与文档会被 count_tokens 拒绝 [A2] → 这些请求回落 `context_window` | `max_tokens`（必填）/ true [A1] / 是 [A1]；`n` 不支持（§7.2 一律 400） | 计入输入 token：每图 ⌈w/28⌉×⌈h/28⌉，上限 1,568（标准）/ 4,784（Claude 4.7 及以后）[A3]；base64 图片由 count_tokens 计入 [A2] | base64 PDF 由 count_tokens 计入 [A2]；每页文本 1,500–3,000 token 为"典型值"、另按图像计费 [A4]，无每页上限 → 不用 count_tokens 时 `Unboundable`（`context_window` 兜底）；页数 ≤ 600 [A4] | count_tokens 计入 tools [A2]；系统封装开销按模型固定（如 Opus 5.5 auto/none 286 token）[A5] | web search：$10/1k 次 [A5]，`max_uses` 限定次数 [A6]，出错的搜索不计费 [A5] → 次数可界定；搜索结果计入输入且随服务端循环累加 [A6] → token 部分 `Unboundable`；web fetch 无附加费但内容 token 计入输入（可用 `max_content_tokens` 限制）[A5]；code execution 按容器时长计费 [A5] → `Unboundable` | upstream：`message_start` 给 input，`message_delta` 的 usage 为累计值 [A7] | [400, 401, 402, 403, 404, 409, 413, 429]；413 由 Cloudflare 在到达 API 前返回 [A8] | 聚合导出：Usage & Cost Admin API，1m 桶，可按 API key、workspace、model 过滤，延迟通常 5 分钟内 [A9]；逐请求：无 |
| anthropic · tc（legacy `/v1/complete`） | 未核对 | 未核对 → `Unboundable` | 不适用 | 不适用 | 不适用 | 无 | 未核对 | 同 msg | 同 msg |
| bedrock · chat（Converse） | `count_tokens`（CountTokens，不收费，返回值与计费一致 [B1]；Converse 体含 `toolConfig` [B2]）；部分只走 CRIS 的 Claude 不支持 runtime CountTokens，需走 bedrock-mantle 的 Anthropic count_tokens [B1]；模型卡不支持时 `context_window` | `inferenceConfig.maxTokens` / true [B3] / Claude 同 anthropic [A1]，其他模型族未核实 → 推理请求 `Unboundable`；**未设置时默认取模型最大值** [B3]，必须注入 | Claude：同 anthropic，Bedrock 只接受 base64 [A3]；其他模型由 CountTokens 计入 [B1] | Claude：同 anthropic（base64）[A4]；其他：由 CountTokens 计入 | CountTokens 计入 `toolConfig` [B2] | Bedrock 不提供 Anthropic server tool（A5 平台列表不含 Bedrock）；guardrail 单元计费未核实 → 带 `guardrailConfig` 时 `Unboundable` | upstream：`ConverseStream` 的 metadata 事件必含 usage [B5] | [400, 403, 404, 429]（408 `ModelTimeout`、424 `ModelError` 排除）[B4] | **逐请求查询**：model invocation logging（默认关闭，需预先启用；记录 `requestId`、`inputTokenCount`、`outputTokenCount`，可用 `requestMetadata` 写入 operation_id）[B6] |
| bedrock · msg（Invoke Claude） / ct | 同 bedrock · chat（InvokeModel 体）[B1] | `max_tokens` / true [A1] / 是 [A1] | 同 anthropic（base64） | 同 anthropic（base64） | 同 anthropic | 无 | upstream（Anthropic 事件格式；InvokeModel 流不是纯 SSE [A7 平台说明]） | 同 bedrock · chat | 同 bedrock · chat |
| bedrock · emb | `context_window`（Titan 响应给 `inputTextTokenCount` [B7]，输入上限页面未给） | 无输出 | `unbounded` | 不适用 | 不适用 | 无 | 无流 | 同 bedrock · chat | 同 bedrock · chat |
| vertex_ai · chat（Gemini） / ct | `count_tokens`（countTokens 免费 [V1]）；文本可用；**多模态为估算，可能与实际消耗不符** [V1] → 含媒体时回落 `context_window` | `generationConfig.maxOutputTokens` / true（"in a response candidate"）[G1] / Vertex 文档未声明，`thinkingBudget` 为 soft limit [V3] → 推理请求 `Unboundable`；上界 = cap × `candidateCount`（推导自"per candidate"）[G1] | 文档数值为"approximate"[G3] → `unbounded`（`context_window` 兜底） | 同图片 | countTokens 是否计入 tools 文档未写 [V1] → `context_window` 兜底 | Google Search grounding：每次请求可能产生多次搜索、逐次计费 [G4]，无次数上限参数 → `Unboundable`；`toolUsePromptTokenCount` 另计 [G1] | upstream（`usageMetadata`）[G1] | [400, 402, 403, 404, 429] [G5] | 逐请求：request-response logging 到 BigQuery（需预先启用，`sampling_rate = 1`；单行 >10MB 不记录；记录完整 GenerateContentResponse）[V4]；另有 Cloud Billing 导出（聚合，未逐项核对） |
| vertex_ai · msg（Claude） / ct | `count_tokens`（count-tokens:rawPredict 免费 [V2]），误差与限制同 anthropic | 同 anthropic | 同 anthropic（base64）[A3] | 同 anthropic（base64）[A4] | 同 anthropic | Google 托管只支持基础版 web search [A6]；计费同 anthropic | 同 anthropic | 同 vertex_ai · chat | 同 vertex_ai · chat（request-response logging 支持 Claude rawPredict [V4]） |
| vertex_ai · emb | `context_window` | 无输出 | 未核实 → `unbounded` | 不适用 | 不适用 | 无 | 无流 | 同 vertex_ai · chat | 同 vertex_ai · chat |
| gemini · chat / ct | `context_window`；countTokens 存在 [G6]，**免费性文档未写**，不作为 `count_tokens_native` | `generationConfig.maxOutputTokens` / true，"hard cutoff enforced by the infrastructure" [G2] / 是 [G2]；上界 = cap × `candidateCount` [G1] | 每 768×768 块 258 token，≤384 px 为 258 [G3]；`media_resolution` 档位数值为"approximate"[G3] → `unbounded`（`context_window` 兜底） | 同图片 | `context_window` 兜底 | 同 vertex_ai · chat（$14/1k 次 [G4]）→ `Unboundable` | upstream（`usageMetadata`）[G1] | [400, 402, 403, 404, 429] [G5] | 无（未见用量导出 API） |
| gemini · emb | `context_window` | 无输出 | 未核实 → `unbounded` | 不适用 | 不适用 | 无 | 无流 | 同 gemini · chat | 无 |
| mistral · chat | `context_window` | `max_tokens` / true [M1] / 未声明 → 推理（`prompt_mode`/`reasoning_effort`）请求 `Unboundable`；上界 = cap × `n`（输入只计一次 [M1]） | `unbounded` | `Unboundable` | `context_window` 兜底 | 工具类型含图片生成、文档库、connector，计费未写 [M1] → `Unboundable` | 文档未写流式 usage、无 `stream_options` [M1] → `estimated`（录制核实后修订） | 文档只列 200 [M1] → `[]`（待 Task 39 录制核实） | 无 |
| mistral · emb | `context_window` | 无输出 | 不适用 | 不适用 | 不适用 | 无 | 无流 | 同 chat | 无 |
| cohere · chat（v2） | `context_window` | `max_tokens`（缺省 = 模型最大值，超出被钳到模型上限）/ true [C1] / 未声明；`thinking.token_budget` 到达即停止思考 [C1] → 网关注入 `token_budget` 时推理上界 = `max_tokens + token_budget`（推导），否则推理请求 `Unboundable` | `unbounded` | `Unboundable` | `context_window` 兜底 | RAG `search_units` 单独计费 [C1]，无上限参数 → `Unboundable` | 文档未写 `message-end` 是否含 usage [C2] → `estimated`（录制核实后修订）；结算以 `billed_units` 为准（§6.4） | [400, 401, 403, 404, 422, 429, 498] [C1] | 无 |
| cohere · emb | `context_window` | 无输出 | `unbounded` | 不适用 | 不适用 | 无 | 无流 | 同 chat | 无 |
| deepseek · chat | `context_window` | `max_tokens`（1–393,216；缺省非思考 8K、思考 64K）/ true [D1] / 未声明 [D1][D3] → 思考模式 `Unboundable`；`n` 不在请求定义中 [D1] | `unbounded` | `Unboundable` | `context_window` 兜底 | 无 | `stream_options.include_usage`（末块带全请求 usage）[D1] | [400, 401, 402, 422, 429] [D2] | 无 |
| deepseek · msg（`/anthropic`） | `context_window` | `max_tokens` / 未取得该端点原文 → false → `Unboundable` | `unbounded` | `Unboundable` | `context_window` 兜底 | 无 | 未核实 → `estimated` | 同 chat | 无 |
| xai · chat | `context_window`（`/v1/tokenize-text` 存在 [X1]，计费未写，不作为上界来源） | `max_completion_tokens`（缺省 128,000）/ true（可见输出）[X1] / **否：明确不含推理与函数调用 token** [X1] → 推理模型 `Unboundable` | `unbounded` | `Unboundable` | `context_window` 兜底 | Live Search `search_parameters`（`max_search_results` ≤ 30）[X1]；server-side tools 由模型自主决定调用次数 [X3] → `Unboundable` | `stream_options.include_usage` [X1] | [400, 422]（OpenAPI 只列这两项 [X1]）；401/403/404/429 待录制补入 | 无 |
| xai · resp | 同 chat | `max_output_tokens` / true（可见输出）/ 否 [X2] → 推理模型 `Unboundable` | `unbounded` | `Unboundable` | `context_window` 兜底 | `max_turns` 只限轮数 [X1]，不限每轮调用数 → `Unboundable` | upstream（响应 usage 含 `cost_in_usd_ticks` [X2]，未核对流式事件） | [400, 422] [X1] | 逐请求：`GET /v1/responses/{id}`（`store` 缺省 true [X1]）；网关若下发 `store=false` 则无 |
| groq · chat | `context_window` | `max_completion_tokens` / true [Q1] / 未声明 [Q3] → 推理模型 `Unboundable`；`n` 只能为 1 [Q1] | `unbounded` | `Unboundable` | `context_window` 兜底 | compound 模型与内置工具（browser search、code execution）→ `Unboundable` | `stream_options`（参数存在，属性未展开 [Q1]）→ 录制核实前 `estimated` | [400, 401, 403, 404, 413, 429, 498]（498 = flex 容量满、请求不会被处理）[Q2]；422（"model hallucinations"）、424、499 排除 [Q2] | 无（Prometheus 指标为聚合，未核细节） |
| fireworks_ai · chat | `context_window` | `max_tokens`（超出上下文时缺省下调）/ true [F1] / 未声明；整数 `reasoning_effort` 为思考 token 硬上限 [F1] → 网关注入整数预算时推理上界 = `max_tokens + 预算`（推导，模型级例外见 [F1]），否则推理请求 `Unboundable` | `unbounded` | `Unboundable` | `context_window` 兜底 | 无 | upstream（缺省追加 usage 末块，`include_usage=false` 关闭）[F1] | [422]（OpenAPI 只列 200/422 [F1]） | 无 |
| fireworks_ai · tc / emb | `context_window` | tc：`max_tokens` / true [F2] / 同 chat；emb 无输出 | 不适用 | 不适用 | 不适用 | 无 | tc 同 chat；emb 无流 | [422] [F2] | 无 |
| together_ai · chat | `context_window` | `max_tokens` / true，推理计入（"for a hard ceiling on total output"）[T1][T2]；**`context_length_exceeded_behavior` 必须保持 `error`（缺省值）**：`truncate` 会把 `max_tokens` 覆盖为模型最大上下文 [T1]；`n` 不在请求定义中 | `unbounded` | `Unboundable` | `context_window` 兜底 | 无 | upstream（chunk 的 `usage` 字段可空，出现时机未写 [T1]）→ 录制核实前 `estimated` | [400, 401, 404, 429]（503/504 排除）[T1] | 无 |
| together_ai · tc / emb | `context_window` | tc：`max_tokens` / true [T3] / 同 chat；emb 无输出 | 不适用 | 不适用 | 不适用 | 无 | tc 同 chat；emb 无流 | 同 chat | 无 |
| ollama · chat（`/api/chat`）/ tc（`/api/generate`）/ emb（`/api/embed`） | `context_window`（`options.num_ctx`） | `options.num_predict` / true [L1] / 未声明 → `think` 开启时 `Unboundable`；**缺省 −1 为无限生成** [L2]，必须注入 | `unbounded` | 不适用 | `context_window` 兜底 | 无 | upstream：末条 NDJSON 的 `prompt_eval_count`/`eval_count` [L1]（与 §8.7.1 的偏差见下文第 8 条） | 文档未列错误码 → `[]` | 不适用（自托管，按 deployment 覆盖价） |

注 1：Anthropic count_tokens 的"小幅偏差"没有给出数值，余量系数不能由本表给出。可选做法是 `input = context_window`，或经用户决定后以录制统计确定余量并写入 ADR；在作出决定前，anthropic、azure_ai（Claude）、vertex_ai（Claude）的 `count_tokens` 只用于 tpm 预占与响应头，硬预算上界取 `context_window`。Bedrock CountTokens 文档声明与计费一致 [B1]，可直接作为上界。

**`Unboundable` 汇总**（硬预算作用域下准入拒绝，§8.2）：矩阵 32 行 × 9 列 = 288 格，其中 39 格含 `Unboundable`（多为条件性，如"推理请求"或"含 server tool 时"），另有 18 格图片输入为 `unbounded`。按原因归类：
- 输出上限未取得原文：azure_ai · chat（参考页 404）、azure · resp 与 tc（只读到 Azure chat 参考页）、deepseek · msg、anthropic · tc（未核对）。
- 推理 token 不计入或未声明计入输出上限（推理请求或推理模型）：vertex_ai · chat（Gemini）、bedrock · chat（非 Claude 模型族）、mistral · chat、cohere · chat（未注入 `token_budget`）、deepseek · chat（思考模式）、xai · chat、xai · resp、groq · chat、fireworks_ai · chat 与 tc（未注入整数预算）、ollama（`think` 开启）。together_ai 文档明说推理计入 `max_tokens` [T2]，不在此列。
- 文件/PDF 无每页规则（不用精确计数时）：openai · chat/resp、azure · chat/resp、azure_ai · chat、anthropic · msg（非 base64 或不走 count_tokens）、mistral、cohere、deepseek · chat/msg、xai · chat/resp、groq、fireworks_ai、together_ai。
- server tool 次数或其 token 无上限：openai · chat（web search 次数）、openai · resp（搜索内容 token）、azure 内置工具、azure_ai · chat、anthropic（搜索结果 token、code execution）、bedrock（guardrail）、vertex_ai · chat 与 gemini · chat（grounding）、mistral、cohere（search_units）、xai · chat/resp、groq（compound/内置工具）。
- 图片 `unbounded`（`context_window` 兜底时输入仍可界定，但 `image_input = unbounded` 按 §7.4.5 拒绝）：azure_ai、bedrock · emb、vertex_ai（Gemini、emb）、gemini、mistral、cohere、deepseek、xai、groq、fireworks_ai、together_ai、ollama。

**证据表**（核对日期均为 2026-11-02）：

| id | 官方文档 URL | 原文摘录（verbatim） |
|---|---|---|
| A1 | https://platform.claude.com/docs/en/build-with-claude/extended-thinking | "Thinking tokens count toward the `max_tokens` limit for the turn"；"`max_tokens` remains the hard ceiling on total output." |
| A2 | https://platform.claude.com/docs/en/build-with-claude/token-counting | "Token counting is **free to use** but subject to requests per minute rate limits"；"The token count is an **estimate**. In some cases, the actual number of input tokens used when creating a message might differ by a small amount."；该端点对 server tools、MCP connector、"`image` or `document` blocks with a `url` or `file` source" 返回 `invalid_request_error`；supportedPlatforms 含 Amazon Bedrock、Google Cloud、Microsoft Foundry |
| A3 | https://platform.claude.com/docs/en/build-with-claude/vision | "An image, therefore, costs `⌈width / 28⌉ × ⌈height / 28⌉` visual tokens."；Max visual tokens：High-resolution 4,784，Standard 1,568；Bedrock 与 Google 托管 "Only base64 image sources" |
| A4 | https://platform.claude.com/docs/en/build-with-claude/pdf-support | "Maximum pages per request \| 600"；"Each page typically uses 1,500–3,000 tokens depending on content density."；"each page is converted into an image" |
| A5 | https://platform.claude.com/docs/en/about-claude/pricing | tool use system prompt tokens 表（如 Claude Opus 5.5 auto/none 286 tokens）；"Web search is available on the Claude API for **$10 USD per 1,000 searches**"；"If an error occurs during web search, the web search will not be billed."；"Web fetch usage has **no additional charges** beyond standard token costs"；code execution "billed by execution time" |
| A6 | https://platform.claude.com/docs/en/agents-and-tools/tool-use/web-search-tool | "The `max_uses` parameter limits the number of searches performed."；"Web search results retrieved throughout a conversation are counted as input tokens, in search iterations run during a single turn and in subsequent conversation turns." |
| A7 | https://platform.claude.com/docs/en/build-with-claude/streaming | "The token counts shown in the `usage` field of the `message_delta` event are *cumulative*."；平台说明 "The older Amazon Bedrock InvokeModel integration does not stream plain server-sent events." |
| A8 | https://platform.claude.com/docs/en/api/errors | 400/401/402/403/404/409/413/429/500/504/529 列表；"On the first-party Claude API, Cloudflare returns this error before the request reaches the API servers."（413） |
| A9 | https://platform.claude.com/docs/en/manage-claude/usage-cost-api | "Aggregate usage data in fixed intervals (`1m`, `1h`, or `1d`)."；"Usage and cost data typically appears within 5 minutes of API request completion" |
| A10 | https://platform.claude.com/docs/en/build-with-claude/claude-in-microsoft-foundry | 不支持 "Admin API"；"Usage is denominated in Claude Consumption Units (CCUs), metered hourly"；Azure 托管只支持 `web_search_20250305`；排障列 401/403/429 |
| O1 | https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create | `max_completion_tokens`："An upper bound for the number of tokens that can be generated for a completion, including visible output tokens and [reasoning tokens]"；`n`："you will be charged based on the number of generated tokens across all of the choices"；"If the stream is interrupted, you may not receive the final usage chunk"；`rejected_prediction_tokens`："these tokens are still counted in the total completion tokens for purposes of billing, output, and context window limits." |
| O2 | https://developers.openai.com/api/reference/resources/responses/methods/create | `max_output_tokens`："An upper bound for the number of tokens that can be generated for a response, including visible output tokens and [reasoning tokens]"；`max_tool_calls`："The maximum number of total calls to built-in tools that can be processed in a response."；`store` "(default: true)" |
| O3 | https://developers.openai.com/api/reference/resources/completions/methods/create | `max_tokens`（default 16）："The maximum number of tokens that can be generated in the completion."；`best_of`："Generates `best_of` completions server-side" |
| O4 | https://developers.openai.com/api/reference/resources/embeddings/methods/create | "8192 tokens for all embedding models"；"all embedding models enforce a maximum of 300,000 tokens summed across all inputs in a single request." |
| O5 | https://developers.openai.com/api/docs/guides/images-vision | patch 规则（32px patch、预算 2,500/6,144/10,000、超过 30,000 patch 拒绝、模型系数表）与 tile 规则（base + 512px tile，low 只计 base） |
| O6 | https://developers.openai.com/api/docs/guides/pdf-files | 抽取 "both text and page images"；文件 "under 50 MB"；未给每页 token 规则与页数上限 |
| O7 | https://developers.openai.com/api/docs/pricing | "Web search … $10.00 / 1k calls + Search content tokens billed at model rates."；"For gpt-4o-mini and gpt-4.1-mini with the non-preview web search tool, search content tokens are billed as a fixed block of 8,000 input tokens per call." |
| O8 | https://developers.openai.com/api/docs/guides/error-codes | 401/403/429/500/503 原因表；无错误请求是否计费的表述 |
| O9 | https://developers.openai.com/api/reference/resources/admin/subresources/organization/subresources/usage/methods/completions | `bucket_width`：`1m`/`1h`/`1d`；`group_by`：`project_id`、`user_id`、`api_key_id`、`model`、`batch`、`service_tier`、`api_source` |
| O10 | https://developers.openai.com/api/docs/guides/token-counting | "Images and files are not supported"（本地 tokenizer）；"Tools and schemas add tokens that are hard to count locally"；input token count 端点；未写价格 |
| O11 | https://github.com/openai/tiktoken/blob/main/tiktoken/model.py | 前缀映射 `gpt-5`、`gpt-4.1`、`gpt-4o`、`o1`/`o3`/`o4-mini` → `o200k_base`；`text-embedding-3-*` → `cl100k_base` |
| Z1 | https://learn.microsoft.com/en-us/rest/api/microsoft-foundry/azureopenai/chat | `max_completion_tokens`："An upper bound for the number of tokens that can be generated for a completion, including visible output tokens and reasoning tokens."；include_usage 的中断说明同 O1 |
| Z2 | https://learn.microsoft.com/en-us/azure/ai-foundry/openai/concepts/content-filter | "Prompts that are classified at a filtered category and severity level return an HTTP 400 error." |
| Z3 | https://learn.microsoft.com/en-us/azure/ai-foundry/openai/how-to/monitor-openai | Azure Monitor 平台指标（Tokens-Based Usage 仪表板）与需诊断设置的资源日志 |
| Z4 | https://learn.microsoft.com/en-us/rest/api/microsoft-foundry/modelinference/ | "The default value for `extra-parameters` is `error`"；422 `parameter_not_supported`；400 `content_filter`；chat completions 操作页链接返回 404 |
| B1 | https://docs.aws.amazon.com/bedrock/latest/userguide/count-tokens.html | "Using the CountTokens API doesn't incur charges."；"The token count returned by this operation will match the token count that would be charged if the same input were sent to the model to run inference." |
| B2 | https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_ConverseTokensRequest.html | 字段含 `messages`、`system`、`toolConfig`、`additionalModelRequestFields` |
| B3 | https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_InferenceConfiguration.html | `maxTokens`："The maximum number of tokens to allow in the generated response. The default value is the maximum allowed value for the model that you are using." |
| B4 | https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_Converse.html | 错误：AccessDenied 403、InternalServer 500、ModelError 424、ModelNotReady 429、ModelTimeout 408、ResourceNotFound 404、ServiceUnavailable 503、Throttling 429、Validation 400 |
| B5 | https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_ConverseStreamMetadataEvent.html | `usage`："Usage information for the conversation stream event."（Required: Yes） |
| B6 | https://docs.aws.amazon.com/bedrock/latest/userguide/model-invocation-logging.html | "Model invocation logging is disabled by default."；字段 `requestId`、`input.inputTokenCount`、`output.outputTokenCount`、`requestMetadata` |
| B7 | https://docs.aws.amazon.com/bedrock/latest/userguide/model-parameters-titan-embed-text.html | "inputTextTokenCount – The number of tokens in the input." |
| V1 | https://docs.cloud.google.com/vertex-ai/generative-ai/docs/multimodal/get-token-count | "There is no charge or quota restriction for using the `CountTokens` API."；多模态计数 "may not match the final consumed tokens" |
| V2 | https://docs.cloud.google.com/vertex-ai/generative-ai/docs/partner-models/claude/count-tokens | "There is no cost for using the `count-tokens` endpoint." |
| V3 | https://docs.cloud.google.com/vertex-ai/generative-ai/docs/thinking | "The thinking budget is a *soft limit*"；页面未提及 `maxOutputTokens` |
| V4 | https://docs.cloud.google.com/vertex-ai/generative-ai/docs/multimodal/request-response-logging | 记录 "The full `GenerateContentRequest`." 与 "The full `GenerateContentResponse`."；sampling 0–1；超过 BigQuery 10MB 行限制的不记录；支持 Claude `rawPredict` |
| G1 | https://ai.google.dev/api/generate-content | `maxOutputTokens`："The maximum number of tokens to include in a response candidate."；`usageMetadata` 含 `toolUsePromptTokenCount`、`thoughtsTokenCount` |
| G2 | https://ai.google.dev/gemini-api/docs/thinking | "sets the maximum number of tokens a response can generate, including thought tokens."；"this parameter acts as a hard cutoff enforced by the infrastructure" |
| G3 | https://ai.google.dev/gemini-api/docs/tokens 、https://ai.google.dev/gemini-api/docs/media-resolution | "Images ≤384 pixels in both dimensions count as 258 tokens. Larger images are tiled into 768x768 pixel tiles, each counting as 258 tokens."；"approximate token counts for each `media_resolution` value" |
| G4 | https://ai.google.dev/gemini-api/docs/pricing | "$14 per 1,000 requests"；"A customer-submitted request to Gemini may result in one or more queries to Google Search. You will be charged for each individual search query performed." |
| G5 | https://ai.google.dev/gemini-api/docs/troubleshooting | 可重试 429/408/5xx；"Do not retry on client errors (like `400`, `402`, or `403`)" |
| G6 | https://ai.google.dev/api/tokens | `models.countTokens` 方法；未写价格 |
| M1 | https://docs.mistral.ai/api/endpoint/chat | `max_tokens`："The maximum number of tokens to generate in the completion."；`n`："input tokens are only billed once"；响应只列 200；无 `stream_options` |
| C1 | https://docs.cohere.com/reference/chat | `max_tokens`："The maximum number of output tokens the model will generate in the response."；`token_budget`："The model will stop thinking if it reaches the thinking token budget"；`billed_units.search_units`；错误 400/401/403/404/422/429/498/499/500/501/503/504 |
| C2 | https://docs.cohere.com/docs/streaming | `message-end`："The final event in the stream indicating the end of the streamed response."（未写 usage） |
| D1 | https://api-docs.deepseek.com/api/create-chat-completion | `max_tokens`："The maximum number of tokens that can be generated in the chat completion."；缺省 8K/64K；include_usage 末块给全请求 usage；`prompt_cache_hit_tokens`/`prompt_cache_miss_tokens` |
| D2 | https://api-docs.deepseek.com/quick_start/error_codes | 400/401/402/422/429/500/503 |
| D3 | https://api-docs.deepseek.com/guides/thinking_mode | 未提及 `max_tokens` 与推理计费 |
| X1 | https://docs.x.ai/openapi.json | `ChatRequest.max_completion_tokens`："only applies to visible output tokens (i.e. does not apply to tokens used for reasoning or function calls)"；`StreamOptions.include_usage`；`/v1/chat/completions` 与 `/v1/responses` 响应码 200/400/422；`max_turns`；`/v1/tokenize-text` |
| X2 | https://docs.x.ai/docs/api-reference | `max_output_tokens`："Only applies to visible output tokens (i.e. does not apply to tokens used for reasoning or function calls)."；usage 含 `cost_in_usd_ticks` |
| X3 | https://docs.x.ai/developers/pricing | "Since the agent autonomously decides how many tools to call, costs scale with query complexity." |
| Q1 | https://console.groq.com/docs/api-reference | `max_completion_tokens`："The maximum number of tokens that can be generated in the chat completion."；`n`："only n=1 is supported" |
| Q2 | https://console.groq.com/docs/errors | 400/401/403/404/413/422（"semantic errors or model hallucinations"）/424/429/498（"the request won't be processed"）/499/500/502/503 |
| Q3 | https://console.groq.com/docs/reasoning | 未声明推理 token 与 `max_completion_tokens` 的关系 |
| F1 | https://docs.fireworks.ai/api-reference/post-chatcompletions | `max_tokens`："The maximum number of tokens to generate in the completion."；"Fireworks includes a final SSE chunk carrying usage totals by default"；整数 `reasoning_effort`："force the model to end its thinking phase after at most that many generated thinking tokens"；响应 200/422 |
| F2 | https://docs.fireworks.ai/api-reference/post-completions | 同 F1 的 `max_tokens` 与 usage 末块；响应 200/422 |
| T1 | https://docs.together.ai/reference/chat-completions | `max_tokens`："The maximum number of tokens to generate."；`context_length_exceeded_behavior` "default: error"，"When set to 'truncate', overrides max_tokens with the maximum context length of the model."；响应 400/401/404/429/503/504 |
| T2 | https://docs.together.ai/docs/inference/chat/reasoning | "Combine it with `max_tokens` for a hard ceiling on total output."；"Reasoning output is billed as completion tokens" |
| T3 | https://docs.together.ai/reference/completions | `max_tokens`："The maximum number of tokens to generate." |
| L1 | https://docs.ollama.com/api/chat | `num_predict`："Maximum number of tokens to generate"；`prompt_eval_count`："Number of tokens in the prompt"；`eval_count`："Number of tokens generated in the response" |
| L2 | https://github.com/ollama/ollama/blob/main/docs/modelfile.mdx | `num_predict`："(Default: -1, infinite generation)" |

**对既有设计的偏差（E-T10-1 ⑤，已由 P3 Task 45 回写，落点见各条末尾）**：
1. §7.2"count_tokens（免费）"对 anthropic、bedrock、vertex_ai 成立 [A2][B1][V1][V2]，但 Anthropic 与 Vertex 多模态计数是估算 [A2][V1]，不能直接作为硬上界（注 1）；只有 Bedrock 声明与计费一致 [B1]。§7.2"其余 provider 不实现"与现状不符：openai（`/v1/responses/input_tokens`）、gemini（countTokens）、xai（`/v1/tokenize-text`）都有计数端点，但免费性未见文档，暂不作为 `count_tokens_native`。 已回写至 §7.2 的 count_tokens 条。
2. §8.7.1 `ProvenZero` 举例的"529/overloaded、5xx 在 OpenAI/Anthropic/Bedrock 的文档语义"没有文档依据：三家文档均未写错误请求不计费 [A8][O8][B4]。5xx 一律不列入，直到取得 `contract_evidence`。 已回写至 §8.7.1 的 ProvenZero 行。
3. §6.4 映射表缺少 Gemini `toolUsePromptTokenCount`（计入总量 [G1]）；OpenAI chat `prompt_tokens_details` 新增 `cache_write_tokens` 字段（O1 页面的 usage 定义）。两者需在 Task 33/36 的映射中处理。 已回写至 §6.4 映射表。
4. §7.4.2 `image_input` 只有 `unbounded | per_image_tokens:<n>` 两种形态，无法表达 OpenAI 按模型与 `detail` 变化的规则、Anthropic 按分辨率档位的规则；openai/anthropic 为原生适配器不受影响，compat spec 现有形态够用（compat 样板全部为 `unbounded`）。 已回写至 §7.4.2 后的说明。
5. §7.4.5"输出上界为 `output_cap_param × n`"需按协议补乘数：Gemini `candidateCount` [G1]、OpenAI tc 的 `best_of` 与数组 prompt [O3]；推理 token 不计入输出上限的 provider（xai）不能只看 `output_cap_param`。 已回写至 §7.4.5。
6. Bedrock `maxTokens` 与 ollama `num_predict` 缺省分别为模型最大值与无限 [B3][L2]，`default_output_cap` 注入对这两家是硬预算的前提；together 的 `context_length_exceeded_behavior` 必须固定为 `error` [T1]。 已回写至 §7.4.5。
7. 附录 A.1 xai 行未列 `msg`，xAI OpenAPI 有 `/v1/messages` [X1]；不在 P3 范围，记入 A.1 待核实。 已记入附录 A.1 xai 行备注。
8. §8.7.1 `ContractEstimated` 把 ollama 列为 usage 来源 `estimated`，而 ollama 原生响应给出 `prompt_eval_count`/`eval_count` [L1]（附录 A.1 ollama 行与 D13 同此）；原生适配器的 usage 来源应为 `upstream`，以 Task 32 录制确认。 已回写至 §8.7.1 ContractEstimated 行。

### 7.4 声明式 provider spec

#### 7.4.1 适用范围

- OpenAI 兼容·纯配置：provider 完全由 spec 描述。
- OpenAI 兼容·有差异：spec 描述公共部分，`quirks` 字段引用一个编译期注册的钩子模块。
- 其他家族中 OpenAI 形的附属端点（如 `aiml` 的 chat、`assemblyai` 的 LLM gateway）也用 spec 描述。
- 内置 spec 位于 `crates/infra-providers-compat/specs/<id>.toml`，以 `include_str!` 编译进二进制，构建期测试执行与运行时相同的校验。运行时追加 spec 见 7.4.6。

#### 7.4.2 Schema（TOML）

下例覆盖全部字段（以一个虚构的 provider 为例，实际 spec 只写需要的字段，其余取默认值）：

```toml
schema_version = 1
id = "example_ai"                 # ProviderId：^[a-z0-9][a-z0-9_-]{1,63}$，与内置及其他 spec 的 id、别名均不冲突
display_name = "Example AI"
aliases = ["example"]             # 仅用于管理 API 输入与展示
family = "compat_config"          # compat_config | compat_quirks
quirks = "example_ai"             # 仅 compat_quirks 必填，必须是已注册的钩子 id（7.4.4）
trust = "builtin"                 # builtin（仅内置）| unverified | attested（7.4.6）

[endpoint]
base_url = "https://api.example.ai/v1"
base_url_override = "deployment"  # deployment：deployment 可覆盖（经 UrlPolicy 与凭证 origin 绑定）| never
allow_private_network = false     # 仅内置本地类 spec（ollama、lm_studio、llamafile、docker_model_runner、lemonade、hosted_vllm）可为 true，且仍需 platform_admin 对具体 deployment 放行（§8.14）
query = {}                        # 固定 query 参数，不得包含 secret

[endpoint.paths]                  # 相对 base_url；未声明的协议使用 OpenAI 默认路径
chat = "/chat/completions"
responses = "/responses"
messages = "/messages"            # Anthropic 形
embeddings = "/embeddings"
text_completion = "/completions"
audio_transcriptions = "/audio/transcriptions"
audio_speech = "/audio/speech"
image_generations = "/images/generations"
rerank = "/rerank"
models = "/models"

[auth]
kind = "header"                   # header | query | none
header = "Authorization"
format = "Bearer {key}"           # 唯一允许的占位符是 {key}
optional = false                  # true：凭证可缺省（本地服务）
static_headers = { "X-Source" = "litellm" }   # 非 secret 的静态头，校验禁止出现 auth 类头名

[protocols.chat]
stream = true
stream_usage = "stream_options"   # stream_options：注入 include_usage（§8.4）| always：上游总是回 usage | none：上游不回，ContractEstimated
[protocols.responses]
stream = true
store = "force_false"             # 网关一律 store=false 调上游（§8.15）；force_false 表示上游不接受 store 字段时由钩子删除
[protocols.messages]
stream = true
[protocols.embeddings]
max_batch = 2048
encoding_formats = ["float", "base64"]
dimensions = true

[[protocols.model_rules]]         # 模型级端点（对应 providers.json 的 model_supported_endpoints）
match = "claude-*"                # glob，匹配 upstream model id
endpoints = ["messages"]

[params.chat]
supported = ["temperature", "top_p", "max_tokens", "stop", "tools", "tool_choice", "parallel_tool_calls",
             "response_format", "seed", "stream", "stream_options", "user", "n", "reasoning_effort"]
renames = { max_completion_tokens = "max_tokens" }
clamps = { temperature = { min = 0.0, max = 1.99 } }
fixed = {}                        # 强制值，覆盖客户端（例如 store=false）
[params.chat.content]
list_to_string = false            # 多段 text content 合并为字符串（providers.json convert_content_list_to_string）
cache_control = "strip"           # strip | preserve（providers.json preserve_cache_control）

[[params.chat.model_rules]]       # 按模型收窄或扩展支持表
match = "example-reasoner-*"
remove = ["temperature", "top_p"]
add = ["reasoning_effort"]

[usage]
source = "upstream"               # upstream | estimated
mapping = "openai_chat"           # 引用 domain 中已有的归一化映射表（§6.4）：openai_chat、openai_responses、anthropic、deepseek、cohere_v2、gemini ...
extras = []                       # provider 专有用量字段路径（ADR-001 的 usage extras），钩子负责解析
server_tool_counts = {}           # 例如 { web_search = "usage.num_search_queries" }

[errors]
retry_after_headers = ["retry-after", "x-ratelimit-reset-requests"]
[[errors.rules]]
status = 400
body_contains = "context_length"
class = "ContextWindow"
[[errors.rules]]
status = 498
class = "Overloaded"

[settlement]
proven_zero = [400, 401, 403, 404, 409, 413, 422, 429]   # 提交点前收到这些状态码时按 ProvenZero 结算
proven_zero_5xx = []              # 5xx 列入需 contract_evidence，且 trust ∈ {builtin, attested}
contract_evidence = []            # [{ url = "...", checked_on = "2026-10-31", quote = "..." }]

[cost_bound]
input = "tokenizer:o200k_base"    # tokenizer:<name> | count_tokens | context_window
output_cap_param = "max_tokens"   # 网关下发输出上限所用的参数名
output_cap_enforced = true        # 上游保证输出不超过该上限
default_output_cap = "catalog"    # 客户端未给上限时：catalog（目录 max_output_tokens）| 具体数值
image_input = "unbounded"         # unbounded：含图片的请求在硬预算作用域下拒绝 | per_image_tokens:<n>
tool_schema_overhead = "tokenizer"

[streaming]
format = "sse_openai"             # sse_openai | ndjson
done_marker = "[DONE]"
error_event = "data_error_object" # 上游流内错误的表示形式
comment_lines = "ignore"          # ": keepalive" 类注释行

[capabilities]                    # provider 级默认能力；与目录（§8.8）合并，目录有值时以目录为准
vision = false
tools = true
reasoning = false
prompt_caching = false

[model_listing]
kind = "openai_models"            # openai_models | none（§8.4.2）
```

字段与 providers.json 的对应（证明纯配置家族可无损迁移）：`base_url`→`endpoint.base_url`；`api_key_env`/`api_base_env`→不保留（凭证在 credentials 表，基址覆盖在 deployment）；`param_mappings`→`params.<p>.renames`；`constraints.temperature_max/min`→`clamps`；`constraints.temperature_min_with_n_gt_1`→钳制规则的 `when = "n > 1"` 条件形式；`special_handling.convert_content_list_to_string`→`content.list_to_string`；`special_handling.preserve_cache_control`→`content.cache_control = "preserve"`；`special_handling.force_store_false`→`params.responses.fixed = { store = false }`；`supported_endpoints`→`[protocols.*]`；`model_supported_endpoints`→`protocols.model_rules`；`headers`→`auth`（`sarvam` 的 `api-subscription-key: {api_key}` 即 `header = "api-subscription-key"`、`format = "{key}"`）；`provider_info`→`[capabilities]`。依据：`litellm/llms/openai_like/json_loader.py`、`dynamic_config.py`。

**实现期回写（P5 Task 9，E-P5T9-1 至 E-P5T9-4）**：`[services.<name>]` 声明 call-shape 服务，`<name>` 取 `images_generate | images_edit | images_variation | audio_transcription | audio_speech | rerank | moderations | ocr`，字段 `stream`（默认 false，只有 images_generate、images_edit、audio_transcription、audio_speech 可为 true）、`units`（`count | pixels | seconds | characters | tokens | queries | search_units | pages | credits`，每个服务只接受其响应能报告的计量，见 `SpecService::units`）、`native`（可选，指向编译期注册的服务实现，只有 `trust = builtin` 的 spec 可以用）。`schema_version` 保持 1，没有 `[services]` 的 spec 的规范化 TOML 与哈希不变。`endpoint.paths` 增 `image_edits`、`image_variations`、`moderations`、`ocr`。① **路径必须显式**：没有 `native` 的服务必须在 `endpoint.paths` 里声明自己的路径，不使用 OpenAI 默认路径（rerank 的路径在各家差别大，缺省会静默发错端点）。② **服务不被模型规则收窄**：`[[protocols.model_rules]]` 只作用于生成式协议，已声明的服务并入 `endpoints_for` 的结果。③ **无证据即 Unboundable**：服务的费用上界由 Task 9b、9c 按服务落地，在此之前对声明了服务的 spec，服务请求的 `bound` 一律返回 `Unboundable { unit = <服务名>, reason = "no_evidence" }`，硬预算范围拒绝。④ **注册表分层**：`ServiceImpl` 与 `ServiceRegistry` 类型在 `infra-providers-core`，`SERVICE_IMPLS` 静态表在 `infra-providers-compat`（避免 core 反向依赖 compat 里的实现），`validate` 检查路径、计量、流式与信任，`validate_services(spec, registry)` 检查 `native` 已注册且服务一致，`SpecSet::builtin` 两者都跑。⑤ 在 Task 9b、9c 与 19 之前，声明了服务的 spec 对应端口的调用返回 `Server` 类失败并记 ERROR（`compat_service_has_no_implementation`），没有内置 spec 声明服务，故生产路径不可达。

**实现期回写（P5 Task 9a-bis，E-P5T9A-1，用户裁定 2026-11-10）**：出站客户端除 `send(http::Request<Bytes>)` 外增 `send_stream(http::Request<UploadBody>)`。`UploadBody` 把来源流分块写给上游，不整体缓冲，背压来自上游读速；字节数超过上限时请求体以错误结束并中止上游请求，客户端返回 `BodyTooLarge`，provider 适配层映射为 `BadRequest`、`sent = true`；取消令牌触发时中断请求，返回 `Transport`。URL 策略、origin 绑定与"不跟随重定向"与 `send` 相同，既有调用者不变。multipart 请求体以分块传输（长度未知）。

**实现期回写（P5 Task 9b，E-P5T9B-1 至 E-P5T9B-4）**：① 没有 `native` 的 images 与 audio 服务按 OpenAI 线格式发送，路径与认证取自 spec，不经过 quirk 钩子的 URL 解析；edit、variation、transcription 的文件 part 经 9a-bis 的流式请求体发送，不读入内存，不在 `files` 之外的字段被拒绝（`BadRequest`，未发送）。`stream = false` 的服务拒绝流式请求。② 用量：上游报告 token 则取 token；否则 images 按声明的 `units` 填 `ImageCount{档位}`（`count`）或 `ImageOutPixels`（`pixels`，取响应 `size`，缺省取请求 `size`，两者都无则不填，由端点估算），edit 与 variation 另填 `ImageInCount`（不含 mask）；transcription 在 `seconds` 声明下可取响应 `duration`；speech 非流式不填，由端点按字符估算。③ 上界：`count` 与 `pixels` 的 images、`seconds` 的 transcription、`characters` 的 speech 各按 §8.18.3 A 表定界，`n` 至少按 1，edit 与 variation 另加 `ImageInCount`（含 mask 的全部文件，目录无输入图价格则 `price_missing`，硬预算拒绝）；其余 `units`（如 speech 的 `seconds`、`tokens`）为 `units_not_bounded`，`native` 或未声明为 `no_evidence`，均失败即拒绝。④ `CompatDeps` 增 `ids: Arc<dyn IdGen>` 用于 multipart 边界；usage 解析与流事件解析移入 `infra_providers_core::services::wire`，OpenAI 家族复用。

**实现期回写（P5 Task 9c，E-P5T9C-1 至 E-P5T9C-4）**：① 没有 `native` 的 rerank、moderations、OCR 服务把协议请求体原样（只改写 `model` 为 deployment 的上游模型）发往 spec 声明的路径，路径与认证取自 spec。OCR 的 `document` 只接受内联 `data:` 的 `document_url` 或 `image_url`，其余形态（地址、`file`）在适配层以 `BadRequest`、未发送拒绝，是 app 层 URL 策略之后的纵深防御。② 用量只取声明的 `units`：rerank 的 `search_units` 取 `billed_units.search_units`，`tokens` 取 `billed_units.input_tokens`（不同时计），`queries` 记 1 并标 `Estimated`；OCR 的 `pages` 取 `usage_info.pages_processed`，请求带 `bbox_annotation_format` 或 `document_annotation_format`（非 null）时同页数另填 `OcrAnnotationPages`；moderations 只报 `requests = 1`。上游未报数字时只报 `requests`，由端点按 basis E 估算。③ 上界：`tokens`（rerank、moderations）取 `cost_bound.input` 的输入上界（含 `image_input` 规则，`unbounded` 则 `image_in` 拒绝），`search_units` 取 `ceil(documents/100) × 1`，`queries` 取 1，`pages` 取请求的 `OcrCall.pages`（缺失则 `missing_input`），带标注参数时另加 `OcrAnnotationPages` 同页数（目录无标注价则 `price_missing`）；OCR 的 `credits` 无每页上限声明，为 `units_not_bounded`；目录无价格为 `price_missing`；`native` 仍为 `no_evidence`。④ **（用户裁定 2026-11-10，E-P5T9C-4，P5 Task 9d 落地）** `search_units` 的上界计入上游把超长文档切块、每块记一份文档的规则：`[services.rerank]` 可声明 `chunk_tokens`（上游每块的 token 数，块内含 query；只有以 `search_units` 计量的 rerank 可声明，0 与错放被 `validate` 拒绝；未声明时规则仍是 `ceil(documents/100) × 1`，规范化 TOML 与哈希不变）。声明后，每份文档记 `max(1, ceil(json_bytes(document) / (chunk_tokens - query_bytes)))` 份，总数再按每 100 份一个 search unit 进位。字节数是 token 数的上界，所以这是真上界，约高估 4 倍（已接受）；`chunk_tokens` 不大于 query 字节数时为 `Unboundable { unit = rerank_search_units, reason = query_exceeds_chunk }`。⑤ **（E-P5T9C-5）** 以 `tokens` 计量的 rerank 在响应没有 `billed_units.input_tokens` 时，用量在声明的单位内估算：适配器不估算（返回无用量），app 的 `CallEndpoint::settles_at_bound` 与 `at_bound` 钩子在 `completion_item` 中以该次尝试重算的准入上界（同一 `bound_over`）的输入 token 量作 `input_uncached`，标 `Estimated`、清空 search units 回退，结算依据仍为 `ContractEstimated`，记 INFO 事件 `rerank_tokens_settled_at_upper_bound`。**用户裁定（2026-11-11）取代先前的字节数估算**（字节数约高估 4 倍）。与 OCR、images 等其他估算路径一致，没有自动修正流程，由按月的人工对账修正。边界情形（安全审查提出）：边界不含 token 量时（search units 计量的 rerank，或边界为 `Unboundable`），钩子不改用量，用量保持 app 回退给出的 search units 估算（`Estimated`），不会为空；若该估算在目录中无价则走既有的 `price_missing` 与补价重算路径（同其他未定价路径）。硬预算下无法定界的请求在准入时已被拒绝（`cost_unbounded`），所以只有无硬预算的调用会走到这一支。

**实现期回写（P5 Task 10，E-P5T10-1 至 E-P5T10-4）**：`[services.files]` 与 `[services.video_create]` 声明文件与视频资源服务，`endpoint.paths` 增 `files` 与 `videos`（服务路径，必须显式）。① `files` 的 `units` 只能是 `count` 且不计量（文件调用无用量，只报 `requests = 1`），`video_create` 的 `units` 只能是 `seconds`，完成后按 `seconds` 与 `size` 所在档位（较短边，如 `720p`）填 `VideoOutSeconds`。② 资源 id（`ProviderResourceRef`、`ProviderJobRef`）作为单个路径段拼入请求并转义，空、`.`、`..` 在适配层以 `BadRequest`、未发送拒绝；内容下载路径取 `content_path`（必须是以 `/` 开头、恰含一个 `{id}` 段、其余段无 `{}?#%\`、空段与点段的绝对路径，相对 `base_url`），缺省为 `<服务路径>/{id}/content`。③ `video_create` 必须声明 `status_map`（状态字面量到 `completed | failed | expired | cancelled`）且至少一项为 `completed`，未在表中的字面量原样保留并视为未终态，不使用任何内置默认表；`status_map` 与 `content_path` 为空时不进入规范化 TOML，已有 spec 的哈希不变。④ 请求与响应体为 OpenAI 形（`files::File`、`video::Video`），上传以流式 multipart 发送且恰含一个 `file` 部分；视频的 remix、edit、extension 取服务路径下的 `{id}/remix`、`edits`、`extensions`；cancel 与 OpenAI 一致以 501 `BadRequest` 拒绝；资源调用没有 `Protocol`，不经 `classify_error` 钩子，只按 spec 的 `error_rules` 分类；删除 404 为 `AlreadyGone`，轮询 404 为 `NotFound`。非 OpenAI 形的上游需要 `native` 实现。

**实现期回写（P5 Task 18，E-P5T18-1 至 E-P5T18-4）**：逐项核对厂商文档（2026-11-11，文档示例，未录制）后，S1 的端点分配与计划原文有出入。① 走 spec 的服务：groq 的 `audio_transcription`（`seconds`）与 `audio_speech`（`characters`，返回音频字节），mistral 的 `audio_transcription`（`seconds`，不声明流式，其流式事件形态不同），xai 的 `audio_transcription`（路径 `/stt`，响应带 `duration`，`seconds`）与 `images_generate`（`count`），together_ai 的 `rerank`（`tokens`，目录价按 token），fireworks_ai 的 Responses 协议（`store` 由 `[protocols.responses]` 默认的 `force_false` 保证，hook 对 Responses 的 `model` 同样展开为资源名）。② 转 S2 的端点（线格式不是引擎的 OpenAI 或 Cohere 形，不改台账状态，由 Task 19 承接）：fireworks_ai 的 `rerank`（响应结果在 `data` 而不是 `results`，用量是 `usage.prompt_tokens`），mistral 的 `tts`（请求用 `voice_id`，响应是 JSON 内 base64 的 `audio_data`，不是音频字节）与 `mod`（结果无 `flagged`，`ModerationResult.flagged` 必填，解析会失败）。这三项没有声明服务，调用被 `BadRequest`、未发送拒绝。③ 计量取舍：together_ai rerank 的响应用量在 `usage` 而不是 `meta.billed_units`，引擎只读后者，故该调用按准入上界结算（E-P5T9C-5 的裁定），不虚构计费数字；mistral 转写响应的 `usage.prompt_audio_seconds` 与无 `duration` 同理，按准入上界结算。读这两个字段需要 hook 或原生实现，随 live 录制确认后再做。groq 默认 `json` 响应无用量与时长，`verbose_json` 才带 `duration`。④ 已知缺口（需裁定，不在本任务内改）：随仓库的价格目录里 xai 的全部图片生成行只有 `input_cost_per_image`，没有 `output_cost_per_image`，`image_service_unit` 找不到输出图片费率，xai 图片生成在硬预算下以 `image_count`、`no_image_tier` 失败关闭。选项为目录规范化时把 `image_generation` 行的 `input_cost_per_image` 视为每张输出费率，或用覆盖价（Task 5b）补 `output_cost_per_image`。fireworks_ai 的 Responses 响应用量字段在文档中写作 `prompt_tokens`，OpenAI Responses 形是 `input_tokens`，若 live 确认是前者，该协议当前会以 malformed 失败关闭，需要 hook 改写。

**实现期回写（P5 Task 18，E-P5T18-5，用户裁定 2026-11-11，关闭 E-P5T18-4 的价格缺口）**：xai 图片生成的输出费率经 Task 5b 的覆盖价表提供，不改目录规范化，也不把任何 provider 的 `input_cost_per_image` 当作输出费率。`scripts/schema.sql` 的 `price_override_versions` 修订 0 带种子内容 `xai/grok-imagine-image` 为 `output_cost_per_image = 0.02`、`xai/grok-imagine-image-2.0` 为 `0.04`，来源 https://docs.x.ai/docs/models，取数日期 2026-11-11，待 live 核对（live 登记 §32）。只录入官方页面列出价格的模型：`grok-imagine-image-2026-03-02`、`-quality*`、`-pro` 页面未列价，仍在硬预算下以 `no_image_tier` 失败关闭。注意两点。其一，目录里 `grok-imagine-image-2.0` 的 `input_cost_per_image` 是 0.06，与官方页面的 0.04 不一致，覆盖价取官方页面值。其二，覆盖价版本是完整快照（§8.8，快照只读最新修订），运营发布新修订会替换种子，P10 的覆盖价管理接口必须在新修订里保留这两行，否则 xai 图片重新失败关闭。

**实现期回写（P5 Task 19 首批，E-P5T19-1 至 E-P5T19-4，承接 E-P5T18-2 的三个端点）**：① `ServiceImpl` 由占位变为线格式翻译器：`request(Value) -> Value` 把规范 JSON 请求映射为上游请求，`response(Bytes) -> Bytes` 把上游响应映射为规范响应体（JSON，speech 为解码后的音频字节），`bounded_by_request()` 声明规范请求本身足以给出准入上界（缺省 false，保持 `no_evidence`）。声明了 `native` 的服务仍走 spec 的路径、鉴权与出站传输，翻译只发生在请求体与响应体两端，计量、上界与结算沿用同单位的通用实现。`native` 指向未注册实现时调用以 Server 类、未发送失败关闭，不会退回通用 OpenAI 线格式，上界为 `no_evidence`。② 实现与注册表在 `infra-providers-core/src/native_services/`（计划写的是 compat 的 `native_services`），原因是解析 `native` 的 `CompatAdapter` 在 core，而 `CompatDeps` 有二十余处构造点，不为注入注册表改它们；compat 的 `SERVICE_IMPLS` 改为对 core 的再导出。③ 三个实现（文档核对 2026-11-11，示例，未录制）：`fireworks_ai_rerank`（`POST /rerank`，结果在 `data`，用量 `usage.prompt_tokens` 映射为规范 `meta.billed_units.input_tokens`，`documents` 为字符串或仅含 `text` 的对象，`rank_fields`、`max_chunks_per_doc`、`max_tokens_per_doc` 与 `task` 之外的额外字段在上游 `additionalProperties=false` 下以 BadRequest 未发送拒绝，单位 `tokens`），`mistral_tts`（`voice` 或其 `id` 映射为 `voice_id`，响应 JSON 内 base64 `audio_data` 解码为音频字节，响应无用量，单位 `characters`；`speed`、`instructions`、`stream_format` 与除 `metadata`、`phoneme_hints`、`prompt_cache_key` 之外的额外字段（含 `ref_audio`，其值可能是客户端 URL）以 BadRequest 未发送拒绝，流式事件形态不同故不声明），`mistral_moderations`（`POST /moderations`，上游结果无 `flagged`，规范 `flagged` 取"任一类别为 true"，是由类别推出的判定而不是计费数字，响应无用量，单位 `tokens`，目录价为 0）。④ 计量：响应读不到的用量不虚构，调用按准入上界结算（E-P5T9C-5）。fireworks 响应缺 `usage.prompt_tokens` 时同样如此。

**实现期回写（P5 Task 19a，E-P5T19-5 至 E-P5T19-7，mistral 的 OCR、files 与 batches）**：① OCR 与 files 不需要新实现。mistral 的 `POST /v1/ocr` 请求与响应（`document`、`pages`、`usage_info.pages_processed`）就是规范 `protocol::ocr` 的形状，`GET/DELETE /v1/files/{id}`、`/files/{id}/content` 与 multipart 上传是通用 files 服务的形状，spec 只声明 `paths.ocr = "/ocr"`、`paths.files = "/files"` 与 `[services.ocr] units = "pages"`、`[services.files] units = "count"`；`pages_processed` 是权威计量，URL 文档由网关经 URL 策略取回内联发送（沿用 P4 Task 27），测试对随仓库发布的 spec 运行而不是替身。② 新增 `SpecService::Batches`（`endpoint.paths.batches`，单位 `count`，不可流式，必须声明含 `completed` 的 `status_map`，不得声明 `content_path`），`CompatAdapter` 实现 `BatchesProvider`：提交 `POST {batches}`，轮询 `GET {batches}/{id}` 并以 `status_map` 把上游字面量归为终态而不改写 `status` 字面量（未映射的字面量保持运行），取消 `POST {batches}/{id}/cancel`（409 视为已结束），终态后经已声明的 files 服务读 `output_file_id` 与 `error_file_id` 逐行累加 `response.body.usage`（单行上限 `MAX_NDJSON_LINE_BYTES`，状态码非 200 的行与无响应体的行跳过，读不到 `usage` 的行计一次请求零 token，按准入估算结算）。行累加函数 `add_row`、`batch_total` 由 openai 适配器移入 core 的 `wire`，openai 适配器再导出，行为不变。③ `mistral_batches`（`native_services/mistral_batches.rs`）：规范请求的 `input_file_id` 映射为 `input_files`，`completion_window` 形如 `<n>h` 映射为 `timeout_hours`，`model` 由适配器写入部署的上游模型名（客户端给出的 `model` 被覆盖，因为 mistral 要求该字段而规范请求没有），`metadata` 透传，`output_expires_after`、其他 `completion_window` 形式与其余额外字段以 BadRequest 未发送拒绝；响应 `input_files[0]`、`output_file`、`error_file`、`succeeded_requests` 映射为规范 `input_file_id`、`output_file_id`、`error_file_id`、`request_counts.completed`。状态字面量 SUCCESS、FAILED、TIMEOUT_EXCEEDED、CANCELLED 映射为 completed、failed、expired、cancelled。文档核对 2026-11-11（docs.mistral.ai/api/endpoint/ocr、files、batch，示例，未录制）：batch 输出文件的行格式文档未写，按 OpenAI 行形状读取，待 live 核对（live 登记 §34）。

**实现期回写（P5 Task 19c，E-P5T19-8 与 E-P5T19-9，deepseek 的 search）**：① 新增 `SpecService::Search`（`endpoint.paths.search`，单位 `queries`，不可流式，无 `Protocol`），`CompatAdapter` 实现 `SearchProvider`（E-P5T17-1 的端口，经 `declares(Search)` 填入 `FamilyPorts.search`）：`POST {search}`，请求经原生翻译器，用量为 `ServiceUnit::SearchQueries { tier: None }`，数量取请求的 query 条数，原生实现可经 `ServiceImpl::billed_queries` 按响应改写。② `deepseek_search`：`POST /v1/tools/search`（文档核对 2026-11-11，api-docs.deepseek.com/guides/search，示例，未录制），上游每次只收一条 `query`，因此 `Query::Many` 以 BadRequest 未发送拒绝，`max_results` 映射为 `count`，`ori_question` 与 `need_content` 透传，`max_tokens`、`max_tokens_per_page`、`country`、`search_domain_filter`、`search_recency_filter` 与其余额外字段（含客户端给出的 `localization`）无线格式对应，同样拒绝，不自行改写成 `site:` 等算子。响应 `results` 原样转发（E-P5T17-2）。文档写明只有 HTTP 200 且 `results` 非空的请求计费（每千次 0.75 美元，按请求不按结果数），所以 `results` 为空数组时用量填 0 次，读不到数组形状时按请求的 query 数结算。③ 偏差：计划的 `deepseek_search_without_evidence_is_unboundable_under_hard_budget` 无法成立，`FrozenBody` 没有搜索请求体，`CostBoundProvider` 无从被问到搜索的上界，搜索路由与上界随 P9 的 `/search` 路由落地，届时再按目录是否有该价补测。

**实现期回写（P5 Task 19b，E-P5T19-10，xai 的 batch、video、files）**：① `ServiceImpl` 新增作业型钩子：`job_response(job, wire)`（默认转调 `response`，video 的轮询响应不带 id，由调用方给出）、`submit_segments`（创建路径在 `paths.videos` 之下的段）、`cancel_segments(id)`（默认 `[id, "cancel"]`）、`paginated_results` 与 `results_page`（结果分页列出而非输出文件，页大小 100，页数上限 10000，超出按 malformed 失败）；`BatchesProvider::finalize` 在 `paginated_results` 为真时逐页取 `GET {batches}/{id}/results?limit=&pagination_token=` 并按与输出文件相同的行规则累加（`ResourceRequest` 新增 `query`）。② `xai_batches`：创建只发 `{name, input_file_id}`（文档写明 JSONL 上传加 `input_file_id` 是追加请求之外的另一条路），`metadata`、`output_expires_after` 与其余额外字段无线格式对应，未发送即拒绝，`completion_window` 无对应且为 OpenAI 必填，接受并忽略；上游没有状态字段，翻译器由 `state` 计数合成：`num_requests == 0`、`num_pending > 0`、四个计数之和不等于总数、缺 `state` 都读作 `in_progress`（失败关闭，不会提前结束），否则 `num_cancelled > 0` 为 `cancelled`，其余为 `completed`；取消路径 `/batches/{id}:cancel`；结果行取 `batch_result.response` 的唯一一个类型键的值作为行体，带 `error_message` 或没有响应的行不计费，`cost_in_usd_ticks` 不参与结算（OD-15），读不到用量的行按既有行规则计一次请求，结算层按准入上界处理。③ `xai_video`：`POST /videos/generations`，`seconds` 须为 1 至 15 的整数，`size` 的短边须为 480、720、1080，其余字段与 Remix、Edit、Extend 未发送即拒绝；响应 `request_id` 为作业 id，轮询以 `done`、`failed`、`expired` 结束，`video.duration` 为计费秒数，仅 `done` 带秒数，失败与过期不计任何秒数（文档未写是否计费，不编造），`video.url` 放在 `video_url` 供客户端自取，网关不拉取该临时地址，所以 content 一律拒绝，失败的 `error.code` 仅在文档列出的五个值内透传，`message` 不透传；轮询响应没有分辨率，计费档位取既有回退 `auto`。④ files 只靠 spec 声明（`/files`，retrieve 与 content 文档存在，故保留，与用户裁定的"只承接上传与删除"有出入，见 live 登记 §36）。⑤ realtime 与 search 不实现，登记 §36 保持待验。

**实现期回写（P5 Task 20a，E-P5T20-1 与 E-P5T20-2，azure 的模型级端点）**：① azure 的 images generations 与 edits、audio transcriptions、translations、speech 是模型级端点，走 `{resource}/openai/deployments/{deployment}/...?api-version=`（`api-version` 必填，取 deployment 的 `api_version` 或默认值，客户端值须在 `client_api_versions` 内，否则 `BadRequest`），实现复用 `azure::base_url(Target::Deployment)`，不新增路径重写模块；资源级端点（files、batches、fine_tuning、vector_stores、assistants、containers、evals、video、realtime）保持 `/openai/v1`。依据：微软 GA 参考页与 gpt-image 页（2026-11-12）只给出 edits 的 deployment 路径。② Azure AD 令牌在所有 `OpenAiFamilies` 的 HTTP 调用与 realtime 拨号前按 `ad_host_allowed` 钉死主机，失败关闭，此前只有 chat 路径检查。live 登记 §37。
**实现期回写（P5 Task 20b，E-P5T20-3 至 E-P5T20-5，azure_ai 的按模型家族端点）**：① azure_ai 在 chat（`/models`）与 messages（`/anthropic`）之外新增第三个内置 spec `azure_ai_services.toml`（同 id，`compat_config`，不挂 hook），声明 `responses`、`images_generate`、`images_edit`、`rerank`、`ocr`，由 `AzureAiAdapter.services` 承载。适配器按 `family_protocols(上游模型名)` 决定一个部署承接哪些端点：`gpt-image*` 只承接 images generations 与 edits，`cohere-rerank*` 只承接 rerank，`mistral-document-ai*` 只承接 ocr，Azure 销售的模型（`gpt-*` 但不含 `gpt-oss*` 与 `gpt-image*`、`o<数字>*`、`codex*`、`computer-use*`）只承接 responses，其余家族（flux、MAI、dall-e、claude、llama、deepseek、gpt-oss 等）对这些端点一律以 BadRequest 未发送拒绝。`Provider::capabilities` 的 `native` 在 chat 或 messages 形态之上并入该家族承接的协议（claude 不并入），`bound` 对该家族承接的协议走 services spec，其余仍走原形态。② 基址由适配器逐调用组装，客户端 URL 从不传给上游：images 为 `{resource}/openai/deployments/{模型}?api-version=`（`provider.images_api_version`，缺省 `2025-04-01-preview`，微软 gpt-image 页写明该版本或更高，部署名只允许字母数字与 `-_.`，否则 Server 类未发送拒绝），responses 为 `{resource}/openai/v1?api-version=`（`provider.responses_api_version`，缺省 `preview`），rerank 与 ocr 为去掉 `/models` 或 `/anthropic` 后的资源根加 spec 声明的完整路径（`/providers/cohere/v2/rerank`、`/providers/mistral/azure/ocr`，无 `api-version`）。凭证沿用 chat 形态的映射（Azure AD 令牌为 bearer，非 Azure 主机的 api-key 改 bearer），Azure AD 令牌在每个新端点发送前经 `ad_host_allowed` 钉死主机。image variation 无文档依据，一律拒绝。③ 计量不编造：images 取响应 `usage` 或张数，rerank 取 `meta.billed_units.search_units`（spec 单位 `search_units`），ocr 取 `usage_info.pages_processed`，读不到时用量留空，按准入上界结算（ContractEstimated）。responses 的输出上限按 azure 先例视为不强制，准入上界以上下文窗口计。vs（Azure AI Search）没有对应 `SpecService`，官方线格式未核对，不实现、不发明，登记 live §37。rerank 与 ocr 的路径与计费字段只见于第三方文档，responses 在 `.services.ai.azure.com` 主机是否被接受、gpt-image 的 `/openai/deployments` 路径在 Foundry 主机是否可用，微软页面只写了 `.openai.azure.com`，均登记 live §37 待核对。

**实现期回写（P5 Task 21a，E-P5T21-1 至 E-P5T21-4，bedrock 的 rerank、img、imgedit、resp，stt 与 rt 未实现）**：① rerank（E-P5T21-1）：`RerankProvider for BedrockAdapter`，请求发往 `bedrock-agent-runtime` 主机（由部署的 `bedrock-runtime` 主机同区域同分区换服务标签得到，平台覆盖的端点原样使用，组织部署仍须通过 `endpoint_allowed`），SigV4 签名名 `bedrock`。文档 `Rerank` 页（2026-11-12）：`queries` 恰一项，`sources` 1 至 1000 项，`rerankingConfiguration.bedrockRerankingConfiguration.{modelConfiguration.modelArn, numberOfResults}`。`modelArn` 由区域与模型 id 拼成 `arn:{partition}:bedrock:{region}::foundation-model/{model}`，模型本身是 ARN 时区域必须等于签名区域。响应无计费字段，计费单位 `RerankQueries`，定价页（2026-11-12）写一个 query 至多 100 个文档块、文档块上限 500 token（含 query），一个文档按块数计，所以 query 数取 `ceil(rerank_billed_documents(request, 500) / 100)`（字节上界 token，`rerank_billed_documents` 由 core 公开复用），准入上界与结算同一公式，结算标记 Estimated。② img 与 imgedit（E-P5T21-2）：Titan Image Generator 与 Nova Canvas 经 `InvokeModel`，生成是 `TEXT_IMAGE`，编辑是 `INPAINTING` 加非标准字段 `mask_prompt`，`mask` 文件部件拒绝（OpenAI 的 alpha 遮罩与 Nova 的黑白遮罩不解码图片无法互转），variations 拒绝，其他图像模型（Stability 等）线格式未核对一律拒绝。计费单位 `ImageCount`，按响应返回的张数、请求发送的尺寸与质量（`hd` 映射 `premium`），请求没写时取文档默认（1024x1024、standard，编辑取 `auto`）。③ resp（E-P5T21-3）：`ResponsesProvider for BedrockAdapter`，`/openai/v1/responses`，OpenAI 形，由第四个内置 spec `bedrock_responses.toml`（共享 compat 引擎）承载请求、响应、流、usage 与上界，适配器只合成基址并先过 `endpoint_allowed`。引擎只承载头部凭证，所以只有 Bedrock API key 发往上游，SigV4 部署被拒绝（Auth，失败关闭，不退回到宿主身份）。只承接 OpenAI 的模型（模型 id 或 `us.`、`global.` 等推理档案），GPT OSS 页面明示 runtime 端点不支持 Responses，一律拒绝。④ 端点按模型家族门控（`family_protocols`，与 azure_ai 同一做法），`BedrockDeps` 新增 `estimate_margin_permille`，`BedrockAdapter::new` 与 `all` 改为返回 `BuildError`。⑤ stt 与 rt 未实现（E-P5T21-4）：模型参数页没有语音转写模型，Nova Sonic 是语音到语音，不是转写端点，stt 无线格式可依据。rt 是 `invoke-with-bidirectional-stream`（HTTP/2 双向事件流，仅 `amazon.nova-sonic-v1:0`），需要事件载荷的分块签名与全双工 HTTP/2，网关现有的 SigV4 只签请求头，Nova 事件与 OpenAI realtime 事件的翻译及 usage 事件字段均未核对，不发明，待用户裁定。未验证的线格式事实登记于 live 登记表 §38。

**实现期回写（P5 Task 21b，E-P5T21-5，bedrock 的 batch、files、vs，设计步骤完成，未实现）**：batch 的线格式见 live 登记表 §39（CreateModelInvocationJob 与 GetModelInvocationJob，2026-11-12）。落地它需要三个设计裁定，未裁定前不写代码：① 文件放在哪里：Bedrock 没有 Files API，OpenAI 形的文件只能映射为 S3 对象，需要部署参数 `s3_bucket`（与 `role_arn`）和 S3 的 SigV4（签名名 `s3`）上传、读取、删除，客户端给出的 `s3://` 地址不得发往上游（计划测试 `bedrock_batch_and_files_use_the_declared_s3_locations_through_url_policy`）。② 批量输入的翻译：OpenAI batch 行 `{custom_id, method, url, body}` 要改写为 `{recordId, modelInput}`，`body` 是 OpenAI 聊天体而 `modelInput` 要么是 InvokeModel 体要么是 Converse 体，可复用 `converse::build` 把聊天体转为 Converse 体并设 `modelInvocationType = Converse`，结果行再转回聊天响应并累加 `usage`，页面没有给出输出行的 usage 字段，只能靠录制确定，读不到按准入上界结算。③ vs 没有官方一一映射的线格式（知识库与 S3 Vectors 都不是 OpenAI 向量库的等价物），按"不发明"保持未实现，与 azure_ai 的 vs 同处理。推荐方案是 ①部署参数 `s3_bucket`、`role_arn`，② 翻译为 Converse，③ 不实现，等待用户确认后在 21b 实现 batch 与 files。

**实现期回写（P5 Task 22a，E-P5T22-1 至 E-P5T22-3，vertex_ai 的 rerank 与 img 已实现，其余未实现）**：① rerank（E-P5T22-1）：`RerankProvider for VertexAdapter`，调用 Discovery Engine 排序 API（文档 `rankingConfigs.rank`，2026-11-12）：`POST https://[{location}-]discoveryengine.googleapis.com/v1/projects/{project}/locations/{ranking_location}/rankingConfigs/default_ranking_config:rank`，请求体 `model`、`query`、`records[{id,title,content}]`、`topN`、`ignoreRecordDetailsInResponse`，响应 `records[{id,score}]` 按分数降序。排序位置不是模型的 Vertex 位置，新增部署参数 `ranking_location`（`global`、`us`、`eu`，缺省 `global`，其余值按配置错误拒绝），主机由它派生，只有基址是 Google 的 Vertex 端点时才派生，平台覆盖的基址原样使用，令牌只发往 Google 主机或 `extra_token_hosts`。records 1 至 1000 条（排序页写明上限 1000），`id` 取文档序号，文档是字符串（`content`）或只含 `title`、`text`、`content` 的对象，`text` 与 `content` 同时出现、空文档、其他字段一律 BadRequest 未发送；`top_n` 为 0 拒绝。响应 `id` 必须是不越界的序号，否则 malformed。`return_documents` 由网关按序号回填请求文档，不让上游回传。响应没有计费字段，计费单位 `RerankQueries`，目录价 `input_cost_per_query`，查询数取 `ceil(records / 100)`（至少 1），这是保守上界假设，定义未核对，见 live 登记表 §40，准入上界与结算同一公式，结算标记 Estimated。② img（E-P5T22-2）：Imagen 经发布者路径 `models/{model}:predict`（`imagen-` 前缀，发布者必须是 google），请求体 `instances[{prompt}]` 与 `parameters{sampleCount, aspectRatio}`，`sampleCount` 恒显式发送（缺省 1，范围 1 至 4，页面写明），所以准入上界 `n` 与实际请求一致。`size` 只接受化简后恰为 `1:1`、`3:4`、`4:3`、`16:9`、`9:16` 的像素尺寸并映射为 `aspectRatio`，其余拒绝，`quality`、`style` 等其他参数走参数矩阵（Reject 拒绝，Drop 丢弃）。响应 `predictions[{bytesBase64Encoded, mimeType, raiFilteredReason, prompt}]`，被安全过滤的预测没有字节，不计数，全部被过滤是 ContentPolicy，一个都没有是 malformed，`prompt`（提示词增强后的文本）回填 `revised_prompt`。计费按返回的图片数，单位 `ImageCount{auto,auto}` 对应目录的平价 `output_cost_per_image`，标记 Estimated。目录没有 `vertex_ai/imagen-*` 条目，所以未配置覆盖价时准入以 `price_missing` 失败，不发明价格。edit 与 variation 一律 BadRequest 拒绝。③ 未实现（E-P5T22-3，问题见 live 登记表 §40）：Imagen 编辑（`imagen-3.0-capability-001`，文档标注该模型 2026-06-30 下线，替代为 `gemini-2.5-flash-image` 的 generateContent 图像输出，不属于 predict 形态）、stt 与 tts（Speech-to-Text 与 Text-to-Speech 是独立服务与主机，部署参数与令牌范围未裁定）、ocr（Vertex 上的 Mistral OCR 页文档当前 404，Document AI 是处理器形态，两者线格式与计页字段都未核对）、字符计价聊天（`TextCharsIn` 没有生产者，Vertex 响应不含可计费字符数的字段，待裁定以请求文本字符数估算还是视为不可界定）。


**实现期回写（P3，计划 D7、D28、E-T10-1 ⑤、E-T11-1、E-T11-2）** **[设计方决定]**：① `image_input` 只有 `unbounded | per_image_tokens:<n>` 两种形态，无法表达 OpenAI 按模型与 `detail` 变化、Anthropic 按分辨率档位的规则。openai、anthropic 是原生适配器，不受影响，compat 样板的 `image_input` 全部为 `unbounded`，该形态够用，扩展形态随需要的 spec 一起加。② 输出上限参数名按协议声明为 `[params.<p>] output_cap`，经 `ValidatedSpec::output_cap_param(protocol)` 暴露，发往上游的 `max_tokens`（或该协议的上限参数）一律用收紧后的输出上界，不用客户端原值（D7，附录 A.3.3.1 的 D-T4 行）。③ `[cost_bound]` 能表达矩阵中的 `Unboundable` 格：推理 token 不计入输出上限、server tool、文件或 PDF 输入。④ 内置 spec 的 `(spec_id, spec_hash, content)` 在激活价格目录版本时同事务写入 `catalog_provider_specs`，运行时只用与该版本 hash 一致的 spec，不一致则该 deployment 为 `Unboundable` 并记 ERROR（D28，`adr_032`）。

#### 7.4.3 加载期校验

spec 在内置构建测试与运行时加载时执行同一个纯函数 `validate(spec) -> Result<ValidatedSpec, Vec<SpecError>>`，任一错误整份 spec 拒绝：

1. **结构**：`serde(deny_unknown_fields)`；`schema_version` 已知；`id`、别名格式合法，且与全部内置及已加载 spec 的 id、别名不冲突（追加 spec 不得遮蔽内置 id）。
2. **URL**：`base_url` 必须是 `https`；`http` 仅当 `allow_private_network = true` 且 `trust = builtin`。路径与 query 中不得出现除 `{key}` 外的占位符；`{key}` 只允许出现在 `auth.format`。
3. **鉴权**：`auth.header` 与 `static_headers` 的头名不得重复；`static_headers` 不得包含 `authorization`、`api-key`、`x-api-key`、`cookie`、`proxy-authorization` 及 `x-litellm-*`，值不得匹配 secret 形态（长度 ≥ 20 的高熵串）。
4. **参数**：`supported`、`renames`、`clamps`、`fixed`、`model_rules` 中的参数名必须属于 `litellm-protocol` 对应协议类型的已知字段集合；`renames` 的目标不得与另一支持参数冲突；`n` 不得出现在任何会导致静默丢弃的位置（§7.2）；输出上限参数（`max_tokens` 及其改名）必须在支持表中，否则 `output_cap_enforced` 只能为 false。
5. **用量**：`usage.mapping` 必须是 domain 已注册的映射表 id；`source = estimated` 时对应协议的 `stream_usage` 只能是 `none`。
6. **错误**：`errors.rules[*].class` 必须是 `UpstreamError` 的类别；同一 `(status, body_contains)` 只能出现一次。
7. **结算契约**：`proven_zero` 只能含 4xx；`proven_zero_5xx` 非空时必须有 `contract_evidence` 且 `trust ∈ {builtin, attested}`；`408`、`499` 与任何提交点之后的错误不得列入（这些情况上游可能已执行）。
8. **费用上界**：`cost_bound` 每个已声明协议都必须可求值：`input = count_tokens` 要求 spec 声明了 count_tokens 路径；`input = tokenizer:<name>` 要求 `infra-tokenizer` 内置该 tokenizer；`output_cap_enforced = false` 时该 spec 标记为"不可界定"，引用它的 deployment 在硬预算作用域下准入即拒绝（§8.2）。
9. **钩子**：`family = compat_quirks` 必须有 `quirks`，钩子声明支持的协议必须覆盖 spec 声明的协议；`compat_config` 不得有 `quirks`。
10. **模型规则**：glob 可编译；同一模型被多条规则匹配时按声明顺序，最后一条生效，校验报告给出重叠提示（不报错）。

校验通过后计算 `spec_hash = sha256(canonical TOML)`。**[设计方决定]** 结算契约与费用上界规则属于"随价格版本化的上界规则表"（§7.2），因此 `catalog_versions` 同时保存当时生效的全部 spec 的 `(id, spec_hash, 内容)`；billing operation 固定的 `price_version` 因此也固定了 spec 契约，结算与事后核对可完整重算。

#### 7.4.4 差异钩子

```rust
/// infra-providers-compat::quirks。钩子只做协议层改写，不接触计费、限流、路由。
pub trait CompatQuirks: Send + Sync {
    fn id(&self) -> &'static str;
    fn protocols(&self) -> ProtocolSet;
    /// 改写上游请求体与头；返回改写报告（改了哪些字段），写入 trace，有损项进入 lossy 计数
    fn rewrite_request(&self, cx: &QuirkCx<'_>, req: &mut UpstreamRequest) -> Result<QuirkReport, QuirkError> { Ok(QuirkReport::NONE) }
    fn rewrite_response(&self, cx: &QuirkCx<'_>, resp: &mut UpstreamResponse) -> Result<QuirkReport, QuirkError> { Ok(QuirkReport::NONE) }
    fn rewrite_chunk(&self, cx: &QuirkCx<'_>, chunk: &mut UpstreamChunk) -> Result<ChunkAction, QuirkError> { Ok(ChunkAction::Keep) }
    /// 在 spec 的 errors.rules 之前执行，返回 None 时回落到 spec 规则
    fn classify_error(&self, cx: &QuirkCx<'_>, status: u16, headers: &HeaderMap, body: &[u8]) -> Option<UpstreamErrorClass> { None }
    /// 解析 spec.usage.extras 指向的专有用量字段
    fn usage_extras(&self, raw: &RawValue) -> Result<UsageExtras, QuirkError> { Ok(UsageExtras::default()) }
    /// 需要按模型计算 URL 时（baseten dedicated、clarifai、cloudflare account），结果仍经 UrlPolicy 与凭证 origin 绑定校验
    fn resolve_url(&self, cx: &QuirkCx<'_>, endpoint: Endpoint) -> Option<Url> { None }
}
```

- 注册表是编译期静态表（`phf` map），id 与 spec 中的 `quirks` 一一对应；附录 A.1 中"有差异"的 50 个 provider 各有一个钩子模块（变体共享父 provider 的模块）。
- 钩子不得：新增支持表之外的参数（校验在钩子之后再执行一次参数支持检查）；改写 `usage` 的归一化语义（只能通过 `usage_extras` 增加专有字段）；绕过 `UrlPolicy`。
- 鉴权流程（OAuth device、client credentials、IAM）不在钩子中实现，由 `credential_kind`（§7.3.5）对应的凭证提供者实现，钩子只读取已解析的令牌。

#### 7.4.5 结算契约与费用上界在 spec 中的含义

| spec 字段 | 进入哪条规则 |
|---|---|
| `settlement.proven_zero` / `proven_zero_5xx` | §8.7.1 `ProvenZero`：提交点之前收到列出的状态码，settled 0 |
| 未列出的状态码 | 提交点前：`Unknown`（进入 uncertain，保留预占）；内置 spec 按 provider 文档列全，追加 spec 默认只有 4xx 集合 |
| `protocols.*.stream_usage = none` 或 `usage.source = estimated` | §8.7.1 `ContractEstimated` |
| `cost_bound.*` | §7.2 `CostBoundProvider::bound` 的通用实现 `SpecCostBound`；钩子不能修改上界 |
| `output_cap_enforced = false`、`image_input = unbounded` 遇图片输入 | `Unboundable`，硬预算作用域下准入拒绝 |

`SpecCostBound` 计算：输入上界按 `cost_bound.input`；输出上界为网关实际下发的 `output_cap_param × n`（客户端未给时按 `default_output_cap` 注入，注入值写入上游请求，不只是估算）；reasoning 计入输出上界；独立计费单元（web search 次数等）按 `server_tool_counts` 与请求中声明的工具上限界定，无法界定时 `Unboundable`。

**实现期回写（P3，计划 D7、E-T10-1 ③⑤、E-T11-1、E-T11-2、E-T21-1）** **[设计方决定]**：① `cap × n` 的乘数按协议确定：`FrozenRequest.n` 定义为上游 choices 数，含 Gemini `candidateCount`、OpenAI tc 的 `best_of` 与数组 prompt，推理 token 不计入输出上限的 provider（xai）不能只看 `output_cap_param`。② 输出上限解析链为客户端值，其次 group 默认，其次 spec 的 `default_output_cap`，其次目录上限，由 domain 唯一的 `output_cap` 解析后写到按协议的参数名下，且断言上界等于实际发送的上限。Bedrock 的 `maxTokens` 与 ollama 的 `num_predict` 缺省分别为模型最大值与无限，网关必须注入 `default_output_cap`，这是这两家硬预算的前提。together 的 `context_length_exceeded_behavior` 固定为 `error`。③ 推理 token 是否计入输出上限"未声明"的 provider，开启推理的请求在硬预算作用域下得到 `Unboundable`（402 `cost_unbounded`，失败关闭，§17），无硬预算时不受影响；文档缺失的格（azure_ai chat 参考页 404，Azure 侧 resp、tc）保守记 `output_cap_enforced = false`，Part B 录制时复核。④ Responses 请求带 `prompt`、`previous_response_id` 或 `conversation`（引用服务端存储、网关不可见其中的文件与 server tool）时，若 spec 的 `server_tools` 或 `file_input` 为 Unbounded，`SpecCostBound` 返回 `Unboundable`。⑤ 不可界定的调用对适用的全部预算作用域（含 tag 与 end user）的硬预算一并拒绝（E-T21-1 M4）。

#### 7.4.6 运行时追加 spec

- 来源：引导配置 `providers.spec_dirs`（§8.12）。启动与文件变更时加载；单个文件校验失败只拒绝该文件并告警，保留该 id 的上一个有效版本（last-good），不影响其他 spec。
- **只有 platform_admin 能追加 spec**（部署引导配置即是平台运维权限）；组织管理员不能追加 provider，只能在已有 spec 上创建私有 deployment。
- 追加 spec 的限制（防止绕过 CostBound 与结算契约）：
  - `trust` 只能是 `unverified` 或 `attested`；不得声明 `allow_private_network`；不得引用钩子（`family` 只能是 `compat_config`）；不得遮蔽内置 id 或别名。
  - `unverified`：`output_cap_enforced` 一律按 false 处理（spec 中的声明只是未经证实的主张），因此在硬预算作用域下不可用；`proven_zero_5xx` 必须为空。
  - `attested`：platform_admin 通过管理 API `POST /admin/v1/provider-specs/{id}/attestations` 对**具体 `spec_hash`** 签署证明，附 `contract_evidence`（上游文档链接、核对日期、原文摘录）。证明写审计日志；spec 内容变化即 hash 变化，证明自动失效，回到 `unverified` 行为。
  - 超出契约的上游用量（实际输出 > 下发上限等）照 §8.2 处理：如实记账、告警、暂停该 deployment 的硬预算准入，并把该 spec 的证明标记为"违约待复核"。
- 引用失效：deployment 引用的 spec 被删除或校验失败且无 last-good 版本时，该 deployment 置为 disabled 并告警，不静默改用其他 provider。
- 追加 spec 的模型价格不来自 spec：价格来自目录或 deployment 的价格覆盖（§8.8），缺价按 §6.4 的 `price_missing` 规则处理。

- **实现期回写（P5 Task 12，E-P5T12-1 至 E-P5T12-4）**：① 加载器位于 `infra-providers-compat::spec_loader`，不在 `app`（`app` 不依赖适配器 crate，校验器与 `KnownIds` 在 `infra-providers-core`）。追加限制由 `validate_appended` 强制：`trust = builtin` 与 `family != compat_config` 各有专属错误，`allow_private_network`、原生服务实现、`proven_zero_5xx` 沿用 `validate` 的既有规则，id 与别名遮蔽走 `KnownIds`（含本次加载中先到的追加 spec，按文件路径排序先到先得）。② `unverified` 的"`output_cap_enforced` 一律按 false"在 `ValidatedSpec::unattested` 落实：改写已校验 spec 的 `cost_bound.output_cap_enforced` 为 false、清空 `proven_zero_5xx`、信任置 `unverified`，`hash` 仍是文件原文的规范化 hash，因此费用上界与结算的所有读取点自动一致。声明为 `attested` 但 `is_attested(id, hash)` 为假的 spec 同样按此降级而不是拒绝加载。③ last-good 以文件为键。读不了的目录整体保留其下已加载的 spec，不当作删除；文件被删除、改 id 或校验失败且无 last-good 时，其 id 与别名进入 `LoadReport.unavailable`，`deployments_to_disable` 给出需置 disabled 的 deployment，绝不改用其他 provider。加载报告只含路径、行号、规则名与普通 id，不含文件内容（解析器消息会引用原文，故只保留行号），符号链接与非常规文件、超过 256 KiB 的文件一律拒绝。④ 违约：超出契约的用量已由结算按 R8 记账、告警并写 `deployment_contract_pauses`（硬预算准入暂停）。`app::providers::attestation::flag_breached_attestations` 把暂停集合中 deployment 所运行的 attested spec 的证明标记 `breach_flagged_at`，被标记的证明不再计入 `is_attested` 与 `attested_hashes`，spec 在下次加载时按 `unverified` 服务，重新签署同一 hash 即视为复核并清除标记。证明与标记的写入与其 `audit_log` 行同事务。

#### 7.4.7 deployment 对 spec 的覆盖

deployment 可以覆盖的只有：`base_url`（仅当 `base_url_override = deployment`，经 UrlPolicy 与凭证 origin 绑定）、`extra_endpoints`（7.3.3）、参数支持表的**收窄**（`params_remove`）、`forward_headers` 白名单（§8.4.1）。不能放宽结算契约、费用上界或参数支持表；放宽只能通过修改 spec（内置走发版，追加走 7.4.6）。**实现期回写（P3，计划 D45）** **[设计方决定]**：embeddings 的 deployment 级收窄为 `DeploymentParams.embeddings_max_batch: Option<u32>`，只能小于等于适配器 `Capabilities.max_batch`（只允许收窄，不放宽契约），用于让某个 deployment 以更小的批（例如 1）调用，使 §11 的"embeddings 2048 条经 `max_batch = 1` 的 provider"行可配置。

### 7.5 网关级桥接矩阵

§7.1 的桥接原则在本节展开为全部七个对话类协议的矩阵，是桥接可达性的唯一权威表。

#### 7.5.1 规则 **[设计方决定]**

- **R1 原生优先**：deployment 原生支持客户端协议时不桥接。
- **R2 外围协议不作为桥接目标**：`text_completion`、`generateContent`、`interactions`、`a2a` 是外围协议，只作为源协议参与桥接。原生协议是外围协议的适配器，必须同时实现一个核心协议（chat、messages、responses 之一）：gemini/vertex_ai 实现 chat（旧系统即如此，`vertex_ai/gemini/vertex_and_google_ai_studio_gemini.py`）；A2A 类适配器实现 chat（`a2a/chat/transformation.py`）；只有 prompt 接口的 provider（replicate、petals、triton、predibase、nlp_cloud、sagemaker TGI、legacy completions 模型）在适配器内用 deployment 配置的 `prompt_template` 实现 chat（旧系统 `litellm_core_utils/prompt_templates/factory.py`）。适配器内的这类实现计入适配器能力声明（例如"chat：不支持 tools"），不算桥接，因此一次调用仍最多一个桥接器。
- **R3 单跳**：一次调用最多经过一个桥接器（沿用 §7.1）。
- **R4 目标选择**：deployment 原生支持多个核心协议时，按下表的源协议偏好选目标（损失最小者优先），选择结果写入 trace：

| 源协议 | 目标偏好（左优先） |
|---|---|
| chat | chat → responses → messages |
| messages | messages → responses → chat |
| responses | responses → messages → chat |
| text_completion | text_completion → chat → responses → messages |
| generateContent | generateContent → chat → messages → responses |
| interactions | interactions → responses → messages → chat |
| a2a | a2a → chat → messages → responses |

- **R5 有损拒绝**：桥接器对每个源字段给出 `Exact`、`Mapped`、`Lossy`、`Unsupported` 之一。`Unsupported` 字段按 deployment 的 `unsupported_params`（§7.1）处理：`reject` 返回 400 并给出字段名，`drop` 丢弃并写 `x-litellm-dropped-params`；`Lossy` 字段照常转换，写 trace 与 `litellm_bridge_lossy_total{bridge, field}` 指标。§7.1 的"对话中途有损跨协议 fallback 默认禁止"对全部桥接器生效。

#### 7.5.2 矩阵（行 = 客户端协议，列 = 目标协议）

| 源 \ 目标 | chat | messages | responses | text_completion | generateContent | interactions | a2a |
|---|---|---|---|---|---|---|---|
| chat | 原生 | B1 | B2 | R2 | R2 | R2 | R2 |
| messages | B3 | 原生 | B4 | R2 | R2 | R2 | R2 |
| responses | B5 | B6 | 原生 | R2 | R2 | R2 | R2 |
| text_completion | B7a | B7b | B7c | 原生 | R2 | R2 | R2 |
| generateContent | B8a | B8b | B8c | R2 | 原生 | R2 | R2 |
| interactions | B9a | B9b | B9c | R2 | R2 | 原生 | R2 |
| a2a | B10a | B10b | B10c | R2 | R2 | R2 | 原生 |

共 18 个桥接器，全部位于 `app::bridge`，每个是一对纯函数（请求方向、响应与流方向）加有损字段表。provider 适配器不包含任何跨协议桥接代码，新增 provider 只需声明原生协议，桥接可达性由矩阵自动推导。

旧系统对应实现（用于有损字段表的核对，不复用代码）：

| 桥接 | 旧系统实现 |
|---|---|
| B1 chat→messages | provider 侧：`litellm/llms/anthropic/chat/transformation.py`（Anthropic 适配器自带） |
| B2 chat→responses | `litellm/completion_extras/litellm_responses_transformation/` |
| B3 messages→chat | `litellm/llms/anthropic/messages/adapters/` |
| B4 messages→responses | `litellm/llms/anthropic/messages/responses_adapters/` |
| B5 responses→chat | `litellm/responses/litellm_completion_transformation/` |
| B6 responses→messages | 旧系统为 B5 后接 B1 的链式调用，新系统改为直接桥 |
| B7 text_completion→* | `litellm/main.py` 的 `text_completion`（prompt 转 messages），`litellm/llms/base_llm/bridges/completion_transformation.py` |
| B8 generateContent→* | `litellm/google_genai/adapters/` |
| B9 interactions→* | `litellm/interactions/litellm_responses_transformation/` |
| B10 a2a→* | `litellm/a2a_protocol/litellm_completion_bridge/` |

旧系统中多数"源→非 chat 目标"组合是经 chat 的链式转换实现的（例如 generateContent 请求打到 responses-only 模型）。新系统用直接桥覆盖这些组合，避免链式损失叠加。

#### 7.5.3 各桥接器的有损字段表

只列非 `Exact` 的字段；`Mapped` 为可逆映射，`Lossy` 为信息丢失但可继续，`Unsupported` 按 R5 处理。

**B1 chat → messages**

| 字段 | 处理 |
|---|---|
| 多条 `system`/`developer` 消息 | Mapped：合并为 `system` 块数组；对话中段的 system 按目标模型能力转为 system 块或带标记的 user 文本（旧系统 `anthropic/messages/native/mid_conversation_system.py`），后者为 Lossy |
| `max_tokens`/`max_completion_tokens` 缺省 | Mapped：messages 必填，按目录 `max_output_tokens` 注入（与 CostBound 使用同一值） |
| `n > 1` | Unsupported，且不允许 drop（§7.2） |
| `logprobs`、`top_logprobs`、`logit_bias`、`seed`、`presence_penalty`、`frequency_penalty` | Unsupported |
| `response_format: json_schema` | Mapped：目标支持原生结构化输出时直接映射，否则转为强制单工具调用并在响应中还原为 content（Lossy） |
| `tool_choice: required` / `none` | Mapped：`any` / 不发送 tools |
| `parallel_tool_calls: false` | Mapped：`disable_parallel_tool_use: true` |
| `reasoning_effort` | Mapped：按目标模型档位表换算 `thinking.budget_tokens`（§7.1） |
| `stop`（>4 个） | Lossy：截取前 4 个 |
| `user` | Mapped：`metadata.user_id` |
| `image_url`（http） | Mapped：目标接受 URL 源时直接传，否则网关取图（§8.4） |
| `audio` 输入、`input_audio` | Unsupported |
| 响应 `thinking` 块 | Mapped：`reasoning_content`；`signature` 放入响应扩展字段，只能回传给同一 provider 族（§8.3） |
| 响应 `stop_reason` | Mapped：end_turn→stop，max_tokens→length，tool_use→tool_calls，refusal→content_filter |

**B2 chat → responses**

| 字段 | 处理 |
|---|---|
| `messages` | Mapped：转为 input items；`tool` 消息转 `function_call_output` |
| `n > 1`、`logit_bias`、`presence_penalty`、`frequency_penalty`、`seed`、`stop` | Unsupported |
| `logprobs`/`top_logprobs` | Mapped：`include: ["message.output_text.logprobs"]` 与 `top_logprobs`，目标模型不支持时 Unsupported |
| `response_format` | Mapped：`text.format` |
| `max_completion_tokens` | Mapped：`max_output_tokens` |
| `reasoning_effort` | Mapped：`reasoning.effort` |
| `store` | Mapped：一律 false（§8.15） |
| 响应 reasoning item | Mapped：`reasoning_content`；`encrypted_content` 按 §8.15 的来源编码随响应扩展字段返回 |
| 响应 `refusal` item | Mapped：`message.refusal` |

**B3 messages → chat**

| 字段 | 处理 |
|---|---|
| `cache_control` | 目标 spec `content.cache_control = preserve` 时 Mapped，否则 Lossy（剥离，记录） |
| `thinking`（请求） | Mapped：`reasoning_effort` 档位表反向换算；目标无 reasoning 能力时 Unsupported |
| 历史中的 `thinking` 块与 `signature` | 同 provider 族 Mapped；跨族 Lossy（剥离，§7.1） |
| `top_k` | Unsupported（目标 spec 声明支持时 Mapped） |
| `stop_sequences` | Mapped：`stop` |
| `document`（PDF）块 | Mapped：目标支持 file content part 时；否则 Unsupported |
| `citations`、`search_result` 块 | Lossy：转为文本 |
| `tool_result` 中的图片 | Mapped：拆为 tool 消息 + 附加 user 图片消息（Lossy：位置语义） |
| server tools（`web_search_*`、`code_execution_*`、`web_fetch_*`）、`mcp_servers`、`container` | Unsupported；若该 group 启用了网关侧拦截插件（websearch / code interpreter interception，附录 A.3.1 拦截类）则由插件执行 |
| `metadata.user_id` | Mapped：`user` |
| 响应 `reasoning_content` | Mapped：`thinking` 块（无 signature，标记为不可回放） |

**B4 messages → responses**

| 字段 | 处理 |
|---|---|
| `thinking` ↔ `reasoning` | Mapped（预算换算 effort）；Anthropic `signature` 与 OpenAI `encrypted_content` 互不可转，历史中的此类项 Lossy（剥离） |
| `cache_control` | Lossy（OpenAI 自动缓存，无显式断点） |
| server tool `web_search_*` | Mapped：`web_search` 内置工具 |
| 其他 server tools、`mcp_servers` | Unsupported（`mcp` 工具由网关 MCP 能力承接时 Mapped） |
| `top_k`、`stop_sequences` | Unsupported |
| tool_use id | Mapped：按目标规范化并在响应中还原（§7.1） |

**B5 responses → chat**

| 字段 | 处理 |
|---|---|
| `instructions` | Mapped：首条 system |
| 内置工具 `web_search`、`file_search`、`code_interpreter`、`computer_use`、`image_generation` | Unsupported；`file_search` 在 group 绑定了网关 vector store 时由网关模拟（旧系统 `litellm/responses/file_search/emulated_handler.py`）为 Mapped；`mcp` 工具由网关 MCP 执行（旧系统 `litellm/responses/mcp/`）为 Mapped |
| `reasoning.summary`、`include`、`text.verbosity`、`truncation` | Lossy（目标 spec 声明 `verbosity` 时 Mapped） |
| `background` | Mapped：background 由网关执行（§8.18.4.1），对桥接透明 |
| `conversation` | 按 §8.18.4.6 处理 |
| 输入中的 `reasoning` item（含 `encrypted_content`） | Lossy（剥离；连续性域约束见 §8.3） |
| `max_output_tokens` | Mapped：`max_completion_tokens` 或目标改名 |
| 响应 | Mapped：chat choice 转 output items，`usage` 按 §6.4 |

**B6 responses → messages**

| 字段 | 处理 |
|---|---|
| `instructions` | Mapped：`system` |
| `reasoning.effort` | Mapped：`thinking.budget_tokens` |
| 内置 `web_search` | Mapped：Anthropic web search server tool（目标模型支持时） |
| 其他内置工具 | 同 B5 |
| `max_output_tokens` | Mapped：`max_tokens`（缺省时注入目录值） |
| `text.format` json_schema | Mapped：原生结构化输出或强制工具（同 B1） |
| `encrypted_content` reasoning | Lossy（剥离） |

**B7 text_completion → chat / messages / responses**

| 字段 | 处理 |
|---|---|
| `prompt` 为字符串 | Mapped：单条 user 消息（chat/messages）或单个 input_text（responses） |
| `prompt` 为字符串数组 | Mapped：按 §8.7 fan-out 拆为多个子调用，每个子调用独立 operation（`part_index`），按序合并为 `choices` |
| `prompt` 为 token 数组 | Unsupported |
| `suffix`（FIM）、`echo`、`best_of`、`logprobs`（整数） | Unsupported |
| `n > 1` | 目标为 chat 时 Mapped，其余 Unsupported |
| 响应 | Mapped：`choices[].text` 取 assistant 文本；reasoning 丢弃（Lossy） |

**B8 generateContent → chat / messages / responses**

| 字段 | 处理 |
|---|---|
| `contents[].parts` 的 `text`、`inlineData` | Mapped |
| `fileData`（`gs://` 或 File API URI） | Unsupported（网关无法按目标协议取回；https URI 经 UrlPolicy 取图时 Mapped） |
| `systemInstruction` | Mapped |
| `generationConfig.candidateCount` | 同 `n` 规则 |
| `generationConfig.topK` | 目标为 messages 时 Mapped，其余 Unsupported |
| `responseMimeType` + `responseSchema` | Mapped：`response_format` / `text.format` / 强制工具 |
| `thinkingConfig.thinkingBudget` | Mapped：thinking 预算或 effort 档位 |
| `safetySettings` | Unsupported（安全策略不可映射，不得静默忽略） |
| `cachedContent` | Unsupported |
| `tools.functionDeclarations` | Mapped |
| `tools.googleSearch`、`codeExecution`、`urlContext` | 目标为 responses/messages 且支持对应内置工具时 Mapped，否则 Unsupported |
| 响应 `thoughtSignature` | 不存在于非 Gemini 目标；不产生 |
| 响应 `usageMetadata` | Mapped：由 §6.4 归一化后的 Usage 反向生成 |

**B9 interactions → chat / messages / responses**

| 字段 | 处理 |
|---|---|
| `input`（turns / content） | Mapped |
| `previous_interaction_id` | Mapped：与 `previous_response_id` 同一机制，在 §4.2 第 2 步由网关存储展开（§8.15 的资源增加 `protocol = interactions` 标签） |
| `agent`（Gemini 托管 agent，如 deep research） | Unsupported（只有原生 interactions 目标支持） |
| `background` | Unsupported：interactions 的 background 只在原生 interactions 目标上以异步作业执行（§8.18.3 D 表） |
| 内置工具 | 同 B8 |
| 响应 | Mapped：outputs 由目标响应生成；旧系统 interactions 后台成本轮询（`litellm/interactions/background_cost_polling.py`）只在原生目标的 background 模式下需要，由 §8.18.6 的异步作业轮询承接 |

**B10 a2a → chat / messages / responses**

| 字段 | 处理 |
|---|---|
| `message.parts` 的 `text` | Mapped |
| `data` part | Lossy：序列化为 JSON 文本 |
| `file` part（bytes） | Mapped：图片/PDF 内容块；其他类型 Unsupported |
| `file` part（uri） | Mapped：经 UrlPolicy 取回 |
| `contextId` | Mapped：会话 id（§8.3 亲和键）；历史由 A2A 任务存储（§8.23）展开后交给桥接器 |
| `taskId` 续接、`input-required` 状态 | Mapped：任务状态只有 `completed`/`failed`（模型调用无中间态） |
| `pushNotificationConfig` | Unsupported |
| `message/stream` | Mapped：目标流转为 `status-update` 与 `artifact-update` 事件 |

**实现期回写（P3，计划 D18、E-T12-1、E-T13-1、E-T13-2、E-T13-3、E-T21-1 S2、E-T24-1，正式记录见 `adr_024`、`adr_027`）** **[设计方决定]**：
- **必然导致上游 400 的映射一律在请求方向修正**：对话中段的 system 轮按参考实现的放置规则处理，不得产生 `[user, system, user]`，也不得插入 `tool_use` 与 `tool_result` 之间；thinking 预算大于等于 `max_tokens` 时夹到 `max_tokens − 1`，`max_tokens` 不超过 1024 时去掉 thinking 并记 `Lossy`；发往 Anthropic 形目标的 tool id 不符合 `^[a-zA-Z0-9_-]+$` 时改写（加哈希后缀，同一请求内一一对应），B2、B4、B5 透传；开启 thinking 而历史含 `tool_use` 且 thinking 块已被剥离时去掉 thinking 记 `Lossy`；强制工具（结构化输出、`any` 或指定工具）与 thinking 同时出现时去掉 thinking 记 `Lossy`；非同族 provider 的 `file_id` 为 `Unsupported`；B2、B5 的推理参数以 `caps.reasoning` 为门；B4 的 web_search 检查能力并支持 `allowed_domains`、`user_location`。共享辅助 `sendable_thinking`：开启 thinking 时 `temperature ≠ 1`、`top_k` 去掉并记 `Lossy`，`top_p` 不在 [0.95, 1] 区间也去掉并记 `Lossy`（Anthropic 必然 400 的约束），B1 至 B10 统一受益。
- **空内容与工具选择**：无工具时不发 `tool_choice`（记 `Lossy`），`Named` 不在工具列表中返回 `Malformed`；不向 Anthropic 形目标发送空文本块与空 system 字符串（与 B1 一致）；空字符串不携带信息，assistant `content: ""` 与 `tool_calls` 同在时静默跳过，不记 `Lossy`，跳过后该消息无任何内容才记 `messages.content`，空白 system 记 `system`，空 messages 判定在共享的 `Turns::finish`，统一返回 `Malformed messages`。`store`、`includeThoughts`、`thinking_summaries` 未转发即标 `Lossy`，不得标 `Mapped`。
- **图片与 A2A**：§8.4 规定管道在第 5 步之前取图，桥接需要时把 http 图片内联为 data URL，桥接器的 `Unsupported` 只作兜底。A2A 桥接接收 `history: &[a2a::Message]`（由任务存储展开的历史，§8.23.7，P9 传入）；无 `kind` 的部分按参考实现视为文本，非字符串的 `text` 或 `kind` 在 `a2a::Part` 反序列化即被拒；B8、B10 带 `stream: bool` 参数（由端点或方法决定流式），code execution 与 URL context 一律 `Unsupported`，Gemini 无 id 的调用取 `call_<n>` 并经 `ToolIds` 配对。
- **`LossyReport` 的安全约束（E-T12-1 ⑥）**：以集合去重，最多记录 64 个名称，其余合并为 `extra.*` 并带 `omitted` 计数与被省略项中最差的 fidelity，名称限 64 字符 `[A-Za-z0-9_.-]`，否则记 `extra.invalid_name`（拒绝错误中的字段名同样清洗），`unknown()` 带路径前缀，防止 drop 策略下的未知键爆炸（5 万个未知键 5 s 内完成、报告不超过 65 项）。`OutputCapRequired` 与 `Malformed` 均映射 400，`BridgeUnavailable` 映射 501（§6.5）。
- **桥接需要时只排除该部署（E-T21-1 S2）**：候选需要桥接而桥接不可用时只排除该 deployment 并继续选择，不使整次调用失败。
- **管道接线（P5 Task 5c，用户裁定 2026-11-09）**：`app::inference` 在所选 deployment 的适配器原生不支持端点协议时，经 `Bridge::between(端点协议, Chat)` 取桥接器，只对端点声明 `serves_bridge` 的桥接（Messages 为 B3，Responses 为 B5）生效，其余候选只排除该 deployment。请求方向由 `to_chat` 产出 chat 请求并把 `LossyReport` 记入指标，响应方向（非流式、流式）由 `from_chat_response`、`from_chat_stream` 还原为端点自己的形态，提交点、断流处理与用量块仍属于端点。计费用量始终是 chat 适配器上报的用量。上游只带外上报用量时（`StreamItem::Usage` 而无 usage chunk），在桥接流末尾补一个 OpenAI 形态的收尾用量块（F-43-1），使客户端看到的用量与账本一致。B3 与 B5 不改写请求中的 tool call id，响应方向无需还原。`ModelCaps` 由目录 capabilities 推导（`ModelCaps::of_catalog`），推理预算档位表来自 `[bridge]` 配置段（`effort_budgets` 为全局表，`models.<名称>` 按模型覆盖，五档预算须正且不递减）。已原生提供 Responses 的 deployment 仍走 B4 与 B6，不在本接线范围。

#### 7.5.4 非对话类桥接

| 桥接 | 说明 |
|---|---|
| audio_speech → chat（音频输出模型） | `input`→user 文本，`voice`→`audio.voice`，`response_format`→`audio.format`（wav/mp3/pcm16 子集，其他 Unsupported），`speed` Unsupported。旧系统 `litellm/endpoints/speech/speech_to_completion_bridge/`。计费按 chat 的音频输出 token |
| SystemOne ↔ Decisions | 双向桥接，字段映射表逐字移植自 `litellm/decisions/call.py`，有 golden 测试（§8.23.3） |
| 其他（images、audio_transcriptions、embeddings、rerank、ocr、search、video） | 不桥接，只走原生 port；openrouter 等通过 chat 生成图片属于适配器内实现（`openrouter/image_generation/transformation.py`），不算桥接 |

#### 7.5.5 测试

每个桥接器的有损字段表即测试表：每行至少一条真实录制用例（§11），断言映射结果、有损计数与 R5 的 reject/drop 行为；R4 的目标选择与 R2 的适配器内 chat 能力声明各有独立用例。

## 8. 关键模块设计

### 8.1 认证（app::auth + infra）

- API key 格式为 `sk-<prefix8>-<secret32>`（base62）。已签发 key 的 DB 记录只存 `sha256(key)` 与 prefix，比较用常量时间。未签发的 pending_claim 及其过期、吊销记录没有 secret/hash/prefix，不能参与认证，约束见 §6.1
- 解析顺序（完整的认证方式链见 §8.21.8：virtual key → JWT → OAuth2 introspection → 认证 webhook，可信头只在来自可信代理时检查）：Bearer / `x-api-key` / `x-litellm-api-key` 头 → 查内存 `moka` 缓存（TTL 60s，容量可配）→ 回源 Postgres → 组装 `Principal{key, team, org, user, scopes, effective limits}`。
- 失效按 §8.12 的事务 revision 与 `LISTEN/NOTIFY` 执行。key/team/org 的已知变更可按 team/org 到 key 的反向索引精确驱逐；user、membership、grant 变更按 `user_id → key_ids`、`grant → org` 反向索引驱逐，无法精确定位时只清空受影响组织的 Principal 缓存（§8.12 的范围化 revision），不清空全部。LISTEN 断开立即清空缓存，重新订阅并全量加载完成前停止使用旧快照准入。正常传播延迟取决于通知与重载耗时，不能承诺最大延迟仅为通知延迟。漏通知由默认 60s 的 revision 校验兜底，重载失败或无法在配置的同步期限内确认版本时 ready=false 并拒绝新准入。管理操作按当前角色授权，不依赖过期的 Principal 角色
- 无效 key 防护：hash 不存在的 key 做短 TTL（10s）负缓存；按来源 IP 与 key 前缀统计认证失败，超过阈值返回 429，防止随机 key 洪泛回源 PG。
- **管理面 bootstrap 状态机**：`uninitialized` →（用 `master_key` 调用 `POST /admin/v1/bootstrap` 创建首个 `platform_admin` 用户）→ `initialized`。进入 `initialized` 后 `master_key` 自动降级为 **break-glass**：默认禁用，只有引导配置显式开启 `break_glass = true` 时可用，每次使用写审计并发告警事件。`master_key` 任何时候都不能调用推理。
- **管理调用的角色来源**：带 `admin:*` scope 的 key 以其 owner user 的当前角色执行（权限随用户角色变化）；Service 所有的 key 必须在创建时显式绑定一个角色，且不得高于创建者的角色。
- 管理 UI 登录方式：本地密码（argon2id）、OIDC（授权码 + PKCE）、SAML 2.0，以及 CLI 的 OAuth 登录（PKCE 与 device code，§8.27.1）；会话为服务端 session（Redis，§8.21.10）。SSO 首次登录 JIT 开户（§8.21.5）；IdP 组到平台角色/组织角色的映射存 DB 的 `identity_providers` 配置（唯一配置源，经管理 API 维护，§8.21），未映射的用户只获得登录资格、不获得任何角色。基于 cookie 的会话启用 CSRF 防护（双提交 token + `SameSite=Strict`）。

**实现期回写（P2，计划 D17、D18、D29、D35、E-T19-1 至 E-T19-7、E-T23-1）** **[设计方决定]**：
- **key 格式与比较（D18）**：两段均为 base62 随机字符，由 `SecretRng::fill` 的字节按拒绝采样映射（字节 `< 248` 取 `% 62`，否则丢弃）；hash = `sha256(完整 key 的 UTF-8 字节)`（32 字节，`bytea UNIQUE`）；认证以 hash 走唯一索引查找，取回后以常量时间比较再确认一次。格式不符的 token 直接 401，不回源 PG、不进负缓存。
- **Principal 缓存失效按组织（D17）**：凡影响 Principal 的写（key、team、org、project、membership、grant、ServiceAccount、user 状态）在同一事务 bump 受影响组织的 revision（user 变更 bump 该用户全部 key 与成员关系所在组织），按反向索引 `OrgId → key hash 集合` 清空这些组织的 Principal 条目；`All`（含 LISTEN 断开）清空全部；不做 key 级精确驱逐。快照落后于同步期限时认证返回 `NotReady`。
- **无效 key 防护（D35、E-T19-1、E-T19-3、E-T19-4）**：负缓存 TTL 10 s、容量 100 000；每来源 IP 与每 key 前缀各一个 Redis 滑动窗口计数（`authfail:{ip:<ip>}`、`authfail_prefix:{prefix:<prefix8>}`，复用作用域 Lua），超过 `auth.fail_threshold`（默认每分钟 20 次）返回 429 并不再回源 PG。来源 IP 的限速标记在 `authenticate`、`authenticate_admin`、`bootstrap` 中**最先**检查（先于解析与任何 master key 比较），每个格式不符的 token、每次 master key 比较失败都计入该 IP；key 前缀标记只作用于回源 PG 的路径（正缓存未命中之后），已缓存的合法 key 在其前缀被攻击时继续可用。Redis 出错时认证失败计数改用进程内计数（同一阈值、domain 分钟滑动窗口、拒绝的命中不计），不 fail-open；多实例时每实例各自计数。来源 IP 在 P2 取 socket 对端地址，可信代理头在 P6（§8.21.9）接入同一参数；HTTP 接线在 P10。
- **推理入口不比较 master key（E-T19-1、E-T19-2）**：推理认证从不与 master key 比较，master key 形状或非 `sk-` 的 token 与任何错误/未知凭证同为 401（去除 403/401 预言机）；管理路径保留比较（受 IP 限速）。推理认证对缺少 `inference` scope 的 key 返回 403，不入缓存，缓存命中时再次检查；准入的 `authorize(Inference)` 保留为第二层。master key 至少 32 字符：`Authenticator` 构造与引导配置加载（`[auth] master_key`，内联值或 `secret://` 引用解析后）都校验，不足即启动失败（退出码 2，只报键路径不报值）。
- **bootstrap 状态持久化（D29、E-T19-5）**：单行表 `bootstrap_state(id = 1, initialized_at, initialized_by_user_id)`，行不存在 = `uninitialized`（不用"存在 platform_admin"派生判定：管理员全部被降级后会退回 uninitialized，形成重新 bootstrap 的后门）。bootstrap 用例在一个事务中创建首个 platform_admin 用户、`platform-system` 组织与 team 和该行；事务的第一条语句是 `pg_advisory_xact_lock(job_lock_key("bootstrap"))`，随后检查 `bootstrap_state`，并发 bootstrap 排队后一律 409（不会因 email/组织名唯一冲突得到 400）。`initialized` 后 master key 只在 `break_glass = true` 时可用于管理调用，每次写 `audit_log` 与 `admin_audit` outbox 事件；bootstrap 同样带来源 IP。
- **引导配置（E-T23-1，23a 部分）**：`[auth]` 段（`cache_ttl`、`cache_capacity`、`negative_ttl`、`fail_threshold`、`break_glass`、`master_key`）；`Authenticator::run_invalidation` 与 EndUser 缓存的跟随任务在 `backlog_drain` 之后、配置重载循环之前订阅并启动，启动步骤名不变。`[billing]`、`[keys]` 段与 billing 后台循环的接线见 §8.12（E-T23-2）。
- **Principal 携带 key 级准入属性（E-T21-4）**：`Principal` 携带 key 的 `allowed_tags`、`default_tags`、`end_user_sources`、`priority_class`，以及 `membership`（覆盖该 key 的最具体成员关系；ServiceAccount 为 None），由 `PrincipalRepo::by_hash` 的同一查询读出（单一来源），随 Principal 缓存与按组织失效一起刷新。P2 的 key 写入（create/rotate/claim/lifecycle）都会同事务 bump 组织 revision；P10 的 key 编辑用例必须同样同事务 bump，否则这些字段会在缓存期内陈旧。
- **管理角色来源**：`admin:*` key 以其 owner user 的当前角色执行，master key 以 `MasterKey` 调用方身份与审计 actor 记录。

### 8.2 准入控制（Admission）

对请求涉及的每个作用域 `{key, project?, team, membership, org, end_user, tag*}`（project 仅当 key 属于某个 project 时出现）拒绝 blocked/expired 实体，模型权限取各层 allowed_models 的交集，空值继承上级，并为各实体实际配置的 `resource_budgets` 增加对应的模型作用域。插件改写和历史展开完成后才能估算、预占，fallback 必须重新检查目标模型与 deployment 的授权

**限流与并发**继续使用 Redis。每个作用域**一个** Lua 脚本，一次完成该作用域的 rpm、tpm、tpd 与并发许可的检查和预占（hash tag 保证同 slot 原子）；各作用域的脚本**并行发出**，任一失败时对已成功的作用域发补偿脚本。准入前段的 Redis 串行往返因此为 1 轮（加失败时的 1 轮补偿）。完成后的结算与并发释放同样每作用域一个脚本，用 pipeline 异步执行，不阻塞响应。补偿失败依赖窗口或租约过期恢复，并告警。

- `rpm/tpm/tpd` 使用滑动窗口计数器；`tpd` 按 UTC 日历日计。tpm 计入哪些 token 按作用域配置：`input`、`output` 或 `total`（默认 `total`）。
- TPM/TPD 预占完整输入与受限输出；`n > 1` 时输出部分按 `n` 倍预占。完成后结算差额：预占所在窗口仍在当前滑动范围内时回调该窗口；已滑出时只把正差额计入当前窗口，负差额丢弃（不产生负计数）。
- 并发许可使用独立 request token 和 TTL，按 TTL/3 续约，释放与续约均校验 token，防止释放其他请求的许可。
- `/v1/messages/count_tokens` 只计入 rpm，不计 tpm、并发与预算，不创建 billing operation。`/v1/utils/*`（附录 A.4.1）与 Gemini `countTokens`、`/v1/responses/input_tokens` 同此规则。
- **作用域、优先级配额与旧限流器的统一**：除上述作用域外，准入还支持 `model_group`（按 key/team/org/project 的模型级限额）、`agent_session`、`mcp_server`、`enqueued_tokens`（batch 已排队 token 额度，PG 记录随作业终态释放），以及 model group 级 `priority_reservation` 优先级配额（饱和阈值以上才执行）、`enforce = always | on_upstream_pressure`、`count_cache_read`。三代旧限流器（v1、v3、dynamic）到本节语义的逐项对照、响应头与 429 响应体、行为差异验收用例见附录 A.3.3.1。

**准入与结算事务的完整锁顺序**（所有写入入口必须遵守，防死锁）：① `billing_operations`（建立或读取幂等记录，批量时按主键排序；异步作业结算时先锁 `async_jobs` 行，§8.18.6.3）→ ② `org_end_user_quota`（仅新 EndUser 插入路径；实现期回写 D15/R1：已移出准入事务，由 `resolve_end_user` 独立事务持有，见本节末）→ ③ `budget_accounts`（按主键排序）→ ④ `free_quota_counters`（仅结算事务，按主键排序，§8.23.9）。实体创建事务（用户、组织、team）在实体行之后最后锁 `license_usage` 计数行（§8.17.9），不与上述计费事务交叉。新周期的账户行先按主键顺序执行 `INSERT … ON CONFLICT DO NOTHING`，再按同一顺序 `SELECT … FOR UPDATE`，避免 upsert 的隐式加锁顺序打乱固定顺序。

**硬预算**必须在 PostgreSQL 内原子检查并预占，不能关闭预占。主调用、附属 operation 与 fan-out part 在同一准入事务中批量预占（§8.18.1 的 `AdmissionBatch`），改写导致上界变大时以 `rebound` 追加预占（§8.18.8）。选定 deployment 后，repository 在同一事务中先建立或读取 operation 幂等记录，再按固定主键顺序锁定所有适用的 `budget_accounts` 行，验证最新策略版本以及 `settled + reserved + upper_bound <= hard_limit`，插入调用意图与各作用域的 reservation，并增加 reserved。任一作用域失败则整笔事务回滚，不调用上游。硬预算拒绝返回 402，限流或并发拒绝返回 429 及 Retry-After，持久化不可用返回 503。重复准入只读取已有 operation，不重复增加 reserved。配置更新也锁定相关账户并更新策略版本，降低额度到已用及预占之下时阻止新准入，不撤销已有责任

`upper_bound` 包括展开后的输入、输出、reasoning、cache 写入和其他启用的计费单元，使用该次调用固定的价格版本及可执行的 provider 上限。适配器能力矩阵必须按模型与模态注明上界依据，覆盖文本、图片、文件、工具 schema 与消息封装。必须将输出和工具调用等限制实际传给上游，普通 tokenizer 点估计不能充当硬上界。无法取得可信输入 token 上界时用已验证的上下文容量作保守上界，独立计费的图像、工具等单元仍须分别界定，仍无法界定费用的模型或功能在硬预算作用域下拒绝调用。桥接、fallback 或请求内容改变后重新计算，不能复用另一种输入或模型的上界。超出目录契约的上游用量仍如实记账并告警，暂停该 deployment 的硬预算准入，不把供应商违约隐藏为保证成立

每个 attempt 使用新的 operation_id 并重新预占。前一次调用已经产生或无法确认的费用不得转给下一次尝试抵扣。预算周期固定为根请求准入时的 UTC 周期，跨日流和重试在该周期结算，不能把释放与扣费分散到两个周期。未知费用一直占用原 reservation，恢复规则见 §8.7

软预算越线在结算事务中创建去重的 `BudgetAlert` outbox 事件（`dedup_key = (scope, period, threshold)`，阈值含 soft limit、85%、95%、100%，§8.22.2），同一作用域、周期和阈值仅创建一次（已被本节末实现期回写 D21 修订：dedup 只在行留在 outbox 期间生效，阈值线移动后可再次告警）。通知失败不影响已完成结算，不能用 Redis `SET NX` 代替可靠投递

Redis 故障时只有限流可显式配置 `fail_open`，此时降级为进程内近似计数（按 `limit ÷ 当前实例数` 估算单实例份额）并告警。并发上限默认 `fail_closed`，**只作用于准入**：Redis 不可用时拒绝新请求；在途请求的续约失败不取消调用，在许可 TTL 到期前继续执行，TTL 内续约恢复即无影响，避免一次 Redis 主从切换取消全部长流。硬预算和调用意图始终依赖 PG，PG 不可用或提交结果不明时不发送新的上游请求，不能被任何 `fail_open` 配置绕过。仅涉及允许降级的 Redis 功能时实例仍可 ready，否则拒绝对应请求

**实现期回写（P2，计划 D3、D4、D5、D6、D12、D13、D15/R1、D21、D34、D38、D39、R8、E-T10-1、E-T10-3、E-T17-1、E-T18-1、E-T22-1；正式记录见 `adr_017`、`adr_018`、`adr_020`、`adr_021`）** **[设计方决定]**：
- **事务语句结构固定（D3，adr_007 §1 上限，含 `BEGIN` 不含 `COMMIT`）**：准入 = `BEGIN` + S1（单语句 CTE 写/读 operation，含归档表围栏与 team 存活重查 `FOR KEY SHARE`，并在既有 INSERT 中设置 `lease_until`）+ S2（新周期账户 `INSERT … ON CONFLICT DO NOTHING`，按 id 排序）+ S3（`SELECT … FROM budget_accounts WHERE id = ANY($1) ORDER BY id FOR UPDATE`）+ S4（单语句 CTE：reserved、限额副本、`budget_reservations`）= 5 条，加锁后 1 条；无预算作用域时 2 条；重复准入在 S1 后直接提交。dispatch = `BEGIN` + 1 条 `UPDATE … RETURNING` = 2 条。结算 = `BEGIN` + S1（operation `FOR UPDATE`）+ S2（账户 `FOR UPDATE`，只在有计费预占需要结算或释放时执行）+ S3（单语句 CTE：账户、reservations、operation 终态、`spend_events`、`spend_rollups`、`billing_backlog`）+ S4（单语句 CTE：`event_outbox` 与契约暂停行，只在有行要写时执行）≤ 5 条，加锁后 ≤ 2 条；命中已归档 operation 的重放 = 3 条（S1 + 墓碑主键查询，不加账户锁）；部分已归档的混合批次 = 6 条（结算上限）。rebound 4/1，accrue 6/2。准入事务没有任何条件性额外语句（EndUser 不在其中，§6.1）。每个事务的 span 记录 `db.statements`、`db.statements_after_lock`、`db.lock_held_us`。
- **账户确定性 id（D4）**：`budget_accounts.id = domain::limits::account::account_id(AccountKey)`，即自然键规范文本 `"{scope_kind}|{scope_id}|{resource_kind|-}|{resource_id|-}|{period_type}|{YYYY-MM-DD}"` 的 sha256 前 16 字节（UUIDv8）。上文"新周期账户先按主键顺序 upsert、再按同一顺序加锁"因此可在插入前确定顺序。
- **策略副本规则（D5，修订上文"验证最新策略版本"与 §8.11.3"递增策略版本"）**：账户行携带 `hard_limit`、`soft_limit`、`policy_version`（所属实体的 `version`；EndUser 为 `end_user.version + organizations.version`）。准入在锁内比较：快照中的版本更高 → S4 同时写入新副本；否则以账户行为准（账户是锁内最新权威）。限额写入在同一事务内按 id 序锁定该实体当前周期的全部账户并刷新副本；降额到"已用 + 预占"之下时阻止新准入、不撤销已有预占（`settled + reserved` 可大于新 hard_limit，但不再增长）。残余窗口：配置提交后、某实例快照收敛前首次插入新周期账户时会写入旧副本，下一笔来自已收敛实例的准入即更正；快照收敛受同步期限约束（超期 ready=false 拒绝准入）。
- **周期锚点（D6、E-T22-1）**：根请求第一个准入事务以 `transaction_timestamp()` 为锚（写入 `period_anchor` 与 `event_at`），同一 `request_id` 之后的 attempt/part/slot 在 S1 内读取已有 operation 的 `period_anchor`；结算只读取 reservation 指向的账户与 operation 的 `event_at`，从不按当前时间重算周期或分区键。**唯一例外**：固定期间计提（`accrue`，如 PTU 按日固定成本）由调用方给出被计提那一天的 UTC 起点为锚点，预算周期与分区按该锚点确定，`event_at` 仍取 PG 时间；仓库校验锚点不晚于当前 PG 时间且不早于回溯窗口下限，否则 `InvalidBatch`（窗口外的重放因此返回 `InvalidBatch` 而不是已有结果，有意为之）。admit/settle 仍不接受调用方时间。
- **EndUser 独立事务（D15/R1）**：锁顺序 ② `org_end_user_quota` 不再出现在准入事务中，由准入之前的 `resolve_end_user` 短事务持有（§6.1）；两者不在同一事务，不与 ③ 交叉。
- **Lua 数值上限与单一算法（D12）**：Lua 只做原子封装，按 domain `ratelimit::{rotate, check}` 的同一整数公式（`previous × (L − t) + (current + cost) × L ≤ limit × L`）判定；Redis Lua 数字为 double，因此 `RateLimits` 上限为 `rpm`/`tpm`/`tpd` ≤ 10_000_000_000、`max_concurrency` ≤ 1_000_000，窗口固定 60 000 ms，所有中间值 < 2^53。`retry_after` 不在 Lua 中计算：拒绝时脚本返回该计数器的 `(previous, current, elapsed_ms)`，Rust 以 domain `check` 得出 `retry_after_ms`。窗口编号与 tpd 日期键（含结算）只取 Redis `TIME`，不读实例时钟（E-T18-1）。
- **Redis 键（D13）**：`rl:{<scope_kind>:<scope_id>}:{rpm|tpm}` 为 hash（字段 `w`、`cur`、`prev`，TTL 120 s）；`rl:{…}:tpd:<YYYY-MM-DD>`（UTC 日，TTL 2 天）；`conc:{…}` 为 ZSET（member = request token，score = 到期毫秒）；模型级限额作用域的 tag 为 `{<owner_kind>_mg:<owner_id>:<model_group_id>}`；优先级份额计数 `rl:{mg:<id>}:class:<label>:{rpm|tpm}` 与该 group 计数同 tag；迭代计数 `iter:{<org_id>:<session_id>}`（§9）。
- **模型级限额与限额类型（D38、D39）**：`LimitPolicy.resource_rates` 表达按 key/team/org/project 的模型级限额；`RateLimits.enforce = on_upstream_pressure` 时只在 deployment 有压力时执行，压力信号为 `hs:{deployment:<id>}:fail` 的分钟滑动估计 ≥ 1 次（§9；写入方在 P3，写入前恒为无压力）；`count_cache_read` 决定 `input` 口径是否包含 cache_read。
- **补偿与结算（E-T17-1）**：补偿所需的窗口随作用域授予结果携带；出错作用域若已取得并发许可，准入失败时幂等 `ZREM` 其许可。客户端超时但服务端已执行的脚本计数无法识别补偿，其膨胀以窗口（rpm/tpm 两分钟内）或 UTC 日（tpd）为界。group 容量、PTU 容量与输出上界链（`max_tokens` → group `default_max_output_tokens` → 上下文容量 → `Unboundable`）为 domain 纯函数（`admission::priority::{group_capacity, ptu_capacity}`、`cost::bound::output_cap`，E-T18-1）。
- **Redis 降级（D34，经 E-T21-2、E-T23-2 修订）**：`fail_open` 是**网关级**配置（`[ratelimit] fail_open`，默认 false），对全部限流作用域生效；作用域级开关需要扩展 `LimitPolicy`，推迟到出现需求的阶段（修订 D34 与上文"只有限流可显式配置"的作用域粒度）。该配置的唯一读者是准入编排，P2 没有调用方，因此**在 P3 随请求路径接线**（E-T23-2 修订 E-T21-2 的"23b 接线"）。开启时 Redis `Down`/`Timeout` 以进程内计数器 `LocalLimiter` 调用 domain `rotate/check`，限额 = `ceil(limit ÷ live_instances)`（`live_instances` 取实例心跳表的存活实例数，最少 1）；告警 WARN `ratelimit_degraded` 每服务每分钟至多一次，`ops` outbox 每实例每小时一行（`BillingRepo::alert`）。未开启时限流不可用为 503 `ratelimit_unavailable`。并发许可恒为 fail_closed，只作用于准入（503 `concurrency_unavailable`）。`LocalLimiter` 没有结算：降级期间 tpm 保持预占值（保守多计，以窗口为界，E-T21-6）。`upstream_pressure` 读取出错时按"有压力"执行（失败关闭）。

**实现期回写（P2，计划 E-T21-1、E-T21-3、E-T21-4、E-T21-5、E-T21-6）** **[设计方决定]**，准入编排 `app::admission::AdmissionService`：
- **顺序**：`is_admissible`（快照同步期限）→ `authorize(Inference)`（认证之后的第二层）→ tag 检查（下条）→ 作用域展开（不含 end user）的 blocked/expired 与模型权限 → EndUser 解析（§6.1）→ end user 作用域的 blocked 与策略 → 积压/契约暂停（`BacklogGuard`，内存判定）→ PTU 份额 → Redis 每作用域 Lua（第 3 步）→ PG 准入（第 5 步，经 `app::billing::to_port_batch` 转为 ports 批次）。被拒的调用方不创建 EndUser；PG 失败时补偿 Redis。
- **tag 信任（E-T21-4）**：`admit` 在 Redis 之前调用 domain `check_request_tags(请求 tag, key ∪ team allowed_tags, key ∪ team default_tags)`：未授权、属于其他 team 或未注册的 tag → 400 `tag_not_allowed`，不写 Redis 与 PG；key 与 team 的 default_tags **总是**附加（防止以不带 tag 的请求绕过 tag 预算），`!tag` 形式的豁免不计费。
- **team 存活重查（E-T21-3）**：准入 S1 的 CTE 内对 team 行 `FOR KEY SHARE` 并重查 `deleted_at`（同一语句，准入仍 5/1），已删除 → `AdmitError::TeamDeleted`，映射 403 `blocked`。
- **失败类别（E-T21-1 ②–④）**：`AdmissionFailure` 是 P3 错误码的唯一来源（`code()`）：429 `rate_limited` / `limit_is_zero`（载荷 `RateLimited(Box<RateLimitRejection>)`，`reset_at = 拒绝时刻 + retry_after`；配置为 0 的限额两者均为 `None`）；402 `budget_exceeded`、`cost_unbounded`（**实现期回写 P3，E-T10-1 ③、E-T24-1**：不可界定的调用在硬预算作用域下是 402，不是 400，与预算不足以 code 区分）；403 `blocked`、`expired`（过期与 blocked 同为 403，以 code 区分）、`model_not_allowed`、`forbidden`（授权拒绝、快照中已不存在的 org/team、EndUser `NotFound`；admit S1 复查发现 team 已删除时为 `AdmitError::TeamDeleted` → 403 `blocked`）、`end_user_capacity_exceeded`、`end_user_auto_create_disabled`；400 `tag_not_allowed`、`request_exceeds_ptu_share`；503 类（`unavailable()`）= `billing_backlog_exceeded` / `deployment_contract_paused`、`concurrency_unavailable`、`ratelimit_unavailable`、`persistence_unavailable`、`not_ready`、`lease_lost`；`invalid_plan` 为调用方缺陷（P3 映射 500 并记 ERROR）。`AdmitError::Billing` 与 `BillingError` 逐变体显式映射。HTTP 状态与响应体的写出在 P3 落地，见 §6.5 的实现期回写。
- **输出上界收紧（E-T21-5）**：`output_cap`（`max_tokens` → group `default_max_output_tokens` → 上下文容量 → `Unboundable`）的结果不超过已知的上下文容量，限流预占与费用上界都用收紧后的值；**[实现期回写 P3，D7、E-T21-5]** 发往上游的 `max_tokens` 一律用收紧后的输出上界（`AdmissionService::max_output` 的结果，按 spec 的 `output_cap_param` 改名，`max_tokens` 与 `max_completion_tokens` 同时出现时两者都收紧，fallback 组按其自身容量重新收紧），客户端值被收紧时写 trace `litellm.output_cap_tightened = true`，parity 用例 `chat_max_tokens_above_capacity_is_tightened` 记录与旧系统（原值透传）的差异（附录 A.3.3.1 的 D-T4 行）。
- **优先级 class 来源（E-T21-4）**：team 的 class 优先，其次 key 的 class；请求头降级由 P3 填入 `CallPlan.requested_class`，domain 只会降低 class（§8.24.8）。
- **续约起点与取消（E-T21-6）**：并发许可自 Redis 准入成功起由 `Ticket` 每 TTL/3 续约（覆盖 dispatch 之前的步骤）；PG 租约自 dispatch 起由 `LeaseKeeper` 续约，dispatch 之前由 `lease_ttl`（默认 600 s，须远大于 dispatch 前的最大时延）覆盖，超时由恢复循环取消 → `lease_lost`（失败关闭）。Redis 准入成功后立即挂上 drop 守卫：准入 future 被取消或 PG 准入失败时，由守卫在后台补偿计数并释放许可（唯一补偿调用点）；`Ticket` 未经 `settle`/`abandon` 被丢弃时记 ERROR 并在后台补偿（已 dispatch 则只释放许可，不写账本）。
- **超出契约上界的上游用量（R8、E-T10-1 ⑪）**：结算照实记账；domain `cost::bound::exceeds` 按上游上限族比较（不比较 requests 与 server-tool 次数），仅在 `Authoritative` + `metered` 契约 + 有 deployment 时判超额；超额时结算 S4 同语句写 `contract_overage` outbox 与 `deployment_contract_pauses`（语句数不变）；每实例 `BacklogGuard` 加载暂停集合，只拒绝带硬预算作用域的准入，直至 `clear_contract_pause`（无暂停时为无审计的 no-op；HTTP 在 P10）。
- **rebound（E-T10-1 ⑧）**：按账户 id 序逐账户核对限额副本，只追加上界的增量；拒绝降低上界、换价格版本或作用于已终态 operation。价格版本：账本拒绝标注为其他价格版本的成本，但 P2 没有覆盖价格簿，不校验调用方传入的 `Prices` 与入场版本一致，引入价格簿的阶段改为账本按 `PriceVersion` 自行解析（E-T10-3）。
- **软预算告警的真实语义（D21，修订上文"同一作用域、周期和阈值仅创建一次"）**：每次结算按 `crossed_thresholds(settled_before, settled_after, 当时生效的限额)` 判定，只要该次结算使 settled 从阈值线下方跨到上方就产生一条；阈值线随降额与 `adjustments` 移动，因此同一 `(scope, period, threshold)` 可在降额或调整后再次被跨越时**再次**告警。`dedup_key = budget_alert:<scope>:<period>:<threshold>` 只在行仍在 `event_outbox` 时抑制并发重复，排序器搬走后不再约束。P8 必须把去重迁到 `event_log` 并决定"限额变更后再次跨越"是否告警（§8.19.3）。
- **终审修复（实现期回写（P2，E-FR-1 ①④⑤⑦））** **[设计方决定]**：① 限额策略写入在一条语句内对 owner 与 resource 账户按账户 id 统一排序加锁，与准入、结算的锁顺序一致。④ 同一结算批次按每个操作自身的世代做 fencing，未 dispatch 的 reserved 操作按世代 0 判定（只在批次结算路径上，恢复接管仍按租约世代取消 reserved 操作）；结算时一并释放批次内未 dispatch 的预占。⑤ `AdmissionService::settle` 返回 `SettleError`：PG 未确认时为 `Retry`（保留 ticket、LeaseKeeper 与许可，可重试）；租约丢失后转为提交证据，仍无权威或部分证据的项以 `Uncertain` 报出；其他错误为 `Failed`。LeaseKeeper 在结算成功后才停止。⑦ 续约周期只从单一来源推导：并发许可续约取 `ConcurrencyLimiter::permit_ttl()`，PG 租约续约 = `BillingRepo::lease_ttl() / 5`；`AdmissionConfig` 不再单独配置 `permit_ttl` 与 `lease_renewal`，续约周期不可能长于 TTL。

### 8.3 Router（app::router）

- **策略**：`weighted_random`（按权重/容量）、`least_busy`（在途数）、`lowest_latency`（EWMA 时延 / TTFT）、`usage_based`（剩余 rpm/tpm 容量最大）、`lowest_cost`。另有过滤器：`tags`（请求 tag 匹配 deployment tag）、`region`、`context_window`（预估 token 超窗口的 deployment 剔除）、`protocol`（无原生协议且无直接桥接的剔除，§7.1）。
- **候选选择流程**（唯一顺序，ADR-017）：① 授权过滤（当前 principal 可用的 deployment）→ ② **连续性域限制**（见下，有约束时只保留同域 deployment）→ ③ enabled / cooldown / 容量过滤 → ④ 协议、tags、region、context_window 过滤 → ⑤ 亲和 → ⑥ 策略选择。
- **连续性域（continuity_domain）与钉选**：请求历史中含只能在特定上游身份下回放的状态时，候选集限制在同一连续性域内，而不是钉死单个 deployment：
  - 加密 reasoning（`reasoning.encrypted_content`）绑定上游 OpenAI/Azure **账户**：连续性域 = 产生它的 credential（同一凭证的多个 deployment 都可用）。
  - Anthropic thinking `signature`：可在同一 provider 族内回放（Anthropic 直连、Bedrock、Vertex 上的 Claude 签名互认按适配器契约表声明），连续性域 = provider 族。
  - 域内没有可用候选（全部冷却或禁用）时，先在剩余 `ttft` 预算内等待最早恢复时间，仍不可用再按 group 配置执行 `strip`（剥离这些 item 后按正常候选集路由，记录有损）或 `fail`（默认，409 `PinnedTargetUnavailable`）。
  - 依据：`litellm/router_utils/pre_call_checks/encrypted_content_affinity_check.py`；来源编码格式见 §8.15。
- **亲和（affinity）**：为提升上游 prompt cache 命中率，group 可开启亲和，亲和键可选 `key`、`session`（请求头 `x-litellm-session-id`）或 `prompt_prefix`（前 N 个 message 的 hash），映射 `亲和键 → deployment` 存 Redis，TTL 可配（默认 5 分钟）。亲和读取与第 3 步限流脚本**并发发出**（**[实现期回写 P3，D21]** 两个不同 port 的调用经 `tokio::join!` 并发，分别是 `HealthStore::affinity_get` 与 `RateLimiter::admit`，而不是同一个 pipeline 对象，串行往返仍为 1 轮，满足 §10；并发性在管道层观察）。亲和目标不在第 ③④ 步之后的候选集中时忽略亲和，并在选出新 deployment 后更新映射。
- **重试**：`RetryPolicy` 按 `UpstreamError` 分类配置次数与退避（指数 + 抖动，尊重上游 `Retry-After`）；每次重试可换 deployment。
- **Cooldown（单一模型：熔断器 FSM）**：每个 deployment 一个熔断器：`Closed`（healthy）→ `Open`（cooling_down，持续 `cooldown_secs`，默认 5s）→ `HalfOpen`（probing）→ 成功回 Closed，失败回 Open。FSM 的迁移函数与触发规则都在 **domain** 中实现（移植 `circuit-breaker` 的状态机部分），app::router 只负责读写共享状态。分布式语义：Open 状态与到期时间存 Redis 跨实例共享，本地缓存 1s 刷新；Open 到期后，实例必须用 `SET NX`（键 `probe:{deployment}`，TTL = 探测超时）取得**唯一**探测权才放行一个真实请求，未取得者视为仍在冷却（这一次 Redis 往返只在冷却到期时发生，计入 §10）。成功/失败计数先在本地累加，每秒批量上报 Redis。
- **触发规则**（domain 纯函数，按旧系统源码 `litellm/router_utils/cooldown_handlers.py:480-555` 逐条核实，并有测试表）：
  - 定义：`single` = group 内只有一个 deployment 且没有路由备选；`lone` = `single` 且没有 fallback 组。
  - **规则 0（前置过滤，实现期回写 2026-11-01，依据 `litellm/router_utils/cooldown_handlers.py:257` `_is_cooldown_required`）**：状态码不是 401、402、404、408、429 的 4xx 以及连接错误，一律不触发冷却，也不进入下列规则。
  - 未配置 `allowed_fails` 时，按顺序判定，命中即熔断：
    1. `single` 且状态码 402 → **不**熔断；
    2. 429 且非 `single` → 熔断；
    3. 本分钟失败率 = 100% 且请求数 ≥ 1000 → 熔断（**对所有 deployment 适用**，包括 `single`）；
    4. 本分钟失败率 > 50% 且请求数 ≥ 5 且非 `single` → 熔断；
    5. 状态码不可重试（如 401、404）→ 熔断（`single` 同样适用）；
    6. 否则不熔断。
  - 配置了 `allowed_fails`（deployment 级优先于 group 级）时：`lone` 且该错误类型没有配置 → 不熔断；否则本分钟失败数 > allowed_fails 时熔断。
  - **租户归因**：可归因于请求本身的错误（`BadRequest`、`ContextWindow`、`ContentPolicy`、413）不计入失败率；失败率统计按 `(deployment, org)` 分桶，单个组织的失败占比超过 80% 时只对该组织生效（该组织的后续请求视为该 deployment 冷却），不触发全局熔断，避免单个租户构造超时或超大请求让共享 deployment 对所有租户停用。
- **全组不可用**：候选集为空（全部 cooldown 或 disabled）时，不再等待，直接进入 fallback；没有 fallback 时返回 429（全部因限流熔断）或 503（其他原因），`Retry-After` 取最早恢复时间。依据：`litellm/router.py:17054`。
- **K8s Service endpoint**：deployment 的 endpoint 为 `K8sService` 时，Router 选中的是 deployment，连接层再按 round-robin 或会话亲和（rendezvous hashing，`attempt_index` 作为重试序号）选 pod，熔断仍按 deployment 维度计（§8.14.1）。
- **通配 deployment** 的熔断键为 `(deployment, captured_model)`，上游对单个模型的 404/400 不会让整个通配 deployment 冷却（§8.4.2.3）。
- **共享健康态的存储与接口（实现期回写 2026-11-03，E-T15-1）**：`HealthStore::report(&[HealthReport])` 每秒批量上报，`HealthReport` = 键（`HealthKey { deployment, captured, org }`）+ 本次间隔内的 `MinuteStats` 增量 + 去重后的失败样本（status、class、single、lone、allowed_fails、cooldown）+ 可选探测结果；样本是 `should_cooldown` 的必需输入，仅有计数不足以判定。Lua 只做原子封装（分钟计数、按期望状态比较并设置、探测权），迁移判定全部由 domain（`should_cooldown`、`cooldown_scope`、`transition`）给出；所有时间取 Redis `TIME`。键均带 `{deployment:<id>}`（亲和键带 `{group:<id>}`）哈希标签，单脚本单槽位：

  | 键 | 用途 | TTL |
  |---|---|---|
  | `hs:{deployment:<id>}:state` | 部署范围熔断态（hash：`s` 1 冷却/2 探测，`until`，`cd` 冷却时长；健康 = 无键） | 冷却：到期时间 − 现在 + 1 h；探测：`cd` + 1 h |
  | `hs:{deployment:<id>}:state:cap:<sha256(captured)>` | 通配 deployment 按捕获模型的独立熔断态（§8.4.2.3） | 同上 |
  | `hs:{deployment:<id>}:state[:cap:…]:org:<org>` | 租户归因范围的熔断态（单组织失败占比 > 80% 时只写此键） | 同上 |
  | `hs:{deployment:<id>}:stats[:cap:…][:org:<org>]` | 当前 UTC 分钟的精确请求数与失败数（`m`、`req`、`fail`，换分钟即重置） | 120 s |
  | `hs:{deployment:<id>}:fail` | 上游压力：P2 滑动窗口计数器，仅经 P2 `pressure_key` 与窗口脚本写入，P2 `upstream_pressure` 读取（D39） | P2 窗口 TTL（120 s） |
  | `probe:{deployment:<id>}[:cap:…][:org:<org>]` | 探测权，与"冷却 → 探测"的状态迁移在同一脚本内原子取得 | 探测超时（`try_probe` 的 ttl） |
  | `aff:{group:<id>}:<sha256(亲和键)>` | 亲和映射（值为 deployment id；会话 id 不以明文入键） | 亲和 TTL（默认 300 s） |

  **用量读取（实现期回写 2026-11-03，E-T16-1）**：`HealthStore::usage(&[HealthKey])` 只读返回各键部署范围（通配 deployment 为其捕获模型范围，与组织无关）当前 UTC 分钟的 `MinuteUsage { requests, tokens }`（`hs:{deployment:<id>}:stats` 的 `req`、`tok`，换分钟即为 0，每个键一次脚本调用）；`HealthReport` 增加 `tokens`。`HealthView::read` 把状态与用量同批读取、共用 1 s 缓存，剩余 = 声明容量（`rpm`/`tpm`）− （共享已用 + 本实例尚未上报的增量）；未声明容量或剩余 > 0 时 `capacity_ok`，`usage_based` 按剩余 tpm 排序。
  `snapshot` 对带 `org` 的键返回部署范围与组织范围状态中限制更强者（冷却 > 探测 > 健康，两个冷却取较晚到期）。`try_probe` 只在该键所有非健康范围的冷却都已到期时才授予，部署与组织两个范围的探测权全有或全无。**探测过期规则**：处于探测态而探测键已过期（持有者崩溃或未上报）的范围，由下一次 `snapshot` 经 domain `ProbeExpired` 迁回冷却（沿用存储的 `cd`）；持有者迟到的结果因迁移非法被丢弃。探测请求返回请求可归因的错误（`BadRequest`、`ContextWindow`、`ContentPolicy`）说明上游存活，按探测成功关闭熔断。`HealthView::state` 为异步，本地缓存 1 s；store 出错时沿用上一次已知状态（无则健康，健康态为建议性），不可达只在每键可达性变化时记一次 WARN；上报失败的批次逐项尝试后丢弃、不重排（旧分钟的计数不得落入当前分钟）。
- **请求优先级与 provider 预算路由**：候选集为空时按请求级 `priority` 排队（Redis ZSET + 唤醒），provider/deployment/tag 预算窗口作为第 ③ 步的 `budget_window` 过滤器，二者的设计见 §8.24.8。
- **主动探活（可选）**：group 可开启后台探活，由 §8.16 的选主任务按间隔对 cooling_down 的 deployment 发最小请求，结果写入共享健康态；探活请求按真实调用计费并标记 `probe`，费用归属 deployment 的 owner：全局 deployment 计入 `platform-system` team，组织私有 deployment 计入该组织自动创建的 `org-system` team，作用域固定为 `probe`，不受租户预算约束但计入组织 spend。
  - **实现期回写（P3 Task 32，E-T32-1）** **[设计方决定]**：探活不经 `AdmissionService`（那是 key 请求的准入：需要 key/team principal，并会占用租户的 rpm 与并发许可，探活两者都不应占用），而由 `ActiveProbe` 直连 `BillingRepo`（`admit` → `dispatch` → `settle`）：`origin = system`、`OperationRole::Primary`、**空预算作用域**（不受租户预算约束，也不向任何租户预算计费）、资源为 group、归属由 `SystemTeamRepo` 取 deployment owner 的系统团队（全局 deployment → `platform-system`，org-private → 该组织 `org-system`，后者使用租户自己的凭证，费用计入组织 spend）。账本里没有名为 `probe` 的作用域，D36 的"作用域固定 probe"在实现中即"空预算作用域 + `origin = system`"。成本上界取适配器的 `CostBoundProvider`（不可界定则不探活并记 WARN）。探活的健康键与请求一致（`deployment` + owner 的 `org`），org-private 的仅限该组织的冷却因此能被探活看到并解除。
  - **探活条件与节奏（E-T32-1）**：只探 `cooling_down` 且冷却已结束的 deployment（读状态不取权；先准备好适配器、凭证、成本上界、系统团队，并完成 `admit` 与 `dispatch`，再取探活权），未取到权（被真实请求抢先）则该 operation 按 `NotInvoked` 结算；准备或账本步骤失败则不发、不取权、不上报，该 group 记一条 WARN 并等一个间隔再试。`probe_interval_s` 下限 **30 s**（命名常量 `MIN_PROBE_INTERVAL_S`，策略校验拒绝更小值）：探活是对一个已在失败的 deployment 的真实计费调用，任务每 5 s 扫一次到期 group，更短的间隔会把冷却中的 deployment 变成持续的请求流。
  - **探活失败的结算（E-T32-1）**：与任何调用同规则（§8.7.1）：请求未发出，或状态码在适配器声明的不计费集合内，为 `ProvenZero`；请求在发送后失败（超时、重置、5xx 等）时，以 `PartialEvidence`（估算用量，探活是一个有界的微小请求）结算，不进入 `uncertain`，也不声称 `ProvenZero`（**E-T32-2**，取代 E-T32-1 原文的 `Unknown`：`uncertain` 没有过期机制，付费上游持续故障时每个探活间隔会多出一个 `uncertain`，按 D9 累计进部署与租户积压并阻塞租户）。本实例已有未决探活 operation 的 deployment 不再探活（进程内记录，兜底，正常情况下为空）。`admit` 与 `dispatch` 之后的任何错误路径都先以 `CallEnd::NotInvoked` 结算再返回，不留已 dispatch 的 operation。探活结果写共享健康态：`Failed{cooldown_ms}` 仅当该错误计入失败率（`counts_toward_failure_rate`），请求自身的 4xx 视为 deployment 可用。
- **Fallback**：重试耗尽后按 group 的 fallback 链（按 `model_group_id`）切换；`context_window_fallbacks` / `content_policy_fallbacks` 按错误分类匹配，优先于通用 fallback。每个 fallback 目标重新执行授权（§6.3）与独立预占（§8.2）。
- **截止时间**：拆为四个超时，均可按 group 配置，通过 `Call.timeouts` 传给适配器（§7.2）：`connect`（建连）、`ttft`（首个内容事件）、`idle`（流内两次事件的最大间隔）、`total_non_stream`（**单次 attempt** 的非流式上限）。流式请求不设总时长上限，避免切断长推理流。请求级累计预算 `Call.request_budget`：重试、fallback、连续性域等待的累计时间不超过 `ttft × (1 + max_retries)`（可配），超出即停止重试并返回最后一个错误。
- **流式提交点**：提交点 = 第一个**携带内容**的事件（文本、tool call、reasoning 的 delta）。在此之前，`message_start`、`ping`、`response.created` 等元事件由网关缓冲、不写给客户端，因此上游在提交点之前失败（例如 Anthropic 先发 `message_start` 再发 `overloaded_error`）仍可重试或 fallback。提交点之后上游失败，按协议写错误后结束：
  - Anthropic messages：`event: error`；
  - Responses：`response.failed`；
  - OpenAI chat（协议没有流内错误事件）：写一个 `data: {"error":{...}}` 后关闭连接，**不发** `[DONE]`。该行为由官方 SDK 契约测试验证（§11）。
  - **提交点之后的中途续写 [设计方决定，D46，用户决定：P3 实现]**：model group 级选项 `RoutingPolicy.mid_stream_continuation`（默认 `false`，请求级不可开启）。开启且 `continuation::eligible` 全部满足时（已写出纯文本且非空、未写出 tool call / reasoning / 音频 / 图片 / annotations / server tool 块、错误类别为 `RateLimited` / `Overloaded` / `Server` / `Timeout` / `Connection`、请求不约束输出、没有 blocking `post_call` 或 `requires_full_response` 插件、收紧后输出上界减去已写出 tokens > 0），上游失败不以协议错误结束，而在另一个 deployment 上以已写出文本作 assistant 预填继续：候选按"同组其余 deployment（排除失败者）→ group 的 fallback 链（经 `Router::fallback_targets` 重新授权，连续性域规则不变）"的顺序，只保留 `Capabilities.assistant_prefill`（适配器为该协议实现预填编码）且目录 `supports_assistant_prefill` 的 deployment，经桥接的目标不可用（单跳，§7.5 R3）；耗时计入剩余 `request_budget`，计为一次 fallback attempt。续写次数有显式上限（domain 常量 `MAX_CONTINUATIONS`，默认 2），已试过的 deployment 跨次累积排除，不会出现 A 到 B 再到 A 的往返；从请求起算的截止时间使很长的流较少被续写（E-T22b-1）。被切断的 attempt 以 `PartialEvidence` 结算后，续写是新 attempt、新 operation、独立 `admit` / `dispatch` / 结算（上界用收紧后输出上界减去已写出 tokens）。续写的 chunk 沿用首个流的 `id`、`created` 与唯一的 role delta，丢弃预填回显与重发的末尾空白，客户端要求 usage 时末尾 usage 为各 attempt 账本用量之和；续写拼接的响应不写缓存。没有候选、续写准入被预算或限流拒绝、或续写 attempt 在写出内容前失败时，仍按原错误以协议错误结束。支持的客户端协议：chat、messages（P3），responses 随 `/v1/responses` 在 P4。
- **实现期回写（P3，计划 D16、D39、D43、D44、E-T6-1、E-T7-1、E-T9-1、E-T16-1、E-T22-1、E-T22c-1）** **[设计方决定]**：
  - **冷却与限流**：候选因冷却被滤光的组一律视为限流，计入 `all_rate_limited` 并返回 429，与触发冷却的原因无关，`HealthState` 不记触发原因；禁用与冷却混合的组不算限流，返回 503（E-T6-1 ①）。
  - **`usage_based` 与标签（E-T6-1 ③④、E-T16-1 ①）**：`usage_based`（v1 与 v2）按剩余 tpm 最大排序，v1 取第一个，v2 在并列者中经 `RandomDraw` 抽取；两者都跳过 `remaining_rpm == 0` 或剩余 tpm 小于估算 token 的 deployment，计数取共享健康态当前 UTC 分钟的精确值（见上文用量读取），rpm 的 `remaining == 0` 边界与参考实现 `lowest_tpm_rpm.py` 的差异已登记，以本系统口径为准。标签过滤只做"匹配任一"，不移植参考实现的 "default" 标签池与正则标签（§8.3、附录 A.3.13 均未要求）。`least_busy` 的在途数只在本实例内，由 `RouteDecision` 持有的 `InFlight` drop guard 释放，崩溃不残留。随机抽样经 `ports::clock::RandomDraw`（D43），domain 没有 RNG。
  - **重试与 fallback 的取值（E-T7-1、E-T9-1 ④）**：分类 fallback 链非空时只用分类链，为空才用通用链（"优先于"解释为替代而非拼接），`BadRequest` 无 fallback，每组只尝试一次。抖动因子 `jitter_permille ∈ [0, 2000]`，因子 `j/1000` 在封顶之后相乘，`Retry-After` 只作下限且只在该类别仍有重试次数时生效，预算判定为严格的 `now + ceil(delay) < deadline`，全组不可用且无恢复时间时 `retry_after_s = 0`、不写 `Retry-After`。默认值按参考实现对等：connect 超时 5 s，默认重试类别包含 `Auth`（401、403），重试 2 次、退避 0.5 s 至 8 s、`max_retries` 2、请求超时 600 s，缓存 TTL 600 s，亲和 `prompt_prefix` 取前 1 条 message。
  - **流式的实现细节（E-T22-1）**：提交点之前的读取在 attempt 内完成，失败即普通失败 attempt，按状态码结算，可重试或 fallback；`stream_options.include_usage` 只对声明支持的 deployment 注入，客户端未请求 usage 时剥离末尾 usage chunk 与夹带在内容 chunk 上的 usage；结束标记 `[DONE]` 在结算确认之后才写，结算失败时写协议错误而不写 `[DONE]`；流式响应不写 `x-litellm-response-cost`；客户端写阻塞超过 `[inference] stream_write_timeout`（默认 30 s）视为客户端已离开，先 drop 上游流再结算，使票据、预占、并发许可与连接不被长期占用；`keepalive_seconds` 有下限；`mock` 与流式组合返回 400；带 `requires_full_response` 插件的流式请求在准入前 400（不做 holdback）；流式请求在 P3 不读不写缓存。
  - **`fastest_response` 对冲（D39、E-T22c-1）**：对冲 attempt 各自独立 operation 与预占，`hedge_delay_ms` 错开发起，首个越过提交点者胜出，落败者先 drop 流再结算；对冲授权复用 `route_request`：`deployment_id` 固定时不发起第二个 attempt，`allowed_models` 不授权的部署不被对冲；发起准备与 `running` 的轮询并发，发起前检查取消。落败者的计费语义见附录 A.3.13.1。

### 8.4 推理管道（app::inference）

`CallPipeline<E: CallEndpoint>` 泛型实现 §4.2 的步骤，是"单次调用或流"这一管道形态（Call 形态）；Session、Resource、AsyncJob 三种形态见 §8.18.1，四种形态共享 `PipelineServices`（认证、准入、路由、计费、插件、托管资源、异步作业）。Call 形态内，各端点族共享同一管道，差异只在 `CallEndpoint` 的实现（如何从请求里取 model / max_tokens / stream 标志、如何从响应里取 usage、如何生成错误事件）。

- **客户端断开**：流式请求取消上游连接，按 §8.7.1 的 `PartialEvidence` 结算并保存证据，不进入 uncertain。**非流式请求不因客户端断开而取消上游**：继续等待上游完成并按 `Authoritative` 结算（上游会对完整生成计费），结果丢弃。
- **流式 usage [设计方决定，新行为]**：OpenAI chat 及 openai_compat 上游默认不在流中返回 usage，网关对上游**一律**注入 `stream_options.include_usage = true`；客户端自己没有请求 usage 时，网关在转发前剥离末尾的 usage chunk。上游不支持 `stream_options` 时（适配器声明），按 `ContractEstimated` 结算。说明：旧系统 `litellm/router_utils/stream_usage_injection.py` 只在路由配置显式设置 `include_usage` 时才注入，这里是有意改为默认注入，以取得权威用量。
- **多模态取图**：deployment 要求图片字节（Bedrock Converse、Gemini，或桥接需要）时，在 §4.2 第 2 步之后、第 5 步之前由网关抓取：经 `UrlPolicy`（§8.14），单图上限 20 MiB、单请求合计 50 MiB（不计入入站 32 MiB 请求体上限，单独限制），超时 10s，content-type 白名单；结果在本次请求内缓存，重试与 fallback 复用；图片计费单元计入 §8.2 的费用上界。
- **Codex 加密 reasoning**：对 OpenAI/Azure 的 Responses 调用，网关一律带 `include: ["reasoning.encrypted_content"]`（网关以 `store=false` 调上游，不带它则存下的 reasoning 无法回放），客户端未请求时在响应中剥离。
- **embeddings 分批**与 **count_tokens** 见 §7.2；count_tokens 不经过 Router 的重试/fallback，失败直接返回。
- 所有步骤包在一个 `tracing` span 下（§8.9）。

#### 8.4.1 请求级参数

##### 8.4.1.1 旧系统的问题（代码事实）

旧系统把网关控制参数与 provider 线协议参数混放在同一个请求体里，靠多份剥离清单维持安全：

- 拒绝清单 `_BANNED_REQUEST_BODY_PARAMS`（`litellm/proxy/auth/auth_utils.py:396`，执行于同文件 `_check_banned_params` 482 行），除 `api_base` 等外还要从回调白名单自动派生观测类凭证名、从定价模型派生全部定价字段；
- 根级与 metadata 级的不可信控制字段清单 `_UNTRUSTED_ROOT_CONTROL_FIELDS`、`_UNTRUSTED_METADATA_CONTROL_FIELDS`（`litellm/proxy/litellm_pre_call_utils.py:399-491`），注释说明这些字段一旦漏剥就会污染进程全局回调、伪造 agentic loop 状态或让调用方的超时冷却其他租户的 deployment；
- 按 key/team 元数据开关放行的字段（`allow_client_mock_response`、`allow_client_message_redaction_opt_out`、`allow_client_pricing_override`，`litellm_pre_call_utils.py:498-526`）；
- `metadata` 字段同时是 OpenAI 的线协议参数和 LiteLLM 的控制容器，按路由在 `metadata` 与 `litellm_metadata` 之间切换（`LITELLM_METADATA_ROUTES`，同文件 374 行）。

每新增一个 provider 参数或控制字段，都要同步更新这些清单，漏一处就是越权。

##### 8.4.1.2 设计 **[设计方决定]**

1. **独立命名空间**：网关控制参数只能经两种方式传入，二者等价：
   - 请求头 `x-litellm-<name>`（仅适用于标量与逗号列表）；
   - 请求体顶层对象 `litellm`（OpenAI/Anthropic 官方 SDK 用 `extra_body={"litellm": {...}}` 传入）。
   同一参数同时出现在头和体中且值不同返回 400。`litellm` 对象在转发上游前整体移除，永远不进入 provider 请求。
2. **不再识别散落字段**：请求体顶层的旧控制字段（`num_retries`、`fallbacks`、`mock_response`、`api_base`、`langfuse_*`、`input_cost_per_token` 等）不再被网关解释，它们作为普通未知参数进入 §7.1 的参数支持检查，默认 `reject` 返回 400，错误信息指出对应的新参数名（迁移表就是附录 A.3.13）。因此不存在"漏剥"的可能：未知字段要么被参数矩阵拒绝，要么被 deployment 显式 drop。
3. **`metadata` 归还线协议**：OpenAI chat/responses 与 Anthropic messages 的 `metadata` 是线协议参数，按参数矩阵转发（Responses 资源中按 §8.15 保存）。网关元数据放在 `litellm.metadata`。
4. **强类型解析**：`litellm` 对象反序列化为 domain 的 `RequestControls`（`deny_unknown_fields`，未知字段 400）。每个字段带一条静态的放行规则：

| 放行规则 | 含义 |
|---|---|
| `Open` | 任何调用方可用 |
| `Narrow` | 只能收窄（更短超时、更少重试、更多脱敏），放宽的值被拒绝（400），不静默截断 |
| `Capability(c)` | 需要 key 或其 team 拥有能力 `c`（§6.2 的 RBAC 能力，管理 API 授予，写审计） |
| `GroupOpt(f)` | 需要目标 model group 的 `RoutingPolicy` 开启开关 `f` |
| `Rejected` | 任何情况下 400 |

5. **冻结点**：`RequestControls` 在 §4.2 第 1 步认证后解析，第 2 步与 principal、model group 一起冻结，进入 `CallContext`；插件（§8.6）只读，不能改写。fallback 到其他 group 时，`GroupOpt` 类参数按**目标** group 重新判定，不满足的参数对该目标失效并写 trace（不报错，因为原始请求合法）。
6. **审计与可观测性**：被拒绝的控制参数计入 `litellm_request_control_rejected_total{control}`；`Capability` 类参数的每次使用写入 UsageEvent 的 `controls_used` 字段，供审计查询。

##### 8.4.1.3 客户端凭证（BYOK per request）

旧系统：默认拒绝；`general_settings.allow_client_side_credentials = true` 全局放行，或 deployment 的 `configurable_clientside_auth_params` 按参数（`api_base` 可用正则）放行；`check_complete_credentials` 要求同时带 `api_key` 并对 URL 做 SSRF 校验，bedrock/sagemaker/vertex 类复杂凭证一律不放行（`litellm/proxy/auth/auth_utils.py:133-243`）。管理员配置的 secret 引用只能发往配置时的 origin（`AdminApiKeySecretReference.may_reach`，`litellm/types/utils.py`）。

新系统 **[设计方决定]**：

- 只支持 `litellm.credentials = { api_key, api_base? }` 两个字段，放行规则为 `Capability(byok_request)` 且 deployment 开启 `clientside_credentials`（取值 `api_key` 或 `api_key_and_base`）。不提供全局开关。
- 只适用于 `auth.kind = header/query` 的 provider（OpenAI 兼容家族与 Bearer/x-api-key 类原生 provider）；SigV4、GCP、Azure AD、OCI、IAM、OAuth 类一律 `Rejected`。
- `api_base` 必须满足 deployment 声明的 origin 白名单（精确 origin 或后缀，不用正则，避免回溯与绕过），并在每次建连时过 `UrlPolicy`（§8.14），私网地址不放行。
- **凭证与 origin 绑定**：请求自带 `api_key` 时，deployment 存储的凭证不会被使用；请求自带 `api_base` 而没带 `api_key` 时 400，防止把平台凭证发往调用方指定的地址。
- 请求凭证不落库、不写日志（`SecretValue`）、不进入 cache key；带请求凭证的调用禁用响应缓存（读与写）。
- 计费照常：费用按 deployment 价格计算并计入调用方 spend（组织可对该 deployment 设覆盖价 0），CostBound 照常执行；UsageEvent 记录 `credential_source = request`。

##### 8.4.1.4 在管道中的位置

| 阶段（§4.2） | 处理的控制参数 |
|---|---|
| 1 认证后 | 解析 `RequestControls`；`Rejected`/`Capability` 判定；客户端凭证格式校验 |
| 2 解析与冻结 | fallbacks 解析为 `model_group_id` 并授权；prompt 展开；guardrail/策略挂载；tags、end_user、session、trace 归属；mock 判定 |
| 3 准入 | priority、tag 预算作用域、end_user 作用域 |
| 4 缓存 | cache 控制（no-cache/no-store/ttl/s-maxage） |
| 6 调用 | timeout/stream_timeout/num_retries/disable_fallbacks/deployment 选择提示；客户端凭证注入；mock/故障注入替代上游调用 |
| 7 输出 | include_guardrail_response、响应整形参数 |
| 8 结算 | spend_metadata、controls_used、credential_source 写入 UsageEvent |
| 旁路 | 观测类（trace 名、脱敏级别、可关闭的集成） |

逐项清单见附录 A.3.13。

#### 8.4.2 通配 deployment 与模型发现

##### 8.4.2.1 旧系统行为（代码事实）

- deployment 可写成 `openai/*`、`anthropic/claude-*`、`*` 等模式，由 `PatternMatchRouter`（`litellm/litellm_core_utils/pattern_match_deployments.py`）把请求模型名匹配到模式，并把捕获部分替换进 deployment 的 `litellm_params.model`。
- `/v1/models` 对通配 deployment 的展开：`get_known_models_from_wildcard`（`litellm/proxy/auth/model_checks.py:464`）调用 `get_provider_models`（同文件 62 行），对实现了 `get_provider_model_info` 的 20 个 provider（`litellm/utils.py:10468` `get_provider_model_info`：anthropic、azure_ai、baseten、bedrock、clarifai、edenai、fireworks_ai、gemini、hosted_vllm、lemonade、litellm_proxy、ollama、ollama_chat、openai、opencode_go、openrouter、topaz、vertex_ai、vllm、xai）在 `check_provider_endpoint` 开启时调上游列表接口，否则用内置目录中该 provider 的模型；`return_wildcard_routes` 控制是否把模式本身也列出（`litellm/proxy/proxy_server.py:12347`）。
- 未在目录中的模型：成本计算失败被捕获，记录调试信息后成本为 None，即按 0 记账（`litellm/litellm_core_utils/litellm_logging.py:2166-2222`）。

##### 8.4.2.2 模型 **[设计方决定]**

- `ModelGroup` 增加 `kind = exact | wildcard`。通配 group 的名字是一个只含末尾 `*` 的模式（如 `openai/*`、`claude-*`），只允许一个 `*` 且在末尾，配置写入时校验，避免多重通配的歧义与回溯。
- 通配 group 下的 deployment 用 `upstream_model = "{capture}"` 或带前缀的模板（如 `"accounts/fireworks/models/{capture}"`）描述上游模型名。
- **解析顺序**（扩展 §6.3）：① team 别名；② 组织私有 exact group；③ 已授权全局 exact group；④ 组织私有 wildcard group；⑤ 已授权全局 wildcard group。同一层多个通配命中时取字面前缀最长者；最长前缀相同的两个通配 group 在配置写入时即被拒绝。解析结果为 `(model_group_id, captured_model)`，此后路由、缓存 key、亲和、计费都携带 `captured_model`。
- **允许范围**：通配 group 可配 `allow`/`deny` 模式列表（同样只允许末尾 `*`），以及 `unknown_model_policy`：
  - `catalog_only`（默认）：`captured_model` 必须在当前价格版本的目录中或有 deployment 覆盖价，否则 404 `model_not_found`；
  - `allow_unpriced`：允许目录外模型，结算按 §6.4 标记 `price_missing`。
- **授权**：key/team 的 `allowed_models` 可以列通配 group 名（授权整个模式）或具体模型名（只授权该具体模型，模式匹配后再比对）。fallback 目标为通配 group 时，原请求的 `captured_model` 必须匹配目标模式且在目标的允许范围内，否则跳过该目标。

##### 8.4.2.3 费用上界与未知模型

- 目录中有该模型：与 exact group 相同。
- 目录外且 `allow_unpriced`：`CostBound` 返回 `Unboundable`，硬预算作用域下准入拒绝（§8.2）；只有软预算或无预算的作用域可以调用。结算时 `price_missing = true`，费用记为未定价，告警。旧系统按 0 静默记账的行为不保留。
- **补价** **[设计方决定]**：管理员事后为该模型添加覆盖价时，后台任务对仍在保留期内、`price_missing = true` 的 spend_events 按新的覆盖版本计算，生成 `spend_adjustment` 事件入账（新事件、新 event_id，原事件不改写），并更新 rollup 与预算账户的 settled。这样保持账本只追加，又能把未定价用量计入预算。
- 通配 deployment 的熔断键为 `(deployment, captured_model)`：上游对单个模型返回 404/400 不会让整个通配 deployment 冷却（旧系统按 deployment 冷却，§8.3 规则 5 中 404 会触发冷却）。

##### 8.4.2.4 模型发现

- 新增 port `ModelListingProvider`（`list_models(credential, deployment) -> Vec<ListedModel>`），实现者为 spec 中 `model_listing.kind = openai_models` 的 compat provider，以及上列 20 个旧系统实现了列表的 provider 中的原生适配器。
- 发现由 §8.16 新增的选主任务"模型发现"执行（默认每小时，按 deployment 凭证去重），结果写入 PG（`discovered_models` 表：deployment、模型 id、首次/最近出现时间），经 §8.12 的 revision 通知各实例。**请求路径上不调用上游列表接口。**
- 组织私有通配 deployment 使用该组织自己的凭证发现，结果只对该组织可见。
- 发现源由通配 group 的 `discover` 决定：`catalog`（只用目录中该 provider 的模型，默认）、`provider_api`、`both`。发现结果仍受 `allow`/`deny` 与 `unknown_model_policy` 过滤：`catalog_only` 下上游列出但目录中没有的模型不出现在 `/v1/models`。
- `/v1/models`：通配 group 展开为具体模型（`id = captured_model` 按 group 前缀拼接），只列调用方有权访问的；模式本身只在管理 API 中可见（替代 `return_wildcard_routes`）。
- 指标与 trace 标签使用 `model_group`（模式），不使用 `captured_model`，防止标签基数随上游模型数增长（§8.9）。

**实现期回写（P3，计划 D26、D35、D37、E-T7-1、E-T9-1、E-T25-1、E-T27-1）** **[设计方决定]**：
- **解析与展开**：通配解析按上文 ①–⑤，私有层先于全局层，层内最长前缀、平局取先出现者，`allow`/`deny` 匹配捕获的模型名，不含 `*` 的条目只匹配一个模型，第一个命中即停止（deny 排除后不再向下一层回退），team 别名指向通配 group 时解析为 `None`（E-T7-1）。`catalog_only` 的判定只有一个共享谓词（在 app，`/v1/models` 的 `servable`、`expand_wildcard` 与管道的 `check_wildcard` 共用），保证"列出的模型必定可请求"，目录只有 `mistral/mistral-small-latest` 时尤其如此（E-T25-1）。`/v1/models` 对无 settings 的 group 与单个 `get` 行为一致。
- **发现**：`DiscoveryRepo::record` 在写入新模型的同一事务里 bump 所属作用域的配置 revision（经 §8.12 通知，E-T9-1 ③）；发现结果经 `ModelListingProvider` 取得，请求路径不调用上游列表接口。
- **补价重算 `price_backfill`（D37、E-T27-1）**：`admin_only` 选主任务，每 10 分钟。读 `price_override_versions` 中比 `price_backfill_state` 更新的覆盖版本，对保留期内 `price_missing = true` 的 `spend_events` 生成 `kind = spend_adjustment` 事件（新 `event_id`，`adjusts_event_id` 指向原事件，沿用原事件的 `event_at`，原事件不改），同事务更新 rollup 与预算账户的 settled，以 `(adjusts_event_id, overrides_revision)` 在不分区表 `price_backfill_applied` 中保证幂等。只补不退：账本只追加，调整金额 `cost >= 0`，后一个版本只补与既有调整之差，补差入账不判断硬预算。每次运行除游标扫描外，另查最新版本下保留期内、`price_missing` 且无 applied 记录的事件，使在旧版本下准入、之后才结算的 operation 不被已越过的游标永久漏掉。通配部署的事件须记录被捕获的模型才能解析定价，缺失该字段的历史事件计入 `Unresolved` 并 WARN。永久失败的事件有失败次数上限，超限跳过并告警，不使整个版本无法收尾。所有按事件汇总 token 或费用的读者（用量日志、导出、对账）必须过滤 `kind = 'usage'`。补差金额跨预算阈值的 `budget_alert` 与调整事件的 `usage` 导出归 P8（outbox 事件）。
- **推迟**：上游模型信息刷新（每实例 300 s，只作用于声明 `remote_model_info` 的 compat deployment）在 15 个样板 provider 中没有声明者，推迟到 P5（D35），不建无消费方的循环。

### 8.5 响应缓存（app::cache + infra）

**缓存默认关闭，按 model group 显式开启 [设计方决定]**：对 `temperature > 0` 等非确定性请求默认缓存在语义上是错误的，因此由管理员按组判断是否适合缓存。L2（Redis）中的缓存内容用 team 级 DEK 加密存储（§8.13），Redis 中不保存明文提示与输出。

缓存仅保存可复用的推理结果，不保存完整 HTTP 响应或 Responses 资源。可缓存 chat/messages/embeddings，以及 §8.15 允许重建的 Responses 文本结果，流式请求只缓存成功完成的聚合结果。失败、partial、工具副作用、无法独立重放的 provider 状态或 reasoning 项不缓存

Cache key 使用规范化请求、protocol、model_group_id、路由配置版本和插件策略版本的 canonical JSON 哈希，namespace 按 team 隔离。`user` 或 metadata 如果被插件用于影响结果，其影响必须进入 key，否则该插件禁用缓存。`stream_options` 只影响当前输出封装，不得从命中响应中继承。L1 使用 moka，L2 使用 Redis，TTL 和请求级缓存控制延续原定配置

缓存条目还保存 `requested_group_id`、`served_group_id`、`deployment_id` 及该次 fallback 路径上需要授权的模型组。每次 L1/L2 命中后都按当前请求的 principal 和配置快照，重新检查这些组的 allowed_models、grants、租户归属及实际 deployment 的可用配置，与 Router 使用同一授权规则。来源记录缺失、资源已删除或禁用、当前权限不满足时视为 miss，不返回条目内容，走当前请求正常路由。零费用 UsageEvent 的 requested/served group 保留该来源，不把 fallback 结果改记成原请求模型。team 隔离与配置版本不能替代逐请求授权

Responses 查缓存之前先验证 `previous_response_id` 的存在、有效期、删除状态与 team 所有权，再取得完整历史作为 key 输入，不能靠缓存绕过这些检查。命中后走与未命中相同的输出插件、当前请求字段封装和 §8.15 资源创建。每次创建独立的 response ID、created_at、metadata 与 store 语义，删除一个 response 不会删除另一个同内容资源

缓存保存的是输出插件处理前的可复用结果，存储前经过组织的数据保留策略检查，每次命中仍执行当前输出插件。只在输出检查及账本提交成功后写缓存，缓存写失败不影响已提交结果。命中产生独立的零费用 operation 和 UsageEvent，`cache_hit=true`，仍按约定结算限流 token

**实现期回写（P3，计划 D41、E-T14-1、E-T19-1、E-T22-1 ⑥、E-T22b-1，正式记录见 `adr_026`）** **[设计方决定]**：
- **缓存键**只剔除确认仅影响投递的 `litellm` 子字段（`cache`、`trace`、`metadata`、`spend_metadata`、`logging`、`end_user`、`session_id`、`timeout`、`stream_timeout`、`keepalive_seconds`、`priority`、`num_retries`），其余（`drop_params`、`drop`、`upstream_headers`、`response.*`、`search_tool`、`deployment_id`、`region`、`tags`、`fallbacks*`，以及只出现在请求头的 `semantic_filter*`、`min_quality_tier`）一律进键；`credentials` 永不进键。携带 `credentials`、`mock`、`fault_injection` 的请求读与写都绕过缓存。控制项不同的请求不共用条目，命中率下降，换取没有跨主体的缓存投毒。
- **命中校验**除 requested/served group 与 deployment 外，还复核 pinned 的 `deployment_id`、`region`、`tags`；`CacheEntry.ttl_s` 在 `get` 时是剩余存活秒数，零 TTL 按"不可缓存"处理（不调用 `put`），L1 淘汰取 LRU。L2 加密在 app 层由 `TeamSealer`（team 级 DEK）完成，`CacheStore` 只存不透明字节，L1 为进程内存明文。
- **续写拼接的响应不写缓存**（§8.3 的提交点后续写，D46）：续写结果来自两个 deployment，不满足上文"来源记录"要求的单一来源授权；写缓存只在输出检查与账本提交成功之后，对 `SettleOutcome::Existing` 不写。流式请求在 P3 不读不写缓存，因为还没有把 chunk 聚合为完整响应的聚合器（聚合器与流式缓存命中回放归 Task 42），聚合器出现后必须继续排除续写拼接的响应。
- **数据保留检查的已定规则 [用户决定，2026-11-05]**：上文"存储前经过组织的数据保留策略检查"定义为对缓存条目 TTL 的上限：写入时取 `min(缓存 TTL, 该组织的请求日志保留期, 该 team 的 body_retention_days)`（保留期概念沿用 §8.19.8 与 §8.26.4，不新增字段）。任一保留期为 0 等价于不缓存，不调用 `put`。TTL 在写入时计算，读取时不再检查。该规则由实现任务 P3 Task 45b 接入 `app::cache`，在其完成前 P3 的缓存写入不受组织保留设置约束，本项不得标记为已验收（E-T21-1 原登记的设计缺口由此关闭）。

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
}
```

插件按配置有序执行，各自配置 failure_mode 与超时。pre_call 不能修改 principal 或扩大权限，任何模型、历史、参数或 tag 改写都必须重新授权和计算准入边界，冻结后禁止在调用中改写。返回最终成功前等待所有 during_call 检查完成，fail_closed 的失败或超时必须阻止最终成功

非流式 post_call 在 HTTP headers 和 body 发出前执行，可以修改输出或拒绝。拒绝仍需结算已经产生的上游费用，不能缓存被拒绝结果。流式 on_stream_chunk 在每个 chunk 发出前执行，拒绝的 chunk 不得泄漏，流开始后终止使用协议错误事件。流式结束后的 post_call 只接收结束摘要，不能改写已经发送的内容，其失败可阻止最终成功事件。需要完整内容检查的插件必须声明 requires_full_response，流式请求默认拒绝，只有显式配置且有容量上限的完整缓冲模式才允许执行

`PluginResult = Result<PluginOutcome, PluginError>`，`PluginOutcome` 的变体与超时折算见 §6.6。`Plugin` 只有管道 hook。已提交的领域事件（`DomainEvent` 枚举：`Usage(UsageEvent)`、`BudgetAlert`、`KeyLifecycle`（创建、轮换待领取、吊销、到期，不含明文）、`AdminAudit`（管理写操作摘要）、`Alert`、`GuardrailVerdict`）在业务事务中写入 outbox，由 §8.19.3 的排序器与每目的地消费者投递给集成、告警路由、`guardrail_logging` 与 shadow eval 等内置消费者；投递结果只决定重试，不改变已完成的 HTTP 响应

- `during_call` 的配置是两个**正交**的轴：`mode`（`monitoring`：不阻塞输出，结果只记录与告警；`blocking`：输出等待其结果）与 `failure_mode`（插件故障或超时时视为 Continue 还是 Reject）。blocking 模式下 Reject 发生在首个内容事件写出前则取消上游并返回错误；流已开始后则按 §8.3 的协议错误写法结束流，结算依据为 `PartialEvidence`（§8.7.1），UsageEvent 标记 `aborted_by_plugin`。
- **插件的租户边界**：`plugins` 表带 `owner_org`。全局插件（`owner_org = NULL`）只由 platform_admin 配置，且只对显式同意（`plugin_consents` 记录）的组织生效；组织私有插件只接收本组织的 hook 调用与事件。任何插件都收不到其他组织的 prompt、响应或 UsageEvent。webhook 出站一律经过 §8.14 的 `UrlPolicy` 与连接时校验。
- 内置管道插件覆盖附录 A.3 中的请求拦截类能力（压缩、cache control 注入、code interpreter 与 web search 拦截、skills、语义工具过滤等）与 guardrail 的管道挂点（§8.20.2），实现在 `infra-plugins` 与 `infra-guardrails-*`。租户出站集成不是插件，由 `infra-integrations-*` 的驱动消费事件日志（§8.19）。OTel 与 Prometheus 只由 `infra-telemetry` 实现（§8.9、§8.19.7），避免同一能力两条路径。
- 插件、集成驱动与 guardrail 驱动的注册表由 `xtask` 从 manifest 生成（§8.19.6），显式写入 server 组合根（不使用 `inventory`/`linkme` 之类的隐式注册），新增集成只需在 manifest 中登记。
- 插件编译期注册，不做动态加载（WASM/dylib）。用户自定义逻辑由 webhook 与 CEL 承担（§8.19、§8.20），覆盖旧系统中以用户 Python 代码实现的扩展点。

**实现期回写（P3，计划 D20、P-13、E-T18-1、E-T22-1、E-T22-2，正式记录见 `adr_025`）** **[设计方决定]**：`PluginChain`（`app::plugins`）拥有对插件裁决的全部决定权：每个插件的超时与 `failure_mode` 折叠、`pre_call` 前后的上下文比较、只交出整条链都接受的值。所有钩子（`pre_call`、`during_call`、`post_call`、`on_stream_chunk`）上的插件 panic 被捕获并折入 `PluginError` 路径，`monitoring` 模式永不阻断。授权比较覆盖历史与参数：principal、group、model、tags 改变要求重新授权，`request`（历史、参数）改变时链返回 `Modify` 效果（`PluginOutcome` 变体名以 §6.6 为准），由管道重算准入上界后才可继续，不得静默提交。流式且 `requires_full_response` 时 `full_buffer_limit` 为 `None` 或 `Some(0)` 均拒绝；插件拒绝的状态码限 400 至 599，越界按插件失败处理；`during_call` 中止与 panic 的拒绝写真实 plugin id，blocking 的 `during_call` 拒绝发生在提交点之前时取消上游。P3 没有生产的插件实现，`PluginChain` 的语义用 test-suite 中实现 `Plugin` 的测试插件验证，窄例外见 §11；流末 `post_call` 与 `during_call` 在每个 attempt 重复触发外部插件的问题归 P8 的插件语义。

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

`billing_operations` 是不分区的持久化幂等记录，主键 operation_id，另有唯一 `(request_id, attempt_index, part_index, slot)`。`attempt_index` 只表示重试/fallback 序号，`part_index` 表示 fan-out 子调用、会话回合或 tool bridge 轮次序号，非 fan-out 调用固定为 0；`slot` 区分同一请求的主调用（0）与附属 operation（guardrail、智能路由、语义缓存 embedding、RAG 子调用，§8.18.8），在第 2 步冻结计划时确定，重放得到同一 slot。operation 另记 `role`、`parent_operation_id`、`charge_policy`、`async_job_id`、`session_id`。fan-out 的 N 个子 operation 由**一个**准入事务批量创建与预占、一个事务批量转为 dispatched、一个事务批量结算，因此往返次数与子批数量无关（Bedrock Titan 的 2048 条输入仍是 2+1 次事务）。子批失败不单独走 Router 重试，按 §7.2 整体失败。记录固定的 event_id、event_at、价格版本、费用上界、所属 team 及 response_id、租约 owner/generation、上游关联信息及 `reserved/dispatched/uncertain/settled/cancelled` 状态。每个调用只允许一次终态结算，重复结算返回已有结果，不再累加账户或 rollup

租约通过 PG 条件更新续约，恢复者取得新的 generation，原 worker 后续写入必须校验 generation。**租约 TTL 必须大于 PG 故障切换 RTO 上限**（配置校验强制，默认 TTL 10 分钟，续约间隔 TTL/5），PG 刚恢复后的一个 TTL 窗口内恢复任务不接管 dispatched 操作，让在途 worker 先完成续约与结算。若旧 generation 的 worker 在被接管后仍取得了权威用量，可通过"证据提交"迁移（§8.7.1 中的 `submit_evidence`）把 uncertain 转为 settled，不需要人工。过期且仍为 reserved 的操作可以在锁内取消并释放预算，因为发送上游必须先成功转换成 dispatched。dispatched 的过期租约只转为 uncertain，不能证明上游未执行，不能因 TTL 到期释放预算或自动重放请求。提交结果不明时先按 operation_id 查询权威状态，不能生成新 ID 再写一次

调用完成时，在同一事务内锁定 operation，再按与准入相同的顺序锁定全部预算账户，扣除该 operation 的 reserved 并增加实际 settled，写入唯一事件、rollup、outbox 及终态。读者只能看见转换前或转换后，不存在对账延迟造成的漏计或双计。缓存命中使用同一流程的零费用 operation，不发送上游。软预算通知与管理写操作审计也写入各自业务事务

进程在上游处理期间崩溃，或收到响应后尚未结算就崩溃，PG 中仍存在未决责任，由 §8.7.1 的规则处理。不能静默按零费用结案。人工释放之前必须确认原 worker 已终止且上游不会继续执行（判定依据：该 operation 的租约 generation 已被接管且超过一个完整 TTL 未见旧 generation 的写入，或原实例已不在 `instance_heartbeats` 中），不能只凭租约失效认定费用已结束。

**待核对积压的隔离**：uncertain 积压按 `(org, deployment)` 计数。超过阈值时先停止**该组织**在该 deployment 上的新准入并告警；只有全部组织合计超过平台阈值时才停止该 deployment。单个租户不能让全局共享 deployment 对其他租户停用。

**实现期回写（P2，计划 D7、D8、D9、E-T10-4、E-T11-1；正式记录见 `adr_020`）** **[设计方决定]**：
- **租约用 PG 时钟（D7）**：租约时间一律取 PG `clock_timestamp()`（避免实例时钟偏差）。`billing.lease_ttl` 默认 600 s、续约间隔 `ttl/5`；配置校验 `lease_ttl > billing.pg_failover_rto`（默认 120 s），否则启动失败（退出码 2）。dispatch 设置 `lease_owner = instance_id`、`lease_generation = generation + 1`、`lease_until = clock_timestamp() + ttl`；准入在既有 INSERT 中同时设置 `lease_until`。`LeaseKeeper` 续约本请求的全部 operation（dispatched 且仍由本租约持有的，以及尚为 reserved 的附属 operation，按同一 request 限定），0 行或任一已被更高 generation 接管 → `LeaseLost`，调用方停止续约，结算时以 `submit_evidence` 提交。
- **恢复为每实例本地循环与两个宽限（D8、E-T11-1）**：billing 恢复是每个 data-plane/all 实例的本地循环（每 60 s，不经 JobScheduler 选主，§8.16），以 `FOR UPDATE SKIP LOCKED LIMIT 100` 领取 `lease_until < clock_timestamp()` 的 reserved/dispatched 行；领取只是建议性的，世代 CAS 是唯一权威，多实例争用可接受。接管规则在 domain：`TakeOver { Resolution, Recovery { lease_expired } }`，`Resolution` 只允许 `uncertain`（§8.7.1），`Recovery` 允许租约过期的 `reserved`（→ cancelled）与 `dispatched`（→ uncertain），迁移在同一事务内经结算引擎执行。**宽限**：本实例启动后、以及本实例观测到 PG 由不可用恢复为可用后的一个 `lease_ttl` 内不接管 dispatched（reserved 照常取消）；"恢复"的观测来自 `app::ops::pg_health::PgHealthFeed`（server 的探测循环在每次 PG 探测后发送结果，`ProbeFailed`/`SyncReplicationUnavailable` → `Ok` 视为恢复），当前健康非 `Ok` 视同宽限，宽限计时用单调 `Instant`。宽限只针对 dispatched；租约丢失的 reserved 附属 operation 由在线网关拒绝派发（失败关闭）。`decide` 仅在呈交世代小于当前世代时提前返回 `StaleGeneration`。
- **人工释放的前置判定（D8）**：原 worker 已终止 = generation 已被接管且接管后超过一个完整 TTL 未见旧 generation 写入，或旧 `lease_owner` 不在未过期的 `instance_heartbeats` 中；该判定的 DB 输入（前任属主、接管时刻）在 P10 的核对端点中提供。
- **积压计数表与 10 s 内存阻断（D9、E-T10-4）**：`billing_backlog(org_id, deployment_id, uncertain_count)` 在进入/离开 uncertain 的同一事务中增减（结算 S3、恢复迁移经同一结算引擎），减量要求对应增量行存在；阈值 `billing.backlog.org_deployment_threshold` 默认 100、`billing.backlog.platform_deployment_threshold` 默认 1000。准入不在 PG 事务中读取它：每实例 `BacklogGuard` 每 10 s 加载被阻断的 `(org, deployment)` 与 deployment 集合（同时加载契约暂停集合，§8.2），准入前在内存判定，越线返回 503 `billing_backlog_exceeded`（契约暂停为 503 `deployment_contract_paused`）。`uncertain_backlog` 告警由 `BacklogGuard` 的刷新写入（不在请求路径上，E-T21-3）：对本 UTC 小时内新出现的被阻断主体经 `BillingRepo::alert` 各写一行 outbox，写入失败下次刷新重试（P8 投递）。阻断生效延迟 ≤ 10 s，是安全阀而非财务约束。`BacklogGuard` 与 `RecoveryLoop` 只在 data-plane/all 角色启动，由后台任务集持有（§8.12）。
- **后续尝试的期间与 rollup（实现期回写（P2，E-FR-1 ⑨））** **[设计方决定]**：同一 `request_id` 的后续 attempt/part/slot 的预算账户取根请求的期间锚点（`period_anchor`），而其 `event_at` 取自身准入事务的 `transaction_timestamp()`，rollup 期间与 spend_events 分区按 `event_at` 归属；跨日/跨月的 fallback 因此可能把预算记入上一期间、rollup 记入下一期间，这一差异是有意接受的。
- **通用恢复与组织级积压（实现期回写（P2，E-FR-1 ⑥），取代 E-T11-1 中"饥饿问题归 MCP 阶段之前"）** **[设计方决定]**：恢复与人工结案按操作行通用地重建明细：带 deployment 的模型组操作（含价格契约）沿用 `Llm` 明细，其余操作（MCP 工具等无 deployment 的操作）用 `UsageDetail::Operation`。`billing_operations.recovery_retry_at` 记录处理失败行的下次尝试时刻，`claim_expired` 按 `COALESCE(recovery_retry_at, lease_until)` 排序，失败行不挡其他行。`billing_backlog.deployment_id` 可空（`UNIQUE NULLS NOT DISTINCT`），NULL 行即组织级积压：无 deployment 的计量操作进入 uncertain 时计入该行；越过同一组织阈值后，该组织无 deployment 的操作准入返回 503（`BacklogBlocked::OrgUnplaced`），并写 `UncertainBacklogOrg` 告警。`BacklogGuard::check` 的 deployment 参数为 `Option<DeploymentId>`。

#### 8.7.1 结算依据矩阵与**取值补充（实现期回写 2026-11-01，经用户授权）**：精确缓存命中的零费用 operation 按 `ProvenZero` 结算；`PartialEvidence` 的 `safety_factor` 只乘已转发的 output token 数，结果向上取整到整 token，已观测的 input 不乘系数；`fail_closed` 插件自身故障（非业务拒绝）一律按 503 拒绝请求，与 §8.20 的 guardrail 失败处理一致。

迁移表 **[决定：结算依据矩阵]**

结算依据（`settlement_basis`，domain 枚举，写入 operation 与 spend_event）：

| 依据 | 适用场景 | 结算方式 |
|---|---|---|
| `Authoritative` | 上游返回完整用量（非流式响应、流式末尾 usage） | 按上游用量 settled |
| `ProvenZero` | 提交点之前收到明确的 HTTP 错误，且该状态码在适配器声明的集合内（`Provider::proven_zero_statuses`，compat spec 为 `settlement.proven_zero`，默认空集，集合外的状态不能证明零）；或 dispatched 提交前即失败。**[实现期回写 P3，E-T10-1 ②、E-T21-1 M1]**：全部 15 个样板 provider 的文档都没有"错误请求不计费"的明文，因此集合只取文档中语义为"请求在执行前被拒绝"的 4xx，5xx 与 529 一律不列入，走 `Unknown`，直到取得 `contract_evidence`；发送后超时或连接重置同样按 `Unknown` | settled 0 |
| `ContractEstimated` | 适配器契约声明该计量由请求或契约确定（字符数、查询数、页数、存储大小、固定费用），或该协议的 usage 来源为 `estimated`（不支持 `stream_options` 的 openai_compat 等；**[实现期回写 P3，E-T10-1 ⑤]** ollama 原生响应给出 `prompt_eval_count`/`eval_count`，来源为 `upstream`，不属于此行），且调用正常完成 | 按契约计量或 tokenizer 估算 settled，`usage_source = estimated` |
| `PartialEvidence` | 客户端取消流、流在提交点后中断、被 fail_closed 插件中止、对冲落败的流式 attempt（`PartialReason::HedgeLost`，不再标 `ClientCancelled`，见附录 A.3.13.1）：已观测到部分用量（如 Anthropic `message_start` 的 input usage）与已转发的 output | `已观测 input + 已转发 output token 数 × safety_factor`（按 provider 配置，默认 1.2，≥ 1）settled，保存证据（已观测字段、已转发 token 数、中止原因） |
| `Unknown` | dispatched 之后进程崩溃、连接中断且没有任何响应字节、提交结果未知 | 进入 uncertain，保留预占。**[实现期回写 P3，E-T21-1]** 发送后超时与重置按此行结算（成本记 0，上界保持预占）；uncertain 没有过期机制，故障 provider 会冻结 team 的预算，Part B 须补适配器 `contract_evidence` 或用量导出与运维工具（遗留） |

迁移表（`(from, event) → to`，domain 纯函数，测试覆盖全部组合；所有写入校验 lease generation，`submit_evidence` 除外；async_pending 的写入校验 `async_jobs.poll_generation`）：

| from | event | to | 说明 |
|---|---|---|---|
| — | `admit` | reserved | 准入事务；主调用、附属 operation 与 fan-out part 批量同一事务；缓存命中也从这里开始 |
| — | `accrue(basis = ContractEstimated)` | settled | 无上游调用的已发生费用（存储时长 §8.18.7.5、PTU 固定成本 §8.16）；不做硬预算检查，以 request_id 幂等 |
| reserved | `dispatch` | dispatched | 提交确认后才发送上游；可批量 |
| reserved / dispatched | `rebound(new_bound)` | 不变 | 追加预占；硬预算不足时事务失败、状态不变，上界变大的请求不得发送，调用方以 402 结束（reserved 走 abort_before_dispatch；已 dispatched 的附属按实际结算） |
| reserved | `cache_hit_settle` | settled | 零费用，不经过 dispatched；mock 请求（附录 A.3.13.6）同此迁移 |
| reserved | `abort_before_dispatch` / 租约过期 | cancelled | 释放预占 |
| dispatched | `settle(basis ∈ Authoritative/ProvenZero/ContractEstimated/PartialEvidence)` | settled | 正常结算 |
| dispatched | `settle_not_invoked` | settled | 已派发但进程内确认未调用的附属 operation，或已武装但未使用的 realtime 回合窗口（§8.18.5.4、§8.18.8），basis = ProvenZero，证据记录原因 |
| dispatched | `settle(Authoritative, basis_source = price_contract)` | settled | **MCP 有价格工具调用的例外**（§8.10.16）：价格是"每次已发送的调用"，金额由价格表唯一确定，因此 dispatched 之后的全部结局（成功、上游 `isError`、超时、下游取消、guardrail 中止）以及 dispatched 后进程崩溃由恢复任务处理时，都按价格表金额以 `Authoritative` 结算，不进入 uncertain |
| dispatched | `settle(Unknown)` / 租约过期被接管 | uncertain | 保留预占；background Responses 执行者丢失、realtime 会话持有者崩溃都走此行（MCP 有价格工具调用除外，见上一行） |
| dispatched | `async_job_accepted` | async_pending | provider 持有执行的异步作业（§8.18.6）；与 `async_jobs` 插入同一事务，租约字段清空 |
| async_pending | `async_cancel_requested` | async_pending | 只记录 `cancel_requested_at`，幂等；不释放预占 |
| async_pending | `async_job_finished(basis ∈ Authoritative/ProvenZero/PartialEvidence)` | settled | 作业终态；校验 `poll_generation` |
| async_pending | `async_job_timeout` | uncertain | 超过 `deadline_at` |
| async_pending | `async_job_lost` | uncertain | provider 报告作业不存在，或凭证永久失效达到放弃阈值 |
| uncertain | `submit_evidence(Authoritative 或 PartialEvidence)` | settled | 旧 generation worker 补交、恢复任务、timed_out/lost 作业后续取得用量；校验证据而非 generation |
| uncertain | `resolve(verified_amount, evidence)` | settled | 人工核对（§8.11），写 `billing_resolutions` |
| uncertain | `resolve_not_executed(evidence)` | cancelled | 人工确认上游未执行 |
| settled / cancelled | 任何事件 | 不变 | 终态，重复事件返回已有结果 |

补充规则：
- **async_pending 的适用范围**：只用于由 provider 持有执行、网关只能轮询的作业（batches、fine-tuning、video、eval runs、assistants runs、interactions background 等，§8.18.3 D 表）。background Responses 由网关持有执行，与同步流式调用相同走 `dispatched` + 租约（§8.18.4.1），不使用 async_pending。
- **async_pending 与恢复任务**：async_pending 不受 operation 租约过期约束（租约字段在 `accept_async` 时清空），归属转到 `async_jobs.poll_generation`。
- **async_pending 与归档**：墓碑围栏的期限从终态时间起算，async_pending 与 uncertain 一样不得归档；其 spend_event 分区（按固定 event_at）在 operation 终态前不得清理，分区清理任务跳过。
- **async_pending 与级联**：见 §8.18.6.7。
- **积压隔离**：uncertain 积压计数同时计入 timed_out/lost 作业转来的 uncertain；async_pending 数量单独设上限（按 org，默认 10,000），超限时该组织的新异步作业准入 429，不影响同步调用。
- **计费政策**：operation 的 `charge_policy ∈ {Billable, MeteredOnly}`。`MeteredOnly`（`guardrail_cost_in_spend = false` 的 guardrail、订阅覆盖的 deployment，§8.20.5、§8.23.20）记录 UsageEvent 与金额，但不计入预算账户与计费 spend，rollup 的 `metered_only_cost` 列供展示。

operation 另记 `response_saved: bool`（§8.15 用于避免迟到结算复活资源）与 `settlement_basis`。

实现期回写 **[设计方决定]**（Phase 0 Task 13 review）：
- `settlement_basis` 列可空：`resolve`（人工核对）迁移到 settled 时不写 basis（五种取值都不适用），核对依据与金额只写 `billing_resolutions`；其余进入 settled 的迁移必须写 basis。
- operation 另记 `settlement_contract ∈ {metered, price_contract}`，准入（`admit`）时写入且不可变；恢复任务按该列选择迁移（price_contract 的 dispatched 租约过期按价格表 `Authoritative` 结算），不得在恢复时重新推导，避免与 worker 判断不一致使有价格工具进入 uncertain。price_contract 下 dispatched 只接受 `settle(Authoritative)` / `settle(Unknown)` / 租约过期，`settle_not_invoked` 与 `async_job_accepted` 拒绝。
- `resolve` / `resolve_not_executed` 同样校验 lease generation：人工核对先接管租约（generation + 1，§8.7"人工释放前须接管 generation"），再以新 generation 写入；由 async_pending 转来、租约字段已清空的 uncertain 也走同一接管步骤。

**墓碑围栏**：已结算或取消的 operation 在满足"距终态超过 `max_lease_ttl × 2 + reconciliation_sla`（默认 30 天）且其 spend_event 分区已到保留期"后，归档为不含正文与上游关联信息的最小记录并移出主表（`billing_operations_archive`，按月分区），主表只保留近期与未决记录。归档后迟到的同 operation_id 写入因主表与归档表的联合检查而被拒绝。

**人工核对落地面**：管理 API `GET /admin/v1/billing-operations?state=uncertain`、`POST /admin/v1/billing-operations/{id}/resolve`（§8.11）；能力 `billing:resolve` 仅授予 `platform_admin` 与显式委派的 `billing_admin` 角色（§6.2）；证据与决定写 `billing_resolutions` 表（§9）；进入 §11 验收矩阵。

**实现期回写（P2，计划 D23、D25、R9、E-T10-1、E-T10-2、E-T11-1、E-T12-1、E-T22-1；正式记录见 `adr_018`、`adr_020`）** **[设计方决定]**：
- **PartialEvidence 的 input（D25 / M1）**：上游未报告 input 时（`observed_input = None`）以准入时的 prompt 计数代替（不乘系数），input 记入 `input_uncached`，`ceil(已转发 output × safety_factor)` 记入 `output_text`，`usage_source = Estimated`（domain `billing::partial_usage`）。**终态重复（M2）**：domain 对终态上的事件返回 `AlreadyFinal`，`app::billing` 一律当作幂等成功返回已有结果，其他状态机的 `InvalidTransition` 原样上抛。**ContractEstimated（M7）**：结算必带估算用量（`usage_source == Estimated`），只在仓储一处强制。
- **结算入口（E-T10-1 ⑥）**：`settle` 只接受 `CacheHitSettle`、`SettleNotInvoked`、`Settle`（任一依据）；`submit_evidence`、`resolve`、`resolve_not_executed`、恢复的 `LeaseExpired` 各有独立方法。`operation_scope(op)` 只读返回 operation 的 `{org, team, project}`，人工核对由它构造授权 `Target`（不信任调用方）。
- **人工核对的范围（E-T10-2）**：`resolve` / `resolve_not_executed` 只作用于 `uncertain`；对 dispatched 在接管前即以 `InvalidTransition` 拒绝、零写入、不递增 generation（防止截断在途结算）。接管的可接受状态规则在 domain，与 `transition`/`fencing` 同处（`TakeOver::Resolution` 只允许 `uncertain`；租约过期的 dispatched 由恢复循环以 `TakeOver::Recovery` 接管，§8.7）。master key 与无属主的 key 调用核对一律 `Forbidden`（`billing_resolutions.actor_user_id NOT NULL`），app 层以 `billing:resolve` 授权（HTTP 与 RBAC 端点在 P10）。核对为金额只支持带 deployment 的模型组 operation，其他 uncertain operation（guardrail/tool/service）只能 `resolve_not_executed`，放宽归非 LLM operation 可进入 uncertain 的阶段。
- **墓碑表（R9）**：归档时同事务写不分区的 `billing_operation_tombstones(operation_id, request_month, final_state, settled_amount)`；结算与证据提交在主表未命中时以主键查它，命中即返回已有结果（`BEGIN` + S1 + S1b = 3 条，不加账户锁）。准入 S1 以 `request_month`（`request_id` ULID 时间戳所在 UTC 月）裁剪到归档表的单个分区做联合检查。
- **归档候选与不变量（D23、E-T12-1）**：归档候选按 `terminal_at < LEAST(now − older_than, 保留分区下界)` 并 `ORDER BY terminal_at` 走部分索引（`event_at ≤ terminal_at`），在 jobs 池执行，每批一个围栏事务。**不变量**：任何重放或补算的 request id 时间不得早于 `now − older_than`（归档与同键准入/计提重叠时会重新插入）；因此 PTU 回溯窗口必须小于 `older_than`（配置校验），P3 起的 request_id 来源同样遵守。`older_than` 取上文"墓碑围栏"的下限：2 × `billing.lease_ttl` + `billing.retention.reconciliation_sla`（默认 30 天 20 分钟），由 `app::jobs::fence_age` 派生，没有独立配置键（E-T23-2）。
- **accrue 的期间锚点（E-T22-1）**：固定期间计提的锚点规则与窗口校验见 §8.2；窗口外的同键重放返回 `InvalidBatch` 而不是 `Existing`（有意为之）。

PG 故障期间不接收新的计费调用。在途响应不能成功提交结算时不返回最终成功，内存重试仅用于缩短恢复时间，不能代替 PG 中的责任记录。这里保证已提交事实不丢、未知责任可追踪，并不声称能与外部 provider 组成分布式事务或自动重建其精确账单。PG 节点故障保证以 §4.1 的同步持久化及安全提升策略为前提，见 [PostgreSQL 同步复制文档](https://www.postgresql.org/docs/15/warm-standby.html)，核对日期为 2026-10-31

`spend_events` 以固定 event_at 按月 RANGE 分区，主键 `(event_at, event_id)`，事件关联 billing_operations。全局去重由不分区的 operation 终态转换保证，不使用分区表上的单列 `ON CONFLICT(request_id)`。重试保留原 event_at，跨月不能重新生成分区键。PostgreSQL 的分区唯一约束必须包含分区键，见 [官方限制](https://www.postgresql.org/docs/15/ddl-partitioning.html#DDL-PARTITIONING-DECLARATIVE-LIMITATIONS)，核对日期为 2026-10-31

spend_events 明细默认保留 13 个月，spend_rollups 永久保留。未决 operation 及其分区不得清理，已结算 operation 在详情过期后保留不含正文和 secret 的最小幂等墓碑，防止迟到任务重新扣费。rollup 主键包含 scope、period_type、period_start、model_group、provider，各行按固定主键顺序写入。预算账户按原始 operation/reservation 及账本审计核对，不从过期明细或 Redis 重建财务真相，不在线覆盖正在写入的账户

PG outbox 只传播已提交事实，不负责财务结算：业务事务只写一行 `event_outbox`，由选主的排序器（`outbox_sequencer`，带 `leader_epoch` 围栏）搬入有序的 `event_log` 并分配稠密序号，再由各目的地的投递 worker（多实例，按目的地租约领取，无需选主）按游标至少一次投递，接收方以 event_id 去重（§8.19.3）。单个目的地故障不影响结算与其他目的地。请求/响应正文默认不入账，按 team 开启时经过 redaction，Responses 正文保留规则由 §8.15 独立控制

### 8.8 成本与模型目录

- 移植 `cost`（Decimal 定价、分层价格）与 `model-catalog`（解析 `model_prices_and_context_window.json`、精确/大小写不敏感查找）。
- 目录来源：编译期内嵌快照 + 定时从配置 URL 刷新（移植 `model-catalog-refresh` 策略）+ DB 中按 deployment 的价格覆盖（自定义/私有模型）。
- 去掉旧目录中与 Python 实现绑定的字段解释，只解析定价与能力字段；目录字段到计量单位的映射见 §6.4，表外字段忽略并在加载报告中计数。
- **刷新由单点执行**，§8.16 的选主任务拉取远程目录并执行完整性校验（沿用官方规则，至少 50 个模型、条目数相对上一版收缩不超过 50%，参考 `model-catalog-refresh/src/policy.rs`）。通过后在同一事务写入 `catalog_versions`、递增 §8.12 的 revision 并发出通知。各实例按配置同步规则加载新版本，不承诺同一时刻切换，每个 operation 固定所用价格版本。失败保留 last-good 版本并告警，重载超出同步期限按 §8.1 停止新准入
- 每次准入固定当前 `price_version`（§8.7 已写入 billing operation），结算与事后核对都用该版本，可重算。
- **价格版本的完整定义**：`price_version = (catalog_version_id, overrides_revision)`。
  - `catalog_versions` 保存目录的**完整内容**（压缩），以及同版本的费用上界规则表（§7.2）、当时生效的全部 provider spec 的 `(id, spec_hash, 内容)`（结算契约与费用上界，§7.4.3）和 MCP 工具价格表，按版本可完整重算，实例重启从 DB 加载 active 版本。`doc_kind` 区分价格目录与 Anthropic beta header 目录（§8.23.19）。
  - 价格覆盖（`model_price_overrides`）、工具价格与成本调整（`cost_adjustments`：按 provider 或模型组的 margin 与 discount，§8.11.4）写入时生成不可变的版本行（`price_override_versions`），`overrides_revision` 指向它；请求中途修改覆盖价不影响已准入的 operation。
  - 补价：管理员为未定价模型补充覆盖价后，后台任务按新版本生成 `spend_adjustment` 事件（新事件，原事件不改写，§8.4.2.3）。
  - 启动时，二进制内嵌快照以内容 hash 幂等 upsert 为一个目录版本，但**只有** DB 中标记为 active 的版本被使用；滚动发布期间新旧二进制的内嵌快照不同，也不会导致不同实例使用不同价格。
- **供应链信任**：官方默认源是 GitHub raw 上的 `BerriAI/litellm` main 分支。默认**不开启**远程刷新；开启时 URL 必须显式配置，并可配置期望的内容签名或固定 commit。

### 8.9 可观测性

- **Trace**：OTel（OTLP gRPC/HTTP），遵循 GenAI semconv：`gen_ai.operation.name`、`gen_ai.provider.name`、`gen_ai.request.model`、`gen_ai.response.id`、`gen_ai.usage.input_tokens/output_tokens` 等；span 结构：`request` → `admission` / `router.attempt[n]` → `provider.call`。
- **Metrics**（Prometheus `/metrics`，命名 `litellm_*`；**标签基数约束**：只用 `model_group`、`provider`、`deployment`、`status_class`、`protocol` 等随部署规模而非租户规模增长的标签（组织私有的 model_group 与 deployment 数量随租户增长，因此非白名单组织的私有资源统一聚合为 `org_private`）；`org` 仅对引导配置中列出的白名单组织输出，其余聚合为 `other`；默认**禁止**以 team、key、user、end_user、request_id 作标签——这些维度通过 spend 查询、请求日志（§8.26）与 trace 获得；引导配置可显式开启有限的租户标签，受每指标序列上限折叠（§8.19.7），request_id 任何情况下都不作标签）：
  - 请求：请求数/失败数、端到端与上游时延、TTFT、网关自身开销、tokens、spend、缓存命中、deployment 状态/cooldown/fallback、亲和命中率、桥接有损次数（按桥接器）、被拒绝的请求级控制参数。旧 Prometheus 指标名到新指标的对应见 §8.19.7；MCP 指标见 §8.10.18，授权指标见 §8.17.12，请求日志丢弃计数见 §8.26.3。
  - **实现期回写（P3，计划 D29、D40、P-2、E-T28-1、E-T21-1 M3、E-T22-2）** **[设计方决定]**：请求与路由指标经 `ports::telemetry::Metrics` 记录（`infra-telemetry` 持有 `prometheus` 注册表，`/metrics` 端点在 P8）。指标名为 `litellm_requests_total`、`litellm_request_failures_total`、`litellm_request_duration_seconds`、`litellm_upstream_duration_seconds`、`litellm_ttft_seconds`、`litellm_gateway_overhead_seconds`、`litellm_tokens_total{direction}`、`litellm_spend_total`、`litellm_cache_hits_total`、`litellm_cache_misses_total`、`litellm_fallbacks_total`、`litellm_affinity_hits_total`、`litellm_affinity_misses_total`、`litellm_bridge_lossy_total{bridge, field}`、`litellm_request_control_rejected_total{control}`、`litellm_continuity_provenance_invalid_total`。
    - **标签与基数**：只用 `org`、`model_group`、`provider`、`protocol`、`status_class`，另有 `direction`、`bridge`、`field`、`control`；`model_group` 取模式名（不用 `captured_model`），非白名单组织的私有资源折叠为 `org_private`，其 `org` 标签为 `other`，租户无法放大基数，`control` 标签映射到封闭集合，未知名一律折为 `other`；team、key、user、end_user、request_id 不作标签。span 的 `gen_ai.request.model` 用 model group 名，不用客户端实际模型名或 `captured_model`。
    - **请求计数的口径**：`status_class` 取 `2xx`、`4xx`、`5xx` 或有界值 **`cancelled`**；客户端离开（流式 `client_left`、非流式取消）计入 `cancelled`，不计入 `litellm_request_failures_total`。embeddings 的根 operation（part 0，零费用 `NotInvoked`）不计请求，只有各 part 计。fan-out 部分失败时已成功 part 的 tokens 与 spend 照常计入（账本已计费而指标为 0 属口径错误）。**失败请求（没有任何 deployment 服务的请求）的 `provider` 标签为 `none`**，扇出部分失败的 tokens 与 spend 落在该序列；缓存命中请求的 `provider` 取来源 deployment 的 provider，与该次 `cache()` 计数一致，命中 tokens 口径同此。负成本钳到 0 时记一条限频 WARN（不含租户数据）。
    - **`litellm_deployment_state` 归 P8**：它需要 gauge 或在 scrape 时读取路由健康，属于暴露 `/metrics` 端口的任务，P3 不做，P8 计划 Interfaces 同步；P3 也没有发射点的 `CooldownOpened` 与 `litellm_deployment_cooldowns_total`，发射方实现时再加。`LossyReport::record` 在桥接接入管道的任务接线（Task 46 关账核对 src 调用点不为零，否则删除）。`lgw_k8s_pods` 与 `lgw_k8s_dns_errors_total`（§8.14.1）在 P3 没有发射点，归属 P8 与 `litellm_deployment_state` 一并实现。count_tokens 的 overhead 含对冲等待，流式 `provider.call` span 没有 `gen_ai.usage.*`，均为已接受的口径。
  - 计费：未决 operation 数与最老年龄（按状态 reserved/dispatched/async_pending/uncertain）、恢复任务滞后、outbox 与 `event_log` 积压及各目的地游标延迟、`price_missing` 次数、准入/结算事务时延与锁等待时间、异步作业轮询吞吐。
  - 配置传播：每实例的快照版本与年龄、NOTIFY 端到端延迟、LISTEN 重连次数。
  - 后台任务：每个任务的最近成功时间、失败次数、当前 leader。
  - 上述每类均配 SLO 告警规则（随部署产物提供）。
- **日志**：`tracing` JSON 结构化日志；移植官方 `tracing` crate 的 `SecretRedactor`，所有 `SecretValue` 在 `Debug`/日志中自动脱敏。
- **审计**：所有管理面写操作写 `audit_log`（谁、何时、对象、前后差异）。

### 8.10 MCP 网关（app::mcp + infra-mcp）

> 旧系统来源以 `P/` 表示 `litellm/proxy/`，`R/` 表示官方 `litellm-rust/crates/`。旧系统中 MCP 相关代码约 2.5 MB Python（`P/mcp_server/` 共 90 个文件，其中 `mcp_server_manager.py` 37 万字节、`auth/user_api_key_auth_mcp.py` 25 万字节），本节逐项列出对等能力并给出新设计；"不适用"项单独列出并附理由。

#### 8.10.1 范围、术语与总体决定

| 术语 | 含义 |
|---|---|
| 下游（downstream） | 连接网关的 MCP 客户端（Claude Code、Cursor、IDE、Agent SDK、网关自身的 LLM tool bridge） |
| 上游（upstream） | 网关代理的 MCP server（HTTP、SSE、stdio、OpenAPI 生成） |
| 网关会话 | 下游 `Mcp-Session-Id`（streamable HTTP）或 `session_id`（旧式 SSE）标识的会话 |
| 上游会话 | 网关作为 MCP 客户端与某个上游建立的会话（上游的 `Mcp-Session-Id`、SSE 连接或 stdio 进程） |
| 流持有者（stream owner） | 当前持有某个网关会话服务端→客户端 SSE 连接的网关实例 |
| sandbox-runner | 独立部署的执行服务，负责 stdio MCP 进程与 harness/sandbox 工作负载（§8.10.13） |

总体决定：

1. **[决定]** 全量对等：附录 A.2 MCP 组全部路由、§8.20 的三种 MCP guardrail 模式、告警 `mcp_tool_description_blocked`/`mcp_pinned_tools_changed`、LLM tool bridge、sampling/elicitation 全部实现。
2. **[决定]** 网关进程不运行 Python、不 fork 任何用户指定的可执行文件。stdio MCP 只在 sandbox-runner 中执行，Python 写的 MCP server 可以作为用户工作负载运行在 sandbox 内。
3. **[决定]** 有状态 MCP 会话存 Redis，网关实例无状态，任一实例可服务任一会话的请求。服务端推送依赖"流持有者 + Redis 转交 + `Last-Event-ID` 续传"（§8.10.5）。
4. **[决定]** 计费以 PG 为准，MCP 工具调用走 §8.2/§8.7 的同一账本。
5. **[设计方决定]** 管理面路径、字段命名不兼容旧系统（§2.1），能力对等；数据面 MCP 协议路径保持旧路径形状（`/mcp`、`/{server}/mcp`、`/mcp/{server}`、`/toolset/{name}/mcp`、`/mcp/proxy`、`/mcp/sse`、`/.well-known/*`），因为这些路径被 MCP 客户端配置与 RFC 9728 发现流程直接引用，改变路径等于破坏外部协议契约。

#### 8.10.2 能力对等清单

| # | 能力 | 旧系统来源 | 新设计 |
|---|---|---|---|
| 1 | 下游 streamable HTTP（有状态 + 无状态） | `P/mcp_server/server.py`（`session_manager_stateful/stateless`，L705-716） | §8.10.5 |
| 2 | 下游旧式 SSE（`/mcp/sse`、`/mcp/sse/messages`） | `server.py` L3029-3037，`sse_transport.py` | §8.10.5，移植 `R/gateway-mcp/src/legacy.rs` |
| 3 | 按 server 作用域的端点 `/{server}/mcp`、`/mcp/{server}` 与 `x-mcp-servers` 头收窄 | `P/proxy_server.py` L22115，`server.py` | §8.10.5 |
| 4 | toolset 端点 `/toolset/{name}/mcp` | `P/proxy_server.py` L21983，`server.py::apply_toolset_scope` | §8.10.7 |
| 5 | MCP proxy 模式 `/mcp/proxy`（只暴露 search/schema/call 三个虚拟工具，工具以不透明 id 引用） | `P/proxy_server.py` L21933，`tool_search.py::handle_mcp_proxy_tool` | §8.10.11 |
| 6 | 协议版本 2024-11-05 / 2025-03-26 / 2025-06-18 / 2025-11-25 / 2026-07-28，版本白名单与禁用能力（prompts/resources） | `litellm/types/mcp.py::MCPSpecVersion`，`capabilities.py` | §8.10.5 |
| 7 | 2026-07-28 的 `InputRequiredResult` 续传（无会话 elicitation/sampling 往返）与加密 continuation | `interactions.py`、`state_tokens.py` | §8.10.5 |
| 8 | 聚合 tools/prompts/resources/resource templates，名称前缀、`short_prefix`、alias、展示名与描述覆盖 | `operations.py`、`utils.py::add_server_prefix_to_name`、`catalog.py` | §8.10.6 |
| 9 | 跨实例分页游标（AES-GCM 加密、10 分钟过期、上游 `_meta.revision` 一致性） | `catalog.py::paginate_catalog`、`P/mcp_server/README.md` | §8.10.6 |
| 10 | 聚合部分失败的 per-server outcome（`_meta["litellm.ai/server_outcomes"]`） | `faults/`、`R/gateway-mcp` | §8.10.6 |
| 11 | allowed_tools / disallowed_tools / allowed_params（工具参数白名单） | `MCPServer` 字段，`operations.py::filter_tools_by_allowed_tools` | §8.10.6 |
| 12 | 工具 pinning 与描述漂移检测，描述 guardrail 扫描 | `tool_catalog_guard.py`、`mcp_management_endpoints.py` pin/unpin | §8.10.6 |
| 13 | resources/subscribe、`subscriptions/listen`、list_changed 通知 | `subscriptions.py` | §8.10.10 |
| 14 | sampling（上游请求由网关 LLM 服务，按 model preferences 选模型、预算、guardrail） | `sampling_handler.py` | §8.10.10 |
| 15 | elicitation 中继（表单与 URL 模式，按 server `allow_elicitation`） | `elicitation_handler.py`、`interactions.py` | §8.10.10 |
| 16 | roots、progress、cancellation 中继 | `R/gateway-mcp/src/relay.rs`，`operations.py::_guarded_progress_callback` | §8.10.10 |
| 17 | REST 工具接口 `/mcp-rest/tools/list`、`/mcp-rest/tools/call` | `rest_endpoints.py` | §8.10.8 |
| 18 | 管理测试接口 `/mcp-rest/test/connection`、`/mcp-rest/test/tools/list`（含 OpenAPI 预览） | `rest_endpoints.py` L1858、L1892 | §8.10.15 |
| 19 | 上游传输 http、sse、stdio | `types/mcp.py::MCPTransport`、`upstream.py`、`mcp_server_manager.py` | §8.10.9、§8.10.13 |
| 20 | stdio 命令白名单（`npx/uvx/python/node/docker/deno` + 扩展）、`LITELLM_ENABLE_MCP_STDIO` 开关、`${X-Header}` 环境变量模板 | `upstream.py::_stdio_config`、`stdio_gate.py`、`mcp_server_manager.py::build_stdio_env` | §8.10.13（改为 sandbox-runner） |
| 21 | OpenAPI → MCP（`spec_path`，按 operation 生成工具） | `openapi_to_mcp_generator.py` | §8.10.14 |
| 22 | 12 种上游认证方式（none、api_key、bearer_token、basic、authorization、token、oauth2、aws_sigv4、oauth2_token_exchange、oauth2_id_jag、true_passthrough、oauth_delegate）+ 旧标志 `delegate_auth_to_upstream`、`oauth_passthrough`、`dcr_bridge`、`per_server_oauth_discovery` | `types/mcp.py::MCPAuth`、`outbound_credentials/` | §8.10.9 |
| 23 | 网关作为 OAuth 授权服务器 / 受保护资源（RFC 8414/9728、DCR、PKCE、bridge token、CLI auth、introspect/revoke、JWKS、CIMD） | `discoverable_endpoints.py`、`gateway_dcr_flow.py`、`bridge_token_flow.py` | §8.10.12 |
| 24 | BYOK（用户自带上游 API key）与 BYOK OAuth 页面流 | `byok_oauth_endpoints.py`、`db.py`、`byok_credential_cache.py` | §8.10.9、§8.10.12 |
| 25 | 按用户的 OAuth token 存储、刷新、撤销与状态查询 | `outbound_credentials/per_user_oauth_store.py`、管理路由 `oauth-user-credential` | §8.10.9 |
| 26 | token exchange（RFC 8693）、ID-JAG、SSO assertion 存储与刷新、identity binding | `idp_token_exchange.py`、`id_jag_grant.py`、`outbound_credentials/sso_assertion_*`、`oauth_identity_binding.py` | §8.10.9 |
| 27 | user env vars（server 声明 `scope=global\|user` 变量，`${NAME}` 插入 static_headers，缺失返回 412 与设置链接） | `utils.py::parse_admin_env_vars`、`mcp_server_manager.py::_resolve_static_headers_with_env_vars` | §8.10.9、§8.10.13 |
| 28 | 权限：key/team/user/end-user/org/project 的 `mcp_servers`、`mcp_access_groups`、`mcp_tool_permissions`、`blocked_tools`、`mcp_toolsets`、`mcp_tool_search_enabled`；server 的 `allow_all_keys`、`available_on_public_internet` | `schema.prisma::LiteLLM_ObjectPermissionTable`、`auth/user_api_key_auth_mcp.py` | §8.10.7 |
| 29 | 客户端应用白名单（`mcp_allowed_clients`，JWT claim 或客户端头识别） | `client_allowlist.py` | §8.10.7 |
| 30 | toolsets（跨 server 工具集合）CRUD 与授权 | `toolset_db.py`、管理路由 `/toolset` | §8.10.7 |
| 31 | 语义工具过滤（chat 请求中 MCP 工具按 embedding 相似度取 top-K） | `P/hooks/mcp_semantic_filter/`、`semantic_tool_filter.py` | §8.10.11 |
| 32 | 工具搜索虚拟工具（`mcp_tool_search`/`mcp_tool_call`、agent search、skill search） | `tool_search.py` | §8.10.11 |
| 33 | 工具调用计费（`default_cost_per_query`、`tool_name_to_cost_per_query`、hook 改写 `response_cost`）、按工具日统计 | `cost_calculator.py`、`LiteLLM_DailyToolSpend`、`LiteLLM_SpendLogToolIndex` | §8.10.16 |
| 34 | 每 server `rpm`、`max_concurrent_requests`、`timeout` | `operations.py::_enforce_mcp_server_rate_limit`、`mcp_server_manager.py::_server_call_semaphores` | §8.10.8 |
| 35 | guardrail：`pre_mcp_call`、`during_mcp_call`、`post_mcp_call`，以及工具描述扫描 | `litellm/types/guardrails.py::GuardrailEventHooks`、`guardrail_translation/handler.py` | §8.10.8 |
| 36 | server 管理：CRUD、import、临时 server（`/server/oauth/session`，约 5 分钟内存缓存）、健康检查 | `mcp_management_endpoints.py` | §8.10.15 |
| 37 | 提交与审核（team 成员提交 → 管理员 approve/reject，`approval_status`） | 同上 L1587、L1722、L1836、L1880 | §8.10.15 |
| 38 | 公开目录：`/registry.json`（MCP registry 规范，`enable_mcp_registry`）、`/public/mcp_hub`、`/make_public` | 同上 L1165、L3356，`P/public_endpoints/public_endpoints.py` L339 | §8.10.15 |
| 39 | 发现目录：`/discover`（内置精选 MCP server 清单 `mcp_registry.json`）、`/openapi-registry`（内置 OpenAPI 清单） | 同上 L3444、L3510 | §8.10.15 |
| 40 | 会话管理：`GET/DELETE /sessions`（按 client、user 分组，按前缀或 user 终止） | 同上 L1663、L1687；`server.py` L1499-1597 | §8.10.5 |
| 41 | `user_mcp_management_mode`（`restricted`/`view_all`，非管理员看到的 server 范围） | 同上 `_get_user_mcp_management_mode` | §8.10.7 |
| 42 | LLM tool bridge：Responses/Chat 请求中 `{"type":"mcp","server_url":"litellm_proxy[/mcp/<name>]"}` 由网关执行工具循环，按轮计费 | `litellm/responses/mcp/*`（`litellm_proxy_mcp_handler.py`、`round_billing.py`） | §8.10.17 |
| 43 | `/network/client-ip`（返回网关看到的客户端 IP，用于配置 public/private 判定） | `mcp_management_endpoints.py` L1153 | §8.10.15 |
| 44 | 语义过滤与工具搜索设置读写（`/get\|update/mcp_semantic_filter_settings`、`mcp_tool_search_settings`） | `P/ui_crud_endpoints/proxy_setting_endpoints.py` L1524-1698 | §8.10.11 |
| 45 | MCP 调试头与上游错误诊断（脱敏后返回上游状态） | `mcp_debug.py` | §8.10.18 |
| 46 | managed agent 访问 MCP（agent 身份调用 MCP） | `auth/managed_agent_access.py` | §8.10.7 |

不适用项（附理由，进入附录 A 审阅）：

| 旧能力 | 处理 | 理由 |
|---|---|---|
| `config.yaml` 中的 `mcp_servers` | 由 seed 文件（§8.12）与管理 API 取代 | §2.1 不兼容 `config.yaml` |
| `legacy_callbacks.py`（Python `CustomLogger` 的 MCP hook） | 由插件 `pre/during/post` hook 与 webhook 取代 | §8.19，零 Python |
| `oauth2_flow_backfill.py`、`oauth_issuer_stamp_backfill.py`（旧数据回填） | 不实现 | 新系统不迁移旧数据（§2.2） |
| `custom_code` guardrail 对 MCP 的支持 | 由 CEL 规则与 webhook guardrail 取代 | §8.20 |
| `LITELLM_SALT_KEY` 驱动的游标/continuation 加密 | 改用 KEK 派生的状态密钥环 | §8.10.6，§8.13 |

#### 8.10.3 分层与 crate 归属 **[设计方决定]**

| 层 | 内容 |
|---|---|
| `domain::mcp` | `McpServer`、`UpstreamTransport`、`UpstreamAuth`（tagged enum，每种认证一个变体，§8.10.9）、`ToolRef`、`ToolName`（前缀编码/解码纯函数）、`McpPermissionSet`（交集运算）、`PinnedCatalog`（漂移计算）、`McpSession` 状态机、`ContinuationState`、`McpVariable`（§8.10.13）、工具价格契约 |
| `app::mcp` | 用例：会话建立与恢复、聚合列举、工具调用管道、sampling/elicitation 中继、OAuth 授权服务器流程、BYOK/用户凭证、提交审核、toolset、语义过滤、LLM tool bridge 的工具执行端口 |
| `ports::mcp` | `McpSessionStore`、`McpEventBus`、`UpstreamConnector`（按传输建立上游 MCP 客户端）、`UpstreamCredentialStore`、`OAuthStateStore`、`SandboxRunner`（§8.10.13）、`EmbeddingIndex`（语义过滤与工具搜索） |
| `infra-mcp` | 基于 `rmcp` 的上游连接器（streamable HTTP、SSE 客户端、经 sandbox-runner 的 stdio 桥）、OpenAPI 工具执行器、Redis 会话存储与事件总线、OAuth 出站（token 端点、DCR、元数据发现） |
| `api-http::mcp` | 下游传输（streamable HTTP、旧式 SSE）、`/.well-known/*` 与 OAuth 端点、`/mcp-rest/*`；管理路由在 `api-http::admin` |
| `sandbox-runner`（新 bin crate） | 独立服务，§8.10.13；与网关共享 `domain`、`ports::sandbox` 契约与 `infra-http`，不依赖 `app` |

`rmcp` 版本固定为 `=3.8.0`（P0-R 原型所用版本，见 `docs/adrs/adr_008_mcp_session_resumption_with_rmcp.md`；官方 `gateway-mcp` 的 `=3.4.1` 不沿用），升级必须经过 §11 的 MCP 互操作测试矩阵（5 个协议版本 × 3 种下游传输），并重跑 adr_008 列出的 P7 后续测试——`SessionManager`、`SessionState` 与 `LocalSessionManager` 的若干源码行为（`resume` 忽略会话 id、`{sid}:common` 流 id、`close_session` 不删存储项）是本设计依赖的面，每次升级逐项复核。

#### 8.10.4 数据模型

**`mcp_servers`**：

| 列 | 说明 |
|---|---|
| `id`、`owner_org`（可空）、`name`、`alias`、`short_prefix` | `(owner_org, name)` 唯一（`NULLS NOT DISTINCT`）；`name` 与 `alias` 满足前缀字符集（`[a-z0-9_]`，不含分隔符），`short_prefix` 全局唯一，用于工具名短前缀 |
| `description`、`instructions`、`mcp_info`（JSONB：logo、文档链接、分类，不含价格） | 展示与 `initialize` 指令合并 |
| `transport` | 枚举 `http`、`sse`、`stdio`、`openapi` |
| `url` | http/sse 必填，规范化后写入；`credential` 的 `allowed_origins` 必须覆盖该 origin（§6.3） |
| `protocol_version` | `auto` 或固定版本；`2026-07-28` 不可与 `sse` 组合（旧系统 `validate_mcp_protocol_transport`） |
| `stdio_spec_id` | stdio 指向 `mcp_stdio_specs`（§8.10.13），其他传输为空 |
| `openapi_spec_id` | openapi 指向 `mcp_openapi_specs`（§8.10.14） |
| `auth`（JSONB，domain 校验的 `UpstreamAuth` 变体，不含 secret）、`credential_id`（可空，引用 `credentials`）、`oauth_client_id`（可空，引用 `mcp_oauth_clients`） | §8.10.9 |
| `static_headers`（JSONB，允许 `${VAR}` 模板）、`forward_headers`（旧 `extra_headers`，允许从下游请求透传的头名单） | 透传头禁止 `authorization`、`cookie`、`x-litellm-*`，除非 auth 变体显式声明 |
| `allowed_tools`、`disallowed_tools`、`allowed_params`（JSONB `tool → [param]`）、`tool_display_names`、`tool_descriptions` | §8.10.6 |
| `disabled_capabilities` | `prompts`、`resources` 子集 |
| `allow_sampling`、`allow_elicitation`、`sampling_default_model_group_id` | §8.10.10 |
| `timeout_ms`、`max_concurrent_requests`、`rpm` | §8.10.8 |
| `visibility` | 枚举 `granted`（默认，需 grant）、`all_keys`（旧 `allow_all_keys`：对所有授权组织内的 key 可见，仍受 key/team 收窄）；组织私有 server 只能在本组织内 `all_keys` |
| `network_exposure` | 枚举 `public`、`internal_only`（旧 `available_on_public_internet=false`：仅来自配置的内网 CIDR 的调用方可见） |
| `byok` | `{enabled, description[], help_url}`（旧 `is_byok`、`byok_description`、`byok_api_key_help_url`） |
| `approval_status` | `active`、`pending_review`、`rejected`、`disabled`；`submitted_by`、`submitted_at`、`reviewed_by`、`reviewed_at`、`review_notes` |
| `public_listing` | 是否出现在 `/registry.json` 与 MCP hub（旧 `/make_public`） |
| `source_url`、`config_version`、`version`、`created_*`、`updated_*`、`deleted_at` | `config_version` 在影响连接或目录的字段变化时递增，用于缓存键、上游会话失效与续传 target digest |

**`mcp_server_health`**（新表，不进配置快照）：`server_id`、`status`（`healthy`/`reachable`/`unhealthy`/`unknown`）、`checked_at`、`error_class`（脱敏枚举，不存上游原文）、`checked_by_instance`。旧系统写在 server 行内（`status`、`last_health_check`、`health_check_error`），新系统拆出，避免健康检查写入递增 `config_revision`。

**`mcp_pinned_catalogs`**：`server_id`、`tool_name`（上游原名）、`description`、`input_schema`、`pinned_by`、`pinned_at`；主键 `(server_id, tool_name)`。

**`mcp_tools`**（工具身份表）：`id`、`server_id`、`tool_name`（上游原名）、`first_seen_at`、`last_seen_at`、`last_description_hash`；唯一 `(server_id, tool_name)`。用于计费 rollup 维度、管理 UI 工具清单，并作为 §8.11.5 工具注册表（`tools`）中 MCP 来源工具的身份；对等旧 `LiteLLM_ToolTable` 的工具策略存 `tool_policies`（§8.11.5，由 §8.20 的工具策略引擎读取），不在本表重复。目录刷新时 upsert，不在请求热路径上写。

**`mcp_toolsets`**：`id`、`owner_org`（可空）、`name`、`description`、`version`；`mcp_toolset_tools`：`(toolset_id, server_id, tool_name)` 主键。`(owner_org, name)` 唯一。

**access group**：使用 §8.11.2 的 `access_groups` 实体（成员 kind 为 `mcp_server`，与模型组、agent 共用同一实体与成员表 `access_group_members`）。旧系统的 `mcp_access_groups` 是 server 行上的字符串数组，新系统改为实体成员关系，便于授权与审计。

**`mcp_permissions`**（替代旧 `LiteLLM_ObjectPermissionTable` 中的 MCP 字段）：每个主体一行，`subject_kind ∈ {org, team, project, key, user, end_user, agent}`、`subject_id`、`servers[]`、`access_groups[]`、`toolsets[]`、`tool_allow`（JSONB `server_id → [tool]`）、`tool_block[]`、`tool_search_enabled`（三态）、`version`。§8.10.7 定义合并语义。

**凭证与状态表**（§8.10.9、§8.10.12）：`mcp_oauth_clients`、`mcp_user_credentials`、`mcp_user_variables`、`mcp_sso_assertions`、`oauth_grants`、`mcp_stdio_specs`、`mcp_openapi_specs`。

**价格**：沿用 `mcp_tool_prices`（server、tool 或 `*`、单价、币种）并随 `price_version` 版本化（§8.8）。

#### 8.10.5 下游传输、会话与多实例

**路由**（全部挂在认证中间件之后，`/.well-known/*` 与 OAuth 端点除外）：

| 路径 | 方法 | 说明 |
|---|---|---|
| `/mcp`、`/mcp/` | POST/GET/DELETE | 聚合全部可见 server |
| `/mcp/{server}`、`/mcp/{server}/mcp`、`/{server}/mcp` | 同上 | 作用域收窄到一个 server（按 name/alias/id 解析，§6.3 的组织私有优先规则） |
| `/toolset/{name}/mcp` | 同上 | 作用域收窄到 toolset，必须在 `/{server}/mcp` 之前匹配 |
| `/mcp/proxy` | 同上 | MCP proxy 模式（§8.10.11） |
| `/mcp/sse`、`/mcp/sse/messages?session_id=` | GET、POST | 旧式 HTTP+SSE（2024-11-05） |
| `/mcp/enabled` | GET | 返回 `{"enabled": true}` |

`x-mcp-servers` 头与路径作用域只能收窄、不能扩大授权集合（`R/gateway-mcp` AGENTS 约定）。下游提交的 `x-mcp-toolset-id` 头一律删除，toolset 作用域只能来自路由（旧系统 `server.py` L2527 的防伪造）。Host 与 Origin 校验沿用 `R/gateway-mcp/src/routes.rs`（`allowed_hosts`、`allowed_origins` 来自引导配置）。

**协议版本**：网关公告的版本集合在引导配置中配置（默认五个版本全部开启），`MCP-Protocol-Version` 不在集合内返回 400；`/mcp/sse` 拒绝 `2026-07-28`。`disabled_capabilities`（全局与 server 级）从 `initialize` 能力与 `discover` 结果中移除对应能力，调用被禁用能力返回 JSON-RPC `-32601`。

**会话模式选择**（沿用旧系统规则，`server.py` L2583-2651）：带 `Mcp-Session-Id` 或方法为 `initialize` 的请求走有状态路径；其他请求走无状态路径（curl、Inspector、只调用工具的客户端）。2026-07-28 客户端默认无状态，交互通过 continuation 完成（见下文）。

**会话记录**（Redis，`lgw:mcp:sess:{sid}`，hash tag 保证同 slot）：

| 字段 | 说明 |
|---|---|
| `owner_fp` | 会话所有者指纹：认证中间件提供的稳定 principal id（key id、user id 或 OAuth subject），否则为凭证摘要 + 作用域 + `x-mcp-servers`（`R/gateway-mcp/src/sessions.rs::fingerprint`）。不同指纹的请求返回 404 `foreign_session`，不泄露会话是否存在 |
| `principal_ref`、`config_generation` | 恢复会话时重新加载 principal 并按当前授权重新计算可见集合；不缓存授权结果，授权变更对已有会话立即生效 |
| `scope` | 路由作用域（server / toolset / proxy 模式） |
| `protocol_version`、`client_caps`、`client_info` | `initialize` 协商结果，恢复时用于 rmcp 会话重建 |
| `upstream` | `server_id → {upstream_session_id, credential_fp, config_version}`；上游会话按（网关会话, server, 凭证指纹）隔离，`config_version` 或凭证变化时丢弃并重建 |
| `stream_owner`、`stream_epoch` | 当前持有 GET SSE 流的实例 id 与单调递增的 epoch |
| `created_at`、`last_seen`、`in_flight` | 空闲超时与管理视图 |
| `state` | `active` / `terminated`（管理员终止后保留墓碑，TTL = 空闲超时，期间同 id 请求返回 404） |

- 空闲超时默认 30 分钟（旧 `_STATEFUL_SESSION_IDLE_TIMEOUT_SECONDS`），每次请求刷新 TTL。`in_flight > 0` 的会话不因空闲过期，`in_flight` 用带实例 id 的租约计数（实例崩溃时由租约 TTL 自动回收），不使用裸 `INCR/DECR`。
- 每个所有者最多 100 个活动会话（旧 `_MAX_STATEFUL_SESSIONS_PER_OWNER`），用 `lgw:mcp:owner:{fp}` 有序集合（按 last_seen）维护；超过时驱逐该所有者最旧的空闲会话，全部在途则 `initialize` 返回 429。
- 全局索引 `lgw:mcp:sessions`（按 org 分桶的有序集合）供管理查询，查询按 cursor 分页，不做全量 `SCAN`。

**请求处理**：任一实例收到带会话 id 的 POST 时，从 Redis 读取会话记录，以 `rmcp` 的会话恢复接口重建服务端会话上下文（协商能力、作用域），在本实例上执行请求。

**rmcp 扩展点与网关补足的防线**（P0-R 已定，`docs/adrs/adr_008_mcp_session_resumption_with_rmcp.md`，**[设计方决定]**，P7 测试通过前保持该标记）：`infra-mcp` 实现 `RedisSessionStore`（rmcp `SessionStore`，`SessionState` 存于 `lgw:mcp:sess:{sid}` 的 `init` 字段，墓碑记录 `load` 返回 `None`）、`RedisEventStore`（rmcp `EventStore`，replay 后持续 tail 直到流被 revoke 或客户端断开）与 `GatewaySessionManager`（包装 `LocalSessionManager`），前置一个 axum 所有权层。rmcp 3.8.0 自身缺少下列规则，原型观察到 S7（跨会话事件泄露）、S8（rmcp 没有跨实例所有权检查，同一会话在两个实例上各自恢复 worker；POST 由任一实例服务是本设计允许的，单一所有者只针对 GET/resume 流），以及 resume 失败时 rmcp 返回空的 200 流（`tower.rs:1925-1958`），因此以下四条为强制防线：

- **事件 id 按会话授权，禁止跨会话回放**：事件 id 携带会话绑定标记；`resume(id, last_event_id)` 与 2026-07-28 无状态 `Last-Event-ID` 路径都先校验该事件属于当前会话与当前 principal，不符时拒绝（不返回任何事件）。请求流（UUID 流 id）在首个事件时登记 `stream_id → sid` 映射。
- **单一所有者校验**：所有权层先校验 `owner_fp`（不符返回 404 `foreign_session`）与墓碑；standalone GET 与 resume 都经 `stream_epoch` 的 Lua CAS 取得流持有权，输家的流由 `revoke` 关闭，任一时刻一个会话只有一个流持有者（POST 不取持有权，可由任一实例服务）。
- **会话持久化失败则 `initialize` 失败**：`initialize_session` 在返回前写入会话记录，写入失败即返回错误、不下发 `Mcp-Session-Id`（rmcp 默认只记 `warn` 并照常返回会话 id，不沿用）。
- **回放失败必须报错，禁止静默空流**：带 `Last-Event-ID` 的 GET（有状态 resume 与 2026-07-28 无状态路径）由所有权层在交给 rmcp 之前完成事件 id 归属校验并取得回放流；事件 id 不属于当前会话或 principal 返回 404 `foreign_session`，事件存储不可用或 `replay_events_after` 出错返回 503，均不返回 200。响应已开始后回放或 tail 中途失败，先写一条显式错误事件（`notifications/message`，level `error`）再关闭流，客户端据此重连。不沿用 rmcp 在 `resume` 失败时返回空 200 流的行为。窗口外但归属合法的事件 id 仍按下文"回放窗口"补发整窗并先发 `warning`。

adr_008 的 10 项 P7 后续测试（真实 Redis 单点与集群重跑 S1–S8，其中 S7 跨会话事件 id 被拒绝并返回错误、S8 以 GET/resume 流断言只有一个流持有者；SIGKILL 续传、SIGTERM 排空、并发恢复只留一个持有者、窗口外回放、跨实例 elicitation 回应、Redis 不可用时 `initialize` 失败、无状态跨 principal 事件 id 被拒、`keep_alive` 关闭后从 Redis 恢复且不重复副作用、回放时事件存储故障返回错误或显式错误事件而非空 200 流）是 P7 的退出条件。POST 的响应流（JSON 或 SSE）由接收该 POST 的实例持有，期间上游发起的 sampling/elicitation/roots/progress 通过这条响应流发给客户端，不需要跨实例转交。

**客户端对服务端请求的回应**（JSON-RPC response，例如 elicitation 结果）可能落在另一个实例：等待方实例在 `lgw:mcp:pending:{sid}:{rpc_id}` 写入自身实例 id（TTL = 该请求超时），接收方实例查到等待方后经 Redis sharded pub/sub 频道 `lgw:mcp:inst:{instance_id}` 转交；等待方已不存在时返回 404 并丢弃。转交消息只包含会话 id、rpc id 与响应正文，不含凭证。

**GET 流与推送**：

- 服务端主动消息（`notifications/tools/list_changed`、`resources/updated`、日志、无关联请求的 progress）写入会话事件流 `lgw:mcp:ev:{sid}`（Redis Stream，`XADD MAXLEN ~ N`），并向 `stream_owner` 的实例频道发布"有新事件"通知，持有者以 `XRANGE` 拉取并写出 SSE。事件 id = `{stream_epoch}-{redis_stream_id}`。
- 回放窗口 **[设计方决定]**：默认保留 5 分钟且最多 1000 条（引导配置可调），事件流 key 的 TTL 等于回放窗口。客户端以 `Last-Event-ID` 重连时，若该 id 仍在窗口内则从其后补发；不在窗口内时补发窗口内全部事件，并先发一条 `notifications/message`（level `warning`）说明可能丢失通知，客户端应重新 `tools/list`。不伪造"无丢失"。
- 流持有权：新 GET 以 CAS（Lua：比较 `stream_epoch` 后写入新 owner 与 epoch+1）取得持有权，旧持有者收到频道上的 `revoke` 后关闭其 SSE；旧持有者若已崩溃，epoch 更新即生效。同一会话同一时刻只有一个 GET 流，符合 MCP 规范对单流的要求。
- 上游订阅监听（resources/subscribe、`subscriptions/listen`）由流持有者实例建立；持有权转移时新持有者按会话记录中的订阅集合重建上游监听，旧持有者关闭其监听。监听期间每次推送前重新检查授权（旧 `subscriptions.py::_recheck_authorization`），授权撤销即关闭订阅并推送 `notifications/message`。
- 实例 SIGTERM：停止接受新 GET；对持有的流写出 `retry` 字段后关闭，客户端重连到其他实例并续传；在途 POST 按 §4.1 的 `shutdown_grace` 排空。

**旧式 SSE（`/mcp/sse`）**：2024-11-05 传输没有续传语义，会话的 rmcp 服务运行在持有 SSE 连接的实例上。`/mcp/sse/messages` 落在其他实例时，经实例频道转交给持有者（会话记录中 `transport = legacy_sse`、`stream_owner`），持有者不存在返回 404，客户端须重新连接。这是该传输的固有限制，在附录 A 中注明；文档建议需要跨实例高可用的客户端使用 streamable HTTP。旧系统 README 记录"elicitation 只在 `/mcp/sse` 上验证可用"，新系统在 streamable HTTP 上同样支持 elicitation（会话恢复不丢失 `initialize` 状态），两者都进入 §11 互操作矩阵。

**2026-07-28 无状态交互（MRTR）**：上游返回 `InputRequiredResult` 时，网关先就地处理自身可应答的输入请求（例如由网关服务的 sampling），把剩余的 elicitation 请求连同加密 continuation 返回下游；下游带 `input_responses` 与 `request_state` 重发原请求，任一实例可解开 continuation 继续。continuation 内容沿用旧 `interactions.py::ContinuationState`：principal、操作摘要、目标 server 与 `config_version` 摘要、上游 `request_state`、网关已收集的应答、`expires_at`（首次起 10 分钟，续传不延长）、nonce。打开时校验 principal、操作摘要、目标摘要与过期时间，任一不符返回 `-32602`。

**状态密钥环 [设计方决定]**：分页游标与 continuation 使用 AES-256-GCM，密钥由 KEK 经 HKDF 派生（**实现期回写，P1 D17**：`info = "litellm-subkey-v1|<snake_case purpose>"`，取代原写的 `litellm:mcp:state:{purpose}:v1`；purpose 由 `SubkeyPurpose` 枚举给出，游标用 `McpCursor`，continuation 在 P7 消费时增加自己的 `McpContinuation`，不复用 `McpCursor`），密文带 `kid`。KEK 轮换时旧 kid 继续可解，§8.13 的轮换流程保证所有实例先拥有新 kid 再启用。旧系统依赖 `LITELLM_SALT_KEY`、缺失时返回配置错误；新系统 KEK 是启动必需项，因此该错误路径不存在。令牌上限 64 KiB。

**会话管理 API**（替代旧 `GET/DELETE /v1/mcp/sessions`）：`GET /admin/v1/mcp-sessions`（`platform_admin`、`platform_viewer`；`org_admin` 只看本组织）返回会话 id 前缀（8 字符）、client name/version、user、key alias、team、client IP、空闲秒数、在途数，以及按 client、按 user 的分组计数；`DELETE /admin/v1/mcp-sessions?session_id_prefix=&user_id=` 至少带一个选择条件，标记墓碑、发布 `revoke` 关闭各实例上的流与上游会话，返回被终止的会话列表。旧响应中的 `worker_pid` 改为 `instance_id` 列表，因为新系统是多实例聚合视图。

#### 8.10.6 聚合、命名与目录

**名称编码**（domain 纯函数，带全组合测试）：对外名称 = `{prefix}{sep}{name}`，`prefix` 默认取 server 的 `alias`，否则 `name`；全局开关 `use_short_prefix` 打开时取 `short_prefix`。分隔符在引导配置中配置（默认 `-`，旧 `MCP_TOOL_PREFIX_SEPARATOR`）。解码按已注册前缀做最长匹配（前缀本身可以含分隔符，`R/gateway-mcp/src/native.rs::resolve_name`），不按第一个分隔符切分。作用域只含一个 server 时，裸名也可解析。名称冲突（两个可见 server 的同名前缀）在写配置时拒绝。资源名加前缀、URI 不变，读取资源必须能唯一确定 server。

**展示名与描述**：`tool_display_names` 改写对外名称（解码时反查原名，旧 `_resolve_display_name_to_original`），`tool_descriptions` 覆盖描述；覆盖发生在 pinning 与 guardrail 扫描之后。

**过滤顺序**（列举与调用一致）：① 授权可见（§8.10.7）→ ② server `allowed_tools`（非空时为白名单）→ ③ `disallowed_tools` → ④ 主体 `tool_allow`/`tool_block` → ⑤ pinning → ⑥ 描述 guardrail 扫描 → ⑦ 展示名与描述覆盖。`allowed_params` 在调用时检查参数名，多余参数返回 `-32602`，列举时同步裁剪 `inputSchema.properties`。

**Pinning 与漂移检测**：管理员对 server 执行 pin，网关读取当前上游目录写入 `mcp_pinned_catalogs`。有 pin 时只服务已 pin 的工具：上游新增的工具不暴露，上游删除的工具不出现，描述或 schema 变化的工具继续以 pin 的描述与 schema 暴露（旧 `tool_catalog_guard.py::pin_tool_catalog`）。漂移（added/removed/changed）产生 `mcp_pinned_tools_changed` 告警，以漂移签名去重（§8.22 outbox）。调用 changed 工具时上游 schema 可能已变，网关按 pin 的 schema 校验参数后转发，上游拒绝按上游错误返回。unpin 恢复为直通。

**描述扫描**：配置了 `pre_mcp_call` guardrail 且声明支持描述扫描的，在目录刷新时以批（8 个）扫描工具描述与 schema 中的描述文本，被拦截的工具从 `tools/list` 隐藏，guardrail 返回脱敏结果时以脱敏文本替换，触发 `mcp_tool_description_blocked` 告警（以被拦截工具集合签名去重）。扫描结果按 `(server_id, config_version, 上游目录 hash, guardrail 配置版本)` 缓存，不在每次列举时调用 guardrail。

**目录缓存**：上游目录（未做主体过滤）按 `(server_id, config_version, 凭证作用域)` 缓存在实例内（moka，TTL 默认 60s）；凭证作用域为 `shared`（server 级凭证）或 `user:{id}`（按用户凭证的 server 必须按用户分开缓存，目录可能因用户权限不同）。收到上游 `list_changed` 时驱逐。主体过滤后的结果以 `(server 集合版本, principal 授权版本)` 缓存，任一 grant、server 或 allowed_tools 变更经 §8.12 的快照版本使其失效。

**分页**：网关保留上游分页边界，`nextCursor` 为加密游标（§8.10.5 密钥环，purpose `mcp_cursor`（`SubkeyPurpose::McpCursor`）），内容为 `(principal 摘要, 作用域摘要, server 序列, 当前 server 的上游游标, 上游 _meta.revision)`，首页起 10 分钟过期，续页不延长。上游重复返回同一游标或超过页数上限（引导配置，默认 100 页）时返回明确错误，不截断。目录不完整（某 server 失败）时不建立裸名路由。

**部分失败**：聚合列举保留成功的 server，在 `_meta["litellm.ai/server_outcomes"]` 中给出每个 server 的 `ok{tool_count}`、`timeout`、`unreachable`、`upstream_error`、`auth_required`、`internal`（`R/gateway-mcp/src/lib.rs::ServerOutcome` 增加 `auth_required`，对应旧 `faults/` 中 OAuth 未授权的分类）。全部失败时返回错误。outcome 不含上游 URL 与正文。

#### 8.10.7 授权模型

**资源可见性**（§6.3 的全局 + 组织私有）：

- 全局 server：只有 `platform_admin` 管理；组织需 `grants`（`mcp_server_id → org/team`）才能使用，`visibility = all_keys` 相当于对全部组织授予（替代旧 `allow_all_keys`）。
- 组织私有 server：本组织 `org_admin` 管理，默认对本组织全部 team 可见。可以是 `http`、`sse` 或 `openapi`；`stdio` 只能是全局资源（§8.10.13）。
- access group 与 toolset 本身也有 `owner_org`，组织私有的 group/toolset 只能包含本组织可见的 server。

**主体权限合并 [设计方决定]**：一次请求的可用集合 = 资源可见集合 ∩ org 层 ∩ team 层 ∩ project 层 ∩ key 层 ∩ end_user 层；每层的 `mcp_permissions` 为空表示"继承上层"，非空表示该层的白名单（与 §8.2 的 allowed_models 规则一致）。user 层只在请求以用户身份（UI 会话、OAuth、JWT）发起且没有 key 时使用。`tool_block` 是各层并集。旧系统按 key → team → user 的回退顺序求值（`auth/user_api_key_auth_mcp.py`），并有若干特例（key 未设置时用 team、team 未设置时全部可见）；新规则以交集统一表达，"未设置"即继承，结果在 key 与 team 都未设置时等于资源可见集合，与旧系统的默认行为一致。

**toolset 作用域**：`/toolset/{name}/mcp` 要求主体通过任一层获得该 toolset（或为管理员），作用域内只暴露 toolset 列出的工具，再与主体其他权限取交集。toolset 是授权单位也是作用域单位。

**网络暴露**：`internal_only` 的 server 只对客户端 IP 位于引导配置 `mcp.internal_cidrs` 的请求可见。客户端 IP 按 §8.21 的可信代理规则解析，未配置可信代理时只取 TCP 对端地址，不信任 `X-Forwarded-For`。`/registry.json` 与 MCP hub 对外部 IP 只列 `public` server。

**客户端应用白名单**：引导配置 `mcp.allowed_clients: [{alias, value}]`，可在组织级覆盖（收窄）。识别来源：JWT 认证的调用方只取 JWT 配置中的 `mcp_client_id_claim`（不允许头覆盖）；其他调用方取配置的头（如 `x-mcp-client-id`）。白名单启用且无法识别时拒绝 403，响应体给出原因。文档注明头来源由客户端自报，是策略控制而非安全边界（旧 `client_allowlist.py` 模块文档）。

**管理员视图模式**：`mcp.user_management_mode = restricted | view_all`（旧 `user_mcp_management_mode`）控制 `member` 角色在管理 API 中能看到的 server 范围：`restricted` 只看自己可用的，`view_all` 看本组织可见的全部（不含凭证字段）。

**managed agent**：§8.23 的 agent 以 `subject_kind = agent` 的权限行访问 MCP，其调用的 principal 是 agent 的 managed identity，计费归属 agent 所属 team。

**RBAC 能力**（加入 §6.2）：

| 能力 | 授予 |
|---|---|
| `mcp_server:manage_global`、`mcp_stdio:manage` | `platform_admin` |
| `mcp_server:manage_org`、`mcp_toolset:manage_org`、`mcp_access_group:manage_org`、`mcp_grant:manage_org` | `org_admin`（本组织） |
| `mcp_server:submit` | `team_admin`、`member`（提交到本组织审核队列；`platform_admin` 直接创建，不走提交，旧 L1587 的 403 规则） |
| `mcp_submission:review` | 全局提交：`platform_admin`；组织提交：`org_admin` |
| `mcp_server:pin`、`mcp_server:make_public` | 全局：`platform_admin`；组织私有 pin：`org_admin`（public 只允许全局 server） |
| `mcp_session:view` / `mcp_session:terminate` | `platform_admin`/`platform_viewer`（view）；`platform_admin`（terminate）；`org_admin` 限本组织 |
| `mcp_user_credential:manage_self` | 任意已认证用户（自己的 BYOK、OAuth token、变量） |
| `mcp_user_credential:revoke_any` | `platform_admin`；`org_admin` 限本组织用户与本组织 server |
| `mcp_tool:call` | key scope `mcp`（§6.2）+ 上述可见性 |

#### 8.10.8 工具调用管道

适用于 MCP `tools/call`、`/mcp-rest/tools/call`、虚拟工具 `mcp_tool_call`/proxy `call`、LLM tool bridge。`prompts/get`、`resources/read` 走同一管道但无计费步骤。

1. 认证（§8.1）与客户端白名单。
2. 名称解码 → `(server, 原名)`；授权（§8.10.7）、过滤链（§8.10.6）、`allowed_params`。
3. 冻结 guardrail 集合（§8.20，与推理请求同一解析）。
4. Redis 准入：主体作用域的 rpm/并发（与 §8.2 同机制）+ server 作用域 `mcp_server:{id}` 的 `rpm` 与并发（`max_concurrent_requests`）。**[设计方决定]** 旧系统的并发上限是进程内信号量，新系统改为全局 Redis 许可，使上限与实例数无关；Redis 故障按 §8.2 的 fail_closed 处理。
5. 有价格（或主体/server 有硬预算）时 PG 准入事务预占；无价格且无预算时跳过 PG。
6. `pre_mcp_call` guardrail：可拒绝或改写参数（改写后重新校验 `allowed_params` 与 pin schema）。拒绝发生在 dispatch 之前，按 `ProvenZero` 结算。
7. 解析上游凭证（§8.10.9）：缺用户凭证返回 401 + `WWW-Authenticate`（OAuth）或 412 + 设置链接（BYOK、用户变量），不进入 dispatch。
8. PG `dispatched`（有 operation 时），然后调用上游；`during_mcp_call` guardrail 与上游调用并行，失败时取消上游调用。
9. `post_mcp_call` guardrail：可拒绝（结果替换为 `isError`）或脱敏结果。
10. 结算（§8.10.16）与 UsageEvent；上游错误与 guardrail 拒绝都以 MCP `isError: true` 返回给模型可见的结果，协议级错误（认证、授权、参数）以 JSON-RPC error 返回（旧系统"error to isError conversion"规则）。

超时：`timeout_ms`（默认 60s，旧 `LITELLM_MCP_CLIENT_TIMEOUT`）覆盖整个调用，包括 elicitation 等待。有副作用的工具在任何情况下不自动重试；只读声明（工具 annotation `readOnlyHint=true` 且管理员在 server 上打开 `retry_read_only`）的工具允许在连接建立失败时重试一次。

#### 8.10.9 上游传输与认证

**传输**：

| 传输 | 实现 | 说明 |
|---|---|---|
| `http`（streamable HTTP） | `rmcp` streamable HTTP 客户端，经 `infra-http` 唯一出站客户端 | 每次建连按 §8.14 校验解析 IP；携带凭证的请求禁止重定向 |
| `sse`（旧式 HTTP+SSE） | **新增**：`infra-mcp` 实现 2024-11-05 SSE 客户端（GET 建流 + POST endpoint），`R/gateway-mcp/src/configured.rs` 中的 `ConfigFault::SseTransport` 拒绝分支删除 | 上游 SSE 返回的 `endpoint` URL 必须与配置的 origin 相同，否则拒绝（防止上游把凭证引向其他 origin） |
| `stdio` | 经 sandbox-runner 桥（§8.10.13），网关侧视为一个 runner 提供的 streamable HTTP 端点 | 网关不 spawn 进程 |
| `openapi` | 网关内的 OpenAPI 执行器（§8.10.14） | 每个工具调用是一次 HTTP 请求 |

**上游会话复用**：有状态网关会话内，每个 `(server, 凭证指纹)` 复用一个上游会话（旧 `PersistentMCPSession`）。streamable HTTP 上游会话 id 写入网关会话记录，任一实例可用该 id 继续；上游 SSE 连接与 stdio 桥连接是实例本地的，其他实例需要时新建上游会话（上游看到的是新会话），会话记录中只保存最近一次的。无状态请求每次新建上游会话并在请求结束后关闭；为降低开销，每实例对 `(server, 凭证指纹)` 维护一个有上限的已初始化 HTTP 上游会话池，仅用于不依赖会话状态的操作（`tools/list`、无订阅的 `tools/call`），池项随 `config_version` 与凭证版本失效。

**认证变体**（`domain::mcp::UpstreamAuth`，每个变体的字段由 domain 校验，secret 一律在 `credentials` 或专用加密表中，`mcp_servers.auth` 只存非 secret 参数）：

| 变体 | 旧来源 | 凭证持有者 | 行为 |
|---|---|---|---|
| `None` | `none` | — | 不加认证头 |
| `Static{scheme}`，scheme ∈ `api_key`(X-API-Key)、`bearer`、`basic`、`authorization`(原样)、`token`(`Token <v>`) | 同名 | server 级 credential | 按 scheme 生成头；可选 `header_name` 覆盖（旧 `upstream_token_header`） |
| `AwsSigV4{region, service, role_arn?, session_name?}` | `aws_sigv4` | server 级 aws credential | 每次请求签名，默认 service `bedrock-agentcore`，复用 §8.13 的 `auth-aws` |
| `OAuth2ClientCredentials{token_url, scopes, audience?, resource?, token_endpoint_auth}` | `oauth2` + `client_credentials` | server 级（client secret 或 private_key_jwt 私钥） | token 存 Redis 缓存（加密），提前刷新 |
| `OAuth2AuthorizationCode{...}` | `oauth2` + `authorization_code` | **按用户**（`mcp_user_credentials`，kind `oauth`） | 用户经 §8.10.12 的授权流程获得；无 token 时返回 401 + 授权 URL |
| `OAuth2TokenExchange{endpoint, audience, subject_token_type, profile}` | `oauth2_token_exchange` | 按请求主体：subject token 来自下游提交的 IdP token 或已存的 SSO assertion | RFC 8693；结果按 `(server, subject 摘要)` 缓存至过期前 |
| `OAuth2IdJag{idp_token_endpoint, resource_token_endpoint, resource, subject_source, resource_client}` | `oauth2_id_jag` | 按用户 | 先向 IdP 换取 ID-JAG，再向资源授权服务器换取 access token |
| `TruePassthrough` | `true_passthrough` | 下游调用方 | 下游的 `Authorization` 原样转发。旧系统在全部目标都是 passthrough 时**完全跳过网关准入**（`auth/user_api_key_auth_mcp.py::_target_servers_are_true_passthrough`）。**[设计方决定]** 新系统保留"无网关 key 也可调用"的能力，但约束为：只有 `platform_admin` 可配置；该 server 只在 `/{server}/mcp` 上提供，不进入聚合端点；无 principal 的调用按客户端 IP 限流、不可配置价格、不产生 per-principal 计费；调用方同时出示网关 key 时按正常准入并计费 |
| `OAuthDelegate` | `oauth_delegate`，以及旧 `oauth2 + delegate_auth_to_upstream` | 下游调用方 | 调用方先经网关准入（key、SSO、JWT），另一份上游 `Authorization` 被转发：调用方用 `x-litellm-api-key` 出示网关凭证时，`Authorization` 视为上游凭证；`Authorization` 本身是网关凭证时从不转发（旧 `_admit_legacy_delegate_bearer`）。可选 `dcr_bridge`（§8.10.12 的 bridge 信封） |
| `OAuthPassthrough` | `auth_type=none` + `oauth_passthrough` + `forward_headers` 含 `Authorization` | 下游调用方 | 网关代理上游的 `/.well-known/oauth-protected-resource`，对下游发出 RFC 9728 的 401，原样中继上游 401/403；客户端直接与上游授权服务器完成授权 |
| `Byok{scheme}` | `is_byok` | 按用户（`mcp_user_credentials`，kind `api_key`） | 用户在 UI/API 中提交自己的 key；缺失返回 412 + 设置链接 |

旧系统的 `dcr_bridge`、`per_server_oauth_discovery` 是 OAuth 授权流程的选项，作为 `OAuth2AuthorizationCode`、`OAuthDelegate`、`TruePassthrough` 的子字段（`discovery: per_server | aggregate`、`dcr: bridge | upstream | ephemeral | none`）而非独立变体；旧 `delegate_auth_to_upstream=true` 在新系统中直接表示为 `OAuthDelegate`，`oauth_passthrough` 表示为 `OAuthPassthrough`（§2.1 不兼容旧配置，不保留废弃标志）。`aws_sigv4` 的默认凭证链（旧系统回退到 boto 默认链，即网关宿主身份）只允许全局 server 使用，组织私有 server 必须引用同组织的显式 aws 凭证（§8.13 宿主身份规则）。

**按请求覆盖的上游凭证头**：旧系统接受 `x-mcp-{alias}-authorization`（按 server）与已废弃的全局 `x-mcp-auth` 覆盖 server 的静态凭证（`mcp_server_manager.py::_server_auth_header_for`）。新系统保留按 server 的 `x-mcp-{alias}-authorization`，只在 server 的 `allow_caller_credential_override = true`（默认 false）时生效，且只转发给该 server 的配置 origin；不实现全局 `x-mcp-auth`（它会把同一凭证发给所有上游，违反 §6.3 的凭证 origin 绑定），在附录 A 中按"不适用（安全）"记录。

**OAuth 上游流程的校验规则**（移植自旧系统并统一到 `infra-mcp` OAuth 出站模块）：

- 授权服务器元数据发现：RFC 8414/9728，issuer 锚定（文档 `issuer` 必须等于请求的 issuer）；发现得到的 `token_endpoint`/`registration_endpoint` 只有与管理员配置的 `authorization_url` 相互印证（同 origin 或显式白名单）时才采用（旧 `_endpoints_corroborate_authorization_url`，mix-up 防御）。元数据缓存 300s、负缓存 60s，放 Redis（旧为进程内缓存）。
- 授权码流程强制 S256 PKCE；回调校验 RFC 9207 `iss` 参数与发起时记录的 issuer。
- 上游 token 响应在入库前按 server 配置的 `token_validation` 规则（字段路径 → 期望值）校验（旧 `_validate_token_response`）。
- client 认证：`none`、`client_secret_basic`、`client_secret_post`、`private_key_jwt`（RFC 7523，`iss=sub=client_id`、`aud=token endpoint`、`jti`、60s 有效期、可选 `kid`）。**[设计方决定]** 旧系统只有 ID-JAG 支持 `private_key_jwt`，新系统对所有 OAuth 变体开放，因为它与凭证类型无关、实现只有一处。
- **身份绑定**（`identity_binding: {mode: disabled|audit|enforce, issuer, jwks_url, audiences, principal_claim, caller_field, require_email_verified}`，旧 `oauth_identity_binding.py`）：授权码流程增加 `openid` scope，校验 id_token（签名、issuer、audience、exp、nonce），比较 principal claim 与网关用户的 email 或 id；`enforce` 不一致返回 403 `oauth_principal_mismatch`。凭证行保存绑定证明摘要，每次使用与刷新前重新校验，防止 A 用户的上游授权被存到 B 用户名下。JWKS 缓存放 Redis（1 小时）。
- **insufficient_scope 升级**：上游 403 携带所需 scope 时，网关返回 403 + `WWW-Authenticate: Bearer resource_metadata=…, error="insufficient_scope", scope="…"`；聚合模式下 scope 编码为 `litellm:mcp_scope:{server}:{scope}`（旧 `scope_challenge.py`、`oauth_utils.UPSTREAM_SCOPE_PREFIX`），网关授权服务器在下次授权时据此向对应上游请求增量 scope。
- token exchange 的 IdP step-up（`insufficient_claims`）转换为下游可识别的挑战（旧 `adapter.raise_token_exchange_challenge`）；`entra_obo` 档位（jwt-bearer + `requested_token_use=on_behalf_of`）作为 `profile` 的一个取值。
- ID-JAG 的 subject 来源：下游提交的 IdP token、已存 SSO assertion，或登录时以 RFC 8693 换得的 IdP refresh token（`subject_source = refresh_token`）。SSO assertion 在 §8.21 SSO 回调中写入 `mcp_sso_assertions`（仅当存在 ID-JAG server 时），过期前用 IdP refresh token 惰性续期，单飞锁同 token 刷新。缺 subject 返回 412，存储不可用返回 503。
- **SSRF 修正**：旧系统只对跨 origin 的发现 GET 做 SSRF 防护，token POST、上游 DCR POST、JWKS、client_credentials/OBO 请求没有防护。新系统所有这些出站都经同一 `infra-http` 客户端与 `UrlPolicy`，没有例外。

**LiteLLM 凭证不外泄**：`Authorization` 头若是本网关的 virtual key、UI 会话或 bridge token，经认证后**从不**转发上游（旧 AGENTS.md 规则）。只有 `TruePassthrough`/`OAuthDelegate` 变体会转发下游的上游凭证，且只转发给该 server 的配置 origin。

**凭证存储**：

| 数据 | 存储 | 加密 |
|---|---|---|
| server 级 secret（static token、client secret、私钥、aws key） | `credentials`（§8.13），组织私有 server 只能引用同组织凭证 | 信封加密（记录 DEK + KEK） |
| 动态注册的 OAuth client（DCR 结果） | `mcp_oauth_clients`：`server_id`、`issuer`、`client_id`、加密 `client_secret`、`registration_access_token`、`redirect_uris`、`expires_at` | 同上 |
| 按用户凭证（BYOK key、OAuth access/refresh token） | `mcp_user_credentials`：`(user_id, server_id, kind)` 唯一，`ciphertext`、`dek_wrapped`、`expires_at`、`scopes`、`issuer`、`subject`、`version` | 每行 DEK，被 user 所属组织的 org DEK 包裹（删除组织即 crypto-shred）。**[设计方决定]** 用户凭证与 team 无一一对应关系（用户可在多个 team），因此使用组织级 DEK 而非 team DEK |
| 按用户变量 | `mcp_user_variables`：`(user_id, server_id)` 唯一，加密的 `{name: value}` | 同上 |
| SSO assertion（token exchange 的 subject 来源） | `mcp_sso_assertions`：`user_id`、`idp_id`、加密 assertion、`expires_at` | 同上 |
| access token 热缓存 | Redis `lgw:mcp:tok:{server}:{subject_digest}`，值为 team/org DEK 加密的 token，TTL = 过期时间 − 刷新提前量（最小 10s，旧 `MCP_OAUTH2_TOKEN_CACHE_MIN_TTL`） | Redis 不存明文 |

**刷新协调**：同一 `(server, subject)` 的刷新用 Redis 锁（`SET NX PX` + 持有者 token，释放校验 token）单飞；未取得锁的请求等待锁释放后读缓存，等待上限为 token 端点超时。refresh token 轮换（新 refresh token 替换旧值）写 PG 时校验行 `version`，并发刷新只有一个成功写入，其余重读。刷新失败（`invalid_grant`）删除该用户凭证并返回 401 + 重新授权链接，不无限重试。

**按用户变量与 static_headers**：`mcp_servers.variables` 声明变量 `{name, scope: global|user, secret: bool, description}`；`global` 的值存于 server 级 credential（secret）或 server 行（非 secret）；`user` 的值存 `mcp_user_variables`。`static_headers` 中 `${NAME}` 在出站前插值，合并规则沿用旧系统：非空的 global 值优先于用户值，只采纳当前仍声明为 `user` 的变量。列举路径缺用户变量时保留未插值的服务器（目录仍可见，旧 `raise_on_missing=False`），但**不把含未解析 `${NAME}` 的头发给上游**（与旧系统不同：旧系统列举时会把字面量 `${NAME}` 发出，新系统对该 server 返回 outcome `auth_required`）；调用路径缺失返回 412，响应含缺失变量名与设置 URL。用户变量读取不使用进程内负缓存（旧系统因进程内缓存需要 `force_refresh` 规避跨 worker 不一致），新系统缓存项带 `mcp_user_variables.version`，写入经 §8.12 通知精确驱逐。

#### 8.10.10 服务端特性：sampling、elicitation、roots、progress、订阅

| 特性 | 设计 |
|---|---|
| sampling（上游 → 网关） | server `allow_sampling=true` 时，网关以调用方 principal 执行一次推理：按 `modelPreferences.hints` 在调用方可访问的模型组中匹配，失败时按 cost/speed/intelligence 优先级在目录能力中选，仍失败用 `sampling_default_model_group_id`（旧 `_resolve_model_from_preferences`）。请求走完整 `CallPipeline`（授权、预算、guardrail、计费），UsageEvent 记 `parent_request_id` = 触发的工具调用。MCP 消息与 OpenAI 消息互转（含 tool_use/tool_result）移植自旧 `sampling_handler.py` 的转换表。无已认证用户（如健康检查）时拒绝 |
| sampling 中继到下游 | `allow_sampling=false` 时，若下游声明 sampling 能力，经 `R/gateway-mcp/src/relay.rs::RelayClient` 原样中继给下游；否则返回 `-32601` |
| elicitation | 仅 `allow_elicitation=true` 的 server；下游必须声明对应的 form/URL 能力。有状态会话经 POST 响应流中继，2026-07-28 无状态经 continuation（§8.10.5）。不支持的模式、断连、超时返回错误，不伪造"用户拒绝"；用户的 accept/decline/cancel 原样回传 |
| roots、progress、cancellation | `RelayClient` 中继；progress token 改写为下游请求的 token；下游取消（`notifications/cancelled`）传播到上游请求，计费按 §8.10.16 |
| resources/subscribe、`subscriptions/listen` | 订阅集合记在会话记录中，监听由流持有者实例持有（§8.10.5），每个上游监听占用该 server 的一个并发许可；按 server 的 `rpm` 计入一次准入 |
| list_changed | 上游通知触发目录缓存驱逐并转发给下游（经过授权过滤后仍可见的才转发） |
| 日志（`logging/setLevel`） | 网关接受并对聚合会话转发给全部上游；上游日志通知中的内容不进入网关日志正文 |

#### 8.10.11 工具发现辅助：语义过滤、工具搜索、proxy 模式

- **语义工具过滤**（推理请求 `pre_call` 插件，旧 `P/hooks/mcp_semantic_filter/`）：请求 `tools` 中的 MCP 工具数超过阈值时，以最后一条用户消息为查询，按 embedding 余弦相似度保留 top-K（默认 10，阈值 0.3）。embedding 模型组由设置指定，embedding 调用是推理请求的附属 operation（§8.18.8，`role = Attached(ToolFilterEmbedding)`）。工具向量按 `(tool 描述 hash, embedding 模型)` 存于 `EmbeddingIndex`（infra 实现：Redis 向量或进程内，配置选择），目录变化时增量更新。设置为全局 + 组织覆盖：`enabled`、`embedding_model_group`、`top_k`、`similarity_threshold`、`min_tools`；请求头 `x-litellm-semantic-filter: off` 可在允许时关闭。embedding 上下文超限时退回不过滤并告警（旧 `SemanticToolFilterContextWindowError`）。
- **工具搜索虚拟工具**（`tool_search_enabled`，主体三态覆盖）：`tools/list` 只返回 `core_tools` + `mcp_tool_search` + `mcp_tool_call`；搜索按语义（有 embedding 设置时）或关键词打分；`mcp_tool_call` 复用 §8.10.8 管道，不另行实现授权（旧 AGENTS.md 规则）。agent search 与 skill search 两个虚拟工具分别查询 §8.23 的 agent registry 与 skills。参数校验用 JSON Schema，限制嵌套深度与节点数（旧 `_validation_limit_error`）。
- **proxy 模式**（`/mcp/proxy`）：只暴露 `search_tools`、`get_tool_schema`、`call_tool`；工具以不透明 id（`HMAC(状态密钥, server_id ∥ tool 原名)` 截断）引用，不暴露 server 名。`call_tool` 先按 schema 校验参数再走 §8.10.8。
- 设置读写替代旧 `/get|update/mcp_semantic_filter_settings`、`mcp_tool_search_settings`：管理资源 `mcp-settings`（§8.10 管理 API 表）。

#### 8.10.12 网关作为 OAuth 授权服务器与受保护资源

网关在 MCP 授权中同时扮演三种角色：① 受保护资源（RFC 9728，客户端用网关颁发的凭证访问 `/mcp`）；② 授权服务器（为 MCP 客户端签发网关会话 token，并在授权过程中按 server 收集上游授权）；③ 上游授权的中继或桥（per-server relay、bridge 信封）。旧系统主要实现在 `discoverable_endpoints.py`（16 万字节）、`gateway_dcr_flow.py`、`bridge_token_flow.py`、`byok_oauth_endpoints.py`、`id_jag_grant.py`、`idp_token_exchange.py`。

**端点**（数据面，无需网关 key；全部按 IP 限流，响应带 `Cache-Control: no-store`）：

| 端点 | 用途 | 旧来源 |
|---|---|---|
| `GET /.well-known/oauth-protected-resource[/mcp][/mcp/{s}][/{s}/mcp]` | 资源元数据：聚合资源指向网关授权服务器；`OAuthPassthrough` server 代理上游文档；per-server relay 指向 `/{s}/authorize` | `discoverable_endpoints.py` L3152-3290 |
| `GET /.well-known/oauth-authorization-server[/…]`、`/.well-known/openid-configuration` | 授权服务器元数据：只公告 S256；`token_endpoint_auth_methods` 为 `none`（公共 client）及启用 jwt-bearer 时的 `client_secret_basic/post` | L3250-3466 |
| `GET /.well-known/jwks.json` | 网关签名公钥（会话 token 用 EdDSA/RS256 时） | L3432 |
| `GET /oauth/client-metadata.json` | 网关自身作为 OAuth client 的 CIMD 文档（向支持 CIMD 的上游注册时使用；要求 HTTPS 外部基址） | L3534 |
| `GET /.well-known/litellm-cli-auth` | 原生 CLI 登录契约（§8.27.1，CLI 与 MCP 客户端共用本节授权服务器） | L2629 |
| `POST /register`、`/{s}/register` | 下游动态注册（RFC 7591） | L3477 |
| `GET /authorize`、`/{s}/authorize`、`/authorize/mcp-session` | 授权入口 | L2338-2366 |
| `GET /authorize/flow`、`POST /authorize/complete` | 连接页面（用户逐个 server 完成上游授权、选择 team）与签发授权码 | L2554、L2566 |
| `GET /callback` | 上游授权回调 | L2678 |
| `POST /oauth/device_authorization` | RFC 8628 device code（§8.27.1 CLI 的无浏览器登录） | 新增 |
| `POST /token`、`/{s}/token` | `authorization_code`、`refresh_token`、`device_code`、jwt-bearer（ID-JAG）、RFC 8693 token exchange | L2443；`id_jag_grant.py`、`idp_token_exchange.py` |
| `POST /revoke`（RFC 7009，refresh token）、`POST /introspect`（RFC 7662，需网关 key） | | L2596、L2609 |
| `GET/POST /v1/mcp/oauth/authorize`、`POST /v1/mcp/oauth/token`、`/.well-known/oauth-authorization-server/…/v1/mcp/oauth` | BYOK 页面流：用户在网关页面输入自己的上游 API key，客户端获得 BYOK 会话 token | `byok_oauth_endpoints.py` |

**外部基址**：所有元数据与重定向使用引导配置 `public_base_url`；只有来自 `trusted_proxies` 的请求才采用 `X-Forwarded-*`（旧 `get_request_base_url` + `mcp_trusted_proxy_ranges`）。未配置 `public_base_url` 时 OAuth 端点返回 503，不从 Host 头推断（防止 Host 头注入改写 redirect/issuer）。**[设计方决定]**

**下游 client 注册 [设计方决定]**：旧系统聚合 DCR 是无状态的（`client_id = "llm_dcrc_" + encrypt(redirect_uris, iat)`），per-server relay 把注册转发给上游并持久化。新系统：

- 聚合注册写 `oauth_clients`（`client_id`、`redirect_uris`（≤4 个，每个 ≤256 字符）、`client_name`、`software_id`、`created_at`、`last_used_at`），始终为公共 client。改为有状态是为了支持撤销、审计和按 client 统计，并让管理 UI 可以列出/删除；注册接口按 IP 限流，30 天未使用的记录由清理任务删除。也接受 CIMD（`client_id` 为 HTTPS URL，按需拉取并经 `UrlPolicy`，缓存 Redis 24 小时）。
- redirect URI 规则（旧 `oauth_utils.py::validate_trusted_redirect_uri`、`validate_redirect_uri_shape`）：与网关同 origin、loopback（`127.0.0.1`/`[::1]`/`localhost`，任意端口）、配置的可信 https origin（host[:port] 或 `*.suffix`）、配置的原生回调（默认含 `cursor://anysphere.cursor-mcp/oauth/callback`）。拒绝 fragment、userinfo、反斜杠与缺失 host。回调时再次校验。BYOK 流只允许 loopback。
- per-server relay（`discovery = per_server`）：注册请求转发上游（或使用已持久化的共享 client，存 `mcp_oauth_clients`，"首个注册者获胜"以 `INSERT … ON CONFLICT DO NOTHING` 实现）；`dcr = bridge` 的 relay 分支把客户端自己的注册与 redirect 原样中继；`dcr = ephemeral`（`TruePassthrough`/`OAuthDelegate` 无 bridge）临时生成上游 client，不落库，密封进 state 与授权码，旧系统的进程内缓存与 `asyncio.Lock` 改为 Redis（600s）与 Redis 单飞锁。

**聚合授权流程**（旧 `gateway_dcr_flow.py`）：

1. `/authorize` 要求 S256 PKCE 与网关 UI 登录会话（§8.21），未登录重定向到登录并带 `return_to`。
2. 创建连接流程记录 `lgw:mcp:oauth:flow:{handle}`（Redis，600s，加密），浏览器只持有 handle cookie（HttpOnly、SameSite=Lax、Secure）。连接页面列出该用户可见且需要按用户授权的 server，用户逐个完成上游授权（每个上游授权的 state 同样是 Redis 中的记录，`state` 参数只是 32 字节随机 handle），结果写 `mcp_user_credentials`。
3. `POST /authorize/complete` 签发授权码：Redis `lgw:mcp:oauth:code:{hash}`，单次使用（`GETDEL`），有效期 120s（手动复制模式 300s），绑定 client_id、redirect_uri、PKCE challenge、user、team 选择、资源（聚合或单 server）。
4. `/token` 校验 PKCE（verifier 43-128 字符）后签发：access token（1 小时）+ refresh token（14 天）。

**网关会话 token [设计方决定]**：旧系统为 `llm_session_`/`llm_srefresh_` HS256 JWT（由 master key 派生，可选 RS256 + kid 轮换）。新系统：

- access token 为 EdDSA 签名 JWT（`iss = public_base_url`、`aud = 资源`、`sub = user_id`、`client_id`、`team_id`、`grant_id`、`jti`、`exp`），签名密钥环在 secret 后端，`kid` 轮换，公钥经 `/.well-known/jwks.json` 发布。token 只表达身份，每次请求按 §8.1 重新加载 user、team、权限与 grant 状态（旧 `_admit_gateway_session` 同一原则），撤销即时生效。
- refresh token 为不透明随机值，PG `oauth_grants` 只存其 SHA-256；每次刷新轮换，同一 family 内重放旧 refresh token 视为泄露，撤销整个 family（旧 `refresh_family_revoked`）。改为 PG 存储是因为 refresh token 生命周期 14 天，Redis 不能作为其唯一事实（旧系统用 Redis 单次使用标记，Redis 故障时 fail closed）。
- `/revoke` 撤销 grant family；`/introspect` 返回 `active`、`sub`、`client_id`、`scope`、`exp`，调用方需网关 key 且具备 `admin:read` 或为同一 user。
- 资源为"代理 API"（客户端希望获得调用网关推理 API 的凭证，旧 `proxy_api_credentials.mint_proxy_credential`）时，`/token` 签发的是短期网关 key 的等价物：`api_keys.kind = oauth_session`，绑定 grant，过期时间 = CLI token 有效期配置，随 grant 撤销。

**bridge 信封**（`OAuthDelegate` + `dcr = bridge`，旧 `bridge_token_flow.py`）：网关代理上游授权码流程，最终把上游 access token 封装后交给客户端，由客户端保管、网关不落库：

- `/callback` 把上游授权码与 user、server、nonce、scope、issuer 密封为网关授权码（Redis 单次使用记录，而非旧系统的自包含密文 `llm_bcode_`，便于强制单次使用）。
- `/token` 用上游授权码换取上游 token，返回信封 access token：JWS（`iss = {public_base_url}#bridge`、`server_id`、`sub`/key id、`exp = min(上游 expires_in, 3600)`）内含以 AEAD 加密的上游 token（JWE 或 JWS 内嵌密文，加密密钥由 KEK 派生，purpose `mcp:bridge`）；refresh 信封（≤14 天）密封上游 refresh token。
- 准入时打开信封、重新加载 key/user 并执行授权，把内层 token 作为该 server 的上游 `Authorization` 注入；双凭证模式（同时出示网关 key 与信封）要求二者 principal 一致，否则 403。刷新前重新验证 subject，上游 `invalid_grant` 返回 `invalid_grant`。
- 信封密钥由 KEK 派生而非旧系统的 master key + scrypt，随 §8.13 KEK 轮换（旧 kid 在宽限期内可解）。

**ID-JAG 与 IdP token exchange 授权**（网关作为资源授权服务器）：`POST /token` 接受 jwt-bearer（ID-JAG）：要求已配置 JWT 认证（§8.21）、请求方 app 在白名单内（Basic/`client_secret` 认证或公共）、assertion 经可信 issuer 验签，必需 `iss/sub/aud/exp/iat/jti/client_id`，`aud` 为网关基址或 `{base}/mcp`，拒绝带 `cnf` 的 assertion；`jti` 单次使用（Redis，保留到 `exp`；Redis 不可用时 fail closed）。scope `litellm:mcp`、`litellm:llm` 收窄签发凭证可用的路由。RFC 8693 token exchange：subject JWT 经 §8.21 的 JWT 认证验证后换取网关凭证，IdP/JWKS 不可用返回 `temporarily_unavailable`。两者都是 §8.17 的受控特性（旧系统要求 license）。

**BYOK 页面流**：`GET /v1/mcp/oauth/authorize` 渲染输入页（console 提供的静态页面），`POST` 需要网关 UI 登录会话，把 `{api_key, server_id, code_challenge, redirect_uri, client_id, user_id}` 加密存 Redis（300s，替代旧进程内字典，修复跨实例失败），`/v1/mcp/oauth/token` 校验 S256 PKCE 后把 key 写入 `mcp_user_credentials`（kind `api_key`），返回 BYOK 会话 token（同"网关会话 token"格式，`scope = mcp:byok:{server}`，1 小时）。

**多实例**：旧系统中跨实例会失败或不一致的状态（BYOK 授权码字典、无 Redis 时的单次使用标记、进程内元数据缓存、临时 DCR client 缓存、client_credentials/OBO/ID-JAG token 缓存、SSO assertion 缓存、JWKS 缓存）全部改为 Redis（加密）或 PG；不存在只在进程内成立的 OAuth 状态。所有一次性记录用 `GETDEL`/Lua 原子消费。

#### 8.10.13 stdio MCP 与 sandbox-runner 服务边界

**[决定] 网关进程不执行 stdio**。stdio MCP server 与 §8.23 的 harness/sandbox 工作负载统一由 sandbox-runner 执行。

**部署与身份 [设计方决定]**：

- sandbox-runner 是独立 Rust 二进制（`crates/sandbox-runner`），独立 Deployment、独立 ServiceAccount 与网络策略，横向扩展；运行时后端为可插拔 `SandboxBackend`：`kubernetes`（每实例一个 Pod，推荐生产）、`docker`（runner 自己持有 Docker API 访问）、`e2b`、`opensandbox`（外部服务，凭证只在 runner）、`local`（runner 容器内受限子进程，仅开发环境，生产配置校验拒绝）。stdio MCP server 与 §8.23.6 的 harness、code interpreter 工作负载共用本服务与本节的服务边界。网关**从不**挂载 docker socket、不持有 K8s 创建 Pod 的权限、不持有 e2b/opensandbox 的 API key。
- 网关 → runner：mTLS（网关与 runner 各自的工作负载证书，SPIFFE ID 或私有 CA），每个请求另带网关签发的短期请求令牌（Ed25519 JWS，`aud = sandbox-runner`、`exp ≤ 60s`、`jti` 防重放、声明 `org`、`server_id`、`spec_version`、`instance_key`、`purpose`）。runner 只接受两者同时有效的请求，因此单独泄露证书或令牌都不足以创建实例。签名私钥由网关的 secret 后端提供，公钥配置在 runner。
- runner 的持久状态（实例注册表、租约）存 PG 中独立 schema `sandbox`，使用独立 DB 角色，该角色对网关业务表无任何权限；网关的 DB 角色对 `sandbox` schema 只有只读视图（用于管理 UI 展示），不能写。
- runner 不访问网关 KEK、不读网关的 `credentials` 表。实例需要的 secret 由网关在创建请求中以一次性信封传入（用 runner 公钥加密的会话密钥加密），runner 只把明文注入目标进程环境，不落盘、不记日志、实例结束即丢弃。

**stdio 规格**（`mcp_stdio_specs`，只有 `platform_admin` 可写，`mcp_stdio:manage` 能力）：

| 字段 | 说明 |
|---|---|
| `id`、`version`、`name` | 规格不可变版本化，server 引用具体版本 |
| `runtime` | `image`：OCI 镜像引用必须带 digest（`registry/name@sha256:…`），镜像仓库在 runner 引导配置的白名单内；或 `package`：`{ecosystem: npm\|pypi\|deno, package, exact_version, integrity}`，由 runner 的预置基础镜像执行（`npx`/`uvx`/`deno`），只能经 runner 配置的包镜像代理下载 |
| `command`、`args` | 固定参数数组，不经 shell；可执行文件名仍受白名单约束（默认 `npx`、`uvx`、`python`、`python3`、`node`、`deno`，对等旧 `MCP_STDIO_ALLOWED_COMMANDS`；`docker` 不在默认白名单，sandbox 内嵌套容器不支持，**[设计方决定]**） |
| `env` | **显式白名单**：每项为 `literal`（非 secret 常量）、`credential_ref`（server 级 secret，网关解密后经一次性信封传入）、`variable`（引用 server 声明的 `global`/`user` 变量）或 `request_header`（旧 `${X-Header}` 模板：从下游请求的指定 `X-` 头取值，长度上限 4 KiB，拒绝 NUL 与换行）。未列出的环境变量一律不存在，进程环境以空环境为基础 |
| `isolation` | `per_user`（默认：按 user 隔离进程）、`per_session`（每个网关会话一个进程）、`shared`（同一 server 全部调用方共用，只有 env 不含 `user`/`request_header` 来源时允许） |
| `resources` | CPU、内存、pids、临时盘、单实例最长存活、空闲 TTL（默认 10 分钟） |
| `egress` | 允许访问的目标（主机名 + 端口）列表，默认拒绝全部；包镜像代理与（如需）网关回调地址由 runner 自动加入 |

**user env vars 与 stdio env 白名单的统一 [设计方决定]**：旧系统中 user env vars 只插值到 HTTP `static_headers`，stdio env 只支持常量与 `${X-Header}`。新系统用同一个 `variables` 声明服务两者：stdio 的 env 白名单项可以引用 `user` 变量，从而让 stdio server 也获得按用户的 secret（旧系统需要客户端在每次请求头里提交）。引用 `user` 变量或 `request_header` 的规格强制 `isolation ≠ shared`，因为不同用户的 secret 不能进入同一进程。

**实例生命周期**：

1. 工具调用需要 stdio server 时，网关计算实例键 `(server_id, spec_version, isolation_key, env 指纹)`（env 指纹是解析后环境的 HMAC，不含明文）。
2. 网关调用 runner `POST /v1/instances:ensure`（幂等，按实例键），runner 在 PG 注册表中以条件更新取得或创建实例，返回 `instance_id` 与一个 MCP 桥端点 `https://runner/v1/instances/{id}/mcp`。
3. runner 在实例内启动进程并以 stdio 与之通信，对网关暴露 streamable HTTP（runner 内部把 JSON-RPC 帧在 HTTP 与 stdio 之间转换；一个 stdio 进程只服务一个 MCP 会话，runner 在桥端点上按 `Mcp-Session-Id` 只允许一个上游会话，`shared` 与 `per_user` 实例由 runner 串行化 `initialize` 并在同一会话上并发转发请求）。
4. 网关调用桥端点同样经过 mTLS + 请求令牌；任一网关实例都能到达同一 runner 实例，因此 stdio 上游会话不绑定网关实例。
5. 空闲 TTL、最长存活到期或规格版本变化时 runner 回收实例；网关会话结束时对 `per_session` 实例发 `DELETE`。
6. 配额：每组织并发实例数、每用户并发实例数、全平台上限（runner 配置）；超限返回 429，网关映射为工具调用错误 `isError` 并带 `Retry-After`。

**egress 策略**：K8s 后端用每实例 NetworkPolicy（或 Cilium FQDN 策略）实现默认拒绝 + 白名单；docker 后端用独立网络 + runner 内置的 egress 代理（CONNECT 白名单）。元数据地址（169.254.169.254 等）与集群内部服务网段始终拒绝，与 §8.14 的 `UrlPolicy` 同一份规则源。

**短期密钥（harness 场景）**：harness 中的 agent CLI 需要回调网关推理 API。网关在创建 harness 实例时签发**会话级临时 key**：`api_keys.kind = sandbox_session`，`expires_at ≤ 实例最长存活`、scopes 只含 `inference`（及按配置的 `mcp`）、`allowed_models` 为发起者可用模型的子集、预算上限为 harness 会话预算，`owner` 为发起请求的 principal（计费归属发起者）。实例结束（正常或回收）时网关撤销该 key；runner 回收实例时调用网关 `POST /internal/v1/sandbox-sessions/{id}/ended`（同样 mTLS）。临时 key 明文只经一次性信封进入实例环境。

**未部署 runner 时**：stdio 规格可以创建，但相关 server 的 `transport_available=false`，调用返回 503 `stdio_runner_unavailable`，健康状态为 `unhealthy`。不回退到网关进程内执行。

**故障处理**：runner 不可达 → 工具调用 `isError` + 告警；实例进程退出 → runner 标记实例失败，下次 `ensure` 重建，进行中的调用以上游断连结算（§8.10.16）；runner 重启 → 实例注册表在 PG，runner 启动时对账后端实际存在的实例，孤儿实例回收。

#### 8.10.14 OpenAPI → MCP

- `mcp_openapi_specs`：`id`、`owner_org`、来源（`url` 或上传内容）、规范化后的规格（JSONB，压缩）、`content_hash`、`fetched_at`、`base_url_override`。URL 来源只在创建与显式刷新时由选主任务下载（§8.16 "外部配置同步"），经 `UrlPolicy`，大小上限（默认 10 MiB），YAML 用安全解析（禁止别名展开超过节点上限，对等旧 `_OpenAPISafeLoader`）。请求热路径不读取远程规格。
- 工具生成：每个 operation 一个工具，名称取 `operationId` 规范化（旧 `sanitize_openapi_tool_name`），输入 schema 由 path/query/header 参数与 requestBody 合成，`$ref` 解析有深度上限。
- 执行：`base_url` 取规格 `servers[0]` 或覆盖值，必须在 server 的 credential `allowed_origins` 内；path 参数值做路径段转义（拒绝 `..` 与 `/`，旧 `_sanitize_path_parameter_value`）；认证按 server 的 `UpstreamAuth` 变体注入；**跨 origin 重定向时剥离凭证**（旧 `_drop_credential_across_origin`），默认不跟随重定向。响应按 content-type 映射为 text 或 JSON 内容，HTTP 4xx/5xx 映射为 `isError`。
- `/openapi-registry` 的内置清单（常见 API 的规格 URL 与 OAuth 元数据）作为编译期内嵌资源（`include_str!`），通过 `GET /admin/v1/mcp-catalog/openapi` 提供。

#### 8.10.15 管理面工作流

- **server CRUD**：组织私有 server 由 `org_admin` 直接创建（`approval_status=active`），全局由 `platform_admin` 创建。写入时校验：名称/前缀字符集与冲突、URL 规范化与凭证 origin 绑定、`UrlPolicy`（组织私有 server 禁止内网地址；全局 server 可由 `platform_admin` 显式放行，与 §8.14 一致）、auth 变体与凭证类型匹配、`protocol_version` 与传输组合。
- **import**：`POST /admin/v1/mcp-servers:import` 批量导入（JSON，结构同创建请求），整体在一个事务内，返回逐项结果；替代旧 `/server/import`。
- **临时 server**（旧 `/server/oauth/session`）：用于 UI 在保存前完成 OAuth 授权测试。新系统存 Redis `lgw:mcp:draft:{id}`（TTL 5 分钟，加密），只对创建者可见，不进入任何主体的可见集合；保存时以 draft id 转为正式 server 并迁移已获得的 OAuth client/token。
- **测试**：`POST /admin/v1/mcp-servers:test-connection`、`:test-list-tools`（接受未保存的 server 定义或 draft id；OpenAPI 类型返回生成的工具预览），只允许有对应 manage 能力的角色；连接经 `UrlPolicy`，超时与页数上限同 §8.10.6，错误只返回脱敏分类。
- **健康检查**：§8.16 新增任务"MCP 健康检查"（选主，周期可配，默认 5 分钟，并发批量 10），结果写 `mcp_server_health`；`GET /admin/v1/mcp-servers/{id}/health` 可触发单个即时检查（限流）。按用户凭证或引用用户变量的 server 不做无用户探测，状态为 `unknown`（旧 `_references_per_user_env_var` 规则）；`stdio` 只检查 runner 可用性与规格可拉取性，不为探测启动进程。
- **提交与审核**：`member`/`team_admin` 用 team 内的身份提交（`POST /admin/v1/mcp-server-submissions`），server 以 `pending_review` 写入**提交者所在组织**的私有资源空间，对任何主体不可见、不建立上游连接；`GET` 列出待审核项；`approve` 将其置为 `active` 并递增 `config_revision`；`reject` 置为 `rejected` 并记录 `review_notes`，被拒的可再次 approve（旧行为）。提交者可撤回 `pending_review` 项。提交内容不得包含 stdio（stdio 只能由 `platform_admin` 注册）。提交与审核事件写 `audit_log` 与 outbox 通知。
- **pin/unpin**：`POST/DELETE /admin/v1/mcp-servers/{id}/pin`，pin 读取上游当前目录（使用 server 级凭证；按用户凭证的 server 需要管理员本人的凭证，否则返回 409 `pin_requires_credential`）。
- **公开目录**：`/registry.json`（MCP registry 规范格式，引导配置 `mcp.public_registry.enabled`，默认关闭）只列 `public_listing=true` 且 `network_exposure=public` 的全局 server，条目中的远程 URL 指向网关 `/{name}/mcp`，并包含内置的网关聚合入口；`/public/mcp_hub` 返回同一数据的 hub 视图（UI 使用）。二者无需认证，按 IP 限流。`make_public` 对应 `PATCH public_listing`。
- **发现目录**：旧 `mcp_registry.json`（精选的第三方 MCP server 清单，含分类）作为编译期内嵌资源，`GET /admin/v1/mcp-catalog/discover?query=&category=` 返回筛选结果与分类列表；内容随版本发布更新。
- **按用户状态**：`/admin/v1/me/mcp-credentials`（列出本人在各 server 的 BYOK/OAuth 凭证状态，不返回明文）、`PUT/DELETE /admin/v1/me/mcp-servers/{id}/credential`（BYOK）、`DELETE .../oauth-credential`、`GET .../oauth-credential/status`、`GET/PUT/DELETE .../variables`、`GET /admin/v1/me/mcp-variables/status`（各 server 缺失变量）。管理员撤销他人凭证用 `DELETE /admin/v1/mcp-servers/{id}/user-credentials/{user_id}`；`GET /admin/v1/mcp-servers/{id}/user-credentials` 列出已存凭证的用户（仅元数据）。所有凭证写入后精确驱逐缓存并撤销对应 Redis token 缓存。
- **其他**：`GET /admin/v1/mcp-tools`（主体可见的全部工具，含来源 server）、`GET /admin/v1/mcp-access-groups`、`GET /admin/v1/network/client-ip`（返回网关解析出的客户端 IP 与是否命中 `internal_cidrs`）。

#### 8.10.16 计费

- **价格来源**：`mcp_tool_prices`（server、tool 或 `*`），对等旧 `mcp_info.mcp_server_cost_info` 的 `tool_name_to_cost_per_query` 与 `default_cost_per_query`；匹配顺序：精确工具 → `*` → 0。价格随 `price_version` 冻结在 operation 上。
- **结算契约 [设计方决定]**：MCP 工具调用的价格是"每次已发送的调用"，网关无法证明上游未执行，因此 dispatched 之后的所有结局（成功、上游 `isError`、超时、下游取消、`during_mcp_call` 中止）都按价格以 `Authoritative` 结算（金额由价格表唯一确定，不存在未知用量）。dispatch 前的失败（授权、guardrail 拒绝、缺凭证、准入拒绝）按 `ProvenZero`。进程在 dispatched 后崩溃，恢复任务可以直接以价格表金额结算为 `Authoritative`，不需要进入 uncertain；这是 §8.7.1 中 "dispatched 过期 → uncertain" 规则的一个由契约支持的例外，在迁移表中以 `settle(Authoritative, basis_source = price_contract)` 表示并有测试。
- **插件改写成本**：旧系统允许 `post_mcp_call` hook 设置 `response_cost`。新系统允许 post 插件返回 `cost_override`，只能在预占额度内生效；超过预占时按预占结算并记录差额告警（硬预算不被插件突破）。
- **预算**：`resource_budgets` 支持 `(mcp_server, id)`；预占同时作用于主体各作用域与 server 资源预算。
- **rollup**：spend_events 记 `resource_kind = mcp_tool`、`resource_id = mcp_tools.id`、`server_id`；spend_rollups 写 `(mcp_tool, id)`，server 级聚合由查询按 `mcp_tools.server_id` 汇总。替代旧 `LiteLLM_DailyToolSpend` 与 `LiteLLM_SpendLogToolIndex`。
- **无价格的工具**仍产生零费用 UsageEvent（用于工具调用统计与日报），不创建 billing operation，事件经 outbox 写入，不进入准入事务。
- **sampling 与 LLM tool bridge** 的模型调用是独立 operation，`parent_request_id` 指向触发的工具调用或根请求。

#### 8.10.17 LLM tool bridge（Responses / Chat 中的网关 MCP 工具）

- 请求 `tools` 中 `{"type":"mcp","server_url":"litellm_proxy"}`（全部可见 server）或 `"litellm_proxy/mcp/<name>"`（单个 server），以及指向本网关 `/mcp/<name>` 的绝对 URL，由网关展开为函数工具（名称编码同 §8.10.6），并按 `require_approval` 决定是否自动执行（旧 `litellm/responses/mcp/tool_precheck.py`）。
- 执行循环：模型返回工具调用 → 网关按 §8.10.8 执行（principal 为原请求 principal）→ 结果追加 → 再次调用模型，直到无工具调用或达到最大轮数（引导配置，默认 10）。每一轮模型调用是一个独立 attempt 序列（`part_index` 递增），每个工具调用一个 operation；流式响应在轮次之间输出工具调用与结果事件（旧 `mcp_streaming_iterator.py`），最终 usage 为各轮之和，并在响应中按轮给出明细（旧 `round_billing.py`）。
- 任何一轮失败按该轮的结算依据处理，已完成轮次的费用不回滚。

#### 8.10.18 可观测性与诊断

- Trace：`mcp.request`（方法、作用域）→ `mcp.server_call`（server id、工具原名、传输、outcome）；工具参数与结果不进 span 属性。下游 `_meta` 中的 W3C trace context 被接受为父 span（旧 `_mcp_meta_trace_carrier`）。
- Metrics（标签受 §8.9 基数约束，server 维度只对全局 server 输出，组织私有聚合为 `org_private`）：`litellm_mcp_tool_calls_total{server,outcome}`、`litellm_mcp_upstream_latency_seconds`、`litellm_mcp_sessions_active`、`litellm_mcp_stream_handoffs_total`、`litellm_mcp_replay_gap_total`（续传超窗次数）、`litellm_mcp_oauth_refresh_total{result}`、`litellm_sandbox_instances{state}`。
- 调试：请求头 `x-litellm-mcp-debug: true` 且主体有 `admin:read` 时，响应 `_meta` 附加脱敏的认证解析来源与上游状态（旧 `mcp_debug.py`：去除已知 secret 值、只给 body 前缀）。

#### 8.10.19 故障处理矩阵

| 故障 | 行为 |
|---|---|
| Redis 不可用 | 有状态会话无法建立或恢复，返回 503；无状态请求与 2026-07-28 continuation 不依赖 Redis 会话，照常服务（限流按 §8.2 降级规则）；OAuth state、token 缓存失效时回源 PG（token 刷新锁不可用时退化为不加锁刷新并告警，refresh token 轮换的 PG 版本校验保证不丢失） |
| 流持有者实例崩溃 | 客户端重连 GET，新实例 CAS 取得持有权并按 `Last-Event-ID` 补发；在途 POST 的响应流随实例断开，相应工具调用按 §8.10.16 结算 |
| 旧式 SSE 持有者崩溃 | 会话丢失，客户端重建（传输固有限制） |
| 上游超时/断连 | 工具调用 `isError`；聚合列举标记 outcome；不自动重试有副作用工具 |
| 上游 401 | `OAuthDelegate`：把上游挑战转换为网关资源元数据挑战返回下游；按用户 OAuth：刷新一次，仍失败删除凭证并返回 401 + 授权链接；server 级凭证：告警并标记健康 `unhealthy` |
| PG 不可用 | 有价格的工具调用不 dispatch（503），无价格工具调用照常，管理面不可写 |
| runner 不可用 | stdio 工具 `isError` + 503 语义，告警 |
| KEK 缺失新 kid | 不启用新 kid（§8.13 门槛），旧游标继续可解 |

#### 8.10.20 安全要点

- **SSRF**：所有上游 URL、OAuth 元数据中的端点（authorization/token/registration/jwks/introspection）、OpenAPI base URL、旧式 SSE 的 `endpoint` 事件 URL 都经 `UrlPolicy`，每次建连校验解析 IP；OAuth 发现得到的端点必须与 issuer 同 origin 或在 server 显式配置的端点 origin 白名单内（防止恶意上游元数据把 token 请求引向内网）。
- **凭证隔离**：server 级凭证只在出站构建时解密，按 `(origin, credential)` 分连接池（§8.14）；按用户凭证的上游会话与目录缓存按用户隔离；会话记录中只存凭证指纹，不存 token。
- **多租户**：组织私有 server 的名称、工具、健康、会话视图都不跨组织可见；`/registry.json` 只列全局 public server；授权检查在每个请求重做，不依赖会话建立时的结果。
- **头注入**：`forward_headers` 与 `request_header` 型 stdio env 只接受白名单中的头，值长度上限、拒绝控制字符。
- **继承进程环境**：网关不 spawn 进程；runner 以空环境启动 stdio 进程（修正 `R/gateway-mcp/src/configured.rs::connect_service` 中 `Command::envs` 继承父进程环境的问题）。

#### 8.10.21 `gateway-mcp` 移植决定（§12 中 `infra-mcp / app::mcp` 一行的展开）

`legacy.rs` 的实际内容：它是**下游（网关作为 MCP server）的旧式 HTTP+SSE 传输**，提供 `GET /mcp/sse`（返回 `endpoint` 事件）与 `POST /mcp/sse/messages?session_id=`，会话存进程内 `moka` 缓存（`max_capacity 10_000`、`time_to_idle 300s`），并做 Host/Origin 校验与会话所有者指纹校验。它不是上游 SSE 客户端；官方 crate 不支持上游 SSE（`configured.rs` 对 `McpTransport::Sse` 返回 `ConfigFault::SseTransport`）。全量对等需要下游 `/mcp/sse`（旧系统 `server.py` L3029-3037），因此 `legacy.rs` 保留改写，各模块处理如下：

| 官方模块 | 处理 | 说明 |
|---|---|---|
| `lib.rs`（`Operation`、`Operations`、`ServerOutcome`、`RestTool`） | PORT → `ports::mcp` / `domain::mcp` | `ServerOutcome` 增加 `AuthRequired` |
| `server.rs`（`McpServer: ServerHandler`） | PORT → `api-http::mcp` | 增加 completion、logging、subscribe 处理与 2026-07-28 `InputRequiredResult` 路径 |
| `routes.rs` | REWORK | 路由表扩为 §8.10.5 全集；REST 路由挂到 `/mcp-rest/*` 并接入 §8.10.8 管道 |
| `sessions.rs`（`LocalSessionManager` + 进程内 owner 缓存） | REWORK | 保留 stateful/stateless 分流与 `fingerprint` 算法；会话存储换成实现 `rmcp` `SessionManager` 的 Redis 版本（§8.10.5），owner 校验读 Redis |
| `legacy.rs`（下游旧式 SSE） | **REWORK（保留）** | 保留 Host/Origin 校验、`same_origin`、endpoint 事件格式与所有者校验；会话表改为 Redis 记录 + 实例频道转交（§8.10.5） |
| `relay.rs`（`RelayClient`） | PORT | 增加 progress token 映射测试与取消传播 |
| `native.rs`、`native/catalog.rs`、`native/registry.rs` | REWORK | 保留前缀最长匹配、分页循环检测、allowlist、outcome 汇总；`Registry` 静态目录改为由配置快照 + `ServerResolver` 按 principal 解析；`Limits` 的进程内信号量改为 Redis 许可 |
| `configured.rs` | REWORK | 只保留 static 认证头构建与 URL 形状校验；stdio 分支删除（改为 runner 桥），新增 SSE 客户端与 §8.10.9 全部认证变体；`litellm_config`/`litellm_secrets::SecretSource` 依赖换为新 `credentials` 端口 |
| `error.rs` | PORT | 保留"谁的错决定状态码"与脱敏规则 |
| `request.rs` | PORT | |
| `examples/stdio_proxy.rs` | DROP | 依赖 Python 测试夹具 |
| `tests/gateway/*` | 重写进 `tests/test_suite`（§11），上游夹具改为 Rust 编写的 MCP server（stdio 夹具在 runner 测试镜像中运行） | 零 Python（§2.4） |

#### 8.10.22 新增/修改的表

MCP 的表（`mcp_servers`、`mcp_server_health`、`mcp_stdio_specs`、`mcp_openapi_specs`、`mcp_pinned_catalogs`、`mcp_tools`、`mcp_toolsets`、`mcp_toolset_tools`、`mcp_permissions`、`mcp_oauth_clients`、`mcp_user_credentials`、`mcp_user_variables`、`mcp_sso_assertions`、`oauth_clients`、`oauth_grants`、`mcp_tool_prices`、`sandbox.instances`、`sandbox.leases`）、对 `grants`、`api_keys`、`spend_events`、`spend_rollups` 的修改以及 Redis 键空间，统一列在 §9。

#### 8.10.23 管理 API 资源

前缀 `/admin/v1`，遵循 §8.11 约定（游标分页、`If-Match`、`Idempotency-Key`、审计）。

| 资源 | 操作 | RBAC |
|---|---|---|
| `mcp-servers` | CRUD、`:import`、`:test-connection`、`:test-list-tools`、`/{id}/health`、`/{id}/pin`（POST/DELETE）、`/{id}/tools`、`PATCH public_listing` | §8.10.7 |
| `mcp-server-drafts` | 创建（TTL 5 分钟）、OAuth 授权测试、转正 | manage 能力 |
| `mcp-server-submissions` | 提交、列出、撤回、`approve`、`reject` | `mcp_server:submit` / `mcp_submission:review` |
| `mcp-stdio-specs` | 创建版本、列出、废弃 | `mcp_stdio:manage` |
| `mcp-openapi-specs` | 创建、刷新、预览工具 | manage 能力 |
| `mcp-toolsets` | CRUD | 管理：`mcp_toolset:manage_*`；读取：被授予者可读本人可用的 toolset |
| `access-groups`（§8.11.2，成员 kind = `mcp_server`） | CRUD、成员 server 管理 | `mcp_access_group:manage_*` |
| `mcp-permissions` | 按主体读写（`/{subject_kind}/{subject_id}`） | 与该主体的管理权限一致（如 key 的 MCP 权限由能管理该 key 的角色修改，且只能收窄到其上层范围） |
| `mcp-tool-prices` | CRUD（生成新的价格覆盖版本） | `platform_admin`（全局 server）、`org_admin`（组织私有 server） |
| `mcp-sessions` | 列出、按条件终止 | `mcp_session:*` |
| `mcp-settings` | 读写语义过滤、工具搜索、客户端白名单（组织级覆盖）、公共目录开关 | `platform_admin`（全局）、`org_admin`（组织覆盖） |
| `mcp-catalog/discover`、`mcp-catalog/openapi` | 只读内置目录 | `platform_viewer`/`org_admin` 及以上 |
| `mcp-tools` | 只读：主体可见工具（工具策略经 §8.11.5 的 `tools/{id}/policy` 维护） | 任意认证主体 |
| `mcp-servers/{id}/user-credentials` | 列出（元数据）、撤销指定用户 | `mcp_user_credential:revoke_any` |
| `me/mcp-credentials`、`me/mcp-servers/{id}/credential`、`.../oauth-credential`（`status`、DELETE）、`.../variables`、`me/mcp-variables/status` | 本人凭证与变量 | `mcp_user_credential:manage_self` |
| `network/client-ip` | 只读 | 任意认证主体 |
| `sandbox-instances` | 只读列表、强制回收 | `platform_admin` |

数据面（非 `/admin/v1`）：§8.10.5 的 MCP 传输路由、`/mcp-rest/tools/list|call`、`/registry.json`、`/public/mcp_hub`、§8.10.12 的 OAuth 与 `/.well-known/*` 端点。

### 8.11 管理 API（api-http::admin）

- 前缀 `/admin/v1`。资源清单按能力域列在 §8.11.1–§8.11.9（MCP、授权、身份、集成与告警、平台功能的详细资源表分别在 §8.10.23、§8.17.15、§8.21.14、§8.22.6、§8.23.26），其中包括 `bootstrap`（§8.1）、`budget-balances`（当前周期各作用域的 settled、reserved、adjustments、hard/soft limit，member 可看自己的作用域）、`billing-operations`（查询与 `resolve`，§8.7.1）、`catalog-versions`（查看、激活、回退）、`job-runs`、`audit-logs`。每个资源在 §6.2 的 RBAC 中有对应权限。
- `GET /v1/models` 与 `GET /v1/models/{id}`（数据面）只返回调用方 principal 可访问的模型组（组织私有 + 已授权的全局 − key/team 收窄，通配 group 按 §8.4.2.4 展开）；每个条目带 `x_litellm` 扩展对象（mode、上下文与输出上限、价格、reasoning 档位、能力，§8.27.2），`?expand=model_info` 返回完整模型信息（附录 A.4.1）。
- 约定：JSON；游标分页；乐观并发（`version` 字段 + `If-Match`）；OpenAPI 3.1 由 `utoipa` 从代码生成，作为 console 的类型来源。
- **幂等**，写操作支持 `Idempotency-Key`，存 `idempotency_keys` 表，`(principal_id, key)` 唯一，保留 24 小时。同 key 不同请求摘要返回 422，查询和重放均重新验证当前权限。记录与业务写入在同一事务内完成，普通响应可以重放。请求摘要不保存原始敏感字段，含密钥明文的响应禁止入表

key 创建、rotate、claim 必须带 `Idempotency-Key`，记录只保存请求摘要、完成标志与资源 id。只有成功提交该次签发事务的调用可返回明文一次，其他并发调用、重试及重复 claim 返回 409 `secret_already_issued` 与当前授权下可见的 key id，不再生成或返回 secret。事务回滚则允许以原幂等键重试。提交结果未知时查询该记录，已提交按 409 处理，确认未提交才可重新执行。调用方若丢失首次响应，通过仍可用的旧 key 或管理登录撤销新 key，再以新幂等键重新签发，不延长或恢复旧 key 的宽限期。即使幂等记录过期，已 active 的记录也不能再次 claim
- 授权：每个 handler 通过 `app` 用例调用 `domain::authz`，不在 handler 里写权限判断。删除操作遵循 §6.1 的级联矩阵。
- **spend 查询**：`GET /admin/v1/spend` 参数为 `scope_type`、`scope_id`、`from`/`to`（闭开区间，UTC）、`granularity`（day/month）、`group_by`（resource、provider 中的若干；按 tag 查看用 `scope_type=tag`，不支持在其他作用域内按 tag 拆分，因为 rollup 不含 tag 维度）与游标分页，结果来自 `spend_rollups`；`GET /admin/v1/spend/events?request_id=` 按请求查明细（来自 `spend_events`，可见范围受 RBAC 限制）。
- **导出**：`POST /admin/v1/spend/exports` 创建异步导出任务（CSV 或 Parquet，按组织与时间区间），由 §8.16 的任务执行，走只读副本。导出产物不依赖对象存储（对象存储只作为可选的缓存后端，§8.5），产物分块（每块 ≤ 8 MiB，压缩）存入 PG 的 `spend_export_chunks`；`GET /admin/v1/spend/exports/{id}/download` 由任意实例流式拼接输出，产物保留 7 天后由清理任务删除。

**权限模型 [设计方决定]**：权限名统一为 `<resource>:<action>`，action 只有 `read`、`write`（创建、更新、删除）和少数特权动作（如 `keys:rotate`、`billing:resolve`、`request_logs:read_body`）。角色到权限的映射是 domain 中的静态表（§6.2 的扩展），按"作用域 × 权限"判定。下表"作用域"一列说明谁可以执行 write：`P` 为 platform_admin，`O` 为 org_admin（只限本组织资源），`T` 为 team_admin（只限本团队），`M` 为 member（只限自己的对象），`B` 为 billing_admin。read 默认对同一作用域下的 viewer 角色开放，`platform_viewer` 可读一切，但读正文类权限（`request_logs:read_body`）例外。门控列只使用 §8.17.4 表 C 已定义的 `FeatureId` 或 §8.17.9 的 limit，逐处映射以 §8.17.4 表 A、表 C 为准；"—（核心）"表示该能力属 §8.17.2 核心清单，或旧系统虽有授权判定或 premium 提示但 §8.17.4 已归核心，不受控；"—"表示新旧系统都不受控。

#### 8.11.1 身份、会话与访问（`app::identity`）

| 资源 | 操作 | 权限 | 作用域 | 门控 |
|---|---|---|---|---|
| `bootstrap` | `POST` | master_key（§8.1） | — | — |
| `me` | `GET`；`POST me/password`；`GET/DELETE sessions?user=me`（§8.21.14）；`POST me/playground-keys`；`me/provider-connections`（list/start/poll/delete）；`GET me/mcp-servers` | 已登录即可 | 自己 | —（核心：个人 provider 连接与 BYOK 在旧服务端无授权判定，§8.17.4 表 A 未列） |
| 公共认证端点 `/auth/v1/*` | 本地登录、OIDC、SAML、登出（见 §8.21.14） | 公开（受登录限流） | — | 组织级 IdP：`org_idp` |
| 网关授权服务器端点（§8.10.12） | `/.well-known/*` discovery、`/register`（DCR）、`/authorize`、`/token`、`/revoke`、`/oauth/device_authorization`；CLI 与 MCP 客户端共用（§8.27.1） | 公开（受限流） | — | — |
| `oauth-clients` | list、revoke（查看与吊销 CLI 与 MCP 客户端在 §8.10.12 授权服务器上的授权，表 `oauth_clients`、`oauth_grants`） | `oauth_clients:read/write` | P；M（只限自己的授权） | — |
| 身份资源（§8.21.14） | `identity-providers`（含 `role-mappings`、`scim-tokens`、`scim-guard`、`scim-group-links`、`test`、`debug-login`、`jwks/refresh`；kind 覆盖 OIDC、SAML、SCIM、JWT、OAuth2 introspection、oauth2-proxy、认证 webhook）、`org-email-domains`、`jwt-key-mappings`、`user-identities`、`platform-settings/auth`（平台 IP 白名单、密码策略、登录限流、会话）、`organizations/{id}/auth-policy`、`sessions` | 见 §8.21.12 | P；O（组织级） | 见 §8.21.2 |
| `invitations` | list、update、revoke；create 在 P8 邮件通道就绪前不暴露（§8.23.23）；领取走 `/onboarding/*`，没有 `/auth/v1/invitations/{token}`（§8.21.14） | `invitations:write` | P；O；T | — |

#### 8.11.2 租户与成员（`app::admin::tenancy`）

| 资源 | 操作 | 权限 | 作用域 | 门控 |
|---|---|---|---|---|
| `organizations` | CRUD；`members`（add、update role、remove） | `organizations:read/write` | P（创建、删除）；O（更新本组织、成员） | —（核心，§8.17.2 组织） |
| `teams` | CRUD（`?state=deleted` 查看软删除）；`members`（add、bulk、update、remove）；`member-permissions`；`?joinable=true`；`join` | `teams:read/write` | P；O；T（成员） | 已删除实体视图：—（核心；旧 UI 只显示 Enterprise 预告横幅、不门控，`ui/litellm-dashboard/src/components/DeletedTeamsPage/DeletedTeamsPage.tsx:22`） |
| `projects` | CRUD；项目模型配额（LimitPolicy 中的 `resource_budgets`） | `projects:read/write` | P；O；T | `projects` |
| `users` | CRUD；`bulk-create`、`bulk-update`；`block`、`unblock` | `users:read/write` | P；O（本组织成员） | limit `max_users`（§8.17.9） |
| `service-accounts` | CRUD | `service_accounts:write` | P；O；T | — |
| `memberships` | 查询（跨 org/team 的成员关系视图） | `memberships:read` | 同作用域 | — |
| `end-users` | CRUD、`block`、`unblock`、按 end-user 查用量 | `end_users:read/write` | P；O | — |
| `tags` | CRUD | `tags:read/write` | P；O | — |
| `access-groups` | CRUD（成员为模型组、MCP server、agent）；可作为 `grants` 的资源端 | `access_groups:read/write` | P；O（组织私有） | — |
| `grants` | CRUD（资源端：model group、MCP server、MCP toolset、access group、agent、search tool、vector store、guardrail、passthrough endpoint、Claude Code 插件、sandbox profile、router profile；授予对象：org、team、project） | `grants:write` | P；O（只能把本组织资源授予本组织的 team/project） | — |
| `tenant-defaults` | `GET/PUT tenant-defaults/{team,user}`（新建 team/user 的默认 LimitPolicy、默认角色、默认模型） | `settings:write` | P；O（组织级默认值） | — |
| `limit-policy-templates` | CRUD（被 end-user/key/team 引用的命名 LimitPolicy，对等旧 BudgetTable） | `limits:write` | P；O | — |

**实现期回写（P2，计划 C1、E-T20-3、E-T20-4）** **[设计方决定]**：`users` 行的写入（禁用、改 email、删除）只能由 platform_admin 执行，或对该用户在**全部**组织中的角色逐一通过 `may_manage_member`（上表"O（本组织成员）"据此收窄）；P2 的创建用户只允许 platform_admin，组织级开通随 SSO/SCIM 在 P6。租户用例先授权再做存在性与归属检查，非平台写入者对缺失或不属于本组织的行一律得到 `Forbidden`（§6.1）。`end-users` 的策略写入经 `limit` 写入用例（`TenancyRepo::set_limit_policy(LimitTarget::EndUser)`），`block`/`unblock` 经 `EndUserRepo::block`（同事务审计与 `litellm_end_users` 通知，值未变时为无操作）；授权在 P10 的 `end-users` 用例。

#### 8.11.3 Key（`app::admin::keys`）

| 资源 | 操作 | 权限 | 作用域 | 门控 |
|---|---|---|---|---|
| `keys` | create（必须带 `Idempotency-Key`，§8.11）、list（`?q=` 按 alias 或 prefix 搜索、`?state=deleted`、`?owner=me`、`?project_id=`）、get、update、`revoke`、`rotate`、`claim`、`block`、`unblock`、`bulk-update` | `keys:read/write`、`keys:rotate` | P；O；T；M（自己的 key） | 自动（定时）轮换为**核心**，不设 FeatureId（§8.17.2 key 轮换；§8.17.4 有意差异）；key 级 guardrail/callback：`scoped_guardrails`、`scoped_callbacks` |
| `budget-adjustments` | create、list（旧 `reset_spend`、`reset_budget` 的等价物，见下） | `billing:adjust` | P；B；O（本组织） | — |

**`reset_spend` 的对等方式 [设计方决定]**：账本不可变（§8.7），所以不提供"清零"。`budget-adjustments` 在当前周期的 `budget_accounts` 上写一条带原因与操作人的贷记（`adjustments` 列加上抵扣额），使"可用额度 = hard_limit − settled − reserved + adjustments"。`spend_events` 与 `spend_rollups` 保持不变，报表仍显示真实花费。调整写入审计，并递增策略版本（§8.2 准入时校验）（"递增策略版本"已被下文实现期回写 D5 修订：调整在账户锁内写入，不递增策略版本）。

**实现期回写（P2，计划 D5、D27-a、D28、E-T10-1 ⑨）** **[设计方决定]**：
- **budget-adjustments（修订上一段"并递增策略版本"）**：调整在账户锁内写入 `adjustments`，准入在同一把锁下读取，因此**不递增**实体策略版本（D5）。`adjust_budget` 只作用于已存在的账户（不建账户），金额 > 0，理由 1..1000 字符；同事务写 `budget_adjustments`、`audit_log` 与 `admin_audit` outbox（org/team 取自账户作用域，金额与理由入 metadata）。
- **key 用例（D27-a）**：`claim` 由 owner 本人领取，有权为该 owner 签发 key 的管理员也可代领（`keys:claim` 与 `keys:write` 对齐：member 限自己的 key，org_admin、team_admin、project_admin 在其作用域内），代领上限为对 owner 的角色上限（`may_manage_member` / ServiceAccount 绑定角色）；`revoke`/`block`/`unblock` 同样受该上限约束，`unblock` 不走 owner 本人路径（§6.1）。
- **幂等（D28、D27-a）**：`idempotency_keys(principal_id, key, request_sha256, completed, resource_id, response, created_at, expires_at)`，主键 `(principal_id, key)`，`principal_id` 形如 `user:<ulid>` / `key:<ulid>`；请求摘要 = 规范化 JSON（键排序、剔除 secret 字段）`{"op": create|rotate|claim, "target": <key id 或 null>, "body": 请求}` 的 sha256，同一幂等键用于不同目标或不同请求 → 422 `IdempotencyMismatch`；含明文的签发只存 `resource_id`，已完成的签发记录重放 → 409 `secret_already_issued` + key id；24 h 过期由"幂等记录清理"任务（每小时，§8.16）删除。

#### 8.11.4 模型、路由与计价（`app::admin::models`）

| 资源 | 操作 | 权限 | 作用域 | 门控 |
|---|---|---|---|---|
| `model-groups` | CRUD、`visibility`（是否进 hub）、`routing-policy`（GET/PUT）、`cache-policy`（GET/PUT）、`aliases` | `models:read/write` | P（全局）；O（组织私有） | — |
| `deployments` | CRUD、`enable`、`disable`、`test-connection`、`health-check`、`k8s-pods`（K8s Service endpoint 的 pod 发现，§8.14.1） | `models:write` | P；O | — |
| `deployments/{id}/health-checks` | list（历史）、`POST`（手动执行，限流，§8.26.6） | `health:read`、`health:run` | P；O | — |
| `health/latest` | `GET`（每个 deployment 最近一次检查结果与熔断状态） | `health:read` | P；O | — |
| `credentials` | CRUD（明文只写不读）、`usage`（被哪些 deployment 引用） | `credentials:write` | P；O | —（核心：平台级 secret 后端属 §8.17.2；组织级外部 secret 引用不移植，§8.13） |
| `price-overrides` | CRUD | `pricing:write` | P；O | — |
| `cost-adjustments` | CRUD（按 provider 或模型组的 margin 与 discount，带生效时间） | `pricing:write` | P | — |
| `pricing/estimate` | `POST`（按模型、token 数和价格版本试算，不写库） | `pricing:read` | 已登录 | — |
| `catalog-versions` | list、get、`activate`、`rollback`、`refresh`（立即拉取远程源） | `catalog:write` | P | — |
| `routing-defaults` | GET、PUT（全局默认策略、重试、cooldown、超时、全局 fallback；存于 `settings` 的 `routing-defaults` namespace） | `routing:write` | P | — |
| `router-profiles` | CRUD（auto、complexity、quality、adaptive 四种智能路由配置，§8.24）、`test-routing`、`validate`、`benchmarks`、`shadow-evals`（start、stop、get）、`state`（adaptive 状态） | `routing:write` | P；O | `auto_router`（§8.17.4 表 A：旧门控只在每种能力超过 1 个的新建与成员写入，`P/management_endpoints/auto_router_endpoints.py:285,291,476`；benchmarks、shadow-evals、state 不另设门控）**[设计方决定]** |
| `passthrough-endpoints` | CRUD | `passthrough:write` | P；O | — |
| `hub-settings` | GET、PUT（是否开放公开目录、介绍、useful links） | `settings:write` | P | — |
| `meta/*` | `providers`（provider 列表与表单字段）、`guardrail-providers`、`search-providers`、`routing-fields`、`roles`、`mcp-registry`、`openapi-registry`、`agent-fields` | 已登录 | — | — |

#### 8.11.5 MCP 与工具（`app::mcp`、`app::admin::tools`）

| 资源 | 操作 | 权限 | 作用域 | 门控 |
|---|---|---|---|---|
| MCP 全部资源（§8.10.23） | `mcp-servers`、`mcp-server-drafts`、`mcp-server-submissions`、`mcp-stdio-specs`、`mcp-openapi-specs`、`mcp-toolsets`、`mcp-permissions`、`mcp-tool-prices`、`mcp-sessions`、`mcp-settings`、`mcp-catalog/*`、`mcp-tools`、`me/mcp-*`、`network/client-ip`、`sandbox-instances` | 见 §8.10.7 | P；O；M（本人凭证） | 见 §8.17.4 |
| `tools` | 工具注册表（MCP 来源工具以 `mcp_tools` 为身份，函数工具由请求中的工具定义登记）：list、get、`policy`（GET/PUT：allow、deny、require_approval，存 `tool_policies`）、`overrides`（按 key/team，CRUD） | `tools:read/write` | P；O；T（本团队覆盖） | — |

#### 8.11.6 Guardrail、策略与 Prompt（`app::guardrails`、`app::policy`、`app::prompts`）

| 资源 | 操作 | 权限 | 作用域 | 门控 |
|---|---|---|---|---|
| guardrail 与策略（§8.22.6） | `guardrails`（含 `approve`、`reject`、`test`）、`guardrail-drivers`、`content-filter-lists`、`guardrail-usage`、`policies`（含版本、状态、`resolve`、`test-pipeline`）、`policy-attachments`（含 `estimate-impact`） | 见 §8.22.6 | P；O | 非全局挂载：`scoped_guardrails` |
| prompt 与策略模板（§8.23.26） | `prompts`（含 `versions`、`test`、`convert-dotprompt`；外部源以 prompt 的 `source_kind` 配置）、`policy-templates`（含 `enrich`、`suggest`、`test`） | 见 §8.23.26 | P；O；T（prompt） | — |
| `compliance/{regulation}`（§8.23.22） | 检查 | spend 明细的 RBAC | P；O | — |

#### 8.11.7 Agent 与平台功能（`app::agents`、`app::platform::*`、§8.23）

| 资源 | 操作 | 权限 | 作用域 | 门控 |
|---|---|---|---|---|
| 平台功能资源（§8.23.26） | `agents`（含 identity、kill-switch、make-public、discover）、`verified-subjects`、`skills`、`memories`、`sandbox-profiles`、`sandbox-tools`、`harness`（数据面 `/v1/harness/*`）、`search-tools`、`workflows/runs`、`claude-code-plugins`、`model-groups/{id}/fallbacks`、`catalogs/anthropic-beta-headers/*`、`subscription-accounts`、`ui-plugins`、`invitations`、`connected-apps`、`router-profiles`、`shadow-evals`、`provider-budgets`、`cache/*` | 见 §8.23.26 | P；O；T；M（按资源） | 见 §8.17.4 |
| `vector-stores` | 注册表：CRUD（外部索引登记与托管 store），`ingest` 转发到数据面 RAG | `vector_stores:write` | P；O；T | —（核心，§8.17.2 managed vector stores） |

#### 8.11.8 用量、计费、日志与健康（`app::admin::spend`、`app::ops`）

| 资源 | 操作 | 权限 | 作用域 | 门控 |
|---|---|---|---|---|
| `spend`、`spend/events`、`spend/exports` | 原有（§8.11）；`scope_type` 增加 `agent`、`project`、`end_user` | `spend:read` | P；B；O；T；M（自己） | **核心**，不设 FeatureId：旧 `/spend/report`、`/global/spend/report` 的 premium 判定（`P/spend_tracking/spend_management_endpoints.py:1526,1841`）在 §8.17.4 表 A 已归核心（§8.17.2 计费），跨组织范围只由 RBAC（`platform_*`）决定 **[设计方决定]** |
| `budget-balances` | 原有 | `spend:read` | 同上 | — |
| `billing-operations` | 原有（查询、`resolve`） | `billing:read`、`billing:resolve` | P；B | — |
| `request-logs` | list、get、`body`（§8.26.5） | `request_logs:read`、`request_logs:read_body` | P；O；T；M（自己）；B（不含 body） | —（核心：正文保留与脱敏设置在 §8.17.4 表 A 无对应判定点） |
| `sessions/{id}/request-logs` | list（会话视图，供 `debug` 命令使用） | `request_logs:read` | 同上 | — |
| `request-logs/erasure` | `POST`（按 user 或 end-user 删除正文、匿名化标识） | `request_logs:erase` | P；O | — |
| `analytics/*` | `overview`、`requests`、`errors`、`cache`、`model-insights`、`user-agents`、`tools`、`guardrails(/{id})`、`prompt-caching(/leaky-keys)` | `analytics:read` | P；B；O；T（范围内） | — |
| `audit-logs` | list、get | `audit:read` | P；O | —（核心，§8.17.2 审计日志） |
| `health/latest`、`deployments/{id}/health-checks` | 见 §8.11.4 | `health:read` | P；O | — |
| `system/warnings` | list、`ack`（忽略或暂停，最多 30 天） | `system:read/write` | P | — |
| `system/instances` | list（来自 `instance_heartbeats`：版本、role、快照 revision、kek_ids） | `system:read` | P | — |
| `system/dependencies` | GET（PG、Redis、OTel、secret 后端的连通性）、`test` | `system:read` | P | — |
| `system/secret-backends` | GET（只读状态）、`test` | `system:read` | P | —（核心，§8.17.2 secret 后端） |
| `system/egress-ips` | GET（网关出站 IP，供用户配置上游白名单） | 已登录 | — | — |
| `job-runs` | 原有 | `system:read` | P | — |
| `catalog-versions` | 见 §8.11.4 | | | |
| 授权（§8.17.15） | `license`、`license/entitlements`、`license/gated-configs`、`licenses`、`license-revocations`、`deployment-identity` | 见 §8.17.15 | P（`entitlements` 对所有带 admin scope 的主体可见） | — |
| `system/kek` | GET（KEK 状态与各实例已加载的 kek_ids）、POST（启动 rewrap，§8.13） | `system:write` | P | — |

#### 8.11.9 集成、告警与设置（`app::integrations`、`app::alerting`、`app::admin::settings`）

| 资源 | 操作 | 权限 | 作用域 | 门控 |
|---|---|---|---|---|
| 集成与告警（§8.22.6） | `integrations`（含 `test`、`status`、`pause`、`resume`、`rewind`、`dlq`）、`integration-kinds`、`exports`、`logging-policy`、`alert-channels`、`alert-routes`、`alert-silences`、`alerts`、`alert-detectors`、`email-event-settings` | 见 §8.22.6 | P；O；T（team 级集成） | team/key 级集成：`scoped_callbacks`；受控 sink 与渠道：`callback.gcs_bucket`、`callback.azure_blob`、`callback.gcs_pubsub`、`alert.pagerduty`、`alert.email_sendgrid`、`alert.email_resend`，邮件 logo 与联系人：`email_branding`（§8.17.4 表 C）；其余集成、渠道与 SMTP 邮件：—（核心） |
| `ui-settings` | GET、PUT（主题、导航可见性、页面访问控制、用户横幅、默认语言）；`PUT logo`、`PUT favicon`（≤ 512 KiB，存 PG） | `ui_settings:write` | P | 品牌定制：`ui_customization` |
| `settings/{namespace}` | GET、PUT。namespace 枚举为 `pricing`（无价格模型拒绝）、`routing-defaults`、`request-logging`（§8.26）、`websearch-interception`、`observability`（trace URL 模板）、`release-check` | `settings:read/write` | P（O 可写组织覆盖的子集） | —（核心：各 namespace 在 §8.17.4 表 A 均无对应判定点） |
| 数据面工具端点 | `/v1/utils/{token_counter,tokenize,detokenize,cost,supported_params,transform_request}`（附录 A.4.1） | 推理 key | — | — |

**设置类资源的存储 [设计方决定]**：`settings/{namespace}` 与 `ui-settings` 存入单表 `settings`（namespace 为主键，JSONB 值，`version`）。每个 namespace 的结构在 domain 中定义并校验（不接受未知字段）。会影响请求处理的 namespace（`pricing`、`routing-defaults`、`websearch-interception`）写入时递增 `config_revision`（§8.12），进入配置快照。认证相关的平台设置在 `platform_settings`（§8.21.3），MCP 设置在 `mcp-settings`（§8.10.23），不进入本表。

**明确不提供运行时编辑的旧能力 [设计方决定]**：旧 `/config/update`、`/config/field/*`、`/config/yaml`、`/config/list` 直接改写 YAML 或 DB 中的 `general_settings`。新系统中，这些字段要么已有类型化资源（上表），要么属于引导配置（监听地址、PG/Redis 连接、secret 后端、KEK、OTel 端点，§8.12），只能通过部署变更。旧 `/cache/settings`、`/coordination_redis/settings`、`/config_overrides/{hashicorp_vault,cyberark}` 修改的是基础设施连接，按 §8.12 的启动顺序，它们在连接 PG 之前就要初始化，所以只提供只读状态与连接测试（`system/dependencies`、`system/secret-backends`）。附录 A.2 的这些条目按"由引导配置取代"验收。

### 8.12 配置与热更新

- **引导配置**（TOML，启动时读取，文件变更热加载可热更新部分）：监听地址、`public_base_url`、可信代理 CIDR 与 XFF 跳数、cookie 属性、Postgres/Redis 连接、secret 后端、KEK 引用、平台自身的 OTel/Prometheus/Sentry 设置（§8.19.7）、日志级别、默认限流/超时、追加 provider spec 的目录 `providers.spec_dirs`（§7.4.6）、MCP 的 `allowed_hosts`/`allowed_origins`/`internal_cidrs`/协议版本集合（§8.10.5）、授权的一次性导入引用（§8.17.6）。**插件、集成、guardrail、身份提供方、授权与平台设置的配置只存 DB**（经管理 API 维护，唯一配置源，§8.21.3），引导配置不声明它们，避免同一能力两个配置源。
- **业务配置**（DB，经管理 API 修改）：模型组、deployments、凭证、组织/团队/key、预算、MCP server、集成、guardrail、策略、prompt、身份提供方、授权与吊销列表、平台设置（`platform_settings`、`settings`）。
- **revision 的范围化**：`config_revision` 不是全局单行，而是每个作用域一行：`global` 一行加每个组织一行。组织内的写入只锁并递增本组织的行，不同组织的管理写互不串行；影响全局资源的写入递增 `global` 行。NOTIFY payload 带作用域。Principal 缓存的清空范围最多到单个组织（按 `user_id → key_ids`、`grant → org` 反向索引精确驱逐，无法精确定位时清空该组织），任何单个组织的成员变更或 OIDC JIT 开户都不会清空其他组织的认证缓存。定期一致性校验读取 revision 表（行数 = 组织数 + 1，单次索引扫描）。下文的"单行"均指单个作用域的行。
- 变更传播使用单行 `config_revision`。所有影响配置快照或 Principal 的写入，包括删除、级联、后台任务与 seed，在同一 repository 事务中更新实体、递增 revision 并执行 `pg_notify('litellm_config', payload)`，事务提交后由 PG 投递。payload 只包含 revision 和受影响范围，不含 secret。递增使用受行锁保护的事务更新，不以 sequence 或各实体的 `max(version)` 代替，事务回滚时 revision 也回滚

各实例在直连 DSN 的专用连接上先执行并提交 LISTEN，再用新的一致性读事务加载快照及其 revision，加载期间缓冲通知。单实例只运行一个重载任务，连续 revision 可只重建受影响组织或全局部分，缺号、范围不完整或读取时数据库 revision 已超过该通知时全量重载。快照和已应用 revision 一起原子发布，不能用某个组织的局部重载冒充更高全局 revision 已全部应用。Principal 缓存项绑定其配置 generation，不能被使用新 generation 的请求复用，防止驱逐期间旧回源结果重新入缓存。旧通知可以忽略，失败不推进 revision。每 60s（`config_sync.check_interval`）从主库读取整个 revision 向量（单次索引扫描），任何作用域与已应用值不同即全量重载并清空 Principal 缓存，开销不随组织数增长（实现期回写，P1：原文"读取这一个 revision"与范围化后的多行不一致，以读向量为准）。断线重连遵循相同的先订阅后快照流程，准入与 ready 规则见 §8.1

**实现期回写（P1，计划 D14、D40、PF10、PF12，正式记录见 `adr_011`、`adr_016`）**：

- **NOTIFY 与重载规则**：频道 `litellm_config`，payload `{"scope":"global","revision":N}` 或 `{"scope":"org","org_id":"<ulid>","revision":N}`。重载：revision 不大于已应用值忽略；某个组织的下一个连续 revision 且读取时其余作用域未变则只重建该组织；`Global`、缺号、未知作用域、读取时 revision 已超过通知一律全量重载；LISTEN 连接断开（`Lost`）为终态，置 `Stale`、发布全部失效、重订阅后全量重载；加载失败不推进已应用 revision，按 1s 到 30s 的退避重试。`config_sync.check_interval` 默认 60s，`config_sync.deadline` 默认 120s，超过 deadline 未确认同步则停止准入（§8.1）。
- **启动步骤名与 `Reloader` 的对应（D40）**：`Reloader` 公开三个启动步骤 `subscribe()`、`load_initial()`、`drain_backlog()`（`start` 依次执行），本节"建立并提交 LISTEN → 一致性快照 → 处理积压变更"对应 `startup_step` 日志中的 `listen`、`snapshot_load`、`backlog_drain`；完整步骤序列为 `bootstrap_config`、`secrets_kek`、`postgres`、`redis`、`listen`、`snapshot_load`、`backlog_drain`、`scheduler`、`http_listen`、`ready`，P6 在 `backlog_drain` 与 `scheduler` 之间插入 `license_evaluation`，完整序列共 11 步（`STARTUP_STEPS` 为单一常量）。
- **组织 revision 行由触发器创建（PF12）**：`schema.sql` 的 `AFTER INSERT ON organizations` 触发器自动写入该组织的 `config_revision` 行；建组织的代码同事务 bump `Org(id)`，不另写 `config_revision` 行。

**实现期回写（P2，计划 D15、D16/R5、E-T20-4、E-T20-5、E-T19-7、E-T23-1）** **[设计方决定]**：
- **`litellm_end_users` 频道与按频道分派（R5）**：EndUser 变更在同一事务 `pg_notify('litellm_end_users', '{"org_id":…,"external_id":…}')`，不 bump 配置 revision、不触发配置重载。LISTEN 复用同一条直连会话（再 `LISTEN litellm_end_users`）；订阅按 `notification.channel()` 分派：`litellm_config` 走原路径，`litellm_end_users` 解析为 EndUser 通知并交给 EndUser 缓存做精确驱逐（不置 `Lost`、不全量重载）；未知频道记 WARN 并忽略。LISTEN 断开（`Lost`）时同时清空 EndUser 缓存。不可读的 EndUser 通知只记录错误种类与 payload 长度（payload 含外部身份）。
- **组织插入触发器的第二个职责（D15）**：同一触发器函数同时创建该组织的 `org_end_user_quota` 行。
- **启动顺序中的 P2 订阅（E-T19-7、E-T20-5、E-T23-1）**：Principal 缓存的失效任务与 EndUser 缓存的跟随任务在 `backlog_drain` 之后、配置重载循环启动之前订阅并启动，启动步骤名不变。引导配置新增 `[auth]` 段（§8.1）；`[billing]`、`[keys]` 段与 billing 循环的接线见下一条。

**实现期回写（P2，计划 D7、D8、D9、D23、D27、E-T12-1、E-T21-2、E-T21-6、E-T22-1、E-T23-2）** **[设计方决定]**：
- **`[billing]` 段**（全部 `deny_unknown_fields`，时长为非零 humantime）：`lease_ttl`（600 s）、`pg_failover_rto`（120 s）、`recovery_interval`（60 s）、`recovery_batch`（100，≥ 1）、`accrual_lookback_days`（7，≥ 1；**单值**同时供账本 `accrue` 的锚点窗口与 PTU 任务的回溯，且 `(days + 1)` 天必须小于归档围栏年龄）、`partition_lock_timeout`（500 ms，整毫秒，1 ms–2147483647 ms）、`backlog.org_deployment_threshold`（100）、`backlog.platform_deployment_threshold`（1000）、`backlog.refresh`（10 s）、`retention.spend_events`（`"13 months"`，1–1200 个月）、`retention.reconciliation_sla`（30 天）、`retention.spend_events_max_bytes`（可选，> 0）、`retention.month_margin`（1 h）。**`[keys]` 段**：`rotation_grace`（24 h）、`claim_window`（7 天）。规则违反时 check-config 与启动都以退出码 2 失败，错误只报键路径、不回显值；`lease_ttl ≤ pg_failover_rto` 报 `lease_ttl_not_above_rto`。归档 `older_than` = 2 × `lease_ttl` + `retention.reconciliation_sla`，派生而无独立配置键（§8.7.1）。
- **不在 P2 接线的配置**：`[ratelimit] fail_open` 在 P3 随请求路径接线（§8.2，E-T23-2）。`deployments.ptu_count`/`tpm > 0` 由 schema 的 `CHECK (> 0)` 保证，P2 的配置文件不承载这两个字段；P10 的 deployment 管理写入必须校验（或映射 CHECK 违反）。`lease_ttl` 远大于 dispatch 前窗口（E-T21-6）只做文档说明：P2 没有可配置的 dispatch 前上界可比较，P3/P5 出现该上界（请求路径、guardrail 超时）时加校验。
- **启动顺序**（步骤名不变）：`postgres` 步骤在 schema 与持久化检查之后，对 `PartitionedTable::ALL` **同步执行一次无围栏的分区预创建**（`ensure_unfenced`：`BEGIN` + `lock_timeout` + `litellm_ensure_partitions`，以 PL/pgSQL 函数内按表的 advisory xact lock 与 leader 的任务串行化），所有角色都执行；失败以退出码 4 结束（`error_kind = partition_ensure_failed`）。**[设计方决定]**（task-23b review S1）接受：父表锁争用下 500 ms 的 `lock_timeout` 可能使启动退出 4，不做进程内重试，由编排器重启重试；分区已存在时只取 advisory lock。`scheduler` 步骤在所有角色注册分区维护、billing 归档、key 生命周期（每批 500）、PTU 分摊与幂等清理，由调度器按 `admin_only` 选主；建立 `PgHealthFeed::channel()`，探测循环每次 PG 探测后先 `PgHealthSender::send` 再 `set_postgres`；只在 data-plane/all 角色启动 `RecoveryLoop` 与 `BacklogGuard` 的刷新 future，二者都放入后台任务集，关停时在 `shutdown_grace` 内 join、超时 abort。
- **未关闭事项（task-23b review）**：S2——启动路径的 `ensure_unfenced` 没有其他维护事务具备的事务 span 与语句计数（`db.statements`、`db.lock_held_us`），S1 场景下的启动诊断缺少数据；S4 余项——`billing.lease_ttl` 没有上界校验，极大值要到 SQL interval 计算时才失败。两项均未在 P2 处理，留待后续阶段。

**实现期回写（P3，计划 D8、D11、D22、D34、E-T9-1、E-T10-1、E-T23-1、E-T25-1、E-T26-3）** **[设计方决定]**，新增的引导配置键与其设计位置（全部 `deny_unknown_fields`，时长为非零 humantime，规则违反时 `check-config` 与启动以退出码 2 失败，错误只报键路径、不回显值，参考 `config/litellm.example.toml`）：
- **按条目隔离的快照加载（E-T9-1 ①）**：P1 D14、D40 只定义了整体加载失败。P3 起，解码失败的 model group 不从快照消失，以"不可用"占位保留其名字，`resolve_model_group` 命中占位即停止并返回 503，不得落到同名的全局或通配 group（否则会静默换了 provider、凭证与地区），记 ERROR 与指标 `config_entry_isolated_total{kind}`，上一个可用版本之外的语义不丢失。
- **`[ratelimit]`**：`fail_open`（默认 false，D8，P2 的 `[ratelimit] fail_open` 在此接线）；`per_scope_headers`（默认 true，是否在最紧作用域头之外同时写各作用域的 `x-ratelimit-<scope>-*` 头）。`LocalLimiter` 的存活实例数由 server 中每 15 s 的循环读 `InstanceRegistry::live_instances(ttl)` 写入 `watch::Sender<u32>`（与心跳同周期，读失败保持上次值并 WARN）。
- **`[inference]`**：`embeddings_max_inputs`（默认 2048，1 至 8192）、`part_concurrency`（默认 8，1 至 64，单请求上游并发 = 并发许可数 × `part_concurrency`，§7.2）、`settle_retries`（默认 3，0 至 10，PG 未确认的账本写入的重试次数）、`stream_write_timeout`（默认 30 s）、`allow_fault_injection`（默认 false，`fault_injection` 控制的平台开关）、`capabilities`（**全局生效**：RBAC 按 key 与 team 提供能力之前，每个 principal 持有的能力集合，默认空，因此 `mock`、`deployment_pin`、`byok_request`、`redaction_opt_out` 等控制被拒绝，E-T26-3、§8.4.1.2）。图片取数的超时与大小上限（§8.4 的 20 MiB、50 MiB、10 s）与 `spawn_blocking` 的字节阈值在其消费任务落地前不设配置键，不保留无消费方的死配置。
- **`[cost_bound]`**：`estimate_margin_permille`（默认 100，0 至 1000，"估算类"计数的安全余量，E-T10-1 ①，§7.2）。它是唯一的位置，`[inference]` 下没有同义键（E-T26-3 S7）。
- **`[cache]`**：`l1_capacity_bytes`（默认 256 MiB）、`lookup_timeout`（默认 200 ms，超时按 miss）。**`[postgres] admission_statement_timeout`**（默认 2 s）只约束准入与 dispatch；`settle`、`transact`、`claim_expired`、`renew`、`take_over` 走 jobs 池，不受 2 s 语句超时约束，避免热点账户的行锁等待使结算与租约恢复同池同失败（E-T26-3 S2）。
- **`lease_ttl` 的下限校验（D11，E-T21-6）**：dispatch 之前的时延上界为 `inference::pre_dispatch_bound = cache.lookup_timeout + 2 × postgres.admission_statement_timeout`，要求 `billing.lease_ttl ≥ 10 × pre_dispatch_bound`，否则 `check-config` 与启动以退出码 2 失败、`error_kind = lease_ttl_below_pre_dispatch_bound`；P5 的 guardrail 超时加入同一函数，只有一个计算点。
- **`[server]`**：`shutdown_grace`、`header_read_timeout`、`drain_token`（`SecretField`，至少 16 个字符，可选，设置后启用 `/health/drain`，D34）、`drain_timeout`（默认 30 s，`/health/drain` 等待在途请求的最长时间）、`event_logging_per_minute`（默认 600，1 至 100000，按客户端地址限制无需认证的 `/api/event_logging/batch`，超限 429，计数不可读时 503，§8.23.13）。SIGTERM 后停止接收新连接，在 `shutdown_grace` 内等待在途流与结算，超时的未决调用交给恢复（§4.1）；**关停最坏耗时约 `2 × shutdown_grace + 5 s`**（宽限期结束时被取消的调用要结算，其后后台任务再得到同样的宽限期）加 `postgres.pools.close_timeout` 与 5 s（任务锁会话关闭），按默认值约 100 s，部署的 `terminationGracePeriodSeconds` 必须覆盖。**`[server.inbound]`**：`max_body_bytes`（默认 32 MiB，413）、`max_concurrency`（默认 4096，`/health` 之外超出返回 503 `overloaded`）、`body_idle_timeout`（默认 30 s，单个 chunk 的静默上限，408）、`body_read_timeout`（默认 120 s，已认证请求体到达的总时限，408）、`event_logging_body_timeout`（默认 5 s，无需认证的 `event_logging` 的总时限），逐字节滴灌不能占住连接超过这些限制；请求体在认证之后才读取，未认证的请求从不被缓冲。
- **`[http.record]`**：录制钩子 `infra-http::record::ExchangeRecorder` 由 `[http.record] dir` 开启（默认关闭，D22）。**在钩子接线进适配器之前配置了 `[http.record]` 即启动失败**（退出码 2，明确说明"录制未接线"），不得只 WARN；接线后开启时启动 WARN 并每小时重复。
- **出站私网例外的位置**：`[http.egress] allow_private_cidrs` 与 `[catalog] allow_private_cidrs` 是运维配置，语义见 §8.14。

以上顺序与提交语义依据 [PostgreSQL LISTEN](https://www.postgresql.org/docs/15/sql-listen.html) 和 [NOTIFY](https://www.postgresql.org/docs/15/sql-notify.html)，核对日期为 2026-10-31
- 可选 `seed` 文件（TOML）：首次启动声明式导入模型组、deployments、平台级 IdP 与集成（便于 GitOps），之后以 DB 为准。导入在 advisory lock 下执行，并记录 `seed_hash`，同一 hash 只导入一次，多实例同时启动不会重复导入。
- **启动校验**：`schema_meta` 表保存 `schema.sql` 的内容 hash，二进制在编译期嵌入同一 hash；启动时不一致即拒绝启动，避免新旧二进制与 schema 混用。`litellm-server check-config <file>` 子命令离线校验引导配置与 seed 文件（语法、引用完整性、secret 引用格式），供发布前使用。
- **P6 的启动步骤与引导配置段（实现期回写，P6 Task 31，E-T31-1，D5、D6、D35）**：
  - `license_evaluation` 步骤依次执行 `startup_high_water`（§8.17.7 的高水位交叉校验）、引导配置 `[license]` 的一次性导入、`evaluate_once`，三者任一失败都只写 WARN，不影响 ready（L-1）。`LicenseWriter` 只由该步骤构造的 `LicenseEvaluator` 持有，评估循环（60 s）与 `IdentityDirectory::run` 在所有 role 上启动；该步骤落地之前，生产实例会把 `priority_reservation` 按未授权处理（Task 30 登记的缺陷），现已消除，回归用例 `server::p6_wiring::license_evaluation_publishes_into_the_runtime_handle`。
  - 新增三个配置段与一个子段。`[server.trusted_proxies]`：`cidrs`（默认空，此时 TCP 对端就是客户端）与 `xff_hops`（1 至 8，默认 1）。`[session]`：`cookie_domain`（空即不设）与 `secure`（默认 `true`）；`secure = false` 只在 `[server] public_base_url` 为 `http://localhost` 或 `http://127.0.0.1` 时接受，否则以退出码 2 结束，错误只报键路径。`[license]`：`import_file` 与 `import_secret_ref`（`secret://` 引用）二选一，互斥，一次性导入，导入后以 DB 为准（§8.17.6）。`[identity]`：`login_return_default`（本源路径，默认 `/ui`），控制未指定返回路径的控制台登录结束后的落点。
  - `[server] public_base_url` 缺失时回退为 `http://127.0.0.1:<listen 端口>/` 并写 WARN `public_base_url_unset`。
  - server 二进制只信任嵌入的生产公钥（§8.17.11），所以"验签通过并入库"的导入路径在 app 层验收：`LicenseService::import_bootstrap`（系统 actor，以内容 sha256 为幂等键，用例 `one_time_license_import_is_deduplicated`）；进程级用例只验证拒绝路径，无效授权只写 WARN `license.rejected` 且 `/health/ready` 仍为 200。原计划的"两个实例以同一文件启动得到 1 行"改为 app 层的并发导入用例。
- **启动顺序**，读取并校验引导配置，初始化 secret 后端与 KEK，连接 PG 并校验 `schema_meta`，连接 Redis（失败按 §8.2 的降级策略处理），建立并提交 LISTEN，再从一致性快照加载价格目录 last-good 版本、业务配置和 revision，处理加载期间积压的变更，计算 `LicenseEvaluation`（失败只告警，不影响 ready，§8.17.1 的 L-1），启动后台任务调度器，最后监听端口并置 ready

### 8.13 凭证与 Secret

- provider 凭证遵守 §6.3 的 owner 与 endpoint 绑定，私有 deployment 禁止使用网关宿主默认云身份，必须使用同组织的显式凭证或受限身份。凭证存 `credentials` 表，信封加密：每条记录随机 DEK（AES-256-GCM）加密明文，DEK 被 KEK 包裹；KEK 来自 env 或外部 secret manager。
- 也可只存外部引用：`secret://aws-sm/<name>`、`secret://gcp-sm/...`、`secret://azure-kv/...`、`secret://vault/...`（移植 `secrets-*` 后端，去掉 `compatibility.rs`、`PythonSecretRead`）。
- 云凭证链（SigV4 / GCP ADC / Azure AD）移植 `auth-aws/gcp/azure`，令牌缓存与提前刷新。
- **外部引用与宿主身份的权限**：`secret://` 外部引用与宿主默认云身份（IRSA、GCP ADC 等）只允许 `platform_admin` 在全局凭证中使用；组织凭证只能以内联加密方式存储。否则组织管理员可借网关自身的身份读取平台或其他租户的 secret。
- **凭证类型**：`credential_kind` 为枚举，每种有自己的结构校验：`api_key`、`aws`（access key / secret / session token / role ARN + external id）、`gcp_service_account`（SA JSON）、`azure_client_secret`（tenant / client id / secret）、`azure_api_key`，以及 provider 非常规鉴权的 `oauth_device`、`oauth_client_credentials`、`ibm_iam`、`oci_api_key`、`gdch_service_account`、`workload_identity`（§7.3.5）、集成用的 `integration_secret`（§8.19.5）、webhook 客户端证书 `tls_client`（§8.20.9）、agent 用的 `databricks_oauth`（§8.23.7）。部署位置信息（region、project、location）属于 deployment，不放在 credential。`credentials.owner_user_id` 非空表示用户自有凭证，只有该用户的 key 能路由到引用它的 deployment（§7.3.5）。
- **KEK 轮换**：KEK 带 `kek_id`，可同时配置多个（一个 active，其余只用于解密）。轮换流程：① 把新 KEK 以"仅解密"身份分发到所有实例 → ② 各实例在 `instance_heartbeats` 中上报已加载的 `kek_ids` → ③ 只有当**所有心跳未过期**的实例（不看 ready）都包含新 kek_id 时，才允许把它设为 active 并启动 rewrap 任务（门槛由任务自身检查，不满足则等待并告警；实现期回写，P1 PF8：原文"全部 ready 实例"会让存活但暂时 not ready 的实例恢复后解不开新 DEK）→ ④ §8.16 的后台任务分批将所有 wrapped DEK 用新 KEK 重新包裹（不触碰密文）→ ⑤ 全部完成且所有实例确认后旧 KEK 可下线。这样任何实例都不会遇到解不开的 DEK。
  - **实现期回写（P1，D16）**：active KEK 存 DB `kek_state`（首次以引导配置 `[[kek]]` 第一项初始化，经 `global` revision 传播）；心跳已过期、之后才重新加入的实例由**守卫注册**拒绝：`InstanceRegistry::register` 在一个事务内持 `kek_state` `FOR SHARE`、在其后的语句读在用 KEK 集合并以 `check_loaded` 判定，未加载 active KEK 或任一在用 KEK 即不写心跳行（`KekNotLoaded`）——启动时退出码 4（`kek_not_loaded`），心跳循环重注册被拒时不注册，就绪的 KEK 检查为 `registration_refused`（not ready，之后注册成功才清除），ERROR `heartbeat_reregister_refused` 只在进入被拒状态时记一次；该注册与 `activate` 的 `FOR UPDATE` 互斥，故 `activate` 的门槛（加锁后以 SQL 再查一次）要么看见新心跳，要么注册看见新的 active KEK；**运行中**快照里的 active KEK 不在本实例 KeyRing 中时，该实例就绪检查 `kek = active_not_loaded`、ready=false 并记 ERROR `kek_active_not_loaded`，而不是去解不开 DEK。
- **信封格式与子密钥（实现期回写，P1，D17，正式记录见 `adr_012`）**：AES-256-GCM，12 字节随机 nonce 前置；DEK 包裹的 AAD 为 `litellm-dek-v1|<kek_id>`，凭证正文的 AAD 为 `credential:<credential_id>`；子密钥 HKDF-SHA256，`info = litellm-subkey-v1|<snake_case purpose>`。
- **凭证写入与 KEK 迁移串行化（实现期回写，P1，D42，执行期裁定）**：凭证写入者（`insert`、`replace_sealed`、seed 导入）在同一写事务内 `SELECT active_kek_id FROM kek_state WHERE id = 1 FOR SHARE`，核对 `sealed.kek_id == active_kek_id`，不等即 `CredentialRepoError::StaleKek`（不写、不 bump）；KEK 迁移（`request_rotation`、`activate`、`finish`）先 `SELECT … FOR UPDATE` 锁 `kek_state`，再以独立语句检查前置条件并修改（"先锁后查"：READ COMMITTED 下等到行锁的 `UPDATE … WHERE NOT EXISTS (…)` 不会以新快照重算子查询）。`activate` 返回 `ActivateOutcome::{Activated, InstancesMissing}`，`finish` 返回 `FinishOutcome::{Completed, DeksRemaining}`（加锁前刚提交的旧 KEK 行留给下一轮 rewrap）。实例注册按同一规则持 `FOR SHARE`（见上文守卫注册）。
- **凭证写入的所有者守卫（实现期回写，P1，D41，执行期裁定）**：`CredentialRepo::replace_sealed(id, expected_version, owner: &CredentialOwner { scope: ConfigScope, owner_user: Option<UserId>, kind: CredentialKind }, sealed)` 的 UPDATE 以库中已存的 `owner_org`、`owner_user_id`、`credential_kind` 为条件，三者任一与 `owner` 不符即无行命中，返回 `VersionConflict`，不写、不 bump revision；`update_payload` 传入的正是它校验所用的 scope、owner_user 与 kind。原因：仅凭 `id + version` 更新时，以 Global 作用域声称更新一条组织凭证，会让"外部引用与宿主身份只限全局凭证"的校验按调用方声称的作用域通过。明文缓存的 TTL 同时限定回滚到旧版本密文后旧明文的重新缓存窗口。
- **凭证明文缓存**：缓存键带 `credential.version`，凭证更新（如替换泄露的上游 key）经 §8.12 的通知精确驱逐，旧明文不会在 TTL 内继续被使用。KEK 丢失等于该 KEK 包裹的全部凭证不可恢复，因此 KEK 必须存放在有备份的外部 secret manager 中，灾备见 §13。
- **调用凭证的来源分发（实现期回写，P5 Task 8，653cf82021 与其后续提交）**：`app::providers::ProviderCredentials` 不按 provider 名分支，按来源选择：请求自带 key（BYOK，随客户端 URL 走时也只用这把 key，不询问存储凭证源与宿主身份）、存储的 api_key（由注册表中该 provider 的 `Provider::credentials_for` 格式化）、其余存储种类（由按 `CredentialKind` 注册的 `ports::provider::TokenSource`，server 提供 aws、azure ad、gcp 三个）、宿主身份（`Provider::host_credentials`，只对无凭证行、无请求 key 的全局 deployment 询问；组织 deployment 在此情形直接失败，不回退到宿主身份或平台凭证）。`server::providers::build` 只按族调用各 crate 的 `all`，新 provider 在其 crate 的 `all` 里注册。**待用户复核**：Vertex 部署上存的 api_key 型凭证现在按 access token 使用（`VertexAdapter::credentials_for` 返回 `GcpToken`，此前被拒），实现者在 653cf82021 中裁定，用户尚未确认。
- **其他静态加密**：Responses 正文与 background 事件（§8.15、§8.18.4）、L2 缓存内容（§8.5）、请求日志正文（§8.26）、集成事件正文（§8.19.4）、托管资源的 provider 资源 id（§8.18.7）使用 team 级 DEK 加密；MCP 按用户凭证与变量使用组织级 DEK（§8.10.9）。team 与组织 DEK 同样由 KEK 包裹；删除组织时 crypto-shred 其 DEK。由 KEK 经 HKDF 派生的专用子密钥（`info = litellm-subkey-v1|<snake_case purpose>`，purpose 为 `SourceEncoding`、`McpCursor`、`BridgeEnvelope`、`UiPluginToken`，P7 增加 `McpContinuation`）用于来源编码（§8.15，P3 落地为 `ProvenanceSealer`，`adr_030`）、MCP 游标与 continuation（§8.10.5）、bridge 信封（§8.10.12）与 UI 插件 token（§8.23.21），随 KEK 轮换。

### 8.14 出站 HTTP

- 移植官方 `http` crate：唯一 reqwest 构建点（clippy 禁令保留）、连接池按 (provider, endpoint, TLS 配置) 复用、HTTP/2、代理、`UrlPolicy`（禁止访问私网/元数据地址，防 SSRF，用于用户可控的 URL，如图片 URL、组织私有 deployment 的自定义 base_url、MCP 上游、webhook；平台管理员可为特定全局 deployment 放行内网地址，如 ollama）。
- **与云 SDK 的边界（实现期回写，P1，D19）**：云 SDK 的**凭证获取**（aws-config 的 IMDS/STS/SSO、azure_identity、gcp_auth 的元数据服务器与令牌端点）可使用其内置 HTTP 栈，仅限这些 SDK 的固定平台端点；所有 secret、KMS、目录与业务调用一律经 `infra-http` 与 `UrlPolicy`，不使用 vaultrs 与 AWS/GCP 服务 SDK（它们自建 HTTP 客户端）。连接池配置了出站代理时，`UrlPolicy` 只做 URL 与 IP 字面量检查，目标由代理解析。服务端凭证链不调用 CLI 凭证源（Azure `az`/`azd`、`gcloud`），GCP ADC 只取环境变量指向的文件与元数据服务器，其 `token_uri` 限 https 的 `*.googleapis.com`。
- **校验时机**：`UrlPolicy` 通过 resolver/connector 钩子在**每次建连**时校验解析出的 IP（写配置时的校验只是提前反馈），防止 DNS rebinding；默认禁止重定向；携带凭证的连接按 `(origin, credential)` 分池，不复用到其他 origin。`UrlPolicy` 是全部出站的唯一规则源，覆盖 provider、MCP 上游与其 OAuth 元数据端点（§8.10.20）、集成与告警 webhook、JWKS/SAML metadata（§8.21.2）、sandbox egress 的元数据地址禁止（§8.10.13）；唯一的私网例外是 §8.14.1 的 K8s Service endpoint 校验分支。
- **实现期回写（P3，计划 D23、E-T5-1、E-T5-2、E-T9-1 ⑦、E-T20-1、E-T26-3）** **[设计方决定，安全]**：
  - **组织与 team 级 deployment 的出站**：非全局 deployment 的 `Endpoint::Url`，在写入时的 `validate_base_url` 之外还会规范化主机（小写、去尾点）并拒绝字面量的回环、未指定、私有、链路本地、CGNAT 与云元数据地址（domain 只能检查字面量）；发出前经 P1 出站层的 `UrlPolicy::public_only`（`PolicyResolver` 解析后逐 IP 检查，`OutboundClient` 绑定源站并禁用重定向）。这类 deployment **不走出站代理**（连接池 key 为 `Egress::Direct`，不设 `.proxy()`）：经代理时网关预检之后代理会再次解析，存在 DNS 重绑定窗口，而 reqwest 经代理无法钉住 IP；配置了出站代理时启动记 WARN（组织流量不经代理）。只允许经代理出网的网络可设 `[http.egress] org_hostname_targets_behind_proxy = refuse`（默认关闭，需要已配置 `http.proxy`），此时配置了代理即拒绝带主机名目标的非全局 deployment。**通则**：一切租户可控的出站目标（P7 的 MCP 上游、P8 的组织级 webhook 与回调等）一律使用 `Egress::Direct`，不得经代理。上文"连接池配置了出站代理时由代理解析"的 P1 回写（D19）因此只适用于全局与系统流量。全局 deployment 由 platform_admin 配置，可指向内网（如自建模型服务）。
  - **超时的单一执行点**：provider 客户端不设 reqwest 总超时（§8.3 流式请求不设总时长上限），非流式总时长由 `total_non_stream` 在 `infra-providers-core` 的辅助函数中执行，ttft、idle 与请求预算同样由 core 的统一辅助函数执行，适配器不得自写；ttft 只被内容事件满足（`adr_029`）。
  - **`allow_private_cidrs` 的位置（E-T26-3）**：**唯一面向租户可控目标的私网例外仍是 §8.14.1 的 K8s Service endpoint 与逐 deployment 的 `allow_private_network`**（须由 platform_admin 对具体 deployment 放行，且只对全局 deployment 有意义）。`[http.egress] allow_private_cidrs`（网关级，只对全局 deployment 生效，例如局域网上的 Ollama）与 `[catalog] allow_private_cidrs`（只对目录刷新源生效）是**运维配置**，不是租户例外，默认空。两处都有禁止底线：加载时拒绝与 `169.254.0.0/16`（含 `100.100.100.200/32` 等元数据地址）、`224.0.0.0/4`、`0.0.0.0/8`、`fe80::/10`、`ff00::/8`、`fd00:ec2::254/128` 重叠的条目，回环与普通私网可放行（供测试与内网自建服务）。
  - **K8s pod IP 的"永不可达"底线（E-T20-1）**：统一为 `domain::net::is_never_reachable`：回环、`0.0.0.0/8` 与 `::`、**整段链路本地**（比 §8.14.1 原文只禁元数据与 loopback 更严）、非链路本地的元数据地址（`fd00:ec2::254`、`fd00:ec2::23`、`100.100.100.200`）、多播与广播；IPv6 的 `::/96`、NAT64（`64:ff9b::/96`、`64:ff9b:1::/48`）、SIIT 与 6to4（`2002::/16`）按内嵌 IPv4 判定，因此各种编码形式的 127.0.0.1、169.254.169.254 与 `0.1.2.3` 在 `allowed_cidrs = 0.0.0.0/0, ::/0` 时仍被拒绝。`check_pinned` 只保留 `allowed_cidrs` 与解析集合两项检查。hickory 解析器惰性创建（失败只影响 K8s deployment，`Connection`、`sent = false`，ERROR 日志，下次查询重试，不影响启动与 `catalog_sync`），用 `Ipv4AndIpv6` 且 `cache_size = 0`；`K8sNotGlobal` 是不可重试的配置类错误；`Call` 携带调用方 `session_id`（生成的 id 不参与），指标 `lgw_k8s_pods` 与 `lgw_k8s_dns_errors_total` 不在 P3 的指标集合（§8.9）内，没有发射点，登记给暴露 `/metrics` 的 P8 任务。
  - **回放与 live 同一代码路径（D23）**：所有原生适配器都尊重 deployment 的 `base_url` 覆盖（包括 Bedrock 的 runtime endpoint 与 Vertex 的 API endpoint），回放的 fixture 以 `Endpoint::Url` 指向 `ReplayUpstream` 的回环地址（platform_admin 放行的全局 deployment）。

#### 8.14.1 K8s Service endpoint（对等 `kubernetes_pod_discovery`）

**旧系统行为（已核实）**（`litellm/router_utils/kubernetes_pod_discovery.py`）
- 用途：对 Kubernetes（headless）Service 背后的多个 pod 做**客户端负载均衡**，每个请求把 `api_base` 中的 Service 主机名替换为一个 pod IP。
- 启用条件：`litellm_params.kubernetes_pod_discovery: true`，且 `api_base` 是 `http://` 加主机名。
  - https 会被跳过并告警（替换为 IP 会破坏 TLS 的 SNI 与主机名校验）；IP 字面量与非 http scheme 同样跳过（:252-290）。
- 发现：只用 DNS，`getaddrinfo(host, port, SOCK_STREAM, AI_ADDRCONFIG)`，**不访问 k8s API**，不需要 k8s RBAC。
  - DNS 超时 2.0s；
  - EAI_NONAME 与 EAI_NODATA 视为"没有 pod"（权威结果）；其他错误保留旧 IP 集合；
  - 缓存键为 `(host, port)`，请求路径上惰性刷新：超过 `KUBERNETES_POD_DISCOVERY_REFRESH_INTERVAL_SECONDS`（默认 5s）即刷新，每个键只有一个刷新者；
  - 闲置超过 300s 的条目被驱逐。
- 选择（:427-474）：
  - 没有会话 id 时 round-robin（每个键一个共享游标，IP 集合变化时游标取模保留）；
  - 有会话 id 时用 rendezvous hashing：每个 IP 的分数为 `blake2b(session_id + "\0" + ip, digest_size=8)`，降序排列，取 `ranked[retry_count % n]`，即 session_affinity（重试时为 session_affinity_retry）；
  - 会话 id 来源：调用方会话 id 的 metadata key → `litellm_session_id` → `metadata.session_id`，**生成的会话 id 不参与**。
- 输出：复制一份 deployment，改写 api_base，元数据中带 `kubernetes_pod_routing{service_host, pod_ip, pod_count, selection}`。该类 deployment 不使用缓存的 HTTP client。
- 设置了 HTTP(S)_PROXY，且 NO_PROXY 豁免了 Service 主机却没有豁免 pod IP 时，保留主机名并告警（:520-540）。
- 路由：`GET /model/{model_id}/kubernetes_pods`（`P/management_endpoints/model_management_endpoints.py:1528-1599`）。仅 admin 或 view-only admin，执行一次新的 DNS 查询，返回 `{model_id, service_host, port, pod_ips, pod_count, error}`；模型不存在返回 404，未启用或不是 http 主机名返回 400。
- SSRF：旧代码中没有任何 URL 策略或 SSRF 检查涉及该功能，替换后的 pod IP（通常是私网地址）不会被再次校验。

**新设计** **[设计方决定]**
- **endpoint 类型**：deployment 的 endpoint 改为带类型的值对象 `Endpoint`：`Url { base_url }`（默认）或 `K8sService { scheme: http|https, service_host, port, path_prefix, selection: round_robin|session_affinity, refresh_secs (默认 5), idle_evict_secs (默认 300), dns_timeout_ms (默认 2000), allowed_cidrs: Vec<IpNet> }`。
  - `selection = session_affinity` 时有会话 id 用亲和，没有时退化为 round_robin（对等旧系统按请求决定的行为）。
- **权限**：只有 `platform_admin` 可以创建或修改 `K8sService` endpoint，且只能用于**全局** deployment。组织通过 grant 使用，不能查看或修改 endpoint（§6.3）。组织私有 deployment 禁止使用该类型（返回 422）。
- **解析与选择**（`infra-http::k8s_discovery`）：
  - DNS 解析用 `hickory-resolver`（异步，超时可配）。结果的排序、去重、错误语义（NXDOMAIN/NODATA 为空集合，其他错误保留旧集合）、惰性刷新加单刷新者、闲置驱逐，全部对等。
  - round-robin 游标在实例内部，按 `(deployment_id)` 存放（对等：旧系统同样是每进程一份）。
  - session affinity 的算法逐字对等：`blake2b`（8 字节摘要），输入为 `session_id || 0x00 || ip_string`，按 u64 大端降序排列，取 `ranked[attempt_index % n]`。会话 id 的来源与"不使用生成的 id"规则对等。
  - **不改写 URL**：与旧系统不同，新系统保留 Service 主机名作为 URL 的 authority、Host 头与 TLS SNI，由自定义 connector 把连接**定向到选中的 pod IP**（请求扩展 `PinnedAddr`）。因此 **https 也能支持**：证书按 Service 主机名校验。这是能力增强；http 行为保持对等。
  - **连接池**：hyper 的连接池按 authority 复用，而同一主机名下有多个 pod，所以按 `(deployment_id, pod_ip)` 分池（对等旧系统"绕过缓存 client"的目的：保证请求真正落到选中的 pod）。pod 从集合中消失时，对应的池在下次刷新时关闭。
  - **代理**：`K8sService` 连接总是直连，不经 HTTP(S)_PROXY（集群内流量），因此不存在旧系统的 NO_PROXY 告警场景。
  - 重试：§8.3 的重试使用 `attempt_index` 作为 `retry_count`（对等 session_affinity_retry）。cooldown 与熔断按 deployment 维度（不按 pod）计，对等旧系统。
- **UrlPolicy 豁免设计**：
  - `UrlPolicy` 默认禁止私网地址。`K8sService` endpoint 的连接走专门的校验分支：
    1. 目标 IP 必须属于该 endpoint 的 `allowed_cidrs`（platform_admin 配置，例如集群的 pod CIDR；**不能为空**，配置时校验）；
    2. 目标 IP 必须属于本次 DNS 解析出的集合（防止伪造的 `PinnedAddr`）；
    3. 无论如何都禁止访问元数据地址（169.254.169.254、fd00:ec2::254 等）与 loopback（**实现期回写 P3，E-T20-1 ③**：底线更严，整段链路本地、多播、`0.0.0.0/8` 一并禁止，见 §8.14）。
  - 校验在 connector 建连时执行（与 §8.14 相同的时机），因此 DNS rebinding 无效。
  - 豁免只作用于该 endpoint 的连接，凭证仍按 §6.3 的 origin 绑定：`allowed_origins` 记录 `scheme://service_host:port`，与 pod IP 无关。
- **管理 API**：
  - `GET /admin/v1/deployments/{id}/k8s-pods`：platform_admin 或 platform_viewer，执行一次新的 DNS 查询，返回 `{deployment_id, service_host, port, pod_ips, pod_count, selection, error}`。404、400 的语义对等（未启用时返回 400 `not_k8s_service`）。console 每 10s 轮询该接口（对等旧 `KubernetesPodsCard.tsx:57-62`），接口按 platform_viewer 限流（P0-R R1-c 已核实用途：headless Service 背后 pod 的客户端负载均衡）。
- **可观测性**：UsageEvent 的 `routing_decision` 中记录 `k8s{service_host, pod_ip, pod_count, selection}`（对等 metadata 的 `kubernetes_pod_routing`）；指标 `lgw_k8s_pods{deployment}` 与 `lgw_k8s_dns_errors_total`。

### 8.15 Responses 状态存储 **[决定，网关自存]**

所有 provider 都以 `store=false` 调上游，由网关维护 Responses 资源。每次请求，包括缓存命中，都生成新的 `resp_` + ULID，响应封装使用本次请求的 metadata、store 和 created_at，不复用缓存中的 ID 或时间戳

`store=true` 时保存 `{id, team_id, owner_user_id, key_id, model_group_id, origin_deployment_id, previous_response_id, input_snapshot, output_items, response_envelope, usage, created_at, expires_at}`。input_snapshot 是本次实际使用的完整历史快照，续接只读取父响应的 snapshot 加其 output 和本次 input，不再遍历并重复拼接祖先。response_envelope 保留 status、error、incomplete_details 及允许交付的部分 output，completed、failed、incomplete 都是可保存和读取的生成终态

**存储去重**：完整快照会让存储随对话轮数平方增长（100 轮约 5,050 份 item 拷贝，大块 tool 输出被反复复制）。因此 item 正文按内容 hash 存入 `response_items`（team 内去重，team 级 DEK 加密），`input_snapshot` 与 `output_items` 只保存 item hash 的有序列表。续接读取仍是一次查询（父响应的引用列表 + 批量取 item），存储按"每轮新增 item"线性增长，引用列表本身很小。item 回收采用 **mark-and-sweep**，不维护引用计数：清理任务找出不被任何未删除、未过期的 response 引用且 `created_at` 早于宽限期（默认 24h）的 item 再删除；新写入的 item 在宽限期内不会被回收，避免并发去重插入与清理交错时删掉刚被引用的 item。

**来源记录**：含加密 reasoning 或 provider 专有状态的 output item 记录 `origin_deployment_id` 及其连续性域，供 §8.3 的连续性域限制使用。

**数据保留控制**：team 可配置 `store_policy`：`honor`（尊重客户端，默认）、`force_false`（一律不保存正文，OpenAI SDK 默认 `store=true` 时也不保存）、或缩短保留期上限。depth 由父响应加一并检查上限，展开后的大小和 token 上限在准入前检查。instructions 按协议单独处理，不隐式继承父请求的顶层 instructions

previous_response_id、GET 和 DELETE 均做两层校验，同一 team，且调用方是创建者（同一 owner user；ServiceAccount 所有的 key 则要求同一 ServiceAccount，因此 key 轮换后仍可访问），team_admin 及以上角色可访问本团队全部资源。不满足、跨 team、已删除、过期或 store=false 的 ID 一律返回 404，不泄漏存在性。参考路径为 `litellm/proxy/hooks/responses_id_security.py:175-210`，实现尚待 CodeGraph 索引可用后核验。GET 返回已保存生成终态的完整协议封装，包括 failed/incomplete 的原因与部分 output。只有 completed 可作为 previous_response_id，其他生成终态在授权检查后返回 400 `previous_response_not_completed`，不把读取权限等同于续接资格。尚在生成且 `store=true` 的资源通过 operation.response_id 及同样的 team/创建者校验识别，返回明确的未完成错误；`store=false` 的 ID 无论是否在生成中一律 404。续接准入时锁定父资源并检查状态，以该次检查为删除并发的先后边界，DELETE 成功后不得开始新的引用，已通过检查的请求可完成

非流式响应与流式最终成功事件必须等待响应资源及最终 operation 结算的同一 PG 事务提交。已得到可信终态及用量的 incomplete/failed 同样在结算事务中保存资源。费用仍 uncertain 时可单独持久化已确认的 Response 终态，不能因此释放预算或将 operation 标为 settled，后续结算复用同一 response_id。输出插件拒绝的内容不得进入可读取的正文。流式 response.created 只表示 ID 已分配，不能承诺完整内容已经可取。store=false 时不保存正文资源，仍保存必要计费事实，GET/DELETE/续接不可用。GET 不暴露数据库内部字段

DELETE 对 completed/failed/incomplete 均执行软删除并立即禁止读取与后续引用。保留期默认 30 天，可按 team 配置，所有读取都检查 expires_at，不能仅等待后台清理。后台分批清理这三个生成终态中已删除或过期的资源，回收 item 引用，不删除账本或释放 uncertain 预占。账务恢复不得重建已经保存过的 Response 正文，资源是否已保存记录在 operation 中并保留至幂等墓碑，避免迟到结算复活被删除或过期的资源。responses 表不分区。incomplete 可以由输出上限触发并带部分输出，参见 [OpenAI reasoning 文档](https://developers.openai.com/api/docs/guides/reasoning)，核对日期为 2026-10-31

provider 的 opaque item 和 reasoning 状态不能假定跨 provider 可移植。适配器保存续接所需的自包含状态，对不支持的桥接或 fallback 在调用前明确拒绝，不静默丢弃。Responses 缓存仅允许无此类状态、无工具副作用的文本输出，命中重建资源后再持久化。background 模式、`cancel`、`input_items`、WebSocket `/v1/responses` 与 compact 的设计见 §8.18.4（background 资源在生成期间物化为 `queued`/`in_progress` 行，事件存 `response_events`）；`conversation` 参数见 §8.18.4.6

Codex 的典型用法是客户端 `store=false` 并自己携带包含 `encrypted_content` 的完整 input（不依赖网关存储）。这类请求同样按 §8.3 的连续性域路由：网关在返回给客户端的加密 item 中写入来源信息，转发上游前还原为原始密文，下一次请求据此限制候选集，无需查库。

**来源编码必须防伪造**：官方 `inference-responses/src/ids.rs` 的编码是普通 base64，没有完整性保护，客户端可以伪造 deployment id，把请求钉到未授权的 deployment，或探测其他组织私有 deployment 的 id。新设计的包裹格式为 AEAD（AES-256-GCM，密钥由 KEK 派生的专用子密钥），明文为 `{continuity_domain, team_id, issued_at}`，附加数据绑定 team_id。规则：
- 解密失败、team 不匹配或格式错误时按"无来源信息"处理并告警，不报错；
- 连续性域只在当前请求**已授权**的候选集内生效，不能扩大可用 deployment；
- 编码中不出现 deployment id 或 credential id 的明文。

**实现期回写（P3，计划 D38、P-5、E-T17-1，正式记录见 `adr_030`）** **[设计方决定]**：密钥就是 §8.13 已定义的 `KeyRing::derive_subkey(kek, SubkeyPurpose::SourceEncoding)`（`info = litellm-subkey-v1|source_encoding`），不新增派生；解密依次尝试已加载的全部 KEK（轮换期间）；实现为 `ports::continuity::ProvenanceSealer`，`infra-secrets` 提供。包裹格式为 `lcp1:<base64url(sealed)>:<原 opaque>`，其中 `sealed = ver ‖ kek_id_len ‖ kek_id ‖ nonce ‖ ct ‖ tag`，KEK id 是运维标签，可明文；附加数据绑定 team id 与头部（`ver`、`kek_id_len`、`kek_id`）；明文为 `Provenance { domain, team, issued_at_ms }`，全程 `Zeroizing`；原 opaque 值不封装，只要求转发上游前还原。带 `lcp1:` 前缀但验证失败时按"无来源"原值转发，记 WARN（只记固定原因码，不输出客户端可控内容，每原因码限速）并计数 `litellm_continuity_provenance_invalid_total`，无前缀不告警；封装失败退回裸 opaque 并记 ERROR。活动 KEK id 超过 255 字节在构造期被拒绝。

### 8.16 后台任务与选主

所有需要单实例执行的周期任务由统一的 `JobScheduler` 管理。选主使用 PG advisory lock，**必须**在 `postgres.listen_url` 直连上获取（PgBouncer transaction 模式下会话级 advisory lock 不可用）；持锁实例断线即自动释放，其他实例接管。每个任务记录最近成功时间与失败次数（§8.9）。

**实现期回写（P1，D21 修订与 Task 18 裁定，正式记录见 `adr_014`）**：每个任务一把会话级 advisory lock，key 为 `sha256("litellm-job:" + name)` 前 8 字节按大端解释的 `i64`；同一实例的全部任务锁在一条直连会话上，该会话的 `application_name = litellm_jobs_<instance ulid 小写>`，**每实例唯一**（共用同一个名字时，按名终止连接会误杀其他实例的锁连接）。当选事务带 `lock_timeout`（等于选举间隔），避免被另一持有者的围栏事务无限期阻塞选举与关停；当选事务同时返回该任务的 `last_started_at`，使 `Every(d)` 任务的周期跨 leader 保持，发布与故障切换不会让每日、每小时任务立即重跑。分区预创建与清理随首个分区表 `spend_events` 移到 P2（D22）。

**Fencing**：advisory lock 在直连会话上，而任务的业务事务走 pooler 连接，锁连接断开后旧 leader 可能仍在执行。因此每次当选时在 `job_runs` 中递增该任务的 `leader_epoch`，任务的每个业务事务都以 `WHERE leader_epoch = $mine` 条件校验（或在事务开头 `SELECT … FOR SHARE` 校验），epoch 不匹配即中止，杜绝新旧 leader 双写（分区 DROP、目录激活、rewrap、key 生命周期等）。

| 任务 | 周期 | 说明 |
|---|---|---|
| 分区预创建 | 每日 | `spend_events` 提前创建未来 3 个月分区；`event_log`、`event_payloads`、`request_logs`、`request_log_bodies` 提前创建未来 7 天的日分区；`request_rollups`、`tool_call_rollups`、`guardrail_rollups`、`guardrail_results`、`deployment_health_checks` 提前创建未来 3 个月的月分区；各表另建 DEFAULT 分区兜底，DEFAULT 分区中出现数据即告警 |
| 分区清理 | 每日 | 按保留期 DETACH + DROP `spend_events` 过期分区（未决 operation 与 async_pending 引用的分区跳过）；可选 `spend_events_max_bytes` 大小上限，超出时按月删除最旧分区，粒度为分区 |
| 日志分区清理 | 每日 | `request_logs`（默认 30 天）、`request_log_bodies`（平台上限）、日志 rollup（默认 400 天）、健康检查（默认 90 天）按保留期 DETACH + DROP（§8.26） |
| 组织级短保留 | 每小时 | 保留期短于平台默认值的组织按 `(org_id, started_at)` 分批删除请求日志；正文按 team 的 `body_retention_days` 删除（§8.26.4） |
| 请求日志擦除 | 按需 | `request-logs/erasure` 的分批执行（§8.26.5） |
| billing 恢复 | 每分钟 | 处理过期租约的 operation（§8.7），多实例 `SKIP LOCKED`。**实现期回写（P2，计划 D8）**：不经 JobScheduler 选主，是每个 data-plane/all 实例的本地循环（见本节末段与 §8.7），以 `SKIP LOCKED` 与 generation CAS 保证互斥 |
| outbox 排序器 `outbox_sequencer` | 持续，**选主** | 把 `event_outbox` 搬入有序的 `event_log` 并分配稠密 seq（§8.19.3）；leader 切换期间事件只在 outbox 堆积，不丢失 |
| 集成投递 `integration_delivery` | 持续，不选主 | 每个目的地由一个实例按租约持有，按游标投递（§8.19.3） |
| `event_log` 保留 | 每日 | 分区在所有 active 游标越过且超过保留期后 DROP；落后的目的地标为 `stalled` 并在 `integration_gaps` 记录跳过区间；`event_payloads` 按 §8.19.8 保留期清理 |
| 告警检测器 `alert_detector` | 15s–1h（按检测器） | 慢请求、挂起、宕机、区域宕机、日报、周报、月报、用户 spend 阈值与异常、fallback 日报、模型弃用、spend 捕获率等（§8.22.1、§8.22.2） |
| Responses 清理 | 每小时 | 分批删除过期与已删除的资源，回收无引用的 `response_items`；删除已终态资源残留的 `response_events` |
| 异步作业轮询 `async_job_poll` | 持续，不选主 | 多实例 `SKIP LOCKED` 领取到期作业，`poll_generation` 围栏，终态时 finalize 并结算（§8.18.6.3） |
| 托管资源补偿 `managed_resource_reconcile` | 每 5 分钟，不选主 | `creating` 超时转 `deleting`、残余绑定删除重试、`orphaned` 处理、到期资源删除（§8.18.7.2） |
| 存储计量 `storage_meter` | 每日 | 对 active 托管资源按 UTC 日 `accrue`（§8.18.7.5） |
| PTU 固定成本分摊 | 每日 00:15 UTC | 对配置 PTU 的 deployment 按活跃小时 `accrue` 一笔（`ProvisionedSeconds`，basis `ContractEstimated`，`origin = system`），归属 deployment owner 的 system team，以 `(deployment, day)` 幂等（附录 A.3.10 #8） |
| key 生命周期 | 每分钟 | 宽限期到期、到期失效、周期自动轮换；会话级临时 key 到期吊销 |
| 目录刷新 | 可配（默认关闭） | §8.8 |
| Anthropic beta header 目录刷新 | 按配置的 interval_hours | §8.23.19 |
| 补价重算 `price_backfill` | 每 10 分钟，`admin_only` 选主（P3，D37） | 覆盖价补充后对保留期内 `price_missing` 的事件生成 `spend_adjustment`（§8.4.2.3），以 `(adjusts_event_id, overrides_revision)` 幂等，覆盖价写入的管理 API 在 P10 |
| 模型发现 `model_discovery` | 每小时（P3） | 通配 group 的上游模型列表，按凭证去重，写 `discovered_models`（§8.4.2.4），新模型出现时同事务 bump 所属作用域的配置 revision |
| provider OAuth 令牌刷新 | 按令牌过期时间 | `oauth_device` 等凭证类型的 access token 刷新（§7.3.5）。**实现期回写（P5 Task 16，E-P5T16-3）**：作业名 `oauth_refresh`，`Schedule::Every(60s)`，`admin_only`，选主，只刷新 `oauth_device` 凭证（其余令牌类凭证在进程内 `TokenCache` 续期，§7.3.5）；每个凭证在没有已存令牌或剩余不足 300 秒时刷新，轮换与围栏顺序见 §7.3.5 |
| KEK rewrap | 按需 | §8.13 |
| spend 导出 | 按需 | §8.11 |
| FinOps 导出 | 按集成配置 | 每个启用的 FinOps 集成一个任务实例，按 `job_runs` 高水位推进，`export_runs` 保证补跑幂等（§8.19.1） |
| 幂等记录清理 | 每小时 | `idempotency_keys` 过期行；billing 墓碑按 §8.7 规则保留 |
| 主动探活 `active_probe` | 按 group 配置（P3，`probe_interval_s`，下限 30 s） | §8.3；**[实现期回写 E-T32-1]** 探活 operation 由 `ActiveProbe` 直连 `BillingRepo`（不经 `AdmissionService`），`origin = system`，空预算作用域，归属 `SystemTeamRepo` 取得的 deployment owner 的系统团队（`platform-system` 或 `org-system`，后者用租户凭证、计入组织 spend、无租户预算约束，D36）；发送前失败按 §8.7.1 为 `ProvenZero`，发送后失败以 `PartialEvidence` 估算结算（E-T32-2）；可选的全量健康检查结果写 `deployment_health_checks`（§8.26.6） |
| MCP 健康检查 | 默认 5 分钟 | 结果写 `mcp_server_health`（§8.10.15） |
| MCP 上游发现重试 | 每分钟，指数退避 | 重试失败的上游 OAuth 元数据发现（附录 A.3.10） |
| OAuth 记录清理 | 每小时 | 过期的授权服务器 grant、30 天未使用的 `oauth_clients`、MCP 上游 DCR client 与 draft（§8.10.12、§8.10.15） |
| billing 归档 | 每日 | 超过围栏期限的 operation 移入 `billing_operations_archive`（§8.7.1） |
| 导出产物清理 | 每日 | 删除 7 天前的 `spend_export_chunks`；telemetry 报告、autorouter baseline、smart router rollup 的保留期清理 |
| 延迟 crypto-shred | 每小时 | 已删除且责任结清的组织/team 的 DEK 与凭证（§6.1），前提是托管资源已全部 `deleted` 或 `orphaned`（§8.18.6.7） |
| 实例心跳清理 | 每分钟 | 移除过期的 `instance_heartbeats` |
| 外部配置同步 | 按配置 | prompt 外部源（GitLab、Bitbucket，§8.23.1）与 OpenAPI 规格刷新（§8.10.14）；MCP server 与 search tools 属于配置快照，不需要重载任务 |
| 授权时钟 `license_clock_tick` | 每 5 分钟 | 推进 `license_clock.high_water_at`（§8.17.7）。**实现期回写（P6，D35）**：`admin_only = false`，所有 role 的实例都参与选主 |
| 授权状态记录 `license_state_record` | 每 60 秒，选主 | **实现期回写（P6，D6、E-T12-1、E-T14-1）**：比较内存评估与 `license_state` 行，状态变化时在以 `fence` 开头的事务中写 `license_state`、`audit_log`（`license.state_changed`）与 `license` outbox 事件；每日告警（`license_expiring`、`license_grace`、`license_over_limit`，进入 `lapsed` 时一次 `license_lapsed`）按 `dedup_key = <type>:<UTC 日期>` 写入，日期取 `t_eval` 的日期。比较基准 `from` 取自评估所用的同一份 `LicenseInputs` 快照，记录时只在库中状态等于 `from` 才写入，否则什么都不写（`Stale`）。`admin_only = false` |
| 授权计数对账 `license_usage_reconcile` | 每日 00:30 UTC | 重新计数并修正 `license_usage`（§8.17.9），随后清除已回到上限以内的 `over_limit_since`（无有效授权时跳过）。**实现期回写（P6，E-T14-1）**：`admin_only = true`（DB 管理类工作，与 D35 原写的"全部 false"相比唯一的例外） |
| 域名认领验证 `domain_claim_verify` | 每 10 分钟 | 组织 email 域名的 DNS TXT 挑战验证（§8.21.5）。**实现期回写（P6，D35）**：`admin_only = false` |
| spend 捕获率核对 | 每日 01:15 UTC | 对比 `spend_rollups` 与 provider 账单 API，写 `spend_capture_checks`（附录 A.3.10 #22） |
| router profile embedding 计算 | 按需 | profile 写入后计算路由表 embedding（§8.24.2） |
| harness 会话回收 | 每 5 分钟 | 过期会话的卷删除与失联会话结算（§8.23.6） |
| shadow eval 收尾 | 每小时 | 到期任务标记结束，清理 Redis 中暂存的正文（§8.24.7） |

除"不选主"或标注多实例领取的任务外，以上任务都经 `JobScheduler` 选主并带 `leader_epoch` 围栏。以下是**每实例本地循环**，不进 JobScheduler，但在 §8.9 中上报最近成功时间：授权评估 `license_evaluate`（每 60s，§8.17.10；迁移的写库动作由选主任务 `license_state_record` 执行一次，**实现期回写，P6，D6**）、上游模型信息刷新（每 300s，最近成功时间经 `ports::telemetry::LoopMetrics` 上报为 `litellm_background_loop_last_success_timestamp_seconds{loop}` 与失败计数 `litellm_background_loop_failures_total{loop}`（**实现期回写 P5 Task 16，E-P5T16-5**，`LoopName` 目前只有 `model_info_refresh`，其余每实例循环接入时在同一枚举加名），只作用于声明 `remote_model_info` 的 compat deployment，结果在实例内缓存；**实现期回写 P3，D35**：15 个样板 provider 没有声明者，推迟到 P5，不建无消费方的循环；**实现期回写 P5 Task 11，E-P5T11-1**：循环已实现为 `app::jobs::ModelInfoRefresh::run`，只作用于 spec 声明 `[model_listing] remote_model_info = true`（要求 `kind = openai_models`）的 deployment，经 deployment 自己的凭证与适配器的出站传输（`UrlPolicy` 与 org 私有地址规则同对话路径），列表按 discovery 的同一套清洗后存入实例内 `ModelInfoCache`，不写库；刷新失败保留上一次结果并记 WARN，deployment 不再启用或不再可用时条目被丢弃；开关为引导配置 `[providers] model_info_refresh`（默认 true，仅 all 与 data-plane 角色运行）；§8.9 的最近成功时间上报未实现，已登记）、请求日志写入器与 rollup 刷写（§8.26.3）、adaptive router 刷写（§8.24.4）、shadow eval funnel 刷写（§8.24.7）、telemetry 窗口（§8.23.12）、实例心跳（每 15s）、K8s DNS 刷新（惰性，§8.14.1）。旧系统 22 个定时任务与其他循环到本表的逐项映射见附录 A.3.10。

**实现期回写（P2，计划 D8、D23、D27、D28、D30、R3、E-T12-1、E-T22-1，re-review #2）** **[设计方决定]**：
- **billing 恢复是每实例本地循环**（每 60 s，`FOR UPDATE SKIP LOCKED LIMIT 100`，§8.7），加入上一段的每实例本地循环清单；其余 P2 任务经 JobScheduler 选主。任务的 role 归属只由任务自身的 `admin_only` 决定：server 在所有 role 上注册全部任务，调度器过滤；分区预创建与清理、billing 归档、幂等记录清理、key 生命周期、PTU 固定成本分摊均为 `admin_only`。任务经 port 调用业务事务，围栏（`leader_epoch`）在 infra 内（R3）。
- **分区预创建与清理（D23、E-T12-1）**：`spend_events`（按 `event_at` 月）与 `billing_operations_archive`（按 `request_month` 月）各提前 3 个月预创建；清理 `cutoff = least(now − spend_events.retention（默认 13 个月）, 最早未终态 operation 的 event_at 所在月初)`，经 `litellm_drop_partitions_before` DETACH + DROP；可选 `spend_events_max_bytes` 在同一任务内从最旧分区起删除直到不超出，删除边界 = `min(当月, 最早未决 operation 所在月)` 再扣除跨月余量，永不删除当月与未决月份（字面"不越过 cutoff"会让容量上限成为空操作）。DEFAULT 分区有行即 ERROR 日志 `partition_default_has_rows` 并发 `ops` 告警事件（按日去重）。DDL 只在 `schema.sql` 的 PL/pgSQL 分区函数中生成。分区维护事务的 `lock_timeout` 为 `billing.partition_lock_timeout`（默认 500 ms，E-T23-2）；billing 归档以 `FOR UPDATE SKIP LOCKED` 领取行，不等待行锁，不设 `lock_timeout`。启动时在 `postgres` 步骤内、接受流量前同步执行一次无围栏的预创建（§8.12）。
- **配置来源（E-T23-2）**：`billing.accrual_lookback_days` 单值同时决定账本 `accrue` 的锚点窗口与 PTU 任务的回溯；PTU 任务以派生的归档 `older_than` 校验回溯不越过归档围栏（`app::jobs::check_lookback`）；key 生命周期每批的 key 数为 `NonZeroU32`（server 常量 500）。
- **billing 归档**：候选规则与"重放 request id 时间下限"不变量见 §8.7.1。
- **key 生命周期（D27）**：每分钟；rotating 且 `grace_until ≤ now` → expired；`expires_at ≤ now` 的 active/blocked → expired；pending_claim 且 `claim_expires_at ≤ now` → expired（前任 key 不变）；`next_rotation_at ≤ now` 且无有效 pending → 建 pending_claim（每前任最多一条，部分唯一索引保证，任务重试不重复）。时间取 `Clock`，每个事务以围栏开头；到期扫描分页进行，被跳过的 key 记录日志且不得永久阻塞其余 key。
- **PTU 固定成本分摊（D30、E-T22-1）**：调度为 `Schedule::DailyAt(00:15 UTC)`（新选出的 leader 取 `last_started` 之后的首个定点，不随启动漂移）。为上一 UTC 日结算：对 `ptu_count` 与 `cost_per_ptu_per_hour` 均非空、未删除的 deployment，活跃小时 = `ceil((日末 − max(日初, created_at)) ÷ 1 h)`（当前 `admin_state = enabled` 时；当前 disabled 记 0 并跳过，不追溯管理态历史），金额 = `ptu_count × cost_per_ptu_per_hour × hours`，`accrue` 一笔（`UsageDetail::Service`、`ProvisionedSeconds = hours × 3600`、资源 `(model_group, id)`、basis `ContractEstimated`、`origin = system`），归属 deployment owner 的 system team（§6.1）。期间锚点 = 被计提那一天的 UTC 起点（§8.2 的例外）；operation 的 `request_id` 由 `(deployment, day)` 确定性派生（`Ulid::from_parts(该日 00:00Z 的毫秒, derived_id("ptu", [deployment, day]) 的低 80 位)`，时间部分取该日，使归档按 request 月份分区正确）。失败的 deployment 日在后续运行中按有界回溯窗口重试（派生 `request_id` 保证幂等；回溯窗口必须小于归档的 `older_than`，§8.7.1）；失败发 `failed_tracking_spend` 事件，按"每原因每小时"去重并带最老年龄与 provider。分摊公式在 domain（`billing::ptu`）。统计族为 `EndpointFamily::Provisioned`（持久化名 `provisioned`，**[实现期回写 P3，D6、E-T24-1]**，取代 P2 沿用的 `Chat`：PTU 不是 chat 调用，计入 chat 会虚增 chat 用量；加法变更，无存量数据，库删除重建），按端点族的统计因此不再把 PTU 固定成本计入 chat。
- **幂等记录清理（D28）**：每小时删除 `idempotency_keys` 的过期行（随 key 用例交付）。

### 8.17 授权机制 **[决定：实现授权机制；细节为设计方决定]**

> 合规声明：`enterprise/` 与 `litellm/proxy/enterprise/` 只列出了文件名用来识别能力存在，未读取其代码内容。[ENT] 能力的行为依据公开文档、MIT 侧调用点与接口形态重新设计。引用路径以 `P/` 表示 `litellm/proxy/`，`L/` 表示 `litellm/`。

旧系统用一个全局布尔量 `premium_user` 控制商业能力，启动时由 `P/auth/litellm_license.py:100`（`is_premium`）计算。它有两种来源：RSA-PSS 离线签名（`verify_license_without_api_request`，`:176-217`）或回连 `https://license.litellm.ai`（`_verify`，`:60`）。散落的检查点约 288 处，分布在 41 个文件中（不含 `enterprise/`），另有 `require_enterprise_license`/`premium_user_check`（`P/utils.py:9443-9465`）、`_license_check.is_over_limit`、直接读取 `LITELLM_LICENSE` 环境变量等变体。新系统保留"商业能力受控"这一产品事实，但在以下几点与旧系统明确不同：

1. **只做离线校验**，不回连任何服务，也不实现旧 `P/enterprise_billing/billing_metrics.py` 的 mTLS OTLP 计量回传；
2. **所有检查统一到 `FeatureId` 注册表**，判定是纯函数，不再有散落的布尔量；
3. **一组冻结的核心能力永不受控**（§8.17.2）。旧系统中有一部分核心能力受控，新系统不再控制它们，逐项理由见下；
4. 受控能力失去授权后的行为按特性分别规定（§8.17.5），不再统一采用"启动报错"或"静默跳过"。

#### 8.17.1 不变量

| 编号 | 不变量 |
|---|---|
| L-1 | 授权状态的任何变化（缺失、过期、吊销、超限、签名无效、时钟回拨）都不能让核心能力不可用，也不能阻止进程启动或 ready |
| L-2 | 授权失效不删除、不篡改任何数据，也不吊销 key、不移除成员 |
| L-3 | 安全控制类受控能力在授权失效时不得 fail-open，即不能退化为"控制不再生效而请求照常放行" |
| L-4 | 管理员始终可以禁用、删除或收窄受控配置，这类写入不做授权检查 |
| L-5 | 所有实例使用同一时间源、同一份授权数据与吊销列表，得出相同的判定。实例间差异只来自不超过 60s 的评估周期 |
| L-6 | 发布镜像中只有验签公钥，不包含签发私钥、签发工具和测试公钥 |

#### 8.17.2 冻结的核心清单（永不受控）**[设计方决定]**

本节清单是冻结的：加入 `FeatureId` 注册表必须经过设计评审，**从本清单中移出能力是不兼容变更，不允许**。依据是审阅结论：控制这些能力会导致系统无法运行（brick），或者授权失效时出现安全退化。

| 核心能力 | 旧系统是否受控（证据） | 不受控的理由 |
|---|---|---|
| KEK、信封加密、全部 secret 后端（env、AWS SM、AWS KMS v2、GCP SM、Azure KV、Vault、CyberArk） | 受控：`L/secret_managers/hashicorp_secret_manager.py:121`、`google_secret_manager.py:34`、`cyberark_secret_manager.py:61`、`aws_secret_manager.py:67` | KEK 与凭证解密在推理和启动的关键路径上（§8.13、§8.12 启动顺序）。授权失效时，如果 secret 后端停用，所有凭证都解不开，系统整体无法运行；如果退回明文 env，则是安全退化。两种结果都违反 L-1 和 L-3 |
| 审计日志（写入与查询） | 受控：`P/management_helpers/audit_logs.py:41,286,317`（未授权时**不写**审计） | 未授权时停止审计等于在授权状态出问题的时段丢失证据，而授权相关事件本身也必须写审计（§8.17.12）。审计是合规底线 |
| 基础 OIDC SSO（平台级 Google、Microsoft、通用 OIDC，含 JIT 与组到角色映射） | 部分受控：未授权时 SSO 用户上限为 5（`P/management_endpoints/ui_sso.py:2934`、`L/repositories/user_repository.py:171-193` 中的 `>= 5`），`/sso/debug/login` 受控（`ui_sso.py:5134`） | 平台级 OIDC 是 console 的主要登录路径。如果授权失效后 SSO 用户被锁，管理员只能靠 break-glass 登录，相当于停摆。旧系统的 5 人上限会在授权失效时把新用户挡在门外，新系统不保留 |
| 组织（organizations）与组织内角色 | 受控：`P/management_endpoints/organization_endpoints.py:105`（整个 router 依赖 `_enterprise_license_required`） | 组织是 §6.1 租户模型的根，key、team、预算、私有资源都挂在组织下。控制组织等于控制整个租户模型 |
| team admin 角色、RBAC、key scopes | 受控：`P/management_endpoints/team_endpoints.py:3027,3032,4136`（分配 team admin） | RBAC 是安全边界。如果授权失效让 team_admin 不可分配，只能把权限上提给 org_admin，权限反而扩大 |
| 预算与限额：`LimitPolicy` 全部字段，包括 key、team 的 `resource_budgets`（旧 `model_max_budget`）、tag 预算、EndUser 预算 | 受控：`P/management_endpoints/common_utils.py:88`、`key_management_endpoints.py:8593`、`L/router_strategy/budget_limiter.py:980` | 预算是财务安全控制。授权失效时如果预算不再执行，就是 fail-open 的超支 |
| 告警及至少一个不受控渠道：Slack、MS Teams、通用 webhook、SMTP email | Slack/webhook 本身不受控；邮件定制受控：`L/integrations/SlackAlerting/slack_alerting.py:1236` | 授权到期、预算等告警必须能送达。只要存在一个不受控渠道，"授权失效"这条告警就不会因授权失效而发不出去 |
| 计费：spend 账本、spend report、key 的 `get_spend_routes` 权限、异步作业结算 | 受控：`P/spend_tracking/spend_management_endpoints.py:1526,1841`、`key_management_endpoints.py:5464` | 计费是推理的组成部分（§8.7）。查看自身 spend 是基本的财务透明度 |
| 推理全部端点，包括 fine-tuning、files、batches、managed files 与 managed vector stores 的 id 映射 | 受控：`P/fine_tuning_endpoints/endpoints.py:113,265,419,540`；`enterprise/…/hooks/managed_files.py`、`managed_vector_stores.py`（仅文件名） | 推理是核心。managed_resources 映射承担 §8.18 的归属与隔离校验，控制它等于放开跨 team 访问 |
| 请求、响应、文件大小上限 | 受控：`P/proxy_server.py:2858,21829`、`P/auth/auth_utils.py:1106,1171`、`P/common_utils/http_parsing_utils.py:550`（未授权时**不检查**） | 大小上限是防 DoS 的安全控制，旧系统未授权时不检查，属于 fail-open（违反 L-3） |
| 平台级 IP 白名单、可信代理与 XFF 解析 | 受控：`P/proxy_server.py:7210`、`P/auth/auth_utils.py:839` | 网络访问控制是基础安全设置。授权失效时如果放开，属于 fail-open；如果拒绝全部请求，则系统停摆 |
| key 轮换（regenerate、rotate、claim，含周期自动轮换 `pending_claim`） | 受控：`key_management_endpoints.py:6588`；公开文档把 Key Rotations（含定时轮换）列为 Enterprise | key 泄露后的轮换是安全应急动作；定时轮换是安全卫生，同属核心，不新增 FeatureId（P0-R 裁定，§8.17.4 有意差异）|
| key tags、带通配符的 allowed_models、模型 created_by 等元数据 | 受控：`key_management_endpoints.py:1679,5198`、`P/proxy_server.py:7645` | 这些是 §6.1/§6.3 领域模型的普通字段，没有单独的商业价值，控制它们只会让模型不一致 |
| 组织私有资源（旧 team 级模型） | 受控：`P/management_endpoints/model_management_endpoints.py:2572,2648` | 已拍板的"全局 + 组织私有资源"是租户模型的组成部分 |
| 本地管理员、密码登录、break-glass、登录限流、密码策略 | 不受控 | 认证的最后兜底 |
| oauth2-proxy 可信头认证、custom auth webhook | 不受控：`P/auth/user_api_key_auth.py:2307`（oauth2-proxy）、`P/proxy_server.py:7154`（`custom_auth` 加载）均无授权检查 | 按旧系统事实保持开源能力 |
| passthrough 端点认证 | 旧代码已改为不受控（`P/pass_through_endpoints/pass_through_endpoints.py:3752-3756` 注释说明"安全选项必须免费"） | 同一原则 |
| 授权状态查看（旧 `/health/license`） | `P/health_endpoints/_health_endpoints.py:1917` | 管理员必须能看到授权状态 |

#### 8.17.3 授权文件格式 **[设计方决定]**

授权文件是 UTF-8 JSON 信封，**签名覆盖 payload 的原始字节**，验签前不解析 payload，验签后才反序列化，所以不需要 JSON 规范化（JCS）：

```json
{
  "format": "litellm-rs-license/1",
  "key_id": "lic-2026-a",
  "payload": "<base64url(payload JSON 原始字节)>",
  "signature": "<base64url(Ed25519(\"litellm-rs-license/1\\0\" || payload 原始字节))>"
}
```

签名输入带 domain separation 前缀，与吊销列表的前缀（§8.17.8）不同，防止把一种文档的签名挪用到另一种文档。Payload 字段：

| 字段 | 说明 |
|---|---|
| `license_id` | ULID，全局唯一 |
| `licensee` | `{name, contact}`，只做展示 |
| `install_id` | 可选。若存在，必须等于本部署的 `deployment_identity.install_id`，即 bootstrap 时生成并存在 PG 中的 UUID。灾备恢复同一个 DB 时该值不变 |
| `issued_at`、`not_before`、`expires_at` | RFC 3339 UTC，要求 `not_before ≤ expires_at`，`expires_at - not_before ≤ 400 天` |
| `grace_days` | 过期宽限，默认 14，上限 30 |
| `features` | `FeatureId` 字符串数组，或 `["*"]` 表示全部（对应旧 `LICENSE_ALL_FEATURES`，`litellm_license.py:21`）。二进制不认识的 FeatureId 忽略并告警，以兼容更新的签发器 |
| `limits` | `{max_users, max_orgs, max_teams, max_idp_users}`，均可省略，省略即不限。二进制不认识的 limit 忽略并告警 |
| `min_srl_sequence` | 可选。要求本地吊销列表的 sequence 不低于该值，否则授权处于 `pending_srl` 状态（不生效）。这样导入新授权时也会强制更新吊销列表 |
| `crit` | 可选字符串数组，列出关键扩展字段。二进制不认识其中任一项时拒绝整个授权，用于今后增加必须被理解的语义 |

校验步骤：解析信封，要求 `format` 与期望用途一致，查找 `key_id`（编译进二进制的公钥集合，见 §8.17.11；未知、属于 `revoked_key_ids` 或用途不符即拒），用 `ed25519-dalek` 的 `verify_strict` 验签，拒绝非规范签名与小阶公钥。验签通过后才反序列化 payload，检查 `issued_at` 落在该 key 的签发窗口内，随后检查 `crit`、`install_id`，最后查吊销列表。任一步失败，该授权视为无效：写审计并告警，但系统不受影响（L-1）。

**实现期回写（P6 Task 3、10，D32、E-T3-1、E-T10-1，正式记录见 `adr_033`）**：① 签发窗口检查放在验签之后，与"验签前不解析 payload"一致，原设计"先查签名时间窗再验签"的两句之间有矛盾，以本顺序为准；窗口外签发但签名错误的信封得到 `BadSignature`，不泄露窗口信息。② 签发窗口是半开区间 `[from, until)`，不是 §8.17.11 原文的闭区间：窗口在 `until` 处关闭，与空窗口（`until ≤ from`）的拒绝规则一致，签发端以同一个验证器自检。③ 信封的 `format` 必须等于调用方期望的文档类型，`key_id` 所属 key 的 `purpose` 也必须等于它，授权密钥签 SRL 或 SRL 密钥签授权都得到 `WrongPurpose`，签名前缀不同则得到 `BadSignature`。④ 吊销生效条件为 `revoked_at ≤ t_eval`；payload 中不认识的字段忽略，`crit` 里不认识的项拒绝整个授权；已知额度的 `null` 视为不限，但签发端不得输出 `null` 额度。⑤ `issued_at` 相同的候选取较大的 `license_id`，选择按候选逐个判定，候选 id 取自已解析的签名内容，不用独立字段在映射表中查找，防止伪造的同 id 候选覆盖合法候选。

#### 8.17.4 FeatureId 注册表

`litellm-domain::license::FeatureId` 是受控能力的**唯一清单**。每个变体带有稳定的字符串 id、`unlicensed_behavior`、依赖的其他 FeatureId 以及作用域（平台、组织、team/key、请求）。判定是纯函数：

```rust
pub fn entitled(eval: &LicenseEvaluation, f: FeatureId) -> Entitlement; // Entitled | Unlicensed { behavior }
pub fn classify_write(f: FeatureId, before: Option<&GatedConfig>, after: Option<&GatedConfig>) -> WriteClass; // Create | Expand | Neutral | Narrow | Disable | Delete
```

app 层在用例入口统一调用这两个函数：管理写入走 `classify_write`，运行时走 `entitled`。handler 中不出现授权判断。运行时的 `LicenseEvaluation` 随配置快照发布（§8.12），并由定时任务每 60s 重算一次（§8.17.7），每次请求的检查只是一次位集查询。**实现期回写（P6 Task 13，D5）**：授权评估不进入 `Snapshot` 结构体。`LicenseEvaluator` 订阅 `SnapshotHandle::subscribe_invalidations()`，`All` 作用域失效时立即从 PG 重读，否则每 60 秒重算一次，启动后立即评估一次；评估结果经 `LicenseHandle`（`ArcSwap<LicenseEvaluation>`）发布，请求路径与管理面都读它。语义与"随配置快照发布"等价（同一 revision 驱动），并且不修改 P1 的快照加载器。评估失败保留上一次评估，只写 WARN（L-1）。`LicenseHandle::published()` 同时给出评估、读取评估所用的库中状态 `recorded_state`、用量与授权列表，状态记录任务以此构造 `from`（§8.17.10）。

##### A. `premium_user` 及其变体检查点 → 归类

下表逐处列出旧系统的**判定点**。纯参数透传点（例如 `premium_user=premium_user,`）归入其下游判定点，不单独列出。

| 来源（file:line） | 旧控制内容 | 新归类 |
|---|---|---|
| `P/auth/litellm_license.py:100-217`；`P/proxy_server.py:1568-1570,6556-6558,7268-7271`；`P/health_endpoints/_health_endpoints.py:1872-1944,1919`；`P/health_endpoints/deployment_warning_endpoints.py:228` | 授权加载、在线/离线校验、`/health/license`、到期告警 | 由本节机制替换；状态查看属于核心 |
| `P/utils.py:9443-9465`（`require_enterprise_license`/`premium_user_check`）；`L/types/proxy/common_proxy_errors.py:12` | 通用检查函数与错误文案 | 由 `entitled()` 与 403 `license_required` 替换 |
| `P/proxy_server.py:1145-1146`（feedback box）、`:1213,1221`（`DOCS_TITLE`/描述）、`:2234`（`DOCS_FILTERED`） | 文档与 UI 定制 | `ui_customization` |
| `P/proxy_server.py:2858,2884,21829`；`P/auth/auth_utils.py:1106,1171`；`P/common_utils/http_parsing_utils.py:514-552` | 请求、响应、转写文件大小上限 | **核心** |
| `P/proxy_server.py:7210`；`P/auth/auth_utils.py:839-841` | `allowed_ips`（全局） | **核心**（平台级）；组织级与 key 级为 `scoped_ip_allowlist` |
| `P/proxy_server.py:7265-7266`；`P/litellm_pre_call_utils.py:3929`；`P/_types.py` 中的 `enforced_params` 元数据字段 | enforced params | `enforced_params` |
| `P/proxy_server.py:7483-7484` | `worker_registry`（全局控制面） | `worker_registry` |
| `P/proxy_server.py:7645` | 模型 created/updated 元数据 | **核心** |
| `P/proxy_server.py:7289,7391,7893,11540`；`P/management_endpoints/model_management_endpoints.py:665,701`；`P/management_endpoints/auto_router_endpoints.py:285,291,476`；`P/management_helpers/auto_router_permissions.py:152,336`；`litellm_license.py:165-174`（`auto_router_capability_limit`） | auto router 每种能力的数量上限（未授权为 1）以及成员写入 | `auto_router` |
| `P/common_utils/callback_utils.py:214` | Llama Guard | `ent_guardrail.llama_guard` |
| `P/common_utils/callback_utils.py:229` | secret detection | `ent_guardrail.secret_detection` |
| `P/common_utils/callback_utils.py:245` | OpenAI moderation | `ent_guardrail.openai_moderation` |
| `P/common_utils/callback_utils.py:280` | Google text moderation | `ent_guardrail.google_text_moderation` |
| `P/common_utils/callback_utils.py:293` | LLM Guard | `ent_guardrail.llm_guard` |
| `P/common_utils/callback_utils.py:308` | blocked user list | **核心**（§6.1 `EndUser.blocked` 已是领域字段） |
| `P/common_utils/callback_utils.py:323` | banned keywords | `ent_guardrail.banned_keywords` |
| `P/guardrails/init_guardrails.py:145` | 透传给上面几行 | 同上 |
| `P/litellm_pre_call_utils.py:1384` | `x-litellm-disable-callbacks` 请求头 | `request_callback_override` |
| `P/litellm_pre_call_utils.py:3982` | key/team/project 元数据挂载 guardrail | `scoped_guardrails` |
| `P/litellm_pre_call_utils.py:4023,4029,4035` | key/team/project 挂载 policy | `scoped_policies` |
| `P/_types.py:4618-4629`（`LiteLLM_ManagementEndpoint_MetadataFields_Premium`），判定于 `key_management_endpoints.py:2769`、`common_utils.py:550,795` | `disable_global_guardrails` | `guardrail_opt_out` |
| 同上 | `guardrails` / `policies` | `scoped_guardrails` / `scoped_policies` |
| 同上 | `tags` | **核心** |
| 同上 | `team_member_key_duration` | `key_duration_policy` |
| 同上 | `prompts` | `scoped_prompts` |
| 同上 | `logging`（team/key 级 callback） | `scoped_callbacks`（与 §8.19"team 级 callback 为企业能力"一致） |
| 同上 | `secret_manager_settings`（team/key 级 secret 管理） | **不移植**：§8.13 禁止组织使用外部 secret 引用，平台级 secret 后端属于核心 |
| 同上 | `allowed_passthrough_routes` / `denied_passthrough_routes` | `passthrough_route_acl` |
| `P/spend_tracking/spend_management_endpoints.py:1526,1841` | `/spend/report` | **核心** |
| `P/auth/auth_utils.py:854`；`P/auth/route_checks.py:430` | key 的 `allowed_routes`、`admin_only_routes` | `key_route_acl` |
| `P/auth/auth_utils.py:891` | 额外公开路由 | `custom_public_routes` |
| `P/auth/oauth2_check.py:139`；`P/auth/user_api_key_auth.py:2296`；`P/mcp_server/auth/user_api_key_auth_mcp.py:310` | OAuth2 token introspection（API 与 MCP） | `oauth2_introspection` |
| `P/auth/user_api_key_auth.py:2316`；`P/mcp_server/auth/user_api_key_auth_mcp.py:313` | JWT 认证（API 与 MCP） | `jwt_auth` |
| `P/mcp_server/bridge_token_flow.py:520` | MCP bridge 中 JWT→virtual key | `jwt_key_mapping`（依赖 `jwt_auth`） |
| `P/mcp_server/idp_token_exchange.py:89` | MCP idp token exchange | `mcp_idp_token_exchange` |
| `P/fine_tuning_endpoints/endpoints.py:113,265,419,540` | fine-tuning 全部端点 | **核心** |
| `P/management_helpers/audit_logs.py:41,286,317` | 审计写入 | **核心** |
| `P/management_helpers/team_metadata_validation.py:112` | `custom_team_metadata_validate`（Python 钩子） | `team_metadata_validation_hook`（新系统中为 webhook） |
| `P/management_endpoints/common_utils.py:88`；`team_endpoints.py:1749,2525,4149` | team `model_max_budget` | **核心** |
| `key_management_endpoints.py:1679` | key tags | **核心** |
| `key_management_endpoints.py:5198` | 通配符模型上的 access group | **核心** |
| `key_management_endpoints.py:5464` | `get_spend_routes` 权限 | **核心** |
| `key_management_endpoints.py:6588` | regenerate key | **核心** |
| `key_management_endpoints.py:8593` | key `model_max_budget` | **核心** |
| `model_management_endpoints.py:2572,2648`（另有 `:1689,2177,2814,2823,2892,3102,3306`、`_health_endpoints.py:2705` 透传） | team 级模型 | **核心**（组织私有资源） |
| `organization_endpoints.py:105` | 组织 | **核心** |
| `team_endpoints.py:3027,3032,4136` | 分配 team admin | **核心** |
| `team_endpoints.py:1781`；`P/auth/litellm_license.py:146-156` | `max_teams` | limit `max_teams`（§8.17.9） |
| `P/management_endpoints/internal_user_endpoints.py:567`；`P/management_helpers/bulk_user_creation.py:795`；`litellm_license.py:133-144`；`L/repositories/user_repository.py:161`（`count_billable_users`） | `max_users` | limit `max_users` |
| `P/management_endpoints/ui_sso.py:2934,2941`；`L/repositories/user_repository.py:171-193` | 未授权时 SSO 用户上限为 5 | **核心**：平台级 OIDC 不设上限。SAML、组织级 IdP 等受控身份通道计入 `max_idp_users` |
| `P/management_endpoints/ui_sso.py:5134` | `/sso/debug/login` | **核心**（仅 platform_admin 可用的诊断功能） |
| `P/management_endpoints/scim/scim_v2.py:296`（router 依赖 `premium_user_check`） | SCIM v2 全部端点 | `scim` |
| `P/management_endpoints/scim/scim_v2.py:946-949` | SCIM 批量开户的席位检查 | limit `max_users` 与 `max_idp_users` 在 SCIM 写事务内硬执行 |
| `P/auth/login_utils.py:504-525`；`P/proxy_server.py:18713,18794,18866,19051,19162`；`ui_sso.py:4113` | UI token 中携带 `premium_user`，供前端决定是否显示 | 由 console 调用 `GET /admin/v1/license/entitlements` 替代 |
| `P/pass_through_endpoints/pass_through_endpoints.py:3725,3873` | 历史上 passthrough 认证受控，现已免费 | **核心** |
| `L/integrations/custom_guardrail.py:1432,1452` | 请求体中携带的动态 guardrail 参数 | `guardrail_dynamic_params` |
| `L/integrations/gcs_bucket/gcs_bucket.py:51,61` | GCS bucket 日志 | `callback.gcs_bucket` |
| `L/integrations/azure_storage/azure_storage.py:126,149,360` | Azure Blob 日志 | `callback.azure_blob` |
| `L/integrations/gcs_pubsub/pub_sub.py:53,116` | GCS Pub/Sub 日志 | `callback.gcs_pubsub` |
| `L/integrations/SlackAlerting/slack_alerting.py:1236,1293,1384`；`L/integrations/email_alerting.py:83` | 邮件 logo 与支持联系人定制 | `email_branding` |
| `L/secret_managers/*`（见 §8.17.2） | secret 后端 | **核心** |
| `L/router_strategy/budget_limiter.py:980` | tag 预算 | **核心** |
| `P/hooks/dynamic_rate_limiter.py:119`；`P/hooks/dynamic_rate_limiter_v3.py:134` | 按优先级预留 tpm/rpm | `priority_reservation` |
| `P/admin_mcp.py:185,197,213` | 托管的 admin MCP | `admin_mcp` |
| `P/enterprise_billing/billing_metrics.py:199-294` | 向厂商推送计量（mTLS OTLP） | **不实现**：离线授权，不回传 |

##### B. `enterprise/` 能力（仅按文件名识别）→ 归类

| `enterprise/litellm_enterprise/…`（文件名） | 能力 | 新归类 |
|---|---|---|
| `proxy/audit_logging_endpoints.py` | 审计查询接口 | **核心** |
| `proxy/enterprise_routes.py`、`proxy/proxy_server.py`、`proxy/utils.py`、`types/*` | 路由聚合与类型定义 | 不是独立能力 |
| `proxy/liteadmin.py`（路由 `GET/POST /liteadmin/slack/connect/{token}`） | 网关到外部 admin-agent worker（Slack 管理员聊天 agent）的桥接；独立进程，来源仓库 `litellm-admin-agent`（`Dockerfile:121-129`、`docker-compose.liteadmin.yml`），与 `admin_mcp`（包 `litellm-admin-mcp`，`pyproject.toml:254`，`/admin/mcp`）是两个不同的包。**[设计方决定]** | **不移植**，不新增 FeatureId。外部 agent 如需接入，使用 `admin_mcp` 或 `/admin/v1/*`，由其自身授权判定。console 内置的 Aria 助手是另一件事，见 §8.25.2 与表 C `console_admin_assistant` |
| `proxy/vector_stores/endpoints.py`、`proxy/hooks/managed_vector_stores.py`、`proxy/hooks/managed_files.py` | 托管向量库与托管文件 | **核心**（managed_resources，§8.18） |
| `proxy/common_utils/check_batch_cost.py`、`check_responses_cost.py`、`managed_object_attribution.py` | 异步作业计费与归属 | **核心**（§8.7、§8.18） |
| `proxy/auth/custom_sso_handler.py` | 自定义 SSO 处理器 | `custom_sso_webhook` |
| `proxy/auth/route_checks.py` | 企业路由检查 | `key_route_acl` |
| `proxy/auth/user_api_key_auth.py`（MIT 侧调用点为 `enterprise_custom_auth`，见 `P/auth/user_api_key_auth.py:2230`） | 对 `user_custom_auth` 的包装：返回 `UserAPIKeyAuth` 后标记 `authenticated_by_custom_auth` 并可执行后置检查（`P/auth/user_api_key_auth.py:192-198,2230-2245`）。公开文档称"自定义认证与 virtual key 并用需企业授权"（docs.litellm.ai `proxy/custom_auth`）。**[设计方决定]** | **核心**：并入 `custom_auth_webhook`（§8.21），不新增 FeatureId；旧系统"与 virtual key 并用需授权"的限制不沿用（见下方有意差异） |
| `proxy/ui_crud_endpoints/ui_settings_extensions.py`、`enterprise_ui/_enterprise_colors.json` | UI 设置与主题 | `ui_customization` |
| `proxy/management_endpoints/project_endpoints.py`、`project_model_quota.py` | 项目与项目模型配额 | `projects` |
| `proxy/management_endpoints/internal_user_endpoints.py`、`key_management_endpoints.py` | key 侧：`generate_key_fn` 中 `apply_enterprise_key_management_params` 对请求参数的改写（`key_management_endpoints.py:1573`），涉及字段均已在表 A 登记；user 侧：MIT 侧无调用点，授权判定仅 `max_users`（`internal_user_endpoints.py:567`）。**[设计方决定]** | **不新增 FeatureId**。key 参数按表 A 落到 `key_duration_policy`、`scoped_guardrails`、`scoped_policies`、`scoped_prompts`、`scoped_callbacks`；用户数量上限为 limit `max_users`；其余**核心**（含定时 key 轮换，§8.17.2） |
| `enterprise_callbacks/callback_controls.py` | callback 动态控制 | `request_callback_override` |
| `enterprise_callbacks/llama_guard.py`、`llm_guard.py`、`secret_detection.py`、`secrets_plugins/*` | 内容类 guardrail | `ent_guardrail.*` |
| `enterprise_hooks/aporia_ai.py`、`banned_keywords.py`、`google_text_moderation.py`、`openai_moderation.py` | 内容类 guardrail | `ent_guardrail.*`（`aporia_ai` 并入核心 `aporia` 驱动，不门控，§8.20.11） |
| `enterprise_hooks/blocked_user_list.py` | 拉黑终端用户 | **核心**（`EndUser.blocked`） |
| `enterprise_callbacks/send_emails/smtp_email.py`、`base_email.py`、`endpoints.py` | SMTP 邮件与邮件事件设置 | **核心**（依据 RFC 5321 黑盒实现，作为不受控告警渠道） |
| `enterprise_callbacks/send_emails/sendgrid_email.py`、`resend_email.py` | SendGrid、Resend 邮件 | `alert.email_sendgrid`、`alert.email_resend` |
| `enterprise_callbacks/pagerduty/pagerduty.py` | PagerDuty | `alert.pagerduty` |
| `enterprise_callbacks/example_logging_api.py` | 示例 | 不适用 |
| `integrations/custom_guardrail.py`、`litellm_core_utils/litellm_logging.py` | `custom_guardrail.py`：guardrail `mode` 为带 `tags` 的字典时按请求头选执行 mode（`L/integrations/custom_guardrail.py:1337,1366`，旧系统缺企业包即抛 `ImportError`；公开文档 `guardrails/quick_start#-tag-based-guardrail-modes` 标 Enterprise）；`litellm_logging.py`：`StandardLoggingPayloadSetup` 扩展与 `EnterpriseCallbackControls`（`L/litellm_core_utils/litellm_logging.py:270-280`）。**[设计方决定]** | **核心**：tag 选 mode 并入 guardrail 框架（§8.20），不新增 FeatureId；payload 构造并入日志框架（§8.19）；`EnterpriseCallbackControls` 对应已有 `request_callback_override` |
| `ui/litellm-dashboard/src/components/liteadmin/`（MIT 侧 UI，非 `enterprise/`；列此处是为与 `liteadmin.py` 区分） | console 内置 Aria 助手：只读用量问答对所有 console 角色开放；管理（变更）模式旧系统仅 `premiumUser` 且非 view-only 的 proxy admin（`LiteAdmin.tsx:67`） | 只读问答**核心**；管理模式 `console_admin_assistant`（表 C，§8.25.2） |
| `cloudformation_stack/litellm.yaml` | 部署模板 | 不适用（新系统提供 helm/terraform 产物） |

表 B 中原需确认的四项已于 P0-R 归类（只按文件名、MIT 侧调用点与公开文档，未读 `enterprise/` 代码）。**有意差异**（用户决定：能力对等，不做兼容）：下列旧系统中受企业授权门控的能力在新系统中归**核心**，不受控——

- 自定义认证与 virtual key 并用（旧 `enterprise_custom_auth`）：认证路径不可按 `block_request` 门控，否则等于锁死或绕过认证。
- 按 tag 选择 guardrail 执行 mode（旧 `EnterpriseCustomGuardrailHelper._should_run_if_mode_by_tag`）：门控会迫使已挂载 guardrail 改变执行时机，`skip_with_alert` 行为不可预期，`block_request` 违反"核心不门控"。
- 定时 key 轮换（公开文档列为 Enterprise）：安全卫生属核心（§8.17.2），不新增 FeatureId。

##### C. FeatureId 定义与 `unlicensed_behavior`

| FeatureId | 能力 | 依赖 | unlicensed_behavior | 理由 |
|---|---|---|---|---|
| `saml_sso` | SAML 2.0 SP（§8.21.4） | — | `block_request` | 认证路径不能"跳过"，否则就是绕过认证。如果继续运行，授权就失去意义。平台 OIDC、本地管理员、break-glass 不受控，所以不会锁死 |
| `org_idp` | 组织级 IdP（任意 kind，§8.21.2） | — | `block_request` | 同上。组织用户仍可通过平台级 IdP 或本地账户登录 |
| `scim` | SCIM v2 服务端 | — | `block_request` | SCIM 端点返回 403。**403 绝不能被解释为对用户或组的撤销**，IdP 侧会重试，网关已有数据保持不变（L-2） |
| `jwt_auth` | API/MCP 的 JWT 认证 | — | `block_request` | 认证不能跳过。virtual key 认证不受影响，可作为迁移出口 |
| `jwt_key_mapping` | JWT → virtual key 映射 | `jwt_auth` | `block_request` | 同上 |
| `oauth2_introspection` | OAuth2 introspection | — | `block_request` | 同上 |
| `custom_sso_webhook` | 自定义 SSO 处理 webhook | 至少一种 SSO | `block_request` | 跳过 webhook 会导致用户属性与 team 归属计算错误 |
| `mcp_idp_token_exchange` | MCP idp token exchange、ID-JAG | `jwt_auth` 或 SSO | `block_request` | 跳过等于以错误身份调用上游 MCP |
| `scoped_ip_allowlist` | 组织级与 key 级 IP 白名单 | — | `deny_new_config` | 限制型安全控制。失效后放开属于 fail-open（L-3），全部阻断则导致停摆，因此**已有配置继续执行**，只禁止新建与扩大 |
| `key_route_acl` | key 的 allowed_routes、admin_only_routes | — | `deny_new_config` | 同上 |
| `enforced_params` | 强制请求参数 | — | `deny_new_config` | 同上 |
| `key_duration_policy` | team 成员 key 的最长有效期 | — | `deny_new_config` | 同上 |
| `passthrough_route_acl` | passthrough 路由允许/禁止列表 | — | `deny_new_config` | 同上。允许列表的"扩大"也属于扩大写入 |
| `custom_public_routes` | 额外公开（免认证）路由 | — | `skip_with_alert` | 跳过后这些路由回到需要认证的状态，是 fail-safe |
| `guardrail_opt_out` | key/team 退出全局 guardrail | — | `skip_with_alert` | 跳过后全局 guardrail 重新生效，是 fail-safe |
| `guardrail_dynamic_params` | 请求体覆盖 guardrail 参数 | — | `skip_with_alert` | 忽略请求方参数，使用配置值，是 fail-safe |
| `scoped_guardrails` | key/team/project 级挂载 guardrail | — | `block_request` | **已挂载的 guardrail 不得静默跳过**（跳过即 fail-open）。若无限期继续运行，授权就失去意义。因此只阻断挂载范围内的请求（403 `license_required`，带 feature_id 与挂载点），管理员显式卸载（L-4，写审计）后即可恢复，卸载等于有记录地接受"无 guardrail 的流量" |
| `scoped_policies` | key/team/project 级挂载 policy | — | `block_request` | 同上 |
| `scoped_prompts` | key/team 绑定 prompt | — | `block_request` | 跳过会静默改变模型输入语义 |
| `ent_guardrail.llama_guard`、`.llm_guard`、`.secret_detection`、`.banned_keywords`、`.openai_moderation`、`.google_text_moderation` | 企业内容 guardrail（全局挂载或范围挂载均适用） | — | `block_request` | 同 `scoped_guardrails`。全局挂载时，阻断范围是该 guardrail 适用的全部请求，因此到期前 30 天起每日告警，再加宽限期（§8.17.10） |
| `team_metadata_validation_hook` | team 元数据校验 webhook | — | `block_request` | 只作用于 team 的创建与修改写入，不影响推理。跳过校验即 fail-open。管理员可禁用该 hook（L-4） |
| `scoped_callbacks` | team/key 级日志 callback | — | `skip_with_alert` | 不影响安全。事件仍写入 outbox 并延迟投递（§8.17.13），重新授权后补投，不丢数据 |
| `callback.gcs_bucket`、`callback.azure_blob`、`callback.gcs_pubsub` | 受控日志 sink | — | `skip_with_alert` | 同上 |
| `alert.pagerduty`、`alert.email_sendgrid`、`alert.email_resend` | 受控告警渠道 | — | `skip_with_alert` | 同上。同时，路由到受控渠道的告警会**额外**投递到平台默认的核心渠道（若已配置），保证告警送达 |
| `request_callback_override` | 请求头关闭 callback | — | `skip_with_alert` | 忽略该头，日志照常记录，是 fail-safe |
| `priority_reservation` | 按优先级预留 tpm/rpm | — | `skip_with_alert` | 退回按公平份额分配，不影响安全与计费 |
| `email_branding` | 邮件 logo 与联系人定制 | — | `skip_with_alert` | 退回默认模板 |
| `ui_customization` | console 主题、文档标题、文档过滤 | — | `skip_with_alert` | 退回默认值。文档过滤只影响路由展示，不是访问控制 |
| `auto_router` | 解除 auto router 每种能力最多 1 个的限制、成员级 auto router 写入 | — | `deny_new_config` | 已有 router 承载推理流量，移除会中断推理。只禁止超出上限的新建与成员写入 |
| `projects` | 项目层级与项目模型配额 | — | `deny_new_config` | 已有项目在计费层级中，预算继续执行（预算属于核心），只禁止新建项目 |
| `worker_registry` | 全局控制面 worker 登记 | — | `deny_new_config` | 只影响展示与管理入口 |
| `admin_mcp` | 托管 admin MCP | — | `block_request` | 该端点直接返回 403，属于独立入口，不影响其他能力 |
| `console_admin_assistant` | console Aria 助手的管理（变更）模式（§8.25.2；旧系统 premium 门控，`ui/litellm-dashboard/src/components/liteadmin/LiteAdmin.tsx:67`） | — | `skip_with_alert` | 退回只读用量问答（核心）。变更本身仍经 `/admin/v1` 的 RBAC 与确认卡执行，门控只决定 console 是否提供变更模式，不是访问控制，因此是 fail-safe **[设计方决定]** |

#### 8.17.5 `unlicensed_behavior` 的精确语义

当前 `LicenseEvaluation` 对某个 FeatureId 给出 `Unlicensed` 时：

| 行为 | 管理写入 | 运行时 |
|---|---|---|
| `deny_new_config` | `Create`/`Expand` 返回 403 `license_required{feature_id}`；`Neutral`（例如只改名称或描述）、`Narrow`、`Disable`、`Delete` 允许 | 已有配置**照常执行** |
| `skip_with_alert` | 同上 | 跳过该能力，按上表"跳过后的状态"运行。每个 `(feature_id, 作用域)` 每小时至多一条告警事件，并累加计数器 `litellm_license_feature_skipped_total{feature}` |
| `block_request` | 同上 | 用到该能力的请求返回 403 `license_required{feature_id, mount}`（SCIM 返回 SCIM 错误格式，`status=403`），按 `(feature_id, 作用域)` 去重告警，并累加计数器 `litellm_license_feature_blocked_total{feature}` |

`classify_write` 由 domain 按 FeatureId 定义"扩大"的含义，例如：CIDR 集合变大、路由允许集合变大、guardrail 挂载点增加、IdP 新增 role mapping 或提高 `max_role`、callback 新增目的地，都算 `Expand`。无法判定的变更一律按 `Expand` 处理（保守）。

#### 8.17.6 存储与分发 **[设计方决定]**

- **唯一事实来源是 PG**。`licenses` 表保存信封原文（`envelope BYTEA`）及解析出的展示列。展示列只用于查询，**每个实例都从原文自行验签**，不信任展示列。
- 导入方式：`POST /admin/v1/licenses`（platform_admin），或引导配置中的 `license.import_file`/`license.import_secret_ref`。后者是一次性导入，语义与 §8.12 的 seed 相同：在 advisory lock 下按内容 hash 去重，导入后以 DB 为准，修改该文件不会覆盖 DB。导入前在应用层完成验签，无效则拒绝并写审计。
- 导入、删除授权或导入吊销列表时，在同一事务中递增 `global` 作用域的 `config_revision` 并 `pg_notify`，各实例按 §8.12 重载后重新评估。
- **生效选择**：在全部"验签通过、未吊销、`install_id` 匹配、满足 `min_srl_sequence`、`not_before ≤ t_eval`"的授权中，取 `issued_at` 最新的一份作为生效授权。不同授权之间**不合并** features。旧授权在新授权生效后标为 `superseded`（展示用），签名仍然有效，新授权被删除时它可以重新生效。
- `DELETE /admin/v1/licenses/{id}` 是软删除（`removed_at`），保留原文供审计。
- **实现期回写（P6 Task 7、12、13，E-T7-1、E-T12-1、E-T13-1、E-T13-2）**：`licenses.id` 是全部行唯一的主键（存 ULID），所以已移除的授权不能用同一个 id 重新插入。对**相同信封**（`envelope_sha256` 相同）的重新导入恢复原行（清空 `removed_at` 与 `removed_by`，写审计 `license.imported` 并带 `restored`），同 id 而信封不同的导入以 `IdConflict` 拒绝，拒绝审计在单独事务中写入，导入回滚后仍保留；并发插入撞上 23505 时同样按冲突处理。导入先验证全部信封，再写库，SRL 先于授权写入，批量导入非原子，`ImportReport` 逐项给出状态（`Inserted`、`Restored`、`AlreadyImported`）。`POST /admin/v1/licenses` 的 `Idempotency-Key`（1 至 255 字节）在写入事务内取槽位，同键同请求返回已存结果，同键不同信封返回 `IdempotencyMismatch`，批量时每个槽位的键为 `sha256(key ‖ 序号)` 并记整批摘要。展示列只用于查询，`list` 与 `view` 读最近一次评估，所以导入之后到下一次评估之前列表会滞后。拒绝审计只记信封的 sha256，信封原文不写入审计、outbox 或日志。

#### 8.17.7 时间源与时钟回拨检测 **[设计方决定]**

- **时间源**：只使用 PG 的 `transaction_timestamp()`，不使用实例本地墙钟，原则与 §6.1 的预算周期相同。**实现期回写（P6 Task 12、13，D7）**：`pg_now` 不搭 §8.12 的 revision 校验查询，而是由 `LicenseRepo::load_inputs` 在一个 `REPEATABLE READ, READ ONLY` 事务里读取（`license_clock` 的 `pg_now`、`high_water_at`、`rollback_detected_at`，连同授权、SRL、用量与库中状态），评估器每 60 秒调用一次，不改动 P1 的 revision 校验查询。判定只用 PG 给出的时间，评估间隔由异步定时器推进。测试不偏移 PG 时间：授权文件的 `not_before` 与 `expires_at` 以测试库读出的 `transaction_timestamp()` 为基准构造，app 层用例与边界的余量不小于 5 分钟，1 秒边界只在 domain 层以显式 `t_eval` 测试，回拨用例把 `license_clock.high_water_at` 置为 `pg_now + 1 day`。因此 P6 不需要独立的 test-support crate。
- **高水位**：`license_clock` 单行表保存 `high_water_at`。§8.16 的选主任务 `license_clock_tick` 每 5 分钟推进一次 `high_water_at = GREATEST(high_water_at, transaction_timestamp())`。**实现期回写（P6 Task 7、12，E-T7-1、E-T12-1）**：`license_clock` 不加 `leader_epoch` 列，围栏按 P1 既有模式实现，写入与 `SELECT leader_epoch FROM job_runs WHERE job_name = $1 FOR SHARE` 在同一事务内，与自身 epoch 不一致即放弃（`Fenced`），所以"`WHERE leader_epoch = $mine`"指的是 `job_runs.leader_epoch`。回拨容忍（`is_rollback`）、`t_eval` 与启动高水位只由 `domain::license::clock` 决定，SQL 里不含规则：事务内 `FOR UPDATE` 读出时钟行，在 Rust 里判定，再写参数化的 UPDATE。
- **评估时间**：`t_eval = max(pg_now, high_water_at)`。时钟被拨回时，授权到期判断不会回退。
- **回拨检测**：如果 `pg_now < high_water_at - 10min`，判定为回拨：写 `rollback_detected_at`，写审计，发告警事件 `license_clock_rollback`。判定照常使用 `t_eval`，不因回拨额外惩罚，避免误判。启动时还用 `max(audit_log.at)` 与 `max(spend_events.event_at)` 交叉校验高水位，取较大值（`audit_log(at)` 有索引，启动不做全表扫描）。回拨审计与告警的去重日期取 `t_eval` 的日期，不取可能已被拨回的 `transaction_timestamp()`，回拨审计每个 UTC 日只写一条。这两张表是只追加的，单独篡改高水位行也无法让时间倒流。
- **局限（如实说明）**：离线授权无法对抗拥有 DB 超级用户权限、并有意篡改全部追加表的运营者。本设计只保证**意外或随意的**回拨可以被发现，并用**短有效期授权**（推荐订阅类授权的有效期不超过 1 年）限制被滥用的时长。

#### 8.17.8 吊销 **[设计方决定]**

- **签名吊销列表（SRL）**：

```json
{
  "format": "litellm-rs-srl/1",
  "key_id": "srl-2026-a",
  "payload": "<base64url({srl_id, sequence, issued_at, revoked:[{license_id, revoked_at, reason}]})>",
  "signature": "<base64url(Ed25519(\"litellm-rs-srl/1\\0\" || payload))>"
}
```

- SRL 用 `purpose = srl` 的独立签名 key（§8.17.11）。`sequence` 单调递增，且是**全量**列表，不是增量。
- 导入：`POST /admin/v1/license-revocations`，或随授权文件一起分发（信封数组）。只接受 `sequence` 大于已存值的列表，防止用旧列表回滚。存入 `license_revocations` 单行（原文加 sequence），并递增 `global` revision。
- **离线更新**：厂商每次续期或交付新授权时附带当前 SRL，新授权的 `min_srl_sequence` 强制部署方导入不低于该 sequence 的列表。正因为是离线模式，吊销只有在部署方导入 SRL 后才生效，所以实际约束靠**短有效期授权**兜底。
- 被吊销的授权**没有宽限期**，从 `max(revoked_at, 导入时刻)` 起视为无效。依据 L-2，数据不受影响，受控能力只按 §8.17.5 降级。
- **实现期回写（P6 Task 12、13，E-T3-1、E-T13-1）**：`license_revocations` 的写入是单条 upsert，条件为 `stored.sequence < EXCLUDED.sequence`（原子，锁行），没有返回行即回滚。同序号同信封（`envelope_sha256` 相同）为 `AlreadyImported` 无操作，同序号不同信封或更小序号为 `SrlRollback`。批量导入时 SRL 先于授权写入，所以随新授权分发的 SRL 先生效。单独的 `import_srl` 不取幂等键（§8.17.15 只对 `POST /admin/v1/licenses` 要求，同序号同信封本身无操作）。拒绝导入时只审计信封的 sha256。

#### 8.17.9 limits 及其在写事务内的执行点 **[设计方决定]**

原则：**limits 只约束受控通道，绝不使核心能力低于"无授权"时的基线**。没有授权（community）时不存在 limits 概念，核心创建不受限。

- **计数**：`license_usage` 表每个计数器一行（`users`、`orgs`、`teams`、`idp_users`、`auto_router:<capability>`）。写事务在实体写入**之后**、提交之前执行 `UPDATE license_usage SET value = value + $d WHERE name = $1 RETURNING value`，用行锁串行化同一个计数器。用户、组织、团队的创建频率很低，热行可以接受。锁顺序：先实体行，最后是 `license_usage` 行（并入 §8.2 的全局锁顺序表）。§8.16 每日执行对账任务，重新计数并修正；出现偏差时告警。
- **billable user** 的口径与旧 `count_billable_users` 一致（`L/repositories/user_repository.py:161`）：未删除、未禁用、未被 SCIM 停用的 User。ServiceAccount 与 `platform-system` 不计入。`idp_users` 指存在至少一条受控通道身份链接（SAML、组织级 IdP、SCIM、JWT upsert、custom SSO，见 §8.21 的 `user_identities.channel`）的 billable user。

| 执行点（均在对应写事务内） | 计数器 | 超限行为 |
|---|---|---|
| SCIM `POST /Users`、`PATCH active=true` 重新激活、批量开户 | `users`、`idp_users` | **硬拒绝**：SCIM 403（`detail = license_limit_exceeded`），事务回滚 |
| SAML、组织级 IdP、custom SSO 的 JIT 开户；JWT `user_id_upsert` | `users`、`idp_users` | **硬拒绝**：登录失败页或 403 `license_limit_exceeded` |
| 已有用户新增受控通道链接（首次通过 SAML 登录） | `idp_users` | 硬拒绝该次链接 |
| 管理 API 创建或邀请用户、平台 OIDC JIT | `users` | **允许**，越线时进入 `over_limit`（见下） |
| 创建组织 | `orgs` | 允许，越线时进入 `over_limit` |
| 创建 team（含 SCIM 建组） | `teams` | 管理 API：允许并进入 `over_limit`；SCIM 建组：硬拒绝 |
| 新建 auto router 占用某种能力 | `auto_router:<cap>` | 未授权 `auto_router` 时上限为 1，硬拒绝；有授权时不限 |

- **over_limit**：核心通道越过 `max_users`、`max_orgs` 或 `max_teams` 时，在同一事务写入 outbox 事件 `LicenseOverLimit`，并设置 `license_state.over_limit_since`。超限说明"这份授权覆盖不了当前部署规模"，后果与过期相同：30 天宽限期结束后，所有 FeatureId 按 `Unlicensed` 处理。核心创建永不因此被拒（L-1）。计数降回上限以内时自动清除 `over_limit_since`。
- **实现期回写（P6 Task 12、14、15，D41、E-T12-1、E-T15-1）**：计数在任何授权状态下都随实体写入维护（community 下不执行限制，保证导入授权时计数正确）。计数口径：`users` 为未删除、`status = active` 且非 ServiceAccount 的用户，`orgs` 与 `teams` 排除 `is_system`，`idp_users` 为有至少一条受控通道链接（`user_identities.channel ∈ {saml, org_idp, scim, jwt, custom_sso}`，`platform_oidc` 与 `agent_enrollment` 不计）的 billable user。锁顺序为实体行、`license_usage` 行（按名称升序，`idp_users` 先于 `users`）、`license_state`；新增 auto router 表的任务必须扩展 `CORE_COUNTERS`。强制点在 `infra-postgres` 的 `adjust_usage`，超限判定用 domain 的 `counter_cap`，释放在 `disable_user`（仅当原状态为 `active`）、`delete_team`、`delete_org` 的同一事务内进行，下限为 0 并写 WARN。软超限（`AllowOverLimit`）在实体事务内写审计 `license.limit_exceeded`（`target_kind = license_usage`，`target_id` 为计数名，details 含 `counter`、`value`、`limit`、`point`）与告警 `license_over_limit:<counter>:<t_eval 的 UTC 日期>`，审计 id 经 `IdGen` 取新值。bootstrap 的首个 platform_admin 计入 `users`，第二次 bootstrap 不重复计数。无有效授权（community、pending）时没有 limits，生效中（含宽限与 lapsed）才有。用例 `app::license::{admin_create_over_limit_succeeds_and_enters_grace, concurrent_creates_at_the_limit_admit_exactly_one, hard_points_reject_past_the_limit_and_roll_back}`。

#### 8.17.10 授权状态机与宽限期

```
community（无有效授权）
pending（not_before 未到，或 pending_srl）
valid ──(t_eval ≥ expires_at - 30d)──▶ expiring ──(t_eval ≥ expires_at)──▶ grace ──(≥ expires_at + grace_days)──▶ lapsed
valid/expiring ──(over_limit_since 设置)──▶ over_limit_grace ──(≥ over_limit_since + 30d)──▶ lapsed
任意 ──(吊销 / 验签失败 / install_id 不符)──▶ community（无宽限）
```

- 受控能力在 `valid`、`expiring`、`grace`、`over_limit_grace` 状态下可用，在 `community`、`pending`、`lapsed` 状态下按 §8.17.5 处理。
- `expiring`、`grace`、`over_limit_grace` 每日发出告警（`license_expiring`、`license_grace`、`license_over_limit`），进入 `lapsed` 时发出 `license_lapsed`。告警渠道按 §8.17.2 保证至少一个核心渠道。即使没有配置任何渠道，console 横幅、`GET /admin/v1/license`、指标 `litellm_license_state` 与 WARN 日志仍然可见。
- 状态迁移由 `license_evaluate` 任务（每 60s，各实例本地执行，不选主）计算。迁移的写库动作（审计、outbox、`license_state` 行）只由 leader 执行一次，带 fencing。**实现期回写（P6 Task 14，D6、E-T12-1、E-T14-1）**：写库载体是选主任务 `license_state_record`（每 60 秒，`admin_only = false`，§8.16），它读取 `LicenseHandle::published()`，其 `from` 是读取评估所用的同一份 `LicenseInputs` 里的库中状态；`record_state` 只在库中状态等于 `from` 时接受，在同一事务写 `license_state`、`audit_log`（`license.state_changed`，含 from、to、`t_eval`、`license_id`）与 `license` outbox 事件，不一致时什么都不写（状态、审计、outbox 都不写，返回 `Stale`）。每日告警按 `dedup_key = <alert_type>:<UTC 日期>` 去重，日期取 `t_eval` 的日期，`license_lapsed` 只在进入 `lapsed` 时发一次；`license_expiring`、`license_grace`、`license_over_limit` 按日重发。`license_usage_reconcile`（每日 00:30 UTC，`admin_only = true`）重新计数后清除已回到上限以内的 `over_limit_since`，在锁顺序里先锁用量行再锁 `license_state`，无有效授权时跳过，避免丢失状态。

#### 8.17.11 签名密钥保管与轮换 **[设计方决定]**

- **公钥集合编译进二进制**，作为 `infra-license` 中的常量表：`{key_id, purpose ∈ {license, srl}, ed25519_pubkey, signing_window: [from, until]}`。授权的 `issued_at` 必须落在对应 key 的签发窗口内。
- **实现期回写（P6 Task 10、11，D8、D9、E-T10-1、E-T11-1，正式记录见 `adr_033`）**：公钥集合不用 `cfg` 或测试开关切换。server 只调用 `TrustedKeys::embedded()`（常量表加 `revoked_key_ids`），测试公钥由 test-suite 从 `fixtures/license/test_keys.toml` 的固定种子构造后经 `TrustedKeys::new` 注入，发布代码里不存在测试公钥；生产公钥由用户提供，提供之前内嵌表为空，任何授权验签失败，系统处于 community（L-1）。`TrustedKeys::new` 拒绝无效或小阶公钥、同一公钥出现在多个 key_id 或两种用途下（license 与 SRL 密钥必须不同）、空窗口与重复 id；内嵌表本身无效时 server 退回空集合并记 ERROR，不阻止启动。`xtask license-keys --check` 比对内嵌条目与 `config/license/production-keys.toml` 的完整条目（key_id、purpose、公钥、窗口），并以公钥指纹比对与文本扫描两层拦截测试公钥，同时检查 `litellm-server` 的依赖闭包不含 signer（对应下文三项门禁中的 ①②③）。
- **私钥**保存在支持 Ed25519 的 HSM 中，经 PKCS#11 访问；也可以用支持 Ed25519 的云 KMS，具体选型在实现计划中确认。**实现期回写（D9）**：选型已定为 PKCS#11，`license-signer` 只提供 `Pkcs11Signer`（`cryptoki =0.12.1`，机制 `CKM_EDDSA`），不提供软件私钥签名器；私钥必须同时满足 `CKA_EXTRACTABLE=false`、`CKA_NEVER_EXTRACTABLE=true`、`CKA_SENSITIVE=true`、`CKA_ALWAYS_SENSITIVE=true`，否则拒绝使用；PIN 只从环境变量 `LITELLM_SIGNER_PIN` 读取，不保留、不写入 Debug 与错误。`sign_license` 与 `sign_srl` 取第三个参数 `&TrustedKey`（清单中的内嵌条目）：先校验 signer 用途等于文档类型与 key 的用途、载荷能被 domain 解析、额度不含 `null`、signer 的 key_id 与公钥等于清单条目，之后才送 HSM 签名，签名后用同一个 `Ed25519Verifier` 自检（因此半开签发窗口被同一验证器执行）。`xtask license sign|srl-sign` 额外拒绝与内嵌条目不完全相等的 key，`--keys` 指向的清单只能是内嵌表的同一份内容。P6 期间生产清单为空，签发被拒绝属预期，P12 的发布门禁要求非空；测试夹具实现同一个 `Ed25519Signer` trait，只存在于 test-suite。私钥不可导出。签发需要双人审批（dual control），每次签发追加写入签发台账（license_id、licensee、features、limits、签发人、审批人、签名摘要），台账不进入产品仓库。
- **签发工具**：`xtask license sign|srl-sign|verify` 放在独立的 `license-signer` 工具 crate 中，只用于签发环境。CI 门禁做三项检查：① 发布镜像与 `litellm-server` 二进制中不包含 signer 代码，用符号扫描与依赖图（`cargo metadata` 中 server 不依赖 signer）验证；② 二进制内嵌的公钥指纹集合等于生产公钥清单；③ 测试公钥只存在于 `tests/test_suite` 与 `test-support`，由 `cfg(test-support)` 注入，发布构建中不存在（呼应 §3 的测试与生产代码分离）。
- **轮换**：新 key 先随版本 N 发布，此时还不用于签发；当客户普遍升级到 N 以上后，开始用新 key 签发；旧 key 的签发窗口随之关闭，但它在窗口内签发的授权到期前仍然有效。
- **泄露**：license 签名与 SRL 签名使用不同 key，泄露一个不会同时失去另一个。key 泄露只能通过**发布新版本二进制**处理，即把该 key 列入二进制内的 `revoked_key_ids`，不能靠 SRL 处理，因为攻击者持有泄露的 key 可以伪造 SRL。新版本同时缩短该 key 签发的全部授权的可信时间。

#### 8.17.12 审计与可观测

- 审计事件（写入 `audit_log`，均带 license_id 或 srl_id）：`license.imported`、`license.rejected`（原因）、`license.removed`、`license.activated`、`license.superseded`、`srl.imported`、`license.state_changed`（from/to/t_eval）、`license.clock_rollback`、`license.limit_exceeded`（计数器、值、执行点）、`license.gated_write_denied`（feature、actor、对象）、`license.gated_config_narrowed`（L-4 的收窄或删除操作）。运行时的 block/skip 不逐条审计，以免审计表膨胀，只记指标和去重后的告警。
- 指标：`litellm_license_state{state}`、`litellm_license_days_to_expiry`、`litellm_license_usage{counter}`、`litellm_license_limit{counter}`、`litellm_license_feature_blocked_total{feature}`、`litellm_license_feature_skipped_total{feature}`、`litellm_license_deferred_events{integration}`。
- 新增告警类型（补入 A.3.8）：`license_expiring`、`license_grace`、`license_over_limit`、`license_lapsed`、`license_clock_rollback`、`license_feature_blocked`。
- **实现期回写（P6 Task 12 至 15，D33、E-T12-1、E-T13-1、E-T13-2）**：这些告警在业务或选主任务事务内写入 `event_outbox`（`kind = license`，`metadata` 含 `alert_type`），路由与投递在 P8。`Gate::check_write` 写审计 `license.gated_write_denied` 与 `license.gated_config_narrowed`（审计写入失败即阻断该写入，审计完整优先，fail closed）；`Gate::runtime` 的 block 与 skip 只计数并按 `dedup_key = <alert>:<feature>:<scope>:<t_eval 的 UTC 小时>` 去重写告警，进程内去重缓存带 1 小时 TTL，告警写入失败会撤销该去重项，使告警不被静默抑制。P6 只维护进程内计数 `GateCounters`，`litellm_license_*` 指标的 Prometheus 导出与 `litellm_license_deferred_events` 随 P8。

#### 8.17.13 受控集成的 outbox 处理

**实现期回写（P6 Task 7、32，D26）**：本节的投递侧逻辑与 `event_outbox` 的 `feature_id`、`deferred_unlicensed` 列**不在 P6 实现**，归 P8。P6 没有任何集成投递 worker，无消费者的列是死 schema，所以 `scripts/schema.sql` 的 `event_outbox` 只增加了 `kind` 取值 `license` 与 `identity`（P6 D33）。P6 交付 `entitled()` 与 `Gate`；P8 随首个受控集成加列并实现投递，投递 worker 领取事件时必须经 `Gate::runtime`（它按 `(feature, scope)` 去重告警并计数），不得自行读位集。

- 依据 §8.19，集成事件在业务事务中写入 outbox。**写入与授权状态无关**：只要该集成配置存在，就写入。
- 投递 worker 领取事件时检查 `entitled(feature)`。未授权时把事件标记为 `deferred_unlicensed` 后释放，不计入重试次数，也不进入死信。
- 延迟事件按集成配置的保留期（默认 7 天）和容量上限（默认 1 GiB）保留，超出部分按事件时间从旧到新淘汰，计入 `litellm_license_deferred_events` 并告警。
- 重新获得授权后，§8.12 的重载触发投递 worker 恢复，按原顺序补投。补投仍遵循至少一次投递语义。

#### 8.17.14 测试要点（`test_suite`）

- 签名：篡改 payload 或 signature 任一字节；`key_id` 未知；签名窗口外签发；非规范签名（`verify_strict`）；用 license key 签 SRL（domain separation 前缀错误）；`crit` 中含未知字段；不认识的 FeatureId 被忽略。
- 状态机：在每个边界前后各 1s 构造时间，覆盖 valid、expiring、grace、lapsed、over_limit_grace、pending、pending_srl 的全部迁移。**实现期回写（P6，D7）**：不偏移 PG 时间，也没有独立的 test-support crate。1 秒边界只在 domain 层以显式 `t_eval` 覆盖，app 层与 repo 层以测试库读出的 `transaction_timestamp()` 为基准构造授权文件，余量不小于 5 分钟；四种授权状态由真实导入与改写已存签名构造，不直接写评估结果。
- 回拨：`pg_now` 回退 1 天后 `t_eval` 不回退，并产生告警与审计。
- 吊销：SRL sequence 回滚被拒；吊销后立即进入 community。
- limits：并发 50 个 SCIM 开户争抢最后 1 个席位，恰好 1 个成功；管理 API 越线进入 over_limit，但创建成功。
- 三种 behavior：对每个 FeatureId 生成"创建、扩大、收窄、删除"四类写入的矩阵测试；对运行时验证 block 与 skip 的响应码和告警去重。
- 不变量：授权缺失、过期、被吊销时，推理、key 认证、OIDC 登录、预算、审计、secret 解密全部可用（L-1 回归集）。
- outbox：未授权时事件进入延迟状态，重新授权后补投，顺序与内容一致。

#### 8.17.15 管理 API 资源

授权相关表（`deployment_identity`、`licenses`、`license_revocations`、`license_clock`、`license_state`、`license_usage`）及 `event_outbox`、`audit_log` 的修改见 §9。

| 方法与路径 | 权限 | 说明 |
|---|---|---|
| `GET /admin/v1/license` | platform_viewer | 当前评估结果：state、生效授权、features、limits、usage、t_eval、宽限截止时间、回拨标记（对等旧 `/health/license`） |
| `GET /admin/v1/license/entitlements` | 任意带 admin scope 的 principal、console 会话 | 每个 FeatureId 的 entitled 布尔值，不含 licensee 与 limits，供 console 与组织管理员使用 |
| `GET /admin/v1/license/gated-configs` | platform_viewer（org_admin 只看本组织） | 使用了未授权 FeatureId 的配置清单，带收窄或删除入口 |
| `GET /admin/v1/licenses`、`GET /admin/v1/licenses/{id}` | platform_viewer | 授权列表（不返回原文） |
| `POST /admin/v1/licenses` | platform_admin，需幂等键 | 导入信封（或信封加 SRL 数组），失败返回原因 |
| `DELETE /admin/v1/licenses/{id}` | platform_admin | 软删除 |
| `POST /admin/v1/license-revocations`、`GET /admin/v1/license-revocations` | platform_admin / platform_viewer | 导入、查看 SRL |
| `GET /admin/v1/deployment-identity` | platform_admin | 返回 `install_id`，申请绑定授权时使用 |

**实现期回写（P6 Task 13、29，D1、D45）**：8 个端点已在 `api-http::admin::license` 落地，使用 `/admin/v1` 公共骨架（§8.21.14）。`gated-configs` 的来源由 `app::license::GatedConfigSource` trait 注册，每个拥有受控配置的用例实现一次，返回 `(feature, owner_org, object_kind, object_id, summary)`；P6 注册了两个来源：`ProviderAdmin`（身份 provider 所需的未授权特性、`jwt_key_mappings`、组织级 IP 白名单）与 `Keys`（key 的 IP 白名单与路由 ACL），以元组与 `Arc` 组合。后续阶段为各自的受控配置追加实现，org_admin 只看到本组织的行。

### 8.18 端点族与管道形态

> 证据路径均相对参考仓库根 `/Users/aidenpan/RustroverProjects/litellm`，`ep` = `litellm/proxy/response_api_endpoints/endpoints.py`。凡标 **[设计方决定]** 的条目，是参考源无法回答而由设计方裁定的事项；§8.18 内原需确认的旧行为已在 P0-R 阶段（R1-a）逐条对照参考源 `a713ed6bab` 核实，结论见各条正文。`enterprise/` 下的代码只记录路径与公开行为，不作为改写蓝本（§2.4）。

#### 8.18.0 旧系统事实（本节设计的输入）

| 事实 | 证据 | 对设计的影响 |
|---|---|---|
| `/v1/responses` 的 `background=true` 有两条路径：网关侧 asyncio 任务（`polling_via_cache` + Redis，id `litellm_poll_<uuid4>`，部分输出每 150ms 整体重写到 Redis `litellm:polling:response:<id>`，TTL 默认 3600s）与 provider 原生 background | `litellm/proxy/response_polling/polling_handler.py:26-89,265-330`，`background_streaming.py:93-97,140-225`，ep:385-455、495-526 | 新系统只保留"网关执行"一条路径，状态改存 PG（8.18.4） |
| 网关侧 background 的 cancel 只把 Redis 状态写为 `cancelled`，**未见**停止上游任务，任务可能稍后覆盖状态 | `polling_handler.py:241-252`，ep:1856-1930 | 旧实现有缺陷，新设计取消必须终止上游并按证据结算 |
| 流续传（`starting_after` = sequence_number）只对 provider 原生 background 有效，网关侧路径没有序号 | ep:130-145、836-893 | 新系统由网关为每个事件编号并持久化，任何实例可续传 |
| `GET /v1/responses/{id}/input_items` 透传 provider | ep:1341-1400，`litellm/responses/main.py:2286` | 新系统由网关 `input_snapshot` 提供（上游 `store=false`，透传不可行） |
| WebSocket `/v1/responses`：先认证后 accept，模型取自 `?model=` 或首个 `response.create`，会话时长 `responses_websocket_session_limit_seconds`（60–7200，默认 3600），**每个 frame 单独计费，被拒绝的 frame 也记一行失败**，guardrail 不能在会话中改模型 | ep:1983-2058、2295、2490-2508、2554、2715-2745 | 会话形态，每个 `response.create` 一次准入（8.18.5） |
| Conversations API：proxy 中无 `/v1/conversations` 路由；`conversation` 参数只在校验中被识别（ep:1775） | ep:1775，`litellm/responses/main.py:800` | 不纳入对等范围，见 8.18.4.6 |
| `POST /v1/responses/compact`、`POST /v1/responses/input_tokens`、`POST /v1/responses/{id}/cancel` 存在 | ep:1412-1480，路由提取 | 均纳入 |
| Realtime 会话**在会话结束时一次性**汇总所有 `response.done` 的费用；转写会话按 `input_cost_per_second` | `litellm/litellm_core_utils/realtime_streaming.py:624-641,1579-1585`，`litellm/cost_calculator.py:3615,3750` | 会话中途崩溃会丢失全部费用，违反 §2.3；新设计改为每回合结算（8.18.5） |
| Realtime guardrail 开启时注入 `session.update` 关闭 server VAD 自动回复 | `realtime_streaming.py:1214-1220` | 新设计复用此手段让网关控制每回合的启动时机 |
| Realtime 只有建立阶段截止（`REALTIME_LAZY_SETUP_DEADLINE_SECONDS=240`），未见会话总时长与 idle 超时 | `litellm/constants.py:426` | 新设计新增总时长与 idle 上限 |
| WebSocket 路由：`/v1/realtime`、`/v1/live/sessions`、`/vertex_ai/live`，passthrough 的 `/openai/{path}`、`/deepgram/v1/listen`、`/anthropic/ws` | `litellm/proxy/proxy_server.py:13674-14003`，`litellm/proxy/pass_through_endpoints/llm_passthrough_endpoints.py:3493-4211` | 全部归入会话形态 |
| 托管文件 **1:N**：一行 `model_mappings: {model_id → provider_file_id}`（`LiteLLM_ManagedFileTable`，`litellm/proxy/schema.prisma:1149-1163`）；网关 id 是 `litellm_proxy:…;unified_id,…;target_model_names,…` 的 urlsafe-base64，解码时只校验前缀，**无完整性保护**。删除副本的容错行为位于 `enterprise/` 钩子内，按 §2.4 未读，不作为设计输入（P0-R R1-a：MIT 侧 `files_endpoints.py:1586,1601-1611` 只委托给钩子）；新设计的删除状态机与补偿任务（8.18.7）不对旧行为做任何假设 | `litellm/types/utils.py:5141-5155`，`litellm/proxy/openai_files_endpoints/common_utils.py:140-157`；hook 在 `enterprise/litellm_enterprise/proxy/hooks/managed_files.py`（仅记路径） | 新设计：随机不透明 id + 绑定表 + 删除状态机与补偿任务（8.18.7） |
| batch 成本：周期任务 `CheckBatchCost`（默认 3600s + 0–30s 抖动）在终态后读取 output file 逐行按 `*_batches` 价格计价 | `litellm/batches/batch_utils.py:58,119,301`，`litellm/cost_calculator.py:3022`，`litellm/proxy/proxy_server.py:11669-11692`，`litellm/constants.py:1944-1960` | async_pending 结算（8.18.6） |
| batch 创建时读取 input file 统计请求数与 token 并原子扣 RPM/TPM；`batch_enqueued_token_limit` 为长期额度；`max_batch_file_records` 限行数 | `litellm/proxy/hooks/batch_rate_limiter.py:464,714-761`，`hooks/batch_enqueued_tokens.py`，`openai_files_endpoints/batch_file_validation.py:113-120`，`file_usage_caps.py:14-89` | 上传时计算并保存硬预算上界（8.18.6.4） |
| 网关自执行 batch（provider 无 batch API 时逐行调用 `/v1/chat/completions` 等） | `litellm/proxy/batches_endpoints/litellm_executed_batches.py:45-63` | 作为 fan-out 异步作业 |
| 视频在**创建时**按 `output_cost_per_video_per_second × duration_seconds` 计价，status/content/list 不计价 | `litellm/cost_calculator.py:181-190,1892-1929,2977-2990` | 新设计创建时预占、完成时结算 |
| fine-tuning 无成本跟踪：价格目录无训练价字段，成本计算无 fine-tuning 分支，`trained_tokens` 不参与计费；四个路由均限 premium | `litellm/proxy/fine_tuning_endpoints/endpoints.py:113-114,265-266,419-420,540-541`，`model_prices_and_context_window.json`（无 `training` 字段），`litellm/cost_calculator.py` | 新增 `TrainingTokens` 计量，价格覆盖 `training_cost_per_token`；新系统不沿用 premium 门槛（fine-tuning 为核心，§8.17.2） |
| guardrail 费用（Bedrock `*Units` × `guardrail_cost_per_unit`，Azure Prompt Shield）加到触发它的请求的 `response_cost`；`guardrail_cost_in_spend=false` 时不计入 spend | `litellm/litellm_core_utils/llm_cost_calc/guardrail_cost.py:27-266`，`litellm/litellm_core_utils/litellm_logging.py:7613-7617` | 附属 operation（8.18.8） |
| auto_router 的 embedding 以调用方 metadata 调用并计费到调用方 key/team | `litellm/router_strategy/auto_router/auto_router.py:257-270` | 附属 operation |
| 语义缓存 embedding 经 `router.embedding` 并带调用方 metadata（`semantic-cache-embedding=True`） | `litellm/caching/_embedding_router.py:41-47`，`qdrant_semantic_cache.py:230-245` | 附属 operation |
| 配置定义的 passthrough：`cost_per_request` 默认 0，上游自报用量优先；`auth` 默认 false | `pass_through_endpoints/success_handler.py:692-719`，`pass_through_endpoints.py:932-957,3366,3450,3748-3759` | 8.18.9 |
| 请求体上限 `max_request_size_mb` 默认无（且为 premium 能力），上传 `max_file_size_mb` 默认无 | `litellm/proxy/middleware/request_size_limit_middleware.py:46-81`，`openai_files_endpoints/general_upload_validation.py:78-125` | 新设计按路由给出默认上限（8.18.2） |
| `/v1/images/variations` 只有 SDK（`litellm/images/main.py:670-721`），proxy 无路由 | 路由提取 | 作为 SDK 能力对等，在网关上开放 |
| 价格目录 mode 分布：chat 3264、image_generation 414、responses 202、embedding 153、audio_transcription 106、video_generation 85、audio_speech 56、realtime 55、image_edit 44、rerank 39、evaluation 34、completion 32、search 24、ocr 20、decisions 4、moderation 3、extraction 2、guardrail 1、vector_store 1 | `model_prices_and_context_window.json`（2026-10-31 统计） | §6.4的字段映射表 |

#### 8.18.1 四种管道形态 **[设计方决定]**

单一的单次调用管道无法表达会话、资源 CRUD 与异步作业的生命周期差异（例如 realtime 一个连接对应 N 次计费，batch 的结算发生在创建请求结束之后数小时）。因此端点族分为**四种形态**（§8.4 的 `CallPipeline` 是其中的 Call 形态），共享同一组服务；每个端点族只实现与其形态对应的 trait，不复制认证、准入、计费、路由、插件逻辑（§2.3 单一实现）。

| 形态 | 生命周期 | 计费单位 | 端点族 |
|---|---|---|---|
| `Call`（单次调用，含流式） | 一个 HTTP 请求 = 一个根 request_id，N 个 attempt × M 个 part × K 个附属 slot | 每个 attempt/part/slot 一个 operation | chat、messages、responses（含 background、compact）、text_completion、embeddings、images、audio、moderations、rerank、OCR、search、vector store search、generateContent、interactions（同步/流式）、RAG query/ingest、HTTP passthrough、container 创建、realtime 的 HTTP 辅助端点 |
| `Session`（WebSocket 会话） | 一个连接 = 一个 session request_id；会话只持有并发许可 | 每个回合（turn）一次准入与结算，`part_index` = 回合序号 | realtime（含 `/v1/live/sessions`、`/vertex_ai/live`）、WebSocket `/v1/responses`、WebSocket passthrough |
| `Resource`（资源 CRUD） | 一次管理性调用，作用于网关托管资源（§8.18.7） | 默认不计费（只计 rpm）；有价格的创建（如 container session）以 `Call` 方式计费 | files、vector stores、vector store files、assistants、threads、messages、containers、container files、evals、skills、batches/fine-tuning/video 的查询与列表 |
| `AsyncJob`（异步作业） | 创建请求准入并派发，provider 接受后 operation 进入 `async_pending`，由轮询者结算 | 一个作业一个 operation（网关自执行 batch 为每行一个 part） | batches、fine-tuning、video（创建、remix、edits、extensions）、eval runs、assistants runs（非流式）、interactions `background=true`、vector store file 批量导入（provider 侧异步） |

##### 共享服务（`app::inference::services`）

```rust
/// 四种形态共享的服务集合；由 server 组装，形态之间不互相调用。
pub struct PipelineServices {
    pub auth: Arc<dyn Authenticator>,                 // §8.1
    pub gate: Arc<dyn LightGate>,                     // §4.2 1a
    pub resolver: Arc<RequestResolver>,               // 解析模型/资源、授权、插件 pre_call、冻结
    pub limits: Arc<dyn RateLimiter>,                 // §8.2 Redis 部分
    pub billing: Arc<dyn BillingService>,             // §8.7 PG 部分（下方定义）
    pub router: Arc<Router>,                          // §8.3
    pub plugins: Arc<PluginChain>,                    // §8.6
    pub cache: Arc<ResponseCache>,                    // §8.5
    pub resources: Arc<ManagedResourceService>,       // §8.18.7
    pub jobs: Arc<AsyncJobService>,                   // §8.18.6
    pub pricing: Arc<PriceCatalog>,                   // §8.8
    pub telemetry: Arc<Telemetry>,                    // §8.9
}

/// 一次准入事务覆盖的全部 operation（主调用 + 附属子调用 + fan-out part）。
pub struct AdmissionBatch {
    pub request_id: RequestId,
    pub principal: Arc<Principal>,
    pub period: BudgetPeriodAnchor,                   // 根请求准入时的 UTC 周期（§8.2）
    pub ops: Vec<OperationSpec>,
}

pub struct OperationSpec {
    pub key: OperationKey,                            // (request_id, attempt_index, part_index, slot)
    pub role: OperationRole,
    pub resource: ResourceRef,                        // (ResourceKind, ResourceId)，见 §6.4
    pub deployment: Option<DeploymentId>,
    pub price_version: PriceVersion,
    pub bound: UpperBound,                            // Decimal 金额 + 各计量单位数量上界
    pub charge: ChargePolicy,                         // Billable | MeteredOnly（guardrail_cost_in_spend=false、订阅覆盖，§8.7.1）
}

#[derive(Clone, Copy)]
pub struct OperationKey { pub request_id: RequestId, pub attempt_index: u16, pub part_index: u32, pub slot: Slot }

/// slot 0 = 主调用；附属子调用的 slot 在第 2 步冻结计划时按确定顺序分配，重放同一请求得到同一 slot。
#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Slot(pub u16);

pub enum OperationRole {
    Primary,
    Attached(AttachedRole),
    StorageAccrual,                                   // 存储时长计量，§8.18.7.5
}

pub enum AttachedRole { GuardrailPre, GuardrailDuring, GuardrailPost, GuardrailLogging, RouterClassifier, RouterEmbedding,
                         CacheEmbedding, ToolFilterEmbedding, Compaction, RagEmbedding, RagRerank, RagVectorSearch }

#[async_trait]
pub trait BillingService: Send + Sync {
    /// 一个 PG 事务：建立/读取全部 operation，按主键顺序锁预算账户，硬预算检查，写 reservations。
    async fn admit(&self, batch: AdmissionBatch) -> Result<Admitted, AdmissionError>;
    /// 一个 PG 事务：把一组 reserved operation 转为 dispatched（提交后才可发上游）。
    async fn dispatch(&self, keys: &[OperationKey], lease: &Lease) -> Result<(), BillingError>;
    /// 预占不足时追加预占（插件改写、桥接、fallback 后重新计算的上界更大）；硬预算不足则失败。
    async fn rebound(&self, key: OperationKey, new_bound: UpperBound, lease: &Lease) -> Result<(), AdmissionError>;
    /// 一个 PG 事务：批量结算并可附带 Responses 资源、async job 登记、托管资源状态变更。
    async fn settle(&self, batch: SettlementBatch) -> Result<Settled, BillingError>;
    /// dispatched -> async_pending，同事务写 async_jobs 行（§8.18.6）。
    async fn accept_async(&self, key: OperationKey, job: NewAsyncJob, lease: &Lease) -> Result<AsyncJobId, BillingError>;
    /// 无上游调用的计量入账（存储时长等）：admit+settle 合并为一个事务。
    async fn accrue(&self, accrual: Accrual) -> Result<Settled, BillingError>;
}
```

**实现期回写（P2，计划 D32、D33、E-T10-1；正式记录见 `adr_021`）** **[设计方决定]**：上面的 `AdmissionBatch { principal, period, ops }` 与 `BillingService` 是 app 层形态。ports 层的批次不携带 `Principal`：`ports::billing::AdmissionBatch { request_id, anchor: PeriodAnchor { Transaction | Root }, attribution: Attribution { org, team, project, key, user, membership, end_user, tags: Vec<(TagId, String)> }, budgets: Vec<BudgetScope { scope, budget, policy_version }>, ops: Vec<OperationSpec> }`，`OperationSpec` 另带 `parent`、`origin`、`provider`、`contract`（`SettlementContract`）；app 由 `Principal` 与快照解析出生效的预算作用域（含策略版本）与归属，仓储只做事务，二者由 `app::billing::to_port_batch` 单向转换（同一请求的批次中有 attempt 0 的 operation 时以 `PeriodAnchor::Transaction` 准入，否则以 `Root`）。app 层服务形态为 `app::admission::AdmissionService::{gate, admit, dispatch, settle, abandon}` 与准入成功后返回的 `Ticket`（§8.2）。ports trait 方法返回 `impl Future + Send`（不用 `#[async_trait]`）；`BillingService` 是 app 中的具体类型 `app::billing::Billing<R: BillingRepo>`（`Billing::new(repo, instance)`，dispatch 与接管使用该 instance；不持有 `Clock`，定价时刻 = operation 的 `event_at`，调用方传入价格与调整），`PipelineServices` 的 dyn 包装在 P3 组装时决定。`accept_async` 与 async_pending 相关迁移随 P4 的 `AsyncJobRepo` 加入。`Accrual` 不带独立 key（用 `spec.key`），带 `budgets`；并发重复 `accrue` 返回可重试的 `Conflict`。错误类型（E-T10-1 ③）：`AdmitError::Billing(BillingError)` 只承载 `NotFound`、`InvalidTransition`、`StaleGeneration`（显式映射）；`BillingError` 新增 `Forbidden`、`AccountNotFound`、`Conflict`；到 `DomainError` 的映射由准入编排（P2 Task 21）完成。

**实现期回写（P3，计划 D4、D5、D29、D42、P-22、E-T21-1、E-T21-2、E-T26-3）** **[设计方决定]**：
- **`PipelineServices.billing` 由 `AdmissionService` 承担（D4，E-FR-1 S2）**：`app::admission::AdmissionService` 是调用路径上账本编排的唯一入口（许可、租约、补偿都在其中），删除上文与 P2 回写中的 `app::billing::Billing<R>`，避免两个入口各自演化出不同的补偿与租约语义。其定价逻辑改为纯函数 `billing::settle_item_for_end(op, end, detail, &Pricing)` 与 `billing::settle_item_partial(op, e, admitted_prompt, detail, &Pricing)`，由管道组装 `SettleItem` 后交 `AdmissionService::settle`；人工结案移入 `billing::ManualResolution<R>::{resolve_as, resolve_not_executed_as}`（不是调用编排）。infra-postgres 的全部 id 生成（operation、event、reservation、outbox、catalog、end user、partition 报告）改经构造时注入的 `Arc<dyn IdGen>`，删除 infra 中的 `Ulid::new()`（D5，§11 只有 `Clock`、`IdGen` 可替换，回放需要确定性 id）。
- **`PipelineServices` 的 P3 形态**：`PipelineServices<A: ApiAuthentication>` 只对认证方法泛型（P6 的认证 trait，从不命名具体的 `ApiAuthenticator` 或 P2 的 `Authenticator`），Call 形态使用的字段为 `auth`、`admission`（`AdmissionService` 的对象安全门面 `CallAdmission`，取代上文的 `limits` 与 `billing`）、`router`、`cache`、`plugins`、`providers`（`ProviderRegistry`）、`snapshot`、`tokenizers`、`sealer`（`ProvenanceSealer`）、`metrics`（`ports::telemetry::Metrics`，取代 `telemetry`，指标定义归 `infra-telemetry`，§8.9）、`clock`、`ids`、`rng`（`RandomDraw`）、`capabilities`（RBAC 能力来源）、`credentials`（provider 凭证解析，经 P1 `CredentialService` 取明文，不落日志）、`cfg` 与 `tasks`（`TaskTracker`）；`resources`、`jobs`（Resource 与 AsyncJob 形态）随 P4 加入，`pricing` 取自配置快照。生产的 `CredentialResolver` 与 `CapabilitySource` 在 server 的 `scheduler` 步骤内与 `PipelineServices` 一同构造，缺其一时进程以退出码 2 结束。
- **唯一的 settle-or-abandon 出口与脱离请求的任务（E-T21-1 S1、E-T21-2 ②、E-T26-3）**：`admit` 之后的所有退出收敛到唯一的 settle-or-abandon 点，`?` 提前返回不得丢弃 `Ticket` 或留下未结算的 operation，dispatch 之后的内部错误（定价、operation 查找、序列化）同样走该出口，不依赖租约恢复。管道在 `TaskTracker` 的任务内运行并结算，不取决于 HTTP handler future 是否被丢弃（客户端真实断开时 handler future 会被丢弃）；流式响应的处理器不得取消 `inbound.cancel`；关停时在宽限期内 join 这些任务，宽限期后仍在途的非流式调用被取消并结算，租约恢复以 operation key 幂等，不重复计费。

##### 形态一：`Call`

```rust
/// 每个单次调用端点族实现一次；CallPipeline<E> 按 §4.2 的步骤驱动它。
#[async_trait]
pub trait CallEndpoint: Send + Sync + 'static {
    type Request: Send + Sync + Clone;               // litellm-protocol 中的强类型
    type Response: Send;
    type Chunk: Send;
    const FAMILY: EndpointFamily;

    fn target(&self, req: &Self::Request) -> TargetRef;                       // 模型组 / search_tool / vector_store / passthrough 端点
    fn admission_shape(&self, req: &Self::Request) -> AdmissionShape;          // rpm/tpm 计入方式、是否计入并发
    fn candidates_filter(&self, req: &Self::Request) -> CapabilityFilter;     // 能力级路由：所需端点能力、引用的托管资源
    fn parts(&self, req: &Self::Request, d: &Deployment) -> PartPlan;          // fan-out 计划（embeddings 分批、RAG ingest 分块）
    fn bound(&self, req: &Self::Request, d: &Deployment, p: &PriceVersion,
             cb: &dyn CostBoundProvider) -> Result<UpperBound, Unboundable>;
    async fn invoke(&self, port: &dyn ProviderPorts, call: Call<'_, Self::Request>)
        -> Result<Outcome<Self::Response, Self::Chunk>, UpstreamError>;
    fn meter(&self, observed: &Observed<Self::Response, Self::Chunk>) -> MeterResult; // -> (Usage, SettlementBasis, evidence)
    fn encode_error(&self, e: &AppError) -> ErrorBody;                         // 按调用协议映射（§6.5）
}

pub struct CallPipeline<E: CallEndpoint> { svc: Arc<PipelineServices>, endpoint: E }
```

`MeterResult` 由端点族给出 `Usage` 与结算依据，金额统一由 `PriceCatalog` 按 `price_version` 计算，端点族不自行算钱。

##### 形态二：`Session`

```rust
#[async_trait]
pub trait SessionEndpoint: Send + Sync + 'static {
    type ClientFrame: Send;
    type UpstreamEvent: Send;
    const FAMILY: EndpointFamily;

    fn open_target(&self, q: &SessionOpen) -> TargetRef;
    /// 建立会话时对上游的强制改写（如关闭自动回复、设置 max_response_output_tokens）。
    fn session_overrides(&self, d: &Deployment) -> SessionOverrides;
    /// 客户端帧分类：是否开启新回合、是否需要插件检查、是否透传。
    fn classify_client(&self, f: &Self::ClientFrame) -> ClientFrameKind;
    /// 上游事件分类：回合开始、回合结束（含 usage）、转写完成、错误、普通事件。
    fn classify_upstream(&self, e: &Self::UpstreamEvent) -> UpstreamEventKind;
    fn turn_bound(&self, ctx: &SessionCtx, p: &PriceVersion) -> Result<UpperBound, Unboundable>;
    fn turn_meter(&self, turn: &TurnObservation) -> MeterResult;
}

pub enum UpstreamEventKind { TurnStarted, TurnDone(Usage), TranscriptionDone(Usage), Error(UpstreamError), Other }
pub struct SessionPipeline<S: SessionEndpoint> { svc: Arc<PipelineServices>, endpoint: S }
```

##### 形态三：`Resource`

```rust
#[async_trait]
pub trait ResourceEndpoint: Send + Sync + 'static {
    const KIND: ManagedResourceKind;
    type Create: Send; type Update: Send; type View: Send;

    fn placement(&self, req: &Self::Create, principal: &Principal) -> Result<Placement, AppError>; // 目标 deployment 集合（1:N）
    async fn create_on(&self, port: &dyn ProviderPorts, d: &Deployment, req: &Self::Create, body: BodySource)
        -> Result<ProviderResourceRef, UpstreamError>;
    async fn get_on(&self, port: &dyn ProviderPorts, b: &Binding) -> Result<Self::View, UpstreamError>;
    async fn update_on(&self, port: &dyn ProviderPorts, b: &Binding, req: &Self::Update) -> Result<Self::View, UpstreamError>;
    async fn delete_on(&self, port: &dyn ProviderPorts, b: &Binding) -> Result<DeleteOutcome, UpstreamError>;
    fn rewrite_view(&self, v: Self::View, ids: &IdRewriter) -> Self::View;   // provider id -> 网关 id
}
```

##### 形态四：`AsyncJob`

```rust
#[async_trait]
pub trait JobEndpoint: Send + Sync + 'static {
    const KIND: AsyncJobKind;
    type Create: Send; type Status: Send;

    fn bound(&self, req: &Self::Create, d: &Deployment, p: &PriceVersion, inputs: &InputBounds)
        -> Result<UpperBound, Unboundable>;
    async fn submit(&self, port: &dyn ProviderPorts, call: Call<'_, Self::Create>) -> Result<ProviderJobRef, UpstreamError>;
    async fn poll(&self, port: &dyn ProviderPorts, job: &ProviderJobRef) -> Result<JobPoll<Self::Status>, UpstreamError>;
    async fn cancel(&self, port: &dyn ProviderPorts, job: &ProviderJobRef) -> Result<CancelAck, UpstreamError>;
    /// 终态时取得权威用量（如读取 batch output file、run.usage、video seconds）。
    async fn finalize(&self, port: &dyn ProviderPorts, job: &ProviderJobRef, st: &Self::Status) -> Result<MeterResult, UpstreamError>;
    fn max_duration(&self, d: &Deployment) -> Duration;
}

pub enum JobPoll<S> { Running(S), Terminal(S, JobTerminal), NotFound }
pub enum JobTerminal { Completed, Failed, Cancelled, Expired }
```

Provider 端口按端点族拆分（§7.2 同形）：`ImagesProvider`、`AudioProvider`、`ModerationsProvider`、`RerankProvider`、`OcrProvider`、`SearchProvider`、`VideoProvider`、`RealtimeProvider`、`FilesProvider`、`BatchesProvider`、`FineTuningProvider`、`AssistantsProvider`、`ContainersProvider`、`EvalsProvider`、`VectorStoresProvider`、`SkillsProvider`、`InteractionsProvider`、`GeminiGenerateProvider`、`CompletionProvider`、`CompactProvider`，`ProviderPorts` 是适配器按 deployment 暴露的端口集合（`fn images(&self) -> Option<&dyn ImagesProvider>` 等），返回 `None` 即该 deployment 不具备此能力，在候选过滤第 ④ 步被剔除。

#### 8.18.2 跨族共享规则

**能力级路由**：所有带模型的端点按 `(端点能力, model_group)` 选候选，deployment 必须同时满足：适配器声明该端点能力、目录 mode/`supported_endpoints` 与之相容、请求引用的托管资源在该 deployment 上有 `active` 绑定（§8.18.7.3）。没有直接能力时，只允许 §7.1 桥接矩阵中的一跳桥接（text_completion→chat、generateContent↔chat）。不带模型的端点（search、vector store、passthrough）按资源路由：`search_tool`、`vector_store`、`passthrough_endpoint` 各自映射到 deployment 或凭证。

**请求体上限 [设计方决定]**（旧系统默认无上限，见 8.18.0；新系统给出默认值，均可按路由与 team 下调、由 platform_admin 上调）：

| 路由类别 | 默认上限 | 处理方式 |
|---|---|---|
| JSON 推理请求（chat、messages、responses、embeddings 等） | 32 MiB（§4.1） | 整体读入，超限 413 |
| `POST /v1/files`（purpose ≠ batch） | 512 MiB | multipart 流式，不落盘 |
| `POST /v1/files`（purpose = batch） | 200 MiB、50,000 行 | 流式解析 JSONL 并计算上界（8.18.6.4） |
| `/v1/audio/transcriptions`、`/translations` | 25 MiB | 流式；容器头解析时长 |
| `/v1/images/edits`、`/variations` | 单图 50 MiB，合计 100 MiB | 流式 |
| `/v1/ocr`、RAG ingest（内联 base64 文档） | 50 MiB | 内联文档整体读入；URL 文档经 `UrlPolicy` 抓取，同样受 50 MiB 限制 |
| `/v1/videos`（含参考图/视频） | 100 MiB | 流式 |
| container files、vector store files（直接上传） | 512 MiB | 流式 |
| passthrough | 按端点配置，默认 32 MiB | 流式转发 |
| WebSocket 单帧 | 15 MiB（与 OpenAI realtime 帧上限同量级） | 超限关闭连接，close code 1009 |

**multipart 流式**：用 `multer` 逐 part 解析，文本字段在文件 part 之前读完（字段总量上限 64 KiB）；文件 part 以有界通道（默认 8 × 256 KiB）转发上游。1:N 上传时按 tee 方式同时写入 N 个上游请求，背压取决于最慢的上游，不落盘、不缓存整份内容。某一上游中途失败只令该绑定失败，其余继续，整体结果按 8.18.7 的 `min_bindings` 规则判定。content-type 白名单与文件名校验沿用旧系统 `general_upload_validation.py:99-125` 的规则类别（扩展名允许/禁止列表、危险文件名）。

**错误映射**：本节新增的错误（`UnsupportedMediaType`、`ResourceNotReady`、`JobNotCancellable`、`BackgroundRequiresStore`、`SessionLimitReached`、`Unboundable`）的协议映射见 §6.5 的映射表。

#### 8.18.3 端点族明细

结算依据缩写：A = `Authoritative`，Z = `ProvenZero`，E = `ContractEstimated`，P = `PartialEvidence`，U = `Unknown`。所有族的共同规则：准入前拒绝不计费；提交 dispatched 后、上游返回明确"不计费"错误为 Z；dispatched 后无任何响应字节崩溃为 U。下表只写各族的差异。准入作用域在全部族中都是 `{key, team, membership, org, end_user, tag*}`，下表"资源作用域"列给出额外的 `resource_budgets` 维度。

##### A. Call 形态（模型类）

| 族 | 协议类型 / 路由（能力级） | Provider 端口 | 计量单位 | 费用上界规则 | 结算依据 | 资源作用域 | 流式 | 旧系统证据 |
|---|---|---|---|---|---|---|---|---|
| text_completion | `completion::{Request,Response,Chunk}`；`POST /v1/completions` | `CompletionProvider`，否则桥接到 chat | tokens（同 §6.4） | 同 chat：输入上界 + `max_tokens × n × best_of` | 同 chat | model_group | SSE；提交点 = 首个非空 `text` | `proxy_server.py:12971` |
| images 生成 | `images::GenerateRequest`；`POST /v1/images/generations`（含 Azure 部署路径别名 `/openai/deployments/{m}/images/generations`） | `ImagesProvider::generate` | `ImageCount{size,quality}` 或 `ImagePixels`；token 计价模型为 `input_text/input_image/output_image` tokens；`partial_images` 额外输出 token | `n × 单价(size, quality)`；`size=auto` 或 quality 缺省取该模型价格表中最大档；token 计价按适配器的"尺寸×质量→输出 token"表，`partial_images` 每张按表加计 | A：响应 `usage` 或 `data` 条目数；无 usage 的按实际返回图片数 × 单价，标 E | model_group | `stream=true`（gpt-image）SSE：`image_generation.partial_image` 为内容事件；中断按已交付 partial 数 P | `cost_calculator.py:2823-2899` |
| images 编辑 | `images::EditRequest`（multipart）；`POST /v1/images/edits` | `ImagesProvider::edit` | 同上 + 输入图片 token | 同上 + 输入图片按尺寸换算 token 上界 | 同上 | model_group | 同上 | `image_endpoints/endpoints.py` |
| images 变体 | `images::VariationRequest`（multipart）；`POST /v1/images/variations` | `ImagesProvider::variation` | `ImageCount{size}` | `n × 单价(size)` | A/E | model_group | 无 | `litellm/images/main.py:670-721`（旧 proxy 无路由） |
| audio 转写/翻译 | `audio::TranscriptionRequest`（multipart）；`POST /v1/audio/transcriptions`、`/translations` | `AudioProvider::transcribe` | `AudioInSeconds`；token 计价模型为 `audio_in` + `output_text` tokens | 时长取自容器头（wav/flac/mp3/ogg/m4a/webm 元数据）；无法解析时 = 字节数 ÷ 8 kbps，且不超过 provider 声明的最大时长；token 计价按 provider 声明的"每秒音频 token"换算；输出上界按"每秒最大转写 token"声明 | A：响应 `usage`（seconds 或 tokens）；无 usage 时按解析出的时长 E | model_group | `stream=true` 的转写事件流：`transcript.text.delta` 为内容；中断时输入按完整时长 P | `cost_calculator.py:375-394,2819` |
| audio 语音合成 | `audio::SpeechRequest`；`POST /v1/audio/speech` | `AudioProvider::speech` | `TtsCharacters`；token 计价模型为 `input_text` + `audio_out` tokens | 字符数精确；`audio_out` 上界 = 字符数 × 适配器声明的"每字符最大音频 token" | 字符计价 E（数量由请求确定）；token 计价有 usage 则 A；中断 P（输入全额，输出按已转发字节换算） | model_group | 二进制字节流（chunked），或 `stream_format=sse`；首字节即提交点 | `llm_cost_calc/utils.py:200-213` |
| moderations | `moderations::Request`；`POST /v1/moderations` | `ModerationsProvider` | tokens（目录价格多为 0）+ `requests` | tokens 输入上界 | A | model_group | 无 | `proxy_server.py:13265` |
| rerank | `rerank::Request`；`POST /v1/rerank`、`/v2/rerank` | `RerankProvider` | `RerankQueries`（Cohere search units：每 100 文档 1 单位）或 tokens | 查询数精确；search unit = `ceil(documents / 100)`（Cohere 文档分块规则由适配器声明）；token 计价按 tokenizer 上界 | A：`meta.billed_units.search_units`；否则 E | model_group | 无 | `cost_calculator.py:873,2785` |
| OCR | `ocr::Request`；`POST /v1/ocr` | `OcrProvider` | `OcrPages`、`OcrAnnotationPages`、`OcrCredits`；batch 价格档 | 请求给出 `pages` 时精确；否则 PDF 内联文档解析页数，URL 文档按 deployment 声明的 `max_pages_per_request` | A：`usage_info.pages_processed`；否则按解析页数 E | model_group | 无 | `cost_calculator.py:2590-2676` |
| search | `search::Request`；`POST /v1/search`、`/v1/search/{tool}`、`GET /v1/search/tools` | `SearchProvider` | `SearchQueries{tier}`（`tiered_pricing` 按 `max_results` 分档） | 查询数 × 所选档位单价；`search_free_requests` 不从上界扣减 | E（数量由请求确定），provider 报告查询数时 A | search_tool | 无 | `litellm/search/cost_calculator.py:62-103`，`cost_calculator.py:2455` |
| embeddings | §7.2 | `EmbeddingsProvider` | tokens | 输入上界 | A | model_group | 无 | — |
| generateContent / streamGenerateContent | `gemini::GenerateContentRequest`（新协议族）；`POST /v1beta/models/{m}:generateContent`、`:streamGenerateContent`（Gemini 原生路径，不提供其他前缀的别名） | `GeminiGenerateProvider` 原生；其他 deployment 经 generateContent↔chat 桥接（一跳） | tokens（§6.4 Gemini 行）+ `server_tool_calls{google_search, google_maps}` | 同 chat；`maxOutputTokens` 必须下发 | 同 chat | model_group | SSE/JSON 数组（按 `alt=sse`）；提交点 = 首个含 `parts` 的 candidate | `google_endpoints/endpoints.py:194-325` |
| countTokens（Gemini） | `POST /v1beta/models/{m}:countTokens` | `CountTokensProvider` | 不计费 | — | 不建 operation，只计 rpm（同 §8.2 count_tokens） | — | 无 | 同上 |
| responses input_tokens | `POST /v1/responses/input_tokens` | `CountTokensProvider` 或 Tokenizer | 不计费 | — | 同上 | — | 无 | ep 路由提取 |
| compact | `responses::CompactRequest`；`POST /v1/responses/compact` | `CompactProvider`（按 deployment 声明：OpenAI/Azure 原生默认声明，其他 OpenAI 兼容 Responses 上游显式声明，8.18.4.4）| tokens | 同 responses | 同 responses；产出的加密 item 记录连续性域（§8.3） | model_group | 无 | ep:1412-1480，`litellm/responses/main.py:2587` |
| interactions（同步/流式） | `interactions::CreateRequest`；`POST /v1beta/interactions`（`background=false`） | `InteractionsProvider` | tokens（Gemini 行） | 同 chat | 同 chat | model_group 或 agent | SSE | `google_endpoints/endpoints.py:396-403` |
| vector store search | `vector_stores::SearchRequest`；`POST /v1/vector_stores/{id}/search` | `VectorStoresProvider::search` | `SearchQueries` + 查询 embedding tokens（网关托管型向量库，见 8.18.8） | 查询数精确 + embedding 输入上界 | A/E | vector_store | 无 | `cost_calculator.py:2753` |
| RAG query | `rag::QueryRequest`；`POST /v1/rag/query` | 组合：embedding → vector search →（可选）rerank → 模型 | 各子调用各自单位 | 各子 operation 上界之和，一个准入事务（8.18.8） | 各子 operation 分别结算 | model_group + vector_store | 最终模型调用可流式 | `rag_endpoints/endpoints.py` |
| RAG ingest | `rag::IngestRequest`；`POST /v1/rag/ingest` | 组合：取文档 →（可选）OCR → 分块 → embeddings（fan-out）→ 写向量库 | 同上 | 分块数由文档大小与分块参数确定上界（`ceil(bytes / (chunk_size - overlap))`），每块 embedding 输入 ≤ chunk_size token | 每 part 分别结算 | vector_store + embedding model_group | 无 | 同上 |
| realtime HTTP 辅助 | `POST /v1/realtime/client_secrets`、`/calls`、`/transcription_sessions` | `RealtimeProvider` | 不计费（会话本身经 WebSocket 计费） | — | 只计 rpm | — | — | `realtime_endpoints/endpoints.py:237,383,542` |

**`/v1/realtime/calls`（WebRTC SDP 交换）**：旧系统该路由的装饰器上没有 `user_api_key_auth`（8.18.0），新系统必须认证。WebRTC 媒体流由客户端直连 provider，网关看不到 `response.done`，无法逐回合结算。**[设计方决定]** 该路由只对 deployment 显式开启 `webrtc_allowed` 的模型组开放，开放时按"每次 call 一次准入"，上界 = deployment 声明的 `max_call_seconds` × 音频单价 + 会话最大输出，结算依据 E（按上界的 `safety_factor` 结算），需要精确计费的组织不开启此能力。附录 A 中该项按此方案验收。

##### B. Session 形态

| 族 | 路由 | 端口 | 每回合计量 | 回合上界 | 结算依据 | 会话限制 |
|---|---|---|---|---|---|---|
| realtime（OpenAI/Azure/xAI 等） | `GET /v1/realtime?model=`（WebSocket upgrade）、`/v1/live/sessions` | `RealtimeProvider::connect` 返回双向流 | `response.done.usage`（text/audio in/out、cached）；转写 `input_audio_transcription.completed.usage`（tokens 或 seconds）；`input_cost_per_text_message`（xAI 按消息计价） | 8.18.5.3 | 回合结束 A；断开 P；无响应字节崩溃 U | 总时长默认 60 min（OpenAI 会话上限同量级，可配），idle 默认 10 min，回合数上限可配 |
| Gemini Live / Vertex Live | `/vertex_ai/live`、`/v1/live/sessions`（按 deployment 映射） | 同上（Gemini Live 适配器） | `usageMetadata`（turnComplete 时） | 同上 | 同上 | 同上 |
| WebSocket `/v1/responses` | `GET /v1/responses`（WebSocket upgrade，`?model=` 或首帧） | `ResponsesProvider`（每回合是一次 Responses 调用） | 同 responses | 同 responses（每帧独立 Call 规则） | 同 responses | 时长 60–7200s，默认 3600s（沿用 ep:1983-1990） |
| WebSocket passthrough | `/openai/{path}`（ws）、`/deepgram/v1/listen`、`/anthropic/ws` | passthrough 会话 | Deepgram：音频秒数；OpenAI/Anthropic：按协议解析的回合 usage | deployment 声明的回合/时长上界 | 可解析 A，否则 E | 同 realtime |

##### C. Resource 形态

| 族 | 路由 | 托管资源 kind | 放置（1:N） | 计量 | 备注 |
|---|---|---|---|---|---|
| files | `POST/GET /v1/files`、`GET/DELETE /v1/files/{id}`、`GET /v1/files/{id}/content`（`/{provider}/v1/files` 别名映射为"放置到该 provider 的 deployment"） | `file` | 请求 `target_model_names`（沿用旧字段语义）或 model_group 列表 → 每组内全部具备 files 能力的 deployment；未指定时为 team 默认文件组 | rpm；存储时长（OpenAI 文件不单独收费时价格为 0） | content 下载按"任一 active 绑定"读取并流式返回 |
| vector stores | `POST/GET /v1/vector_stores`、`GET/POST/DELETE /v1/vector_stores/{id}`、`/v1/indexes` | `vector_store` | 单个 deployment（向量库不跨 provider 复制）| `StorageGbDays`（`vector_store_cost_per_gb_per_day`，8.18.7.5） | search 见 A 表 |
| vector store files | `/v1/vector_stores/{id}/files[...]`（含 `/content`） | `vector_store_file`（父资源 vector_store） | 跟随父资源 | 导入处理为 provider 异步：状态由 Resource GET 刷新，不计费；网关托管型向量库的 embedding 走 RAG ingest 计费 | 引用的 file 必须在同一 deployment 上有绑定，否则先在该 deployment 上补建 file 绑定（需要内容：仅当 file 仍有 active 绑定可读取时，经网关流式复制） |
| assistants、threads、messages | `/v1/assistants[...]`、`/v1/threads[...]`、`/v1/threads/{id}/messages` | `assistant`、`thread`、`thread_message` | 单个 deployment；thread 与其 assistant 必须同 deployment | rpm | runs 见 D 表 |
| containers、container files | `POST/GET /v1/containers`、`GET/DELETE /v1/containers/{id}`、`/v1/containers/{id}/files[...]` | `container`、`container_file` | 单个 deployment | 创建按 `CodeInterpreterSessions` 计价（`code_interpreter_cost_per_session`），以 Call 规则准入与结算（创建成功 A，失败 Z） | 旧所有权：`container_endpoints/ownership.py:229-277` |
| evals | `POST/GET /v1/evals`、`GET/POST/DELETE /v1/evals/{id}`、`POST /v1/evals/{id}/cancel`（旧系统均为对 OpenAI Evals API 的透传，模型取自 header `x-litellm-model` > query `model` > body `model`，provider 默认 `openai`；网关不计费、无所有权校验；`litellm/proxy/openai_evals_endpoints/endpoints.py:27-577`） | `eval` | 单个 deployment | rpm | runs 见 D 表；旧系统另有 `GET/DELETE /v1/evals/{id}/runs/{run_id}`（:770、:946，附录 A.2 已列），按 `eval_run` 子资源随父 `eval` 的绑定放置；新系统按 8.18.7.4 增加所有权校验（旧系统缺失，属有意收紧）；状态字面量以 provider 响应为准（旧类型写作 `cancelled`，`litellm/types/llms/openai_evals.py:201,332,403`；OpenAI 为 `canceled`），网关不改写 |
| skills | `POST/GET /v1/skills`、`GET/DELETE /v1/skills/{id}` | `skill` | 单个 deployment（Anthropic） | rpm | 旧系统：`custom_llm_provider=anthropic`（默认）为纯透传，无所有权；`custom_llm_provider=litellm_proxy` 的 DB 托管 skills 在 `LiteLLM_SkillsTable.created_by` 记录主所有者范围（user > team > org > key），读写按所有者范围校验，无身份调用者拒绝创建（`litellm/llms/litellm_proxy/skills/handler.py:75-90,126-135,178,192`，`litellm/litellm_core_utils/resource_ownership.py:17-93`）。新系统对两类 skill 统一按 8.18.7.4 校验，托管类沿用"不存在与跨租户同一 404"的规则 |
| 作业类查询 | `GET /v1/batches[/{id}]`、`GET /v1/fine_tuning/jobs[/{id}]`、`GET /v1/videos[/{id}]`、`GET /v1/videos/{id}/content`、`GET /v1/videos/characters/{id}`、`GET /v1beta/interactions/{id}`、`DELETE /v1beta/interactions/{id}` | 对应作业的托管资源 | — | rpm | GET 不结算（旧 interactions 也规定 GET 不计费，`litellm/interactions/background_cost_polling.py:1-40`）；读取到终态时只"唤醒"轮询者，不在请求线程内结算 |

##### D. AsyncJob 形态

| 族 | 创建路由 | 计量 | 上界 | 终态结算 | 最长时限（默认，可配） |
|---|---|---|---|---|---|
| batches（provider 执行） | `POST /v1/batches`、`POST /v1/batches/{id}/cancel` | 各行 tokens，按 `*_batches` 价格档 | 上传时保存的 `batch_input_bounds`（8.18.6.4）× 创建时 price_version 的 batch 价格 | 读取 output file（及 error file）逐行求和：completed/cancelled/expired 均 A（provider 对已完成的行计费）；`failed`（校验失败，无输出行）Z | `completion_window` + 24h |
| batches（网关执行） | 同上，deployment 无 batch 能力时 | 每行一个 part operation（`part_index` = 行号） | 每行一个上界，创建时一个准入事务批量预占 | 每行按 Call 规则独立结算；作业 operation 本身为零费用父记录 | 同上 |
| fine-tuning | `POST /v1/fine_tuning/jobs`、`.../cancel` | `TrainingTokens`（`trained_tokens`）；需要价格覆盖 `training_cost_per_token`（目录无此字段） | `训练文件 token 上界 × n_epochs`（`n_epochs=auto` 时取 provider 声明的最大 epoch 数） | succeeded A；cancelled 以 provider 报告的 `trained_tokens` A，缺失则 P（按已完成 epoch 比例 × 上界）；failed 未开始训练 Z | 7 天 |
| video 创建/remix/edits/extensions | `POST /v1/videos`、`/v1/videos/{id}/remix`、`/v1/videos/edits`、`/v1/videos/extensions`、`POST /v1/videos/characters` | `VideoSeconds{resolution}`、`VideoInputSeconds` | 请求的 `seconds` × 分辨率单价；未给 seconds 取模型最大时长 | completed 按实际 `seconds` A；failed 按 deployment 声明的 `failed_job_billing = charged | free` 结算（**[设计方决定]**）：`charged` → A（对等旧系统"创建时一次性计价、不看状态"，`litellm/cost_calculator.py:1885-1933`），`free` → Z；视频类 deployment 必须显式声明，**默认 `charged`**（保守，不低估支出）。provider 计费条款不由代码可证，由运维按公开文档配置为 `free`，网关不内置 provider 契约表 | 6 小时 |
| eval runs | `POST /v1/evals/{id}/runs`、`.../runs/{run_id}`（取消） | run 的 `per_model_usage` tokens | 数据源行数 × 被测模型的 `max_completion_tokens` + 输入上界；无法界定时硬预算拒绝 | completed/canceled A（`per_model_usage`；终态字面量为 provider 原样，`canceled`/`cancelled` 均识别，网关不改写）；failed 有 usage 则 A，否则 Z | 24 小时 |
| assistants runs（非流式） | `POST /v1/threads/{id}/runs`、`POST /v1/threads/runs` | run `usage` tokens | thread 上下文容量上界 + `max_completion_tokens`（必须下发；未设置时硬预算拒绝） | `completed/failed/cancelled/expired/incomplete` 读 `run.usage` A；`requires_action` 视为阶段性终态：先按当时 usage 结算本 operation，`submit_tool_outputs` 开启新 operation（`part_index`+1） | 1 小时 |
| assistants runs（`stream=true`） | 同上 | 同上 | 同上 | 按 Call 形态流式处理：`thread.run.completed` 的 usage A，中断 P | — |
| interactions `background=true` | `POST /v1beta/interactions`、`POST /v1beta/interactions/{id}/cancel` | tokens | 同 chat；agent 型 interaction（如 deep research）用 deployment 声明的最大费用上界 | 终态（含 `requires_action`，沿用旧规则）读 usage A | 24 小时 |

#### 8.18.4 Responses 扩展

##### 8.18.4.1 background 模式 **[设计方决定：只由网关执行]**

旧系统有网关执行与 provider 原生两条路径（8.18.0）。新系统所有 provider 都以 `store=false` 调上游（§8.15），provider 原生 background 需要上游 `store=true`，与已决定的"网关自存"冲突，因此只保留网关执行。对客户端的能力（创建即返回、轮询、流式读取与续传、取消）完整对等，并修复旧网关路径的两个缺陷：cancel 不终止上游、状态只存在 Redis 中。

- **约束**：`background=true` 要求 `store=true`（否则 400 `background_requires_store`，与 OpenAI 语义一致）；team `store_policy=force_false` 时 background 请求 400。
- **执行归属**：接收请求的实例完成 §4.2 第 1–5 步（准入失败直接返回 4xx，不返回 id，沿用旧行为 ep:396），在 `responses` 表插入状态为 `queued` 的行（background 资源在生成期间物化为行，不再是派生状态），与准入同一事务提交后返回 `queued` 封装。随后本实例在后台任务中执行第 6–9 步：以 `stream=true` 调上游（客户端断开不影响执行），执行者持有该 operation 的 PG 租约（§8.7 的 lease generation），租约即执行权。每个实例的在途 background 数受 `max_background_executions` 限制（默认 256），超限时创建请求 429；并发许可在整个执行期间持有并续约。
- **部分输出持久化**：网关为每个下发事件分配单调 `sequence_number`，事件经输出插件检查后追加到 `response_events(response_id, seq, event_type, payload_enc, created_at)`，按 250ms 或 64 个事件批量插入（team DEK 加密）。执行者崩溃最多丢失最后一个批次，这部分事件也从未对外宣告。状态 `in_progress` 在首个内容事件写入的批次中更新。完成时在结算事务中写 output_items、response_envelope 与终态，并删除该 response 的 `response_events`（终态后读取统一从资源行返回）。
- **轮询 GET**：`GET /v1/responses/{id}` 对生成中的 background 资源返回 `queued`/`in_progress` 及由已持久化事件折叠出的部分 output。授权校验与 §8.15 相同。
- **流式读取与续传**：`GET /v1/responses/{id}?stream=true&starting_after=N` 任一实例都可服务：先从 PG 读 `seq > N` 的事件，再进入跟随状态。执行者每次批量插入后在 Redis 发布 `lgw:bg:{response_id}` 唤醒消息（只含最大 seq，不含正文），跟随者收到后从 PG 读取增量；Redis 不可用时退化为每秒查询 PG。Redis 只做唤醒，不承载事件正文。资源已终态时按完整事件序列从资源行重放（重放事件由 output_items 重建，序号与原始流一致，因为 seq 随 item 一起保存）。
- **取消**：`POST /v1/responses/{id}/cancel` 只对 background 资源有效（非 background 的生成中资源返回 400，与 OpenAI 一致；已终态返回当前封装，幂等）。事务内设置 `cancel_requested_at` 并 `pg_notify('litellm_bg_cancel', response_id)`，执行者收到后取消上游流，按 `PartialEvidence` 结算，状态 `cancelled`。执行者 10s 内未响应（崩溃或网络分区）时由恢复任务按租约规则处理：operation 转 uncertain（不能证明上游已停止），资源状态 `cancelled`，`incomplete_details`/错误中注明 `cancellation_unconfirmed`。
- **执行者丢失**：租约过期被接管时上游流不可接续（上游 `store=false`）。operation 按 §8.7.1 转为 `uncertain`，资源状态转 `failed`（`error.code = gateway_execution_lost`），已持久化的事件折叠为部分 output 保留可读。
- **优雅停机**：SIGTERM 后不再接受 background 创建，在途执行在 `shutdown_grace` 内继续；到期仍未完成的，主动取消上游并按 `PartialEvidence` 结算，状态 `failed`（`error.code = gateway_shutdown`）。新设计不提供跨实例的执行迁移，因为上游流不可迁移。
- **计费**：background 执行由网关持有，与同步流式调用相同，走 `dispatched` + 租约，不使用 `async_pending`（`async_pending` 只用于由 provider 持有执行、网关只能轮询的作业）。长时间执行按 §8.7 的 TTL/5 续约。
- **保留**：background 资源的保留期与 §8.15 相同；`queued`/`in_progress` 不受保留期清理影响。

##### 8.18.4.2 `GET /v1/responses/{id}/input_items`

由网关从 `input_snapshot`（item hash 列表）读取，支持 `after`、`before`、`limit`（1–100，默认 20）、`order`（默认 desc）、`include`。授权与 404 规则同 §8.15；store=false、已删除、过期一律 404。生成中的资源同样可读（input 已冻结）。只计 rpm，不建 operation。

##### 8.18.4.3 WebSocket `/v1/responses`

Session 形态。连接建立前完成认证（沿用 ep:2715-2745 的"先认证后 accept"），会话持有一个并发许可。每个 `response.create` 帧是一个回合，回合内完整执行 Call 形态的第 2–9 步（解析、插件、准入、路由、调用、结算、可选保存资源），`part_index` = 帧序号，各回合独立结算。被准入或插件拒绝的帧不发上游、不计费，旧系统对拒绝帧写失败行（ep:2508）的做法在新系统中由 UsageEvent `status=rejected`、金额 0 的审计记录承担。回合内 `previous_response_id` 与 §8.15 相同。会话内模型由首帧固定，后续帧或插件不能更换模型组（沿用 ep:2295）。同一连接内回合串行，回合进行中收到新的 `response.create` 时返回 `error` 事件（`conversation_already_has_active_response`）。

##### 8.18.4.4 compact

见 8.18.3 A 表。`CompactProvider` 是**按 deployment 声明**的能力：OpenAI/Azure Responses 默认声明；其他 OpenAI 兼容 Responses 上游由 deployment 显式声明开启——旧系统对继承 `OpenAIResponsesAPIConfig` 的 15 个 provider 原样转发 `{api_base}/compact`（`litellm/llms/openai/responses/transformation.py:1354-1356`；azure_ai Foundry agent 与 BigModel 明确拒绝）。未声明的 deployment 返回 400，不做网关侧摘要替代——旧系统同样没有替代实现，无 Responses 配置的 provider 直接报 `COMPACT responses is not supported for {provider}`（`litellm/responses/main.py:2721`），无需补充对等设计。`/v1/messages` 的 `compact_20260112` polyfill 属于 Messages 管道，不在本节范围。

##### 8.18.4.5 状态补充

`Response` 状态含 `queued`、`cancelled`，background 资源在生成期间物化为行（§6.6）。

##### 8.18.4.6 conversation 对象

旧 proxy 没有 `/v1/conversations` 路由（8.18.0），conversation 资源 API 不在对等范围内。**[设计方决定，经用户授权代决 2026-11-01]** 已核实旧系统会透传：`litellm/responses/main.py` 的 `provider_stores_the_conversation()` 对由 provider 保存会话的模型（OpenAI 系）原样转发 `conversation`。新系统按对等支持：带 `conversation` 的请求只路由到其 provider 声明支持会话存储的 deployment，此时该请求以 provider 存储模式调用上游（不与网关自存历史组合，`previous_response_id` 与 `conversation` 同时出现返回 400）；网关在 `provider_conversations` 表记录 `conversation_id → (team, owner, credential)`，后续同一 conversation 的请求按该 credential 的连续性域路由（§8.3），不做跨域 fallback；目标 deployment 不支持会话存储时返回 400 `conversation_not_supported`。

#### 8.18.5 Realtime 会话计费

不采用"会话开始时预占一个会话上界"：会话上界无法给出（时长与回合数不受限），长会话会长期占用大额预占；也不沿用旧系统在会话结束时一次性计费的做法，它在崩溃时会丢失整段会话的费用。设计如下。

##### 8.18.5.1 会话只持有并发许可

建立会话时：认证 → 解析目标模型组并授权 → Redis 准入（rpm 计 1、并发许可 1，按 TTL/3 续约）→ 路由选定 deployment（会话内不更换）→ 连接上游。会话本身**不建 operation、不预占预算**。

##### 8.18.5.2 回合即 operation，预先武装 **[设计方决定]**

- **回合窗口**：一个 operation 覆盖"从上一回合结束到本回合 `response.done`"之间上游可能计费的全部内容（输入音频、文本、转写与本回合输出）。`part_index` 由会话持有者在进程内单调分配（同一 session request_id 只由一个实例持有，重连是新会话，因此无需 PG 序列）。
- **预先武装**：上游可能自行开启回合（server VAD 自动回复），网关不能事后补意图。因此会话建立后立即准入并 dispatch 回合 0 的 operation；每当回合 N 结束，**同一 PG 事务**完成：结算 N、准入并 dispatch N+1（合并为一次提交，§10）。上游任何时刻开始的回合都已有已提交意图。
- **网关控制回合开始**：对支持关闭自动回复的上游，网关注入 `session.update`（`turn_detection.create_response=false`，旧系统 guardrail 已用同一手段，`realtime_streaming.py:1214-1220`），在收到 `input_audio_buffer.committed` 后由网关代发 `response.create`；需要转写 guardrail（§8.20 `realtime_input_transcription`）时在代发前执行检查。对不能关闭自动回复的上游，仅依赖预先武装。
- **硬预算不足**：结算 N 后准入 N+1 失败时，网关向客户端发送 `error` 事件（`insufficient_quota`）并关闭会话；此时上游不再有已武装窗口，必须先关闭上游连接再关闭客户端连接，避免出现无意图的计费回合。
- **窗口上限**：回合窗口最长 `max_turn_window`（默认 5 分钟）。长时间只上传音频而不产生回合（转写会话或长时间说话）时，窗口按时关闭：以已观测的转写 usage 结算（A），无 usage 时 E（按已转发的输入音频秒数 × 单价），然后武装下一窗口。
- **转写会话**：`intent=transcription` 时每个 `conversation.item.input_audio_transcription.completed` 结束一个窗口（usage 为 tokens 或 seconds）。

##### 8.18.5.3 回合上界

`input_bound = 会话上下文容量上界`（模型 `max_input_tokens`，按 text/audio 中较高的单价计价）+ `窗口时长上限 × 每秒音频 token 上限 × 音频输入单价` + `transcription_bound`（窗口时长 × 转写单价）；`output_bound = max_response_output_tokens × 输出单价最高者（audio_out）`。网关强制在会话上设置 `max_response_output_tokens`（客户端未设置或设为 `inf` 时，取 deployment 声明的上限；硬预算作用域下若 provider 不支持此限制则拒绝建立会话）。

##### 8.18.5.4 结算与断开

| 情形 | 结算 |
|---|---|
| `response.done` 带 usage | A |
| `response.done` 的 status 为 `cancelled`（客户端 `response.cancel`）且带 usage | A |
| 客户端断开，回合进行中 | 取消上游，按 P：已观测 input（若上游已报告）+ 已转发 output（音频按字节换算 token）× safety_factor |
| 客户端断开，无进行中回合 | 当前已武装窗口：有转写 usage 则 A；无任何上游计费事件则 Z（证据：窗口内未观测到 `response.created` 与转写事件，且上游连接由网关主动关闭） |
| 上游断开或错误 | 同"回合进行中/无进行中回合"两行，按观测到的事件选择 |
| 实例崩溃 | 已武装与进行中的窗口 operation 由恢复任务转为 uncertain（保留预占） |
| 会话时长/idle/回合数到达上限 | 先发 `error` 事件，再按"客户端断开"两行结算 |

##### 8.18.5.5 会话状态

见 §6.6 的 `RealtimeSession` 与 `SessionTurn`。

#### 8.18.6 异步作业

##### 8.18.6.1 数据

`async_jobs`：`job_id`（网关 id，同时是托管资源 id）、`kind`、`operation_id`（唯一）、`team_id`、`owner`、`deployment_id`、`provider_job_ref`（team DEK 加密）、`state`、`provider_status`、`next_poll_at`、`poll_owner`、`poll_generation`、`poll_lease_until`、`deadline_at`、`cancel_requested_at`、`last_error`、`created_at`、`finalized_at`。

##### 8.18.6.2 状态机（operation 与作业两层）

operation 层的迁移见 §8.7.1。作业层（`AsyncJob`，§6.6）：

```
submitting --provider_accepted--> running
submitting --submit_failed------> failed_to_submit        (operation: settle Z 或 U，见下)
running --poll(non-terminal)----> running
running --cancel_requested------> cancelling               (调用 provider cancel；provider 已终态时直接 finalizing)
cancelling --poll(non-terminal)-> cancelling
running|cancelling --poll(terminal)--> finalizing
finalizing --finalize_ok--------> finished                 (operation: async_job_finished(basis))
finalizing --finalize_failed----> finalizing               (重试取 output，计入 deadline)
running|cancelling|finalizing --deadline_passed--> timed_out (operation: async_job_timeout -> uncertain)
running|cancelling --poll(NotFound)--> lost                (operation: async_job_lost -> uncertain)
```

- 提交阶段：operation 先 `dispatched`，`submit` 返回明确拒绝错误时按契约表 Z；超时或连接中断无响应时 U（上游可能已建立作业，作业 id 未知，不能自动重试，避免重复建立付费作业）。
- `submit` 成功后，**同一事务**完成 operation `dispatched → async_pending` 与 `async_jobs` 插入（`BillingService::accept_async`），提交后才向客户端返回作业对象。提交失败或结果不明时，按 operation_id 查询；若事务未提交，operation 仍为 dispatched，由普通恢复转 uncertain，记录已知的 `provider_job_ref` 作为核对证据（写入 operation 的上游关联信息），人工核对可直接定位作业。

##### 8.18.6.3 轮询归属与 fencing **[设计方决定]**

- 轮询**不选主**，多实例并行领取：`SELECT … FROM async_jobs WHERE state IN (…) AND next_poll_at <= now() AND (poll_lease_until < now()) ORDER BY next_poll_at FOR UPDATE SKIP LOCKED LIMIT n`，领取时 `poll_generation += 1`、`poll_owner = 本实例`、`poll_lease_until = now() + poll_lease`（默认 2 分钟）。
- 所有作业写入（状态推进、结算）带 `WHERE poll_generation = $mine`；结算事务内锁定 `async_jobs` 行与 operation，generation 不匹配即回滚。旧持有者迟到的写入因此被拒绝。结算本身另受 operation 终态幂等保护（重复结算返回已有结果）。
- 轮询间隔按 kind 指数退避：初始 30s，上限按 kind（batch 10 min、video 30s→2 min、fine-tune 10 min）；读取 GET 在资源侧看到终态时把 `next_poll_at` 设为 now（只唤醒，不在请求线程内结算）。
- 每次轮询的上游调用使用作业所属 deployment 的凭证；凭证失效（401/403）计入 `last_error` 并告警，不改变计费状态，直到 deadline。
- provider 侧 webhook（OpenAI webhooks 等）**不**作为结算依据，只作为唤醒信号，避免伪造回调触发结算。

##### 8.18.6.4 batch 硬预算上界在上传时计算并保存 **[设计方决定]**

- `purpose=batch` 的文件上传在流式转发的同时逐行解析 JSONL（tee 到解析器）：校验每行 `custom_id` 唯一、`method`、`url` 属于允许的端点、`body.model` 可解析为调用方有权访问的模型组；统计行数（上限 50,000，沿用 `max_batch_file_records` 语义，可配）。
- 每行计算**与价格无关的数量上界**：输入 token 上界（按目标模型组的 tokenizer；无可信 tokenizer 时按"字节数 ÷ 该 tokenizer 族声明的每 token 最小字节数"的保守换算，不使用平均值）、输出上界 = `body.max_tokens`/`max_completion_tokens`/`max_output_tokens` × `n`（缺失时取模型 `max_output_tokens`，硬预算作用域下使用此值，且该行在执行时必须下发同样的上限）、embeddings 无输出。
- 结果写 `batch_input_bounds(file_id, endpoint, model_group_id, line_count, input_token_bound, output_token_bound, image_units_bound, computed_with)` 按模型组聚合，与文件托管资源同一事务提交。存数量不存金额，避免上传与建批之间价格版本变化。
- `POST /v1/batches` 时：读取 `batch_input_bounds`，用当次 `price_version` 的 batch 价格档（`*_batches`，缺失时按标准价，记录 `price_tier_fallback`）计算金额上界，硬预算事务预占。没有 `batch_input_bounds`（文件不是经新网关上传，或上传时不是 batch 目的）时，硬预算作用域拒绝建批，软预算作用域按行数 × 模型最大上下文的保守值预占。
- Redis 侧 tpm/tpd：建批时按数量上界一次性计入（沿用旧 `batch_rate_limiter.py:761` 的"整批原子计入"语义）；可选的长期额度 `batch_enqueued_token_limit` 作为 `LimitPolicy` 的一种 PG 作用域额度（数量额度，与金额预算并列），终态时按实际行数释放差额。

##### 8.18.6.5 取消

`POST …/cancel` 在 PG 中设置 `cancel_requested_at`（幂等），由当前或下一个轮询者调用 provider cancel；不在请求线程内等待 provider 终态，立即返回 provider 的 cancel 响应（状态 `cancelling`）。已终态作业返回 409 `job_not_cancellable`（OpenAI 对已完成 batch 的取消返回错误，保持一致）。取消不释放预占：provider 对已完成部分照常计费，由 finalize 结算后释放差额。

##### 8.18.6.6 时限

`deadline_at = 接受时间 + kind 的最长时限`（8.18.3 D 表）。到期且未 finalize 时：operation `async_job_timeout → uncertain`，作业 `timed_out`，告警；之后若轮询仍能取得终态与用量，通过 `submit_evidence` 把 uncertain 转 settled（§8.7.1 已有迁移），作业转 `finished`。因此 timed_out 作业仍以低频（每 6 小时）继续轮询，直到 provider 侧资源保留期结束或人工核对。

##### 8.18.6.7 级联规则（含 async_pending）

| 删除对象 | 存在 reserved/dispatched/uncertain/async_pending operation 时 | 存在 active 托管资源时 |
|---|---|---|
| key 吊销 | 允许；在途与 async_pending 作业继续，结算到原 operation 固定的作用域与周期 | 资源保留，归属仍为 team；创建者为 ServiceAccount 时随之保留 |
| user 删除 | 允许；同上 | 资源转为 team 所有（owner 置为 team_admin 可见），不删除 |
| team 删除 | 409 `CascadeConflict`，除非请求带 `cancel_async_jobs=true`：对 async_pending 作业发起取消并等待全部 finalize 或 timed_out 后转核对；uncertain 必须先人工核对 | 进入 team 删除流程：全部托管资源转 `deleting` 并由补偿任务删除 provider 侧资源，全部 `deleted` 或 `orphaned`（已告警）后才执行 crypto-shred（§8.16 延迟 crypto-shred） |
| org 删除 | 同 team，逐 team 执行 | 同 team |
| deployment 删除 | 409，若存在 async_pending 作业或 active 绑定；管理员可先禁用（禁用不影响轮询与资源访问） | 同左 |
| credential 删除/替换 | 替换允许（轮询使用新版本凭证）；删除在被 async_pending 作业或 active 绑定引用时 409 | 同左 |

#### 8.18.7 托管资源

##### 8.18.7.1 数据 **[设计方决定]**

- `managed_resources`：`id`（网关 id，`<kind前缀>-lgw_<ULID>`，随机且不编码任何 provider 信息）、`kind`、`parent_id`（vector_store_file → vector_store 等）、`team_id`、`owner_user_id`/`owner_service_account_id`、`key_id`、`state`、`placement`（目标模型组集合）、`min_bindings`、`purpose`、`metadata`、`bytes`、`created_at`、`expires_at`、`deleted_at`、`version`。
- `managed_resource_bindings`：`(resource_id, deployment_id)` 主键、`provider_resource_id`（team DEK 加密）、`state`（`creating/active/deleting/deleted/failed`）、`attempts`、`last_error`、`updated_at`。
- 不采用旧系统的 base64 编码 id（8.18.0）：它没有完整性保护，客户端可伪造 provider 资源 id 或 deployment；与 §8.15 来源编码同一理由。代价是每次引用托管资源都要查 PG，按 `(team, id)` 缓存于进程内（TTL 30s，删除/状态变更经 §8.12 通知驱逐）。

##### 8.18.7.2 状态机（`ManagedResource`，§6.6）

```
creating --all required bindings active (>= min_bindings)--> active
creating --bindings < min_bindings after upload ends-------> deleting   (补偿：删除已建绑定)
active --DELETE / 过期 / team 删除-----------------------> deleting
deleting --all bindings deleted or provider 404----------> deleted
deleting --重试达到上限仍有绑定未删除-------------------> orphaned (告警)
orphaned --补偿任务后续删除成功-------------------------> deleted
orphaned --管理员确认放弃（billing:resolve 权限）--------> deleted   (审计记录残留的 provider 资源)
```

- `min_bindings` 默认 = placement 中的全部 deployment（与旧系统"上传到全部目标模型"一致）；可按请求设为 `any`（≥1）。
- `creating` 与 `deleting` 期间，引用该资源的推理请求返回 409 `resource_not_ready`；GET 返回网关状态（`processing`/`deleting`）。
- 删除先把资源转为 `deleting` 并立即对客户端隐藏（GET 404），再并发删除各绑定；单个绑定失败不影响其他绑定（修正旧系统中途失败即停止的问题），失败的绑定由补偿任务重试（指数退避，上限 24 次 / 7 天），超过上限转 `orphaned`。
- **补偿任务**（§8.16 新增 `managed_resource_reconcile`，多实例 `SKIP LOCKED` 领取，同 8.18.6.3 的 generation fencing）处理：`creating` 超过 1 小时未完成（上传实例崩溃）→ 转 `deleting`；`deleting`/`orphaned` 的残余绑定；`expires_at` 到期（OpenAI file `expires_after`、vector store `expires_after`）的资源。
- provider 侧资源已不存在（404）视为该绑定删除成功。

##### 8.18.7.3 1:N 引用与路由

推理请求（chat 的 file input、responses 的 `file_id`、batch 的 `input_file_id`、assistants 的 `file_ids`、vector store 的 `file_id` 等）中的托管资源 id 在 §4.2 第 2 步解析与授权，写入冻结请求的"资源引用集"。Router 候选过滤第 ④ 步增加"资源绑定"过滤：只保留对引用集中每个资源都有 `active` 绑定的 deployment；适配器发送前把网关 id 改写为该 deployment 的 `provider_resource_id`；响应中出现的 provider id 再改写回网关 id（未知 provider id 原样返回并告警，不创建隐式资源）。passthrough 中的 id 改写使用同一 `IdRewriter`（对等旧 `pass_through_endpoints/managed_id_rewriter.py`）。

provider 创建出的派生资源（batch output file、video content、fine-tune 结果模型）在 finalize 时登记为新的托管资源（单绑定，`parent_id` = 作业），所有权继承作业。

##### 8.18.7.4 所有权校验

与 §8.15 相同：同一 team，且调用方是创建者（同一 owner user；ServiceAccount 所有的 key 要求同一 ServiceAccount），team_admin 及以上可访问本 team 全部资源；不满足、跨 team、已删除、过期一律 404。列表接口只返回可见资源，分页游标为网关 id。旧系统按 `created_by OR team_id` 判定（hook 中 `can_user_call_unified_file_id`，仅记路径），新系统按上述更严格的规则，同 team 的普通成员不能读取他人的文件内容。**[设计方决定]**

##### 8.18.7.5 存储时长计量

- vector store、container、file（provider 按存储收费时）按 `StorageGbDays` 计量。§8.16 新增每日任务 `storage_meter`：对每个 `active` 资源读取 provider 报告的大小（vector store `usage_bytes`；无法读取时用网关记录的 `bytes`），按 UTC 日写一笔 `accrue`（`OperationRole::StorageAccrual`，request_id = `storage:{resource_id}:{date}`，幂等），结算依据 E。
- 存储费用是已发生的事实，不能拒绝：`accrue` 不做硬预算检查，但计入 settled，越过硬限额后阻止该作用域的新准入并告警。
- 价格字段见 §6.4的目录映射表（`vector_store_cost_per_gb_per_day`、`file_search_cost_per_gb_per_day`）。

#### 8.18.8 附属子调用（attached operations）**[设计方决定]**

旧系统中 guardrail provider 调用、auto_router 的 embedding、语义缓存 embedding 都会产生费用并归属触发它的请求（8.18.0）。新系统把它们作为同一 request_id 下的**附属 operation**：

- **计划冻结**：§4.2 第 2 步冻结请求时同时冻结"附属计划"：本请求会触发的付费 guardrail（按挂载解析结果与执行模式）、智能路由的 embedding、语义缓存的 embedding、RAG 子调用。每项分配确定的 `slot`（按 guardrail 挂载顺序、固定的角色顺序编号），重放同一请求得到同一 slot。
- **批量准入**：主调用与全部附属 operation 在**一个**准入事务中建立并预占（`AdmissionBatch`）。智能路由在准入时尚未选定模型组，主调用的上界取路由表中全部候选模型组上界的最大值；路由完成后若实际上界更小，结算时自然释放差额，不额外往返。语义缓存命中时主 operation 走 `cache_hit_settle`（零费用），缓存 embedding 的附属 operation 照常结算。
- **派发**：附属 operation 在**实际调用前**必须是 dispatched。前置类（智能路由 embedding、语义缓存 embedding、pre_call guardrail）在一个 dispatch 事务中批量派发（有前置附属时新增 1 次 PG 提交）；during_call 与 post_call guardrail 与主调用在同一个 dispatch 事务中派发。因故未实际调用的已派发附属 operation（例如主调用失败使 post_call 不再执行）在最终结算中以 Z 结算，证据为"进程内确认未调用"；进程崩溃时这些 operation 与主调用一起转 uncertain（上界小，影响有限）。
- **改写后重新界定**：pre_call guardrail 改写请求后，主调用上界重新计算；变大时执行 `rebound`（硬预算不足则 402，已执行的 guardrail 照常结算）。
- **结算**：全部附属 operation 与主调用在同一结算事务中结算，各自产生 UsageEvent（`role`、`parent_operation_id`）。guardrail 的费用按 `guardrail_cost_per_unit` 计价（单位为 `GuardrailUnits{unit}`）；`guardrail_cost_in_spend=false` 对应 `ChargePolicy::MeteredOnly`：记录 UsageEvent 与金额，但不计入预算账户与 spend rollup 的计费金额（rollup 另有 metered_only 列供展示）。
- **资源归属**：guardrail 计入 `(guardrail, guardrail_id)` 资源维度；智能路由与语义缓存 embedding 计入其 embedding 模型组的 `model_group` 维度，不计入主调用的模型组预算。旧系统把 guardrail 费用加到主请求 `response_cost`（`litellm_logging.py:7613-7617`），新系统在请求级聚合（按 request_id）中保持同样的总额，只是拆成独立事件。
- **流式中的 guardrail**：during_call 或逐 chunk 检查的 guardrail 在一次请求中可能被调用多次，仍是**一个**附属 operation，其上界按"主调用输出上界换算的最大检查次数 × 单次单位上界"计算（例如 Bedrock 文本单位 = 每 1000 字符 1 单位）。
- 附属 operation 的 UsageEvent 明细按 §6.4 的 `UsageDetail` 记录：模型调用（LLM 型 guardrail、智能路由分类器与 embedding、语义缓存 embedding、compaction）为 `Llm`，按单元计价的 guardrail 为 `Service`（`GuardrailUnits`）；`role` 与 `origin` 标明来源。
- **运行中才产生的子调用**（LLM tool bridge 的后续轮次、MCP sampling、harness 回调）无法在第 2 步冻结：前者是同一 request_id 下递增的 `part_index`，后两者是独立请求，UsageEvent 以 `parent_request_id` 关联父请求；它们同样执行完整准入与结算，不绕过硬预算。

#### 8.18.9 Passthrough

- **provider passthrough**（`/{provider}/{path}`，附录 A.2 Passthrough）：Call 形态（HTTP）或 Session 形态（WebSocket）。凭证由网关注入，客户端的认证头被剥离；请求中的托管资源 id 经 `IdRewriter` 改写。路由能力 = "该 provider 的 passthrough"，模型组从请求中解析（可解析时）以便授权与预算。
- **用量解析**：每个 provider 的 passthrough 适配器声明可解析的路径与解析器，对等旧系统 `llm_provider_handlers/` 中的 anthropic、assembly、azure_speech、cohere、comprehend_medical、cursor、deepgram_listen、fal_ai、gemini、openai、tinyfish、transcribe、vertex_ai_live、vertex（逐个读码核实后实现）。可解析 → A（流式按协议聚合，中断 P）；不可解析 → 按端点配置的 `cost_per_request` E。上游在错误响应中报告的费用同样采用（对等 `pass_through_endpoints.py:932-957`）。provider passthrough 中的 batch 创建（旧 anthropic/vertex 处理器写入 batch 轮询表）登记为 AsyncJob。
- **费用上界**：解析器能从请求体得到模型与输出上限（如 Anthropic messages 的 `max_tokens`）时按对应族的上界规则；否则 Unboundable，硬预算作用域拒绝。
- **配置定义的 passthrough**（`passthrough_endpoints` 表，管理 API 维护）：字段 `path`、`target`（URL，经 `UrlPolicy`）、注入头（引用 credential）、`auth`、`cost_per_request`、`max_cost_per_request`、可选用量解析器（JSONPath，对等旧 `jsonpath_extractor.py`）、body 上限、是否允许流式。
  - `cost_per_request` 默认 0（对等旧默认值），上游自报用量优先。
  - 硬预算作用域下要求费用可界定：有 `cost_per_request` 且无解析器时上界即该值；有解析器时必须配置 `max_cost_per_request`。
  - **`auth` [设计方决定]**：旧系统默认 `auth=false`（8.18.0）。新系统默认要求认证；`auth=none` 只允许 platform_admin 创建的全局端点，且不得注入凭证，其请求计入 `platform-system` team、只计 rpm（按来源 IP 限流）。组织级端点必须认证。
  - **匹配优先级**（对等旧 `SafeRouteAdder` 与 `route_priority`，P0-R R1-c 已核实：`P/pass_through_endpoints/pass_through_endpoints.py:3271-3346,3370,3452,3457`，`P/route_priority.py:24-91`）：① 内置路由对同一 path 与任一重叠 method 已存在时，配置项不生效（启动与热更新时返回配置告警，不静默）；② 配置项 path 落在内置通配前缀（如 `/openai/{endpoint:path}`）之内时，配置项优先于该通配（旧 `LITELLM_BUILTIN_PASS_THROUGH_ROUTES_FIRST` 对应的引导配置项保留，默认 false）；③ `methods` 缺省 GET、POST、PUT、DELETE、PATCH；`include_subpath` 时同时匹配 `{path}` 与 `{path}/**`；热更新移除已不在注册表中的配置路由。
- **资源作用域**：`(passthrough, endpoint_id)` 与可解析时的 `model_group`。

### 8.19 callback 集成

> 旧系统路径均相对 `litellm/`（`P/` = `litellm/proxy/`，`E/` = `enterprise/`）。`enterprise/` 下的能力只按行为规范重写，不复制代码（§2.4）。原需确认的端点、凭证与模式已于 P0-R（R1-b）对照参考源 `a713ed6bab` 与第三方 SDK 公开源码核实；参考源无法回答的项标 **[设计方决定]**。

#### 8.19.1 术语与边界 **[设计方决定]**

旧系统把五类东西都叫 "callback"，新系统按职责拆开，避免同一能力两条路径：

| 旧名称类别 | 例子 | 新归属 | 理由 |
|---|---|---|---|
| 平台自身可观测性 | 进程级 `otel`、`prometheus`、`prometheus_services`、`sentry` | `infra-telemetry`（§8.9），只由引导配置开启 | 运维信号，与租户无关，不经 outbox |
| 租户出站集成（logging sink） | langfuse、datadog、s3_v2、generic_api、租户自己的 OTLP 端点 | `infra-integrations-*`，消费 outbox 事件（§8.19.3） | 需要作用域、redaction、可靠投递 |
| FinOps 周期导出 | focus、cloudzero、vantage、mavvrik、ternary | `infra-integrations-finops`，由 §8.16 调度任务从 `spend_rollups` 生成 | 数据源是账本聚合，不是逐请求事件 |
| 请求拦截 hook | anthropic_cache_control_hook、compression_interception、vector_store_pre_call_hook、litellm_agent、code_interpreter_interception、websearch_interception、dynamic_rate_limiter(_v3) | 推理管道插件（§8.6 pre_call/post_call）或准入（§8.2） | 改变请求语义，必须在第 2 步冻结前执行并重新授权 |
| prompt 管理 | dotprompt、gitlab、bitbucket、humanloop、langfuse（prompt 部分） | §8.23 prompt 管理 | 读取模板，不是日志 |
| 告警渠道 | pagerduty、smtp_email、sendgrid_email、resend_email、slack（proxy alerting） | `infra-alerting`（§8.22） | 走告警路由与去重 |
| guardrail 旧名 | presidio、hide_secrets、lakera_prompt_injection、llamaguard_moderations… | §8.20 guardrail 驱动 | 有执行模式与阻断语义 |

旧名称只用于对等核对：`domain::integrations` 中的 legacy 名映射表（由 §8.19.6 的 xtask 生成）把每个旧名称对应到上表的新归属，用于附录 A.3.1 的验收与文档对照。网关不读取旧配置，也不接受旧名称作为配置输入（§2.1）；任意 Python dotted path 的 `CustomLogger` 子类由 `generic_api` webhook 取代（§8.19.9）。

#### 8.19.2 旧系统接受的全部 callback 名称

来源：Literal（`litellm/__init__.py:102-158`）；工厂 `build_custom_logger_compatible_class`（`litellm_core_utils/litellm_logging.py:5366-6063`）；旧式 `set_callbacks`（`litellm_logging.py:5290-5360`）；proxy 专用名（`P/common_utils/callback_utils.py:156-401`）；generic_api JSON 预设（`integrations/generic_api/generic_api_compatible_callbacks.json`，经 `logging_callback_manager.py:184-265`）；别名（`P/proxy_server.py:20901-20911` 的 `_normalize_callback_alias`）。

缩写：SLP = 旧 `StandardLoggingPayload`（`types/utils.py:3863`），新系统对应 `IntegrationEvent`（§8.19.4）；CBL = `CustomBatchLogger`，默认 batch 512 / flush 5s / 队列上限 50 000（`constants.py:95-99`）；"动态"= 支持 key/team 级凭证覆盖（`StandardCallbackDynamicParams`，`types/utils.py:3971`）；"ENT"= 位于 `enterprise/`；"premium"= 代码内有 `premium_user` 检查。新系统"授权"一列给出 §8.17 的处理：`core` 永远可用，其余写 §8.17.4 表 C 的 `FeatureId`（如 `callback.gcs_bucket`），受授权控制。

**A. 追踪（tracing）族**——新实现统一在 `infra-integrations-tracing`，OTLP 类全部复用一个 OTLP 导出器 + 预设（preset），对应旧 `REG:92-101` 与 OTel V2 的 `PRESET_BY_CALLBACK`

| 名称 | 旧实现 | 发送数据 | 协议 / 端点（默认） | 旧批量 | 必需配置与 secret | 动态 | 新授权 |
|---|---|---|---|---|---|---|---|
| otel（别名 opentelemetry） | `integrations/opentelemetry.py`；V2 `integrations/otel/` | span（`Received Proxy Server Request` → `litellm_request` → `raw_gen_ai_request`、guardrail、service span），`gen_ai.*` 属性；可选 OTel metrics/events | OTLP http/protobuf、http/json、gRPC；console | BatchSpanProcessor（SDK 默认） | endpoint、headers、protocol、service_name | 基类否 | core |
| arize | `integrations/arize/` | OpenInference 属性 span | OTLP gRPC `ARIZE_ENDPOINT` 或 HTTP `https://otlp.arize.com/v1`，头 `space_id`、`api_key` | OTel batch | ARIZE_API_KEY、ARIZE_SPACE_ID/KEY、项目名 | 是（api_key、space、采样率、protocol） | core |
| arize_phoenix | `integrations/arize/arize_phoenix.py` | 同上 | OTLP `PHOENIX_COLLECTOR_HTTP_ENDPOINT`（优先）或 `PHOENIX_COLLECTOR_ENDPOINT`；默认 `http://localhost:6006/v1/traces`（HTTP）；`grpc://` 或 `:4317` 判 gRPC；云端 `app.phoenix.arize.com` 必须带 key（`arize_phoenix.py:394-440`） | OTel batch | PHOENIX_API_KEY（`Authorization: Bearer`；本地可选；云端必填）、`PHOENIX_PROJECT_NAME` | 否（凭证）；项目由 key/team 配置 `phoenix_project_name(_override)` 选择，只读认证后的 key/team 配置，不读请求 metadata（`arize_phoenix.py:231-253`）；新系统以 `x-project-name` 头路由 | core |
| langfuse | `integrations/langfuse/`（本 fork 已改为 OTLP 编码） | trace + generation + span；`mask_input/mask_output` 只对 Langfuse 生效 | OTLP HTTP `{host}/api/public/otel/v1/traces`，头 `x-langfuse-ingestion-version`，5xx/408/429 退避 | BatchSpanProcessor，`LANGFUSE_FLUSH_AT/INTERVAL` | public_key、secret_key、host、environment、release、sample_rate | 是（public/secret/host/environment/span_scope/prompt_version） | core |
| langfuse_otel | `integrations/langfuse/langfuse_otel.py` | span | OTLP HTTP `{LANGFUSE_OTEL_HOST}/api/public/otel` | OTel batch | 同 langfuse | 是 | core |
| langsmith | `integrations/langsmith.py` | 由 SLP 构造的 run | POST `{base}/api/v1/runs/batch`（默认 `https://api.smith.langchain.com`） | CBL，`LANGSMITH_BATCH_SIZE`，采样率 | api_key、project、base_url、tenant_id | 是 | core |
| langtrace | `integrations/langtrace.py` | span | OTLP HTTP `https://app.langtrace.ai/api/trace`，头 `x-api-key` | OTel batch | LANGTRACE_API_KEY | 否 | core |
| logfire | Literal 路径：OTLP（`litellm_logging.py:5755`）；旧式：`integrations/logfire_logger.py` | span | OTLP HTTP `{LOGFIRE_BASE_URL}/v1/traces`，`Authorization` | OTel batch | LOGFIRE_TOKEN | 否 | core |
| weave_otel | `integrations/weave/weave_otel.py` | span + weave 属性 | OTLP HTTP `https://trace.wandb.ai` | OTel batch | WANDB_API_KEY、WANDB_PROJECT_ID、WANDB_HOST | 是 | core |
| levo | `integrations/levo/levo.py` | span（API 安全） | OTLP HTTP `LEVOAI_COLLECTOR_URL` | OTel batch | LEVOAI_API_KEY、ORG_ID、WORKSPACE_ID | 否 | core |
| signoz | `litellm_logging.py:5836`；V2 preset | span | OTLP HTTP `{endpoint}/v1/traces`，头 `signoz-ingestion-key` | OTel batch | endpoint、ingestion_key | 是（V2；主机须在 allowlist） | core |
| agentops | `integrations/agentops/agentops.py`；V2 `integrations/otel/presets/agentops.py` | span | 先 POST `https://api.agentops.ai/v3/auth/token`（body `{"api_key"}`，10s）取 JWT，再 OTLP HTTP `/v1/traces`，头 `Authorization: Bearer <jwt>`；旧 V1 默认 `https://otlp.agentops.cloud/v1/traces`（`agentops.py:20`），旧 V2 为 `https://otlp.agentops.ai/v1/traces`（`presets/agentops.py:29`），两者不一致 **[设计方决定]**：端点作为可配置项，预设默认取 V1 值，P5 联调时以厂商文档为准；JWT 首次导出时懒取并在 401 时重取（旧实现永不刷新、取失败静默无认证，新系统不保留） | OTel batch | AGENTOPS_API_KEY、environment、service_name | 否 | core |
| newrelic | `integrations/newrelic/`（agent 事件 + team 指标）；V2 preset | 全局：NR agent 自定义事件；team：Metric API 聚合与预算 gauge | NR agent 协议 / Metric API `/metric/v1` / OTLP（V2） | team 指标 CBL，4xx 丢弃、5xx 重排 | license key、region、app name | 是（受信 callback vars） | core |
| datadog_llm_observability | `integrations/datadog/datadog_llm_obs.py` | LLM Obs span | POST `https://api.{DD_SITE}/api/intake/llm-obs/v1/trace/spans`（头 `DD-API-KEY`），或 agent 模式 `http://{LITELLM_DD_AGENT_HOST}:{LITELLM_DD_LLM_OBS_PORT，默认 8126}/api/intake/llm-obs/v1/trace/spans`（无需 key）；仅 HTTP 202 视为成功（`datadog_llm_obs.py:467-614`） | CBL | DD_API_KEY、DD_SITE（agent 模式不需要）、DD_SERVICE（ml_app，默认 `litellm-server`） | 否（`dd_api_key/dd_site` 动态覆盖仅 `datadog` 日志 sink 支持） | core |
| braintrust | `integrations/braintrust_logging.py` | span 行（**仅成功事件**；旧实现 `log_failure_event` 只调 `super()`，不上报失败，`braintrust_logging.py:389-390`，新系统对等只发成功事件） | POST `{base}/project_logs/{project_id}/insert`，body `{"events":[...]}`；默认 base `https://api.braintrustdata.com/v1`；project 名经 `POST {base}/project` 取 id | 无（逐条） | BRAINTRUST_API_KEY（`Authorization: Bearer`）、BRAINTRUST_API_BASE、project | 否（凭证）；project 旧版取自请求 metadata（`project_id`/`project_name`），新系统只取 key/team 认证配置，不读请求 metadata（防数据外泄）**[设计方决定]** | core |
| opik | `integrations/opik/opik.py` | trace/span JSON | POST `{base}/v1/private/traces/batch`、`/spans/batch` | CBL | api_key、workspace、project | 否 | core |
| mlflow | `integrations/mlflow.py` | span（旧：MLflow SDK `MlflowClient` 的 trace/span API，LiteLLM 侧不读任何 URL/凭证环境变量，`mlflow.py:16-18,248-291`） | **[设计方决定]** 以 OTLP preset 实现：`POST {MLflow tracking server}/v1/traces`（OTLP/HTTP，无 gRPC），头 `x-mlflow-experiment-id`（MLflow 公开文档 `genai/tracing/opentelemetry/ingest`）；不复现 SDK 私有 REST | OTel batch | tracking server base URL、experiment id、认证（Basic：`MLFLOW_TRACKING_USERNAME/PASSWORD`；或自定义静态头）；旧实现无 token 读取 | 否 | core，映射为 otel preset |
| galileo | `integrations/galileo.py` | trace | POST `{base}/v2/projects/{id}/traces`（先 `/login`） | batch_size=1 | api_key 或 username/password、project、log_stream | 否 | core |
| literalai | `integrations/literal_ai.py` | step（GraphQL） | POST `{base}/api/graphql` | CBL | LITERAL_API_KEY | 否 | core |
| deepeval | `integrations/deepeval/` | trace/span | POST Confident AI `/v1/tracing` | 逐条 | CONFIDENT_API_KEY | 否 | core |
| argilla | `integrations/argilla.py` | 由 SLP 转换的数据集记录 | PUT `{base}/api/v1/datasets/{ds}/records/bulk` | CBL，采样率 | api_key、base_url、dataset | 否 | core |
| posthog | `integrations/posthog.py` | `$ai_generation` 事件 | POST `{base}/batch/`（默认 `https://us.i.posthog.com`） | CBL | api_key、api_url | 是 | core |
| traceloop（非 Literal，旧实现已标 DEPRECATED） | `integrations/traceloop.py` | span（Traceloop SDK，`disable_batch=True` **逐 span 同步导出**，`traceloop.py:25-28`） | OTLP HTTP `{TRACELOOP_BASE_URL，默认 https://api.traceloop.com}/v1/traces`；`grpc(s)://` 为 gRPC | 旧：逐 span；新：OTel batch | TRACELOOP_API_KEY（`Authorization: Bearer`）、TRACELOOP_BASE_URL、TRACELOOP_HEADERS（均为 SDK 变量，LiteLLM 侧不读） | 否 | core，映射为 otel preset（endpoint + 头） |
| helicone（非 Literal） | `integrations/helicone.py` | provider 请求/响应 | POST `{HELICONE_API_BASE，默认 https://api.hconeai.com}/oai/v1/log`；模型含 claude（非 vertex）用 `/anthropic/v1/log`，vertex 或 gemini 用 `/custom/v1/log`（`helicone.py:39,160-168`） | 同步逐条 | HELICONE_API_KEY、HELICONE_API_BASE | 否 | core |
| lunary（非 Literal） | `integrations/lunary.py` | start/end/error 事件（经 `lunary.track_event`） | POST `{LUNARY_API_URL，默认 https://api.lunary.ai}/v1/runs/ingest`，头 `Authorization: Bearer <key>`，body `{"events":[...]}`（lunary-py SDK `consumer.py`、`config.py`） | 旧：SDK 后台线程约 0.5s 一批、失败回队；新：CBL | `LUNARY_PRIVATE_KEY` 优先，其次 `LUNARY_PUBLIC_KEY`，再 `LUNARY_APP_ID`（SDK 读取，LiteLLM 侧不读）、LUNARY_API_URL | 否 | core |
| athina（非 Literal） | `integrations/athina.py` | 请求 + 响应 | POST 基址 `ATHINA_BASE_URL`（默认 `https://log.athina.ai`）+ `/api/v1/log/inference`（`athina.py:16`） | 同步逐条 | ATHINA_API_KEY、ATHINA_BASE_URL | 否 | core |
| promptlayer（非 Literal，文档中误写为 prompt_layer） | `integrations/prompt_layer.py` | 请求/响应 | POST `https://api.promptlayer.com/rest/track-request`、`/track-metadata` | 逐条 | PROMPTLAYER_API_KEY | 否 | core |
| wandb（非 Literal，文档中误写为 weights_biases） | `integrations/weights_biases.py` | trace_tree | wandb SDK | SDK | WANDB_API_KEY | 否 | core，实现为 weave_otel preset 的兼容模式 |
| greenscale（非 Literal） | `integrations/greenscale.py` | token 计数 + 元数据 | POST `GREENSCALE_ENDPOINT` | 逐条 | GREENSCALE_API_KEY、GREENSCALE_ENDPOINT（无默认，必填） | 否 | core |

**B. 日志 / 存储 sink 族**（`infra-integrations-sinks`）

| 名称 | 旧实现 | 发送数据 | 协议 / 端点 | 旧批量 | 配置与 secret | 动态 | 新授权 |
|---|---|---|---|---|---|---|---|
| datadog | `integrations/datadog/datadog.py` | SLP 作为 DD log message；服务故障 WARNING | gzip POST `https://http-intake.logs.{site}/api/v2/logs` 或 agent `:10518` | CBL，≤1000 条/批，>4 MB 拆分 | DD_API_KEY、DD_SITE、service/env/version | 是（team 受信 vars） | core |
| datadog_metrics | `datadog/datadog_metrics.py` | DD series | gzip POST `https://api.{site}/api/v2/series` | CBL | DD_API_KEY、DD_APP_KEY | 否 | core |
| s3_v2（别名 s3） | `integrations/s3_v2.py` | 每请求一个 SLP JSON 对象，或 NDJSON 批文件 | SigV4 PUT，key `{path}/{team_alias?}/{key_alias?}/{YYYY-MM-DD}/[{HH}/]{id}.json`；并发 16、自适应至 200 | flush 10s / 512；重试至 3600s 丢弃 | bucket、region、path、AWS 凭证/角色、endpoint、SSE/KMS、prompts_only、分区粒度 | 否 | core |
| s3（旧 v1） | `integrations/s3.py` | SLP | boto3 put_object（同步） | 逐条 | `s3_callback_params` | 否 | 并入 s3_v2 |
| gcs_bucket | `integrations/gcs_bucket/` | SLP JSON / NDJSON | POST `storage.googleapis.com/upload/storage/v1/b/{b}/o?uploadType=media&name=` | batch 2048 / 20s | bucket、service account | 是（仅 key/team） | `callback.gcs_bucket`（旧 premium，`gcs_bucket.py:51-63`） |
| gcs_pubsub | `integrations/gcs_pubsub/pub_sub.py` | SpendLogsPayload（默认）或 SLP，base64 | POST `pubsub.googleapis.com/v1/projects/{p}/topics/{t}:publish` | CBL | project、topic、service account | 否 | `callback.gcs_pubsub`（旧 premium） |
| azure_storage | `integrations/azure_storage/` | 每请求 SLP 文件；审计日志 `audit_logs/{date}/...` | ADLS Gen2 DFS create/append/flush，AAD 或 account key | CBL | account、file system、tenant/client/secret 或 account key | 否 | `callback.azure_blob`（旧 premium） |
| azure_sentinel | `integrations/azure_sentinel/` | SLP + 审计日志（独立 stream） | Logs Ingestion API `POST {endpoint}/dataCollectionRules/{dcr}/streams/{stream}?api-version=2023-01-01`，413 拆批 | CBL + 重试队列 | endpoint、DCR id、stream、audit stream、tenant/client/secret | 否 | core |
| aws_sqs（别名 sqs） | `integrations/sqs.py` | SLP JSON，可选应用层 AES 加密 | SigV4 `SendMessage`（逐条，不用 batch API） | flush 10s / 512 | queue_url、region、AWS 凭证、加密 key/aad | 否 | core |
| clickhouse | `integrations/clickhouse/` | 每请求一行 `spend_logs`（`turn_off_message_logging` 时脱敏） | gzip `JSONEachRow` INSERT | batch 10 000 / 1s，缓冲 200 000，重试 3 | CLICKHOUSE_URL、database | 否 | core |
| zerobus | `integrations/zerobus/` | Unity Catalog 表行 | OAuth `{ws}/oidc/v1/token` 后 ingest 至 `*.zerobus.*.cloud.databricks.com` | CBL | workspace、server endpoint、table、client id/secret | 否 | core |
| generic_api（别名 custom_callback_api） | `integrations/generic_api/generic_api_callback.py` | SLP；`log_format` json_array / ndjson / single；按 `event_types` 过滤 | HTTP POST 到配置 endpoint | CBL | endpoint、headers（`{{environment_variables.X}}` 模板） | 否 | **core [设计方决定]**：旧 registry 依赖 enterprise 包（`custom_logger_registry.py:130-155`），但它是用户 Python `CustomLogger` 的唯一替代，零 Python 要求其必须可用 |
| generic_api 预设：sample_callback、rubrik、sumologic、qualifire_eval、ramp | JSON 预设 | 同 generic_api | 预设 endpoint/header 模板 | CBL | 预设所需变量 | 否 | core（作为 generic_api 的内置模板） |
| dynamodb（非 Literal） | `integrations/dynamodb.py` | 每调用一行 | DynamoDB `PutItem`（SigV4 HTTP） | 逐条 | table（旧为 `litellm.dynamodb_table_name`）、`AWS_REGION_NAME`、AWS 凭证（旧仅 acompletion/aembedding 触发，`utils.py:1303-1306`，属旧限制，新 outbox 不区分） | 否 | core |
| supabase（非 Literal） | `integrations/supabase.py` | 请求行，upsert `request_logs`（冲突键 litellm_call_id） | PostgREST：POST `{SUPABASE_URL}/rest/v1/request_logs?on_conflict=litellm_call_id`（upsert，头 `apikey`、`Authorization: Bearer`，`Prefer: resolution=merge-duplicates`，头与参数以 PostgREST 文档为准） | 逐条 | SUPABASE_URL、SUPABASE_KEY | 否 | core |
| pointfive | `integrations/pointfive/` | SLP gzip NDJSON（可脱敏） | POST `{api}/upload-url` 预签名后 PUT | batch 1000 / 300s / 8 MiB | api_key、api_url | 否 | core |
| sentry（非 Literal） | `litellm_logging.py:5266` | 异常与 breadcrumb | Sentry envelope API | SDK | DSN、采样率 | 否 | 移入 `infra-telemetry`（平台级错误上报），不作为租户集成；由引导配置的 DSN 启用，**禁止运行时安装包**（旧实现缺包时 `pip install sentry_sdk`，`litellm_logging.py:5261-5262`，不沿用） |
| slack（非 Literal，SDK 级 slack_bolt） | `litellm_logging.py:5314-5326` | 每请求消息 | Slack Web API | 逐条 | bot token、channel | 否 | 映射为 §8.22 Slack 渠道 + 事件路由；不保留"每请求发 Slack"的形态（以 generic_api 指向 Slack webhook 等价实现） |

**C. 指标族**

| 名称 | 旧实现 | 新归属 |
|---|---|---|
| prometheus | `integrations/prometheus.py`（约 89 个指标名，标签含 hashed_api_key、team、user、end_user、client_ip 等，`BoundedPrometheusSeriesTracker` 折叠超限序列为 `other`） | `infra-telemetry` 的 `/metrics`，映射规则见 §8.19.7 |
| prometheus_services | `integrations/prometheus_services.py`（`litellm_{service}_latency/failed_requests/total_requests/size`、redis 熔断器指标） | `infra-telemetry` 内部服务指标（PG、Redis、outbox、调度器），名称见 §8.19.7 |
| datadog_metrics | 见 B | 见 B |
| newrelic（team 指标部分） | 见 A | 由租户 OTLP 指标导出承担（§8.19.7） |

**D. 计费 / FinOps 族**（`infra-integrations-finops`）

| 名称 | 旧实现 | 数据 | 协议 / 端点 | 旧节奏 | 配置 | 新数据源 | 新授权 |
|---|---|---|---|---|---|---|---|
| lago | `integrations/lago.py` | 每请求 usage 事件，`transaction_id`、`external_subscription_id` 按 `LAGO_API_CHARGE_BY`（end_user/team/user） | POST `{base}/api/v1/events` | 逐条 | base、api_key、event_code、charge_by | outbox Usage 事件，`transaction_id = event_id`（幂等） | core |
| openmeter | `integrations/openmeter.py` | CloudEvent `{type, subject, data:{model,cost,usage}}` | POST `{base}/api/v1/events` | 逐条 | api_key、endpoint、event_type、trust_request_user | outbox Usage 事件，CloudEvent `id = event_id` | core |
| focus | `integrations/focus/` | FOCUS 1.x 行（parquet/csv） | S3 `put_object` 或 GCS 上传，key `{prefix}/date=YYYY-MM-DD[/hour=HH]/file` | 默认每小时（第 5 分），可 daily/interval | provider、format、prefix、S3/GCS 凭证 | `spend_rollups` + 维度表，导出任务 | core |
| vantage | `integrations/vantage/` | FOCUS CSV（裁剪不支持列） | multipart POST `{base}/v2/integrations/{token}/costs.csv`，≤10k 行/2 MB 分片 | 默认每小时 | api_key、integration_token | 同 focus | core |
| mavvrik | `integrations/mavvrik_focus/` | FOCUS CSV gzip | 注册 → 取 GCS 签名 URL → PUT → PATCH marker；端点须为 https 的 Mavvrik 域 | 仅每日，含补跑 | api_key、endpoint、connection_id | 同 focus | core |
| ternary | `integrations/ternary/` | FOCUS CSV | 取上传 URL 后 PUT 签名 GCS URL | 每日 | api_key、connection_id、base_url | 同 focus | core |
| cloudzero | `integrations/cloudzero/` | CBF 记录 | POST `.../anycost/{conn}/billing_drops`，`operation: replace_hourly` | 每 60 分钟，回看 2×，≤50 000 行 | api_key、connection_id、timezone | 同 focus | core |
| datadog_cost_management（proxy 专用） | `datadog/datadog_cost_management.py` | 聚合后的 custom cost 条目 | PUT `https://api.{site}/api/v2/cost/custom_costs` | CBL（批内聚合） | DD_API_KEY、DD_APP_KEY | 同 focus（按日聚合） | core |
| greenscale | 见 A | | | | | | |

**E. 非日志类名称（映射到其他模块）**

| 名称 | 旧行为 | 新归属 |
|---|---|---|
| anthropic_cache_control_hook | 按 `cache_control_injection_points` 注入 Anthropic cache_control（`integrations/anthropic_cache_control_hook.py`） | pre_call 插件（§8.6），作为 model group 配置项 |
| compression_interception | 压缩请求（`integrations/compression_interception/handler.py`） | §8.23 压缩 pre_call 插件 |
| code_interpreter_interception、websearch_interception | 拦截工具调用并在网关执行（sandbox / 搜索） | §8.23 sandbox 与 search tools；作为 post_call 工具循环插件 |
| vector_store_pre_call_hook | 先 `vector_stores.search()` 再注入上下文 | §8.18 RAG 的 pre_call 插件 |
| litellm_agent | 去除 `litellm_agent/` 模型前缀 | §8.23 agent 路由（模型名解析阶段） |
| dynamic_rate_limiter、dynamic_rate_limiter_v3 | 优先级配额 | §8.2 准入（见"proxy hooks 映射"） |
| dotprompt、gitlab、bitbucket、humanloop | prompt 来源 | §8.23 prompt 管理的外部源 |
| shadow_eval_logger | 有 DB 时自动注册，抽样重放到 shadow arm 并由 LLM judge 盲评（`P/proxy_server.py:3209-3215`） | §8.24 智能路由的离线评估任务（读 outbox 事件中保留的正文，需组织正文保留策略允许），不再是 callback |
| pagerduty、smtp_email、sendgrid_email、resend_email | 告警与事件邮件 | §8.22 渠道 |
| presidio、llamaguard_moderations、hide_secrets、openai_moderations、lakera_prompt_injection、aporia_prompt_injection、google_text_moderation、llmguard_moderations、blocked_user_check、banned_keywords、detect_prompt_injection、azure_content_safety | 旧式 guardrail 回调（`callback_utils.py:185-362`，多数 enterprise + premium） | §8.20 guardrail 驱动（映射见 §8.20.10） |
| batch_redis_requests | 批量 Redis 读取优化 | 不适用（新架构 §8.2 一次往返设计已覆盖），矩阵记"不适用（附理由）" |
| 任意 dotted path / `CustomLogger` 子类 | 导入用户 Python | 拒绝，由 generic_api webhook 取代（§8.19.9） |

#### 8.19.3 outbox 扇出设计 **[设计方决定]**

**约束**：结算事务只写**一行**事件（`event_outbox`），不随目的地数量放大；N 个目的地互相独立（批量、退避、熔断、积压互不影响）；单个目的地故障不能拖慢结算，也不能拖慢其他目的地；至少一次投递，接收方可用 `event_id` 去重。

**比较的两个方案**

| | 方案 1：每 (event, destination) 一行投递状态 | 方案 2：全局有序事件日志 + 每目的地游标（选定） |
|---|---|---|
| 写放大 | 每事件 N 行（5k rps × 6 目的地 = 30k 行/s，加上状态更新翻倍） | 每事件 1 行进日志；每目的地每批 1 次游标更新 |
| 有序批量 | 需按 id 扫描未投递行，行级锁竞争 | 天然按 seq 顺序读取连续区间 |
| 单事件失败 | 行级重试 | 需要 DLQ 才能跳过毒事件（见下） |
| 新增目的地回放 | 需为历史事件补行 | 游标从任意 seq 开始 |

选定方案 2，理由：吞吐与目的地数量线性无关，回放与回填简单。

**两段式流水线**

```text
业务事务（结算 / 管理写 / 告警）
  INSERT event_outbox(event_id, kind, org_id, team_id, payload_ref, dedup_key?)   ← 1 行
        │ 提交
        ▼
排序器 outbox_sequencer（§8.16 选主任务，leader_epoch 围栏，持续运行）
  单事务：SELECT … FROM event_outbox ORDER BY created_seq LIMIT 5000 FOR UPDATE SKIP LOCKED
          INSERT INTO event_log(seq = nextval, …)   ← 单写者分配稠密 seq
          DELETE FROM event_outbox …
          UPDATE event_log_watermark SET high = max(seq)
  提交后 pg_notify('litellm_events', high)
        │
        ▼
每目的地消费者 delivery_worker（所有 data-plane 实例，无选主）
  领取：SELECT … FROM integration_cursors WHERE state='active' AND (lease 过期) FOR UPDATE SKIP LOCKED
        → 一个目的地同时只有一个持有者（lease_owner, lease_epoch）
  读取：seq ∈ (cursor, watermark]，按目的地过滤（org/team/event kind）
  批量：按驱动声明的 max_events / max_bytes / max_linger 组批
  发送：成功 → 同一事务推进 cursor（校验 lease_epoch）
        可重试失败 → 退避，不推进
        不可重试的单事件失败 → 写 integration_dlq 并推进
```

- **为什么需要单写者排序器**：并发事务提交顺序与 `nextval` 顺序不一致，消费者若直接按序列读会跳过"已分配但未提交"的号。排序器是唯一写 `event_log` 的事务，seq 在一个事务内分配并一次可见，因此 `(cursor, watermark]` 区间不会出现事后补入的空洞。排序器每批 5000 行，单事务预计 < 50 ms（待 §10 基准），足以覆盖 §10 的目标吞吐；leader 切换期间事件只在 `event_outbox` 堆积，不丢失。
- **作用域索引**：`event_log` 按日 RANGE 分区，主键 `(seq)`（分区键为 `event_day`，唯一约束含分区键，因此主键实为 `(event_day, seq)`），另建索引 `(org_id, seq)`。组织级目的地沿 `(org_id, seq)` 读取，只扫描本组织事件，读成本与组织数无关；全局目的地按 seq 读取，并按 `plugin_consents` 过滤未同意的组织（§8.6）。team 级目的地在组织流内过滤 `team_id`。
- **独立退避与熔断**：每个目的地维护 `consecutive_failures`、`next_attempt_at`、熔断状态（`closed / open / half_open`，连续 10 次失败或 5 分钟内失败率 > 50% 打开，打开 60s 后半开，放行 1 批探测）。熔断只影响该目的地。驱动把错误分为：`Retryable`（超时、连接错误、429、5xx，遵守 `Retry-After`）、`PermanentBatch`（401/403/404：配置错误，暂停目的地并告警 `integration_misconfigured`，不推进）、`PermanentEvent`（单条 400/413 等：该事件入 DLQ，批次去掉该事件后重发）。
- **毒事件**：批量请求失败且驱动无法区分哪条出错时，二分拆批定位（与旧 Azure Sentinel 的 413 拆批一致），定位到单条后入 DLQ。
- **积压与保留**：`event_log` 默认保留 7 天（可配）。分区只有在所有 active 游标都越过且超过保留期后才 DROP；游标落后超过保留期的目的地标记为 `stalled` 并告警，DROP 时在 `integration_gaps` 记录跳过的 seq 区间（不静默丢失）。
- **幂等键**：所有驱动发送 `event_id`（CloudEvent `id`、Lago `transaction_id`、S3/GCS 对象名、HTTP 头 `Idempotency-Key`/`X-LiteLLM-Event-Id`），接收方可去重。
- **并发度**：一个目的地一个持有者，保证顺序；单目的地吞吐由驱动批量能力决定（如 s3 的并发 PUT 在批内并行）。目的地很多时，`delivery_worker` 的并发槽位（默认每实例 64）按 `next_attempt_at` 公平轮转，单个慢目的地最多占 1 个槽。
- **与 §8.7 的关系**：`event_outbox` 仍是结算事务写入的唯一通知记录；本节只替换投递端。告警（§8.22）是 `event_log` 的一个内置消费者（`alert_router`），与外部目的地共用同一机制。

**实现期回写（P2，计划 D21）** **[设计方决定]**：
- **P2 的 `event_outbox` 列**：`created_seq bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY`、`event_id uuid UNIQUE`、`kind`、`org_id`、`team_id`、`metadata jsonb`（§8.19.4 元数据，无正文）、`payload_ref uuid`（P8 正文引用，P2 恒为 NULL）、`dedup_key text`（唯一部分索引）、`created_at`；`feature_id`、`deferred_unlicensed` 在 P6 加入。kind 的 CHECK 清单见 §8.19.4。
- **dedup 的真实语义**：`dedup_key` 的唯一部分索引只在行仍在 `event_outbox` 时去重（覆盖并发事务产生的同一事件），排序器把行搬入 `event_log` 并删除后不再约束。软预算告警因此不承诺"每阈值只触发一次"：同一 `(scope, period, threshold)` 可在降额或 `adjustments` 移动阈值线后再次被跨越时再次产生（§8.2）。
- **P8 必须承接（required carry）**：把去重迁到 `event_log`（持久唯一约束或等价去重表），并决定"限额变更后再次跨越"是否应告警；在此之前下游可能收到同一阈值的多条告警。其他按时间窗去重的事件（`end_user_capacity` 按组织与 UTC 小时、`failed_tracking_spend` 按原因与 UTC 小时、DEFAULT 分区告警按日）同样只在 outbox 存留期内去重，迁移时一并处理。

#### 8.19.4 事件模型与正文

`IntegrationEvent`（domain，稳定 JSON schema，版本号 `schema_version`）由事件日志行与可选正文组成：

- **元数据**（总是可用，无正文）：event_id、kind（`usage`、`usage_failed`、`budget_alert`、`key_lifecycle`、`admin_audit`、`guardrail_verdict`、`alert`）、request_id、trace_id/span_id（W3C）、org/team/project/key_id/user/end_user、requested_group/served_group/deployment/provider、protocol 与 call_type、时间点（received、admitted、dispatched、first_token、completed）与各 attempt 的时间与状态、`Usage`（§6.4）与费用、settlement_basis、cache_hit、tags、guardrail 结果摘要（名称、模式、状态、耗时、费用，不含命中内容）、错误分类。对应旧 SLP 的非正文字段（`types/utils.py:3863`）。
- **kind 的扩展（实现期回写，P2，计划 D21、R10）** **[设计方决定]**：`event_outbox.kind` 的 CHECK 在 P2 为 `usage`、`usage_failed`、`budget_alert`、`key_lifecycle`、`admin_audit`、`uncertain_backlog`、`failed_tracking_spend`、`contract_overage`、`end_user_capacity`、`ops`；上文的 `guardrail_verdict`、`alert` 在其写入方所在阶段加入同一 CHECK。新增的五种（`uncertain_backlog`、`failed_tracking_spend`、`contract_overage`、`end_user_capacity`、`ops`）是告警来源事件，只带元数据。
- **正文**（可选）：messages、response、tool 定义/调用、请求参数。正文存 `event_payloads`（team DEK 加密，与 §8.13 同机制），由 `event_log.payload_ref` 引用。是否写入、写入何种形态由 §8.19.8 的保留策略在结算事务中决定；只有声明 `requires_content` 且所在作用域策略允许正文的目的地能读取。
- **追踪重建**：租户 OTLP 目的地不在请求路径上产生 span，而是由 delivery_worker 根据事件中的时间点与 attempt 列表在事后合成 span（`request` → `admission` → `router.attempt[n]` → `provider.call`、`guardrail[name]`），沿用请求的 trace_id 与 span_id，使租户 trace 与平台 trace（§8.9）可关联。旧系统 span 名（`Received Proxy Server Request`、`litellm_request`、`raw_gen_ai_request`）以 preset 选项 `legacy_span_names` 提供。

#### 8.19.5 集成配置的唯一来源 **[设计方决定：DB + 管理 API]**

- 租户集成（§8.19.2 的 A、B、D 族及 generic_api）的**唯一**配置来源是 DB 表 `integrations`，经管理 API 修改（§8.22.6）。引导 TOML **不**声明租户集成。
- 引导 TOML 只保留平台自身可观测性（OTel collector 端点、`/metrics`、Sentry DSN）——它们属于 §8.19.1 的"平台可观测性"，不是集成，不出现在 `integrations` 表中，因此不构成同一能力两个来源。
- GitOps：沿用 §8.12 的 `seed` 文件导入一次（`seed_hash` 去重），之后以 DB 为准。不提供"文件持续覆盖 DB"的模式。
- 理由：集成需要组织/team 作用域、按角色授权、热更新（§8.12 的 revision 传播）、审计，以及 secret 加密存储，这些只有 DB 路径能统一满足；旧系统 config.yaml `success_callback` + `/team/{id}/callback` + key metadata `logging` 三条路径并存，正是本设计要消除的。
- **作用域**：`integrations.scope ∈ {global, org, team, key}`。
  - global：platform_admin 创建，只接收已同意（`plugin_consents`）组织的事件。
  - org：组织管理员创建，只接收本组织事件。
  - team / key：对应旧 `metadata.logging`（`P/_types.py:2066-2096`）与 `/team/{team_id}/callback`（`P/management_endpoints/team_callback_endpoints.py:269-756`）；旧语义 key 优先于 team（`litellm_pre_call_utils.py:1265-1323`），新系统按作用域独立投递，**不**互相覆盖：同一事件可同时投递到 key 级与 team 级目的地。旧的"key 覆盖 team"语义通过 key 级 `suppress_inherited = true` 标志保留。
  - team/key 级集成受 `scoped_callbacks`（旧 `logging` 为 premium 元数据字段，`P/_types.py:4618`）控制。
- **凭证**：配置中的 secret 字段一律存 `credentials`（§8.13，kind 扩展 `integration_secret`），`integrations.config` 只存引用。平台级集成可引用 `secret://` 外部 secret（只允许 global 作用域，§8.13 的限制）。旧的"受信 callback vars"（dd_*、newrelic_*、signoz_* 只能由管理面设置、客户端提供的值被剥离，`litellm_pre_call_utils.py:784`）在新系统中自然成立：请求体不能携带任何集成凭证。
- **请求级控制**：
  - 旧 `x-litellm-disable-callbacks` / `litellm_disabled_callbacks`（premium + `allow_dynamic_callback_disabling`，`E/.../callback_controls.py:15-97`）→ 新请求头 `x-litellm-disable-integrations: <id,…>`，仅当 key/team 策略 `allow_request_disable = true` 时生效，受 `request_callback_override` 控制；计费、审计与告警消费者不可被禁用。
  - 旧 `no-log` 参数 → 同一机制的"全部非必需目的地"简写，受 `global_disable_no_log_param` 等价开关控制。
- **URL 与出站**：所有集成端点经 §8.14 `UrlPolicy`；组织级集成的自定义 endpoint 不能指向私网。旧 signoz V2 的 `provider_url_destination_allowed_hosts` 对应 platform 级的 per-driver 主机白名单。

#### 8.19.6 编译期注册（manifest + xtask）**[设计方决定]**

- 唯一清单 `crates/infra-integrations-core/manifest.toml`，每个集成一节：

  ```toml
  [[integration]]
  id = "langfuse"
  aliases = []
  family = "tracing"              # tracing | logs | sinks | metrics | finops
  crate = "infra-integrations-tracing"
  driver = "langfuse::LangfuseDriver"
  delivery = "event"              # event（消费 event_log）| scheduled（§8.16 导出任务）
  consumes = ["usage", "usage_failed"]
  requires_content = "optional"   # never | optional | required
  scopes = ["global", "org", "team", "key"]
  feature = "core"                # 或 FeatureId（§8.17）
  config_schema = "LangfuseConfig"
  secrets = ["secret_key"]
  batch = { max_events = 512, max_bytes = "4MiB", max_linger = "5s" }
  legacy_names = ["langfuse"]
  legacy_source = "litellm/integrations/langfuse/"
  ```

- `xtask gen-integrations` 读取 manifest 生成：① `crates/server/src/registry_gen.rs`（组合根中的 `match id → Box<dyn IntegrationDriver>` 构造表，§8.6）；② `domain::integrations::IntegrationKind` 枚举与 legacy 名映射表；③ 每个 `config_schema` 的 JSON Schema（管理 API 校验与 console 表单，经 `schemars`）；④ 附录 A.3.1 的验收表（每个旧名称必须映射到一个 manifest 项或 §8.19.2 E 表的显式归属，否则生成失败）。
- CI 检查生成文件与 manifest 一致（`xtask gen-integrations --check`），并检查每个 driver 有契约测试（录制的 HTTP 夹具，§11）。
- 驱动 trait（`ports::integration`）：

  ```rust
  #[async_trait]
  pub trait IntegrationDriver: Send + Sync {
      fn kind(&self) -> IntegrationKind;
      fn batch_policy(&self) -> BatchPolicy;
      async fn send(&self, cfg: &ResolvedConfig, batch: &[IntegrationEvent])
          -> Result<(), DeliveryError>;            // Retryable | PermanentBatch | PermanentEvent{index}
      async fn validate(&self, cfg: &ResolvedConfig) -> Result<(), ConfigError>; // 管理 API "测试连接"
  }
  ```

  `scheduled` 类驱动另实现 `ExportDriver::export(window, rows)`。与 §8.6 `Plugin` 的关系：集成不实现 `Plugin`；已提交事件的投递由本节机制统一承担，`Plugin` 只有管道 hook（§8.6）。

#### 8.19.7 OTel / Prometheus 映射到 infra-telemetry

- **平台 OTel**（§8.9）：span 结构与 `gen_ai.*` semconv 不变，作为平台运维 trace，不含正文。旧 `OTEL_*` 环境变量在引导 TOML `[telemetry.otlp]` 中有一一对应的键（endpoint、protocol、headers、service_name、environment）；旧 `LITELLM_OTEL_INTEGRATION_ENABLE_METRICS/EVENTS` 对应 `[telemetry.otlp] metrics = true / events = true`。
- **租户 OTel 导出**：`otel` 与全部 OTLP preset（arize、arize_phoenix、langfuse_otel、weave_otel、levo、signoz、agentops、langtrace、logfire、newrelic、traceloop）是 `integrations` 中 `family=tracing` 的一种驱动 `otlp`，由 §8.19.4 的事后合成产生 span，带 `preset` 字段决定端点默认值、鉴权头、属性映射器（genai / openinference / langfuse / weave / langtrace / legacy，对应旧 V2 mappers）。每个组织/team 的导出器按 `(endpoint, headers hash)` 复用 HTTP 连接池，不在网关进程中为每个租户创建 OTel SDK `TracerProvider`（旧 `get_tracer_to_use_for_request` 的 LRU 方案被淘汰）。可选租户指标：同一驱动可输出 OTLP metrics（delta temporality），属性可含 team/key/user，因为它只发往该租户自己的后端，不影响平台 `/metrics` 基数。
- **Prometheus 指标名映射**：

  | 旧指标 | 新指标 | 标签变化 |
  |---|---|---|
  | `litellm_proxy_total_requests_metric`、`litellm_proxy_failed_requests_metric`、`litellm_requests_metric`、`litellm_llm_api_failed_requests_metric` | `litellm_requests_total{status_class}`、`litellm_upstream_failures_total` | 去掉 key/team/user/end_user/client_ip/user_agent（见下） |
  | `litellm_llm_api_latency_metric`、`litellm_request_total_latency_metric`、`litellm_llm_api_time_to_first_token_metric`、`litellm_overhead_latency_metric`、`litellm_overhead_with_guardrails_latency_metric`、`litellm_request_queue_time_seconds` | 同名保留（histogram） | 同上 |
  | `litellm_spend_metric`、`litellm_*_tokens_metric`（input/output/cached/cache_creation/audio/reasoning、provider cache read/creation）、`litellm_images_generated_metric`、`litellm_video_duration_seconds_metric` | 同名保留，token 维度按 §6.4 的互斥字段 | 同上 |
  | `litellm_deployment_*`（state、tpm/rpm limit、cooled_down、success/failure/total、successful/failed fallbacks、latency_per_output_token） | 同名保留 | 标签 deployment、model_group、provider |
  | `litellm_remaining_*_budget_metric`、`*_max_budget_metric`、`*_budget_remaining_hours_metric`（team/org/key/user/customer）、`litellm_provider_remaining_budget_metric` | 平台指标只保留 org（白名单）与 provider；其余由 `GET /admin/v1/budget-balances` 与租户 OTLP 指标提供 | — |
  | `litellm_remaining_requests/tokens_metric`、`*_rate_limit_allowed/used_metric` | `litellm_ratelimit_rejections_total{scope_type}` | scope_type 而非 scope id |
  | `litellm_guardrail_latency_seconds`、`_errors_total`、`_requests_total` | 同名保留 | guardrail_name、mode、status |
  | `litellm_mcp_tool_calls_total`、`litellm_mcp_tool_call_spend_metric` | 同名保留 | mcp_server、tool（工具数量受 server 配置约束） |
  | `litellm_cache_hits/misses_metric`、`litellm_cached_tokens_metric` | 同名保留 | — |
  | `litellm_callback_logging_failures_metric` | `litellm_integration_delivery_failures_total{integration_kind}`、`litellm_integration_lag_seconds`、`litellm_integration_dlq_total` | 只按 kind，不按实例 id |
  | `litellm_spend_capture_rate`、`litellm_zero_cost_requests_total` | 同名保留 | provider |
  | `litellm_active_users`、`litellm_total_users`、`litellm_teams_count`、`litellm_team_members_metric` | 同名保留（无租户标签的全局计数） | — |
  | 服务指标 `litellm_{service}_*`、redis 熔断器指标、队列长度 `*_spend_update_queue_size` | `litellm_dependency_latency_seconds{dependency}` 等（§8.9）；spend update 队列不存在（同步 PG 计费），矩阵记"不适用" | — |
  | 企业 `litellm_managed_file_*`、`litellm_managed_batch_*`、`litellm_check_batch_cost_*` | 同名保留，由 §8.18 托管资源与异步作业结算产生 | — |

- **租户维度标签的对等方案**：旧系统默认在请求指标上带 key/team/user 标签，并用序列上限折叠。新系统默认不带（§8.9 基数约束），但提供 `[telemetry.prometheus] tenant_labels = ["team"]`（可选 team、key_alias、user、end_user、tag）与 `max_series_per_metric`（默认 10 000），超限的标签值折叠为 `other` 并计数 `litellm_metric_series_folded_total`，行为与旧 `BoundedPrometheusSeriesTracker` 一致，默认关闭。旧 `custom_prometheus_metadata_labels`、`custom_prometheus_tags` 同样经此上限机制。`prometheus_metrics_config` 的 per-metric `include_labels` 对应 `[telemetry.prometheus.metrics.<name>] labels = [...]`。

#### 8.19.8 正文保留与脱敏策略

`logging_policy`（JSONB，挂在 org、team、key，继承取更严格者；由 domain 校验）：

| 字段 | 取值 | 默认 | 旧系统对应 |
|---|---|---|---|
| `content` | `none`、`redacted`、`full` | `none` | `turn_off_message_logging`（`litellm/__init__.py:190`）、per-logger `message_logging` |
| `redaction` | 规则列表：内置 secret 检测（与 §8.20 hide-secrets 同一检测器）、PII 实体（复用 litellm_content_filter 的 pattern 库）、自定义 CEL 规则 | secret 检测开启 | `redact_messages`、`mask_input/mask_output`（只对 Langfuse 生效 → 新系统对所有目的地生效） |
| `max_content_bytes` | 正文截断上限 | 64 KiB | 无（新增，防止巨型正文进入日志） |
| `retention_days` | `event_payloads` 保留期 | 7 | 无 |
| `exclude_fields` | 从事件中剔除的字段路径 | 空 | `standard_logging_payload_excluded_fields`（`__init__.py:191`） |
| `redact_identity` | 剔除 key alias、user email 等身份字段 | false | `redact_user_api_key_info`（`redact_messages.py:677-700`） |
| `header_allowlist` | 允许进入事件的请求头 | `user-agent`、`x-litellm-*` 中非鉴权头 | 旧 `_get_masked_headers`（`litellm_logging.py:1790`） |
| `allow_request_override` | 是否允许请求头放宽脱敏（`litellm-disable-message-redaction`） | false | 旧需 key/team 允许（`litellm_pre_call_utils.py:744-774`） |

规则：① 脱敏在结算事务写入 `event_payloads` **之前**完成，未脱敏正文不落库；② 目的地级还可再声明 `content = none`（更严格）；③ Responses 正文（§8.15）与缓存（§8.5）不受此策略影响，各自独立；④ 错误消息中的正文按 `redact_messages_in_exceptions` 等价开关处理，告警（§8.22）只引用 request_id，不复制正文；⑤ 凭证、Authorization 头、`SecretValue` 永不进入事件（§8.9 的 SecretRedactor）。

#### 8.19.9 用户自定义 callback 的替代（generic_api webhook）

- 事件以 `IntegrationEvent` JSON schema 推送，`log_format ∈ {json_array, ndjson, single}`（与旧一致），`event_kinds` 过滤（对应旧 `event_types`）。
- 安全要求与 §8.20.9 的 webhook 相同（HMAC 签名、可选 mTLS、超时、出站同意），区别是 logging webhook 的响应只用于判定成功，不影响请求。
- 旧 `callback_settings` 的 `callback_type: generic_api` 自定义名称、JSON 预设（sumologic、ramp 等）作为 `generic_api` 的命名模板导入。

### 8.20 guardrail 框架

#### 8.20.1 模型

- **驱动（driver）**：每个厂商/本地实现一个 `GuardrailDriver`，编译期注册（与 §8.19.6 同一 xtask，manifest `crates/infra-guardrails-core/manifest.toml`），声明 `supported_modes`、`inspects`（texts、images、tools、tool_calls、structured_messages、mcp_args、files）、`capabilities`（block、mask、modify、route、flag、reversible_mask、stream_incremental）、`cost_units`、`config_schema`、`secrets`。
- **实例（instance）**：`guardrail_configs` 表的一行 = 一个可挂载的 guardrail（名称、driver、mode 集合、参数、凭证引用、`default_on`、`owner_org`、状态 `active / pending_review / rejected`，对应旧 `LiteLLM_GuardrailsTable` 与提交审批流）。
- **统一检查接口**（对应旧 `apply_guardrail` 与 `GenericGuardrailAPIInputs`，`types/utils.py:5266-5278`）：

  ```rust
  pub struct GuardrailInput {
      pub direction: Direction,            // Request | Response
      pub texts: Vec<TextRef>,             // 指回原结构的位置，便于写回
      pub images: Vec<ImageRef>,
      pub tools: Vec<ToolDef>,
      pub tool_calls: Vec<ToolCall>,
      pub structured_messages: Option<Vec<Message>>,
      pub mcp: Option<McpCall>,            // server、tool、arguments / result
      pub model: ModelGroupId,
      pub stream_holdback_chars: Option<u32>,
  }
  pub enum Verdict {
      Allow,
      Modify(GuardrailEdits),              // 只能修改 input 中出现的位置
      Flag(Detection),                     // 记录，不阻断
      Block(Blocked),                      // 见 §8.20.6
      Route(ModelGroupId),                 // sensitive_data_routing，须重新授权
  }
  ```

  每个协议（`litellm-protocol`）实现 `GuardrailView`：从请求/响应/chunk 中提取 `GuardrailInput`，并把 `GuardrailEdits` 写回原结构，对应旧 `load_guardrail_translation_mappings`（`P/guardrails/guardrail_hooks/unified_guardrail/unified_guardrail.py:27`）。驱动不接触协议格式。
- **扫描范围参数**（全部驱动通用，来自旧 `BaseLitellmParams`，`types/guardrails.py:1042-1374`）：`latest_role_message_only`、`only_scan_new_messages`、`skip_system_message`、`skip_tool_message`、`scan_only_tool_results`、`inspect_embeddings`、`max_input_chars`、`skip_unscannable_attachments`、`stream_scope`（streaming / non_streaming / both）、`logging_only_scope`（input / output）。
- **guardrail 不能扩权**：Modify 只能改 `GuardrailInput` 列出的位置；Route 的目标必须通过当前 principal 的授权并重新计算准入上界（§8.2），冻结后的改写（§8.6）按插件规则处理。

#### 8.20.2 8 种模式到管道 hook 的精确映射

旧系统模式集合（`types/guardrails.py:930-938`）：`pre_call`、`post_call`、`during_call`、`logging_only`、`pre_mcp_call`、`during_mcp_call`、`post_mcp_call`、`realtime_input_transcription`。旧系统没有独立的 streaming 模式：流式由 `post_call` + `stream_scope` 控制（`custom_guardrail.py:254-262`）。

步骤编号指 §4.2。

| 模式 | 单次调用（非流式） | 流式调用 | Realtime（WebSocket 会话，§8.18） | MCP tools/call（§8.10） | `apply_guardrail` 端点 |
|---|---|---|---|---|---|
| `pre_call` | 第 2 步之后、准入预占之前顺序执行（`ProxyLogging.pre_call_hook`，`P/utils.py:3077-3290`）；Modify 后重新授权与估算上界 | 同左 | 文本输入（`input_text`）与 tool 输出在转发上游前执行（`realtime_streaming.py:1241-1365`） | MCP 调用升级为 `pre_mcp_call`（`P/utils.py:2577-2670`），见右列 | 直接执行一次 |
| `during_call` | 与上游调用并发，返回最终成功前等待全部完成；Block 取消上游（旧 `common_request_processing.py:3076-3114` 用 gather + 取消）；不可修改输入（`unified_guardrail.py:315-319`） | 与上游并发；提交点前 Block → 取消上游并返回错误；提交点后 Block → 协议错误事件结束流（§8.3），`PartialEvidence` 结算 | 不适用（会话无单次"调用"） | 升级为 `during_mcp_call` | 不适用 |
| `post_call` | 响应发出前执行（`post_call_success_hook`，`P/utils.py:4271-4378`），可 Modify/Block；Block 仍结算上游费用，不缓存 | `on_stream_chunk`（§8.6）：`stream_scope` 允许时按驱动的流式策略执行（见下）；需要完整内容的驱动声明 `requires_full_response` | 模型输出转写/文本事件：按 `post_call` 规则检查 `response.*.delta`（旧无此路径，新增，默认关闭） | 升级为 `post_mcp_call` | `input_type=response` 时执行 |
| `logging_only` | 不在请求路径：结算后由 `guardrail_logging` 消费者（§8.19.3 的内置消费者）读取 `event_payloads` 检查，结果写回 guardrail 结果表与事件；永不阻断（旧 `custom_guardrail.py:1130-1181`） | 同左（读取聚合后的结束正文） | 会话结束后同左 | 同左 | 不适用 |
| `pre_mcp_call` | — | — | — | tools/call 管道第 ②③ 步之间（授权之后、限流与预占之前）；Block → JSON-RPC 错误（旧 403 `BlockedTool`，`mcp_server_manager.py:6295-6330`） | 以 MCP 输入执行 |
| `during_mcp_call` | — | — | — | 与上游工具调用并发；有副作用工具的 Block 无法撤销，记录 `aborted_by_plugin` 并按 §8.10 规则结算 | 不适用 |
| `post_mcp_call` | — | — | — | 第 ⑦ 步结算之后、第 ⑧ 步返回之前，检查工具结果，可 Modify/Block（旧仅 apply_guardrail 类驱动可执行，`P/utils.py:4441-4493`） | 以 MCP 输出执行 |
| `realtime_input_transcription` | — | — | 收到 `conversation.item.input_audio_transcription.completed` 时检查转写文本；Block → 向上游发送被阻断轮次、向客户端发 `error{type: guardrail_violation, code: content_policy_violation}`，非纯转写会话可让模型播报 `realtime_violation_message`；按 `on_violation`（warn / end_session）与 `end_session_after_n_fails` 关闭会话 | — | 不适用 |

**流式检查策略**（驱动声明，实例可覆盖；来自旧 `unified_guardrail.py:1148-1180`）：

| 策略 | 行为 | 对首字节延迟的影响 |
|---|---|---|
| `sampled`（默认，`sampling_rate = 5`） | 每 N 个 chunk 对累计文本检查一次；检查进行中继续发送；违规时停止并发协议错误事件 | 无 |
| `buffer_until_moderated` | 缓冲直到当前累计内容检查通过才发送 | 增加一次检查延迟 |
| `holdback`（`stream_holdback_chars`） | 始终扣留末尾 K 个字符，保证 Modify/mask 跨 chunk 边界生效（旧 content_filter MASK 跨块） | 小 |
| `end_of_stream_only` | 仅在流结束时检查（只能 Flag 或协议错误结束，不能撤回已发送内容） | 无 |
| `incremental_diff`（`streaming_transform_mode`） | 驱动返回增量改写 | 视驱动 |
| `reversible`（llm_shield_proxy、presidio `output_parse_pii`） | 请求时 mask 成 token，响应流中按 token 还原（需要 holdback 覆盖最长 token） | 小 |

**执行顺序**：同一模式内先执行策略引擎的 pipeline（§8.20.3），再按 `priority`（默认按挂载层级：global → org → team → project → key → model group → 请求参数）顺序执行串行 guardrail；`run_in_parallel = true` 的在串行组之后并发执行（旧 `P/utils.py:3292`）；`scan_raw_request = true` 的使用全部 guardrail 执行前的快照，返回的修改被丢弃（`P/utils.py:2672-2720`）；多个 `Route` 结果只取第一个，且在全部 guardrail 完成后生效（`P/utils.py:3237-3262`）。同名多实例（旧 router `guardrail_list` 负载均衡，`P/utils.py:2456-2575`）对应实例组 `guardrail_configs.group_name`，按权重随机。

#### 8.20.3 挂载与解析

**来源**（第 2 步冻结时一次性解析成 `FrozenGuardrailSet`，记录每个成员的来源，写入事件便于审计）：

| 来源 | 旧系统 | 新系统 |
|---|---|---|
| 全局默认 | 实例 `default_on = true`（`custom_guardrail.py:1305-1377`） | `guardrail_configs.default_on`；全局实例只对已同意组织生效（§8.6 的 consent） |
| 平台强制 | 无 | **[设计方决定] 新增** `enforced = true`：不可被任何 opt-out 关闭，供合规场景 |
| 组织 | 无（只有 team/key/project） | `org.guardrails` |
| team / project / key | `metadata.guardrails`（key 优先、去重，`litellm_pre_call_utils.py:3954-3983`），premium | 各实体的 `guardrails` 列表，合并去重，`scoped_guardrails` |
| model group | deployment `litellm_params.guardrails`（`P/utils.py:9214-9301`：post_call 用实际 deployment，pre_call 用别名下全部 deployment 的并集） | 预调用阶段使用 model group 级挂载；deployment 级挂载只用于 post_call 与流式（实际服务的 deployment 在第 4 步后才确定） |
| 策略引擎 | attachments 按 team_alias、key_alias、model、tags 匹配，default attachment 只在无其他匹配时使用，按 priority 与具体度排序；policy 继承链 add/remove；pipeline 步骤（`P/policy_engine/`） | §8.23 策略引擎，匹配条件改用 CEL；pipeline 语义完整保留：step `{guardrail, on_fail=block, on_pass=allow, on_error=on_fail, pass_data, modify_response_message}`，动作 next/block/allow/modify_response |
| 请求参数 | 请求体 `guardrails`（字符串或 `{name: {extra_body}}`），`policies`；`extra_body` 仅 premium | 同形，但只能引用**当前 principal 可见**的实例；`extra_body` 只能覆盖驱动声明为 `request_overridable` 的参数，`guardrail_dynamic_params` |
| opt-out | key/team `disable_global_guardrails`、team `opted_out_global_guardrails`（只读管理面元数据，请求体中的同名字段被忽略，`custom_guardrail.py:805-842`） | 同语义；只影响 `default_on` 来源，不影响 `enforced` 与策略引擎附件 |

**修改权限**：请求体出现 `guardrails`、`policies`、`disable_global_guardrails`、`opted_out_global_guardrails` 时，team 必须 `guardrails.allow_request_modification = true`（旧 `modify_guardrails is False` 时 403，`P/auth/auth_checks.py:933-998`），否则 403 `guardrail_modification_forbidden`。请求只能**添加** guardrail，不能通过请求关闭 `default_on`（旧系统同样忽略请求体中的 opt-out）。

**与策略引擎的关系**：策略引擎（§8.23）是挂载解析的唯一实现：上述所有来源被归一为策略附件（实体挂载 = 隐式附件，priority 由层级决定），解析器输出有序的 guardrail 集合与 pipeline。`/policies/resolve`、`/policies/attachments/estimate-impact`、`/policies/{id}/resolved-guardrails` 使用同一个解析器，保证"预览 = 实际"。

#### 8.20.4 失败模式

旧系统没有框架级 fail_open，各驱动自行实现：`fail_on_error`（默认 true，仅 model_armor、generic_guardrail_api、crowdstrike_aidr 实现）与 `unreachable_fallback`（默认 fail_closed，generic API 等 9 个驱动实现），`custom_guardrail.py` 记录状态为 `guardrail_failed_to_respond`。

新系统**统一到框架层 [设计方决定]**：

| 字段 | 取值 | 默认 | 说明 |
|---|---|---|---|
| `on_unreachable` | fail_closed / fail_open | fail_closed | 超时、连接错误、502/503/504、熔断打开 |
| `on_error` | fail_closed / fail_open | fail_closed | 其他错误（非预期响应、4xx、解析失败） |
| `timeout` | 时长 | 10s（during_call 默认等于上游 `ttft` 预算） | 每次驱动调用 |
| `num_retries` | 0–5 | 0 | 只对传输错误重试，每次新连接（旧 generic API 语义） |
| 熔断 | 每实例 | 连续 20 次 unreachable 打开 30s | 打开期间直接按 `on_unreachable` 处理，避免拖慢全部请求 |

- fail_closed → `GuardrailUnavailable`（503，`code = guardrail_unavailable`），fail_open → 视为 Allow，记录状态 `failed_open` 并计数 `litellm_guardrail_errors_total`。
- 旧系统中"有 BLOCK 动作配置时 presidio 分析失败强制 fail closed"等驱动内规则保留为驱动声明的 `forced_on_error`。
- 失败一律写入 guardrail 结果与事件，状态值：`success`、`flagged`、`intervened`（Block 或 Modify）、`failed_open`、`failed_closed`、`not_run`（对应旧 `success | guardrail_flagged | guardrail_intervened | guardrail_failed_to_respond | not_run`，`types/utils.py:3553`）。
- pipeline 中 `on_error` 动作优先于实例默认。

#### 8.20.5 计费（guardrail_cost_per_unit）

- 价格来源：价格目录中 `mode = "guardrail"` 的条目（旧 `bedrock/guardrails` 与 `bedrock/{region}/guardrails`，`model_prices_and_context_window.json`），字段 `guardrail_cost_per_unit: {unit → USD}`。当前只有 Bedrock 单元：contentPolicyUnits 0.00015、contentPolicyImageUnits 0.00075、topicPolicyUnits 0.00015、sensitiveInformationPolicyUnits 0.0001、sensitiveInformationPolicyFreeUnits 0、contextualGroundingPolicyUnits 0.0001、automatedReasoningPolicyUnits 0.00017、wordPolicyUnits 0（旧计算 `litellm_core_utils/llm_cost_calc/guardrail_cost.py`）。Azure Prompt Shield 由实例配置 `cost_tier` 与 `price_per_1000_text_records`（1 text record = 1000 字符），旧系统 `guardrail_cost_in_spend = false`（只展示不计入）。其他驱动无价格。
- 新系统：价格进入 §8.8 的 `price_version`（目录 + 覆盖），实例可配 `price_override` 与 `in_spend`（默认 true；Azure Prompt Shield 默认 false 以对等旧行为）。
- **计费路径**：有价格的 guardrail 调用是请求的附属 operation（§8.18.8，`role = Attached(GuardrailPre/During/Post)`，slot 在第 2 步冻结），在主调用的同一准入事务中预占（上界 = 输入字符数按驱动单元规则换算 × 单价，图片按张数；流式多次检查按 §8.18.8 的最大检查次数界定），在同一结算事务中结算（`Authoritative`：驱动返回的单元数；驱动契约声明失败不计费时 `ProvenZero`；无法取得单元数时 `PartialEvidence` 按上界）。pre_call 阶段被阻断的请求，主 operation `abort_before_dispatch → cancelled`，guardrail 附属 operation 正常结算（已产生费用）。`logging_only` 的调用在 `guardrail_logging` 消费者中形成附属 operation（`role = Attached(GuardrailLogging)`，`parent_operation_id` 指向原请求主 operation，作用域与周期同原请求）；事后检查无法拒绝已完成的请求，因此该 operation 准入时不做硬预算拒绝，越过硬限额只告警并阻止该作用域的新准入（与 §8.18.7.5 存储计量同一规则）。
- UsageEvent 明细为 `UsageDetail::Service`（计量单位 `GuardrailUnits{unit}`，§6.4），资源维度 `(guardrail, guardrail_id)`；`in_spend = false` 对应 `ChargePolicy::MeteredOnly`。rollup 维度 `(resource_kind = guardrail, resource_id)`，替代旧 `LiteLLM_DailyGuardrailUsageUnits`；`resource_budgets` 可对 guardrail 设预算。LLM 型驱动（`llama_guard`、`llm_as_a_judge`、`semantic_guard` 的 embedding、`decision_model`）的模型调用同样是附属 operation，明细为 `UsageDetail::Llm`，资源维度为其模型组。
- 响应头 `x-litellm-response-cost` 包含 in_spend 的 guardrail 费用（旧 `common_request_processing.py:3433`）。

#### 8.20.6 错误映射

domain 错误：

```rust
pub struct GuardrailBlocked {
    pub guardrail: GuardrailRef,          // id、name、driver、mode
    pub reason: String,                   // 对外文本，可由 violation_message_template 渲染
    pub categories: Vec<String>,          // violation_categories
    pub detection: Option<Detection>,     // 已去除命中原文（只留类别、分数、实体类型与计数）
    pub presentation: BlockPresentation,  // Error{status} | ContentFilter
}
```

| 场景 | 旧行为 | 新行为 |
|---|---|---|
| pre_call/post_call Block（默认） | HTTPException 400 或 `GuardrailRaisedException`（400），`enrich_http_exception_with_guardrail_context` 附加 guardrail_name/mode（`P/guardrails/exception_utils.py:15-30`） | HTTP 400，body 遵循协议错误格式；OpenAI：`{"error":{"type":"guardrail_blocked","code":"content_policy_violation","message":…,"param":null,"guardrail":{"name","mode","id"},"details":{"categories":[…]}}}`；Anthropic：`{"type":"error","error":{"type":"invalid_request_error",…}}` 附同样的 `guardrail` 字段 |
| 驱动指定状态码 | openai_moderation 企业 hook 403、PII 400、`sanitize_error_detail` | `presentation = Error{status}`，状态码只允许 400/403/422 |
| passthrough block（custom_code `block` 于请求、`raise_passthrough_exception`、pipeline `modify_response`） | `ModifyResponseException` → HTTP 200，content = 消息，`finish_reason = content_filter`，带被阻断调用的真实 usage；流式以 SSE 返回（`P/proxy_server.py:12891-12929`） | `presentation = ContentFilter`：HTTP 200，协议内的"内容过滤"终止形态（OpenAI `finish_reason=content_filter`、Anthropic `stop_reason=refusal`、Responses `incomplete_details.reason=content_filter`），usage 为实际结算值 |
| 流式提交点前 Block | 重新抛出得到真实 HTTP 状态（`unified_guardrail.py:506-538`） | 同左 |
| 流式提交点后 Block | 协议特定终止 chunk 或流内错误帧 | §8.3 的协议错误写法；`ContentFilter` 形态时发终止 chunk |
| pipeline 阻断 | 400 `{"error":{"message":"Content blocked by guardrail pipeline '<p>'","type":"guardrail_pipeline_error","pipeline_context":{policy,step_results}}}`（`P/utils.py:2942-3016`） | 同形保留，`step_results` 只含步骤名与结果 |
| realtime | `error{type: guardrail_violation}` | 同左 |
| MCP pre | 403 | JSON-RPC error `-32001`（`code` 字段 `guardrail_blocked`），REST 工具接口 403 |
| 修改权限 | 403 "Your team does not have permission to modify guardrails." | 403 `guardrail_modification_forbidden` |
| fail_closed | `Exception("Generic Guardrail API failed…")` → 500 | 503 `guardrail_unavailable`，`Retry-After` 取熔断剩余时间 |

拒绝都写入 §8.20.5 的结算与事件，UsageEvent 标记 `blocked_by_guardrail`（pre）或 `aborted_by_plugin`（during/post 流式）。

#### 8.20.7 apply_guardrail 端点

- 路径：`POST /v1/guardrails/{name}/apply`（对等旧 `POST /guardrails/apply_guardrail` 与 `POST /apply_guardrail`，`P/guardrails/guardrail_endpoints.py:2432-2548`；不提供旧路径）。
- 请求：`{guardrail_name?, text? | texts?, messages?, input_type: "request"|"response", language?, entities?, metadata?}`（旧 `ApplyGuardrailRequest`，`types/guardrails.py:1543`）。
- 响应：`{response_text, texts, verdict: "allow"|"modify"|"flag"|"block", guardrail:{name,id}, detection?}`；`response_text = texts[0]` 保持旧字段。Block 时返回 §8.20.6 的错误（与旧一致：错误走统一异常映射）。
- 授权：key 需 scope `guardrails:apply`，实例对 principal 可见；经 §8.2 限流（计入 rpm），有价格的驱动经 §8.7 计费；不经过 Router。旧系统 `input_type` 在实例为 post_call 模式时自动升级为 response（`guardrail_endpoints.py:2353-2359`），保留。
- 测试端点 `/guardrails/test_custom_code` → `POST /admin/v1/guardrails/test`（对任意实例草稿执行，不计费，需 `guardrails:write`）。

#### 8.20.8 CEL 取代 custom_code

旧 custom_code：RestrictedPython 编译 + 线程超时（默认 30s，`P/guardrails/guardrail_hooks/custom_code/sandbox.py`、`bounded_execution.py:102-231`），用户实现 `apply_guardrail(inputs, request_data, input_type)`，返回 `allow / block / flag / modify`，可调用约 40 个 primitive，其中 `http_request/http_get/http_post` 可发出网络请求（`primitives.py:393-637`）。

**新语义 [设计方决定]**：

- 驱动 `cel_rule`。程序是一个 CEL 表达式，求值得到 map：`{"action": "allow"|"block"|"flag"|"modify", "reason": string, "texts": list<string>?}`。也可配置为规则列表 `[{when: <bool CEL>, action, reason}]`，按序首个命中生效（覆盖关键词/正则/字段条件类需求，无需写 map）。
- 变量：`input`（texts、tool_calls（name、arguments 已解析 JSON）、structured_messages、images 的元数据（不含字节）、mcp）、`direction`、`request`（model、user_id、team_id、end_user_id、tags、metadata 中由实例 allowlist 指定的键，对应旧 `request_data` 精简为 `{model,user_id,team_id,end_user_id,metadata}`，`custom_code_guardrail.py:344-367`）。
- 函数（native Rust 实现，注册到 cel 上下文，对应旧 primitive）：`re.match/find_all/replace`（正则参数必须是字面量，加载时预编译）、`json.parse/stringify/schema_valid`（schema 必须是字面量）、`url.extract/is_valid/domain`、`code.detect/languages/contains_language`（与 block_code_execution 驱动共享检测器）、`text.contains_any/contains_all/word_count/char_count/lower/upper/trim`。**不提供 http 函数**：需要网络调用的逻辑使用 `generic_guardrail_api` webhook。
- 旧 custom_code 实例不导入、不转换（新系统不读取旧配置，§2.1；任意 Python 也无法可靠翻译），用户以 CEL 或 webhook 重写；附录 A 按"由 CEL / webhook 取代"验收。

**沙箱限制**（cel-rust（`cel-interpreter` crate）没有运行时 cost 限制与中断机制，因此采用"编译期估算 + 输入上限 + 隔离执行"三层）：

1. **编译期**（保存实例时执行，拒绝即 422）：
   - 程序源 ≤ 16 KiB，AST 节点 ≤ 2 000，嵌套深度 ≤ 32。
   - 推导式（`all/exists/exists_one/map/filter`）嵌套 ≤ 2 层；推导式的范围只能是输入变量的列表或其直接字段，不能是推导式产生的列表（禁止平方级构造）。
   - 静态 cost 估算：在 AST 上按"输入规模上界"（下条的上限）计算最坏情况代价：字符串函数代价 = O(len)，正则 = O(len × 状态数)，推导式 = 范围上界 × 体代价，字符串拼接/`+` 列表的结果长度按上界累加；总代价超过 `max_cost`（默认 10^7 单位，约 10 ms 量级，待基准校准）即拒绝。cost 模型借鉴 cel-go 的 `EstimateCost` 规则，在 `litellm-domain` 中实现为纯函数并有测试表。
   - 正则使用 `regex` crate（线性时间，无回溯），`size_limit` 1 MiB、`dfa_size_limit` 2 MiB；动态构造正则（非字面量参数）被拒绝。
2. **输入上限**（运行前裁剪/校验）：texts 总字节 ≤ 256 KiB（超出按实例 `on_oversize = fail_closed | evaluate_prefix | skip`，默认 fail_closed）、列表长度 ≤ 1 000、单个 JSON 参数 ≤ 64 KiB、`json.parse` 深度 ≤ 64。这些上限同时是编译期估算的输入规模。
3. **执行隔离**：在专用的有界线程池（默认 `min(4, cpu)` 线程）上执行，带 50 ms 软期限（超出计数并告警）与 1 s 硬期限；cel-rust 无法中断，超过硬期限的求值结果被丢弃、按 `on_error` 处理，该线程被标记为"失控"并从池中替换（线程继续运行直到结束，池的总线程上限 = 2 × 池大小，达到上限时该驱动的全部实例按 `on_unreachable` 处理并告警）。由于编译期估算已限定最坏代价，硬期限只是防御性兜底。
4. 内存：输入上限 + 拼接长度估算限定了结果大小；另设单次求值结果 ≤ 1 MiB（Modify 的 texts）。

#### 8.20.9 webhook（generic_guardrail_api）的安全要求

旧协议：POST `{api_base}/beta/litellm_basic_guardrail_api`，头 `x-api-key`，请求含 texts、images、tools、tool_calls、structured_messages、model、`request_data`（key hash、alias、user、team、end_user、org）、`request_headers`（白名单头原值，其余为 `"[present]"`），响应 `{action: BLOCKED|NONE|GUARDRAIL_INTERVENED, blocked_reason, texts, …}`（`generic_guardrail_api.py:50-671`）。新系统保持请求/响应 JSON 兼容（`schema_version = 1`），增加：

| 要求 | 设计 |
|---|---|
| 认证 | HMAC-SHA256 签名头 `X-LiteLLM-Signature: t=<unix>,v1=<hex>`，签名内容 `t + "." + body`，接收方应拒绝时间差绝对值大于 300s 的请求；每个 webhook 可同时存在 2 个 secret（轮换）；可选 mTLS 客户端证书（credential kind `tls_client`）；保留旧 `x-api-key` 与自定义静态头 |
| 传输 | 必须 https（platform_admin 可为全局实例放行内网 http）；经 §8.14 `UrlPolicy`（每次建连校验 IP，禁止重定向）；TLS 证书校验不可关闭（自签证书通过配置 CA 解决） |
| 超时与重试 | connect 2s，整体默认 10s、最大 30s；只对传输错误重试（`num_retries ≤ 5`）；响应体 ≤ 1 MiB，超出视为错误 |
| 出站同意 | 创建时声明 `data_categories ⊆ {content, images, tools, identity, headers}`，默认只有 content；组织级 webhook 由组织管理员确认；全局 webhook 对组织生效需该组织 `plugin_consents` 记录且同意的数据类别覆盖声明；未同意的类别在发送前剥离 |
| 身份数据 | `request_data` 中的 key 只发送 key_id（不发送 hash）；email 属于 `identity` 类别 |
| 头部 | 只转发白名单头的原值（与旧一致），`Authorization`、`Cookie`、`x-api-key` 永不转发原值 |
| 不扩权 | 响应只能改写请求中出现的 texts/images/tools/structured_messages 位置（逐项校验长度与位置）；不能修改 model、principal、metadata、tags、路由参数；未知字段忽略；`Route` 结果只来自 sensitive_data_routing 驱动，不来自 webhook |
| 失败 | 按 §8.20.4；签名、超时、错误全部计入熔断 |

同一安全要求适用于：logging webhook（§8.19.9）、认证 webhook（§8.21 自定义认证；额外要求：返回的 principal 映射只能选择已存在的实体，且不能高于 webhook 配置时绑定的最大角色）、告警 webhook（§8.22）。

#### 8.20.10 驱动清单（64 个注册名 + 旧式名）

缩写：pre/dur/post/log = pre_call/during_call/post_call/logging_only；preM/durM/postM = MCP 三模式；rt = realtime_input_transcription；AG = 实现统一检查接口；+S = 有流式检查。动作：B=阻断、M=遮蔽/脱敏、Mod=改写、F=仅标记、R=可还原遮蔽。所有驱动的凭证在新系统中存 `credentials`；"厂商 API"列为旧默认端点，未给默认值的需配置 `api_base`。除 bedrock 与 azure/prompt_shield 外其余驱动无计费单元（`guardrail_cost_per_unit` 为空，费用 0，不需要预占）。

| 注册名 | 旧目录 | 厂商 API | 模式 | 检查 → 动作 | 计费单元 | 凭证 / 关键配置 |
|---|---|---|---|---|---|---|
| aporia | `aporia_ai/` | POST `{base}/validate` | dur, post | messages、响应 → B | — | api_key、api_base（旧 env 名拼写为 `APORIO_*`） |
| bedrock | `bedrock_guardrails.py` | Bedrock Runtime `ApplyGuardrail` `POST /guardrail/{id}/version/{v}/apply`（SigV4）；checks 模式 `/guardrail-checks/invoke` | pre, post, dur, preM, durM; +S; AG | 文本、响应、图片 → B / M（ANONYMIZED） | 8 种 Bedrock 单元（§8.20.5），大内容分块 | guardrailIdentifier、guardrailVersion、AWS 凭证、region |
| dynamoai | `dynamoai/` | `{base}/v1/moderation/analyze/`（默认 `https://api.dynamo.ai`，头 `Authorization: Bearer`） | pre, post, dur（无 +S：旧 `async_post_call_streaming_iterator_hook` 只原样转发流、不检查，`dynamoai.py:447-461,472-476`） | 文本 → B | — | api_key（旧 env `DYNAMOAI_API_KEY`，新系统存 `credentials`）、api_base（`DYNAMOAI_API_BASE`）、policy_ids（`DYNAMOAI_POLICY_IDS`，逗号分隔）、model_id（`DYNAMOAI_MODEL_ID`，仅追踪） |
| guardrails_ai | `guardrails_ai/` | 自托管 Guardrails AI `{base}/guards/{guard}/validate` | post, pre, log | 最后消息 / 响应 → B | — | api_base、guard_name |
| lakera | `lakera_ai.py` | `POST {base}/v1/prompt_injection` | pre, dur | messages（含 tool 内容）→ 按类别阈值 B | — | LAKERA_API_KEY、category_thresholds |
| lakera_v2 | `lakera_ai_v2.py` | `POST {base}/v2/guard` | pre, dur, post | 文本 → B / M，on_flagged=monitor 时 F | — | api_key、project_id |
| presidio | `presidio.py` | 自托管 Presidio `{analyzer}/analyze` + `{anonymizer}/anonymize`（分块、有界并发） | pre, dur, post, log, preM, postM; +S; AG | 文本、MCP 参数 → 每实体 MASK/BLOCK；`output_parse_pii` 时 R（`<PERSON_1>` 编号 token，流式/Responses 还原）；`apply_to_output` 时遮蔽输出 | — | analyzer/anonymizer base、`pii_entities_config`、score 阈值、deny list、ad-hoc recognizers、language（默认 en）；配置 BLOCK 时分析失败强制 fail closed |
| hide-secrets | `E/litellm_enterprise/enterprise_callbacks/secret_detection.py` | 本地 secret 检测（detect-secrets 插件 + 正则） | pre; AG | 用户文本、tool 载荷、prompt → M `[REDACTED]` | — | detect_secrets_config；**[ENT]**，按行为重写（§8.20.11） |
| hiddenlayer | `hiddenlayer/` | `{base}/detection/v1/interactions` 或 v2 request/response evaluations；OAuth `auth.hiddenlayer.ai/oauth2/token` | pre, post; AG | 文本、图片 → B / M | — | client_id/secret、api_base、auth_url |
| aim | `aim/` | `{base}/fw/v1/analyze` + WebSocket `/fw/v1/analyze/stream`（默认 api.aim.security） | pre, dur, post; +S | 文本 → B / 匿名化 | — | AIM_API_KEY |
| cato_networks | `cato_networks/` | 同 aim 结构（默认 api.aisec.catonetworks.com） | pre, dur, post; +S | 文本 → B / M | — | CATO_API_KEY |
| pangea | `pangea/` | `{base}/v1beta/guard`（AI Guard） | pre, post | 文本 → B / 按 recipe 脱敏 | — | api_key、input/output recipe |
| crowdstrike_aidr | `crowdstrike_aidr/` | `{base}/v1/guard_chat_completions` | pre, post; AG | 文本、tools → B / 脱敏 | — | CS_AIDR_TOKEN、base_url；实现 fail_on_error |
| lasso | `lasso/` | `{base}/classify`、`/classifix`（默认 server.lasso.security/gateway/v3） | pre, dur, post | 文本、tool calls → B / M | — | api_key、user_id、conversation_id |
| pillar | `pillar/` | `{base}/api/v1/protect` | pre, dur, post, preM, durM | 文本 → B 或 monitor（`on_flagged_action`） | — | api_key、fallback_on_error、timeout |
| grayswan | `grayswan/` | `{base}/cygnal/monitor` | pre, dur, post; AG | 文本、tools → 按 violation 阈值 B / F | — | api_key、violation_threshold、reasoning_mode |
| panw_prisma_airs | `panw_prisma_airs/` | `{base}/v1/scan/sync/request` | pre, dur, post, log, preM, durM, postM; +S; AG | 文本、tool/MCP → B / M | — | api_key、profile |
| cisco_ai_defense | `cisco_ai_defense/` | `/api/v1/inspect/chat`、`/api/v1/inspect/mcp` | pre, dur, post, log, preM, durM（及 MCP post） ; +S | 文本、MCP 参数 → B / 采用净化改写 | — | api_key、timeout |
| azure/prompt_shield | `azure/prompt_shield.py` | `{base}/contentsafety/text:shieldPrompt?api-version=2024-09-01` | pre, dur; AG | 用户 prompt 与文档 → 攻击则 B | text record（1000 字符），`cost_tier` free/paid、`price_per_1000_text_records`，默认 `in_spend=false` | api_key、api_base |
| azure/text_moderations | `azure/text_moderation.py` | `.../contentsafety/text:analyze`（单次 ≤10k 字符） | pre, post; AG | 文本 → 按类别严重度 B | — | api_key、api_base、severity 阈值 |
| model_armor | `model_armor/` | `modelarmor.{loc}.rep.googleapis.com/v1/projects/{p}/locations/{l}/templates/{t}:sanitizeUserPrompt` / `:sanitizeModelResponse` | pre, dur, post, preM, durM, log; +S; AG | 文本、文件 → B 或以 sanitizedText 替换 | — | template_id、project_id、location（默认 us-central1）、GCP 凭证；实现 fail_on_error |
| openai_moderation | `openai/moderations.py` | `POST {base}/moderations`，模型 `omni-moderation-latest` | pre, dur, post; AG | 文本 → flagged 则 B | 走模型调用计费（moderation 模型价格，若目录有） | OPENAI_API_KEY 或引用某 deployment |
| noma | `noma/noma.py` | `/ai-dr/v2/prompt/scan`（默认 api.noma.security） | pre, dur, post, preM; +S | 文本 → B / 匿名化 / monitor | — | api_key、application_id、monitor_mode、block_failures、anonymize_input |
| noma_v2 | `noma/noma_v2.py` | `{base}/litellm/guardrail`（默认 `https://api.noma.security`，头 `Authorization: Bearer`；自托管 base 可无 key） | pre, dur, post, preM, durM; +S; AG（无 postM、log、rt；`noma_v2.py:140-146`） | 文本、MCP → B / M / monitor（`monitor_mode` 只记录不阻断；`block_failures` 默认 true，扫描失败即阻断） | — | api_key、application_id、gateway_name、monitor_mode、block_failures；流式：buffer_until_moderated、end_of_stream_only、sampling_rate、buffer_release_on_scan |
| tool_permission | `tool_permission.py` | 本地 | pre, post; +S | tool 定义、tool_calls → B 或 rewrite | — | rules `[{id, tool_name?, tool_type?, decision, allowed_param_patterns?}]`，首个匹配生效，`default_action`（默认 deny）、`on_disallowed_action`（block / rewrite） |
| zscaler_ai_guard | `zscaler_ai_guard/` | `https://api.us1.zseclipse.net/v1/detection/execute-policy` | pre, post; AG | 文本 → `action==BLOCK` 则 B | — | api_key、policy_id |
| javelin | `javelin/` | `{base}/{ver}/guardrail/{name}/apply` | pre | 最后用户消息 → B | — | api_key、api_base |
| enkryptai | `enkryptai/` | `{base}/guardrails/policy/detect` | pre, post, dur; +S; AG | 文本 → B | — | api_key、policy |
| ibm_guardrails | `ibm_guardrails/` | FMS 检测器 `{base}/api/v1/text/contents` 或 orchestrator `/api/v2/text/detection/content`（自托管） | pre, post, dur; +S | 文本 → 按分数 B | — | base_url、detector_id、auth token |
| litellm_content_filter | `litellm_content_filter/` | 本地：约 80 个预置正则（`patterns.json`）、32 个类别文件与 28 个策略模板（`P/guardrails/content_filter_data/`）、blocked_words；图片由 `image_model` 描述后过滤 | pre, post, dur, rt, preM, postM; +S; AG | 文本、tool/MCP 参数、图片描述 → BLOCK / MASK（流式缓冲保证跨 chunk 遮蔽） | 图片描述走模型调用计费 | patterns、categories、severity_threshold、blocked_words(_file)、competitor_intent；类别文件路径限制在内置目录（旧 `LITELLM_CONTENT_FILTER_ALLOW_EXTERNAL_PATHS` 不提供，文件改为上传到 DB） |
| mcp_security | `mcp_security/` | 本地 | pre | 请求 tools 中引用的 MCP server 未注册 → B 或告警（`on_violation` block/alert） | — | on_violation |
| onyx | `onyx/` | `{base}/guard/evaluate/v1/{api_key}/litellm` | pre, dur, post; AG | 文本 → B | — | api_key（旧放在 URL 路径中；新系统仍须如此调用，日志中对 URL 做脱敏） |
| promptguard | `promptguard/` | `{base}/api/v1/guard` | pre, post; AG | 文本、图片 → B / 脱敏 | — | api_key、block_on_error |
| xecguard | `xecguard/` | `/xecguard/v1/scan`、`/xecguard/v1/grounding` | pre, dur, post, log; AG | 整段对话、grounding 文档 → B | — | api_key、block_on_error |
| prompt_security | `prompt_security/` | `{base}/api/protect`、`/api/sanitizeFile` | pre, dur, post; AG | 文本、文件、图片、tool 结果 → B / Mod | — | api_key、user、system_prompt、check_tool_results |
| generic_guardrail_api | `generic_guardrail_api/` | `{base}/beta/litellm_basic_guardrail_api` | pre, post, dur, preM, durM, postM; AG | texts/images/tools → BLOCKED / NONE / GUARDRAIL_INTERVENED | — | api_base、headers、extra_headers；安全见 §8.20.9 |
| qualifire | `qualifire/` | `{base}/api/evaluation/invoke` 或 `/evaluate` | pre, dur, post; AG | 文本、tool 选择 → B / monitor | — | api_key、各项检查开关 |
| custom_code | `custom_code/` | 用户 Python | pre, dur, post, preM, durM, log; AG | allow/block/flag/modify | — | **由 `cel_rule` 与 webhook 取代**（§8.20.8） |
| ovalix | `ovalix/` | `{tracker}/tracking/custom_application/checkpoint` | pre, post; AG | 文本 → B / 纠正 | — | api_key、application_id、pre/post checkpoint id |
| microsoft_purview | `microsoft_purview/` | Graph `/users/{id}/dataSecurityAndGovernance/processContent` + `protectionScopes/compute`，Entra token | pre, post, log; +S | 文本 → DLP B 或仅审计 | — | tenant_id、client_id、client_secret |
| semantic_guard | `semantic_guard/` | 本地语义路由，需要 embedding 模型 | pre, post | 用户 prompt、响应 → 与路由模板相似度超阈值 B | embedding 调用作为附属 operation 计费（§8.18.8） | embedding_model（网关内 model group）、similarity_threshold、路由模板（prompt_injection、sql_injection） |
| mcp_end_user_permission | `mcp_end_user_permission/` | 本地（end user 的 object_permission） | pre; AG | 请求中的 MCP 工具 → 过滤移除（Mod） | — | 无（在 §8.10 授权中实现，注册名保留用于对等核对） |
| block_code_execution | `block_code_execution/` | 本地（围栏代码块检测） | pre, post, dur; AG | 文本 → 按语言与置信度 B / M | — | 语言列表、阈值 |
| akto | `akto/` | `{base}/api/http-proxy` | pre, post, preM, postM, log; AG | 消息、tool 结果、附件 → B | — | api_base、api_key、account_id、vxlan_id |
| mcp_jwt_signer | `mcp_jwt_signer/` | 本地 RS256 签名；可选拉取 IdP discovery/JWKS 与 introspection | preM | **为出站 MCP 调用签发 JWT**（iss、aud、sub、RFC 8693 `act`），可校验入站 token；提供 `/.well-known/jwks.json` | — | 签名密钥（KEK 包裹存 `credentials`）、issuer、audience、ttl；不是检查类 guardrail，新系统实现为 §8.10 上游认证方式，注册名保留用于对等核对 |
| llm_as_a_judge | `llm_as_a_judge/` | 经网关推理（Router） | pre, dur, post; AG | 最后一轮或响应 → 加权得分 < `overall_threshold`（默认 80）B 或记录 | judge 模型调用作为附属 operation 计费（§8.18.8），计入原请求作用域 | judge_model、criteria（权重） |
| deepkeep | `deepkeep/` | `{base}/v3/openai/beta/litellm_basic_guardrail_api` | pre, post, dur; AG | 文本、tools、图片 → B | — | api_key、firewall_id |
| qostodian_nexus | `qohash/` | generic API 子类（默认 `http://nexus:8800`） | 继承 generic; AG | 同 generic | — | api_base；转发 `x-qostodian-nexus-identifiers-*` 头 |
| rubrik | `rubrik/` → `integrations/rubrik.py` | `{url}/v1/before_prompt/openai/v1`、`/v1/after_completion/openai/v1`；另有批量日志 `/v1/litellm/batch` | pre 和/或 post（默认 post） | prompt、响应、tool calls → B；同时作日志 sink | — | api_key、webhook_url、sampling_rate、batch_size；日志部分拆为 §8.19 generic_api 预设 `rubrik` |
| vigil_guard | `vigil_guard/` | `{base}/v1/guard/analyze` | pre, post; AG | 文本、tool 参数 → B / 净化 | — | url、api_key；实现 unreachable_fallback |
| repelloai | `repelloai/` | `{base}/analyze/{stage}`（默认 argusapi.repello.ai/sdk/v1） | pre, post; +S | 文本、tools → B | — | api_key |
| singulr | `singulr/` | `{base}/api/v1/ai-gateway/litellm-v2` | pre, post, log, preM, postM; AG | 文本、图片、tools → B | — | api_key、enforcement_entity_id、guardrail_id、block_on_error |
| headroom | `headroom/` | `{base}/v1/compress`、`/v1/retrieve/{hash}` | pre, post; AG；deployment 级 hook | **压缩** tool 输出并注入 retrieve 工具（Mod） | — | api_base、api_key；改写 prompt，必须在第 2 步冻结前执行并重新估算上界 |
| compresr | `compresr/` | `{base}/api/compress/question-specific/`（+`/batch`） | AG（模式由配置） | 按问题压缩 tool 输出，注入 `compresr_retrieve`（Mod） | — | api_key；同 headroom 的冻结规则 |
| typesafe | `typesafe/` | `POST {base}/v1/systemone` | AG（模式由配置） | 置空无关 tool 结果（Mod，压缩） | — | api_key；同上 |
| straiker | `straiker/` | `/api/v1/detect/webhook` 或 `/api/v3/detect` | pre, post; AG | prompt、回答、tool calls → B（detect 模式仅记录） | — | api_key |
| alice | `alice/` | `{base}/v2/evaluate/litellm` | pre, dur, post; AG | 文本 → B / 按替换 M | — | api_key |
| reco | `reco/` | generic API 子类 | pre | 同 generic → B | — | api_base、tenant_id（头 `X-Reco-Tenant-Id`） |
| agent_365 | `agent_365/` | `{prod}/agents/tool-evaluation/evaluate`，Entra OBO token | preM | 待执行的 MCP 工具调用 → B | — | tenant_id、client_id、client_secret |
| llm_shield_proxy | `llm_shield_proxy/` | `/v1/guard/redact`、`/v1/guard/rehydrate(/stream)` | pre, post; +S; AG；deployment 级 hook | 文本、tools → R（请求脱敏，响应还原） | — | api_base、api_key |
| conduct | `conduct/` | Conduct Guard 网关（默认 `https://gateway.conductai.ai`）：HTTP POST `{base}/mcp`，JSON-RPC 2.0 `tools/call`（无 `initialize` 握手，响应为普通 JSON），工具 `guard_check_prompt`（提示）与 `guard_check`（MCP 动作），头 `Authorization: Bearer <agent_token>`、`X-Workspace-Id`、`X-Conduct-Session-Id`；响应取 `result.content[].text` 纯文本信封（`BLOCKED`/`PENDING approval`/`WARNING`/`advisory`/`ok`，`[rule:…]` 取 rule_id）。协议取自第三方 SDK `conduct-litellm-guard` 0.2.x 公开源码，以**原生驱动**实现（`generic_guardrail_api` 无法复现 JSON-RPC 信封与纯文本判定）；钉 SDK 0.2.x，**P8 契约测试**以抓包复核 wire 工具名与信封语法 | pre, preM; AG（响应方向直接放行，不检查，`conduct.py:52-53`） | 请求消息 → block/approval 判定 B，warning/advisory 判定 F，`ok` 放行；无法识别或无法解析的判定信封（不属于上列五种、缺 `result.content`、JSON-RPC `error`）按 `unreachable_fallback` 处理（默认 fail_closed → 503 `guardrail_unavailable`，§8.20.4），**绝不按放行处理**；`unreachable_fallback` 默认 fail_closed | — | api_base、agent_token（`cond_agt_*`）、workspace_id、tool_name（默认 `llm_call`）、unreachable_fallback、timeout（默认 8s） |
| airia | `airia/` | `{base}/v1/guardrails/litellm` | pre, post; AG | 文本 → B / M | — | api_key、api_base |
| wingback | `wingback/` | generic API 子类（`https://api.wingback.ai/connectors`） | 继承 generic; AG | 同 generic | — | integration_api_key、app_id |
| decision_model | `decision_model/` | decisions API 模型（经 Router `adecisions`） | pre, dur, post; AG | 请求、响应、tool calls → 按 check 阈值 B 或记录；流式抽样 | 模型调用作为附属 operation 计费（§8.18.8） | decision_model、checks（name/threshold/action）、max_concurrent_decision_calls |
| （新）cel_rule | — | 本地 CEL | pre, dur, post, preM, durM, postM, log, rt; AG | 用户规则 → allow/block/flag/modify | — | §8.20.8 |
| （新）sensitive_data_routing | 旧 hook `P/hooks/sensitive_data_routing.py` + `on_sensitive_data: route` | 本地，组合其他检测器 | pre | 检测命中 → Route 到 `sensitive_data_route_to_model`（`sticky_session_routing` 默认 true） | — | 见"proxy hooks 映射" |

旧式 guardrail 回调名（`callback_utils.py:185-362`）映射：`presidio` → presidio；`hide_secrets` → hide-secrets；`lakera_prompt_injection` → lakera；`aporia_prompt_injection` → aporia；`openai_moderations` → openai_moderation（企业 hook 版本行为见 §8.20.11）；`llamaguard_moderations`、`llmguard_moderations`、`google_text_moderation`、`banned_keywords`、`blocked_user_check` → §8.20.11；`detect_prompt_injection` → "proxy hooks 映射"中的 prompt_injection_detection；`azure_content_safety` → azure/text_moderations。

#### 8.20.11 企业 hook 的行为规范（按行为重写，不复制代码）

| 能力 | 输入 | 配置 | 行为 | 新实现 | 授权 |
|---|---|---|---|---|---|
| banned_keywords | pre_call 的消息文本；非流式响应内容；流式响应累计字符串 | 关键词列表 | 大小写不敏感子串匹配，命中返回 400 "Keyword banned" | `litellm_content_filter` 的 `blocked_words` 预设（action=BLOCK，matching=substring_ci） | `ent_guardrail.banned_keywords` |
| blocked_user_list | pre_call 请求体 `user` / `user_id` | 用户列表；DB EndUser `blocked` 标志（缓存 60s） | 在列表中或 blocked → 400 | 并入 §8.2 准入的 end_user blocked 检查（实体状态，非 guardrail）；列表形式作为 org 级 `blocked_end_users` | core（end_user 封禁是基础能力；列表配置同属核心，§8.17.4 表 A blocked user list） |
| google_text_moderation | during_call；拼接的消息文本；跳过非对话类调用 | 每类别置信度阈值（默认 `google_moderation_confidence_threshold` 或 0.8） | 任一类别超过阈值 → 400 | 驱动 `google_text_moderation`（Cloud Natural Language `moderateText`） | `ent_guardrail.google_text_moderation` |
| openai_moderation（企业 hook 版） | during_call；消息文本 | moderation 模型名 | 经 Router 调 moderation，flagged → **403** "Violated content safety policy" | `openai_moderation` 驱动 + `presentation = Error{403}` 预设 | 驱动 core，预设 `ent_guardrail.openai_moderation` |
| llama_guard | during_call；最后一条消息 | llamaguard 模型名、可选不安全类别提示模板 | 调用模型，回复含 "unsafe" → 400 | 驱动 `llama_guard`（经 Router 调指定 model group，作为附属 operation 计费（§8.18.8）），模板存 DB | `ent_guardrail.llama_guard` |
| llm_guard | during_call + 流式 | `llm_guard_api_base`；模式 all / key-specific（key 权限 `enable_llm_guard_check`）/ request-specific | POST `{base}analyze/prompt`，`is_valid=false` → 400，响应无效 → 500，否则以净化后 prompt 替换 | 驱动 `llm_guard`；三种模式由 §8.20.3 挂载机制表达（全局 default_on / key 挂载 / 请求参数） | `ent_guardrail.llm_guard` |
| secret_detection（hide-secrets） | pre_call；用户文本、tool 载荷、`prompt` | 插件选择（`detect_secrets_config`）；key 权限可关闭 | 检测到的 secret 替换为 `[REDACTED]`，记录遮蔽计数，不阻断 | 驱动 `hide-secrets`，检测器为 Rust 实现的规则集（覆盖 detect-secrets 的插件类别：AWS、Azure、GCP、GitHub、GitLab、Slack、Stripe、JWT、私钥、高熵字符串等；规则集列表在实现阶段对照旧插件清单逐项验收） | `ent_guardrail.secret_detection` |
| aporia_ai（企业 hook 版） | during_call 与 post_call；消息与响应 | api_key（`X-APORIA-API-KEY`） | `action == "block"` → 400 并附 Aporia 响应 | 并入 `aporia` 驱动 | core |

### 8.21 身份与单点登录 **[设计方决定，除注明者外]**

`app::identity` 负责：把外部身份断言（OIDC、SAML、SCIM、JWT、OAuth2、可信头、webhook）**映射为 §6.1 中已有的实体**（User、Membership、Team、ApiKey、ServiceAccount），产出 §8.1 的 `Principal`。**外部断言永远不能直接携带权限**：角色只能经由受上限约束的映射表得出（§8.21.6），限额与模型权限只来自 DB 实体。协议实现在 `infra-identity` 中，`app` 只依赖 `ports::identity` 的 trait（`OidcClient`、`SamlVerifier`、`JwksSource`、`TokenIntrospector`、`AuthWebhookClient`）。

#### 8.21.1 旧系统能力盘点（MIT 侧）

| 能力 | 旧实现 | 关键事实 |
|---|---|---|
| OIDC（Google、Microsoft、通用） | `P/management_endpoints/ui_sso.py`（`fastapi_sso`），`sso/custom_microsoft_sso.py`、`sso/litellm_http_client_sso.py` | 配置全部来自环境变量（`GOOGLE_CLIENT_ID`、`MICROSOFT_TENANT`、`GENERIC_*` 等 30 余个）；PKCE 可选（`GENERIC_CLIENT_USE_PKCE`，`ui_sso.py:4347`）；组到角色映射用 `GENERIC_ROLE_MAPPINGS_*`（`:1490-1521`，`determine_role_from_groups` 在 `:901`）；Microsoft 通过 Graph 拉取组（`:4709`）；`ALLOWED_EMAIL_DOMAINS`（`:3882`）；受限 SSO 组（`:3720`）；`PROXY_ADMIN_ID` 直接提升为管理员（`:2232`）；SSO 组可自动建 team（`create_litellm_team_from_sso_group`） |
| SAML 2.0 | `P/management_endpoints/sso/saml_sso.py`（`onelogin.saml2`，即 python3-saml，底层依赖 xmlsec1 C 库） | 有 `SAML_WANT_ASSERTIONS_SIGNED`、`SAML_ALLOW_UNSOLICITED`、`SAML_STRICT`；`handle_acs` 在 `:318`，防重放在 `:386`，InResponseTo 绑定在 `:416` |
| CLI SSO | `ui_sso.py:764`（`cli_sso_start`）及 `/sso/cli/*` | 会话 TTL 600s（`L/constants.py:1863`） |
| SCIM v2 | `P/management_endpoints/scim/scim_v2.py` | 以 PROXY_ADMIN 身份执行写入（如 `:1308,2040,3013`）；`DELETE /Groups` **删除整个 team**（`:3098-3130`）；`DELETE /Users` 把用户移出所有 team 并 block 其 key（`:2007-2055`）；admin_group 可把用户提升为 PROXY_ADMIN（`:457-474`）；占位用户合并（`:2106`） |
| JWT 认证 | `P/auth/handle_jwt.py`，配置结构 `LiteLLM_JWTAuth`（`P/_types.py:4875`） | JWKS（`JWT_PUBLIC_KEY_URL`，`get_public_key` 在 `:986`）、多 issuer、claim 字段映射、`user_allowed_email_domain`（`:1023`）、`role_mappings`（`:627`）、`scope_mappings`、`team_id_upsert`/`user_id_upsert`、OIDC userinfo（`:1034`）、`virtual_key_claim_field`、`unregistered_jwt_client_behavior`、`sync_user_role_and_teams`（`:2159`） |
| JWT → key 映射 | `P/management_endpoints/jwt_key_mapping_endpoints.py:150` | 键为 `(jwt_issuer, jwt_claim_name, jwt_claim_value)` |
| OAuth2 introspection | `P/auth/oauth2_check.py:121` | `OAUTH_TOKEN_INFO_ENDPOINT`；可从 introspection 结果读取 `OAUTH_USER_ROLE_FIELD_NAME`，即**角色来自外部** |
| oauth2-proxy | `P/auth/oauth2_proxy_hook.py` | 只允许身份字段，禁止映射角色头 |
| 自定义认证 | `P/proxy_server.py:7154`、`P/auth/user_api_key_auth.py:2250` | Python 函数返回完整的 `UserAPIKeyAuth`，**可以任意声明角色** |
| IP 与可信代理 | `P/auth/auth_utils.py:97-127`、`P/auth/ip_address_utils.py:144,230`、`P/auth/trusted_proxy_utils.py` | `use_x_forwarded_for` 会直接取 XFF 头（`auth_utils.py:99`）；新实现按可信代理逐跳解析 |
| 登录限流 | `P/auth/login_throttle.py:44-48` | 默认每个来源 10 次失败、60s 窗口、封禁 300s，IPv6 按 /64 聚合，同时按来源与用户名组合计数 |
| 密码策略 | `P/auth/password_policy.py:31-32,97,150` | 最短 12 位，可配置但不低于 8 位；HIBP 泄露检查 |
| 会话 | `P/management_endpoints/session_endpoints.py`，`/session/logout` | — |

旧系统存在三个多租户与安全隐患：外部断言可以直接给出角色（OAuth2 角色字段、custom auth、SCIM admin_group 提升为 PROXY_ADMIN）；SCIM 删除操作具有破坏性（删组即删 team）；按 email 关联账户。新设计在 §8.21.5 到 §8.21.8 中逐一封堵。

#### 8.21.2 统一模型：IdentityProvider 与作用域

- `identity_providers` 一行代表一个身份来源，`kind ∈ {oidc, saml, scim, jwt, oauth2_introspection, oauth2_proxy, custom_auth_webhook, custom_sso_webhook}`。kind 专属的配置放在 `config JSONB` 中，由 domain 按 kind 校验结构，与 `limit_policy` 的做法相同。secret（client_secret、SP 私钥、webhook HMAC 密钥、mTLS 客户端证书）**只能**通过 `credential_id` 引用 §8.13 的 `credentials`，不得内联在 config 中。
- **作用域**：`owner_org IS NULL` 表示平台级，由 platform_admin 管理；否则为组织级，由该组织的 org_admin 管理，并需要 `org_idp` 授权。各 kind 允许的作用域如下：

| kind | 平台级 | 组织级 | FeatureId |
|---|---|---|---|
| `oidc` | ✓ | ✓ | 平台级为核心；组织级需 `org_idp` |
| `saml` | ✓ | ✓ | `saml_sso`（组织级还需 `org_idp`） |
| `scim` | ✓ | ✓ | `scim`（组织级还需 `org_idp`） |
| `jwt` | ✓ | ✓ | `jwt_auth`（组织级还需 `org_idp`） |
| `oauth2_introspection` | ✓ | ✗ | `oauth2_introspection` |
| `oauth2_proxy` | ✓ | ✗ | 核心。依赖引导配置中的可信代理拓扑，只能是平台级 |
| `custom_auth_webhook` | ✓ | ✗ | 核心 |
| `custom_sso_webhook` | ✓ | ✗ | `custom_sso_webhook` |

  组织级只开放 OIDC、SAML、SCIM、JWT 四种。其余 kind 依赖平台网络拓扑，或能影响全平台的认证路径，交给组织会扩大攻击面。
- **组织级 IdP 的硬约束**：① 只能把用户放入**本组织**，role mapping 的目标只能是本组织或本组织的 team（§8.21.6）；② 不能产生 `platform_*` 或 `billing_admin` 角色；③ 不能链接已存在于其他组织的用户，除非该用户由平台 IdP 管理，且 platform_admin 显式批准链接；④ JWKS、userinfo、SAML metadata、webhook 等出站 URL 都经过 §8.14 的 `UrlPolicy`，只允许 https 和公网地址，不能使用平台管理员放行的内网例外。
- **secret 的引用方式（实现期回写，P6 Task 8、16、31，D34、E-T16-1）**：`identity_providers` 用 `credential_id` 与 `aux_credential_id` 两列引用 `credentials`，每种 kind 的含义由 domain 定义：OIDC 与 introspection 的 `credential_id` 是 client_secret；SAML 的 `credential_id` 是 SP 签名与解密 keypair，`aux_credential_id` 是轮换用的第二个 keypair；webhook 的 `credential_id` 是 HMAC 密钥，`aux_credential_id` 是可选的 mTLS 客户端证书（复用已有的 `tls_client`）。§8.13 的 `credential_kind` 为此增加 `identity_secret`（载荷是单个 secret 字符串）与 `saml_sp_keypair`（PEM 私钥加证书链），`scripts/schema.sql` 的 `credentials.credential_kind` CHECK 与 domain 枚举一致。内联的 SP keypair 在写入时由 `domain::credential::validate_keypair_pem` 校验（拒绝非 PEM、非私钥、RSA 小于 2048 位、P-256 与 P-384 以外的曲线、空证书链）；`secret://` 引用写入时读不到内容，所以在加载点对解析后的值再校验一次，加载点是 `SpKeypair::validated`，它另外只接受 RSA（§8.21.4）。运行期的凭证读取由 `ProviderSecrets` 实现 `OidcCredentials`、`SamlCredentials`、`WebhookCredentials` 三个 port，按 provider 所属组织的作用域从配置快照取密文，首次使用时解密。

#### 8.21.3 配置的单一事实来源 **[设计方决定]**

每一项配置只有一个事实来源，不存在两处同时生效的情况。

| 配置项 | 事实来源 | 理由 |
|---|---|---|
| `public_base_url`（用于拼接 redirect URI、ACS、SCIM base） | 引导 TOML | 属于部署拓扑；DB 不可用时登录页也要能给出正确地址 |
| 可信代理 CIDR、XFF 跳数 | 引导 TOML | 属于网络拓扑，每个请求都要用，必须先于快照加载可用 |
| cookie 属性（domain、secure）、会话存储（Redis） | 引导 TOML | 属于基础设施 |
| `master_key`、`break_glass` | 引导 TOML（已有，见 §8.1） | — |
| 授权 | DB（§8.17.6）；TOML 只做一次性导入 | — |
| IdP 配置、role mapping、域名认领、SCIM token、JWT 映射、组织认证策略 | DB | 组织管理员需要通过 API 自助管理；引导配置无法表达组织作用域，也不能热更新到所有实例 |
| 平台 IP 白名单、密码策略、登录限流参数、会话时长、HIBP 开关 | DB `platform_settings` | 运行期需要调整，经 §8.12 的 revision 热更新 |
| 首次启动时的平台级 IdP | seed 文件（§8.12 seed 语义，一次性导入后以 DB 为准） | 支持 GitOps 方式的首次启动，又不形成第二个事实来源 |

旧环境变量（`GOOGLE_CLIENT_ID`、`GENERIC_*`、`SAML_*`、`JWT_PUBLIC_KEY_URL`、`OAUTH_*`、`ALLOWED_EMAIL_DOMAINS`、`PROXY_ADMIN_ID` 等）**一律不读取**，与 §2.4"不提供 config.yaml 兼容"一致，也与"不迁移数据"的已定结论一致。

#### 8.21.4 浏览器 SSO：OIDC 与 SAML

**OIDC**（**实现期回写，P6 Task 20，E-T20-1**：授权码流程在 `infra-identity::oidc` 自写，不使用 `openidconnect` 与 `jsonwebtoken`。原因是 `openidconnect` 不在 lock 中，且密钥族与算法必须显式绑定。出站 HTTP 一律经 `infra-identity::http_bridge` 取得的 `infra-http` 客户端，遵守"reqwest 只在 infra-http 构建"的禁令。JWS 解析与验签只有一处实现，即 `infra-identity/src/jwks.rs`，OIDC id_token 与 API JWT（§8.21.8）共用，不得再写第二套。是否换用 `jsonwebtoken` 在 Task 33 前评估）：

- 只使用授权码流程，**PKCE（S256）强制开启**。`state`、`nonce`、`code_verifier`、`provider_id`、`return_to` 存在 Redis 的 `oidc:{state}` 中，TTL 10 分钟，回调时用 GETDEL 取出，保证只能用一次。`return_to` 只允许同源相对路径，旧系统 `validate_return_to` 的语义在 `ui_sso.py` 中。
- ID token 校验：签名（JWKS，算法白名单为 RS256/RS384/RS512/PS256/ES256/ES384/EdDSA）、`iss` 与 `aud` 精确匹配、`exp`/`iat`/`nbf` 允许 60s 时钟偏差、`nonce`、`azp`（多 aud 时）。从 discovery 文档获取端点，只在配置时与每 24h 刷新一次。
- **JWS 验签规则（实现期回写，E-T20-1）**：`alg` 只接受白名单，`none`、HMAC、`crit` 头一律拒绝，`jku`、`x5u` 与内嵌 `jwk` 头不读取；密钥族与算法绑定（P-256 密钥不能验 ES384），ES\* 签名只接受固定宽度的 r‖s（拒绝 DER），EdDSA 用 `verify_strict`，RSA 至少 2048 位；没有 `kid` 且 JWKS 有多个密钥时，只在允许该算法的受信密钥中逐个验证。身份键恒为 `(provider_id, sub)`，`claim_map.subject` 只允许 `sub` 或 `oid`，`email` 等可变标识在域层校验时拒绝。Microsoft 的 `tid` 与 Google 的 `hd` 在 provider 上固定。
- **JWKS 缓存（OIDC 与 API JWT 共用，实现期回写，P6 Task 20、23）**：缓存与拉取策略在 `infra-identity/src/jwks_cache.rs`，解析与验签在 `jwks.rs`。每个 `(provider, jwks_uri)` 一个槽位，每个 provider 在冷却窗口内最多拉取一次，**拉取失败也计入冷却**，所以冷缓存拉取失败后 60 秒内不会重试；一个 JWKS 最多 50 个 key，超过则整份拒绝；时间一律取调用方传入的 `now`。OIDC 的 `jwks_ttl` 默认 1 小时，没有过期副本（`max_age` 等于 `ttl`）；API JWT 的参数见 §8.21.8。同一 provider 的并发请求在槽位锁上串行，拉取不做单飞合并（接受）。
- **邀请与 SSO 开户（实现期回写，E-T20-1、E-T27-3）**：`jit_enabled=false` 的 provider 仍可因有效邀请开户（管理员的邀请动作即授权开户），无邀请则拒绝。邀请只在同时满足下列条件时匹配：IdP 断言邮箱可信（`email_verified=true` 或 §8.21.4 SAML 邮箱信任规则）、邮箱为 ASCII 且域名不在保留的 `.invalid` 下、邮箱域名属于**被邀请组织已验证**的域名（`verified_domain_org` 等于邀请的 `org_id`，否则组织可对任意第三方邮箱发邀请并经自己的 IdP 抢占全局唯一的邮箱）、组织级 provider 的组织等于邀请的组织。匹配只能消费邀请并创建新用户（`LoginPlan::InvitedJit`，按 `InviteUser` 硬点占席位），不得自动关联已有账户。Entra 默认不发 `email_verified`，因此无法经 SSO 消费邀请，这是已知限制（是否引入 `xms_edov` 另议）。
- **email 可信度**：每个 provider 配置 `email_trust`，取值为 `verified_claim`（要求 `email_verified=true`）或 `tenant_pinned`（issuer 固定到单一租户，例如 `https://login.microsoftonline.com/{tid}/v2.0`、带 `hd` 限定的 Google Workspace）。两者都不满足时，email **不能**用于 JIT 归属判断，也不能用于关联已有账户。
- 预置模板：`google`（可选 `hd` 限定）、`microsoft`（租户固定的 issuer；Graph 组拉取可选，所需权限为 `GroupMember.Read.All`，出站经 `infra-http`；组超额时按 `_claim_names` 回退到 Graph）、`generic`（Okta、Keycloak、Auth0 等）。旧 `GENERIC_USER_*_ATTRIBUTE` 对应 config 中的 `claim_map`。

**SAML 2.0**（需 `saml_sso` 授权）：

- **库选择**（**[用户决定]**，2026-11-03，正式记录 `docs/adrs/adr_034_saml_pure_rust_xml_signature.md`；原方案见 adr_009，已被 adr_034 取代）：验签走纯 Rust，不依赖 libxml2、xmlsec1、OpenSSL 等任何系统 C 库，Linux 部署不携带这些库。XML-DSig 验签引擎用 `bergshamra-dsig`、`-keys`、`-xml`、`-c14n`（均 `=0.11.1`）加 `uppsala =0.12.0`，只启用 `rustcrypto`，关闭 `legacy-algorithms`、`post-quantum`、`pkcs11`，精确版本钉死并 `cargo vendor`（排除出 workspace members）；SAML 协议层（Response/Assertion/Conditions 校验、重放、元数据、AuthnRequest 签名）在 `infra-identity` 自写；不依赖 `saml-rs`、`risaml`、`ribergshamra`、`saml`、`nornir-auth-saml`。该库的默认值不安全，必须由包装层全部收紧（逐条见 adr_034）：XSW 变体库返回 VALID 且没有 reduce 机制，必须按节点身份取用、按固定路径读字段；SHA-1 无法通过特性关闭，只能验签前预检；默认特性接受 MD5 与 1024 位 RSA；`verify(&str)` 允许 DOCTYPE；Reference 相对路径 URI 在验签前读 cwd 文件；XSLT/XPath 变换在验签前执行；属性数无上限；`element_text()` 只返回第一个文本节点（注释注入）。`infra-identity` 暴露网关自有的 `SamlVerifier` 包装，`bergshamra`/`uppsala` 的类型与默认值不进入 `app`/`domain`（这是可替换边界）。项目健康风险（单维护者、创建于 2026-02、加固 PR 未合并、无披露流程）由钉死、vendor、季度复审与攻击套件进 CI 缓解；CI 另设仅测试用的 xmlsec1 交叉验证作业，同一批攻击样本同时喂给 xmlsec1 与本验证器、结果必须一致，xmlsec1 只存在于该作业容器，不进生产镜像。触发条件（`bergshamra` 出现签名绕过且 30 天未修、12 个月无活动、攻击套件无法全部通过）与回退路径（xmlsec1 薄 FFI 封装或回到 `samael`，均需新 ADR）见 adr_034。未验证项（musl 与 aarch64-linux 构建、xmlsec1 交叉对比、ADFS SHA-384/512 样本、其余候选库的攻击样本）是 P6 Task 21 的入口条件。
- **加密断言（EncryptedAssertion）：V1 不支持，见 adr_034**（**已知缺口**，附录 A.3.7 登记）：解密需要用 SP 私钥做 RSA-OAEP，受无补丁的 RUSTSEC-2023-0071（Marvin）影响。收到加密断言时明确拒绝、返回清晰错误、不尝试解密；使用加密断言的 IdP 需在 IdP 侧改为只签名不加密，SAML provider 配置页提示这一点。重新启用的条件：Marvin 有补丁，或有经测试的常量时间 RSA-OAEP 解密实现，并需要新 ADR。
- **adr_009 的 10 项防线**（沿用，adr_034 逐项标注"库自带 / 包装层补 / 库层无法实现"；P6 必须实现并以真实样本先写失败测试，与库选择无关）：① XML 库之前的预解析守卫（256 KiB、拒绝 `<!DOCTYPE`/`<!ENTITY`、限深度与属性数）；② 签名包装（XSW）攻击测试，至少 8 种经典变体加重复 ID、多 Assertion、签名覆盖元素与消费元素不一致；③ 默认拒绝的算法表（只允许 RSA/ECDSA-SHA256/384/512、SHA-256/384/512 摘要、exc-c14n；无条件拒绝 SHA-1、MD5、HMAC、DSA、< 2048 位 RSA、`rsa-1_5`，拒绝表不可配置）；④ 只用预配置证书，忽略 `KeyInfo`；⑤ 时钟界限（60s 偏差，Conditions 与 SubjectConfirmationData 两端都校验）；⑥ Audience、Recipient、Destination、InResponseTo（`saml_req:{id}` GETDEL）；⑦ 重放缓存（全部 SAML 流程）`saml_replay:{assertion_id}` SET NX 至 NotOnOrAfter+偏差，Redis 不可用时 fail closed；⑧ Assertion 结构（默认 `WantAssertionsSigned`、任何加密 Assertion 一律明确拒绝且不尝试解密（V1 不支持，adr_034）、拒绝非 success `StatusCode`）；⑨ 身份字段只读规范化文本节点；⑩ 库版本门（`Cargo.lock` 钉死与 vendor、`cargo audit`、`cargo deny`，全套攻击样本进 CI，外加仅测试用的 xmlsec1 交叉验证作业；无系统 C 库，adr_034）。下列加固条目是这 10 项的设计侧摘要。
- **加固**：
  - SAMLResponse 解码后不超过 256 KiB；禁用 DTD 与外部实体（XXE），限制节点深度。**预检（实现期回写，P6 Task 21，E-T21-4）**：全部在 XML 库解析之前、对原始字节完成，依次为大小上限 256 KiB、拒绝 `<!DOCTYPE`/`<!ENTITY`、嵌套深度不超过 64、单个元素的属性数不超过 32、出现 `EncryptedAssertion` 即拒绝；随后对每个 `ds:Signature` 检查算法、变换与 Reference URI（相对路径、`file:`、xpointer 形式的引用一律拒绝，缺少 `Algorithm` 属性拒绝，XSLT 与 XPath 变换拒绝），`ds:Signature` 个数不超过 2（合法响应最多有 Response 与 Assertion 各一个，命名常量），再做唯一一次解析。解析后 NameID、属性个数与属性值长度另有上限。
  - 签名算法白名单为 RSA-SHA256 及以上与 ECDSA-SHA256 及以上；SHA-1（签名与摘要）、MD5、HMAC、DSA **无条件拒绝**：拒绝表固定在代码中、不可配置，配置只能收窄允许表（adr_009 第 3 项）。
  - 验签只使用 IdP metadata 中**预先配置的证书**，忽略消息自带的 KeyInfo 证书。
  - 默认要求 `WantAssertionsSigned=true`。
  - 只使用**被已验证签名的 Reference 实际覆盖的那个 Assertion 节点**（按节点身份取用，不按 ID 重新查找）；拒绝含多个 Assertion、重复 ID、任何加密 Assertion（V1 不支持，adr_034）、签名覆盖 Response 但 Assertion 在其外部等结构；Assertion 必须是根 Response 的直接子节点。**实现期回写（E-T21-4）**：Assertion 个数大于 1 一律直接拒绝，区分"嵌套"与"并列"只用于审计，沿 parent 链判断，不做两两祖先比较，使验签前对未认证输入的开销有界（1.2 万个同级 Assertion 在 2 秒内返回）。包装层用的 XSW 攻击样本为自行重建，编号对照 adr_034 评估报告 §3.1（`adr_xsw1` 至 `adr_xsw8`，另有"只有一个 Assertion 但签名覆盖不对"的 `extra_*` 变体）。
  - 校验 `Destination`、`Recipient`（等于本 provider 的 ACS）、`Audience`（等于 SP entityID）、`NotBefore`/`NotOnOrAfter`（允许 60s 偏差）、`SubjectConfirmationData`；断言有效期不得超过 7 天，超过即拒绝（重放缓存窗口上限为 7 天，窗口必须不短于断言可被接受的时间）。**实现期回写（E-T21-4）**：接受时的时钟偏差与重放保留的宽限是同一个常量 `ports::identity::SAML_CLOCK_SKEW_S`（60 秒），重放窗口上限为 `ports::sessions::MAX_REPLAY_MS`，不再各写一份。包装层自行以 `SamlExpectations.now` 判定 `NotBefore`、`NotOnOrAfter` 与 `IssueInstant`，`bergshamra` 只做 XML-DSig 验签。
  - SAML 邮箱信任：`email_verified` 必须为 `Some(true)` 才视为可信。SAML 协议没有 `email_verified` 概念，验证器只有当邮箱是从被已验证签名所覆盖的 Assertion 节点读出时才设为 `Some(true)`，邮箱不在签名覆盖的节点里则为 `None`（不可信）；SAML IdP 由管理员配置且证书被预置并固定，故签名覆盖的断言邮箱视为 IdP 声明的已验证邮箱（P6 计划 E-T21-0b）。组织级 JIT 仍要求邮箱域名属于该组织已验证的域名，`EmailInUse` 规则不变，邮箱规范化沿用 domain 的统一函数。
  - SP 发起时校验 `InResponseTo`，与 Redis 中 `saml_req:{id}` 绑定。IdP 发起默认关闭。重放缓存适用于**全部** SAML 流程（SP 发起与 IdP 发起）：Assertion ID 以 SET NX 写入 Redis `saml_replay:{assertion_id}`，保留到 NotOnOrAfter + 允许的时钟偏差（60s），重复使用即拒绝；Redis 不可用时 fail closed（adr_009 第 7 项）。重放键按 provider 隔离，同一 Assertion ID 出现在两个 provider 不算重放。
  - **SP 发起的登录 CSRF 绑定（实现期回写，E-T21-2）**：与 OIDC 一致，`saml_start` 返回 32 字节随机 `binding`，FlowStore 只存其 SHA-256；`saml_acs` 在验签之前以常量时间比较，不符返回 `BindingMismatch`。`binding` 放入独立 cookie 由 api-http 负责（实现期回写，P6 Task 28，见下一条）。IdP 发起（unsolicited）默认关闭，开启时没有 binding 校验，但仍受重放缓存与 provider 的 allowed 配置约束。
  - **浏览器流的 binding cookie（实现期回写，P6 Task 28，E-T21-2(6) 的落地与偏离）**：OIDC 与 SAML 各用一个独立 cookie（`litellm_oidc_binding`、`litellm_saml_binding`），都是 `HttpOnly`、`Path` 限定在各自的路由前缀（`/auth/v1/oidc`、`/auth/v1/saml`）、`Max-Age` 600 秒，流程结束（成功或失败）时都清除，所有回复带 `Cache-Control: no-store`。OIDC 的 cookie 为 `Secure; SameSite=Lax`。**SAML 的 cookie 为 `Secure; SameSite=None`，不同于 OIDC，偏离 E-T21-2(6) 原写的"属性同 OIDC（Lax）"**：SAML 响应由 IdP 页面经跨站 POST 送到 ACS，浏览器不会在跨站 POST 上附带 `Lax` cookie，按 Lax 设置则每一次 SP 发起的登录都会因没有 binding 而失败。取舍是，`SameSite=None` 让这个 cookie 在跨站请求中也会发出，因此防登录 CSRF 的责任不再由 cookie 属性承担，而由两道校验承担：`InResponseTo` 与 Redis 中 `saml_req:{id}` 的 GETDEL 绑定（攻击者拿不到受害者发起的请求 id，也不能让同一请求被用两次），以及断言重放缓存（§8.21.4 加固条目）。binding 比较仍在验签之前以常量时间进行。仅在明文 http 的开发配置（`secure = false`）下，SAML cookie 退回 `Lax`，因为浏览器不接受不带 `Secure` 的 `SameSite=None`。
  - **ACS 为每个 provider 一个地址（实现期回写，P6 Task 28）**：`POST /auth/v1/saml/{provider_id}/acs`，与 `Recipient`、`Destination` 的"等于本 provider 的 ACS"一致；Task 21 的实现曾用固定的 `/auth/v1/saml/acs`，已改为按 provider 推导。ACS 成功与失败都以 303 重定向（POST 之后必须用 GET 跟随），OIDC 回调为 302；请求体必须是 `application/x-www-form-urlencoded`，表单不超过 384 KiB（超出返回 413），其他媒体类型返回 415。
  - **浏览器流的错误码（实现期回写，P6 Task 28，E-T20-1(6)）**：失败一律重定向到 `/ui/login?error=<code>`，`<code>` 只有 `login_failed` 与 `license_required` 两种。`SsoError` 因 E-T20-1(6) 保持粗粒度（`Refused` 同时覆盖邮箱已被占用、未被邀请、策略拒绝等），所以 `email_in_use` 与 `throttled` 不会出现在浏览器登录流中，这样登录页也不会成为邮箱存在性或限流状态的探测面。`return_to` 只接受同源相对路径，不合格时回到 `/`。
  - **拒绝原因的展示**：拒绝原因只进入 app 层与审计，不对终端用户展示。攻击者可控的文本（`Algorithm`、`Status` 等）在进入日志前截断到 128 字节并做 Debug 转义（`ports::identity::display_untrusted`）。
  - NameID 与属性值都从**规范化后的文本节点**读取，防止注释注入，对应 CVE-2017-11427 这一类问题。
- SP metadata 通过 `GET /auth/v1/saml/{provider_id}/metadata` 提供。SP 签名证书来自该 provider 的 credential，支持请求签名（AuthnRequestsSigned）与双证书轮换。
- **SP 密钥只支持 RSA（实现期回写，E-T21-2、E-T21-4）**：`authn_requests_signed` 开启时，SP 私钥只能是 RSA（至少 2048 位）。EC 私钥在加载时由 `SpKeypair::validated`（经 `domain::credential::validate_rsa_keypair_pem`）拒绝，不是每次 `saml_start` 才拒；`SpKeypair` 字段私有，防止绕过校验。原因是 `crypto-bigint 0.5.5`（经 `p256 0.13`）的 RUSTSEC-2026-0387 与 SP 的 ECDSA 签名相关，且没有兼容的升级可采用；EC 公钥仍可发布在 metadata 中。RSA 私钥签名 AuthnRequest 恰好是 RUSTSEC-2023-0071（Marvin）的私钥运算面，而 `saml_start` 是未认证路由，该公告在 `deny.toml` 中记录了原因与复核日期（2026-12-05），不得静默忽略。
- **IdP 证书到期（实现期回写，E-T21-4 S8）**：验签时不查证书有效期（避免 IdP 证书轮换事故）。写入 provider 配置时拒绝已过期证书、30 天内到期告警；运行期到期临近记 WARN（`saml_start` 已实现）。**已接线（P6 Task 31，E-T21-5）**：`ProviderAdmin` 在创建、带 `config` 的更新与启用 SAML provider 时调用 `SamlVerifier::check_idp_metadata`，已过期的证书与读不出的元数据以 `IdentityError::Validation` 拒绝，30 天内到期写 WARN `saml_idp_certificate_ending`（用例 `app::identity::providers::{saml_provider_writes_refuse_an_expired_signing_certificate, enabling_a_saml_provider_rechecks_its_stored_certificate}`）。`SamlCredentials` 的生产实现（`ProviderSecrets`）经 `SpKeypair::validated` 构造 SP 密钥，EC 私钥在加载时拒绝。

**两种 SSO 共用的回调后处理**（对每次登录运行同一个 domain 用例 `resolve_login(assertion) -> LoginOutcome`）：

1. 用 `(provider_id, subject)` 查 `user_identities`。subject 取 OIDC 的 `sub` 或 SAML 的持久化 NameID。命中即为该用户。**禁止按 email 自动关联**。
2. 未命中时执行 JIT（§8.21.5）。
3. 调用 `custom_sso_webhook`（如已配置并获得授权），只能补充 `display_name`，以及从映射表允许的组中**选择**分组（§8.21.8）。
4. 按 §8.21.6 同步角色与成员关系。
5. 检查用户状态与组织 `auth_policy`。用户被禁用、组织要求的 IdP 与本次不符时，登录失败。
6. 签发服务端会话（§8.21.10）。

#### 8.21.5 JIT 开户与组织归属

- **平台级 IdP**：JIT 创建不属于任何组织的 User，不带角色，与 §8.1"未映射用户只获得登录资格"一致。组织成员关系只能来自 role mapping 或管理员邀请。
- **组织级 IdP**：只有同时满足以下条件才允许 JIT：provider 开启了 `jit_enabled`；email 可信（§8.21.4）；email 域名属于**本组织已验证**的域名（`org_email_domains.status = verified`）。新用户的 `home_org_id` 等于该组织，并计入 `idp_users` 等计数器（§8.17.9，事务内执行）。
- **域名认领**：org_admin 发起认领后，系统生成 DNS TXT 挑战（`_litellm-verify.<domain>`），由 §8.16 任务通过 `infra-http` 的 DNS resolver 验证。离线部署可以改由 platform_admin 人工批准。**同一个域名全局只能被一个组织认领**（唯一约束），防止组织 B 认领 `acme.com` 来截获 A 的用户。
- **邀请与关联（实现期回写，P6 Task 27，E-T27-2、E-T27-3、E-T27-4）**：邀请不预建用户、不占席位，也不在邀请时检查邮箱是否已属于某个账户（预建全局唯一的用户行会使邮箱存在性在邀请时可被探测，是被推翻的旧设计）。`invitations` 行只带 org、可选 team、规范化邮箱、角色、邀请者与过期时间，同一邮箱可同时有多个组织的 pending 邀请。已有账户的判定只发生在 `claim`，对持有邮箱所发 token 的人才返回"该邮箱已有账户"（`AccountExists`），不泄露给邀请者；席位在 `claim` 创建用户时按 `InviteUser` 硬点计（超限返回 `LicenseLimit`），邀请本身不受席位限制。邀请链接永不返回给邀请者，只经 `InvitationDelivery` 端口发往被邀请邮箱（详见 §8.23.23）。SSO 登录按 §8.21.4 的邀请匹配规则消费邀请并创建新用户，不自动关联已有账户。其他账户合并只能由管理员显式发起（`POST /admin/v1/user-identities/merge`），这对应旧系统 SCIM 占位用户合并 `scim_v2.py:2106`；合并同时作废该邮箱的全部 pending 邀请（范围是全部组织，审计 details 记录作废条数）。**当前限制**：已有账户（含平台管理员与 SSO 用户）无法通过邀请加入第二个组织，"已登录且邮箱已验证的账户接受邀请，只加成员关系不建用户"的路径在 Task 28 没有交付（公共面只有 `get_token` 与 `claim_token`，二者只服务本地密码新用户），仍然是未完成项，登记 Task 29 与 Task 31 评估落点，在其落地前由管理员直接加成员关系。
- 旧 `ALLOWED_EMAIL_DOMAINS` 与"受限 SSO 组"（`ui_sso.py:3720`）在新系统中对应 provider config 的 `allowed_email_domains` 与 `required_groups`，校验在 `resolve_login` 第 5 步执行。

#### 8.21.6 角色映射与上限

- `idp_role_mappings` 中一行表示"`match` → `target`"：`match` 为 `(group | claim_value | scim_group, value)`；`target` 为平台角色、`(org_id, org_role)` 或 `(team_id, team_role)` 三者之一（CHECK 约束保证恰好一个）。
- **上限链**：`mapping.role ≤ provider.max_role ≤ 创建者当时的角色`，在写入时由 domain 校验，在评估时**再次**校验，因为 provider 的 `max_role` 可能已被下调。组织级 provider 的 `max_role` 不得高于 `org_admin`。只有平台级 provider 可以映射 `platform_*` 角色，而且需要 platform_admin 在该 mapping 上显式确认（`confirm_platform_role = true`，写审计）。`billing_admin` 不允许通过 IdP 映射，只能由 platform_admin 委派（§6.2）。
- **同步模式** `role_sync ∈ {sync, jit_only}`。`sync` 模式下每次登录或 SCIM 推送时，增删**本 provider 授予的**成员关系与角色。成员关系记录 `granted_by_provider_id`，手工授予的成员关系始终不受 IdP 影响。`jit_only` 模式只在首次登录时授予。
- **保护**：不能通过 IdP 同步移除最后一个 platform_admin。必须至少保留一个持有本地凭证的 platform_admin 或可用的 break-glass，否则同步该项失败并告警。

#### 8.21.7 SCIM v2 服务端（需 `scim` 授权）

- **路由**：`/scim/v2/{Users,Groups,Schemas,ResourceTypes,ServiceProviderConfig}`，与旧路径相同，方便 IdP 侧配置。请求所属的 provider 由 token 决定。
- **token**：`scim_tokens` 存 `scim-<prefix8>-<secret32>` 的 SHA-256 与 prefix，字段有 `provider_id`、`expires_at`（默认 1 年，上限 2 年）、`allowed_cidrs`、`revoked_at`、`last_used_at`。明文只在创建或轮换的响应中返回一次（规则同 §6.1）。token **只能访问 `/scim/v2/*`**，不能调用推理或管理 API。每个 provider 最多 2 个有效 token，便于轮换。
- **作用域**：
  - 组织级 SCIM：开户的用户属于本组织；Group 对应本组织的 team。
  - 平台级 SCIM：开户的用户不属于任何组织；Group 只有在 platform_admin 预先配置了 `scim_group_links`（external group → team）或 `auto_create_team_org_id` 时才落到 team，否则只记录 Group，不产生成员关系。
- **Group 与 team 的映射**：`POST /Groups` 默认创建由该 provider 管理的 team（`teams.managed_by_provider_id`），也可以由管理员链接到已有 team。成员关系默认是 `member`，更高的角色只能经由 `idp_role_mappings`（`scim_group` 类型）获得，并受上限链约束。旧系统 admin_group 提升为 PROXY_ADMIN 的做法（`scim_v2.py:457-474`）只在平台级 provider 中保留，且必须经过 §8.21.6 的显式确认。
- **防止大规模撤销**：
  1. `DELETE /Users/{id}` 和 `active=false` 都**停用**用户：其 key 进入 blocked，会话失效，按 §6.1"禁用 User"规则处理；不删除用户，也不吊销 key。只有管理员才能物理清理，有保留期。
  2. `DELETE /Groups/{id}` 只**解除** provider 授予的成员关系，并把 team 标记为 `scim_detached_at`，**不删除 team**。删除 team 涉及 key 与计费级联，必须由管理员执行（§6.1）。这与旧系统删组即删 team 的行为（`scim_v2.py:3098-3130`）不同，是有意为之。
  3. **熔断**：每个 provider 维护一个滑动窗口（默认 15 分钟）内的破坏性操作计数。停用、移除成员、把 members 整体替换为更小集合的 PUT/PATCH，按实际受影响的人数计入。超过 `max(50, 10% × 该 provider 管理的活跃用户数)` 时熔断：此后的破坏性请求返回 503，带 SCIM 错误体与 `Retry-After`，同时告警（新告警类型 `scim_change_guard_tripped`）；非破坏性请求不受影响。管理员核对后，可以批准一个限时窗口（`POST …/scim-guard/approve`），或者吊销 token。阈值可按 provider 配置，但不得关闭。
  4. **影子模式**：新建 provider 可以设为 `mode = shadow`，此时只计算并记录变更差异，不落库，用于首次接入时核对。
  5. 授权失效时返回 403（§8.17.4），网关数据不变。IdP 侧的失败重试不会造成撤销。
- **限额**：开户与重新激活在写事务内执行 `users` 与 `idp_users` 计数（§8.17.9）。
- `externalId` 存在 `scim_external_ids` 中，按 `(provider_id, resource_type, external_id)` 唯一，保证幂等。PATCH 按 RFC 7644 的操作语义执行，过滤器只支持旧系统用到的子集（`userName eq`、`externalId eq`、`displayName eq`）。
- **HTTP 路由层（实现期回写，P6 Task 28，E-T28-1）**：
  - token 只从 `Authorization: Bearer` 读取，且只有 `Scim::authenticate` 解析 `scim-` 前缀的 token，所以 SCIM token 无法用于其他路由是结构性的，不靠路由层的检查。包括 `/scim/v2`、`/scim/v2/`、`ServiceProviderConfig`、`Schemas`、`ResourceTypes` 在内的发现路由也先认证。
  - 先认证、后读请求体，请求体上限 1 MiB，所以未认证请求不付出解析成本。回复的 `Content-Type` 为 `application/scim+json`，错误体照 RFC 7644 §3.12（`schemas` 为 Error 消息、`status` 为字符串），熔断的 503 带 `Retry-After`。
  - **每源失败节流**：token 无效的请求按来源（IPv6 按 /64 聚合）计入失败，成功请求不清零，封禁后返回 429；计数存储不可用时 fail closed，请求被拒绝而不是放行。节流参数不另设默认值，一律取 `platform_settings` 的 `login_throttle`，与密码登录同一策略（§8.21.10）。
  - 旧 `/scim/v2/placeholders` 两条路径不提供，其能力由 `user-identities/merge` 承担（§8.21.14）。

#### 8.21.8 API 认证：JWT、JWT → key、OAuth2、可信头、认证 webhook

所有方式都在 §8.1 的解析链中执行，顺序固定：`sk-` 前缀的 virtual key → JWT（三段式且 `iss` 命中已启用的 jwt provider）→ OAuth2 introspection（已配置时）→ custom auth webhook（已配置时）。可信头是独立的入口条件：只有请求来自可信代理时才检查（见下）。前一种方式的结论是"格式不匹配"时才尝试下一种；结论是"格式匹配但校验失败"时直接返回 401，不继续尝试，避免多种方式之间的混淆攻击。

**JWT**（需 `jwt_auth` 授权）：

- provider 由 `(iss, aud)` 唯一确定，启用的 jwt provider 在 `(issuer, audience)` 上有唯一约束。对于多租户 issuer（Entra common、Google），组织级 provider 必须固定租户 claim（`tid` 或 `hd`），写入时校验。
- JWKS 规则：`jwks_uri` 经过 `UrlPolicy`；缓存 TTL 默认 10 分钟（对应旧 `public_key_ttl`），JWKS 拉取失败时最长可使用过期副本 1 小时（对应旧 `public_key_stale_ttl`）；遇到未知 `kid` 时触发刷新，每个 provider 每分钟最多 1 次；JWKS 最多 50 个 key。**实现期回写（P6 Task 23）**：缓存与拉取策略与 OIDC 共用同一实现（`infra-identity/src/jwks_cache.rs`，见 §8.21.4）。冷却是每个 `(provider, jwks_uri)` 的拉取间隔，默认 60 秒，**拉取失败同样启动冷却**，不论到来多少 token；冷却内以及拉取失败时，只要副本年龄不超过 1 小时（`jwks_max_age`），仍用它已有的 key，更老的副本绝不使用；副本在 10 分钟内（`jwks_ttl`）且含所需 `kid` 与算法的 key 时不拉取。一个 JWKS 超过 50 个 key 整份拒绝（OIDC 此前的上限 32 随之改为 50，OIDC 因共用冷却，拉取失败后同样 60 秒内不重试）。key 解析与验签只在 `jwks.rs`，`jwt.rs` 只有 claim 规则。
- 算法使用白名单，禁止 `none` 与 HS\*，以免出现非对称/对称算法混淆。`kid` 必填。要求 `exp - iat ≤ max_token_lifetime`（默认 24h），时钟偏差 60s。**实现期回写（Task 23）**：域层允许表为 RS256/RS384/RS512/PS256/PS384/PS512/ES256/ES384/EdDSA，验签只实现 RS256/RS384/RS512/PS256/ES256/ES384/EdDSA；PS384 与 PS512 在允许表中但没有实现，按 fail closed 以 `AlgNotAllowed` 拒绝。header 的 `kid` 与 `alg` 在取 key 之前先检查，缺失则不发起任何拉取。API JWT 只靠 `audience` 绑定 provider，不校验 `azp`（`JwtConfig` 没有期望的 client id，与 OIDC id_token 不同）。
- **claims 映射**（config 的 `claim_map`，对应旧 `LiteLLM_JWTAuth` 中的字段）：`user_id`、`email`、`team_id`/`team_ids`、`org_id`（组织级 provider 中忽略该字段，组织固定为 owner_org）、`roles`（经 `idp_role_mappings` 映射，不直接采信）、`scopes`（经映射表转换为 §6.2 的 key scopes，`admin:*` 需要 provider 显式允许并受上限链约束）、`end_user`。
- **Principal 归属**：domain 规则是"每个计费请求必须有确定的 team"（§6.1）。因此 JWT principal 的 team 必须解析为该 provider 作用域内一个存在且可用的 team；解析不出时按 `unregistered_behavior ∈ {reject, default_team}` 处理，默认 `reject`。限额与模型权限取 team、membership、组织的交集，与 key principal 相同。`user_id_upsert` 视为 JIT，遵守 §8.21.5 与 §8.17.9。
- **回退团队必须落在 provider 的 `owner_org` 内（实现期回写，E-T23-1，安全）**：JWT 与 introspection 选出团队时，`team: None` 的回退、`default_team` 回退与显式声明的团队都被限制在 provider 的 `owner_org`（`Selection.scope_org`）内。`default_team` 落在 provider 组织之外时拒绝并记 `team_outside_provider_scope` 警告；声明的团队落在作用域之外即使配置了默认团队也拒绝，多个候选团队声明时取第一个在作用域内者。用户属于多个组织时，回退团队仍是 provider 组织内的那个。平台级 provider 的作用域不受此限。
- **判决缓存（Task 23、E-T23-1）**：JWT 与 introspection 的判决共用一个缓存，键为 `sha256(方法 ‖ provider id ‖ token)` 加身份目录的 `generation`（`Directory` 快照内单调递增的重建计数，在查 provider 之前读取）。所以同一 token 在不同方法或不同 provider 下不会共用判决，目录重建（包括 issuer 被移除）后旧判决立即失效。允许判决缓存不超过 60 秒，拒绝判决缓存 10 秒。`owner_org` 创建后不可变，因此没有"重载缩小 `owner_org`"的情形。
- **claims 与 scopes 的实现细节（Task 23）**：映射得到的 scopes 只有 inference 与 mcp，`admin:*` 仅在 provider 的 `allow_admin_scopes` 开启时保留，`guardrails`、`workflows`、`key:claim_self` 丢弃；管理权限取 scope 与用户角色行的交集。`roles` claim 经 `idp_role_mappings` 与 provider 的 `max_role` 同步为成员关系，复用 SSO 登录代码（渠道 `Jwt`，限额点 `JwtUpsert`，不处理邀请，不调 SSO webhook）。JWT 命中 key 映射时 `actor = subject` 目前只写日志（`jwt_key_mapped`），`Principal` 没有对应字段，写入 trace 与审计随 api-http 与审计接线再落地。
- OIDC userinfo 补充 claims（旧 `oidc_userinfo_enabled`）可选，结果按 token hash 缓存，TTL 不超过 token 剩余有效期。

**JWT → virtual key 映射**（需 `jwt_key_mapping` 授权）：`jwt_key_mappings` 的键为 `(provider_id, claim_name, claim_value)`，目标是一个 key_id。被映射的 key 必须属于该 provider 的作用域（组织级 provider 只能映射本组织的 key）。命中映射后，principal **就是该 key**，限额、计费和 scopes 全部来自该 key，JWT 的 subject 作为 `actor` 写入 trace 与审计。对等附录 A.2 的 `/jwt/key/mapping/*`。

**OAuth2 introspection**（需 `oauth2_introspection` 授权，只能是平台级）：按 RFC 7662 调用 introspection 端点，客户端凭证来自 credential。要求 `active=true`，可按配置校验 `client_id`/`aud`。正结果缓存 `min(exp - now, 60s)`，负结果缓存 10s。端点故障时返回 503，fail-closed。introspection 结果**只能用于选择身份**：用 `user_field` 与 `team_field` 选出已存在的 User 与 Team；旧 `OAUTH_USER_ROLE_FIELD_NAME` 改为经 role mapping 映射。

**oauth2-proxy 可信头**（核心，只能是平台级）：只有直连对端 IP 落在引导配置的可信代理 CIDR 中时，才读取配置的身份头（`user_id`、`email`、可选 `team`）。来自非可信对端的请求**先剥离**这些头再继续处理，防止伪造。延续旧系统的身份字段白名单（`P/auth/oauth2_proxy_hook.py`），不接受角色头。

**custom auth webhook**（核心，只能是平台级；替代旧 Python `custom_auth`）：

- 请求：`POST` 到配置的 https 端点。请求体是 JSON：`{method, path, client_ip, headers: <配置白名单中的头>, credential_sha256}`，**不发送原始凭证或请求正文**，除非显式配置 `forward_credential=true`；即使配置了，也只发送 Authorization 头。
- 双向认证：请求带 `X-LiteLLM-Signature: t=<unix>, v1=HMAC-SHA256(secret, t + "." + body)`，接收方应拒绝 ±300s 之外的时间戳；也可选用 mTLS 客户端证书。webhook 的响应同样需要 HMAC 签名，网关会校验，防止响应被篡改。
- 响应：`{decision: allow|deny, principal: {key_id} | {user_id, team_id} | {service_account_id}, ttl_seconds}`。**webhook 只能从已存在的实体中选择身份，不能声明角色、scopes、限额或模型权限**，这些全部来自 DB 实体，所以不可能借 webhook 提升权限。所选实体必须处于可用状态，否则返回 401。
- 超时默认 2s，上限 5s；超时或出错一律 fail-closed（返回 503）。允许的结果按 `credential_sha256` 缓存，TTL 为 `min(ttl_seconds, 60s)`，拒绝结果缓存 10s。设有熔断器，连续失败时告警。
- `mode ∈ {exclusive, fallback_after_keys}`，对应旧 `custom_auth_settings`：`exclusive` 表示所有非 `sk-` 凭证都交给 webhook；`fallback_after_keys` 表示 key 认证失败后才调用 webhook。

**custom SSO webhook**（需 `custom_sso_webhook` 授权）：在 §8.21.4 回调后处理的第 3 步调用，协议与认证方式同上。返回值只能是 `{display_name?, groups?: [string]}`。groups 只有经过 `idp_role_mappings` 才产生效果，所以同样无法提升权限。

#### 8.21.9 网络控制：IP 白名单与可信代理

- **客户端 IP 的确定**：直连对端不在可信代理 CIDR 中时，直接使用对端 IP；在可信代理中时，从 XFF 右侧开始逐跳剥离可信代理，取第一个不可信的地址（参考 `P/auth/ip_address_utils.py:230`）。**不再提供**旧系统 `use_x_forwarded_for` 那种直接采信 XFF 的模式（`P/auth/auth_utils.py:99`）。
- **白名单层级**：平台级在 `platform_settings`，属于核心；组织级在 `organizations.allowed_cidrs`，key 级在 `api_keys.allowed_cidrs`，SCIM token 级在 `scim_tokens.allowed_cidrs`，这三层需要 `scoped_ip_allowlist` 授权。各层之间取**交集**，请求必须同时满足每一层已配置的白名单，未配置的层视为不限制。
- 适用范围：推理、管理 API、SCIM、登录端点。平台白名单可以为登录端点单独配置。
- 不在白名单内的请求返回 403，并计入 `authfail:{ip}` 的统计（§8.1）。

#### 8.21.10 本地账户、登录安全与会话

- **本地凭证**：password hash 使用 argon2id（m=19 MiB，t=2，p=1，按 OWASP 建议；参数存在 hash 字符串中，可以升级）。密码策略存在 `platform_settings`，默认最短 12 位，可配置但不低于 8 位，最长 128 位；可选开启 HIBP k-anonymity 泄露检查（出站经过 `infra-http`，离线部署关闭）。默认值对齐旧 `password_policy.py:31-32`。
- **组织认证策略** `organizations.auth_policy`：包括 `sso_enforced`（开启后本组织用户只能经指定的 IdP 登录，禁用本地密码）和 `allowed_providers`。platform_admin 的本地账户与 break-glass 不受组织策略影响。
- **登录限流**（Redis，与旧 `login_throttle.py:44-48` 对齐）：每个来源（IPv6 按 /64 聚合）10 次失败、60s 窗口、封禁 300s；按"来源 + 用户名"组合单独计数。对单个用户名的跨来源失败不做硬锁定（硬锁定可被用来对用户发起 DoS），改为递增延迟（上限 5s）加告警。参数存在 `platform_settings`，可以调整，但不能关闭（旧系统可通过 `LITELLM_DISABLE_LOGIN_RATE_LIMIT` 关闭，新系统不保留）。**实现期回写（P6 Task 28，E-T28-1）**：所有凭证失败一律按配置的 `login_throttle` 计数，没有内置默认参数。不带账户的路由（SCIM token、`onboarding` 的 `get_token` 与 `claim_token`）也一样，经 `ConfiguredThrottle` 读取目录当前的 `login_throttle`，与密码登录是同一策略；此前令牌类路由按 `ThrottleParams::default()` 计数，会使管理员调低或调高的阈值对这些路由不生效，已作为缺陷修正，回归用例为 `token_failures_are_counted_with_the_configured_login_throttle`（失败上限配为 2 时，同一来源的第 3 次请求被 429 拒绝；配为 15 时，连续 12 次失败仍只返回 401，不在默认的 10 次处封禁）。
- **会话**：服务端会话存在 Redis 的 `sess:{id}` 中，cookie 设置 `HttpOnly; Secure; SameSite=Strict`，并配合 CSRF 双提交 token（§8.1）。默认空闲超时 8h，绝对时长 24h，可在 `platform_settings` 中调整。会话记录 `user_id`、`provider_id`、`session_epoch`。用户被禁用、角色变更、密码修改、被 IdP 移除时，`users.session_epoch` 加一，旧会话在下一次请求时失效。`POST /auth/v1/logout` 删除会话；如果 IdP 配置了 `end_session_endpoint`，同时跳转到该地址（对应旧 `PROXY_LOGOUT_URL`）。**HTTP 部分（实现期回写，P6 Task 28，D12）**：会话 cookie 为 `HttpOnly; SameSite=Strict; Path=/`，经 TLS 时带 `Secure`，名称在 `secure` 且未配置 `domain` 时加 `__Host-` 前缀（该前缀不允许 `Domain`，配置了 `domain` 则用无前缀名称）；CSRF cookie `litellm_csrf` 不带 `HttpOnly`，页面把它的值放进请求头 `X-CSRF-Token` 回显（双提交）。同名 cookie 在请求中出现不止一次时视为不存在（同级域名可能设置了第二个）。不安全方法一律校验 CSRF，`POST /auth/v1/logout` 也一样，所以其他来源的页面不能替用户登出；会话已失效时回 401 并清除两个 cookie。登录与 exchange 的 JSON 路由要求 `Content-Type: application/json`，否则返回 415，避免伪造的跨站表单到达处理器；每个回复带 `Cache-Control: no-store`。本地登录的错误码为 `invalid_credentials`（401）、`throttled`（429，带 `Retry-After`）、`account_disabled`、`sso_required`、`ip_not_allowed`（均 403）、`password_rejected`（400）与 `unavailable`（503）。
- **CLI 登录**（对应旧 `/sso/cli/*` 与 PKCE 登录）：由 §8.27.1 的 CLI 登录流程承担，授权服务器与 MCP 客户端共用（§8.10.12）；浏览器授权页复用本节的会话登录（本地密码、OIDC、SAML）。CLI 取得的 access/refresh token 只能调用管理 API 与 MCP，推理用 key 由 CLI 以该 token 为用户签发（`api_keys.origin = cli_login`，短期、只有 `inference` scope、每用户数量上限，超出时吊销最旧的一个）。
- **break-glass** 规则同 §8.1。

#### 8.21.11 MCP 身份流程（引用 §8.10）

MCP 入站认证复用本节的解析链：virtual key、JWT、OAuth2，均受各自授权约束（`P/mcp_server/auth/user_api_key_auth_mcp.py:310,313`）。上游的 idp token exchange（RFC 8693）与 ID-JAG 需要 `mcp_idp_token_exchange` 授权。它使用 SSO 登录时保存的 assertion（旧 `P/mcp_server/outbound_credentials/sso_assertion_store`，Redis，TTL 同旧 `MCP_SSO_ASSERTION_CACHE_TTL_SECONDS`=60s），用 team DEK 加密，只有当前会话的同一用户才能使用。bridge token 中的 JWT→key 映射遵守本节 JWT→key 的规则（旧 `P/mcp_server/bridge_token_flow.py:501-530`）。agent subject enrollment（旧 `sso/agent_subject_enrollment.py`）在 §8.23 的 agent registry 中定义，身份链接写入 `user_identities`（`channel = agent_enrollment`）。上游 OAuth 授权码、DCR 与 token 存储仍按 §8.10 的设计。

#### 8.21.12 RBAC 补充（并入 §6.2）

| 资源与动作 | platform_admin | platform_viewer | org_admin | team_admin | member | SCIM token |
|---|---|---|---|---|---|---|
| 平台级 identity provider 及其 mappings 的读写 | 写 | 读 | — | — | — | — |
| 组织级 identity provider 及其 mappings | 写（任意组织） | 读 | 写（本组织，需 `org_idp`） | — | — | — |
| `org_email_domains` 的认领与查看 | 批准、撤销 | 读 | 发起认领（本组织） | — | — | — |
| SCIM token 的创建、轮换、吊销 | 平台级 provider | 读元数据 | 本组织 provider | — | — | — |
| SCIM 熔断的批准与重置 | ✓ | — | 本组织 provider | — | — | — |
| `/scim/v2/*` | — | — | — | — | — | 仅限本 provider |
| `jwt_key_mappings` | 平台级 provider | 读 | 本组织 provider，且目标 key 在本组织 | — | — | — |
| `user_identities` 的查看与解除链接 | 全部 | 读 | 本组织用户中由本组织 provider 链接的身份 | — | 查看自己的 | — |
| 账户合并 | ✓ | — | 两个用户都在本组织且都没有平台角色 | — | — | — |
| `platform_settings`（认证相关部分） | 写 | 读 | — | — | — | — |
| `organizations.auth_policy` | 写 | 读 | 写（本组织） | — | — | — |
| 会话查看与吊销 | 全部 | — | 本组织成员 | — | 自己的 | — |

#### 8.21.13 测试要点（`test_suite`）

- **OIDC**：用容器化的真实 Keycloak 实例录制交互（遵守"不用模拟数据"），覆盖 PKCE、state 或 nonce 重放、`aud` 错误、`email_verified=false`、`hd`/`tid` 不符、组超额回退。
- **SAML**：用 Keycloak 作为 IdP 生成真实断言，在其基础上构造攻击样本：XSW 1–8 变体（Somorovsky 等，"On Breaking SAML"，2012）、未签名的 Assertion 包在已签名的 Response 中、重复 ID、NameID 注释注入（CVE-2017-11427 类）、XXE 与实体膨胀、SHA-1 签名、使用 KeyInfo 中自带证书、Audience/Destination/Recipient 错误、过期、重放、IdP 发起开关、加密 Assertion（V1 不支持，必须被明确拒绝且不尝试解密，adr_034）。
- **SCIM**：Okta 与 Entra 的真实请求录制回放（**实现期回写，P6 Task 30，E-T30-5**：回放驱动 `tests/test_suite/support/scim_replay.rs` 已交付，批目录里每个 JSON 文件是一次请求加期望状态与可选的响应子集，按文件名顺序回放，`{user}`、`{group}`、`{last}` 代入最近创建的资源 id；每个厂商始终回放入库样本 `okta_sample`、`entra_sample`（由公开文档写成，不是录制），`<vendor>_recorded` 目录存在时追加回放，所以无租户时是回放，不是跳过；同一批经用例层 `ScimFlows::handle`（组织级 provider）与 HTTP 层 `/scim/v2`（平台级 provider）两种传输发送；真实录制仍是用户环境欠账，脱敏规则见 `fixtures/scim/SOURCE.md`）；熔断阈值边界；`DELETE /Groups` 后 team 与 key 都保持不变；未授权时返回 403 且数据不变；并发开户与席位竞争。
- **JWT**：算法混淆（RS256 公钥被当作 HS256 密钥）、`kid` 不存在、JWKS 不可用时的过期副本窗口、多租户 issuer 缺少租户固定、组织级 provider 试图映射到其他组织的 team 或 key。
- **提权回归**：webhook、introspection、可信头、SCIM、custom SSO 返回或携带角色时，都不得产生超出映射上限的权限；从不可信对端伪造可信头时，该头被剥离。
- **登录限流与会话**：会话 epoch 失效；SameSite 与 CSRF；CLI 轮询 secret 错误。

#### 8.21.14 管理 API 资源

身份相关表（`identity_providers`、`idp_role_mappings`、`org_email_domains`、`user_identities`、`scim_tokens`、`scim_external_ids`、`scim_group_links`、`scim_change_guard`、`jwt_key_mappings`、`platform_settings`）及对 `users`、`memberships`、`teams`、`organizations`、`api_keys` 的修改见 §9。

管理面（前缀 `/admin/v1`，权限见 §8.21.12）：

| 资源 | 操作 |
|---|---|
| `identity-providers` | CRUD；`POST /{id}/test`（连通性、discovery、JWKS、SAML metadata 自检，对应旧 `/sso/readiness`）；`GET /{id}/debug-login`（对应旧 `/sso/debug/*`，只给 platform_admin，返回脱敏后的 claims）；`POST /{id}/jwks/refresh` |
| `identity-providers/{id}/role-mappings` | CRUD |
| `identity-providers/{id}/scim-tokens` | 创建（只返回一次明文）、`POST /{token_id}/rotate`（签发后继者，见下）、吊销、列表 |
| `identity-providers/{id}/scim-guard` | `GET` 查看状态、`POST approve`（限时窗口）、`POST reset` |
| `identity-providers/{id}/scim-group-links` | CRUD |
| `org-email-domains` | 发起认领、`POST /{id}/verify`（`id` 是认领记录 id，不是域名）、platform_admin `POST /{id}/approve` 与 `POST /{id}/revoke`、列表 |
| `jwt-key-mappings` | CRUD，对应旧 `/jwt/key/mapping/{new,update,delete,info,list}` |
| `user-identities` | 列表（按用户筛选）、解除链接、`POST merge`（对应旧 `/placeholders` 与 `/placeholders/{user_id}/merge`） |
| `platform-settings/auth` | `GET`、`PATCH`，对应旧 `/get/sso_settings` 与 `/update/sso_settings` 中的非 IdP 部分 |
| `organizations/{id}/auth-policy` | `GET`、`PUT` |
| `sessions` | 列出自己或管理范围内的会话，`DELETE /{id}` |

公共认证端点（不在 `/admin/v1` 下）：

| 新端点 | 对应的旧路由（A.2） |
|---|---|
| `GET /auth/v1/providers` | `/sso/get/ui_settings`，返回登录页可展示的 IdP 列表 |
| `GET /auth/v1/oidc/{provider_id}/login`、`GET /auth/v1/oidc/callback` | `/sso/key/generate`、`/sso/callback` |
| `GET /auth/v1/saml/{provider_id}/login`、`POST /auth/v1/saml/{provider_id}/acs`、`GET /auth/v1/saml/{provider_id}/metadata` | `/sso/saml/login`、`/sso/saml/callback`、`/sso/saml/metadata` |
| `POST /auth/v1/local/login`、`POST /auth/v1/local/exchange` | `/login`、`/v2/login`、`/v3/login`、`/v3/login/exchange`、`/fallback/login` |
| `POST /auth/v1/logout` | `/session/logout` |
| §8.10.12 的 `/authorize`、`/token`、`/oauth/device_authorization`、`/.well-known/litellm-cli-auth`（§8.27.1） | `/sso/cli/start`、`/sso/cli/complete/{login_id}`、`/sso/cli/poll/{key_id}` |
| `/scim/v2/*` | 同路径 |
| `GET /onboarding/get_token`、`POST /onboarding/claim_token` | 同路径（§8.23.23） |
| `/.well-known/oauth-authorization-server`、`/oauth/device_authorization`、`/token`、`/revoke` | 由 §8.10.12 的授权服务器承接（MCP 客户端、CLI 与 Claude Code 网关共用），身份解析复用本节 |

**公共面的实现状态（实现期回写，P6 Task 28）**：`api-http` 已落地 `session.rs`（cookie 与 CSRF、回复辅助）、`auth_v1.rs`、`onboarding.rs`、`scim.rs`，表中除 §8.10.12 授权服务器（P7）外的公共端点都有路由与用例（`tests/test_suite/suite/http_identity/{auth_v1,onboarding,scim}.rs`）；接入 server 与启动装配在 Task 31，在此之前这些路由只在 in-process 用例中被调用，所以附录状态记"实现中"。其行为约定集中如下，细节见各节。

- 路径：SAML ACS 每个 provider 一个地址，`POST /auth/v1/saml/{provider_id}/acs`，成功与失败都返回 303；OIDC 回调返回 302（§8.21.4）。`/onboarding/get_token` 与 `/onboarding/claim_token` 路径对等，字段名沿用旧名（§8.23.23）。
- 浏览器流的错误：只有 `login_failed` 与 `license_required` 两个 `error` 码（§8.21.4）；JSON 的本地登录另有 `invalid_credentials`、`throttled` 等码（§8.21.10）。
- binding cookie：OIDC 为 `Secure; SameSite=Lax`，SAML 为 `Secure; SameSite=None`，因 SAML 响应经跨站 POST 到达，防登录 CSRF 由 `InResponseTo` 绑定与重放防护承担（§8.21.4）；两者都 `HttpOnly`、`Path` 限定、`Max-Age` 600 秒、流程结束即清除，回复一律 `no-store`。
- 节流与体积：未认证的 SCIM、`get_token`、`claim_token` 按来源计入失败，参数取配置的 `login_throttle`（E-T28-1）；SCIM 请求体上限 1 MiB，SAML 响应表单 384 KiB，JSON 登录体 16 KiB。
- 邀请创建路由（`POST /admin/v1/invitations`）在 P8 邮件通道就绪前不暴露（§8.23.23）。
- 分层：这些路由依赖的 route-facing trait（`SsoFlows`、`LocalFlows`、`SessionFlows`、`OnboardingFlows`、`ScimFlows`、`FailureGate`）定义在 `app` 层，不在 `api-http`：`xtask deps` 禁止 `api-http` 依赖 `ports`，trait 的签名只用 `app` 与 `domain` 的类型。

**管理面的实现状态（实现期回写，P6 Task 29 至 31，D1、D29、D36、D45、E-T30-2、E-T30-3、E-T30-6、E-T31-1）**：`api-http::admin`（`mod`、`error`、`extract`、`bootstrap`、`license`、`identity`、`invitations`、`me`、`diagnostics`）是 `/admin/v1` 的公共骨架，P10 在它上面扩展，不另建。

- **骨架约定**：调用方由 `AdminAuth` 提取，Bearer 管理 key（`ApiAuthentication::authenticate_admin`）或会话 cookie，cookie 请求在不安全方法上另需 CSRF；创建类写入带 `Idempotency-Key`，更新带 `If-Match`（缺失为 428，版本不符为 409）；列表按 `?cursor=&limit=` 的键集分页，默认 50、上限 200；错误统一为 `{"error": {"code", "message", "details"}}`。handler 不做授权判断，每个动作交给 `app` 用例，用例按 DB 读出的行构造 `Target` 并校验角色上限。
- **已落地的资源**：`bootstrap`、`license`、`license/entitlements`、`license/gated-configs`、`licenses`、`license-revocations`、`deployment-identity`（§8.17.15）；`identity-providers`（含 `role-mappings`、`scim-tokens`、`scim-group-links`、`scim-guard`）、`jwt-key-mappings`、`platform-settings/auth`、`organizations/{id}/auth-policy`、`org-email-domains`、`user-identities`（含 `merge`）、`sessions`、`invitations`、`me`、`me/password`。`me/playground-keys`、`me/provider-connections`、`me/mcp-servers` 归 P10，`oauth-clients` 与授权服务器端点归 P7。
- **域名认领按认领记录 id 寻址**：`POST /admin/v1/org-email-domains/{id}/verify`、`/approve`、`/revoke` 的路径参数是 `org_email_domains.id`，不是域名。原设计写 `/{domain}/verify`，改为与实现一致，理由是 `org_email_domains_live` 唯一索引只在未撤销的行上保证域名唯一，同一域名可以有多条已撤销的历史行，只有 id 能无歧义地指向一条记录，且用例本就按 id 加载行并校验角色上限。
- **`/health/license`（D36）**：旧路径由 `GET /admin/v1/license` 承接，不保留别名（§2.1）。
- **SCIM token 轮换（E-T30-2）**：轮换是"签发后继者"。`POST .../scim-tokens/{token_id}/rotate`（需 `Idempotency-Key`）签发一个新 token，沿用旧 token 的有效期长度与 CIDR 白名单，旧 token 保持有效直到被吊销，便于 IdP 侧切换（每个 provider 最多 2 个有效 token，已有两个有效 token 时 409 `too_many_tokens`）；已吊销或已过期的 token 不能轮换（404）。明文只在 201 响应里出现一次，同一幂等键重放得 409 `secret_already_issued`，创建与轮换的幂等摘要相互区分。
- **SCIM 组链接（E-T30-3）**：`scim-group-links` 的增删改查按 `AdminResource::RoleMappings` 授权。写入时校验团队存在、未删除、非系统团队，组织级 provider 只能链接本组织团队（400，运行时 `resolve_team` 对越界链接本就忽略）；`external_group` 与 SCIM `displayName` 精确匹配，1 至 255 字节且无控制字符；链接只对之后创建的组生效，已有组与团队的关系不变；每次写入同事务写审计 `scim.group_link.{create,update,delete}`。
- **诊断端点（E-T31-1(8)）**：`POST identity-providers/{id}/test`（对应旧 `/sso/readiness`）、`POST .../jwks/refresh`、`GET .../debug-login` 与公开回调 `GET /auth/v1/oidc/debug/callback`（对应旧 `/sso/debug/*`）已落地。`debug-login` 只支持 OIDC、只给 platform_admin，回调返回脱敏 claims，不建用户与会话，IdP 须登记该回调为重定向 URI。**与原设计的偏差**：`jwks/refresh` 只刷新受理请求的实例，不递增全局 revision，其余实例按 TTL 与未知 `kid` 触发的刷新收敛（§8.21.4 的 JWKS 缓存语义），D23 的"清除其他实例缓存"未实现。
- **错误映射收敛（E-T30-6）**：`admin::error::AdminError` 的 `From<AuthError>` 不再自带状态表，状态与 `code` 取自 P3 Task 24 的统一函数 `error::auth_status_and_code`（与 `status_and_code` 同一份映射），本层只保留信封消息。随之变化的三项：持久化失败为 503 `persistence_unavailable`，限流为 `auth_throttled`，外部依赖失败为 `auth_unavailable`。
- **装配（Task 31）**：推理管线与管理面共用同一个 `Arc<Api>` 认证链（`ApiAuthentication for Arc<A>`，`with_external` 加 `with_bearer`）。`Edge` 的 `identity_header_names`、`webhook_header_names` 改为 `AuthHeaderNames`，由 `IdentityDirectory` 的现行配置给出；修复前这两个名字在生产里恒为空，可信头与 webhook 认证因此不会生效。`Onboarding`、`KeyRingSubkeys`（随全局失效读取 KEK 状态）、`OidcCredentials`、`RedisFlowStore`、`OpenIdClient` 已接入 server，`ConfiguredThrottle` 以 `RedisLoginThrottle` 加目录构造，onboarding 与 SCIM 共用同一实例（E-T28-1）。
- **邀请创建路由**：生产装配 `InvitationCreation::Withheld`，`POST /admin/v1/invitations` 没有处理器（405），列表、更新、撤销照常；生产 `InvitationDelivery` 是 fail closed 的 `WithheldDelivery`。P8 邮件通道落地时改为 `Mounted` 并换投递实现（§8.23.23）。验收用例 `server::p6_wiring::invitation_creation_is_not_exposed_before_the_mail_channel` 与 `http_identity::admin_invitations::withheld_creation_mounts_no_invite_route_and_sends_nothing`。

**未交付项（如实登记，不得当作已完成）**：

- **已登录账户接受邀请**与**邀请创建的每 actor 限流**：两者在 P8 邮件通道落地之前都没有可达路径，落点为 P8。限流放在 `Onboarding::invite` 用例内（两种传输共用），接受路径在 `claim` 之外另加已登录入口。在此之前，被邀请人只能经 `claim_token`（本地密码）或 SSO 登录（§8.21.4 的邀请匹配规则）消费邀请。
- **`AdminAuth` 构造请求上下文时没有身份头与 webhook 头名称**（用 `public_context`）：可信头（oauth2-proxy）与 webhook 认证只在推理路径生效，管理面请求不会经它们认证。这是当前限制，不是设计意图，登记给 P6 Task 33 的审计与 P10 承接（P10 在管理面扩展时必须把 `AuthHeaderNames` 接入 `AdminAuth`，或明确写出管理面不接受这两种认证并回写 §8.21.8）。
- **`scoped_ip_allowlist` 与 `key_route_acl` 的授权矩阵**只有创建一个写入点：key 的 CIDR 白名单与路由 ACL 只能在创建 key 时写入（轮换复制，没有更新接口），所以收窄、扩大、删除三类写入在 P6 没有调用点，收窄类以 `Gate::check_write` 的既有用例覆盖。key 更新接口随 P10 落地时必须经 `Gate::check_write`（D24），登记给 P10。

### 8.22 告警

#### 8.22.1 两类告警来源 **[设计方决定]**

| 类别 | 定义 | 写入方式 | 例子 |
|---|---|---|---|
| 事务型事件 | 状态变化在某个业务事务中发生 | 同一事务写 `event_outbox`（kind=`alert`），带 `dedup_key` 唯一约束 | 预算越线、key/team/user 变更、新模型、MCP 工具目录变化 |
| 检测任务 | 由时间窗口内的指标或状态推断 | §8.16 的 `alert_detector` 选主任务按固定周期读取 Redis 窗口计数、PG 账本与 `billing_operations`，命中时在一个短事务中写 `alert_state` + `event_outbox` | 慢请求、挂起、宕机、日报、spend 异常 |
| 旁路事件 | PG 自身不可用，无法写 outbox | 进程内直发渠道（见 §8.22.4） | `db_exceptions` |

所有告警最终进入 §8.19.3 的 `event_log`，由内置消费者 `alert_router` 解析路由、去重、静默与摘要（digest），再写 `alert_deliveries` 由渠道发送器投递。数据面实例只负责递增 Redis 窗口计数（与 §8.3 的 `hs:{deployment}` 同一 pipeline，不增加往返）。

Redis 窗口计数键（新增，hash tag 按 deployment）：`al:{deployment}:err5xx:{minute}`、`al:{deployment}:slow:{minute}`、`al:{provider:region}:err:{minute}`，TTL 15 分钟；日报统计 `al:{deployment}:daily:{fail|lat_sum|lat_n}:{yyyymmdd}`，TTL 3 天。

#### 8.22.2 27 种告警类型

"旧触发"列来自 `integrations/SlackAlerting/slack_alerting.py`（下称 SA）及调用点；`SlackAlertingArgs`（`types/integrations/slack_alerting.py`）默认值：`alerting_threshold` 300s、`daily_report_frequency` 12h、`report_check_interval` 5min、`budget_alert_ttl` 24h、`outage_alert_ttl` 与 `region_outage_alert_ttl` 60s、`minor_outage_alert_threshold` 5、`major_outage_alert_threshold` 10、`max_outage_alert_list_size` 10、`spend_anomaly_multiplier` 3.0、`spend_anomaly_baseline_days` 7、`spend_anomaly_min_spend` 10 USD、`user_spend_check_interval` 3600s。旧默认开启的类型见 `DEFAULT_ALERT_TYPES`（不含 user_spend_anomalies 等，按旧列表对等）。

| 类型 | 类别 | 旧触发条件 | 新触发条件 | 数据 | 去重 / 静默 | 默认级别 |
|---|---|---|---|---|---|---|
| llm_exceptions | 事务型（结算事务） | 每次 LLM 调用失败且非客户端错误（`P/utils.py:3966-3984`；路由直调 `router_utils/handle_error.py:30-65`），消息经 `redact_string` | attempt 结算（`ProvenZero` / 失败）时错误分类为上游错误（非 `BadRequest/ContextWindow/ContentPolicy/413`/认证），写 outbox，`dedup_key = (deployment, error_class, 60s 窗口)` | deployment、model_group、provider、错误类与状态码、脱敏后错误消息（≤2 000 字符，`MAX_EXCEPTION_MESSAGE_LENGTH`）、request_id、key alias、team | 窗口内同键只发一条并附计数（**[设计方决定]** 旧系统逐条发送，仅 digest 模式聚合；新系统默认 60s 聚合，可配 `window = 0` 恢复逐条） | High |
| llm_too_slow | 检测 | 每个成功请求结束时若耗时 > `alerting_threshold`（300s）即发（SA:267-311），附可用 deployment 延迟 | 数据面在结算时若端到端耗时 > 阈值，递增 `al:{deployment}:slow:{minute}` 并记录首个 request_id；检测任务每 60s 汇总，窗口内有计数即发 | deployment、model、api_base、慢请求数、最大耗时、示例 request_id、key/team（不含消息正文；旧系统发消息前 100 字符，新系统改为只引用 request_id） | 每 deployment 每窗口一条 | Low |
| llm_requests_hanging | 检测 | 每个请求登记缓存，后台每 threshold/2 检查，超过 threshold 未完成则发（`SlackAlerting/hanging_request_check.py`） | 检测任务查询 `billing_operations` 中 `state = dispatched` 且 `dispatched_at < now − threshold` 的 operation（索引 `(state, dispatched_at)`），排除 realtime 会话与 `async_pending`；PG 是在途请求的真相源，无需额外登记 | 挂起数、按 deployment 分组、示例 request_id、最老时长 | 每 operation 只告警一次（`alert_state` 记录 operation_id） | Medium |
| budget_alerts | 事务型（结算事务、配置更新事务） | 预算检查时：soft 越线、spend ≥ max、剩余 ≤ 5%、剩余 ≤ 15%；`projected_limit_exceeded`；按 key/user/team/org/project/proxy/team member 区分（`SlackAlerting/budget_alert_types.py`），缓存键 `budget_alerts:{event}:{id}` TTL 24h | 结算事务中账户 `settled` 首次越过 soft limit、85%（剩余 15%）、95%、100% hard limit 时写事件（§8.2）；`projected_limit_exceeded` 由每日检测任务按当期日均外推 | scope、周期、阈值、spend、limit、soft limit、预计越线日期、收件人（实体的 `alert_emails`、`max_budget_alert_emails`） | `dedup_key = (scope, period, threshold)` 唯一，同一周期只发一次（比旧 24h TTL 精确，跨周期自动重置） | High |
| spend_reports | 检测（调度） | 周报（每 `days` 天，默认 7）与月报（每月 1 日），读 spend 报表（SA:1833-1964），缓存键防重 | 周报、月报任务读 `spend_rollups`（team、key、model group 的 Top N） | 区间、总 spend、按 team / key / 模型分组 Top 10 | `(report, period_start)` 唯一 | Low |
| failed_tracking_spend | 检测 + 事务型 | spend 写库失败、PTU rollup 失败（`P/proxy_server.py:11570-11575`）、spend 捕获率检查低于阈值（每日 01:15 UTC，`P/proxy_server.py:11946-11980`） | ① uncertain 积压超过阈值（§8.7）；② 结算事务连续失败（实例本地计数，经旁路发送）；③ 捕获率检查任务（provider 账单对账，若配置）；④ `price_missing`、DEFAULT 分区出现数据 | 原因、受影响 operation 数、最老年龄、provider | 每原因每小时一条 | High |
| user_spend_thresholds | 检测 | 每小时查询 `LiteLLM_DailyUserSpend`，用户当日 spend ≥ `daily_spend_per_user_threshold` 或当月 ≥ `monthly_…`（`SlackAlerting/user_spend_alerts.py`），缓存键按日/月 | 每小时读 `spend_rollups`（scope=user、period=day/month） | user、当日/当月 spend、阈值 | `(user, day)` / `(user, month)` | Medium |
| user_spend_anomalies | 检测 | 当日 spend ≥ 10 USD 且（基线为 0 或 > 3 × 过去 7 天日均） | 同左规则，数据源 `spend_rollups` | user、当日 spend、基线日均、倍数 | `(user, day)` | Medium |
| db_exceptions | 旁路 | 每次 DB 读写失败（`P/utils.py:3883-3911`），消息 `redact_string` | PG 事务失败（连接错误、超时、序列化失败重试耗尽），实例本地聚合 | 实例 id、操作类、错误类、次数 | 实例本地 60s 窗口 + Redis `SET NX` 跨实例去重（Redis 不可用时只按实例去重） | High |
| daily_reports | 检测（调度） | 每 12h（`daily_report_frequency`），失败请求数 Top 5 与按每输出 token 延迟最慢 Top 5 deployment（SA:352-480），pod 锁 | 选主任务每 12h（可配）读 `al:{deployment}:daily:*` | Top 5 失败、Top 5 最慢（秒/输出 token） | `(report, window_start)` | Low |
| cooldown_deployment | 事务型（熔断状态迁移） | 枚举存在但 Slack 实现为空（SA:198-202），只更新 Prometheus | **[设计方决定] 真正实现**：熔断器 `Closed → Open` 由持有探测权或首个写入 Open 的实例在 Redis 上 `SET NX cdal:{deployment}:{open_epoch}` 成功后发出（不经 PG 事务，经旁路写 outbox：短事务写一行） | deployment、触发规则（§8.3 第几条）、失败率、持续时间、预计恢复时间 | 每次 Open 期只发一次；`HalfOpen → Closed` 可选发恢复通知 | Medium |
| new_model_added | 事务型（管理写事务） | 添加模型时（SA:1044-1100） | deployment / model group 创建事务 | 名称、provider、owner_org、创建者（不含凭证） | 事件唯一 | Low |
| model_deprecation_warnings | 检测（每日） | 每日检查路由中已弃用/即将弃用的模型，High（已弃用）/ Medium（即将），pod 锁 + 24h 缓存（SA:1104-1195） | 每日任务对照价格目录的 `deprecation_date` | 已弃用、即将（≤30 天）、未来弃用的 model group 列表 | `(day)` | 已弃用 High，否则 Medium |
| outage_alerts | 检测 | 每 deployment 维护 60s TTL 窗口内的 408/≥500 错误列表（最多 10），≥5 发 minor、≥10 发 major（SA:927-1040） | 检测任务每 15s 读 `al:{deployment}:err5xx:{minute}`（最近 60s），同样的 5 / 10 阈值 | deployment、provider、api_base、错误码分布、窗口 | 每窗口 minor、major 各一次 | minor Medium、major High |
| region_outage_alerts | 检测 | 按 provider + region 聚合 408/≥500，同阈值（SA:791-925） | 同上，键 `al:{provider:region}:err` | provider、region、受影响 deployment 集合、错误码 | 同上 | 同上 |
| fallback_reports | 检测（调度） | 每天 9 点（America/Los_Angeles，`PROMETHEUS_FALLBACK_STATS_SEND_TIME_HOURS`）从 Prometheus 服务器查询 fallback 统计（SA:2032-2056） | 每日任务从 `spend_events` 的 requested_group ≠ served_group 统计（不依赖外部 Prometheus 服务器），时区可配 | 每个 group 的 fallback 次数、成功/失败、目标分布 | `(day)` | Low |
| new_virtual_key_created / virtual_key_updated / virtual_key_deleted | 事务型（管理写事务） | 管理函数调用后发送，消息包含操作者与**全部请求参数**（`P/management_helpers/utils.py:573-620`，SA:2058-2099） | key 签发、更新、删除事务写事件（与 §8.6 `KeyLifecycle` 同源） | 操作者（user、角色、key alias）、对象 id、**字段级差异，secret 与 hash 剔除**（**[设计方决定]** 旧系统把原始请求参数发给 Slack，属泄露风险） | 事件唯一 | High |
| new_team_created / team_updated / team_deleted | 事务型 | 同上 | team 写事务 | 同上 | 同上 | High |
| new_internal_user_created / internal_user_updated / internal_user_deleted | 事务型 | 同上 | user 写事务（含 SCIM、JIT 开户） | 同上（email 归入 identity 字段，可按渠道剔除） | 同上 | High |
| mcp_tool_description_blocked | 事务型（目录快照事务） | tools/list 时扫描工具描述命中 guardrail，按 `(server, type)` 签名去重（`P/mcp_server/mcp_server_manager.py:5771-5824`），签名只在进程内 | MCP 目录刷新时在一个事务中写 `mcp_catalog_snapshots`（server、签名）与事件；签名持久化，跨实例与重启去重 | server、被拦截的工具名、命中类别 | `(server, type, signature)` 唯一 | Medium |
| mcp_pinned_tools_changed | 事务型 | 固定（pinned）工具清单与上游不一致 | 同上 | server、新增/删除/描述变化的工具 | 同上 | Medium |

另有非 27 种之列、但新系统必须新增的运维告警（经同一路由）：`integration_misconfigured`、`integration_stalled`（§8.19.3）、`guardrail_unavailable`（熔断打开）、`license_expiring`、`license_grace`、`license_over_limit`、`license_lapsed`、`license_clock_rollback`、`license_feature_blocked`（§8.17.12）、`scim_change_guard_tripped`（§8.21.7）、`request_log_write_failing`（§8.26.3）、`break_glass_used`（§8.1）、`job_failed`（§8.16）、`kek_rotation_blocked`（§8.13）、`uncertain_backlog`（§8.7）。它们进入 `AlertType` 枚举的 `ops_*` 组。

#### 8.22.3 渠道与路由

| 渠道 | 旧实现 | 新实现 | 授权 |
|---|---|---|---|
| Slack | incoming webhook `{"text": …}`，`alert_to_webhook_url`（类型 → URL 或列表）、`default_webhook_url`、env `SLACK_WEBHOOK_URL`；批量队列 + 相同载荷合并（`squash_payloads`） | incoming webhook；Block Kit 格式；同批相同消息合并计数 | core |
| MS Teams | env `MS_TEAMS_WEBHOOK_URL`，`{"text": …}`（`SlackAlerting/ms_teams.py`） | Workflows/incoming webhook，Adaptive Card | core |
| webhook | env `WEBHOOK_URL`，**仅预算告警**，载荷为 `WebhookEvent` JSON（SA:1197-1226） | 所有告警类型，载荷为 `AlertEvent` JSON schema（兼容 `WebhookEvent` 字段），HMAC 签名（§8.20.9） | core |
| email（SMTP，预算告警） | 开源 `send_email`（`P/utils.py:8144`，SMTP_HOST/PORT/USERNAME/PASSWORD/SENDER，465 用 SSL，否则 STARTTLS），只发 budget_alerts（SA:1371-1432），team 预算发给全部成员（`integrations/email_alerting.py:68`）；自定义 logo/联系人需 premium | SMTP 渠道（lettre），预算告警发给实体配置的收件人；默认模板 | core；自定义品牌 `email_branding` |
| email 事件邮件（SMTP / SendGrid / Resend） | `E/.../send_emails/`：邀请、key 创建、key 轮换、软预算、硬预算（多阈值）邮件，`/email/event_settings` 开关（默认全开） | 渠道 `smtp`、`sendgrid`（`POST https://api.sendgrid.com/v3/mail/send`）、`resend`（`POST https://api.resend.com/emails`）；事件邮件订阅 `KeyLifecycle`、`UserInvited`、`BudgetAlert` | 事件邮件（SMTP）core（§8.17.4 表 B）；SendGrid、Resend 渠道 `alert.email_sendgrid`、`alert.email_resend` |
| PagerDuty | `E/.../pagerduty/pagerduty.py`：失败数 ≥60/60s、挂起（60s 未完成）≥阈值/600s 窗口，Events v2 `https://events.pagerduty.com/v2/enqueue` | 渠道 `pagerduty`（Events v2，`dedup_key` = 告警去重键，恢复时发 resolve）；旧两条规则成为检测任务的规则预设 `pagerduty_failure_rate`、`pagerduty_hanging` | `alert.pagerduty` |

至少 Slack、MS Teams、webhook、SMTP 预算邮件四个渠道不受授权控制，满足"未授权部署仍可获得全部 27 类告警"。

**路由**（`alert_routes`）：`(alert_type 或通配, scope_type ∈ {global, org, team}, scope_id, min_level, channel_id, filters(CEL), enabled)`。

- 旧 `alert_to_webhook_url` → 每个类型一条 global 路由；`default_webhook_url` / env → 通配路由；`alerting: ["slack","email","webhook","ms_teams"]` → 启用的渠道集合；`alert_types` → 启用的类型集合（未列出的类型不生成路由）。
- 新增组织级路由：组织管理员只能为本组织作用域的告警（本组织预算、本组织 key/team/user 变更、本组织私有 deployment 的宕机）配置渠道；平台级告警（全局 deployment 宕机、db_exceptions、ops_*）只能由 platform_admin 路由。
- 告警事件携带 `scope`，`alert_router` 选择所有匹配路由；同一渠道多条路由命中只投递一次。

**去重、静默与摘要**：

- `alert_state(alert_type, dedup_key)` 主键，记录首次/最近发送时间与计数；dedup 窗口按类型配置（默认见 §8.22.2）。
- 静默：`alert_silences(matcher, starts_at, ends_at, created_by, reason)`，matcher 为类型 + 作用域 + 可选 CEL；被静默的告警仍记录在 `alert_state`，不投递。
- 摘要（旧 `alert_type_config.digest` 与 `digest_interval`，SA:1512-1545、1613-1677，按 `(type, model, api_base)` 聚合）：路由级 `digest_interval`，窗口内同键只发一条摘要（首条消息、开始/结束时间、次数）。
- 投递失败按 §8.19.3 的退避与熔断处理；渠道熔断打开时生成 `ops_alert_channel_down` 告警并路由到其他渠道。

#### 8.22.4 db_exceptions 旁路

PG 不可用时无法写 outbox。实例内 `AlertSidecar` 维护有界队列（1 000 条），按 60s 本地窗口聚合，通过 Redis `SET NX al:dbx:{error_class}:{window}` 跨实例去重后，直接调用 platform 级路由中的渠道（路由配置来自最近一次配置快照）。PG 恢复后，把旁路期间发送的告警补写 `alert_state` 与 `event_log`（标记 `sidecar = true`），保证可审计。Redis 也不可用时只按实例去重。

#### 8.22.5 授权核实结论

经源码核实：PagerDuty（`E/litellm_enterprise/enterprise_callbacks/pagerduty/`）、事件邮件与 SendGrid/Resend/SMTP 邮件 logger（`E/litellm_enterprise/enterprise_callbacks/send_emails/`）位于 `enterprise/`；Slack、MS Teams、webhook（预算）、SMTP 预算邮件（`P/utils.py` 的 `send_email`）为开源路径；自定义邮件 logo/联系人在开源路径中也有 `premium_user` 检查（SA:1228-1238）。附录 A.3.8 按 §8.22.3 的"授权"列修订。

#### 8.22.6 管理 API 资源（集成、guardrail、策略、告警）

集成、guardrail、策略与告警相关表（`event_outbox`、`event_log`、`event_log_watermark`、`event_payloads`、`integrations`、`integration_cursors`、`integration_dlq`、`integration_gaps`、`export_runs`、`guardrail_configs`、`guardrail_results`、`guardrail_rollups`、`content_filter_lists`、`policies`、`policy_attachments`、`alert_routes`、`alert_channels`、`alert_state`、`alert_silences`、`alert_deliveries`、`alert_detector_state`、`mcp_catalog_snapshots`、`email_event_settings`、`enqueued_token_reservations`）见 §9。

前缀 `/admin/v1`，约定同 §8.11（游标分页、`If-Match`、`Idempotency-Key`、RBAC）。"旧路径对应"一列只用于附录 A.2 的对等核对，新系统不提供旧路径。

| 资源 | 方法 | 说明 | 权限 | 旧路径对应 |
|---|---|---|---|---|
| `integrations` | GET/POST/PATCH/DELETE | 集成实例 CRUD；POST 校验 manifest 生成的 JSON Schema 与 UrlPolicy | `integrations:read/write`（作用域内） | `/config/update`（success_callback）、`/config/callback/delete`、`/get/config/callbacks`、`/team/{id}/callback`（GET/POST/DELETE）、`/team/{id}/disable_logging`、key `metadata.logging` |
| `integrations/{id}/test` | POST | 发送一条合成事件，返回目的地响应（脱敏） | `integrations:write` | `/health/services?service=` |
| `integrations/{id}/status` | GET | 游标、延迟、熔断、最近错误、DLQ 数量 | `integrations:read` | 无 |
| `integrations/{id}/pause`、`resume`、`rewind` | POST | 暂停/恢复；`rewind` 将游标移到指定 seq（不早于保留期） | `integrations:write` | 无 |
| `integrations/{id}/dlq` | GET；`/dlq/{seq}/replay`、`/dlq/{seq}/discard` POST | DLQ 管理 | `integrations:write` | 无 |
| `integration-kinds` | GET | manifest 生成的驱动清单与配置 schema（console 表单来源） | 已登录 | `/callbacks/configs` |
| `exports`（FinOps） | GET；`/{integration_id}/run` POST | 导出运行记录与手动补跑 | `integrations:write` | 各 FinOps 的 dry-run/手动端点 |
| `logging-policy`（作为 org/team/key 资源的子资源） | GET/PUT | §8.19.8 | 对应实体的 `write` | `turn_off_message_logging` 等全局设置 |
| `guardrails` | GET/POST/PATCH/PUT/DELETE | 实例 CRUD；组织管理员创建的实例进入 `pending_review` 时需平台审批（对应旧 submissions） | `guardrails:read/write` | `/guardrails`、`/guardrails/{id}`、`/guardrails/list`、`/v2/guardrails/list`、`/guardrails/{id}/info` |
| `guardrails/{id}/approve`、`reject` | POST | 审批 | `platform_admin` 或 `guardrails:review` | `/guardrails/submissions/{id}/approve\|reject`、`/guardrails/register`、`/guardrails/submissions` |
| `guardrails/test` | POST | 对实例草稿或 CEL 程序执行一次（不计费），返回 verdict、耗时、编译期 cost 估算 | `guardrails:write` | `/guardrails/test_custom_code` |
| `guardrail-drivers` | GET | 驱动清单、模式、配置 schema、厂商参数；另含 `decision_model_providers`（适配器能力矩阵中声明支持 decisions 的 provider 集合，供 decision_model guardrail 表单选项；对等旧 `GET /guardrails/ui/settings`，`P/guardrails/guardrail_endpoints.py:1552`） | 已登录 | `/guardrails/ui/add_guardrail_settings`、`/guardrails/ui/provider_specific_params` |
| `content-filter-lists` | GET/POST/DELETE；`/validate` POST | 上传与校验 blocked words、类别文件；内置类别与模板只读查询 | `guardrails:write` | `/guardrails/validate_blocked_words_file`、`/guardrails/ui/category_yaml/{name}`、`/guardrails/ui/major_airlines` |
| `guardrail-usage` | GET（overview、`/{id}`、logs） | 来自 `guardrail_rollups` 与 `guardrail_results` | `guardrails:read` | `/guardrails/usage/overview\|detail/{id}\|logs`、`/policies/usage/overview` |
| `policies` | GET/POST/PUT/DELETE；`/{id}/status`、`/{name}/versions`、`/compare`、`/{id}/resolved-guardrails` | 策略与版本 | `policies:read/write` | `/policies*`（附录 A.2 全部条目） |
| `policy-attachments` | GET/POST/DELETE；`/estimate-impact` POST | 附件 | `policies:write` | `/policies/attachments*` |
| `policies/resolve`、`policies/test-pipeline` | POST | 用同一解析器预览某请求上下文的 guardrail 集合；执行 pipeline 试运行 | `policies:read` | `/policies/resolve`、`/policies/test-pipeline`、`/policy/test`、`/policy/validate` |
| `alert-channels` | GET/POST/PATCH/DELETE；`/{id}/test` POST | 渠道 | `alerts:write`（平台渠道仅 platform_admin） | `/alerting/settings`、`general_settings.alerting` |
| `alert-routes` | GET/POST/PATCH/DELETE | 路由 | `alerts:write` | `alert_to_webhook_url`、`alert_types`、`alert_type_config` |
| `alert-silences` | GET/POST/DELETE | 静默 | `alerts:write` | 无 |
| `alerts` | GET | 告警历史（`alert_state` + `alert_deliveries`） | `alerts:read` | 无 |
| `alert-detectors` | GET/PATCH | 检测任务参数（阈值、窗口、周期、时区：对应 `alerting_args` 与 `alerting_threshold`） | `platform_admin`；组织只能调整本组织预算类阈值 | `alerting_args`、`/config/update` |
| `email-event-settings` | GET/PATCH；`/reset` POST | 事件邮件开关与模板 | `alerts:write` | `/email/event_settings`、`/email/event_settings/reset` |

数据面：`POST /v1/guardrails/{name}/apply`，§8.20.7。

### 8.23 平台功能

> 旧系统行为均由读源码核实，引用路径以 `litellm/` 为根（`P/` = `litellm/proxy/`），行号以 2026-10-31 的旧仓库为准。`enterprise/` 下的代码只用于识别行为，不复制（§2.4）。

通用约定（§8.23、§8.24 所有功能适用，下文不再重复）：
- 资源归属沿用 §6.3 的 **全局 + 组织私有**：每个新资源表都带 `owner_org UUID NULL`，`NULL` 为全局资源（只有 `platform_admin` 可写），非空为组织私有资源（该组织的 `org_admin` 可写，只对本组织可见）。唯一性按 `(owner_org, name)`，用 `NULLS NOT DISTINCT`。全局资源要对组织可用，必须经 `grants` 授权，组织私有资源默认对本组织可见。
- **旧系统 RBAC 的事实基础**：旧网关的非 admin 调用者只能访问以下路由：LLM 路由、info 路由、`internal_user_routes`、`self_managed_routes`，以及 key 的 `allowed_routes` 覆盖的路由（`P/auth/route_checks.py:313-423`）。不在这些列表中的路由（`/prompts*`、`/policies*`、`/fallback`、`/cache/*`、`/api/plugins*` 等）**实际上只有 PROXY_ADMIN 能调用**，handler 内即使有非 admin 的分支逻辑也执行不到。新系统把"PROXY_ADMIN"映射为 `platform_admin`（全局资源）或 `org_admin`（本组织私有资源），把"PROXY_ADMIN_VIEW_ONLY"映射为 `platform_viewer`。凡是新系统在此基础上放宽或收紧的地方，都单独标注 **[设计方决定]**。
- 所有管理写入都写 `audit_log`，都走 §8.12 的 `config_revision` 与 NOTIFY 机制（只要影响请求路径），都支持 `Idempotency-Key`（§8.11）。
- 每个"子调用"（分类器、embedding、judge、compaction、RAG 检索、estimator 等）都是**独立的 billing operation**，经 §8.2 准入（含硬预算预占）并按 §8.7 结算：能在 §4.2 第 2 步确定的子调用是附属 operation（§8.18.8，同一 `request_id`，确定的 `slot`），运行中才产生的子调用按 §8.18.8 末条处理；`UsageEvent` 带 `role` 与 `origin`（§6.4、§8.24.8）。旧系统中这类调用会剥离预占（`litellm/litellm_core_utils/internal_call_metadata.py:1-68`），新系统**不允许**绕过硬预算（§8.2 的硬约束）。


#### 8.23.0 crate 与运行单元归属 **[设计方决定]**

| 能力 | Rust 归属 | 运行单元 |
|---|---|---|
| prompt 管理、策略引擎、skills（网关侧）、memory、workflows、search tools、RAG、compression、response polling、telemetry、lens 代理、agent traces 代理、Claude Code marketplace、公共目录、fallback 管理、beta header 目录、subscription accounts、UI 插件代理、compliance、onboarding、moyai | `app::platform::*`（领域规则在 `domain::platform::*`，端口在 `ports::platform`，实现在 `infra-*`） | 网关进程 |
| A2A 服务端/客户端、agent registry | `app::agents` + `infra-a2a` | 网关进程 |
| harness、sandbox（kubernetes、docker、e2b、opensandbox 后端）、code interpreter 执行、Deep Agents、Tool Loop、stdio MCP | **`sandbox-runner` 独立服务**（服务边界见 §8.10.13，harness 见 8.23.6），网关侧只有 `app::sandbox`（会话编排、计费、鉴权）与 `infra-sandbox-client`（经 mTLS 调用 runner），网关不持有任何 sandbox 后端凭证 | 独立部署 |

网关进程中不执行任何用户代码，不访问 docker socket，也不 fork 子进程；stdio MCP 同样经 sandbox-runner 执行（§8.10.13）。

---

#### 8.23.1 Prompt 管理

**旧系统行为（已核实）**
- 表 `LiteLLM_PromptTable`（`P/schema.prisma:1409`）：`(prompt_id, version, environment)` 唯一，`litellm_params` JSON 保存模板来源（`dotprompt_content`/`prompt_data`/外部源配置），`prompt_info` JSON 保存元数据。environment 默认 `development`。
- 路由（`P/prompts/prompt_endpoints.py`）：
  - `GET /prompts/list?environment=`（:220）：key 的 `metadata.prompts` 是白名单，只用于过滤列表与 info；
  - `GET /prompts/{id}/versions`（:317）；
  - `GET /prompts/{id}`、`/info`（:466/472）；
  - `POST /prompts`（:594）：新版本号 = 该 `(prompt_id, env)` 的最大版本号 + 1；
  - `PUT /prompts/{id}`（:690）：**总是插入新版本**；
  - `PATCH /prompts/{id}`（:887）：**原地修改**最新版本，或修改 `.vN` 指定的版本；
  - `DELETE /prompts/{id}?environment=`（:807）：删除全部版本；
  - `POST /prompts/test`（:1011）：渲染模板后走完整推理管道，强制 stream；
  - `POST /utils/dotprompt_json_converter`（:1151）。
  - 配置文件中定义的 prompt 不可经 API 修改或删除（返回 400）。
- 解析规则（`P/prompts/prompt_registry.py:267`）：
  - 未指定 env 时按 production > staging > development > 字母序取第一个存在的 env；
  - 未指定 version 时取该 env 的最高版本；
  - 版本化 id 写作 `"{id}.v{n}"`。`get_base_prompt_id` 先按 `.v` 切分、再按 `_v` 切分（:21）。这是缺陷：`my_values` 这类名字会被误切。
- 请求路径（`P/utils.py:3110-3127` → `_process_prompt_template` :2753）：
  - 只对 `completion`、`acompletion`、`aresponses` 生效，请求体带 `prompt_id`（以及可选的 `prompt_version`、`prompt_environment`、`prompt_variables`、`prompt_label`）；
  - 在策略 pipeline 与 guardrail **之前**执行；
  - 合并语义（`litellm/integrations/prompt_management_base.py:128-163`）：消息为 `template_messages + client_messages`；模板的 optional params 覆盖客户端参数；模板 `model` 替换请求 model，除非设置了 `ignore_prompt_manager_model` 或 `ignore_prompt_manager_optional_params`；
  - 展开后删除所有 `prompt_*` 字段。
- 模板引擎：dotprompt 由 frontmatter（model、参数、input schema）加 Jinja2 `ImmutableSandboxedEnvironment` 组成。渲染结果按行首 `System:`、`User:`、`Assistant:` 切分成消息，无前缀的文本归为 user（`litellm/integrations/dotprompt/dotprompt_manager.py:262`）。
- 外部源：
  - GitLab（`gitlab_prompt_manager.py`）与 Bitbucket 都是**首次使用时按需拉取**，进程内缓存，没有同步任务。ref 优先级为 `prompt_version` → `git_ref` → manager 的 `ref` → 配置的 branch（:370）。
  - Bitbucket 有缺陷：`base_url = config.get("", ...)`（`bitbucket_client.py:83`），因此自定义 base URL 从不生效。
  - 另有 arize_phoenix、generic_prompt_management（generic API）、langfuse、custom 等 prompt 来源（`litellm/types/prompts/init_prompts.py:10`）。
- 同步：DB 中的 prompt 由 `add_deployment` 任务每 30s 重载（`P/proxy_server.py:9325`），只在 `store_model_in_db=true` 时运行。

**新设计**

数据模型（`prompts`、`prompt_versions`，§9）：
- `prompts`：`id`、`owner_org`、`name`、`source_kind`（`inline` / `dotprompt` / `gitlab` / `bitbucket` / `generic_api` / `arize_phoenix` / `langfuse`）、`source_config` JSONB（外部源的 repo、path、ref 等；凭证用 `credential_id` 引用，§8.13）、`tracked_refs TEXT[]`、`description`、`version`（乐观锁）、`deleted_at`。
- `prompt_versions`：`id`、`prompt_id`、`environment`、`version_no`，唯一约束 `(prompt_id, environment, version_no)`。其余列：
  - `template` JSONB（规范化后的消息模板、模型、参数、input schema）；
  - `content_hash`；
  - `source_ref` 与 `source_commit`（外部源）；
  - `origin`（`api` / `sync` / `on_demand`）、`created_by`、`created_at`。

API（`/admin/v1/prompts`，见 §8.23.26）：
- `POST` 创建 v1。`PUT` 追加新版本（对等）。`PATCH` 原地修改指定版本（对等），audit 记录修改前后的 `content_hash`。
- **[设计方决定]** 被 `UsageEvent` 引用过的版本，PATCH 后 `content_hash` 会变化，因此 UsageEvent 记录的是渲染时的 `prompt_version_id + content_hash`，账务回溯以 hash 为准。
- `DELETE` 软删除全部版本（对等的删除语义）。
- `GET .../versions`、`POST /admin/v1/prompts/test`（渲染并走推理管道，正常计费）、`POST /admin/v1/prompts/convert-dotprompt`。
- 旧的"配置文件 prompt 不可改"在新系统中对应 seed 导入的 prompt，标记 `managed_by = seed`，经 API 修改返回 409。

RBAC：
- 写操作：全局 prompt 需 `platform_admin`，组织私有 prompt 需 `org_admin`。
- 读操作（list、info、versions）：本组织成员可读本组织 prompt 与已授权的全局 prompt。
- **[设计方决定]** 旧系统中非 admin 读不到 prompt 内容（被路由门拦截）。新系统允许本组织成员读，因为模板会通过请求生效，读权限不构成泄漏面；`viewer` 只能看元数据。
- key/team 的 `allowed_prompts`（替代旧 `metadata.prompts`）**同时**约束列表和请求引用。**[设计方决定]** 旧系统只过滤列表；新系统在请求引用时同样校验，未授权返回 404（不泄漏存在性）。

请求路径（§4.2 第 2 步"展开并冻结"）：
1. 解析 `prompt_id`：先按 base id 规则解析。**[设计方决定]** 版本只认 `prompt_version` 字段，以及 `{name}.v{n}` 这种**严格**格式（正则 `^(.+)\.v(\d+)$`），不再兼容 `_v` 切分，修复旧缺陷。随后按 env 优先级和最高版本选定 `prompt_versions` 行。
2. 渲染：引擎为 `minijinja`，开启 sandbox，禁止 import 与文件访问，有指令数与输出长度上限。模板写入时即编译校验。dotprompt 的 role 切分规则与旧系统逐字对等，配套 golden 测试。
3. 合并：采用旧系统的合并语义（模板消息在前、模板参数覆盖客户端参数、模板 model 覆盖请求 model），`ignore_prompt_manager_*` 开关对等。
4. 模板替换 model 时，按 §8.2 重新授权并重新计算准入上界。
5. 冻结：删除 `prompt_*` 字段，`CallContext` 记录 `prompt_version_id` 与 `content_hash`。

外部源：
- **[设计方决定]** 改为"同步导入 + 按需兜底"。§8.16 的"prompt 外部源同步"任务按 `prompts.tracked_refs` 周期拉取（默认 5 分钟，可配），内容变化时插入 `origin=sync` 的新版本行。热路径**只读 DB**，不在请求中访问 GitLab。
- 请求指定的 ref 不在 `tracked_refs` 中时（对等旧系统"任意 ref 按需拉取"）：有界拉取，超时 3s，大小 ≤ 256 KiB，出站经 `UrlPolicy`。拉到的内容写入一条 `origin=on_demand` 的版本行，其后同一 ref 直接命中。
- 失败返回 502 `prompt_source_unavailable`，不静默降级到其他版本。
- Bitbucket 的 base URL 按配置生效（修复旧缺陷）。
- `generic_api`、`arize_phoenix`、`langfuse` 同样实现为外部源适配器，按同一同步与按需模型处理。

失败处理：模板渲染失败（缺变量、超限）返回 400 `prompt_render_error`，不调用上游，不产生费用。

---

#### 8.23.2 策略引擎

**旧系统行为（已核实）**
- 表 `LiteLLM_PolicyTable`（`P/schema.prisma:1518`）：
  - 版本化：`version_status` 取 `draft`、`published`、`production`；
  - 其余字段：`inherit`（父策略名）、`guardrails_add[]`、`guardrails_remove[]`、`condition` JSON、`pipeline` JSON；
  - 唯一约束 `(policy_name, version_number)`。
- 表 `LiteLLM_PolicyAttachmentTable`（:1543）：`scope`（`"*"` 表示全局）、`teams[]`、`keys[]`、`models[]`、`tags[]`、`priority`、`is_default`。
- Team、User、Key 上另有 `policies[]` 列，在 `metadata.policies` 中直接挂载，需企业授权（`premium_user_check`，`P/litellm_pre_call_utils.py:4023-4035`）。
- 版本状态机（`P/policy_engine/policy_registry.py:890`）：
  - 允许：`draft → published`；`published → production`（旧 production 降为 published）；`production → published`（从内存移除）。
  - 禁止：`draft → production`、`published → draft`。
- 匹配（`policy_matcher.py:53`、`attachment_registry.py:35-55,141`）：
  - 上下文为 `{team_alias, key_alias, model, tags}`；
  - 模式是精确匹配，或以 `*` 结尾的前缀匹配；
  - teams、keys、models 三个维度必须都匹配，空列表等价于 `["*"]`；
  - `tags` 为空表示不检查，非空时至少命中一个；
  - `is_default` 附件只在没有任何非默认附件命中时生效；
  - 排序：有 priority 的附件先按 priority 升序；其余按特异度排序（全局 0 < teams 1 < keys 2 < tags 3 < models 4），再按维度数；
  - 策略按首次出现去重；
  - `matched_via` 写入响应头 `x-litellm-policy-sources`。
- condition（`condition_evaluator.py`）只支持 `condition.model`（字符串或列表）：每项先做精确匹配，再做 `re.fullmatch`，正则非法时按字面值处理。
- 继承（`policy_resolver.py:32-127`）：从根到叶逐层应用 add 再 remove（集合运算），跳过自身 condition 不满足的层；有环时告警并得到空链。多个命中策略的 guardrail 取并集。
- 请求可带 `policies: ["policy_<uuid>"]` 临时使用 draft 或 published 版本（`policy_registry.py:650`）。
- pipeline（`pipeline_executor.py:393`）：
  - 结构：`{mode: pre_call|post_call, steps: [{guardrail, on_pass=allow, on_fail=block, on_error(缺省同 on_fail), pass_data=false, modify_response_message}]}`；
  - 每步结果为 pass、fail、error 或 skip（skip 按 `next` 处理）；
  - 遇到第一个 `allow`、`block` 或 `modify_response` 即结束，步骤走完视为 allow；
  - `pass_data` 为真（post_call 模式下总是如此）时，把改写后的数据传给下一步；
  - block 时：若 guardrail 抛出了原始异常则重新抛出；否则返回 400 `guardrail_pipeline_error`，`pipeline_context` 中带 `{policy, step_results}`；
  - 由 pipeline 管理的 guardrail 不再独立执行。
- 另有 `/policy/templates*`：模板从 GitHub 拉取，失败回退到本地 `litellm/policy_templates_backup.json`；`enrich` 子路由用 LLM 发现竞品（流式），`suggest` 与 `test` 子路由用于建议与测试。
- 还有 `/policies/resolve`、`/policies/attachments/estimate-impact`、`/policies/test-pipeline`、`/utils/test_policies_and_guardrails`。
- 加载：配置中的 policy 在启动时校验，失败则启动失败；DB 中的 policy 由 30s 重载任务加载，同名时 DB 优先。

**新设计**

数据模型（`policies`、`policy_attachments`，§9）：
- `policies`：`id`、`owner_org`、`name`、`version_no`、`status`（`draft` / `published` / `production`）、`parent_version_id`、`inherit_policy_name`、`description`、`guardrails_add TEXT[]`、`guardrails_remove TEXT[]`、`condition` JSONB、`pipeline` JSONB、`published_at`、`production_at`。
  - 唯一约束 `(owner_org, name, version_no)`；
  - 部分唯一索引：每个 `(owner_org, name)` 最多一个 `production`。
- `policy_attachments`：`id`、`owner_org`、`policy_name`、`is_global`、`team_patterns TEXT[]`、`key_patterns TEXT[]`、`model_patterns TEXT[]`、`tags TEXT[]`、`priority INT NULL`、`is_default`。
- `teams`、`api_keys`、`users` 增加 `policies TEXT[]`（直接挂载）。按 §8.17，这是授权特性 `policy_direct_attachment`。

domain（纯函数，配表驱动测试）：
- `PolicyMatcher::matches(attachment, ctx)`：匹配语义、通配规则、空列表语义与旧系统逐条对等。`ctx` 中的 team 与 key 使用**别名**（对等旧系统），同时可用 `id:` 前缀精确匹配 id。**[设计方决定]** 别名可改，按 id 匹配更稳定，因此作为补充。
- `order_attachments`：排序与去重规则完全对等。
- `resolve_inheritance`：继承链、condition 跳过、环检测（**[设计方决定]** 环在写入时即拒绝，返回 422，不留到运行时）。
- `ConditionEvaluator`：
  - 对等 `condition.model`，含精确匹配、`fullmatch` 与非法正则按字面值的语义。
  - 正则用 `regex` crate（线性时间），字面语义一致。旧系统中只有 Python `re` 特有、Rust `regex` 不支持的语法（反向引用、环视）的正则，在写入时报 422。
  - **[设计方决定]** 额外支持 `condition.cel`（CEL 表达式，变量为 `model`、`tags`、`team`、`key`、`org`、`route`、`request.metadata`），有求值时间与内存上限。旧数据不使用该字段，不影响对等。
- 状态机：迁移函数在 domain 中实现，允许与禁止的迁移与旧系统一致。

组织边界：
- 组织私有附件只匹配本组织请求。
- 全局附件对全部组织生效，或只对 `scope_orgs` 列出的组织生效（可选列）。
- 组织私有策略只能引用本组织可见的 guardrail（§8.20 的 `guardrail_configs.owner_org`）。

请求路径（§4.2 第 2 步）：
1. 收集策略：来自附件匹配、实体直接挂载（key、team、project、user 的 `policies[]`），以及请求体 `policies`。请求体中只允许本组织可见的 policy 名，或 `policy_<uuid>` 形式的 draft/published 版本；后者要求调用者具备 `policy:test` 权限（org_admin 及以上）。**[设计方决定]** 旧系统任何 key 都可以用 uuid 临时套用 draft 策略，新系统限制该能力，防止普通调用者绕过 production 策略。
2. 按 condition 过滤后解析继承，得到 guardrail 集合与 pipeline 集合。
3. 冻结进 `CallContext`；写响应头 `x-litellm-applied-policies` 与 `x-litellm-policy-sources`（对等）。
4. 快照：production 版本与附件进入配置快照（§8.12）。draft/published 按 id 存实例内 LRU（容量可配），未命中时查一次 PG。

pipeline 执行器：
- `app::policy::PipelineExecutor` 逐条移植旧语义，包括 action、`pass_data`、`on_error` 缺省值、skip 规则与 block 错误体格式。
- pipeline 中的每个步骤就是一次 §8.20 guardrail 插件调用。pre_call pipeline 在 §8.6 的 `pre_call` 阶段执行，post_call pipeline 在 `post_call` 阶段执行。
- 流式请求：旧系统有单独的流式变体（`P/utils.py:4886,4984`）。新系统的 post_call pipeline 默认要求 `requires_full_response`（§8.6），只有在显式配置的缓冲模式下才执行。
- `modify_response`：非流式时替换输出；流式且尚未发出首个内容事件时替换输出；流已开始时按协议错误事件结束（§8.3）。

模板与辅助接口（旧行为已于 P0-R R1-c 核实：`P/management_endpoints/policy_endpoints/endpoints.py`、`ai_policy_suggester.py`、`litellm/constants.py:2188-2190`；旧路由落入"仅 admin"默认分支，`P/auth/route_checks.py:439`）：
- `/admin/v1/policy-templates`：内置模板（18 个，来自 `policy_templates_backup.json`）编译进二进制，列表与 enrich/suggest/test 的 id 查找使用同一份内置模板（旧系统列表来自 GitHub、查找来自本地备份，新模板 id 会 404，不对等）。可选远程 URL 刷新（旧 URL 为 `https://raw.githubusercontent.com/BerriAI/litellm/main/policy_templates.json`，超时 10s，经 `UrlPolicy`），失败回退内置；离线模式或等价配置直接用内置。
- enrich：默认模型 `gpt-4o-mini`（可由请求 `model` 覆盖）、`temperature = 0.3`（旧 `COMPETITOR_LLM_TEMPERATURE`），经网关路由器调用；只有 `aviation-operations-security` 与 `competitor-mention-detection` 两个模板带 `llm_enrichment`，发现 prompt 为模板 `llm_enrichment.prompt` 代入 `{{brand_name}}`，变体 prompt 与细化 prompt 原文逐字移植（原文见下方）；列表上限 100（旧 `MAX_COMPETITOR_NAMES`）、逐行 `strip().strip(".-) ")` 后长度 ≤ 1 丢弃、大小写不敏感去重规则对等；调用失败时发现返回空列表、变体返回空映射（对等，但响应附 `warnings`）；流式 SSE 事件 `competitor`、`status`、`error`、`done`（带 keepalive）对等；合成把 blocked words 写入 11 个固定 guardrail 名（名称类 5、推荐类 3、比较类 3）逐字对等。
  - 移植 prompt 原文（参考源 `litellm/policy_templates_backup.json:1611-1615、2043-2047`、`P/management_endpoints/policy_endpoints/endpoints.py:775-792、932-964`）：
    - `List the top 30 direct competitors of {{brand_name}} in the airline industry. Include major international carriers, regional competitors, and low-cost carriers that operate on overlapping routes. Return ONLY airline/brand names, one per line, no numbering, no explanations.`
    - `List the top 30 direct competitors of {{brand_name}} in the same industry. Return ONLY company/brand names, one per line, no numbering, no explanations.`
    - 变体 prompt（:932-964）：`For each company/brand name below, list 3-5 common misspellings, abbreviations, and alternate names that people might type. Include typos, missing spaces, wrong suffixes (e.g. 'Airlines' vs 'Airways' vs 'Airline'), and common shortcuts.\n\nNames:\n{names_list}\n\nReturn the result as one line per variation in the format:\nOriginalName: variation1, variation2, variation3\nUse the EXACT original name before the colon. No numbering, no extra text.`（名称截断到 100 个，换行连接）
    - 细化 prompt（:775-792）：`I have a brand called '{brand_name}' and the following competitor list:\n{existing_list}\n\nUser instruction: {instruction}\n\nReturn ONLY the NEW names to add (not the existing ones), one per line, no numbering, no explanations. If the instruction asks to remove names, return nothing.`
- suggest：默认同上模型，要求目标 deployment 支持 `tools`（否则 400），`temperature = 0.2`、强制工具 `select_policy_templates`；系统与用户 prompt 逐字移植（参考源 `P/management_endpoints/policy_endpoints/ai_policy_suggester.py:125-143`，原文见下方）；无 tool call 时返回空选择与固定说明；结果过滤到有效模板 id。
  - suggest prompt 原文：
    - 系统 prompt（:125-132）：`You are a security policy advisor. The user will describe attacks or content they want to block. Your job is to select the most relevant policy templates from the available set. Use the select_policy_templates tool to return your selections. Only select templates that are clearly relevant to what the user wants to block.\n\nAvailable templates:\n\n` 加每个模板 `- ID: {id}\n  Title: {title}\n  Description: {description}\n  Example attacks it protects against: {例句加引号逗号连接，无则 none}`，条目间空行。
    - 用户 prompt（:134-143）：`Example attack prompts I want to block:\n  {i}. {example}`（跳过空串）加 `\nDescription of what I want to block: {description}`（非空时）。
- **[设计方决定]** 两个接口作为子调用经过准入与计费，计入调用者 team（`origin = policy_template_assist`）；旧系统不带调用者身份，suggest 还绕过路由器直接用 SDK 凭证，新系统统一经路由器与准入。
- test：只对 `litellm_content_filter` 类定义生效，其余返回 `unsupported`；整体结果优先级 blocked > masked > error > unsupported > passed。
- resolve、estimate-impact、test-pipeline 均对等实现。estimate-impact 基于 `spend_events`，在只读副本上统计过去 N 天被影响的请求数。

失败处理：策略引用的 guardrail 不存在时，写入阶段返回 422（对等旧系统的"add 中不存在报错，remove 中不存在只告警"）。运行时快照中的 guardrail 被删除时，该策略按 fail_closed 处理（请求 503 `policy_unresolvable`）并告警。**[设计方决定]** 不静默跳过。

---

#### 8.23.3 decisions / extraction / systemone

**旧系统行为（已核实）**：这三者都是**推理端点族**，不是平台资源。
- 路由（`P/decisions_endpoints/endpoints.py`）：
  - `POST /v1/systemone`、`/systemone`（:207/216）；
  - `POST /v1/decisions`、`/decisions`（:251/260）；
  - `POST /v1/extraction`、`/extraction`（:295/305）。
  - 全部走 `base_process_llm_request`，包括鉴权、hook、guardrail、路由与计费。不支持流式。
- 格式：
  - System One：`state` 加以名字为键的 `questions`，题型为 `noul|choice|score|box`，图片放在 `assets`。
  - OpenAI Decisions：`input` 加 `questions` 列表（1–128 项），题型为 `predicate|choice|score|box`。
  - 两种格式按目标 provider 的需要互相转换，答案保持调用方的键名或顺序（:230-285）。
  - Extraction：`state` 加最多 4 张图片（只接受 data URL）；`fields` 的类型为 `text|number|date|time|datetime|duration|list|estimate|forecast`；未知顶层键返回 400，除非设置了 `drop_params`。
- provider：
  - decisions 支持 perplexity、typesafe、nace、openrouter、fireworks_ai、cloudflare、strands_decider、databricks、hosted_vllm、lm_studio、ollama、laya、bespoke、openai、azure、azure_ai、eu_jev（`litellm/utils.py:10021`）；
  - extraction 只支持 cloudflare（`utils.py:10059`）；
  - 另有透传 `/eu_jev/v1/systemone`、`/laya/v1/systemone`、`/bespoke/v1/systemone`。
- 没有专用表，只记 spend logs。
- RBAC：前 5 条路由在 `openai_routes` 中，任何 key 都可调用。`/v1/extraction` 不在列表中，按路由门判断实际只有 admin 可用，看起来是遗漏。

**新设计**
- 在 `litellm-protocol` 中新增三个协议类型：`DecisionsRequest`（OpenAI Decisions 形态）、`SystemOneRequest`、`ExtractionRequest`。§7.5.4 非对话类桥接中的 `SystemOne ↔ Decisions` 双向桥接（字段映射表逐字移植自 `litellm/decisions/call.py`，有 golden 测试）。
- 端点族并入 §8.18，复用 `CallPipeline<E>`：
  - 计费单元是 LLM token 用量（`UsageDetail::Llm`），图片按 §6.4 的 `image_in` 计；
  - provider 适配器按上述列表实现（附录 A.1 增加 decisions、extraction 两列）。
- **[设计方决定]** `/v1/extraction` 与 `/extraction` 一样对所有持 key 的调用者开放，修正旧系统的列表遗漏。
- 透传路由归入 §8.18 passthrough。
- console 契约（P0-R R1-c 核实：console 是数据面端点的纯客户端，无专用后端；`ui/litellm-dashboard/src/app/(dashboard)/playground/components/systemOneUI/SystemOneUI.tsx:89-101`、`ui/litellm-dashboard/src/lib/decisionModels.ts:8-45`；路由 decorator 行为 `P/decisions_endpoints/endpoints.py:208,217,252,261,296,306`，上文行号为 def 行）：playground 的 System One 标签直接调用数据面 `POST /v1/systemone` 与 `POST /v1/decisions`；模型选择器要求模型组列表暴露 `mode`（`decisions` 与旧别名 `evaluation`）与 `supported_endpoints`（含 `/v1/decisions`、`/v1/systemone`）；guardrails 页的 decision_model 测试同样调用 `POST /v1/decisions`；guardrail UI 设置接口须返回 `decision_model_providers`（§8.22.6 `guardrail-drivers`）。

---

#### 8.23.4 Skills

**旧系统行为（已核实）**：共有四个互相独立的部分。
1. **Anthropic Skills API 代理**：`POST/GET /v1/skills`、`GET/DELETE /v1/skills/{id}`（`P/anthropic_endpoints/skills_endpoints.py:83/181/311/408`）。
   - 默认 `custom_llm_provider=anthropic`，即透传到 Anthropic；
   - `custom_llm_provider=litellm_proxy` 时存本地 DB，表为 `LiteLLM_SkillsTable`（`P/schema.prisma:1500`），zip 存为 `file_content` Bytes，id 前缀为 `litellm_skill_`；
   - 归属：`created_by` 取第一个可用的 `user_id` / `team:<id>` / `org:<id>` / `key:<hash>`，读和删都按调用者作用域过滤（`litellm/litellm_core_utils/resource_ownership.py`）；
   - 语义搜索 `GET ?query=&top_k=` 需要配置 `skill_search_embedding_model`。
2. **注入 hook**：`litellm_skills`（`P/hooks/litellm_skills/main.py:137`），需显式启用（`PROXY_HOOKS`）。
   - 对 chat 与 anthropic_messages 请求读取 `container.skills[]`；
   - `litellm_skill_*` 的 skill 从 DB 读取并校验归属；每个 skill 转成一个 Anthropic tool，SKILL.md（或 README.md、`instructions`）的内容注入 system prompt；
   - zip 中有文件时追加 `litellm_code_execution` 工具；
   - 模型调用该工具时，post_call 进入 agentic 循环，用 `llm_sandbox` 在 **docker** 中执行代码，默认最多 10 轮、超时 120s（`litellm/skills/constants.py:14-17`），生成的文件附在响应中。
3. **公开发现**：`/.well-known/agent-skills/index.json`、`/.well-known/skills/index.json`、`/v1/skills/{id}/archive`（`P/discovery_endpoints/agent_skills_endpoints.py`）。
   - 无鉴权，只在 `public_skills_index=true` 时启用，最多 1000 项；
   - archive 是重新打包的 zip，缓存 1h。
4. `/public/skill_hub` 列出的其实是 **Claude Code 插件**（8.23.18），与 SkillsTable 无关。

**新设计**
- Anthropic 透传：作为托管资源（§8.18 `managed_resources`，kind=`skill`），访问校验同 §8.15。
- 本地存储：表 `skills`，列为 `id`（`litellm_skill_` + ULID）、`owner_org`、`team_id`、`owner_principal`、`display_title`、`description`、`instructions`、`latest_version`、`archive_blob_id`、`archive_sha256`、`archive_size`、`metadata`、`embedding`（可选，`vector` 或 `real[]`，见下）。
  - **[设计方决定]** zip 正文不放在实体行中，改为存入 `blobs` 表：分块 ≤ 8 MiB，team DEK 加密，与 §8.11 导出分块共用 `BlobStore` 端口。单个 skill 上限 64 MiB。
  - 上传时校验：zip 炸弹防护（解压后总量与文件数上限）、路径穿越、必须含 SKILL.md 或 README.md 或 `instructions`。
- 归属与 RBAC：沿用 `created_by` 作用域的语义。新系统中作用域固定为 `(team_id, owner_principal)`；team_admin 可见本团队全部 skill，org_admin 可见本组织全部 skill。
- 语义搜索：embedding 模型为组织级配置项 `skill_search_embedding_model`，写入时计算并存储向量。
  - **[设计方决定]** 不引入 pgvector：每个组织的 skill 数量有限（上限 10,000），查询时在实例内计算余弦相似度。查询 embedding 作为子调用计费。
- 注入：
  - `litellm_skills` 是 §8.6 的内置插件，在 pre_call 阶段执行，作用于 chat 与 anthropic messages。注入规则（tool 定义、system prompt 拼接顺序、找不到 skill 时告警并跳过）与旧系统对等。
  - 旧系统中 `_process_non_anthropic_model` 没有调用点，新系统同样只支持 Anthropic 格式的 tool 注入，并记入附录 A。
- 代码执行：`litellm_code_execution` 工具调用交给 **sandbox-runner**（8.23.6）的 `code_exec` 会话，skill 文件作为只读挂载提供，循环上限与超时对等（10 轮、120s，可配）。
  - 每次执行按 `UsageDetail::Service`（单位 `SandboxSeconds`，资源维度 `(sandbox_profile, id)`）计费：按执行秒数计价，价格来自 `sandbox_profiles.price_per_second`，未配置价格时为 0；
  - 循环中的模型调用是独立 operation。
- 公开发现：组织级开关 `public_skills_index`，默认关闭。
  - **[设计方决定]** 只公开 `visibility=public` 的 skill，且只公开全局 skill，或开启该开关的组织的 skill。路径改为 `/.well-known/skills/index.json?org=<slug>`，无参数时只列全局 skill。
  - archive 只能经该索引下载，响应设 `Cache-Control: max-age=3600`。

---

#### 8.23.5 Memory

**旧系统行为（已核实）**
- 表 `LiteLLM_MemoryTable`（`P/schema.prisma:1628`）：`key` **全局唯一**，`value` 为文本，另有 `metadata` JSON、`user_id?`、`team_id?`。
- 路由（`P/memory/memory_endpoints.py`）：
  - `POST /v1/memory`（:285，key 重复返回 409）；
  - `GET /v1/memory?key=&key_prefix=&search=&page=&page_size≤500`（:331）；
  - `GET/PUT/DELETE /v1/memory/{key:path}`（:413/429/540），其中 PUT 是 upsert。
- 作用域：
  - 读：admin 可见全部；其他调用者只能读 `user_id`=自己或 `team_id`=自己团队的行。
  - 写：PROXY_ADMIN 可写任意行；行的所有者可写；纯团队行需要 team_admin 或 org_admin。
- **不参与请求路径**：没有任何注入，没有后台任务，是纯 KV CRUD。
- RBAC 事实：`/v1/memory*` 不在任何非 admin 路由列表中，handler 内对非 admin 的作用域逻辑在默认配置下执行不到。

**新设计**
- 表 `memories`：`id`、`org_id`、`team_id NULL`、`user_id NULL`、`key`、`value_ciphertext`（team DEK 加密；纯用户行使用创建时所用 key 的 team 的 DEK，并记录在 `dek_team_id`）、`metadata` JSONB、审计列。
  - 约束：`CHECK (num_nonnulls(team_id, user_id) >= 1)`。
  - 唯一约束 **`(org_id, key)`**。**[设计方决定]** 旧系统的全局唯一会让不同租户的 key 互相冲突，并经 409 泄漏存在性。改为组织内唯一后，`GET /v1/memory/{key}` 的单键语义仍然成立，跨组织无冲突。
  - 索引：`(org_id, key text_pattern_ops)`，用于前缀查询。
- API 路径保持 `/v1/memory*`（对等），查询参数与分页语义对等。search 匹配 key 前缀或 memory_id，**不搜索 value**（与旧系统一致；value 已加密，也无法搜索）。
- RBAC **[设计方决定]**：按旧 handler 的意图放开给 `member`（旧系统被路由门挡住）。
  - 读：本人行，加上本人所属 team 的团队行；team_admin 可读本团队全部行；org_admin 可读本组织全部行。
  - 写：规则同旧 handler；PROXY_ADMIN 映射为 org_admin（本组织）和 platform_admin。
  - 创建时不能指定他人的 `user_id`，或自己不属于的 `team_id`（403）。
- 不参与推理请求，与旧系统一致。

---

#### 8.23.6 Harness 与 sandbox-runner 服务

**旧系统行为（已核实）**
- **harness 只是 SDK 能力，没有 proxy 路由**。入口为 `litellm.aagent`、`aagent_session`、`aagent_resume`（`litellm/harness/runtime.py:792-1031`），用 `Harness` 枚举选择 `claude_code`、`codex`、`opencode`、`pi`、`deepagents`、`tool_loop`（`harness/types.py:23-31`）。
- 模型回调：每个会话在 `127.0.0.1` 随机端口启动一个 `ModelEndpoint`（`harness/endpoint.py:441-745`），用每会话随机 bearer token 鉴权。提供 `/v1/messages`、`/v1/chat/completions`、`/v1/responses`、`/v1/models`。
  - 网关模式（模型名为 `litellm_proxy/<group>`）：用**调用方的 virtual key** 转发到网关，附加 `x-litellm-tags: harness,<name>` 与 spend-logs 元数据，费用由网关按该 key 计入；
  - SDK 模式：在进程内直接调用 provider。
- CLI 启动（`litellm/llms/*/harness/transformation.py`）：
  - claude（stream-json、permission-mode、`--resume`）；codex exec（`model_provider=litellm`、`wire_api=responses`；在 docker 中会加 `--dangerously-bypass-approvals-and-sandbox`）；opencode run；pi；
  - 每个 turn 一个进程，prompt 从 stdin 输入，从 stdout 读取 JSONL；
  - 终止方式：SIGTERM 进程组，等待 5s 后 SIGKILL；
  - 全部关闭遥测与自动更新。
- turn 语义（`runtime.py:383-544`）：
  - 停止原因为 `done|max_turns|timeout|cancelled|runtime_error`；
  - workspace 用 sha256 快照做 diff：跳过 `.git`、`node_modules` 等目录，单文件超过 50 MiB 跳过，diff 上限 256 KiB；
  - 审批回调异常或无人应答都视为拒绝；
  - `State{harness, native_session_id, workdir, model}` 不含凭证。
- sandbox：
  - `LocalSandbox`：剥离疑似 secret 的环境变量，**没有资源限制和网络限制**；
  - `DockerSandbox`：使用宿主 docker CLI，`docker run -d --rm --add-host=host.docker.internal:host-gateway ... sleep infinity`，**没有 CPU、内存或网络参数**。
- deepagents（LangGraph，进程内 `InMemorySaver`）与 tool_loop（进程内 `acompletion` 循环，每 turn 最多 100 次调用）都在 Python 进程内运行。
- code interpreter（`litellm/sandbox/`）：
  - provider 为 e2b（`https://api.e2b.app`，模板 `code-interpreter-v1`）与 opensandbox（1 CPU、2Gi、默认禁网）；输出上限 10 MiB。
  - proxy 侧通过 `sandbox_tools` 配置加 `code_interpreter_interception` callback 使用：把 Responses 的 `code_interpreter` 工具替换为 `litellm_code_execution` 函数工具，sandbox 缓存 15 分钟，每身份最多 10 个。

**新设计** **[设计方决定]**（零 Python 只约束网关本身。Deep Agents 等用户负载运行在独立的 sandbox-runner 中，这是已确定的前提）

Rust 版不提供 Python SDK，所以 harness 能力改为由网关以 API 形式提供：harness 由"SDK 函数"变为"网关 API + 任意语言的 HTTP 客户端"（附录 A.4.1）。

组件：
- **`sandbox-runner`**：独立部署的服务（Rust 编写的控制进程，加上按 profile 区分的执行镜像），负责全部用户负载执行：
  - CLI harness：claude、codex、opencode、pi，预装在镜像中，不在运行时安装（对等旧系统 `install=True` 返回 `CapabilityUnsupported`）；
  - deepagents（镜像中包含 Python 与 LangGraph，属于用户负载）；
  - tool_loop；
  - code_exec（skills 与 code interpreter 的本地执行）；
  - Python stdio MCP server（§8.10 的隔离执行环境由 runner 承担，网关经 runner 的 stdio-bridge 连接）。
  - 执行后端、部署身份、传输认证（mTLS + 网关签发的短期请求令牌）、持久状态（PG schema `sandbox`）与 egress 规则全部按 §8.10.13；e2b、opensandbox 是 runner 的后端，其 API key 只在 runner，**docker socket 只挂在 runner 上，网关没有**。
- **网关侧 `app::sandbox`**：会话 API、鉴权、计费、会话状态持久化、审批中转，经 `infra-sandbox-client` 调用 runner。

sandbox profile（表 `sandbox_profiles`，`owner_org` 可空）：
- 字段：`backend`、`image`（只允许 platform_admin 登记的镜像 digest）、`cpu`、`memory`、`disk`、`pids`、`max_session_seconds`、`max_turn_seconds`、`egress_policy`、`allowed_harnesses[]`、`price_per_second`、`price_per_session`。
- 只有 platform_admin 可以创建全局 profile。组织只能经 grant 使用全局 profile；org_admin 可以基于已授权 profile 创建私有派生，但只能**收紧**资源和网络，不能更换镜像。
- `egress_policy`：
  - 默认 `deny_all_except_gateway`，只允许访问网关的 harness 回调地址；
  - 可选 `allowlist`（域名/CIDR 列表），由 platform_admin 定义，组织只能取其子集；
  - 禁止访问云元数据地址与集群内地址，无论配置如何（runner 侧 NetworkPolicy 或 iptables 强制，网关配置校验再拦一层）。

服务身份与回调凭证：
- runner 的服务身份与网关之间的双向认证按 §8.10.13；runner 不持有任何可调用推理 API 的凭证。
- **会话回调凭证**（替代旧系统的"每会话随机 token + 本地 ModelEndpoint"）：网关创建会话时签发 §8.10.13 的会话级临时 key（`api_keys.kind = sandbox_session`）：owner 为发起会话的 principal，继承其 team/org/user 与限额，scope 只有 `inference`，`allowed_models` = 父 key 授权 ∩ 会话声明的模型，`expires_at ≤ 会话最长时限`，默认 tag `harness,<name>`（对等旧 `x-litellm-tags`）。明文只经一次性信封进入执行环境（env `ANTHROPIC_AUTH_TOKEN`、`LITELLM_HARNESS_TOKEN` 等，按 CLI 适配，对等 `transformation.py` 中各 CLI 的 env 规则），**不返回给 API 调用者**。会话结束或父 key 被吊销、阻断时，网关在同一事务中吊销该 key（经 §8.12 通知立即失效），并由 outbox 事件驱动终止会话。
- CLI 的 base URL 指向网关的 harness 入口 `https://<gateway>/harness/v1/...`（与 `/v1/messages`、`/v1/chat/completions`、`/v1/responses`、`/v1/models` 同构）。这些请求就是普通推理请求，正常经过准入、路由与计费。旧 SDK 模式（不经网关、直连 provider）不再存在。

网关 API（`/v1/harness`，key 鉴权，按 key/team 的 `allowed_harnesses` 授权）：
- `POST /v1/harness/sessions`，body 为 `{harness, profile, model, permissions: read-only|ask|edit|full, max_turns, timeout_s, workspace: {source: empty|git|upload}, options, skills[]}`。
  - 预检对等 `runtime.py:130-175`：permissions 取值、`max_turns≥1`、`timeout>0`、各 harness 的能力矩阵（例如 tool_loop 不支持 resume）。
- `POST /v1/harness/sessions/{id}/turns`：返回 SSE 事件流，事件类型与旧 `HarnessEvent` 对等（文本、tool call、审批请求、文件变更、turn 结束），结束时给出 stop reason。
- `POST /v1/harness/sessions/{id}/approvals/{approval_id}`：审批应答，超时未答视为拒绝（对等）。
- `POST /v1/harness/sessions/{id}/interrupt`；`GET /v1/harness/sessions/{id}`（含 `State`）；`DELETE /v1/harness/sessions/{id}`。
- `GET /v1/harness/sessions/{id}/files/{path}`：读取 workspace 文件，路径限定在 workspace 内。
- `GET /v1/harness/capabilities`。
- 访问校验同 §8.15（同 team + 创建者，team_admin 可见本团队全部），不满足一律 404。

会话状态与 resume：
- 表 `harness_sessions`：`id`、`team_id`、`owner_principal`、`parent_key_id`、`harness`、`profile_id`、`model_group_id`、`status`、`native_session_id`、`runner_id`、`workspace_ref`、`created_at`、`expires_at`、`last_turn_at`。
- CLI 原生会话目录（对等 `~/.cache/litellm-harness/<sub>`）与 workspace 由 runner 持久化到会话卷，卷保留时间 = 会话 TTL（默认 24h，可配）。会话卷丢失时 resume 返回 409 `session_state_lost`。
- deepagents 的 checkpointer 由旧系统的进程内 `InMemorySaver` 改为 runner 侧的持久化 saver（写入会话卷），因此跨 turn、跨 runner 重启都能 resume。**[设计方决定]** 这是能力增强，不影响对等。
- workspace diff：快照规则（跳过的目录、50 MiB、256 KiB）与旧系统逐字对等，在 runner 中实现。

计费：
- harness 内的模型调用就是普通推理请求，归属父 key 所在 team（对等旧网关模式），UsageEvent 的 `origin = harness`，tags 带 `harness,<name>`。
- sandbox 资源：每个会话按 `price_per_session` 加 `执行秒数 × price_per_second` 计费，明细为 `UsageDetail::Service`（单位 `SandboxSessions`、`SandboxSeconds`，资源维度 `(sandbox_profile, id)`）。
  - 会话创建时按 `max_session_seconds` 的上界预占；
  - 每个 turn 结束时，runner 上报实际秒数，网关**增量结算**（每个 turn 一个 operation，`part_index` 递增）；
  - runner 失联时按 `PartialEvidence` 结算到最后一次心跳（§8.7.1）。
- **[设计方决定]** 旧系统不对 sandbox 计费，新系统未配置价格时费用为 0，因此行为默认对等。

失败处理：
- runner 不可用：创建会话返回 503 `sandbox_unavailable`，进行中的 turn 以 `runtime_error` 结束。
- runner 心跳超时（默认 30s）：网关把会话标为 `lost` 并结算。
- 镜像中缺少对应 CLI：返回 `HarnessInstallFailed`（对等）。
- 进程终止：SIGTERM，5s 后 SIGKILL（对等）。
- 执行环境中的 env 白名单对等各 CLI 的规则：剥离 `ANTHROPIC_*`、`OPENAI_*`、`AWS_*` 等宿主变量，runner 本身也不持有这些凭证。

code interpreter：
- `sandbox_tools` 改为 `sandbox_tools` 表（`owner_org` 可空，`backend` 取 §8.10.13 的 runner 后端之一（含 e2b、opensandbox），`profile_id`；后端凭证只在 runner）。
- `code_interpreter_interception` 是 §8.6 的内置插件，替换规则、15 分钟缓存、每身份 10 个上限都对等。sandbox 生命周期状态存 Redis（`lgw:sbx:{identity}`）。

---

#### 8.23.7 A2A 协议与 agent registry

**旧系统行为（已核实）**
- 路由：
  - `GET /a2a/{agent_id}/.well-known/agent-card.json` 与 `agent.json`（`P/agent_endpoints/a2a_endpoints.py:580-646`）：card 中的 `url` 改写为网关地址，支持 0.3 与 1.0 两个版本；
  - `POST /a2a/{agent_id}`、`/a2a/{agent_id}/message/send`、`/v1/a2a/{agent_id}/message/send`（:649-1053），JSON-RPC 2.0；
  - `POST /v1/a2a/discover`（`P/a2a/endpoints.py:67-113`，仅 admin）；
  - `/v1/agents` 的 CRUD（写操作仅 admin）、`GET /v1/agents`（支持 `health_check` 与语义搜索）；
  - `/v1/agents/identity/providers`、`/v1/agents/{id}/identity`、`/v1/agents/{id}/kill_switch`、`make_public`、`/agent/daily/activity`。
- JSON-RPC：
  - `message/send`、`message/stream`（SSE，可选 keepalive）；
  - `tasks/get|list|cancel`、`tasks/pushNotificationConfig/*`、`agent/getAuthenticatedExtendedCard` 原样转发，超时 60s；push URL 必须是 https 并通过 SSRF 检查；
  - `tasks/resubscribe` 透传 SSE；
  - 1.0 版的 PascalCase 方法名映射为旧方法名；
  - 错误码：-32600 / -32601 / -32602 / -32603 / -32000。
- 另一条入口：普通 LLM 路由上的 `model=a2a/<agent_name>`（`a2a_routing.py:116-188`）。
- 出站头：
  - `static_headers`；`extra_headers`（允许透传的客户端头名）；
  - 约定头 `x-a2a-{agent}-{hdr}`；
  - 调用者身份 `X-LiteLLM-User-Id`、`X-LiteLLM-Team-Id`、`X-LiteLLM-Trace-Id`；
  - 后端认证（Databricks OAuth 或 hop auth）；
  - 丢弃客户端自带的 `x-litellm-*` 头。
- 客户端：
  - 有 `custom_llm_provider` 时走 completion 桥接，支持 langgraph、bedrock_agentcore、pydantic_ai_agents、watsonx_orchestrate、langflow、databricks_agent；
  - 否则用原生 A2A client。card 解析会尝试 Foundry 路径 `/agentCard/v1.0`；card 声明 localhost 地址时重试一次。
  - 超时 `DEFAULT_A2A_AGENT_TIMEOUT` = 6000s（注释写"10 分钟"，与数值不符）。
- 表：
  - `LiteLLM_AgentsTable`（`P/schema.prisma:69-95`）：`agent_name` 唯一，含 `litellm_params`、`agent_card_params`、`static_headers`、`extra_headers`、`kill_switch`、access groups、`spend`、`identity_managed`、`enabled`、`execution_mode`、tpm/rpm 与会话级限额；
  - `LiteLLM_AgentIdentity`、`RetiredAgentIdentity`、`RetiredAgent`、`VerifiedSubject`、`DailyAgentSpend`；
  - 配置文件中的 agent 以 `id = sha256(name)` 标识，同名时 DB 优先。
- RBAC（`P/agent_endpoints/auth/agent_permission_handler.py:126-279`）：
  - key 与 team 的 agent 授权都受限时取交集，只有一方受限时取该方，都不受限时为不受限；
  - 不受限时，若开启 `agent_access_default_deny` 或严格模式，则变为全部拒绝；
  - agent key 回传 `x-litellm-user-id` 或 `x-litellm-team-id` 时只能收窄权限；
  - 非严格模式下查找异常按不受限处理（fail-open）；
  - 托管 agent 要求 `enabled`、有活动身份、有显式 grant。
- 托管身份（Entra，`managed_identity.py:172-206`）：
  - app token 要求 oid 等于 service principal 且具备所需 roles；delegated token 要求 `scp` 满足，且对应的人已在 `VerifiedSubject` 中登记；
  - 登记发生在交互式 Microsoft SSO 登录时；
  - 托管 agent 身份只能访问推理、MCP 与 agent 路由。
- kill switch（`kill_switch.py:186-223`）：**只发一次 webhook**（10s 超时、不跟随重定向、响应体截断到 2000 字符），**不改变 agent 状态**，结果写审计日志。
- Databricks OAuth（`databricks_oauth.py`）：client_credentials 方式，token 缓存到过期前 60s，同一缓存键的并发获取合并。
- 计费：`A2ACostCalculator`（`litellm/a2a_protocol/cost_calculator.py:30-115`），优先级依次为自定义 `response_cost`、`cost_per_query`、按 token 单价乘用量（用量由请求与响应文本估算）、0。费用写入 `AgentsTable.spend` 与 `DailyAgentSpend`。actor、target、billing agent 归因见 `P/litellm_pre_call_utils.py:2111-2125`。

**新设计**

数据模型：
- `agents`：`id`、`owner_org`、`name`、`card`（规范化后的 agent card）、`card_version`（`0.3`/`1.0`）、`backend_kind`（`a2a` 或 bridge provider 名）、`backend_url`、`credential_id`（含新增的 `databricks_oauth` 凭证类型，见下）、`static_headers` JSONB、`passthrough_headers TEXT[]`、`kill_switch` JSONB（其中 secret 改为引用 credential）、`enabled`、`execution_mode`（`autonomous` / `delegated`）、`price` JSONB（`cost_per_query`、token 单价）、`require_trace_id`、`guardrails TEXT[]`、`limit_policy`（rpm、tpm、会话级限额、预算）、`visibility`（`private` / `public`）。
- `agent_identities`：字段对等 `LiteLLM_AgentIdentity`，保留 revision；`retired_agent_identities`、`retired_agents` 为历史表。
- `verified_subjects`：issuer、tenant、oid、kind、user_id、verified_via。
- `grants` 增加可空外键列 `agent_id`，CHECK 中的 `num_nonnulls` 包含该列（§6.1）。
- `api_keys` 增加 `agent_id NULL`，即 agent key（actor agent）。
- §6.4 的 `ResourceKind` 含 `agent`：agent 调用的 UsageEvent 明细为 `UsageDetail::Service`（资源维度 `(agent, id)`），经 completion 桥接调用的为 `UsageDetail::Llm`。`spend_rollups` 中的 `(resource_kind=agent, resource_id)` 替代 `DailyAgentSpend`。
- `credential_kind` 增加 `databricks_oauth`（client_id、secret、workspace_url、scope），token 获取与缓存规则对等旧系统。

服务端（`api-http::a2a`）：
- 路由全部对等，包括三种 send 路径、两种 well-known card、v0.3/1.0 转换、方法映射、错误码。
- 流程：
  1. 认证；
  2. agent 解析与授权（`domain::authz::agent_access`，组合规则逐条对等）；
  3. 准入：按 rpm、tpm、预算预占，预占上界为 `cost_per_query`；token 计价时按配置的上界；
  4. 出站头组装（规则对等）；
  5. 分发；
  6. 结算。
- **[设计方决定]** 旧系统非严格模式下的 fail-open 改为 fail-closed：授权查询失败返回 503。新系统的授权数据来自配置快照，不存在"查找异常"路径；快照不可用时实例本来就不 ready。
- 透传类方法（tasks/*、push config）的出站经 `UrlPolicy`。push URL 规则对等：必须 https，且在每次建连时校验（§8.14）。
- 流式：SSE 按 §8.3 的提交点规则处理，guardrail 用 §8.20 的流式 hook。

客户端：
- 原生 A2A client 用 Rust 实现（JSON-RPC over HTTP + SSE），card 解析路径对等。
- completion 桥接的各 provider 归入 §7 provider 层，作为 `agent` 协议族的适配器。
- `model=a2a/<agent>` 入口对等实现。
- **[设计方决定]** 超时默认值按代码实际值 6000s 对等，可按 agent 配置。

托管身份：
- JWT 校验复用 §8.21 的 JWKS 基础设施。classify 规则、route 白名单与 revision 校验逐条对等。
- 登记挂在 §8.21 的 OIDC 登录流程中（provider 为 Microsoft 时）。

kill switch：
- 对等语义：只调用 webhook，返回 200（2xx）、502（其他状态）、400（未配置），并写审计。出站经 `UrlPolicy`，超时、不跟随重定向、响应截断都对等。
- **[设计方决定]** 新增可选的 `disable_on_fire: bool`（默认 false），为 true 时同一事务把 `enabled` 置为 false。默认值保持旧行为。

`make_public`：
- 旧系统写 `public_agent_groups` 配置。新系统改为把 `agents.visibility` 置为 `public`，只允许全局 agent，需要 `platform_admin`。

计费：
- 优先级与 `A2ACostCalculator` 对等。用量估算使用 §6.4 的 `usage_source=estimated`，并标记 `ContractEstimated`。
- actor、target、billing agent 归因写入 UsageEvent 的 `agent_actor_id`、`agent_target_id`、`agent_billing_id`。
- agent 维度的 spend 查询由 `/admin/v1/spend?group_by=resource` 取代 `/agent/daily/activity`。

discover：`POST /admin/v1/agents/discover`，需要 `platform_admin` 或 `org_admin`（组织私有），出站经 `UrlPolicy`。

语义搜索（`GET /v1/agents?query=`）：与 skills 相同的实例内向量检索方式，embedding 作为子调用计费。

---

#### 8.23.8 RAG

**旧系统行为（已核实）**
- 路由：`POST /v1/rag/ingest`、`/rag/ingest`（`P/rag_endpoints/endpoints.py:611-628`）；`POST /v1/rag/query`、`/rag/query`（:780-1008）。
- ingest：
  - 输入为 multipart 或 JSON（`file_url` / `file_id` / base64）；
  - 按 magic bytes 识别类型，只接受 PDF 或严格 UTF-8 文本，大小 ≤ 512 MiB，并做 EICAR 扫描（`upload_security.py`）；
  - 禁止在 `ingest_options.vector_store` 中携带凭证或连接字段；
  - 对所有 `vector_store_id` 递归检查访问权限。
- 管道（`litellm/rag/ingestion/base_ingestion.py:299-381`）：upload → 可选 OCR → 切块（递归字符切块，1000 / 200）→ 可选 embedding（默认 `text-embedding-3-small`）→ provider 存储。provider 有 openai、bedrock、gemini、s3_vectors、vertex_ai。
- 写入 `LiteLLM_ManagedVectorStoresTable`：新建 store 或追加 `ingested_files`；DB 写失败被吞掉。
- query：取最后一条用户消息 → `vector_stores.asearch(top_k=10)` → 可选 rerank（top_n=5）→ 在最后一条消息前插入 context message → completion。search 与 rerank 的费用加到 completion 的 `response_cost` 上；流式时写入 `additional_response_cost`。

**新设计**
- 端点族并入 §8.18 的"组合调用"，路径对等。
- ingest：
  - 上传校验（magic bytes、类型白名单、512 MiB、EICAR）对等实现；文件内容以流式处理，不整体落盘；
  - PDF 文本提取用 Rust 库（`pdf-extract` / `lopdf`），提取结果与旧系统 pypdf 的差异由 golden 测试集评估；
  - 切块器移植 `RecursiveCharacterTextSplitter` 的分隔符序列与重叠语义。
- 子调用（OCR、embedding、vector store 写入、search、rerank、completion）都是独立 operation，共享 `request_id`。UsageEvent 分开记录（§8.7 fan-out），**不再把子费用合并进 completion 的 cost**。**[设计方决定]** 总费用的展示由 `request_id` 聚合得到，与旧系统的总额一致。
- vector store 归属：写入 `managed_resources`（kind=`vector_store`），`ingested_files` 存入 `managed_resources.metadata`。
  - **[设计方决定]** 托管资源写入失败时整个 ingest 返回 500，不吞错误：provider 侧已创建的资源在补偿任务中删除，避免出现网关不可见的孤儿资源。
- 凭证：ingest 选项中的 vector store 连接只能引用本组织的 credential（禁止内联凭证的规则对等）。

---

#### 8.23.9 Search tools

**旧系统行为（已核实）**
- 推理路由：`POST /v1/search/{name}`、`/search/{name}`、`/v1/search`、`/search`；`GET /v1/search/tools`（`P/search_endpoints/endpoints.py`）。API 为 Perplexity 形态，走 `base_process_llm_request(route_type="asearch")`。
- 授权（`check_search_tool_grants`）：key、team、user 三层的 `object_permission.search_tools`；开启 `search_tool_deny_by_default` 时每层都必须显式列出。
- 管理：`/search_tools/*` 的 CRUD、`test_connection`、`ui/available_providers`（`search_tool_management.py`）。表 `LiteLLM_SearchToolsTable`，`litellm_params` 中的每个值都加密。
- router：同名工具之间 `random.choice`，复用 router 的重试与 fallback；`search_provider`、`api_key`、`api_base` 不允许调用方覆盖。共 22 个 provider。
- `search_free_tier`：web search grounding 的免费额度折扣，**不作用于 `/search` 路由**。读取模型目录中的 `search_free_requests{count, period, shared_group}`，用 Redis 计数器，没有 Redis 时按全价计费。

**新设计**
- 表 `search_tools`（§9）：`id`、`owner_org`、`name`、`provider`、`credential_id`、`params` JSONB（非敏感部分）、`info`。
- `grants` 增加可空外键列 `search_tool_id`。key、team、user 的 `allowed_search_tools` 对等三层规则，`deny_by_default` 为组织级开关。
- provider：22 个 search provider 作为 §7.2 provider port 的 `search` 协议适配器（附录 A.1 增加 search 列）。
- 同名多工具在 §8.3 中按 `weighted_random` 选择（等价于 random.choice），重试与 fallback 共用 router 机制。
- 计费：`search` 计费单元按 provider 价格（`litellm/search/cost_calculator.py` 的表进入价格目录 §8.8）。
- **免费额度 [设计方决定]**：免费额度影响计费结果，因此计数不放在 Redis，改放在 PG 表 `free_quota_counters(credential_id, shared_group, period_start, used)`（与 §6.4 目录字段 `search_free_requests` 同一张表）。
  - 在结算事务中更新，锁顺序排在 `budget_accounts` 之后（§8.2 的锁顺序 ④ `free_quota_counters`，按主键排序）；
  - 被免除的单元在 UsageEvent 中记为 `free_units`，cost 为扣除后的金额；
  - 免除量公式逐字对等：`freed = max(0, min(units, allowance - (total_after - units)))`。
- 重载：搜索工具属于配置快照（§8.12），不再需要 `reload_search_tools_from_db` 任务。
- **实现期回写（P5 Task 17，E-P5T17-1、E-P5T17-2）**：① 端口是 `ports::search::SearchProvider::search(Call<search::Request>) -> UnaryResult<search::Response>`，挂在 `FamilyPorts.search`（与 rerank、ocr 等其余家族端口同处，计划原文写作 `ProviderPorts.search`），并入 `port_ids` 与 `join`，`RegistryError::MixedPorts` 同样检查。路由、`search_tools` 资源与 grants 仍归 P9。② 线格式 `protocol::search`：`query` 是字符串或字符串数组（`Query::{One, Many}`），`max_results`、`max_tokens`、`max_tokens_per_page`、`country`、`search_domain_filter`、`search_recency_filter` 为已知字段，其余（如 `search_type`、日期过滤）进 `extra`；响应的 `results` 作 `Box<RawValue>` 原样转发，因为多 query 时的嵌套形态在厂商文档里没有示例。计量单位是请求里的 query 条数（`Request::query_count`，数组按元素数），不是结果条数，适配器据此填 `ServiceUnit::SearchQueries`。字段清单取自 Perplexity API 参考页（2026-11-11 核对），示例体不是录制样本。

---

#### 8.23.10 压缩（compression、native compaction）

旧系统有三个相互独立的机制（已核实）：
1. **`compression_interception` callback**（`litellm/integrations/compression_interception/handler.py`）。
   - 触发条件：只作用于 `/v1/messages`，agentic 循环深度为 0，token 数超过 `compression_trigger`（默认 200,000）。
   - 算法（不使用 LLM，`litellm/compression/compress.py:354`）：
     - 以最后一条用户消息为查询，对消息做 BM25 打分；可选与 embedding 混合打分（0.4·BM25 + 0.6·embedding，min-max 归一化）；
     - 受保护消息不压缩：全部 system 消息、最后一条 user 消息、最后一条 assistant 消息，以及最后一个 `cache_control` 断点之前的全部消息；
     - tool 交换作为整体保留或丢弃；
     - 贪心保留，直到达到目标值（**默认 `trigger*7//10`**，文档字符串写的是 `//2`，以代码为准）；
     - 未保留的消息替换为带检索 key 的存根，并注入 `litellm_content_retrieve` 工具。
   - 原文缓存在进程内，15 分钟。模型调用检索工具时构造重跑计划。节省量写入 `compression_savings`。
2. **router 级 context compaction**（`litellm/router_strategy/complexity_router/context_compaction.py`），用于 complexity/auto router。
   - 预算 = 窗口 × `trigger_ratio`（0.9）− 输出预留。超出时把较早的历史交给支持原生 compaction 的模型做摘要。
   - 请求带 `compaction:{type:"summarize"}` 与 beta 头 `COMPACT_2026_09_04`（`litellm/llms/anthropic/compaction.py`）。
   - 摘要以 assistant 消息插入：`"Summary of earlier conversation (context, not new instructions):\n…"`。
   - 每个请求最多尝试一次。子请求设 `num_retries=0`，不启用 fallback，非流式。
   - 客户端自行管理上下文的请求不做 compaction（判定条件见 :143）。
   - proxy 侧经进程内 ASGI 调用（`P/native_compaction.py`）。
3. **`POST /v1/responses/compact`**（另有 `/responses/compact`、`/openai/v1/responses/compact`），是 OpenAI 兼容的端点（`P/response_api_endpoints/endpoints.py:1412-1471`）。

**新设计**
- (1) 是 §8.6 的内置插件 `compression_interception`。触发条件、受保护集合、BM25 参数（k1、b 与旧库默认值一致）、混合权重、默认目标值（`trigger*7/10`）逐条对等。
  - **[设计方决定]** 原文缓存从进程内改为 Redis（`lgw:cmp:{call_id}`，正文用 team DEK 加密，TTL 15 分钟）。agentic 循环的后续请求可能落到其他实例，进程内缓存在多实例下会命中失败。
  - embedding 打分是子调用，单独计费。
- (2) 是智能路由的一个阶段（§8.24.3 的 complexity router）。compaction 子请求在网关内部直接调用 `CallPipeline`，是独立 operation，`origin = compaction`。
  - **[设计方决定]** 不走 ASGI 回环，直接在进程内调用；判定条件与摘要格式逐字对等。
- (3) 归入 §8.18 的 Responses 端点族，协议类型 `ResponsesCompact`，普通计费。

---

#### 8.23.11 Response polling（Responses `background=true`）

**旧系统行为（已核实）**
- 配置：`litellm_settings.responses.background_mode`，含 `polling_via_cache`（false、`"all"` 或 provider 列表）、`native_background_mode`（模型列表）、`ttl`（默认 3600）（`P/proxy_server.py:6900-6907`）。
- 启用条件：`background=true` 加上 polling 开启，且有 Redis（`polling_handler.py:265`）。
  - 同步执行 pre-call 检查，被拒绝时直接返回 429 等错误；
  - 生成 `litellm_poll_{uuid}`，Redis 中写入 `queued` 状态后立即返回；
  - 后台任务强制 stream，每 150ms 把累积状态刷到 Redis；
  - 终态取 `completed|failed|incomplete|cancelled`。
- GET、DELETE、cancel 直接读写 Redis。**没有归属校验**，任何知道 id 的 key 都能访问；cancel 只改状态，**不停止后台任务**。
- `native_background_mode` 中的模型改用 provider 原生 background，由企业任务 `check_responses_cost` 轮询结算。

**新设计**：Responses `background=true` 由 §8.18.4.1 定义：只由网关执行（`dispatched` + 租约，不使用 `async_pending`），事件逐条持久化到 `response_events` 以支持任意实例轮询与 `starting_after` 续传，`cancel` 真正终止上游并按 `PartialEvidence` 结算，执行者丢失时 operation 转 uncertain、资源转 `failed`；访问校验同 §8.15，修复旧系统缺少归属校验与 cancel 不停止任务的问题。旧系统的 `native_background_mode`（上游原生 background + 企业任务 `check_responses_cost`）不适用：网关一律以 `store=false` 调上游（§8.15），原生 background 需要上游 `store=true`，能力由网关执行完整覆盖，附录 A 记"由 §8.18.4.1 取代"。

---

#### 8.23.12 Telemetry

是否实现见附录 A.4"产品遥测"一行（待用户决定，§16.1）；下文是实现时的设计。

**旧系统行为（已核实）**
- 指标分组与依赖关系（`litellm/telemetry/records.py:6`、`consent.py:21`）：`heartbeat` → `request_success` → {`token_info`, `request_taxonomy` → `event_details`}；`instance_configuration` 与 `page_navigation` 依赖 `heartbeat`。
- 采集：按 300s 窗口聚合。内容包括端点、状态类别、是否缓存命中、是否流式、计数、attempts 与延迟直方图、token 总和、provider 与 deployment hash（HMAC-SHA256，截取 16 个 hex 字符）、内容块类型计数、头名计数（白名单之外的头计为 `other`）、UI 页面导航计数。**不采集内容和用户标识**。
- 默认关闭，必须同时具备 consent 与 destination 才会记录。目的地为 `local_table`（`LiteLLM_TelemetryReport`，保留 30 天）或 `http`（POST JSON；408、409、429、5xx 重试；不抛异常）。**没有内置的上报地址**。
- 设置：环境变量 `LITELLM_TELEMETRY_{DISABLED,GROUPS,ENDPOINT,DESTINATION,SETTLE_TIMEOUT_SECONDS,RETENTION_DAYS}`，以及 `LiteLLM_Config.telemetry_settings`。环境变量固定的项通过 API 修改时返回 409。
- 路由（`P/telemetry/endpoints.py`）：`POST /telemetry/ui_events`；`GET /telemetry/reports`（admin 或 viewer，keyset 分页，limit ≤ 5000）；`GET/PUT /telemetry/settings`；`GET /telemetry/ui_events/enabled`。

**新设计**
- `infra-telemetry::usage_reports` 实现完全相同的分组、依赖、consent 剥离规则、报告 JSON schema（`schema_version=1`）与 HMAC 规则（secret 存在 `system_settings` 中）。
- 接口为 `/admin/v1/telemetry/*`（UI 事件上报为数据面 `POST /v1/telemetry/ui_events`），能力对等旧 `/telemetry/*`。RBAC 映射：PROXY_ADMIN → `platform_admin`，VIEW_ONLY → `platform_viewer`。
- 表 `telemetry_reports`（id、window_start、window_end、report JSONB、created_at）。保留期清理并入 §8.16 的"导出产物清理"日任务。
- 每个实例各自聚合窗口并写入一行，`report.instance_id` 区分实例（对等：旧系统同样是每 worker 一份）。

---

#### 8.23.13 Lens 与 agent traces

Lens 远程适配是否实现见附录 A.4"Lens 远程适配"一行（待用户决定，§16.1）；agent traces 读取路由依赖 Lens，随之决定。下文是实现时的设计。

**旧系统行为（已核实）**
- Lens 是**外部分析与追踪服务**（存储为 ClickHouse），LiteLLM 只是它的认证反向代理与数据出口：
  - `GET /lens/service`：探测 `{LITELLM_LENS_URL}/internal/status`，超时 2s，要求 `public_contract == 1`；
  - `GET|POST|PUT|PATCH|DELETE /lens`、`/lens/{path}`：转发到 `{LITELLM_LENS_URL}/lens/{path}`（`P/lens/adapter.py:124-207`）。
- 转发规则：
  - 只转发 `content-type`、`x-lens-contract`、`idempotency-key` 三个头；
  - 身份以 30s 有效期的 HS256 JWT 传递（`LENS_GATEWAY_SECRET`，32–512 字节），`identity` claim 中包含 role、user、team、org、token、models、`log_team_ids`；
  - 尾部斜杠返回 307；路径中有 `.` 或 `..` 返回 400；`x-lens-contract` 头重复返回 409；
  - 响应上限 64 MiB，受全局缓冲字节预算约束，预算满时返回 503 与 `Retry-After: 1`。
- 反向调用：Lens 用 `x-lens-internal` 头（HS256 JWT，有效期 ≤ 60s，允许 5s 时钟偏差，purpose 为 analysis 或 signals）调用 LiteLLM，此时强制消息日志私有（`P/lens/internal.py`）。
- Agent traces：
  - **LiteLLM 本地不存储 trace**。`POST /v1/traces`、`/v1/logs` 固定返回 410，提示直接发往 Lens（`P/tracing_endpoints.py:122-130`）；
  - 读取路由 `GET /v1/traces`（默认最近 24h）、`/v1/traces/agents`、`POST /v1/traces/query`、`GET /v1/traces/query/help`、`GET /v1/traces/{trace_id}`、`.../spans/{span_id}`、`.../spans/{span_id}/error` 都转发到 Lens 的 `/internal/read`，带 `operation` 字段（`litellm/tracing/remote.py:131-196`）；
  - 错误映射：400、409 `trace_changed`、413、503 与 Retry-After；未配置时返回 501；
  - 查询语言是 **ClickHouse SQL 方言**，由 Lens 执行，请求体为 `{sql}`，scope 为 `{kind:"all"}` 或 `{kind:"owned", user_id, team_ids}`；语法与校验在 Lens 中，不在本仓库。
  - 出口：`LensExporter` 把每条 spend 记录批量（≤ 4 MiB）POST 到 Lens 的 `/internal/spend`，重试 3 次，失败时丢弃，不影响请求。
  - `POST /claude_code_gateway/v1/{traces,logs,metrics}` 返回 200 且不存储；`POST /api/event_logging/batch` 是无鉴权的空实现，返回 `{"status":"ok"}`。

**新设计**
- Lens 仍是外部服务，不在本重写范围内。网关侧对等实现以下部分：
  - `app::platform::lens`：反向代理，头白名单、JWT claims、路径规范、64 MiB 上限、全局缓冲预算与 503 规则全部对等。`log_team_ids` 由 §6.2 的 RBAC 计算可读 team 集合。`LENS_GATEWAY_SECRET` 与 `LITELLM_LENS_SERVICE_TOKEN` 存放在 secret 后端（§8.13），引导配置只写引用。
  - 反向调用：`x-lens-internal` 作为一种认证方式（§8.1）。principal 为 `platform-system` 下的 `lens` ServiceAccount，scope 限定为 analysis/signals 所需的推理路由，请求强制 `redact_content=true`，费用计入 `platform-system` team。
  - trace 读取路由：路径与转发协议对等，scope 由 §6.2 RBAC 计算（`platform_admin`/`platform_viewer` → all；其他调用者 → owned，即自己的 user_id 加可读 team）。**[设计方决定]** 旧系统中 `/v1/traces/query` 要求配置 master key，但该 secret 从未发送给 Lens（`remote.py:191-195`），属于死参数，新系统不再要求。
  - 出口：`LensExporter` 是一个 §8.19 集成插件，订阅 outbox 中的 `UsageEvent`，按至少一次投递。**[设计方决定]** 失败时依赖 outbox 重试，不像旧系统那样丢弃，因此 Lens 侧须按 `event_id` 去重；契约中写明 `event_id` 唯一。
  - `POST /v1/traces`、`/v1/logs` 返回 410（对等）。`/claude_code_gateway/v1/{traces,logs,metrics}` 返回 200，丢弃请求体（对等），需要 key 鉴权，请求体上限 4 MiB。
  - `POST /api/event_logging/batch` **[设计方决定]**：保持无鉴权与 200 `{"status":"ok"}`（Claude Code 客户端兼容），但请求体上限 1 MiB、按 IP 限流（复用 `authfail` 同类 Redis 计数），且不解析请求体。**实现期回写（P3，计划 D15、E-T25-1、E-T26-3）**：路由在 P3 落地。限流使用独立的计数作用域（不与认证失败计数共用，打满该路由后携带错误 key 的其他请求仍得到 401 而非 429），限额为 `[server] event_logging_per_minute`（默认 600，每分钟每客户端地址，超限 429，计数器不可读时 503，§8.12），请求体总读取时限为 `[server.inbound] event_logging_body_timeout`（默认 5 s，逐字节滴灌得到 408），读完即丢弃，错误按 Anthropic 形态写出。

---

#### 8.23.14 Workflows

**旧系统行为（已核实）**：只是状态存储，**没有执行引擎**（`P/management_endpoints/workflow_management_endpoints.py`）。
- 路由：
  - `POST/GET /v1/workflows/runs`：GET 支持按 `workflow_type` 与 `status` 过滤，limit 默认 50、最大 250；
  - `GET/PATCH /v1/workflows/runs/{id}`：PATCH 可改 status、output、metadata；
  - `POST/GET .../events`（limit ≤ 500）；
  - `POST/GET .../messages`。
- 事件驱动状态变化：`step.started` → running，`step.failed` → failed，`hook.waiting` → paused，`hook.received` → running。`completed` 只能经 PATCH 设置。
- 事件插入与状态更新在同一事务中。序号取 MAX+1，唯一冲突时重试最多 5 次，仍失败返回 409。
- 表 `LiteLLM_WorkflowRun`、`WorkflowEvent`、`WorkflowMessage`，其中 `(run_id, sequence_number)` 唯一。
- RBAC：写操作需 PROXY_ADMIN；非 admin 只能读自己的 run（以 `created_by` = key hash 判定，其他人的返回 404）。

**新设计**
- 表 `workflow_runs`（加 `team_id`、`owner_principal`）、`workflow_events`、`workflow_messages`，结构对等。
- 序号分配：**[设计方决定]** 改为在 run 行上 `SELECT … FOR UPDATE`，然后在 `next_seq` 列上递增，不再用 MAX+1 加冲突重试，消除 409。对外语义（序号单调、无空洞）不变。
- RBAC **[设计方决定]**：
  - 写操作需要 scope `workflows:write`。默认只授予 platform_admin 与 org_admin，可授予 ServiceAccount（外部编排器用它写入）。
  - 读：本人或本 ServiceAccount 的 run；team_admin 可读本 team 的全部 run；platform_viewer 可读全部 run。
  - 归属记录为 principal，不再是 key hash，因此 key 轮换后仍可访问。
- 状态映射、limit、分页语义逐条对等。

---

#### 8.23.15 ROI calculator —— 不适用（参考源已退役）

**结论（P0-R R1-c N1，[设计方决定]，经用户授权）**：不适用。参考源已正式退役集成的 ROI calculator：提交 `eeb192d4a7`（2026-10-05，"chore!: retire the integrated ROI calculator"）是对等基准 `a713ed6bab` 的祖先，它删除了 `P/_lazy_features.py` 中的 `roi_calculator` 惰性特性、`P/proxy_server.py` 中的 `register_scheduled_sync`、UI 页面与导航项，并新增测试断言 `/roi-calculator/*` 与 `POST /lazy/warm/roi_calculator` 在两种惰性模式下均为 404；`litellm/proxy/roi_calculator/README.md` 标题为 "ROI Calculator (retired)"，正文称页面、API、OAuth 回调与定时刷新均不再可用。旧源码中残留的 `roi_calculator_endpoints.py`、`roi_observed_endpoints.py` 两个模块只互相引用，不可达（附录 A.2"源码中定义但未接入 app 的路由"）。

因此新系统**不实现** ROI calculator：不建 `roi_*` 表、不注册"ROI 同步"任务、不新增仅为 ROI 服务的 `github_app`、`github_token`、`gitlab_token` 凭证类型（§8.13 已移除）、不提供 `/admin/v1/roi/*`。对等目标以参考源 `a713ed6bab` 为准；若用户日后需要该能力，按新增能力（非对等）从 git 历史重新设计。

---

#### 8.23.16 Claude Code 插件市场

**旧系统行为（已核实）**
- 路由（`P/anthropic_endpoints/claude_code_endpoints/claude_code_marketplace.py`）：
  - `GET /claude-code/marketplace.json`；
  - `/claude-code/plugins` 的 CRUD，加 `enable`、`disable`。
- **只存元数据**，网关不托管插件文件（`files_json` 恒为 `"{}"`）。
- `manifest_json.source` 取以下形态之一：github（`repo`）、url（`url`）、git-subdir（`url`、`path`）、archive（https `url`、可选 `sha256`）。插件名为 kebab-case。`installationPreference` 要求 archive 来源，自安装偏好要求提供 sha256。
- 可见性：
  - enabled 的插件公开；
  - disabled 的插件只对 admin 可见，或对经 `object_permission.skills` 或 access group 的 `access_skill_names` 授权的 key 可见（key 与 team 的授权都非空时取交集）；
  - `marketplace.json` 默认匿名访问，`?key=` 可附加该 key 被授权的插件；
  - `claude_code_marketplace_auth_required` 开启后，key 必须放在 header 中，否则 401。
- 写操作仅 admin。表 `LiteLLM_ClaudeCodePluginTable`。

**新设计**
- 表 `claude_code_plugins`：`owner_org` 可空，含 `name`、`version`、`description`、`manifest` JSONB、`enabled`。manifest 的校验规则在 domain 中逐条移植。
- 授权：`grants` 增加 `claude_code_plugin_id`；key/team 的 `allowed_plugins` 替代 `object_permission.skills`；access group 可以包含插件。
- `marketplace.json`：
  - 匿名访问时只返回 enabled 的全局插件；
  - 带 key 时（header 或 `?key=`，对等）追加该 key 所属组织的 enabled 私有插件，以及被授权的 disabled 插件；
  - `auth_required` 为平台级与组织级开关，语义对等（401 带 `WWW-Authenticate: Bearer`；DB 不可用时返回 503，在新系统中对应配置快照不可用）。
  - **[设计方决定]** 组织私有插件从不匿名暴露。
- 写操作：全局插件需 platform_admin，私有插件需 org_admin。

---

#### 8.23.17 公共目录端点（model hub、cost map、skill hub 等）

**旧系统行为（已核实）**：全部无鉴权（`P/public_endpoints/public_endpoints.py`；`P/_types.py:732-754` 的 `public_routes`）。

| 路径 | 内容 |
|---|---|
| `/public/model_hub` | `public_model_groups` 的模型组信息，附最新健康检查结果 |
| `/public/v1/model_hub`、`/public/v1/model_hub/{providers\|modes\|features}` | 分页、排序、搜索、过滤的列表（page size 默认 50，最大 100），错误为 RFC7807 格式 |
| `/public/model_hub/info` | 文档标题、版本、`public_model_groups_links` |
| `/public/agent_hub`、`/public/mcp_hub` | 公开的 agent 与 MCP server |
| `/public/skill_hub` | enabled 的 Claude Code 插件；`auth_required` 时返回空 |
| `/public/providers`、`/public/providers/fields` | provider 枚举；内置的 `provider_create_fields.json` |
| `/public/endpoints` | 内置的端点支持矩阵 |
| `/public/agents/fields` | 内置的 `agent_create_fields.json` |
| `/public/litellm_model_cost_map[?catalog_only=true]` | 当前价格表 |
| `/public/litellm_blog_posts` | 文档 RSS，缓存 1h，失败回退内置数据 |
| `/public/autorouter_presets` | 远程 URL（超时 5s，每进程拉取一次），失败回退内置数据 |
| `/public/complexity_router/scorer_defaults`、`/fuse_presets` | complexity router 的默认值与 Fuse 预设 |

**新设计**
- 路径全部对等，无鉴权，按 IP 限流，响应带 `Cache-Control`。
- 公开范围 **[设计方决定]**：只有全局资源能被公开。全局 ModelGroup、agent 各增加 `public: bool` 列，MCP server 使用 `public_listing`（§8.10.4）（替代 `public_model_groups`、`public_agent_groups` 等配置项），由 platform_admin 设置。组织私有资源永远不出现在公共目录中。
- cost map 返回当前 active 的 `catalog_versions` 内容，以及全局价格覆盖。`catalog_only=true` 时只返回目录本身。组织私有的价格覆盖不公开。
- 健康状态来自 §8.3 的共享健康态（Redis `hs:`）与最近一次探活结果，不新增表。
- 内置 JSON（providers fields、endpoints、agents fields、blog posts、autorouter presets、fuse presets）以 `include_str!` 编译进二进制，与 §8.8 价格目录的 last-good 机制一致。远程 URL（RSS、presets）的拉取经 `UrlPolicy`，在实例内缓存，离线模式只用内置数据（对等）。

---

#### 8.23.18 Fallback 管理端点

**旧系统行为（已核实）**（`P/management_endpoints/fallback_management_endpoints.py`）
- `POST /fallback`，body 为 `{model, fallback_models[], fallback_type: general|context_window|content_policy}`。
  - model 与全部 fallback 目标必须是已知的模型名，且不能把自己设为 fallback；
  - 规则写入 `LiteLLM_Config.router_settings`，并即时应用到 router；
  - 需要 `STORE_MODEL_IN_DB`，否则返回 400。
- `GET/DELETE /fallback/{model}?fallback_type=`。
- RBAC：不在任何非 admin 列表中，实际只有 admin 可调用。

**新设计**
- 本质是 §6.3 `RoutingPolicy` 中的 fallback 链。新系统的规范接口为 `PUT /admin/v1/model-groups/{id}/fallbacks`，body 为 `{general: [group_id], context_window: [...], content_policy: [...]}`。
- 管理 API 接受模型组名字时，按调用者所在组织的解析规则（§6.3）转换为 `model_group_id`。
- 校验：
  - 不能自引用；不能成环（domain 检查整张 fallback 图）；
  - 目标必须对该组的 owner 可用：全局组只能指向全局组；组织私有组可以指向本组织私有组，或已授权给本组织的全局组。
- RBAC：全局组需 platform_admin，私有组需 org_admin。
- 写入递增 `config_revision`，即时生效。旧系统"配置文件所有的键只能改 router、不写 DB"的情形，在新系统中对应 seed 管理的组，返回 409。

---

#### 8.23.19 Anthropic beta header 目录的热重载与定时刷新

**旧系统行为（已核实）**
- `litellm/anthropic_beta_headers_manager.py` 维护一份"Anthropic beta 头 → 各 provider（bedrock、vertex、azure 等）的映射或剥离规则"配置。
  - 来源是远程 URL（`litellm.anthropic_beta_headers_url`），完整性校验失败或拉取失败时回退内置的 `litellm/anthropic_beta_headers_config.json`；
  - 离线模式或 `LITELLM_LOCAL_ANTHROPIC_BETA_HEADERS=true` 时只用本地文件。
  - 适配器按该配置决定 beta 头放在 header 中还是 body 中，或被剥离。
- 路由：
  - `POST /reload/anthropic_beta_headers`：本 pod 立即重载，并写入 `LiteLLM_Config.anthropic_beta_headers_reload_config.force_reload=true` 让其他 pod 跟随；
  - `POST/DELETE /schedule/anthropic_beta_headers_reload?hours=N`；
  - `GET .../status`：返回 `{scheduled, interval_hours, last_run, next_run}`，按本 pod 内存中的时间计算。
- 实际执行搭在 `add_deployment` 任务上（每 30s，`P/proxy_server.py:9210-9307`），因此**只在 `store_model_in_db=true` 时生效**。

**新设计**
- 把 beta 头映射视为价格目录之外的第二类**版本化目录文档**：表 `catalog_versions` 增加 `doc_kind` 列（`model_prices` 或 `anthropic_beta_headers`）。激活、回退、last-good 与完整性校验沿用 §8.8 的机制。适配器从配置快照中读取当前版本。
- §8.16 新增任务"beta 头目录刷新"：按 `interval_hours` 拉取远程 URL，内容 hash 有变化且通过校验才激活新版本，未配置时不运行。
- API：
  - `POST /admin/v1/catalogs/anthropic-beta-headers/reload`：立即拉取并激活。激活经 `config_revision` 传播到所有实例，不再依赖 `force_reload` 轮询。
  - `PUT/DELETE /admin/v1/catalogs/anthropic-beta-headers/schedule`。
  - `GET .../schedule/status`：`last_run` 与 `next_run` 来自 `job_runs`，是全局一致的值，而不是单个 pod 内存中的值。
  - RBAC：platform_admin；status 允许 platform_viewer。
- 与 `store_model_in_db` 无关，总是可用（新系统没有该开关）。

---

#### 8.23.20 Subscription accounts

**旧系统行为（已核实）**（前缀 `/subscription_accounts`，`P/management_endpoints/subscription_accounts.py`）
- 含义：某些 provider 账户按固定订阅费计费，当前只有 `chatgpt`（`litellm/constants.py:907`）。运营方录入月费，Usage 页面把它与按量 spend 并列展示。
- 路由：
  - `GET /usage?start_date&end_date`：按 `(provider, account_id)` 关联 deployment，计算 `fixed_cost = 计费周期数 × monthly_fee`；
  - `POST /new`、`POST /update`（只更新请求中出现的字段）、`POST /delete`（删除费用行，请求仍标记为订阅覆盖）。写操作需 PROXY_ADMIN，usage 需 admin 或 viewer。
- 表 `LiteLLM_SubscriptionAccountTable`，`(custom_llm_provider, account_id)` 唯一。

**新设计**
- 表 `subscription_accounts`：`owner_org` 可空，含 `provider`、`account_id`、`label`、`monthly_fee Decimal`、`currency`、`billing_period_start`。
- deployment 增加 `subscription_account_id NULL`（替代旧系统按 deployment 解析账户 id）。
- 请求计费：订阅覆盖的 deployment 照常结算（`settlement_basis` 按 §8.7.1 的证据规则），operation 的 `charge_policy = MeteredOnly`（原因 `subscription_covered`，§8.18.1）：金额按目录计算写入 UsageEvent 与 rollup 的 `metered_only_cost`，不计入预算账户与计费 spend。**[设计方决定]** 这样预算不会被订阅覆盖的请求消耗，与旧系统"展示固定费用、请求标记为订阅覆盖"的语义一致。
- `fixed_cost` 由查询时计算，不写账本。
- 路由：`/admin/v1/subscription-accounts` 的 CRUD 加 `/usage`。RBAC：全局账户需 platform_admin，组织私有账户需 org_admin。

---

#### 8.23.21 UI 插件系统

**旧系统行为（已核实，P0-R R1-c）**（`P/plugin_routes.py`）
- 配置：`general_settings.plugins: [{name, url, display_name, plugin_key}]`，只在内存中（`_plugin_registry`，:132），没有表；每次加载配置整体替换，不是合并（:194-204）。
- `GET /api/plugins`：任何已认证调用者可用；返回 `[{name, display_name（缺省为 name）, url}]`，不返回 `plugin_key`。
- `GET /api/plugins/auth-token?plugin_name=`（缺省 `litellm-platform-plugin`）：任何已认证调用者可用。`LITELLM_SALT_KEY` 未配置返回 503，插件未注册返回 404。签发 30s 有效的 Fernet 身份声明 `{plugin, user_id, user_role, exp}`（空值写空串），密钥为 `HMAC-SHA256(LITELLM_SALT_KEY, plugin_name)`；响应 `{"session_claim": …}`。网关内没有校验调用点，校验在插件侧用自己的派生密钥完成（Fernet ttl 30s、`plugin` 必须等于自己的名字、`exp` 未过期）。
- `ANY /plugin-proxy/{plugin}/{path}`（GET/POST/PUT/DELETE/PATCH/OPTIONS/HEAD）：先检查角色，只允许 `proxy_admin`（`proxy_admin_viewer` 也返回 403，:281-285），再查插件（未注册 404）。
  - 目标为 `url.rstrip('/') + '/' + path`，原样追加查询串；
  - 请求头剥离：host、connection、transfer-encoding、te、trailers、upgrade、cookie，全部 LiteLLM 凭证头（authorization、api-key、x-api-key、x-goog-api-key、ocp-apim-subscription-key、x-litellm-api-key）与配置的自定义 key 头；`x-mcp-auth`、`x-mcp-servers`、`x-mcp-access-groups` 旧系统不剥离；
  - 注入：`plugin_key` 非空时加 `Authorization: Bearer <plugin_key>`；`x-litellm-user-id`、`x-litellm-user-role` 非空时加；
  - 不跟随重定向；任何连接或传输异常返回 502，响应体带插件 URL；
  - 响应剥离 `content-encoding`、`transfer-encoding`、`content-length`、`set-cookie`，最后强制 `content-security-policy: sandbox` 与 `x-content-type-options: nosniff`（覆盖插件自带的同名头）。
- console 嵌入（`ui/litellm-dashboard/src/app/(dashboard)/layout.tsx:46-117`）：`<iframe src="{url}/">`，没有 `sandbox` 属性，仅 `allow="clipboard-write"`；切换插件时调 `auth-token` 取声明，经 `postMessage({type:"litellm-auth", session_claim}, <插件 URL>)` 投递，只对当前插件发送，iframe `load` 时重发。

**新设计**
- 表 `ui_plugins`：`id`、`name`、`display_name`、`url`、`credential_id`（plugin_key）、`enabled`。**[设计方决定]** 只允许全局插件，由 platform_admin 管理。`GET /api/plugins` 与 `auth-token` 对任何已登录主体开放（对等）。
- 三条路由路径对等。auth-token 密钥改为 KEK 派生的专用子密钥，格式改为 AEAD token，字段与 30s 有效期对等。**[设计方决定]** 旧 Fernet 格式不兼容，插件侧须改调新增的 `POST /api/plugins/verify-token`（插件以 plugin_key 鉴权）。该不兼容点记入附录 A。
- 反向代理：只允许 `platform_admin`（`platform_viewer` 拒绝），角色检查先于插件查找；头处理与响应改写按上述旧行为逐条对等。**[设计方决定]** 在旧集合之外额外剥离 `x-mcp-auth`、`x-mcp-servers`、`x-mcp-access-groups`；502 响应体不回显插件 URL，记审计日志。
- 出站经 `UrlPolicy`（插件 URL 指向内网时由 platform_admin 显式放行）。
- console 嵌入：插件以 iframe 嵌入，`src` 为插件 URL 根；每个插件单独调用 `GET /api/plugins/auth-token?plugin_name=` 获取声明，切换后重取；声明经 `postMessage({type:"litellm-auth", session_claim}, <插件 origin>)` 投递，`targetOrigin` 必须是该插件 URL 的 origin，只对当前挂载的插件发送，iframe `load` 时重发。**[设计方决定]** 旧 iframe 没有 `sandbox` 属性；新 console 加 `sandbox="allow-scripts allow-same-origin allow-forms allow-popups"` 与 `allow="clipboard-write"`，`ui_plugins.url` 的 origin 与 console origin 相同时拒绝保存（同源时 sandbox 失效）。

---

#### 8.23.22 Compliance

**旧系统行为（已核实，P0-R R1-c）**：`POST /compliance/eu-ai-act`、`POST /compliance/gdpr`（`P/management_endpoints/compliance_endpoints.py:26-81`），无状态，不访问 DB，任何已认证 key（含内部用户与 viewer）可调用（`compliance_check_routes`，`P/_types.py:784-787`）。规则在 `P/compliance_checks.py`。
- 输入 `{request_id（必填）, user_id?, model?, timestamp?, guardrail_information?: [spend log 的 guardrail 记录]}`，输出 `{compliant, regulation: "EU AI Act" | "GDPR", checks[{check_name, article, passed, detail}]}`；`compliant` 为全部 `passed` 的与。
- 预处理：丢弃 `guardrail_status == "not_run"` 的记录，余下为"已运行 guardrail"。
- 模式判据 `ran_in_pre_call(guardrail_mode)`：缺省按 pre_call；字符串须等于 `pre_call`；列表须非空且全部为 `pre_call`；`{default, tags}` 须 `default` 存在，且 `default` 与全部 tag 分支都只运行于 `pre_call`；其他类型为假（保守：不能保证已运行就不计）。
- 状态判据：介入 = 状态 ∈ {`guardrail_intervened`, `failed`, `blocked`}（后两者不在日志枚举 `success|guardrail_flagged|guardrail_intervened|guardrail_failed_to_respond|not_run` 中，`litellm/types/utils.py:3553-3555`，永不命中，golden 测试须保留）；通过 = 列表非空且全部为 `success`；`guardrail_flagged` 与 `guardrail_failed_to_respond` 既不是介入也不是通过。
- EU AI Act，按序三条：
  1. Art. 9 "Guardrails applied"：已运行 guardrail 数 > 0。detail `"{n} guardrail(s) applied"` / `"No guardrails applied"`。
  2. Art. 5 "Content screened before LLM"：pre_call guardrail 数 > 0。detail `"{n} pre-call guardrail(s) screened content"` / `"No pre-call screening applied"`。
  3. Art. 12 "Audit record complete"：`user_id`、`model`、`timestamp` 均非空且已运行 guardrail 数 > 0。失败 detail `"Missing: "` 加缺失项（顺序 `user_id`、`model`、`timestamp`、`guardrail_results`，逗号加空格）；通过 `"All required audit fields present"`。
- GDPR，按序三条：
  1. Art. 32 "Data protection applied"：pre_call guardrail 数 > 0。detail `"{n} pre-call guardrail(s) protect data"` / `"No pre-call data protection applied"`。
  2. Art. 5(1)(c) "Sensitive data protected"：pre_call 子集上"有介入 或 全部通过"。detail：有介入 `"Guardrail intervened to protect sensitive data"`；否则全部通过 `"No sensitive data detected"`；否则 `"No pre-call guardrails to protect sensitive data"`。
  3. Art. 30 "Audit record complete"：判据与 detail 同 Art. 12，`article` 为 `"Art. 30"`。

**新设计**
- `domain::compliance` 纯函数，规则逐条移植（含死状态与保守模式判据），golden 输入取自旧系统 spend log 的真实 `guardrail_information` 样本。路径对等，任何持 key 的调用者可调用（对等 `compliance_check_routes`）。
- **[设计方决定]** 新增 `GET /admin/v1/compliance/{regulation}?request_id=`：从 `spend_events` 与 guardrail 记录重建 `guardrail_information`（状态词汇映射到上述枚举，模式字段保持"配置的模式"语义），调用同一纯函数，RBAC 同 spend 明细。这是能力增强，不影响对等。

---

#### 8.23.23 Onboarding（邀请链接领取）

**旧系统行为（已核实）**
- `GET /onboarding/get_token?invite_link=`（`P/proxy_server.py:18974`，无鉴权）：
  - 校验 `LiteLLM_InvitationLink` 存在、未过期、未被接受；
  - 签发 15 分钟有效、以 master key 签名的 HS256 onboarding JWT；
  - 返回 `login_url`，形如 `/ui/onboarding?token=…`。
- `POST /onboarding/claim_token`（:19176），body 为 `{invitation_link, user_id, password}`：
  - 校验密码策略与泄露密码检查；
  - 同一事务内把邀请标为已接受（乐观条件 `is_accepted=false`）并设置密码；
  - 吊销该用户全部 UI 会话 key，签发新的 UI 会话；签发失败则回滚。

**新设计**
- 表 `invitations`（**实现期回写，E-T27-2、E-T27-3**）：`id`、`org_id`、`team_id NULL`、`email`（NOT NULL，规范化小写）、`role`、`token_sha256`（链接 token 的 SHA-256，只存哈希）、`expires_at`（默认 7 天）、`accepted_at`、`revoked_at`、`created_by`、`created_at`。**没有 `user_id`**：邀请不预建用户（原设计的 `user_id` 列已删除）。
- 管理 API：`POST /admin/v1/invitations`。权限：org_admin 邀请进本组织；platform_admin 可邀请进任意组织；被邀请角色不得高于邀请者。**邀请链接永不返回给邀请者**（E-T27-3）：否则邀请者可 `get_token` 加 `claim` 为任意邮箱创建由自己设置密码的账户，并借 `AccountExists` 探测邮箱。邀请创建后链接只经 `ports::InvitationDelivery::deliver(email, link)` 发往被邀请的规范化邮箱，响应只含邀请 id、org/team、角色、邮箱与 `expires_at`；投递失败则整个邀请失败并回滚邀请行（fail closed，不留不可达邀请）。生产实现随 P8 邮件通道与 Task 31 接线，在其落地前 server 不得暴露邀请创建路由。邀请与撤销只作废邀请行，响应形状对所有邮箱一致，不泄露邮箱是否已有账户。
- `GET /onboarding/get_token` 与 `POST /onboarding/claim_token` 路径对等：
  - onboarding token 改为 AEAD 短期令牌（AES-256-GCM），15 分钟有效，使用 KEK 派生子密钥（经 `KeyRing::derive_subkey` 的 `SubkeyPurpose::Onboarding`，不另写一套派生），不再用 master key 签名；令牌所指的邀请、组织与团队在 claim 时再次对照数据库复核（组织或团队已被软删则拒绝），用其他用途的子密钥封装的同内容令牌被拒；对持有畸形、外来、被篡改或不匹配令牌的人，一律回答 `InvalidToken`，不泄露用户或邀请是否存在；
  - claim 在一个事务内创建新用户、写入成员关系并把邀请标为已接受（条件更新，一枚令牌只能用一次，并发 claim 只有一次成功）；邮箱已有账户（含 `users_email_live` 唯一性冲突与并发 claim）返回 `AccountExists`；席位超限返回 `LicenseLimit`，不留 user 行，邀请保持 pending；claim 创建的用户 `email_verified` 保持 false，下游不得把它当作已验证邮箱或域名所有者；claim 不重检邀请创建者当前的权限（设计接受）；密码哈希为 argon2，密码策略与泄露检查对等（§8.21 登录安全）；
  - 吊销该用户全部 UI 会话：删除 Redis session（§8.1），然后建立新的会话 cookie。
  - **[设计方决定]** 新系统的 UI 会话是服务端 session，不是 virtual key，所以不再签发 UI key（对应旧任务 `cleanup_expired_keys` 不适用，见定时任务映射）。
- **公共路由（实现期回写，P6 Task 28，E-T28-1）**：`get_token` 与 `claim_token` 没有鉴权，因此按来源节流：持有失效令牌的请求（`InvalidToken`、`Expired`、`AlreadyAccepted`、`Revoked`）按来源计入失败，达到配置的 `login_throttle`（§8.21.10，与密码登录同一策略）后返回 429 与 `Retry-After`，计数存储不可用时 fail closed（503）。其余失败（账户已存在、席位超限、密码被拒等）不计入。`get_token` 的 `invite_link` 是邀请的链接 token；`claim_token` 的 `invitation_link` 字段沿用旧名，实际装的是 `get_token` 返回的 onboarding token；旧字段 `user_id` 被接受并忽略（邀请不预建用户）。claim 成功后的会话 cookie 与本地登录相同（§8.21.10），`LicenseLimit` 映射为 403 `license_limit_exceeded`。请求体上限 16 KiB，且必须是 `application/json`。
- **邀请创建路由与邀请的每 actor 限流（实现期回写，P6 Task 29、31，E-T31-1(4)；限流未完成）**：`invitations` 资源已在 Task 29 落地列表、更新与撤销，生产装配（Task 31）使用 `InvitationCreation::Withheld`，`POST /admin/v1/invitations` 没有处理器（405），生产 `InvitationDelivery` 为 fail closed 的 `WithheldDelivery`，在 P8 邮件通道就绪前不暴露创建路由；创建与撤销都带审计条目（Task 27，`app::identity::onboarding`）。邀请创建的每 actor 限流**未交付**：没有可达的创建路径，落点为 P8，放在 `Onboarding::invite` 用例内（两种传输共用），P8 把路由改为 `Mounted` 时必须同时落地限流与对应用例。
- **已登录账户接受邀请（未交付，落点 P8）**：当前接受邀请的路径只有 `claim`（新建本地账户）与 SSO 登录时的邀请匹配（§8.21.4）。已登录且邮箱已验证的账户接受邀请需要在 `claim` 之外另加已登录入口，它与邮件通道同一时刻才有可达路径（没有邮件就没有邀请链接），随 P8 落地，在此之前这是已知限制。
- 邀请的 claim 只适用于本地密码用户。要求 SSO 的组织，claim 被 `PolicyRequiresSso` 拒绝，邀请保持 pending 直到过期；这类邀请由被邀请人经 SSO 登录消费（§8.21.4 的邀请匹配规则）。邀请邮箱仅支持 ASCII，不支持国际化邮箱，plus-address 不做规范化。

---

#### 8.23.24 Moyai

是否实现见附录 A.4"Moyai quick-connect"一行（待用户决定，§16.1）；下文是实现时的设计。

**旧系统行为（已核实）**
- Moyai 是一个外部的聊天/agent 产品部署，UI 导航项链接到它（`ui_settings.moyai_url`）。`moyai_endpoints.py` 实现了"快速连接"握手，用来给 Moyai 签发一个 virtual key：
  - `POST /moyai/connect/start`（仅 admin）：生成 HMAC-SHA256 签名的 code（密钥为 `sha256(master_key)`，payload 为 `{moyai_origin, user_id, exp:+600s, nonce}`），返回 `connect_url = {moyai_url}/connect/litellm?gateway_url=…&code=…&return_to=…`。
  - `POST /moyai/connect/exchange`（无鉴权）：校验签名、过期时间与 origin；以插入 `LiteLLM_Config` 行 `moyai_connect_nonce:<nonce>` 的方式保证 nonce 只用一次；签发 key（alias `moyai-<host>`，`allowed_routes` 为 openai_routes、anthropic_routes、`/model/info`）；保存 `moyai_url`。

**新设计**
- 作为通用的"外部应用快速连接"能力实现。表 `connected_apps`：`id`、`kind=moyai`、`origin`、`org_id`、`team_id`、`service_account_id`、`created_by`。
- start：
  - 由 org_admin 或 platform_admin 发起，指定该应用使用的 team；
  - code 改为 AEAD token（KEK 派生子密钥），10 分钟有效，payload 对等；
  - `moyai_origin` 必须是 https，并经 `UrlPolicy` 校验。
- exchange：
  - 校验规则对等；nonce 单次使用通过 `connected_app_nonces` 表的主键冲突实现；
  - 签发 key 时，**[设计方决定]** 不再签发游离 key（§6.1 要求 key 必须属于 team），而是在指定 team 下创建 ServiceAccount 并签发其 key，scopes 为 `inference` 加 `models:read`（对等旧的 `allowed_routes`）；
  - 明文只在本次响应中返回（§8.11）。
- UI 设置中的 `moyai_url` 进入 `ui_settings`（§8.25）。

---

#### 8.23.25 未分类分组中其余条目的归属（逐条确认，P0-R R1-c 复核）

| 旧路径（来源） | 实际行为（已核实） | 新归属 |
|---|---|---|
| `GET /adaptive_router/state`（`P/proxy_server.py:21672`） | adaptive router 的 bandit 后验快照，需要 admin view | §8.24.4 |
| `/auto_router/*`（`auto_router_endpoints.py`） | 可用性与授权额度、benchmarks、shadow eval，以及 validate、test_routing、session | §8.24 |
| `/public/autorouter_presets`、`/public/complexity_router/*` | 见 8.23.17 | 8.23.17 + §8.24 |
| `POST /api/event_logging/batch` | 无鉴权的空实现，供 Claude Code 客户端使用 | 8.23.13 |
| `GET /api/plugins`、`/plugin-proxy/...` | UI 插件 | 8.23.21 |
| `/apps`、`/identities`、`/report`、`/repositories`、`/sync` | 前缀为 `/roi-calculator/observed` | 不适用（ROI calculator 已于参考源退役，§8.23.15） |
| `GET /callbacks/list`（还有 `/callbacks/configs`） | 列出当前生效的 callback 与 callback 配置 schema（admin viewer） | `GET /admin/v1/integration-kinds`（§8.22.6，manifest 生成的驱动清单与配置 schema） |
| `/claude-code/*` | 插件市场 | 8.23.16 |
| `/compliance/*` | 无状态校验 | 8.23.22 |
| `/decisions`、`/extraction`、`/systemone` | 推理端点族 | 8.23.3 |
| `POST /delete`、`POST /flushall`、`GET /ping`、`GET /redis/info`（实际前缀为 `/cache`） | 缓存 ping 与测试写入、按 key 删除（仅 Redis）、Redis `INFO` 与 `CLIENT LIST`、`FLUSHALL` | `/admin/v1/cache/{ping,keys:delete,info,flush}`，需 platform_admin，info 允许 platform_viewer。**[设计方决定]** flush 不执行 Redis `FLUSHALL`，改为作废 L2 缓存 namespace：L2 缓存与限流、会话、亲和等数据共用 Redis，`FLUSHALL` 会清掉限流与会话，属于破坏性操作。按 key 删除只作用于 `cache:` 前缀 |
| `/fallback*` | fallback 规则管理 | 8.23.18 |
| `GET /get_favicon`、`/get_image`、`/get_logo_url` | UI 品牌资源（URL 时重定向，本地文件时校验后返回，否则返回内置图片） | §8.25 `ui_settings` 的 logo、favicon：URL 或上传的 blob（`blobs` 表），无鉴权读取，路径对等；本地路径改为上传，**[设计方决定]** 网关不读取宿主文件系统 |
| `POST /lazy/warm/{name}` | Python 的懒加载路由预热，并返回该特性的局部 OpenAPI | **不适用**：Rust 二进制没有懒加载，所有路由在启动时注册，OpenAPI 由 utoipa 完整生成，不提供该路由 |
| `POST /log-event`（ENT `example_logging_api.py`） | 企业版示例日志接收端 | **不适用**：示例代码，不是产品能力；webhook 集成（§8.19）覆盖该用途 |
| `/moyai/connect/*` | 外部应用快速连接 | 8.23.24 |
| `/new`、`/update`（还有 `/delete`、`/usage`，前缀 `/subscription_accounts`） | 订阅账户 | 8.23.20 |
| `/onboarding/*` | 邀请领取 | 8.23.23 |
| `/public/*` | 公共目录 | 8.23.17 |
| `/reload/anthropic_beta_headers`、`/schedule/anthropic_beta_headers_reload*` | beta 头目录 | 8.23.19 |
| `GET /robots.txt`（ENT） | 返回禁止爬取 | `api-http::ops` 中的静态路由 `User-agent: *\nDisallow: /`，按行为实现 |
| `/roi-calculator/*` | ROI | 不适用（已于参考源退役，§8.23.15） |
| `GET /service`、`/{path:path}`、`lens_request`（`P/lens/adapter.py`） | 实际路径为 `/lens/service`、`/lens/{path}` | 8.23.13 |
| `GET /telemetry/reports` | 遥测报告 | 8.23.12 |
| `/v1/traces*` | Lens 查询代理与 410 | 8.23.13 |
| `GET /utils/supported_openai_params` | 解析模型别名，返回支持的 OpenAI 参数 | `api-http::utils`：由适配器能力矩阵（§7.3）生成，按调用者可见的模型解析 |
| `POST /utils/token_counter[?call_endpoint=true]` | 本地计数；`call_endpoint=true` 时调用 provider 的计数 API；不计费 | 同上，本地计数使用适配器的 tokenizer。provider 计数调用与 `/v1/messages/count_tokens` 规则一致（只计入 rpm，不创建 operation，§8.2） |
| `POST /utils/transform_request` | 返回发往 provider 的原始请求（URL、头、body），不实际发送；不计费 | 同上，由适配器的 `build_request` 生成。**[设计方决定]** 头中的凭证值一律遮蔽为 `***`（旧系统在 `return_raw_request` 中同样做了遮蔽，这里固化为契约） |
| `/v1/workflows/*` | 状态存储 | 8.23.14 |
| `<dynamic>`（`P/proxy_server.py:21957`） | `BASE_MCP_ROUTE="/mcp"` 的裸路径聚合 MCP streamable HTTP 端点（避免 307） | §8.10：axum 路由同时注册 `/mcp` 与 `/mcp/`，不重定向。`/mcp/proxy`、`/mcp`、`/toolset/{name}/mcp`、`/{mcp_server_name}/mcp` 四条 `@app.api_route`（`P/proxy_server.py:21932,21957,21982,22116`）都在 `attach_lazy_features` 之后注册，优先于所有惰性特性路由；axum 中字面量优先、`/{server}/mcp` 通配在后 |
| `<dynamic>`（运行时注册的透传端点） | 配置或 DB 定义的 pass-through | §8.18 passthrough：在配置快照中由一个 catch-all 分发器匹配，不在运行时修改路由表 |
| `<dynamic>`（ENT `liteadmin.py`） | LiteAdmin：独立 worker（Slack Socket Mode 的管理员聊天 agent，来源仓库 `litellm-admin-agent`，`Dockerfile:121-129`、`docker-compose.liteadmin.yml`）与网关之间的 Slack 账号绑定页面 `/liteadmin/slack/connect/{token}`（路径见 `backend/routes/allowlist.py:25`） | **不移植**（P0-R R2-1，**[设计方决定]**）：不新增 `connected_apps` 类型，不新增 FeatureId；外部 agent 如需接入，使用 `admin_mcp` 或 `/admin/v1/*`，由其自身授权判定（§8.17.4 表 B）。liteadmin 与 `admin_mcp`（包 `litellm-admin-mcp`，`/admin/mcp`）是两个独立的东西；console 内置 Aria 助手另见 §8.25.2 |

---

#### 8.23.26 管理 API 资源（平台功能与智能路由）

所有资源遵循 §8.11 的约定：游标分页、`If-Match`、`Idempotency-Key`、审计。"对应旧路径"一列只用于附录 A.2 的对等核对，新系统不提供旧管理路径；标"同路径"的是数据面或公开端点，路径由本设计选定。表定义见 §9。

| 资源 | 操作 | RBAC（全局 / 组织私有） | 对应旧路径 |
|---|---|---|---|
| `prompts`、`prompts/{id}/versions`、`prompts/test`、`prompts/convert-dotprompt` | CRUD、PUT 追加版本、PATCH 原地修改、测试 | platform_admin / org_admin 写；成员读 | `/prompts*`、`/utils/dotprompt_json_converter` |
| `policies`（含 versions、status、compare、resolved-guardrails、test-pipeline、resolve）、`policy-attachments`（含 estimate-impact）、`policy-templates`（含 enrich、suggest、test） | CRUD 与状态迁移 | platform_admin / org_admin；attachments 列表允许 platform_viewer | `/policies*`、`/policy/*`、`/utils/test_policies_and_guardrails` |
| `skills`（数据面 `/v1/skills`） | CRUD、搜索、archive | 按归属作用域（8.23.4） | `/v1/skills*`、`/.well-known/*skills*` |
| `memories`（数据面 `/v1/memory`） | CRUD | 8.23.5 | 同路径 |
| `sandbox-profiles`、`sandbox-tools` | CRUD | platform_admin / org_admin（只能收紧） | 无（旧为配置） |
| `harness`（数据面 `/v1/harness/*`） | 会话、turn、审批 | key 加 `allowed_harnesses` | 无（旧为 SDK） |
| `agents`（含 identity、kill-switch、make-public、discover）、`verified-subjects` | CRUD 与动作 | platform_admin / org_admin；make-public 只允许 platform_admin | `/v1/agents*`、`/v1/a2a/discover`、`/agent/daily/activity` |
| `search-tools`（含 test-connection、providers） | CRUD | platform_admin / org_admin；列表允许成员（对等） | `/search_tools/*` |
| `telemetry/settings`、`telemetry/reports`（附录 A.4 待定项） | 读写 | platform_admin；读允许 platform_viewer | `/telemetry/*` |
| `workflows/runs`（含 events、messages） | CRUD | `workflows:write` scope；读见 8.23.14 | `/v1/workflows/*` |
| `claude-code-plugins` | CRUD、enable、disable | platform_admin / org_admin | `/claude-code/*` |
| `model-groups/{id}/fallbacks` | GET/PUT/DELETE | platform_admin / org_admin | `/fallback*` |
| `catalogs/anthropic-beta-headers/{reload,schedule,schedule/status}` | 动作 | platform_admin；status 允许 platform_viewer | `/reload/anthropic_beta_headers`、`/schedule/anthropic_beta_headers_reload*` |
| `subscription-accounts`（含 usage） | CRUD | platform_admin / org_admin；usage 允许 viewer | `/subscription_accounts/*` |
| `ui-plugins`；数据面 `/api/plugins*`、`/plugin-proxy/*` | CRUD 与代理 | platform_admin | 同路径 |
| `compliance/{regulation}` | 检查 | spend 明细的 RBAC | `/compliance/*`（无状态，任何 key） |
| `invitations` | 创建、吊销 | org_admin / platform_admin | `/onboarding/*`（领取流程） |
| `connected-apps`（含 moyai start、exchange；附录 A.4 待定项） | 动作 | org_admin / platform_admin；exchange 无鉴权（凭 code） | `/moyai/connect/*` |
| `router-profiles`（含 validate、test-routing、session、adaptive-state、benchmarks、availability） | CRUD 与动作 | platform_admin / org_admin；读允许 viewer | `/auto_router/*`、`/adaptive_router/state` |
| `shadow-evals` | start、list、get、stop | platform_admin / org_admin | `/auto_router/shadow_eval*` |
| `provider-budgets` | CRUD | platform_admin / org_admin | 旧为配置 `provider_budget_config` |
| `deployments/{id}/k8s-pods` | GET | platform_admin、platform_viewer | `/model/{id}/kubernetes_pods` |
| `cache/{ping,keys:delete,info,flush}` | 动作 | platform_admin；info 允许 platform_viewer | `/cache/*` |
| `integration-kinds`（§8.22.6） | 读 | 已登录 | `/callbacks/list`、`/callbacks/configs` |
| 公共目录 `/public/*` | 读 | 无鉴权，按 IP 限流 | 同路径 |
| lens 代理 `/lens/*`、trace 读取 `/v1/traces*`（附录 A.4 待定项） | 代理 | 8.23.13 | 同路径 |
| 数据面工具端点 `/v1/utils/*`（附录 A.4.1） | 读与计算 | 任何 key（只对可见模型生效；`transform_request` 需 `Capability(transform_debug)`） | `/utils/{supported_openai_params,token_counter,transform_request}` |

**不适用（附录 A 记为"不适用，附理由"）**：`POST /lazy/warm/{name}`（没有懒加载，返回 410）、`POST /log-event`（企业示例）、`cleanup_expired_keys`、`update_spend`、`update_daily_tag_spend`、`reset_budget`、`add_deployment`、`reload_search_tools_from_db`、`monitor_spend_logs_queue`。

### 8.24 智能路由

#### 8.24.1 在候选选择中的位置与通用契约

**旧系统（已核实）**
- 智能路由器本身是一个 deployment，其 `litellm_params.model` 以 `auto_router/` 开头。`classify_strategy_router_model`（`litellm/router_strategy/auto_router/auto_router_model_naming.py:69-86`）按余下部分的前缀区分类型：`complexity_router`、`adaptive_router`、`quality_router`，其他均为 semantic。
- 每类有自己的 litellm_params 字段（:45-68）。依赖关系图 `strategy_router_dependencies`（:115-191）为每个依赖模型标注角色：tier、default、classifier、embedding、evaluation、compactor。
- 分发入口为 `Router._core_async_pre_routing_hook`（`litellm/router.py:16496-16707`），步骤如下：
  1. 别名解析；
  2. routing plugins；
  3. 选择 strategy（考虑 tag）；
  4. 构造 provenance；
  5. 准备 compaction；
  6. `authorize_strategy_inference`；
  7. 可选的路由用消息压缩；
  8. 调用 `async_pre_routing_hook`，返回 `{model, messages, routing_decision, litellm_params(每 tier 的覆盖参数), session_affinity_ttl_seconds}`；
  9. 把 routing decision 写入 metadata；
  10. 把路由器 deployment 自身的 litellm_params **只补缺地**合并进请求（排除价格字段与 tier 覆盖字段）。
- 返回的 `model` 再走普通的 deployment 选择。

**新设计**
- **路由器是一种 ModelGroup**：`model_groups.kind` 取 `standard` 或 `smart_router`。`kind=smart_router` 的组不含 deployment，引用一个 `router_profiles` 行。
  - `router_profiles`：`id`、`owner_org`、`kind`（`semantic` / `complexity` / `adaptive` / `quality`）、`config` JSONB（结构在 domain 中校验，规则逐条移植自各 `config.py`）、`default_target`、`tags`、`version`。
  - 客户端请求的模型名解析为该组（§6.3 的解析顺序不变）。
- 执行位置（修订 §8.3 流程，在 ① 之前增加 ⓪）：
  - ⓪-a：解析出组。若为 `smart_router`，校验调用者对路由器组本身有授权。
  - ⓪-b：执行 strategy，得到**目标组名**，并按调用者的解析规则得到 `target_model_group_id`。
  - ⓪-c：对目标组做授权检查（对等 `authorize_strategy_inference`）。未授权的 tier 被视为不可用，按各 strategy 的"不可用 tier"规则处理（向上或向下取 tier，或使用 default）。仍不可用时返回 403 `smart_route_target_forbidden`。
  - 之后对目标组执行 ① 到 ⑥。
  - fallback 链取**目标组**的配置。路由器组本身可以再配置 fallback（全部 tier 不可用时使用）。
- 每 tier 的参数覆盖（tier 写成 `{model_name, litellm_params}` 对象时）：只允许白名单内的推理参数（`reasoning_effort`、`max_tokens`、`temperature`、`thinking` 等），作为请求参数覆盖写入。**[设计方决定]** 不允许覆盖 `api_base`、凭证等连接字段，这些属于 deployment。
- 路由器自身的参数补缺合并规则对等（只补缺失的字段）。
- provenance：`CallContext.routing_decision`，包含 `router_group_id`、`router_type`、`router_profile_version`、`cause`、`tier`、`classifier_model`、`classifier_cost`、`savings_baseline_model`、`savings_baseline_deployment_id`（§8.24.7）等，写入 UsageEvent 的 `routing_decision` JSONB 列。§6.3 中 `requested_group` 为路由器组，`served_group` 为目标组。
- 响应头对等：`x-litellm-adaptive-router-model`、`x-litellm-quality-router-*`、`x-litellm-request-prioritization-used` 等。
- 会话亲和（`session_affinity_ttl_seconds`）：Redis `lgw:saff:{router_group}:{session}` → `{target_group_id, tier}`，复用时刷新 TTL。会话 id 的来源与 §8.3 亲和一致（`x-litellm-session-id`、`litellm_session_id`、`metadata.session_id`）。
- 授权特性：旧系统的 `GATED_AUTO_ROUTER_CAPABILITIES`（heuristic_v2、capability classifier、llm_v2、customization）与"未授权时只允许修改一个路由器的调参"额度，统一纳入 §8.17 的 `feature_id` 与 `limits`，`auto_router_capability_limit` 作为 limits 中的一项。

#### 8.24.2 semantic auto_router

**旧算法（已核实）**（`litellm/router_strategy/auto_router/auto_router.py`、`litellm_encoder.py`）
- 路由配置：`{"routes":[{name(=目标组名), description, utterances[], score_threshold}]}`，或 JSON 文件路径。
- 依赖 Python 库 `semantic_router`：`SemanticRouter` 加 `Route`，`auto_sync="local"`。
- 路由层惰性构建：首个请求到来时对全部 utterances 做 embedding，单任务加锁，失败后可重试（:158-175）。
- 每个请求：
  1. 取最后一条 `role=user` 消息的文本（列表内容只拼接 `type=text` 块），截断到 `max_input_chars`（默认 2000，保留开头）；
  2. 做 **1 次** embedding；
  3. `routelayer.acall(vector)`；
  4. 命中则用路由名，否则用 `default_model`；
  5. 任何异常都回退到 default，`cause="semantic_error"`，`classifier_failure_reason` 为 `timeout` 或 `classifier_error`。
- encoder 的 `score_threshold` 默认 0.3。相似度计算与阈值比较由库完成。

**新设计**
- `app::router::smart::semantic`，不依赖 Python 库，按库的语义重新实现：
  - utterance 向量与查询向量 L2 归一化后计算余弦相似度；
  - 取全局 top_k（库默认 5）个最相似的 utterance，按路由分组，组内按库默认的聚合方式（`mean`）计算路由分数；
  - 取分数最高的路由，分数 ≥ 该路由的 `score_threshold`（未设置时用 encoder 默认的 0.3）即命中。
  - **验收要求**：用旧库在固定 embedding 向量上生成参考判定集（≥ 500 条，覆盖阈值边界），Rust 实现必须逐条一致。若 top_k 或聚合方式与库默认不同，以参考集为准修正。
- utterance 向量：在 profile 写入或修改时由后台任务计算，结果存入 `router_profile_embeddings`（profile_id、version、utterance_idx、vector `real[]`），**不在请求路径上构建**。
  - **[设计方决定]** 旧系统在首个请求时惰性构建，会导致冷启动尖刺。
  - embedding 计算费用计入 profile 所有者的 system team（全局 profile 计入 `platform-system`，私有 profile 计入 `org-system`），与 §8.3 探活的规则相同。
- 查询 embedding 是子调用，计入调用者（对等）。

#### 8.24.3 complexity_router

**旧算法（已核实）**（`litellm/router_strategy/complexity_router/`，`README.md`、`config.py`、`complexity_router.py`、`tier_predictor.py`、`jev_classifier.py`、`fuse_presets.py`）
- tier：NON_REASONING（只能在 llm、oss、custom 模式下选择启用）、SIMPLE、MEDIUM、COMPLEX、REASONING（:52-60, :91-106）。
  - `tiers` 的值可以是模型字符串、对象 `{model_name, litellm_params}` 或列表（池）；
  - `tier_definitions` 可自定义，最多 8 个，名字 ≤ 64 字符。
- `classifier_type` 取值：heuristic（默认）、heuristic_v2、llm、capability、llm_v2、custom、heuristic_first、hybrid、oss_classifier（别名 jev）。
- **heuristic v1**（`complexity_router.py:1709-1957`）只对用户当前的问题打分，不含 system prompt：
  - token 估算：`len(text)//4`；
  - `tokenCount`：少于 15 记 −1，多于 400 记 +1，其余记 0；
  - 关键词维度，以（低、高）命中数阈值映射到（无、低、高）得分：
    - `codePresence`：(1, 2) → (0, 0.5, 1.0)；
    - `reasoningMarkers`：(1, 2) → (0, 0.7, 1.0)；
    - `technicalTerms`：(2, 4) → (0, 0.5, 1.0)；
    - `simpleIndicators`：(1, 2) → (0, −1, −1)；
  - `multiStepPatterns`：命中 `first.*?then`、`step\s*\d`、`\d+\.\s`、`[a-z]\)\s` 任一时为 0.5；
  - `questionComplexity`：`?` 超过 3 个时为 0.5；
  - 默认权重：tokenCount 0.10、codePresence 0.30、reasoningMarkers 0.25、technicalTerms 0.25、simpleIndicators 0.05、multiStepPatterns 0.03、questionComplexity 0.02（`config.py:457-466`），**不做归一化**；
  - 关键词匹配：单词用 `\b` 边界，短语与 CJK 用子串匹配，全部小写；
  - 自定义维度：得分 = `hits/saturation × weight`（binary 型 saturation 为 1，match_count 型为 2）；正则只扫描前 2048 字符；最多 16 个维度、每维 32 个 matcher；语法上限为重复 64 次、单 pattern 预算 2048、总预算 8192、深度 16；
  - 总分 = Σ 维度得分 × 权重；
  - reasoning 覆盖：reasoning 关键词命中 ≥ 2 且分数 ≥ `reasoning_override_min_score` 时直接取 REASONING；
  - tier 边界：< 0.15 为 SIMPLE，< 0.35 为 MEDIUM，< 0.60 为 COMPLEX，其余为 REASONING；
  - 默认关键词表在 `config.py:297-455`；升级关键词为 "LITELLM ESCALATE"。
- **heuristic_v2**（`tier_predictor.py`）：内置数据文件 `artifacts/ultrafeedback_tiers.json` 中的计数表加贝叶斯平滑。
  - 全局估计 `(s+1)/(n+2)`；请求类型级估计以先验质量 200 收缩到全局估计；cohort 级估计以先验质量 20 收缩到类型级估计，公式为 `(s+m·prior)/(n+m)`；
  - cohort 键：请求类型 | 长度桶（<200 / <800 / <2000 / 更长）| code | math | mc | intl（非 ASCII 字符占比 > 10%）；
  - 用滚动最大值使概率单调；取第一个 p ≥ 阈值的 tier（阈值默认 0.75），都不满足时取 tier 4。
  - 这是唯一的"模型"，本质是计数表，不是神经网络。
- **heuristic_first** 与 **hybrid**：
  - heuristic_first：本地判出的 tier ≤ `heuristic_first_max_tier` 且至少有一个信号命中时直接返回，否则调用 LLM；
  - hybrid：分数落在某个边界的 `hybrid_boundary_margin` 内，或没有任何信号命中时，才调用 LLM。
- **llm**（`config.py:526+`）：
  - `timeout_ms` 为 3000；熔断冷却 30s，半开状态只放一个探测；
  - `classifier_fallback` 取 heuristic 或 default_model；
  - rubric 预设有 legacy、agentic、chat、business；上下文取最近 3 轮、8000 字符预算。
- **capability**：基于 NVIDIA Switchyard 风格的 prompt 得到 `p_solve`。
  - 所需概率 = `base_threshold + threshold_step × {supported 0, uncertain/unmatched 1, unsupported 2}`；
  - 可选校准：`sigmoid(slope·logit(clip(p, 1e-6, 1−1e-6)) + intercept)`；
  - 失败时 fail-closed 到 `capable_tier`。
- **llm_v2（Fuse）**：对"高效 solver"与"强 solver"做联合预测，用到模型与 harness 的 profile 文本（`fuse_presets.json` 版本 `2026-09-22-v1`），失败时 fail-closed 到强 solver。
- **oss_classifier**（`jev_classifier.py`）：外部结构化"decision"调用，provider 取 jev（typesafe）、laya、bespoke 或 databricks，默认模型 `jev-latest`，超时 3000ms，熔断 30s。
- 分类之后的处理：
  - `keyword_tier_rules`（词法匹配，或通过 embedding 做语义匹配）；
  - 升级关键词，以及停滞升级（窗口 6，阈值 3）；
  - plan 模式下限；housekeeping 哨兵；
  - 模态路由：需要 vision 时向上找支持的 tier；
  - context window 放置；健康状态回退；
  - 会话亲和（TTL 3600s，复用时刷新）；
  - `classification_mode` 取 every_request 或 user_turn；
  - cache 感知路由（输出 1024 token，超时 2000ms）；
  - `max_tokens_from_tier_model` 取 true、"clamp" 或 false；
  - 自适应软下限：`adaptive_weights`（quality 0.3、cost 0.7）、`tier_distance_penalty` 每级 0.5（`config.py:108, 1367-1380`）；
  - context compaction（8.23.10 (2)）。
- 分类器子调用参数（`complexity_router.py:2906-2976`）：`num_retries=0`、`disable_fallbacks=True`、`timeout = timeout_ms/1000`，外加 `asyncio.wait_for`，不记录消息内容。返回值中的 cost 记为 `routing_decision.classifier_cost`。

**新设计**
- `domain::smart_routing::complexity`：heuristic v1、heuristic_v2、校准、Fuse 解析、tier 映射与全部后处理规则都是**纯函数**。
  - 关键词表、`ultrafeedback_tiers.json`、`fuse_presets.json`、rubric 文本以 `include_str!` 编译进二进制。数据版本号写入 `routing_decision`。
  - 验收：从旧实现导出 ≥ 5,000 条（输入 → score/tier/cause）的参考样本，Rust 实现逐条一致，浮点误差 ≤ 1e-9，按 tier 判定必须完全一致。
- 正则：自定义维度的 pattern 用 `regex` crate（线性时间）。旧系统的语法上限（重复 64、预算 2048/8192、深度 16）作为**写入时校验**规则保留，保证同样的配置被接受或被拒绝。旧语法中 Rust 不支持的构造在写入时返回 422（与策略引擎规则一致）。
- LLM 类分类器（llm、capability、llm_v2、oss_classifier、语义类 keyword rule）：子调用经 `CallPipeline`，`origin = router_classifier`，`num_retries=0`、不启用 fallback、超时取配置值。
  - 熔断器复用 §8.3 的 FSM：每个 `(profile, classifier_group)` 一个，状态存 Redis，半开状态单探测。
  - 失败处理按 `classifier_fallback` 或 fail-closed 规则，逐条对等。
  - **[设计方决定]** 分类器子调用在硬预算准入中被拒绝时，视为分类器失败，走同一套回退规则，不让父请求失败。
- 停滞升级、会话级状态（classification_mode=user_turn 所需的上一轮判定、停滞计数）：Redis `lgw:cxs:{profile}:{session}`，TTL 与会话亲和一致。
- cache 感知路由：需要估算各 tier 的 prompt cache 命中情况，数据来自 §8.3 的亲和映射与 `autorouter_baseline_cache`（8.24.7）。
- `max_tokens_from_tier_model`、模态路由、context window 放置都使用价格目录中的 `ModelSpec`（§6.3）。
- 公共端点 `/public/complexity_router/scorer_defaults`、`/fuse_presets` 直接返回编译期内置的数据。

#### 8.24.4 adaptive_router

**旧算法（已核实）**（`litellm/router_strategy/adaptive_router/`）
- 配置：`available_models`，以及 `weights{quality, cost}`。独立 adaptive router 的默认值为 0.7/0.3；嵌在 complexity router 中的变体为 0.3/0.7。
- 模型偏好：`model_info.adaptive_router_preferences{quality_tier ∈ {1,2,3}, strengths[]}`。
- 请求类型：对最后一条 user 消息用正则分类为 7 种：code_generation、code_understanding、technical_design、analytical_reasoning、writing、factual_lookup、general（`classifier.py`）。
- bandit（`bandit.py`）：每个 `(request_type, model)` 一个 Beta 后验。
  - 先验均值 = `min(0.95, BASE_TIER_WEIGHT{1:0.3, 2:0.5, 3:0.7} + (类型在 strengths 中时 +0.3))`，先验质量 10；
  - Thompson 采样：对每个合格模型各抽一次，得分 = `wq·sample + wc·(1 − (cost−min)/(max−min))`（所有成本相等时成本项取 0.5），取最大者；
  - α+β > 200 时丢弃更新。
- 合格过滤：请求头 `x-litellm-min-quality-tier` 或 metadata `min_quality_tier`。
- 反馈信号（`signals.py`，在 post-call 中计算，成功与失败都计算，消息数 ≥ 4 才计算）：
  - misalignment：相邻用户消息的 Jaccard 相似度在 (0, 0.45) 之间；
  - stagnation：assistant 消息的 Jaccard ≥ 0.5；
  - disengagement 与 satisfaction：正则匹配；
  - failure：tool result 带 `is_error`；
  - loop：同一 tool-call 签名重复 ≥ 3 次；
  - exhaustion：状态码 408、413、429、503、504，或出现限额关键词。
  - 增量（`adaptive_router.py:513-526`）：satisfaction 为 α+1；misalignment、stagnation、disengagement、failure 各为 β+1；loop 为 β+0.5；exhaustion 为 0。
  - 反馈归因到**产生上一条回复的模型**。反馈上下文 24h 过期，最多保留 1024 个会话。会话键为 `litellm_session_id`，否则为身份加首条消息的 sha256。
- 持久化：
  - 内存中聚合增量，每 10s 用原子增量 upsert 到 `LiteLLM_AdaptiveRouterState`（主键 `(router_name, request_type, model_name)`）；
  - 会话快照写入 `LiteLLM_AdaptiveRouterSession`（去掉内容字段，后写者覆盖）；
  - 加载时 = 新计算的先验 + DB 中的增量（`adaptive_router.py:137-178`）。
- `GET /adaptive_router/state`：需要 admin view，未配置时返回 404，返回 cells、计数器与队列深度。
- 每个 Router 只能有一个 adaptive router。

**新设计**
- 表 `adaptive_router_cells`：`(router_profile_id, request_type, model_group_id)` 为主键，列为 `alpha_delta`、`beta_delta`、`total_samples`、`updated_at`。只存增量，加载时与先验相加（对等）。
- 会话反馈状态（上一轮内容、tool 历史、各计数器）：**[设计方决定]** 存 Redis `lgw:ads:{profile}:{session}`，正文用 team DEK 加密，TTL 24h。同一会话的后续请求可能落到其他实例，而反馈计算需要上一轮的内容；旧系统依赖进程内状态，多实例下归因不完整。表 `adaptive_router_sessions` 只存计数器快照（不含内容），对等旧表，用于 state 接口展示。
- 更新流程：每个实例在内存中累加增量，每 10s 执行一次 `INSERT … ON CONFLICT DO UPDATE SET alpha_delta = alpha_delta + EXCLUDED.alpha_delta`（可交换的加法，多实例无冲突，不需要选主）。α+β 的 200 上限在 upsert 中用 `LEAST` 与条件判断实现，语义为"超过上限的更新被丢弃"（对等）。
- 后验读取：实例每 10s 从 PG 刷新一次，与本地未刷出的增量合并后使用。
- 采样随机数用 `rand` 的 `StdRng`（每请求从系统熵初始化）。测试使用固定种子与旧实现做分布一致性检验（K-S 检验），不要求逐值一致。
- 每个 profile 一个 adaptive 状态，**[设计方决定]** 允许多个 adaptive profile 并存（旧系统每个 Router 一个）。
- state 接口：`GET /admin/v1/router-profiles/{id}/adaptive-state`，另有列出全部 profile 状态的 `GET /admin/v1/router-profiles/adaptive-state`（对等旧 `/adaptive_router/state`）。RBAC：platform_viewer，或对应组织的 org_admin 及以上。

#### 8.24.5 quality_router

**旧算法（已核实）**（`litellm/router_strategy/quality_router/quality_router.py`，不使用学习数据）
- 配置：`available_models`、`default_model`、`complexity_to_quality`（默认 SIMPLE→1、MEDIUM→2、COMPLEX→3、REASONING→4）。
- deployment 偏好：`model_info.litellm_routing_preferences{quality_tier, keywords[], order}`。
- 流程：
  1. 没有 user 文本时用 default，`cause=default_fallback`；
  2. 关键词覆盖：大小写不敏感的子串匹配；并列时按 (quality_tier 降序, order 升序, input_cost_per_token 升序, 名字升序) 决胜，`cause=keyword`；
  3. 否则用内部的 complexity heuristic v1 分类，经映射得到 quality 等级，再按"精确匹配 → 向上取 → 向下取 → default → 报错"选择（:275-306）。
- 决策写入 `metadata.quality_router_decision`，并作为 `x-litellm-quality-router-*` 响应头返回。

**新设计**：`domain::smart_routing::quality`，纯函数，复用 8.24.3 的 heuristic v1，规则逐条对等。模型偏好从 deployment 层移到**目标组**的 `routing_preferences` 列（新系统按组选择）。

#### 8.24.6 lar1_routing

**旧行为（已核实）**（`litellm/router_strategy/lar1_routing.py:26-179`）
- 这是**组内 deployment 选择策略**（`routing_strategy: "lar1"`），不是选择模型组的智能路由。
- 输入为 `metadata.lar1 = {act, time ∈ NOW|MEM|CTX|PRE, mind, confidence 0–1（默认 0.5）, evidence[] ∈ SYNTH|RETRIEVED|UNVERIFIED|CONFIRMED}`（`litellm/types/lar1.py`），非法输入用默认值。
- 阈值 low/medium/high 默认 0.3/0.5/0.7，必须满足 0 < low < medium < high < 1。
- 目标类型：
  - evidence 含 UNVERIFIED → `cloud-smart`；
  - time == MEM → `cloud-fast`；
  - confidence < low → `cloud-smart`；
  - < medium → `cloud-fast`；
  - < high → `local`；
  - 其余 → `deep`。
- 选择：取第一个健康且 `model_info.type == 目标类型` 的 deployment，没有则取第一个健康的 deployment（并告警）。

**新设计**：加入 §8.3 的策略列表，作为 `lar1` 策略，在 ⑥ 中执行。deployment 增加 `lar1_type` 列。阈值放在 group 的 `RoutingPolicy.strategy_args` 中，校验规则对等。

#### 8.24.7 savings baseline、benchmarks、autorouter baseline cache、shadow eval

**savings baseline**（`litellm/router_strategy/savings_baseline.py`；只有 complexity 路由器派生基线，adaptive、quality 不派生也不报告节省，`complexity_router.py:2001-2005`；P0-R R1-c 核实并更正）
- 旧算法：反事实基线 = 候选池中对固定参考请求报价最贵的模型。
  - 候选池：内置 tier 取已配置的最严重 tier 的模型；自定义 tier 集没有严重度顺序，所有 tier 的模型都是候选（`complexity_router.py:1672-1689`）；
  - 候选模型：tier 条目对应 deployment 时，取 `model_info.base_model`、`litellm_params.base_model`、`litellm_params.model` 中第一个非空者（`savings_baseline.py:94`），与 `custom_llm_provider` 规范化为 `provider/model`，无法解析 provider 的候选排除；条目名不匹配任何 deployment 时按该名自身计价；
  - 参考请求：prompt 20,000 token（cache read 19,000、cache write 1,000）、completion 1,000 token，用价格目录与 deployment 的有效价格计价；价格 ≤ 0 或无法计价的候选排除；无候选或任何失败返回 None，不抛异常，节省驱动归零；
  - 每个路由器实例首次使用时计算一次并固定（创建或编辑路由器即换新实例重算；docstring 提到的 TTL 缓存在代码中不存在，不实现）；`test_routing` 的 dry-run 不派生。
- 新设计：`domain::smart_routing::savings_baseline` 纯函数，输入为候选目标组集合（含 tier 集类型）与价格目录版本；同价按（价格、model、deployment_id，None 最小）取最大，确定性全序（旧实现同 model 一有一无 deployment_id 时比较抛 TypeError 被兜底为 None，不沿用）。结果按 `(profile_version, price_version)` 缓存，写入 `routing_decision.savings_baseline_model`（provider/model）与 `savings_baseline_deployment_id`（对等旧字段；旧基线是模型而不是组）。
- 净节省 `saved_spend = baseline_cost − actual_cost − classifier_cost`，**仅用于展示**，不进入预算（旧 `P/spend_tracking/savings.py:331-396`）：
  - `baseline_cost` 用基线路径的用量计价。请求含 cache token 而没有基线用量时不估计（`saved_spend` 为空，不为 0）；基线模型没有 cache read/write 单价时，对应 token 按普通输入计价；
  - 基线用量来源为 autorouter baseline cache 的观测（`observed_initial` 与 `modeled` 两种来源，`observed_initial` 仅当基线与所选完全等价才记 0）；
  - `actual_cost` 优先取 UsageEvent 记录的 token 成本；失败请求与内部子调用不记节省；
  - 写入 UsageEvent 的 `baseline_cost`、`saved_spend` 列（可空）。

**benchmarks**（`GET /auto_router/benchmarks`，`P/management_endpoints/auto_router_endpoints.py:951-1030`）
- 旧行为：读取三张 rollup 表——`LiteLLM_AutoRouterSession`（按 key）、`LiteLLM_AutoRouterUserSession`（按 user）、`LiteLLM_AutoRouterDailySpend`（按 UTC 日、key、user、路由器）（`P/schema.prisma:1717-1817`；没有 `DailyUserSpend` 参与，原设计误写）。每个成功的、有 routing_decision 的、非内部子调用的 turn 由支出日志刷新任务做一次原子 upsert（按会话事件顺序串行，不在结算事务内，`P/db/autorouter_session_rollup.py:268-282,420-612`）；无 session id 的请求只写日表。报告：会话形态、相对基线的节省（金额按选定天从日表取，会话形态取与窗口重叠的整个会话）、tier 分布、按 same_model / first_visit / return_to_tier 分桶的 cache 命中率，以及 return 桶的未命中拆分（TTL 已过 / TTL 内）与 5 分钟 / 1 小时 TTL 的 turn 数。semantic 路由器不记录 routing decision，不出现。权限为 PROXY_ADMIN 或 PROXY_ADMIN_VIEW_ONLY。
- 分桶判据：turn 按 `turn_at >= last_turn_at` 判顺序，乱序只计 `unordered_turns`；same = 顺序且上一 turn 同模型；first_visit = 顺序且该模型此前未出现；return = 顺序且该模型出现过但上一 turn 不是它；`cache_hit` = cache read token > 0；`covered` = 有 usage 记录；return 桶中 covered 且未命中且该模型记录过 TTL 的 turn，按 `idle = turn_at − 该模型上次访问时间` 与其 TTL（1h 写入为 3600、5m 为 300，有写入无拆分按 300；常量 `autorouter_session_rollup.py:38-39`）比较，分为 TTL 已过 与 TTL 内 两类；`models` 以 `{model: {at, ttl}}` 记录每个模型最近访问（仅在 cache 被触达时前移 `at`）。
- 新设计：表 `smart_router_session_rollups`（主键 `(router_group_id, principal_kind, principal_id, session_hash)`，`principal_kind` 为 `api_key` 或 `user`；列对等旧会话表：first_turn_at、last_turn_at、last_group、models JSONB、turns、unordered_turns、covered_turns、cache_hits、same_turns/hits、first_visit_turns/hits、return_turns/hits、return_expired_misses、return_within_ttl_misses、ttl_5m_turns、ttl_1h_turns、total_tokens、cost、saved_cost、estimated_*、classifier_cost、tier_turns JSONB、baseline_models JSONB）与 `smart_router_daily_rollups`（主键 `(day, principal_id, user_id, router_group_id)`，列对等旧日表）。会话 id 超 256 字符存 `sha256:` 摘要。**[设计方决定]** 更新点放在 §8.19.3 `event_log` 的 `usage` 事件消费者（与旧"刷新任务"同为异步，不在结算事务内），按会话事件顺序串行。接口 `GET /admin/v1/router-profiles/{id}/benchmarks`，参数 start_date、end_date（UTC，缺省 30 天，end < start 返回 400）、api_key_id、user_id 对等。RBAC：platform_viewer 或该组织的 viewer 以上（旧系统只有 admin 与 admin-viewer，按组织放宽属 **[设计方决定]**）。

**autorouter baseline cache**（`P/hooks/autorouter_baseline_cache.py`）
- 旧行为：只作用于带 `_autorouter_baseline_route` 与 session id 的 anthropic_messages 请求。
  - pre-call：构造投影后的基线请求，scope key 为 `autorouter-baseline:v3:` 加 sha256，记录一条观测；
  - finalize：只在 provider 为 anthropic、状态 200 且流完整时进行；比较 wire-body digest，用 token 计数（并发 ≤ 8，缓存 3600s/4096 项，期限 3s × 0.75）估算基线的 cache 计划；有大量 reason 码；
  - 捕获上限 4 MiB、32,768 个节点、深度 32；
  - 表 `LiteLLM_AutoRouterBaselineComparison`、`Observation`。
- 新设计：§8.6 的内置插件（pre_call 加 post_call），逐条移植。
  - token 计数通过 provider 的 count_tokens（不计费，§8.2）。
  - 表 `autorouter_baseline_comparisons`、`autorouter_baseline_observations` 结构对等，增加 `team_id`；按 §8.16 的"导出产物清理"同一个日任务清理，保留期可配。
  - 观测结果是 savings baseline 中基线用量（`baseline_usage`）的来源；基线晚到时按 `revision` 订正对应 rollup 行（同事务）。旧参数已核实：scope key `autorouter-baseline:v3:` + sha256（`P/hooks/autorouter_baseline_cache.py:173`）、token 计数并发 8、缓存 4096 项、TTL 3600s、期限 `optional_callback_budget(3.0, fraction=0.75)`、捕获上限 4 MiB / 32768 节点 / 深度 32（`litellm/router_strategy/auto_router/baseline_request.py:59-61`）。

**shadow eval**（`auto_router_endpoints.py:1704-2057`，运行时在 `litellm/integrations/shadow_eval_logger.py`；P0-R R1-c 核实并更正）
- 旧行为：
  - 创建任务（只有 PROXY_ADMIN，`auto_router_endpoints.py:1101-1103`）：`direction` 为 forward（对候选路由器未服务的请求，用最多 4 个候选路由器重放；多路由器只能 forward）或 reverse（对该路由器已服务的请求，用固定 `baseline_model` 重放，单路由器）；`models` 把采样限定到这些请求模型组，仅 forward 可用；
  - 目标为 key、team、user，**三类合计**至少 1 个、至多 100 个（`litellm/types/management_endpoints/auto_router_endpoints.py:383-384`）；`shadow_percentage` 0.1–100（保留 2 位小数）；judge 默认 `anthropic/claude-sonnet-5`，必须是普通模型且不能是候选路由器的目标；持续 1–30 天（默认 7）；每个目标的 `max_budget` 默认 10 美元（0.01–10,000），一个 job 最多花 N 倍；旧 `max_turns` 参数被拒绝，内部固定 10,000 次尝试作为零成本错误循环的安全阀；
  - 每个 `(目标类型, 目标 id, 方向)` 只能有一个活动 leg（部分唯一索引）；start 前先给已过期或预算耗尽的 leg 盖 `stopped_at` 释放槽位，仍冲突返回 409；一个 job 是共享 `group_id` 的多条 leg，各有独立预算与停止状态；
  - 采样：活动任务缓存 10s；`sha256(job_id:request_id)[:8]/2^64·100 < pct`；只处理 chat、anthropic messages、responses 三类调用；跳过内部子调用与已脱敏日志的请求；目标按请求的 key hash、team id、user id 三种身份匹配；
  - 每 pod 最多 16 个并发任务，溢出计为 shed；
  - 盲评：随机交换 A/B；judge temperature 0、max_tokens 4096、输出 `{preference: A|B|tie, confidence∈[0,1]}`，无法解析记 error attempt；截断上限为 prompt 总计 24000 字符、每个回复 8000 字符、工具定义 2000 字符；
  - 预算：spend 计数器加 DB 求和兜底，可能被在途样本略微超出；无 DB、key 或 team 已超预算、eval 预算耗尽时该请求计 withheld；
  - attempts 只追加（每个路由器臂一行，含 real_cost、real_classifier_cost、shadow_classifier_cost、real_cache_hit）；funnel 计数器为 not_sampled、unjudgeable、shed、withheld，start 时预置零行；
  - **影子调用与 judge 调用计入被采样请求的身份**，但不计入请求数与 auto-router 采用指标（带 `internal_call_origin = shadow_eval_router | shadow_eval_judge`）。
- 新设计：
  - 表 `shadow_eval_jobs`（列集合对等上述旧列，含 `group_id`、`router_names`、`models`、`max_turns`（固定 10,000）、`target_type`，增加 `owner_org`）、`shadow_eval_attempts`（只追加）、`shadow_eval_funnel`。部分唯一索引对等。
  - 运行时是 §8.19.3 `event_log` 的内置消费者（与 `alert_router` 同机制）：读取 `usage` 事件，只处理 chat、anthropic messages、responses 三类，并跳过 `origin != user` 的事件。采样公式对等。重放需要原始请求正文，因此只对开启了 shadow eval 的目标，在 post_call 中把正文（team DEK 加密）暂存 Redis 10 分钟。**[设计方决定]** outbox 中不携带正文。
  - 执行：每实例并发上限 16（可配），溢出计为 shed（对等）。影子与 judge 调用是子调用，`origin = shadow_eval`，归属被采样请求的 team（对等），**照常经过准入**。被预算拒绝时计入 funnel 的 `withheld`。
  - **[设计方决定]** 任务级 `max_budget` 改为 PG 中的 `budget_accounts`（scope 为 `shadow_eval_job`）：硬限额，在准入中原子预占，**不再超出**。
  - 管理 API：`/admin/v1/shadow-evals`（start、list、get、stop），校验规则逐条对等。RBAC：全局路由器需 platform_admin，组织私有路由器需 org_admin；目标必须在其管理范围内。
  - 汇总（按 tier、模型、leg、路由器）在读取时从 attempts 计算（对等）。

**其他 auto_router 管理路由**
- `POST /auto_router/validate_complexity_router_config`：domain 校验，返回逐项错误。
- `POST /auto_router/test_routing`：dry-run，执行 ⓪ 但不调用目标组（旧 dry-run 不派生 savings baseline，`derive_savings_baseline=False`）。分类器子调用照常计费并计入调用者。
- 旧 `validate` 与 `test_routing` 只覆盖 complexity 配置；新系统 `router-profiles/validate` 与 `test-routing` 覆盖 complexity、adaptive、quality、semantic 四种配置（能力增强，**[设计方决定]**）；非 admin 调用者必须指明 team 且为该 team 的 admin 或已被 team 开启自助的成员，成员的测试须通过模型访问与准入检查（旧 `_authorize_router_dry_run`，`P/management_endpoints/auto_router_endpoints.py:247-293,610-641`）。
- `GET /auto_router/session?session_id=`（旧行为已核实，`auto_router_endpoints.py:1033-1090`：任何 key 可调用，只返回该 key 自己写入的 `LiteLLM_AutoRouterSession` DB 汇总行，无记录 404；不返回 Redis 亲和状态）：新系统读 `smart_router_session_rollups`（主体为调用 key），字段 `{session_id, router, router_type, turns, last_model, spend, savings_estimated_turns, savings_estimated_actual_spend, saved_spend, baseline_spend, savings_estimated_baseline_spend, baseline_model, baseline_models}`；汇总异步刷新，尚无记录返回 404；路径 `GET /admin/v1/router-profiles/session?session_id=`（对任何已登录主体与 key 开放，供 `litellm statusline` 使用）。会话亲和状态（Redis `lgw:saff:*`）另提供 `GET /admin/v1/router-profiles/{id}/affinity?session_id=`（admin 视图，能力增强，**[设计方决定]**）。
- `POST /auto_router/availability`：返回授权额度，`allowances[{key, limit, remaining, used_by_this_router, available}]`，数据来自 §8.17 的 limits。旧规则对等：非 admin 只能查本 team 中自己创建的路由器。
- 以上全部对应到 `/admin/v1/router-profiles/*`。

#### 8.24.8 provider 预算路由、tag 路由、请求优先级、子调用计费

**provider-budget routing**（`litellm/router_strategy/budget_limiter.py`）
- 旧行为：
  - 三类预算：provider（`provider_budget_config{provider: {budget_limit, time_period}}`）、deployment（`max_budget` 加 `budget_duration`）、tag（`tag_budget_config`，企业版）；
  - 窗口：从窗口起点开始的滚动窗口（`duration_in_seconds_from`，按日历感知），到期后清零并重置起点；
  - 存储：DualCache（内存加 Redis），每 1s 与 Redis 同步，**不落 DB**；
  - 过滤：一次批量读取，spend ≥ 上限的 deployment 被剔除；全部被剔除时报错 `no_deployments_with_provider_budget_routing`；
  - 已知缺陷：provider 配置的 `max_budget=None` 时，代码在追加之前 `continue`，导致该 deployment 被丢弃（:278-279）；
  - batch 任务通过 claim 标记只计费一次。
- 新设计：
  - 放在 §8.3 的 ③（容量过滤）中，作为过滤器 `budget_window`。
  - 配置位置：provider 预算存于平台级与组织级的 `provider_budgets` 表（scope 为 global 或 org）；deployment 预算是 deployment 列；tag 预算存于 `tags.limit_policy` 的 routing 预算部分（§8.17 授权特性）。
  - 计数：**这是路由过滤，不是计费硬约束**，所以继续使用 Redis 计数器 `lgw:bw:{kind}:{id}:{window_start}`，由结算后的异步 pipeline 增加（与 §8.2 的结算脚本同批执行），窗口语义对等。各实例每 1s 批量读取（对等的同步频率）。
  - Redis 不可用时 **[设计方决定]** 跳过该过滤器（fail-open）并告警。这是路由偏好，硬预算由 §8.2 保证。
  - **[设计方决定]** 修复 `max_budget=None` 的缺陷：未设上限即不限，不剔除。附录 A 中记为"行为修正"。

**tag 路由**（`litellm/router_strategy/tag_based_routing.py:558-735`）
- 旧行为：
  - 启用条件：请求 `enable_tag_filtering=true`，或组内任一 deployment 的 `model_info.enable_tag_filtering`，或 router 级开关；请求级的 false 不能关闭。
  - 语法：`!tag` 排除带该 tag 的 deployment，`&tag` 要求必须带该 tag，普通 tag 为正向匹配。
  - `tag_filtering_match_any`（默认 true）表示有交集即匹配；false 表示请求 tag ⊆ deployment tag。
  - 正则兜底：deployment 的 `tag_regex` 对 `"User-Agent: <ua>"` 匹配；严格模式下，若该 deployment 有普通 tag，则不走正则路径。
  - 无匹配时取 tag 为 `default` 的 deployment；没有 default 时，只有某个 deployment 设置了 `allow_fail_open` 才放开，否则报错 `no_deployments_with_tag_routing`。fail-open 池只遵守继承来的（可信）约束。
  - 不带 tag 的请求：有 `default` 时取 default 组，否则取全部。
  - 可选 `tag_routing_prefix`：只有带前缀的 tag，加上 key、team、project 的 `inherited_tags`，参与路由。
- 新设计：§8.3 ④ 中的 `tags` 过滤器按上述语义逐条移植（domain 纯函数，配表驱动测试）。与 §6.1"tag 可信性"的衔接 **[设计方决定]**：
  - 去掉前缀符号（`!`、`&`）后，tag 名仍须在 key/team 的 `allowed_tags` 内，否则返回 400。
  - `!tag`（排除）只缩小候选集，不需要授权。为了不改变对等语义，`!` 前缀的 tag 免于 `allowed_tags` 检查，且不参与 tag 预算计费。
  - 继承的 tag 等于 §6.1 的 `default_tags`（key/team/project）。

**请求优先级**（`litellm/router_utils/request_priority.py`、`litellm/scheduler.py`，以及 `P/hooks/dynamic_rate_limiter{,_v3}.py`）
- 旧行为（已核实，**两套机制互不相关**）：
  1. 请求级 `priority`（整数 0–255，越小越优先）：没有健康 deployment 时，请求进入每个模型的最小堆（DualCache，有 Redis 时跨 pod 共享，内存 TTL 5s），每约 3ms 轮询一次，到达堆顶或出现健康 deployment 时放行，超过 router 超时则报 `Timeout`，并加响应头 `x-litellm-request-prioritization-used`。缺省值取 `router_settings.default_priority`；值非法时，若 drop_params 生效则用默认值，否则返回 400。
  2. dynamic rate limiter：key/team metadata 中的 `priority` 是**字符串标签**，经 `litellm.priority_reservation{label: weight}`（企业版）映射为 TPM/RPM 的保留份额，权重之和大于 1 时归一化。v3 只在模型饱和时执行该份额。
- 新设计（统一为一个概念"优先级"，两个维度）**[设计方决定]**：
  - **准入维度（保留份额）**：key/team/project 的 `priority_class`（标签）加 group 级 `priority_reservation{class: weight}`（权重之和大于 1 时归一化，对等）。实现位置为 §8.2 的作用域 Lua 脚本：group 的 tpm/rpm 接近饱和时（阈值可配，对等 v3 的"饱和时才执行"），按 class 的份额检查。属于授权特性。
    - **实现期回写（P2，计划 D14、E-T18-1）** **[设计方决定]**：group 配置在 `model_groups.admission`（domain `GroupAdmission { priority_reservation, default_priority = 0.25, saturation_threshold = 0.50, default_max_output_tokens }`）；group 容量 = 已启用 deployment 的 `rpm`/`tpm` 之和（domain `admission::priority::group_capacity`），任一已启用 deployment 缺该维度、无已启用 deployment 或求和溢出时容量未知，份额在该维度不执行；饱和度取 group 的 rpm/tpm 滑动窗口占用。`priority_class` 来源 team 优先于 key（project 同为来源列）；请求头 `x-litellm-priority` 只能降级到 key 允许的集合内且份额不高于基准类（domain `effective_class` 以归一化份额强制，头解析在 P3）。实现期回写（P2，E-T21-4）：class 来源为 team 优先、其次 key；可请求的集合是该 group 的份额 class；请求头 `x-litellm-priority` 由 P3 解析后填入 `CallPlan.requested_class`；份额只在可计费形态且 group 容量已知时执行。份额计数 `rl:{mg:<id>}:class:<label>:{rpm|tpm}` 与 group 计数同 hash tag。PTU 容量 = 已启用且设置 `ptu_count` 的 deployment 的 tpm 之和（`ptu_capacity`），用于 team `ptu_share` 判定（A.3.3.1 D-PTU1）。未授权时的行为（D-P4）在 P6 授权机制落地。
  - **调度维度（排队顺序）**：请求级 `priority`（0–255），只在 ⓪/③ 之后候选集为空（全部冷却或容量耗尽）时生效。
    - 请求进入 Redis ZSET `lgw:pq:{group}`，score = `priority × 2^40 + 到达毫秒`；
    - 不再 3ms 轮询：deployment 恢复（cooldown 到期、并发许可释放）时经 Redis pub/sub `lgw:pq:wake:{group}` 唤醒，被唤醒的实例检查自己的请求是否在队首（`ZRANK`），兜底轮询间隔 50ms；
    - 等待计入 §8.3 的 `request_budget`，超时返回 429 并带 `Retry-After`（旧系统为 `Timeout`，**[设计方决定]** 改为语义更准确的 429，并在附录 A 中注明）；
    - 响应头 `x-litellm-request-prioritization-used` 对等；
    - 缺省值与非法值的处理规则（含 drop_params 的判定顺序）对等。
  - 两个维度都带的请求，先按 class 准入，再按 priority 排队。

**子调用计费（适用于整个 §8.24 与 §8.23）**
- 旧行为：子调用只传递调用方的身份键，剥离预算预占，带 `INTERNAL_CALL_ORIGIN_METADATA_KEY`，因此 spend 计入调用方，spend 行标记为 internal（`litellm/litellm_core_utils/internal_call_metadata.py`）。
- 新设计：
  - UsageEvent 的 `origin` 枚举（§6.4）：`user`、`router_classifier`、`router_embedding`、`compaction`、`shadow_eval`、`judge`、`harness`、`rag_subcall`、`estimator`、`probe`、`system`。
  - 子调用的 principal = 父请求 principal（同一 team、key、预算作用域），或指定的 system team（profile 维护类调用）。
  - 能在第 2 步冻结的子调用（分类器、路由 embedding、compaction）是父请求的附属 operation（§8.18.8，同一 `request_id`、确定的 `slot`，`role = Attached(RouterClassifier/RouterEmbedding/Compaction)`），与主调用同一准入事务预占、同一结算事务结算；运行中才产生的子调用（shadow eval、judge、estimator）是独立请求，`parent_request_id` 指向父请求。全部执行完整准入与结算。
  - 模型类子调用的明细为 `UsageDetail::Llm`；非模型类的工具（sandbox、agent、search、MCP）为 `UsageDetail::Service` 或 `UsageDetail::Tool`（§6.4）。
  - `requests` 计数只统计 `origin = user`（对等"不计入请求数"）。

### 8.25 管理控制台

#### 8.25.1 总则

- **技术栈 [设计方决定]**：`console/` 使用 TypeScript、React 和 Vite 构建 SPA，产物通过 `rust-embed` 编译进 `litellm-server`，与 server 同源托管（§4.1，`--role admin|all` 时启用，可关闭）。路由与旧 UI 的路径名称一致，旧书签按 `legacyPageRoutes.ts` 的映射重定向。
- **只用新 API [决定]**：控制台只调用 §8.11 的 `/admin/v1`、§8.21.14 的 `/auth/v1`、本节的 `/ui/v1`、§8.23.17 的公开目录端点，以及数据面 API（只用于 playground、chat 和 MCP 测试）。API 客户端与类型由 `utoipa` 生成的 OpenAPI 3.1 文档经 `openapi-typescript` 生成，CI 检查生成物与 OpenAPI 一致，不手写请求类型。
- **会话**：使用服务端 session（Redis，§8.1），cookie 设置 `HttpOnly`、`Secure`、`SameSite=Strict`，并启用 CSRF 双提交。控制台不持有 virtual key 明文。
- **Playground 用 key [设计方决定]**：master_key 与会话 cookie 都不能调用推理（§8.1）。playground 与 chat 通过 `POST /admin/v1/me/playground-keys` 取得短期 key：属于当前用户在所选 team 下的 key，只有 `inference`/`mcp` scope，TTL 1 小时，同一用户同一 team 最多 1 把有效 key，受全部预算与限流约束，并写入审计。明文只返回给当前页面内存，不落浏览器存储。这与旧 UI 登录时生成 UI key 的做法对等，但生命周期更短。
- **权限驱动的渲染**：启动时调用 `GET /admin/v1/me`，返回用户、角色绑定、展开后的权限集合（§8.11 的权限名）和已授权的 `FeatureId` 集合（§8.17）。导航和按钮按权限显示，但服务端仍逐请求授权（§6.2），前端判断只影响展示。
- **授权（license）门控的展示**：未授权的受控能力，页面可见，只提供收窄、禁用、删除操作，并显示 `license_required`（§8.17.5 的 `classify_write` 规则）。门控以服务端 403 `license_required` 为准，前端只根据 `me.features` 做提示。
- **公开端点**：`GET /ui/v1/config` 不需要登录，只返回登录页需要的最小信息：品牌（logo、favicon、主题色）、已启用的登录方式与 IdP 显示名、bootstrap 状态、是否开启公开模型目录。不返回任何内部配置。
- **大列表**：一律使用游标分页（§8.11 约定）。时间序列查询必须带时间区间，单次上限 366 天（rollup）或 31 天（request_logs，§8.26）。
- **国际化**：沿用旧 UI 的 i18n 能力（`src/i18n/`），文案资源随 console 构建，不需要后端 API。

#### 8.25.2 页面 → API 映射

除特别注明外，新 API 一列的前缀都是 `/admin/v1`。资源名与权限名见 §8.11。门控列只使用 §8.17.4 表 C 已定义的 `FeatureId` 或 §8.17.9 的 limit，逐处映射以 §8.17.4 表 A（旧服务端判定点）与表 C（FeatureId 定义）为准；旧 UI 中出现 `premiumUser` 判断的组件（例如 `components/Teams.tsx`、`components/organisms/create_key_button.tsx`、`components/logs/audit/AuditLogsPanel.tsx`、`components/common_components/PremiumLoggingSettings.tsx`）已逐个对照这两张表。"—"表示不受 license 控制；"—（核心）"表示旧系统受控或旧 UI 有 premium 提示，但按 §8.17.2 或 §8.17.4 表 A 归核心、不受控。

**A. 顶层页面（`ui/litellm-dashboard/src/app/*`）**

| 页面 | 用途与功能 | 新 API | 门控 | 旧 API（证据） |
|---|---|---|---|---|
| `/login` | 本地密码登录，OIDC/SAML SSO 跳转，未初始化时进入 bootstrap 向导 | `GET /ui/v1/config`；`GET /auth/v1/providers`；`POST /auth/v1/local/login`；`GET /auth/v1/oidc/{provider_id}/login`、`/auth/v1/saml/{provider_id}/login`（§8.21.14）；`POST /admin/v1/bootstrap` | SAML：`saml_sso`；组织级 IdP：`org_idp`；受控 IdP 通道计入 limit `max_idp_users`（§8.17.9）；平台级 OIDC 与本地登录：—（核心） | `/v2/login`、`/fallback/login`、`/litellm/.well-known/litellm-ui-config`、`/sso/get/ui_settings` |
| `/onboarding` | 受邀用户打开邀请链接，设置密码或绑定 SSO，然后进入控制台 | `GET /auth/v1/invitations/{token}`；`POST /auth/v1/invitations/{token}/claim` | — | `/onboarding/get_token`（ENT）、`/onboarding/claim_token` |
| `/chat` | 面向普通用户的对话工作台：选择模型、多轮对话、挂接 MCP server、附件 | `POST me/playground-keys`；数据面 `/v1/chat/completions`、`/v1/responses`、`GET /v1/models`；`/mcp`；`GET me/mcp-servers` | — | `/model_group/info`、`/v1/mcp/server`、`/mcp-rest/tools/*` |
| `/chat/api-keys` | 我的 key：列表、创建、吊销 | `keys?owner=me`、`POST keys`、`POST keys/{id}/revoke` | — | `/key/list`、`/key/generate` |
| `/chat/usage` | 我的用量与预算余量 | `spend?scope_type=user&scope_id=me`、`budget-balances?scope=me` | — | `/user/daily/activity` |
| `/chat/models` | 我可用的模型及其价格、上下文窗口 | 数据面 `GET /v1/models`（含 `x_litellm` 扩展字段，§8.27.2） | — | `/model_group/info` |
| `/chat/integrations` | Claude Code、Codex、VS Code、CLI 的接入说明，以及一键生成专用 key | `POST keys`（名称前缀 `integration:`）；`GET /ui/v1/config`（取 base URL） | — | 静态内容加 `/key/generate` |
| `/chat/logs` | 我的请求日志 | `request-logs?user_id=me`、`request-logs/{id}` | — | `/spend/logs/ui` |
| `/chat/credentials` | 我的个人 provider 连接（个人 BYOK/OAuth 连接） | `me/provider-connections`（list/start/poll/delete） | —（核心，旧服务端无授权判定） | `/credentials/user_connections`、`userConnectionStartCall/PollCall` |
| `/connect` | MCP 接入流程：选择 server，逐个完成 OAuth 或填写个人凭证，生成客户端连接配置 | `me/mcp-credentials`、`me/mcp-servers/{id}/{credential,oauth-credential,variables}`、`me/mcp-variables/status`（§8.10.23）；上游授权经 §8.10.12 的 `/authorize/flow` | — | `/authorize/flow`、`/v1/mcp/server/{x}/oauth-user-credential(/status)` |
| `/mcp/oauth/callback` | MCP 上游 OAuth 回调落地页 | §8.10.12 的 `/callback` | — | `exchangeMcpOAuthToken` |
| `/model_hub` | 公开模型目录（平台开启后无需登录）：模型、agent、MCP server、skill 的卡片与说明 | §8.23.17 的 `/public/model_hub(/info)`、`/public/v1/model_hub*`、`/public/{agent,mcp,skill}_hub` | — | `/public/model_hub(/info)`、`/public/agent_hub`、`/public/mcp_hub`、`/public/skill_hub` |
| `/model_hub_table` | 公开目录的表格视图 | 同上 | — | 同上 |
| `/moyai` | Moyai（BerriAI 外部产品）一次性连接码换 virtual key | 是否实现见附录 A.4（§16.1）；实现时为 §8.23.24 的 `connected-apps` | — | `/moyai/connect/start` |

**B. 控制台页面（`app/(dashboard)/*`，39 个）**

| 页面 | 用途与功能 | 新 API | 门控 | 旧 API（证据，节选） |
|---|---|---|---|---|
| `home` | 首页概览：本人或本组织的本期 spend 与预算余量，key/team 数量，最近请求，请求成功率，产品更新 | `me`、`analytics/overview`、`budget-balances`、`request-logs?limit=10` | — | `/user/daily/activity/aggregated`、`/team/daily/activity/aggregated`、`/gateway/daily/activity`、`/spend/logs/ui`。更新 feed 原来拉取 `/public/litellm_blog_posts`，改为随 console 打包的 release notes，不访问外网 |
| `api-keys` | key 列表、筛选与搜索（alias 前缀）；创建（含 ServiceAccount key 和 agent key）；编辑（模型、tag、限额、按模型的预算、object 权限：MCP、agent、vector store、guardrail、policy、prompt）；rotate、claim、block/unblock、吊销；批量更新；本期 spend；重置 spend | `keys`（含 `rotate`、`claim`、`block`、`unblock`、`bulk-update`、`search`）、`service-accounts`、`budget-balances`、`budget-adjustments`；选择器用到 `teams`、`model-groups`、`mcp-servers`、`agents`、`guardrails`、`policies`、`prompts`、`tags`、`vector-stores`、`access-groups` | key 级 guardrail/callback：`scoped_guardrails`、`scoped_callbacks`；按模型预算：—（核心，§8.17.2 预算）；定时轮换：—（核心，§8.17.2 key 轮换，§8.17.4 有意差异） | `/key/generate`、`/key/update`、`/key/{x}/regenerate`、`/key/block`、`/key/unblock`、`/key/{x}/reset_spend`、`/key/aliases`、`/key/service-account/generate` |
| `access-groups` | 访问组：把模型组、MCP server、agent 打包成命名集合，整体授权给 org/team/key，并设置访问组预算 | `access-groups`、`grants`（可引用 access group）、`budget-balances?resource_kind=access_group` | — | `/v1/access_group`、`/access_group/list`、`/access_group/{x}/budget` |
| `admin-panel` | 平台设置，分多个 tab：SSO（IdP 配置与组映射）、安全（IP 白名单、登录安全、密码策略）、SCIM token、UI 设置（导航可见性、页面访问控制、用户横幅）、日志设置（正文保留与脱敏，§8.26）、HashiCorp Vault / CyberArk 状态、UI 插件、Web Search Interception | `identity-providers`（含 role-mappings、scim-tokens、scim-guard）、`org-email-domains`、`platform-settings/auth`（平台 IP 白名单、密码策略、登录限流、会话）（§8.21.14）、`ui-settings`、`settings/request-logging`、`system/secret-backends`（只读状态与连接测试）、`ui-plugins`（§8.23.26）、`settings/websearch-interception` | SSO：平台级 OIDC —（核心），SAML `saml_sso`，组织级 IdP `org_idp`；SCIM：`scim`；secret manager 状态：—（核心，§8.17.2）；日志设置：—（核心） | `/get(update)/sso_settings`、`/get/allowed_ips`、`/add(delete)/allowed_ip`、`/get(update)/ui_settings`、`/get(update)/user_banner`、`/config_overrides/{hashicorp_vault,cyberark}`、`/get(update)/websearch_interception_settings`、`/api/plugins` |
| `agents` | agent 注册表：创建、编辑、删除；A2A agent card 发现；agent 身份提供方；kill switch；公开到 hub；agent 专用 key；agent spend | `agents`（含 `kill-switch`、`discover-card`、`visibility`）、`agent-identity-providers`、`keys`（`agent_id` 绑定）、`spend?scope_type=agent` | —（核心：旧 `P/agent_endpoints/` 与 agents 页面无授权判定，§8.17.4 表 A 未列） | `/v1/agents`、`/v1/agents/{id}`、`/v1/agents/identity/providers`、`/v1/agents/make_public`、`/public/agents/fields` |
| `api-reference` | 浏览 API 文档（管理面与数据面） | `GET /admin/v1/openapi.json`、`GET /v1/openapi.json` | — | `/openapi.json` |
| `budgets` | 可复用的限额模板：创建、编辑、删除，挂到 end-user、key、team 上，修改模板后所有引用者同时生效 | `limit-policy-templates` | — | `/budget/new`、`/budget/update`、`/budget/delete`、`/budget/list`、`/budget/info` |
| `caching` | 响应缓存：按模型组开关与 TTL、命中率分析、按 namespace 清空、Redis 依赖状态 | `model-groups/{id}/cache-policy`、`analytics/cache`、`POST cache/flush`、`system/dependencies` | —（核心：旧 `app/(dashboard)/caching/_components/cache_dashboard.tsx:79,84` 只接收 `premiumUser` 属性而未使用；§8.17.4 表 A 无缓存判定点） | `/cache/settings(/test)`、`/cache/ping`、`/coordination_redis/settings(/test)`、`/global/activity/cache_hits` |
| `change-password` | 修改本地密码 | `POST me/password` | — | `/user/password/change` |
| `cost-optimization` | 成本优化。tab：用量；prompt caching（只写不读的请求，即"cache leakage"，以及受影响的 key）；prompt 压缩；auto router 基准；影子评估（启动、停止、查看） | `analytics/prompt-caching`、`analytics/prompt-caching/leaky-keys`、`plugins`（压缩插件实例）、`router-profiles/{id}/benchmarks`、`router-profiles/{id}/shadow-evals` | `auto_router`（仅超出数量上限的新建，§8.11.4） | `/cost_optimization/prompt_caching/requests`、`/user/daily/activity/aggregated/cache_leakage_keys`、`/auto_router/benchmarks`、`/auto_router/shadow_eval/*` |
| `cost-tracking` | 计价设置：按 provider 或模型的 margin（加价）与 discount；"无价格模型拒绝调用"开关；成本估算器；价格覆盖；价格目录版本（查看、重载、激活、回退） | `cost-adjustments`、`settings/pricing`、`POST pricing/estimate`、`price-overrides`、`catalog-versions`（含 `refresh`） | — | `/config/cost_margin_config`、`/config/cost_discount_config`、`/config/block_requests_for_models_without_pricing`、`/cost/estimate`、`/reload/model_cost_map`、`/schedule/model_cost_map_reload` |
| `guardrails` | guardrail 实例：增删改；provider 参数 schema；测试（apply）；CEL 规则测试；违禁词文件校验；team 提交的 guardrail 审批；realtime 测试 | `guardrails`（含 `approve`、`reject`）、`guardrails/test`、`guardrail-drivers`、`content-filter-lists`（含 `validate`）（§8.22.6） | scoped guardrail：`scoped_guardrails` | `/guardrails`、`/guardrails/{x}/info`、`/guardrails/apply_guardrail`、`/guardrails/test_custom_code`、`/guardrails/validate_blocked_words_file`、`/guardrails/submissions*`、`/guardrails/ui/*` |
| `guardrails-monitor` | guardrail 效果：总览（触发率、拦截率、时延、费用）、单个 guardrail 详情与分布、日志钻取、评估设置、合规检查（EU AI Act、GDPR） | `analytics/guardrails`、`analytics/guardrails/{id}`、`request-logs?guardrail_id=`、`compliance-checks` | — | `/guardrails/usage/overview`、`/guardrails/usage/detail/{id}`、`/guardrails/usage/logs`、`/compliance/eu-ai-act`、`/compliance/gdpr` |
| `lens` | 日志与 trace 分析工作台。旧实现嵌入外部 npm 包 `@litellm/lens-ui`，并通过 `/lens/*` 反代到远程 Lens 服务 | 远程 Lens 适配是否实现见附录 A.4（§16.1），实现时为 §8.23.13 的 `/lens/*` 代理；不实现时能力由 `logs` 页的 trace 跳转取代：request-logs 带 `trace_id`，按 `settings/observability.trace_url_template` 跳转到用户自己的 OTel 后端。**[设计方决定，经用户授权代决 2026-11-01]** 控制台内置基础 trace 浏览：按 `trace_id`/session 聚合 request-logs 与 agent span 摘要（§8.26），深度分析仍按 `trace_url_template` 跳转到用户自己的 OTel 后端 | — | `components/lens/EmbeddedLens.tsx`、`litellm/proxy/lens/adapter.py`、`/v1/traces*` |
| `logging-and-alerts` | 集成与告警。tab：日志 callback 实例（增删改、测试、删除）；CloudZero/Vantage 导出（init、dry-run、export）；告警类型路由；告警设置（阈值、去重、静默）；邮件事件设置与模板；MS Teams；服务连通性测试 | `integrations`（含 `test`、`status`、`dlq`）、`exports`、`alert-channels`（含 `test`）、`alert-routes`、`alert-silences`、`alert-detectors`、`email-event-settings`（§8.22.6） | team 级 callback：`scoped_callbacks`；受控 sink：`callback.gcs_bucket`、`callback.azure_blob`、`callback.gcs_pubsub`；PagerDuty：`alert.pagerduty`；SendGrid、Resend 邮件：`alert.email_sendgrid`、`alert.email_resend`；邮件 logo 与支持联系人：`email_branding`；SMTP 邮件、Slack、MS Teams、webhook 与 region outage 告警：—（核心；旧 UI 对 `region_outage_alerts` 的 premium 开关在服务端无判定，`components/settings.tsx:631`） | `/get/config/callbacks`、`/callbacks/configs`、`/config/callback/delete`、`/cloudzero/*`、`/alerting/settings`、`/email/event_settings*`、`/health/services` |
| `logs` | tab：请求日志（筛选、详情抽屉、会话视图、正文按权限查看）；审计日志；已删除 key；已删除 team | `request-logs`、`request-logs/{id}`、`request-logs/{id}/body`、`sessions/{id}/request-logs`、`audit-logs`、`keys?state=deleted`、`teams?state=deleted` | 审计日志：—（核心，§8.17.2）；已删除实体：—（核心，旧 UI 只显示预告横幅，`components/DeletedKeysPage/DeletedKeysPage.tsx:19`） | `/spend/logs/ui`、`/spend/logs/ui/{id}`、`/spend/logs/session/ui`、`/audit`、DeletedKeysPage、DeletedTeamsPage |
| `mcp-servers` | MCP server：增删改；批量导入；从注册表发现；OpenAPI→MCP 注册；健康状态；提交与审批；toolset；会话列表与终止；用户凭证（OAuth/BYOK）与用户环境变量；语义过滤与工具搜索设置；工具测试（tools/list、call）；网关出站 IP 展示；公开到 hub | §8.10.23 的 `mcp-servers`（含 `:import`、`:test-connection`、`:test-list-tools`、`health`、`pin`、`user-credentials`）、`mcp-catalog/{discover,openapi}`、`mcp-server-submissions`、`mcp-toolsets`、`mcp-sessions`、`mcp-settings`、`network/client-ip`、`system/egress-ips`；数据面 `/mcp-rest/tools/{list,call}` | BYOK：—（核心，旧服务端无授权判定） | `/v1/mcp/server*`、`/v1/mcp/toolset*`、`/v1/mcp/sessions`、`/v1/mcp/discover`、`/v1/mcp/openapi-registry`、`/v1/mcp/network/client-ip`、`/get(update)/mcp_semantic_filter_settings`、`/get(update)/mcp_tool_search_settings`、`/mcp-rest/test/tools/list` |
| `memory` | memory 条目：按 user 或 team 查看、编辑、删除 | `memories`（管理视图）；数据面 `/v1/memory` | — | `/v1/memory*`（`fetchMemoryList`、`createMemory` 等） |
| `model-hub-table` | 管理员视图的 hub：设置模型组、agent、MCP server 是否公开；维护 useful links；hub 介绍；Claude Code 插件启停 | `model-groups/{id}/visibility`、`agents/{id}/visibility`、`mcp-servers/{id}`（`public_listing`）、`hub-settings`、`claude-code-plugins` | — | `/model_group/make_public`、`/model_hub/update_useful_links`、`/v1/agents/make_public`、`/v1/mcp/make_public`、`/claude-code/plugins/*` |
| `model-insights` | 模型使用洞察：按日或按周的请求数、spend、token；top 模型的份额与环比 | `analytics/model-insights` | — | `/model-insights`（`model-insights/_components/modelInsightsData.ts`） |
| `models-and-endpoints` | 模型组与 deployment：增删改、启停；凭证管理；健康检查（手动执行、最新状态、历史）；测试连接；价格目录来源与重载；按组的路由策略（fallback、重试、cooldown、亲和）；智能路由配置、测试与校验；passthrough endpoint；team 模型别名；访问组分配；K8s pod 发现；按模型的 spend | `model-groups`（含 `routing-policy`、`aliases`）、`deployments`（含 `test-connection`、`enable`、`disable`）、`credentials`、`deployments/{id}/health-checks`、`health/latest`、`catalog-versions`、`router-profiles`（含 `test-routing`、`validate`）、`passthrough-endpoints`、`grants`、`access-groups`、`deployments/{id}/k8s-pods`（§8.14.1）、`spend?group_by=resource` | — | `/model/new`、`/model/{x}/update`、`/model/delete`、`/v2/model/info`、`/credentials*`、`/health`、`/health/latest`、`/health/test_connection`、`/auto_router/test_routing`、`/auto_router/validate_complexity_router_config`、`/config/pass_through_endpoint*`、`/model/{id}/kubernetes_pods` |
| `organizations` | 组织：增删改；成员（增、删、改角色）；组织级模型、限额、object 权限；组织下的 team | `organizations`、`organizations/{id}/members`、`grants?grantee_org=` | —（核心，§8.17.2 组织；旧 OrganizationsPanel 的 premium 判断不沿用） | `/organization/new`、`/organization/info`、`/organization/member_*`、`/v2/organization/{id}` |
| `playground` | 交互测试。模式：chat、对比（多模型并排）、agent builder、合规测试、SystemOne/decisions；端点覆盖 chat、responses、messages、images（生成、编辑）、audio（TTS、转写）、embeddings、realtime；可挂 MCP 工具、vector store、guardrail 和 policy | `POST me/playground-keys`；数据面 `/v1/{chat/completions,responses,messages,images/*,audio/*,embeddings,realtime}`、`/v1/mcp-rest/tools/*`；`POST policies/test-pipeline`、`POST guardrails/{id}/test`；decisions 见 §8.23.3（console 为数据面纯客户端，P0-R 已确认） | — | `/v1/chat/completions`、`/v1/responses`、`/v1/messages`、`/v1/images/*`、`/v1/audio/*`、`/v1/embeddings`、`/v1/realtime`、`/v1/decisions`、`/v1/systemone`、`/utils/test_policies_and_guardrails` |
| `policies` | 策略引擎：policy 增删改与版本（草稿、发布、归档）；挂载（作用域）；解析；pipeline 测试；影响评估；模板（列表、LLM 补全 enrich、推荐 suggest、测试） | `policies`、`policies/{id}/versions`、`policies/{id}/status`、`policy-attachments`（含 `estimate-impact`）、`POST policies/resolve`、`POST policies/test-pipeline`、`policy-templates`（含 `enrich`、`suggest`、`test`） | — | `/policies*`、`/policy/templates*`、`/policies/attachments*` |
| `projects` | 项目（team 下一层）：增删改；项目 key；项目模型配额 | `projects`、`keys?project_id=`、`budget-balances?scope_type=project` | `projects`（附录 A.3.12） | `LiteLLM_ProjectTable` 相关 `/project/*` |
| `prompts` | prompt 管理：增删改；版本与环境；dotprompt 导入与转换；外部源同步状态 | `prompts`、`prompts/{id}/versions`、`POST prompts/convert`、`prompt-sources`（含 `sync`） | — | `/prompts*`、`/utils/dotprompt_json_converter` |
| `router-settings` | 全局路由默认值：策略、重试、cooldown、超时、全局 fallback；字段 schema | `routing-defaults`、`meta/routing-fields` | — | `/router/settings`、`/router/fields`、`/config/update` |
| `search-tools` | search tool：增删改；可用 provider 列表；连接测试 | `search-tools`（含 `test`）、`meta/search-providers` | — | `/search_tools*` |
| `skills` | Claude Code 插件市场：注册、启停、删除；托管 skills | `claude-code-plugins`（§8.23.26）；数据面 `/claude-code/marketplace.json`（§8.23.16）；`skills`（§8.23.4） | — | `/claude-code/plugins*`、`/claude-code/marketplace.json` |
| `tag-management` | tag：增删改（LimitPolicy、允许的模型、路由用途）；tag 用量 | `tags`、`spend?scope_type=tag` | — | `/tag/new`、`/tag/update`、`/tag/delete`、`/tag/list`、`/tag/info` |
| `teams` | team：增删改；成员（含批量添加）；成员权限；成员级限额与重置；team 模型与别名；team 级 callback；team 元数据 schema；默认 team 设置；可自助加入的 team；team key；按成员拆分的 spend | `teams`、`teams/{id}/members`（含 `bulk`）、`teams/{id}/member-permissions`、`budget-adjustments`、`tenant-defaults/team`、`teams?joinable=true`、`spend?scope_type=team&group_by=user` | team callback：`scoped_callbacks`；成员预算：**核心**（旧 `team_endpoints.py` 无成员预算的 premium 判定，§8.17.4 表 A 未列；预算属 §8.17.2 核心） | `/team/*`、`/team/{t}/member/{u}/reset_spend`、`/team/{t}/member/{u}/reset_budget`、`/team/permissions_*`、`/team/metadata_schema`、`/get(update)/default_team_settings`、`/team/available`、`/team/spend/by_user` |
| `telemetry` | 产品遥测的开关和报告预览 | 是否实现见附录 A.4（§16.1）；实现时为 §8.23.12 的 `telemetry/settings`、`telemetry/reports` | — | `/telemetry/settings`、`/telemetry/ui_events*`、`/telemetry/reports` |
| `tool-policies` | 工具注册表（MCP 工具与函数工具）：列表、默认策略（允许、拒绝、需审批）；按 key/team 覆盖；工具详情；调用日志；工具 spend | `tools`、`tools/{id}/policy`、`tools/{id}/overrides`、`request-logs?tool=`、`analytics/tools` | — | `/v1/tool/list`、`/v1/tool/policy(/options)`、`/v1/tool/{x}/detail`、`/v1/tool/{x}/logs`、`/v1/tool/{x}/overrides`、`/v1/tool/spend` |
| `transform-request` | 请求转换预览：输入 OpenAI 格式请求与目标模型，展示发往上游的实际请求（URL、头、体，凭证已脱敏），不发送 | 数据面 `POST /v1/utils/transform_request`（附录 A.4.1，用 playground key，需 `transform_debug` 能力） | — | `/utils/transform_request` |
| `ui-theme` | 主题色、logo、favicon | `ui-settings`（`theme`）、`PUT ui-settings/logo`、`PUT ui-settings/favicon` | `ui_customization` | `/get(update)/ui_theme_settings`、`/upload/logo`、`/get_logo_url`、`/get_favicon` |
| `usage` | 用量分析。tab：cost、models、keys、users、mcp、endpoints、errors；实体视图：team、org、tag、customer、agent；user-agent 分析（DAU/WAU/MAU、按用户）；订阅账户（固定费用，与计量 spend 并列显示）；导出 | `spend`、`analytics/requests`、`analytics/errors`、`analytics/user-agents`、`subscription-accounts`、`spend/exports` | 核心（§8.11.8：spend 报表不设 FeatureId） | `/user/daily/activity*`、`/team/daily/activity*`、`/tag/daily/activity*`、`/gateway/daily/activity`、`/gateway/errors/activity`、`/tag/{dau,wau,mau,distinct,summary}`、`/tag/user-agent/per-user-analytics`、`/subscription_accounts/*`、`/customer/*`、`/global/spend/report`（ENT） |
| `users` | 用户：增删改；批量创建与批量更新；角色；邀请；默认内部用户设置；用户详情（key、team、spend） | `users`（含 `bulk-create`、`bulk-update`）、`meta/roles`、`invitations`、`tenant-defaults/user` | 用户数受 limit `max_users` 限制（§8.17.9） | `/user/new`、`/user/update`、`/user/bulk_update`、`/user/delete`、`/user/list`、`/user/available_roles`、`/invitation/new`、`/get(update)/internal_user_settings` |
| `vector-stores` | vector store：登记外部索引或创建托管 store；编辑、删除；RAG 导入；检索测试；凭证 | `vector-stores`（管理注册表）；数据面 `/v1/vector_stores*`、`/v1/rag/ingest`；`credentials` | 托管 vector store：—（核心，§8.17.2） | `/vector_store/*`、`/rag/ingest`、`/v1/indexes` |
| `workflows` | workflow run 列表、详情、事件流与消息 | `workflow-runs`（管理只读视图）；数据面 `/v1/workflows/runs*` | — | `/v1/workflows/runs*` |

**C. 各页共用的 API**：`me`、`GET /ui/v1/config`、`POST /auth/v1/logout`；选择器统一使用资源 list 接口的 `?q=` 前缀搜索与 `fields=` 精简投影（旧 `/user/filter/ui`、`/key/aliases`、`/v2/team/list` 的用途）。

**D. 跨页面组件：Aria 管理助手**（对等旧 `ui/litellm-dashboard/src/components/liteadmin/`：`LiteAdmin.tsx`、`agent.ts`、`operations.ts`、`toolResults.ts`；P0-R R1-c N4，**[设计方决定]**）

- 范围：console 内置的聊天助手，**纯前端**，不新增后端接口。管理调用与其他 console 页面一样以 console 会话调用现有 `/admin/v1` 资源，经各资源自身的 RBAC 判定；数据面 chat（`GET /v1/models` 与 `POST /v1/chat/completions`）使用 `POST /admin/v1/me/playground-keys` 取得的短期 key（§8.25.1，与 playground 同一机制），**不以会话 cookie 调用推理**（§8.1：会话 cookie 与 master_key 都不能调用推理）。旧系统挂在 home 与 usage 页（`HomePage.tsx:11,44`、`UsagePageView.tsx:74`），快捷键 Meta/Ctrl+J，每用户可在浏览器本地关闭（`useDisableLiteAdmin.ts`）；默认模型按正则 `sonnet-5[-.]5` 优先选 anthropic 的 chat 模型（新系统改为从调用者可见模型中选择，可由用户切换）。
- 两种模式：
  - **只读用量问答**：对所有 console 角色开放，属**核心**。工具对应旧 `operations.ts` 的用量类调用（旧 `/user|team|tag/daily/activity/aggregated`、`/spend/logs/ui`、`/global|team|key/spend/report`），新系统映射到 `spend`、`analytics/*`、`request-logs`，可见范围受调用者 RBAC 限制。
  - **管理（变更）模式**：key、team、user、budget 的增删改，映射到 `keys`、`teams`、`users`、`budget-adjustments` 等资源；**每次变更先弹确认卡，用户确认后才执行**，变更写审计（与直接调用 API 相同）。旧系统仅 `premiumUser === true` 且非 view-only 的 proxy admin 可用（`LiteAdmin.tsx:67`）；新系统由 `FeatureId` `console_admin_assistant` 门控（§8.17.4 表 C，未授权退回只读问答），且要求调用者本身具备相应资源的写权限。
- 与另外两件事的边界：不同于外部 Slack 管理 agent 的绑定桥（`liteadmin.py`，不移植，§8.17.4 表 B），也不同于把管理 API 暴露为 MCP 工具的 `admin_mcp`（§8.17.4）。
- 助手自身的 LLM 调用是调用者经该短期 key 发出的普通数据面请求，按 key 所属用户与 team 准入、限流与计费。

#### 8.25.3 控制台验收

- 附录 A.3.11 的每个页面对应一条验收项。验收按上表的"用途与功能"逐项核对，要求能力一致，不要求与旧 UI 外观一致。
- 每个页面都要有端到端用例（Node 侧 Playwright，由 `test_suite` 拉起，与 §11 的 Node SDK 契约测试同一机制）。用例覆盖：有权限、无权限（按钮隐藏，服务端 403）、未授权 license（只允许收窄、禁用、删除，并显示 `license_required`）三种状态。

### 8.26 请求与错误日志

#### 8.26.1 问题与边界

旧 UI 的 Logs 页（`/spend/logs/ui`、`/spend/logs/ui/{request_id}`、`/spend/logs/session/ui`）、错误分析（`/gateway/errors/activity`，见 `litellm/proxy/management_endpoints/request_error_endpoints.py`）、网关活动（`/gateway/daily/activity`、`/global/activity/*`）都需要**逐请求**记录，包括从未创建 billing operation 的请求：认证失败（401）、权限不足（403）、参数错误（400）、限流（429）、硬预算拒绝（402）、持久化不可用（503）。旧系统分别用 `LiteLLM_SpendLogs`、`LiteLLM_ErrorLogs`、`LiteLLM_DailyGatewayRequests`、`LiteLLM_DailyGatewayFailedRequests`、`LiteLLM_DailyRequestErrors` 支撑这些功能（`litellm/proxy/schema.prisma`）。

§8.7 的 `spend_events` 只覆盖产生过 operation 的调用，是财务事实；本节的数据是**运维与审阅数据**。两者边界如下 **[设计方决定]**：

| 维度 | `spend_events` / `spend_rollups`（§8.7） | `request_logs` / `request_rollups`（本节） |
|---|---|---|
| 覆盖 | 每个 billing operation | 每个到达数据面的 HTTP 请求或 WebSocket 会话（推理、MCP、passthrough、A2A），包括被拒绝的请求 |
| 写入 | 同步，位于结算事务内 | 异步、批量、尽力而为，可以丢失（有指标与告警） |
| 金额 | 权威 | 只作展示用的冗余（`cost_display`）。报表、预算和导出**禁止**从这里取金额 |
| 正文 | 不保存 | 按策略可选保存（§8.26.4），加密 |
| 保留 | 按 §8.16 的账本保留期 | 元数据默认 30 天，正文默认不保存 |

管理面写操作由 `audit_log`（§8.9）记录，不进入 `request_logs`。

#### 8.26.2 数据模型

`request_logs`：按 `started_at` **按日**范围分区，主键为 `(started_at, request_id)`。

| 列 | 说明 |
|---|---|
| `request_id` | `req_` + ULID（§4.3） |
| `started_at`、`ended_at`、`duration_ms`、`ttft_ms` | 时间统一用 UTC |
| `instance_id` | 处理请求的实例 |
| `surface` | `inference`、`mcp`、`passthrough`、`a2a`、`realtime` |
| `route_family` | 协议或端点族枚举，例如 `chat`、`messages`、`responses`、`embeddings`、`mcp_tools_call` |
| `http_status`、`outcome` | `outcome` 为 domain 枚举：`success`、`client_cancelled`、`rejected_auth`、`rejected_forbidden`、`rejected_invalid`、`rejected_rate_limit`、`rejected_budget`、`upstream_error`、`gateway_error`、`unavailable` |
| `error_code`、`error_message` | 领域错误码（§6.5）与脱敏后的消息（≤ 2 KiB） |
| `upstream_status` | 最后一次 attempt 的上游状态码 |
| `key_id`、`key_prefix` | 认证成功时写 `key_id`。认证失败时只写调用方提供的前缀（`sk-<prefix8>` 部分，§8.1），**永不**写完整 key 或 hash |
| `org_id`、`team_id`、`project_id`、`user_id`、`service_account_id`、`end_user_id`、`agent_id` | 认证失败时全部为空 |
| `client_ip`（`inet`）、`user_agent`（截断到 256 字节） | 按 §8.21 的可信代理规则解析 |
| `session_id` | 来自 `x-litellm-session-id` 头或 §6.1 的会话识别来源 |
| `tags`（`text[]`） | 生效的 tag |
| `requested_model`（原文，截断）、`requested_group_id`、`served_group_id`、`deployment_id`、`provider` | |
| `attempts`、`fallback_used`、`cache_hit`、`stream` | |
| `usage_summary`（JSONB） | §6.4 的不相交计量字段汇总，包括 `cache_read` 与 `cache_write_*`，供 prompt-caching 分析使用 |
| `cost_display`（`numeric`） | 展示用冗余，来自结算结果；结算未完成时为空 |
| `trace_id` | OTel trace id |
| `mcp_server_id`、`tool_name` | |
| `guardrail_ids`（`uuid[]`）、`guardrail_summary`（JSONB） | 执行过的 guardrail 及各自的决定（pass、block、mask、error）与耗时 |
| `body_stored`、`sample_weight` | 是否保存了正文；被采样时的权重（例如 10 表示每 10 条记录 1 条） |

索引按分区建立：`(org_id, started_at DESC)`、`(team_id, started_at DESC)`、`(key_id, started_at DESC)`、`(user_id, started_at DESC)`、`(session_id)`、`(served_group_id, started_at DESC)`、GIN `(guardrail_ids)`、`(outcome, started_at DESC) WHERE outcome <> 'success'`。

`request_log_bodies`：同样按日分区，主键 `(started_at, request_id)`。列有 `team_id`、`dek_id`、`request_body`（`bytea`，team DEK 加密）、`response_body`（同上）、`upstream_request`（可选，只保存脱敏后的上游请求，供排障）、`truncated`、`redactions`（命中的脱敏规则计数）。正文单独成表，有三个原因：正文的保留期短于元数据；元数据查询不读取大字段；按分区删除正文不影响元数据。

`request_rollups`：按月分区。维度为 `(day, org_id, team_id, project_id, key_id, user_id, end_user_id, agent_id, served_group_id, provider, deployment_id, route_family, http_status, cache_hit)`，使用 `UNIQUE NULLS NOT DISTINCT` 约束。指标为 `requests`、`errors`、`sampled_logs`、`duration_ms_sum`、`ttft_ms_sum`、`ttft_count`、`input_tokens`、`output_tokens`、`cache_read_tokens`、`cache_write_tokens`。认证失败的请求所有租户维度为空，只按 `route_family` 与 `http_status` 计数。客户端 IP 不进入 rollup，以控制基数。

`tool_call_rollups`（日、`mcp_server_id`、`tool_name`、`org_id`、`team_id` → `calls`、`errors`、`duration_ms_sum`）与 `guardrail_rollups`（日、`guardrail_id`、`org_id`、`team_id`、`decision` → `count`、`duration_ms_sum`）分别支撑 tool-policies 与 guardrails-monitor 页。这两张表中的费用一律从 `spend_events`/`spend_rollups` 查询，不在这里冗余。

#### 8.26.3 写入路径 **[设计方决定：直接批量写入，不走 outbox]**

```text
api-http 中间件：入口创建 RequestLogContext（request_id、started_at、client_ip、user_agent）
  ↓ 放入 request extensions；app 管道在各步骤补充字段（principal、路由、attempt、guardrail 结果、usage、结算结果）
响应结束（非流式写完 body、流式结束或中断、WebSocket 关闭）
  ↓ 由 domain 纯函数 classify_outcome() 计算 outcome，执行脱敏、截断、采样判定
ports::request_log::RequestLogSink::try_record(record)   // 非阻塞，永不 await
  ↓ 有界 mpsc（默认容量 50,000）；满则丢弃并计数
infra-postgres RequestLogWriter（每实例 1 个任务）
  ├─ 明细：每 500 ms 或累计 2,000 条，执行一次 INSERT … SELECT FROM UNNEST($1::text[], …)（sqlx::query!，静态 SQL）
  ├─ 正文：在 writer 任务中用 team DEK 加密（DEK 缓存同 §8.13），写入 request_log_bodies
  └─ rollup：在内存中按维度键累加，每 10 s 执行一次 INSERT … ON CONFLICT DO UPDATE SET x = x + EXCLUDED.x
```

- **为什么不用 outbox**：outbox（§8.6、§8.7）用于必须与业务事务同时提交的事件。被拒绝的请求没有业务事务；把日志写进准入或结算事务会增加关键路径上同步复制提交的数据量（§10）。日志丢失不影响财务或授权，所以选择异步、尽力而为的写入。
- **连接与持久性**：writer 使用独立连接池配额 `postgres.pools.logging`（默认 4 个连接），`statement_timeout` 默认 5 s。事务内执行 `SET LOCAL synchronous_commit = off`：这类数据不属于 §4.1 要求同步复制的"已确认提交"，崩溃时可丢失最后不到一秒的数据，换取不占用同步复制带宽。有只读副本时，查询走 `postgres.read_replica_url`（§4.1）。
- **背压与失败**：写入失败时指数退避重试 3 次，仍失败就丢弃这一批，并递增 `litellm_request_log_dropped_total{reason=queue_full|write_failed|shutdown}`。连续失败超过 1 分钟时发出 `request_log_write_failing` 告警事件（§8.22）。rollup 在内存中单独累加，不受明细队列满的影响，所以除实例崩溃外，计数是精确的。
- **停机**：SIGTERM 后，在 `shutdown_grace` 内先刷新 rollup，再刷新明细；超时的部分丢弃并计数（§4.1 的排空规则不适用于日志）。
- **热路径开销**：中间件只做字段收集；脱敏、截断与入队在响应发送**之后**执行，不增加客户端可见时延。§10 的预算表增加一行"请求日志入队"，归为非关键路径。
- **Redis 会话摘要**：CLI statusline 每 300 ms 刷新一次（`litellm/proxy/client/cli/commands/statusline_script.py`），需要会话级的低时延摘要。§4.2 第 10 步异步执行 `HINCRBY`，写入 `lgw:sess_sum:{team}:{session_id}`（requests、cost_display、last_served_model，TTL 24 小时）。这份数据可以丢失，丢失时从 `request_logs` 回源。

#### 8.26.4 采样、正文保留与脱敏

**采样 [设计方决定]**：
- 失败请求（`outcome ≠ success`）**全部**记录。唯一例外是认证失败：认证失败可能来自随机 key 洪泛（§8.1），所以每个实例的认证失败明细限速为默认 50 条/秒，同一客户端 IP 每分钟默认 20 条。超出的只进入 rollup 计数，不写明细。
- 成功请求默认全部记录。组织可以设置 `request_logging.success_sample_rate`（0 到 1）；被采样保留的行写入 `sample_weight`，列表与分析界面按权重提示"采样数据"。rollup 始终是全量。

**正文保留策略**（`settings/request-logging` 中的平台默认值，组织和 team 可以设置更严格的值，不能放宽）：

| 字段 | 取值 | 默认 |
|---|---|---|
| `body_mode` | `none`、`errors_only`、`all` | `none` **[设计方决定]**：隐私优先，与旧系统 `store_prompts_in_spend_logs` 默认关闭一致（`litellm/proxy/spend_tracking/spend_tracking_utils.py`） |
| `body_retention_days` | 1 到平台上限（默认上限 30） | 7 |
| `max_body_bytes` | 请求与响应各自的上限 | 64 KiB（旧系统 `MAX_STRING_LENGTH_PROMPT_IN_DB` 为 2048 个字符，见 `litellm/constants.py`；新默认值放宽，但仍有上限） |
| `redaction` | 内置 secret 规则（复用 `util` 的 `SecretRedactor`）始终开启；可追加正则规则；可选"使用 guardrail 掩码后的版本" | 只开启内置规则 |
| `store_upstream_request` | 是否保存脱敏后的上游请求 | `false` |

硬性规则：
- 认证失败或无 principal 的请求**永不**保存正文。
- 请求头只按白名单保存（`content-type`、`user-agent`、`anthropic-beta`、`openai-beta` 等）。`authorization`、`x-api-key`、`cookie` 以及凭证类头始终剥离。
- guardrail 掩码或拦截过的内容，只保存掩码后的版本，被拦截的输出不保存（与 §8.6 输出拒绝的语义一致）。
- 正文用 team DEK 加密。删除 team 后做 crypto-shred（§6.1），已保存的正文随之不可读。
- 读取正文需要 `request_logs:read_body` 权限，每次读取写一条审计记录（谁、哪个 request_id）。`billing_admin` 默认没有这项权限。

#### 8.26.5 查询 API

| 端点 | 说明 |
|---|---|
| `GET /admin/v1/request-logs` | 必填 `from`、`to`（UTC，跨度 ≤ 31 天，用于分区裁剪）。过滤条件：`org_id`、`team_id`、`project_id`、`key_id`、`user_id`、`end_user_id`、`agent_id`、`model_group_id`、`deployment_id`、`provider`、`route_family`、`outcome`、`http_status`、`session_id`、`tag`、`guardrail_id`、`mcp_server_id`、`tool`、`min_duration_ms`、`request_id_prefix`。按 `(started_at DESC, request_id DESC)` 游标分页，`limit ≤ 200` |
| `GET /admin/v1/request-logs/{request_id}` | 从 ULID 中解出时间，只扫描 ±1 天的分区。返回元数据，附带同一 `request_id` 的 billing operation 与 attempt 列表（`billing_operations`）、`spend_events` 明细、guardrail 决定和 trace 链接 |
| `GET /admin/v1/request-logs/{request_id}/body` | 解密后的正文；正文已过期或未保存时返回 404 |
| `GET /admin/v1/sessions/{session_id}/request-logs` | 会话内全部轮次，必须带时间区间（默认最近 7 天），供 `litellm debug claude` 使用 |
| `POST /admin/v1/request-logs/erasure` | 按 `user_id` 或 `end_user_id` 删除正文，并把明细中的 `user_id`、`end_user_id`、`client_ip`、`user_agent` 置空；分批执行，写审计 |
| `GET /admin/v1/analytics/requests` | 按日的请求数与成功/失败数，可按 `route_family`、`status` 分组（对等 `/gateway/daily/activity`） |
| `GET /admin/v1/analytics/errors` | 失败率时间序列、按状态码的分布、失败最多的 key/team/user/模型组（top 25，对等 `/gateway/errors/activity`） |
| `GET /admin/v1/analytics/cache` | 缓存命中率，按模型组（对等 `/global/activity/cache_hits`） |
| `GET /admin/v1/analytics/model-insights` | 按日或按周的 model_group × provider 指标：`requests`、`successful_requests`、`failed_requests`（来自 `request_rollups`），`spend`、`prompt_tokens`、`completion_tokens`（来自 `spend_rollups`，§9）。返回结构与 `modelInsightsData.ts` 的 `ModelInsightsResponse` 能力对等 |
| `GET /admin/v1/analytics/user-agents` | 按 user-agent 分类的 DAU/WAU/MAU 与按用户的明细（对等 `/tag/{dau,wau,mau,summary}`、`/tag/user-agent/per-user-analytics`）。数据来自 `request_rollups` 的 `user_id`，与 `request_logs.user_agent` 的分类结果。**[设计方决定]** user-agent 分类（claude-code、codex、cursor 等）由 domain 纯函数在写入时完成，结果写入 `route_family` 之外的一个 `client_kind` 维度（加入 `request_rollups` 维度） |
| `GET /admin/v1/analytics/tools`、`/guardrails(/{id})`、`/prompt-caching(/leaky-keys)`、`/overview` | 分别来自 `tool_call_rollups`、`guardrail_rollups`、`request_logs.usage_summary`（cache 写入大于 0 且后续没有读取的 key），以及几张 rollup 的汇总 |

**数据来源规则（CI 用依赖检查固化）**：任何金额都只能从 `spend_rollups`/`spend_events` 读取。`request_logs.cost_display` 只出现在单条日志的详情中，不参与任何聚合。

**可见范围**：platform 角色可见全部；`org_admin` 可见本组织；`team_admin` 可见本团队；`member` 只能看到 `user_id` 等于自己，或 `key_id` 属于自己的记录；认证失败的记录（没有租户）只有 platform 角色可见。

#### 8.26.6 健康历史与部署告警

- `deployment_health_checks`（按月分区，默认保留 90 天）：`check_id`、`deployment_id`、`model_group_id`、`checked_at`、`source`（`probe`，来自 §8.3 主动探活；`manual`；`circuit`，记录熔断器状态迁移）、`status`、`latency_ms`、`error_class`、`error_message`（脱敏）、`checked_by`、`instance_id`。对等旧 `LiteLLM_HealthCheckTable` 与 `/health/history`、`/health/latest`。
- 手动健康检查会真实调用上游并产生费用，所以按 §8.7 创建 operation，费用归属与 §8.3 主动探活相同（全局 deployment 记入 `platform-system` team，组织私有 deployment 记入该组织的 `org-system` team），每个 deployment 每分钟最多执行 1 次。
- 熔断状态迁移（Closed、Open、HalfOpen，§8.3）由执行迁移的实例异步写入一条 `source=circuit` 记录，供 model-insights 与健康页展示。写入失败不影响熔断本身。
- `GET /admin/v1/health/latest` 合并两类数据：每个 deployment 最近一次检查记录，以及 Redis 中当前的熔断状态（`cd:`、`hs:`，§9）。
- **部署告警**（对等 `/health/deployment_warnings`，见 `litellm/proxy/health_endpoints/deployment_warning_endpoints.py`）：告警由 `app::ops` 根据当前状态计算，不存储。例子：授权 30 天或 7 天内到期、Redis 不可用正在降级、某 KEK 尚未分发到全部实例、DEFAULT 分区中有数据、请求日志正在丢弃、开启了 break-glass。管理员可以对单条告警执行忽略或暂停（最多 30 天），状态存入 `system_warning_acks`。

#### 8.26.7 后台任务

日志分区预创建、日志分区清理、组织级短保留、擦除执行四个任务列在 §8.16 的任务表中。

### 8.27 交付物（CLI、部署、扩展）

#### 8.27.1 Rust CLI：`litellm`

**定位**：给最终用户和管理员使用的终端客户端，能力对等旧 `lite` CLI（`litellm/proxy/client/cli/main.py` 中的 `LITE_COMMANDS`）。它是 HTTP 客户端，**只**调用 §8.11 的管理 API、§8.25 的 `/auth/v1`，以及数据面 API，不连接 PG 或 Redis。

**Crate 与依赖规则 [设计方决定]**：
- 新增 `crates/client/`（`litellm-client`）：类型化的 API 客户端。请求和响应类型由 server 导出的 OpenAPI 3.1 在**构建期**生成（`xtask openapi-client`，生成物纳入版本控制，CI 校验与 OpenAPI 一致）。数据面协议类型复用 `litellm-protocol`。它只依赖 `litellm-protocol`、`litellm-util`，以及 reqwest（clippy 禁令规定 reqwest 只在 `infra-http` 构建；client 是唯一例外，理由是 client 不在 server 依赖图中，CI 检查保证这一点，§5.2）。
- 新增 `crates/cli/`（`litellm-cli`，bin 名 `litellm`）：只依赖 `litellm-client`、`litellm-util`。依赖规则见 §5.2：`client`、`cli` 不得依赖 `app`、`infra-*`、`api-http`、`server`，`server` 也不得依赖它们。
- 存储：凭证存 OS keyring（`keyring` crate，macOS Keychain、Windows Credential Manager、Secret Service）。keyring 不可用时退回 `~/.config/litellm/credentials.toml`（权限 0600，启动时检查）。profile 配置存 `~/.config/litellm/config.toml`。

**命令树**（旧命令 → 新命令）：

| 新命令 | 能力 | 调用的 API | 旧来源 |
|---|---|---|---|
| `litellm login [--profile] [--device]`、`logout`、`whoami`、`auth print-token` | 登录。默认 OAuth 2.1 授权码 + PKCE（S256），以公开客户端身份使用 loopback 回调；`--device` 使用 RFC 8628 device code，供无浏览器的 SSH 环境；`logout` 吊销 refresh token | `/.well-known/litellm-cli-auth`、§8.10.12 的 `/register`、`/authorize`、`/token`、`/revoke`、`/oauth/device_authorization`、`me` | `commands/auth.py`、`commands/pkce_login.py` |
| `litellm config get/set/unset`、`--profile`、`--base-url` | 多 gateway、多 profile | 本地 | `commands/config.py` |
| `litellm keys list/get/create/update/rotate/revoke/block/unblock/import` | key 管理；`import` 从 CSV/JSON 批量创建（每行带 `Idempotency-Key`） | `keys` | `commands/keys.py` |
| `litellm models list/get/add/update/delete/import`、`model-groups list` | 模型组与 deployment；`import` 读取与 §8.12 seed 同格式的 TOML | `model-groups`、`deployments` | `commands/models.py`、`model_groups.py` |
| `litellm teams …`、`users …`、`orgs …`、`credentials …` | 租户与凭证 CRUD | 对应资源 | `commands/teams.py`、`users.py`、`credentials.py` |
| `litellm http <METHOD> <path> [--data]` | 用当前登录态直接调用任意管理 API | 任意 | `commands/http.py` |
| `litellm chat [--model]` | 交互式 REPL，支持 `/model`、`/save`、`/load`、`/history`、`/clear`、`/exit`，流式输出 | `/v1/chat/completions`、`GET /v1/models` | `commands/chat.py` |
| `litellm claude\|codex\|opencode\|pi [-- args]` | 用网关作为后端启动对应 agent CLI：签发或复用一把 `integration:<agent>:<host>` key，注入环境变量（Claude Code 用 `ANTHROPIC_BASE_URL`、`ANTHROPIC_AUTH_TOKEN`；Codex 用 provider 配置；pi 写入 `models.json` provider 项，key 以 `$` 引用方式写入），退出时清理临时项 | `POST keys`、`GET /v1/models`（含 `x_litellm` 元数据） | `commands/agents.py`、`pi.py` |
| `litellm configure claude\|codex`、`reconfigure …`、`unconfigure …` | 持久写入 `~/.claude/settings.json`（JSON 合并，写前备份，记录撤销信息）与 `~/.codex/config.toml`（`toml_edit` 保留原格式）；可选安装 statusline 与 Codex Stop hook；`unconfigure` 按记录还原 | `POST keys`、`GET /v1/models` | `commands/configure*.py`、`claude_settings.py`、`codex_settings.py` |
| `litellm up` / `down` | 临时把 Claude Code 路由到网关：备份并修改 settings，收到信号或退出时还原；`down` 处理崩溃后的残留 | 同上 | `commands/up.py` |
| `litellm statusline [--claude\|--codex-hook]` | 由 Claude Code 的 `statusLine` 和 Codex 的 Stop hook 调用：从 stdin 读取 JSON，输出路由到的模型、本会话请求数与费用。结果缓存在磁盘，每个会话按 TTL 最多请求一次网关，缓存只保存网关的回答，不保存 key。**[设计方决定]** 旧实现把一个独立 Python 脚本复制到 `~/.litellm/statusline.py`；新实现直接调用 `litellm` 二进制，启动时间为毫秒级，满足约 300 ms 的刷新间隔 | `GET /v1/sessions/{session_id}/summary`（数据面，key 认证，只返回该 key owner 的会话；数据来自 §8.26.3 的 Redis 会话摘要） | `commands/statusline_script.py`（`/auto_router/session`） |
| `litellm debug claude <session_id> [--out]`、`debug install-claude-command` | 拉取会话的全部轮次，以及失败轮次与最近几轮的正文（需要 `request_logs:read_body`，没有该权限时只输出元数据），生成一份 Markdown 报告；`install-claude-command` 写入 Claude Code 的 slash command 文件 | `sessions/{id}/request-logs`、`request-logs/{id}/body` | `commands/debug.py`（`/spend/logs/session/ui`） |
| `litellm admin kek status\|rotate` | KEK 轮换的状态查询与触发（§8.13） | `system/instances`、`system/kek`（新增：GET 状态，POST 启动 rewrap） | `commands/encryption.py`（`/credentials/migrate-encryption`） |
| `litellm autoroute configure` | 在网关上创建或更新 `router-profiles`，再通过 `litellm up --model <profile>` 使用 | `router-profiles` | `commands/autoroute/*` |
| `litellm completion <shell>` | shell 补全脚本 | 本地 | — |

**`autoroute start/stop` 不对等 [设计方决定]**：旧命令在本机拉起一个临时 Python proxy 进程（`commands/autoroute/process.py`）。新 server 依赖 PG 与 Redis（§4.1），不能作为无依赖的临时进程运行。等价做法是在网关上配置智能路由（`router-profiles`），本地只修改 Claude Code 配置。需要本地试用时使用 §8.27.4 的 `deploy/compose/`。附录 A.4 记为"由网关侧 router profile 取代"。

**CLI 授权服务器（服务端，`app::identity`）**：CLI 与 MCP 客户端使用**同一个**网关授权服务器（§8.10.12），不另建第二套 OAuth 实现：
- discovery 文档 `/.well-known/litellm-cli-auth`，字段沿用旧契约的语义：`contract_version`、`issuer`、各 endpoint、`code_challenge_methods_supported=["S256"]`。这样其他语言的客户端只凭该文档就能完成登录。
- 客户端注册写 `oauth_clients`（CLI 只允许 loopback redirect），授权码流程强制 S256 PKCE；无浏览器环境用 `/oauth/device_authorization`（RFC 8628）。浏览器授权页复用控制台会话（本地密码、OIDC、SAML），并显示同意页（客户端名称、请求的 scope）。
- 令牌格式与 §8.10.12 相同：access token 为 EdDSA 签名 JWT（CLI 客户端 TTL 15 分钟），每次请求按 §8.1 重新加载用户与授权；refresh token 为不透明随机值，hash 存 `oauth_grants`，CLI 客户端 TTL 30 天，每次刷新轮换（检测到复用即吊销整个 family）。令牌代表"用户经由 CLI"，scope 为 `admin:read`、`admin:write`、`mcp`。**令牌不能调用推理**：推理一律使用 virtual key，CLI 在 `configure`、`up` 等流程中用 access token 为用户创建专用 key（`api_keys.origin = cli_login`）。
- 吊销用户、禁用用户或用户主动 `logout` 时，吊销其全部 grant（§6.1 的级联矩阵）。

#### 8.27.2 VS Code 扩展 **[设计方决定：重写，针对新 API]**

旧扩展（`vscode-extension/`，TypeScript）把网关注册为 VS Code 的 language model provider：模型列表来自 `/model_group/info`，请求走流式 `/v1/chat/completions`，显示每个模型的价格、上下文上限和可选的 reasoning effort。它不含 Python，能力有价值，而且改写量小，所以重写。

- 位置：`clients/vscode/`（TS，Node 构建，符合 §2.4：Node 只用于 console 与客户端构建）。
- 模型列表改为数据面的 `GET /v1/models`。**[设计方决定]** `/v1/models` 与 `/v1/models/{id}` 的每个条目增加扩展对象 `x_litellm`：`mode`、`max_input_tokens`、`max_output_tokens`、`input_cost_per_mtok`、`output_cost_per_mtok`、`supported_reasoning_efforts`、`capabilities`（来自 §8.8 的模型目录与价格覆盖，按调用方 principal 过滤）。OpenAI SDK 会忽略未知字段，所以不破坏协议兼容。CLI 的 `claude`、`codex`、`pi` 命令也用这个字段。
- 验收：VS Code 扩展测试（`@vscode/test-electron`）由 `test_suite` 以子进程方式拉起，与 Node SDK 契约测试相同。

#### 8.27.3 Terraform provider **[设计方决定：重写，针对 /admin/v1]**

旧 provider（`terraform/provider/`，Go）覆盖约 25 类 resource 与 18 类 data source（`resource_key`、`resource_team`、`resource_model`、`resource_mcp_server`、`resource_guardrail`、`resource_prompt`、`resource_access_group`、`resource_jwt_key_mapping`、`resource_project`、`resource_vector_store` 等，见 `terraform/provider/litellm/`）。IaC 是平台团队的核心使用方式，§8.12 的 seed TOML 只在首次启动时导入一次，替代不了持续的声明式管理，所以重写。

- 位置：`clients/terraform-provider-litellm/`，Go 语言，使用 `terraform-plugin-framework`。Terraform 插件协议的成熟实现只有 Go，这是 §2.4 之外唯一新增的语言，零 Python 不受影响。
- 资源映射：每个 resource 对应 §8.11 的一个资源，用 `version` 加 `If-Match` 实现乐观并发，用 `Idempotency-Key` 保证创建幂等。`litellm_key` 的明文只在创建时写入 state（标记 sensitive），之后不可读，与 §8.11 的签发规则一致。旧 provider 中 `key_block`、`team_block`、`*_member_add` 这类"动作型资源"改为对应资源上的属性（`blocked = true`、`members` 块）。
- 认证：provider 使用 ServiceAccount key（带 `admin:write` scope，§6.1）。
- 验收：Terraform acceptance tests 由 `test_suite` 以子进程方式运行（`go test` 对接 testcontainers 中的网关），保持 `cargo test --test test_suite` 为唯一入口。
- **部署用 Terraform 模块**（`terraform/litellm/{aws,gcp}`，旧版把 gateway、backend、UI 拆成三个容器）：重写到 `deploy/terraform/{aws,gcp}/`，只部署单一 `litellm-server` 镜像，按 `--role` 可选拆成 data-plane 与 admin 两组服务；保留旧模块的托管 PG（Aurora、Cloud SQL）、Redis（ElastiCache、Memorystore）、负载均衡、IAM 与 secret；**删除**迁移任务（§9 不使用迁移机制），改为 `db-init` 一次性任务（见 §8.27.4）。

#### 8.27.4 部署产物（`deploy/`）**[设计方决定]**

目录结构见 §5.1（`deploy/`、`clients/`）。

- **镜像**：最终基础镜像为 `gcr.io/distroless/cc-debian12:nonroot`（需要 glibc，因为依赖 TLS 和 tokenizer）。镜像内只有 `litellm-server`（console 静态资源已经编译进二进制）、CA 证书与 tzdata。以非 root 用户运行，文件系统只读。`xtask zero-python` 扫描镜像（§2.4）。多架构：`linux/amd64`、`linux/arm64`。MCP stdio、harness 与 code interpreter 的执行环境不放进网关镜像，由 sandbox-runner 及其执行镜像承担（§8.10.13）；执行镜像中的用户工作负载不受网关零 Python 约束（§2.4）。
- **Schema 初始化**：`litellm-server db init` 子命令只在**空库**上应用编译期内嵌的 `schema.sql` 并写入 `schema_meta`。库非空时拒绝执行，并提示按 §9 的 DDL 流程操作。Helm 中对应一个 `db-init` Job（`helm.sh/hook: pre-install`），只在首次安装时运行；**升级不运行任何 DDL**。这样既替代了旧的 `migrations-job.yaml`，又没有引入迁移机制。
- **Helm chart**（替代 `helm/litellm-helm/` 与 `helm/litellm/`）：包含 Deployment（可按 role 拆成两个）、Service、Ingress 或 Gateway API、HPA、KEDA（可选，按 §8.9 的并发指标伸缩）、PDB、ServiceAccount（IRSA、Workload Identity）、ConfigMap（引导 TOML）、Secret 引用（DSN、KEK、license）、ServiceMonitor、PrometheusRule（§8.9 的 SLO 告警规则随 chart 交付）、NetworkPolicy。`terminationGracePeriodSeconds` 必须大于 `shutdown_grace`（chart 用 schema 校验）。删除 `liteadmin.yaml`（[ENT] 镜像能力由 console 取代）与 `migrations-job.yaml`。chart 测试使用 `helm template` 输出加 `kubeconform` 校验，由 `test_suite` 调用。
- **Homebrew**：tap formula 下载 GitHub Release 中预编译的 `litellm` CLI 二进制（macOS arm64/x86_64、Linux），按 SHA-256 校验。不再像旧 formula（`packaging/homebrew/lite.rb`）那样在安装时从 PyPI 解析 Python 依赖。命令名从 `lite` 改为 `litellm`；**[设计方决定，经用户授权代决 2026-11-01]** 额外提供 `lite` 别名（同一二进制的符号链接），保持旧 CLI 入口习惯。
- **发布**：GitHub Release 提供 CLI 的静态二进制（Linux musl、macOS、Windows）、server 镜像、chart（OCI registry）、VS Code `.vsix`、Terraform provider（Terraform Registry 签名发布）。`litellm-client` 的发布与稳定性承诺见 §2.2。

## 9. 数据模型（`scripts/schema.sql` 概要）

| 表 | 说明 |
|---|---|
| `organizations`、`teams`、`users`、`memberships`、`api_keys`、`end_users`、`tags` | 租户与身份；`limit_policy` 列为 JSONB（由 domain 校验结构）；`logging_policy` JSONB（org/team/key，§8.19.8）；`guardrails` 数组（org/team/project/key/model_group 的实体挂载，§8.20.3）；teams/api_keys/users/projects 另有 `policies`、`allowed_prompts`、`allowed_plugins`、`allowed_search_tools`、`allowed_harnesses`、`priority_class`（§8.23）；`organizations` 增加 `allowed_cidrs`、`auth_policy`；`users` 增加 `home_org_id`、`password_hash`、`password_changed_at`、`session_epoch`、`status`（`active`/`disabled`/`scim_deactivated`）、`managed_by_provider_id`、`platform_role_granted_by_provider_id`（仅 IdP 角色同步授予的平台角色有值，且要求 `platform_role` 非空）、`display_name`（SSO webhook 返回的显示名，1 至 128 字符），**不再有 `users.idp_subject`**（身份链接统一在 `user_identities`，`(provider_id, subject)` 唯一）；`memberships` 增加 `granted_by_provider_id`；`teams` 增加 `managed_by_provider_id`、`scim_detached_at`（§8.21）；上述四个 provider 列的外键在 `identity_providers` 建表之后补加 |
| `api_keys` 签发约束 | 已签发记录必须有 hash/prefix 与 `issued_at`，未签发的 pending_claim 及其 expired/revoked 记录均为空（CHECK 以 `issued_at IS NULL` 区分），含 predecessor_key_id、claim_expires_at、`block_reasons`，每个前任最多一条 pending_claim 记录；另有 `kind`（`standard`/`sandbox_session`（带 `sandbox_instance_id`）/`oauth_session`（带 `oauth_grant_id`））、`origin`（`manual`/`cli_login`/`jwt_mapping`）、`agent_id`、`allowed_cidrs`、`allowed_routes`（P6，D44，key 级 IP 白名单与路由 ACL，`NULL` 表示未配置该层）、`limit_policy_template_id`（§6.1） |
| `model_groups`、`deployments`、`model_price_overrides` | 路由与定价；`owner_org` 可空，唯一约束 `(owner_org, name)`（用 `NULLS NOT DISTINCT`）；`model_groups` 增加 `kind`（exact/wildcard）、`allow`/`deny`、`unknown_model_policy`、`discover`（§8.4.2）、`router_profile_id`、`public`、`routing_preferences`（§8.23.17、§8.24）；`deployments` 增加 `endpoint`（带类型 JSONB：`Url`/`K8sService`，§8.14.1）、`protocol`/variant、`extra_endpoints`、`params_remove`、`forward_headers`、`clientside_credentials`、`client_api_versions`、`prompt_template`、`webrtc_allowed`、`subscription_account_id`、`lar1_type` |
| `credentials` | 加密凭证及 owner_org、`owner_user_id`（用户自有凭证）、allowed_provider、allowed_origins、`credential_kind`（§8.13，P6 增加 `identity_secret` 与 `saml_sp_keypair`，D34），跨组织引用规则见 §6.3 |
| `mcp_servers` | MCP 定义（全部列见 §8.10.4）；`owner_org` 可空，含 `approval_status`、`public_listing`、`config_version` |
| `grants` | 全局资源 → org/team/project 的使用授权；每种可授予资源一个可空外键列（全部列见 §6.1）+ `CHECK (num_nonnulls(...) = 1)`，grantee 同理（`org_id`、`team_id`、`project_id`），由外键保证引用完整性 |
| `responses` | 不分区表保证 id 全局唯一，含 expires_at 索引，对 completed/failed/incomplete/cancelled 的已删除或到期资源分批物理清理，含 owner_user_id、key_id、origin_deployment_id、`protocol`（responses/interactions）；background 资源在生成期间就有行：`background`、`status` 含 `queued`/`in_progress`/`cancelled`、`cancel_requested_at`（§8.18.4） |
| `response_items` | `(team_id, content_hash)` 主键，加密的 item 正文与 `created_at`（按 mark-and-sweep 回收，不维护引用计数，§8.15） |
| `team_deks` | team 级 DEK（被 KEK 包裹），用于 Responses 正文与 L2 缓存加密 |
| `idempotency_keys` | `(principal_id, key)` 唯一，请求摘要、完成标志、资源 id、过期时间，只有不含 secret 的普通响应可保存并重放，密钥签发按 §8.11 处理 |
| `config_revision` | 每个作用域一行（`global` + 每个组织），事务递增，随影响快照或 Principal 的变更同事务更新（§8.12） |
| `catalog_versions` | 价格目录版本、内容 hash、**完整压缩内容**、费用上界规则表、全部生效 provider spec 的 `(id, spec_hash, 内容)`（§7.4.3）、`doc_kind`（价格目录 / beta header 目录）、来源、是否 active（§8.8） |
| `price_override_versions` | 价格覆盖、MCP 工具价格与 `cost_adjustments` 的不可变版本行，`overrides_revision` 指向它（§8.8） |
| `mcp_tool_prices` | MCP 工具单价的当前配置（§8.10） |
| `spend_exports`、`spend_export_chunks` | 导出任务状态与分块产物（§8.11） |
| `schema_meta` | `schema.sql` 内容 hash（§8.12） |
| `job_runs` | 后台任务最近执行记录与 `leader_epoch`（§8.16） |
| `instance_heartbeats` | 实例 id、role、已加载的 kek_ids、快照 revision、最近心跳（§8.13、§8.7） |
| `kek_state` | **实现期回写（P1，计划 D15、D16）**：单行（`id = 1`），`active_kek_id`、`target_kek_id`、`phase`（`idle`/`waiting_for_instances`/`rewrapping`，CHECK 约束各阶段的 target 取值）；active KEK 的唯一权威，首次以引导配置 `[[kek]]` 第一项初始化，切换随 `global` revision 传播（§8.13） |
| `seed_imports` | **实现期回写（P1，计划 D15、D27）**：`seed_sha256` 主键、`instance_id`、`imported_at`；seed 只在该表为空时导入，之后出现不同 hash 只告警不导入（§8.12） |
| `plugins`、`plugin_consents` | 管道插件实例配置（`owner_org` 可空、启用、顺序、参数）与组织对全局插件、全局集成、全局 guardrail 的同意记录（含同意的数据类别，§8.6、§8.20.9） |
| `service_accounts` | ServiceAccount 实体（§6.1） |
| `org_end_user_quota` | 每组织一行，EndUser 计数（§6.1、§8.2） |
| `billing_operations` | 不分区，operation_id 主键，唯一 `(request_id, attempt_index, part_index, slot)`，含 `slot`、`role`、`parent_operation_id`、`charge_policy`、`async_job_id`、`session_id`、settlement_basis、response_saved、租约 generation、终态，以及 `(state, dispatched_at)` 索引（挂起检测，§8.22.2）；超过围栏期限的记录移入 `billing_operations_archive`（按月分区，§8.7.1） |
| `billing_resolutions` | 人工核对记录：operation_id、依据、证据、操作人、前后金额（§8.7.1） |
| `budget_accounts` | 按 scope、可选 `(resource_kind, resource_id)`、period_type、period_start 唯一，保存 settled、reserved、`adjustments`（§8.11.3，可用额度 = hard_limit − settled − reserved + adjustments）、策略版本；scope 含 key、team、membership、org、project、end_user、tag、`agent_session`、`shadow_eval_job`，resource_kind 按 §6.4 |
| `budget_reservations` | (operation_id, account_id) 主键，保存费用上界及结算状态 |
| `spend_events` | 按固定 event_at 月分区，主键 (event_at, event_id)，通过 operation 终态保证全局幂等；含 `role`、`origin`、`slot`、`parent_operation_id`、`parent_request_id`、`resource_kind`/`resource_id`（含 `mcp_tool`、`server_id`）、`charge_policy`、`controls_used`、`credential_source`、`routing_decision` JSONB、`baseline_cost`、`list_cost`、`free_units`、`prompt_version_id`、`prompt_content_hash`、`agent_actor_id`/`agent_target_id`/`agent_billing_id`，tags 上的分区 GIN 索引；补价事件为 `spend_adjustment` 类型（§8.4.2.3） |
| `spend_rollups` | (scope_type, scope_id, period_type, period_start, resource_kind, resource_id, provider) 主键的聚合；scope_type 含 `agent`、`project`、`end_user`；另有 `input_tokens`、`output_tokens`、`cache_read_tokens`、`cache_write_tokens`、`requests`、`metered_only_cost` 汇总列，在结算事务中同一次 UPSERT 更新 |
| `event_outbox` | 业务事务写入的已提交事件（§8.19.3），event_id 唯一，含 `org_id`、`team_id`、`payload_ref`、`created_seq`、可空 `dedup_key`（唯一部分索引，覆盖软预算告警等去重）；`feature_id` 与 `deferred_unlicensed` 状态（§8.17.13）**在 P6 没有落地**，随 P8 的首个受控集成加入（D26）；P6 只把 `kind` 取值增加 `license` 与 `identity`；由排序器搬入 `event_log` 后删除 |
| `audit_log` | 管理审计（含 `license.*`、SCIM、身份与正文读取审计事件） |
| `projects` | 项目（team 与 key 之间的层级，对等旧系统 project 能力，含项目模型配额） |
| `provider_conversations` | 透传给 provider 的 conversation 归属：conversation_id、team、owner、credential、创建时间（§8.18.4.6） |
| `managed_resources`、`managed_resource_bindings` | 托管资源（随机网关 id、kind、parent_id、team、owner、state、placement、min_bindings、purpose、bytes、过期时间）与 1:N 的 deployment 绑定（加密的 provider 资源 id、绑定状态、重试次数，§8.18.7） |
| `prompts`、`prompt_versions` | prompt 管理（`source_kind`、`source_config`、`tracked_refs`、`content_hash`、`origin`，§8.23.1） |
| `policies`、`policy_attachments` | 策略引擎：版本状态机（draft/published/production，每个名字最多一个 production）、`parent_version_id`、`inherit`、`guardrails_add/remove`、CEL `condition`、`pipeline` JSONB；附件含 scope、teams、keys、models、tags、`priority`、`is_default`、`scope_orgs`（§8.20.3、§8.23.2） |
| `guardrail_configs` | guardrail 实例：driver、group_name、modes、params、credential_ref、default_on、enforced、priority、run_in_parallel、scan_raw_request、stream_policy、on_unreachable、on_error、timeout_ms、num_retries、price_override、in_spend、owner_org、提交者 team_id、status（active/pending_review/rejected）与审批字段（§8.20.1） |
| `alert_routes`、`alert_channels` | 告警路由（alert_type 或 `*`、scope、min_level、`alert_channel_id`、CEL filter、digest_interval）与渠道实例（kind、owner_org、config、credential_ref，§8.22.3） |
| `identity_providers`、`idp_role_mappings`、`org_email_domains`、`user_identities`、`scim_tokens`、`scim_external_ids`、`scim_groups`、`scim_group_members`、`scim_group_links`、`scim_change_guard`、`jwt_key_mappings`、`platform_settings` | 身份提供方（`credential_id` 与 `aux_credential_id` 两列引用 `credentials`，D34）与角色映射、域名认领、身份链接、SCIM 凭证、SCIM 组与成员（D43）与熔断（D42）、JWT→key 映射、平台认证设置（列定义见 §8.21 各节） |
| `passthrough_endpoints` | 配置定义的透传端点：path、target、注入头的 credential 引用、`auth`、`cost_per_request`、`max_cost_per_request`、用量解析器、body 上限、是否允许流式（§8.18.9） |
| `deployment_identity`、`licenses`、`license_revocations`、`license_clock`、`license_state`、`license_usage` | 部署标识（install_id）、授权信封原文、签名吊销列表、时钟高水位、评估状态展示、limits 计数（§8.17.6–§8.17.9） |
| `ui_sessions` | 不建表，放 Redis |

**实现期回写（P2，计划 Task 7、Task 13 的 DDL，D4、D9、D14、D15、D19、D21、D22、D23、D29、D30、R4、R8、R9、PF6、PF10；以 `scripts/schema.sql` 为准）** **[设计方决定]**：

| 表 / 列 | P2 落地的定义 |
|---|---|
| `organizations` | 新列 `is_system`、`end_user_auto_create`（默认 true）、`end_user_cap`（默认 100 000，≥ 0）、`end_user_default_policy`（jsonb，空 = 不限）；`AFTER INSERT` 触发器同时创建该组织的 `config_revision` 行与 `org_end_user_quota` 行（D15） |
| `teams` | 新列 `allowed_tags`、`default_tags`、`end_user_sources`（默认 `{header,body_user}`）、`priority_class`、`is_system`、`ptu_share`（`0 < x ≤ 1`）；`UNIQUE (id, org_id)` 作为复合外键目标（PF10） |
| `users`、`memberships`、`projects`、`service_accounts`、`tags` | P2 建立：`users.status`（active/disabled/scim_deactivated）、`platform_role`（platform_admin/platform_viewer/billing_admin）、`home_org_id`、`session_epoch`；`memberships` 的角色与 team/project 一致性由 CHECK 保证，`UNIQUE NULLS NOT DISTINCT (user_id, org_id, team_id, project_id)`，带成员级 `limit_policy`；`projects`、`memberships`、`service_accounts` 以 `(team_id, org_id)` 复合外键引用 team；`tags` 的名字在组织内的存活行中唯一 |
| `end_users` / `org_end_user_quota` | `end_users(id, org_id, external_id（1..512 字符）, limit_policy（NULL = 继承组织默认）, blocked, created_at, version)`，`UNIQUE (org_id, external_id)`；`org_end_user_quota(org_id, used ≥ 0)` 由组织插入触发器建行（D15） |
| `api_keys` | 签发与轮换列：`key_hash`（32 字节，`UNIQUE`）、`key_prefix`（8 个 base62 字符）、`issued_at`、`owner_user_id` / `owner_service_account_id`（恰好一个）、`bound_role`（仅 ServiceAccount key）、`project_id`（须在该 key 的 team 内）、`scopes`、`allowed_models`、`allowed_tags`、`default_tags`、`end_user_sources`、`limit_policy`、`priority_class`、`kind`、`origin`、`expires_at`、`predecessor_key_id`（同 team 与 org）、`claim_expires_at`、`grace_until`、`rotation_interval_s`、`next_rotation_at`、`block_reasons`；每个前任最多一条 pending_claim（部分唯一索引）；key 生命周期的四个到期时刻各一个部分索引 |
| `model_groups` | 新列 `aliases`、`admission`（jsonb，domain `GroupAdmission`，D14）、`deleted_at`；`(owner_org, name)` 唯一改为只在存活行中成立的部分唯一索引（R4） |
| `deployments` | 新列 `admin_state`（enabled/disabled）、`rpm`、`tpm`（可空，> 0）、`ptu_count`（> 0）、`cost_per_ptu_per_hour`（≥ 0）、`deleted_at`（R4） |
| `grants` | P2 只有 `model_group_id` 资源列与 `org_id`/`team_id`/`project_id` 被授予列，两个 `num_nonnulls` CHECK 与 `UNIQUE NULLS NOT DISTINCT`；其余资源列随资源表逐阶段加入（D19） |
| `audit_log` | P2 列：`id`、`at`（`clock_timestamp()`）、`actor_kind`（user/key/master_key/system）、`actor_id`、`action`、`target_kind`、`target_id`、`org_id`、`details` jsonb；索引 `(org_id, at)`；不含 secret 明文 |
| `bootstrap_state` | 单行表 `(id = 1, initialized_at, initialized_by_user_id → users)`，行不存在 = `uninitialized`（D29，§8.1） |
| `billing_operations` | P2 列另有 `origin`、`attached_role`、`settlement_contract`、`resolved_by_resolution`、`catalog_version_id`、`overrides_revision`、`upper_bound`、`bound_units`、`period_anchor`、`event_id`、`event_at`、`lease_owner`/`lease_generation`/`lease_until`、`dispatched_at`、`terminal_at`、`settled_amount`、`evidence`；`membership_id` 与 `tag_ids`（与 `tags` 逐项对应，`cardinality` 相等）：**结算的 membership 与 tag rollup 只从 operation 行取归属，tag rollup 以 `TagId` 为 `scope_id`**（名字只在组织内唯一，D22）；`(team_id, org_id)` 复合外键；部分索引 `lease_until`（reserved/dispatched）、`event_at`（未终态，分区清理下限与 G9 查询）、`terminal_at`（终态，归档候选） |
| `billing_operations_archive` | 按 `request_month`（`request_id` ULID 时间戳所在 UTC 月）RANGE 分区并有 DEFAULT 分区，主键 `(request_month, operation_id)`，唯一 `(request_month, request_id, attempt_index, part_index, slot)`（D23） |
| `billing_operation_tombstones` | 不分区，`operation_id` 主键、`request_month`、`final_state`（settled/cancelled）、`settled_amount`；与归档同事务写入，结算/证据提交在主表未命中时以主键查它（R9，§8.7.1） |
| `billing_resolutions` | 新增 `decision`（settled/not_executed）、`verified_amount`（仅 settled）、`amount_before`/`amount_after`；`actor_user_id NOT NULL`；不对 operation 建外键（归档后核对记录永久保留） |
| `budget_accounts` | `id` = domain `account_id`（D4）；新列 `hard_limit`、`soft_limit`、`policy_version`（D5）；`scope_kind` CHECK 为 key、project、team、membership、org、end_user、tag、model_group、agent_session、mcp_server、shadow_eval_job；`period_type` 为 day/week/month/total |
| `budget_adjustments` | `amount > 0`、`reason` 1..1000 字符、`actor_user_id`（§8.11.3） |
| `billing_backlog` | `(org_id, deployment_id)` 主键、`uncertain_count ≥ 0`，在进入/离开 uncertain 的同一事务中增减（D9，§8.7） |
| `deployment_contract_pauses` | `deployment_id` 主键（→ deployments）、`operation_id`、`meters` jsonb、`paused_at`；超出契约上界的结算写入，暂停该 deployment 的硬预算准入（R8，§8.2） |
| `spend_events` | P2 列另有 `status`（settled/resolved）、`price_missing`、`cost_breakdown`、`detail`、`evidence`；月分区 + DEFAULT（D23） |
| `spend_rollups` | P2 的 `scope_type` 为 key、team、org、project、membership、end_user、tag（每个生效 tag 一行）；`period_type` 为 day 与 month；`provider NOT NULL`；一次结算的全部行按主键序在一条 `INSERT … ON CONFLICT DO UPDATE` 中写入（D22） |
| `event_outbox` | P2 列与 kind 清单见 §8.19.3、§8.19.4（D21） |
| `idempotency_keys` | `(principal_id, key)` 主键、`request_sha256`、`completed`、`resource_id`、`response`、`expires_at`（D28，§8.11.3） |

**端点族、托管资源与异步作业（§8.18）**

| 表 | 说明 |
|---|---|
| `async_jobs` | 网关作业 id（同时是托管资源 id）、kind、operation_id（唯一）、team、owner、deployment、加密的 `provider_job_ref`、state、`next_poll_at`、`poll_owner`、`poll_generation`、`poll_lease_until`、`deadline_at`、`cancel_requested_at`、`last_error`（§8.18.6.1） |
| `batch_input_bounds` | batch 输入文件按模型组聚合的数量上界（行数、输入/输出 token、图片单元），与文件托管资源同事务写入（§8.18.6.4） |
| `enqueued_token_reservations` | batch 已排队 token 额度的预留：operation_id、scope、amount、状态，作业终态在结算事务中释放（附录 A.3.3） |
| `response_events` | background Responses 的已下发事件：`(response_id, seq)`、event_type、加密 payload、created_at（§8.18.4.1） |
| `free_quota_counters` | 免费额度计数：`(credential_id, shared_group, period_start)` 主键、used，在结算事务中更新（§6.4、§8.23.9） |
| `discovered_models` | 通配 group 的模型发现结果：deployment、模型 id、首次/最近出现时间（§8.4.2.4） |

**MCP（§8.10）**

| 表 | 说明 |
|---|---|
| `mcp_server_health` | 健康状态，不触发 `config_revision` |
| `mcp_stdio_specs` | stdio 规格（不可变版本），仅全局 |
| `mcp_openapi_specs` | OpenAPI 规格内容与来源 |
| `mcp_pinned_catalogs` | pin 的工具描述与 schema |
| `mcp_tools` | 工具身份（计费维度、工具注册表中 MCP 来源工具的身份） |
| `mcp_toolsets`、`mcp_toolset_tools` | toolset |
| `mcp_permissions` | 各主体的 MCP 权限（`access_groups[]` 引用 §8.11.2 的 `access_groups`） |
| `mcp_oauth_clients` | 上游 OAuth client（静态配置或 DCR 结果），加密 |
| `mcp_user_credentials`、`mcp_user_variables`、`mcp_sso_assertions` | 按用户 BYOK key 与 OAuth token、按用户变量、token exchange 的 subject 来源，组织 DEK 加密 |
| `oauth_clients`、`oauth_grants` | 网关授权服务器的下游 client 注册（DCR/CIMD，CLI 与 MCP 客户端共用）与授权记录（refresh token 摘要、family、client、subject、scopes、过期、撤销状态，§8.10.12、§8.27.1） |
| `mcp_catalog_snapshots` | server 的工具清单 hash、pinned 签名、扫描签名（MCP 告警去重，§8.22.2） |
| `sandbox.instances`、`sandbox.leases`（schema `sandbox`） | sandbox-runner 自有，独立 DB 角色，网关只有只读视图（§8.10.13） |

**集成、guardrail 与告警（§8.19、§8.20、§8.22）**

| 表 | 说明 |
|---|---|
| `event_log`、`event_log_watermark` | 排序后的事件日志（`event_day` 日分区、`seq`、主键 `(event_day, seq)`、索引 `(seq)` 与 `(org_id, seq)`）与单写者水位 |
| `event_payloads` | 事件正文（team DEK 加密、redaction 版本、expires_at），日分区 |
| `integrations`、`integration_cursors`、`integration_dlq`、`integration_gaps` | 集成实例（scope、kind、config 只存 credential 引用）、每目的地游标与租约、死信、因保留期跳过的区间 |
| `export_runs` | FinOps 周期导出运行记录，`(integration_id, window_start)` 唯一 |
| `guardrail_results` | 每次 guardrail 执行结果（月分区，不含命中原文） |
| `guardrail_rollups` | `(day, guardrail_id 或 policy_id, org_id, team_id, decision)` 的计数、时延与分数汇总，由请求日志写入器与 `guardrail_logging` 消费者累加（§8.20、§8.26.2） |
| `content_filter_lists` | 上传的 blocked words 与类别文件 |
| `alert_state`、`alert_silences`、`alert_deliveries`、`alert_detector_state` | 告警去重状态、静默、投递记录、检测任务水位 |
| `email_event_settings` | 每组织（null 为平台默认）的事件邮件开关与模板 |

**平台功能与智能路由（§8.23、§8.24）**

| 表 | 说明 |
|---|---|
| `skills`、`blobs` | skills 资源；`blobs` 为通用分块加密 blob（skill 归档、UI logo） |
| `memories` | `(org_id, key)` 唯一，value 加密 |
| `sandbox_profiles`、`sandbox_tools`、`harness_sessions` | sandbox profile、code interpreter 工具配置、harness 会话（§8.23.6） |
| `agents`、`agent_identities`、`retired_agent_identities`、`retired_agents`、`verified_subjects` | agent registry 与身份（§8.23.7），`agents.visibility`、`agents.public` |
| `search_tools` | search tool（§8.23.9） |
| `telemetry_reports` | 产品遥测报告（§8.23.12，是否实现见附录 A.4） |
| `workflow_runs`、`workflow_events`、`workflow_messages` | workflow run（§8.23.14） |
| `claude_code_plugins` | Claude Code 插件市场条目（§8.23.16） |
| `subscription_accounts` | 订阅制 provider 账户的固定费用（§8.23.20） |
| `ui_plugins` | 嵌入控制台的外部应用（§8.23.21） |
| `invitations` | 邀请（地址制，E-T27-2）：被邀请邮箱（规范化小写）、`token_sha256`、目标 org/team、角色、过期时间、`accepted_at`、`revoked_at`、创建者；没有 `user_id`，邀请不预建用户；`invitations_pending_email` 部分索引服务于 SSO 登录按邮箱查待领取邀请（§8.23.23） |
| `connected_apps`、`connected_app_nonces` | 外部应用快速连接（§8.23.24，是否实现见附录 A.4） |
| `router_profiles`、`router_profile_embeddings` | 智能路由配置与路由表 embedding（§8.24.1、§8.24.2） |
| `adaptive_router_cells`、`adaptive_router_sessions` | adaptive router 状态（§8.24.4） |
| `smart_router_session_rollups`、`smart_router_daily_rollups`、`autorouter_baseline_comparisons`、`autorouter_baseline_observations` | 节省估算与基线（§8.24.7） |
| `shadow_eval_jobs`、`shadow_eval_attempts`、`shadow_eval_funnel` | 影子评估（§8.24.7） |
| `provider_budgets` | provider 预算路由窗口配置（§8.24.8） |
| `spend_capture_checks` | spend 捕获率核对结果（附录 A.3.10 #22） |

**管理面、请求日志与健康（§8.11、§8.26）**

| 表 | 说明 |
|---|---|
| `request_logs` | 按日分区，主键 `(started_at, request_id)`，列定义见 §8.26.2；有 DEFAULT 分区 |
| `request_log_bodies` | 按日分区，team DEK 加密的正文 |
| `request_rollups` | 按月分区，`UNIQUE NULLS NOT DISTINCT` 维度键（含 `client_kind`）；鉴权失败与准入拒绝等不产生 operation 的请求也在此计数（替代旧 `DailyGatewayRequests` 类表） |
| `tool_call_rollups` | 按月分区，MCP 工具调用计数与时延 |
| `deployment_health_checks` | 按月分区，探活、手动与熔断迁移记录（§8.26.6） |
| `system_warning_acks` | 部署告警的忽略与暂停记录 |
| `budget_adjustments` | 不可变的预算贷记：account_id、amount、reason、actor（§8.11.3） |
| `limit_policy_templates` | 命名 LimitPolicy，被 end_users、api_keys、teams 引用 |
| `access_groups`、`access_group_members` | 访问组，成员为 model_group、mcp_server、agent，每种一个可空外键列 + `CHECK num_nonnulls = 1` |
| `settings` | namespace 主键加 JSONB 值（§8.11.9）；`ui_assets`（logo、favicon 的 `bytea`，≤ 512 KiB）单独成表 |
| `cost_adjustments` | 按 provider 或模型组的 margin 与 discount，带生效区间，写入时生成不可变版本行（§8.8） |
| `user_provider_connections` | 用户个人的 provider 凭证或 OAuth 连接，team DEK 加密 |
| `tools`、`tool_policies`、`tool_policy_overrides` | 工具注册表与策略（§8.11.5） |
| `compliance_reports` | 合规检查结果（规则见 §8.23.22） |

**实现期回写（P3，计划 Task 9 的 DDL、D26、D27、D28、D37、E-T9-1、E-T27-1；以 `scripts/schema.sql` 为准）** **[设计方决定]**：

| 表 / 列 | P3 落地的定义 |
|---|---|
| `model_groups` | 新列 `kind`（`exact`/`wildcard`，默认 `exact`）、`routing_policy`、`cache_policy`（jsonb，默认 `{}`）、`wildcard`（jsonb，`CHECK ((kind = 'wildcard') = (wildcard IS NOT NULL))`）；三个 jsonb 列只经 domain 的 `RoutingPolicy`、`CachePolicy`、`WildcardPolicy` 读写（`deny_unknown_fields`），管理 API 写入在 P10，P3 测试以 `query!` 写 fixture 行 |
| `deployments` | 新列 `upstream_model`（通配 group 下含 `{capture}`）、`protocol`、`weight`（≥ 0，默认 1）、`region`、`tags`、`params`（jsonb，只经 domain `DeploymentParams` 读写，含 `embeddings_max_batch`）；`endpoint` 只经 domain `Endpoint` 读写 |
| `discovered_models` | `(deployment_id, model_id)` 主键，`first_seen_at`、`last_seen_at`；由选主的模型发现任务写入，`/v1/models` 读取（§8.4.2.4） |
| `catalog_provider_specs` | `(catalog_version_id, spec_id)` 主键，`spec_hash`（64 位小写 hex）、`content`；价格版本固定的 provider spec 契约，激活目录版本时同事务写入（§7.4.3，D28） |
| `price_backfill_state` | 单行（`id = 1`），已处理到的覆盖价版本 `overrides_revision`（§8.4.2.3，D37） |
| `price_backfill_applied` | `(adjusts_event_id, overrides_revision)` 主键，`adjustment_event_id`、`applied_at`；不分区表，保证"每个原事件每个覆盖版本只调整一次"（分区表 `spend_events` 的唯一索引必须含分区键，放不下这条约束） |
| `spend_events` | 新列 `kind`（`usage`/`spend_adjustment`，默认 `usage`）、`adjusts_event_id`（`CHECK ((kind = 'spend_adjustment') = (adjusts_event_id IS NOT NULL))`）、`requested_group_id`、`served_group_id`、`cache_hit`、`mock`、`routing_decision`（jsonb）；按事件汇总的读者必须过滤 `kind = 'usage'` |

按条目隔离的快照加载见 §8.12 的 P3 回写（解码失败的 model group 以"不可用"占位保留）。

可变业务实体含 created_at、updated_at、version，追加账本与事件使用各自不可变标识，不套用实体更新规则。keys/teams/users/orgs/responses 支持 deleted_at，账本和幂等墓碑不得经管理删除接口移除

Redis 键空间统一前缀 `lgw:`，同一限流作用域使用 hash tag `{scope:id}`，包括 `rl:{scope:id}:{window}`、`conc:{scope:id}`、`cd:{deployment}`、`probe:{deployment}`、`hs:{deployment}`（成功/失败计数与 tokens，供 cooldown 与 usage_based 策略；在途为实例本地、不入 Redis，供 least_busy，崩溃不残留；其中失败计数键为 `hs:{deployment:<id>}:fail`，分钟滑动窗口 hash `{w, cur, prev}`，滑动估计 ≥ 1 次/分钟即为 `on_upstream_pressure` 的压力信号，实现期回写 P2 Task 17 / D39，P3 写入方按此形状写入）、`aff:{group}:{affinity_key}`、`cache:{ns}:{hash}`（加密内容）、`sess:{id}`、`authfail:{ip:<ip>}` 与 `authfail_prefix:{prefix:<prefix8>}`（实现期回写 P2 Task 17）；background Responses 唤醒 `bg:{response_id}`（§8.18.4.1）；MCP 会话、事件流、转交频道与 OAuth 一次性状态 `mcp:*`（§8.10.5、§8.10.12）；身份（实现期回写 P6 Task 17：键经 `KeySpace::scoped` 生成，流程 id、cookie token 与用户名只以 sha256 十六进制摘要入键，不出现明文）会话 `sess`（按会话 cookie token 的摘要寻址）与用户会话索引 `sessidx`、一次性流程状态 `oidc`、`saml_req`、`login_code`、`oidc_debug`、SAML 断言重放缓存 `saml_replay`、登录失败计数 `loginfail`（按来源与按用户名两组）、`jwks:{provider}`、`introspect:{hash}`、`authhook:{hash}`（§8.21）；告警窗口 `al:*`（§8.22.1）；请求日志会话摘要 `sess_sum:{team}:{session}`（§8.26.3）；智能路由与平台功能 `sbx:{identity}`、`cmp:{call_id}`、`saff:{router}:{session}`、`cxs:{profile}:{session}`、`ads:{profile}:{session}`、`bw:{kind}:{id}:{window}`、`pq:{group}`、`pq:wake:{group}`、`shadow:body:{request_id}`（§8.23、§8.24）；provider 预算窗口与优先级队列不保存财务事实。全部正文类值用 team DEK 加密。不保存权威 spend、财务 reservation 或唯一计费事件。`spend_events` 另建 DEFAULT 分区兜底（§8.16）

限流键的具体形状（实现期回写，P2，计划 D13）：`rl:{<scope_kind>:<scope_id>}:{rpm|tpm}`（hash `{w, cur, prev}`，TTL 120 s）、`rl:{…}:tpd:<YYYY-MM-DD>`（UTC 日，TTL 2 天）、`conc:{…}`（ZSET，member = request token，score = 到期毫秒）、模型级作用域 tag `{<owner_kind>_mg:<owner_id>:<model_group_id>}`、优先级份额 `rl:{mg:<id>}:class:<label>:{rpm|tpm}`、迭代计数 `iter:{<org_id>:<session_id>}`；生产前缀 `lgw:`，测试前缀 `lgwtest:<wstag>:<case>:`，均经 `KeySpace::scoped` 生成（§8.2）。

**DDL 变更流程**（遵循用户规范：`schema.sql` 为 SSOT、不用迁移机制、删除重建）：开发环境直接重建；生产环境每次 DDL 变更必须附带数据转换脚本，流程为"全量备份 → 重建 → 用转换脚本恢复数据 → 校验行数与 spend 汇总一致"，在维护窗口执行，并保留回滚预案（恢复备份）。

## 10. 非功能需求 **[设计方决定，待基准验证]**

> **门槛已冻结（P0-R）**：本节目标的测量方法、硬件与拓扑、负载模型、判定公式与初值见 `docs/adrs/adr_007_performance_gates_and_benchmark_baseline.md`（G1–G9），它是本节的冻结发布门槛。门槛数值为初值，P2 首次实测后只能经 ADR 修订，不能测试后降低阈值（实现期回写，P2：G3 的测量方法与时点已由 `adr_022` 修订，数值与公式不变）。下表"计划阶段冻结"的各项均以 adr_007 为准。

| 指标 | 目标 |
|---|---|
| 网关自身开销 | 原 p50 < 1 ms、p99 < 5 ms @ 2,000 RPS 目标撤回，测量含 PG 同步提交的端到端开销，禁止扣除 DB 时间；门槛为 adr_007 G1（按形态的公式与初值） |
| 流式首字节附加时延 | 包含准入和 dispatched 提交；门槛为 adr_007 G2（xtask TTFB 探针测量），同租户热点账户吞吐为 G3 |
| 关键路径往返预算 | 见下方按管道形态的逐步清单。计划阶段按此清单建模延迟，必选项之外的新增往返需设计评审 |
| outbox 排序器吞吐 | 目标入口吞吐 **5,000 events/s**（§8.19.3）；单批 5000 行事务时延、饱和吞吐与目标速率下的滞后为 adr_007 G6a–G6c |
| 单实例内存 | 空载 < 150 MB（adr_007 G7） |
| 计费责任 | 已确认提交不丢，每次上游尝试均有 PG 意图，未知结果保留 uncertain 及预占，恢复不能重复结算，依赖 §4.1 的 PG 持久性条件 |
| 可用性 | 实例无本地权威状态，Redis 故障按功能降级，PG 无法持久提交时停止新计费调用，优先保证预算和账本正确性 |
| 启动 | < 2 s 可服务（目录快照内嵌；adr_007 G8） |

**关键路径往返清单**：下列各表的"PG"列对写事务计的是**同步复制提交**次数（每个事务一次 COMMIT 往返），不是语句往返，只读查询（轮询 GET、Resource GET/list）计的是只读语句数、无提交；每个事务内的语句数另按 adr_007 §1 的语句上限 `n_tx`（含 `budget_accounts` 加锁后的语句上限）预算，实现不得超出。

**Call 形态**（一次计费请求，按 §4.2 步骤；"必选"为每个请求都发生，"条件"为满足条件才发生）：

| 步骤 | Redis 串行往返 | PG 往返 | 上游 / 外部 | 类别 |
|---|---|---|---|---|
| 1 认证 | — | 0（缓存命中）/ 1（回源） | — | 条件 |
| 1a 轻量闸门 | 1 | — | — | 必选 |
| 2 EndUser 策略 | — | 0 / 1 | — | 条件 |
| 2 Responses 历史展开 | — | 1 | — | 条件 |
| 2 托管资源引用解析（缓存未命中） | — | 1（批量读资源与绑定） | — | 条件 |
| 2 多模态取图 / URL 文档抓取 | — | — | N 次外部 GET（并行） | 条件 |
| 3 限流 + 亲和读取 | 1 | — | — | 必选 |
| 3 限流补偿 | 1 | — | — | 条件 |
| 4 冷却到期的探测权 `SET NX` | 1 | — | — | 条件 |
| 4 费用上界的精确输入计数 | — | — | 1（count_tokens） | 条件 |
| 5 准入事务（含附属与 part，批量） | — | 1 | — | 必选 |
| 5a 前置附属 dispatch 事务 | — | 1 | — | 条件（有前置附属） |
| 5a 前置附属上游调用（智能路由 embedding、语义缓存 embedding、pre guardrail 可并行的部分并行） | 1（语义缓存向量查找，Redis 后端时） | — | 1–k | 条件 |
| 5a rebound | — | 1 | — | 条件（改写使上界变大） |
| 5b L2 精确缓存 | 1 | — | — | 条件（组开启缓存） |
| 6 dispatch 事务 | — | 1 | — | 必选 |
| 6 上游调用 | — | — | 1 | 必选 |
| 6 长流租约续约 | — | 每 TTL/5 一次 | — | 条件 |
| 7 post guardrail 上游调用 | — | — | 1–k | 条件 |
| 8 结算事务（批量） | — | 1 | — | 必选 |
| 10 限流结算、并发释放 | 1（异步 pipeline） | — | — | 必选，非关键路径 |
| 每次 retry / fallback | +1 | +2（准入、dispatch） | +1 | 条件 |
| embeddings / RAG ingest fan-out | 0 额外 | 0 额外（批量） | +子批数（并行） | 条件 |
| 10 请求日志入队（§8.26.3） | — | 0（异步批量写入，不在关键路径） | — | 必选，非关键路径 |

必选同步关键路径：Redis 2 轮 + PG 3 次同步复制提交 + 上游 1 次（不变）。有前置付费附属时 +1 PG 提交 + 前置上游调用。

**Call 形态 · background Responses**：

| 步骤 | Redis | PG | 上游 | 类别 |
|---|---|---|---|---|
| 创建请求关键路径（1–5 + 插入 queued 行，与准入同事务） | 2 | 1（准入 + queued 行） | — | 必选；返回 queued 后结束 |
| 后台：dispatch | — | 1 | — | 必选，非客户端关键路径 |
| 后台：事件批量写入 | 每批 1 次 publish（非阻塞） | 每 250ms / 64 事件 1 次 | — | 必选 |
| 后台：结算 + 资源终态 | — | 1 | 1（上游流） | 必选 |
| 轮询 GET | 1（闸门，与 Resource GET 一致，adr_007 §1） | 1（只读语句：资源行 + 事件折叠，无提交） | — | 每次 |
| 流式续传 GET | 订阅 1 | 1 + 每次唤醒 1 | — | 每次 |
| 取消 | — | 1（含 NOTIFY） | 执行者侧取消上游 | 条件 |

**Session 形态**（realtime；WebSocket `/v1/responses` 每回合按 Call 形态计）：

| 阶段 | Redis | PG | 上游 | 类别 |
|---|---|---|---|---|
| 建立：认证 + 闸门 + 限流/并发许可 | 2 | 0/1（认证回源） | — | 必选 |
| 建立：上游连接 | — | — | 1（WebSocket 握手） | 必选 |
| 建立：武装回合 0（准入 + dispatch 合并为一个事务） | — | 1 | — | 必选 |
| 每回合结束：结算 N + 准入 N+1 + dispatch N+1（一个事务） | — | 1 | — | 每回合必选（不在音频转发路径上，阻塞的是下一次 `response.create` 的代发） |
| 每回合：转写 guardrail（启用时） | — | — | 1 | 条件 |
| 并发许可续约 | 每 TTL/3 一次 | — | — | 必选 |
| 关闭：结算最后窗口 + 释放 | 1（异步） | 1 | — | 必选 |

**AsyncJob 形态**：

| 阶段 | Redis | PG | 上游 | 类别 |
|---|---|---|---|---|
| 创建请求：1–6 | 2 | 准入 1 + dispatch 1 | submit 1 | 必选 |
| 创建请求：`accept_async`（operation → async_pending + async_jobs 插入） | — | 1 | — | 必选 |
| batch 创建：读取 `batch_input_bounds` | — | 1（可与准入事务合并为事务内首个查询，不增加提交次数） | — | 条件 |
| 轮询（后台） | — | 领取 1 + 推进 1 | poll 1 | 每次轮询 |
| finalize（后台） | — | 结算 1 | 取 output 1–k | 终态一次 |
| 取消请求 | — | 1 | — | 条件（provider cancel 由轮询者执行） |

**Resource 形态**：

| 操作 | Redis | PG | 上游 | 类别 |
|---|---|---|---|---|
| GET / list | 1（闸门） | 1（资源 + 所有权；缓存命中 0） | 0–1（需要 provider 视图时） | 每次 |
| 创建（1:N 上传） | 2 | 2（写 creating、写 active/绑定结果） | N（tee 并行） | 每次 |
| batch 文件上传 | 2 | 2（第二次同时写 `batch_input_bounds`） | 1 | 每次 |
| 删除 | 2 | 2（写 deleting、写 deleted）+ 失败绑定交给补偿任务 | N（并行） | 每次 |
| 存储计量（后台每日） | — | 每资源 1（`accrue`） | 0–1（读取大小） | 后台 |

每个条件项都必须在压测（§11）中单独计量；Session 形态的"每回合结束合并事务"时延与 AsyncJob 轮询吞吐（每实例每分钟领取作业数）作为新增发布门槛项已冻结为 adr_007 G4、G5；未决 operation 积压为 G9。

## 11. 测试策略

- **入口**：唯一 `cargo test --profile release-fast --test test_suite`。`tests/test_suite/` 是 workspace 中一个独立的 package（`litellm-test-suite`，`publish = false`），在其 `Cargo.toml` 中声明唯一的 `[[test]] name = "test_suite"`，内部按被测 crate 分模块，覆盖单元与集成测试；生产代码中无 `#[cfg(test)]` 模块。
  - **实现期回写（P2，计划 D10、D2）** **[设计方决定]**：需要独立进程的用例（崩溃时点注入、热点账户基准驱动）使用 test-suite package 的 `[[bin]]`（`billing_probe`、`bench_hot_account`，源码在 `tests/test_suite/bin/`），由集成测试经 `env!("CARGO_BIN_EXE_<name>")` 启动，cargo 随 `--test test_suite` 一并构建。它们不含 `#[test]`，不是第二个测试入口；bin 受 workspace lints 约束（无 unwrap/expect，错误以退出码 1 结束）。`billing_probe` 执行到指定时点（`--stop-after reserved|dispatched|upstream-complete`）后打印 `READY <operation_id>` 并阻塞，测试读到该行后 `Child::kill()`（Unix 上为 SIGKILL）。
- **测试只经 pub API**：domain 的规则函数设计为 pub 纯函数。**计费、准入、预算、Responses 存储一律用 testcontainers 上的真实 PG 与 Redis 测试，不提供内存版 `BillingRepo` 等财务语义的第二份实现**（内存版测不到真实的锁与隔离级别，也违反 §2.3 的"同一能力多实现"）。只有与事务语义无关的 port（`Clock`、`IdGen`）可在测试中替换。**实现期回写（P3，计划 D2、D20、D43、P-13）** **[设计方决定]**：窄例外：没有事务语义、且本阶段没有生产实现的 port 可在 test-suite 中实现（`Plugin` 的测试插件，P3 没有生产插件，`adr_025`），`RandomDraw`（Router 的随机抽样，生产实现 `app::OsRandom`）同属非事务 port，测试可替换以得到确定性选择；测试替身只放在 `tests/test_suite`。此外 `app::inference` 的结算算术、响应头、`store_after_commit`、post_call、缓存命中与 `SettleError::Retry` 循环这些控制流用例，允许以 test-suite 内 trait 注入的类型化 `ChatPort` 桩返回 `Outcome::Complete`（用量数字由测试给出，只验证本仓的结算算术与控制流，不冒充任何 provider 的字节），真实字节的成功回放用例在录制（Task 33、42）补齐后取代其结论。上游响应字节只来自本项目自己的真实录制或 live 调用，`ReplayUpstream` 只回放录制字节，`FaultProxy` 只做连接层故障（断流于第 k 帧、延迟、RST），提交点前的 `overloaded_error` 只用机会录制样本，不伪造 provider 业务响应；`xtask bench-upstream` 只用于基准，永不作为功能测试的 provider。
- **测试辅助 crate [实现期回写，P3，计划 D12、P-12]**：不建 `litellm-test-support`。router 选择与桥接器是 `litellm-app` 的 pub 模块（`app::router`、`app::bridge`），test-suite 本来就依赖 app，其纯入口就是 app 的 pub API；确有非 pub 访问需求时再建独立的 dev-only crate，届时它只被 `litellm-test-suite` 依赖，不出现在 server 的依赖图中（CI 依赖检查强制），`cargo build --all-features` 不会把它编进生产二进制。
- **凭证与录制**：15 个样板 provider 的真实凭证由用户提供 **[决定]**，计划中设"凭证配置 + 真实响应录制"前置里程碑；录制文件脱敏后入库。录制目录布局（adr_010）：`tests/test_suite/fixtures/replay/<provider>/<family>/<mode>/<sample_id>/` 下存 `request.json`（客户端请求）、`exchange.*`（每次尝试的出站请求与上游响应）与经审阅的 `expect.toml`，每个录制批次另有 `manifest.toml`（批次信息、O2 对账记录与豁免记录）；入库前替换授权头、cookie、URL 中的 key 与账户/组织/项目 id 为固定占位符，并以 secret 模式扫描，命中即构建失败；只使用本项目自己的录制，不引入第三方数据集或参考仓库的 cassette。附录 A.1 其余约 200 个 provider 的真实凭证**同样全部由用户提供 [决定]**（含搜索、向量库、媒体类等付费服务）。实现计划为每个 provider 家族设"凭证配置 + 真实响应录制"里程碑，凭证到位是该家族进入验收的前置条件；附录 A.1 增加"凭证就绪"列跟踪。**实现期回写（P3，计划 D22、D23、E-LIVE-1，路线图"live 验收欠账登记"）** **[设计方决定]**：录制由出站 HTTP 层的钩子 `infra-http::record::ExchangeRecorder` 完成，由引导配置 `[http.record] dir` 开启（默认关闭，开启时启动 WARN 并每小时重复；钩子接线进适配器之前配置它会使启动失败，§8.12），捕获时即把 `authorization`、`x-api-key`、`api-key`、`x-goog-api-key`、`cookie`、`set-cookie` 与 URL query 中的 `key` 替换为 `<redacted>`，`xtask replay-import` 再做账户与项目 id 的占位替换并写 adr_010 布局（逐帧替换，id 跨帧即导入失败），`xtask replay-scan` 是 secret 扫描门禁（命中即非零退出，纳入检查点）。回放时 fixture 中 deployment 的 `Endpoint::Url` 指向 `ReplayUpstream` 的回环地址（platform_admin 放行的全局 deployment，§8.14），所有原生适配器都尊重 deployment 的 `base_url` 覆盖，回放与 live 走同一代码路径。用户已决定不安装 Ollama 与 Keycloak，依赖它们的 live 用例照常编写、环境缺失时跳过，对应验收行保持"实现中"，欠账登记见路线图。
- **零 Python 门禁**（§2.4）：CI 中的 `xtask zero-python` 扫描仓库文件与容器镜像，构建与测试在不含 Python 解释器的镜像中执行，任一命中即失败。
- **对等矩阵门禁**：`xtask parity` 校验附录 A 中每一项都是"已验收"或带审阅理由的"不适用"，并核对每个"已验收"项有对应的 test_suite 用例 id，否则失败。
- **覆盖率**：domain（authz、限额判定、成本计算、周期计算、Usage 归一化、状态迁移、结算依据矩阵、cooldown 触发规则、滑动窗口算法）要求 100%；按用户规范中"风控/订单类关键业务模块 100%"的要求，`app::admission`、`app::billing`、`app::router` 也要求 100%；app 其余部分 ≥ 90%。
- **算法单一实现**：限流滑动窗口、cooldown 触发、预算判定的算法只在 domain 中实现一次（pub 纯函数）。Redis Lua 脚本只做原子封装，用同一组表驱动用例在 testcontainers 的真实 Redis 上运行，与 domain 结果逐项对照；Redis 降级时的进程内计数器直接调用 domain 算法。不允许出现第三套独立实现。

**Provider 与发布门禁**。本地模式允许缺凭证的 live 用例标记 skipped，必须在结果中列出原因，不能算通过。发布仍使用唯一 cargo test 入口，通过 `LITELLM_TEST_MODE=release` 选择严格模式，另有第三种模式 `LITELLM_TEST_MODE=record`：运行 live 用例并由网关出站 HTTP 层保存每次尝试的出站请求与原始上游响应，用于生成离线回放样本（`docs/adrs/adr_010_offline_replay_acceptance.md` §3）；预检附录 A.1 的**全部** provider、通用适配器、其声明的每个协议族、流式与非流式能力。**分层门禁 [设计方决定]**：每次发布对全部 provider 运行真实录制回放；live 用例按 canary 每晚运行，结果在 72 小时内有效；耗时长或费用高的异步族（batch 24 小时窗口、fine-tune、video）按计划周期运行，结果在 7 天内有效；provider 下线、地域不可用时经审阅记为"不适用（provider 下线）"并从门禁移除；测试开销经网关自身计费与预算管理。适用的 live 用例、官方 SDK 契约测试或故障恢复测试缺依赖、缺凭证、跳过或失败，入口均返回非零。能力不适用项由受审阅的矩阵声明，不能运行时静默跳过。发布报告记录 tip SHA、镜像摘要、配置版本、SDK 锁定版本、模型目录版本与每项实际执行结果

**协议一致性**。MCP 互操作矩阵（5 个协议版本 × 3 种下游传输，§8.10.3）、限流器行为差异用例（附录 A.3.3.1）、控制台端到端用例（Playwright，§8.25.3）、VS Code 扩展与 Terraform provider 的验收测试（§8.27.2、§8.27.3）同样由 test_suite 以子进程方式拉起。Rust test_suite 启动网关并调用独立 Node 测试进程，使用真实的 [OpenAI TypeScript SDK](https://developers.openai.com/api/docs/libraries) 和 [Anthropic TypeScript SDK](https://platform.claude.com/docs/en/cli-sdks-libraries/sdks/typescript)，版本固定在锁文件中，不依赖 Python。HTTP 请求录制回放只是适配器测试，不能替代 SDK 的反序列化、流解析、工具循环、取消和 Responses 续接验证。**实现期回写（P3，计划 D24、E-T29-1）**：SDK 契约用例位于 `tests/test_suite/sdk/`，它是锁定版本的 Node 项目（package.json 只含两个官方 SDK，版本精确钉死，lock 文件每个包都带 integrity），test-suite 以子进程 `node cases/<name>.mjs` 运行，`node_modules` 缺失时先 `npm ci`（需 `LITELLM_TEST_NETWORK=1`），node 不存在时 `local` 模式记 skipped，`release` 模式失败；网关错误契约的 402 码精确钉住（`budget_exceeded`、`cost_unbounded` 各一个用例），wire 断言与 SDK 断言分为独立用例，无 `LITELLM_TEST_NETWORK=1` 时 SDK 半段按 E-LIVE-1 跳过并登记。SDK 支持情况核对日期为 2026-10-31

**集成与故障注入**。testcontainers 或等价的隔离真实服务启动真实 PG 和 Redis，通过公共 HTTP/API 观察行为（实现期回写，P1 D1：本机无 Docker 时，使用共享 PG 中按工作树标签命名的独立库与按工作树标签带前缀的 Redis 键，每个用例从模板库克隆一库、结束即删，测试代码只操作名称匹配受管命名规则的库；PG 与 Redis 不可达即测试失败）。provider 正常输入输出使用脱敏录制或 live 数据，故障由网络代理、进程终止及基础设施暂停注入，不伪造 provider 业务响应。以下验收必须进入发布矩阵，设计修订不等于这些测试已经执行

| 场景 | 必须观察到的结果 |
|---|---|
| 私有 deployment 引用全局凭证，或修改已绑定 origin | 管理写入或调用被拒绝，攻击方 endpoint 未收到共享凭证，重定向不能携带认证信息离开绑定 origin |
| org_admin 提交 stdio command/env 或修改全局注册项 | 请求被拒绝且不启动进程，受允许的执行环境无法读取网关 secret 或其他租户文件 |
| 两次相同 Responses 请求命中缓存 | 返回不同 ID 和各自 metadata，删除其中一个不影响另一个，store=false 不产生可取资源，已删除父 ID 不能经缓存继续引用 |
| 并发请求竞争最后一份硬预算 | 成功预占总额不超过剩余额度，长输入、fallback 涨价、跨周期结束和未知费用都不能绕过预算 |
| reserved 提交后、dispatched 提交后、上游完成后分别 kill -9 | 未发送的意图可安全取消，可能已执行的意图保留 uncertain 与 reservation，恢复不会重复调用或静默丢掉责任 |
| 结算提交成功但 ACK 丢失，重复恢复且跨月重投 | 只有一次账户转换、事件及 rollup 增量，原 event_at 不变，明细清理后墓碑仍阻止重复结算 |
| Redis 清空、PG 中断、PG 安全故障切换 | Redis 不影响财务真相，PG 无法提交时不发新上游调用，所有已确认终态可恢复 |
| post_call 拒绝非流式结果，on_stream_chunk 拒绝指定内容 | 客户端收不到被拒绝的 body/chunk，已发生费用仍记账，不能写入可命中的成功缓存。**实现期回写（P3，D20、P-13）**：P3 以 test-suite 中的测试插件验证 `PluginChain` 语义，本行保持"实现中"，直到 P8 的真实驱动通过 |
| 使用官方 SDK 创建、流式解析、续接、GET、DELETE 与取消 | 协议结果、错误和状态可见性与 §8.15 一致 |
| Rust 系统内回滚演练：版本回退、单项能力关闭、配置回退 | 同一 schema 版本内二进制可互相回退且计费状态一致；关闭某个能力只影响该能力；配置回退后快照收敛 |
| 旧系统签发的 response id 在新系统中续接或 GET | 返回 404，不泄漏任何信息 |
| 零 Python 扫描（仓库、构建镜像、测试镜像、运行镜像） | 均无 Python 文件与解释器 |
| Codex 风格 `store=false` + 加密 reasoning 的多轮对话，期间原 deployment 熔断 | 续接请求总是回到原 deployment；原 deployment 不可用时按 `strip`/`fail` 配置执行，不出现 `invalid_encrypted_content` |
| Claude Code 多轮会话开启亲和 | 同一会话命中同一 deployment，上游 cache_read 用量可见；亲和目标熔断后切换并更新映射 |
| 提交点之前上游失败（先 message_start 后 overloaded_error） | 客户端看不到失败的元事件，请求被重试或 fallback 成功 |
| 提交点之后上游失败（chat / messages / responses 三种协议） | 官方 SDK 按 §8.3 的写法收到可识别的错误，chat 流不出现 `[DONE]` |
| 开启 `mid_stream_continuation` 的 group，提交点之后上游中途断流（已写出纯文本，chat / messages） | 客户端看到一条不中断的流，文本不重复不丢字，被切断的 attempt 按 PartialEvidence 结算，续写是新 operation 且独立准入，续写拼接的响应不写缓存；未开启或不合资格时按上一行写协议错误（P3 的 Part A 验证 domain 与 Committer 层及经 compat 的续写出站请求，真实中途断流的端到端在录制与 Ollama live 用例，E-LIVE-1） |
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
| crate 依赖检查的允许图与禁止图 | provider 适配器依赖 infra-providers-core 可通过，core 反向依赖具体适配器、无关 infra 依赖 core 及任意循环均失败；server 依赖 dev-only 的 `litellm-test-suite` 失败 |
| 结算依据矩阵：提交点前 429/529、Claude Code 取消流、estimated 上游正常结束、dispatched 后 kill -9 | 分别得到 ProvenZero/0、PartialEvidence（含证据与系数）、ContractEstimated、uncertain；只有最后一种保留预占 |
| PG 故障切换期间的在途长流 | 租约未过期，流结束后以原 generation 正常结算；若被接管，旧 worker 以 submit_evidence 转为 settled |
| uncertain 人工核对 | billing_admin 经 API resolve，写入 billing_resolutions，预算按核对金额释放；无权限角色被拒绝 |
| 单个组织大量 uncertain 或构造失败 | 只停止该组织在该 deployment 上的准入，其他组织不受影响 |
| Redis 主从切换期间的长流 | 在途流不被取消；切换期间新请求按 fail_closed 拒绝并发许可 |
| KEK 轮换时有实例未加载新 KEK | rewrap 任务不启动并告警；全部加载后启动，期间所有实例都能解密 |
| embeddings 2048 条经 max_batch=1 的 provider | 只有 2+1 次 PG 事务，2048 个子 operation 一次性结算 |
| MCP 有价格工具调用、无价格工具调用 | 前者经准入与结算，后者不创建 operation；预算可按 MCP server 设定 |
| ServiceAccount key 自动轮换后续接其 Responses | 续接与 GET 成功 |
| Claude Code 开启 thinking 的会话中 Anthropic 直连 deployment 冷却 | 在同 provider 族（如 Bedrock 上的 Claude）继续，签名有效；域内全部不可用时按 strip/fail |
| 伪造或篡改的来源编码 | 按无来源处理并告警，不能把请求导向未授权 deployment |
| `n > 1` 请求经桥接到不支持 n 的目标 | 400，不静默返回 1 个 choice |
| 两个 leader 交错（锁连接断开后旧 leader 仍在执行） | 旧 leader 的事务因 leader_epoch 不匹配被中止，无双写 |
| realtime 会话：server VAD 自动回复、硬预算在第 N 回合耗尽、回合进行中 kill -9 | 每个回合在开始前已有已提交意图（预先武装），第 N+1 回合准入失败时先关上游再发 `insufficient_quota` 并关闭会话，崩溃时已武装与进行中窗口转 uncertain（§8.18.5） |
| background Responses：创建后轮询、从另一实例以 `starting_after` 续传、cancel、执行实例 kill -9 | 任一实例可续传且序号连续；cancel 终止上游并按 PartialEvidence 结算、状态 `cancelled`；执行者丢失时 operation 转 uncertain、资源转 `failed`（`gateway_execution_lost`），已持久化事件可读（§8.18.4.1） |
| 异步作业（batch、video、fine-tune）：创建、轮询实例交替、cancel、超过 deadline、旧轮询者迟到写入 | operation 只在 `accept_async` 事务后进入 async_pending；旧 `poll_generation` 的写入被拒绝；cancel 不释放预占，finalize 后释放差额；超时转 uncertain，之后取得用量经 `submit_evidence` 结算（§8.18.6） |
| 托管文件放置到 3 个 deployment，其中 1 个上传失败；删除时 1 个 provider 返回 5xx | `min_bindings` 未满足时整体转 `deleting` 并补偿删除已建绑定；删除对客户端立即 404，失败绑定由补偿任务重试，超限转 `orphaned` 并告警；推理只路由到有 active 绑定的 deployment（§8.18.7） |
| MCP 有状态会话：POST 落到不同实例、GET 流持有实例 kill -9 后以 `Last-Event-ID` 重连、elicitation 应答落到非等待实例 | 会话在任一实例恢复；回放窗口内事件补发，超窗时先发警告通知；应答经实例频道转交给等待方；不同所有者访问返回 404（§8.10.5） |
| 授权：到期前 30 天、到期、宽限期结束、吊销列表导入、时钟回拨 1 天、50 个 SCIM 开户争抢最后 1 个席位 | 依次进入 expiring、grace、lapsed，吊销即刻进入 community；回拨不使 `t_eval` 倒退并告警；恰好 1 个开户成功；任何状态下推理、key 认证、OIDC 登录、预算、审计、secret 解密均可用（§8.17.14） |
| SAML 攻击样本（XSW、未签名 Assertion、注释注入、XXE、SHA-1、KeyInfo 自带证书、重放、加密 Assertion）与 SCIM 批量停用超过阈值、`DELETE /Groups` | 全部断言被拒绝；SCIM 熔断返回 503 并告警，未批准前不再执行破坏性操作；删组只解除 provider 授予的成员关系，team 与 key 不变（§8.21.4、§8.21.7） |
| guardrail 8 种模式：pre 改写、during 在提交点前后阻断、post 流式 holdback、logging_only、MCP 三模式、realtime 转写阻断、fail_open/fail_closed、有价格驱动 | 每种模式在 §8.20.2 规定的挂点执行；提交点前阻断取消上游并返回错误，提交点后按协议错误结束流；fail_closed 返回 503；有价格驱动作为附属 operation 与主调用同事务准入与结算 |
| outbox 排序器 leader 切换、目的地持续 5xx、毒事件、目的地落后超过保留期 | 切换期间事件只在 outbox 堆积、seq 区间无空洞；故障目的地熔断不影响结算与其他目的地；毒事件二分定位入 DLQ；落后目的地标 `stalled` 并记录 `integration_gaps`（§8.19.3） |
| 请求日志：认证失败洪泛、写入队列满、PG 写入失败、读取正文 | 认证失败明细按实例与 IP 限速、rollup 计数精确；丢弃计入 `litellm_request_log_dropped_total` 并告警，不影响请求与财务；无 `request_logs:read_body` 权限读取正文被拒绝，读取写审计（§8.26） |
| CLI 登录：PKCE、device code、refresh token 复用、用户被禁用 | 两种流程均签发只可调用管理 API 与 MCP 的令牌，令牌不能调用推理；复用旧 refresh token 吊销整个 family；禁用用户后全部 grant 失效（§8.27.1） |
| 请求级控制参数：旧散落字段、`litellm` 对象未知字段、`Capability` 类参数无授权、头与体冲突 | 均返回 400 并指出新参数名；无授权的 `Capability` 参数被拒绝并计数；mock 与故障注入走零费用迁移（§8.4.1、附录 A.3.13） |
| 通配 group：目录外模型 `allow_unpriced` 在硬预算作用域、补价后重算 | 硬预算作用域准入拒绝；软预算作用域按 `price_missing` 结算并告警，补价后生成 `spend_adjustment` 而不改写原事件（§8.4.2） |
| 追加 provider spec：`unverified` 声明输出上限、spec 内容变化后的证明 | `unverified` 在硬预算作用域不可用；内容变化使证明失效，回到 `unverified` 行为（§7.4.6） |
| 桥接矩阵 18 个桥接器的有损字段表 | 每行至少一条真实录制用例，`reject`/`drop` 行为与有损计数符合 §7.5.3 |

**压力验收**。工具为 k6（`constant-arrival-rate` 开环执行器，避免协调遗漏，版本记入每次运行报告）加 `xtask` 中的 Rust TTFB 探针（k6 无法为 SSE 首个内容事件打时间戳；hyper + HdrHistogram），Session 合并事务与 outbox 批次从 100% 采样的原始 span 测量。测量包含 PG 同步提交的端到端开销，覆盖同组织热点账户和多组织负载。目标、硬件、数据库 RTT、同步复制拓扑、负载模型与门槛 G1–G9 已于 P0-R 冻结（`docs/adrs/adr_007_performance_gates_and_benchmark_baseline.md`），不能测试后降低阈值；压测脚本在 P2 实现。另检查未决 operation 的数量、最老年龄和恢复耗时，确保容量限制与告警能阻止无限积压

**实现期回写（P2，计划 D11、D31）** **[设计方决定]**：本地故障注入方式——共享 PG/Redis 上不得影响其他使用者，因此"PG 中断"以只终止 `datname = current_database()` 且 `application_name` 匹配本用例的后端模拟，"Redis 主从切换"以本用例连接的 `CLIENT KILL ID` 模拟；"Redis 清空"只删除本用例前缀下的键（`SCAN MATCH` + `UNLINK`），禁止 `FLUSHALL`、`CLIENT PAUSE`、`DEBUG`、`CONFIG SET`、`SHUTDOWN`。服务端 PG 健康探测失败以 `TestDb::close_to_new_connections` 制造（只对本用例库设 `CONNECTION LIMIT 0` 并终止本角色在该库的其他连接，E-T23-2）；选择它而非按 `application_name` 终止后端的理由（sqlx 取连接时会替换失效的空闲连接）是阅读默认配置得出的推断，未实测。P2 本地用例：Redis 主从切换期间的长流 = `app::admission::e2e::long_stream_survives_redis_connection_loss`，Redis 清空 = `app::admission::e2e::redis_flush_does_not_change_financial_truth`，PG 不可用不发上游 = `app::admission::e2e::persistence_unavailable_never_dispatches`；live 组为 `app::admission::live::redis_replica_switch_long_stream` 与 `app::billing::live::pg_failover_long_stream`。真实同步副本故障切换（`LITELLM_TEST_PG_FAILOVER_ADMIN_URL` 与运维钩子 `LITELLM_TEST_PG_FAILOVER_CMD`）与 Redis 主从切换/Cluster（`LITELLM_TEST_REDIS_CLUSTER_URLS` + `LITELLM_TEST_REDIS_FAILOVER_CMD`）为 live 组：`local` 模式跳过并记录原因，`release` 模式缺依赖即失败。阶段退出分两层：核心退出 = 除 live 组外全部通过（含 G3 先测的正式结论，`adr_022`）；live 验收在凭证与环境到位后以 `LITELLM_TEST_MODE=release` 通过才记"已验收"，此前不阻塞下一阶段入口，阻塞 P12 对等门禁 **[用户决定：凭证与环境由用户提供]**。

**实现期回写（P2，计划 D2，正式记录见 `adr_022`）**：压测脚本在 P2 落地为事务级驱动 `bench_hot_account`，G3 的吞吐部分（150 req/s 完成率与错误率、`Θ_hot`、效率）在 P2 以它按 adr_007 §5 的协议正式测量 **[设计方决定]**；G3 含 HTTP 往返项的两个延迟上限在 P3 首个端到端路径可运行时以 k6 测量，数值与公式不变，不达标阻塞 P3 退出与切换。**[用户决定]**（计划 E-G3-1）：2026-11-01 用户选择"先跑冒烟，正式环境以后补"，Task 9 只做本地非一致冒烟；该冒烟不符合 adr_007 §2 环境（`non_conforming`），不构成判定；2026-11-02 用户选择临时解除暂停，P2 后续任务以冒烟为依据继续进行；adr_007 §2 环境上的正式事务级测量仍是 P2 退出的前提，失败时按 adr_007 §7 处理（效率 < 0.7 修实现，≥ 0.7 发起 §15 账户分片评审），可能返工。

## 12. 移植矩阵（官方 crate → 新 crate）

| 新 crate | 来源（官方 crate） | 处理 |
|---|---|---|
| util | error、secret-value、tracing（redactor 部分）、framer | PORT |
| protocol | llms-types | PORT，补 embeddings；去掉 `serde_compat` 中的 Python 兼容 |
| infra-http | http | PORT |
| infra-providers-{core,openai,compat,anthropic,aws,google,azure-ai,native,media,search,vector,agents} | llms（按 provider 家族拆分，§7.3） | REWORK：去 `host`/`coroutine`/`python-compat`，改实现 ports trait |
| infra-cloud-auth | auth、auth-types、auth-aws、auth-gcp、auth-azure | PORT |
| infra-secrets | secrets、secrets-types、secrets-{aws,google,azure,hashicorp} | REWORK：删 `compatibility.rs`、`PythonSecretRead`、`os.environ/` 协议 |
| infra-redis | redis-client、cache-redis | PORT/REWORK |
| infra-cache-memory | cache-memory | PORT |
| infra-catalog | model-catalog、model-catalog-refresh | PORT/REWORK |
| infra-tokenizer | token-counter、token-counter-{fast,tiktoken,huggingface} | REWORK：删 `python_json.rs` |
| domain::cost | cost | PORT |
| app::router | circuit-breaker（FSM） | PORT FSM；router 本体新写 |
| infra-mcp / app::mcp / api-http::mcp | gateway-mcp（native、relay、sessions、legacy、configured） | REWORK：`legacy.rs` 是下游旧式 HTTP+SSE（`/mcp/sse`），全量对等需要，保留并改写；`sessions` 改为 Redis 存储；`configured.rs` 删除 stdio 分支、新增上游 SSE 客户端与全部认证变体；逐模块处理见 §8.10.21 |
| api-http | gateway、gateway-inference、gateway-auth（形状参考） | REWORK |
| app::inference + infra-providers-* | inference、inference-chat、inference-messages、inference-responses | REWORK：provider 分发逻辑并入适配器与 Router；`inference-responses/src/ids.rs` 的 id 编码思路参考用于 §8.15 的来源编码；`websocket.rs`（Responses WebSocket）按 §8.18.4.3 的 Session 形态重写 |
| infra-cache-semantic | cache-redis-semantic、cache-valkey-semantic、cache-qdrant-semantic | REWORK：按 §8.5 的新缓存接口重写外壳，保留向量检索逻辑（全量对等需要） |
| infra-cache-object | cache-s3、cache-gcs、cache-azure-blob | REWORK（同上） |
| infra-clickhouse | storage-clickhouse、spend-clickhouse | REWORK：作为 spend sink 集成（§8.19），不替代 PG 账本 |
| sandbox-runner | —（官方无对应 crate） | 新写（§8.10.13）；`gateway-mcp/examples/stdio_proxy.rs` 依赖 Python 测试夹具，DROP |
| infra-secrets | secrets-cyberark | PORT（全量对等需要） |
| app::inference（ocr、transcription） | inference-ocr、inference-transcription | REWORK：按 §8.18 端点族重写外壳，保留 provider 转换逻辑（旧系统 OCR 已由 `litellm/rust_bridge` 调用该 crate，§7.3.1） |
| — | host、host-http、host-native、host-python、python-bridge、python-compat、callbacks-legacy-python、coroutine、testkit、litellm、router、router-core、router-types、config、core-utils、db、gateway-management、gateway-ui、cache（trait 面过宽）、cache-disk、cache-response | DROP：Python 胶水层，或被新架构取代（`router` 依赖 `os.environ/` 与 pydantic 布尔解析；`cache-disk` 模仿 Python diskcache 格式，本地磁盘缓存能力由 infra-cache-memory 的容量配置覆盖，在附录 A 中按"不适用"附理由记录） |
| — | cache-testing、db-testing、redis-testing、inference-testing | DROP；测试辅助在 `tests/test_suite` 中按 §11 的规则重写 |

本矩阵覆盖官方 workspace 全部 73 个 crate（逐一核对官方 `litellm-rust/crates/` 目录）。

## 13. 一刀切上线

**[决定] 不回退到 Python，彻底清理 Python。** 切换是单向的：切换完成即下线旧 Python 系统并从环境中移除，此后不存在任何可回退的 Python 实例。

**切换前门禁**（全部满足才允许切换，任何一项不满足即推迟）：
1. 附录 A 对等矩阵 100% 为"已验收"或带审阅理由的"不适用"（`xtask parity`，§11）。
2. 零 Python 门禁通过（§2.4，`xtask zero-python`）。
3. §11 严格发布模式全部通过，包括附录 A.1 全部 provider 的验收（凭证由用户提供，§11）、官方 SDK 契约测试、故障注入与压测（含同步提交）。
4. **离线回放验收 [设计方决定，全量对等修订]**：用户没有历史生产数据，也不存在可镜像的旧系统生产流量（用户决定），因此不做在线影子流量。改为离线回放已录制的真实 `(request, upstream response)` 对：覆盖无状态族（chat、messages、embeddings、images、audio、rerank 等），逐项对比路由决策、错误映射、用量归一化与成本计算，偏差超过阈值的条目必须修复或在矩阵中记录理由。有状态族（Responses 续接与 background、realtime、MCP 会话、batches、files、托管资源）在预发环境做完整的上线演练，用真实 provider 验收。覆盖范围、预言机（O1 经审阅的 `expect.toml`、O2 provider 自身的用量/成本导出对账）、单元 `(provider, family, mode)` 的最少样本数、比较字段 F1–F10 与易变字段清单、偏差阈值（O1 精确 0 偏差，O2 按公式）、通过判定与豁免流程已于 P0-R 冻结，以 `docs/adrs/adr_010_offline_replay_acceptance.md` 为验收标准：豁免只能锚定到附录 A 的"不适用"行或已编号的设计条目，批准人为用户或其代理人且不得是提议人；全部单元的录制须在切换前 90 天内完成；有状态族按 adr_010 §8 以 `record` 模式在预发演练验收。
5. 新系统中已建立全部组织、团队、模型、凭证与授权文件，并完成内部流量灰度（灰度期间的租户只在新系统中使用）。

**对等基线冻结 [设计方决定]**：附录 A 取自参考仓库 `main` 的 `a713ed6bab`（2026-10-31）。实现期间上游 Python 仍在演进，为避免对等目标持续移动：以该 commit 为对等基线；每季度对上游新增能力做一次增量分诊（纳入或记为不适用），结果写入附录 A；在计划中设"对等冻结日"，此后上游新增能力不再进入本次上线的门禁。回放录制的 90 天新鲜度窗口与对等冻结日在路线图 P12 中一并排期（adr_010）。

**上线 [决定：不做迁移，无历史数据]**：用户没有历史数据，因此不存在数据迁移、预算期初余额、在途异步作业或历史 spend 的处置问题，上线即新系统首次投入生产。客户端配置新系统的 base URL 与新 key；若环境中存在任何试用中的 Python LiteLLM 实例，在上线的同一维护窗口内停止。

**回滚只在 Rust 系统内部进行**：
- 版本回退：回退到上一个 Rust 版本。schema 变更遵循 §9 的 DDL 流程，并保证同一 schema 版本内的二进制可以互相回退；跨 schema 的回退需要按 §9 的"备份 → 重建 → 恢复"执行。
- 功能开关：新上线的能力（新 provider 家族、新端点族、智能路由、guardrail 等）在引导配置中可单独关闭，故障时只关闭出问题的能力。
- 配置回退：配置与路由策略的变更有审计记录与版本，可回退到上一个已知良好的版本。
- 由于没有退路，切换后的第一个周期按值守模式运行：缩短告警阈值，并保持实现团队随时待命。

**清理**：上线后环境中不保留任何 Python LiteLLM 实例、镜像、部署配置与运维脚本（§2.4）。

**上线 runbook** 明确"不可回头点"（客户端切到新入口）与中止判据：在不可回头点之前发现门禁未满足即中止上线，这不属于"回退到 Python"。

**长连接与发布**：滚动发布时按连接类型排空：普通流在 `shutdown_grace` 内完成；realtime WebSocket 与 Responses WebSocket 断开时按 §8.18.5.4 结算，客户端按协议重连；MCP 会话以 `Last-Event-ID` 续传（§8.10.5）；background Responses 在 `shutdown_grace` 内继续执行，到期仍未完成的主动取消上游并按 `PartialEvidence` 结算、状态 `failed`（`gateway_shutdown`），上游流不可迁移，因此不做跨实例接管（§8.18.4.1）；异步作业的轮询由其他实例继续（§8.18.6.3）。

### 13.1 灾备

| 组件 | RPO | RTO（目标，计划阶段按环境冻结） | 恢复方式 |
|---|---|---|---|
| PostgreSQL 节点故障 | 0，仅限满足 §4.1 的已确认提交 | 分钟级 | 安全故障切换到包含已确认 WAL 的同步副本 |
| PostgreSQL 逻辑损坏与 PITR | 不承诺 0，恢复点至停写点的数据必须另行核对 | 取决于证据恢复与核对，不能沿用分钟级承诺 | 保留原时间线和 WAL，在隔离副本提取责任记录，按下文恢复门禁处理 |
| Redis | 不保证（不保存财务事实） | 秒级 | 全部丢失时：限流窗口与并发许可清零（短时间内可能放宽，告警）、cooldown 与亲和重建、缓存冷启动、UI 会话失效需重新登录、MCP 会话元数据与事件缓存丢失（客户端需重建会话，`Last-Event-ID` 续传失效）、跨实例 pub/sub 转交中断期间 MCP 服务端推送丢失；账本与预算不受影响 |
| KEK | 0（必须存于有备份的外部 secret manager） | 取决于 secret manager | KEK 丢失且无备份 = 其包裹的凭证、Responses 正文、缓存不可恢复：凭证需重新录入，Responses 视为过期，不影响账本 |
| 实例 | 无状态 | 秒级 | 重新调度；未决 operation 由恢复任务接管（§8.7） |

PITR 前先停用所有数据面与旧恢复 worker 的写入及上游调用能力，确认旧 worker 已终止，保留原集群快照、完整可用 WAL、timeline history 与备份，不能在恢复新库后覆盖这些证据。PITR 只恢复指定时间点的数据库状态，不会撤销之后发生的上游费用。原时间线须在隔离环境恢复，经过损坏范围检查后提取恢复点到停写点的 operation、reservation、价格版本、租户归属、结算和幂等墓碑，不能仅按 provider 账单创建缺少本地归属的新记录。时间点与时间线语义参见 [PostgreSQL PITR 文档](https://www.postgresql.org/docs/15/continuous-archiving.html)，核对日期为 2026-10-31

新库在核对完成前保持维护模式，禁止新计费调用与自动恢复重放。用原 operation/event id 幂等导入可信记录，在隔离状态重建并核对预算账户与 rollup，保留可能已发送调用的 uncertain 责任及预占。provider 账单仅作为用量证据，必须能关联到本地 operation，汇总金额不能替代租户归属。证据不足或原时间线无法恢复时保持阻断并升级人工处理，不能默认零费用、释放未知预占或承诺无损恢复。恢复门禁还要核对恢复点之后的 key 吊销、权限收窄与资源删除，避免旧权限或已删除正文复活。只有责任记录、预算、去重与授权状态均核对完成并留存审计，才允许解除维护模式

V1 为单区域部署；跨区域主备不在 V1 范围，扩展点为 PG 跨区域副本与只读的跨区域入口。

## 14. ADR 清单（实现阶段写入 `docs/adrs/`）

下表编号仅用于本设计引用，正式 ADR 编号接续已有目录，不覆盖既有 usage ADR

P0-R 已写入的正式 ADR：`adr_007`（性能门槛与基准基线，§10、§11、§15）、`adr_008`（MCP 会话恢复，对应下表 ADR-019 的实现方案，§8.10.3、§8.10.5）、`adr_009`（SAML 库选择，§8.21.4；已被 `adr_034` 取代）、`adr_010`（离线回放验收，§11、§13）。

P1 已写入的正式 ADR：`adr_011`（DB 配置与 LISTEN/NOTIFY 快照，§8.12，设计 ADR-006）、`adr_012`（凭证信封加密，§8.13，设计 ADR-007）、`adr_013`（运行环境前提，§4.1、§13.1，设计 ADR-013）、`adr_014`（后台任务选主与围栏，§8.16，设计 ADR-020）、`adr_015`（价格版本与目录完整内容，§8.8，设计 ADR-025）、`adr_016`（范围化 config_revision，§8.12，设计 ADR-026）。

P2 已写入的正式 ADR（实现期回写（P2））：`adr_017`（PG 是预算与账本的唯一权威，§8.2、§8.7，设计 ADR-004）、`adr_018`（每 attempt 独立 operation 与不分区幂等记录，§8.7、§8.7.1、§8.16，设计 ADR-005）、`adr_019`（全局 + 组织私有资源归属，§6.1、§6.3，设计 ADR-010）、`adr_020`（调用前持久化意图、提交结算后返回成功，§8.7、§8.7.1，设计 ADR-012）、`adr_021`（fan-out part 批量准入与结算，§8.7、§8.18.1，设计 ADR-027）、`adr_022`（G3 先以事务级驱动测量，含 HTTP 项的延迟门槛在 P3 以 k6 测量；修订 `adr_007` §6 G3 与 §7，§10、§11、§15，无设计编号）。

P3 已写入的正式 ADR（实现期回写（P3），计划 Task 45）：`adr_023`（provider 为直接的对象安全 async trait，§7.2，设计 ADR-001）、`adr_024`（协议族加显式桥接，§7.1、§7.5，设计 ADR-002）、`adr_025`（编译期插件，§8.6，设计 ADR-008）、`adr_026`（推理缓存与 Responses 分离，§8.5，设计 ADR-015）、`adr_027`（单跳桥接与有损 fallback 默认禁止，§7.5.1，设计 ADR-016）、`adr_028`（候选选择唯一顺序，§8.3，设计 ADR-017）、`adr_029`（流式提交点与提交点后续写，§8.3，设计 ADR-018）、`adr_030`（连续性域与来源编码，§8.3、§8.15，设计 ADR-024）、`adr_031`（请求级控制参数命名空间，§8.4.1，设计 ADR-036）、`adr_032`（声明式 provider spec，§7.4，设计 ADR-037）。

P6 已写入的正式 ADR（实现期回写（P6），计划 Task 32）：`adr_033`（授权为 Ed25519 签名的离线授权文件，`FeatureId` 注册表是受控能力唯一清单，§8.17，设计 ADR-030）；另有无设计编号的 `adr_034`（SAML 验签改走纯 Rust，取代 `adr_009`，§8.21.4，2026-11-03 已写入）。

**两套编号的对应**：正文中 `ADR-0xx` 一律指下表的设计编号；`adr_0xx` 一律指 `docs/adrs/` 下的正式文件。已有文件的设计编号：ADR-003 → `adr_002_calendar_aligned_budget_periods.md`；ADR-009 → `adr_003_delete_old_implementation_on_branch.md`；ADR-019 → `adr_008_mcp_session_resumption_with_rmcp.md`（实现方案）；ADR-021 → `adr_004_disjoint_usage_fields.md`；ADR-023 → `adr_005_settlement_basis_matrix.md`；ADR-028 → `adr_006_full_replacement_zero_python.md`；**P1 写入**：ADR-006 → `adr_011_db_config_listen_notify_snapshots.md`，ADR-007 → `adr_012_credential_envelope_encryption.md`，ADR-013 → `adr_013_runtime_environment_assumptions.md`，ADR-020 → `adr_014_job_scheduler_advisory_lock_leader_epoch.md`，ADR-025 → `adr_015_price_version_catalog_content.md`，ADR-026 → `adr_016_scoped_config_revision.md`；**P2 写入**（实现期回写（P2），计划 Task 24）：ADR-004 → `adr_017_pg_sole_budget_and_ledger_authority.md`，ADR-005 → `adr_018_per_attempt_operation_and_unpartitioned_idempotency.md`，ADR-010 → `adr_019_global_and_org_private_resource_ownership.md`，ADR-012 → `adr_020_intent_before_call_and_settle_before_success.md`，ADR-027 → `adr_021_fan_out_parts_batched_admission.md`；**P3 写入**（实现期回写（P3），计划 Task 45）：ADR-001 → `adr_023_direct_async_provider_traits.md`，ADR-002 → `adr_024_protocol_families_and_explicit_bridges.md`，ADR-008 → `adr_025_compile_time_plugins.md`，ADR-015 → `adr_026_cache_separate_from_responses.md`，ADR-016 → `adr_027_single_hop_bridges.md`，ADR-017 → `adr_028_candidate_selection_order.md`，ADR-018 → `adr_029_streaming_commit_point.md`，ADR-024 → `adr_030_continuity_domains_and_sealed_provenance.md`，ADR-036 → `adr_031_request_controls_namespace.md`，ADR-037 → `adr_032_declarative_provider_specs.md`；**P6 写入**（实现期回写（P6），计划 Task 32）：ADR-030 → `adr_033_offline_license_mechanism.md`。`adr_001`（provider 专有 usage 字段作为 usage extras，参考仓库既有）、`adr_007`、`adr_009`、`adr_010`、`adr_022`（G3 先以事务级驱动测量，修订 `adr_007` §6 G3 与 §7，计划 D2）、`adr_034`（SAML 验签改走纯 Rust，取代 `adr_009`）没有对应的设计编号。其余设计编号尚无文件，按路线图"ADR 归属"表在所属阶段写入，届时在本段补充对应。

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
| 015 | 推理缓存与 Responses 资源分离，输出检查先于发送 |
| 016 | 桥接矩阵：单跳桥接、禁止链式，对话中途有损 fallback 默认禁止 |
| 017 | 候选选择唯一顺序：授权 → 连续性域 → 健康/容量 → 过滤器 → 亲和 → 策略；cooldown 只用熔断器 FSM 一种模型，FSM 在 domain |
| 018 | 流式提交点为第一个内容事件，此前缓冲元事件并允许重试 |
| 019 | MCP 会话元数据存 Redis，SSE 流由持有实例发送、跨实例经 pub/sub 转交，支持 sampling/elicitation 等会话能力 |
| 020 | 后台任务统一调度，选主用直连 DSN 上的 advisory lock |
| 021 | Usage 为互不相交的计量字段集合，各 provider 显式映射 |
| 022 | Responses item 按内容 hash 去重存储（mark-and-sweep 回收），访问校验为 team + 创建者（ServiceAccount）两层 |
| 023 | 结算依据矩阵（Authoritative / ProvenZero / ContractEstimated / PartialEvidence / Unknown），只有 Unknown 进入 uncertain |
| 024 | 连续性域替代单 deployment 钉选，来源编码使用 AEAD 并只在已授权候选内生效 |
| 025 | price_version = (目录版本, 覆盖价版本)，目录存完整内容，费用上界规则随目录版本化 |
| 026 | config_revision 按作用域（global + 每组织）分行，缓存清空范围不超过单个组织 |
| 027 | fan-out 子调用以 part_index 区分，批量准入与结算 |
| 028 | 完整替换 Python：全量能力对等（附录 A 为唯一权威清单）后单向切换，零 Python 适用于仓库、构建、测试、工具、部署与运维 |
| 029 | 回滚只在 Rust 系统内进行（版本、能力开关、配置），不回退到 Python |
| 030 | 授权机制：Ed25519 签名的离线授权文件，`FeatureId` 注册表为受控能力唯一清单（正式文件 `adr_033`） |
| 031 | 用户自定义扩展（自定义 callback、custom_code guardrail、自定义认证）以 webhook 与 CEL 取代用户 Python 代码 |
| 032 | provider 按五个家族实现，OpenAI 兼容家族以声明式配置为主 |
| 033 | 端点族分 Call、Session、Resource、AsyncJob 四种管道形态，共享同一组服务；托管资源为随机网关 id + 1:N 绑定；`async_pending` 只用于 provider 持有执行的异步作业，background Responses 走 dispatched + 租约 |
| 034 | 附属 operation：guardrail、智能路由、语义缓存、RAG 子调用与主调用同一准入与结算事务，operation 唯一键增加 `slot` |
| 035 | 事件投递为单写者排序器（选主）+ 每目的地游标，结算事务只写一行 outbox |
| 036 | 请求级控制参数只经 `litellm` 命名空间与 `x-litellm-*` 头传入，强类型解析与静态放行规则 |
| 037 | OpenAI 兼容 provider 由声明式 spec 描述，结算契约与费用上界随价格版本固定；桥接矩阵扩展为 7 个对话协议、18 个直接桥接器 |
| 038 | sandbox-runner 为独立服务，网关不执行用户代码、不持有任何 sandbox 后端凭证 |
| 039 | 网关只有一个 OAuth 授权服务器，MCP 客户端与 CLI 共用 |
| 040 | 请求与错误日志异步批量写入、尽力而为，金额只从账本读取 |

## 15. 风险

| 风险 | 影响 | 缓解 |
|---|---|---|
| Provider 边角行为（参数差异、流式事件格式）重写后回归 | 高 | 优先移植官方已有转换代码；录制真实响应回放；live 测试 |
| 全量对等的工程规模 | 极高 | 对等目标约为 103 万行 Python 与 55 万行管理 UI 的全部能力（附录 A：215 个 provider、908 条路由能力、56 + 40 余个 callback 名称、64 guardrail、请求级参数与交付物等），工期以年计。缓解：家族化实现与声明式配置降低 provider 边际成本；附录 A 作为唯一进度清单；实现计划按能力域分阶段，但切换只在全部完成后进行一次 |
| 一刀切且不可回退到 Python | 极高 | 切换前门禁（§13：对等矩阵 100%、离线回放验收、严格发布模式）；Rust 系统内的版本、能力开关、配置三层回滚；切换后值守期 |
| 约 190 个非样板 provider 的真实凭证 | 中 | 用户已决定全部提供（§11）；风险转为凭证到位的时间与费用，按家族里程碑跟踪，任一 provider 凭证缺失即阻塞其验收与最终切换 |
| 旧系统中依赖用户 Python 代码的扩展（自定义 callback、custom_code guardrail、自定义认证） | 中 | 以 webhook 与 CEL 取代（§8.19、§8.20、§8.21）；使用方需在切换前改造，切换前清点在用情况 |
| 企业能力只能黑盒重新实现 | 中 | 依据公开文档与接口行为设计，附录 A 中 `[ENT]` 项单独评审，禁止参考 `enterprise/` 代码 |
| 盘点盲区（运行时注册的路由、未登记的 callback、需确认的平台功能） | 中 | 已于 P0-R 逐项读源码确认，结论连同证据路径已回写正文（§8.18.0、§8.19.2、§8.20.10、§8.23、§8.24、§8.25.2）与附录 A（A.2 新增 11 条运行时注册路由与生效者表、A.3 状态列），见提交 `99c26cb1b6` |
| Gemini / Azure OpenAI / Cohere / embeddings 需新写 | 中 | 排在 provider 阶段前部；参考 Python 实现的行为（只读参考，不复刻其结构） |
| Responses 状态链展开放大 input（长链 → 大请求、高成本） | 中 | 快照深度与输入容量限制，硬预算按 §8.2 的费用上界预占 |
| "删除重建"DDL 规范与生产账本保留的张力 | 中 | §9 DDL 变更流程：备份 → 重建 → 转换脚本恢复 → 校验 |
| 多实例下限流/预算的并发正确性 | 高 | 限流使用 Redis Lua，财务使用 PG 事务，验证并发及崩溃恢复 |
| 同租户预算账户争用与同步复制延迟 | 高 | 门槛已于 P0-R 冻结为 adr_007 G3（同租户热点账户吞吐），不以异步记账绕过；adr_007 估计包络下热点组织上限约 200 计费请求/s，G3 是最可能不通过的门槛，P2 早期即测量（路线图 P2）。G3 失败时按 adr_007 §7 区分：效率 < 0.7 先修实现，≥ 0.7 触发下述分片评审。同一组织的每个计费请求在准入和结算时都要锁 org/team 级 `budget_accounts` 行，高并发下在热行上串行化。若实测不达标，备选方向是账户分片（一个逻辑账户拆为 k 个子账户，额度按片切分并在片间再平衡），该方案会改变 §8.2 的判定逻辑，需单独设计评审后才能采用。**实现期回写（P2，`adr_022`）**：P2 以事务级驱动先测 G3 吞吐（含 HTTP 项的延迟上限在 P3 以 k6 测量）；按代码结构，结算 S3 在 S2 取得的组织账户锁内写 rollup，org/team rollup 行的写入成本因此计入 `H_set` 的锁持有时间（本地非一致冒烟的锁持有 p50 约 3.0 ms（结算）对 1.1 ms（准入）与之相符，不构成判定），若采用账户分片，这些 rollup 行会成为下一个按组织串行的点，评审必须一并覆盖。**[用户决定]**（计划 E-G3-1，2026-11-01、2026-11-02）：adr_007 §2 环境上的正式测量仍是 P2 退出前提，在此之前 P2 工作临时继续，失败时触发本行评审并可能返工 |
| 每个计费请求 3 次同步复制的 PG 事务 | 高 | 计入 §10 的往返预算并在压测中单列；不合并 reserved 与 dispatched（合并后崩溃时无法区分"未发送"与"可能已执行"） |
| Codex 加密 reasoning 与跨 deployment 路由 | 中 | §8.3 连续性域 + AEAD 来源编码；域内全部不可用时按配置剥离或报错 |
| MCP 有状态会话的多实例复杂度 | 中 | 会话元数据外置 Redis、流跨实例转交、`Last-Event-ID` 续传（§8.10），在故障注入测试中覆盖实例下线 |
| 无上游查询能力的未知费用 | 中（结算依据矩阵后只剩真正 Unknown 的情形） | 保留预占及人工核对（§8.7.1），积压按 (org, deployment) 隔离 |
| PartialEvidence 与 ContractEstimated 账单与上游实际有偏差 | 中 | 结算带 `settlement_basis` 与证据可追溯；safety_factor ≥ 1 偏向多计；按月用 provider 账单对账并调整系数 |
| 硬预算上界过于保守导致频繁 402 | 中 | 优先使用 provider count_tokens 作为输入上界（§7.2）；压测中统计预占/实际费用比 |
| billing_operations 主表膨胀 | 中 | 围栏期限后归档（§8.7.1），主表只保留近期与未决记录 |
| 删除 Python 代码后参考不便 | 低 | 主 checkout 保持 `main`；移植矩阵逐项注明来源路径 |
| `rmcp` 对 Redis 会话恢复的接口支持不足 | 中 | P0-R 已原型验证（rmcp 3.8.0，adr_008）：rmcp 自带扩展点不足以防止跨会话回放（S7）与双持有者（S8），在 `infra-mcp` 内实现包装 `LocalSessionManager` 的 `GatewaySessionManager` 加 Redis 存储与 axum 所有权层（§8.10.5）；真实 Redis 与实例 kill 场景为 P7 后续测试 |
| stdio 包模式（npm/pypi/deno）的供应链风险 | 中 | 精确版本 + integrity + runner 的镜像代理 + egress 默认拒绝（§8.10.13） |
| SAML 验签依赖年轻、单维护者的纯 Rust 引擎（`bergshamra`），默认值不安全，且 V1 不支持加密断言（原方案 `samael` 加 libxml2、xmlsec1、OpenSSL 系统库，见 ADR 009，已被 ADR 034 取代） | 中 | 无系统 C 库；`bergshamra`/`uppsala` 精确版本钉死并 vendor，网关自有 `SamlVerifier` 包装收紧全部不安全默认值并实现 10 项防线，库类型不进入 `app`/`domain`（可替换边界）；攻击套件进 CI，另设仅测试用的 xmlsec1 交叉验证作业；季度复审；触发条件与回退路径见 adr_034（§8.21.4）。加密断言缺口见附录 A.3.7 |
| outbox 排序器单写者成为事件吞吐瓶颈 | 中 | 单批 5000 行、预计单事务 < 50 ms；目标 5,000 events/s，门槛已冻结为 adr_007 G6a–G6c；leader 切换期间事件只在 outbox 堆积（§8.19.3） |
| 异步作业与托管资源的 provider 侧状态与网关不一致（作业丢失、资源残留） | 中 | 轮询 fencing、deadline 转 uncertain、补偿任务与 `orphaned` 告警，人工核对可定位 provider 作业（§8.18.6、§8.18.7） |
| 离线授权无法对抗有 DB 超级用户权限、有意篡改全部追加表的运营者 | 低 | 只保证意外或随意的回拨可被发现，用短有效期授权限制滥用时长（§8.17.7） |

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
| 一 | P1 EndUser 上限后跳过默认策略 | §6.1、§8.2，未知身份仍绑定默认策略，满额拒绝，并发创建在配额行锁内检查（E-T20-1） |
| 一 | P1 密钥领取、hash 存储与幂等响应冲突 | §6.1、§6.6、§8.1、§8.11、§9，领取时才生成 secret，敏感响应不入幂等表，重复签发返回冲突并提供撤销恢复路径 |
| 一 | P1 缓存绕过 fallback 授权 | §4.2、§8.5，缓存记录实际来源，命中后重新授权，失败按 miss 处理 |
| 二 | P1 字节估算不构成硬预算上界 | §5.3、§8.2，按模型与模态验证全部计费单元，无法界定则拒绝硬预算调用 |
| 二 | P1 配置更新漏通知后无法收敛 | §8.1、§8.12、§9，事务 revision 与 NOTIFY，先 LISTEN 后快照，定期校验兜底 |
| 二 | P1 PITR 不能靠 provider 账单恢复归属 | §13.1，拆分故障类型的 RPO/RTO，保留原时间线，核对责任与授权状态后解除维护模式 |
| 三 | P2 Responses 非 completed 的读取与清理缺失 | §6.6、§8.15、§9，三个生成终态都可读取、删除及过期，续接单独限制，迟到结算不复活资源 |
| 三 | P2 provider 公共层不在依赖白名单 | §5.2，仅允许具体 provider 适配器依赖 core，禁止反向边与环 |

**第四次审阅（2026-10-31，独立 reviewer，三轮顺序执行）**：共 53 项（P0 1、P1 21、P2 31）。引用的参考代码抽查属实：`cooldown_handlers.py:480-555`（上一版 §8.3 对旧规则的转述有误，本次逐条修正）、`stream_usage_injection.py`（旧系统仅在配置时注入，上一版把它当作"一律注入"的依据有误，本次改标为新行为）、`ids.rs`（普通 base64，无完整性保护）。P0 的处理方式由用户决定为"结算依据矩阵"。全部 53 项已修改正文：

| 主题 | 涉及发现 | 修订位置 |
|---|---|---|
| 结算依据矩阵、estimated 与 uncertain 矛盾（P0） | R1-1、R2-1 | §6.6、§8.4、§8.7.1 |
| billing_operations 迁移表、租约与 PG RTO、人工核对、墓碑围栏、积压隔离 | R1-2、R2-6、R2-7、R3-1、R3-4 | §6.2、§8.7、§8.7.1、§8.11、§9 |
| fan-out 计费粒度 | R1-3 | §8.7、§9 |
| 费用上界契约、价格版本 | R1-4、R1-5、R3-10 | §7.2、§8.8、§9 |
| EndUser 读取路径、组织行锁、默认策略 | R1-6、R2-3、R2-17 | §6.1、§8.2 |
| KEK 分发门槛、凭证缓存版本 | R1-7 | §8.13、§9 |
| ServiceAccount 与领取、Responses 归属 | R1-8、R2-5 | §6.1、§6.2、§8.15、§9 |
| 导出产物存储 | R1-9 | §8.11、§8.16、§9 |
| MCP 定价、预算、调用管道 | R1-10、R2-11 | §6.4、§8.10、§9 |
| 管理 API 资源补全 | R1-11 | §8.11 |
| 删除级联与未决 operation | R1-12、R2-8 | §6.1 |
| 错误分类与协议映射 | R1-13 | §6.5、§7.2 |
| Usage 映射补全 | R1-14 | §6.4 |
| 探活计费归属 | R1-15 | §8.3 |
| 多模态取图 | R1-16 | §4.2、§8.4 |
| 新周期账户行锁顺序 | R1-17 | §8.2 |
| 验收矩阵补全 | R1-18 | §11 |
| 往返清单 | R2-2 | §10 |
| 钉选语义、来源编码防伪 | R2-4、R3-5 | §8.3、§8.15、ADR-017/024 |
| cooldown 规则、FSM 分布式语义与归属层 | R2-9、R2-10 | §8.3 |
| UsageEvent 统一枚举、rollup 维度 | R2-11 | §6.4、§9 |
| spend 查询的 tag 维度 | R2-12 | §8.11 |
| RateLimits 口径、n 倍上界、n 不可 drop | R2-13 | §6.1、§7.2 |
| Call 超时接口 | R2-14 | §7.2、§8.3 |
| 插件结果与配置轴 | R2-15 | §6.6、§8.6 |
| ApiKey 封禁原因与 issued_at | R2-16 | §6.6、§9 |
| §16 计数与核验声明 | R2-18 | 本节 |
| metrics 私有 deployment 标签 | R2-19 | §8.9 |
| Response in_progress 派生、store=false 404 | R2-20 | §6.6、§8.15 |
| 覆盖率 | R2-21 | §11 |
| Redis 续约失败不取消在途请求 | R3-2 | §8.2 |
| revision 范围化、缓存清空范围 | R3-3 | §8.1、§8.12、§9 |
| 插件租户边界 | R3-6 | §6.2、§8.6、§9 |
| 选主 fencing | R3-7 | §8.16、§9 |
| 测试 package、test-support、无内存版财务 repo | R3-8 | §5.1、§11 |
| 昂贵步骤前的轻量闸门 | R3-9 | §4.2、§10 |
| response_items 回收竞态 | R3-11 | §8.15 |
| role × 组件矩阵 | R3-12 | §4.1 |
| SSRF 连接时校验 | R3-13 | §8.14 |
| 发布门禁只验证网关侧 | R3-14 | §13 |

**计数说明**：上一节"第三次审阅"写的"其余 33 项"是按主题合并后的条数，表格按问题拆成 42 行，二者口径不同，并非遗漏。另外，上文"本次未读取源码"一句出自另一次修订，与"证据已抽查"的说法相矛盾；以本节为准，本次修订前已读取并核实上述三处源码。

**范围修订（2026-10-31，用户决定）**：用户明确要求"完整替换 Python，不做任何遗留"，并据此做出四项决定：① 与 Python LiteLLM 全量能力对等后才切换，推翻此前"V1 = 完整网关核心"的范围；② 不回退到 Python，彻底清理；③ 对等矩阵放入本文附录 A；④ 企业能力通过新的授权机制开放。正文相应修订：§1、§2.1–§2.4（新增零 Python 范围与许可证约束）、§5.1（crate 家族化、xtask）、§7.3（provider 覆盖策略）、§8.7.1（`async_pending`）、§8.10（MCP 改为有状态会话并纳入 SSE 上游、OAuth2/DCR/BYOK、OpenAPI→MCP 等）、§8.16（新任务）、§8.17–§8.25（授权、其他端点族、callback 集成、guardrail、身份、告警、平台功能、智能路由、控制台）、§9（新表）、§11（零 Python 与对等矩阵门禁）、§12（此前 DROP 但对等需要的 crate）、§13（单向切换与 Rust 内回滚）、§14（ADR-028–033）、§15（规模与不可回退风险）、附录 A（由脚本从参考源生成的 provider 与路由矩阵，加人工整理的非路由能力清单）。本次范围修订尚未经过独立审阅。

实现计划必须把 §11 的验收场景与附录 A 的每一项映射到具体任务和发布证据，并在设计与计划匹配审查时核对。

**第五次审阅后的整合（2026-10-31）**：把八份详细设计草案整合进正文，草案中的"对其他章节的修订"已逐项并入对应章节，不再单独保留。整合范围：§7.3 重写并新增 §7.4（声明式 provider spec）、§7.5（网关级桥接矩阵，取代 §7.1 原 3×3 矩阵）；新增 §8.4.1（请求级参数）、§8.4.2（通配 deployment 与模型发现）；§8.10（MCP）、§8.11 资源清单、§8.17（授权）、§8.18（端点族与四种管道形态）、§8.19（callback 集成）、§8.20（guardrail）、§8.21（身份）、§8.22（告警）、§8.23（平台功能）、§8.24（智能路由）、§8.25（控制台）整节替换；新增 §8.14.1（K8s Service endpoint）、§8.26（请求与错误日志）、§8.27（CLI、部署产物、VS Code 扩展、Terraform provider）；同步修订 §2.1、§2.2、§4.1–§4.3、§5.1、§5.2、§6.1–§6.6、§7.1、§7.2、§8.1–§8.9、§8.12–§8.16、§9–§15、§17；附录 A.1、A.2 重新生成，A.3.3 替换为 proxy hooks 映射，A.3.1/A.3.2/A.3.6/A.3.8/A.3.9/A.3.10/A.3.11 按草案修订，新增 A.3.13（请求级参数清单）、A.4（交付物与客户端）与 A.4.1（SDK 函数替代）。整合中解决的冲突如下，状态只表示设计已修改：

| 冲突 | 处理 |
|---|---|
| background Responses 的执行与计费（端点草案：只由网关执行、dispatched + 租约、事件表、执行者丢失转 uncertain；平台草案：gateway/native/reject 三种模式、执行者丢失按 PartialEvidence） | 采用端点草案（§8.18.4.1）；上游原生 background 记为"由 §8.18.4.1 取代"，§8.23.11 只保留旧行为与指向；`async_pending` 只用于 provider 持有执行的作业（§8.7.1） |
| operation 唯一键（端点草案加 `slot` 与 `role`；集成草案加 `op_kind`） | 采用 `(request_id, attempt_index, part_index, slot)` 与 `role`，删除 `op_kind`（§8.7、§9） |
| 用量明细（草案中的工具类用量明细、guardrail 用量类型、以工具事件记 sandbox/agent，以及正文中"按工具用量计费"的表述） | 统一为 `UsageDetail::{Llm, Service, Tool, Storage}` + `ServiceUnit`（§6.4）；guardrail、智能路由、语义缓存、语义工具过滤的子调用一律是附属 operation（§8.18.8），模型类子调用明细为 `Llm` 并带 `role` 与 `origin`；`Tool` 只用于 MCP 工具调用 |
| MCP 有价格工具调用在 dispatched 后崩溃（MCP 草案：按价格表 Authoritative；原迁移表：转 uncertain） | 作为契约支持的例外显式加入 §8.7.1 迁移表 |
| 平台草案新增结算依据 `ContractFixed`、`SubscriptionCovered` | 不新增：PTU 固定成本用 `accrue`（ContractEstimated），订阅覆盖用 `charge_policy = MeteredOnly`（§8.7.1、§8.23.20） |
| 免费额度计数三种写法（`free_quota_counters`、`free_tier_counters`、`budget_accounts` 的 free_tier 作用域） | 统一为 `free_quota_counters(credential_id, shared_group, period_start)`，锁顺序第 ④ 位（§8.2） |
| 预算拒绝状态码（集成草案保留旧 422 的兼容开关，session 预算可回到 429） | 删除兼容开关，用户已决定不兼容：硬预算与 session 预算拒绝只返回 402（附录 A.3.3） |
| 兼容路由与迁移（平台草案的 `api-http::compat` 旧路径、`/health/license` 别名、`/guardrails/apply_guardrail` 别名、`/telemetry/*` 兼容路由、迁移脚本、旧配置导入） | 全部删除；旧路径只在附录 A.2 中用于对等核对，不读取旧配置、不迁移旧数据（§2.1、§13） |
| outbox 投递（原文：多实例 SKIP LOCKED、不需要选主） | 改为选主的单写者排序器 + 每目的地游标（§8.19.3），§8.6 的 `Plugin::on_event` 删除，§8.7、§8.16 同步 |
| sandbox-runner 边界（MCP 草案：mTLS + 短期 JWS 的 HTTP 接口、PG schema `sandbox`、e2b/opensandbox 是 runner 后端；平台草案：gRPC、网关内 `infra-sandbox-remote`、`hsk_` 回调令牌） | 采用 MCP 草案（§8.10.13）：网关不持有任何 sandbox 后端凭证，harness 回调凭证为 `sandbox_session` 临时 key；附录 A.1 中 e2b、opensandbox 归 sandbox-runner |
| OAuth 授权服务器（MCP 授权服务器、控制台草案的 CLI 授权服务器 `/auth/v1/oauth/*`、身份草案的 `/auth/cli/*` 轮询流程） | 合并为 §8.10.12 的一个授权服务器，CLI 与 MCP 客户端共用，表为 `oauth_clients`、`oauth_grants`（§8.27.1） |
| 公共认证端点前缀（身份草案 `/auth/*`，控制台草案 `/auth/v1/*`） | 统一为 `/auth/v1/*`（§8.21.14） |
| 管理 API 资源命名（控制台草案的完整清单与各草案的详细资源表不一致：`jwt-auth-configs`、`scim-tokens`、`auth-webhooks`、`ip-allowlists`、`plugin-marketplace`、`harness-profiles`、`email-templates`、`tools/*`、`routing_defaults` 表、提交审批表等） | §8.11 的清单改为指向各详细资源表（§8.10.23、§8.17.15、§8.21.14、§8.22.6、§8.23.26），重复的资源与表按详细设计合并 |
| 访问组、工具策略、公开标记、健康检查与请求统计的重复建模 | MCP access group 并入 `access_groups`；工具策略存 `tool_policies`；MCP 公开用 `public_listing`；`health_checks` 并入 `deployment_health_checks`；`request_stat_rollups` 并入 `request_rollups` |
| 未授权时的受控管理面（控制台草案："只读"） | 采用授权草案：只允许收窄、禁用、删除（§8.17.5、§8.25.1） |
| request_id 格式 | `req_` + ULID，响应头仍为 `x-request-id`（§4.3） |
| Rust SDK 的表述（控制台草案：只发布 `litellm-client`；provider 草案：Rust crate 不承诺 semver） | §2.2：唯一稳定契约是 HTTP API，`litellm-client` 作为 HTTP 客户端发布，是否承诺 semver 待用户决定 |
| 产品遥测、Lens、Moyai（控制台草案记为不适用，平台草案给出实现设计） | 保留平台草案的实现设计，是否实现列为待用户决定（附录 A.4、§16.1） |
| Prometheus 租户标签（集成草案可选开启，§8.9 原文禁止） | 默认禁止，引导配置可显式开启并受序列上限折叠（§8.9、§8.19.7） |
| §5.2 的 provider 白名单仍写 `misc` | 改为 §5.1 的全部具体 crate，并加入集成、guardrail 的 core/族依赖边与 client、cli、sandbox-runner、license-signer 的依赖规则 |
| generateContent 的无前缀路径别名 | 删除，遵守 §2.1"不提供路径别名" |

### 16.1 原待定事项及其决定

以下 9 项原为待定。2026-11-01 用户授权设计方直接决定并进入实现（"完成直接写计划，按照 tdd subagent 方式执行计划，不用我再批准"），各项已在正文相应位置改为 **[设计方决定，经用户授权代决 2026-11-01]**，用户可随时推翻：

1. 附录 A.2 中 30 条源码定义但未接入旧 app 的路由（主要是 ROI calculator）：按死代码记为不适用，还是把其能力纳入对等范围。 → 已决定：不适用（旧系统未挂载）。P0-R（R1-c N1）进一步确认 ROI calculator 已于参考源提交 `eeb192d4a7`（对等基准 `a713ed6bab` 的祖先）正式退役，旧系统可达的 ROI 能力为零，§8.23.15 整节改为不适用，相关表、任务、凭证类型与 `roi/*` 资源已删除；对等目标以 `a713ed6bab` 为准。若需该能力，按新增能力从 git 历史重新设计。
2. Lens 远程适配：记为不适用，还是按 §8.23.13 实现（附录 A.4）。 → 已决定：不适用；由请求日志、内置基础 trace 浏览与用户自有 OTel 后端取代。
3. 产品遥测：记为不适用，还是按 §8.23.12 实现（附录 A.4）。 → 已决定：不适用（不向厂商回传数据）。
4. Moyai quick-connect：记为不适用，还是按 §8.23.24 实现（附录 A.4）。 → 已决定：不适用（只对接 BerriAI 外部产品，无公开契约）。
5. 控制台是否需要自建 trace 浏览器，还是只跳转到用户自己的 OTel 后端（§8.25.2 的 lens 页）。 → 已决定：内置基础 trace 浏览，深度分析跳转用户自有 OTel 后端。
6. Homebrew 是否额外提供 `lite` 命令别名（§8.27.4）。 → 已决定：提供 `lite` 别名。
7. 是否以安全设计为由取消"把 virtual key 明文写入外部 secret manager"（附录 A.3.3 的 key_management_event_hooks）。 → 已决定：按对等保留为显式开启的能力（platform_admin 配置、组织开启、不读回）。
8. `litellm-client` 是否承诺 semver 稳定（§2.2）。 → 已决定：semver，主版本与 HTTP API 主版本绑定。
9. `conversation` 请求参数在旧系统中是否被透传给 provider、是否作为对等能力（§8.18.4.6；默认 400 `conversation_not_supported`）。 → 已决定：已核实旧系统透传，按对等支持（`provider_conversations`，§8.18.4.6）。

## 17. 留给实现者的事项

- 各 crate 内部模块划分、私有类型命名。
- 具体退避参数默认值、缓存容量默认值（需写入示例配置并文档化）。**P3 已落地**：重试、cooldown 与超时的默认值见 §8.3 的 P3 回写，L1 容量 256 MiB 与缓存查询超时 200 ms 见 §8.12 的 P3 回写，示例配置为 `config/litellm.example.toml`。
- console 的页面结构与组件库（遵循 OpenAPI 生成的类型）。
- 压测脚本的具体实现（P2，首个可测阶段）。**已于 P0-R 完成**：工具选型（k6 开环 + xtask TTFB 探针）、PG 拓扑、负载模型与性能门槛 G1–G9 已冻结（`docs/adrs/adr_007_performance_gates_and_benchmark_baseline.md`，§10、§11）；门槛数值为初值，P2 首次实测后只能经 ADR 修订，不得无记录放宽
- provider 费用上界与未知用量核对能力矩阵，必须在对应适配器实现前确认，不得以普通估算代替硬预算契约（不属 P0-R，按路线图在 P3/P5 入口确认）。**P3 范围已完成（实现期回写，P3 Task 10，计划 D30）**：15 个样板 provider 的矩阵写入 §7.3.8 末尾，每格带官方文档 URL 与核对日期 2026-11-02；其余 provider 的矩阵在 P5 入口确认
- **已于 P0-R 完成**：附录 A 与正文中原需读源码确认的事实（§8.18.0 旧行为、§8.19.2 callback 端点、`conduct` guardrail 的底层 API、§8.23.22 合规规则、§8.23.21 UI 插件安全模型、附录 A.2 运行时注册路由与多处定义路由的生效者）已逐项确认并回写（§8.18、§8.19.2、§8.20.10、§8.23.21、§8.23.22、§8.24.7、附录 A.2/A.3；ROI calculator 记不适用，§8.23.15）
- **已于 P0-R 完成**：§8.17.4 表 B 四项 `enterprise/` 能力到 `FeatureId` 的归类（只按文件名、MIT 侧调用点与公开文档，未读代码；§8.17.4 表 B 与有意差异说明）
- **已于 P0-R 完成**：离线回放验收的覆盖范围、偏差阈值与对比字段已冻结（`docs/adrs/adr_010_offline_replay_acceptance.md`，§11、§13）
- **已于 P0-R 完成**：rmcp 跨实例会话恢复原型与结论（`docs/adrs/adr_008_mcp_session_resumption_with_rmcp.md`，§8.10.3、§8.10.5）；SAML 库评估（`docs/adrs/adr_009_saml_library_choice.md`，§8.21.4；2026-11-03 已被 `docs/adrs/adr_034_saml_pure_rust_xml_signature.md` 取代，改走纯 Rust）

## 附录 A. 能力对等矩阵

本附录由脚本从参考源生成（`provider_endpoints_support.json`、`litellm/llms/`、`litellm/llms/openai_like/providers.json`、proxy 路由 AST 扫描结果），状态列在实现过程中维护。
**每一行都是上线门禁项**：状态必须为 `已验收`，或经审阅记录为 `不适用`（附理由），才允许切换（§13）。

状态取值：`未开始` / `实现中` / `已验收` / `不适用（附理由）` / `待核实`。

### A.1 Provider × 端点

生成方法见 §7.3.1：四个来源的并集共 232 个名称，其中 215 个 provider 逐行列出，17 个非 provider 条目列在本节末尾。"原生端点"只列代码中存在的 provider 侧实现；JSON 中带 `bridges_to_chat_completion` 的 a2a、messages、generateContent、interactions、responses、text_completion 是网关桥接，可达性由 §7.5 矩阵推导，不在此重复。

家族统计：OpenAI 兼容·纯配置 68，OpenAI 兼容·有差异 50，原生协议 20，云鉴权 18，媒体与工具类 59。

端点缩写：chat（chat completions）、msg（Anthropic messages）、resp（responses）、tc（text completions）、gc（generateContent）、int（interactions）、emb、img（图像生成）、imgedit、imgvar、stt（转写）、tts（语音合成）、rerank、ocr、search、mod（moderations）、rt（realtime）、video、batch、files、ft（fine-tuning）、vs（vector stores）、vsf（vector store files）、cont（containers）、asst（assistants）、evals、skills、ct（count_tokens）、dec（decisions，旧 `systemone`）、extr（extraction）、pt（passthrough）、sandbox、agent、a2a、ragi/ragq（RAG ingest/query）、model_info（模型列表/信息，§8.4.2）。

**实现期回写（P3，计划 D13、D14、E-LIVE-1）** **[设计方决定]**：15 个样板 provider 行的 P3 验收范围为"原生端点"列与 Call 端点 {chat、msg、tc、emb、ct} 的交集，另加 resp（openai、azure、xai 的原生 resp 在 P3 作为桥接器 B2、B4 的目标验收，`/v1/responses` 端点在 P4），其余原生端点随 P4 端点族验收。每行的状态在全部原生端点验收前保持"实现中"（尚无实现的行保持"未开始"），并在状态格里列出范围与已验收端点。"凭证就绪"列在用户提供凭证并完成录制批次前保持"否"；用户已决定不安装 Ollama，ollama 行的真实验证先跳过（欠账登记见路线图）。家族以本表为准：xai、groq、fireworks_ai、together_ai、mistral、deepseek 为"OpenAI 兼容·有差异"，ollama 为"原生协议"（§7.3.8）。

| provider | 家族 | 原生端点（代码核实） | 鉴权 | 差异摘要与证据（provider 目录路径相对 `litellm/llms/`，`proxy/`、`a2a_protocol/`、`responses/`、`interactions/`、`main.py` 相对 `litellm/`） | Rust crate | 凭证就绪 | 状态 |
|---|---|---|---|---|---|---|---|
| `a2a` | 媒体与工具类 | a2a, chat（A2A message 转换） | Bearer / 注册表凭证 | `a2a/chat/transformation.py`、`a2a_protocol/*` | infra-providers-agents | 否 | 未开始 |
| `abliteration` | OpenAI 兼容·纯配置 | chat | Bearer | providers.json：无差异 | infra-providers-compat | 否 | 未开始 |
| `agentcore` | 媒体与工具类 | search, agent（a2a 提供方 bedrock_agentcore） | SigV4 / gateway token | Bedrock AgentCore（`bedrock/search/transformation.py`、`a2a_protocol/providers/bedrock_agentcore`） | infra-providers-aws | 否 | 未开始 |
| `ai21` | OpenAI 兼容·纯配置 | chat | Bearer | 仅参数支持表（`ai21/chat/transformation.py`） | infra-providers-compat | 否 | 未开始 |
| `ai21_chat` | OpenAI 兼容·纯配置 | chat | Bearer | ai21 别名（`openai_compatible_providers`） | infra-providers-compat | 否 | 未开始 |
| `aiand` | OpenAI 兼容·纯配置 | chat, resp, msg | Bearer | providers.json：无差异 | infra-providers-compat | 否 | 未开始 |
| `aihubmix` | OpenAI 兼容·纯配置 | chat | Bearer | providers.json：无差异 | infra-providers-compat | 否 | 未开始 |
| `aiml` | 媒体与工具类 | img, chat | Bearer | chat 为纯配置；图像（`aiml/image_generation/*`） | infra-providers-media | 否 | 未开始 |
| `aiohttp_openai` | 原生协议 | chat | Bearer | 旧系统仅是 openai 的 aiohttp 传输变体（`aiohttp_openai/chat/transformation.py`），新系统折叠为 openai 别名 | infra-providers-openai | 否 | 未开始 |
| `amazon_nova` | OpenAI 兼容·有差异 | chat | Bearer | Nova API（非 Bedrock，API key 鉴权），`transform_response` 覆盖与自有成本计算（`amazon_nova/chat/transformation.py`） | infra-providers-compat | 否 | 未开始 |
| `anthropic` | 原生协议 | msg, chat（适配器内转换）, ct, batch, files, skills, tc（legacy complete） | x-api-key / OAuth Bearer / WIF（anthropic_federation） | beta 头白名单、thinking signature、cache_control 1h、prompt cache 预测（`anthropic/*`）；官方 Rust `llms/src/anthropic` 可移植 | infra-providers-anthropic | 否 | 实现中（适配器与 doc 示例用例已随 Task 32 至 38 交付，真实录制与 live 待 Part B，见路线图 live 验收欠账；P3 范围 = 原生端点 ∩ Call 端点：msg、chat（适配器内转换）、tc、ct；已验收端点：无） |
| `anthropic_text` | 原生协议 | tc（`/v1/complete`） | x-api-key | anthropic legacy completion 变体（`anthropic/completion/transformation.py`）；JSON 误标 skills | infra-providers-anthropic | 否 | 未开始 |
| `anyscale` | OpenAI 兼容·纯配置 | chat | Bearer | 仅在 `openai_compatible_providers` 列表；上游服务可用性以凭证实测为准 | infra-providers-compat | 否 | 未开始 |
| `apertis` | OpenAI 兼容·纯配置 | chat | Bearer | providers.json：max_completion_tokens→max_tokens | infra-providers-compat | 否 | 未开始 |
| `apiserpent` | 媒体与工具类 | search | X-API-Key | `apiserpent/search/transformation.py` | infra-providers-search | 否 | 未开始 |
| `assemblyai` | 媒体与工具类 | chat（LLM gateway，纯配置）, pt（STT 透传） | Bearer / Authorization | providers.json + 透传日志（`assembly_passthrough_logging_handler.py`） | infra-providers-media | 否 | 未开始 |
| `aws_polly` | 媒体与工具类 | tts | SigV4 | `aws_polly/text_to_speech/transformation.py` | infra-providers-aws | 否 | 未开始 |
| `aws_textract` | 媒体与工具类 | ocr | SigV4 | 官方 Rust `llms/src/aws_textract/ocr`（旧系统 OCR 已由 rust_bridge 实现） | infra-providers-aws | 否 | 未开始 |
| `azure` | 云鉴权 | chat, resp, tc, emb, img, imgedit, stt, tts（含 AVA `speech/`）, rt, video, batch, files, ft, vs, cont, asst, dec, search（bing_grounding）, pt | api-key / Azure AD（client secret、用户名密码、token provider） | deployment URL + api-version；o 系列与 GPT-5 规则；PTU 容量（`azure/*`） | infra-providers-openai | 否 | 实现中（适配器与 doc 示例用例已随 Task 32 至 38 交付，真实录制与 live 待 Part B，见路线图 live 验收欠账；P3 范围 = 原生端点 ∩ Call 端点：chat、resp（B2、B4 目标）、tc、emb；已验收端点：无） |
| `azure_ai` | 云鉴权 | chat, msg（Claude）, ct（Claude）, resp, emb（含 Cohere）, img, imgedit, rerank, ocr, vs, agent, dec, pt, model_router | api-key / Azure AD | Foundry：按模型选 OpenAI 形/Anthropic 形；OCR 在官方 Rust `llms/src/azure_ai/ocr` | infra-providers-azure-ai | 否 | 实现中（适配器与 doc 示例用例已随 Task 32 至 38 交付，真实录制与 live 待 Part B，见路线图 live 验收欠账；P3 范围 = 原生端点 ∩ Call 端点：chat、msg（Claude）、ct（Claude）、emb（含 Cohere）；已验收端点：无） |
| `azure_ai/agents` | 云鉴权 | resp（`AzureAIAgentResponsesAPIConfig`）, agent | Azure AD | azure_ai 子路由（`azure_ai/agents/`） | infra-providers-azure-ai | 否 | 未开始 |
| `azure_ai/doc-intelligence` | 云鉴权 | ocr | api-key | azure_ai 子路由（官方 Rust `azure_ai/ocr/document_intelligence`） | infra-providers-azure-ai | 否 | 未开始 |
| `azure_speech` | 云鉴权 | tts（AVA）, pt（`/azure_speech/*`） | Ocp-Apim-Subscription-Key | 透传路由（`proxy/pass_through_endpoints/llm_passthrough_endpoints.py:1836`）与 AVA TTS | infra-providers-openai | 否 | 未开始 |
| `azure_text` | 云鉴权 | tc, cont | api-key / Azure AD | azure legacy completions 变体 | infra-providers-openai | 否 | 未开始 |
| `baseten` | OpenAI 兼容·有差异 | chat, model_info | Bearer（`Api-Key`） | 按 model id 选择 dedicated deployment URL（`baseten/chat.py`） | infra-providers-compat | 否 | 未开始 |
| `bedrock` | 云鉴权 | chat（Converse/Invoke/agentcore/invoke_agent）, msg（Invoke Claude、Claude Platform）, resp, ct, emb, img, imgedit, rerank, rt, stt, batch, files, vs, search（agentcore）, pt, ragi/ragq（KB） | SigV4 / Bedrock API key（`AWS_BEARER_TOKEN_BEDROCK`） | 多协议、多模型族 invoke 转换（`bedrock/chat/invoke_transformations/*`）；官方 Rust `llms/src/bedrock` 可移植 | infra-providers-aws | 否 | 实现中（适配器与 doc 示例用例已随 Task 32 至 38 交付，真实录制与 live 待 Part B，见路线图 live 验收欠账；P3 范围 = 原生端点 ∩ Call 端点：chat、msg（Invoke Claude）、ct、emb；已验收端点：无） |
| `bedrock_mantle` | 云鉴权 | chat, msg（Claude）, resp, pt | SigV4 / Bearer | OpenAI 形 mantle 端点（`bedrock_mantle/*`） | infra-providers-aws | 否 | 未开始 |
| `bespoke` | 媒体与工具类 | dec | Bearer | `bespoke/decisions/transformation.py` | infra-providers-media | 否 | 未开始 |
| `bigmodel` | OpenAI 兼容·有差异 | chat, msg, resp | Bearer / x-api-key | zai 子类（`bigmodel/*`） | infra-providers-compat | 否 | 未开始 |
| `bing_grounding` | 媒体与工具类 | search | Azure AD | `azure/search/transformation.py` | infra-providers-search | 否 | 未开始 |
| `black_forest_labs` | 媒体与工具类 | img, imgedit | x-key | 异步轮询（`black_forest_labs/*`） | infra-providers-media | 否 | 未开始 |
| `brave` | 媒体与工具类 | search | X-Subscription-Token | `brave/search/transformation.py`（JSON 中 brave/fastcrw/searchapi 未标 search，以代码为准） | infra-providers-search | 否 | 未开始 |
| `bytez` | 原生协议 | chat | Bearer（`Key`） | 自有协议与自定义流包装（`bytez/chat/transformation.py`） | infra-providers-native | 否 | 未开始 |
| `cerebras` | OpenAI 兼容·纯配置 | chat | Bearer | 参数支持表（`cerebras/chat.py`） | infra-providers-compat | 否 | 未开始 |
| `charity_engine` | OpenAI 兼容·纯配置 | chat | Bearer | providers.json：max_completion_tokens→max_tokens | infra-providers-compat | 否 | 未开始 |
| `chatgpt` | OpenAI 兼容·有差异 | resp, chat（经 resp） | OAuth device flow（ChatGPT 订阅） | responses-only 提供方（`responses/bridge_check.py` 的 `RESPONSES_ONLY_PROVIDERS`）；token 刷新（`chatgpt/authenticator.py`） | infra-providers-compat | 否 | 未开始 |
| `chutes` | OpenAI 兼容·纯配置 | chat | Bearer | providers.json：max_completion_tokens→max_tokens | infra-providers-compat | 否 | 未开始 |
| `clarifai` | OpenAI 兼容·有差异 | chat, model_info | Bearer（PAT） | 模型 URL 转换为 OpenAI 端点（`clarifai/chat/transformation.py`） | infra-providers-compat | 否 | 未开始 |
| `clf_ai_gateway` | OpenAI 兼容·纯配置 | chat | Bearer | 参数支持表 | infra-providers-compat | 否 | 未开始 |
| `cloudflare` | OpenAI 兼容·有差异 | chat, dec, extr | Bearer（account 级 URL） | Workers AI 账户基址（`cloudflare/chat/transformation.py`）；JSON 标 stt 但无实现 | infra-providers-compat | 否 | 未开始 |
| `codestral` | OpenAI 兼容·有差异 | chat（mistral 形）, tc（FIM） | Bearer | `codestral/completion/transformation.py` | infra-providers-compat | 否 | 未开始 |
| `cognition` | OpenAI 兼容·纯配置 | chat | Bearer | providers.json：无差异 | infra-providers-compat | 否 | 未开始 |
| `cohere` | 原生协议 | chat（v1/v2）, emb, rerank（v1/v2）, ocr | Bearer | v2 chat 协议、citations→annotations、`billed_units` 计费（`cohere/chat/v2_transformation.py`）；OCR 见官方 Rust `llms/src/cohere/ocr` | infra-providers-native | 否 | 实现中（适配器与 doc 示例用例已随 Task 32 至 38 交付，真实录制与 live 待 Part B，见路线图 live 验收欠账；P3 范围 = 原生端点 ∩ Call 端点：chat、emb；已验收端点：无） |
| `cohere_chat` | 原生协议 | chat | Bearer | cohere 的 chat 路由变体（`cohere/chat/transformation.py`） | infra-providers-native | 否 | 未开始 |
| `cometapi` | OpenAI 兼容·有差异 | chat, emb, img | Bearer | cache_control 剥离、自定义流解析（`cometapi/*`） | infra-providers-compat | 否 | 未开始 |
| `compactifai` | OpenAI 兼容·有差异 | chat | Bearer | `transform_response` 覆盖（`compactifai/chat/transformation.py`） | infra-providers-compat | 否 | 未开始 |
| `coralbricks` | OpenAI 兼容·纯配置 | chat, resp, msg | Bearer | providers.json：无差异 | infra-providers-compat | 否 | 未开始 |
| `cortecs` | OpenAI 兼容·纯配置 | chat, resp, msg | Bearer | providers.json：无差异 | infra-providers-compat | 否 | 未开始 |
| `crusoe` | OpenAI 兼容·纯配置 | chat | Bearer | providers.json：max_completion_tokens→max_tokens | infra-providers-compat | 否 | 未开始 |
| `cursor` | 媒体与工具类 | pt（`/cursor/*`） | Bearer（BYOK） | 仅透传路由（`llm_passthrough_endpoints.py:3728`） | infra-providers-agents | 否 | 未开始 |
| `custom_openai` | OpenAI 兼容·纯配置 | chat, tc | Bearer | openai_compat 的别名（`main.py:2836`） | infra-providers-compat | 否 | 未开始 |
| `darkbloom` | OpenAI 兼容·纯配置 | chat | Bearer | providers.json：max_completion_tokens→max_tokens | infra-providers-compat | 否 | 未开始 |
| `dashscope` | OpenAI 兼容·有差异 | chat, msg, emb, rerank, img, imgedit, tts, video | Bearer | 国际/国内基址、异步任务头 `X-DashScope-Async`（`dashscope/*`） | infra-providers-compat | 否 | 未开始 |
| `databricks` | OpenAI 兼容·有差异 | chat, msg（Claude 原生）, resp, emb, dec | PAT / OAuth M2M（client secret） | Anthropic thinking 参数、json_mode→tool、cache_control 移入内容（`databricks/chat/transformation.py` 986 行） | infra-providers-compat | 否 | 未开始 |
| `databricks_agent` | 媒体与工具类 | chat（agent responses） | PAT / OAuth M2M | databricks agent 变体（`databricks/agent/`） | infra-providers-agents | 否 | 未开始 |
| `dataforseo` | 媒体与工具类 | search | Basic | `dataforseo/search/transformation.py` | infra-providers-search | 否 | 未开始 |
| `datarobot` | OpenAI 兼容·纯配置 | chat | Bearer | 基址补路径（`datarobot/chat/transformation.py`） | infra-providers-compat | 否 | 未开始 |
| `deepgram` | 媒体与工具类 | stt | Bearer（`Token`） | `deepgram/audio_transcription/transformation.py` | infra-providers-media | 否 | 未开始 |
| `deepinfra` | OpenAI 兼容·有差异 | chat, rerank | Bearer | tool message 内容转换（`deepinfra/chat/transformation.py`） | infra-providers-compat | 否 | 未开始 |
| `deepseek` | OpenAI 兼容·有差异 | chat, msg（`/anthropic`）, search | Bearer | thinking 模式 reasoning_content 回填、vision 内容裁剪（`deepseek/chat/transformation.py`）；cache hit/miss 计量 | infra-providers-compat | 否 | 实现中（P3 范围 = 原生端点 ∩ Call 端点：chat、msg；spec 与钩子的请求方向已在 Part A 测试，响应方向待录制；已验收端点：无） |
| `docker_model_runner` | OpenAI 兼容·有差异 | chat | 无 / Bearer | 引擎路径拼接与消息转换（`docker_model_runner/chat/transformation.py`） | infra-providers-compat | 否 | 未开始 |
| `duckduckgo` | 媒体与工具类 | search | 无 | `duckduckgo/search/transformation.py` | infra-providers-search | 否 | 未开始 |
| `e2b` | 媒体与工具类 | sandbox | X-API-Key | `e2b/sandbox/transformation.py`；网关不持有其凭证，作为 sandbox-runner 的后端实现（§8.10.13） | sandbox-runner | 否 | 未开始 |
| `edenai` | OpenAI 兼容·有差异 | chat, msg, resp, emb, img, stt, tts, video, model_info | Bearer | `x-edenai-cost` 上游报价头（`edenai/*`） | infra-providers-compat | 否 | 未开始 |
| `elevenlabs` | 媒体与工具类 | stt, tts | xi-api-key | `elevenlabs/*` | infra-providers-media | 否 | 未开始 |
| `empiriolabs` | OpenAI 兼容·纯配置 | chat, resp | Bearer | providers.json：max_completion_tokens→max_tokens | infra-providers-compat | 否 | 未开始 |
| `empower` | OpenAI 兼容·纯配置 | chat | Bearer | 9 行，无差异 | infra-providers-compat | 否 | 未开始 |
| `eu_jev` | 媒体与工具类 | dec | Bearer | `eu_jev/decisions/transformation.py` | infra-providers-media | 否 | 未开始 |
| `exa_ai` | 媒体与工具类 | search | x-api-key | `exa_ai/search/transformation.py` | infra-providers-search | 否 | 未开始 |
| `fal_ai` | 媒体与工具类 | img（十余个模型族）, imgedit, video, chat | Bearer（`Key`） | 按模型族的转换类（`fal_ai/image_generation/*`） | infra-providers-media | 否 | 未开始 |
| `fastcrw` | 媒体与工具类 | search | Bearer | `fastcrw/search/transformation.py`（JSON 中 brave/fastcrw/searchapi 未标 search，以代码为准） | infra-providers-search | 否 | 未开始 |
| `featherless_ai` | OpenAI 兼容·纯配置 | chat, tc | Bearer | 参数支持表 | infra-providers-compat | 否 | 未开始 |
| `firecrawl` | 媒体与工具类 | search | Bearer | `firecrawl/search/transformation.py` | infra-providers-search | 否 | 未开始 |
| `fireworks_ai` | OpenAI 兼容·有差异 | chat, tc, resp, emb, rerank, dec, model_info | Bearer | tools/消息转换、`#` 模型 id、firerouter 成本键（`fireworks_ai/chat/transformation.py` 876 行）；JSON 所标 img/stt 仅属 OpenAI 形通用转发 | infra-providers-compat | 否 | 实现中（P3 范围 = 原生端点 ∩ Call 端点：chat、tc、emb；spec 与钩子的请求方向已在 Part A 测试，响应方向待录制；已验收端点：无） |
| `friendliai` | OpenAI 兼容·有差异 | chat | Bearer | 消息转换（`friendliai/chat/transformation.py`） | infra-providers-compat | 否 | 未开始 |
| `galadriel` | OpenAI 兼容·纯配置 | chat | Bearer | 9 行，无差异 | infra-providers-compat | 否 | 未开始 |
| `gdc` | 云鉴权 | chat | GDCH 服务账号 → OAuth（audience 令牌） | Google Distributed Cloud 上的 Gemini（OpenAI 形）（`gdc/chat/transformation.py`） | infra-providers-google | 否 | 未开始 |
| `gemini` | 原生协议 | chat, gc, int, emb, img, imgedit, stt, tts（gemini tts 模型）, rt, video, files, batch（经 files）, vs, ct, agent（`gemini/agents`）, ragi | API key（`x-goog-api-key`/query） | Gemini 原生协议（`vertex_ai/gemini/vertex_and_google_ai_studio_gemini.py` 共享转换）；thoughtSignature；grounding；context caching | infra-providers-google | 否 | 实现中（适配器与 doc 示例用例已随 Task 32 至 38 交付，真实录制与 live 待 Part B，见路线图 live 验收欠账；P3 范围 = 原生端点 ∩ Call 端点：chat、emb、ct；已验收端点：无） |
| `gigachat` | 原生协议 | chat, emb, files（图片上传）, pt | OAuth client credentials（Sber NGW）→ Bearer | 自有协议，tools→functions（`gigachat/chat/transformation.py`） | infra-providers-native | 否 | 未开始 |
| `github` | OpenAI 兼容·纯配置 | chat | Bearer | `github/chat/transformation.py` 9 行，无差异 | infra-providers-compat | 否 | 未开始 |
| `github_copilot` | OpenAI 兼容·有差异 | chat, msg（Claude）, resp, emb | OAuth device flow（GitHub）→ Copilot token | X-Initiator/vision 头、Anthropic 原生 usage 归一化（`github_copilot/chat/transformation.py`） | infra-providers-compat | 否 | 未开始 |
| `gmi` | OpenAI 兼容·纯配置 | chat | Bearer | providers.json：无差异 | infra-providers-compat | 否 | 未开始 |
| `google_pse` | 媒体与工具类 | search | API key（query） | `google_pse/search/transformation.py` | infra-providers-search | 否 | 未开始 |
| `gradient_ai` | OpenAI 兼容·纯配置 | chat | Bearer | 基址补路径、参数表 | infra-providers-compat | 否 | 未开始 |
| `groq` | OpenAI 兼容·有差异 | chat, stt, tts | Bearer | compound 模型、response_format→tool、service_tier、fake stream（`groq/chat/transformation.py`） | infra-providers-compat | 否 | 实现中（P3 范围 = 原生端点 ∩ Call 端点：chat；spec 与钩子的请求方向已在 Part A 测试，响应方向待录制；已验收端点：无） |
| `helicone` | OpenAI 兼容·纯配置 | chat | Bearer | providers.json：无差异 | infra-providers-compat | 否 | 未开始 |
| `heroku` | OpenAI 兼容·有差异 | chat | Bearer | 消息转换（`heroku/chat/transformation.py`） | infra-providers-compat | 否 | 未开始 |
| `hosted_vllm` | OpenAI 兼容·有差异 | chat, resp, emb, rerank, stt, imgedit, video, files, dec, pt, model_info | Bearer（可选） | file→video_url、custom tool 转换（`hosted_vllm/chat/transformation.py`） | infra-providers-compat | 否 | 未开始 |
| `hostinger_router` | OpenAI 兼容·纯配置 | chat, emb（模型级：claude-sonnet-5→msg；gpt-5.2→resp） | Bearer | providers.json：model_supported_endpoints | infra-providers-compat | 否 | 未开始 |
| `huggingface` | OpenAI 兼容·有差异 | chat, emb, rerank | Bearer | HF router 按模型拼 URL、TGI 兼容（`huggingface/chat/transformation.py`）；`model` 为 URL 时属 SSRF 面，见 §8.4.1 | infra-providers-compat | 否 | 未开始 |
| `hyperbolic` | OpenAI 兼容·纯配置 | chat, tc | Bearer | 参数表 | infra-providers-compat | 否 | 未开始 |
| `inception` | OpenAI 兼容·纯配置 | chat | Bearer | 参数表 | infra-providers-compat | 否 | 未开始 |
| `inferenceapis` | OpenAI 兼容·纯配置 | chat, resp, msg | Bearer | providers.json：无差异 | infra-providers-compat | 否 | 未开始 |
| `infinity` | 媒体与工具类 | emb, rerank | Bearer（可选） | `infinity/*` | infra-providers-media | 否 | 未开始 |
| `jina_ai` | 媒体与工具类 | emb, rerank | Bearer | `jina_ai/*` | infra-providers-media | 否 | 未开始 |
| `kyma` | OpenAI 兼容·纯配置 | chat | Bearer | providers.json：无差异 | infra-providers-compat | 否 | 未开始 |
| `lambda_ai` | OpenAI 兼容·纯配置 | chat, tc | Bearer | 仅基址 | infra-providers-compat | 否 | 未开始 |
| `langflow` | 媒体与工具类 | chat（fake stream）, a2a | x-api-key | flow id 解析（`langflow/chat/transformation.py`、`a2a_protocol/providers/langflow`） | infra-providers-agents | 否 | 未开始 |
| `langgraph` | 媒体与工具类 | chat（runs/stream SSE） | Bearer | LangGraph Platform 协议（`langgraph/chat/transformation.py`） | infra-providers-agents | 否 | 未开始 |
| `laya` | 媒体与工具类 | dec | Bearer | `laya/decisions/transformation.py` | infra-providers-media | 否 | 未开始 |
| `lemonade` | OpenAI 兼容·有差异 | chat, model_info | Bearer（可选） | 模型列表与上下文窗口探测（`lemonade/chat/transformation.py`） | infra-providers-compat | 否 | 未开始 |
| `libertai` | OpenAI 兼容·纯配置 | chat | Bearer | providers.json：max_completion_tokens→max_tokens | infra-providers-compat | 否 | 未开始 |
| `linkup` | 媒体与工具类 | search | Bearer | `linkup/search/transformation.py` | infra-providers-search | 否 | 未开始 |
| `litellm_proxy` | OpenAI 兼容·有差异 | chat, resp, img, imgedit, skills, model_info | Bearer | 上游为另一个网关；skills 代码执行（`litellm_proxy/skills/*`）属网关侧能力，见 §8.23 | infra-providers-compat | 否 | 未开始 |
| `llamafile` | OpenAI 兼容·纯配置 | chat, tc | 无 / Bearer | 本地基址 | infra-providers-compat | 否 | 未开始 |
| `llamagate` | OpenAI 兼容·纯配置 | chat | Bearer | providers.json：max_completion_tokens→max_tokens | infra-providers-compat | 否 | 未开始 |
| `lm_studio` | OpenAI 兼容·纯配置 | chat, emb, dec | 无 / Bearer | 参数映射（`lm_studio/chat/transformation.py`） | infra-providers-compat | 否 | 未开始 |
| `manus` | OpenAI 兼容·有差异 | resp, files | Bearer | Manus agent responses（`manus/responses/transformation.py`） | infra-providers-compat | 否 | 未开始 |
| `maritalk` | OpenAI 兼容·纯配置 | chat | Bearer | `main.py:3375` 走 openai_like，基址 `chat.maritaca.ai/api` | infra-providers-compat | 否 | 未开始 |
| `meta` | OpenAI 兼容·有差异 | chat, resp, msg, rt | Bearer | providers.json 条目 + `meta/realtime/transformation.py`；JSON 所标 img/imgedit/stt 无专门实现，仅属 OpenAI 形通用转发 | infra-providers-compat | 否 | 未开始 |
| `meta_llama` | OpenAI 兼容·纯配置 | chat, tc | Bearer | 参数表（`meta_llama/chat/transformation.py`） | infra-providers-compat | 否 | 未开始 |
| `microsoft_365_copilot` | 媒体与工具类 | chat（Graph conversation，fake stream） | Azure AD（Graph） | `microsoft_365_copilot/chat/*` | infra-providers-agents | 否 | 未开始 |
| `milvus` | 媒体与工具类 | vs | Bearer | `milvus/vector_stores/transformation.py` | infra-providers-vector | 否 | 未开始 |
| `minimax` | OpenAI 兼容·有差异 | chat, msg, tts, video | Bearer | 国际/国内基址、cache_control 剥离（`minimax/*`） | infra-providers-compat | 否 | 未开始 |
| `mistral` | OpenAI 兼容·有差异 | chat, emb, stt, tts, ocr, batch, files, mod | Bearer | reasoning 提示注入、tool schema 清理、空内容处理（`mistral/chat/transformation.py` 1056 行）；OCR 在官方 Rust `mistral/ocr` | infra-providers-compat | 否 | 实现中（P3 范围 = 原生端点 ∩ Call 端点：chat、emb；spec 与钩子的请求方向已在 Part A 测试，响应方向待录制；已验收端点：无） |
| `modelscope` | OpenAI 兼容·有差异 | chat, img | Bearer | 消息转换（`modelscope/chat/transformation.py`） | infra-providers-compat | 否 | 未开始 |
| `mongodb` | 媒体与工具类 | vs | Bearer（sidecar） | `mongodb/vector_stores/transformation.py` | infra-providers-vector | 否 | 未开始 |
| `moonshot` | OpenAI 兼容·有差异 | chat | Bearer | tool_choice=required 消息注入、reasoning_content 回填（`moonshot/chat/transformation.py`） | infra-providers-compat | 否 | 未开始 |
| `morph` | OpenAI 兼容·纯配置 | chat | Bearer | 参数表 | infra-providers-compat | 否 | 未开始 |
| `nace` | 媒体与工具类 | dec | Bearer | `nace/decisions/transformation.py` | infra-providers-media | 否 | 未开始 |
| `nadir` | OpenAI 兼容·有差异 | chat | Bearer | `transform_response` 覆盖（`nadir/chat/transformation.py`） | infra-providers-compat | 否 | 未开始 |
| `nano-gpt` | OpenAI 兼容·纯配置 | chat, tc | Bearer | providers.json：max_completion_tokens→max_tokens；`nanogpt` 别名 | infra-providers-compat | 否 | 未开始 |
| `nanogpt` | OpenAI 兼容·纯配置 | chat, tc | Bearer | JSON 登记名，与 providers.json 的 `nano-gpt` 同一上游，新系统合并为一个 spec 并保留别名 | infra-providers-compat | 否 | 未开始 |
| `nebius` | OpenAI 兼容·纯配置 | chat, tc, emb | Bearer | 参数映射 | infra-providers-compat | 否 | 未开始 |
| `neosantara` | OpenAI 兼容·纯配置 | chat, resp | Bearer | providers.json：max_completion_tokens→max_tokens | infra-providers-compat | 否 | 未开始 |
| `nimble` | 媒体与工具类 | search | Bearer | `nimble/search/transformation.py` | infra-providers-search | 否 | 未开始 |
| `nlp_cloud` | 原生协议 | chat（prompt 渲染） | Bearer（`Token`） | 自有 generation API（`nlp_cloud/chat/transformation.py`） | infra-providers-native | 否 | 未开始 |
| `novita` | OpenAI 兼容·纯配置 | chat, emb, rerank | Bearer | 归因头 `X-Novita-Source`（静态头） | infra-providers-compat | 否 | 未开始 |
| `nscale` | OpenAI 兼容·纯配置 | chat, img | Bearer | 参数表 | infra-providers-compat | 否 | 未开始 |
| `nvidia_nim` | OpenAI 兼容·有差异 | chat, emb, rerank（ranking API）, pt, model_info | Bearer | 按模型的参数支持表（`nvidia_nim/chat/transformation.py`） | infra-providers-compat | 否 | 未开始 |
| `nvidia_riva` | 媒体与工具类 | stt | Bearer（NVCF function id） | gRPC/HTTP 音频（`nvidia_riva/audio_transcription/*`） | infra-providers-media | 否 | 未开始 |
| `oci` | 云鉴权 | chat（generic/cohere 两种 schema）, emb | OCI 请求签名（RSA，`x-content-sha256`） | `oci/chat/transformation.py` 921 行 | infra-providers-native | 否 | 未开始 |
| `ollama` | 原生协议 | chat（`/api/chat`）, tc（`/api/generate`）, emb, dec, model_info | 无 / Bearer | 原生 NDJSON 流（`ollama/chat/transformation.py`）；usage 来自 `prompt_eval_count/eval_count` | infra-providers-native | 否 | 实现中（适配器与 doc 示例用例已随 Task 32 至 38 交付，真实录制与 live 待 Part B，见路线图 live 验收欠账；P3 范围 = 原生端点 ∩ Call 端点：chat、tc、emb（原生协议，D13；用户未安装 Ollama，live 验收欠账见路线图 E-LIVE-1）；已验收端点：无） |
| `ollama_chat` | 原生协议 | chat | 无 / Bearer | ollama 的 chat 路由变体 | infra-providers-native | 否 | 未开始 |
| `oobabooga` | OpenAI 兼容·有差异 | chat | Bearer | `transform_response` 覆盖（`oobabooga/chat/transformation.py`） | infra-providers-compat | 否 | 未开始 |
| `openai` | 原生协议 | chat, resp, tc, emb, img, imgedit, imgvar, stt, tts, mod, rt, video, batch, files, ft, vs, vsf, cont, evals, dec | Bearer；WIF（openai_federation） | 参考协议；o 系列/GPT-5 参数规则（`openai/chat/o_series_transformation.py`、`gpt_reasoning_transformation.py`）；未知模型走 `OpenAIUnknownModelConfig`；data residency 基址 | infra-providers-openai | 否 | 实现中（适配器与 doc 示例用例已随 Task 32 至 38 交付，真实录制与 live 待 Part B，见路线图 live 验收欠账；P3 范围 = 原生端点 ∩ Call 端点：chat、resp（B2、B4 目标）、tc、emb；已验收端点：无） |
| `openai_like` | OpenAI 兼容·纯配置 | chat, emb, msg, resp, pt | 可配 | 通用 openai_compat 适配器本体（`openai_like/*`） | infra-providers-compat | 否 | 未开始 |
| `opencode_go` | OpenAI 兼容·有差异 | chat, msg, resp | Bearer | 按模型选 OpenAI/Anthropic/Gemini 形端点（`opencode/chat/transformation.py`）、上游报价 | infra-providers-compat | 否 | 未开始 |
| `openinfer` | OpenAI 兼容·纯配置 | chat, resp, msg | Bearer | providers.json：无差异 | infra-providers-compat | 否 | 未开始 |
| `openrouter` | OpenAI 兼容·有差异 | chat, msg（官方 Rust）, resp, emb, img（经 chat）, imgedit, dec, model_info | Bearer | cache_control 移入内容、provider 路由参数（`openrouter/chat/transformation.py`） | infra-providers-compat | 否 | 未开始 |
| `opensandbox` | 媒体与工具类 | sandbox | 可配 | `opensandbox/sandbox/transformation.py`；作为 sandbox-runner 的后端实现（§8.10.13） | sandbox-runner | 否 | 未开始 |
| `opensearch` | 媒体与工具类 | vs | SigV4 / basic | `opensearch/vector_stores/transformation.py` | infra-providers-vector | 否 | 未开始 |
| `ovhcloud` | OpenAI 兼容·有差异 | chat, emb, stt | Bearer | 自定义流解析（`ovhcloud/chat/transformation.py`） | infra-providers-compat | 否 | 未开始 |
| `parallel_ai` | 媒体与工具类 | search | x-api-key | `parallel_ai/search/transformation.py` | infra-providers-search | 否 | 未开始 |
| `parasail` | OpenAI 兼容·纯配置 | chat, resp | Bearer | providers.json：force_store_false | infra-providers-compat | 否 | 未开始 |
| `perplexity` | OpenAI 兼容·有差异 | chat, resp, emb, search, dec | Bearer | citations→annotations、搜索计费字段（`perplexity/chat/transformation.py`） | infra-providers-compat | 否 | 未开始 |
| `petals` | 原生协议 | tc / chat（prompt 渲染） | 无 | 仅 HTTP `api_base` 模式；本地 `petals` Python 库模式不适用（零 Python，`petals/completion/handler.py:90`） | infra-providers-native | 否 | 未开始（本地库模式记为不适用） |
| `pg_vector` | 媒体与工具类 | vs | Bearer（sidecar） | `pg_vector/vector_stores/transformation.py` | infra-providers-vector | 否 | 未开始 |
| `pinstripes` | OpenAI 兼容·纯配置 | chat, resp | Bearer | providers.json：max_completion_tokens→max_tokens | infra-providers-compat | 否 | 未开始 |
| `poe` | OpenAI 兼容·纯配置 | chat | Bearer | providers.json：max_completion_tokens→max_tokens | infra-providers-compat | 否 | 未开始 |
| `predibase` | 原生协议 | chat（prompt 渲染）, tc | Bearer | LoRAX/TGI generate 协议（`predibase/chat/transformation.py`） | infra-providers-native | 否 | 未开始 |
| `prism` | OpenAI 兼容·纯配置 | chat, resp, msg | Bearer | providers.json：无差异 | infra-providers-compat | 否 | 未开始 |
| `publicai` | OpenAI 兼容·纯配置 | chat | Bearer | providers.json：max_completion_tokens→max_tokens；convert_content_list_to_string | infra-providers-compat | 否 | 未开始 |
| `pydantic_ai_agents` | 媒体与工具类 | a2a | 按 agent 注册 | `a2a_protocol/providers/pydantic_ai_agents` | infra-providers-agents | 否 | 未开始 |
| `qwen_ai_platform` | OpenAI 兼容·有差异 | chat, emb, rerank, img, video | Bearer | dashscope 变体（`dashscope/qwen_ai_platform.py`） | infra-providers-compat | 否 | 未开始 |
| `qwencloud` | OpenAI 兼容·有差异 | chat, emb, rerank, img, video | Bearer | dashscope 变体（`dashscope/qwencloud.py`） | infra-providers-compat | 否 | 未开始 |
| `ragflow` | OpenAI 兼容·有差异 | chat, vs | Bearer | `model` 解析出 chat/agent id（`ragflow/chat/transformation.py`） | infra-providers-compat | 否 | 未开始 |
| `recraft` | 媒体与工具类 | img, imgedit | Bearer | `recraft/*` | infra-providers-media | 否 | 未开始 |
| `reducto` | 媒体与工具类 | ocr | Bearer | 旧 Python 目录为空，实现位于官方 Rust `llms/src/reducto/ocr` | infra-providers-media | 否 | 未开始 |
| `refuseless` | OpenAI 兼容·纯配置 | chat, resp | Bearer | providers.json：无差异 | infra-providers-compat | 否 | 未开始 |
| `reka` | OpenAI 兼容·纯配置 | chat | Bearer | providers.json：无差异 | infra-providers-compat | 否 | 未开始 |
| `replicate` | 原生协议 | chat（prompt 渲染）, tc | Bearer | 预测轮询：create prediction → poll `urls.get`（`replicate/chat/transformation.py`）；按秒计费 | infra-providers-native | 否 | 未开始 |
| `runwayml` | 媒体与工具类 | img, tts, video | Bearer + `X-Runway-Version` | 异步任务（`runwayml/*`） | infra-providers-media | 否 | 未开始 |
| `s3_vectors` | 媒体与工具类 | vs | SigV4 | `s3_vectors/vector_stores/transformation.py` | infra-providers-aws | 否 | 未开始 |
| `sagemaker` | 云鉴权 | chat（TGI messages）, tc, emb（含 cohere/openai 形） | SigV4 | invocations / invocations-response-stream（AWS event-stream）（`sagemaker/chat/handler.py`） | infra-providers-aws | 否 | 未开始 |
| `sagemaker_chat` | 云鉴权 | chat | SigV4 | sagemaker 的 messages API 变体 | infra-providers-aws | 否 | 未开始 |
| `sagemaker_nova` | 云鉴权 | chat | SigV4 | sagemaker 上的 Nova 变体（`sagemaker/nova/transformation.py`） | infra-providers-aws | 否 | 未开始 |
| `sail` | OpenAI 兼容·有差异 | chat, resp, msg | Bearer | extra_body 改写（`sail/chat/transformation.py`）+ providers.json 条目 | infra-providers-compat | 否 | 未开始 |
| `sambanova` | OpenAI 兼容·有差异 | chat, emb | Bearer | 消息转换（`sambanova/chat.py`） | infra-providers-compat | 否 | 未开始 |
| `sap` | 原生协议 | chat, emb | OAuth client credentials（AI Core service key） | SAP GenAI Hub orchestration 协议（`sap/chat/transformation.py`，745 行模型定义） | infra-providers-native | 否 | 未开始 |
| `sarvam` | OpenAI 兼容·纯配置 | chat | api-subscription-key | providers.json：max_completion_tokens→max_tokens；自定义鉴权头 api-subscription-key | infra-providers-compat | 否 | 未开始 |
| `scaledown` | 原生协议 | chat | x-api-key | 自有压缩网关协议（`scaledown/chat/transformation.py`） | infra-providers-native | 否 | 未开始 |
| `scaleway` | OpenAI 兼容·纯配置 | chat, stt, rerank | Bearer | chat 为 providers.json 纯配置；stt/rerank 见 `scaleway/*`（media port） | infra-providers-compat | 否 | 未开始 |
| `scx-ai` | OpenAI 兼容·纯配置 | chat | Bearer | providers.json：max_completion_tokens→max_tokens；temperature_max=1.99 | infra-providers-compat | 否 | 未开始 |
| `searchapi` | 媒体与工具类 | search | API key | `searchapi/search/transformation.py`（JSON 中 brave/fastcrw/searchapi 未标 search，以代码为准） | infra-providers-search | 否 | 未开始 |
| `searxng` | 媒体与工具类 | search | 无 / Bearer | `searxng/search/transformation.py` | infra-providers-search | 否 | 未开始 |
| `serper` | 媒体与工具类 | search | X-API-KEY | `serper/search/transformation.py` | infra-providers-search | 否 | 未开始 |
| `snowflake` | 原生协议 | chat（OpenAI 形与 Anthropic 形双协议）, emb | Bearer（PAT/JWT，`X-Snowflake-Authorization-Token-Type`） | 按模型选 Cortex OpenAI 或 Anthropic 线协议（`snowflake/chat/transformation.py`） | infra-providers-native | 否 | 未开始 |
| `soniox` | 媒体与工具类 | stt, rt | Bearer | 异步转写与 realtime（`soniox/*`） | infra-providers-media | 否 | 未开始 |
| `stability` | 媒体与工具类 | img, imgedit | Bearer | `stability/*` | infra-providers-media | 否 | 未开始 |
| `strands_decider` | 媒体与工具类 | dec | SigV4（AgentCore runtime） | `strands_decider/decisions/transformation.py` | infra-providers-aws | 否 | 未开始 |
| `streamlake` | OpenAI 兼容·纯配置 | chat | Bearer | providers.json：max_tokens→max_completion_tokens；preserve_cache_control | infra-providers-compat | 否 | 未开始 |
| `synthetic` | OpenAI 兼容·纯配置 | chat | Bearer | providers.json：max_completion_tokens→max_tokens | infra-providers-compat | 否 | 未开始 |
| `tavily` | 媒体与工具类 | search | Bearer | `tavily/search/transformation.py` | infra-providers-search | 否 | 未开始 |
| `tencent` | OpenAI 兼容·有差异 | chat, msg, img, imgedit | Bearer | thinking 载荷按模型换算（`tencent/chat/transformation.py`） | infra-providers-compat | 否 | 未开始 |
| `tensormesh` | OpenAI 兼容·纯配置 | chat, resp | Bearer | providers.json：max_completion_tokens→max_tokens | infra-providers-compat | 否 | 未开始 |
| `text-completion-codestral` | OpenAI 兼容·有差异 | tc（FIM） | Bearer | codestral FIM 变体 | infra-providers-compat | 否 | 未开始 |
| `text-completion-inception` | OpenAI 兼容·纯配置 | tc | Bearer | inception completions 变体（`inception/completion/transformation.py`） | infra-providers-compat | 否 | 未开始 |
| `text-completion-openai` | 原生协议 | tc（chat 经适配器内 prompt 渲染） | Bearer | openai 的 legacy `/v1/completions` 变体（`openai/completion/transformation.py`） | infra-providers-openai | 否 | 未开始 |
| `tinyfish` | 媒体与工具类 | search | X-API-Key | `tinyfish/search/transformation.py` | infra-providers-search | 否 | 未开始 |
| `together_ai` | OpenAI 兼容·有差异 | chat, tc, emb, rerank | Bearer | reasoning 开关、结构化输出（`together_ai/chat/transformation.py`） | infra-providers-compat | 否 | 实现中（P3 范围 = 原生端点 ∩ Call 端点：chat、tc、emb；spec 与钩子的请求方向已在 Part A 测试，响应方向待录制；已验收端点：无） |
| `topaz` | 媒体与工具类 | imgvar, model_info | X-API-Key | `topaz/image_variations/transformation.py` | infra-providers-media | 否 | 未开始 |
| `transcribe` | 媒体与工具类 | pt（AWS Transcribe） | SigV4 | 仅透传路由（`llm_passthrough_endpoints.py:2018`） | infra-providers-aws | 否 | 未开始 |
| `triton` | 原生协议 | tc（generate/infer）, emb | Bearer（可选） | Triton `generate` 与 `infer` 两种协议（`triton/completion/transformation.py`） | infra-providers-native | 否 | 未开始 |
| `typesafe` | 媒体与工具类 | dec | Bearer + danger-zone 头 | `typesafe/decisions/transformation.py`；同名 guardrail 另属 A.3.2 | infra-providers-media | 否 | 未开始 |
| `v0` | OpenAI 兼容·纯配置 | chat, tc | Bearer | 参数表 | infra-providers-compat | 否 | 未开始 |
| `valkey` | 媒体与工具类 | vs | Redis 协议凭证 | `valkey/vector_stores/transformation.py` | infra-providers-vector | 否 | 未开始 |
| `venice` | OpenAI 兼容·纯配置 | chat | Bearer | JSON 登记名，与 providers.json 的 `veniceai` 同一上游，合并 | infra-providers-compat | 否 | 未开始 |
| `veniceai` | OpenAI 兼容·纯配置 | chat | Bearer | providers.json：无差异；`venice` 别名 | infra-providers-compat | 否 | 未开始 |
| `vercel_ai_gateway` | OpenAI 兼容·有差异 | chat, emb | Bearer / Vercel OIDC | 模型列表（`vercel_ai_gateway/chat/transformation.py`） | infra-providers-compat | 否 | 未开始 |
| `vertex_ai` | 云鉴权 | chat（Gemini/Claude/Llama/Mistral/AI21/gpt-oss/Model Garden）, msg（Claude）, ct, gc, int, emb（text/multimodal/gemini）, img, imgedit, stt, tts, rerank, ocr, rt, video, batch, files, ft, vs, ragi/ragq（RAG engine）, agent（agent_engine）, context caching | GCP OAuth（SA、ADC、AWS WIF） | 按 publisher 分派（`vertex_ai/vertex_ai_partner_models/main.py`）；OCR 在官方 Rust `vertex_ai/ocr` | infra-providers-google | 否 | 实现中（适配器与 doc 示例用例已随 Task 32 至 38 交付，真实录制与 live 待 Part B，见路线图 live 验收欠账；P3 范围 = 原生端点 ∩ Call 端点：chat（Gemini）、msg（Claude）、ct、emb；已验收端点：无） |
| `vertex_ai/agent_engine` | 云鉴权 | chat（SSE）, agent | GCP OAuth | `vertex_ai/agent_engine/transformation.py` | infra-providers-google | 否 | 未开始 |
| `vertex_ai_beta` | 云鉴权 | chat, gc, int | GCP OAuth | vertex_ai 的 v1beta1 变体（`interactions/utils.py` 引用） | infra-providers-google | 否 | 未开始 |
| `vllm` | OpenAI 兼容·有差异 | pt, model_info（HTTP） | Bearer / x-api-key | 进程内 `vllm` Python 库推理（`vllm/completion/handler.py:29`）不适用（零 Python、网关不托管模型），HTTP 部分按 hosted_vllm 实现 | infra-providers-compat | 否 | 未开始（进程内模式记为不适用） |
| `volcengine` | OpenAI 兼容·有差异 | chat, resp, emb, video | Bearer | thinking 参数映射（`volcengine/chat/transformation.py`） | infra-providers-compat | 否 | 未开始 |
| `voyage` | 媒体与工具类 | emb（含 contextual/multimodal）, rerank | Bearer | `voyage/*` | infra-providers-media | 否 | 未开始 |
| `wandb` | OpenAI 兼容·纯配置 | chat, tc | Bearer | 参数映射 | infra-providers-compat | 否 | 未开始 |
| `watsonx` | 云鉴权 | chat, tc, emb, rerank, stt, pt, a2a（watsonx_orchestrate，`a2a_protocol/providers/watsonx_orchestrate`） | IBM IAM：API key 换 Bearer（`iam.cloud.ibm.com`） | project/space id、prompt 模板（`watsonx/chat/transformation.py`） | infra-providers-native | 否 | 未开始 |
| `watsonx_text` | 云鉴权 | tc | IBM IAM | watsonx 文本生成变体 | infra-providers-native | 否 | 未开始 |
| `xai` | OpenAI 兼容·有差异 | chat, resp, stt, rt, video, img, batch, files, search, model_info | Bearer / xAI OAuth | reasoning tokens 折叠、web search 计费字段、finish_reason 修正（`xai/chat/transformation.py`） | infra-providers-compat | 否 | 实现中（P3 范围 = 原生端点 ∩ Call 端点：chat、resp（B2、B4 目标）；spec 与钩子的请求方向已在 Part A 测试，响应方向待录制；msg 原生端点（xAI OpenAPI 有 /v1/messages）不在 P3 范围，待核实；已验收端点：无） |
| `xiaomi_mimo` | OpenAI 兼容·纯配置 | chat | Bearer | providers.json：max_completion_tokens→max_tokens | infra-providers-compat | 否 | 未开始 |
| `xinference` | OpenAI 兼容·纯配置 | chat, img | 无 / Bearer | chat 走 openai_compatible 列表；图像见 `xinference/image_generation` | infra-providers-compat | 否 | 未开始 |
| `you_com` | 媒体与工具类 | search | X-API-Key | `you_com/search/transformation.py` | infra-providers-search | 否 | 未开始 |
| `zai` | OpenAI 兼容·有差异 | chat | Bearer | 不支持 json_schema 时改写提示、cache_control 剥离（`zai/chat/transformation.py`） | infra-providers-compat | 否 | 未开始 |
| `zerogpu` | OpenAI 兼容·纯配置 | chat, resp | Bearer | providers.json：无差异 | infra-providers-compat | 否 | 未开始 |

**非 provider 条目**（不进入上表，按右列在其他章节或附录中验收）：

| 名称 | 实际是什么与验收归属 |
|---|---|
| `a2a_agent` | 代理内已注册 agent 的内部 provider 标签（`litellm/a2a_protocol/main.py:226`），属 §8.23 agent registry |
| `auto_router` | 智能路由策略（`litellm/router_strategy/auto_router`），属 §8.24 |
| `base_llm` | 适配器抽象基类目录（`litellm/llms/base_llm`），新系统对应 ports + infra-providers-core |
| `claude_code` | agent harness 配置（`get_provider_harness_config`），属 §8.23 harness |
| `codex` | 同上，harness |
| `custom` | 用户以 Python 注册的 `CustomLLM` 处理器（`litellm/main.py:6648`），零 Python 下不适用，由 openai_compat 追加 spec（§7.4.6）与 webhook 取代 |
| `custom_httpx` | HTTP 客户端实现，对应 infra-http |
| `deepagents` | 同上，harness |
| `deprecated_providers` | aleph_alpha、palm 两个已废弃且不在 `LlmProviders` 中、代码不可达，不对等 |
| `dotprompt` | prompt 管理集成（`litellm/integrations/dotprompt`），属 A.3.9 |
| `humanloop` | prompt 管理 / 日志集成，属 A.3.1/A.3.9 |
| `langfuse` | prompt 管理 / 日志集成，属 A.3.1/A.3.9 |
| `litellm_agent` | agent 模型解析的 callback 集成（`litellm/integrations/litellm_agent`），属 A.3.1 |
| `opencode` | 目录内含 harness 与 `opencode_go` provider，provider 以 `opencode_go` 行验收 |
| `pass_through` | 透传路由的 guardrail 翻译与 typesafe 日志处理，属 app::passthrough（附录 A.2） |
| `pi` | 同上，harness |
| `tool_loop` | 同上，harness |

**说明**：JSON 的桥接标志不作为 provider 端点，全部行已分族；`typesafe` 经代码核实是 decisions 端点的 provider（`litellm/llms/typesafe/decisions/transformation.py`），同名 guardrail 另在 A.3.2 验收，因此保留在本表；`auto_router`、`custom` 等不是 provider，移入上方非 provider 表。

### A.2 HTTP 能力（来自旧 proxy 路由）

共 **908** 条已接入 app 的路由（同一方法下 `/v1` 前缀与无前缀已合并，合并项路径写作 `[/v1]/...`），分为 49 个能力域，无未分类项；其中 `[ENT]` 73 条。另列运行时注册路由与源码中定义但未接入 app 的路由（不计入总数）。新系统**不要求路径相同**（§2.1 不兼容决定），但每一条的能力必须有对应实现或经审阅记为不适用。`[ENT]` 表示旧系统中为企业功能，新系统按 §8.17 授权机制开放，且只能按行为规范重新实现，不得复制 `enterprise/` 代码。

**生成方法**：对参考源（主 checkout `main`，提交 `a713ed6bab`）中 `litellm/proxy/**` 与 `enterprise/**`（排除测试）做 `ast` 静态扫描：按模块变量解析 `APIRouter(prefix=...)` / 子 `FastAPI()`；从 `proxy_server.app` 出发沿 `include_router(child, prefix=...)`、`app.mount(prefix, sub_app)` 与模块级别名（如 `enterprise_router = _enterprise_router`）递归拼接前缀；惰性路由注册表 `_lazy_features.LAZY_FEATURES` 中的 37 个特性按其 `register_fn`（`_include_router` / `_mount_app("/mcp")`）接入；路径与方法中的常量、跨模块导入常量、`import *` 再导出与常量 f-string 均静态求值；`api_route` / `add_api_route` 取 `methods=` 实参（缺省为 GET），`websocket` 记为 `WEBSOCKET`，`app.router.routes.append(Route(...))` 与字面量 `for` 循环展开登记；`daily_activity_routes.py` 中按 resolver `route_prefixes` 循环注册的路由按 `daily_activity_scopes.py` 的常量静态展开；非路由 ASGI 挂载（MCP streamable handler、静态文件）记为 `MOUNT`。`[ENT]` 判定：位于 `enterprise/`，或 handler 函数体 / 路由装饰器 / 所属 router 的 `dependencies` 引用了 `premium_user`、`_license_check`、`enterprise_license`、`require_enterprise` 类标识符。

**已知局限**（实现前逐项核实）：① `[ENT]` 只看 handler 本身及路由级依赖，不追踪 handler 调用的下游 helper 中的授权检查，可能少标；② `.well-known` 路由中的 `well_known_root_suffix()` 按 `SERVER_ROOT_PATH` 未设置（空串）求值，设置后路径中会插入根路径段；`SERVER_ROOT_PATH` / `SERVER_ROOT_PATHS` 对全部路由的整体前缀不在表中体现；③ 同一 (方法, 路径) 多处定义时合并为一行并列出全部来源，明细见文末；④ FastAPI 框架自带的 `/openapi.json`、`/redoc` 与 docs 页（默认 `/`，与 `GET /` handler 冲突）由环境变量控制，列入运行时注册清单；⑤ 扫描不执行代码，`if` 分支内的条件注册（如 UI 静态目录存在才挂载）一律视为已注册。 P0-R（R1-c）复核：参考源中没有任何 `include_router` 携带 `prefix` 实参（`git grep -E "include_router\([^)]*prefix"` 无命中），前缀全部来自 `APIRouter(prefix=…)`，拼接正确；非字面量路径共 5 处装饰器（常量）与 8 处 f-string（`.well-known/oauth-*{well_known_root_suffix()}…`），均已解析并含于各表；扫描未覆盖的只有 ENT `liteadmin.py` 的两条路由，已按文件名与公开资料登记（外部连接器表）。

状态取值：`未开始` / `实现中` / `已验收` / `不适用（附理由）` / `待核实`。

#### Chat / Completions / Embeddings / Moderations / Rerank（13 条，Rust 归属：app::inference::{chat,completions,embeddings,moderations,rerank}）

| 方法 | 旧路径 | 来源 | 企业 | 状态 |
|---|---|---|---|---|
| POST | `[/v1]/chat/completions` | `P/proxy_server.py` |  | 实现中（P3，D15：只提供 `/v1/chat/completions`，无 `/v1` 前缀的旧别名不保留；路由与协议错误映射已落地，经真实 provider 的端到端随 Part B 验收） |
| POST | `[/v1]/completions` | `P/proxy_server.py` |  | 实现中（P3，D15：只提供 `/v1/completions`，无 `/v1` 前缀的旧别名不保留；经真实 provider 的端到端随 Part B 验收） |
| POST | `[/v1]/embeddings` | `P/proxy_server.py` |  | 实现中（P3，D15 例外 E-T25-1：除提供 `/v1/embeddings` 外，另提供无 `/v1` 的 `/embeddings`，对应 api_base 不带 `/v1` 的 SDK 用法，这是唯一的无 `/v1` 别名；经真实 provider 的端到端随 Part B 验收） |
| POST | `/engines/{model:path}/chat/completions` | `P/proxy_server.py` |  | 实现中（P3，D15：SDK 形态别名，模型取自路径，请求体中的 `model` 与路径不同则 400；经真实 provider 的端到端随 Part B 验收） |
| POST | `/engines/{model:path}/completions` | `P/proxy_server.py` |  | 实现中（P3，D15：SDK 形态别名，模型取自路径，请求体中的 `model` 与路径不同则 400；经真实 provider 的端到端随 Part B 验收） |
| POST | `/engines/{model:path}/embeddings` | `P/proxy_server.py` |  | 实现中（P3，D15：SDK 形态别名，模型取自路径，请求体中的 `model` 与路径不同则 400；经真实 provider 的端到端随 Part B 验收） |
| POST | `[/v1]/moderations` | `P/proxy_server.py` |  | 未开始 |
| POST | `/openai/deployments/{model:path}/chat/completions` | `P/proxy_server.py` |  | 实现中（P3，D15：SDK 形态别名，模型取自路径，请求体中的 `model` 与路径不同则 400；经真实 provider 的端到端随 Part B 验收） |
| POST | `/openai/deployments/{model:path}/completions` | `P/proxy_server.py` |  | 实现中（P3，D15：SDK 形态别名，模型取自路径，请求体中的 `model` 与路径不同则 400；经真实 provider 的端到端随 Part B 验收） |
| POST | `/openai/deployments/{model:path}/embeddings` | `P/proxy_server.py` |  | 实现中（P3，D15：SDK 形态别名，模型取自路径，请求体中的 `model` 与路径不同则 400；经真实 provider 的端到端随 Part B 验收） |
| POST | `/queue/chat/completions` | `P/proxy_server.py` |  | 不适用（P3，D15：由 `/v1/chat/completions` 加 `litellm.priority` 取代，排队在 P9，§8.24.8） |
| POST | `[/v1]/rerank` | `P/rerank_endpoints/endpoints.py` |  | 未开始 |
| POST | `/v2/rerank` | `P/rerank_endpoints/endpoints.py` |  | 未开始 |

#### Responses / Realtime / Live（29 条，Rust 归属：app::inference::{responses,realtime}）

| 方法 | 旧路径 | 来源 | 企业 | 状态 |
|---|---|---|---|---|
| POST | `/cursor/chat/completions` | `P/response_api_endpoints/endpoints.py` |  | 未开始 |
| GET | `/cursor/models` | `P/response_api_endpoints/endpoints.py` |  | 未开始 |
| GET | `/cursor/v1/models` | `P/response_api_endpoints/endpoints.py` |  | 未开始 |
| WEBSOCKET | `[/v1]/live/sessions` | `P/proxy_server.py` |  | 未开始 |
| WEBSOCKET | `/openai/v1/live/sessions` | `P/proxy_server.py` |  | 未开始 |
| WEBSOCKET | `/openai/v1/realtime` | `P/proxy_server.py` |  | 未开始 |
| POST | `/openai/v1/realtime/calls` | `P/realtime_endpoints/endpoints.py` |  | 未开始 |
| POST | `/openai/v1/realtime/client_secrets` | `P/realtime_endpoints/endpoints.py` |  | 未开始 |
| POST | `/openai/v1/realtime/transcription_sessions` | `P/realtime_endpoints/endpoints.py` |  | 未开始 |
| POST | `/openai/v1/responses` | `P/response_api_endpoints/endpoints.py` |  | 未开始 |
| POST | `/openai/v1/responses/compact` | `P/response_api_endpoints/endpoints.py` |  | 未开始 |
| POST | `/openai/v1/responses/input_tokens` | `P/response_api_endpoints/endpoints.py` |  | 未开始 |
| DELETE | `/openai/v1/responses/{response_id}` | `P/response_api_endpoints/endpoints.py` |  | 未开始 |
| GET | `/openai/v1/responses/{response_id}` | `P/response_api_endpoints/endpoints.py` |  | 未开始 |
| POST | `/openai/v1/responses/{response_id}/cancel` | `P/response_api_endpoints/endpoints.py` |  | 未开始 |
| GET | `/openai/v1/responses/{response_id}/input_items` | `P/response_api_endpoints/endpoints.py` |  | 未开始 |
| WEBSOCKET | `[/v1]/realtime` | `P/proxy_server.py` |  | 未开始 |
| POST | `[/v1]/realtime/calls` | `P/realtime_endpoints/endpoints.py` |  | 未开始 |
| POST | `[/v1]/realtime/client_secrets` | `P/realtime_endpoints/endpoints.py` |  | 未开始 |
| POST | `[/v1]/realtime/transcription_sessions` | `P/realtime_endpoints/endpoints.py` |  | 未开始 |
| POST | `[/v1]/responses` | `P/response_api_endpoints/endpoints.py` |  | 未开始 |
| WEBSOCKET | `[/v1]/responses` | `P/response_api_endpoints/endpoints.py` |  | 未开始 |
| POST | `[/v1]/responses/compact` | `P/response_api_endpoints/endpoints.py` |  | 未开始 |
| POST | `[/v1]/responses/input_tokens` | `P/response_api_endpoints/endpoints.py` |  | 未开始 |
| DELETE | `[/v1]/responses/{response_id}` | `P/response_api_endpoints/endpoints.py` |  | 未开始 |
| GET | `[/v1]/responses/{response_id}` | `P/response_api_endpoints/endpoints.py` |  | 未开始 |
| POST | `[/v1]/responses/{response_id}/cancel` | `P/response_api_endpoints/endpoints.py` |  | 未开始 |
| GET | `[/v1]/responses/{response_id}/input_items` | `P/response_api_endpoints/endpoints.py` |  | 未开始 |
| WEBSOCKET | `/vertex_ai/live` | `P/proxy_server.py` |  | 未开始 |

#### Anthropic Messages / count_tokens（3 条，Rust 归属：app::inference::messages）

| 方法 | 旧路径 | 来源 | 企业 | 状态 |
|---|---|---|---|---|
| POST | `/api/event_logging/batch` | `P/anthropic_endpoints/endpoints.py` |  | 实现中（P3，D15：路由已落地，无鉴权，限流与读取时限见 §8.23.13 的实现期回写） |
| POST | `/v1/messages` | `P/anthropic_endpoints/endpoints.py` |  | 实现中（P3：路由与 Anthropic 错误形态已落地，经真实 provider 的端到端随 Part B 验收） |
| POST | `/v1/messages/count_tokens` | `P/anthropic_endpoints/endpoints.py` |  | 实现中（P3：anthropic、bedrock、vertex 原生计数，其余经 `Tokenizer` 估算并带 `x-litellm-token-count: estimated`，§7.2；经真实 provider 的端到端随 Part B 验收） |

#### Google 原生（generateContent / countTokens / Interactions / 托管 agents）（19 条，Rust 归属：app::inference::{gemini_native,interactions}）

| 方法 | 旧路径 | 来源 | 企业 | 状态 |
|---|---|---|---|---|
| POST | `/interactions` | `P/google_endpoints/endpoints.py` |  | 未开始 |
| DELETE | `/interactions/{interaction_id}` | `P/google_endpoints/endpoints.py` |  | 未开始 |
| GET | `/interactions/{interaction_id}` | `P/google_endpoints/endpoints.py` |  | 未开始 |
| POST | `/interactions/{interaction_id}/cancel` | `P/google_endpoints/endpoints.py` |  | 未开始 |
| POST | `/models/{model_name:path}:countTokens` | `P/google_endpoints/endpoints.py` |  | 未开始 |
| POST | `/models/{model_name:path}:generateContent` | `P/google_endpoints/endpoints.py` |  | 未开始 |
| POST | `/models/{model_name:path}:streamGenerateContent` | `P/google_endpoints/endpoints.py` |  | 未开始 |
| GET | `/v1beta/agents` | `P/google_endpoints/agents_endpoints.py` |  | 未开始 |
| POST | `/v1beta/agents` | `P/google_endpoints/agents_endpoints.py` |  | 未开始 |
| DELETE | `/v1beta/agents/{name}` | `P/google_endpoints/agents_endpoints.py` |  | 未开始 |
| GET | `/v1beta/agents/{name}` | `P/google_endpoints/agents_endpoints.py` |  | 未开始 |
| GET | `/v1beta/agents/{name}/versions` | `P/google_endpoints/agents_endpoints.py` |  | 未开始 |
| POST | `/v1beta/interactions` | `P/google_endpoints/endpoints.py` |  | 未开始 |
| DELETE | `/v1beta/interactions/{interaction_id}` | `P/google_endpoints/endpoints.py` |  | 未开始 |
| GET | `/v1beta/interactions/{interaction_id}` | `P/google_endpoints/endpoints.py` |  | 未开始 |
| POST | `/v1beta/interactions/{interaction_id}/cancel` | `P/google_endpoints/endpoints.py` |  | 未开始 |
| POST | `/v1beta/models/{model_name:path}:countTokens` | `P/google_endpoints/endpoints.py` |  | 未开始 |
| POST | `/v1beta/models/{model_name:path}:generateContent` | `P/google_endpoints/endpoints.py` |  | 未开始 |
| POST | `/v1beta/models/{model_name:path}:streamGenerateContent` | `P/google_endpoints/endpoints.py` |  | 未开始 |

#### Images / Audio / Video / OCR（16 条，Rust 归属：app::inference::{images,audio,video,ocr}）

| 方法 | 旧路径 | 来源 | 企业 | 状态 |
|---|---|---|---|---|
| POST | `[/v1]/audio/speech` | `P/proxy_server.py` |  | 未开始 |
| POST | `[/v1]/audio/transcriptions` | `P/proxy_server.py` |  | 未开始 |
| POST | `[/v1]/images/edits` | `P/image_endpoints/endpoints.py` |  | 未开始 |
| POST | `[/v1]/images/generations` | `P/image_endpoints/endpoints.py` |  | 未开始 |
| POST | `[/v1]/ocr` | `P/ocr_endpoints/endpoints.py` |  | 未开始 |
| POST | `/openai/deployments/{model:path}/images/edits` | `P/image_endpoints/endpoints.py` |  | 未开始 |
| POST | `/openai/deployments/{model:path}/images/generations` | `P/image_endpoints/endpoints.py` |  | 未开始 |
| GET | `[/v1]/videos` | `P/video_endpoints/endpoints.py` |  | 未开始 |
| POST | `[/v1]/videos` | `P/video_endpoints/endpoints.py` |  | 未开始 |
| POST | `[/v1]/videos/characters` | `P/video_endpoints/endpoints.py` |  | 未开始 |
| GET | `[/v1]/videos/characters/{character_id}` | `P/video_endpoints/endpoints.py` |  | 未开始 |
| POST | `[/v1]/videos/edits` | `P/video_endpoints/endpoints.py` |  | 未开始 |
| POST | `[/v1]/videos/extensions` | `P/video_endpoints/endpoints.py` |  | 未开始 |
| GET | `[/v1]/videos/{video_id}` | `P/video_endpoints/endpoints.py` |  | 未开始 |
| GET | `[/v1]/videos/{video_id}/content` | `P/video_endpoints/endpoints.py` |  | 未开始 |
| POST | `[/v1]/videos/{video_id}/remix` | `P/video_endpoints/endpoints.py` |  | 未开始 |

#### Files / Batches / Fine-tuning（22 条，Rust 归属：app::inference::{files,batches,fine_tuning}）

| 方法 | 旧路径 | 来源 | 企业 | 状态 |
|---|---|---|---|---|
| GET | `[/v1]/batches` | `P/batches_endpoints/endpoints.py` |  | 未开始 |
| POST | `[/v1]/batches` | `P/batches_endpoints/endpoints.py` |  | 未开始 |
| GET | `[/v1]/batches/{batch_id:path}` | `P/batches_endpoints/endpoints.py` |  | 未开始 |
| POST | `[/v1]/batches/{batch_id:path}/cancel` | `P/batches_endpoints/endpoints.py` |  | 未开始 |
| GET | `[/v1]/files` | `P/openai_files_endpoints/files_endpoints.py` |  | 未开始 |
| POST | `[/v1]/files` | `P/openai_files_endpoints/files_endpoints.py` |  | 未开始 |
| DELETE | `[/v1]/files/{file_id:path}` | `P/openai_files_endpoints/files_endpoints.py` |  | 未开始 |
| GET | `[/v1]/files/{file_id:path}` | `P/openai_files_endpoints/files_endpoints.py` |  | 未开始 |
| GET | `[/v1]/files/{file_id:path}/content` | `P/openai_files_endpoints/files_endpoints.py` |  | 未开始 |
| GET | `[/v1]/fine_tuning/jobs` | `P/fine_tuning_endpoints/endpoints.py` | ENT | 未开始 |
| POST | `[/v1]/fine_tuning/jobs` | `P/fine_tuning_endpoints/endpoints.py` | ENT | 未开始 |
| GET | `[/v1]/fine_tuning/jobs/{fine_tuning_job_id:path}` | `P/fine_tuning_endpoints/endpoints.py` | ENT | 未开始 |
| POST | `[/v1]/fine_tuning/jobs/{fine_tuning_job_id:path}/cancel` | `P/fine_tuning_endpoints/endpoints.py` | ENT | 未开始 |
| GET | `/{provider}/v1/batches` | `P/batches_endpoints/endpoints.py` |  | 未开始 |
| POST | `/{provider}/v1/batches` | `P/batches_endpoints/endpoints.py` |  | 未开始 |
| GET | `/{provider}/v1/batches/{batch_id:path}` | `P/batches_endpoints/endpoints.py` |  | 未开始 |
| POST | `/{provider}/v1/batches/{batch_id:path}/cancel` | `P/batches_endpoints/endpoints.py` |  | 未开始 |
| GET | `/{provider}/v1/files` | `P/openai_files_endpoints/files_endpoints.py` |  | 未开始 |
| POST | `/{provider}/v1/files` | `P/openai_files_endpoints/files_endpoints.py` |  | 未开始 |
| DELETE | `/{provider}/v1/files/{file_id:path}` | `P/openai_files_endpoints/files_endpoints.py` |  | 未开始 |
| GET | `/{provider}/v1/files/{file_id:path}` | `P/openai_files_endpoints/files_endpoints.py` |  | 未开始 |
| GET | `/{provider}/v1/files/{file_id:path}/content` | `P/openai_files_endpoints/files_endpoints.py` |  | 未开始 |

#### Vector stores / RAG / Search（31 条，Rust 归属：app::inference::{vector_stores,rag,search}）

| 方法 | 旧路径 | 来源 | 企业 | 状态 |
|---|---|---|---|---|
| GET | `/v1/indexes` | `P/vector_store_endpoints/endpoints.py` |  | 未开始 |
| POST | `/v1/indexes` | `P/vector_store_endpoints/endpoints.py` |  | 未开始 |
| POST | `[/v1]/rag/ingest` | `P/rag_endpoints/endpoints.py` |  | 未开始 |
| POST | `[/v1]/rag/query` | `P/rag_endpoints/endpoints.py` |  | 未开始 |
| POST | `[/v1]/search` | `P/search_endpoints/endpoints.py` |  | 未开始 |
| GET | `[/v1]/search/tools` | `P/search_endpoints/endpoints.py` |  | 未开始 |
| POST | `[/v1]/search/{search_tool_name}` | `P/search_endpoints/endpoints.py` |  | 未开始 |
| POST | `/search_tools` | `P/search_endpoints/search_tool_management.py` |  | 未开始 |
| GET | `/search_tools/list` | `P/search_endpoints/search_tool_management.py` |  | 未开始 |
| POST | `/search_tools/test_connection` | `P/search_endpoints/search_tool_management.py` |  | 未开始 |
| GET | `/search_tools/ui/available_providers` | `P/search_endpoints/search_tool_management.py` |  | 未开始 |
| DELETE | `/search_tools/{search_tool_id}` | `P/search_endpoints/search_tool_management.py` |  | 未开始 |
| GET | `/search_tools/{search_tool_id}` | `P/search_endpoints/search_tool_management.py` |  | 未开始 |
| PUT | `/search_tools/{search_tool_id}` | `P/search_endpoints/search_tool_management.py` |  | 未开始 |
| POST | `/vector_store/delete` | `P/vector_store_endpoints/management_endpoints.py` |  | 未开始 |
| POST | `/vector_store/info` | `P/vector_store_endpoints/management_endpoints.py` |  | 未开始 |
| GET | `[/v1]/vector_store/list` | `P/vector_store_endpoints/management_endpoints.py` |  | 未开始 |
| POST | `/vector_store/new` | `P/vector_store_endpoints/management_endpoints.py` |  | 未开始 |
| POST | `/vector_store/update` | `P/vector_store_endpoints/management_endpoints.py` |  | 未开始 |
| GET | `[/v1]/vector_stores` | `P/vector_store_endpoints/endpoints.py` |  | 未开始 |
| POST | `[/v1]/vector_stores` | `P/vector_store_endpoints/endpoints.py` |  | 未开始 |
| POST | `[/v1]/vector_stores/{vector_store_id:path}/search` | `P/vector_store_endpoints/endpoints.py` |  | 未开始 |
| DELETE | `[/v1]/vector_stores/{vector_store_id}` | `P/vector_store_endpoints/endpoints.py` |  | 未开始 |
| GET | `[/v1]/vector_stores/{vector_store_id}` | `P/vector_store_endpoints/endpoints.py` |  | 未开始 |
| POST | `[/v1]/vector_stores/{vector_store_id}` | `P/vector_store_endpoints/endpoints.py` |  | 未开始 |
| GET | `[/v1]/vector_stores/{vector_store_id}/files` | `P/vector_store_files_endpoints/endpoints.py` |  | 未开始 |
| POST | `[/v1]/vector_stores/{vector_store_id}/files` | `P/vector_store_files_endpoints/endpoints.py` |  | 未开始 |
| DELETE | `[/v1]/vector_stores/{vector_store_id}/files/{file_id}` | `P/vector_store_files_endpoints/endpoints.py` |  | 未开始 |
| GET | `[/v1]/vector_stores/{vector_store_id}/files/{file_id}` | `P/vector_store_files_endpoints/endpoints.py` |  | 未开始 |
| POST | `[/v1]/vector_stores/{vector_store_id}/files/{file_id}` | `P/vector_store_files_endpoints/endpoints.py` |  | 未开始 |
| GET | `[/v1]/vector_stores/{vector_store_id}/files/{file_id}/content` | `P/vector_store_files_endpoints/endpoints.py` |  | 未开始 |

#### Assistants / Threads / Containers / Evals（23 条，Rust 归属：app::inference::{assistants,containers,evals}）

| 方法 | 旧路径 | 来源 | 企业 | 状态 |
|---|---|---|---|---|
| GET | `[/v1]/assistants` | `P/proxy_server.py` |  | 未开始 |
| POST | `[/v1]/assistants` | `P/proxy_server.py` |  | 未开始 |
| DELETE | `[/v1]/assistants/{assistant_id:path}` | `P/proxy_server.py` |  | 未开始 |
| GET | `[/v1]/containers` | `P/container_endpoints/endpoints.py` |  | 未开始 |
| POST | `[/v1]/containers` | `P/container_endpoints/endpoints.py` |  | 未开始 |
| DELETE | `[/v1]/containers/{container_id}` | `P/container_endpoints/endpoints.py` |  | 未开始 |
| GET | `[/v1]/containers/{container_id}` | `P/container_endpoints/endpoints.py` |  | 未开始 |
| GET | `/v1/evals` | `P/openai_evals_endpoints/endpoints.py` |  | 未开始 |
| POST | `/v1/evals` | `P/openai_evals_endpoints/endpoints.py` |  | 未开始 |
| DELETE | `/v1/evals/{eval_id}` | `P/openai_evals_endpoints/endpoints.py` |  | 未开始 |
| GET | `/v1/evals/{eval_id}` | `P/openai_evals_endpoints/endpoints.py` |  | 未开始 |
| POST | `/v1/evals/{eval_id}` | `P/openai_evals_endpoints/endpoints.py` |  | 未开始 |
| POST | `/v1/evals/{eval_id}/cancel` | `P/openai_evals_endpoints/endpoints.py` |  | 未开始 |
| GET | `/v1/evals/{eval_id}/runs` | `P/openai_evals_endpoints/endpoints.py` |  | 未开始 |
| POST | `/v1/evals/{eval_id}/runs` | `P/openai_evals_endpoints/endpoints.py` |  | 未开始 |
| DELETE | `/v1/evals/{eval_id}/runs/{run_id}` | `P/openai_evals_endpoints/endpoints.py` |  | 未开始 |
| GET | `/v1/evals/{eval_id}/runs/{run_id}` | `P/openai_evals_endpoints/endpoints.py` |  | 未开始 |
| POST | `/v1/evals/{eval_id}/runs/{run_id}` | `P/openai_evals_endpoints/endpoints.py` |  | 未开始 |
| POST | `[/v1]/threads` | `P/proxy_server.py` |  | 未开始 |
| GET | `[/v1]/threads/{thread_id}` | `P/proxy_server.py` |  | 未开始 |
| GET | `[/v1]/threads/{thread_id}/messages` | `P/proxy_server.py` |  | 未开始 |
| POST | `[/v1]/threads/{thread_id}/messages` | `P/proxy_server.py` |  | 未开始 |
| POST | `[/v1]/threads/{thread_id}/runs` | `P/proxy_server.py` |  | 未开始 |

#### Skills（API 与发现）（7 条，Rust 归属：app::platform::skills）

| 方法 | 旧路径 | 来源 | 企业 | 状态 |
|---|---|---|---|---|
| GET | `/.well-known/agent-skills/index.json` | `P/discovery_endpoints/agent_skills_endpoints.py` |  | 未开始 |
| GET | `/.well-known/skills/index.json` | `P/discovery_endpoints/agent_skills_endpoints.py` |  | 未开始 |
| GET | `/v1/skills` | `P/anthropic_endpoints/skills_endpoints.py` |  | 未开始 |
| POST | `/v1/skills` | `P/anthropic_endpoints/skills_endpoints.py` |  | 未开始 |
| DELETE | `/v1/skills/{skill_id}` | `P/anthropic_endpoints/skills_endpoints.py` |  | 未开始 |
| GET | `/v1/skills/{skill_id}` | `P/anthropic_endpoints/skills_endpoints.py` |  | 未开始 |
| GET | `/v1/skills/{skill_id}/archive` | `P/discovery_endpoints/agent_skills_endpoints.py` |  | 未开始 |

#### 推理工具类 utils（4 条，Rust 归属：app::inference::utils）

| 方法 | 旧路径 | 来源 | 企业 | 状态 |
|---|---|---|---|---|
| GET | `/utils/model_info` | `P/proxy_server.py` |  | 未开始 |
| GET | `/utils/supported_openai_params` | `P/proxy_server.py` |  | 未开始 |
| POST | `/utils/token_counter` | `P/proxy_server.py` |  | 未开始 |
| POST | `/utils/transform_request` | `P/proxy_server.py` |  | 未开始 |

#### Passthrough（内置 provider 透传与配置）（44 条，Rust 归属：app::passthrough）

| 方法 | 旧路径 | 来源 | 企业 | 状态 |
|---|---|---|---|---|
| GET/POST/PUT/DELETE/PATCH | `/anthropic/{endpoint:path}` | `P/pass_through_endpoints/llm_passthrough_endpoints.py` |  | 未开始 |
| GET/POST/PUT/DELETE/PATCH | `/assemblyai/{endpoint:path}` | `P/pass_through_endpoints/llm_passthrough_endpoints.py` |  | 未开始 |
| GET/POST/PUT/DELETE/PATCH | `/azure/{endpoint:path}` | `P/pass_through_endpoints/llm_passthrough_endpoints.py` |  | 未开始 |
| GET/POST/PUT/DELETE/PATCH | `/azure_ai/{endpoint:path}` | `P/pass_through_endpoints/llm_passthrough_endpoints.py` |  | 未开始 |
| GET/POST/PUT/DELETE/PATCH | `/azure_speech/{endpoint:path}` | `P/pass_through_endpoints/llm_passthrough_endpoints.py` |  | 未开始 |
| GET | `/backend-api/codex/{endpoint}` | `P/pass_through_endpoints/codex_passthrough_endpoints.py` |  | 未开始 |
| POST | `/backend-api/codex/{endpoint}` | `P/pass_through_endpoints/codex_passthrough_endpoints.py` |  | 未开始 |
| GET/POST/PUT/DELETE/PATCH | `/bedrock/{endpoint:path}` | `P/pass_through_endpoints/llm_passthrough_endpoints.py` |  | 未开始 |
| POST | `/bespoke/v1/systemone` | `P/pass_through_endpoints/llm_passthrough_endpoints.py` |  | 未开始 |
| GET/POST/PUT/DELETE/PATCH | `/cohere/{endpoint:path}` | `P/pass_through_endpoints/llm_passthrough_endpoints.py` |  | 未开始 |
| POST | `/comprehendmedical` | `P/pass_through_endpoints/llm_passthrough_endpoints.py` |  | 未开始 |
| POST | `/comprehendmedical/{operation}` | `P/pass_through_endpoints/llm_passthrough_endpoints.py` |  | 未开始 |
| DELETE | `/config/pass_through_endpoint` | `P/pass_through_endpoints/pass_through_endpoints.py` |  | 未开始 |
| GET | `/config/pass_through_endpoint` | `P/pass_through_endpoints/pass_through_endpoints.py` |  | 未开始 |
| POST | `/config/pass_through_endpoint` | `P/pass_through_endpoints/pass_through_endpoints.py` |  | 未开始 |
| GET | `/config/pass_through_endpoint/team/{team_id}` | `P/pass_through_endpoints/pass_through_endpoints.py` |  | 未开始 |
| POST | `/config/pass_through_endpoint/{endpoint_id}` | `P/pass_through_endpoints/pass_through_endpoints.py` |  | 未开始 |
| GET/POST/PUT/DELETE/PATCH | `/cursor/{endpoint:path}` | `P/pass_through_endpoints/llm_passthrough_endpoints.py` |  | 未开始 |
| WEBSOCKET | `/deepgram/listen` | `P/pass_through_endpoints/llm_passthrough_endpoints.py` |  | 未开始 |
| WEBSOCKET | `/deepgram/v1/listen` | `P/pass_through_endpoints/llm_passthrough_endpoints.py` |  | 未开始 |
| GET/POST/PUT/DELETE/PATCH | `/eu.assemblyai/{endpoint:path}` | `P/pass_through_endpoints/llm_passthrough_endpoints.py` |  | 未开始 |
| POST | `/eu_jev/v1/systemone` | `P/pass_through_endpoints/llm_passthrough_endpoints.py` |  | 未开始 |
| GET/POST/PUT/DELETE/PATCH | `/fal_ai/{endpoint:path}` | `P/pass_through_endpoints/llm_passthrough_endpoints.py` |  | 未开始 |
| GET/POST/PUT/DELETE/PATCH | `/gemini/{endpoint:path}` | `P/pass_through_endpoints/llm_passthrough_endpoints.py` |  | 未开始 |
| GET/POST/PUT/DELETE/PATCH | `/gigachat/{endpoint:path}` | `P/pass_through_endpoints/llm_passthrough_endpoints.py` |  | 未开始 |
| GET/POST/PUT/DELETE/PATCH | `/langfuse/{endpoint:path}` | `P/vertex_ai_endpoints/langfuse_endpoints.py` |  | 未开始 |
| POST | `/laya/v1/systemone` | `P/pass_through_endpoints/llm_passthrough_endpoints.py` |  | 未开始 |
| GET/POST/PUT/DELETE/PATCH | `/milvus/{endpoint:path}` | `P/pass_through_endpoints/llm_passthrough_endpoints.py` |  | 未开始 |
| GET/POST/PUT/DELETE/PATCH | `/mistral/{endpoint:path}` | `P/pass_through_endpoints/llm_passthrough_endpoints.py` |  | 未开始 |
| GET/POST/PUT/DELETE/PATCH | `/nvidia_nim/{endpoint:path}` | `P/pass_through_endpoints/llm_passthrough_endpoints.py` |  | 未开始 |
| GET/POST/PUT/DELETE/PATCH | `/openai/{endpoint:path}` | `P/pass_through_endpoints/llm_passthrough_endpoints.py` |  | 未开始 |
| WEBSOCKET | `/openai/{endpoint:path}` | `P/pass_through_endpoints/llm_passthrough_endpoints.py` |  | 未开始 |
| GET/POST/PUT/DELETE/PATCH | `/openai_passthrough/{endpoint:path}` | `P/pass_through_endpoints/openai_passthrough_endpoints.py` |  | 未开始 |
| WEBSOCKET | `/openai_passthrough/{endpoint:path}` | `P/pass_through_endpoints/llm_passthrough_endpoints.py` |  | 未开始 |
| GET/POST/PUT/DELETE/PATCH | `/openrouter/{endpoint:path}` | `P/pass_through_endpoints/llm_passthrough_endpoints.py` |  | 未开始 |
| GET/POST | `/tinyfish/{endpoint:path}` | `P/pass_through_endpoints/llm_passthrough_endpoints.py` |  | 未开始 |
| POST | `/transcribe` | `P/pass_through_endpoints/llm_passthrough_endpoints.py` |  | 未开始 |
| POST | `/transcribe/{operation}` | `P/pass_through_endpoints/llm_passthrough_endpoints.py` |  | 未开始 |
| GET/POST/PUT/DELETE/PATCH | `/typesafe/{endpoint:path}` | `P/pass_through_endpoints/llm_passthrough_endpoints.py` |  | 未开始 |
| GET/POST/PUT/DELETE/PATCH | `/vertex-ai/{endpoint:path}` | `P/pass_through_endpoints/llm_passthrough_endpoints.py` |  | 未开始 |
| GET/POST/PUT/DELETE/PATCH | `/vertex_ai/discovery/{endpoint:path}` | `P/pass_through_endpoints/llm_passthrough_endpoints.py` |  | 未开始 |
| GET/POST/PUT/DELETE/PATCH | `/vertex_ai/{endpoint:path}` | `P/pass_through_endpoints/llm_passthrough_endpoints.py` |  | 未开始 |
| GET/POST/PUT/DELETE/PATCH | `/vllm/{endpoint:path}` | `P/pass_through_endpoints/llm_passthrough_endpoints.py` |  | 未开始 |
| GET/POST/PUT/DELETE/PATCH | `/watsonx/{endpoint:path}` | `P/pass_through_endpoints/llm_passthrough_endpoints.py` |  | 未开始 |

#### Claude Code 网关（11 条，Rust 归属：app::platform::claude_code_gateway）

| 方法 | 旧路径 | 来源 | 企业 | 状态 |
|---|---|---|---|---|
| GET | `/claude_code_gateway/.well-known/oauth-authorization-server` | `P/anthropic_endpoints/gateway_endpoints.py` |  | 未开始 |
| GET | `/claude_code_gateway/managed/settings` | `P/anthropic_endpoints/gateway_endpoints.py` |  | 未开始 |
| POST | `/claude_code_gateway/oauth/device_authorization` | `P/anthropic_endpoints/gateway_endpoints.py` |  | 未开始 |
| POST | `/claude_code_gateway/oauth/revoke` | `P/anthropic_endpoints/gateway_endpoints.py` |  | 未开始 |
| POST | `/claude_code_gateway/oauth/token` | `P/anthropic_endpoints/gateway_endpoints.py` |  | 未开始 |
| POST | `/claude_code_gateway/v1/logs` | `P/anthropic_endpoints/gateway_endpoints.py` |  | 未开始 |
| POST | `/claude_code_gateway/v1/messages` | `P/anthropic_endpoints/gateway_endpoints.py` |  | 未开始 |
| POST | `/claude_code_gateway/v1/messages/count_tokens` | `P/anthropic_endpoints/gateway_endpoints.py` |  | 未开始 |
| POST | `/claude_code_gateway/v1/metrics` | `P/anthropic_endpoints/gateway_endpoints.py` |  | 未开始 |
| GET | `/claude_code_gateway/v1/models` | `P/anthropic_endpoints/gateway_endpoints.py` |  | 未开始 |
| POST | `/claude_code_gateway/v1/traces` | `P/anthropic_endpoints/gateway_endpoints.py` |  | 未开始 |

#### Claude Code 插件市场（8 条，Rust 归属：app::platform::claude_code_marketplace）

| 方法 | 旧路径 | 来源 | 企业 | 状态 |
|---|---|---|---|---|
| GET | `/claude-code/marketplace.json` | `P/anthropic_endpoints/claude_code_endpoints/claude_code_marketplace.py` |  | 未开始 |
| GET | `/claude-code/plugins` | `P/anthropic_endpoints/claude_code_endpoints/claude_code_marketplace.py` |  | 未开始 |
| POST | `/claude-code/plugins` | `P/anthropic_endpoints/claude_code_endpoints/claude_code_marketplace.py` |  | 未开始 |
| DELETE | `/claude-code/plugins/{plugin_name}` | `P/anthropic_endpoints/claude_code_endpoints/claude_code_marketplace.py` |  | 未开始 |
| GET | `/claude-code/plugins/{plugin_name}` | `P/anthropic_endpoints/claude_code_endpoints/claude_code_marketplace.py` |  | 未开始 |
| PUT | `/claude-code/plugins/{plugin_name}` | `P/anthropic_endpoints/claude_code_endpoints/claude_code_marketplace.py` |  | 未开始 |
| POST | `/claude-code/plugins/{plugin_name}/disable` | `P/anthropic_endpoints/claude_code_endpoints/claude_code_marketplace.py` |  | 未开始 |
| POST | `/claude-code/plugins/{plugin_name}/enable` | `P/anthropic_endpoints/claude_code_endpoints/claude_code_marketplace.py` |  | 未开始 |

#### MCP（93 条，Rust 归属：app::mcp + api-http::mcp）

| 方法 | 旧路径 | 来源 | 企业 | 状态 |
|---|---|---|---|---|
| GET | `/.well-known/jwks.json` | `P/mcp_server/discoverable_endpoints.py` |  | 未开始 |
| GET | `/.well-known/litellm-cli-auth` | `P/mcp_server/discoverable_endpoints.py` |  | 未开始 |
| GET | `/.well-known/oauth-authorization-server` | `P/mcp_server/byok_oauth_endpoints.py`<br>`P/mcp_server/discoverable_endpoints.py` |  | 未开始 |
| GET | `/.well-known/oauth-authorization-server/mcp` | `P/mcp_server/discoverable_endpoints.py` |  | 未开始 |
| GET | `/.well-known/oauth-authorization-server/mcp/{mcp_server_name}` | `P/mcp_server/discoverable_endpoints.py` |  | 未开始 |
| GET | `/.well-known/oauth-authorization-server/v1/mcp/oauth` | `P/mcp_server/byok_oauth_endpoints.py` |  | 未开始 |
| GET | `/.well-known/oauth-authorization-server/{mcp_server_name}` | `P/mcp_server/discoverable_endpoints.py` |  | 未开始 |
| GET | `/.well-known/oauth-authorization-server/{mcp_server_name}/mcp` | `P/mcp_server/discoverable_endpoints.py` |  | 未开始 |
| GET | `/.well-known/oauth-authorization-server/{root_path:path}/v1/mcp/oauth` | `P/mcp_server/byok_oauth_endpoints.py` |  | 未开始 |
| GET | `/.well-known/oauth-protected-resource` | `P/mcp_server/discoverable_endpoints.py` |  | 未开始 |
| GET | `/.well-known/oauth-protected-resource/mcp` | `P/mcp_server/discoverable_endpoints.py` |  | 未开始 |
| GET | `/.well-known/oauth-protected-resource/mcp/{mcp_server_name}` | `P/mcp_server/discoverable_endpoints.py` |  | 未开始 |
| GET | `/.well-known/oauth-protected-resource/{mcp_server_name}/mcp` | `P/mcp_server/discoverable_endpoints.py` |  | 未开始 |
| GET | `/.well-known/openid-configuration` | `P/mcp_server/discoverable_endpoints.py` |  | 未开始 |
| GET | `/authorize` | `P/mcp_server/discoverable_endpoints.py` |  | 未开始 |
| POST | `/authorize/complete` | `P/mcp_server/discoverable_endpoints.py` |  | 未开始 |
| GET | `/authorize/flow` | `P/mcp_server/discoverable_endpoints.py` |  | 未开始 |
| GET | `/authorize/mcp-session` | `P/mcp_server/discoverable_endpoints.py` |  | 未开始 |
| GET | `/callback` | `P/mcp_server/discoverable_endpoints.py` |  | 未开始 |
| GET | `/get/mcp_semantic_filter_settings` | `P/ui_crud_endpoints/proxy_setting_endpoints.py` |  | 未开始 |
| GET | `/get/mcp_tool_search_settings` | `P/ui_crud_endpoints/proxy_setting_endpoints.py` |  | 未开始 |
| POST | `/introspect` | `P/mcp_server/discoverable_endpoints.py` |  | 未开始 |
| GET/POST/PUT/DELETE/PATCH/OPTIONS/HEAD | `/mcp` | `P/proxy_server.py` |  | 未开始 |
| POST | `/mcp-rest/test/connection` | `P/mcp_server/rest_endpoints.py` |  | 未开始 |
| POST | `/mcp-rest/test/tools/list` | `P/mcp_server/rest_endpoints.py` |  | 未开始 |
| POST | `/mcp-rest/tools/call` | `P/mcp_server/rest_endpoints.py` |  | 未开始 |
| GET | `/mcp-rest/tools/list` | `P/mcp_server/rest_endpoints.py` |  | 未开始 |
| MOUNT | `/mcp/` | `P/mcp_server/server.py` |  | 未开始 |
| GET | `/v1/mcp/access_groups` | `P/management_endpoints/mcp_management_endpoints.py` |  | 未开始 |
| GET | `/v1/mcp/discover` | `P/management_endpoints/mcp_management_endpoints.py` |  | 未开始 |
| GET | `/mcp/enabled` | `P/mcp_server/server.py` |  | 未开始 |
| POST | `/v1/mcp/make_public` | `P/management_endpoints/mcp_management_endpoints.py` |  | 未开始 |
| MOUNT | `/mcp/mcp` | `P/mcp_server/server.py` |  | 未开始 |
| GET | `/v1/mcp/network/client-ip` | `P/management_endpoints/mcp_management_endpoints.py` |  | 未开始 |
| GET | `/v1/mcp/oauth/authorize` | `P/mcp_server/byok_oauth_endpoints.py` |  | 未开始 |
| POST | `/v1/mcp/oauth/authorize` | `P/mcp_server/byok_oauth_endpoints.py` |  | 未开始 |
| GET | `/v1/mcp/oauth/protected-resource` | `P/mcp_server/byok_oauth_endpoints.py` |  | 未开始 |
| POST | `/v1/mcp/oauth/token` | `P/mcp_server/byok_oauth_endpoints.py` |  | 未开始 |
| GET | `/v1/mcp/openapi-registry` | `P/management_endpoints/mcp_management_endpoints.py` |  | 未开始 |
| GET/POST/PUT/DELETE/PATCH/OPTIONS/HEAD | `/mcp/proxy` | `P/proxy_server.py` |  | 未开始 |
| GET | `/v1/mcp/registry.json` | `P/management_endpoints/mcp_management_endpoints.py` |  | 未开始 |
| GET | `/v1/mcp/server` | `P/management_endpoints/mcp_management_endpoints.py` |  | 未开始 |
| POST | `/v1/mcp/server` | `P/management_endpoints/mcp_management_endpoints.py` |  | 未开始 |
| PUT | `/v1/mcp/server` | `P/management_endpoints/mcp_management_endpoints.py` |  | 未开始 |
| GET | `/v1/mcp/server/health` | `P/management_endpoints/mcp_management_endpoints.py` |  | 未开始 |
| POST | `/v1/mcp/server/import` | `P/management_endpoints/mcp_management_endpoints.py` |  | 未开始 |
| POST | `/v1/mcp/server/oauth/session` | `P/management_endpoints/mcp_management_endpoints.py` |  | 未开始 |
| GET | `/v1/mcp/server/oauth/{server_id}/authorize` | `P/management_endpoints/mcp_management_endpoints.py` |  | 未开始 |
| POST | `/v1/mcp/server/oauth/{server_id}/register` | `P/management_endpoints/mcp_management_endpoints.py` |  | 未开始 |
| POST | `/v1/mcp/server/oauth/{server_id}/token` | `P/management_endpoints/mcp_management_endpoints.py` |  | 未开始 |
| POST | `/v1/mcp/server/register` | `P/management_endpoints/mcp_management_endpoints.py` |  | 未开始 |
| GET | `/v1/mcp/server/submissions` | `P/management_endpoints/mcp_management_endpoints.py` |  | 未开始 |
| DELETE | `/v1/mcp/server/{server_id}` | `P/management_endpoints/mcp_management_endpoints.py` |  | 未开始 |
| GET | `/v1/mcp/server/{server_id}` | `P/management_endpoints/mcp_management_endpoints.py` |  | 未开始 |
| PUT | `/v1/mcp/server/{server_id}/approve` | `P/management_endpoints/mcp_management_endpoints.py` |  | 未开始 |
| DELETE | `/v1/mcp/server/{server_id}/oauth-user-credential` | `P/management_endpoints/mcp_management_endpoints.py` |  | 未开始 |
| POST | `/v1/mcp/server/{server_id}/oauth-user-credential` | `P/management_endpoints/mcp_management_endpoints.py` |  | 未开始 |
| GET | `/v1/mcp/server/{server_id}/oauth-user-credential/status` | `P/management_endpoints/mcp_management_endpoints.py` |  | 未开始 |
| DELETE | `/v1/mcp/server/{server_id}/pin` | `P/management_endpoints/mcp_management_endpoints.py` |  | 未开始 |
| POST | `/v1/mcp/server/{server_id}/pin` | `P/management_endpoints/mcp_management_endpoints.py` |  | 未开始 |
| PUT | `/v1/mcp/server/{server_id}/reject` | `P/management_endpoints/mcp_management_endpoints.py` |  | 未开始 |
| DELETE | `/v1/mcp/server/{server_id}/user-credential` | `P/management_endpoints/mcp_management_endpoints.py` |  | 未开始 |
| POST | `/v1/mcp/server/{server_id}/user-credential` | `P/management_endpoints/mcp_management_endpoints.py` |  | 未开始 |
| GET | `/v1/mcp/server/{server_id}/user-credentials` | `P/management_endpoints/mcp_management_endpoints.py` |  | 未开始 |
| DELETE | `/v1/mcp/server/{server_id}/user-env-vars` | `P/management_endpoints/mcp_management_endpoints.py` |  | 未开始 |
| GET | `/v1/mcp/server/{server_id}/user-env-vars` | `P/management_endpoints/mcp_management_endpoints.py` |  | 未开始 |
| POST | `/v1/mcp/server/{server_id}/user-env-vars` | `P/management_endpoints/mcp_management_endpoints.py` |  | 未开始 |
| DELETE | `/v1/mcp/sessions` | `P/management_endpoints/mcp_management_endpoints.py` |  | 未开始 |
| GET | `/v1/mcp/sessions` | `P/management_endpoints/mcp_management_endpoints.py` |  | 未开始 |
| GET | `/mcp/sse` | `P/mcp_server/server.py` |  | 未开始 |
| GET | `/mcp/sse/` | `P/mcp_server/server.py` |  | 未开始 |
| POST | `/mcp/sse/messages` | `P/mcp_server/server.py` |  | 未开始 |
| POST | `/mcp/sse/messages/` | `P/mcp_server/server.py` |  | 未开始 |
| GET | `/v1/mcp/tools` | `P/management_endpoints/mcp_management_endpoints.py` |  | 未开始 |
| GET | `/v1/mcp/toolset` | `P/management_endpoints/mcp_management_endpoints.py` |  | 未开始 |
| POST | `/v1/mcp/toolset` | `P/management_endpoints/mcp_management_endpoints.py` |  | 未开始 |
| PUT | `/v1/mcp/toolset` | `P/management_endpoints/mcp_management_endpoints.py` |  | 未开始 |
| DELETE | `/v1/mcp/toolset/{toolset_id}` | `P/management_endpoints/mcp_management_endpoints.py` |  | 未开始 |
| GET | `/v1/mcp/toolset/{toolset_id}` | `P/management_endpoints/mcp_management_endpoints.py` |  | 未开始 |
| GET | `/v1/mcp/user-credentials` | `P/management_endpoints/mcp_management_endpoints.py` |  | 未开始 |
| GET | `/v1/mcp/user-env-vars/status` | `P/management_endpoints/mcp_management_endpoints.py` |  | 未开始 |
| MOUNT | `/mcp/{mcp_server_name}/mcp` | `P/mcp_server/server.py` |  | 未开始 |
| GET | `/oauth/client-metadata.json` | `P/mcp_server/discoverable_endpoints.py` |  | 未开始 |
| POST | `/register` | `P/mcp_server/discoverable_endpoints.py` |  | 未开始 |
| POST | `/revoke` | `P/mcp_server/discoverable_endpoints.py` |  | 未开始 |
| POST | `/token` | `P/mcp_server/discoverable_endpoints.py` |  | 未开始 |
| GET/POST/PUT/DELETE/PATCH/OPTIONS/HEAD | `/toolset/{toolset_name}/mcp` | `P/proxy_server.py` |  | 未开始 |
| PATCH | `/update/mcp_semantic_filter_settings` | `P/ui_crud_endpoints/proxy_setting_endpoints.py` |  | 未开始 |
| PATCH | `/update/mcp_tool_search_settings` | `P/ui_crud_endpoints/proxy_setting_endpoints.py` |  | 未开始 |
| GET | `/{mcp_server_name}/authorize` | `P/mcp_server/discoverable_endpoints.py` |  | 未开始 |
| GET/POST/PUT/DELETE/PATCH/OPTIONS/HEAD | `/{mcp_server_name}/mcp` | `P/proxy_server.py` |  | 未开始 |
| POST | `/{mcp_server_name}/register` | `P/mcp_server/discoverable_endpoints.py` |  | 未开始 |
| POST | `/{mcp_server_name}/token` | `P/mcp_server/discoverable_endpoints.py` |  | 未开始 |

#### A2A / Agents（16 条，Rust 归属：app::agents）

| 方法 | 旧路径 | 来源 | 企业 | 状态 |
|---|---|---|---|---|
| POST | `/v1/a2a/discover` | `P/a2a/endpoints.py` |  | 未开始 |
| POST | `/a2a/{agent_id}` | `P/agent_endpoints/a2a_endpoints.py` |  | 未开始 |
| GET | `/a2a/{agent_id}/.well-known/agent-card.json` | `P/agent_endpoints/a2a_endpoints.py` |  | 未开始 |
| GET | `/a2a/{agent_id}/.well-known/agent.json` | `P/agent_endpoints/a2a_endpoints.py` |  | 未开始 |
| POST | `[/v1]/a2a/{agent_id}/message/send` | `P/agent_endpoints/a2a_endpoints.py` |  | 未开始 |
| GET | `/v1/agents` | `P/agent_endpoints/endpoints.py` |  | 未开始 |
| POST | `/v1/agents` | `P/agent_endpoints/endpoints.py` |  | 未开始 |
| GET | `/v1/agents/identity/providers` | `P/agent_endpoints/endpoints.py` |  | 未开始 |
| POST | `/v1/agents/make_public` | `P/agent_endpoints/endpoints.py` |  | 未开始 |
| DELETE | `/v1/agents/{agent_id}` | `P/agent_endpoints/endpoints.py` |  | 未开始 |
| GET | `/v1/agents/{agent_id}` | `P/agent_endpoints/endpoints.py` |  | 未开始 |
| PATCH | `/v1/agents/{agent_id}` | `P/agent_endpoints/endpoints.py` |  | 未开始 |
| PUT | `/v1/agents/{agent_id}` | `P/agent_endpoints/endpoints.py` |  | 未开始 |
| GET | `/v1/agents/{agent_id}/identity` | `P/agent_endpoints/endpoints.py` |  | 未开始 |
| POST | `/v1/agents/{agent_id}/kill_switch` | `P/agent_endpoints/endpoints.py` |  | 未开始 |
| POST | `/v1/agents/{agent_id}/make_public` | `P/agent_endpoints/endpoints.py` |  | 未开始 |

#### Agent traces（OTLP 接收与查询）（9 条，Rust 归属：app::platform::traces）

| 方法 | 旧路径 | 来源 | 企业 | 状态 |
|---|---|---|---|---|
| POST | `/v1/logs` | `P/tracing_endpoints.py` |  | 未开始 |
| GET | `/v1/traces` | `P/tracing_endpoints.py` |  | 未开始 |
| POST | `/v1/traces` | `P/tracing_endpoints.py` |  | 未开始 |
| GET | `/v1/traces/agents` | `P/tracing_endpoints.py` |  | 未开始 |
| POST | `/v1/traces/query` | `P/tracing_endpoints.py` |  | 未开始 |
| GET | `/v1/traces/query/help` | `P/tracing_endpoints.py` |  | 未开始 |
| GET | `/v1/traces/{trace_id}` | `P/tracing_endpoints.py` |  | 未开始 |
| GET | `/v1/traces/{trace_id}/spans/{span_id}` | `P/tracing_endpoints.py` |  | 未开始 |
| GET | `/v1/traces/{trace_id}/spans/{span_id}/error` | `P/tracing_endpoints.py` |  | 未开始 |

#### Workflows（8 条，Rust 归属：app::platform::workflows）

| 方法 | 旧路径 | 来源 | 企业 | 状态 |
|---|---|---|---|---|
| GET | `/v1/workflows/runs` | `P/management_endpoints/workflow_management_endpoints.py` |  | 未开始 |
| POST | `/v1/workflows/runs` | `P/management_endpoints/workflow_management_endpoints.py` |  | 未开始 |
| GET | `/v1/workflows/runs/{run_id}` | `P/management_endpoints/workflow_management_endpoints.py` |  | 未开始 |
| PATCH | `/v1/workflows/runs/{run_id}` | `P/management_endpoints/workflow_management_endpoints.py` |  | 未开始 |
| GET | `/v1/workflows/runs/{run_id}/events` | `P/management_endpoints/workflow_management_endpoints.py` |  | 未开始 |
| POST | `/v1/workflows/runs/{run_id}/events` | `P/management_endpoints/workflow_management_endpoints.py` |  | 未开始 |
| GET | `/v1/workflows/runs/{run_id}/messages` | `P/management_endpoints/workflow_management_endpoints.py` |  | 未开始 |
| POST | `/v1/workflows/runs/{run_id}/messages` | `P/management_endpoints/workflow_management_endpoints.py` |  | 未开始 |

#### Memory（5 条，Rust 归属：app::platform::memory）

| 方法 | 旧路径 | 来源 | 企业 | 状态 |
|---|---|---|---|---|
| GET | `/v1/memory` | `P/memory/memory_endpoints.py` |  | 未开始 |
| POST | `/v1/memory` | `P/memory/memory_endpoints.py` |  | 未开始 |
| DELETE | `/v1/memory/{key:path}` | `P/memory/memory_endpoints.py` |  | 未开始 |
| GET | `/v1/memory/{key:path}` | `P/memory/memory_endpoints.py` |  | 未开始 |
| PUT | `/v1/memory/{key:path}` | `P/memory/memory_endpoints.py` |  | 未开始 |

#### Decisions（decisions / systemone / extraction）（3 条，Rust 归属：app::platform::decisions）

| 方法 | 旧路径 | 来源 | 企业 | 状态 |
|---|---|---|---|---|
| POST | `[/v1]/decisions` | `P/decisions_endpoints/endpoints.py` |  | 未开始 |
| POST | `[/v1]/extraction` | `P/decisions_endpoints/endpoints.py` |  | 未开始 |
| POST | `[/v1]/systemone` | `P/decisions_endpoints/endpoints.py` |  | 未开始 |

#### Guardrails（24 条，Rust 归属：app::guardrails）

| 方法 | 旧路径 | 来源 | 企业 | 状态 |
|---|---|---|---|---|
| POST | `/apply_guardrail` | `P/guardrails/guardrail_endpoints.py` |  | 未开始 |
| POST | `/guardrails` | `P/guardrails/guardrail_endpoints.py` |  | 未开始 |
| POST | `/guardrails/apply_guardrail` | `P/guardrails/guardrail_endpoints.py` |  | 未开始 |
| GET | `/guardrails/list` | `P/guardrails/guardrail_endpoints.py` |  | 未开始 |
| POST | `/guardrails/register` | `P/guardrails/guardrail_endpoints.py` |  | 未开始 |
| GET | `/guardrails/submissions` | `P/guardrails/guardrail_endpoints.py` |  | 未开始 |
| GET | `/guardrails/submissions/{guardrail_id}` | `P/guardrails/guardrail_endpoints.py` |  | 未开始 |
| POST | `/guardrails/submissions/{guardrail_id}/approve` | `P/guardrails/guardrail_endpoints.py` |  | 未开始 |
| POST | `/guardrails/submissions/{guardrail_id}/reject` | `P/guardrails/guardrail_endpoints.py` |  | 未开始 |
| POST | `/guardrails/test_custom_code` | `P/guardrails/guardrail_endpoints.py` |  | 未开始 |
| GET | `/guardrails/ui/add_guardrail_settings` | `P/guardrails/guardrail_endpoints.py` |  | 未开始 |
| GET | `/guardrails/ui/category_yaml/{category_name}` | `P/guardrails/guardrail_endpoints.py` |  | 未开始 |
| GET | `/guardrails/ui/major_airlines` | `P/guardrails/guardrail_endpoints.py` |  | 未开始 |
| GET | `/guardrails/ui/provider_specific_params` | `P/guardrails/guardrail_endpoints.py` |  | 未开始 |
| GET | `/guardrails/usage/detail/{guardrail_id}` | `P/guardrails/usage_endpoints.py` |  | 未开始 |
| GET | `/guardrails/usage/logs` | `P/guardrails/usage_endpoints.py` |  | 未开始 |
| GET | `/guardrails/usage/overview` | `P/guardrails/usage_endpoints.py` |  | 未开始 |
| POST | `/guardrails/validate_blocked_words_file` | `P/guardrails/guardrail_endpoints.py` |  | 未开始 |
| DELETE | `/guardrails/{guardrail_id}` | `P/guardrails/guardrail_endpoints.py` |  | 未开始 |
| GET | `/guardrails/{guardrail_id}` | `P/guardrails/guardrail_endpoints.py` |  | 未开始 |
| PATCH | `/guardrails/{guardrail_id}` | `P/guardrails/guardrail_endpoints.py` |  | 未开始 |
| PUT | `/guardrails/{guardrail_id}` | `P/guardrails/guardrail_endpoints.py` |  | 未开始 |
| GET | `/guardrails/{guardrail_id}/info` | `P/guardrails/guardrail_endpoints.py` |  | 未开始 |
| GET | `/v2/guardrails/list` | `P/guardrails/guardrail_endpoints.py` |  | 未开始 |

#### Policies（29 条，Rust 归属：app::policy）

| 方法 | 旧路径 | 来源 | 企业 | 状态 |
|---|---|---|---|---|
| POST | `/policies` | `P/policy_engine/policy_endpoints.py` |  | 未开始 |
| POST | `/policies/attachments` | `P/policy_engine/policy_endpoints.py` |  | 未开始 |
| POST | `/policies/attachments/estimate-impact` | `P/policy_engine/policy_resolve_endpoints.py` |  | 未开始 |
| GET | `/policies/attachments/list` | `P/policy_engine/policy_endpoints.py` |  | 未开始 |
| DELETE | `/policies/attachments/{attachment_id}` | `P/policy_engine/policy_endpoints.py` |  | 未开始 |
| GET | `/policies/attachments/{attachment_id}` | `P/policy_engine/policy_endpoints.py` |  | 未开始 |
| GET | `/policies/compare` | `P/policy_engine/policy_endpoints.py` |  | 未开始 |
| GET | `/policies/list` | `P/policy_engine/policy_endpoints.py` |  | 未开始 |
| DELETE | `/policies/name/{policy_name}/all-versions` | `P/policy_engine/policy_endpoints.py` |  | 未开始 |
| GET | `/policies/name/{policy_name}/versions` | `P/policy_engine/policy_endpoints.py` |  | 未开始 |
| POST | `/policies/name/{policy_name}/versions` | `P/policy_engine/policy_endpoints.py` |  | 未开始 |
| POST | `/policies/resolve` | `P/policy_engine/policy_resolve_endpoints.py` |  | 未开始 |
| POST | `/policies/test-pipeline` | `P/policy_engine/policy_endpoints.py` |  | 未开始 |
| GET | `/policies/usage/overview` | `P/guardrails/usage_endpoints.py` |  | 未开始 |
| DELETE | `/policies/{policy_id}` | `P/policy_engine/policy_endpoints.py` |  | 未开始 |
| GET | `/policies/{policy_id}` | `P/policy_engine/policy_endpoints.py` |  | 未开始 |
| PUT | `/policies/{policy_id}` | `P/policy_engine/policy_endpoints.py` |  | 未开始 |
| GET | `/policies/{policy_id}/resolved-guardrails` | `P/policy_engine/policy_endpoints.py` |  | 未开始 |
| PUT | `/policies/{policy_id}/status` | `P/policy_engine/policy_endpoints.py` |  | 未开始 |
| GET | `/policy/info/{policy_name}` | `P/management_endpoints/policy_endpoints/endpoints.py` |  | 未开始 |
| GET | `/policy/list` | `P/management_endpoints/policy_endpoints/endpoints.py` |  | 未开始 |
| GET | `/policy/templates` | `P/management_endpoints/policy_endpoints/endpoints.py` |  | 未开始 |
| POST | `/policy/templates/enrich` | `P/management_endpoints/policy_endpoints/endpoints.py` |  | 未开始 |
| POST | `/policy/templates/enrich/stream` | `P/management_endpoints/policy_endpoints/endpoints.py` |  | 未开始 |
| POST | `/policy/templates/suggest` | `P/management_endpoints/policy_endpoints/endpoints.py` |  | 未开始 |
| POST | `/policy/templates/test` | `P/management_endpoints/policy_endpoints/endpoints.py` |  | 未开始 |
| POST | `/policy/test` | `P/management_endpoints/policy_endpoints/endpoints.py` |  | 未开始 |
| POST | `/policy/validate` | `P/management_endpoints/policy_endpoints/endpoints.py` |  | 未开始 |
| POST | `/utils/test_policies_and_guardrails` | `P/management_endpoints/policy_endpoints/endpoints.py` |  | 未开始 |

#### Prompts（10 条，Rust 归属：app::prompts）

| 方法 | 旧路径 | 来源 | 企业 | 状态 |
|---|---|---|---|---|
| POST | `/prompts` | `P/prompts/prompt_endpoints.py` |  | 未开始 |
| GET | `/prompts/list` | `P/prompts/prompt_endpoints.py` |  | 未开始 |
| POST | `/prompts/test` | `P/prompts/prompt_endpoints.py` |  | 未开始 |
| DELETE | `/prompts/{prompt_id}` | `P/prompts/prompt_endpoints.py` |  | 未开始 |
| GET | `/prompts/{prompt_id}` | `P/prompts/prompt_endpoints.py` |  | 未开始 |
| PATCH | `/prompts/{prompt_id}` | `P/prompts/prompt_endpoints.py` |  | 未开始 |
| PUT | `/prompts/{prompt_id}` | `P/prompts/prompt_endpoints.py` |  | 未开始 |
| GET | `/prompts/{prompt_id}/info` | `P/prompts/prompt_endpoints.py` |  | 未开始 |
| GET | `/prompts/{prompt_id}/versions` | `P/prompts/prompt_endpoints.py` |  | 未开始 |
| POST | `/utils/dotprompt_json_converter` | `P/prompts/prompt_endpoints.py` |  | 未开始 |

#### Tool 管理与策略（8 条，Rust 归属：app::admin::tools）

| 方法 | 旧路径 | 来源 | 企业 | 状态 |
|---|---|---|---|---|
| GET | `/v1/tool/list` | `P/management_endpoints/tool_management_endpoints.py` |  | 未开始 |
| POST | `/v1/tool/policy` | `P/management_endpoints/tool_management_endpoints.py` |  | 未开始 |
| GET | `/v1/tool/policy/options` | `P/management_endpoints/tool_management_endpoints.py` |  | 未开始 |
| GET | `/v1/tool/spend` | `P/management_endpoints/tool_management_endpoints.py` |  | 未开始 |
| GET | `/v1/tool/{tool_name:path}` | `P/management_endpoints/tool_management_endpoints.py` |  | 未开始 |
| GET | `/v1/tool/{tool_name:path}/detail` | `P/management_endpoints/tool_management_endpoints.py` |  | 未开始 |
| GET | `/v1/tool/{tool_name:path}/logs` | `P/management_endpoints/tool_management_endpoints.py` |  | 未开始 |
| DELETE | `/v1/tool/{tool_name:path}/overrides` | `P/management_endpoints/tool_management_endpoints.py` |  | 未开始 |

#### SSO / SCIM / 登录 / 会话 / JWT 映射（50 条，Rust 归属：app::identity）

**状态（实现期回写，P6 Task 28 至 31）**：50 行中 47 行已验收。31 行由 Task 28 的公共路由承接，16 行由 Task 29 的管理面承接（`/jwt/key/mapping/*` 5、`allowed_ip` 3、`sso_settings` 2、`/user/password/change`、`/sso/readiness`、`/sso/debug/*` 2、`/scim/v2/placeholders*` 2，其中诊断 3 行由 Task 31 补齐），全部由 Task 31 接入 server，进程内装配由 `server::p6_wiring` 验收，HTTP 行为由 `tests/test_suite/suite/http_identity/*` 验收。`/sso/cli/*` 3 行属 P7（D29），保持"未开始"。涉及 OIDC 或 SAML 真实 IdP 的行（`/sso/callback`、`/sso/key/generate`、`/sso/saml/*`、`/sso/debug/*`）另记 Keycloak live 用例按 E-LIVE-1 登记欠账：本地夹具与纯 Rust 测试 IdP 已覆盖，真实 IdP 的端到端在用户环境到位后补跑，A.3.7 对应行因此保持"实现中"。

| 方法 | 旧路径 | 来源 | 企业 | 状态 |
|---|---|---|---|---|
| POST | `/add/allowed_ip` | `P/ui_crud_endpoints/proxy_setting_endpoints.py` |  | 已验收（P6，Task 29 管理面，Task 31 接入 server；新路径 `PATCH /admin/v1/platform-settings/auth` 的 `ip_allowlist`） |
| POST | `/delete/allowed_ip` | `P/ui_crud_endpoints/proxy_setting_endpoints.py` |  | 已验收（P6，Task 29 管理面，Task 31 接入 server；新路径 `PATCH /admin/v1/platform-settings/auth` 的 `ip_allowlist`） |
| GET | `/fallback/login` | `P/proxy_server.py` |  | 已验收（P6，Task 28 路由与用例，Task 31 接入 server；新路径 `POST /auth/v1/local/login`） |
| GET | `/get/allowed_ips` | `P/ui_crud_endpoints/proxy_setting_endpoints.py` |  | 已验收（P6，Task 29 管理面，Task 31 接入 server；新路径 `GET /admin/v1/platform-settings/auth`） |
| GET | `/get/sso_settings` | `P/ui_crud_endpoints/proxy_setting_endpoints.py` |  | 已验收（P6，Task 29 管理面，Task 31 接入 server；新路径 `GET /admin/v1/platform-settings/auth`（非 IdP 部分）） |
| POST | `/jwt/key/mapping/delete` | `P/management_endpoints/jwt_key_mapping_endpoints.py` |  | 已验收（P6，Task 29 管理面，Task 31 接入 server；新路径 `DELETE /admin/v1/jwt-key-mappings/{id}`） |
| GET | `/jwt/key/mapping/info` | `P/management_endpoints/jwt_key_mapping_endpoints.py` |  | 已验收（P6，Task 29 管理面，Task 31 接入 server；新路径 `GET /admin/v1/jwt-key-mappings/{id}`） |
| GET | `/jwt/key/mapping/list` | `P/management_endpoints/jwt_key_mapping_endpoints.py` |  | 已验收（P6，Task 29 管理面，Task 31 接入 server；新路径 `GET /admin/v1/jwt-key-mappings`） |
| POST | `/jwt/key/mapping/new` | `P/management_endpoints/jwt_key_mapping_endpoints.py` |  | 已验收（P6，Task 29 管理面，Task 31 接入 server；新路径 `POST /admin/v1/jwt-key-mappings`） |
| POST | `/jwt/key/mapping/update` | `P/management_endpoints/jwt_key_mapping_endpoints.py` |  | 已验收（P6，Task 29 管理面，Task 31 接入 server；新路径 `PATCH /admin/v1/jwt-key-mappings/{id}`） |
| POST | `/login` | `P/proxy_server.py` | ENT | 已验收（P6，Task 28 路由与用例，Task 31 接入 server；新路径 `POST /auth/v1/local/login`） |
| GET | `/scim/v2` | `P/management_endpoints/scim/scim_v2.py` | ENT | 已验收（P6，Task 28 路由与用例，Task 31 接入 server；新路径 `/scim/v2/*`） |
| GET | `/scim/v2/` | `P/management_endpoints/scim/scim_v2.py` | ENT | 已验收（P6，Task 28 路由与用例，Task 31 接入 server；新路径 `/scim/v2/*`） |
| GET | `/scim/v2/Groups` | `P/management_endpoints/scim/scim_v2.py` | ENT | 已验收（P6，Task 28 路由与用例，Task 31 接入 server；新路径 `/scim/v2/*`） |
| POST | `/scim/v2/Groups` | `P/management_endpoints/scim/scim_v2.py` | ENT | 已验收（P6，Task 28 路由与用例，Task 31 接入 server；新路径 `/scim/v2/*`） |
| DELETE | `/scim/v2/Groups/{group_id}` | `P/management_endpoints/scim/scim_v2.py` | ENT | 已验收（P6，Task 28 路由与用例，Task 31 接入 server；新路径 `/scim/v2/*`） |
| GET | `/scim/v2/Groups/{group_id}` | `P/management_endpoints/scim/scim_v2.py` | ENT | 已验收（P6，Task 28 路由与用例，Task 31 接入 server；新路径 `/scim/v2/*`） |
| PATCH | `/scim/v2/Groups/{group_id}` | `P/management_endpoints/scim/scim_v2.py` | ENT | 已验收（P6，Task 28 路由与用例，Task 31 接入 server；新路径 `/scim/v2/*`） |
| PUT | `/scim/v2/Groups/{group_id}` | `P/management_endpoints/scim/scim_v2.py` | ENT | 已验收（P6，Task 28 路由与用例，Task 31 接入 server；新路径 `/scim/v2/*`） |
| GET | `/scim/v2/ResourceTypes` | `P/management_endpoints/scim/scim_v2.py` | ENT | 已验收（P6，Task 28 路由与用例，Task 31 接入 server；新路径 `/scim/v2/*`） |
| GET | `/scim/v2/ResourceTypes/{resource_type_id}` | `P/management_endpoints/scim/scim_v2.py` | ENT | 已验收（P6，Task 28 路由与用例，Task 31 接入 server；新路径 `/scim/v2/*`） |
| GET | `/scim/v2/Schemas` | `P/management_endpoints/scim/scim_v2.py` | ENT | 已验收（P6，Task 28 路由与用例，Task 31 接入 server；新路径 `/scim/v2/*`） |
| GET | `/scim/v2/Schemas/{schema_id:path}` | `P/management_endpoints/scim/scim_v2.py` | ENT | 已验收（P6，Task 28 路由与用例，Task 31 接入 server；新路径 `/scim/v2/*`） |
| GET | `/scim/v2/ServiceProviderConfig` | `P/management_endpoints/scim/scim_v2.py` | ENT | 已验收（P6，Task 28 路由与用例，Task 31 接入 server；新路径 `/scim/v2/*`） |
| GET | `/scim/v2/Users` | `P/management_endpoints/scim/scim_v2.py` | ENT | 已验收（P6，Task 28 路由与用例，Task 31 接入 server；新路径 `/scim/v2/*`） |
| POST | `/scim/v2/Users` | `P/management_endpoints/scim/scim_v2.py` | ENT | 已验收（P6，Task 28 路由与用例，Task 31 接入 server；新路径 `/scim/v2/*`） |
| DELETE | `/scim/v2/Users/{user_id}` | `P/management_endpoints/scim/scim_v2.py` | ENT | 已验收（P6，Task 28 路由与用例，Task 31 接入 server；新路径 `/scim/v2/*`） |
| GET | `/scim/v2/Users/{user_id}` | `P/management_endpoints/scim/scim_v2.py` | ENT | 已验收（P6，Task 28 路由与用例，Task 31 接入 server；新路径 `/scim/v2/*`） |
| PATCH | `/scim/v2/Users/{user_id}` | `P/management_endpoints/scim/scim_v2.py` | ENT | 已验收（P6，Task 28 路由与用例，Task 31 接入 server；新路径 `/scim/v2/*`） |
| PUT | `/scim/v2/Users/{user_id}` | `P/management_endpoints/scim/scim_v2.py` | ENT | 已验收（P6，Task 28 路由与用例，Task 31 接入 server；新路径 `/scim/v2/*`） |
| GET | `/scim/v2/placeholders` | `P/management_endpoints/scim/scim_v2.py` | ENT | 已验收（P6，Task 29 管理面，Task 31 接入 server；新路径 `GET /admin/v1/user-identities`） |
| POST | `/scim/v2/placeholders/{user_id}/merge` | `P/management_endpoints/scim/scim_v2.py` | ENT | 已验收（P6，Task 29 管理面，Task 31 接入 server；新路径 `POST /admin/v1/user-identities/merge`） |
| POST | `/session/logout` | `P/management_endpoints/session_endpoints.py` |  | 已验收（P6，Task 28 路由与用例，Task 31 接入 server；新路径 `POST /auth/v1/logout`） |
| GET | `/sso/callback` | `P/management_endpoints/ui_sso.py` |  | 已验收（P6，Task 28 路由与用例，Task 31 接入 server；新路径 `GET /auth/v1/oidc/callback`；Keycloak live 用例按 E-LIVE-1 登记欠账） |
| POST | `/sso/cli/complete/{login_id}` | `P/management_endpoints/ui_sso.py` |  | 未开始（P7，D29） |
| GET | `/sso/cli/poll/{key_id}` | `P/management_endpoints/ui_sso.py` |  | 未开始（P7，D29） |
| POST | `/sso/cli/start` | `P/management_endpoints/ui_sso.py` |  | 未开始（P7，D29） |
| GET | `/sso/debug/callback` | `P/management_endpoints/ui_sso.py` |  | 已验收（P6，Task 29 管理面，Task 31 接入 server；新路径 `GET /auth/v1/oidc/debug/callback`；Keycloak live 用例按 E-LIVE-1 登记欠账） |
| GET | `/sso/debug/login` | `P/management_endpoints/ui_sso.py` | ENT | 已验收（P6，Task 29 管理面，Task 31 接入 server；新路径 `GET /admin/v1/identity-providers/{id}/debug-login`；Keycloak live 用例按 E-LIVE-1 登记欠账） |
| GET | `/sso/get/ui_settings` | `P/management_endpoints/ui_sso.py` |  | 已验收（P6，Task 28 路由与用例，Task 31 接入 server；新路径 `GET /auth/v1/providers`） |
| GET | `/sso/key/generate` | `P/management_endpoints/ui_sso.py` |  | 已验收（P6，Task 28 路由与用例，Task 31 接入 server；新路径 `GET /auth/v1/oidc/{provider_id}/login`；Keycloak live 用例按 E-LIVE-1 登记欠账） |
| GET | `/sso/readiness` | `P/management_endpoints/ui_sso.py` |  | 已验收（P6，Task 29 管理面，Task 31 接入 server；新路径 `POST /admin/v1/identity-providers/{id}/test`） |
| POST | `/sso/saml/callback` | `P/management_endpoints/ui_sso.py` |  | 已验收（P6，Task 28 路由与用例，Task 31 接入 server；新路径 `POST /auth/v1/saml/{provider_id}/acs`；Keycloak live 用例按 E-LIVE-1 登记欠账） |
| GET | `/sso/saml/login` | `P/management_endpoints/ui_sso.py` |  | 已验收（P6，Task 28 路由与用例，Task 31 接入 server；新路径 `GET /auth/v1/saml/{provider_id}/login`；Keycloak live 用例按 E-LIVE-1 登记欠账） |
| GET | `/sso/saml/metadata` | `P/management_endpoints/ui_sso.py` |  | 已验收（P6，Task 28 路由与用例，Task 31 接入 server；新路径 `GET /auth/v1/saml/{provider_id}/metadata`；Keycloak live 用例按 E-LIVE-1 登记欠账） |
| PATCH | `/update/sso_settings` | `P/ui_crud_endpoints/proxy_setting_endpoints.py` |  | 已验收（P6，Task 29 管理面，Task 31 接入 server；新路径 `PATCH /admin/v1/platform-settings/auth`（非 IdP 部分）） |
| POST | `/user/password/change` | `P/management_endpoints/password_endpoints.py` |  | 已验收（P6，Task 29 管理面，Task 31 接入 server；新路径 `POST /admin/v1/me/password`） |
| POST | `/v2/login` | `P/proxy_server.py` | ENT | 已验收（P6，Task 28 路由与用例，Task 31 接入 server；新路径 `POST /auth/v1/local/login`） |
| POST | `/v3/login` | `P/proxy_server.py` | ENT | 已验收（P6，Task 28 路由与用例，Task 31 接入 server；新路径 `POST /auth/v1/local/login`） |
| POST | `/v3/login/exchange` | `P/proxy_server.py` |  | 已验收（P6，Task 28 路由与用例，Task 31 接入 server；新路径 `POST /auth/v1/local/exchange`） |

#### Onboarding / 邀请（6 条，Rust 归属：app::identity::onboarding）

**状态（实现期回写，P6 Task 28 至 31）**：`get_token` 与 `claim_token` 2 行（Task 28）与 `/invitation/delete`、`/invitation/info`、`/invitation/update` 3 行（Task 29 的 `invitations` 资源）已验收，Task 31 接入 server。`/invitation/new` 保持"实现中"：创建路由在 P8 邮件通道就绪前不暴露（§8.23.23），P8 改 `Mounted` 后验收。

| 方法 | 旧路径 | 来源 | 企业 | 状态 |
|---|---|---|---|---|
| POST | `/invitation/delete` | `P/proxy_server.py` |  | 已验收（P6，Task 29 管理面，Task 31 接入 server；新路径 `DELETE /admin/v1/invitations/{id}`） |
| GET | `/invitation/info` | `P/proxy_server.py` |  | 已验收（P6，Task 29 管理面，Task 31 接入 server；新路径 `GET /admin/v1/invitations`） |
| POST | `/invitation/new` | `P/proxy_server.py` |  | 实现中（P6 用例与路由已落地，生产装配不暴露创建路由 `POST /admin/v1/invitations`（405，`InvitationCreation::Withheld`），P8 邮件通道就绪后改 `Mounted` 并验收，邀请创建的每 actor 限流同在 P8） |
| POST | `/invitation/update` | `P/proxy_server.py` |  | 已验收（P6，Task 29 管理面，Task 31 接入 server；新路径 `PATCH /admin/v1/invitations/{id}`） |
| POST | `/onboarding/claim_token` | `P/proxy_server.py` |  | 已验收（P6，Task 28 路由与用例，Task 31 接入 server；同路径，字段名对等） |
| GET | `/onboarding/get_token` | `P/proxy_server.py` | ENT | 已验收（P6，Task 28 路由与用例，Task 31 接入 server；同路径，字段名对等） |

#### Keys（16 条，Rust 归属：app::admin::keys）

| 方法 | 旧路径 | 来源 | 企业 | 状态 |
|---|---|---|---|---|
| GET | `/key/aliases` | `P/management_endpoints/key_management_endpoints.py` |  | 未开始 |
| POST | `/key/block` | `P/management_endpoints/key_management_endpoints.py` |  | 未开始 |
| POST | `/key/bulk_update` | `P/management_endpoints/key_management_endpoints.py` |  | 未开始 |
| POST | `/key/delete` | `P/management_endpoints/key_management_endpoints.py` |  | 未开始 |
| POST | `/key/generate` | `P/management_endpoints/key_management_endpoints.py` |  | 未开始 |
| POST | `/key/health` | `P/management_endpoints/key_management_endpoints.py` |  | 未开始 |
| GET | `/key/info` | `P/management_endpoints/key_management_endpoints.py` |  | 未开始 |
| GET | `/key/list` | `P/management_endpoints/key_management_endpoints.py` |  | 未开始 |
| POST | `/key/regenerate` | `P/management_endpoints/key_management_endpoints.py` | ENT | 未开始 |
| POST | `/key/service-account/generate` | `P/management_endpoints/key_management_endpoints.py` |  | 未开始 |
| POST | `/key/unblock` | `P/management_endpoints/key_management_endpoints.py` |  | 未开始 |
| POST | `/key/update` | `P/management_endpoints/key_management_endpoints.py` | ENT | 未开始 |
| POST | `/key/{key:path}/regenerate` | `P/management_endpoints/key_management_endpoints.py` | ENT | 未开始 |
| POST | `/key/{key:path}/reset_spend` | `P/management_endpoints/key_management_endpoints.py` |  | 未开始 |
| POST | `/team/key/bulk_update` | `P/management_endpoints/key_management_endpoints.py` |  | 未开始 |
| POST | `/v2/key/info` | `P/management_endpoints/key_management_endpoints.py` |  | 未开始 |

#### Users / Teams / Orgs / Customers / Projects（68 条，Rust 归属：app::admin::tenancy）

| 方法 | 旧路径 | 来源 | 企业 | 状态 |
|---|---|---|---|---|
| POST | `/customer/block` | `P/management_endpoints/customer_endpoints.py` |  | 未开始 |
| POST | `/customer/delete` | `P/management_endpoints/customer_endpoints.py` |  | 未开始 |
| GET | `/customer/info` | `P/management_endpoints/customer_endpoints.py` |  | 未开始 |
| GET | `/customer/list` | `P/management_endpoints/customer_endpoints.py` |  | 未开始 |
| POST | `/customer/new` | `P/management_endpoints/customer_endpoints.py` |  | 未开始 |
| POST | `/customer/unblock` | `P/management_endpoints/customer_endpoints.py` |  | 未开始 |
| POST | `/customer/update` | `P/management_endpoints/customer_endpoints.py` |  | 未开始 |
| POST | `/end_user/block` | `P/management_endpoints/customer_endpoints.py` |  | 未开始 |
| POST | `/end_user/delete` | `P/management_endpoints/customer_endpoints.py` |  | 未开始 |
| GET | `/end_user/info` | `P/management_endpoints/customer_endpoints.py` |  | 未开始 |
| GET | `/end_user/list` | `P/management_endpoints/customer_endpoints.py` |  | 未开始 |
| POST | `/end_user/new` | `P/management_endpoints/customer_endpoints.py` |  | 未开始 |
| POST | `/end_user/unblock` | `P/management_endpoints/customer_endpoints.py` |  | 未开始 |
| POST | `/end_user/update` | `P/management_endpoints/customer_endpoints.py` |  | 未开始 |
| POST | `/management/v1/teams/{team_id}/members/bulk_delete` | `P/management_endpoints/management_v1/teams.py` |  | 未开始 |
| POST | `/management/v1/teams/{team_id}/members/bulk_update` | `P/management_endpoints/management_v1/teams.py` |  | 未开始 |
| POST | `/management/v1/users/bulk` | `P/management_endpoints/management_v1/users.py` | ENT | 未开始 |
| POST | `/management/v1/users/bulk_delete` | `P/management_endpoints/management_v1/users.py` |  | 未开始 |
| GET | `/management/v1/users/me` | `P/management/users/endpoints.py` |  | 未开始 |
| DELETE | `/organization/delete` | `P/management_endpoints/organization_endpoints.py` | ENT | 未开始 |
| GET | `/organization/info` | `P/management_endpoints/organization_endpoints.py` | ENT | 未开始 |
| POST | `/organization/info` | `P/management_endpoints/organization_endpoints.py` | ENT | 未开始 |
| GET | `/organization/list` | `P/management_endpoints/organization_endpoints.py` | ENT | 未开始 |
| POST | `/organization/member_add` | `P/management_endpoints/organization_endpoints.py` | ENT | 未开始 |
| DELETE | `/organization/member_delete` | `P/management_endpoints/organization_endpoints.py` | ENT | 未开始 |
| PATCH | `/organization/member_update` | `P/management_endpoints/organization_endpoints.py` | ENT | 未开始 |
| POST | `/organization/new` | `P/management_endpoints/organization_endpoints.py` | ENT | 未开始 |
| PATCH | `/organization/update` | `P/management_endpoints/organization_endpoints.py` | ENT | 未开始 |
| DELETE | `/project/delete` | `E/proxy/management_endpoints/project_endpoints.py` | ENT | 未开始 |
| GET | `/project/info` | `E/proxy/management_endpoints/project_endpoints.py` | ENT | 未开始 |
| GET | `/project/list` | `E/proxy/management_endpoints/project_endpoints.py` | ENT | 未开始 |
| POST | `/project/new` | `E/proxy/management_endpoints/project_endpoints.py` | ENT | 未开始 |
| POST | `/project/update` | `E/proxy/management_endpoints/project_endpoints.py` | ENT | 未开始 |
| GET | `/team/available` | `P/management_endpoints/team_endpoints.py` |  | 未开始 |
| POST | `/team/block` | `P/management_endpoints/team_endpoints.py` |  | 未开始 |
| POST | `/team/bulk_member_add` | `P/management_endpoints/team_endpoints.py` |  | 未开始 |
| POST | `/team/delete` | `P/management_endpoints/team_endpoints.py` |  | 未开始 |
| GET | `/team/filter/ui` | `P/management_endpoints/team_endpoints.py` |  | 未开始 |
| GET | `/team/info` | `P/management_endpoints/team_endpoints.py` |  | 未开始 |
| GET | `/team/list` | `P/management_endpoints/team_endpoints.py` |  | 未开始 |
| POST | `/team/member_add` | `P/management_endpoints/team_endpoints.py` | ENT | 未开始 |
| POST | `/team/member_delete` | `P/management_endpoints/team_endpoints.py` |  | 未开始 |
| POST | `/team/member_update` | `P/management_endpoints/team_endpoints.py` | ENT | 未开始 |
| GET | `/team/metadata_schema` | `P/management_endpoints/team_endpoints.py` |  | 未开始 |
| POST | `/team/model/add` | `P/management_endpoints/team_endpoints.py` |  | 未开始 |
| POST | `/team/model/delete` | `P/management_endpoints/team_endpoints.py` |  | 未开始 |
| POST | `/team/new` | `P/management_endpoints/team_endpoints.py` | ENT | 未开始 |
| POST | `/team/permissions_bulk_update` | `P/management_endpoints/team_endpoints.py` |  | 未开始 |
| GET | `/team/permissions_list` | `P/management_endpoints/team_endpoints.py` |  | 未开始 |
| POST | `/team/permissions_update` | `P/management_endpoints/team_endpoints.py` |  | 未开始 |
| POST | `/team/unblock` | `P/management_endpoints/team_endpoints.py` |  | 未开始 |
| POST | `/team/update` | `P/management_endpoints/team_endpoints.py` | ENT | 未开始 |
| PATCH | `/team/{team_id}` | `P/management_endpoints/team_endpoints.py` |  | 未开始 |
| POST | `/team/{team_id}/member/{user_id}/reset_budget` | `P/management_endpoints/team_endpoints.py` |  | 未开始 |
| POST | `/team/{team_id}/member/{user_id}/reset_spend` | `P/management_endpoints/team_endpoints.py` |  | 未开始 |
| GET | `/team/{team_id}/members/me` | `P/management_endpoints/team_endpoints.py` |  | 未开始 |
| GET | `/user/available_roles` | `P/management_endpoints/internal_user_endpoints.py` |  | 未开始 |
| GET | `/user/available_users` | `E/proxy/management_endpoints/internal_user_endpoints.py` | ENT | 未开始 |
| POST | `/user/bulk_update` | `P/management_endpoints/internal_user_endpoints.py` |  | 未开始 |
| POST | `/user/delete` | `P/management_endpoints/internal_user_endpoints.py` |  | 未开始 |
| GET | `/user/filter/ui` | `P/management_endpoints/internal_user_endpoints.py` |  | 未开始 |
| GET | `/user/info` | `P/management_endpoints/internal_user_endpoints.py` |  | 未开始 |
| GET | `/user/list` | `P/management_endpoints/internal_user_endpoints.py` |  | 未开始 |
| POST | `/user/new` | `P/management_endpoints/internal_user_endpoints.py` | ENT | 未开始 |
| POST | `/user/update` | `P/management_endpoints/internal_user_endpoints.py` |  | 未开始 |
| PATCH | `/v2/organization/{organization_id}` | `P/management_endpoints/organization_endpoints.py` | ENT | 未开始 |
| GET | `/v2/team/list` | `P/management_endpoints/team_endpoints.py` |  | 未开始 |
| GET | `/v2/user/info` | `P/management_endpoints/internal_user_endpoints.py` |  | 未开始 |

#### Models / Credentials / Access groups（45 条，Rust 归属：app::admin::models）

| 方法 | 旧路径 | 来源 | 企业 | 状态 |
|---|---|---|---|---|
| GET | `/v1/access_group` | `P/management_endpoints/access_group_endpoints.py` |  | 未开始 |
| POST | `/v1/access_group` | `P/management_endpoints/access_group_endpoints.py` |  | 未开始 |
| GET | `/access_group/list` | `P/management_endpoints/model_access_group_management_endpoints.py` |  | 未开始 |
| POST | `/access_group/new` | `P/management_endpoints/model_access_group_management_endpoints.py` |  | 未开始 |
| DELETE | `/v1/access_group/{access_group_id}` | `P/management_endpoints/access_group_endpoints.py` |  | 未开始 |
| GET | `/v1/access_group/{access_group_id}` | `P/management_endpoints/access_group_endpoints.py` |  | 未开始 |
| PUT | `/v1/access_group/{access_group_id}` | `P/management_endpoints/access_group_endpoints.py` |  | 未开始 |
| DELETE | `/access_group/{access_group}/budget` | `P/management_endpoints/model_access_group_management_endpoints.py` |  | 未开始 |
| GET | `/access_group/{access_group}/budget` | `P/management_endpoints/model_access_group_management_endpoints.py` |  | 未开始 |
| PUT | `/access_group/{access_group}/budget` | `P/management_endpoints/model_access_group_management_endpoints.py` |  | 未开始 |
| DELETE | `/access_group/{access_group}/delete` | `P/management_endpoints/model_access_group_management_endpoints.py` |  | 未开始 |
| GET | `/access_group/{access_group}/info` | `P/management_endpoints/model_access_group_management_endpoints.py` |  | 未开始 |
| PUT | `/access_group/{access_group}/update` | `P/management_endpoints/model_access_group_management_endpoints.py` |  | 未开始 |
| GET | `/credentials` | `P/credential_endpoints/endpoints.py` |  | 未开始 |
| POST | `/credentials` | `P/credential_endpoints/endpoints.py` |  | 未开始 |
| GET | `/credentials/by_model/{model_id}` | `P/credential_endpoints/endpoints.py` |  | 未开始 |
| GET | `/credentials/by_name/{credential_name:path}` | `P/credential_endpoints/endpoints.py` |  | 未开始 |
| POST | `/credentials/migrate-encryption` | `P/management_endpoints/key_management_endpoints.py` |  | 未开始 |
| GET | `/credentials/migrate-encryption/check` | `P/management_endpoints/key_management_endpoints.py` |  | 未开始 |
| GET | `/credentials/user_connections` | `P/credential_endpoints/endpoints.py` |  | 未开始 |
| DELETE | `/credentials/{credential_name:path}` | `P/credential_endpoints/endpoints.py` |  | 未开始 |
| PATCH | `/credentials/{credential_name:path}` | `P/credential_endpoints/endpoints.py` |  | 未开始 |
| GET | `/credentials/{credential_name:path}/jwks` | `P/credential_endpoints/endpoints.py` |  | 未开始 |
| DELETE | `/credentials/{credential_name:path}/user_connection` | `P/credential_endpoints/endpoints.py` |  | 未开始 |
| POST | `/credentials/{credential_name:path}/user_connection/poll` | `P/credential_endpoints/endpoints.py` |  | 未开始 |
| POST | `/credentials/{credential_name:path}/user_connection/start` | `P/credential_endpoints/endpoints.py` |  | 未开始 |
| POST | `/model/block` | `P/management_endpoints/model_management_endpoints.py` |  | 未开始 |
| POST | `/model/delete` | `P/management_endpoints/model_management_endpoints.py` | ENT | 未开始 |
| GET | `[/v1]/model/info` | `P/proxy_server.py` |  | 未开始 |
| POST | `/model/new` | `P/management_endpoints/model_management_endpoints.py` | ENT | 未开始 |
| GET | `/model/settings` | `P/proxy_server.py` |  | 未开始 |
| POST | `/model/unblock` | `P/management_endpoints/model_management_endpoints.py` |  | 未开始 |
| POST | `/model/update` | `P/management_endpoints/model_management_endpoints.py` | ENT | 未开始 |
| PATCH | `/model/{model_id}/update` | `P/management_endpoints/model_management_endpoints.py` | ENT | 未开始 |
| GET | `/model_group/info` | `P/proxy_server.py` |  | 未开始 |
| POST | `/model_group/make_public` | `P/management_endpoints/model_management_endpoints.py` |  | 未开始 |
| POST | `/model_hub/update_useful_links` | `P/management_endpoints/model_management_endpoints.py` |  | 未开始 |
| GET | `[/v1]/models` | `P/proxy_server.py` |  | 未开始 |
| GET | `[/v1]/models/{model_id}` | `P/proxy_server.py` |  | 未开始 |
| GET | `/v1/unified_access_group` | `P/management_endpoints/access_group_endpoints.py` |  | 未开始 |
| POST | `/v1/unified_access_group` | `P/management_endpoints/access_group_endpoints.py` |  | 未开始 |
| DELETE | `/v1/unified_access_group/{access_group_id}` | `P/management_endpoints/access_group_endpoints.py` |  | 未开始 |
| GET | `/v1/unified_access_group/{access_group_id}` | `P/management_endpoints/access_group_endpoints.py` |  | 未开始 |
| PUT | `/v1/unified_access_group/{access_group_id}` | `P/management_endpoints/access_group_endpoints.py` |  | 未开始 |
| GET | `/v2/model/info` | `P/proxy_server.py` |  | 未开始 |

#### 模型目录 / cost map 刷新（6 条，Rust 归属：app::admin::catalog）

| 方法 | 旧路径 | 来源 | 企业 | 状态 |
|---|---|---|---|---|
| GET | `/model/cost_map/source` | `P/proxy_server.py` |  | 未开始 |
| GET | `[/v1]/model/deprecations` | `P/proxy_server.py` |  | 未开始 |
| POST | `/reload/model_cost_map` | `P/proxy_server.py` |  | 未开始 |
| DELETE | `/schedule/model_cost_map_reload` | `P/proxy_server.py` |  | 未开始 |
| POST | `/schedule/model_cost_map_reload` | `P/proxy_server.py` |  | 未开始 |
| GET | `/schedule/model_cost_map_reload/status` | `P/proxy_server.py` |  | 未开始 |

#### Anthropic beta headers 配置（4 条，Rust 归属：app::admin::catalog）

| 方法 | 旧路径 | 来源 | 企业 | 状态 |
|---|---|---|---|---|
| POST | `/reload/anthropic_beta_headers` | `P/proxy_server.py` |  | 未开始 |
| DELETE | `/schedule/anthropic_beta_headers_reload` | `P/proxy_server.py` |  | 未开始 |
| POST | `/schedule/anthropic_beta_headers_reload` | `P/proxy_server.py` |  | 未开始 |
| GET | `/schedule/anthropic_beta_headers_reload/status` | `P/proxy_server.py` |  | 未开始 |

#### 智能路由（auto / adaptive / complexity router）（13 条，Rust 归属：app::router::smart）

| 方法 | 旧路径 | 来源 | 企业 | 状态 |
|---|---|---|---|---|
| GET | `/adaptive_router/state` | `P/proxy_server.py` |  | 未开始 |
| POST | `/auto_router/availability` | `P/management_endpoints/auto_router_endpoints.py` | ENT | 未开始 |
| GET | `/auto_router/benchmarks` | `P/management_endpoints/auto_router_endpoints.py` |  | 未开始 |
| GET | `/auto_router/classifier/default_prompt` | `P/management_endpoints/model_management_endpoints.py` |  | 未开始 |
| POST | `/auto_router/classifier/default_prompt` | `P/management_endpoints/model_management_endpoints.py` |  | 未开始 |
| GET | `/auto_router/session` | `P/management_endpoints/auto_router_endpoints.py` |  | 未开始 |
| GET | `/auto_router/shadow_eval` | `P/management_endpoints/auto_router_endpoints.py` |  | 未开始 |
| POST | `/auto_router/shadow_eval/start` | `P/management_endpoints/auto_router_endpoints.py` |  | 未开始 |
| GET | `/auto_router/shadow_eval/{job_id}` | `P/management_endpoints/auto_router_endpoints.py` |  | 未开始 |
| POST | `/auto_router/shadow_eval/{job_id}/stop` | `P/management_endpoints/auto_router_endpoints.py` |  | 未开始 |
| POST | `/auto_router/test_routing` | `P/management_endpoints/auto_router_endpoints.py` |  | 未开始 |
| POST | `/auto_router/validate_complexity_router_config` | `P/management_endpoints/auto_router_endpoints.py` |  | 未开始 |
| GET | `/model/{model_id}/kubernetes_pods` | `P/management_endpoints/model_management_endpoints.py` |  | 未开始 |

#### Router 设置 / Fallback 管理（5 条，Rust 归属：app::admin::routing）

| 方法 | 旧路径 | 来源 | 企业 | 状态 |
|---|---|---|---|---|
| POST | `/fallback` | `P/management_endpoints/fallback_management_endpoints.py` |  | 未开始 |
| DELETE | `/fallback/{model}` | `P/management_endpoints/fallback_management_endpoints.py` |  | 未开始 |
| GET | `/fallback/{model}` | `P/management_endpoints/fallback_management_endpoints.py` |  | 未开始 |
| GET | `/router/fields` | `P/management_endpoints/router_settings_endpoints.py` |  | 未开始 |
| GET | `/router/settings` | `P/management_endpoints/router_settings_endpoints.py` |  | 未开始 |

#### Spend / Analytics / Audit / Logs（96 条，Rust 归属：app::admin::spend / app::admin::audit）

| 方法 | 旧路径 | 来源 | 企业 | 状态 |
|---|---|---|---|---|
| GET | `/agent/daily/activity` | `P/agent_endpoints/endpoints.py` |  | 未开始 |
| GET | `/agent/daily/activity/aggregated` | `P/management_endpoints/daily_activity_routes.py` |  | 未开始 |
| GET | `/agent/daily/activity/aggregated/keys` | `P/management_endpoints/daily_activity_routes.py` |  | 未开始 |
| GET | `/agent/daily/activity/aggregated/model_top_keys` | `P/management_endpoints/daily_activity_routes.py` |  | 未开始 |
| GET | `/agent/daily/activity/aggregated/search` | `P/management_endpoints/daily_activity_routes.py` |  | 未开始 |
| GET | `/agent/daily/activity/export` | `P/management_endpoints/daily_activity_routes.py` |  | 未开始 |
| GET | `/audit` | `E/proxy/audit_logging_endpoints.py` | ENT | 未开始 |
| GET | `/audit/{id}` | `E/proxy/audit_logging_endpoints.py` | ENT | 未开始 |
| GET | `/cost_optimization/prompt_caching/requests` | `P/management_endpoints/prompt_caching_requests.py` |  | 未开始 |
| GET | `/customer/daily/activity` | `P/management_endpoints/customer_endpoints.py` |  | 未开始 |
| GET | `/customer/daily/activity/aggregated` | `P/management_endpoints/daily_activity_routes.py` |  | 未开始 |
| GET | `/customer/daily/activity/aggregated/keys` | `P/management_endpoints/daily_activity_routes.py` |  | 未开始 |
| GET | `/customer/daily/activity/aggregated/model_top_keys` | `P/management_endpoints/daily_activity_routes.py` |  | 未开始 |
| GET | `/customer/daily/activity/aggregated/search` | `P/management_endpoints/daily_activity_routes.py` |  | 未开始 |
| GET | `/customer/daily/activity/export` | `P/management_endpoints/daily_activity_routes.py` |  | 未开始 |
| GET | `/end_user/daily/activity` | `P/management_endpoints/customer_endpoints.py` |  | 未开始 |
| GET | `/end_user/daily/activity/aggregated` | `P/management_endpoints/daily_activity_routes.py` |  | 未开始 |
| GET | `/end_user/daily/activity/aggregated/keys` | `P/management_endpoints/daily_activity_routes.py` |  | 未开始 |
| GET | `/end_user/daily/activity/aggregated/model_top_keys` | `P/management_endpoints/daily_activity_routes.py` |  | 未开始 |
| GET | `/end_user/daily/activity/aggregated/search` | `P/management_endpoints/daily_activity_routes.py` |  | 未开始 |
| GET | `/end_user/daily/activity/export` | `P/management_endpoints/daily_activity_routes.py` |  | 未开始 |
| GET | `/gateway/daily/activity` | `P/management_endpoints/gateway_request_endpoints.py` |  | 未开始 |
| GET | `/gateway/errors/activity` | `P/management_endpoints/request_error_endpoints.py` |  | 未开始 |
| GET | `/global/activity` | `P/spend_tracking/spend_management_endpoints.py` |  | 未开始 |
| GET | `/global/activity/cache_hits` | `P/analytics_endpoints/analytics_endpoints.py` |  | 未开始 |
| GET | `/global/activity/exceptions` | `P/spend_tracking/spend_management_endpoints.py` |  | 未开始 |
| GET | `/global/activity/exceptions/deployment` | `P/spend_tracking/spend_management_endpoints.py` |  | 未开始 |
| GET | `/global/activity/model` | `P/spend_tracking/spend_management_endpoints.py` |  | 未开始 |
| GET | `/global/all_end_users` | `P/spend_tracking/spend_management_endpoints.py` |  | 未开始 |
| GET | `/global/spend` | `P/spend_tracking/spend_management_endpoints.py` |  | 未开始 |
| GET | `/global/spend/all_tag_names` | `P/spend_tracking/spend_management_endpoints.py` |  | 未开始 |
| POST | `/global/spend/end_users` | `P/spend_tracking/spend_management_endpoints.py` |  | 未开始 |
| GET | `/global/spend/keys` | `P/spend_tracking/spend_management_endpoints.py` |  | 未开始 |
| GET | `/global/spend/logs` | `P/spend_tracking/spend_management_endpoints.py` |  | 未开始 |
| GET | `/global/spend/models` | `P/spend_tracking/spend_management_endpoints.py` |  | 未开始 |
| GET | `/global/spend/provider` | `P/spend_tracking/spend_management_endpoints.py` |  | 未开始 |
| POST | `/global/spend/refresh` | `P/spend_tracking/spend_management_endpoints.py` |  | 未开始 |
| GET | `/global/spend/report` | `P/spend_tracking/spend_management_endpoints.py` | ENT | 未开始 |
| POST | `/global/spend/reset` | `P/spend_tracking/spend_management_endpoints.py` |  | 未开始 |
| GET | `/global/spend/tags` | `P/spend_tracking/spend_management_endpoints.py` |  | 未开始 |
| GET | `/global/spend/teams` | `P/spend_tracking/spend_management_endpoints.py` |  | 未开始 |
| GET | `/key/spend/report` | `P/spend_tracking/spend_management_endpoints.py` |  | 未开始 |
| GET | `/management/v1/spend_logs/end_users` | `P/management_endpoints/management_v1/spend_logs.py` |  | 未开始 |
| GET | `/management/v1/spend_logs/users` | `P/management_endpoints/management_v1/spend_logs.py` |  | 未开始 |
| GET | `/model-insights` | `P/management_endpoints/model_insights_endpoints.py` |  | 未开始 |
| GET | `/model-insights/tasks` | `P/management_endpoints/model_insights_endpoints.py` |  | 未开始 |
| GET | `/model/metrics` | `P/proxy_server.py` |  | 未开始 |
| GET | `/model/metrics/exceptions` | `P/proxy_server.py` |  | 未开始 |
| GET | `/model/metrics/slow_responses` | `P/proxy_server.py` |  | 未开始 |
| GET | `/model/streaming_metrics` | `P/proxy_server.py` |  | 未开始 |
| GET | `/organization/daily/activity` | `P/management_endpoints/organization_endpoints.py` | ENT | 未开始 |
| GET | `/organization/daily/activity/aggregated` | `P/management_endpoints/daily_activity_routes.py` |  | 未开始 |
| GET | `/organization/daily/activity/aggregated/keys` | `P/management_endpoints/daily_activity_routes.py` |  | 未开始 |
| GET | `/organization/daily/activity/aggregated/model_top_keys` | `P/management_endpoints/daily_activity_routes.py` |  | 未开始 |
| GET | `/organization/daily/activity/aggregated/search` | `P/management_endpoints/daily_activity_routes.py` |  | 未开始 |
| GET | `/organization/daily/activity/export` | `P/management_endpoints/daily_activity_routes.py` |  | 未开始 |
| GET | `/organization/spend/report` | `P/spend_tracking/spend_management_endpoints.py` |  | 未开始 |
| POST | `/spend/calculate` | `P/spend_tracking/spend_management_endpoints.py` |  | 未开始 |
| GET | `/spend/capture_rate` | `P/spend_tracking/spend_management_endpoints.py` |  | 未开始 |
| GET | `/spend/keys` | `P/spend_tracking/spend_management_endpoints.py` |  | 未开始 |
| GET | `/spend/logs` | `P/spend_tracking/spend_management_endpoints.py` |  | 未开始 |
| GET | `/spend/logs/session/ui` | `P/spend_tracking/spend_management_endpoints.py` |  | 未开始 |
| GET | `/spend/logs/ui` | `P/spend_tracking/spend_management_endpoints.py` |  | 未开始 |
| GET | `/spend/logs/ui/{request_id}` | `P/spend_tracking/spend_management_endpoints.py` |  | 未开始 |
| GET | `/spend/logs/v2` | `P/spend_tracking/spend_management_endpoints.py` |  | 未开始 |
| GET | `/spend/tags` | `P/spend_tracking/spend_management_endpoints.py` |  | 未开始 |
| GET | `/spend/users` | `P/spend_tracking/spend_management_endpoints.py` |  | 未开始 |
| GET | `/tag/daily/activity` | `P/management_endpoints/tag_management_endpoints.py` |  | 未开始 |
| GET | `/tag/daily/activity/aggregated` | `P/management_endpoints/daily_activity_routes.py` |  | 未开始 |
| GET | `/tag/daily/activity/aggregated/keys` | `P/management_endpoints/daily_activity_routes.py` |  | 未开始 |
| GET | `/tag/daily/activity/aggregated/model_top_keys` | `P/management_endpoints/daily_activity_routes.py` |  | 未开始 |
| GET | `/tag/daily/activity/aggregated/search` | `P/management_endpoints/daily_activity_routes.py` |  | 未开始 |
| GET | `/tag/daily/activity/export` | `P/management_endpoints/daily_activity_routes.py` |  | 未开始 |
| GET | `/tag/dau` | `P/management_endpoints/user_agent_analytics_endpoints.py` |  | 未开始 |
| GET | `/tag/distinct` | `P/management_endpoints/user_agent_analytics_endpoints.py` |  | 未开始 |
| GET | `/tag/mau` | `P/management_endpoints/user_agent_analytics_endpoints.py` |  | 未开始 |
| GET | `/tag/summary` | `P/management_endpoints/user_agent_analytics_endpoints.py` |  | 未开始 |
| GET | `/tag/user-agent/per-user-analytics` | `P/management_endpoints/user_agent_analytics_endpoints.py` |  | 未开始 |
| GET | `/tag/wau` | `P/management_endpoints/user_agent_analytics_endpoints.py` |  | 未开始 |
| GET | `/team/daily/activity` | `P/management_endpoints/team_endpoints.py` |  | 未开始 |
| GET | `/team/daily/activity/aggregated` | `P/management_endpoints/daily_activity_routes.py` |  | 未开始 |
| GET | `/team/daily/activity/aggregated/keys` | `P/management_endpoints/daily_activity_routes.py` |  | 未开始 |
| GET | `/team/daily/activity/aggregated/model_top_keys` | `P/management_endpoints/daily_activity_routes.py` |  | 未开始 |
| GET | `/team/daily/activity/aggregated/search` | `P/management_endpoints/daily_activity_routes.py` |  | 未开始 |
| GET | `/team/daily/activity/export` | `P/management_endpoints/daily_activity_routes.py` |  | 未开始 |
| GET | `/team/spend/by_user` | `P/management_endpoints/team_endpoints.py` |  | 未开始 |
| GET | `/team/spend/report` | `P/spend_tracking/spend_management_endpoints.py` |  | 未开始 |
| GET | `/user/daily/activity` | `P/management_endpoints/internal_user_endpoints.py` |  | 未开始 |
| GET | `/user/daily/activity/aggregated` | `P/management_endpoints/daily_activity_routes.py` |  | 未开始 |
| GET | `/user/daily/activity/aggregated/cache_leakage_keys` | `P/management_endpoints/daily_activity_routes.py` |  | 未开始 |
| GET | `/user/daily/activity/aggregated/keys` | `P/management_endpoints/daily_activity_routes.py` |  | 未开始 |
| GET | `/user/daily/activity/aggregated/model_top_keys` | `P/management_endpoints/daily_activity_routes.py` |  | 未开始 |
| GET | `/user/daily/activity/aggregated/search` | `P/management_endpoints/daily_activity_routes.py` |  | 未开始 |
| GET | `/user/daily/activity/aggregated/users` | `P/management_endpoints/daily_activity_routes.py` |  | 未开始 |
| GET | `/user/daily/activity/export` | `P/management_endpoints/daily_activity_routes.py` |  | 未开始 |
| GET | `/user/spend/report` | `P/spend_tracking/spend_management_endpoints.py` |  | 未开始 |

#### Budgets / Tags（13 条，Rust 归属：app::admin::limits）

| 方法 | 旧路径 | 来源 | 企业 | 状态 |
|---|---|---|---|---|
| POST | `/budget/delete` | `P/management_endpoints/budget_management_endpoints.py` |  | 未开始 |
| POST | `/budget/info` | `P/management_endpoints/budget_management_endpoints.py` |  | 未开始 |
| GET | `/budget/list` | `P/management_endpoints/budget_management_endpoints.py` |  | 未开始 |
| POST | `/budget/new` | `P/management_endpoints/budget_management_endpoints.py` |  | 未开始 |
| GET | `/budget/settings` | `P/management_endpoints/budget_management_endpoints.py` |  | 未开始 |
| POST | `/budget/update` | `P/management_endpoints/budget_management_endpoints.py` |  | 未开始 |
| GET | `/management/v1/budgets` | `P/management_endpoints/management_v1/budgets.py` |  | 未开始 |
| GET | `/provider/budgets` | `P/spend_tracking/spend_management_endpoints.py` |  | 未开始 |
| POST | `/tag/delete` | `P/management_endpoints/tag_management_endpoints.py` |  | 未开始 |
| POST | `/tag/info` | `P/management_endpoints/tag_management_endpoints.py` |  | 未开始 |
| GET | `/tag/list` | `P/management_endpoints/tag_management_endpoints.py` |  | 未开始 |
| POST | `/tag/new` | `P/management_endpoints/tag_management_endpoints.py` |  | 未开始 |
| POST | `/tag/update` | `P/management_endpoints/tag_management_endpoints.py` |  | 未开始 |

#### 成本设置与估算（8 条，Rust 归属：app::admin::pricing）

| 方法 | 旧路径 | 来源 | 企业 | 状态 |
|---|---|---|---|---|
| GET | `/config/block_requests_for_models_without_pricing` | `P/management_endpoints/cost_tracking_settings.py` |  | 未开始 |
| PATCH | `/config/block_requests_for_models_without_pricing` | `P/management_endpoints/cost_tracking_settings.py` |  | 未开始 |
| GET | `/config/cost_discount_config` | `P/management_endpoints/cost_tracking_settings.py` |  | 未开始 |
| PATCH | `/config/cost_discount_config` | `P/management_endpoints/cost_tracking_settings.py` |  | 未开始 |
| GET | `/config/cost_margin_config` | `P/management_endpoints/cost_tracking_settings.py` |  | 未开始 |
| PATCH | `/config/cost_margin_config` | `P/management_endpoints/cost_tracking_settings.py` |  | 未开始 |
| POST | `/cost/estimate` | `P/management_endpoints/cost_tracking_settings.py` |  | 未开始 |
| POST | `/cost/predict-cache` | `P/management_endpoints/prompt_cache_prediction.py` |  | 未开始 |

#### FinOps 导出（CloudZero / Vantage）（12 条，Rust 归属：app::integrations::finops）

| 方法 | 旧路径 | 来源 | 企业 | 状态 |
|---|---|---|---|---|
| DELETE | `/cloudzero/delete` | `P/spend_tracking/cloudzero_endpoints.py` |  | 未开始 |
| POST | `/cloudzero/dry-run` | `P/spend_tracking/cloudzero_endpoints.py` |  | 未开始 |
| POST | `/cloudzero/export` | `P/spend_tracking/cloudzero_endpoints.py` |  | 未开始 |
| POST | `/cloudzero/init` | `P/spend_tracking/cloudzero_endpoints.py` |  | 未开始 |
| GET | `/cloudzero/settings` | `P/spend_tracking/cloudzero_endpoints.py` |  | 未开始 |
| PUT | `/cloudzero/settings` | `P/spend_tracking/cloudzero_endpoints.py` |  | 未开始 |
| DELETE | `/vantage/delete` | `P/spend_tracking/vantage_endpoints.py` |  | 未开始 |
| POST | `/vantage/dry-run` | `P/spend_tracking/vantage_endpoints.py` |  | 未开始 |
| POST | `/vantage/export` | `P/spend_tracking/vantage_endpoints.py` |  | 未开始 |
| POST | `/vantage/init` | `P/spend_tracking/vantage_endpoints.py` |  | 未开始 |
| GET | `/vantage/settings` | `P/spend_tracking/vantage_endpoints.py` |  | 未开始 |
| PUT | `/vantage/settings` | `P/spend_tracking/vantage_endpoints.py` |  | 未开始 |

#### Subscription accounts（4 条，Rust 归属：app::platform::subscription_accounts）

| 方法 | 旧路径 | 来源 | 企业 | 状态 |
|---|---|---|---|---|
| POST | `/subscription_accounts/delete` | `P/management_endpoints/subscription_accounts.py` |  | 未开始 |
| POST | `/subscription_accounts/new` | `P/management_endpoints/subscription_accounts.py` |  | 未开始 |
| POST | `/subscription_accounts/update` | `P/management_endpoints/subscription_accounts.py` |  | 未开始 |
| GET | `/subscription_accounts/usage` | `P/management_endpoints/subscription_accounts.py` |  | 未开始 |

#### Cache 管理（10 条，Rust 归属：app::admin::cache）

| 方法 | 旧路径 | 来源 | 企业 | 状态 |
|---|---|---|---|---|
| POST | `/cache/delete` | `P/caching_routes.py` |  | 未开始 |
| POST | `/cache/flushall` | `P/caching_routes.py` |  | 未开始 |
| GET | `/cache/ping` | `P/caching_routes.py` |  | 未开始 |
| GET | `/cache/redis/info` | `P/caching_routes.py` |  | 未开始 |
| GET | `/cache/settings` | `P/management_endpoints/cache_settings_endpoints.py` |  | 未开始 |
| POST | `/cache/settings` | `P/management_endpoints/cache_settings_endpoints.py` |  | 未开始 |
| POST | `/cache/settings/test` | `P/management_endpoints/cache_settings_endpoints.py` |  | 未开始 |
| GET | `/coordination_redis/settings` | `P/management_endpoints/coordination_redis_endpoints.py` |  | 未开始 |
| POST | `/coordination_redis/settings` | `P/management_endpoints/coordination_redis_endpoints.py` |  | 未开始 |
| POST | `/coordination_redis/settings/test` | `P/management_endpoints/coordination_redis_endpoints.py` |  | 未开始 |

#### Callbacks / 集成管理（10 条，Rust 归属：app::integrations）

| 方法 | 旧路径 | 来源 | 企业 | 状态 |
|---|---|---|---|---|
| GET | `/active/callbacks` | `P/health_endpoints/_health_endpoints.py` |  | 未开始 |
| GET | `/callbacks/configs` | `P/management_endpoints/callback_management_endpoints.py` |  | 未开始 |
| GET | `/callbacks/list` | `P/management_endpoints/callback_management_endpoints.py` |  | 未开始 |
| POST | `/config/callback/delete` | `P/proxy_server.py` |  | 未开始 |
| GET | `/get/config/callbacks` | `P/proxy_server.py` |  | 未开始 |
| POST | `/v1/rust_control_plane/logs` | `P/logging_endpoints/callback_logs_endpoints.py` |  | 未开始 |
| GET | `/team/{team_id:path}/callback` | `P/management_endpoints/team_callback_endpoints.py` |  | 未开始 |
| POST | `/team/{team_id:path}/callback` | `P/management_endpoints/team_callback_endpoints.py` |  | 未开始 |
| DELETE | `/team/{team_id:path}/callback/{callback_name}` | `P/management_endpoints/team_callback_endpoints.py` |  | 未开始 |
| POST | `/team/{team_id}/disable_logging` | `P/management_endpoints/team_callback_endpoints.py` |  | 未开始 |

#### 外部连接器（Moyai / LiteAdmin Slack）（4 条，Rust 归属：app::integrations::connectors）

| 方法 | 旧路径 | 来源 | 企业 | 状态 |
|---|---|---|---|---|
| GET | `/liteadmin/slack/connect/{token}` | `E/proxy/liteadmin.py` | ENT | 不适用（不移植：外部 Slack admin-agent 桥接，§8.17.4 表 B） |
| POST | `/liteadmin/slack/connect/{token}` | `E/proxy/liteadmin.py` | ENT | 不适用（不移植：外部 Slack admin-agent 桥接，§8.17.4 表 B） |
| POST | `/moyai/connect/exchange` | `P/moyai_endpoints.py` |  | 未开始 |
| POST | `/moyai/connect/start` | `P/moyai_endpoints.py` |  | 未开始 |

#### 告警 / 邮件（4 条，Rust 归属：app::alerting）

| 方法 | 旧路径 | 来源 | 企业 | 状态 |
|---|---|---|---|---|
| GET | `/alerting/settings` | `P/proxy_server.py` | ENT | 未开始 |
| GET | `/email/event_settings` | `E/enterprise_callbacks/send_emails/endpoints.py` | ENT | 未开始 |
| PATCH | `/email/event_settings` | `E/enterprise_callbacks/send_emails/endpoints.py` | ENT | 未开始 |
| POST | `/email/event_settings/reset` | `E/enterprise_callbacks/send_emails/endpoints.py` | ENT | 未开始 |

#### 配置 / 设置 / UI 设置 / Secret 后端覆盖（29 条，Rust 归属：app::admin::settings）

| 方法 | 旧路径 | 来源 | 企业 | 状态 |
|---|---|---|---|---|
| POST | `/config/field/delete` | `P/proxy_server.py` |  | 未开始 |
| GET | `/config/field/info` | `P/proxy_server.py` |  | 未开始 |
| POST | `/config/field/update` | `P/proxy_server.py` |  | 未开始 |
| GET | `/config/list` | `P/proxy_server.py` |  | 未开始 |
| POST | `/config/update` | `P/proxy_server.py` |  | 未开始 |
| GET | `/config/yaml` | `P/proxy_server.py` |  | 未开始 |
| DELETE | `/config_overrides/cyberark` | `P/management_endpoints/config_override_endpoints.py` |  | 未开始 |
| GET | `/config_overrides/cyberark` | `P/management_endpoints/config_override_endpoints.py` |  | 未开始 |
| POST | `/config_overrides/cyberark` | `P/management_endpoints/config_override_endpoints.py` |  | 未开始 |
| POST | `/config_overrides/cyberark/test_connection` | `P/management_endpoints/config_override_endpoints.py` |  | 未开始 |
| DELETE | `/config_overrides/hashicorp_vault` | `P/management_endpoints/config_override_endpoints.py` |  | 未开始 |
| GET | `/config_overrides/hashicorp_vault` | `P/management_endpoints/config_override_endpoints.py` |  | 未开始 |
| POST | `/config_overrides/hashicorp_vault` | `P/management_endpoints/config_override_endpoints.py` |  | 未开始 |
| POST | `/config_overrides/hashicorp_vault/test_connection` | `P/management_endpoints/config_override_endpoints.py` |  | 未开始 |
| GET | `/get/default_team_settings` | `P/ui_crud_endpoints/proxy_setting_endpoints.py` |  | 未开始 |
| GET | `/get/internal_user_settings` | `P/ui_crud_endpoints/proxy_setting_endpoints.py` |  | 未开始 |
| GET | `/get/latest_release_info` | `P/ui_crud_endpoints/latest_release_endpoints.py` |  | 未开始 |
| GET | `/get/ui_settings` | `P/ui_crud_endpoints/proxy_setting_endpoints.py` |  | 未开始 |
| GET | `/get/ui_theme_settings` | `P/ui_crud_endpoints/proxy_setting_endpoints.py` |  | 未开始 |
| GET | `/get/user_banner` | `P/ui_crud_endpoints/user_banner_endpoints.py` |  | 未开始 |
| GET | `/get/websearch_interception_settings` | `P/ui_crud_endpoints/proxy_setting_endpoints.py` |  | 未开始 |
| GET | `/settings` | `P/health_endpoints/_health_endpoints.py` |  | 未开始 |
| PATCH | `/update/default_team_settings` | `P/ui_crud_endpoints/proxy_setting_endpoints.py` |  | 未开始 |
| PATCH | `/update/internal_user_settings` | `P/ui_crud_endpoints/proxy_setting_endpoints.py` |  | 未开始 |
| PATCH | `/update/ui_settings` | `P/ui_crud_endpoints/proxy_setting_endpoints.py` |  | 未开始 |
| PATCH | `/update/ui_theme_settings` | `P/ui_crud_endpoints/proxy_setting_endpoints.py` |  | 未开始 |
| PATCH | `/update/user_banner` | `P/ui_crud_endpoints/user_banner_endpoints.py` |  | 未开始 |
| PATCH | `/update/websearch_interception_settings` | `P/ui_crud_endpoints/proxy_setting_endpoints.py` |  | 未开始 |
| POST | `/upload/logo` | `P/ui_crud_endpoints/proxy_setting_endpoints.py` |  | 未开始 |

#### 公开目录（public hub / UI 发现）（18 条，Rust 归属：app::platform::public_catalog）

| 方法 | 旧路径 | 来源 | 企业 | 状态 |
|---|---|---|---|---|
| GET | `/.well-known/litellm-ui-config` | `P/discovery_endpoints/ui_discovery_endpoints.py` |  | 未开始 |
| GET | `/litellm/.well-known/litellm-ui-config` | `P/discovery_endpoints/ui_discovery_endpoints.py` |  | 未开始 |
| GET | `/public/agent_hub` | `P/public_endpoints/public_endpoints.py` |  | 未开始 |
| GET | `/public/agents/fields` | `P/public_endpoints/public_endpoints.py` |  | 未开始 |
| GET | `/public/autorouter_presets` | `P/public_endpoints/public_endpoints.py` |  | 未开始 |
| GET | `/public/complexity_router/fuse_presets` | `P/public_endpoints/public_endpoints.py` |  | 未开始 |
| GET | `/public/complexity_router/scorer_defaults` | `P/public_endpoints/public_endpoints.py` |  | 未开始 |
| GET | `/public/endpoints` | `P/public_endpoints/public_endpoints.py` |  | 未开始 |
| GET | `/public/litellm_blog_posts` | `P/public_endpoints/public_endpoints.py` |  | 未开始 |
| GET | `/public/litellm_model_cost_map` | `P/public_endpoints/public_endpoints.py` |  | 未开始 |
| GET | `/public/mcp_hub` | `P/public_endpoints/public_endpoints.py` |  | 未开始 |
| GET | `/public/model_hub` | `P/public_endpoints/public_endpoints.py` |  | 未开始 |
| GET | `/public/model_hub/info` | `P/public_endpoints/public_endpoints.py` |  | 未开始 |
| GET | `/public/providers` | `P/public_endpoints/public_endpoints.py` |  | 未开始 |
| GET | `/public/providers/fields` | `P/public_endpoints/public_endpoints.py` |  | 未开始 |
| GET | `/public/skill_hub` | `P/public_endpoints/public_endpoints.py` |  | 未开始 |
| GET | `/public/v1/model_hub` | `P/public_endpoints/public_v1/model_hub.py` |  | 未开始 |
| GET | `/public/v1/model_hub/{facet}` | `P/public_endpoints/public_v1/model_hub.py` |  | 未开始 |

#### Telemetry（5 条，Rust 归属：app::platform::telemetry）

| 方法 | 旧路径 | 来源 | 企业 | 状态 |
|---|---|---|---|---|
| GET | `/telemetry/reports` | `P/telemetry/endpoints.py` |  | 未开始 |
| GET | `/telemetry/settings` | `P/telemetry/endpoints.py` |  | 未开始 |
| PUT | `/telemetry/settings` | `P/telemetry/endpoints.py` |  | 未开始 |
| POST | `/telemetry/ui_events` | `P/telemetry/endpoints.py` |  | 未开始 |
| GET | `/telemetry/ui_events/enabled` | `P/telemetry/endpoints.py` |  | 未开始 |

#### Lens（3 条，Rust 归属：app::platform::lens）

| 方法 | 旧路径 | 来源 | 企业 | 状态 |
|---|---|---|---|---|
| GET/POST/PUT/PATCH/DELETE | `/lens` | `P/lens/adapter.py` |  | 未开始 |
| GET | `/lens/service` | `P/lens/adapter.py` |  | 未开始 |
| GET/POST/PUT/PATCH/DELETE | `/lens/{path:path}` | `P/lens/adapter.py` |  | 未开始 |

#### UI 插件（3 条，Rust 归属：app::platform::ui_plugins）

| 方法 | 旧路径 | 来源 | 企业 | 状态 |
|---|---|---|---|---|
| GET | `/api/plugins` | `P/plugin_routes.py` |  | 未开始 |
| GET | `/api/plugins/auth-token` | `P/plugin_routes.py` |  | 未开始 |
| GET/POST/PUT/DELETE/PATCH/OPTIONS/HEAD | `/plugin-proxy/{plugin_name}/{path:path}` | `P/plugin_routes.py` |  | 未开始 |

#### Compliance（2 条，Rust 归属：app::platform::compliance）

| 方法 | 旧路径 | 来源 | 企业 | 状态 |
|---|---|---|---|---|
| POST | `/compliance/eu-ai-act` | `P/management_endpoints/compliance_endpoints.py` |  | 未开始 |
| POST | `/compliance/gdpr` | `P/management_endpoints/compliance_endpoints.py` |  | 未开始 |

#### 控制台静态资源与品牌（8 条，Rust 归属：api-http::console）

| 方法 | 旧路径 | 来源 | 企业 | 状态 |
|---|---|---|---|---|
| GET | `/` | `P/proxy_server.py` |  | 未开始 |
| MOUNT | `/_next` | `P/proxy_server.py` |  | 未开始 |
| GET | `/get_favicon` | `P/proxy_server.py` |  | 未开始 |
| GET | `/get_image` | `P/proxy_server.py` |  | 未开始 |
| GET | `/get_logo_url` | `P/proxy_server.py` |  | 未开始 |
| MOUNT | `/litellm-asset-prefix/_next` | `P/proxy_server.py` |  | 未开始 |
| MOUNT | `/swagger` | `P/proxy_server.py` |  | 未开始 |
| MOUNT | `/ui` | `P/proxy_server.py` |  | 未开始 |

#### Health / Metrics / Debug / Ops（31 条，Rust 归属：api-http::ops）

**阶段归属（实现期回写，P1，计划 D24）**：P1 只验收 `/health/liveliness`、`/health/liveness`、`/health/readiness` 的 GET 与 OPTIONS 共 6 行，对应新路径 `/health/live`、`/health/ready`（§2.1 不要求路径相同，不保留旧路径别名；关停中 live 与 ready 都返回 503，对等旧行为）。其余 `/health/*` 重新分配：`/health`、`/health/latest`、`/health/history`、`/health/deployment_warnings`（GET 与 PATCH）、`/health/readiness/details`（对应 `system/dependencies`）、`/health/test_connection` → P10；`/health/backlog`、`/health/drain`、`/health/shared-status` → P3；`/health/services` → P8；`/health/license` → P6；独立 metrics 端口的 `/health` 与 `/metrics` → P8。

| 方法 | 旧路径 | 来源 | 企业 | 状态 |
|---|---|---|---|---|
| GET | `/debug/asyncio-tasks` | `P/common_utils/debug_utils.py` |  | 未开始 |
| GET | `/debug/memory/details` | `P/common_utils/debug_utils.py` |  | 未开始 |
| POST | `/debug/memory/gc/configure` | `P/common_utils/debug_utils.py` |  | 未开始 |
| GET | `/debug/memory/summary` | `P/common_utils/debug_utils.py` |  | 未开始 |
| GET | `/debug/report` | `P/common_utils/debug_utils.py` |  | 未开始 |
| GET | `/health` | `P/health_endpoints/_health_endpoints.py` |  | 未开始 |
| GET | `/health/backlog` | `P/health_endpoints/_health_endpoints.py` |  | 实现中（P3，D34：返回 `{in_flight_requests, admitted_requests, rejected_requests}`（本实例计数），E-T25-1：不对普通租户 key 开放，需要 `[server] drain_token`（`X-Drain-Token`）或平台管理员作用域） |
| GET | `/health/deployment_warnings` | `P/health_endpoints/deployment_warning_endpoints.py` |  | 未开始 |
| PATCH | `/health/deployment_warnings/{warning_id}` | `P/health_endpoints/deployment_warning_endpoints.py` |  | 未开始 |
| GET | `/health/drain` | `P/health_endpoints/_health_endpoints.py` |  | 实现中（P3，D34：默认 404，配置 `[server] drain_token` 后启用，`X-Drain-Token` 常量时间比较，错误 401，错误令牌按地址与全局限流 429，把实例置为关停中并等待在途请求排空或 `[server] drain_timeout`，返回 `{status: "drained", drained_requests}`，超时为 `{status: "timeout", ...}`；方法保持 GET，与旧行为对等） |
| GET | `/health/history` | `P/health_endpoints/_health_endpoints.py` |  | 未开始 |
| GET | `/health/latest` | `P/health_endpoints/_health_endpoints.py` |  | 未开始 |
| GET | `/health/license` | `P/health_endpoints/_health_endpoints.py` | ENT | 已验收（P6，Task 29、31，D36：新路径 `GET /admin/v1/license`，platform_viewer 可读，返回 state、生效授权、features、limits、usage、`t_eval`、宽限截止时间与回拨标记，不保留旧路径别名；用例 `http_identity::admin_license::*`，授权导入、吊销、状态机与 limits 的用例层验收见 §8.17.14 的 `app::license::*`） |
| GET | `/health/liveliness` | `P/health_endpoints/_health_endpoints.py` |  | 实现中（P1，Task 25 已落地路由与用例，Task 26 装配后验收；新路径 `/health/live`、`/health/ready`，不保留旧路径别名）|
| OPTIONS | `/health/liveliness` | `P/health_endpoints/_health_endpoints.py` |  | 实现中（P1，Task 25 已落地路由与用例，Task 26 装配后验收；新路径 `/health/live`、`/health/ready`，不保留旧路径别名）|
| GET | `/health/liveness` | `P/health_endpoints/_health_endpoints.py` |  | 实现中（P1，Task 25 已落地路由与用例，Task 26 装配后验收；新路径 `/health/live`、`/health/ready`，不保留旧路径别名）|
| OPTIONS | `/health/liveness` | `P/health_endpoints/_health_endpoints.py` |  | 实现中（P1，Task 25 已落地路由与用例，Task 26 装配后验收；新路径 `/health/live`、`/health/ready`，不保留旧路径别名）|
| GET | `/health/readiness` | `P/health_endpoints/_health_endpoints.py` |  | 实现中（P1，Task 25 已落地路由与用例，Task 26 装配后验收；新路径 `/health/live`、`/health/ready`，不保留旧路径别名）|
| OPTIONS | `/health/readiness` | `P/health_endpoints/_health_endpoints.py` |  | 实现中（P1，Task 25 已落地路由与用例，Task 26 装配后验收；新路径 `/health/live`、`/health/ready`，不保留旧路径别名）|
| GET | `/health/readiness/details` | `P/health_endpoints/_health_endpoints.py` |  | 未开始 |
| GET | `/health/services` | `P/health_endpoints/_health_endpoints.py` |  | 未开始 |
| GET | `/health/shared-status` | `P/health_endpoints/_health_endpoints.py` |  | 实现中（P3，D34：返回 `{shared_health_enabled, redis_available, cooling_deployments}`，访问控制同 `/health/backlog`） |
| POST | `/health/test_connection` | `P/health_endpoints/_health_endpoints.py` | ENT | 未开始 |
| POST | `/lazy/warm/{name}` | `P/_lazy_features.py` |  | 未开始 |
| GET | `/memory-usage` | `P/common_utils/debug_utils.py` |  | 未开始 |
| GET | `/memory-usage-in-mem-cache` | `P/common_utils/debug_utils.py` |  | 未开始 |
| GET | `/memory-usage-in-mem-cache-items` | `P/common_utils/debug_utils.py` |  | 未开始 |
| GET | `/otel-spans` | `P/common_utils/debug_utils.py` |  | 未开始 |
| GET | `/robots.txt` | `E/proxy/enterprise_routes.py` | ENT | 未开始 |
| GET | `/routes` | `P/proxy_server.py` |  | 未开始 |
| GET | `/test` | `P/health_endpoints/_health_endpoints.py` |  | 未开始 |

#### 运行时注册路由（不计入总数）

| 机制 | 说明 | 来源 | 归属域 |
|---|---|---|---|
| 配置驱动的 pass-through 端点 | `general_settings.pass_through_endpoints` 与 DB 中的配置在启动/热更新时经 `SafeRouteAdder.add_api_route_if_not_exists` → `app.add_api_route` 注册；`include_subpath=true` 时额外注册 `{path}/{subpath:path}` 通配路由；与内置路由冲突时按 `route_priority` 重排 | `P/pass_through_endpoints/pass_through_endpoints.py`（`initialize_pass_through_endpoints`、`_register_pass_through_endpoint`） | Passthrough（内置 provider 透传与配置）（app::passthrough） |
| Prometheus `/metrics`（主端口） | 配置启用 `prometheus` callback 时 `PrometheusLogger._mount_metrics_endpoint()` 执行 `app.mount("/metrics", metrics_app)` | `litellm/integrations/prometheus.py`、`P/proxy_server.py` | Health / Metrics / Debug / Ops（api-http::ops） |
| 独立 metrics 监听端口 | `prometheus_metrics_server.build_metrics_app` 另起 uvicorn：`GET /health` 与挂载 `/metrics` | `P/prometheus_metrics_server.py` | Health / Metrics / Debug / Ops（api-http::ops） |
| Admin MCP `/admin` | lifespan `admin_mcp_lifespan` 在安装 `litellm_admin_mcp` 包且有企业授权时 `app.router.routes.insert(0, Mount("/admin", ...))`，把管理 API 以 MCP 工具暴露 | `P/admin_mcp.py` | MCP（app::mcp + api-http::mcp） |
| FastAPI 文档与 OpenAPI | `docs_url`（默认 `/`，`DOCS_URL`/`NO_DOCS`）、`redoc_url`（默认 `/redoc`）、`openapi_url`（默认 `/openapi.json`，并由 `common_utils/openapi_route.py` 替换为注入惰性路由桩的版本） | `P/proxy_server.py`、`P/utils.py` | 控制台静态资源与品牌（api-http::console） |
| 惰性特性路由 | `LAZY_FEATURES` 中 37 个特性在首个匹配前缀的请求到达时 import 并注册（`LITELLM_DISABLE_LAZY_ROUTES` 可改为启动时注册）；其路径为静态字面量，已计入上表 | `P/_lazy_features.py` | 按各特性所属域 |
| Worker 启动钩子 | `LITELLM_WORKER_STARTUP_HOOKS` 加载用户 Python 钩子，可任意修改路由表；新系统不执行用户 Python（§2.4），按不适用处理 | `P/proxy_server.py` | Health / Metrics / Debug / Ops（api-http::ops） |

**逐条清单**（11 条，不计入总数；P0-R R1-c 核实，`git grep` 全量检索 `add_api_route|add_route(|routes.insert|routes.append|.mount(|Mount(|include_router(` 后逐一判定）：

| 方法 | 旧路径 | 来源 | 企业 | 状态 |
|---|---|---|---|---|
| MOUNT | `/admin`（入口 `/admin/mcp`；`LITELLM_ENABLE_ADMIN_MCP=true` 且企业授权时在 lifespan 插入 `routes[0]`；保留 `/admin` 前缀，同名 MCP server 别名须先改名） | `P/admin_mcp.py:276-278` | ENT | 未开始 |
| MOUNT | `/metrics`（主端口；启用 `prometheus` callback 时，无鉴权） | `litellm/integrations/prometheus.py:5026` |  | 未开始 |
| MOUNT | `/metrics`（独立 metrics 端口） | `P/prometheus_metrics_server.py:80` |  | 未开始 |
| GET | `/health`（独立 metrics 端口，返回 `{status, multiproc_dir}`） | `P/prometheus_metrics_server.py:82` |  | 未开始 |
| GET | `/openapi.json`（`OPENAPI_URL` / `NO_OPENAPI` 控制） | `P/proxy_server.py:2045-2048`、`P/utils.py:9389-9405`、`P/common_utils/openapi_route.py` |  | 未开始 |
| GET | `/redoc`（`REDOC_URL` / `NO_REDOC` 控制） | `P/proxy_server.py:2045-2048`、`P/utils.py:9351-9365` |  | 未开始 |
| GET | `/`（FastAPI Swagger UI，`docs_url` 默认值；`DOCS_URL` / `NO_DOCS` 控制） | `P/proxy_server.py:2045-2048`、`P/utils.py:9371-9385`、`P/proxy_server.py:2923-3004` |  | 未开始 |
| GET | `/docs/oauth2-redirect`（FastAPI 默认，仅 docs 启用时存在；框架行为，仓库内无覆盖） | `P/proxy_server.py:2045-2048` |  | 未开始 |
| GET | `/`（条件重定向：`docs_url != "/"` 且 `ROOT_REDIRECT_URL` 已设） | `P/proxy_server.py:3011-3014` |  | 未开始 |
| GET/POST/PUT/DELETE/PATCH（缺省；配置项 `methods` 可改） | `<配置的 path>`（`general_settings.pass_through_endpoints` 与 DB；`target` 为空则忽略；匹配优先级见 §8.18.9） | `P/pass_through_endpoints/pass_through_endpoints.py:3352-3434`、`:3722-3817` |  | 未开始 |
| GET/POST/PUT/DELETE/PATCH（缺省；同上） | `<配置的 path>/{subpath:path}`（`include_subpath: true` 时） | `P/pass_through_endpoints/pass_through_endpoints.py:3436-3500`、`:3811-3828` |  | 未开始 |

此外，`/mcp/proxy`、`/mcp`、`/toolset/{name}/mcp`、`/{mcp_server_name}/mcp` 四条 `@app.api_route`（`P/proxy_server.py:21932,21957,21982,22116`）都在 `attach_lazy_features`（:21824）之后注册，优先于所有惰性特性路由（已列入 MCP 表）。

#### 源码中定义但未接入 app 的路由（30 条，不计入总数，状态均为 `不适用`，P0-R R1-c 核实）

这些 router 在参考源中没有任何 `include_router` / 惰性注册路径可达 `proxy_server.app`（`roi_calculator_endpoints.router` 无引用；`config_management_endpoints/pass_through_endpoints.py`、企业 `vector_stores/endpoints.py`、`example_logging_api.py` 均无挂载点）。**[设计方决定，经用户授权代决 2026-11-01]** 这 30 条路由在旧系统中不可达，用户从未能使用，按死代码记为 `不适用（旧系统未挂载）`。P0-R（R1-c）进一步确认：ROI calculator 已于参考源提交 `eeb192d4a7`（`a713ed6bab` 的祖先）正式退役，旧系统可达的 ROI 能力为零，§8.23.15 记为不适用；ENT `vector_stores` 的 5 条路径在旧系统中由 OSS `P/vector_store_endpoints/management_endpoints.py` 提供（见 Vector stores 表），ENT 同名定义是不可达的重复；`/config/pass_through_endpoints/settings` 的 handler 为空桩（`P/config_management_endpoints/pass_through_endpoints.py:14-30`）。

| 方法 | 旧路径 | 来源 | 归属域（Rust） | 状态 |
|---|---|---|---|---|
| POST | `/log-event` | `E/enterprise_callbacks/example_logging_api.py` | Callbacks / 集成管理（app::integrations） | 不适用（旧系统未挂载；企业示例代码，webhook 集成 §8.19 覆盖该用途） |
| GET | `/config/pass_through_endpoints/settings` | `P/config_management_endpoints/pass_through_endpoints.py` | Passthrough（内置 provider 透传与配置）（app::passthrough） | 不适用（旧系统未挂载，handler 为空桩） |
| POST | `/roi-calculator/connections/test` | `P/management_endpoints/roi_calculator_endpoints.py` | ROI calculator（不实现） | 不适用（旧系统未挂载；已于 `eeb192d4a7` 退役，§8.23.15） |
| PUT | `/roi-calculator/identity-map` | `P/management_endpoints/roi_calculator_endpoints.py` | ROI calculator（不实现） | 不适用（旧系统未挂载；已于 `eeb192d4a7` 退役，§8.23.15） |
| GET | `/roi-calculator/observed/apps` | `P/management_endpoints/roi_observed_endpoints.py` | ROI calculator（不实现） | 不适用（旧系统未挂载；已于 `eeb192d4a7` 退役，§8.23.15） |
| GET | `/roi-calculator/observed/identities` | `P/management_endpoints/roi_observed_endpoints.py` | ROI calculator（不实现） | 不适用（旧系统未挂载；已于 `eeb192d4a7` 退役，§8.23.15） |
| PUT | `/roi-calculator/observed/identities` | `P/management_endpoints/roi_observed_endpoints.py` | ROI calculator（不实现） | 不适用（旧系统未挂载；已于 `eeb192d4a7` 退役，§8.23.15） |
| GET | `/roi-calculator/observed/oauth/github/installed` | `P/management_endpoints/roi_observed_endpoints.py` | ROI calculator（不实现） | 不适用（旧系统未挂载；已于 `eeb192d4a7` 退役，§8.23.15） |
| GET | `/roi-calculator/observed/oauth/{provider}/callback` | `P/management_endpoints/roi_observed_endpoints.py` | ROI calculator（不实现） | 不适用（旧系统未挂载；已于 `eeb192d4a7` 退役，§8.23.15） |
| POST | `/roi-calculator/observed/oauth/{provider}/start` | `P/management_endpoints/roi_observed_endpoints.py` | ROI calculator（不实现） | 不适用（旧系统未挂载；已于 `eeb192d4a7` 退役，§8.23.15） |
| GET | `/roi-calculator/observed/report` | `P/management_endpoints/roi_observed_endpoints.py` | ROI calculator（不实现） | 不适用（旧系统未挂载；已于 `eeb192d4a7` 退役，§8.23.15） |
| GET | `/roi-calculator/observed/repositories` | `P/management_endpoints/roi_observed_endpoints.py` | ROI calculator（不实现） | 不适用（旧系统未挂载；已于 `eeb192d4a7` 退役，§8.23.15） |
| GET | `/roi-calculator/observed/settings` | `P/management_endpoints/roi_observed_endpoints.py` | ROI calculator（不实现） | 不适用（旧系统未挂载；已于 `eeb192d4a7` 退役，§8.23.15） |
| PUT | `/roi-calculator/observed/settings` | `P/management_endpoints/roi_observed_endpoints.py` | ROI calculator（不实现） | 不适用（旧系统未挂载；已于 `eeb192d4a7` 退役，§8.23.15） |
| DELETE | `/roi-calculator/observed/sync` | `P/management_endpoints/roi_observed_endpoints.py` | ROI calculator（不实现） | 不适用（旧系统未挂载；已于 `eeb192d4a7` 退役，§8.23.15） |
| GET | `/roi-calculator/observed/sync` | `P/management_endpoints/roi_observed_endpoints.py` | ROI calculator（不实现） | 不适用（旧系统未挂载；已于 `eeb192d4a7` 退役，§8.23.15） |
| POST | `/roi-calculator/observed/sync` | `P/management_endpoints/roi_observed_endpoints.py` | ROI calculator（不实现） | 不适用（旧系统未挂载；已于 `eeb192d4a7` 退役，§8.23.15） |
| GET | `/roi-calculator/report` | `P/management_endpoints/roi_calculator_endpoints.py` | ROI calculator（不实现） | 不适用（旧系统未挂载；已于 `eeb192d4a7` 退役，§8.23.15） |
| GET | `/roi-calculator/repositories` | `P/management_endpoints/roi_calculator_endpoints.py` | ROI calculator（不实现） | 不适用（旧系统未挂载；已于 `eeb192d4a7` 退役，§8.23.15） |
| GET | `/roi-calculator/settings` | `P/management_endpoints/roi_calculator_endpoints.py` | ROI calculator（不实现） | 不适用（旧系统未挂载；已于 `eeb192d4a7` 退役，§8.23.15） |
| PUT | `/roi-calculator/settings` | `P/management_endpoints/roi_calculator_endpoints.py` | ROI calculator（不实现） | 不适用（旧系统未挂载；已于 `eeb192d4a7` 退役，§8.23.15） |
| POST | `/roi-calculator/setup/reset` | `P/management_endpoints/roi_calculator_endpoints.py` | ROI calculator（不实现） | 不适用（旧系统未挂载；已于 `eeb192d4a7` 退役，§8.23.15） |
| DELETE | `/roi-calculator/sync` | `P/management_endpoints/roi_calculator_endpoints.py` | ROI calculator（不实现） | 不适用（旧系统未挂载；已于 `eeb192d4a7` 退役，§8.23.15） |
| GET | `/roi-calculator/sync` | `P/management_endpoints/roi_calculator_endpoints.py` | ROI calculator（不实现） | 不适用（旧系统未挂载；已于 `eeb192d4a7` 退役，§8.23.15） |
| POST | `/roi-calculator/sync` | `P/management_endpoints/roi_calculator_endpoints.py` | ROI calculator（不实现） | 不适用（旧系统未挂载；已于 `eeb192d4a7` 退役，§8.23.15） |
| POST | `/vector_store/delete` | `E/proxy/vector_stores/endpoints.py` | Vector stores / RAG / Search（app::inference::{vector_stores,rag,search}） | 不适用（旧系统未挂载；同路径由 `P/vector_store_endpoints/management_endpoints.py` 提供） |
| POST | `/vector_store/info` | `E/proxy/vector_stores/endpoints.py` | Vector stores / RAG / Search（app::inference::{vector_stores,rag,search}） | 不适用（旧系统未挂载；同路径由 `P/vector_store_endpoints/management_endpoints.py` 提供） |
| GET | `/vector_store/list` | `E/proxy/vector_stores/endpoints.py` | Vector stores / RAG / Search（app::inference::{vector_stores,rag,search}） | 不适用（旧系统未挂载；同路径由 `P/vector_store_endpoints/management_endpoints.py` 提供） |
| POST | `/vector_store/new` | `E/proxy/vector_stores/endpoints.py` | Vector stores / RAG / Search（app::inference::{vector_stores,rag,search}） | 不适用（旧系统未挂载；同路径由 `P/vector_store_endpoints/management_endpoints.py` 提供） |
| POST | `/vector_store/update` | `E/proxy/vector_stores/endpoints.py` | Vector stores / RAG / Search（app::inference::{vector_stores,rag,search}） | 不适用（旧系统未挂载；同路径由 `P/vector_store_endpoints/management_endpoints.py` 提供） |

#### 多处定义的同一路由（生效者按注册顺序取第一个匹配者，P0-R R1-c 核实）

注册顺序：FastAPI 构造时的文档路由 → 导入期 `@app.*` → `app.include_router` 顺序（`P/proxy_server.py:21756-21822`）→ 惰性特性按 `LAZY_FEATURES` 登记顺序（`P/_lazy_features.py:424-450`）→ `hot_routes_first`（`P/route_priority.py:13-33`）；Starlette 取第一个完全匹配的路由。

| 方法 | 路径 | 全部定义 | 生效者 | 新系统 |
|---|---|---|---|---|
| GET | `/` | ① FastAPI 文档路由（`P/proxy_server.py:2045-2048`，`docs_url` 默认 `/`）；② `P/proxy_server.py:3013` 条件重定向（仅 `docs_url != "/"` 且设了 `ROOT_REDIRECT_URL`）；③ `P/proxy_server.py:21667` `home`（需鉴权，返回 `LiteLLM: RUNNING`） | 默认配置为 ① Swagger UI；设了非 `/` 的 `DOCS_URL`（或 `NO_DOCS`）且有 `ROOT_REDIRECT_URL` 时为 ②；文档被禁用且无 `ROOT_REDIRECT_URL` 时才是 ③（构造函数先于一切用户路由注册；原"文件内先定义者生效"漏了 ①；①依赖 FastAPI 框架行为，框架源码不在参考仓库内） | 不适用（新系统不要求路径兼容，§2.1；API 文档与健康探针按 §8.11、§8.27 的新路由提供） |
| GET | `/.well-known/oauth-authorization-server` | `P/mcp_server/byok_oauth_endpoints.py:705`、`P/mcp_server/discoverable_endpoints.py:3390` | `discoverable_endpoints.py:3390`（`mcp_discoverable` 登记先于 `mcp_byok_oauth`，`P/_lazy_features.py:165,187`，二者无预留槽位，按 rank 排序）；`byok_oauth_endpoints.py:705` 被遮蔽，不可达 | 根文档为网关自身授权服务器元数据（§8.10.12）；BYOK 的元数据只通过 `/.well-known/oauth-authorization-server/v1/mcp/oauth` 暴露 |

字面量装饰器 `(方法, 路径)` 全量 869 条中另有 4 个重复键（`GET /settings`、`POST /delete`、`POST /v1/logs`、`POST /v1/traces`）均为前缀不同的假重复，不影响生效者。

### A.3 非路由能力

来源为 `litellm/` 与 `enterprise/` 目录及其 `Literal`/枚举定义的盘点。`[ENT]` 项只能按行为规范重新实现，不得复制代码（§2.4）。每项初始状态为 `未开始`；原需确认实际行为的项已于 P0-R 全部核实。

#### A.3.1 日志 / 可观测性集成（callback）

可注册名称（56，来自 `litellm/__init__.py:102-158` 的 `_custom_logger_compatible_callbacks_literal`），另有 Literal 之外经 `set_callbacks`、proxy `callback_utils` 或 generic_api 预设接受的名称 40 余个。验收清单是 §8.19.2 的 A–E 五张表（每个旧名称映射到一个集成驱动或显式的其他归属，由 §8.19.6 的 xtask 校验），Rust 归属 `infra-integrations-*`（§8.19）、`infra-telemetry`（§8.19.7）与表 E 所列模块。Literal 中的 56 个名称：

| 名称 | 名称 | 名称 | 名称 |
|---|---|---|---|
| agentops | anthropic_cache_control_hook | argilla | arize |
| arize_phoenix | aws_sqs | azure_sentinel | azure_storage |
| bitbucket | braintrust | clickhouse | cloudzero |
| compression_interception | datadog | datadog_llm_observability | datadog_metrics |
| deepeval | dotprompt | dynamic_rate_limiter | dynamic_rate_limiter_v3 |
| focus | galileo | gcs_bucket | gcs_pubsub |
| generic_api | gitlab | humanloop | lago |
| langfuse | langfuse_otel | langsmith | langtrace |
| levo | litellm_agent | literalai | logfire |
| mavvrik | mlflow | newrelic | openmeter |
| opik | otel | pagerduty [ENT] | pointfive |
| posthog | prometheus | resend_email [ENT] | s3_v2 |
| sendgrid_email [ENT] | signoz | smtp_email [ENT] | ternary |
| vantage | vector_store_pre_call_hook | weave_otel | zerobus |

**Literal 之外的名称（已核实）**：helicone、lunary、supabase、dynamodb、s3、sentry、athina、traceloop（旧类已 DEPRECATED，映射 otel preset）、greenscale、promptlayer（文档中曾误写为 prompt_layer）、wandb（曾误写为 weights_biases）为 `set_callbacks` 旧路径名称；rubrik 是 guardrail 与 generic_api 预设，不是 callback 名称（预设 rubrik 仅在 llm_api_success 事件触发，endpoint 与 key 来自 `RUBRIK_WEBHOOK_URL`、`RUBRIK_API_KEY`，`generic_api_compatible_callbacks.json:11-19`）；shadow_eval_logger 为自动注册，不可按名配置（仅在有数据库时由 cost_tracking 注册，`P/proxy_server.py:3209-3215`；新系统无"无库模式"，恒启用，§8.24.7）。以上 13 个名称已于 P0-R（R1-b）逐一核实。逐项归属见 §8.19.2。

模块族与归属以 §8.19.1、§8.19.2 为准：tracing（`infra-integrations-tracing`）、日志与存储 sink（`infra-integrations-sinks`）、指标（`infra-telemetry` 与租户 OTLP 指标）、计费与 FinOps（`infra-integrations-finops`）；拦截类、prompt 来源、告警渠道、旧式 guardrail 名称分别归管道插件（§8.6）、prompt 管理（§8.23.1）、告警（§8.22）与 guardrail（§8.20）。

#### A.3.2 Guardrails

可注册名称（64，来自 `SupportedGuardrailIntegrations`），Rust 归属 `infra-guardrails-*`（§8.20），逐项按 §8.20.10 的驱动清单验收：

aporia、bedrock、dynamoai、guardrails_ai、lakera、lakera_v2、presidio、hide-secrets [ENT 实现]、hiddenlayer、aim、cato_networks、pangea、crowdstrike_aidr、lasso、pillar、grayswan、panw_prisma_airs、cisco_ai_defense、azure/prompt_shield、azure/text_moderations、model_armor、openai_moderation、noma、noma_v2、tool_permission、zscaler_ai_guard、javelin、enkryptai、ibm_guardrails、litellm_content_filter、mcp_security、onyx、promptguard、xecguard、prompt_security、generic_guardrail_api、qualifire、custom_code、ovalix、microsoft_purview、semantic_guard、mcp_end_user_permission、block_code_execution、akto、mcp_jwt_signer、llm_as_a_judge、deepkeep、qostodian_nexus（实现目录名为 `qohash`）、rubrik、vigil_guard、repelloai、singulr、headroom、compresr、typesafe、straiker、alice、reco、agent_365、llm_shield_proxy、conduct、airia、wingback、decision_model。

执行模式（8）：pre_call、post_call、during_call、logging_only、pre_mcp_call、during_mcp_call、post_mcp_call、realtime_input_transcription（到管道挂点的映射见 §8.20.2）。

新增驱动：`cel_rule`、`sensitive_data_routing`、`prompt_injection_heuristic`、`google_text_moderation`、`llama_guard`、`llm_guard`。`custom_code` 记"由 CEL / webhook 取代"（§8.20.8）；`conduct` 记"已确认：MCP JSON-RPC over HTTP，原生驱动，见 §8.20.10（P8 契约测试抓包钉 SDK 0.2.x wire 名称；未知或无法解析的判定信封按 `unreachable_fallback` 处理，默认 fail_closed，不视为放行，同由 P8 契约测试覆盖）"。

[ENT] guardrail 类能力（按行为重新实现，规范见 §8.20.11）：banned_keywords、blocked_user_list、google_text_moderation、aporia_ai（企业 hook 版本）、openai_moderation（企业 hook 版本）、llama_guard、llm_guard、secret_detection。

#### A.3.3 Proxy hooks

逐项验收以下表为准；`custom_ui_sso_hook` 归 A.3.7；`batch_redis_get`、`model_budget_shared_windows` 记"不适用（附理由）"。

**状态（实现期回写，P2，计划 Task 17、18、21、24，E-T18-1、E-T21-1、E-T23-2）**：限流与计费类 hook 的 P2 状态如下（"实现中"一栏括号内为剩余部分的所属阶段；HTTP 状态码与响应头的写出一律在 P3）；其余 hook 按路线图"设计 ↔ 计划对照表"§A.3.3 行的逐 hook 归属验收（batch 限流在 P4，guardrail 类与 key/user 事件 hook 在 P8，Responses/托管资源类在 P4，skills/智能路由类在 P9），本表不改变它们的状态。

| 旧 hook | 状态 | 依据 |
|---|---|---|
| batch_redis_get | 不适用（确认） | 预取会绕过新缓存的逐次授权（§8.5），见下表理由 |
| model_budget_shared_windows | 不适用（确认） | 预算账户本就在 PG（§8.7），多副本天然共享 |
| parallel_request_limiter（v1）、parallel_request_limiter_v3 | 实现中（HTTP 状态与头归 P3） | 统一语义（§8.2、A.3.3.1）已在真实 Redis 上逐条验收（`infra_redis::limiter::*`、`infra_redis::limiter_equivalence::*`、`infra_redis::limiter_diff::*`），准入编排的接入、失败补偿与错误码已验收（`app::admission::e2e::{call_shape_happy_path, budget_rejection_compensates_redis, zero_limit_and_reset_at_are_reported, cancelled_admission_compensates_redis, permits_are_renewed_from_admission, redis_outage_fails_closed_or_degrades_with_an_alert}`、`app::admission::failure_categories_for_p3`）；429/503 状态码与 `retry-after`、`x-ratelimit-*` 头的 HTTP 写出由 P3 推理端点的用例覆盖后改记"已验收"；`fail_open` 配置随 P3 接线 |
| dynamic_rate_limiter（v1）、dynamic_rate_limiter_v3 | 实现中（请求头降级归 P3，D-P4 已在 P6 验收） | 优先级份额与 `on_upstream_pressure` 的判定已验收（`infra_redis::limiter_diff::{d_p1, d_p2, d_p3}`），准入编排已接入（`app::admission::e2e::{ptu_and_priority_shares_are_enforced_by_admission, low_class_key_cannot_use_the_default_share}`）；`x-litellm-priority` 请求头的解析与降级在 P3；未授权配置的行为（D-P4）已在 P6 验收；压力信号的写入方在 P3（D39） |
| model_max_budget_limiter | 实现中（402 HTTP 与 `budget_fallbacks` 归 P3） | 按模型硬预算的原子预占已验收（`infra_redis::limiter_diff::{d_b1, d_b2}`），准入编排的 `budget_exceeded` 与 Redis 补偿已验收（`app::admission::e2e::budget_rejection_compensates_redis`）；402 的 HTTP 写出与 `budget_fallbacks`（随 fallback 链）在 P3 |
| max_budget_per_session_limiter | 实现中（session 来源与 `session_budget_exceeded` 错误码归 P9） | `agent_session` 硬预算已验收（`infra_redis::limiter_diff::d_s1`）；P2 的准入失败对它与其他预算一样给出 `budget_exceeded`，区分的错误码 `session_budget_exceeded` 与 session 作用域的来源随 agent session 在 P9 落地，402 的 HTTP 写出在 P3 |
| max_iterations_limiter | 实现中（准入接入归 P9） | 按组织隔离的迭代计数已验收（`infra_redis::limiter_diff::d_i1`）；`RateLimiter::incr_iterations` 在 P2 尚无准入调用方，随 agent session 来源在 P9 接入，429 的 HTTP 写出在 P3 |
| proxy_track_cost_callback | 已验收 | 由 §8.7 的同步 PG 结算取代：`infra_postgres::billing::*`、`app::billing::*`，以及准入编排的端到端准入/派发/结算（`app::admission::e2e::{call_shape_happy_path, attached_and_fan_out_ops_share_transactions}`，准入 5/1、dispatch 2、结算 5/2） |

旧注册与启用方式（`P/hooks/__init__.py:39-76`，`P/utils.py:1999-2021`）：`PROXY_HOOKS` 9 项始终加载（构造参数含 `prisma_client` 的在无 DB 时跳过）；`LEGACY_MULTI_INSTANCE_RATE_LIMITING=true` 是 v1/v3 限流器唯一切换开关；`dynamic_rate_limiter(_v3)`、`detect_prompt_injection`、`batch_redis_requests`、`azure_content_safety` 由 `litellm_settings.callbacks` 字符串开启；`model_max_budget_limiter` 无条件加载（`P/proxy_server.py:3063`），`proxy_track_cost_callback`（`ProxyDBLogger`）在有 DB 时加载，`mcp_semantic_filter` 由 `mcp_semantic_tool_filter.enabled` 开启；`managed_files`、`managed_vector_stores` 来自 `enterprise/enterprise_hooks/__init__.py:10-13`。任务说明中的 `custom_ui_sso_hook` 在 `P/hooks/` 中不存在，属于 §8.21 自定义 SSO handler（`integrations/custom_sso_handler.py`，[ENT]）。

新系统没有"hook 注册表"：每项能力落在一个确定的模块里，启用由该模块的配置决定。

| 旧 hook | 旧行为（要点） | 新归属 | 新行为 / 差异 |
|---|---|---|---|
| parallel_request_limiter（v1） | 本地时区日历分钟桶，读改写非原子，tpm 只在调用后计 total，并发计数混在分钟桶内（`parallel_request_limiter.py`） | §8.2 准入 | 三代统一为 §8.2 语义，差异见下方"限流器统一" |
| parallel_request_limiter_v3（默认） | 每描述符首次命中开窗的翻转窗口（默认 60s），Lua 原子，TPM 预占 + 结算差额，ZSET 并发许可，fail_closed 选项（`parallel_request_limiter_v3.py`） | §8.2 准入 | 同上 |
| dynamic_rate_limiter（v1） | 模型剩余容量 ÷ 本分钟活跃 key 数 × 权重，仅可用量恰为 0 时拒绝；优先级来自 key metadata，需 license | §8.2 优先级配额 | 同上 |
| dynamic_rate_limiter_v3 | 优先级池（team 优先于 key 的 `priority`，默认池权重 0.25），模型饱和度 ≥ 0.50 时才执行池限额，饱和度以下共享全部容量 | §8.2 优先级配额（对应 §8.24 `request_priority`） | 同上 |
| batch_rate_limiter | `acreate_batch` 时读取 JSONL 输入文件，按批内请求数与 token 总量原子计入 RPM/TPM；有 `tpd_limit` 的作用域计入 24h `_tpd` 描述符；逐行检查模型权限与文件归属（`batch_rate_limiter.py`） | §8.2 + §8.18 batches | 批创建在准入时按文件解析结果一次性预占 rpm/tpm/tpd 与预算上界（§8.18 异步作业）；`tpd` 按 §8.2 的 UTC 日历日（**差异**：旧为首次命中起 24h 窗口）；逐行模型授权失败返回 403 |
| batch_enqueued_tokens | 批级"已排队 token"额度，提交时预留、终态（completed/failed/expired/cancelled）时退还，Redis TTL 8 天 | §8.2 新作用域维度 `enqueued_tokens`（key、team） | 预留记录存 PG（与异步作业 operation 绑定，§8.18），不依赖 Redis TTL：作业进入终态的同一结算事务中释放，杜绝 8 天 TTL 过期导致的额度"自动恢复" |
| batch_redis_get | 首个请求时 SCAN 预取该 key 的全部响应缓存到内存 | 不适用 | 新缓存（§8.5）每次查 L1/L2 并逐次授权，预取会绕过授权检查；矩阵记"不适用（附理由）" |
| model_max_budget_limiter | 认证阶段检查 key/user/end_user/team/team_member 的按模型预算（必须有 `budget_duration`），超额 422 `budget_exceeded`；`budget_fallbacks` 可改写到预算内的模型；成功后把 `response_cost` 计入 Redis/DualCache | §8.2 硬预算 `resource_budgets`（kind=model_group）+ domain::limits | 准入事务中原子预占（不再"先检查后计费"，消除并发超支）；状态码只有 402（**差异**：旧 422，旧 `litellm.budget_exceeded_status_code` 开关不保留，§2.1 不兼容旧接口）；`budget_fallbacks` 作为 fallback 链的一种（预算类错误触发），目标重新授权与预占；周期按 §8.2 日历周期（**差异**：旧为首次花费起算的滚动窗口，见差异用例 D-B1） |
| model_budget_shared_windows | 无 Redis 时用 `LiteLLM_BudgetWindowSpend` 让多副本共享窗口 | 不适用 | 预算账户本就在 PG（§8.7），天然共享 |
| max_budget_per_session_limiter | agent 的 `max_budget_per_session`，session_id 来自 metadata；调用前检查 spend ≥ max（可单次超支），调用后累加；Redis 键 TTL 1h；429 `rate_limit_type=BUDGET` | §8.2 新作用域 `session`（仅 agent 与带 session 的请求）+ 硬预算 | session 预算账户存 PG（`budget_accounts` scope=`agent_session`，周期 = session 生命周期，空闲 `session_ttl` 后关闭），准入时按上界预占，不再单次超支（**差异**，用例 D-S1）；错误 402 `session_budget_exceeded`（旧为 429，不提供回退开关） |
| max_iterations_limiter | 每个带 session_id 的请求计 1 次迭代（失败也计），超过 agent/key `max_iterations` 返回 429 `MAX_ITERATIONS`；计数键不分租户 | §8.2 新计数作用域 `agent_session_iterations` | Redis 计数键按 `{org}:{session}` 隔离（**[设计方决定]** 修正旧系统跨租户共享同一 session_id 计数的问题）；其余语义保持（失败也计、第 max+1 次被拒） |
| prompt_injection_detection | 启发式（子串与 "ignore previous …" 短语相似度 > 0.7）+ 可选 LLM 检查；400 或 `reject_as_response` 时以文本作为回复 | §8.20 驱动 `prompt_injection_heuristic` | 启发式移植为本地驱动（pre）；LLM 检查并入 `llm_as_a_judge` 预设（dur）；`reject_as_response` = `presentation: ContentFilter` |
| azure_content_safety | 输入与输出文本送 Azure Content Safety，任一类别超过阈值 400 | §8.20 驱动 `azure/text_moderations` | 旧 `azure_content_safety_params` 导入为该驱动实例 |
| responses_id_security | 用加密把 user/team 编进 Responses id，续接时校验归属，403 | §8.15 Responses 存储 | 新系统网关自存 Responses，归属由 `responses` 表的 team 与 owner 校验，不需要加密 id；旧系统签发的 id 一律 404（§11），不存在"未托管 id"放行开关 |
| sensitive_data_routing | guardrail 调用 `set_session_routing` 后，同 session 后续请求改写到固定模型；Redis 键按租户隔离，TTL 3600 | §8.20 `Route` 判决 + §8.3 亲和 | `Route` 判决在第 2 步冻结前生效并重新授权；会话钉选存 Redis `aff:{org}:{session}`，TTL 可配 |
| cache_control_check | 请求 `cache` 字段中的每个控制项须在 key 的 `allowed_cache_controls` 中，否则 403 | §8.5 缓存 + §8.2 授权 | 同语义，403 `cache_control_forbidden` |
| prompt_cache_prediction | 成功响应后记录 Anthropic prompt cache 前缀观测（指纹、cached_tokens、过期时间），供 `/cost/predict-cache` | §8.3 亲和（`prompt_prefix`）+ §8.23 成本优化 | 观测记录写 Redis（与亲和映射同 slot），由结算后的异步步骤写入，不在请求路径 |
| autorouter_baseline_cache | 为 auto-router 节省估算记录"基线 deployment 的缓存成本观测" | §8.24 智能路由 | 作为 auto_router 的节省估算组件，数据来自 UsageEvent（requested 与 served group） |
| search_free_tier | 按 provider/组/周期在 Redis 计 grounding/web search 单元，免费额度内费用置零 | §8.8 成本（`server_tool_calls` 计费单元的免费额度规则） | 免费额度计数改为 PG 表 `free_quota_counters`（§6.4、§8.23.9，在结算事务中原子扣减），**差异**：旧无 Redis 时全价计费，新系统始终准确 |
| proxy_track_cost_callback | 主 spend 管道：写 spend logs、DB 行、计数器与预算预留；失败写失败行 | §8.7 账本 | 同步 PG 结算（已有设计），矩阵记"由 §8.7 取代" |
| key_management_event_hooks | key 生成/更新/轮换/删除后写审计、可选把 virtual key 存入外部 secret manager（`store_virtual_keys`）、发送 key 邮件 | §8.11 + outbox `KeyLifecycle` + §8.22 | 审计在同一事务（已有设计）；邮件由 §8.22 事件邮件订阅；**外部 secret manager 存储 virtual key 明文**：新系统 key 明文只在签发响应中返回一次（§8.11），**[设计方决定，经用户授权代决 2026-11-01]** 按对等保留，作为显式开启的能力：由 platform_admin 配置目标 secret manager 与路径模板、组织逐个开启；签发事务提交后、在同一请求内把明文写入目标（明文不进入日志、outbox、插件），写入失败不影响签发但发告警并记审计；网关永不从外部 secret manager 读回 key 用于认证 |
| user_management_event_hooks | 用户创建后写审计、发邀请邮件 | 同上 | 同上 |
| litellm_skills | pre_call 把 `litellm_skill_*` 展开为 tools + 代码执行工具；post_call 在 sandbox 执行并循环对话 | §8.23 skills + sandbox | 作为 pre_call/post_call 插件，sandbox 执行经 sandbox-runner（§8.10.13）；循环中的每次模型调用独立准入与计费 |
| mcp_semantic_filter | 嵌入用户问题，按相似度保留 top-k MCP 工具，加响应头 | §8.10 语义工具过滤 | 同语义；embedding 调用作为附属 operation 计费（§8.18.8）；响应头保留 `x-litellm-semantic-filter(-tools)` |
| managed_files [ENT] | 统一文件 id、归属校验、按 deployment 映射 provider 文件 id、Vertex base64 转换 | §8.18 托管资源 | `managed_resources`；核心（§8.17.2，不受控） |
| managed_vector_stores [ENT] | 跨 `target_model_names` 的统一 vector store id | §8.18 托管资源 | 同上，核心（§8.17.2，不受控） |

##### A.3.3.1 限流器统一（三代 → §8.2）

**统一语义**（§8.2 已定，此处补全与旧代的对照）：

| 维度 | v1 | v3 | 新（§8.2） |
|---|---|---|---|
| 窗口 | 本地时区日历分钟（`%Y-%m-%d-%H-%M`） | 首次命中开窗、长度 `LITELLM_RATE_LIMIT_WINDOW_SIZE`（默认 60s）的翻转窗口 | 滑动窗口计数器（当前与上一子窗口加权），时间取 Redis `TIME`；`tpd` 为 UTC 日历日 |
| 原子性 | 读改写 + 异步写 Redis，跨实例竞态 | Lua 全有或全无 | 每作用域一个 Lua，跨作用域失败补偿 |
| TPM 计量 | 调用后计 `total_tokens`，准入时只比较 `current < limit` | 默认准入时预占 `input + 输出预算`，结算差额；`token_rate_limit_type` input/output/total，扣除 cached tokens | 准入时预占完整输入与受限输出（n>1 按倍数），结算差额；作用域配置 `input/output/total`（默认 total）；cached tokens 计入 `cache_read` 字段，`input` 口径是否包含 cache_read 由作用域配置 `count_cache_read`（默认 false，对等 v3） |
| 输出预算 | 无 | `max_tokens`，否则 key/team 声明值，否则 `min(1024, 0.25 × 最小 TPM)`；可能改写请求的 `max_tokens` | 与 §8.2 硬预算的"受限输出"一致：缺省 `max_tokens` 时网关注入 `default_max_output_tokens`（model group 配置）并实际传给上游；不再按 TPM 比例推导（**差异**，用例 D-T3） |
| 并发 | 混在分钟桶，每分钟"重置" | ZSET 许可，TTL 1h，多点释放 | 独立 request token + TTL，TTL/3 续约（§8.2） |
| 作用域 | key、model_per_key、user、team、customer、global | 另有 team_member、org、model_per_org/team/project、PTU、project ITPM/OTPM、tag、agent、agent_session、MCP、batch TPD/enqueued | `{key, team, membership, org, end_user, tag*}` + 本节新增 `project`、`model_group`（按 key/team/org/project 的模型级限额）、`agent_session`、`mcp_server`、`enqueued_tokens`；`global_max_parallel_requests` → 实例级入站并发上限（§4.1） |
| `dynamic` 限额类型 | 无 | key 的 `rpm/tpm_limit_type = dynamic`：仅当模型最近有失败时执行 | 保留：作用域限额的 `enforce = always \| on_upstream_pressure`，压力信号取 §8.3 的 `hs:{deployment}` 失败计数（阈值默认每分钟 1 次） |
| Redis 故障 | DualCache 内部处理 | 退化为内存窗口，或 `fail_closed_rate_limit_enforcement` 时 503 | §8.2：限流可 `fail_open`（按实例数估算份额）或默认 fail_closed 503；并发默认 fail_closed |
| 429 响应体 | `LiteLLM Rate Limit Handler for rate limit type = key. …` | `Rate limit exceeded for api_key: {hash}. Limit type: requests. Current limit: L, Remaining: R. Limit resets at: … UTC` | OpenAI 格式 `{"error":{"type":"rate_limit_error","code":"rate_limited","message":"Rate limit exceeded for {scope_type}: {scope_ref}. Limit type: {requests\|tokens\|concurrency}. Current limit: L, Remaining: R. Limit resets at: … UTC","scope":{"type","id"}}}`（沿用 v3 文本以兼容依赖消息解析的客户端；`scope_type` 用与响应头相同的 v3 名（`api_key`、`organization`、`team_member`…，模型级作用域为 `model_per_<v3>` 并附 `on <resource>`）；`scope_ref` 用 key_id 而非 hash；**实现期回写（P3，E-T24-1）**：`code` 为 `rate_limited`（限额为 0 时 `limit_is_zero`），不再用 `rate_limit_exceeded`，后者是旧 Python 实现体内的状态字符串，若要在 OpenAI 线上与旧值对等，只在 `AdmissionFailure::code()` 一处修改） |
| 429 头 | `retry-after`（到分钟边界的秒数，浮点） | `retry-after` = 整个窗口长度、`rate_limit_type`、`reset_at` | `retry-after` = 滑动窗口下可再次准入的最早秒数（整数，向上取整）；保留 `rate_limit_type`、`reset_at`（真实恢复时间） |
| 成功响应头 | 仅 key：`x-ratelimit-{remaining,limit}-{requests,tokens}` | 每描述符 `x-ratelimit-{descriptor}-{remaining,limit}-{type}` | 两者都输出：通用 `x-ratelimit-{remaining,limit}-{requests,tokens}` 取各作用域中最紧的一个；逐作用域头 `x-ratelimit-{scope_type}-{remaining,limit}-{type}`（v3 名称：`api_key`、`team`、`user`、`end_user`、`team_member`…，新 scope_type 到 v3 名称的映射表固定）；可按部署关闭逐作用域头 |
| PTU | 无 | 估算超过 team PTU 份额 → 400 | 保留，400 `request_exceeds_ptu_share` |
| 优先级（dynamic） | 剩余容量 ÷ 活跃 key 数 × 权重；仅可用量 = 0 时拒绝 | 优先级池；饱和度 ≥ 0.50 时执行池限额；默认池权重 0.25；权重和 > 1 时归一化 | 采用 v3 语义：model group 级 `priority_reservation{priority → 份额}`、`default_priority`（0.25）、`saturation_threshold`（0.50）；优先级来源 team 优先于 key，也可由请求头 `x-litellm-priority` 在 key 允许的集合内降级（不可升级）；饱和度取 model group 的 rpm/tpm 滑动窗口占用；v1 的"按活跃 key 均分"不保留（**差异**，用例 D-P1） |

**行为差异验收用例**（进入 §11 测试矩阵；"旧"列给出旧代的可观测行为，"新"列为期望；每条用例用真实 Redis 与 PG 运行）：

| 编号 | 场景 | v1 | v3 / dynamic v3 | 新期望 |
|---|---|---|---|---|
| D-W1 | rpm=10，第 0:59 秒发 10 个，第 1:01 秒再发 10 个 | 全部通过（分钟边界重置） | 取决于首次命中时间：若窗口在 0:30 开启，1:01 时被拒 | 1:01 的第 1 个起按滑动加权计数，约 `10 × (1 − 1/60)` 已占用，拒绝；`retry-after` 为整数秒 |
| D-W2 | 实例时区为 UTC+8 与 UTC 混部 | 分钟键不同，计数分裂 | 不受影响 | 不受影响（Redis `TIME`） |
| D-A1 | 2 个实例同时各发 rpm 限额的请求 | 可超发（读改写竞态） | 精确 | 精确，超发数 = 0 |
| D-T1 | tpm=1000，单请求输入 900、max_tokens 500 | 准入（current 0 < 1000），调用后计 1400，后续请求被拒直到下一分钟 | 预占 1400 > 1000 → 429 | 429（预占完整输入 + 受限输出） |
| D-T2 | `token_rate_limit_type = input`，输入 1000 其中 cached 800 | 计 total | 计 200（扣 cached） | `count_cache_read=false` 时计 200；`true` 时计 1000 |
| D-T3 | 未设 max_tokens，最小 TPM 2000 | 不预占 | 输出预算 `min(1024, 500)` = 500，并可能把请求 max_tokens 改为 500 | 注入 model group 的 `default_max_output_tokens`（显式配置，不随 TPM 变化）；未配置时按 §8.2 的上下文容量上界 |
| D-T4 | 流式请求客户端中途断开 | 不计 token（日志事件可能缺失） | 按恢复的部分用量结算或退还预占 | 按 `PartialEvidence` 结算（§8.7.1），差额回调到预占窗口 |
| D-T5 | 客户端 `max_tokens` 超过模型上下文容量 | 原值透传给上游（上游报错或按其规则截断） | 同左 | 发往上游的 `max_tokens` 一律用收紧后的输出上界（`AdmissionService::max_output`，按 spec 的 `output_cap_param` 改名），被收紧时写 trace `litellm.output_cap_tightened = true`（**实现期回写 P3，D7、E-T21-5**；§8.2 要求输出限制必须是上游实际执行的值，上界所用的值与发送的值一致，这是与旧系统的有意差异） |
| D-C1 | max_parallel=2，单个流持续 3 分钟 | 每分钟桶重置，第 2 分钟可再进 2 个（并发实际达 4） | 正确限制为 2 | 正确限制为 2；许可续约 |
| D-C2 | 请求被 rpm 拒绝 | 计数已在本地增加 | 窗口计数已增加（批脚本先增后查），不回滚；不占并发许可 | 被拒请求不计入任何作用域（补偿脚本回滚已成功作用域），不占许可 |
| D-C3 | 进程崩溃，许可未释放 | 下一分钟自动消失 | 3600s 后过期 | TTL（默认 3× 续约间隔）后过期 |
| D-Z1 | 某作用域限额为 0 | 429 "Max parallel request limit reached" | 无特殊处理（0 即全部拒绝） | 限额 0 = 拒绝全部，错误 `limit_is_zero`，便于区分配置封禁 |
| D-R1 | Redis 不可用，未配置 fail_closed | 视 DualCache 行为放行 | 退化为单实例内存窗口（总量约为实例数倍） | 默认 fail_closed 503；显式 `fail_open` 时按 `limit ÷ 实例数` 估算并告警 |
| D-H1 | 成功响应头 | `x-ratelimit-remaining-requests`（key） | `x-ratelimit-api_key-remaining-requests` 等 | 两类头均输出（见上表）；通用 `x-ratelimit-reset-requests/tokens` 的值为最紧作用域的剩余毫秒数加 `ms` 后缀（如 `1500ms`）；同名逐作用域头（如多个 tag）只输出最紧的一个 |
| D-H2 | 429 的 `retry-after` | 到分钟边界的浮点秒 | 恒为窗口长度 | 真实最早可准入秒数（整数） |
| D-P1 | dynamic：模型 tpm 1000，3 个无优先级 key 同时活跃，已用 400 | 每 key 可用 `(1000−400)/3 = 200`，可用量为 0 才拒绝 | 默认池 = 250；饱和度 40% < 50%，不执行池限额，可用到 1000 | 同 v3 |
| D-P2 | dynamic：饱和度 60%，prio "high" 份额 0.9，默认 0.25，和 > 1 | 无归一化 | 归一化为 0.78 / 0.22 | 同 v3（归一化） |
| D-P3 | 优先级同时出现在 team 与 key | 只看 key | team 优先 | team 优先；请求头只能降级 |
| D-P4 | 无 license 配置 priority_reservation | 记录 "PREMIUM FEATURE"，权重 1 | 同左 | `priority_reservation`；未授权时新建与扩大配置被拒（管理 API 403），已有配置按 §8.17.4 表 C 的 `skip_with_alert` 退回公平份额并告警，不静默降级。**实现期回写（P6 Task 30、31，D25、E-T30-1）**：运行时门控已接入准入，`Gate::runtime` 是同步函数，不 `await`；`AdmissionParts.gate` 为 `Arc<dyn RuntimeGate>`（请求路径专用的窄 trait），`AdmissionService` 的泛型参数不变。`priority_scope` 改取 `&dyn RuntimeGate`，只在该 group 的容量已知、份额真会被执行时才查门控，所以没有容量的 group 不产生 `license_feature_skipped` 告警与计数；`Skip` 与 `Block` 都按未授权处理（该特性的行为是 `skip_with_alert`，实际只会是 `Skip`），告警按每 `(feature, group)` 每小时去重。写入侧由 `Gate::check_write` 门控，model group `admission` 的管理写入在 P10 的 model group 写用例中接入 |
| D-B1 | 按模型预算 `budget_duration = 30d`，第 5 天首次花费 | 窗口从第 5 天起 30 天 | — | 按 UTC 日历周期（`30d` 解释为自然月），从准入时所在周期计 |
| D-B2 | 按模型预算剩余 0.01，请求上界 0.05 | 准入（spend < max），事后超支 | — | 402（预占失败） |
| D-S1 | session 预算剩余 0.01，请求上界 0.05 | 准入后超支 | — | 402 `session_budget_exceeded` |
| D-I1 | 两个不同组织的请求使用相同 session_id，max_iterations=3 | 共享计数，第 4 次（任一租户）被拒 | 同左 | 计数按组织隔离 |
| D-PTU1 | 估算超过 team PTU 份额 | 无 | 400 | 400 `request_exceeds_ptu_share` |
| D-BT1 | batch 文件 100 行、总 token 50k，key tpd=40k | 无 | 429 "Batch rate limit exceeded … TPD" | 429，`rate_limit_type=tokens`，作用域 `tpd` |
| D-BT2 | batch 进入 expired 状态 | — | 退还 enqueued tokens | 同一结算事务释放 |

**用例 id 与状态（实现期回写，P2，计划 Task 18、21、E-T18-1、E-T21-1、D1）**：用例 id 均为 `infra_redis::limiter_diff::<id>`，在真实 Redis（与需要时的真实 PG）上运行；准入编排层的具名用例（`app::admission::*`，Task 21）在括号中列出。"已验收"表示该行的新期望（含 P2 决定的错误码，`AdmissionFailure::code()` 是 P3 错误码的唯一来源）被完整断言；"实现中"表示限流/账本语义与错误类别已验收，括号内是剩余部分及其所属阶段——主要是 HTTP 状态码（503/402/400/429）与响应头（`retry-after`、`reset_at`、`x-ratelimit-*`）的写出，它们在 P3 推理端点上验收（D1：P2 产出 domain 值 `RateLimitHeaders` 与 429 文本）。**P3 回写（Task 24）**：D-W1、D-T1、D-R1、D-H1、D-H2、D-B2、D-PTU1 的 HTTP 写出已由 `api_http::admission_http::*` 验收，改记"已验收"；D-S1 仍归 P9，D-P4 已由 P6 验收，D-BT1、D-BT2 归 P4。

| 编号 | 用例 id | 状态 |
|---|---|---|
| D-W1 | `d_w1` | 已验收（P3 Task 24：HTTP 写出经 `api_http::admission_http::d_w1_the_sliding_window_refuses_across_the_boundary`；滑动窗口拒绝与整数 `retry_after` 已验收，准入编排的 `reset_at` 见 `app::admission::e2e::zero_limit_and_reset_at_are_reported`） |
| D-W2 | `d_w2` | 已验收（窗口与 tpd 日期只取 Redis `TIME`，含结算，`infra_redis::limiter::settle_takes_window_and_day_from_redis_time`） |
| D-A1 | `d_a1` | 已验收 |
| D-T1 | `d_t1` | 已验收（P3 Task 24：429 的 HTTP 写出经 `api_http::admission_http::d_t1_the_reservation_of_input_and_output_is_refused_up_front`；预占完整输入 + 受限输出的拒绝与 `rate_limited` 错误码已验收，`app::admission::failure_categories_for_p3`） |
| D-T2 | `d_t2` | 已验收 |
| D-T3 | `d_t3` | 已验收（输出上界链为 domain `cost::bound::output_cap`，结果收紧到上下文容量；准入编排经 `AdmissionService::max_output` 消费，`app::admission::e2e::output_cap_follows_the_d_t3_chain`；发往上游的 `max_tokens` 取值由 P3 parity 用例决定，E-T21-5） |
| D-T4 | `d_t4` | 已验收 |
| D-T5 | `chat_max_tokens_above_capacity_is_tightened` | 已验收（P3：`app::inference::pipeline::chat_max_tokens_above_capacity_is_tightened` 记录与旧系统（原值透传）的差异；编号沿用 D-T 系列的下一个，计划原文写作"增 D-T4 行"，与已有的 D-T4（流式中途断开）重名） |
| D-C1 | `d_c1` | 已验收 |
| D-C2 | `d_c2` | 已验收 |
| D-C3 | `d_c3` | 已验收 |
| D-Z1 | `d_z1` | 已验收（`limit_is_zero` 判定，以及准入编排给出 `code = limit_is_zero`、无 `retry_after`/`reset_at`：`app::admission::e2e::zero_limit_and_reset_at_are_reported`） |
| D-R1 | `d_r1` | 已验收（P3：`[ratelimit] fail_open` 接线与 503 的 HTTP 写出经 `api_http::admission_http::d_r1_a_redis_outage_is_a_503_by_default`、`d_r1_fail_open_serves_from_the_instance_window`；fail_closed 503 类别、`fail_open` 份额与 `ratelimit_degraded` 告警已验收，`app::admission::e2e::redis_outage_fails_closed_or_degrades_with_an_alert`） |
| D-H1 | `d_h1` | 已验收（P3 Task 24：响应头的 HTTP 写出经 `api_http::admission_http::d_h1_success_headers_carry_the_tightest_scope_and_every_scope`；domain 头值与准入编排返回的头已验收，`app::admission::e2e::zero_limit_and_reset_at_are_reported`） |
| D-H2 | `d_h2` | 已验收（P3 Task 24：`retry-after`、`reset_at` 头的 HTTP 写出经 `api_http::admission_http::d_h2_retry_after_is_the_real_earliest_second`；真实最早可准入秒数与 `reset_at = 拒绝时刻 + retry_after` 已验收，`app::admission::e2e::zero_limit_and_reset_at_are_reported`） |
| D-P1 | `d_p1` | 已验收（group 容量为 domain `admission::priority::group_capacity`；准入编排执行份额：`app::admission::e2e::ptu_and_priority_shares_are_enforced_by_admission`） |
| D-P2 | `d_p2` | 已验收 |
| D-P3 | `d_p3` | 已验收（team class 优先、key class 经 Principal 传入：`app::admission::e2e::low_class_key_cannot_use_the_default_share`；请求头的解析在 P3，E-T21-4） |
| D-P4 | `app::admission::d_p4_*`、`app::license::runtime_block_and_skip_responses_and_dedup` | 已验收（P6 Task 30，运行时 `skip_with_alert` 与去重告警；Task 31 的 `license_evaluation` 步骤使生产的 `LicenseHandle` 有写入端，回归 `server::p6_wiring::license_evaluation_publishes_into_the_runtime_handle`；model group `admission` 的管理写入门控归 P10） |
| D-B1 | `d_b1` | 已验收 |
| D-B2 | `d_b2` | 已验收（P3 Task 24：402 的 HTTP 写出经 `api_http::admission_http::d_b2_a_bound_above_the_remaining_budget_is_a_402`，`budget_exceeded` 与 `cost_unbounded` 以 code 区分；预占失败、`budget_exceeded` 错误码与 Redis 补偿已验收，`app::admission::e2e::budget_rejection_compensates_redis`） |
| D-S1 | `d_s1` | 实现中（P9：错误码 `session_budget_exceeded` 与 session 作用域来源——P2 对 `agent_session` 预算拒绝给出通用的 `budget_exceeded`；P3：402 的 HTTP 写出；`agent_session` 预占失败已验收） |
| D-I1 | `d_i1` | 已验收 |
| D-PTU1 | `d_ptu1` | 已验收（P3 Task 24：400 的 HTTP 写出经 `api_http::admission_http::d_ptu1_an_estimate_above_the_ptu_share_is_a_400`；份额判定、PTU 容量与 `request_exceeds_ptu_share` 错误码已验收，`app::admission::e2e::ptu_and_priority_shares_are_enforced_by_admission`、`app::admission::failure_categories_for_p3`） |
| D-BT1 | — | 归 P4（batch 文件解析与 tpd 预占；P2 交付 `enqueued_tokens` 作用域与 tpd 原语） |
| D-BT2 | — | 归 P4（作业终态结算事务中释放 `enqueued_tokens`） |

#### A.3.4 缓存后端（8）

local、redis（含 cluster、节点隔离、batch）、redis-semantic、valkey-semantic、qdrant-semantic、s3、gcs、azure-blob；另有 DualCache、affinity cache、prompt caching cache。Rust 归属 `infra-cache-*`（§8.5）。

**状态（实现期回写，P3，计划 D16、D41、Task 14、19）**：P3 验收 local（`infra-cache-memory`，L1，moka 字节加权，LRU 淘汰）与 redis（`infra-redis` 的 L2，值为 team 级 DEK 加密的密文，`cache_get.lua` 返回剩余 TTL）两个后端，用例 `infra_cache::*`（Task 14）与 `app::cache::*`（Task 19，含逐次授权、缓存键与 L2 到 L1 提升）；缓存的授权与键规则见 §8.5 的 P3 回写。redis 的 cluster、节点隔离与 batch 变体、语义缓存（redis、valkey、qdrant）与对象存储缓存（s3、gcs、azure-blob）不在 P3。DualCache 在 P3 以 L1 加 L2 的组合实现，affinity cache 由 `HealthStore` 的亲和映射承担（A.3.6），prompt caching cache 由 `prompt_prefix` 亲和承担。

#### A.3.5 Secret / 密钥管理（9）

google_kms、azure_key_vault、aws_secret_manager（v1/v2）、google_secret_manager、hashicorp_vault、cyberark、local、aws_kms、custom；另有 Azure AD token provider、RDS IAM token。Rust 归属 `infra-secrets`（§8.13）。

**状态（实现期回写，P1，计划 D18、D31）**：核心退出与 A.3.5 验收分两层。需要真实凭证或实例的后端（云 KMS 与 Secret Manager、Vault、CyberArk、云凭证链）只有在凭证到位后以 `LITELLM_TEST_MODE=release` 通过对应 live 用例才记"已验收"；此前其实现与本地可证的用例已落地，但状态保持"实现中"，在 P12 对等门禁前补齐。云后端的 secret 引用语法与 `credential` 校验见计划 Task 3，后端配置里的凭证引用只接受 `secret://env/<VAR>`。

| 项 | Rust 实现（crate::模块） | 验收用例（`infra_secrets` / `infra_cloud_auth`） | 状态 |
|---|---|---|---|
| local | `infra-secrets` env 后端：`secret://env/<VAR>`（空值判 `Malformed`，缓存上限 4096） | `infra_secrets` 的 env 与解析器用例（Task 13，无需外部凭证） | 已验收 |
| custom | 无 | 无 | 不适用（旧系统的用户 Python secret manager 类：§2.4 不执行用户 Python，设计 ADR-031 以 webhook 与 CEL 取代用户代码；secret 读取在启动关键路径上，不提供 webhook 形式的 secret 后端） |
| aws_secret_manager（v1/v2） | `infra-secrets` aws-sm 后端（经 `infra-http`，`BackendOverrides` 单独的 aws_sm 端点，仅供测试与 VPC 端点，不可经配置到达） | Task 16 的 hermetic 用例已通过；live 用例待凭证 | 实现中 |
| aws_kms | `infra-secrets` aws-kms 后端（同上，单独的 aws_kms 端点） | 同上 | 实现中 |
| google_secret_manager | `infra-secrets` gcp-sm 后端 | 同上 | 实现中 |
| google_kms | `infra-secrets` gcp-kms 后端 | 同上 | 实现中 |
| azure_key_vault | `infra-secrets` azure-kv 后端（`BackendOverrides` 以 vault 名映射覆盖 URL，未映射的 vault 走默认 URL） | 同上 | 实现中 |
| hashicorp_vault | `infra-secrets` vault 后端（Token、AppRole、TLS 证书登录；AppRole 与证书登录读取遇 403 时作废会话令牌并重新登录一次） | Task 17 的 hermetic 用例已通过；live（含 mTLS 证书登录）待实例与凭证 | 实现中 |
| cyberark | `infra-secrets` cyberark（Conjur）后端 | 同上 | 实现中 |
| Azure AD token provider | `infra-cloud-auth` Azure 凭证链（环境变量服务主体 → workload identity → managed identity；不调用 `az`/`azd`） | Task 12；live 用例待凭证 | 实现中 |
| RDS IAM token | `infra-cloud-auth` `rds::generate_auth_token`（区域限 `^[a-z0-9-]{1,32}$`） | Task 12；live 用例待凭证 | 实现中 |

#### A.3.6 路由

| 类别 | 项 |
|---|---|
| 命名策略（6 + 默认） | simple-shuffle（默认）、least-busy、latency-based-routing、cost-based-routing、usage-based-routing、usage-based-routing-v2、provider-budget-routing |
| 策略实现文件 | tag_based_routing、budget_limiter、savings_baseline、lar1_routing（§8.24.6） |
| 智能路由（4） | auto_router、complexity_router、adaptive_router、quality_router |
| 预检（7） | continuation_prefill、deployment_affinity、encrypted_content_affinity、io_token_rate_limit、model_rate_limit、prompt_caching_deployment、responses_api_deployment |
| 其他 | request_priority（§8.24.8）、kubernetes_pod_discovery（§8.14.1）、search_api_router、endpoint_eligibility、fallback 事件、health state、response headers、deployment metrics |

Rust 归属 `app::router`（§8.3）与 `app::router::smart`（§8.24）。

**continuation_prefill（实现期回写，P3 Task 22b，D46）**：参考系统只在 Router 级 `enable_mid_stream_fallback_continuation`（默认关）下走跨组 fallback 路径续写；本系统改为 group 级 `mid_stream_continuation`（默认关），先试同组其余 deployment、再走 fallback 链，与本系统 retry → fallback 的单一 attempt 循环一致。资格规则在 domain `router::continuation::eligible`，拼接在 `app::inference::continuation`（`Seam`、`Join`）。续写拼接的响应不写缓存（来源跨两个 deployment，不满足 §8.5 的单一来源授权记录）。

**阶段归属（实现期回写，P3，计划 D16、D43、P-18、E-T22b-1）** **[设计方决定]**：P3 实现 6 个命名策略（simple-shuffle、least-busy、latency-based-routing、cost-based-routing、usage-based-routing 的 v1 与 v2）、tag_based_routing、deployment_affinity、encrypted_content_affinity、prompt_caching_deployment（`prompt_prefix` 亲和）、endpoint_eligibility（协议过滤）、io_token_rate_limit 与 model_rate_limit（P2 已交付）、kubernetes_pod_discovery（§8.14.1）、fallback 事件、health state、response headers、deployment metrics；`usage_based` 的 rpm 与 tpm 容量过滤在 P3，`budget_window` 与 provider 预算归 P9。provider-budget-routing、budget_limiter、savings_baseline、lar1_routing、request_priority 排队、search_api_router 归 P9；responses_api_deployment 归 P4；auto_router 等智能路由归 P9。**continuation_prefill 归 P3**（[用户决定] "P3 就实现"，P-18），用例 id 为 `domain::router::continuation::*`、`app::inference::continuation::*`（Task 22b）与 `e2e::recorded::streaming::mid_stream_continuation_*`（Task 42，真实字节的端到端属 live 欠账，E-LIVE-1）；与参考仅走 fallback 的差异是本系统先试同组其余 deployment，再走 fallback 链；续写受剩余 `request_budget` 约束，次数有上限（默认 2）；Responses 客户端协议部分随 `/v1/responses` 归 P4。状态保持"实现中"，直到上述录制验收完成。

#### A.3.7 鉴权与身份

master key、virtual key、JWT（含 JWT→key 映射）、OAuth2（introspection 与 oauth2-proxy）、SSO（Google、Microsoft、Generic OIDC，含 Okta/Keycloak）、SAML、SCIM v2、custom auth、custom SSO handler [ENT]（旧 `custom_ui_sso_hook`，由 `custom_sso_webhook` 取代，§8.21.8）、IP 白名单与 trusted proxy、登录限流、密码策略、RBAC 与 route checks、team grants、MCP idp token exchange 与 bridge token、agent subject enrollment、CLI 登录（§8.27.1）。Rust 归属 `app::identity`（§8.21、§8.10.12）。

**状态（实现期回写，P2，计划 Task 16、19，D17、D18、D29、D35、E-T19-1 至 E-T19-6）**：

| 项 | Rust 实现 | 验收用例 | 状态 |
|---|---|---|---|
| virtual key | `app::auth`（`Authenticator`：key 格式与 hash、唯一索引查找与常量时间比较、Principal 组装与按组织失效、负缓存、IP/前缀失败限速与 Redis 故障时的本地计数、推理 scope 检查）；`app::admin::keys`（签发、轮换、待领取、领取、吊销、封禁、幂等） | `app::auth::*`（Task 19）、`app::keys::*`（Task 16） | 已验收（Bearer / `x-api-key` / `x-litellm-api-key` 头的 HTTP 提取在 P3 推理端点接入同一 `Authenticator`） |
| master key | `app::auth` 的 bootstrap（`bootstrap_state` 单行、advisory lock）与 break-glass 管理认证（≥ 32 字符、受 IP 限速、推理入口从不比较） | `app::auth::{bootstrap_once_then_master_key_is_break_glass_only, concurrent_bootstraps_conflict, master_key_guessing_is_throttled_and_not_an_oracle}` | 实现中（用例层已验收；`POST /admin/v1/bootstrap` 已由 P6 Task 29 落地并经 Task 31 接入 server，管理路由的其余部分在 P10） |
| SAML 加密断言（EncryptedAssertion） | **不实现（V1）**：收到加密断言时在预检阶段明确拒绝，返回清晰错误，不尝试解密、不使用 SP 私钥参与解密；使用加密断言的 IdP 需在 IdP 侧改为只签名不加密，SAML provider 配置页提示（`adr_034`，§8.21.4） | `infra_identity::saml::encrypted_assertion_is_rejected_without_decrypting`（Task 21，拒绝路径的用例，不是解密能力的验收） | **已知缺口**（与"全量对等"的一处有意偏离）：原因是 RUSTSEC-2023-0071（Marvin）无补丁；重新启用条件为 Marvin 有补丁或有经测试的常量时间 RSA-OAEP 解密实现，并需新 ADR |
| SSO（OIDC：Google、Microsoft、Generic） | `infra-identity::oidc`（授权码、PKCE S256、id_token 校验、Graph 组）、`infra-identity/src/jwks.rs`（JWS 验签唯一实现）与 `jwks_cache.rs`；`app::identity::sso`（`oidc_start`、回调）与 `resolve_login` | `infra_identity::oidc::*`、`infra_identity::jwt::*`、`app::identity::sso::*`、`app::identity::login::*`（Task 19、20） | 实现中（用例层已验收；`/auth/v1/oidc/*` 路由与用例已在 Task 28 落地并经 Task 31 接入 server，Keycloak 与 Entra live 用例按 E-LIVE-1 跳过，真实 IdP 的端到端是欠账，因此保持"实现中"） |
| SAML 2.0（签名断言） | `infra-identity::saml`（`guard` 预检、`verifier` 包装 `bergshamra`、`assertion` 响应检查、`metadata`、`request` AuthnRequest）；`app::identity::sso`（`saml_start`、`saml_acs`、`saml_metadata`） | `infra_identity::saml::*`、`app::identity::sso::*`（Task 21，含 XSW1 至 XSW8 与结构、预检、算法、重放、绑定用例） | 实现中（用例层已验收；`/auth/v1/saml/*` 路由与用例已在 Task 28 落地（由纯 Rust 测试 IdP 驱动 SAML 浏览器流）并经 Task 31 接入 server；Keycloak 响应样本与 xmlsec1 交叉验证作业尚未真实运行，依赖审计不完整，均登记为 live 验收欠账） |
| JWT、JWT→key 映射、OAuth2 introspection | `infra-identity::{jwt, introspection}`；`app::identity::bearer`（`TokenAuth`、判决缓存）与 `ApiAuthenticator::with_bearer` | `infra_identity::jwt::*`、`app::identity::api_auth::*`（Task 23） | 实现中（用例层已验收，Task 31 已把 `JwtVerifier`、`HttpIntrospector` 与认证链接入 server，推理与管理面共用同一个 `Arc<Api>`；Keycloak 用例按 E-LIVE-1 跳过） |
| SCIM v2 | `app::identity::scim`（`ScimFlows`、Group↔team、熔断与影子模式、席位硬拒绝）、`infra-postgres` 的 `ScimRepo`；`api-http::scim` 路由；管理面 `scim-tokens`（含 `rotate`）、`scim-guard`、`scim-group-links` | `app::identity::scim::*`、`infra_postgres::scim::*`、`http_identity::{scim, admin_scim}`（含录制回放驱动 `okta_sample`、`entra_sample`，E-T30-5） | 已验收（Okta 与 Entra 的真实录制仍是用户环境欠账，驱动已就绪，`<vendor>_recorded` 目录存在即追加回放） |
| 本地账户、会话、CSRF、登录限流 | `app::identity::{local, sessions}`（argon2id、密码策略、HIBP、`ConfiguredThrottle`）；`infra-redis` 的 `RedisSessionStore`、`RedisFlowStore`、`RedisLoginThrottle`；`api-http` 的 `/auth/v1/local/*`、`/auth/v1/logout`、`/admin/v1/{me, me/password, sessions}` | `app::identity::local::*`、`infra_redis::sessions::*`、`http_identity::{auth_v1, admin_identity}` | 已验收 |
| custom auth webhook、custom SSO webhook、oauth2-proxy 可信头 | `infra-identity::webhook`（回复签名绑定请求，E-T24-1）、`app::identity::api_auth`；可信头与 webhook 头名称由 `AuthHeaderNames`（来自 `IdentityDirectory`）给出 | `infra_identity::webhook::*`、`app::identity::api_auth::*` | 实现中（推理路径已验收；管理面 `AdminAuth` 没有接入头名称，可信头与 webhook 认证只在推理路径生效，登记给 P6 Task 33 的审计与 P10，§8.21.14） |
| 其余各项 | — | — | 按路线图"设计 ↔ 计划对照表"§A.3.7 行（SSO/SAML/SCIM/JWT/OAuth2 在 P6）及各项所在设计节的阶段验收 |

#### A.3.8 告警

告警类型（27）：llm_exceptions、llm_too_slow、llm_requests_hanging、budget_alerts、spend_reports、failed_tracking_spend、user_spend_thresholds、user_spend_anomalies、db_exceptions、daily_reports、cooldown_deployment、new_model_added、model_deprecation_warnings、outage_alerts、region_outage_alerts、fallback_reports、new_virtual_key_created、virtual_key_updated、virtual_key_deleted、new_team_created、team_updated、team_deleted、new_internal_user_created、internal_user_updated、internal_user_deleted、mcp_tool_description_blocked、mcp_pinned_tools_changed。

另有新系统必须新增的运维告警（`ops_*` 组）：`integration_misconfigured`、`integration_stalled`、`guardrail_unavailable`、`license_expiring`、`license_grace`、`license_over_limit`、`license_lapsed`、`license_clock_rollback`、`license_feature_blocked`、`scim_change_guard_tripped`、`request_log_write_failing`、`break_glass_used`、`job_failed`、`kek_rotation_blocked`、`uncertain_backlog`（§8.22.2）。

**授权与 SCIM 告警类型的状态（实现期回写，P6 Task 12 至 15、26、30，D33、E-T12-1、E-T13-1）**：授权类告警在业务事务或选主任务事务内作为 `event_outbox` 事件产生（`kind = license`，`metadata.alert_type` 为下列名字，`dedup_key` 见 §8.17.10 与 §8.17.12），SCIM 熔断告警 `scim_change_guard_tripped` 的 `kind = identity`；路由、静默与投递在 P8。P6 实际产生的授权类型为 `license_expiring`、`license_grace`、`license_over_limit`、`license_lapsed`、`license_clock_rollback`、`license_feature_blocked`，以及两个设计原清单之外的类型：`license_feature_skipped`（`skip_with_alert` 特性在运行时被跳过，与 `license_feature_blocked` 同样按 `(feature, scope)` 与 UTC 小时去重）与 `license_usage_drift`（每日对账发现 `license_usage` 与实际计数不一致，`dedup_key = license_usage_drift:<counter>:<UTC 日期>`），二者在 P8 并入 `AlertType` 的 `ops_*` 组。

渠道：Slack、MS Teams、webhook（全部告警类型）、SMTP 预算告警邮件为开源路径，不受授权控制；事件邮件（邀请、key 创建与轮换、预算模板邮件，SMTP/SendGrid/Resend）与 PagerDuty 为 [ENT]，由 `email_events`、`email_providers`、`pagerduty` 授权特性控制（§8.22.3、§8.22.5）。按 §8.22.2 与 §8.22.3 逐项验收，Rust 归属 `app::alerting`（§8.22）。

#### A.3.9 平台功能

prompt 管理（registry、dotprompt、GitLab、Bitbucket、自定义）、策略引擎（registry、matcher、resolver、validator、pipeline executor、attachments）、decisions、skills、memory、harness 与 sandbox（Claude Code、Codex、OpenCode、pi、Deep Agents、Tool Loop；docker/local sandbox，另有 e2b、opensandbox provider）、A2A 协议、agent registry（kill switch、managed identity、Databricks OAuth）、RAG、search tools、vector stores 与 vector store files、managed files 与 batches [ENT 部分]、压缩（compression、native compaction）、response polling、telemetry、lens、workflows、Claude Code 插件市场（ROI calculator 已于参考源退役，不适用，§8.23.15）、公共目录、fallback 管理、beta header 目录、subscription accounts、UI 插件、compliance、onboarding、Moyai。逐项设计与 Rust 归属见 §8.23（原需确认项已在 §8.23.3、§8.23.12–§8.23.14、§8.23.20–§8.23.25 中核实）。

#### A.3.10 定时任务（22）

旧系统的调度器为 APScheduler（`P/proxy_server.py:11278-11747`），多数任务用 Redis pod lock 保证单 pod 执行。新系统统一由 §8.16 的 `JobScheduler` 管理（PG advisory lock 加 `leader_epoch`）。"每实例"表示不选主、各实例各自执行的本地循环。

**A.3.10 所列 22 个任务**

| # | 旧任务（位置、周期） | 旧行为 | 新映射 |
|---|---|---|---|
| 1 | `refresh_model_info`（`proxy_server.py:1851-1865`，300s） | 刷新 openai-like provider 的远程模型信息缓存（router 内存） | **每实例**任务"上游模型信息刷新"：周期 300s，只作用于声明了 `remote_model_info` 的 openai_compat deployment，结果进入实例内缓存，不写 DB。`disable_model_info_refresh` 对应部署配置开关 |
| 2 | `SpendLogCleanup.cleanup_spend_logs_by_size`（`spend_log_cleanup.py:1431`，默认 1d） | 按总大小裁剪 spend logs | §8.16 "分区清理"的扩展：保留期之外，可选 `spend_events_max_bytes`。超出时按月 DETACH+DROP 最旧分区，直到不超出（**[设计方决定]** 粒度为分区，不做行级删除；跳过有未决 operation 的分区） |
| 3 | `cleanup_old_spend_logs`（cron 或 1d） | 按保留期删除 spend logs 及其索引、健康检查、tag spend、autorouter rollup 等 | §8.16 "分区清理"（spend_events）加"导出产物清理"日任务（健康检查记录、autorouter baseline、telemetry 报告、smart router rollup 的保留期清理）。`spend_rollups` 与 `daily_*` 聚合永久保留（可配） |
| 4 | `reset_budget`（约 600s） | 按 `budget_reset_at` 清零 key、user、team 等实体的 spend，并重置预算窗口 | **不适用**：预算周期是日历对齐的周期 ID（§6.1），新周期自动产生新的 `budget_accounts` 行，不需要重置。provider/deployment 的滚动窗口由 Redis 键的 TTL 自然过期（8.24.8） |
| 5 | `_scheduled_fallback_stats`（每日 9:00 洛杉矶时间，查询 Prometheus） | 从 Prometheus 查询 fallback 指标并发到 Slack | §8.16 "告警报表"中的 fallback 日报。**[设计方决定]** 数据源改为 `spend_events` 中 `requested_group != served_group` 以及 `fallback_reason` 的统计（在只读副本上查询），不依赖外部 Prometheus。发送时间与时区可配，默认值对等 |
| 6 | `_scheduled_monthly_spend_report`（每月 1 日；APScheduler 语义下会在当天每小时触发，靠锁去重） | 发送月度 spend 报告 | "告警报表"中的月报：每月 1 日 00:30 UTC（可配）执行一次，按 `job_runs` 记录去重，不再每小时触发 |
| 7 | `_scheduled_weekly_spend_report`（默认 7d） | 发送周报 | "告警报表"中的周报，数据来自 `spend_rollups` |
| 8 | `_scheduled_ptu_rollup`（每日 00:15 UTC） | 对配置了 `ptu_count × cost_per_ptu_per_hour` 的 deployment，按活跃小时数写入每日固定成本（DailyTeamSpend 中的哨兵行） | **新任务"PTU 固定成本分摊"**，每日 00:15 UTC：为每个 PTU deployment `accrue` 一笔（`UsageDetail::Service`、单位 `ProvisionedSeconds`、资源维度 `(model_group, id)`、`settlement_basis = ContractEstimated`、`origin = system`），归属 deployment owner 的 system team（全局计入 `platform-system`，私有计入 `org-system`），以 `(deployment, day)` 作为 operation 幂等键。失败时发出 `failed_tracking_spend` 告警（对等） |
| 9 | `_scheduled_user_spend_alerts`（默认 3600s） | 每个用户的日/月阈值告警与异常告警，每周期每用户一次 | "告警报表"中的用户 spend 告警（`user_spend_thresholds`、`user_spend_anomalies`），数据来自 `spend_rollups`，去重键为 `(user, period, threshold)`（outbox 去重，§8.22） |
| 10 | `check_batch_cost`（ENT，3600s） | 轮询托管 batch，完成后计算成本并记账 | `async_job_poll`（§8.18.6.3，持续、按 kind 退避）。行为按规范实现，不复制企业代码 |
| 11 | `check_responses_cost`（ENT，3600s） | 轮询 background Responses，到终态后记账 | **不适用**：上游原生 background 由网关执行的 background 取代（§8.18.4.1），结算在执行者的结算事务中完成 |
| 12 | `cleanup_expired_keys`（`ExpiredUISessionKeyCleanupManager`，86400s） | 删除过期的 UI 会话 key | **不适用**：UI 会话是 Redis 中的服务端 session，带 TTL（§8.1），不签发 key |
| 13 | `process_rotations`（`KeyRotationManager`，86400s） | 对到期的 key 自动轮换，可选宽限期 | §8.16 "key 生命周期"（每分钟）：周期性轮换创建 `pending_claim` 记录（§6.1） |
| 14 | `flush_gateway_requests`（约 10s） | 把内存与 Redis 中的网关请求计数刷入 `DailyGatewayRequests`、`DailyGatewayFailedRequests` | §8.26.3 请求日志写入器的 rollup 刷写（每实例 10s，加法 upsert 到 `request_rollups`，含鉴权失败、准入拒绝等不产生 operation 的请求） |
| 15 | `update_spend`（约 10s） | 把队列中的 spend 增量提交到 key、user、team 等实体，以及 daily 聚合与 spend logs | **不适用**：§8.7 在结算事务中同步写入 `spend_events`、`spend_rollups` 与 `budget_accounts`，没有缓冲队列 |
| 16 | `update_daily_tag_spend`（约 23s） | 提交 tag 日聚合 | **不适用**：tag 维度的 rollup 在结算事务中写入（scope_type=tag，§8.11） |
| 17 | `worker_heartbeat.beat`（60s） | upsert worker 心跳，清理过期行 | **每实例**写 `instance_heartbeats`（§8.13，周期 15s）加 §8.16 "实例心跳清理" |
| 18 | `add_deployment`（30s，仅 `store_model_in_db`） | 从 DB 全量重载模型、凭证、settings，以及 guardrail、policy、prompt、MCP、agent、search tools 等 | **不适用**：由 §8.12 的 LISTEN/NOTIFY 加 60s revision 校验取代。原先搭在它上面的 beta 头重载拆为独立任务（§8.16"Anthropic beta header 目录刷新"） |
| 19 | `check_periodic_reloads`（30s） | 按调度重新拉取 model cost map | §8.16 "目录刷新"（§8.8） |
| 20 | `reload_mcp_servers_from_db`（30s，非 DB 模式） | 刷新 MCP 注册表，并**重试失败的 OAuth discovery** | 注册表部分**不适用**（配置快照）；OAuth discovery 重试拆为§8.16"MCP 上游发现重试" |
| 21 | `reload_search_tools_from_db`（30s，非 DB 模式） | 刷新搜索工具 | **不适用**：配置快照（8.23.9） |
| 22 | `check`（`spend_capture_rate_check_job`，每日 01:15 UTC；是 `_initialize_spend_capture_rate_check_job` 内定义的闭包，`spend_tracking/spend_capture_rate.py:260`） | 每个 provider 对比 LiteLLM 捕获的 spend 与 provider 账单 API（OpenAI 组织成本，`OPENAI_ADMIN_KEY`），发布 Prometheus gauge，差距过大时告警；未配置时清空 gauge | **新任务"spend 捕获率核对"**，每日 01:15 UTC：数据来自 `spend_rollups` 与 provider 账单适配器（凭证引用 `credentials`）。结果写入 `spend_capture_checks(day, provider, captured, billed, ratio)` 并更新指标；低于阈值时发出告警（`failed_tracking_spend` 类）。未配置时不运行，并清空指标（对等） |

**状态（实现期回写，P2，计划 Task 12、16、22、24，D27、D30、E-T22-1）**：

| # | 状态 | 依据 |
|---|---|---|
| 4 `reset_budget` | 不适用（确认） | 新周期自动产生新的 `budget_accounts` 行（D4 的确定性 id 含 `period_start`），P2 没有任何重置任务；预算贷记经 `budget-adjustments`（§8.11.3） |
| 8 `_scheduled_ptu_rollup` | 已验收 | `app::jobs::ptu`（`Schedule::DailyAt(00:15 UTC)`，§8.16）；`app::jobs_p2::lifecycle_and_ptu::{ptu_accrues_once_per_deployment_day, ptu_partial_first_day_and_disabled, ptu_failed_day_is_retried_by_a_later_run, ptu_month_end_lands_in_its_own_period, ptu_anchor_outside_the_window_is_rejected, ptu_failure_emits_failed_tracking_spend, ptu_lookback_stays_inside_the_archive_horizon}`；服务端在所有角色注册、只由 admin/all 实例选主：`server::p2_wiring::{admin_role_registers_p2_jobs, data_plane_runs_recovery_not_admin_jobs}`（Task 23b） |
| 13 `process_rotations` | 已验收 | `app::jobs::key_lifecycle`（每分钟）；`app::jobs_p2::lifecycle_and_ptu::{grace_elapsed_expires_rotating_key, unclaimed_pending_expires_without_touching_predecessor, auto_rotation_creates_one_pending_even_on_retry, expired_blocked_key_becomes_expired, skipped_keys_are_logged_and_never_block_the_rest}` 与 `app::keys::pending_claim_survives_restart_and_has_no_secret`；服务端注册与选主：`server::p2_wiring::admin_role_registers_p2_jobs`（Task 23b；`keys.rotation_grace`/`claim_window` 配置规则见 `server::p2_wiring::p2_config_rules_exit_2_with_the_key_path_only`） |
| 15 `update_spend` | 不适用（确认） | 结算事务同步写 `spend_events`、`spend_rollups` 与 `budget_accounts`（§8.7、D22），P2 没有 spend 缓冲队列 |
| 16 `update_daily_tag_spend` | 不适用（确认） | tag rollup 在结算事务中写入（`scope_type = tag`，`scope_id` 为 `TagId`，D22） |

**旧系统中 22 项之外的调度与循环**

| 旧任务（位置） | 新映射 |
|---|---|
| `commit_tool_discoveries`（约 10s，写 `LiteLLM_ToolTable`、object permission） | 在 MCP `tools/list` 刷新时同步写入 `mcp_tools`（§8.10 工具描述变更检测的同一流程），不再单独排队 |
| `flush_request_errors`（约 10s，`DailyRequestErrors`） | 并入 #14（`request_rollups` 的 `http_status` 维度与 `request_logs` 的错误明细，§8.26） |
| CloudZero、FOCUS、Vantage、Mavvrik、Ternary 导出任务 | §8.16 §8.16"FinOps 导出"：每个启用的集成一个任务实例，周期取集成配置。数据来自 `spend_events` 与 `spend_rollups`，游标按 `job_runs` 中的高水位推进，保证至少一次加幂等（导出行带 `event_id`） |
| `prometheus_budget_metrics_job`（5 分钟） | **每实例**：指标端点按需从 `budget_accounts` 读取当前周期的余额（结果缓存 60s），不需要定时任务 |
| `roi_calculator_refresh`（30s，生产中未注册） | 不适用：ROI calculator 已于参考源退役（`eeb192d4a7`，§8.23.15），不注册任务 |
| `_adaptive_router_flusher_loop`（10s asyncio 循环） | **每实例**刷写器（8.24.4） |
| 后台健康检查循环（`use_background_health_checks`） | §8.16 "主动探活"，加可选的全量健康检查（按 group 配置间隔），结果写入 `deployment_health_checks`（§8.26.6，供 model hub 展示） |
| `monitor_spend_logs_queue` | **不适用**（没有 spend 队列） |
| DB 健康看门狗、Prisma IAM token 刷新循环 | `infra-postgres` 的连接池健康检查与 RDS IAM token 刷新（§8.13 云凭证链） |
| `install_background_interaction_settlement`（`LiteLLM_BackgroundInteractionSettlement`，按 claim 结算 Gemini interactions 的 background 调用） | `async_job_poll`（§8.18.6）：interactions 的 background 调用以 `async_pending` operation 跟踪 |
| shadow eval funnel 计数刷写（随 update_spend） | **每实例**刷写器（10s，加法 upsert，8.24.7） |
| telemetry 300s 窗口 | **每实例**（8.23.12） |
| anthropic beta 头重载（搭在 add_deployment 上） | §8.16"Anthropic beta header 目录刷新"（8.23.19） |
| prompt、policy 同步（搭在 add_deployment 上） | policy 不需要任务（配置快照）。prompt 外部源同步为§8.16"外部配置同步"（8.23.1） |
| config sync 与 auth cache 失效的 Redis 订阅 | §8.12 LISTEN/NOTIFY |
| `LensExporter` 批量推送 | `event_log` 的目的地投递（§8.19.3，8.23.13；是否实现见附录 A.4） |

#### A.3.11 管理 UI

顶层页面（9 + 子页）：dashboard、chat（含 api-keys、usage、models、integrations、logs、credentials 6 个子页）、connect、login、mcp（含 `mcp/oauth/callback`）、model_hub、model_hub_table、moyai、onboarding；以 `legacyPageRoutes.ts` 与目录为准。

控制台页面（39，`ui/litellm-dashboard/src/app/(dashboard)/` 下 41 个子目录去掉 `components/`、`hooks/`）：access-groups、admin-panel、agents、api-keys、api-reference、budgets、caching、change-password、cost-optimization、cost-tracking、guardrails、guardrails-monitor、home、lens、logging-and-alerts、logs、mcp-servers、memory、model-hub-table、model-insights、models-and-endpoints、organizations、playground、policies、projects、prompts、router-settings、search-tools、skills、tag-management、teams、telemetry、tool-policies、transform-request、ui-theme、usage、users、vector-stores、workflows。Rust 系统的 `console/` 需覆盖全部页面的能力，页面到新 API 的映射与验收见 §8.25.2、§8.25.3。

**UI 能力的后端设计索引**（旧 UI 能力在本设计中的落点；原需确认项已于 P0-R R1-c 核实）：


| UI 能力 | 页面 | 旧后端证据 | 处理 |
|---|---|---|---|
| 逐请求日志（含被拒绝的请求）、正文保留、会话视图 | logs、chat/logs、lens | `/spend/logs/ui*`、`LiteLLM_SpendLogs`、`LiteLLM_ErrorLogs` | §8.26 |
| 错误分析与网关活动 | usage（errors、endpoints tab） | `/gateway/errors/activity`、`/gateway/daily/activity`、`LiteLLM_DailyGateway*` | 已补（§8.26.5） |
| 健康历史、最新健康状态、部署告警 | models-and-endpoints | `/health/history`、`/health/latest`、`/health/deployment_warnings*`、`LiteLLM_HealthCheckTable` | 已补（§8.26.6） |
| 模型洞察 | model-insights | `/model-insights` | 已补 |
| user-agent DAU/WAU/MAU 与按用户分析 | usage | `/tag/{dau,wau,mau,summary}`、`/tag/user-agent/per-user-analytics` | 已补（`client_kind` 维度） |
| prompt caching 分析、cache leakage key | cost-optimization | `/cost_optimization/prompt_caching/requests`、`…/cache_leakage_keys` | 已补（`usage_summary`） |
| auto router 基准与影子评估 | cost-optimization | `/auto_router/benchmarks`、`/auto_router/shadow_eval*`、`LiteLLM_ShadowEval*`、`LiteLLM_AutoRouter{Session,UserSession,DailySpend}` | 接口已补（`router-profiles/*`）；算法与表已核实（§8.24.7） |
| margin、discount、无价格拒绝、成本估算 | cost-tracking | `cost_tracking_settings.py` | 已补（`cost-adjustments` 纳入 `price_version`） |
| reset spend / reset budget | api-keys、teams | `/key/{x}/reset_spend`、`/team/{t}/member/{u}/reset_*` | 已补（`budget-adjustments`，不改账本） |
| 限额模板（旧 budgets 页） | budgets | `/budget/*`、`LiteLLM_BudgetTable` | 已补（`limit_policy_templates`） |
| 访问组 | access-groups | `/v1/access_group`、`LiteLLM_AccessGroupTable` | 已补 |
| SSO / SCIM / IP 白名单的运行时编辑 | admin-panel | `/get(update)/sso_settings`、`/add/allowed_ip` | 已补 |
| 邀请与 onboarding | users、/onboarding | `/invitation/new`、`/onboarding/*` | 已补 |
| UI 主题、logo、横幅、页面访问控制 | ui-theme、admin-panel | `/update/ui_theme_settings`、`/upload/logo`、`/update/user_banner`、`UIAccessControlForm.tsx` | 已补（`ui-settings`） |
| UI 插件（iframe 嵌入加身份声明） | admin-panel | `plugin_routes.py`（`/api/plugins`、`/plugin-proxy/*`） | 已补；安全模型已核实（§8.23.21） |
| 公开 hub（模型、agent、MCP、skill）与可见性 | model_hub、model-hub-table | `/public/*_hub`、`/model_group/make_public` | 已补 |
| Claude Code 插件市场 | skills | `/claude-code/plugins*`、`/claude-code/marketplace.json` | 已补 |
| 工具注册表与工具策略 | tool-policies | `/v1/tool/*`、`LiteLLM_ToolTable` | 已补 |
| guardrail 与 MCP server 的提交审批 | guardrails、mcp-servers | `/guardrails/submissions*`、`/v1/mcp/server/submissions` | 已补 |
| MCP toolset、会话终止、用户环境变量、出站 IP | mcp-servers | `/v1/mcp/toolset*`、`/v1/mcp/sessions`、`/v1/mcp/user-env-vars/status`、`/v1/mcp/network/client-ip` | 已补 |
| 个人 provider 连接 | chat/credentials | `/credentials/user_connections`、`.../user_connection/{start,poll}`、`DELETE .../user_connection` | 已补；旧系统只有 `github_copilot`（GitHub device flow，scope `read:user`，`P/credential_endpoints/endpoints.py:84`）一种，凭证须标记 `per_user_oauth`；其他 provider 的个人连接走 BYOK（`byok`），不属于该流程。`me/provider-connections` 契约：list 返回 `{credential_name, provider, connected, github_login, connected_at}`；start 返回 `{user_code, verification_uri, expires_in, interval, flow_handle}`；poll 状态集 `pending|slow_down|expired|denied|no_copilot_seat|connected`；delete 先作废缓存再删行，失败 503，幂等；`flow_handle` 为 AEAD 令牌，绑定 `(user, credential, host, expires_at)` |
| 请求转换预览 | transform-request | `/utils/transform_request` | 已补（`/v1/utils/transform_request`，附录 A.4.1） |
| 订阅账户 | usage | `subscription_accounts.py` | 已补 |
| 合规检查（EU AI Act、GDPR） | guardrails-monitor、playground | `compliance_endpoints.py` | 接口已补；规则已核实（§8.23.22） |
| guardrail 效果监控 | guardrails-monitor | `/guardrails/usage/*`、`LiteLLM_DailyGuardrailMetrics` | 已补（`guardrail_rollups`） |
| policy 模板的 enrich/suggest（调用 LLM） | policies | `/policy/templates/*` | 接口已补；所用模型与 prompt 已核实（§8.23.2） |
| decisions / SystemOne 测试界面 | playground、guardrails | `/v1/decisions`、`/v1/systemone`（数据面，任何 key）、`/model_group/info` | 已补（§8.23.3）；console 为纯客户端，无专用后端 |
| workflow run | workflows | `workflow_management_endpoints.py` | 已补（表与数据面 API） |
| memory 管理视图 | memory | `/v1/memory*` | 已补（管理视图；数据面已在 §8.23） |
| Lens、产品遥测、Moyai | lens、telemetry、/moyai | 见附录 A.4 | 是否实现待用户决定（附录 A.4，§16.1），实现时的设计见 §8.23.12、§8.23.13、§8.23.24 |
| agent 身份提供方、agent spend | agents | `/v1/agents/identity/providers`、`LiteLLM_DailyAgentSpend` | 已补（`agent` spend 作用域） |
| K8s pod 发现展示 | models-and-endpoints | `/model/{id}/kubernetes_pods` | 接口已补；用途已核实（§8.14.1：headless Service 的客户端负载均衡） |

#### A.3.12 企业能力（[ENT]）

`enterprise/`（及 `litellm/proxy/enterprise/` 镜像）：审计日志接口、enterprise routes、liteadmin、项目（project）与项目模型配额、internal user / key 管理增强、custom SSO handler、route checks、managed files、managed vector stores、UI CRUD、vector store 管理、邮件事件设置、enterprise callbacks 与 hooks（见 A.3.1、A.3.2）、CloudFormation 部署栈。

开源代码中的 `premium_user` 检查（不含 `enterprise/` 约 288 处、41 个文件，另有 `require_enterprise_license`、`_license_check.is_over_limit` 等变体，集中在 proxy_server、model_management、key_management、team_endpoints、callback_utils、litellm_pre_call_utils、fine_tuning、auth_utils、ui_sso、user_api_key_auth、health、audit_logs、auto_router、spend_management、scim_v2、oauth2_check 等）。逐处归类与 `FeatureId` 定义见 §8.17.4（表 A、表 B、表 C），冻结的永不受控核心清单见 §8.17.2。

**门控部分的状态（实现期回写，P6 Task 2、13、30、31，D24、D28、E-T30-1、E-T30-4）**：门控机制已验收。`domain::license` 的 `FeatureId` 注册表（42 个 id）、`entitled` 与 `classify_write` 是纯函数，对 42 个 id 逐一以代表性配置覆盖创建、扩大、收窄、删除四类判定；`app::license::Gate` 提供写入侧 `check_write`（403 `license_required`，收窄与删除恒允许，L-4）与运行时 `runtime`（block、skip 的响应与去重告警）。P6 拥有写入点的特性在 app 层验收：六个 provider 类特性（`saml_sso`、`org_idp`、`scim`、`jwt_auth`、`oauth2_introspection`、`custom_sso_webhook`）经 `ProviderAdmin` 逐一执行创建、启用（扩大）、降低角色上限（收窄）、删除四类真实写入，`jwt_key_mapping` 执行创建与删除；`scoped_ip_allowlist` 与 `key_route_acl` 的白名单与路由 ACL 只能在创建 key 时写入（轮换复制，没有更新接口），所以只有创建类存在写入点，收窄类以 `Gate::check_write` 的既有用例覆盖，更新接口随 P10 落地时必须经 `Gate::check_write`。四种授权状态由真实导入与改写已存签名构造（不直接写评估结果）。L-1 回归集 `app::license::{l1_core_capabilities_survive_every_license_state, license_loss_never_mutates_data}` 覆盖授权缺失、过期、吊销、超限时的核心能力与数据不变，其中"平台 OIDC 登录"一项是 Keycloak live 用例，按 E-LIVE-1 在无环境时跳过。`custom_public_routes`、`request_callback_override`、`guardrail_*`、`ent_guardrail.*`、`callback.*`、`alert.*`、`email_branding`、`ui_customization`、`auto_router`、`projects`、`worker_registry`、`admin_mcp`、`console_admin_assistant`、`enforced_params`、`key_duration_policy`、`passthrough_route_acl`、`team_metadata_validation_hook`、`mcp_idp_token_exchange` 等其余 [ENT] 能力的运行时与写入接线在其所属阶段（P3、P4、P7、P8、P9、P10）实现，写入点必须经 `Gate::check_write`，运行时必须经 `Gate::runtime`；P6 只交付注册表与 `Gate`。

#### A.3.13 请求级参数清单

来源：`litellm/types/litellm_params.py`（`LiteLLMOptions`、`ProviderConnection` 等全部字段）、`litellm/types/utils.py` 的 `all_litellm_params` 与 `StandardCallbackDynamicParams`、`litellm/proxy/litellm_pre_call_utils.py`、`litellm/proxy/auth/auth_utils.py`、`litellm/router.py`/`router_api.py` 的 kwargs、`litellm/proxy/route_llm_request.py`、代码中全部 `x-litellm-*` 请求头。新参数一律位于 `litellm.<name>`（体）或 `x-litellm-<name>`（头），规则见 §8.4.1.2。阶段编号指 §4.2。

状态列初始值均为 `未开始`。

**阶段归属与状态（实现期回写，P3，计划 D9、D17、E-T8-1、E-T9-1 ②）** **[设计方决定]**：P3 对 A.3.13.1 至 A.3.13.4、A.3.13.6 至 A.3.13.9 的**每一行**实现解析、放行规则与拒绝（`domain::controls::*`，Task 8；管道消费 `app::inference::controls_*`，Task 21），A.3.13.5（Guardrail、策略与 prompt）不在 P3。效果的消费方在后续阶段的行记"实现中（解析已验收，效果归 Pn）"：`x-litellm-agent-id` 归 P9，语义过滤头 `x-litellm-semantic-filter*` 归 P7，`search_tool` 归 P9，`x-litellm-disable-callbacks`、trace 命名与脱敏归 P8（P8 必须经 `domain::controls` 解析，不得直接读原始头），`fastest_response` 的并发对冲在 P3 的管道层落地（Task 22c，真实流式上游的验证在 Task 32、42）。请求标签的白名单就是 key 与 team 的 `allowed_tags`（P2），不另设 group 级的 `allowed_request_tags`（E-T9-1 ②）。**长度上限**（A.3.13 与参考实现均无规定，本项目失败关闭）：`trace.metadata` 不超过 4 KiB，tags 不超过 32 个，单个 tag、`end_user`、`session_id` 不超过 256 字节，超出返回 400。`priority` 的"放宽"判定为 `effective_class(...) != requested`，合法降级不被拒绝；`x-litellm-priority` 与 `litellm.priority` 解析为 class 标签填入 `CallPlan.requested_class`，头与体冲突返回 400（D9）。

##### A.3.13.1 路由与可靠性

| 旧参数 / 头 | 旧语义与证据 | 决定 | 新参数与放行规则 | 安全约束 | 阶段 |
|---|---|---|---|---|---|
| `fallbacks` | 请求级通用 fallback 链；代理按 key 可用模型核对目标（`litellm_pre_call_utils.py:3154-3420`） | 支持 | `litellm.fallbacks: [模型名]`，`GroupOpt(request_fallbacks)` | 名字按 §6.3 解析为 id，逐个授权；长度上限 5；不满足授权的目标跳过并写 trace | 2 / 6 |
| `context_window_fallbacks`、`content_policy_fallbacks` | 按错误类型的请求级 fallback（同上） | 支持 | `litellm.context_window_fallbacks`、`litellm.content_policy_fallbacks`，同上 | 同上 | 2 / 6 |
| `disable_fallbacks` | 关闭 fallback（`router.py:9329`） | 支持 | `litellm.disable_fallbacks`，`Open` | 只收窄 | 6 |
| `num_retries`、`x-litellm-num-retries` | 请求级重试次数（`litellm_pre_call_utils.py` `_get_num_retries_from_request`） | 支持 | `litellm.num_retries`，`Narrow`（≤ group 的重试上限） | — | 6 |
| `max_retries` | provider SDK 客户端级重试（`ProviderConnection.max_retries`） | 拒绝 | — | 新系统只有 Router 一层重试（§8.3），两层重试会放大上游调用与费用 | 1 |
| `retry_policy`、`model_group_retry_policy`、`retry_strategy` | 路由配置 | 拒绝 | — | 属 group 配置（管理 API） | 1 |
| `timeout`、`request_timeout`、`x-litellm-timeout` | 请求级总超时（`_get_timeout_from_request`）；旧系统据此判断"调用方造成的超时"不冷却 deployment（`_UNTRUSTED_ROOT_CONTROL_FIELDS` 中 `client_side_timeout` 注释） | 支持 | `litellm.timeout`，`Narrow`（映射 `total_non_stream`） | 调用方缩短超时导致的失败按 §8.3 归因于请求，不计入 deployment 失败率 | 6 |
| `stream_timeout`、`x-litellm-stream-timeout` | 流式超时 | 支持 | `litellm.stream_timeout`，`Narrow`（映射 `ttft` 与 `idle`） | 同上 | 6 |
| `keepalive_seconds`、`x-litellm-keepalive-seconds` | SSE 保活间隔，需 `allow_client_keepalive_override` | 支持 | `litellm.keepalive_seconds`，`GroupOpt(client_keepalive)`，取值区间由 group 配置 | — | 7 |
| `priority`、`x-litellm-priority` | 请求优先级调度（`router_utils/request_priority.py`、`hooks/dynamic_rate_limiter_v3.py`） | 支持 | `litellm.priority`，`Narrow`（不高于 key 配置的最高优先级） | — | 3 |
| `specific_deployment`、`model_id` | 钉到具体 deployment（router kwargs） | 支持（受限） | `litellm.deployment_id`，`Capability(deployment_pin)` | 仍经授权与 §8.3 候选过滤；只能选调用方本就可用的 deployment | 6 |
| `custom_llm_provider`（请求体） | 覆盖 provider 推断 | 拒绝 | — | provider 由 deployment 决定 | 1 |
| `model` 逗号分隔（批量多模型） | 同时调用多个模型返回列表（`route_llm_request.py:824-836`） | 拒绝 | — | 非标准响应形态；等价能力为客户端并发调用多个模型 | 1 |
| `fastest_response` | 多模型并发取最快（`router.py:5644` `abatch_completion_fastest_response`） | 支持（改为 group 级） | group 策略 `fastest_response { max_parallel, hedge_delay_ms }`；请求级 `litellm.fastest_response: false` 可关闭（`Narrow`） | 每个并发 attempt 独立 operation 与预占，首个越过提交点者胜出，落败 attempt 先 drop 流取消上游再结算。**计费语义（实现期回写 P3，E-T22c-1 S3、D39）**：流式落败者以新增的 `PartialReason::HedgeLost`（不再标 `ClientCancelled`）按 `PartialEvidence` 结算；非流式在开连接中被取消的落败者保持 `NoEvidence`（零费用，状态 uncertain，因为上游可能已开始执行）。`hedge_delay_ms` 有上限（不超过 600 000 ms），`max_parallel` 为 2 至 5，`deployment_id` 固定时不发起第二个 attempt，`allowed_models` 不授权的 deployment 不被对冲，fan-out（embeddings 分批）不参与对冲 | 6 / 8 |
| `user_config` | 请求内携带一份 Router 配置（`route_llm_request.py:838`） | 拒绝 | — | 可注入任意 deployment 与凭证 | 1 |
| `model_list` | 请求内携带 deployment 列表 | 拒绝 | — | 同上；旧系统同样拒绝（`is_request_body_safe`） | 1 |
| `allowed_model_region` | key 级区域限制 | 支持（收窄） | `litellm.region`，`Narrow`（必须是 key 允许区域的子集） | — | 2 / 6 |
| `tags`、`x-litellm-tags` | 标签路由、spend 归因、标签预算（`litellm_pre_call_utils.py` `add_request_tag_to_metadata`、`apply_client_tag_policy_pre_auth`） | 支持 | `litellm.tags`，`Open`，以 key 与 team 的 `allowed_tags` 收窄（P3 回写，E-T9-1 ②） | 标签预算作用域按 §8.2 参与准入；未登记的标签不能借标签路由命中受限 deployment（标签过滤在授权过滤之后） | 2 / 3 / 6 |
| `enable_tag_filtering` | 开启标签过滤 | 拒绝 | — | 属 group 配置 | 1 |
| 会话 id：`x-litellm-session-id`、`metadata.session_id`、`litellm_session_id`、通用 `x-*-session-id`、Codex `session-id`/`thread-id`、Anthropic `metadata.user_id` 中的会话、Bedrock `sessionId` | 会话归组与亲和（`_extract_generic_session_id_from_headers` 等）；缺失策略 generate/reject/omit（`apply_missing_session_id_policy`） | 支持 | `x-litellm-session-id` 或 `litellm.session_id`，`Open`；从协议原生字段推断的规则保留为 group 配置；缺失策略为 group 配置 | 只作亲和键与 trace 归组，不参与授权 | 2 |
| `x-litellm-trace-id`、`litellm_trace_id`、`traceparent`、`baggage` | trace 关联 | 支持 | W3C `traceparent`/`baggage` 原样参与 OTel 传播；`x-litellm-trace-id` 作为 span 属性 | baggage 中的标签需与 `tags` 同规则授权（旧 `apply_authenticated_baggage_tags`） | 旁路 |
| `x-litellm-agent-id` | A2A 调用的 agent 归属 | 支持 | 同名头，`Open` | 必须是调用方 team 可调用的已注册 agent，否则 403 | 2 |
| `x-litellm-min-quality-tier`、`x-litellm-adaptive-router-model` | 智能路由提示（`router_strategy/adaptive_router/config.py`） | 支持 | 同名头，`GroupOpt(smart_routing_hints)` | 只能在已授权候选集内收窄 | 6 |
| `x-litellm-semantic-filter`、`x-litellm-semantic-filter-tools` | MCP 工具语义过滤（`hooks/mcp_semantic_filter/hook.py`） | 支持 | 同名头，`Open` | 只收窄工具集 | 2 |
| `search_tool_name` | 选择网关 web search 拦截使用的搜索工具 | 支持 | `litellm.search_tool`，`Open` | 必须是调用方可用的 search tool | 2 |
| `silent_model`、`auto_router_*`、`complexity_router_*`、`adaptive_router_*`、`quality_router_*`、`provider_affinity_header`、`weight`、`order`、`rpm`/`tpm` 等 `DeploymentOptions` | deployment 配置 | 拒绝 | — | 属管理配置 | 1 |

##### A.3.13.2 缓存

| 旧参数 / 头 | 旧语义与证据 | 决定 | 新参数与放行规则 | 安全约束 | 阶段 |
|---|---|---|---|---|---|
| `cache.no-cache` | 不读缓存（`types/caching.py` `DynamicCacheControl`） | 支持 | `litellm.cache.no_cache`，`Open` | — | 4 |
| `cache.no-store` | 不写缓存 | 支持 | `litellm.cache.no_store`，`Open` | — | 10 |
| `cache.ttl`、`ttl` | 写入 TTL | 支持 | `litellm.cache.ttl`，`Narrow`（≤ group TTL） | — | 10 |
| `cache.s-maxage`、`Cache-Control: s-maxage` | 只接受不早于该秒数的缓存（`caching/caching.py:692`） | 支持 | `litellm.cache.max_age` 或标准 `Cache-Control` 头，`Open` | — | 4 |
| `cache.namespace` | 自定义缓存命名空间 | 拒绝 | — | 命名空间固定为 team 隔离（§8.5），自定义命名空间可跨 team 命中 | 1 |
| `caching: true` | 在未开启缓存的情况下开启 | 拒绝 | — | 是否缓存由管理员按 group 决定（§8.5） | 1 |
| `caching: false` | 关闭缓存 | 支持 | 等价于 `no_cache + no_store` | — | 4 |
| `enable_prompt_caching`、`preset_cache_key`、`cache_key` | 内部或 deployment 字段（`_UNTRUSTED_ROOT_CONTROL_FIELDS`） | 拒绝 | — | — | 1 |

##### A.3.13.3 元数据、身份与归因

| 旧参数 / 头 | 旧语义与证据 | 决定 | 新参数与放行规则 | 安全约束 | 阶段 |
|---|---|---|---|---|---|
| `metadata`（作为 LiteLLM 容器）、`litellm_metadata` | 网关元数据容器（`LITELLM_METADATA_ROUTES`） | 支持（迁移） | `litellm.metadata`（JSON 对象，≤ 16 KiB），`Open`；OpenAI/Anthropic 的 `metadata` 按线协议转发 | 网关保留键（`attempted_fallbacks`、`applied_guardrails`、`user_api_key_*` 等，旧 `_ROUTER_RESERVED_METADATA_FIELDS`、`_UNTRUSTED_METADATA_CONTROL_FIELDS`）不存在于新命名空间，写入即 400 | 2 / 8 |
| `spend_logs_metadata`、`x-litellm-spend-logs-metadata` | 写入 spend 日志的元数据 | 支持 | `litellm.spend_metadata`（≤ 4 KiB），`Open` | 经 redaction 后写入 spend_events，不参与任何授权或计费判断 | 8 |
| `requester_metadata` | 调用方原始 metadata 快照 | 支持 | 并入 `litellm.metadata` | — | 8 |
| `generation_name`、`trace_name`、`trace_user_id`、`trace_version`、`trace_release`、`trace_metadata`（`LITELLM_TRACE_CONTROL_METADATA_FIELDS`） | 观测命名 | 支持 | `litellm.trace.{name, user_id, version, release, metadata}`，`Open` | 只进入 span 属性与集成事件 | 旁路 |
| `mask_input`、`mask_output` | 观测中隐去输入/输出 | 支持 | `litellm.trace.mask_input/mask_output`，`Narrow`（只能增加脱敏） | — | 旁路 |
| `user`（OpenAI 参数）、`x-litellm-end-user-id`、`x-litellm-customer-id`、`user_header_name` 映射 | end user 识别、end user 预算（`get_user_from_headers`） | 支持 | `user` 按线协议参数矩阵转发；end user 由 `x-litellm-end-user-id` 或 `litellm.end_user` 指定，未指定时取 `user`；从自定义头映射的规则为组织配置 | end user 是调用方声明的身份，只用于 `(org, end_user)` 作用域的预算与归因（§8.2），不授予任何权限；新 end user 受组织配额限制（`EndUserCapacityExceeded`） | 2 / 3 |
| `fireworks_forward_user_id`、key hash 作为 `user` 上送（`_stampable_key_hash`） | deployment 级身份转发 | 拒绝（请求级） | deployment 配置 `forward_end_user_as_user` | — | 6 |
| `openai-organization` 头 | 转发 OpenAI organization（`get_openai_org_id_from_headers`） | 拒绝（请求级） | deployment 凭证中配置 organization/project | 防止调用方把费用指向平台凭证下的其他 organization | 1 |
| `x-litellm-api-key` | 备用认证头 | 支持 | 同名头，作为 §8.1 的认证来源之一 | 与 `Authorization` 同时出现且不一致时 401 | 1 |
| `user-agent`（Claude Code/Codex 自动 drop_params） | 识别 agentic CLI 后默认开启 drop（`should_auto_drop_params_for_agentic_cli`） | 支持 | group 配置 `agentic_cli_drop_params`（默认开） | UA 可伪造，但只影响调用方自己请求的参数宽松度，不涉及权限 | 2 |

##### A.3.13.4 参数处理与转发

| 旧参数 / 头 | 旧语义与证据 | 决定 | 新参数与放行规则 | 安全约束 | 阶段 |
|---|---|---|---|---|---|
| `drop_params` | 丢弃不支持的参数 | 支持 | `litellm.drop_params`，`GroupOpt(client_drop_params)`（默认开） | `n` 不可丢弃（§7.2）；丢弃项写 `x-litellm-dropped-params` | 2 |
| `additional_drop_params` | 指定额外丢弃的参数（含嵌套路径） | 支持 | `litellm.drop: [参数路径]`，`Open` | 只能丢弃，不能新增；输出上限参数不可丢弃（会破坏 CostBound） | 2 |
| `allowed_openai_params` | 强制转发矩阵认为不支持的参数 | 拒绝（请求级） | deployment 的参数支持表扩展（管理配置） | 未知参数可能带来未定价用量，放行须由管理员评估 | 1 |
| `extra_headers`、`headers` | 附加上游请求头；旧系统有不可改鉴权头的保护（`_HEADERS_THAT_CANNOT_CHANGE_PROVIDER_AUTH`） | 支持（白名单） | `litellm.upstream_headers`，只允许 deployment `forward_headers` 白名单中的头（如 `anthropic-beta` 白名单、`OpenAI-Beta`） | 鉴权类、`host`、`content-length`、`x-litellm-*` 永不转发 | 6 |
| `forward_client_headers_to_llm_api`、`forward_llm_provider_auth_headers` | 全局转发客户端头 / 鉴权头 | 支持（改造） | 普通头：deployment `forward_headers` 白名单；鉴权头：只经 §8.4.1.3 的客户端凭证机制 | 不提供全局转发开关 | 6 |
| `extra_body` | SDK 构造，合并进请求体 | 不适用 | — | 到达网关时已是普通字段，走参数矩阵 | — |
| `api-version` query / `api_version` | 客户端指定 Azure API 版本（`safe_add_api_version_from_query_params`） | 支持（白名单） | 沿用 query 参数，必须在 deployment `client_api_versions` 白名单内，否则 400；不在白名单时 Azure SDK 默认附带的版本按 deployment 版本处理并写 trace | — | 2 |
| `merge_reasoning_content_in_choices` | reasoning 合并进 content | 支持 | `litellm.response.merge_reasoning`，`Open` | — | 7 |
| `thought_signature_in_tool_call_id` | Gemini thought signature 编码进 tool call id | 支持 | `litellm.response.signature_in_tool_call_id`，`Open` | 编码采用 §8.15 的 AEAD 来源编码，防伪造 | 7 |
| `enable_json_schema_validation` | 网关侧校验输出是否符合 json_schema | 支持 | `litellm.response.validate_json_schema`，`Open` | 校验失败返回 422 前仍结算上游费用 | 7 |
| `stream_chunk_size` | Python 侧流分块 | 不适用 | — | 新系统按上游事件转发 | — |
| prompt 模板参数：`custom_prompt_dict`、`roles`、`initial_prompt_value`、`final_prompt_value`、`bos_token`、`eos_token`、`hf_model_name`、`supports_system_message`、`ensure_alternating_roles`、`user_continue_message`、`assistant_continue_message`、`disable_add_transform_inline_image_block` | 旧系统允许请求级覆盖 prompt 渲染 | 拒绝（请求级） | deployment 的 `prompt_template` 配置（§7.5.1 R2） | 模板影响输入 token 上界，须随 deployment 版本化 | 1 |

##### A.3.13.5 Guardrail、策略与 prompt

| 旧参数 / 头 | 旧语义与证据 | 决定 | 新参数与放行规则 | 安全约束 | 阶段 |
|---|---|---|---|---|---|
| `guardrails`、`guardrail_config` | 请求追加 guardrail（`move_guardrails_to_metadata`，`litellm_pre_call_utils.py:4115`） | 支持 | `litellm.guardrails: [名称]`（可带每个 guardrail 的参数），`Open` | 只能追加挂载方式含"请求"的 guardrail（§8.20）；不能移除或降级已挂载的 guardrail | 2 |
| `policies` | 请求追加策略 | 支持 | `litellm.policies`，`Open` | 同上 | 2 |
| `disable_global_guardrails`、`opted_out_global_guardrails` | 退出全局 guardrail；旧系统作为不可信字段剥离，退出须来自 key/team 元数据 | 支持（受限） | `litellm.guardrail_opt_out: [名称]`，`Capability(guardrail_opt_out)`，且该 guardrail 的挂载配置声明 `opt_out_allowed` | 每次使用写审计；fail_closed 的合规类 guardrail 不得声明可退出 | 2 |
| `include_guardrail_response` | 在响应中返回 guardrail 结论 | 支持 | `litellm.include_guardrail_response`，`Open` | 只返回结论与 guardrail 名，不返回检测细节或第三方原始响应 | 7 |
| `standard_logging_guardrail_information`、`applied_guardrails` 等 | guardrail 写入的事实字段（`strip_client_guardrail_information`） | 拒绝 | — | 属网关事实 | 1 |
| `prompt_id`、`prompt_variables`、`prompt_version`、`prompt_label`、`prompt_environment` | 引用托管 prompt 并展开 | 支持 | `litellm.prompt = { id, variables, version, label, environment }`，`Open` | prompt 必须对 principal 可见（组织/team 范围）；变量按 prompt 声明的类型与长度校验；展开结果参与 CostBound | 2 |
| `litellm_system_prompt` | 注入系统提示 | 拒绝（请求级） | 由策略引擎附件实现（§8.23） | — | 1 |

##### A.3.13.6 Mock 与故障注入

| 旧参数 / 头 | 旧语义与证据 | 决定 | 新参数与放行规则 | 安全约束 | 阶段 |
|---|---|---|---|---|---|
| `mock_response`、`mock_tool_calls` | 不调上游直接返回给定内容；需 key/team `allow_client_mock_response`（`litellm_pre_call_utils.py:498-500,735`） | 支持 | `litellm.mock = { response, tool_calls }`，`Capability(mock)` | 不调用上游；沿用 §8.7.1 的 `cache_hit_settle` 零费用迁移（reserved → settled，不经过 dispatched），UsageEvent 标 `mock=true`；限流按真实请求计 | 2 / 6 |
| `mock_timeout` | 模拟超时 | 支持 | `litellm.mock.timeout`，`Capability(mock)` | 同上 | 6 |
| `mock_testing_fallbacks`、`mock_testing_context_fallbacks`、`mock_testing_content_policy_fallbacks`、`mock_testing_rate_limit_error` | 注入错误以测试 fallback；旧系统受 `mock_testing_params_allowed()` 控制（`proxy/route_llm_request.py:477-491`） | 支持 | `litellm.fault_injection = { kind: rate_limit/context_window/content_policy/server_error, attempts }`，`Capability(mock)` 且平台设置 `allow_fault_injection = true`（默认 false） | 注入点在 provider 调用边界，不发上游请求，不计入 deployment 熔断统计；每个 attempt 按同一零费用迁移结算 | 6 |
| `mock_testing_success_calls`、`mock_testing_failure_calls`、`mock_testing_*_hook`、`mock_testing_params*` | Python 回调测试桩 | 不适用 | — | Python 内部测试设施 | — |

##### A.3.13.7 客户端凭证

| 旧参数 / 头 | 旧语义与证据 | 决定 | 新参数与放行规则 | 安全约束 | 阶段 |
|---|---|---|---|---|---|
| `api_key`（请求体）、透传的 `x-api-key` | 客户端自带上游 key（`auth_utils.py:133-243`） | 支持（受限） | `litellm.credentials.api_key`，见 §8.4.1.3 | 见 §8.4.1.3 | 1 / 6 |
| `api_base`、`base_url` | 客户端指定上游地址 | 支持（受限） | `litellm.credentials.api_base`，必须同时带 `api_key` | origin 白名单 + 每次建连 UrlPolicy；平台凭证永不发往请求指定的地址 | 1 / 6 |
| `api_version`（请求体） | Azure API 版本 | 见 A.3.13.4 `api-version` 行 | — | — | — |
| AWS 字段（`aws_access_key_id`、`aws_secret_access_key`、`aws_session_token`、`aws_region_name`、`aws_role_name`、`aws_bedrock_runtime_endpoint` 等）、`vertex_credentials`/`vertex_ai_credentials`/`vertex_project`/`vertex_location`、`azure_ad_token`、`tenant_id`/`client_id`/`client_secret`、`azure_username`/`azure_password` | 复杂云凭证；旧系统对 bedrock/sagemaker/vertex 不放行 | 拒绝 | 区域收窄用 `litellm.region` | 云凭证与端点只能由管理员配置 | 1 |
| `litellm_credential_name` | 按名称引用已存储凭证 | 拒绝 | — | 可借名称使用他人凭证 | 1 |
| `s3_endpoint_url`、`sagemaker_base_url`、`deployment_url`、`nvcf_function_id`、`use_ssl`、`riva_offline`、`rust` | 改变上游目标或传输（旧拒绝清单） | 拒绝 | — | SSRF 与重定向风险 | 1 |
| `github_copilot_user_session`、`user_provider_credentials`、`github_copilot_auth_type`、`github_copilot_host` | 按用户的订阅凭证 | 拒绝（请求级） | 由用户自有凭证实现（§7.3.5 `oauth_device`） | 防伪造他人会话 | 1 |
| `anthropic_federation_*`、`openai_identity_*` 等 WIF 字段 | 服务端身份联邦（`reject_server_owned_wif_params`） | 拒绝 | — | 只能由 platform_admin 配置 | 1 |
| `client`、`shared_session`、`ssl_verify`、`azure_ad_token_provider` | Python SDK 对象 | 不适用 | — | — | — |

##### A.3.13.8 计费与观测

| 旧参数 / 头 | 旧语义与证据 | 决定 | 新参数与放行规则 | 安全约束 | 阶段 |
|---|---|---|---|---|---|
| 定价字段（`input_cost_per_token`、`output_cost_per_token` 等 `CustomPricingLiteLLMParams` 全部字段）、`base_model`、`model_info` | 请求级改价；旧系统剥离，除非 key/team `allow_client_pricing_override`（`litellm_pre_call_utils.py:509-526`） | 拒绝 | 价格只经版本化的价格覆盖（§8.8） | 调用方不能影响自己的费用；旧的放行开关不保留 | 1 |
| `max_budget`、`budget_duration`、`cost_per_query` | SDK 全局预算 / deployment 定价 | 拒绝 | 预算是实体（§8.2） | — | 1 |
| 回调动态凭证（`langfuse_public_key`、`langfuse_secret_key`、`langfuse_host`、`langsmith_api_key`、`dd_api_key`、`arize_api_key`、`posthog_api_key`、`gcs_bucket_name` 等 `StandardCallbackDynamicParams` 全部字段） | 请求级把日志发到调用方指定的后端；旧系统默认拒绝 | 拒绝 | team 级集成配置（§8.19） | 请求指定后端等于把正文外发到任意地址 | 1 |
| `callbacks`、`service_callback`、`logger_fn`、`litellm_disabled_callbacks` | 注册/关闭进程级回调（旧系统列为不可信字段） | 拒绝 | — | — | 1 |
| `x-litellm-disable-callbacks` | 关闭指定回调，企业能力（`litellm_pre_call_utils.py:1370-1395`） | 支持（受限） | 同名头，只能关闭管理员标记 `client_may_disable` 的集成 | 审计、计费、guardrail、告警类集成不可关闭；属 §8.17 授权特性 | 旁路 |
| `turn_off_message_logging`、`no-log`、`x-litellm-enable-message-redaction` | 不记录正文 / 开启脱敏 | 支持 | `litellm.logging.redact = true`，`Narrow` | 只能增加脱敏 | 旁路 |
| `litellm-disable-message-redaction` 头 | 关闭脱敏，需 key/team `allow_client_message_redaction_opt_out` | 支持（受限） | `litellm.logging.redact = false`，`Capability(redaction_opt_out)` 且 team 数据策略允许 | 审计 | 旁路 |
| `litellm_request_debug`、`verbose`、`log_client_error_tracebacks` | 请求级调试输出 | 拒绝 | key 级调试标记（管理 API，有时限） | 调试日志可能包含正文与上游细节 | 1 |

##### A.3.13.9 内部状态字段（一律拒绝）

旧系统需要逐个剥离的内部字段在新命名空间中不存在，出现在 `litellm` 对象内即 400，出现在请求体顶层即被参数矩阵拒绝：`proxy_server_request`、`secret_fields`、`standard_logging_object`、`litellm_call_id`、`litellm_logging_obj`、`weights`/`_router_weights`、`_encrypted_content_affinity_pinned`、`fallback_depth`、`max_fallbacks`、`attempted_targets`、`_target_order`、`_excluded_deployment_ids`、`_retry_skipped_deployment_ids`、`routing_decision`、`client_side_timeout`、`max_agentic_loops` 与全部 agentic loop 状态字段（`AGENTIC_LOOP_KWARG_NAMES`）、`model_file_id_mapping`、`addressed_response_id`、`stream_usage_injected`、`strip_stream_usage`。证据：`litellm/types/litellm_params.py` 的 `InternalState`、`AgenticLoopState`、`RouterState`、`ProxyRequestState`、`CallState`；`litellm_pre_call_utils.py:399-491`。

### A.4 交付物与客户端

状态取值同附录 A。每一行都是切换门禁项。

| 旧交付物 | 来源 | 新交付物 / 处置 | 状态 | 理由 |
|---|---|---|---|---|
| Python SDK（`import litellm`） | `litellm/` | 网关加官方 OpenAI/Anthropic SDK；Rust 用户使用 `litellm-client` | 不适用（附理由） | 零 Python（§2.4）；进程内 SDK 会产生第二套路由与计费（§2.2、§2.3） |
| `lite` CLI（Python） | `litellm/proxy/client/cli/` | `litellm` CLI（Rust，§8.27.1） | 未开始 | — |
| CLI PKCE 登录与 `/.well-known/litellm-cli-auth` | `commands/pkce_login.py` | §8.27.1 的 CLI 授权服务器，另增 device code | 未开始 | — |
| Claude Code / Codex 配置生成，`up`/`down`，statusline，Codex Stop hook | `claude_settings.py`、`codex_settings.py`、`up.py`、`statusline_script.py` | `litellm configure`、`up`、`down`、`statusline` | 未开始 | — |
| `lite debug claude` | `commands/debug.py` | `litellm debug claude` | 未开始 | — |
| `lite autoroute start/stop`（本机临时 proxy） | `commands/autoroute/` | 网关侧 `router-profiles` 加 `litellm up`；本地试用用 `deploy/compose` | 不适用（附理由） | server 依赖 PG 与 Redis（§4.1），无法作为无依赖的临时进程运行；能力由网关侧智能路由提供 |
| `lite encryption migrate` | `commands/encryption.py` | `litellm admin kek` | 未开始 | — |
| `litellm` / `litellm-proxy` 入口（启动 Python proxy） | `litellm_cli/main.py` | `litellm-server` | 未开始 | — |
| 管理 UI（Next.js） | `ui/litellm-dashboard/` | `console/`（§8.25） | 未开始 | — |
| VS Code 扩展 | `vscode-extension/` | `clients/vscode/`（§8.27.2） | 未开始 | — |
| Terraform provider | `terraform/provider/` | `clients/terraform-provider-litellm/`（§8.27.3） | 未开始 | — |
| Terraform 部署模块（AWS、GCP） | `terraform/litellm/{aws,gcp}` | `deploy/terraform/{aws,gcp}` | 未开始 | — |
| Helm chart | `helm/litellm-helm/`、`helm/litellm/` | `deploy/helm/litellm/` | 未开始 | — |
| Docker 镜像（含 Python） | `docker/`、`Dockerfile*` | `deploy/docker/`（distroless） | 未开始 | — |
| docker compose 快速开始 | `docker/docker-compose.quickstart.yml` | `deploy/compose/` | 未开始 | — |
| Homebrew formula | `packaging/homebrew/lite.rb` | `deploy/homebrew/litellm.rb`（预编译二进制） | 未开始 | — |
| `litellm-core` 打包 | `packaging/litellm-core/pyproject.toml` | 无 | 不适用（附理由） | Python 包；零 Python，不发布任何 Python 包（§2.2） |
| `litellm-proxy-extras`（Prisma 迁移 SQL 包） | `litellm-proxy-extras/` | 无；schema 由 `schema.sql` 内嵌并经 `db init` 初始化 | 不适用（附理由） | 新系统不使用迁移机制（§9），schema 是单一 SSOT 并编译进二进制；不发布 Python 包；全新上线没有历史数据（§13） |
| Helm `migrations-job` | `helm/litellm-helm/templates/migrations-job.yaml` | `db-init` 首装任务 | 不适用（附理由） | 同上 |
| liteadmin（[ENT]） | `enterprise/…/liteadmin.py`、`helm/…/liteadmin.yaml` | console 的管理能力 | 不适用（附理由） | 能力已被 console 覆盖；不得参考 enterprise 代码（§2.4） |
| CloudFormation 部署栈（[ENT]） | 附录 A.3.12 | `deploy/terraform/aws` | 不适用（附理由） | AWS 部署由 Terraform 模块覆盖；不复制 enterprise 内容 |
| Moyai quick-connect | `litellm/proxy/moyai_endpoints.py`、`app/moyai` | 不实现，或按 §8.23.24 实现 | 不适用（附理由）**[设计方决定，经用户授权代决 2026-11-01]** | 只对接 BerriAI 外部产品，没有公开契约；通用的"应用接入"由 CLI OAuth 与 key 签发覆盖 |
| 产品遥测（telemetry） | `litellm/proxy/telemetry/`、`app/(dashboard)/telemetry` | 不实现，或按 §8.23.12 实现 | 不适用（附理由）**[设计方决定，经用户授权代决 2026-11-01]** | 新系统不向厂商回传数据；运维可观测性由 §8.9 提供 |
| Lens 远程适配 | `litellm/proxy/lens/`、`@litellm/lens-ui` | 请求日志 + 用户自己的 OTel 后端，或按 §8.23.13 实现 | 不适用（附理由）**[设计方决定，经用户授权代决 2026-11-01]** | 依赖第三方服务与外部 npm 包，没有公开契约；由请求日志、内置基础 trace 浏览与用户自有 OTel 后端取代 |
| 版本更新检查、博客 feed | `/get/latest_release_info`、`/public/litellm_blog_posts` | `settings/release-check`（默认关闭，开启后访问配置的 URL）；release notes 随 console 打包 | 未开始 | 默认不访问外网（§8.8 的供应链信任原则） |

#### A.4.1 SDK 函数替代

不发布 Python 包（§2.2）。Python SDK 的公开函数按下表由网关 HTTP API 替代，或说明不适用的理由。新增的数据面工具端点统一位于 `/v1/utils/*`，与推理端点一样认证、按 rpm 计数（不计 tpm、不建 billing operation，与 count_tokens 相同，§8.2），只返回调用方有权访问的模型的信息。旧代理中已存在的同类端点（`/utils/token_counter`、`/utils/supported_openai_params`、`/utils/transform_request`、`/model/info`、`/v1/model/info`、`/model_group/info`、`/cost/estimate`、`/reload/model_cost_map`）以下表的新端点验收。

| SDK 函数（证据） | 替代 | 说明 |
|---|---|---|
| `completion`/`acompletion`、`text_completion`/`atext_completion`、`embedding`/`aembedding`、`image_generation`/`image_edit`/`image_variation`、`transcription`/`atranscription`、`speech`/`aspeech`、`moderation`/`amoderation`、`rerank`、`ocr`、`search`、`responses`、`anthropic_messages`、`generate_content`、`interactions`、`a2a` 调用、`create_file`/`create_batch`/`create_fine_tuning_job`、`vector_stores.*`、`videos.*`、`containers.*`、`skills.*`、`evals.*`（`litellm/main.py` 及各端点目录） | 对应数据面端点（附录 A.2） | — |
| `acount_tokens`（`litellm/main.py`）、`token_counter`（`litellm/utils.py`） | `POST /v1/messages/count_tokens`（provider 精确计数或估算，§7.2）；`POST /v1/utils/token_counter`（任意协议请求体，按目标 deployment 的 tokenizer 估算，返回 `tokens`、`method`（exact 或 estimated）、`tokenizer`） | 旧代理 `/utils/token_counter` |
| `encode`、`decode`（`litellm/utils.py`） | `POST /v1/utils/tokenize`、`POST /v1/utils/detokenize`（参数 `model`） | 仅对使用公开 tokenizer 的模型可用；provider 私有 tokenizer 的模型返回 400 |
| `create_pretrained_tokenizer`、`create_tokenizer` | 不适用 | 网关按模型自行选择 tokenizer（`infra-tokenizer`），不存在客户端持有 tokenizer 对象的场景 |
| `completion_cost`、`cost_per_token`（`litellm/cost_calculator.py`） | `POST /v1/utils/cost`：输入 `model` 与 `usage`（或完整响应体），按调用方可见的 deployment 与当前 active `price_version` 计算，返回各计量字段的费用明细与 `price_version` | 旧代理 `/cost/estimate`；已发生请求的权威费用来自 `x-litellm-response-cost` 响应头与 spend 查询，不由该端点重算 |
| `get_model_info`、`get_max_tokens`、`get_llm_provider`、`get_supported_regions`、`get_provider_info` | `GET /v1/models/{id}?expand=model_info`：上下文窗口、最大输出、provider、模式、能力标志、价格（含 cache、分层、service tier）、区域 | 旧代理 `/model/info`、`/v1/model/info`、`/model_group/info` |
| `supports_*` 全部 35 个（`supports_function_calling`、`supports_vision`、`supports_reasoning`、`supports_prompt_caching`、`supports_response_schema`、`supports_web_search`、`supports_pdf_input`、`supports_audio_input/output`、`supports_tool_choice`、`supports_parallel_function_calling`、`supports_computer_use`、`supports_url_context`、`supports_native_streaming`、`supports_system_messages`、`supports_embedding_image_input` 等，`litellm/utils.py`） | 同上，`model_info.capabilities` 对象中的同名布尔字段 | 一个端点返回全部能力，不为每个函数单独设端点 |
| `get_supported_openai_params`、`get_standard_openai_params` | `GET /v1/utils/supported_params?model=&protocol=`：返回该 group 下各 deployment 参数支持表的交集与并集，以及 `unsupported_params` 策略 | 旧代理 `/utils/supported_openai_params` |
| `get_optional_params` 及各 `transform_request`（`ProviderConfigManager`） | `POST /v1/utils/transform_request`：dry-run，返回将发往上游的请求（凭证与签名已脱敏）、选中的 deployment、桥接器与有损字段 | 需 `Capability(transform_debug)`，因为结果暴露 deployment 与上游细节；旧代理 `/utils/transform_request` |
| `get_valid_models` | `GET /v1/models` | 含通配 group 的展开（§8.4.2） |
| `register_model`、`model_cost`（全局 dict）、`get_bundled_model_cost_map` | 管理 API `price-overrides`（自定义模型与价格）、`catalog-versions`（查看/激活/导出目录） | 运行时改价必须版本化（§8.8）；旧代理 `/reload/model_cost_map` 由目录刷新任务替代 |
| `register_prompt_template` | deployment 的 `prompt_template` 配置（管理 API） | — |
| `validate_environment`、`check_valid_key` | 管理 API `POST /admin/v1/credentials/{id}/test`、`POST /admin/v1/deployments/{id}/test`（最小真实调用，计费归 `platform-system`/`org-system` team，与 §8.3 探活相同） | — |
| `health_check`/`ahealth_check` | 管理 API `POST /admin/v1/deployments/{id}/health-check` 与 §8.3 主动探活 | — |
| `completion_with_retries`、`responses_with_retries` | 网关 Router 重试（§8.3）与 `litellm.num_retries` | — |
| `batch_completion`（多模型）、`abatch_completion_fastest_response` | 见 A.3.13.1（多模型批量拒绝；fastest_response 改为 group 策略） | — |
| `mock_completion` | `litellm.mock`（A.3.13.6） | — |
| `stream_chunk_builder` | 不适用 | 客户端侧的流聚合工具；需要完整结果的客户端使用非流式请求，或使用官方 SDK 的流聚合 |
| `trim_messages`、`get_token_count` | 不适用 | 客户端侧的上下文裁剪工具；可用 `/v1/utils/token_counter` 自行实现。网关侧的上下文压缩由压缩插件提供（§8.23） |
| `Router`（`litellm/router.py`，作为库使用） | 网关本身（model group、deployment、routing policy 经管理 API 配置） | 见下方说明 |
| `Cache`（`litellm.caching.Cache`） | 网关响应缓存（§8.5）按 group 配置 | — |
| `BudgetManager`（`litellm/budget_manager.py`） | 预算实体与 `budget-balances` 查询（§8.2、§8.11） | — |
| 自定义 `CustomLLM`、`CustomLogger`、`CustomGuardrail`、自定义 adapter（`adapter_completion`） | 追加 spec（§7.4.6）、webhook 集成（§8.19）、`generic_guardrail_api`/CEL（§8.20）、桥接矩阵（§7.5） | 零 Python，不执行用户代码 |
| 内部工具函数（`validate_and_fix_openai_messages`、`get_end_user_id_for_cost_tracking`、`get_requester_metadata`、`ProviderConfigManager` 等） | 不适用 | 非公开契约，由网关内部实现 |

`Router`、`Cache`、`BudgetManager` 等"作为库使用"的能力由网关本身提供，Rust crate 的对外承诺见 §2.2。
