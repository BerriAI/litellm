# LiteLLM 纯 Rust 重构 · 总路线图（Master Roadmap）

> **For agentic workers:** 本文件是阶段级路线图，不含可直接执行的步骤。每个阶段在开始前按 superpowers:writing-plans 单独编写阶段计划（P0 计划见 `2026-11-01-rust-rewrite-phase0-foundation.md`），再用 superpowers:subagent-driven-development（推荐）或 superpowers:executing-plans 逐任务执行。

**Goal:** 把设计文档的全部章节与附录 A 能力矩阵按依赖顺序切分为 P0–P12 十三个阶段外加一条 P0-R 调研轨，每个阶段有明确的入口、退出条件与可追溯的设计条目。

**Architecture:** 依赖方向沿用设计 §5.2（util → domain → ports → app → infra/api → server），阶段顺序沿用 §8.12 的启动顺序（配置 → secret/KEK → PG/schema → Redis → LISTEN/快照 → 目录 → 授权评估 → 调度器 → 监听）和 §4.2 的请求生命周期（认证 → 准入 → 路由 → 计费 → 调用 → 结算）。先落纯领域规则与测试入口，再落持久化与基础设施，然后是单次调用主干，最后向外扩展端点族、provider、MCP、身份、集成、平台功能、管理面与交付物。

**Tech Stack:** Rust 1.98.0（edition 2024）、tokio、axum、SQLx（`query!` 编译期校验）、PostgreSQL ≥ 15、Redis（可为 Cluster）、rust_decimal、rmcp、OTel/Prometheus；console 为 TS + React + Vite；测试用 testcontainers 与 Node 官方 SDK 子进程。

**Spec:** `docs/superpowers/specs/2026-10-31-rust-rewrite-design.md`（正文 §1–§17、附录 A）。参考源（只读）：主 checkout `/Users/aidenpan/RustroverProjects/litellm` 的 `main` = `a713ed6bab`。

## Global Constraints

- 工具链：`rust-toolchain.toml` 固定 `1.98.0`，edition 2024（§3）。
- 构建：根 `Cargo.toml` 定义 `[profile.release-fast]`（inherits release，放宽 codegen-units/lto，`debug-assertions = false`，`overflow-checks = false`）；一切 build/test/run/check 带 `--profile release-fast`。
- 测试：唯一入口 `cargo test --profile release-fast --test test_suite`；测试只在 `tests/test_suite/`（package `litellm-test-suite`）；生产代码无 `#[cfg(test)]`；测试临时目录在 `dist/` 下（§11）。
- 数据：不使用模拟数据。provider 行为用真实录制或 live；纯领域规则用设计文档中的值或参考仓库中已验证的 golden 数据（引用源路径）；计费、准入、预算、Responses 存储一律用 testcontainers 上的真实 PG 与 Redis，不写内存版 repo（§11）。
- 代码：`#![deny(warnings)]`、`cargo clippy --profile release-fast -- -D warnings`；生产代码禁止 `unwrap/expect/panic!`、禁止 `let _ = fallible()`。
- DB：`scripts/schema.sql` 是唯一 DDL，不用迁移；`sqlx::query!`/`query_as!` 编译期校验；禁止动态 SQL 与 `SELECT *`（§3、§9）。
- 分层：`domain/app/ports/infra/api/util`，依赖白名单由 `xtask deps` 强制（§5.2）。
- 零 Python：仓库、构建、测试、工具、hook、镜像中不得出现 Python（§2.4），由 `xtask zero-python` 强制。
- 许可证：不得读取或移植 `enterprise/` 与 `litellm/proxy/enterprise/` 代码，[ENT] 能力按公开行为黑盒重写（§2.4）。
- 编译纪律：迭代期只用 `cargo check --profile release-fast`；每个任务只跑本任务过滤后的测试；同一时刻只有一个编译（subagent 串行）；每个阶段末尾只做一次全量 build + test。
- 提交：`<type>(<scope>): <subject>` + 正文 + `Co-Authored-By: Claude Opus 4.6 <noreply@anthropic.com>`；只在 `feature/rust-rewrite` 本地提交，不 push。

## Review Focus

路线图层面最容易出问题、而单个阶段的测试不会自然覆盖的五类情况，各自在所属阶段计划中加测：

- **跨阶段插入的关键路径步骤**：§8.12 启动顺序中的授权评估（P6 插入）与 §4.2 第 10 步请求日志入队（P10 接入）。期望：插入后不改变其他步骤的顺序与失败语义；P6、P10 各加一条"完整启动/请求步骤顺序"测试。
- **schema.sql 逐阶段增长**：每个阶段追加表时，前一阶段的 `query!` 宏与 `schema_meta` hash 必须同步更新。期望：每阶段退出时 `cargo sqlx prepare --check` 通过且 `schema_meta` 启动校验测试通过。
- **价格版本跨阶段一致**：P0 的 `PriceVersion` 语义、P1 的 `catalog_versions` 持久化、P2 的准入固定价格版本必须是同一类型。期望：P2 加"准入后修改覆盖价不影响已准入 operation 的结算金额"测试。
- **domain 纯函数与 Redis Lua 的双实现风险**：滑动窗口、cooldown、预算判定在 domain 只实现一次，Lua 只做原子封装（§11）。期望：P2/P3 用同一组表驱动用例在真实 Redis 上逐项对照 domain 结果。
- **附录 A 状态漂移**：各阶段只把本阶段验收的行改为"已验收"。期望：每阶段退出时 `xtask parity`（P12 落地前用人工核对清单）确认本阶段行均有 test_suite 用例 id。

---

## 阶段总览

| 阶段 | 名称 | 目标（一句话） | 主要设计章节 | 依赖 |
|---|---|---|---|---|
| P0 | 清理、骨架与领域基础 | 删除旧实现，建立 workspace、唯一测试入口、零 Python 与依赖门禁、util 移植和 domain 纯规则 | §2.4、§3、§5.1、§5.2、§6.1（值对象）、§6.2（基础）、§6.4、§6.5、§6.6、§8.2/§8.3/§8.7.1/§8.8 的纯规则部分、§12 的 util/cost/FSM 行 | 无 |
| P0-R | 第一阶段调研与冻结（并行轨，无生产代码） | 完成设计要求"在实现计划第一阶段"完成的核实、原型与门槛冻结 | §10、§15、§17、§8.17.4 表 B、§8.18.0、§8.23.25、附录 A.2 待核实路由 | 无（与 P0 并行） |
| P1 | 持久化、配置快照与基础设施 | 网关进程能按 §8.12 启动顺序启动并 ready：PG/schema、Redis、secret/KEK、出站 HTTP、目录版本、选主调度器 | §4.1、§5.3、§7.3.5（凭证类型）、§8.8（infra）、§8.9（日志）、§8.12、§8.13、§8.14、§8.16（框架）、§9（基础表）、A.3.5 | P0 |
| P2 | 认证、准入与计费核心 | 一次计费调用在 PG 中有完整的意图、预占、结算与恢复，限流在真实 Redis 上与 domain 结果一致 | §6.1、§6.3、§8.1、§8.2、§8.7、§8.7.1（repo）、§8.19.3（outbox 写入）、§8.11.3（key 用例）、A.3.3.1、A.3.7（virtual key） | P1、P0-R 的性能门槛冻结 |
| P3 | 单次调用推理管道、Router 与核心 provider | `/v1/chat/completions`、`/v1/messages`、`/v1/embeddings`、`/v1/models` 等经 15 个样板 provider 端到端可用，官方 SDK 契约测试通过 | §4.2、§4.3、§6.5（映射）、§7.1–§7.5、§8.3、§8.4、§8.5、§8.6、§8.14.1、A.1（样板）、A.3.4/A.3.6/A.3.13 | P2；15 个样板 provider 的凭证与真实录制 |
| P4 | 端点族：Responses、Realtime、异步作业、托管资源、Passthrough | 四种管道形态全部落地，Responses 有状态语义与 background、realtime 回合计费、batch/fine-tune/video 作业、托管资源 1:N 绑定 | §8.15、§8.18、§8.23.11、§7.5.4、A.2 推理类能力域 | P3 |
| P5 | Provider 家族全量 | 附录 A.1 其余约 200 个 provider 按五个家族实现并验收；需要 PG 计数或覆盖价的计价 | §7.3、§7.4.6、§6.4（免费额度与训练覆盖价）、§8.18.3（各族 provider）、A.1 | P4；各家族凭证与录制 |
| P6 | 身份、SSO、SCIM 与授权机制 | 本地账户、OIDC/SAML、SCIM、JWT/OAuth2、IP 控制；离线授权文件与 FeatureId 门控 | §8.1（UI 登录）、§8.17、§8.21、§8.23.23、§8.11.1、A.2 身份域、A.3.7、A.3.12 | P2（P3 之后即可开始） |
| P7 | MCP 网关与 sandbox-runner | MCP 下游/上游全部传输与认证、会话多实例、OAuth 授权服务器、stdio 隔离执行 | §8.10、§8.21.11、§8.11.5、A.2 MCP 与 Tool 管理 | P6（授权服务器需要用户登录与授权门控）、P4（tool bridge） |
| P8 | 集成、guardrail、告警与可观测性映射 | outbox 排序器与目的地投递、全部 callback 集成、64 个 guardrail 驱动、27 种告警、OTel/Prometheus 映射 | §8.9（映射）、§8.19、§8.20、§8.22、§8.11.6/§8.11.9、A.3.1/A.3.2/A.3.8 | P4（附属 operation）、P6（门控） |
| P9 | 平台功能与智能路由 | prompt、策略引擎、skills、memory、harness、A2A、RAG、search、压缩、workflows 等与五种智能路由 | §8.23、§8.24、§8.5（语义/对象缓存）、A.2 平台域、A.3.9 | P7（sandbox-runner）、P8（guardrail/策略挂载） |
| P10 | 管理 API、控制台与请求日志 | `/admin/v1` 全部资源、新控制台全部页面、请求与错误日志 | §8.11、§8.23.18、§8.25、§8.26、A.2 管理域、A.3.11 | P2–P9 的用例层 |
| P11 | CLI、客户端与部署交付物 | `litellm-client`、`litellm` CLI、VS Code 扩展、Terraform provider、distroless 镜像、Helm/compose/terraform/homebrew | §2.2、§8.27、A.4、A.4.1 | P10 |
| P12 | 对等验收、性能与上线门禁 | 附录 A 100% 验收、严格发布模式、压测、离线回放、灾备与回滚演练、切换 runbook | §1、§2.1、§10、§11（严格模式）、§13、§13.1、附录 A | P0–P11 全部 |

阶段顺序相对任务说明中的建议做了一处调整：**身份与授权（P6）放在 MCP（P7）之前**。依据：§8.10.12 网关授权服务器的 `/authorize` 需要已登录用户（§8.21.10 本地账户/SSO 会话），且部分 MCP 能力受 §8.17 FeatureId 门控；反过来身份域不依赖 MCP。

## 各阶段细节

### P0 清理、骨架与领域基础

- **目标**：删除旧实现（§5.1），建立 workspace 与唯一测试入口，落地零 Python 与依赖白名单门禁，移植 util，实现 domain 的全部纯规则并达到 100% 覆盖。
- **覆盖设计章节**：§2.4（仓库扫描与 hook）、§3、§4.3（`RequestId`）、§5.1、§5.2、§6.1（`LimitPolicy`、`Budget` 周期、预算判定）、§6.2（基础判定）、§6.4（Usage/ServiceUnit/UsageDetail、归一化表、目录字段映射、token 与线性单位计价）、§6.5（`DomainError`）、§6.6（全部状态机）、§8.2（滑动窗口、预算判定）、§8.3（cooldown 触发规则与健康 FSM）、§8.7.1（结算依据矩阵与迁移表）、§8.8（`PriceKey`、`PriceVersion`、off-peak）、§8.17.10（状态求值）、§8.22.2（预算阈值判定）、§12（util、domain::cost、circuit-breaker FSM）、§14（设计 ADR-003/009/021/023/028）。
- **入口条件**：设计文档已定稿；参考 checkout 位于 `a713ed6bab`。
- **退出条件**：P0 计划全部任务完成；阶段末一次 `cargo clippy`/`build`/`test` 全绿；`litellm-domain` 行覆盖率 100%；`xtask zero-python` 与 `xtask deps` 对真实仓库零违规。P0 不使附录 A 任何行变为"已验收"（只交付规则，没有对外能力），这一点在本阶段 Review 中显式记录。
- **依赖**：无。
- **计划文档**：`2026-11-01-rust-rewrite-phase0-foundation.md`。

### P0-R 第一阶段调研与冻结（并行轨）

不产生生产代码，结果写入 `docs/adrs/` 或附录 A 状态列（附录 A 的状态列本就由实现过程维护）。每项都是后续某阶段的入口门禁：

| 编号 | 内容 | 设计依据 | 门禁对象 |
|---|---|---|---|
| R1 | 读参考源码核实全部"待核实/未核实"事实（§8.18.0 旧行为、§8.19.2 少数 callback 端点、`conduct` guardrail 底层 API、§8.23.22 合规规则、§8.23.21 UI 插件安全模型、附录 A.2 运行时注册路由与多处定义路由的生效者），更新附录 A 状态 | §17、§15"盘点盲区" | 各结论所属阶段的入口 |
| R2 | §8.17.4 表 B 中 4 项 `enterprise/` 能力到 FeatureId 的归类（只按文件名与公开行为） | §17 | P6 入口 |
| R3 | 冻结压测硬件、数据库 RTT、同步复制拓扑、负载模型与发布门槛（含 Session 合并事务时延、AsyncJob 轮询吞吐、outbox 单批 5000 行时延） | §10、§17 | P2 入口（计费事务实现前） |
| R4 | `rmcp` 对 Redis 会话恢复的原型验证（在独立 scratch worktree 中，结论写 ADR） | §15、§8.10.5 | P7 入口 |
| R5 | `samael` 维护状态评估与 xmlsec1 薄 FFI 备选结论（2026-11-03 由 `adr_034` 取代：SAML 验签改走纯 Rust `bergshamra`，原结论见 `adr_009`） | §15、§8.21.4 | P6 入口 |
| R6 | 冻结离线回放验收的覆盖范围、偏差阈值与对比字段 | §13、§17 | P12 入口 |

各 provider 家族的"费用上界与未知用量核对能力矩阵"按 §17 在对应适配器实现前确认，作为 P3（样板 15 个）与 P5（各家族）的入口条件，而不放在 R 轨。

### P1 持久化、配置快照与基础设施

- **状态**：已退出（核心退出），live 验收待凭证。P1 计划 Task 1–29 完成，整分支终审及复审通过；全量 1116 passed、0 failed，`crates/domain/src` 行覆盖率 100%。A.3.5 云后端（AWS/GCP/Azure KMS 与 Secret Manager）、RDS IAM、Vault、CyberArk、Redis Cluster 与远程网络用例因凭证未到位保持"实现中"（D31，缺失变量见 P1 计划 Task 29 Step 6）。转入 P2：后台任务监督（P1 终审 M-8：长期后台任务提前结束或 panic 须即时告警并使就绪 fail closed，见 P1 计划"P2 交接"）。
- **目标**：`litellm-server` 按 §8.12 启动顺序启动并 ready（授权评估步骤除外，P6 插入）。
- **覆盖**：§4.1（`--role`、`/health/live|ready`、连接池隔离、入站上限、CORS 配置项）、§5.3（ArcSwap 分片快照、pool 生命周期）、§7.3.5（`credential_kind` 枚举与结构校验）、§8.8（infra-catalog：内嵌快照 upsert、`catalog_versions` 完整内容、active 版本、刷新任务与完整性策略、`xtask catalog-sync`）、§8.9（tracing JSON 日志 + SecretRedactor 接线）、§8.12、§8.13、§8.14（UrlPolicy）、§8.16（JobScheduler、advisory lock、`leader_epoch`、实例心跳）、§9（租户、配置、目录、job_runs、instance_heartbeats 等基础表）、§12（http、cloud-auth、secrets、redis、catalog、tokenizer 行；cache-memory 移 P3、HF tokenizer 移 P5，见下"范围调整"）、§13.1（PG 持久性前提）、设计 ADR-006/007/013/020/025/026。
- **入口**：P0 退出。
- **退出**：真实 PG/Redis 上的测试覆盖：revision 递增与回滚、LISTEN 断线重连后先订阅再快照、局部重载不跳过其他组织、KEK 轮换门槛、`schema_meta` 不一致拒绝启动、两个 leader 交错时旧 leader 事务因 `leader_epoch` 被拒（§11 表对应行）；附录 A.3.5（9 个 secret 后端）、A.2 `/health/*` 行验收。
- **依赖**：P0。
- **范围调整（P1 执行期，计划 D22、D23、D24、D31）**：
  - D22：分区预创建与清理任务（原归 P1）移到 P2，随首个分区表 `spend_events`；分区 DDL 由 `schema.sql` 的 PL/pgSQL 函数承载，Rust 侧静态调用。
  - D23：§12 的 `infra-cache-memory` 行移到 P3（与 `CacheStore` port、A.3.4 local 后端一起，P1 无消费方）；HF tokenizer 移到 P5（随需要它的 provider 家族），P1 的 tokenizer 只交付 tiktoken（`o200k_base`、`cl100k_base`）。
  - D24：A.2-g49 的 `/health/*` 行重新分配，P1 只验收 `/health/liveliness`、`/health/liveness`、`/health/readiness` 的 GET 与 OPTIONS 共 6 行（新路径 `/health/live`、`/health/ready`，无旧路径别名）；`/health`、`/health/latest`、`/health/history`、`/health/deployment_warnings`（GET/PATCH）、`/health/readiness/details`、`/health/test_connection` → P10；`/health/backlog`、`/health/drain`、`/health/shared-status` → P3；`/health/services` → P8；`/health/license` → P6；独立端口 `/health` 与 `/metrics` → P8。
  - D31：P1 退出分两层：核心退出（P2 入口）= 除云凭证 live 组外全部测试通过；A.3.5 验收 = 对应后端在凭证到位后以 `LITELLM_TEST_MODE=release` 通过才记"已验收"，凭证未到位的行保持"实现中"，在 P12 parity 前补齐（A.3.5 云后端、Vault、CyberArk，以及 Redis Cluster 路径）。
  - 部署文档（P11）携带项：网关 DB 角色需要 `pg_monitor`（`pg_stat_replication` 的 `sync_state` 可见），否则持久化就绪检查 fail closed（`adr_013`）。

- **Phase 0 终审转来（P1）**：(M5) 将持久化的 domain 类型尚无 serde：`Usage`、`UsageDetail`、`CostBreakdown`/`Meter`（`price_missing`、cost lines）、`SettlementContract`——P1 设计其持久化形态（含 jsonb 形态与往返测试），与 `settlement_contract` 列、`settlement_basis` 可空、目录条目失败隔离、`arbitrary_precision` 等已记 carry 一并落地。

### P2 认证、准入与计费核心

- **目标**：Call 形态第 1、1a、3、5、6、8、10 步的认证、准入与计费部分在真实 PG/Redis 上成立。
- **覆盖**：§6.1（实体、EndUser 自动创建与配额行锁、key 轮换/待领取/领取、级联矩阵、ServiceAccount）、§6.3（资源归属、解析顺序、grants）、§6.4（`UsageEvent`、CostBound 规则表）、§8.1（key 格式、缓存、负缓存、bootstrap、管理调用角色来源）、§8.2（每作用域 Lua、补偿、锁顺序、硬预算 PG 事务、Redis 降级、优先级配额判定）、§8.7、§8.7.1（`BillingRepo` 全部迁移、租约、恢复、积压隔离、归档、墓碑）、§8.19.3（业务事务写 `event_outbox`）、§8.11.3（key 用例与幂等，HTTP 在 P10）、A.3.3.1、A.3.3（限流类 hook 与两项"不适用"）、设计 ADR-004/005/010/012/027。
- **入口**：P1 退出；R3 性能门槛已冻结（已完成：`docs/adrs/adr_007_performance_gates_and_benchmark_baseline.md`，G1–G9）。
- **G3 热点账户门槛先测（adr_007）**：G3（同租户热点账户吞吐，150 计费请求/s 打到单一组织）是最可能不通过的门槛，在估计包络下热点组织上限约 200 计费请求/s，很可能触发设计 §15 的账户分片评审。P2 在准入/结算事务的最小可测实现完成后**立即**按 adr_007 §5 的方法测量 G3（含 `budget_accounts` 加锁后的语句上限核对），早于在热点账户路径上叠加更多功能；效率 `Θ_hot / Θ_max` < 0.7 先修实现，≥ 0.7 立即发起 §15 分片评审，评审结论回写设计后再继续 P2 其余工作。
  - **执行期回写（P2 计划 D2，正式记录见 `adr_022`，修订 adr_007 §6 G3 与 §7）** **[设计方决定]**：P2 没有推理端点，G3 的吞吐部分（150 req/s 完成率与错误率、`Θ_hot`、效率）以 test-suite 的事务级驱动 `bench_hot_account` 按 adr_007 §5 的协议测量，判定公式与数值不变；G3 含 HTTP 往返项的两个延迟上限在 P3 首个端到端路径可运行时由 k6 正式测量（见 P3 节），失败阻塞 P3 退出与切换。
  - **[用户决定]（P2 计划 E-G3-1，2026-11-01、2026-11-02）**：2026-11-01 用户选择"先跑冒烟，正式环境以后补"，Task 9 只做本地不符合 adr_007 §2 环境的冒烟（`non_conforming`，不构成判定）；2026-11-02 用户临时解除 G3 门禁对 P2 后续任务的暂停，P2 工作继续。adr_007 §2 环境上的 G3 事务级正式测量**仍是 P2 退出的前提**（用户提供环境后按 P2 计划 Task 9 记录的流程运行）；失败时按 adr_007 §7 处理（效率 < 0.7 修实现，≥ 0.7 发起 §15 账户分片评审），可能返工解除暂停后完成的热点账户路径工作。
- **两层退出（P2 计划 D31，同 P1 D31）**：**核心退出**（P3 入口）= 除 live 组外全部测试通过 + G3 事务级正式测量有符合 adr_007 环境的结论；**live 验收**（PG 真实同步副本故障切换、Redis 主从切换/Cluster）在凭证与环境到位后以 `LITELLM_TEST_MODE=release` 通过才记"已验收"，此前不阻塞 P3，阻塞 P12 对等门禁 **[用户决定：凭证与环境由用户提供]**。
- **A.3.3.1 中不在 P2 的行（P2 计划 Task 18、E-T18-1）**：D-P4（未授权的 `priority_reservation`）→ **P6**（授权机制）；D-BT1、D-BT2（batch 的 tpd 预占与 enqueued tokens 释放）→ **P4**（P2 交付 `enqueued_tokens` 作用域与 tpd 原语）。执行期回写（P2 Task 21、24）：P2 决定的错误码（`AdmissionFailure::code()`）已由准入编排的具名用例覆盖；仍含 HTTP 状态码或响应头写出的 D-* 行（D-W1、D-T1、D-R1、D-H1、D-H2、D-B2、D-PTU1）记"实现中"，在 P3 推理端点上验收；D-S1 的 `session_budget_exceeded` 错误码随 agent session 在 P9（见设计附录 A.3.3.1）。
- **P2 退出的本地用例（执行期回写，P2 Task 21）**：Redis 主从切换长流 = `app::admission::e2e::long_stream_survives_redis_connection_loss`（live：`app::admission::live::redis_replica_switch_long_stream`），EndUser 上限并发的 Redis 许可释放 = `app::admission::e2e::failed_admission_releases_redis_permits`，被拒调用方不建 EndUser = `app::admission::e2e::rejected_principal_creates_no_end_user`，embeddings 2048 的 2+1 次事务 = `app::admission::e2e::attached_and_fan_out_ops_share_transactions`。
- **退出**：§11 表中计费相关行全部通过（并发竞争最后一份预算、三个时点 kill -9、ACK 丢失重放、跨月、EndUser 上限并发、自动轮换领取、结算依据矩阵四种结局、PG 故障切换在途长流、uncertain 积压隔离、Redis 主从切换长流）；A.3.3.1 的 D-* 行为差异用例在真实 Redis 上通过；A.3.7 virtual key 行验收。
- **Phase 0 终审转来（P2）**：(M1) PartialEvidence 在上游未报告 input 时按 0 计——流在最终 usage 块前中断的 OpenAI/Gemini 调用会少计 input：结算改用准入时的 prompt 计数作为已观测 input，并定义 `PartialTokens` → `Usage` 的转换后再进入 `apply`；(M2) 重复终态事件的约定：billing 返回 `AlreadyFinal`，其他状态机返回 `InvalidTransition`，P2 handler 统一按"终态重复 = 幂等成功、返回已有结果"处理并有用例；(M7) `Usage::default()` 的 `usage_source = Upstream`，估算器必须显式设置 `Estimated`，加断言用例。
- **依赖**：P1。
- **P2 交接（P1 写定、P2 落地的契约，详见 P1 计划"P2 交接"一节）**：
  - `billing_operations` 的结算列 DDL（D32）：`settlement_contract text NOT NULL CHECK (… IN ('metered','price_contract'))`、`settlement_basis text CHECK (… IN 五个取值)`，且只有人工 `resolve` 的 settled 行 basis 为空；Rust 映射使用 domain 的 `SettlementContract::name/FromStr`、`SettlementBasis::name/FromStr`。
  - 组织的 `config_revision` 行（PF12）：`schema.sql` 的 `AFTER INSERT ON organizations` 触发器自动写入；P2 建组织只需 `INSERT INTO organizations` 并在同事务 bump `Org(id)`，不得另写 `config_revision` 行。
  - 分区预创建与清理（D22）：`schema.sql` 增加 `litellm_ensure_partitions(parent regclass, granularity text, ahead integer)` 与 `litellm_drop_partitions_before(parent regclass, cutoff timestamptz)`，任务体经 `Job` trait 注册，事务以 `fence` 开头。
  - Principal 缓存失效订阅 `SnapshotHandle::subscribe_invalidations()`（失效范围最多到单个组织，ADR 016）。

### P3 单次调用推理管道、Router 与核心 provider

- **目标**：数据面核心端点经 15 个样板 provider 端到端可用（§2.1 列出的核心数据面细节）。
- **覆盖**：§4.2（Call 形态 1–9 步与第 10 步除请求日志外的部分）、§4.3、§6.5（`AppError` 与 api-http 映射表）、§7.1–§7.5（protocol、ports::provider、样板适配器、声明式 spec 引擎、18 个对话桥接器）、§8.3（候选选择、连续性域、亲和、重试、fallback、截止时间、流式提交点）、§8.4（含 §8.4.1 请求级参数与 BYOK、§8.4.2 通配与模型发现任务）、§8.5（L1/L2 精确缓存与逐次授权）、§8.6、§8.14.1、§8.9（请求/路由指标与 span）、§12（protocol、providers、inference 行，另含自 P1 移入的 `infra-cache-memory`，D23）、设计 ADR-001/002/008/015/016/017/018/024/036/037。
- **入口（执行期回写，P3 计划 D1、E-LIVE-1）**：**Part A 入口** = P2 核心退出，且样板 provider 的费用上界能力矩阵已确认（§17，已写入设计 §7.3.8）；**Part B 入口**（P3 退出的前提，不阻塞 Part A 与核心退出）= 15 个样板 provider 凭证到位并完成真实响应录制（§11），ollama 本机安装并拉取模型（用户已决定先不安装，见"live 验收欠账登记"）。
- **G3 正式测量（adr_007，k6）**（执行期回写，P2 计划 D2，`adr_022`）：G3 含 HTTP 往返项的两个延迟上限（`Q50 ≤ Ceil_call,50 + 2·(H_adm + H_set)`、`Q99 ≤ Ceil_call,99 + 8·(H_adm + H_set)`）在本阶段首个端到端推理路径可运行时，按 adr_007 §5 的原方法（k6 `constant-arrival-rate`、§2 环境）正式测量，数值与公式不变；失败阻塞 P3 退出与切换，处理规则按 adr_007 §7。G3 的吞吐部分已在 P2 以事务级驱动测量（P2 退出前提），本项不替代它。**P3 的测量方法偏差（执行期回写，P3 计划 E-T31-1 至 E-T31-3、E-T31-2 ④）** **[设计方决定]**：P3 的 G3 后台负载为热点组织 150 req/s、其他组织 500 req/s 的 chat 负载与 outbox 注入器（总流入 5000 events/s 减去 G3 流量自身的结算流入，约 3850 events/s），省略 Background Responses、Resource、AsyncJob 与并行 realtime 会话（这些端点在 P4、P5 才存在，合计 16.5% 份额以 chat 代替），因此偏离 adr_007 G3 与 §4 原文；P3 的 G3 延迟结论是**临时结论**，在 P4、P5 端点就绪后、最迟在切换前（§13 门禁 3）以完整混合负载重测，重测结果取代 P3 结论。adr_007 规定方法变更须经 ADR，记录该偏差的 ADR 由控制方裁定编号与写入（见 `p3-plan-writeback-notes.md`，Task 45 未写）。
- **PTU 计提的统计族（P2 计划 E-T24-1，[设计方决定]；已决定，P3 计划 D6）**：引入 `EndpointFamily::Provisioned`（持久化名 `provisioned`），PTU 固定成本计提改用它，不再计入 chat 用量；已回写设计 §6.4、§8.16。
- **P2 转来的准入接线（执行期回写，P2 计划 E-T21-1、E-T21-2、E-T21-4、E-T21-5、E-T21-6、E-T23-2）**：
  - `[ratelimit] fail_open`（网关级，默认 false）随请求路径接线，连同 `LocalLimiter` 所需的存活实例数来源（E-T23-2 修订 E-T21-2 的"23b 接线"）；
  - **[用户裁定 2026-12-06：ruling 77]** 客户端 `max_tokens` 超过模型容量改为 400 拒绝并写明上限，不再收紧；下一句为历史记录。
  - 发往上游的 `max_tokens` 一律用收紧后的输出上界（P3 计划 D7，E-T21-5），parity 用例 `chat_max_tokens_above_capacity_is_tightened` 记录与旧系统（原值透传）的差异，附录 A.3.3.1 增 D-T5 行；
  - 请求头 `x-litellm-priority` 解析后填入 `CallPlan.requested_class`，只能降级（E-T21-4）；
  - `AdmissionFailure` 到 HTTP 的映射：`code()` 是错误码唯一来源，503 类别取 `unavailable()`，`invalid_plan` 映射 500 并记 ERROR；429 的 `retry-after`/`reset_at` 与 `x-ratelimit-*` 头的写出；附录 A.3.3.1 的 D-W1、D-T1、D-R1、D-H1、D-H2、D-B2、D-PTU1 在本阶段验收后改记"已验收"（E-T21-1）；
  - dispatch 前时延的上界 `inference::pre_dispatch_bound = cache.lookup_timeout + 2 x postgres.admission_statement_timeout` 已在本阶段出现，要求 `billing.lease_ttl` 不小于它的 10 倍，否则 `check-config` 与启动以退出码 2 失败（P3 计划 D11，E-T21-6、E-T23-2）；P5 guardrail 超时加入同一函数；
- **退出**：§11 表中路由/流式/缓存/桥接相关行通过（提交点前后失败、提交点后中途续写、全组熔断、连续性域、亲和、缓存授权、`n>1` 桥接 400、18 个桥接器录制用例、请求级控制参数、通配 group）；官方 Node SDK 契约测试（chat/messages 流式与错误）通过；附录 A.1 中 15 个样板 provider 按 **"原生端点 ∩ Call 端点 {chat、msg、tc、emb、ct}"，另加 resp（openai、azure、xai 作为桥接器 B2、B4 的目标）**验收（P3 计划 D14，其余原生端点随 P4 端点族验收，行状态在全部端点验收前保持"实现中"）、A.2 Chat/Messages 能力域、A.3.4（内存与 Redis）、A.3.6（基础路由，含 continuation_prefill，P-18）、A.3.13（除 13.5）验收。
- **两层退出（执行期回写，P3 计划 D1，控制方已接受，以 Part A 自足为前提，P-16）** **[设计方决定]**：**核心退出** = Part A 全部通过（含本地门禁，不依赖上游录制，Part A 的管道用例以 compat spec deployment 调用上游，P-1），允许 P4 中不依赖录制的任务开工；**P3 退出**（本节"退出"的原义）另需 Part B 全部在 `LITELLM_TEST_MODE=release` 通过，并含 G3 的 k6 正式测量；在此之前 A.1 与 A.2 中依赖录制的行保持"实现中"。用户已决定不安装 Ollama，P3 退出当前不可达，如实保持"实现中"（E-LIVE-1，见"live 验收欠账登记"）。
- **执行期裁定摘要（P3 计划"设计方决定"D1 至 D46、预检裁定 P-1 至 P-26、执行期裁定 E-T3-1 至 E-T31-3、E-LIVE-1，全文见计划，设计回写见 §14 与各章 [实现期回写] 标注）**：① 分层与 crate：不建 `litellm-test-support`（D12、P-12），`AdmissionService` 是账本编排的唯一入口（D4），provider 端口返回 `BoxFuture`（D42）；② 路由：候选选择唯一顺序与单一熔断器模型（`adr_028`），亲和读取与限流并发发出（D21），提交点后可在 group 开启时换 deployment 续写（D46，用户决定 P-18，`adr_029`）；③ 计费与安全：发往上游的 `max_tokens` 用收紧值（D7），不可界定的调用在硬预算下 402 `cost_unbounded`（E-T10-1），对冲败者的计费语义（E-T22c-1），非全局 deployment 不走出站代理且一切租户可控目标直连（E-T5-2）；④ 配置与运维：新增引导配置键、`allow_private_cidrs` 的禁止底线、关停最坏耗时约 `2 x shutdown_grace + 5 s`（E-T26-3）；⑤ 推迟：上游模型信息刷新到 P5（D35），`litellm_deployment_state` 到 P8，provider-budget-routing 等到 P9，responses_api_deployment 到 P4（D16）。**组织数据保留检查已由用户裁定**（2026-11-05）：缓存条目 TTL 取缓存 TTL、组织请求日志保留期与 team 的 body_retention_days 的最小值，保留期为 0 即不缓存，由 P3 Task 45b 接入（设计 §8.5、`adr_026`）。
- **依赖**：P2。

### P4 端点族：Responses、Realtime、异步作业、托管资源、Passthrough

- **目标**：§8.18 四种管道形态全部落地。
- **覆盖**：§7.5.4、§8.15、§8.18.0–§8.18.9、§8.23.11、设计 ADR-011/022/033/034。
- **入口（执行期回写，P3 计划 D1、P-16）**：P3 核心退出（Part A 全部通过）；依赖录制的 P4 验收另需 P3 退出（Part B 在 `LITELLM_TEST_MODE=release` 通过）；R1 中 §8.18.0 的核实结论。P4 中不依赖录制的任务在核心退出后即可开工，P3 的 Part A 已冻结 provider 与桥接接口，P4 依赖的是这些接口而不是 P3 适配器的验收状态。
- **退出**：§11 表中 Responses（缓存不同 ID、incomplete/failed、旧 id 404、ServiceAccount 续接、非创建者 404）、realtime 回合、background Responses、异步作业、托管资源、embeddings fan-out 行通过；A.2 的 Responses/Realtime、Google 原生、Images/Audio/Video/OCR、Files/Batches/Fine-tuning、vector stores、Assistants/Containers/Evals、utils、Passthrough 能力域验收（provider 覆盖由 P5 补全）。
- **依赖**：P3（核心退出后，不依赖录制的任务即可开工，见入口）。
- **执行期回写（P4 核心退出，控制方，2026-11-09）** **[设计方决定]**：P4 代码任务 1 至 28 已提交，任务 29 收尾。**核心退出**成立的范围：四种管道形态、Responses 状态与读写、background 与恢复、托管资源、作业框架与各作业族、passthrough 与其 WebSocket、服务端装配与关停、官方 SDK 的网关侧错误契约、`/utils/*` 三行已验收。**P4 退出（原义）未成立**：依赖真实上游字节的行与用例按 E-LIVE-1 保持"实现中"，缺变量时 skip 并写入 `skipped.tsv`；G3 完整混合负载脚本已写、本机无 `k6` 与 G3 环境未运行，不出结论。欠账清单见 `docs/superpowers/live-acceptance-register.md` 第 8 至 16 节。未做并待用户裁定：provider 内置 passthrough 通配路由、DEK crypto-shred 延迟任务、`FileCopier`。`gemini_count_tokens_builds_request` 已按用户裁定（UD-29）从计划删除。WebSocket 子协议密钥认证已按用户 2026-11-09 的裁定实现（所有 WebSocket 路由，头部优先）。设计回写见设计 §8.18.10，ADR 见 `adr_037_p4_endpoint_families.md`。

- **P0-R 转来（P4）**：视频等异步作业失败时的计费由 deployment 配置 `failed_job_billing = charged|free`（没有默认值，视频类 deployment 未声明时在配置校验处拒绝，**[用户裁定 2026-12-06：ruling 76]**，§8.18.3 D 表）决定——把该字段加入 deployment 配置 schema（§7.4）并在异步作业 finalize 中按它结算，用例覆盖两种取值。

### P5 Provider 家族全量

- **目标**：附录 A.1 全部 215 个 provider 按家族验收。
- **覆盖**：（自 P1 移入，D23）HF tokenizer（随需要它的 provider 家族，需模型专用 `tokenizer.json` 与已验证 golden）；§7.3.1–§7.3.7、§7.4.6、§6.4 中依赖 PG 或覆盖价的计价（`search_free_requests` 免费额度经 `free_quota_counters`、fine-tuning 的 `training_cost_per_token` 覆盖价）、§8.18.3 各族 provider、设计 ADR-032。另含 Phase 0 Task 17 转来的 Usage schema 扩展（§6.4 实现期回写）：文本输入/输出字符、输入图片张数、输出像素/字符、`BrowserOpen`、`AdditionalResult`、输出视频 token 的计量来源，由对应家族适配器填充，消除这些计量的 `price_missing`。Phase 0 终审 M3：OpenAI Chat/Responses 的 `service_tier` 在响应顶层而非 `usage` 内，归一化不读取；适配器负责设置 `Usage.service_tier`（`default`/`auto` 映射 Standard、`scale`/`flex`/`priority` 按 §6.4），并有用例。
- **入口**：P4 退出；每个家族的凭证到位与"凭证配置 + 真实响应录制"里程碑完成；该家族费用上界能力矩阵已确认。
- **退出**：附录 A.1 全部行为"已验收"或"不适用（附理由）"；`LITELLM_TEST_MODE=release` 下全部 provider 录制回放通过。
- **状态（2026-11-22，计划 Task 44）**：代码工作在能力范围内完成，阶段退出条件未达到。台账 215 行：`implemented` 129（本机请求构造与桩用例，真实录制待 Task 45 的凭证，live 欠账见 live 验收登记 §63 至 §72）、`not_implemented` 72（理由必填，证据不足、引擎不能表达、另一阶段承接或待用户裁定）、`deferred` 3（oci、watsonx、watsonx_text）、`n/a` 11。三份新 ADR 为 `adr_037` 至 `adr_039`。等待的裁定与前置：真实凭证（Task 45）、引擎扩展项（视频作业的轮询形态、按 provider 的信任根与令牌请求头、`SearchQueries { tier }` 的服务映射钩子）、别名表的生产装配点、a2a 方法名冲突、向量端口形状。
- **依赖**：P4。

### P6 身份、SSO、SCIM 与授权机制

- **目标**：管理面登录与身份全链路、离线授权与 FeatureId 门控。
- **覆盖**：§8.1（UI 登录、CSRF）、§8.11.1、§8.17.1–§8.17.15（§8.17.10 的求值纯函数已在 P0）、§8.21（除 §8.21.11）、§8.23.23、§6.2 的 §8.21.12 扩展、设计 ADR-030；在 §8.12 启动顺序中插入 `LicenseEvaluation`。
- **入口**：P2 退出（可与 P3–P5 并行，但同一时刻只有一个编译）；R2、R5 完成。
- **SAML 路线（2026-11-03，`adr_034` 取代 `adr_009`，P6 计划 E-T21-0）**：验签改走纯 Rust（`bergshamra-*` `=0.11.1` 加 `uppsala =0.12.0`，协议层在 `infra-identity` 自写），SAML 路径不依赖 libxml2、xmlsec1、OpenSSL 等任何系统 C 库，P6 不再有系统库安装前置；用户侧前置只剩 Keycloak 26.x + JDK 21。V1 不支持加密断言（EncryptedAssertion，已知缺口，设计附录 A.3.7 登记）。
- **P6 Task 21 入口条件（`adr_034` 第五节）**：musl 与 aarch64-linux 构建（含无 C 编译器环境）、xmlsec1 交叉对比（CI 的仅测试用作业，xmlsec1 只存在于该作业容器）、ADFS SHA-384/512 样本、对其余候选库（`saml-rs`、`risaml`、`nornir-auth-saml`、`saml`）跑同一批攻击样本；任一项失败即停止 Task 21 并报告。
- **退出**：§11 授权行（到期、宽限、吊销、时钟回拨、SCIM 争抢席位）、SAML 攻击样本与 SCIM 熔断行通过；A.2 SSO/SCIM/登录与 Onboarding 能力域、A.3.7、A.3.12 的门控部分验收。
- **依赖**：P2。
- **范围调整（执行期回写，P6 计划 D1、D24、D26、D28、D29）**：① P6 交付自有 HTTP 面，`/auth/v1/*`、`/onboarding/*`、`/scim/v2/*` 与 `/admin/v1` 下的授权与身份资源、`invitations`、`me`、`sessions`，并建立 `api-http::admin` 的公共骨架，P10 在该骨架上扩展，不另建（D1）。② FeatureId 写入矩阵只在 P6 拥有写入点的特性上验收，其余特性的写入点在所属阶段实现时必须经 `Gate::check_write`，运行时必须经 `Gate::runtime`；`custom_public_routes`、`request_callback_override`、`guardrail_*`、`auto_router`、`projects` 等的接线在各自阶段，P6 只交付注册表与 `Gate`（D24、D28）。③ §8.17.13 的 outbox 延迟投递列与投递 worker 归 P8（D26）。④ A.2-g24 的 `/sso/cli/start`、`/sso/cli/complete/{login_id}`、`/sso/cli/poll/{key_id}` 由 §8.10.12 授权服务器承接，归 P7（D29）。⑤ `me/playground-keys`、`me/provider-connections`、`me/mcp-servers` 归 P10，`oauth-clients` 与授权服务器端点归 P7。
- **实现状态（Task 32 回写，Task 10 至 31 已验收）**：授权块（`infra-license`、`license-signer`、`LicenseRepo`、`app::license`、授权后台任务、limits 执行点）、身份块、公共面与管理面、server 接线与 `license_evaluation` 启动步骤已落地，设计回写见 §8.12、§8.16、§8.17、§8.21.14 与附录 A.2-g24、g25、g49、A.3.3.1 D-P4、A.3.7、A.3.12；ADR 为 `adr_033` 与 `adr_034`。
- **live 验收（P6 计划 D31、E-LIVE-1）**：真实 IdP 与外部环境的验证按两层退出处理，欠账登记见下文"live 验收欠账登记"：Keycloak 26 加 JDK 21（OIDC、SAML、JWT、introspection、浏览器会话）、Okta 与 Entra 的 SCIM 真实录制（回放驱动与入库样本已交付，`<vendor>_recorded` 目录到位即追加回放）、Entra 组超额 Graph 回退、DNS TXT 真实域名认领、PKCS#11 token 签发、HIBP 外网。对应附录行保持"实现中"，阻塞 P12 对等门禁，不阻塞 P7 入口。
- **P6 转出的未完成项（执行期回写）**：① 邀请创建路由（`POST /admin/v1/invitations`）在 P8 邮件通道就绪前不暴露，P8 把它改为 `Mounted`，同时落地邀请创建的每 actor 限流（放在 `Onboarding::invite` 用例内）与已登录且邮箱已验证的账户接受邀请的入口。② `AdminAuth` 构造请求上下文时没有身份头与 webhook 头名称，可信头与 webhook 认证只在推理路径生效，由 P6 Task 33 的审计与 P10 承接（设计 §8.21.14）。③ `scoped_ip_allowlist` 与 `key_route_acl` 的授权矩阵只有创建一个写入点，key 更新接口在 P10 落地时必须经 `Gate::check_write`。
### P7 MCP 网关与 sandbox-runner

- **目标**：§8.10 能力对等清单全部落地。
- **覆盖**：§8.10.1–§8.10.23、§8.21.11、§8.11.5、§6.2 的 §8.10.7 扩展、设计 ADR-014（stdio 部分）/019/038/039。
- **P6 转来（执行期回写，P6 计划 D27、D29）**：P2 `DeferredEffect::OauthGrantsRevoked` 的执行（P6 只负责会话：禁用用户、角色变更、密码修改、IdP 移除均递增 `session_epoch`）；`/sso/cli/start`、`/sso/cli/complete/{login_id}`、`/sso/cli/poll/{key_id}` 三个旧路由由 §8.10.12 授权服务器承接；MCP idp token exchange 与 bridge token。
- **入口**：P6 退出；P4 退出（tool bridge 依赖 Responses/Chat 管道）；R4 完成（`docs/adrs/adr_008_mcp_session_resumption_with_rmcp.md`：rmcp `=3.8.0`，自定义 `GatewaySessionManager` 包装 `LocalSessionManager` + Redis `SessionStore`/`EventStore` + axum 所有权层）。
- **退出**：MCP 互操作矩阵（5 协议版本 × 3 传输）、多实例会话故障注入、有价格/无价格工具计费行通过；A.2 MCP 与 Tool 管理能力域验收。
- **adr_008 后续测试（退出条目，全部通过前 §8.10.5 的方案保持 [设计方决定]）**：① 真实 Redis（单点与带 hash tag 的集群）上对 `RedisSessionStore`、`RedisEventStore`、`GatewaySessionManager` 重跑 S1–S8，S7 跨会话事件 id 被拒绝并返回错误（404 `foreign_session`，不是静默的空 200 流）、S8 以 GET/resume 流断言只剩一个流持有者（两个实例各自服务同一会话的 POST 是设计允许的，不算失败）；② 持有 GET 流与在途 POST 流的实例被 SIGKILL，客户端以 `Last-Event-ID` 连到其他实例，收到其后全部事件再接实时事件、无重复，`in_flight` 租约过期；③ SIGTERM 排空：持有者写 `retry` 后关闭，重连到他处并回放；④ 两实例并发恢复同一会话，CAS 后只有一个流持有者，输家流被 `revoke` 关闭；⑤ `Last-Event-ID` 超出回放窗口：补发整窗并先发一条 `warning`；⑥ elicitation 在实例 A 发起、客户端回应 POST 到实例 B：转交给 A，A 已不在时 404 并丢弃；⑦ `initialize` 时 Redis 不可用：请求失败且不返回会话 id；⑧ 2026-07-28 无状态 GET 携带他人 principal 的事件 id：被拒绝；⑨ 某实例上空闲 worker 被 `keep_alive` 关闭后同实例的下一请求：从 Redis 恢复且 `initialize` 副作用不重复；⑩ 回放时事件存储故障（分别在响应开始前与开始后注入 Redis 错误）：客户端收到 503，或收到一条显式错误事件后流关闭，绝不是空的 200 流（设计 §8.10.5）。rmcp 升级须重跑本组测试。
- **依赖**：P6、P4。

### P8 集成、guardrail、告警与可观测性映射

- **覆盖**：§8.9（OTel/Prometheus 映射、SLO 规则）、§8.17.13（受控集成投递）、§8.19、§8.20、§8.22、§8.11.6（guardrail 部分）、§8.11.9（集成与告警部分）、§16.1 #7、§12（clickhouse 行）、设计 ADR-031/035。
- **入口**：P4 退出（附属 operation 框架）、P6 退出（FeatureId 门控）。
- **退出**：§11 guardrail 8 种模式、outbox 排序器 leader 切换/毒事件/落后目的地行通过；A.2 Guardrails、FinOps、Callbacks、告警能力域与 A.3.1、A.3.2、A.3.8 验收。
- **conduct 契约测试（P0-R R1-b 转来，退出条目）**：conduct guardrail 以原生驱动实现 MCP JSON-RPC over HTTP（设计 §8.20.10），协议取自第三方 SDK `conduct-litellm-guard` 0.2.x 源码。钉 SDK 0.2.x，对其真实请求抓包，确认 wire 工具名（`guard_check_prompt` / `guard_check`）、请求头与纯文本判定信封语法，写成契约测试；抓包结论与设计不一致时先回写设计。契约测试同时覆盖判定信封的失败路径：未知判定词、缺 `result.content`、非 JSON 响应与 JSON-RPC `error` 一律按 `unreachable_fallback` 处理（默认 fail_closed → 503 `guardrail_unavailable`），断言其中没有任何一种被当作放行（P0-R 终审转来，设计 §8.20.10）。
- **P0-R R1-b 转来的联调项**：agentops OTLP 主机（V1 `.cloud` 与 V2 `.ai` 不一致）以厂商文档为准确定预设默认值；adr_007 G6（outbox 排序器，目标 5,000 events/s）在本阶段排序器实现后首次实测。
- **P3 转来（P8）**：指标 `litellm_deployment_state`（gauge，scrape 时读取路由健康）、`lgw_k8s_pods`、`lgw_k8s_dns_errors_total`（设计 §8.9、§8.14.1），随暴露 `/metrics` 端口的任务实现；`budget_alert` 与补价调整事件的 `usage` 导出；插件 `during_call` 每 attempt 重复触发的语义（设计 §8.6）。
- **P6 转来（执行期回写，P6 计划 D26、E-T31-1、Task 32）**：① §8.17.13 的 `event_outbox.feature_id` 与 `deferred_unlicensed` 列和投递 worker 的延迟投递、容量淘汰与补投，投递 worker 领取事件时必须经 `Gate::runtime`；P6 的 `event_outbox` 只有 `kind` 取值 `license` 与 `identity`。② 邮件通道落地时把邀请创建路由由 `InvitationCreation::Withheld` 改为 `Mounted` 并换掉 fail closed 的 `WithheldDelivery`，同时实现邀请创建的每 actor 限流（放在 `Onboarding::invite` 内，两种传输共用）与已登录账户接受邀请的入口，并回写设计 §8.23.23 的限制说明。③ 授权与身份告警（`license_expiring`、`license_grace`、`license_over_limit`、`license_lapsed`、`license_clock_rollback`、`license_feature_blocked`、`license_feature_skipped`、`license_usage_drift`、`scim_change_guard_tripped`）的路由、静默与投递，以及 `litellm_license_*` 指标的 Prometheus 导出（P6 只有进程内计数）。
- **依赖**：P4、P6。

### P9 平台功能与智能路由

- **覆盖**：§8.23（除 §8.23.11、§8.23.15（不适用）、§8.23.18、§8.23.23）、§8.24、§8.5 的语义与对象存储后端、§8.11.6（策略与 prompt）、§8.11.7、§16.1 #2–#5、§12（语义/对象缓存行）。ROI calculator（§8.23.15、§16.1 #1）不适用，不在本阶段覆盖（参考源已退役）。
- **入口**：P7 退出（harness 依赖 sandbox-runner）、P8 退出（策略挂载 guardrail）。
- **退出**：A.2 平台能力域（含按 §16.1 记"不适用"的 Telemetry、Lens、Moyai）、A.3.9 验收；智能路由准入上界与附属计费用例通过。
- **依赖**：P7、P8。
- **P2 转来的承接项（执行期回写，P2 计划 E-T18-1、Task 24 第二部分）**：D-S1 的 402 `session_budget_exceeded` 错误码与会话作用域来源（P2 的 `AdmissionFailure::code()` 对全部预算拒绝返回 `budget_exceeded`，会话预算的区分在此实现）；`max_iterations_limiter` 的首个准入调用方（`incr_iterations` 在 P2 无准入调用方）。

### P10 管理 API、控制台与请求日志

- **覆盖**：§8.11（全部约定与资源，§8.11.1 身份部分除外）、§8.23.18、§8.25、§8.26（含把请求日志入队接入 P3 管道的第 10 步）、§6.2 完整权限表、§8.7.1 人工核对 API、设计 ADR-040。
- **Aria 管理助手（P0-R R1-c N4，设计 §8.25.2 D）**：console 内置聊天助手，纯前端，管理调用以 console 会话走现有 `/admin/v1` 资源；数据面 chat 使用 `POST /admin/v1/me/playground-keys` 取得的短期 key（与 playground 同一机制），不以会话 cookie 调用推理（设计 §8.1、§8.25.1）；只读用量问答对所有 console 角色开放（核心）；管理（变更）模式由 FeatureId `console_admin_assistant` 门控、每次变更先确认卡，未授权退回只读。退出用例：Playwright 覆盖只读问答、确认卡拒绝/确认两条路径、未授权降级、无写权限角色的变更被 RBAC 拒绝、助手的推理请求携带短期 key（会话 cookie 调推理被拒）。
- **Phase 0 Task 19 转来的安全约束**：(1) `authz::authorize` 信任调用方构造的 `Target`（team ∈ org、project ∈ team），app 层必须一律从 DB 读出的行构造 `Target`，不得取自请求输入，并有跨 org 构造的负向用例；(2) 角色上限（§6.1"role 不高于创建者"）不在 domain 判定中：成员关系写入与用户编辑必须校验被授予/被修改的角色不高于操作者（TeamAdmin 不能授予 org_admin，OrgAdmin 不能修改平台管理员或跨 org 用户），列入 §8.11 验收用例。P2 构造推理请求的 `Target` 同样适用 (1)。
- **P2 转来的承接项（执行期回写，P2 计划 E-T19-7、E-T20-2、E-T20-5、E-T21-4、E-T23-2，task-21 review S-F2）**：
  - tag 删除用例必须检查引用或级联清理 key/team 的 `allowed_tags`、`default_tags`：否则 default_tags 含已删除 tag 的 key/team 的每个请求都会得到 400 `tag_not_allowed`（失败关闭，方向正确但不可用）；
  - deployment 管理写入必须校验 `ptu_count > 0`、`tpm > 0`（或把 schema `CHECK` 违反映射为 400），P2 的配置文件不承载这些字段；
  - key 编辑用例（修改 `allowed_tags`、`default_tags`、`end_user_sources`、`priority_class` 等）必须同事务 bump 组织 revision，使 Principal 缓存失效；
  - 来源 IP（经 §8.21.9 可信代理解析）接入 `bootstrap`、`authenticate`、`authenticate_admin`；
  - 组织默认 EndUser 策略的写入必须同事务递增 `organizations.version`，EndUser 删除必须同事务递减 `org_end_user_quota.used`。
- **P6 转来（执行期回写，P6 计划 D1、D25、E-T31-1、Task 32）**：① 管理 API 在 P6 的 `api-http::admin` 骨架上扩展（`AdminAuth`、`Idempotency-Key`、`If-Match`、游标分页、统一错误信封），不另建；`utoipa` 派生在 P10 补（P6 的 handler 只用 serde 类型）；`me/playground-keys`、`me/provider-connections`、`me/mcp-servers` 在 P10。② model group `admission` 的管理写入经 `Gate::check_write`（D-P4 的写入侧，D25），key 更新接口落地时同样经 `Gate::check_write`（`scoped_ip_allowlist`、`key_route_acl` 的收窄、扩大、删除写入点）。③ `AdminAuth` 目前用 `public_context` 构造请求上下文，没有身份头与 webhook 头名称，P10 扩展管理面时必须把 `AuthHeaderNames` 接入 `AdminAuth`，或明确管理面不接受可信头与 webhook 认证并回写设计 §8.21.8。④ `POST /admin/v1/identity-providers/{id}/jwks/refresh` 只刷新受理请求的实例，P10 若要求跨实例即时刷新需要新增全局失效通道。
- **执行期回写（P10 收尾，计划 Task 47、48，2026-12-02）**：① **范围调整**（计划"阶段边界"表）：身份与会话资源、`mcp-*` 与 `oauth-clients`、集成与告警与 guardrail、平台功能资源分别留在 P6、P7、P8、P9，P10 交付其余管理资源与控制台的全部页面；`me/mcp-servers` 与 MCP 访问组成员的合并以 `integration-notes-2026-12-01` 为准（只挂租户路由的 `access-groups`，成员写入同时接受 `model_group_ids` 与 `mcp_server_ids`）。② **新增交付**：Task 46b（PITR 维护开关 `billing.maintenance` 与账本幂等导入，只有 platform_admin 可导入）。③ **仍未交付**（阻塞项与设计待决，见计划"P10 收尾记录"）：trace 读取路由（P9 Task 53b 的 `TraceReadRepo` 不在树内）、控制台"not available"功能键、按 key 与 team 的能力存储（设计 §8.12 待定，保持全局）、Playwright 对 39 页的端到端（只覆盖壳、会话、Aria 与四个数据页批）。④ **live 欠账**登记于 `docs/superpowers/live-acceptance-register.md` §95、§98、§99、§100、§103，另见计划"live 与欠账"表；这些行保持"实现中"，不记"已验收"。
- **入口**：P2–P9 用例层就绪。
- **退出**：控制台 Playwright 端到端用例、请求日志洪泛/队列满/正文读取权限行通过；A.2 管理能力域、A.3.11 验收。
- **实现期回写（P10 已合入部分，计划 Task 47，2026-12-01）**：已合入 main 的范围是 Tasks 3、5、7、8（部分）、13、13b、33、34、35、36、44、45 与授权补丁（TeamAdmin、ProjectAdmin 读 prompt，`UpdateOrgProfile`）；状态表、回写项、对等表摘要与 fixture 偏差见设计 §8.11.10 和附录 A.2，设计 ADR-040 已写为 `adr_046_request_log_best_effort`（实现待 `feature/p10-reqlogs` 合入核对）。**退出条件的当前状态**：控制台逐页三态 Playwright 用例未满足（页面未合入，Playwright 已安装且 shell、会话流、aria 共 4 个用例通过）；请求日志洪泛、队列满与正文读取权限行未满足（请求日志在 `feature/p10-reqlogs`）；正文读取权限的矩阵侧已满足（`request_logs:read_body` 只有 platform_admin，用例 `domain::authz::oa_body`）；A.2 管理能力域已验收行见设计附录（Keys 14/16、控制台静态资源与品牌 6/8、`litellm-ui-config` 2/2），其余保持"实现中"或"未开始"。**live 欠账更新**：Playwright 浏览器已安装（OD-1 前提已满足），对页面仍欠；Aria 邀请变更在没有邮件传输的网关上没有端到端成功路径（欠账，记录于 P10 ledger 末行；register 第 95 节仍是脚手架阶段的旧状态，其 (2)(3)(4)(5) 项已清偿，合并其余分支时一并改写）；`console::pages_shell` 与 `console::aria` 只有 `LITELLM_TEST_NETWORK=1` 才执行，默认 skip 不算绿灯。未合入分支的待补标记：见设计 §8.11.10（p10-tenancy、p10-ops、p10-models、p10-spend、p10-reqlogs、p10-pages、p10-pages-data、p10-maintenance；另含 mcp-assembly、mcp-oauth、a2a-followups、guardrails-batch、openapi-types、p12-replay）。
- **依赖**：P2–P9。

### P11 CLI、客户端与部署交付物

- **覆盖**：§2.2（`litellm-client` semver）、§8.27.1–§8.27.4、§8.10.12 的 CLI 登录复用、§16.1 #6/#8、§2.4 镜像扫描、A.4、A.4.1。
- **入口**：P10 退出。
- **退出**：CLI 登录（PKCE、device code、refresh 复用、禁用用户）、VS Code 扩展与 Terraform provider 验收测试通过；镜像零 Python 扫描通过；A.4 验收。
- **依赖**：P10。

### P12 对等验收、性能与上线门禁

- **覆盖**：§1、§2.1、§10（按 adr_007 冻结的门槛 G1–G9 压测）、§11 严格发布模式、§13、§13.1、附录 A 门禁（`xtask parity`）、A.3.10（22 个定时任务逐项核对）、设计 ADR-028/029 的验证部分、离线回放验收（adr_010）。
- **回放录制与对等冻结日同排（adr_010）**：切换时每个回放单元的录制必须在此前 90 天内完成，因此本阶段计划把对等冻结日（设计 §13）与录制窗口一并排期：录制批次（`LITELLM_TEST_MODE=record`，含有状态族的预发演练）安排在切换前 90 天内、对等冻结日之后，录制完成后才能跑门禁 4；折扣或非美元计价账户的 O2 对账按 adr_010 §5 处理。
- **入口**：工具层（带 `xtask` 的台账、门禁、严格模式扫描，P12 计划 D7）在 P8 退出后即可开工；运行层（带 `[运行]` 标记的任务）需要 P0–P11 全部退出与用户环境；R6 完成（`docs/adrs/adr_010_offline_replay_acceptance.md`）。（2026-12-02 回写：原句"P0–P11 退出"按 P12 计划 D7 与 OD-2 改写；`xtask parity` 已在树里，见 P12 计划 Task 43 与账本。）
- **退出**：§13 切换前门禁 1–5 全部满足；灾备与回滚演练记录完成。
- **依赖**：全部。

## ADR 归属（§14）

每条 ADR 在其决定首次落地的阶段写入 `docs/adrs/`（编号接续现有 `adr_001_*`）。两套编号：本文写作 `设计 ADR-0xx` 的是设计 §14 的编号，写作 `adr_0xx` 的是 `docs/adrs/` 下的正式文件（例如设计 ADR-007 是信封加密，归 P1；`adr_007` 是性能门槛，P2 入口与 P12 压测都以它为准）。对应关系以设计 §14"两套编号的对应"为准：

| 阶段 | ADR（设计 §14 编号） | 已写入的正式文件 |
|---|---|---|
| P0 | 003（日历周期 ID）、009（删除旧实现）、021（Usage 互不相交）、023（结算依据矩阵）、028（完整替换与零 Python） | 003 → `adr_002`、009 → `adr_003`、021 → `adr_004`、023 → `adr_005`、028 → `adr_006`（Phase 0 已写入） |
| P0-R | —（无设计编号） | `adr_007`（性能门槛，P2 入口、P12 压测）、`adr_009`（SAML 库，P6 入口；2026-11-03 已被 `adr_034` 取代）、`adr_010`（离线回放，P12 入口）；另有设计 019 的实现方案 `adr_008`（见 P7 行） |
| P1 | 006（DB 配置 + LISTEN/NOTIFY）、007（信封加密）、013（运行环境前提）、020（选主）、025（price_version）、026（范围化 revision） | 006 → `adr_011`、007 → `adr_012`、013 → `adr_013`、020 → `adr_014`、025 → `adr_015`、026 → `adr_016`（P1 Task 28 写入） |
| P2 | 004（PG 唯一权威）、005（每 attempt 独立 operation）、010（资源归属）、012（意图先于调用）、027（fan-out part） | 004 → `adr_017`、005 → `adr_018`、010 → `adr_019`、012 → `adr_020`、027 → `adr_021`（P2 Task 24 写入）；另有无设计编号的 `adr_022`（G3 先以事务级驱动测量，修订 `adr_007` §6 G3 与 §7） |
| P3 | 001（直接 async trait）、002（协议族 + 桥接）、008（编译期插件）、015（缓存与 Responses 分离）、016（单跳桥接）、017（候选选择顺序）、018（流式提交点）、024（连续性域）、036（请求级控制参数）、037（声明式 spec） | 001 → `adr_023`、002 → `adr_024`、008 → `adr_025`、015 → `adr_026`、016 → `adr_027`、017 → `adr_028`、018 → `adr_029`、024 → `adr_030`、036 → `adr_031`、037 → `adr_032`（P3 Task 45 写入） |
| P4 | 011（Responses 网关自存）、022（item 去重）、033（四种管道形态）、034（附属 operation） | 四个设计编号在设计正文里没有可引用的定义，实际决定内容写成 `adr_037_p4_endpoint_families.md`（P4 Task 29，覆盖行保留原写法）；设计 034 的平台部分另见 P9 行 |
| P5 | 032（五个家族） | 无设计编号：`adr_051`（免费额度扣减在结算事务内、按固定锁顺序；原名 `adr_037_free_quota_...`，与 P4 的 `adr_037` 同号，2026-12-02 改号）、`adr_038`（非对话服务由 `[services.*]` 声明）、`adr_039`（HF tokenizer 钉版本、树外分发）；P5 Task 44 写入 |
| P6 | 030（离线授权）；另有无设计编号的 SAML 纯 Rust 验签 ADR | 030 → `adr_033`（P6 Task 32 已写入）；`adr_034`（SAML 验签改走纯 Rust，取代 `adr_009`，2026-11-03 已写入）；两个编号的由来：按 P6 计划为 `adr_033`（P3 计划预留 `adr_023` 至 `adr_032`，SAML ADR 因此编号为 `adr_034`，与 P3 不冲突） |
| P7 | 014（凭证绑定与 stdio）、019（MCP 会话）、038（sandbox-runner）、039（单一授权服务器） | 019 → `adr_008`（P0-R 已写入实现方案；P7 测试通过后去掉 [设计方决定]） |
| P8 | 031（webhook + CEL 取代用户 Python）、035（单写者排序器） | 035 → `adr_040`、031 → `adr_041`、`adr_042`（P8 G6 测量记录）|
| P9 | 034（附属 operation，平台部分）；另有无设计编号的平台状态键与语义缓存 | `adr_052`（平台子调用只有三条入口）、`adr_053`（平台 Redis 状态键带组织段）、`adr_054`（语义缓存的语义）；2026-12-02 补写，`adr_050` 预留给 P12 故 P9 取 052 至 054 |
| P10 | 040（请求日志尽力而为） | 040 → `adr_046`（P10 Task 47 已写入） |
| P11 | —（无设计编号） | `adr_043`（单一加密 provider）、`adr_044`（交付物与发布，未裁定项单列）、`adr_045`（`litellm-client` 发布整体推迟，等设计方裁定，OD-16）；2026-12-02 补写 `adr_044`、`adr_045` |
| P12 | 029（只在 Rust 内回滚）的演练验证 | `adr_050`（台账、源码 tip 规则、严格发布模式，2026-12-02 写入，`adr_050_parity_ledger_source_tip_and_strict_release.md`） |

## 后台任务归属（§8.16、附录 A.3.10）

JobScheduler 框架在 P1；各任务随其业务在所属阶段实现并在 P12 逐项核对：P1（实例心跳与心跳清理、KEK rewrap、目录刷新；分区预创建与清理按 D22 移到 P2）、P2（分区预创建与清理、billing 恢复（每实例本地循环，不经 JobScheduler 选主，P2 计划 D8）、billing 归档、幂等记录清理、key 生命周期、PTU 固定成本分摊）、P3（补价重算 `price_backfill`、模型发现、主动探活；**上游模型信息刷新推迟到 P5**，15 个样板 provider 没有声明 `remote_model_info` 者，P3 计划 D35、D37）、P4（Responses 清理、异步作业轮询、托管资源补偿、存储计量、延迟 crypto-shred）、P5（provider OAuth 令牌刷新）、P6（授权时钟 `license_clock_tick`、授权状态记录 `license_state_record`、授权计数对账 `license_usage_reconcile`、域名认领验证 `domain_claim_verify`，另有每实例本地循环 `license_evaluate`，已于 P6 Task 14、22、31 实现并接入 server）、P7（MCP 健康检查、上游发现重试、OAuth 记录清理）、P8（outbox 排序器、集成投递、event_log 保留、告警检测器、FinOps 导出、spend 捕获率核对）、P9（外部配置同步、router profile embedding、harness 回收、shadow eval 收尾、beta header 刷新）、P10（日志分区清理、组织级短保留、请求日志擦除、spend 导出、导出产物清理）。

## 跨阶段的资源与编译纪律

- 每个阶段计划都必须含"编译次数预算"一行：每任务只跑过滤测试（红、绿各一次）+ 阶段末一次全量 clippy/build/test；超出时在任务总结中说明原因。
- 多个 subagent 不并行编译；磁盘 > 90% 或内存告警时暂停新的编译并报告用户。
- 任何阶段新建 crate 时同步更新根 `Cargo.toml` 的 members 与 `xtask deps` 的分类表，否则 `xtask deps` 以 `UnknownWorkspaceCrate` 失败。

---

## live 验收欠账登记（用户决定，2026-11-03，**[用户决定]**）

用户决定：不安装 Keycloak 26 与 JDK 21，不安装 Ollama；依赖这两者的真实验证先跳过。各阶段计划已有的两层退出与 `LITELLM_TEST_MODE`（`support::live::{mode, evaluate, skip_log}`）机制承接这一决定：相关用例照常编写并通过编译，环境变量缺失时按现有 live 约定跳过并记 `skip_log`；对应验收行保持"实现中"，不记"已验收"。**跳过不等于通过**：下列欠账在 P12 严格发布模式（`LITELLM_TEST_MODE=release`，缺任一变量即失败）之前必须清偿，否则不得切换。

| 欠账 | 影响的任务 | 缺少的验证 | 风险 | 清偿条件 |
|---|---|---|---|---|
| Keycloak 26 + JDK 21 | P6 Task 1、20、21、23、28（及依赖它们的 29–33 中的联调项） | OIDC/SAML/JWT/introspection 与真实 IdP 的端到端；SAML 攻击样本取自真实 Keycloak 签发的消息变换；浏览器会话 | 认证边界代码只有单元与本地夹具验证；SAML 验签引擎为 8 个月历史的新依赖（adr_034），攻击套件不能用真实签发的消息跑 | 提供 Keycloak 后跑 `LITELLM_TEST_MODE=release` 的 identity/saml/oidc 用例，且 SAML 入口条件（musl 与 ARM 构建、xmlsec1 交叉对比、ADFS 样本、攻击样本）补做 |
| Ollama + 模型 | P3 Task 32、33 起的 e2e 与真实流式用例（D39 对冲败者取消、部分用量结算、探活计费归属、模型发现） | 真实字节的成功路径与流式；`StubChat` 窄例外（E-T21-1）结论的真实回放复核 | 结算与流式控制流只被类型化桩验证 | 提供 Ollama 后跑 Task 32 全部 live 用例并把录制入库 |
| provider 凭证 | P3 Task 34–44 | 15 个样板 provider 的录制与回放 | 同上 | 用户提供凭证后按 Task 33 流程录制（未在本次决定内，仍待用户提供） |
| 真实 DNS 域名 | P6 Task 22 的两个 live 用例 | 真实 `TxtResolver` | 解析器超时与真实应答未测 | 提供可写 TXT 的测试域名与 `LITELLM_TEST_DNS_TXT_*` |
| P4 的真实上游与 G3 | P4 Task 7、9、10、11、17、19、21、22、25、26、28 | Responses、Realtime、Files、Batches、微调、视频、媒体、assistants 族、Gemini 原生与 passthrough 对真实字节的验收；官方 SDK 的 Responses 全流程、文件与 batch 创建、Realtime 回合；G3 完整混合负载（`xtask/bench/g3_hot_account.js`，本机无 `k6`） | 适配器与计费只有单元与类型化桩验证，用量解析与线格式未对真实字节核对；`p4_exit.rs` 另有六个名字未写（验证欠账） | 提供各 provider 的凭证变量并在 `release` 模式通过 `e2e::p4_*_live`、`e2e::p4_sdk_live`、`e2e::p4_exit` 的 live 用例，用户在 adr_007 第 2 节环境运行 G3；清单见 live 登记第 8 至 16 节 |

| P10 的浏览器、npm 网络与真实对端 | P10 Task 14、15、21、36 至 45、48 | Playwright 对 39 页的真实 cookie、CSRF、CSP 与布局；`LITELLM_TEST_NETWORK=1` 下的 `npm audit` 与页面 vitest；真实 GitHub 设备授权；真实上游手动健康检查；Keycloak 页面；邀请邮件真实投递；非本机 PG 副本 | 控制台逐页三态只有 jsdom 与真实网关进程验证；个人连接与健康检查的真实对端未测 | 见 P10 计划"live 与欠账"表与 `live-acceptance-register.md` §95、§98、§99、§100、§103（清偿条件逐项写在那里） |

执行规则：① 依赖上述环境的任务正常实现，不得因环境缺失而停工或降低实现标准；② 其 live 用例必须真实编写（不得用模拟 IdP 或模拟上游替代，也不得删除），环境缺失时跳过；③ 每个这类任务的报告与评审必须列出被跳过的用例名；④ 评审对此类任务按"无 live 验证"加严：只靠静态推演与本地夹具的部分，必须有更多的负向用例与改坏验证；⑤ Task 45 / Task 32（P6）/ P12 回写时，把本表带入验收行（保持"实现中"）。

## 设计 ↔ 计划对照表

说明：一行对应设计文档的一个 `##`/`###`/`####` 标题（共 308 个，含附录 A 的 52 个 A.2 能力域分组与 A.3 各子节）；`#####` 级小节（如 §8.4.1.1、§8.18.6.2、A.3.3.1、A.3.13.x）归属其父标题所在行的阶段，父行备注中已注明的例外按备注执行。"跨阶段"表示该条目是约束或总述，由列出的各阶段分别落实。

| 设计条目 | 标题 | 阶段 | 落实方式 / 备注 |
|---|---|---|---|
| §1 | 1. 意图与背景 | 跨阶段→P12 | 意图本身不产生任务；P12 切换门禁核对"完整替换、零遗留" |
| §2 | 2. 目标 / 非目标 / 反目标 | 跨阶段 | 章节标题，由 2.1–2.4 承接 |
| §2.1 | 2.1 目标（V1 = 一刀切上线版本 = 全量能力对等） | 跨阶段→P12 | 各阶段交付附录 A 对应行；P12 `xtask parity` 核对 100% |
| §2.2 | 2.2 非目标 | P11（+跨阶段约束） | `litellm-client` semver 发布在 P11；"不发布 Python 包、不复制 enterprise/"为每阶段 Review 检查项 |
| §2.3 | 2.3 反目标（技术上能跑但视为失败） | 跨阶段 | 反目标为每阶段退出 Review 的检查清单（同一能力单实现、无层级泄漏、PG 意图先于上游） |
| §2.4 | 2.4 零 Python 范围与许可证约束 | P0（+P11、P12） | P0：`xtask zero-python` 仓库扫描与 git hook；P11：镜像扫描；P12：切换门禁 |
| §3 | 3. 约束 | P0（跨阶段约束） | toolchain 1.98.0、edition 2024、release-fast、deny(warnings)、clippy 禁令在 P0 落地，后续阶段沿用 |
| §4 | 4. 总体架构 | P1 | 章节标题，由 4.1–4.3 承接 |
| §4.1 | 4.1 部署形态 | P1（+P3） | P1：`--role`、`/health/live\|ready`、连接池隔离、入站上限、CORS 配置；P3：SIGTERM 排空流与结算 |
| §4.2 | 4.2 一次推理请求的生命周期 | P3（+P4） | P3：Call 形态 1–10 步；P4：Session/AsyncJob/Resource 形态差异 |
| §4.3 | 4.3 请求标识与响应头 | P0（+P3） | P0：`RequestId`（`req_`+ULID）类型；P3：`x-request-id`、统一响应头、traceparent |
| §5 | 5. Workspace 与分层 | P0 | 章节标题 |
| §5.1 | 5.1 最终目录结构 | P0 | 清理、目录骨架；其余 crate 在各自首次需要的阶段创建 |
| §5.2 | 5.2 依赖规则（由 CI 中的 `cargo deny`/自定义检查固化） | P0（跨阶段） | `xtask deps` 白名单检查；每阶段新增 crate 时由同一检查覆盖 |
| §5.3 | 5.3 运行时并发模型 | P1（+P3） | P1：ArcSwap 分片快照、SQLx pool 生命周期；P3：大请求体单次反序列化、spawn_blocking 阈值 |
| §6 | 6. 领域模型（`litellm-domain`） | P0 | 章节标题 |
| §6.1 | 6.1 租户与身份 | P0（+P2） | P0：`LimitPolicy` 校验、`Budget` 周期（UTC/ISO 周/Total）、预算判定；P2：实体、EndUser 自动创建、key 轮换/领取、级联矩阵、grants |
| §6.2 | 6.2 RBAC | P0（+P6、P7、P10） | P0：角色/scope/`authorize` 基础判定；P6：§8.21.12 扩展；P7：§8.10.7 MCP 扩展；P10：§8.11 完整权限表 |
| §6.3 | 6.3 模型与路由域 | P2（+P3） | P2：资源归属、解析顺序、grants 校验；P3：fallback 目标重新授权 |
| §6.4 | 6.4 用量与成本 | P0（+P2、P5、P8、P9） | P0：Usage/ServiceUnit/UsageDetail、provider 归一化表、目录字段→计量映射、全部目录价格的解析与计价（含 tiered_pricing 分档、off-peak、regional uplift）；P2：UsageEvent 与 CostBound 规则；P5：search 免费额度（PG 计数）与训练覆盖价；P8：guardrail 单位按 region 解析；P9：sandbox 覆盖价 |
| §6.5 | 6.5 领域错误 | P0（+P3） | P0：`DomainError`；P3：`AppError` 与 api-http 协议映射表 |
| §6.6 | 6.6 状态机 | P0 | 全部状态机迁移函数（ApiKey 含 block_reasons；billing_operations 见 §8.7.1） |
| §7 | 7. Provider 层 | P3 | 章节标题 |
| §7.1 | 7.1 协议族 + 显式桥接 | P3 | 协议族 + 显式桥接 |
| §7.2 | 7.2 Provider 端口（`litellm-ports::provider`） | P3 | ports::provider trait、Call/timeouts、count_tokens、embeddings 分批、CostBoundProvider |
| §7.3 | 7.3 Provider 覆盖策略 | P5（+P3） | 家族化覆盖；15 个样板 provider 在 P3 |
| §7.3.1 | 7.3.1 盘点口径 | P5 | 盘点口径，驱动附录 A.1 行 |
| §7.3.2 | 7.3.2 家族与判定规则 | P5 | 五个家族的判定规则 |
| §7.3.3 | 7.3.3 provider 原生端点与网关桥接的区分 | P5 | 原生端点与网关桥接区分、`extra_endpoints` |
| §7.3.4 | 7.3.4 变体与别名 | P5 | 变体与别名 |
| §7.3.5 | 7.3.5 非常规鉴权的凭证类型扩展 | P1（+P5） | P1：`credential_kind` 枚举与结构校验；P5：非常规鉴权实现与 OAuth 令牌刷新任务 |
| §7.3.6 | 7.3.6 不适用部分 | P5 | 不适用部分写入矩阵理由 |
| §7.3.7 | 7.3.7 非 provider 的条目 | P5 | 非 provider 条目处置 |
| §7.3.8 | 7.3.8 验收 | P3 | 15 个样板 provider 验收（凭证 + 真实录制里程碑） |
| §7.4 | 7.4 声明式 provider spec | P3 | 章节标题 |
| §7.4.1 | 7.4.1 适用范围 | P3 | 声明式 spec 适用范围 |
| §7.4.2 | 7.4.2 Schema（TOML） | P3 | spec schema（TOML） |
| §7.4.3 | 7.4.3 加载期校验 | P3 | 加载期校验与 spec_hash |
| §7.4.4 | 7.4.4 差异钩子 | P3 | 差异钩子 |
| §7.4.5 | 7.4.5 结算契约与费用上界在 spec 中的含义 | P3 | 结算契约与费用上界 |
| §7.4.6 | 7.4.6 运行时追加 spec | P5 | 运行时追加 spec 与 `unverified` 证明 |
| §7.4.7 | 7.4.7 deployment 对 spec 的覆盖 | P3 | deployment 对 spec 的覆盖 |
| §7.5 | 7.5 网关级桥接矩阵 | P3 | 章节标题 |
| §7.5.1 | 7.5.1 规则 | P3 | 桥接规则 R1–R* |
| §7.5.2 | 7.5.2 矩阵（行 = 客户端协议，列 = 目标协议） | P3 | 7×7 桥接矩阵 |
| §7.5.3 | 7.5.3 各桥接器的有损字段表 | P3 | 18 个桥接器有损字段表 |
| §7.5.4 | 7.5.4 非对话类桥接 | P4 | 非对话类桥接（text_completion→chat、generateContent↔chat 之外的族） |
| §7.5.5 | 7.5.5 测试 | P3 | 桥接器录制用例 |
| §8 | 8. 关键模块设计 | 跨阶段 | 章节标题 |
| §8.1 | 8.1 认证（app::auth + infra） | P2（+P6） | P2：key 格式、moka 缓存、负缓存、bootstrap 状态机、管理调用角色来源；P6：UI 登录、OIDC/SAML、CSRF |
| §8.2 | 8.2 准入控制（Admission） | P0（+P2） | P0：滑动窗口与预算判定纯函数；P2：Redis Lua、PG 准入事务、锁顺序、降级策略 |
| §8.3 | 8.3 Router（app::router） | P0（+P3） | P0：cooldown 触发规则与熔断 FSM；P3：候选选择、亲和、重试、fallback、截止时间、流式提交点 |
| §8.4 | 8.4 推理管道（app::inference） | P3 | Call 管道 |
| §8.4.1 | 8.4.1 请求级参数 | P3 | 请求级控制参数（含 BYOK per request） |
| §8.4.2 | 8.4.2 通配 deployment 与模型发现 | P3 | 通配 deployment、模型发现任务 |
| §8.5 | 8.5 响应缓存（app::cache + infra） | P3（+P9） | P3：L1/L2 精确缓存与逐次授权；P9：语义与对象存储后端 |
| §8.6 | 8.6 插件扩展点（ports::plugin） | P3 | 插件扩展点 |
| §8.7 | 8.7 Spend 账本（可靠计费） | P2 | PG 账本、租约、恢复、积压隔离、归档 |
| §8.7.1 | 8.7.1 结算依据矩阵与迁移表 | P0（+P2、P10） | P0：结算依据矩阵与迁移表纯函数；P2：BillingRepo 事务与恢复；P10：人工核对 API |
| §8.8 | 8.8 成本与模型目录 | P0（+P1） | P0：PriceKey、计价、`PriceVersion` 语义；P1：infra-catalog、`catalog_versions`、刷新任务 |
| §8.9 | 8.9 可观测性 | 跨阶段 | P1：tracing JSON 日志 + SecretRedactor；P3：请求/路由指标与 span；P8：OTel/Prometheus 映射与 SLO 规则 |
| §8.10 | 8.10 MCP 网关（app::mcp + infra-mcp） | P7 | MCP 网关章节 |
| §8.10.1 | 8.10.1 范围、术语与总体决定 | P7 | 范围与术语 |
| §8.10.2 | 8.10.2 能力对等清单 | P7 | 能力对等清单 |
| §8.10.3 | 8.10.3 分层与 crate 归属 | P7 | 分层与 crate 归属 |
| §8.10.4 | 8.10.4 数据模型 | P7 | 数据模型 |
| §8.10.5 | 8.10.5 下游传输、会话与多实例 | P7 | 下游传输、会话与多实例（rmcp 原型在 P0-R） |
| §8.10.6 | 8.10.6 聚合、命名与目录 | P7 | 聚合、命名与目录 |
| §8.10.7 | 8.10.7 授权模型 | P7 | MCP 授权模型（扩展 §6.2） |
| §8.10.8 | 8.10.8 工具调用管道 | P7 | 工具调用管道 |
| §8.10.9 | 8.10.9 上游传输与认证 | P7 | 上游传输与认证 |
| §8.10.10 | 8.10.10 服务端特性：sampling、elicitation、roots、progress、订阅 | P7 | sampling、elicitation、roots、progress、订阅 |
| §8.10.11 | 8.10.11 工具发现辅助：语义过滤、工具搜索、proxy 模式 | P7 | 语义过滤、工具搜索、proxy 模式 |
| §8.10.12 | 8.10.12 网关作为 OAuth 授权服务器与受保护资源 | P7（+P11） | 网关 OAuth 授权服务器；P11 的 CLI 登录复用同一服务器 |
| §8.10.13 | 8.10.13 stdio MCP 与 sandbox-runner 服务边界 | P7 | stdio MCP 与 sandbox-runner |
| §8.10.14 | 8.10.14 OpenAPI → MCP | P7 | OpenAPI → MCP |
| §8.10.15 | 8.10.15 管理面工作流 | P7 | 管理面工作流 |
| §8.10.16 | 8.10.16 计费 | P7 | MCP 计费（有价格工具的 Authoritative 例外已在 P0 迁移表中） |
| §8.10.17 | 8.10.17 LLM tool bridge（Responses / Chat 中的网关 MCP 工具） | P7 | LLM tool bridge |
| §8.10.18 | 8.10.18 可观测性与诊断 | P7 | 可观测性与诊断 |
| §8.10.19 | 8.10.19 故障处理矩阵 | P7 | 故障处理矩阵 |
| §8.10.20 | 8.10.20 安全要点 | P7 | 安全要点 |
| §8.10.21 | 8.10.21 `gateway-mcp` 移植决定（§12 中 `infra-mcp / app::mcp` 一行的展开） | P7 | gateway-mcp 移植决定 |
| §8.10.22 | 8.10.22 新增/修改的表 | P7 | 新增/修改的表 |
| §8.10.23 | 8.10.23 管理 API 资源 | P7 | MCP 管理 API 资源 |
| §8.11 | 8.11 管理 API（api-http::admin） | P10 | 管理 API 约定（游标分页、If-Match、幂等、utoipa OpenAPI） |
| §8.11.1 | 8.11.1 身份、会话与访问（`app::identity`） | P6（+P10） | 身份与会话资源在 P6；其余在 P10 |
| §8.11.2 | 8.11.2 租户与成员（`app::admin::tenancy`） | P10 | 租户与成员 |
| §8.11.3 | 8.11.3 Key（`app::admin::keys`） | P10（+P2） | P2：key 创建/轮换/领取/吊销用例与幂等；P10：HTTP 资源 |
| §8.11.4 | 8.11.4 模型、路由与计价（`app::admin::models`） | P10 | 模型、路由与计价 |
| §8.11.5 | 8.11.5 MCP 与工具（`app::mcp`、`app::admin::tools`） | P7 | MCP 与工具管理 |
| §8.11.6 | 8.11.6 Guardrail、策略与 Prompt（`app::guardrails`、`app::policy`、`app::prompts`） | P8（+P9） | guardrail 在 P8；策略与 prompt 在 P9 |
| §8.11.7 | 8.11.7 Agent 与平台功能（`app::agents`、`app::platform::*`、§8.23） | P9 | agent 与平台功能资源 |
| §8.11.8 | 8.11.8 用量、计费、日志与健康（`app::admin::spend`、`app::ops`） | P10 | 用量、计费、日志与健康 |
| §8.11.9 | 8.11.9 集成、告警与设置（`app::integrations`、`app::alerting`、`app::admin::settings`） | P8（+P10） | 集成与告警在 P8；settings 在 P10 |
| §8.12 | 8.12 配置与热更新 | P1 | 引导配置、业务配置、范围化 revision、LISTEN/NOTIFY、seed、schema_meta、启动顺序（授权评估步骤在 P6 插入） |
| §8.13 | 8.13 凭证与 Secret | P1 | 信封加密、外部引用、云凭证链、KEK 轮换、明文缓存 |
| §8.14 | 8.14 出站 HTTP | P1 | infra-http 与 UrlPolicy |
| §8.14.1 | 8.14.1 K8s Service endpoint（对等 `kubernetes_pod_discovery`） | P3 | K8s Service endpoint（Router 选中 deployment 后的连接层） |
| §8.15 | 8.15 Responses 状态存储 | P4 | Responses 状态存储 |
| §8.16 | 8.16 后台任务与选主 | P1（跨阶段） | P1：JobScheduler、advisory lock、leader_epoch、实例心跳；各任务在其所属阶段实现 |
| §8.17 | 8.17 授权机制 | P6 | 授权机制 |
| §8.17.1 | 8.17.1 不变量 | P6 | 不变量 |
| §8.17.2 | 8.17.2 冻结的核心清单（永不受控） | P6 | 冻结核心清单 |
| §8.17.3 | 8.17.3 授权文件格式 | P6 | 授权文件格式 |
| §8.17.4 | 8.17.4 FeatureId 注册表 | P6 | FeatureId 注册表（表 B 待核实项归类在 P0-R） |
| §8.17.5 | 8.17.5 `unlicensed_behavior` 的精确语义 | P6 | unlicensed_behavior |
| §8.17.6 | 8.17.6 存储与分发 | P6 | 存储与分发 |
| §8.17.7 | 8.17.7 时间源与时钟回拨检测 | P6 | 时间源与回拨检测 |
| §8.17.8 | 8.17.8 吊销 | P6 | 吊销 |
| §8.17.9 | 8.17.9 limits 及其在写事务内的执行点 | P6 | limits 执行点 |
| §8.17.10 | 8.17.10 授权状态机与宽限期 | P0（+P6） | P0：状态求值纯函数；P6：license_evaluate 任务与写库 |
| §8.17.11 | 8.17.11 签名密钥保管与轮换 | P6 | 签名密钥与 license-signer |
| §8.17.12 | 8.17.12 审计与可观测 | P6 | 审计与可观测 |
| §8.17.13 | 8.17.13 受控集成的 outbox 处理 | P6（+P8） | 受控集成 outbox 处理在 P8 投递侧完成 |
| §8.17.14 | 8.17.14 测试要点（`test_suite`） | P6 | 授权测试要点 |
| §8.17.15 | 8.17.15 管理 API 资源 | P6 | 授权管理 API 资源 |
| §8.18 | 8.18 端点族与管道形态 | P4 | 端点族章节 |
| §8.18.0 | 8.18.0 旧系统事实（本节设计的输入） | P0-R（+P4） | 旧系统事实中"待核实"项在 P0-R 读源码确认，P4 按结论实现 |
| §8.18.1 | 8.18.1 四种管道形态 | P4 | 四种管道形态与共享服务（P3 只实现 Call 形态所需部分） |
| §8.18.2 | 8.18.2 跨族共享规则 | P4 | 跨族共享规则 |
| §8.18.3 | 8.18.3 端点族明细 | P4（+P5） | 端点族明细；各族 provider 在 P5 |
| §8.18.4 | 8.18.4 Responses 扩展 | P4 | Responses 扩展 |
| §8.18.5 | 8.18.5 Realtime 会话计费 | P4 | Realtime 会话计费 |
| §8.18.6 | 8.18.6 异步作业 | P4 | 异步作业 |
| §8.18.7 | 8.18.7 托管资源 | P4 | 托管资源 |
| §8.18.8 | 8.18.8 附属子调用（attached operations） | P4 | 附属子调用框架（具体附属：guardrail P8、智能路由/语义缓存/RAG P9） |
| §8.18.9 | 8.18.9 Passthrough | P4 | Passthrough |
| §8.19 | 8.19 callback 集成 | P8 | callback 集成 |
| §8.19.1 | 8.19.1 术语与边界 | P8 | 术语与边界 |
| §8.19.2 | 8.19.2 旧系统接受的全部 callback 名称 | P8 | 旧 callback 名称清单 |
| §8.19.3 | 8.19.3 outbox 扇出设计 | P8（+P2） | P2：业务事务写 `event_outbox`；P8：排序器、目的地游标、DLQ、gaps |
| §8.19.4 | 8.19.4 事件模型与正文 | P8 | 事件模型与正文 |
| §8.19.5 | 8.19.5 集成配置的唯一来源 | P8 | 集成配置唯一来源 |
| §8.19.6 | 8.19.6 编译期注册（manifest + xtask） | P8 | manifest + xtask 注册表生成 |
| §8.19.7 | 8.19.7 OTel / Prometheus 映射到 infra-telemetry | P8 | OTel / Prometheus 映射 |
| §8.19.8 | 8.19.8 正文保留与脱敏策略 | P8 | 正文保留与脱敏 |
| §8.19.9 | 8.19.9 用户自定义 callback 的替代（generic_api webhook） | P8 | generic_api webhook |
| §8.20 | 8.20 guardrail 框架 | P8 | guardrail 框架 |
| §8.20.1 | 8.20.1 模型 | P8 | 模型 |
| §8.20.2 | 8.20.2 8 种模式到管道 hook 的精确映射 | P8 | 8 种模式到 hook 的映射 |
| §8.20.3 | 8.20.3 挂载与解析 | P8 | 挂载与解析 |
| §8.20.4 | 8.20.4 失败模式 | P8 | 失败模式 |
| §8.20.5 | 8.20.5 计费（guardrail_cost_per_unit） | P8 | guardrail 计费 |
| §8.20.6 | 8.20.6 错误映射 | P8 | 错误映射（`GuardrailBlocked` 变体加入 DomainError） |
| §8.20.7 | 8.20.7 apply_guardrail 端点 | P8 | apply_guardrail 端点 |
| §8.20.8 | 8.20.8 CEL 取代 custom_code | P8 | CEL |
| §8.20.9 | 8.20.9 webhook（generic_guardrail_api）的安全要求 | P8 | webhook 安全 |
| §8.20.10 | 8.20.10 驱动清单（64 个注册名 + 旧式名） | P8 | 64 个驱动 |
| §8.20.11 | 8.20.11 企业 hook 的行为规范（按行为重写，不复制代码） | P8 | 企业 hook 行为规范 |
| §8.21 | 8.21 身份与单点登录 | P6 | 身份与单点登录 |
| §8.21.1 | 8.21.1 旧系统能力盘点（MIT 侧） | P6 | 旧能力盘点 |
| §8.21.2 | 8.21.2 统一模型：IdentityProvider 与作用域 | P6 | IdentityProvider 与作用域 |
| §8.21.3 | 8.21.3 配置的单一事实来源 | P6 | 配置单一来源 |
| §8.21.4 | 8.21.4 浏览器 SSO：OIDC 与 SAML | P6 | OIDC 与 SAML（SAML 验签纯 Rust：`adr_034` 取代 P0-R 的 `adr_009`） |
| §8.21.5 | 8.21.5 JIT 开户与组织归属 | P6 | JIT 开户、域名认领任务 |
| §8.21.6 | 8.21.6 角色映射与上限 | P6 | 角色映射与上限 |
| §8.21.7 | 8.21.7 SCIM v2 服务端（需 `scim` 授权） | P6 | SCIM v2 |
| §8.21.8 | 8.21.8 API 认证：JWT、JWT → key、OAuth2、可信头、认证 webhook | P6 | JWT、JWT→key、OAuth2、可信头、认证 webhook |
| §8.21.9 | 8.21.9 网络控制：IP 白名单与可信代理 | P6 | IP 白名单与可信代理 |
| §8.21.10 | 8.21.10 本地账户、登录安全与会话 | P6 | 本地账户、登录安全与会话 |
| §8.21.11 | 8.21.11 MCP 身份流程（引用 §8.10） | P7 | MCP 身份流程 |
| §8.21.12 | 8.21.12 RBAC 补充（并入 §6.2） | P6 | RBAC 补充 |
| §8.21.13 | 8.21.13 测试要点（`test_suite`） | P6 | 身份测试要点 |
| §8.21.14 | 8.21.14 管理 API 资源 | P6 | 身份管理 API 资源 |
| §8.22 | 8.22 告警 | P8 | 告警 |
| §8.22.1 | 8.22.1 两类告警来源 | P8 | 两类告警来源 |
| §8.22.2 | 8.22.2 27 种告警类型 | P8 | 27 种告警类型（预算阈值判定纯函数在 P0） |
| §8.22.3 | 8.22.3 渠道与路由 | P8 | 渠道与路由 |
| §8.22.4 | 8.22.4 db_exceptions 旁路 | P8 | db_exceptions 旁路 |
| §8.22.5 | 8.22.5 授权核实结论 | P8 | 授权核实结论 |
| §8.22.6 | 8.22.6 管理 API 资源（集成、guardrail、策略、告警） | P8 | 集成/guardrail/策略/告警管理 API 资源 |
| §8.23 | 8.23 平台功能 | P9 | 平台功能 |
| §8.23.0 | 8.23.0 crate 与运行单元归属 | P9 | crate 与运行单元归属 |
| §8.23.1 | 8.23.1 Prompt 管理 | P9 | Prompt 管理 |
| §8.23.2 | 8.23.2 策略引擎 | P9 | 策略引擎 |
| §8.23.3 | 8.23.3 decisions / extraction / systemone | P9 | decisions / extraction / systemone |
| §8.23.4 | 8.23.4 Skills | P9 | Skills |
| §8.23.5 | 8.23.5 Memory | P9 | Memory |
| §8.23.6 | 8.23.6 Harness 与 sandbox-runner 服务 | P9 | Harness（依赖 P7 的 sandbox-runner） |
| §8.23.7 | 8.23.7 A2A 协议与 agent registry | P9 | A2A 与 agent registry |
| §8.23.8 | 8.23.8 RAG | P9 | RAG |
| §8.23.9 | 8.23.9 Search tools | P9 | Search tools（免费额度计数） |
| §8.23.10 | 8.23.10 压缩（compression、native compaction） | P9 | 压缩 |
| §8.23.11 | 8.23.11 Response polling（Responses `background=true`） | P4 | Response polling（background Responses） |
| §8.23.12 | 8.23.12 Telemetry | P9 | Telemetry：按 §16.1 #3 记"不适用" |
| §8.23.13 | 8.23.13 Lens 与 agent traces | P9 | Lens 记"不适用"（§16.1 #2）；agent traces 与内置基础 trace 浏览实现 |
| §8.23.14 | 8.23.14 Workflows | P9 | Workflows |
| §8.23.15 | 8.23.15 ROI calculator —— 不适用（参考源已退役） | —（不适用） | 无任务：参考源已于 `eeb192d4a7` 退役 ROI calculator（P0-R R1-c N1），任何阶段都不实现 |
| §8.23.16 | 8.23.16 Claude Code 插件市场 | P9 | Claude Code 插件市场 |
| §8.23.17 | 8.23.17 公共目录端点（model hub、cost map、skill hub 等） | P9 | 公共目录端点 |
| §8.23.18 | 8.23.18 Fallback 管理端点 | P10 | Fallback 管理端点（app::admin::routing） |
| §8.23.19 | 8.23.19 Anthropic beta header 目录的热重载与定时刷新 | P9 | Anthropic beta header 目录热重载与刷新 |
| §8.23.20 | 8.23.20 Subscription accounts | P9 | Subscription accounts |
| §8.23.21 | 8.23.21 UI 插件系统 | P9 | UI 插件系统 |
| §8.23.22 | 8.23.22 Compliance | P9 | Compliance（规则行为在 P0-R 核实） |
| §8.23.23 | 8.23.23 Onboarding（邀请链接领取） | P6 | Onboarding 邀请领取 |
| §8.23.24 | 8.23.24 Moyai | P9 | Moyai：按 §16.1 #4 记"不适用" |
| §8.23.25 | 8.23.25 未分类分组中其余条目的归属（逐条确认，P0-R R1-c 复核） | P0-R（+P9） | 已在 P0-R 核实，结论交 P9（liteadmin 不移植；ROI 行不适用） |
| §8.23.26 | 8.23.26 管理 API 资源（平台功能与智能路由） | P9 | 平台功能与智能路由管理 API |
| §8.24 | 8.24 智能路由 | P9 | 智能路由 |
| §8.24.1 | 8.24.1 在候选选择中的位置与通用契约 | P9 | 候选选择位置与通用契约 |
| §8.24.2 | 8.24.2 semantic auto_router | P9 | semantic auto_router |
| §8.24.3 | 8.24.3 complexity_router | P9 | complexity_router |
| §8.24.4 | 8.24.4 adaptive_router | P9 | adaptive_router |
| §8.24.5 | 8.24.5 quality_router | P9 | quality_router |
| §8.24.6 | 8.24.6 lar1_routing | P9 | lar1_routing |
| §8.24.7 | 8.24.7 savings baseline、benchmarks、autorouter baseline cache、shadow eval | P9 | savings baseline、shadow eval |
| §8.24.8 | 8.24.8 provider 预算路由、tag 路由、请求优先级、子调用计费 | P9（+P2） | provider 预算路由、tag 路由、请求优先级、子调用计费；priority_reservation 判定在 P2 准入 |
| §8.25 | 8.25 管理控制台 | P10 | 管理控制台 |
| §8.25.1 | 8.25.1 总则 | P10 | 总则 |
| §8.25.2 | 8.25.2 页面 → API 映射 | P10 | 页面 → API 映射 |
| §8.25.3 | 8.25.3 控制台验收 | P10 | 控制台验收（Playwright） |
| §8.26 | 8.26 请求与错误日志 | P10 | 请求与错误日志 |
| §8.26.1 | 8.26.1 问题与边界 | P10 | 问题与边界 |
| §8.26.2 | 8.26.2 数据模型 | P10 | 数据模型 |
| §8.26.3 | 8.26.3 写入路径 | P10 | 写入路径（并把第 10 步入队接入 P3 管道） |
| §8.26.4 | 8.26.4 采样、正文保留与脱敏 | P10 | 采样、正文保留与脱敏 |
| §8.26.5 | 8.26.5 查询 API | P10 | 查询 API |
| §8.26.6 | 8.26.6 健康历史与部署告警 | P10 | 健康历史与部署告警 |
| §8.26.7 | 8.26.7 后台任务 | P10 | 后台任务 |
| §8.27 | 8.27 交付物（CLI、部署、扩展） | P11 | 交付物 |
| §8.27.1 | 8.27.1 Rust CLI：`litellm` | P11 | Rust CLI |
| §8.27.2 | 8.27.2 VS Code 扩展 | P11 | VS Code 扩展 |
| §8.27.3 | 8.27.3 Terraform provider | P11 | Terraform provider |
| §8.27.4 | 8.27.4 部署产物（`deploy/`） | P11 | 部署产物 |
| §9 | 9. 数据模型（`scripts/schema.sql` 概要） | 跨阶段（P1 起） | `scripts/schema.sql` 在 P1 建立基础表，各阶段按 DDL 流程追加本阶段的表 |
| §10 | 10. 非功能需求 | P0-R（+P12） | P0-R：冻结硬件、DB RTT、同步复制拓扑与门槛；P12：压测验证 |
| §11 | 11. 测试策略 | 跨阶段（P0 起） | P0：唯一 test_suite 入口与规则；每阶段按本节写测试；P12：严格发布模式 |
| §12 | 12. 移植矩阵（官方 crate → 新 crate） | 跨阶段 | P0：util、domain::cost、circuit-breaker FSM；P1：http、cloud-auth、secrets、redis、catalog、tokenizer（仅 tiktoken，D23）；P3：protocol、providers、inference、cache-memory（D23，自 P1 移入）；P5：HF tokenizer（D23）；P7：gateway-mcp；P8：clickhouse；P9：语义/对象缓存 |
| §13 | 13. 一刀切上线 | P12 | 一刀切上线 |
| §13.1 | 13.1 灾备 | P12（+P1） | P1：PG 持久性前提写入部署文档与 ready 判定；P12：灾备演练 |
| §14 | 14. ADR 清单（实现阶段写入 `docs/adrs/`） | 跨阶段 | 每条 ADR 在其决定首次落地的阶段写入 `docs/adrs/`（见"ADR 归属"表） |
| §15 | 15. 风险 | 跨阶段（P0-R） | 风险缓解随各阶段；"第一阶段"原型（rmcp、SAML 库评估）在 P0-R，SAML 部分于 2026-11-03 由 adr_034 改写为纯 Rust 路线 |
| §16 | 16. 设计 Review 记录（三轮） | 不产生任务 | 设计 Review 记录，供追溯 |
| §16.1 | 16.1 原待定事项及其决定 | 跨阶段 | 9 项代决分别落在 —（#1，ROI 已于参考源退役，不适用）、P9（#2–#4）、P9（#5 内置 trace 浏览）、P11（#6 `lite` 别名）、P8（#7 key 外部存储）、P11（#8 semver）、P4（#9 conversation） |
| §17 | 17. 留给实现者的事项 | P0-R | 留给实现者的事项：待核实事实、表 B 归类、性能门槛冻结、离线回放范围冻结；费用上界能力矩阵在对应适配器阶段入口确认 |
| 附录 A | 附录 A. 能力对等矩阵 | P12 | 对等矩阵为切换门禁，`xtask parity` 在 P12（矩阵状态由各阶段维护） |
| §A.1 | A.1 Provider × 端点 | P3（+P5） | 15 个样板 provider 在 P3，其余约 200 个在 P5 |
| §A.2 | A.2 HTTP 能力（来自旧 proxy 路由） | 跨阶段 | 按下列能力域分配 |
| A.2-g01 | Chat / Completions / Embeddings / Moderations / Rerank（13 条，Rust 归属：app::inference::{chat,completions,embeddings,moderations,rerank}） | P3（+P4） | chat/completions/embeddings 在 P3；moderations/rerank 在 P4 |
| A.2-g02 | Responses / Realtime / Live（29 条，Rust 归属：app::inference::{responses,realtime}） | P4 | Responses / Realtime / Live |
| A.2-g03 | Anthropic Messages / count_tokens（3 条，Rust 归属：app::inference::messages） | P3 | Anthropic Messages / count_tokens |
| A.2-g04 | Google 原生（generateContent / countTokens / Interactions / 托管 agents）（19 条，Rust 归属：app::inference::{gemini_native,interactions}） | P4 | Google 原生 |
| A.2-g05 | Images / Audio / Video / OCR（16 条，Rust 归属：app::inference::{images,audio,video,ocr}） | P4（+P5） | Images / Audio / Video / OCR |
| A.2-g06 | Files / Batches / Fine-tuning（22 条，Rust 归属：app::inference::{files,batches,fine_tuning}） | P4 | Files / Batches / Fine-tuning |
| A.2-g07 | Vector stores / RAG / Search（31 条，Rust 归属：app::inference::{vector_stores,rag,search}） | P4（+P9） | vector stores 在 P4；RAG 与 search 在 P9 |
| A.2-g08 | Assistants / Threads / Containers / Evals（23 条，Rust 归属：app::inference::{assistants,containers,evals}） | P4 | Assistants / Threads / Containers / Evals |
| A.2-g09 | Skills（API 与发现）（7 条，Rust 归属：app::platform::skills） | P9 | Skills |
| A.2-g10 | 推理工具类 utils（4 条，Rust 归属：app::inference::utils） | P4 | 推理工具类 utils |
| A.2-g11 | Passthrough（内置 provider 透传与配置）（44 条，Rust 归属：app::passthrough） | P4 | Passthrough |
| A.2-g12 | Claude Code 网关（11 条，Rust 归属：app::platform::claude_code_gateway） | P9 | Claude Code 网关 |
| A.2-g13 | Claude Code 插件市场（8 条，Rust 归属：app::platform::claude_code_marketplace） | P9 | Claude Code 插件市场 |
| A.2-g14 | MCP（93 条，Rust 归属：app::mcp + api-http::mcp） | P7 | MCP |
| A.2-g15 | A2A / Agents（16 条，Rust 归属：app::agents） | P9 | A2A / Agents |
| A.2-g16 | Agent traces（OTLP 接收与查询）（9 条，Rust 归属：app::platform::traces） | P9 | Agent traces |
| A.2-g17 | Workflows（8 条，Rust 归属：app::platform::workflows） | P9 | Workflows |
| A.2-g18 | Memory（5 条，Rust 归属：app::platform::memory） | P9 | Memory |
| A.2-g19 | Decisions（decisions / systemone / extraction）（3 条，Rust 归属：app::platform::decisions） | P9 | Decisions |
| A.2-g20 | Guardrails（24 条，Rust 归属：app::guardrails） | P8 | Guardrails |
| A.2-g21 | Policies（29 条，Rust 归属：app::policy） | P9 | Policies |
| A.2-g22 | Prompts（10 条，Rust 归属：app::prompts） | P9 | Prompts |
| A.2-g23 | Tool 管理与策略（8 条，Rust 归属：app::admin::tools） | P7 | Tool 管理与策略 |
| A.2-g24 | SSO / SCIM / 登录 / 会话 / JWT 映射（50 条，Rust 归属：app::identity） | P6 | SSO / SCIM / 登录 / 会话 / JWT 映射 |
| A.2-g25 | Onboarding / 邀请（6 条，Rust 归属：app::identity::onboarding） | P6 | Onboarding / 邀请 |
| A.2-g26 | Keys（16 条，Rust 归属：app::admin::keys） | P10（+P2） | Keys |
| A.2-g27 | Users / Teams / Orgs / Customers / Projects（68 条，Rust 归属：app::admin::tenancy） | P10 | Users / Teams / Orgs / Customers / Projects |
| A.2-g28 | Models / Credentials / Access groups（45 条，Rust 归属：app::admin::models） | P10 | Models / Credentials / Access groups |
| A.2-g29 | 模型目录 / cost map 刷新（6 条，Rust 归属：app::admin::catalog） | P10（+P1） | 模型目录 / cost map 刷新 |
| A.2-g30 | Anthropic beta headers 配置（4 条，Rust 归属：app::admin::catalog） | P9 | Anthropic beta headers |
| A.2-g31 | 智能路由（auto / adaptive / complexity router）（13 条，Rust 归属：app::router::smart） | P9 | 智能路由 |
| A.2-g32 | Router 设置 / Fallback 管理（5 条，Rust 归属：app::admin::routing） | P10 | Router 设置 / Fallback 管理 |
| A.2-g33 | Spend / Analytics / Audit / Logs（96 条，Rust 归属：app::admin::spend / app::admin::audit） | P10 | Spend / Analytics / Audit / Logs |
| A.2-g34 | Budgets / Tags（13 条，Rust 归属：app::admin::limits） | P10 | Budgets / Tags |
| A.2-g35 | 成本设置与估算（8 条，Rust 归属：app::admin::pricing） | P10 | 成本设置与估算 |
| A.2-g36 | FinOps 导出（CloudZero / Vantage）（12 条，Rust 归属：app::integrations::finops） | P8 | FinOps 导出 |
| A.2-g37 | Subscription accounts（4 条，Rust 归属：app::platform::subscription_accounts） | P9 | Subscription accounts |
| A.2-g38 | Cache 管理（10 条，Rust 归属：app::admin::cache） | P10 | Cache 管理 |
| A.2-g39 | Callbacks / 集成管理（10 条，Rust 归属：app::integrations） | P8 | Callbacks / 集成管理 |
| A.2-g40 | 外部连接器（Moyai / LiteAdmin Slack）（4 条，Rust 归属：app::integrations::connectors） | P9 | 外部连接器（Moyai 记"不适用"） |
| A.2-g41 | 告警 / 邮件（4 条，Rust 归属：app::alerting） | P8 | 告警 / 邮件 |
| A.2-g42 | 配置 / 设置 / UI 设置 / Secret 后端覆盖（29 条，Rust 归属：app::admin::settings） | P10 | 配置 / 设置 / Secret 后端覆盖 |
| A.2-g43 | 公开目录（public hub / UI 发现）（18 条，Rust 归属：app::platform::public_catalog） | P9 | 公开目录 |
| A.2-g44 | Telemetry（5 条，Rust 归属：app::platform::telemetry） | P9 | Telemetry（记"不适用"） |
| A.2-g45 | Lens（3 条，Rust 归属：app::platform::lens） | P9 | Lens（记"不适用"） |
| A.2-g46 | UI 插件（3 条，Rust 归属：app::platform::ui_plugins） | P9 | UI 插件 |
| A.2-g47 | Compliance（2 条，Rust 归属：app::platform::compliance） | P9 | Compliance |
| A.2-g48 | 控制台静态资源与品牌（8 条，Rust 归属：api-http::console） | P10 | 控制台静态资源与品牌 |
| A.2-g49 | Health / Metrics / Debug / Ops（31 条，Rust 归属：api-http::ops） | P10（+P1、P3、P6、P8） | Health / Metrics / Debug / Ops（P1 验收 `/health/liveliness`、`/health/liveness`、`/health/readiness` 的 GET 与 OPTIONS 共 6 行，D24；`/health/backlog`、`/health/drain`、`/health/shared-status` → P3；`/health/license` → P6；`/health/services`、独立端口 `/health` 与 `/metrics` → P8；其余 `/health*` → P10） |
| A.2-g50 | 运行时注册路由（不计入总数） | P0-R（+P1、P7、P10） | 已核实并逐条列出 11 条（P0-R）：admin MCP `/admin` 挂载在 P7；`/metrics`、独立端口 `/health` 在 P1/P8；文档与 OpenAPI 路由、根路径在 P10；配置式透传在 P4 |
| A.2-g51 | 源码中定义但未接入 app 的路由（30 条，不计入总数，状态均为 `不适用`，P0-R R1-c 核实） | P0-R | 已全部记"不适用"（P0-R）；ROI calculator 已于参考源退役，无可达能力 |
| A.2-g52 | 多处定义的同一路由（生效者按注册顺序取第一个匹配者，P0-R R1-c 核实） | P0-R | 生效者已核实（P0-R）：`GET /` 默认为 Swagger UI，新系统不适用；`/.well-known/oauth-authorization-server` 由 discoverable 生效，归 P7 |
| §A.3 | A.3 非路由能力 | 跨阶段 | 按下列子节分配 |
| §A.3.1 | A.3.1 日志 / 可观测性集成（callback） | P8 | callback 集成 |
| §A.3.2 | A.3.2 Guardrails | P8 | guardrails |
| §A.3.3 | A.3.3 Proxy hooks | 跨阶段 | 逐 hook 归属：限流器统一（A.3.3.1）与 batch 限流在 P2/P4；guardrail 类在 P8；Responses/托管资源类在 P4；skills/智能路由类在 P9；key/user 事件 hook 在 P8；两项记"不适用"在 P2 |
| §A.3.4 | A.3.4 缓存后端（8） | P3（+P9） | 内存与 Redis 在 P3；语义与对象存储后端在 P9 |
| §A.3.5 | A.3.5 Secret / 密钥管理（9） | P1 | secret 后端 |
| §A.3.6 | A.3.6 路由 | P3（+P4、P9） | 基础路由与 continuation_prefill 在 P3（P-18），responses_api_deployment 与 continuation 的 Responses 客户端协议在 P4，智能路由、provider-budget-routing、budget_limiter、savings_baseline、lar1_routing、request_priority 排队与 search_api_router 在 P9（D16） |
| §A.3.7 | A.3.7 鉴权与身份 | P2（+P6） | virtual key 在 P2；SSO/SAML/SCIM/JWT/OAuth2 在 P6 |
| §A.3.8 | A.3.8 告警 | P8 | 告警 |
| §A.3.9 | A.3.9 平台功能 | P9 | 平台功能 |
| §A.3.10 | A.3.10 定时任务（22） | 跨阶段→P12 | 22 个定时任务各在所属阶段实现（由 P1 的 JobScheduler 承载），P12 逐项核对 |
| §A.3.11 | A.3.11 管理 UI | P10 | 管理 UI 页面 |
| §A.3.12 | A.3.12 企业能力（[ENT]） | P6（跨阶段） | [ENT] 能力的授权门控在 P6；各能力在所属阶段黑盒重写 |
| §A.3.13 | A.3.13 请求级参数清单 | P3（+P8、P9） | A.3.13.1–4、6–9 在 P3；A.3.13.5 guardrail/策略/prompt 参数在 P8/P9 |
| §A.4 | A.4 交付物与客户端 | P11 | 交付物与客户端 |
| §A.4.1 | A.4.1 SDK 函数替代 | P11（+P4） | SDK 函数替代核对；`/v1/utils/*` 端点在 P4 |
| §8.11.10 | 8.11.10 P10 管理面已验收任务的实现期回写（计划 Task 47） | P10 | 收尾补行 2026-12-05：P10 计划 Task 47 的设计回写，随父节 §8.11 归 P10 |
| §8.18.10 | 8.18.10 P4 实现期回写 | P4 | 收尾补行 2026-12-05：P4 计划的实现期回写，随父节 §8.18 归 P4 |

### 反向核对（阶段 → 设计条目）

| 阶段 | 可追溯到的设计条目（上表中以该阶段为主或为"+"的行） | 是否存在无设计依据的工作 |
|---|---|---|
| P0 | §2.4、§3、§4.3、§5、§5.1、§5.2、§6、§6.1、§6.2、§6.4、§6.5、§6.6、§8.2、§8.3、§8.7.1、§8.8、§8.17.10、§8.22.2（阈值判定）、§11、§12、§14 | 无。`.githooks/pre-commit` 依据 §2.4"Git hooks"行与 §5.1；ADR 写入依据 §14 |
| P0-R | §8.17.4、§8.18.0、§8.23.25、§10、§13、§15、§17、A.2-g50/g51/g52 | 无 |
| P1 | §4、§4.1、§5.3、§7.3.5、§8.8、§8.9、§8.12、§8.13、§8.14、§8.16、§9、§12、§13.1、A.3.5、A.2-g29/g49 | 无。`xtask catalog-sync` 依据 §5.1"xtask：目录刷新"与 §8.8 完整性策略 |
| P2 | §6.1、§6.3、§6.4、§8.1、§8.2、§8.7、§8.7.1、§8.11.3、§8.19.3、§8.24.8（优先级判定）、A.3.3、A.3.7 | 无 |
| P3 | §4.1（排空）、§4.2、§4.3、§5.3、§6.3、§6.5、§7、§7.1、§7.2、§7.3.8、§7.4.*（除 7.4.6）、§7.5.*（除 7.5.4）、§8.3、§8.4、§8.4.1、§8.4.2、§8.5、§8.6、§8.9（请求/路由指标）、§8.12（P3 引导配置键）、§8.14、§8.14.1、A.1、A.2-g01/g03 与 g49 的三个 health 行（`/health/backlog`、`/health/drain`、`/health/shared-status`，D34）、A.3.3.1（D-W1 等七行的 HTTP 验收与 D-T5）、A.3.4、A.3.6、A.3.13 | 无 |
| P4 | §4.2、§7.5.4、§8.15、§8.18.*、§8.23.11、A.2-g01/g02/g04–g08/g10/g11、A.4.1（utils） | 无 |
| P5 | §6.4（免费额度与训练覆盖价）、§7.3–§7.3.7、§7.4.6、§8.18.3、A.1、A.2-g05 | 无 |
| P6 | §6.2、§8.1、§8.11.1、§8.17.*、§8.21.*（除 8.21.11）、§8.23.23、A.2-g24/g25、A.3.7、A.3.12 | 无。§8.12 启动顺序中授权评估的插入依据 §8.12"启动顺序" |
| P7 | §6.2、§8.10.*、§8.11.5、§8.21.11、A.2-g14/g23 | 无 |
| P8 | §6.4（guardrail 单位按 region）、§8.9、§8.11.6、§8.11.9、§8.17.13、§8.19.*、§8.20.*、§8.22.*、§16.1 #7、A.2-g20/g36/g39/g41、A.3.1、A.3.2、A.3.8 | 无 |
| P9 | §6.4（sandbox 覆盖价）、§8.5、§8.11.6、§8.11.7、§8.23.*（除 .11/.15/.18/.23）、§8.24.*、§16.1 #2–#5、A.2 平台各组、A.3.9 | 无 |
| P10 | §6.2、§8.7.1（人工核对 API）、§8.11.*、§8.23.18、§8.25.*、§8.26.*、A.2 管理各组、A.3.11 | 无。把请求日志入队接入第 10 步依据 §4.2 与 §8.26.3 |
| P11 | §2.2、§2.4（镜像）、§8.10.12（CLI 复用）、§8.27.*、§16.1 #6/#8、A.4、A.4.1 | 无 |
| P12 | §1、§2.1、§10、§11、§13、§13.1、附录 A、A.3.10 | 无 |

## 设计 ↔ 计划匹配性审查结论

**核对范围**：设计文档全部 308 个 `##`–`####` 标题（§1–§17、附录 A、A.1、A.2 及其 52 个能力域分组、A.3 及 A.3.1–A.3.13、A.4、A.4.1）逐条映射到阶段，`#####` 小节按父标题继承；反向核对 P0–P12 与 P0-R 的全部工作项均能追溯到至少一个设计条目。脚本化核对（标题清单与映射表做连接，缺失或多余均报错）结果：0 个未映射标题、0 个多余映射。

**发现的不匹配及处理**：

1. `[不匹配] §15、§17"在实现计划第一阶段"完成的核实、原型与冻结 ↔ P0（任务说明给定的代码基础范围）：P0 不含这些调研项 → 建议修复：新增并行的 P0-R 调研轨（R1–R6），每项设为后续阶段的入口门禁。` 已按此修复。
2. `[不匹配] §10/§17"PG 拓扑和性能门槛须在实现计划批准前冻结" ↔ 本路线图：计划在门槛冻结之前编写，冻结需要真实硬件与数据库拓扑，编写计划时无法满足 → 建议修复：把冻结（R3）设为 P2 入口门禁，即在第一笔 PG 计费事务实现之前完成。` 已按此处理；这是对设计时序要求的偏离，需要用户知悉并确认。
3. `[不匹配] 任务说明建议的顺序（P6 MCP、P7 身份）↔ §8.10.12（授权服务器需要 §8.21.10 的登录会话）与 §8.17（FeatureId 门控）：MCP 依赖身份与授权 → 建议修复：身份与授权为 P6、MCP 为 P7。` 已按此调整。
4. `[不匹配] §8.12 启动顺序含 LicenseEvaluation ↔ P1：授权机制在 P6 才实现 → 建议修复：P1 实现其余启动步骤，P6 在规定位置插入并加完整启动顺序测试。` 已写入 P1、P6 与 Review Focus。
5. `[不匹配] §4.2 第 10 步"请求日志异步入队" ↔ P3：§8.26 在 P10 才实现 → 建议修复：P3 退出条件不含该步，P10 接入并加完整步骤顺序测试。` 已写入 P3、P10 与 Review Focus。
6. `[不匹配] §5.1"把 .githooks 中同步价格文件的 hook 改写为 shell 或 xtask" ↔ 基线 a713ed6bab：.githooks 只有纯 shell 的 commit-msg，不存在价格同步 hook → 建议修复：P0 保留 commit-msg，新增调用 xtask zero-python 的 pre-commit；目录快照同步做成 P1 的 xtask catalog-sync，不放进提交 hook，避免提交时访问网络。` 已按此处理。
7. `[不匹配] 任务说明要求"用真实录制的 provider usage 载荷测试归一化" ↔ 参考仓库：仓库内没有入库的 live 录制（VCR 录制存于 Redis，见 tests/VCR_TESTING.md） → 建议修复：P0 使用官方 cost parity golden 用例（tests/integration/cost_calculation/cases/*.py：provider 线格式 usage + Python 实现验证过的期望金额）与 litellm-rust/crates/model-catalog/tests/price_lookup_reference.json，并在 fixture 中引用源路径与行号；P3/P5 的"凭证 + 真实录制"里程碑完成后，把 live 录制的 usage 加入同一组归一化测试。` 已写入 P0 计划。
8. `[不匹配] §8.8"移植 cost（Decimal 定价）" ↔ 官方 cost crate：金额为 f64，且 README 写明尚无 calculate → 建议修复：P0 移植价格数据模型与 band/rate 解析并改为 Decimal，计价函数按 Python generic_cost_per_token 的行为新写，以 golden 金额验证。` 已写入 P0 计划。
9. `[不匹配] §6.4 全部计量单位的计价 ↔ P0：search 免费额度需要 PG 计数（`free_quota_counters`），训练与 sandbox 价格只来自覆盖价，guardrail 单价按 region 解析需要 deployment 区域 → 建议修复：P0 完成全部目录字段的解析与计价（官方 lower.rs 已把 tiered_pricing 降为分档费率、把 uplift 降为 Adjustments，可直接移植），上述三类在 P5、P8、P9 随其数据来源落地；在此之前这些单位按 §6.4 记 `price_missing`，不按 0 计费。` 已写入 §6.4 行与 P0 计划。
10. `[不匹配] §11 domain 覆盖率 100% ↔ 编译纪律"阶段末只做一次全量 build + test"：覆盖率测量需要一次插桩编译 → 建议修复：P0 编译预算显式增加一次 cargo llvm-cov 运行并说明原因。` 已写入 P0 计划的编译次数预算。
11. `[不匹配] §11 要求 CI 门禁 ↔ §5.1 最终目录结构：没有 CI 配置文件的位置 → 建议修复：P0 交付可在任何 CI 中调用的 xtask 命令与 git hook；CI 工作流文件的托管位置在 P11 交付物阶段向用户确认后再落地。` 已记录，待 P11 决策。

**结论**：在上述处理之后，设计条目到阶段、阶段到设计条目两个方向均无遗漏、无超范围工作。第 2 条（性能门槛冻结时点）和第 11 条（CI 配置位置）需要用户确认。

### 双向审查结论

**收尾复核（2026-12-05，docs-closeout lane）**。上一节"设计 ↔ 计划匹配性审查结论"是起草时的审查结果，保留不改；本节按当前设计文档重新做一次双向核对。

**核对范围**：设计文档当前全部 310 个 `##`–`####` 标题（其中带数字节号的 222 个，附录 A 系列 18 个，A.2 能力域分组等无节号标题按父标题核对），对照上文"设计 ↔ 计划对照表"的 307 行与"反向核对（阶段 → 设计条目）"表；各阶段计划自身的逐节对照表（2026-12-05 已为 P0-R、P0 至 P12 全部补齐并通过 `check-plan-traceability.sh`）。

**正向（设计 → 阶段）**：`##`/`###` 级节号全部在对照表中有行。`####` 级原有 2 个节号没有行，都是起草路线图之后才写入设计的实现期回写小节：§8.11.10"P10 管理面已验收任务的实现期回写（计划 Task 47）"与 §8.18.10"P4 实现期回写"；两行已补在对照表末尾（2026-12-05），现全部节号都有行。

**反向（阶段 → 设计）**：对照表的阶段列中，P0-R 与 P0 至 P12 每个阶段都至少出现 7 次（P12 最少为 7 次，P0-R 8 次，P9 最多为 61 次）；每个阶段在"反向核对（阶段 → 设计条目）"表中有专行。没有找不到设计来源的阶段工作项。

**不匹配清单与处理**：
- [不匹配，已修正] §8.11.10 ↔ 对照表无行：这是 P10 计划 Task 47 的设计回写，内容归 P10，父节 §8.11 的行已经列给 P10，比照本表对 `#####` 小节"随父标题所在行的阶段"的处理归 P10。处理：已在对照表末尾补行（P10），不改阶段划分。
- [不匹配，已修正] §8.18.10 ↔ 对照表无行：这是 P4 计划的实现期回写，父节 §8.18 已列给 P4，归 P4。处理：已在对照表末尾补行（P4）。

**结论**：上述两处已补行修正，设计条目到阶段、阶段到设计条目两个方向都没有未处理项。上一节第 2 条（性能门槛冻结时点）与第 11 条（CI 配置位置）的用户确认，见路线图正文与各阶段计划的执行记录，本节不重复。
