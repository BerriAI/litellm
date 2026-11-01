# P0-R 第一阶段调研与冻结 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 完成设计要求在"实现计划第一阶段"完成的全部核实、原型与门槛冻结（路线图 R1–R6），使 P2、P6、P7、P12 的入口门禁具备书面结论。

**Architecture:** 不产生生产代码。调研任务把带证据（参考源 `文件:行`）的结论写入本计划工作区的发现文件，由一个集成任务统一回写设计文档（把"待核实/未核实"替换为已确认的事实或"不适用（附理由）"）与附录 A 状态列；冻结类结论写成 ADR（`docs/adrs/adr_007` 起）。唯一的代码产物是 R4 的 `rmcp` 原型，放在仓库外的临时目录，结论写 ADR 后删除，不进入 workspace。

**Tech Stack:** 参考源只读（`/Users/aidenpan/RustroverProjects/litellm`，提交 `a713ed6bab`）；Rust 1.98 / `rmcp`（R4 原型）；Markdown。

**Spec:** `docs/superpowers/specs/2026-10-31-rust-rewrite-design.md`（§10、§13、§15、§17、§8.10.5、§8.17.4 表 B、§8.18.0、§8.19.2、§8.20、§8.21.4、§8.23.21、§8.23.22、§8.23.25、§8.24、附录 A）；路线图 `docs/superpowers/plans/2026-11-01-rust-rewrite-roadmap.md` 的 P0-R 节。

## Global Constraints

- 零 Python：仓库内不新增任何 Python 文件或 Python 调用；读参考源用 `Read`/`cat`/`grep` 管道，不在参考源中执行 Python（§2.4）。
- `enterprise/` 目录只按文件名与公开行为（文档、路由名、公开 README）判断，**不读其代码**（§2.4、§17）。
- 每条结论必须带参考源证据：`路径:行号`（相对参考仓库根），或"在 `路径` 中未找到（检索式：…）"；禁止凭类比或经验下结论（用户规则：第一性原理、事实为本）。
- 结论分三类：`已确认`（附证据与新系统落点）、`不适用（附理由）`（例如旧系统未挂载）、`设计方决定`（参考源无法回答时，在用户授权下按推荐项裁定并标 **[设计方决定]**）。
- 设计文档、附录 A 只由集成任务（Task 9）修改；调研任务只写各自的发现文件，避免并行写冲突。
- ADR 格式遵循 `docs/adrs/AGENTS.md`；编号从 `adr_007` 起，Context 中注明设计章节。
- 编译纪律：只有 R4 原型需要编译，放在仓库外临时目录，单次 `cargo build --profile release-fast`（原型自带 `[profile.release-fast]`），不在 workspace 内编译；与其他编译不并行。
- Commit 格式 `<type>(<scope>): <subject>` + body + `Co-Authored-By: Claude Opus 4.6 <noreply@anthropic.com>`；只本地提交，不 push。
- 发现文件路径：`.superpowers/sdd/2026-11-01-rust-rewrite-p0r-research-freeze/findings-<task>.md`（工作区不入库；集成后结论以设计文档与 ADR 为准）。

## Review Focus

1. 证据造假或过期：引用的 `文件:行` 与参考源 `a713ed6bab` 不符——集成任务抽查每份发现文件至少 20% 的证据行。
2. 类比结论：同族 integration/guardrail 用"同上"推断端点——每个未核实名称单独给证据。
3. `enterprise/` 代码被读取——R2 发现文件必须声明只用了文件名、路由与公开文档。
4. 冻结门槛不可测：R3/R6 的每个门槛必须给出测量方法、负载模型与判定公式，P2/P12 能直接执行。
5. 集成遗漏：设计文档中"待核实/未核实"标记在集成后必须为 0（附录 A 状态列中仍有理由的 `待核实` 除外，且需列出理由与归属阶段）。

---

### Task 1: R1-a 推理端点旧行为核实（§8.18.0、§8.18.3、§8.18.x 中的待核实项）

**Files:**
- Create: `.superpowers/sdd/2026-11-01-rust-rewrite-p0r-research-freeze/findings-r1a.md`

**Interfaces:**
- Consumes: 设计文档中 §8.18 范围内全部含"待核实/未核实"的行（含：fine-tuning 成本跟踪、evals 语义、skills 所有权字段、compact 对非原生 provider 的行为，及 §8.18.0 表中其余标注项）。
- Produces: 发现文件，每项一节：`设计位置（§/行）`、`原文`、`结论类别`、`证据`、`新系统落点（建议替换文本）`。

- [x] **Step 1:** 用 `grep -n "待核实\|未核实"` 管道列出设计文档 §8.18 区间（含 §8.18.0 表）的全部条目，写入发现文件的清单节（编号 A1…An）。
- [x] **Step 2:** 逐项读参考源确认行为，记录证据；无法从代码确定的，写明检索式与"未找到"，并给出推荐的 [设计方决定]。
- [x] **Step 3:** 自检：清单条数 = 结论条数；每条有证据或检索式。

### Task 2: R1-b 集成、guardrail 与告警端点核实（§8.19.2、§8.20、附录 A.3.1/A.3.2 中的未核实项）

**Files:**
- Create: `…/findings-r1b.md`

**Interfaces:**
- Consumes: §8.19.2 表中标"未核实"的端点、凭证、批量方式（含 braintrust、mlflow、traceloop、lunary 等）；§8.20 表中 `conduct`（底层 HTTP API）、`dynamoai`（env 名）、`noma_v2`（模式）等未核实项；附录 A.3.1"待核实（不在 Literal 中、经其他分发路径注册）"名单。
- Produces: 同 Task 1 结构；`conduct` 需给出明确结论：存在公开 HTTP 协议（给出端点与报文）或只能 webhook 适配（写明对等影响）。

- [x] **Step 1:** 列清单（B1…Bn）。
- [x] **Step 2:** 逐项核实。SDK 封装的集成（mlflow、traceloop、lunary 等）要追到 SDK 实际调用的 HTTP 端点或 OTLP 约定；追不到的写明并给出 [设计方决定]（例如"以 OTLP preset 实现"）。
- [x] **Step 3:** A.3.1 待核实名单逐个确认注册路径（`litellm_core_utils/litellm_logging.py` 等），给出"是否独立集成 / 别名 / 已删除"。

### Task 3: R1-c 平台功能、UI 能力与路由核实（§8.23.21、§8.23.22、§8.23.25、§8.24、附录 A.2、附录 A.3.9–A.3.11 中的待核实项）

**Files:**
- Create: `…/findings-r1c.md`

**Interfaces:**
- Consumes: §8.23.21 UI 插件安全模型；§8.23.22 合规规则（EU AI Act、GDPR）；§8.23.25 未分类条目；§8.24 auto router 基准/影子评估算法与表、`kubernetes_pod_discovery` 用途；UI 能力索引中的待核实行（个人 provider 连接的 OAuth provider 列表、policy 模板 enrich/suggest 的模型与 prompt、decisions/SystemOne）；附录 A.2 的运行时注册路由（pass-through、自定义路由、`include_router(prefix=…)` 前缀、非字面量路径如 `liteadmin`）与多处定义路由的生效者；附录 A.2"源码中定义但未接入 app 的路由（30 条）"按 §16.1 已决定记 `不适用（旧系统未挂载）`。
- Produces: 同 Task 1 结构；附录 A.2 部分额外产出"新增行"（运行时注册路由）与"生效者"表（路由 → 生效定义的 `文件:行` 与依据：FastAPI 注册顺序/挂载顺序）。

- [x] **Step 1:** 列清单（C1…Cn）。
- [x] **Step 2:** 逐项核实；合规规则需列出旧系统实际检查项（逐条），而不是概述。
- [x] **Step 3:** 路由生效者：按 `proxy_server.py` 中 `app.include_router` 的顺序与 FastAPI 先注册先匹配的规则判定，给出证据行。

### Task 4: R2 §8.17.4 表 B 四项 `enterprise/` 能力的 FeatureId 归类

**Files:**
- Create: `…/findings-r2.md`

**Interfaces:**
- Consumes: §8.17.4 表 B 中标 [待核实] 的四项；`enterprise/` 的目录与文件名列表（`ls`/`find` 输出，不打开 `.py` 文件内容）；参考仓库 `docs/` 中的公开文档。
- Produces: 每项：建议 `FeatureId`（沿用表 B 已有的命名规则）、归类依据（文件名、公开文档路径）、声明"未读取 enterprise 代码"。

- [x] **Step 1:** 列出四项与可用的非代码证据。
- [x] **Step 2:** 归类并写理由；无法仅凭文件名与公开文档判断的，按"核心不门控"原则（§8.17：核心能力永不门控）给出 [设计方决定]。

### Task 5: R3 性能门槛与压测基线冻结（ADR）

**Files:**
- Create: `docs/adrs/adr_007_performance_gates_and_benchmark_baseline.md`

**Interfaces:**
- Consumes: 设计 §10（含关键路径往返清单与新增发布门槛项）、§13.1（PG 持久性前提：同步复制）、§15（账户争用、3 次同步提交、outbox 吞吐风险）、§8.19.3（outbox 单批 5000 行）。
- Produces: ADR，冻结下列各项，每项给出数值、测量方法（工具、负载模型、采样窗口、预热）与判定公式：
  1. 压测硬件规格（网关实例、PG primary + 同步 standby、Redis）与网络 RTT 假设（同可用区）；
  2. PG 拓扑：1 primary + 1 同步 standby（`synchronous_commit = on`，`synchronous_standby_names` 单个），与 §13.1 一致；
  3. 负载模型：请求形态配比（Call 流式/非流式、background Responses、Session、AsyncJob、Resource）、组织/团队分布（含单热点组织占比，用于账户争用）、上游模拟（固定延迟的本地 mock upstream 只用于隔离网关开销——注明这是性能基准工具，不是测试数据）；
  4. 发布门槛：网关端到端附加开销 p50/p99（含 3 次同步提交，按"必选往返数 × 实测 RTT + 处理时间"的公式给出上限）、流式首字节附加时延、同租户热点账户吞吐、Session 合并事务时延、AsyncJob 轮询吞吐（每实例每分钟领取作业数）、outbox 单批 5000 行事务时延与每秒事件数、单实例空载内存 < 150 MB、启动 < 2 s；
  5. 不达标的处理：触发 §15 的账户分片设计评审，不得以异步记账绕过。
  数值无法从参考源获得，按用户授权以 **[设计方决定]** 给出初值，并写明 P2 首次实测后只允许经 ADR 修订。

- [x] **Step 1:** 从设计 §10 关键路径表推导每种形态的必选往返数，写入 ADR 的"往返预算"节。
- [x] **Step 2:** 写出硬件、拓扑、负载模型与门槛数值和公式。
- [x] **Step 3:** 自检：每个门槛有测量方法与判定公式；与 §10、§13.1、§15 无矛盾。

### Task 6: R4 `rmcp` Redis 会话恢复原型（ADR）

**Files:**
- Create: `docs/adrs/adr_008_mcp_session_resumption_with_rmcp.md`
- 临时（不入库）：仓库外 `${TMPDIR}/rmcp-session-proto/`（独立 cargo 项目，结论写入 ADR 后删除）

**Interfaces:**
- Consumes: 设计 §8.10.5（会话元数据外置 Redis、流跨实例转交、`Last-Event-ID` 续传）、§15 风险行；`rmcp` crate 的当前公开 API（crates.io 最新稳定版，docs.rs）。
- Produces: ADR，结论为二选一并附证据：(a) `rmcp` 的 `SessionManager`（或等价扩展点）可接 Redis 实现跨实例恢复，给出 trait 名与方法签名；(b) 不足，需在 `infra-mcp` 实现自定义 `SessionManager`，列出需要自建的部分。附原型验证的场景：实例 A 建立会话 → 进程退出 → 实例 B 凭 `Mcp-Session-Id` 与 `Last-Event-ID` 续传，列出实际结果。

- [x] **Step 1:** 查阅 `rmcp` 当前版本的 streamable HTTP server 会话相关 API（docs.rs / 源码），记录版本号与扩展点。
- [x] **Step 2:** 在仓库外临时目录建原型：两个进程共享本机 Redis（若本机无 Redis，记录并改为以可替换的存储 trait + 进程内实现验证接口可行性，ADR 中写明未做真实 Redis 验证及 P7 补测项）。
- [x] **Step 3:** 运行场景，记录结果；写 ADR；删除临时目录。

### Task 7: R5 `samael` 维护状态评估（ADR）

**Files:**
- Create: `docs/adrs/adr_009_saml_library_choice.md`

**Interfaces:**
- Consumes: 设计 §8.21.4、§15 SAML 风险行；`samael` 的 crates.io / 仓库公开信息（最新版本与发布时间、维护者活跃度、未关闭的安全问题、依赖的 C 库与 feature）；xmlsec1 FFI 备选的工作量估计。
- Produces: ADR：选择 `samael` 或 xmlsec1 薄 FFI 封装，附评估表（版本、最近发布、未修复 CVE/issue、签名校验覆盖：响应签名、断言签名、加密断言、算法白名单）与 P6 需要的额外防护（XML 签名包裹攻击测试、算法禁用表）。

- [x] **Step 1:** 收集公开信息（WebSearch/WebFetch 或 crates.io API），记录来源 URL 与日期。
- [x] **Step 2:** 写评估表与决定。

### Task 8: R6 离线回放验收冻结（ADR）

**Files:**
- Create: `docs/adrs/adr_010_offline_replay_acceptance.md`

**Interfaces:**
- Consumes: 设计 §13（切换前门禁：离线回放验收）、§11（录制回放、严格发布模式）、§6.4（成本对比）、附录 A。
- Produces: ADR，冻结：覆盖范围（哪些端点族、provider 家族、流量样本来源——自有录制，不使用他人数据）、对比字段（状态码、错误类型、响应结构字段集、usage 各计量、成本到 Decimal 精度、流式事件序列）、偏差阈值（成本：逐请求绝对偏差与汇总相对偏差；usage：精确相等或说明允许的差异；结构：字段集合相等，排除时间戳与 id 等易变字段的列表）、判定与豁免流程（每个豁免需对应附录 A 行的"不适用（附理由）"或设计条目）。

- [x] **Step 1:** 从 §13、§11 推导必要对比维度。
- [x] **Step 2:** 写数值与豁免流程，标 **[设计方决定]**。

### Task 9: R1/R2 集成回写设计文档与附录 A

**Files:**
- Modify: `docs/superpowers/specs/2026-10-31-rust-rewrite-design.md`（§8.17.4 表 B、§8.18.x、§8.19.2、§8.20、§8.23.21、§8.23.22、§8.23.25、§8.24、附录 A.2/A.3 状态列、§17 对应行）
- Modify: `docs/superpowers/plans/2026-11-01-rust-rewrite-roadmap.md`（若结论改变某阶段的覆盖范围或入口条件）

**Interfaces:**
- Consumes: findings-r1a/r1b/r1c/r2。
- Produces: 设计文档中逐项替换：`[待核实]` → 已确认的事实（附证据路径）或 `不适用（附理由）` 或 **[设计方决定]**；附录 A 新增运行时注册路由行、生效者注记；§17 中已完成项标注"已于 P0-R 完成（ADR/章节）"。

- [x] **Step 1:** 抽查每份发现文件 ≥ 20% 的证据行与参考源一致（Review Focus 1），不一致的退回对应任务。
- [x] **Step 2:** 逐项回写；回写后 `grep -c "待核实\|未核实"` 只剩附录 A 状态列中有理由与归属阶段的项，列出清单。
- [x] **Step 3:** 运行 `cargo run --quiet --profile release-fast -p xtask -- zero-python`（增量，确认无 Python 引入），退出码 0。
- [x] **Step 4:** Commit：`docs(design): resolve P0-R verification items`（设计 + 路线图）。ADR 与发现文件由控制方在各任务审查通过后提交（并行任务不各自提交，避免 index 竞争）。

---

## 执行期裁定（回写）

执行中改变设计语义或范围的裁定逐条列出，每条注明改动的设计章节（及路线图位置）。设计正文已按此回写（提交 `99c26cb1b6` 与终审修复波次）；标 **[设计方决定]** 的是参考源无法回答、经用户授权由设计方裁定的事项。

| # | 来源 | 裁定 | 改动的设计章节 / 路线图 |
|---|---|---|---|
| 1 | Task 1 A6 | video 失败作业计费：部署配置 `failed_job_billing = charged \| free`，默认 `charged`（旧系统在创建时计费、与状态无关，默认不少计）**[设计方决定]** | §8.18.3 D（video 行）；路线图 P4 转入项（§7.4 部署配置 schema 增加该字段） |
| 2 | Task 1 A4 | evals 补 `GET/DELETE /v1/evals/{id}/runs/{run_id}` 两条路由 | §8.18.3 C/D（evals、eval runs 行）、附录 A.2 |
| 3 | Task 1 A5 | skills：`litellm_proxy` 托管的 skill 有 `created_by` 所有权，更正原文 | §8.18.3 C（skills 行） |
| 4 | Task 1 A7 | compact 由"仅 OpenAI/Azure"扩为按 deployment 声明 `CompactProvider`（旧系统对 15 个 OpenAI 兼容 provider 转发） | §8.18.3 A（compact 行）、§8.18.4.4 |
| 5 | Task 1 A2 | 不读 `enterprise/` 代码就无法证实的"删除循环无 try/except"断言删除，记不适用 | §8.18（原断言所在条目） |
| 6 | Task 2 B2、B4、B5、B16 | agentops 端点可配置、默认 V1 主机；braintrust 的 project 只取自 key/team 配置（不取请求元数据，防外泄）；mlflow 以 OTLP preset 实现 **[设计方决定]**；sentry 不做运行时装包 | §8.19.2（agentops、braintrust、mlflow、sentry 行）；路线图 P8 联调项（agentops 主机） |
| 7 | Task 2 其余更正 | arize_phoenix 默认端点 `localhost:6006`；dynamoai 无 `+S`；noma_v2 无 `postM`；braintrust 仅成功事件；traceloop 逐 span 同步 | §8.19.2、§8.20.10 |
| 8 | Task 2 conduct | conduct 以原生驱动实现 MCP JSON-RPC over HTTP（pre/preM），钉 SDK 0.2.x；契约测试归 P8 | §8.20.10（conduct 行）、附录 A.3.2；路线图 P8 退出条目 |
| 9 | Task 3 N1 | ROI calculator 已于参考源提交 `eeb192d4a7`（对等基准 `a713ed6bab` 的祖先）退役：§8.23.15 改为不适用，删除其表与任务及 §8.23.26 的 `roi/*` 行 **[设计方决定]** | §8.23.15、§8.23.25、§8.23.26、§16.1 第 1 项、附录 A.2；路线图 P9 覆盖说明与 §8.23.15 行 |
| 10 | Task 3 N4 | console 内置 Aria 助手纳入 console 范围：纯前端；只读用量问答为核心；管理（变更）模式由新 FeatureId `console_admin_assistant` 门控，每次变更先确认卡；与 liteadmin Slack 桥（不移植）、`admin_mcp` 区分 **[设计方决定]** | §8.25.2 D、§8.17.4 表 B（liteadmin 两行）与表 C（`console_admin_assistant`）；路线图 P10 |
| 11 | Task 3 C20、N2、N3、N5、C9、C11 | 按发现的替换文本更正：`GET /` 生效者为 FastAPI Swagger UI，新 API 无路径兼容，记不适用；auto_router 会话语义更正；shadow eval 目标为 key、team、user 三类合计 1–100；benchmarks 须与三张旧 rollup 表对等 | 附录 A.2"多处定义的同一路由"、§8.24.7 |
| 12 | Task 4 | 表 B 四项归类：liteadmin 不移植、不设 FeatureId；`enterprise_custom_auth` 并入核心 `custom_auth_webhook`；internal_user/key_management 落到表 A 已有 id 与 limit `max_users`；tag 选 guardrail mode、`StandardLoggingPayloadSetup` 归核心，`EnterpriseCallbackControls` = `request_callback_override`。**有意差异**（用户决定：能力对等、不做兼容）：旧系统受控而新系统归核心的项单列 | §8.17.4 表 B 与"有意差异"段 |
| 13 | Task 4 | 定时 key 轮换属安全卫生，归核心，不新增 FeatureId **[设计方决定]** | §8.17.2（key 轮换行）、§8.17.4 有意差异、§8.11.3 |
| 14 | Task 5 | §10 回写：PG 列 = 同步提交数，语句数按 adr_007 的每事务上限另计；后台轮询 GET 有 1 次 Redis 往返（闸门），与 Resource GET 一致；outbox 目标 5,000 events/s；§11 工具列加 k6 与 xtask TTFB 探针 | §10、§11、§15（账户争用、outbox 行）；路线图 P2（G3 先测）、P8（G6 首测） |
| 15 | Task 6 | rmcp 版本 `=3.4.1` → `=3.8.0`；采用自定义 `GatewaySessionManager` 包装 `LocalSessionManager` + Redis `SessionStore`/`EventStore` + axum 所有权层，补 S7/S8 防线与"持久化失败则 `initialize` 失败" **[设计方决定]**（P7 测试通过前保持） | §8.10.3、§8.10.5、§15；路线图 P7 入口与退出条目 |
| 16 | Task 7 | ADR 状态由 Proposed 改为 Accepted（用户授权）；`samael =0.0.22` + `SamlVerifier` 包装 + 10 项防线 | §8.21.4、§15 |
| 17 | Task 8 | 豁免锚点收窄为附录 A 不适用行或编号设计条目（比 §13 更严）；§11 增加 `LITELLM_TEST_MODE=record` 与回放 fixture 布局；单个 provider 内按家族的豁免用设计条目；录制须在切换前 90 天内完成，与对等冻结日同排；折扣或非美元账户按 adr_010 处理 | §11、§13；路线图 P12 |
| 18 | Task 9 | 集成代理解决的标记：`smart_routing` → `auto_router`；`advanced_usage_reports`、`member_budgets`、`key_rotation_policy` 归核心；`console_admin_assistant` 的 `unlicensed_behavior = skip_with_alert`（退回只读问答）；状态图例保留"待核实"作为将来可用的状态值 | §8.17.4 表 C、§8.25.2（cost-optimization、usage、teams、api-keys 行）、附录 A 图例 |
| 19 | 终审修复 1 | §8.11 与 §8.25.2 门控列只用表 C 已定义的 FeatureId、§8.17.9 limit 或"—（核心）"：`key_rotation_policy`、`audit_log`、`sso`（平台 OIDC）、`org_management`、`resource_budgets`、`secret_managers`、`advanced_logging_settings`、`deleted_entity_view`、`byok`、`agent_managed_identity`、`managed_vector_stores` 归核心；`ui_branding` → `ui_customization`；`email_alerts`/`pagerduty_alerts` → `alert.*` 与 `email_branding`；`limits.users` → limit `max_users`；其余章节中的 `feature:*` 临时名同步换成表 C id 或核心；悬空的"以 §17 的逐处映射为准"改指 §8.17.4 表 A/C。没有发现需要新增到表 C 的门控能力 | §8.11（前言及 §8.11.1–§8.11.9）、§8.19.2、§8.19.5、§8.20.3、§8.20.11、§8.22.3、§8.25.2、附录 A.3.3、A.3.3.1 |
| 20 | 终审修复 2 | Aria 的推理调用使用 `POST /admin/v1/me/playground-keys` 的短期 key，不用会话 cookie（§8.1）；管理调用照常用 console 会话 | §8.25.2 D；路线图 P10 |
| 21 | 终审修复 3 | conduct 未知或无法解析的判定信封按 `unreachable_fallback`（默认 fail_closed）处理，绝不放行 | §8.20.10、附录 A.3.2；路线图 P8 契约测试 |
| 22 | 终审修复 4 | 本计划增加本节、更新对照表与审查结论、勾选已完成步骤 | 本计划 |
| 23 | 终审修复 5 | 设计不再引用未入库的发现文件，改引设计章节与提交 `99c26cb1b6` | §15（盘点盲区行） |
| 24 | 终审修复 6 | 两套 ADR 编号：正文 `ADR-0xx` = 设计 §14 编号，`adr_0xx` = 正式文件；§14 增加对应关系，路线图"ADR 归属"表增加"已写入的正式文件"列，各阶段覆盖行写作"设计 ADR-0xx" | §14、§8.10、§8.21.4、§10、§11、§13、§15、§16；路线图各阶段覆盖行与"ADR 归属" |
| 25 | 终审修复 7 | S8 以 GET/resume 流断言单一所有者（POST 可由任一实例服务）；`replay_events_after` 失败返回错误或显式错误事件，禁止静默的空 200 流；P7 后续测试增为 10 项 | §8.10.5；adr_008；路线图 P7 |
| 26 | 终审修复 8 | SAML 按 adr_009：重放缓存保留到 NotOnOrAfter + 允许偏差；SHA-1 无条件拒绝、拒绝表不可配置；重放缓存适用全部 SAML 流程 | §8.21.4；adr_009 第 3、7 项 |

流程裁定（不改变设计语义，仅留痕）：调研任务 1–4 与 ADR 任务 5、7、8 并行派发，子代理不提交、由控制方审查后提交；Task 6 单独编译；Task 2、3 的子代理写文件被 harness 拒绝，发现由控制方从输出保存；Task 6 本机无 Redis，原型改用进程内存储，真实 Redis 验证转为 adr_008 的 P7 测试；Task 9 Step 3 的 zero-python 运行退出码 0；集成代理曾运行一次空的 python3 heredoc（未执行代码，对仓库无影响）。

## 设计 ↔ 计划对照表

正向（设计条目 → 任务）：

| 设计条目 | P0-R 负责的内容 | 任务 |
|---|---|---|
| §17"附录 A 与正文中仍标为待核实或未核实的事实…" | §8.18.0 旧行为 | Task 1、Task 9 |
| 同上 | §8.19.2 callback 端点、`conduct` 底层 API | Task 2、Task 9 |
| 同上 | §8.23.22 合规规则、§8.23.21 UI 插件安全模型、附录 A.2 运行时注册路由与生效者 | Task 3、Task 9 |
| §15"盘点盲区" | 未登记 callback（A.3.1 待核实名单）、待核实平台功能（§8.23.25、§8.24、UI 索引） | Task 2、Task 3、Task 9 |
| §17"§8.17.4 表 B 四项归类" | FeatureId 归类 | Task 4、Task 9 |
| §17"PG 拓扑和性能门槛须在实现计划批准前冻结"、§10、§15（账户争用、3 次同步提交、outbox） | 硬件、拓扑、负载模型、门槛 | Task 5 |
| §15"rmcp 对 Redis 会话恢复的接口支持不足"、§8.10.5 | 原型与结论 | Task 6 |
| §15 SAML 风险、§8.21.4 | samael 评估 | Task 7 |
| §17"离线回放验收的覆盖范围、偏差阈值与对比字段"、§13 | 冻结 | Task 8 |
| 路线图 P0-R"费用上界能力矩阵" | 明确不在 R 轨（属于 P3/P5 入口） | —（不纳入，与路线图一致） |
| §8.18.3 D video 失败作业计费（执行期裁定 1） | `failed_job_billing` 决定；实现转 P4 | Task 1、Task 9 |
| §8.23.15 ROI calculator（执行期裁定 9，范围删除） | 改为不适用并删除 ROI 表、任务与 §8.23.26 `roi/*` 行 | Task 3、Task 9 |
| §8.25.2 D Aria 助手、§8.17.4 表 C `console_admin_assistant`（执行期裁定 10、18、20，范围新增） | 纳入 console 范围、门控与凭证规则；实现归 P10 | Task 3、Task 4、Task 9、终审修复 |
| §8.17.4 有意差异、§8.17.2 定时 key 轮换（执行期裁定 12、13） | 旧受控、新核心的能力单列 | Task 4、Task 9 |
| §8.11、§8.25.2 门控列（执行期裁定 19） | 门控 id 与表 A/C 一致 | 终审修复 |
| §8.20.10 conduct（执行期裁定 8、21） | 原生驱动；未知信封 fail_closed；P8 契约测试 | Task 2、Task 9、终审修复 |
| §8.10.3、§8.10.5（执行期裁定 15、25） | rmcp 版本、S7/S8 防线、持久化失败与回放失败规则 | Task 6、Task 9、终审修复 |
| §8.21.4（执行期裁定 16、26） | samael 选择与 10 项防线；重放缓存与 SHA-1 措辞与 adr_009 一致 | Task 7、Task 9、终审修复 |
| §10、§11、§13（执行期裁定 14、17） | adr_007、adr_010 结论回写 | Task 5、Task 8、Task 9 |
| §14 两套 ADR 编号（执行期裁定 24） | 设计编号与正式文件的对应 | 终审修复 |

反向（任务 → 设计条目）：

| 任务 | 设计依据 |
|---|---|
| Task 1 | §17、§8.18.0、§8.18.3、§8.18.x |
| Task 2 | §17、§8.19.2、§8.20、附录 A.3.1、§15 |
| Task 3 | §17、§8.23.15、§8.23.21、§8.23.22、§8.23.25、§8.24、§8.25.2、附录 A.2、附录 A.3.9–A.3.11、§16.1 第 1 项 |
| Task 4 | §17、§8.17.2、§8.17.4 表 B、表 C |
| Task 5 | §10、§13.1、§15、§17、§8.19.3 |
| Task 6 | §8.10.3、§8.10.5、§15 |
| Task 7 | §8.21.4、§15 |
| Task 8 | §11、§13、§17 |
| Task 9 | §17（回写要求）、附录 A 状态维护规则；执行期裁定 1–18 涉及的全部章节 |
| 终审修复（执行期新增） | P0-R 终审八项：§8.10.5、§8.11、§8.17.4、§8.19.2、§8.19.5、§8.20.3、§8.20.10、§8.20.11、§8.21.4、§8.22.3、§8.25.2、§14、§15、附录 A.3.2、A.3.3；adr_008、adr_009；路线图 P7、P8、P10 与"ADR 归属" |

## 审查结论

### writing-plans 自审

1. **设计覆盖**：路线图 R1–R6 与设计 §17 中"第一阶段"的五项要求均有任务；R1 按领域拆为三个可并行的调研任务，以独立发现文件避免并行写冲突。
2. **步骤扫描**：调研任务的产物结构（设计位置、原文、结论类别、证据、新系统落点）固定；冻结任务列出必须冻结的项目与"测量方法 + 判定公式"要求。
3. **一致性**：ADR 编号 007–010 连续（现有 001–006）；所有设计回写集中在 Task 9。
4. **Review Focus**：五项均落到 Task 9 Step 1–2 或各任务自检。
5. **篇幅**：只含产物结构与判定规则，无代码。

### 设计 ↔ 计划匹配性审查

**核对范围**：设计 §10、§13、§15、§17 全部条目，§8.10.5、§8.17.4 表 B、§8.18、§8.19.2、§8.20、§8.21.4、§8.23.21/22/25、§8.24、附录 A 中的"待核实/未核实"标记（集成前计 50 处），路线图 P0-R 表 R1–R6。

**发现的不匹配及处理**：

1. `[不匹配] §17"压测工具与脚本的具体选择"属于留给实现者的事项 ↔ Task 5 只冻结门槛 → 建议修复：Task 5 在负载模型中给出工具选型理由，但脚本实现放在 P2（首个可测阶段）。` 已处理（Task 5 Produces 第 3 项）。
2. `[不匹配] §10 要求"计划阶段测量"端到端开销 ↔ P0-R 没有可运行的网关 → 建议修复：P0-R 冻结测量方法、公式与初值（[设计方决定]），P2 首次实测后经 ADR 修订，不得放宽而不留记录。` 已处理（Task 5 Produces 末段）；需用户知悉门槛数值为初值。
3. `[不匹配] 设计中 §8.18 之外还有零散的待核实（如 §8.24 auto router、K8s 发现）↔ R1 原表只列举了部分 → 建议修复：Task 3 按"全部待核实标记"清单化，而非只做示例项。` 已处理（各任务 Step 1 以 grep 清单为准）。

**结论**：正向、反向两表无空行；无超范围任务；第 2 条需用户知悉。

### 执行后核对（P0-R 完成，含终审修复）

**核对范围**：上节的范围，加上"执行期裁定（回写）"表中的 26 条裁定、P0-R 终审的 8 项发现、adr_007–adr_010、路线图 P2/P4/P6/P7/P8/P9/P10/P12 的转入项。

**结果**：

1. 设计中"待核实/未核实"由集成开始时的 48 处（计划编写时计 50 处）降为 2 处，均为附录 A 状态值图例行；附录 A 状态列无剩余"待核实"（Review Focus 5）。
2. 执行期范围变化两项，均已回写设计与路线图并补入对照表：删除 ROI calculator（§8.23.15，参考源已退役）；新增 console Aria 助手（§8.25.2 D，P10）。
3. 终审结论"With fixes"，8 项在一个文档修复波次中全部处理（执行期裁定 19–26）。门控列没有发现需要新增到表 C 的门控能力：旧 UI 中 `premiumUser` 的判断要么对应表 A/C 已有 id，要么在服务端无判定（如已删除实体页只有预告横幅、caching 页未使用该属性、`region_outage_alerts` 只有前端开关），按核心处理。
4. 正向、反向两表在补入后均无空行；每条执行期裁定都能在正向表或反向表中找到对应任务。
5. 遗留：§8.10.5 方案在 P7 后续测试（adr_008，10 项）通过前保持 [设计方决定]；性能门槛为初值，P2 首次实测后只能经 ADR 修订（上节第 2 条）。
