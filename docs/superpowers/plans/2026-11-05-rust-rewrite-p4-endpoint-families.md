# P4 端点族：Responses、Realtime、异步作业、托管资源、Passthrough Implementation Plan

> **收尾勾选（2026-12-05，docs-closeout）**：按审计 `audit-final-2026-12-05.md` §F 判为 DONE 的任务，其步骤复选框已全部勾选；PARTIAL、NOT DONE、WAIVED、BLOCKED 的任务保持未勾选。勾选只表示代码与本机用例已交付，live 验收欠账不由勾选表示，见 `docs/superpowers/live-acceptance-register.md`。

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 把 P3 只落地了 Call 形态的管道扩展为设计 §8.18.1 的四种形态：Responses 有状态语义（网关自存、续接、归属校验、background、WebSocket）、Realtime 回合计费与会话、batch/fine-tune/video/eval run/assistants run 异步作业、托管资源 1:N 绑定与补偿、附属子调用框架、Passthrough（HTTP 与 WebSocket），并交付对应的 A.2 能力域。

**Architecture:** 纯规则进 domain（Responses 可见性与续接资格、实时回合上界与结算表、轮询退避与时限、passthrough 路由优先级），存储端口进 `ports`，PG 实现进 `infra-postgres`。Call 形态沿用 P3 的 `CallPipeline<E: CallEndpoint>`，只给 `CallEndpoint` 加两个带默认实现的钩子（`prepare`、`settle_effects`）承载 Responses 状态；Session、Resource、AsyncJob 是三个新的 app 模块，复用 `PipelineServices` 与 `AdmissionService`（账本编排唯一入口，P3 D4），不复制认证、准入、计费、路由、插件逻辑。准入事务经 `AdmitEffect` 锁父 Responses（`FOR SHARE`，删除并发的先后边界）、插入 queued 行、预留 enqueued 额度，结算事务经 `SettleEffect` 在同一事务保存 Responses、登记作业终态、激活派生资源与释放额度，`accept_async` 完成 dispatched 到 async_pending 并插入 `async_jobs`，Session 的回合边界由 `settle_and_arm` 在一个事务内完成。核对代码，P3 只落地了 Call 形态：`CallEndpoint` 是无 `&self` 的关联函数风格，`CallPipeline<E, A: ApiAuthentication>`，`PipelineServices<A>` 只服务 Call 形态，Session、Resource、AsyncJob 的 trait 与服务、`ResponsesEndpoint`、`/v1/responses` 路由都不存在（P0 的四个状态机在 domain），本计划全部新建。

**Tech Stack:** P3 依赖不变（Rust 1.98.0 edition 2024、tokio、axum 0.8、sqlx 0.8.6、redis 1.8、reqwest 0.12、rust_decimal、jiff）。新增依赖由第一个使用它的任务加入：`multer`（Task 13，multipart 流式）、`axum` 的 `ws` 特性与 `tokio-tungstenite`（Task 10，上游 WebSocket）、`serde_json_path` 或等价 JSONPath 库（Task 25，设计 §8.18.9 的用量解析器，选型延后到使用它的 Task 25 Step 3，依据写入该提交正文）。测试仍由 `tests/test_suite` 唯一入口运行，SDK 契约沿用 P3 Task 29 的 Node 项目。

**Spec:** `docs/superpowers/specs/2026-10-31-rust-rewrite-design.md`（P4 覆盖：§4.2 中 Session、AsyncJob、Resource 形态差异、§4.3、§7.5.4、§8.15、§8.18.0–§8.18.9、§8.23.11、§6.5 新增错误映射、§9 本阶段表、§10 Responses/Session/AsyncJob/Resource 事务次数表、§11 对应行、§12 inference/passthrough 行、附录 A.2-g01（moderations、rerank）、g02、g04、g05、g06、g07（vector stores）、g08、g10、g11、A.3.3 的 Responses/托管资源/batch 限流 hook 行与 A.3.3.1 的 D-BT1、D-BT2、A.4.1 的 `/utils/*`、设计 ADR-011/022/033/034）。路线图 P4 节（含 P0-R 转来的 `failed_job_billing`，以及入口修订：**P3 核心退出（Part A 全部通过）即可启动 P4 实现，依赖真实录制的 P4 验收另需 P3 退出，归 live 欠账**）。与 P6 的接口点见"与 P6 的接口点"一节。

## Global Constraints

- 工具链 `1.98.0`、edition 2024；**一切 cargo 命令带 `--profile release-fast`，并以 `lockf -k /Users/aidenpan/RustroverProjects/litellm/.worktrees/.cargo-compile.lock` 为前缀**（各轨共享一把锁，同一时刻只有一个编译）。
- **唯一测试入口** `cargo test --profile release-fast --test test_suite`（package `litellm-test-suite`）；测试只在 `tests/test_suite/`；生产代码无 `#[cfg(test)]`；临时目录在 `dist/test_suite/<用例名>/`。
- **不用模拟数据（沿用 P3 D2 与 E-LIVE-1）**：PG、Redis 一律真实服务，Responses 存储、账本、托管资源、作业表不写内存版 repo（§11）。上游行为只来自真实录制或 live。唯一的窄例外沿用用户已不反对的 test-suite 内类型化桩（`StubResponses`、`StubRealtime`、`StubJobs` 等，用例给定 usage 数字，只验证结算算术与控制流，不验证 provider 线格式），桩只放 `tests/test_suite/`，由 Task 4 的新 provider 端口 trait 实现。上游故障只经网络层（`FaultProxy`、已关闭端口）注入。依赖真实字节的验收（线格式、流式聚合、provider 计费条款）一律写成 live 用例并按 E-LIVE-1 在环境缺失时 skip 且 `skip_log`，对应验收行保持"实现中"。
- 每个库 crate 根 `#![deny(warnings)]`、`#![forbid(unsafe_code)]`；`cargo clippy --profile release-fast --workspace --all-targets -- -D warnings`；生产代码禁止 `unwrap/expect/panic!/todo!/unreachable!`、禁止 `let _ = fallible()`、禁止索引切片；无 dead code，自己的改动产生的孤儿同步清理；SSOT：同一能力一个实现，不留 `_v2`、不并存两个 `settle`。
- **分层**（§5.2，`xtask deps` 强制）：`api-http` 只依赖 util/protocol/domain/app，`app` 不依赖任何 infra，`infra-providers-*` 只依赖 `infra-providers-core` 与公共 infra，族 crate 互不依赖。provider 端口方法返回 `BoxFuture`（P3 D42）。新建 crate 同步更新根 `Cargo.toml` members 与 `xtask deps` 分类表。
- **SQL/DDL**：只用 `sqlx::query!`/`query_as!`/`query_scalar!`，禁止动态 SQL 与 `SELECT *`；`scripts/schema.sql` 唯一，无迁移，顺序"改 `schema.sql`、`xtask db-reset dev`、改 Rust、`xtask sqlx-prepare`"，DDL 单独先提交 `chore(db): <subject>`。timestamptz 与金额沿用 P2 约定（`ts_to_micros`/`ts_from_micros`、`Decimal`）。
- **共享 PG/Redis 安全**：只用名称匹配 `^litellm_rust_[0-9a-f]{8}_(dev|tpl|t_[0-9a-z]{26})$` 的库，Redis 键在 `lgwtest:<wstag>:` 下，禁止 `FLUSH*`、`KEYS`、`CONFIG SET`、`CLIENT PAUSE`、`DEBUG`、`SHUTDOWN`。
- **Secret 纪律**：`provider_resource_id`、`provider_job_ref`、passthrough 注入头、realtime `client_secrets` 返回值、team DEK 只以 `SecretValue` 或 `Zeroizing` 持有，绝不进入日志、span、错误文本、`Debug`、指标标签、缓存键、录制文件。
- 不得执行 Python，不得阅读或移植参考仓库 `enterprise/` 与 `litellm/proxy/enterprise/`（§2.4，managed_files 钩子的旧行为不作设计输入）。
- **编译纪律（CP，沿用 P3）**：迭代期只用 `lockf -k … cargo check --profile release-fast -p <crate>`，红灯以 `cargo check --profile release-fast -p litellm-test-suite --tests` 的编译失败确认，不跑测试。任务完成时依次 `cargo fmt --all -- --check`、clippy、（含 `query!` 的任务）`xtask sqlx-prepare --check`、`xtask zero-python`、`xtask deps`（单独运行并检查退出码）、（需要 `ServerProcess` 的任务）`cargo build --profile release-fast -p litellm-server`，最后**一次**过滤测试 `cargo test --profile release-fast --test test_suite <filter>`。运行测试前 `sysctl -n vm.loadavg` 1 分钟负载须小于 30。报错一次读完、统一修复后只重跑一次。
- **提交**：`<type>(<scope>): <subject>` 加空行加正文加空行加 `Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>`，subject 小写开头，只在本地提交，不 push。

**编译次数预算**：Task 1 一次 `db-reset` 加 `sqlx-prepare`，Task 2、3、4、4b 各 1 次 CP 测试运行，Task 5–27（含 21b–21e）每个代码任务 1 次 CP 测试运行，含 `query!` 的任务（1、5、6、7、9、10、12、13、14、16、17、19、24）各加 1 次 `sqlx-prepare`，需要 `ServerProcess` 的任务（11、27、28）各加 1 次 `cargo build -p litellm-server`，Task 29 全量 clippy 1 加 build 1 加 test 1 加 llvm-cov 1。超出时在该任务提交正文写明原因。

## Review Focus

设计隐含、主路径测试不会自然覆盖、最可能伤到使用者的五类情况，已作为测试加入所属任务：

1. **Response id 的归属与存在性泄漏**：同 team 的另一位普通成员、另一个 team 的 key、已删除、已过期、`store=false`、旧系统 id、生成中的资源，对 GET、DELETE、`previous_response_id`、`input_items`、`cancel` 一律得到同一个 404（生成中且授权通过时才返回"未完成"错误），响应体与耗时形态不区分原因。key 轮换后 ServiceAccount 仍可续接，team_admin 可读本 team 全部。→ Task 5 `visibility_matrix_is_uniform_404`、Task 7 `continuation_requires_same_team_and_owner`、Task 8 `get_delete_input_items_share_one_visibility_rule`、`service_account_continues_after_key_rotation`。
2. **脱离请求生命周期的任务必须自己结算且不悬挂预占**：background 执行者、作业轮询者、托管资源补偿、实时会话持有者在客户端断开、实例崩溃、SIGTERM 时，operation 只走设计规定的迁移（`PartialEvidence`、uncertain、`async_job_timeout`），预占不被提前释放，旧持有者迟到写入被 generation 围栏拒绝。→ Task 9 `executor_loss_marks_uncertain_and_failed`、`cancel_terminates_upstream_and_settles_partial`、`shutdown_grace_cancels_and_settles`，Task 10 `client_disconnect_mid_turn_settles_partial_and_cancels_upstream`，Task 16 `stale_poll_generation_write_is_rejected`、`cancel_keeps_reservation_until_finalize`。
3. **Realtime 每个回合在上游可能计费之前已有已提交意图**：server VAD 自动回复、第 N+1 回合硬预算耗尽、回合进行中 `kill -9`。期望先关上游再向客户端发 `insufficient_quota`，崩溃时已武装窗口转 uncertain，没有无意图的计费回合。→ Task 10 `next_turn_is_admitted_before_settle_commits`、`budget_exhaustion_closes_upstream_before_client_error`、`crash_leaves_armed_window_uncertain`。
4. **托管资源的跨租户引用与 1:N 部分失败**：请求里引用他人或他 team 的网关 id、伪造 id、`creating`/`deleting` 期间被引用、3 个 deployment 中 1 个上传失败或 1 个删除返回 5xx。期望 404 或 409 `resource_not_ready`，补偿删除已建绑定，超限转 `orphaned` 并告警，推理只路由到有 `active` 绑定的 deployment。→ Task 12 `foreign_resource_reference_is_404`、`partial_upload_below_min_bindings_compensates`、`router_only_selects_deployments_with_active_binding`。
5. **Passthrough 的出站与限额**：目标指向内网、元数据地址、重定向到内网，客户端认证头或 `x-forwarded-*` 被带到上游，请求体超限，`auth=none` 的端点被滥用。期望失败关闭、头白名单、413、按来源 IP 限流。→ Task 24 `target_to_private_range_is_refused`、`client_auth_headers_never_reach_upstream`、`oversized_body_is_413`、`auth_none_is_platform_admin_only_and_ip_limited`。

### 评审缺陷类别清单（P3 评审反复出现，每个任务评审必查）

| 类别 | 本阶段要查的位置 |
|---|---|
| 结算在脱离请求生命周期的任务内完成，且走唯一的 settle-or-abandon 出口 | Task 9、10、16、17、18、12（补偿）、14（storage_meter） |
| 客户端断开不悬挂预占、不留在途许可 | Task 7（流式存储）、10、11、13（上传中断）、24 |
| 未认证面的读超时与大小限 | Task 11（WebSocket 握手先认证后 accept，握手头与首帧限长）、13（multipart 字段 64 KiB、总读超时）、24（`auth=none`） |
| 错误表达统一走 `AppError` 与 api-http 映射，不另造错误体 | 全部 api 任务，新增错误 `ResourceNotReady`、`JobNotCancellable`、`BackgroundRequiresStore`、`SessionLimitReached`、`UnsupportedMediaType`、`PreviousResponseNotCompleted` 已在 `domain::error`，Task 8 补映射 |
| 指标标签基数 | Task 27（新标签只用 `endpoint_family`、`shape`、`state` 封闭集合，资源 id、response id、deployment 之外的自由文本不入标签）。**[用户裁定 2026-12-04：`endpoint_family` 加在 `litellm_requests_total`、`litellm_request_failures_total`、`litellm_request_duration_seconds` 上，`shape` 加在 `litellm_ratelimit_rejections_total` 上，都是封闭集合，未知折为 `other`，见设计 §8.18.9 指标节]**；`state` 已有生产者（`litellm_billing_operations`、`litellm_sandbox_instances`），设计 §8.18.9 末尾已记 |
| 秘密不入日志、span、`Debug` | Global Constraints 的 Secret 纪律，Task 12、16、24 各有一条"Debug 与日志不含密文字段"用例 |
| 迟到写入围栏与幂等 | Task 9（lease generation）、16（`poll_generation`）、12（绑定 generation） |
| 每条安全或计费断言有"改坏版本必须被杀"的对照 | 各任务 Step 1 用括号标出被杀的改坏版本 |

---

## 文件结构

```
/
├── scripts/schema.sql*                         # Task 1（responses、response_items、response_events、provider_conversations、managed_resources、managed_resource_bindings、async_jobs、batch_input_bounds、passthrough_endpoints、teams.store_policy）
├── config/litellm.example.toml*                # Task 27（[responses] [realtime] [resources] [jobs] [passthrough] [uploads]）
├── crates/
│   ├── protocol/src/{images.rs, audio.rs, moderations.rs, rerank.rs, ocr.rs, gemini_native.rs*(generate_content.rs, interactions.rs 扩展), utils.rs}   # Task 2
│   ├── protocol/src/{files.rs, batches.rs, fine_tuning.rs, vector_stores.rs, assistants.rs, containers.rs, evals.rs, video.rs, skills.rs, realtime.rs, responses.rs*}   # Task 3
│   ├── domain/src/
│   │   ├── responses/{mod.rs, visibility.rs, store_policy.rs, background.rs}      # Task 5、7、9
│   │   ├── session/{turn_bound.rs, settle.rs, limits.rs}                          # Task 10
│   │   ├── managed/{ownership.rs, placement.rs, binding.rs}                       # Task 12（避开已有的 `domain/src/resource.rs`）
│   │   ├── jobs/{backoff.rs, deadline.rs, bounds.rs, billing.rs}                  # Task 16、17、19
│   │   ├── passthrough/{route.rs, headers.rs, acl.rs, usage.rs}                   # Task 24、25
│   │   └── router/policy.rs*                                                      # Task 4b（DeploymentParams 的 P4 字段）
│   ├── ports/src/{responses.rs, resources.rs, async_jobs.rs, upload.rs, audit.rs, session.rs, passthrough.rs, provider.rs*, billing.rs*, lib.rs*}   # Task 4、5、6、10、11、12、13、16、24（`jobs.rs` 已被 P2 的 leader 任务占用，作业端口叫 `async_jobs.rs`）
│   ├── app/src/
│   │   ├── responses/{mod.rs, expand.rs, background.rs, read.rs, cleanup.rs}      # Task 7、8、9
│   │   ├── session/{mod.rs, engine.rs, realtime.rs, ws_responses.rs}              # Task 10、11
│   │   ├── resources/{mod.rs, service.rs, rewrite.rs, reconcile.rs, files.rs, vector_stores.rs, misc.rs, storage_meter.rs}  # Task 12–15
│   │   ├── billing/recovery_background.rs、billing/recovery.rs*                  # Task 9（ExpiredOpHook、BackgroundRecovery、CancelSweeper）
│   │   ├── uploads.rs                                                             # Task 13（UploadParser 注入点）
│   │   ├── jobs/{async_jobs.rs, poll.rs, batches.rs, executed_batch.rs, fine_tuning.rs, video.rs, runs.rs}  # Task 16–20（jobs/mod.rs* 已存在）
│   │   ├── inference/{images.rs, audio.rs, moderations.rs, rerank.rs, ocr.rs, gemini_native.rs, interactions.rs, utils.rs, attached.rs, responses.rs}  # Task 7、21–23
│   │   ├── inference/{mod.rs*, services.rs*, pipeline.rs*, settle.rs*}            # 共享文件
│   │   ├── router/{mod.rs*, candidates.rs*}                                       # Task 12（资源绑定过滤 ④）
│   │   ├── bridge/audio_speech.rs                                                 # Task 21（§7.5.4）
│   │   ├── passthrough/{mod.rs, routes.rs, config.rs, usage.rs, ws.rs}            # Task 24–26
│   │   └── admission/mod.rs*                                                      # Task 6（settle 增加 effects）、17（D-BT1/D-BT2）
│   ├── infra-postgres/src/{responses.rs, resources.rs, async_jobs.rs, audit.rs, passthrough.rs, billing/{admit.rs*, settle.rs*, async_jobs.rs}}   # Task 5、6、10、11、12、16、24（`jobs.rs` 已存在，不动）
│   ├── infra-redis/src/background_wake.rs                                         # Task 9（lgw:bg:{response_id}）
│   ├── infra-http/src/{multipart.rs, ws.rs}                                       # Task 13（实现 ports::upload）、10
│   ├── infra-providers-openai/src/{realtime.rs, files.rs, batches.rs, fine_tuning.rs, vector_stores.rs, images.rs, audio.rs, moderations.rs, video.rs, assistants.rs, containers.rs, evals.rs}   # Task 21b–21e（lib.rs 现只有 3 行，全部新建；responses.rs 归 P3 Task 34）
│   ├── infra-providers-compat/src/adapter.rs*                                    # Task 7（Responses 适配器 store=false）
│   ├── infra-providers-google/src/{native.rs, live.rs}                            # Task 21e
│   ├── infra-providers-anthropic/src/skills.rs                                    # Task 21e
│   ├── api-http/src/{responses.rs, realtime.rs, resources.rs, jobs.rs, passthrough.rs, inference.rs*, error.rs*}   # Task 8、11、13–20、24
│   └── server/src/{startup.rs*, config.rs*, providers.rs*, p4_wiring.rs}          # Task 27
├── xtask/bench/g3_hot_account.js*                                                 # Task 28（完整混合负载场景）
└── tests/test_suite/
    ├── src/{stubs.rs}                                                             # Task 4（类型化桩，E-LIVE-1 窄例外）
    ├── sdk/cases/{responses.mjs, files_batches.mjs, realtime.mjs}                 # Task 28
    └── suite/{protocol/, domain/{responses,session,resources,jobs,passthrough}/, app/{responses,session,resources,jobs,passthrough,inference}/, infra_postgres/{responses,resources,jobs}.rs, api_http/, server/p4_wiring.rs, e2e/p4_*.rs}
```

（`*` = 修改已有文件。）

**共享文件与并行性**见"并行性说明"一节。

---

## Part A 前置：DDL、协议、端口

### Task 1: P4 DDL（§9，§8.15、§8.18.4.1、§8.18.6.1、§8.18.7.1、§8.18.6.4、§8.18.9）

**Files:**
- Modify: `scripts/schema.sql`
- Modify: `.sqlx/`（`xtask sqlx-prepare` 生成）
- Test: `tests/test_suite/suite/infra_postgres/p4_schema.rs`（登记于 `suite/infra_postgres/mod.rs`）

**Interfaces:**
- Consumes: P2/P3 已有表。已核对的事实：`billing_operations` 已含 `response_saved boolean`、`async_job_id uuid`、`session_id text`，`resource_id uuid NOT NULL`；`spend_events.status` 的 CHECK 只有 `('settled','resolved')`，`operation_id` 为 `NOT NULL`；`api_keys` 已有 `owner_service_account_id` 与 `allowed_routes text[]`（P6 D44，key_route_acl），没有 passthrough 路由列；`domain::limits::ScopeKind` 与 `budget_accounts.scope_kind` 的 CHECK 都**没有** `enqueued_tokens`，crates 与 scripts 中 `enqueued` 零命中，即路线图与设计 A.3.3.1 所写"P2 交付 `enqueued_tokens` 作用域"与代码不符，由 Task 17 补建。
- Produces（列名与设计 §8.15、§8.18 逐字一致，后续任务的 `query!` 以它们为准）：
  - `responses(id text PK, team_id, owner_user_id, owner_service_account_id, key_id, model_group_id, origin_deployment_id, previous_response_id, depth int, protocol text CHECK IN ('responses','interactions'), background bool, status text CHECK IN ('queued','in_progress','completed','failed','incomplete','cancelled'), cancel_requested_at, input_snapshot jsonb(item hash 有序列表), output_items jsonb(同), response_envelope bytea(team DEK 加密), usage jsonb, created_at, expires_at, deleted_at, version)`，不分区，`expires_at` 索引。`owner_service_account_id` 在创建时从 `api_keys.owner_service_account_id` 复制，key 轮换沿谱系保持同一 owner，ServiceAccount 续接由此判定，不经 `billing_operations`。已删除与已过期不是 `status` 取值，由 `deleted_at`、`expires_at` 表达。
  - `response_items(team_id, content_hash bytea, body_enc bytea, created_at, PRIMARY KEY (team_id, content_hash))`。
  - `response_events(response_id, seq bigint, event_type, payload_enc bytea, created_at, PRIMARY KEY (response_id, seq))`。
  - `provider_conversations(conversation_id, team_id, owner_user_id, owner_service_account_id, credential_id, created_at)`。
  - `managed_resources`（列见 §8.18.7.1，`id text PK` 形如 `<kind前缀>-lgw_<ULID>`，另加 `internal_id uuid NOT NULL UNIQUE`：账本的 `billing_operations.resource_id uuid` 与资源预算维度用它，对外只暴露 text id；`state CHECK IN ('creating','active','deleting','deleted','orphaned')`，`min_bindings int` 加 `min_bindings_any bool`，`version`）与 `managed_resource_bindings(resource_id, deployment_id, provider_resource_id_enc bytea, state CHECK IN ('creating','active','deleting','deleted','failed'), attempts int, last_error text, updated_at, PRIMARY KEY (resource_id, deployment_id))`。
  - `async_jobs`（列见 §8.18.6.1，`job_id text PK` 同时是 `managed_resources.id`，另加 `internal_id uuid NOT NULL UNIQUE` 作为 `billing_operations.async_job_id` 的逻辑引用（不建外键，同 `parent_operation_id` 的先例），`operation_id uuid UNIQUE`，`state` 取 `AsyncJobState::name()` 的 8 个值，`poll_generation bigint`，`next_poll_at` 索引）。
  - `billing_operations.response_id text`（可空）加部分索引 `WHERE response_id IS NOT NULL`：background 的租约恢复钩子据此找到对应的 `responses` 行（Task 9）。
  - `enqueued_token_reservations(operation_id uuid PK, scope_kind text CHECK IN ('key','team'), scope_id text, tokens bigint CHECK (tokens >= 0), created_at, released_at)`：batch 的数量额度预留，不并入金额预算账户（Task 17）。
  - `batch_input_bounds(file_id, endpoint, model_group_id, line_count, input_token_bound, output_token_bound, image_units_bound, computed_with, PRIMARY KEY (file_id, endpoint, model_group_id))`。
  - `passthrough_endpoints`（列见 §8.18.9：`path, target, inject_credential_id, auth text CHECK IN ('required','none'), cost_per_request, max_cost_per_request, usage_parser jsonb, body_limit_bytes, allow_streaming, methods text[], include_subpath bool, allowed_headers text[], org_id NULL 表示全局`）。
  - `api_keys.allowed_passthrough_routes text[]`、`api_keys.denied_passthrough_routes text[]`（`passthrough_route_acl`，Task 24）。
  - `teams.store_policy jsonb`（形态见开放决策 OD-4，NULL 等于 `honor` 加 30 天）。
  - `spend_events.status` 不改：被拒的 WebSocket 帧不是账本事件，写 audit（OD-10，Task 11）。

- [x] **Step 1: 写失败测试** `p4_schema.rs`：`p4_tables_exist_with_design_columns`（`information_schema.columns` 逐表断言列名与可空性，含 `billing_operations.response_id`、`api_keys.allowed_passthrough_routes`、`passthrough_endpoints.allowed_headers`）、`responses_status_check_rejects_deleted`（插入 status = 'deleted' 被 CHECK 拒绝）、`response_items_dedup_key_is_team_scoped`、`async_jobs_operation_id_is_unique`、`managed_resource_and_job_internal_ids_are_unique_uuids`、`billing_operations_response_id_is_indexed`、`enqueued_reservations_reject_negative_tokens`、`schema_meta_hash_changes_with_p4_ddl`（沿用 P3 同名用例的写法）。
- [x] **Step 2: 运行确认失败**：`cargo test --profile release-fast --test test_suite p4_schema`，期望 FAIL（表不存在）。
- [x] **Step 3: 修改 `scripts/schema.sql`** 加入上述表、列与索引，`xtask db-reset dev` 后 `xtask sqlx-prepare`，`schema_meta` hash 随 DDL 更新。
- [x] **Step 4: 运行确认通过**：同 Step 2 命令，期望 PASS，随后 `xtask sqlx-prepare --check` 通过。
- [x] **Step 5: 提交** `chore(db): add p4 responses, resource, job and passthrough tables`（只含 `schema.sql`、`.sqlx/`、测试）。

### Task 2: 协议类型一：Call 形态的媒体与原生族（§8.18.3 A 表，A.2-g04、g05、g10、g01 的 moderations/rerank）

**Files:**
- Create: `crates/protocol/src/{images.rs, audio.rs, moderations.rs, rerank.rs, ocr.rs, utils.rs}`
- Modify: `crates/protocol/src/{lib.rs, generate_content.rs, interactions.rs}`
- Test: `tests/test_suite/suite/protocol/p4_call_families.rs`

**Interfaces:**
- Consumes: P3 `litellm-protocol` 约定（未知字段进 `extra`、大字段 `Box<RawValue>`、SSE 编码只有 util 一处）。
- Produces：设计 §8.18.3 A 表"协议类型 / 路由"列给出的类型，每个模块导出 `Request`、`Response`，有流的族另导出 `Chunk`：`images::{GenerateRequest, EditRequest, VariationRequest, Response, PartialImageEvent}`、`audio::{TranscriptionRequest, TranslationRequest, SpeechRequest, TranscriptionResponse, TranscriptEvent}`、`moderations::{Request, Response}`、`rerank::{Request, Response}`（`meta.billed_units.search_units`）、`ocr::{Request, Response}`（`usage_info.pages_processed`）、`generate_content::{Request, Response, Chunk}` 与 `CountTokensRequest/Response` 补全、`interactions::{CreateRequest, Interaction, StreamEvent}`（含 `background`）、`utils::{TokenCounterRequest/Response, TransformRequest, SupportedParams, ModelInfo}`。multipart 族的 `EditRequest`、`VariationRequest`、`TranscriptionRequest` 只含文本字段，文件 part 由 Task 13 的流式层单独承载。

- [x] **Step 1: 写失败测试**：`images_generate_request_keeps_unknown_fields_in_extra`、`images_size_auto_and_quality_default_parse`、`audio_speech_stream_format_sse_parses`、`rerank_billed_units_search_units_round_trips`、`ocr_usage_pages_processed_round_trips`、`interactions_background_flag_round_trips`、`generate_content_candidates_parts_round_trip`、`unknown_response_fields_survive_a_round_trip`（改坏版本：丢弃 `extra` 必须失败）。测试输入取自官方 API 参考页的示例载荷，文件头注释写明来源 URL 与核对日期（P3 E-T4-1 先例：线格式以官方文档为准，不自造）。
- [x] **Step 2: CP 红灯**：`cargo check --profile release-fast -p litellm-test-suite --tests` 因符号不存在而失败。
- [x] **Step 3: 实现上述类型**，`lib.rs` 加法式导出。线格式字段与官方文档逐字一致，缺失与 null 的区分沿用 `Nullable`。
- [x] **Step 4: 过滤测试**：`cargo test --profile release-fast --test test_suite protocol::p4_call_families`，期望 PASS。
- [x] **Step 5: 提交** `feat(protocol): add p4 call-shape endpoint family types`。

### Task 3: 协议类型二：有状态、资源、作业与实时族（§8.18.3 B/C/D 表、§8.18.4）

**Files:**
- Create: `crates/protocol/src/{files.rs, batches.rs, fine_tuning.rs, vector_stores.rs, assistants.rs, containers.rs, evals.rs, video.rs, skills.rs, realtime.rs}`
- Modify: `crates/protocol/src/{lib.rs, responses.rs}`
- Test: `tests/test_suite/suite/protocol/p4_stateful_families.rs`

**Interfaces:**
- Consumes: P3 `responses::{Request, Response, StreamEvent, Item}`。
- Produces：`responses::{Status（含 queued、in_progress、cancelled，§8.18.4.5）, CompactRequest, CompactResponse, InputItemsPage, InputTokensRequest/Response, ResponseError, IncompleteDetails}` 与 `Request` 上的 `background: Option<bool>`、`store: Option<bool>`、`previous_response_id`、`conversation`；`realtime::{ClientEvent, ServerEvent, SessionUpdate, ResponseDone { usage }, TranscriptionCompleted { usage }, Usage}`（事件分类只读 `type` 字段，未知事件原样保留）；其余模块导出各自资源对象（`File`、`Batch`、`FineTuningJob`、`VectorStore`、`VectorStoreFile`、`Assistant`、`Thread`、`Message`、`Run`、`Container`、`ContainerFile`、`Eval`、`EvalRun`、`Video`、`Skill`）及 create/update/list 请求，资源 `id` 字段统一为 `String`（网关 id 与 provider id 同型），状态字段保留 provider 原字面量不改写（§8.18.3 evals 行：`canceled` 与 `cancelled` 均识别）。

- [x] **Step 1: 写失败测试**：`responses_status_serializes_queued_and_cancelled`、`responses_request_background_and_store_round_trip`、`realtime_response_done_usage_text_audio_cached_parse`、`realtime_unknown_event_kept_verbatim`、`eval_run_status_canceled_and_cancelled_both_recognised`、`batch_object_keeps_provider_status_literal`、`resource_ids_are_plain_strings`（改坏版本：把状态枚举封闭、遇未知值报错必须失败）。输入来源规则同 Task 2。
- [x] **Step 2: CP 红灯**（同 Task 2）。
- [x] **Step 3: 实现类型**，`lib.rs` 加法式导出。
- [x] **Step 4: 过滤测试**：`cargo test --profile release-fast --test test_suite protocol::p4_stateful_families`，期望 PASS。
- [x] **Step 5: 提交** `feat(protocol): add p4 stateful, resource, job and realtime types`。

### Task 4: 新 provider 端口、能力声明与类型化桩（§8.18.1 末段、§7.2，P3 D42）

**Files:**
- Modify: `crates/ports/src/provider.rs`、`crates/ports/src/lib.rs`
- Create: `crates/ports/src/session.rs`（`RealtimeProvider` 与会话流类型）、`tests/test_suite/src/stubs.rs`
- Test: `tests/test_suite/suite/app/p4_ports.rs`

**Interfaces:**
- Consumes: P3 `ChatProvider` 一族、`Call<'a, R>`、`ProviderPorts`、`ProviderRegistry::new`（`MixedPorts` 校验）、`Capabilities`。
- Produces：端口 trait 与 §8.18.1 列表逐一对应，返回 `BoxFuture`：`ImagesProvider::{generate, edit, variation}`、`AudioProvider::{transcribe, speech}`、`ModerationsProvider`、`RerankProvider`、`OcrProvider`、`VideoProvider`、`FilesProvider`、`BatchesProvider`、`FineTuningProvider`、`AssistantsProvider`、`ContainersProvider`、`EvalsProvider`、`VectorStoresProvider`、`SkillsProvider`、`InteractionsProvider`、`GeminiGenerateProvider`、`CompactProvider`。资源与作业类端口的方法签名对应 §8.18.1：`create_on/get_on/update_on/delete_on`（Resource）、`submit/poll/cancel/finalize`（AsyncJob），入参是 `DeploymentView`、`ResolvedCredentials`、`ProviderResourceRef`，返回 `UpstreamError` 或类型化结果。`RealtimeProvider::connect(&self, d: &DeploymentView<'_>, c: &ResolvedCredentials, open: SessionOpen) -> BoxFuture<'_, Result<UpstreamSession, UpstreamError>>`，`UpstreamSession` 持有 `Sink<ClientFrameBytes>` 与 `Stream<UpstreamEvent>` 与 `close()`。`ProviderPorts` 为每个端口加 `Option<Arc<dyn …>>` 字段，`port_ids` 同步纳入 `MixedPorts` 校验。`Capabilities` 不加 `webrtc`、`max_call_seconds`、compact 与 conversation 声明：设计要求这些由 deployment 显式开启，已放入 Task 4b 的 `DeploymentParams`。

- [x] **Step 1: 写失败测试**：`registry_rejects_mixed_ports_for_new_families`（把 openai 的 `files` 与 anthropic 的 `batches` 放同一条目，期望 `RegistryError::MixedPorts`，改坏版本：新端口不进 `port_ids` 必须失败）、`provider_without_port_is_filtered_by_capability`、`stub_ports_implement_every_new_trait`（桩在 `tests/test_suite/src/stubs.rs`，用例给定返回值，类型化，不含 provider 线格式断言）。
- [x] **Step 2: CP 红灯。**
- [x] **Step 3: 实现**端口 trait、`ProviderPorts` 字段与 `port_ids`，桩实现放 test-suite（`StubResponses`、`StubRealtime`、`StubFiles`、`StubJobs`），不进生产代码。
- [x] **Step 4: 过滤测试**：`cargo test --profile release-fast --test test_suite p4_ports`，期望 PASS。
- [x] **Step 5: 提交** `feat(ports): add p4 provider ports and typed stubs for the test suite`。

### Task 4b: `DeploymentParams` 的 P4 扩展（§7.4.7 收窄规则，§8.18.3 realtime `/calls`、compact、conversation、agent 费用上界，P0-R 转来项）

**Files:**
- Modify: `crates/domain/src/router/policy.rs`（`DeploymentParams`，`deny_unknown_fields`）
- Test: `tests/test_suite/suite/domain/router/p4_params.rs`

**Interfaces:**
- Consumes: P3 D27（jsonb 列只经 domain 类型读写）、D45（`embeddings_max_batch` 只能收窄）。
- Produces：`DeploymentParams` 新增字段，全部 `#[serde(default)]`，默认关闭：`webrtc_allowed: bool`、`max_call_seconds: Option<NonZeroU32>`（设计要求 deployment 显式开启，因此不放进适配器的 `Capabilities`）、`compact: bool`（`CompactProvider` 的 deployment 级声明，§8.18.4.4）、`conversation_store: bool`（§8.18.4.6）、`max_response_output_tokens: Option<NonZeroU32>`（§8.18.5.3 的会话上限）、`agent_max_cost: Option<Decimal>`（agent 型 interaction 的最大费用上界）、`failed_job_billing: Option<FailedJobBilling>`（`Charged | Free`，P0-R 转来项，Task 19 消费，视频类缺省时的配置错误在 Task 19 按端点族判定）。`validate()` 增加：`max_call_seconds` 要求 `webrtc_allowed`，`agent_max_cost` 必须大于 0。`infra-providers-compat` 的 spec 校验若独立维护 `[deployment]` 键集，同步扩展（Step 3 先读 `spec.rs` 确认，无独立键集则无改动）。

- [x] **Step 1: 写失败测试**：`p4_fields_round_trip_and_unknown_key_is_rejected`、`defaults_are_closed_off`（`webrtc_allowed`、`compact`、`conversation_store` 均为 false）、`max_call_seconds_without_webrtc_is_rejected`、`agent_max_cost_must_be_positive`、`failed_job_billing_parses_charged_and_free_and_rejects_other`。
- [x] **Step 2: CP 红灯。**
- [x] **Step 3: 实现字段与 `validate`。**
- [x] **Step 4: 过滤测试**：`cargo test --profile release-fast --test test_suite domain::router::p4_params`，期望 PASS，并跑 P3 `domain::router::` 过滤集确认旧 jsonb 仍可解析。
- [x] **Step 5: 提交** `feat(domain): extend deployment params for p4 endpoint declarations`。

---

## Part A：Responses 有状态语义（§8.15、§8.18.4、§8.23.11）

### Task 5: Responses 存储：domain 可见性规则、`ResponseRepo` 与 PG 实现（§8.15 存储去重、两层校验、保留、清理）

**Files:**
- Create: `crates/domain/src/responses/{mod.rs, visibility.rs, store_policy.rs}`、`crates/ports/src/responses.rs`、`crates/infra-postgres/src/responses.rs`
- Modify: `crates/domain/src/lib.rs`、`crates/ports/src/lib.rs`、`crates/infra-postgres/src/lib.rs`
- Test: `tests/test_suite/suite/domain/responses/visibility.rs`、`tests/test_suite/suite/infra_postgres/responses.rs`

**Interfaces:**
- Consumes: Task 1 表；P0 `ResponseState`（已含 `Deleted`、`Expired`）；P1 `TeamDekRepo` 与 P3 `app::secrets::TeamSealer`（item 与 envelope 加密在 app 层，D41，repo 只存不透明字节）；`domain::authz::{Role, RoleGrant, RoleScope}`。
- Produces（domain，纯函数）：`visibility::{Viewer { org: OrgId, team: TeamId, user: Option<UserId>, service_account: Option<ServiceAccountId>, grants: Vec<RoleGrant> }, Owner { org, team, user, service_account }, effective_state(stored: ResponseState, deleted_at: Option<Timestamp>, expires_at: Timestamp, now: Timestamp) -> ResponseState, can_access(v: &Viewer, o: &Owner, state: ResponseState) -> Access { Granted, NotFound }}`。`can_access` 只吃 `effective_state` 的结果：`Deleted`、`Expired` 与不可读状态一律 `NotFound`，不再另收 `deleted`、`expired` 布尔（避免与 `ResponseState` 冗余）。两层校验：同 team 且（同一创建者，或 owner 为 ServiceAccount 时同一 ServiceAccount，或持有该 team 的 `TeamAdmin`、该 org 的 `OrgAdmin`、`PlatformAdmin` 授权）。`store_policy::{StorePolicy { Honor, ForceFalse, CapRetention(Duration) }, effective_store(requested: Option<bool>, p: StorePolicy) -> bool, retention(p: StorePolicy, default: Duration) -> Duration}`。
- Produces（ports）：`ResponseRepo`：`insert_items(team, &[(ItemHash, SealedBytes)])`（`ON CONFLICT DO NOTHING`，去重）、`load_items(team, &[ItemHash]) -> Vec<SealedBytes>`（一次批量查询）、`get(id) -> Option<ResponseRow>`、`persist_terminal(ResponseRecord)`（费用仍 uncertain 时单独持久化已确认的终态，按 id upsert，已保存不覆盖）、`soft_delete(id, viewer)`、`sweep_expired(batch: usize, now) -> usize`、`sweep_items(grace: Duration, now) -> usize`（mark-and-sweep，不维护引用计数，宽限期默认 24h）、`delete_terminal_events(batch) -> usize`。**父资源的 `FOR SHARE` 锁与删除并发边界不在这里**：它必须在准入事务内，由 Task 6 的 `AdmitEffect::LockParentResponse` 执行。

- [x] **Step 1: 写失败测试**：domain：`visibility_matrix_is_uniform_404`（表驱动 7 行：同 team 他人、跨 team、已删除、已过期、不存在、旧系统 id、生成中未授权，全部 `NotFound`，改坏版本：区分原因必须失败）、`team_admin_reads_all_team_responses`、`org_admin_and_platform_admin_follow_scope`（`TeamAdmin` 授予别的 team 不可读）、`service_account_owner_survives_key_rotation`、`effective_state_prefers_deleted_over_expired`、`store_policy_force_false_overrides_client_store_true`、`retention_cap_shortens_default`。infra（真实 PG）：`items_dedup_within_team_not_across_teams`、`hundred_turn_chain_stores_linear_items`（100 轮每轮新增 2 个 item，`response_items` 行数等于 200 而非 10100）、`sweep_keeps_items_referenced_by_live_response`、`sweep_keeps_items_inside_grace`（改坏版本：忽略宽限期必须失败）、`persist_terminal_is_idempotent_and_never_overwrites_saved`、`responses_row_debug_hides_encrypted_columns`。
- [x] **Step 2: CP 红灯。**
- [x] **Step 3: 实现 domain 纯函数**（`Access` 用封闭枚举，不带原因字段）。
- [x] **Step 4: 实现 `ResponseRepo` 与 PG 实现**，全部 `query!`，`sweep_*` 分批 `LIMIT $n` 加 `FOR UPDATE SKIP LOCKED`。
- [x] **Step 5: `xtask sqlx-prepare`，过滤测试** `cargo test --profile release-fast --test test_suite responses::`，期望 PASS。
- [x] **Step 6: 提交** `feat(responses): add the response store with team-scoped item dedup and visibility rules`。

### Task 6: 准入与结算事务的 effects：`AdmitEffect`、`SettleEffect`（§8.15 提交与删除并发边界、§4.2 第 5、8 步、§8.18.1）

**Files:**
- Modify: `crates/ports/src/billing.rs`（`AdmissionBatch.effects`、`Admitted.effects`、`SettlementBatch.effects`、`BillingRepo::apply_effects`、两个 effect 枚举）、`crates/infra-postgres/src/billing/`（admit 与 settle 的实际文件名以代码为准，Step 3 先读）、`crates/app/src/admission/mod.rs`（`CallPlan.admit_effects`、`to_port_batch`、`Ticket::attach`、`settle`、`settle_after_lease_lost`）、`crates/app/src/billing/mod.rs`
- Migrate（机械，以 `grep -rn 'SettlementBatch {\|AdmissionBatch {'` 为准并作为完成门禁，不留未迁移字面量）：`crates/app/src/admission/mod.rs`（`SettlementBatch {` 2 处）、`tests/test_suite/bin/bench_hot_account.rs`、`tests/test_suite/suite/app/admission/mod.rs`（3）、`suite/app/billing/{live.rs（2）, recovery.rs（7）}`、`suite/app/jobs_p2.rs`（3）、`suite/infra_postgres/billing/{admit.rs（5）, concurrency.rs（2）, mod.rs（1）, transitions.rs（4）}`、`suite/infra_postgres/ids.rs`（1）
- Test: `tests/test_suite/suite/infra_postgres/billing/effects.rs`

**Interfaces:**
- Consumes（真实签名）：`ports::billing::{AdmissionBatch { request_id, anchor, attribution, budgets, ops }, Admitted { ops }, SettlementBatch { lease, items, release }, BillingRepo}`；`app::admission::{AdmissionService::{admit, dispatch, settle(t: Ticket, items: Vec<SettleItem>, actual_tokens: u64), abandon}, CallPlan { …, ops: Vec<PlannedOp> }, Ticket, SettleError, SettleRetry { ticket, items, error }}`；P3 `CallAdmission`（trait 与 impl，签名**不变**）。
- Produces：
  - `AdmitEffect { LockParentResponse { id: ResponseId, viewer: Viewer }, InsertQueuedResponse(Box<NewResponseRow>) }`（Task 17 追加 `ReserveEnqueued`、`VerifyBatchBounds`），`AdmissionBatch.effects: Vec<AdmitEffect>`，`Admitted.effects: Vec<AdmitEffectResult { ParentLocked(ParentSnapshot { state, depth, deleted }), Inserted, … }>`，`AdmitError::Effect(EffectError { ParentNotFound, ParentNotCompleted, … })`。infra 在**准入事务内**先于预算预占执行 effects：`LockParentResponse` 对 `responses` 行 `FOR SHARE` 并校验未删除且 `completed`，DELETE（软删除 UPDATE）取行锁，所以删除先提交则续接被拒（404），删除在后则等待续接事务提交，这就是设计要求的"删除并发的先后边界"；`InsertQueuedResponse` 与准入同事务，`ON CONFLICT DO NOTHING` 保证重放幂等。effect 失败则整个准入回滚，预占随之回滚。
  - `CallPlan.admit_effects: Vec<AdmitEffect>`（默认空，由 `to_port_batch` 原样传入 `AdmissionBatch.effects`；`CallPlan` 字面量按 grep 迁移）。
  - `SettleEffect { SaveResponse(Box<ResponseRecord>) }`（Task 12 追加 `ActivateResource`，Task 16 追加 `FinishAsyncJob`，Task 17 追加 `ReleaseEnqueued`），`SettlementBatch.effects: Vec<SettleEffect>`。**降低改动面的做法（二选一已定）**：settle 侧 effects 由 `Ticket::attach(&mut self, e: SettleEffect)` 携带，`AdmissionService::settle`、`CallAdmission::settle` 与 `SettleRetry` 的签名都不变（重试时 effects 随 ticket 走），服务在构造 `SettlementBatch` 时取出 `effects`，因此约 25 处 `service.settle(` 调用点（`admission/e2e.rs`、`billing/mod.rs`、`admission/live.rs` 等）与 `inference/settle.rs:174` 不需要改签名；只有直接构造 `SettlementBatch` 的字面量给 `effects: Vec::new()`。不引入 `settle_with`，不并存两个入口。
  - `BillingRepo::apply_effects(&self, effects: Vec<SettleEffect>) -> impl Future<Output = Result<(), BillingError>> + Send`：仅供 `settle_after_lease_lost` 使用。该路径逐 operation 一个事务结算，**effects 不随任何一个单项事务提交**，而是在全部单项结算完成后在最后一个事务统一应用，且每个 effect 带自己的幂等与围栏条件：`SaveResponse` 在 operation 的 `response_saved = true` 时跳过，`FinishAsyncJob` 受 `poll_generation` 围栏；若有 operation 仍 uncertain，`SaveResponse` 走 `ResponseRepo::persist_terminal`（设计"费用仍 uncertain 时可单独持久化已确认的 Response 终态，不释放预算、不把 operation 标为 settled"），后续结算复用同一 response_id。
  - infra 语义：effects 与 items 同一 PG 事务，operation 的 `response_saved` 在同事务置位，事务回滚时 effects 一并回滚，迟到结算不复活已删除或过期的资源。

- [x] **Step 1: 写失败测试**（真实 PG）：`parent_lock_refuses_continuation_after_committed_delete`、`parent_lock_makes_delete_wait_for_running_admission`（两个并发事务，Review 删除并发边界，改坏版本：用无锁读必须失败）、`parent_not_completed_refuses_admission_and_rolls_back_reservations`、`queued_response_row_commits_with_admission`、`queued_response_insert_is_idempotent_on_replayed_admission`、`effect_failure_rolls_back_the_whole_admission`、`save_response_commits_with_settlement`、`rollback_discards_the_saved_response`（改坏版本：effects 在事务外写入必须失败）、`late_settlement_does_not_resurrect_deleted_response`、`already_saved_operation_skips_effect`、`lease_lost_settlement_applies_effects_once_after_items`（`settle_after_lease_lost` 路径，设置租约丢失后断言 effects 只应用一次）、`lease_lost_with_uncertain_item_persists_terminal_without_settling`、`settle_retry_keeps_attached_effects`（`SettleError::Retry` 后用返回的 ticket 重试，effects 仍在）、`settle_without_effects_matches_p3_behaviour`（复用 P3 结算用例数据）。
- [x] **Step 2: CP 红灯。**
- [x] **Step 3: 实现** 两个枚举、批次字段、infra 事务内执行、`Ticket::attach`、`apply_effects`；按 grep 迁移全部字面量与 `CallPlan` 构造点，并在提交正文列出迁移的文件数。
- [x] **Step 4: `xtask sqlx-prepare`，过滤测试** `cargo test --profile release-fast --test test_suite billing::effects`，并跑 P3 的 `app::inference::`、`app::admission::`、`app::billing::`、`infra_postgres::billing::` 过滤集确认无回归，期望 PASS。
- [x] **Step 5: 提交** `feat(billing): admission and settlement transactions carry typed effects`。

### Task 7: 新建 `ResponsesEndpoint` 与 `POST /v1/responses`：存储创建与续接（§8.15，§8.18.4.5，Call 形态，依赖录制的部分为 live 欠账）

P3 已有的只是 `litellm-protocol::responses` 类型、`ports::provider::ResponsesProvider` 端口与 `CompatAdapter` 的 Responses 实现，**没有** Responses 的 `CallEndpoint`、没有 `/v1/responses` 路由、也没有 `CallPipeline` 实例（P3 的端点只有 chat、messages、completions、embeddings）。本任务新建它们。

**Files:**
- Create: `crates/app/src/responses/{mod.rs, expand.rs}`、`crates/app/src/inference/responses.rs`、`crates/api-http/src/responses.rs`（创建路由，读侧路由由 Task 8、9 在同文件追加）
- Modify: `crates/app/src/inference/{mod.rs, pipeline.rs, services.rs, stream.rs}`、`crates/api-http/src/inference.rs`、`crates/infra-providers-compat/src/adapter.rs`（`impl ResponsesProvider for CompatAdapter` 处强制 `store=false`）
- Test: `tests/test_suite/suite/app/responses/{create.rs, continuation.rs}`、`tests/test_suite/suite/e2e/p4_responses_live.rs`

**Interfaces:**
- Consumes: Task 5、6；P3 真实形态：`CallEndpoint` 是**无 `&self`** 的关联函数风格（`type Req/Resp/Chunk`、`const PROTOCOL`、`const DONE`、`fn model(req)`、`fn max_tokens(req)`、`fn n(req)`、`fn stream(req)`、`fn output_cap_param(req)`、`fn set_output_cap`、`fn frozen_body`、`fn identities`、`fn prefix_messages`、`fn estimate_text`、`fn invoke(ports, call)`、`fn kind`、`fn event_name`、`fn generated_text`、`fn observed_input`），管道是 `CallPipeline<E: CallEndpoint, A: ApiAuthentication>`，`PipelineServices<A>`。
- Produces：`ResponsesEndpoint`（`Req = responses::Request`、`Resp = responses::Response`、`Chunk = responses::StreamEvent`、`PROTOCOL = Protocol::Responses`、`DONE = None`、`invoke` 取 `ports.responses`）。`CallEndpoint` 增加三个**静态**默认钩子（P3 的四个端点不改）：
  - `fn prepare<'a, A: ApiAuthentication>(svc: &'a PipelineServices<A>, p: &'a Principal, req: Self::Req) -> BoxFuture<'a, Result<Prepared<Self::Req>, AppError>>`，步骤 2，默认 `Prepared::unchanged(req)`。`prepare` **不开事务、不加锁**：只做无锁读取父响应的快照、展开历史、检查 depth 与展开后大小和 token 上限、取得 owner（来自 `api_keys.owner_service_account_id` 或用户）、生成 `resp_` + ULID。
  - `fn admit_effects(meta: &PreparedMeta) -> Vec<AdmitEffect>`，默认空，Responses 返回 `LockParentResponse`（有 `previous_response_id` 时）与（background 时）`InsertQueuedResponse`，由 `CallPlan.admit_effects` 带入准入事务，父资源锁与"已 completed、未删除"的复核都在那里。
  - `fn settle_effects(meta: &PreparedMeta, terminal: &Terminal<Self::Resp>) -> Vec<SettleEffect>`，步骤 8，默认空，Responses 返回 `SaveResponse`，流式路径在 `stream.rs` 的唯一结算出口同样收集，经 `Ticket::attach` 交给 `AdmissionService::settle`。
  - `Prepared<R> { req: R, meta: PreparedMeta }`、`PreparedMeta { response_id, parent, store, owner, expires_at, depth, input_hashes, origin }`。`PipelineServices<A>` 新增 `responses: Arc<dyn ResponseStore>`（由本任务添加，Task 27 只装配）。
  - `app::responses::expand::expand_history(repo, sealer, parent: &ResponseRow, input: Vec<Item>) -> Result<Vec<Item>, AppError>`：只读父响应的 `input_snapshot` 加 `output_items` 加本次 input，不遍历祖先。`response id = "resp_" + ULID`，每次请求包括缓存命中都新生成，响应封装用本次 metadata、store、created_at。路由 `POST /v1/responses`（别名 `/responses`、`/openai/v1/responses`），流式沿用 P3 Committer。

- [x] **Step 1: 写失败测试**（真实 PG，上游用类型化桩给定 usage）：`store_true_persists_full_record_fields`（逐字段断言 §8.15 的 13 项）、`store_false_creates_no_resource_but_keeps_billing_facts`、`team_force_false_overrides_sdk_default_store_true`、`continuation_requires_same_team_and_owner`（他人、跨 team 各 404，Review Focus 1）、`only_completed_can_continue_else_400_previous_response_not_completed`（授权通过后才 400，授权失败仍 404）、`incomplete_and_failed_terminals_are_stored_and_readable`、`output_rejected_by_plugin_never_enters_stored_body`、`cache_hit_returns_new_id_and_own_metadata`（删除其一不影响另一，已删除父 id 不能经缓存续接）、`responses_cache_allows_only_stateless_text_output`（带 opaque reasoning 或工具副作用的输出不写缓存，改坏版本：全部可缓存必须失败）、`instructions_are_not_inherited_from_parent`、`depth_over_limit_is_rejected_before_admission`、`snapshot_is_read_once_not_ancestor_walk`（`load_items` 只调用一次）、`continuation_parent_deleted_between_prepare_and_admit_is_404`（`prepare` 读到后父资源被删除，准入事务内的锁复核拒绝）、`unstoredable_provider_state_is_rejected_on_unsupported_bridge_or_fallback`（改坏版本：静默丢弃 reasoning 必须失败）、`codex_style_store_false_with_encrypted_content_routes_by_provenance`、`stream_final_event_waits_for_resource_commit`、`uncertain_cost_still_persists_confirmed_terminal`、`client_disconnect_mid_stream_settles_partial_and_saves_partial_incomplete`、`response_ids_from_production_generator_have_no_sequential_random_part`（`resp_` 后 ULID 的随机部分在 1000 个连续生成的 id 中无递增模式且全部唯一，设计采用 ULID，时间戳前缀只泄漏创建时间，80 位随机部分不可枚举）、`compat_adapter_forces_store_false_upstream`。live：`e2e::p4_responses_live::create_continue_openai`（环境缺失 skip）。
- [x] **Step 2: CP 红灯。**
- [x] **Step 3: 给 `CallEndpoint` 加三个静态默认钩子**，`pipeline.rs` 在步骤 2 调 `prepare`、把 `admit_effects` 放进 `CallPlan`、步骤 8 收集 `settle_effects`。
- [x] **Step 4: 实现 `ResponsesEndpoint`、`expand_history`、`POST /v1/responses` 路由与 compat 适配器的 `store=false`。**
- [x] **Step 5: CP 绿灯与过滤测试** `cargo test --profile release-fast --test test_suite app::responses::`，再跑 P3 `app::inference::` 确认钩子默认实现不改行为，期望 PASS，live 用例 skipped 并 `skip_log`。
- [x] **Step 6: 提交** `feat(responses): stateful create and continuation over the call pipeline`。

### Task 8: Responses 读侧：GET、DELETE、input_items、compact、input_tokens、conversation 与清理任务（§8.15 DELETE、§8.18.4.2、§8.18.4.4、§8.18.4.6）

**Files:**
- Create: `crates/app/src/responses/{read.rs, cleanup.rs}`
- Modify: `crates/api-http/src/{responses.rs（Task 7 已建，追加读侧路由）, inference.rs, error.rs}`、`crates/app/src/inference/count_tokens.rs`（input_tokens 复用）
- Test: `tests/test_suite/suite/app/responses/{read.rs, cleanup.rs}`、`tests/test_suite/suite/api_http/responses_routes.rs`

**Interfaces:**
- Consumes: Task 5、7；P3 `count_tokens`、`AdmissionShape::COUNT_TOKENS`。
- Produces：路由（同一处理函数，别名取 A.2-g02 列出的 `/v1`、无前缀、`/openai/v1` 三种前缀）：`GET/DELETE /v1/responses/{id}`、`GET /v1/responses/{id}/input_items`（`after`、`before`、`limit` 1–100 默认 20、`order` 默认 desc、`include`）、`POST /v1/responses/compact`（`CompactProvider` 按 deployment 声明，未声明 400，不做网关侧摘要）、`POST /v1/responses/input_tokens`（只计 rpm）。`provider_conversations` 记录：带 `conversation` 的请求只路由到声明会话存储的 deployment，以 provider 存储模式调用，与 `previous_response_id` 同时出现 400，不支持时 400 `conversation_not_supported`，后续同 conversation 请求按该 credential 的连续性域路由且不跨域 fallback。`app::responses::cleanup::ResponsesCleanup`（每小时，leader 任务，复用 P3 `Job` trait）：分批删除过期与已删除资源、回收无引用 item、删除终态资源残留 `response_events`，不删账本、不释放 uncertain 预占。

- [x] **Step 1: 写失败测试**：`get_delete_input_items_share_one_visibility_rule`（Review Focus 1，三个端点同一矩阵）、`not_found_bodies_are_byte_identical_and_timing_within_bound`（不存在、跨 team、已删除、已过期、`store=false` 的响应体逐字节相同，耗时差在同一量级内，改坏版本：不同原因不同 body 必须失败）、`p4_error_mappings_match_6_5_table`（五个错误各一条状态码与 code 断言）、`get_returns_failed_and_incomplete_with_partial_output`、`generating_store_true_resource_returns_not_ready_error_for_authorised_caller`（`store=false` 生成中仍 404）、`delete_soft_deletes_and_forbids_new_references_immediately`、`expired_resource_is_unreadable_before_cleanup_runs`（所有读取检查 `expires_at`）、`delete_does_not_fail_in_flight_continuation_that_passed_the_check`、`service_account_continues_after_key_rotation`、`get_does_not_expose_internal_columns`、`input_items_pagination_order_and_limit_bounds`、`input_items_work_while_generating`、`compact_without_declared_capability_is_400`、`conversation_and_previous_response_id_together_is_400`、`conversation_routes_only_to_supporting_deployments_and_pins_credential`、`input_tokens_counts_rpm_only_no_operation`、`legacy_response_id_is_404`（旧系统签发的 id）、`cleanup_reclaims_items_without_touching_ledger`（账本行数不变，uncertain 预占不释放）、`org_delete_makes_responses_unreadable_and_keeps_ledger`。
- [x] **Step 2: CP 红灯。**
- [x] **Step 3: 实现读侧用例与路由**，错误全部经 `AppError` 映射。本任务一次补齐本阶段所有新增错误在 api-http 的映射（§6.5 表）：`ResourceNotReady` 409 `resource_not_ready`、`JobNotCancellable` 409 `job_not_cancellable`、`UnsupportedMediaType` 415 `unsupported_file_type`、`BackgroundRequiresStore` 与 `PreviousResponseNotCompleted` 400、`Unboundable` 已有；`SessionLimitReached` 走 WebSocket error 事件，由 Task 11 的 close 映射承担。后续任务只引用这些映射，不再各自加。
- [x] **Step 4: 实现 `ResponsesCleanup`** 并登记到 `JobName`（server 装配在 Task 27）。
- [x] **Step 5: 过滤测试** `cargo test --profile release-fast --test test_suite responses`，期望 PASS。
- [x] **Step 6: 提交** `feat(responses): read, delete, input items, compact, conversation and cleanup`。

### Task 9: background Responses、恢复钩子与 Response polling（§8.18.4.1、§8.23.11，依赖录制的部分为 live 欠账）

**Files:**
- Create: `crates/domain/src/responses/background.rs`、`crates/app/src/responses/background.rs`、`crates/app/src/billing/recovery_background.rs`、`crates/infra-redis/src/background_wake.rs`
- Modify: `crates/ports/src/responses.rs`（事件批量写入、cancel 通知）、`crates/infra-postgres/src/responses.rs`、`crates/app/src/responses/mod.rs`、`crates/app/src/billing/recovery.rs`（加 `ExpiredOpHook` 挂点）、`crates/api-http/src/responses.rs`（`POST /v1/responses/{id}/cancel`，`GET /v1/responses/{id}?stream=true&starting_after=N`，与 Task 8 的 GET 同一处理函数的流式分支）、`crates/app/src/inference/services.rs`（新增 `background: Arc<BackgroundExecutor>`）
- Test: `tests/test_suite/suite/domain/responses/background.rs`、`tests/test_suite/suite/app/responses/{background.rs, recovery.rs}`、`tests/test_suite/suite/infra_redis/background_wake.rs`

**Interfaces:**
- Consumes: Task 5–8；Task 6 的 `AdmitEffect::InsertQueuedResponse`（queued 行与准入同一事务）；P2 租约与 `AdmissionService::{dispatch, settle, abandon}`、`app::billing::recovery`（`ExpiredOp`、`BillingRepo::expire`）；P3 并发许可续约。
- Produces：`BackgroundExecutor::{start(&self, ticket: Ticket, req: FrozenRequest, owner: ResponseOwner) -> Result<ResponseRow, AppError>, cancel(&self, id: &ResponseId, viewer: &Viewer) -> Result<ResponseRow, AppError>}`；`ResponseRepo::{append_events(id, &[EventRow]), events_after(id, seq, limit) -> Vec<EventRow>, request_cancel(id) -> NotifyHandle /* pg_notify('litellm_bg_cancel', id) */, mark_state(id, ResponseEvent, fence: Lease)}`；`background_wake::{publish(id, max_seq), subscribe(id) -> impl Stream<u64>}`（Redis 只含最大 seq，不含正文，不可用时退化为每秒查 PG）。
- **恢复钩子（新增，设计规定的两种恢复结局由它们落地，Task 27 只注册不创建）**：`app::billing::recovery::ExpiredOpHook`（trait：`fn on_uncertain<'a>(&'a self, op: &'a ExpiredOp) -> BoxFuture<'a, Result<(), RecoveryHookError>>`），`recovery.rs` 在 `BillingRepo::expire` 返回 uncertain 之后调用已注册的钩子；`recovery_background.rs` 的 `BackgroundRecovery` 经 `billing_operations.response_id`（Task 1）找到 `responses` 行：未取消则 `ResponseEvent::ExecutorLost` 转 `failed`（`error.code = gateway_execution_lost`，已持久化事件折叠为部分 output 保留），已有 `cancel_requested_at` 则转 `cancelled` 并在 `incomplete_details` 注明 `cancellation_unconfirmed`。`CancelSweeper`（每实例本地循环，默认每 2 秒）：对 `cancel_requested_at` 早于 10 秒且仍 `queued/in_progress` 的资源，按 version 围栏写 `cancelled` 加 `cancellation_unconfirmed`（执行者未响应），operation 自身仍按租约到期的正常恢复转 uncertain，钩子见资源已终态则不改。
- 规则（均取自 §8.18.4.1）：`background=true` 要求 `store=true` 否则 400 `background_requires_store`，team `force_false` 也 400；准入失败直接返回 4xx 且不返回 id；每实例在途上限 `max_background_executions`（默认 256，超限创建请求 429），并发许可整个执行期持有并按 TTL/5 续约；事件经输出插件检查后按 250ms 或 64 个事件批量落 `response_events`（team DEK 加密），`in_progress` 在首个内容批次更新；完成时结算事务写 output_items、envelope、终态并删除该 response 的事件；`cancel` 对非 background 的生成中资源 400，终态幂等返回当前封装；SIGTERM 后拒绝新建，`shutdown_grace` 内继续，到期取消上游并按 `PartialEvidence` 结算、状态 `failed`（`gateway_shutdown`）。

- [x] **Step 1: 写失败测试**：domain：`background_requires_store_matrix`、`state_transitions_follow_response_fsm`。app（真实 PG 与 Redis，桩上游）：`create_returns_queued_after_admission_commit_and_no_id_on_admission_failure`、`queued_row_is_inserted_in_the_admission_transaction`（准入回滚时无 queued 行）、`client_disconnect_does_not_stop_execution`、`events_are_batched_by_250ms_or_64_and_sequence_is_dense`、`poll_returns_partial_output_folded_from_persisted_events`、`second_instance_resumes_stream_with_starting_after_with_continuous_seq`、`redis_down_falls_back_to_pg_polling`、`cancel_terminates_upstream_and_settles_partial`（`PartialEvidence`、`cancelled`、上游流被 drop）、`cancel_is_idempotent_on_terminal_and_400_on_non_background`、`cancel_route_and_stream_route_exist_with_same_visibility_rule`、`cancel_without_executor_response_in_10s_marks_cancelled_unconfirmed`（`CancelSweeper`，operation 随后按租约转 uncertain）、`executor_loss_marks_uncertain_and_failed`（Review Focus 2，`BackgroundRecovery` 钩子，`gateway_execution_lost`，部分事件仍可读）、`recovery_hook_leaves_already_terminal_response_untouched`、`shutdown_grace_cancels_and_settles`、`over_max_background_executions_is_429_and_permit_released`、`concurrency_permit_is_renewed_for_the_whole_execution`、`terminal_deletes_events_and_replay_from_row_keeps_original_seq`、`foreign_viewer_cancel_and_poll_are_404`（修复旧系统无归属校验）、`late_settlement_after_delete_does_not_resurrect`。live：`e2e::p4_responses_live::background_openai`。
- [x] **Step 2: CP 红灯。**
- [x] **Step 3: 实现 domain 状态规则与 `BackgroundExecutor`**，执行体在 `TaskTracker` 任务内运行，所有退出路径收敛到唯一的 settle-or-abandon 点。
- [x] **Step 4: 实现 Redis 唤醒、PG 事件批量写、`ExpiredOpHook` 挂点、`BackgroundRecovery`、`CancelSweeper`、cancel 与流式 GET 路由**，`pg_notify` 在 `request_cancel` 事务内发出。
- [x] **Step 5: `xtask sqlx-prepare`，过滤测试** `cargo test --profile release-fast --test test_suite responses::background responses::recovery`，期望 PASS。
- [x] **Step 6: 提交** `feat(responses): background execution with durable events, cancel and loss recovery`。

---

## Part A：Session 形态（§8.18.5）

### Task 10: Session 引擎与 Realtime 回合计费（§8.18.5.1–§8.18.5.5、§4.2 Session 差异）

**Files:**
- Create: `crates/domain/src/session/{turn_bound.rs, settle.rs, limits.rs}`、`crates/app/src/session/{mod.rs, engine.rs, realtime.rs}`、`crates/infra-http/src/ws.rs`
- Modify: `crates/ports/src/billing.rs`（`BillingRepo::settle_and_arm`）、`crates/infra-postgres/src/billing/`（admit、dispatch、settle 的组合事务）、`crates/app/src/admission/mod.rs`（`AdmissionService::settle_and_arm`）、`crates/app/src/inference/{mod.rs, services.rs}`（新增 `sessions` 相关字段与 `mod session` 导出）
- Test: `tests/test_suite/suite/domain/session/{turn_bound.rs, settle.rs}`、`tests/test_suite/suite/app/session/{realtime.rs, limits.rs}`、`tests/test_suite/suite/infra_postgres/billing/settle_and_arm.rs`

**Interfaces:**
- Consumes：Task 4 `RealtimeProvider`、桩；Task 4b `DeploymentParams.max_response_output_tokens`；P0 `SessionState`、`SessionEvent`；P2 `AdmissionService`。真实现状：`admit`、`dispatch`、`settle` 是三个独立 PG 事务（`BillingRepo::{admit, dispatch, settle}`），`settle_not_invoked` 不是函数，对应 `BillingEvent::SettleNotInvoked` 与 `CallEnd::NotInvoked`；`SafetyFactor::DEFAULT`（1.2）在 `domain::billing::settlement`；`CallEndpoint` 是无 `&self` 的关联函数风格，`CallPipeline<E, A: ApiAuthentication>`，Session 形态沿用同一风格。
- Produces（app）：`SessionEndpoint`（trait，**关联函数风格**，无 `&self`）：`type ClientFrame`、`type UpstreamEvent`、`const FAMILY: EndpointFamily`、`fn open_target(q: &SessionOpen) -> TargetRef`、`fn session_overrides(d: &DeploymentView<'_>) -> SessionOverrides`、`fn classify_client(f: &Self::ClientFrame) -> ClientFrameKind`、`fn classify_upstream(e: &Self::UpstreamEvent) -> UpstreamEventKind`、`fn turn_bound(ctx: &SessionCtx, p: &PriceVersion) -> Result<UpperBound, Unboundable>`、`fn turn_meter(turn: &TurnObservation) -> MeterResult`；`SessionPipeline<S: SessionEndpoint, A: ApiAuthentication>::run(&self, inbound: SessionInbound, client: ClientSocket) -> Result<SessionSummary, AppError>`；`UpstreamEventKind { TurnStarted, TurnDone(Usage), TranscriptionDone(Usage), Error(UpstreamError), Other }`。`PipelineServices<A>` 不新增字段，会话引擎直接用既有 `admission`、`router`、`providers`。
- Produces（账本，**新增**）：`BillingRepo::settle_and_arm(&self, settle: SettlementBatch, next: AdmissionBatch, owner: InstanceId) -> impl Future<Output = Result<ArmedTurn { settled: Settled, admitted: Admitted, dispatched: Dispatched }, AdmitError>> + Send`，一个 PG 事务内依次结算回合 N、准入并 dispatch 回合 N+1，任一步失败整体回滚；`AdmissionService::settle_and_arm(&self, prev: Ticket, items: Vec<SettleItem>, next: CallPlan, actual_tokens: u64) -> Result<Ticket, SettleAndArmError { Settle(SettleError), Admit(AdmissionFailure) }>`。回合 0 同理由"准入并 dispatch 合并"的 `AdmissionService::arm(plan) -> Result<Ticket, AdmissionFailure>` 一个事务。
- Produces（domain，纯函数）：`turn_bound::bound(ctx: &TurnCtx, price: &PriceVersion) -> Result<UpperBound, Unboundable>`（输入上界取上下文容量上界按 text 与 audio 较高单价，加 `max_turn_window × 每秒音频 token 上限 × 音频输入单价`，加转写上界，输出上界取 `max_response_output_tokens × audio_out 单价`，硬预算作用域下 provider 不支持该限制则 `Unboundable`）、`settle::disposition(s: &Situation) -> (SettlementBasis, Evidence)`（§8.18.5.4 **七行**表全覆盖：`response.done` 带 usage、`response.done` 为 cancelled 且带 usage、客户端断开且回合进行中、客户端断开且无进行中回合、上游断开或错误、实例崩溃、会话时长或 idle 或回合数到达上限）、`limits::{SessionLimits { max_total: Duration(默认 60 min), idle: Duration(默认 10 min), max_turns: Option<u32>(OD-6：配置默认 Some(1000)，`None` 需显式写 0 表示不限，Task 27 配置写清), max_turn_window: Duration(默认 5 min) }, check(...) -> Option<LimitHit>}`。
- 规则：会话只持有并发许可（建立时 rpm 计 1、并发 1、按 TTL/3 续约），不建 operation、不预占，deployment 会话内不更换；回合的 Redis tpm、tpd 预占设计未写，见开放决策 OD-14；预先武装：会话建立后立即 `arm` 回合 0，回合 N 结束时 `settle_and_arm`；`part_index` 由持有实例进程内单调分配；支持关闭自动回复的上游注入 `session.update`（`turn_detection.create_response=false`）并在 `input_audio_buffer.committed` 后代发 `response.create`，需要转写 guardrail 时代发前检查（guardrail 驱动在 P8，本任务只留挂点 trait `TranscriptionCheck`，默认放行）；`max_response_output_tokens` 未设置或为 `inf` 时取 deployment 上限；窗口超过 `max_turn_window` 以已观测 usage（A）或已转发输入音频秒数乘单价（E）结算并武装下一窗口；`intent=transcription` 时每个 `input_audio_transcription.completed` 结束一个窗口；Gemini Live 的回合 usage 来自 `usageMetadata`（`turnComplete` 时）。

- [x] **Step 1: 写失败测试**：domain：`disposition_covers_all_seven_rows`（表驱动，含"无进行中回合且窗口内无 `response.created` 与转写事件且由网关主动关闭则 ProvenZero"，改坏版本：缺证据也给 Z 必须失败）、`turn_bound_uses_max_of_text_and_audio_input_price`、`turn_bound_unboundable_when_provider_cannot_cap_output_under_hard_budget`、`limits_hit_order_total_idle_turns`。infra（真实 PG）：`settle_and_arm_is_one_pg_transaction`（`pg_stat_database.xact_commit` 差值为 1）、`settle_and_arm_rolls_back_settlement_when_next_admission_fails`（改坏版本：先提交结算再准入必须失败）。app（真实 PG 与 Redis，`StubRealtime`）：`next_turn_is_admitted_before_settle_commits`（Review Focus 3）、`server_vad_auto_reply_turn_already_has_committed_intent`、`budget_exhaustion_closes_upstream_before_client_error`（先 `upstream.close()` 再发 `insufficient_quota`，事件顺序断言）、`crash_leaves_armed_window_uncertain`、`client_disconnect_mid_turn_settles_partial_and_cancels_upstream`、`client_disconnect_idle_window_settles_zero_with_evidence`、`upstream_error_selects_row_by_observed_events`、`limit_hit_sends_error_event_then_settles_as_disconnect`、`window_over_max_turn_window_settles_estimated_and_rearms`、`transcription_session_window_ends_on_each_completion`、`gemini_live_turn_settles_usage_metadata_at_turn_complete`、`xai_per_message_pricing_settles_text_message_unit`、`part_index_is_monotonic_per_session`、`concurrency_permit_renewed_every_ttl_third_and_released_on_all_exits`。live：`e2e::p4_realtime_live::*`（环境缺失 skip）。
- [x] **Step 2: CP 红灯。**
- [x] **Step 3: 实现 domain 三个纯函数模块。**
- [x] **Step 4: 实现 `settle_and_arm`、`arm`（ports、infra、app）与 `SessionPipeline`、`RealtimeEndpoint`**，所有退出路径收敛到唯一的 settle-or-abandon 点。
- [x] **Step 5: `xtask sqlx-prepare`，过滤测试** `cargo test --profile release-fast --test test_suite session:: settle_and_arm`，期望 PASS，live 用例 skipped。
- [x] **Step 6: 提交** `feat(session): realtime turn billing with armed windows and disconnect settlement`。

### Task 11: WebSocket 路由与 Realtime 辅助端点（§8.18.1 Session 表、§8.18.3 B 表、§8.18.4.3、`/v1/realtime/calls`）

**Files:**
- Create: `crates/app/src/session/ws_responses.rs`、`crates/api-http/src/realtime.rs`、`crates/ports/src/audit.rs`（`AuditSink::record(AuditEntry)`，新增小端口）、`crates/infra-postgres/src/audit.rs`（`audit_log` 的 `query!` 写入）
- Modify: `crates/api-http/src/{inference.rs, error.rs}`（Gemini Live 与 OpenAI Realtime 适配器见 Task 21b、21e）
- Test: `tests/test_suite/suite/api_http/realtime_routes.rs`、`tests/test_suite/suite/app/session/ws_responses.rs`

**Interfaces:**
- Consumes: Task 10、7、3。
- Produces：路由 `GET /v1/realtime`、`/v1/live/sessions`、`/vertex_ai/live`、`/openai/v1/realtime`、`/openai/v1/live/sessions`（WebSocket upgrade，先认证后 accept，模型取自 `?model=`）、`GET /v1/responses`（WebSocket，模型取自 `?model=` 或首个 `response.create`，会话时长 60–7200 秒默认 3600，每个 `response.create` 帧是一次完整 Call 形态的步骤 2–9，`part_index` = 帧序号，会话内模型由首帧固定，回合进行中收到新帧返回 `conversation_already_has_active_response`，被准入或插件拒绝的帧不发上游、不计费。设计要求写"`UsageEvent status=rejected` 金额 0"，但核对代码 `spend_events.status` 的 CHECK 只允许 `settled`、`resolved`，且每行必须有 `operation_id`，被拒帧没有 operation。裁定（OD-10，待设计方决定，推荐方案）：被拒帧写 `audit_log` 一行（`action = ws_frame_rejected`，`target_kind = response_session`，`details` 含 request_id、帧序号、拒绝原因、amount 0），由新增的 `AuditSink` 写入，不改 `spend_events` 与 rollup 口径）；HTTP 辅助 `POST /v1/realtime/client_secrets`、`/transcription_sessions`（只计 rpm，不建 operation）；`POST /v1/realtime/calls`（必须认证，只对 deployment 声明 `DeploymentParams.webrtc_allowed`（Task 4b）的模型组开放，上界取 `max_call_seconds`，按每次 call 一次准入，上界 = `max_call_seconds` × 音频单价 + 会话最大输出，结算依据 `ContractEstimated` 取 `safety_factor`）。WebSocket 单帧上限 15 MiB，超限 close 1009，`SessionLimitReached` 以 `error` 事件（code `session_limit_reached`）后 close 1008。

- [x] **Step 1: 写失败测试**：`unauthenticated_upgrade_is_refused_before_accept`（认证先于 accept，读握手头有超时与长度上限，Review 类别"未认证面"，改坏版本：先 accept 后认证必须失败）、`oversized_frame_closes_1009`、`session_limit_sends_error_event_then_close_1008`、`ws_responses_model_fixed_by_first_frame`、`ws_responses_rejected_frame_writes_zero_amount_audit_row_and_no_ledger_row`、`ws_responses_concurrent_response_create_is_error_event`、`ws_responses_each_frame_settles_independently_and_stores_with_previous_response_id`、`webrtc_calls_route_closed_unless_group_allows`、`webrtc_calls_requires_auth`（旧系统缺认证的修正）、`webrtc_calls_settles_estimated_at_safety_factor`、`client_secrets_returned_value_is_not_logged`、`vertex_live_route_maps_to_live_adapter`。
- [x] **Step 2: CP 红灯。**
- [x] **Step 3: 实现 axum WebSocket 路由与 `WsResponsesEndpoint`**，错误全部经 `AppError` 映射，close code 映射只在 api-http 一处。
- [x] **Step 4: `cargo build -p litellm-server` 后过滤测试** `cargo test --profile release-fast --test test_suite realtime_routes ws_responses`，期望 PASS。
- [x] **Step 5: 提交** `feat(api-http): websocket realtime, live and responses routes with webrtc call admission`。

---

## Part A：Resource 形态与托管资源（§8.18.7）

### Task 12: 托管资源核心：服务、所有权、绑定状态机、id 改写、路由过滤与补偿任务（§8.18.7.1–§8.18.7.4、§8.18.2 能力级路由）

**Files:**
- Create: `crates/domain/src/managed/{ownership.rs, placement.rs, binding.rs}`、`crates/ports/src/resources.rs`、`crates/infra-postgres/src/resources.rs`、`crates/app/src/resources/{mod.rs, service.rs, rewrite.rs, reconcile.rs}`
- Modify: `crates/app/src/router/{mod.rs, candidates.rs}`、`crates/app/src/inference/{mod.rs, pipeline.rs}`（冻结请求的资源引用集）、`crates/ports/src/billing.rs`（`SettleEffect::ActivateResource`）
- Test: `tests/test_suite/suite/domain/managed/*.rs`、`tests/test_suite/suite/app/resources/{service.rs, reconcile.rs, router_filter.rs}`、`tests/test_suite/suite/infra_postgres/resources.rs`

**Interfaces:**
- Consumes: Task 1、4、**6**（`SettleEffect` 与 `Ticket::attach`，`ActivateResource` 是追加到它的变体，故本任务依赖 Task 6）；P0 `ResourceState`、`ResourceEvent`；P3 `Router`、`FrozenRequest`、`ContinuityDomain`。账本维度：`billing_operations.resource_id` 是 uuid，托管资源对外 id 是 text，所以 `OperationSpec.resource` 取 `managed_resources.internal_id`（Task 1），对外只暴露 text id。`PipelineServices<A>` 新增 `resources: Arc<ManagedResourceService>`（本任务添加，Task 27 只装配）。
- Produces：`ManagedResourceService::{create(kind, req, principal, body) -> ResourceView, get/list/update/delete(id, principal), resolve_refs(refs: &[ResourceId], principal) -> Result<ResourceRefSet, AppError>}`；`ResourceEndpoint`（trait，设计 §8.18.1 形态三，`KIND`、`placement`、`create_on`、`get_on`、`update_on`、`delete_on`、`rewrite_view`）；`IdRewriter::{to_provider(&self, id) , to_gateway(&self, provider_id)}`（未知 provider id 原样返回并告警，不创建隐式资源）；domain `ownership::visible(v: &Viewer, o: &ResourceOwner, state, expired) -> Access`（同 §8.15 规则，Task 5 `Access` 复用，不另造）、`placement::min_bindings(Placement, MinBindings { All, Any }) -> usize`、`binding::compensation_backoff(attempts, first_failure) -> Option<Duration>`（24 次或 7 天后 `None`）。资源 id `<kind前缀>-lgw_<ULID>`，随机，不编码 provider 信息。进程内缓存 `(team, id)` TTL 30s，删除与状态变更经 §8.12 通知驱逐。Router 候选过滤第 ④ 步增加"资源绑定"过滤。补偿任务 `ManagedResourceReconcile`（每 5 分钟，每实例本地循环，`SKIP LOCKED` 与 generation 围栏，参照 `app::billing::recovery`，不经 JobScheduler 选主）。

- [x] **Step 1: 写失败测试**：domain：`ownership_matches_response_rule_and_is_one_function`（与 Task 5 同一 `Access` 类型，改坏版本：同 team 普通成员可读他人文件必须失败，设计 §8.18.7.4 对旧 `created_by OR team_id` 的有意收紧）、`min_bindings_default_is_all_placement`、`compensation_gives_up_after_24_attempts_or_7_days`。app/infra（真实 PG）：`foreign_resource_reference_is_404`、`forged_gateway_id_is_404`（Review Focus 4）、`creating_or_deleting_resource_reference_is_409_resource_not_ready`、`partial_upload_below_min_bindings_compensates`（3 个 deployment 1 个失败，`min_bindings=all` 转 `deleting` 并删除已建绑定）、`min_bindings_any_succeeds_with_one_active`、`delete_hides_immediately_and_retries_failed_bindings`（1 个 provider 返回 5xx，客户端立即 404，其他绑定正常删除，修正旧系统中途失败即停）、`binding_404_counts_as_deleted`、`orphaned_after_retry_budget_alerts`、`admin_abandon_marks_deleted_with_audit`（`billing:resolve` 权限）、`reconcile_moves_stale_creating_to_deleting_after_1h`、`reconcile_deletes_expired_resources`、`stale_generation_reconcile_write_is_rejected`、`router_only_selects_deployments_with_active_binding`（改坏版本：不过滤绑定必须失败）、`candidate_filter_respects_catalog_mode_and_supported_endpoints`（目录 `mode` 与 `supported_endpoints` 与端点能力不相容的 deployment 被剔除，设计 §8.18.2）、`managed_ids_from_production_generator_are_random_and_carry_no_provider_info`、`billing_resource_id_uses_internal_uuid_not_the_text_id`、`rewrite_maps_gateway_id_to_provider_id_and_back`、`unknown_provider_id_returned_verbatim_with_warning`、`derived_resources_inherit_owner_and_parent`、`resource_debug_and_logs_hide_provider_resource_id`、`resource_cache_evicts_on_state_change`。
- [x] **Step 2: CP 红灯。**
- [x] **Step 3: 实现 domain 与 ports 与 PG 实现**（`SettleEffect::ActivateResource` 使资源转 `active` 与结算同事务，供有价格的创建如 container）。
- [x] **Step 4: 实现 `ManagedResourceService`、`IdRewriter`、Router 过滤、补偿任务。**
- [x] **Step 5: `xtask sqlx-prepare`，过滤测试** `cargo test --profile release-fast --test test_suite resources`，期望 PASS。
- [x] **Step 6: 提交** `feat(resources): managed resources with 1:N bindings, id rewriting and compensation`。

### Task 13: multipart 流式层、请求体上限表与 files（含 batch 文件的 `batch_input_bounds`）（§8.18.2、§8.18.3 C 表 files、§8.18.6.4）

**Files:**
- Create: `crates/ports/src/upload.rs`（`UploadParser`、`UploadSource`、`UploadSink` 三个 trait）、`crates/infra-http/src/multipart.rs`（用 `multer` 实现它们）、`crates/app/src/uploads.rs`、`crates/app/src/resources/files.rs`、`crates/domain/src/jobs/bounds.rs`、`crates/api-http/src/resources.rs`
- Modify: `crates/api-http/src/inference.rs`、`crates/app/src/resources/service.rs`、`crates/app/src/inference/services.rs`（`PipelineServices<A>` 新增 `uploads: Arc<dyn UploadParser>`）
- Test: `tests/test_suite/suite/infra_http/multipart.rs`、`tests/test_suite/suite/domain/jobs/bounds.rs`、`tests/test_suite/suite/app/resources/files.rs`

**Interfaces:**
- Consumes: Task 12；P3 `Tokenizer`、`Capabilities.tokenizer`；设计 §8.18.2 上限表。
- Produces（**分层**：`api-http` 与 `app` 不得依赖 `infra-http`，所以流式接口定义在 `ports::upload`，由 server 装配实现）：`ports::upload::{UploadParser { parse(headers, body: BodyStream) -> BoxFuture<Result<Box<dyn UploadSource>, UploadError>> }, UploadSource { next_text_fields(limit: 64 KiB) -> BoxFuture<Result<TextFields, UploadError>>, next_file_part() -> BoxFuture<Result<Option<FilePart>, UploadError>> }, FilePart { name, filename, content_type, body: Bounded<8, 256 KiB> 通道 }}`，`BodyStream` 是 `Pin<Box<dyn Stream<Item = Result<Bytes, BodyError>> + Send>>`（util 定义）；`infra_http::multipart::MultipartUploadParser` 用 `multer` 实现 `UploadParser`（文本字段在文件 part 之前读完），`app::uploads` 提供 `tee` 到 N 个上游，背压取决于最慢上游，不落盘；某一上游中途失败只令该绑定失败，整体按 `min_bindings` 判定。`BodyLimits` 表（JSON 32 MiB、files 非 batch 512 MiB、batch 200 MiB 与 50,000 行、转写与翻译 25 MiB、images edits 与 variations 单图 50 MiB 合计 100 MiB、ocr 与 RAG ingest 内联 50 MiB、videos 100 MiB、container files 与 vector store files 512 MiB、passthrough 默认 32 MiB、WebSocket 单帧 15 MiB），按路由与 team 可下调、platform_admin 可上调，超限 413。content-type 与文件名校验沿用旧系统规则类别（扩展名允许与禁止列表、危险文件名，`UnsupportedMediaType` 415 `unsupported_file_type`）。`domain::jobs::bounds::{LineBound, line_bound(body: &BatchLine, tok: &dyn Tokenizer, model: &ModelCaps) -> Result<LineBound, BoundError>, aggregate(lines) -> Vec<GroupBound>}`：输入 token 上界无可信 tokenizer 时用"字节数 ÷ 该 tokenizer 族声明的每 token 最小字节数"的保守换算而不是平均值，输出上界 = `max_tokens | max_completion_tokens | max_output_tokens` × `n`，缺失取模型 `max_output_tokens`，embeddings 无输出。`purpose=batch` 上传在 tee 的同时逐行解析 JSONL（`custom_id` 唯一、`method`、`url` 属允许端点、`body.model` 可解析且调用方有权），行数上限 50,000（可配），`batch_input_bounds` 与文件资源同一事务提交（上传的第二次 PG 事务）。files 路由：`POST/GET /v1/files`、`GET/DELETE /v1/files/{id}`、`GET /v1/files/{id}/content`、`/{provider}/v1/files` 别名映射为放置到该 provider 的 deployment，放置取 `target_model_names` 或模型组列表内全部具备 files 能力的 deployment，content 下载按任一 active 绑定读取并流式返回。

- [x] **Step 1: 写失败测试**：`text_fields_over_64_kib_are_rejected`、`file_part_is_forwarded_through_bounded_channel_without_disk`（断言临时目录无写入）、`tee_slow_upstream_applies_backpressure_not_buffering`、`one_upstream_failing_fails_only_its_binding`、`multipart_total_read_timeout_returns_408`（逐字节滴灌，Review 类别"未认证面读超时"，改坏版本：只设 idle 超时必须失败）、`body_limit_table_413_per_route`（表驱动 10 行）、`team_can_lower_limit_but_not_raise`、`dangerous_filename_and_forbidden_extension_are_415`、`batch_file_over_50000_lines_is_rejected`、`batch_duplicate_custom_id_is_rejected`、`batch_unauthorised_model_in_line_is_403`、`bound_uses_min_bytes_per_token_not_average`（改坏版本：用平均值必须失败）、`bound_output_defaults_to_model_max_when_absent`、`bounds_and_file_commit_in_one_transaction`、`files_content_streams_from_any_active_binding`、`provider_alias_places_on_that_providers_deployments`、`non_batch_upload_writes_no_bounds`。
- [x] **Step 2: CP 红灯。**
- [x] **Step 3: 实现 `MultipartStream`、`BodyLimits`、domain `bounds`，再实现 files 用例与路由。**
- [x] **Step 4: `xtask sqlx-prepare`，过滤测试** `cargo test --profile release-fast --test test_suite files multipart bounds`，期望 PASS。
- [x] **Step 5: 提交** `feat(files): streaming multipart uploads, body limits and batch input bounds`。

### Task 14: vector stores、vector store files 与存储计量（§8.18.3 C 表、§8.18.7.5，A.2-g07 的 vector stores 部分）

**Files:**
- Create: `crates/app/src/resources/{vector_stores.rs, storage_meter.rs}`
- Modify: `crates/api-http/src/resources.rs`、`crates/app/src/inference/mod.rs`（vector store search 为 Call 形态）
- Test: `tests/test_suite/suite/app/resources/{vector_stores.rs, storage_meter.rs}`

**Interfaces:**
- Consumes: Task 12、13；P2 `BillingRepo::accrue`、`OperationRole::StorageAccrual`、`ChargePolicy`。
- Produces：`VectorStoresEndpoint: ResourceEndpoint`（单 deployment，`/v1/vector_stores[...]`、`/v1/indexes`）、`VectorStoreFilesEndpoint`（父资源 vector_store，引用的 file 必须在同 deployment 上有绑定，否则经网关流式复制，仅当 file 仍有 active 绑定可读取）、`VectorStoreSearchEndpoint: CallEndpoint`（`SearchQueries` 加查询 embedding tokens，网关托管型向量库）。`StorageMeter`（每日 leader 任务）：对每个 `active` 资源读取 provider 报告的大小（vector store `usage_bytes`，读不到取网关记录的 `bytes`），按 UTC 日写一笔 `accrue`，`request_id = storage:{resource_id}:{date}`，结算依据 `ContractEstimated`，不做硬预算检查，越过硬限额后阻止该作用域的新准入并告警。价格字段 `vector_store_cost_per_gb_per_day`、`file_search_cost_per_gb_per_day`。

- [x] **Step 1: 写失败测试**：`vector_store_lives_on_single_deployment_and_is_not_replicated`、`vector_store_file_without_binding_on_same_deployment_streams_a_copy_from_active_source`、`vector_store_file_import_state_refreshes_on_get_and_is_not_billed`、`vector_store_search_bills_queries_and_embedding_tokens`、`storage_meter_accrues_once_per_resource_per_utc_day`（重复运行幂等，改坏版本：request_id 含时间戳必须失败）、`storage_meter_accrual_over_hard_limit_is_recorded_not_refused_and_blocks_new_admission`、`storage_meter_falls_back_to_recorded_bytes`、`storage_accrual_is_settled_on_the_ledger_not_only_logged`、`vector_store_visibility_follows_resource_rule`。
- [x] **Step 2: CP 红灯。**
- [x] **Step 3: 实现 vector stores 与 files 的 ResourceEndpoint 与 search 的 CallEndpoint。**
- [x] **Step 4: 实现 `StorageMeter`**，登记 `JobName`（server 装配在 Task 27）。
- [x] **Step 5: 过滤测试** `cargo test --profile release-fast --test test_suite vector_stores storage_meter`，期望 PASS。
- [x] **Step 6: 提交** `feat(resources): vector stores, vector store files and daily storage metering`。

### Task 15: assistants、threads、messages、containers、evals、skills（§8.18.3 C 表，A.2-g08、Skills 的网关侧资源规则）

**Files:**
- Create: `crates/app/src/resources/misc.rs`（适配器见 Task 21e）
- Modify: `crates/api-http/src/resources.rs`
- Test: `tests/test_suite/suite/app/resources/misc.rs`

**Interfaces:**
- Consumes: Task 12。
- Produces：`AssistantsEndpoint`、`ThreadsEndpoint`、`MessagesEndpoint`（thread 与其 assistant 必须同 deployment，thread_message 的父资源为 thread）、`ContainersEndpoint`（创建按 `CodeInterpreterSessions` 计价，以 Call 规则准入与结算，创建成功 A，失败 Z，经 `SettleEffect::ActivateResource`）、`ContainerFilesEndpoint`、`EvalsEndpoint`（含 `eval_run` 子资源 GET/DELETE，随父 `eval` 的绑定放置，模型取自 header `x-litellm-model` 优先于 query `model` 优先于 body `model`，状态字面量以 provider 为准不改写）、`SkillsEndpoint`（单 deployment，Anthropic，两类 skill 统一按 §8.18.7.4 校验，托管类沿用"不存在与跨租户同一 404"）。作业类查询（`GET /v1/batches[/{id}]`、`/v1/fine_tuning/jobs[/{id}]`、`/v1/videos[/{id}]`、`/v1/videos/{id}/content`、`/v1beta/interactions/{id}`）由 Task 16 的 `AsyncJobService` 经同一 Resource 查询路径提供，本任务不重复。

- [x] **Step 1: 写失败测试**：`thread_and_assistant_must_share_a_deployment`、`container_create_settles_a_ledger_operation_and_activates_resource_in_one_transaction`（失败 attempt 为 ProvenZero 时资源不 `active`）、`container_files_follow_parent_binding`、`eval_model_precedence_header_then_query_then_body`、`eval_run_visibility_follows_parent_eval`（旧系统缺所有权校验的收紧）、`eval_status_literals_are_passed_through_unchanged`、`skill_visibility_same_404_for_missing_and_foreign`、`assistants_rpm_only_no_operation`、`legacy_per_provider_alias_routes_resolve_to_same_handler`。
- [x] **Step 2: CP 红灯。**
- [x] **Step 3: 实现各 `ResourceEndpoint` 并注册路由。**
- [x] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite resources::misc`，期望 PASS。
- [x] **Step 5: 提交** `feat(resources): assistants, threads, containers, evals and skills`。

---

## Part A：AsyncJob 形态（§8.18.6）

### Task 16: AsyncJob 框架：`accept_async`、轮询、围栏、取消、时限与证据（§8.18.6.1–§8.18.6.3、§8.18.6.5–§8.18.6.7）

**Files:**
- Create: `crates/domain/src/jobs/{backoff.rs, deadline.rs, billing.rs}`、`crates/ports/src/async_jobs.rs`、`crates/infra-postgres/{src/async_jobs.rs, src/billing/async_jobs.rs}`（`ports/src/jobs.rs` 与 `infra-postgres/src/jobs.rs` 已被 P2 的 leader 任务占用，不复用）、`crates/app/src/jobs/{async_jobs.rs, poll.rs}`、`crates/api-http/src/jobs.rs`
- Modify: `crates/ports/src/billing.rs`（`accept_async`、`SettleEffect::FinishAsyncJob`）、`crates/infra-postgres/src/billing/settle.rs`、`crates/app/src/jobs/mod.rs`
- Test: `tests/test_suite/suite/domain/jobs/*.rs`、`tests/test_suite/suite/infra_postgres/async_jobs.rs`、`tests/test_suite/suite/app/jobs/async_jobs.rs`

**Interfaces:**
- Consumes: Task 1、6、12（`SettleEffect` 追加变体 `FinishAsyncJob`；账本维度：`billing_operations.async_job_id` 引用 `async_jobs.internal_id`，对外作业 id 是 text `job_id`；`PipelineServices<A>` 新增 `jobs: Arc<AsyncJobService>`，由本任务添加）；P0 `AsyncJobState`、`AsyncJobEvent`、operation 迁移（`AsyncJobAccepted`、`AsyncCancelRequested`、`AsyncJobFinished`、`AsyncJobTimeout`、`AsyncJobLost`、`SubmitEvidence`）与 `Fencing::PollGeneration`；P2 `BillingRepo::submit_evidence`。
- Produces：`BillingRepo::accept_async(&self, op: OperationId, job: NewAsyncJob, lease: Lease) -> impl Future<Output = Result<AsyncJobId, BillingError>> + Send`（同一事务 operation `dispatched → async_pending` 与 `async_jobs` 插入，`provider_job_ref` 加密，提交后才向客户端返回作业对象）；`SettleEffect::FinishAsyncJob { job_id, poll_generation, status, derived: Vec<NewManagedResource> }`（结算事务内锁 `async_jobs` 行与 operation，generation 不匹配回滚）；`JobEndpoint`（trait，设计 §8.18.1 形态四：`KIND`、`bound`、`submit`、`poll`、`cancel`、`finalize`、`max_duration`）与 `JobPoll`、`JobTerminal`；`AsyncJobService::{create, get, cancel}`；`AsyncJobPoller`（每实例本地循环，不选主，`SELECT … FOR UPDATE SKIP LOCKED LIMIT n` 领取，领取时 `poll_generation += 1`、`poll_owner`、`poll_lease_until = now() + poll_lease`（默认 2 分钟）；所有写入带 `WHERE poll_generation = $mine`）。domain：`backoff::next(kind, attempt) -> Duration`（初始 30s，上限 batch 10 分钟、video 30s 到 2 分钟、fine-tune 10 分钟）、`deadline::at(kind, accepted_at, completion_window) -> Timestamp`（batch = `completion_window + 24h`、fine-tune 7 天、video 6 小时、eval runs 24 小时、assistants runs 1 小时、interactions 24 小时）、`billing::terminal_to_event(JobTerminal, basis: SettlementBasis) -> BillingEvent`、`timed_out` 作业每 6 小时继续低频轮询。取消：`POST …/cancel` 设 `cancel_requested_at`（幂等），由当前或下一个轮询者调用 provider cancel，立即返回 `cancelling`，已终态返回 409 `job_not_cancellable`，取消不释放预占。提交阶段：`submit` 返回明确拒绝按契约表 Z，超时或连接中断 U 且不自动重试。provider webhook 只作唤醒信号。GET 在资源侧看到终态时把 `next_poll_at` 设为 now，不在请求线程内结算。轮询的上游调用用作业所属 deployment 的凭证，401/403 计入 `last_error` 并告警，不改变计费状态。

- [x] **Step 1: 写失败测试**：domain：`backoff_caps_per_kind`、`deadline_per_kind_table`、`terminal_maps_to_operation_event`。infra/app（真实 PG，`StubJobs`）：`operation_enters_async_pending_only_after_accept_async_commit`（失败注入在事务提交前，operation 仍为 dispatched，由普通恢复转 uncertain 且证据记录已知 `provider_job_ref`）、`submit_timeout_is_unknown_and_never_retried`、`two_instances_claim_disjoint_jobs`、`stale_poll_generation_write_is_rejected`（Review Focus 2，旧持有者迟到的状态推进与结算均被拒，改坏版本：不带 generation 条件必须失败）、`finalize_failure_retries_inside_deadline`、`cancel_keeps_reservation_until_finalize`（Review Focus 2，finalize 后释放差额）、`cancel_on_terminal_job_is_409_job_not_cancellable`、`cancel_is_idempotent_and_does_not_wait_for_provider`、`deadline_marks_timed_out_and_operation_uncertain`、`timed_out_job_still_polled_every_6h_and_late_usage_settles_via_submit_evidence`、`provider_not_found_marks_lost_and_uncertain`、`get_seeing_terminal_only_wakes_the_poller`、`credential_401_records_last_error_without_changing_billing_state`、`webhook_only_wakes_never_settles`、`derived_resources_register_in_finish_transaction`、`provider_job_ref_never_in_debug_or_logs`、`job_visibility_follows_resource_rule`。
- [x] **Step 2: CP 红灯。**
- [x] **Step 3: 实现 domain 三个模块、`accept_async`、`FinishAsyncJob`、repo。**
- [x] **Step 4: 实现 `AsyncJobService`、`AsyncJobPoller` 与作业查询路由。**
- [x] **Step 5: `xtask sqlx-prepare`，过滤测试** `cargo test --profile release-fast --test test_suite jobs::`，期望 PASS。
- [x] **Step 6: 提交** `feat(jobs): async job framework with fenced polling, cancel and deadline handling`。

### Task 17: batches（provider 执行）与 batch 限流（§8.18.3 D 表、§8.18.6.4、A.3.3.1 D-BT1、D-BT2、A.3.3 batch_rate_limiter、batch_enqueued_tokens）

**Files:**
- Create: `crates/app/src/jobs/batches.rs`
- Modify: `crates/app/src/admission/mod.rs`、`crates/domain/src/limits/scope.rs`（`ScopeKind::EnqueuedTokens`，持久化名 `enqueued_tokens`，同步所有对 `ScopeKind` 的穷尽 match 与 `persisted_names!`）、`crates/ports/src/{billing.rs, limits.rs}`、`crates/infra-postgres/src/billing/`、`crates/infra-redis/src/`（整批计入）、`crates/api-http/src/jobs.rs`（适配器见 Task 21c）
- Test: `tests/test_suite/suite/app/jobs/batches.rs`

**Interfaces:**
- Consumes: Task 6（`AdmitEffect`、`SettleEffect`）、13（`batch_input_bounds`）、16；核对结论：P2 **没有**交付 `enqueued_tokens` 作用域（`ScopeKind` 无此变体，`enqueued` 在 crates 与 scripts 零命中），本任务补建它与 Task 1 的 `enqueued_token_reservations` 表，并在 Task 29 回写路线图与设计 A.3.3.1 对 P2 的错误表述。tpd 原语以代码为准（Step 3 先读 `ports::limits` 与 `infra-redis` 的限流入口）。
- Produces：`BatchesEndpoint: JobEndpoint`（`POST /v1/batches`、`POST /v1/batches/{id}/cancel`、`GET /v1/batches[/{id}]`）。创建：读取 `batch_input_bounds` 并计算金额上界（上界是准入的输入，所以不能由准入事务产出：先做一次只读查询取得并记录 `bounds_digest`，随后在准入事务内以 `AdmitEffect::VerifyBatchBounds { file_id, expected }` 复核该行未变，不增加提交次数，见 OD-13），用当次 `price_version` 的 `*_batches` 价格档（缺失按标准价并记 `price_tier_fallback`）计算金额上界，硬预算事务预占；没有 `batch_input_bounds` 时硬预算作用域拒绝建批，软预算按行数乘模型最大上下文保守预占；Redis tpm、tpd 按数量上界一次性整批计入（新增 `RateLimiter::consume_batch(scopes, tokens: u64)`，infra-redis 复用同一 Lua 脚本，一次往返，签名以 Step 3 读到的现有限流入口为准），`enqueued_tokens` 作为 PG 数量额度与金额预算并列：创建时 `AdmitEffect::ReserveEnqueued`（写 `enqueued_token_reservations`，超额度 429 `rate_limit_type=tokens`，作用域 `enqueued_tokens`），**终态时同一结算事务经 `SettleEffect::ReleaseEnqueued` 按实际行数释放差额（含 expired，D-BT2）**；tpd 取 §8.2 的 UTC 日历日，逐行模型授权失败 403。终态结算：读取 output file 与 error file 逐行求和，completed、cancelled、expired 均 A，`failed`（校验失败无输出行）Z。provider output file 在 finalize 登记为派生托管资源（单绑定，`parent_id` 为作业）。

- [x] **Step 1: 写失败测试**：`create_reserves_batch_price_tier_bound_from_stored_bounds`、`create_without_bounds_is_refused_under_hard_budget_and_conservative_under_soft`、`create_without_stored_bounds_for_foreign_uploaded_file`、`price_tier_fallback_is_recorded_when_batch_price_missing`、`d_bt1_batch_over_tpd_is_429_tokens_tpd`（文件 100 行总 token 50k，key tpd 40k）、`d_bt2_expired_batch_releases_enqueued_tokens_in_settlement_transaction`、`terminal_difference_is_released_after_finalize`、`failed_validation_batch_is_proven_zero`、`cancelled_partial_lines_settle_authoritative`、`line_model_without_grant_is_403`、`output_file_is_registered_as_derived_resource_with_inherited_owner`、`price_version_is_fixed_at_creation`（创建后改覆盖价不影响结算，沿用路线图 Review Focus）。live：`e2e::p4_batches_live::openai_roundtrip`（skip）。
- [x] **Step 2: CP 红灯。**
- [x] **Step 3: 实现 `BatchesEndpoint` 与限流接线**，admission 增加 batch 数量上界的一次性计入入口。
- [x] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite jobs::batches`，期望 PASS。
- [x] **Step 5: 提交** `feat(jobs): provider-executed batches with stored input bounds and enqueued-token release`。

### Task 18: batches（网关执行）与分片准入（§8.18.3 D 表第二行、§8.18.0 网关自执行 batch）

**Files:**
- Create: `crates/app/src/jobs/executed_batch.rs`
- Modify: `crates/app/src/jobs/batches.rs`
- Test: `tests/test_suite/suite/app/jobs/executed_batch.rs`

**Interfaces:**
- Consumes: Task 16、17；P3 `CallPipeline`、`fanout`（part 机制）、`part_concurrency`；P3 embeddings 的"2+1"事务形态（`app::inference::embeddings`、`fanout.rs`）。
- Produces：`ExecutedBatchRunner`：deployment 无 batch 能力时，每行一个 part operation（`part_index` = 行号），行内调用走 `CallPipeline` 的 chat、embeddings、responses 端点，行结果写入网关生成的 output file（派生托管资源）。**分片准入（实现裁定，设计只写"创建时一个准入事务批量预占"，50,000 行单事务不现实，见 OD-12）**：行数不超过 `executed_batch_shard`（默认 1000）时一个准入事务，超过时按分片顺序各一个准入事务加一个 dispatch 事务，父记录（零费用）在分片 0；任一分片准入失败（含硬预算不足）则对此前全部分片执行 `abort_before_dispatch` 并整体失败，因此对客户端仍是全有或全无；每个分片的 part 按 Call 规则独立结算，同分片已终态的 part 合并为一个结算事务（沿用 embeddings 的"2+1"口径，而不是每行一个事务）。作业 operation 本身为零费用父记录，最后结算。

- [x] **Step 1: 写失败测试**：`small_batch_admits_every_line_in_one_transaction`、`fifty_thousand_lines_admit_in_bounded_shards`（50,000 行，准入事务数为 `ceil(50000 / shard)`，每个事务的 operation 数不超过分片大小）、`shard_budget_failure_releases_earlier_shards`（改坏版本：不回收前序分片必须失败）、`each_line_settles_independently_and_failed_line_does_not_stop_others`、`finished_parts_of_a_shard_settle_in_one_transaction`、`parent_operation_is_zero_cost_and_settles_last`、`runner_loss_leaves_unfinished_parts_uncertain`、`line_authorisation_is_per_line`、`output_file_contains_one_result_per_line_in_custom_id_order`、`cancel_stops_remaining_lines_and_releases_their_reservations`。
- [x] **Step 2: CP 红灯。**
- [x] **Step 3: 实现 `ExecutedBatchRunner`**，执行体在 `TaskTracker` 任务内，所有退出收敛到唯一结算出口。
- [x] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite executed_batch`，期望 PASS。
- [x] **Step 5: 提交** `feat(jobs): gateway-executed batches as sharded fan-out parts`。

### Task 19: fine-tuning 与 video（含 `failed_job_billing`）（§8.18.3 D 表，P0-R 转来项）

**Files:**
- Create: `crates/app/src/jobs/{fine_tuning.rs, video.rs}`
- Modify: `crates/domain/src/jobs/billing.rs`（`failed_job_billing` 的结算映射；字段本身由 Task 4b 加入 `DeploymentParams`）
- Test: `tests/test_suite/suite/app/jobs/{fine_tuning.rs, video.rs}`、`tests/test_suite/suite/domain/jobs/failed_job_billing.rs`

**Interfaces:**
- Consumes: Task 4b、16、12；P2 价格覆盖（`domain::cost::version`、`price_override_versions`，覆盖价字段 `training_cost_per_token` 经 `ServiceUnit::TrainingTokens` 计量，`domain::cost::meter` 已注明"目录无此字段、只由覆盖价定价"，无需新增类型）。
- Produces：消费 Task 4b 的 `DeploymentParams.failed_job_billing`（默认 `Charged`，视频类 deployment 必须显式声明，缺省时在 `VideoEndpoint` 派发前报配置错误）；`FineTuningEndpoint: JobEndpoint`（上界 `训练文件 token 上界 × n_epochs`，`auto` 取 provider 声明最大 epoch，`TrainingTokens` 价格取覆盖价 `training_cost_per_token`，目录无此字段，缺覆盖价时 `Unboundable`；succeeded A，cancelled 以 provider 报告的 `trained_tokens` A，缺失按已完成 epoch 比例乘上界 P，failed 未开始训练 Z，结果模型登记为派生资源，不沿用旧 premium 门槛）、`VideoEndpoint: JobEndpoint`（create、remix、edits、extensions、characters，上界 = 请求 `seconds` × 分辨率单价，未给取模型最大时长，completed 按实际 `seconds` A，failed 按 `failed_job_billing`：`Charged` 为 A、`Free` 为 Z，content 作为派生资源）。

- [x] **Step 1: 写失败测试**：`failed_job_billing_defaults_to_charged_and_parses_both_values`、`video_failed_charged_settles_authoritative_at_creation_price`（对等旧系统"创建时一次性计价"）、`video_failed_free_settles_proven_zero`（两种取值各一用例，路线图 P0-R 转来项）、`video_deployment_without_declaration_is_a_config_error`、`video_bound_uses_model_max_when_seconds_absent`、`fine_tune_bound_is_tokens_times_epochs_and_auto_uses_provider_max`、`fine_tune_without_override_price_is_unboundable_402`、`fine_tune_cancelled_without_trained_tokens_settles_partial_by_epochs`、`fine_tune_failed_before_training_is_proven_zero`、`fine_tune_result_model_registered_as_derived_resource`、`fine_tune_is_not_license_gated`（核心能力，不调 Gate）。live：`e2e::p4_jobs_live::{video_openai, fine_tune_openai}`（skip，计费条款由运维配置，不内置契约表）。
- [x] **Step 2: CP 红灯。**
- [x] **Step 3: 实现 `DeploymentParams` 字段、两个 `JobEndpoint` 与路由。**
- [x] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite jobs::fine_tuning jobs::video failed_job_billing`，期望 PASS。
- [x] **Step 5: 提交** `feat(jobs): fine-tuning and video jobs with configurable failed-job billing`。
- [x] **回写 2026-12-06（[用户裁定 2026-12-06：ruling 76]，车道 config-deps）**：`failed_job_billing` 没有默认值；上文"默认 `Charged`"与"`VideoEndpoint` 派发前报配置错误"作废。视频类 deployment（精确组：模型在目录或覆盖价里有视频秒数价格；通配组：适配器提供视频端口）未声明时在写入处拒绝：管理 API 422 `validation_failed`（`params.failed_job_billing`），seed 由 `check-config --seed` 与启动以退出码 2 拒绝（seed 新增 `failed_job_billing` 键）；请求时的 500 路径删除。测试 `domain::router::p4_params::video_deployment_without_failed_job_billing_is_refused_and_any_other_passes`、`app::admin::models_admin::video_deployment_without_failed_job_billing_is_validation_error`、`http_identity::admin_models::video_deployment_without_failed_job_billing_is_refused_on_create_and_patch`、`app::seed::seed_video_deployment_without_failed_job_billing_is_refused`、`server::seed::{check_config_refuses_seed_video_deployment_without_failed_job_billing, seed_video_deployment_without_failed_job_billing_refuses_to_start}`。

### Task 20: eval runs、assistants runs 与 interactions（§8.18.3 D 表末四行、A.2-g04 的 interactions）

**Files:**
- Create: `crates/app/src/jobs/runs.rs`、`crates/app/src/inference/interactions.rs`
- Modify: `crates/api-http/src/jobs.rs`
- Test: `tests/test_suite/suite/app/jobs/runs.rs`、`tests/test_suite/suite/app/inference/interactions.rs`

**Interfaces:**
- Consumes: Task 16、15。
- Produces：`EvalRunsEndpoint: JobEndpoint`（上界 = 数据源行数 × 被测模型 `max_completion_tokens` + 输入上界，无法界定时硬预算拒绝，终态 `canceled` 与 `cancelled` 均识别，failed 有 usage 则 A 否则 Z）、`AssistantsRunsEndpoint: JobEndpoint`（非流式，上界 = thread 上下文容量上界 + `max_completion_tokens`，必须下发，未设置时硬预算拒绝，`requires_action` 为阶段性终态：先按当时 usage 结算本 operation，`submit_tool_outputs` 开启新 operation `part_index + 1`，`stream=true` 走 Call 形态流式）、`InteractionsEndpoint: CallEndpoint`（`POST /v1beta/interactions` 同步与流式，`background=false`）与 `InteractionsBackground: JobEndpoint`（`background=true`，agent 型 interaction 用 deployment 声明的最大费用上界，终态含 `requires_action` 读 usage A，`GET/DELETE /v1beta/interactions/{id}` 不计费）。

- [x] **Step 1: 写失败测试**：`eval_run_bound_unboundable_under_hard_budget_when_rows_unknown`、`eval_run_canceled_and_cancelled_literals_both_settle_authoritative`、`assistants_run_without_max_completion_tokens_is_refused_under_hard_budget`、`requires_action_settles_phase_then_submit_tool_outputs_opens_next_operation`、`assistants_run_stream_true_uses_call_shape_and_settles_partial_on_disconnect`、`interactions_sync_stream_bills_like_chat`、`interactions_background_agent_uses_declared_max_cost_bound`、`interactions_get_and_delete_are_not_billed`、`interactions_background_requires_action_is_terminal_with_usage`。
- [x] **Step 2: CP 红灯。**
- [x] **Step 3: 实现三个端点与路由。**
- [x] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite jobs::runs interactions`，期望 PASS。
- [x] **Step 5: 提交** `feat(jobs): eval runs, assistants runs and interactions`。

---

## Part A：Call 形态其余族与附属框架

### Task 21: images、audio、moderations、rerank、OCR 与 audio_speech 桥接（§8.18.3 A 表、§7.5.4，A.2-g01 的 moderations/rerank、g05 的 images/audio/OCR）

**Files:**
- Create: `crates/app/src/inference/{images.rs, audio.rs, moderations.rs, rerank.rs, ocr.rs}`、`crates/app/src/bridge/audio_speech.rs`（适配器见 Task 21d）
- Modify: `crates/api-http/src/inference.rs`、`crates/app/src/bridge/mod.rs`
- Test: `tests/test_suite/suite/app/inference/{images.rs, audio.rs, rerank_ocr.rs, moderations.rs}`、`tests/test_suite/suite/app/bridge/audio_speech.rs`

**Interfaces:**
- Consumes: Task 2、4、13（multipart 流式）；P3 `CallEndpoint`、`CostBoundProvider`、`UpperBound`。
- Produces：各族 `CallEndpoint`，费用上界与结算依据逐行取 §8.18.3 A 表：images（`n × 单价(size, quality)`，`size=auto` 或 quality 缺省取价格表最大档，token 计价按适配器"尺寸×质量→输出 token"表，`partial_images` 逐张加计，流式中断按已交付 partial 数 P）、audio 转写与翻译（时长取容器头 wav/flac/mp3/ogg/m4a/webm，无法解析时字节数 ÷ 8 kbps 且不超过 provider 声明最大时长，输出上界按"每秒最大转写 token"，中断输入按完整时长 P）、speech（字符数精确，`audio_out` 上界 = 字符数 × 适配器声明"每字符最大音频 token"，首字节为提交点，二进制 chunked 或 `stream_format=sse`）、moderations（tokens 输入上界加 `requests`）、rerank（Cohere search unit = `ceil(documents / 100)`，A 取 `meta.billed_units.search_units`）、OCR（请求给出 `pages` 精确，PDF 内联解析页数，URL 文档按 `max_pages_per_request`，URL 经 `UrlPolicy` 抓取且受 50 MiB 限制）。§7.5.4：`bridge::audio_speech::{request(&speech::SpeechRequest, &ChatCaps) -> Result<(chat::Request, LossyReport), BridgeError>}`（`input` 到 user 文本，`voice` 到 `audio.voice`，`response_format` 到 `audio.format` 仅 wav/mp3/pcm16，其他 `Unsupported`，`speed` `Unsupported`，计费按 chat 的音频输出 token）；images、audio_transcriptions、embeddings、rerank、ocr、video 不桥接，只走原生端口，候选过滤剔除无端口的 deployment。

- [x] **Step 1: 写失败测试**：`image_bound_uses_largest_tier_for_size_auto`（改坏版本：取小档必须失败）、`image_token_priced_partial_images_each_add_output_tokens`、`image_stream_cut_settles_partial_by_delivered_partials`、`transcription_duration_from_container_header_for_all_six_formats`、`transcription_unparseable_falls_back_to_bytes_over_8kbps_capped_by_provider_max`、`speech_bound_uses_declared_audio_tokens_per_character`、`speech_first_byte_is_commit_point_and_interrupt_settles_partial`、`rerank_search_units_ceil_per_100_documents`、`ocr_pages_exact_when_given_else_parsed_else_max_pages`、`ocr_url_document_goes_through_url_policy`（内网 URL 拒绝）、`moderations_zero_priced_still_creates_operation`、`audio_speech_bridge_maps_fields_and_rejects_speed_and_unsupported_format`、`no_bridge_for_images_transcriptions_embeddings_rerank_ocr_video`（相应请求只路由到有原生端口的 deployment，否则 400 能力不可用，改坏版本：偷偷桥接必须失败）、`image_edit_variation_input_bounds_per_size`。live：`e2e::p4_media_live::*`（skip）。
- [x] **Step 2: CP 红灯。**
- [x] **Step 3: 实现各 `CallEndpoint`、`audio_speech` 桥接与 openai 适配器端口**，路由加入 `api-http`（含 Azure 部署路径别名 `/openai/deployments/{m}/images/generations`）。
- [x] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite inference::images inference::audio rerank_ocr moderations audio_speech`，期望 PASS。
- [x] **Step 5: 提交** `feat(inference): images, audio, moderations, rerank and ocr call endpoints`。

### Task 22: Gemini 原生、countTokens 与 `/utils/*`（§8.18.3 A 表 generateContent 与 countTokens 行、A.2-g04、g10、A.4.1）

**Files:**
- Create: `crates/app/src/inference/{gemini_native.rs, utils.rs}`（适配器见 Task 21e）
- Modify: `crates/api-http/src/inference.rs`
- Test: `tests/test_suite/suite/app/inference/{gemini_native.rs, utils.rs}`

**Interfaces:**
- Consumes: Task 2、4；P3 B8 桥接（generateContent ↔ chat 一跳）、`CountTokensProvider`。
- Produces：`GenerateContentEndpoint: CallEndpoint`（`POST /v1beta/models/{m}:generateContent` 与 `:streamGenerateContent`，不提供其他前缀别名，原生 `GeminiGenerateProvider` 或经 B8 一跳桥接，`maxOutputTokens` 必须下发，流式按 `alt=sse` 或 JSON 数组，提交点为首个含 `parts` 的 candidate，`server_tool_calls{google_search, google_maps}` 计量）、`GeminiCountTokensEndpoint`（不建 operation，只计 rpm）、utils：`GET /utils/model_info`、`GET /utils/supported_openai_params`、`POST /utils/token_counter`、`POST /utils/transform_request`（均需推理 key，不对外泄漏 deployment 的上游 URL 与凭证）。

- [x] **Step 1: 写失败测试**：`generate_content_native_and_bridged_bill_like_chat`、`generate_content_downstream_max_output_tokens_is_always_sent`、`stream_generate_content_commit_point_is_first_candidate_with_parts`、`stream_alt_sse_and_json_array_both_commit_correctly`、`gemini_count_tokens_creates_no_operation_only_rpm`、`server_tool_calls_are_metered_separately`、`utils_model_info_hides_upstream_url_and_credentials`、`utils_transform_request_requires_inference_key`、`utils_token_counter_uses_capability_tokenizer_and_marks_estimated`。live：`e2e::p4_gemini_live::*`（skip）。
- [x] **Step 2: CP 红灯。**
- [x] **Step 3: 实现端点与路由。**
- [x] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite gemini_native utils`，期望 PASS。
- [x] **Step 5: 提交** `feat(inference): gemini native endpoints, count tokens and utils`。

### Task 21b–21e: OD-1 参考适配器（新写，各自独立评审）

OD-1 已裁定 P4 在 OpenAI 线格式上实现全部新端口。核对代码：`infra-providers-openai`、`infra-providers-google`、`infra-providers-anthropic` 的 `lib.rs` 各只有 3 行，其下没有任何实现文件（`ls infra-providers-openai/src` 只有 `lib.rs`），现有 Responses 适配器在 `infra-providers-compat/src/adapter.rs`（`impl ResponsesProvider for CompatAdapter`）。因此这不是"在已有文件上补端口"，而是新写约 13 个适配器端口。估算与拆分如下，四个任务各 1 至 2 个提交，依赖 Task 4 的端口 trait 与对应端点任务。适配器测试只验证**请求构造**（URL、头、体形态、凭证注入、`base_url` 覆盖 D23、`proven_zero_statuses`、错误分类），请求由本项目编写，不断言 provider 响应字节；响应解析与计费真实性的验收一律是 live 欠账（E-LIVE-1）。

共同 Files 规则：每个适配器在其 crate 内新建 `src/<family>.rs`，`lib.rs` 加法式注册（`ProviderPorts` 对应字段），`crates/server/src/providers.rs` 的注册由 Task 27 统一装配，本任务不改 server。共同 Interfaces：实现 Task 4 对应的端口 trait，Consumes `litellm-protocol` 的 Task 2、3 类型与 `infra-providers-core` 的传输、重试、错误分类、流帧辅助。共同步骤：Step 1 写适配器请求构造测试并确认 CP 红灯，Step 2 实现，Step 3 过滤测试，Step 4 提交。

**Task 21b: openai 与 azure 的 Responses 流与 Realtime**（依赖 Task 7、10、11）
- Files: Modify `crates/infra-providers-compat/src/adapter.rs`（Responses 现有实现按 Task 7 加 `store=false` 之外不再改动，本任务只核对）；Create `crates/infra-providers-openai/src/{responses.rs, realtime.rs}`、`crates/infra-http/src/ws.rs` 的客户端握手部分（Task 10 已建则 Modify）。P3 Part B 的 Task 34（阻塞于 provider 凭证，尚未开工）计划创建 `infra-providers-openai/src/{chat.rs, responses.rs, embeddings.rs, azure.rs}`，且 compat 适配器已实现 Responses。Step 2 先核对：Task 34 未合入时本任务只新建 `realtime.rs`，不在 openai crate 重复写 Responses（SSOT），Task 34 合入后 `responses.rs` 已存在则不动。
- Test: `tests/test_suite/suite/infra_providers/openai_responses_realtime.rs`：`realtime_connect_builds_ws_url_headers_and_model_query`、`realtime_connect_respects_base_url_override`、`azure_realtime_uses_deployment_path_and_api_key_header`、`realtime_session_update_disables_auto_reply_when_asked`（`turn_detection.create_response=false`）、`realtime_auth_header_is_not_logged`。live：`e2e::p4_openai_live::{realtime_roundtrip, responses_stream}`（skip）。
- 提交 `feat(openai): realtime and azure responses adapters`。

**Task 21c: openai 的 files、batches、fine-tuning、vector stores**（依赖 Task 12、13、14、16、17、19）
- Files: Create `crates/infra-providers-openai/src/{files.rs, batches.rs, fine_tuning.rs, vector_stores.rs}`。
- Test: `tests/test_suite/suite/infra_providers/openai_resources.rs`：`files_create_streams_multipart_with_boundary_and_purpose`、`files_content_download_streams_without_buffering`、`batches_submit_builds_input_file_id_endpoint_and_window`、`batches_poll_maps_status_literals_to_job_poll`、`batches_finalize_reads_output_and_error_files_line_by_line`、`fine_tuning_submit_builds_hyperparameters_and_cancel`、`vector_store_create_and_search_build_expected_requests`、`delete_404_is_reported_as_already_deleted`、`proven_zero_statuses_declared_per_family`。live：`e2e::p4_openai_live::{files_batch_roundtrip, fine_tune_roundtrip}`（skip）。
- 提交 `feat(openai): files, batches, fine-tuning and vector store adapters`。

**Task 21d: openai 的 images、audio、moderations、video**（依赖 Task 21、19）
- Files: Create `crates/infra-providers-openai/src/{images.rs, audio.rs, moderations.rs, video.rs}`。
- Test: `tests/test_suite/suite/infra_providers/openai_media.rs`：`images_generate_edit_variation_build_requests_with_multipart_for_edit`、`audio_transcribe_builds_multipart_and_stream_flag`、`audio_speech_returns_byte_stream_with_first_byte_marker`、`moderations_builds_input_array`、`video_submit_poll_and_content_build_expected_requests`、`image_stream_partial_events_are_framed_as_sse`。live：`e2e::p4_openai_live::{images, audio, video}`（skip）。rerank 与 OCR 在 P4 没有参考适配器（它们的 provider 是 cohere、mistral 等，归 P5），其端点由类型化桩验证。
- 提交 `feat(openai): images, audio, moderations and video adapters`。

**Task 21e: openai 的 assistants、containers、evals，google 的 generateContent 与 Live，anthropic 的 skills**（依赖 Task 15、20、22、11）
- Files: Create `crates/infra-providers-openai/src/{assistants.rs, containers.rs, evals.rs}`、`crates/infra-providers-google/src/{native.rs, live.rs}`、`crates/infra-providers-anthropic/src/skills.rs`。
- Test: `tests/test_suite/suite/infra_providers/p4_native.rs`：`assistants_threads_runs_build_expected_requests`、`containers_create_and_files_build_expected_requests`、`evals_and_eval_runs_build_expected_requests_and_pass_status_literals`、`gemini_generate_content_builds_model_path_and_alt_sse`、`gemini_live_connect_builds_ws_url_and_auth`、`skills_create_get_delete_build_expected_requests`。live：`e2e::p4_native_live::*`（skip）。
- 提交 `feat(providers): assistants, containers, evals, gemini native, live and skills adapters`。

### Task 23: 附属子调用框架（§8.18.8，§8.18.1 `AdmissionBatch` 的 slot 与角色）

**Files:**
- Create: `crates/app/src/inference/attached.rs`
- Modify: `crates/app/src/inference/{pipeline.rs, attempt.rs, settle.rs, mod.rs}`、`crates/app/src/admission/mod.rs`
- Test: `tests/test_suite/suite/app/inference/attached.rs`

**Interfaces:**
- Consumes：真实现状：`CallPlan` 已有 `ops: Vec<PlannedOp>`（`PlannedOp { key, role: OperationRole, parent, origin, resource, contract, charge, bound }`，注释已写明"主调用、附属 operation、fan-out part"），P2 的 `OperationRole::Attached(AttachedRole)`、`ChargePolicy::{Billable, MeteredOnly}`，未调用的附属以 `BillingEvent::SettleNotInvoked`（`CallEnd::NotInvoked`）结算。
- Produces：**不新增 `CallPlan.attached` 字段**，附属项通过 `CallPlan.ops` 里 `role = Attached(..)` 的 `PlannedOp` 表达。`inference::attached::{AttachedPlan { items: Vec<AttachedItem { role: AttachedRole, slot: Slot, bound: UpperBound, charge: ChargePolicy, phase: Phase { Pre, During, Post } }> }, expand(plan: &AttachedPlan, main: &PlannedOp) -> Vec<PlannedOp>}`：`AttachedPlan` 在步骤 2 冻结（slot 按挂载顺序与固定角色顺序确定，重放同一请求得到同一 slot），`expand` 生成追加到 `CallPlan.ops` 的 `PlannedOp`；`phase` 不进 `PlannedOp`，由管道的 `Frozen` 保存，用于决定哪个 dispatch 事务派发（Pre 在独立 dispatch 事务，During 与 Post 与主调用同一 dispatch 事务）。规则：主调用与全部附属在一个准入事务建立并预占；未实际调用的已派发附属在最终结算中以 `SettleNotInvoked` 结算（证据"进程内确认未调用"），崩溃时与主调用一起 uncertain；pre_call 改写后重新界定，变大执行 `rebound`，硬预算不足 402 且已执行的附属照常结算；全部结算在同一事务各产生 UsageEvent（`role`、`parent_operation_id`）；`MeteredOnly` 记录但不计入预算账户；guardrail 计入 `(guardrail, guardrail_id)`，智能路由与语义缓存 embedding 计入其 embedding 模型组而非主调用模型组。运行中才产生的子调用（tool bridge 后续轮次为同一 request_id 递增 `part_index`，MCP sampling 与 harness 为独立请求带 `parent_request_id`）走完整准入，不绕过硬预算。**具体附属（guardrail P8、智能路由与语义缓存 P9）不在本阶段，框架只接收 `AttachedPlan` 并由测试输入验证。**

  **契约回写（P8 Task 43，用户裁定 A，2026-11-13）**：(1) `AttachedCall` 增加 `guardrails: &BoundGuardrails`、`snapshot: &Snapshot`、`price: PriceVersion`，`freeze_attached` 相应增加参数；(2) `AttachedRun` 增加 `reject: Option<AttachedReject>`（`Blocked(Box<GuardrailBlocked>)` 或 `Unavailable { cause, retry_after }`，`From<AttachedReject> for AppError`），`run_pre_phase` 在记录该附属 operation 的结算之后放弃准入凭据（主 operation 取消、附属照常结算）并返回对应错误；(3) `Frozen` 增加 `guardrails` 与 `parent`，`CallPipeline::run_internal(principal, inbound, request, parent)` 的子调用以 `parent` 为主 operation 的父 operation、来源 `system`；(4) `CallPipeline::freeze` 增加参数 `parent`，批处理行传 `None`。受影响调用点：`inference/{attached,pipeline,fanout}.rs`、`tests/.../inference/attached.rs` 的 `ScriptedAttached`（新增 `delegate`）与 `AttachedRun` 字面量。

- [x] **Step 1: 写失败测试**：`slots_are_deterministic_across_replays`、`attached_items_expand_into_plan_ops_with_attached_role`、`primary_and_attached_admitted_in_one_transaction`、`pre_phase_dispatch_adds_exactly_one_commit`（`pg_stat_database.xact_commit` 差值，无前置附属时与 P3 相同）、`during_and_post_dispatch_with_primary_in_same_transaction`、`unused_dispatched_attached_settles_not_invoked_with_in_process_evidence`、`crash_leaves_attached_and_primary_uncertain_together`、`rewrite_growing_bound_triggers_rebound_and_402_when_budget_insufficient_keeps_executed_attached_settled`、`metered_only_attached_is_recorded_but_not_added_to_budget_account`（改坏版本：计入预算必须失败）、`attached_embedding_bills_to_embedding_group_not_primary_group`、`cache_hit_settles_primary_zero_but_cache_embedding_attached_still_settles`、`request_level_aggregate_total_equals_sum_of_events`、`empty_attached_plan_leaves_p3_transaction_counts_unchanged`。
- [x] **Step 2: CP 红灯。**
- [x] **Step 3: 实现 `AttachedPlan`、`expand` 与准入、派发、结算接线**，P3 单调用路径在空计划下不增加任何 PG 往返。
- [x] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite inference::attached`，再跑 P3 `app::inference::` 过滤集确认无回归，期望 PASS。
- [x] **Step 5: 提交** `feat(inference): attached operation framework over plan ops`。

---

## Part A：Passthrough（§8.18.9）

### Task 24: Passthrough 核心：路由匹配、配置端点、头策略、出站安全、限额与 `PassthroughRouteAcl`（§8.18.9、§8.18.7.3，A.2-g11 的配置与通用部分）

**Files:**
- Create: `crates/domain/src/passthrough/{route.rs, headers.rs, acl.rs}`、`crates/ports/src/passthrough.rs`、`crates/infra-postgres/src/passthrough.rs`、`crates/app/src/passthrough/{mod.rs, routes.rs, config.rs}`、`crates/api-http/src/passthrough.rs`
- Modify: `crates/api-http/src/inference.rs`、`crates/app/src/inference/mod.rs`（HTTP passthrough 为 Call 形态 `PassthroughEndpoint`）、`crates/app/src/inference/services.rs`（无新增字段则不改）
- Test: `tests/test_suite/suite/domain/passthrough/{route.rs, headers.rs, acl.rs}`、`tests/test_suite/suite/app/passthrough/{core.rs, config.rs}`、`tests/test_suite/suite/infra_postgres/passthrough.rs`

**Interfaces:**
- Consumes: Task 1（`passthrough_endpoints`、`api_keys.allowed_passthrough_routes/denied_passthrough_routes`）、12（`IdRewriter`）、13（`BodyLimits`、`UploadSource`）；P1 `UrlPolicy`、`HttpClients`、`Egress::Direct`、`domain::net::is_never_reachable`；P3 `CallEndpoint`。
- Produces：
  - domain `route::{PassthroughRoute { path, methods, include_subpath, builtin: bool }, resolve(routes: &[PassthroughRoute], method, path, builtin_first: bool) -> Resolution { Builtin, Configured(i), None }, warnings(...) -> Vec<RouteWarning>}`。规则：内置路由对同一 path 与任一重叠 method 已存在时配置项不生效并返回配置告警，不静默；配置项 path 落在内置通配前缀之内时配置项优先于该通配，引导配置 `[passthrough] builtin_routes_first` 默认 false；`methods` 缺省 GET、POST、PUT、DELETE、PATCH；`include_subpath` 同时匹配 `{path}` 与 `{path}/**`；热更新移除已不在注册表中的配置路由。
  - **头策略（新增，设计 §8.18.9 只规定"凭证由网关注入，客户端的认证头被剥离"，其余见 OD-11）**：passthrough **不使用** P3 的 `is_never_forwarded` 作为底线（它会剥掉 `content-type`、`x-goog-*`、`x-amz-*`、`x-ms-*`，而 multipart 与签名类上游需要它们）。`headers::{request_headers(inbound: &[(String, String)], provider: &ProviderHeaderDecl, endpoint_allow: &BTreeSet<String>, injected: &[(String, SecretValue)]) -> Vec<(String, String)>, response_headers(upstream: &[(String, String)]) -> Vec<(String, String)>}`。请求侧：默认拒绝，只转发 provider 适配器声明的头（如 `anthropic-version`、`anthropic-beta`、`x-goog-*`、`x-amz-*`、`x-ms-*`、`accept`）加端点 `passthrough_endpoints.allowed_headers`，永不转发的客户端凭证与跳转类头（`authorization`、`x-api-key`、`api-key`、`proxy-authorization`、`cookie`、`x-forwarded-*`、`forwarded`、`via`、`host`、hop-by-hop）不能被 `allowed_headers` 放行；`content-type` 与 `content-length` 按请求体重新派生（multipart 保留 boundary 参数）；注入头最后写入并覆盖同名项。响应侧：剥离 `set-cookie`、hop-by-hop、`server`、`x-powered-by`，`content-length` 随流重算。
  - `acl::{PassthroughRouteAcl { allowed: Option<BTreeSet<String>>, denied: BTreeSet<String> }, permits(acl: &PassthroughRouteAcl, endpoint_path: &str) -> bool}`；`to_gated_config(acl) -> GatedConfig`（P6 `GatedConfig::Routes` 的构造）只在 P6 Task 2 的 domain 类型已合入本分支时交付，否则 P4 不引用 P6 类型，由 P10 接线时补。设计 §8.18.7.3 写明 passthrough 的 key 级路由允许与禁止列表由本任务执行，故补齐：`api_keys` 列（Task 1）、domain 类型与匹配、`PassthroughEndpoint` 在授权步骤调用 `permits`（运行时热路径不调 `Gate`，见"与 P6 的接口点"）。
  - app `PassthroughConfigService::{upsert, delete, list}`（管理 API 写入在 P10，测试以 `query!` 写 fixture 行，沿用 P2 D37 先例）；`PassthroughEndpoint: CallEndpoint`：请求体中的托管资源 id 经 `IdRewriter` 改写，目标 URL 经 `UrlPolicy` 与逐次解析后的 `check_ip`，不跟随重定向到内网，请求体默认 32 MiB 可按端点配置，流式转发，模型组可解析时用于授权与预算。`auth` 默认要求认证，`auth=none` 只允许 platform_admin 创建的全局端点，不得注入凭证，请求计入 `platform-system` team、只计 rpm 并按来源 IP 限流，组织级端点必须认证。资源作用域 `(passthrough, endpoint_id)` 与可解析时的 `model_group`。费用：`cost_per_request` 默认 0，上游自报用量优先，硬预算作用域下有 `cost_per_request` 且无解析器时上界即该值，有解析器时必须配置 `max_cost_per_request`，否则 `Unboundable`。

- [x] **Step 1: 写失败测试**：domain：`builtin_route_wins_on_same_path_and_overlapping_method_and_warns`、`configured_route_inside_builtin_wildcard_wins_unless_builtin_first`、`methods_default_and_include_subpath_matching`、`hot_update_removes_routes_not_in_registry`、`client_auth_headers_never_reach_upstream`（`authorization`、`x-api-key`、`cookie` 等）、`allowlisted_header_cannot_override_client_credential_floor`（`allowed_headers` 含 `authorization` 仍被剥离）、`provider_declared_signing_headers_pass_through`（`x-goog-*`、`x-amz-*`、`x-ms-*` 在声明的 provider 下保留，改坏版本：沿用 `is_never_forwarded` 必须失败）、`content_type_is_rederived_and_multipart_boundary_kept`、`set_cookie_and_hop_by_hop_response_headers_are_stripped`、`injected_credential_overrides_a_same_named_client_header`、`route_acl_denied_beats_allowed_and_empty_allowed_means_all`。app（真实 PG 与 Redis，本机目标见 OD-7）：`target_to_private_range_is_refused`（Review Focus 5，`10.0.0.0/8`、`169.254.169.254`、`fd00:ec2::254`、IPv4 映射 IPv6，改坏版本：只查字面量主机必须失败）、`hostname_resolving_to_private_address_is_refused_once_resolved`、`redirect_to_private_range_is_not_followed`、`injected_credential_reaches_upstream_and_never_logs_or_debug`、`oversized_body_is_413`、`auth_none_is_platform_admin_only_and_ip_limited`、`org_endpoint_without_auth_is_a_config_error`、`managed_resource_ids_in_body_are_rewritten_both_ways`、`key_with_denied_route_gets_403_and_allowed_route_passes`、`unresolvable_cost_under_hard_budget_is_unboundable_402`、`cost_per_request_default_zero_prefers_upstream_reported_usage`、`client_disconnect_mid_stream_settles_partial_and_drops_upstream`。
- [x] **Step 2: CP 红灯。**
- [x] **Step 3: 实现 domain `route`、`headers`、`acl`、repo、`PassthroughConfigService`、`PassthroughEndpoint` 与路由匹配接线。**
- [x] **Step 4: `xtask sqlx-prepare`，过滤测试** `cargo test --profile release-fast --test test_suite passthrough`，期望 PASS。
- [x] **Step 5: 提交** `feat(passthrough): http passthrough with route priority, header policy, egress policy and route acl`。

### Task 25: Passthrough 用量解析器与 provider batch 登记（§8.18.9 用量解析，A.2-g11 的 14 个 provider 处理器）

**Files:**
- Create: `crates/domain/src/passthrough/usage.rs`、`crates/app/src/passthrough/usage.rs`
- Modify: `crates/app/src/passthrough/mod.rs`
- Test: `tests/test_suite/suite/domain/passthrough/usage.rs`、`tests/test_suite/suite/app/passthrough/usage.rs`

**Interfaces:**
- Consumes: Task 24、16。JSONPath 库在本任务 Step 3 选型（候选 `serde_json_path`，依据：维护活跃、无 unsafe、可限制表达式复杂度），依据写入提交正文，Task 24 不依赖它。
- Produces：`UsageParser`（trait，`fn applies(&self, method, path) -> bool`、`fn parse(&self, body: &ResponseBody) -> ParseResult { Authoritative(Usage) | Unparseable }`、`fn aggregate_stream(&self, chunks) -> ...`），按旧系统 `llm_provider_handlers/` 对等的 14 个注册项：anthropic、assembly、azure_speech、cohere、comprehend_medical、cursor、deepgram_listen、fal_ai、gemini、openai、tinyfish、transcribe、vertex_ai_live、vertex，**每个解析器的路径与字段在实现前由实现者逐个读参考源核实并把核实结论（源路径与行号）写入该解析器测试文件头注释**；可解析 A（流式按协议聚合，中断 P），不可解析按端点配置 `cost_per_request` 为 E，上游在错误响应中报告的费用同样采用；provider passthrough 中的 batch 创建（旧 anthropic、vertex 处理器写 batch 轮询表）经 Task 16 登记为 AsyncJob。配置定义端点的可选 JSONPath 解析器（对等旧 `jsonpath_extractor.py`）。`/langfuse/{endpoint}`、`/milvus`、`/vllm` 等无用量解析器的 provider 走 `cost_per_request`。

- [x] **Step 1: 写失败测试**：每个解析器各一条表驱动用例 `usage_parser_<provider>_extracts_tokens_or_units`（输入取自本项目录制的样本，样本缺失时用例 skip 并写 `skipped.tsv`，原因 `no recorded sample`，从不静默通过，live 欠账）、`unparseable_response_falls_back_to_cost_per_request_estimated`、`stream_interrupt_settles_partial_evidence`、`error_response_reported_cost_is_adopted`、`jsonpath_extractor_reads_configured_fields_and_rejects_deep_expressions`、`provider_batch_create_registers_async_job_with_inherited_owner`、`parser_mismatch_does_not_charge_more_than_declared_max_cost`。
- [x] **Step 2: CP 红灯。**
- [x] **Step 3: 实现解析器 trait、14 个注册项与 JSONPath 解析器、batch 登记。**
- [x] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite passthrough::usage`，期望 PASS，无样本的用例 skipped 并列出名称。
- [x] **Step 5: 提交** `feat(passthrough): per-provider usage parsers and batch job registration`。

### Task 26: WebSocket Passthrough（§8.18.1 Session 表末行，§8.18.3 B 表，A.2-g11 的 ws 路由）

**Files:**
- Create: `crates/app/src/passthrough/ws.rs`
- Modify: `crates/api-http/src/passthrough.rs`
- Test: `tests/test_suite/suite/app/passthrough/ws.rs`

**Interfaces:**
- Consumes: Task 10（`SessionPipeline`）、24、25。
- Produces：`PassthroughSessionEndpoint: SessionEndpoint`，路由 `/openai/{path}`（ws）、`/openai_passthrough/{path}`（ws）、`/deepgram/listen`、`/deepgram/v1/listen`、`/anthropic/ws`。Deepgram 按音频秒数计量，OpenAI 与 Anthropic 按协议解析回合 usage，回合与时长上界取 deployment 声明，可解析 A，否则 E，会话限制同 realtime。先认证后 accept，单帧 15 MiB。

- [x] **Step 1: 写失败测试**：`ws_passthrough_unauthenticated_upgrade_refused_before_accept`、`deepgram_session_meters_audio_seconds_per_window`、`openai_ws_passthrough_parses_turn_usage_as_authoritative`、`unparseable_ws_passthrough_settles_estimated_at_declared_bound`、`ws_passthrough_limits_match_realtime`（总时长、idle、回合数）、`ws_passthrough_client_disconnect_settles_partial_and_closes_upstream_first`、`ws_passthrough_credentials_are_injected_and_client_credentials_stripped`。
- [x] **Step 2: CP 红灯。**
- [x] **Step 3: 实现 `PassthroughSessionEndpoint` 与路由。**
- [x] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite passthrough::ws`，期望 PASS。
- [x] **Step 5: 提交** `feat(passthrough): websocket passthrough sessions`。

---

## 装配、契约与收尾

### Task 27: 服务端装配：`PipelineServices` 扩展、配置、后台任务、停机与 lease 校验（§4.1、§8.12、§8.16 的 P4 任务行、§6.5 映射）

**Files:**
- Create: `crates/server/src/p4_wiring.rs`
- Modify: `crates/server/src/{startup.rs, config.rs, providers.rs}`、`crates/app/src/inference/services.rs`、`config/litellm.example.toml`、`crates/infra-telemetry/src/metrics.rs`
- Test: `tests/test_suite/suite/server/p4_wiring.rs`

**Interfaces:**
- Consumes: Task 4b、5–26 全部；`PipelineServices<A>` 的新字段（`responses`、`background`、`resources`、`uploads`、`jobs`）已由首个需要它们的任务（7、9、12、13、16）添加，本任务**只装配、不新增字段**；P3 SIGTERM 排空与 `TaskTracker`；Task 9 的 `ExpiredOpHook` 挂点与 `BackgroundRecovery`、`CancelSweeper` 已存在，本任务只把它们注册进 `billing::recovery` 与启动流程，不创建新的恢复逻辑。
- Produces：配置键（新键的设计家园在 Task 29 回写，命名见开放决策 OD-9）`[responses] max_background_executions = 256, retention_default_days = 30, item_sweep_grace_hours = 24, ws_session_limit_seconds = 3600, background_event_batch_ms = 250, background_event_batch_size = 64`、`[realtime] max_session_minutes = 60, idle_minutes = 10, max_turn_window_minutes = 5, max_turns = 1000`（0 表示不限，对应 domain `SessionLimits.max_turns: Option<u32>` 的 `None`，OD-6）、`[resources] cache_ttl_seconds = 30, reconcile_interval_minutes = 5`、`[jobs] poll_lease_minutes = 2`、`[passthrough] builtin_routes_first = false`、`[uploads]` 的 `BodyLimits` 表。后台任务注册：`ResponsesCleanup`（每小时）、`StorageMeter`（每日）、延迟 crypto-shred 的前置检查（托管资源已全部 `deleted` 或 `orphaned`，§8.18.6.7）为 leader 任务；`AsyncJobPoller`、`ManagedResourceReconcile`、background 恢复为每实例本地循环。启动校验：`billing.lease_ttl` 对 background 与 session 的续约周期仍满足 P3 D11 的 10 倍界，`pre_dispatch_bound` 不变。SIGTERM：停止接受 background 创建与新 WebSocket，在途 background 在 `shutdown_grace` 内继续，到期取消上游并按 `PartialEvidence` 结算，会话按"客户端断开"两行结算，作业与补偿循环在任务边界停止。指标：新增 `endpoint_family`（`EndpointFamily::name()` 封闭集）、`shape`（`call/session/resource/async_job`）、`state`（FSM 状态封闭集）标签，资源 id、response id、job id 永不入标签，未知值折为 `other`，`/metrics` 端点仍在 P8。

- [x] **Step 1: 写失败测试**：`p4_services_are_assembled_and_routes_respond`、`example_config_parses_with_new_sections`、`unknown_new_config_key_is_a_startup_error`、`lease_ttl_below_bound_for_background_renewal_exits_2`、`sigterm_cancels_background_after_grace_and_settles_partial`（Review Focus 2，复用 Task 9 的断言口径）、`sigterm_rejects_new_background_and_new_websocket`、`jobs_registered_with_expected_schedules_and_leadership`（poller 与 reconcile 不选主，cleanup 与 storage_meter 选主）、`metric_labels_for_p4_are_closed_sets`（响应 id 作为标签值被折叠为 `other`，改坏版本：自由文本入标签必须失败）、`background_recovery_and_cancel_sweeper_are_registered_once`、`realtime_max_turns_zero_means_unlimited_and_default_is_1000`。错误映射的断言已在 Task 8，本任务不重复。
- [x] **Step 2: CP 红灯。**
- [x] **Step 3: 实现 `p4_wiring.rs`、配置与启动接线、指标标签。**
- [x] **Step 4: `cargo build --profile release-fast -p litellm-server` 后过滤测试** `cargo test --profile release-fast --test test_suite server::p4_wiring`，期望 PASS。
- [x] **Step 5: 提交** `feat(server): wire p4 services, jobs, shutdown handling and metric labels`。

### Task 28: 官方 Node SDK 契约、端到端用例与 G3 完整混合负载场景（§11 协议一致性与 P4 行，E-T31-2 ③）

**Files:**
- Create: `tests/test_suite/sdk/cases/{responses.mjs, files_batches.mjs, realtime.mjs}`、`tests/test_suite/suite/e2e/p4_exit.rs`、`tests/test_suite/suite/sdk_p4.rs`
- Modify: `xtask/bench/g3_hot_account.js`、`xtask/src/bench_upstream.rs`
- Test: 同上

**Interfaces:**
- Consumes: Task 27；P3 Task 29 的 `sdk.rs`（`npm ci --ignore-scripts`、锁定的 `openai` 与 `@anthropic-ai/sdk`，不新增 SDK 依赖）。
- Produces：SDK 用例（依赖真实上游或录制的用例按 E-LIVE-1 skip）：Responses create、retrieve、delete、流式、续接、`background` 轮询与 `starting_after` 续传、错误形态被官方 SDK 正确解析，files 与 batches 创建与轮询，realtime 的 SDK 连接与错误。§11 P4 行的端到端用例，各自在 `p4_exit.rs` 命名：`responses_cache_returns_distinct_ids`、`responses_incomplete_and_failed_are_stored_and_readable`、`legacy_response_id_is_404`、`service_account_continues_after_rotation`、`non_creator_reads_same_team_response_404_team_admin_200`、`realtime_turn_billing_matrix`、`background_responses_poll_resume_cancel_and_kill_9`、`async_jobs_create_poll_cancel_deadline_and_stale_poller`、`managed_files_three_deployments_partial_failure_and_delete`、`embeddings_2048_parts_use_two_plus_one_pg_transactions`（以 `pg_stat_database.xact_commit` 差值断言，P3 Task 23 已有 fan-out 行为用例，本用例补事务次数，已存在同名断言则只引用）。G3 完整混合负载：`g3_hot_account.js` 增加 Background Responses、Resource、AsyncJob 与并行 realtime 会话场景（占 adr_007 G3 规定的 16.5% 份额），并保留 E-T31-2 ② 的背景负载与 outbox 注入器，本机冒烟标 `non_conforming`，正式运行由用户在 adr_007 §2 环境执行，结论取代 P3 的临时结论。

- [ ] **Step 1: 写失败测试**：`p4_exit.rs` 的 10 个用例名（见上）加 SDK 用例 `sdk_p4::{responses_sdk_contract, files_batches_sdk_contract, realtime_sdk_contract}` 与 `bench::g3_mix_scenarios_are_declared`（该用例在 `bench_g3` 模块：`bench_g3::g3_mix_scenarios_are_declared`）[closure-docs 2026-12-06，复审 2026-12-06c T15]（断言 k6 脚本含四个新场景并占 16.5% 份额）。
- [ ] **Step 2: CP 红灯。**
- [ ] **Step 3: 编写 Node 用例与端到端用例，更新 k6 脚本**，不新增 npm 依赖。
- [ ] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite p4_exit sdk_p4 bench::g3`，期望本机可运行部分 PASS，需上游的用例 skipped，列出被跳过用例名。
- [ ] **Step 5: 提交** `test(p4): exit cases, official sdk contracts and g3 mixed-load scenarios`。

### Task 29: ADR、设计与路线图回写、附录状态与阶段收尾验证

**Files:**
- Create: `docs/adrs/adr_<next>_p4_endpoint_families.md`（编号取当时最大 ADR 编号加 1，内容覆盖设计 ADR-011、022、033、034）
- Modify: `docs/superpowers/specs/2026-10-31-rust-rewrite-design.md`（§8.15、§8.18.x、§8.23.11、§6.6、§9、§10、附录 A.2 状态、A.3.3 hook 行、A.3.3.1 D-BT1、D-BT2）、`docs/superpowers/plans/2026-11-01-rust-rewrite-roadmap.md`（P4 退出与 live 欠账表）、`docs/superpowers/plans/2026-11-05-rust-rewrite-p4-endpoint-families.md`（执行期裁定与对照表终稿）
- Test: 无新增，跑全量

**Interfaces:**
- Consumes: Task 1–28 的裁定行。
- Produces：设计回写项：新增配置键的设计家园（OD-9）、`teams.store_policy` 形态（OD-4）、托管资源 id 前缀（OD-5）、回合数默认上限（OD-6）、`SettleEffect` 与 `accept_async` 的 app 层形态（§8.18.1 代码块的实现期回写段）、`CallEndpoint` 的 `prepare`/`settle_effects` 钩子；附录 A.2 的 g01（moderations、rerank）、g02、g04、g05、g06、g07（vector stores）、g08、g10、g11 行只把**本阶段有 test_suite 用例 id 的行**改为"已验收"，依赖录制或 live 的行保持"实现中"，并把"由 §8.18.4.1 取代"记到旧 `native_background_mode` 行；A.3.3 的 responses_id_security、managed_files、managed_vector_stores、batch_rate_limiter、batch_enqueued_tokens 行按用例 id 更新；路线图"live 验收欠账登记"追加 P4 行（录制依赖的 Task 7、9、10、11、17、19、21、22、25 的 live 用例名清单）。

- [ ] **Step 1: 写 ADR 与回写**，每处回写在计划"执行期裁定"节登记并与"设计 ↔ 计划对照表"同步（设计、计划、代码三者不一致时禁止合并）。
- [ ] **Step 2: 全量门禁各跑一次**：`cargo fmt --all -- --check`、`cargo clippy --profile release-fast --workspace --all-targets -- -D warnings`、`xtask sqlx-prepare --check`、`xtask zero-python`、`xtask deps`（单独运行并检查退出码）、`cargo build --profile release-fast --all-features`、`cargo test --profile release-fast --test test_suite`（`LITELLM_TEST_MODE=local`）、llvm-cov（`CARGO_PROFILE_RELEASE_FAST_STRIP=none`，另跑 `cargo llvm-cov report`）。期望：全绿，关键业务模块覆盖 100%（`domain::responses`、`domain::session`、`domain::resources`、`domain::jobs`、`domain::passthrough`），`app::{responses, session, resources, jobs, passthrough}` 行覆盖 ≥ 90%，未覆盖行列出原因。
- [ ] **Step 3: 列出全部 skipped 的 live 用例名与对应欠账行**，写入收尾报告与路线图欠账表。
- [ ] **Step 3b: 台账回填与 parity 退出项**：回填 `docs/parity/ledger.toml` 本阶段对应的附录 A 行（状态与 test id，凡仍依赖 live 的行保持"实现中"并登记欠账），运行 `xtask parity --profile rc`，退出码 0。本步依赖 P12 Task 5 的工具层（`xtask parity`）已落地，工具层未就绪时本步写作"工具层落地后补做"，不阻塞阶段代码退出。阶段退出条件含本步（或其顺延记录）。
- [ ] **Step 4: 提交** `docs(p4): adr, design and roadmap write-back, appendix status`。

### Task 30: 组织私有凭证的延迟 crypto-shred（§6.1 删除 Organization 行、§8.16 `dek_crypto_shred` 行；审计 G4，2026-12-06 补排）

**Files:**
- Modify: `scripts/schema.sql`（`credentials.shredded_at` 与约束；`deferred_effects` 增加 `org_credential_shred` 与 `org_id`）、`crates/ports/src/secrets.rs`（`DekShredRepo::{pending_orgs, shred_org_credentials}`、`ShredBlock::{OrgLive, TeamShredsPending}`）、`crates/infra-postgres/src/team_deks.rs`、`crates/infra-postgres/src/tenancy.rs`（`retire_org_resources` 登记效果）、`crates/infra-postgres/src/kek.rs`（shred 后的行不进 rewrap 与在用 KEK 统计）、`crates/app/src/secrets/shred.rs`
- Test: `tests/test_suite/suite/app/dek_shred.rs`

**Interfaces:**
- Consumes: Task 27 后续的 `deferred_effects` 与 `dek_crypto_shred`（E-T27-8 的后续实现）。
- Produces: 组织删除在同一事务登记 `org_credential_shred`；任务在 team 一轮之后处理组织效果，前置条件是该组织每个 team 的 DEK shred 已完成；单事务清空凭证密文与包裹密钥、置 `shredded_at`、完成效果、写审计 `organization.credential_shred`、bump 组织 revision。

- [x] **Step 1: 写测试**：`organization_deletion_shreds_its_private_credentials_and_leaves_other_orgs_readable`、`org_credentials_outlive_a_team_whose_shred_is_blocked_and_go_with_it`、`repeated_runs_shred_org_credentials_once`、`a_failed_org_completion_rolls_the_credential_shred_back`、`a_locked_or_live_org_keeps_its_credentials`、`a_deposed_leader_shreds_no_org_credential`、`a_shredded_credential_is_left_out_of_the_kek_rewrap`。
- [x] **Step 2: DDL、端口、仓储、任务实现**（写入未编译，待 slot）。
- [ ] **Step 3: slot 内** `xtask sqlx-prepare`、过滤测试 `app::dek_shred`、`app::kek_rotation`、`app::cascade` 与变异。

### Task 31: 异步作业轮询归属提交请求（§8.12 `[http.record]` 打标、§8.18.6.3；审计 G15，2026-12-06 补排）

**Files:**
- Modify: `crates/ports/src/async_jobs.rs`（`ClaimedJob.request`）、`crates/infra-postgres/src/async_jobs.rs`（领取时读 operation 的 `request_id`）、`crates/app/src/jobs/poll.rs`（`poll_one` 以 `within_request` 包住一次轮询）
- Test: `tests/test_suite/suite/app/async_jobs/poller.rs`、`tests/test_suite/suite/app/async_jobs/mod.rs`（stub 记录每次调用的请求域）

**Interfaces:**
- Consumes: Task 16 的 poller 与领取；P5 的 `within_request` 与录制钩子。
- Produces: 一次轮询中的 poll、cancel、finalize 都在提交请求的 `request_id` 任务域内，录制文件与提交同名、按 `sequence` 排序。request id 只取 operation 行，不加 DDL。

- [x] **Step 1: 写测试** `every_provider_call_of_a_poll_runs_within_the_request_that_submitted_the_job`。
- [x] **Step 2: 实现**（写入未编译，待 slot）。
- [ ] **Step 3: slot 内** `xtask sqlx-prepare`、过滤测试 `app::async_jobs` 与变异。

### Task 32: 删除组织在其私有 deployment 仍有绑定时拒绝（§8.18.6.7；用户裁定 79，审计 G25(b)，2026-12-06）

**Files:**
- Modify: `crates/infra-postgres/src/tenancy.rs`（`refuse_bound_deployments`，由 `retire_org_resources` 在锁 model group 之后调用）、`crates/ports/src/tenancy.rs`（`TenancyError::ResourceBindings { count, kinds }`）、`crates/ports/src/keys.rs`（映射）、`crates/app/src/admin/failure.rs` 与 `scope.rs`（`AdminFailure::ResourceBindings`）、`crates/api-http/src/admin/error.rs`（409 `cascade_conflict`，`details.kind = "ResourceBindings"`、`count`、`resource_kinds`）
- Test: `tests/test_suite/suite/app/dek_shred.rs`

**Interfaces:**
- Consumes: Task 12 的绑定状态机，P2 的组织删除级联。
- Produces: 将被软删除的 deployment 上有 `creating`、`active`、`deleting` 且资源未 `deleted` 的绑定时，组织删除 409 并给出数量与资源种类，什么都不写。

- [x] **Step 1: 写测试** `org_deletion_is_refused_while_a_private_deployment_holds_a_live_binding`、`bindings_that_ended_or_belong_to_other_orgs_do_not_block_an_org_deletion`。
- [x] **Step 2: 实现**（写入未编译，待 slot）。
- [ ] **Step 3: slot 内** `xtask sqlx-prepare`、过滤测试 `app::dek_shred`、`app::cascade`、`api_http::admin` 与变异。

### Task 33: 丢失的 provider 副本墓碑与补偿重试（§8.18.10 FileCopier；用户裁定 80，审计 G25(a)，2026-12-06）

**Files:**
- Modify: `scripts/schema.sql`（`lost_provider_copies`）、`crates/ports/src/resources.rs`（`NewLostCopy`、`LostCopyRow`、`LostCopyEnd`，`ResourceRepo::{put_lost_copy, due_lost_copies, claim_lost_copy, finish_lost_copy}`）、`crates/infra-postgres/src/resources.rs`、`crates/app/src/resources/{vector_stores,files,service,reconcile,mod}.rs`（`CopyFailed`、`discard_copy` 写墓碑、`record_lost_copy`、`reconcile_pass` 重试）、`crates/ports/src/secrets.rs` 与 `crates/infra-postgres/src/team_deks.rs`（`ShredBlock::LostCopiesPending`）、`crates/infra-postgres/src/tenancy.rs`（`pending` 墓碑计入 ruling 79 的 409）
- Test: `tests/test_suite/suite/app/resources/reconcile.rs`、`tests/test_suite/suite/app/resources/vector_stores.rs`（复制器桩改签名）、`tests/test_suite/suite/app/dek_shred.rs`

**Interfaces:**
- Consumes: Task 12 的补偿循环与绑定退避，E-FU-4 的 `FileCopier`，Task 30 的 shred 前置条件。
- Produces: 副本删除失败即写墓碑；补偿按退避重试，成功写审计，用尽预算告警；`pending` 墓碑阻止 team DEK shred 与组织凭证 shred。

- [x] **Step 1: 写测试** `a_lost_copy_is_deleted_on_retry_once_with_one_audit_row`、`a_lost_copy_that_keeps_failing_backs_off_then_is_exhausted_with_an_alert`、`a_lost_copy_attempt_is_claimed_once_and_a_superseded_attempt_cannot_end_it`、`a_pending_lost_copy_holds_the_team_key_shred_until_it_ends`、`a_pending_lost_copy_on_the_org_credentials_holds_the_org_credential_shred`、`a_pending_lost_copy_on_a_private_deployment_refuses_the_org_deletion`、`a_failed_discard_of_a_copy_that_lost_the_race_records_one_sealed_tombstone`、`a_copy_that_failed_its_byte_check_and_could_not_be_deleted_records_one_tombstone`、`a_tombstone_that_cannot_be_written_logs_the_orphaned_copy`（`tests/test_suite/suite/app/resources/vector_stores.rs`，files 桩加 `refuse_delete`）。两项扩展（`pending` 墓碑计入删除组织 409、`exhausted` 不阻止 shred）为协调方决定 2026-12-06。
- [x] **Step 2: 实现**（写入未编译，待 slot）。
- [ ] **Step 3: slot 内** `xtask sqlx-prepare`、过滤测试 `app::resources`、`app::dek_shred` 与变异。


---

## 并行性说明

**依赖顺序**（修订后）：1 → {2、3 可与 1 并行（纯 protocol，不碰 DB）} → 4（依赖 2、3）→ 4b → 5 → **6** → 7 → 8 → 9。Task 6 是账本骨架：Task 10（`settle_and_arm`、`arm` 改 `admission/mod.rs` 与 `ports/src/billing.rs`）、Task 12（追加 `SettleEffect::ActivateResource`）、Task 16（`accept_async`、`FinishAsyncJob`）、Task 17（`ReserveEnqueued`、`VerifyBatchBounds`、`ReleaseEnqueued`）都在 Task 6 之后，因此**没有任何任务只依赖 Task 4 就能先于 Task 6 改账本文件**。其余依赖：10 → 11（11 还依赖 7 的 `ResponsesEndpoint`）；12 → {13、14、15}；{6、12} → 16 → {17 → 18、19、20}；{2、4、13} → {21、22}，21b 依赖 7、10、11，21c 依赖 12–14、16、17、19，21d 依赖 19、21，21e 依赖 11、15、20、22；23 依赖 P3 管道且在 7 之后；{12、13} → 24 → {25（还依赖 16）、26（还依赖 10）}；全部代码任务 → 27 → 28 → 29。

**账本与管道文件的串行门控（控制方按此顺序放行，同一时刻只有一个任务改动这些文件）**：`6 → 7 → 8 → 9 → 12 → 16 → 10 → 23`。其中 8、9 并入门控是因为它们改 `api-http/src/responses.rs`（7 创建，8 追加读侧，9 追加 cancel 与流式 GET）与 `inference/services.rs`；10 排在 16 之后是因为它与 16 都改 `ports/src/billing.rs` 与 `infra-postgres/src/billing/`。"D 轨 10 与 A 轨无共享文件"的说法作废：10 改 `admission/mod.rs`、`inference/{mod.rs, services.rs}`，与 6、7、9 共享。

**可并行的轨道**（不同文件与 crate，每条轨道一个 worktree，编译仍串行，共用一把 `lockf` 锁）：

| 轨道 | 任务 | 说明 |
|---|---|---|
| 门控链 | 6、7、8、9、12、16、10、23 | 严格按上面的顺序串行 |
| 前置 | 1、2、3、4、4b、5 | 1 先合入，2、3 与之并行，4b 只改 `domain/router/policy.rs`，与门控链无冲突 |
| B 资源 | 13、14、15 | 12 合入后，三者之间只共享 `api-http/src/resources.rs` 的路由注册行（加法式），可并行 |
| C 作业 | 17、19、20 | 16 合入后可并行，18 在 17 之后 |
| E 媒体与原生族 | 21、22 | 只依赖 2、4、13，与门控链无共享文件（`api-http/src/inference.rs` 为加法式路由行） |
| 适配器 | 21b、21c、21d、21e | 各自新建适配器文件，`lib.rs` 加法式注册，互不冲突，依赖各自端点任务 |
| F Passthrough | 24、25、26 | 24 依赖 12 的 `IdRewriter`、13 的 `BodyLimits` 与 `UploadSource` |

**会冲突的共享文件**（"加法式"指只加 `mod`、`pub use`、路由行、members、依赖行、`PipelineServices` 字段，按 P1 流程机械合并后跑一次加锁的 `cargo check`）：

- `tests/test_suite/suite/app/mod.rs`、`tests/test_suite/suite/main.rs`、`tests/test_suite/Cargo.toml`：全部任务，加法式。
- `crates/app/src/inference/{mod.rs, services.rs}`：7（`responses` 与三个 `CallEndpoint` 钩子）、9（`background`）、10（会话导出）、12（`resources`）、13（`uploads`）、16（`jobs`）、21–23 加字段或 `mod`。**`PipelineServices<A>` 的新字段由首个需要它的任务添加，Task 27 只装配不新增**。
- `tests/test_suite/suite/app/inference/rig.rs`：6、7、9、10、12、16、23 会改装配，同一时刻只允许一个任务改动，顺序同门控链。
- `crates/app/src/inference/{pipeline.rs, attempt.rs, settle.rs, stream.rs}`：6（effects 经 `Ticket` 收集）、7（钩子）、12（资源引用集）、23（附属计划）为**非加法改动**，严格串行。
- `crates/app/src/admission/mod.rs`：6、10、17 非加法改动，顺序 6 → 10 → 17（17 在 16 之后）。
- `crates/ports/src/{billing.rs, limits.rs}`、`crates/infra-postgres/src/billing/`：6、10、12、16、17 非加法改动，顺序 6 → 12 → 16 → 10 → 17。
- `crates/app/src/router/{mod.rs, candidates.rs}`：只有 12 改动，但 P6 与 P8 也会改，合入前先 rebase。
- `crates/app/src/billing/recovery.rs`：只有 9 改动（`ExpiredOpHook` 挂点）。
- `crates/domain/src/limits/scope.rs`（`ScopeKind`）：只有 17 改动，所有穷尽 match 同步。
- `scripts/schema.sql`、`.sqlx/`：只有 Task 1，合入后其余任务只用不改，若后续任务确需改 DDL，先停下报告，单独 `chore(db)` 提交并重新 `sqlx-prepare`。
- `Cargo.lock`、根 `Cargo.toml`：10（ws）、13（multer）、25（JSONPath）各加依赖，按加法合并后重新生成 lock，冲突取并集。
- `crates/server/src/{startup.rs, config.rs, providers.rs}`：只有 27 改动，各任务在自己的模块暴露装配函数，不提前改 server。

**依赖录制与 live 的任务**（用例照常编写并通过编译，环境缺失按 E-LIVE-1 skip，验收行保持"实现中"）：Task 7（Responses 上游线格式）、9（background 上游流）、10 与 11（OpenAI Realtime、Gemini Live 真实会话）、17、19（batch、fine-tune、video 真实计费条款）、20（assistants、eval 真实 usage）、21、22（媒体与 Gemini 真实字节）、21b–21e（全部适配器的响应解析）、25（14 个 passthrough 解析器的真实样本）、26。**可用本机类型化桩与 FaultProxy 完整覆盖的部分**：全部状态机、归属与 404、围栏、预占与结算算术、事务次数、限额、SSRF、头策略、补偿与重试、协议错误映射、停机行为、适配器的请求构造。

## 与 P6 的接口点（授权门控 `FeatureId`）

| 位置 | FeatureId | P4 的做法 | P6 或后续阶段的做法 |
|---|---|---|---|
| passthrough 的 key 级路由允许与禁止列表（`allowed_passthrough_routes`、`denied_passthrough_routes`） | `passthrough_route_acl`（`deny_new_config`，允许列表的扩大也属扩大写入，设计 §8.17.4 表 C） | Task 24 在 `PassthroughRouteAcl` 的 domain 类型与匹配函数中执行**已存在**的配置，运行时热路径**不调用** `Gate`（未授权只拒绝新增与扩大，已存在配置继续生效） | 写入门控在 P10 管理 API 经 P6 的 `Gate::check_write(actor, FeatureId::PassthroughRouteAcl, before, after, object)`，P4 的 `api_keys.allowed_passthrough_routes/denied_passthrough_routes` 列与 `PassthroughRouteAcl` 就绪，`GatedConfig::Routes` 的构造（P6 已有类型）在 P10 或 P6 类型合入后由 `acl::to_gated_config` 提供给 P10 与 `GatedConfigSource`（授权状态求值读取现存配置）|
| fine-tuning、files、batches、responses、vector stores、assistants、containers、evals、skills、realtime | 无（§8.17.2 核心，不受控） | Task 19 的 `fine_tune_is_not_license_gated` 守住"不沿用旧 premium 门槛" | 无 |
| 请求体上限的上调（`BodyLimits` 由 platform_admin 上调） | 无（RBAC，不是 FeatureId） | Task 13 只做权限检查 | 无 |
| `auth=none` 的全局 passthrough 端点 | 无（platform_admin 权限） | Task 24 | 无 |

P4 不新增 `FeatureId`，不读取 `LicenseEvaluation`。若 P6 的 `Gate` 在 P4 执行时尚未合入本分支，Task 24 以 `PassthroughRouteAcl` 纯 domain 类型承载，不引用 `Gate`，P10 接线时不需要改动 P4 代码。

## 开放决策

下列事项设计没有明确判据，计划不自行发明，需要设计方决定。每项给出推荐，控制方已于 2026-11-05 逐项裁定（OD-2 推迟，其余采纳推荐），所涉任务按推荐值执行，用户可随时否决。

| # | 事项 | 影响任务 | 推荐与理由 |
|---|---|---|---|
| OD-1 **[设计方已定：采纳推荐]** | P4 由哪些 provider 适配器实现新端口。设计 §8.18.3 只给端口与规则，A.2 说"provider 覆盖由 P5 补全"，但没有指定 P4 的参考实现 | 4、21b–21e | 推荐：P4 在 `infra-providers-openai`（OpenAI 与 Azure OpenAI 线格式）实现全部 OpenAI 系端口（responses、realtime、images、audio、moderations、files、batches、fine-tuning、vector stores、assistants、containers、evals、video），`infra-providers-google` 只实现 generateContent、interactions 与 Live，`infra-providers-anthropic` 只实现 skills。理由：这些是线格式的参考实现，P5 的兼容家族可复用同一 spec 引擎，且没有适配器就无法端到端验证。代价：这些适配器的真实字节验收是 live 欠账。计划审查修订：代码核对显示三个 provider crate 的 `lib.rs` 各只有 3 行，现有 Responses 适配器在 `infra-providers-compat`，所以这是新写约 13 个适配器端口，已拆成 Task 21b–21e 并单独估算，每个适配器只验证请求构造，响应解析与计费真实性是 live 欠账 |
| OD-2 **[设计方已定：推迟，三条路由不入 P4，附录 A 保持待核实，设计方补写后单独立项]** | A.2-g02 列出的 `/cursor/chat/completions`、`/cursor/models`、`/cursor/v1/models` 三条路由，§8.18 与 §8.23 都没有设计它们的语义 | 8（或新增任务） | 推荐：设计方在 P4 执行前补写一小节（依据参考源 `response_api_endpoints/endpoints.py` 的 cursor 处理）。在补写前这三行在附录 A 保持"待核实"，本计划不含对应任务。理由：不得自行发明协议行为 |
| OD-3 **[设计方已定：采纳推荐]** | §7.5.4 的 SystemOne ↔ Decisions 桥接及其 golden 表（逐字移植自 `litellm/decisions/call.py`，§8.23.3），以及 A.2-g11 的 `/bespoke/v1/systemone`、`/eu_jev/v1/systemone`、`/laya/v1/systemone` 三条透传 | 21、24 | 推荐：整体移到 P9（与 §8.23.3 Decisions 端点同阶段），P4 只实现 `audio_speech → chat`。理由：桥接的消费者与 golden 数据来源都在 §8.23.3，P4 无法独立验收。路线图对照表中 §7.5.4 行需同步注明拆分 |
| OD-4 **[设计方已定：采纳推荐]** | `store_policy` 的持久化形态。§8.15 只给语义（`honor`、`force_false`、缩短保留期上限），§9 数据模型没有列 | 1、5、7 | 推荐：`teams.store_policy jsonb`，形如 `{"mode":"honor"|"force_false","max_retention_days":N}`，NULL 等价于 `honor` 加默认 30 天，由 domain `StorePolicy` 类型读写（`deny_unknown_fields`），管理 API 写入在 P10。理由：与 P3 D27 的 jsonb 加 domain 类型先例一致 |
| OD-5 **[设计方已定：采纳推荐]** | 托管资源 id 的 `<kind前缀>`（§8.18.7.1 只给格式 `<kind前缀>-lgw_<ULID>`） | 12–15 | 推荐：沿用 OpenAI 各资源的原前缀再接 `-lgw_`，如 `file-lgw_…`、`batch-lgw_…`、`ftjob-lgw_…`、`vs-lgw_…`、`asst-lgw_…`、`thread-lgw_…`、`msg-lgw_…`、`video-lgw_…`、`cntr-lgw_…`、`eval-lgw_…`、`skill-lgw_…`。理由：官方 SDK 与客户端常按前缀判别类型 |
| OD-6 **[设计方已定：采纳推荐]** | realtime 会话回合数上限的默认值（§8.18.3 B 表写"回合数上限可配"，无默认） | 10、27 | 推荐：默认 1000，`None` 表示不限需显式配置。理由：与总时长 60 分钟同量级，防止无限回合占用会话 |
| OD-7 **[设计方已定：采纳推荐]** | Task 24 的出站安全用例需要一个本机目标。回环地址被 `UrlPolicy` 拒绝，P3 Task 30 的做法是 platform_admin 放行的全局 deployment 指向 `ReplayUpstream` 回环地址。是否允许 test-suite 内一个只回显收到的方法、头、体的 `EchoUpstream`（不模拟任何 provider 业务响应）作为 passthrough 的本机目标 | 24、26 | 推荐：允许，限定在 `tests/test_suite/src/`，不得返回任何 provider 形态的 JSON。理由：passthrough 的断言对象是网关对头、体、目标的处理，不是 provider 行为，D2 禁止的是伪造 provider 业务响应 |
| OD-8 **[设计方已定：采纳推荐]** | E-LIVE-1 窄例外（类型化桩）是否延伸到新端口（`StubResponses`、`StubRealtime`、`StubJobs`）。P3 的例外原文只覆盖 `StubChat` 与流式桩 | 全部 | 推荐：延伸，限定"用例给定 usage 数字，只验证结算算术与控制流，不验证 provider 线格式，不替代真实录制回放"，每个任务报告列出由桩承担的断言名。理由：没有任何 provider 凭证与 Ollama，否则 P4 的状态机与计费路径无法在本机验证 |
| OD-9 **[设计方已定：采纳推荐]** | 新配置键的命名与设计家园（设计只给了 `max_background_executions` 默认 256、`responses_websocket_session_limit_seconds` 的旧名与范围 60–7200 默认 3600、realtime 总时长 60 分钟与 idle 10 分钟、`max_turn_window` 5 分钟、`shutdown_grace`），§8.12 与 §8.18 没有给键名 | 27、29 | 推荐：采用 Task 27 列出的分节命名，沿用 P3 `[inference]`、`[router]` 的小节风格，Task 29 回写 §8.12 配置表。理由：先有统一命名再回写，避免各任务各自命名 |
| OD-10 **[设计方已定：采纳推荐]**（计划审查新增） | §8.18.4.3 要求被拒的 WebSocket `response.create` 帧写 `UsageEvent status=rejected` 金额 0，但 `spend_events.status` 的 CHECK 只有 `settled`、`resolved`，且每行要求 `operation_id NOT NULL`，被拒帧没有 operation | 11 | 推荐：被拒帧写 `audit_log` 一行（`action = ws_frame_rejected`，`details` 含 request_id、帧序号、原因、amount 0），由新增的 `AuditSink` 写入，Task 29 回写设计该句。备选：放宽 `spend_events`（`status` 加 `rejected`、`operation_id` 可空）并改 rollup 过滤，改动面大且与"账本行必有 operation"的不变量冲突。理由：被拒帧不产生任何费用事实，不应进入账本 |
| OD-11 **[设计方已定：采纳推荐]**（计划审查新增） | §8.18.9 只规定"凭证由网关注入，客户端的认证头被剥离"。P3 的 `is_never_forwarded` 会剥掉 `content-type`、`x-goog-*`、`x-amz-*`、`x-ms-*`，而 multipart 与签名类上游需要它们，不能作为 passthrough 的底线 | 24 | 推荐：passthrough 用独立的头策略（Task 24 `domain::passthrough::headers`）：请求侧默认拒绝，只转发适配器声明的头加端点 `allowed_headers`，永不转发客户端凭证、转发链与 hop-by-hop 头，`content-type` 与 `content-length` 按体重新派生，响应侧剥离 `set-cookie` 与 hop-by-hop。理由：满足设计的"客户端认证头被剥离"，又不破坏签名与 multipart |
| OD-12 **[设计方已定：采纳推荐]**（计划审查新增） | §8.18.3 D 表写网关执行 batch"创建时一个准入事务批量预占"，上限 50,000 行时单事务过大。embeddings 的 2+1 事务口径只覆盖 2048 个 part | 18 | 推荐：`executed_batch_shard` 默认 1000 行一个准入事务，全部分片串行准入，任一分片失败则回收此前分片，客户端仍见全有或全无，同分片已终态 part 合并结算。理由：保持有界事务大小与原子可见性 |
| OD-13 **[设计方已定：采纳推荐]**（计划审查新增） | §8.18.6.4 与 §10 写"读取 `batch_input_bounds` 可与准入事务合并为事务内首个查询"，但金额上界是准入的输入，不能由准入事务产出 | 17 | 推荐：创建前做一次只读查询取得 bounds 与 `bounds_digest` 并据此算上界，准入事务内以 `AdmitEffect::VerifyBatchBounds` 复核该行未变（防文件被删或重算），提交次数不变。Task 29 回写设计该句 |
| OD-14 **[设计方已定：采纳推荐]**（计划审查新增） | Realtime 每个回合的 Redis tpm、tpd 是否逐回合预占。§8.18.5.1 只写建立时 rpm 计 1 与并发 1，回合的限流口径未写 | 10 | 推荐：逐回合按 `turn_bound` 的输入输出 token 上界计入 tpm、tpd，回合结束按实际校正，与 Call 形态一致，rpm 与并发只在建立时计一次。理由：长会话不应绕过 tpm 与 tpd 限额 |

## 实现期裁定汇总

**实现期裁定汇总（Task 1 至 4b，控制方，2026-11-06）**

- **E-T1-1**：DDL 在计划列之外增加了让设计可被约束强制的部分。`async_jobs (job_id, internal_id)` 复合外键指向 `managed_resources(id, internal_id)`（需要 `managed_resources` 上的 `UNIQUE (id, internal_id)`）。`responses` 前台行只允许终态的 CHECK（`background OR status IN ('completed','failed','incomplete')`，并要求 `cancel_requested_at IS NULL OR background`）。`auth='none'` 的透传端点只能是全局且无注入凭证的 CHECK。`passthrough_endpoints.id` 为 uuid 主键，供 `(passthrough, endpoint_id)` 资源作用域引用。新表的 owner 约束统一为 `num_nonnulls(owner_user_id, owner_service_account_id) = 1`，与 `api_keys` 一致。`previous_response_id` 与 `async_jobs.operation_id` 不建外键，前者的父行可能先被清理，后者是逻辑引用。`enqueued_tokens` 的 `ScopeKind` 缺口不在本任务处理，仍归 Task 17。
- **E-T2-1**：计划写的 `interactions::{CreateRequest, Interaction}` 与现有代码和 app 桥接使用的 `interactions::{Request, Response}` 不一致。以类型别名对接，不改名，桥接代码不动。`generate_content::Chunk` 是 `Response` 的别名，流式块与响应同形。
- **E-T3-1**：`responses::Response.status` 由 `Option<String>` 改为 `Option<Status>`，未知字面量进 `Other`。`error` 与 `incomplete_details` 仍是 `Nullable<Value>`，避免触动桥接，`ResponseError` 与 `IncompleteDetails` 只供解析 `response.failed` 载荷的读取方使用（Task 9）。
- **E-T3-2**：新增 `images::CompletedEvent`（最终流事件携带权威 `usage`）、`interactions::Usage.total_thought_tokens`、`common.rs` 的 `literal_enum!`、`Page<T>` 与 `ListParams`。
- **E-T4-1**：`ProviderPorts` 用嵌套的 `FamilyPorts`（实现 `Default`）分组所有族端口，不是每个端口一个字段，已有的 `ProviderPorts` 字面量只需加一行。`create_on` 与 `submit` 接 `Call` 入参并返回 `Created { reference, view }`，省去一次 GET。族级候选过滤留给后续端点任务，因为 `ProtocolSet` 的 8 位已满，路由仍按 `Protocol` 与 `Capabilities.native` 过滤。
- **E-T4-2**：protocol 缺类型导致端口缺口，端口不先于类型。Task 11 补 realtime `client_secrets`、`calls`、`transcription_sessions`。Task 14 补 vector store search 与 `SearchProvider`。Task 15 补 assistants 与 evals 的 update。Task 19 补 video `edits`、`extensions`、`characters`。各任务先补 protocol 类型，再扩对应端口。
- **E-T23-1**：计划用例 `pre_phase_dispatch_adds_exactly_one_commit` 与 `empty_attached_plan_leaves_p3_transaction_counts_unchanged` 写的是 `pg_stat_database.xact_commit` 差值。改为用 `billing.admit_txn`、`billing.dispatch_txn`、`billing.settle_txn` 三种 span 的关闭数计账本事务数，原因是 `xact_commit` 统计刷新滞后，且会被同库后台连接的提交干扰，差值不稳定。语义不变：空计划与 P3 的事务数相同，存在 Pre 附属时只多一次 dispatch 事务。
- **E-T23-2**：Task 23 只交付框架。During 与 Post 附属的运行时执行与流式场景的接线留给 P8（guardrail）与 P9（智能路由、语义缓存）。在此之前它们由 `dispatch_attempt` 默认记录为 `NotInvoked` 结算，运行时实现用 `Ticket::record` 覆盖该默认项。`x-litellm-response-cost` 头保持只含主调用费用，请求级总额以 `spend_events` 按 `request_id` 汇总（待用户确认，见 task-23-report.md）。
- **E-T27-1**：入站体积限制改为 `inbound::apply` 内的中间件，按 `BodyLimitExemption` 豁免两类请求：`multipart/form-data` 的 POST 与 PUT（上传由 multipart 解析器按路由上限逐字节计数），以及命中 passthrough 路由表的请求（端点自带 `body_limit`）。其余请求的限制语义不变（声明长度超限立即 413，流式超限由读取方报错）。`InboundConfig` 新增字段 `body_limit_exemption`。
- **E-T27-2**：OpenAI、Azure、Gemini 与 Anthropic skills 适配器经各自的 `ports()` 注册进 `ProviderRegistry`，只带族端口（chat、messages、responses、completions、embeddings 为 `None`，这些协议的原生适配器属 P3 Task 33 至 44，缺凭证）。`SkillsAdapter` 补 `CostBoundProvider`，一律 `Unboundable(protocol_not_served)`。凭证格式：openai `Authorization: Bearer`，azure `api-key`，gemini `x-goog-api-key`，anthropic `x-api-key`；私有 deployment 缺凭证时不回退到宿主身份（沿用 `ProductionCredentials::resolve_call`）。
- **E-T27-3**：`PassthroughCredentials` 由 `ProductionCredentials` 实现：只在端点所有者自己的凭证里找（全局端点只看全局凭证，组织端点只看该组织的，用户私有凭证一律 `NotOwned`），`allowed_origins` 非空时 origin 必须精确命中，注入格式取凭证的 `allowed_provider` 对应适配器格式，未限定则 `Authorization: Bearer`。设计没有给配置端点指定注入头的字段，此规则为本任务裁定，待 Task 29 回写 §8.18.9。
- **E-T27-4**：存储计量的价格来源设计未定（目录里只有 `sample_spec` 的 0.0）。新增 `[resources] vector_store_gb_day_price`（十进制字符串），未配置则 `StoragePrices::of` 返回 `None`，计量按资源记录 `storage_accrual_failed` 而不计费。provider 报告的 vector store 大小没有 app 层的公开读取，`StorageSizes` 暂返回 `None`，按网关记录的 `bytes` 计量。
- **E-T27-5**：新增配置键 `[passthrough] anonymous_per_minute`（默认 60，`auth=none` 端点按来源 IP 的每分钟请求数）与 `[uploads] idle_timeout`、`total_timeout`、`file_bytes.<route>`（bootstrap 文件视为平台管理员，可调高路由上限）。passthrough 路由表每 30 秒从注册表重读一次（没有跨实例通知通道，这是其他实例写入的可见性上界）。
- **E-T27-6**：内置路由表只登记网关自己服务的无参路径（`/v1`、无前缀与 `/openai/v1` 三种前缀乘以各族集合路径，外加 utils、event_logging、health 与 vertex live），按设计规则 ① 让同路径同方法的配置端点不生效。带 `{id}` 的路由无法按路径登记，其下的配置端点按规则 ② 优先于内置路由，`builtin_routes_first = true` 可整体反转。设计里的 provider 内置通配前缀（`/openai/{endpoint}` 等）没有目标解析实现，本任务不登记，需要用户裁定（见任务报告）。
- **E-T27-7**：每个实例（接收请求的角色）本地运行 job poller、托管资源补偿、`CancelSweeper`、取消订阅与路由表重读；leader 任务为 `responses_cleanup` 与 `storage_meter`（均 admin only）。`BackgroundRecovery` 作为唯一钩子注册进 `RecoveryLoop`。关停时 `BackgroundRegistry::close` 随 `drain.begin()` 立即生效，`drain(remaining)` 到期取消仍在运行的 background 执行并按已得证据结算，gateway-executed batch 的任务与调用任务一起在宽限期内等待。
- **E-T27-8**：计划中的"延迟 crypto-shred 前置检查 leader 任务"本任务未做：`DeferredEffect::DekCryptoShred` 只是级联删除返回的后续项，没有持久化队列可供任务消费，需要先有设计。托管资源的跨实例缓存失效没有通知通道，由 `cache_ttl_seconds`（默认 30 秒）界定。指标只落地 `litellm_async_job_poll_total{kind,outcome}`（封闭集合，`closed_label` 折叠未知值为 `other`），`state` 已有生产者；`endpoint_family`、`shape` 按用户裁定 2026-12-04 落地在请求计数、请求时延与准入拒绝计数上（设计 §8.18.9）。计划项 `gemini_count_tokens_builds_request` 已按用户裁定（UD-29）从计划删除（`CountTokensProvider` 是 Anthropic 形态，Gemini countTokens 在本地计数），待用户确认。
- **E-FU-1（P4 后续，2026-11-10，用户已裁定）**：Anthropic messages 的请求推导上界。`UsageParser::request_limits` 与 `PassthroughService::derived_bound`：输入上界取请求体字节数，输出取 `max_tokens`，结算额以上界封顶并记 `capped_from`。`cache_control`、`service_tier`、`inference_geo`、`speed`、provider 自跑工具、无正数 `max_tokens` 一律不推导（fail closed）。提交 `3137d42f51`。设计 §8.18.10 后续回写、ADR-037 决定 9。
- **E-FU-2（用户已裁定）**：向量库搜索是可计费的准入 operation（`AdmissionShape::VECTOR_STORE_SEARCH`），上界为每个查询字符串一个 `SearchQueries` 加查询文本字节数，`rewrite_query: true` 或非文本查询不可界定。**E-T14b-1**：目录里没有 `SearchQueries` 单价时，硬预算作用域拒绝，其余放行并留待恢复，维持现状。真实 embedding token 计量推迟到 P9。提交 `3c27579b34`。ADR-037 决定 10。
- **E-FU-3**：重复挂载由唯一索引保证，冲突映射为 400 `InvalidRequest`。提交 `68568a6cb0`（DDL）、`209ab1038f`。ADR-037 决定 11。
- **E-FU-4（用户已裁定，现在建）**：`FileCopier` 由 `FilesEndpoint` 实现，`resources::attach_file_copier` 注入，`VectorStoreResources::over(svc, copier)` 接收，`ResourceRepo::adopt_binding` 绑定副本，所有失败路径删除副本。设计 §8.18.10 后续回写、ADR-037 决定 12，报告 `.superpowers/sdd/p4-followup-filecopier-report.md`。
- **E-FU-5（用户已裁定）**：删除 team 的级联把该 team 的 active 托管资源转 `deleting`：`retire_team`（`delete_team` 与 `delete_org` 的 system team 共用）在同一事务内调用 `retire_team_resources`，补偿任务异步删除 provider 副本，到 `deleted` 或 `orphaned` 后 DEK shred 放行。只动该 team 的 active 行，重复执行空操作，有未决 operation 的 team 在级联前已 409。设计 §8.18.6.7 与 §6.1 回写、ADR-037 决定 13，报告 `.superpowers/sdd/p4-followup-filecopier-report.md`。
- **E-FU-6（用户裁定 45，2026-12-05）**：azure、azure_ai、bedrock、mistral、openrouter、vllm、watsonx、nvidia_nim 加入 UD-28 封闭表，codex×2、gigachat、langfuse、milvus、openai_passthrough（HTTP）、typesafe 不适用。实现与裁定见设计 §8.18.9 UD-28 第 8 步（上游模型替换、`resolve_deployment`、bedrock 官方主机与区域、api-version 白名单、watsonx 作用域、无价与不计量路由准入前拒绝、`Rater` 回退模型），lane `passthrough-cloud`（分支 `feature/passthrough-cloud`），写入未编译，待 slot 编译与 `xtask openapi` 重新生成 `console/openapi/data_plane.json`。
- **E-FU-7（实现期回写 2026-12-06，审计 G4，Task 30）**：组织私有凭证的延迟 crypto-shred 复用 `deferred_effects` 与 `dek_crypto_shred`（新 kind `org_credential_shred`），前置条件取"该组织每个 team 的 DEK shred 已完成"，凭证行清空密文与包裹密钥后保留并标 `shredded_at`，KEK rewrap 跳过这些行。设计 §6.1 与 §8.16 回写、ADR-037 未决项更新。lane `shred-job-replay`（分支 `feature/shred-job-replay`），写入未编译。
- **E-FU-8（实现期回写 2026-12-06，审计 G15，Task 31）**：作业轮询在提交请求的 `within_request` 任务域内执行。审计建议在 `async_jobs` 上存 request id（DDL），本 lane 改为领取时读 operation 行的 `request_id`：领取本就要求 operation 行存在，多存一列会破坏单一来源。设计 §8.12 `[http.record]` 回写。
- **E-FU-9（2026-12-06 复核，审计 G25，未实现，待用户裁定）**：E-FU-4 报告留下的两项仍在：① `FileCopier::discard` 自身失败时 provider 上的副本无人接管（只记 ERROR）；② 删除组织在同一事务软删除其私有 deployment，这些 deployment 上的绑定之后在补偿里因"deployment 不在配置"失败，超预算 `orphaned`，provider 副本留在上游。两项在设计 §8.18.10 与 §8.18.6.7 记为"已知边界"，现有契约没有给出补偿形态，选项见 lane 报告，不自行发明。 **[用户裁定 2026-12-06：ruling 79]** ② 按选项 A：删除组织在其将软删除的私有 deployment 上仍有存活绑定时 409，见 Task 32。 **[用户裁定 2026-12-06：ruling 80]** ① 按选项 A：副本删除失败写墓碑由补偿重试，见 Task 33。

## 设计 ↔ 计划对照表

### 正向（设计条目 → 任务）

| 设计条目 | 内容 | 任务 |
|---|---|---|
| §4.2 Session 差异 | 建立执行 1、1a、2、3、4，回合 0 合并事务，回合结束合并事务，关闭结算 | 10、11 |
| §4.2 AsyncJob 差异 | 创建 1–6，`accept_async` 替代第 8 步，轮询者终态结算 | 16 |
| §4.2 Resource 差异 | 1、1a、2、3（只计 rpm），先写 creating 再调 provider，有价格操作按 Call | 12、13、15 |
| §4.3 请求标识与响应头 | request_id、`x-litellm-*` 头对新形态的适用 | 7、8、11、24 |
| §7.5.4 | audio_speech→chat | 21 |
| §7.5.4 | SystemOne↔Decisions | OD-3（拆出，未排任务） |
| §7.5.4 | 其他族不桥接 | 21（`no_bridge_for_*`） |
| §8.15 段 1 | `store=false` 调上游，每次请求新 `resp_`+ULID，缓存命中不复用 id | 7 |
| §8.15 段 2 | `store=true` 的保存字段与 snapshot 语义，终态可读 | 5、7 |
| §8.15 段 3 | `response_items` 去重与 mark-and-sweep | 5、8 |
| §8.15 段 4 | 来源记录 `origin_deployment_id` 与连续性域 | 7 |
| §8.15 段 5 | `store_policy`、depth、展开大小与 token 上限、instructions 不继承 | 5、7、OD-4 |
| §8.15 段 6 | 两层校验与统一 404、ServiceAccount、team_admin、`previous_response_not_completed`、生成中资源、并发删除边界 | 5、6、7、8 |
| §8.15 段 7 | 与结算同一 PG 事务提交，uncertain 时单独持久化终态，插件拒绝内容不入正文 | 6、7 |
| §8.15 段 8 | DELETE 软删、保留期、读取检查 `expires_at`、后台清理、不复活 | 6、8 |
| §8.15 段 9 | opaque 状态不可跨 provider，缓存仅限无状态文本 | 7 |
| §8.15 段 10 | Codex 的 `store=false` 与来源编码 | 7（复用 P3 Task 17） |
| §8.15 段 11 | 来源编码 AEAD 防伪造 | P3 已落地，7 消费 |
| §8.18.0 事实表 | 各行作为输入逐行落到下列任务 | 见 §8.18.1–§8.18.9 各行 |
| §8.18.1 四种形态与共享服务 | `PipelineServices`、`AdmissionBatch`、`BillingService` 四形态 trait | 4、6、7、10、12、16、27 |
| §8.18.1 provider 端口 | 端口列表与 `ProviderPorts` | 4、4b、21b–21e |
| §8.18.2 能力级路由 | 端点能力、目录 mode、托管资源 active 绑定、一跳桥接 | 12、21 |
| §8.18.2 请求体上限与 multipart 流式 | 上限表、`multer`、tee、64 KiB 字段 | 13 |
| §8.18.2 错误映射 | 新增错误的 §6.5 映射 | 8、11 |
| §8.18.3 A 表 | text_completion、embeddings 已在 P3，其余各族 | 21、22、14（vector store search）、7（compact、input_tokens 见 8） |
| §8.18.3 A 表 realtime HTTP 辅助与 `/calls` | client_secrets、transcription_sessions、webrtc | 4b、11 |
| §8.18.3 A 表 RAG query、RAG ingest、search | 归 P9（路线图 A.2-g07） | 不在 P4 |
| §8.18.3 B 表 | realtime、Gemini Live、WebSocket responses、WebSocket passthrough | 10、11、26 |
| §8.18.3 C 表 | files、vector stores、vector store files、assistants 族、containers、evals、skills、作业类查询 | 13、14、15、16 |
| §8.18.3 D 表 | batches 两种、fine-tuning、video、eval runs、assistants runs、interactions background | 17、18、19、20 |
| §8.18.4.1 | background | 9 |
| §8.18.4.2 | input_items | 8 |
| §8.18.4.3 | WebSocket `/v1/responses` | 11（被拒帧写 audit，OD-10） |
| §8.18.4.4 | compact | 8 |
| §8.18.4.5 | 状态补充 queued、cancelled | 3、9 |
| §8.18.4.6 | conversation | 8 |
| §8.18.5.1–§8.18.5.5 | 会话许可、预先武装、回合上界、结算与断开、会话状态 | 10 |
| §8.18.6.1–§8.18.6.3 | 数据、状态机、轮询归属与 fencing | 1、16 |
| §8.18.6.4 | batch 上传时计算上界 | 13、17 |
| §8.18.6.5–§8.18.6.7 | 取消、时限、级联规则 | 16（级联规则中 team 与 deployment 删除的拒绝由 P2 `CascadeConflict` 已有用例，Task 16 补 `async_pending` 引用的断言） |
| §8.18.7.1–§8.18.7.4 | 数据、状态机、1:N 引用与路由、所有权 | 1、12、13 |
| §8.18.7.3 末段 | `PassthroughRouteAcl` 的 key 级路由允许与禁止列表由 passthrough 执行 | 1、24 |
| §8.18.7.5 | 存储时长计量 | 14 |
| §8.18.8 | 附属子调用 | 23（契约于 P8 Task 43 回写：`reject`、`AttachedCall` 字段、`parent`） |
| §8.18.9 | provider passthrough、用量解析、费用上界、配置端点、`auth`、匹配优先级、资源作用域 | 24、25、26（头策略 OD-11） |
| §8.23.11 | Response polling（取代旧 `polling_via_cache`） | 9、29（附录记"由 §8.18.4.1 取代"） |
| §6.5 新增错误 | 映射表 | 8、11 |
| §9 本阶段表 | responses、response_items、response_events、provider_conversations、managed_resources(+bindings)、async_jobs、batch_input_bounds、passthrough_endpoints | 1 |
| §10 事务次数表 | Responses background、Session、AsyncJob、Resource 行 | 9、10、16、12、13（各任务的提交次数断言）、28 |
| §11 P4 行 | 缓存不同 ID、incomplete/failed、旧 id 404、ServiceAccount、非创建者 404、realtime、background、异步作业、托管资源、embeddings fan-out | 7、8、9、10、12、16、28 |
| A.2-g01（moderations、rerank） | 两族 | 21 |
| A.2-g02 | Responses、Realtime、Live（除 cursor 三条） | 7–11、OD-2 |
| A.2-g04 | Google 原生、countTokens、Interactions | 20、22 |
| A.2-g05 | Images、Audio、Video、OCR | 19（video）、21 |
| A.2-g06 | Files、Batches、Fine-tuning | 13、17、18、19 |
| A.2-g07（vector stores） | vector stores 与 files | 14（RAG、search 归 P9） |
| A.2-g08 | Assistants、Threads、Containers、Evals | 15、20 |
| A.2-g10 | `/utils/*` 四条 | 22 |
| A.2-g11 | Passthrough 44 条（除 systemone 三条见 OD-3） | 24、25、26 |
| A.3.3 hook 行 | responses_id_security、managed_files、managed_vector_stores、batch_rate_limiter、batch_enqueued_tokens | 5、7、12、14、17 |
| A.3.3.1 D-BT1、D-BT2 | batch 的 tpd 预占与 enqueued tokens 释放 | 17（含补建 `ScopeKind::EnqueuedTokens`，P2 并未交付） |
| A.4.1 | `/v1/utils/*` 端点 | 22 |
| 路线图 P0-R 转来 | `failed_job_billing = charged|free` | 19 |
| 路线图后台任务归属 | Responses 清理、异步作业轮询、托管资源补偿、存储计量、延迟 crypto-shred 前置 | 8、16、12、14、27 |
| 路线图 live 欠账 | P4 live 用例登记 | 29 |
| 路线图 E-T31-2 ③ | G3 完整混合负载重测场景 | 28 |
| 设计 ADR-011、022、033、034 | 写入 | 29 |
| §8.18.9 用量解析（请求推导上界） | `request_limits`、`derived_bound`、封顶与 `capped_from` | 后续 E-FU-1 |
| §8.18.3 A 表 vector store search | `VECTOR_STORE_SEARCH` 形态，每查询一个 `SearchQueries` 加查询字节上界 | 后续 E-FU-2 |
| §8.18.7.5 重复挂载 | 唯一索引与 400 映射 | 后续 E-FU-3 |
| §8.18.7.5 文件复制 | `FileCopier`、`adopt_binding`、注入 | 后续 E-FU-4 |
| §8.18.6.7 team 删除的托管资源 | `TeamDeleted` 落地：级联内 active 资源转 `deleting`，补偿异步删除，shred 放行 | 后续 E-FU-5 |
| §8.18.9 UD-28 第 8 步 封闭表 | 8 个云 provider 前缀与 `Handler`（`hosted_vllm` 目录 provider） | 后续 E-FU-6（用户裁定 45，lane passthrough-cloud） |
| §8.18.9 UD-28 第 8 步 模型解析与上游模型替换 | azure 路径段、bedrock 模型段编码、nvidia_nim 组段、watsonx `model_id`、请求体 `model` | 后续 E-FU-6 |
| §8.18.9 UD-28 第 8 步 凭证 | `resolve_deployment`（所有者与 origin 检查、AD 主机、SigV4 签名、bedrock 官方主机与区域） | 后续 E-FU-6 |
| §8.18.9 UD-28 第 8 步 转发头与 API 版本 | 不声明协议头；`api-version` 白名单与重复拒绝、watsonx `version` | 后续 E-FU-6 |
| §8.18.9 UD-28 第 8 步 watsonx 作用域 | 强制 deployment `project_id`/`space_id` | 后续 E-FU-6 |
| §8.18.9 UD-28 第 8 步 计费 | 无价与不计量路由在准入前以 `price_required` 拒绝，`Rater` 回退模型，bedrock 与 watsonx 解析器 | 后续 E-FU-6 |
| §8.18.9 UD-28 第 8 步 不适用 | codex×2、gigachat、langfuse、milvus、openai_passthrough、typesafe 逐行理由，parity 夹具 `g11-provider-passthrough` | 后续 E-FU-6 |
| §8.18.9 UD-28 第 8 步 文档 | data-plane OpenAPI `provider-passthrough` 族 | 后续 E-FU-6 |
| §6.1 删除 Organization 行 组织私有凭证 crypto-shred | 同事务登记 `org_credential_shred`，team shred 全部完成后清空凭证密文与包裹密钥，审计与 revision | 30（E-FU-7） |
| §6.1 删除 Organization 行 错误路径 | 组织被占用 `Busy`、组织未删除 `OrgLive`、team shred 未完成 `TeamShredsPending`、完成写失败整体回滚、旧 leader 被围栏 | 30 |
| §8.16 `dek_crypto_shred` 行 | 同一任务先 team 后组织，幂等，崩溃安全，shred 后的行不进 KEK rewrap | 30 |
| §8.12 `[http.record]` 打标 | 作业轮询的 provider 调用在提交请求的 `request_id` 任务域内 | 31（E-FU-8） |
| §8.18.6.3 轮询归属 | 领取读 operation 的 `request_id`，`poll_one` 包住整次轮询 | 31 |
| §8.18.10 FileCopier 副本删除失败 | 同处写墓碑 `lost_provider_copies`，字节核对失败的副本经 `CopyFailed.left` 同路删除 | 33（用户裁定 80） |
| §8.18.10 墓碑重试 | 补偿循环以 attempts CAS 领取，绑定退避，成功写审计，用尽预算 `exhausted` 并告警 | 33 |
| §8.18.10 墓碑与 shred | `pending` 墓碑阻止 team DEK shred 与组织凭证 shred，计入删除组织的 409 | 33 |
| §8.18.6.7 删除组织的私有 deployment 绑定 | 有存活绑定时 409（数量与资源种类），不写任何行 | 32（用户裁定 79） |
| §8.18.6.7 删除组织 错误路径与并发 | deployment `FOR UPDATE` 后计数，资源 `deleted` 后放行，其他组织不受影响 | 32 |

### 反向（任务 → 设计条目）

| 任务 | 追溯到 |
|---|---|
| 1 | §9 本阶段表，§8.15、§8.18.4.1、§8.18.6.1、§8.18.6.4、§8.18.7.1、§8.18.9 的列定义，OD-4 |
| 2 | §8.18.3 A 表协议列，A.2-g01/g04/g05/g10 |
| 3 | §8.18.3 B、C、D 表与 §8.18.4、§8.18.4.5 |
| 4 | §8.18.1 provider 端口段与形态二至四 trait |
| 4b | §7.4.7 收窄规则，§8.18.3 A 表 `/calls` 的 `webrtc_allowed`、`max_call_seconds`，§8.18.4.4 compact 声明，§8.18.4.6 conversation 声明，§8.18.5.3 `max_response_output_tokens`，§8.18.3 D 表 agent 费用上界与 `failed_job_billing`（P0-R 转来） |
| 5 | §8.15 段 2、3、6、8，§8.18.4 的存储部分 |
| 6 | §8.15 段 6 的删除并发边界与段 7，§4.2 第 5、8 步，§8.18.1 `BillingService::{admit, settle}` 的 effects，§8.18.4.1 queued 行与准入同事务 |
| 7 | §8.15 段 1、2、4、5、6、7、9、10，§4.3 |
| 8 | §8.15 段 6、8，§8.18.4.2、§8.18.4.4、§8.18.4.6，§6.5 |
| 9 | §8.18.4.1（含执行者丢失与取消无响应的恢复钩子），§8.23.11，§10 background 行，§11 background 行 |
| 10 | §8.18.5 与 §8.18.5.4 七行结算表，§4.2 Session，§10 Session 表（含 `settle_and_arm` 单事务），§11 realtime 行，OD-6、OD-14 |
| 11 | §8.18.3 B 表与 A 表 realtime 行，§8.18.4.3，`/calls` 说明，§8.18.2 帧上限，§6.5 SessionLimitReached |
| 12 | §8.18.7.1–§8.18.7.4，§8.18.2 能力级路由，§11 托管文件行 |
| 13 | §8.18.2 上限表与 multipart，§8.18.6.4，§8.18.3 C 表 files，A.2-g06 |
| 14 | §8.18.3 C 表 vector stores，§8.18.7.5，A.2-g07 |
| 15 | §8.18.3 C 表 assistants、containers、evals、skills，A.2-g08 |
| 16 | §8.18.6.1–§8.18.6.3、§8.18.6.5–§8.18.6.7，§10 AsyncJob 行，§11 异步作业行 |
| 17 | §8.18.3 D 表 batches，§8.18.6.4（OD-13），A.3.3.1 D-BT1、D-BT2（含补建 `EnqueuedTokens` 作用域），A.3.3 batch hook |
| 18 | §8.18.3 D 表 batches（网关执行），§8.18.0 网关自执行行 |
| 19 | §8.18.3 D 表 fine-tuning、video，路线图 P0-R 转来项 |
| 20 | §8.18.3 D 表 eval runs、assistants runs、interactions background，A.2-g04 interactions |
| 21 | §8.18.3 A 表媒体族，§7.5.4，A.2-g01/g05 |
| 21b、21c、21d、21e | OD-1 的 openai、azure、google、anthropic 参考适配器（realtime、files、batches、fine-tuning、vector stores、images、audio、moderations、video、assistants、containers、evals、generateContent、Live、skills），§8.18.1 provider 端口段 |
| 22 | §8.18.3 A 表 generateContent、countTokens，A.2-g04、g10，A.4.1 |
| 23 | §8.18.8，§8.18.1 `AdmissionBatch` 与 `OperationSpec` |
| 24 | §8.18.9 前五条与头策略（OD-11），§8.18.7.3 末段 `PassthroughRouteAcl`，§8.18.2 上限，§5.2 出站策略，A.2-g11 |
| 25 | §8.18.9 用量解析与 batch 登记，A.2-g11 |
| 26 | §8.18.1 Session 表末行，§8.18.3 B 表末行，A.2-g11 ws 路由 |
| 27 | §4.1 SIGTERM，§8.12，§8.16 P4 行，§8.9 基数约束，OD-6、OD-9（只装配，不新增字段与恢复逻辑） |
| 28 | §11 P4 行与协议一致性，§10 embeddings 事务行，路线图 E-T31-2 ③ |
| 29 | §14 ADR，路线图退出条件与 live 欠账，附录 A.2/A.3 状态，OD-4/5/6/9/10/13 回写，路线图与设计 A.3.3.1 对 P2 `enqueued_tokens` 的更正 |
| 30 | §6.1 删除 Organization 行（组织私有凭证延迟 crypto-shred），§8.16 `dek_crypto_shred` 行，§8.13 KEK rewrap |
| 31 | §8.12 `[http.record]` 打标，§8.18.6.3 轮询归属 |
| 32 | §8.18.6.7 删除组织的私有 deployment 绑定（用户裁定 79） |
| 33 | §8.18.10 丢失副本墓碑与重试（用户裁定 80），§6.1 与 §8.16 shred 前置条件 |

### 核对范围与结论

**核对范围**：路线图 P4 节（目标、入口修订、覆盖、退出、P0-R 转来项）、路线图对照表中归 P4 的行（§4.2、§7.5.4、§8.15、§8.18.0–§8.18.9、§8.23.11、A.2-g01/g02/g04–g08/g10/g11、A.3.3、A.3.3.1 的 D-BT1/D-BT2、A.4.1 utils）、后台任务归属 P4 行、设计 §8.15 全文、§8.18 全文、§8.23.11、§10 与 §11 的 P4 行，P3 计划的 Interfaces 与执行期裁定（D4、D8、D11、D22–D24、D39、D41–D46，E-T21-1/2、E-T22-1、E-T26-3、E-T29-1、E-LIVE-1），P6 计划 Interfaces 中 `Gate` 与 `FeatureId` 部分。

**结论**：正向与反向各条均有对应，无遗漏、无超范围，但有 4 处显式拆出而未排任务，已列入开放决策：A.2-g02 的 cursor 三条（OD-2）、§7.5.4 的 SystemOne↔Decisions 与三条 systemone 透传（OD-3）、§8.18.3 A 表的 RAG 与 search（路线图归 P9，不属 P4）。其余设计条目全部有任务承接。

**与实际代码的一处偏差记录**：派发说明称"四种管道形态在 P3 已有"。核对代码，P3 只落地了 Call 形态（`CallPipeline<E: CallEndpoint>`、`PipelineServices`），`SessionEndpoint`、`ResourceEndpoint`、`JobEndpoint`、`ManagedResourceService`、`AsyncJobService`、`accept_async` 与 `SettleEffect` 均不存在，仅 P0 的四个状态机（`ResponseState`、`SessionState`、`ResourceState`、`AsyncJobState`）与 operation 的 async_pending 迁移已在 domain。本计划按实际代码起草，Task 4、6、10、12、16 补齐这些骨架。`billing_operations` 已含 `response_saved`、`async_job_id`、`session_id` 三列（P2 预留），Task 1 不重复添加。

**writing-plans 自审**：（1）覆盖：对照表无空行。（2）步骤：每步一个可检查动作，签名与测试名已定，未写函数体。（3）类型一致：`Access`（Task 5）被 Task 12 复用，`SettleEffect` 在 Task 6 建立、Task 12 与 16 追加，`settle` 只有一个签名，`CallEndpoint` 钩子在 Task 7 定义、Task 9 与 12 消费。（4）Review Focus 五条均在所属任务 Step 1 有对应测试名。（5）比例：设计中 P4 直接范围约 600 行密集条文，本计划含两张对照表与开放决策，代码块只有目录树，无函数体。

### 收尾核对（Task 29，2026-11-09）

**核对范围**：正向表全部行对照实际提交与各任务报告，反向表 1 至 29 对照提交列表，裁定行 E-T1-1 至 E-T27-8 对照设计 §8.18.10 与 `adr_037`。

**结论**：每条设计回写项都登记在设计 §8.18.10（裁定来源逐条在其中引用），无设计、计划、代码三者不一致的已知项，但有以下偏差显式记录：
- 正向表"设计 ADR-011、022、033、034 写入"：这四个编号在设计正文里没有可引用的定义，ADR 以实际决定内容写成 `adr_037_p4_endpoint_families.md`，并在路线图覆盖行保留原写法。
- 正向表"延迟 crypto-shred 前置检查"（路线图后台任务归属行）原先未做；2026-11-10 已由 `deferred_effects` 与 leader 任务 `dek_crypto_shred` 实现，见设计 §6.1 回写与 `.superpowers/sdd/p4-followup-dek-shred-report.md`。
- 反向表 27：`ManagedResourceReconcile` 与 poller 为每实例本地循环，leader 任务只有 `responses_cleanup` 与 `storage_meter`。
- 反向表 28：`p4_exit.rs` 计划名字中六个未写（验证欠账），三个 live 门控，一个（`legacy_response_id_is_404`）为进程级真实用例。
- 附录 A.2 只改了不依赖真实字节的三条 `/utils/*` 行，其余保持"实现中"（E-LIVE-1）。`xtask parity` 与 `docs/parity/ledger.toml` 的工具层（P12 Task 5）未落地，Step 3b 写作"工具层落地后补做"，不阻塞阶段代码退出。 **[收尾核对 2026-12-05]**：`xtask parity` 与 `docs/parity/ledger.toml` 已存在（P12 Task 5 已落地），Step 3b 的前提已满足，补做归 P12 回填（Task 42a-f）。
- 待用户裁定（均未改行为）：provider 内置 passthrough 通配路由；官方 SDK WebSocket 子协议密钥认证缺口；（`gemini_count_tokens_builds_request` 已按用户裁定（UD-29）从计划删除，`FileCopier` 已于 2026-11-10 裁定并实现，见 E-FU-4）。 **[收尾核对 2026-12-05]**：两项都已实现：内置 provider 透传通配路由（UD-28 封闭表，用例 `api_http::passthrough_routes::builtin_provider_routes_serve_the_group_the_request_names_after_authentication`）；SDK WebSocket 子协议密钥认证（用例 `api_http::realtime_routes::websocket_accepts_the_key_in_the_sdk_subprotocol_on_every_route`、`api_http::passthrough_ws_routes::ws_passthrough_accepts_the_sdk_subprotocol_key_and_never_sends_it_upstream`）。

**阶段全量门禁**：见任务 29 报告（本阶段只跑了涉及 crate 的 fmt、clippy、deps、sqlx-prepare 检查与过滤测试批；全量 `cargo test` 与 llvm-cov 的结果在报告里如实说明）。

### 匹配性审查与修订记录（2026-11-05，设计 ↔ 计划审查后修订）

审查结论为"需修订后启动"，本次修订逐条先对照真实代码再改，任务数由 29 变为 34（新增 Task 4b 与 Task 21b、21c、21d、21e，Task 21b–21e 合写在同一节、各自独立评审与提交）。对照表已同步更新：正向表新增 `§8.18.7.3 末段` 行并调整 §8.15 段 6、§8.18.1 provider 端口、§6.5 与 §8.18.2 错误映射（只归 Task 8 与 Task 11）、A.3.3.1 的 D-BT 行，反向表新增 4b、21b–21e 并改写 6、9、10、17、24、27、29 的追溯。修订后双向仍一一对应，无遗漏无超范围。

已落实的修订（括号为审查编号）：(1) Task 6 同时引入 `AdmitEffect` 与 `SettleEffect`，父资源 `FOR SHARE` 与 queued 行进准入事务，Task 7、9、17 改走该入口。(2) Task 6、7、10 的 Interfaces 按真实签名重写：`CallEndpoint` 的静态钩子、`CallPipeline<E, A>`、`domain::authz::Role`、`BillingEvent::SettleNotInvoked`、`CallPlan.ops` 与 Task 23 的关系、Task 7 是新建端点与路由。（3）Task 10 增加 `settle_and_arm` 与 `arm`，补 ports 与 infra 文件和 `sqlx-prepare`。(4) Task 1 补 `billing_operations.response_id`、`enqueued_token_reservations`、`managed_resources.internal_id` 与 `async_jobs.internal_id`（解决 uuid 与 text 的取舍，账本用内部 uuid）、`api_keys` 的 passthrough 路由列；核实 `ScopeKind` 确无 `EnqueuedTokens`，Task 17 补 `ScopeKind`、`ReserveEnqueued`、`ReleaseEnqueued`、Redis 整批计入；被拒帧改写 audit（OD-10）。(5) Task 9 补 `ExpiredOpHook`、`BackgroundRecovery`、`CancelSweeper` 与测试。(6) 路由归属：创建归 Task 7，cancel 与流式 GET 归 Task 9。(7) Task 24 改用独立头策略（OD-11）。(8) Task 4b 统一扩展 `DeploymentParams`，Task 4 不再把 webrtc 放进 `Capabilities`。(9) Task 24 补 `PassthroughRouteAcl`。(10) Task 13 的流式接口移到 `ports::upload`。Task 6 的迁移范围按 `grep` 门禁写全，并选定"effects 随 `Ticket` 携带、`settle` 签名不变"以降低改动面。OD-1 拆成 Task 21b–21e。并行性改为门控链 `6 → 7 → 8 → 9 → 12 → 16 → 10 → 23`。补充的测试与小项：Task 10 七行表与 Gemini Live，Task 7 缓存仅无状态文本与 id 随机性，Task 8 的 404 一致性，Task 12 的目录相容与托管 id，Task 18 的分片策略（OD-12），错误映射提前到 Task 8，OD-6 配置默认值，Task 5 的状态冗余，JSONPath 选型后移到 Task 25。

**与审查意见有出入或无法完全照办的项**：（a）审查要求测试"id 非单调"，但设计规定 `resp_` 加 ULID，ULID 的时间戳前缀天然单调，只能断言随机部分不可预测且无递增模式，Task 7 与 Task 12 按此写。（b）审查列出的 `PartPlan`、`PriceOverride` 在代码中不存在，本计划从未新增对它们的依赖，价格覆盖改引用 `domain::cost::version` 与 `ServiceUnit::TrainingTokens`。（c）审查列出的 `SettlementBatch {` 与 `service.settle(` 数量与实际 grep 不完全一致（例如 `billing/recovery.rs` 在 tests 中有 7 处而非 3 处，`.settle(` 还含限流器的同名调用），计划以 `grep` 为完成门禁而不是写死数字。（d）`GatedConfig::Routes` 属于轨 C 的 P6 Task 2，本分支没有，Task 24 的 `to_gated_config` 因此是条件交付。（e）Task 4b 中"§7.4 schema"是否需要同步取决于 `infra-providers-compat` 的 spec 是否维护独立的 `[deployment]` 键集，需执行时读 `spec.rs` 才能确定，计划写成条件步骤。（f）OD-10 至 OD-14 是新发现的设计空白，计划给出推荐但未自行发明，待设计方决定。

## 设计 ↔ 计划对照表（逐节补行，2026-12-05）

主表沿用上文，未改动。本表补齐 spec（`docs/superpowers/specs/2026-10-31-rust-rewrite-design.md`）每个 `##`/`###` 小节中主表没有以 `§<节号>` 列出的 44 节，每节一行。判定方法：在本计划正文（对照表以外）查找该节及其子节的 `§` 引用，按所在的任务标题归入"计划内"；没有引用的记"不在计划内"，并按路线图"设计 ↔ 计划对照表"的阶段列写明交付归属。"引用其他阶段已交付的内容"表示本计划在任务或说明中引用该节（接口、前置条件或约束），交付仍归路线图所列阶段。

| 设计条目 | 本计划中的对应 | 归属与说明 |
|---|---|---|
| §1 意图与背景 | 不在计划内：跨阶段约束或总述，本计划不单独排任务（计划正文无 §1 及其子节的引用） | 路线图 跨阶段→P12 |
| §2 目标 / 非目标 / 反目标 | 计划内（跨阶段约束，本计划遵守）：「Global Constraints」一节、Task 28 | 路线图 跨阶段 |
| §2.1 目标（V1 = 一刀切上线版本 = 全量能力对等） | 不在计划内：跨阶段约束或总述，本计划不单独排任务（计划正文无 §2.1 及其子节的引用） | 路线图 跨阶段→P12 |
| §2.2 非目标 | 不在计划内：跨阶段约束或总述，本计划不单独排任务（计划正文无 §2.2 及其子节的引用） | 路线图 P11（+跨阶段约束） |
| §2.3 反目标（技术上能跑但视为失败） | 不在计划内：跨阶段约束或总述，本计划不单独排任务（计划正文无 §2.3 及其子节的引用） | 路线图 跨阶段 |
| §2.4 零 Python 范围与许可证约束 | 计划内（引用其他阶段已交付的内容，不在本计划交付）：「Global Constraints」一节 | 交付归属 P0（+P11、P12） |
| §3 约束 | 不在计划内：跨阶段约束或总述，本计划不单独排任务（计划正文无 §3 及其子节的引用） | 路线图 P0（跨阶段约束） |
| §5.1 最终目录结构 **[设计方决定]** | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §5.1 及其子节的引用） | 交付归属 P0 |
| §5.3 运行时并发模型 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §5.3 及其子节的引用） | 交付归属 P1（+P3） |
| §6.2 RBAC | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §6.2 及其子节的引用） | 交付归属 P0（+P6、P7、P10） |
| §6.3 模型与路由域 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §6.3 及其子节的引用） | 交付归属 P2（+P3） |
| §6.4 用量与成本 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §6.4 及其子节的引用） | 交付归属 P0（+P2、P5、P8、P9） |
| §6.6 状态机 | 计划内（引用其他阶段已交付的内容，不在本计划交付）：Task 29 | 交付归属 P0 |
| §7.1 协议族 + 显式桥接 **[设计方决定]** | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §7.1 及其子节的引用） | 交付归属 P3 |
| §7.2 Provider 端口（`litellm-ports::provider`） | 计划内（引用其他阶段已交付的内容，不在本计划交付）：Task 4 | 交付归属 P3 |
| §7.3 Provider 覆盖策略 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §7.3 及其子节的引用） | 交付归属 P5（+P3） |
| §8.1 认证（app::auth + infra） | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.1 及其子节的引用） | 交付归属 P2（+P6） |
| §8.2 准入控制（Admission） | 计划内（引用其他阶段已交付的内容，不在本计划交付）：Task 17 | 交付归属 P0（+P2） |
| §8.3 Router（app::router） | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.3 及其子节的引用） | 交付归属 P0（+P3） |
| §8.4 推理管道（app::inference） | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.4 及其子节的引用） | 交付归属 P3 |
| §8.5 响应缓存（app::cache + infra） | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.5 及其子节的引用） | 交付归属 P3（+P9） |
| §8.6 插件扩展点（ports::plugin）**[设计方决定]** | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.6 及其子节的引用） | 交付归属 P3 |
| §8.7 Spend 账本（可靠计费） | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.7 及其子节的引用） | 交付归属 P2 |
| §8.8 成本与模型目录 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.8 及其子节的引用） | 交付归属 P0（+P1） |
| §8.10 MCP 网关（app::mcp + infra-mcp） | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.10 及其子节的引用） | 交付归属 P7 |
| §8.11 管理 API（api-http::admin） | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.11 及其子节的引用） | 交付归属 P10 |
| §8.13 凭证与 Secret | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.13 及其子节的引用） | 交付归属 P1 |
| §8.14 出站 HTTP | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.14 及其子节的引用） | 交付归属 P1 |
| §8.17 授权机制 **[决定：实现授权机制；细节为设计方决定]** | 计划内（引用其他阶段已交付的内容，不在本计划交付）：「与 P6 的接口点（授权门控 `FeatureId`）」一节 | 交付归属 P6 |
| §8.19 callback 集成 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.19 及其子节的引用） | 交付归属 P8 |
| §8.20 guardrail 框架 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.20 及其子节的引用） | 交付归属 P8 |
| §8.21 身份与单点登录 **[设计方决定，除注明者外]** | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.21 及其子节的引用） | 交付归属 P6 |
| §8.22 告警 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.22 及其子节的引用） | 交付归属 P8 |
| §8.24 智能路由 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.24 及其子节的引用） | 交付归属 P9 |
| §8.25 管理控制台 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.25 及其子节的引用） | 交付归属 P10 |
| §8.26 请求与错误日志 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.26 及其子节的引用） | 交付归属 P10 |
| §8.27 交付物（CLI、部署、扩展） | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.27 及其子节的引用） | 交付归属 P11 |
| §12 移植矩阵（官方 crate → 新 crate） | 不在计划内：跨阶段约束或总述，本计划不单独排任务（计划正文无 §12 及其子节的引用） | 路线图 跨阶段 |
| §13 一刀切上线 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §13 及其子节的引用） | 交付归属 P12 |
| §13.1 灾备 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §13.1 及其子节的引用） | 交付归属 P12（+P1） |
| §15 风险 | 不在计划内：跨阶段约束或总述，本计划不单独排任务（计划正文无 §15 及其子节的引用） | 路线图 跨阶段（P0-R） |
| §16 设计 Review 记录（三轮） | 不在计划内：跨阶段约束或总述，本计划不单独排任务（计划正文无 §16 及其子节的引用） | 路线图 不产生任务 |
| §16.1 原待定事项及其决定 | 不在计划内：跨阶段约束或总述，本计划不单独排任务（计划正文无 §16.1 及其子节的引用） | 路线图 跨阶段 |
| §17 留给实现者的事项 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §17 及其子节的引用） | 交付归属 P0-R |

### 双向审查结论

**核对范围**（2026-12-05，docs-closeout lane）：spec 全部 `##`/`###` 小节；本计划全部 31 个任务标题；上文主表、反向表与本表；路线图对照表的阶段列。

**正向（设计 → 计划）**：主表已覆盖的小节不变；本表补入 44 节，其中计划内 6 节（本阶段交付 0 节、跨阶段约束 1 节、引用其他阶段 5 节），不在计划内 38 节，每节写明原因与归属。计划内各行的归属由引用所在的任务标题或说明节得出，已逐行人工浏览确认引用指向该节；引用在任务以外的说明节（如 Global Constraints、裁定汇总）时记为该节。

**反向（计划 → 设计）**：本计划每个任务标题的编号都出现在对照表的首列或末列（范围写法按"a 至 b"展开后核对），没有无法追溯到设计条目的任务，无超范围项。

**不匹配清单与处理**：
- 无。"不在计划内"的各节在路线图中均归其他阶段，或属跨阶段约束与总述，本计划不承担交付。

结论：双向无未处理项；`~/.claude/hooks/check-plan-traceability.sh` 的 C3、C4 对本计划通过。

## 追加任务：responses_api_deployment（2026-12-06，用户裁定 ruling 69）

### Task 34: 续接请求先路由到父 Response 的 deployment（附录 A.3.6 `responses_api_deployment`，§8.3、§8.15）

**Files:**
- Modify: `crates/domain/src/router/select.rs`（`SelectionInput::origin_target`，在亲和之前、只在通过 ①–④ 的候选中生效）
- Modify: `crates/app/src/router/mod.rs`（`RouteRequest::origin`，填入 `SelectionInput`，命中时记 debug 事件）
- Modify: `crates/app/src/inference/responses.rs`（`ParentLink::origin` 取自通过可见性检查的父行 `origin_deployment`）
- Modify: `crates/app/src/inference/attempt.rs`（每次 attempt 从 `PreparedMeta.parent` 填 `RouteRequest::origin`）
- Modify: `crates/app/src/session/engine.rs`、`crates/app/src/session/helpers.rs`、`crates/app/src/subcall/runner.rs`（无父 Response 的路由请求：`origin: None`）
- Test: `tests/test_suite/suite/domain/router/select.rs`、`tests/test_suite/suite/app/router/affinity.rs`、`tests/test_suite/suite/app/router/fixture.rs`、`tests/test_suite/suite/app/router/priority_queue.rs`、`tests/test_suite/suite/app/responses/continuation.rs`、`tests/test_suite/suite/app/responses/mod.rs`

- [x] **Step 1: 测试**：`domain::router::select::origin_target_comes_before_affinity_only_when_it_passes_every_filter`；`app::router::affinity::a_continuation_returns_to_the_parents_deployment_while_it_is_healthy`、`a_continuation_routes_normally_when_the_parents_deployment_is_cooling`、`a_continuation_ignores_a_parent_deployment_outside_the_group_or_gone`、`a_continuation_never_leaves_the_continuity_domain_for_the_parents_deployment`、`a_parent_deployment_the_caller_may_not_use_is_never_chosen`；`app::responses::continuation::a_continuation_chain_stays_on_the_deployment_that_served_its_parent`（父资源可见性先于路由由既有 `continuation_requires_same_team_and_owner` 覆盖）。
- [x] **Step 2: 实现**（见 Files）。
- [ ] **Step 3: 编译与运行**：由协调者在编译槽内执行 `cargo test --release --test test_suite -- origin_target_comes_before_affinity a_continuation_ a_parent_deployment_the_caller_may_not_use`。
- [x] **Step 4: 回写**：设计附录 A.3.6 行改为"实现中"并列用例，阶段归属段后追加 [用户裁定 2026-12-06：ruling 69]，§8.3 亲和条目后追加一条。

### 设计 ↔ 计划对照表（ruling 69 补行）

| 设计条目 | 本计划中的对应 | 归属与说明 |
|---|---|---|
| §8.3 候选选择流程：父 Response 的 deployment 在 ⑤ 亲和之前、只在通过 ①–④ 时生效 | Task 34 | P4，ruling 69 |
| §8.3 连续性域：父 deployment 不越过连续性域 | Task 34 | P4，ruling 69 |
| §8.15 续接：父行先通过可见性检查，再读出 `origin_deployment_id` | Task 34 | P4，ruling 69 |
| 附录 A.3.6 `responses_api_deployment` 行 | Task 34 | P4，ruling 69 |

### 双向审查结论（ruling 69）

**核对范围**：设计 §8.3 候选选择与连续性域条目、§8.15 续接、附录 A.3.6 `responses_api_deployment` 行与 ruling 69 段；本节 Task 34。

**正向**：ruling 69 的每条要求（健康时钉选、不健康/不在组内/已移除时回到正常路由、不扩大 group、不越过连续性域、不绕过父资源可见性）在 Task 34 Step 1 都有用例。**反向**：Task 34 的每个改动文件都追溯到上表四行，无超范围项。**不匹配清单**：无。

## 设计 ↔ 计划对照表补行（用户裁定 2026-12-06：ruling 97，unpriced-admission lane）

| 设计条目 | 计划任务 / 实现 | 状态 |
|---|---|---|
| §8.2 E-T21-5 回写 ruling 97 ③：realtime client secret 的输出上限超过模型上限 400，不收紧 | `session::helpers::check_session_caps`（准入前）、`constrain` 只填缺省或 null；测试 `api_http::realtime_routes::short_lived_key_requests_are_refused_unless_unambiguous_and_bounded` | 已实现，待编译验证 |

### 双向审查结论（ruling 97 补行）

**核对范围**：本节一行与设计 §8.2 E-T21-5 段 ruling 97 回写的 ③。**正向**：有一行。**反向**：只追加该实现，可追溯。**不匹配清单**：WebSocket `session.update` 帧中 `max_response_output_tokens` 的收紧（`session::realtime::rewrite_client`）不在 ruling 97 列出的三项内，未改，见 lane 报告。

## 设计 ↔ 计划对照表补行（协调方按推荐裁定 2026-12-06：ruling 100，unpriced-admission lane）

| 设计条目 | 计划任务 / 实现 | 状态 |
|---|---|---|
| §8.2 E-T21-5 回写 ruling 100 ①：realtime `session.update` 输出上限超过 deployment 上限时拒帧、发 error 事件、会话保持、不计费 | `session::SessionEndpoint::refuse_client`、`session::realtime::RealtimeEndpoint::{refuse_client, rewrite_client}`、`session::engine` 客户端帧处理；测试 `app::session::realtime::a_session_update_above_the_output_cap_is_refused_and_the_session_stays_open`、`app::session::realtime::every_entry_point_arms_before_connect_and_keeps_the_cap` | 已实现，待编译验证 |

### 双向审查结论（ruling 100 补行）

**核对范围**：本节一行与设计 §8.2 E-T21-5 段 ruling 100 回写的 ①。**正向**：有一行；上节 ruling 97 补行中"`session.update` 收紧未改"的不匹配项由本行关闭。**反向**：只追加该实现，可追溯。**不匹配清单**：无。

## 设计 ↔ 计划对照表补行（ruling 78 与 ruling 101，docs-writeback lane，2026-12-06）

| 设计条目 | 计划任务 / 实现 | 状态 |
|---|---|---|
| §6.4 OD-15 条（ruling 23）：passthrough JSONPath `cost` 字段结算是管理员配置的唯一例外，必须受 `max_cost_per_request` 封顶（[用户裁定 2026-12-06：ruling 78]） | Task 25（用量解析器）；`passthrough::config::validate` 的 `ConfigError::ReportedCostUncapped`（已由 ruling 106 改名为 `UsageParserUncapped`），`metered` 按 `max_cost_per_request` 封顶 | 已实现（lane config-deps），待编译验证 |
| §8.18.9 配置定义的 passthrough：解析器读 `cost` 字段而未声明 `max_cost_per_request` 时写入 422（字段 `max_cost_per_request`），存量行在路由表重载时丢弃（失败关闭）（ruling 78） | Task 24（配置端点、create/patch/reload 同一校验）；测试 `http_identity::admin_passthrough::usage_parser_without_positive_max_cost_is_refused_on_create_and_patch`（ruling 106 改名并扩展；`jsonpath_reads_cost_only_when_the_cost_field_is_configured` 随 `reads_cost` 删除） | 已实现（lane config-deps），待编译验证 |
| §8.18.3 D 表 video 行：ruling 76 的管理 API 拒绝保持 422 `validation_failed`（字段 `params.failed_job_billing`）（[协调方按推荐裁定 2026-12-06：ruling 101] ①） | Task 19（`failed_job_billing`）；测试 `app::admin::models_admin::video_deployment_without_failed_job_billing_is_validation_error`、`http_identity::admin_models::video_deployment_without_failed_job_billing_is_refused_on_create_and_patch` | 已实现（lane config-deps），待编译验证 |
| §8.18.3 D 表 video 行：通配组 deployment 的适配器提供视频作业端口即视为视频类，必须声明 `failed_job_billing`（失败关闭）（ruling 101 ②） | Task 19；`ProviderDirectory::serves_video`、`litellm_domain::router::policy::check_failed_job_billing`；测试 `domain::router::p4_params::video_deployment_without_failed_job_billing_is_refused_and_any_other_passes` | 已实现（lane config-deps），待编译验证 |
| ruling 101 末句：kryptering 0.7.0 钉住预发布 `rsa 0.10.0-rc.19` 的未结欠账 | 不在本计划内：属 P6（SAML 引擎，adr_034），由 ruling 109 在 P6 计划立任务 | 不在计划内 |

### 双向审查结论（ruling 78 与 ruling 101 补行）

**核对范围**：设计 §6.4 OD-15 条中 ruling 78 段、§8.18.9 配置定义的 passthrough 条中 ruling 78 段、§8.18.3 D 表 video 行中 ruling 101 段；本计划 Task 19、24、25 与 progress.md 的 config-deps 两节。

**正向**：ruling 78 的两条要求（封顶例外、写入拒绝与重载丢弃）与 ruling 101 的两条要求（422 契约、通配组失败关闭）各有一行并指向实现与测试；ruling 101 的预发布依赖欠账写明归属 P6。**反向**：本节只登记 config-deps lane 已写入的实现，无新增任务，无超范围项。**不匹配清单**：ruling 106（passthrough 任一用量解析器都须声明 `max_cost_per_request > 0`）扩展了 ruling 78，其设计回写与本表补行由负责 §8.18.9 的 lane 完成，本 lane 不改 §8.18.9。

## 设计 ↔ 计划对照表补行（协调方按推荐裁定 2026-12-06：ruling 106，passthrough-pricing lane）

| 设计条目 | 计划任务 / 实现 | 状态 |
|---|---|---|
| §8.18.9 配置定义的 passthrough ruling 106 写入校验：任一用量解析器要求 `max_cost_per_request > 0`，缺失或为 0 时 422（字段 `max_cost_per_request`） | `passthrough::config::validate` 的 `ConfigError::UsageParserUncapped`（取代 ruling 78 的 `ReportedCostUncapped`，删除 `JsonUsageSpec::reads_cost`），`admin::passthrough::config_failure` 映射；测试 `http_identity::admin_passthrough::usage_parser_without_positive_max_cost_is_refused_on_create_and_patch` | 已实现，待编译验证 |
| §8.18.9 ruling 106 存量行：路由表重载时丢弃并记 WARN `passthrough_endpoint_uncapped` | `PassthroughConfigService::reload`；测试 `app::passthrough::config::usage_parser_without_positive_max_cost_is_refused_at_write_and_dropped_at_reload` | 已实现，待编译验证 |
| §8.18.9 ruling 106 结算：无价或未知模型按上限 `declared`，从不为 0；有价解析不超过上限 | 无代码改动（上限 > 0 后 `Rater` 的 `bound` 与 `max` 即该上限）；测试 `app::passthrough::usage::unpriced_or_unknown_model_parse_settles_declared_at_the_max_cost_never_zero`，既有 `parser_mismatch_does_not_charge_more_than_declared_max_cost` | 已实现，待编译验证 |
| §6.4 OD-15 ruling 78 段"只读 token 计数的解析器不受此限" | 回写为 ruling 106 作废该句；`app::passthrough::core::unresolvable_cost_under_hard_budget_is_unboundable_402` 改为内置 provider 形态的 Unboundable | 已回写 |

### 双向审查结论（ruling 106 补行）

**核对范围**：本节四行与设计 §8.18.9 ruling 106 条、§6.4 OD-15 条 ruling 106 注。**正向**：写入校验、重载丢弃、结算三项各有一行与用例。**反向**：改动文件（`app/passthrough/config.rs`、`app/admin/passthrough.rs`、`domain/passthrough/usage/jsonpath.rs` 删除 `reads_cost`）都追溯到上表。**不匹配清单**：内置 provider 路由不在 ruling 106 范围内，由 ruling 114 补行关闭。

## 设计 ↔ 计划对照表补行（协调方按推荐裁定 2026-12-06：ruling 107 与 ruling 113，passthrough-pricing lane）

| 设计条目 | 计划任务 / 实现 | 状态 |
|---|---|---|
| §8.18.9 配置定义的 passthrough ruling 107 创建必填：缺失或 null 时 422（字段 `cost_per_request`），不写行，显式 0 免费，`auth = none` 仍须写 0 | `api-http::admin::passthrough::PassthroughCreateBody::draft`（utoipa `required`）、`app::admin::passthrough::cost_unstated`；控制台创建表单 `cost_per_request` 必填；测试 `http_identity::admin_passthrough::endpoint_without_cost_per_request_is_refused_and_an_explicit_zero_is_free` | 已实现，待编译验证 |
| §9 `passthrough_endpoints` 行 ruling 107/113 DDL：`cost_per_request` `NOT NULL` 且去掉 `DEFAULT 0` | `scripts/schema.sql`（DDL 先行）；测试 `infra_postgres::p4_schema::passthrough_auth_none_is_global_and_credentialless`（未写价格的插入 NOT NULL 违例）；直接写表的测试插入（`server::p4_wiring`、`e2e::drills::rolling`、`infra_postgres::p4_schema`）写明 `cost_per_request`；`.sqlx` 由 slot 重新生成 | 已实现，待编译验证 |
| §8.18.9 ruling 113 存量：不设 `price_unstated`、读取 WARN、视图字段与 PATCH 守卫（ruling 107 存量条作废） | 无对应代码（有意不实现） | 已回写 |

### 双向审查结论（ruling 107、113 补行）

**核对范围**：本节三行与设计 §8.18.9 ruling 107 条（含 ruling 113 修订）、§9 表 `passthrough_endpoints` 行。**正向**：创建必填、DDL 与"不实现存量标记"各一行。**反向**：改动文件（`scripts/schema.sql`、`app/admin/passthrough.rs`、`api-http/admin/passthrough.rs`、控制台 `models.ts`、上述测试）都追溯到上表。**不匹配清单**：无。

## 设计 ↔ 计划对照表补行（协调方按推荐裁定 2026-12-06：ruling 114，passthrough-pricing lane）

| 设计条目 | 计划任务 / 实现 | 状态 |
|---|---|---|
| §8.18.9 费用上界 ruling 114 拒绝：每条内置 provider 路由在 deployment 上游模型无价或非 GET 路径不计量时准入前 `PRICE_REQUIRED` 拒绝，不发上游、不取凭证 | `passthrough::provider::priced_model`（从 `cloud_route` 抽出，云路由与其余路由共用）；测试 `app::passthrough::provider::a_builtin_route_with_an_unpriced_deployment_or_an_unmetered_path_is_refused_before_anything_is_sent`，既有 `a_cloud_route_the_gateway_cannot_price_or_meter_is_refused_before_anything_is_sent` | 已实现，待编译验证 |
| §8.18.9 费用上界 ruling 114 回退定价：响应模型缺失或无价时按 deployment 上游模型定价，从不为 0 | `PassthroughTarget.priced_model`（取代 `CloudRoute.model`），`Rater::new` 回退取它（`mod.rs`、`ws.rs`）；测试 `app::passthrough::provider::a_builtin_route_response_naming_an_unknown_model_settles_at_the_deployment_models_price` | 已实现，待编译验证 |
| §8.18.9 费用上界 ruling 114 不变项：有价但推导不出上界时按推理规则（软/无预算 0 预留，硬预算 Unboundable） | 无改动；既有 `app::passthrough::core::unresolvable_cost_under_hard_budget_is_unboundable_402`、`app::passthrough::usage::anthropic_request_is_bounded_by_its_own_size_and_max_tokens` | 不变 |
| 测试夹具 | 内置路由测试的 deployment 改用目录有价模型（`gpt-4o`、`claude-haiku-4-5-20251001`）：`app::passthrough::provider`、`api_http::passthrough_routes`；断言未放宽 | 已改 |

### 双向审查结论（ruling 114 补行）

**核对范围**：本节四行与设计 §8.18.9"费用上界" ruling 114 条及 ruling 106 条末句。**正向**：拒绝、回退定价、不变项各一行。**反向**：改动文件（`app/passthrough/{provider,mod,ws,config}.rs`、上述测试）都追溯到上表。**不匹配清单**：无。

## 设计 ↔ 计划对照表补行（协调方按推荐裁定 2026-12-06：ruling 119，unpriced-families lane，re-audit I3）

| 设计条目 | 计划任务 / 实现 | 状态 |
|---|---|---|
| §8.18.9 ruling 119 解析器：`Cursor` 只认领 `/v0/` 下的 GET（免费），写操作不认领 | `domain::passthrough::usage::unit::Cursor::applies`、`CURSOR_READS`（取代按方法匹配的 `CURSOR_OPERATIONS`）；测试 `domain::passthrough::usage::usage_parser_cursor_meters_reads_as_free_and_does_not_claim_writes` | 已实现，待编译验证 |
| §8.18.9 ruling 119 拒绝：Cursor 写操作在读模型、取凭证、准入、上游之前以 `PRICE_REQUIRED` 拒绝；ruling 114 非计量写检查前移（ruling 118 价格存在性优先） | `app::passthrough::provider::metered_or_refused`（从 `priced_model` 拆出，`provider_target` 中先于 `request_model`）；测试 `app::passthrough::provider::a_cursor_write_is_refused_price_required_and_nothing_is_sent` | 已实现，待编译验证 |
| §8.18.9 现状记录：Cursor GET 不点名模型，目前在 `provider_target` 以 400 拒绝 | 无改动（不在 ruling 119 内，设计已登记） | 已回写 |

### 双向审查结论（ruling 119 补行）

**核对范围**：本节三行与设计 §8.18.9 ruling 119 条。**正向**：解析器、拒绝、现状记录各一行。**反向**：改动文件（`domain/passthrough/usage/unit.rs`、`app/passthrough/provider.rs`、上述两个测试文件）都追溯到上表。**不匹配清单**：无。

## 设计 ↔ 计划对照表补行（协调方按推荐裁定 2026-12-06：ruling 123、ruling 125 与 ruling 100 的 Gemini 方言，realtime-frames lane）

| 设计条目 | 计划任务 / 实现 | 状态 |
|---|---|---|
| §8.18.5.5 白名单 ruling 123 前置：引擎先拒绝后计数，被拒帧不转发、不计入窗口，会话保持 | `session::engine` 客户端帧处理（`refuse_client` 移到计数之前）、`session::SessionEndpoint::refuse_client` 文档；测试 `app::session::realtime::realtime_unknown_client_event_or_session_key_is_refused_unsent` | 已实现，待编译验证 |
| §8.18.5.5 白名单 ruling 123 ①：OpenAI Realtime 事件类型闭集与逐层字段白名单（拒绝 mcp 工具与 item、`prompt`、自定义音色、URL 图片） | `session::realtime::{REALTIME_EVENTS, Shape, refused_field, realtime_refusal}`、`RealtimeEndpoint::refuse_client`；测试 `app::session::realtime::realtime_client_events_go_upstream_only_inside_the_allowlist`、`realtime_unknown_client_event_or_session_key_is_refused_unsent` | 已实现，待编译验证 |
| §8.18.5.5 白名单 ruling 123 ①：`response.create` 输出上限超过 deployment 上限拒绝（ruling 100 补齐） | `session::realtime::realtime_refusal`；测试 `app::session::realtime::realtime_client_events_go_upstream_only_inside_the_allowlist` | 已实现，待编译验证 |
| §8.18.5.5 白名单 ruling 123 ①：GA `audio.input.turn_detection` 也改写为 `create_response = false` | `RealtimeEndpoint::rewrite_client`（`TURN_DETECTION_PATHS`）；测试 `app::session::realtime::a_ga_turn_detection_in_a_session_update_still_leaves_responses_to_the_gateway` | 已实现，待编译验证 |
| §8.18.5.5 白名单 ruling 123 ①：`session.model` 改写为 deployment 上游模型 | `infra_providers_openai::realtime::pin_session_model`；测试 `infra_providers::openai_responses_realtime::a_session_update_naming_another_model_goes_upstream_with_the_deployment_model` | 已实现，待编译验证 |
| §8.18.5.5 白名单 ruling 123 ②：Gemini Live 恰好一条已知消息、逐层字段白名单、内容与工具走 generateContent 闸门 | `session::realtime::{LIVE_MESSAGES, live_refusal}`、`GeminiLiveEndpoint::refuse_client`、`inference::gemini_native::reject_live_pointers`（`inference::media_gate::is_data_url` 改为 `pub(crate)`）；测试 `app::session::realtime::gemini_live_messages_go_upstream_only_inside_the_allowlist`、`gemini_live_unknown_frame_or_setup_key_is_refused_unsent` | 已实现，待编译验证 |
| §8.18.5.5 白名单 ruling 123 ②：Gemini `maxOutputTokens` 超过上限拒帧不收紧（重审 I7，ruling 100） | `GeminiLiveEndpoint::{refuse_client, rewrite_client}`（删除 `.min(cap)`）；测试 `app::session::realtime::gemini_live_setup_above_the_output_cap_is_refused_and_not_forwarded` | 已实现，待编译验证 |
| §8.18.5.5 白名单 ruling 123 ③：`client_secrets`、`transcription_sessions` 请求体白名单，准入前 400 | `session::realtime::helper_body_refusal`、`session::helpers::RealtimeHelpers::named`；测试 `api_http::realtime_routes::realtime_client_secret_unknown_session_key_is_refused`，既有 `helper_bodies_are_judged_as_the_one_document_the_upstream_reads` | 已实现，待编译验证 |
| §8.18.5.5 ruling 125：短期密钥寿命超出 `10 ..= max(max_call_seconds, 10)` 准入前 400，不截断 | `session::helpers::{check_key_lifetime, key_seconds, constrain}`（删除 `clamp_number`）；测试 `api_http::realtime_routes::a_short_lived_key_outside_the_longest_call_is_refused_not_shortened`，既有 `short_lived_key_requests_are_refused_unless_unambiguous_and_bounded`（请求体寿命改为 60） | 已实现，待编译验证 |

### 双向审查结论（ruling 123、125 补行）

**核对范围**：本节九行与设计 §8.18.5.5"客户端帧与 helper 请求体白名单"条（① ② ③ 与 ruling 125 句）。**正向**：前置规则、OpenAI 白名单、`response.create` 上限、GA turn detection、模型改写、Gemini 白名单、Gemini 上限、helper 白名单、密钥寿命各一行。**反向**：改动文件（`app/session/{realtime,engine,helpers,mod}.rs`、`app/inference/{gemini_native,media_gate,mod}.rs`、`infra-providers-openai/src/realtime.rs` 与上述测试）都追溯到上表。`infra-providers-google/src/live.rs` 未改：`pin_model` 已把 `setup.model` 固定为 deployment 模型，其余字段由 app 层白名单把关。**不匹配清单**：无。

## 设计 ↔ 计划对照表补行（协调方按推荐裁定 2026-12-06：ruling 132，realtime-frames lane）

| 设计条目 | 计划任务 / 实现 | 状态 |
|---|---|---|
| §8.18.5.5 ruling 132 ①：`sessionResumption.handle` 保持拒绝 | `session::realtime::LIVE_RESUMPTION`（未改）；测试 `app::session::realtime::gemini_live_messages_go_upstream_only_inside_the_allowlist` | 已实现，待编译验证 |
| §8.18.5.5 ruling 132 ②：参数 `realtime_transcription_models` 与写入校验（名称、有价） | `domain::router::policy::{DeploymentParams.realtime_transcription_models, DeploymentParams::validate, check_transcription_models, PolicyError::{TranscriptionModelName, TranscriptionModelUnpriced}}`、`app::admin::models::check_deployment`；测试 `domain::router::p4_params::realtime_transcription_models_must_be_named_and_priced`、`app::admin::models_admin::realtime_transcription_model_without_price_is_validation_error` | 已实现，待编译验证 |
| §8.18.5.5 ruling 132 ②：未声明或未指名的转写模型拒帧并写明字段 | `session::realtime::{transcription_refusal, TRANSCRIPTION_MODEL_REFUSED}`、`SessionOverrides.transcription_models`；测试 `app::session::realtime::a_transcription_model_the_deployment_does_not_declare_is_refused` | 已实现，待编译验证 |
| §8.18.5.5 ruling 132 ②：已声明模型缺目录条目时会话打开即拒绝 | `session::engine::{SessionPipeline::open, TRANSCRIPTION_UNPRICED}`；测试 `app::session::realtime::a_declared_transcription_model_without_a_price_refuses_the_session` | 已实现，待编译验证 |
| §8.18.5.5 ruling 132 ②：窗口上界加最贵转写上界，转写 usage 按指名模型计价 | `domain::session::turn_bound::transcription_bound`、`session::engine::{dearest_transcription, bound_turn, item_on, with_transcription, window_item}`、`SessionEndpoint::transcription_model`；测试 `app::session::realtime::a_conversation_window_bills_its_transcription_under_the_declared_model` | 已实现，待编译验证 |
| §8.18.5.5 ruling 132 ③：`transcription_sessions` 缺寿命填最长通话 | `session::helpers::{fill_expiry, constrain}`；测试 `api_http::realtime_routes::a_transcription_session_without_a_lifetime_lives_the_longest_call` | 已实现，待编译验证 |
| §8.18.5.5 ruling 132 ④：Gemini `thinkingConfig` 需显式预算且与输出上限之和不超 deployment 上限 | `session::realtime::{thinking_refusal, LIVE_THINKING, THINKING_REFUSED}`；测试 `app::session::realtime::gemini_live_thinking_goes_only_within_the_output_cap` | 已实现，待编译验证 |

### 双向审查结论（ruling 132 补行）

**核对范围**：本节七行与设计 §8.18.5.5"转写模型、续接句柄、密钥寿命与 Gemini 思考"条的 ① 至 ④。**正向**：① 一行，② 四行（参数与校验、拒帧、打开时缺价、上界与计价），③ 一行，④ 一行。**反向**：改动文件（`domain/src/router/policy.rs`、`domain/src/session/turn_bound.rs`、`app/src/admin/models.rs`、`app/src/session/{realtime,engine,helpers,mod}.rs` 与上述测试）都追溯到上表。**不匹配清单**：无。

## 设计 ↔ 计划对照表补行（协调方按推荐裁定 2026-12-06：ruling 130，closure-code-gaps lane）

| 设计条目 | 计划任务 / 实现 | 状态 |
|---|---|---|
| §8.18.6.8 `awaiting_input` 属"进行中"：读取回读、删除 409 `ResourceNotReady`（interactions 删除先于 provider 删除拒绝） | `domain::state::async_job::AsyncJobState::in_flight`（唯一列表），`app::jobs::async_jobs::{observe, delete}` 与 `app::jobs::runs`（删除 `running_states`）改用；测试 `domain::state_lifecycle::a_job_is_in_flight_while_running_awaiting_input_cancelling_or_finalizing_and_only_then`、`app::async_jobs::runs::deleting_an_interaction_awaiting_input_is_refused_before_the_provider_is_asked` | 已实现，待编译验证 |

### 双向审查结论（ruling 130 补行）

**核对范围**：本节一行与设计 §8.18.6.8 第 2 点的 ruling 130 注。**正向**：进行中列表、读取、删除与提交 tool outputs 的拒绝由一行覆盖。**反向**：改动文件（`domain/state/async_job.rs`、`app/jobs/{async_jobs,runs}.rs`、上述测试）都追溯到上表。**不匹配清单**：无。

## 设计 ↔ 计划对照表补行（ruling 76 seed 与 check-config 半，closure-docs lane，2026-12-06）

复审 2026-12-06c M3（T11）：上文 ruling 78 与 ruling 101 补行只登记了管理 API 的 422 一半，seed 文件与启动校验一半没有行。代码与用例已在树中，本节只补行。

| 设计条目 | 计划任务 / 实现 | 状态 |
|---|---|---|
| §8.18.3 D 表 video 行（[用户裁定 2026-12-06：ruling 76]）：seed 文件中未声明 `failed_job_billing` 的视频类 deployment 由 `check-config --seed` 以退出码 2 拒绝 | Task 19（`failed_job_billing`）；用例 `server::seed::check_config_refuses_seed_video_deployment_without_failed_job_billing` | 已实现，待 RC 运行 |
| §8.18.3 D 表 video 行（ruling 76）：启动时在 `bootstrap_config` 步骤以退出码 2 拒绝同样的 seed；seed 判定用内嵌目录 | Task 19；用例 `server::seed::seed_video_deployment_without_failed_job_billing_refuses_to_start`、`app::seed::seed_video_deployment_without_failed_job_billing_is_refused` | 已实现，待 RC 运行 |

### 双向审查结论（ruling 76 seed 补行）

**核对范围**：设计 §8.18.3 D 表 video 行 ruling 76 段中"seed 文件由 `check-config --seed` 以退出码 2 拒绝，启动时在 `bootstrap_config` 步骤以退出码 2 拒绝"一句；本计划 Task 19。**正向**：check-config 与启动两条各有一行与用例。**反向**：两行都回指该句，无新增任务。**不匹配清单**：无。
