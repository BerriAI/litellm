# P10 管理 API、控制台与请求日志 Implementation Plan

> **收尾勾选（2026-12-05，docs-closeout）**：按审计 `audit-final-2026-12-05.md` §F 判为 DONE 的任务，其步骤复选框已全部勾选；PARTIAL、NOT DONE、WAIVED、BLOCKED 的任务保持未勾选。勾选只表示代码与本机用例已交付，live 验收欠账不由勾选表示，见 `docs/superpowers/live-acceptance-register.md`。

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 交付 `/admin/v1` 中不属于 P6、P7、P8、P9 的全部管理资源，把设计 §8.26 的请求与错误日志接入 §4.2 第 10 步，并交付由 `litellm-server` 同源托管的新控制台（设计 §8.25.2 的 14 个顶层页面与 39 个控制台页面，加 Aria 管理助手），使附录 A.2 管理各组与 A.3.11 达到"已验收"或经审阅记为"不适用"。

**Architecture:** 管理面在 P6 Task 29 的 `api-http::admin` 骨架上扩展，不另建一套。每个资源一个 `app::admin::*` 用例模块（授权一律经 `domain::authz`，`Target` 只从 DB 行构造，写入同事务写 `audit_log` 与 `admin_audit` outbox、同事务 bump 组织 revision）加一个 `api-http::admin::*` 路由文件，错误一律并入 `AppError` 并经 `status_and_code` 这一个映射函数。请求日志走设计 §8.26.3 的"非阻塞入队加每实例单写者批量写入"，纯规则（outcome、采样、脱敏、保留期、client_kind）在 domain，PG 写入在 `infra-postgres`，不经 outbox。控制台是 `console/` 下的 TypeScript、React、Vite 单页应用，API 类型由 utoipa 导出的 OpenAPI 3.1 生成，构建产物由 `rust-embed` 编进 `litellm-server`，在 `/ui` 下与 API 同源托管。

**Tech Stack:** Rust 1.98.0（edition 2024）、axum 0.8、sqlx 0.8.6、`utoipa`（OpenAPI 3.1，Task 7 钉版本）、`rust-embed`（Task 35 钉版本）、tower-http；前端为 TypeScript、React、Vite、`openapi-typescript`、`i18next` 与 `react-i18next`（参考 UI 已用）、vitest、Testing Library、`axe-core`、`@playwright/test`（只在 e2e，需用户确认才安装浏览器），全部精确钉版本并提交 lock 文件。

**Spec:** `docs/superpowers/specs/2026-10-31-rust-rewrite-design.md`。P10 覆盖 §8.11（含 §8.11.1 至 §8.11.9 中不属其他阶段的资源）、§8.23.18、§8.25.1 至 §8.25.3、§8.26.1 至 §8.26.7、§6.2 完整权限表、§8.7.1 人工核对 API、§9 管理面与请求日志表、§8.16 中 P10 的五个任务、附录 A.2 管理各组（g26、g27、g28、g29、g32、g33、g34、g35、g38、g42、g48、g49 中归 P10 的行、g50 中的文档与根路径行）、A.3.11、设计 ADR-040。路线图 `docs/superpowers/plans/2026-11-01-rust-rewrite-roadmap.md` 的 P10 节与"live 验收欠账登记"。上游计划为 P6（`2026-11-02-rust-rewrite-p6-identity-sso-license.md`，以 trackc 为准，D1、D25、E-T25-1、E-T27-2 至 E-T27-4、Task 28、29、32）、P7（Task 30 至 32、36）、P8（Task 18、44、62、65、69、OD-11）、P4（Task 5 的 `StorePolicy`、Task 24 的 `PassthroughConfigService`）、P5（Task 11、12、13、16）、P3（D27、E-T9-1、E-T27-1、Task 21 的 `CapabilitySource`）、P2（E-T19-7、E-T20-2、E-T20-5、E-T21-4、E-T23-2）、`docs/superpowers/live-acceptance-register.md`。

## Global Constraints

- 工具链 `1.98.0`、edition 2024。**一切 cargo 命令带 `--profile release-fast`，并以 `lockf -k /Users/aidenpan/RustroverProjects/litellm/.worktrees/.cargo-compile.lock` 为前缀**（各轨共享一把锁，同一时刻只有一个编译）。
- **唯一测试入口** `cargo test --profile release-fast --test test_suite`（package `litellm-test-suite`）。测试只在 `tests/test_suite/`，生产代码无 `#[cfg(test)]`，临时目录在 `dist/test_suite/<用例名>/`。**本阶段对"测试只在 `tests/test_suite/`"的唯一例外**：前端测试源文件（`*.test.tsx`、`e2e/*.spec.ts`）必须与被测的 `console/src` 同树才能被 vitest 与 Playwright 解析，因此放在 `console/` 内，不在 test_suite 内。断言、环境准备、结果判定、skip 登记全部在 `tests/test_suite/` 的 Rust 用例里（`run_vitest` 与 `playwright` runner），Rust 侧没有任何生产代码内的测试。前端测试由 test_suite 以子进程拉起（与 `tests/test_suite/src/sdk.rs` 同一机制）。
- 不使用模拟数据。PG 与 Redis 一律真实服务，管理面测试经真实 `ServerProcess` 或进程内 `tower::ServiceExt::oneshot` 加真实 `TestDb`。外部对端（上游模型、SMTP、IdP）用 `tests/test_suite/src/` 下本机可控假对端，只验证本仓发出的请求，不冒充厂商行为，依赖真实对端的验收写成 live 用例，按 E-LIVE-1 skip 并登记。
- 每个库 crate 根 `#![deny(warnings)]`、`#![forbid(unsafe_code)]`，`cargo clippy --profile release-fast --workspace --all-targets -- -D warnings`。生产代码禁止 `unwrap/expect/panic!/todo!/unreachable!`、禁止 `let _ = fallible()`、禁止索引切片。无 dead code，无 `_v2` 并存。
- 分层（§5.2，`xtask deps` 强制）：`api-http` 只依赖 util、protocol、domain、app，`app` 不依赖任何 infra，新 port 先加到 `ports`。新建 crate 同步更新根 `Cargo.toml` members 与 `xtask deps` 分类表。本阶段预计不新建 crate。
- SQL 与 DDL：只用 `sqlx::query!` 族宏，禁止动态 SQL 与 `SELECT *`。`scripts/schema.sql` 唯一，无迁移，顺序为改 `schema.sql`、`xtask db-reset dev`、改 Rust、`xtask sqlx-prepare`，DDL 单独先提交 `chore(db): <subject>`。迁移不得改写行。
- 管理 API 约定（设计 §8.11）：前缀 `/admin/v1`，JSON，游标分页，乐观并发为 `version` 字段加 `If-Match`，OpenAPI 3.1 由 `utoipa` 从代码生成，写操作支持 `Idempotency-Key`（`idempotency_keys` 表，`(principal_id, key)` 唯一，保留 24 小时，同键不同请求摘要返回 422，查询与重放都重新验证当前权限，含密钥明文的响应禁止入表）。
- 权限名统一为 `<resource>:<action>`，角色到权限的映射是 domain 静态表。每个 handler 通过 `app` 用例调用 `domain::authz`，handler 内不写权限判断。
- 请求日志（设计 §8.26，值取自设计）：`request_logs` 按 `started_at` 按日分区，主键 `(started_at, request_id)`，`request_log_bodies` 同样按日分区，`request_rollups` 按月分区且 `UNIQUE NULLS NOT DISTINCT`。入队为有界 mpsc，默认容量 50,000，满则丢弃并计数 `litellm_request_log_dropped_total{reason=queue_full|write_failed|shutdown}`。明细每 500 ms 或累计 2,000 条一批 `INSERT … SELECT FROM UNNEST`，rollup 每 10 s 加法 upsert，写入器独立连接池 `postgres.pools.logging` 默认 4，`statement_timeout` 默认 5 s，事务内 `SET LOCAL synchronous_commit = off`，失败指数退避重试 3 次后丢弃，连续失败超过 1 分钟发 `request_log_write_failing`。元数据默认保留 30 天，`body_mode` 默认 `none`，`body_retention_days` 默认 7（平台上限默认 30），`max_body_bytes` 默认 64 KiB，日志 rollup 保留 400 天，健康检查保留 90 天。认证失败明细每实例 50 条每秒、同一客户端 IP 每分钟 20 条，超出只计 rollup。`request-logs` 查询窗口不超过 31 天，`limit` 不超过 200，分析类时间序列不超过 366 天。
- 其他数值（设计原值）：spend 导出分块每块不超过 8 MiB、产物保留 7 天；logo 与 favicon 不超过 512 KiB；部署告警忽略或暂停最多 30 天；手动健康检查每个 deployment 每分钟最多 1 次；playground key 有效期 1 小时、同一用户同一 team 最多 1 把有效 key，只带 `inference` 与 `mcp` scope；会话摘要 `lgw:sess_sum:{team}:{session_id}` TTL 24 小时；k8s pod 接口由 console 每 10 s 轮询。
- Secret 纪律：凭证、令牌、scim token、integration secret、邀请链接、master key、team DEK 只以 `util::secret::SecretValue` 持有，绝不进入日志、span、错误文本、`Debug`、响应（创建时的一次性明文除外）、`audit_log.details`、`request_logs`、录制文件。
- 不得执行 Python，不得阅读或移植参考仓库 `enterprise/` 与 `litellm/proxy/enterprise/`（§2.4）。前端构建与测试不调用 Python。`xtask zero-python` 零命中。
- 编译纪律（CP）：迭代期只用 `lockf -k … cargo check --profile release-fast -p <crate>`，红灯以 `cargo check --profile release-fast -p litellm-test-suite --tests` 编译失败确认，不跑测试。任务完成时依次 `cargo fmt --all -- --check`、clippy、（含 `query!` 的任务）`xtask sqlx-prepare --check`、`xtask zero-python`、`xtask deps`，最后一次过滤测试 `cargo test --profile release-fast --test test_suite <filter>`。运行测试前 `sysctl -n vm.loadavg` 1 分钟负载须小于 30。报错一次读完、统一修复后只重跑一次。前端任务另加 `npm ci --ignore-scripts` 与该任务过滤后的 `npm test`，同样一次。
- 提交：`<type>(<scope>): <subject>` 加空行加正文加空行加 `Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>`，subject 小写开头，只在本地提交，不 push。每个任务 1 至 2 个提交，拆分任务用字母后缀，不改号。
- 面向人的文字（控制台文案、错误消息、提交正文、文档）不用 emoji、不用破折号，少用分号与冒号。

**编译次数预算：** Task 1、2 各 1 次 `db-reset` 加 `sqlx-prepare`。纯 domain 任务（3、27）各 1 次 CP 测试运行。其余后端任务各 1 次 CP 测试运行，含 `query!` 的任务各加 1 次 `sqlx-prepare`，需要 `ServerProcess` 的任务（29、35、46）各加 1 次 `cargo build -p litellm-server`。前端任务（34 至 45）各 1 次 `npm test` 加 1 次与之配套的 Rust 过滤测试。Task 48 全量 clippy 1、build 1、test 1、llvm-cov 1。超出时在该任务提交正文写明原因。

## Review Focus

设计隐含、主路径测试不会自然覆盖、最可能伤到使用者的十二类情况，每条都已作为测试加入所属任务（本节多于模板的五条，因为任务要求把安全审查逐条写成测试）：

1. **横向越权与纵向越权**。同一角色访问别的组织、别的团队、别人的 key，低角色调用高角色动作，`org_admin` 把自己或他人提到 platform 角色，`team_admin` 授予 `org_admin`，`org_admin` 修改平台管理员或在其他组织也有角色的用户。期望一律被拒且无副作用。→ Task 3 `authz_matrix::every_role_scope_resource_action_cell_matches_the_table`、`authz_matrix::org_admin_cannot_reach_platform_or_other_orgs`，Task 8 `tenancy_admin::role_ceiling_on_member_writes`，Task 9 `tenancy_admin::org_admin_cannot_modify_platform_or_multi_org_users`，Task 11 `http_admin::tenancy::cross_org_ids_are_uniformly_hidden`。
2. **key 创建 key 的范围封顶**。带 `admin:write` 的 key 只能创建 scope、模型、tag、限额都不超出自身的 key，不能创建带更多 scope 的 key，不能为别的团队创建。→ Task 13 `keys_admin::key_cannot_mint_key_with_scopes_it_lacks`、`keys_admin::key_cannot_mint_outside_its_team`、`keys_admin::minted_limits_and_models_are_within_the_callers`。
3. **会话与 API 两个认证面**。cookie 认证的不安全方法必须带 CSRF，Bearer 认证不要求，cookie 不能调用数据面，管理面 CORS 默认不放行，master key 在 break-glass 关闭时不能管理。→ Task 7 `http_admin::csrf::every_unsafe_route_rejects_cookie_without_token`（遍历 OpenAPI 导出的全部非 GET 路由），Task 35 `console::session_cookie_cannot_call_inference`，Task 6 `admin_edge::master_key_needs_break_glass`。
4. **批量与导出的资源上限**。批量创建与批量更新超限、导出行数超限、`limit` 超上限、请求日志窗口超 31 天、分析窗口超 366 天、正文与 logo 超限。期望 413 或 422，不 OOM，不无界扫描。→ Task 4 `http_admin::paging::limit_above_cap_is_clamped_and_cursor_is_opaque`，Task 12 `http_admin::users::bulk_above_cap_is_413`，Task 25 `spend_exports::row_cap_stops_the_job_with_a_failure_state`，Task 30 `request_logs_http::list_requires_from_to_within_31_days`，Task 33 `settings_http::logo_over_512_kib_is_413`。
5. **审计不可篡改**。每个写入都有审计行，审计行不能被应用角色更新或删除，读取日志正文也写审计。→ Task 1 `schema_admin::audit_log_rejects_update_delete_and_truncate`，Task 5b `audit_http::no_route_can_modify_audit_rows`、`audit::diff_redacts_secret_named_fields_at_any_depth`，每个资源任务的 `<r>_is_audited`，Task 48 `p10_closure::every_write_route_writes_one_audit_row`（由各任务提交的 `fixtures/admin/samples/*.toml` 驱动遍历全部写路由），Task 30 `request_logs_http::body_read_writes_an_audit_row`。
6. **敏感字段永不明文返回、永不入日志**。凭证载荷、key 明文（只在创建响应一次）、scim token、integration secret、master key、邀请链接。→ Task 16 `credentials_admin::credential_payload_is_never_returned`，Task 13b `http_admin::keys::secret_only_in_the_one_creating_response`，Task 48 `p10_canary::secret_canary_never_appears_in_any_response_audit_log_or_request_log`（对每条带 secret 的创建路径放入金丝雀值，再遍历 OpenAPI 导出的全部 GET 路由、`audit_log.details`、`request_logs`、服务端日志并扫描）。
7. **IDOR 与存在性泄露**。资源 id 不是可猜序号，每次按 id 读取与写入都校验归属，读取对不存在与不可见返回同样的 404，写入对不存在与不可见返回同样的 403，错误体不含约束名、SQL、内部 id。→ Task 4 `http_admin::errors::persistence_errors_are_generic`、`http_admin::errors::not_found_and_forbidden_bodies_carry_no_row_details`，Task 11、12、17 各一条 `…::existence_oracle_table`（对该任务全部资源，表驱动断言读取对不存在与不可见同为 404、写入同为 403）。
8. **XSS 与 CSP**。请求日志正文、模型名、tag、用户名等租户可控文本在控制台里只作为文本渲染，响应头 CSP 不含 `unsafe-inline` 与 `unsafe-eval`，静态资源缓存头正确。→ Task 35 `console::csp_header_has_no_unsafe_inline_or_unsafe_eval`、`console::index_is_no_cache_with_etag_and_304_and_assets_are_immutable`，Task 36 `shell::tenant_text_renders_as_text_not_markup`，Task 44 `aria::tool_results_and_model_text_render_as_text_not_markup`。
9. **管理面速率限制**。单个主体高频写入与高频读取被限速，导出创建与擦除更严，限流器故障时失败关闭。→ Task 6 `admin_throttle::writes_over_the_window_are_429_with_retry_after`、`admin_throttle::limiter_outage_fails_closed`。
10. **管理员自锁**。把平台 IP 白名单改成不含当前请求 IP、删除唯一的平台管理员、禁用自己，必须先被警告并要求显式确认。→ Task 6 `admin_edge::allowlist_write_excluding_the_caller_needs_confirmation`，Task 9 `tenancy_admin::last_platform_admin_cannot_be_removed_or_disabled`。
11. **管理员触发的出站请求**。`test-connection`、k8s pod 发现、目录刷新、spend 导出之外的任何由管理调用引起的出站都经 `UrlPolicy`，组织级调用不能指向内网或经重定向到内网。→ Task 16 `models_admin::org_test_connection_to_private_address_is_refused`，Task 19 `catalog_admin::refresh_url_goes_through_url_policy`，Task 21 `health_admin::k8s_pods_is_platform_only`。
12. **请求日志的洪泛、丢失与 PII**。认证失败洪泛只涨 rollup，队列满丢弃并计数且不影响请求，写入失败不阻塞请求，正文只在 `body_mode` 允许且有 principal 时存，掩码与拦截过的内容只存掩码版本，header 白名单，擦除分批。→ Task 28 `request_log_writer::queue_full_drops_and_counts_without_blocking`，Task 27 `request_log_domain::auth_failure_never_stores_a_body`，Task 32 `request_log_jobs::erasure_runs_in_batches_resumes_after_a_crash_and_audits`。

---

## 实现现状核对（本计划引用的真实符号，起草时只读核对 `.worktrees/rust-rewrite-trackb`，P6 以 `.worktrees/rust-rewrite-trackc` 为准）

| 能力 | 真实现状 | 计划处理 |
|---|---|---|
| 前端 | 仓库里没有 `console/`、`ui/` 与任何 Next.js 或 Vite 代码。唯一的 Node 工程是 `tests/test_suite/sdk/`（`package.json` 钉 `@anthropic-ai/sdk` 1.1.0 与 `openai` 7.41.0，由 `tests/test_suite/src/sdk.rs` 以 `npm ci --ignore-scripts` 安装，缺 `node`、`npm` 或 `LITELLM_TEST_NETWORK=1` 时按 E-LIVE-1 skip）。本机有 `/opt/homebrew/bin/node` 与 `npm`，没有 Playwright 浏览器。参考源 `ui/litellm-dashboard`（主 checkout，只读）是 Next.js 16.4.1、React 19.2.8、i18next 26.5.11、react-i18next 17.1.9、vitest 4.1.12，`src/i18n/locales/en.json` 是唯一语言文件 | Task 34 起新建 `console/`，技术栈按设计 §8.25.1（见 D1 与 OD-1） |
| api-http | 模块只有 `auth`、`client_ip`、`error`、`inbound`、`inference`、`ops`。没有 `admin`、`console`。`Plane::{DataPlane, Admin}` 只决定 CORS 来源列表。工作区 `axum` 只开 `tokio`、`http1` 特性，`tower-http` 只开 `cors`、`limit` | Task 4 起加 `admin/`，Task 35 加 `console.rs`。admin 路由需要的 axum 特性在 Task 4 加入工作区依赖 |
| 管理面骨架 | 不存在于 trackb，P6 Task 29 计划交付 `admin::extract::{AdminCaller, IdempotencyKey, IfMatch, Page}`、`admin::error::AdminError`、`admin::router(state)`。trackc 的 `crates/api-http/src` 也还没有 `admin/` | 本计划所有 HTTP 任务标注"依赖 P6 Task 29 落地"，Task 0 核对其真实签名 |
| 错误 | `app::error::AppError` 是推理管线的错误，没有 NotFound、版本冲突、前置条件、级联冲突等管理面变体。`api_http::error::status_and_code(&AppError)` 穷举所有变体。`AuthError` 已有 `LicenseRequired`、`CsrfFailed`、`Conflict`、`Validation`。`domain::error::DomainError` 已有 `SecretAlreadyIssued`、`CascadeConflict`、`IdempotencyMismatch` | Task 4 新增 `AppError::Admin(AdminFailure)`，映射仍只在 `status_and_code` 一处 |
| 租户用例 | `app::admin::tenancy::Tenancy` 只有 `create_org`、`create_team`、`create_project`、`create_user`、`add_membership`、`create_service_account`、`create_tag`、`grant`、`revoke_grant`、`set_limit_policy`。`app::admin::cascade` 在 `impl Tenancy` 上加 `delete_team`、`delete_org`、`remove_member`、`disable_user`、`delete_model_group`、`delete_credential`。`TenancyRepo` 同样只有创建、授权、限额与级联。没有 update、list、get | Task 8、9、10 补全 |
| Key 用例 | `app::admin::keys::Keys` 有 `create`、`rotate`、`claim`、`revoke`、`block`、`unblock`。`Keys::create` 不检查调用方 key 的 scope 是否覆盖 `req.scopes`。幂等的 `take_slot` 是 `infra-postgres/src/keys.rs` 的私有函数，`IdempotencyRepo` 只有 `lookup` 与 `delete_expired` | Task 5 抽通用幂等助手，Task 13 补范围封顶、编辑、列表 |
| 凭证 | `app::secrets::credentials::CredentialService` 有 `create`、`update_payload`、`open`，不接收 `Actor`，不写审计，不做授权 | Task 16 在其上加授权与审计的管理用例 |
| 计费 | `app::billing::ManualResolution::{resolve_as, resolve_not_executed_as}` 已按 `billing:resolve` 授权并用租约接管。`ports::billing::BillingRepo::adjust_budget` 已存在 | Task 26 与 13b 只加 HTTP 与列表 |
| 授权 | `domain::authz::AdminResource` 共 30 项（含 `RequestLogs`、`AuditLogs`、`Invitations`、`License` 等），`Action` 含 `ReadRequestLogBody`、`ResolveBilling`、`RotateKey`、`ClaimKey`。没有 analytics、settings、health、system、catalog、routing、pricing、passthrough、end-users、service-accounts、access-groups、grants、tenant-defaults 等资源，也没有 `request_logs:erase`、`billing:adjust`、`health:run` 对应的动作 | Task 3 补全，与 P7 Task 6、P8、P9 的新增变体在同一枚举上做加法 |
| 能力来源 | `app::inference::services::PlatformCapabilities` 是 RBAC 就绪前的平台级占位（P3 计划 Task 21 的 S8 约定 P10 取代） | Task 3 加 `RbacCapabilities`，Task 46 装配替换（见 OD-17） |
| 速率限制 | `ports::limits::RateLimiter::hit_counter(&AuthFailureScope, limit)`，`AuthFailureScope` 只有 `Ip`、`KeyPrefix`、`EventLoggingIp`，`app::ops::edge::EventLogThrottle` 是同模式先例，键映射在 `crates/infra-redis/src/limiter/keys.rs` | Task 6 加 `AuthFailureScope::AdminPrincipal` 与 `AdminThrottle` |
| 表 | `schema.sql` 已有 `idempotency_keys`、`audit_log`（无防篡改）、`event_outbox`、`catalog_versions`、`price_override_versions`、`budget_adjustments`、`spend_events`、`spend_rollups`、`job_runs`、`instance_heartbeats`、`kek_state`、`platform_settings`、`invitations`、各租户表（均有 `version`）与 P6 身份表。没有 `request_logs`、`request_log_bodies`、`request_rollups`、`tool_call_rollups`、`guardrail_rollups`、`deployment_health_checks`、`system_warning_acks`、`settings`、`ui_assets`、`limit_policy_templates`、`spend_exports`、`spend_export_chunks`、`cost_adjustments`、`user_provider_connections`。`access_groups`、`tools`、`plugins` 由 P7、P8 建 | Task 1、2 |
| 分区 | SQL 函数 `litellm_ensure_partitions(parent, granularity, ahead)` 与 `litellm_drop_partitions_before(parent, cutoff)` 已支持 `'day'`，Rust 端 `ports::partitions::PartitionedTable::ALL` 只含两张月表（P8 Task 9 同改） | Task 32 加日志表 |
| 服务端 | `crates/server/src/startup.rs` 的 `http_listen` 按 `Role::{All, DataPlane, Admin}` 选 `Plane`，只挂 `inference_http::router` 与 `ops::router`，没有 admin、console 与请求日志写入器。`STARTUP_STEPS` 有固定序列测试 | Task 46 |
| xtask | 子命令含 `db-reset`、`sqlx-prepare`、`zero-python`、`deps`、`catalog-sync` 等，没有 `openapi`、`console-check`、`console-build` | Task 7、34 |
| 依赖 | 工作区没有 `utoipa`、`rust-embed` | Task 7、35 |
| P6 门控 | trackc 的 `app::license::gate::Gate<R, G>` 有 `check_write(actor, f, before, after, object) -> Result<WriteClass, LicenseError>`、`runtime(f, scope_key)`、`is_unlicensed(f)`，`FeatureId` 含 `Projects`、`UiCustomization`、`EmailBranding`、`PassthroughRouteAcl`、`ConsoleAdminAssistant`、`PriorityReservation`、`KeyDurationPolicy`、`EnforcedParams`、`ScopedGuardrails` 等 | 本计划的受控写入点一律经它，依赖 P6 合入 |

## 阶段边界：哪些管理资源不在本阶段

| 资源 | 归属 | 依据 |
|---|---|---|
| `bootstrap`、`me`（GET、`me/password`、sessions）、`license*`、`deployment-identity`、§8.21.14 全部身份资源、`invitations` 的创建、列表、撤销、更新、`/auth/v1/*`、`/onboarding/*`、`/scim/v2/*` | P6 | P6 D1、Task 28、29 |
| `mcp-*`（含 `mcp-openapi-specs`）、`tools`、MCP 种类的 `access-groups` 与 `grants`、`oauth-clients`、授权服务器端点、`sandbox-instances`、`me/mcp-credentials` 与 `me/mcp-servers/{id}/*`、`network/client-ip` | P7 | P7 D5、Task 6、30 至 32、36（路线图把 `mcp-openapi-specs` 登记给 P7，P7 Task 30 已含资源与 RBAC，本阶段不重做） |
| `integrations*`、`integration-kinds`、`exports`、`logging-policy`、`plugin-consents`、`alert-*`、`email-event-settings`、`guardrails`、`guardrail-drivers`、`content-filter-lists`、`guardrail-usage`、邀请邮件投递的生产实现 | P8 | P8 Task 18、44、63、69、OD-11 |
| `prompts`、`policies`、`policy-templates`、`policy-attachments`、`agents`、`verified-subjects`、`skills`、`memories`、`sandbox-profiles`、`harness`、`search-tools`、`workflows/runs`、`claude-code-plugins`、`router-profiles`、`shadow-evals`、`provider-budgets`、`subscription-accounts`、`ui-plugins`、`connected-apps`、`catalogs/anthropic-beta-headers/*`、`compliance`、公开目录、telemetry、lens | P9 | 路线图 P9 覆盖 §8.11.6 与 §8.11.7 |
| `/v1/utils/*` 数据面工具端点 | P3、P4 | 附录 A.4.1 |

本阶段控制台页面仍覆盖上述全部页面（路线图 P10 要求"新控制台全部页面"），页面依赖的其他阶段 API 在页面任务里标注"依赖 Pn"，未合入时该页面的 jsdom 测试按入口矩阵顺延。

## 开放决策（**[待设计方决定]**，附推荐与理由）

**状态（匹配性审查修订后）。** 控制台技术栈不是开放决策：设计 §8.25.1 原文即"TypeScript、React 和 Vite 构建 SPA，产物 `rust-embed` 编进 server [设计方决定]"，本计划按设计（D1），OD-1 改为 Playwright 前提。已定：OD-2（PUT 与 PATCH 强制，DELETE 与 POST 动作不强制）、OD-5（控制方裁定，取当次 SSO 断言）、OD-6（读类降级、写类失败关闭）、OD-7（已加 `export_max_bytes`）。设计已有判据、改为设计回写：OD-10、OD-11、OD-19、OD-20。仍待设计方决定共 14 个：OD-1、3、4、8、9、12、13、14、15、16、17、18、21、22。

| 编号 | 决策点 | 影响任务 | 推荐与理由 |
|---|---|---|---|
| OD-1 | 控制台端到端测试用 Playwright 的前提。设计 §8.25.3 与路线图 P10 退出条件要求每页 Playwright 三态用例，本机没有 Playwright 浏览器，安装需要下载 Chromium 二进制。D13 的 jsdom 加 axe 加真实网关只能覆盖不需要浏览器的部分，是对设计的偏离 | 34、36 至 45 | **请用户尽早（Task 34 开工前）确认可否安装 Chromium**（`npx playwright install chromium`）。推荐同意。未获确认时 Playwright 用例默认 skip 并登记欠账，P10 的"控制台逐页三态端到端"退出条件保持未满足，不记"已验收"。理由：没有真实浏览器就无法验证 cookie、CSP 违规、对比度与布局 |
| OD-2 | `If-Match` 的强制范围。设计只写"乐观并发（`version` 字段加 `If-Match`）" | 4 及全部写资源 | 对带 `version` 的资源，PUT 与 PATCH 缺 `If-Match` 返回 428 `precondition_required`，DELETE 与 POST 动作不强制（有 `If-Match` 时照常校验），与 P6 资源统一。理由：丢失更新只发生在整体替换与部分更新，删除与动作类 POST 由状态机与幂等键保护。若否决，删除 Task 4 的 428 分支并把 `http_admin::concurrency::put_or_patch_without_if_match_is_428` 改为最后写入者胜 |
| OD-3 | 数据面 `GET /v1/openapi.json` 的内容来源（§8.25.2 `api-reference` 页要两份文档）。`litellm-protocol` 类型没有 utoipa 派生 | 7、40 | P10 只对管理面做 utoipa 派生。数据面文档由路由表（路径、方法、摘要、认证要求）生成，请求与响应体写作 `object`，并在描述里指向 OpenAI 与 Anthropic 协议。理由：数据面契约由官方 SDK 契约测试保证，给全部 protocol 类型加派生超出本阶段 |
| OD-4 | `audit_log` 防篡改的机制（设计 §8.17.7 称其"只追加"，但未规定如何强制） | 1、5b | 在 `schema.sql` 加 `BEFORE UPDATE OR DELETE OR TRUNCATE` 触发器抛错，部署文档（P11）另要求应用角色不授予 DELETE。不做哈希链。理由：触发器可测试，哈希链需要密钥管理与校验任务，超出本阶段。保留期清理（若设计日后规定）须经 `SECURITY DEFINER` 函数或分区 DROP。Task 1 另加测试 `schema_admin::application_role_is_not_the_owner_and_cannot_drop_the_trigger`（以测试库的应用角色连接，`DROP TRIGGER`、`ALTER TABLE audit_log DISABLE TRIGGER` 均被拒，表属主为迁移角色而非应用角色） |
| OD-5 | "已登录且邮箱已验证的账户接受邀请"（P6 E-T27-3 登记）中"邮箱已验证"的判据，以及路由。核对 trackc 的 `user_identities` 与 `users`，两者都没有 email 或 `email_verified` 列，判据没有可读数据 | 15 | **控制方裁定**：判据取当次 SSO 登录时 IdP 断言的 `email_verified`，在登录时判定并写入会话记录（`SessionRecord` 新增 `sso_verified_email: Option<String>`，仅当断言为 true 且 provider 受信时存规范化邮箱），接受邀请时要求它等于邀请邮箱。本地密码账户排除（无法证明邮箱），写入错误文案。不要求 P6 加列，Task 15 对 P6 Task 18 的 `SessionRecord` 与登录编排做加法修改。路由 `POST /admin/v1/me/invitations/accept`，只加成员关系，不建用户、不改密码，角色上限在接受时按邀请者当时角色重新校验 |
| OD-6 | 管理面速率限制的默认值与限流器故障时的行为 | 6、25 | 每主体读 600 次每分钟、写 120 次每分钟，昂贵路由（导出创建、擦除、批量）10 次每分钟，写入 `[admin.rate_limit]`，另限每组织同时运行的导出不超过 2 个（查 `spend_exports` 状态，不靠限流器）。**读类在 Redis 故障时降级为进程内计数（同阈值，每实例各算），只有写类与昂贵类失败关闭（503）**。理由：现有 `RateLimiter::hit_counter` 只有一分钟窗口，小时级限额不值得另建，并发上限更直接地约束资源。读类降级使 Redis 故障时控制台仍可看状态以便排障，写类失败关闭保护账本与配置 |
| OD-7 | 批量与导出的上限数值（设计只写"分块每块 ≤ 8 MiB"） | 12、13、25 | `bulk-create`、`bulk-update`、成员批量操作每次不超过 1,000 项，`spend` 导出不超过 5,000,000 行且产物不超过 `export_max_bytes`（默认 2 GiB，压缩后字节），写入 `[admin.limits]`，另加每次管理查询的 `[admin] query_statement_timeout`（默认 10 s）与 `extra_patterns` 的上限（见 Task 27）。理由：1,000 项在单事务内可在秒级完成，行数与字节双上限使 `spend_export_chunks` 的磁盘占用有界 |
| OD-8 | 附录 A.2-g49 中 Python 运行时诊断类行的处置：`/debug/asyncio-tasks`、`/debug/memory/*`、`/debug/report`、`/memory-usage*`、`/otel-spans`、`/lazy/warm/{name}`、`/routes`、`/test`、`/robots.txt` | 7、22、47 | `/debug/*`、`/memory-usage*`、`/lazy/warm/{name}` 记"不适用（Python 解释器内省与惰性路由，Rust 无对应）"。`/routes` 由 `GET /admin/v1/openapi.json` 取代。`/otel-spans` 记"不适用（由 OTel 后端取代）"。`/test` 记"不适用"。`/robots.txt` 由 Task 35 的静态路由承接。理由：这些行没有可对等的运行时对象 |
| OD-9 | 控制台可访问性目标。设计没有任何可访问性条目，任务要求"可访问性按设计"在此无依据 | 34、36 至 45 | WCAG 2.1 AA，jsdom 中 `axe-core` 对 serious 与 critical 违规为零，颜色对比与焦点可见性因 jsdom 不计算样式而只在 Playwright e2e 检查（登记为欠账）。理由：设计沉默时取通用最低标准，需设计方确认或另定 |
| OD-10 | **设计回写，非开放决策。** `/onboarding` 页面调用的 API。设计 §8.25.2 写 `/auth/v1/invitations/{token}`，P6 Task 28 已交付 `GET /onboarding/get_token?invite_link=` 与 `POST /onboarding/claim_token`，设计 §8.23.23 与附录 A.2-g25 已有判据 | 37、47 | 控制台按 P6 已交付路由，Task 47 把设计 §8.25.2 回写为实际路径 |
| OD-11 | **设计回写，非开放决策。** `cache/{ping,keys:delete,info,flush}`：附录 A.2-g38 与路线图把 g38 归 P10，设计 §8.23.26 的 `cache/*` 行写 platform_admin 动作 | 23、47 | 本阶段实现，P9 的缓存后端只实现 `CacheStore` 端口，Task 47 在设计 §8.23.26 注明实现阶段 |
| OD-12 | provider spec 证明的管理路由 `POST /admin/v1/provider-specs/{id}/attestations`（P5 OD-8 推荐归 P10，P5 尚待决定） | 20 | 采纳 P5 推荐，P10 交付路由，P5 交付 repo 与规则。若 P5 改为自带路由，删除 Task 20b |
| OD-13 | `plugins` 实例配置的管理路由（P8 OD-11 推荐留给 P10，P8 尚待决定） | 20 | 采纳 P8 推荐，P10 交付 `plugins` 的 CRUD，P8 交付 `plugin-consents`。若 P8 改为自带，删除 Task 20c |
| OD-14 | `telemetry` 与 `moyai` 页面（附录 A.4 待用户决定是否实现） | 37、43 | 控制台由 `GET /ui/v1/config` 的 `features.telemetry`、`features.moyai`（默认 false）决定导航可见性，两页在未启用时只显示"未启用"说明。理由：不阻塞本阶段，用户决定实现时只需翻开关并补页面 |
| OD-15 | 登录后默认落地页与旧书签重定向表（设计只说按 `legacyPageRoutes.ts` 映射） | 35、36 | 重定向表由 Task 36 从参考源 `legacyPageRoutes.ts` 提取为 `console/src/routes/legacy.ts`，Task 35 只提供 SPA 回退，登录后落地 `home`（有 `analytics:read`）否则 `chat`。理由：表是前端路由数据，不需要后端参与 |
| OD-16 | 自锁防护的交互（P6 E-T25-1 登记"写入前警告当前请求 IP 不在新白名单内"，没有定义形态） | 6 | 写入请求若使当前请求 IP 被排除，返回 409 `lockout_warning`（`details` 含当前 IP 与新白名单），带 `X-Confirm-Lockout: true` 重发才执行。理由：不引入新端点，且在 API 层强制，控制台与脚本行为一致 |
| OD-17（**协调者裁定不采纳，见 D28：两列不加，能力保持全局**） | 能力集合（`mock`、`deployment_pin`、`byok_request`、`redaction_opt_out`）按 key 与 team 授予的存储形态（设计 §8.12 `[inference] capabilities` 写"RBAC 按 key 与 team 提供能力之前"） | 1、3、8、13 | `api_keys.capabilities text[]` 与 `teams.capabilities text[]` 两列（默认空），生效集合为两者并集，写入者只能授予自己持有的能力，platform_admin 与 org_admin 可写 team，key 的所有者管理员可写 key。理由：与 `allowed_tags` 的 key 加 team 模型一致，且不新增表。若否决，`RbacCapabilities` 退回只读平台表并删除两列 |
| OD-18 | `teams?joinable=true` 与 `POST teams/{id}/join` 的判据（设计只列出名字，旧 `/team/available` 的语义散在 `default_team_settings`） | 1、8、11 | `teams.joinable boolean NOT NULL DEFAULT false`，由 team_admin、org_admin 设置。`join` 只允许同一组织内的已登录用户，加入者角色固定为 `member`，写审计。理由：自助加入必须由 team 显式开启，且不能跨组织，不新增角色语义 |
| OD-19 | **设计回写，非开放决策。** `teams/{id}/member-permissions`：设计 §8.11 已写"角色到权限的映射是 domain 中的静态表" | 11、47 | 只读 `GET` 返回 `member` 角色的有效权限名集合，不提供 PUT，旧 `/team/permissions_*` 记"不适用"，Task 47 在设计 §8.11.2 注明 |
| OD-20 | **设计回写，非开放决策。** 设计 §8.23.18 末句"seed 管理的组，返回 409"：P1 D27 规定 seed 只一次性导入，导入的行是普通 DB 行，没有对象 | 18、47 | 记"不适用"，Task 47 从设计 §8.23.18 删去该句 |
| OD-22 | `teams` 页的"team 元数据 schema"（旧 `/team/metadata_schema`）与 FeatureId `team_metadata_validation_hook`：设计 §8.25.2 页面功能列有，§8.17.4 表 C 有 FeatureId，设计没有 `teams` 元数据字段或其校验的数据模型 | 11、38 | 保持"不适用"（`/team/metadata_schema` 无对等，页面不含该功能键，FeatureId 的运行时与写入接线不在本阶段），**登记设计方裁定**：若要实现，需先定义 team 元数据列与校验钩子，本计划不发明 |
| OD-21 | `system/egress-ips`（网关出站 IP，供用户配置上游白名单）的来源，设计只写用途 | 22 | 引导配置 `[system] egress_ips`（部署方填写），接口只读返回该列表。理由：进程无法可靠地自行发现经 NAT 或负载均衡后的出口地址，由部署方声明最准确 |

## 计划裁定（本计划的决定，设计在这些点上沉默或只给方向）

| 编号 | 裁定 | 理由与影响 |
|---|---|---|
| D1 | 控制台按设计 §8.25.1 用 Vite 加 React 加 TypeScript 单页应用，目录 `console/`，基路径 `/ui`，产物 `console/dist`。`rust-embed` 的嵌入目录 `console/dist` 总是存在：Task 35 Step 3 先用最新稳定版 `rust-embed` 验证 `allow_missing` 属性，属性不存在则提交占位文件 `console/dist/.keep` 并在 `.gitignore` 里为它设例外，不使用 `build.rs`，因此没有 Node 的后端开发者仍可编译，运行时 `/ui` 在没有产物时返回 503 `console_not_built`。镜像构建经 `xtask console-build`（`npm ci --ignore-scripts` 加 `npm run build`）先产出 `dist` | OD-1。不让 `build.rs` 调用 npm，避免后端构建依赖 Node |
| D2 | 管理面失败并入 `AppError::Admin(AdminFailure)`，`AdminFailure` 变体为 `NotFound`（404 `not_found`）、`Forbidden`（403 `forbidden`）、`VersionConflict`（409 `version_conflict`）、`PreconditionRequired`（428 `precondition_required`）、`IdempotencyMismatch`（422 `idempotency_mismatch`）、`IdempotencyKeyRequired`（400 `idempotency_key_required`）、`SecretAlreadyIssued { key }`（409 `secret_already_issued`）、`CascadeConflict { kind, count }`（409 `cascade_conflict`）、`Validation { fields }`（422 `validation_failed`，`details.fields` 为 `[{path, reason}]`）、`PayloadTooLarge`（413）、`RateLimited { retry_after }`（429 `rate_limited`）、`Lockout`（409 `lockout_warning`）、`Persistence`（503 `persistence_unavailable`，消息固定）。畸形 JSON 与未知查询参数为 400 `invalid_request`。若 P6 Task 29 已加入同义变体，沿用其名字并在 Task 0 结论里记录对应关系，不并存两套 | 状态码与 code 只在 `status_and_code` 一处，P6 Task 29 的 `AdminError` 只负责管理面信封 `{"error":{"code","message","details"}}` |
| D3 | 存在性泄露规则：读取对"不存在"与"不可见"一律 404，写入对"不存在"与"不可见"一律 403（沿用 P2 E-T20-3 的 `Forbidden` 先例）。授权先于存在性与归属检查。持久化错误一律映射到固定文案，不含约束名、SQL 与内部 id | Review Focus 7 |
| D4 | 每个带 `version` 的资源，GET 响应带 `ETag: "<version>"`（引号包住十进制数，与 P6 的 `IfMatch(Option<u64>)` 解析一致）并在体内含 `version`，写入成功响应带新 ETag。`If-Match` 只接受该形态，`*` 与弱校验器为 400 | OD-2 |
| D5 | 分页为键集游标，`?cursor=&limit=`，limit 默认 50、超过 200 夹到 200（沿用 P6 的上限）。游标是 base64url 的 JSON `{k, id}`，只含排序键，每页查询都在 SQL 里重新施加 RBAC 过滤，因此篡改游标只能改变位置，不能扩大可见范围。响应为 `{items, next_cursor}`，不返回总数。选择器用 `?q=` 前缀搜索与 `fields=` 精简投影 | Review Focus 4、7 |
| D6 | 幂等：全部 `POST` 创建与动作类 `POST` 接受 `Idempotency-Key`（1 至 255 字符）。必须带的路由为 key 的创建、轮换、领取（设计）、scim token（P6）、`spend/exports` 创建、`request-logs/erasure`、`bulk-create`、`bulk-update`、`budget-adjustments`、`billing-operations/{id}/resolve`，缺失返回 400 `idempotency_key_required`。记录与业务写入同事务，普通响应可重放（状态与体），含明文的响应只存资源 id 并在重放时返回 409 `secret_already_issued`。`principal_id` 沿用 `user:<ulid>`、`key:<ulid>`、`master_key` | 设计 §8.11 |
| D7 | 授权 `Target` 只从 DB 行构造（P0 Task 19 转来的约束 1）：路径参数里的 id 经 `app::admin::scope::TargetLoader` 读行得 `Target`，请求体里的 `org_id`、`team_id`、`owner_org` 只作为"声明"，与行不一致返回 403（先授权后比较）。组织私有资源的 `owner_org` 由路径所在资源决定，不取自请求体 | Review Focus 1、7 |
| D8 | 角色上限（P0 Task 19 转来的约束 2）：成员关系写入与用户编辑经 `domain::authz::role_ceiling_allows` 与 `may_manage_member`，`TeamAdmin` 不能授予 `org_admin`，`OrgAdmin` 不能修改平台管理员或在其他组织也有角色的用户。key 创建对 key 调用方另加范围封顶：请求 scope 必须是调用方 scope 的子集，团队与项目必须是调用方所在范围，请求的限额与模型不得超过调用方 key 自身 | Review Focus 1、2 |
| D9 | 审计：每个写入在同事务写 `audit_log` 与 `admin_audit` outbox（`AuditEntry`，`details` 含 `before` 与 `after` 的字段级差异，secret 字段与 hash 按字段白名单剔除，再经 `SecretRedactor`）。`action` 名由 `domain::admin::AuditAction` 唯一枚举给出，并与 P8 映射表（`team.create`、`team.delete`、`team.update`、`user.create`、`user.disable`、`user.update`、`user.delete`、`deployment.create`、`model_group.create`、`master_key.break_glass`，key 的 `key_lifecycle` event 名）逐项一致。`audit_log` 由触发器防篡改（OD-4） | P8 计划映射表要求 P10 使用这些名字 |
| D10 | 受控写入点一律经 P6 的 `Gate::check_write`：`projects`（`FeatureId::Projects`）、model group `admission`（`PriorityReservation`，P6 D25）、passthrough 的 key 路由允许与禁止列表（`PassthroughRouteAcl`，P4 Task 24 约定）、`ui-settings` 的品牌定制（`UiCustomization`）、邮件 logo（`EmailBranding`，随 P8）、key 的受控字段（`KeyDurationPolicy`、`EnforcedParams` 等随其所属阶段）。未授权时只允许收窄、禁用、删除，并返回 403 `license_required` 带 `details.feature_id` | P6 D24、D28 |
| D11 | 控制台与 API 同源，基路径 `/ui`，`GET /` 重定向到 `/ui`，`/swagger`、`/redoc` 重定向到 `/ui/api-reference`（一个实现）。`/_next` 与 `/litellm-asset-prefix/_next` 记"不适用（Next.js 构建产物前缀）"，Vite 资源在 `/ui/assets/*`。logo 与 favicon 为公开路由 `GET /ui/v1/logo`、`GET /ui/v1/favicon`（带 ETag，取自 `ui_assets`），承接旧 `/get_logo_url`、`/get_image`、`/get_favicon` | A.2-g48 |
| D12 | CSP 与缓存头：`Content-Security-Policy: default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; font-src 'self'; connect-src 'self' <data_plane_url 的 origin，仅在配置时>; frame-src <ui_plugins 的 origin 列表>; frame-ancestors 'none'; base-uri 'none'; form-action 'self'; object-src 'none'`，另有 `X-Content-Type-Options: nosniff`、`Referrer-Policy: no-referrer`、`Cross-Origin-Opener-Policy: same-origin`，`secure` 时加 HSTS。`index.html` 为 `Cache-Control: no-cache`，`/ui/assets/*` 为 `public, max-age=31536000, immutable`，`/ui/v1/config` 为 `no-cache`，所有 `/admin/v1` 与 `/auth/v1` 响应为 `no-store`。前端禁止内联 `style` 属性与 `dangerouslySetInnerHTML`（由 `xtask console-check` 静态检查） | 设计 §8.25.1 |
| D12b | 分离部署（`--role admin` 与 `--role data-plane` 各自监听）时，控制台与 playground、chat、Aria 要访问另一个来源的数据面。新增引导配置 `[console] data_plane_url`（可空，默认空表示同源）与 `[console] console_url`（P7 OD-1：配置后 `/authorize/flow` 302 到控制台）。`GET /ui/v1/config` 返回 `data_plane_base_url`（取 `data_plane_url` 或同源），前端数据面调用一律使用它，CSP 的 `connect-src` 追加该 origin，数据面侧的 CORS 允许来源由部署方把控制台 origin 写入 `[server.inbound] data_plane_cors_origins`，数据面调用不带 cookie（`credentials: 'omit'`）因此无需 `Access-Control-Allow-Credentials`。Task 35、46 落地，测试 `console::split_deploy_connect_src_includes_the_data_plane_origin_only_when_configured`、`p10_wiring::split_roles_serve_console_and_data_plane_with_cross_origin_playground_call` | 设计 §8.25.1 同源托管只覆盖 `--role all` |
| D13 | 前端测试分三层（对设计 §8.25.3 的偏离见 OD-1，不是已定事项）。第一层 vitest 加 jsdom 加 Testing Library 加 `axe-core`，页面组件对真实网关进程（`ServerProcess`，Bearer 管理 key）发真实 HTTP，不用 mock，覆盖有权限、无权限、未授权 license 三种状态，不需要浏览器。第二层是契约，`xtask console-check` 校验 OpenAPI 生成物与提交一致、依赖钉版本、lock 完整性。第三层 Playwright 只在有浏览器时运行，覆盖 cookie、CSRF、CSP 违规、真实布局与对比度，浏览器安装需用户确认，默认 skip 并登记欠账。cookie 与 CSRF 路径由 P6 的 Rust HTTP 测试与 Task 7 的遍历测试保证。**前端测试沿用 `sdk.rs` 的机制：必须 `LITELLM_TEST_NETWORK=1` 加 `node` 与 `npm` 才执行 `npm ci --ignore-scripts`，默认 `local` 模式下全部 53 页的 vitest 与全部 Playwright 用例都被 skip 并写入 `skipped.tsv`。skip 不算绿灯：各前端任务 Step 4 的绿灯只有在设置该变量并看到 `failed == 0` 且 `skipped == 0`（Playwright 除外，见 OD-1）时才算通过，只看到 skip 的任务记"未验收"，不得提交为完成** | 设计 §8.25.3 要求 Playwright，本机没有浏览器 |
| D14 | 前端供应链：`package.json` 所有依赖（含开发依赖）精确版本，无 `^`、`~`、`*`、`latest` 与 git 或 URL 依赖，`package-lock.json` 提交，安装只用 `npm ci --ignore-scripts`，`xtask console-check` 断言 lock 的 `resolved` 全部指向 `https://registry.npmjs.org/` 且带 `integrity`，直接依赖数不超过 22 个，且全部在允许清单内。允许清单共 20 项（运行时 5、构建与类型 7、测试 8）：react、react-dom、react-router-dom、i18next、react-i18next、vite、@vitejs/plugin-react、typescript、openapi-typescript、@types/react、@types/react-dom、@types/node、vitest、jsdom、@testing-library/react、@testing-library/dom（peer）、@testing-library/user-event、@testing-library/jest-dom、axe-core，另加 @playwright/test（只在 Task 45 获用户确认后才加入，不在 Task 34 装入）。后续新增需在任务内说明理由并更新允许清单与上限。**每项版本取最新稳定版且发布不少于 2 周，在 Task 34 Step 3 用 registry 核对后钉死并写进提交正文**。`npm audit --omit=dev --audit-level=high` 在 `LITELLM_TEST_NETWORK=1` 时运行，失败阻塞，无网络时按 E-LIVE-1 skip | 路线图 CI 供应链规则 |
| D15 | 国际化沿用参考 UI 的 `i18next` 加 `react-i18next`，文案在 `console/src/i18n/locales/en.json`，随构建打包，无后端 API。`ui-settings.default_language` 选择语言，当前只提供 `en`，新增语言只需加文件。`xtask console-check` 断言页面源码无硬编码可见文案（JSX 文本节点与 `aria-label` 必须经 `t()`）并断言各语言文件键集合一致 | 设计 §8.25.1 |
| D16 | 请求日志入队在响应结束后执行，热路径只做字段收集。`RequestLogContext` 由 api-http 中间件在入口创建，放入 request extensions，管线各步骤补字段。`classify_outcome()` 等纯规则在 `domain::request_log`，写入器在 `infra-postgres`，`ports::request_log::{RequestLogSink, RequestLogQuery}`。金额只从 `spend_*` 读取，`cost_display` 只出现在单条日志详情，由 `xtask deps` 之外的静态测试 `request_log_domain::cost_display_is_never_aggregated` 断言 | 设计 §8.26.3、§8.26.5 |
| D17 | 每个资源的 HTTP 验收同时登记附录 A.2 旧路由的对等：每个 A.2 管理组一个或多个 `tests/test_suite/fixtures/admin/parity/<group>-<part>.toml`，每行 `(method, legacy_path) -> disposition`（`route` 加新路由、`replaced_by_bootstrap_config`、`not_applicable` 加理由、`other_phase` 加阶段）。Task 47 的聚合测试断言各组的行集合与设计附录逐行相等，`route` 行的新路由在 OpenAPI 文档中存在 | 设计 A.2"每一条的能力必须有对应实现或经审阅记为不适用" |
| D18 | `settings` 表在设计 §9 写作"namespace 主键加 JSONB 值"，但 §8.11.9 又要求 `O` 可写组织覆盖的子集、§8.26.4 要求组织与 team 可设置更严格的请求日志保留。因此 `settings` 的键为 `(namespace, owner_org, owner_team)`（`UNIQUE NULLS NOT DISTINCT`，`owner_team` 非空时 `owner_org` 必非空），全局行两者皆空。`tenant-defaults.team` 与 `tenant-defaults.user` 是 `settings` 的两个 namespace，不另建表。Task 47 回写设计 §9 | 设计两处要求不能由"namespace 单主键"同时满足 |
| D19 | 限额模板按设计 §9 被 `end_users`、`api_keys`（谱系根行）、`teams` 引用：三张表各加可空列 `limit_template_id`，与内联 `limit_policy` 互斥（CHECK）。生效策略在加载 Principal 与快照时解析（模板的 `policy` 取代内联值），修改模板在同事务 bump 每个引用者所在组织的 revision，被引用的模板不能删除（409 `cascade_conflict`）。Task 9b 修改 P2 的加载查询 | 设计要求"修改模板后所有引用者同时生效"，只有解析点在加载侧才能满足 |
| D20 | 管理面读副本：`postgres.read_replica_url` 配置时，`spend`、`analytics`、`request-logs`、`spend/exports` 的查询与导出走只读副本（设计 §8.11、§8.26.3），没有配置时走主库的 `analytics` 池。写入与"读后写"的校验永远走主库 | 设计 §4.1 |
| D21（执行期裁定，Task 47 回写） | 列表路由对"一行也读不到"的调用方答 200 与空页（`visible_scope` 为空），整体受权限门控的读（`settings`、`ui-settings`、报表类）与写答 403；从未写入的设置 `GET` 答 404，控制台把 404 当作"尚未写入"显示空文档，首次 `PUT` 不带 `If-Match`，服务端不复制默认值 | 台账 console-pages-fix 与集成笔记 Round 3；设计 §8.11 P10 收尾回写 |
| D22（执行期裁定，Task 47 回写） | P8 的四个路由器（`integrations`、`alerting`、`guardrails`、`guardrail-lists`）取 `AdminAuthority`：key 走 API 认证链，无 key 时认 session，不安全方法加 CSRF；拒绝形态为 `integrations` 与 `guardrails` 把无权读取隐藏为 404（key scope 不足仍 403，`app/integrations/admin.rs:375`、`app/guardrails/admin.rs:289`），`alerting` 一律 403（`app/alerting/admin.rs:200`）。agent 管理路由只挂管理侧（`Role::All` 与 `Role::Admin`），`Role::DataPlane` 没有 | 集成笔记 Round 3；设计 §8.11 P10 收尾回写 |
| D23（执行期裁定，Task 47 回写） | `request_logs:read_body` 只有 platform_admin：org_admin 也没有（取较严的失败关闭读法，`oa_body` 用例钉住）。请求日志正文的保存规则以"护栏知识三态（Unknown、Free、Bound）、掩码代数、block 清空"为准 | 台账 Task 3 review 与协调者裁定 2026-12-01；`706a08704c`、`2cd6a98c3a`、`17e685f085`；设计 §8.26.5 P10 回写 |
| D24（执行期裁定，Task 47 回写） | `billing-imports` 与 CLI `billing-import` 只有 platform_admin 可用（CLI 的 actor 必须是库中 active 的 platform_admin），`billing_admin` 不可。Task 3 的 `Action::ImportBilling` 授予 platform_admin | 台账 Task 46b follow-up 与协调者裁定 2026-12-01 |
| D25（执行期裁定，Task 47 回写） | `organizations:update_profile`（`Action::UpdateOrgProfile`）：org_admin 只可改本组织的 `name`；`allowed_models`、终端用户开关、组织限额、search-tools 的 `deny_by_default` 仍是 `organizations:write`，只有 platform_admin | 台账 Task 3 follow-up 与用户裁定 2026-12-01 |
| D26（执行期裁定，Task 47 回写） | `me/provider-connections` 是自助资源：任何 console session 对 `owner_user` 为自己的连接有读写权，与角色无关，key 与外部调用方一律不可（`self_service_allows`） | 台账 p10-ops follow-up 与设计 §8.11.1 `me` 行 |
| D27（执行期裁定，Task 47 回写） | `tenant-defaults.user` 的 `platform_role` 只能是 `platform_viewer` 或不设，`billing_admin` 与管理员角色 422；用户默认值只有平台一行，组织覆盖只存在于 team 默认值；默认值与创建者给出的值都不得宽于组织自己的 `limit_policy` 与模型白名单（拒绝，不截断） | 台账 Tenancy remainder 与协调者裁定 |
| D28（执行期裁定，Task 47 回写） | 能力集合保持全局：不加 `api_keys.capabilities`、`teams.capabilities`（OD-17 不采纳），设计 §8.12 的 `[inference].capabilities` 是唯一来源，`RbacCapabilities` 取代 `PlatformCapabilities`（平台表为每个 principal 的基线）；按 key、按 team 的能力列表等设计决定后再接 | 台账 Task 1、Task 8 与协调者裁定；集成笔记 Second pass 5 |

---

## 并行性与共享文件冲突

**依赖图（修订，更正"四轨独立"的说法）。** 逻辑依赖是一张有向图，不是四条互不相干的轨道。

| 先做 | 后做 | 原因 |
|---|---|---|
| Task 0、1、2（串行，DDL 单独 `chore(db)` 先合入） | 全部 | 表与列 |
| Task 3、4a | 5、5b、6、7 与全部资源任务 | 权限表、`AdminFailure`、`RouteTable`、分页 |
| Task 33（settings 与 `ui-settings`） | 12（tenant-defaults）、18（`routing-defaults`）、19（`settings/pricing`）、29（`RequestLogPolicySource`）、30（`trace_url_template`） | 这些任务消费 `settings` 的读写与类型 |
| Task 18 | 17（`routing-policy` 与 `cache-policy` 的路由）、16（删除全局组被 fallback 引用时拒绝） | 17 注册 18 的用例 |
| Task 28（写入器与 `dropped` 计数） | 22（"请求日志正在丢弃"告警输入）、29、30、31、32 | 告警与计数来源 |
| Task 22 | 32（"DEFAULT 分区有数据"输入由 22 的 `compute_warnings` 消费，32 只提供数据） | 32 不依赖 22 的代码，只提供 SQL 视图，22 消费 |
| Task 27（纯规则） | 28、29、33（`RetentionPolicy` 的校验） | 类型 |
| Task 29 与 33 | 互相引用 `RequestLogPolicySource`：端口 `ports::request_log::RequestLogPolicySource` 与 `RetentionPolicy` 在 Task 27 定义，Task 33 实现数据源（读 `settings`），Task 29 只依赖端口，二者无代码循环 | 打破循环 |
| 各 API 任务 | 对应的页面任务（37 至 43d） | 页面消费其资源 |

**P6 依赖的细分。** 全部 HTTP 路由部分依赖 P6 Task 29（`AdminCaller` 等）。每个标注"依赖 P6 Task 29 落地"的混合任务（5、18、19、21、22、24、25、26、30、31、33）在逻辑上分两半：app 与 infra 半部（用例、仓储、domain、`app::admin::…` 与 `infra_postgres::…` 测试前缀）不依赖 P6，可先做先测，HTTP 半部（`http_admin::…` 测试前缀与路由文件）依赖 P6。这些任务的 Step 4 先跑 app 前缀，P6 合入后补跑 `http_admin::` 前缀，两次运行都计入该任务的编译预算。Task 4 拆为 4a（不依赖 P6）与 4b（依赖 P6）。

收尾为 Task 46（服务端装配）、46b（PITR 带外维护与导入）、47（对等表与回写，不编译）、48（阶段收尾验证）。实际执行同一时刻只有一个编译，建议按任务号升序单轨推进，上表只说明哪些任务在逻辑上可以换序。

**共享文件冲突清单**（落在同一文件的任务必须串行合入，冲突时以"加法合并"为原则，Cargo.lock 与前端 lock 永不手工合并）。

| 文件 | 触碰者 | 规则 |
|---|---|---|
| `scripts/schema.sql` | Task 1、2，另有 P7、P8、P9 的 DDL 任务 | 各 DDL 任务单独 `chore(db)` 提交，在文件末尾追加带 `-- P10` 注释头的块，改已有表时只加列与约束，`xtask sqlx-prepare` 在合并后重跑 |
| `crates/domain/src/authz.rs`、`crates/domain/src/lib.rs` | Task 3，另有 P7 Task 6、P8、P9 | `AdminResource` 与 `Action` 只做加法，权限表的穷举 `match` 在合并后编译失败即是提示，补行即可 |
| `crates/app/src/error.rs`、`crates/api-http/src/error.rs` | Task 4 独占（P6 Task 29 的"加法"除外） | `status_and_code` 穷举，新增变体不映射则不编译 |
| `crates/api-http/src/admin/mod.rs`、`admin/registry.rs` | Task 4 建，其后每个 HTTP 任务各加一行 `merge` | 一行一个路由模块，按字母序，冲突只需保留双方 |
| `crates/app/src/admin/mod.rs`、`crates/ports/src/lib.rs`、`crates/infra-postgres/src/lib.rs` | 多数任务各加一行 `pub mod` | 同上 |
| `Cargo.toml`（工作区依赖）、`Cargo.lock` | Task 4（axum 特性）、7（utoipa）、35（rust-embed） | 合并后重跑 `cargo check` 由 Cargo 重新生成 lock |
| `console/package.json`、`console/package-lock.json` | Task 34 创建，Task 34 一次装入允许清单内全部依赖，之后的页面任务不加依赖 | 确需新增依赖的任务先在本计划"开放决策"之外说明理由并更新 `xtask console-check` 的允许清单，合并后 `npm install --package-lock-only` 重生成 lock |
| `console/src/routes/index.ts`、`console/src/i18n/locales/en.json` | Task 36 建，页面任务各加路由与文案键 | 文案键按页面前缀分段，键集一致由 `xtask console-check` 校验 |
| `tests/test_suite/suite/main.rs`、`suite/http_admin/mod.rs`、`suite/console/mod.rs` | 每个任务各加一行 `mod` | 同 `pub mod` 规则 |
| `tests/test_suite/fixtures/admin/parity/*.toml`、`fixtures/admin/samples/*.toml` | 每个资源任务各自一个文件 | 一个文件只有一个属主任务 |
| `crates/api-http/src/inference.rs`、`crates/app/src/inference/*` | Task 29 独占本阶段，但 P4 Task 7、P8 Task 39 也改管线 | Task 29 的改动限于一个 `RequestLogHook` 挂点与中间件注册，P4 与 P8 先合入后再做 Task 29 |
| `crates/ports/src/partitions.rs`、`crates/infra-postgres/src/partitions.rs` | Task 32，P8 Task 9 | 只在 `PartitionedTable` 枚举与 `ALL` 上做加法 |
| `crates/infra-redis/src/limiter/keys.rs` | Task 6 独占 | |
| `crates/server/src/startup.rs`、`config.rs` | Task 46 独占本阶段，P7 Task 40、P8 Task 70、P6 Task 31 也装配 | Task 46 在它们之后，`STARTUP_STEPS` 序列不变 |
| 设计文档、路线图、附录 A | Task 47 独占 | 只在该任务回写 |

## 文件结构

```
/
├── scripts/schema.sql*                                  # Task 1、2
├── console/                                              # Task 34 起（新）
│   ├── package.json  package-lock.json  tsconfig.json  vite.config.ts  index.html
│   ├── openapi/{admin.json, data_plane.json}             # xtask openapi 生成并提交（Task 7、34）
│   └── src/{main.tsx, api/{client.ts, schema.d.ts}, auth/, shell/, routes/{index.ts, legacy.ts}, i18n/{index.ts, locales/en.json},
│            pages/{login, onboarding, chat/*, connect, mcp_oauth_callback, model_hub, model_hub_table, moyai, home, usage, ... 共 39 个}/,
│            aria/, components/}
├── crates/
│   ├── domain/src/{permissions.rs, admin/{mod.rs, audit_action.rs, settings.rs, fallback_graph.rs}, request_log/{mod.rs, outcome.rs, sampling.rs, redaction.rs, retention.rs, client_kind.rs, record.rs}, authz.rs*, lib.rs*}
│   ├── ports/src/{request_log.rs, admin.rs, idempotency.rs*, limits.rs*, partitions.rs*, lib.rs*}
│   ├── app/src/
│   │   ├── admin/{failure.rs, idempotent.rs, audit.rs, scope.rs, throttle.rs, lockout.rs, tenancy.rs*, keys.rs*, limits.rs, grants.rs, models.rs, credentials.rs, routing.rs, pricing.rs, catalog.rs,
│   │   │          passthrough.rs, health.rs, system.rs, cache.rs, spend.rs, exports.rs, billing_ops.rs, request_logs.rs, analytics.rs, settings.rs, ui_assets.rs, me.rs, invitations_accept.rs}
│   │   ├── request_log/{mod.rs, hook.rs, jobs.rs}
│   │   ├── error.rs*  lib.rs*
│   ├── infra-postgres/src/{request_log/{writer.rs, query.rs, rollup.rs}, admin/{...每个用例一个仓储文件}, idempotency.rs*, partitions.rs*, tenancy.rs*, keys.rs*, auth.rs*, snapshot.rs*, end_users.rs*}
│   ├── infra-redis/src/limiter/keys.rs*
│   ├── api-http/src/
│   │   ├── admin/{route.rs, etag.rs, paging.rs, registry.rs, openapi.rs, organizations.rs, teams.rs, projects.rs, users.rs, memberships.rs, service_accounts.rs, end_users.rs, tags.rs, tenant_defaults.rs, limit_templates.rs,
│   │   │          access_groups.rs, grants.rs, keys.rs, budgets.rs, me.rs, models.rs, deployments.rs, credentials.rs, routing.rs, pricing.rs, catalog.rs, passthrough.rs, provider_specs.rs, plugins.rs,
│   │   │          health.rs, system.rs, cache.rs, spend.rs, billing_ops.rs, request_logs.rs, analytics.rs, audit.rs, settings.rs, ui_settings.rs, meta.rs, mod.rs*, error.rs*, extract.rs*, identity.rs*}
│   │   ├── console.rs  request_log_mw.rs  docs.rs  error.rs*  inference.rs*  lib.rs*
│   ├── server/src/{startup.rs*, config.rs*, cli.rs*（openapi 子命令）, request_log_wiring.rs}
├── xtask/src/{main.rs*, openapi.rs, console.rs}
├── docs/adrs/adr_046_request_log_best_effort.md          # 设计 ADR-040，P10 从 adr_046 起编号
└── tests/test_suite/
    ├── Cargo.toml*  ENVIRONMENT.md*
    ├── fixtures/admin/{authz_matrix.toml, parity/*.toml, samples/*.toml}
    ├── src/{console.rs（子进程运行 console 的 vitest 与 playwright）, ...}
    └── suite/{domain/{permissions.rs, request_log.rs, fallback_graph.rs}, infra_postgres/{schema_admin.rs, request_log.rs, ...},
               app/{admin/*, request_log/*}, http_admin/{mod.rs, concurrency.rs, paging.rs, errors.rs, csrf.rs, throttle.rs, tenancy.rs, users.rs, keys.rs, models.rs, ...},
               console/{mod.rs, serving.rs, supply_chain.rs, pages_*.rs, e2e_*.rs}, server/{p10_wiring.rs}, p10_closure.rs}
```

`*` 表示修改已有文件。每个任务的 Files 以其自己的列表为准，上图只用于定位。

## 任务步骤约定

除任务另有说明外，每个任务的步骤为：Step 1 写失败测试（列出的用例，名称即 `<模块>::<用例>`）。Step 2 红灯，`lockf -k /Users/aidenpan/RustroverProjects/litellm/.worktrees/.cargo-compile.lock cargo check --profile release-fast -p litellm-test-suite --tests` 编译失败（只确认失败，不跑测试）。Step 3 实现。Step 4 绿灯，先按"编译纪律"跑 fmt、clippy、`xtask sqlx-prepare --check`（含 `query!` 时）、`xtask zero-python`、`xtask deps`，再 `lockf -k … cargo test --profile release-fast --test test_suite <该任务的过滤前缀>`，期望 PASS，这是本任务唯一一次测试运行。Step 5 提交。前端任务的 Step 2 为在 `console/` 内 `npm run typecheck` 失败，Step 4 为 `npm ci --ignore-scripts` 加该任务的 `npm test -- <过滤>` 加对应 Rust 过滤测试。

每个资源任务的 Step 1 另含四条公共用例（名称中的 `<r>` 为资源名，只在任务里写一次不再重复）。**`<r>_sample_is_audited_and_canary_free`（修订：金丝雀与审计遍历提前到各任务）**：该任务提交的 `fixtures/admin/samples/<r>.toml` 的每条写样例，由共享助手 `http_admin::support::assert_sample(sample)` 驱动，断言恰好一条审计行，并把一个金丝雀字符串放进该资源所有 secret 字段后，扫描该资源的全部 GET 响应、`audit_log.details`、服务端日志与 `request_logs`，金丝雀不得出现。Task 48 的全局遍历只作兜底，不再是首次发现点。`<r>_is_audited`（每个写操作一条 `audit_log` 且 `details` 无 secret）、`<r>_write_without_matching_if_match_is_conflict`（过期 `If-Match` 为 409，缺失为 428，OD-2）、`<r>_idempotent_replay`（同键同请求重放同一响应，同键异请求 422）。每个 HTTP 任务另提交该资源的 `fixtures/admin/samples/<r>.toml`（Task 48 的遍历测试使用）与 `fixtures/admin/parity/<group>-<part>.toml`（D17）。

---

## Part 0：入口、DDL 与公共骨架

### Task 0: P10 入口核对（不编译，只写结论）

**Files:**
- Modify: 本计划文末"入口核对结论"一节

**Interfaces:**
- Consumes: P6 Task 29、13（trackc 的 `crates/api-http/src/admin/*`、`crates/app/src/license/gate.rs`），P7 Task 6、30 至 32，P8 Task 7、9、18、44，P4 Task 5、24，P5 Task 11、12、13、16 的合入状态。
- Produces: 任务级入口矩阵（本计划"入口核对结论"一节），后续任务以它决定哪些步骤顺延。

- [x] **Step 1: 核对 P6 骨架。** 在目标分支读 `crates/api-http/src/admin/{mod.rs, extract.rs, error.rs}`，逐项记录 `AdminCaller`、`IdempotencyKey`、`IfMatch`、`Page`、`AdminError`、`AdminState`、`admin::router` 的真实签名。分支上没有这些文件时，把本计划所有 HTTP 任务的"HTTP 部分"标记为顺延，app 与 domain 部分照常做。
- [x] **Step 2: 核对 P6 门控与会话。** 记录 `app::license::gate::Gate::check_write` 与 `FeatureId::{Projects, UiCustomization, PriorityReservation, PassthroughRouteAcl, ConsoleAdminAssistant}` 是否存在，`Sessions::authenticate` 是否存在，`api_http::session::read_cookies` 是否存在。
- [x] **Step 3: 核对 P4、P5、P7、P8 的落点。** P4：`domain::responses::StorePolicy`、`PassthroughConfigService`。P5：`SpecAttestationRepo`、`AliasTable`、`check_extra_endpoints`、`DeviceFlow`。P7：`AdminResource::McpOpenapiSpecs` 等新增变体与 Task 30 至 32 的路由文件名。P8：`domain::alerting` 的 action 映射常量、`PartitionedTable` 的日表支持。每项写"已合入 / 未合入（计划中的名字）"。
- [x] **Step 4: 回写结论并提交。** 把三项核对的表写入"入口核对结论"一节，附基线 `git rev-parse HEAD`。提交 `docs(plan): record p10 entry check`。

---

### Task 1: `schema.sql` 管理面表与列（`chore(db)`，立即合入）

**Files:**
- Modify: `scripts/schema.sql`
- Test: `tests/test_suite/suite/infra_postgres/schema_admin.rs`；Modify: `tests/test_suite/suite/infra_postgres/mod.rs`

**Interfaces:**
- Consumes: P2 的租户表与 `audit_log`，P1 的 `price_override_versions`，P6 的 `platform_settings`。
- Produces（DDL，列名即 Rust 侧 `query!` 使用的名字）:
  - `limit_policy_templates(id uuid PK, owner_org uuid NULL REFERENCES organizations, name text NOT NULL, policy jsonb NOT NULL, created_at, updated_at, version bigint NOT NULL DEFAULT 1, deleted_at)`，`UNIQUE (owner_org, name) NULLS NOT DISTINCT WHERE deleted_at IS NULL`；`teams`、`end_users`、`api_keys` 各加 `limit_template_id uuid REFERENCES limit_policy_templates`，并 CHECK 与同表内联 `limit_policy` 不同时非空（`api_keys` 只对 `lineage_root_id = id` 行允许，沿用既有 CHECK 风格）。
  - `settings(namespace text NOT NULL CHECK (namespace IN ('pricing','routing-defaults','request-logging','websearch-interception','observability','release-check','ui','tenant-defaults.team','tenant-defaults.user','hub')), owner_org uuid NULL, owner_team uuid NULL, value jsonb NOT NULL, version bigint NOT NULL DEFAULT 1, updated_at timestamptz NOT NULL DEFAULT now())`，`UNIQUE (namespace, owner_org, owner_team) NULLS NOT DISTINCT`，CHECK `owner_team IS NULL OR owner_org IS NOT NULL`（D18）。
  - `ui_assets(kind text PRIMARY KEY CHECK (kind IN ('logo','favicon')), content_type text NOT NULL, bytes bytea NOT NULL CHECK (octet_length(bytes) <= 524288), sha256 text NOT NULL CHECK (sha256 ~ '^[0-9a-f]{64}$'), version bigint NOT NULL DEFAULT 1, updated_at timestamptz NOT NULL DEFAULT now())`。
  - `spend_exports(id uuid PK, org_id uuid NULL, requested_by text NOT NULL, format text NOT NULL CHECK (format IN ('csv','parquet')), range_from timestamptz NOT NULL, range_to timestamptz NOT NULL CHECK (range_to > range_from), state text NOT NULL CHECK (state IN ('queued','running','succeeded','failed','expired')), row_count bigint NOT NULL DEFAULT 0, byte_count bigint NOT NULL DEFAULT 0, error_code text, created_at, finished_at, expires_at, version)`；`spend_export_chunks(export_id uuid NOT NULL REFERENCES spend_exports ON DELETE CASCADE, seq integer NOT NULL, content bytea NOT NULL CHECK (octet_length(content) <= 8388608), PRIMARY KEY (export_id, seq))`。
  - `system_warning_acks(warning_id text NOT NULL, scope text NOT NULL, kind text NOT NULL CHECK (kind IN ('ignore','snooze')), acked_by text NOT NULL, created_at timestamptz NOT NULL DEFAULT now(), until timestamptz NOT NULL, PRIMARY KEY (warning_id, scope), CHECK (until <= created_at + interval '30 days'))`。
  - `cost_adjustments(id uuid PK, provider text NULL, model_group_id uuid NULL REFERENCES model_groups, margin numeric NOT NULL DEFAULT 0 CHECK (margin >= 0), discount numeric NOT NULL DEFAULT 0 CHECK (discount >= 0 AND discount < 1), effective_from timestamptz NOT NULL, effective_to timestamptz, overrides_revision bigint NOT NULL REFERENCES price_override_versions (revision), created_by text NOT NULL, version bigint NOT NULL DEFAULT 1, created_at, deleted_at, CHECK (num_nonnulls(provider, model_group_id) = 1))`。
  - `user_provider_connections(id uuid PK, user_id uuid NOT NULL REFERENCES users, credential_id uuid NOT NULL REFERENCES credentials, team_id uuid NOT NULL REFERENCES teams, ciphertext bytea NOT NULL, dek_id text NOT NULL, state text NOT NULL CHECK (state IN ('connected','reauth_required')), connected_at timestamptz NOT NULL, version, UNIQUE (user_id, credential_id))`。
  - ~~`api_keys.capabilities text[]` 与 `teams.capabilities text[]`~~：**不加**（D28，协调者裁定；设计 §8.12 全局 `[inference].capabilities` 是唯一来源，入口核对结论已记录）。
  - `teams.joinable boolean NOT NULL DEFAULT false`（OD-18）。`api_keys.origin` 的 CHECK 增加取值 `'playground'`（Task 13b 的 playground key，原取值 `manual`、`cli_login`、`jwt_mapping` 不变）。
  - `audit_log`：新增索引 `(target_kind, target_id, at)` 与 `(actor_id, at)`，新增触发器函数 `litellm_audit_log_immutable()` 与两个触发器（行级 `BEFORE UPDATE OR DELETE`、语句级 `BEFORE TRUNCATE`）均 `RAISE EXCEPTION 'audit_log is append-only' USING ERRCODE = '42501'`（OD-4）。

- [x] **Step 1: 写失败测试**（`TestDb::fresh`，原生 SQL 断言约束）：
  - `schema_admin::audit_log_rejects_update_delete_and_truncate`（三种语句都以 `42501` 失败，插入仍成功）。
  - `schema_admin::settings_key_is_namespace_org_team_with_nulls_not_distinct`（两条全局同 namespace 冲突，org 级与全局并存，`owner_team` 非空而 `owner_org` 空被 CHECK 拒绝，未知 namespace 被拒绝）。
  - `schema_admin::limit_template_and_inline_policy_are_exclusive`（teams、end_users、api_keys 根行各一条）。
  - `schema_admin::snooze_longer_than_30_days_is_rejected`。
  - `schema_admin::ui_asset_over_512_kib_is_rejected`、`schema_admin::export_chunk_over_8_mib_is_rejected`。
  - `schema_admin::cost_adjustment_needs_exactly_one_target_and_discount_below_one`。
  - ~~`schema_admin::capabilities_reject_unknown_names`~~（随两列取消，D28）、`schema_admin::playground_origin_is_accepted_and_team_joinable_defaults_to_false`。
- [x] **Step 2: 红灯**（编译失败，用例引用的表尚不存在时先在测试里用 `query!` 以外的运行时 `sqlx::query` 编写，仅限本 DDL 测试文件）。
- [x] **Step 3: 改 `scripts/schema.sql`**（块头注释 `-- P10 管理面`），`xtask db-reset dev`，`xtask db-reset tpl`。
- [x] **Step 4: 绿灯** `schema_admin::`，另跑 `xtask sqlx-prepare --check` 与 `schema_meta` 启动校验用例 `infra_postgres::schema::` 确认旧用例不回归。
- [x] **Step 5: 提交** 两个，先单独 `chore(db): admin surface tables, settings scopes, audit immutability`（只含 `scripts/schema.sql`，立即合入），再 `test(db): admin surface schema checks`（只含测试文件与 `.sqlx`）。

---

### Task 2: `schema.sql` 请求与错误日志表（`chore(db)`，立即合入）

**Files:**
- Modify: `scripts/schema.sql`
- Test: `tests/test_suite/suite/infra_postgres/request_log_schema.rs`；Modify: `suite/infra_postgres/mod.rs`

**Interfaces:**
- Consumes: 设计 §8.26.2 的列表与索引、P2 的分区函数、Task 1 的 `schema_admin::` 测试文件同目录约定。
- Produces（DDL）:
  - `request_logs`：列逐项取自 §8.26.2（`request_id text`、`started_at timestamptz`、`ended_at`、`duration_ms integer`、`ttft_ms integer`、`instance_id uuid`、`surface text CHECK`（`inference|mcp|passthrough|a2a|realtime`）、`route_family text`、`http_status smallint`、`outcome text CHECK`（十个取值）、`error_code text`、`error_message text CHECK (octet_length <= 2048)`、`upstream_status smallint`、`key_id uuid`、`key_prefix text`、`org_id`、`team_id`、`project_id`、`user_id`、`service_account_id`、`end_user_id`、`agent_id`、`client_ip inet`、`user_agent text CHECK (octet_length <= 256)`、`session_id text`、`tags text[]`、`requested_model text`、`requested_group_id`、`served_group_id`、`deployment_id`、`provider text`、`attempts smallint`、`fallback_used boolean`、`cache_hit boolean`、`stream boolean`、`usage_summary jsonb`、`cost_display numeric`、`trace_id text`、`mcp_server_id`、`tool_name text`、`guardrail_ids uuid[]`、`guardrail_summary jsonb`、`body_stored boolean`、`sample_weight integer NOT NULL DEFAULT 1 CHECK (sample_weight >= 1)`），`PARTITION BY RANGE (started_at)`，主键 `(started_at, request_id)`，`request_logs_default` DEFAULT 分区，设计列出的 8 个索引，另补查询过滤所需的 `(trace_id) WHERE trace_id IS NOT NULL`、`(tool_name, started_at DESC) WHERE tool_name IS NOT NULL`、`(mcp_server_id, started_at DESC) WHERE mcp_server_id IS NOT NULL`、GIN `(tags)`、`(request_id text_pattern_ops)`（`request_id_prefix`），使 Task 30 的 `tag`、`tool`、`trace_id`、`mcp_server_id`、`request_id_prefix` 过滤都有索引支撑（P9 Task 53b 的 trace 读取也按 `trace_id` 聚合）。认证失败行 CHECK：`outcome = 'rejected_auth'` 时 `org_id`、`team_id`、`user_id`、`key_id` 均为空且 `key_prefix` 为 8 位。
  - `request_log_bodies(started_at, request_id, team_id uuid NOT NULL, dek_id text NOT NULL, request_body bytea, response_body bytea, upstream_request bytea, truncated boolean NOT NULL, redactions jsonb NOT NULL DEFAULT '{}', PRIMARY KEY (started_at, request_id))` 日分区加 DEFAULT 分区，列 `team_id` 带索引。
  - `request_rollups`：月分区，维度 `(day date, org_id, team_id, project_id, key_id, user_id, end_user_id, agent_id, served_group_id, provider text, deployment_id, route_family text, http_status smallint, cache_hit boolean, client_kind text)`，`UNIQUE NULLS NOT DISTINCT`，指标 `requests`、`errors`、`sampled_logs`、`duration_ms_sum`、`ttft_ms_sum`、`ttft_count`、`input_tokens`、`output_tokens`、`cache_read_tokens`、`cache_write_tokens`，均 `bigint NOT NULL DEFAULT 0`。
  - `tool_call_rollups(day, mcp_server_id, tool_name, org_id, team_id, calls, errors, duration_ms_sum)` 与 `guardrail_rollups(day, guardrail_id, org_id, team_id, decision text CHECK, count, duration_ms_sum)`，均月分区加 `UNIQUE NULLS NOT DISTINCT`。
  - `deployment_health_checks(check_id uuid, deployment_id uuid, model_group_id uuid, checked_at timestamptz, source text CHECK (source IN ('probe','manual','circuit')), status text, latency_ms integer, error_class text, error_message text, checked_by text, instance_id uuid, PRIMARY KEY (checked_at, check_id))` 月分区，索引 `(deployment_id, checked_at DESC)`。
  - `request_log_erasures(id uuid PRIMARY KEY, requested_by text NOT NULL, org_id uuid NULL, user_id uuid NULL, end_user_id uuid NULL, state text NOT NULL CHECK (state IN ('pending','running','done','failed')), rows_done bigint NOT NULL DEFAULT 0, created_at timestamptz NOT NULL DEFAULT now(), finished_at timestamptz, CHECK (num_nonnulls(user_id, end_user_id) = 1))`（`request-logs/erasure` 的持久化请求，Task 30 创建、Task 32 分批执行并可在崩溃后续做）。

- [x] **Step 1: 写失败测试**：
  - `request_log_schema::partitioned_tables_are_range_partitioned_with_default_partition`（查 `pg_partitioned_table` 与 `pg_inherits`）。
  - `request_log_schema::ensure_partitions_creates_seven_daily_partitions_for_request_logs_and_bodies`（调用 `litellm_ensure_partitions('request_logs', 'day', 7)`，分区名 `request_logs_pYYYYMMDD`）。
  - `request_log_schema::rollup_unique_key_treats_nulls_as_equal`（两条维度全空的行冲突）。
  - `request_log_schema::auth_failure_row_with_tenant_columns_is_rejected`。
  - `request_log_schema::sample_weight_below_one_is_rejected`、`request_log_schema::error_message_over_2_kib_is_rejected`、`request_log_schema::erasure_request_needs_exactly_one_subject`。
  - `request_log_schema::trace_tag_tool_and_prefix_filters_use_an_index`（对每个过滤器 `EXPLAIN` 断言存在 Index 或 Bitmap 扫描节点而非全分区顺序扫描，表中播种足量行使规划器有选择）。
  - `request_log_schema::list_query_prunes_to_requested_days`（对 7 天分区各插一行，`EXPLAIN (FORMAT JSON)` 的 `Plans` 只含被查询区间的分区）。
- [x] **Step 2: 红灯。** **Step 3: 改 `schema.sql`** 并 `xtask db-reset dev|tpl`。**Step 4: 绿灯** `request_log_schema::`。**Step 5: 提交** 两个，先单独 `chore(db): request log, rollup and health check tables`（只含 `scripts/schema.sql`），再 `test(db): request log schema checks`。

---

### Task 3: domain 授权矩阵、权限名表与 RBAC 能力来源（§6.2、§8.11 权限模型，OD-17，P0 Task 19 转来约束 1、2）

**Files:**
- Create: `crates/domain/src/permissions.rs`
- Modify: `crates/domain/src/authz.rs`、`crates/domain/src/lib.rs`
- Test: `tests/test_suite/suite/domain/permissions.rs`、`tests/test_suite/suite/domain/authz_matrix.rs`、`tests/test_suite/fixtures/admin/authz_matrix.toml`；Modify: `suite/domain/mod.rs`

**Interfaces:**
- Consumes: 现有 `domain::authz::{Role, RoleScope, RoleGrant, KeyScope, Caller, Subject, AdminResource, Action, Target, authorize, Decision, DenyReason, role_ceiling_allows, may_manage_member, owner_reach}`，`domain::controls::rules::Capability`。
- Produces:
  - `AdminResource` 新增变体 `Projects`、`Analytics`、`Settings`、`UiSettings`、`Health`、`System`、`Catalog`、`Routing`、`Pricing`、`Passthrough`、`EndUsers`、`ServiceAccounts`、`AccessGroups`、`Grants`、`TenantDefaults`、`ProviderSpecs`、`Cache`、`JobRuns`、`ProviderConnections`（只做加法，若 P7 Task 6、P8、P9 已加入同名变体则沿用不重复）。
  - `Action` 新增 `ImportBilling`（`billing:import`，Task 46b，**只授予 platform_admin**，D24）、`UpdateOrgProfile`（`organizations:update_profile`，org_admin 本组织只可改 `name`，D25）、`AdjustBudget`（`billing:adjust`）、`EraseRequestLogs`（`request_logs:erase`）、`RunHealthCheck`（`health:run`）。
  - `domain::permissions::permission_name(action: &Action) -> &'static str`（`<resource>:<action>`，`Read(R)` 为 `:read`，`Write(R)` 为 `:write`，特权动作取设计名，`ModelGroups` 与 `Deployments` 同为 `models`，`Limits` 为 `limits`，`BillingOperations` 的读为 `billing:read`，`ResolveBilling` 为 `billing:resolve`，`AuditLogs` 为 `audit`）。
  - `domain::permissions::permissions_of(subject: &Subject, at: &Target) -> BTreeSet<&'static str>`（`GET me` 的展开权限集合：对 `AdminResource::ALL` × `{Read, Write}` 与全部特权动作逐一调用 `authorize`，取 Allow 者的名字）。`AdminResource::ALL: &[AdminResource]` 常量加入。
  - `domain::permissions::effective_capabilities(key: &[String], team: &[String]) -> BTreeSet<Capability>`（并集，未知名字忽略）与 `grantable_capabilities(actor: &BTreeSet<Capability>, requested: &[Capability]) -> Result<(), Capability>`（返回第一个自己没有的）。
  - 授权规则（design §8.11 的"作用域"列，实现于 `authz.rs` 的 `grant_allows`）：`P` platform_admin 全部，`O` 仅本组织（含私有资源），`T` 仅本团队，`M` 仅 `owner_user = 自己`，`B` billing_admin 只有 `spend`、`billing`、`budget-adjustments`、`analytics`、`request_logs:read`（设计 §8.11.8 的 `request-logs` 行 B 可列表）的读与 `billing:resolve`、`billing:adjust`，不含 `request_logs:read_body` 与任何租户写，`platform_viewer` 读一切但不含 `request_logs:read_body`，**`org_admin`、`team_admin`、`member` 同样没有 `request_logs:read_body`（只有 `P`，D23；设计 §8.11.8 原写 O；T；M 的 body 范围已回写更正）**。`ProviderConnections` 对任何 console session 的自己的对象开放，与角色无关（D26）。项目借用 `Teams` 授权的旧约定（`app::admin::tenancy` 注释称项目没有独立资源）由本任务新增的 `AdminResource::Projects` 取代，`team_admin` 对本团队的项目可写，`project_admin` 只对本项目的 key 与限额，`viewer` 只读。

- [x] **Step 1: 写失败测试**：
  - `authz_matrix::every_role_scope_resource_action_cell_matches_the_table`：读取 `fixtures/admin/authz_matrix.toml`，每行 `(role, scope_relation, resource, action, expected)`，`scope_relation ∈ {platform, own_org, other_org, own_team, other_team_same_org, own_project, other_project_same_team, own_object, other_object}`，由测试把关系构造成 `Subject` 与 `Target`，断言 `authorize` 结果。矩阵必须覆盖 `platform_admin`、`platform_viewer`、`org_admin`、`team_admin`、`project_admin`、`member`、`viewer`、`billing_admin` 八个角色（含 `projects:read/write`）。`AdminResource` 的新增变体与 P9 Task 4 按字母序取并集合并，同名不重复。表由 design §8.11.1 至 §8.11.9 的"作用域"列逐行手写，文件头注明来源行号。
  - `authz_matrix::org_admin_cannot_reach_platform_or_other_orgs`（`org = None` 的全局目标、他组织目标、`owner_reach` 缺失，对每个 P10 资源的 Read 与 Write 全部 Deny）。
  - `authz_matrix::platform_viewer_never_reads_request_log_bodies`、`authz_matrix::org_admin_cannot_read_request_log_bodies`（`oa_body`，D23）、`authz_matrix::provider_connections_are_every_console_sessions_own_and_nobody_elses`（D26）、`authz_matrix::billing_admin_lists_request_logs_but_has_no_body_or_tenant_write`、`authz_matrix::project_admin_is_limited_to_own_project_and_viewer_is_read_only`、`authz_matrix::team_admin_writes_projects_of_own_team_only`。
  - `authz_matrix::key_caller_needs_admin_scope_before_grants_apply`（只有 `inference` scope 的 key 对任何管理动作 `MissingKeyScope`）。
  - `permissions::permission_names_follow_resource_action_form`（对 `AdminResource::ALL` 与全部 `Action` 断言名字匹配 `^[a-z_]+:[a-z_]+$`，且集合与 design §8.11 出现的权限名全集一致：`organizations`、`teams`、`projects`、`users`、`service_accounts`、`memberships`、`end_users`、`tags`、`access_groups`、`grants`、`settings`、`limits`、`keys`（含 `keys:rotate`）、`billing`（含 `billing:adjust`、`billing:resolve`）、`models`、`health`（含 `health:run`）、`credentials`、`pricing`、`catalog`、`routing`、`passthrough`、`spend`、`request_logs`（含 `read_body`、`erase`）、`analytics`、`audit`、`system`、`ui_settings`、`vector_stores`、`tools`）。
  - `permissions::permissions_of_matches_authorize_for_every_name`（对一组代表主体，`permissions_of` 含某名当且仅当对应 `authorize` Allow）。
  - `permissions::capabilities_are_the_union_of_key_and_team_and_unknown_names_are_ignored`、`permissions::cannot_grant_a_capability_the_actor_lacks`。
- [x] **Step 2: 红灯。** **Step 3: 实现**（`authz.rs` 变体与规则，`permissions.rs` 函数，`lib.rs` 导出）。**Step 4: 绿灯** `domain::authz_matrix::` 与 `domain::permissions::`，并跑既有 `domain::authz::` 确认不回归。**Step 5: 提交** `feat(domain): admin authorization matrix, permission names and capability union`。

---

### Task 4: 管理面错误、并发与分页（§8.11 约定，D2 至 D5，OD-2），拆为 4a 与 4b

**拆分。** **4a 不依赖 P6**：`failure.rs`、`route.rs`、`paging.rs`、`registry.rs`、`app::error` 与 `status_and_code` 的映射、工作区 axum 特性，测试 `errors::`（映射表与固定文案，用 `RouteTable` 搭的测试路由）、`paging::`、`route_table::`，一个提交。**4b 依赖 P6 Task 29 落地**：`etag.rs` 与对 P6 `IfMatch`、`AdminError` 的接线，测试 `concurrency::`，一个提交。下文 Files 与 Interfaces 按此归属，Step 4 先跑 4a 的前缀，P6 合入后补跑 4b 的 `http_admin::concurrency::`。

**Files:**
- Create: `crates/app/src/admin/failure.rs`、`crates/api-http/src/admin/{route.rs, etag.rs, paging.rs, registry.rs}`
- Modify: `crates/app/src/error.rs`、`crates/app/src/admin/mod.rs`、`crates/api-http/src/error.rs`、`crates/api-http/src/admin/mod.rs`、`Cargo.toml`（工作区 `axum` 加 `json`、`query`、`matched-path`、`form` 特性，`tower-http` 加 `set-header`、`trace`）、`crates/api-http/Cargo.toml`
- Test: `tests/test_suite/suite/http_admin/{mod.rs, errors.rs, concurrency.rs, paging.rs}`；Modify: `suite/main.rs`

**Interfaces:**
- Consumes: P6 Task 29 的 `AdminCaller`、`IdempotencyKey`、`IfMatch(Option<u64>)`、`Page { cursor, limit }`、`AdminError`、`admin::router`，`api_http::error::status_and_code`。
- Produces:
  - `app::admin::failure::AdminFailure`（D2 的变体，`thiserror`，`Debug` 不含 secret），`impl From<AdminFailure> for AppError`，`AppError::Admin(#[from] AdminFailure)`，`AppError::is_client_fault` 的对应分支。`status_and_code` 新增 `AppError::Admin(e)` 的映射函数 `admin(e: &AdminFailure) -> (StatusCode, &'static str)`，状态码与 code 如 D2。
  - `api_http::admin::etag::{etag_value(version: u64) -> HeaderValue, require_if_match(m: IfMatch) -> Result<u64, AdminFailure>, with_etag(resp, version) -> Response}`（缺失为 `PreconditionRequired`，D4 的非法形态为 `invalid_request`）。
  - `api_http::admin::paging::{clamp_limit(requested: Option<u32>) -> u32, encode_cursor<K: Serialize>(k: &K, id: &str) -> String, decode_cursor<K: DeserializeOwned>(s: &str) -> Result<(K, String), AdminFailure>, Paged<T> { items: Vec<T>, next_cursor: Option<String> }}`。
  - `api_http::admin::route::{RouteSpec { method: Method, path: &'static str, operation: &'static str, public: bool }, RouteTable<S>}`，`RouteTable::new()`、`.get/.post/.put/.patch/.delete(path, operation, handler)` 同时向 axum `Router` 注册并记录 `RouteSpec`，`.into_parts() -> (Router<S>, Vec<RouteSpec>)`；`admin::registry::all_specs() -> Vec<RouteSpec>` 汇总各模块的 `pub fn specs()`。

- [x] **Step 1: 写失败测试**（进程内 `oneshot`，测试路由由 `RouteTable` 搭出）：
  - `errors::every_admin_failure_maps_to_the_documented_status_and_code`（表驱动全部变体，含 `details.fields`）。
  - `errors::persistence_errors_are_generic`（`Persistence` 的响应体恒为固定文案，不含传入的约束名）。
  - `errors::not_found_and_forbidden_bodies_carry_no_row_details`。
  - `errors::envelope_is_the_p6_admin_envelope`（`{"error":{"code","message","details"}}`，`Content-Type: application/json`，`Cache-Control: no-store`）。
  - `concurrency::get_carries_quoted_etag_equal_to_body_version`、`concurrency::write_without_if_match_is_428`（OD-2）、`concurrency::stale_if_match_is_409_version_conflict`、`concurrency::weak_or_star_if_match_is_400`。
  - `paging::limit_above_cap_is_clamped_and_cursor_is_opaque`（`limit=100000` 夹到 200，游标是 base64url，不含明文列名之外的任何租户数据）、`paging::malformed_cursor_is_400`、`paging::tampered_cursor_cannot_widen_visibility`（对一个只可见 3 行的主体，把游标改到更早位置只能得到其可见行，不得到别人的行）。
  - `route_table::specs_record_every_registered_route`、`route_table::public_flag_defaults_to_false`。
- [x] **Step 2: 红灯。** **Step 3: 实现**（`AppError` 新变体并更新 `app::error` 的穷举，`status_and_code` 新分支，其余文件）。**Step 4: 绿灯** `http_admin::errors::`、`http_admin::concurrency::`、`http_admin::paging::`，并跑 `api_http::error::`（既有穷举用例）确认不回归。**Step 5: 提交** `feat(api): admin failures in apperror, etag, cursor paging and route table`。

---

### Task 5: 通用幂等助手（§8.11 幂等，D6），app 与 infra 部分不依赖 P6，`http_admin::idempotency::` 用例依赖 P6 Task 29 落地

**Files:**
- Create: `crates/app/src/admin/idempotent.rs`
- Modify: `crates/ports/src/idempotency.rs`、`crates/infra-postgres/src/idempotency.rs`、`crates/infra-postgres/src/keys.rs`（`take_slot` 改为调用通用助手）、`crates/app/src/admin/keys.rs`（摘要函数改用通用实现）、`crates/app/src/admin/mod.rs`
- Test: `tests/test_suite/suite/app/admin/idempotency.rs`、`suite/http_admin/idempotency.rs`

**Interfaces:**
- Consumes: 现有 `ports::idempotency::{IdempotencyKey, IdemState, IdempotencyRepo, RETENTION}`，`idempotency_keys` 表，P6 的 `IdempotencyKey(Option<String>)` 提取器。
- Produces:
  - `ports::idempotency::{IdemOutcome { Fresh, Replay { resource_id: Option<String>, status: u16, body: Option<serde_json::Value> }, Mismatch }, RequiredPolicy { Required, Optional }}`。
  - `infra_postgres::idempotency::{claim(conn: &mut PgConnection, k: &IdempotencyKey) -> Result<IdemOutcome, IdemError>, finish(conn: &mut PgConnection, k: &IdempotencyKey, resource_id: Option<&str>, status: u16, body: Option<&serde_json::Value>) -> Result<(), IdemError>}`（`claim` 在事务内先 `INSERT … ON CONFLICT DO NOTHING` 取槽，已存在且未过期则等待持有者提交或回滚后按摘要比较，过期则替换，响应存 `response = {"status","body"}`）。
  - `app::admin::idempotent::{request_digest(op: &str, target: Option<&str>, body: &serde_json::Value) -> [u8; 32]（规范化 JSON，键排序，剔除 SECRET_FIELDS），resolve(policy: RequiredPolicy, header: Option<&str>) -> Result<Option<String>, AdminFailure>, principal_id(actor: &Actor) -> String}`，`keys.rs` 删除私有重复实现。

- [x] **Step 1: 写失败测试**：
  - `idempotency::same_key_same_request_replays_status_and_body`、`idempotency::same_key_different_request_is_422_idempotency_mismatch`、`idempotency::rolled_back_write_leaves_no_record`、`idempotency::concurrent_same_key_runs_the_write_once`（8 个并发，恰 1 次业务写，其余得到同一重放）、`idempotency::expired_record_is_replaced`、`idempotency::response_carrying_plaintext_is_never_stored`（`body = None` 时重放得 409 `secret_already_issued`）。
  - `idempotency::replay_revalidates_current_permission`（首次后把用户降权，重放得 403，不返回旧响应）。
  - `idempotency::missing_header_on_required_route_is_400_idempotency_key_required`、`idempotency::header_longer_than_255_is_400`。
  - `idempotency::digest_ignores_key_order_and_strips_secret_fields`。
  - 回归 `app::keys::` 全部既有用例通过（`take_slot` 迁移不改变行为）。
- [x] **Step 2: 红灯。** **Step 3: 实现。** **Step 4: 绿灯** `app::admin::idempotency::`、`http_admin::idempotency::`、`app::keys::`、`infra_postgres::keys::`，`xtask sqlx-prepare`。**Step 5: 提交** `refactor(admin): one idempotency claim and digest for every admin write`。

---

### Task 5b: 审计写入助手与 `audit-logs` 资源（§8.9、§8.11.8，D9，A.2-g33 的 `/audit`、`/audit/{id}`），HTTP 部分依赖 P6 Task 29 落地

**Files:**
- Create: `crates/domain/src/admin/{mod.rs, audit_action.rs}`、`crates/app/src/admin/audit.rs`、`crates/api-http/src/admin/audit.rs`、`crates/infra-postgres/src/admin/audit.rs`
- Modify: `crates/domain/src/lib.rs`、`crates/app/src/admin/mod.rs`、`crates/api-http/src/admin/registry.rs`
- Test: `tests/test_suite/suite/domain/audit_action.rs`、`suite/app/admin/audit.rs`、`suite/http_admin/audit.rs`、`fixtures/admin/parity/g33-audit.toml`

**Interfaces:**
- Consumes: `ports::tenancy::{AuditEntry, AuditActorKind, Actor}`，P8 的 `domain::alerting` 映射常量（已合入时）。
- Produces:
  - `domain::admin::AuditAction`（枚举加 `as_str() -> &'static str` 与 `FromStr`，覆盖 `team.create|update|delete`、`user.create|update|disable|delete`、`org.create|update|delete`、`project.*`、`membership.*`、`service_account.*`、`end_user.*`、`tag.*`、`grant.create|revoke`、`key.*`（与 `key_lifecycle` event 名一致）、`model_group.create|update|delete`、`deployment.create|update|delete|enable|disable`、`credential.create|update|delete`、`price_override.*`、`cost_adjustment.*`、`catalog.activate|rollback|refresh`、`settings.update`、`ui_settings.update`、`passthrough.*`、`provider_spec.attest`、`plugin.*`、`budget.adjust`、`billing.resolve`、`spend_export.create`、`request_logs.body_read`、`request_logs.erase`、`system.warning_ack`、`kek.rewrap`、`master_key.break_glass`）。
  - `app::admin::audit::{AuditDetails::diff(before: &serde_json::Value, after: &serde_json::Value, redact: &[&str]) -> serde_json::Value, audit_entry(actor: &Actor, ids: &impl IdGen) -> AuditEntry}`，字段名含 `secret`、`password`、`token`、`key`、`api_key`、`ciphertext`、`hash` 的值一律替换为 `"[redacted]"`，再整体经 `util::redaction::SecretRedactor`。
  - `GET /admin/v1/audit-logs`（`?org_id=&actor_id=&target_kind=&target_id=&action=&from=&to=&cursor=&limit=`，`from`、`to` 必填且跨度不超过 31 天，排序 `(at DESC, id DESC)`），`GET /admin/v1/audit-logs/{id}`，权限 `audit:read`，P 全部、O 仅本组织（`org_id` 不是其组织的行不可见），其余角色 403。

- [x] **Step 1: 写失败测试**：
  - `audit_action::names_are_unique_dotted_lowercase_and_round_trip`、`audit_action::names_cover_the_p8_admin_audit_mapping`（P8 `domain::alerting` 已合入时逐项断言 `team.create`、`team.delete`、`team.update`、`user.create`、`user.disable`、`user.update`、`user.delete`、`deployment.create`、`model_group.create`、`master_key.break_glass` 存在，未合入则按入口矩阵顺延）。
  - `audit::diff_redacts_secret_named_fields_at_any_depth`、`audit::diff_records_only_changed_fields`。
  - `audit_http::list_is_org_scoped_for_org_admin`、`audit_http::team_admin_member_viewer_get_403`、`audit_http::platform_viewer_can_read`、`audit_http::window_over_31_days_is_422`、`audit_http::get_of_foreign_org_row_is_404`。
  - `audit_http::no_route_can_modify_audit_rows`（对 `/admin/v1/audit-logs` 与 `{id}` 发 PUT、PATCH、DELETE 得 405）。
  - `audit_http::legacy_audit_routes_parity`（`/audit`、`/audit/{id}`）。
- [x] **Step 2: 红灯。** **Step 3: 实现**（`query!` 读取，不使用 `SELECT *`）。**Step 4: 绿灯** `domain::audit_action::`、`app::admin::audit::`、`http_admin::audit::`，`xtask sqlx-prepare`。**Step 5: 提交** `feat(admin): audit actions, redacted diffs and the audit-logs resource`。

---

### Task 6: 管理面速率限制、自锁防护与 `ctx.route` 约定（P6 E-T25-1，OD-6、OD-16，D6），依赖 P6 Task 29 落地

**Files:**
- Create: `crates/app/src/admin/{throttle.rs, lockout.rs}`
- Modify: `crates/ports/src/limits.rs`（`AuthFailureScope::AdminPrincipal([u8; 16])`）、`crates/infra-redis/src/limiter/keys.rs`、`crates/api-http/src/admin/extract.rs`（`ctx.route` 取原始路径）、`crates/api-http/src/admin/identity.rs`（`platform-settings/auth` 写入接入自锁防护）、`crates/app/src/admin/mod.rs`
- Test: `tests/test_suite/suite/app/admin/throttle.rs`、`suite/http_admin/{throttle.rs, edge.rs}`

**Interfaces:**
- Consumes: `ports::limits::{RateLimiter::hit_counter, AuthFailureScope, LimiterError}`，`app::ops::edge::EventLogThrottle`（同模式），P6 的 `domain::identity::network::{allowed, CidrLayers}`、`RequestContext { client_ip, route, … }`、`admin_route_permitted`、`route_allowed`、`AdminCaller`。
- Produces:
  - `app::admin::throttle::{AdminCallClass { Read, Write, Expensive }, AdminThrottleConfig { read_per_min: u64, write_per_min: u64, expensive_per_min: u64 }（默认 600、120、10，来自 `[admin.rate_limit]`）, AdminThrottle<L: RateLimiter>::check(&self, principal_id: &str, class: AdminCallClass) -> Result<(), AdminFailure>}`，超限为 `RateLimited { retry_after }`，限流器错误为 `Persistence`（失败关闭，503）。
  - `app::admin::lockout::guard(client_ip: IpAddr, before: &CidrLayers, after: &CidrLayers, confirmed: bool) -> Result<(), AdminFailure>`：写入前 `network::allowed(client_ip, before)` 为 `Ok` 而写入后 `network::allowed(client_ip, after)` 为 `Err(DeniedLayer)`，且 `confirmed = false` 时返回 `Lockout`（`details` 含 `client_ip` 与新白名单）。控制台与脚本以请求头 `X-Confirm-Lockout: true` 确认（OD-16）。
  - `AdminCaller` 构造 `RequestContext.route` 一律用 `parts.uri.path()`（原始路径，不含 query，不用 `MatchedPath`）。

- [x] **Step 1: 写失败测试**：
  - `admin_throttle::writes_over_the_window_are_429_with_retry_after`、`admin_throttle::reads_and_writes_have_separate_counters`、`admin_throttle::expensive_routes_use_the_stricter_counter`、`admin_throttle::counters_are_per_principal`、`admin_throttle::limiter_outage_fails_closed`。
  - `admin_edge::allowlist_write_excluding_the_caller_needs_confirmation`（409 `lockout_warning`，带确认头才写入，写入后审计含 `confirmed_lockout`）、`admin_edge::allowlist_write_that_still_contains_the_caller_needs_no_confirmation`。
  - `admin_edge::route_is_the_raw_path_without_query`（带 query 与尾斜杠变体的请求，`key_route_acl` 对 `allowed_routes` 的判定与精确路径一致，不因 `MatchedPath` 放行）。
  - `admin_edge::master_key_needs_break_glass`（bootstrap 之后 master key 调任一管理路由为 403，`break_glass = true` 时放行并写 `master_key.break_glass` 审计）。
  - `admin_edge::session_authenticated_calls_pass_through_the_ip_allowlist_layers`（P6 E-T25-1 登记项：会话调用也受平台白名单约束）。
- [x] **Step 2: 红灯。** **Step 3: 实现。** **Step 4: 绿灯** `app::admin::throttle::`、`http_admin::throttle::`、`http_admin::edge::`，及 `infra_redis::limiter::`。**Step 5: 提交** `feat(admin): per-principal throttle, lockout guard and raw route context`。

---

### Task 7: OpenAPI 3.1 导出、文档路由与 CSRF 遍历（§8.11、§8.25.1、A.2-g48 的 `/swagger`、g50 的文档行，OD-3、OD-8），依赖 P6 Task 29 落地

**Files:**
- Create: `crates/api-http/src/admin/openapi.rs`、`crates/api-http/src/docs.rs`、`xtask/src/openapi.rs`
- Modify: `Cargo.toml`（`utoipa`，版本取最新稳定且发布不少于 2 周，在本任务 Step 3 用 crates.io 核对后精确钉死并写进提交正文）、`crates/api-http/Cargo.toml`、`crates/api-http/src/lib.rs`、`crates/server/src/cli.rs`（子命令 `openapi [--data-plane]`，打印文档，不启动服务）、`xtask/src/main.rs`、P6 的 `crates/api-http/src/admin/{bootstrap,license,identity,invitations,me}.rs`（加 `#[utoipa::path]` 与 `ToSchema` 派生，P6 D1 把这件事留给 P10）
- Test: `tests/test_suite/suite/http_admin/{openapi.rs, csrf.rs}`、`suite/xtask/openapi.rs`、`fixtures/admin/parity/g50-docs.toml`、`fixtures/admin/parity/g49-ops.toml`

**Interfaces:**
- Consumes: Task 4 的 `RouteTable`、`registry::all_specs()`，P6 路由，P7、P8、P9 路由（未合入则按入口矩阵豁免）。
- Produces:
  - `api_http::admin::openapi::{ApiDoc, admin_document() -> serde_json::Value}`（`openapi = "3.1.0"`，每个 operation 有唯一 `operationId`，响应体 schema 不含 secret 字段名，创建 key 的响应是唯一例外并在 schema 描述里标明"仅此一次"），`GET /admin/v1/openapi.json`（需任一管理主体）。
  - `api_http::docs::{data_plane_document() -> serde_json::Value}`（OD-3：由数据面路由表生成），`GET /v1/openapi.json`（需任一有效网关凭证，匿名 401，用户裁定（按推荐方案，2026-12-03）；只含路径、方法、摘要与认证要求）。
  - 重定向：`GET /swagger`、`GET /redoc` 为 302 到 `/ui/api-reference`，`GET /`（`ROOT_REDIRECT_URL` 等价项为 `[console] root_redirect`，默认 `/ui`）。
  - `litellm-server openapi [--data-plane]`，`xtask openapi [--check]`（运行构建好的 server 二进制取文档，写入 `console/openapi/admin.json` 与 `data_plane.json`，`--check` 只比较）。

- [x] **Step 1: 写失败测试**：
  - `openapi::document_is_valid_openapi_3_1`（版本串、`paths` 非空、全部 `$ref` 可解析、`operationId` 唯一、每个 `security` 引用存在）。
  - `openapi::every_route_table_route_is_documented`、`openapi::every_documented_admin_route_exists_in_the_router`（已合入阶段的路由集合，未合入的按入口矩阵豁免并在测试里列出被豁免的前缀）。
  - `openapi::no_response_schema_exposes_secret_field_names`（属性名含 `secret`、`password`、`token`、`api_key`、`ciphertext`、`key_hash`、`wrapped_dek` 者必须在创建一次性响应的白名单内）。
  - `openapi::admin_document_requires_authentication`、`openapi::data_plane_document_is_public_and_lists_only_routes`。
  - `csrf::every_unsafe_route_rejects_cookie_without_token`（遍历 `admin_document()` 里全部 POST、PUT、PATCH、DELETE，用 P6 会话 cookie 不带 `X-CSRF-Token`，路径参数用随机 UUID，期望 403 `csrf_failed`，除文档登记为 `public` 的路由外）、`csrf::bearer_key_needs_no_csrf_on_any_unsafe_route`（同一遍历，Bearer 管理 key，不得得到 `csrf_failed`）。
  - `docs::swagger_redoc_and_root_redirect`、`docs::admin_cors_is_closed_by_default`（带 `Origin` 的预检在默认配置下不返回 `access-control-allow-origin`）。
  - `xtask_openapi::generated_files_match_the_server_documents`（`--check` 通过，改动一个 handler 注解后失败）。
  - `openapi::legacy_docs_and_ops_rows_parity`（A.2-g50 文档行与 g49 中归 P10 的行，OD-8 的处置逐行写入 fixture）。
  - **裁定（用户裁定（按推荐方案，2026-12-03））**：`g50-docs.toml` 逐行记设计表（A.2 运行时注册路由，11 行）的处置，`a2_rows` 与 908 条不变；专用用例 `p10_closure::runtime_registered_route_rows_have_exactly_one_disposition_each` 取代上一条中"A.2-g50 文档行"的集合相等检查。`/openapi.json` 转 `GET /admin/v1/openapi.json`（HTTP 路由已实现，与 `openapi` 子命令同一构造器），`/redoc` 与 `/` 按已提供路由，`/docs/oauth2-redirect` 不适用，挂载与透传行只记 `other_phase`。
- [x] **Step 2: 红灯。** **Step 3: 实现。** **Step 4: 绿灯** `http_admin::openapi::`、`http_admin::csrf::`、`http_admin::docs::`、`xtask::openapi::`，`cargo build --profile release-fast -p litellm-server`（子命令需要二进制）。**Step 5: 提交** 两个，`feat(api): utoipa document, docs routes and openapi subcommand` 与 `feat(xtask): openapi generate and check`。

---
## Part A：租户、授权与 Key（§8.11.2、§8.11.3、§6.1、§6.2）

### Task 8: 租户用例 A：组织、团队、项目与成员（D7、D8、D3，P2 E-T20-2、E-T20-5，P3 E-T9-1 ⑥，P4 OD-4）

**Files:**
- Create: `crates/app/src/admin/scope.rs`、`crates/infra-postgres/src/admin/mod.rs`、`crates/infra-postgres/src/admin/tenancy_read.rs`
- Modify: `crates/app/src/admin/tenancy.rs`、`crates/ports/src/tenancy.rs`、`crates/infra-postgres/src/tenancy.rs`、`crates/domain/src/admin/mod.rs`
- Test: `tests/test_suite/suite/app/admin/tenancy_orgs.rs`

**Interfaces:**
- Consumes: 现有 `Tenancy<R, G>`、`TenancyRepo::{load_target, member_grants, membership_user, set_limit_policy}`、`domain::authz::{role_ceiling_allows, may_manage_member, owner_reach}`、Task 3 的 `grantable_capabilities`、P4 Task 5 的 `domain::responses::StorePolicy`（未合入则本任务不含 `store_policy` 字段，由 P4 合入后补一个提交）、Task 5b 的 `audit_entry`。
- Produces:
  - `app::admin::scope::TargetLoader<R: TenancyRepo>::target_of(&self, t: LimitTarget) -> Result<Target, AdminFailure>`（包装 `load_target`，缺失或已删除为 `NotFound`，调用方按 D3 决定对外呈现）。
  - `ports::tenancy::{OrgPatch, TeamPatch, ProjectPatch}`（全部字段 `Option`，`deny_unknown_fields`）：`OrgPatch { name, allowed_models, end_user_auto_create, end_user_cap, end_user_default_policy }`，`TeamPatch { name, allowed_models, model_aliases, blocked, allowed_tags, default_tags, end_user_sources, priority_class, ptu_share, joinable, store_policy, policies, allowed_prompts, allowed_plugins, allowed_search_tools, allowed_harnesses }`（后五项是 P9 Task 1 加的 `text[]` 列，依赖 P9 合入，写入经 `Gate::check_write`（`FeatureId::ScopedPolicies`、`ScopedPrompts` 等，对应 P6 的 `GatedConfig` 形态），同事务 bump 组织 revision，空数组语义"不受限"），`ProjectPatch { name, allowed_models, priority_class }`。
  - `TenancyRepo` 新增 `update_org`、`update_team`、`update_project`（均 `(audit, id, expected_version, &Patch) -> Result<u64, TenancyError>`，同事务写审计、bump 受影响组织 revision，`end_user_default_policy` 写入同事务递增 `organizations.version`），`list_orgs`、`list_teams`、`list_projects`、`list_members`（均 `(&VisibleScope, &Filter, &PageRequest) -> Result<Page<Row>, TenancyError>`，可见性谓词在 SQL 里），`get_org`、`get_team`、`get_project`，`update_membership_role(audit, id, expected_version, role)`。
  - `Tenancy::{get_*, list_*, update_org, update_team, update_project, update_member_role}`，授权先于存在性与归属检查，`Target` 一律经 `TargetLoader`。
  - `domain::admin::VisibleScope { Platform, Orgs(BTreeSet<OrgId>), Teams(BTreeSet<TeamId>), SelfOnly(UserId) }` 与 `visible_scope(subject: &Subject, resource: AdminResource) -> VisibleScope`（纯函数，列表接口用它）。
  - 别名校验 `Tenancy::validate_aliases(owner_org: OrgId, aliases: &BTreeMap<String, String>) -> Result<(), AdminFailure>`：每个别名目标必须解析为该组织可见的 model group（全局或本组织私有），否则 `Validation` 带 `model_aliases.<key>` 路径（P3 E-T9-1 ⑥：坏别名会使整体加载失败）。

- [x] **Step 1: 写失败测试**（真实 PG，`TestDb::fresh`）：
  - `tenancy_admin::org_admin_updates_only_own_org`、`tenancy_admin::team_admin_updates_own_team_but_not_org_fields`、`tenancy_admin::update_with_stale_version_conflicts`。
  - `tenancy_admin::team_update_bumps_org_revision_so_principal_cache_refreshes`（更新 `allowed_tags` 后经 `SnapshotHandle::subscribe_invalidations` 收到该组织失效）。
  - `tenancy_admin::org_default_end_user_policy_write_bumps_org_version`（P2 E-T20-5）。
  - `tenancy_admin::team_alias_to_unknown_or_foreign_group_is_validation_error`。
  - `tenancy_admin::store_policy_round_trips_through_the_domain_type_and_rejects_unknown_fields`（P4 合入后）。
  - ~~`tenancy_admin::capabilities_cannot_exceed_the_actors_own`~~（OD-17 不采纳，D28）。`OrgPatch` 的 `name` 走 `organizations:update_profile`，其余字段走 `organizations:write`（D25），测试 `tenancy_orgs::org_admin_updates_only_the_name_of_its_own_organization`。
  - `tenancy_admin::object_permission_fields_write_bumps_revision_and_is_gated`（`policies`、`allowed_prompts`、`allowed_plugins`、`allowed_search_tools`、`allowed_harnesses`，依赖 P9 与 P6）。
  - `tenancy_admin::role_ceiling_on_member_writes`（`team_admin` 不能授予 `org_admin`，`org_admin` 不能修改平台管理员的成员关系）。
  - `tenancy_admin::targets_come_from_rows_not_request_ids`（请求声明的 team 属于别的组织则 `Forbidden`，且无任何写入）。
  - `tenancy_admin::list_is_keyset_ordered_and_filtered_in_sql`（`org_admin` 的列表只含本组织，翻页覆盖全部可见行且无重复）、`tenancy_admin::list_teams_state_deleted_shows_only_soft_deleted_in_scope`。
  - `tenancy_admin::project_update_is_gated_by_projects_feature_for_creation_only`（P6 `Gate::check_write(FeatureId::Projects)`：无授权时创建被拒、收窄与删除放行，依赖 P6）。
- [x] **Step 2: 红灯。** **Step 3: 实现**，`xtask sqlx-prepare`。**Step 4: 绿灯** `app::admin::tenancy_orgs::`。**Step 5: 提交** `feat(admin): organization, team and project updates with scoped lists`。

---

### Task 9: 租户用例 B：用户、服务账号、end-user、tag 与成员关系视图（P2 E-T19-7、E-T20-2、E-T20-5，设计 §6.1 级联矩阵，Review Focus 10）

**Files:**
- Create: `crates/app/src/admin/{users.rs, end_user_admin.rs}`、`crates/infra-postgres/src/admin/{users.rs, tags.rs}`
- Modify: `crates/app/src/admin/{tenancy.rs, cascade.rs, mod.rs}`、`crates/ports/src/tenancy.rs`（`ConflictKind::LastPlatformAdmin`、用户与 tag 的读写方法）、`crates/ports/src/end_users.rs`、`crates/infra-postgres/src/{tenancy.rs, end_users.rs}`
- Test: `tests/test_suite/suite/app/admin/{tenancy_users.rs, tags.rs, end_users_admin.rs}`

**Interfaces:**
- Consumes: Task 8 的 `TargetLoader`、`VisibleScope`，现有 `Tenancy::{create_user, create_service_account, create_tag, disable_user, remove_member}`、`EndUserRepo::block`、P6 Task 15 的 `LimitPoint::InviteUser` 与用户数硬点（`max_users`，依赖 P6）。
- Produces:
  - `Tenancy::{get_user, list_users, update_user, delete_user, unblock_user, bulk_create_users, bulk_update_users, list_memberships, update_service_account, delete_service_account, list_service_accounts, update_tag, delete_tag, list_tags}`。`update_user` 与 `delete_user` 只允许 platform_admin，或对该用户在**全部**组织中的角色逐一通过 `may_manage_member`（P2 设计回写 C1）。`delete_user` 先走现有 `disable_user` 级联再软删除。`bulk_*` 在一个事务内执行并返回逐项结果 `Vec<ItemResult>`，任一项失败整体回滚。
  - `ConflictKind::LastPlatformAdmin`：把最后一个 active 的 platform_admin 禁用、删除或降级时返回 `TenancyError::CascadeConflict`（Review Focus 10，409）。
  - `delete_tag`：同事务从 `api_keys.allowed_tags`、`default_tags` 与 `teams.allowed_tags`、`default_tags` 中移除该 tag 名并 bump 受影响组织 revision，审计 `details` 记录清理的 key 数与 team 数（P2 E-T19-7，否则 `default_tags` 含已删除 tag 的 key 的每个请求都会 400 `tag_not_allowed`）。
  - `EndUserAdmin::{list, get, create, update_policy, block, unblock, delete}`，删除同事务递减 `org_end_user_quota.used`（P2 E-T20-5），策略写入走现有 `set_limit_policy(LimitTarget::EndUser)`。

- [x] **Step 1: 写失败测试**：
  - `tenancy_admin::org_admin_cannot_modify_platform_or_multi_org_users`、`tenancy_admin::org_admin_can_modify_a_user_only_in_this_org`。
  - `tenancy_admin::last_platform_admin_cannot_be_removed_or_disabled`（禁用、软删、降级三路径各一次，均 `LastPlatformAdmin`，且有第二个管理员时放行）。
  - `tenancy_admin::bulk_create_is_one_transaction_with_per_item_results`、`tenancy_admin::bulk_over_cap_is_rejected_before_any_write`（`[admin.limits] bulk_max_items`，OD-7）。
  - `app::license::admin_create_over_limit_succeeds_and_enters_grace`、`app::license::bulk_create_users_over_max_users_succeeds_and_enters_grace`（设计 §8.17.9 与 L-1：管理 API 创建用户越过 `max_users` 时允许写入并进入 `over_limit` 宽限，不拒绝；依赖 P6）。
  - `tags::delete_cleans_key_and_team_references_in_one_transaction_and_bumps_revisions`、`tags::default_tags_of_deleted_tag_no_longer_break_admission`（删除后用该 key 发准入请求不再 400）。
  - `end_users_admin::delete_decrements_quota_and_block_is_noop_when_unchanged`、`end_users_admin::org_admin_manages_only_own_org_end_users`。
  - `tenancy_admin::service_account_role_cannot_exceed_creator`、`tenancy_admin::unblock_user_restores_access_and_is_noop_when_unchanged`、`tenancy_admin::unblock_of_an_owner_disabled_key_block_reason_follows_the_cascade_matrix`（`unblock_user` 只清除 `owner_disabled` 阻断原因，`admin` 原因保留）。
  - `tenancy_admin::members_view_is_scope_filtered`。
- [x] **Step 2: 红灯。** **Step 3: 实现**，`xtask sqlx-prepare`。**Step 4: 绿灯** `app::admin::tenancy_users::`、`app::admin::tags::`、`app::admin::end_users_admin::`。**Step 5: 提交** `feat(admin): user, tag, service account and end-user use cases with last-admin guard`。

---

### Task 9b: 限额模板与引用解析（§8.11.2 `limit-policy-templates`、D19，A.2-g34 的 `/budget/*`）

**Files:**
- Create: `crates/app/src/admin/limits.rs`、`crates/infra-postgres/src/admin/limit_templates.rs`、`crates/domain/src/ids.rs` 的 `LimitTemplateId`（Modify）
- Modify: `crates/ports/src/tenancy.rs`、`crates/infra-postgres/src/{auth.rs, snapshot.rs, end_users.rs, tenancy.rs}`（加载查询解析模板）
- Test: `tests/test_suite/suite/app/admin/limit_templates.rs`

**Interfaces:**
- Consumes: Task 1 的 `limit_policy_templates` 与三列 `limit_template_id`，`domain::limits::LimitPolicy`，`PrincipalRepo::by_hash`、`SnapshotHandle`。
- Produces:
  - `ports::tenancy::{LimitSource { Inline(LimitPolicy), Template(LimitTemplateId) }, TemplateRow { id, owner_org, name, policy, version }}`，`Tenancy::{create_limit_template, update_limit_template(expected_version), delete_limit_template, list_limit_templates, assign_limit_source(actor, target: LimitTarget, source: Option<LimitSource>, expected_version)}`。
  - 加载侧：`by_hash` 与快照对引用模板的实体返回模板的 `policy`，内联与引用互斥由 DB CHECK 与用例共同保证。
  - 模板修改同事务 bump 每个引用者所在组织的 revision，被引用的模板删除返回 `CascadeConflict`（`ConflictKind::TemplateReferenced`，409，带引用数）。
  - 作用域：`platform_admin` 管 `owner_org IS NULL` 的全局模板，`org_admin` 管本组织模板，全局模板可被任何组织的实体引用，组织模板只能被本组织实体引用。

- [x] **Step 1: 写失败测试**：
  - `limit_templates::edit_applies_to_every_referrer_after_revision`（team、key、end-user 各引用同一模板，改 `rpm` 后三者的 Principal 事实与 EndUser 策略都变，用 P2 的准入用例断言新限额生效）。
  - `limit_templates::referenced_template_cannot_be_deleted`、`limit_templates::template_edit_bumps_each_referring_orgs_revision`。
  - `limit_templates::inline_and_reference_are_exclusive_through_the_use_cases`、`limit_templates::org_template_cannot_be_referenced_from_another_org`。
  - `limit_templates::org_admin_manages_only_own_org_templates_and_global_by_platform_only`。
  - `limit_templates::stale_version_on_assign_conflicts`。
  - 回归：P2 的 `app::admission::` 与 `app::auth::` 既有用例通过。
- [x] **Step 2: 红灯。** **Step 3: 实现**，`xtask sqlx-prepare`。**Step 4: 绿灯** `app::admin::limit_templates::`，另跑 `app::auth::`、`app::admission::`（过滤前缀）。**Step 5: 提交** `feat(admin): limit policy templates resolved at load time`。

---

### Task 10: grants 与访问组的模型组成员（§8.11.2 `grants`、`access-groups`，P7 D5，§6.3）

**Files:**
- Create: `crates/app/src/admin/grants.rs`、`crates/infra-postgres/src/admin/grants.rs`
- Modify: P7 的访问组用例文件（路径以 Task 0 结论为准，补充 `model_group` 成员 kind）、`crates/ports/src/tenancy.rs`、`scripts/schema.sql`（仅当 P7 的 `access_groups` 没有 `limit_policy` 列时，单独 `chore(db)` 提交追加）
- Test: `tests/test_suite/suite/app/admin/grants.rs`

**Interfaces:**
- Consumes: 现有 `Tenancy::{grant, revoke_grant}`、`TenancyRepo::{load_grant, model_group_owner}`、P7 的 `access_groups` 与 `access_group_members`（成员列含 `model_group_id`）及 `grants` 的 MCP 资源端。
- Produces: `Tenancy::{list_grants(filter: GrantFilter { grantee_org, grantee_team, grantee_project, resource_kind }, page), get_grant}`；访问组的模型组成员增删与列表（`access-groups` 资源的 `members`），成员校验：全局访问组只能含全局模型组，组织私有访问组可含本组织私有模型组与已授权给该组织的全局模型组；访问组预算只读（2026-12-02 裁定）：访问组不持有限额，没有写路由，只经 `budget-balances?resource_kind=access_group` 读各 scope 上的访问组余额；上文"经 limit_policy 写入"不再适用。

- [x] **Step 1: 写失败测试**：
  - `grants_admin::org_admin_grants_global_model_group_to_own_team_but_not_to_other_orgs`、`grants_admin::org_admin_cannot_grant_a_group_owned_by_another_org`。
  - `grants_admin::duplicate_grant_is_conflict`、`grants_admin::revoke_grant_invalidates_principal_cache`。
  - `grants_admin::grant_resource_and_grantee_come_from_rows_not_the_request`（请求里夹带别组织的 team id → `Forbidden`）。
  - `access_groups_admin::member_rules_for_global_and_private_groups`、`access_groups_admin::mixed_kind_members_listed_with_p7_mcp_members`（依赖 P7）。
  - `access_groups_admin::budget_via_limit_policy_shows_in_balances`。
  - `grants_admin::list_is_scope_filtered_in_sql`。
- [x] **Step 2: 红灯。** **Step 3: 实现**。**Step 4: 绿灯** `app::admin::grants::`、`app::admin::access_groups_admin::`。**Step 5: 提交** `feat(admin): grant listing and model group access group members`。

---

### Task 11: HTTP 租户 A：organizations、teams、projects、成员（§8.11.2，A.2-g27 的 org、team、project 行），依赖 P6 Task 29 落地

**Files:**
- Create: `crates/api-http/src/admin/{organizations.rs, teams.rs, projects.rs}`
- Modify: `crates/api-http/src/admin/registry.rs`
- Test: `tests/test_suite/suite/http_admin/tenancy.rs`、`fixtures/admin/{samples/tenancy_a.toml, parity/g27-orgs-teams-projects.toml}`

**Interfaces:**
- Consumes: Task 4 的 `RouteTable`、`etag`、`paging`，Task 5 的幂等，Task 6 的限流，Task 8、9b 的用例，P6 的 `AdminCaller`、`Page`。
- Produces（前缀 `/admin/v1`，`RouteTable` 注册，全部带 `#[utoipa::path]`）:
  - `GET/POST /organizations`、`GET/PATCH/DELETE /organizations/{id}`、`GET/POST /organizations/{id}/members`、`PATCH/DELETE /organizations/{id}/members/{membership_id}`、`PUT /organizations/{id}/limit-policy`。
  - `GET/POST /teams`（`?state=deleted`、`?joinable=true`、`?org_id=`、`?q=`）、`GET/PATCH/DELETE /teams/{id}`（`?cascade=revoke`）、`POST /teams/{id}/block|unblock`、`POST /teams/{id}/join`、`GET/POST /teams/{id}/members`、`POST /teams/{id}/members/bulk`、`PATCH/DELETE /teams/{id}/members/{membership_id}`、`GET /teams/{id}/member-permissions`（只读，OD-19）、`PUT /teams/{id}/limit-policy`、`POST /teams/{id}/members/{user_id}/budget-adjustments` 由 Task 13b 提供。
  - `GET/POST /projects`、`GET/PATCH/DELETE /projects/{id}`、`PUT /projects/{id}/limit-policy`。
  - 响应带 `ETag`（D4），`DELETE` 级联冲突为 409 `cascade_conflict` 带 `details.blocking`。

- [x] **Step 1: 写失败测试**（`ServerProcess` 或进程内，真实 PG 与 Redis）：
  - `tenancy::platform_creates_orgs_and_org_admin_crud_own_org_only`、`tenancy::team_admin_manages_members_not_org_settings`、`tenancy::member_and_viewer_are_read_only`。
  - `tenancy::projects_write_is_gated_by_projects_feature`（创建 403 `license_required` 带 `feature_id`，删除成功，依赖 P6）。
  - `tenancy::deleted_teams_view_and_cascade_delete_conflict_lists_key_count`。
  - `tenancy::team_join_requires_joinable_flag_and_same_org`（OD-18：加入者只得 `member`，跨组织用户 403）。
  - `tenancy::member_permissions_is_read_only_static_set`（PUT 为 405，OD-19）。
  - `tenancy::limit_policy_put_uses_limit_version_and_rejects_stale`。
  - `tenancy::cross_org_ids_are_uniformly_hidden`、`tenancy::existence_oracle_table`（对本任务全部资源）。
  - `tenancy::tampered_cursor_cannot_widen_listing`。
  - `tenancy::legacy_org_team_project_route_parity`（A.2-g27 的 `/organization/*`、`/v2/organization/{id}`、`/team/*`、`/v2/team/list`、`/project/*`、`/management/v1/teams/*` 行，逐行写 fixture，`/team/permissions_*` 与 `/team/metadata_schema` 等无对等项记"不适用"并附理由）。
- [x] **Step 2: 红灯。** **Step 3: 实现。** **Step 4: 绿灯** `http_admin::tenancy::`、`xtask openapi --check`。**Step 5: 提交** `feat(api): organization, team and project admin resources`。

---

### Task 12: HTTP 租户 B：users、memberships、service-accounts、end-users、tags、tenant-defaults、limit-policy-templates、access-groups、grants、meta/roles（§8.11.2，A.2-g27 其余行与 g34、g28 的访问组行），依赖 P6 Task 29 落地

**拆分（修订）。** 12a 用户系（users、memberships、service-accounts、end-users、tags，`http_admin::users::`），12b 对象系（tenant-defaults、limit-policy-templates、access-groups、grants、meta/roles，`http_admin::tenant_objects::`，依赖 Task 33），各自一个提交，路由文件按上述归属划分。

**Files:**
- Create: `crates/api-http/src/admin/{users.rs, memberships.rs, service_accounts.rs, end_users.rs, tags.rs, tenant_defaults.rs, limit_templates.rs, access_groups.rs, grants.rs, meta.rs}`
- Modify: `crates/api-http/src/admin/registry.rs`
- Test: `tests/test_suite/suite/http_admin/{users.rs, tenant_objects.rs}`、`fixtures/admin/{samples/tenancy_b.toml, parity/g27-users-endusers.toml, parity/g28-access-groups.toml, parity/g34-budgets-tags.toml}`

**Interfaces:**
- Consumes: Task 9、9b、10 的用例，Task 33 的 `settings`（tenant-defaults）。
- Produces（`/admin/v1`）:
  - `GET/POST /users`（`?q=`、`?role=`、`?org_id=`）、`GET/PATCH/DELETE /users/{id}`、`POST /users/bulk-create`、`POST /users/bulk-update`、`POST /users/{id}/block|unblock`。
  - `GET /memberships`。`GET/POST /service-accounts`、`GET/PATCH/DELETE /service-accounts/{id}`。
  - `GET/POST /end-users`、`GET/PATCH/DELETE /end-users/{id}`、`POST /end-users/{id}/block|unblock`（旧 `/customer/*` 与 `/end_user/*` 同一资源）。
  - `GET/POST /tags`、`GET/PATCH/DELETE /tags/{id}`。
  - `GET/PUT /tenant-defaults/team`、`GET/PUT /tenant-defaults/user`（`settings` 的 `tenant-defaults.team|user` namespace，D18，创建新 team 或 user 时作为默认 LimitPolicy、默认角色与默认模型）。**D27**：`tenant-defaults.user` 的 `platform_role` 只能是 `platform_viewer` 或不设（`billing_admin` 与管理员角色 422），用户默认值只有平台一行，组织覆盖只存在于 team 默认值；默认值不得宽于组织自己的限额与模型白名单（拒绝，不截断）。
  - `GET/POST /limit-policy-templates`、`GET/PATCH/DELETE /limit-policy-templates/{id}`。
  - `GET/POST /access-groups`、`GET/PATCH/DELETE /access-groups/{id}`、`PUT /access-groups/{id}/members`、`GET/POST /grants`、`DELETE /grants/{id}`。
  - `GET /meta/roles`（角色清单与各自权限名，来自 `domain::permissions`）。

- [x] **Step 1: 写失败测试**：
  - `users::bulk_above_cap_is_413`、`users::bulk_create_is_atomic_with_per_item_results`、`users::org_admin_cannot_write_platform_or_multi_org_users`、`users::last_platform_admin_cannot_be_removed_or_disabled`。
  - `app::license::bulk_create_users_over_max_users_succeeds_and_enters_grace`（设计 §8.17.9 与 L-1：越线允许并进入 `over_limit`，不拒绝；依赖 P6）。
  - `tenant_objects::tag_delete_cleans_references`、`tenant_objects::end_user_delete_decrements_quota`、`tenant_objects::end_user_alias_customer_routes_answer`。
  - `tenant_objects::tenant_defaults_apply_to_a_new_team_and_a_new_user`（默认 LimitPolicy、角色、模型）、`tenant_objects::tenant_defaults_org_override_is_org_admin_only`。
  - `tenant_objects::limit_template_edit_propagates_and_referenced_delete_is_409`。
  - `tenant_objects::grants_only_within_own_org_for_org_admin`。
  - `tenant_objects::meta_roles_lists_every_role_with_permission_names`。
  - `tenant_objects::existence_oracle_table`。
  - `tenant_objects::legacy_user_enduser_customer_budget_tag_route_parity`（g27 的 `/user/*`、`/customer/*`、`/end_user/*`、`/management/v1/users/*`，g34 的 `/budget/*`、`/tag/*`、`/management/v1/budgets`，g28 的 `/v1/access_group*`、`/access_group/*`、`/v1/unified_access_group*`）。
- [x] **Step 2: 红灯。** **Step 3: 实现。** **Step 4: 绿灯** `http_admin::users::`、`http_admin::tenant_objects::`。**Step 5: 提交** 两个，`feat(api): user, service account and end-user admin resources` 与 `feat(api): tag, tenant default, limit template, access group and grant resources`。

---

### Task 13: Key 用例补全：列表、编辑、批量更新与范围封顶（§8.11.3，D8，Review Focus 2，P2 E-T21-4）

**Files:**
- Modify: `crates/app/src/admin/keys.rs`、`crates/ports/src/keys.rs`、`crates/infra-postgres/src/keys.rs`
- Test: `tests/test_suite/suite/app/admin/keys_admin.rs`

**Interfaces:**
- Consumes: 现有 `Keys::{create, rotate, claim, revoke, block, unblock}`、`KeyRepo`、Task 3 的 `grantable_capabilities`、P6 的 `Gate::check_write`（`KeyDurationPolicy`、`EnforcedParams` 等受控字段，具体 `GatedConfig` 形态以 P6 `crates/domain/src/license/feature.rs` 为准）。
- Produces:
  - `Keys::{list(actor, filter: KeyFilter { q, state, owner, project, team, org }, page) -> Page<KeyView>, get(actor, id) -> KeyView, update(actor, id, expected_version, patch: KeyPatch) -> Result<u64, KeyError>, bulk_update(actor, ids: Vec<ApiKeyId>, patch: KeyPatch) -> Vec<ItemResult>}`。
  - `KeyView` 只含 `id, name, key_prefix, state, owner, scopes, allowed_models, allowed_tags, default_tags, end_user_sources, priority_class, expires_at, rotation_interval, limit_template_id, version, 时间戳`（D28：无 `capabilities`），**没有 `key_hash`、没有 secret**，类型上不存在这两个字段。
  - `KeyPatch { name, allowed_models, allowed_tags, default_tags, end_user_sources, priority_class, scopes, expires_at, rotation_interval, allowed_cidrs, allowed_routes, allowed_passthrough_routes, denied_passthrough_routes, policies, allowed_prompts, allowed_plugins, allowed_search_tools, allowed_harnesses }`（后五项即 api-keys 页的"object 权限"，P9 Task 1 的列，依赖 P9，经 `Gate::check_write`），每次编辑同事务 bump 组织 revision（P2 E-T21-4），`limit_policy` 仍只经 `set_limit_policy`。
  - `app::admin::keys::check_mint_ceiling(caller: &Caller, req: &KeyRequest or &KeyPatch) -> Result<(), KeyError>`：`Caller::Key` 与 `Caller::External` 的请求 scope 必须是自身 scope 的子集，请求的团队与项目必须在调用方所属范围内，请求的 `allowed_models` 不得放宽调用方 key 自身的模型限制，`limit_policy` 与 `capabilities` 不得超过自身，`allowed_cidrs`、`allowed_routes`、`allowed_passthrough_routes` 只能取与调用方自身对应集合的交集（调用方为 `None` 即不受限时才可任意，按 P6 E-T25-1），`expires_at` 不得晚于调用方自身的到期时间，`rotation_interval` 不得长于调用方自身的轮换间隔（调用方没有则不限），object 权限五个字段同样只能取交集。`Keys::create` 与 `update` 调用它。

- [x] **Step 1: 写失败测试**：
  - `keys_admin::key_cannot_mint_key_with_scopes_it_lacks`、`keys_admin::key_cannot_mint_outside_its_team`、`keys_admin::minted_limits_and_models_are_within_the_callers`、`keys_admin::minted_cidrs_routes_passthrough_routes_expiry_and_rotation_never_exceed_the_callers`、`keys_admin::object_permission_fields_are_intersected_and_bump_revision`（依赖 P9）、`keys_admin::key_cannot_raise_its_own_scopes_by_update`。
  - `keys_admin::update_bumps_org_revision_and_principal_cache_refreshes`（编辑 `allowed_tags` 后同组织缓存失效，P2 E-T21-4）。
  - `keys_admin::member_edits_only_own_keys`、`keys_admin::project_admin_edits_only_project_keys`。
  - `keys_admin::list_filters_q_state_owner_project_in_sql`、`keys_admin::list_never_returns_hash_or_secret`（`KeyView` 序列化字段名全集断言）、`keys_admin::state_deleted_view_is_scope_filtered`。
  - `keys_admin::bulk_update_is_all_or_nothing_and_capped`。
  - ~~`keys_admin::capabilities_ceiling`~~（OD-17 不采纳，D28：key 没有 `capabilities` 列，`KeyPatch` 无该字段）。
  - `keys_admin::version_conflict_on_update`。
  - `keys_admin::gated_fields_narrow_only_without_license`（依赖 P6）。
  - 回归：`app::keys::` 既有用例通过。
- [x] **Step 2: 红灯。** **Step 3: 实现**，`xtask sqlx-prepare`。**Step 4: 绿灯** `app::admin::keys_admin::`、`app::keys::`。**Step 5: 提交** `feat(admin): key listing, editing and mint ceiling`。

---

### Task 13b: Key HTTP、budget-balances、budget-adjustments 与 `me/playground-keys`（§8.11.3、§8.25.1，A.2-g26），依赖 P6 Task 29 落地

**Files:**
- Create: `crates/api-http/src/admin/{keys.rs, budgets.rs}`、`crates/app/src/admin/me.rs`（playground key 用例）
- Modify: `crates/api-http/src/admin/{me.rs, registry.rs}`、`crates/ports/src/keys.rs`（`NewKey.origin` 增 `Playground`）、`crates/infra-postgres/src/keys.rs`
- Test: `tests/test_suite/suite/http_admin/{keys.rs, budgets.rs, playground.rs}`、`fixtures/admin/{samples/keys.toml, parity/g26-keys.toml}`

**Interfaces:**
- Consumes: Task 13 的 `Keys`，`ports::billing::BillingRepo::adjust_budget`，P2 的 `budget_accounts` 读取，Task 5 的幂等。
- Produces:
  - `POST /keys`（**必须**带 `Idempotency-Key`，201 响应体含一次性明文 `secret`）、`GET /keys`（`?q=`、`?state=deleted`、`?owner=me`、`?project_id=`）、`GET/PATCH /keys/{id}`、`POST /keys/{id}/revoke|rotate|claim|block|unblock`（`rotate`、`claim` 必须带幂等键，重放为 409 `secret_already_issued` 带当前授权下可见的 key id）、`POST /keys/bulk-update`。
  - `GET /budget-balances`（`?scope_type=&scope_id=&scope=me&resource_kind=`，当前周期各作用域的 settled、reserved、adjustments、hard 与 soft limit，member 只能看自己的作用域）、`GET/POST /budget-adjustments`（`billing:adjust`，P、B、O 本组织，必须带幂等键，理由 1 至 1000 字符，金额大于 0，对应旧 `reset_spend`、`reset_budget`）。
  - `POST /me/playground-keys`（body `{team_id}`）：属于当前用户在所选 team 下的 key，scope 只有 `inference` 与 `mcp`，有效期 1 小时，同一用户同一 team 再次申请时先吊销上一把，受全部预算与限流约束，写审计，响应 `Cache-Control: no-store`，`origin = playground`（Task 1 DDL）。

- [x] **Step 1: 写失败测试**：
  - `keys::create_requires_idempotency_key_and_returns_the_secret_exactly_once`、`keys::replay_is_409_secret_already_issued_with_key_id`、`keys::secret_only_in_the_one_creating_response`（遍历 `GET /keys`、`GET /keys/{id}`、审计 `details`、服务端日志，均不含该明文）。
  - `keys::member_cannot_list_or_get_others_keys`（IDOR）、`keys::rotate_claim_revoke_block_unblock_flow`、`keys::service_account_key_creation_binds_role_not_above_creator`。
  - `keys::existence_oracle_table`。
  - `budgets::adjustment_credits_available_without_touching_the_ledger`（`spend_events` 与 `spend_rollups` 行数与内容不变）、`budgets::balances_member_sees_only_own_scopes`、`budgets::adjustment_requires_idempotency_key_reason_and_positive_amount`、`budgets::org_admin_adjusts_only_own_org_accounts`、`budgets::billing_admin_may_adjust_but_not_edit_tenants`。
  - `playground::ttl_one_hour_scopes_inference_and_mcp_one_valid_per_user_and_team`、`playground::foreign_team_is_forbidden`、`playground::response_is_no_store_and_secret_is_not_in_audit`、`playground::key_obeys_budgets_and_rate_limits`（超预算 402）。
  - `keys::legacy_key_route_parity`（A.2-g26 的 16 行：`/key/generate`、`/key/update`、`/key/delete`、`/key/block`、`/key/unblock`、`/key/bulk_update`、`/team/key/bulk_update`、`/key/regenerate`、`/key/{key}/regenerate`、`/key/{key}/reset_spend`、`/key/info`、`/v2/key/info`、`/key/list`、`/key/aliases`、`/key/health`、`/key/service-account/generate`）。
- [x] **Step 2: 红灯。** **Step 3: 实现。** **Step 4: 绿灯** `http_admin::keys::`、`http_admin::budgets::`、`http_admin::playground::`。**Step 5: 提交** 两个，`feat(api): key admin resources and budget balances and adjustments` 与 `feat(api): playground keys`。

---

### Task 14: `me` 扩展与 `me/provider-connections`（§8.25.1、A.3.11 个人 provider 连接），依赖 P6 Task 29、P5 Task 16 落地

**Files:**
- Create: `crates/app/src/admin/provider_connections.rs`、`crates/infra-postgres/src/admin/provider_connections.rs`
- Modify: `crates/api-http/src/admin/me.rs`、`crates/app/src/admin/me.rs`
- Test: `tests/test_suite/suite/http_admin/me.rs`、`suite/app/admin/provider_connections.rs`、`fixtures/admin/parity/g28-me.toml`

**Interfaces:**
- Consumes: Task 3 的 `permissions_of`，P6 的 `LicenseHandle` 授权评估与 `/admin/v1/license/entitlements` 用例，P5 的 `DeviceFlow::{start, poll}`、`PollOutcome`，`app::secrets::TeamSealer`，`user_provider_connections`（Task 1），P7 的 MCP 可见集合用例（名字以 Task 0 结论为准）。
- Produces:
  - `GET /me` 在 P6 基础上增加 `permissions: [string]`（`permissions_of`）、`features: {feature_id: bool}`（已授权的 FeatureId 集合）、`orgs`、`teams`、`roles`。
  - `GET /me/mcp-servers`（当前用户可见的 MCP server 与其按用户凭证状态，不含任何凭证）。
  - `GET /me/provider-connections`（元素 `{credential_name, provider, connected, github_login, connected_at}`）、`POST /me/provider-connections/{credential_name}/start`（返回 `{user_code, verification_uri, expires_in, interval, flow_handle}`，`flow_handle` 是绑定 `(user, credential, host, expires_at)` 的 AEAD 令牌）、`POST …/poll`（状态集 `pending|slow_down|expired|denied|no_copilot_seat|connected`）、`DELETE …`（先作废缓存再删行，失败 503，幂等）。个人令牌用 team DEK 加密（`TeamSealer`），只在 `user_provider_connections.ciphertext`。

- [x] **Step 1: 写失败测试**：
  - **授权（D26）**：`me/provider-connections` 对任何 console session 的自己的对象开放，与角色无关（`self_service_allows`，key、外部调用方与 master key 一律不可），因此无任何角色的用户的 `/me` 也列出 `provider_connections:read|write`；测试 `domain::authz_matrix::provider_connections_are_every_console_sessions_own_and_nobody_elses`、`http_identity::admin_ops::provider_connection_routes_list_start_poll_delete_and_never_show_the_token`。
  - `me_http::permissions_equal_permissions_of_for_every_role`（每个角色的主体调用 `/me`，与 domain 函数逐项一致）、`me_http::features_reflect_the_license_evaluation`、`me_http::me_never_includes_other_users_or_secrets`。
  - `me_http::mcp_servers_list_contains_no_credential_material`（依赖 P7）。
  - `provider_connections::start_poll_connected_flow_against_a_local_fake_device_endpoint`（本机假设备授权服务，只验证本仓请求，真实 GitHub 为 live 用例 `live::provider_connections::github_device_flow`）、`provider_connections::flow_handle_is_bound_to_user_credential_and_host_and_expires`、`provider_connections::poll_states_cover_the_documented_set`。
  - `provider_connections::delete_invalidates_cache_then_row_and_is_idempotent`、`provider_connections::token_never_returned_or_logged`、`provider_connections::only_credentials_marked_per_user_oauth_can_be_connected`、`provider_connections::other_users_connections_are_hidden`。
  - `me_http::legacy_user_connection_route_parity`（`/credentials/user_connections`、`…/user_connection/{start,poll}`、`DELETE …/user_connection`）。
- [x] **Step 2: 红灯。** **Step 3: 实现。** **Step 4: 绿灯** `http_admin::me::`、`app::admin::provider_connections::`。**Step 5: 提交** `feat(api): me permissions, features and personal provider connections`。

---

### Task 15: 已登录账户接受邀请与邀请重投（P6 E-T27-3 登记项，OD-5，设计 §8.11.1 `invitations`），依赖 P6 Task 27、29、P8 Task 63 落地

**Files:**
- Create: `crates/app/src/admin/invitations_accept.rs`
- Modify: P6 的 `crates/app/src/identity/onboarding.rs`（加 `accept_existing`、`resend`）、`crates/ports/src/identity.rs`（`InvitationRepo::accept_existing`、`rotate_token`）、`crates/infra-postgres/src/invitations.rs`、`crates/api-http/src/admin/{me.rs, invitations.rs}`
- Test: `tests/test_suite/suite/app/admin/invitation_accept.rs`、`suite/http_admin/invitations_accept.rs`

**Interfaces:**
- Consumes: P6 的 `Onboarding`（AEAD 链接 token、`InvitationDelivery::deliver(&self, email: &str, link: SecretValue)`）、`InvitationRepo`、`user_identities`、`domain::authz::role_ceiling_allows`，P6 E-T27-2 至 E-T27-4 的裁定（邀请不预建用户、响应对所有邮箱同形、链接永不返回给邀请者）。
- Produces:
  - `POST /me/invitations/accept`（body `{invitation_link}`，需会话用户）：成功条件为邀请待处理且未过期，org 与 team 仍存活，当前会话的 `sso_verified_email`（当次 SSO 登录时由受信 provider 断言 `email_verified = true` 而写入，本地密码会话为空）等于邀请邮箱规范化值（OD-5，P6 的 `SessionRecord` 与登录编排由本任务加字段）；结果只增加成员关系并把邀请标记为已接受，**不建用户、不改密码、不动其他成员关系**，接受时按邀请者当时角色重新校验角色上限，同事务 bump 组织 revision 并写审计。对不存在、过期、已用、属于他人的 token 返回同一个 404 `invalid_token`。已是成员返回 409 `already_member`。
  - `POST /invitations/{id}/resend`：为该邀请轮换 `token_sha256`（旧链接立即失效）并经 `InvitationDelivery` 重新投递，限流类 `Expensive`，投递失败整体回滚并返回 503 `delivery_failed`（fail closed，与 E-T27-3 一致），响应只含 `{id, expires_at}`，**不含链接**。

- [x] **Step 1: 写失败测试**：
  - `invitation_accept::existing_verified_account_gains_membership_only`（密码哈希、其他成员关系、`session_epoch` 都不变）。
  - `invitation_accept::local_password_session_is_refused_and_sso_without_verified_email_is_refused`、`invitation_accept::session_records_the_verified_email_only_from_a_trusted_provider`、`invitation_accept::email_mismatch_is_invalid_token`、`invitation_accept::response_is_uniform_for_missing_expired_used_and_foreign_tokens`。
  - `invitation_accept::role_above_inviter_ceiling_at_accept_time_is_refused`。
  - `invitation_accept::single_use_under_concurrency`（8 个并发，恰 1 次成功）。
  - `invitation_accept::sso_enforced_org_still_requires_an_sso_identity`。
  - `invitation_accept::already_member_is_conflict`。
  - `invitation_resend::old_link_stops_working_and_new_link_is_only_delivered`（假 `InvitationDelivery` 记录收件人与链接，响应体、审计、日志不含链接）。
  - `invitation_resend::delivery_failure_rolls_back_the_token_rotation`。
  - `invitation_resend::team_admin_resends_only_own_team_invitations`。
- [x] **Step 2: 红灯。** **Step 3: 实现。** **Step 4: 绿灯** `app::admin::invitation_accept::`、`http_admin::invitations_accept::`。**Step 5: 提交** `feat(identity): existing account accepts invitation and invitation resend`。

---

## Part B：模型、路由、计价、健康与系统（§8.11.4、§8.11.8、§8.23.18）

### Task 16: 模型用例：model-groups、deployments、credentials（§8.11.4、§6.3、§8.13，P2 E-T20-2、P3 E-T9-1、P5 Task 11）

**Files:**
- Create: `crates/app/src/admin/{models.rs, credentials.rs}`、`crates/ports/src/admin.rs`（`DeploymentProbe`）、`crates/infra-postgres/src/admin/models.rs`
- Modify: `crates/app/src/admin/cascade.rs`（沿用 `delete_model_group`、`delete_credential`）、`crates/app/src/admin/mod.rs`、`crates/ports/src/lib.rs`
- Test: `tests/test_suite/suite/app/admin/{models_admin.rs, credentials_admin.rs}`

**Interfaces:**
- Consumes: 现有 `CredentialService::{create, update_payload, open}`（本任务在其外加授权与审计）、`Tenancy::{delete_model_group, delete_credential}`、`domain::router::{RoutingPolicy, CachePolicy, WildcardPolicy, DeploymentParams, Endpoint}`、`infra_http::UrlPolicy`、P5 Task 11 的 `domain::router::policy::check_extra_endpoints(params, priced)`、P5 Task 13 的 `AliasTable`、P6 的 `Gate::check_write(FeatureId::PriorityReservation, …)`（model group `admission`，P6 D25）、Task 8 的 `TargetLoader`。
- Produces:
  - `ModelsAdmin::{create_group, update_group(expected_version, GroupPatch { name, aliases, visibility, admission, kind, wildcard }), delete_group, get_group, list_groups, create_deployment, update_deployment, delete_deployment, enable, disable, test_connection(actor, target: DeploymentRef | DeploymentDraft) -> ProbeSummary}`。写入校验：`endpoint` 经 `domain::Endpoint` 解析，`K8sService` 只允许 platform_admin 用于全局 deployment；组织私有 deployment 的 `Endpoint::Url` 在规范化后拒绝回环、私网、链路本地、CGNAT 与元数据字面量（P3 E-T9-1 ⑦），`test_connection` 与运行时一样经 `UrlPolicy::public_only`；`ptu_count > 0`、`tpm > 0`、`rpm > 0`，违反 DDL CHECK 时映射为 `Validation`（P2 转来项）；`params` 经 `DeploymentParams` 并调用 `check_extra_endpoints`；`embeddings_max_batch` 不大于适配器上限；凭证绑定要求 deployment 的 provider 与 origin 落在凭证的 `allowed_provider` 与 `allowed_origins` 内；`admission` 的创建与扩大经 `Gate::check_write`，收窄与删除放行。写入同事务 bump 作用域 revision（全局资源 bump `global`），审计 `model_group.create`、`deployment.create` 等（D9，P8 映射）。
  - `CredentialsAdmin::{create, update_payload(expected_version), rename, delete, list, get, usage(id) -> Vec<DeploymentRef>}`：`list` 与 `get` 只返回元数据（`id, name, kind, owner_org, allowed_provider, allowed_origins, version, 时间戳`，类型上没有载荷字段），授权为 platform_admin 管全局凭证、org_admin 管本组织私有凭证，`StaleKek` 映射为 503 `kek_rotating`（可重试）。
  - `ports::admin::DeploymentProbe::probe(&self, d: &DeploymentRow, draft_credential: Option<&SecretValue>) -> BoxFuture<'_, Result<ProbeSummary, ProbeError>>`，生产实现在 Task 46 装配到 P3 的主动探活（名字以 Task 0 结论为准）。

- [x] **Step 1: 写失败测试**（真实 PG，`TestDb::fresh`，上游用 `fake_ollama` 或 `HttpFixture`）：
  - `models_admin::org_admin_manages_private_groups_not_global_and_global_by_platform_only`。
  - `models_admin::k8s_service_endpoint_is_platform_only_and_global_only`。
  - `models_admin::org_deployment_to_private_address_is_refused_at_write`、`models_admin::org_test_connection_to_private_address_is_refused`、`models_admin::org_test_connection_does_not_follow_redirect_to_metadata`。
  - `models_admin::ptu_and_tpm_must_be_positive_and_schema_check_maps_to_validation`。
  - `models_admin::extra_endpoint_without_price_is_validation_error`（依赖 P5）。
  - `models_admin::credential_origin_binding_rejects_foreign_origin`。
  - `models_admin::admission_write_is_gated_narrowing_allowed`（依赖 P6）。
  - `models_admin::write_bumps_scope_revision_and_snapshot_follows`、`models_admin::delete_global_group_referenced_by_fallback_is_refused`（与 Task 18 的图联动，P3 转来）。
  - `models_admin::alias_collision_with_another_group_is_conflict`（`AliasTable` 与组名冲突，依赖 P5）。
  - `credentials_admin::credential_payload_is_never_returned`（`list`、`get`、审计、日志）、`credentials_admin::org_admin_cannot_read_or_use_global_credentials`、`credentials_admin::stale_kek_is_503_kek_rotating`、`credentials_admin::usage_lists_referencing_deployments_in_scope_only`、`credentials_admin::delete_in_use_is_cascade_conflict`。
- [x] **Step 2: 红灯。** **Step 3: 实现**，`xtask sqlx-prepare`。**Step 4: 绿灯** `app::admin::models_admin::`、`app::admin::credentials_admin::`。**Step 5: 提交** 两个，`feat(admin): model group and deployment use cases with write-time validation` 与 `feat(admin): credential use cases with authorization and audit`。

---

### Task 17: HTTP 模型资源（§8.11.4，A.2-g28 模型与凭证行），依赖 P6 Task 29 落地

**Files:**
- Create: `crates/api-http/src/admin/{models.rs, deployments.rs, credentials.rs}`
- Modify: `crates/api-http/src/admin/{meta.rs, registry.rs}`
- Test: `tests/test_suite/suite/http_admin/models.rs`、`fixtures/admin/{samples/models.toml, parity/g28-models.toml}`

**Interfaces:**
- Consumes: Task 16 的用例，Task 18 的路由策略，P5 的 provider 注册表与别名表（`meta/providers`）。
- Produces（`/admin/v1`）:
  - `GET/POST /model-groups`、`GET/PATCH/DELETE /model-groups/{id}`、`PUT /model-groups/{id}/visibility`、`PUT /model-groups/{id}/aliases`。
  - `GET/POST /deployments`、`GET/PATCH/DELETE /deployments/{id}`、`POST /deployments/{id}/enable|disable|test-connection`、`POST /deployments:test-connection`（未保存的定义）。
  - `GET/POST /credentials`、`GET/PATCH/DELETE /credentials/{id}`（PATCH 的载荷字段只写不读）、`GET /credentials/{id}/usage`。
  - `GET /meta/providers`（provider 列表与表单字段，含别名）、`GET /meta/routing-fields`（Task 18）。
  - 旧 `/v2/model/info`、`[/v1]/model/info`、`/model/settings` 的能力由 `GET /model-groups`（含价格与能力）完成。

- [x] **Step 1: 写失败测试**：
  - `models::org_admin_manages_private_groups_and_credentials_only`、`models::platform_viewer_reads_but_cannot_write`、`models::member_gets_403_on_every_write`。
  - `models::credential_get_and_list_never_return_payload_fields`（响应字段名全集断言）。
  - `models::deployment_test_connection_uses_url_policy_for_org_callers`。
  - `models::credential_patch_payload_is_write_only_and_returns_new_version_only`。
  - `models::meta_providers_lists_aliases_without_a_second_adapter_entry`。
  - `models::existence_oracle_table`。
  - `models::legacy_model_and_credential_route_parity`（g28 的 `/model/*`、`/v2/model/info`、`/model_group/*`、`/model_hub/update_useful_links`、`/credentials*`、`/credentials/migrate-encryption*` 的处置：`migrate-encryption` 记"不适用（KEK 轮换由 `system/kek` 取代）"，`/credentials/{name}/jwks` 随 P6 身份资源）。
- [x] **Step 2: 红灯。** **Step 3: 实现。** **Step 4: 绿灯** `http_admin::models::`。**Step 5: 提交** `feat(api): model group, deployment and credential admin resources`。

---

### Task 18: 路由策略与 Fallback 管理（§8.23.18、§8.11.4，A.2-g32），依赖 P6 Task 29 落地

**Files:**
- Create: `crates/domain/src/admin/fallback_graph.rs`、`crates/app/src/admin/routing.rs`、`crates/api-http/src/admin/routing.rs`、`crates/infra-postgres/src/admin/routing.rs`
- Modify: `crates/api-http/src/admin/{meta.rs, registry.rs}`
- Test: `tests/test_suite/suite/domain/fallback_graph.rs`、`suite/app/admin/routing_admin.rs`、`suite/http_admin/routing.rs`、`fixtures/admin/parity/g32-routing.toml`

**Interfaces:**
- Consumes: `domain::router::RoutingPolicy`（含 `fallbacks` 的三条链，按 `model_group_id` 引用）、Task 16 的 `ModelsAdmin`、Task 33 的 `settings`（`routing-defaults`）。
- Produces:
  - `domain::admin::fallback_graph::{check(graph: &FallbackGraph, group: ModelGroupId, owner: Option<OrgId>, new: &Chains, owners: &dyn Fn(ModelGroupId) -> Option<GroupOwner>, authorized_to: &dyn Fn(ModelGroupId, OrgId) -> bool) -> Result<(), FallbackError>}`，`FallbackError { SelfReference, Cycle(Vec<ModelGroupId>), TargetNotAvailable(ModelGroupId) }`，规则取自 §8.23.18：不能自引用、不能成环（检查整张图，三类链合并）、全局组只能指向全局组、组织私有组可指向本组织私有组或已授权给本组织的全局组。
  - `PUT /model-groups/{id}/fallbacks`（body `{general: [group_id], context_window: […], content_policy: […]}`，接受模型组名字时按调用者所在组织的 §6.3 规则解析为 id，每条链长度上限 5 与 P3 请求级 fallback 一致）、`GET /model-groups/{id}/fallbacks`、`GET/PUT /model-groups/{id}/routing-policy`、`GET/PUT /model-groups/{id}/cache-policy`（经 domain 类型校验，错误为 `Validation` 带路径）。
  - `GET/PUT /routing-defaults`（`settings` namespace `routing-defaults`，platform_admin，写入 bump global revision）、`GET /meta/routing-fields`（路由设置字段 schema，来自 domain 类型）。
  - 授权：全局组 platform_admin，私有组 org_admin，写入 bump 作用域 revision 并即时进入快照。设计 §8.23.18 末句"seed 管理的组返回 409"在 P1 D27 之后没有对象（seed 只一次性导入，导入的行是普通行），记"不适用"并在 OD-20 请设计方确认。

- [x] **Step 1: 写失败测试**：
  - `fallback_graph::self_reference_cycle_and_ownership_rules`（表驱动：自指、两节点环、三节点环跨三类链、全局指私有、私有指别组织私有、私有指未授权全局、私有指已授权全局）、`fallback_graph::long_acyclic_chain_is_accepted`。
  - `routing_admin::put_fallbacks_takes_effect_in_the_snapshot_after_revision`（用 P3 路由在真实请求中换到 fallback）。
  - `routing_admin::names_resolve_by_the_callers_org_rules`、`routing_admin::unknown_or_unauthorized_target_is_validation_error`。
  - `routing_admin::global_group_needs_platform_admin_and_private_group_needs_org_admin`。
  - `routing_admin::invalid_routing_policy_json_is_422_with_field_path`、`routing_admin::routing_defaults_write_bumps_global_revision`。
  - `routing_admin::one_bad_group_never_breaks_the_whole_snapshot`（写入端先验证，坏文档写不进去；P3 E-T9-1 的运行时隔离不回归）。
  - `routing_http::existence_oracle_table`。
  - `routing_http::legacy_fallback_and_router_route_parity`（`/fallback`、`/fallback/{model}`、`/router/fields`、`/router/settings`，`fallback_type` 三值映射到三条链）。
- [x] **Step 2: 红灯。** **Step 3: 实现。** **Step 4: 绿灯** `domain::fallback_graph::`、`app::admin::routing_admin::`、`http_admin::routing::`。**Step 5: 提交** 两个，`feat(domain): fallback graph validation` 与 `feat(api): routing policy, fallback and routing defaults resources`。

---

### Task 19: 计价、成本调整与价格目录版本（§8.11.4、§8.8、A.2-g29、g35），依赖 P6 Task 29 落地

**Files:**
- Create: `crates/app/src/admin/{pricing.rs, catalog.rs}`、`crates/api-http/src/admin/{pricing.rs, catalog.rs}`、`crates/infra-postgres/src/admin/pricing.rs`
- Modify: `crates/api-http/src/admin/registry.rs`
- Test: `tests/test_suite/suite/app/admin/{pricing_admin.rs, catalog_admin.rs}`、`suite/http_admin/{pricing.rs, catalog.rs}`、`fixtures/admin/parity/{g29-catalog.toml, g35-pricing.toml}`

**Interfaces:**
- Consumes: 现有 `price_override_versions`、`catalog_versions`、`ports::catalog::{CatalogStore::{load_document, active, insert_and_activate, specs_of}, CatalogSource}`、`app::catalog::refresh::CatalogRefreshJob`、`app::pricing`（价格试算）、`domain::cost`，P3 的 `price_backfill` 任务（读取新覆盖版本）。
- Produces:
  - `GET/POST /price-overrides`、`PATCH/DELETE /price-overrides/{key}`：每次写入读取最新 `revision`，合并本次改动，插入 `revision + 1`（唯一键冲突则重读重试，保证两个并发写入者互不覆盖），同事务 bump global revision；与 MCP 工具价格（P7）共用同一版本表的不同键。
  - `GET/POST /cost-adjustments`、`PATCH/DELETE /cost-adjustments/{id}`（margin 与 discount，带生效区间，写入生成不可变版本行，platform_admin）。
  - `POST /pricing/estimate`（`pricing:read`，已登录，按模型组或 provider、usage 明细（含 cache 读写 token）与可选 `price_version` 试算，**不写库**，对应旧 `/cost/estimate` 与 `/cost/predict-cache`）。
  - `GET /catalog-versions`、`GET /catalog-versions/{id}`、`POST /catalog-versions/{id}/activate`、`POST /catalog-versions/{id}/rollback`、`POST /catalog-versions:refresh`（立即拉取远程源，经 `UrlPolicy`，platform_admin）；`activate` 与 `rollback` 只在同 `doc_kind` 内且同事务 bump global revision。
  - `settings/pricing`（"无价格模型拒绝"开关）由 Task 33 提供。

- [x] **Step 1: 写失败测试**：
  - `pricing_admin::override_write_creates_the_next_revision_and_backfill_sees_it`（P3 `price_backfill` 对 `price_missing` 事件生成调整事件）。
  - `pricing_admin::concurrent_writers_never_lose_each_others_entries`（两个并发写不同键，终态文档含两者）。
  - `pricing_admin::estimate_does_not_write_and_honors_the_requested_price_version`。
  - `pricing_admin::cost_adjustment_is_immutable_versioned_and_platform_only`。
  - `pricing_admin::org_admin_can_estimate_but_not_write_overrides`（设计表中 `price-overrides` 的 O 作用域按组织私有 model group 的覆盖，写入只能指向本组织私有组）。
  - `catalog_admin::activate_and_rollback_bump_global_revision_and_snapshot_follows`、`catalog_admin::cannot_activate_a_version_of_another_doc_kind`、`catalog_admin::refresh_url_goes_through_url_policy`、`catalog_admin::platform_only`、`catalog_admin::refresh_failure_keeps_the_active_version`。
  - `pricing::legacy_pricing_and_catalog_route_parity`（g35 的 `/config/cost_*`、`/cost/*`，g29 的 `/model/cost_map/source`、`/model/deprecations`、`/reload/model_cost_map`、`/schedule/model_cost_map_reload*`，后者记"不适用（刷新间隔是引导配置 `[catalog]`，P1）"）。
- [x] **Step 2: 红灯。** **Step 3: 实现**，`xtask sqlx-prepare`。**Step 4: 绿灯** `app::admin::pricing_admin::`、`app::admin::catalog_admin::`、`http_admin::pricing::`、`http_admin::catalog::`。**Step 5: 提交** 两个，`feat(api): price override, cost adjustment and estimate resources` 与 `feat(api): catalog version resources`。

---

### Task 20: passthrough-endpoints、provider spec 证明与 plugins 实例配置（P4 Task 24，P5 OD-8、Task 12，P8 OD-11，OD-12、OD-13），依赖 P6 Task 29 落地

**Files:**
- Create: `crates/api-http/src/admin/{passthrough.rs, provider_specs.rs, plugins.rs}`、`crates/app/src/admin/passthrough.rs`
- Modify: `crates/api-http/src/admin/registry.rs`
- Test: `tests/test_suite/suite/http_admin/{passthrough.rs, provider_specs.rs, plugins.rs}`、`fixtures/admin/parity/g11-passthrough-config.toml`

**Interfaces:**
- Consumes: P4 Task 24 的 `PassthroughConfigService::{upsert, delete, list}` 与 `acl::{PassthroughRouteAcl, to_gated_config}`、P6 的 `Gate::check_write(FeatureId::PassthroughRouteAcl, …)`、P5 Task 12 的 `SpecAttestationRepo::{attest, is_attested, flag_breach}`、P8 的 `plugins` 表与 Task 15 的 plugin 配置类型（名字以 Task 0 结论为准）。
- Produces:
  - **20a** `GET/POST /passthrough-endpoints`、`GET/PATCH/DELETE /passthrough-endpoints/{id}`（`passthrough:write`，P、O）：`auth = none` 只允许 platform_admin 创建的全局端点，目标 URL 经 `UrlPolicy`（组织级只用 `public_only`），路径规范化并检查与内置路由冲突，key 的 `allowed_passthrough_routes` 与 `denied_passthrough_routes` 写入在 Task 13 的 `KeyPatch` 经 `PassthroughRouteAcl` 与 `Gate` 校验。
  - **20b**（OD-12）`GET /provider-specs`（id、hash、trust、是否 attested、是否违约待复核）、`POST /provider-specs/{id}/attestations`（body `{spec_hash}`，platform_admin，hash 必须等于当前生效 spec 的 hash，否则 409，写审计 `provider_spec.attest`）。
  - **20c**（OD-13）`GET/POST /plugins`、`GET/PATCH/DELETE /plugins/{id}`（实例配置：`owner_org` 可空、启用、顺序、参数，`platform_admin` 配置全局插件，`org_admin` 配置本组织私有插件，§6.2）。

- [x] **Step 1: 写失败测试**：
  - `passthrough::org_admin_endpoint_requires_auth_and_public_only_target`、`passthrough::auth_none_is_platform_global_only`、`passthrough::path_conflicting_with_a_builtin_route_is_422`、`passthrough::key_route_acl_write_is_gated_narrowing_allowed`（依赖 P6）、`passthrough::write_bumps_revision_and_route_is_live_without_restart`。
  - `provider_specs::attestation_requires_matching_current_hash`、`provider_specs::only_platform_admin_attests`、`provider_specs::attestation_is_audited`（依赖 P5，OD-12 若被否决则整任务 20b 删除）。
  - `plugins::global_plugin_is_platform_only_and_private_plugin_is_org_admin`、`plugins::params_never_expose_secret_values`（依赖 P8，OD-13）。
  - `passthrough::legacy_config_route_parity`（A.2-g11 中 `/config/pass_through_endpoint*`）。
- [x] **Step 2: 红灯。** **Step 3: 实现。** **Step 4: 绿灯** `http_admin::passthrough::`、`http_admin::provider_specs::`、`http_admin::plugins::`。**Step 5: 提交** 两个，`feat(api): passthrough endpoint resources`，再 `feat(api): provider spec attestation and plugin instance resources`（20b 与 20c 同一提交，各自受 OD-12、OD-13 约束）。

---

### Task 21: 健康历史、手动检查与 K8s pod 发现（§8.26.6、§8.11.4、§8.14.1，A.2-g49 的 `/health*` 行），依赖 P6 Task 29 落地

**Files:**
- Create: `crates/ports/src/health_log.rs`、`crates/app/src/admin/health.rs`、`crates/api-http/src/admin/health.rs`、`crates/infra-postgres/src/admin/health_checks.rs`
- Modify: `crates/app/src/router/health.rs`、P3 主动探活与熔断迁移处（只加写入 `HealthCheckLog` 的调用，名字以 Task 0 结论为准）、`crates/api-http/src/admin/registry.rs`
- Test: `tests/test_suite/suite/app/admin/health_admin.rs`、`suite/http_admin/health.rs`、`fixtures/admin/parity/g49-health.toml`

**Interfaces:**
- Consumes: `ports::health::{HealthStore::snapshot, HealthKey}`、`app::router::health::HealthView`、`infra_http::k8s::K8sDiscovery::pods`、`ports::admin::DeploymentProbe`（Task 16）、P3 的 `AdmissionService` 与主动探活的费用归属（全局 deployment 记入 `platform-system` team，组织私有记入 `org-system` team）、`deployment_health_checks`（Task 2）。
- Produces:
  - `ports::health_log::HealthCheckLog::record(&self, e: HealthCheckEntry) -> BoxFuture<'_, Result<(), HealthLogError>>`，`HealthCheckEntry { deployment_id, model_group_id, checked_at, source: Probe | Manual | Circuit, status, latency_ms, error_class, error_message（经 SecretRedactor）, checked_by, instance_id }`，写入尽力而为：失败只记 WARN 与计数，不改变熔断或探活结果。主动探活每次结果写 `Probe`，熔断迁移（Closed、Open、HalfOpen）由执行迁移的实例异步写 `Circuit`。
  - `GET /deployments/{id}/health-checks`（游标，`?source=`、`?from=&to=`，`health:read`，P、O）、`POST /deployments/{id}/health-checks`（`health:run`，真实调用上游并创建 operation，每个 deployment 每分钟最多 1 次，超限 429）、`GET /health/latest`（每个 deployment 最近一次记录合并 Redis 中的熔断状态）、`GET /deployments/{id}/contract-pause`（`billing:read`，当前是否因合同超量被暂停硬预算准入，来自 `BillingRepo::contract_pauses`）与 `POST /deployments/{id}/clear-contract-pause`（`billing:resolve`，P 与 B，必须带幂等键，调用 `BillingRepo::clear_contract_pause(deployment, …)`，无暂停为无操作，写审计 `billing.contract_pause_cleared`，P2 E-FR-1 S3 与设计 §8.7 约定 HTTP 在 P10），`GET /deployments/{id}/k8s-pods`（platform_admin 或 platform_viewer，新的 DNS 查询，返回 `{deployment_id, service_host, port, pod_ips, pod_count, selection, error}`，非 K8s deployment 为 400 `not_k8s_service`）。

- [x] **Step 1: 写失败测试**：
  - `health_admin::manual_check_creates_an_operation_billed_to_the_system_team`（全局记 `platform-system`，私有记 `org-system`）、`health_admin::manual_check_is_limited_to_once_per_minute_per_deployment`。
  - `health_admin::probe_and_circuit_transitions_write_rows_best_effort`、`health_admin::write_failure_does_not_change_breaker_state_or_probe_result`。
  - `health_admin::latest_merges_the_db_row_and_the_redis_breaker_state`。
  - `health_admin::error_message_is_redacted_and_bounded`（上游错误体含 key 形字符串）。
  - `health_admin::org_admin_sees_only_own_org_deployments`、`health_admin::member_gets_403`。
  - `health_admin::clear_contract_pause_lifts_the_pause_audits_and_requires_idempotency_key`、`health_admin::clear_contract_pause_is_denied_for_org_admin_and_noop_without_a_pause`、
  - `health_admin::k8s_pods_is_platform_only`、`health_admin::not_k8s_service_is_400`、`health_admin::k8s_pods_runs_a_fresh_lookup_each_call`。
  - `health_http::legacy_health_route_parity`（g49 的 `/health`、`/health/latest`、`/health/history`、`/health/deployment_warnings*`（Task 22）、`/health/readiness/details`（Task 22）、`/health/test_connection`（对应 `POST /deployments/{id}/test-connection`）、`/model/{id}/kubernetes_pods`（g31）；`/health/services` 已由 P8 登记为 404）。
  - live：`live::health_admin::manual_check_against_a_real_upstream`（`live::require`，缺凭证 skip）。
- [x] **Step 2: 红灯。** **Step 3: 实现**，`xtask sqlx-prepare`。**Step 4: 绿灯** `app::admin::health_admin::`、`http_admin::health::`，及 P3 的 `app::router::` 既有用例不回归。**Step 5: 提交** 两个，`feat(router): record probe and circuit transitions in health checks` 与 `feat(api): health history, manual check and k8s pod discovery resources`。

---

### Task 22: 系统资源：warnings、instances、dependencies、secret-backends、egress-ips、kek、job-runs（§8.11.8、§8.26.6、§8.13，A.2-g42 的 Secret 后端行与 g49 的 `/health/deployment_warnings*`、`/health/readiness/details`，OD-21），依赖 P6 Task 29 落地

**Files:**
- Create: `crates/app/src/admin/system.rs`、`crates/api-http/src/admin/system.rs`、`crates/infra-postgres/src/admin/system.rs`
- Modify: `crates/api-http/src/admin/registry.rs`
- Test: `tests/test_suite/suite/app/admin/system_admin.rs`、`suite/http_admin/system.rs`、`fixtures/admin/parity/{g42-secret-backends.toml, g49-warnings.toml}`

**Interfaces:**
- Consumes: `app::ops::{ReadinessHandle::report, RedisHealth}`、`ports::ops::InstanceRegistry`、`instance_heartbeats`、`ports::secrets::{KekStore::{state, request_rotation}, KekState, RewrapPhase}`、`job_runs`、P6 的授权评估、Task 28 的丢弃计数、Task 21 的 pod 发现。
- Produces:
  - `app::admin::system::compute_warnings(s: &OpsSnapshot) -> Vec<SystemWarning>`：授权 30 天与 7 天内到期、Redis 不可用正在降级、某 KEK 尚未分发到全部实例、DEFAULT 分区中有数据、请求日志正在丢弃、开启了 break-glass；告警不存储，`id` 是类型加稳定指纹。
  - `GET /system/warnings`、`PATCH /system/warnings/{id}`（body `{action: ignore|snooze, until}`，最多 30 天，写 `system_warning_acks`，`system:write`）、`GET /system/instances`、`GET /system/dependencies`（PG、Redis、OTel、secret 后端连通性）、`POST /system/dependencies:test`、`GET /system/secret-backends`、`POST /system/secret-backends:test`（只读状态与连接测试，目标只取引导配置，不接受请求体里的 URL）、`GET /system/egress-ips`（OD-21：引导配置 `[system] egress_ips`，已登录）、`GET /system/kek`（`KekState` 与各实例已加载的 `kek_ids`）、`POST /system/kek`（body `{target_kek_id}`，调用 `KekStore::request_rotation`，target 必须是引导配置里已加载的 KEK，platform_admin）、`GET /job-runs`（`system:read`）。

- [x] **Step 1: 写失败测试**：
  - `system_admin::warnings_cover_each_documented_condition`（逐项制造条件，含授权 7 天内到期、DEFAULT 分区有数据）。
  - `system_admin::ack_is_capped_at_30_days_and_expired_ack_reappears`、`system_admin::ack_is_per_warning_and_audited`。
  - `system_admin::dependency_and_secret_backend_tests_use_bootstrap_targets_only`（请求体里放 URL 被忽略或 422，无出站到该 URL）、`system_admin::secret_backend_status_never_contains_secret_values`。
  - `system_admin::kek_post_requires_a_loaded_target_and_platform_admin`、`system_admin::kek_state_lists_each_instances_loaded_kek_ids`。
  - `system_admin::platform_viewer_reads_but_cannot_ack_or_rotate`、`system_admin::org_admin_gets_403_on_every_system_route`。
  - `system_http::legacy_ops_and_secret_override_route_parity`（g42 的 `/config_overrides/{hashicorp_vault,cyberark}*` 记"由引导配置取代，只读状态与连接测试经 `system/secret-backends`"，g49 的 `/health/deployment_warnings*`、`/health/readiness/details`，OD-8 的 debug 类行记"不适用"并附理由）。
- [x] **Step 2: 红灯。** **Step 3: 实现。** **Step 4: 绿灯** `app::admin::system_admin::`、`http_admin::system::`。**Step 5: 提交** `feat(api): system warnings, instances, dependencies, kek and job run resources`。

---

### Task 23: cache 管理端点（§8.23.26 的 `cache/*`、A.2-g38，OD-11），依赖 P6 Task 29 落地

**Files:**
- Create: `crates/ports/src/cache_admin.rs`、`crates/app/src/admin/cache.rs`、`crates/api-http/src/admin/cache.rs`、`crates/infra-redis/src/cache_admin.rs`
- Modify: `crates/api-http/src/admin/registry.rs`
- Test: `tests/test_suite/suite/app/admin/cache_admin.rs`、`suite/http_admin/cache.rs`、`fixtures/admin/parity/g38-cache.toml`

**Interfaces:**
- Consumes: `ports::cache::CacheStore`（`get`、`put`、`delete`）、P3 的 L2 namespace 作废机制（`DeferredEffect::L2NamespaceRetired` 的执行函数，名字以 Task 0 结论为准）、`ports::limits::RateLimiter`。
- Produces: `ports::cache_admin::CacheAdmin::{ping() -> Result<Latency, CacheError>, info() -> Result<CacheInfo, CacheError>, delete_key(k: &CacheKey), retire_namespace(ns: &CacheNamespace)}`；`GET /cache/ping`、`GET /cache/info`（`CacheInfo` 只含键空间大小、内存与命中统计的固定字段子集，platform_admin 与 platform_viewer）、`POST /cache/keys:delete`（body `{cache_key}`，platform_admin）、`POST /cache/flush`（body `{namespace}`，作废该 namespace，不使用 `FLUSHALL`，platform_admin，必须带幂等键）。`cache/settings` 与 `coordination_redis/settings` 的写入记"由引导配置取代"，只读状态由 `system/dependencies` 提供（§8.11.9）。

- [x] **Step 1: 写失败测试**：
  - `cache_admin::flush_retires_one_namespace_and_leaves_others_readable`（真实 Redis，`lgwtest:` 前缀）、`cache_admin::flush_never_issues_flushall_or_keys_commands`（用 `FaultProxy` 记录命令序列）。
  - `cache_admin::info_exposes_only_the_fixed_field_subset`、`cache_admin::ping_reports_unavailable_when_redis_is_down`。
  - `cache_http::only_platform_admin_flushes_and_platform_viewer_reads_info`、`cache_http::flush_requires_idempotency_key`。
  - `cache_http::legacy_cache_route_parity`（g38 的 10 行：`/cache/delete`、`/cache/flushall`、`/cache/ping`、`/cache/redis/info`、`/cache/settings*`、`/coordination_redis/settings*`）。
- [x] **Step 2: 红灯。** **Step 3: 实现。** **Step 4: 绿灯** `app::admin::cache_admin::`、`http_admin::cache::`。**Step 5: 提交** `feat(api): cache admin endpoints`。

---
## Part C：用量、计费与请求日志（§8.11.8、§8.26、§8.7.1，A.2-g33、g42）

### Task 24: spend 查询（§8.11 spend 查询，A.2-g33 的 spend 与 daily activity 行），依赖 P6 Task 29 落地

**Files:**
- Create: `crates/app/src/admin/spend.rs`、`crates/api-http/src/admin/spend.rs`、`crates/infra-postgres/src/admin/spend.rs`
- Modify: `crates/api-http/src/admin/registry.rs`
- Test: `tests/test_suite/suite/app/admin/spend_admin.rs`、`suite/http_admin/spend.rs`、`fixtures/admin/{samples/spend.toml, parity/g33-spend.toml}`

**Interfaces:**
- Consumes: `spend_rollups`、`spend_events`、`domain::admin::{VisibleScope, visible_scope}`（Task 8）、`domain::money`、`postgres.read_replica_url`（D20）。
- Produces:
  - `GET /spend`：参数 `scope_type`（`user`、`team`、`org`、`key`、`project`、`end_user`、`agent`、`tag`、`membership`）、`scope_id`（`me` 为当前用户）、`from`、`to`（闭开区间，UTC，跨度不超过 366 天）、`granularity`（`day`、`month`）、`group_by`（`resource`、`provider`，`scope_type=team` 另允许 `user`，即该 team 下 `membership` 作用域按成员拆分）、游标分页，结果来自 `spend_rollups`。`group_by=tag` 只在 `scope_type=tag` 下有意义，其余作用域下为 422（rollup 不含 tag 维度）。
  - `GET /spend/events?request_id=`（来自 `spend_events`，可见范围受 RBAC 限制）。
  - 金额一律为十进制字符串，不经浮点。可见范围：P、B 全部，O 本组织，T 本团队，M 自己（`spend:read`）。

- [x] **Step 1: 写失败测试**：
  - `spend_http::member_sees_only_own_scopes`、`spend_http::org_admin_cross_org_scope_is_hidden`（读取为 404）、`spend_http::team_admin_sees_team_and_members_not_other_teams`、`spend_http::billing_admin_sees_everything_read_only`。
  - `spend_http::range_over_366_days_is_422`、`spend_http::missing_range_is_422`。
  - `spend_http::reads_rollups_not_events`（rollup 与 events 故意播种不同数值，响应等于 rollup）。
  - `spend_http::group_by_tag_outside_tag_scope_is_422`、`spend_http::team_group_by_user_lists_members_from_membership_scope`。
  - `spend_http::money_is_serialized_as_decimal_strings`、`spend_http::pagination_is_stable_while_new_rollups_arrive`。
  - `spend_http::events_by_request_id_follow_rbac`（别的组织的 request_id 为 404）。
  - `spend_http::replica_is_used_when_configured`（副本库与主库播种不同数值）。
  - `spend_http::legacy_spend_and_daily_activity_route_parity`（g33 的 `/{agent,customer,end_user,organization,tag,team,user}/daily/activity*`、`/global/spend*`、`/spend/{keys,tags,users,logs}`、`/team/spend/*`、`/user/spend/report`、`/key/spend/report`、`/organization/spend/report`、`/management/v1/spend_logs/*`、`/global/all_end_users`：逐行写 fixture，`/global/spend/reset` 与 `/global/spend/refresh` 记"不适用（账本不可变，§8.7；刷新由结算事务内 rollup 完成）"，`/spend/calculate` 对应 `POST /pricing/estimate`）。
- [x] **Step 2: 红灯。** **Step 3: 实现**，`xtask sqlx-prepare`。**Step 4: 绿灯** `app::admin::spend_admin::`、`http_admin::spend::`。**Step 5: 提交** `feat(api): spend query resources`。

---

### Task 25: spend 导出任务与产物（§8.11 导出、§8.16 导出产物清理，OD-6、OD-7），HTTP 路由部分依赖 P6 Task 29 落地，任务与仓储部分不依赖；"导出产物清理"只清理 `spend_export_chunks`，不重复 P9 `platform_retention` 已清理的 autorouter baseline 与 smart router rollup 表

**Files:**
- Create: `crates/app/src/admin/exports.rs`、`crates/api-http/src/admin/exports.rs`、`crates/infra-postgres/src/admin/exports.rs`
- Modify: `crates/api-http/src/admin/spend.rs`、`crates/api-http/src/admin/registry.rs`、任务注册处（Task 46 装配）
- Test: `tests/test_suite/suite/app/admin/spend_exports.rs`、`suite/http_admin/spend_exports.rs`

**Interfaces:**
- Consumes: Task 24 的查询，`spend_exports`、`spend_export_chunks`（Task 1），`app::jobs::{Job, Schedule}`，`flate2`（已有），P8 Task 30 引入的 parquet 依赖（未合入时 `format = parquet` 返回 422 并顺延该用例），工作区的 `csv`（版本取最新稳定且发布不少于 2 周，Step 3 核对后钉死）。
- Produces:
  - `POST /spend/exports`（必须带幂等键，Expensive 限流类，body `{org_id, format: csv|parquet, from, to}`，201 返回 `{id, state: queued}`）、`GET /spend/exports/{id}`（状态、行数、字节数、错误码）、`GET /spend/exports/{id}/download`（由任意实例按 `seq` 顺序流式拼接分块，只对发起者与有权限的管理员可见）。
  - 选主任务 `spend_export`（每 10 s 领取 `queued`，走只读副本，每块不超过 8 MiB 且压缩，累计行数超过 `[admin.limits] export_max_rows`（默认 5,000,000，OD-7）则置 `failed` 与 `row_cap_exceeded`），每组织同时运行的导出不超过 2 个（超出为 429，OD-6），选主任务 `spend_export_cleanup`（每日，删除 `expires_at` 已过（创建后 7 天）的分块并置 `expired`）。两个任务以 `leader_epoch` 围栏。

- [x] **Step 1: 写失败测试**：
  - `spend_exports::csv_round_trip_equals_the_rollup_rows_for_the_range`、`spend_exports::parquet_round_trip_equals_the_rollup_rows`（依赖 P8）。
  - `spend_exports::download_streams_chunks_in_order_across_instances`（两个 `ServerProcess` 共用一个库，在 B 下载 A 创建的导出）。
  - `spend_exports::chunk_never_exceeds_8_mib_and_is_compressed`。
  - `spend_exports::row_cap_stops_the_job_with_a_failure_state`、`spend_exports::more_than_two_running_per_org_is_429`。
  - `spend_exports::download_by_another_user_or_org_is_404`、`spend_exports::org_admin_exports_only_own_org`。
  - `spend_exports::cleanup_deletes_chunks_after_7_days_and_marks_expired`。
  - `spend_exports::stale_leader_writes_nothing`（`leader_epoch` 围栏）。
  - `spend_exports::export_reads_from_the_replica_when_configured`。
  - `spend_exports::requires_idempotency_key_and_replay_returns_the_same_export`。
- [x] **Step 2: 红灯。** **Step 3: 实现**，`xtask sqlx-prepare`。**Step 4: 绿灯** `app::admin::spend_exports::`、`http_admin::spend_exports::`。**Step 5: 提交** `feat(api): asynchronous spend exports stored in chunks`。

---

### Task 26: billing-operations 与 spend 捕获率（§8.7.1 人工核对 API、§8.11.8，A.2-g33 的 `/spend/capture_rate`），依赖 P6 Task 29 落地

**Files:**
- Create: `crates/app/src/admin/billing_ops.rs`、`crates/api-http/src/admin/billing_ops.rs`、`crates/infra-postgres/src/admin/billing_ops.rs`
- Modify: `crates/api-http/src/admin/registry.rs`
- Test: `tests/test_suite/suite/app/admin/billing_ops.rs`、`suite/http_admin/billing_ops.rs`、`fixtures/admin/parity/g33-billing.toml`

**Interfaces:**
- Consumes: 现有 `app::billing::ManualResolution::{resolve_as, resolve_not_executed_as}`、`billing_operations`、`billing_resolutions`、P8 的 `spend_capture_checks`（只读）。
- Produces: `GET /billing-operations`（`?state=`、`?org_id=`、`?request_id=`、`from`、`to`，窗口不超过 31 天）、`GET /billing-operations/{id}`、`POST /billing-operations/{id}/resolve`（body 二选一 `{verified_amount, evidence}` 或 `{not_executed: true, evidence}`，必须带幂等键，`billing:resolve`，P 与 B，审计 `billing.resolve`，`evidence` 经 `SecretRedactor`），`GET /spend/capture-rate`（读 `spend_capture_checks`）。`billing:read` 与 `billing:resolve` 对 org_admin 为 403（设计表为 P、B）。

- [x] **Step 1: 写失败测试**：
  - `billing_ops_http::billing_admin_resolves_an_uncertain_operation_and_the_ledger_settles`（`resolved` spend event，`billing_resolutions` 行，预算占用释放）。
  - `billing_ops_http::org_admin_and_member_get_403`、`billing_ops_http::resolve_of_a_non_uncertain_operation_is_409`、`billing_ops_http::not_executed_releases_the_reservation`。
  - `billing_ops_http::replay_with_the_same_key_never_settles_twice`、`billing_ops_http::resolve_requires_idempotency_key`。
  - `billing_ops_http::evidence_secret_like_values_are_redacted_in_audit`。
  - `billing_ops_http::list_requires_a_window_within_31_days`、`billing_ops_http::missing_operation_is_404_for_platform_and_403_for_others`（沿用 `authorize_resolution` 的既有语义）。
  - `billing_ops_http::legacy_capture_rate_route_parity`（依赖 P8）。
- [x] **Step 2: 红灯。** **Step 3: 实现**。**Step 4: 绿灯** `app::admin::billing_ops::`、`http_admin::billing_ops::`。**Step 5: 提交** `feat(api): billing operation review and manual resolution resources`。

---

### Task 27: 请求日志 domain 纯规则（§8.26.1 至 §8.26.4，D16，Review Focus 12）

**Files:**
- Create: `crates/domain/src/request_log/{mod.rs, record.rs, outcome.rs, sampling.rs, redaction.rs, retention.rs, client_kind.rs}`
- Modify: `crates/domain/src/lib.rs`
- Test: `tests/test_suite/suite/domain/request_log.rs`

**Interfaces:**
- Consumes: `domain::usage::Usage`、`domain::error::DomainError`、`domain::controls::is_never_forwarded`（头剥离的单一来源）、`domain::ids::*`、`domain::ratelimit` 的滑动窗口风格。
- Produces:
  - `RequestLogRecord`：设计 §8.26.2 的全部列，类型化（`Outcome`、`Surface`、`RouteFamily`、`ClientKind`、`Option<ApiKeyId>`、`usage_summary: Usage` 的不相交字段、`cost_display: Option<Money>`）。
  - `Outcome { Success, ClientCancelled, RejectedAuth, RejectedForbidden, RejectedInvalid, RejectedRateLimit, RejectedBudget, UpstreamError, GatewayError, Unavailable }` 与 `classify_outcome(i: &OutcomeInput) -> Outcome`，`OutcomeInput { http_status: u16, error_code: Option<&str>, cancelled_by_client: bool, stage: Stage { Auth, Admission, Dispatch, Settlement } }`，状态映射：401 为 `RejectedAuth`，403 为 `RejectedForbidden`，400、404、413、422 为 `RejectedInvalid`，429 为 `RejectedRateLimit`，402 为 `RejectedBudget`，502 与上游类 5xx 为 `UpstreamError`，503 为 `Unavailable`，其他 5xx 为 `GatewayError`，客户端取消优先于状态码。
  - `SampleDecision { Keep { weight: u32 }, RollupOnly }` 与 `decide_sample(outcome: Outcome, success_sample_rate: f64, draw: u64, auth_detail: &mut AuthFailureDetailLimiter, ip: IpAddr, now: Timestamp) -> SampleDecision`：非成功请求全部 `Keep`，唯一例外是认证失败受 `AuthFailureDetailLimiter::new(per_instance_per_s = 50, per_ip_per_min = 20)` 限速，超出为 `RollupOnly`；成功请求按 `success_sample_rate` 抽样，保留者 `weight = round(1 / rate)`。
  - `RetentionPolicy { body_mode: BodyMode { None, ErrorsOnly, All }, body_retention_days: u32, max_body_bytes: usize, redaction: RedactionConfig { extra_patterns: Vec<String>, use_guardrail_masked: bool }, store_upstream_request: bool, success_sample_rate: f64 }`（天数输入来自 P9 Task 1 加的 `organizations.request_log_retention_days` 与 `teams.body_retention_days` 以及 P9 Task 4 的 `ports::retention::RetentionCap`，本任务消费它们，不重复定义，`tighten` 对天数调用同一最小值函数；`extra_patterns` 为租户可写正则，`validate` 限制每组织最多 20 条、每条不超过 256 字节、用 `fancy-regex` 或 `regex` 编译时设编译大小上限 64 KiB 与嵌套上限，不接受回溯型构造，超限为 `RetentionError::Pattern`），`RetentionPolicy::default()`（`None`、7、65_536、仅内置规则、`false`、1.0），`tighten(platform: &Self, org: Option<&Self>, team: Option<&Self>) -> Self`（`body_mode` 取更严格者（`None` 最严，`All` 最宽），天数与字节上限取小，`store_upstream_request` 取与，**不能放宽**），`validate(&self, platform_cap_days: u32) -> Result<(), RetentionError>`（`body_retention_days` 在 1 至平台上限内）。
  - `body_decision(policy: &RetentionPolicy, outcome: Outcome, has_principal: bool, guardrail: GuardrailEffect { None, Masked, Blocked }) -> BodyDecision { None, Store { masked_only: bool, include_upstream: bool } }`：认证失败或无 principal 永不存，`ErrorsOnly` 只存非成功，被拦截的输出不存，掩码过的只存掩码版本。
  - `stored_headers(headers: &[(String, String)]) -> Vec<(String, String)>`（白名单 `content-type`、`user-agent`、`anthropic-beta`、`openai-beta`，再剔除 `is_never_forwarded` 命中者与 `authorization`、`x-api-key`、`cookie`）、`truncate_body(b: &[u8], max: usize) -> (Vec<u8>, bool)`（不在 UTF-8 字符中间截断）。
  - `RollupKey::from_record(r: &RequestLogRecord) -> RollupKey`（设计 §8.26.2 的 15 个维度，认证失败的请求所有租户维度为空，不含客户端 IP）。
  - `ClientKind { ClaudeCode, Codex, Cursor, OpenAiSdk, AnthropicSdk, Browser, Curl, Other }` 与 `classify_client(user_agent: &str) -> ClientKind`（设计只给出 claude-code、codex、cursor 三个例子，其余分类由本任务裁定并在 Task 47 回写设计 §8.26.5）。

- [x] **Step 1: 写失败测试**（`domain::request_log::`，纯函数，表驱动）：
  - `request_log_domain::classify_outcome_table`（每个状态码与阶段组合，含取消优先）。
  - `request_log_domain::auth_failure_never_stores_a_body`、`request_log_domain::no_principal_never_stores_a_body`。
  - `request_log_domain::guardrail_masked_stores_only_the_masked_version_and_blocked_output_never`、`request_log_domain::errors_only_mode_skips_successful_bodies`。
  - `request_log_domain::stored_headers_are_a_whitelist_and_strip_credentials`。
  - `request_log_domain::tighten_never_loosens`（表驱动：org 或 team 的值更宽时取平台值）、`request_log_domain::retention_validation_bounds`、`request_log_domain::extra_patterns_over_count_length_or_compile_size_are_rejected`、`request_log_domain::error_message_is_redacted_by_the_secret_redactor_and_bounded_to_2_kib`、`request_log_domain::user_agent_and_requested_model_are_truncated_on_char_boundaries`（`user_agent` 256 字节，`requested_model` 256 字节）、`request_log_domain::retention_days_use_the_p9_retention_cap_minimum`（依赖 P9）。
  - `request_log_domain::auth_failure_detail_limiter_is_50_per_second_per_instance_and_20_per_minute_per_ip`、`request_log_domain::non_auth_failures_are_always_kept`。
  - `request_log_domain::success_sampling_weight_is_the_inverse_rate_and_zero_rate_keeps_nothing`。
  - `request_log_domain::truncation_respects_utf8_and_sets_the_flag`。
  - `request_log_domain::rollup_key_for_auth_failure_has_no_tenant_dimension_and_no_ip`。
  - `request_log_domain::client_kind_table`。
  - `request_log_domain::cost_display_is_never_aggregated`（静态：读取 `crates/` 下源文件，`cost_display` 只允许出现在 `request_log` 的 domain 与 `infra-postgres/src/request_log` 的写入与单条详情查询文件中，出现在任何 `SUM(`、`AVG(` 的 SQL 里则失败）。
- [x] **Step 2: 红灯。** **Step 3: 实现。** **Step 4: 绿灯** `domain::request_log::`，domain 覆盖率目标 100%（Task 48 测）。**Step 5: 提交** `feat(domain): request log outcome, sampling, retention and redaction rules`。

---

### Task 28: 请求日志端口与单写者批量写入（§8.26.3，Review Focus 12）

**Files:**
- Create: `crates/ports/src/request_log.rs`、`crates/app/src/request_log/mod.rs`、`crates/infra-postgres/src/request_log/{mod.rs, writer.rs, rollup.rs}`
- Modify: `crates/infra-postgres/src/pools.rs`（`logging` 池，默认 4）、`crates/ports/src/lib.rs`、`crates/app/src/lib.rs`
- Test: `tests/test_suite/suite/infra_postgres/request_log_writer.rs`、`suite/app/request_log/queue.rs`

**Interfaces:**
- Consumes: Task 2 的表，Task 27 的类型，`app::secrets::TeamSealer::{seal, open}`（team DEK，缓存同 §8.13），P8 的 `OpsAlertWriter`（`request_log_write_failing`，名字以 Task 0 结论为准，未合入时写 `event_outbox` 的 `ops` 行并带 `alert_type`）。
- Produces:
  - `ports::request_log::{RequestLogSink { fn try_record(&self, r: RequestLogRecord, body: Option<BodyPayload>) }（非阻塞，不是 async，永不等待）, RequestLogMetrics { dropped(reason: DropReason), written(rows: u64), queue_depth(n: usize) }, DropReason { QueueFull, WriteFailed, Shutdown }}`。
  - `app::request_log::{RequestLogQueue::new(capacity: usize, metrics: Arc<dyn RequestLogMetrics>) -> (QueueSink, QueueReceiver)}`（有界 mpsc，默认容量 50,000，满则丢弃并计数）。
  - `infra_postgres::request_log::RequestLogWriter::run(self, rx: QueueReceiver, cfg: WriterConfig, shutdown: CancellationToken)`：每 500 ms 或累计 2,000 条一批的 `INSERT … SELECT FROM UNNEST` 静态 SQL（`sqlx::query!`），事务内 `SET LOCAL synchronous_commit = off` 与 `statement_timeout`（默认 5 s），失败指数退避重试 3 次后丢弃并计数 `WriteFailed`，连续失败超过 1 分钟发 `request_log_write_failing`（每窗口一次）；正文在 writer 任务内用 team DEK 加密后写 `request_log_bodies`；rollup 在内存按 `RollupKey` 累加，每 10 s 以 `INSERT … ON CONFLICT ON CONSTRAINT <唯一约束> DO UPDATE SET x = x + EXCLUDED.x` 刷写（不受明细队列满影响）；`shutdown` 后在 `shutdown_grace` 内先刷 rollup 再刷明细，超时的部分丢弃并计 `Shutdown`。

- [x] **Step 1: 写失败测试**（真实 PG，`TestDb::fresh`）：
  - `request_log_writer::batches_by_500ms_or_2000_rows_and_inserts_every_column`。
  - `request_log_writer::queue_full_drops_and_counts_without_blocking`（`try_record` 在单线程运行时内被 `poll` 一次即返回）。
  - `request_log_writer::write_failure_retries_three_times_with_backoff_then_drops_and_counts`（以锁表制造失败）。
  - `request_log_writer::failing_over_one_minute_raises_the_alert_once_per_window`。
  - `request_log_writer::rollups_flush_every_10s_and_stay_exact_when_details_are_dropped`、`request_log_writer::rollup_upsert_adds_to_an_existing_row_from_two_writers`。
  - `request_log_writer::bodies_are_encrypted_with_the_team_dek_and_read_back`、`request_log_writer::body_is_unreadable_after_the_team_dek_is_removed`。
  - `request_log_writer::writer_transactions_run_with_synchronous_commit_off`（以会话级触发器记录 `current_setting`）。
  - `request_log_writer::shutdown_flushes_rollups_then_details_within_grace_and_counts_the_rest`。
  - `request_log_writer::logging_pool_is_separate_from_the_admission_pool`（占满 logging 池，准入语句仍成功）。
  - `request_log_queue::order_is_preserved_per_producer_and_metrics_track_depth`。
- [x] **Step 2: 红灯。** **Step 3: 实现**，`xtask sqlx-prepare`。**Step 4: 绿灯** `infra_postgres::request_log_writer::`、`app::request_log::`。**Step 5: 提交** 两个，`feat(request-log): non-blocking sink and bounded queue` 与 `feat(request-log): batched writer, rollups and encrypted bodies`。

---

### Task 29: 管线接入：`RequestLogContext`、第 10 步入队与会话摘要（§8.26.3、§4.2 第 10 步，路线图 Review Focus 的"完整请求步骤顺序"），依赖 P3、P4 管线改动合入

**Files:**
- Create: `crates/api-http/src/request_log_mw.rs`、`crates/app/src/request_log/hook.rs`、`crates/infra-redis/src/session_summary.rs`
- Modify: `crates/api-http/src/inference.rs`（`Edge` 增 `request_log: Arc<dyn RequestLogSink>` 与 `request_log_policy: Arc<dyn RequestLogPolicySource>`，中间件注册）、`crates/app/src/inference/pipeline.rs` 与 `attempt.rs`（只加字段采集调用）、`crates/ports/src/request_log.rs`（`SessionSummarySink`、`RequestLogPolicySource`）
- Test: `tests/test_suite/suite/app/request_log/pipeline.rs`、`suite/api_http/request_log_mw.rs`

**Interfaces:**
- Consumes: Task 27、28，P3 的 `PipelineServices`、`Edge`、`ApiAuthentication`，`domain::request_log::*`，P4 的会话结束事件（realtime，依赖 P4）。
- Produces:
  - `app::request_log::hook::RequestLogContext`（`Arc` 放入 request extensions，字段 `request_id`、`started_at`、`client_ip`、`user_agent`、`surface`、`route_family`，以及线程安全的 `set_principal`、`set_route`、`add_attempt`、`set_guardrails`、`set_usage`、`set_settlement(cost_display)`、`set_error(code, message)`）与 `finish(self, end: ResponseEnd) -> ()`：在响应发送**之后**执行（非流式写完 body、流式结束或中断、WebSocket 关闭），计算 outcome、抽样、脱敏、截断，调用 `RequestLogSink::try_record`，不增加客户端可见时延。
  - `api_http::request_log_mw::layer(edge: &Edge) -> impl Layer`：入口创建上下文，响应 body 包装为结束时触发 `finish` 的 `LogOnEnd`。
  - `ports::request_log::SessionSummarySink::bump(&self, team: TeamId, session: &str, cost_display: Option<Money>, served_model: &str)`：异步 `HINCRBY lgw:sess_sum:{team}:{session_id}`（requests、cost_display、last_served_model，TTL 24 小时），丢失时从 `request_logs` 回源，请求路径永不等待它。
  - `RequestLogPolicySource::resolve(org: OrgId, team: TeamId) -> RetentionPolicy`（平台、组织、team 三层 `tighten`，随配置 revision 刷新，Task 33 提供数据）。

- [x] **Step 1: 写失败测试**（真实服务进程加真实 PG，上游用 `fake_ollama`）：
  - `request_log_pipeline::every_request_class_produces_exactly_one_record`（成功非流式、成功流式、流中途上游失败、客户端取消、401、403、400、429、402、503，逐项断言 `outcome` 与 `http_status`）。
  - `request_log_pipeline::auth_failure_record_has_the_key_prefix_only_and_no_tenant_columns`。
  - `request_log_pipeline::enqueue_happens_after_the_last_response_byte`（测试 sink 记录事件序，入队晚于响应结束）。
  - `request_log_pipeline::full_queue_never_fails_or_delays_the_request`（队列满时请求 200，结算事务数不变）。
  - `request_log_pipeline::pipeline_step_order_is_unchanged_with_the_log_step_last`（对 P3 的步骤序列黄金记录断言，第 10 步只多一个入队，其他步骤顺序与失败语义不变）。
  - `request_log_pipeline::cost_display_is_set_after_settlement_and_null_when_unsettled`、`request_log_pipeline::trace_id_and_session_id_are_recorded`。
  - `request_log_pipeline::guardrail_blocked_output_is_never_in_the_stored_body`（依赖 P8）。
  - `request_log_pipeline::session_summary_hincrby_is_async_and_a_lost_summary_is_not_an_error`、`request_log_pipeline::session_summary_ttl_is_24_hours`。
  - `request_log_pipeline::websocket_session_logs_one_record_on_close`（依赖 P4）。
  - `request_log_mw::flood_of_bad_keys_increments_rollups_and_caps_detail_rows`（认证失败洪泛，明细受 50 每秒与每 IP 每分钟 20 限速，rollup 计数精确）。
- [x] **Step 2: 红灯。** **Step 3: 实现**，`cargo build --profile release-fast -p litellm-server`。**Step 4: 绿灯** `app::request_log::pipeline::`、`api_http::request_log_mw::`，并跑 P3 的 `api_http::inference::` 与 `app::inference::` 既有用例不回归。**Step 5: 提交** 两个，`feat(request-log): request context middleware and step 10 enqueue` 与 `feat(request-log): redis session summary`。

---

### Task 30: 请求日志查询 API、正文读取与擦除（§8.26.5，A.2-g33 的 `/spend/logs*`），依赖 P6 Task 29 落地

**Files:**
- Create: `crates/app/src/admin/request_logs.rs`、`crates/api-http/src/admin/request_logs.rs`、`crates/infra-postgres/src/request_log/query.rs`
- Modify: `crates/api-http/src/admin/registry.rs`、P7 Task 31 的工具日志处理函数（把 `/admin/v1/tools/{id}/logs` 接到本任务的查询，P7 返回空页，路径以 Task 0 结论为准）
- Test: `tests/test_suite/suite/app/admin/request_logs.rs`、`suite/http_admin/request_logs.rs`、`fixtures/admin/{samples/request_logs.toml, parity/g33-logs.toml}`

**Interfaces:**
- Consumes: `ports::request_log::RequestLogQuery`，`domain::admin::VisibleScope`，`app::secrets::TeamSealer::open`，`billing_operations`、`spend_events`，`settings/observability.trace_url_template`（Task 33），`postgres.read_replica_url`。
- Produces:
  - `GET /request-logs`：必填 `from`、`to`（UTC，跨度不超过 31 天），过滤 `org_id`、`team_id`、`project_id`、`key_id`、`user_id`（`me`）、`end_user_id`、`agent_id`、`model_group_id`、`deployment_id`、`provider`、`route_family`、`outcome`、`http_status`、`session_id`、`tag`、`guardrail_id`、`mcp_server_id`、`tool`、`min_duration_ms`、`request_id_prefix`，按 `(started_at DESC, request_id DESC)` 游标分页，`limit` 不超过 200。
  - `trace_id` 过滤（Task 2 的索引）与每次查询的 `statement_timeout`（`[admin] query_statement_timeout`，默认 10 s，超时为 503 `query_timeout`，消息固定），窗口超过 7 天时必须再带至少一个选择性过滤（`org_id`、`team_id`、`key_id`、`user_id`、`session_id`、`trace_id`、`request_id_prefix`、`tool`、`mcp_server_id` 之一），否则 422，避免 31 天无界扫描。`GET /request-logs/{request_id}`（从 ULID 解出时间，只扫描 ±1 天分区，返回元数据加同一 `request_id` 的 billing operation 与 attempt 列表、`spend_events` 明细、guardrail 决定与 trace 链接）。
  - `GET /request-logs/{request_id}/body`（解密后的正文，已过期或未保存为 404，需要 `request_logs:read_body`，**每次读取写一条审计**含操作人与 request_id，响应 `Content-Type: application/json`、`X-Content-Type-Options: nosniff`、`Cache-Control: no-store`）。
  - `GET /sessions/{session_id}/request-logs`（必须带时间区间，默认最近 7 天）。
  - `POST /request-logs/erasure`（`request_logs:erase`，P、O，必须带幂等键，body `{user_id}` 或 `{end_user_id}`，创建擦除请求行，执行在 Task 32，写审计）。
  - 可见范围：platform 角色全部，`org_admin` 本组织，`team_admin` 本团队，`member` 只能看 `user_id` 等于自己或 `key_id` 属于自己的记录，认证失败的记录（无租户）只有 platform 角色可见，`billing_admin` 可列表但不含 body，`platform_viewer` 读元数据但无 `read_body`，**`request_logs:read_body` 只有 platform_admin，`org_admin` 与 `team_admin` 看得到行但读不到正文（D23）**。可见谓词在 SQL 里。

- [x] **Step 1: 写失败测试**：
  - `request_logs_http::window_over_7_days_requires_a_selective_filter`、`request_logs_http::query_over_the_statement_timeout_is_503_query_timeout`、`request_logs_http::trace_id_filter_returns_only_that_trace`、
  - `traces::pg_trace_read_repo_aggregates_by_trace_id_and_session_within_the_retention_window`、`traces::pg_trace_read_repo_never_returns_other_tenants_rows`、`traces::spans_carry_no_request_or_response_body`（P9 Task 53b 的端口 `ports::platform::TraceReadRepo` 的 PG 实现 `infra_postgres::traces::*`，P10 不再自定义 trace 读取路由，控制台 `lens` 页消费 P9 的 `/v1/traces*`，依赖 P9 Task 53b）。
  - `request_logs_http::list_requires_from_to_within_31_days`、`request_logs_http::each_documented_filter_applies`（20 个过滤器的表驱动）、`request_logs_http::cursor_order_is_started_at_desc_then_request_id_desc`。
  - `request_logs_http::member_sees_only_own_user_or_own_key_rows`、`request_logs_http::team_and_org_admin_scopes`、`request_logs_http::auth_failure_rows_visible_to_platform_only`、`request_logs_http::billing_admin_lists_but_cannot_read_body`、`request_logs_http::platform_viewer_cannot_read_body`。
  - `request_logs_http::get_scans_only_plus_minus_one_day_partitions`（`EXPLAIN`）、`request_logs_http::list_prunes_to_requested_days`。
  - `request_logs_http::get_includes_operations_spend_events_guardrail_decisions_and_trace_link`。
  - `request_logs_http::body_expired_or_unstored_is_404`、`request_logs_http::body_read_writes_an_audit_row`（谁、哪个 request_id，无正文内容）、`request_logs_http::body_is_served_as_json_with_nosniff_and_no_store`。
  - `request_logs_http::sessions_default_window_is_7_days_and_requires_a_window_otherwise`。
  - `request_logs_http::erasure_requires_idempotency_key_and_one_subject_and_org_admin_is_org_scoped`。
  - `request_logs_http::tool_logs_route_of_p7_is_backed_by_request_logs`（依赖 P7）。
  - `request_logs_http::replica_is_used_when_configured`。
  - `request_logs_http::existence_oracle_table`。
  - `request_logs_http::legacy_spend_logs_route_parity`（g33 的 `/spend/logs`、`/spend/logs/v2`、`/spend/logs/ui`、`/spend/logs/ui/{request_id}`、`/spend/logs/session/ui`、`/global/spend/logs`、`/cost_optimization/prompt_caching/requests`）。
- [x] **Step 2: 红灯。** **Step 3: 实现**，`xtask sqlx-prepare`。**Step 4: 绿灯** `app::admin::request_logs::`、`http_admin::request_logs::`。**Step 5: 提交** 两个，`feat(request-log): query resources with scope filters` 与 `feat(request-log): body read with audit and erasure requests`。

---

### Task 31: analytics 资源（§8.26.5 分析端点、§8.11.8，A.2-g33 的活动与洞察行），依赖 P6 Task 29 落地

**Files:**
- Create: `crates/app/src/admin/analytics.rs`、`crates/api-http/src/admin/analytics.rs`、`crates/infra-postgres/src/request_log/analytics.rs`
- Modify: `crates/api-http/src/admin/registry.rs`
- Test: `tests/test_suite/suite/app/admin/analytics.rs`、`suite/http_admin/analytics.rs`、`fixtures/admin/{samples/analytics.toml, parity/g33-analytics.toml}`

**Interfaces:**
- Consumes: `request_rollups`、`tool_call_rollups`、`guardrail_rollups`、`spend_rollups`、`request_logs.usage_summary`，`domain::request_log::ClientKind`，`VisibleScope`。
- Produces（`analytics:read`，P、B、O、T，窗口不超过 366 天，金额只来自 `spend_rollups`）:
  - `GET /analytics/overview`、`/analytics/requests`（按日请求数与成功失败数，可按 `route_family`、`status` 分组）、`/analytics/errors`（失败率时间序列、按状态码分布、失败最多的 key、team、user、模型组各 top 25）、`/analytics/cache`（缓存命中率，按模型组）、`/analytics/model-insights`（按日或按周的 model_group × provider，`requests`、`successful_requests`、`failed_requests` 来自 `request_rollups`，`spend`、`prompt_tokens`、`completion_tokens` 来自 `spend_rollups`）、`/analytics/user-agents`（按 `client_kind` 的 DAU、WAU、MAU 与按用户明细）、`/analytics/tools`、`/analytics/guardrails`、`/analytics/guardrails/{id}`、`/analytics/prompt-caching`、`/analytics/prompt-caching/leaky-keys`（cache 写入大于 0 且后续没有读取的 key，窗口不超过 31 天，来自 `request_logs.usage_summary`）。

- [x] **Step 1: 写失败测试**：
  - `analytics_http::requests_daily_counts_equal_rollup_sums_including_auth_failures`、`analytics_http::errors_top_25_by_key_team_user_and_group`、`analytics_http::cache_hit_rate_per_group`。
  - `analytics_http::model_insights_money_comes_from_spend_rollups`（`request_logs.cost_display` 播种为 999，`spend_rollups` 为 5，响应为 5）。
  - `analytics_http::user_agents_dau_wau_mau_by_client_kind`、`analytics_http::tools_and_guardrails_follow_scope`、`analytics_http::prompt_caching_leaky_keys_lists_write_without_read`。
  - `analytics_http::scope_filters_per_role`（org_admin 看不到别的组织，认证失败行只在 platform 视图计入"无租户"桶）。
  - `analytics_http::window_over_366_days_is_422_and_leaky_keys_over_31_days_is_422`。
  - `analytics_http::replica_is_used_when_configured`。
  - `analytics_http::legacy_gateway_model_metric_and_tag_route_parity`（g33 的 `/gateway/*`、`/global/activity*`、`/model-insights*`、`/model/metrics*`、`/model/streaming_metrics`、`/tag/{dau,wau,mau,distinct,summary}`、`/tag/user-agent/per-user-analytics`、`/user/daily/activity/aggregated/cache_leakage_keys`）。
- [x] **Step 2: 红灯。** **Step 3: 实现**，`xtask sqlx-prepare`。**Step 4: 绿灯** `app::admin::analytics::`、`http_admin::analytics::`。**Step 5: 提交** `feat(api): analytics resources over rollups`。

---

### Task 32: 请求日志后台任务（§8.26.7、§8.16：分区预创建、日志分区清理、组织级短保留、擦除执行，OD-6）

**Files:**
- Create: `crates/app/src/request_log/jobs.rs`、`crates/infra-postgres/src/request_log/{maintenance.rs, erasure.rs}`
- Modify: `crates/ports/src/partitions.rs`、`crates/infra-postgres/src/partitions.rs`（`PartitionedTable` 增日志与健康表，`ensure` 与 `drop_before` 支持 `day`，与 P8 Task 9 同一枚举做加法）
- Test: `tests/test_suite/suite/app/request_log/jobs.rs`

**Interfaces:**
- Consumes: `app::jobs::{Job, Schedule}`、`ports::jobs::{LeaderLease, JobError}`、SQL 函数 `litellm_ensure_partitions`、`litellm_drop_partitions_before`、Task 2 的 `request_log_erasures`、Task 27 的 `RetentionPolicy`。
- Produces（选主任务，每个事务以 `fence` 开头，`admin_only` 沿用 P2 分区任务的取值）:
  - `request_log_partitions`（每日）：`request_logs` 与 `request_log_bodies` 提前 7 天的日分区，`request_rollups`、`tool_call_rollups`、`guardrail_rollups`、`deployment_health_checks` 提前 3 个月的月分区。
  - `request_log_retention`（每日）：`request_logs`（默认 30 天）、`request_log_bodies`（平台上限）、日志 rollup（默认 400 天）、健康检查（默认 90 天）按保留期 DETACH 加 DROP，**永不删 DEFAULT 分区**。
  - `request_log_short_retention`（每小时）：保留期短于平台默认的组织按 `(org_id, started_at)` 分批删除明细，正文按 team 的 `body_retention_days` 分批删除（只删正文表）。
  - `request_log_erasure`（按需，每分钟领取）：对 `request_log_erasures` 中 `pending` 或 `running` 的请求分批删除该 user 或 end-user 的正文，把明细中的 `user_id`、`end_user_id`、`client_ip`、`user_agent` 置空，批大小为命名常量，崩溃后可续，完成写审计。

- [x] **Step 1: 写失败测试**：
  - `request_log_jobs::partitions_ensure_creates_7_days_and_3_months_idempotently`。
  - `request_log_jobs::retention_drops_only_partitions_older_than_the_policy_and_never_the_default_partition`。
  - `request_log_jobs::org_short_retention_deletes_in_batches_without_touching_other_orgs`、`request_log_jobs::team_body_retention_deletes_bodies_only`。
  - `request_log_jobs::erasure_runs_in_batches_resumes_after_a_crash_and_audits`、`request_log_jobs::erasure_nulls_identifiers_and_deletes_bodies`、`request_log_jobs::erasure_of_one_org_never_touches_another`。
  - `request_log_jobs::jobs_are_fenced_by_leader_epoch`。
  - `request_log_jobs::default_partition_data_is_visible_to_the_system_warning_input`（Task 22）。
- [x] **Step 2: 红灯。** **Step 3: 实现**，`xtask sqlx-prepare`。**Step 4: 绿灯** `app::request_log::jobs::`。**Step 5: 提交** `feat(request-log): partition, retention, short retention and erasure jobs`。

---

### Task 33: settings、ui-settings、品牌资源与 `/ui/v1/config`（§8.11.9、§8.25.1，A.2-g42、g48），依赖 P6 Task 29 落地

**Files:**
- Create: `crates/domain/src/admin/settings.rs`、`crates/app/src/admin/{settings.rs, ui_assets.rs}`、`crates/api-http/src/admin/{settings.rs, ui_settings.rs}`、`crates/infra-postgres/src/admin/settings.rs`
- Modify: `crates/api-http/src/admin/registry.rs`
- Test: `tests/test_suite/suite/domain/settings.rs`、`suite/http_admin/{settings.rs, ui_settings.rs}`、`fixtures/admin/parity/{g42-settings.toml, g48-console-assets.toml}`

**Interfaces:**
- Consumes: Task 1 的 `settings` 与 `ui_assets`，Task 27 的 `RetentionPolicy::{tighten, validate}`，P6 的 `Gate::check_write(FeatureId::UiCustomization, …)`，P6 的 `GET /auth/v1/providers` 用例。
- Produces:
  - `domain::admin::settings::{PricingSettings { block_requests_without_pricing }, RoutingDefaults, RequestLoggingSettings（即 `RetentionPolicy`）, WebsearchInterceptionSettings, ObservabilitySettings { trace_url_template }, ReleaseCheckSettings { enabled, url }, UiSettings { theme, nav_visibility, page_access, banner, default_language }, HubSettings, TenantDefaults}`，全部 `deny_unknown_fields`，各自 `validate`。
  - `GET/PUT /settings/{namespace}`（`pricing`、`routing-defaults`、`request-logging`、`websearch-interception`、`observability`、`release-check`，`settings:read/write`，P，O 可写组织覆盖的子集，`request-logging` 的组织与 team 覆盖只能更严格，经 `tighten` 校验；影响请求处理的 namespace（`pricing`、`routing-defaults`、`websearch-interception`）与 `request-logging` 写入同事务 bump `config_revision`）。
  - `GET/PUT /ui-settings`、`PUT /ui-settings/logo`、`PUT /ui-settings/favicon`（不超过 512 KiB，只接受位图，PNG、JPEG、WebP、ICO，按魔数校验，SVG 一律 415，避免同源 XSS；品牌类字段经 `Gate::check_write(UiCustomization)`，无授权时允许收窄与恢复默认）、`GET/PUT /hub-settings`。
  - 公开路由：`GET /ui/v1/config`（只返回登录页所需最小集合：品牌（主题色、logo 与 favicon 的 URL）、已启用登录方式与 IdP 显示名、bootstrap 状态、是否开启公开模型目录、`features.telemetry`、`features.moyai`，不返回任何内部配置，`Cache-Control: no-cache`）、`GET /ui/v1/logo`、`GET /ui/v1/favicon`（带 `ETag`，`X-Content-Type-Options: nosniff`，`Content-Security-Policy: default-src 'none'; sandbox`）。
  - 旧 `/config/update`、`/config/field/*`、`/config/yaml`、`/config/list`、`/config_overrides/*` 记"不适用（由类型化资源或引导配置取代，§8.11.9）"。

- [x] **Step 1: 写失败测试**：
  - `settings::each_namespace_rejects_unknown_fields_and_validates_bounds`。
  - `settings_http::request_logging_org_override_can_only_tighten`、`settings_http::request_logging_write_bumps_revision_and_the_policy_source_follows`（Task 29 的 `RequestLogPolicySource`）、`settings_http::pricing_and_routing_defaults_writes_bump_the_global_revision`。
  - `settings_http::org_admin_writes_only_the_org_override_subset`、`settings_http::member_and_viewer_are_read_only_or_forbidden`。
  - `ui_settings_http::branding_is_gated_by_ui_customization_and_narrowing_is_allowed`（依赖 P6）。
  - `settings_http::logo_over_512_kib_is_413`、`settings_http::svg_or_magic_byte_mismatch_is_415`、`settings_http::public_logo_has_nosniff_sandbox_csp_and_etag`。
  - `settings_http::ui_config_is_public_minimal_and_has_a_fixed_key_set`（键集合精确断言，不含内部配置）、`settings_http::ui_config_is_no_cache`。
  - **从未写入的设置（D21）**：`GET /settings/{namespace}`、`/ui-settings`、`/hub-settings` 在没有任何行时答 404，服务端不返回默认值；控制台 `SettingData` 把 404 当作"尚未写入"，显示空文档 `{}`，首次 `PUT` 不带 `If-Match`。测试 `http_identity::admin_settings` 钉 404，控制台页面套件钉空文档。
  - `settings_http::hub_settings_round_trip_and_org_admin_is_forbidden`（`hub-settings` GET、PUT，platform_admin，`settings:write`，namespace `hub`）。
  - `settings_http::ui_assets_table_is_the_single_source_of_the_logo`（`/ui/v1/logo`、`/get_logo_url` 能力与 `ui-settings` 的 logo 都读同一 `ui_assets` 行，不存在第二份 logo 存储，Task 1 的表注释写明 SSOT）。
  - `settings_http::legacy_public_catalog_ui_config_route_parity`（A.2-g43 公开目录组中 `/.well-known/litellm-ui-config` 与 `/litellm/.well-known/litellm-ui-config` 两条由 `GET /ui/v1/config` 取代，其余 `/public/*` 行 `other_phase`（P9），fixture `parity/g43-ui-config.toml`）。
  - `settings_http::legacy_settings_and_config_route_parity`（g42 的 `/get/*_settings`、`/update/*`、`/get/ui_settings`、`/upload/logo`、`/settings`、`/config/*`、`/config_overrides/*`，g48 的 `/get_logo_url`、`/get_image`、`/get_favicon` 对应 `/ui/v1/logo` 与 `/ui/v1/favicon`）。
- [x] **Step 2: 红灯。** **Step 3: 实现**，`xtask sqlx-prepare`。**Step 4: 绿灯** `domain::settings::`、`http_admin::settings::`、`http_admin::ui_settings::`。**Step 5: 提交** 两个，`feat(domain): typed settings namespaces` 与 `feat(api): settings, ui settings, branding assets and public ui config`。

---

## Part D：控制台（§8.25，A.3.11）

### Task 34: `console/` 工程、API 类型生成与供应链门禁（§8.25.1，D1、D13 至 D15，OD-1、OD-9）

**Files:**
- Create: `console/{package.json, package-lock.json, .npmrc, .node-version, tsconfig.json, vite.config.ts, vitest.config.ts, index.html, pages.json}`、`console/src/{main.tsx, api/{client.ts, schema.d.ts}, i18n/{index.ts, locales/en.json}}`、`xtask/src/console.rs`、`tests/test_suite/src/console.rs`、`tests/test_suite/fixtures/console/{good_package.json, bad_*.json（每种违规一个）, dist_min/index.html}`
- Modify: `xtask/src/main.rs`、`tests/test_suite/src/lib.rs`
- Test: `tests/test_suite/suite/console/{mod.rs, supply_chain.rs}`；Modify: `suite/main.rs`

**Interfaces:**
- Consumes: Task 7 的 `console/openapi/{admin.json, data_plane.json}`、`xtask openapi`。
- Produces:
  - `console/pages.json`：页面注册表（SSOT），每项 `{id, path, group: top|dashboard, requires: [permission], gated: [FeatureId], functions: [key], api: [resource], depends: [phase]}`，14 个顶层页面与 39 个控制台页面逐项来自设计 §8.25.2，页面任务填写 `functions`。
  - `console/package.json`：`"type": "module"`，全部依赖精确版本（D14 的允许清单一次装入），脚本 `dev`、`build`（`vite build`）、`typecheck`（`tsc --noEmit`）、`test`（`vitest run`）、`gen:api`（`openapi-typescript` 生成 `src/api/schema.d.ts`）。`.npmrc`：`ignore-scripts=true`、`audit-level=high`、`fund=false`。
  - `console/vite.config.ts`：`base: '/ui/'`，`build.outDir = 'dist'`，`assetsDir = 'assets'`，`assetsInlineLimit = 0`，`sourcemap = false`，`modulePreload.polyfill = false`（无内联脚本）。
  - `xtask console-check`（子检查名即失败码）：`unpinned_dependency`、`lock_missing_integrity`、`lock_non_registry_resolved`、`dependency_not_allowed`、`dependency_count_over_cap`、`generated_schema_stale`、`inline_style_attribute`、`dangerously_set_inner_html`、`hardcoded_visible_text`、`locale_key_mismatch`、`pages_json_invalid`；`xtask console-build`（`npm ci --ignore-scripts` 加 `npm run build`，产物 `console/dist`）。
  - `litellm_test_suite::console::{node_available() -> Result<(), Vec<&'static str>>, install() -> Result<(), SupportError>（`npm ci --ignore-scripts`，沿用 `sdk.rs` 的新鲜度判断）, run_vitest(filter: &str, env: &[(&str, &str)]) -> Result<VitestReport { passed, failed, skipped, names: Vec<String> }, SupportError>}`。

- [x] **Step 1: 写失败测试**：
  - `console_supply_chain::package_json_has_only_exact_versions`（`good_package.json` 通过，`bad_caret.json`、`bad_tilde.json`、`bad_star.json`、`bad_git_dep.json` 各以对应失败码失败）。
  - `console_supply_chain::lockfile_resolves_only_from_the_npm_registry_with_integrity`（`bad_lock_*` 变体）。
  - `console_supply_chain::direct_dependencies_are_in_the_allowlist_and_under_the_cap`。
  - `console_supply_chain::npmrc_disables_install_scripts`。
  - `console_supply_chain::pages_json_lists_the_14_top_and_39_dashboard_pages_exactly`（名字集合与设计 §8.25.2 A、B 表一致，来源行号写在测试注释以外的 fixture 头部）。
  - `console_supply_chain::generated_api_types_match_the_committed_openapi`（需要 node，缺失按 E-LIVE-1 skip 登记）。
  - `console_supply_chain::npm_audit_has_no_high_or_critical_in_production_dependencies`（`LITELLM_TEST_NETWORK=1` 加 node 加 npm，缺失 skip 登记）。
  - `console_supply_chain::sources_have_no_inline_style_or_dangerous_html_and_no_hardcoded_visible_text`、`console_supply_chain::locale_files_have_identical_key_sets`。
  - `console_supply_chain::build_output_has_no_inline_script_and_no_absolute_external_url`（需要 node，构建 `dist` 后扫描 `index.html` 与 JS 的 `http(s)://` 字面量，只允许 `/ui/` 相对路径与本仓文档域名之外为零）。
  - `console_supply_chain::install_is_reproducible_and_skips_when_node_is_missing`。
- [x] **Step 2: 红灯**（`npm run typecheck` 与 Rust 编译均失败）。**Step 3: 实现**（本机 Node 主版本在 `.node-version` 钉死并核对 `engines`；依赖版本逐个用 npm registry 核对后钉死，选型理由写进提交正文）。**Step 4: 绿灯** `console_supply_chain::`，`xtask console-check`、`xtask openapi --check`。**Step 5: 提交** 两个，`feat(console): project skeleton, generated api types and page registry` 与 `feat(xtask): console check and build`。

---

### Task 35: `api-http::console`：嵌入、同源托管、CSP 与缓存头（§8.25.1、§4.1，A.2-g48，D11、D12）

**Files:**
- Create: `crates/api-http/src/console.rs`、`crates/server/src/console_assets.rs`（`rust-embed` 派生，只在 server 内，api-http 不依赖它）
- Modify: `Cargo.toml`（`rust-embed`，版本取最新稳定且发布不少于 2 周，Step 3 核对后钉死，理由写进提交正文）、`crates/server/Cargo.toml`、`crates/api-http/src/lib.rs`、`crates/api-http/src/admin/registry.rs`
- Test: `tests/test_suite/suite/console/serving.rs`、`fixtures/console/dist_min/{index.html, assets/app.12345678.js, assets/app.12345678.css}`、`fixtures/admin/parity/g48-console.toml`

**Interfaces:**
- Consumes: Task 33 的 `ui_config`、`ui_logo`、`ui_favicon` 处理函数，`api_http::inbound::Plane`，P9 的 `ui_plugins` origin 列表（可选，默认空）。
- Produces:
  - `api_http::console::{AssetSource（trait：`fn get(&self, path: &str) -> Option<Asset { bytes, content_type, etag }>`，依赖注入，生产实现 `EmbeddedAssets` 在 server，测试实现读取目录）, ConsoleConfig { enabled: bool, root_redirect: String, frame_origins: Vec<String> }, router(assets: Arc<dyn AssetSource>, cfg: ConsoleConfig) -> Router}`。
  - 路由：`GET /ui`、`GET /ui/{*path}`（资源命中则返回，无扩展名的深链回退到 `index.html`，缺失的带扩展名资源为 404）、`GET /ui/v1/config|logo|favicon`、`GET /`（302 到 `root_redirect`）、`GET /swagger` 与 `/redoc`（302 到 `/ui/api-reference`）、`GET /robots.txt`（`Disallow: /`）。
  - 头（D12）：控制台响应带 `Content-Security-Policy`（精确串，`frame-src` 取 `frame_origins`）、`X-Content-Type-Options: nosniff`、`Referrer-Policy: no-referrer`、`Cross-Origin-Opener-Policy: same-origin`，`secure` 配置下加 `Strict-Transport-Security`；`index.html` 为 `no-cache` 加 `ETag`（支持 304），`/ui/assets/*` 为 `public, max-age=31536000, immutable`。没有产物时 `/ui` 返回 503 JSON `console_not_built`，`enabled = false` 或数据面角色时整个控制台路由集合不存在（404）。`/_next` 与 `/litellm-asset-prefix/_next` 不提供（404）。

- [x] **Step 1: 写失败测试**（进程内加 `fixtures/console/dist_min`，另一个用真实 `ServerProcess` 的用例）：
  - `console::csp_header_has_no_unsafe_inline_or_unsafe_eval`（与 D12 的串逐字相等，改坏一个指令即失败）、`console::security_headers_are_present_on_every_console_response`。
  - `console::index_is_no_cache_with_etag_and_304_and_assets_are_immutable`。
  - `console::spa_fallback_serves_index_for_deep_links_but_not_for_missing_assets`。
  - `console::path_traversal_and_encoded_dot_segments_are_rejected`。
  - `console::disabled_or_data_plane_role_returns_404`、`console::missing_dist_returns_503_console_not_built`。
  - `console::session_cookie_cannot_call_inference`（真实服务进程，有效会话 cookie 调 `POST /v1/chat/completions` 得 401，master key 同样 401）。
  - `console::admin_and_auth_responses_are_no_store`。
  - `console::root_swagger_redoc_redirects_and_next_prefixes_are_404`。
  - `console::content_types_for_js_css_json_ico_are_correct_and_head_options_work`。
  - `console::frame_src_lists_only_configured_plugin_origins`。
  - `console::legacy_static_route_parity`（g48 的 8 行：`/`、`/_next`、`/get_favicon`、`/get_image`、`/get_logo_url`、`/litellm-asset-prefix/_next`、`/swagger`、`/ui`，`/_next` 与 `/litellm-asset-prefix/_next` 记"不适用"）。
- [x] **Step 2: 红灯。** **Step 3: 实现**，`cargo build --profile release-fast -p litellm-server`（含 `console/dist` 缺失与存在两种构建各验证一次，存在时先 `xtask console-build`，无 Node 环境只验证缺失分支并登记）。**Step 4: 绿灯** `console::`（`console_supply_chain` 之外的前缀）。**Step 5: 提交** `feat(console): same-origin embedded hosting with csp and cache headers`。

---

### Task 36: 控制台外壳：认证、权限驱动导航、license 提示、API 客户端、i18n 与可访问性基线（§8.25.1，D13、D15，OD-9、OD-15）

**Files:**
- Create: `console/src/{auth/{AuthProvider.tsx, session.ts, csrf.ts}, api/{request.ts, errors.ts, etag.ts, paging.ts}, shell/{Layout.tsx, Nav.tsx, SkipLink.tsx, ErrorBoundary.tsx, LicenseBanner.tsx, RequirePermission.tsx}, routes/{index.ts, legacy.ts}, components/{DataTable.tsx, ConfirmDialog.tsx, FormField.tsx, Text.tsx}, test/{harness.ts, gateway.ts}}`
- Test: `console/src/shell/*.test.tsx`、`console/e2e/shell.spec.ts`、`tests/test_suite/suite/console/pages_shell.rs`

**Interfaces:**
- Consumes: Task 33 的 `GET /ui/v1/config`，P6 的 `POST /auth/v1/local/login`、`POST /auth/v1/logout`、`GET /admin/v1/me`（含 Task 14 的 `permissions` 与 `features`），Task 4 至 7 的约定（`ETag`、`If-Match`、`Idempotency-Key`、游标、`license_required`、`csrf_failed`、429 `Retry-After`），Task 34 的 `pages.json`。
- Produces（TypeScript）:
  - `request<T>(method, path, opts: { body?, ifMatch?: string, idempotencyKey?: string, signal? }): Promise<{ data: T, etag?: string }>`：不安全方法从 `litellm_csrf` cookie 读取并发送 `X-CSRF-Token`，GET 不发；401 触发 `onUnauthorized`；所有错误规范化为 `ApiError { status, code, message, details }`；数据面调用（playground、Aria）一律 `credentials: 'omit'` 并带 `Authorization: Bearer`。
  - `useMe(): { me, can(permission: string): boolean, licensed(feature: string): boolean }`，`<RequirePermission name=…>`，导航由 `routes/index.ts`（来自 `pages.json`）按 `requires` 过滤，登录后落地 `home`（有 `analytics:read`）否则 `chat`（OD-15），`legacy.ts` 从参考源 `legacyPageRoutes.ts` 提取旧书签重定向表。
  - `<LicenseBanner>`：403 `license_required` 时显示 `details.feature_id` 对应文案，页面只提供收窄、禁用、删除操作。
  - `<Text>`：租户可控文本的唯一渲染组件（React 文本节点，永不 `dangerouslySetInnerHTML`）。
  - i18n：`t(key)`，测试环境缺键抛错；`ui-settings.default_language` 决定初始语言；`return_to` 只接受同源路径。

- [ ] **Step 1: 写失败测试**（vitest 加 jsdom，对真实网关进程发真实 HTTP）：
  - `shell::nav_hides_items_without_permission_but_the_server_still_returns_403`（隐藏项对应路由用同一 key 直接调用得 403）。
  - `shell::license_required_403_shows_the_banner_and_only_narrowing_actions`。
  - `shell::tenant_text_renders_as_text_not_markup`（经真实 API 创建名为 `<img src=x onerror=alert(1)>` 的 team，渲染后无 `img` 元素且无脚本执行）。
  - `shell::csrf_header_is_sent_on_unsafe_requests_and_never_on_get`、`shell::data_plane_calls_omit_credentials_and_use_bearer`。
  - `shell::unauthorized_redirects_to_login_with_a_same_origin_return_to`、`shell::off_origin_return_to_is_ignored`。
  - `shell::if_match_comes_from_the_last_etag_and_a_conflict_prompts_a_reload`、`shell::rate_limited_shows_retry_after_and_does_not_retry_unsafe_requests`。
  - `shell::axe_has_no_serious_or_critical_violations_on_the_shell`、`shell::keyboard_navigation_reaches_the_skip_link_nav_and_main`、`shell::focus_returns_to_the_trigger_when_a_dialog_closes`。
  - `shell::missing_i18n_key_fails_the_test`、`shell::legacy_bookmarks_redirect`。
  - Playwright（默认 skip，见 Task 45）：`e2e_shell::cookie_login_sets_csrf_and_survives_reload`、`e2e_shell::csp_violation_count_is_zero`、`e2e_shell::color_contrast_has_no_violations`。
- [ ] **Step 2: 红灯**（`npm run typecheck` 失败）。**Step 3: 实现。** **Step 4: 绿灯** 起网关进程的 Rust 用例 `console_pages::shell::` 调 `run_vitest("shell")` 并断言 `failed == 0` 且每个声明的用例名都在 `names` 中，加 `xtask console-check`。**Step 5: 提交** 两个，`feat(console): api client, auth, csrf and etag handling` 与 `feat(console): permission-driven shell, license banner, i18n and accessibility baseline`。

---

### 页面任务公共约定（Task 37 至 43）

每个页面任务交付 `console/src/pages/<page>/`（组件、数据钩子）、`console/src/pages/<page>/<page>.test.tsx`、`console/e2e/<page>.spec.ts`，并在 `console/pages.json` 填写该页的 `functions`、`requires`、`gated`、`api`、`depends`，在 `console/src/i18n/locales/en.json` 加该页前缀的文案键。每页的 vitest 文件含三个状态用例 `<page>::allowed`（持有权限，全部功能可用）、`<page>::denied`（无权限，导航与按钮不显示，直接调用对应 API 得服务端 403）、`<page>::license_required`（页面有受控能力，即 `gated` 非空时：未授权只允许收窄、禁用、删除并显示 `license_required`，`gated` 为空的页面该用例改为 `<page>::no_license_controls`，断言页面没有任何依赖授权的控件），再加该页 `functions` 里每个功能键一个用例 `<page>::<function>`（来自设计 §8.25.2"用途与功能"逐项核对，要求能力一致，不要求外观一致）。数据一律来自真实网关进程，租户可控文本一律经 `<Text>`，页面用例额外含 `<page>::axe_has_no_serious_or_critical_violations`。Rust 侧每个任务对应一个 `tests/test_suite/suite/console/pages_<batch>.rs`，起 `ServerProcess` 加种子数据（每种角色一个主体，未授权与已授权两种 license 状态），调用 `run_vitest("pages/<batch>")`，断言 `failed == 0` 且 `pages.json` 里该批每个功能键都有同名用例通过。依赖其他阶段 API 的页面在 `depends` 标注，该阶段未合入时对应功能用例按 Task 0 入口矩阵顺延，其余照常。

### Task 37: 顶层页面与 change-password（设计 §8.25.2 A，14 个页面加 `change-password`）

**拆分（修订）。** 37a（login、onboarding、change-password、connect、model_hub、model_hub_table、moyai，7 页）与 37b（chat 与 chat/api-keys、usage、models、integrations、logs、credentials，7 页），各自 `pages_top_{a,b}.rs`、一个提交。

**Files:** `console/src/pages/{login, onboarding, chat, chat_api_keys, chat_usage, chat_models, chat_integrations, chat_logs, chat_credentials, connect, mcp_oauth_callback, model_hub, model_hub_table, moyai, change-password}/`、`console/e2e/*`、`tests/test_suite/suite/console/pages_top.rs`

**Interfaces:**
- Consumes: Task 33 的 `ui/v1/config`，P6 的 `/auth/v1/*`、`POST /admin/v1/bootstrap`、`/onboarding/{get_token,claim_token}`（OD-10），Task 15 的 `POST me/invitations/accept`，Task 13b 的 `POST /me/playground-keys` 与 key 资源，Task 14 的 `me/provider-connections`、`me/mcp-servers`，Task 24 的 `spend`，Task 13b 的 `budget-balances`，Task 30 的 `request-logs?user_id=me`，P7 的 `me/mcp-*` 与 §8.10.12 的 `/authorize/flow`、`/callback`，P9 的公开目录（`/public/model_hub*`），数据面 `GET /v1/models`、`POST /v1/chat/completions`、`/v1/responses`、`/mcp`。

| 页面 | 功能键（`<page>::<function>`） | `requires` | `gated` | `depends` |
|---|---|---|---|---|
| `login` | `local_login`、`sso_redirect`、`bootstrap_wizard`、`login_error_codes` | 无 | `saml_sso`、`org_idp` | P6 |
| `onboarding` | `get_token_and_set_password`、`existing_account_accept`、`sso_link_for_enforced_org` | 无 | 无 | P6 |
| `chat` | `model_select`、`multi_turn_stream`、`mcp_attach`、`attachments`、`playground_key_in_memory_only` | `inference` 类会话 | 无 | P7 |
| `chat/api-keys` | `list`、`create`、`revoke` | `keys:read` 自己 | 无 | 无 |
| `chat/usage` | `my_usage`、`budget_remaining` | 自己 | 无 | 无 |
| `chat/models` | `models_with_price_and_context` | 自己 | 无 | 无 |
| `chat/integrations` | `setup_instructions`、`one_click_key_with_integration_prefix` | `keys:write` 自己 | 无 | 无 |
| `chat/logs` | `my_request_logs` | `request_logs:read` 自己 | 无 | 无 |
| `chat/credentials` | `list_connections`、`start_device_flow`、`poll_states`、`disconnect` | 自己 | 无 | P5 |
| `connect` | `pick_server`、`per_server_oauth_or_byok`、`client_config` | 自己 | 无 | P7 |
| `model_hub`、`model_hub_table` | `public_catalog_cards`、`table_view`、`works_without_login_when_enabled` | 无 | 无 | P9 |
| `moyai` | `not_applicable_notice`（OD-14；[用户裁定 2026-12-06：ruling 96] 静态不适用提示，不调用 API，原 `flag_gated_connect_code`） | 无 | 无 | A.4 |
| `change-password` | `change_password` | 已登录 | 无 | P6 |

- [ ] **Step 1: 写失败测试**（含公共约定的三态与功能键用例，另有）：`pages_top::onboarding_uses_the_p6_routes_not_a_second_set`（OD-10）、`pages_top::chat_never_uses_the_session_cookie_for_inference`、`pages_top::playground_key_is_never_written_to_browser_storage`。
- [ ] **Step 2 至 5:** 红灯、实现、绿灯（`console_pages::top::`）、提交 `feat(console): top-level pages and change password`。

---

### Task 38: 身份与租户页面：api-keys、access-groups、budgets、organizations、projects、tag-management、teams、users

**拆分（修订）。** 38a（api-keys、access-groups、budgets）、38b（organizations、projects、tag-management）、38c（teams、users），各自 `pages_tenancy_{a,b,c}.rs`、一个提交。`teams` 页不含"team 元数据 schema"功能键（OD-22，保持不适用）。api-keys 页的"object 权限"经 Task 13 的 `policies`、`allowed_prompts`、`allowed_plugins`、`allowed_search_tools`、`allowed_harnesses` 字段完成。

**Files:** `console/src/pages/{api-keys, access-groups, budgets, organizations, projects, tag-management, teams, users}/`、`console/e2e/*`、`tests/test_suite/suite/console/pages_tenancy.rs`

**Interfaces:**
- Consumes: Task 11、12、13、13b、15 的资源，Task 24 的 `spend`，P8 的 team 级集成选择器，`meta/roles`，选择器用 `?q=` 与 `fields=`。

| 页面 | 功能键 | `gated` |
|---|---|---|
| `api-keys` | `list_filter_search`、`create_incl_service_account_and_agent_key`、`edit_models_tags_limits_object_permissions`、`rotate_claim_block_unblock_revoke`、`bulk_update`、`period_spend`、`reset_spend_via_adjustment` | `scoped_guardrails`、`scoped_callbacks` |
| `access-groups` | `crud`、`grant_to_org_team_key`、`group_budget` | 无 |
| `budgets` | `template_crud`、`referrers_update_together` | 无 |
| `organizations` | `crud`、`members_add_remove_role`、`models_limits_object_permissions`、`teams_under_org` | 无 |
| `projects` | `crud`、`project_keys`、`model_quota` | `projects` |
| `tag-management` | `crud`、`tag_usage` | 无 |
| `teams` | `crud`、`members_incl_bulk`、`member_permissions_read_only`、`member_budget_adjustment`、`models_and_aliases`、`team_callbacks`、`default_team_settings`、`joinable_teams`、`team_keys`、`spend_by_member`、`deleted_teams_view` | `scoped_callbacks` |
| `users` | `crud`、`bulk_create_and_update`、`roles`、`invite_and_resend`、`default_user_settings`、`user_detail`、`max_users_limit_message` | 无（`max_users` 为 limit） |

- [ ] **Step 1: 写失败测试**：公共约定的全部用例，另有 `pages_tenancy::keys_page_shows_the_secret_once_and_never_after_reload`、`pages_tenancy::org_admin_does_not_see_other_orgs_in_any_selector`、`pages_tenancy::stale_version_conflict_prompts_reload_on_every_edit_form`（表驱动遍历本批全部编辑表单）。
- [ ] **Step 2 至 5:** 红灯、实现、绿灯（`console_pages::tenancy::`）、提交 `feat(console): identity and tenancy pages`。

---

### Task 39: admin-panel 页面

**Files:** `console/src/pages/admin-panel/{SsoTab, SecurityTab, ScimTab, UiSettingsTab, LogSettingsTab, SecretBackendsTab, UiPluginsTab, WebsearchTab}.tsx`、`console/e2e/admin-panel.spec.ts`、`tests/test_suite/suite/console/pages_admin_panel.rs`

**Interfaces:**
- Consumes: P6 的 `identity-providers`（含 `role-mappings`、`scim-tokens`、`scim-guard`）、`org-email-domains`、`platform-settings/auth`，Task 6 的自锁确认，Task 33 的 `ui-settings` 与 `settings/request-logging`、`settings/websearch-interception`，Task 22 的 `system/secret-backends`，P9 的 `ui-plugins`。

| 页签 | 功能键 | `gated` |
|---|---|---|
| SSO | `idp_crud_and_test`、`group_to_role_mapping`、`org_email_domains` | `saml_sso`、`org_idp` |
| 安全 | `platform_ip_allowlist_with_lockout_confirmation`、`login_throttle_and_password_policy`、`session_limits` | `scoped_ip_allowlist` |
| SCIM | `scim_tokens_shown_once`、`scim_guard_approve_reset` | `scim` |
| UI 设置 | `nav_visibility_and_page_access`、`user_banner`、`default_language` | `ui_customization` |
| 日志设置 | `body_mode_retention_redaction`、`org_and_team_overrides_only_tighten` | 无 |
| Vault 与 CyberArk | `read_only_status_and_test` | 无 |
| UI 插件 | `plugin_list_and_enable` | P9 |
| Web Search Interception | `settings_read_write` | 无 |

- [ ] **Step 1: 写失败测试**：公共约定用例（`gated` 非空，`license_required` 状态逐页签断言），另有 `pages_admin_panel::allowlist_write_excluding_the_current_ip_shows_the_lockout_warning_and_needs_confirmation`、`pages_admin_panel::scim_token_plaintext_is_shown_once_and_not_after_reload`、`pages_admin_panel::secret_values_never_render_in_any_tab`。
- [ ] **Step 2 至 5:** 红灯、实现、绿灯（`console_pages::admin_panel::`）、提交 `feat(console): admin panel`。

---

### Task 40: 模型、路由与计价页面：models-and-endpoints、router-settings、cost-tracking、caching、api-reference、transform-request

**Files:** `console/src/pages/{models-and-endpoints, router-settings, cost-tracking, caching, api-reference, transform-request}/`、`console/e2e/*`、`tests/test_suite/suite/console/pages_models.rs`

**Interfaces:**
- Consumes: Task 17、18、19、20、21、22、23 的资源，`GET /admin/v1/openapi.json` 与 `GET /v1/openapi.json`，数据面 `POST /v1/utils/transform_request`（playground key，`transform_debug` 能力），P9 的 `router-profiles`，Task 33 的 `settings/pricing`。

| 页面 | 功能键 | `gated` | `depends` |
|---|---|---|---|
| `models-and-endpoints` | `group_and_deployment_crud_enable_disable`、`credentials_without_payload_readback`、`health_manual_latest_history`、`test_connection`、`catalog_source_and_reload`、`per_group_routing_policy_and_fallbacks`、`smart_router_config_test_validate`、`passthrough_endpoints`、`team_model_aliases`、`access_group_assignment`、`k8s_pods_poll_every_10s`、`per_model_spend` | `auto_router`、`passthrough_route_acl` | P9 |
| `router-settings` | `global_defaults`、`fields_schema` | 无 | 无 |
| `cost-tracking` | `margin_and_discount`、`block_unpriced_models_switch`、`cost_estimator`、`price_overrides`、`catalog_versions_activate_rollback` | 无 | 无 |
| `caching` | `per_group_ttl_and_switch`、`hit_rate`、`flush_namespace`、`redis_status` | 无 | 无 |
| `api-reference` | `admin_and_data_plane_documents` | 无 | 无 |
| `transform-request` | `preview_transformed_request_with_redacted_credentials` | 无 | P4 |

- [ ] **Step 1: 写失败测试**：公共约定用例，另有 `pages_models::credential_payload_never_renders`、`pages_models::org_admin_sees_only_private_groups_and_global_read_only`、`pages_models::api_reference_renders_documents_as_text_with_no_remote_assets`。
- [ ] **Step 2 至 5:** 红灯、实现、绿灯（`console_pages::models::`）、提交 `feat(console): model, routing and pricing pages`。

---

### Task 41: 用量、日志与分析页面：home、usage、model-insights、logs、cost-optimization、guardrails-monitor、tool-policies、lens

**拆分（修订）。** 41a（home、usage、model-insights）、41b（logs、cost-optimization）、41c（guardrails-monitor、tool-policies、lens），各自 `pages_usage_{a,b,c}.rs`、一个提交。`lens` 页按 trace_id 与 session 浏览，消费 P9 Task 53b 的 `/v1/traces*`（PG 实现见 Task 30 的 `traces::` 用例），不在 P10 另建 trace 读取路由。

**Files:** `console/src/pages/{home, usage, model-insights, logs, cost-optimization, guardrails-monitor, tool-policies, lens}/`、`console/e2e/*`、`tests/test_suite/suite/console/pages_usage.rs`

**Interfaces:**
- Consumes: Task 24、25、26、30、31 的资源，Task 5b 的 `audit-logs`，Task 33 的 `settings/observability.trace_url_template`，P7 的 `tools`，P8 的 guardrail 分析，P9 的压缩插件与 `router-profiles` 基准与 shadow eval，随 console 打包的 release notes（不访问外网）。

| 页面 | 功能键 | `gated` | `depends` |
|---|---|---|---|
| `home` | `overview_cards`、`recent_requests`、`bundled_release_notes_without_network` | 无 | 无 |
| `usage` | `cost_models_keys_users_mcp_endpoints_errors_tabs`、`entity_views_team_org_tag_customer_agent`、`user_agent_analytics`、`subscription_accounts`、`export_with_progress` | 无 | P9 |
| `model-insights` | `daily_weekly_share_and_change` | 无 | 无 |
| `logs` | `request_logs_filter_detail_session_body_permission`、`audit_logs`、`deleted_keys`、`deleted_teams`、`sampled_data_notice` | 无 | 无 |
| `cost-optimization` | `usage_tab`、`prompt_caching_leaks`、`prompt_compression`、`router_benchmarks`、`shadow_eval` | `auto_router` | P9 |
| `guardrails-monitor` | `overview`、`detail_and_distribution`、`log_drilldown`、`evaluation_settings`、`compliance_checks` | 无 | P8、P9 |
| `tool-policies` | `registry_and_default_policy`、`per_key_team_overrides`、`detail_logs_and_spend` | 无 | P7 |
| `lens` | `basic_trace_browser_by_trace_id_and_session`、`jump_to_own_otel_backend_via_template` | 无 | 无 |

- [ ] **Step 1: 写失败测试**：公共约定用例，另有 `pages_usage::request_body_viewer_requires_the_read_body_permission_and_renders_as_text`（无权限时按钮不显示，直接调用得 403，有权限时正文含 `<script>` 仍渲染为文本）、`pages_usage::money_comes_only_from_spend_endpoints`（请求日志列表里的 `cost_display` 标注为展示值且不参与任何汇总）、`pages_usage::windows_longer_than_the_api_cap_are_blocked_in_the_form`、`pages_usage::sampled_rows_show_the_sampled_data_notice`。
- [ ] **Step 2 至 5:** 红灯、实现、绿灯（`console_pages::usage::`）、提交 `feat(console): usage, logs and analytics pages`。

---

### Task 42: 集成、guardrail、策略、prompt、MCP 与向量库页面：logging-and-alerts、guardrails、policies、prompts、mcp-servers、vector-stores

**拆分（修订）。** 42a（logging-and-alerts、guardrails，依赖 P8）、42b（policies、prompts，依赖 P9）、42c（mcp-servers、vector-stores，依赖 P7、P9），各自 `pages_integrations_{a,b,c}.rs`、一个提交。

**Files:** `console/src/pages/{logging-and-alerts, guardrails, policies, prompts, mcp-servers, vector-stores}/`、`console/e2e/*`、`tests/test_suite/suite/console/pages_integrations.rs`

**Interfaces:**
- Consumes: P8 的 `integrations`、`exports`、`alert-*`、`email-event-settings`、`guardrails*`、`content-filter-lists`、`integration-kinds`（表单由 schema 驱动），P9 的 `policies`、`policy-attachments`、`policy-templates`、`prompts`，P7 的 `mcp-*`、`mcp-catalog/*`，向量库注册表（§8.11.7 `vector_stores:write`，P9）。

| 页面 | 功能键 | `gated` | `depends` |
|---|---|---|---|
| `logging-and-alerts` | `callback_instances_crud_and_test`、`finops_exports`、`alert_type_routes`、`alert_settings_thresholds_dedup_silence`、`email_event_settings`、`ms_teams`、`service_connectivity_test` | `scoped_callbacks`、`callback.gcs_bucket`、`callback.azure_blob`、`callback.gcs_pubsub`、`alert.pagerduty`、`alert.email_sendgrid`、`alert.email_resend`、`email_branding` | P8 |
| `guardrails` | `instance_crud`、`provider_param_schema`、`test_apply`、`cel_rule_test`、`blocked_words_validate`、`submissions_approve_reject`、`realtime_test` | `scoped_guardrails` | P8 |
| `policies` | `policy_versions_draft_publish_archive`、`attachments_and_impact_estimate`、`resolve_and_pipeline_test`、`templates_enrich_suggest_test` | 无 | P9 |
| `prompts` | `crud_versions_environments`、`dotprompt_convert`、`external_source_sync_status` | 无 | P9 |
| `mcp-servers` | `server_crud_import_discover_openapi`、`health_status`、`submissions_and_toolsets`、`sessions_list_terminate`、`user_credentials_and_variables`、`semantic_filter_and_tool_search_settings`、`tool_test_list_call`、`gateway_egress_ip`、`make_public` | 无 | P7 |
| `vector-stores` | `register_create_edit_delete`、`rag_ingest`、`retrieval_test`、`credentials_selector` | 无 | P9 |

- [ ] **Step 1: 写失败测试**：公共约定用例，另有 `pages_integrations::destination_and_vendor_secrets_never_render_or_reload`、`pages_integrations::forms_are_generated_from_the_integration_kinds_schema_and_show_field_paths_on_422`、`pages_integrations::unlicensed_sinks_offer_only_narrow_disable_delete`。
- [ ] **Step 2 至 5:** 红灯、实现、绿灯（`console_pages::integrations::`）、提交 `feat(console): integration, guardrail, policy, prompt, mcp and vector store pages`。

---

### Task 43: 平台功能页面：agents、memory、skills、workflows、search-tools、model-hub-table、telemetry、ui-theme、playground

**拆分（修订）。** 43a（agents、memory、skills）、43b（workflows、search-tools、model-hub-table）、43c（telemetry、ui-theme、playground），各自一个 Rust 文件 `pages_platform_{a,b,c}.rs`、一个提交，页面表与公共约定不变，`pages.json` 的 `functions` 由各子任务填写。

**Files:** `console/src/pages/{agents, memory, skills, workflows, search-tools, model-hub-table, telemetry, ui-theme, playground}/`、`console/e2e/*`、`tests/test_suite/suite/console/pages_platform.rs`

**Interfaces:**
- Consumes: P9 的 `agents`、`memories`、`claude-code-plugins`、`skills`、`workflows/runs`、`search-tools`、`/public/*`，Task 33 的 `ui-settings` 与 logo、favicon、`hub-settings`，Task 17 的 `model-groups/{id}/visibility`，Task 13b 的 `me/playground-keys`，数据面 `/v1/{chat/completions,responses,messages,images/*,audio/*,embeddings,realtime}`、`/v1/mcp-rest/tools/*`，`POST policies/test-pipeline`、`POST guardrails/{id}/test`。

| 页面 | 功能键 | `gated` | `depends` |
|---|---|---|---|
| `agents` | `registry_crud`、`agent_card_discovery`、`identity_providers`、`kill_switch`、`make_public`、`agent_keys`、`agent_spend` | 无 | P9 |
| `memory` | `list_edit_delete_by_user_and_team` | 无 | P9 |
| `skills` | `plugin_marketplace_register_toggle_delete`、`hosted_skills` | 无 | P9 |
| `workflows` | `runs_list_detail_events_messages` | 无 | P9 |
| `search-tools` | `crud`、`providers_list`、`connection_test` | 无 | P9 |
| `model-hub-table` | `visibility_toggles_for_groups_agents_servers`、`useful_links_and_intro`、`claude_code_plugin_toggle` | 无 | P9 |
| `telemetry` | `not_applicable_notice`（OD-14；[用户裁定 2026-12-06：ruling 96] 静态不适用提示，不调用 API，原 `flag_gated_switch_and_report_preview`） | 无 | A.4 |
| `ui-theme` | `theme_color_logo_favicon` | `ui_customization` | 无 |
| `playground` | `chat_compare_agent_builder_compliance_systemone`、`endpoint_matrix_chat_responses_messages_images_audio_embeddings_realtime`、`attach_mcp_vector_guardrail_policy` | 无 | P4、P8、P9 |

- [ ] **Step 1: 写失败测试**：公共约定用例，另有 `pages_platform::playground_uses_a_short_lived_key_and_never_the_session_cookie`、`pages_platform::ui_theme_upload_rejects_svg_and_oversize_with_the_server_error_shown`、`pages_platform::telemetry_and_moyai_nav_hidden_unless_flags_are_on`。
- [ ] **Step 2 至 5:** 红灯、实现、绿灯（`console_pages::platform::`）、提交 `feat(console): platform feature pages`。

---

### Task 44: Aria 管理助手（§8.25.2 D，P0-R R1-c N4）

**Files:** `console/src/aria/{Aria.tsx, agent.ts, operations.ts, toolResults.ts, useDisableAria.ts}`、`console/e2e/aria.spec.ts`、`tests/test_suite/suite/console/aria.rs`

**Interfaces:**
- Consumes: Task 13b 的 `POST /me/playground-keys`，数据面 `GET /v1/models` 与 `POST /v1/chat/completions`，`spend`、`analytics/*`、`request-logs`（只读问答），`keys`、`teams`、`users`、`budget-adjustments`（管理模式），`GET /me` 的 `features.console_admin_assistant`（`FeatureId::ConsoleAdminAssistant`）。
- Produces: 纯前端，不新增后端接口。只读用量问答对所有 console 角色开放，管理（变更）模式由 `console_admin_assistant` 门控，每次变更先弹确认卡，用户确认后才以 console 会话执行一次 `/admin/v1` 调用（与直接调用相同的 RBAC 与审计），未授权时退回只读。助手的推理请求携带 playground 短期 key，`credentials: 'omit'`。默认模型从调用者可见模型中选，可由用户切换，快捷键 Meta 或 Ctrl 加 J，每用户可在浏览器本地关闭。

- [ ] **Step 1: 写失败测试**：
  - `aria::read_only_questions_work_for_every_console_role`（只读工具结果受调用者 RBAC 限制）。
  - `aria::mutation_requires_a_confirm_card_and_cancel_executes_nothing`、`aria::confirm_executes_exactly_one_admin_call_with_session_and_csrf`（真实网关里出现一条审计）。
  - `aria::unlicensed_console_admin_assistant_falls_back_to_read_only`。
  - `aria::mutation_without_write_permission_is_rejected_by_the_server_and_the_card_shows_the_error`。
  - `aria::inference_request_carries_the_playground_key_and_no_cookie`、`aria::playground_key_stays_in_memory_only`（`localStorage`、`sessionStorage`、IndexedDB 均无）。
  - `aria::tool_results_and_model_text_render_as_text_not_markup`。
  - `aria::default_model_comes_from_visible_models_and_can_be_switched`、`aria::shortcut_opens_and_local_disable_is_per_user`。
  - `aria::axe_has_no_serious_or_critical_violations`。
- [ ] **Step 2 至 5:** 红灯、实现、绿灯（`console_pages::aria::`）、提交 `feat(console): aria admin assistant`。

---

### Task 45: Playwright 端到端 harness 与默认 skip 登记（§8.25.3，D13，OD-9）

**Files:**
- Create: `console/e2e/{playwright.config.ts, support/{gateway.ts, login.ts}}`、`tests/test_suite/suite/console/e2e.rs`
- Modify: `tests/test_suite/src/console.rs`（`playwright_available()`）、`tests/test_suite/ENVIRONMENT.md`（新增 `LITELLM_TEST_BROWSER` 一行与浏览器安装说明）、`console/package.json` 与 `console/package-lock.json`（用户确认后才加入 `@playwright/test`（版本取最新稳定且发布不少于 2 周，钉死）与 `test:e2e` 脚本，更新 `xtask console-check` 的允许清单）
- Test: `tests/test_suite/suite/console/e2e.rs`

**Interfaces:**
- Consumes: Task 36 至 44 的各 `e2e/<page>.spec.ts`，`litellm_test_suite::live::{mode, evaluate, skip_log}`。
- Produces: `litellm_test_suite::console::playwright_available() -> Result<(), Vec<&'static str>>`（缺项名：`LITELLM_TEST_BROWSER`、`playwright_browsers`、`node`、`npm`），Rust 用例 `console_e2e::<batch>`（`shell`、`top`、`tenancy`、`admin_panel`、`models`、`usage`、`integrations`、`platform`、`aria`，每批一个），缺项时经 `evaluate` 跳过并写 `skipped.tsv`，`release` 与 `record` 模式下失败。另有跨页用例 `console_e2e::session_flow_with_real_cookies`（登录、CSRF、一次写入、登出）、`console_e2e::csp_has_zero_violations_on_every_route`（遍历 `pages.json` 全部路由）、`console_e2e::color_contrast_and_focus_visibility`（OD-9 中 jsdom 不能检查的部分）、`console_e2e::three_states_for_every_page`（对每个页面的 `<page>.spec.ts` 的有权限、无权限、未授权 license 三态）。

- [ ] **Step 1: 写失败测试**：`console_e2e::*` 全部用例（缺浏览器时的行为本身也被测：`console_e2e::missing_browser_skips_in_local_mode_and_fails_in_release_mode`）。
- [ ] **Step 2: 红灯。**
- [ ] **Step 3: 询问用户。** 向用户说明 `npx playwright install chromium` 会下载浏览器二进制到用户目录，**需用户确认后才安装**。未获确认时本任务只交付 spec、runner 与 skip 登记，不安装任何东西。
- [ ] **Step 4: 绿灯** `console_e2e::`（无浏览器时为 skip，登记欠账：每批一行 `missing: LITELLM_TEST_BROWSER,playwright_browsers`；有浏览器时全部通过）。**Step 5: 提交** `test(console): playwright harness with default skip for missing browsers`。

---

## Part E：装配、对等表与收尾

### Task 46: 服务端装配：admin 路由、console、请求日志写入器、任务与配置段（§8.12、§4.1，D1、D20）

**Files:**
- Create: `crates/server/src/{admin_wiring.rs, request_log_wiring.rs}`
- Modify: `crates/server/src/{startup.rs, config.rs, cli.rs}`、`crates/server/Cargo.toml`
- Test: `tests/test_suite/suite/server/p10_wiring.rs`；Modify: `suite/server/mod.rs`

**Interfaces:**
- Consumes: 本阶段全部路由模块与用例，P6 Task 31 的 `identity_wiring.rs`，P7 Task 40、P8 Task 70 的装配（Task 46 在它们之后），`Role::{All, DataPlane, Admin}`，`app::jobs::JobScheduler`，Task 3 的 `RbacCapabilities`。
- Produces:
  - 引导配置：`[admin.rate_limit]`（`read_per_min`、`write_per_min`、`expensive_per_min`）、`[admin.limits]`（`bulk_max_items`、`export_max_rows`）、`[console]`（`enabled`、`root_redirect`）、`[request_log]`（`queue_capacity`、`batch_interval`、`batch_rows`、`rollup_interval`、`write_retries`、`statement_timeout`）、`[postgres.pools] logging`、`[system] egress_ips`，`check-config` 校验，坏值以退出码 2 失败且只报键路径。
  - `Role::All` 与 `Role::Admin` 挂 `admin::router` 与控制台，`Role::DataPlane` 不挂（`/admin/v1` 与 `/ui` 为 404）；请求日志写入器在 `Role::All | Role::DataPlane` 启动，SIGTERM 排空后在 `shutdown_grace` 内刷新；注册 `request_log_partitions`、`request_log_retention`、`request_log_short_retention`、`request_log_erasure`、`spend_export`、`spend_export_cleanup`；`RbacCapabilities` 取代 `PlatformCapabilities` 装配到 `PipelineServices`；`DeploymentProbe` 装配到 P3 探活；`STARTUP_STEPS` 序列不变。

- [x] **Step 1: 写失败测试**（`ServerProcess`）：
  - `p10_wiring::admin_and_console_routes_exist_for_all_and_admin_roles_and_are_absent_for_data_plane`。
  - `p10_wiring::console_toggle_off_removes_ui_routes_but_keeps_the_admin_api`。
  - `p10_wiring::startup_steps_unchanged_and_p10_jobs_registered`（`job_runs` 出现六个任务且有 leader）。
  - `p10_wiring::request_log_writer_runs_on_data_plane_roles_and_flushes_on_sigterm_within_grace`。
  - `p10_wiring::full_request_step_order_with_request_log_enqueue`（路线图 Review Focus：完整请求步骤顺序测试，第 10 步入队不改变其他步骤的顺序与失败语义）。
  - `p10_wiring::bad_p10_config_exits_2_with_key_paths_only`。
  - `p10_wiring::rbac_capabilities_replace_the_platform_table`（**D28 改写**：team 与 key 没有 `capabilities` 列，测试改为 `app::inference::controls::rbac_capabilities_replace_the_platform_table`，钉住"平台表是每个 principal 的基线"的形态；原文"team 的 `capabilities` 含 `deployment_pin` 时该 team 的 key 可钉 deployment"不写）。
  - `p10_wiring::admin_throttle_and_idempotency_work_across_two_instances`（计数与幂等记录跨实例共享）。
  - `p10_wiring::openapi_subcommand_prints_the_document_without_starting_the_server`、`p10_wiring::split_roles_serve_console_and_data_plane_with_cross_origin_playground_call`（D12b）。
- [x] **Step 2: 红灯。** **Step 3: 实现**，`cargo build --profile release-fast -p litellm-server`。**Step 4: 绿灯** `server::p10_wiring::`。**Step 5: 提交** `feat(server): wire admin api, console, request log writer and p10 jobs`。

---

### Task 46b: PITR 带外维护开关与账本幂等导入（P12 OD-4 方案 B，**[设计方决定]**，设计 §8.7、§13.1），app 与 infra 部分不依赖 P6，HTTP 部分依赖 P6 Task 29 落地

**Files:**
- Create: `crates/app/src/admin/billing_import.rs`、`crates/api-http/src/admin/billing_import.rs`、`crates/infra-postgres/src/admin/billing_import.rs`
- Modify: `crates/app/src/ops/readiness.rs`（`ReadyStatus::Maintenance`）、`crates/app/src/admission/mod.rs`（`AdmissionFailure::Maintenance`）、`crates/api-http/src/error.rs`（映射 503 `maintenance`）、`crates/server/src/{config.rs, cli.rs, startup.rs}`、`crates/api-http/src/ops.rs`
- Test: `tests/test_suite/suite/app/admin/billing_import.rs`、`suite/server/p10_maintenance.rs`、`suite/http_admin/billing_import.rs`

**Interfaces:**
- Consumes: `app::ops::readiness::{ReadyStatus, ReadinessHandle}`、`app::admission::AdmissionFailure`、`ports::billing::BillingRepo`（`billing_operations` 与 `spend_events` 的幂等 upsert 由本任务在仓储新增 `import_operation` 与 `import_spend_event`，键为原 `operation_id`、`event_id`）、Task 5 的幂等。
- Produces:
  - 引导配置 `billing.maintenance`（默认 `false`）。为真时数据面拒绝新的计费调用（503 `maintenance`，不创建 operation）并暂停 billing 恢复重放，`/health/ready` 的 `status` 暴露 `maintenance`（就绪为 not ready，供编排系统摘流），推理以外的管理面照常。
  - `app::admin::billing_import::BillingImport::{import(actor, batch: Vec<ImportedOperation>) -> Vec<ImportItemResult>}`：只在维护模式下执行，权限只有 `platform_admin`（`billing:import`，Task 3 新增动作 `ImportBilling`；**执行期裁定 D24：原文写 `billing_admin`，与设计 §8.11.8 与 `domain::authz` 不符，更正为 platform_admin，`billing_admin` 为 403**），按原 `operation_id` 与 `event_id` 幂等，已存在且内容相同为 `AlreadyImported`，同键内容不同为 `Conflict`（不覆盖），每项独立事务并写审计 `billing.import`，不重放已结算金额到预算账户之外的任何地方（预算账户 settled 由导入的 `spend_events` 同事务累加，与 rollup 一致）。
  - `POST /admin/v1/billing-imports`（必须带幂等键，`platform_admin`，每批不超过 `[admin.limits] bulk_max_items`）与 `litellm-server billing-import --file <jsonl> --actor <platform_admin 邮箱>`（直接调用同一用例，actor 必须是库中 active 的 `platform_admin` 用户，非维护模式拒绝；D24）。P11 的 `litellm` CLI 只包装该 HTTP 路由。

- [x] **Step 1: 写失败测试**：
  - `p10_maintenance::maintenance_true_refuses_new_billable_calls_with_503_and_creates_no_operation`、`p10_maintenance::ready_endpoint_reports_maintenance_and_not_ready`、`p10_maintenance::billing_recovery_replay_is_paused_in_maintenance`、`p10_maintenance::leaving_maintenance_resumes_admission`。
  - `billing_import::import_is_idempotent_by_operation_and_event_id`、`billing_import::same_id_with_different_content_is_conflict_and_not_overwritten`、`billing_import::refused_outside_maintenance_mode`、`billing_import::only_platform_admin_may_import`（billing_admin、platform_viewer、org_admin、team_admin、member 为 403；D24，原名 `only_billing_admin_may_import`）、`billing_import::imported_events_update_accounts_and_rollups_consistently`（与结算路径同一累加）、`billing_import::each_item_is_audited_and_requires_idempotency_key_over_http`、`billing_import::cli_requires_an_active_platform_admin_actor`（D24，原名含 `billing_admin`）。
- P12 Task 36 的验收依赖本任务（维护开关与幂等导入）。
- [x] **Step 2: 红灯。** **Step 3: 实现**，`xtask sqlx-prepare`。**Step 4: 绿灯** `app::admin::billing_import::`、`server::p10_maintenance::`、`http_admin::billing_import::`（后者待 P6 合入）。**Step 5: 提交** 两个，`feat(billing): maintenance mode for out-of-band restores` 与 `feat(billing): idempotent ledger import for billing admins`。

---

### Task 47: 对等表、设计与路线图回写、ADR（不编译）

**Files:**
- Modify: `docs/superpowers/specs/2026-10-31-rust-rewrite-design.md`（`[实现期回写]` 段）、`docs/superpowers/plans/2026-11-01-rust-rewrite-roadmap.md`（P10 节与 live 欠账表）、本计划"入口核对结论"与"审查结论"
- Create: `docs/adrs/adr_046_request_log_best_effort.md`（设计 ADR-040，P10 从 `adr_046` 起编号）

**Interfaces:**
- Consumes: 全部任务的结论与 `fixtures/admin/parity/*.toml`。
- Produces: 设计回写项（逐条标 [设计方决定] 并指向任务）。设计 §9 `settings` 键为 `(namespace, owner_org, owner_team)`（D18）。设计 §8.11.1 `invitations` 增 `POST /me/invitations/accept` 与 `POST /invitations/{id}/resend`（OD-5）。设计 §8.25.2 `onboarding` 页的实际路由（OD-10）。设计 §8.26.5 的 `client_kind` 分类表（Task 27）。设计 §8.23.18 末句"seed 管理的组"在 P1 D27 之后无对象（OD-20）。设计 §8.11.2 `teams` 的 `joinable` 与 `member-permissions` 语义（OD-18、OD-19）。设计 §8.11.8 `system/egress-ips` 的来源（OD-21）。设计 §8.12 `[inference] capabilities` 与 key、team 的 `capabilities` 列（OD-17）。附录 A.2 管理各组的行状态只把有 test_suite 用例 id 的行改为"已验收"，其余保持"实现中"。附录 A.3.11 每个页面行状态同理，Playwright 未运行的页面保持"实现中"并列欠账。路线图 P10 节回写范围调整（本计划"阶段边界"表）与 live 欠账行。

> **状态（2026-12-02）**：Step 1、2 已完成（设计 §8.11 收尾回写段与各行、§8.26.4、§8.26.5、§8.23.18、§8.25.2、§9、§14；计划 D21 至 D28 与对照表；路线图 P10 节与 live 表；`docs/adrs/adr_046_request_log_best_effort.md`）。Step 3 的人工清单即"P10 收尾记录"一节。附录 A 行状态保持"实现中"，见该节开头。Step 4 随本批文档提交。

- [x] **Step 1: 逐条回写**，每条带任务号与用例 id。**Step 2: 写 ADR**（背景为设计 §8.26.3 的"尽力而为不走 outbox"，决定、后果、被否决的方案：写进业务事务、走 outbox）。**Step 3: 核对**：脚本化对照（`xtask parity` 在 P12 才落地，本任务用人工清单）。**Step 4: 提交** `docs: write back p10 design decisions and request log adr`。

---

### Task 48: 阶段收尾验证（§11，Review Focus 全部）

**Files:**
- Create: `tests/test_suite/suite/p10_closure.rs`；Modify: `suite/main.rs`

**Interfaces:**
- Consumes: 全部任务产物，`fixtures/admin/{parity, samples}/*.toml`，`console/pages.json`，`openapi` 文档。
- Produces（聚合测试，各自读取 fixture 与文档）:
  - `p10_closure::admin_parity_every_group_row_has_exactly_one_entry_and_route_rows_exist_in_openapi`（D17：g26、g27、g28、g29、g32、g33、g34、g35、g38、g42、g48、g49、g50 各组的行集合与设计附录逐行相等）。
  - `p10_closure::every_write_route_writes_one_audit_row`（由 `samples/*.toml` 驱动，对 OpenAPI 全部写路由各发一次样例请求）。
  - `p10_closure::secret_canary_never_appears_in_any_response_audit_log_or_request_log`（Review Focus 6 的遍历）。
  - `p10_closure::every_admin_route_requires_authentication_except_the_public_list`、`p10_closure::every_admin_route_uses_admin_caller`（静态读取 `crates/api-http/src/admin` 源码，除 P6 公共面外无自建凭证提取）。
  - `p10_closure::every_list_route_refuses_a_limit_outside_its_range_and_uses_opaque_cursors`（2026-12-05 回写：上限外的 `limit` 拒绝，不再截到上限）。
  - `p10_closure::money_comes_only_from_spend_tables`（静态）。
  - `p10_closure::console_pages_matrix_is_complete`（`pages.json` 的 52 个页面各有 vitest 文件、e2e spec 文件，功能键与测试名一一对应，页面名集合等于设计 A.3.11）。
  - `p10_closure::single_api_authenticator_still_holds`（P6 R-9 扫描覆盖 `crates/api-http/src/admin`）。
  - `p10_closure::no_python_in_console_build_or_tests`。

> **状态（2026-12-02）**：文档部分（每任务状态、未提供的控制台功能键、live 欠账指向、parity 状态、最终数字占位行）已写入本计划末尾"P10 收尾记录"。代码部分未做：`p10_closure.rs` 与九个聚合用例、`fixtures/admin/samples`、Step 4 的全量数字（协调者在集成检查点后填占位行）、Step 4b（依赖 P12 Task 5，顺延）。

- [ ] **Step 1: 写失败测试。** **Step 2: 红灯。** **Step 3: 补齐缺口。**
- [ ] **Step 4: 全量门禁（本阶段唯一一次全量）**：`cargo fmt --all -- --check`、`cargo clippy --profile release-fast --workspace --all-targets -- -D warnings`、`xtask sqlx-prepare --check`、`xtask zero-python`、`xtask deps`、`xtask console-check`、`xtask openapi --check`、`cargo build --profile release-fast --all-features`、`cargo test --profile release-fast --test test_suite`、对 `litellm-domain` 的 `cargo llvm-cov`（`domain::request_log`、`domain::permissions`、`domain::admin::fallback_graph` 行覆盖率 100%，整体不低于阶段入口值）。把本次被 skip 的用例名全集（Playwright 各批、Keycloak 相关页面、真实 GitHub 设备流、真实上游健康检查、`LITELLM_TEST_NETWORK` 下的 `npm audit`）写入 `dist/test_suite/skipped.tsv` 并列入下文"live 与欠账"。
- [ ] **Step 4b: 台账回填与 parity 退出项**：回填 `docs/parity/ledger.toml` 本阶段对应的附录 A 行（状态与 test id，凡仍依赖 live 的行保持"实现中"并登记欠账），运行 `xtask parity --profile rc`，退出码 0。本步依赖 P12 Task 5 的工具层（`xtask parity`）已落地，工具层未就绪时本步写作"工具层落地后补做"，不阻塞阶段代码退出。阶段退出条件含本步（或其顺延记录）。
- [ ] **Step 5: 提交** `test: p10 closure checks`。

---

## live 与欠账

本机可控假服务覆盖协议路径，依赖真实对端的用例都写成 live 用例，按 E-LIVE-1 skip 并登记，对应验收行保持"实现中"，跳过不等于通过，P12 严格发布模式（`LITELLM_TEST_MODE=release`）前必须清偿。

| 欠账 | 影响的任务 | 缺少的验证 | 清偿条件 |
|---|---|---|---|
| Playwright 浏览器 | Task 36 至 45 的全部 `e2e/*.spec.ts` | 真实 cookie 与 CSRF、CSP 违规、颜色对比与焦点可见、三态页面端到端（设计 §8.25.3 要求 Playwright） | 用户确认后执行 `npx playwright install chromium`，设置 `LITELLM_TEST_BROWSER=1`，在 `release` 模式跑 `console_e2e::` |
| `LITELLM_TEST_NETWORK=1` 与 npm | Task 34 的 `npm audit`、依赖安装、类型生成校验，页面 vitest 的安装 | 前端供应链审计、`npm ci` | 开启开关，本机已有 `node` 与 `npm` |
| 真实 GitHub 设备授权 | Task 14 `live::provider_connections::github_device_flow` | 真实 `github_copilot` 流程与 `no_copilot_seat` 状态 | 提供测试 GitHub 账号与开关 |
| 真实上游健康检查 | Task 21 `live::health_admin::manual_check_against_a_real_upstream` | 手动检查产生真实费用并按系统 team 计费 | 凭证到位（同 P3 Part B） |
| Keycloak 与 SSO 页面 | Task 37、39 中依赖真实 IdP 的功能用例 | 登录页 SSO 跳转、admin-panel IdP 测试 | 同 P6 欠账（Keycloak 26 与 JDK 21） |
| 邀请邮件真实投递 | Task 15 的 `InvitationDelivery` 生产路径 | 真实 SMTP | 同 P8 欠账 |
| 非本机 PG 副本 | Task 24、25、30、31 的 `replica_is_used_when_configured` 用副本库模拟，真实流复制副本延迟 | 副本滞后下的查询语义 | 同 P2 的 PG 故障切换环境 |
| 无邮件传输的被测网关 | Task 15、44 的 Aria 邀请成功路径（台账"final gate"段） | 变更模式确认后真实发出邀请的端到端 | 配置邮件传输的被测网关（同 P8 欠账） |
| 导入账本后的下游 usage 事件 | Task 46b（台账 second follow-up） | 没有 event-id 去重的目的地可能收到恢复前已投递事件的重复 | 登记册说明，目的地以 `imported: true` 与原 `event_id` 去重 |
| Playwright 覆盖面 | Task 36 至 45 | 除壳、会话、Aria 与 credentials、cost-tracking、logs、spend-export 四个数据页批外，其余页面没有 e2e spec | 为各页补 spec 并在 `release` 模式跑 `console_e2e::` |

## 并行与交接给其他阶段的登记

| 去向 | 内容 | 来源任务 |
|---|---|---|
| P8 | 管理写入点必须使用 P8 映射表约定的 `admin_audit` action 名与 `key_lifecycle` event 名（Task 5b 的 `AuditAction`）；`request_log_write_failing` 写入点在 Task 28；`team.update`、`user.update`、`user.delete`、`virtual_key_updated` 字段级差异、`new_model_added` 的写入点由 Task 8、9、13、16 提供，P8 Task 65、72 可据此把 A.3.8 对应行从"实现中"改为"已验收" | 5b、8、9、13、16、28 |
| P9 | `cache/*` 管理端点已在 Task 23 交付，P9 只实现 `CacheStore` 后端；P9 的资源路由在 `admin/registry.rs` 加一行 `merge`；P9 的 `ui_plugins` origin 列表经 `ConsoleConfig.frame_origins` 注入；P9 页面的 API 由 Task 40 至 43 的 `depends` 标注 | 23、35、40 至 43 |
| P7 | `tools/{id}/logs` 已由 Task 30 接到请求日志；`access-groups` 的模型组成员由 Task 10 补全；P7 DDL 的 `access_groups.limit_policy` 缺失时 Task 10 追加 | 10、30 |
| P5 | provider spec 证明路由（OD-12）与 `meta/providers`、别名冲突校验消费 `AliasTable`；`DeviceFlow` 供 Task 14 | 14、16、17、20 |
| P4 | `store_policy` 写入（Task 8）、`passthrough-endpoints`（Task 20）、`PassthroughRouteAcl` 的 `Gate` 接线（Task 13、20） | 8、13、20 |
| P11 | 部署文档须写明应用角色不授予 `audit_log` 的 DELETE（OD-4）、`system.egress_ips` 配置（OD-21）、`console/dist` 由镜像构建先产出（D1）、CLI 的 `litellm keys import` 等以 `Idempotency-Key` 调用 Task 13b | 1、22、34、13b |
| P12 | 附录 A 的 `xtask parity` 读取 `fixtures/admin/parity/*.toml` 的同一格式；live 欠账见上表 | 47、48 |

## 设计 ↔ 计划对照表

**正向（设计条目 → 任务）。** 每个设计条目至少一个任务，"备注"列写明例外。

| 设计条目 | 标题或内容 | 任务 | 备注 |
|---|---|---|---|
| §6.2 | RBAC 完整权限表 | 3、8、9、13 | 静态表与矩阵测试在 Task 3，角色上限在 8、9，key 封顶在 13 |
| §8.7.1 | 人工核对 API | 26 | `ManualResolution` 已在 P2，本阶段只加 HTTP 与列表 |
| §8.11 总述 | 前缀、JSON、游标分页、If-Match、幂等、utoipa、spend 查询与导出、权限模型 | 4、5、5b、6、7、24、25 | 权限名与矩阵在 3 |
| §8.11.1 | 身份、会话与访问 | P6（归属）、14、15 | P6 交付 `bootstrap`、`me` GET、身份资源、`invitations` 基础；本阶段交付 `me` 扩展、provider-connections、邀请接受与重投；`oauth-clients` 与授权服务器端点 P7 |
| §8.11.2 | 租户与成员 | 8、9、9b、10、11、12 | `projects` 的 `Projects` 门控在 8、11 |
| §8.11.3 | Key | 13、13b | 幂等与一次性明文在 P2，本阶段 HTTP 与编辑 |
| §8.11.4 | 模型、路由与计价 | 16、17、18、19、20、21、33 | `router-profiles` 与 `shadow-evals` 归 P9；`meta/*` 的 guardrail、search、mcp、agent 部分归各自阶段 |
| §8.11.5 | MCP 与工具 | P7（归属） | 本阶段无任务 |
| §8.11.6 | Guardrail、策略与 Prompt | P8、P9（归属） | 本阶段页面在 42 |
| §8.11.7 | Agent 与平台功能 | P9（归属）；`cache/*` 在 23，`model-groups/{id}/fallbacks` 在 18 | OD-11 |
| §8.11.8 | 用量、计费、日志与健康 | 21、22、24、25、26、30、31、5b | `license*` 归 P6 |
| §8.11.9 | 集成、告警与设置 | 33（settings、ui-settings）、P8（集成与告警） | 数据面工具端点归 P3、P4 |
| §8.23.18 | Fallback 管理端点 | 18 | seed 管理的组一句记"不适用"（OD-20） |
| §8.25.1 | 控制台总则 | 34、35、36 | 技术栈 OD-1，会话与 CSRF 在 36 与 P6 |
| §8.25.2 A | 14 个顶层页面 | 37 | `moyai` OD-14 |
| §8.25.2 B | 39 个控制台页面 | 37（change-password）、38、39、40、41、42、43 | 页面到任务的完整映射见"反向表"与 `pages.json` |
| §8.25.2 C | 各页共用 API | 4、33、36 | `fields=` 与 `?q=` 在 4 |
| §8.25.2 D | Aria 管理助手 | 44 | |
| §8.25.3 | 控制台验收 | 36 至 45、48 | Playwright 默认 skip 登记 |
| §8.26.1 | 问题与边界 | 27、30、31 | `cost_display` 不聚合的静态用例在 27 |
| §8.26.2 | 数据模型 | 2、27 | |
| §8.26.3 | 写入路径 | 28、29、46 | 第 10 步接入在 29，装配在 46 |
| §8.26.4 | 采样、正文保留与脱敏 | 27、33 | 设置读写在 33，策略解析在 29 |
| §8.26.5 | 查询 API | 30、31 | |
| §8.26.6 | 健康历史与部署告警 | 21、22 | |
| §8.26.7 | 后台任务 | 32、25 | |
| §8.16（P10 五个任务） | 日志分区清理、组织级短保留、请求日志擦除、spend 导出、导出产物清理 | 32、25 | 分区预创建也在 32 |
| §9 | 管理面与请求日志表 | 1、2 | `settings` 键见 D18 |
| 设计 ADR-040 | 请求日志尽力而为 | 47 | 已写 `docs/adrs/adr_046_request_log_best_effort.md`，设计 §14 已登记对应 |
| §8.11.8 `request-logs` 行（P10 回写） | `request_logs:read_body` 只有 P | 3、30、47 | D23；设计 §8.11.8 行与 §8.26.4 硬性规则已更正；`oa_body` 用例在 Task 3 |
| §8.11.8 `billing-imports` 行（P10 回写） | 账本导入只有 P | 3、46b、47 | D24；设计新增该行；计划 Task 46b 与 Task 3 的 `billing_admin` 文字已更正 |
| §8.11.2 `organizations` 行（P10 回写） | `organizations:update_profile` | 3、8、11、47 | D25；设计行已含，计划 Task 3 的 Action 列表已补 |
| §8.11.1 `me`、§8.25.2 `/chat/credentials`（P10 回写） | 个人 provider 连接是自助资源 | 3、14、47 | D26；设计 §8.11 P10 收尾回写 |
| §8.11 P10 收尾回写"个人 provider 连接是自助资源"（2026-12-05 审计 C8） | 平台角色同样不是该资源的权限：`role_allows` 对 platform_admin 排除 `Read`/`Write(ProviderConnections)`，对 platform_viewer 排除 `Read(ProviderConnections)` | 3（final lane authz-and-worker-fixes） | 矩阵夹具新增 platform_admin/platform_viewer 的 own/other/platform 行 |
| §8.11.2 `tenant-defaults`（P10 回写） | user 默认角色只能是 `platform_viewer` 或不设；组织覆盖只存在于 team 默认值 | 12、47 | D27；设计 §8.11.2 回写已在 |
| §8.11 总述（P10 收尾回写） | 列表空页与 403 的划分、从未写入的设置 404、P8 路由器 `AdminAuthority` 与拒绝形态、agent 路由挂载 | 4、33、47 | D21、D22；设计 §8.11 新增回写段 |
| §8.12 `[inference].capabilities`（P10 回写） | 能力保持全局，两列不加，`RbacCapabilities` | 1、3、8、13、46、47 | D28；OD-17 记为不采纳；Task 1、8、13、46 的相关条目已划掉 |
| §8.26.5（P10 回写） | 正文保存的护栏知识三态、掩码代数、block 清空 | 29、47 | D23；设计 §8.26.5 新增回写段，提交 `706a08704c`、`2cd6a98c3a`、`17e685f085` |
| §8.11.1 `invitations`、§8.25.2 `/onboarding`、§9 `settings`、§8.23.18、§8.11.2 `teams`、§8.11.8 `system`（P10 回写） | `POST me/invitations/accept` 与 `invitations/{id}/resend`（OD-5）、onboarding 实际路径（OD-10）、`settings` 键（D18）、seed 管理的组无对象（OD-20）、`teams` 的 `joinable` 与 `member-permissions`（OD-18、OD-19）、`system/egress-ips` 来源（OD-21）、限额模板引用（D19）、`client_kind` 取值（Task 27） | 15、33、18、11、22、9b、27、47 | 设计对应行已逐处回写（§8.11.1、§8.25.2、§9、§8.23.18、§8.11 收尾回写段） |
| A.2-g26 | Keys（16） | 13b | |
| A.2-g27 | Users、Teams、Orgs、Customers、Projects（68） | 11、12 | |
| A.2-g28 | Models、Credentials、Access groups（45） | 10、12、14、17 | MCP 种类访问组行 `other_phase`（P7） |
| A.2-g29 | 模型目录与 cost map 刷新（6） | 19 | |
| A.2-g32 | Router 设置与 Fallback 管理（5） | 18 | |
| A.2-g33 | Spend、Analytics、Audit、Logs（96） | 5b、24、26、30、31 | 逐组 fixture `g33-*.toml` |
| A.2-g34 | Budgets 与 Tags（13） | 9b、12 | `/provider/budgets` 归 P9 |
| A.2-g35 | 成本设置与估算（8） | 19、33 | |
| A.2-g38 | Cache 管理（10） | 23 | |
| A.2-g42 | 配置、设置、UI 设置、Secret 后端覆盖（29） | 22、33 | 旧 `/config/*` 与 `/config_overrides/*` 记"不适用" |
| A.2-g48 | 控制台静态资源与品牌（8） | 33、35 | |
| A.2-g49 | Health、Metrics、Debug、Ops（31） | 7、21、22、35 | P1、P3、P6、P8 行 `other_phase`，OD-8 |
| A.2-g50 | 运行时注册路由中的文档、OpenAPI、根路径 | 7、35 | |
| A.3.11 | 管理 UI | 34 至 45 | 每页一项验收 |
| A.3.11 `dashboard`、`mcp` 页与 UI 能力表 22 行（console-pages 2026-12-05 核对） | 旧 `(dashboard)` 根页；`/mcp/oauth/callback`；日志、错误、模型洞察、DAU、prompt caching、router 基准、成本、限额模板、访问组、SSO 编辑、邀请、UI 插件、公开 hub、CC 市场、工具策略、提交审批、MCP toolset、个人连接、转换预览、guardrail 监控、policy enrich、agent IdP 与 spend | 36、37 至 43 | `dashboard` 用例在 37 的 top 批次（加 36 的 shell 批次）；`mcp/oauth/callback` 按用户裁定 59（2026-12-05）恢复并实现，在 37 的 top 批次，草稿授权发起部件在 42 的 `mcp-servers`（§8.25.2 回写；后端 `redirect_uri` 为 DESIGN-GAP）；playground 的 decisions、SystemOne、合规、realtime、MCP 与 vector store 挂接在 43；22 行能力均已由对应页面功能键交付，单元格原为过期状态；公开 hub 的 agent、MCP、skill 列表在本次补入 37 的 `model_hub` 卡片 |
| P0 Task 19 转来 | `Target` 取自 DB 行、角色上限 | 3、8、9 | D7、D8 |
| P2 转来 | tag 删除、deployment 校验、key 编辑 bump revision、来源 IP、默认 EndUser 策略 version、EndUser 删除计数 | 9、16、13、6（来源 IP 经 P6 `RequestContext`）、8、9 | |
| P3 转来 | team 别名校验、SSRF、`CapabilitySource`、补价覆盖写入 | 8、16、3 与 46、19 | |
| P4、P5、P6、P7、P8 转来 | `store_policy`、passthrough、spec 证明、`platform_settings` 自锁、`ctx.route`、邀请接受与重投、`access-groups` 模型成员、工具日志、plugins、action 名 | 8、20、20、6、6、15、10、30、20、5b | |
| §8.17.4（裁定 53） | 托管 admin MCP（P7 OD-8）：`[admin_mcp]` 配置、license 先于认证、只收凭证头、工具目录、进程内执行、结果上限 | admin-routes-leftovers 车道（不编号，2026-12-05） | 入口回写为 `POST /admin/v1/mcp`；用例 `http_identity::admin_mcp::*`，closure 样例 `admin-mcp.toml` |
| §8.19.5（裁定 53） | 外部日志回放（旧 `/v1/rust_control_plane/logs`） | admin-routes-leftovers 车道 | 入口回写为 `POST /admin/v1/external-logs`；authz 矩阵 `ingest_external_logs` 7 行 |
| §8.23.17（裁定 53） | 版本更新检查与 blog feed（固定来源，不取任意 URL） | admin-routes-leftovers 车道 | `GET /admin/v1/system/latest-release` |
| §8.18.3 C | Gemini 托管 agents（`/v1beta/agents`）与 body allowlist、`base_environment` 出网 fail closed | admin-routes-leftovers 车道 | 两条实现期回写在同一段 |
| §8.26.5 | analytics 余项（keys、users、requesters、deployments） | admin-routes-leftovers 车道 | agent/customer/end_user 拆分原记 DESIGN-GAP，已由裁定 67 定案（下两行） |
| §8.26.5（裁定 67） | end_user 与 customer 的 key 拆分：`GET /admin/v1/analytics/keys?end_user_id=`（含 `model_group_id`、`search`），金额与用量取自 `spend_events`，可见范围复用 `scope_params` 谓词 | admin-routes-leftovers 车道（不编号，2026-12-05） | 用例 `http_identity::admin_request_logs::end_user_key_breakdown_sums_to_the_unsplit_end_user_spend_of_the_same_window`（各拆分之和等于同窗口 `scope_type=end_user` 合计）、`http_identity::admin_request_logs::another_organizations_end_user_never_appears_in_a_key_breakdown`；A.2 六行转实现中，g33-spend 六行转 route |
| §8.26.5（裁定 67，agent） | agent 的 key 拆分：`GET /admin/v1/analytics/keys?agent_id=`（含 `model_group_id`、`search`），按 `spend_events.agent_billing_id` 求和，口径与可见范围同 end_user（`KeyOwner::Agent`、`agent_key_totals` 与 end_user 并列） | agent-definitions 车道（不编号，2026-12-05，裁定 63 之后） | 用例 `http_identity::admin_request_logs::agent_key_breakdown_sums_to_the_unsplit_key_spend_of_the_same_window`（各 agent 拆分加未归属费用等于同窗口不拆分 key 合计）、`http_identity::admin_request_logs::another_organizations_agent_never_appears_in_a_key_breakdown`；A.2 三行改指用例，g33-spend 三行转 route |
| 附录 A.2 余项 | policies（删全部版本、validate）、evals cancel、provider 前缀 batches | admin-routes-leftovers 车道 | 语义待用户确认项见进度台账本车道一节 |
| §8.25.1 公开端点、§8.11.9 `ui-settings`（console-fixes 2026-12-06，P1-4） | 品牌（theme 限 light/dark、logo、favicon、banner）在 console 生效；导航两列表（`nav_visibility`、`page_access`）经 `GET /admin/v1/me` 的 `navigation` 返回并在 console 生效（裁定 82、83）；落地页按 `page_access` 选第一个打开的页面 | console-fixes 车道（不编号） | 用例 `console::pages_shell::*` 八个新例、`http_identity::admin_settings::me_carries_the_page_lists_that_bind_the_caller_and_none_bind_a_ui_settings_writer`、`http_identity::admin_settings::ui_config_is_public_minimal_no_cache_and_has_a_fixed_key_set`、`domain::settings::each_namespace_rejects_unknown_fields_and_validates_bounds` |
| §8.25.2 B `guardrails-monitor`（裁定 4，P2-13） | 评估设置的浏览器存储按登录用户分键 | console-fixes 车道 | 用例 `pages_usage::evaluation_settings_saved_by_one_user_are_not_read_by_another_user_of_the_browser` |
| §8.11 总述"列表的可见范围只有一处来源"（visible-scope-sweep 2026-12-06，审计 I36–I74） | 管理列表与 get 的范围只取 `visible_scope`（`admin_reach`、`reached_orgs`），在查询里收窄；删除 5 处 `actor_orgs` 副本与 `list_all` 加内存过滤 | visible-scope-sweep 车道（不编号） | 用例见进度台账本车道一节 |
| §8.11.5 MCP 列表（I41–I47）、§8.10.23 | servers、toolsets、openapi specs、grants、sessions 与 `me` 视图按可见范围读取 | visible-scope-sweep 车道 | 归属 P7，本车道只改授权与范围 |
| §8.11.9 alerting（I68–I72） | 告警历史与通道、路由、静默、检测器设置按可见范围读取 | visible-scope-sweep 车道 | 归属 P8 |
| §8.11.8 `system/egress-ips`（I76，协调方裁定） | 改为 `system:read`，另放行持有某组织 `mcp_servers:write` 的调用方（裁定 139） | visible-scope-sweep 车道 | 矩阵行与 403 用例 |
| §8.11 总述 `admin_reach` 混合范围（裁定 139） | 混合范围取并集，列表与 get 一致 | visible-scope-sweep 车道 | 用例 `an_org_admin_who_is_also_a_team_admin_elsewhere_lists_the_profiles_it_can_get` |
| §8.10 `mcp-sessions` `org_id`（裁定 139，I45） | 平台与多组织读者必须指定 | visible-scope-sweep 车道 | 设计与路由文档回写 |
| §8.10.16 默认价格（I75，协调方裁定，裁定 108、116） | 声明或改变 server 默认价格要求 `mcp-tool-prices` 写 | visible-scope-sweep 车道 | 归属 P7；矩阵行 |
| §8.23.7 `GET /v1/agents`（裁定 124，I73）、agent identity（I36） | 列表与 A2A card 同一可达规则；identity 读与 agent 读同一目标 | visible-scope-sweep 车道 | 归属 P9 |
| §8.23.6 harness session 读取（I74） | `owns_or_administers` | visible-scope-sweep 车道 | 归属 P9 |

**反向（任务 → 设计条目）。** 无超范围任务。

| 任务 | 来源 |
|---|---|
| 0 | 路线图 P10 入口条件与各阶段"依赖落地"标注 |
| 1、2 | 设计 §9，§8.26.2，§8.11.9（`settings` 与 `ui_assets`），§8.11（导出表），§8.26.6，OD-4、OD-17 |
| 3 | §6.2，§8.11 权限模型，P0 Task 19 转来，P3 `CapabilitySource` |
| 4、5、5b、6、7 | §8.11 约定，§8.1 与 §8.21（CSRF、会话），§8.9（审计），P6 E-T25-1，A.2-g49、g50 |
| 8、9、9b、10、11、12 | §8.11.2、§6.1、§6.3，A.2-g27、g28、g34 |
| 13、13b、14、15 | §8.11.1、§8.11.3、§8.25.1，A.2-g26、g28 |
| 16 至 23 | §8.11.4、§8.11.8、§8.23.18、§8.26.6、§8.14.1，A.2-g28、g29、g32、g35、g38、g42、g49 |
| 24 至 26 | §8.11.8、§8.7.1，A.2-g33 |
| 27 至 33 | §8.26.1 至 §8.26.7、§8.11.9，A.2-g33、g42、g48 |
| 34 至 45 | §8.25.1 至 §8.25.3，A.3.11，A.2-g48、g50 |
| 46、47、48 | §8.12、§4.1、路线图"阶段收尾"，设计 ADR-040 |
| admin-routes-leftovers 车道（2026-12-05） | §8.17.4、§8.19.5、§8.23.17（裁定 53），§8.18.3 C，§8.26.5（含裁定 67 的 end_user/customer 拆分），附录 A.2 对应行 |
| agent-definitions 车道（2026-12-05，裁定 63 之后） | §8.26.5（裁定 67 的 agent key 拆分，主表"§8.26.5（裁定 67，agent）"行） |
| visible-scope-sweep 车道（2026-12-06，审计 I36–I76、裁定 124） | §8.11 总述"列表的可见范围只有一处来源"、§8.11.5、§8.11.8 `system/egress-ips`、§8.11.9、§8.10.16、§8.23.6、§8.23.7（主表对应 7 行） |

**页面到任务（A.3.11 与 §8.25.2，每页一项验收）。** 顶层：`/login`、`/onboarding`、`/chat`、`/chat/api-keys`、`/chat/usage`、`/chat/models`、`/chat/integrations`、`/chat/logs`、`/chat/credentials`、`/connect`、`/model_hub`、`/model_hub_table`、`/moyai` 在 Task 37，A.3.11 列出的 `dashboard` 是 `(dashboard)` 路由组的外壳，在 Task 36。控制台 39 页：`change-password` 在 37，`api-keys`、`access-groups`、`budgets`、`organizations`、`projects`、`tag-management`、`teams`、`users` 在 38，`admin-panel` 在 39，`models-and-endpoints`、`router-settings`、`cost-tracking`、`caching`、`api-reference`、`transform-request` 在 40，`home`、`usage`、`model-insights`、`logs`、`cost-optimization`、`guardrails-monitor`、`tool-policies`、`lens` 在 41，`logging-and-alerts`、`guardrails`、`policies`、`prompts`、`mcp-servers`、`vector-stores` 在 42，`agents`、`memory`、`skills`、`workflows`、`search-tools`、`model-hub-table`、`telemetry`、`ui-theme`、`playground` 在 43。合计 1 + 8 + 1 + 6 + 8 + 6 + 9 = 39。

**核对范围与结论。** 范围：路线图 P10 节全部条目（覆盖项、Aria、Phase 0 Task 19 转来的两条安全约束、P2 转来的五项、入口与退出条件）、设计 §6.2、§8.7.1、§8.11 与 §8.11.1 至 §8.11.9 的每个资源行、§8.23.18、§8.25.1 至 §8.25.3、§8.26.1 至 §8.26.7、§8.16 中 P10 的五个任务、§9 管理面与请求日志表、附录 A.2 的 g26、g27、g28、g29、g32、g33、g34、g35、g38、g42、g48 全组与 g49、g50 中归 P10 的行、A.3.11 的 14 个顶层页面与 39 个控制台页面，以及 P3 至 P8 计划中写明"归 P10"的转来项。结论：正向与反向两个方向均无未处理项，没有凭空任务。有显式拆出的项：`mcp-openapi-specs` 与全部 `mcp-*`、`tools`、`oauth-clients`（P7 已含，路线图把 `mcp-openapi-specs` 登记给 P7，与任务说明不同，以 P7 计划与路线图为准）、集成与告警与 guardrail 资源（P8）、prompts、policies、agents 等平台资源（P9）。修订后仍待设计方决定的开放决策 14 个（见开放决策表的状态段），其中 OD-1（Playwright 与 Chromium 安装）影响全部页面任务的验收口径，其余只改单个任务。

## 自审记录

规格覆盖逐节核对见上表。步骤扫描：每个步骤产出一个可检查结果，签名与测试名取自设计与上游计划的精确值，没有"TBD"。类型一致性：`AdminFailure`、`RouteTable`、`VisibleScope`、`TargetLoader`、`RetentionPolicy`、`RequestLogRecord`、`AssetSource` 在定义任务与使用任务中同名同形。Review Focus 十二条各有对应用例名，用例落在拥有该代码的任务里。比例：本计划比设计相关章节长得多，因为 53 个任务标题（拆分后 64 个可独立评审单元）各带接口与测试名，但没有函数体，唯一的代码块是文件树。

## 入口核对结论（Task 0 回写）

执行于 2026-12-01，基线 `98dc110af2`（`feature/p10-tenancy`，含 P10 Task 3、5、7、8、13、13b、33 至 36、44、45）。

**P6 骨架（真实形态，与计划的名字有出入处已标注）。** `crates/api-http/src/admin/{mod.rs, extract.rs, error.rs}` 已合入：`AdminCaller { actor, ctx }`、`AdminAuthority`（`AdminAuth` 经 `ApiAuthentication` 与 `SessionFlows` 认证，`ctx.route` 取 `parts.uri.path()`）、`IdempotencyKey(Option<String>)`（`require()`）、`IfMatch(Option<u64>)`（`require()`）、`Page { cursor, limit }`（默认 50，上限 200）、`AdminError`、`Group<Au, T>`、各资源模块的 `router(auth, service, edge)`；`AdminFailure`（`app::admin::failure`）与其到 `AdminError` 的映射已在 `api-http/src/admin/error.rs`。**没有** `RouteTable`、`registry.rs`、`AppError::Admin`：路由登记由逐处理器 `#[utoipa::path]` 加 `openapi::TABLE_ROUTES`（Task 7）承担，Task 4 的 `RouteTable` 部分因此作废。

**P6 门控与会话。** `Gate::check_write` 在 `app::license::gate`；`FeatureId::{UiCustomization, PriorityReservation, PassthroughRouteAcl, ConsoleAdminAssistant}` 与 `Projects` 存在；`Sessions::authenticate`（`SessionFlows::authenticate`）与 `api_http::session::read_cookies` 存在。结论：P6 Task 29 已落地，依赖它的 HTTP 半部（Task 5b、6、11、12）不顺延。

| 项 | 状态 |
|---|---|
| P4 `domain::responses::StorePolicy`、`PassthroughConfigService` | 已合入 |
| P5 `SpecAttestationRepo`、`AliasTable`、`check_extra_endpoints`（`domain::router::policy`）、`DeviceFlow`（`infra-cloud-auth`） | 已合入 |
| P7 `AdminResource::McpOpenapiSpecs` | 已合入（`domain::authz`、`permissions`） |
| P8 `PartitionedTable`（`ports::partitions`，现有 `SpendEvents`、`BillingOperationsArchive`） | 已合入；`request_logs` 等新表的日分区条目随 Task 27 加入 |
| `schema.sql` 管理面表 | `settings`、`ui_assets`、`teams.joinable`、`api_keys.origin = 'playground'` 已在基线；本批补 `limit_policy_templates` 与三处 `limit_template_id`、`spend_exports`、`spend_export_chunks`、`system_warning_acks`、`cost_adjustments`、`user_provider_connections`、`audit_log` 只追加触发器与两个索引。`api_keys.capabilities` 与 `teams.capabilities` 不加：协调者裁定（设计 §8.12 全局 `[inference].capabilities` 是唯一来源，RBAC 能力来源晚于本批）。`settings` 的键空间与 `ui_assets` 的列沿用基线的形态（`ui-settings` namespace、`etag`、`updated_by`），与计划文字不同，以基线为准 |
| `schema.sql` 请求与错误日志表 | 基线没有；本批补 `request_logs`（日分区，十三个索引含 trace、tool、mcp_server、tags、request_id 前缀）、`request_log_bodies`、`request_rollups`、`tool_call_rollups`、`deployment_health_checks`、`request_log_erasures`。`guardrail_rollups` 保持 P8 的形态（`subject_kind`、`subject_id`），不按计划改写 |

## 匹配性审查与修订记录

审查结论"需修订后启动"，10 项 P1 与若干 P2 已在本文件内处理，处理前逐条用 codegraph 或 Read 核对。核对事实：`domain::authz::AdminResource` 无 `Projects`，`app::admin::tenancy` 注释称项目借用 Teams 授权，`BillingRepo::clear_contract_pause` 在 `crates/ports/src/billing.rs:438` 已存在，`domain::identity::network::allowed` 返回 `Result<(), DeniedLayer>`，P9 计划的 Task 1、4、53b 与 P10 交接段与下列采纳项一致。

| 项 | 处理 |
|---|---|
| OD-1 技术栈 | 改为"按设计"（D1），OD-1 改为 Playwright 与 Chromium 前提，要求 Task 34 前请用户确认 |
| P1-1 billing_admin 的 `request_logs:read` | Task 3 补，`read_body` 例外保持，测试 `billing_admin_lists_request_logs_but_has_no_body_or_tenant_write` |
| P1-2 `Projects` 资源 | Task 3 新增 `AdminResource::Projects` 与 `own_project` 关系，矩阵覆盖 team_admin、project_admin、viewer |
| P1-3 contract pause | Task 21 增 `GET contract-pause` 与 `POST clear-contract-pause`，授权加审计与幂等 |
| P1-4 object 权限字段 | Task 8 `TeamPatch` 与 Task 13 `KeyPatch` 补 `policies`、`allowed_prompts`、`allowed_plugins`、`allowed_search_tools`、`allowed_harnesses`，经 `Gate::check_write` 并 bump revision |
| P1-5 lens 与请求日志过滤 | Task 2 加 trace、tag、tool、mcp_server、request_id 前缀索引，Task 30 加 `trace_id` 过滤、statement_timeout、超 7 天窗口必须带选择性过滤，并实现 P9 的 `TraceReadRepo` 的 PG 版（`traces::` 用例），不自建 trace 路由 |
| P1-6 前端测试 | OD-1 升格，D13 写明 `LITELLM_TEST_NETWORK=1` 才执行、默认 skip 不算绿，D14 允许清单补类型包与 `@testing-library/dom`，上限改 22，`@playwright/test` 推迟到 Task 45 获确认后加入 |
| P1-7 分离部署 | 新增 D12b：`[console] data_plane_url`、`console_url`，CSP `connect-src` 追加，`/ui/v1/config` 返回 `data_plane_base_url` |
| P1-8 mint 封顶 | Task 13 的 `check_mint_ceiling` 补 cidrs、routes、passthrough routes、expires_at、rotation 与 object 权限的交集规则 |
| P1-9 依赖 | Task 4 拆 4a、4b，Task 5、25 与混合任务按 app 半部与 HTTP 半部区分，并行段重画为有向依赖图并更正"四轨独立" |
| P2 | `/team/metadata_schema` 保持不适用并登记 OD-22。Task 33 补 g43 fixture 与 hub-settings 与 ui_assets 的 SSOT 用例。§8.26.4 的 `error_message` 脱敏、`user_agent`、`requested_model` 截断、`extra_patterns` 上限与查询超时、过滤索引补入 Task 2、27、30。Task 9 补 `unblock_user`。金丝雀与审计遍历提前到各任务。OD-2、OD-4、OD-5、OD-6、OD-7、OD-9 按审查意见改写，OD-10、OD-11、OD-19、OD-20 改为设计回写。拆分 Task 12、37、38、41、42、43。Task 1、2 的 DDL 与测试分两个提交，Task 20 改为 2 个提交。前端测试源放 `console/` 的例外写入 Global Constraints。adr 编号定为 `adr_046` 起，依赖版本取最新稳定且发布不少于 2 周并在 Step 内钉死，`build.rs` 备选改为 `console/dist/.keep` 占位 |
| PITR | 新增 Task 46b（`billing.maintenance` 维护开关、`billing-imports` 幂等导入、`ImportBilling` 权限，**[设计方决定]**） |

**与其他阶段的接口，已采纳。** P9 Task 1 加 `organizations.request_log_retention_days` 与 `teams.body_retention_days`，P9 Task 4 定义 `RetentionCap`，P10 的 `RetentionPolicy` 消费它们，不重复定义（Task 27）。P9 Task 53b 的 `TraceReadRepo` 端口，P10 在 Task 30 实现 PG 版本并补 `infra_postgres::traces::*` 用例，不再自定义 trace 读取路由。`connected-apps`、`telemetry`、`lens`、`moyai` 在 P9 记不适用，P10 不排给 P9、也不实现，控制台 `telemetry` 与 `moyai` 页只做开关隐藏（OD-14），`lens` 页消费 P9 的 `/v1/traces*`。`AdminResource` 新增变体与 P9 Task 4 按字母序取并集。"导出产物清理"不重复 P9 `platform_retention` 已清理的 autorouter baseline 与 smart router rollup 表（Task 25）。

**修订后的计数。** 任务标题 53 个（0 至 48，含 5b、9b、13b、46b），拆分后 64 个可独立评审单元（4a、4b，12a、12b，37a、37b，38a 至 38c，41a 至 41c，42a 至 42c，43a 至 43c）。开放决策仍待设计方决定 14 个，另有 1 个新增的设计方决定（PITR）。

## P10 收尾记录（Task 47、48 的文档部分，2026-12-02）

基线：`feature/p10-closeout`，自 `feature/integration` 的 `dd2f6ac37f` 切出。本节不运行任何 cargo、npm、vitest、playwright 命令，所有状态取自 P10 台账（`.superpowers/sdd/2026-11-06-rust-rewrite-p10-admin-console/progress.md`，下称台账）、`docs/superpowers/integration-notes-2026-12-01.md` 与当前树的源码核对。**任务状态里的"done"指代码与测试已写入并通过过集成检查点的筛选运行，不等于附录 A 行的"已验收"**：附录 A.2、A.3.11 的行状态保持"实现中"，直到 Task 48 Step 4b 的 `xtask parity --profile rc` 退出码 0（工具层依赖 P12 Task 5，未落地时顺延，见下文）。

**写操作样例的静态数字（2026-12-03，audit-samples 车道，未编译未运行）：** 管理文档写操作 315 个，已有样例 267 个，仍待办 48 个（`samples_pending.toml` 逐组写明原因），样例步骤 328 个，分布在 48 个文件；运行数字仍待检查点。 **[收尾核对 2026-12-05]** `tests/test_suite/fixtures/admin/samples_pending.toml` 现为 `pending = []`，48 个待办已清零。

**最终验证数字（待协调者在集成检查点后填写，本行为占位）：** `CLOSEOUT-NUMBERS-PENDING`：全量 `cargo test --profile release-fast --test test_suite` 通过 / 失败 / 跳过 = `__ / __ / __`；`console::` 三个 vitest 套件与 `console::e2e` = `__`；`cargo clippy --workspace --all-targets -D warnings` = `__`；`xtask sqlx-prepare --check`、`xtask openapi --check`、`xtask console-check`、`xtask zero-python`、`xtask deps` = `__`；`domain::request_log`、`domain::permissions`、`domain::admin::fallback_graph` 行覆盖率 = `__`；`dist/test_suite/skipped.tsv` 条数 = `__`。台账中已有的最近记录：2026-12-01 的最终门（HEAD `b4cd6ac4e7`）筛选集 1883 通过 0 失败；之后又合入多批，数字以检查点为准。 **[收尾核对 2026-12-05]** 本行数字不由文档 lane 填写（文档 lane 不运行 cargo）；协调方的编译槽在 rc 收尾运行后填写，见审计 §F 的 P10 Task 48。

### 每任务状态

状态词：**done**（完成，括号内为不影响退出的已知限制）、**partial**（有未做项，列出）、**blocked**（缺外部前提）。

| 任务 | 状态 | 剩余项与依据 |
|---|---|---|
| 0 | done | 入口核对结论已写入本计划 |
| 1、2 | done | `api_keys.capabilities`、`teams.capabilities` 两列不加（D28）；`deployment_health_checks` 与请求日志表的分区维护经 `PartitionedTable::REQUEST_LOG`（台账 Task 21、32） |
| 3 | done | `RbacCapabilities` 已取代 `PlatformCapabilities`（集成笔记 Second pass 5）；按 key、按 team 的能力列表未做，设计 §8.12 待定（D28）；矩阵含 `oa_body`、`UpdateOrgProfile`、`ProviderConnections` 自助行 |
| 4（4a、4b）、5、5b、6 | done | `RouteTable` 与 `registry.rs` 被 `#[utoipa::path]` 加 `TABLE_ROUTES` 取代（台账 Task 4）；`confirmed_lockout` 已记审计（台账 Task 6 follow-up） |
| 7 | done（有欠账） | 三类 OpenAPI 文档与类型已生成并随 `feature/openapi-types`、`feature/openapi-mcp` 并入（台账 OpenAPI 各段）。欠账：数据面文档对 protocol 与 provider 类型仍是通用形、`settings/{namespace}` 等自由形请求体的允许清单、若干 `GENERIC_REPLY_PREFIXES` 回复类型、`Idempotent-Replayed` 头未文档化。集成笔记写 openapi-types "NOT MERGED" 已过时，以台账与 `git log`（`ab27d6c8e4`）为准 |
| 8、9、9b、10 | done | Task 9 的超限用例按设计 §8.17.9 与 L-1 改为 over_limit 宽限（单个创建 `admin_create_over_limit_succeeds_and_enters_grace`，批量 `bulk_create_users_over_max_users_succeeds_and_enters_grace`），原名 `user_create_over_max_users_is_refused` 作废；Task 8 无 capabilities 补丁（D28） |
| 11、12 | done | 含 tenant-defaults、`members/bulk`、`DELETE /projects/{id}`、legacy 路由 parity 夹具（台账 Tenancy remainder） |
| 13、13b | done | PATCH 不加宽（scopes、有效期、网络控制用 rotate）；bulk-update 逐项版本 CAS 加幂等记录 |
| 14 | done | `me/provider-connections` 已落地，`me/mcp-servers` 由 mcp-assembly 的 `/admin/v1/me/mcp-servers` 提供；真实 GitHub 设备授权是 live 欠账 |
| 15 | done（有限制） | 带 key 创建的邀请（`created_by` 非用户 id）现有账户不可接受（失败关闭）；邮件真实投递是 live 欠账；Aria 邀请成功路径在无邮件传输的被测网关上无法端到端 |
| 16、17、18、19、20 | done | Task 19 的 `StorageMeter` 与 `jobs/ptu` 按设计不走目录价（台账 Billing-path anchor rework）；价格路径的其他欠账见台账 Task 19 与"Billing-path"各段 |
| 21 | done | 手动检查的 `org-system` 计费变体在本机不可测（组织私有 deployment 不能指向本机假上游） |
| 22 | done（待检查点） | `SystemProbe::dropped_request_logs` 读请求日志丢弃计数（同一 Prometheus 计数器，`ServiceMetrics::request_log_dropped_total`），窗口与阈值是 `[request_log] drop_warning_window`、`drop_warning_threshold`；用例 `app::admin::system_admin::drops_inside_the_window_above_the_threshold_raise_the_warning_and_zero_drops_none`、`infra_telemetry::metrics::request_log_drops_are_read_back_from_the_counter_over_every_reason`；2026-12-02 补：系统警告的 DEFAULT 分区输入原只读五张账本表，现含请求日志五张表（`request_logs`、`request_log_bodies`、`request_rollups`、`tool_call_rollups`、`deployment_health_checks`），用例 `system_admin::default_partition_data_of_the_request_log_tables_is_visible_to_the_system_warning_input`。用户裁定（2026-12-02，写回设计 §8.11.8 之后"请求日志的记录范围与归因"）：secret 后端连接测试解析各后端配置段里可选的 `health_reference`（canary），不走读缓存（`ports::secrets::SecretProbe`，`Resolver` 实现），结果只有 `reachable`、`error_class`、`latency_ms`，没有 canary 的后端只报配置并标 `basis = configuration_only`；用例 `app::admin::system_admin::secret_backend_probe::*`、`server::config::a_health_reference_must_belong_to_the_backend_of_its_section`，`DependencyStatus` 增 `error_class` 与 `basis` 两个字段（`http_identity::admin_ops` 的固定字段断言随之更新）；真实的 aws、gcp、azure、vault、cyberark 探测是 live 欠账（登记册） |
| 23 | done | `L2NamespaceRetired` 在主树无执行器，flush 自行做有界 SCAN 加 UNLINK |
| 24、25、26 | done（有限制） | `scope_type=agent` 为 422（`spend_rollups` 无 agent 维度，待 P9 Task 30 的 agent rollup）；导出不加 csv crate（手写 RFC 4180 写入器，对计划的偏离）；`g33-spend.toml` 中 `aggregated/*` 与 spend logs 的处置为"other_phase"，待复核 |
| 27、28 | done | 池大小、队列、写入器参数已成 `[request_log]` 与 `[postgres.pools] logging` 配置键 |
| 29 | done | 护栏知识三态、掩码代数、block 清空（设计 §8.26.5 回写）；MCP 入站路由端到端的请求日志用例是否覆盖，以检查点为准（台账 Task 29 写作"债"）；2026-12-02 补：`set_session`、`set_end_user` 原无调用方，`request_logs` 的 `session_id`、`trace_id`、`tags`、`end_user_id`、`requested_model`、`requested_group_id` 从未写入，现由管线（`freeze` 记请求模型与组、会话、W3C trace id）与准入（`pending`、`pending_tool` 记解析出的终端用户与已核验的有效 tag，合并不覆盖）写入；类别用例补 400、429、流中途上游失败。用户裁定（2026-12-02，写回设计）：MCP 按工具调用一条记录，由 `ToolCallPipeline::call` 写（`with_request_log`，`client_ip` 来自 `McpPrincipal`，`request_id` 与账本共用，批内每个调用各一条，非工具方法不写，已在被记录请求之内的调用不另写（没有客户端地址的调用照常记录，地址列为空），正文只在 hook 报告无 guardrail 时保存），用例 `app::mcp::call::tool_policy::{a_tool_call_is_recorded_with_its_tool_server_principal_cost_and_the_billing_request_id, a_batch_of_two_calls_gives_two_records_with_two_request_ids, a_refused_tool_call_is_recorded_under_errors_only_with_its_refusal, a_guardrail_refused_tool_call_that_was_never_sent_is_recorded_as_403_tool_refused, a_call_inside_a_logged_request_adds_no_record_of_its_own_and_a_caller_without_an_address_is_recorded_with_none}`；`agent_id` 由 `AgentCalls::call`、`chat` 的返回值带回边缘（`api_http::a2a_routes::the_agent_a_call_and_an_agent_chat_resolved_to_is_recorded`）；`set_route` 与 `set_requested` 合并为 `set_route`（服务端为 `None` 时不抹掉已记的），裁判调用不覆盖请求模型由 `app::guardrails::model_caller::a_judge_call_made_for_the_request_never_replaces_the_requested_model_of_its_record` 钉住；WebSocket 在 HTTP 层的用例 `api_http::realtime_routes::websocket_session_logs_one_record_on_close`。未做：管线步骤序黄金记录（P3 无此黄金，`the_record_is_enqueued_after_the_ledger_settled_the_call` 是替代）；`agent_id` 对找不到 agent 或在找到前被拒的调用为空；MCP 在 Guardrail hook 报告 Bound 或 Unknown 时不保存正文 |
| 30 | done（待检查点） | `GET /admin/v1/tools/{id}/logs` 读请求日志（`api_http::admin::tools::logs_router`，用例 `http_mcp::admin_catalog::tool_logs_return_that_tools_calls_inside_the_visible_scope_and_the_window`）；trace 读取路由（P9 Task 53b 的端口、用例、路由与 PG 实现）已写：`domain::platform::traces`、`ports::platform::TraceReadRepo`、`app::platform::traces`、`infra_postgres::traces`、`api_http::inference::traces`，用例 `domain::traces::`、`app::platform::traces::`、`api_http::traces_routes::`；2026-12-02 补用例：游标分页、team_admin 范围、billing_admin 与 platform_viewer 读不到正文、范围外与不存在同为 404（含正文路由）、会话默认 7 天窗口、语句超时为 `RequestLogError::Timeout`（infra 层，锁表制造超时）。trace 链接由控制台按 `settings/observability.trace_url_template` 生成（设计 §8.25 `lens` 行，`TraceLink.tsx`），详情只返回 `trace_id` |
| 31 | done | `analytics/overview`、`requests`、`errors`（含 `top_deployments`）、`cache`、`model-insights`、`tags`、`user-agents`、`tools`、`guardrails(/{id})`、`prompt-caching(/leaky-keys)` 均已有路由；2026-12-02 补用例：错误榜前 25（key、team、user、group、deployment）、缓存命中率、DAU/WAU/MAU、tools、guardrails 与单个 guardrail、leaky-keys 的写入无读取判定（`the_error_cache_client_tool_guardrail_and_leaky_key_reports_read_their_rollups`）。用户裁定（2026-12-02，写回设计）：`leaky-keys` 与 `prompt-caching` 一样按 `sample_weight` 加权（请求数、写入量、读取量），用例 `leaky_keys_are_weighted_by_the_sample_weight_like_prompt_caching`；剩余限制（被采样丢弃的成功行里的读取读不到）写在设计里，报表只作线索 |
| 32 | done | 四个后台任务加擦除任务；`default_partition_data_is_visible_to_the_system_warning_input` 未写 |
| 33 | done | org 覆盖仅 `request-logging`（只收紧）；从未写入的设置 404（D21） |
| 34、35 | done | rust-embed 已加；`console/dist` 缺省 `allow_missing` |
| 36 | done | 导航由 `/me` 的 `permissions` 与 `features` 驱动 |
| 37 | partial | 见下表"控制台未提供的功能键"（`model_hub` 与 `model_hub_table` 三键、`moyai`）；**[收尾核对 2026-12-05]** 控制台 `console/src/pages/specs/*.ts` 已无 `unavailable(...)` 调用，本行所列功能键均已接线（审计 2026-12-05 §F） |
| 38 | partial | `access-groups` 的 `group_budget`、`budgets` 的 `referrers_update_together`、`organizations` 的 `teams_under_org`、`projects` 的 `model_quota`、`teams` 的 `team_keys`；**[收尾核对 2026-12-05]** 控制台 `console/src/pages/specs/*.ts` 已无 `unavailable(...)` 调用，本行所列功能键均已接线（审计 2026-12-05 §F） |
| 39 | partial | `admin-panel` 的 `plugin_list_and_enable`（`/ui-plugins` 无路由；`/plugins` 是请求插件）；**[收尾核对 2026-12-05]** 控制台 `console/src/pages/specs/*.ts` 已无 `unavailable(...)` 调用，本行所列功能键均已接线（审计 2026-12-05 §F） |
| 40 | partial | `models-and-endpoints` 的 `smart_router_config_test_validate`（`router-profiles` 归 P9）；`api-reference` 读捆绑的两份文档，不读 `GET /admin/v1/openapi.json`（无此路由）；**[收尾核对 2026-12-05]** 控制台 `console/src/pages/specs/*.ts` 已无 `unavailable(...)` 调用，本行所列功能键均已接线（审计 2026-12-05 §F） |
| 41 | partial | `usage` 的 `subscription_accounts`、`cost-optimization` 的 `router_benchmarks` 与 `shadow_eval`、`guardrails-monitor` 的 `compliance_checks`（`evaluation_settings` 按用户裁定 2026-12-04 改为只在浏览器保存的前端表单，`EvaluationSettings` 部件）；`lens` 只是基于请求日志的基础 trace 浏览，不读 `/v1/traces*`；**[收尾核对 2026-12-05]** 控制台 `console/src/pages/specs/*.ts` 已无 `unavailable(...)` 调用，本行所列功能键均已接线（审计 2026-12-05 §F） |
| 42 | partial | `guardrails` 的 `cel_rule_test` 与 `realtime_test`、`vector-stores` 的 `rag_ingest`、`retrieval_test`、`credentials_selector`（`rag_ingest` 等 P9 Task 33，其余设计无路由或种类）、`mcp-servers` 以集成后的路由接线。已接线（vector-prompts 通道，2026-12-02）：`vector-stores.register_create_edit_delete` 为托管 store 的列表与删除（`GET` 列表与单条、`DELETE`，设计 §8.11.7 回写，外部索引登记为设计缺口），`prompts.external_source_sync_status` 为 `GET /admin/v1/prompts/sync-status`（P9 Task 54 的同步任务与 `prompt_sync_runs`）；**[收尾核对 2026-12-05]** 控制台 `console/src/pages/specs/*.ts` 已无 `unavailable(...)` 调用，本行所列功能键均已接线（审计 2026-12-05 §F） |
| 43 | partial | `agents` 的 `identity_providers`、`agent_keys`、`agent_spend`，`memory`、`skills`、`workflows`、`claude-code-plugins` 的功能键，`model-hub-table` 的 `claude_code_plugin_toggle`；`playground` 的 agent builder、compliance、systemone、realtime 与 MCP、向量库挂接列为不可用；**[收尾核对 2026-12-05]** 控制台 `console/src/pages/specs/*.ts` 已无 `unavailable(...)` 调用，本行所列功能键均已接线（审计 2026-12-05 §F） |
| 44 | done（有限制） | 管理（变更）模式的邀请确认在无邮件传输的被测网关上无成功路径 |
| 45 | done（待检查点运行） | 每个页面批一个 spec：`top`、`tenancy`、`admin-panel`、`models`、`usage`、`integrations`、`platform`（`console/e2e/<batch>.spec.ts`，共用 `support/pages.ts`，页面、权限与函数键取自 `pages.json` 与 `/admin/v1/me`），跨页 `routes.spec.ts`（`csp_has_zero_violations_on_every_route`、`color_contrast_and_focus_visibility`、`three_states_for_every_page`），Rust 侧 `console_e2e::{top, tenancy, admin_panel, models, usage, integrations, platform, csp_has_zero_violations_on_every_route, color_contrast_and_focus_visibility, three_states_for_every_page}`。未运行（无 node_modules）；写入流程只有 api-keys、credentials、cost-tracking、logs、prompts、spend-export、change-password、aria 有专门 spec |
| 46 | done | 九个计划用例已写（`p10_wiring`）；`rbac_capabilities_replace_the_platform_table` 改写为 `app::inference::controls` 下的平台表形态用例（D28）；`/admin/v1/access-groups` 只挂租户路由（集成笔记 Second pass 2）；agent 路由挂在管理侧（D22） |
| 46b | done | 只有 platform_admin 可导入（D24）；`billing_import_records` 摘要表；已知限制：`shadow_eval_job` 作用域 id 假设为 job ULID，无生产者可核对 |
| 47 | done（文档） | 设计回写已落入设计各处、计划 D21 至 D28、路线图 P10 节与 live 表、`adr_046`；附录 A 的行状态保持"实现中"（见开头说明） |
| 48 | done（待检查点） | `tests/test_suite/suite/p10_closure.rs`（九个聚合用例中的八个）与 `fixtures/admin/samples/audit.toml` 已写；需要运行网关的两个用例（每个写样例写一条审计、secret canary）在 `http_identity::admin_samples`，因为其 rig 只在该模块可见；Step 4 数字待填，Step 4b 的 `xtask parity` 工具层已在树内（`xtask::parity`），回填 `docs/parity/ledger.toml` 未做 |

### 控制台未提供的功能键（来源：`console/src/pages/specs/*.ts` 中的 `unavailable(...)`）


**[收尾核对 2026-12-05]** 本节已过期：`console/src/pages/specs/*.ts` 中已没有 `unavailable(...)` 调用（`helpers.ts` 只保留类型定义），下列功能键均已接线。
这些功能键在页面里显示"not available"并写明缺少的路由，且各自计入欠账。`access-groups.group_budget`、`budgets.referrers_update_together`、`organizations.teams_under_org`、`projects.model_quota`、`teams.team_keys`、`admin-panel.plugin_list_and_enable`、`models-and-endpoints.smart_router_config_test_validate`、`usage.subscription_accounts`、`cost-optimization.router_benchmarks`、`cost-optimization.shadow_eval`、`guardrails-monitor.compliance_checks`、`guardrails.cel_rule_test`、`guardrails.realtime_test`、`vector-stores.rag_ingest`、`vector-stores.retrieval_test`、`vector-stores.credentials_selector`、`agents.identity_providers`、`agents.agent_keys`、`agents.agent_spend`、`memory.list_edit_delete_by_user_and_team`、`skills.hosted_skills`、`skills.plugin_marketplace_register_toggle_delete`、`model-hub-table.claude_code_plugin_toggle`、`workflows.runs_list_detail_events_messages`、`connect.client_config`、`mcp-oauth-callback.exchange_and_close`、`model_hub` 与 `model_hub_table` 的 `public_catalog_cards`、`table_view`、`works_without_login_when_enabled`。另有页面级缺口：`chat` 的 `mcp_attach`（无挂接契约）、`moyai` 与 `telemetry`（只做开关隐藏，OD-14）。每一项缺少的路由名在对应 spec 行与台账 pages-wiring 段（"Still not available"）里。

### live 欠账

见上文"live 与欠账"表，登记处为 `docs/superpowers/live-acceptance-register.md`：§95（P10 控制台脚手架）、§98（页面批）、§99（运维面）、§100（请求日志链）、§103（数据页批）。**未在登记册里有 P10 专节的批次**：p10-tenancy、p10-spend、p10-models、p10-maintenance 的 live 或未验证项（台账各段"debts"、`Mutants of SQL text were not run`、导入后下游 usage 事件重复）只写在台账里，应在检查点后补登记册或明确"无欠账"。

### parity 状态

- 夹具：`tests/test_suite/fixtures/admin/parity/` 已有 g11、g26、g27（两份）、g28（三份）、g29、g32、g33（四份）、g34、g35、g38、g42（两份）、g43、g48、g49（两份）共 22 份，各自配 `api_http::legacy_route_parity` 一类用例（行数、唯一性、处置值、`route` 目标在管理文档中存在）。**没有** g50 的文档与根路径夹具，没有 `fixtures/admin/samples/*.toml`，没有 `p10_closure` 聚合测试。 **[收尾核对 2026-12-05]** 本条已过期：`g50-docs.toml` 已存在（11 行运行时注册路由），`fixtures/admin/samples/` 已有样例文件，`tests/test_suite/suite/p10_closure.rs` 已写；夹具目录现有 41 份。
- 附录 A.2、A.3.11 行状态：未改。回填 `docs/parity/ledger.toml`（现仅 31 字节）与运行 `xtask parity --profile rc` 依赖 P12 Task 5 的工具层，**工具层落地后补做**（Task 48 Step 4b 的顺延记录）；阶段退出条件含本步的顺延记录。 **[收尾核对 2026-12-05]** `docs/parity/ledger.toml` 已回填（约 290 KB），`xtask parity` 工具层已在树内；`--profile rc` 运行属审计 §F 的 P12 Task 43，未做。
- 待复核的处置（台账原文）：`g33-spend.toml` 中 `aggregated/*` 与 spend logs 行；`/tag/{distinct,list,new,update,delete,info}` 指向 `branch:p10-tenancy`，合并后需核对目标存在；`/management/v1/teams/{id}/members/bulk_delete|bulk_update`、`/team/permissions_*`、`/team/metadata_schema`、`/access_group/{g}/budget`、`/budget/settings` 为 `not_applicable`；`/provider/budgets` 为 `other_phase`。

### 需要代码改动的项（2026-12-02 已写，等待检查点编译与运行）

1. 已写：`ops_wiring.rs` 的 `ServerProbe` 读丢弃计数（`DropWindow`），配置键 `[request_log] drop_warning_window`、`drop_warning_threshold`。
2. 已写：`tools/{id}/logs` 接到请求日志查询（`tools::logs_router`），trace 读取路由按 P9 Task 53b 写成。
3. 已写：`p10_closure.rs`、`suite/main.rs` 挂接、`fixtures/admin/samples/audit.toml`、`http_identity::admin_samples`。
4. `AdminResource::McpAccessGroups`：集成笔记写它无使用者，核对当前树（`git grep McpAccessGroups -- crates tests` 无命中）该变体已不存在，无需处理。
5. 设计与代码对照：agent 管理路由挂在 `Role::All` 与 `Role::Admin`（`crates/server/src/startup.rs:923-933`、`1033`、`2655-2665`），不是只有 `Role::All`；设计与 D22 已按代码写。若要收紧到只有 `Role::All`，需改 `startup.rs`。

**订正（2026-12-02，收尾文档批）**：第 1872 行"`docs/parity/ledger.toml`（现仅 31 字节）"已过期。树 `989c3bd317` 里该文件为 148,737 字节，`xtask parity` 的工具层也已在树里（`xtask/src/parity/`），所以"工具层落地后补做"的前提已满足；该顺延项现在只差在合并后的树上运行 `xtask parity --profile rc`（尚未运行，整棵合并树尚未编译）。台账行与 A.2 状态的对应关系见 P12 账本"2026-12-02 status correction"一节。上文原句保留，不回改。

## 设计 ↔ 计划对照表（逐节补行，2026-12-05）

主表沿用上文，未改动。本表补齐 spec（`docs/superpowers/specs/2026-10-31-rust-rewrite-design.md`）每个 `##`/`###` 小节中主表没有以 `§<节号>` 列出的 47 节，每节一行。判定方法：在本计划正文（对照表以外）查找该节及其子节的 `§` 引用，按所在的任务标题归入"计划内"；没有引用的记"不在计划内"，并按路线图"设计 ↔ 计划对照表"的阶段列写明交付归属。"引用其他阶段已交付的内容"表示本计划在任务或说明中引用该节（接口、前置条件或约束），交付仍归路线图所列阶段。

| 设计条目 | 本计划中的对应 | 归属与说明 |
|---|---|---|
| §1 意图与背景 | 不在计划内：跨阶段约束或总述，本计划不单独排任务（计划正文无 §1 及其子节的引用） | 路线图 跨阶段→P12 |
| §2 目标 / 非目标 / 反目标 | 计划内（跨阶段约束，本计划遵守）：「Global Constraints」一节 | 路线图 跨阶段 |
| §2.1 目标（V1 = 一刀切上线版本 = 全量能力对等） | 不在计划内：跨阶段约束或总述，本计划不单独排任务（计划正文无 §2.1 及其子节的引用） | 路线图 跨阶段→P12 |
| §2.2 非目标 | 不在计划内：跨阶段约束或总述，本计划不单独排任务（计划正文无 §2.2 及其子节的引用） | 路线图 P11（+跨阶段约束） |
| §2.3 反目标（技术上能跑但视为失败） | 不在计划内：跨阶段约束或总述，本计划不单独排任务（计划正文无 §2.3 及其子节的引用） | 路线图 跨阶段 |
| §2.4 零 Python 范围与许可证约束 | 计划内（引用其他阶段已交付的内容，不在本计划交付）：「Global Constraints」一节 | 交付归属 P0（+P11、P12） |
| §3 约束 | 不在计划内：跨阶段约束或总述，本计划不单独排任务（计划正文无 §3 及其子节的引用） | 路线图 P0（跨阶段约束） |
| §4.2 一次推理请求的生命周期 | 计划内（引用其他阶段已交付的内容，不在本计划交付）：Task 29 | 交付归属 P3（+P4） |
| §4.3 请求标识与响应头 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §4.3 及其子节的引用） | 交付归属 P0（+P3） |
| §5 Workspace 与分层 | 计划内（引用其他阶段已交付的内容，不在本计划交付）：「Global Constraints」一节 | 交付归属 P0 |
| §5.1 最终目录结构 **[设计方决定]** | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §5.1 及其子节的引用） | 交付归属 P0 |
| §5.2 依赖规则（由 CI 中的 `cargo deny`/自定义检查固化） | 计划内（跨阶段约束，本计划遵守）：「Global Constraints」一节 | 路线图 P0（跨阶段） |
| §5.3 运行时并发模型 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §5.3 及其子节的引用） | 交付归属 P1（+P3） |
| §6.4 用量与成本 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §6.4 及其子节的引用） | 交付归属 P0（+P2、P5、P8、P9） |
| §6.5 领域错误 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §6.5 及其子节的引用） | 交付归属 P0（+P3） |
| §6.6 状态机 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §6.6 及其子节的引用） | 交付归属 P0 |
| §7 Provider 层 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §7 及其子节的引用） | 交付归属 P3 |
| §7.1 协议族 + 显式桥接 **[设计方决定]** | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §7.1 及其子节的引用） | 交付归属 P3 |
| §7.2 Provider 端口（`litellm-ports::provider`） | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §7.2 及其子节的引用） | 交付归属 P3 |
| §7.3 Provider 覆盖策略 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §7.3 及其子节的引用） | 交付归属 P5（+P3） |
| §7.4 声明式 provider spec | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §7.4 及其子节的引用） | 交付归属 P3 |
| §7.5 网关级桥接矩阵 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §7.5 及其子节的引用） | 交付归属 P3 |
| §8.2 准入控制（Admission） | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.2 及其子节的引用） | 交付归属 P0（+P2） |
| §8.3 Router（app::router） | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.3 及其子节的引用） | 交付归属 P0（+P3） |
| §8.4 推理管道（app::inference） | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.4 及其子节的引用） | 交付归属 P3 |
| §8.5 响应缓存（app::cache + infra） | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.5 及其子节的引用） | 交付归属 P3（+P9） |
| §8.6 插件扩展点（ports::plugin）**[设计方决定]** | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.6 及其子节的引用） | 交付归属 P3 |
| §8.8 成本与模型目录 | 计划内（引用其他阶段已交付的内容，不在本计划交付）：Task 19 | 交付归属 P0（+P1） |
| §8.10 MCP 网关（app::mcp + infra-mcp） | 计划内（引用其他阶段已交付的内容，不在本计划交付）：Task 37 | 交付归属 P7 |
| §8.13 凭证与 Secret | 计划内（引用其他阶段已交付的内容，不在本计划交付）：Task 16、Task 22、Task 28 | 交付归属 P1 |
| §8.15 Responses 状态存储 **[决定，网关自存]** | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.15 及其子节的引用） | 交付归属 P4 |
| §8.17 授权机制 **[决定：实现授权机制；细节为设计方决定]** | 计划内（引用其他阶段已交付的内容，不在本计划交付）：「开放决策（**[待设计方决定]**，附推荐与理由）」一节、Task 9、Task 12、「P10 收尾记录（Task 47、48 的文档部分，2026-12-02）」一节；子节 §8.17.4 托管 admin MCP（裁定 53）由 admin-routes-leftovers 车道在本计划交付（主表 §8.17.4 行） | 交付归属 P6（§8.17.4 为 P10 车道） |
| §8.18 端点族与管道形态 | 计划内（部分）：子节 §8.18.3 C 表 Gemini 托管 agents 由 admin-routes-leftovers 车道在本计划交付（主表 §8.18.3 C 行）；其余子节本计划没有任务 | 交付归属 P4（§8.18.3 C 的 Gemini 托管 agents 为 P10 车道） |
| §8.19 callback 集成 | 计划内（部分）：子节 §8.19.5 外部日志回放由 admin-routes-leftovers 车道在本计划交付（主表 §8.19.5 行）；其余子节本计划没有任务 | 交付归属 P8（§8.19.5 为 P10 车道） |
| §8.20 guardrail 框架 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.20 及其子节的引用） | 交付归属 P8 |
| §8.22 告警 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.22 及其子节的引用） | 交付归属 P8 |
| §8.24 智能路由 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.24 及其子节的引用） | 交付归属 P9 |
| §8.27 交付物（CLI、部署、扩展） | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.27 及其子节的引用） | 交付归属 P11 |
| §10 非功能需求 **[设计方决定，待基准验证]** | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §10 及其子节的引用） | 交付归属 P0-R（+P12） |
| §11 测试策略 | 计划内（跨阶段约束，本计划遵守）：Task 48 | 路线图 跨阶段（P0 起） |
| §12 移植矩阵（官方 crate → 新 crate） | 不在计划内：跨阶段约束或总述，本计划不单独排任务（计划正文无 §12 及其子节的引用） | 路线图 跨阶段 |
| §13 一刀切上线 | 计划内（引用其他阶段已交付的内容，不在本计划交付）：Task 46b | 交付归属 P12 |
| §13.1 灾备 | 计划内（引用其他阶段已交付的内容，不在本计划交付）：Task 46b | 交付归属 P12（+P1） |
| §15 风险 | 不在计划内：跨阶段约束或总述，本计划不单独排任务（计划正文无 §15 及其子节的引用） | 路线图 跨阶段（P0-R） |
| §16 设计 Review 记录（三轮） | 不在计划内：跨阶段约束或总述，本计划不单独排任务（计划正文无 §16 及其子节的引用） | 路线图 不产生任务 |
| §16.1 原待定事项及其决定 | 不在计划内：跨阶段约束或总述，本计划不单独排任务（计划正文无 §16.1 及其子节的引用） | 路线图 跨阶段 |
| §17 留给实现者的事项 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §17 及其子节的引用） | 交付归属 P0-R |

### 双向审查结论

本节是本计划唯一的双向审查结论，合并了两次审查：docs-closeout lane 的逐节补行审查，与 admin-routes-leftovers 车道（含其后 agent-definitions 车道补的 agent 拆分行）的车道条目审查。admin-routes-leftovers 车道原在主表之后另列了一张"不在本计划内的设计小节"表（44 行）与一段双向审查结论；该表的 44 个节号全部包含在本表的 47 行中，合并时删除该表，以本表为准（两表对 §2、§2.4、§4.2、§5、§5.2、§8.8、§8.10、§8.13、§11、§13、§13.1 的判定不同：该表一律记"不在计划内"，本表按计划正文的引用记"计划内（引用其他阶段或跨阶段约束）"，本表的判定有逐行依据，取本表），其审查结论并入下文。

**核对范围**（2026-12-05）：docs-closeout lane 核对 spec 全部 `##`/`###` 小节、本计划全部 53 个任务标题、上文主表、反向表与本表、路线图对照表的阶段列；admin-routes-leftovers 车道核对其在主表新增的正向条目（§8.17.4、§8.19.5、§8.23.17、§8.18.3 C、§8.26.5 与裁定 67 的两行、附录 A.2 余项）与反向表的车道行；agent-definitions 车道把主表"§8.26.5（裁定 67，agent）"行由"不在本车道内"改为本车道交付，反向表补一行。

**正向（设计 → 计划）**：主表已覆盖的小节不变；本表补入 47 节，其中计划内 14 节（含本计划车道交付子节的 3 节：§8.17 的 §8.17.4、§8.18 的 §8.18.3 C、§8.19 的 §8.19.5；跨阶段约束 3 节；仅引用其他阶段 8 节），不在计划内 33 节，每节写明原因与归属。计划内各行的归属由引用所在的任务标题或说明节得出，已逐行人工浏览确认引用指向该节；引用在任务以外的说明节（如 Global Constraints、裁定汇总）时记为该节。admin-routes-leftovers 车道的每个主表条目都有该车道的提交与用例（见进度台账"admin-routes-leftovers"一节），agent-definitions 车道的 agent 拆分行见 P9 进度台账裁定 63 跟进一节。

**反向（计划 → 设计）**：本计划每个任务标题的编号都出现在对照表的首列或末列（范围写法按"a 至 b"展开后核对），没有无法追溯到设计条目的任务，无超范围项。两个车道行（admin-routes-leftovers、agent-definitions）的每个提交都能追溯到反向表所列条目；越出管理面文件的改动（schema.sql 的 outbox kind、domain authz、server 配置与启动、alerting dedup、integration 端口、mcp 公共函数可见性、resources/misc.rs）均由上述条目要求，逐项列在台账。

**不匹配清单与处理**：
- 无。"不在计划内"的各节在路线图中均归其他阶段，或属跨阶段约束与总述，本计划不承担交付；§8.17、§8.18、§8.19 只有上述子节由本计划车道交付，其余子节仍归原阶段。

结论：双向无未处理项；`~/.claude/hooks/check-plan-traceability.sh` 的 C3、C4 对本计划通过。

## 设计 ↔ 计划对照表补行（ruling 96，closure-docs lane，2026-12-06）

复审 2026-12-06c M7（T11）：ruling 96 只出现在页面规格行，没有对照表行。

| 设计条目 | 计划任务 / 实现 | 状态 |
|---|---|---|
| §8.25.2 `/moyai` 与 `telemetry` 页行、附录 A.3.11 moyai 与 telemetry 行（[用户裁定 2026-12-06：ruling 96]）：静态不适用提示，只显示固定文案、不调用任何 API，导航仍隐藏；`pages.json` 功能键 `not_applicable_notice`，`api` 为空 | console `src/pages/registry.tsx` 的 `FlagPage`；vitest 用例 `moyai::not_applicable_notice`（`console/src/pages/top.test.tsx`，断言除 `/ui/v1/config` 与 `/admin/v1/me` 外无请求）、`telemetry::not_applicable_notice`（`console/src/pages/platform.test.tsx`），由 `console::pages_top`、`console::pages_platform` 的 vitest 套件运行（live 欠账见 `docs/parity/live_debts.toml`） | 已实现 |

### 双向审查结论（ruling 96 补行）

**核对范围**：设计 §8.25.2 两行与附录 A.3.11 两行中 ruling 96 段；本计划控制台页面任务。**正向**：一行覆盖四处同文的裁定段。**反向**：回指上述四处。**不匹配清单**：无。
