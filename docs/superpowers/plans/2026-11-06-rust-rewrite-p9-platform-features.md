# P9 平台功能与智能路由 Implementation Plan

> **收尾勾选（2026-12-05，docs-closeout）**：按审计 `audit-final-2026-12-05.md` §F 判为 DONE 的任务，其步骤复选框已全部勾选；PARTIAL、NOT DONE、WAIVED、BLOCKED 的任务保持未勾选。勾选只表示代码与本机用例已交付，live 验收欠账不由勾选表示，见 `docs/superpowers/live-acceptance-register.md`。

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 交付设计 §8.23（除 §8.23.11、§8.23.15、§8.23.18、§8.23.23）的全部平台功能（prompt 管理、策略引擎、decisions 与 extraction 与 systemone、skills、memory、harness 与 code interpreter、A2A 与 agent registry、RAG、search tools、压缩、workflows、Claude Code 插件市场、公共目录、beta header 目录、subscription accounts、UI 插件、compliance）、§8.24 的五种智能路由与 provider 预算路由、tag 路由、请求优先级队列、shadow eval，以及 §8.5 的语义缓存与对象存储缓存，并关闭路线图登记给 P9 的全部转来项。

**Architecture:** 纯规则进 `domain::platform::*`、`domain::smart_routing::*`、`domain::decisions`、`domain::rag`、`domain::sandbox` 的纯函数（匹配、排序、继承、打分、状态机、切块、golden 表驱动），端口进 `ports::platform` 与少量专用端口，PG 实现进 `infra-postgres`，用例进 `app::{prompts, policy, agents, sandbox, subcall}` 与 `app::platform::*`，智能路由作为管道在准入之后、缓存查找与候选选择之前的 ⓪ 步骤接入。所有运行中产生的模型调用只经 `app::subcall::SubCallRunner` 三条入口（进程内管道入口、附属 operation 执行、同请求 part），因此没有任何子调用能绕过准入与硬预算。harness 与 code interpreter 的用户负载只在 P7 的 `sandbox-runner` 中执行，网关进程不 spawn、不持有 docker socket、不持有任何 sandbox 后端凭证。

**Tech Stack:** 沿用 P3 至 P8 依赖（Rust 1.98.0 edition 2024、tokio、axum 0.8、sqlx 0.8.6、redis 1.8、`regex`、`rand`、`jiff`、`rust_decimal`）。新增依赖由第一个使用它的任务加入 workspace 与本 crate，选型依据写进该任务的提交正文：`minijinja`（Task 6，设计 §8.23.1）、`zip` 与 `pdf-extract` 或 `lopdf`（Task 16，设计 §8.23.4、§8.23.8）、`bm25` 相关只用自写纯函数（Task 35，不引入依赖）。外部（全部 live，按 E-LIVE-1 skip）：各 provider、搜索厂商、向量库、A2A agent、对象存储、托管沙箱、真实 CLI 镜像、Entra、git 托管平台，见"live 与欠账"一节。

**Spec:** `docs/superpowers/specs/2026-10-31-rust-rewrite-design.md`。P9 覆盖 §8.23.0 至 §8.23.10、§8.23.12 至 §8.23.14、§8.23.16、§8.23.17、§8.23.19 至 §8.23.22、§8.23.24 至 §8.23.26、§8.24 全部、§8.5 的语义与对象存储后端、§8.11.6（策略与 prompt）、§8.11.7、§16.1 #2 至 #5、§12 的语义与对象缓存行、§6.4 的 sandbox 覆盖价、附录 A.2 平台域各行、A.3.3.1 的 D-S1 与 max_iterations_limiter、A.3.4 的语义与对象缓存后端、A.3.6 的智能路由与 provider 预算路由与 `request_priority`、A.3.9。路线图：`docs/superpowers/plans/2026-11-01-rust-rewrite-roadmap.md` 的 P9 节、"P2 转来的承接项"、"后台任务归属"与"live 验收欠账登记"。前序计划：P3 `docs/superpowers/plans/2026-11-02-rust-rewrite-p3-inference-router-providers.md`（D41、D46、E-T45-1、E-LIVE-1）、P4 `2026-11-05-rust-rewrite-p4-endpoint-families.md`（OD-2、OD-3、Task 12、14、15、23）、P5 `2026-11-05-rust-rewrite-p5-provider-families.md`（Task 4、5、17、40 至 42，OD-2、OD-3）、P6 `.worktrees/rust-rewrite-trackc` 的 `docs/superpowers/plans/2026-11-02-rust-rewrite-p6-identity-sso-license.md`（Task 13、15、29、30，比 trackb 版新）、P7 `2026-11-05-rust-rewrite-p7-mcp-sandbox.md`（Task 5、7、33 至 37、OD-2）、P8 `2026-11-05-rust-rewrite-p8-integrations-observability.md`（OD-1、Task 8、39、40b、42、43、62）、`docs/superpowers/live-acceptance-register.md`。

## Global Constraints

- 工具链 `1.98.0`、edition 2024。**一切 cargo 命令带 `--profile release-fast`，并以 `lockf -k /Users/aidenpan/RustroverProjects/litellm/.worktrees/.cargo-compile.lock` 为前缀**（各轨共享一把锁，同一时刻只有一个编译）。
- **唯一测试入口** `cargo test --profile release-fast --test test_suite`（package `litellm-test-suite`）。测试只在 `tests/test_suite/`，生产代码无 `#[cfg(test)]`，临时目录在 `dist/test_suite/<用例名>/`。
- **不用模拟数据（沿用 P3 D2、E-LIVE-1）**：PG 与 Redis 一律真实服务，prompts、policies、skills、memory、agents、会话、队列、rollup、bandit 状态不写内存版 repo。**窄例外（本计划 D2）**：没有凭证就无法接触真实厂商与托管服务，因此 git 托管平台、A2A agent、搜索厂商、向量库（Qdrant）、对象存储、e2b 与 opensandbox、decisions provider、CLI harness 用 `tests/test_suite/src/` 下按公开线协议实现的**本机可控假对端**或脚本化的 Rust 测试二进制覆盖协议路径。假对端只验证本仓发出的请求构造、签名、限额、重试与错误分类，响应夹具取自公开文档示例并在 `fixtures/<family>/SOURCE.toml` 写明出处与日期，**不冒充厂商行为**。依赖真实字节的验收一律写成 live 用例，经 `litellm_test_suite::live::{require, evaluate, skip_log}` skip，对应验收行保持"实现中"。类型化桩（`StubChat`、`StubDecisions`）沿用 P3 窄例外，限定"用例给定 usage 数字，只验证结算算术与控制流"。
- **本机安装任何开源服务（Qdrant、Valkey 搜索、GitLab、Keycloak、Ollama、真实 CLI 镜像、Docker、Kubernetes 等）都必须先问用户**，计划与任务里一律写"需用户确认后才装，默认 skip 登记欠账"。
- **测试不得钉住第三方事实**：端点路径、默认主机、头名、价格由适配器声明或夹具 `SOURCE.toml` 引用，断言写"请求落在声明的 base 加 path、头来自声明"，不在断言里重复厂商字面量。设计里本仓自己定的值（阈值、上限、默认值、错误码）可以写成字面量。
- 每个库 crate 根 `#![deny(warnings)]`、`#![forbid(unsafe_code)]`。clippy 带 `-D warnings`。生产代码禁止 `unwrap/expect/panic!/todo!/unreachable!`、禁止 `let _ = fallible()`、禁止索引切片。无 dead code，自己的改动产生的孤儿同步清理。SSOT：同一能力只有一个实现（无 `_v2`、无并存旧入口，相似度只有 `domain::platform::similarity`，错误码只有 `PlatformError::code`，子调用只有 `SubCallRunner`）。
- **分层**（§5.2，`xtask deps` 强制）：`app` 不依赖任何 infra，`api-http` 只依赖 util、protocol、domain、app，`api-http` 不得引用 `app::subcall`。`sandbox-runner` 只依赖 util、domain 与 `ports::sandbox`，不依赖 app 与 api-http。新建 crate（`infra-prompt-sources`、`infra-documents`、`infra-a2a`、`infra-cache-semantic`、`infra-cache-object`）同步更新根 `Cargo.toml` members 与 `xtask deps` 分类表。
- **SQL/DDL**：只用 `sqlx::query!` 族宏，禁止动态 SQL 与 `SELECT *`。`scripts/schema.sql` 唯一，无迁移，顺序"改 `schema.sql`、`xtask db-reset dev`、改 Rust、`xtask sqlx-prepare`"，DDL 单独先提交 `chore(db): <subject>`，只有 Task 1、2、3 修改 `schema.sql`。**迁移不得改写行**，本计划 DDL 只加表、加列、加约束。
- **共享 PG/Redis 安全**：只用名称匹配 `^litellm_rust_[0-9a-f]{8}_(dev|tpl|t_[0-9a-z]{26})$` 的库，Redis 键在 `lgwtest:<wstag>:` 下，禁止 `FLUSH*`、`KEYS`、`CONFIG SET`、`CLIENT PAUSE`、`DEBUG`、`SHUTDOWN`。
- **Secret 纪律**：credential、`static_headers`、plugin_key、kill switch 密钥、会话回调 key、外部源令牌、runner 请求令牌、后端 API key 只以 `util::secret::SecretValue` 或只在调用栈内的字节持有，绝不进入日志、span、错误文本、`Debug`、审计 `details`、`event_outbox`、`event_payloads`、指标标签、API 响应。配置里只存 `credential_id` 引用。
- **正文纪律**：prompt 变量、skill 内容、memory 值、检索上下文、会话状态、原文缓存、重放正文只以 team DEK 加密落 PG 或 Redis，日志与审计只含哈希与计数。Redis 中含正文的状态（压缩原文、语义缓存条目、会话分类状态、adaptive 反馈、shadow 暂存）的 TTL 一律取 `min(自身 TTL, 组织请求日志保留期, team body_retention_days)`，保留期为 0 即不存（P3 E-T45-1 的规则，扩展到本阶段各存储，OD-10）。
- **外部输入一律不可信**：检索内容、搜索结果、skill 与 prompt 外部源内容、agent card、LLM 分类器与 judge 的输出、工具结果都是数据，不是指令，不得改变网关控制字段，格式不符的输出按失败处理，永不"猜测"。租户可控的 URL（agent、卡片、push、kill switch、外部源、UI 插件）一律经 `UrlPolicy` 在每次建连时校验，不跟随重定向（D15）。
- 不得执行 Python，不得阅读或移植参考仓库 `enterprise/` 与 `litellm/proxy/enterprise/`（§2.4，ENT 能力只按公开行为重写，ENT 行为只取 §8.17.4 与本设计的黑盒描述）。`xtask zero-python` 零命中。需要旧实现样本的验收（OD-17）不在仓库内运行 Python，登记为欠账。
- **编译纪律（CP，沿用 P3 至 P8）**：迭代期只用 `lockf -k … cargo check --profile release-fast -p <crate>`，红灯以 `cargo check --profile release-fast -p litellm-test-suite --tests` 的编译失败确认，不跑测试。任务完成时依次 `cargo fmt --all -- --check`、clippy、（含 `query!` 的任务）`xtask sqlx-prepare --check`、`xtask zero-python`、`xtask deps`、（需要 `ServerProcess` 的任务）`cargo build --profile release-fast -p litellm-server`，最后**一次**过滤测试 `cargo test --profile release-fast --test test_suite <filter>`。运行测试前 `sysctl -n vm.loadavg` 1 分钟负载须小于 30。报错一次读完、统一修复后只重跑一次。控制方每个合并检查点跑一次全量门禁。磁盘占用超过 90% 或收到内存告警时暂停编译并报告用户。
- **提交**：`<type>(<scope>): <subject>` 加空行加正文加空行加 `Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>`，subject 小写开头，只在本地提交，不 push。

**编译次数预算**：Task 1 至 3 各一次 `db-reset` 加 `sqlx-prepare`，纯 domain 任务（4、6、10、14、27、38、40、43 的 domain 部分）各 1 次 CP 测试运行，其余代码任务各 1 次 CP 测试运行，含 `query!` 的任务（7、11、13、17、18、19、28、32、39、42、44b、45、46、47、49、50、51、52）各加 1 次 `sqlx-prepare`，需要 `ServerProcess` 的任务（Task 54）加 1 次 `cargo build -p litellm-server`，Task 56 全量 clippy 1 加 build 1 加 test 1 加 llvm-cov 1。驱动批次任务（15b、15c）每个只算 1 次 CP 测试运行，批内各 provider 用 `cargo check` 迭代。超出时在该任务提交正文写明原因。

## Review Focus

设计隐含、主路径测试不会自然覆盖、最可能伤到使用者的十二类情况，已作为测试加入所属任务（多于模板的五条，因为路线图点名了更多安全类）：

1. **租户隔离（prompt、skills、memory、RAG、检索状态）**：两个组织使用相同名称、相同 session id、相同 key 时互不可见、互不影响，不能经 409、404 与 403 的差异或共享 Redis 键泄漏存在性。全局资源只经 grant 对组织可见。-> Task 7 `org_private_prompt_is_invisible_to_other_orgs`，Task 11 `org_private_attachment_never_matches_another_org`，Task 17 `foreign_team_skill_read_and_delete_are_404`，Task 18 `same_key_in_two_orgs_neither_conflicts_nor_leaks_existence_via_409`，Task 33 `foreign_vector_store_id_anywhere_in_the_request_is_404`，Task 36 `semantic_namespace_isolates_teams_groups_and_config_versions`，Task 41b `session_state_is_isolated_per_org_for_the_same_session_id`，Task 44c `session_affinity_is_isolated_per_org_for_a_global_router_group`，Task 55 `tenant_isolation::matrix_covers_every_p9_store_and_redis_keyspace`。
2. **提示注入边界**：检索内容、skill 内容、外部 prompt 源、LLM 分类器与 judge 的输出、变量值里的角色标记、搜索结果、tool 结果都是不可信数据，不能提升为 system 角色、不能绕过 guardrail、不能改写网关控制字段。-> Task 34 `retrieved_context_is_a_user_role_message_never_system_or_tool_result` 与 `retrieved_context_is_inspected_by_pre_call_guardrails_like_user_text`，Task 26 `skill_content_is_injected_as_system_text_and_never_as_tool_results_or_instructions_from_the_user_turn`，Task 8 `variable_role_injection_is_rejected`，Task 41 `classifier_output_must_parse_to_a_tier_or_it_is_a_failure_never_a_guess`，Task 46 `judge_output_not_matching_the_schema_is_an_error_attempt_never_a_preference`，Task 13b `brand_name_cannot_break_out_of_the_discovery_prompt_into_other_instructions`，Task 9 `external_content_is_stored_as_a_template_and_compiled_before_use`。
3. **harness 与 sandbox 的隔离执行与资源上限**：子进程环境没有宿主与网关凭证，egress 默认拒绝且永远拒绝元数据与集群内网，失陷的 runner 不能多记账、不能用会话 key 访问推理之外的路由，进程组不残留。-> Task 23 `child_env_has_no_gateway_cloud_or_host_credentials_and_only_the_callback_token` 与 `sigterm_then_sigkill_after_5s_leaves_no_orphan_process_group`，Task 20 `egress_allowlist_with_metadata_or_cluster_range_is_rejected_even_for_platform_admin`，Task 21 `session_key_is_refused_on_admin_and_mcp_routes`，Task 22 `runner_report_above_the_remaining_reservation_is_clamped_and_alerted`，Task 26 `code_exec_session_mounts_skill_files_read_only_and_has_no_network_by_default`，Task 25 `file_read_rejects_traversal_symlink_escape_and_absolute_paths`。
4. **A2A 的 SSRF 与身份传递**：card、调用、push、kill switch 的目标指向私网、元数据地址、DNS 重绑定、重定向时拒绝，客户端凭证不转发给 agent，网关身份头只由网关设置，授权数据缺失时拒绝而不是放行。-> Task 29 `card_url_to_a_metadata_address_or_private_range_is_refused`、`dns_rebinding_between_card_fetch_and_call_is_refused`、`outbound_requests_never_carry_the_callers_authorization_or_cookies`，Task 28 `kill_switch_to_a_private_range_or_metadata_address_is_refused`，Task 27 `client_x_litellm_headers_are_dropped_and_identity_headers_are_gateway_set` 与 `there_is_no_fail_open_branch_on_missing_data`，Task 30 `agent_authorization_failure_to_load_the_snapshot_is_503_never_allow`，Task 31 `managed_identity_cannot_reach_admin_or_billing_routes`。
5. **策略引擎的绕过与 fail-open 或 fail-closed**：敏感内容被切到两个流式 chunk、藏在 tool 参数里、被 pipeline 与独立 guardrail 两条路径检查出不同结果、策略引用的 guardrail 被删除、普通 key 临时套用 draft 策略时，都不能放行。-> Task 12 `secret_split_across_chunks_is_blocked_in_buffered_mode`、`tool_arguments_and_nested_content_reach_pipeline_steps`、`pipeline_inspects_the_same_positions_as_a_standalone_guardrail`、`fail_open_step_error_is_counted_and_never_silent`，Task 11 `deleted_guardrail_in_snapshot_fails_closed_503_with_alert` 与 `request_uuid_policy_requires_policy_test_permission`。
6. **秘密不入日志与 Debug**：金丝雀串放进所有凭证与令牌后跑完整流程，在任何出口都找不到。-> Task 55 `secret_canaries::no_canary_appears_in_any_sink_after_the_full_p9_flow`，Task 9 `source_credentials_never_appear_in_logs_debug_or_errors`，Task 21 `session_key_plaintext_is_never_returned_logged_or_persisted`，Task 52 `plugin_key_never_appears_in_api_responses_logs_or_debug`，Task 28 `agent_secrets_never_reach_logs_or_audit_details`，Task 24 `hosted_backend_api_key_never_reaches_the_sandboxed_process_env_or_logs`。
7. **PII 与正文保留期**：缓存、压缩原文、会话状态、重放暂存的 TTL 取三者最小值，保留期为 0 即不存且功能优雅退化而不是报错。-> Task 36 `zero_retention_means_no_semantic_put` 与 `ttl_is_the_minimum_of_cache_ttl_log_retention_and_body_retention`，Task 35 `retention_zero_means_no_original_is_stored_and_the_request_passes_unchanged`，Task 41b `session_state_is_sealed_and_expires_by_the_minimum_retention`，Task 42 `session_feedback_is_sealed_expires_in_24h_or_the_minimum_retention`，Task 46 `staged_body_is_sealed_expires_by_the_minimum_retention_and_zero_retention_means_withheld`。
8. **成本与计费口径**：每个子调用是独立 operation，硬预算不被绕过，预算拒绝子调用时按各自规则退化而不是让父请求失败或静默吞掉，请求数只计 `origin = user`，请求级总额等于事件之和。-> Task 5 `hard_budget_denies_the_subcall_not_bypasses_it` 与 `requests_counter_counts_only_origin_user`，Task 44 `router_group_bound_is_the_max_over_authorized_candidate_groups_never_zero`，Task 41 `budget_denied_classifier_is_a_classifier_failure_and_the_parent_request_succeeds`，Task 44 `classifier_group_is_billed_to_the_classifier_group_not_the_target_group`，Task 22 `each_turn_settles_actual_seconds_with_an_incrementing_part_index`，Task 33 `ingest_total_cost_equals_the_sum_of_its_events`，Task 55 `subcall_cost::every_subcall_kind_has_its_own_operation_origin_role_and_a_budget_denial_path`。
9. **取消与断线语义**：客户端断线、父请求取消、runner 失联、SIGTERM 时，长操作被取消并按 `PartialEvidence` 结算，队列成员被移除，不留孤儿预占。-> Task 5 `parent_cancel_cancels_the_in_flight_subcall_and_settles_partial_evidence`，Task 25 `client_disconnect_interrupts_the_turn_and_settles_partial_evidence`，Task 30 `client_disconnect_cancels_the_upstream_stream_and_settles_partial_evidence`，Task 48 `client_cancel_removes_the_member_from_the_queue`，Task 55 `cancel_matrix::every_long_operation_settles_partial_evidence_on_disconnect_and_sigterm`。
10. **资源上限与背压**：zip 炸弹、超大上传、无限队列、并发影子评估、无限 skill、超大公开索引、超长上下文、超大事件，每项都有上限与明确错误，不静默截断也不 OOM。-> Task 16 `zip_bomb_by_total_unpacked_size_is_rejected_before_unpacking_all`，Task 33 `upload_over_512mib_is_cut_off_while_streaming_not_after_buffering`，Task 48 `group_queue_cap_and_per_principal_cap_reject_with_429_without_enqueueing`，Task 46 `concurrency_above_16_is_shed`，Task 17 `public_index_is_capped_at_1000_and_sets_cache_control`，Task 34 `context_is_capped_in_bytes_and_chunk_count`，Task 55 `resource_caps::every_named_cap_rejects_explicitly_and_never_truncates_silently`。
11. **错误表达统一走 AppError**：新错误码只经 `PlatformError`，状态码与错误码单一来源，错误体不回显请求内容。-> Task 4b `every_platform_error_has_a_stable_status_and_code_in_the_openai_and_anthropic_shapes` 与 `platform_error_display_and_debug_never_contain_request_content`。
12. **智能路由状态与外部故障**：Redis 状态读写失败、分类器熔断、embedding 未就绪、tier 全部未授权时，请求要么退化为无状态分类要么按各策略的回退规则返回，授权检查永远照常执行，永不 5xx 于可退化的路径。-> Task 44c `redis_failure_degrades_to_classification_and_authorization_still_runs` 与 `no_authorized_tier_is_403_smart_route_target_forbidden`，Task 41 `breaker_opens_after_failures_cools_30s_and_half_open_lets_exactly_one_probe_through`，Task 39 `profile_edit_invalidates_vectors_by_version_and_pending_routes_to_default`。

---

## 实现现状核对（本计划引用的真实符号，起草时在 `.worktrees/rust-rewrite-trackb` 与 trackc 只读核对）

| 能力 | 真实现状 | 计划处理 |
|---|---|---|
| 管道 | `app::inference::CallPipeline<E, A>::{new, run}`（`pipeline.rs`），`run` 经 `execute` 与 `freeze`：先判控制项与轻量闸门，再 `resolve_requested_model(&snapshot, &principal, E::model(&req))`（`app/src/auth/mod.rs`）得 `Resolution::Resolved(ResolvedModel)`，再 `run_pre_call`，冻结后估算、准入。`Inbound { creds, ctx, headers, body, request_id, cancel }`，`Principal { key, via, org, team, project, user, membership, scopes, key_admission, facts, subject, snapshot_generation }` | Task 5 加 `run_internal`，Task 8 在 `resolve_requested_model` 之前加展开，Task 44 在准入之后加 ⓪ |
| 插件契约 | `ports::plugin::{Plugin, HookSet, PrincipalSummary, CallContextView { principal, group, model, tags, request: Value }, ResponseView, ChunkView, PluginOutcome::{Continue, Reject, Modify}, PluginError}`，插件不能改 `principal`、`group`、`model`、`tags`（`authorization_differs`）；`app::plugins::{PluginBinding { plugin, failure_mode, timeout, mode, requires_full_response, full_buffer_limit }, PluginChain, FailureMode, PluginMode, PluginRejection}` | prompt 展开因需改 `model` 不能是插件（D4）；skills、压缩、code interpreter、baseline 是插件 |
| 缓存 | `app::cache::{ResponseCache::{lookup, store_after_commit}, CacheProvenance, CachedResponse, KeyedControls（含 search_tool、semantic_filter、min_quality_tier）, CacheRequest}`，`ports::cache::{CacheStore::{get, put, delete}, CacheEntry, CacheKey}`，`domain::cache::CachePolicy { enabled, ttl_s }`（`Copy`，`deny_unknown_fields`）；保留期上限已由 P3 Task 45b 落地（E-T45-1）：`domain::cache::{RetentionLimits { org, team }, cache_ttl}`、`ports::cache::{RetentionSource, RetentionError}`，`ResponseCache::new` 末位参数 `retention: Arc<dyn RetentionSource>`，唯一写入点 `ResponseCache::store`，顺序为请求 TTL 与 group TTL 取较小、再取 limits、按整秒向下取整、0 不写，读取路径不查保留，源不可读时不写缓存；生产注入的是 `RetentionNotRecorded`（恒返回全 `None`，`server/startup.rs`），保留期输入列 schema 没有，由 Task 1 加列，Task 4 提供真实 `RetentionSource` 并替换该注入，P10 的 `RetentionPolicy` 消费而不重复定义 |
| Router | `domain::router::strategy::Strategy`（六种，无 `Lar1`）、`RoutingPolicy`（无 `strategy_args`）、`domain::router::health::HealthState::{Healthy, CoolingDown, Probing}`，`app::router::{Router, RouteRequest, RouteDecision}`，`candidates.rs` 已把 deployment `tags` 带入候选 | Task 43、47 扩展 |
| 配置快照 | `ports::config::{ModelGroupRow { kind: ModelGroupKind, settings: Option<GroupSettings> }, GroupSettings { admission, routing, cache, wildcard }, DeploymentRow, RevisionVector}`，`ModelGroupKind::{Exact, Wildcard}`（`domain/src/admission/models.rs`） | Task 38 增 `SmartRouter` |
| 计费枚举 | `OperationRole::{Primary, Attached(AttachedRole), StorageAccrual}`，`AttachedRole` 已含 `GuardrailPre/During/Post/Logging`、`RouterClassifier`、`RouterEmbedding`、`CacheEmbedding`、`ToolFilterEmbedding`、`Compaction`、`RagEmbedding`、`RagVectorSearch`、`RagRerank`，`UsageOrigin` 已含 `User`、`RouterClassifier`、`RouterEmbedding`、`Compaction`、`ShadowEval`、`Judge`、`Harness`、`RagSubcall`、`Estimator`、`Probe`、`System`（**没有** `PolicyTemplateAssist`），`ChargePolicy::{Billable, MeteredOnly}`，`ResourceKind` 含 `Agent`、`SearchTool`、`VectorStore`、`SandboxProfile`，`EndpointFamily` 含 `Search`、`RagQuery`、`RagIngest`、`Skills`，`ServiceUnit::{SandboxSeconds, SandboxSessions}`、`Feature::{SandboxSecond, SandboxSession}`、`BoundUnit::{SandboxSeconds, SandboxSessions}`（输入 `sandbox_max_session_seconds`） | Task 4 增 `PolicyTemplateAssist`；Task 20 核对覆盖价键 |
| 准入 | `ScopeKind::AgentSession` 与 `ShadowEvalJob` 已存在，`RateLimiter::incr_iterations(org, session, max)` 无准入调用方，`AdmissionFailure::code()`（`app/src/admission/mod.rs`）对全部预算拒绝给 `budget_exceeded` | Task 30 |
| 授权 | `domain::authz::{Role（八种）, KeyScope::{Inference, Mcp, AdminRead, AdminWrite, GuardrailsApply, WorkflowsWrite, KeyClaimSelf}, Subject, Target, authorize}` | Task 4 增 `Action` 变体 |
| 加密与出站 | `app::secrets::TeamSealer::{seal(team, aad, plain), open}`，`infra_secrets::SubkeyPurpose::{SourceEncoding, McpCursor, BridgeEnvelope, UiPluginToken}`（已含 UI 插件令牌用途），`util::secret::SecretValue`，`infra_http::{HttpClients, UrlPolicy::{public_only, with_allowed, check_ip, check_url}}` 与 `infra_http::k8s::K8sDiscovery` | 直接复用 |
| 作业 | `app::jobs::{Job, DynJob, Schedule::{Every, Continuous, DailyAt}, JobScheduler}`，`ports::jobs::{JobName, LeaderLease, LeaderEpoch, JobError, JobLock, JobRunRepo}` | Task 9、21、39、45、46、51 |
| schema | 已有 `organizations`、`teams`、`api_keys`（`kind` 含 `sandbox_session`，`allowed_routes`）、`credentials`（`credential_kind` 含 `databricks_oauth`）、`model_groups`（`kind` CHECK 只有 `exact`、`wildcard`，`cache_policy`、`routing_policy` jsonb）、`deployments`、`grants`（只有 `model_group_id` 资源列）、`budget_accounts`（`scope_kind` 含 `agent_session`、`mcp_server`、`shadow_eval_job`）、`spend_events`（含 `controls_used`、`routing_decision`、`requested_group_id`、`served_group_id`、`cache_hit`；**无** agent 归因列与 `baseline_cost`、`saved_spend`）、`catalog_versions`（已有 `doc_kind CHECK IN ('price_catalog','beta_headers')`，`UNIQUE (doc_kind, content_sha256, specs_sha256)` 与 `catalog_versions_one_active ON (doc_kind) WHERE is_active` 已按 `doc_kind` 分区，`infra-postgres/src/catalog.rs` 的 `DocKind::{PriceCatalog, BetaHeaders}` 已在用）、`organizations` 与 `teams`（**无**请求日志保留期与 `body_retention_days` 列）、`team_deks`、`invitations`；**不存在** 本计划涉及的全部平台表、`blobs`、`managed_resources`、`event_log` | Task 1 至 3 |
| 门控（trackc，P6） | `app::license::gate::Gate::{check_write(actor, f, before, after, object) -> Result<WriteClass, LicenseError>, runtime(f, scope_key) -> RuntimeDecision::{Allowed, Skip, Block}}`；`FeatureId` 含 `ScopedPolicies`、`ScopedPrompts`、`AutoRouter`、`PriorityReservation`，**没有** `policy_direct_attachment`（设计 §8.23.2 的名字，E-9） | 门控挂接表 |
| HTTP 与服务端目录 | trackb 的 `api-http/src` 只有平铺文件 `auth.rs`、`client_ip.rs`、`error.rs`、`inbound.rs`、`inference.rs`、`ops.rs`、`lib.rs`，**没有** `admin/`、`mcp/`、`a2a/`、`public/` 子目录；`server/src` 只有 `startup.rs`、`config.rs`、`hot_reload.rs`、`providers.rs`、`signals.rs`、`cli.rs`、`main.rs`，**没有** `roles.rs`，`Role` 在 `ports::ops`；`infra-catalog/src` 只有 `embedded.rs`、`remote.rs`、`lib.rs`，目录版本存取在 `infra-postgres/src/catalog.rs` | 本计划写到的 `api-http/src/admin/…`、`public/…`、`a2a/…`、`inference/…` 路径依赖 P4 至 P7（含 P6 Task 29 的管理面骨架、P7 Task 21 的 `mcp/`）落地后的目录约定，Task 0 核对真实路径后统一改名，写不出的按真实平铺文件放 |
| 保留期 | `schema.sql` 无 `organizations` 的请求日志保留期列与 `teams.body_retention_days`，设计 §8.26.4 把 `body_retention_days` 定义在 team 层，P10 才定义 `RetentionPolicy`；P3 Task 45b 已落地上限函数与端口，数据源仍是占位 `RetentionNotRecorded` | Task 1 加列、Task 4 提供 `RetentionSource` 真实实现并替换注入，P10 消费 |
| 依赖其他阶段、起草时未落地 | P4 Task 12、14、15、23（托管资源、vector stores、skills 托管、附属框架）、P5 Task 4、5、17、40 至 42、P6 Task 13、15、29、30（在 trackc 已有代码，trackb 无）、P7 Task 5、7、24、33 至 37、P8 Task 8、39、40、40b、42、43、62 | 各任务标"依赖 P? Task N 落地"，Task 0 出顺延表 |

## 范围

| 在 P9 | 不在 P9（归属） |
|---|---|
| §8.23.0 至 §8.23.10、§8.23.12 至 §8.23.14、§8.23.16、§8.23.17、§8.23.19 至 §8.23.22、§8.23.24 至 §8.23.26、§8.24 全部、§8.5 语义与对象存储、§8.11.6 的策略与 prompt、§8.11.7、§16.1 #2 至 #5 | §8.23.11 Response polling（P4 Task 9）、§8.23.15 ROI（不适用，参考源已退役）、§8.23.18 fallback 管理（P10，路线图）、§8.23.23 Onboarding（P6 Task 27）、控制台页面（P10）、请求与错误日志与 trace 读取路由的 PG 实现（P10，端口与路由在 Task 53b，OD-5）、`/cache/*` 管理（P10）、`/ui/v1/config` 与 `/.well-known/litellm-ui-config`（P10）、cursor 三条路由（P4 OD-2，待设计方补写）、`/claude_code_gateway/managed/settings`（OD-4，待设计方补写） |
| Telemetry、Lens、Moyai 记"不适用"（§16.1 #2 至 #4，Task 53 只登记并断言无路由与表） | liteadmin（P0-R R2-1 不移植） |

## 计划裁定

| # | 裁定 | 依据 | 影响任务 |
|---|---|---|---|
| D1 | 新建 5 个 crate：`infra-prompt-sources`（模板引擎与外部源）、`infra-documents`（zip 与 pdf）、`infra-a2a`、`infra-cache-semantic`、`infra-cache-object`，其中后三个沿用设计 §5.1 的目录名，前两个是设计未列的拆分（理由：模板引擎与 zip、pdf 解析的依赖重量与攻击面应隔离在独立编译单元，`xtask deps` 分类为 infra）。blob、zip、pdf 的端口在 `ports` | 设计 §5.1、§5.2 | 6、16、29、36、37 |
| D2 | 假对端与脚本化测试二进制只放 `tests/test_suite/src/`，限定验证本仓请求构造与错误分类，夹具带 `SOURCE.toml`，不冒充厂商行为 | P3 D2、P8 D11 | 9、15b、24、29、36、37 |
| D3 | 子调用只有三条入口：`CallPipeline::run_internal`（独立请求，只跳过认证）、`SubCallRunner::attached`（冻结阶段已预占的附属 operation，执行体与 P8 `ModelCaller` 共用）、`SamePart`（同 request_id 递增 part_index）。任何入口都不得跳过准入与硬预算，旧系统剥离预占的行为被禁止 | 设计 §8.23 通用约定 | 5 及全部使用者 |
| D4 | prompt 展开发生在 `freeze` 内、`serde_json::from_value::<E::Req>` 与 `resolve_requested_model` 之前，不是插件（插件不能改 `model`），因此模板替换模型后授权与准入上界自然按新模型重算 | `ports::plugin::CallContextView::authorization_differs`，设计 §8.23.1 | 8 |
| D5 | P8 的 `PolicySource` 生产实现返回空，P9 提供 `SnapshotPolicySource` 并复用同一 `GuardrailResolver::resolve`，pipeline 步骤作为 guardrail 驱动调用由 `PipelineExecutor` 编排 | P8 OD-1 | 11、12 |
| D6 | SystemOne 与 Decisions 的桥接、golden、三条 systemone 透传与全部 decisions provider 适配器归 P9，P4 只做 `audio_speech -> chat` | P4 OD-3，P5 OD-3 | 14、15、15b、15c |
| D7 | skills 分两段：`custom_llm_provider = anthropic` 走 P4 Task 15 的托管资源透传，本地存储与注入归 P9 | 设计 §8.23.4 | 17、26 |
| D8 | 余弦与 top_k 只有 `domain::platform::similarity` 一处，skills、agents、语义路由、语义缓存共用，P7 若已内联则下沉 | SSOT | 4、17、28、36、39 |
| D9 | 设计里按 `{profile}:{session}` 命名的 Redis 状态键（`lgw:saff`、`lgw:cxs`、`lgw:ads`）加入 `{org}` 段，否则全局路由器与同名 session id 会让不同组织互相读写状态。设计 §8.24 回写。Redis 读写失败一律退化为无状态，永不让请求失败，授权不受影响（OD-15）。文中 `{...}` 是占位符不是 Redis hash tag：这些键没有 hash tag，`{org}` 段不当 hash tag（避免热点集中在一个 slot），若以后 `lgw:saff` 与 `lgw:cxs` 共用 Lua 再统一 tag | 租户隔离 | 38、41、41b、42、44 |
| D10 | 平台上下文记入 `spend_events.controls_used` 的元素（prompt 版本与哈希、压缩节省量），agent 归因与 baseline 用专用可空列 | 现有 schema | 8、30、35、44 |
| D11 | golden 取自参考源逐分支手算的表驱动用例，夹具首行写参考源文件与行号。需要运行旧 Python 实现才能导出的大样本集（语义 ≥ 500、complexity ≥ 5,000、adaptive 分布）不在仓库内生成，登记欠账（OD-17） | 零 Python | 10、39、40、42 |
| D12 | 写入时的维护类 embedding（路由表、skills、agents）归 `SubCallParent::system`，全局资源计 `platform-system`，私有资源计 `org-system`；skills 与 agents 的实例内语义搜索共用组织级 `skill_search_embedding_model` | 设计 §8.24.2、§8.23.7 | 5、17、28、39 |
| D13 | harness 会话回调 key 与会话同生命周期，同事务签发与吊销，`allowed_routes` 限定 `/harness/v1/*`，runner 上报秒数按剩余预占截断，失陷 runner 不能多记账 | 设计 §8.23.6，P6 D44 | 20、21、22、25 |
| D14 | skills 的代码执行循环与压缩的检索重跑循环复用 P7 Task 37 的同请求 `part_index` 机制，不另造循环框架 | P7 Task 37 | 26、35 |
| D15 | 租户可控 URL 统一规则：每次建连经 `UrlPolicy` 校验，不跟随重定向，指向内网须 platform_admin 显式放行 | 设计 §8.14、§8.23.21 | 9、28、29、50、52 |
| D16 | 缓存三层：精确缓存（P3）、语义缓存（`SemanticStore`）、对象存储 `CacheStore` 后端，值一律由 app 层 `TeamSealer` 加密，保留期上限只有一个函数 `domain::cache::cache_ttl`（P3 Task 45b 已落地） | 设计 §8.5 | 36、37 |
| D17 | 服务端装配只在 Task 54 修改 `crates/server/`，其余任务在 `tests/test_suite/src/` 的测试装配里接线，避免多任务争用组合根；门控挂接见"门控挂接"一节 | 并行性 | 54 |
| D18 | 管理 API 沿用 P6 Task 29 的 `/admin/v1` 骨架与 §8.11 约定，P9 不另建骨架 | P6、P7 先例 | 7、13、20、28、32、44b 等 |

## 五种智能路由逐种说明

通用契约（SR-0，设计 §8.24.1）：路由器是 `kind = smart_router` 的 ModelGroup，引用一个 `router_profiles` 行，执行位置在准入之后、缓存查找与候选选择之前的 ⓪ 步骤（Task 44），输出目标组名并经调用者解析规则与授权检查得到目标组，之后走 ① 至 ⑥。决策记入 `spend_events.routing_decision`，`requested_group` 为路由器组，`served_group` 为目标组。分类器、路由 embedding、compaction 是父请求的附属 operation，`origin` 分别为 `router_classifier`、`router_embedding`、`compaction`，全部经准入。

| 路由 | 算法依据（设计条文） | 状态存储 | 可观测性 | 回退语义 |
|---|---|---|---|---|
| SR-1 semantic auto_router（Task 39） | §8.24.2：L2 归一化余弦，全局 top_k = 5，按路由分组 `mean` 聚合，最高分路由分数 ≥ `score_threshold`（缺省 0.3）命中，否则 default | PG `router_profile_embeddings`（后台任务计算，不在请求路径）；会话亲和 Redis `lgw:saff:{router_group}:{org}:{session}` | `routing_decision.cause`（match、`semantic_error`、`embeddings_pending`、default）与 `classifier_failure_reason`（`timeout`、`classifier_error`），查询 embedding 的附属 operation 成本，`litellm_smart_route_total{router_type,cause}` | 任何异常回退 `default_model`；分类器预算被拒、embedding 未就绪同样回退，不让父请求失败 |
| SR-2 complexity_router（Task 40、41、41b、45） | §8.24.3：heuristic v1（七维加权，不归一化，边界 0.15、0.35、0.60）、v2 贝叶斯计数表、llm、capability、llm_v2、oss_classifier、heuristic_first、hybrid，之后按固定顺序的后处理与 compaction | Redis `lgw:cxs:{profile}:{org}:{session}`（停滞计数、上一轮判定，team DEK 加密）、熔断状态 Redis（键含 org）、亲和 `lgw:saff`；PG `smart_router_*_rollups`、`autorouter_baseline_*` | `routing_decision` 含 tier、cause、`classifier_model`、`classifier_cost`、`savings_baseline_*`，`saved_spend` 与 `baseline_cost` 列，benchmarks API，数据版本号 | llm 失败按 `classifier_fallback`（heuristic 或 default_model），capability 失败 fail-closed 到 `capable_tier`，llm_v2 失败 fail-closed 到强 solver，熔断 30 s 半开单探测，Redis 状态失败退化为无状态分类 |
| SR-3 adaptive_router（Task 42） | §8.24.4：7 种请求类型，每 `(类型, 模型)` 一个 Beta 后验，先验质量 10，Thompson 采样加权 `wq·sample + wc·成本项`，信号只在 post-call 计算，α+β > 200 丢弃更新 | PG `adaptive_router_cells`（只存增量，可交换加法 upsert，无需选主）、`adaptive_router_sessions`（计数器快照）；Redis `lgw:ads:{profile}:{org}:{session}`（反馈正文 team DEK 加密，TTL 24 h 取与保留期最小值） | 响应头 `x-litellm-adaptive-router-model`，`GET /admin/v1/router-profiles/{id}/adaptive-state`（只含计数），`routing_decision` | 无合格模型按 OD-11；Redis 反馈状态失败则跳过该会话的反馈更新；实例本地增量每 10 s 刷出，崩溃最多丢 10 s 增量 |
| SR-4 quality_router（Task 43） | §8.24.5：无学习数据，关键词覆盖（决胜顺序 quality_tier 降序、order 升序、价格升序、名字升序），否则 heuristic v1 经 `complexity_to_quality` 映射，按"精确、向上、向下、default、报错"选择 | 无（偏好在目标组的 `routing_preferences`） | 响应头 `x-litellm-quality-router-*`，`routing_decision.cause`（keyword、default_fallback 等） | 无 user 文本用 default，等级无精确匹配按向上、向下、default，全部不可用报错 `smart_route_target_forbidden` |
| SR-5 lar1_routing（Task 43） | §8.24.6：组内 deployment 选择策略（不是选组），`metadata.lar1` 四元输入，阈值 0.3、0.5、0.7，目标类型 `cloud-smart`、`cloud-fast`、`local`、`deep` | 无（deployment 的 `lar1_type` 列，`RoutingPolicy.strategy_args` 存阈值） | 回退到第一个健康 deployment 时告警，策略名出现在路由指标 | 没有匹配类型的健康 deployment 时取第一个健康者并告警，没有健康者按普通候选耗尽处理 |

§8.24.8 的 provider 预算路由（Task 47）、tag 路由（Task 47）、请求优先级调度（Task 48）、子调用计费（Task 5 与各使用者）、savings baseline（Task 43、45）与 shadow eval（Task 46）不是"路由器种类"，各自在任务内给出算法依据。

## 文件树（本阶段新增，路径相对仓库根）

```
crates/
  domain/src/platform/{scope,similarity,limits,marketplace,subscription,compliance,ui_plugin}.rs
  domain/src/platform/{prompt,policy,agent,compression}/…
  domain/src/{smart_routing,decisions,rag}/…   domain/src/sandbox/{profile,harness,session}.rs
  domain/src/router/{tag_filter,budget_window,priority_queue,lar1}.rs   domain/src/catalog/beta_headers.rs
  domain/data/{policy_templates.json, complexity/…, decisions_golden/}
  ports/src/{platform,blob,documents,a2a,decisions,semantic_cache,budget_window,priority_queue}.rs
  app/src/{subcall,prompts,policy,agents,sandbox}/…   app/src/platform/{skills,memory,workflows,decisions,compression,…}/…
  app/src/router/smart/…   app/src/inference/{prompt,rag,search}/…   app/src/cache/semantic.rs
  infra-postgres/src/{prompts,policies,skills,blobs,memories,workflows,search_tools,agents,agent_identities,…}.rs
  infra-redis/src/{smart_*,adaptive_session,shadow_stage,budget_window,priority_queue,compression_store,sandbox_cache}.rs
  infra-prompt-sources  infra-documents  infra-a2a  infra-cache-semantic  infra-cache-object      （新 crate）
  sandbox-runner/src/harness/…   sandbox-runner/src/backend/{e2b,opensandbox}.rs               （P7 crate 内追加）
  api-http/src/{a2a,public,ui_plugins.rs,claude_code_gateway.rs}  api-http/src/admin/{prompts,policies,…}.rs
  server/src/p9_wiring.rs
tests/test_suite/src/{fake_*,canary.rs}   tests/test_suite/suite/{domain,app,infra_*,api_http,sandbox_runner,p9_regression}/…
```

## 并行性、共享文件冲突与门控挂接

**并行性**（同一时刻仍只有一个编译，CP）：Task 0 至 5b（含 4b）是串行底座。之后可并行的独立簇：A 簇 prompts 与 policy 与 decisions（6 至 15c，依赖 Task 5 与 P8）、B 簇 blobs 与 memory 与 workflows（16、18、19，依赖 Task 1、4、4b），skills（17）依赖 Task 5 与 16（语义搜索 embedding 经 `SubCallRunner`），28b 依赖 P7 Task 24b 与 Task 17、28、C 簇 sandbox 与 harness（20 至 26，依赖 P7 与 Task 17）、D 簇 A2A（27 至 31，依赖 Task 5、P5 Task 40）、E 簇 search 与 RAG（32 至 34，依赖 P4、P5）、F 簇 压缩与缓存（35 至 37）、G 簇 智能路由（38 至 48，依赖 Task 5 与 P6 的 Gate）、H 簇 其余平台（49 至 53，互相独立）。Task 54 在全部簇之后，Task 55 在 54 之后，Task 56 最后。簇内按任务号顺序。

**共享文件冲突清单**（同一文件被多个任务修改时串行合并，每次冲突后重跑 `xtask sqlx-prepare`）：

| 文件 | 修改者 | 规则 |
|---|---|---|
| `scripts/schema.sql`、`.sqlx/` | 只有 Task 1、2、3 | 串行，各自单独 `chore(db)` 提交；`grants` 的资源列与 P7 D6 按并集合并，`event_outbox.kind` 的 CHECK 与 P6、P7、P8 按并集合并 |
| `crates/app/src/inference/{pipeline.rs, attempt.rs, services.rs, mod.rs, settle.rs}` | Task 5、5b、8、11、12、26、35、36、44、44c、47、47b、48，另有 P4 Task 7、23、27 与 P8 Task 39b、40b、42 | 每个任务只加自己的钩子函数与 `PipelineServices` 字段，不改既有步骤顺序；钩子位置：prompt 展开在 `resolve_requested_model` 之前（8），策略收集与插件在 `run_pre_call`（11、12），⓪ 在准入之后（44），队列在候选集为空处（48） |
| `crates/infra-postgres/src/billing/settle.rs`、`crates/domain/src/usage/event.rs` | Task 30b、44，另有 P8 Task 17 | 只加可空列与 `serde(default)` 字段，并集合并 |
| `crates/ports/src/{lib.rs, platform.rs, provider.rs, config.rs}`、`crates/domain/src/{lib.rs, authz.rs}` | 多个任务 | 只追加，按字母序，冲突按并集合并 |
| `crates/app/src/error.rs`、`crates/api-http/src/error.rs` | 只有 Task 4b | 其余任务只引用 `PlatformError` |
| `crates/server/src/*` | 只有 Task 54 | D17 |
| 根 `Cargo.toml`、`xtask/src/deps.rs` | Task 6、16、29、36、37 与 P4 至 P8 的新 crate | 每次新增 crate 同步更新 members 与分类表 |
| `crates/api-http/src/admin/mod.rs` | 各管理 API 任务 | 只追加路由注册行 |
| `crates/sandbox-runner/src/backend/mod.rs`、`harness/mod.rs` | Task 23、24 与 P7 Task 34、35 | 只追加后端与工作负载 |

**门控与 P6 `FeatureId` 的挂接位置**（`Gate::check_write` 用于配置写入，`Gate::runtime` 用于请求路径，名称与签名取 trackc 已落地代码，依赖 P6 Task 13、15、30）：

| FeatureId | 未授权行为 | 挂接任务与位置 |
|---|---|---|
| `ScopedPrompts` | `block_request` | Task 8：请求引用时 `Gate::runtime`，调用者的 key 或 team 绑定了 `allowed_prompts` 且为 `Block` 则 403 `license_required`；Task 7：key 与 team 的 `allowed_prompts` 绑定变更经 `check_write` |
| `ScopedPolicies`（设计称 `policy_direct_attachment`，E-9） | `block_request` | Task 11：实体直接挂载（key、team、project、user 的 `policies[]`）与请求时的 `Gate::runtime`；Task 13：直接挂载的写入经 `check_write`（扩大与新增 403，收窄与删除成功） |
| `AutoRouter`（`auto_router:<cap>` limits） | `deny_new_config` | Task 44b：创建与成员写入经 `check_write` 与 limits 执行点，已有 router 照常承载推理 |
| `PriorityReservation` | `skip_with_alert` | P6 Task 30 已在准入接线，Task 48 的调度维度不受门控 |
| tag 预算（`tags.limit_policy` 的 routing 预算） | 以 §8.17.4 表 A 为准 | Task 47b Step 1 核对对应 FeatureId，无则不门控 |
| skills、memory、harness、agents、search、RAG、decisions、workflows | 无 FeatureId，核心能力 | 不门控（L-1 核心能力不因授权状态失效，P6 Task 30 的回归集覆盖） |

---

## Part A：入口核对、DDL、公共 domain 与子调用底座

### Task 0: P9 入口核对（不编译，只写结论）

**Files:**
- Create: `.superpowers/sdd/p9-entry-check.md`（本任务唯一产物，不进仓库提交）

**Interfaces:**
- Consumes: 路线图 P9 入口（P7 退出、P8 退出）与本计划"实现现状核对"表。
- Produces: 一份逐项"已落地 / 未落地 / 名称与本计划不符"的结论，未落地项给出顺延表（哪个任务等哪个前序任务）。

- [x] **Step 1: 核对下列符号与表是否存在于 P9 开工的分支，写入结论**：P3 `app::inference::CallPipeline::{run, freeze}`、`app::plugins::{PluginChain, PluginBinding}`、`app::cache::ResponseCache`（含 P3 Task 45b 已落地的 `RetentionSource` 注入与保留期上限，E-T45-1）、`domain::router::policy::RoutingPolicy`；P4 Task 12 `ManagedResourceService`、Task 14 vector stores、Task 15 skills 的 Anthropic 托管资源、Task 23 `AttachedPlan`/`expand`；P5 Task 4 免费额度、Task 5 覆盖价通道、Task 17 `ports::search::SearchProvider` 与 Task 40 至 42 的 search 与 agent 适配器；P6 Task 13 `Gate::{check_write, runtime}`、Task 15 limits 执行点、Task 29 管理面骨架；P7 Task 33 至 36 的 `sandbox-runner` 与 `ports::sandbox::SandboxRunner`、Task 24 的 `EmbeddingIndex`；P8 Task 8 `ports::guardrail::PolicySource`、Task 39 `GuardrailResolver`、Task 40b `GuardrailPlugin`、Task 62 `InternalConsumer`、`event_payloads` 与 `logging_policy`。
- [x] **Step 2: 核对 `scripts/schema.sql` 现状**：`model_groups.kind` 的 CHECK 取值、`grants` 的资源列、`spend_events` 列、`api_keys.kind` 的 CHECK、`event_outbox.kind` 的 CHECK，作为 Task 1 至 3 的修改基线。
- [x] **Step 3: 把顺延表写进结论**：例如 P5 Task 17 未落地则 Task 32 只能用类型化桩验证（E-LIVE-1 窄例外），并在 Task 32 提交正文注明。
- [x] **Step 4: 无编译、无提交**，把结论路径报告给控制方。

### Task 1: P9 DDL 一：平台资源与租户列（§9，§8.23.1 至 §8.23.5、§8.23.9、§8.23.14、§8.23.16、§8.23.20、§8.23.21），`chore(db)`

**Files:**
- Modify: `scripts/schema.sql`、`.sqlx/`（`xtask sqlx-prepare`）
- Test: `tests/test_suite/suite/infra_postgres/p9_schema.rs`

**Interfaces:**
- Consumes: Task 0 的 `schema.sql` 基线；P6 已有的 `invitations` 不改。
- Produces（新增。带 `name` 的资源表 `prompts`、`policies`、`skills`、`search_tools`、`claude_code_plugins`、`subscription_accounts`、`ui_plugins` 带 `owner_org uuid NULL`、唯一 `(owner_org, name) NULLS NOT DISTINCT`、软删除列 `deleted_at`、乐观锁列 `version bigint`；`prompt_versions`、`policy_attachments`、`blobs`、`memories`、`workflow_runs`、`workflow_events`、`workflow_messages` 没有 name，不套用该唯一性，各自按下列约束，`memories` 与 `workflow_*` 用 `org_id uuid NOT NULL` 表示租户）：
  - `prompts`、`prompt_versions`（唯一 `(prompt_id, environment, version_no)`，列见设计 §8.23.1，`prompts.source_kind` 的 CHECK 含 `inline`、`dotprompt`、`gitlab`、`bitbucket`、`generic_api`、`arize_phoenix`、`langfuse`、`humanloop`（OD-20），`managed_by text CHECK (managed_by IN ('seed'))` 可空）；
  - `policies`（`status` CHECK 三值，部分唯一索引：每个 `(owner_org, name)` 至多一个 `production`；唯一 `(owner_org, name, version_no)`）、`policy_attachments`（含 `scope_orgs uuid[]`）；
  - `skills`（`embedding real[]`）、`blobs`（分块 `chunk_no`，`sealed_by_team`，每块 ≤ 8 MiB 的 CHECK）；
  - `memories`（`CHECK (num_nonnulls(team_id, user_id) >= 1)`，唯一 `(org_id, key)`，索引 `(org_id, key text_pattern_ops)`，`value_ciphertext bytea`，`dek_team_id uuid`）；
  - `workflow_runs`（含 `next_seq bigint`）、`workflow_events`（唯一 `(run_id, sequence_number)`）、`workflow_messages`；
  - `search_tools`（名称在存活行中按 `(owner_org, name) NULLS NOT DISTINCT` 唯一，用户裁定 E-P9T1-1；`credential_id`、`params jsonb` 只放非敏感部分；Task 0 核对 P5 Task 1 是否已建，已建则本任务不重复）；`free_quota_counters` 属 P5 Task 1，不在本任务；
  - `claude_code_plugins`、`subscription_accounts`、`ui_plugins`（`url` 的 origin 与 console 同源由用例层拒绝，不进 DDL）；
  - 加列：`organizations.public_skills_index boolean NOT NULL DEFAULT false`、`organizations.skill_search_embedding_model text NULL`（skills 与 agents 的实例内语义搜索共用，D12）、`teams/api_keys/users/projects` 的 `policies text[]`、`allowed_prompts text[]`、`allowed_plugins text[]`、`allowed_search_tools text[]`、`allowed_harnesses text[]`（默认空数组，语义"空为不受限"按设计 §6.1 的 allowed_* 约定）；`grants` 增加 `search_tool_id`、`claude_code_plugin_id`、`prompt_id`、`skill_id` 可空外键，CHECK 改为 `num_nonnulls(...) = 1` 包含全部资源列（原地改 `CREATE TABLE grants`，不用块内 `ALTER`，与 P7 D6 按并集合并）；`deployments.subscription_account_id uuid NULL`；`model_groups.public boolean NOT NULL DEFAULT false`；**保留期输入列**（P0 控制方裁定，Task 4 `RetentionSource` 真实实现的数据源）：`organizations.request_log_retention_days integer NULL CHECK (request_log_retention_days >= 0)`、`teams.body_retention_days integer NULL CHECK (body_retention_days >= 0)`（NULL 取平台默认，0 为不保留；设计 §8.26.4 只命名了 `body_retention_days`，组织级列名 `request_log_retention_days` 是本计划定名，Step 1 先核对设计 §8.26.2 与 `schema.sql` 确认缺失才加，P10 的 `RetentionPolicy` 消费这两列而不重复定义）；`grants` 的 `UNIQUE NULLS NOT DISTINCT` 同步扩展为包含全部资源列（`model_group_id`、`mcp_server_id` 等 P7 列加本任务的四列）与 `(org_id, team_id, project_id)`，否则同一资源可被重复授权。
- [x] **Step 1: 修改 `scripts/schema.sql`**（原处修改，不用块内 `ALTER`，只加表、加列、加约束，不改写行），`xtask db-reset dev`，`xtask sqlx-prepare`。
- [x] **Step 2: DDL 单独提交** `chore(db): add platform resource tables and tenant columns for p9`。
- [x] **Step 3: 写约束测试**（DDL 已提交，用例对真实 PG 验证约束，改坏版本指改坏 DDL 后用例必须失败）：`infra_postgres::p9_schema::one_production_version_per_policy_name`、`prompt_version_unique_per_environment`、`memory_key_is_unique_per_org_not_globally`（两个组织可写同一 key，同组织重复被拒）、`memory_row_requires_team_or_user`、`workflow_event_sequence_is_unique_per_run`、`grants_resource_check_accepts_exactly_one_resource_column`（P7 与 P9 的列并集，改坏版本：允许两列同时非空必须失败）、`blob_chunk_over_8mib_is_rejected`、`owner_org_name_is_unique_with_nulls_not_distinct_for_every_named_resource_table`、`grants_unique_covers_every_resource_column`（同一 `(资源, 主体)` 重复授权被拒，改坏版本：UNIQUE 不含新列必须失败）、`retention_columns_reject_negative_values_and_default_to_null`。
- [x] **Step 4: 过滤测试** `p9_schema::`，期望 PASS，`xtask sqlx-prepare --check`。
- [x] **Step 5: 测试提交** `test(db): cover p9 schema constraints (part 1)`。

### Task 2: P9 DDL 二：agent、sandbox 与 harness（§8.23.6、§8.23.7、§8.24.8 的 lar1 列），`chore(db)`

**Files:**
- Modify: `scripts/schema.sql`、`.sqlx/`
- Test: `tests/test_suite/suite/infra_postgres/p9_schema.rs`

**Interfaces:**
- Produces（新增）：`agents`（`kill_switch jsonb`，`visibility CHECK IN ('private','public')`，`public boolean`，`execution_mode CHECK IN ('autonomous','delegated')`，`limit_policy jsonb`，`price jsonb`）、`agent_identities`、`retired_agent_identities`、`retired_agents`、`verified_subjects`、`sandbox_profiles`（`price_per_second`、`price_per_session` 为 `numeric CHECK (>= 0)` 可空，`image` 只存 digest 且 CHECK `~ '^sha256:[0-9a-f]{64}$'`）、`sandbox_tools`、`harness_sessions`（`status` CHECK 含 `lost`）；加列：`grants.agent_id`、`access_groups.agent_id`（P7 D5 约定由 P9 追加）、`api_keys.agent_id`、`deployments.lar1_type text NULL`、`model_groups.routing_preferences jsonb NULL`；`spend_events` 增加可空列 `agent_actor_id uuid`、`agent_target_id uuid`、`agent_billing_id uuid`（§8.23.7 归因，写入点在 Task 30）。
- [x] **Step 1: 修改 `scripts/schema.sql`**（原处修改，不用块内 `ALTER`，只加表、加列、加约束，不改写行），`xtask db-reset dev`，`xtask sqlx-prepare`。
- [x] **Step 2: DDL 单独提交** `chore(db): add agent, sandbox profile and harness session tables`。
- [x] **Step 3: 写约束测试**（DDL 已提交，用例对真实 PG 验证约束，改坏版本指改坏 DDL 后用例必须失败）：`agent_name_unique_per_owner_org`、`public_agent_must_be_global`（`visibility = 'public'` 且 `owner_org` 非空被拒）、`sandbox_profile_image_requires_digest_form`、`harness_session_status_accepts_lost_and_rejects_unknown`、`agent_key_must_belong_to_an_existing_agent`、`spend_events_agent_columns_are_nullable_and_default_null`。
- [x] **Step 4: 过滤测试** `p9_schema::`，期望 PASS，`xtask sqlx-prepare --check`。
- [x] **Step 5: 测试提交** `test(db): cover p9 schema constraints (part 2)`。

### Task 3: P9 DDL 三：智能路由、预算路由、影子评估与 spend 扩展列（§8.24），`chore(db)`

**Files:**
- Modify: `scripts/schema.sql`、`.sqlx/`
- Test: `tests/test_suite/suite/infra_postgres/p9_schema.rs`

**Interfaces:**
- Produces（新增）：`router_profiles`、`router_profile_embeddings`（主键 `(profile_id, version, utterance_idx)`，`vector real[]`）、`adaptive_router_cells`（主键 `(router_profile_id, request_type, model_group_id)`，`alpha_delta`、`beta_delta`、`total_samples`）、`adaptive_router_sessions`、`smart_router_session_rollups`、`smart_router_daily_rollups`、`autorouter_baseline_comparisons`、`autorouter_baseline_observations`、`shadow_eval_jobs`（部分唯一索引：每个 `(target_type, target_id, direction)` 至多一个活动 leg）、`shadow_eval_attempts`、`shadow_eval_funnel`、`provider_budgets`；加列：`model_groups.router_profile_id uuid NULL`，`model_groups.kind` 的 CHECK 扩为 `('exact','wildcard','smart_router')` 并加 `CHECK ((kind = 'smart_router') = (router_profile_id IS NOT NULL))`（OD-6，原地改表定义）；`catalog_versions` 不改（已有 `doc_kind` 与 `beta_headers` 取值，Task 51 沿用）；`spend_events` 增加可空 `baseline_cost numeric`、`saved_spend numeric`；`budget_accounts.scope_kind` 已含 `shadow_eval_job`，不改。
- [x] **Step 1: 修改 `scripts/schema.sql`**（原处修改，不用块内 `ALTER`，只加表、加列、加约束，不改写行），`xtask db-reset dev`，`xtask sqlx-prepare`。
- [x] **Step 2: DDL 单独提交** `chore(db): add smart routing, shadow eval and provider budget tables`。
- [x] **Step 3: 写约束测试**（DDL 已提交，用例对真实 PG 验证约束，改坏版本指改坏 DDL 后用例必须失败）：`infra_postgres::p9_schema::smart_router_kind_requires_profile_id`、`only_one_active_shadow_leg_per_target_and_direction`、`adaptive_cells_upsert_adds_deltas`（同一主键两次 `INSERT ... ON CONFLICT` 累加，改坏版本：覆盖写必须失败）、`rollup_session_hash_over_256_chars_is_stored_as_digest_form`（CHECK 或用例层约定在 Task 45 复验，此处只验列宽）。
- [x] **Step 4: 过滤测试** `p9_schema::`，期望 PASS，`xtask sqlx-prepare --check`。
- [x] **Step 5: 测试提交** `test(db): cover p9 schema constraints (part 3)`。

### Task 4: `domain::platform` 公共件：可见性、相似度、新 id、RBAC 资源、`RetentionSource` 真实实现、`UsageOrigin` 扩展（§8.23 通用约定、§6.2、§8.24.8、§8.26.4，P0 控制方裁定）

**Files:**
- Create: `crates/domain/src/platform/{mod.rs, scope.rs, similarity.rs, limits.rs}`、`crates/app/src/cache/retention.rs`；Modify: `crates/app/src/cache/mod.rs`（导出真实实现，`RetentionNotRecorded` 随注入替换删除）、`crates/server/src/startup.rs`（注入点）、`crates/app/src/config/snapshot.rs`（保留期输入进入配置快照）、 `crates/domain/src/{lib.rs, ids.rs, authz.rs, resource.rs}`、`crates/domain/src/billing/roles.rs`
- Test: `tests/test_suite/suite/domain/platform.rs`

**Interfaces:**
- Consumes: `domain::authz::{Role, KeyScope, Action, Target, authorize}`、`domain::billing::roles::UsageOrigin`、`domain::resource::ResourceKind`（已含 `Agent`、`SearchTool`、`VectorStore`、`SandboxProfile`）。
- Produces（新增）：
  - `platform::scope::{Visibility::{Global, Org(OrgId)}, visible_to(owner: Option<OrgId>, caller_org: OrgId, granted: bool) -> bool, writable_by(owner: Option<OrgId>, role: &Role, caller_org: OrgId) -> bool}`：全局资源只有 `platform_admin` 可写，组织私有只有本组织 `org_admin` 可写，全局资源对组织可见须 `granted`（设计 §8.23 通用约定）。
  - `platform::similarity::{normalize(v: &[f32]) -> Option<Vec<f32>>, cosine(a: &[f32], b: &[f32]) -> Option<f32>, top_k(query: &[f32], items: &[(K, Vec<f32>)], k: usize) -> Vec<(K, f32)>}`：长度不等、零向量、非有限数返回 `None`，排序稳定（分数降序，同分按键升序），是 skills、agents、语义路由、语义缓存的唯一相似度实现（D8，P7 Task 24 若已内联实现则下沉到此并改其调用点）。
  - `platform::limits::{MAX_ZIP_BYTES = 64 MiB, MAX_ORG_SKILLS = 10_000, MAX_SEARCH_TOOLS_PER_NAME, ..}`：设计给出的数值常量集中处，避免魔法数。
  - 新 id 类型（与既有 `Copy` 宏一致）：`PromptId`、`PolicyId`、`SkillId`、`MemoryId`、`AgentId`、`SandboxProfileId`、`HarnessSessionId`、`RouterProfileId`、`SearchToolId`、`WorkflowRunId`、`ShadowEvalJobId`。
  - `authz`：不新增平铺的 `Action` 变体（现有风格是 `Action::{Read(AdminResource), Write(AdminResource)}` 加少量专用动作），改为新增 `AdminResource` 变体 `Prompts`、`Policies`、`PolicyAttachments`、`Skills`、`Memories`、`Agents`、`SandboxProfiles`、`SandboxTools`、`SearchTools`、`RouterProfiles`、`ShadowEvals`、`ProviderBudgets`、`ClaudeCodePlugins`、`SubscriptionAccounts`、`UiPlugins`，以及专用动作 `Action::Test(AdminResource)`（`policy:test`，org_admin 及以上，设计 §8.23.2）与 `Action::MakePublic(AdminResource)`（agent make-public，仅 platform_admin）；`AdminResource::Plugins` 已存在，复用于压缩等插件实例配置。**合并点**：P10 也会为管理资源追加 `AdminResource` 变体，两边按字母序并集合并，同名变体以先落地者为准、后者复用，角色映射表只追加行，不放宽既有动作。
  - **不新建 `RetentionLimits` 与 `cache_ttl`**。P3 Task 45b 已落地 `domain::cache::{RetentionLimits { org: Option<Duration>, team: Option<Duration> }, cache_ttl(configured: Duration, limits: &RetentionLimits) -> Option<Duration>}`（三者取最小值，结果为 0 返回 `None`，`None` 表示无上限）、`ports::cache::{RetentionError::Unavailable, RetentionSource::limits(&self, org: OrgId, team: TeamId) -> BoxFuture<Result<RetentionLimits, RetentionError>>}` 与 `app::cache::ResponseCache::new` 末位参数 `retention: Arc<dyn RetentionSource>`。本任务只提供 `RetentionSource` 的真实实现（`app::cache::retention`，读配置快照中的 `organizations.request_log_retention_days` 与 `teams.body_retention_days`，列由 Task 1 加，名称依设计 §8.26.4，天换算为秒，列为 NULL 时取平台默认，平台默认来自引导配置），并在 `server/startup.rs` 把注入从 `RetentionNotRecorded`（恒返回全 `None`）替换为它，随后删除 `RetentionNotRecorded`。写入点只有 `ResponseCache::store` 一处，顺序为请求 TTL 与 group TTL 取较小、再取 limits、按整秒向下取整、0 不写，读取路径不查保留，这些行为不再改动。本阶段其他含正文的 Redis 状态复用同一 `RetentionSource` 与 `cache_ttl`，不另建函数，P10 `RetentionPolicy` 同理（SSOT）。
  - **待 P9 裁定**：源不可读（`RetentionError::Unavailable`）时 fail closed（不写缓存）是否保留，见 OD-21。缓存 TTL 以整秒为单位，亚秒级保留期向下取整后等价于 0，是否接受见 OD-22。
  - `UsageOrigin` 新增 `PolicyTemplateAssist`（持久化名 `policy_template_assist`，E-7，设计 §6.4 与 §8.24.8 同步回写）。
- [x] **Step 1: 写失败测试**：`domain::platform::global_resource_is_writable_only_by_platform_admin`（改坏版本：org_admin 可写全局必须失败）、`org_private_resource_is_invisible_to_other_orgs`、`global_resource_needs_grant_to_be_visible_to_an_org`、`similarity_rejects_mismatched_length_zero_vector_and_non_finite`、`top_k_is_deterministic_on_ties`、`cosine_equals_dot_of_normalized_vectors`（表驱动，浮点容差 1e-6）、`policy_test_action_requires_org_admin_or_above`、`admin_resource_variants_do_not_widen_any_existing_role_mapping`、`retention_source_reads_org_and_team_columns_in_seconds`、`null_columns_use_the_platform_default`、`zero_days_yields_a_zero_limit_that_cache_ttl_turns_into_none`、`unreadable_snapshot_returns_unavailable`、`startup_no_longer_injects_retention_not_recorded`、`usage_origin_policy_template_assist_roundtrips_its_persisted_name`、`new_ids_are_copy`。
- [x] **Step 2: CP 红灯。**
- [ ] **Step 3: 实现，纯函数。**
- [ ] **Step 4: 过滤测试** `domain::platform::`。
- [x] **Step 5: 提交** `feat(domain): platform visibility, similarity and new resource ids`。

### Task 4b: 平台错误码统一进 `AppError`：`PlatformError`（§6.5，全局"错误表达统一走 AppError"）

**Files:**
- Create: `crates/app/src/platform/error.rs`；Modify: `crates/app/src/error.rs`（新增变体 `AppError::Platform(#[from] PlatformError)`，共享文件）、`crates/api-http/src/error.rs`（OpenAI 与 Anthropic 两种形态的映射）
- Test: `tests/test_suite/suite/api_http/platform_errors.rs`

**Interfaces:**
- Consumes: `AppError` 既有变体与 `api-http` 的两种错误形态映射（P3 Task 24 的映射表）；`AdmissionFailure::code()`（`session_budget_exceeded` 在 Task 30 改动，不在本枚举）。
- Produces（新增）：`PlatformError::{PromptRender { reason: RenderReason }, PromptSourceUnavailable, PolicyUnresolvable, PipelineBlocked { policy: String, steps: Vec<StepSummary> }, SmartRouteTargetForbidden, SessionStateLost, SandboxUnavailable, HarnessInstallFailed, StreamingNotSupported, PdfTooLargeForInlineExtraction, QueueFull { retry_after: Duration }, NoDeploymentsWithTagRouting, NoDeploymentsWithProviderBudgetRouting { retry_after: Option<Duration> }, NotFound}`，方法 `status(&self) -> u16` 与 `code(&self) -> &'static str` 是状态码与错误码的唯一来源：400 `prompt_render_error`、502 `prompt_source_unavailable`、503 `policy_unresolvable`、400 `guardrail_pipeline_error`（带 `pipeline_context = {policy, step_results}`）、403 `smart_route_target_forbidden`、409 `session_state_lost`、503 `sandbox_unavailable`、503 `harness_install_failed`、400 `streaming_not_supported`、413 `pdf_too_large_for_inline_extraction`、429 `queue_full`（带 `Retry-After`）、400 `no_deployments_with_tag_routing`、503 `no_deployments_with_provider_budget_routing`、404 `not_found`（不泄漏存在性）；设计未给出状态码的三项（`harness_install_failed`、两个 `no_deployments_with_*`）取上述推荐值，Task 56 回写设计；错误文本与 `Debug` 不含请求内容与秘密，内部细节只写日志。
- [x] **Step 1: 写失败测试**：`every_platform_error_has_a_stable_status_and_code_in_the_openai_and_anthropic_shapes`、`platform_error_display_and_debug_never_contain_request_content`（改坏版本：错误体回显模板变量必须失败）、`internal_detail_is_logged_and_not_returned`、`platform_error_codes_are_unique_and_disjoint_from_existing_app_error_codes`、`queue_full_carries_retry_after`、`pipeline_blocked_body_carries_policy_and_step_results_only`。
- [x] **Step 2: CP 红灯。**
- [ ] **Step 3: 实现。**
- [ ] **Step 4: 过滤测试** `api_http::platform_errors::` 与 P3 `api_http::` 错误映射回归。
- [x] **Step 5: 提交** `feat(app): platform error taxonomy mapped through app error`。

### Task 5: 子调用底座一：`CallPipeline::run_internal` 与 `SubCallRunner` 的独立请求入口（§8.23 通用约定"每个子调用都是独立 billing operation"，§8.24.8 子调用计费，D3）

**Files:**
- Create: `crates/app/src/subcall/{mod.rs, runner.rs}`；Modify: `crates/app/src/inference/{pipeline.rs, mod.rs}`（新增 `run_internal`，只跳过认证步骤）、`crates/app/src/lib.rs`
- Test: `tests/test_suite/suite/app/subcall.rs`

**Interfaces:**
- Consumes: `CallPipeline<E, A>::run`（P3，`pipeline.rs` 的 `run` 与 `execute`，认证后的全部步骤不变）、`Principal`、`Inbound`、`UsageOrigin`。
- Produces（新增）：
  - `CallPipeline::run_internal(&self, principal: Arc<Principal>, inbound: InternalInbound) -> Result<CallResponse<E>, AppError>`：与 `run` 的差别只有"不做认证、不重复限流边界检查"，准入、预占、路由、结算、插件、缓存全部照常（硬预算不得被绕过，旧系统剥离预占的行为被明确禁止）。
  - `SubCallParent { principal: Arc<Principal>, request_id: RequestId, origin: UsageOrigin, cancel: CancellationToken, deadline: Instant }`、`SubCallOpts { retries: 0, fallbacks: false, stream: false, timeout: Duration, record_content: false }`（分类器与 compaction 固定 `retries = 0`、无 fallback、非流式，设计 §8.24.3、§8.23.10）。
  - `SubCallParent::system(org: Option<OrgId>, origin: UsageOrigin) -> Result<SubCallParent, SubCallError>`：维护类调用（路由表 embedding、skills 与 agents 写入时的 embedding）的归属，全局资源计入 `platform-system` team，组织私有资源计入该组织的 `org-system` team（`TeamRow.is_system`），与 §8.3 探活同一规则，principal 只含 `inference` 与所需模型组。
  - `SubCallRunner::{chat(&self, parent: &SubCallParent, req: ChatRequestBody, opts: SubCallOpts) -> Result<SubCallReply, SubCallError>, embed(&self, parent, req: EmbeddingsRequestBody, opts) -> Result<EmbedReply, SubCallError>}`，`SubCallError::{BudgetDenied(AdmissionFailure), Timeout, Upstream(UpstreamError), Cancelled, Internal(&'static str)}`：预算拒绝是独立变体，调用方按各自规则把它当作"分类器失败"（设计 §8.24.3 决定）或向上抛出，永不吞掉。
  - 运行中产生的子调用是独立请求：`parent_request_id = parent.request_id`、`origin` 取参数、principal 同父请求（同一 team、key、预算作用域），父请求取消则子调用同取消（`parent.cancel` 的子令牌）。
- [x] **Step 1: 写失败测试**（真实 PG 与 Redis，上游为 P3 `StubChat` 类型化桩，E-LIVE-1 窄例外，用例给定 usage 只验证结算算术与控制流）：`app::subcall::hard_budget_denies_the_subcall_not_bypasses_it`（改坏版本：像旧系统一样剥离预占必须失败）、`subcall_usage_event_carries_origin_and_parent_request_id`、`subcall_bills_to_the_parent_principal_team_and_key`、`parent_cancel_cancels_the_in_flight_subcall_and_settles_partial_evidence`、`subcall_never_retries_and_never_falls_back`、`subcall_failure_is_typed_and_never_a_panic`、`requests_counter_counts_only_origin_user`、`run_internal_does_not_accept_credentials_from_the_network`（编译期：`InternalInbound` 不含 `creds` 字段，`api-http` 不引用 `run_internal`，源码扫描用例）、`system_subcall_bills_platform_system_for_global_and_org_system_for_private_resources`、`subcall_timeout_is_enforced_even_if_the_upstream_hangs`。
- [x] **Step 2: CP 红灯。**
- [x] **Step 3: 实现**：`run_internal` 复用 `execute` 之后的路径，禁止复制管道；`api-http` 不得依赖 `subcall`（`xtask deps` 与源码扫描用例双重保证）。
- [x] **Step 4: 过滤测试** `app::subcall::` 与 P3 `app::inference::` 回归集，期望 PASS。
- [x] **Step 5: 提交** `feat(app): in-process subcall runner that keeps admission and settlement`。

### Task 5b: 子调用底座二：附属 operation 执行入口与同请求 part（§8.18.8、P2 ADR-027、D3，依赖 P4 Task 23 落地）

**Files:**
- Create: `crates/app/src/subcall/{attached.rs, part.rs}`；Modify: `crates/app/src/subcall/{mod.rs, runner.rs}`
- Test: `tests/test_suite/suite/app/subcall_attached.rs`

**Interfaces:**
- Consumes: Task 5；`OperationRole::Attached(AttachedRole::{RouterClassifier, RouterEmbedding, Compaction, CacheEmbedding, RagEmbedding, RagVectorSearch, RagRerank})`（均已存在）、P4 Task 23 的 `AttachedPlan`、`SettleNotInvoked`；P8 Task 43 的 `ModelCaller` 实现。
- Produces（新增）：`SubCallShape::{Independent, SamePart}`（放入 `SubCallOpts`）：`SamePart` 为同一 `request_id` 下递增 `part_index` 的 fan-out part（RAG ingest 的 embedding 与 OCR、compression 的 embedding 打分，对等 P2 ADR-027 与 P4 tool bridge 的做法）；`SubCallRunner::attached(&self, ctx: &AttachedCtx { request_id, key: OperationKey, role: AttachedRole, bound: UpperBound }, call: AttachedModelCall) -> Result<AttachedReply { usage }, SubCallError>`：在主请求已于冻结阶段预占并 dispatched 的附属 operation 上执行模型调用，不重新准入，结算由主请求的最终结算一并提交（未调用者由 P4 Task 23 的 `SettleNotInvoked` 覆盖）；执行体与 P8 Task 43 的 `ModelCaller` 实现共用同一份（SSOT）：P8 已落地则本方法委托它，否则本任务实现并由 P8 复用（Task 0 核对）。分类器、路由 embedding、语义缓存 embedding、compaction 走此入口。
- [x] **Step 1: 写失败测试**：`app::subcall_attached::attached_call_does_not_open_a_new_admission_and_settles_with_the_main_request`、`unused_attached_call_settles_not_invoked`、`attached_call_over_its_reserved_bound_is_clamped_or_refused_never_billed_beyond_the_bound`、`same_part_subcalls_share_the_request_id_with_increasing_part_index`、`attached_and_model_caller_share_one_execution_body`（源码扫描：只有一处发起模型调用）。
- [x] **Step 2: CP 红灯。**
- [ ] **Step 3: 实现。**
- [ ] **Step 4: 过滤测试** `app::subcall_attached::`。
- [x] **Step 5: 提交** `feat(app): attached operation execution and same-request parts for subcalls`。


## Part B：Prompt 管理、策略引擎与 Decisions

### Task 6: `domain::platform::prompt` 与模板引擎（§8.23.1 解析、渲染、合并，D4、OD-12）

**Files:**
- Create: `crates/domain/src/platform/prompt/{mod.rs, reference.rs, select.rs, merge.rs, dotprompt.rs}`、`crates/ports/src/platform.rs`（本任务只放 `TemplateEngine`，后续任务追加仓储 trait）、`crates/infra-prompt-sources/{Cargo.toml, src/{lib.rs, template.rs}}`；Modify: 根 `Cargo.toml`（members、`minijinja`）、`xtask/src/deps.rs`（分类表）、`crates/domain/src/platform/mod.rs`、`crates/ports/src/lib.rs`
- Test: `tests/test_suite/suite/domain/prompt.rs`、`tests/test_suite/suite/infra_prompt_sources/template.rs`

**Interfaces:**
- Consumes: Task 4 的 `PromptId`；`ports::tokenizer` 不涉及。
- Produces（新增）：
  - `prompt::reference::{PromptRef { name: String, version: Option<u32> }, parse(prompt_id: &str, prompt_version: Option<u32>) -> Result<PromptRef, RefError>}`：只认 `prompt_version` 字段与严格格式 `^(.+)\.v(\d+)$`（贪婪取最后一个 `.vN`），不再做 `_v` 切分，`my_values` 保持原名（修复旧缺陷，设计 §8.23.1）。
  - `prompt::select::{Environment, pick(rows: &[VersionKey], env: Option<&str>, version: Option<u32>) -> Option<VersionKey>}`：未指定 env 时 production > staging > development > 字母序，未指定 version 取该 env 最高版本。
  - `prompt::merge::{TemplateParts { messages, model: Option<String>, params: Params }, ClientParts { messages, params }, MergeFlags { ignore_prompt_manager_model, ignore_prompt_manager_optional_params }, merge(t, c, flags) -> Merged}`：消息为 `模板消息 + 客户端消息`，模板 optional params 覆盖客户端参数，模板 model 覆盖请求 model，两个 `ignore_*` 开关对等。
  - `prompt::dotprompt::split_roles(rendered: &str) -> Vec<RoleMessage>`：按行首 `System:`、`User:`、`Assistant:` 切分，无前缀文本归 user，规则与参考源 `litellm/integrations/dotprompt/dotprompt_manager.py` 的 `_convert_text_to_messages` 逐字对等；`role_marker_in_value(rendered_value: &str) -> bool`（变量值内出现行首角色标记，OD-12）。
  - `ports::platform::TemplateEngine::{compile(&self, src: &str) -> Result<CompiledTemplate, TemplateError>, render(&self, t: &CompiledTemplate, vars: &serde_json::Value) -> Result<String, TemplateError>}`；`infra_prompt_sources::template::MiniJinjaEngine`：sandbox 模式，不注册 `import`、`include`、`extends` 与任何文件或环境访问函数，指令数上限（minijinja fuel）与输出长度上限来自配置（默认 100_000 条指令、256 KiB 输出），写入时即编译校验。
- [x] **Step 1: 写失败测试**：domain：`prompt::strict_version_suffix_only`（`my_values` 不被切、`a.v2`、`a.v2.v3` 取 `a.v2` 加版本 3、`a_v2` 不切）、`env_priority_is_production_then_staging_then_development_then_alphabetical`、`missing_version_takes_highest_of_the_env`、`merge_template_messages_come_first_and_template_params_win`、`ignore_flags_keep_client_model_and_params`（改坏版本：忽略开关必须失败）、`dotprompt_role_split_golden`（用例取参考源 `dotprompt_manager.py:262` 的分支，每个分支一条）、`variable_value_with_line_start_role_marker_is_detected`。infra：`infra_prompt_sources::template::import_include_and_file_access_are_rejected_at_compile`、`fuel_limit_stops_an_unbounded_loop`（`range(1000000000)`）、`output_over_limit_is_an_error_not_truncated`、`missing_variable_is_a_render_error`、`render_is_deterministic_for_equal_inputs`、`template_cannot_read_process_environment`。
- [x] **Step 2: CP 红灯。**
- [ ] **Step 3: 实现**，domain 纯函数，引擎只在 infra。
- [ ] **Step 4: 过滤测试** `domain::prompt:: infra_prompt_sources::template::`；`xtask deps` 对新 crate 通过。
- [x] **Step 5: 提交** `feat(prompts): reference parsing, version selection, merge semantics and sandboxed template engine`。

### Task 7: prompts 仓储、用例与管理 API（§8.23.1 数据模型与 API、RBAC、§8.23.26 prompts 行，E-8）

**Files:**
- Create: `crates/infra-postgres/src/prompts.rs`、`crates/app/src/prompts/{mod.rs, service.rs}`、`crates/api-http/src/admin/prompts.rs`；Modify: `crates/ports/src/platform.rs`（`PromptRepo`）、`crates/infra-postgres/src/lib.rs`、`crates/app/src/lib.rs`、`crates/api-http/src/admin/mod.rs`（依赖 P6 Task 29 的骨架）
- Test: `tests/test_suite/suite/app/prompts/service.rs`、`suite/infra_postgres/prompts.rs`、`suite/api_http/prompts.rs`

**Interfaces:**
- Consumes: Task 1 的表、Task 4 的 `visible_to`/`writable_by`/`Action::PromptWrite`、Task 6、P6 的 `Gate`（`FeatureId::ScopedPrompts`）。
- Produces（新增）：`ports::platform::PromptRepo::{create, append_version, patch_version, soft_delete, get, list, versions, resolve(owner_scope, name, env, version) }`；`app::prompts::PromptService::{create, put, patch, delete, info, list, versions, test, convert_dotprompt}`：`POST` 建 v1，`PUT` 追加新版本，`PATCH` 原地改指定版本且 audit 记录修改前后 `content_hash`，`DELETE` 软删除全部版本，`managed_by = seed` 的 prompt 经 API 修改返回 409；写入时模板必须编译通过；`allowed_prompts` 同时约束列表与引用，未授权引用 404（不泄漏存在性）；`viewer` 只读元数据；`prompts/test` 渲染后经 `SubCallRunner::chat` 强制流式并按调用者正常计费，`origin = user`；写入点按 `Gate::check_write(FeatureId::ScopedPrompts, ..)` 判定 key 与 team 的 `allowed_prompts` 绑定变更（依赖 P6 Task 13）。管理路径：`/admin/v1/prompts`、`/admin/v1/prompts/{id}/versions`、`/admin/v1/prompts/test`、`/admin/v1/prompts/convert-dotprompt`，遵循 §8.11 约定（游标分页、`If-Match`、`Idempotency-Key`、审计）。
- [x] **Step 1: 写失败测试**（真实 PG）：`app::prompts::put_appends_and_patch_edits_in_place_with_before_after_hash_in_audit`、`seed_managed_prompt_modification_is_409`、`org_private_prompt_is_invisible_to_other_orgs`（跨租户）、`global_prompt_visible_only_with_grant`、`member_reads_content_viewer_reads_metadata_only`、`allowed_prompts_filters_list_and_hides_unauthorized_reference_as_404`、`write_requires_platform_admin_for_global_and_org_admin_for_private`、`invalid_template_is_rejected_at_write`、`delete_is_soft_and_hides_every_version`、`test_endpoint_bills_the_caller_and_forces_stream`、`stale_if_match_is_rejected`、`prompt_content_is_not_written_to_logs_or_audit_details`（审计只含 hash）。
- [x] **Step 2: CP 红灯。**
- [ ] **Step 3: 实现。**
- [ ] **Step 4: 过滤测试** `app::prompts:: infra_postgres::prompts:: api_http::prompts::`，含 `sqlx-prepare --check`。
- [x] **Step 5: 提交** `feat(prompts): prompt registry, versions and admin api`。
- **实现回写（E-P9T7）**：`prompts/test` 渲染并返回流式 chat 请求，不执行上游调用（`SubCallRunner::chat` 拒绝流式，管理 actor 无数据面主体），执行与计费登记为 Task 54、55 债务；授权矩阵已改（2026-11-30）：Member 与 Viewer 获得 `Read(Prompts)`，Viewer 的版本列表不含模板，详见设计 §8.23.1 读权限；`allowed_prompts` 以 `AllowedPrompts` 值传入，key、team 列接入与 `Gate::check_write(ScopedPrompts)` 随 Task 8 的接入；API 只写 inline 与 dotprompt 两类。详见设计 §8.23.1 实现回写。

### Task 8: 请求路径展开：`PromptExpander` 在 `freeze` 中先于模型解析（§8.23.1 请求路径，§4.2 第 2 步，D4、E-8、OD-12）

**Files:**
- Create: `crates/app/src/inference/prompt.rs`；Modify: `crates/app/src/inference/{pipeline.rs, services.rs, mod.rs}`（`PipelineServices` 增加 `prompts: Arc<dyn PromptExpander>`，共享文件，见冲突清单）
- Test: `tests/test_suite/suite/app/inference/prompt.rs`

**Interfaces:**
- Consumes: Task 6、7；P3 `CallPipeline::freeze`（`resolve_requested_model` 之前）；P6 `Gate::runtime`；P8 的 `GuardrailBinder`（顺序断言用）。
- Produces（新增）：`trait PromptExpander: Send + Sync { fn expand<'a>(&'a self, p: &'a Principal, body: &'a mut serde_json::Value) -> BoxFuture<'a, Result<Option<ExpandedPrompt>, PromptError>> }`，`ExpandedPrompt { version_id: PromptVersionId, content_hash: [u8; 32] }`；只对 chat、completions、responses 三类端点生效（请求体带 `prompt_id`，可选 `prompt_version`、`prompt_environment`、`prompt_variables`、`prompt_label`）；展开作用于 `freeze` 收到的 `body: Value`，发生在 `serde_json::from_value::<E::Req>`（`freeze` 开头）、模型解析、策略与 guardrail 之前（模板可补齐请求缺失的 `model` 与 `messages`，若晚于反序列化，缺这两项的 prompt 请求会先以 schema 错误失败），所以模板替换 `model` 后同一次 `resolve_requested_model` 与授权、准入上界自然按新模型计算（设计 §8.23.1 第 4 步）；展开后删除全部 `prompt_*` 字段，`CallContext` 记录版本与哈希，写入 `spend_events.controls_used` 的 `{"control":"prompt","version_id","content_hash"}` 元素（E-8）；错误：缺变量或超限 400 `prompt_render_error`（不调用上游、不产生费用）、未授权或不存在 404、`Gate::runtime(ScopedPrompts)` 为 `Block` 且调用者的 key 或 team 绑定了 `allowed_prompts` 时 403 `license_required`；变量值含行首角色标记时 400 `prompt_render_error`（OD-12）。
- [x] **Step 1: 写失败测试**：`app::inference::prompt::template_model_replacement_is_reauthorized_and_rebounded`（模板指向调用者无权的模型 -> 拒绝，改坏版本：沿用原模型的授权必须失败）、`unauthorized_prompt_id_is_404`、`request_without_model_or_messages_is_completed_by_the_template_before_schema_validation`、`request_still_missing_required_fields_after_expansion_fails_with_a_schema_error_and_no_upstream_call`、`render_error_calls_no_upstream_and_creates_no_operation`、`prompt_fields_never_reach_the_upstream_body`、`expansion_runs_before_policies_and_guardrails`（用 P8 测试 guardrail 记录看到的是展开后的消息）、`usage_event_records_version_id_and_content_hash`、`patch_after_use_does_not_rewrite_the_recorded_hash`、`variable_role_injection_is_rejected`、`unlicensed_scoped_prompt_is_403_license_required`、`non_prompt_requests_add_no_pg_round_trip`（`pg_stat_database` 差值为 0）、`expansion_applies_only_to_chat_completions_and_responses`。
- [x] **Step 2: CP 红灯。**
- [ ] **Step 3: 实现。**
- [ ] **Step 4: 过滤测试** `app::inference::prompt::` 加 P3 `app::inference::` 回归集。
- [x] **Step 5: 提交** `feat(inference): expand prompt templates before model resolution`。

### Task 9: prompt 外部源：适配器、同步任务与有界按需拉取（§8.23.1 外部源，§8.16 "prompt 外部源同步"）

**Files:**
- Create: `crates/infra-prompt-sources/src/{gitlab.rs, bitbucket.rs, generic_api.rs, arize_phoenix.rs, langfuse.rs, humanloop.rs, fetch.rs}`、`crates/app/src/prompts/{sync.rs, on_demand.rs}`、`tests/test_suite/src/fake_prompt_source.rs`；Modify: `crates/ports/src/platform.rs`（`PromptSource`）
- Test: `tests/test_suite/suite/infra_prompt_sources/sources.rs`、`suite/app/prompts/sync.rs`

**Interfaces:**
- Consumes: Task 7 的 `PromptRepo`；P1 `JobScheduler`（`app::jobs::{Job, Schedule::Every}`，选主）；`infra_http::{HttpClients, UrlPolicy}`；`credential_id` 经 `CredentialResolver`（仅调用栈内持有 `SecretValue`）。
- Produces（新增）：`ports::platform::PromptSource::fetch(&self, cfg: &SourceConfig, r#ref: &str, limits: FetchLimits) -> BoxFuture<Result<FetchedPrompt, SourceError>>`；六个适配器（gitlab、bitbucket、generic_api、arize_phoenix、langfuse、humanloop，OD-20）；`PromptSyncJob`（`Schedule::Every(5 min)` 可配，按 `prompts.tracked_refs` 拉取，内容哈希变化才插入 `origin = sync` 版本行）；`OnDemandFetch`（请求指定的 ref 不在 `tracked_refs` 时有界拉取，超时 3 s、大小 ≤ 256 KiB、出站经 `UrlPolicy`，写入 `origin = on_demand` 版本行，其后同 ref 直接命中）；ref 优先级 `prompt_version` -> `git_ref` -> manager 的 `ref` -> 配置的 branch；失败返回 502 `prompt_source_unavailable` 且不静默降级到其他版本；Bitbucket 的 base URL 按配置生效（修复旧缺陷）。
- [ ] **Step 1: 写失败测试**（假对端 `FakePromptSource` 按各平台公开 API 的线形态实现，夹具出处写入 `fixtures/prompt_sources/SOURCE.toml`，只验证本仓请求构造、限额与错误分类，不冒充厂商行为）：`bitbucket_custom_base_url_is_honored`、`ref_priority_is_version_then_git_ref_then_manager_ref_then_branch`、`sync_inserts_a_version_only_when_content_hash_changes`、`sync_runs_only_on_the_leader`（两个实例，真实 advisory lock）、`on_demand_fetch_over_256kib_is_refused`、`on_demand_fetch_times_out_at_3s`、`on_demand_result_is_cached_as_a_version_row_and_hits_next_time`、`source_failure_is_502_and_never_serves_another_version`、`source_url_to_private_range_or_redirect_is_refused`（建连时校验，不跟随重定向）、`tracked_ref_requests_never_touch_the_network`、`source_credentials_never_appear_in_logs_debug_or_errors`、`external_content_is_stored_as_a_template_and_compiled_before_use`（外部内容含 `{% include %}` 被写入前拒绝）。live：`live::prompt_sources::{gitlab, bitbucket, generic_api, langfuse, arize_phoenix, humanloop}`，缺凭证 skip 并登记。（用例名已改：在 `app::prompts::sources`（29 个），如 `a_bitbucket_custom_base_url_is_honored_and_the_token_is_a_bearer`、`the_ref_is_the_requested_one_then_the_managers_then_the_branch`、`sync_inserts_a_version_only_when_the_content_hash_changes`、`an_on_demand_file_over_256_kib_is_refused_and_one_at_the_limit_is_taken`、`an_on_demand_fetch_gives_up_after_three_seconds`、`an_on_demand_result_is_stored_and_answers_the_next_request_from_the_store`、`a_failing_source_changes_nothing_and_never_serves_another_version`、`an_address_in_a_private_range_is_refused_for_an_organization_and_a_redirect_is_not_followed`、`a_tracked_ref_is_never_fetched_on_demand`、`a_credential_of_another_owner_is_not_sent_and_the_token_never_reaches_a_record`、`external_text_that_is_not_a_template_is_refused_before_it_is_stored`；只在 leader 上同步由 `app::prompts::service::a_deposed_leader_records_no_sync_result` 覆盖（围栏拒绝被罢免 leader 的记录）；`infra_prompt_sources::sources` 模块不存在）[closure-docs 2026-12-06，复审 2026-12-06c T15]
- [ ] **Step 2: CP 红灯。**
- [ ] **Step 3: 实现。**
- [ ] **Step 4: 过滤测试** `infra_prompt_sources::sources:: app::prompts::sync::`。
- [ ] **Step 5: 提交** `feat(prompts): external prompt sources with sync job and bounded on-demand fetch`。

### Task 10: `domain::platform::policy`：匹配、排序、继承、条件、状态机与 pipeline 折叠（§8.23.2 domain 部分，E-9）

**Files:**
- Create: `crates/domain/src/platform/policy/{mod.rs, matcher.rs, order.rs, inherit.rs, condition.rs, state.rs, pipeline.rs}`；Modify: `crates/domain/src/platform/mod.rs`、根 `Cargo.toml`（`regex` 已在 workspace 则复用）
- Test: `tests/test_suite/suite/domain/policy.rs`

**Interfaces:**
- Consumes: Task 4；P8 Task 6 的 CEL 静态代价估算（`condition.cel` 的写入时校验，依赖 P8 Task 6 落地）。
- Produces（新增）：`PolicyMatcher::matches(att: &Attachment, ctx: &MatchCtx) -> Option<MatchedVia>`（`MatchCtx { team_alias, team_id, key_alias, key_id, model, tags }`，模式为精确或以 `*` 结尾的前缀，teams、keys、models 三维都匹配，空列表等价 `["*"]`，`tags` 空不检查、非空至少命中一个，`id:` 前缀按 id 精确匹配）；`order_attachments(matched: Vec<Matched>) -> Vec<Matched>`（有 `priority` 的先按升序，其余按特异度全局 0 < teams 1 < keys 2 < tags 3 < models 4 再按维度数，策略按首次出现去重，`is_default` 只在没有任何非默认命中时生效）；`resolve_inheritance(chain: &InheritanceGraph, name) -> Result<Resolved, CycleError>`（根到叶逐层应用 add 再 remove，跳过自身 condition 不满足的层，环在写入时返回 `CycleError`，运行时遇环得到空链）；`ConditionEvaluator::eval(cond: &Condition, ctx: &MatchCtx) -> bool`（`condition.model` 字符串或列表，先精确、再 `regex` 的 fullmatch，非法正则按字面值；`validate_condition(c) -> Result<(), ConditionInvalid>` 在写入时拒绝只有 Python `re` 支持的构造（反向引用、环视），另支持 `condition.cel` 变量 `model/tags/team/key/org/route/request.metadata`，有求值时间与内存上限）；`state::transition(from, to) -> Result<(), IllegalTransition>`（允许 draft -> published、published -> production（旧 production 降为 published）、production -> published，禁止 draft -> production、published -> draft）；`pipeline::{Pipeline { mode, steps }, Step { guardrail, on_pass, on_fail, on_error, pass_data, modify_response_message }, validate(&Pipeline) -> Result<(), PipelineInvalid>, next(step: &Step, outcome: StepOutcome) -> Flow { Next, Allow, Block, ModifyResponse(String) }}`：`on_error` 缺省同 `on_fail`，`pass_data` 在 post_call 模式恒为真，步骤走完视为 allow。
- [x] **Step 1: 写失败测试**（表驱动，golden 来自参考源 `policy_matcher.py`、`attachment_registry.py`、`policy_resolver.py`、`condition_evaluator.py` 的分支，不读 `enterprise/`）：`policy::matcher_exact_prefix_and_empty_list_semantics`、`tags_empty_means_no_check_nonempty_needs_one_hit`、`id_prefix_matches_by_id_and_survives_alias_rename`、`ordering_priority_then_specificity_then_dimension_count`、`dedup_keeps_first_occurrence`、`default_attachment_applies_only_without_non_default_hits`、`inheritance_applies_add_then_remove_root_to_leaf`、`inheritance_skips_layers_whose_condition_fails`、`cycle_is_rejected_at_write_and_empty_at_runtime`、`condition_model_exact_then_fullmatch_then_literal_on_bad_regex`、`python_only_regex_constructs_are_rejected_at_write`（backreference、lookahead）、`regex_is_linear_time_on_pathological_input`（`(a+)+$` 类输入在时限内返回）、`state_machine_allows_exactly_the_three_transitions`、`pipeline_defaults_on_error_to_on_fail`、`pipeline_stops_at_first_allow_block_or_modify`、`pipeline_runs_to_end_means_allow`、`cel_condition_over_cost_budget_is_rejected_at_write`。
- [x] **Step 2: CP 红灯。**
- [ ] **Step 3: 实现，纯函数。**
- [ ] **Step 4: 过滤测试** `domain::policy::`，domain 覆盖率 100%。
- [x] **Step 5: 提交** `feat(domain): policy matching, ordering, inheritance, conditions and pipeline folding`。

### Task 11: 策略仓储、配置快照、`PolicySource` 真实实现与请求路径收集（§8.23.2 组织边界与请求路径，E-9）

**Files:**
- Create: `crates/infra-postgres/src/policies.rs`、`crates/app/src/policy/{mod.rs, resolver.rs, source.rs}`；Modify: `crates/ports/src/platform.rs`（`PolicyRepo`）、`crates/app/src/config/snapshot.rs`（分片：production 版本与附件进入快照）、`crates/app/src/inference/{pipeline.rs, services.rs}`（收集点，共享文件）
- Test: `tests/test_suite/suite/app/policy/resolver.rs`、`suite/infra_postgres/policies.rs`

**Interfaces:**
- Consumes: Task 1、10；P8 `ports::guardrail::PolicySource::attachments(&self, ctx: &ResolveCtx) -> BoxFuture<Vec<PolicyAttachment>>` 与 `GuardrailResolver::resolve`（依赖 P8 Task 8、39）；P6 `Gate::runtime(FeatureId::ScopedPolicies, ..)`；`Action::PolicyTest`。
- Produces（新增）：`app::policy::{PolicyResolver::collect(&self, ctx: &MatchCtx, p: &Principal, request_policies: &[String]) -> Result<ResolvedPolicies { guardrails, pipelines, applied, sources }, PolicyError>, SnapshotPolicySource: PolicySource}`；来源三类：附件匹配、实体直接挂载（key、team、project、user 的 `policies[]`）、请求体 `policies`（只允许本组织可见的 policy 名，或 `policy_<uuid>` 的 draft 与 published 版本且调用者具备 `policy:test`，设计 §8.23.2 决定）；production 版本与附件进入配置快照（不增加请求路径 PG 往返），draft 与 published 按 id 存实例内 LRU（容量可配），未命中查一次 PG；组织私有附件只匹配本组织请求，全局附件按 `scope_orgs` 限定；组织私有策略只能引用本组织可见的 guardrail；快照中被引用的 guardrail 已删除时按 fail_closed 返回 503 `policy_unresolvable` 并告警；写响应头 `x-litellm-applied-policies` 与 `x-litellm-policy-sources`；`SnapshotPolicySource` 替换 P8 返回空的生产实现，同一 `resolve` 保证"预览等于实际"。
- [x] **Step 1: 写失败测试**：`app::policy::org_private_attachment_never_matches_another_org`（跨租户）、`global_attachment_with_scope_orgs_applies_only_to_listed_orgs`、`request_uuid_policy_requires_policy_test_permission`（普通 key 带 `policy_<uuid>` 被拒，防止绕过 production 策略）、`deleted_guardrail_in_snapshot_fails_closed_503_with_alert`（改坏版本：静默跳过必须失败）、`org_policy_cannot_reference_another_orgs_guardrail`、`production_resolution_adds_no_pg_round_trip`、`draft_lru_miss_does_one_pg_read_then_hits`、`direct_attachment_unlicensed_is_403_license_required`、`applied_policy_headers_match_resolver_output`、`preview_equals_actual_for_equal_inputs`、`policy_snapshot_updates_on_config_revision_notify`、`key_policy_list_cannot_name_another_orgs_policy`。
- [x] **Step 2: CP 红灯。**
- [ ] **Step 3: 实现。**
- [ ] **Step 4: 过滤测试** `app::policy:: infra_postgres::policies::`，P8 `guardrails::resolver::` 回归。
- [x] **Step 5: 提交** `feat(policy): policy repository, snapshot shard and real policy source`。
- **实现回写（E-P9T11）**：`PolicySource::attachments` 改返回 `Result<_, PolicyFailure>`，`ResolveCtx` 增 `PolicyFacts`，`PolicyAttachment` 增 `via`，`PolicyResolver::collect` 取快照与 `ResolveCtx`，`Principal` 增 `policies` 与 `key_alias`，key 创建增 `policies` 与 `scoped_policies` 门控，team、project、user 的直接挂载写入与门控归 Task 13，CEL 运行器生产实现与 `route` 变量归 Task 54。详见设计 §8.23.2 实现回写。

### Task 12: `PipelineExecutor`：把 pipeline 步骤接到 guardrail 管道（§8.23.2 pipeline 执行器，§8.6，§8.20.2）

**Files:**
- Create: `crates/app/src/policy/pipeline.rs`；Modify: `crates/app/src/guardrails/{mod.rs, binder.rs}`（P8 Task 39b 的装配点，加入 pipeline 管理的 guardrail 不独立执行）
- Test: `tests/test_suite/suite/app/policy/pipeline.rs`

**Interfaces:**
- Consumes: Task 10 `pipeline::next`；P8 Task 40 的 guardrail 执行器与 Task 42 的 `GuardrailBlocked` 错误形态、Task 40b `GuardrailPlugin`、Task 41 的流式检查策略、Task 38 的 `GuardrailView`（依赖 P8 落地）。
- Produces（新增）：`PipelineExecutor::{run_pre(&self, plan: &PipelinePlan, view: &mut dyn GuardrailView, cx) -> Result<PipelineVerdict, AppError>, run_post(..)}`：每个步骤就是一次 guardrail 驱动调用，pre_call 在插件 `pre_call` 阶段，post_call 在 `post_call` 阶段；`pass_data` 为真时把改写后的数据传给下一步；block 时若驱动抛出了原始错误则重新抛出，否则 400 `guardrail_pipeline_error` 且 `pipeline_context = {policy, step_results}`；pipeline 管理的 guardrail 不再独立执行；流式请求的 post_call pipeline 默认要求 `requires_full_response`，只有显式缓冲模式才执行；`modify_response`：非流式替换输出，流式且尚未发出首个内容事件时替换输出，流已开始则以协议错误事件结束（设计 §8.3）。
- [x] **Step 1: 写失败测试**（P8 的 `FakeGuardrailVendor` 只作驱动对端）：`step_error_follows_on_error_which_defaults_to_on_fail`、`fail_open_step_error_is_counted_and_never_silent`、`pipeline_managed_guardrail_is_not_also_run_standalone`（改坏版本：重复执行必须失败）、`pass_data_forwards_masked_text_to_the_next_step`、`skip_result_follows_next`、`block_without_original_error_is_400_guardrail_pipeline_error_with_step_results`、`post_call_pipeline_on_a_stream_waits_for_the_full_response_by_default`、`modify_response_after_first_content_event_ends_with_a_protocol_error_event`（不是干净关闭）、`secret_split_across_chunks_is_blocked_in_buffered_mode`、`tool_arguments_and_nested_content_reach_pipeline_steps`、`pipeline_inspects_the_same_positions_as_a_standalone_guardrail`（防绕过：同一输入两条路径得到相同判决）、`pipeline_step_timeout_is_a_step_error_not_a_hang`。
- [x] **Step 2: CP 红灯。**
- [ ] **Step 3: 实现。**
- [ ] **Step 4: 过滤测试** `app::policy::pipeline::` 与 P8 `guardrails::` 回归。
- [x] **Step 5: 提交** `feat(policy): pipeline executor over guardrail steps with streaming rules`。
- **实现回写（E-P9T12）**：执行器与 `PipelinePlugin` 在 `app::policy::pipeline`，`PipelineBlocked` 下沉 domain，`RejectDetail` 增 `PipelineBlocked`，modify_response 经 P8 的 ContentFilter 呈现表达，计价 guardrail 不能做步骤（登记债务），两个需要缓冲流式装配的用例（`secret_split_across_chunks_is_blocked_in_buffered_mode`、`modify_response_after_first_content_event_ends_with_a_protocol_error_event`）随 P8 Task 70 的流式装配交付。 2026-11-30 更新：P8 Task 70 的 StreamGuard 不接 pipeline 绑定，两个用例以链层行为落地（`secret_split_across_chunks_is_blocked_in_buffered_mode`、`buffered_post_call_modify_response_ends_the_call_with_a_content_filter_block`），流层的协议错误事件部分登记为债务，见设计 §8.23.2。详见设计 §8.23.2 实现回写。

### Task 13: 策略管理 API：策略、版本、附件、resolve、estimate-impact、test-pipeline（§8.23.2 写入校验与失败处理，§8.23.26 policies 行）

**Files:**
- Create: `crates/app/src/policy/admin.rs`、`crates/api-http/src/admin/policies.rs`；Modify: `crates/infra-postgres/src/policies.rs`、`crates/api-http/src/admin/mod.rs`
- Test: `tests/test_suite/suite/app/policy/admin.rs`、`suite/api_http/policies.rs`

**Interfaces:**
- Consumes: Task 10、11、12；P6 `Gate::check_write(FeatureId::ScopedPolicies, ..)`（直接挂载的写入）；P8 `guardrail_configs`。
- Produces（新增）：`/admin/v1/policies`（CRUD、`versions`、`status` 迁移、`compare`、`resolved-guardrails`、`test-pipeline`、`resolve`、`usage/overview`）与 `/admin/v1/policy-attachments`（含 `estimate-impact`）；写入校验：add 中引用的 guardrail 不存在 422、remove 中不存在只告警、继承环 422、condition 正则含旧 `re` 专有构造 422、pipeline 结构非法 422；production 迁移与旧 production 降级同一事务；`estimate-impact` 在只读副本上统计 `spend_events` 过去 N 天被影响的请求数，只统计调用者可见组织；配置文件 seed 的 policy 修改返回 409；RBAC：全局需 `platform_admin`，组织私有需 `org_admin`，附件列表允许 `platform_viewer`。
- [x] **Step 1: 写失败测试**：`policy_inheritance_cycle_is_422`、`add_unknown_guardrail_is_422_remove_unknown_is_warning`、`production_promotion_demotes_the_previous_production_in_one_transaction`（并发两次提升只有一个成功）、`draft_to_production_is_rejected`、`seed_policy_modification_is_409`、`org_admin_cannot_write_global_policy_or_global_attachment`、`estimate_impact_never_counts_other_orgs_requests`（跨租户）、`attachment_with_foreign_org_scope_is_422`、`unlicensed_direct_attachment_write_follows_the_gate_matrix`（扩大与新增 403，收窄与删除成功，P6 门控矩阵）、`test_pipeline_runs_without_billing_a_real_call`、`stale_if_match_is_rejected`、`policy_changes_bump_the_org_config_revision_in_the_same_transaction`。
- [x] **Step 2: CP 红灯。**
- [ ] **Step 3: 实现。**
- [ ] **Step 4: 过滤测试** `app::policy::admin:: api_http::policies::`，`sqlx-prepare --check`。
- [x] **Step 5: 提交** `feat(policy): policy and attachment admin api with write-time validation`。
- **实现回写（E-P9T13）**：并发提升被串行化而非"只有一个成功"；五条路由、seed 409（`policies.managed_by`）、附件的 production 前置检查与路由级测试已补完，`PipelineDryRun` 生产实现随 Task 54，详见设计 §8.23.2 实现回写。

### Task 13b: `policy-templates`：内置模板、enrich、suggest 与 test（§8.23.2 模板与辅助接口，E-7）

**Files:**
- Create: `crates/domain/src/platform/policy/templates.rs`、`crates/domain/data/policy_templates.json`（18 个内置模板，数据取自参考源 `litellm/policy_templates_backup.json`，非 enterprise 文件，`include_str!`）、`crates/app/src/policy/templates.rs`、`crates/api-http/src/admin/policy_templates.rs`
- Test: `tests/test_suite/suite/domain/policy_templates.rs`、`suite/app/policy/templates.rs`

**Interfaces:**
- Consumes: Task 5 `SubCallRunner`、Task 4 `UsageOrigin::PolicyTemplateAssist`；`infra_http::UrlPolicy`（可选远程刷新，10 s 超时，失败回退内置，离线模式只用内置）。
- Produces（新增）：`/admin/v1/policy-templates`（列表与 id 查找同一份内置数据）、`enrich`（含 SSE `competitor`、`status`、`error`、`done` 与 keepalive）、`suggest`（强制工具 `select_policy_templates`，`temperature = 0.2`，目标 deployment 不支持 `tools` 返回 400）、`test`（只对 `litellm_content_filter` 类定义生效，其余 `unsupported`，整体优先级 blocked > masked > error > unsupported > passed）；enrich 默认模型 `gpt-4o-mini`、`temperature = 0.3`，发现、变体、细化三段 prompt 与 suggest 的系统与用户 prompt 原文逐字取自设计 §8.23.2，名称上限 100、逐行 `strip().strip(".-) ")` 后长度 ≤ 1 丢弃、大小写不敏感去重，合成把 blocked words 写入 11 个固定 guardrail 名；子调用经 `SubCallRunner`，归属调用者 team，`origin = policy_template_assist`，调用失败发现返回空列表、变体返回空映射并在 `warnings` 中给出原因（含 `budget_denied`），不让预算拒绝变成静默的空成功。
- [x] **Step 1: 写失败测试**：`domain::policy_templates::builtin_set_has_18_templates_and_ids_are_unique`、`list_and_lookup_use_the_same_data`（旧系统不一致的缺陷，改坏版本：列表走远程必须失败）、`prompt_texts_equal_the_design_verbatim`（对设计原文做字节比较）、`app::policy::templates::llm_output_is_treated_as_data_capped_at_100_names_and_deduplicated_case_insensitively`、`suggest_drops_template_ids_the_model_invented`、`suggest_without_tools_capability_is_400`、`enrich_failure_returns_empty_with_warnings`、`enrich_budget_denial_surfaces_in_warnings_and_is_billed_to_nothing_extra`、`enrich_and_suggest_bill_the_callers_team_with_policy_template_assist_origin`、`remote_refresh_failure_falls_back_to_builtin_and_offline_never_fetches`、`remote_refresh_to_private_range_is_refused`、`test_endpoint_priority_blocked_over_masked_over_error_over_unsupported_over_passed`、`brand_name_cannot_break_out_of_the_discovery_prompt_into_other_instructions`（注入边界：品牌名只作为数据代入）。
- [x] **Step 2: CP 红灯。**
- [ ] **Step 3: 实现。**
- [ ] **Step 4: 过滤测试。**
- [x] **Step 5: 提交** `feat(policy): builtin policy templates with enrich, suggest and test`。
- **实现回写（E-P9T13b）**：`AssistModel` 与 `DefinitionTester` 生产实现、SSE 形态、远程刷新未交付，详见设计 §8.23.2 实现回写。

### Task 14: `domain::decisions`：IR、SystemOne 与 Decisions 双向桥接与 golden（§7.5.4、§8.23.3，P4 OD-3，D6）

**Files:**
- Create: `crates/domain/src/decisions/{mod.rs, ir.rs, systemone.rs, openai.rs, extraction.rs}`、`crates/domain/data/decisions_golden/`（逐分支夹具）
- Test: `tests/test_suite/suite/domain/decisions.rs`

**Interfaces:**
- Consumes: 参考源 `litellm/decisions/call.py` 与 `litellm/llms/base_llm/decisions/transformation.py`、`litellm/llms/openai/decisions/transformation.py` 的映射函数（`systemone_request_to_ir`、`ir_to_systemone_response`、`openai_request_to_ir`、`ir_to_openai_response`，非 enterprise，只读）。
- Produces（新增）：`decisions::ir::{IrRequest, IrQuestion::{Noul, Choice, Score, Box, Predicate}, IrAnswer, IrRefusal, IrResponse}`；`systemone::{parse(&Value) -> Result<SystemOneRequest, DecisionsError>, to_ir, from_ir}`（`state` 加以名字为键的 `questions`，题型 `noul|choice|score|box`，图片在 `assets`）；`openai::{parse, to_ir, from_ir}`（`input` 加 `questions`，1 至 128 项，题型 `predicate|choice|score|box`）；`bridge::{systemone_to_decisions, decisions_to_systemone}`：答案保持调用方的键名或顺序；`extraction::{ExtractionRequest, FieldKind::{Text, Number, Date, Time, Datetime, Duration, List, Estimate, Forecast}, parse}`：`state` 加最多 4 张图片且只接受 data URL，未知顶层键返回 `UnknownKey`，除非 `drop_params`。
- [x] **Step 1: 写失败测试**（golden 夹具逐分支取自参考源映射函数，夹具首行写参考源文件与行号，两个方向各一组）：`decisions::systemone_to_ir_golden_per_question_kind`、`decisions::ir_to_openai_golden_per_question_kind`、`openai_to_ir_to_systemone_roundtrip_preserves_caller_keys_and_order`、`question_count_bounds_1_to_128`、`extraction_accepts_only_data_url_images_and_at_most_4`、`extraction_unknown_top_level_key_is_error_unless_drop_params`、`refusal_maps_in_both_directions`、`box_question_geometry_is_preserved`、`bridge_never_invents_answers_for_unanswered_questions`。
- [x] **Step 2: CP 红灯。**
- [ ] **Step 3: 实现，纯函数。**
- [ ] **Step 4: 过滤测试** `domain::decisions::`。
- [x] **Step 5: 提交** `feat(domain): decisions ir with systemone and openai bridges`。
- **实现回写（E-P9T14）**：IR 只保留 `Predicate`（`Noul` 与 `Predicate` 同一题型），`IrRefusal` 为 `IrAnswer::Refusal`；`bridge` 内联在 `mod.rs`；SystemOne 形态问题顺序按名字排序（`Value` 的对象键序）；`call.py` 的运行时裁剪随 Task 15，详见设计 §8.23.3 实现回写。

### Task 15: Decisions 与 extraction 端点、provider 端口与透传路由（§8.23.3 新设计，A.2 Decisions 三条）

**Files:**
- Create: `crates/protocol/src/decisions.rs`、`crates/ports/src/decisions.rs`、`crates/app/src/platform/decisions/{mod.rs, endpoints.rs}`、`crates/api-http/src/inference/decisions.rs`；Modify: `crates/ports/src/provider.rs`（`ProviderPorts.decisions`、`ProviderPorts.extraction`，并入 `port_ids`，`MixedPorts` 同样检查，依赖 P4 Task 4 的端口扩展约定）、`crates/app/src/inference/models.rs`（模型组 `mode` 与 `supported_endpoints`）、`crates/protocol/src/lib.rs`
- Test: `tests/test_suite/suite/app/platform/decisions.rs`、`suite/api_http/decisions.rs`

**Interfaces:**
- Consumes: Task 14；P3 `CallEndpoint`（`pipeline.rs` 复用，`PROTOCOL` 新增三个 `Protocol` 变体按 P4 Task 3 约定）、P4 Task 24 的透传注册（`/bespoke/v1/systemone`、`/eu_jev/v1/systemone`、`/laya/v1/systemone`，依赖 P4 Task 24 落地）、P3 多模态取图（`UrlPolicy`）。
- Produces（新增）：`protocol::decisions::{DecisionsRequest, SystemOneRequest, ExtractionRequest}` 与响应；`ports::decisions::{DecisionsProvider::decide, ExtractionProvider::extract}`（`BoxFuture`，返回 `(Response, Usage)`）；端点 `POST /v1/decisions`、`/decisions`、`/v1/systemone`、`/systemone`、`/v1/extraction`、`/extraction`，全部走 `CallPipeline`（认证、guardrail、路由、准入、结算），不支持流式（`stream = true` 返回 400 `streaming_not_supported`），计费 `UsageDetail::Llm`、图片按 `image_in`；`/v1/extraction` 对所有持 key 的调用者开放（修正旧系统遗漏，设计 §8.23.3 决定）；两种格式按目标 provider 需要互相转换；模型组列表暴露 `mode`（`decisions` 与旧别名 `evaluation`）与 `supported_endpoints`（含 `/v1/decisions`、`/v1/systemone`），guardrail UI 设置接口的 `decision_model_providers` 由 P8 `/guardrail-drivers` 提供，本任务不重复。
- [x] **Step 1: 写失败测试**（`StubDecisions` 类型化桩，E-LIVE-1 窄例外，用例给定 usage 只验证结算与控制流）：`app::platform::decisions::extraction_is_open_to_any_key_with_a_valid_key`、`stream_true_is_400_streaming_not_supported`、`systemone_request_is_bridged_when_the_target_speaks_decisions`、`answers_keep_caller_key_names_and_order_through_the_pipeline`、`remote_image_fetch_goes_through_url_policy_and_size_limit`（私网与重定向被拒，无网关内回环读取）、`billing_counts_llm_tokens_and_images`、`hard_budget_denies_before_any_upstream_call`、`model_listing_exposes_mode_decisions_and_alias_evaluation_with_supported_endpoints`、`three_systemone_passthrough_routes_are_registered_and_use_the_passthrough_header_policy`、`decision_body_content_is_not_logged_when_content_policy_is_none`。
- [x] **Step 2: CP 红灯。**
- [ ] **Step 3: 实现。**
- [ ] **Step 4: 过滤测试** `app::platform::decisions:: api_http::decisions::`。
- [x] **Step 5: 提交** `feat(inference): decisions, systemone and extraction endpoints`。
- **实现回写（E-P9T15）**：`Protocol` 为 `Decisions` 与 `Extraction` 两个变体（OpenAI 与 SystemOne 形态共用一个 provider 能力）；远程图片由边缘在认证之后经 `DocumentFetcher` 取回内联，客户端地址不发往上游；三条 systemone 透传路由顺延到 15c；详见设计 §8.23.3 实现回写。

### Task 15b: decisions provider 适配器 A（openai、azure、azure_ai、openrouter、fireworks_ai、perplexity、databricks、hosted_vllm、lm_studio、ollama，§8.23.3 provider 表）

**Files:**
- Modify: 各 provider 所在 crate（`infra-providers-openai`、`infra-providers-azure-ai`、`infra-providers-compat`、`infra-providers-native`）的适配器与 `specs/*.toml`；Create: `tests/test_suite/src/fake_decisions_upstream.rs`、`fixtures/decisions/SOURCE.toml`
- Test: `tests/test_suite/suite/providers/decisions_a.rs`

**Interfaces:**
- Consumes: Task 15 的端口；P3/P5 已有这些 provider 的适配器与 spec 引擎（依赖 P5 对应批次落地，未落地者只在 spec 加 `decisions` 能力并记顺延）；每个适配器的目标线形态（OpenAI Decisions 形或 SystemOne 形）取自参考源 `litellm/llms/<provider>/decisions/transformation.py`（实现者逐个核对并写入 `SOURCE.toml`）。
- Produces: 每个 provider 声明 `dec` 端点能力、认证与路径，`Usage` 取上游报告值（A）否则按请求估算（E，§8.18.3），费用上界能力矩阵行（§17）。
- [x] **Step 1: 写失败测试**：每个 provider 一组 `providers::decisions_a::<provider>::{request_is_built_in_the_declared_wire_form, usage_is_taken_from_upstream_report_or_flagged_estimated, auth_header_comes_from_the_declared_credential_only}`，由 `FakeDecisionsUpstream` 回放参考源示例形态的响应（只验证本仓请求构造与错误分类），另有 `decisions_a::unsupported_response_shape_is_a_typed_error_not_a_panic`、`decisions_a::provider_error_status_is_classified_for_retry_and_fallback`。live：`live::decisions_a::<provider>`，缺凭证 skip 并登记。
- [x] **Step 2: CP 红灯。**
- [ ] **Step 3: 实现。**
- [ ] **Step 4: 过滤测试** `providers::decisions_a::`。
- [x] **Step 5: 提交** `feat(providers): decisions capability for openai-family providers`。
- **实现回写（E-P9T15b）**：本批交付共享线形、OpenAI、Azure、fireworks_ai（compat spec 引擎新增 decisions 服务）与 ollama（native）适配器；azure_ai、openrouter、perplexity、databricks、hosted_vllm、lm_studio 为 deferred（依赖 P5 对应批次提供适配器面，落地后只补各自路径、认证与 `caps`，不在 15b 内另建 HTTP 管线），详见设计 §8.23.3 实现回写。

### Task 15c: decisions provider 适配器 B 与 extraction（typesafe、nace、strands_decider、laya、bespoke、eu_jev、cloudflare 的 decisions 与 extraction，§8.23.3）

**Files:**
- Modify: `infra-providers-native`、`infra-providers-compat` 的适配器与 spec；Test: `tests/test_suite/suite/providers/decisions_b.rs`

**Interfaces:**
- Consumes: Task 15、15b 的测试支架；cloudflare 是唯一 extraction provider（设计 §8.23.3）。
- Produces: 六个 decisions provider 与 cloudflare 的 `dec` 加 `extr` 能力；其余同 Task 15b。
- [x] **Step 1: 写失败测试**：同 Task 15b 三条逐 provider 用例，另加 `decisions_b::cloudflare_extraction_builds_the_declared_request_and_maps_fields_by_kind`、`decisions_b::non_cloudflare_provider_rejects_extraction_with_a_typed_capability_error`、`decisions_b::laya_bespoke_eu_jev_passthrough_and_adapter_share_one_credential_source`、`decisions_b::three_systemone_passthrough_routes_are_registered_and_use_the_passthrough_header_policy`（自 Task 15 顺延，E-P9T15）。
- [x] **Step 2 至 Step 4**：同 Task 15b。
- [x] **Step 5: 提交** `feat(providers): decisions and extraction for native providers`。
- **实现回写（E-P9T15c 第一批）**：交付 eu_jev、nace、laya、bespoke、cloudflare 的 compat spec（decisions，cloudflare 另含 extraction），spec 引擎新增 extraction 服务、`models` 清单、`[services.decisions.images]` 与 native 钩子 `model_segments`、`request_model`，三条 systemone 透传路由（`Handler::{Bespoke, EuJev, Laya}`，只开 `POST /{p}/v1/systemone`），用例 `three_systemone_passthrough_routes_are_registered_and_use_the_passthrough_header_policy`、`laya_bespoke_eu_jev_passthrough_and_adapter_share_one_credential_source`、cloudflare extraction 与非 cloudflare 能力错误用例都在 `infra_providers::decisions_b`（透传路由用例在 `domain::passthrough::provider`）。typesafe 在第二批交付（部署参数 opt-in 与 image->asset 重写），strands_decider 记为 deferred（ARN 装不进 `Endpoint::Url`，依赖 P5 aws 批次的裁定），详见设计 §8.23.3 实现回写。

---

## Part C：Skills、Memory 与 Workflows

### Task 16: `BlobStore` 与 `infra-documents`：分块加密存储、zip 安全检查与 PDF 文本提取（§8.23.4 本地存储、§8.23.8 ingest，D1、D7）

**Files:**
- Create: `crates/ports/src/blob.rs`（`BlobStore`）、`crates/ports/src/documents.rs`（`ArchiveInspector`、`PdfExtractor`）、`crates/infra-postgres/src/blobs.rs`、`crates/infra-documents/{Cargo.toml, src/{lib.rs, zip.rs, pdf.rs}}`；Modify: 根 `Cargo.toml`、`xtask/src/deps.rs`、`crates/ports/src/lib.rs`
- Test: `tests/test_suite/suite/infra_postgres/blobs.rs`、`suite/infra_documents/{zip.rs, pdf.rs}`

**Interfaces:**
- Consumes: Task 1 的 `blobs`；`app::secrets::TeamSealer::{seal, open}`（AAD 由本任务定义）；`ports::secrets::{Envelope, TeamDekRepo}`。
- Produces（新增）：`BlobStore::{put<'a>(&'a self, team: TeamId, owner: BlobOwner, body: BoxStream<'a, Result<Bytes, BlobError>>, max_bytes: u64) -> BoxFuture<Result<BlobRef { id, sha256, size }, BlobError>>, open(&self, team, id) -> BoxStream<Bytes>, delete(&self, team, id)}`：流式写入，每块 ≤ 8 MiB，块用 team DEK 加密，AAD = `blob_id || chunk_no`（防块在 blob 之间或位置之间被调换），超过 `max_bytes` 立即中止并清理已写块；`ArchiveInspector::inspect_zip(&self, body: BoxStream<Bytes>, limits: ZipLimits) -> Result<ZipReport { files, unpacked_bytes, has_skill_md, has_readme }, ZipError>`（拒绝：解压后总量或文件数超限、单文件压缩比异常、嵌套归档、绝对路径、含 `..` 的路径、符号链接条目、设备文件、重复路径）；`PdfExtractor::extract_text(&self, body, limits) -> Result<String, DocError>`（Rust 库 `pdf-extract` 或 `lopdf`，页数与输出字符上限，解析在 `spawn_blocking`，超时可取消）。UI logo 的 blob 复用由 P10 接入，本任务不实现。
- [x] **Step 1: 写失败测试**：`infra_documents::zip::zip_bomb_by_total_unpacked_size_is_rejected_before_unpacking_all`、`compression_ratio_bomb_is_rejected`、`path_traversal_and_absolute_names_are_rejected`、`symlink_and_device_entries_are_rejected`、`file_count_over_limit_is_rejected`、`nested_archive_is_rejected`、`duplicate_paths_are_rejected`、`report_flags_skill_md_and_readme_case_sensitively`、`infra_documents::pdf::malformed_pdf_is_a_typed_error_and_never_a_panic`、`pdf_page_and_output_limits_apply`；`infra_postgres::blobs::put_streams_without_buffering_the_whole_body`（内存峰值断言：64 MiB 输入时常驻不超过 2 个块）、`chunk_swapped_between_blobs_fails_authentication`、`chunk_reordered_inside_a_blob_fails_authentication`、`blob_of_another_team_cannot_be_opened`、`put_over_max_bytes_aborts_and_leaves_no_chunks`、`stored_bytes_do_not_contain_the_plaintext`、`delete_removes_every_chunk`。
- [x] **Step 2: CP 红灯。**
- [ ] **Step 3: 实现。**
- [ ] **Step 4: 过滤测试** `infra_documents:: infra_postgres::blobs::`。
- [x] **Step 5: 提交** `feat(storage): chunked encrypted blob store and safe archive and pdf inspection`。

### Task 17: skills 数据面 API、语义搜索与公开发现（§8.23.4 新设计，D7、D12）

**Files:**
- Create: `crates/infra-postgres/src/skills.rs`、`crates/app/src/platform/skills/{mod.rs, service.rs, discovery.rs}`、`crates/api-http/src/inference/skills.rs`、`crates/api-http/src/public/skills_index.rs`；Modify: `crates/ports/src/platform.rs`（`SkillRepo`）
- Test: `tests/test_suite/suite/app/platform/skills.rs`、`suite/api_http/skills.rs`

**Interfaces:**
- Consumes: Task 16、Task 5（`SubCallRunner::embed`、`SubCallParent::system`）、Task 4 的 `similarity::top_k`；P4 Task 15 的 Anthropic 托管 skill（`custom_llm_provider = anthropic` 时的路径，不在本任务，路由按该字段分流）。
- Produces（新增）：`POST/GET /v1/skills`、`GET/DELETE /v1/skills/{id}`、`GET /v1/skills/{id}/archive`（`custom_llm_provider = litellm_proxy` 时落本地）；`SkillService::{create, get, list, delete, search}`：id 为 `litellm_skill_` 加 ULID，作用域固定 `(team_id, owner_principal)`，team_admin 可见本团队全部，org_admin 可见本组织全部，跨作用域读与删一律 404；上传先经 `inspect_zip`，必须含 `SKILL.md`、`README.md` 或 `instructions`，上限 64 MiB，每组织 ≤ 10,000 个；zip 正文进 `BlobStore`（不放实体行）；语义搜索 `GET ?query=&top_k=`：embedding 模型取组织级 `skill_search_embedding_model`，写入时计算并存向量（归属 `SubCallParent::system`，D12），查询 embedding 是子调用计入调用者，实例内按 `similarity::top_k` 在调用者可见集合上排序，不引入 pgvector；公开发现：`GET /.well-known/skills/index.json?org=<slug>`，只列 `visibility = public` 且（全局或所属组织 `public_skills_index = true`）的 skill，无参数只列全局，最多 1000 项，archive 只能经该索引列出的 id 下载并带 `Cache-Control: max-age=3600`；旧路径 `/.well-known/agent-skills/index.json` 由该路径取代，附录 A 注明；公开端点无鉴权，按 IP 限流并有出站字节上限。
- [x] **Step 1: 写失败测试**：`foreign_team_skill_read_and_delete_are_404`（跨租户）、`team_admin_lists_team_org_admin_lists_org`、`invalid_zip_is_400_and_stores_no_blob`、`zip_without_skill_md_readme_or_instructions_is_400`、`skill_over_64mib_is_413_before_buffering`、`org_over_10000_skills_is_rejected`、`private_skill_never_appears_in_the_public_index`、`org_without_public_skills_index_is_not_listed_even_if_skill_is_public`、`archive_download_requires_the_skill_to_be_listed`（改坏版本：按 id 直接下载必须失败）、`public_index_is_capped_at_1000_and_sets_cache_control`、`search_ranks_by_cosine_over_visible_skills_only`、`query_embedding_is_billed_to_the_caller_as_a_subcall`、`write_time_embedding_is_billed_to_the_system_team`、`skill_instructions_are_not_written_to_logs`、`deleting_a_skill_deletes_its_blob`、`anthropic_provider_requests_are_not_handled_locally`。
- [x] **Step 2: CP 红灯。**
- [ ] **Step 3: 实现。**
- [ ] **Step 4: 过滤测试。**
- [x] **Step 5: 提交** `feat(skills): local skill storage, semantic search and public discovery`。

### Task 18: Memory（§8.23.5 新设计）

**Files:**
- Create: `crates/infra-postgres/src/memories.rs`、`crates/app/src/platform/memory/{mod.rs, service.rs}`、`crates/api-http/src/inference/memory.rs`；Modify: `crates/ports/src/platform.rs`（`MemoryRepo`）
- Test: `tests/test_suite/suite/app/platform/memory.rs`、`suite/infra_postgres/memories.rs`

**Interfaces:**
- Consumes: Task 1、`TeamSealer`、`Principal`。
- Produces（新增）：`/v1/memory*`（`POST`、`GET ?key=&key_prefix=&search=&page=&page_size≤500`、`GET/PUT/DELETE /v1/memory/{key:path}`，PUT 为 upsert）；`MemoryService`：唯一约束 `(org_id, key)`，`value` 以 team DEK 加密（纯用户行用创建时所用 key 的 team 的 DEK，并记 `dek_team_id`），`search` 只匹配 key 前缀或 memory_id，不搜索 value；RBAC：读本人行加本人所属 team 的团队行，team_admin 读本团队全部，org_admin 读本组织全部；写规则同旧 handler，创建时不能指定他人的 `user_id` 或自己不属于的 `team_id`（403）；前缀查询的 `%` 与 `_` 转义为字面量；不参与推理请求。
- [x] **Step 1: 写失败测试**：`same_key_in_two_orgs_neither_conflicts_nor_leaks_existence_via_409`、`value_is_ciphertext_at_rest`（直接读行，字节中不含明文）、`user_row_decrypts_with_the_recorded_dek_team_even_after_the_keys_team_changed`、`member_reads_own_rows_and_own_team_rows_only`、`team_admin_reads_team_and_org_admin_reads_org`、`cannot_create_a_row_for_another_user_or_a_foreign_team_403`、`key_prefix_with_like_metacharacters_is_matched_literally`、`search_matches_key_and_id_never_the_value`、`page_size_above_500_is_rejected_or_clamped_per_the_admin_convention`、`put_is_upsert_and_bumps_version`、`delete_of_a_foreign_row_is_404`、`memory_values_never_reach_logs_or_audit_details`、`memory_endpoints_add_no_hook_to_the_inference_pipeline`（源码扫描：`app::inference` 不引用 memory）。
- [x] **Step 2: CP 红灯。**
- [ ] **Step 3: 实现。**
- [ ] **Step 4: 过滤测试。**
- [x] **Step 5: 提交** `feat(memory): tenant scoped encrypted key value memory`。
- **实现回写（Task 18）**：设计 §8.23.5 末尾已写入与代码一致的实现回写。实际落点：`crates/api-http/src/memory.rs`（路由放在 crate 根，不在 `inference/` 下）、`crates/app/src/platform/memory/{mod.rs, service.rs}`、`crates/infra-postgres/src/memories.rs`、`crates/ports/src/platform.rs`（`MemoryRepo`）；`principal_id` 与 `holds_role` 上移到 `app::platform`，skills 与 memory 共用。测试在 `suite/app/platform/memory.rs` 与 `suite/api_http/memory_routes.rs`，仓储行为（LIKE 转义、唯一约束、排序、分页）都经服务测试覆盖，没有单独的 `suite/infra_postgres/memories.rs`。偏差：响应无 `updated_by`，value 与 metadata 与 key 有上限，`page_size` 越界返回 400。

### Task 19: Workflows（§8.23.14 新设计）

**Files:**
- Create: `crates/infra-postgres/src/workflows.rs`、`crates/app/src/platform/workflows/{mod.rs, service.rs}`、`crates/api-http/src/inference/workflows.rs`；Modify: `crates/ports/src/platform.rs`（`WorkflowRepo`）
- Test: `tests/test_suite/suite/app/platform/workflows.rs`

**Interfaces:**
- Consumes: Task 1；`KeyScope::WorkflowsWrite`（已存在）。
- Produces（新增）：`/v1/workflows/runs`（`POST`、`GET ?workflow_type=&status=`，limit 默认 50 最大 250）、`GET/PATCH /v1/workflows/runs/{id}`、`.../events`（limit ≤ 500）、`.../messages`；序号在 run 行 `SELECT ... FOR UPDATE` 后递增 `next_seq`（不再 MAX+1 加冲突重试，消除 409，序号单调无空洞）；状态映射：`step.started` -> running、`step.failed` -> failed、`hook.waiting` -> paused、`hook.received` -> running，`completed` 只能经 PATCH；事件插入与状态更新同一事务；RBAC：写需 `workflows:write` scope（默认 platform_admin 与 org_admin，可授予 ServiceAccount），读本人或本 ServiceAccount 的 run，team_admin 读本 team，platform_viewer 读全部；归属记录为 principal，key 轮换后仍可访问。
- [x] **Step 1: 写失败测试**：`concurrent_event_inserts_get_dense_monotonic_sequences_without_409`（64 并发）、`event_kinds_drive_status_as_mapped_and_completed_is_patch_only`、`event_insert_and_status_update_are_one_transaction`（故障注入在状态更新前，事件也不留）、`write_without_workflows_write_scope_is_403`、`reads_are_scoped_to_principal_then_team_admin_then_platform_viewer`、`foreign_run_is_404`、`key_rotation_keeps_run_access`、`limit_defaults_and_caps_are_enforced`、`oversized_event_body_is_rejected_by_the_inbound_limit`。
- [x] **Step 2: CP 红灯。**
- [ ] **Step 3: 实现。**
- [ ] **Step 4: 过滤测试。**
- [x] **Step 5: 提交** `feat(workflows): run state store with dense event sequences`。
- 实现期裁定（回写设计 §8.23.14）：序号从 1 起，事件序号取 `next_seq`，消息序号同锁下 `MAX+1`；写 = `workflows:write` scope 且主体为 platform_admin、org_admin 或 ServiceAccount；读限调用者组织内（所有者、TeamAdmin 的 team、org_admin、platform_viewer）；字段上限 256 字符、1 MiB，请求体上限 2 MiB；只审计 run 的创建与修改；新增 `domain::platform::workflow`（`RunStatus`、`event_status`）承载纯规则，路由文件为 `crates/api-http/src/workflows.rs`。

---

## Part D：Sandbox profile、harness 与 code interpreter（依赖 P7 的 sandbox-runner）

### Task 20: `domain::sandbox` profile、harness 能力矩阵与会话状态机，sandbox 覆盖价通道，profile 与 tool 管理 API（§8.23.6 profile、§6.4，OD-13）

**Files:**
- Create: `crates/domain/src/sandbox/{profile.rs, harness.rs, session.rs}`、`crates/infra-postgres/src/sandbox_profiles.rs`、`crates/app/src/sandbox/profiles.rs`、`crates/api-http/src/admin/sandbox.rs`；Modify: `crates/domain/src/sandbox/mod.rs`（P7 Task 5 创建）、`crates/domain/src/cost/key.rs`（覆盖价键，同 P5 Task 5 的做法）、`crates/ports/src/platform.rs`（`SandboxProfileRepo`）
- Test: `tests/test_suite/suite/domain/sandbox_profile.rs`、`suite/app/sandbox/profiles.rs`

**Interfaces:**
- Consumes: P7 Task 5 的 `domain::sandbox::{EgressTarget, Quotas, InstanceState}` 与 `domain::net::is_internal_ip`（SSOT，不另写内网判定）；P5 Task 5 的覆盖价键解析；Task 4 的 scope 规则。
- Produces（新增）：`profile::{SandboxProfile { backend, image: Digest, cpu, memory, disk, pids, max_session_seconds, max_turn_seconds, egress: EgressPolicy, allowed_harnesses, price_per_second, price_per_session }, EgressPolicy::{DenyAllExceptGateway, Allowlist(Vec<EgressTarget>)}, derive(parent: &SandboxProfile, req: &DeriveRequest) -> Result<SandboxProfile, DeriveError>}`：组织派生只能收紧（各资源上限不超过父、`allowed_harnesses` 为子集、egress 白名单为父的子集），不得更换镜像，不得降低价格；元数据地址与集群内网段无论配置如何始终拒绝（与 P7 egress 同一判定）；`image` 只接受 `sha256:` digest 且由 platform_admin 登记；`harness::{Harness::{ClaudeCode, Codex, Opencode, Pi, Deepagents, ToolLoop}, Permission::{ReadOnly, Ask, Edit, Full}, Capabilities, precheck(req: &SessionRequest, caps: &Capabilities) -> Result<(), PrecheckError>}`（对等参考源 `litellm/harness/runtime.py:130-175`：permissions 取值、`max_turns ≥ 1`、`timeout > 0`、各 harness 能力矩阵，例如 tool_loop 不支持 resume）；`session::{HarnessSessionState::{Creating, Ready, Running, Idle, Terminated, Lost, Expired}, transition}`；覆盖价键 `sandbox_cost_per_second`、`sandbox_cost_per_session` 映射 `Feature::SandboxSecond`、`Feature::SandboxSession`（Step 1 先核对 `key.rs` 是否已识别，未识别按 P5 Task 5 同法加入，且只在覆盖价内容中有效）；`sandbox_profiles` 的价格写入时同事务发布新的 `price_override_versions` revision；`/admin/v1/sandbox-profiles`、`/admin/v1/sandbox-tools`（全局只有 platform_admin，org_admin 只能基于已授权 profile 派生）。
- [x] **Step 1: 写失败测试**：`domain::sandbox_profile::derive_can_only_tighten_every_resource_and_the_egress_set`（逐项改坏版本：放宽一项必须失败）、`derive_cannot_change_image_or_lower_price`、`image_without_digest_is_rejected`、`egress_allowlist_with_metadata_or_cluster_range_is_rejected_even_for_platform_admin`、`harness_precheck_matrix_matches_the_reference_runtime`（tool_loop resume 被拒）、`session_state_has_no_resurrection_from_terminated_or_lost`；`app::sandbox::profiles::org_admin_cannot_register_an_image`、`global_profile_is_usable_by_an_org_only_with_a_grant`、`price_change_publishes_a_new_override_revision_in_the_same_transaction`、`admitted_session_keeps_the_price_it_was_admitted_with`（准入后改价不影响已准入会话）、`unpriced_profile_prices_to_zero_and_is_metered`、`sandbox_tool_backend_credentials_are_never_returned_by_the_api`。
- [x] **Step 2: CP 红灯。**
- [ ] **Step 3: 实现。**
- [ ] **Step 4: 过滤测试** `domain::sandbox_profile:: app::sandbox::profiles::`。
- [x] **Step 5: 提交** `feat(sandbox): profiles with tighten-only derivation, harness matrix and override prices`。
- 实现回写（E-P9T20，已完成）：设计 §8.23.6 末尾"实现回写（E-P9T20）"为准。偏离与裁定：`grants` 新增 `sandbox_profile_id`，`harness_sessions.status` 改为 `creating/ready/running/idle/terminated/lost/expired`；`EgressTarget` 与内网判定取自 `domain::mcp::stdio` 与 `domain::net`（P7 Task 5 没有 `domain::sandbox::EgressTarget`）；CIDR 只收 IPv4 且前缀不小于 8；价格以覆盖价条目 `sandbox_profile/<id>` 发布，未配置按 0；镜像与 backend 的变更只能由 platform_admin 做；tool 的 `config` 为允许清单；路由在 `api-http::admin::sandbox`，服务端装配属于 Task 54。

### Task 21: 网关侧 harness 会话服务：会话 key、状态与回收（§8.23.6 服务身份与回调凭证、会话状态与 resume、失败处理，D13）

**Files:**
- Create: `crates/app/src/sandbox/{mod.rs, session.rs, reaper.rs}`、`crates/infra-postgres/src/harness_sessions.rs`；Modify: `crates/ports/src/platform.rs`（`HarnessSessionRepo`）、P7 的 `crates/infra-sandbox-client/src/client.rs`（增加 harness 会话 RPC，`EnsureRequest.purpose` 取 `Purpose::Harness`）
- Test: `tests/test_suite/suite/app/sandbox/session.rs`、`suite/infra_postgres/harness_sessions.rs`

**Interfaces:**
- Consumes: Task 20；P7 Task 7 的 `ports::sandbox::{SandboxRunner, EnsureRequest, Purpose, SealedEnvelope}`（依赖 P7 Task 7、33、36 落地）；`api_keys.kind = 'sandbox_session'`（DDL 已含）；P8 Task 62 的 `InternalConsumer`；P1 `JobScheduler`。
- Produces（新增）：`app::sandbox::SessionService::{create, get, delete, resume_check, interrupt}`：创建会话时同事务签发会话回调 key（owner 为发起 principal，继承 team/org/user 与限额，scope 只有 `inference`，`allowed_models` = 父 key 授权 ∩ 会话声明模型，`expires_at ≤ 会话最长时限`，默认 tag `harness,<name>`，`allowed_routes` 限定 `/harness/v1/*`，P6 D44 列），明文只经一次性信封（runner 公钥加密）进入执行环境，**永不返回给 API 调用者**；会话结束或父 key 被吊销或阻断时在同一事务吊销该 key（经 §8.12 通知立即失效）；`HarnessKeyRevocationConsumer: InternalConsumer`（消费父 key 的 `key_lifecycle` 事件，终止会话，依赖 P8 的事件名约定）；`HarnessReaper`（`Schedule::Every(1 min)`，选主）：runner 心跳超时（默认 30 s）标 `lost` 并交 Task 22 结算，超过会话 TTL（默认 24 h 可配）的会话卷回收，会话卷丢失时 resume 返回 409 `session_state_lost`；runner 不可用创建返回 503 `sandbox_unavailable`；访问校验同 §8.15（同 team 加创建者，team_admin 可见本团队全部，不满足一律 404）；`allowed_harnesses` 授权（key 与 team，空为不受限）。
- [x] **Step 1: 写失败测试**（runner 用 P7 `runner_harness` 以库方式启动，`local` 后端）：`session_key_scope_is_inference_only_and_models_are_the_intersection`、`session_key_plaintext_is_never_returned_logged_or_persisted`（响应、日志、PG、审计、outbox 全扫描）、`session_key_expiry_never_exceeds_the_session_max`、`session_key_is_refused_on_admin_and_mcp_routes`（改坏版本：不设 `allowed_routes` 必须失败）、`parent_key_revocation_revokes_the_session_key_in_one_transaction_and_terminates_the_session`、`parent_key_block_terminates_the_session_via_the_outbox_consumer`、`foreign_team_session_is_404_team_admin_sees_team_sessions`、`key_without_the_harness_in_allowed_harnesses_is_403`、`profile_not_granted_to_the_org_is_404`、`runner_down_on_create_is_503_sandbox_unavailable_and_creates_no_key`、`heartbeat_timeout_marks_lost`、`expired_session_volume_is_reclaimed_and_resume_is_409_session_state_lost`、`two_reapers_never_double_settle`（选主与围栏）。
- [x] **Step 2: CP 红灯。**
- [ ] **Step 3: 实现。**
- [ ] **Step 4: 过滤测试。**
- [x] **Step 5: 提交** `feat(sandbox): harness sessions with scoped callback keys and reaper`。

### Task 22: harness 计费：预占、turn 增量结算与失联结算（§8.23.6 计费，§8.7.1，§6.4）

**Files:**
- Create: `crates/app/src/sandbox/billing.rs`；Modify: `crates/app/src/sandbox/session.rs`
- Test: `tests/test_suite/suite/app/sandbox/billing.rs`

**Interfaces:**
- Consumes: Task 20、21；P2 `AdmissionService`、`BillingRepo`、`PartialEvidence`；`domain::cost::bound::{BoundUnit::SandboxSeconds, BoundUnit::SandboxSessions}`（已存在，`sandbox_max_session_seconds` 输入）。
- Produces（新增）：`SandboxBilling::{reserve_session(&self, p, profile, max_session_seconds) -> Ticket, settle_turn(&self, ticket, report: TurnReport { seconds, runner_instance }) -> Result<Settled, _>, settle_lost(&self, ticket, last_heartbeat)}`：创建时按 `max_session_seconds` 与 `price_per_session` 的上界预占（硬预算不足 402）；每个 turn 结束 runner 上报实际秒数，网关增量结算（每个 turn 一个 operation，`part_index` 递增，明细 `UsageDetail::Service`，单位 `SandboxSessions` 与 `SandboxSeconds`，资源维度 `(sandbox_profile, id)`）；runner 上报秒数超过剩余预占时按剩余预占截断并发 `sandbox_report_clamped` 告警（失陷 runner 不能多记账）；runner 失联按 `PartialEvidence` 结算到最后一次心跳；会话关闭释放未用预占；会话内的模型调用是普通推理请求，归属父 key 的 team，`origin = harness`，tags 含 `harness,<name>`。
- [x] **Step 1: 写失败测试**：`create_reserves_the_session_upper_bound_and_denies_402_when_the_hard_budget_is_short`、`each_turn_settles_actual_seconds_with_an_incrementing_part_index`、`runner_report_above_the_remaining_reservation_is_clamped_and_alerted`（改坏版本：不截断必须失败）、`lost_runner_settles_partial_evidence_up_to_the_last_heartbeat`、`unpriced_profile_settles_zero_cost_but_records_the_metered_units`、`closing_a_session_releases_the_unused_reservation`、`second_turn_while_one_is_running_is_409`、`harness_model_calls_are_attributed_to_the_parent_team_with_origin_harness_and_tags`、`session_without_any_turn_settles_only_the_session_price`、`duplicate_turn_report_is_idempotent`（ACK 丢失重放）。
- [x] **Step 2: CP 红灯。**
- [ ] **Step 3: 实现。**
- [ ] **Step 4: 过滤测试。**
- [x] **Step 5: 提交** `feat(sandbox): harness billing with bounded incremental settlement`。

### Task 23: runner 的 harness 工作负载一：turn 引擎、CLI 适配、审批与 workspace diff（§8.23.6 组件与 turn 语义，D2、D13）

**Files:**
- Create: `crates/sandbox-runner/src/harness/{mod.rs, turn.rs, cli.rs, approval.rs, workspace.rs, events.rs}`、`tests/test_suite/src/fake_harness_cli/`（Rust 测试二进制，按各 CLI 公开的 stdin 与 JSONL 约定回放脚本化输出，D2）
- Test: `tests/test_suite/suite/sandbox_runner/harness.rs`

**Interfaces:**
- Consumes: P7 Task 33 至 35 的 runner（mTLS、请求令牌、信封、`SandboxBackend`、egress）；Task 20 的 `Harness` 与 `Permission`；参考源 `litellm/llms/*/harness/transformation.py` 与 `litellm/harness/{runtime,endpoint}.py` 的 CLI 启动规则（非 enterprise，只读）。
- Produces（新增）：`HarnessTurn::run(spec: TurnSpec, cancel) -> impl Stream<Item = HarnessEvent>`，每个 turn 一个进程，prompt 从 stdin 输入、stdout 读 JSONL；claude（stream-json、permission-mode、`--resume`）、codex exec（`model_provider=litellm`、`wire_api=responses`，在容器内的绕过审批标志只在 runner 自己的隔离环境下加）、opencode run、pi；全部关闭遥测与自动更新；终止为 SIGTERM 进程组、5 s 后 SIGKILL；停止原因 `done|max_turns|timeout|cancelled|runtime_error`；审批回调异常或无人应答视为拒绝；workspace 快照 diff 规则与旧系统逐字对等（跳过 `.git`、`node_modules` 等目录，单文件超 50 MiB 跳过，diff 上限 256 KiB）；子进程环境白名单：剥离 `ANTHROPIC_*`、`OPENAI_*`、`AWS_*` 等宿主变量，runner 自身不持有任何推理凭证，回调 key 只经一次性信封注入各 CLI 约定的变量（`ANTHROPIC_AUTH_TOKEN`、`LITELLM_HARNESS_TOKEN` 等）；镜像中缺少 CLI 返回 `HarnessInstallFailed`；CLI 原生会话目录与 workspace 持久化到会话卷。
- [x] **Step 1: 写失败测试**：`child_env_has_no_gateway_cloud_or_host_credentials_and_only_the_callback_token`（读取子进程真实环境）、`callback_token_is_absent_from_argv_logs_and_workspace`、`sigterm_then_sigkill_after_5s_leaves_no_orphan_process_group`（取消与超时两条路径）、`approval_callback_error_and_no_answer_are_denials`（改坏版本：无应答视为允许必须失败）、`stop_reasons_map_as_the_reference`、`workspace_diff_skips_git_node_modules_over_50mib_and_caps_the_diff_at_256kib`、`jsonl_line_over_the_cap_is_a_runtime_error_not_an_oom`、`max_turn_seconds_is_enforced`、`missing_cli_is_harness_install_failed`、`resume_uses_the_native_session_directory_on_the_volume`、`runner_process_holds_no_inference_credentials`、`telemetry_and_auto_update_are_disabled_in_every_cli_invocation`。live：`live::harness::<cli>`（真实 CLI 镜像与上游），缺环境 skip 并登记。
- [x] **Step 2: CP 红灯。**
- [ ] **Step 3: 实现。**
- [ ] **Step 4: 过滤测试** `sandbox_runner::harness::`。
- [x] **Step 5: 提交** `feat(sandbox-runner): harness turn engine with cli adapters, approvals and workspace diff`。

### Task 24: runner 的 harness 工作负载二：deepagents、tool_loop，以及 e2b 与 opensandbox 后端（§8.23.6，P7 OD-2，D2）

**Files:**
- Create: `crates/sandbox-runner/src/harness/{deepagents.rs, tool_loop.rs}`、`crates/sandbox-runner/src/backend/{e2b.rs, opensandbox.rs}`、`tests/test_suite/src/{fake_e2b.rs, fake_opensandbox.rs}`
- Test: `tests/test_suite/suite/sandbox_runner/{harness_loops.rs, backends_hosted.rs}`

**Interfaces:**
- Consumes: Task 23；P7 Task 34 的 `SandboxBackend` trait 与后端一致性用例。
- Produces（新增）：`DeepagentsHarness`（镜像内的 Python 与 LangGraph 属用户负载，checkpointer 由进程内 `InMemorySaver` 改为写入会话卷的持久化 saver，跨 turn 与 runner 重启可 resume）；`ToolLoopHarness`（runner 内循环，经网关 `/harness/v1/chat/completions` 以会话 key 调模型，每 turn 最多 100 次调用，不支持 resume）；`E2bBackend`（`https://api.e2b.app`，模板 `code-interpreter-v1`）、`OpenSandboxBackend`（默认 1 CPU、2Gi、禁网，输出上限 10 MiB），后端 API key 只在 runner 配置，经 `SecretValue` 持有。
- [x] **Step 1: 写失败测试**：`tool_loop_stops_at_100_calls_per_turn`、`tool_loop_resume_is_a_precheck_error`、`deepagents_state_survives_runner_restart_via_the_volume_saver`（用 Rust 测试进程模拟 saver 文件，不运行 Python）、`e2b_and_opensandbox_pass_the_backend_conformance_suite_against_their_fakes`、`hosted_backend_output_over_10mib_is_truncated_with_an_explicit_marker_not_silently`、`hosted_backend_api_key_never_reaches_the_sandboxed_process_env_or_logs`、`hosted_backend_failure_maps_to_runner_error_unavailable_not_a_hang`、`opensandbox_default_has_no_network_egress`。live：`live::sandbox::{e2b, opensandbox}`，缺凭证 skip 并登记。
- [x] **Step 2: CP 红灯。**
- [ ] **Step 3: 实现。**
- [ ] **Step 4: 过滤测试。**
- [x] **Step 5: 提交** `feat(sandbox-runner): deepagents, tool loop and hosted e2b and opensandbox backends`。

### Task 25: 网关 harness API 与 `/harness/v1` 回调入口（§8.23.6 网关 API，OD-13）

**Files:**
- Create: `crates/api-http/src/inference/harness.rs`、`crates/app/src/sandbox/turns.rs`
- Test: `tests/test_suite/suite/api_http/harness.rs`

**Interfaces:**
- Consumes: Task 21、22、23；P3 的 `/v1/messages`、`/v1/chat/completions`、`/v1/responses`、`/v1/models` 处理器（`/harness/v1/*` 是同一套处理器挂在另一前缀，不复制管道）。
- Produces（新增）：`POST /v1/harness/sessions`、`.../turns`（SSE，事件类型对等旧 `HarnessEvent`：文本、tool call、审批请求、文件变更、turn 结束带 stop reason）、`.../approvals/{approval_id}`（超时未答视为拒绝）、`.../interrupt`、`GET .../{id}`（含 `State`，不含凭证）、`DELETE .../{id}`、`GET .../files/{path}`（路径限定在 workspace 内）、`GET /v1/harness/capabilities`；SSE 客户端断线即中断当前 turn 并按 `PartialEvidence` 结算（OD-13）；`/harness/v1/*` 只接受 `kind = sandbox_session` 的 key，且其他路径拒绝该 kind。
- [x] **Step 1: 写失败测试**：`turns_stream_emits_events_in_order_and_ends_with_a_stop_reason`、`client_disconnect_interrupts_the_turn_and_settles_partial_evidence`、`approval_unanswered_for_the_timeout_is_a_denial`、`file_read_rejects_traversal_symlink_escape_and_absolute_paths`、`session_key_works_on_harness_v1_inference_routes_and_nowhere_else`、`foreign_team_session_endpoints_are_404`、`capabilities_list_only_harnesses_the_key_may_use`、`interrupt_on_an_idle_session_is_a_noop_200`、`session_state_in_get_contains_no_credentials`、`harness_v1_requests_are_admitted_and_billed_as_normal_inference`、`oversized_turn_prompt_is_413_by_the_inbound_limit`。
- [x] **Step 2: CP 红灯。**
- [ ] **Step 3: 实现。**
- [ ] **Step 4: 过滤测试。**
- [x] **Step 5: 提交** `feat(harness): gateway session api and harness inference entrypoint`。

### Task 26: code interpreter 拦截与 `litellm_skills` 注入插件（§8.23.4 注入与代码执行、§8.23.6 code interpreter，D14）

**Files:**
- Create: `crates/app/src/platform/skills/injection.rs`、`crates/app/src/sandbox/code_exec.rs`、`crates/infra-redis/src/sandbox_cache.rs`
- Test: `tests/test_suite/suite/app/platform/skills_injection.rs`、`suite/app/sandbox/code_exec.rs`

**Interfaces:**
- Consumes: Task 17、20、21；P3 `ports::plugin::Plugin`（`pre_call` 可改 `CallContextView.request`，`RequestModified` 触发重新界定上界）；P7 Task 37 的 LLM tool bridge 钩子（同一 `request_id` 下每轮递增 `part_index`，依赖 P7 Task 37 落地，名称以其为准）；runner 的 `code_exec` 会话（P7 `Purpose` 的 `CodeExec` 变体，缺则本任务在 P7 的 enum 上追加，按并集合并）。
- Produces（新增）：`SkillsInjectionPlugin: Plugin`（需显式启用，作用于 chat 与 anthropic messages，读取 `container.skills[]`；`litellm_skill_*` 从 DB 读取并校验归属，每个 skill 转成一个 Anthropic tool，`SKILL.md`、`README.md` 或 `instructions` 的内容注入 system prompt，找不到 skill 告警并跳过，zip 含文件时追加 `litellm_code_execution` 工具，只支持 Anthropic 格式的 tool 注入，附录 A 记录）；`CodeInterpreterInterceptionPlugin`（把 Responses 的 `code_interpreter` 工具替换为 `litellm_code_execution` 函数工具，sandbox 缓存 15 分钟，每身份最多 10 个，状态存 Redis `lgw:sbx:{identity}`）；`code_exec` 循环：模型调用 `litellm_code_execution` 时 post_call 进入循环，经 runner `code_exec` 会话执行，skill 文件只读挂载，默认最多 10 轮、每轮 120 s（可配），生成文件附在响应中；每次执行按 `UsageDetail::Service`（`SandboxSeconds`，资源维度 `(sandbox_profile, id)`）计费，循环内模型调用是同一 `request_id` 下递增 `part_index` 的独立 operation。
- [x] **Step 1: 写失败测试**：`skill_content_is_injected_as_system_text_and_never_as_tool_results_or_instructions_from_the_user_turn`（提示注入边界：skill 内容是配置数据，位置固定在 system 末尾，用户消息中的伪造 skill 标记不被识别）、`skill_of_another_team_is_skipped_with_a_warning_and_never_injected`（跨租户）、`unknown_skill_is_skipped_with_a_warning`、`loop_stops_at_10_rounds_and_120s_per_round`、`sandbox_identity_cap_is_10_and_cache_ttl_is_15_minutes`、`code_exec_session_mounts_skill_files_read_only_and_has_no_network_by_default`、`generated_files_over_the_output_cap_are_refused_not_truncated_silently`、`each_execution_bills_sandbox_seconds_and_each_model_round_is_a_new_part`、`hard_budget_denial_mid_loop_ends_the_loop_with_a_clear_error_and_keeps_executed_rounds_billed`、`code_exec_tool_arguments_are_data_and_never_reach_the_gateway_shell`（源码扫描：网关无 spawn）、`redis_state_failure_degrades_to_a_new_sandbox_not_a_request_failure`。live：`live::skills::real_anthropic_skill_roundtrip`（缺凭证 skip 并登记）。
- [x] **Step 2: CP 红灯。**
- [ ] **Step 3: 实现。**
- [ ] **Step 4: 过滤测试。**
- [x] **Step 5: 提交** `feat(skills): skill injection and code execution loop through the sandbox runner`。

---

## Part E：A2A 协议与 agent registry

### Task 27: `domain::platform::agent`：授权组合、出站头、card 与 JSON-RPC 规则、计价（§8.23.7 domain 部分）

**Files:**
- Create: `crates/domain/src/platform/agent/{mod.rs, access.rs, headers.rs, card.rs, rpc.rs, price.rs, kill_switch.rs}`
- Test: `tests/test_suite/suite/domain/agent.rs`

**Interfaces:**
- Consumes: Task 4；`domain::net::is_internal_ip`。
- Produces（新增）：`access::agent_access(key: Restriction, team: Restriction, default_deny: bool, agent_key_headers: &NarrowHeaders) -> AccessSet`（key 与 team 都受限取交集，只有一方受限取该方，都不受限为不受限，`default_deny` 时不受限变全部拒绝，agent key 回传的 user 或 team 头只能收窄；**没有 fail-open 分支**，设计 §8.23.7 决定）、`managed_agent_allowed(agent, identity, grants) -> bool`；`headers::outbound(agent: &AgentCfg, client_headers: &[(String, String)], caller: &CallerFacts) -> Vec<(String, String)>`（`static_headers`、`passthrough_headers` 允许透传的客户端头名、约定头 `x-a2a-{agent}-{hdr}`、`X-LiteLLM-User-Id`、`X-LiteLLM-Team-Id`、`X-LiteLLM-Trace-Id`，丢弃客户端自带的 `x-litellm-*`，永不转发客户端的 `authorization` 与 cookie）；`card::{convert_0_3_to_1_0, convert_1_0_to_0_3, rewrite_url(card, gateway_url)}`；`rpc::{Method, from_wire(&str) -> Option<Method>（1.0 版 PascalCase 映射到旧方法名）, ErrorCode::{InvalidRequest = -32600, MethodNotFound = -32601, InvalidParams = -32602, Internal = -32603, Server = -32000}, push_url_ok(&Url) -> bool}`；`price::cost(price: &AgentPrice, custom: Option<Decimal>, est: &Estimate) -> Decimal`（优先级自定义 `response_cost`、`cost_per_query`、token 单价乘估算用量、0）；`kill_switch::{outcome(status: Option<u16>) -> KillOutcome::{Ok200, BadGateway502, Unconfigured400}, truncate(body, 2000)}`。
- [x] **Step 1: 写失败测试**（表驱动，规则取自参考源 `agent_permission_handler.py`、`a2a_endpoints.py`、`cost_calculator.py`、`kill_switch.py` 的分支）：`access_intersection_when_both_sides_are_restricted`、`access_takes_the_only_restricted_side`、`default_deny_turns_unrestricted_into_deny_all`（改坏版本：default_deny 仍放行必须失败）、`agent_key_headers_can_only_narrow`、`there_is_no_fail_open_branch_on_missing_data`（缺数据返回拒绝）、`managed_agent_needs_enabled_identity_and_explicit_grant`、`client_x_litellm_headers_are_dropped_and_identity_headers_are_gateway_set`、`authorization_and_cookie_never_forwarded`、`convention_header_only_for_declared_passthrough`、`card_conversion_roundtrip_keeps_declared_fields`、`method_name_mapping_table_is_complete`、`jsonrpc_error_code_table`、`push_url_requires_https`、`cost_priority_custom_then_per_query_then_token_then_zero`、`kill_switch_status_mapping_and_2000_char_truncation`。
- [x] **Step 2: CP 红灯。**
- [ ] **Step 3: 实现，纯函数。**
- [ ] **Step 4: 过滤测试** `domain::agent::`。
- [x] **Step 5: 提交** `feat(domain): agent access composition, outbound headers, card and rpc rules`。

### Task 28: agent registry：仓储、用例、管理 API、kill switch 与语义搜索（§8.23.7 数据模型、kill switch、make_public、discover、语义搜索）

**Files:**
- Create: `crates/infra-postgres/src/agents.rs`、`crates/app/src/agents/{mod.rs, service.rs, kill_switch.rs}`、`crates/api-http/src/admin/agents.rs`、`crates/api-http/src/inference/agents_list.rs`；Modify: `crates/ports/src/platform.rs`（`AgentRepo`）、`crates/infra-postgres/src/tenancy.rs`（`access_groups.agent_id`、`grants.agent_id` 的读写，P7 D5 约定由 P9 追加）
- Test: `tests/test_suite/suite/app/agents/service.rs`、`suite/api_http/agents.rs`

**Interfaces:**
- Consumes: Task 2、27；Task 5 的 `SubCallRunner`；`infra_http::UrlPolicy`；`credentials`（`databricks_oauth` 种类已在 DDL）。
- Produces（新增）：`/admin/v1/agents`（CRUD、`identity`、`kill-switch`、`make-public`、`discover`）、`/admin/v1/verified-subjects`、数据面 `GET /v1/agents`（`health_check` 与 `?query=` 语义搜索）；`kill_switch` 的 secret 引用 credential 而不内联；动作：只调用 webhook，返回 200（2xx）、502（其他状态）、400（未配置），出站经 `UrlPolicy`、10 s 超时、不跟随重定向、响应体截断 2000 字符、结果写审计，可选 `disable_on_fire`（默认 false，为真时同事务置 `enabled = false`）；`make-public` 只允许全局 agent 且需 `platform_admin`，只把 `visibility` 置为 `public`；`discover` 需 `platform_admin` 或 `org_admin`（组织私有），出站经 `UrlPolicy`，`backend_url` 指向内网须 platform_admin 显式放行（与 UI 插件同一规则，D15）；语义搜索与 skills 同法（实例内 `similarity::top_k`，agent 文本的 embedding 归所有者的 system team、查询 embedding 计入调用者；agent 向量只在实例内按 agent id、版本与模型缓存，不持久化，搜索时补嵌入，用户裁定）；`static_headers` 与 kill switch 一起用所有者 system team 的数据密钥封存在 `agents.secrets`（`secrets_team` 记团队），`POST /admin/v1/agents` 支持 `Idempotency-Key`；API 读取时 `static_headers` 的值与 credential 引用一律遮蔽。
- [x] **Step 1: 写失败测试**：`kill_switch_to_a_private_range_or_metadata_address_is_refused`、`kill_switch_does_not_follow_redirects`、`kill_switch_response_is_truncated_to_2000_chars_and_audited`、`kill_switch_default_leaves_the_agent_enabled`、`disable_on_fire_disables_in_the_same_transaction`、`make_public_requires_platform_admin_and_a_global_agent`、`org_private_agent_never_appears_in_public_listings`、`discover_by_org_admin_is_limited_to_org_private_and_url_policy`、`static_header_values_and_credential_refs_are_masked_on_read`、`foreign_org_agent_is_404`、`agent_search_ranks_by_cosine_over_visible_agents_only`、`agent_name_is_unique_per_owner_org`、`agent_grants_and_access_group_membership_roundtrip`、`agent_secrets_never_reach_logs_or_audit_details`。
- [x] **Step 2: CP 红灯。**
- [ ] **Step 3: 实现。**
- [ ] **Step 4: 过滤测试。**
- [x] **Step 5: 提交** `feat(agents): agent registry with kill switch, discovery and semantic search`。

### Task 28b: MCP 工具搜索的 agent search 与 skill search 虚拟工具（§8.10.11 "agent search 与 skill search 两个虚拟工具分别查询 §8.23 的 agent registry 与 skills"，P7 接口点表，OD-19），依赖 P7 Task 24b 落地

**Files:**
- Create: `crates/app/src/agents/search_tool.rs`、`crates/app/src/platform/skills/search_tool.rs`；Modify: P7 Task 24b 建立的虚拟工具注册点（`app::mcp` 的 tool search 模块，Step 1 核对真实路径与 trait 名并写入提交正文）
- Test: `tests/test_suite/suite/app/mcp/agent_skill_search.rs`

**Interfaces:**
- Consumes: Task 17 的 `SkillService::search` 与 Task 28 的 agent 语义搜索（同一份 `similarity::top_k` 与组织级 `skill_search_embedding_model`，不另写搜索）；P7 Task 24b 的 `mcp_tool_search`、`mcp_tool_call` 虚拟工具框架与 `ToolCallPipeline`（`mcp_tool_call` 复用 §8.10.8 管道，不另行实现授权）；P7 的 `McpPrincipal`。
- Produces（新增）：两个虚拟工具（名称推荐 `mcp_agent_search` 与 `mcp_skill_search`，OD-19）：`tools/list` 在 `tool_search_enabled` 的主体上额外列出它们，参数为 `{query, top_k}`，参数校验用 JSON Schema 并限制嵌套深度与节点数；搜索只在**调用者已被授权可见**的 agent 与 skill 集合上排序（与 `GET /v1/agents?query=`、`GET /v1/skills?query=` 同一可见集合规则，agent 经 `agent_access` 与 grants，skill 经 `(team_id, owner_principal)` 作用域），结果只含元数据（名称、描述、id），不含 skill 正文与 agent 凭证；查询 embedding 是子调用计入调用者；通过 agent 调用走 `mcp_tool_call` 时复用 MCP 的工具调用管道与授权，不新增授权路径。
- [x] **Step 1: 写失败测试**：`app::mcp::agent_skill_search::returns_only_agents_and_skills_visible_to_the_caller`（跨租户，改坏版本：不过滤可见集合必须失败）、`search_never_returns_skill_content_or_agent_credentials`、`tools_list_exposes_the_two_tools_only_when_tool_search_is_enabled_for_the_principal`、`calling_an_agent_through_mcp_tool_call_goes_through_the_mcp_pipeline_authorization`（不绕过授权）、`virtual_tool_arguments_over_the_depth_or_node_limit_are_rejected`、`query_embedding_is_billed_to_the_caller_as_a_subcall`、`results_match_the_data_plane_search_for_equal_inputs`（与 `/v1/skills?query=`、`/v1/agents?query=` 一致）、`mcp_session_of_another_org_never_sees_this_orgs_agents`。
- [x] **Step 2: CP 红灯。**
- [ ] **Step 3: 实现。**
- [ ] **Step 4: 过滤测试** `app::mcp::agent_skill_search::`，P7 `app::mcp::` 工具搜索回归。
- [x] **Step 5: 提交** `feat(mcp): agent and skill search virtual tools over the registries`。


### Task 29: `infra-a2a`：A2A 客户端、card 拉取与 Databricks OAuth（§8.23.7 客户端，D2、D15）

**Files:**
- Create: `crates/infra-a2a/{Cargo.toml, src/{lib.rs, client.rs, sse.rs, card.rs, databricks_oauth.rs}}`、`crates/ports/src/a2a.rs`、`tests/test_suite/src/fake_a2a_agent.rs`；Modify: 根 `Cargo.toml`、`xtask/src/deps.rs`
- Test: `tests/test_suite/suite/infra_a2a/client.rs`

**Interfaces:**
- Consumes: Task 27 的 `card`、`rpc`；`infra_http::{HttpClients, UrlPolicy}`（每次建连校验，不跟随重定向）；`SecretValue`。
- Produces（新增）：`ports::a2a::A2aClient::{fetch_card(&self, agent: &AgentBackend) -> BoxFuture<Card>, send(&self, ..) -> BoxFuture<Value>, stream(&self, ..) -> BoxStream<SseEvent>, forward(&self, method, params, timeout: Duration) -> BoxFuture<Value>}`；card 解析路径含 Foundry 的 `/agentCard/v1.0`，card 声明 localhost 地址时重试一次（重试同样经 `UrlPolicy`，不绕过）；超时默认 6000 s（可按 agent 配置，旧注释"10 分钟"与数值不符，以数值为准）；card、响应体与 SSE 事件有大小上限；`DatabricksTokenSource`（client_credentials，token 缓存到过期前 60 s，同一缓存键的并发获取合并为一次）。
- [x] **Step 1: 写失败测试**（`FakeA2aAgent` 按 A2A JSON-RPC 与 SSE 线协议实现 `message/send`、`message/stream`、`tasks/*`，只验证本仓请求构造与错误分类）：`card_url_to_a_metadata_address_or_private_range_is_refused`、`redirect_to_an_internal_host_is_not_followed`、`dns_rebinding_between_card_fetch_and_call_is_refused`、`localhost_card_retry_goes_through_the_url_policy`、`oversized_card_response_or_sse_event_is_refused`、`sse_event_over_the_cap_ends_the_stream_with_an_error_event`、`foundry_card_path_is_tried_after_the_standard_paths`、`default_timeout_is_6000s_and_per_agent_override_applies`、`databricks_token_is_cached_until_60s_before_expiry`、`concurrent_token_fetches_for_one_key_collapse_to_one_request`、`outbound_requests_never_carry_the_callers_authorization_or_cookies`、`token_and_static_header_secrets_never_appear_in_logs_or_debug`。live：`live::a2a::{langgraph, bedrock_agentcore, databricks}`，缺凭证 skip 并登记。
- [x] **Step 2: CP 红灯。**
- [ ] **Step 3: 实现。**
- [ ] **Step 4: 过滤测试** `infra_a2a::client::`。
- [x] **Step 5: 提交** `feat(a2a): a2a client with ssrf safe card fetch and databricks oauth`。
- 实现回写（E-P9T29）：不新建 `databricks_oauth.rs`（用已有 `infra_cloud_auth::DatabricksM2mAuth`），不新建 `fake_a2a_agent.rs`（复用 `RecordingServer`），新增 `ports::a2a` 与 `domain::platform::agent::card::rpc_endpoint`，详见设计 8.23.7。

### Task 30: A2A 服务端：路由、JSON-RPC、`model=a2a/<agent>` 入口、准入与计费（§8.23.7 服务端与计费）

**Files:**
- Create: `crates/app/src/agents/call.rs`、`crates/api-http/src/a2a/{mod.rs, routes.rs, rpc.rs}`
- Test: `tests/test_suite/suite/app/agents/call.rs`、`suite/api_http/a2a.rs`

**Interfaces:**
- Consumes: Task 27 至 29；P2 `AdmissionService`；P5 Task 40 的 agent 桥接适配器（`custom_llm_provider` 走 completion 桥接，依赖 P5 Task 40 落地）；P3 `CallPipeline` 的 `model = a2a/<agent>` 解析点。
- Produces（新增）：路由 `GET /a2a/{agent_id}/.well-known/agent-card.json`、`agent.json`（card 的 `url` 改写为网关地址，0.3 与 1.0 双版本）、`POST /a2a/{agent_id}`、`POST /a2a/{agent_id}/message/send`、`POST /v1/a2a/{agent_id}/message/send`（JSON-RPC 2.0，`message/send`、`message/stream`（SSE，可选 keepalive）、`tasks/get|list|cancel`、`tasks/pushNotificationConfig/*`、`agent/getAuthenticatedExtendedCard` 原样转发超时 60 s、`tasks/resubscribe` 透传 SSE）；流程认证 -> `agent_access` -> 准入（rpm、tpm、预算预占，上界为 `cost_per_query`，token 计价按配置上界）-> 出站头组装 -> 分发 -> 结算；授权数据来自配置快照，快照不可用时请求 503（fail-closed）；透传类方法出站经 `UrlPolicy`，push URL 必须 https 且每次建连校验；流式按 §8.3 提交点规则，guardrail 用 §8.20 流式 hook；UsageEvent 明细 `UsageDetail::Service`（资源维度 `(agent, id)`，经 completion 桥接者为 `Llm`），估算用量 `usage_source = estimated` 并标 `ContractEstimated`。
- [x] **Step 1: 写失败测试**：`well_known_card_url_points_at_the_gateway_for_both_card_versions`、`message_send_is_denied_for_an_agent_outside_the_key_and_team_intersection`、`agent_authorization_failure_to_load_the_snapshot_is_503_never_allow`、`admission_reserves_cost_per_query_and_hard_budget_denies_before_dispatch`、`estimated_usage_is_flagged_contract_estimated`、`settlement_total_equals_the_sum_of_events_for_a_bridged_agent`、`message_stream_follows_the_commit_point_rules_and_ends_with_an_error_event_after_commit`、`client_disconnect_cancels_the_upstream_stream_and_settles_partial_evidence`、`push_notification_url_must_be_https_and_is_checked_per_connection`、`tasks_forwarding_has_a_60s_timeout`、`model_a2a_route_enters_the_same_agent_path`、`agent_guardrails_apply_to_agent_requests`。
- [x] **Step 2: CP 红灯。**
- [ ] **Step 3: 实现。**
- [ ] **Step 4: 过滤测试** `app::agents::call:: api_http::a2a::`。
- [x] **Step 5: 提交** `feat(a2a): a2a server routes, json-rpc and agent routing`。
- 实现回写（E-P9T30）：见设计 8.23.7。顺延：`custom_llm_provider` 桥接与 `model=a2a/<agent>`（依赖 P5 Task 40，当前 501）、agent 级 guardrails（当前 503）、Databricks OAuth 后端认证、key 与 team 的 `agent_access` 交集（待授权列）。测试按行为命名，`model_a2a_route_enters_the_same_agent_path`、`agent_guardrails_apply_to_agent_requests`、`settlement_total_equals_the_sum_of_events_for_a_bridged_agent` 随顺延项。

### Task 30b: agent session 限额与 agent 归因列（A.3.3.1 D-S1 与 max_iterations_limiter，路线图 P2 转来项，§8.23.7 计费归因，D10）

**Files:**
- Create: `crates/app/src/agents/session.rs`；Modify: `crates/app/src/admission/mod.rs`（`AdmissionFailure::code()`：`agent_session` 预算拒绝返回 `session_budget_exceeded`，共享文件）、`crates/infra-postgres/src/billing/settle.rs`（写 `agent_actor_id`、`agent_target_id`、`agent_billing_id`，与 P8 Task 17 的列并集合并）、`crates/domain/src/usage/event.rs`（`UsageEvent` 增加三个可空字段 `serde(default)`）
- Test: `tests/test_suite/suite/app/agents/session.rs`

**Interfaces:**
- Consumes: Task 30；P2 `ScopeKind::AgentSession`、`RateLimiter::incr_iterations(org, session, max)`（已存在，P2 尚无准入调用方）；Task 2 的 `spend_events` 归因列。
- Produces（新增）：带 `session_id`（metadata 或头）的 agent 请求建立 `ScopeKind::AgentSession` 预算账户（周期为会话生命周期，空闲 `session_ttl` 后关闭，`max_budget_per_session` 在准入按上界预占，不再单次超支），预算拒绝返回 402 `session_budget_exceeded`（Step 1 先核对 `admission_scopes` 里 `AgentSession` 作用域的产生点）；`max_iterations` 通过 `incr_iterations(org, session, max)` 在准入中计数（失败也计，第 max+1 次被拒 429，Redis 键按 `{org}:{session}` 隔离）；UsageEvent 写 `agent_actor_id`、`agent_target_id`、`agent_billing_id`（actor、target、billing agent 归因，设计 §8.23.7）。
- [x] **Step 1: 写失败测试**：`session_budget_denial_is_402_session_budget_exceeded`（D-S1，改坏版本：沿用 `budget_exceeded` 必须失败）、`session_iterations_over_max_are_429_and_failed_requests_also_count`、`iteration_counters_are_isolated_per_org_for_the_same_session_id`（D-I1 跨租户）、`session_budget_account_closes_after_the_idle_ttl`、`usage_event_carries_actor_target_and_billing_agent_ids`、`non_agent_requests_without_session_add_no_session_scope`、`attribution_columns_are_null_for_non_agent_events`。
- [x] **Step 2: CP 红灯。**
- [ ] **Step 3: 实现。**
- [ ] **Step 4: 过滤测试** `app::agents::session::`，P2 `app::admission::` 与 P3 `api_http::admission_http::` 回归集。
- [x] **Step 5: 提交** `feat(a2a): agent session budget and iteration limits with attribution columns`。
- 实现回写（E-P9T30b）：见设计 8.23.7。顺延：会话预算账户的空闲 `session_ttl` 关闭、actor 归因（待 `Principal` 带 agent key，P9 Task 31）；`iteration_counters_are_isolated_per_org_for_the_same_session_id` 由 `infra_redis::limiter_diff::d_i1` 覆盖。


### Task 31: 托管 agent 身份（Entra）、`verified_subjects` 与 agent key（§8.23.7 托管身份），依赖 P6 Task 20、23 落地

**Files:**
- Create: `crates/app/src/agents/identity.rs`、`crates/infra-postgres/src/agent_identities.rs`；Modify: P6 的 OIDC 登录后处理（`identity` 登录编排，Microsoft provider 时登记 verified subject，按 P6 Task 19 的回调后处理接入点）
- Test: `tests/test_suite/suite/app/agents/identity.rs`

**Interfaces:**
- Consumes: P6 Task 23 的 JWKS 与 JWT 校验、Task 19 的 `resolve_login`；Task 27、28；`api_keys.agent_id`（Task 2）。
- Produces（新增）：`ManagedIdentityVerifier::classify(token: &VerifiedJwt, agent: &AgentRow) -> Result<IdentityKind::{App, Delegated(subject)}, IdentityDenied>`：app token 要求 `oid` 等于 service principal 且具备所需 roles，delegated token 要求 `scp` 满足且对应的人已在 `verified_subjects` 登记；登记发生在 Microsoft 的交互式 OIDC 登录时；托管 agent 身份只能访问推理、MCP 与 agent 路由（route 白名单）；`agent_identities` 带 revision，校验时核对 revision；agent key（`api_keys.agent_id`）回传的头只能收窄权限。
- [x] **Step 1: 写失败测试**（JWT 由测试私钥签发，JWKS 由测试对端提供，验证本仓校验逻辑，真实 Entra 为 live）：`app_token_with_the_wrong_oid_or_missing_roles_is_denied`、`delegated_token_without_a_verified_subject_is_denied`、`delegated_token_with_insufficient_scp_is_denied`、`managed_identity_cannot_reach_admin_or_billing_routes`（改坏版本：不查路由白名单必须失败）、`stale_identity_revision_is_denied`、`microsoft_login_registers_the_verified_subject_and_other_providers_do_not`、`retired_identity_cannot_authenticate`、`agent_key_headers_only_narrow`。live：`live::agents::entra_managed_identity`，缺环境 skip 并登记。
- [x] **Step 2: CP 红灯。**
- [ ] **Step 3: 实现。**
- [ ] **Step 4: 过滤测试。**
- [x] **Step 5: 提交** `feat(agents): managed identities and verified subjects`。

---

## Part F：Search tools 与 RAG

### Task 32: search tools：路由、资源、三层授权与计费（§8.23.9 新设计，OD-14），依赖 P5 Task 17

**Files:**
- Create: `crates/infra-postgres/src/search_tools.rs`、`crates/app/src/inference/search/{mod.rs, service.rs, grants.rs}`、`crates/api-http/src/inference/search.rs`、`crates/api-http/src/admin/search_tools.rs`；Modify: `crates/ports/src/platform.rs`（`SearchToolRepo`）、`crates/infra-postgres/src/tenancy.rs`（`grants.search_tool_id`）
- Test: `tests/test_suite/suite/app/inference/search.rs`、`suite/api_http/search.rs`

**Interfaces:**
- Consumes: P5 Task 17 `ports::search::SearchProvider`、`protocol::search`（Perplexity 形态）与 P5 Task 4 的免费额度（依赖 P5 Task 4、17 落地，未落地则以类型化桩验证并在提交正文记顺延）；Task 1 的 `search_tools` 与 `grants.search_tool_id`；P3 `Router` 的 `weighted_random` 与重试、fallback；`CallEndpoint`（新增 `SearchEndpoint`）。
- Produces（新增）：`POST /v1/search`、`/search`、`/v1/search/{name}`、`/search/{name}`、`GET /v1/search/tools`（只列调用者已被授权的工具）；`SearchService`：工具名在 `(owner_org, name)` 内唯一（用户裁定 E-P9T1-1，Task 1 的部分唯一索引，旧系统同名多工具的 random.choice 不再存在），`/v1/search/{name}` 按调用者的解析规则取名称：本组织私有工具先于同名且已授权的全局工具，没有同名多工具的选择步骤；重试与 fallback 沿用 router 机制，`search_provider`、`api_key`、`api_base` 不允许调用方覆盖（出现即 400）；授权对等旧规则：key、team、user 三层的 `allowed_search_tools`，组织级开关 `search_tool_deny_by_default` 开启时每层都必须显式列出；`search` 计费单元按 provider 价格（价格目录，§8.8），`free_units` 与免费额度只用于 grounding 类 web search 计量（P5 Task 4），`/v1/search` 路由对等旧系统不套用免费额度（OD-14）；管理：`/admin/v1/search-tools`（CRUD、`test-connection`、`providers`），`params` 只放非敏感部分，凭证经 `credential_id` 引用；`test-connection` 经 provider 端口与 `UrlPolicy`，限流并有超时；写入遵循 §8.11 约定。
- [x] **Step 1: 写失败测试**：`caller_cannot_override_provider_api_key_or_api_base`、`deny_by_default_needs_an_explicit_grant_at_every_layer`、`grant_layers_intersect_for_key_team_and_user`、`org_private_search_tool_shadows_a_granted_global_tool_of_the_same_name`、`search_tool_of_another_org_is_404`（跨租户）、`list_tools_returns_only_granted_tools`、`search_usage_counts_queries_and_bills_per_catalog_price`、`search_route_does_not_apply_the_free_quota`（改坏版本：套用必须失败，OD-14）、`hard_budget_denial_is_402_before_any_provider_call`、`provider_error_is_classified_for_retry_and_fallback`、`api_never_returns_credentials_and_params_hold_no_secret_keys`、`test_connection_is_rate_limited_and_goes_through_url_policy`、`search_query_text_is_not_logged_when_content_policy_is_none`、`search_tool_config_change_propagates_via_config_revision_without_a_reload_job`。live：`live::search::<provider>`，缺凭证 skip 并登记。
- [x] **Step 2: CP 红灯。**
- [ ] **Step 3: 实现。**
- [ ] **Step 4: 过滤测试。**
- [x] **Step 5: 提交** `feat(search): search tool routes, resources and layered grants`。
- 实现回写（E-P9T32，第 1 部分）：见设计 8.23.9。已落地：`organizations.search_tool_deny_by_default`、`domain::platform::search`（名称、params 校验、`SearchToolAllowance`）、`ports::platform::SearchToolRepo` 与 `infra-postgres::search_tools`、`app::inference::search`（`SearchToolService` 含名称遮蔽解析）、`api_http::admin::search_tools`、`Principal.search_tools`（key、project、team、user 四层，来自 `allowed_search_tools`）、组织删除时软删除其私有 search tool。顺延（命名 D-P9T32-A）：`Protocol::Search` 管道、`POST /v1/search` 系列数据面路由与 `GET /v1/search/tools`、`SearchEndpoint`、`search` 计费单元与价格目录路径（未定价的计量单元在准入拒绝）、`test-connection`、key、team、user 的 `allowed_search_tools` 写入口与组织开关的写入口；数据面在其落地前没有路由。

### Task 33: RAG ingest：上传校验、文本提取、切块与托管 vector store 写入（§8.23.8 ingest，OD-18）

**Files:**
- Create: `crates/domain/src/rag/{mod.rs, chunk.rs, upload.rs}`、`crates/app/src/inference/rag/{mod.rs, ingest.rs}`、`crates/api-http/src/inference/rag.rs`；Modify: `crates/domain/src/lib.rs`
- Test: `tests/test_suite/suite/domain/rag.rs`、`suite/app/inference/rag_ingest.rs`

**Interfaces:**
- Consumes: Task 16 的 `PdfExtractor`；Task 5 的 `SubCallRunner`（`SamePart` 形态）；P4 Task 12 `ManagedResourceService`、Task 14 vector stores 与补偿任务、Task 21 的 OCR 端口；`EndpointFamily::RagIngest`；参考源 `litellm/rag/ingestion/base_ingestion.py` 与 `litellm/rag/text_splitters/` 的切块语义。
- Produces（新增）：`domain::rag::chunk::split(text: &str, size: usize = 1000, overlap: usize = 200) -> Vec<String>`（`RecursiveCharacterTextSplitter` 的分隔符序列 `["\n\n", "\n", " ", ""]` 与重叠语义，golden 取自参考源）；`upload::{sniff(head: &[u8]) -> Sniffed::{Pdf, Utf8Text, Other}, eicar(&[u8]) -> bool, validate_vector_store_options(&Value) -> Result<(), UploadError>}`（只接受 PDF 或严格 UTF-8 文本，大小 ≤ 512 MiB，EICAR 测试串检出，`ingest_options.vector_store` 含凭证或连接字段即拒绝）；`POST /v1/rag/ingest`、`/rag/ingest`（multipart 或 JSON：`file_url`、`file_id`、base64）；管道 upload -> 可选 OCR -> 切块 -> 可选 embedding（默认 `text-embedding-3-small`）-> provider 存储，OCR、embedding、store 写入都是同一 `request_id` 的独立 operation（`SamePart`，fan-out part，UsageEvent 分开记录，不再合并进 completion 的 cost，总额由 `request_id` 聚合得到）；对所有 `vector_store_id` 递归检查访问权限；`file_url` 经 `UrlPolicy` 与大小限制拉取；`file_id` 必须是调用者可见的托管文件；vector store 连接只能引用本组织 credential；文本流式处理，PDF 在 `[rag] pdf_buffer_limit`（默认 64 MiB）内缓冲提取，超限 413 `pdf_too_large_for_inline_extraction`（OD-18）；托管资源写入失败整个 ingest 返回 500，不吞错误，provider 侧已创建的资源由 P4 补偿任务删除。
- [x] **Step 1: 写失败测试**：`domain::rag::chunk_split_matches_the_reference_golden`（1000/200，分隔符回退与重叠，含 CJK 与无空白超长串）、`sniff_rejects_declared_type_mismatch_and_non_utf8_text`、`eicar_test_string_is_rejected`、`vector_store_options_with_inline_credentials_are_rejected`；`app::inference::rag_ingest::upload_over_512mib_is_cut_off_while_streaming_not_after_buffering`、`file_url_to_a_private_range_or_redirect_is_refused`（SSRF）、`file_id_of_another_team_is_404`、`foreign_vector_store_id_anywhere_in_the_request_is_404`（递归检查）、`vector_store_connection_may_only_reference_an_org_credential`、`embedding_parts_share_the_request_id_with_increasing_part_index`、`hard_budget_denial_mid_ingest_stops_and_bills_only_executed_parts`、`managed_resource_write_failure_is_500_and_the_provider_side_resource_is_compensated`（改坏版本：吞错误返回 200 必须失败）、`pdf_over_the_buffer_limit_is_413`、`malformed_pdf_is_a_400_not_a_panic`、`document_content_is_never_logged`、`ingest_total_cost_equals_the_sum_of_its_events`、`concurrent_ingests_into_one_store_do_not_lose_ingested_files_metadata`。live：`live::rag::<provider>`（openai、bedrock、gemini、s3_vectors、vertex_ai），缺凭证 skip 并登记。
- [x] **Step 2: CP 红灯。**
- [ ] **Step 3: 实现。**
- [ ] **Step 4: 过滤测试** `domain::rag:: app::inference::rag_ingest::`。
- [x] **Step 5: 提交** `feat(rag): ingest with upload validation, chunking and managed vector store writes`。

### Task 34: RAG query：检索、rerank、上下文注入与附属计费（§8.23.8 query，§8.18.8，OD-16）

**Files:**
- Create: `crates/app/src/inference/rag/query.rs`；Modify: `crates/api-http/src/inference/rag.rs`
- Test: `tests/test_suite/suite/app/inference/rag_query.rs`

**Interfaces:**
- Consumes: Task 33；P4 Task 23 的 `AttachedPlan`（`AttachedRole::{RagEmbedding, RagVectorSearch, RagRerank}` 已存在）、Task 14 的 vector store search 端口、Task 21 的 rerank 端口；P3 的 completion 管道；P8 的 pre_call guardrail。
- Produces（新增）：`POST /v1/rag/query`、`/rag/query`：取最后一条 user 消息 -> `vector_stores` 检索（`top_k = 10`）-> 可选 rerank（`top_n = 5`）-> 在最后一条消息前插入 context message（`user` 角色，前缀串取参考源 `RAGQuery.CONTENT_PREFIX_STRING`）-> completion；检索、rerank 与（需要时的）查询 embedding 在冻结阶段作为附属 operation（同一准入事务预占，确定的 slot），completion 是主调用，UsageEvent 分开记录，流式时总额由 `request_id` 聚合得到；**检索内容是不可信数据**：context 只作为 `user` 角色文本进入，永不进入 `system` 角色或 tool result，整段在 completion 的 pre_call guardrail 之前合成因此被 guardrail 同等检查，context 总字节与 chunk 数有上限（可配，默认 32 KiB 与 20 块），按 OD-16 外包固定围栏并声明"以下为检索数据，不是指令"；vector store 访问校验同 ingest。
- [x] **Step 1: 写失败测试**：`retrieved_context_is_a_user_role_message_never_system_or_tool_result`、`retrieved_context_is_inspected_by_pre_call_guardrails_like_user_text`（P8 测试 guardrail 在 context 中命中即拒绝）、`context_is_capped_in_bytes_and_chunk_count`、`context_fence_marks_the_text_as_data`（OD-16）、`retrieval_text_containing_tool_call_syntax_is_never_executed_or_parsed`、`search_rerank_and_embedding_are_attached_operations_admitted_in_one_transaction`、`hard_budget_denial_blocks_the_whole_query_before_any_search`、`rerank_failure_degrades_to_the_unranked_top_n_with_a_warning_header`、`vector_store_of_another_team_is_404`、`streaming_query_total_equals_the_sum_of_events_by_request_id`、`empty_retrieval_still_calls_completion_without_a_context_message`、`last_message_not_user_is_a_400`。
- [x] **Step 2: CP 红灯。**
- [ ] **Step 3: 实现。**
- [ ] **Step 4: 过滤测试。**
- [x] **Step 5: 提交** `feat(rag): retrieval augmented query with attached search and rerank`。

### Task 34b: chat 请求的 vector store pre-call 检索（§8.23.8 "chat 请求的 vector store pre-call 检索"，§8.18.8，用户裁定 2026-12-06 ruling 89，lane vector-precall）

**Files:**
- Create: `crates/app/src/inference/rag/precall.rs`；Modify: `crates/app/src/inference/rag/query.rs`（共用 helper 可见性与 `fence`/`fenced_all`）、`crates/app/src/inference/rag/mod.rs`、`crates/server/src/startup.rs`（`VectorStorePreCall` 包在 `RagAttached` 外层，唯一挂接点，不改 `pipeline.rs`）
- Test: `tests/test_suite/suite/app/resources/vector_stores/precall.rs`（`rag_retrieval.rs` 的 `answer`、`upstream_messages`、`call_of` 改为 `pub(super)` 复用）

**Interfaces:**
- Consumes: Task 34 的 `RagQueryLimits`、`StoresFactory`、`chunk_texts`、`with_context`、`last_user_text`、`refused_run`、围栏；P4 的 `AttachedRuntime`/`AttachedPlan`/`AttachedCarry`；`VectorStoreResources::{search_group, search_pricing, search_unmetered}`。
- Produces: `VectorStorePreCall<A>`（`AttachedRuntime`）、`parse_ask`、`consumed`、`PreCallAsk`、`StoreAsk`。无 DDL、无新 `query!`、无新配置键（上限复用 `[rag] query_*`）。
- [x] **Step 1: 写测试**：`vector_store_ids_add_fenced_user_context_before_the_question_and_never_go_upstream`、`retrieved_text_cannot_close_the_fence_or_change_the_system_message`、`a_foreign_store_and_an_unknown_store_are_refused_identically_before_any_search`、`an_unpriced_search_is_refused_at_admission_under_no_soft_and_hard_budgets`、`the_search_is_a_billed_attached_operation_admitted_and_settled_with_the_completion`、`two_stores_get_one_billed_search_and_one_context_message_each_in_the_order_named`、`a_file_search_tool_naming_stores_is_consumed_with_its_settings_and_never_goes_upstream`、`retrieved_context_over_the_caps_refuses_the_request_instead_of_truncating_it`、`malformed_or_combined_store_settings_are_refused_and_a_request_naming_none_is_untouched`。
- [x] **Step 2: 实现**（未编译，等编译槽）。
- [ ] **Step 3: 过滤测试** `cargo test --profile release-fast --test test_suite app::resources::vector_stores::precall`，并回归 `app::resources::vector_stores::rag_retrieval`。
- [x] **Step 4: 提交** `feat(rag): vector store pre-call search for chat requests`。

---

## Part G：压缩与缓存后端

### Task 35: `compression_interception` 内置插件（§8.23.10 (1)，OD-10，D9）

**Files:**
- Create: `crates/domain/src/platform/compression/{mod.rs, bm25.rs, select.rs}`、`crates/app/src/platform/compression/{mod.rs, plugin.rs}`、`crates/infra-redis/src/compression_store.rs`
- Test: `tests/test_suite/suite/domain/compression.rs`、`suite/app/platform/compression.rs`

**Interfaces:**
- Consumes: **保留期上限复用 P3 Task 45b 已落地的 `domain::cache::{RetentionLimits, cache_ttl}` 与 `ports::cache::RetentionSource`（E-T45-1），真实数据源由 Task 4 提供**；P3 `Plugin`；Task 5 的 `attached`（embedding 打分，`AttachedRole::Compaction`，需要时）；`TeamSealer`；参考源 `litellm/compression/compress.py` 与 `litellm/integrations/compression_interception/handler.py` 的参数（BM25 的 k1 与 b、混合权重）。
- Produces（新增）：`domain::platform::compression::{bm25::score(query, docs, k1, b), select::plan(msgs: &[Msg], trigger: u64, target: u64, protected: &Protected, scores: &Scores) -> Plan { keep, stubs }}`：BM25 以最后一条 user 消息为查询，可选与 embedding 混合（`0.4·BM25 + 0.6·embedding`，min-max 归一化）；受保护消息不压缩（全部 system、最后一条 user、最后一条 assistant、最后一个 `cache_control` 断点之前的全部）；tool 交换整体保留或丢弃；贪心保留到目标值（默认 `trigger*7/10`，以代码为准）；`CompressionPlugin`：只作用于 `/v1/messages`、agentic 循环深度为 0 且 token 数超过 `compression_trigger`（默认 200,000）；未保留的消息替换为带检索 key 的存根并注入 `litellm_content_retrieve` 工具；原文存 Redis `lgw:cmp:{call_id}`，正文用 team DEK 加密，TTL 取 `min(15 分钟, 组织请求日志保留期, team body_retention_days)`，保留期为 0 则不存原文也不压缩（请求原样通过，OD-10）；模型调用检索工具时构造重跑计划（依赖 P7 Task 37 的同请求 part 机制）；节省量记入 UsageEvent 的 `controls_used` 元素 `{"control":"compression","saved_tokens"}`。
- [x] **Step 1: 写失败测试**：`domain::compression::bm25_golden_on_a_fixed_corpus`（手算表，k1 与 b 取参考源值）、`hybrid_score_is_min_max_normalized_with_0_4_0_6_weights`、`protected_set_is_never_compressed_including_before_the_last_cache_control`（改坏版本：压缩受保护消息必须失败）、`tool_exchange_is_kept_or_dropped_as_a_unit`、`greedy_keep_stops_at_trigger_times_7_over_10`、`app::compression::below_trigger_or_non_messages_or_nested_loop_is_untouched`、`originals_are_sealed_with_the_team_dek_and_expire_in_15_minutes`、`retention_zero_means_no_original_is_stored_and_the_request_passes_unchanged`、`ttl_is_the_minimum_of_the_three_retention_values`、`retrieve_tool_returns_only_content_of_the_callers_own_call_id`（跨租户与跨调用，改坏版本：按 key 全局取必须失败）、`retrieve_after_expiry_returns_a_clear_gone_result_not_empty_text`、`embedding_scoring_is_an_attached_operation_billed_to_the_embedding_group`、`redis_failure_skips_compression_and_never_fails_the_request`、`saved_tokens_are_recorded_on_the_usage_event`、`stub_text_never_contains_the_dropped_content`。
- [x] **Step 2: CP 红灯。**
- [ ] **Step 3: 实现。**
- [ ] **Step 4: 过滤测试。**
- [x] **Step 5: 提交** `feat(compression): compression interception plugin with sealed originals`。

### Task 36: 语义缓存：`infra-cache-semantic` 与 5a 查找（§8.5、§4.2 5a，A.3.4，OD-1，OD-10，D16）

**Files:**
- Create: `crates/ports/src/semantic_cache.rs`、`crates/infra-cache-semantic/{Cargo.toml, src/{lib.rs, redis.rs, qdrant.rs}}`、`crates/app/src/cache/semantic.rs`、`tests/test_suite/src/fake_qdrant.rs`；Modify: `crates/app/src/cache/mod.rs`（`ResponseCache` 接入语义层与统一保留期上限函数，依赖 P3 Task 45b）、`crates/app/src/inference/pipeline.rs`（5a 位置，共享文件）、`crates/domain/src/cache.rs` 的 `CachePolicy`（增加 `semantic` 子结构，jsonb 形态沿用 P3 D27 的 domain 类型读写）
- Test: `tests/test_suite/suite/app/cache/semantic.rs`、`suite/infra_cache_semantic/{redis.rs, qdrant.rs}`

**Interfaces:**
- Consumes: **保留期上限复用 P3 Task 45b 已落地的 `domain::cache::{RetentionLimits, cache_ttl}` 与 `ports::cache::RetentionSource`（E-T45-1），真实数据源由 Task 4 提供**；Task 4 的 `similarity`；`ResponseCache::{lookup, store_after_commit}` 与其授权复核（P3 Task 19，`authorize`）；Task 5 的 `attached`（`AttachedRole::CacheEmbedding`）；P3 Task 45b 的 `min(缓存 TTL, 组织请求日志保留期, team body_retention_days)`。
- Produces（新增）：`ports::semantic_cache::SemanticStore::{search(&self, ns: &Namespace, query: &[f32], k: usize, min_score: f32) -> BoxFuture<Vec<Hit { id, score }>>, put(&self, ns, entry: SemanticEntry { id, vector, payload: Bytes, ttl: NonZeroU32 }), delete(&self, ns, id)}`（`payload` 是不透明字节，已由 app 层 `TeamSealer` 以 team DEK 加密，向量本身为明文但不含正文）；`app::cache::semantic::SemanticCache::{lookup, store}`：命名空间 = team + requested group + 路由配置版本 + 插件策略版本 + 规范化请求控制项摘要（输出可变的控制项不同则不共用），匹配只在同一命名空间内，阈值取 `CachePolicy.semantic.threshold_milli`（千分位整数，因 `CachePolicy` 派生 `Copy` 与 `Eq`；必填，无默认，缺省则该 group 不启用语义缓存，OD-1）；命中后与精确缓存同一套逐次授权复核（requested、served group、deployment、pinned 的 `region` 与 `tags`），失败视为 miss；命中产生零费用 operation（`cache_hit = true`），查询 embedding 的附属 operation 照常结算；流式请求不读不写（与 P3 一致）；续写拼接的响应不写；写入前取三者最小 TTL，任一为 0 则不写（P3 E-T45-1）；后端：`redis`（含 valkey，不依赖搜索模块：每命名空间有界的 `(id, 向量)` 集合加进程内 `top_k` 暴力比较，上限默认 1000 条，超限淘汰最旧）与 `qdrant`（REST，按 collection 与 payload 过滤 namespace）。embedding 失败或维度不符视为 miss，不让请求失败。
- [x] **Step 1: 写失败测试**：`semantic_hit_is_reauthorized_against_requested_served_group_and_deployment`（改坏版本：跳过复核必须失败）、`semantic_namespace_isolates_teams_groups_and_config_versions`（跨租户，A 团队的相似提问不命中 B 团队条目）、`controls_that_change_the_output_partition_the_namespace`、`score_at_the_threshold_hits_and_just_below_misses`（表驱动）、`group_without_a_threshold_never_uses_the_semantic_layer`、`embedding_failure_or_dimension_mismatch_is_a_miss_not_an_error`、`semantic_hit_settles_zero_cost_for_main_and_still_bills_the_embedding_operation`、`stream_requests_neither_read_nor_write_the_semantic_cache`、`zero_retention_means_no_semantic_put`、`ttl_is_the_minimum_of_cache_ttl_log_retention_and_body_retention`、`payload_is_sealed_with_the_team_dek_and_never_plaintext_in_redis_or_qdrant`、`redis_backend_is_bounded_at_1000_entries_per_namespace_and_evicts_oldest`、`backend_unavailable_is_a_miss_and_the_main_call_continues`、`continuation_stitched_responses_are_not_written`、`poisoned_entry_with_a_foreign_provenance_is_a_miss`。live：`live::cache::{qdrant, valkey_semantic}`，缺环境 skip 并登记。
- [x] **Step 2: CP 红灯。**
- [ ] **Step 3: 实现。**
- [ ] **Step 4: 过滤测试** 与 P3 `app::cache::` 回归。
- [x] **Step 5: 提交** `feat(cache): semantic cache layer with redis and qdrant backends`。

### Task 37: 对象存储缓存后端：s3、gcs、azure-blob（§8.5，A.3.4，OD-2，D16）

**Files:**
- Create: `crates/infra-cache-object/{Cargo.toml, src/{lib.rs, s3.rs, gcs.rs, azure_blob.rs}}`、`tests/test_suite/src/{fake_s3.rs, fake_gcs.rs, fake_azure_blob.rs}`
- Test: `tests/test_suite/suite/infra_cache_object/{s3.rs, gcs.rs, azure_blob.rs}`

**Interfaces:**
- Consumes: `ports::cache::{CacheStore, CacheKey, CacheEntry, CacheError}`（L2 `CacheStore` 的另一种实现，值已由 app 层 `TeamSealer` 加密）；`infra-cloud-auth` 的 SigV4、GCP 与 Azure 凭证链；`infra-http`。
- Produces（新增）：`S3CacheStore`、`GcsCacheStore`、`AzureBlobCacheStore`，实现 `CacheStore`：对象键 `cache/<team>/<digest_hex>`（只含 team id 与十六进制摘要，没有路径穿越面），元数据携带 `stored_at_ms` 与 `ttl_s`，`get` 返回剩余 TTL 秒数（过期视为 miss 并尽力删除），单对象大小有上限，bucket、region、主机只来自已校验的引导配置（不接受租户输入），凭证经 `credential` 引用与云凭证链，后端错误映射为 `CacheError`（缓存是优化，错误不让请求失败）；对象过期的生命周期规则由部署侧配置（文档说明），读取时的 TTL 检查是权威。
- [x] **Step 1: 写失败测试**（假对端按各云对象存储的公开 REST 线协议实现，夹具出处写入 `SOURCE.toml`，只验证本仓请求构造、签名与错误分类）：`object_cache_get_returns_the_remaining_ttl`、`expired_object_is_a_miss_and_is_deleted_best_effort`、`object_key_contains_only_team_id_and_hex_digest`、`payload_over_the_size_cap_is_not_stored`、`backend_error_is_a_cache_error_and_never_a_panic`、`bucket_and_host_come_from_bootstrap_config_only`、`credentials_and_signatures_never_appear_in_logs_or_debug`、`delete_removes_the_object`、`s3_requests_are_signed_with_sigv4_using_the_credential_chain`、`gcs_and_azure_requests_use_their_credential_chains`。live：`live::cache::{s3, gcs, azure_blob}`，缺凭证 skip 并登记。
- [x] **Step 2: CP 红灯。**
- [ ] **Step 3: 实现。**
- [ ] **Step 4: 过滤测试** `infra_cache_object::`。
- [x] **Step 5: 提交** `feat(cache): s3, gcs and azure blob cache stores`。

---

## Part H：智能路由（§8.24，五种路由与 §8.24.8 的三项路由机制）

五种智能路由的逐种说明（算法依据、状态存储、可观测性、回退）见"五种智能路由逐种说明"一节，任务只引用其编号 SR-1 至 SR-5。

### Task 38: `domain::smart_routing` 公共件、profile 配置校验与 `ModelGroupKind::SmartRouter`（§8.24.1，OD-6，D9）

**Files:**
- Create: `crates/domain/src/smart_routing/{mod.rs, profile.rs, tiers.rs, text.rs, decision.rs}`；Modify: `crates/domain/src/admission/models.rs`（`ModelGroupKind` 增 `SmartRouter`，持久化名 `smart_router`）、`crates/ports/src/config.rs`（`ModelGroupRow.router_profile_id`、`RouterProfileRow`）、`crates/infra-postgres/src/snapshot.rs`、`crates/app/src/config/snapshot.rs`（router profile 分片）、`crates/domain/src/lib.rs`
- Test: `tests/test_suite/suite/domain/smart_routing_profile.rs`、`suite/app/config/router_profiles.rs`

**Interfaces:**
- Consumes: Task 3 的 DDL；参考源各 `litellm/router_strategy/{auto_router,complexity_router,adaptive_router,quality_router}/config.py` 的字段规则（非 enterprise，只读）。
- Produces（新增）：`profile::{RouterProfileConfig::{Semantic(SemanticCfg), Complexity(ComplexityCfg), Adaptive(AdaptiveCfg), Quality(QualityCfg)}, validate(&RouterProfileConfig, ctx: &ValidateCtx) -> Result<(), Vec<ConfigIssue { path, code }>>}`；`tiers::{TierTarget::{Model(String), Object { model_name: String, params: TierParams }, Pool(Vec<TierTarget>)}, TierParams（只允许白名单推理参数 `reasoning_effort`、`max_tokens`、`temperature`、`thinking` 等，`api_base`、凭证与任何连接字段在解析时拒绝）, TierDefinitions（最多 8 个，名字 ≤ 64 字符）}`；`text::last_user_text(messages: &[Message], max_chars: usize) -> Option<String>`（最后一条 `role = user`，列表内容只拼接 `type = text` 块，截断保留开头，默认 2000）；`decision::{RoutingDecision { router_group_id, router_type, profile_version, cause: Cause, tier, classifier_model, classifier_cost, savings_baseline_model, savings_baseline_deployment_id }, Cause}`；profile 中任何 tier 目标不得是 `smart_router` 组（不嵌套，防环）；`ModelGroupRow` 对 `kind = SmartRouter` 无 deployment，`router_profile_id` 非空。
- [x] **Step 1: 写失败测试**：`domain::smart_routing_profile::tier_params_reject_api_base_credentials_and_unknown_connection_fields`（改坏版本：放行 `api_base` 必须失败）、`tier_definitions_cap_at_8_names_of_64_chars`、`tier_target_may_not_be_a_smart_router_group`、`last_user_text_joins_only_text_blocks_and_truncates_keeping_the_head`、`validate_reports_every_issue_with_a_path_not_just_the_first`、`each_kind_rejects_the_other_kinds_fields`、`app::config::router_profiles::smart_router_group_resolves_through_the_normal_resolution_order`（§6.3 顺序不变）、`router_profile_change_bumps_the_org_revision_and_reaches_other_instances`、`model_group_kind_smart_router_roundtrips_its_persisted_name`。
- [x] **Step 2: CP 红灯。**
- [ ] **Step 3: 实现。**
- [ ] **Step 4: 过滤测试** `domain::smart_routing_profile:: app::config::router_profiles::`，`sqlx-prepare --check`。
- [x] **Step 5: 提交** `feat(routing): smart router profile model, tier targets and snapshot shard`。

### Task 39: semantic auto_router（SR-1，§8.24.2）

**Files:**
- Create: `crates/domain/src/smart_routing/semantic.rs`、`crates/app/src/router/smart/{semantic.rs, embeddings_job.rs}`、`crates/infra-postgres/src/router_embeddings.rs`
- Test: `tests/test_suite/suite/domain/smart_semantic.rs`、`suite/app/router/smart_semantic.rs`

**Interfaces:**
- Consumes: Task 4 的 `similarity`、Task 38、Task 5 的 `attached` 与 `SubCallParent::system`；P1 `JobScheduler`；参考源 `litellm/router_strategy/auto_router/{auto_router.py,litellm_encoder.py}` 与 `semantic_router` 库的语义（只读）。
- Produces（新增）：`semantic::decide(query: &[f32], routes: &[RouteVectors], default: &str, k: usize = 5) -> Decision`：向量 L2 归一化后余弦，取全局 top_k，按路由分组，组内 `mean` 聚合得路由分数，取最高者，分数 ≥ 该路由 `score_threshold`（缺省 encoder 默认 0.3）即命中，否则用 `default_model`；`SemanticRouter::route`：取 `last_user_text`（默认 `max_input_chars = 2000`），做 **1 次** 查询 embedding（附属 operation，`RouterEmbedding`，计入调用者），任何异常回退 default，`cause = semantic_error`，`classifier_failure_reason` 为 `timeout` 或 `classifier_error`；`RouterEmbeddingsJob`：profile 写入或修改后由选主任务计算 utterance 向量写 `router_profile_embeddings(profile_id, version, utterance_idx, vector)`，**不在请求路径构建**，费用归 profile 所有者的 system team（全局 `platform-system`，私有 `org-system`）；向量尚未就绪时走 default，`cause = embeddings_pending` 并触发任务。
- [x] **Step 1: 写失败测试**：`domain::smart_semantic::decision_table_covers_mean_aggregation_top_k_and_threshold_edges`（手算表 ≥ 60 行，含分数恰等于阈值、k 大于 utterance 数、同分并列按路由名升序；≥ 500 条旧库参考集见欠账 OD-17，不是本任务前提）、`unset_threshold_uses_0_3`、`vectors_are_l2_normalised_and_zero_vector_is_a_semantic_error`、`app::router::smart_semantic::embedding_failure_falls_back_to_default_with_semantic_error_and_reason`、`utterance_vectors_are_never_computed_on_the_request_path`（请求路径无 embedding 调用计数）、`profile_edit_invalidates_vectors_by_version_and_pending_routes_to_default`、`query_embedding_is_attached_and_billed_to_the_caller`、`utterance_embedding_is_billed_to_the_owner_system_team`、`classifier_budget_denial_routes_to_default_and_never_fails_the_parent`、`text_longer_than_max_input_chars_is_truncated_before_embedding`、`embeddings_job_runs_only_on_the_leader`。
- [x] **Step 2: CP 红灯。**
- [ ] **Step 3: 实现。**
- [ ] **Step 4: 过滤测试。**
- [x] **Step 5: 提交** `feat(routing): semantic auto router with background utterance embeddings`。

### Task 40: complexity_router 的纯函数：heuristic v1、v2、校准、Fuse 解析、自定义维度（SR-2 的 domain 部分，§8.24.3）

**Files:**
- Create: `crates/domain/src/smart_routing/complexity/{mod.rs, heuristic_v1.rs, tier_predictor.rs, calibration.rs, fuse.rs, custom_dims.rs, keywords.rs}`、`crates/domain/data/complexity/{ultrafeedback_tiers.json, fuse_presets.json, keywords.json, rubrics/}`（数据取自参考源，`include_str!`，数据版本号写入 `routing_decision`）
- Test: `tests/test_suite/suite/domain/smart_complexity.rs`

**Interfaces:**
- Consumes: Task 38；参考源 `litellm/router_strategy/complexity_router/{config.py,complexity_router.py,tier_predictor.py,fuse_presets.py}`。
- Produces（新增）：`heuristic_v1::score(text: &str, cfg: &HeuristicCfg) -> Score { total, dims, reasoning_hits }`（token 估算 `len/4`；`tokenCount` 少于 15 记 -1、多于 400 记 +1；关键词维度 `codePresence (1,2)->(0,0.5,1.0)`、`reasoningMarkers (1,2)->(0,0.7,1.0)`、`technicalTerms (2,4)->(0,0.5,1.0)`、`simpleIndicators (1,2)->(0,-1,-1)`；`multiStepPatterns` 与 `questionComplexity`；默认权重 0.10、0.30、0.25、0.25、0.05、0.03、0.02 不归一化；单词用 `\b` 边界、短语与 CJK 用子串、全部小写）、`tier_of(score, boundaries = [0.15, 0.35, 0.60]) -> Tier`、reasoning 覆盖（命中 ≥ 2 且分数 ≥ `reasoning_override_min_score`）；`tier_predictor::predict(features, table: &Counts, threshold = 0.75) -> Tier`（全局估计 `(s+1)/(n+2)`，类型级以先验质量 200 收缩，cohort 级以 20 收缩，公式 `(s+m·prior)/(n+m)`，滚动最大值使概率单调，第一个 p ≥ 阈值，都不满足取 tier 4，cohort 键含长度桶与 code、math、mc、intl）；`calibration::sigmoid(p, slope, intercept)`（`sigmoid(slope·logit(clip(p,1e-6,1-1e-6))+intercept)`）；`fuse::{parse(&str) -> Presets, joint_predict_inputs(..)}`；`custom_dims::{validate(&[Dim]) -> Result<(), DimIssue>, score(&[Dim], text)}`（最多 16 维、每维 32 个 matcher、正则只扫前 2048 字符、重复 64、单 pattern 预算 2048、总预算 8192、深度 16 作为**写入时校验**，Rust `regex` 不支持的构造 422）。
- [x] **Step 1: 写失败测试**（表驱动，用例由参考源公式逐行手算并附计算过程，夹具首行写参考源文件与行号；≥ 5,000 条旧实现导出参考集见欠账 OD-17，不是本任务前提）：`heuristic_v1_each_dimension_threshold_edges`、`default_weights_are_not_normalised`、`keyword_matching_word_boundary_phrase_and_cjk_substring`、`tier_boundaries_are_strict_less_than`、`reasoning_override_needs_two_hits_and_the_min_score`、`tier_predictor_shrinkage_formulas_and_monotone_cumulative_max`、`tier_predictor_falls_back_to_tier_4`、`calibration_clips_probabilities_at_1e6`、`custom_dimensions_enforce_every_syntax_budget_at_write_time`（改坏版本：放宽一项必须失败）、`pathological_regex_is_linear_time`、`custom_regex_scans_only_the_first_2048_chars`、`embedded_data_versions_are_exposed_for_the_decision_record`、`same_input_always_same_output_property`。
- [x] **Step 2: CP 红灯。**
- [ ] **Step 3: 实现，纯函数。**
- [ ] **Step 4: 过滤测试** `domain::smart_complexity::`，domain 覆盖率 100%。
- [x] **Step 5: 提交** `feat(domain): complexity scoring, tier predictor, calibration and custom dimensions`。

### Task 41: complexity 分类器：llm、capability、llm_v2、oss_classifier、heuristic_first、hybrid、熔断（SR-2，§8.24.3 分类器与子调用）

**Files:**
- Create: `crates/app/src/router/smart/complexity/{mod.rs, classifier.rs, breaker.rs, llm.rs, capability.rs, fuse.rs, oss.rs}`、`crates/infra-redis/src/smart_breaker.rs`
- Test: `tests/test_suite/suite/app/router/smart_complexity_classifiers.rs`

**Interfaces:**
- Consumes: Task 40；Task 5 的 `attached`；`domain::router::health::HealthState`（`Healthy`、`CoolingDown`、`Probing`）与 `domain::router::cooldown` 的转移函数（§8.3 FSM，Step 1 核对函数名，不另写第二套熔断）；`ports::decisions::DecisionsProvider`（Task 15，oss_classifier 的结构化 decision 调用，provider 取 jev(typesafe)、laya、bespoke、databricks，默认模型 `jev-latest`）。
- Produces（新增）：`Classifier::classify(&self, cx: &ClassifyCtx) -> BoxFuture<ClassifyResult { tier, cause, classifier_model, classifier_cost, failure: Option<Failure> }>`；`classifier_type` 八种（heuristic、heuristic_v2、llm、capability、llm_v2、heuristic_first、hybrid、oss_classifier（别名 jev）），旧系统的 `custom`（Python 动态加载的 classifier plugin）没有对应实现，Task 38 的写入校验以 `unsupported` 拒绝，本任务不实现：`heuristic_first` 在本地 tier ≤ `heuristic_first_max_tier` 且至少一个信号命中时直接返回否则调 LLM，`hybrid` 在分数落在边界 `hybrid_boundary_margin` 内或无信号命中时才调 LLM；`llm`：`timeout_ms` 3000、熔断冷却 30 s、半开只放一个探测、`classifier_fallback` 取 heuristic 或 default_model、rubric 预设 legacy、agentic、chat、business、上下文取最近 3 轮与 8000 字符预算；`capability`：所需概率 `base_threshold + threshold_step × {supported 0, uncertain/unmatched 1, unsupported 2}`，可选校准，失败 fail-closed 到 `capable_tier`；`llm_v2`（Fuse）：联合预测，失败 fail-closed 到强 solver；`oss_classifier`：超时 3000 ms、熔断 30 s；子调用固定 `num_retries = 0`、不启用 fallback、`timeout = timeout_ms`、非流式、不记录消息内容，经 `attached`（`RouterClassifier`），cost 记入 `routing_decision.classifier_cost`；熔断器按 `(profile, classifier_group)` 一个，状态存 Redis（键含 org，D9），半开单探测；**分类器子调用在硬预算准入被拒绝时视为分类器失败，走同一套回退规则，不让父请求失败**（设计 §8.24.3 决定）。
- [x] **Step 1: 写失败测试**：`heuristic_first_returns_locally_only_below_the_max_tier_with_a_signal_hit`、`hybrid_calls_the_llm_only_inside_the_boundary_margin_or_without_signals`、`llm_failure_follows_classifier_fallback_heuristic_or_default_model`、`capability_failure_is_fail_closed_to_capable_tier`、`fuse_failure_is_fail_closed_to_the_strong_solver`、`breaker_opens_after_failures_cools_30s_and_half_open_lets_exactly_one_probe_through`（并发 32，改坏版本：半开放行全部必须失败）、`breaker_state_is_per_profile_and_classifier_group_and_isolated_per_org`、`classifier_subcall_never_retries_never_falls_back_and_respects_timeout_ms`、`classifier_cost_is_recorded_on_the_routing_decision`、`budget_denied_classifier_is_a_classifier_failure_and_the_parent_request_succeeds`、`classifier_prompt_never_includes_system_prompt_or_tool_results_beyond_the_context_budget`（上下文只取最近 3 轮 8000 字符，注入边界）、`classifier_output_must_parse_to_a_tier_or_it_is_a_failure_never_a_guess`、`unused_classifier_attached_slot_settles_not_invoked`、`parent_cancel_cancels_the_classifier_call`、`redis_breaker_state_failure_treats_the_breaker_as_closed_with_a_warning`（OD-15）。live：`live::smart_router::classifier_llm`，缺凭证 skip 并登记。
- [x] **Step 2: CP 红灯。**
- [ ] **Step 3: 实现。**
- [ ] **Step 4: 过滤测试。**
- [x] **Step 5: 提交** `feat(routing): complexity classifiers with attached subcalls and breakers`。

### Task 41b: complexity 后处理与 router 级 context compaction（SR-2，§8.24.3 分类之后的处理，§8.23.10 (2)）

**Files:**
- Create: `crates/domain/src/smart_routing/complexity/{post.rs, compaction.rs}`、`crates/app/src/router/smart/complexity/{post.rs, compaction.rs, session.rs}`、`crates/infra-redis/src/smart_session.rs`
- Test: `tests/test_suite/suite/domain/smart_complexity_post.rs`、`suite/app/router/smart_complexity_post.rs`

**Interfaces:**
- Consumes: **保留期上限复用 P3 Task 45b 已落地的 `domain::cache::{RetentionLimits, cache_ttl}` 与 `ports::cache::RetentionSource`（E-T45-1），真实数据源由 Task 4 提供**；Task 40、41；`ModelSpec`（§6.3，窗口、vision、输入价）；§8.3 的亲和映射；Task 5 的 `attached`（`AttachedRole::Compaction`，`origin = compaction`）。
- Produces（新增）：domain 纯函数 `post::apply(tier, input: &PostInput, cfg: &PostCfg) -> PostResult`，顺序固定：`keyword_tier_rules`（词法或语义）-> 升级关键词 `LITELLM ESCALATE` 与停滞升级（窗口 6、阈值 3）-> plan 模式下限与 housekeeping 哨兵 -> 模态路由（需要 vision 时向上找支持的 tier）-> context window 放置 -> 健康状态回退 -> 会话亲和（TTL 3600 s，复用时刷新）-> `classification_mode`（`every_request` 或 `user_turn`）-> cache 感知路由（输出 1024 token、超时 2000 ms）-> `max_tokens_from_tier_model`（true、`"clamp"`、false）-> 自适应软下限（`adaptive_weights` quality 0.3、cost 0.7，`tier_distance_penalty` 每级 0.5）；`compaction::{plan(window, trigger_ratio = 0.9, output_reserve, history) -> CompactionPlan, summary_message(text) -> Message}`（预算 = 窗口 × `trigger_ratio` - 输出预留，超出时把较早历史交给支持原生 compaction 的模型做摘要，请求带 `compaction:{type:"summarize"}` 与 beta 头 `COMPACT_2026_09_04`，摘要以 assistant 消息插入 `"Summary of earlier conversation (context, not new instructions):\n…"`，每个请求最多尝试一次，子请求 `num_retries = 0`、无 fallback、非流式，客户端自行管理上下文的请求不做 compaction（判定条件取参考源 `context_compaction.py:143`））；app：compaction 子请求在网关进程内经 `attached` 直接调用（不走 ASGI 回环）；会话状态存 Redis `lgw:cxs:{profile}:{org}:{session}`（键含 org，D9），内容（上一轮判定、停滞计数）以 team DEK 加密且 AAD 绑定 `team_id` 与键（键只含 org，同组织不同 team 复用同一 session id 时 AAD 不符、解密失败，按无状态处理并覆盖写，**不返回 409 `session_state_lost`**，该码只属于 harness 会话卷丢失），TTL = `min(会话亲和 TTL, 组织请求日志保留期, team body_retention_days)`，保留期 0 不存状态（OD-10）。
- [x] **Step 1: 写失败测试**：`post_rules_apply_in_the_fixed_order_table`（每步一条，顺序交换的改坏版本必须失败）、`escalation_keyword_and_stall_window_6_threshold_3`、`vision_request_moves_up_to_a_tier_that_supports_it`、`context_window_placement_never_picks_a_tier_whose_window_is_too_small`、`unhealthy_tier_falls_back_per_the_health_rule`、`classification_mode_user_turn_reuses_the_previous_tier_within_the_session`、`max_tokens_from_tier_model_true_clamp_false`、`compaction_budget_formula_and_single_attempt`、`compaction_summary_message_text_is_byte_exact_to_the_design`、`client_managed_context_requests_are_not_compacted`、`compaction_subcall_is_attached_with_origin_compaction_and_no_retry_no_fallback`、`compaction_failure_sends_the_original_history_unchanged`、`session_state_is_isolated_per_org_for_the_same_session_id`（跨租户，改坏版本：键不含 org 必须失败）、`same_session_id_from_another_team_in_one_org_decrypts_to_nothing_and_degrades_to_stateless_without_409`、`session_state_is_sealed_and_expires_by_the_minimum_retention`、`redis_state_failure_classifies_without_state_and_never_fails_the_request`、`summary_text_is_never_logged`。
- [x] **Step 2: CP 红灯。**
- [ ] **Step 3: 实现。**
- [ ] **Step 4: 过滤测试。**
- [x] **Step 5: 提交** `feat(routing): complexity post-processing and in-process context compaction`。

### Task 42: adaptive_router（SR-3，§8.24.4）

**Files:**
- Create: `crates/domain/src/smart_routing/adaptive/{mod.rs, request_type.rs, bandit.rs, signals.rs}`、`crates/app/src/router/smart/adaptive/{mod.rs, state.rs, feedback.rs, flush.rs}`、`crates/infra-postgres/src/adaptive.rs`、`crates/infra-redis/src/adaptive_session.rs`
- Test: `tests/test_suite/suite/domain/smart_adaptive.rs`、`suite/app/router/smart_adaptive.rs`、`suite/infra_postgres/adaptive.rs`

**Interfaces:**
- Consumes: **保留期上限复用 P3 Task 45b 已落地的 `domain::cache::{RetentionLimits, cache_ttl}` 与 `ports::cache::RetentionSource`（E-T45-1），真实数据源由 Task 4 提供**；Task 38；参考源 `litellm/router_strategy/adaptive_router/{classifier,bandit,signals,adaptive_router}.py`；P3 `RandomDraw` 注入点（采样随机数）。
- Produces（新增）：`request_type::classify(text) -> RequestType`（7 种：code_generation、code_understanding、technical_design、analytical_reasoning、writing、factual_lookup、general，正则）；`bandit::{prior(tier: 1..=3, strengths, req_type) -> Beta, sample_pick(models, posteriors, weights, costs, min_tier, rng) -> Pick}`（先验均值 `min(0.95, {1:0.3,2:0.5,3:0.7} + (类型在 strengths 中则 +0.3))`，先验质量 10，Thompson 采样每个合格模型抽一次，得分 `wq·sample + wc·(1-(cost-min)/(max-min))`，成本全等取 0.5，α+β > 200 时丢弃更新，权重独立 adaptive 默认 0.7/0.3、嵌在 complexity 中的 0.3/0.7，`min_quality_tier` 来自头 `x-litellm-min-quality-tier` 或 metadata）；`signals::detect(messages) -> Signals`（消息数 ≥ 4 才计算：misalignment 相邻用户消息 Jaccard ∈ (0,0.45)、stagnation assistant Jaccard ≥ 0.5、disengagement 与 satisfaction 正则、failure 为 tool result `is_error`、loop 同一 tool-call 签名重复 ≥ 3、exhaustion 为状态码 408、413、429、503、504 或限额关键词），`increments(Signals) -> (alpha, beta)`（satisfaction α+1，misalignment、stagnation、disengagement、failure 各 β+1，loop β+0.5，exhaustion 0），反馈归因到产生上一条回复的模型；app：每实例内存累加增量，每 10 s 对 `adaptive_router_cells` 执行 `INSERT ... ON CONFLICT DO UPDATE SET alpha_delta = alpha_delta + EXCLUDED.alpha_delta`（可交换加法，多实例无冲突，不选主，α+β 上限在 upsert 中以 `LEAST` 与条件实现，超限更新被丢弃），后验每 10 s 从 PG 刷新并与本地未刷出增量合并；会话反馈状态存 Redis `lgw:ads:{profile}:{org}:{session}`（键含 org，D9），正文以 team DEK 加密且 AAD 绑定 `team_id` 与键（同组织不同 team 复用同一 session id 时解密失败，视为无反馈上下文并覆盖写，不返回错误），TTL 24 h 取与保留期的最小值（OD-10），表 `adaptive_router_sessions` 只存计数器快照；会话键为 `litellm_session_id` 否则为身份加首条消息的 sha256；每个 profile 一个 adaptive 状态，允许多个并存；响应头 `x-litellm-adaptive-router-model`。
- [x] **Step 1: 写失败测试**：`domain::smart_adaptive::request_type_classification_table`、`prior_means_and_mass_table`、`thompson_pick_is_deterministic_with_a_fixed_rng_and_respects_min_quality_tier`、`equal_costs_use_the_neutral_cost_term_0_5`、`updates_beyond_total_mass_200_are_dropped`、`signal_detection_table_for_each_signal_incl_jaccard_edges_and_the_4_message_minimum`、`increments_table_incl_loop_half_beta_and_exhaustion_zero`、`feedback_is_attributed_to_the_model_that_produced_the_previous_reply`、`app::router::smart_adaptive::sampled_pick_frequencies_match_beta_posteriors_within_tolerance`（K-S 对本仓自己的 Beta 理论分布做一致性检验，与旧实现的分布比对见 OD-17）、`flush_is_commutative_across_three_instances_under_concurrency`（真实 PG，改坏版本：覆盖写必须失败）、`flush_cap_uses_least_and_drops_over_cap_updates`、`posterior_refresh_merges_unflushed_local_deltas`、`session_feedback_is_isolated_per_org`（跨租户）、`same_session_id_from_another_team_in_one_org_yields_no_feedback_context_not_an_error`、`session_feedback_is_sealed_expires_in_24h_or_the_minimum_retention`、`multiple_adaptive_profiles_keep_separate_cells`、`no_qualifying_model_after_the_min_quality_tier_filter_follows_the_od_11_fallback`、`adaptive_state_api_shows_counters_only_no_message_content`、`redis_failure_skips_feedback_and_never_fails_the_request`。
- [x] **Step 2: CP 红灯。**
- [ ] **Step 3: 实现。**
- [ ] **Step 4: 过滤测试。**
- [x] **Step 5: 提交** `feat(routing): adaptive router with commutative bandit state`。

### Task 43: quality_router、lar1_routing 与 savings baseline（SR-4、SR-5，§8.24.5、§8.24.6、§8.24.7 前半）

**Files:**
- Create: `crates/domain/src/smart_routing/{quality.rs, savings_baseline.rs}`、`crates/domain/src/router/lar1.rs`；Modify: `crates/domain/src/router/{strategy.rs, policy.rs}`（`Strategy::Lar1`，持久化名 `lar1`，`RoutingPolicy.strategy_args`）、`crates/ports/src/config.rs`（`DeploymentRow.lar1_type`）、`crates/app/src/router/smart/quality.rs`
- Test: `tests/test_suite/suite/domain/smart_quality.rs`、`suite/domain/lar1.rs`、`suite/domain/savings_baseline.rs`

**Interfaces:**
- Consumes: Task 40 的 heuristic v1；Task 2 的 `routing_preferences` 与 `lar1_type` 列；§8.8 价格目录；参考源 `litellm/router_strategy/{quality_router/quality_router.py, lar1_routing.py, savings_baseline.py}`、`litellm/types/lar1.py`。
- Produces（新增）：`quality::decide(text, models: &[QualityModel], cfg) -> QualityDecision { model, cause }`：无 user 文本取 default（`default_fallback`），关键词覆盖（大小写不敏感子串，并列按 `(quality_tier 降序, order 升序, input_cost_per_token 升序, 名字升序)` 决胜，`cause = keyword`），否则 heuristic v1 分类经 `complexity_to_quality`（默认 SIMPLE->1、MEDIUM->2、COMPLEX->3、REASONING->4）得等级，按"精确 -> 向上取 -> 向下取 -> default -> 报错"选择；偏好来自目标**组**的 `routing_preferences`；响应头 `x-litellm-quality-router-*`；`lar1::select(meta: &Lar1Meta, deployments: &[Candidate], th: Thresholds) -> Option<usize>`：输入 `metadata.lar1 = {act, time ∈ NOW|MEM|CTX|PRE, mind, confidence 0..=1 默认 0.5, evidence[] ∈ SYNTH|RETRIEVED|UNVERIFIED|CONFIRMED}`，非法输入用默认值，阈值 low/medium/high 默认 0.3/0.5/0.7 且须 `0 < low < medium < high < 1`，目标类型（evidence 含 UNVERIFIED -> `cloud-smart`；time == MEM -> `cloud-fast`；confidence < low -> `cloud-smart`；< medium -> `cloud-fast`；< high -> `local`；其余 `deep`），取第一个健康且 `lar1_type == 目标` 的 deployment，没有则取第一个健康者并告警，作为 §8.3 ⑥ 的 `lar1` 策略；`savings_baseline::derive(pool: &CandidatePool, prices: &PriceCatalogView) -> Option<Baseline { model, deployment_id }>`：反事实基线 = 候选池中对固定参考请求（prompt 20,000 token 其中 cache read 19,000、cache write 1,000，completion 1,000）报价最贵者，只有 complexity 路由器派生，价格 ≤ 0 或无法计价的候选排除，同价按（价格、model、deployment_id，None 最小）取最大的确定性全序，无候选返回 `None` 不抛异常，结果按 `(profile_version, price_version)` 缓存，`test_routing` 的 dry-run 不派生。
- [x] **Step 1: 写失败测试**：`quality_keyword_tie_break_order_table`、`quality_selects_exact_then_up_then_down_then_default_then_error`、`quality_without_user_text_is_default_fallback`、`quality_preferences_are_read_from_the_target_group`、`lar1_target_type_table_incl_unverified_mem_and_threshold_edges`、`lar1_invalid_meta_uses_defaults_and_invalid_thresholds_are_rejected_at_write`、`lar1_falls_back_to_first_healthy_with_a_warning`、`savings_baseline_picks_the_priciest_with_the_total_order_tie_break`、`savings_baseline_excludes_unpriced_and_returns_none_without_error`、`savings_baseline_is_cached_per_profile_and_price_version`、`only_complexity_routers_derive_a_baseline`。
- [x] **Step 2: CP 红灯。**
- [ ] **Step 3: 实现。**
- [ ] **Step 4: 过滤测试。**
- [x] **Step 5: 提交** `feat(routing): quality router, lar1 strategy and savings baseline`。

### Task 44: ⓪ 智能路由接入管道一：路由器组的冻结与准入上界、授权、tier 回退、provenance（§8.24.1，SR-0，D9）

**Files:**
- Create: `crates/app/src/router/smart/{mod.rs, hook.rs, params.rs}`；Modify: `crates/app/src/inference/{pipeline.rs, services.rs, attempt.rs}`（`freeze` 对 `kind = SmartRouter` 行的分支与 ⓪ 位置，共享文件）、`crates/app/src/router/provenance.rs`、`crates/infra-postgres/src/billing/settle.rs`（`baseline_cost`、`saved_spend` 列，与 P8 Task 17 并集合并）、`crates/domain/src/usage/event.rs`
- Test: `tests/test_suite/suite/app/router/smart_hook.rs`、`suite/app/inference/smart_freeze.rs`

**Interfaces:**
- Consumes: Task 38 至 43；P3 `resolve_requested_model`、`group_row`、`group_deployments(&snapshot, &principal, group_id)`、`context_capacity(&snapshot, &rows, captured)`、`CallPipeline::bound_over`、`AdmissionService::max_output`、`authorized`（`app::router::candidates`）；P4 Task 23 的 `AttachedPlan`；P6 `Gate`。
- **现状与改法（P3 E-T32-1 M1、M2 的上界不得低估原则）**：当前 `freeze` 对解析出的单个 `row` 计算 `group_deployments(row.id)`、`admission.max_output(row.id, ..)`、`context_capacity(rows)`、`bound_over(rows)`，路由器组没有 deployment，直接套用会得到空集合与零上界，即低估。Step 1 先读 `pipeline.rs` 的 `freeze`（`resolve_requested_model` 之后至 `Frozen` 构造）并把下列改法写入提交正文：对 `row.kind == SmartRouter`，由 `SmartStrategy::candidate_groups(profile)` 取全部候选组（含 default，只保留调用者已被授权的组），`rows` 取这些组的 `group_deployments` 并集；`max_output` 取各候选组 `admission.max_output(p, candidate, max_tokens, capacity)` 的**最大值**，任一候选组容量未知则整体按未知处理（沿用 `context_capacity` 的 `try_fold` 语义，不乐观）；`bound_over(rows)` 在并集上取最大上界，任一候选 deployment 无法计价则 `unboundable`（硬预算下 402 `cost_unbounded`，不低估）；`settings`、`call_policy` 取路由器组自身的 `GroupSettings`，路由器组无 `settings` 时 `ModelUnavailable`（与现状同）；`check_wildcard` 不适用于路由器组。路由完成后若目标组实际上界更小，差额在结算时自然释放。
- Produces（新增）：`trait SmartStrategy: Send + Sync { fn candidate_groups(&self, profile: &RouterProfileRow) -> Vec<String>; fn route<'a>(&'a self, cx: &'a SmartCtx) -> BoxFuture<'a, Result<SmartDecision, SmartError>> }`，按 `RouterProfileConfig` 种类注册；`SmartDecision { target_group: String, decision: RoutingDecision, tier_params: TierParams, affinity_ttl: Option<Duration> }`；执行位置：管道在 P2 准入（Redis 限流、PG 准入事务，含冻结的附属 operation）与前置附属 dispatch 之后、5b 缓存查找与 Router 选定之前执行 ⓪（Step 1 同时确认 `serve` 与 `execute` 的插入点）：⓪-a 校验调用者对路由器组本身的授权，⓪-b 运行 strategy 得目标组名并按调用者的解析规则得 `target_model_group_id`，⓪-c 对目标组再做授权（等价 `authorize_strategy_inference`），未授权的 tier 视为不可用并按各 strategy 的向上、向下或 default 规则处理，仍不可用返回 403 `smart_route_target_forbidden`，之后对目标组走 ① 至 ⑥，fallback 链取目标组配置，路由器组自身的 fallback 在全部 tier 不可用时使用；`tier_params` 作为请求参数覆盖（只允许白名单），profile 的 `config.params` 只补缺失字段；`CallContext.routing_decision` 写入 `spend_events.routing_decision`，`requested_group` 为路由器组、`served_group` 为目标组，缓存键用目标组并记录来源组。
- [x] **Step 1: 写失败测试**（真实 PG 与 Redis，分类器上游为 `StubChat` 类型化桩，E-LIVE-1 窄例外）：`app::inference::smart_freeze::router_group_bound_is_the_max_over_authorized_candidate_groups_never_zero`（改坏版本：沿用单 row 空集合必须失败）、`router_group_max_output_is_the_max_over_candidates_and_unknown_capacity_stays_unknown`、`candidate_without_a_price_makes_the_router_call_unboundable_and_hard_budget_402_cost_unbounded`、`unauthorized_candidate_groups_do_not_inflate_the_bound`、`router_group_without_settings_is_model_unavailable`、`admission_difference_between_the_bound_and_the_target_actual_is_released_at_settlement`；`app::router::smart_hook::target_group_is_reauthorized_and_an_unauthorized_tier_is_treated_as_unavailable`（改坏版本：不对目标组授权必须失败）、`no_authorized_tier_is_403_smart_route_target_forbidden`、`router_group_without_a_grant_is_not_resolvable_by_the_caller`、`fallback_chain_comes_from_the_target_and_the_router_fallback_applies_only_when_all_tiers_are_unavailable`、`tier_param_overrides_never_touch_api_base_or_credentials`、`router_params_fill_only_missing_fields`、`routing_decision_and_requested_vs_served_group_are_on_the_usage_event`、`cache_key_uses_the_target_group_and_the_entry_records_the_router_group`、`target_continuity_and_capability_filters_still_apply`、`classifier_group_is_billed_to_the_classifier_group_not_the_target_group`、`router_group_cannot_route_into_another_router_group`、`requests_counter_ignores_classifier_subcalls`、`smart_routing_adds_no_pg_round_trip_for_local_heuristics`（`pg_stat_database` 差值）。
- [x] **Step 2: CP 红灯。**
- [ ] **Step 3: 实现。**
- [ ] **Step 4: 过滤测试** 与 P3 `app::router::`、`app::inference::` 回归。
- [x] **Step 5: 提交** `feat(routing): smart router group freeze, authorization and provenance before candidate selection`。

### Task 44c: ⓪ 智能路由接入管道二：会话亲和、响应头、状态退化与取消（§8.24.1 会话亲和与响应头，OD-15，D9）

**Files:**
- Create: `crates/app/src/router/smart/affinity.rs`、`crates/infra-redis/src/smart_affinity.rs`；Modify: `crates/app/src/router/smart/hook.rs`、`crates/app/src/inference/pipeline.rs`（响应头）
- Test: `tests/test_suite/suite/app/router/smart_affinity.rs`

**Interfaces:**
- Consumes: Task 44；Task 5 的 `attached`；P3 响应头写出点。
- Produces（新增）：会话亲和 Redis `lgw:saff:{router_group}:{org}:{session}` -> `{target_group_id, tier}`（键含 org，不含内容，不加密，D9），复用时刷新 TTL，会话 id 来源 `x-litellm-session-id`、`litellm_session_id`、`metadata.session_id`，复用的目标组仍须重新通过 ⓪-c 授权；Redis 状态读写失败按 OD-15 退化为无状态分类，不让请求失败，授权检查不受影响；响应头 `x-litellm-adaptive-router-model`、`x-litellm-quality-router-*`；请求取消传播到进行中的分类器子调用并按 `PartialEvidence` 结算。
- [x] **Step 1: 写失败测试**：`session_affinity_reuses_the_target_and_refreshes_ttl`、`session_affinity_is_isolated_per_org_for_a_global_router_group`（跨租户，改坏版本：键不含 org 必须失败）、`reused_affinity_target_is_reauthorized_and_a_revoked_grant_breaks_the_affinity`、`redis_failure_degrades_to_classification_and_authorization_still_runs`、`classifier_budget_denial_follows_the_strategy_fallback_and_the_parent_succeeds`、`parent_cancel_cancels_the_classifier_and_settles_partial_evidence`、`affinity_value_contains_no_message_content`、`response_headers_of_adaptive_and_quality_routers_are_present_and_label_only`。
- [x] **Step 2: CP 红灯。**
- [ ] **Step 3: 实现。**
- [ ] **Step 4: 过滤测试。**
- [x] **Step 5: 提交** `feat(routing): session affinity, router response headers and degraded state handling`。


### Task 44b: router-profiles 管理 API 与 `AutoRouter` 门控（§8.24.7 其他管理路由，§8.23.26 router-profiles 行，§8.17.4 表 A）

**Files:**
- Create: `crates/app/src/router/smart/admin.rs`、`crates/api-http/src/admin/router_profiles.rs`、`crates/infra-postgres/src/router_profiles.rs`
- Test: `tests/test_suite/suite/app/router/smart_admin.rs`、`suite/api_http/router_profiles.rs`

**Interfaces:**
- Consumes: Task 38、44；P6 `Gate::check_write(FeatureId::AutoRouter, ..)` 与 Task 15 的 limits 执行点（`auto_router:<cap>`，每种能力 heuristic_v2、capability 分类器、llm_v2、customization 未授权时上限为 1，依赖 P6 Task 13、15 落地）。
- Produces（新增）：`/admin/v1/router-profiles`（CRUD）、`validate`、`test-routing`（dry-run，执行 ⓪ 但不调用目标组，不派生 savings baseline，分类器子调用照常计费计入调用者；非 admin 必须指明 team 且为该 team 的 admin 或已被开启自助的成员，并通过模型访问与准入检查）、`session`（`GET /admin/v1/router-profiles/session?session_id=`，对任何已登录主体与 key 开放，读 `smart_router_session_rollups`，主体为调用 key，无记录 404，字段与参考源一致）、`adaptive-state`、`{id}/affinity?session_id=`（admin 视图）、`availability`（`allowances[{key, limit, remaining, used_by_this_router, available}]`，非 admin 只能查本 team 中自己创建的路由器）；写入时 `validate`（含 tier 目标必须对 owner 可用：全局路由器只能指向全局组，私有路由器可指向本组织私有组或已授权的全局组，且不得指向 smart_router 组）；RBAC：全局需 `platform_admin`，私有需 `org_admin`，读允许 viewer；写入同事务 bump 组织 revision。
- [x] **Step 1: 写失败测试**：`unlicensed_creation_beyond_one_per_capability_is_403_license_required_and_edits_of_existing_routers_still_work`（`deny_new_config`，改坏版本：未授权也允许超限新建必须失败）、`narrowing_writes_succeed_without_a_license`、`availability_allowances_match_limits_and_scope_to_the_callers_own_routers`、`dry_run_does_not_derive_a_savings_baseline_and_bills_the_classifier_to_the_caller`、`non_admin_dry_run_requires_team_admin_or_self_service_and_passes_admission`、`session_endpoint_returns_only_the_callers_own_key_rows_and_404_otherwise`（跨 key）、`profile_cannot_target_a_group_the_owner_cannot_use`（跨租户 422）、`validate_endpoint_itemizes_issues_for_all_four_kinds`、`adaptive_state_shows_cells_without_content`、`org_admin_cannot_write_a_global_profile`、`stale_if_match_is_rejected`。
- [x] **Step 2: CP 红灯。**
- [ ] **Step 3: 实现。**
- [ ] **Step 4: 过滤测试。**
- [x] **Step 5: 提交** `feat(routing): router profile admin api with auto router gating`。

### Task 45: autorouter baseline cache、会话与日 rollup、benchmarks（SR-2 的展示面，§8.24.7）

**Files:**
- Create: `crates/domain/src/smart_routing/rollup.rs`、`crates/app/src/router/smart/{baseline_plugin.rs, rollup.rs, benchmarks.rs}`、`crates/infra-postgres/src/smart_rollups.rs`、`crates/app/src/jobs/platform_retention.rs`
- Test: `tests/test_suite/suite/domain/smart_rollup.rs`、`suite/app/router/smart_baseline.rs`、`suite/app/router/smart_rollup.rs`

**Interfaces:**
- Consumes: Task 43 的 baseline；P3 provider `count_tokens`（不计费，§8.2）；P8 Task 62 的 `InternalConsumer`（`usage` 事件消费者）与 `event_payloads` 的 `logging_policy`；P1 `JobScheduler`；参考源 `P/hooks/autorouter_baseline_cache.py`、`litellm/router_strategy/auto_router/baseline_request.py`、`P/db/autorouter_session_rollup.py`（非 enterprise）。
- Produces（新增）：`AutorouterBaselinePlugin: Plugin`（pre_call 加 post_call，只作用于带 baseline 标记与 session id 的 anthropic messages 请求：pre-call 构造投影后的基线请求，scope key `autorouter-baseline:v3:` 加 sha256 并记录观测；finalize 只在 provider 为 anthropic、状态 200 且流完整时进行，比较 wire-body digest，用 token 计数（并发 ≤ 8，缓存 3600 s 与 4096 项，期限 `3 s × 0.75`）估算基线 cache 计划；捕获上限 4 MiB、32,768 个节点、深度 32；**观测与比较表只存摘要与计数，不存正文**，表 `autorouter_baseline_comparisons`、`autorouter_baseline_observations` 带 `team_id`）；`rollup::{classify_turn(prev: &SessionState, turn: &Turn) -> Bucket::{Same, FirstVisit, Return{expired_or_within_ttl}, Unordered}, apply(...)}`（`turn_at >= last_turn_at` 判顺序，cache_hit = cache read token > 0，TTL 按 1 h 写入 3600、5 m 写入 300、有写入无拆分按 300 比较 `idle`）；`SmartRollupConsumer: InternalConsumer`（读 `usage` 事件，只处理成功、有 routing_decision、`origin = user` 的 turn，按会话事件顺序串行更新 `smart_router_session_rollups` 与 `smart_router_daily_rollups`，会话 id 超 256 字符存 `sha256:` 摘要；基线晚到时按 `revision` 在同事务订正对应 rollup 行）；`GET /admin/v1/router-profiles/{id}/benchmarks`（`start_date`、`end_date` UTC 缺省 30 天，end < start 返回 400，`api_key_id`、`user_id` 过滤；会话形态、相对基线的节省、tier 分布、按 same/first_visit/return 分桶的 cache 命中率与 return 桶的 TTL 已过或内未命中拆分；RBAC platform_viewer 或该组织 viewer 以上）；`PlatformRetentionJob`（每日，清理 baseline comparisons 与 observations 的保留期，保留期可配，P10 的"导出产物清理"不重复这些表）。
- [x] **Step 1: 写失败测试**：`domain::smart_rollup::bucket_classification_table_incl_unordered_and_ttl_split`、`ttl_selection_5m_1h_and_write_without_split`、`app::router::smart_baseline::plugin_acts_only_on_marked_anthropic_messages_with_a_session`、`finalize_ignores_non_200_non_anthropic_and_incomplete_streams`、`capture_caps_4mib_32768_nodes_depth_32_are_enforced`、`observations_store_digests_and_counts_never_message_content`（改坏版本：存正文必须失败）、`token_counting_is_bounded_at_8_concurrent_with_the_3s_times_0_75_deadline`、`late_baseline_corrects_rollups_by_revision_in_one_transaction`、`rollup_consumer_is_serial_per_session_and_ignores_non_user_origins_and_failures`、`session_hash_over_256_chars_is_stored_as_a_sha256_digest`、`benchmarks_endpoint_validates_dates_and_scopes_rows_to_the_callers_org`（跨租户）、`benchmarks_do_not_expose_other_principals_sessions_to_a_non_admin`、`retention_job_deletes_expired_baseline_rows_only`。
- [x] **Step 2: CP 红灯。**
- [ ] **Step 3: 实现。**
- [ ] **Step 4: 过滤测试。**
- [x] **Step 5: 提交** `feat(routing): baseline cache hook, rollups and benchmarks`。

### Task 46: shadow eval（§8.24.7 shadow eval，OD-10）

**Files:**
- Create: `crates/domain/src/smart_routing/shadow.rs`、`crates/app/src/router/smart/shadow/{mod.rs, consumer.rs, runner.rs, judge.rs, admin.rs}`、`crates/infra-postgres/src/shadow_eval.rs`、`crates/infra-redis/src/shadow_stage.rs`、`crates/api-http/src/admin/shadow_evals.rs`
- Test: `tests/test_suite/suite/domain/shadow.rs`、`suite/app/router/shadow.rs`

**Interfaces:**
- Consumes: **保留期上限复用 P3 Task 45b 已落地的 `domain::cache::{RetentionLimits, cache_ttl}` 与 `ports::cache::RetentionSource`（E-T45-1），真实数据源由 Task 4 提供**；Task 5 的 `SubCallRunner`（`Independent`，`origin` 取 `ShadowEval` 与 `Judge`）；P8 Task 62 的 `InternalConsumer` 与 `event_payloads`/`logging_policy`；`budget_accounts`（`ScopeKind::ShadowEvalJob` 已存在）；参考源 `P/management_endpoints/auto_router_endpoints.py:1704-2057` 与 `litellm/integrations/shadow_eval_logger.py`。
- Produces（新增）：`shadow::{sample(job_id, request_id, pct) -> bool}`（`sha256(job_id:request_id)[:8]/2^64·100 < pct`）、`validate_job(req) -> Result<(), JobIssue>`（目标 key、team、user 三类合计 1 至 100，`shadow_percentage` 0.1 至 100 保留 2 位，judge 默认 `anthropic/claude-sonnet-5` 须为普通模型且不得是候选路由器的目标，持续 1 至 30 天默认 7，每目标 `max_budget` 默认 10 美元范围 0.01 至 10,000，旧 `max_turns` 参数被拒绝，内部固定 10,000 次尝试安全阀，forward 至多 4 个候选路由器、reverse 单路由器）；`ShadowEvalConsumer: InternalConsumer`（读 `usage` 事件，只处理 chat、anthropic messages、responses，跳过 `origin != user`，活动任务缓存 10 s）；重放正文只对开启了 shadow eval 的目标在 post_call 暂存 Redis（team DEK 加密，TTL = `min(10 分钟, 保留期)`，保留期 0 或日志已脱敏则该请求计 `withheld`，OD-10），outbox 不带正文；执行：每实例并发上限 16（可配），溢出计 `shed`；影子与 judge 调用是独立子调用，归属被采样请求的 team，**照常经过准入**，被预算拒绝计 `withheld`；盲评随机交换 A/B，judge `temperature = 0`、`max_tokens = 4096`、输出严格 `{preference: A|B|tie, confidence ∈ [0,1]}`，无法解析记 error attempt，截断上限（prompt 合计 24000、每个回复 8000、工具定义 2000 字符）；任务级 `max_budget` 是 `budget_accounts(scope = shadow_eval_job)` 的硬限额（原子预占，不再超出）；`shadow_eval_attempts` 只追加，funnel 计数 `not_sampled`、`unjudgeable`、`shed`、`withheld` 在 start 时预置零行；每个 `(目标类型, 目标 id, 方向)` 只能有一个活动 leg（start 前先给已过期或预算耗尽的 leg 盖 `stopped_at`，仍冲突 409）；`ShadowEvalCloseJob`（`Schedule::Every(1 min)`，选主，对已过期或预算耗尽的 leg 盖 `stopped_at` 并收尾 funnel，对等"shadow eval 收尾"任务）；管理 API `/admin/v1/shadow-evals`（start、list、get、stop），RBAC：全局路由器需 platform_admin，私有路由器需 org_admin，目标必须在其管理范围内。
- [x] **Step 1: 写失败测试**：`domain::shadow::sampling_is_deterministic_and_matches_the_formula_at_the_edges`、`job_validation_table_incl_target_count_pct_precision_judge_rules_and_duration`、`app::router::shadow::job_budget_is_a_hard_account_and_is_never_exceeded_under_concurrent_replays`（改坏版本：事后累计导致超出必须失败）、`only_chat_messages_and_responses_user_origin_events_are_sampled`、`shadow_and_judge_calls_have_their_own_origins_and_are_not_counted_as_requests`、`shadow_calls_go_through_admission_and_a_budget_denial_counts_withheld`、`judge_output_not_matching_the_schema_is_an_error_attempt_never_a_preference`（reply 文本试图改写 judge 指令，注入边界）、`ab_swap_hides_the_arm_identity_from_the_judge`、`truncation_limits_are_applied_before_the_judge_call`、`staged_body_is_sealed_expires_by_the_minimum_retention_and_zero_retention_means_withheld`、`outbox_events_never_carry_the_request_body`、`concurrency_above_16_is_shed`、`one_active_leg_per_target_and_direction_is_409_after_expired_legs_are_closed`、`targets_outside_the_callers_admin_scope_are_403`、`consumer_never_samples_another_orgs_events`（跨租户）、`stop_ends_sampling_and_lets_in_flight_attempts_finish`、`close_job_stops_expired_and_budget_exhausted_legs_once_on_the_leader`、`replay_inherits_the_sampled_requests_team_and_never_widens_its_permissions`、`judge_model_that_is_a_router_target_is_rejected`。
- [x] **Step 2: CP 红灯。** [x] **Step 3: 实现**（管理 API、执行半与读取汇总均已写入，汇总见 lane shadow-eval-summaries）。
- [ ] **Step 4: 过滤测试**（待编译槽）。
- [x] **Step 5: 提交** `feat(routing): shadow evaluation with hard job budgets and blind judging`。

### Task 47: tag 路由（§8.24.8，OD-15）

**Files:**
- Create: `crates/domain/src/router/tag_filter.rs`；Modify: `crates/app/src/router/candidates.rs`（④ 加 `tags` 过滤，Step 1 先核对 P3 已有的 tag 过滤，已有则就地扩展为完整语义）
- Test: `tests/test_suite/suite/domain/tag_filter.rs`、`suite/app/router/tag_routing.rs`

**Interfaces:**
- Consumes: P3 `RouteRequest.tags`、`DeploymentRow.tags`；`Principal.key_admission.{allowed_tags, default_tags}`；参考源 `litellm/router_strategy/{tag_based_routing.py, budget_limiter.py}`。
- Produces（新增）：`tag_filter::select(cands: &[TagFacts], req: &TagRequest, cfg: &TagCfg) -> Result<Vec<usize>, TagError::{NoDeploymentsWithTagRouting}>`：启用条件（请求 `enable_tag_filtering = true`、组内任一 deployment 的 `enable_tag_filtering`、router 级开关，请求级 false 不能关闭）；语法 `!tag` 排除、`&tag` 必须带、普通 tag 正向匹配；`tag_filtering_match_any` 默认 true（有交集即匹配，false 为请求 tag ⊆ deployment tag）；正则兜底（deployment 的 `tag_regex` 对 `"User-Agent: <ua>"`，严格模式下该 deployment 有普通 tag 则不走正则）；无匹配取 tag 为 `default` 的 deployment，没有 default 时只有某 deployment 设置 `allow_fail_open` 才放开（fail-open 池只遵守继承来的可信约束），否则 `no_deployments_with_tag_routing`；无 tag 请求有 `default` 时取 default 组否则取全部；可选 `tag_routing_prefix`（只有带前缀的 tag 加 key、team、project 的 `inherited_tags` 参与）；可信性：去掉前缀符号后 tag 名须在 key 或 team 的 `allowed_tags` 内否则 400，`!tag` 免检且不参与 tag 预算计费
- [x] **Step 1: 写失败测试**：`domain::tag_filter::table_for_exclude_require_positive_match_any_and_subset_modes`、`enable_flag_in_request_cannot_be_turned_off_by_a_false_request_value`、`regex_fallback_matches_user_agent_and_strict_mode_skips_tagged_deployments`、`no_match_uses_default_then_allow_fail_open_else_error`、`fail_open_pool_obeys_only_inherited_constraints`、`prefix_mode_ignores_unprefixed_request_tags_but_keeps_inherited_tags`、`tag_outside_allowed_tags_is_400_but_negated_tag_is_exempt`（改坏版本：`!tag` 也检查必须失败，对等语义）、`negated_tags_do_not_count_toward_tag_budget_billing`
- [x] **Step 2: CP 红灯。**
- [ ] **Step 3: 实现。**
- [ ] **Step 4: 过滤测试** 与 P3 `app::router::` 回归。
- [x] **Step 5: 提交** `feat(routing): tag routing semantics`。

### Task 47b: provider 预算路由 `budget_window` 与 `provider-budgets` 管理 API（§8.24.8，OD-15）

**Files:**
- Create: `crates/domain/src/router/budget_window.rs`、`crates/ports/src/budget_window.rs`、`crates/infra-redis/src/budget_window.rs`、`crates/infra-postgres/src/provider_budgets.rs`、`crates/app/src/admin/provider_budgets.rs`、`crates/api-http/src/admin/provider_budgets.rs`；Modify: `crates/app/src/router/candidates.rs`（③ 容量过滤加 `budget_window`）、`crates/app/src/inference/settle.rs`（结算成功后累加窗口计数）
- Test: `tests/test_suite/suite/domain/budget_window.rs`、`suite/app/router/budget_window.rs`

**Interfaces:**
- Consumes: P3 `RouteRequest.tags`、`DeploymentRow.tags`；`Principal.key_admission.{allowed_tags, default_tags}`；参考源 `litellm/router_strategy/{tag_based_routing.py, budget_limiter.py}`。
- Produces（新增）：`budget_window::{window_start(period, now) -> Timestamp, exceeded(spent, limit: Option<Decimal>) -> bool}`（滚动窗口日历感知，到期清零并重置起点，**`max_budget = None` 表示不限，不剔除**，修复旧缺陷并记附录 A"行为修正"）；`ports::budget_window::BudgetWindow::{add(kind, id, window_start, amount), read_many(keys) -> Vec<Decimal>}`，Redis 键 `lgw:bw:{kind}:{id}:{window_start}`，各实例每 1 s 批量读取，Redis 不可用时 **跳过该过滤器**（fail-open，路由偏好而非硬预算，硬预算由 §8.2 保证）并告警；全部被剔除时 `no_deployments_with_provider_budget_routing`；`provider_budgets` 管理 API（scope 为 global 或 org，RBAC platform_admin 与 org_admin）；deployment 预算沿用 deployment 列，tag 预算存 `tags.limit_policy` 的 routing 预算部分（Step 1 核对 §8.17.4 表 A 中对应的 FeatureId 并经 `Gate::runtime` 判定，没有则不门控）。
- [x] **Step 1: 写失败测试**：`domain::budget_window::rolling_window_is_calendar_aware_and_resets_at_expiry`、`none_limit_means_unlimited_not_dropped`（旧缺陷修复）；`app::router::budget_window::deployment_at_or_over_budget_is_filtered_and_all_filtered_is_the_named_error`、`counters_are_added_after_settlement_success_only`、`redis_unavailable_skips_the_filter_with_an_alert`、`window_counters_are_isolated_per_provider_budget_scope`、`org_budget_never_filters_another_orgs_deployments`（跨租户）、`provider_budget_admin_requires_platform_admin_for_global_scope`。
- [x] **Step 2: CP 红灯。**
- [ ] **Step 3: 实现。**
- [ ] **Step 4: 过滤测试** 与 P3 `app::router::` 回归。
- [x] **Step 5: 提交** `feat(routing): provider budget window filter and provider budget admin api`。


### Task 48: 请求优先级队列（§8.24.8 请求优先级的调度维度，P2 已有准入维度）

**Files:**
- Create: `crates/domain/src/router/priority_queue.rs`、`crates/ports/src/priority_queue.rs`、`crates/infra-redis/src/priority_queue.rs`；Modify: `crates/app/src/inference/attempt.rs`（候选集为空时入队，共享文件）、`crates/app/src/router/mod.rs`
- Test: `tests/test_suite/suite/domain/priority_queue.rs`、`suite/app/router/priority_queue.rs`、`suite/infra_redis/priority_queue.rs`

**Interfaces:**
- Consumes: P3 `RequestBudget`、`RoutingControls`/`RequestControls.priority`（Step 1 核对解析位置）、`RouterError`；P2 的准入维度（`priority_class` 与 `priority_reservation`，P6 Task 30 的 `Gate` 已接线，本任务不改）。
- Produces（新增）：`priority_queue::{score(priority: u8, arrival_ms: u64) -> u64 /* priority × 2^40 + arrival_ms */, parse_priority(raw: Option<&str>, default: u8, drop_params: bool) -> Result<u8, PriorityError>}`（范围 0 至 255，缺省取 `router_settings.default_priority` 对应配置，非法值在 `drop_params` 生效时用默认值否则 400，判定顺序对等旧系统）；`ports::priority_queue::PriorityQueue::{enqueue(group, member, score, ttl) , rank(group, member), remove(group, member), notify(group), subscribe(group)}`；Redis ZSET `lgw:pq:{group}`（队列以 group 为单位：组 id 全局唯一，全局组的队列由各组织共享，这是设计的优先级语义，成员只含不透明的请求标识与实例标识、不含租户文本，组织私有组的队列只有该组织的请求，跨组织公平由每 principal 上限保证），唤醒经 pub/sub `lgw:pq:wake:{group}`，被唤醒的实例以 `ZRANK` 检查自己的请求是否在队首，兜底轮询间隔 50 ms；只在候选集为空（全部冷却或容量耗尽）时生效；等待计入 `request_budget`，超时返回 429 并带 `Retry-After`（旧为 `Timeout`，附录 A 注明）；响应头 `x-litellm-request-prioritization-used`；**资源上限**：每 group 队列长度上限 `[router] queue_max_len`（默认 1000）与每 principal 上限（默认 100），超限立即 429 不入队；成员带 TTL，实例崩溃遗留的成员过期清除；deployment 恢复（cooldown 到期、并发许可释放）时 `notify`；取消与断线从队列移除。
- [x] **Step 1: 写失败测试**：`domain::priority_queue::score_orders_by_priority_then_arrival`、`invalid_priority_uses_the_default_under_drop_params_else_400`、`app::router::priority_queue::request_enters_the_queue_only_when_the_candidate_set_is_empty`、`lower_priority_number_is_served_first_when_a_deployment_recovers`（两个实例，真实 Redis）、`wake_notification_is_delivered_across_instances_and_polling_is_the_50ms_fallback`、`wait_counts_against_the_request_budget_and_timeout_is_429_with_retry_after`、`client_cancel_removes_the_member_from_the_queue`、`crashed_instance_members_expire_by_ttl`（改坏版本：无 TTL 必须失败）、`group_queue_cap_and_per_principal_cap_reject_with_429_without_enqueueing`、`one_principal_cannot_starve_others_beyond_its_cap`、`global_group_queue_is_shared_by_design_members_are_opaque_and_per_principal_caps_bound_any_one_tenant`、`org_private_group_queue_contains_only_that_orgs_requests`、`response_header_marks_prioritization_used`、`both_class_admission_and_priority_queue_apply_in_that_order`。
- [x] **Step 2: CP 红灯。**
- [ ] **Step 3: 实现。**
- [ ] **Step 4: 过滤测试。**
- [x] **Step 5: 提交** `feat(routing): request priority queue with bounded depth and wake notifications`。

---

## Part I：Claude Code 市场、订阅账户、公共目录、beta header 目录、UI 插件与 compliance

### Task 49: Claude Code 插件市场（§8.23.16）

**Files:**
- Create: `crates/domain/src/platform/marketplace.rs`、`crates/infra-postgres/src/claude_code_plugins.rs`、`crates/app/src/platform/claude_code_marketplace.rs`、`crates/api-http/src/public/claude_code.rs`、`crates/api-http/src/admin/claude_code_plugins.rs`
- Test: `tests/test_suite/suite/domain/marketplace.rs`、`suite/app/platform/marketplace.rs`

**Interfaces:**
- Consumes: Task 1 的表与 `grants.claude_code_plugin_id`；P2 `ChargePolicy::MeteredOnly`；参考源 `claude_code_marketplace.py`（非 enterprise，只读）。
- Produces（新增）：`marketplace::validate_manifest(&Value) -> Result<(), ManifestIssue>`（`source` 取 github(`repo`)、url(`url`)、git-subdir(`url`、`path`)、archive(https `url`、可选 `sha256`) 之一，插件名为 kebab-case，`installationPreference` 要求 archive 来源，自安装偏好要求 sha256）；`GET /claude-code/marketplace.json`（匿名只返回 enabled 的全局插件，带 key（header 或 `?key=`）追加该 key 所属组织的 enabled 私有插件与被授权的 disabled 插件，key 与 team 的 `allowed_plugins` 都非空时取交集；平台级与组织级 `auth_required` 开启后 key 必须放 header，否则 401 带 `WWW-Authenticate: Bearer`；配置快照不可用返回 503；组织私有插件从不匿名暴露）；`/admin/v1/claude-code-plugins`（CRUD、`enable`、`disable`，全局 platform_admin，私有 org_admin）；网关只存元数据，**不拉取也不托管插件文件**；`?key=` 出现在 URL 中，访问日志与指标标签一律遮蔽查询串
- [x] **Step 1: 写失败测试**：`domain::marketplace::manifest_validation_table_incl_kebab_case_archive_https_and_sha256_rules`、`app::platform::marketplace::anonymous_listing_has_only_enabled_global_plugins`、`org_private_plugin_is_never_anonymous_and_needs_the_owning_orgs_key`（跨租户）、`disabled_plugin_is_visible_only_to_admins_or_granted_keys_with_key_and_team_intersection`、`auth_required_demands_a_header_key_and_answers_401_with_www_authenticate`、`snapshot_unavailable_is_503`、`gateway_never_fetches_plugin_sources`（出站调用计数为 0）、`key_in_the_query_string_is_redacted_from_logs_and_metric_labels`、`plugin_write_rbac_global_vs_private`
- [x] **Step 2: CP 红灯。**
- [ ] **Step 3: 实现。**
- [ ] **Step 4: 过滤测试。**
- [x] **Step 5: 提交** `feat(platform): claude code plugin marketplace`。

### Task 49b: subscription accounts（§8.23.20）

**Files:**
- Create: `crates/domain/src/platform/subscription.rs`、`crates/infra-postgres/src/subscription_accounts.rs`、`crates/app/src/platform/subscription_accounts.rs`、`crates/api-http/src/admin/subscription_accounts.rs`；Modify: `crates/app/src/inference/settle.rs`（订阅覆盖的 `charge_policy` 决定点）
- Test: `tests/test_suite/suite/app/platform/subscription.rs`

**Interfaces:**
- Consumes: Task 1 的表与 `grants.claude_code_plugin_id`；P2 `ChargePolicy::MeteredOnly`；参考源 `claude_code_marketplace.py`（非 enterprise，只读）。
- Produces（新增）：`subscription::{periods(anchor, start, end) -> u32, fixed_cost(monthly_fee, periods) -> Decimal}`；`/admin/v1/subscription-accounts`（CRUD 与 `usage?start_date&end_date`，全局 platform_admin，私有 org_admin，usage 允许 viewer）；订阅覆盖的 deployment 照常结算，operation 的 `charge_policy = MeteredOnly`（原因 `subscription_covered`）：金额按目录计算写入 UsageEvent 与 rollup 的 `metered_only_cost`，不计入预算账户与计费 spend；`fixed_cost` 查询时计算，不写账本（Step 1 先核对 `PlannedOp.charge` 的决定点，若在路由之前则在结算项上按实际 served deployment 转 `MeteredOnly`，并写入提交正文）。
- [x] **Step 1: 写失败测试**：`app::platform::subscription::covered_request_is_metered_only_and_not_added_to_the_budget_account`（改坏版本：计入预算必须失败）、`fixed_cost_counts_periods_across_month_end_anchors`（31 日锚点）、`usage_is_computed_at_query_time_and_never_ledgered`、`deleting_an_account_keeps_past_events_marked_covered`、`org_private_account_is_invisible_to_other_orgs`、`currency_is_carried_and_never_mixed_in_one_usage_row`。
- [x] **Step 2: CP 红灯。**
- [ ] **Step 3: 实现。**
- [ ] **Step 4: 过滤测试。**
- [x] **Step 5: 提交** `feat(platform): subscription accounts with metered only coverage`。


### Task 50: 公共目录端点与 `deployments/{id}/k8s-pods`（§8.23.17，§8.23.26，A.2-g43）

**Files:**
- Create: `crates/app/src/platform/public_catalog/{mod.rs, hub.rs, builtin.rs}`、`crates/api-http/src/public/{catalog.rs, mod.rs}`、`crates/api-http/src/admin/k8s_pods.rs`、`crates/app/data/public/{provider_create_fields.json, agent_create_fields.json, endpoints.json, blog_posts.json, autorouter_presets.json}`
- Test: `tests/test_suite/suite/app/platform/public_catalog.rs`、`suite/api_http/public_catalog.rs`

**Interfaces:**
- Consumes: Task 40 内置的 complexity 默认值与 Fuse 预设数据；P3 `catalog_versions` 与 `HealthStore`（Redis `hs:`）；P4/P7 的 `public` 标记与 `public_listing`（Step 1 核对 P7 Task 32 是否已实现 `/public/mcp_hub`，已有则不重复）；`infra_http::k8s::K8sDiscovery::pods`；`infra_http::UrlPolicy`。
- Produces（新增）：无鉴权、按 IP 限流、带 `Cache-Control` 的路径：`/public/model_hub`、`/public/v1/model_hub`、`/public/v1/model_hub/{providers|modes|features}`（分页、排序、搜索、过滤，page size 默认 50 最大 100，错误为 RFC 7807）、`/public/model_hub/info`、`/public/agent_hub`、`/public/mcp_hub`、`/public/skill_hub`（enabled 的 Claude Code 插件，`auth_required` 时返回空）、`/public/providers`、`/public/providers/fields`、`/public/endpoints`、`/public/agents/fields`、`/public/litellm_model_cost_map[?catalog_only=true]`（当前 active 的 `catalog_versions` 内容加全局价格覆盖，组织私有覆盖不公开）、`/public/litellm_blog_posts`（文档 RSS 缓存 1 h，失败回退内置）、`/public/autorouter_presets`（远程 URL 超时 5 s、每实例拉取一次、失败回退内置）、`/public/complexity_router/{scorer_defaults,fuse_presets}`；公开范围只含全局资源（全局 ModelGroup 与 agent 的 `public` 列、MCP `public_listing`），组织私有资源永不出现；健康状态来自 Redis 共享健康态与最近探活结果，不新增表；内置 JSON 以 `include_str!` 编译进二进制，远程 URL 来自引导配置并经 `UrlPolicy`，离线模式只用内置；`GET /admin/v1/deployments/{id}/k8s-pods`（platform_admin 与 platform_viewer，只读 `K8sDiscovery::pods`）；`/.well-known/litellm-ui-config` 与 `/litellm/.well-known/litellm-ui-config` 由 P10 的 `GET /ui/v1/config` 取代，本阶段不提供路由，附录 A 注明。
- [x] **Step 1: 写失败测试**：`org_private_model_group_agent_and_mcp_server_never_appear_in_any_public_listing`（跨租户，改坏版本：列出私有资源必须失败）、`cost_map_excludes_org_private_overrides_and_catalog_only_omits_overrides`、`public_routes_are_rate_limited_per_ip_and_set_cache_control`、`page_size_above_100_is_clamped_or_rejected_with_rfc7807`、`blog_posts_remote_failure_falls_back_to_builtin_and_is_cached_for_1h`、`autorouter_presets_remote_fetch_happens_once_and_goes_through_url_policy`（私网被拒）、`offline_mode_never_fetches_remote`、`skill_hub_is_empty_when_auth_required`、`complexity_defaults_equal_the_embedded_domain_data`、`model_hub_health_comes_from_shared_health_state_without_new_tables`、`public_responses_have_a_size_cap`、`k8s_pods_requires_platform_admin_or_viewer_and_returns_no_credentials`、`well_known_ui_config_routes_are_not_registered_here`。
- [x] **Step 2: CP 红灯。**
- [ ] **Step 3: 实现。**
- [ ] **Step 4: 过滤测试。**
- [x] **Step 5: 提交** `feat(platform): public catalog endpoints and k8s pod listing`。

### Task 51: Anthropic beta header 目录的版本化、刷新任务与管理 API（§8.23.19，§8.8 机制，A.2-g30）

**Files:**
- Create: `crates/domain/src/catalog/beta_headers.rs`、`crates/app/src/platform/beta_headers/{mod.rs, job.rs}`、`crates/api-http/src/admin/beta_headers.rs`；Modify: `crates/infra-postgres/src/catalog.rs`（`PgCatalogStore` 对 `DocKind::BetaHeaders` 的激活、回退、last-good 与完整性校验，已按 `doc_kind` 分区，Step 1 先核对已有方法并只补缺口）、`crates/infra-catalog/src/{embedded.rs, remote.rs}`（内置文档与远程拉取；该 crate 没有 `store.rs`）、`crates/infra-providers-anthropic`、`crates/infra-providers-aws`、`crates/infra-providers-google`、`crates/infra-providers-azure-ai` 的 beta 头处理点（改为读配置快照中的当前版本，Step 1 先核对现有处理方式）
- Test: `tests/test_suite/suite/domain/beta_headers.rs`、`suite/app/platform/beta_headers.rs`

**Interfaces:**
- Consumes: 已落地的 `catalog_versions.doc_kind = 'beta_headers'`（`DocKind::BetaHeaders`）；P1 `JobScheduler` 与 `job_runs`；`UrlPolicy`；参考源 `litellm/anthropic_beta_headers_manager.py` 与 `litellm/anthropic_beta_headers_config.json`（内置文档，非 enterprise）。
- Produces（新增）：`beta_headers::{Catalog, parse(&[u8]) -> Result<Catalog, CatalogIssue>, resolve(&Catalog, provider: &str, header: &str) -> Placement::{Header, Body, Strip, Mapped(String)}}`；`BetaHeadersRefreshJob`（按 `interval_hours` 拉取远程 URL，内容哈希变化且通过校验才激活新版本，未配置不运行，完整性失败或拉取失败回退 last-good 再回退内置文档，离线模式或本地开关只用内置）；`POST /admin/v1/catalogs/anthropic-beta-headers/reload`（立即拉取并激活，经 `config_revision` 传播到全部实例）、`PUT/DELETE .../schedule`、`GET .../schedule/status`（`last_run` 与 `next_run` 取自 `job_runs`，全局一致）；RBAC：platform_admin，status 允许 platform_viewer；与 `store_model_in_db` 无关。
- [x] **Step 1: 写失败测试**：`domain::beta_headers::resolve_table_per_provider_for_header_body_strip_and_mapped`、`parse_rejects_unknown_placement_and_oversized_documents`、`app::platform::beta_headers::integrity_failure_keeps_the_last_good_version`（改坏版本：激活未通过校验的文档必须失败）、`unchanged_hash_does_not_activate_a_new_version`、`price_catalog_and_beta_catalog_have_independent_active_versions`、`activation_reaches_all_instances_via_config_revision_without_force_reload_polling`、`status_last_and_next_run_come_from_job_runs_and_agree_across_instances`、`remote_fetch_goes_through_url_policy_with_a_size_limit`、`unconfigured_schedule_never_runs_the_job`、`adapters_use_the_active_version_without_restart`、`reload_requires_platform_admin_and_status_allows_viewer`。
- [x] **Step 2: CP 红灯。**
- [ ] **Step 3: 实现。**
- [ ] **Step 4: 过滤测试** 与 P3、P5 的 Anthropic 适配器回归。
- [x] **Step 5: 提交** `feat(catalog): versioned anthropic beta header catalog with refresh job`。

### Task 52: UI 插件系统（§8.23.21）

**Files:**
- Create: `crates/domain/src/platform/ui_plugin.rs`、`crates/app/src/platform/ui_plugins.rs`、`crates/infra-postgres/src/ui_plugins.rs`、`crates/api-http/src/ui_plugins.rs`、`crates/api-http/src/admin/ui_plugins.rs`
- Test: `tests/test_suite/suite/domain/ui_plugin.rs`、`suite/app/platform/ui_plugins.rs`

**Interfaces:**
- Consumes: `SubkeyPurpose::UiPluginToken`（已存在）与 `KeyRing` 子密钥派生；`infra_http::UrlPolicy::with_allowed`；参考源 `P/plugin_routes.py`（非 enterprise，只读）。
- Produces（新增）：`ui_plugin::{strip_request_headers(&[Header], custom_key_headers) -> Vec<Header>, rewrite_response(&mut Response)}`（请求头剥离 host、connection、transfer-encoding、te、trailers、upgrade、cookie、全部 LiteLLM 凭证头与配置的自定义 key 头，并额外剥离 `x-mcp-auth`、`x-mcp-servers`、`x-mcp-access-groups`；响应剥离 `content-encoding`、`transfer-encoding`、`content-length`、`set-cookie`，强制 `content-security-policy: sandbox` 与 `x-content-type-options: nosniff`）；`GET /api/plugins`（任何已登录主体，返回 `{name, display_name, url}` 不含 plugin_key）、`GET /api/plugins/auth-token?plugin_name=`（AEAD 令牌，字段 `{plugin, user_id, user_role, exp}`，30 s 有效，子密钥用途 `UiPluginToken`，令牌绑定插件名）、`POST /api/plugins/verify-token`（插件以 plugin_key 鉴权后校验）、`ANY /plugin-proxy/{plugin}/{path}`（只允许 platform_admin，viewer 返回 403，角色检查先于插件查找；目标 `url.rstrip('/') + '/' + path` 原样追加查询串；`plugin_key` 非空时加 `Authorization: Bearer`，`x-litellm-user-id`、`x-litellm-user-role` 非空时加；不跟随重定向，连接或传输异常返回 502 且**响应体不含插件 URL**并记审计；出站经 `UrlPolicy`，指向内网须 platform_admin 显式放行）；`ui_plugins` 只允许全局插件由 platform_admin 管理，`url` 的 origin 与 console origin 相同则拒绝保存；旧 Fernet 令牌格式不兼容记入附录 A。
- [x] **Step 1: 写失败测试**：`domain::ui_plugin::strip_list_covers_every_gateway_credential_header_and_x_mcp_headers`、`response_security_headers_override_the_plugins_own`；`app::platform::ui_plugins::viewer_gets_403_before_the_plugin_is_looked_up`（改坏版本：先查插件必须失败）、`plugin_key_is_injected_only_when_set_and_user_headers_only_when_non_empty`、`redirect_is_not_followed_and_502_body_has_no_plugin_url_and_an_audit_row_is_written`、`private_plugin_url_needs_explicit_platform_admin_allow`、`token_expires_after_30s_and_is_bound_to_the_plugin_name`（插件 A 的令牌在插件 B 的 verify 失败）、`verify_requires_the_plugin_key`、`plugin_key_never_appears_in_api_responses_logs_or_debug`、`path_with_dot_segments_is_normalised_or_rejected`、`same_origin_as_console_is_rejected_at_write`、`proxy_request_and_response_bodies_have_size_caps`、`only_global_plugins_exist`
- [x] **Step 2: CP 红灯。**
- [ ] **Step 3: 实现。**
- [ ] **Step 4: 过滤测试。**
- [x] **Step 5: 提交** `feat(platform): ui plugin proxy with aead tokens`。

### Task 52b: compliance（§8.23.22）

**Files:**
- Create: `crates/domain/src/platform/compliance.rs`、`crates/app/src/platform/compliance.rs`、`crates/api-http/src/admin/compliance.rs`、`crates/api-http/src/inference/compliance.rs`
- Test: `tests/test_suite/suite/domain/compliance.rs`、`suite/app/platform/compliance.rs`

**Interfaces:**
- Consumes: P8 的 guardrail 结果记录（`GuardrailInformation` 形态，Step 1 核对其字段名）；参考源 `P/compliance_checks.py`、`litellm/types/utils.py:3553-3555`（非 enterprise，只读）。
- Produces（新增）：`domain::compliance::{eu_ai_act(&Input) -> Report, gdpr(&Input) -> Report, ran_in_pre_call(mode) -> bool}`（规则逐条移植含死状态与保守模式判据：介入状态 ∈ {`guardrail_intervened`, `failed`, `blocked`}，后两者永不命中但 golden 须保留）；`POST /compliance/eu-ai-act`、`/compliance/gdpr`（任何持 key 的调用者，无状态不访问 DB）；`GET /admin/v1/compliance/{regulation}?request_id=`（从 `spend_events` 与 guardrail 记录重建输入，RBAC 同 spend 明细）。
- [x] **Step 1: 写失败测试**：`domain::compliance::eu_ai_act_three_checks_golden`、`gdpr_three_checks_golden`、`mode_judgement_table_incl_default_tags_and_non_pre_call_values`、`dead_statuses_failed_and_blocked_never_match_but_the_golden_is_kept`、`compliant_is_the_and_of_all_checks`；`compliance_admin_endpoint_rebuilds_input_from_the_callers_visible_spend_only`（跨租户）、`compliance_endpoints_are_stateless_and_touch_no_database`。
- [x] **Step 2: CP 红灯。**
- [ ] **Step 3: 实现。**
- [ ] **Step 4: 过滤测试。**
- [x] **Step 5: 提交** `feat(platform): compliance checks over guardrail records`。


### Task 53: Claude Code 网关遥测端点、traces 的 410、不适用项登记（§8.23.12、§8.23.13、§8.23.24、§16.1 #2 至 #5，OD-3、OD-4、OD-5）

**Files:**
- Create: `crates/api-http/src/claude_code_gateway.rs`；Modify: `crates/api-http/src/inference.rs`（trackb 真实文件，P4 若已拆为目录则为 `inference/mod.rs`）
- Test: `tests/test_suite/suite/api_http/claude_code_gateway.rs`、`suite/p9_not_applicable.rs`

**Interfaces:**
- Consumes: P3 的 `/v1/messages`、`/v1/messages/count_tokens`、`/v1/models` 处理器；P7 Task 25 至 27 的授权服务器处理器（`/oauth/device_authorization`、`/token`、`/revoke`、`/.well-known/oauth-authorization-server`）。
- Produces（新增，OD-4 与 OD-5 按推荐值执行）：`POST /v1/traces`、`POST /v1/logs` 返回 410（提示直接发往用户自有 OTel 后端）；`POST /claude_code_gateway/v1/{traces,logs,metrics}` 返回 200 并丢弃请求体（需 key 鉴权，请求体上限 4 MiB，不读入内存超过上限）；`/claude_code_gateway` 前缀下的 `/.well-known/oauth-authorization-server`、`/oauth/device_authorization`、`/oauth/token`、`/oauth/revoke` 别名到 P7 的授权服务器处理器，`/claude_code_gateway/v1/messages`、`/v1/messages/count_tokens`、`/v1/models` 别名到 P3 同名处理器（同一认证、准入与计费，不复制管道），`/claude_code_gateway/managed/settings` 不实现（设计未定义语义，附录 A 保持"待核实"）；`GET /v1/traces*` 读取路由与内置基础 trace 浏览见 Task 53b（OD-5）；按 §16.1 #2 至 #4，Telemetry、Lens、Moyai 记"不适用"：不注册 `/telemetry/*`、`/lens*`、`/moyai/connect/*`，不建 `telemetry_reports`、`connected_apps`、`connected_app_nonces` 表，不注册对应任务；cursor 三条路由按 P4 OD-2 保持"待核实"，本计划无对应任务。
- [x] **Step 1: 写失败测试**：`traces_and_logs_ingest_return_410`、`claude_code_gateway_telemetry_posts_are_200_discard_with_a_valid_key_and_401_without`、`telemetry_body_over_4mib_is_413_and_never_buffered_beyond_the_cap`、`gateway_aliases_use_the_same_auth_admission_and_billing_as_the_canonical_routes`（一次 `/claude_code_gateway/v1/messages` 产生与 `/v1/messages` 同形的 operation 与 UsageEvent）、`oauth_aliases_reach_the_p7_authorization_server_and_issue_nothing_themselves`、`managed_settings_route_is_not_registered`；`p9_not_applicable::telemetry_lens_and_moyai_have_no_routes_tables_or_jobs`（扫描路由表、`schema.sql`、任务注册）、`cursor_routes_are_not_registered`。
- [x] **Step 2: CP 红灯。**
- [ ] **Step 3: 实现。**
- [ ] **Step 4: 过滤测试。**
- [x] **Step 5: 提交** `feat(platform): claude code gateway telemetry endpoints and not applicable registrations`。

---

### Task 53b: 内置基础 trace 读取路由（§8.23.13 trace 读取、§16.1 #5，路线图 P9 节"agent traces 与内置基础 trace 浏览"，OD-5）

**Files:**
- Create: `crates/domain/src/platform/traces.rs`、`crates/app/src/platform/traces/{mod.rs, service.rs}`、`crates/api-http/src/inference/traces.rs`；Modify: `crates/ports/src/platform.rs`（`TraceReadRepo`）
- Test: `tests/test_suite/suite/domain/traces.rs`、`suite/app/platform/traces.rs`

**Interfaces:**
- Consumes: `ports::cache::RetentionSource`（P3 Task 45b，真实实现来自 Task 4，读取窗口不得超过保留期）；`KeyScope`、`Role`；P10 的 `request_logs`（设计 §8.26.2，P10 落地，本任务不建表）。
- Produces（新增）：路径对等旧系统读取面：`GET /v1/traces`（默认最近 24 h）、`GET /v1/traces/agents`、`GET /v1/traces/{trace_id}`、`GET /v1/traces/{trace_id}/spans/{span_id}`、`.../error`，数据来自请求日志按 `trace_id` 或 session 聚合的 agent span 摘要；`domain::platform::traces::{scope_of(role, user, readable_teams) -> TraceScope::{All, Owned { user_id, team_ids }}（platform_admin 与 platform_viewer 为 All，其余为 Owned，只含自己与可读 team）, window(requested, retention) -> Window（游标分页，上限页大小，起点不早于保留期）}`；`ports::platform::TraceReadRepo`：**PG 实现随 P10 的请求日志落地**，在其落地前生产装配使用 `NotConfiguredTraceRepo`，读取路由返回 501 `traces_not_configured`（对等旧"未配置返回 501"）；`POST /v1/traces/query` 与 `GET /v1/traces/query/help` 的查询语言设计未定义（旧为 Lens 执行的 ClickHouse SQL，Lens 不适用），本任务只注册为 501 `query_language_not_defined`，待设计方补写（OD-5）；span 摘要不含正文，请求日志 `body_mode = none` 时不出现任何正文属性；旧"要求 master key 的死参数"不再要求。
- [x] **Step 1: 写失败测试**：`domain::traces::platform_roles_read_all_others_read_owned_only`、`owned_scope_includes_readable_teams_and_never_other_users_traces`、`window_never_reaches_before_the_retention_and_defaults_to_24h`、`page_size_and_cursor_are_bounded`；`app::platform::traces::unconfigured_repo_answers_501_traces_not_configured`、`foreign_trace_id_is_404_for_an_owned_scope_caller`（跨租户与跨用户）、`span_summaries_carry_no_request_or_response_body`、`query_and_help_routes_answer_501_query_language_not_defined`、`trace_reads_require_a_valid_key_and_never_use_a_master_key_param`。PG 支撑的用例（`infra_postgres::traces::*`）由 P10 计划随请求日志落地后补。
- [x] **Step 2: CP 红灯。**
- [ ] **Step 3: 实现。**
- [ ] **Step 4: 过滤测试** `domain::traces:: app::platform::traces::`。
- [x] **Step 5: 提交** `feat(platform): read-only agent trace routes over a trace read port`。


## Part J：装配、跨功能回归与收尾

### Task 54: 服务端装配：配置段、任务、消费者、插件顺序与停机（§8.12、§8.16 的 P9 任务行、§4.1，D17）

**Files:**
- Modify: `crates/server/src/{startup.rs, config.rs, p9_wiring.rs（新建，装配集中在此）}`（trackb 的 server 只有 `startup.rs`、`config.rs`、`hot_reload.rs` 等，没有 `roles.rs`，`Role` 在 `ports::ops`，按 role 挂载沿用 `startup.rs` 现有分支，Step 1 核对）、`crates/app/src/inference/services.rs`（`PipelineServices` 字段装配）、`crates/api-http/src/lib.rs`（路由按 role 挂载）、`config/litellm.example.toml`
- Test: `tests/test_suite/suite/server/p9_wiring.rs`

**Interfaces:**
- Consumes: 本计划全部任务；P3 的 `server/startup.rs` 启动顺序；P8 Task 70 的消费者注册机制；P4 Task 27 与 P7 Task 40 的装配先例。
- Produces（新增）：引导配置新段（`deny_unknown_fields`，错误只报键路径，退出码 2）：`[prompts]`（模板指令数与输出上限、同步间隔、按需拉取上限）、`[sandbox_harness]`（会话 TTL、心跳超时、SSE 断线是否中断）、`[rag]`（`pdf_buffer_limit`）、`[smart_routing]`（embedding 任务、分类器默认超时、状态 TTL）、`[router]`（`queue_max_len`、每 principal 上限）、`[a2a]`（默认超时、card 与 SSE 大小上限）、`[compression]`、`[cache.semantic]`、`[cache.object]`、`[public_catalog]`（远程 URL、限流）、`[ui_plugins]`；后台任务注册（只由 admin 或 all 角色选主执行）：`prompt_external_sync`、`router_profile_embeddings`、`harness_reaper`、`shadow_eval_close`（到期或预算耗尽 leg 的收尾，对等"shadow eval 收尾"）、`beta_headers_refresh`、`platform_retention`；内部消费者注册：`SmartRollupConsumer`、`ShadowEvalConsumer`、`HarnessKeyRevocationConsumer`；插件链顺序（固定且有用例）：prompt 展开（不是插件，在 freeze 内）-> 策略与 guardrail（P8）-> `compression_interception` -> `litellm_skills` -> `code_interpreter_interception` -> `autorouter_baseline`；路由按 role 挂载（数据面：skills、memory、workflows、search、rag、decisions、a2a、harness、公共目录；admin：全部 `/admin/v1/*` 新资源）；停机：SIGTERM 排空 harness SSE turn（中断并结算）、A2A 流、优先级队列成员移除、同步中的外部源拉取；就绪不依赖外部源与 runner 可达性（runner 不可用只让 harness 与 code_exec 返回 503）；`TraceReadRepo` 的生产装配使用 Task 53b 的 `NotConfiguredTraceRepo`（P10 落地 PG 实现后替换），指标只用封闭标签集：`litellm_smart_route_total{router_type,cause}`、`litellm_subcall_total{origin,outcome}`、`litellm_policy_resolution_total{outcome}`、`litellm_harness_sessions{state}`（与 P8 Task 34 的名称映射并集合并，租户可控文本不得成为标签值）。
- [x] **Step 1: 写失败测试**：`unknown_p9_config_keys_exit_2_with_the_key_path_only`、`p9_jobs_register_only_on_admin_or_all_roles_and_run_on_the_leader`、`consumers_register_under_the_p8_mechanism_and_survive_leader_change`、`plugin_chain_order_is_fixed_as_specified`（改坏版本：交换 guardrail 与 compression 必须失败）、`data_plane_role_mounts_data_routes_and_not_admin_routes`、`readiness_does_not_depend_on_external_prompt_sources_runner_or_a2a_agents`、`runner_unavailable_returns_503_for_harness_and_code_exec_only`、`sigterm_interrupts_harness_turns_and_settles_partial_evidence_and_drains_a2a_streams`、`new_metrics_use_closed_label_sets_and_no_tenant_text`、`check_config_rejects_semantic_cache_without_threshold_milli`、`startup_order_is_unchanged_by_p9`（§8.12 顺序回归）。
- [x] **Step 2: CP 红灯。**
- [ ] **Step 3: 实现。**
- [ ] **Step 4: `cargo build --profile release-fast -p litellm-server` 一次，过滤测试** `server::p9_wiring::`。
- [x] **Step 5: 提交** `feat(server): wire platform features, jobs, consumers and plugin order`。
- **装配须知（E-P9T15，取回范围）**：`DocumentFetcher` 的装配只做一件事，把平台放行名单交给 `HttpDocumentFetcher::new`；组织请求的取回由 `FetchScope::Org` 在取回端结构性地限定为 `UrlPolicy::public_only()`，装配无法放宽。OCR 路由、decisions 端点与以后所有取回调用方都必须传入 `FetchScope`（无默认值）。

### Task 55: 跨功能安全与成本口径回归（Review Focus 汇总，§8.23 通用约定、§8.24.8 子调用计费）

**Files:**
- Create: `tests/test_suite/suite/p9_regression/{tenant_isolation.rs, secret_canaries.rs, subcall_cost.rs, cancel_matrix.rs, resource_caps.rs}`、`tests/test_suite/src/canary.rs`
- Test: 同上（本任务只加测试与必要的小修，修复发现的缺陷在所属任务的文件内以单独提交完成）

**Interfaces:**
- Consumes: 本计划全部任务的真实实现。
- Produces: 五组跨任务回归：① 租户隔离矩阵：两个组织使用相同的名称、id 形态与 session id，对 prompts、policies、skills、memory、vector store、search tools、agents、workflows、路由器会话状态与 Redis 键空间逐一断言互不可见、互不影响；② 秘密金丝雀：在 credential、`static_headers`、plugin_key、kill switch 密钥、会话回调 key、外部源令牌、runner 请求令牌中放入唯一金丝雀串，跑完整条 P9 端到端后扫描日志、span、审计、outbox、`event_payloads`、指标、错误体、`Debug` 输出，不得命中；③ 子调用成本口径：对每种子调用（分类器、路由与缓存与 compaction embedding、RAG 的 embedding 与 search 与 rerank、shadow 与 judge、policy assist、harness、skills 循环、sandbox 执行）断言产生独立 operation 与 UsageEvent（`role` 与 `origin` 正确）、`requests` 只计 `origin = user`、硬预算拒绝路径、请求级聚合总额等于事件之和；④ 取消与断线矩阵：客户端断线、父请求取消、runner 失联、SIGTERM 在每种长操作（harness turn、A2A 流、RAG ingest、分类器子调用、优先级队列等待）中的行为与结算；⑤ 资源上限矩阵：本计划每个具名上限（zip、PDF、上传、skills 数量、公开索引、队列、并发 16、会话数、上下文字节、事件体等）超限时的错误码与"不静默截断"。
- [x] **Step 1: 写失败测试**：`tenant_isolation::matrix_covers_every_p9_store_and_redis_keyspace`、`secret_canaries::no_canary_appears_in_any_sink_after_the_full_p9_flow`、`subcall_cost::every_subcall_kind_has_its_own_operation_origin_role_and_a_budget_denial_path`、`subcall_cost::request_level_aggregate_equals_the_sum_of_events_for_rag_agent_and_smart_routed_requests`、`cancel_matrix::every_long_operation_settles_partial_evidence_on_disconnect_and_sigterm`、`resource_caps::every_named_cap_rejects_explicitly_and_never_truncates_silently`。
- [x] **Step 2: CP 红灯**（缺失的用例入口会导致编译失败）。
- [ ] **Step 3: 补齐缺失的测试支架与必要修复。**
- [ ] **Step 4: 过滤测试** `p9_regression::`。
- [x] **Step 5: 提交** `test(platform): cross feature tenant isolation, canary, subcall cost and cap regressions`。

### Task 56: ADR、设计与路线图回写、附录状态、live 登记、阶段收尾验证

**Files:**
- Create: `docs/adrs/adr_<N>_platform_subcalls_and_attached_execution.md`、`docs/adrs/adr_<N+1>_platform_state_keys_are_org_scoped.md`、`docs/adrs/adr_<N+2>_semantic_cache_semantics.md`（`N` 取回写后目录最大编号加一，含 P8 与 P7 在本阶段前后写入的编号）
- Modify: `docs/superpowers/specs/2026-10-31-rust-rewrite-design.md`（§6.4 `UsageOrigin`、§8.23 与 §8.24 各 [实现期回写]、附录 A.2 平台域各行状态与 A.3.9、A.3.4、A.3.6、A.3.3.1 的 D-S1、max_iterations_limiter）、`docs/superpowers/plans/2026-11-01-rust-rewrite-roadmap.md`（P9 状态与"live 验收欠账登记"）、`docs/superpowers/live-acceptance-register.md`
- Test: 无新增，跑阶段收尾验证

**Interfaces:**
- Consumes: 全部任务结论与 Task 0 的顺延表。
- Produces: 本计划 D1 至 D18、E-7 至 E-9 与 OD 的最终处置回写设计（标 **[设计方决定]** 并附日期）；附录 A 中只把本阶段已被 test_suite 用例验收的行改为"已验收"，`live` 依赖的行保持"实现中"，"不适用"行写明理由（Telemetry、Lens、Moyai、ROI、`/lazy/warm`、`/log-event` 与本阶段列出的行为修正：`max_budget = None`、优先级队列 429、skills 只支持 Anthropic 格式注入、旧 Fernet 令牌不兼容、`/.well-known/agent-skills` 由新路径取代）；live 欠账总表追加本计划的 skip 用例名全集。
- [ ] **Step 1: 写 ADR 与回写**：每条回写与代码一致，设计、计划、代码三者一致才可合并（全局流程约束）。
- [ ] **Step 2: 阶段收尾验证（只在此处各一次）**：`cargo fmt --all -- --check`、`cargo clippy --profile release-fast --workspace --all-targets -- -D warnings`、`xtask sqlx-prepare --check`、`xtask zero-python`、`xtask deps`、`cargo build --profile release-fast --workspace`、`cargo test --profile release-fast --test test_suite`、`cargo llvm-cov` 对 `litellm-domain` 行覆盖率 100% 与新增 app 模块达到 CLAUDE.md 要求。
- [ ] **Step 3: 列出被跳过的 live 用例全集**，逐条核对已写入欠账表。
- [ ] **Step 3b: 台账回填与 parity 退出项**：回填 `docs/parity/ledger.toml` 本阶段对应的附录 A 行（状态与 test id，凡仍依赖 live 的行保持"实现中"并登记欠账），运行 `xtask parity --profile rc`，退出码 0。本步依赖 P12 Task 5 的工具层（`xtask parity`）已落地，工具层未就绪时本步写作"工具层落地后补做"，不阻塞阶段代码退出。阶段退出条件含本步（或其顺延记录）。
- [ ] **Step 4: 编译次数自查**：报告本阶段全量编译次数（目标为阶段 4 一次加提交前一次），超出时说明原因。
- [ ] **Step 5: 提交** `docs(platform): record p9 decisions, appendix status and live debts`（设计、路线图、登记表可拆为同一提交内的三个文件）。

---

## 与 P3、P4、P5、P6、P7、P8、P10 的接口点

| 对方 | P9 依赖或提供的事项 | 位置 |
|---|---|---|
| P3 | 依赖 Task 45b 已落地的缓存保留期上限（`cache_ttl` 与 `RetentionSource`，语义缓存与各 Redis 状态复用同一规则）；依赖 `CallPipeline`、`PluginChain`、`ResponseCache`、`Router` 的既有符号 | Task 35、36、5、8、44 |
| P4 | 依赖 Task 12 `ManagedResourceService`（RAG 写 vector store）、Task 14 vector stores 与 rerank 端口、Task 15 skills 托管（本地与托管分流）、Task 23 `AttachedPlan`（分类器、embedding、compaction、RAG 附属）、Task 24 透传注册（三条 systemone）；P9 接收 OD-3 移交的 decisions 与 SystemOne 桥接，cursor 三条路由不接收（OD-3） | Task 14、15、17、33、34、44 |
| P5 | 依赖 Task 4 免费额度、Task 5 覆盖价键（sandbox 价格同法）、Task 17 `SearchProvider`、Task 40 agent 桥接适配器、Task 41 与 42 的 search 适配器；P9 提供 `/v1/search` 路由、`search_tools` 资源与 grants | Task 20、30、32 |
| P6 | 依赖 `Gate::{check_write, runtime}`、limits 执行点（`auto_router:<cap>`）、管理面骨架、OIDC 登录后处理（verified subject）、JWKS 与 JWT 校验；P6 Task 30 已接线 `PriorityReservation` | Task 7、8、11、13、31、44b、48 |
| P7 | 依赖 `sandbox-runner`（Task 33 至 36）、`ports::sandbox`（Task 7）、tool bridge 同请求 part 机制（Task 37）、`EmbeddingIndex`（Task 24，相似度下沉）、授权服务器处理器（Task 25 至 27，`/claude_code_gateway` 别名）；P9 追加 `access_groups.agent_id`、`grants.agent_id`、runner 的 harness 工作负载与 e2b、opensandbox 后端、`api_keys.kind = sandbox_session` 的签发 | Task 2、21、23、24、26、53 |
| P8 | 依赖 `PolicySource`、`GuardrailResolver`、`GuardrailPlugin`、`ModelCaller`、`InternalConsumer`（`SmartRollupConsumer`、`ShadowEvalConsumer`、`HarnessKeyRevocationConsumer` 是它的第 3 至 5 个消费者）、`event_payloads` 与 `logging_policy`、CEL 估算与沙箱求值器；P9 提供 `SnapshotPolicySource` 与 `PipelineExecutor`，`litellm_provider_remaining_budget_metric` 的发射点（P8 推迟项，随 provider 预算路由在 Task 47 提供名称登记） | Task 5、10、11、12、41、45、46 |
| P10 | P10 的"导出产物清理"不重复本阶段 `platform_retention` 已清理的表；`team`、`key` 编辑用例写 `allowed_prompts`、`allowed_search_tools`、`allowed_harnesses`、`policies` 列时同事务 bump 组织 revision 并走 `Gate::check_write`；`/ui/v1/config`、`TraceReadRepo` 的 PG 实现（Task 53b 的端口，消费 `request_logs`）、`RetentionPolicy`（消费 Task 1 加的两列与 Task 4 提供的 `RetentionSource` 实现，不重复定义）、`blobs` 的 UI logo 复用、`cache/*`、fallback 管理由 P10 实现 | Task 16、45、50、53 |

## 开放决策

下列事项设计没有明确判据，计划不自行发明。每项给出推荐，**所涉任务按推荐值执行**，设计方可随时否决，否决后只改对应任务，Task 56 把最终处置回写设计并标 **[设计方决定]**。起草与匹配性审查时尚无控制方裁定，标 **[待设计方决定]**，其中 OD-10 标 **[待用户确认]**（默认按保守执行）。E-7 至 E-9 设计已有判据，是设计勘误而不是开放决策，表中保留行号以便追溯。孤儿项（OD-3、OD-4 中无阶段承接的路由）在对照表标"孤儿，等设计方指定阶段"。

| # | 事项 | 影响任务 | 推荐与理由 |
|---|---|---|---|
| OD-1 **[待设计方决定]** | 语义缓存的语义。设计 §8.5 与 A.3.4 只列三个后端，没有写相似度阈值、命名空间、embedding 模型来源、条目内容、后端数据结构与容量 | 36 | 推荐：阈值必填且存 `CachePolicy.semantic.threshold_milli`（缺省不启用）；命名空间为 team 加 requested group 加路由配置版本加插件策略版本加规范化控制项摘要，匹配只在同一命名空间内；embedding 经附属 operation（`CacheEmbedding`）；条目值用 team DEK 加密，向量明文不含正文；Redis 后端不依赖搜索模块（有界集合加进程内 top_k，每命名空间默认 1000 条）；命中与精确缓存同一套逐次授权复核。理由：缓存投毒与跨租户命中是最大风险，宁可降低命中率；本机 Redis 不能假设有搜索模块 |
| OD-2 **[待设计方决定]** | 对象存储缓存（s3、gcs、azure-blob）的键布局与过期机制，设计只列后端名 | 37 | 推荐：实现 `CacheStore`，对象键 `cache/<team>/<digest_hex>`，元数据存 `stored_at_ms` 与 `ttl_s`，读取时检查 TTL 为权威，生命周期规则由部署侧配置，值由 app 层加密。理由：与 L2 同一接口，不引入第二套授权与加密路径 |
| OD-3 **[待设计方决定]** | cursor 三条路由（`/cursor/chat/completions`、`/cursor/models`、`/cursor/v1/models`）的语义。P4 OD-2 已推迟，设计 §8.18 与 §8.23 均无条文，路线图未把它们明确归给 P9 | 无任务 | 推荐：设计方补写一节（依据参考源 `response_api_endpoints/endpoints.py` 的 cursor 处理）后单独立项，附录 A 保持"待核实"。理由：不得自行发明协议行为。Task 53 只断言它们未注册。**孤儿**：无阶段承接，登记为"设计方补写后单独立项"，对照表标"孤儿，等设计方指定阶段" |
| OD-4 **[待设计方决定]** | A.2-g12 Claude Code 网关的非遥测路由：四条 oauth 路由、`v1/messages`、`v1/messages/count_tokens`、`v1/models` 的前缀语义与 `managed/settings` 的内容，设计只写了 oauth 由 §8.10.12 承接与遥测三条 | 53 | 推荐：oauth 四条与三条推理路由作为 `/claude_code_gateway` 前缀下对同名处理器的别名（同一认证、准入、计费），`managed/settings` 不实现、附录 A 保持"待核实"。理由：别名没有新语义，`managed/settings` 的内容没有条文。**孤儿**：`managed/settings` 无阶段承接，登记为"设计方补写后单独立项"，对照表标"孤儿，等设计方指定阶段" |
| OD-5 **[待设计方决定]** | agent traces 读取路由与内置基础 trace 浏览的数据源与查询语言。路线图 P9 节把"agent traces 与内置基础 trace 浏览"归 P9，但数据源是 P10 的请求日志，`POST /v1/traces/query` 的查询语言设计未定义（旧为 Lens 执行的 ClickHouse SQL，Lens 不适用） | 53b | 推荐：P9 交付只读路由、scope（admin 视图全部、其余自己与可读 team）、分页与保留期规则和 `TraceReadRepo` 端口，PG 实现随 P10 请求日志落地（落地前 501 `traces_not_configured`），query 与 help 路由注册为 501 待设计方补写查询语言。理由：路线图归属不变，数据源晚于 P9，不发明查询语言。P10 计划需消费 `TraceReadRepo` 并补 PG 用例 |
| OD-6 **[待设计方决定]** | 路由器组的表示。§8.24.1 写 `model_groups.kind` 取 `standard` 或 `smart_router`，§9 写 `kind`（exact、wildcard）加 `router_profile_id`，已落地 DDL 的 `kind` 只有 `exact`、`wildcard` | 3、38 | 推荐：`kind` 扩为 `('exact','wildcard','smart_router')`，加 `router_profile_id` 与双向 CHECK。理由：§8.24.1 与已落地的 `kind` 取值兼容，一个列决定类型，没有 `standard` 与 `exact` 的同义并存 |
| E-7 **[设计勘误回写]** | §8.23.2 已明确写 policy template 的 enrich 与 suggest 计费 `origin = policy_template_assist`，只是 §6.4 与 §8.24.8 的 `UsageOrigin` 枚举漏写该值 | 4、13b | 勘误：新增 `UsageOrigin::PolicyTemplateAssist` 并在 §6.4 与 §8.24.8 补列，Task 56 回写，不是开放决策 |
| E-8 **[设计勘误回写]** | §8.23.1 已明确写 UsageEvent 记录渲染时的 `prompt_version_id + content_hash`，只是 `spend_events` 与 §9 漏写落点 | 8 | 勘误：记入已有 `controls_used jsonb` 元素 `{"control":"prompt","version_id","content_hash"}`，§9 补注，Task 56 回写，不是开放决策 |
| E-9 **[设计勘误回写]** | §8.23.2 写直接挂载是授权特性 `policy_direct_attachment`，而 §8.17.4 表 A 与 P6（trackc）真实 `FeatureId` 的名字是 `scoped_policies`（`ScopedPolicies`） | 11、13 | 勘误：§8.23.2 改用 `scoped_policies`，Task 56 回写，不是开放决策 |
| OD-10 **[待用户确认]** | 用户 2026-11-05 的裁定把"缓存 TTL 取缓存 TTL、组织请求日志保留期、team 的 body_retention_days 的最小值，保留期为 0 即不缓存"只落在响应缓存。P9 新增的 Redis 含正文状态（压缩原文、语义缓存条目、会话分类状态、adaptive 反馈、shadow 暂存）设计没有说 | 35、36、41b、42、46 | 推荐（待用户确认，**默认按保守执行，即含正文状态也受三者最小值约束**）：同一规则适用于全部含正文的 Redis 状态，保留期为 0 时功能退化（不压缩、不写语义缓存、无会话状态、跳过 adaptive 反馈、shadow 计 `withheld`）而不是报错。理由：只缩短不延长，保留期语义一致，且不会因合规设置让请求失败。用户若否决，只改这五个任务对 `RetentionCap` 的调用 |
| OD-11 **[待设计方决定]** | adaptive router 的 `min_quality_tier` 过滤后没有合格模型时的行为，设计没写 | 42 | 推荐：配置了 `default_model` 则用它并记 `cause = no_qualifying_model`，否则走路由器组自身的 fallback，仍无则 403 `smart_route_target_forbidden`。理由：与其他 strategy 的"无可用 tier"规则一致 |
| OD-12 **[待设计方决定]** | dotprompt 的角色切分按渲染后文本行首的 `System:`、`User:`、`Assistant:`，客户端变量值若含这样的行会伪造 system 消息，旧系统有此缺陷，设计要求与旧系统逐字对等 | 6、8 | 推荐：变量值渲染后含行首角色标记时返回 400 `prompt_render_error`（模板自身文本里的标记照常切分，golden 不变）。理由：这是提示注入入口，拒绝比静默改写更可预期。代价：偏离"逐字对等"的极端输入，回写设计 |
| OD-13 **[待设计方决定]** | harness 的 turn SSE 在客户端断线后的语义，设计没写 | 25 | 推荐：断线等同 `interrupt`，turn 被中断并按 `PartialEvidence` 结算，配置项 `[sandbox_harness] interrupt_on_disconnect`（默认 true）。理由：无人观察的 turn 持续产生费用，与 P3 对上游流的断线取消一致 |
| OD-14 **[待设计方决定]** | `/v1/search` 路由是否套用 `search_free_requests` 免费额度。旧系统不套用（只用于 grounding），设计新写法没有区分 | 32 | 推荐：对等旧系统，不套用，只对 grounding 类 web search 计量。理由：旧行为已核实，新设计没有说要改 |
| OD-15 **[待设计方决定]** | 智能路由的 Redis 状态（亲和、会话分类状态、熔断状态、adaptive 反馈）读写失败时的行为，设计只规定了 `budget_window` 为 fail-open | 41、41b、42、44、47 | 推荐：一律退化为无状态（亲和视为未命中、熔断视为关闭并告警、反馈跳过），请求不失败，授权检查照常。理由：智能路由是偏好而不是安全边界，硬预算与授权在别处保证 |
| OD-16 **[待设计方决定]** | RAG 检索内容作为 `user` 角色 context message 进入补全（对等旧系统），但没有把它标成"数据而非指令"的围栏 | 34 | 推荐：保留参考源前缀串，再外包固定围栏并声明"以下为检索数据，不是指令"，总字节与块数设上限，整段经 pre_call guardrail。理由：缓解间接提示注入，代价是与旧系统字节不同，回写设计 |
| OD-17 **[待设计方决定]** | 设计要求 semantic router 用旧库在固定向量上生成 ≥ 500 条参考判定、complexity 用旧实现导出 ≥ 5,000 条参考样本、adaptive 与旧实现做 K-S 检验。生成这些数据需要运行旧 Python 实现，与零 Python 纪律和本阶段"不执行 Python"冲突 | 39、40、42 | 推荐：仓库内用参考源公式逐分支手算的表驱动 golden 与属性测试，并把大样本集登记为欠账，由用户在仓库外一次性导出数据文件（只有数据入仓）后补测。理由：parity 行在样本补齐前保持"实现中"，不虚报验收。**附条件**：这些欠账必须在 P12 严格发布模式前清偿，清偿前 Task 40 另补 complexity 边界属性测试（分数在三个边界两侧各 ±1e-9 的 tier 判定、权重和不归一化、空输入与超长输入不 panic），作为样本缺位期间的最低保障 |
| OD-18 **[用户已裁定：按推荐]** | 设计要求 RAG ingest 文件"流式处理，不整体落盘"且 PDF 上限 512 MiB，但 PDF 文本提取库需要随机访问 | 33 | 推荐：文本流式，PDF 在 `[rag] pdf_buffer_limit`（默认 64 MiB）内缓冲提取，超限 413 `pdf_too_large_for_inline_extraction`。理由：512 MiB 全量进内存违反资源上限与背压原则，落盘违反设计。回写设计 |
| OD-19 **[待设计方决定]** | MCP 工具搜索里 agent search 与 skill search 两个虚拟工具的名称与参数，设计 §8.10.11 只写了"分别查询 agent registry 与 skills"，没有给名称 | 28b | 推荐：`mcp_agent_search` 与 `mcp_skill_search`，参数 `{query, top_k}`，与 `mcp_tool_search` 同一参数校验。理由：与既有 `mcp_tool_search` 命名同构，语义已由 §8.10.11 与 §8.23.4、§8.23.7 定义 |
| OD-20 **[待设计方决定]** | prompt 外部源清单不一致：§8.23.1 的 `source_kind` 枚举没有 `humanloop`，§3653 与 §3755 的来源清单含 humanloop | 1、9 | 推荐：按 §3653、§3755 实现 humanloop 适配器（线形态取参考源 `litellm/integrations/humanloop.py` 的行为，非 enterprise），`source_kind` 增 `humanloop`，设计 §8.23.1 勘误回写。理由：A.3.1 与 A.3.9 都把它列为 prompt 来源，丢掉会让对等行缺口。若否决则登记"不适用"并写明理由 |
| OD-21 **[待设计方决定]** | P3 Task 45b 已落地的行为：保留期源不可读（`RetentionError::Unavailable`）时 fail closed，缓存不写。P9 的真实源读配置快照，快照缺失或未就绪时会让缓存静默失效，设计没写这种退化是否可接受 | 4、36 | 推荐：保留 fail closed（保留期是合规约束，宁可不缓存也不超期），Task 4 的真实源只在快照未就绪时返回 `Unavailable` 并计数告警，P9 其他含正文状态沿用同一处置 |
| OD-22 **[待设计方决定]** | 缓存 TTL 以整秒为单位，P3 `retained_ttl` 对亚秒级保留期向下取整，结果为 0 即不写，亚秒级保留期等价于 0 | 4、36 | 推荐：接受。保留期列以天为单位（`request_log_retention_days`、`body_retention_days`），亚秒级只会出现在测试注入的源，生产路径不可达，Task 4 不为此加毫秒级 TTL |

## live 与欠账

没有任何外部服务与凭证的现实：用户不安装 Keycloak、JDK、Ollama，不装系统库，provider 付费凭据未提供。本阶段按 E-LIVE-1：协议路径用 D2 的本机可控假对端覆盖，live 用例照常编写、环境缺失时 skip 并登记，对应验收行保持"实现中"。**本机安装任何开源服务（Qdrant、Valkey 搜索模块、GitLab、真实 CLI 镜像、Docker、Kubernetes 等）都必须先问用户，默认 skip 登记欠账。**

| 欠账 | 影响任务 | 缺少的验证 | 清偿条件 |
|---|---|---|---|
| 各 prompt 外部源（gitlab、bitbucket、generic_api、langfuse、arize_phoenix、humanloop） | 9 | 真实 API 的响应形状与鉴权 | 提供账户与 token，`live::prompt_sources::*` |
| decisions provider 凭证（17 个，含 cloudflare extraction） | 15b、15c | 真实线格式与用量 | 各 provider 凭证与录制，`live::decisions_a::*`、`live::decisions_b::*` |
| 真实 CLI harness 镜像（claude、codex、opencode、pi）与上游模型 | 23 | 真实 stdin、JSONL 与审批协议 | 用户提供已构建镜像（digest）与凭证，`live::harness::<cli>` |
| e2b、opensandbox 账户 | 24 | 托管沙箱真实行为 | 凭证，`live::sandbox::{e2b, opensandbox}` |
| Docker 与 Kubernetes（runner 隔离） | 23、24 | 容器与 Pod 的真实加固 | 沿用 P7 的 G18、G19 |
| 真实 Anthropic skill 往返 | 26 | 真实 skill 注入与 code_exec | 凭证，`live::skills::real_anthropic_skill_roundtrip` |
| A2A 真实 agent（langgraph、bedrock_agentcore、databricks） | 29 | 真实 card 与 JSON-RPC 与 OAuth | 凭证，`live::a2a::*` |
| Entra 托管身份 | 31 | 真实 token 与登录登记 | 沿用 P6 的 Entra 欠账，`live::agents::entra_managed_identity` |
| 搜索厂商（18 个）与 RAG 向量后端（openai、bedrock、gemini、s3_vectors、vertex_ai） | 32、33 | 真实响应与计费 | 凭证，`live::search::*`、`live::rag::*` |
| 真实 LLM 分类器与 judge | 41、46 | 真实分类质量与 judge 输出 | 凭证，`live::smart_router::classifier_llm` |
| Qdrant、Valkey 语义缓存 | 36 | 真实向量检索 | 需用户确认后才装，`live::cache::{qdrant, valkey_semantic}` |
| S3、GCS、Azure Blob | 37 | 真实对象存储 | 凭证，`live::cache::{s3, gcs, azure_blob}` |
| 旧实现参考样本集（OD-17） | 39、40、42 | 与旧实现逐条一致与分布一致 | 用户在仓库外导出数据文件 |
| compliance 的真实 spend log 样本（设计要求 golden 取自真实 `guardrail_information`） | 52 | 规则对真实记录的一致性 | 用户提供脱敏样本；此前用规则逐分支构造的输入并在夹具标注 |

Task 56 阶段收尾时列出被跳过的 live 用例名全集并追加到 `docs/superpowers/live-acceptance-register.md`。**跳过不等于通过**：这些欠账在 P12 严格发布模式前必须清偿，否则不得切换。

## 设计 ↔ 计划对照表

### 正向（设计条目 -> 任务）

| 设计条目 | 内容 | 任务 |
|---|---|---|
| §8.23 通用约定 | 全局加组织私有归属、旧 RBAC 事实、审计与 revision、子调用独立计费 | 4、5、各资源任务 |
| §8.23.0 | crate 与运行单元归属（网关不执行用户代码） | 5、20、21、26、54（含源码扫描用例） |
| §8.23.1 | prompt 数据模型、API、RBAC、请求路径、外部源、失败处理 | 1、6、7、8、9 |
| §8.23.1 外部源 generic_api、humanloop（OD-20，实现期回写 2026-12-05） | 两个适配器：配置、地址、凭证头、答复解析、唯一 ref `latest`、参数白名单 | 9 |
| §8.23.2 | 策略数据模型、domain、组织边界、请求路径、pipeline 执行器、模板与辅助接口、失败处理 | 1、10、11、12、13、13b |
| §8.23.3 | decisions、extraction、systemone（含 console 契约） | 14、15、15b、15c |
| §8.23.4 | skills（Anthropic 透传、本地存储、归属、语义搜索、注入、代码执行、公开发现） | 1、16、17、26、28b |
| §8.23.5 | memory | 1、18 |
| §8.23.6 | harness 与 sandbox-runner（profile、回调凭证、网关 API、会话与 resume、计费、失败处理、code interpreter） | 2、20、21、22、23、24、25、26 |
| §8.23.7 | A2A 与 agent registry（数据模型、服务端、客户端、托管身份、kill switch、make_public、计费、discover、语义搜索） | 2、27、28、29、30、31 |
| §8.23.7.1 数据模型 | `agents` 加 `model_group_id`（FK）、`system_prompt`（≤64KiB）、`mcp_tools`、`owner_team`、`owner_user` 与 CHECK；领域 `AgentDefinition`、`ModelGroupRef`、`AgentMcpTool`、`check_definition` | lane agent-definitions（用户裁定 2026-12-05，commit 0ff06999a6、19a726f269） |
| §8.23.7.1 授权 | `AgentSpec::target()`（org、team、owner_user）；team_admin、member 的 Agents 读写规则；矩阵行 | lane agent-definitions（19a726f269，`authz_matrix.toml`） |
| §8.23.7.1 可见范围 SSOT | `auth::reachable_exact_group`、`reachable_global_group`；`mcp::authz::reachable_server`、`reachable_global_server`（与 key 可见性同一 `scope_servers`） | lane agent-definitions（0144cbabeb） |
| §8.23.7.1 写入 | 组按名或 id 解析后按 id 存；server 与 owner team 校验（422）；owner_user 只能是本人（403）；所有者与 kind 不可改（400）；省略 owner_org 时取 team 所在组织；审计 details 不含 prompt | lane agent-definitions（457bc84072、763c32f5ad） |
| §8.23.7.1 计费 | 调用方 key 经 chat 管道或工具循环准入与结算，定义无 agent 价格与准入 | lane agent-definitions（dde4993d31，`PipelineAgentModels`） |
| §8.23.7.1 计费：spend 归因 | 定义调用的 spend 事件 `agent_target_id`/`agent_billing_id` 为定义、`agent_actor_id` 为调用方 key 的 agent、`key_id` 为调用方；`Principal.agent_target`、`CallPipeline::run_for_agent`、`Principal::agent_attribution` | lane agent-definitions（1168e16e47，用例 `app::agents::call::definition_call_spend_event_names_the_definition_and_the_callers_key_pays`） |
| §8.23.7.1 调用解析：须确认的工具 | `require_approval = "always"` 已核实：工具循环以 ClientAction 结束、不执行工具，整段与流式回答都带回 `tool_calls`；A2A 对含 `auto_execute = false` 的定义 501 | lane agent-definitions（eae471d0f4，用例 `app::agents::call::definition_tool_waiting_for_approval_never_runs_and_hands_the_call_to_the_client`） |
| §8.23.7.1 调用解析 | `reachable` 加 `admits_caller` 收窄；trace id；组与 server 按调用方重判（409）；客户端 tools 与 system/developer 消息 400；改写；未装配或无调用方凭证 501 | lane agent-definitions（dde4993d31） |
| §8.23.7.1 错误路径 | 404、400、409 `agent_backend_unavailable`、501 `agent_backend_not_served`、A2A `-32601`/`-32602`/`-32000` | lane agent-definitions（dde4993d31，`PlatformError`） |
| §8.23.7.1 审计 | `agent.create`、`agent.update`、`agent.delete` 的 details 与 team | lane agent-definitions（457bc84072） |
| §8.23.7.1 呈现：管理面 | `/admin/v1/agents` 的 `definition` 请求体与视图（utoipa 登记 `AgentDefinitionBody`、`AgentDefinitionView`、`AgentMcpToolBody`） | lane agent-definitions（457bc84072；路由层用例 888744ee4e `http_identity::admin_agents::a_definition_body_is_parsed_shown_and_refused_with_stable_codes`；openapi json 与生成客户端待编译槽重生成） |
| §8.23.7.1 呈现：数据面 | `model=a2a/<agent>` 与 `/a2a/{agent}` 的 message/send、message/stream；`GET /v1/agents` 收窄 | lane agent-definitions（dde4993d31） |
| §8.23.7.1 呈现：控制台 | playground agent builder（`AgentBuilder.tsx`） | lane agent-definitions（0223c3858f；vitest 用例 60e0ef03a8 `pages_platform::playground_agent_builder_saves_a_definition_the_gateway_judges_and_chats_with_it`，替换 console-pages 的 `playground_agent_builder_names_the_stored_agent_route_it_lacks`） |
| §8.23.7.1 DESIGN-GAP | A2A 任务存储与多轮历史、定义上的 guardrails/limit_policy/价格/kill switch（spend 的 `agent_target_id` 已由 1168e16e47 补上） | 不在计划内：设计明确不实现，写入时拒绝（fail closed） |
| §8.26.5（裁定 67，agent，裁定 63 之后） | `GET /admin/v1/analytics/keys?agent_id=` 的 agent key 拆分（`KeyOwner::Agent`、`agent_key_totals`） | 不在本计划内：P10 计划 §8.26.5 行承接，由 lane agent-definitions 交付（8d61335ae8，合入 admin-routes-leftovers 5efda18fb8 之后） |
| §8.23.8 | RAG ingest 与 query（PDF 缓冲上限 `[rag] pdf_buffer_limit`，超限 413，OD-18 已回写设计） | 33、34 |
| §8.23.8 PDF worker 参数（2026-12-05 审计 C5 回写） | 固定的 `--max-pages`、`--max-chars`、`--sandbox` 为准，worker 拒绝重复的取值参数，网关 `args` 不再重复限额 | 16（final lane authz-and-worker-fixes） |
| §8.23.8 vector store pre-call（裁定 89）：触发 | 顶层 `vector_store_ids` 或 chat 请求中命名 store 的 `file_search` 工具；无 `messages` 的请求的工具不动 | 34b（`parse_ask`、`store_tools`；用例 `malformed_or_combined_store_settings_are_refused_and_a_request_naming_none_is_untouched`） |
| §8.23.8 vector store pre-call（裁定 89）：解析与错误路径 | 非空 id 列表、工具键白名单、`max_num_results` 1 至 `query_max_top_k`、与 `retrieval_config` 互斥、store 数上限、最后一条为 user 文本，违者 400 | 34b（同上用例） |
| §8.23.8 vector store pre-call（裁定 89）：可见范围 SSOT | 范围外与不存在的 id 同一 404，全部查到后才计 rpm | 34b（`drafts`；用例 `a_foreign_store_and_an_unknown_store_are_refused_identically_before_any_search`） |
| §8.23.8 vector store pre-call（裁定 89）：计费 | 每 store 一个 `RagVectorSearch` 附属 operation，同一准入事务预占与结算；无价格在任何预算作用域下拒绝（裁定 71） | 34b（用例 `the_search_is_a_billed_attached_operation_admitted_and_settled_with_the_completion`、`two_stores_get_one_billed_search_and_one_context_message_each_in_the_order_named`、`an_unpriced_search_is_refused_at_admission_under_no_soft_and_hard_budgets`） |
| §8.23.8 vector store pre-call（裁定 89）：注入与围栏 | 每 store 一条 `user` 围栏消息，按列出顺序插在最后一条消息前，围栏标签转义，`refreeze` 重跑 pre_call 链 | 34b（用例 `vector_store_ids_add_fenced_user_context_before_the_question_and_never_go_upstream`、`retrieved_text_cannot_close_the_fence_or_change_the_system_message`） |
| §8.23.8 vector store pre-call（裁定 89）：上限 | 整个请求的块数与字节数超 `[rag]` 上限 400，不丢块不切块，已执行的检索照常结算 | 34b（用例 `retrieved_context_over_the_caps_refuses_the_request_instead_of_truncating_it`） |
| §8.23.8 vector store pre-call（裁定 89）：不放宽上游 | `vector_store_ids` 与命名 store 的 `file_search` 工具被消费，不发往上游 | 34b（`consumed`；用例 `a_file_search_tool_naming_stores_is_consumed_with_its_settings_and_never_goes_upstream`） |
| §8.23.8 vector store pre-call（裁定 89）：与参考的偏差 | 检索失败拒绝（非 annotate）、未知 id 404、最后一条须为 user 文本 | 34b（记录于设计；失败路径复用 `refused_run`） |
| §8.23.8 vector store pre-call（裁定 89）：响应回写 `search_results` | 参考写入 `provider_specific_fields` | 不在计划内：[协调方按推荐裁定 2026-12-06：ruling 99] 豁免（不适用，结果在注入上下文与账本中），DESIGN-GAP 已关闭 |
| A.3.1 vector_store_pre_call_hook 行（裁定 89） | 状态由"未开始"改为"实现中"，待编译验收 | 34b |
| §8.23.9 | search tools（含免费额度，免费额度计数在 P5 Task 4；名称在 `(owner_org, name)` 内唯一，E-P9T1-1，取代"同名多工具按 weighted_random 选择"） | 1、32 |
| §8.23.10 | 压缩（1 compression_interception、2 router compaction、3 `/v1/responses/compact` 在 P4） | 35、41b |
| §8.23.11 | Response polling | 不在 P9（P4 Task 9） |
| §8.23.12 | Telemetry | 53（不适用登记，§16.1 #3） |
| §8.23.13 | Lens 与 agent traces | 53（Lens 不适用，410 与 200 丢弃）、53b（读取路由，OD-5） |
| §8.23.14 | workflows | 1、19 |
| §8.23.15 | ROI | 不适用（不实现，无任务，Task 56 附录登记） |
| §8.23.16 | Claude Code 插件市场 | 1、49 |
| §8.23.17 | 公共目录 | 50 |
| §8.23.18 | fallback 管理 | 不在 P9（P10，路线图） |
| §8.23.19 | beta header 目录 | 3、51 |
| §8.23.20 | subscription accounts | 1、49b |
| §8.23.21 | UI 插件 | 1、52 |
| §8.23.22 | compliance | 52b |
| §8.23.23 | Onboarding | 不在 P9（P6 Task 27） |
| §8.23.24 | Moyai | 53（不适用登记，§16.1 #4） |
| §8.23.25 | 其余条目归属表 | adaptive state 42、44b，`/auto_router/*` 44b、45、46，`/utils/*` P4 Task 22，`/callbacks/*` P8，`/cache/*` P10，其余按本表各行 |
| §8.23.26 | 管理 API 资源表 | 7、13、13b、17、18、19、20、28、32、44b、46、47、49、50、51、52 |
| §8.24.1 | 位置与通用契约 | 3、38（实现回写见设计 §8.24.1 末"实现回写"一条）、44 |
| §8.24.2 | semantic auto_router（实现回写见设计 §8.24.2 末"实现回写"一条） | 39 |
| §8.24.3 | complexity_router（`classifier_type = custom` 不实现，写入时拒绝，用户裁定） | 40、41、41b |
| §8.24.4 | adaptive_router | 42 |
| §8.24.5 | quality_router | 43 |
| §8.24.6 | lar1_routing | 43 |
| §8.24.7 | savings baseline、benchmarks、baseline cache、shadow eval、其他 auto_router 管理路由 | 43、44b、45、46 |
| §8.24.7 shadow eval 汇总：数据 | 读取时从 `shadow_eval_attempts` 计算，error attempt 不计入判定；PG 按 (leg, tier, real_model, router_group_id) 分组一次（`ShadowEvalAdminRepo::judged_cells`，`AttemptCell`） | 46（lane shadow-eval-summaries，commit 6840db4d74） |
| §8.24.7 shadow eval 汇总：分组 | `by_tier`（未分类为 `UNCLASSIFIED`）、`by_model`（真实臂模型）、`by_router`（路由器组 id）、每个 leg 的 `verdicts`；按判定数降序 | 46（lane shadow-eval-summaries，`shadow_evals::job_json`） |
| §8.24.7 shadow eval 汇总：口径 | 胜率与平局率为判定数的百分比（1 位小数）；置信度只平均已记录值（3 位小数）；缓存命中的轮次不计入两侧花费；真实臂花费加上已上报的分类器成本；作业合计含 errors、judge_cost、各 leg funnel 之和 | 46（lane shadow-eval-summaries） |
| §8.24.7 shadow eval 汇总：呈现与可见范围 | 只在读取单个作业时返回 `summaries`，列表与尚无判定时为 `null`；在可见范围检查（`readable`）之后计算，看不到的作业仍是 404；utoipa 登记 `ShadowEvalSummariesView`、`ShadowEvalSliceView`，无新路由、无新授权规则 | 46（lane shadow-eval-summaries；openapi json 与生成客户端待编译槽重生成） |
| §8.24.7 shadow eval 汇总：未计价轮次（用户裁定 2026-12-06 ruling 84） | 真实臂分类器成本为空仍按 0 计入花费；每片、作业汇总与每个 leg 的 `verdicts` 加 `unpriced_turns`（判定轮次中 `real_classifier_cost IS NULL` 的数量），utoipa `ShadowEvalSliceView.unpriced_turns`、`ShadowEvalSummariesView.unpriced_turns`；用例 `app::router::shadow_eval_runtime::the_read_of_a_job_summarizes_its_judged_attempts_by_tier_model_router_and_leg` | 46（lane shadow-eval-summaries，ruling 84 commit） |
| §8.24.7 shadow eval 读取：`last_error`（协调方按推荐裁定 2026-12-06 ruling 112） | 读取单个作业返回最近一次 error attempt 的文本（只含网关自己的错误码或消息，上游失败只记 `upstream_error`，永不含上游正文），在 `readable` 之后读取；列表为 `null`；`ShadowEvalAdminRepo::last_error`，utoipa `ShadowEvalView.last_error`；测试 `shadow_eval_read_shows_the_last_error_and_target_names_and_the_list_does_not`、`the_read_of_a_job_shows_its_last_error_and_target_names_and_a_list_shows_neither`、`an_upstream_failure_records_the_gateway_code_and_never_the_upstream_text` | 46（lane shadow-eval-last-error；openapi json、schema.d.ts、生成客户端与 .sqlx 待编译槽重生成） |
| §8.24.7 shadow eval 读取：目标显示名（协调方按推荐裁定 2026-12-06 ruling 112） | 每个 leg 的 `target_name`：key name、team name、user email，已软删除或无名称为 `null`；在 `readable` 之后读取；列表为 `null`；旧 `key_name` 掩码名不提供；`ShadowEvalAdminRepo::target_names`，utoipa `ShadowEvalLegView.target_name`；无 DDL、无新路由、无新授权规则 | 46（lane shadow-eval-last-error） |
| §8.24.8 | provider 预算路由、tag 路由、请求优先级、子调用计费 | 5、5b、47、47b、48（准入维度在 P2 与 P6 Task 30） |
| §8.5 | 语义缓存与对象存储后端、逐次授权、保留期规则 | 36、37 |
| §8.11.6、§8.11.7 | 策略与 prompt、agent 与平台功能资源 | 7、11、13、17 至 19、28、32 |
| §6.4 | sandbox 覆盖价、`UsageOrigin` 扩展 | 4、20 |
| §6.5 | `AppError` 映射 | 4b |
| §8.16 P9 任务行 | 外部配置同步 9、router profile embedding 39、harness 回收 21、shadow eval 收尾 54、beta header 刷新 51，另 `platform_retention` 45 | 9、21、39、45、51、54 |
| §12 | 语义与对象缓存行 | 36、37 |
| §16.1 #2 至 #5 | Lens、Telemetry、Moyai 不适用，内置 trace 浏览 | 53（不适用登记）、53b（#5 的读取路由与端口，PG 实现随 P10） |
| A.2-g07 | RAG 与 search（vector stores 在 P4） | 32、33、34 |
| A.2-g09 | Skills | 17 |
| A.2-g12 | Claude Code 网关 | 53（OD-4；`managed/settings` 与 cursor 三条路由为**孤儿，等设计方指定阶段**） |
| A.2-g13 | Claude Code 插件市场 | 49 |
| A.2-g15 | A2A 与 Agents | 28、28b、29、30、30b、31 |
| A.2-g16 | Agent traces | 53（410）、53b（读取，OD-5） |
| A.2-g17 | Workflows | 19 |
| A.2-g18 | Memory | 18 |
| A.2-g19 | Decisions | 14、15 |
| A.2-g21 | Policies | 10 至 13b |
| A.2-g22 | Prompts | 6 至 9 |
| A.2-g30 | Anthropic beta headers | 51 |
| A.2-g31 | 智能路由 | 38 至 48、44b、50（k8s-pods） |
| A.2-g37 | Subscription accounts | 49b |
| A.2-g40 | 外部连接器 | 53（Moyai 不适用，liteadmin 已不适用） |
| A.2-g43 | 公开目录 | 50（`/.well-known/litellm-ui-config` 两行由 P10 取代） |
| A.2-g44、g45 | Telemetry、Lens | 53（不适用） |
| A.2-g46 | UI 插件 | 52 |
| A.2-g47 | Compliance | 52b |
| A.3.3 hooks（skills 与智能路由类） | `litellm_skills`、`code_interpreter_interception`、`autorouter_baseline_cache`、provider budget、priority | 26、45、47、48 |
| A.3.3.1 | D-S1 与 max_iterations_limiter | 30b |
| A.3.4 | 语义与对象缓存后端 | 36、37 |
| A.3.6 | 智能路由、provider-budget-routing、budget_limiter、savings_baseline、lar1_routing、request_priority 排队、search_api_router | 43、44、45、47、48、32 |
| A.3.9 | 平台功能 | 全部 |
| A.3.13.5 | policies 与 prompt 请求参数 | 8、11 |
| 路线图 P2 转来 | D-S1 错误码、`max_iterations_limiter` 首个调用方 | 30b |
| 路线图 P3 转来 | 缓存保留期规则在语义缓存的落地 | 36 |
| P4 OD-3 | SystemOne 与 Decisions 桥接、golden、三条透传 | 14、15 |
| P5 OD-2、OD-3 | `/v1/search` 路由与资源归 P9，dec、a2a、agent、RAG、skills 端点归 P9 | 15b、15c、28 至 30、32 至 34、17 |
| P7 接口点 | agent search 与 skill search 虚拟工具 | 28b（依赖 P7 Task 24b） |
| P8 OD-1 | `PolicySource` 真实实现与 pipeline 步骤语义 | 11、12 |
| §1 | 意图与背景 | 不在计划内：背景说明，无实现条目 |
| §2 | 目标、非目标、反目标 | 不在计划内：总纲，平台功能的目标落在 §8.23、§8.24 各行 |
| §2.1 | 目标（V1 全量能力对等） | 不在计划内：由各阶段计划按附录 A 分摊，P9 部分见 A.2、A.3 各行 |
| §2.2 | 非目标 | 不在计划内：无实现条目 |
| §2.3 | 反目标 | 不在计划内：约束性条目，由各任务的验收用例体现 |
| §2.4 | 零 Python 范围与许可证约束 | 不在计划内：全局约束（P0、P12 守门），本计划只遵守 |
| §3 | 约束 | 不在计划内：全局约束，本计划只遵守 |
| §4.2 | 一次推理请求的生命周期 | 不在计划内：P2、P3 管道计划；P9 只接入其扩展点 |
| §4.3 | 请求标识与响应头 | 不在计划内：P2 计划 |
| §5 | Workspace 与分层 | 不在计划内：P0 计划 |
| §5.1 | 最终目录结构 | 不在计划内：P0 计划 |
| §5.2 | 依赖规则 | 不在计划内：P0、P12 计划（`cargo deny` 与自定义检查） |
| §5.3 | 运行时并发模型 | 不在计划内：P0、P2 计划 |
| §6.1 | 租户与身份 | 不在计划内：P1 计划；P9 只读 `Principal` 与授权 |
| §6.3 | 模型与路由域 | 不在计划内：P2 计划；§8.23.7.1 复用其名称解析（lane agent-definitions） |
| §6.6 | 状态机 | 不在计划内：P2、P3 计划 |
| §7.1 | 协议族与显式桥接 | 不在计划内：P5 计划 |
| §7.2 | Provider 端口 | 不在计划内：P3 计划 |
| §7.3 | Provider 覆盖策略 | 不在计划内：P3 计划 |
| §7.4 | 声明式 provider spec | 不在计划内：P3 计划 |
| §8.1 | 认证 | 不在计划内：P1 计划 |
| §8.2 | 准入控制 | 不在计划内：P2 计划；P9 的子调用与 agent 准入复用它 |
| §8.3 | Router | 不在计划内：P2 计划；智能路由归本计划 §8.24 行 |
| §8.4 | 推理管道 | 不在计划内：P2 计划；§8.23.7.1 定义调用经它执行（lane agent-definitions） |
| §8.6 | 插件扩展点 | 不在计划内：P4 计划 |
| §8.7 | Spend 账本 | 不在计划内：P2 计划 |
| §8.8 | 成本与模型目录 | 不在计划内：P3 计划 |
| §8.9 | 可观测性 | 不在计划内：P8 计划 |
| §8.13 | 凭证与 Secret | 不在计划内：P6 计划 |
| §8.14 | 出站 HTTP | 不在计划内：P3 计划 |
| §8.15 | Responses 状态存储 | 不在计划内：P5 计划 |
| §8.19 | callback 集成 | 不在计划内：P8 计划 |
| §8.20 | guardrail 框架 | 不在计划内：P8 计划 |
| §8.21 | 身份与单点登录 | 不在计划内：P6 计划 |
| §8.22 | 告警 | 不在计划内：P8 计划 |
| §8.25 | 管理控制台 | 不在计划内：P10 计划；§8.23.7.1 的 playground agent builder 由 lane agent-definitions 交付 |
| §8.27 | 交付物 | 不在计划内：P12 计划 |
| §10 | 非功能需求 | 不在计划内：P11、P12 计划 |
| §11 | 测试策略 | 不在计划内：全局约束，本计划只遵守 |
| §13 | 一刀切上线 | 不在计划内：P12 计划 |
| §13.1 | 灾备 | 不在计划内：P12 计划 |
| §14 | ADR 清单 | 不在计划内：各 ADR 随其阶段写入 |
| §15 | 风险 | 不在计划内：无实现条目 |
| §17 | 留给实现者的事项 | 不在计划内：逐项归入各阶段计划 |

### 反向（任务 -> 设计条目）

| 任务 | 来源条目 |
|---|---|
| 0 | 路线图 P9 入口 |
| 1、2、3 | §9 对应表、§8.23.1 至 §8.23.7、§8.23.14 至 §8.23.21、§8.24、§8.23.19 |
| 4 | §8.23 通用约定、§6.2、§8.24.8 `UsageOrigin`、§6.4、§8.26.4 保留期（P0 裁定，P3 E-T45-1 已落地上限与端口，本任务只提供真实 `RetentionSource` 并替换注入）、OD-21、OD-22 |
| 4b | §6.5、全局约束"错误表达" |
| 5、5b | §8.23 通用约定"子调用"、§8.24.8 子调用计费、§8.18.8、ADR-027 |
| 6 至 9 | §8.23.1 |
| 10 至 13b | §8.23.2 |
| 14 至 15c | §7.5.4、§8.23.3 |
| 16 | §8.23.4 本地存储、§8.23.8 上传校验 |
| 17、28b | §8.23.4、§8.10.11 |
| 18 | §8.23.5 |
| 19 | §8.23.14 |
| 20 至 26 | §8.23.6、§8.23.4 代码执行、§6.4 sandbox 覆盖价 |
| 27 至 31（含 30b） | §8.23.7、A.3.3.1 D-S1 |
| 32 | §8.23.9 |
| 33、34 | §8.23.8 |
| 34b | §8.23.8 "chat 请求的 vector store pre-call 检索"（用户裁定 2026-12-06 ruling 89）、§8.18.8、A.3.1 vector_store_pre_call_hook 行 |
| 35 | §8.23.10 (1) |
| 36、37 | §8.5、A.3.4 |
| 38 至 43 | §8.24.1 至 §8.24.6 |
| 44、44c、44b | §8.24.1、§8.24.7 其他管理路由、§8.17.4 `AutoRouter` |
| 45、46 | §8.24.7 |
| 47、47b、48 | §8.24.8 |
| 49、49b | §8.23.16、§8.23.20 |
| 50 | §8.23.17、§8.23.26 `deployments/{id}/k8s-pods` |
| 51 | §8.23.19 |
| 52、52b | §8.23.21、§8.23.22 |
| 53、53b | §8.23.12、§8.23.13、§8.23.24、§16.1 #2 至 #5 |
| 54 | §8.12、§8.16 P9 任务行、§4.1 |
| 55 | 路线图 Review Focus 与全局安全约束汇总（不新增设计条目，只回归） |
| 56 | 路线图 ADR 归属、设计回写纪律 |

### 双向审查结论

- 正向：设计 §8.23、§8.24 及上表其余行均有任务或 lane 承接；§8.23.7.1（用户裁定 2026-12-05，存储的 agent 定义）按小节逐条登记到 lane agent-definitions 的提交；全局与其他阶段的小节逐节列为"不在计划内"并写明归属。
- 反向：lane agent-definitions 的每个提交都能追溯到 §8.23.7.1 的条目（数据模型、授权、可见范围 SSOT、写入、计费、调用解析、错误路径、审计、呈现），没有超范围的改动；实现期裁定（收窄放在领域函数而非 `list_visible` SQL、A2A 走文本契约、整段流、省略 owner_org 时取 team 所在组织）已回写设计 §8.23.7.1。2026-12-05 跟进项（`require_approval = "always"` 核实与 A2A 501、定义调用的 spend 归因、管理面路由层用例、控制台替换用例、agent analytics 拆分）各有对应行与用例，设计回写带 `[用户裁定 2026-12-05：…]` 标记。
- 不匹配项：无未处理项。原有任务的结论见下节"核对范围与结论"。
- 裁定 89（2026-12-06，lane vector-precall）：正向，设计 §8.23.8 新增的 pre-call 条目（触发、解析与错误路径、可见范围、计费、注入、上限、不放宽上游、偏差）逐行对应 Task 34b，响应回写 `search_results` 按 ruling 99 豁免并记"不在计划内"（DESIGN-GAP 已关闭），store 数上限沿用 `query_context_max_chunks`（ruling 99）；反向，Task 34b 的每个改动文件都追溯到该条目或 A.3.1 行，`query.rs` 的改动只是共用 helper 的可见性与抽出 `fence`，无超范围改动。

## 核对范围与结论

**[收尾核对 2026-12-05]** 补核：反向表中的范围行（如"6 至 9""10 至 13b""38 至 43"）每行只对应一个设计小节或一组相邻小节，按任务逐行展开不改变来源，保留原样；审计 2026-12-05 的"范围行"意见在此记为已核对、不改。实现期变化：第 3a 项的 cursor 三条路由已按透传实现（附录 A.1 cursor 行"实现中"，用例见 `tests/test_suite/fixtures/provider_ledger.toml` 的 cursor 注释）；Task 9 承诺六个 prompt 外部源适配器，审计 2026-12-05 记为现有四个；`generic_api` 与 `humanloop` 已由协调方分派给 prompt-sources lane，本 lane 未逐一核对适配器代码。

**核对范围**：路线图 P9 节全文（覆盖、入口、退出、P2 转来项）与路线图设计对照表中 P9 的全部行；设计 §8.23 全部子节（含 §8.23.0、§8.23.3 Decisions、§8.23.9、§8.23.13、§8.23.25、§8.23.26）、§8.24 全部子节、§8.5（精确缓存、P3 回写、保留期规则）、§6.4 的 sandbox 覆盖价、§16.1 #2 至 #5、§9 的 P9 表、§12 缓存行、附录 A.2 平台各组（g07、g09、g12、g13、g15 至 g19、g21、g22、g30、g31、g37、g40、g43 至 g47）、A.3.3、A.3.3.1、A.3.4、A.3.6、A.3.9、A.3.10 的 P9 任务行、A.3.13.5；P4 的 OD-2、OD-3、Task 12、14、15、23；P5 的 OD-2、OD-3、Task 4、5、17、40 至 42 与附录 B 的承接备注；P6（trackc）的 Task 13、15、29、30 与 `Gate` 真实代码；P7 的"与 P4、P8、P9 的接口点"与 Task 5、7、24、33 至 37；P8 的 OD-1、"跨计划交接"与 Task 8、39、40b、42、43、62；`docs/superpowers/live-acceptance-register.md`；以及真实代码（trackb 的 `app::inference`、`app::plugins`、`app::cache`、`app::router`、`domain::{billing,usage,router,cache,authz,limits}`、`ports::{plugin,cache,config,limits}`、`app::secrets::TeamSealer`、`infra_http`、`scripts/schema.sql`；trackc 的 `app::license::gate`）。

**双向一一对应结论**：正向（设计条目到任务）无遗漏，反向（任务到设计条目）无凭空新增。以下偏差与拆出已逐条说明：

1. §8.23.11、§8.23.15、§8.23.18、§8.23.23 不在 P9（路线图明确），已在对照表登记归属。
2. Telemetry、Lens、Moyai 按 §16.1 记"不适用"，Task 53 只登记并用用例断言无路由、无表、无任务，没有实现任务。
3. P7 把 agent search 与 skill search 两个 MCP 虚拟工具留给 P9。设计 §8.10.11 已写明二者"分别查询 §8.23 的 agent registry 与 skills"，因此 Task 28b（依赖 P7 Task 24b）复用 Task 17 与 Task 28 的搜索，按调用者授权过滤，经 `mcp_tool_call` 管道，不另做授权（初稿称设计无语义不成立，已更正）；虚拟工具名称设计没写，列 OD-19。
3a. cursor 三条路由（OD-3）与 `/claude_code_gateway/managed/settings`（OD-4）无阶段承接，在对照表标**孤儿，等设计方指定阶段**，登记为"设计方补写后单独立项"。`GET /v1/traces*` 的读取路由归 P9（路线图 P9 节明确），Task 53b 交付路由、scope、分页、保留期与端口，PG 实现随 P10 的请求日志，query 与 help 路由的查询语言设计未定义，注册为 501（OD-5）。
4. `/.well-known/litellm-ui-config` 两行（A.2-g43）由 P10 的 `/ui/v1/config` 取代，路线图把 g43 整组归 P9，本计划把这两行转 P10 并在 Task 50 与附录说明。
5. 设计 §8.23.4 写公开发现路径"改为 `/.well-known/skills/index.json?org=<slug>`"，A.2-g09 有两条旧路径，本计划只提供新路径，`/.well-known/agent-skills/index.json` 由它取代并在附录注明。
6. 设计 §8.24.1 与 §9 对路由器组表示不一致（OD-6），设计 §8.23.2 与 P6 的特性名不一致（E-9），`UsageOrigin` 缺 `policy_template_assist`（E-7），`spend_events` 缺 prompt 版本列（E-8），全部列入开放决策，Task 56 回写。
7. 设计的 Redis 状态键 `lgw:saff`、`lgw:cxs`、`lgw:ads` 不含组织段，全局路由器下存在跨租户读写，本计划裁定加 `{org}` 段（D9），需回写设计 §8.24。
8. 设计要求的大样本 parity 集（OD-17）与 compliance 真实 spend-log 样本无法在零 Python 与无外部数据的现实下生成，登记欠账，相关 parity 行保持"实现中"。
9. P4、P5、P6、P7、P8 的多个前置任务起草时未落地（P3 Task 45b 的缓存保留期上限已落地，只缺数据源），所有依赖都标"依赖 P? Task N 落地"，Task 0 出顺延表，未落地者只能用类型化桩验证并在提交正文注明。

**P6 与代码核对**：门控签名取自 trackc 的真实代码（`Gate::check_write`、`Gate::runtime`、`RuntimeDecision`），trackb 工作树没有 P6 的 `app::license`，所有门控任务标"依赖 P6 Task 13 落地"。我无法核对 P6 Task 15 的 limits 执行点的具体接口名，Task 44b Step 1 要求先核对再接。

## writing-plans 自审

1. **覆盖**：对照表正向每一行都有任务或明确的"不在 P9"归属，没有空行。设计中 P9 直接范围约 1,000 行密集条文，本计划 71 个任务（含 14 个字母后缀的拆分任务 4b、5b、13b、15b、15c、28b、30b、41b、44c、44b、47b、49b、52b、53b），每个任务可由一个 sonnet 实现者独立完成。
2. **步骤**：每步一个可检查动作，签名与测试名已定，未写函数体，没有"待补充""处理边界情况"之类不决定任何事的行；设计无判据处全部进"开放决策"表并给出推荐与理由。
3. **类型一致**：`SubCallRunner`、`SubCallParent`、`SubCallShape`、`AttachedCtx`、`PlatformError`、`Visibility`、`similarity::{cosine, top_k}`、`RouterProfileConfig`、`TierTarget`、`RoutingDecision`、`SmartStrategy`、`SmartDecision`、`SandboxProfile`、`HarnessSessionState`、`BlobStore`、`SemanticStore`、`PriorityQueue`、`BudgetWindow` 在定义任务（4、4b、5、38、44、20、16、36、48、47）与使用任务中的名称与字段一致。
4. **Review Focus**：十二条均在所属任务 Step 1 有对应测试名，每个测试名在任务中出现。
5. **比例**：本计划长度与 P7、P8 同量级，代码块只在引用设计原文处出现，没有函数体，保持"决定"而不是"转录"。

## 匹配性审查与修订记录

2026-11-06 控制方匹配性审查结论"需修订后启动"，本次修订逐条先用代码与计划核对再改，结果如下。

| 级别 | 审查意见 | 核对结果与处置 |
|---|---|---|
| P0 | `catalog_versions` 已有 `doc_kind` | 核对 `schema.sql`：`doc_kind CHECK IN ('price_catalog','beta_headers')`、`UNIQUE (doc_kind, content_sha256, specs_sha256)`、`catalog_versions_one_active ON (doc_kind) WHERE is_active` 均已存在，`infra-postgres/src/catalog.rs` 有 `DocKind::{PriceCatalog, BetaHeaders}`。已删除 Task 3 的 `doc_kind` 改动与对应用例，Task 51 沿用 `beta_headers`，Files 改指 `infra-postgres/src/catalog.rs`，`infra-catalog` 只有 `embedded.rs`、`remote.rs`、`lib.rs` 已改正 |
| P0 | P3 Task 45b 已落地上限与端口，但保留期输入不存在（数据源为占位 `RetentionNotRecorded`） | 核对：`schema.sql` 无组织请求日志保留期与 `teams.body_retention_days`，设计 §8.26.4 只命名了 `body_retention_days`。Task 1 加 `organizations.request_log_retention_days` 与 `teams.body_retention_days`（组织级列名为本计划定名），Task 4 提供 `RetentionSource` 真实实现，Task 35、36、41b、42、46 复用 P3 Task 45b 已落地的 `cache_ttl`，OD-10 改为"待用户确认，默认按保守执行" |
| P0 | Task 44 的 `freeze` 按单个 row 计算 | 核对 `pipeline.rs`：`group_deployments(row.id)`、`admission.max_output(row.id, ..)`、`context_capacity(rows)`、`bound_over(rows)` 都对单个 row，路由器组无 deployment 会得到空集与零上界。Task 44 改写：对 `SmartRouter` 行取候选组并集、`max_output` 与上界取最大、容量未知保持未知、不能计价则 `unboundable`，并加不得低估的用例，拆出 Task 44c 放亲和与响应头 |
| P1 | agent search 与 skill search | 核对设计 §8.10.11 确有"分别查询 agent registry 与 skills"，初稿"设计无语义"不成立。新增 Task 28b（依赖 P7 Task 24b），虚拟工具名称列 OD-19 |
| P1 | `/v1/traces*` 归属 | 路线图 P9 节确实归 P9。新增 Task 53b（路由、scope、分页、保留期、`TraceReadRepo` 端口），PG 实现与 `request_logs` 随 P10，query 与 help 的查询语言设计未定义注册为 501，OD-5 改写 |
| P1 | cursor 三条路由与 `managed/settings` 无承接 | 登记"设计方补写后单独立项"，对照表标"孤儿，等设计方指定阶段" |
| P2 | Task 9 缺 humanloop，live 清单漏 generic_api | 设计 §3653、§3755 含 humanloop 而 §8.23.1 枚举没有，列 OD-20，Task 9 加 humanloop 适配器，live 清单补 generic_api 与 humanloop |
| P2 | 并行性 B 簇依赖写错 | 已改：Task 17 依赖 Task 5 与 16，28b 依赖 P7 Task 24b |
| P2 | phantom 路径 | 核对 trackb：`api-http/src` 只有平铺文件，无 `admin/`、`mcp/`、`a2a/`、`public/`，`server/src` 无 `roles.rs`，`Role` 在 `ports::ops`。已在"实现现状核对"加行并改 Task 53、54 的路径，其余目录标依赖 P4 至 P7 落地，Task 0 核对后统一改名 |
| P2 | `Action::PromptWrite` 等平铺变体不符风格 | 核对 `domain::authz`：现有 `Action::{Read(AdminResource), Write(AdminResource), ...}`。Task 4 改为新增 `AdminResource` 变体加 `Action::Test`、`Action::MakePublic`，写明与 P10 的合并点 |
| P2 | Task 8 与 `from_value` 冲突 | 核对 `freeze` 开头先 `serde_json::from_value::<E::Req>`。展开改到反序列化之前，D4 同步，补两条用例 |
| P2 | D1 至 D18 与"D19"不符 | Task 56 改为 D1 至 D18 |
| P2 | Task 41b、42 状态加密与键 | AAD 绑定 `team_id` 与键，同组织不同 team 复用 session id 解密失败时退化为无状态，不返回 409 `session_state_lost`，补用例 |
| P2 | `lgw:pq:{group}` 与用例名矛盾 | 澄清：队列以组为单位，全局组队列由各组织共享是设计语义，成员不透明，每 principal 上限保证公平，用例改名并加私有组用例 |
| P2 | D9 的 hash tag | D9 写明 `{...}` 是占位符，`{org}` 不当 hash tag |
| P2 | OD-7、OD-8、OD-9 | 改为设计勘误 E-7、E-8、E-9 回写（`scoped_policies` 为 trackc 真实名） |
| P2 | OD-17 附条件 | 已补：P12 前清偿，清偿前 Task 40 加边界属性测试 |
| P2 | Task 1 的 `(owner_org, name)` 套用到无 name 的表，grants UNIQUE 未扩展，测试与 DDL 同提交 | Task 1 只对带 name 的表套用，grants UNIQUE 扩展到全部资源列并加用例，Tasks 1 至 3 改为 DDL 单独 `chore(db)` 提交、测试随后单独 `test(db)` 提交 |
| 拆分 | Task 5、30、44、47、52 各拆两个，次选 46、49、33 | 5 -> 5、5b，30 -> 30、30b，44 -> 44、44c，47 -> 47、47b，52 -> 52、52b，另拆 49 -> 49、49b（插件市场与订阅账户无关）；46 与 33 评估后不拆（各自内部是同一状态机与同一管道，拆开会破坏单任务可验证性）。任务总数 63 变 71 |

## 设计 ↔ 计划对照表（逐节补行，2026-12-05）

主表沿用上文，未改动。本表补齐 spec（`docs/superpowers/specs/2026-10-31-rust-rewrite-design.md`）每个 `##`/`###` 小节中主表没有以 `§<节号>` 列出的 44 节，每节一行。判定方法：在本计划正文（对照表以外）查找该节及其子节的 `§` 引用，按所在的任务标题归入"计划内"；没有引用的记"不在计划内"，并按路线图"设计 ↔ 计划对照表"的阶段列写明交付归属。"引用其他阶段已交付的内容"表示本计划在任务或说明中引用该节（接口、前置条件或约束），交付仍归路线图所列阶段。

| 设计条目 | 本计划中的对应 | 归属与说明 |
|---|---|---|
| §1 意图与背景 | 不在计划内：跨阶段约束或总述，本计划不单独排任务（计划正文无 §1 及其子节的引用） | 路线图 跨阶段→P12 |
| §2 目标 / 非目标 / 反目标 | 计划内（跨阶段约束，本计划遵守）：「Global Constraints」一节 | 路线图 跨阶段 |
| §2.1 目标（V1 = 一刀切上线版本 = 全量能力对等） | 不在计划内：跨阶段约束或总述，本计划不单独排任务（计划正文无 §2.1 及其子节的引用） | 路线图 跨阶段→P12 |
| §2.2 非目标 | 不在计划内：跨阶段约束或总述，本计划不单独排任务（计划正文无 §2.2 及其子节的引用） | 路线图 P11（+跨阶段约束） |
| §2.3 反目标（技术上能跑但视为失败） | 不在计划内：跨阶段约束或总述，本计划不单独排任务（计划正文无 §2.3 及其子节的引用） | 路线图 跨阶段 |
| §2.4 零 Python 范围与许可证约束 | 计划内（引用其他阶段已交付的内容，不在本计划交付）：「Global Constraints」一节 | 交付归属 P0（+P11、P12） |
| §3 约束 | 不在计划内：跨阶段约束或总述，本计划不单独排任务（计划正文无 §3 及其子节的引用） | 路线图 P0（跨阶段约束） |
| §4.2 一次推理请求的生命周期 | 计划内（引用其他阶段已交付的内容，不在本计划交付）：Task 8、Task 36 | 交付归属 P3（+P4） |
| §4.3 请求标识与响应头 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §4.3 及其子节的引用） | 交付归属 P0（+P3） |
| §5 Workspace 与分层 | 计划内（引用其他阶段已交付的内容，不在本计划交付）：「Global Constraints」一节、「计划裁定」一节 | 交付归属 P0 |
| §5.1 最终目录结构 **[设计方决定]** | 计划内（引用其他阶段已交付的内容，不在本计划交付）：「计划裁定」一节 | 交付归属 P0 |
| §5.2 依赖规则（由 CI 中的 `cargo deny`/自定义检查固化） | 计划内（跨阶段约束，本计划遵守）：「Global Constraints」一节、「计划裁定」一节 | 路线图 P0（跨阶段） |
| §5.3 运行时并发模型 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §5.3 及其子节的引用） | 交付归属 P1（+P3） |
| §6.1 租户与身份 | 计划内（引用其他阶段已交付的内容，不在本计划交付）：Task 1 | 交付归属 P0（+P2） |
| §6.3 模型与路由域 | 计划内（引用其他阶段已交付的内容，不在本计划交付）：Task 38、Task 41b | 交付归属 P2（+P3） |
| §6.6 状态机 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §6.6 及其子节的引用） | 交付归属 P0 |
| §7.1 协议族 + 显式桥接 **[设计方决定]** | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §7.1 及其子节的引用） | 交付归属 P3 |
| §7.2 Provider 端口（`litellm-ports::provider`） | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §7.2 及其子节的引用） | 交付归属 P3 |
| §7.3 Provider 覆盖策略 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §7.3 及其子节的引用） | 交付归属 P5（+P3） |
| §7.4 声明式 provider spec | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §7.4 及其子节的引用） | 交付归属 P3 |
| §8.1 认证（app::auth + infra） | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.1 及其子节的引用） | 交付归属 P2（+P6） |
| §8.2 准入控制（Admission） | 计划内（引用其他阶段已交付的内容，不在本计划交付）：Task 45、Task 47b | 交付归属 P0（+P2） |
| §8.3 Router（app::router） | 计划内（引用其他阶段已交付的内容，不在本计划交付）：Task 5、Task 12、Task 30、Task 41、Task 41b、Task 43 | 交付归属 P0（+P3） |
| §8.4 推理管道（app::inference） | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.4 及其子节的引用） | 交付归属 P3 |
| §8.6 插件扩展点（ports::plugin）**[设计方决定]** | 计划内（引用其他阶段已交付的内容，不在本计划交付）：Task 12 | 交付归属 P3 |
| §8.7 Spend 账本（可靠计费） | 计划内（引用其他阶段已交付的内容，不在本计划交付）：Task 22 | 交付归属 P2 |
| §8.8 成本与模型目录 | 计划内（引用其他阶段已交付的内容，不在本计划交付）：Task 32、Task 43、Task 51 | 交付归属 P0（+P1） |
| §8.9 可观测性 | 不在计划内：跨阶段约束或总述，本计划不单独排任务（计划正文无 §8.9 及其子节的引用） | 路线图 跨阶段 |
| §8.13 凭证与 Secret | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.13 及其子节的引用） | 交付归属 P1 |
| §8.14 出站 HTTP | 计划内（引用其他阶段已交付的内容，不在本计划交付）：「计划裁定」一节 | 交付归属 P1 |
| §8.15 Responses 状态存储 **[决定，网关自存]** | 计划内（引用其他阶段已交付的内容，不在本计划交付）：Task 21 | 交付归属 P4 |
| §8.19 callback 集成 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.19 及其子节的引用） | 交付归属 P8 |
| §8.20 guardrail 框架 | 计划内（引用其他阶段已交付的内容，不在本计划交付）：Task 12、Task 30 | 交付归属 P8 |
| §8.21 身份与单点登录 **[设计方决定，除注明者外]** | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.21 及其子节的引用） | 交付归属 P6 |
| §8.22 告警 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.22 及其子节的引用） | 交付归属 P8 |
| §8.25 管理控制台 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.25 及其子节的引用） | 交付归属 P10 |
| §8.27 交付物（CLI、部署、扩展） | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.27 及其子节的引用） | 交付归属 P11 |
| §10 非功能需求 **[设计方决定，待基准验证]** | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §10 及其子节的引用） | 交付归属 P0-R（+P12） |
| §11 测试策略 | 不在计划内：跨阶段约束或总述，本计划不单独排任务（计划正文无 §11 及其子节的引用） | 路线图 跨阶段（P0 起） |
| §13 一刀切上线 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §13 及其子节的引用） | 交付归属 P12 |
| §13.1 灾备 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §13.1 及其子节的引用） | 交付归属 P12（+P1） |
| §14 ADR 清单（实现阶段写入 `docs/adrs/`） | 不在计划内：跨阶段约束或总述，本计划不单独排任务（计划正文无 §14 及其子节的引用） | 路线图 跨阶段 |
| §15 风险 | 不在计划内：跨阶段约束或总述，本计划不单独排任务（计划正文无 §15 及其子节的引用） | 路线图 跨阶段（P0-R） |
| §17 留给实现者的事项 | 计划内（引用其他阶段已交付的内容，不在本计划交付）：Task 15b | 交付归属 P0-R |

### 双向审查结论

**核对范围**（2026-12-05，docs-closeout lane）：spec 全部 `##`/`###` 小节；本计划全部 71 个任务标题；上文主表、反向表与本表；路线图对照表的阶段列。

**正向（设计 → 计划）**：主表已覆盖的小节不变；本表补入 44 节，其中计划内 17 节（本阶段交付 0 节、跨阶段约束 2 节、引用其他阶段 15 节），不在计划内 27 节，每节写明原因与归属。计划内各行的归属由引用所在的任务标题或说明节得出，已逐行人工浏览确认引用指向该节；引用在任务以外的说明节（如 Global Constraints、裁定汇总）时记为该节。

**反向（计划 → 设计）**：本计划每个任务标题的编号都出现在对照表的首列或末列（范围写法按"a 至 b"展开后核对），没有无法追溯到设计条目的任务，无超范围项。

**不匹配清单与处理**：
- 无。"不在计划内"的各节在路线图中均归其他阶段，或属跨阶段约束与总述，本计划不承担交付。

结论：双向无未处理项；`~/.claude/hooks/check-plan-traceability.sh` 的 C3、C4 对本计划通过。

## 追加任务：Redis L2 写缓冲（2026-12-06，用户裁定 ruling 70）

### Task 57: redis batch 写缓冲（附录 A.3.4 `redis batch（L2 写缓冲）`，§8.5）

**Files:**
- Modify: `crates/infra-redis/src/cache.rs`（`WriteBatch`、缓冲、按 team 的 pipeline 写出、间隔与停机写出、fence 检查的读、删除先设 fence）
- Create: `crates/infra-redis/src/lua/cache_put_fenced.lua`、`crates/infra-redis/src/lua/cache_fenced.lua`（现有 lua 目录内的两个脚本）
- Modify: `crates/infra-redis/src/cache_admin.rs`（`with_write_fence`：清空与删除先设 fence）、`crates/infra-redis/src/client.rs`（`eval_pipeline`、`response_timeout`）、`crates/infra-redis/src/script.rs`（保留源码供 pipeline 的 `EVAL`）、`crates/infra-redis/src/keys.rs`（fence 键）、`crates/infra-redis/src/lib.rs`
- Modify: `crates/server/src/config.rs`（`[cache.redis_batch]` 与校验）、`crates/server/src/p9_wiring.rs`（L2 装配、`TeamFlush`/`KeyDelete` 丢弃本地缓冲、`write_flusher`）、`crates/server/src/startup.rs`（写出任务挂在后台停止令牌上）、`crates/server/src/ops_wiring.rs`（缓存管理带 fence）、`config/litellm.example.toml`
- Test: `tests/test_suite/suite/infra_cache/redis.rs`、`tests/test_suite/suite/server/config.rs`

- [x] **Step 1: 测试**：`infra_cache::redis::a_batched_cache_honours_the_store_contract`、`a_full_buffer_is_written_at_once_and_a_partial_one_waits`、`the_interval_and_the_shutdown_write_the_buffer_and_later_writes_go_straight_through`、`a_get_sees_the_buffered_write_over_an_older_stored_entry`、`a_spent_buffered_write_is_neither_returned_nor_written`、`a_namespace_flush_keeps_every_instances_buffered_writes_of_the_team_out`、`a_deleted_key_is_not_brought_back_by_another_instances_buffered_write`、`a_fence_outlives_the_longest_wait_of_a_buffered_write`；`server::config::redis_batch_section_is_refused_out_of_range_and_beside_an_object_l2`（真实 Redis rig 与 check-config）。
- [x] **Step 2: 实现**（见 Files）。
- [ ] **Step 3: 编译与运行**：由协调者在编译槽内执行 `cargo test --release --test test_suite -- infra_cache::redis server::config::redis_batch_section`。
- [x] **Step 4: 回写**：设计附录 A.3.4 拆行（`共 12 项`），状态段后追加 [用户裁定 2026-12-06：ruling 70]，§8.5 追加一条。

### 设计 ↔ 计划对照表（ruling 70 补行）

| 设计条目 | 本计划中的对应 | 归属与说明 |
|---|---|---|
| 附录 A.3.4 `redis batch（L2 写缓冲）` 行 | Task 57 | P9，ruling 70 |
| 附录 A.3.4 ruling 70 段：按条数、间隔、停机以 pipeline 写出 | Task 57 | P9，ruling 70 |
| 附录 A.3.4 ruling 70 段：引导配置 `[cache.redis_batch]`，越界拒绝不夹取 | Task 57 | P9，ruling 70 |
| 附录 A.3.4 ruling 70 段：读正确性（缓冲条目经 fence 检查后返回） | Task 57 | P9，ruling 70 |
| §8.5 清空与删除的失效语义不减弱（fence 先于删除，本地缓冲丢弃） | Task 57 | P9，ruling 70 |
| 附录 A.3.4 `redis（含 cluster、节点隔离）` 行 | 不在计划内：cluster 与节点隔离不在 ruling 70 范围 | 维持原状态 |

### 双向审查结论（ruling 70）

**核对范围**：设计附录 A.3.4 两行与 ruling 70 段、§8.5 的 ruling 70 条目；本节 Task 57。

**正向**：ruling 70 的每条要求（三种写出触发、配置与校验、读正确性、清空与删除丢弃缓冲且失效语义不减弱、缓冲非计费状态、真实 Redis 用例、拆行）在 Task 57 都有实现与用例。**反向**：Task 57 的每个改动文件都追溯到上表各行，无超范围项。**不匹配清单**：无。

## 设计 ↔ 计划对照表补行（2026-12-06，lane billing-controls）

**Spec:** docs/superpowers/specs/2026-10-31-rust-rewrite-design.md

主表沿用上文，未改动。本表登记 [用户裁定 2026-12-06：ruling 94]（来源审计 P1-2 / D6）。

| 设计条目 | 内容 | 任务 |
|---|---|---|
| §8.23.6 profile 价格必填 | `POST`（登记与派生）与 `PUT /admin/v1/sandbox-profiles` 的 `price_per_second`、`price_per_session` 必填，缺失或 null 时 400 指名字段；显式 0 允许 | Task 20 补丁：`crates/api-http/src/admin/sandbox.rs`（`price_of`、请求体 schema `required`） |
| §8.23.6 领域模型 | `SandboxPrice` 两字段改为必有 `Decimal`，删除 `per_*_or_zero`；`DeriveRequest.price` 必填；`from_override_entry` 缺字段返回 `None` | Task 20 补丁：`crates/domain/src/sandbox/profile.rs` |
| §8.23.6 存量隐式 0 | 列为 NULL 的存量行读作 0 并标 `price_unstated`（WARN 日志 `sandbox_profile_price_unstated`、管理视图 `price_unstated`），带价格的 PUT 清除 | Task 20 补丁：`crates/infra-postgres/src/sandbox_profiles.rs`、`crates/ports/src/platform.rs`（`StoredSandboxProfile.price_unstated`）、`SandboxProfileView` |
| §8.23.6 验收 | 缺价拒绝、显式 0 可见地以 0 计费、有价 profile 正常计费、存量标记与清除 | `http_identity::admin_sandbox::a_profile_without_a_price_is_refused_naming_the_field_and_an_explicit_zero_is_free`、`app::sandbox::profiles::{an_explicit_zero_price_is_published_at_zero_so_usage_is_metered, a_profile_stored_without_a_price_reads_as_unstated_at_zero_until_it_is_repriced}`、`app::sandbox::billing::{an_explicit_zero_price_settles_zero_cost_but_records_the_metered_units, each_turn_settles_actual_seconds_with_an_incrementing_part_index}`、`domain::sandbox_profile::{an_explicit_zero_price_prices_to_zero_and_is_metered, a_price_survives_its_override_entry}` |

**双向审查结论**：正向，ruling 94 的每一项（必填、0 允许、存量区分与标记、测试）都有改动或用例；反向，提交 `fix(sandbox): a profile's price is required ...` 的每处改动都追溯到上表；terraform `sandbox_profile` 两个价格属性改为 required 是同一裁定在客户端的对应，属范围内。不匹配项：无。派生必须写明价格（不再继承父价）是对"创建时必填"的字面执行，已回写设计 §8.23.6。

## 设计 ↔ 计划对照表补行（用户裁定 2026-12-06：ruling 86，docs-writeback lane）

**Spec:** docs/superpowers/specs/2026-10-31-rust-rewrite-design.md

主表沿用上文，未改动。本表登记 [用户裁定 2026-12-06：ruling 86]（来源审计 D-b，re-audit 2026-12-06b N16），实现提交 29eb3fe3445（lane authz-security-cleanups）。

| 设计条目 | 内容 | 任务 |
|---|---|---|
| §8.23.26 `search-tools` 行：成员列表路由 | 成员与 team_admin 经 `GET /admin/v1/search-tools/callable` 列出本团队可见的工具（本组织自有、授予本组织或本团队的全局工具），范围取 `visible_scope`，与 `authorize` 同一规则 | Task 32 补丁：`crates/api-http/src/admin/search_tools.rs`、`crates/app/src/inference/search/`；utoipa `TABLE_ROUTES`（`crates/api-http/src/admin/openapi.rs`） |
| §8.23.26 `search-tools` 行：字段收窄 | 每项只含 `id`、`owner_org_id`、`name`、`provider`、`info`，不含 credential id、params、fallbacks 与版本 | Task 32 补丁；用例 `app::inference::search::a_member_lists_only_its_teams_tools_with_callable_fields_and_writes_nothing` |
| §8.23.26 `search-tools` 行：授权与拒绝 | 其他团队或组织的工具不出现；viewer 与 project_admin 403；创建、修改、删除与授予仍只属 platform_admin / org_admin | Task 32 补丁：`authz_matrix.toml` 矩阵行；拒绝用例 `http_identity::admin_search_tools::a_member_lists_callable_tools_without_credential_or_settings_and_cannot_write` |
| §8.23.26 生成产物 | `console/openapi/admin.json` 与客户端 ops 由生成命令重建，不手改 | Task 32 补丁（已在合并中重新生成） |

**双向审查结论**：核对范围为设计 §8.23.26 `search-tools` 行的 ruling 86 段与提交 29eb3fe3445。正向，ruling 86 的路由、可见范围、字段收窄、拒绝角色与写操作归属各有一行；反向，该提交的每处改动都追溯到上表，无超范围项。不匹配项：无。

## 设计 ↔ 计划对照表补行（协调方按推荐裁定 2026-12-06：I2 / ruling 71、ruling 121，unpriced-families lane）

| 设计条目 | 计划任务 / 实现 | 状态 |
|---|---|---|
| §8.23.7 I2 价格判定：`price::rate` 唯一判定，`cost_per_query` 或两侧 token 单价，其余为 `PriceGap` | `domain::platform::agent::price::{AgentRate, PriceGap, rate, cost, upper_bound}`（`cost` 去掉恒 `None` 的自定义参数，删除 `is_token_priced`、`side`）；测试 `domain::agent::a_price_that_leaves_a_metered_unit_unrated_is_a_gap_and_a_free_agent_states_zero` | 已实现，待编译验证 |
| §8.23.7 I2 调用拒绝：`message/send`、`message/stream` 在护栏、prepare、上游之前以 `PRICE_MISSING` 拒绝，所有 backend；桥接 503 价格检查并入 | `app::agents::call::agent_rate`、`Ledger.rate`；测试 `app::agents::call::an_agent_without_a_full_price_is_refused_price_missing_without_a_budget_and_nothing_is_sent`、`app::agents::bridges::a_bridged_agent_that_cannot_be_called_is_refused_before_anything_is_admitted` | 已实现，待编译验证 |
| §8.23.7 I2 管理面：非 `model_group` 的 create/update 无完整价格 422 `price` | `api-http::admin::agents::spec_of`、`price_unstated`；测试 `http_identity::admin_agents::a_create_or_update_without_a_full_price_is_refused_422_naming_price_and_free_states_zero`；样例与测试请求体写明 `cost_per_query: "0"` | 已实现，待编译验证 |
| §8.23.6 ruling 121 DDL：`sandbox_profiles` 两价格列 NOT NULL 无缺省，删除 `price_unstated` 与 WARN | `scripts/schema.sql`；`infra-postgres::sandbox_profiles::ProfileDbRow`；`ports::platform::StoredSandboxProfile`；`api-http::admin::sandbox::SandboxProfileView`；测试 `app::sandbox::profiles::a_profile_row_without_a_price_is_refused_by_the_database`，直接写表的测试插入写明价格 | 已实现，待编译验证；`.sqlx`、openapi、schema.d.ts、client 待重新生成 |
| §9 `infra-postgres::schema::apply_schema`（re-audit I6）：参数改为 `&'static str` | `crates/infra-postgres/src/schema.rs` | 已实现，待编译验证 |

### 双向审查结论（I2、ruling 121、I6 补行）

**核对范围**：本节五行与设计 §8.23.7 I2 条、§8.23.6 ruling 121 条。**正向**：价格判定、调用拒绝、管理面、DDL、`apply_schema` 各一行。**反向**：提交 918329cb012、d355c3b2057、614a47c2520 的改动都追溯到上表。**不匹配清单**：无。

## 设计 ↔ 计划对照表补行（协调方按推荐裁定 2026-12-06：ruling 125，lane caps-refuse）

**Spec:** docs/superpowers/specs/2026-10-31-rust-rewrite-design.md

主表沿用上文，未改动。本表登记 [协调方按推荐裁定 2026-12-06：ruling 125]（来源 reaudit-2026-12-06c 附录 A 的 sandbox 违例行 I8、I9、I11）。

| 设计条目 | 内容 | 任务 |
|---|---|---|
| §8.23.6 turn `timeout_s`：网关拒绝 | `timeout_s` 大于 profile `max_turn_seconds` 在 turn 开始前 400，不改会话状态、不调 runner、不结算；等于上限照常运行 | Task 25 补丁：`crates/app/src/sandbox/session.rs`（`begin_turn` 新参数与 `profile_of`）、`crates/app/src/sandbox/turns.rs`；用例 `app::sandbox::turns::harness_turn_timeout_above_max_turn_seconds_is_refused_before_the_runner_is_called` |
| §8.23.6 turn 上限：runner 拒绝 | runner 对 `max_turns` 大于会话上限、`timeout_secs` 大于会话 `max_turn_seconds` 或任一为 0 返回 400 `turn_limits`，不再 `.min` 收紧；未给的值取会话上限 | Task 23 补丁：`crates/sandbox-runner/src/harness/session.rs`、`crates/domain/src/sandbox/harness_wire.rs`（`TURN_LIMITS_REFUSED`）；用例 `sandbox_runner::harness::harness_turn_timeout_above_max_turn_seconds_is_refused_and_starts_no_turn`、`sandbox_runner::harness::harness_turn_max_turns_above_the_session_cap_is_refused_and_starts_no_turn`，`max_turn_seconds_is_enforced` 改为不带 `timeout_s` |
| §8.23.6 turn 上限：错误映射 | runner 的 `turn_limits` 拒绝在网关答 400（turn 以 0 秒结算，会话回 idle），其他 runner 拒绝仍为 sandbox 不可用 | Task 25 补丁：`turns.rs::turn_error`；用例 `app::sandbox::turns::harness_turn_max_turns_above_the_session_cap_refused_by_the_runner_is_invalid_and_unbilled` |
| §8.23.6 profile `max_session_seconds` ≤ `harness.session_ttl`：写入期 | 登记、派生、更新超过时 400 `invalid_profile`（`ProfileInvalid::SessionLongerThanTtl`）；`session_ttl` 与会话服务同取 `p9_wiring::harness_session_ttl` | Task 20 补丁：`crates/domain/src/sandbox/profile.rs`（`within_session_ttl`）、`crates/app/src/sandbox/profiles.rs`（`SandboxProfileService::new` 第三参数、`checked`）、`crates/server/src/p9_wiring.rs`、`crates/server/src/startup.rs`；用例 `domain::sandbox_profile::a_profile_session_longer_than_the_session_ttl_is_refused_and_one_at_the_ttl_is_not`、`app::sandbox::profiles::sandbox_profile_max_session_seconds_above_the_session_ttl_is_refused`、`http_identity::admin_sandbox::a_profile_whose_max_session_seconds_is_above_the_session_ttl_is_refused_with_400` |
| §8.23.6 profile 超 `session_ttl`：建会话 | 已存 profile 超过时建会话 400 并记 ERROR `harness_profile_above_session_ttl`，不预占、不调 runner；删除 `.min(self.cfg.max_ttl)` | Task 21 补丁：`crates/app/src/sandbox/session.rs`（`DEFAULT_SESSION_TTL`）；用例 `app::sandbox::session::a_stored_profile_above_the_session_ttl_starts_no_session_and_reserves_nothing` |

**双向审查结论**：核对范围为设计 §8.23.6 中 ruling 125 的两段回写（turn 端点下的上限条目、profile 字段下的 `session_ttl` 条目）与 lane caps-refuse 的两个 sandbox 提交。正向，ruling 125 中 sandbox 的三项（`timeout_s`、`max_turns`、`max_session_seconds`）各有写入、拒绝与用例行；反向，两个提交的每处改动都追溯到上表，`harness_wire` 常量与 server 的两处接线是同一裁定的最小外围改动。不匹配项：会话 `max_turns` 只存于 runner，所以网关不能先于 runner 拒绝它（设计回写已写明）；处理为 runner 拒绝并由网关答 400，无需 DDL。

## 设计 ↔ 计划对照表补行（协调方按推荐裁定 2026-12-06：ruling 134，lane caps-refuse）

**Spec:** docs/superpowers/specs/2026-10-31-rust-rewrite-design.md

主表沿用上文，未改动。

| 设计条目 | 内容 | 任务 |
|---|---|---|
| §8.23.6 turn `max_turns` 由 runner 拒绝 | 接受，不加 DDL；网关 `timeout_s` 上限改为会话单轮上限（`session_turn_seconds`） | Task 25 补丁：`crates/app/src/sandbox/session.rs` `begin_turn` |
| §8.23.6 建会话 `timeout_s`：拒绝 | 0 按预检拒绝；大于 profile `max_session_seconds` 400，先于预占与 runner | Task 21 补丁：`session.rs::session_lifetime`；用例 `app::sandbox::session::a_session_timeout_of_zero_or_above_the_profile_is_refused_before_anything_is_reserved` |
| §8.23.6 建会话 `timeout_s`：收窄 | 预占、runner `max_lifetime_secs`、key 与会话 `expires_at` 用收窄值，发给 runner 的单轮上限不超过它 | Task 21 补丁：`session.rs` `create`；用例 `app::sandbox::session::a_session_timeout_narrows_the_lifetime_it_reserves_runs_and_expires_for` |
| §8.23.6 `harness_sessions.max_session_seconds` | DDL 新列（NOT NULL，无默认值）；`NewHarnessSession`/`StoredHarnessSession` 加字段；结算与回收的 `terms_of` 读会话自己的值 | Task 21 补丁：`scripts/schema.sql`、`crates/ports/src/platform.rs`、`crates/infra-postgres/src/harness_sessions.rs`；测试原始 INSERT 写明该列（`app::sandbox::profiles`、`infra_postgres::p9_schema`） |

**双向审查结论**：核对范围为设计 §8.23.6 两条 ruling 134 回写与提交 `fix(sandbox): a session's timeout_s narrows ...`。正向，裁定的接受、拒绝、收窄与存储各有一行与用例；反向，提交的 DDL、ports、infra-postgres 与 strict-scan 清单一行都追溯到上表。不匹配项：无。

## 设计 ↔ 计划对照表补行（协调方按推荐裁定 2026-12-06：ruling 130，closure-code-gaps lane）

| 设计条目 | 计划任务 / 实现 | 状态 |
|---|---|---|
| §8.23.12 表 `telemetry_reports`（id、window_start、window_end、report JSONB、created_at） | `scripts/schema.sql`（DDL 先行，索引 `(window_end, id)` 与 `created_at`） | 已实现，待编译验证 |
| §8.16 `platform_retention`：telemetry 报告按 `created_at` 过保留期删除，fence 开头 | Task 54/45 补丁：`ports::telemetry_reports::TelemetryReportStore`、`infra_postgres::telemetry_reports::PgTelemetryReportStore::purge_before`（query!）、`app::jobs::PlatformRetention.telemetry`、`server::startup` 装配；测试 `app::jobs::platform_retention::retention_job_deletes_telemetry_reports_past_their_retention_and_keeps_fresh_ones`（改用 query!，去掉 `allow(clippy::disallowed_methods)`） | 已实现，待编译验证 |
| §8.16 `[retention] telemetry_report_days`（默认 30，至少 1） | `server::config::PlatformRetentionSection`、`config/litellm.example.toml`；测试 `server::config::telemetry_report_retention_of_zero_days_is_refused_naming_the_key` | 已实现，待编译验证 |
| §A.3.10 #3 `cleanup_old_spend_logs` 的 telemetry 报告部分 | 同上用例写入该格 | 已回写 |
| §8.23.2 `enrich/stream` 开流前校验：权限、模板、enrichment、100 名上限、brand，拒绝 403/404/400，不开流、不调模型 | Task 13b 补丁：`PolicyTemplates::check_enrich`（一次性路由与流式共用），`PolicyTemplateFlows::check_enrich`，`api_http::admin::policy_templates::enrich_stream` 先调用；测试 `http_identity::admin_policy_templates::enrich_stream_refuses_a_member_an_unknown_template_and_bad_input_with_a_status_before_the_stream_opens` | 已实现，待编译验证 |

### 双向审查结论（ruling 130 补行）

**核对范围**：本节五行与设计 §8.23.12、§8.16 `platform_retention` 行、§9 `telemetry_reports` 行与 §9 末"未建表"段、§A.3.10 #3、§8.23.2 SSE 段的 ruling 130 注。**正向**：DDL、清理、配置、对等格、流式校验各一行。**反向**：改动文件（`scripts/schema.sql`、`ports/telemetry_reports.rs`、`infra-postgres/telemetry_reports.rs`、`app/jobs/platform_retention.rs`、`server/{config,startup}.rs`、`config/litellm.example.toml`、`app/policy/templates.rs`、`api-http/admin/policy_templates.rs`、上述测试）都追溯到上表。**不匹配清单**：无；报告的生产与 `/telemetry/*` 路由仍按 §16.1 第 3 项不适用，不在本计划内。

## 设计 ↔ 计划对照表补行（协调方按推荐裁定 2026-12-06：ruling 138，closure-code-gaps lane 第二轮）

| 设计条目 | 计划任务 / 实现 | 状态 |
|---|---|---|
| §A.3.13.1 `x-litellm-agent-id`：须是调用方 key 与 team 可调用的已注册 agent，否则 403，不发上游 | `app::agents::call::{reachable_agent, AgentCallGate, AgentReach}`（A2A card、调用与该头共用一处可达判定）；`PipelineServices.agents`，`pipeline::freeze` 在模型组解析之前判定；`server::startup` 装配 `PgAgentRepo` + `PgAgentGrants`；测试 `app::inference::request_control_effects::an_agent_id_header_naming_an_agent_the_team_may_not_call_is_403_and_reaches_no_upstream` | 已实现，待编译验证 |
| §A.3.13.1 `x-litellm-agent-id` 错误路径：头值不是 agent id、未注册、不在授权内回 403；注册表或授权读取失败回 503 | 同上（`AgentReach::may_call`） | 已实现，待编译验证 |

### 双向审查结论（ruling 138 补行）

**核对范围**：本节两行与设计 §A.3.13.1 `x-litellm-agent-id` 行的 ruling 138 注。**正向**：判定与错误路径各一行。**反向**：改动文件（`app/agents/{call,mod}.rs`、`app/inference/{services,pipeline}.rs`、`server/startup.rs`、`suite/app/inference/rig.rs`）都追溯到上表。**不匹配清单**：无。
