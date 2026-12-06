# P3 单次调用推理管道、Router 与核心 provider Implementation Plan

> **收尾勾选（2026-12-05，docs-closeout）**：按审计 `audit-final-2026-12-05.md` §F 判为 DONE 的任务，其步骤复选框已全部勾选；PARTIAL、NOT DONE、WAIVED、BLOCKED 的任务保持未勾选。勾选只表示代码与本机用例已交付，live 验收欠账不由勾选表示，见 `docs/superpowers/live-acceptance-register.md`。

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Call 形态（§4.2 第 1–9 步与第 10 步除请求日志外的部分）在真实 PG/Redis 上端到端成立：`/v1/chat/completions`、`/v1/completions`、`/v1/embeddings`、`/v1/messages`、`/v1/messages/count_tokens`、`/v1/models` 经 Router（候选选择、连续性域、亲和、重试、fallback、截止时间、流式提交点）、L1/L2 精确缓存（逐次授权）、协议桥接（18 个）与 15 个样板 provider 适配器（含声明式 spec 引擎）调用上游，AppError 按协议映射，官方 Node SDK 契约测试通过；同时落地 P2 转来的准入接线与终审遗留（S2、N2、PTU 统计族），并为 G3 的 k6 正式测量交付工具。

**Architecture:** 线协议类型进新 crate `litellm-protocol`（移植官方 `llms-types`，未知字段保留在 `extra`）；候选选择顺序、策略、连续性域、重试/截止时间、提交点状态机、请求级控制参数解析、通配匹配都是 domain 纯函数（100% 覆盖）；`ports` 新增 `provider`、`cache`、`health`、`plugin`、`continuity`、`telemetry` 模块；app 新增 `router`（100% 覆盖）、`bridge`（18 个桥接器，纯函数对）、`cache`、`plugins`、`inference`（`CallPipeline<E: CallEndpoint>` 编排 P2 的 `AdmissionService`，它是账本编排的唯一入口，D4）；infra 新增 `infra-providers-{core,openai,compat,anthropic,aws,google,azure-ai,native}` 与 `infra-cache-memory`，`infra-redis` 增加 L2 缓存与健康态，`infra-http` 增加流式响应体、K8s Service 连接层与录制钩子；`api-http` 增加推理路由与协议错误映射。任务分两部分：**Part A**（Task 1–31 与 Task 11b；11b 把 compat 适配器与 6 个 quirks 钩子的请求方向放进 Part A，使 Part A 有可调用的 provider，P-1）不依赖上游录制，现在即可全部测试通过；**Part B**（Task 32–44）需要真实上游（本机 ollama、15 个样板 provider 的凭证与录制、adr_007 基准环境），逐任务标注依赖。

**Tech Stack:** P2 依赖不变（Rust 1.98.0 edition 2024、tokio、axum 0.8、sqlx 0.8.6、redis 1.8、moka 0.12、reqwest 0.12、rust_decimal、jiff、tracing、aes-gcm、hkdf）。新增：`phf 0.11`（quirks 注册表，§7.4.4）、`globset 0.4`（spec 模型规则 glob）、`hickory-resolver 0.25`（K8s DNS，§8.14.1）、`blake2 0.10`（rendezvous，§8.14.1）、`prometheus 0.14`（指标注册表，暴露端点在 P8）、`async-stream 0.3`（适配器流）、`tokio-stream 0.1`、`hdrhistogram 7`（Task 31 `ttfb-probe`）；moka 增加 `future` 已在 P2 开启。**依赖由第一个使用它的任务加入 workspace 与本 crate**（控制方裁定，P-10；Task 1 已完成，不回补）。外部（Part B）：本机 ollama、15 个样板 provider 账户、Node ≥ 20 + npm（SDK 契约，`openai`、`@anthropic-ai/sdk` 版本锁定在 `package-lock.json`）、k6（G3）。

**Spec:** `docs/superpowers/specs/2026-10-31-rust-rewrite-design.md`（P3 覆盖：§4.1 SIGTERM 排空、§4.2、§4.3、§5.3 大请求体、§6.3 fallback 重新授权与通配解析 ④⑤、§6.5 `AppError` 与映射表、§7.1–§7.5（除 §7.4.6、§7.5.4）、§8.3、§8.4、§8.4.1、§8.4.2、§8.5（L1/L2 精确缓存）、§8.6、§8.9（请求/路由指标与 span）、§8.14.1、§8.15 来源编码（连续性所需部分）、§8.16 的 P3 任务行、§9 本阶段表、§11 路由/流式/缓存/桥接行、§12 protocol/providers/inference/cache-memory 行、§17 费用上界能力矩阵、附录 A.1（15 个样板）、A.2-g01/g03 与 g49 的三行、A.3.4（local、redis）、A.3.6（基础路由）、A.3.13（除 13.5）、设计 ADR-001/002/008/015/016/017/018/024/036/037）。路线图：`docs/superpowers/plans/2026-11-01-rust-rewrite-roadmap.md` 的 P3 节（含"P2 转来的准入接线"、G3 正式测量、PTU 统计族）、Global Constraints、"跨阶段的资源与编译纪律"、设计↔计划对照表中归 P3 的行。上一阶段：`docs/superpowers/plans/2026-11-01-rust-rewrite-p2-auth-admission-billing.md`（E-T21-1/2/4/5/6、E-T23-2、E-T24-1、E-FR-1 ⑩、E-G3-1）。性能：`docs/adrs/adr_007_performance_gates_and_benchmark_baseline.md`、`adr_022`。录制：`docs/adrs/adr_010_offline_replay_acceptance.md` §2–§4。参考源（只读）：`/Users/aidenpan/RustroverProjects/litellm`（`main` = `a713ed6bab`，下文 `REF/`）；官方 Rust crate 在 `REF/litellm-rust/crates/`（移植来源：`llms-types`、`llms`、`circuit-breaker`、`cache-memory`、`inference*`）。

## Global Constraints

- 工具链 `1.98.0`、edition 2024；**一切 cargo 命令带 `--profile release-fast`，并以 `lockf -k /Users/aidenpan/RustroverProjects/litellm/.worktrees/.cargo-compile.lock` 为前缀**（两轨共享一把锁，同一时刻只有一个编译）。
- **唯一测试入口** `cargo test --profile release-fast --test test_suite`（package `litellm-test-suite`）；测试只在 `tests/test_suite/`；生产代码无 `#[cfg(test)]`；测试临时目录在 `dist/test_suite/<用例名>/`。test-suite 用到的 crate 放 `[dependencies]`（P1 PF3）。本阶段**不建** `litellm-test-support`：router 与 bridge 的纯入口就是 `litellm-app` 的 pub API（P-12）。
- **不用模拟数据（D2）**：PG、Redis 一律真实服务；上游响应只来自本项目自己的真实录制（adr_010 §3）或 live 调用；上游故障只经网络层注入（`FaultProxy` 断流/延迟/复位、指向已关闭端口的 deployment），不伪造 provider 业务响应；价格来自内嵌目录经 P1 激活的版本。客户端请求由本项目编写（adr_010 §3 允许）；状态机测试可构造本项目协议类型的事件值（不是 provider 字节）。可替换的只有 `Clock`、`IdGen`。
- 每个库 crate 根 `#![deny(warnings)]`、`#![forbid(unsafe_code)]`；`cargo clippy --profile release-fast --workspace --all-targets -- -D warnings`；生产代码禁止 `unwrap/expect/panic!/todo!/unreachable!`、禁止 `let _ = fallible()`、禁止索引切片；无 dead code（自己的改动产生的孤儿同步清理）；SSOT：同一能力只有一个实现（无 `_v2`、无并存旧入口）。
- **分层**（§5.2，`xtask deps` 强制）：`protocol` 只依赖 util；domain 不依赖 protocol；`api-http` 只依赖 util/protocol/domain/app；`app` 不依赖任何 infra；`infra-providers-*` 只依赖 `infra-providers-core` 与公共 infra（http/cloud-auth/secrets），族 crate 之间互不依赖；需要的新 port 先加到 `ports`。新建 crate 同步更新根 `Cargo.toml` members（路线图"跨阶段纪律"）。
- **SQL**：只用 `sqlx::query!`/`query_as!`/`query_scalar!`；禁止动态 SQL 与 `SELECT *`；`.sqlx/` 经 `cargo run --profile release-fast -p xtask -- sqlx-prepare` 生成、`--check` 门禁。**DDL**：`scripts/schema.sql` 唯一，无迁移；顺序"改 `schema.sql` → `xtask db-reset dev` → 改 Rust → `xtask sqlx-prepare`"；DDL 变更单独先提交 `chore(db): <subject>`。timestamptz 与金额沿用 P2 Global Constraints（`ts_to_micros`/`ts_from_micros`、`Decimal`）。
- **共享 PG/Redis 安全**：只用名称匹配 `^litellm_rust_[0-9a-f]{8}_(dev|tpl|t_[0-9a-z]{26})$` 的库；Redis 键一律在 `lgwtest:<wstag>:` 下；禁止 `FLUSH*`、`KEYS`、`CONFIG SET`、`CLIENT PAUSE`、`DEBUG`、`SHUTDOWN`；故障注入只用 `terminate_own_backends`、`kill_client`、`unlink_case_keys`（ENVIRONMENT.md）。
- **Secret 纪律**：provider 凭证、请求级 BYOK key、key 明文只以 `SecretValue` 持有；绝不进入日志、span、错误文本、`Debug`、缓存键、录制文件（录制钩子捕获时即替换鉴权头，D22）。连接信息只在 git 排除的 `test-env.local.sh`。
- 不得执行 Python；不得阅读或移植 `REF/enterprise/` 与 `REF/litellm/proxy/enterprise/`；`xtask zero-python` 零命中。
- **xmlsec1 链接（P-25，已被 E-T21-0 取代）**：P6 的 SAML（P6 T21）改为纯 Rust 实现（bergshamra、uppsala、kryptering，vendored，见 adr_034），不再使用 samael，也**不链接 xmlsec1 与 libxml2**，P6 合入 A 之后的构建不增加系统库依赖与 bindgen 成本。xmlsec1 只出现在独立的交叉校验 CI 任务中，不进入 test-suite 的构建链。
- **检查点 CP（每任务一次，用户指令"不要频繁编译，可以阶段性编译验证"）**：迭代期只用 `lockf -k … cargo check --profile release-fast -p <crate>`；红灯以 `cargo check --profile release-fast -p litellm-test-suite --tests` 的编译失败（引用了尚不存在的符号）确认，不跑测试。任务完成时依次：`cargo fmt --all -- --check` → `cargo clippy …` → `xtask sqlx-prepare --check`（仅含 `query!` 的任务）→ `xtask zero-python` → `xtask deps` → （需要 `ServerProcess` 的任务）`cargo build --profile release-fast -p litellm-server` 放在最后一个构建 → **一次**过滤测试 `cargo test --profile release-fast --test test_suite <filter>`；测试运行前若 `sysctl -n vm.loadavg` 的 1 分钟负载 ≥ 30 则等待（E-T25-1：高负载丢请求）。报错一次读完、统一修复后只重跑一次。控制方每个合并检查点跑一次全量门禁，不按任务跑。
- **提交**：`<type>(<scope>): <subject>` + 空行 + 正文 + 空行 + `Co-Authored-By: Claude Opus 4.6 <noreply@anthropic.com>`；subject 小写开头；只在本地 `feature/rust-rewrite` 提交，不 push。

**编译次数预算**：Part A 代码任务（Task 1–9、11、11b、12–22、22b、23–31）每个 1 次 CP 测试运行（约 32 次增量编译 + 每任务若干 `cargo check`）；含 `query!` 的任务（2、9、11b、19、27）各加 1 次 `sqlx-prepare`；需要 server 子进程的任务（25、26、29）各加 1 次 `cargo build -p litellm-server`；Part B 每任务 1 次 CP（record 模式另跑 1 次，只在录制批次中）；Task 46 全量 clippy 1 + build 1 + test 1 + llvm-cov 1。超出时在该任务提交正文写明原因。

**执行顺序与双轨（P-9、P-10 修订）**：

- **轨 A（主工作树）**：1（已完成）→ 2 → 6 → 7 → 8 → 9（先 `chore(db)` 提交）→ 5 → 11 → 11b → 12 → 13 → 15 → 16 → 17 → 18 → 19 → 21 → 22 → 22b → 23 → 24 → 25 → 26 → 27 → 28 → 29 → 30。
- **轨 B（`.worktrees/rust-rewrite-trackb`）**：3（进行中，范围不变）→ 4 → 10 → 14 → 20 → 31。
- **跨轨依赖（门）**：3、4、14、20 → 1；20 → 9 且 20 → 5 合入（共用 `infra-http/src/client.rs`）；5 → 3、4 合入；11 → 10 合入；15 → 14 合入（共用 `ports/src/lib.rs`、`infra-redis/src/lib.rs`）；19 → 14；30 → 20、31 合入（共用 `infra-http/src/client.rs`、`xtask/src/{main.rs, lib.rs}`）；16 → 20 合入。6、7、8、10、17 不依赖 Task 1；7 → 6，8 → 7（`Timeouts` 定义在 7）；17 → 15 合入（P-8）。
- **与 P6（轨 C，`feature/rust-rewrite-trackc`，自轨 A HEAD 建，只吸收 A）的跨计划门（P-19、P-24）**：P6 Task 9′ 在 **P3 Task 7 合入 A 之后**开工（`app/src/auth/mod.rs` 链：P3 T7 → P6 T9′ → P3 T21）；P6 Task 9′ 必须在 **P3 Task 16 开工之前**合入 A（P3 T16/T21/T25 消费其 keyless `Principal`、认证 trait、`RequestContext` 与提取函数）；P6 Task 15 在 P3 Task 7 之后（`suite/app/tenancy.rs`）；P6 Task 30 在 P3 Task 26 合入 A 之后（迁移 T26 的准入装配点，P-23）；P6 Task 31 在 P3 Task 26 合入 A 之后（`STARTUP_STEPS` 插入 `license_evaluation`）；P6 的 samael 只在 P6 阶段末合入 A（P-25）。三轨共用同一把 `lockf` 锁。
- **Part B** 按凭证到位顺序：32（ollama）最先，33 是录制流程，34–39 各 provider，40–43 依赖其录制，44 依赖基准环境与 11b；45、46 收尾。
- **共享文件清单（P-9）**：可加法合并（只加 `mod`/`pub use`/members/依赖行，按 P1 流程机械合并后跑一次加锁的 `cargo check`）：根 `Cargo.toml`、`Cargo.lock`、`tests/test_suite/Cargo.toml`、`tests/test_suite/suite/main.rs`、`crates/ports/src/lib.rs`（5、9、14、15、16、17、18、19、21、27）、`crates/infra-redis/src/lib.rs`（14、15）、`crates/app/src/lib.rs`（15、18、19、21、27）、`crates/domain/src/lib.rs`（6、7、8、17）、`suite/domain/mod.rs`（6、7、8、17）、`suite/app/mod.rs`、`suite/infra_http/mod.rs`（5、20、30）、`xtask/Cargo.toml`；与 P6（轨 C）共享、按加法合并协议处理（P-24）：`scripts/schema.sql`（P6 只改尾部两块与 `event_outbox.kind`/`credentials.credential_kind` 的并集；两个 `chore(db)` 串行合入 A，控制方一次只做一个 `db-reset dev/tpl`，`.sqlx/` 冲突合并后重新 `sqlx-prepare`，`schema_meta` hash 用例合并后重跑）、根 `Cargo.toml`/`Cargo.lock`、`crates/server/src/startup.rs`（`STARTUP_STEPS` 由 P6 T31 在 P3 T26 之后修改）、`crates/api-http/src/lib.rs`、`crates/infra-http/src/lib.rs`（P6 只加 `txt.rs` 一行；`client.rs` 非加法链不变，P6 只消费 `OutboundClient` 公共 API）、`crates/infra-secrets/src/keyring.rs`（P6 T27 加 `SubkeyPurpose::Onboarding`，与 P3 T17 无文本冲突）。**非加法文件**（同一时刻只能有一个任务在改，已由上面的门保证）：`crates/infra-http/src/client.rs`（5 → 20 → 30）、`crates/app/src/router/mod.rs`（15 建 → 16 → 17）、`crates/app/src/auth/mod.rs`（P3 T7 → P6 T9′ → P3 T21）、`tests/test_suite/suite/app/tenancy.rs`（P3 T7 → P6 T15）、`xtask/src/{main.rs, lib.rs}`（31 → 30）、设计文档（10 → 45）、`crates/infra-postgres/src/catalog.rs`（2 → 11b）、`crates/infra-postgres/src/billing/settle.rs`（2 → 19）。**文件转目录**：`suite/domain/router.rs` → `suite/domain/router/mod.rs` 由 Task 6 完成；`suite/api_http.rs` → `suite/api_http/mod.rs` 由 Task 24 完成。

## Review Focus

设计隐含、主路径测试不会自然覆盖、最可能伤到使用者的五类情况，已作为测试加入所属任务：

1. **提交点之后的 OpenAI chat 流失败**：客户端已收到内容，上游断开。期望（group 未开启 `mid_stream_continuation` 或续写不合资格时）写一行 `data: {"error":{…}}` 后关闭连接，**不发** `[DONE]`、不重试、不 fallback；开启且合资格时续写的拼接不重复、不丢字（Task 22b、42，P-18）；提交点之前缓冲的 `role`/空 delta 元事件在发生重试时不泄漏。→ Task 22 `post_commit_failure_never_sends_done`、`pre_commit_meta_events_are_dropped_on_retry`；Task 43 用官方 SDK 复核。
2. **fallback 到调用方无权使用的组，以及该结果进入缓存**：同 team 两把 key（X/Y 与仅 X），第一把 fallback 到 Y 并写缓存。期望第二把 key 不命中该条目、Router 跳过未授权 fallback 目标、撤销 grant 后同一 key 也不再命中。→ Task 16 `fallback_target_without_grant_is_skipped`、Task 19 `cache_entry_from_unauthorized_fallback_is_a_miss`。
3. **旧散落控制字段与 `litellm` 对象的混用**：请求体顶层带 `num_retries`/`mock_response`/`api_base`，或头 `x-litellm-num-retries: 2` 与体 `litellm.num_retries: 3` 冲突。期望 400 并指出新参数名，`litellm` 对象永不进入上游请求体。→ Task 8 `legacy_root_fields_name_their_replacement`、`header_body_conflict_is_400`；Task 21 `litellm_object_never_reaches_upstream`。
4. **客户端中途断开**：非流式请求不取消上游、结算 `Authoritative`；流式请求取消上游并按 `PartialEvidence` 结算、不进入 uncertain。→ Task 21 `client_disconnect_does_not_cancel_non_stream`；Task 22 `stream_disconnect_settles_partial_evidence`（录制版在 Task 42）。
5. **熔断到期瞬间的并发请求**：多个实例同时看到 Open 到期。期望只有取得 `probe:{deployment}` 的一个请求被放行，其他请求视为仍冷却并走其他候选或 fallback。→ Task 15 `only_one_probe_after_open_expires`、Task 16 `probe_loser_routes_elsewhere`。

---

## P3 退出条件 → 测试

| 路线图退出条件 | 证明它的测试（任务） | 层 |
|---|---|---|
| 提交点前失败可重试/fallback | `app::inference::stream::pre_commit_failure_retries`（Task 22，FaultProxy 在首个内容事件前断流）；录制版 `e2e::recorded::pre_commit_overload_falls_back`（Task 42） | A / B |
| 提交点后失败按协议结束（chat/messages/responses） | `app::inference::stream::post_commit_failure_*`（Task 22）；SDK `sdk::stream_post_commit_error_*`（Task 43） | A / B |
| 提交点后中途续写（A.3.6 continuation_prefill，P-18） | `domain::router::continuation::*`、`app::inference::continuation::*`（Task 22b）；`e2e::recorded::streaming::mid_stream_continuation_*`（Task 42） | A / B |
| 全组熔断有/无 fallback | `app::router::all_cooling_without_fallback_is_429_or_503`、`all_cooling_with_fallback_switches`（Task 16）；HTTP 头 `api_http::inference::retry_after_is_earliest_recovery`（Task 25） | A |
| 连续性域（Codex 加密 reasoning、Claude thinking） | `app::router::continuity_*`（Task 16）、`domain::continuity::forged_provenance_is_ignored`（Task 17）；录制版 `e2e::recorded::claude_thinking_continues_on_bedrock`（Task 41） | A / B |
| 亲和 | `app::router::affinity_*`（Task 16）；录制版 `e2e::recorded::affinity_keeps_cache_read`（Task 41） | A / B |
| 缓存授权 | `app::cache::*`（Task 19） | A |
| `n>1` 桥接 400 | `app::bridge::n_gt_1_to_messages_is_400`（Task 12） | A |
| 18 个桥接器录制用例 | 请求方向 `app::bridge::b*`（Task 12、13）；响应与流方向 `app::bridge::recorded::*`（Task 40） | A / B |
| 请求级控制参数 | `domain::controls::*`（Task 8）、`app::inference::controls_*`（Task 21） | A |
| 通配 group | `domain::models::wildcard_*`（Task 7）、`app::models::wildcard_expansion`（Task 25）、`app::pricing::backfill_*`（Task 27） | A |
| 官方 Node SDK 契约（chat/messages 流式与错误） | 错误：`sdk::errors_*`（Task 29）；流式：`sdk::stream_*`（Task 43） | A / B |
| A.1 15 个样板 provider × P3 端点（D14：A.1 原生端点 ∩ Call 端点） | 请求方向：Task 11b（compat 6 个）；live/录制：Task 32、34–39 | A / B |
| A.2 Chat/Messages 能力域 | `api_http::inference::*`（Task 25）+ 各 provider 录制组 | A / B |
| A.3.4（local、redis） | `infra_cache::*`（Task 14） | A |
| A.3.6 基础路由（D16） | `domain::router::*`（Task 6、7）、`app::router::*`（Task 16）、`infra_http::k8s::*`（Task 20） | A |
| A.3.13（除 13.5，D17） | `domain::controls::*`（Task 8）、`app::inference::controls_*`（Task 21） | A |
| A.3.3.1 D-W1、D-T1、D-R1、D-H1、D-H2、D-B2、D-PTU1 改记已验收 | `api_http::admission_http::*`（Task 24） | A |
| G3 含 HTTP 往返的两个延迟上限 | 工具 `bench::g3_k6_smoke`（Task 31，本地 non_conforming，compat spec deployment 指向 `bench-upstream`）；正式报告 `docs/bench/2026-p3-g3-k6.md`（Task 44） | A / 环境 |
| §11 post_call/on_stream_chunk 拒绝 | `app::plugins::*`（Task 18，测试插件）——**该 §11 行保持"实现中"直到 P8 真实驱动通过**（P-13） | A（部分） |

**两层退出（D1，控制方已接受，以 Part A 自足为前提，P-16）**：**核心退出** = Part A 全部通过（含本地门禁），允许 P4 中不依赖录制的任务开工；**P3 退出**（路线图原义）另需 Part B 全部在 `LITELLM_TEST_MODE=release` 通过、G3 正式测量通过；此前 A.1/A.2 中依赖录制的行保持"实现中"。

---

## 用户需提供

凭证与连接信息只写入 git 排除的 `test-env.local.sh`（`export VAR=…`），测试经 `litellm_test_suite::live::evaluate` 读取；缺失时 `local` 记 skipped、`release`/`record` 失败。adr_010 §3：每个录制批次使用**专用凭证或专用项目**、闭合时间窗口、前后各 ≥ 10 分钟静默期，账户为按量标价；批次结束后 ≥ 72 小时由用户导出该窗口的用量（与费用，如有）CSV 放入批次目录（O2）。

| # | Provider / 依赖 | 凭证类型 | 环境变量 | 需要的录制（Task 33 流程，每格最少数见 adr_010 §2） |
|---|---|---|---|---|
| 0 | 网络与工具 | — | `LITELLM_TEST_NETWORK=1`；`node`/`npm` 在 PATH（SDK 依赖首次 `npm ci` 需联网）；`k6` 在 PATH | — |
| 1 | ollama（**无需付费凭证**，D3） | 无 | `LITELLM_TEST_OLLAMA_URL`（默认 `http://127.0.0.1:11434`）、`LITELLM_TEST_OLLAMA_CHAT_MODEL`（建议 `qwen2.5:0.5b`）、`LITELLM_TEST_OLLAMA_EMBEDDINGS_MODEL`（建议 `nomic-embed-text`） | live 直连（不入库录制也可验收）；可选录制 chat/tc/emb × stream/non_stream |
| 2 | openai | API key（专用 project） | `LITELLM_TEST_OPENAI_API_KEY`、`LITELLM_TEST_OPENAI_CHAT_MODEL`、`LITELLM_TEST_OPENAI_REASONING_MODEL`、`LITELLM_TEST_OPENAI_EMBEDDINGS_MODEL` | chat、responses（B2 目标）、emb × 两种模式；tools/并行 tools、结构化输出、图片输入、reasoning（含 encrypted_content）、`n>1`、`service_tier=flex`、长输入；401/400/404/上下文超限 |
| 3 | azure（OpenAI） | api-key + Azure AD client secret | `LITELLM_TEST_AZURE_OPENAI_ENDPOINT`、`LITELLM_TEST_AZURE_OPENAI_API_KEY`、`LITELLM_TEST_AZURE_OPENAI_API_VERSION`、`LITELLM_TEST_AZURE_OPENAI_CHAT_DEPLOYMENT`、`LITELLM_TEST_AZURE_OPENAI_RESPONSES_DEPLOYMENT`、`LITELLM_TEST_AZURE_OPENAI_EMBEDDINGS_DEPLOYMENT`；AD 复用 `LITELLM_TEST_AZURE_TENANT_ID`、`LITELLM_TEST_AZURE_CLIENT_ID`、`LITELLM_TEST_AZURE_CLIENT_SECRET` | 同 openai（两种鉴权各一批） |
| 4 | azure_ai | api-key | `LITELLM_TEST_AZURE_AI_ENDPOINT`、`LITELLM_TEST_AZURE_AI_API_KEY`、`LITELLM_TEST_AZURE_AI_CHAT_MODEL`、`LITELLM_TEST_AZURE_AI_CLAUDE_MODEL` | chat、msg（Claude）× 两种模式；错误 4 类 |
| 5 | anthropic | x-api-key | `LITELLM_TEST_ANTHROPIC_API_KEY`、`LITELLM_TEST_ANTHROPIC_MODEL`、`LITELLM_TEST_ANTHROPIC_THINKING_MODEL` | msg、chat（原生）、ct × 两种模式；thinking+signature、cache_control 5m/1h 写与读、tools、图片、PDF；`overloaded_error`（仅机会录制） |
| 6 | bedrock | AWS access key（专用账户） | `LITELLM_TEST_BEDROCK_REGION`、`LITELLM_TEST_BEDROCK_ACCESS_KEY_ID`、`LITELLM_TEST_BEDROCK_SECRET_ACCESS_KEY`、`LITELLM_TEST_BEDROCK_CONVERSE_MODEL`、`LITELLM_TEST_BEDROCK_CLAUDE_MODEL` | chat（Converse）、msg（Invoke Claude）、ct；cachePoint；thinking（同族续接） |
| 7 | vertex_ai | GCP 服务账号 JSON | 复用 `LITELLM_TEST_GCP_SA_JSON_PATH`；`LITELLM_TEST_VERTEX_PROJECT`、`LITELLM_TEST_VERTEX_LOCATION`、`LITELLM_TEST_VERTEX_GEMINI_MODEL`、`LITELLM_TEST_VERTEX_CLAUDE_MODEL`、`LITELLM_TEST_VERTEX_EMBEDDINGS_MODEL` | chat（Gemini）、msg（Claude）、emb、ct；thoughtSignature、grounding |
| 8 | gemini（AI Studio） | API key | `LITELLM_TEST_GEMINI_API_KEY`、`LITELLM_TEST_GEMINI_CHAT_MODEL`、`LITELLM_TEST_GEMINI_EMBEDDINGS_MODEL` | chat、emb |
| 9 | mistral | Bearer | `LITELLM_TEST_MISTRAL_API_KEY`、`LITELLM_TEST_MISTRAL_CHAT_MODEL`、`LITELLM_TEST_MISTRAL_EMBEDDINGS_MODEL` | chat、emb；quirks 改写点各 1 |
| 10 | cohere | Bearer | `LITELLM_TEST_COHERE_API_KEY`、`LITELLM_TEST_COHERE_CHAT_MODEL`、`LITELLM_TEST_COHERE_EMBEDDINGS_MODEL` | chat（v2）、emb（含 `max_batch=96` 拆批） |
| 11 | deepseek | Bearer | `LITELLM_TEST_DEEPSEEK_API_KEY`、`LITELLM_TEST_DEEPSEEK_CHAT_MODEL`、`LITELLM_TEST_DEEPSEEK_REASONER_MODEL` | chat、msg（`/anthropic`）；cache hit/miss |
| 12 | xai | Bearer | `LITELLM_TEST_XAI_API_KEY`、`LITELLM_TEST_XAI_CHAT_MODEL` | chat；reasoning tokens |
| 13 | groq | Bearer | `LITELLM_TEST_GROQ_API_KEY`、`LITELLM_TEST_GROQ_CHAT_MODEL` | chat；`response_format`→tool 改写 |
| 14 | fireworks_ai | Bearer | `LITELLM_TEST_FIREWORKS_AI_API_KEY`、`LITELLM_TEST_FIREWORKS_AI_CHAT_MODEL`、`LITELLM_TEST_FIREWORKS_AI_EMBEDDINGS_MODEL` | chat、emb |
| 15 | together_ai | Bearer | `LITELLM_TEST_TOGETHER_AI_API_KEY`、`LITELLM_TEST_TOGETHER_AI_CHAT_MODEL`、`LITELLM_TEST_TOGETHER_AI_EMBEDDINGS_MODEL` | chat、emb |
| 16 | G3 基准环境（adr_007 §2） | 环境 | `LITELLM_BENCH_GATEWAY_HOSTS`、`LITELLM_BENCH_PG_ADMIN_URL`、`LITELLM_BENCH_REDIS_URL`、`LITELLM_BENCH_UPSTREAM_HOST` | k6 运行 3 次（Task 44） |
| 17 | 录制审阅人 | 人 | — | adr_010 §1：`expect.toml` 由录制者以外的人审阅（用户指定） |

**不需要付费凭证即可真实运行的部分（D3）**：ollama（本机 OSS 服务，需用户安装并拉取模型）；各 provider 的"无效凭证 → 401/403"错误样本只需网络（`LITELLM_TEST_NETWORK=1`）即可录制，但仍走 Task 33 的批次流程；网关自身产生的错误（402/403/429/503/400）不需要任何上游（Task 24、29）。

---

## 文件结构

```
/
├── Cargo.toml*                               # members + workspace 依赖（phf、globset、hickory-resolver、blake2、prometheus、async-stream、tokio-stream）
├── scripts/schema.sql*                       # Task 9（D26、D27、D28）
├── config/litellm.example.toml*              # [inference] [router] [cache] [ratelimit] [http.record]（Task 26）
├── crates/
│   ├── protocol/src/{lib.rs, extra.rs, chat.rs, completions.rs, embeddings.rs, responses.rs, models.rs,
│   │                 messages.rs, generate_content.rs, interactions.rs, a2a.rs, sse.rs}          # Task 3、4
│   ├── domain/src/
│   │   ├── router/{select.rs, strategy.rs, continuity.rs, affinity.rs}                     # Task 6（ContinuityDomain 唯一定义）
│   │   ├── router/{retry.rs, commit.rs, unavailable.rs, error_class.rs, timeouts.rs, fallback.rs}、router/continuation.rs（22b）  # Task 7（UpstreamErrorClass、Timeouts、FallbackPolicy 唯一定义）
│   │   ├── router/policy.rs、cache.rs        # Task 9（RoutingPolicy、Endpoint/K8sEndpoint、DeploymentParams、CachePolicy）
│   │   ├── admission/models.rs*              # 通配 ④⑤ 与 WildcardPolicy（Task 7）
│   │   ├── controls/{mod.rs, rules.rs, legacy.rs}   # A.3.13（Task 8）
│   │   ├── continuity.rs                     # 来源编码明文格式（Task 17）
│   │   ├── usage/detail.rs*                  # EndpointFamily::Provisioned（Task 2）
│   │   └── cost/backfill.rs                  # 补价差额（Task 27）
│   ├── ports/src/{provider.rs(5), cache.rs(14), health.rs(15), plugin.rs(18), continuity.rs(17), telemetry.rs(21), models.rs(9), clock.rs*(16 RandomDraw), catalog.rs*(11b), config.rs*, billing.rs*, secrets.rs*}
│   ├── app/src/
│   │   ├── billing/mod.rs*                   # D4：删除 Billing，保留 settle_item_* 与 ManualResolution
│   │   ├── router/mod.rs                     # Task 15 建模块根（P-8）
│   │   ├── router/{health.rs(15), candidates.rs(16), provenance.rs(17)}
│   │   ├── bridge/{mod.rs, select.rs, lossy.rs, b1.rs … b10c.rs}      # Task 12、13、40
│   │   ├── cache/{mod.rs, key.rs}            # Task 19
│   │   ├── plugins/mod.rs                    # Task 18
│   │   ├── inference/{mod.rs, services.rs, pipeline.rs, stream.rs, chat.rs, completions.rs, messages.rs,
│   │   │              embeddings.rs, count_tokens.rs, models.rs, controls.rs}   # Task 21–23、25；continuation.rs（22b）
│   │   ├── error.rs                          # AppError（Task 24）
│   │   ├── pricing/backfill.rs               # Task 27
│   │   ├── secrets/team_sealer.rs            # D41（Task 19）
│   │   └── jobs/{discovery.rs, probe.rs, backfill.rs}   # Task 27、32
│   ├── infra-http/src/{client.rs*, stream.rs, k8s.rs, record.rs}   # Task 5、20、30
│   ├── infra-providers-core/src/{lib.rs*, error.rs, transport.rs, stream.rs, params.rs, retry_after.rs}  # Task 5
│   ├── infra-providers-compat/src/{lib.rs*, spec.rs, validate.rs, bound.rs, params.rs}                  # Task 11
│   ├── infra-providers-compat/{src/{adapter.rs, quirks/{mod.rs, mistral.rs, deepseek.rs, xai.rs, groq.rs, fireworks_ai.rs, together_ai.rs}}, specs/*.toml}  # Task 11b（请求方向）、39（响应方向与录制）
│   ├── infra-providers-openai/src/{lib.rs*, chat.rs, responses.rs, embeddings.rs, azure.rs}         # Task 34（lib.rs 由 Task 1 建）
│   ├── infra-providers-anthropic/src/{lib.rs*, messages.rs, chat.rs, count_tokens.rs}              # Task 35
│   ├── infra-providers-aws/src/{lib.rs*, converse.rs, invoke.rs, count_tokens.rs}                  # Task 36
│   ├── infra-providers-google/src/{lib.rs*, gemini.rs, vertex.rs, embeddings.rs}                   # Task 37
│   ├── infra-providers-azure-ai/src/lib.rs*                                                        # Task 38
│   ├── infra-providers-native/src/{lib.rs*, cohere.rs, ollama.rs}                                  # Task 32、38
│   ├── infra-cache-memory/src/lib.rs                                                               # Task 14
│   ├── infra-redis/src/{cache.rs, health.rs, lua/{health_*.lua}}                                   # Task 14、15
│   ├── infra-postgres/src/{billing/*, catalog.rs*, snapshot.rs*, models.rs(9), pricing.rs(27), team_deks.rs(19)}  # Task 2、9、11b、19、27
│   ├── infra-secrets/src/provenance.rs                                                             # Task 17（KeyRing::derive_subkey）
│   ├── infra-telemetry/src/metrics.rs                                                              # Task 21 建注册表，Task 28 补名与折叠
│   ├── api-http/src/{inference.rs, error.rs, ops.rs*}                                              # Task 24、25
│   └── server/src/{config.rs*, startup.rs*, providers.rs}                                          # Task 26（11b 的 compat 适配器为 Part A 唯一注册项）
├── xtask/src/{replay.rs, bench_upstream.rs, ttfb_probe.rs}, xtask/bench/g3_hot_account.js         # Task 30、31
└── tests/test_suite/
    ├── src/faults.rs                                                                               # Task 5（FaultProxy，P-2）
    ├── src/{replay.rs, sdk.rs}                                                                     # Task 30、29
    ├── sdk/{package.json, package-lock.json, cases/*.mjs}                                          # Task 29
    ├── fixtures/replay/<provider>/<family>/<mode>/<sample_id>/                                     # Task 33 起
    └── suite/{protocol/, domain/router/(6 转目录), domain/controls.rs, app/{router,bridge,cache,plugins,inference}/, infra_providers/, infra_cache/, api_http/(24 转目录), e2e/, sdk.rs}
```

（`*` = 修改已有文件。）

---

## 设计方决定（**[设计方决定]**，用户已授权；均在对应任务落地，Task 45 回写设计与路线图）

| # | 决定 | 理由 / 代价 | 任务 |
|---|---|---|---|
| D1 | **两层退出**（控制方已接受，前提 = P-1、P-2、P-4、P-7 落地后 Part A 自足）：核心退出 = Part A 全通过；P3 退出 = 另加 Part B 在 `release` 模式通过与 G3 正式测量。核心退出后 P4 中不依赖录制的任务可开工。Task 45 回写路线图三处：P3 入口（凭证与录制改为 Part B 入口）、P3 退出（A.1 范围按 D14 收窄）、**P4 入口**（"P3 退出"改为"P3 核心退出；依赖录制的 P4 验收另需 P3 退出"） | 凭证未到位时不阻塞全部工作；代价：P4 可能在 P3 适配器未验收时依赖其接口，接口由 Part A 冻结 | 全部、45 |
| D2 | 测试数据规则见 Global Constraints；`ReplayUpstream` 只回放录制字节，`FaultProxy` 只做连接层故障（断流于第 k 帧、延迟、RST），提交点前 `overloaded_error` 只用机会录制样本 | §11"故障由网络代理、进程终止注入，不伪造 provider 业务响应"、adr_010 §3 | 5、22、30、42 |
| D3 | ollama 是唯一不需付费凭证的样板 provider：用户本机安装并拉取模型后以 live 直连验收（Task 32），它也是首个端到端路径 | 用户已确认的 15 个之一；无费用 | 32 |
| D4 | **E-FR-1 S2：`AdmissionService` 是调用路径账本编排的唯一入口**；删除 `app::billing::Billing`；其 `settle_end`/`settle_partial` 的定价逻辑改为纯函数 `billing::settle_item_for_end(op, end, detail, &Pricing) -> Result<SettleItem, BillingError>`、`billing::settle_item_partial(op, e, admitted_prompt, detail, &Pricing) -> Result<SettleItem, BillingError>`，由管道组装后交 `AdmissionService::settle`；人工结案移入 `billing::ManualResolution<R>::{resolve_as, resolve_not_executed_as}`（不是调用编排） | 两个入口会各自演化出不同的补偿/租约语义；`AdmissionService` 已承担许可、租约与补偿 | 2 |
| D5 | **E-FR-1 N2**：infra-postgres 所有 id 生成（operation、event、reservation、outbox、catalog、end user、partition 报告）改经构造时注入的 `Arc<dyn IdGen>`；删除 infra 中全部 `Ulid::new()` | §11 只有 `Clock`/`IdGen` 可替换；回放需要确定性 id | 2 |
| D6 | **E-T24-1：引入 `EndpointFamily::Provisioned`**（持久化名 `provisioned`），PTU 固定成本计提改用它 | PTU 不是 chat 调用，按族统计计入 chat 会虚增 chat 用量；加法变更、无存量数据（删除重建） | 2 |
| D7 | **[用户裁定 2026-12-06：ruling 77] 已取代：客户端输出上限超过容量时 400 拒绝并写明上限，不收紧；用例 `chat_max_tokens_above_capacity_is_refused_with_the_limit_named`。** 原文：| D7 | **E-T21-5：发往上游的 `max_tokens` 一律用收紧后的输出上界**（`AdmissionService::max_output` 的结果，按 spec `output_cap_param` 改名）；客户端值被收紧时写 trace `litellm.output_cap_tightened = true`；parity 用例 `chat_max_tokens_above_capacity_is_tightened` 记录与旧系统（原值透传）的差异 | §8.2"必须将输出限制实际传给上游"——上界所用的值必须是上游执行的值；附录 A.3.3.1 增 D-T5 行 | 21、45 |
| D8 | **E-T21-2/E-T23-2：`[ratelimit] fail_open`（默认 false）随请求路径接线**；`LocalLimiter` 的存活实例数由 server 中一个每 15 s 的循环读 `InstanceRegistry::live_instances(ttl)` 写入 `watch::Sender<u32>`（与心跳同周期，读失败保持上次值并 WARN） | 唯一读者在 P3 才有调用方 | 26 |
| D9 | **E-T21-4：`x-litellm-priority` 与 `litellm.priority`**（A.3.13.1，`Narrow`）解析为 class 标签填入 `CallPlan.requested_class`；只能降级由 domain `effective_class` 保证；头体冲突 400 | 单一来源 | 8、21 |
| D10 | **AdmissionFailure / AppError → HTTP**（E-T21-1）：错误码只取 `AdmissionFailure::code()`；`unavailable()` → 503 `server_error`/`api_error`；`InvalidPlan` → 500 并记 ERROR `invalid_plan`；429 写 `Retry-After`（整数秒，向上取整）与 `retry-after-ms`，`reset_at` 写 `x-ratelimit-reset-*`，`limit_is_zero` 不写两者；限流头取最紧作用域（P2 `RateLimitHeaders`）；完整映射表见 Task 24 | §4.3、§6.5、A.3.3.1 | 24 |
| D11 | **E-T21-6 `lease_ttl` 校验**：P3 的 dispatch 前时延上界 `pre_dispatch_bound = cache.lookup_timeout + 2 × postgres.admission_statement_timeout`；要求 `billing.lease_ttl ≥ 10 × pre_dispatch_bound`，否则 `check-config`/启动退出码 2、`error_kind = lease_ttl_below_pre_dispatch_bound`；P5 guardrail 超时加入同一函数 `inference::pre_dispatch_bound` | "远大于"取 10 倍；只有一个计算点 | 26 |
| D12 | 新 crate：`litellm-protocol`、`litellm-infra-providers-{core,openai,compat,anthropic,aws,google,azure-ai,native}`、`litellm-infra-cache-memory`（Task 1 已建骨架）；**不建 `litellm-test-support`**（P-12：`app::router`/`app::bridge` 是 `app` 的 pub 模块，test-suite 已依赖 app，test-support 只会是同一路径的第二入口；控制方以 Task 1 修正轮删除该 crate；Task 45 回写 §5.1/§11"等确有非 pub 访问需求时再建"）；`infra-plugins`、`infra-providers-{media,search,vector,agents}` 不在 P3 建立 | §5.1 | 1、45 |
| D13 | **家族以附录 A.1 为准**（§7.3.2"A.1 是唯一权威表"），修正 §7.3.8 表：xai、groq、fireworks_ai、together_ai、mistral、deepseek 为"OpenAI 兼容·有差异"（spec + quirks 钩子）；**ollama 为原生协议**（`infra-providers-native`，`/api/chat`、`/api/generate`、`/api/embed` NDJSON，usage 来自 `prompt_eval_count`/`eval_count`，模型列表 `/api/tags`），不走 `/v1` 兼容端点 | §7.3.8 与 A.1 矛盾，A.1 是声明的权威（控制方已接受，P-14） | 11b、32、39、45 |
| D14 | A.1 样板行的 P3 验收范围 = **A.1"原生端点"列 ∩ Call 端点 {chat, msg, tc, emb, ct}**，另加 resp（openai、azure、xai 的原生 resp 在 P3 作为 B2/B4 桥接目标验收；`/v1/responses` 端点在 P4）（P-14）。由此新增归属：fireworks_ai、together_ai 的 tc（Task 11b 请求方向、Task 39 录制）、xai 的 resp（同上）、ollama 的 tc（Task 32）、openai/azure 的 tc（Task 34）；其余原生端点（img、stt、batch、files…）随 P4 端点族验收，行状态在全部端点验收前保持"实现中"并在备注列出已验收端点 | 路线图 P4"provider 覆盖由 P5 补全" | 32–39、45 |
| D15 | A.2-g01/g03 路由：`/v1/chat/completions`、`/v1/completions`、`/v1/embeddings`、`/v1/messages`、`/v1/messages/count_tokens`、`/api/event_logging/batch`（§8.23.13）在 P3；`/openai/deployments/{model}/{chat/completions,completions,embeddings}` 与 `/engines/{model}/…` 作为 SDK 形态别名支持（模型取自路径，体中 `model` 不同则 400）；`/queue/chat/completions` 记"不适用（由 `/v1/chat/completions` + `litellm.priority` 取代，排队在 P9 §8.24.8）"；moderations、rerank 归 P4 | §2.1 不要求同路径；别名不是"无 `/v1` 前缀别名" | 25、45 |
| D16 | A.3.6 归属：P3 = 6 个命名策略（simple-shuffle、least-busy、latency、cost、usage v1/v2）、tag 过滤（由 P9 `router::tag_routing` 落地，domain `select` 不重复）、deployment_affinity、encrypted_content_affinity、prompt_caching_deployment（`prompt_prefix` 亲和）、endpoint_eligibility（协议过滤）、io_token/model_rate_limit（P2 已交付）、kubernetes_pod_discovery、fallback 事件、health state、response headers、deployment metrics；provider-budget-routing、budget_limiter、savings_baseline、lar1、request_priority 排队、search_api_router → P9；responses_api_deployment → P4；**continuation_prefill（提交点后换 deployment 以 assistant prefill 续写）→ P3，Task 22b**（[用户决定] "P3 就实现"，P-18；修订 §8.3 提交点规则，细节见 D46）；其 Responses 客户端协议部分随 `/v1/responses` 在 P4 | §8.3 经用户决定修订 | 16、22b、45 |
| D17 | A.3.13：P3 对 13.1–13.4、13.6–13.9 的**每一行**实现解析、放行规则与拒绝；效果的消费方在后续阶段的行（`x-litellm-agent-id` → P9、语义过滤头 → P7、`search_tool` → P9、`x-litellm-disable-callbacks`/trace 命名/脱敏 → P8、`fastest_response` 并发对冲 → 本阶段 Task 22（Committer 层）与 Task 32/42（真实流式上游））在 P3 记"实现中（解析已验收，效果归 Pn）" | 解析与权限必须在入口一次做对 | 8、21 |
| D18 | **桥接测试拆分**：请求方向（客户端请求 → 目标请求 + 有损报告 + R5 reject/drop）用本项目编写的客户端请求在 Part A 测试；响应与流方向以真实录制在 Task 40 测试 | §7.5.5 的"真实录制"约束只能约束上游字节 | 12、13、40 |
| D19 | `litellm-protocol` 对 generateContent、interactions、a2a 只定义桥接器 B8–B10 需要的请求/响应子集（未知字段进 `extra`），完整端点类型随 P4/P9 扩展同一模块 | 不预建无消费方的类型 | 4 |
| D20 | `PluginChain` 语义以 test-suite 中实现 `ports::plugin::Plugin` 的测试插件验证（控制方有条件接受，P-13）：① 测试插件只放在 `tests/test_suite`；② §11"post_call/on_stream_chunk 拒绝"行保持"实现中"，直到 P8 真实驱动通过；③ Task 45 把窄例外写回 §11："没有事务语义、且本阶段没有生产实现的 port 可在 test-suite 中实现"（`RandomDraw` 同属非事务 port，D43） | §11"只有 Clock/IdGen 可替换"针对财务语义 port | 18、45 |
| D21 | 亲和读取与第 3 步限流脚本**并发发出**（`tokio::join!` 两个 port 调用），而非同一 pipeline 对象；并发性在管道层观察（用例在 Task 21） | 两者是不同 port（`HealthStore`、`RateLimiter`），串行往返仍为 1 轮，满足 §10 | 21 |
| D22 | 录制钩子：`infra-http::record::ExchangeRecorder` 由引导配置 `[http.record] dir` 开启（默认关闭，开启时启动 WARN 并每小时重复），捕获时即把 `authorization`、`x-api-key`、`api-key`、`x-goog-api-key`、`cookie`、`set-cookie`、URL query 中的 `key` 替换为 `<redacted>`；`xtask replay-import` 做账户/项目 id 占位替换并写 adr_010 布局，`xtask replay-scan` 是 secret 扫描门禁（命中即非零退出，纳入 CP） | §11 录制由出站 HTTP 层完成；双重脱敏 | 30 |
| D23 | 回放：fixture 中 deployment 的 `Endpoint::Url` 指向 `ReplayUpstream` 的回环地址（platform_admin 放行的全局 deployment，§8.14）；**所有原生适配器都尊重 deployment 的 base_url 覆盖**（Bedrock 的 runtime endpoint、Vertex 的 API endpoint 同样） | 回放与 live 走同一代码路径 | 30、34–39 |
| D24 | SDK 契约：`tests/test_suite/sdk/` 是锁定版本的 Node 项目；test-suite 以子进程 `node cases/<name>.mjs` 运行；`node_modules` 缺失时先 `npm ci`（需 `LITELLM_TEST_NETWORK=1`），node 不存在时 `local` skipped、`release` 失败 | §11；不依赖 Python | 29、43 |
| D25 | K8s 测试：DNS 以 P1 先例的固定 `NameResolver` 提供答案；连接测试的 pod 地址取本机非回环接口地址（UDP connect 取 `local_addr`，无报文），没有该地址时 skipped | 分支禁止 loopback（§8.14.1） | 20 |
| D26 | DDL（Task 9）：`model_groups` 加 `kind`、`routing_policy jsonb`、`cache_policy jsonb`、`wildcard jsonb`；`deployments` 加 `upstream_model`、`protocol`、`weight`、`region`、`tags`、`params jsonb`；新表 `discovered_models`、`catalog_provider_specs`、`price_backfill_state`、`price_backfill_applied`；`spend_events` 加 `kind`、`adjusts_event_id`、`requested_group_id`、`served_group_id`、`cache_hit`、`mock`、`routing_decision` | §6.3、§7.4.3、§8.4.2、§8.5、§8.7.1 | 9 |
| D27 | `RoutingPolicy`、`CachePolicy`、`WildcardPolicy`、`DeploymentParams` 是 domain 类型（serde，`deny_unknown_fields`），jsonb 列只经它们读写；管理 API 写入在 P10，P3 测试以 `query!` 写 fixture 行（P2 D37 先例） | 单一 schema 来源 | 9 |
| D28 | 内置 spec 随目录版本固定：激活价格目录版本时同事务写入当时全部内置 spec 的 `(spec_id, spec_hash, content)` 到 `catalog_provider_specs`；spec 内容由 server 从 `infra_providers_compat::BUILTIN_SPECS` 取出、经 `CatalogStore` port 的参数 `specs: &[StoredSpec]` 传给 infra-postgres（infra-postgres/infra-catalog 不依赖 compat，P-6）；operation 的 `price_version` 因此固定 spec 契约；运行时只用与该版本 hash 一致的 spec（不一致 → 该 deployment `Unboundable` 并 ERROR） | §7.4.3 [设计方决定]；7.4.6 追加 spec 归 P5 | 11 |
| D29 | 指标经 `ports::telemetry::Metrics` 记录（trait 与真实 `prometheus` 注册表实现在 Task 21 建立，Task 28 只补指标名、折叠规则与 span，P-2），`infra-telemetry` 实现；`/metrics` 端点在 P8；标签白名单 `model_group`、`provider`、`deployment`、`status_class`、`protocol`、`bridge`、`field`、`control`，组织私有资源折叠为 `org_private` | §8.9 基数约束 | 28 |
| D30 | §17 费用上界与未知用量核对能力矩阵写入设计 §7.3.8 新小节"样板 provider 能力矩阵（实现期回写，P3）"，每格注明依据（官方文档 URL + 核对日期）；适配器与 spec `[cost_bound]` 只能引用矩阵中的值 | §17 要求在适配器实现前确认 | 10 |
| D31 | G3 k6：`xtask bench-upstream`（adr_007 §4 固定时延基准上游，非测试数据；**只用于基准，永不作为任何功能测试的 provider**，P-17）、`xtask ttfb-probe`、`xtask/bench/g3_hot_account.js`；网关经一个 compat spec deployment（Task 11b 的 `CompatAdapter`）调用基准上游；本地冒烟标 `non_conforming`，正式运行由用户在 adr_007 §2 环境执行；不达标按 adr_007 §7 | 路线图 P3"G3 正式测量" | 31、44 |
| D32 | embeddings 超过 `max_batch`：各子批是同一请求的 fan-out part（P2 ADR-027），主调用准入事务一次建立全部 part；任一子批失败整体失败，已成功子批照常结算 | §7.2、§11 2+1 事务行 | 23 |
| D33 | count_tokens：`AdmissionShape::COUNT_TOKENS`；anthropic/bedrock/vertex 原生，其余用 `Tokenizer`：tokenizer 名经 `Capabilities.tokenizer: Option<&'static str>` 暴露（映射表在 `infra-providers-core::params`，由适配器填写；app 只读 `Capabilities`，从不依赖 infra-providers-core，P-6）并加 `x-litellm-token-count: estimated`；不经重试/fallback | §7.2、§8.4 | 23 |
| D34 | `/health/backlog`（不对普通租户 key 开放：需 `[server] drain_token`（`X-Drain-Token`）或平台管理员作用域，E-T25-1 S4，计划原文"需推理 key"作废）返回 `{in_flight_requests, admitted_requests, rejected_requests}`（本实例计数）；`/health/drain`（默认 404，`[server] drain_token` 配置后启用，`X-Drain-Token` 常量时间比较，错 → 401）把实例置为关停中并等待在途请求排空或 `shutdown_grace`，返回 `{status:"drained", drained_requests}`；`/health/shared-status`（同样不对普通租户 key 开放，条件同 backlog）返回 Redis 健康态与探活锁状态 `{shared_health_enabled, redis_available, cooling_deployments}` | 对等 `REF/litellm/proxy/health_endpoints/_health_endpoints.py:1829、2362、2385` | 25 |
| D35 | 上游模型信息刷新（§8.16 每实例 300 s，只对声明 `remote_model_info` 的 compat deployment）：15 个样板无声明者，推迟到 P5 | 不建无消费方的循环 | 45 |
| D36 | 主动探活：探活 operation 以系统 principal（deployment owner 的 `platform-system`/`org-system` team，P2 D30）走同一 `AdmissionService`，作用域固定 `probe`，`origin = system`，不受租户预算约束 | §8.3 | 32 |
| D37 | 补价重算 `price_backfill`（admin_only，每 10 min）：读 `price_override_versions` 中 revision 大于 `price_backfill_state` 的最新覆盖，对保留期内 `price_missing = true` 的 `spend_events` 生成 `kind = spend_adjustment` 事件（新 event_id，`adjusts_event_id` 指向原事件，原事件不改），同事务更新 rollup 与账户 settled；以 `(adjusts_event_id, overrides_revision)` 唯一保证幂等 | §8.4.2.3；覆盖价写入的管理 API 在 P10 | 27 |
| D38 | 连续性来源编码密钥 = P1 已有的 `KeyRing::derive_subkey(kek, SubkeyPurpose::SourceEncoding)`（设计 §8.13，`info = "litellm-subkey-v1|source_encoding"`），不新增派生；解密依次尝试已加载的全部 KEK（轮换期间）；实现为 `ports::continuity::ProvenanceSealer`，`infra-secrets` 实现（P-5） | §8.13、§8.15；SSOT | 17 |
| D39 | `fastest_response`（A.3.13.1，group 策略 `{max_parallel, hedge_delay_ms}`）：对冲 attempt 各自独立 operation 与预占；首个越过提交点者胜出，落败者取消上游并按 `PartialEvidence` 结算 | A.3.13.1 安全约束原文 | 22 |
| D41 | L2 缓存加密在 app 层：`app::secrets::TeamSealer`（`Envelope` + 新 port `TeamDekRepo` 读写 P1 的 `team_deks`），`CacheStore` 只存不透明字节；L1 进程内存明文 | infra-redis 不能依赖 infra-postgres/infra-secrets 之外的团队 DEK 来源；单一加密点 | 14、19 |
| D42 | provider 端口方法返回 `BoxFuture`（对象安全），因为 `ProviderRegistry` 需要按 `ProviderId` 动态分派；其余新 port 沿用 P1 的 `impl Future + Send` | §7.2 用 `async_trait` 表达同一意图；不引入 async-trait 宏 | 5 |
| D43 | `ports::clock::RandomDraw { fn draw(&self) -> u64 }`，生产实现 `app::OsRandom`（`rand::rngs::OsRng`），Router 的 `weighted_random` 取样经它；测试可替换（非事务 port，与 D20 同一 §11 例外条款） | domain 无 RNG；确定性测试需要可控抽样 | 16、45 |
| D44 | 共享 SSOT 类型（P-3）：`domain::router::UpstreamErrorClass`、`domain::router::Timeouts { connect, ttft, idle, total_non_stream }`、`domain::router::FallbackPolicy`（Task 7）、`domain::router::ContinuityDomain { Credential(CredentialId), ProviderFamily(String) }`（Task 6）、`domain::admission::models::WildcardPolicy`（Task 7）各只定义一次；ports（`UpstreamError.class`、`Call.timeouts`）、Task 8 的 `ControlContext`、Task 9 的 `RoutingPolicy`、Task 17 的 `Provenance` 都引用它们 | domain 不能依赖 ports；避免两套映射 | 5–9、17 |
| D45 | embeddings 的 deployment 级收窄：`DeploymentParams.embeddings_max_batch: Option<u32>`，只能 ≤ 适配器 `Capabilities.max_batch`（§7.4.7 只允许收窄） | Task 42 需要可配置的 `max_batch = 1`；不放宽契约 | 9、23、42 |
| D46 | 提交点后中途续写（[用户决定] P3 实现 + [设计方决定] 细节，P-18）：group 级 `RoutingPolicy.mid_stream_continuation`（默认 false，对等参考）；资格、候选顺序（同组其余 → fallback 链，只取 `Capabilities.assistant_prefill`）、预填编码、输出上界扣减、拼接规则、协议范围（P3：chat、messages；P4：responses）、桥接（目标协议须支持预填、单跳、无 Lossy）、计费（切断 attempt `PartialEvidence` + 续写新 operation 独立准入，账本规则与语句数不变）、缓存（续写响应不写缓存）全文见 Task 22b | §8.3 原规则对开启的 group 放宽；参考行为见 Task 22b 调研 | 22b、42、45 |
| D40 | 指标与 span 名：`request` → `admission` / `router.attempt` (`attempt_index`) → `provider.call`；GenAI semconv 字段 §8.9；本阶段指标见 Task 28 | §8.9 | 28 |

### 控制方裁定（计划审核时）

（计划审核时填写。）

## 预检裁定（执行前）

编写本计划时对照 `feature/rust-rewrite` @ `79f5eb5f63` 的代码核对：

| # | 发现 | 裁定 | 任务 |
|---|---|---|---|
| PF1 | `AdmissionService` 在 server 中尚未装配（E-T23-2：唯一调用方在 P3）；`LocalLimiter::new(watch::Receiver<u32>)` 已接受存活实例数 | Task 26 装配并接 D8 循环 | 26 |
| PF2 | `app::billing::Billing` 的调用者只在 test-suite（`suite/app/billing/*`、`infra_postgres/billing/admit.rs`、`infra_redis/limiter_diff.rs`） | D4 迁移这些用例到 `AdmissionService` 或 `settle_item_*` + repo，不保留 `Billing` | 2 |
| PF3 | infra-postgres 中 `Ulid::new()` 14 处（billing/admit、mod、settle、catalog、end_users、partitions） | D5 全部替换 | 2 |
| PF4 | `ports::config::{ModelGroupRow, DeploymentRow}` 无路由字段；`model_groups`/`deployments` 无对应列 | D26、D27 扩展 | 9 |
| PF5 | `OutboundResponse` 只有 `bytes_limited`，无流式读取 | Task 5 加 `into_stream` | 5 |
| PF6 | `resolve_model_group` 返回 `Option<ModelGroupId>`，调用者在 `app::auth`/`app::admission` | Task 7 改为返回 `Option<ResolvedModel>` 并迁移调用点（SSOT，不并存两个函数） | 7 |
| PF7 | 无 `litellm-test-support`；`xtask deps` 已能分类 `protocol`、`test-support`、`infra-providers-*` | 被 P-12 取代：不建 | 1 |

**预检扫描裁定（控制方，2026-11-02，依据 `.superpowers/sdd/2026-11-02-rust-rewrite-p3-inference-router-providers/preflight-scan.md`，计划 @ `dc072d3702`）**：

| # | 内容（what） | 理由（why） | 代价（cost） | 落地位置 |
|---|---|---|---|---|
| P-1 | 新增 **Task 11b**（不重编号）：`CompatAdapter` 与 6 个 quirks 钩子的**请求方向**、6 份内置 spec、`builtin_specs_validate`、目录固定 spec 移入 Part A；Part A 的管道用例（Task 21、22、24–26、29）、Task 31 冒烟与 Task 44 都以 compat spec deployment 调用上游；Task 39 只留响应方向与录制 | Part A 原先没有任何 provider 实现，核心退出不可达；T11 的内置 spec 校验需要已注册的钩子 | 11b 提前写 6 个钩子的请求方向，响应方向随录制补齐 | 11、11b、21、26、31、39、44、D1 |
| P-2 | `FaultProxy` 移到 Task 5；`ports::telemetry::Metrics` trait 与真实 `prometheus` 注册表移到 Task 21；Task 28 只补指标名、折叠规则与 span | 先用后建的顺序错误；不允许空 Metrics | Task 5、21 变大 | 5、21、28、30、D29 |
| P-3 | SSOT：`UpstreamErrorClass`、`Timeouts`、`FallbackPolicy`（Task 7）、`ContinuityDomain`（Task 6）、`WildcardPolicy`（Task 7）只在 domain 定义一次，ports 与其他任务引用；Task 7 不再依赖 Task 9 的类型 | domain 不能依赖 ports；同义枚举会分叉 | Task 8 依赖 Task 7 | 5–9、17、D44 |
| P-4 | Task 5 明确定义 `DeploymentView`、`ResolvedCredentials`、`FrozenRequest`、`ListedModel`；Task 9（DDL）在执行顺序上移到 Task 5 之前（DDL 仍单独先提交 `chore(db)`） | 接口必须先于使用者冻结 | 轨 A 的 5 推后到 9 之后 | 5、9、执行顺序 |
| P-5 | D38 改用 P1 `KeyRing::derive_subkey(kek, SubkeyPurpose::SourceEncoding)`，删除新 info 字符串 | 设计 §8.13 与既有代码就是 SSOT | 无 | 17、D38 |
| P-6 | 分层：内置 spec 经 `CatalogStore` port 的 `specs: &[StoredSpec]` 参数由 server 传给 infra-postgres；tokenizer 映射经 `Capabilities.tokenizer` 暴露，app 不读 `infra-providers-core` | `xtask deps` 白名单（infra-postgres 不能依赖 compat；app 不能依赖 infra） | port 签名多一个参数 | 5、11b、23、26、D28、D33 |
| P-7 | `discovered_models` 读写端口 `ports::models::DiscoveryRepo` 与 `infra-postgres/src/models.rs` 移到 Task 9；Task 32 只加发现任务 | Part A（Task 25）不能依赖 Part B | 无 | 9、25、32 |
| P-8 | `app/src/router/mod.rs` 与 `pub mod router` 由 Task 15 创建；Task 16 改为 Modify；Task 17 在 Task 15 合入后才开始（并移到轨 A） | 避免两轨同时创建同一模块根 | 17 不再并行 | 15、16、17、执行顺序 |
| P-9 | 共享文件清单写全（见"执行顺序与双轨"）；`suite/domain/router.rs` 转目录归 Task 6，`suite/api_http.rs` 转目录归 Task 24；重新分轨：轨 A = 2、6、7、8、9、5、11、11b、12、13、15–19、21–30；轨 B = 3（进行中，范围不变）、4、10、14、20、31；非加法文件由跨轨门保证同一时刻只有一个任务在改 | 原计划只承认 3 个共享文件 | 轨 B 任务数减少 | 执行顺序、6、24 |
| P-10 | 跨轨依赖：3、4、14、20 → 1；20 → 9（及 5 合入）；`hdrhistogram` 由 Task 31 自己加入依赖（Task 1 已完成，依赖由首个使用者加入）；6、7、8、10、17 不依赖 Task 1 | 控制方裁定 | 无 | 执行顺序、31、Tech Stack |
| P-11 | 命名：统一 `PipelineServices`（删除 `InferenceServices`）；`RandomDraw` 在 Task 16 定义（D43）；K8s 端点类型统一为 `K8sEndpoint`（Task 9 定义，`Endpoint::K8sService(K8sEndpoint)`，Task 20 消费）；Task 15 复用 P2 的 `pressure_key` 与窗口计数器脚本；Part B 任务 32、34–38 对 Task 1 已建的 `lib.rs` 写 Modify | 一个概念一个名字 | 无 | 9、15、16、20、25、32、34–38 |
| P-12 | (a) 本阶段不建 `litellm-test-support`；控制方以 Task 1 修正轮删除该 crate；本计划从文件结构、Task 1、各 Interfaces 删除；Task 45 回写 §5.1/§11 | 空壳门面，app 模块已 pub | 以后需要时增量新建 | 1、12、16、45、D12 |
| P-13 | (b) D20 有条件接受：§11"post_call/on_stream_chunk 拒绝"行保持"实现中"到 P8；Task 45 把窄例外写回 §11 | §11 规则针对财务 port | P8 需重跑该行 | 18、45、D20 |
| P-14 | (c) D13 接受；D14 范围改为"A.1 原生端点 ∩ Call 端点"，fireworks/together 的 tc、xai 的 resp、openai/azure/ollama 的 tc 有了归属 | D13 已判 §7.3.8 非权威 | Task 11b、34、39 范围增加 | 11b、32、34、39、D14 |
| P-15 | (d) D16 的 continuation_prefill：待用户裁定 → **已由 P-18 结案** | 附录 A 对等是用户决定 | — | D16、45 |
| P-16 | (e) D1 接受（以 Part A 自足为前提）；Task 45 同时修订路线图 P4 入口 | 路线图、设计、计划三者一致 | 无 | D1、45 |
| P-17 | 其他：`bench-upstream` 只用于基准，永不作为功能测试 provider；Task 22 的对冲用例与 Task 26 的 SIGTERM 用例需要真实流式上游，移到 Task 32（ollama live）/Task 42（录制），Part A 只保留 Committer/domain 层断言；Task 35 的机会样本用例缺样本时写入 `skipped.tsv`（原因 `no opportunistic sample (adr_010 §2)`），从不静默通过；另补 scan 第 2 节列出的 Files 遗漏（T2、T5、T7、T9、T11、T24、T27），Task 44 依赖补 11b，Task 42 的 `max_batch` 来源为 D45 | D2；adr_010；Files 完整性 | 无 | 2、5、7、9、11、22、24、26、27、32、35、42、44、D31、D45 |
| P-18 | **continuation_prefill 在 P3 实现**（[用户决定] 2026-11-02"P3 就实现"；细节 [设计方决定]，D46）：新增 Task 22b（紧随 Task 22，轨 A）；§8.3 提交点规则对开启 `mid_stream_continuation` 的 group 修订为"可在另一个可用 deployment 上以已写出文本作 assistant 预填继续，客户端看到一条不中断的流"，其余情况原规则不变；参考行为调研写入 Task 22b；Part A 测 domain/Committer 与经 compat 的续写出站请求，真实中途断流的端到端在 Task 42（录制流 + FaultProxy）；A.3.6 该行归 P3；Task 45 回写 §8.3 修订、§8.5（续写响应不缓存）、§7.2 `Capabilities.assistant_prefill`、附录 A.3.6 行 | 附录 A 对等是用户决定；用户选择实现而非"不适用" | P3 增加一个任务；§8.3 多一条分支；客户端协议 responses 的续写随 P4 | 16、22b、42、45、D16、D46 |
| P-19 | **与 P6 的跨计划轨道**：P6 在新轨 C（`feature/rust-rewrite-trackc`，自轨 A HEAD 建，只吸收 A）；P6 Task 9′（keyless `Principal`、`Caller::External`、`IdentityProviderId`、`net::client_ip`、`AuthError::{LicenseRequired, Unavailable, CsrfFailed}`、`RequestContext`、认证 trait、`api_http::auth::credentials`、`client_ip::request_context`、`[server.trusted_proxies]`）在 P3 Task 7 合入 A 之后开工，并在 P3 Task 16 开工之前合入 A | 让 P3 Part A 在最终认证接口上一次写成；P6 留在轨 B 会与 P3 轨 B 互相覆盖 | P3 Task 16 起等待 P6 T9′ | 执行顺序、16、21、25 |
| P-20 | E-T3-1 一致化：Task 5 `FrozenRequest.body` = 类型化协议请求（大字段 `Box<RawValue>`）+ 原始字节 `raw: Bytes`，不用 `Arc<Value>`；Task 4 的 `Image`/`Document` 块复用 Task 3 的共享 `ContentSource` | E-T3-1 ③⑦（§5.3 只解析一次） | 无 | 4、5 |
| P-21 | Task 6 `affinity_key` 收 `Option<ApiKeyId>`；keyless principal 不做 key 亲和 | P6 X2：`Principal.key` 变为 `Option` | 无 | 6、16 |
| P-22 | Task 21 `Inbound { creds: Option<Credentials>, ctx: RequestContext, … }`，`PipelineServices<A>` 对 P6 T9′ 的认证 trait 泛型，从不命名 `ApiAuthenticator<…>` 或 P2 `Authenticator`；Task 24 映射表显式列出 `LicenseRequired → 403 license_required`、`Unavailable → 503`、`CsrfFailed → 403 csrf_failed`，状态码/code 单一函数；Task 25 不实现凭证与 IP 提取，调用 P6 T9′ 的唯一实现 | P6 X3–X5：单一认证入口与提取 SSOT | Task 21、24、25 依赖 P6 T9′ | 21、24、25、26 |
| P-23 | Task 26 的 `AdmissionService` 装配点由 P6 Task 30 迁移（优先级份额经 `admit` 等待 gate 运行时；`Gate` 非泛型、`AdmissionService` 不加泛型参数） | P6 X9 | P6 T30 改 P3 T26 的代码 | 26 |
| P-24 | 与 P6 共享文件：`scripts/schema.sql`、根 `Cargo.toml`/`Cargo.lock`、`server/src/startup.rs`（`STARTUP_STEPS`）、`api-http/src/lib.rs`、`infra-http/src/lib.rs` 按加法合并协议；`suite/app/tenancy.rs` 顺序 P3 T7 → P6 T15；`app/src/auth/mod.rs` 链 P3 T7 → P6 T9′ → P3 T21；两个 `chore(db)` 串行合入 A | P6 X6–X8、X10–X13 | 控制方串行做 `db-reset` | 执行顺序、9、26 |
| P-25 | 已被 E-T21-0 取代：P6 的 SAML 为纯 Rust 实现，合入 A 后构建不链接 xmlsec1（Global Constraints） | P6 X7 | 无新增系统库依赖 | Global Constraints |
| P-26（P6 Task 9′ 交付后的接口对齐，**[设计方决定]**） | 以 P6 已交付的名字为准：认证 trait 为 `app::identity::api_auth::ApiAuthentication`（Task 21、25；不再称 `InferenceAuth`）；`AuthError::LicenseRequired { feature: FeatureId }`，响应 JSON 字段名仍为 `feature_id`（Task 24）；Task 25 调用 `api_http::client_ip::request_context(&Parts, peer: SocketAddr, &TrustedProxies, route, identity_header_names)`，`route` 取自 `MatchedPath`，`identity_header_names` 在 P6 Task 24 之前为 `&[]`，`peer` 取自 `ConnectInfo<SocketAddr>`（Task 25/26 挂载首个认证路由时启用 `into_make_service_with_connect_info`）；`api_http::auth::credentials()` 返回 `Result<Option<Credentials>, _>`，Task 25 先把错误映射为 401 再填 `Inbound.creds: Option<_>`，冲突 key 头导致的 401 记日志；Task 26 以 `ApiAuthenticator::new(Arc<Authenticator<..>>)` 构造，`TrustedProxies` 取自 `ServerSection::trusted_proxies()`，不得直接调用 P2 的 `authenticate_key`/`authenticate_key_admin`（P6 E-T9p-1 改名后由 R-9 扫描把关）；Task 6/16 的 `affinity_key(Option<ApiKeyId>)` 与交付一致 | Task 21、24、25、26 |

## 执行期裁定（回写）

| 编号 | 裁定 | 影响的任务 / 章节 |
|---|---|---|
| E-T3-1（Task 3 复审，**[设计方决定]**） | ① `RawValue` 字段经 `serde_json::from_value` 可反序列化（`raw_value` 特性），删除相反的文档说法并加 `from_value` 用例；② SSE 编码只有 util 一处实现：util 提供不出错的 data 行写入函数，`SseCodec::encode` 与 protocol 共用，事件名含换行一律报错；③ `chat::ContentPart::Document` 在 Task 3 补回，其来源类型 `ContentSource` 在 protocol 的共享模块定义，Task 4 复用不重定义；④ Responses 的大字段（`Message.content`、`FunctionCallOutput.output` 等）按 §5.3 只解析一次：每个 item 先解析为 `RawValue`，读取 `type` 后构造类型化结构，大字段保持 `Box<RawValue>`；⑤ 上游缺失的 usage 计数为 `Option<u64>`，不补 0，网关不对客户端编造计数；⑥ 可选字段的显式 `null` 在响应方向原样保留（SDK 契约测试依赖）；⑦ Task 5 的 `FrozenRequest.body` 不用 `Arc<Value>`：持有类型化协议请求（大字段为 `RawValue`）与原始请求字节，不建 `Value` 树 | Task 3、4、5、12、13、21、22、29 |
| E-T4-1（Task 4 复审，**[设计方决定]**；实现者改派 opus） | ① 线格式以官方文档与设计为准，不得自造：messages 的 `ContentBlock` 是枚举（`Text`、`Image(ContentSource)`、`Document(ContentSource)`、`ToolUse`、`ToolResult`、`Thinking{thinking,signature}`、`RedactedThinking`、`Other(Box<RawValue>)`），按 `responses::Item` 的先读 `type` 再构造的方式解析；`Tool.input_schema` 可选（server tool 无此字段）；`stop_reason`/`stop_sequence` 用 `Nullable`；`StreamEvent` 含未知事件兜底、`citations_delta`、携带 usage 的 `message_delta`/`message_stop`，所有 usage 计数 `Option<u64>`；② `RawValue` 不得放进 internally tagged 或 untagged 枚举（缓冲后失败）：流事件与 a2a、generate_content 一律先读 tag 再从文本构造；③ chat：`ContentPart` 加兜底变体（未知 `type` 原样往返，`parsed_content()` 不报错），`chat::Response.usage` 与 `responses::Response.usage` 改 `Nullable` 并有 `"usage": null` 往返测试；④ generate_content 用 camelCase（`usageMetadata`、`inlineData`、`generationConfig`）；interactions 是 Gemini Interactions（`model`|`agent`、`input`、`background`、`previous_interaction_id`，设计 B9），不是 OpenRouter 形状；a2a 用真实线格式（`kind` 判别、`file{bytes|uri}`、`Task{id,contextId,status}`），三者的 `KNOWN_FIELDS` 与结构体字段一致；⑤ 测试补齐：count_tokens、tool_use/tool_result、image/document、message_delta usage、未知流事件、generate_content 响应、interactions、a2a 真实样例，cache_control `ttl` 用官方值 `"1h"`；⑥ 样例来自官方文档或设计，不得凭空构造字段；允许读取参考仓库的非 enterprise 部分核对线格式 | Task 4、5、12、13 |
| E-T6-1（Task 6 复审，**[设计方决定]**） | ① 候选因冷却被滤光的组按 §8.3 一律视为限流：`FilterReason::CoolingDown` 计入 `all_rate_limited`（429），与触发冷却的原因无关，`HealthState` 不记触发原因；禁用与冷却混合的组不算限流（503）；② `continuity_outcome(input: &SelectionInput, now_ms, ttft_remaining_ms, policy: ContinuityPolicy)` 的签名被接受，取代任务书中的形式；③ `usage_based` 按剩余 tpm 最大排序（§8.3），v1 与 v2 都跳过已耗尽的部署（与参考实现 `lowest_tpm_rpm.py` 一致），rpm 的 `remaining == 0` 边界与参考实现的差异由 Task 45 写回设计；④ 标签只做"匹配任一"，参考实现的 "default" 标签池与正则标签 P3 不移植（§8.3、A.3.13.1 未要求），Task 45 注明；⑤ `ContinuityDomain` 同时在 `domain::router` 重导出，Task 16、17 使用该路径；⑥ 探测败者得到 `WaitUntil(now)`，Task 16 不得据此自旋；`prefix_messages` 的规范化由调用方负责 | Task 6、7、15、16、17、45 |
| E-T4-2（Task 4 修复轮，**[设计方决定]**） | ① Anthropic `input_tokens` 与两个缓存计数按接口类型为 `Nullable<u64>`（"数字或 null"，null 原样回写，缺失仍为缺失，任何路径都不补 0；计费边界经 `.value()` 取 `Option`），E-T4-1 ⑤ 在此处以线格式为准；② `chat::ContentPart::Other` 为 per-variant untagged，已知 `type` 而内容畸形时落入 `Other` 原样透传，由上游校验，桥接器遇到时按"不支持"拒绝，不静默转换；③ A2A 按 0.3 线格式（`kind` 判别），v1.0 的差异（去掉 `kind`、`pushNotificationConfig` 更名）留给 P9 §8.23.7 实现 A2A 时处理；④ messages 的 `temperature`/`top_k`/`top_p` 保留（桥接 B8 与其他宿主仍使用）；⑤ 标签读取辅助函数在 `protocol::common`，`responses::Item` 与 messages 共用 | Task 4、12、13、P9 |
| E-T7-1（Task 7 复审，**[设计方决定]**） | ① `fallback_chain`：分类链非空时只用分类链，为空时才用通用链（与参考实现 `router.py` 一致，"优先于" 解释为替代而非拼接）；`BadRequest` 无 fallback；每组只尝试一次；② 抖动：调用方给出 `jitter_permille ∈ [0,2000]`，因子 `j/1000` 在封顶之后相乘，结果区间 `[0, 2×max_ms]`，Task 16 须在一处文档化 `RandomDraw` 到该区间的映射并按剩余预算收紧每次尝试的超时；③ `Retry-After` 为下限，仅在该类别仍有重试次数时生效；预算判定严格 `now + ceil(delay) < deadline`；④ `all_unavailable` 在无恢复时间时 `retry_after_s = 0`，Task 24 此时不写 `Retry-After` 头（或改接口为 `Option`）；⑤ 通配符解析按 §8.4.2.2 ①–⑤：私有层先于全局层，层内最长前缀、平局取先出现者，allow/deny 匹配捕获的模型名，不含 `*` 的条目只匹配一个模型，第一个命中即停止（deny 排除后不再向下一层回退），team 别名指向通配 group 时解析为 `None`；⑥ 交给后续任务：Task 9 给 `Timeouts` 加 serde（`timeouts.rs` 列入 Modify，无 DTO 孪生）、校验 allow/deny 条目（`gpt-*-mini` 不得静默当作字面量）、拒绝指向通配 group 的 team 别名；Task 15/16 决定冷却 `FailureClass` 与 `UpstreamErrorClass` 的唯一映射位置 | Task 7、9、15、16、24 |
| E-T14-1（Task 14 复审，**[设计方决定]**） | ① 删除仅测试使用的 `MemoryCache::weighted_bytes()`，淘汰测试经行为断言（写入超过容量，旧条目被淘汰）；② `CacheStore::get` 返回的 `CacheEntry.ttl_s` 是**剩余**存活秒数（`cache_get.lua` 同时返回 PTTL，向上取整），L2 命中写入 L1 时不会使存活期翻倍；③ `ttl_s` 类型为 `NonZeroU32`，零 TTL 不可表示，删除两个存储中各自的零 TTL 检查；Task 19 的接口按此消费；④ 驱逐策略取 LRU（使淘汰顺序确定且可测），不照搬参考 POC（Mutex/HashMap/BinaryHeap、按条数限制、九个 trait，与 moka 字节加权方案冲突），任务书中"移植"一词按此理解；⑤ 零 TTL 的语义 §8.5 未定义，按"不可缓存"在 Task 19 的调用方处理（不调用 `put`） | Task 14、15、19 |
| E-T10-1（Task 10 完成，**[设计方决定]**） | 矩阵已写入设计 §7.3.8 末尾（`d8f0878e07`，B 轨道）。① 输入上界取自"估算类"count_tokens（anthropic、azure_ai Claude、vertex 多模态）时加默认 10% 安全余量，配置项 `cost_bound.estimate_margin_permille`（默认 100）；真实用量超出上界时 P2 账本按 R8 照实结算，余量只影响预占量；② 5xx/529 不列入 `proven_zero`（三家文档均无"不计费"原文），走未知用量核对；③ 推理 token 是否计入输出上限"未声明"的 provider，开启推理的请求在硬预算作用域下得到 `Unboundable`（402 `cost_unbounded`，失败关闭，§17），无硬预算时不受影响；④ 文档缺失的格（azure_ai chat 参考页 404，Azure 侧 resp/tc）保守记 `output_cap_enforced = false`，Part B 录制时复核；⑤ Task 45 回写：§7.4.5 的 `cap × n` 按协议补乘数（Gemini `candidateCount`，OpenAI tc 的 `best_of` 与数组 prompt）；§6.4 补 Gemini `toolUsePromptTokenCount`；ollama 的 usage 来源为 `upstream`；Bedrock 与 ollama 的输出上限默认无限，网关必须注入；together 的 `context_length_exceeded_behavior` 固定为 `error`；⑥ mistral/cohere/groq/together 的流式 usage 与 mistral 错误码文档未写明，矩阵记 `estimated`/空集，由 Task 39 录制核实 | Task 5、10、21、32–39、45 |
| E-T8-1（Task 8 复审，**[设计方决定]**，安全） | Task 8 本任务：① priority：`ControlContext` 携带 `effective_class` 的输入（team、key、key_allowed、shares），Widening = `effective_class(...) != requested`，合法降级不再被拒；② `GroupFlag::SmartRoutingHints` 与仅头部字段（`x-litellm-min-quality-tier`、`adaptive-router-model`；Open 类头 agent-id、semantic-filter）按类型解析，不再忽略；③ `is_never_forwarded` 公开为唯一定义，补全 `proxy-*`、`x-forwarded-*`、`forwarded`、`via`、`x-real-ip`、`trailer`、`expect`、`proxy-connection`、`content-encoding`、`content-type`、`openai-organization`、`openai-project`、`x-goog-*`、`x-goog-user-project`、`x-amz-*`、`x-ms-*`、`ocp-apim-subscription-key`、`anthropic-api-key`、`cookie2`，并拒绝非 token 头名与含 CR/LF/NUL 的值；它是管理员白名单也不能突破的底线，不是第二个事实来源；④ BYOK `api_base` 在 `validate` 中做格式检查（仅 http/https、必须有 host、无 userinfo/query/fragment），`Debug` 不得打印 userinfo/query；IP 段检查不放进 domain（infra-http `UrlPolicy::check_url` 已有）；⑤ legacy 名称在 `litellm` 内有后继参数时错误信息指明新参数；`ControlError::Invalid` 与 `ControlContext.group_cache_ttl` 被接受（`Invalid` 只带路径不带值）。**计划修订（控制方）**：Task 9 校验 `forward_headers` 时调用 `is_never_forwarded`，并定义 `allowed_request_tags`（测试 `allowed_request_tags_enforced_at_admission` 归 Task 21）；Task 21：转发头当且仅当在白名单且非 never-forwarded，`ControlContext` 的构造含 `CachePolicy`→`group_cache_ttl` 映射并决定 `ttl = 0`（拒绝或视为不可缓存），BYOK 必须走 P1 出站层（`PolicyResolver` 解析后逐 IP 检查，`OutboundClient` 绑定源站、禁用重定向，`UrlPolicy::public_only`）并新增测试 `byok_api_base_outside_allowed_origins_400`、`byok_api_base_with_mode_api_key_400`、`byok_private_address_refused`、`byok_stored_credential_never_sent`；Task 22：`keepalive_seconds` 范围校验；Task 24：`ControlError::Invalid`→400。**修复轮结论**：长度上限取保守值并失败关闭（`trace.metadata` ≤ 4 KiB、tags ≤ 32 个、单个 tag / `end_user` / `session_id` ≤ 256 字节，超出 → 400 `TooLarge`），A.3.13 与参考实现均无规定，由 Task 45 写回 A.3.13；`x-litellm-disable-callbacks` 在 P8 必须经本模块解析，不得直接读原始头（D17 的 P8 行注明） | Task 8、9、21、22、24、45、P8 |
| E-T31-1（Task 31 复审，**[设计方决定]**，G3 测量方法，首次测量前冻结） | ① ttfb-probe：失败与超时按无穷大延迟计入分位数；原始样本随报告保存，分位数按 nearest-rank；使用 keep-alive 连接池（与 adr_007 §2 网关入站 keep-alive 一致），计时从计划的 tick 时刻开始（消除 coordinated omission）；rate 上限校验，不得 panic；② k6：完成率阈值按稳态窗口（扣除预热）计算，失败迭代不算完成，失败请求以无穷大写入原始样本 Trend；新增后台场景：其他组织 500 req/s 混合负载（adr_007 G3 原文）；③ 流式 overhead：新增直连 mock 的流式 E2E 测量，模板补流式 `Ceil_call` 行与单独的 Q50/Q99 列；④ 模板：两个上限公式都标明"H at p50"，附核对值 21.8 ms / 76.2 ms（包络处），禁止代入 p99 的 H；⑤ Task 26 的 `g3_k6_smoke` 断言网关透传 `x-bench-upstream-us` | Task 26、31、44 |
| E-T31-2（Task 31 复审第 2 轮，**[设计方决定]**，测量方法偏差） | ① 离线计算只取 `scenario=sample` 的样本，直连基线只取 `scenario=direct_stream`，预热样本按 adr_007 §5 丢弃（模板写明，计算脚本按标签过滤）；② P3 的 G3 后台负载**偏离** adr_007 G3 与 §4 原文：运行热点组织 150 req/s + 其他组织 500 req/s 的 chat 负载 + outbox 注入器 5000 events/s（本任务实现：xtask 子命令，只写入显式 `--db-url` 指定的基准库，拒绝维护库 `litellm_rust_test` 与非基准库，不得缺省取测试环境）；省略 Background Responses、Resource、AsyncJob（合计 16.5% 份额以 chat 代替）与并行 realtime 会话，因为这些端点在 P4/P5 才存在；③ 因此 P3 的 G3 延迟结论是**临时结论**，在 P4/P5 端点就绪后、最迟在切换前（§13 门禁 3）以完整混合负载重测，重测结果取代 P3 结论；④ Task 45 以 adr_022 修订记录本偏差、临时性与重测时点（adr_007 规定方法变更须经 ADR） | Task 31、44、45、P4、P5、P12 |
| E-T31-3（Task 31 复审第 3 轮，**[设计方决定]**） | ① xtask 不得含 sqlx `query!`（全局 `SQLX_OFFLINE=true` 下 `xtask sqlx-prepare` 自身需离线编译，否则 DDL 变更后无法重建缓存）：outbox 注入的执行与插入移入 test-suite `[[bin]] bench_outbox`（与 adr_022 的 `bench_hot_account` 并列），参数解析、目标库检查与速率计算等纯逻辑可留在 xtask；去掉 xtask 的 sqlx 依赖及其 `.sqlx` 条目；② 注入速率按 adr_007 §4"补足到 outbox 总流入 5000 events/s"：`rate = 5000 − G3 流量自身的结算流入`（按 150 + 500 req/s 的结算行估算约 1150/s，默认约 3850），模板写明推导与实测核对方法 | Task 31、44 |
| E-T9-1（Task 9 复审，**[设计方决定]**） | ① 解码失败的 model group 不从快照消失：以"不可用"占位保留其名字，`resolve_model_group` 命中占位即停止并返回 503（不得落到同名的全局或通配 group，否则静默换了 provider、凭证与地区），坏的编辑也不丢失上一个可用版本之外的语义；记 ERROR 与指标 `config_entry_isolated_total{kind}`；Task 45 写回 §8.12（P1 D14/D40 只定义了整体加载失败，按条目隔离是 P3 新语义）；② 删除 group 级 `allowed_request_tags`：请求标签白名单即 P2 key/team 的 `allowed_tags`（A.3.13），E-T8-1 中相应表述以此为准，Task 21 按 key ∪ team 的 `allowed_tags` 执行；③ `DiscoveryRepo::record` 插入新模型时在同一事务 bump 所属作用域的配置 revision（§8.4.2.4 经 §8.12 通知）；④ 默认值按参考实现对等：connect 5 s（`constants.py`），默认重试类别包含 `Auth`（401/403，`router.py`），其余默认（重试 2 次 / 0.5 s / 8 s、max_retries 2、600 s 超时）不变，cache TTL 600 s 与 affinity prefix 1 列入 Task 45 回写；⑤ 附带修：URL 反序列化错误不得把原始 `base_url` 写进日志；`ModelFixture::deployment` 在 group 不存在时返回错误而非插入 0 行；`Hedge.max_parallel` 设上限；⑥ 转后续：Task 15/21 的 `DeploymentPin` 须校验该 deployment 的 group 在快照中且可用；P10 写 team 别名时校验（坏别名会使整体加载失败）；⑦ **SSRF（安全审查）**：非全局（组织/team 级）deployment 的 `Endpoint::Url`，在 `validate_base_url` 之外，规范化主机（小写、去尾点）后拒绝字面量的回环、未指定、私有、链路本地、CGNAT 与云元数据地址（domain 只能检查字面量）；Task 5 与 Task 21 必须让非全局 deployment 的出站经 P1 出站层的 `UrlPolicy::public_only`（`PolicyResolver` 解析后逐 IP 检查、`OutboundClient` 绑定源站并禁用重定向），测试 `org_deployment_private_address_refused`、`org_deployment_redirect_not_followed`；全局 deployment 由平台管理员配置，可指向内网（如自建模型服务） | Task 5、9、15、21、45、P10 |
| E-T5-1（Task 5 复审，**[设计方决定]**，安全） | ① I-1：配置了出站代理时，非全局（组织/team）deployment 仍须在发出前自行解析目标主机，并对每个解析结果执行 `check_ip`；解析失败则拒绝（失败关闭）；代理不是策略执行点；② I-2：provider 客户端不设 reqwest 总超时（§8.3"流式请求不设总时长上限"），非流式总时长由 `total_non_stream` 在 core 辅助函数中执行；③ I-3：补"主机名解析到内网地址"用例（`HttpClients::with_resolver`），重定向用例的全局策略改为 `loopback()`；④ I-4：core 提供 ttft、idle、`total_non_stream` 与请求预算的统一辅助函数，适配器不得自写；⑤ I-5：`sse_frames`、`ndjson_frames`、`aws_event_frames` 补用例（中途断开 → `Connection, sent = true`；畸形帧 → `Server`；NDJSON 空行跳过）；⑥ 小项一并修：`retry_after` 设上限；`ProtocolSet` 位宽以编译期断言保证；注册表校验同一条目各端口 id 一致；无 origin 的 base URL 与本方构造请求失败（`HttpError::Request`）的错误类别改正；`FrozenRequest` 的协议由 `FrozenBody` 推出，删除独立字段；新增 `domain::cost::bound::apply_estimate_margin(tokens, permille)`（向上取整），所有上界实现统一调用；⑦ **计划修订**：Task 11 `params::apply(spec, model, req: &mut <protocol>::Request, d, matrix: &ParamMatrix, policy) -> Result<ParamReport, UnsupportedParam>`，在类型化标量字段与顶层 `extra`（值为 `Box<RawValue>`）上操作，改名在序列化时完成，不建 `Value` 树，`n` 规则调用 `ParamMatrix::check`；Task 11b 的 `CompatAdapter::new` 与 Task 32–39 的原生适配器接收 `global_policy: UrlPolicy`；Task 23 的 `params.rs` 为 Create；Task 20 的 Files 加 `transport.rs`（K8s endpoint 分支）；Task 21 从 server 配置传入 `global_policy` | Task 5、11、11b、20、21、23、32–39 |
| E-T5-2（Task 5 复审第 2 轮，**[设计方决定]**，安全） | ① DNS 重绑定（配置出站代理时，网关预检后代理再次解析）：reqwest 经代理无法钉住 IP（`resolve()` 只作用于代理自身主机，CONNECT 不能在保留 SNI 的同时指向 IP，调用方 `Host` 头被拒），故非全局（组织/team）deployment **不走代理**，经 P1 `PolicyResolver` 直连（一次解析，检查与连接用同一结果）：连接池 key 增加 `Egress::Direct`，`build` 对其不设 `.proxy()`；删除 `check_target` 与 `org` 字段；配置了代理时启动记 WARN（组织流量不经代理）；② 显式配置项 `egress.org_hostname_targets_behind_proxy = refuse`（默认关闭），供只允许经代理出网的网络使用：开启后，配置了代理时拒绝带主机名目标的非全局 deployment；③ 必测：解析器首次返回公网、之后返回 `127.0.0.1`，组织 deployment 位于直通 FaultProxy 之后 → `Connection, sent = false`，测试服务连接数 0，解析恰好 1 次；④ ttft/idle 用例补时间上界（两个限值对调必须失败）；⑤ Task 22：`stream_by` 的 ttft 只按过滤掉元事件后的内容事件计（Anthropic ping 不得满足 ttft）；⑥ Task 45 写回 §8.14 与 E-T9-1 ⑦，P1 D19 限定为全局与系统流量；⑦ 通则：一切租户可控的出站目标（P7 MCP 上游、P8 组织级 webhook 与回调等）一律使用 `Egress::Direct`，不得经代理（防同类 DNS 重绑定） | Task 5、22、45、P7、P8 |
| E-T20-1（Task 20 复审，**[设计方决定]**，安全） | ① M1：pod IP 的"永不可达"底线统一为 `domain::net::is_never_reachable`（复用从 `is_internal_v6` 提取的解码器，`::/96`、NAT64 `64:ff9b::/96` 与 `64:ff9b:1::/48`、SIIT、6to4 `2002::/16` 均按内嵌 IPv4 判定）：回环、`0.0.0.0/8` 与 `::`、整段 link-local、非 link-local 的元数据地址（`fd00:ec2::254`、`fd00:ec2::23`、`100.100.100.200`）、多播与广播；`check_pinned` 只保留 `allowed_cidrs` 与解析集合两项检查；必测：上述各编码形式的 127.0.0.1、169.254.169.254 与 `0.1.2.3` 在 `allowed_cidrs = 0.0.0.0/0, ::/0` 时仍被拒绝；② M2：hickory 解析器惰性创建（`OnceCell` + `get_or_try_init`），失败只影响 K8s deployment（`Connection, sent = false`，ERROR 日志，下次查询重试），不得影响启动与 `catalog_sync`；③ link-local 整段拒绝（比 §8.14.1 原文更严，Task 45 注明）；④ `Transport::new` 的 `PodRoute` 参数保持必填，Task 11b 提供 `PodRoute::of(&Call)` 供所有适配器（11b、32–39）使用；Task 11/11b 合并时更新调用点；⑤ 小项一并修：`K8sNotGlobal` 归为不可重试的配置类错误；hickory 用 `Ipv4AndIpv6` 且 `cache_size = 0`；`Transport::send` 返回选中的 pod 与 pod 数；⑥ 转后续：`Call` 增加调用方 `session_id`（Task 16/21，未就绪前 session 亲和退化为轮转，设计允许）；`lgw_k8s_pods`、`lgw_k8s_dns_errors_total` 归 Task 28，`routing_decision.k8s` 归 Task 21；Task 21 核对 K8s 行的 `base_url` 构造；Task 20 Interfaces 补 `k8s_client` 的 `timeouts: ClientTimeouts` 参数 | Task 11b、16、20、21、28、32–39、45 |
| E-T11-1（Task 11 复审，**[设计方决定]**，计费安全） | ① M1：输出上限参数永不被 Drop（与 `n` 同样拒绝），`validate` 拒绝任何会移除或抬高输出上限的配置（`params_remove`、`model_rules.remove`、`fixed`、`clamps.min`、未改名的第二个上限别名），用例覆盖；上限按整数读取，不经 f64；② M2：`CostBoundSpec` 增加能表达矩阵中 `Unboundable` 格的字段（推理不计入上限、server tool、文件/PDF 输入），`SpecCostBound` 读取类型化请求体与目录的推理标志，遇到即返回 `Unboundable`（硬预算下 402 `cost_unbounded`，失败关闭）；③ M3：输出上限参数名改为每个协议 `[params.<p>] output_cap`，暴露 `ValidatedSpec::output_cap_param(protocol)` 供 D7 使用；④ `extra` 保持 `serde_json::Value`（serde flatten 不能承载 `RawValue`；未知键仍只解析一次，大字段仍为 `RawValue`），作为 E-T3-1 ⑦ 的补充，若重议归 protocol（Task 3）；⑤ 转后续：Task 21 冻结时把 `FrozenRequest.n` 定义为上游 choices 数（含 `best_of`、数组 prompt、`candidateCount` 乘数，须在 11b 的 tc spec 之前写入 Task 21 Interfaces），默认上限按 D7：客户端 → group 默认 → spec `default_output_cap` → 目录，以 domain 唯一的 output_cap 解析后写到按协议的参数名下，并断言上界等于实际发送的上限（目录上限钳制）；Task 11b `CompatAdapter::new` 接收 `PriceLookup`、时钟与余量参数，`PriceLookup` 的生产实现归 Task 21；server tool 精确计数与注入的推理预算归 11b/39；§7.2 注明 `Capabilities.params` 为单一矩阵，`resolve_url(&Endpoint)` 列入 Task 45 回写 | Task 11、11b、21、39、45 |
| E-T11-2（Task 11 安全审查补充，**[设计方决定]**，计费安全；由 Task 11b 实施） | ① Responses 请求带 `prompt`、`previous_response_id` 或 `conversation`（引用服务端存储的内容，网关不可见其中的文件与 server tool）时，若 spec 的 `server_tools` 或 `file_input` 为 Unbounded，`SpecCostBound` 返回 `Unboundable`（失败关闭）；② `validate` 的输出上限检查补齐改名漏洞：拒绝以上限字段本身为源的改名（`renames` 含 cap 键 → `CapRemoved`），拒绝以上限别名为源而目标不是上限的改名；messages 协议（`MESSAGES_CAP`）同样适用；两项各有在旧代码上会失败的用例 | Task 11、11b |
| E-T12-1（Task 12 复审，**[设计方决定]**） | 必然导致上游 400 的映射一律在请求方向修正：① 对话中段的 system 轮按参考实现的放置规则处理（不得产生 `[user, system, user]` 或插入 `tool_use` 与 `tool_result` 之间）；② thinking 预算 ≥ `max_tokens` 时夹到 `max_tokens − 1`，`max_tokens ≤ 1024` 时去掉 thinking 记 Lossy；③ 发往 Anthropic 形目标的 tool id 不符合 `^[a-zA-Z0-9_-]+$` 时改写（改写时加哈希后缀，同一请求内一一对应），B2/B4/B5 透传；④ 开启 thinking 而历史含 `tool_use` 且 thinking 块已被剥离时，去掉 thinking 记 Lossy；⑤ 非同族 provider 的 `file_id` 为 Unsupported；⑥ **安全**：`LossyReport` 以集合去重，最多记录 64 个名称，其余合并为 `extra.*` 并带 `omitted` 计数与被省略项中最差的 fidelity；名称限 64 字符 `[A-Za-z0-9_.-]`，否则记 `extra.invalid_name`（拒绝错误中的字段名同样处理），`unknown()` 带路径前缀；用例：drop 策略下 5 万个未知键 5 s 内完成、报告 ≤ 65 项、名称全部清洗；⑦ 建议项一并修：B2/B5 推理参数以 `caps.reasoning` 为门；强制工具（结构化输出、any 或指定工具）与 thinking 同时出现时去掉 thinking 记 Lossy；B4 web_search 检查能力并支持 `allowed_domains`/`user_location`；⑧ 接受：app 依赖 `litellm-protocol`；`BridgeCx.target_model`、`OutputCapRequired`/`Malformed`（均 400，Task 21/24 映射且字段名清洗）；`ModelCaps` 由 Task 21 列出每个标志的来源；`LossyReport::lossless()` 供 22b；⑨ 计划修订：§8.4 规定管道在第 5 步前拉取图片，Task 21/26 在桥接需要时把 http 图片内联为 data URL（桥接器的 Unsupported 只作兜底），Task 45 回写 | Task 12、21、24、26、45 |
| E-T11b-1（Task 11b 复审，**[设计方决定]**） | ① 对等补齐请求方向：fireworks 移植参考实现的有上限的旧式 `$ref` 内联与"tools + `response_format` → 工具"转换；mistral 去掉非工具消息的 `name`；deepseek messages 去掉 `type:"custom"` 工具，以 `x-api-key` + `anthropic-version` 认证（spec 的 `[auth]` 按协议区分）；deepseek 对非 function 工具按参考实现丢弃（记 Lossy）而非拒绝；② 钩子执行前后各跑一次上界判定（`n`、server tool、上游专有推理字段、服务端存储内容引用），由可界定变为不可界定一律拒绝；③ D28 固定可随 spec 变化：目录版本身份 = 目录内容 + 全部 spec 哈希，内置 spec 哈希变化时激活新版本；若需改表结构先停下报告；④ mistral 与 together 的 embeddings 支持 `encoding_format`（与参考实现一致，OpenAI SDK 默认 base64）；⑤ `[params.*].content` 未实现即在 `validate` 拒绝（失败关闭）；⑥ 删除 mistral 中不可达的 thinking 分支；矩阵用例断言 `proven_zero` 与 `stream_usage`；⑦ 转后续：mistral thinking 块回放与 deepseek `search_results` 折叠归 Task 39（需录制）；D28 运行时哈希核对归 Task 21（快照持有 `specs_of`，写入其 Interfaces），`deployment_errors` 的加载时检查归 Task 26 `providers.rs`；分词器名称由 Task 26 从单一来源传入；Task 45 回写 §7.4.2 的 `output_cap_unenforced` | Task 11b、21、26、39、45 |
| E-T11b-2（Task 11b 复审第 2 轮，**[设计方决定]**，安全） | ① fireworks `$ref` 内联改为只读展开器：作用域为借用的分层栈（由内向外查找，不克隆任何作用域）；以压栈/出栈的 `active` 栈检测并拒绝循环；`MAX_REF_DEPTH = 64`（嵌套引用）、`MAX_NODE_DEPTH = 128`（节点嵌套）；生成的每个节点计入同一预算；错误为 `QuirkError`（400，不发出请求）；用例：1 万层链被拒且进程不崩溃、64 层链通过、A→B→A 与 A→A 被拒、嵌套作用域炸弹在预算内被拒，原有两个内联用例保持通过；② 转后续：Task 21 调用 `credentials_for(Some(protocol), …)`（否则 deepseek messages 发 Bearer 得 401）；滚动升级期间不同版本的实例会来回重新固定目录版本（失败关闭但嘈杂），策略由 Task 21/26 决定；fireworks 在带工具时丢弃 `json_object` 的行为由 Task 39 用录制核对 | Task 11b、21、26、39 |
| E-T13-1（Task 13 复审，**[设计方决定]**） | ① 无工具时不发 `tool_choice`（记 Lossy）；`Named` 不在工具列表中返回 `Malformed`；chat、messages、responses 三种目标各一个用例；② 不向 Anthropic 形目标发送空文本块与空 system 字符串（与 B1 一致）；③ 共享辅助 `sendable_thinking`：开启 thinking 时 `temperature ≠ 1` 与 `top_k` 去掉并记 Lossy（Anthropic 必然 400），B1–B10 统一受益；④ `store`、`includeThoughts`、`thinking_summaries` 未转发即标 Lossy，不得标 Mapped；⑤ A2A 桥接接收 `history: &[a2a::Message]`（由任务存储展开的历史，§8.23.7），P9 实现任务存储时传入；⑥ 无 `kind` 的 A2A 部分按参考实现视为文本（非字符串 `text`/`kind` 判 Malformed）；⑦ 接受：B8/B10 的 `stream: bool` 参数（端点或方法决定流式），code execution / URL context 一律 Unsupported（`ModelCaps` 无标志，Task 21 写明），Gemini 无 id 调用取 `call_<n>` 并经 `ToolIds` 配对，字段名 `message_stream`；Task 45 回写这些差异 | Task 12、13、21、22b、40、45、P9 |
| E-T13-2（Task 13 复审 1 收尾，**[设计方决定]**） | Task 13 修复第 1 轮复审 Approved（8c98c8448d），接受两处偏离：⑥ 非字符串 `kind` 在 `a2a::Part` 反序列化即被拒，无需桥内分支；② 跳过空文本后 messages 为空返回 `Malformed messages`。追加修复（Task 13 第 2 轮，B 轨道）：⑧ 空 messages 判定下沉到共享的 `Turns::finish`，B1、B6、B7–B10 统一返回 `Malformed messages`，删除 `b7::messages_request` 中的重复判定；被跳过的空文本块记 Lossy，不得静默；⑨ `sendable_thinking` 扩展：开启 thinking 时 `top_p` 不在 [0.95, 1] 区间即去掉并记 Lossy（Anthropic extended thinking 约束，与 ③ 同源）。错了的代价：多一次空集或 top_p 的 Malformed/Lossy 记录，可回退 | Task 12、13 |
| E-T15-1（Task 15 评审，**[设计方决定]**） | 接受：`report(&[HealthReport])`（`should_cooldown` 需 status/class/single/lone/allowed_fails）；`hs:{d}:stats` 每分钟精确请求数键（与 P2 pressure 键分离，pressure 仍只经 P2 `pressure_key`/`SCOPE_ADMIT_LUA` 写）；`HealthView::state` 为 async + 1 s 本地缓存，store 出错回落上次状态（无则 Healthy，健康为建议性，§8.3），失败批次丢弃不重排（后续批次自带样本，探测键过期经 `ProbeExpired` 自愈）；计数 > 2^40 返回 `HealthError::CountOutOfRange` 且不写入。修复（Task 15 第 1 轮）：① 探测返回请求可归因类（BadRequest、ContextWindow、ContentPolicy）视为上游存活，按 `ProbeResult::Succeeded` 关闭熔断；② 设计 §8.3 回写 Redis 键表（`:state`、`:stats`、`:cap:`、`:org:`、`:aff`、探测键）与探测过期规则；③ 补回归测试：分钟翻转、store 出错回落上次状态、部署与 org 两个范围探测权全有或全无、state/stats 键 TTL；④ 删除 `health_cas.lua` 中与状态比较冗余的探测键 EXISTS 检查；⑤ 存储不可达 WARN 只在每键可达性变化时记一次（计数指标归 Task 28）；合并重复的 `impl HealthState`、去掉多余 `..`、修正 "report dropped" 日志措辞。错了的代价：① 若请求类错误掩盖上游故障，下一次真实失败会再次熔断 | Task 15、16、28、45 |
| E-T13-3（Task 13 第 2 轮，**[设计方决定]**） | 修正 E-T13-2 ⑧ 的 Lossy 口径：空字符串不携带信息，assistant `content: ""` 与 `tool_calls` 同在时静默跳过，不记 Lossy；跳过后该消息无任何内容时才记 `messages.content` Lossy；空白 system 记 `system`。`Sampling` 新增 `top_p`，B1、B6、B7 统一取 `sampling.top_p`。错了的代价：少一条无信息量的 Lossy 记录 | Task 13 |
| E-T18-1（Task 18 评审，**[设计方决定]**） | 必修：① 插件 panic（pre/during/post/chunk 全部钩子）在 `PluginBinding::settle` 内以 `catch_unwind`（`AssertUnwindSafe`）捕获并折入 `PluginError` 路径，按 failure_mode 与 mode 处理，Monitoring 永不阻断；② §8.6 授权比较覆盖历史与参数：principal、group、model、tags 改变 → `RequiresReauthorization`；`request`（历史、参数）改变 → 链返回 `RequestModified` 效果，由 Task 21 重算准入上界后才可继续，不得静默提交。应修：③ 流式 + `requires_full_response` 时 `full_buffer_limit` 为 `None` 或 `Some(0)` 均拒绝；④ `PrincipalSummary` 用 domain `ApiKeyId`/`TeamId`/`OrgId`；⑤ 插件 `Reject.status` 限 400..=599，越界按插件失败处理；⑥ during 中止或 panic 的拒绝写真实 plugin id；⑦ `during_blocking_reject_before_commit_cancels` 的慢插件超时设 60 s，使"全部等完再取消"的回退必然失败；补测试：during/post/chunk 的 fail_open、chunk/post 的 fail_closed 超时、WARN 字段、`Some(0)`、各钩子 panic。小修：`await_during` 取出 JoinHandle 后再 join，不跨 await 持锁；`PluginRejection` 的 Debug 不输出插件消息；第二次 `during_call` 中止前一次写入文档注释。变体名按 spec §6.6 统一为 `Modify`（spec 为准，计划与 brief 的 `Modified` 作废）。计划中 Task 18 引用的 ADR-008 为 MCP 会话 ADR，与插件无关，Task 45 回写时更正。接受：`AbortHandle`、`CancellationToken` | Task 18、21、22、45 |
| E-T17-1（Task 17 评审，**[设计方决定]**） | 接受：包裹格式 `lcp1:<base64url(sealed)>:<原 opaque>`（sealed = `ver‖kek_id_len‖kek_id‖nonce‖ct‖tag`，KEK id 为运维标签可明文；opaque 不封装，§8.15 只要求转发前还原；带前缀但验证失败 → WARN + `NoProvenance` 原值不改写）；无前缀不 WARN；`Unwrapped<'a>` 借用；`wrap` 封装失败退回裸 opaque 记 ERROR（安全面不越权）；复用 `envelope.rs` 的 `seal_with`/`open_with`（`pub(crate)`）。修复（第 1 轮）：① `KeyRingSealer::new` 校验活动 KEK id ≤ 255 字节，构造期拒绝；② WARN 只记固定原因码，不输出客户端可控内容（含 kek id），并每原因码限速；③ AAD = team id ‖ 头部（ver、kek_id_len、kek_id），绑定头部；④ 明文全程 `Zeroizing`（`open` 返回值与 `wrap` 内 `encode_plain` 结果）；⑤ 删除 AAD 下不可达的 `TeamMismatch` 分支；⑥ `seal_with` 错误保留原因（不折为 `Invalid`）。不改：sealed 与 opaque 不互绑（同 team 拼接不获权限）。错了的代价：③ 改变密文格式，本任务内无已发布数据 | Task 17 |
| E-T16-1（Task 16 评审，**[设计方决定]**） | 必修：① `usage_based`（v1/v2）与 rpm/tpm 容量过滤在 Task 16 实现（§8.3 策略与步骤 ③、D16、E-T6-1 ③；P9 只管 budget_window 与 provider 预算）。计数跨实例共享：按 spec "Redis 键空间" 行，读 Task 15 的 `hs:{d}:stats` 当前分钟计数——`HealthStore` 增加只读 `usage(&[HealthKey]) -> Vec<MinuteUsage { requests, tokens }>`，`HealthReport` 的分钟增量增加 `tokens`（`AttemptOutcome` 携带 token 数），`HealthView` 与状态同批读取并共用 1 s 缓存；`remaining = 容量 − (共享已用 + 本实例未上报增量)`，`capacity_ok` = 未声明容量或剩余 > 0；② in-flight 由 `RouteDecision` 持有的 `InFlight` drop guard 释放（Drop 只减一次），`observe` 消费 guard；回归测试：丢弃 decision 不 observe 后 in-flight 归零。`least_busy` 的在途数保持实例本地（崩溃不残留），spec "Redis 键空间" 行中 `hs` 的"在途"字样回写更正。应修：③ 唯一的签名族推导点 `signature_family(&DeploymentView)`（provider + 模型/publisher；Anthropic、Bedrock、Vertex 上的 Claude 同族），Task 17 的 `ProviderFamily` 与 Task 35–37 适配器共用；④ 两处不可达 `ok_or` 通过构造消除（`select` 返回候选本身或索引，可达目标随候选携带）；⑤ domain 增加 `K8sEndpoint::service_url()`，`candidates.rs` 与 `infra-http/src/client.rs` 共用；⑥ `remaining_ms` 取累计 request budget 而非 group ttft；亲和命中刷新 TTL。接受：`continuity_stripped`（strip 记有损）、`RoutingControls { deployment_id }`、内存 rows + 真实 Reloader 的 fixture、`WildcardPolicy::admits` 改 pub、新增 `url`/`rust_decimal`、HealthView 1 s 延迟、session id 携带归 Task 21。覆盖：修复后对 `app::router` 跑一次 `cargo llvm-cov --profile release-fast`（过滤 `app::router`），`router/` 新代码行覆盖 100%。错了的代价：① 每次路由多一次批量 Redis 读（与状态读同批） | Task 15、16、17、21、35–37、45 |
| E-T16-2（Task 16 复审 1，**[设计方决定]**） | 修复（第 2 轮）：A（阻塞）`client.rs` 池 origin 改回 `PoolKey::origin_of(&service)`（显式端口），补 80/443 的 K8s Service 回归测试；B 通配部署的 rpm/tpm 按部署整体计：`health_report.lua` 同 slot 加写部署级 stats 键，容量读部署级键（按 captured model 的健康键不变）；C 在途请求计入容量：`used = 共享已用 + 未上报增量 + 本实例在途数`（rpm），不在 Redis 预记；D `signature_family` 复用 `upstream_model` 的 `{capture}` 替换，不按候选逐次分配 String；E 剩余防御性 `ok_or(Unavailable)` 记 ERROR。接受：usage 逐 key 并发 eval（1 s 缓存后无逐路由往返）。交 Task 21：设 `deadline_ms`、持有 `in_flight` guard 并交给 `observe`、`ProviderFamily` 经 `signature_family` 构造（Task 17 合入后核对）。Task 15 `health.rs` 未覆盖行（193–195、245、252、255、277）列入 Task 28/CP 覆盖收尾。错了的代价：B 多一个部署级键写入 | Task 16、21、28 |
| E-T30-1（Task 30 评审，**[设计方决定]**） | 必修：① `replay-import` 逐帧替换：解码 `.frames` → 每帧 `replace_ids` → 重新编码；id 跨帧即导入失败；非 UTF-8 帧不改写，若替换会改变其内容则导入失败（报文件与帧序号）；不重算长度或 CRC；回归测试：导入改变长度的 id 后能解码。应修：② `replay-scan` 解析 `exchange-*.json`，对 `Hex` body 额外扫描解码后的字节，对 `.frames` 额外扫描 `\u` 反转义副本，只报路径、偏移、规则名；③ 录制时按字段名脱敏 form 字段与 multipart 文本段（`SENSITIVE_QUERY` + `client_secret`、`refresh_token`、`assertion`、`password`），`ReplayUpstream` 比对前对入站请求套用同一共享脱敏函数；④ `SENSITIVE_HEADERS` 加 `anthropic-organization-id`；⑤ 高熵规则仅对 JSON 字符串键 `signature`、`encrypted_content`、`thoughtSignature`、`data`、`b64_json` 与 `data:…;base64,` URI 豁免，前缀规则（`sk-`、`sk-ant-`、`AKIA`、`AIza`、JWT）处处保留，不设白名单文件；⑥ 补测试：method/path 匹配、query 名大小写不敏感、`replay-scan` 二进制退出码（spawn）、时延压缩、⑤ 的三个用例、全部敏感头与响应头脱敏。小修：`ReplayUpstream` Drop 时未 `finish()` 视为测试失败（F2 不得静默）；`frames.len()` 断言改为不依赖分块。接受：`--family`/`--mode`/`--out`（adr_010 §3 布局）、manifest 位置（Task 45 回写 adr_010）、`HttpError::Request`、`POST /echo`。红证据缺失（分类器拒绝 stub 红）记为过程偏差 | Task 30、32–44、45 |
| E-T30-2（Task 30 复审 1，**[设计方决定]**） | 复审 Not approved，必修一项：multipart 字段名解析可被绕过（`name="client_secret"` 后跟 `Content-Type` 头时名字带上尾随内容；`NAME=`、`name*=`、引号内 `;`、重复 `name`、折行头）。修复（第 2 轮）：① `redact_part` 按 `\r\n` 逐行找不区分大小写的 `Content-Disposition`，用懂引号的参数解析，同时处理 `name` 与 `name*`；非文件文本段若名字解析失败或为 `name*`，整段脱敏（失败方向为脱敏）；② 测试：尾随头部、`NAME=`、`name*=`、引号内 `;`、名字解析失败、非 UTF-8 multipart 部分、form 字段名大小写与百分号编码、`ReplayUpstream` 侧 multipart 比对；③ 反转义补 `\uXXXX` 代理对；④ `xtask_binary()` 不复用可能过期的二进制（先构建或使用 cargo 提供的二进制路径）；时延测试放宽到不依赖 200 ms 对 600 ms 的窄窗；⑤ `ReplayUpstream` 的 Drop 失败信息不覆盖原测试错误（已有 `Err` 提前返回时不再 panic）。接受：`;base64,` 前缀可使任意字符串躲过高熵规则（前缀规则仍查；这是 adr_010 §4 易变字段豁免的代价）；Drop 内 `panic!`（测试支持 crate，已防双重 panic）。错了的代价：脱敏更激进，可能多脱敏非敏感 multipart 段，回放比对两侧一致即无影响 | Task 30、32–44 |
| E-T19-1（Task 19 评审，**[设计方决定]**） | 评审 spec ❌。必修：M1 缓存键不得整体丢弃 `litellm`：只剔除确认仅影响投递的子字段（`cache`、`trace`、`metadata`、`spend_metadata`、`logging`、`end_user`、`session_id`、`timeout`、`stream_timeout`、`keepalive_seconds`、`priority`、`num_retries`），其余一律进键（`drop_params`、`drop`、`upstream_headers`、`response.*`、`search_tool`、`deployment_id`、`region`、`tags`、`fallbacks*`，以及仅出现在请求头的 `semantic_filter*`、`min_quality_tier`）；`credentials` 永不进键；`CacheRequest` 以类型化字段携带这些控制项（含头部控制），不依赖调用方把 `litellm` 留在 `normalized` 内；`byok` 谓词扩展为 bypass 谓词，覆盖 `credentials`、`mock`、`fault_injection`，由缓存内部对 lookup 与 store 一并执行（mock、fault_injection 同 BYOK 不读不写）。M2 命中校验 `origin_authorized` 增加 pinned `deployment_id`、`region`、`tags`（已进键则以键为准并保留一条命中时复核）及测试。应修：S1 插件影响值走摘要身份里的专用类型化槽位，不与客户端 body 同命名空间；S2 `key_ignores_stream_options_and_litellm` 改为"仅投递字段被忽略 / 影响结果字段进键"两组断言；S3 补测试：非命中 LLM 结算写 `cache_hit = false` 且带 group id、`settle_item_cache_hit` 拒绝非 `cache_hit` 明细；S4 以下归 Task 21：组织数据保留检查（§8.5，domain 无 retention/`store_policy` 模型，建模后接入）、`previous_response_id` 前置校验、流式只存完整聚合（`CachedResponse` 增加完整性标记）；S5 `store_after_commit` 对 `SettleOutcome::Existing` 不存条目并记测试；S6 补测试：`NoProvenance`、`Corrupt`、L2→L1 提升 TTL、commit future 被 drop；N 项：`NoActiveKek` 不挡已存在 team key 读取、`DataKey::new/expose` 收紧可见性、`new_wrapped_data_key` 复用 `seal` 的随机 DEK 生成、摘要加格式版本标签、`max_age = 0` 映射写入文档、去掉 `CacheProvenance.provider`（由部署行取）。接受：settle.rs 三列写入、Envelope 4 个数据密钥方法（Task 17 合并经 merge-tree 无冲突）、`store` 私有、router 授权规则复用、fixture 可见性。错了的代价：M1 使缓存命中率下降（控制项不同不共用条目），换取无跨主体投毒 | Task 19、21、45 |
| E-T21-1（Task 21 评审，**[设计方决定]**） | 评审 spec ❌。必修：M1 失败 attempt 的 `no_charge_declared` 只取适配器声明的 ProvenZero 状态集（§8.7.1、E-T10-1 ②；Task 11b 各 spec 的 `proven_zero`），默认 false，provider port 暴露该集合；5xx/504 不得默认注销；M2 写入 `spend_events.mock`、`controls_used`、`credential_source`、`routing_decision` 四列（§8.4.1.4 第 8 行），mock 测试恢复断言 `mock = true`，一次经批准的 `sqlx prepare`；M3 指标 `control` 标签映射到封闭集合，未知名一律折为 `other`；M4 不可界定（unboundable）调用对适用的全部预算作用域（含 tag、end-user）的硬预算一并拒绝：`CallPlan` 携带"unboundable"进入 `admit`，必要时增量修改 P2 准入（保持其既有测试断言）；M5 成功路径测试见下方例外。应修：S1 所有 `admit` 之后的退出收敛到唯一的 settle-or-abandon 点，`?` 提前返回不得丢弃 Ticket 或留下未结算 op；S2 需桥接的目标只排除该部署并继续选择，不使整次调用失败；S3 BYOK 请求的上游失败不计入共享部署健康；S4 `FrozenRequest.raw` 不保留含 `litellm`、BYOK key、未收紧 `max_tokens` 的原始字节；S5 同时给出 `max_tokens` 与 `max_completion_tokens` 时两者都收紧；S6 对 fallback 组按其自身容量重新收紧输出上界；S7 价格版本取实际定价所用快照的 `PriceVersion` 与真实 `OverridesRevision`；S8 Task 26 列出生产 `CredentialResolver` 与 `CapabilitySource`；S10 补流水线测试：fallback 目标未授权时被跳过；S11 缓存先于路由写回 spec §4.2 与本计划。**D2 的窄例外（控制方裁定，仅限 `app::inference` 的结算、响应头、`store_after_commit`、post_call、缓存命中与 `SettleError::Retry` 循环覆盖）**：测试 crate 内以 trait 注入的 `ChatPort` 桩返回类型化 `Outcome::Complete`，用量数字由测试给出、只用于验证本仓结算算术与控制流，不冒充任何 provider 的字节；该桩只在 test-suite，文件头注明；真实字节的成功回放用例在 Task 33（ollama 录制）补齐，Task 33 因此提前列为 Task 22 之前的可选项，Ollama 就绪即做。`SettleError::Retry` 循环：包装真实 `AdmissionService` 为 `CallAdmission`，连续返回 3 次 `Retry` 断言 503，随后一次成功。其余：`BridgeUnavailable` 在 Task 24 映射为 5xx `server_error`、code `bridge_unavailable`（非 400）；`stream: true` 返回 400 至 Task 22；发送后超时/重置按 Unknown 结算正确（op 进入 `uncertain`，上界保持预占、成本记 0），无过期机制会让故障 provider 冻结 team 预算，Part B 须补适配器 `contract_evidence` 或用量导出与运维工具，登记为遗留。遗留登记：`previous_response_id` 前置校验归 Responses 端点任务（Task 25 起）；组织数据保留检查（§8.5）缺 domain 保留模型，Task 45 回写时向用户报告设计缺口。测试顺序偏差记录；五个命名测试逐一说明被哪个 mutant 杀死（可同批应用，互不重叠）。接受：缓存先于路由、无 `catalog`/`billing` 字段、`CapabilitySource`、`CredentialResolver`、`rng`、`snapshot`、`Call.session_id`、额外计数器（M3 之后）。错了的代价：D2 例外引入的桩需在 Task 33 以真实回放替换其结论 | Task 21、22、24、26、33、45 |
| E-T21-2（Task 21 修复第 1 轮后，**[设计方决定]**） | 第 1 轮完成 M1、M3、M4、M5、S2–S6（部分）、S10。第 2 轮必须完成，不得再以"需要 sqlx prepare"为由推迟：① M2：`SettleItem` 增加 `mock`、`controls_used`、`credential_source`、`routing_decision` 字段，settle SQL 写入四列，`.sqlx` 重新生成，mock 测试断言 `mock = true`；② S1 余项：`finish` 内 post-dispatch 的内部错误（定价、op 查找、`to_value` 等）必须走唯一的 settle-or-abandon 出口，不得依赖租约恢复；每条退出路径一个测试（资金泄漏）；③ S7：`OverridesRevision` 取自定价所用快照的真实值（若快照无来源则在快照中补一个，增量修改）；④ S11：缓存先于路由写回 spec §4.2；⑤ 补测试：S3（BYOK 失败不计入共享健康）、S5（两个 token 上限都收紧）、M1 正向 ProvenZero（`StubChat` 返回适配器声明状态集内的状态码，断言 ProvenZero 终态；集合外断言 unknown）；⑥ 两处 `allow(too_many_arguments)` 与文件拆分不强求。第 2 轮后 `app::inference` 行覆盖目标 ≥ 90%，未覆盖行列出原因。错了的代价：无 | Task 21 |
| E-T22-1（Task 22 实现裁定，**[设计方决定]**） | ① 流式路径复用 Task 21 的 `CallPipeline`：`stream: true` 不再 400，`Frozen` 增加 `streaming`、`client_usage`、`keepalive`、`started`；提交点之前读流在 `run_attempt` 内完成（失败即普通失败 attempt，可重试/fallback，按状态码结算），提交点处返回 `Served::Stream`，其后由一个任务持有票据、`InFlight`、上游流并走唯一的结算出口（`settle_ending`，构造结算项失败也落到 `settle_cancelled`）；② 结算：完成 -> 上游用量（`Authoritative`），上游只给估算（全零）-> 以准入的提示 token 与已转发输出的 token（分词器计数）填充后 `ContractEstimated`；客户端断开、上游在提交点后失败、插件终止 -> `PartialEvidence`（`safety_factor` 取 `SafetyFactor::DEFAULT`，provider 级配置不存在，遗留）；提交点前断开 -> 同样 `PartialEvidence`，已转发输出为 0；结束标记 `[DONE]` 在结算确认之后写（ADR-020），结算失败时写协议错误而不写 `[DONE]`；③ `stream_options.include_usage` 只对声明支持 `stream_options` 的 deployment 注入（Mistral 等不支持者原样发送并按估算结算），客户端未请求时剥离末尾 usage chunk 与夹带在内容 chunk 上的 usage；chat/completions 的 `finish_reason` chunk 不是终结事件（其后还有 usage chunk），不归 `Terminal`；④ E-T5-2 ⑤ 落地：`stream_by` 的 ttft 只被内容事件满足（`carries_content` 由 protocol 类型给出，adapter 与管道共用）；⑤ 流内 `signature_delta`、`thinking_blocks` 的不透明值与非流式一样按来源族封装（E-T17-1）；⑥ 流式请求不读不写缓存（尚无 chunk 到完整响应的聚合器，`complete` 标记保持只给完整响应；聚合器与流式缓存命中回放归后续任务）、`mock` 与流式组合返回 400、带 `requires_full_response` 插件的流式请求在准入前 400（不做 holdback）；⑦ `fastest_response` 只落地选择逻辑（`Hedge::winner`、`Hedge::losers_to_cancel`），并发执行与败者结算归 Task 32；⑧ `on_stream_chunk` 作用于封装后的 chunk 字节，被拒绝的 chunk 不成帧；打开帧（提交点处冲出的 chunk）同样经插件，拒绝时以协议错误结束（状态码已是 200） | Task 22、22b、32、45 |
| E-T22-2（Task 22 评审，**[设计方决定]**） | 评审 spec ✅（按 brief）、质量需修。接受：对冲在 brief 中只定义"选择逻辑"，执行器是计划缺口；流式不读不写缓存（安全）；mock + 流式 400；`requires_full_response` + 流式在准入前 400（§8.6）；`stream_options` 仅对声明支持的部署注入（§8.4）；`SafetyFactor` 默认 1.2；首个内容 chunk 被插件拒绝为 200 + 协议错误帧；`8c750e4267`（E-T5-2 ttft）在范围内；对 Task 21 flake 测试的改动接受（机制确认：候选 `ORDER BY d.id`，同毫秒 ULID 随机序；新断言仍挡得住 S3 回退）。应修（一轮）：S-1 先 drop 上游流（feed）再结算、写错误帧与 `[DONE]`——适配器不读 `upstream_cancel`，drop 是唯一的上游取消；S-2 先结算再写错误帧，并为 `deliver` 加写超时（client 停止读取而连接保持时，不得长期占住 ticket、预占、`InFlight`、上游连接与任务）；S-3 `keepalive_seconds` 加下限（domain 命名常量，`0`/极小值拒绝为 400 `invalid_control`），防止保活帧自旋；M-1 流式响应不写 `x-litellm-response-cost`（原为 0，属错误信息）；补测试：写阻塞超时、保活下限、上游 drop 时机（设置 mutant）、`InFlight` 在流结束/取消/丢弃时释放、`await_during` 在流末的行为。小修：M-3 不可达的 `Release::Failed` 分支如确不可达则删除；M-4 `_ =>` 兜底改为穷举；M-8 `requires_full_response` 预检与 `PluginChain::new` 重复，保留一处。归属登记：S-4 对冲执行器（并发 attempt、各自 ticket 与子取消令牌、`hedge_delay_ms` 错开、`Hedge::winner` 选择、败者取消并等待其 `PartialEvidence` 结算）→ Task 22b（plan Files/Interfaces 同步）；S-5 流式缓存写（chunk 聚合为完整响应，`CachedResponse.complete`）→ Task 42，聚合器随之实现；S-6 流末 `post_call` → P8（§11 "post_call/on_stream_chunk 拒绝"行保持"实现中"，P-13）；S-7 流任务句柄追踪器 → Task 26 Interfaces（SIGTERM 排空须等待或取消）；S-8 mock + 流式（A.3.13.6 合成 chunk）→ Task 22b。管道外的要求（Task 26/HTTP 层）：处理器返回流式响应时不得取消 `inbound.cancel`，否则每个流都像客户端离开；兼容适配器对"干净 EOF 无终止事件"视为完成（`adapter.rs:640-641`、`:699-702`，Task 22 之前存在）→ Task 22b 一并判定。错了的代价：Task 22b 变大 | Task 22、22b、26、32、42、P8 |
| E-T22-3（控制方拆分，**[设计方决定]**） | Task 22b 的 brief 已含完整的中途续写（continuation_prefill，D46）与 `Seam`，体量足够；E-T22-2 归给 22b 的"对冲执行器、mock + 流式、适配器对'干净 EOF 无终止事件'的判断"拆为新任务 **Task 22c**（22b 之后，轨 A；Files：`crates/app/src/inference/{hedge.rs, mock_stream.rs}`、`crates/infra-providers-compat/src/adapter.rs`（EOF 判定）；Interfaces：对冲执行器按 E-T22-2 S-4 的最小实现，mock 流合成 chunk 按 A.3.13.6；Test：`suite/app/inference/{hedge.rs, mock_stream.rs}`）。22c 完成前 `fastest_response` 在策略校验阶段拒绝配置（不静默退化为普通路由）。错了的代价：多一个任务 | Task 22b、22c |
| E-T27-1（Task 27 评审，**[设计方决定]**） | 评审 spec ✅（通配事件除外）、Approved，无必修，应修 S1–S4。接受：只补不退（只追加账本、`cost >= 0`）；后一 revision 只补与既有调整之差；补差入账不判断硬预算；`rollup_keys`/`RollupSource` 与结算共用；调整事件沿用原事件 `event_at`。应修（一轮）：S1 晚结算漏补——在旧 revision 下准入、之后才结算的 operation 被已越过的游标永久漏掉（少收钱且无报错）：每次运行除游标扫描外，另查最新 revision 下保留期内、`price_missing` 且无 applied 记录的事件（幂等键保证重复无害），补"首轮之后才结算的旧 revision operation"测试；S2 通配部署事件无法解析模型而永远不补价（设计风险表把通配 `allow_unpriced` 补价列为主要场景）：事件须记录被捕获的模型，归属 Task 22c（`UsageDetail::Llm` 记录 captured model；本任务的 `PricingRepo` 在字段存在时解析之；该字段缺失的历史事件仍记入 `Unresolved` 计数并 WARN），Task 22c Interfaces 同步；S3 确认并测试 `resolved` 状态的事件是否可能 `price_missing`，如可能则纳入；S4 `explicit_cache` 写死为 false——若原事件可还原则还原，否则在文档写明限制并加 WARN；N1 覆盖价键名与设计一致（`model_price_overrides`，设计第 1804 行），或把契约写进 P10 计划；N2 保留期测试不依赖 3.2 s 真实 sleep（用可控时钟或更宽余量）；N3 永久失败的事件不得使整个 revision 无法收尾：记录失败次数，超过上限的事件跳过并告警，其余照常 `mark_revision`；N4 净额相减语义写入文档。登记（非本任务）：补差金额跨预算阈值的 `budget_alert` 与调整事件的 `usage` 导出归 Task 28/P8（outbox 事件）；所有按事件汇总 token 或费用的读者必须过滤 `kind = 'usage'`（P4 用量日志、导出、对账），作为计划约束。错了的代价：S1 的重查增加一次查询 | Task 27、22c、28、P8、P10 |
| E-LIVE-1（用户决定，**[用户决定]**） | 用户决定不安装 Ollama（及 Keycloak），依赖它们的真实验证先跳过；规则与欠账登记见路线图"live 验收欠账登记"。对本计划：Task 32 的 `OllamaAdapter`、`ModelDiscovery`、`ActiveProbe` 照常实现，`infra_providers::ollama`、`e2e::ollama`、`jobs_p3` 的 live 用例照常编写、环境缺失时跳过，Task 32 的验收行保持"实现中"；Task 33–44 依赖 provider 凭证（未在本次决定内，仍待用户提供）。D1 两层退出：核心退出 = Part A 全部通过；P3 退出需 Part B 在 `LITELLM_TEST_MODE=release` 通过，当前不可达，如实保持"实现中"。 | Task 32–44 |
| E-T22b-1（Task 22b 评审，**[设计方决定]**） | 评审 spec ✅、Approved，无必修，应修 S-1、S-2、S-3、S-5、S-6、S-7。接受：单个提交；`continued_response_is_not_cached` 作为绊线（流式无缓存路径时空洞通过，将来加流式缓存写入而漏排除续写则失败），Task 42 补正向对照；`resume_for` 在某目标上界用尽时结束续写（保守；改为试下一个目标列为 nit，本轮一并做）；`adapter.rs` 未改而由 spec 声明 `assistant_prefill`（与目录 `supports_assistant_prefill` 相与，deployment 不可放宽）；准入被拒时以原上游错误帧结束；真实字节续写回放属 live 欠账（E-LIVE-1）。应修（一轮）：S-1 续写显式次数上限（domain 命名常量，默认 2）并保证 `excluded` 跨次累积（不得 A→B→A 往返），测试：连续切断达上限后以协议错误结束、不再续写、账本无悬挂；预算耗尽测试（删除 deadline 检查的改坏版本必须被杀）；S-2 补测试：续写在提交点前失败时账本状态（新 attempt 以 `SettleNotInvoked` 或按状态码结算，无悬挂预占）；S-3 补 chat 与 messages 的 `delta_facts` 逐字段测试（tool_calls、reasoning、audio、images、annotations、server tool 块）与 messages `constrains_output`（`messages.rs:212`）测试，使删除任一映射都失败；S-5 续写打开循环同时监听 `tx.closed()`，客户端在续写打开期间离开时不再发起 admit 与上游打开，补断开测试；S-6 `in_band_error()` 的类别按事件类型映射（overloaded_error → `Overloaded`、rate_limit_error → `RateLimited`、其余 → `Server`），影响冷却、fallback 与续写资格，补测试；S-7 补 `takes_prefill` 适配器一半的失败测试（桩声明 `assistant_prefill: false` 时不作续写目标）；授权测试补 `allowed_models`、`deployment_id` 固定、BYOK、连续性域四种。S-4 流末 seam 在结束 chunk 之后输出残余文本（`finish_reason`/`message_delta` 之后）：续写结束前先 flush seam 再转发结束 chunk，补测试。nit：`requires_full_response` 不可达分支删除；`close_stream` 过长则拆分；确认截止时间从请求起算会让长流很少被续写，写入设计 A.3.6 备注为"续写受剩余 request_budget 约束"。错了的代价：续写更保守 | Task 22b、42 |
| E-T25-1（Task 25 评审，**[设计方决定]**） | 评审 spec 缺项为 embeddings、count_tokens 与别名 `/embeddings`（无 CallEndpoint）：接受，登记到 Task 23 各加一条 `.route`；质量需修。必修（一轮，B 实现者）：M1 `models.rs` 的 `servable`、`expand_wildcard` 与 `pipeline.rs` 的 `check_wildcard` 的 catalog_only 判定漂移（前者用带 `provider/` 前缀回退的 `catalog::lookup`，后者没有），抽一个共享谓词（放 app，两处调用），测试：目录只有 `mistral/mistral-small-latest` 时列出的模型必须可请求；S2 补测试，event_logging 打满后错误 key 请求仍为 401 而非 429（把 scope 改回 `Ip` 的改坏版本必须被杀）；S4 `/health/backlog`、`/health/shared-status` 不得对普通租户 key 开放，改为需要 drain_token 或 admin 作用域，测试；S7 `get` 与 `list` 对无 settings 的 group 行为一致；N2 合并 `traced` 与 `serve` 的重复 Entry 构造。登记不修：S1（先读 32 MiB 再认证）与 S3（body 读超时）为服务层问题，Task 26 验收必须含：未认证前的缓冲上限（tower body limit）与 header/body 读取超时，以及端到端 `into_make_service_with_connect_info` 的真实 serve 路径测试（S6）；S5 `/health/drain` 方法保持 GET（旧行为对等），设计 D34 无异议，Task 26 评审时复核 token 失败限流；N1 逐跳头由 Task 21 出站头白名单负责，Task 26 复核；concerns 5（fail-closed 503）、6、7（x_litellm 缺 `supported_reasoning_efforts`，价格覆盖在 Task 28）接受；EdgeRefusal 与 AppError 并存接受，B→A 合并时并入 AppError（merge 的穷尽 match 需新增分支）。错了的代价：Task 26 范围变大 | Task 25、23、26 |
| E-T22c-1（Task 22c 评审，**[设计方决定]**） | 评审 spec 条件通过、质量需小修，无多收/漏收/悬挂预占类必修；独立证实：败者先 drop 流再结算、子令牌不误取消、"败者不会以 Served 返回"论证成立、对冲授权复用 `route_request`。事实更正：`fastest_response` 在策略校验中从未被拒绝（E-T22-3 前提不成立），`max_parallel` 2..=5 校验已存在，E-T22-2"mock + 流式 400"作废。应修（一轮）：S1 `hedge_delay_ms` 加 domain 命名常量上限（不超过请求预算上限，校验 400 `invalid_control`/策略校验拒绝），防止 `Instant + delay` 溢出 panic；下限不加（`max_parallel` 封顶，无自旋）；S2 `hedge_launch` 的 route_open/admit 不得在 select 分支体内阻塞 `running` 轮询，发起准备与 `running` 并发，发起前检查取消；S3 对冲败者的计费语义：流式败者 reason 改为新增 `PartialReason::HedgeLost`（不再标 `ClientCancelled`），非流式开连接中被取消的败者保持 `NoEvidence`（零费用、状态 uncertain），写入设计 A.3.13.1 备注（Task 45 回写），并在测试中固定；S4 补对冲授权测试：`deployment_id` 固定时不发起第二个 attempt、`allowed_models` 不授权的部署不被对冲；S5 `a_request_that_turns_hedging_off` 改确定性（首个 attempt 加 `silent_for`，对冲开启必为 2 次准入，关闭必为 1），并证明被杀；nit 一并：`mock_stream.rs` 去掉 `#[rustfmt::skip]` 凑覆盖的写法（不可达分支用类型消除而非单行化）、核对 `snapshot_p3.rs:306` 的 `max_parallel:1` 与校验范围的冲突、确认 22b 对"messages 已转发 stop_reason 但缺 message_stop"不再续写并补测试。登记不修：`row_detail` 固定 `captured_model: None`（租约恢复/手工结算事件无法补价）→ Task 27 后续/28 核对项；`during_call` 每 attempt 重复触发外部插件 → P8 插件语义；`run_hedged` 过长拆分与 BTreeMap→Vec、mock chat tool_calls finish_reason 写成 `tool_calls` → 本轮 nit 顺手做。错了的代价：对冲败者审计语义变细 | Task 22c、27、45 |
| E-T23-1（Task 23 评审，**[设计方决定]**） | 评审 spec 有条件通过、质量需小修；独立证实：根 op（part 0）NotInvoked、各 part 独立 key 一次 admit/dispatch/settle、已成功 part 用量必计费、部分成功后不重试/fallback、fan-out 禁 hedge、`saturating_add`、count_tokens 授权同源且不占 tpm、不新增第三种边缘错误。必修（一轮）：M1 `embeddings.rs:99-112` `renumbered` 只校验条数、按数组位置覆盖 `embedding.index`，上游 part 内乱序/重复/缺项（如 [1,0]、[0,0]）会静默错位——改为要求每个 part 的 index 恰为 0..len 的排列，否则 malformed（用量照计，不重试）；补 merge 与 pipeline 用例。同轮：S3 mock 对 N 条输入返回 N 个零向量（`mock_response` 取得请求入参），补测试；N1 `attempt.rs` 悬挂的 doc 回到 `open_upstream` 之上。接受：批大小取组内最小（embeddings 按 token 计费，多调用只增延迟与 rpm，设计注明）；count_tokens 取首个原生部署（不做健康/cooldown/亲和，失败即返回，D33 不重试）、平台凭证原生计数只占 rpm；根 op 每个 fan-out 请求一条零费用 NotInvoked 事件（Task 28/消费方统计须过滤 part 0）。登记：S1 真实 HTTP 断开时 handler future 被丢弃，pipeline 须在脱离请求生命周期的任务中运行并结算（E-T22-2 同类）并加 server 级真实断开用例、S2 `embeddings_max_inputs` 与 `part_concurrency` 必须进 Task 26 的 `[inference]` 配置清单（保守默认、NonZero、硬上限、deny_unknown_fields，写明单请求上游并发 = permit × part_concurrency）、验收确认边缘 max_body_bytes → Task 26；`/embeddings` 无 /v1 别名与 D15 冲突，Task 45 回写 D15 为"除 `/embeddings`（api_base 不带 /v1 的兼容别名，E-T25-1）外不提供无 /v1 别名"并同步 A.2-g01、§8.23.13；compat spec `Capabilities.tokenizer` 生产恒 None（D33 provider→tokenizer 名映射未落地）→ Task 11b 后续或 Task 28；count_tokens metrics → Task 28；N2 `run_parts` 过长并把通用 fan-out 机制（Routed、with_parts、run_parts）拆出 `fanout.rs`：**[设计方决定]** 现在做（新文件属计划内拆分，职责为 fan-out 编排，消除 attempt.rs 对 embeddings.rs 的反向依赖），N4 低风险存活变体补断言（`capacity_of` 非原生过滤、unboundable 传播、`total_usage` Estimated 分支）。≤2 提交，末尾 (E-T23-1)。错了的代价：多一轮 | Task 23、26、28、45 |
| E-T28-1（Task 28 评审，**[设计方决定]**） | 评审 spec 有条件通过、质量需小修；独立证实：标签仅 model_group/provider/protocol/status_class/direction/org，`model_group` 取模式名，非白名单私有资源折叠 `org_private`/`other`（租户无法放大基数）、本任务无 `/metrics` 端口、分层静态无违规。必修（一轮）：M1 fan-out 部分失败（`fanout.rs` `conclude`/`succeeded` 返回 Err）时已成功 part 的用量与成本须写入 `Observed`（账本已计费而指标为 0 属口径错误），补测试（3 个 part 2 成功 1 个 502：tokens/spend 等于两个成功 part 之和）；S2 客户端离开（流式 `client_left`、非流式 `Cancelled`）不得计入 `request_failures_total`，裁定：请求计数 `status_class` 增 `cancelled`（有界枚举值），不计 failures，补流式与非流式测试（改成 Success 或计入 failures 的变体必须被杀）；S3 补管道层 affinity 命中/未命中计数用例（亲和对调变体必须被杀）；S4 删除无发射点的 `CooldownOpened` 变体、`litellm_deployment_cooldowns_total` 与对应测试行（发射方实现时再加）；S7 span 的 `gen_ai.request.model` 改用 model_group 名（设计 §8.9 第 1646 行，不用客户端实际模型名/`captured_model`）；nit 一并：缓存命中请求的 `RequestLabels.provider` 与该次 `cache()` 计数的 provider 口径一致并写明缓存命中 tokens 口径；负成本钳到 0 时记一条限频 WARN（不含租户数据）。登记不修：S5 `litellm_deployment_state` 需 gauge/scrape 时读取路由健康，**归 P8（暴露 `/metrics` 端口的任务）**，Task 26 不做，P8 计划 Interfaces 同步，设计 §8.9 注明；S6 `LossyReport::record` 暂无 src 调用点（桥接尚未接入管道）→ 桥接接入管道的任务接线，Task 46 关账必须核对 src 调用点不为零，否则删除；count_tokens overhead 含对冲等待、流式 provider.call 无 `gen_ai.usage.*` → 接受。验证要求：`xtask deps` 单独实跑并给出明确退出码；变异逐个单独应用并归因（亲和对调、上游时长丢弃必须各自被杀）；对 `infra-telemetry` 与 `app/inference` 的新代码跑 llvm-cov（`CARGO_PROFILE_RELEASE_FAST_STRIP=none`，`cargo llvm-cov report` 单独一步），未覆盖行逐一说明；报告写入后确认已 `git add -f` 无需，仍留 .superpowers。≤2 提交，末尾 (E-T28-1)。错了的代价：指标口径更细 | Task 28、P8、46 |
| E-T26-3（P3 Task 26 评审，**[设计方决定]**） | 评审 spec 有条件通过、质量需修后通过；独立证实：管道在 TaskTracker 任务内运行并结算、流式不取消 `inbound.cancel`、关停顺序与设计一致、非流式在宽限期后交租约恢复（operation key 幂等不重复计费）、认证先于读 body、`header_read_timeout` 已配、XFF 自右向左以 trusted proxy 为界、drain 节流先比 token 且表有界不被清空、`EdgeRefusal` 零引用且无第二套错误表达、非 `api_key` 凭证 fail closed 且不泄露。必修（一轮）：M1 `read_body` 的 idle 超时只针对单个 chunk，无总时限，`event_logging`（无需认证）可被逐字节滴灌挂住连接——给 `event_logging` 加总读取时限（命名配置，默认数秒）、认证路由加总 body 读取时限（命名配置，默认保守），补测试（逐字节滴灌返回 408，改坏版本被杀）；S2 `settle`/`transact`/`claim_expired`/`renew`/`take_over` 走 admission 池（2s `statement_timeout`）导致热点账户行锁等待超时、租约恢复同池同失败——这些写入改走 `jobs` 池（`PgBillingRepo` 已持有），预调度界限只约束 admit 与 dispatch，补测试（热点锁等待 >2s 的结算仍成功）；S3 `allow_private_cidrs`：加载时拒绝与 link-local（含 `169.254.0.0/16`、`100.100.100.200/32` 元数据）、多播、`0.0.0.0/8` 重叠的条目（回环可放行供测试），默认空，补校验测试；S4 `[http.record]` 在录制钩子接线前配置即启动失败（exit 2，明确说明"录制未接线"），不得只 WARN；S5 删除无消费方的死配置 `image_fetch_timeout`、`image_max_bytes`、`request_images_max_bytes`、`spawn_blocking_threshold_bytes` 及示例中过期文字（消费任务落地时再加）；S6 `auth/cache.rs` `hit_local` 的本地计数 map 设上限（命名常量约 10 万条）并 fail closed（满时对新 scope 拒绝），补测试（既有缺口，改动小，现在修）；S7 `[inference] estimate_margin_permille` 与 E-T10-1 的 `cost_bound.estimate_margin_permille` 合并为一个键（保留 E-T10-1 位置），删除重复；S8 `ConfigError::kind` 的字符串前缀分类改为带类型变体。nit：文档注明关停最坏耗时约 `2×grace + 5s`，部署的 `terminationGracePeriod` 需覆盖；确认 `ProductionCredentials` 的 `SecretField::Reference` 重复解析依赖 `Resolver` 缓存。登记：设计回写（Task 45）——`per_scope_headers`、`event_logging_per_minute`、`drain_timeout`、`body_idle_timeout`、`capabilities`（全局生效）、`allow_private_cidrs` 的设计位置（§8.14 唯一私网例外是 K8s Service，`allow_private_network` 须逐 deployment 由 platform_admin 放行）；`finish_calls` 的 `shutdown.cancel` 对非流式不可观测，真流式验证归 Task 32（P-17）；crates/server 无 llvm-cov 覆盖（进程测试），接受；录制钩子接线归 Transport 钩子所属任务（D22）。≤2 提交，末尾 (E-T26-3)。错了的代价：配置更严 | Task 26、32、45 |
| E-T29-1（Task 29 评审，**[设计方决定]**） | 评审 spec 有条件通过、质量通过；独立证实：package.json 仅两个官方 SDK 且精确钉死、lock 9 包均含 integrity 且 resolved 指向官方 registry、`npm ci --ignore-scripts` 在 `src/sdk.rs` 确实使用、node_modules 被忽略、case 脚本只向传入 base_url 请求且 key 经环境变量传递（非命令行）、p3_wiring 可见性改动仅限测试代码、src 无 unwrap/expect/panic。必修（一轮）：M1 `suite/sdk.rs` 的 `BUDGET_CODES` 同时接受 `budget_exceeded` 与 `cost_unbounded`，等于没有任何用例断言真正的 `budget_exceeded`——拆成两个精确断言用例：`errors_openai_cost_unbounded_402`（现有 0 预算场景，精确断言 `cost_unbounded`，符合设计 §4.3/E-T10-1③/E-T24-1 的 Unboundable→402）与 `errors_openai_budget_exceeded_402`（构造上界可证的 model group，设很小的正硬预算，先消耗再请求，精确断言 `budget_exceeded`），Anthropic billing 同理断言 code/message，删除 `BUDGET_CODES` 与动态比较；M2 wire 断言先于 SDK 断言触发，SDK 半段独立杀伤未证明——采用 (b)：wire 半段降为独立 `*_wire` 用例，SDK 半段作为独立用例（无 `LITELLM_TEST_NETWORK` 时按 E-LIVE-1 skip 并登记），并补专门的 SDK 半段变异（wire 断言仍通过而 SDK 才会变化的点：`error.code` 改为数字、Anthropic `type:"error"` 改值、`retry-after-ms` 带单位、去掉 `Retry-After` 头），两个 402 用例各做变异证明。应修：S1 `retry_after`/`retry_after_ms` 断言注明设计 A.3.3.1 出处（`Retry-After = ceil(ms/1000)`），若设计无此条则删去；S2 Anthropic 的 `invalid_control` 若设计未定义 `param`，在计划表注明仅断言 message；S3 ENVIRONMENT.md 写明 SDK 半段须显式 `LITELLM_TEST_NETWORK=1`（否则按 E-LIVE-1 skip 并写 skipped.tsv），建议 CI 的 release/record 流程设置，并注明仅使用测试 key；S4 变异批次结束后强制重建 `litellm-server` 并在报告登记（不依赖 mtime 作为唯一保证），重跑 `sdk::`；nit：删除 M1 修复后多余的 `cost_unbounded` 注释。≤1 提交，末尾 (E-T29-1)。错了的代价：无 | Task 29 |
| E-T32-1（Task 32 评审，**[设计方决定]**） | 评审 spec 有条件通过、质量需修后通过；独立证实：SSRF 默认策略未放宽且 org 部署经 `public_only`+`org_egress`、NDJSON 恶意变体（行长上限、非 JSON、缺 done、中途重置、`error` 字段、`done` 之后不读）、usage 解析（`Option<u64>`，负数/浮点/溢出走 malformed）、错误映射不透传、凭证 `HeaderValue` sensitive、发现名称校验与按凭证去重且失败不清空目录、真实流式等价用例经真实 server 进程与账本并检查上游连接确实关闭。必修（一轮）：M1 嵌入成本上界低估（`ollama.rs` `bound()` 对 `Input::Texts(N)` 整批发送但只取 1×窗口）——上界取窗口×条数（用 `count`）或设 `max_batch` 让管道拆分，补变异杀伤用例（N=100 的上界不低于 N×窗口）；M2 输出/输入上界可能小于实际发送的 `num_predict`、`num_ctx`——适配器发送前把二者钳到 bound 所用的值（`default_max_tokens` 大于目录上限、`num_ctx` 大于目录 `max_input_tokens` 同理），或超限时 `BadRequest`，二选一并补测试；S1 探活 `open()`（admit/dispatch）失败时不上报 `Failed{cooldown_ms}`，只释放探活权（账本故障不得变成路由故障），补 `jobs_p3` 用例覆盖 admit/dispatch 失败；S2 失败探活结算按 §8.7.1：仅 `sent=false` 或声明不计费的状态码用 ProvenZero，其余（发送后的超时、连接重置、5xx）按既有 `settle.rs::failed()` 规则（PartialEvidence/估算 1 token），不得为 D9 另开例外；S3 增加 `probe_interval_s` 下限校验（≥30 s，命名常量）并在设计写明"默认关闭、仅 Exact 组 cooling 部署、受 try_probe 权与冷却限频"为可接受的封顶理由（不加全局开关）；S4 `prepare` 失败（无系统团队/价格/凭证）改为 `mark` 并限频记录，不再每 5 s 整个 job Err 与 error 日志；S5 探活的 `HealthKey.org` 按部署的 `owner_org` 填写（org-private 部署的 OrgOnly 冷却必须能被探活看到并解除），核对 §8.3 并补用例；S6 `/api/tags` 响应体上限改为小得多的专用常量（如 1 MiB）；S7 `docs/superpowers/live-acceptance-register.md` 的 Ollama 行（G15 及第 21、70、155 行附近）补具名用例与实际变量名 `LITELLM_TEST_OLLAMA_{URL,MODEL,EMBED_MODEL}`，并登记补验"org-private 发现与探活无法对本机假 ollama 演示（出站策略拒绝回环），需在有可达私有/公网 ollama 的环境补验"。设计回写（本轮一并做，标 [实现期回写] 与 E-T32-1）：§8.3 约第 1556 行与 §8.16 约第 2748 行的"走同一 AdmissionService、作用域固定 probe"改为 `BillingRepo` 直连、`origin=system`、空预算作用域、`SystemTeamRepo` 取 owner 的系统团队；失败探活结算规则（按 S2）；org-private 探活使用租户凭证、费用记入 `org-system` team、计入组织 spend、无租户预算约束。nit：probe.rs 未覆盖行（`Ping::Embeddings`、`Outcome::Stream`、30 s 超时、admit/dispatch 失败）补测；报告说明 llvm-cov 下 e2e 因子进程找不到二进制而失败，并确认正式运行中它们为绿。≤2 提交，末尾 (E-T32-1)。错了的代价：探活失败结算更保守 | Task 32、45b |
| E-T32-2（Task 32 自动安全评审跟进，**[设计方决定]**） | 对已提交的 c67f9dbb04 `app/src/jobs/probe.rs` 的两个真实缺陷：(1) 失败探活在发送后（5xx、超时、重置）经 `failed()` 结算为 `uncertain` 且无结算依据，`uncertain` 没有过期机制（E-T21-1 遗留），按 D9 会累计进部署与租户积压并阻塞租户——付费上游持续故障时每个探活间隔多一个 uncertain，积压阈值（org 100、platform 1000）被探活耗尽。E-T32-1 S2 已写明"按 `PartialEvidence` 或估算 1 token 结算"，实现把它做成了 uncertain，偏离；修正：发送后失败的探活以 `PartialEvidence`（估算用量，探活成本有界，1 个微小请求）结算，不留 uncertain，不声称 ProvenZero；另加硬上限——部署上存在未决的探活 operation 时不再探活（兜底，正常情况下应为 0），并补测试（持续 5xx 的上游探活 N 次后部署积压不增长；估算成本可见）；(2) `open()`（admit 加 dispatch）之后若 `take_right` 出错或 not-invoked 分支的 settle 出错，已 dispatch 的 operation 泄漏——所有 `open` 之后的错误路径必须先以 `CallEnd::NotInvoked` 结算再返回，或改为先取探活权、失败释放；补测试（take_right 注入错误后无悬挂 dispatched operation）。变异批量验证。错了的代价：无 | Task 32 |
| E-T45-1（Task 45 实现，**[设计方决定]**） | ① 10 篇 ADR 已写入：设计 ADR-001 -> `adr_023`、002 -> `adr_024`、008 -> `adr_025`、015 -> `adr_026`、016 -> `adr_027`、017 -> `adr_028`、018 -> `adr_029`、024 -> `adr_030`、036 -> `adr_031`、037 -> `adr_032`，设计 §14 的两套编号映射与"P3 已写入"段已补；② 设计回写按"以已落地实现与计划裁定为准"处理，冲突处在设计里标 `[实现期回写]` 与裁定编号；③ 附录 A.3.3.1 的 D7 新行用 **D-T5**，不用计划原文的"D-T4"：已有的 D-T4 是"流式请求客户端中途断开"，重名会让 parity 核对出现歧义；④ 附录 A.1 的 15 行：六个 compat provider（mistral、deepseek、xai、groq、fireworks_ai、together_ai）记"实现中"，其余 9 行（含 ollama）记"未开始"，范围列为 D14 的"原生端点 ∩ Call 端点"，已验收端点均为"无"，因为适配器响应方向与录制验收都在 Part B；⑤ A.2 的 g01、g03、g49 相关行：chat、completions、embeddings、messages、count_tokens、`/engines`、`/openai/deployments`、event_logging、三个 health 行记"实现中"（经真实 provider 的端到端随 Part B），`/queue/chat/completions` 记"不适用"；⑥ A.3.3.1 的 D-W1、D-T1、D-R1、D-H1、D-H2、D-B2、D-PTU1 改记"已验收"（`api_http::admission_http::*`）；⑦ **retention-check 已由用户裁定**（2026-11-05）：缓存条目 TTL 取缓存 TTL、组织请求日志保留期与 team 的 body_retention_days 的最小值，保留期为 0 等价于不缓存，写入时计算、读取时不再检查，不新增字段，已写入设计 §8.5 与 `adr_026`，实现任务为 P3 Task 45b；⑧ 计划 Task 18 中"ADR-008 为 MCP 会话 ADR"的更正：设计 ADR-008 是编译期插件，对应 `adr_025`，MCP 会话恢复的正式文件 `adr_008` 对应设计 ADR-019，两者无关 | Task 45、18、21、24 |
| E-T45-2（Task 45 补记，**[设计方决定]**，Part B 回写） | ① Task 32 至 40 的报告中改变设计语义的裁定已写入设计 §7.3.8（紧接 P3 回写段之后、能力矩阵小节之前，条目 1 至 10 为裁定，条目 11 为未裁定的待办），范围：客户端头通道 `ClientHeaders`、凭证不回落宿主身份与组织凭证拒绝 `secret://`、令牌只发往固定主机、客户端媒体门（E-T38-1）、count_tokens 原生集合、按原生协议声明能力、hook 契约补充（E-T39-1）、Vertex 与 Gemini 用量与上界、Bedrock 事件流上限、桥接器响应与流方向规则（含 `reasoning_items` 扩展字段名，Task 40a 报告要求的回写）；② **E-T32-2 取代 E-T32-1 的探活失败结算**：发送后失败以 `PartialEvidence` 结算，不进入 `uncertain`，本实例有未决探活的 deployment 不再探活，设计 §8.3 与 §8.16 表同步改写（代码 `e141e6ac17`）；③ 附录 A.1 的 ollama、openai、azure、anthropic、bedrock、vertex_ai、gemini、azure_ai、cohere 九行由"未开始"改为"实现中"，"已验收端点"仍为"无"，"凭证就绪"仍为"否"，改状态的依据是适配器与 doc 示例用例已交付，不是录制或 live；④ **未复跑**：Task 45 Step 2 的 `xtask zero-python` 退出码 0（本轮不得编译，首轮提交时的结果不在账本里），`ls docs/adrs` 已核对 adr_023 至 adr_032 存在；⑤ **未裁定的遗留项**（来源为各任务报告，等控制方或用户决定，本轮不做）：流式 fan-out 合并未实现，b8 的 `thought: true` 片段不看请求，Foundry gpt-5 与 o 系列的 `max_completion_tokens` 改名，cohere 错误 498 的归类，azure_ai 上 Cohere embed 的 `max_batch`，anthropic 的 `anthropic-version` 与真实凭证核对，四个 provider crate 的私有请求发送辅助代码与 core `Sender` 的去重，Task 33 报告里 azure_ai 的 `ct` 是否原生 | Task 45 |
| E-T46-1（Task 46 状态，**[设计方决定]**） | Task 46 本轮未执行：Step 1 至 5 需要 `cargo fmt`、clippy、build、`test_suite`、`llvm-cov` 与 xtask，Step 6 需要凭证、录制与环境，本轮只做文档，没有任何这些命令的结果。已知会阻塞 Step 5 与 Step 6 的事项：路线图登记 补-f1（覆盖率缺口，domain 98.50%，app 的 admission、billing、router 合计 89.32%）；Step 4 要求 0 ignored，`dist/test_suite/skipped.tsv` 须逐条列入 Part B 与 P1、P2 遗留的 live 组（Task 32 的 8 个 live 用例，Task 33 至 43 的录制与 SDK 用例，见 live 登记第 2.3 节与各 Task 登记）；Task 44 的 `docs/bench/2026-p3-g3-k6.md` 仍是模板，没有 run record，需要 adr_007 的环境与 k6（G14）；Step 6 缺失变量见 live 登记 G1、G7、G14、G15、G16、G17。Step 7 的提交正文须写明本任务全量编译次数。结论：Task 46 不得记为完成，P3 退出（含 Part B 与 G3）未达成，保持"实现中" | Task 46 |
| E-T24-1（Task 24 评审，**[设计方决定]**） | 评审 spec ✅（附偏离裁定）、Approved 待应修项。接受：`BridgeUnavailable` 为 501 `server_error`/`bridge_unavailable`（条件永久，501 无 `Retry-After`）；`AppError::Bridge` 为 400；429 的 code 保留 `rate_limited`/`limit_is_zero`（D10、brief、P2 `code()`；原 Python 无此 code，其体内 `code` 为状态字符串，故对等不裁决；若要 OpenAI 线上对等，只在 `code()` 改一处）；`Unboundable` → `cost_unbounded`/402（§4.3、E-T10-1 ③、Task 21 测试、D10 均要求），P2 测试 `unboundable` 断言的修改在此补记裁定（仅该一处）；静态 code + `param` 放参数名；D-B2、D-PTU1、D-W1 场景接受。应修：S1 写出 `rate_limit_type` 与 `reset_at` 响应头（A.3.3.1 "429 头"行；`RateLimitRejection.reset_at` 是普通字段，类型字符串由 app 层小访问器给出，api-http 不引用 ports `LimitKind`）；S2 d_w1、d_h2 断言 `x-ratelimit-reset-*`；S3 d_h1 补第 6 次被拒调用，断言 429 上的 team 作用域头，成功响应断言一对 tokens 头；S4 `AppError::is_client_fault` 与 HTTP 映射一致（4xx 为客户端，5xx 不是），`Auth(NotReady/Persistence/Unavailable)` 与插件 5xx 不再计 `ClientError`，并加覆盖 `all_rows()` 的一致性测试；N1 插件 code/message 限长（code ≤ 64、message ≤ 512 字符）并去除控制字符，插件 code 不得等于保留 code（相等则改为 `plugin_rejected`）；N7 "uncertain backlog" 对外用通用文案，细节只进日志；`set_team`/`make_ptu` 移出 `rig.rs` 末尾，放入 `admission_http.rs` 作本地扩展；N5 `make_ptu` 与 `set_team` 一致地发布快照；N2/N3 若顺手可补，不强求。合并顺序：Task 22 先合入 A，B 再合并 A、重放 14 处可见性改动（机械）。合并项（命名，归 Task 22/26）：推理管道把 `BridgeError` 映射为 `AppError::Bridge`（目前无生产者）。Task 45 回写：A.3.3.1 的 `rate_limit_exceeded` 改 `rate_limited`；spec 第 1481 行 `unboundable`/400 改 `cost_unbounded`/402；补 Bridge 与 BridgeUnavailable 两行。错了的代价：无 | Task 24、22、26、45 |

---

# Part A — 不依赖上游录制

### Task 1: P3 新 crate 骨架与依赖门禁（§5.1、§5.2，D12）——**已完成（`ce13cc67a9`）；控制方修正轮删除 test-support（P-12）**

**Files:**
- Create: `crates/{protocol, infra-providers-core, infra-providers-openai, infra-providers-compat, infra-providers-anthropic, infra-providers-aws, infra-providers-google, infra-providers-azure-ai, infra-providers-native, infra-cache-memory}/{Cargo.toml, src/lib.rs}`（只有 crate 文档与 lints，`[lints] workspace = true`）
- Modify: 根 `Cargo.toml`（members 与新 crate 的 workspace 依赖；第三方依赖由首个使用者加入，P-10）、`tests/test_suite/Cargo.toml`（依赖 `litellm-protocol`）
- Test: `tests/test_suite/suite/xtask/deps_p3.rs`

**Interfaces:**
- Produces: 包名 `litellm-protocol`、`litellm-infra-providers-<family>`、`litellm-infra-cache-memory`；每个 provider 族 crate 依赖 `litellm-infra-providers-core`。

- [x] **Step 1: 写失败测试** `xtask::deps_p3::p3_crates_are_classified_and_clean`：`cargo metadata` 构建的 `CrateGraph` 含上述 10 个包，`layer_of` 均非 `None`，`check` 无违规；`xtask::deps_p3::family_crates_do_not_depend_on_each_other`：把 `(litellm-infra-providers-openai → litellm-infra-providers-compat)` 加入图后报 `Forbidden`。
- [x] **Step 2: 确认失败**：`cargo check -p litellm-test-suite --tests` 报 `litellm_protocol` 未找到。
- [x] **Step 3: 建立骨架**，`xtask deps` 0 违规。
- [x] **Step 4: CP**（过滤 `xtask::deps_p3`）。
- [x] **Step 5: Commit**：`chore(workspace): add p3 crate skeletons`。

### Task 2: P2 终审转来：账本编排唯一入口、infra 用 `IdGen`、PTU 统计族（E-FR-1 S2/N2，E-T24-1，D4、D5、D6）

**Files:**
- Modify: `crates/app/src/billing/mod.rs`（删 `Billing`；加 `settle_item_for_end`、`settle_item_partial`、`ManualResolution`）、`crates/infra-postgres/src/{billing/admit.rs, billing/mod.rs, billing/settle.rs, catalog.rs, end_users.rs, partitions.rs}`（`ids: Arc<dyn IdGen>`）、各 `Pg*Repo::new` 调用点（`crates/server/src/startup.rs`、test-suite）、`crates/domain/src/usage/detail.rs`（`Provisioned`）、`crates/app/src/jobs/ptu.rs`
- Test: 迁移 `tests/test_suite/suite/app/billing/{mod.rs, recovery.rs}`、`infra_postgres/billing/admit.rs`、`infra_redis/limiter_diff.rs`、`suite/app/jobs_p2.rs`、`suite/domain/usage.rs`；调用 `Pg*Repo::new` 的 `tests/test_suite/src/{billing.rs, pg.rs, tenant.rs}`；新增 `suite/infra_postgres/ids.rs`

**Interfaces:**
- Produces: `app::billing::{settle_item_for_end(op: OperationId, end: CallEnd, detail: UsageDetail, pricing: &Pricing<'_>) -> Result<SettleItem, BillingError>, settle_item_partial(op: OperationId, e: PartialEvidence, admitted_prompt: u64, detail: UsageDetail, pricing: &Pricing<'_>) -> Result<SettleItem, BillingError>, ManualResolution<R: BillingRepo>::{new(repo: R, instance: InstanceId), resolve_as(&self, actor: &Subject, op: OperationId, verified: Money, evidence: serde_json::Value) -> Result<SettleOutcome, BillingError>, resolve_not_executed_as(…)}}`；`PgBillingRepo::new(pools: &PgPools, cfg: BillingConfig, ids: Arc<dyn IdGen>)`（其他 Pg repo 同样追加 `ids`）；`EndpointFamily::Provisioned`（`name() == "provisioned"`）

- [x] **Step 1: 写失败测试**：
  - `infra_postgres::ids::billing_ids_come_from_idgen`：注入按序产生 `Ulid::from_parts(1, n)` 的 `IdGen`，`admit` 一个 op → `billing_operations.id`、`budget_reservations.id` 均等于序列值。
  - `infra_postgres::ids::settle_event_ids_come_from_idgen`：结算后 `spend_events.event_id`、`event_outbox.id` 为序列值。
  - `app::billing::settle_item_for_end_proven_zero_is_zero_cost`、`settle_item_partial_prices_partial_usage`（取原 `settle_end`/`settle_partial` 用例的断言与数值，改为构造 `SettleItem` 后经 `AdmissionService::settle` 结算）。
  - `app::jobs_p2::ptu_accrues_once_per_deployment_day` 断言 `detail.family == EndpointFamily::Provisioned`（原用例更新）；`domain::usage::provisioned_family_name_roundtrips`。
- [x] **Step 2: 确认失败**（`cargo check` 报 `settle_item_for_end` 未定义）。
- [x] **Step 3: 实现**；删除 `Billing` 与其全部调用点；`xtask sqlx-prepare`。
- [x] **Step 4: CP**（过滤 `app::billing infra_postgres app::jobs_p2 infra_redis::limiter_diff domain::usage`）。
- [x] **Step 5: Commit**：`refactor(billing): make admission the single ledger entry and inject idgen`。

### Task 3: `litellm-protocol`：OpenAI 族线协议（§7.1、§12 protocol 行，D19）

**Files:**
- Create: `crates/protocol/src/{extra.rs, chat.rs, completions.rs, embeddings.rs, responses.rs, models.rs, sse.rs}`；移植 `REF/litellm-rust/crates/llms-types/src/formats/{chat_completions,responses}/`（去掉 `serde_compat`、`test_support`）
- Test: `tests/test_suite/suite/protocol/{mod.rs, openai.rs}`

**Interfaces:**
- Produces: `protocol::Extra`（`BTreeMap<String, serde_json::Value>`，`#[serde(flatten)]`）；`chat::{Request, Message, ContentPart, Tool, ToolChoice, ResponseFormat, StreamOptions, Response, Choice, Chunk, ChunkChoice, Delta, Usage}`；`completions::{Request, Prompt, Response, Chunk}`；`embeddings::{Request, Input, EncodingFormat, Response, Embedding, Usage}`；`responses::{Request, InputItem, OutputItem, Response, StreamEvent, Usage}`；`models::{Model, ModelList, LitellmModelInfo}`（`x_litellm` 扩展，§8.27.2）；每个 Request 类型 `const KNOWN_FIELDS: &'static [&'static str]`（§7.4.3 规则 4 的参数名集合）；`sse::{encode_event(name: Option<&str>, data: &str) -> Bytes, DONE: &[u8]}`；大请求体透传字段为 `Box<RawValue>`（§5.3）

- [x] **Step 1: 写失败测试**：`protocol::openai::chat_request_keeps_unknown_fields_in_extra`（`{"model":"m","messages":[…],"foo":{"x":1}}` → `extra["foo"]`，重序列化后键集合相同）；`chat_known_fields_cover_openai_params`（`KNOWN_FIELDS` ⊇ `temperature, top_p, max_tokens, max_completion_tokens, stop, tools, tool_choice, parallel_tool_calls, response_format, seed, stream, stream_options, user, n, reasoning_effort, logprobs, top_logprobs, logit_bias, presence_penalty, frequency_penalty, metadata, store, service_tier, modalities, audio, prediction, web_search_options`）；`completions_prompt_forms`（字符串、字符串数组、token 数组三种反序列化）；`embeddings_input_forms`；`responses_input_items_roundtrip`（`function_call_output`、`reasoning` 含 `encrypted_content`）；`large_body_parses_once`（1 MiB 消息内容以 `RawValue` 保留，`serde_json::to_string` 往返字节相等）。
- [x] **Step 2: 确认失败。** - [ ] **Step 3: 实现。**
- [x] **Step 4: CP**（过滤 `protocol::openai`）。 - [ ] **Step 5: Commit**：`feat(protocol): add openai-family wire types`。

### Task 4: `litellm-protocol`：messages、count_tokens 与外围协议子集（§7.1，D19）

**Files:**
- Create: `crates/protocol/src/{messages.rs, generate_content.rs, interactions.rs, a2a.rs}`（messages 移植 `llms-types/src/formats/messages/`）
- Test: `tests/test_suite/suite/protocol/anthropic.rs`、`peripheral.rs`

**Interfaces:**
- Consumes: Task 3 的共享来源类型 `protocol::ContentSource`（E-T3-1 ③：`Image`/`Document` 块复用它，不重定义，P-20）
- Produces: `messages::{Request, Message, ContentBlock { Text, Image(ContentSource), Document(ContentSource), ToolUse, ToolResult, Thinking { thinking, signature }, RedactedThinking, ServerToolUse, SearchResult, … }, CacheControl, ThinkingConfig, Tool, Response, StreamEvent { MessageStart, ContentBlockStart, ContentBlockDelta, ContentBlockStop, MessageDelta, MessageStop, Ping, Error }, Usage, CountTokensRequest, CountTokensResponse}`；`generate_content::{Request, Content, Part, GenerationConfig, Response, UsageMetadata}`、`interactions::{Request, Response}`、`a2a::{Message, Part, Task}`（子集，未知字段进 `extra`）；同样提供 `KNOWN_FIELDS`

- [x] **Step 1: 写失败测试**：`protocol::anthropic::stream_events_parse_all_kinds`（每种事件一个本项目编写的值，序列化名正确：`message_start`、`content_block_delta` 的 `text_delta`/`thinking_delta`/`input_json_delta`/`signature_delta`）；`thinking_signature_roundtrips`；`cache_control_ttl_1h`；`peripheral::generate_content_request_subset_keeps_extra`、`a2a_parts_text_data_file`。
- [x] **Step 2–4**：确认失败 → 实现 → CP（过滤 `protocol::anthropic protocol::peripheral`）。 - [ ] **Step 5: Commit**：`feat(protocol): add messages and peripheral protocol subsets`。

### Task 5: `ports::provider`、`infra-providers-core`、流式响应体与 `FaultProxy`（§7.2，ADR-001，D2，P-2、P-3、P-4）

**前置**：Task 3、4 已合入（轨 B）；Task 7（`UpstreamErrorClass`、`Timeouts`）、Task 9（`DeploymentRow`、`DeploymentParams`、`Endpoint`）已完成。

**Files:**
- Create: `crates/ports/src/provider.rs`；`crates/infra-providers-core/src/{error.rs, transport.rs, stream.rs, params.rs, retry_after.rs}`；`crates/infra-http/src/stream.rs`；`tests/test_suite/src/faults.rs`（`FaultProxy`，自 Task 30 移入）
- Modify: `crates/infra-http/src/client.rs`（`OutboundResponse::into_stream`）、`crates/ports/{Cargo.toml (litellm-protocol, tokio-util), src/lib.rs}`、`crates/infra-providers-core/{Cargo.toml, src/lib.rs}`、`tests/test_suite/src/{http_fixture.rs (分块端点), lib.rs}`、`suite/infra_http/mod.rs`
- Test: `tests/test_suite/suite/infra_providers/core.rs`、`suite/infra_http/stream.rs`、`suite/harness/faults.rs`

**Interfaces:**
- Produces（ports；方法返回 `BoxFuture`，对象安全，D42）：
  - `Protocol { Chat, Messages, Responses, TextCompletion, GenerateContent, Interactions, A2a, Embeddings }`、`ProtocolSet`、`ProviderId(String)`
  - `DeploymentView<'a> { row: &'a DeploymentRow /*Task 9：upstream_model、protocol、endpoint、params、region、tags*/, captured_model: Option<&'a str>, base_url: &'a Url /*Endpoint::Url 或 K8s 选中的 Service URL*/, provider_params: &'a BTreeMap<String, String> }`（只借用，不复制快照）
  - `ResolvedCredentials { Header { name: HeaderName, value: SecretValue }, Query { name: String, value: SecretValue }, AwsSigV4(Arc<dyn AwsCredentials>), GcpToken(SecretValue), AzureAd(SecretValue), None }`（解密后的凭证经 P1 `app::secrets::plaintext_cache` 取得；`Debug` 打码）
  - `FrozenRequest { protocol: Protocol, body: FrozenBody /*E-T3-1 ⑦、P-20：类型化协议请求（`Chat(chat::Request)`、`Messages(messages::Request)`、`Completions(…)`、`Embeddings(…)`、`Responses(…)`），大字段为 `Box<RawValue>`，已移除 litellm 对象、已写入收紧的 output cap；不建 `serde_json::Value` 树*/, raw: Bytes /*客户端原始请求字节，重试与录制比对复用*/, input_tokens: Option<u64> /*count_tokens 或 tokenizer 结果*/, n: u32, has_images: bool, image_count: u32, tool_schema_bytes: u64, streaming: bool }`（`CostBoundProvider::bound` 的唯一输入，桥接/fallback 后重建）
  - `ListedModel { id: String, created: Option<i64>, owned_by: Option<String> }`
  - `Provider: Send + Sync { fn id(&self) -> ProviderId; fn capabilities(&self, d: &DeploymentView) -> Capabilities { native: ProtocolSet, params: ParamMatrix, usage_source: BTreeMap<Protocol, UsageSource>, max_batch: Option<u32>, tokenizer: Option<&'static str> /*D33、P-6*/, count_tokens_native: bool, … } }`
  - `ChatProvider::chat(&self, call: Call<'_, chat::Request>) -> BoxFuture<'_, Result<Outcome<chat::Response, chat::Chunk>, UpstreamError>>`；`MessagesProvider`、`ResponsesProvider`、`CompletionProvider`、`EmbeddingsProvider`（`embed` 无流）同形；`CountTokensProvider::count_tokens`；`ModelListingProvider::list_models(&self, d: &DeploymentView, c: &ResolvedCredentials) -> BoxFuture<…, Result<Vec<ListedModel>, UpstreamError>>`；`CostBoundProvider::bound(&self, d: &DeploymentView, req: &FrozenRequest, price: &PriceVersion) -> Result<UpperBound, Unboundable>`
  - `Outcome<R, C> { Complete(R, Usage), Stream(BoxStream<'static, Result<StreamItem<C>, UpstreamError>>) }`、`StreamItem<C> { Event(C), Usage(Usage) }`
  - `Call<'a, Req> { request: Req, deployment: &'a DeploymentView, credentials: &'a ResolvedCredentials, timeouts: domain::router::Timeouts /*Task 7 定义，P-3*/, request_budget: Instant, cancel: CancellationToken, span: &'a tracing::Span, attempt_index: u16 }`
  - `UpstreamError { class: domain::router::UpstreamErrorClass /*Task 7 定义，P-3*/, status: Option<u16>, provider_code: Option<String>, retry_after: Option<Duration>, sent: bool /*请求是否已写出，NotInvoked 判定*/ }`
  - `ProviderPorts { chat: Option<Arc<dyn ChatProvider>>, messages, responses, completions, embeddings, count_tokens, models, bound: Arc<dyn CostBoundProvider> }`、`ProviderRegistry::get(&ProviderId) -> Option<&ProviderPorts>`
- Produces（core）：`classify(status: u16, body: &[u8], rules: &[ErrorRule]) -> UpstreamErrorClass`（默认：401/403 Auth、402 PaymentRequired、404 NotFound、408 Timeout、413/400 BadRequest、429 RateLimited、500/502 Server、503/529 Overloaded、504 Timeout）；`retry_after(headers: &HeaderMap, names: &[&str], now: Timestamp) -> Option<Duration>`（秒数或 HTTP-date，负值为 0）；`Transport::send(&self, req, timeouts) -> Result<OutboundResponse, UpstreamError>`（connect 超时 → `Connection`、`sent = false`）；`sse_frames`/`ndjson_frames`/`aws_event_frames(stream) -> impl Stream<Item = Result<Frame, UpstreamError>>`（复用 util framer）；`idle_timeout(stream, idle)`；`ParamMatrix::{check(&self, params: &[&str], policy: UnsupportedPolicy) -> Result<Vec<String> /*dropped*/, UnsupportedParam>}`（`n` 永不可 drop，§7.2）
- infra-http：`OutboundResponse::into_stream(self) -> impl Stream<Item = Result<Bytes, HttpError>> + Send`
- test-suite：`litellm_test_suite::faults::{FaultProxy::start(target: SocketAddr, fault: Fault) -> Result<FaultProxy, SupportError>, Fault { CutAfterFrames(u32), DelayFirstByte(Duration), ResetOnConnect, CaptureThenReset, Passthrough }, FaultProxy::{addr(&self) -> SocketAddr, captured_requests(&self) -> Vec<Bytes>}}`（只做连接层故障，D2；`CaptureThenReset` 记录收到的请求字节后复位，供 Task 21 检查出站体）

- [x] **Step 1: 写失败测试**：`harness::faults::fault_proxy_cuts_after_frames`（经 http_fixture 分块端点，第 2 块后断开 → 客户端读到 2 块后 EOF/复位）、`capture_then_reset_records_body`；`infra_providers::core::classify_default_table`（逐状态码断言上表）；`classify_rules_take_precedence`（`status=400, body 含 "context_length"` + 规则 → `ContextWindow`）；`retry_after_seconds_and_http_date`；`param_matrix_never_drops_n`（`drop` 策略下含 `n` → `UnsupportedParam { name: "n" }`）；`connect_refused_is_connection_not_sent`（向已关闭的回环端口发送 → `class = Connection, sent = false`）；`infra_http::stream::chunks_arrive_incrementally`（P1 `http_fixture` 新增分块端点，第一块在第二块前被读到）；`idle_timeout_fires`。
- [x] **Step 2–4**：确认失败 → 实现 → CP（过滤 `infra_providers::core infra_http::stream harness::faults`）。 - [ ] **Step 5: Commit**：`feat(ports): add provider ports, the provider core toolkit and the fault proxy`。

### Task 6: domain 候选选择流水线、策略、连续性域与亲和键（§8.3，ADR-017/024，A.3.6）

**Files:**
- Create: `crates/domain/src/router/{select.rs, strategy.rs, continuity.rs, affinity.rs}`；Modify: `crates/domain/src/router/mod.rs`
- **转目录（P-9）**：`tests/test_suite/suite/domain/router.rs` → `suite/domain/router/mod.rs`（原内容原样移入，`git mv`）；Test: `suite/domain/router/{select.rs, strategy.rs, continuity.rs}`

**Interfaces:**
- Produces:
  - `CandidateFacts { deployment: DeploymentId, credential: Option<CredentialId>, provider_family: String, authorized: bool, enabled: bool, health: Admission /*P0 health::admission 结果*/, capacity_ok: bool, protocols_reachable: bool, tags: Vec<String>, region: Option<String>, context_window: Option<u64>, weight: u32, in_flight: u64, ewma_latency_ms: Option<u64>, remaining_rpm: Option<u64>, remaining_tpm: Option<u64>, unit_cost: Option<Decimal> }`
  - `SelectionInput { candidates: Vec<CandidateFacts>, continuity: Option<ContinuityDomain>, region: Option<String>, estimated_tokens: u64, affinity_target: Option<DeploymentId>, strategy: Strategy }`
  - `select(input: &SelectionInput, draw: u64) -> Selection { Chosen { deployment, affinity_hit: bool, filtered: Vec<(DeploymentId, FilterReason)> }, Empty { reasons, earliest_recovery_ms: Option<u64>, all_rate_limited: bool } }`；顺序固定：① authorized → ② continuity → ③ enabled/health/capacity → ④ protocol/region/context_window（tags 由 `router::tag_routing` 在选择之前过滤，是唯一的 tags 过滤；实现期回写，提交 `7f541a0a28`，用户裁定 SSOT：`SelectionInput` 无 `request_tags`，`FilterReason` 无 `TagMismatch`）→ ⑤ affinity → ⑥ strategy；`draw` 由 app 经 `RandomDraw`（D43，Task 16）产生（domain 无 RNG）
  - `Strategy { WeightedRandom, LeastBusy, LowestLatency, UsageBased, UsageBasedV2, LowestCost }`（`usage-based-routing` 与 `-v2` 的差异按 `REF/litellm/router_strategy/lowest_tpm_rpm{,_v2}.py`：v1 用剩余 tpm，v2 同时约束 rpm 与 tpm 并跳过超限者）
  - `ContinuityDomain { Credential(CredentialId), ProviderFamily(String) }`（**唯一定义**，Task 16 的路由约束与 Task 17 的来源编码都用它，P-3）、`ContinuityPolicy { Strip, Fail }`、`continuity_outcome(domain: &ContinuityDomain, candidates, now_ms, ttft_remaining_ms) -> ContinuityOutcome { Proceed, WaitUntil(u64), Strip, PinnedUnavailable }`
  - `AffinityKey { Key(ApiKeyId), Session(String), PromptPrefix([u8; 32]) }`、`affinity_key(mode: AffinityMode, key: Option<ApiKeyId> /*P-21：keyless principal（P6 T9′）→ `Key` 模式不产生亲和键，退化为无亲和*/, session: Option<&str>, prefix_messages: &[&[u8]], n: usize) -> Option<AffinityKey>`（`prompt_prefix` = 前 N 条消息规范 JSON 的 sha256）

- [x] **Step 1: 写失败测试**（表驱动，值取自 §8.3 与 A.3.6）：`select::order_is_fixed`（一个未授权但亲和命中的候选从不被选中；一个冷却中的亲和目标被忽略且 `affinity_hit = false`）；`continuity_filters_before_health`；`tag_filter_after_authorization`（A.3.13.1 安全约束）；`context_window_filter_drops_small_windows`；`protocol_unreachable_dropped`；`empty_reports_earliest_recovery_and_rate_limited_flag`；`strategy::weighted_random_respects_weights`（权重 3:1，`draw` 取 0..4 的四个值 → 3 次 A、1 次 B）；`least_busy_picks_min_in_flight`；`lowest_latency_uses_ewma`；`usage_based_v2_skips_exhausted`；`lowest_cost_ties_by_weight`；`continuity::wait_then_strip_or_fail`（域内全部冷却、最早恢复在 ttft 预算内 → `WaitUntil`；超出 → `Strip`/`PinnedUnavailable` 按策略）；`affinity::prompt_prefix_hash_is_stable`。
- [x] **Step 2–4**：确认失败 → 实现 → CP（过滤 `domain::router`）。 - [ ] **Step 5: Commit**：`feat(domain): add candidate selection, strategies, continuity and affinity rules`。

### Task 7: domain 重试、fallback、截止时间、全组不可用、提交点状态机与通配解析（§8.3、§8.4.2.2、§6.3 ④⑤）

**前置**：Task 6（同轨，共用 `domain/src/router/mod.rs`、`suite/domain/router/`）。

**Files:**
- Create: `crates/domain/src/router/{retry.rs, commit.rs, unavailable.rs, error_class.rs, timeouts.rs, fallback.rs}、router/continuation.rs（22b）`；Modify: `crates/domain/src/router/mod.rs`、`crates/domain/src/admission/models.rs`、调用点 `crates/app/src/auth/mod.rs`（`resolve_model_group` 唯一生产调用者；`app::admission` 不调用它）
- Test: `tests/test_suite/suite/domain/router/{retry.rs, commit.rs}`、`suite/domain/models.rs`；迁移 `suite/domain/admission.rs`（10 处调用）、`suite/app/tenancy.rs`（`resolve_model_group` 调用）

**Interfaces:**
- Produces（SSOT 类型，P-3、D44）：
  - `domain::router::UpstreamErrorClass { RateLimited, Auth, PaymentRequired, NotFound, Timeout, ContextWindow, ContentPolicy, BadRequest, Server, Overloaded, Connection }`（`name()`/`FromStr`，serde 名 snake_case；ports `UpstreamError.class` 引用它）
  - `domain::router::Timeouts { connect: Duration, ttft: Duration, idle: Duration, total_non_stream: Duration }`（Task 8 `ControlContext`、Task 9 `TimeoutPolicy`、ports `Call.timeouts` 引用它）
  - `domain::router::FallbackPolicy { generic: Vec<ModelGroupId>, context_window: Vec<ModelGroupId>, content_policy: Vec<ModelGroupId> }`（Task 9 `RoutingPolicy.fallbacks` 引用它）
  - `domain::admission::models::WildcardPolicy { allow: Vec<String>, deny: Vec<String>, unknown_model_policy: UnknownModelPolicy { CatalogOnly, AllowUnpriced }, discover: Discover { Catalog, ProviderApi, Both } }`（Task 9 的 `model_groups.wildcard` jsonb 只经它读写）
- Produces:
  - `RetryPolicy { per_class: BTreeMap<UpstreamErrorClass, u32>, base_ms: u64, max_ms: u64 }`、`next_delay(policy, class, attempt: u32, retry_after: Option<Duration>, jitter_permille: u16) -> Option<Duration>`（指数 `base × 2^attempt` 封顶 `max`，乘 `(1000 ± jitter)/1000`，`retry_after` 优先且不小于它）
  - `RequestBudget { deadline_ms: u64 }`、`request_budget(ttft_ms, max_retries) -> u64`（`ttft × (1 + max_retries)`）；`budget_allows(now_ms, budget, next_delay) -> bool`
  - `FallbackKind { ContextWindow, ContentPolicy, Generic }`、`fallback_chain(class: UpstreamErrorClass, policy: &FallbackPolicy) -> Vec<(FallbackKind, ModelGroupId)>`（分类链优先于通用链）
  - `all_unavailable(earliest_recovery_ms: Option<u64>, all_rate_limited: bool, now_ms: u64) -> Unavailable { status: u16 /*429|503*/, retry_after_s: u64 }`
  - `commit::{EventKind { Meta, Content, Usage, Error, Terminal }, CommitBuffer::{push(&mut self, kind) -> CommitAction { Buffer, FlushAndEmit, Emit, Drop }, committed(&self) -> bool}}`（提交点 = 首个 `Content`）
  - `admission::models::{ResolvedModel { group: ModelGroupId, captured: Option<String> }, WildcardCandidate { id, owner_org, pattern, granted, policy: WildcardPolicy /*不重复 allow/deny*/ }, resolve_model_group(requested, team_aliases, caller_org, candidates, wildcards: &[WildcardCandidate]) -> Option<ResolvedModel>, validate_pattern(p: &str) -> Result<(), PatternError> /*只允许一个末尾 '*'*/, conflicting_patterns(a, b) -> bool /*最长前缀相同*/}`

- [x] **Step 1: 写失败测试**：`retry::backoff_exponential_with_cap_and_jitter`；`retry_after_wins_over_backoff`；`budget_stops_retries`；`fallback_classified_before_generic`；`all_unavailable_429_when_all_rate_limited_else_503`（Retry-After = 最早恢复秒数向上取整）；`commit::meta_buffered_until_content`、`error_before_commit_is_retryable`（`push(Error)` 未提交 → `Drop` 且 `committed() == false`）、`error_after_commit_emits`；`models::wildcard_order_private_before_global`（§8.4.2.2 解析顺序 ①–⑤）、`wildcard_longest_prefix_wins`、`wildcard_deny_excludes`、`pattern_validation_single_trailing_star`、`alias_to_deleted_group_does_not_fall_through`（P2 行为保留）。
  - `app::auth` 迁移：调用新签名，`wildcards` 暂传空切片（快照组装 `WildcardCandidate` 的接线在 Task 21，P-11/scan R11）；用例 `error_class_names_roundtrip`。
- [x] **Step 2–4**：确认失败 → 实现并迁移 `resolve_model_group` 调用点 → CP（过滤 `domain::router domain::models domain::admission app::auth app::tenancy`）。 - [ ] **Step 5: Commit**：`feat(domain): add retry, fallback, deadline, commit-point and wildcard rules`。

### Task 8: domain 请求级控制参数 `RequestControls`（§8.4.1，ADR-036，A.3.13，D9、D17）

**前置**：Task 7（`domain::router::Timeouts`，P-3）。

**Files:**
- Create: `crates/domain/src/controls/{mod.rs, rules.rs, legacy.rs}`；Modify: `crates/domain/src/lib.rs`、`suite/domain/mod.rs`
- Test: `tests/test_suite/suite/domain/controls.rs`

**Interfaces:**
- Produces:
  - `RequestControls`（`deny_unknown_fields`）字段即 A.3.13 新参数：`fallbacks, context_window_fallbacks, content_policy_fallbacks: Vec<String>（≤ 5）, disable_fallbacks, num_retries, timeout, stream_timeout, keepalive_seconds, priority, deployment_id, fastest_response, region, tags, session_id, cache { no_cache, no_store, ttl, max_age }, metadata（≤ 16 KiB）, spend_metadata（≤ 4 KiB）, trace { name, user_id, version, release, metadata, mask_input, mask_output }, end_user, drop_params, drop: Vec<String>, upstream_headers, response { merge_reasoning, signature_in_tool_call_id, validate_json_schema }, mock { response, tool_calls, timeout }, fault_injection { kind, attempts }, credentials { api_key: SecretValue, api_base }, logging { redact }, search_tool`（13.5 的字段不在本类型，P8/P9 加）
  - `ControlRule { Open, Narrow, Capability(Capability), GroupOpt(GroupFlag), Rejected }`、`rule_of(field: ControlField) -> ControlRule`（静态表）
  - `parse_controls(headers: &[(String, String)], body: Option<&serde_json::Value>) -> Result<RequestControls, ControlError>`（头 `x-litellm-<name>` 只接受标量与逗号列表；头体同参不同值 → `ControlError::Conflict { name }`）
  - `check_controls(c: &RequestControls, ctx: &ControlContext { capabilities: BTreeSet<Capability>, group_flags: BTreeSet<GroupFlag>, group_max_retries: u32, group_timeouts: domain::router::Timeouts, key_max_priority: Option<String>, key_regions: Option<BTreeSet<String>>, platform_allow_fault_injection: bool }) -> Result<Vec<UsedControl>, ControlError>`；`ControlError { Unknown { name }, Conflict { name }, Widening { name }, NotPermitted { name, rule }, Rejected { name }, TooLarge { name, max } }`
  - `legacy::replacement_of(root_field: &str) -> Option<&'static str>`（A.3.13 迁移表全部旧名 → 新参数名或 `"rejected"`；13.9 内部字段全部 `"rejected"`）

- [x] **Step 1: 写失败测试**（逐行取 A.3.13）：`controls::legacy_root_fields_name_their_replacement`（`num_retries` → `litellm.num_retries`、`api_base` → `litellm.credentials.api_base`、`langfuse_public_key` → rejected、`_router_weights` → rejected，全表断言条数 = A.3.13 行中旧参数名总数）；`header_body_conflict_is_400`；`unknown_litellm_field_is_400`；`narrow_rejects_widening`（`num_retries` 大于 group 上限 → `Widening`，不截断）；`capability_without_grant_is_rejected`（`deployment_id`、`mock`、`credentials`、`logging.redact=false`）；`group_opt_requires_flag`（`fallbacks` 需 `request_fallbacks`）；`fault_injection_needs_platform_switch`；`priority_narrow_against_key_max`（D9）；`metadata_size_limits`（16 KiB、4 KiB 边界 ±1 字节）；`reserved_metadata_keys_rejected`（`attempted_fallbacks`、`user_api_key_*`）；`cloud_credential_fields_rejected`。
- [x] **Step 2–4**：确认失败 → 实现 → CP（过滤 `domain::controls`）。 - [ ] **Step 5: Commit**：`feat(domain): parse and check request-level controls`。

### Task 9: `schema.sql` 路由与缓存列、发现表、spec 表与 spend_events 扩展（§6.3、§7.4.3、§8.4.2、§8.5、§9，D26、D27）

**前置**：Task 6、7、8（`Strategy`、`ContinuityPolicy`、`AffinityMode`、`RetryPolicy`、`FallbackPolicy`、`Timeouts`、`WildcardPolicy`、`GroupFlag`）。**执行顺序在 Task 5 之前**（P-4）。

**Files:**
- Create: `crates/domain/src/router/policy.rs`（`RoutingPolicy`、`Endpoint`、`K8sEndpoint`、`DeploymentParams`）、`crates/domain/src/cache.rs`（只含 `CachePolicy`）、`crates/ports/src/models.rs`（`DiscoveryRepo`，P-7）、`crates/infra-postgres/src/models.rs`
- Modify: `scripts/schema.sql`、`crates/domain/src/{lib.rs, router/mod.rs}`、`crates/ports/src/{config.rs, lib.rs}`（`ModelGroupRow`、`DeploymentRow` 扩展）、`crates/infra-postgres/src/{snapshot.rs, lib.rs}`、`tests/test_suite/src/tenant.rs`（`ModelFixture`）
- Test: `tests/test_suite/suite/infra_postgres/{snapshot_p3.rs, models.rs}`

**DDL（加法；`chore(db)` 先提交）：**

```text
（直接改各 CREATE TABLE 并新增表，删除重建；"+"表示新增列）
model_groups   + kind text NOT NULL DEFAULT 'exact' CHECK (kind IN ('exact','wildcard')),
                 routing_policy jsonb NOT NULL DEFAULT '{}', cache_policy jsonb NOT NULL DEFAULT '{}',
                 wildcard jsonb, CHECK ((kind = 'wildcard') = (wildcard IS NOT NULL))
deployments    + upstream_model text NOT NULL, protocol text, weight integer NOT NULL DEFAULT 1 CHECK (weight >= 0),
                 region text, tags text[] NOT NULL DEFAULT '{}', params jsonb NOT NULL DEFAULT '{}'
CREATE TABLE discovered_models (deployment_id uuid NOT NULL REFERENCES deployments (id), model_id text NOT NULL,
  first_seen_at timestamptz NOT NULL DEFAULT now(), last_seen_at timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (deployment_id, model_id));
CREATE TABLE catalog_provider_specs (catalog_version_id uuid NOT NULL REFERENCES catalog_versions (id),
  spec_id text NOT NULL, spec_hash text NOT NULL CHECK (spec_hash ~ '^[0-9a-f]{64}$'), content text NOT NULL,
  PRIMARY KEY (catalog_version_id, spec_id));
CREATE TABLE price_backfill_state (id smallint PRIMARY KEY CHECK (id = 1), overrides_revision bigint NOT NULL DEFAULT 0,
  updated_at timestamptz NOT NULL DEFAULT now());  INSERT … VALUES (1, 0, now());
spend_events   + kind text NOT NULL DEFAULT 'usage' CHECK (kind IN ('usage','spend_adjustment')), adjusts_event_id uuid,
                 requested_group_id uuid, served_group_id uuid, cache_hit boolean NOT NULL DEFAULT false,
                 mock boolean NOT NULL DEFAULT false, routing_decision jsonb,
                 CHECK ((kind = 'spend_adjustment') = (adjusts_event_id IS NOT NULL))
CREATE TABLE price_backfill_applied (adjusts_event_id uuid NOT NULL, overrides_revision bigint NOT NULL,
  adjustment_event_id uuid NOT NULL, applied_at timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (adjusts_event_id, overrides_revision));
```

（`spend_events` 是分区表，唯一索引必须含分区键，无法表达"每个原事件每个覆盖版本一次"；因此幂等键放在不分区的 `price_backfill_applied`，与调整事件同事务 `INSERT … ON CONFLICT DO NOTHING`，冲突即跳过该项，D37。）

**Interfaces:**
- Produces: `domain::router::policy::{RoutingPolicy { strategy: Strategy, retry: RetryPolicy, fallbacks: FallbackPolicy /*Task 7*/, cooldown: CooldownPolicy, affinity: Option<AffinityPolicy { mode: AffinityMode, ttl_s (默认 300), prefix_messages }>, timeouts: TimeoutPolicy { timeouts: Timeouts /*Task 7*/, max_retries: u32 }, continuity_unavailable: ContinuityPolicy, allow_lossy_fallback: bool, flags: BTreeSet<GroupFlag>, fastest_response: Option<Hedge { max_parallel, hedge_delay_ms }>, probe_interval_s: Option<u32> }, Endpoint { Url { base_url: Url }, K8sService(K8sEndpoint) }, K8sEndpoint { scheme: Http|Https, service_host, port, path_prefix, selection: RoundRobin|SessionAffinity, refresh_secs (默认 5), idle_evict_secs (默认 300), dns_timeout_ms (默认 2000), allowed_cidrs: Vec<IpNet> }（§8.14.1；Task 20 消费同一类型，P-11）, DeploymentParams { unsupported_params: UnsupportedPolicy, params_remove, extra_endpoints, forward_headers, clientside_credentials: Option<ClientCredentials { mode, allowed_origins }>, prompt_template, client_api_versions, forward_end_user_as_user, embeddings_max_batch: Option<u32> /*D45，只能收窄*/, provider: BTreeMap<String, String> /*region/project/location*/ }}`、`domain::cache::CachePolicy { enabled, ttl_s }`；通配策略用 Task 7 的 `domain::admission::models::WildcardPolicy`（不在本任务重复定义）；`ModelGroupRow` 加 `kind, routing: RoutingPolicy, cache: CachePolicy, wildcard: Option<WildcardPolicy>`；`DeploymentRow` 加 `upstream_model, protocol, weight, region, tags, params: DeploymentParams, endpoint: Endpoint`（替换原 `serde_json::Value`）；`ports::models::DiscoveryRepo::{discovered(&self, deployments: &[DeploymentId]) -> impl Future<Output = Result<Vec<DiscoveredModel { deployment, model_id, last_seen_at }>, DiscoveryError>> + Send, record(&self, lease: &LeaderLease, deployment: DeploymentId, models: &[String]) -> …}`（`record` 由 Task 32 的发现任务调用，`discovered` 由 Task 25 的 `/v1/models` 调用，P-7）；`tenant::ModelFixture::{group(&pool, org, name, kind, policy) , deployment(&pool, group, provider, endpoint, upstream_model, params)}`
- [x] **Step 1: 写失败测试**：`infra_postgres::models::record_then_discovered_roundtrip`（两次 `record` 更新 `last_seen_at`、`first_seen_at` 不变；围栏 epoch 不符被拒）；`infra_postgres::snapshot_p3::group_and_deployment_policies_roundtrip`（写入含全部字段的行 → 快照行逐字段相等）；`invalid_policy_json_isolates_entry`（坏 jsonb → 该组被隔离并 ERROR，其他组正常，沿用 P1 条目失败隔离）；`wildcard_check_constraint`（`kind='wildcard'` 无 `wildcard` → 插入失败 SQLSTATE `23514`）；`adjustment_requires_adjusted_event`。
- [x] **Step 2: 改 `schema.sql` → `xtask db-reset dev` → 提交 `chore(db): add p3 routing, cache, discovery and spec tables`。**
- [x] **Step 3: 确认失败 → 实现 → `xtask sqlx-prepare`。** - [ ] **Step 4: CP**（过滤 `infra_postgres::snapshot_p3 infra_postgres::snapshot infra_postgres::models`）。
- [x] **Step 5: Commit**：`feat(config): load p3 routing and deployment settings into the snapshot`。

### Task 10: 样板 provider 费用上界与未知用量核对能力矩阵（§17、§8.2、§7.2，D30）——文档任务，轨 B

**Files:** Modify: `docs/superpowers/specs/2026-10-31-rust-rewrite-design.md`（§7.3.8 末尾新增小节"样板 provider 费用上界与未知用量核对能力矩阵（实现期回写，P3）"）

**内容（每个 provider × P3 协议 × 模态一行）**：输入上界来源（`count_tokens` 原生 / tokenizer 名 / 已验证上下文容量）、输出上限参数名与上游是否强制（`output_cap_enforced`）、reasoning 是否计入输出上限、图片输入（每图 token 规则或 `unbounded`）、文件/PDF、工具 schema 开销、server tool 计费单元与可界定性、流式 usage 来源（`upstream`/`stream_options`/`estimated`）、提交点前 `proven_zero` 状态码集合与证据、未知用量的核对手段（provider 用量导出/逐请求查询/无）；每格附官方文档 URL 与核对日期（2026-11-xx）。无法界定的格写 `Unboundable` 与原因。

- [x] **Step 1**：逐 provider 阅读官方 API 文档（不读参考仓库 enterprise），填表 15 × 协议行。
- [x] **Step 2**：自检：每个 `output_cap_enforced = true` 格有原文引用；anthropic/bedrock/vertex 的 count_tokens 免费性有引用。
- [x] **Step 3**：`cargo run --quiet --profile release-fast -p xtask -- zero-python` 退出码 0。
- [x] **Step 4: Commit**：`docs(spec): record the cost-bound capability matrix of the sample providers`。

### Task 11: 声明式 provider spec 引擎（§7.4.1–§7.4.5、§7.4.7，ADR-037，D13）

**前置**：Task 5（`CostBoundProvider`、`FrozenRequest`）、Task 9（`DeploymentParams`）、Task 10 合入（`[cost_bound]` 取值来源）。

**Files:**
- Create: `crates/infra-providers-compat/src/{spec.rs, validate.rs, bound.rs, params.rs, quirks/mod.rs}`（`quirks/mod.rs` 只含 `CompatQuirks` trait 与注册表类型，具体钩子在 Task 11b）
- Modify: `crates/infra-providers-compat/{Cargo.toml (phf、globset、sha2、toml), src/lib.rs}`
- Test: `tests/test_suite/suite/infra_providers/spec.rs`

**Interfaces:**
- Produces: `spec::{ProviderSpec /*§7.4.2 全字段，deny_unknown_fields*/, ValidatedSpec { spec, hash: [u8; 32] }, SpecError { … 每条规则一个变体 }}`；`validate(spec: ProviderSpec, known: &KnownIds, tokenizers: &[&str], quirks: &QuirkRegistry) -> Result<ValidatedSpec, Vec<SpecError>>`（§7.4.3 规则 1–10）；`spec_hash(canonical_toml: &str) -> [u8; 32]`；`bound::SpecCostBound`（实现 `CostBoundProvider`，§7.4.5 计算）；`params::apply(spec: &ValidatedSpec, model: &str, req: &mut serde_json::Map, d: &DeploymentParams) -> Result<ParamReport { renamed, clamped, fixed, dropped }, UnsupportedParam>`；`QuirkRegistry`（`phf::Map<&'static str, &'static dyn CompatQuirks>`）与 `CompatQuirks` trait（§7.4.4 签名）
- [x] **Step 1: 写失败测试**（spec 均为测试内编写的 TOML 片段；内置 spec 的校验在 Task 11b）：`validate_rules_each_reject`（为规则 1–10 各写一个违反的 TOML 片段，断言对应 `SpecError` 变体，如 `http` base_url 非本地类、`static_headers` 含 `authorization`、`n` 被 rename、`proven_zero` 含 408、`compat_config` 带 `quirks`）；`model_rules_last_match_wins_with_overlap_report`；`params_apply_rename_clamp_fixed`；`deployment_may_only_narrow`（`params_remove` 生效，尝试放宽被拒）；`spec_cost_bound_injects_default_output_cap`（客户端无 `max_tokens` → 上界用目录 `max_output_tokens × n`）；`image_unbounded_rejects`；`unregistered_quirk_id_rejected`（规则 9：空注册表下 `quirks = "x"` → 拒绝）。
- [x] **Step 2–4**：确认失败 → 实现 → CP（过滤 `infra_providers::spec`）。
- [x] **Step 5: Commit**：`feat(providers): add the declarative provider spec engine`。

### Task 11b: compat 适配器、6 个 quirks 钩子请求方向、内置 spec 与目录固定（§7.3.8 #8、#10–14，§7.4.3、§7.4.4，D13、D14、D28，P-1、P-6）

**前置**：Task 11。Part A 中唯一可调用上游的 provider；Task 21、22、24–26、29、31 与 Task 44 的 deployment 都用它（compat spec 指向已关闭端口、`FaultProxy` 或基准上游）。

**Files:**
- Create: `crates/infra-providers-compat/src/{adapter.rs, quirks/{mistral.rs, deepseek.rs, xai.rs, groq.rs, fireworks_ai.rs, together_ai.rs}}`、`crates/infra-providers-compat/specs/{mistral,deepseek,xai,groq,fireworks_ai,together_ai}.toml`（`family = "compat_quirks"`，`[cost_bound]` 取 Task 10 矩阵；fireworks/together 声明 `text_completion`，xai 声明 `responses`，deepseek 声明 Anthropic 形 `messages`，D14）
- Modify: `crates/infra-providers-compat/src/{lib.rs, quirks/mod.rs}`、`crates/ports/src/catalog.rs`（`CatalogStore` 激活方法增加参数 `specs: &[StoredSpec { spec_id, spec_hash, content }]`，`specs_of(version) -> Vec<StoredSpec>`）、`crates/infra-postgres/src/catalog.rs`（同事务写 `catalog_provider_specs`；不依赖 compat，P-6）、`crates/app/src/catalog/{mod.rs, refresh.rs}`（透传 specs）、`crates/server/src/startup.rs`（从 `BUILTIN_SPECS` 构造 `StoredSpec` 传入）
- Test: `tests/test_suite/suite/infra_providers/compat.rs`、`suite/infra_postgres/catalog.rs`（追加）

**Interfaces:**
- Produces: `BUILTIN_SPECS: &[(&str, &str)]`（`include_str!`）、`builtin_registry() -> QuirkRegistry`（6 个钩子）、`CompatAdapter::new(http: HttpClients, specs: Arc<SpecSet>, quirks: QuirkRegistry)` 实现 `ChatProvider`、`CompletionProvider`、`ResponsesProvider`、`MessagesProvider`、`EmbeddingsProvider`、`ModelListingProvider`、`CostBoundProvider`（按 spec `[protocols]` 声明）；`Capabilities.tokenizer` 取自 spec `cost_bound.input`（D33）；请求方向 = spec 参数矩阵 + 钩子 `rewrite_request`/`resolve_url`；响应方向的通用 OpenAI 形解析随本任务实现、各钩子的 `rewrite_response`/`rewrite_chunk`/`usage_extras` 在 Task 39 以录制验证
- [x] **Step 1: 写失败测试**：`compat::builtin_specs_validate`（6 份全部通过、`spec_hash` 稳定，原 Task 11 用例）；`compat::<p>_quirk_<point>`（每个钩子每个请求改写点一个，客户端请求为本项目编写：mistral reasoning 提示注入、tool schema 清理、空内容；deepseek reasoning_content 回填、vision 裁剪；xai finish_reason 规则所需请求字段；groq `response_format` → tool、fake stream 标志；fireworks `#` 模型 id、tools 转换；together reasoning 开关、结构化输出）；`spec_matrix_parameterized`（同一请求方向用例集按 6 份 spec 参数化，§7.3.8）；`connection_refused_through_adapter`（deployment base_url 指向已关闭回环端口 → `UpstreamError { class: Connection, sent: false }`）；`outbound_body_via_fault_proxy`（`CaptureThenReset` 捕获的出站体等于参数矩阵结果）；`infra_postgres::catalog::catalog_activation_pins_specs`（激活目录版本后 `catalog_provider_specs` 有 6 行、hash 等于 `spec_hash`；改 spec 后再激活 → 新版本新 hash，旧版本行不变）。
- [x] **Step 2–3**：确认失败 → 实现 → `xtask sqlx-prepare`。 - [ ] **Step 4: CP**（过滤 `infra_providers::compat infra_postgres::catalog`）。
- [x] **Step 5: Commit**：`feat(providers): add the compat adapter, six quirk hooks and pinned builtin specs`。

### Task 12: 桥接器 B1–B6 请求方向、目标选择 R1–R4 与有损拒绝 R5（§7.5，ADR-002/016，D18）

**Files:**
- Create: `crates/app/src/bridge/{mod.rs, select.rs, lossy.rs, b1.rs, b2.rs, b3.rs, b4.rs, b5.rs, b6.rs}`；Modify: `crates/app/src/lib.rs`（`pub mod bridge`，test-suite 直接经 app 访问，P-12）
- Test: `tests/test_suite/suite/app/bridge/{mod.rs, select.rs, b1_b6.rs}`

**Interfaces:**
- Produces: `bridge::{Bridge { B1, B2, B3, B4, B5, B6, B7a, B7b, B7c, B8a, B8b, B8c, B9a, B9b, B9c, B10a, B10b, B10c }, Fidelity { Exact, Mapped, Lossy, Unsupported }, LossyReport { fields: Vec<(String, Fidelity)> }, select_target(source: Protocol, native: ProtocolSet) -> Option<(Protocol, Option<Bridge>)> /*R1、R2、R4，单跳 R3*/, BridgeCx { target_model_caps: ModelCaps, same_provider_family: bool, unsupported: UnsupportedPolicy, catalog_max_output: Option<u64>, effort_table: &EffortTable }}`；每个桥接器 `request(src: &SrcReq, cx: &BridgeCx) -> Result<(DstReq, LossyReport), BridgeError { Unsupported { field } , NGreaterThanOne }>`；`EffortTable::{effort_to_budget(model, effort) -> u32, budget_to_effort(model, budget) -> Effort}`（档位表随目录能力）
- [x] **Step 1: 写失败测试**（每张有损字段表每行至少一个本项目编写的客户端请求）：`bridge::select::r4_preferences`（7 行偏好表逐行）；`r2_peripheral_never_target`；`single_hop_or_none`（源 generateContent、目标只有 responses-only 以外无直连 → `None`）；`b1_*`（多 system 合并、mid-conversation system 降级 Lossy、`max_tokens` 缺省注入目录值、`tool_choice: required → any`、`parallel_tool_calls:false → disable_parallel_tool_use`、`stop` 5 个截 4 Lossy、`user → metadata.user_id`、`response_format json_schema` 强制工具 Lossy、`logit_bias` Unsupported 在 reject 下 400 / drop 下写 dropped）；`n_gt_1_to_messages_is_400`（drop 策略下仍 400）；`b2_*`、`b3_*`（跨族 thinking signature 剥离 Lossy、同族保留）、`b4_*`、`b5_*`、`b6_*` 同法。
- [x] **Step 2–4**：确认失败 → 实现请求方向 → CP（过滤 `app::bridge`）。 - [ ] **Step 5: Commit**：`feat(bridge): add bridges b1-b6 request direction and target selection`。

### Task 13: 桥接器 B7–B10 请求方向（§7.5.3，D18、D19）

**Files:** Create: `crates/app/src/bridge/{b7.rs, b8.rs, b9.rs, b10.rs}`；Test: `tests/test_suite/suite/app/bridge/b7_b9.rs`
**Interfaces:** 同 Task 12 的桥接器形态；`b7::fan_out(prompts: &[String]) -> Vec<FanOutPart>`（字符串数组 → 每元素一个 part，D32 同一机制）。
- [x] **Step 1: 写失败测试**：`b7_string_array_fans_out_in_order`、`b7_token_array_unsupported`、`b7_n_gt_1_only_to_chat`；`b8_safety_settings_unsupported_never_silent`、`b8_topk_only_to_messages`、`b8_gs_uri_unsupported`；`b9_agent_unsupported`、`b9_background_unsupported`；`b10_data_part_lossy_json_text`、`b10_push_notification_unsupported`。
- [x] **Step 2–4**：确认失败 → 实现 → CP（过滤 `app::bridge::b7_b9`）。 - [ ] **Step 5: Commit**：`feat(bridge): add bridges b7-b10 request direction`。

### Task 14: `CacheStore` 端口、L1 内存缓存与 L2 Redis 缓存（§8.5，§12 cache-memory 行，A.3.4 local/redis，D23 路线图）——轨 B

**前置**：Task 1。**轨 B**；与轨 A 共享的 `crates/ports/src/lib.rs`、`crates/infra-redis/src/lib.rs` 为加法合并；Task 15、19 在本任务合入后才开始。

**Files:**
- Create: `crates/ports/src/cache.rs`、`crates/infra-redis/src/cache.rs`；Modify: `crates/infra-cache-memory/src/lib.rs`（Task 1 已建；移植 `REF/litellm-rust/crates/cache-memory/src/cache.rs`，去掉无用 trait 面）、`crates/ports/src/lib.rs`、`crates/infra-redis/src/{lib.rs, keys.rs}`
- Test: `tests/test_suite/suite/infra_cache/{mod.rs, memory.rs, redis.rs}`

**Interfaces:**
- Produces: `ports::cache::{CacheKey { team: TeamId, digest: [u8; 32] }, CacheEntry { payload: Bytes /*L2 中为密文，加密在 app::cache（D41）*/, stored_at_ms: u64, ttl_s: u32 }, CacheStore::{get(&self, k: &CacheKey) -> impl Future<Output = Result<Option<CacheEntry>, CacheError>> + Send, put(&self, k, e) -> …, delete(&self, k) -> …}}`；`MemoryCache::new(capacity_bytes: u64)`（moka，按条目字节加权）；`RedisCache::new(client: RedisClient, keys: KeySpace)`：键 `cache:{team:<id>}:<hex digest>`（hash tag 保证 Cluster 同 slot），`SET … PX ttl`
- [x] **Step 1: 写失败测试**：`infra_cache::memory::ttl_and_capacity_eviction`；`infra_cache::redis::payload_roundtrip_and_ttl`；`keys_carry_team_hash_tag`；`cluster_keys_share_slot`（同 team 两键 `CLUSTER KEYSLOT` 相等，`LITELLM_TEST_REDIS_CLUSTER_URLS` 缺失时 skipped）。
- [x] **Step 2–4**：确认失败 → 实现 → CP（过滤 `infra_cache`）。 - [ ] **Step 5: Commit**：`feat(cache): add the cache store port with memory and redis backends`。

### Task 15: `HealthStore`：共享熔断态、唯一探测权、批量计数、亲和映射与压力写入；建立 `app::router` 模块根（§8.3，P2 D39 写入方，P-8、P-11）

**前置**：Task 14 合入（共用 `ports/src/lib.rs`、`infra-redis/src/lib.rs`）、Task 6、9。

**Files:**
- Create: `crates/ports/src/health.rs`、`crates/infra-redis/src/{health.rs, lua/health_report.lua}`、`crates/app/src/router/{mod.rs, health.rs}`（`mod.rs` 只含模块声明，P-8）
- Modify: `crates/app/src/lib.rs`（`pub mod router`）、`crates/ports/src/lib.rs`、`crates/infra-redis/src/lib.rs`
- Test: `tests/test_suite/suite/infra_redis/health.rs`、`suite/app/router/{mod.rs, health.rs}`

**Interfaces:**
- Produces: `ports::health::{HealthKey { deployment: DeploymentId, captured: Option<String> /*通配熔断键，§8.4.2.3*/, org: Option<OrgId> /*租户归因作用域*/ }, HealthStore::{snapshot(&self, keys: &[HealthKey]) -> … Result<Vec<HealthState>, HealthError>, report(&self, batch: &[(HealthKey, MinuteStats)]) -> … /*每秒批量*/, try_probe(&self, k: &HealthKey, ttl: Duration) -> … Result<bool, HealthError> /*SET NX probe:{deployment}*/, affinity_get(&self, key: &AffinityKey, group: ModelGroupId) -> …, affinity_set(&self, key, group, d: DeploymentId, ttl) -> …}}`；Redis 键 `hs:{deployment:<id>}:state`（熔断态与到期）、`hs:{deployment:<id>}:fail`（**复用 P2 `infra_redis::limiter::keys::pressure_key(space, deployment)` 与其窗口计数器脚本写入**，不新写键或计数器，P-11）、`probe:{deployment:<id>}`、`aff:{group:<id>}:<key digest>`；`report` 的 Lua 只做原子封装，迁移判定调用 domain `should_cooldown`/`transition`（表驱动对照，§11 单一算法）；`app::router::health::HealthView::{state(&self, k) -> HealthState /*本地缓存 1 s*/, record(&self, k, outcome)}`
- [x] **Step 1: 写失败测试**：`infra_redis::health::lua_matches_domain_table`（P0 cooldown 测试表逐行经 `report` → Redis 态等于 domain `transition` 结果）；`only_one_probe_after_open_expires`（Review Focus 5：16 个并发 `try_probe` → 恰一个 `true`）；`tenant_attributed_failures_scope_to_org`（单组织失败占比 85% → 只写 `org` 作用域态）；`wildcard_key_isolated_by_captured_model`；`pressure_counter_written_and_read_by_p2_limiter`（写入后 `RateLimiter::upstream_pressure` 为真）；`app::router::health::local_cache_refreshes_each_second`（`Clock` 推进 999 ms 不回源、1000 ms 回源）；`counts_batched_per_second`（100 次 `record` → 1 次 `report` 调用，span 计数）。
- [x] **Step 2–4**：确认失败 → 实现 → CP（过滤 `infra_redis::health app::router::health`）。 - [ ] **Step 5: Commit**：`feat(router): share deployment health, probe rights and affinity in redis`。

### Task 16: `app::router::Router`（§8.3、§6.3 fallback 重新授权，ADR-017，D16、D21；100% 覆盖）

**前置**：Task 15（模块根）、Task 20 合入（`K8sDiscovery`）。

**Files:**
- Create: `crates/app/src/router/candidates.rs`；Modify: `crates/app/src/router/mod.rs`（Task 15 已建）、`crates/ports/src/clock.rs`（`RandomDraw`，D43）、`crates/app/src/lib.rs`（`OsRandom`）
- Test: `tests/test_suite/suite/app/router/{select.rs, fallback.rs, continuity.rs, affinity.rs}`

**Interfaces:**
- Consumes: Task 5（`Provider::capabilities` → 协议过滤）、6、7、9、12（`Bridge`、`select_target`）、15、20（`K8sDiscovery`）；P2 `Principal`、`SnapshotHandle`、domain `authz`、`AllowedModels`
- Produces: `ports::clock::RandomDraw: Send + Sync { fn draw(&self) -> u64 }`、`app::OsRandom`（D43）；`Router::new(snapshot: SnapshotHandle, providers: Arc<ProviderRegistry>, health: Arc<HealthView>, store: Arc<dyn HealthStore>, clock, rng: Arc<dyn RandomDraw>)`；`Router::route(&self, req: &RouteRequest { principal: &Principal, group: ResolvedModel, protocol: Protocol, controls: &RoutingControls, continuity: Option<ContinuityDomain>, affinity: Option<AffinityKey>, estimated_tokens: u64, tags, region, excluded: &BTreeSet<DeploymentId> /*本请求已失败的*/ }) -> impl Future<Output = Result<RouteDecision { deployment: DeploymentRow, target_protocol: Protocol, bridge: Option<Bridge>, affinity_hit: bool, probe: bool }, RouterError { Unavailable(Unavailable), PinnedTargetUnavailable, NoAuthorizedCandidate }>>`；`Router::fallback_targets(&self, p: &Principal, from: ModelGroupId, class, captured: Option<&str>, request_fallbacks: &[ModelGroupId]) -> Vec<ResolvedModel>`（每个目标重新授权 §6.3，未授权跳过并写 trace；通配目标要求 `captured` 匹配目标模式）；`Router::observe(&self, d: DeploymentId, outcome: AttemptOutcome)`（更新 EWMA、在途数、HealthView）
- [x] **Step 1: 写失败测试**（真实 Redis + PG 快照 fixture）：`router::select::unauthorized_never_chosen`；`disabled_and_cooling_filtered`；`k8s_and_url_deployments_both_routable`；`probe_loser_routes_elsewhere`（Review Focus 5）；`fallback::fallback_target_without_grant_is_skipped`（Review Focus 2）；`fallback_classified_chain_first`；`wildcard_fallback_requires_matching_capture`；`all_cooling_without_fallback_is_429_or_503`（Retry-After = 最早恢复）；`all_cooling_with_fallback_switches`；`continuity::encrypted_reasoning_stays_on_credential`；`thinking_signature_stays_in_provider_family`；`continuity_wait_then_fail_409`、`continuity_strip_routes_normally`；`affinity::same_session_same_deployment`；`affinity_target_cooling_updates_mapping`；`weighted_random_draw_is_injectable`（固定 `RandomDraw` 序列 → 确定的选择）。（`affinity_read_concurrent_with_admission` 移到 Task 21，准入在管道层。）候选 deployment 指向 compat spec（Task 11b），Router 不发上游请求。
- [x] **Step 2–4**：确认失败 → 实现 → CP（过滤 `app::router`）。 - [ ] **Step 5: Commit**：`feat(router): route calls through the fixed candidate pipeline`。

### Task 17: 连续性来源编码（§8.15 来源编码、ADR-024，D38，P-5）——轨 A，Task 15 合入后开始（P-8）

**Files:** Create: `crates/domain/src/continuity.rs`、`crates/ports/src/continuity.rs`、`crates/infra-secrets/src/provenance.rs`、`crates/app/src/router/provenance.rs`；Modify: `crates/{domain,ports,infra-secrets}/src/lib.rs`、`crates/app/src/router/mod.rs`、`suite/domain/mod.rs`、`suite/infra_secrets/mod.rs`；Test: `tests/test_suite/suite/{domain/continuity.rs, infra_secrets/provenance.rs}`
**Interfaces:**
- Consumes: Task 6 `ContinuityDomain`；P1 `KeyRing::derive_subkey(kek, SubkeyPurpose::SourceEncoding)`
- Produces: `domain::continuity::{Provenance { domain: ContinuityDomain /*Task 6，P-3*/, team: TeamId, issued_at_ms: u64 }, encode_plain(&Provenance) -> Vec<u8>, decode_plain(&[u8]) -> Result<Provenance, ProvenanceError>}`；`ports::continuity::ProvenanceSealer::{seal(&self, team: TeamId, plain: &[u8]) -> Result<Vec<u8>, SealError>, open(&self, team: TeamId, sealed: &[u8]) -> Result<Vec<u8>, SealError>}`（AES-256-GCM，密钥 = P1 `KeyRing::derive_subkey(kek, SubkeyPurpose::SourceEncoding)`，AAD = team id，D38）；`app::router::provenance::{wrap(sealer, p, opaque: &str) -> String /*返回给客户端的包裹值*/, unwrap(sealer, team, wrapped: &str) -> Unwrapped { Valid { provenance, opaque }, NoProvenance { opaque_or_raw } }}`（失败按无来源处理，WARN `continuity_provenance_invalid`，不报错；指标计数在 Task 21 引入 `Metrics` 后由管道记录）
- [x] **Step 1: 写失败测试**：`domain::continuity::plain_roundtrip`；`infra_secrets::provenance::key_is_source_encoding_subkey`（与 `KeyRing::derive_subkey(kek, SourceEncoding)` 派生的密钥加密的值可互解）；`infra_secrets::provenance::forged_provenance_is_ignored`（篡改 1 字节 → `NoProvenance`）；`other_team_cannot_open`；`no_deployment_or_credential_id_in_clear`（包裹值 base64 解码后不含 credential id 的 16 字节）；`old_kek_still_opens_during_rotation`。
- [x] **Step 2–4**：确认失败 → 实现 → CP（过滤 `domain::continuity infra_secrets::provenance`）。 - [ ] **Step 5: Commit**：`feat(router): seal continuity provenance with a kek-derived key`。

### Task 18: `ports::plugin` 与 `PluginChain`（§8.6，ADR-008，D20）

**Files:** Create: `crates/ports/src/plugin.rs`、`crates/app/src/plugins/mod.rs`；Modify: `crates/{ports,app}/src/lib.rs`；Test: `tests/test_suite/suite/app/plugins.rs`（测试插件实现 `Plugin`，只在 test-suite，D20/P-13；§11"post_call/on_stream_chunk 拒绝"行仍记"实现中"到 P8）
**Interfaces:**
- Produces: `ports::plugin::{Plugin::{id, hooks, pre_call, during_call, post_call, on_stream_chunk}（§8.6 签名，`BoxFuture`）, HookSet, PluginOutcome { Continue, Reject { status, code, message }, Modified }, PluginError, CallContextView /*只读：principal 摘要、frozen 请求、group*/, ResponseView, ChunkView}`；`app::plugins::{PluginBinding { plugin: Arc<dyn Plugin>, failure_mode: FailOpen|FailClosed, timeout: Duration, mode: Monitoring|Blocking, requires_full_response: bool, full_buffer_limit: Option<u64> }, PluginChain::{pre_call, during_call /*与上游并发，返回 JoinHandle*/, post_call, on_chunk, await_during(&self) -> Result<(), PluginRejection>}}`
- [x] **Step 1: 写失败测试**：`plugins::ordered_execution`；`pre_call_cannot_widen_principal`（返回 `Modified` 改变模型 → 链报告 `RequiresReauthorization`）；`timeout_counts_as_failure_mode`（fail_closed 超时 → 拒绝；fail_open → 继续，§6.6 折算）；`during_blocking_reject_before_commit_cancels`；`during_monitoring_never_blocks`；`stream_chunk_reject_not_leaked`；`requires_full_response_rejected_for_stream_without_buffer`。
- [x] **Step 2–4**：确认失败 → 实现 → CP（过滤 `app::plugins`）。 - [ ] **Step 5: Commit**：`feat(app): add the pipeline plugin port and chain`。

### Task 19: `app::cache`：规范键、逐次授权、缓存控制与零费用命中（§8.5，ADR-015，§11 缓存授权行）

**前置**：Task 14 合入、Task 16。

**Files:** Create: `crates/app/src/cache/{mod.rs, key.rs}`、`crates/app/src/secrets/team_sealer.rs`、`crates/infra-postgres/src/team_deks.rs`；Modify: `crates/ports/src/secrets.rs`（`TeamDekRepo`）、`crates/app/src/{lib.rs, secrets/mod.rs}`、`crates/infra-postgres/src/lib.rs`、`crates/infra-postgres/src/billing/settle.rs`（批次结算接受 reserved 上的 `CacheHitSettle`——P2 只接受 dispatched 上的终态事件，domain 迁移已定义；本任务的 `hit_settles_zero_cost_operation` 证明它）；Test: `tests/test_suite/suite/app/cache.rs`
**Interfaces:**
- Produces（D41）：`ports::secrets::TeamDekRepo::{get_or_create(&self, team: TeamId, kek: &KekId, wrap: impl FnOnce() -> Result<SealedDek, EnvelopeError>) -> … Result<StoredTeamDek, TeamDekError>}`（P1 `team_deks` 表）；`app::secrets::TeamSealer::{seal(&self, team: TeamId, aad: &[u8], plain: &[u8]) -> Result<Vec<u8>, SealError>, open(&self, team, aad, sealed) -> Result<Zeroizing<Vec<u8>>, SealError>}`（`Envelope` + `TeamDekRepo` + 带 TTL 的 zeroize 明文 DEK 缓存，§5.3）
- Produces: `cache::key::{cache_key(team: TeamId, protocol: Protocol, group: ModelGroupId, captured: Option<&str>, routing_version: u64, plugin_policy_version: u64, normalized: &serde_json::Value) -> CacheKey}`（canonical JSON：键排序、去掉 `stream`、`stream_options`、`litellm`、`user`（除非插件声明影响结果））；`ResponseCache::{lookup(&self, p: &Principal, req: &CacheRequest, controls: &CacheControls) -> impl Future<Output = CacheDecision { Hit { entry, served_group, deployment }, Miss(MissReason) }>, store(&self, …)}`（L1 存明文条目、L2 存 `TeamSealer` 密文（AAD = cache key digest）；条目含 `CacheProvenance { requested_group, served_group, deployment, authorized_groups: Vec<ModelGroupId> }`；命中后按当前 principal 与快照重新检查 `authorized_groups` 每一个、`deployment` 仍启用、组未删除，任一失败 → `Miss(Unauthorized)`）；带请求凭证（BYOK）或组未开启缓存 → 不读不写
- [x] **Step 1: 写失败测试**：`cache::l2_value_is_ciphertext`（Redis 原始值不含明文 prompt 字节）；`other_team_cannot_open_l2`（team B 打开 team A 的值 → `Miss(Undecryptable)` 并 WARN）；`cache::key_ignores_stream_options_and_litellm`；`cache_entry_from_unauthorized_fallback_is_a_miss`（Review Focus 2，§11 X/Y 行全部断言：第二把 key 未命中；撤销 grant 后第一把 key 也未命中；禁用来源 deployment 后未命中）；`byok_disables_cache`；`no_cache_no_store_ttl_max_age`（A.3.13.2）；`hit_settles_zero_cost_operation`（`spend_events.cache_hit = true`、`cost = 0`、basis `ProvenZero`、`requested_group_id`/`served_group_id` 保留来源）；`store_only_after_commit`（结算失败 → 无条目）。
- [x] **Step 2–3**：确认失败 → 实现 → `xtask sqlx-prepare`。 - [ ] **Step 4: CP**（过滤 `app::cache`）。 - [ ] **Step 5: Commit**：`feat(cache): add the authorized exact response cache`。

### Task 20: K8s Service endpoint 连接层（§8.14.1，D25）——轨 B

**前置**：Task 1（`hickory-resolver`、`blake2` 由本任务加入依赖，P-10）、Task 9（`K8sEndpoint`）、Task 5 合入（共用 `infra-http/src/client.rs`）；Task 30 在本任务合入后才开始。

**Files:** Create: `crates/infra-http/src/k8s.rs`；Modify: `crates/infra-http/{Cargo.toml, src/client.rs, src/lib.rs}`、根 `Cargo.toml`、`suite/infra_http/mod.rs`；Test: `tests/test_suite/suite/infra_http/k8s.rs`
**Interfaces:**
- Consumes: Task 9 `domain::router::policy::K8sEndpoint`（唯一类型名，P-11）
- Produces: `k8s::{K8sDiscovery::new(resolver: Arc<dyn NameResolver>)`（生产实现 `HickoryResolver`）`, pods(&self, ep: &K8sEndpoint) -> impl Future<Output = Result<Vec<IpAddr>, HttpError>> /*惰性刷新、单刷新者、NXDOMAIN/NODATA 为空、其他错误保留旧集合、闲置驱逐*/, select(&self, deployment: DeploymentId, pods: &[IpAddr], session: Option<&str>, attempt_index: u16) -> Option<IpAddr>, rendezvous_rank(session: &str, ips: &[IpAddr]) -> Vec<IpAddr> /*blake2b-64(session‖0x00‖ip)，u64 大端降序*/, check_pinned(ip, ep: &K8sEndpoint, resolved: &[IpAddr]) -> Result<(), PolicyViolation> /*allowed_cidrs、属于解析集合、禁 metadata 与 loopback*/}`；`HttpClients::k8s_client(&self, ep: &K8sEndpoint, deployment: DeploymentId, pod: IpAddr) -> Result<OutboundClient, HttpError>`（按 `(deployment, pod)` 分池、保留 Service 主机名作 authority/SNI、直连不经代理）
- [x] **Step 1: 写失败测试**：`k8s::rendezvous_matches_reference_vectors`（向量由本任务按 §8.14.1 公式计算并人工核对写入，不取参考仓库数据）；`retry_uses_attempt_index`；`round_robin_survives_set_change`；`nxdomain_is_empty_other_errors_keep_old`；`metadata_and_loopback_always_refused`；`pinned_ip_must_be_resolved`；`connects_to_pinned_pod_with_service_host`（D25：非回环接口地址上的 http_fixture，Host 头为 Service 主机名）。
- [x] **Step 2–4**：确认失败 → 实现 → CP（过滤 `infra_http::k8s`）。 - [ ] **Step 5: Commit**：`feat(http): route k8s service endpoints to pinned pods`。

### Task 21: `CallPipeline` 非流式：步骤 1–10、逐 attempt operation、重试与 fallback、控制参数、结算与响应头（§4.2、§4.3、§8.4、§8.4.1，D7、D9、D17、D21）

**Files:**
- Create: `crates/app/src/inference/{mod.rs, services.rs, pipeline.rs, controls.rs, chat.rs, completions.rs, messages.rs}`；Create: `crates/app/src/error.rs`（仅 `AppError` 类型，映射在 Task 24）；Create: `crates/ports/src/telemetry.rs`、`crates/infra-telemetry/src/metrics.rs`（`Metrics` trait 与真实 `prometheus` 注册表，P-2；`prometheus` 依赖由本任务加入）
- Modify: `crates/app/src/{lib.rs, auth/mod.rs}`（`resolve_model_group` 的 `wildcards` 由快照组装 `WildcardCandidate` 传入，scan R11）、`crates/{ports,infra-telemetry}/src/lib.rs`
- Test: `tests/test_suite/suite/app/inference/{mod.rs, pipeline.rs, controls.rs}`、`suite/infra_telemetry/metrics.rs`

**Interfaces:**
- Consumes: Task 5（`FaultProxy`、provider ports）、7、8、11、11b（`CompatAdapter`：Part A 用例的唯一 provider，P-1）、12、13、16、17、18、19；**P6 Task 9′**（P-22：认证 trait `authenticate_inference(Option<&Credentials>, &RequestContext)`/`authenticate_admin`（RPITIT）、`RequestContext`、keyless `Principal { key: Option<ApiKeyId>, … }`、`AuthError::{LicenseRequired, Unavailable, CsrfFailed}`；取代 P2 `Authenticator::authenticate` 作为本任务的认证入口）、`AdmissionService::{gate, max_output, admit, dispatch, settle, abandon}`、`CallPlan`、`PlannedOp`、`SettleError`；Task 2 `settle_item_*`
- Produces（指标，P-2）：`ports::telemetry::Metrics::{request(&self, l: &RequestLabels, outcome: RequestOutcome { status_class, e2e, upstream, ttft, overhead, tokens_in, tokens_out, cost }), routing(&self, l, ev: RoutingEvent { Fallback, CooldownOpened, AffinityHit, AffinityMiss, ProvenanceInvalid }), bridge_lossy(&self, bridge, field), control_rejected(&self, control), cache(&self, l, hit: bool)}`；`infra_telemetry::metrics::MetricsRegistry::new(org_whitelist: BTreeSet<OrgId>) -> MetricsRegistry`（实现 `Metrics`，`render() -> String`；本任务注册 `litellm_requests_total`、`litellm_request_failures_total` 两个，其余名与折叠在 Task 28）
- Produces:
  - `PipelineServices<A: ApiAuthentication /*P6 T9′ 定义的认证 trait；P3 从不命名 `ApiAuthenticator<…>` 或 P2 `Authenticator`，P-22*/> { auth: A, admission, router, cache, plugins, providers: Arc<ProviderRegistry>, catalog, tokenizers, sealer: Arc<dyn ProvenanceSealer>, metrics: Arc<dyn Metrics>, clock, ids, cfg: InferenceConfig }`（§8.18.1 中 Call 形态所需部分；`billing` 字段由 `admission` 承担，D4）
  - `CallEndpoint` trait：`type Req; type Resp; type Chunk; const PROTOCOL: Protocol; fn model(&Self::Req) -> &str; fn max_tokens(&Self::Req) -> Option<u64>; fn n(&Self::Req) -> u32; fn stream(&Self::Req) -> bool; fn set_output_cap(&mut Self::Req, cap: u64, param: &str); fn usage(&Self::Resp) -> Option<Usage>; fn error_event(&AppError) -> Self::Chunk`；实现 `ChatEndpoint`、`CompletionsEndpoint`、`MessagesEndpoint`
  - `CallPipeline<E, A>::run(&self, inbound: Inbound { creds: Option<Credentials>, ctx: RequestContext /*P6 T9′：来源 IP（经 `[server.trusted_proxies]`）等，P-22*/, headers, body: Bytes, request_id: RequestId, cancel: CancellationToken }) -> impl Future<Output = Result<CallResponse<E>, AppError>>`；`CallResponse { status, headers: ResponseHeaders { request_id, model_group, deployment, fallback, dropped_params, response_cost, ratelimit }, body: Complete(E::Resp) | Stream(…) }`
  - 固定顺序（与 §4.2 对齐，P2 模块文档）：认证 → `parse_controls`+`check_controls` → `gate` → 解析模型（`resolve_model_group`，通配 `unknown_model_policy`）→ 冻结（`litellm` 对象移除；`max_output` 收紧并写回上游请求 D7）→ 费用上界（`CostBoundProvider::bound`）→ 并发：`admit`（含 `requested_class` D9）与亲和读取（D21）→ `route` → 缓存查找 → `dispatch` → provider 调用（attempt n；失败按 `RetryPolicy` 与 `request_budget` 重试；耗尽后 fallback：每个目标新 attempt、新 operation、重新 `admit`/预占 §8.3）→ post_call → `settle`（`settle_item_for_end`；`SettleError::Retry` 按 `ticket` 重试 3 次后 503）→ 缓存写入 → 响应
- [x] **Step 1: 写失败测试**（无上游成功路径；deployment 一律为 Task 11b 的 compat spec，base_url 指向已关闭端口或 `FaultProxy`（Task 5），D2；`bench-upstream` 永不作为功能测试上游，P-17）：
  - `infra_telemetry::metrics::request_counter_increments`（真实注册表 `render()` 含 `litellm_requests_total{…} 1`）。
  - `pipeline::affinity_read_concurrent_with_admission`（D21，自 Task 16 移入：span 显示 `admission` 与 `router.affinity_get` 时间重叠）。
  - `pipeline::wildcard_group_resolves_through_auth`（通配组 `mistral/*` 经快照组装的 `WildcardCandidate` 解析出 `captured_model`，scan R11）。
  - `pipeline::litellm_object_never_reaches_upstream`（Review Focus 3：FaultProxy 记录收到的请求体字节后复位连接 → 体中无 `litellm` 键；请求以 `Connection` 失败）。
  - `pipeline::connection_refused_retries_then_falls_back`：组 G1 两个 deployment 均指向关闭端口、G2 一个 → 3 个 attempt operation（attempt_index 0..2），各自 `SettleNotInvoked`（`sent = false`），最终 502/503 映射；`x-litellm-fallback: true`。
  - `pipeline::budget_402_never_dispatches`、`rate_limit_429_before_routing`、`model_not_found_404`、`wildcard_unpriced_hard_budget_rejected`（§11 通配行第一半：`allow_unpriced` + 硬预算 → 402 `cost_unbounded`）。
  - `pipeline::chat_max_tokens_above_capacity_is_tightened`（D7：FaultProxy 捕获的上游体 `max_tokens` = 收紧值）。
  - `pipeline::priority_header_lowers_class_only`（D9：`x-litellm-priority: low` 填入 `requested_class`；更高 class 不提升）。
  - `pipeline::client_disconnect_does_not_cancel_non_stream`（Review Focus 4 的 A 层：取消 token 触发后上游连接仍保持到 FaultProxy 计时结束；ticket 未被 drop）。
  - `controls::mock_response_settles_zero_without_upstream`（A.3.13.6：`Capability(mock)` → `cache_hit_settle` 迁移、`spend_events.mock = true`、无出站连接）、`fault_injection_rate_limit_triggers_fallback`（平台开关开）、`byok_requires_capability_and_deployment_opt_in`、`byok_api_base_without_key_400`、`num_retries_narrowed`、`deployment_pin_still_authorized`。
- [x] **Step 2–4**：确认失败 → 实现 → CP（过滤 `app::inference infra_telemetry::metrics`）。 - [ ] **Step 5: Commit**：`feat(inference): orchestrate the non-streaming call pipeline`。

### Task 22: 流式：提交点、协议错误写法、断开结算、usage 注入与剥离、对冲（§8.3 提交点、§8.4、ADR-018，D2、D39）

**Files:** Create: `crates/app/src/inference/stream.rs`；Modify: `pipeline.rs`、`chat.rs`、`messages.rs`、`completions.rs`；Test: `tests/test_suite/suite/app/inference/stream.rs`
**Interfaces:**
- Produces: `stream::{Committer<E>::new(buffer: CommitBuffer) , StreamOutcome { Completed { usage }, ClientCancelled { evidence: PartialEvidence }, UpstreamFailedAfterCommit { evidence }, Rejected }, inject_include_usage(req: &mut chat::Request) -> bool /*客户端原本是否请求*/, strip_usage_chunk(chunk) -> Option<Chunk>, post_commit_error_frames(protocol: Protocol, e: &AppError) -> Vec<Bytes>}`：chat = 一行 `data: {"error":{…}}` 后关闭、不写 `[DONE]`；messages = `event: error`；responses = `response.failed`；keepalive 注释行由 `litellm.keepalive_seconds` 驱动（`GroupOpt(client_keepalive)`）；`fastest_response` 对冲（D39）的选择逻辑 `hedge::{Hedge::winner(attempts: &[AttemptState]) -> Option<usize>, losers_to_cancel(...)}`
- [x] **Step 1: 写失败测试**（只在 Committer/domain 层：以本项目协议类型事件序列驱动，D2；需要真实流式上游的端到端用例——对冲落败者结算、FaultProxy 截断真实流——放 Task 32（ollama live）与 Task 42（录制），P-17）：`stream::post_commit_failure_never_sends_done`（chat）；`post_commit_failure_messages_writes_error_event`；`post_commit_failure_responses_writes_response_failed`；`pre_commit_meta_events_are_dropped_on_retry`；`pre_commit_failure_retries`（Committer 未提交时报告可重试）；`stream_disconnect_settles_partial_evidence`（取消 token → `ClientCancelled` 证据含已转发输出 tokens 与 `safety_factor`，`settle_item_partial` 结算、非 uncertain）；`include_usage_injected_and_stripped`（客户端未请求 → 注入、转发前剥离；请求了 → 保留）；`hedge_first_past_commit_wins`（D39：两个 attempt 的 Committer 状态序列 → 先提交者胜出、另一个列入取消；结算落到 Task 32 的 `hedge_loser_cancelled_and_settled_partial_live`）。
- [x] **Step 2–4**：确认失败 → 实现 → CP（过滤 `app::inference::stream`）。 - [ ] **Step 5: Commit**：`feat(inference): stream through the commit point with protocol error endings`。

### Task 22b: 提交点后的中途续写（continuation_prefill，A.3.6，§8.3 修订，P-18、D46）

**前置**：Task 22（`Committer`、`post_commit_error_frames`）、Task 16（`Router::route` 与候选流水线）、Task 11b（compat 的 `prefix` 预填编码）。

**参考行为（只读非企业代码，P-18 调研结论）**：`REF/litellm/router.py:1606、4210-4250、3900-3995`、`REF/litellm/router_utils/pre_call_checks/continuation_prefill_check.py`、`REF/litellm/litellm_core_utils/streaming_handler.py:2568-2609`、`REF/litellm/litellm_core_utils/litellm_logging.py:2642-2665`、`REF/litellm/responses/streaming_iterator.py:367`：
- 开关：Router 级 `enable_mid_stream_fallback_continuation`，**默认 false**，只在异步路径生效。
- 触发：流在已向客户端写出纯文本之后中断（`committed` 且 `generated_content` 非空）；以下情况不续写、照旧抛出原错误：已写出取消资格的 delta 字段（`tool_calls`、`function_call`、`reasoning_content`、`thinking_blocks`、`reasoning_items`、`audio`、`images`、`annotations`）；错误是 content policy；请求或被切断 deployment 的参数约束输出（`n > 1`、`response_format`/`text.format` 非 `{"type":"text"}`、`text_format`、强制 tool_choice（`required` 或指定函数）、`merge_reasoning_content_in_choices`）；fallback 目标覆盖请求参数或其 deployment 不能续写；注册了 post_call guardrail；输出上限减去已写出 tokens 后 ≤ 0。Responses 族另限上游错误为 429、≥ 500 或无状态码。
- 候选：经 Router 的 fallback 路径（`async_function_with_fallbacks_common_utils`），并由 `ContinuationPrefillDeploymentCheck` 只保留"模型支持 assistant prefill（`model_info.supports_assistant_prefill` 优先，否则目录同名字段）且自身参数不约束输出"的 deployment；无候选 → 原错误。
- 预填：chat 请求末尾追加 `{"role":"assistant","content":<已写出文本>,"prefix":true}`；若请求本就以 `prefix:true` 的 assistant 轮结尾，则把新文本接到该轮（不出现两个 assistant 轮），以普通 assistant 轮结尾则不续写。Responses：Claude 以末尾 assistant 轮作预填；其他模型追加 assistant 部分输出 + 一条"从中断处无缝继续"的 user 指令（非预填）。
- 输出上限：`max_tokens`/`max_completion_tokens`/`max_output_tokens`（含 `extra_body` 内）各减去已写出的 completion tokens。
- 拼接：丢弃续写开头对预填的回显（Mistral 会回显）、丢弃预填末尾空白被重发的部分（Anthropic 会剥离再补写）；沿用首个流的 chunk `id`、`created` 与唯一的 role delta；`post_call_rules` 对拼接后的全文执行。
- 计费：被切断流的部分用量单独定价，与续写的用量合并（`combine_usage_objects`）、费用相加后记到续写的成功日志，响应 id 用客户端已见的 id。

**本项目的决定（D46，[用户决定：P3 实现] + [设计方决定] 细节）**：
- **配置**：model group 级 `RoutingPolicy.mid_stream_continuation: bool`，默认 `false`（对等参考默认）；请求级不可开启（不在 A.3.13 中新增参数）。
- **§8.3 修订**：提交点之后上游失败时，若所在 group 开启该选项且下列资格全部满足，则在**另一个可用 deployment** 上以已写出文本作预填继续，客户端看到一条不中断的流；否则仍按原提交点规则以协议错误结束。候选 = 按 §8.3 顺序：同组其余 deployment（排除失败者）→ group 的 fallback 链（重新授权、连续性域规则不变），只保留 `Capabilities.assistant_prefill = true` 的 deployment；耗时计入剩余 `request_budget`，计为一次 fallback attempt。与参考的差异：参考只走跨组 fallback 路径，本项目先试同组其余 deployment（与本项目 retry→fallback 单一 attempt 循环一致），写入 A.3.6 行备注。
- **资格**（全部满足，domain 纯函数 `continuation::eligible`）：已写出纯文本且非空；未写出取消资格的内容（tool call、reasoning/thinking、音频、图片、annotations/citations、server tool 块）；上游错误类别不是 `ContentPolicy`，且为 `RateLimited`、`Overloaded`、`Server`、`Timeout`、`Connection` 之一（对齐参考 Responses 的 429/5xx/无状态码）；请求不约束输出（`n > 1`、结构化输出、强制工具、`litellm.response.merge_reasoning`）；插件链中没有 blocking `post_call` 或 `requires_full_response` 的插件（`on_stream_chunk` 照常作用于续写的 chunk）；收紧后输出上界减去已写出 tokens > 0。
- **支持的协议**：客户端协议 chat（对等）与 messages（预填是 Anthropic 原生语义，扩展）在 P3；客户端协议 responses 随 `/v1/responses` 在 P4（含参考对非 Claude 模型的"继续"指令方式）。目标协议必须支持 assistant 预填：chat 目标经 spec/适配器的 `prefix` 编码（mistral、deepseek 等）、messages 目标以末尾 assistant 轮（anthropic、bedrock、vertex Claude）；responses 目标不支持 → 不可作续写目标。经桥接的续写只在桥接后的目标协议支持预填时可行，仍单跳（§7.5 R3），且已写出文本不含任何 Lossy 字段。
- **`Capabilities.assistant_prefill`** = 目录 `supports_assistant_prefill`（§8.8）且适配器为该目标协议实现了预填编码；deployment 不能放宽（§7.4.7）。
- **计费（不改账本规则，P2 语句数不变）**：被切断的 attempt 以 `PartialEvidence` 结算（§8.7.1：已转发输出 × safety_factor）；续写是新 attempt、新 operation id，独立 `admit`（上界用"收紧后输出上界 − 已写出 tokens"）、`dispatch`、结算。续写的准入被预算或限流拒绝 → 以现有协议错误结束流（chat 不发 `[DONE]`）。
- **对客户端**：沿用首个流的 `id`、`created`、单一 role delta；丢弃预填回显与重发的末尾空白；客户端请求了 usage 时，最终 usage chunk = 两个 attempt 账本用量之和（输入按两次计，与账本一致）；`x-litellm-response-cost` 头已在流开始时发出，不更新。
- **缓存**：续写拼接的响应**不写缓存**（来源跨两个 deployment，不满足 §8.5 的单一来源授权记录）。

**Files:** Create: `crates/domain/src/router/continuation.rs`、`crates/app/src/inference/continuation.rs`；Modify: `crates/domain/src/router/{mod.rs, policy.rs}`（`RoutingPolicy.mid_stream_continuation`）、`crates/ports/src/provider.rs`（`Capabilities.assistant_prefill`）、`crates/infra-providers-compat/src/adapter.rs`（chat `prefix: true` 编码，按 spec 声明）、`crates/app/src/inference/{stream.rs, pipeline.rs, chat.rs, messages.rs}`；Test: `tests/test_suite/suite/domain/router/continuation.rs`、`suite/app/inference/continuation.rs`

**Interfaces:**
- Produces: `domain::router::continuation::{Emitted { text: String, output_tokens: u64, disqualified: bool }, ContinuationContext { enabled: bool, error_class: UpstreamErrorClass, constrained: bool, blocking_post_call: bool, remaining_output_cap: Option<u64> }, eligible(e: &Emitted, cx: &ContinuationContext) -> Result<(), NotContinued { reason: &'static str }>, disqualifying(delta: &DeltaFacts) -> bool, prefill_plan(last: Option<&LastTurn { assistant: bool, prefix: bool, text: Option<String> }>, emitted: &str) -> Option<PrefillPlan { Append, ExtendTrailingPrefix(String) }>, continued_text(prefill: &str, generated: &str) -> Option<String>, resendable_whitespace(prefill: &str) -> &str, reduced_cap(cap: u64, emitted_tokens: u64) -> Option<u64>}`（domain 只处理文本与事实，不依赖 protocol）
- Produces: `app::inference::continuation::{Seam::new(prefill: &str) -> Seam, Seam::accept(&mut self, delta_text: &str) -> SeamOutput { Hold, Emit(String) }, Seam::flush(&mut self) -> String, continue_stream(…)}`（回显与空白处理、chunk id/created/role 统一、usage 聚合）

- [x] **Step 1: 写失败测试**（Part A：domain 纯函数与 Committer 层；续写的出站请求以 compat deployment 指向 `FaultProxy::CaptureThenReset` 捕获，D2）：
  - `domain::router::continuation::disabled_by_default`（`RoutingPolicy::default().mid_stream_continuation == false`）。
  - `not_continued_after_tool_call_or_reasoning`（每个取消资格字段各一行）、`not_continued_on_content_policy`、`not_continued_when_constrained`（`n=2`、`response_format=json_schema`、`tool_choice=required`、merge_reasoning 各一行）、`not_continued_when_no_output_left`（`reduced_cap(100, 100) == None`）。
  - `prefill_appends_assistant_prefix_turn`、`prefill_extends_trailing_prefix_turn`、`plain_trailing_assistant_turn_is_not_continued`、`cut_mid_echo_is_not_continued`（`continued_text("Hello wor", "Hello") == None`）。
  - `app::inference::continuation::seam_drops_prefill_echo`（续写以 `"Hello world"` 开头而预填为 `"Hello world"` → 只放出之后的文本）、`seam_drops_resent_trailing_whitespace`（预填 `"Hi "`，续写 `" there"` → `"there"`）、`stitched_stream_keeps_first_id_created_and_single_role`、`usage_chunk_sums_both_attempts`（include_usage）。
  - `continuation_request_carries_prefill`（Committer 已提交后注入上游断流 → 续写 attempt 的出站体经 FaultProxy 捕获：末尾 `{"role":"assistant","content":<已写出>,"prefix":true}`、`max_tokens` = 收紧值 − 已写出 tokens；该 attempt 随后被复位 → 以 chat 协议错误结束且无 `[DONE]`）。
  - `continuation_is_a_new_operation`（两个 operation：首个 `PartialEvidence`、续写有独立预占；本例续写以 `Connection`/`sent=false` → `SettleNotInvoked`）。
  - `continuation_admission_rejected_ends_in_protocol_error`（续写准入预算不足 → 402 映射为流内错误、无 `[DONE]`）。
  - `continuation_skips_targets_without_prefill`（同组只剩 `assistant_prefill=false` 的 deployment → 原错误结束）、`bridged_target_must_support_prefill`（responses-only 目标不可选）。
  - `continued_response_is_not_cached`。
- [x] **Step 2–4**：确认失败 → 实现 → CP（过滤 `domain::router::continuation app::inference::continuation`）。 - [ ] **Step 5: Commit**：`feat(inference): continue a broken stream on another deployment via assistant prefill`。

### Task 22c: 对冲执行器、mock + 流式与适配器干净 EOF 判定（§8.3、A.3.13.6，E-T22-2 S-4/S-8、E-T22-3、E-T27-1）

**前置**：Task 22、22b、Task 16（`Hedge::winner`）。

**范围（全部来自 E-T22-2/E-T22-3/E-T27-1，不新增能力）**：
- **对冲执行器**（`fastest_response`）：并发 attempt，每个有独立 ticket、子取消令牌与 `operation`；按 `hedge_delay_ms` 错开发起；`Hedge::winner` 选择首个满足提交条件者；败者取消（drop 上游流）并等待其 `PartialEvidence`/未调用结算完成后才结束请求，不得遗留预占或 `InFlight`；对冲的每个 attempt 独立 `admit`，预算或限流拒绝则不发起该 attempt；胜者之外的输出不得写给客户端。22c 完成前策略校验拒绝 `fastest_response`，22c 完成时撤销该拒绝并补"配置可通过"的测试。
- **mock + 流式**（A.3.13.6）：`mock_response` 与 `stream=true` 合成 chunk 流（role delta、按固定切分的内容 chunk、finish chunk、可选 usage chunk、`[DONE]`），经同一 `Committer`；`mock` 不产生真实上游 attempt，沿用 E-T22-2 的 StubChat 窄例外。
- **适配器干净 EOF**（`crates/infra-providers-compat/src/adapter.rs` 的 EOF 分支，Task 22 之前即存在）：上游在已见 finish 事件之前干净关闭连接（无终止事件）时必须判定为上游错误 `Connection`（可续写、可重试），已见 finish/`[DONE]` 才算完成；不得把截断当作成功完成。
- **captured_model**（E-T27-1）：`UsageDetail::Llm` 记录通配部署实际命中的上游模型名（captured_model），供补价重算解析通配事件；账本 DDL 只在 schema.sql 原处改并单独 `chore(db)` 提交，若该列已存在则只补写入。

**Files:** Create: `crates/app/src/inference/{hedge.rs, mock_stream.rs}`；Modify: `crates/app/src/inference/{pipeline.rs, stream.rs, mod.rs}`、`crates/infra-providers-compat/src/adapter.rs`、`crates/domain/src/router/policy.rs`（撤销 `fastest_response` 拒绝）、涉及 captured_model 的 domain usage 类型与 `crates/infra-postgres` 账本写入；Test: `tests/test_suite/suite/app/inference/{hedge.rs, mock_stream.rs}`、`suite/infra_providers/` 的 EOF 用例。

**Interfaces:** Consumes: Task 22 `Committer`/`settle_ending`、22b 的续写与 `ClientWatch`、Task 16 `Hedge::winner`；Produces: `app::inference::hedge::run_hedged(…)`、`mock_stream::synthesize(…)`，形态由实现者定，遵守 SSOT（不复制 pipeline 的结算路径）。

- [x] **Step 1: 写失败测试**：对冲——两个 attempt，后发者先到首内容 → 胜者为先到者、败者上游被 drop 且账本无悬挂；败者先失败不影响胜者；全部失败 → 单一终态错误；`hedge_delay_ms` 内主 attempt 已提交则不发起第二个；预算只够一个 attempt 时只发一个；客户端离开时全部 attempt 取消并结算。mock 流——chunk 序列、usage 开关、`[DONE]`、拒绝与 `stream_options` 的组合；干净 EOF——无终止事件的流 → `Connection` 错误，有 `[DONE]` → 完成；captured_model——通配部署事件写入命中模型名。每条测试配改坏变体（删败者取消、删 EOF 判定、胜者选择反转）必须被杀。
- [x] **Step 2–4**：确认失败 → 实现 → CP（过滤 `app::inference infra_providers domain::router`，≤3 次，覆盖率：hedge 与 EOF 判定 100%）。
- [x] **Step 5: Commit**：`feat(inference): hedged execution, mock streaming and truncated-stream detection (E-T22-3)`。

### Task 23: embeddings 分批与 count_tokens（§7.2、§8.4，D32、D33）

**Files:** Create: `crates/app/src/inference/{embeddings.rs, count_tokens.rs}`；Modify: `crates/infra-providers-core/src/params.rs`（provider → tokenizer 名映射，由适配器写入 `Capabilities.tokenizer`；app 只读 `Capabilities`，不依赖 infra-providers-core，P-6）、`crates/infra-providers-compat/src/adapter.rs`（填 `Capabilities.tokenizer`）；Test: `tests/test_suite/suite/app/inference/{embeddings.rs, count_tokens.rs}`
**Interfaces:**
- Produces: `embeddings::{split(inputs: usize, max_batch: u32) -> Vec<Range<usize>>, merge(parts: Vec<(Range<usize>, embeddings::Response)>) -> embeddings::Response /*按原序、usage 求和*/, convert_encoding(resp, want: EncodingFormat)}`、`EmbeddingsEndpoint`（有效批大小 = `min(Capabilities.max_batch, DeploymentParams.embeddings_max_batch)`（D45）；fan-out part 计划：2048 输入 + 有效批大小 1 → 2048 个 `PlannedOp` part）；`count_tokens::CountTokens::run(…) -> Result<CountTokensResponse, AppError>`（`AdmissionShape::COUNT_TOKENS`，原生 provider 调 `CountTokensProvider`，否则 `Tokenizer` + 头 `x-litellm-token-count: estimated`）
- [x] **Step 1: 写失败测试**：`embeddings::split_respects_max_batch`；`merge_keeps_order_and_sums_usage`；`base64_float_conversion`；`fan_out_plan_2048_parts_one_admission`（span：1 个 `billing.admit_txn`，ops = 2049）；`count_tokens::counts_rpm_only_no_operation`；`estimated_header_for_non_native`（compat deployment 的 `Capabilities.tokenizer = "o200k_base"`，`Tokenizer` 真实计数）；`deployment_may_narrow_max_batch_only`（D45：`embeddings_max_batch` 大于适配器值时取适配器值）。（上游成功路径在 Task 32/42。）
- [x] **Step 2–4**：确认失败 → 实现 → CP（过滤 `app::inference::embeddings app::inference::count_tokens`）。 - [ ] **Step 5: Commit**：`feat(inference): split embeddings batches and count tokens`。

### Task 24: `AppError` 与协议错误映射、准入失败 HTTP 化与 A.3.3.1 D-* 行验收（§6.5、§4.3、A.3.3.1，E-T21-1，D10）

**Files:** Modify: `crates/app/src/error.rs`、`crates/api-http/src/lib.rs`；Create: `crates/api-http/src/error.rs`；**转目录（P-9）**：`tests/test_suite/suite/api_http.rs` → `suite/api_http/mod.rs`（原内容原样移入）；Test: `tests/test_suite/suite/api_http/{error.rs, admission_http.rs}`
**Interfaces:**
- Produces: `app::error::AppError`（§6.5 全部变体 + `Admission(AdmissionFailure)`、`Upstream(UpstreamError)`、`InvalidControl(ControlError)`、`Bridge(BridgeError)`、`Internal(String)`）；`api_http::error::{ErrorProtocol { OpenAi, Anthropic }, render(e: &AppError, p: ErrorProtocol) -> (StatusCode, HeaderMap, Bytes)}`。映射（D10）：

| 来源 | HTTP | OpenAI `type` / `code` | Anthropic `type` |
|---|---|---|---|
| `RateLimited` / `limit_is_zero` | 429 | `rate_limit_error` / `rate_limited`、`limit_is_zero` | `rate_limit_error` |
| `BudgetExceeded`、`Unboundable` | 402 | `insufficient_quota` / `budget_exceeded`、`cost_unbounded` | `billing_error` |
| `Blocked`、`Expired`、`ModelNotAllowed`、`Forbidden`、`EndUser*` | 403 | `permission_error` / 各 `code()` | `permission_error` |
| `TagNotAllowed`、`PtuShareExceeded`、`InvalidControl`、`Bridge`、`n>1` | 400 | `invalid_request_error` / `tag_not_allowed`、`request_exceeds_ptu_share`、参数名 | `invalid_request_error` |
| `unavailable()` 类 | 503 | `server_error` / `billing_backlog_exceeded`、`deployment_contract_paused`、`concurrency_unavailable`、`ratelimit_unavailable`、`persistence_unavailable`、`not_ready`、`lease_lost` | `api_error` |
| `InvalidPlan` | 500（ERROR `invalid_plan`） | `server_error` / `invalid_plan` | `api_error` |
| `AuthError::LicenseRequired { feature: FeatureId }`（JSON 字段名仍为 `feature_id`）（P6 T9′，P-22） | 403 | `permission_error` / `license_required`（带 `feature_id`，§6.5） | `permission_error` |
| `AuthError::Unavailable`（P6 T9′） | 503 | `server_error` / `auth_unavailable` | `api_error` |
| `AuthError::CsrfFailed`（P6 T9′） | 403 | `permission_error` / `csrf_failed` | `permission_error` |
| `PinnedTargetUnavailable` | 409 | `conflict` | `invalid_request_error` |
| `Upstream` | 按类别：RateLimited 429、Auth 502（平台凭证问题，不让客户端误以为自己的 key 无效）、PaymentRequired 502、NotFound 404、BadRequest 400、ContextWindow 400、ContentPolicy 400、Timeout 504、Overloaded 503、Server/Connection 502 | 按状态的 OpenAI 类型 / `upstream_<class>`（`context_window_exceeded`、`content_policy_violation` 沿用 OpenAI 惯用 code） | 按状态的 Anthropic 类型；Overloaded 为 `overloaded_error` |

  其余 §6.5 行按原表。状态码与 code 只由本任务的一个函数 `api_http::error::status_and_code(&AppError) -> (StatusCode, &'static str)` 给出，P6 T29 的 `AdminError` 只换信封并复用它（P-22）。429/503 写 `Retry-After` 与 `retry-after-ms`；`x-ratelimit-*` 由 `Ticket::headers()` 或 `RateLimitRejection::headers` 渲染。
- [x] **Step 1: 写失败测试**：`api_http::error::every_variant_has_a_mapping`（穷举 `AppError` 与 `AdmissionFailure` 变体 → 状态码与 type 等于上表）；`retry_after_headers_on_429_and_503`；`invalid_plan_is_500_and_logged`；`admission_http::d_w1_*`、`d_t1_*`、`d_r1_*`、`d_h1_*`、`d_h2_*`、`d_b2_*`、`d_ptu1_*`（每行沿用 A.3.3.1 表的数值与 P2 `infra_redis::limiter_diff` 同名场景，经 `CallPipeline` 到 HTTP 响应，断言状态、`code`、`Retry-After`、`x-ratelimit-*` 值）。
- [x] **Step 2–4**：确认失败 → 实现 → CP（过滤 `api_http::error api_http::admission_http`）。 - [ ] **Step 5: Commit**：`feat(api): map application errors to openai and anthropic protocol errors`。

### Task 25: 推理路由、`/v1/models`、别名、event_logging 与三个 health 行（A.2-g01/g03/g49，§4.3、§8.4.2.4、§8.11 `/v1/models`，D15、D34）

**Files:** Create: `crates/api-http/src/inference.rs`、`crates/app/src/inference/models.rs`；Modify: `crates/api-http/src/{lib.rs, ops.rs, inbound.rs}`；Test: `tests/test_suite/suite/api_http/inference.rs`、`suite/app/models.rs`
**Interfaces:**
- Consumes: Task 9 `ports::models::DiscoveryRepo::discovered`（P-7）、Task 21 `PipelineServices`
- Consumes: P6 Task 9′ `api_http::auth::credentials`、`api_http::client_ip::request_context`（P-22）
- Produces: `api_http::inference::router<A: ApiAuthentication>(services: Arc<PipelineServices<A>>) -> axum::Router`（统一名称，P-11），路由：`POST /v1/chat/completions`、`/v1/completions`、`/v1/embeddings`、`/v1/messages`、`/v1/messages/count_tokens`；`GET /v1/models`、`/v1/models/{id}`；别名 `POST /openai/deployments/{model}/{chat/completions|completions|embeddings}`、`/engines/{model}/{…}`；`POST /api/event_logging/batch`（无鉴权、体 ≤ 1 MiB、按 IP 限流、不解析体、`{"status":"ok"}`）；ops：`GET /health/backlog`、`GET /health/drain`、`GET /health/shared-status`（D34；"关停中"状态 `ops::DrainState` 在本任务定义，Task 26 的 SIGTERM 复用）。入口生成 `req_`+ULID 写 `x-request-id`，客户端 `x-request-id` 记为 `client_request_id`；接收 `traceparent`/`tracestate`；凭证与客户端 IP 的提取**不在 P3 实现**：调用 P6 Task 9′ 交付的唯一实现 `api_http::auth::credentials(&HeaderMap) -> Result<Option<Credentials>, AuthError>`（含 `x-litellm-api-key` 与 `Authorization` 不一致 → 401）与 `api_http::client_ip::request_context(..) -> RequestContext`（`[server.trusted_proxies]`），P-22
- Produces: `app::inference::models::{list(&self, p: &Principal, expand: bool) -> ModelList, get(&self, p, id) -> Result<Model, AppError>}`（组织私有 + 已授权全局 − key/team 收窄；通配组按 `discover` 与 `discovered_models`、目录展开，`catalog_only` 过滤目录外；`x_litellm` 扩展字段）
- [x] **Step 1: 写失败测试**：`api_http::inference::request_id_generated_and_client_id_recorded`；`alias_model_from_path_conflict_400`；`event_logging_is_unauthenticated_and_bounded`（1 MiB + 1 字节 → 413；超 IP 限额 → 429）；`retry_after_is_earliest_recovery`；`payload_over_32mib_is_413`；`app::models::lists_only_accessible_groups`、`wildcard_expansion`（`openai/*` + `discover = both` + `discovered_models` 两行（一个不在目录）→ `catalog_only` 只列目录内者）、`x_litellm_fields_from_catalog`；`health::drain_disabled_404_wrong_token_401_drains_inflight`；`backlog_counts`；`shared_status_reports_redis`。
- [x] **Step 2–4**：确认失败 → 实现 → CP（过滤 `api_http::inference app::models api_http::ops`）。 - [ ] **Step 5: Commit**：`feat(api): serve inference routes, model listing and p3 health routes`。

### Task 26: 服务端接线：`PipelineServices`、P3 配置、`fail_open` 与存活实例数、`lease_ttl` 校验、SIGTERM 排空（§4.1、§8.12、§8.16，D8、D11、PF1）

**Files:** Modify: `crates/server/src/{config.rs, startup.rs}`、`config/litellm.example.toml`；Create: `crates/server/src/providers.rs`（`ProviderRegistry` 组装；Part A 中只注册 Task 11b 的 `CompatAdapter`，Part B 任务各自追加）；Test: `tests/test_suite/suite/server/p3_wiring.rs`、`suite/bench_g3.rs`（追加 `g3_k6_smoke`，自 Task 31 移入：它需要已接线的 server 与 compat deployment）
**Interfaces:**
- 注：本任务的 `AdmissionService` 装配点将由 **P6 Task 30** 迁移（优先级份额经 `admit` 等待 gate 运行时；`Gate` 为非泛型 `Clone` 类型，`AdmissionService` 不加泛型参数，`PipelineServices` 签名不变），P-23；`STARTUP_STEPS` 由 P6 Task 31 在本任务之后插入 `license_evaluation`（介于 `backlog_drain` 与 `scheduler`），本任务的 P1 步骤名不变约束只针对 P3 自身。
- Consumes: Task 2、5、11、11b、14–25、31（`bench-upstream` 只供冒烟基准）；P6 Task 9′ 的认证 trait 实现与 `[server.trusted_proxies]` 配置段（由 P6 解析，P3 只装配）；P1 `startup.rs` 步骤名不变（P1 D40），新服务在 `scheduler` 步骤内构造，路由在 `http_listen` 挂载（data-plane/all）
- 追加装配（E-T21-1 S8）：生产 `CredentialResolver`（provider 凭证解析，经 P1 `CredentialService` 取明文 secret，不落日志）与生产 `CapabilitySource`（RBAC 能力，P10 完整实现前以平台级能力表装配，缺能力时 fail closed）在 `startup.rs` 的 `scheduler` 步骤内与 `PipelineServices` 一同构造；`providers.rs` 的装配测试 `p3_wiring::pipeline_services_have_production_resolver_and_capability_source` 断言两者均已注册，缺其一时进程退出码 2。
- Produces（配置，`deny_unknown_fields`）：`[ratelimit] fail_open = false`；`[inference] image_fetch_timeout = "10s"`、`image_max_bytes = 20971520`、`request_images_max_bytes = 52428800`、`spawn_blocking_threshold_bytes = 262144`、`settle_retries = 3`；`[cache] l1_capacity_bytes = 268435456`、`lookup_timeout = "200ms"`；`[postgres] admission_statement_timeout = "2s"`（若 P1 已有同义键则复用）；`[server] drain_token`（`SecretField`，可选）；`[http.record] dir`（可选，D22）；`inference::pre_dispatch_bound(&cfg) -> Duration` 与 `lease_ttl` 校验（D11）；`live_instances` 循环（D8）；SIGTERM：停止接收 → 在 `shutdown_grace` 内等待在途流与结算 → 超时的未决调用留给恢复（§4.1）
- [x] **Step 1: 写失败测试**（`#[serial_test::serial(pg_heavy)]`，构建一次 `litellm-server`）：`server::p3_wiring::lease_ttl_below_pre_dispatch_bound_exits_2`（`lease_ttl = "3s"`、`lookup_timeout = "200ms"`、statement 2 s → 退出码 2、`lease_ttl_below_pre_dispatch_bound`）；`unknown_inference_key_exits_2`；`fail_open_uses_local_limiter_when_redis_down`（`fail_open = true`，Redis URL 指向关闭端口 → 限流仍判定且 WARN `ratelimit_degraded`；`false` → 503 `ratelimit_unavailable`）；`live_instances_feed_local_share`（两个实例心跳 → 本地份额 = `ceil(limit/2)`）；`sigterm_stops_accepting_and_marks_draining`（SIGTERM 后新请求被拒、`/health/ready` 503、进程在 `shutdown_grace` 内退出；排空**在途真实流**并结算的用例在 Task 32 `sigterm_drains_inflight_stream_live`，P-17）；`admin_role_serves_no_inference_routes`（`--role admin` → `/v1/chat/completions` 404）；`bench_g3::g3_k6_smoke`（k6 缺失 → skipped；存在时 10 s、10 req/s，compat spec deployment 指向 `xtask bench-upstream`，报告标 `non_conforming`，不出结论；基准用途，非功能测试）。
- [x] **Step 2–4**：确认失败 → 实现 → CP（过滤 `server:: bench_g3`，`cargo build -p litellm-server` 最后构建）。 - [ ] **Step 5: Commit**：`feat(server): wire the inference pipeline and p3 configuration`。

### Task 27: 补价重算（§8.4.2.3、§8.16"补价重算"，D37）

**Files:** Create: `crates/domain/src/cost/backfill.rs`、`crates/app/src/{pricing/backfill.rs, jobs/backfill.rs}`、`crates/infra-postgres/src/pricing.rs`；Modify: `crates/ports/src/billing.rs`（`PricingRepo`）、`crates/server/src/startup.rs`（调度器注册 `price_backfill`）、`crates/{domain/src/cost/mod.rs, app/src/lib.rs, app/src/jobs/mod.rs, infra-postgres/src/lib.rs}`；Test: `tests/test_suite/suite/app/pricing.rs`
**Interfaces:**
- Produces: `domain::cost::backfill::adjustment(original: &UsageDetail, prices: &Prices, ctx: &PricingContext) -> Result<Money, CostError>`；`ports::billing::PricingRepo::{missing_since(&self, revision: u64, retention: Duration, limit: u32) -> …, apply_adjustments(&self, lease: &LeaderLease, revision: u64, items: Vec<AdjustmentItem>) -> … /*单事务：price_backfill_applied ON CONFLICT DO NOTHING + spend_adjustment 事件 + rollup + 账户 settled，按账户 id 排序加锁*/, mark_revision(&self, lease, revision)}`；`app::jobs::PriceBackfill as Job`（`"price_backfill"`、`Every(10 min)`、`admin_only = true`）
- [x] **Step 1: 写失败测试**：`pricing::backfill_creates_adjustment_without_rewriting`（原事件 `cost`、`price_missing` 不变；新 `kind = spend_adjustment` 行金额 = 新覆盖价 × 用量；rollup 与账户 settled 增加相同金额）；`backfill_is_idempotent`（运行两次只一行）；`backfill_outside_retention_skipped`；`backfill_fenced_by_leader_epoch`。
- [x] **Step 2–3**：确认失败 → 实现 → `xtask sqlx-prepare`。 - [ ] **Step 4: CP**（过滤 `app::pricing`）。 - [ ] **Step 5: Commit**：`feat(pricing): backfill spend adjustments for newly priced models`。

### Task 28: 指标名、标签折叠与 span（§8.9，D29、D40，P-2）

**Files:** Modify: `crates/infra-telemetry/src/metrics.rs`（Task 21 已建）、`app::inference::pipeline`、`app::router`、`app::bridge`、`app::cache`（调用已有 `Metrics` 方法并补 span）；Test: `tests/test_suite/suite/infra_telemetry/metrics.rs`（追加）、`suite/app/inference/spans.rs`
**Interfaces:**
- Consumes: Task 21 `ports::telemetry::Metrics`、`MetricsRegistry`（本任务不新增 trait 方法）
- Produces: 其余指标名：`litellm_requests_total`、`litellm_request_failures_total`、`litellm_request_duration_seconds`、`litellm_upstream_duration_seconds`、`litellm_ttft_seconds`、`litellm_gateway_overhead_seconds`、`litellm_tokens_total{direction}`、`litellm_spend_total`、`litellm_cache_hits_total`、`litellm_deployment_state`、`litellm_fallbacks_total`、`litellm_affinity_hits_total`、`litellm_bridge_lossy_total{bridge,field}`、`litellm_request_control_rejected_total{control}`、`litellm_continuity_provenance_invalid_total`；标签折叠规则（非白名单组织私有资源标签折叠为 `org_private`，`org` 标签非白名单为 `other`）
- [x] **Step 1: 写失败测试**：`metrics::private_resources_fold_to_org_private`；`no_tenant_labels_by_default`（registry 文本中不出现 team/key/request_id）；`spans::request_admission_attempt_provider_nesting`（`SpanCapture`：`request` 下有 `admission` 与 `router.attempt{attempt_index}`，后者下有 `provider.call`，字段含 `gen_ai.operation.name`、`gen_ai.provider.name`、`gen_ai.request.model`）；`bridge_lossy_counter_increments`。
- [x] **Step 2–4**：确认失败 → 实现 → CP（过滤 `infra_telemetry::metrics app::inference::spans`）。 - [ ] **Step 5: Commit**：`feat(telemetry): record request and routing metrics and spans`。

### Task 29: 官方 Node SDK 契约框架与网关错误契约（§11 协议一致性，D24）

**Files:** Create: `tests/test_suite/sdk/{package.json, package-lock.json, cases/errors_openai.mjs, cases/errors_anthropic.mjs}`、`tests/test_suite/src/sdk.rs`；Test: `tests/test_suite/suite/sdk.rs`
**Interfaces:** `litellm_test_suite::sdk::{ensure_installed() -> Result<(), SupportError> /*npm ci，需 LITELLM_TEST_NETWORK*/, run_case(case: &str, base_url: &Url, key: &SecretValue, args: &serde_json::Value) -> Result<serde_json::Value, SupportError>}`（case 输出一行 JSON：SDK 解析出的错误类名、`status`、`error.type`、`error.code`、headers 中的 `retry-after-ms`）
- [x] **Step 1: 写失败测试**（`ServerProcess`，无上游）：`sdk::errors_openai_rate_limit_parsed`（SDK 抛 `RateLimitError`，读到 `retry-after-ms`）；`errors_openai_budget_402`；`errors_openai_auth_401`；`errors_anthropic_rate_limit_parsed`（`RateLimitError`，`error.type = rate_limit_error`）；`errors_anthropic_billing_402`；`errors_invalid_control_400_names_param`。
- [x] **Step 2–4**：确认失败 → 实现 → CP（过滤 `sdk::errors`）。 - [ ] **Step 5: Commit**：`test(sdk): pin official node sdks and verify gateway error contracts`。

### Task 30: 录制与回放基础设施（§11、adr_010 §3–§4，D2、D22、D23）

**前置**：Task 20、31 合入（共用 `infra-http/src/client.rs`、`xtask/src/{main.rs, lib.rs}`）。

**Files:** Create: `crates/infra-http/src/record.rs`、`xtask/src/replay.rs`（`replay-import`、`replay-scan`）、`tests/test_suite/src/replay.rs`；Modify: `crates/infra-http/src/{client.rs, lib.rs}`、`xtask/src/{main.rs, lib.rs}`、`tests/test_suite/src/lib.rs`；Test: `tests/test_suite/suite/{infra_http/record.rs, xtask/replay.rs, harness/replay.rs}`
**Interfaces:**
- Produces: `infra_http::record::{RecordConfig { dir }, ExchangeRecorder::{attach(&self, attempt: AttemptTag { request_id, attempt_index, deployment })}}`：写 `exchange-<attempt>.json`（出站 method/path/canonical body/已脱敏头）与 `exchange-<attempt>.frames`（每帧字节 + 相对到达偏移 µs）；xtask：`replay-import --batch <dir> --provider <p>`（替换账户/组织/项目 id 为占位符、写 adr_010 布局与 `manifest.toml` 骨架）、`replay-scan [--path tests/test_suite/fixtures/replay]`（secret 模式：`sk-`/`sk-ant-`/`AKIA`/`AIza`/JWT/高熵 ≥ 20 → 命中非零退出）；test-suite：`ReplayUpstream::start(sample: &Sample) -> ReplayUpstream { base_url }`（按 `(method, path, canonical body)` 匹配 F2，未匹配或未用完 → 测试失败；帧按序、时延压缩；`FaultProxy` 用 Task 5 的）、`Sample::load(path) -> Sample { request, exchanges, expect: Expect }`、`compare(expect, observed) -> Vec<Mismatch>`（F1–F10 中 P3 适用项，易变字段表按 adr_010 §4）
- [x] **Step 1: 写失败测试**：`infra_http::record::auth_headers_redacted_at_capture`（向 http_fixture 发带 `Authorization`、`x-api-key`、`?key=` 的请求 → 文件中均为 `<redacted>`）；`frames_recorded_with_offsets`；`xtask::replay::scan_flags_planted_key`（在 `dist/test_suite/<case>/` 下写入含 `sk-ant-` 的临时样本 → 非零退出）；`import_replaces_account_ids`；`harness::replay::unmatched_outbound_fails`、`unused_exchange_fails`（回放样本为 Task 30 自己经 `ExchangeRecorder` 对 http_fixture 录下的交换，不伪造 provider 字节）。
- [x] **Step 2–4**：确认失败 → 实现 → CP（过滤 `infra_http::record xtask::replay harness::replay`）；CP 自此包含 `xtask replay-scan`。 - [ ] **Step 5: Commit**：`feat(test): add exchange recording, redaction gate and replay harness`。

### Task 31: G3 k6 工具（adr_007 §4–§5、adr_022，D31）——轨 B

**前置**：无代码依赖（xtask 内自足）。本任务合入后 Task 30 才开始（共用 `xtask/src/{main.rs, lib.rs}`）。`bench-upstream` 只用于基准，永不作为功能测试的 provider（P-17）；冒烟 `g3_k6_smoke` 移到 Task 26（需要已接线的 server 与 compat deployment）。

**Files:** Create: `xtask/src/{bench_upstream.rs, ttfb_probe.rs}`、`xtask/bench/g3_hot_account.js`；Modify: `xtask/{Cargo.toml (hdrhistogram 7、hyper client，P-10), src/main.rs, src/lib.rs}`、根 `Cargo.toml`（workspace 依赖 `hdrhistogram`）、`suite/main.rs`；Test: `tests/test_suite/suite/bench_g3.rs`
**Interfaces:** `xtask bench-upstream --addr <a>`（adr_007 §4 固定行为：非流式 50 ms + 128 输出 tokens + 完整 usage + `x-bench-upstream-us`；流式首事件 30 ms、其后 31 个间隔 5 ms、usage chunk、`[DONE]`）；`xtask ttfb-probe --gateway <url> --direct <url> --rate 20 --duration 600s --out <file>`（hyper + HdrHistogram 3 位）；k6 脚本：`constant-arrival-rate`，150 req/s 打热点组织（adr_007 G3），网关侧 deployment 为一个 compat spec 指向 `bench-upstream`；报告写 `docs/bench/2026-p3-g3-k6.md` 模板（Q50、Q99、`H_adm`、`H_set`、`Ceil_call`、3 次运行、`environment`、k6 版本）
- [x] **Step 1: 写失败测试**：`bench_g3::bench_upstream_matches_adr_007_shape`（测的是基准工具本身：流式 32 个内容事件 + usage + `[DONE]`，首事件 ≥ 30 ms；非流式 ≥ 50 ms 且带 `x-bench-upstream-us`）；`ttfb_probe_records_histogram`（对 `bench-upstream` 直连 2 s → 输出含 p50/p99 的文件）。
- [x] **Step 2–4**：确认失败 → 实现 → CP（过滤 `bench_g3`）。 - [ ] **Step 5: Commit**：`feat(xtask): add g3 k6 harness, bench upstream and ttfb probe`。

---

# Part B — 依赖真实上游（凭证、录制或环境）

每个 Part B 任务：缺依赖时用例在 `local` 记 skipped（`dist/test_suite/skipped.tsv`），在 `release`/`record` 失败；对应附录行保持"实现中"。录制样本一律经 Task 33 流程入库，经 `xtask replay-scan` 门禁。

### Task 32: ollama 原生适配器与首个端到端路径；模型发现与主动探活任务（D3、D13、D35、D36，§8.4.2.4、§8.16）

**依赖：本机 ollama 安装与模型（用户提供）；无付费凭证。**

**Files:** Create: `crates/infra-providers-native/src/ollama.rs`、`crates/app/src/jobs/{discovery.rs, probe.rs}`；Modify: `crates/infra-providers-native/src/lib.rs`（Task 1 已建）、`crates/app/src/jobs/mod.rs`、`crates/server/src/{providers.rs, startup.rs}`（`DiscoveryRepo` 已在 Task 9，P-7）；Test: `tests/test_suite/suite/{infra_providers/ollama.rs, app/jobs_p3.rs, e2e/ollama.rs}`
**Interfaces:** `OllamaAdapter` 实现 `ChatProvider`（`/api/chat`）、`CompletionProvider`（`/api/generate`）、`EmbeddingsProvider`（`/api/embed`）、`ModelListingProvider`（`/api/tags`）、`CostBoundProvider`（tokenizer `cl100k_base` + 上下文容量，矩阵 Task 10）；usage = `prompt_eval_count`/`eval_count`；`ModelDiscovery as Job`（`"model_discovery"`、`Every(1h)`、admin_only、按凭证去重）、`ActiveProbe as Job`（`"active_probe"`、按 group `probe_interval`，D36）
- [x] **Step 1: 写失败测试**（`LITELLM_TEST_OLLAMA_*`）：`infra_providers::ollama::chat_non_stream_and_stream_live`；`ndjson_usage_maps_to_usage`；`embeddings_live`；`e2e::ollama::chat_through_gateway_settles_authoritative`（ServerProcess → spend_events 一行、basis `Authoritative`、usage 等于上游计数）；`stream_disconnect_partial_evidence_live`；`count_tokens_estimated_header`；`jobs_p3::discovery_writes_discovered_models`（ollama `/api/tags` → 行出现，`/v1/models` 通配展开含之）；`probe_bills_system_team`（探活一次 → `spend_events.origin = system`、team = `platform-system`）；`generate_tc_live`（D14：ollama 的 tc）；自 Part A 移入的真实流式用例（P-17）：`e2e::ollama::hedge_loser_cancelled_and_settled_partial_live`（D39：group `fastest_response { max_parallel: 2 }`、两个 ollama deployment → 两个 operation，落败者取消上游并以 `PartialEvidence` 结算）、`sigterm_drains_inflight_stream_live`（在途流在 `shutdown_grace` 内完成并结算）、`fault_proxy_cut_after_commit_live`（FaultProxy 在第 3 帧后断开真实 ollama 流 → 按协议错误结束、`PartialEvidence`）。
- [x] **Step 2–4**：确认失败 → 实现 → CP（过滤 `infra_providers::ollama e2e::ollama app::jobs_p3`）。 - [ ] **Step 5: Commit**：`feat(providers): add the ollama adapter, model discovery and active probing`。

### Task 33: 录制批次流程（§11、adr_010 §3）

**依赖：每个 provider 的专用凭证、`LITELLM_TEST_NETWORK=1`、录制审阅人（用户提供）。**

**Files:** Create: `tests/test_suite/fixtures/replay/README.md`（批次流程：窗口、静默期、`manifest.toml` 字段、O2 导出放置、审阅签字）、`tests/test_suite/suite/e2e/record_plan.rs`（record 模式下按 adr_010 §2 的格与最少数驱动 live 用例的清单）
- [ ] **Step 1**：`record_plan::cells_cover_minimums`（本地可测：由附录 A.1 15 行 × P3 端点 × 模式计算 `N_min` 下限并与 `record_plan` 清单比对，缺格即失败）。
- [ ] **Step 2**：每批：`LITELLM_TEST_MODE=record cargo test … e2e::recorded::<provider>` → `xtask replay-import` → 审阅 `expect.toml` → `xtask replay-scan` → 提交 `test(fixtures): record <provider> batch <id>`。
- [ ] **Step 3**：≥ 72 小时后用户放入 O2 导出，`manifest.toml` 补对账记录（adr_010 §5 阈值），提交。**[协调方按推荐裁定 2026-12-06：ruling 127]** live 欠账 id：`xtask::replay_gate::every_recorded_batch_is_reconciled_with_the_providers_own_export`（`docs/parity/live_debts.toml`，G17，lane closure-tests）。

### Task 34: openai 与 azure（OpenAI）适配器（§7.3.8 #1–2，`infra-providers-openai`）

**依赖：openai、azure 凭证与录制（用户提供）。**

**Files:** Create: `crates/infra-providers-openai/src/{chat.rs, completions.rs, responses.rs, embeddings.rs, azure.rs}`；Modify: `crates/infra-providers-openai/src/lib.rs`（Task 1 已建）、`crates/server/src/providers.rs`；Test: `tests/test_suite/suite/infra_providers/openai.rs`、`e2e/recorded/openai.rs`、`azure.rs`
**Interfaces:** `OpenAiAdapter`、`AzureOpenAiAdapter`（deployment URL + `api-version`，`client_api_versions` 白名单 A.3.13.4；api-key 与 Azure AD 两种凭证，经 `infra-cloud-auth`）：`ChatProvider`、`CompletionProvider`（tc，D14）、`ResponsesProvider`（`store=false` 与 `include: ["reasoning.encrypted_content"]`，§8.4）、`EmbeddingsProvider`、`CostBoundProvider`、`ModelListingProvider`；o 系列/GPT-5 参数规则移植 `REF/litellm/llms/openai/chat/{o_series,gpt_reasoning}_transformation.py` 的行为（不移植代码）；`service_tier` 写 `Usage.service_tier`（Phase 0 终审 M3 的 P3 样板部分）
- [x] **Step 1: 写失败测试**：请求方向（Part A 风格，现在可跑）：`openai::o_series_renames_max_tokens`、`responses_forces_store_false_and_encrypted_include`、`azure_url_and_api_version`；录制回放：`e2e::recorded::openai::*`（adr_010 §2 每格样本，F1–F10 全过）、`service_tier_flex_priced`、`error_samples_401_400_404_context`。
- [x] **Step 2–4**：确认失败 → 实现 → CP（过滤 `infra_providers::openai e2e::recorded::openai e2e::recorded::azure`）。 - [ ] **Step 5: Commit**：`feat(providers): add openai and azure openai adapters`。

### Task 35: anthropic 适配器（§7.3.8 #4，`infra-providers-anthropic`）

**依赖：anthropic 凭证与录制（用户提供）。**

**Files:** Create: `crates/infra-providers-anthropic/src/{messages.rs, chat.rs, count_tokens.rs}`（移植 `REF/litellm-rust/crates/llms/src/anthropic/`）；Modify: `crates/infra-providers-anthropic/src/lib.rs`（Task 1 已建）、`crates/server/src/providers.rs`；Test: `suite/infra_providers/anthropic.rs`、`e2e/recorded/anthropic.rs`
**Interfaces:** `AnthropicAdapter`：`MessagesProvider`、`ChatProvider`（适配器内转换，A.1）、`CountTokensProvider`（免费，矩阵 Task 10）、`CostBoundProvider`；`anthropic-beta` 头只转发引导配置白名单；thinking `signature` 原样回传同族；cache_control 5m/1h 写入计量。
- [x] **Step 1: 写失败测试**：请求方向：`anthropic::beta_header_whitelist`、`chat_native_maps_system_and_tools`；录制：`e2e::recorded::anthropic::*`、`cache_write_1h_and_read_meters`、`thinking_signature_roundtrip_same_family`、`overload_before_commit_retried`（仅当机会录制存在；不存在时经 `litellm_test_suite::live` 向 `dist/test_suite/skipped.tsv` 写一行 `<test>\tmissing: no opportunistic sample (adr_010 §2)` 并返回——**从不静默通过**，P-17；adr_010 §2 机会项最少为 0，因此 `release` 模式下该行不导致失败，但必须出现在发布报告的跳过清单中）。
- [x] **Step 2–5**：确认失败 → 实现 → CP（过滤 `infra_providers::anthropic e2e::recorded::anthropic`）→ Commit `feat(providers): add the anthropic adapter`。

### Task 36: bedrock 适配器（§7.3.8 #5，`infra-providers-aws`）

**依赖：bedrock（AWS）凭证与录制（用户提供）。**

**Files:** Create: `crates/infra-providers-aws/src/{converse.rs, invoke.rs, count_tokens.rs}`（移植 `REF/litellm-rust/crates/llms/src/bedrock/`）；Modify: `crates/infra-providers-aws/src/lib.rs`（Task 1 已建）、`crates/server/src/providers.rs`；Test: `suite/infra_providers/bedrock.rs`、`e2e/recorded/bedrock.rs`
**Interfaces:** `BedrockAdapter`：`ChatProvider`（Converse，`cachePoint` ↔ `cache_control`）、`MessagesProvider`（Invoke Claude）、`CountTokensProvider`、`CostBoundProvider`；SigV4 经 `infra-cloud-auth`；AWS event-stream 经 util framer；runtime endpoint 覆盖（D23）。
- [x] **Step 1**：请求方向：`bedrock::converse_maps_cache_point`、`sigv4_signs_overridden_endpoint`；录制：`e2e::recorded::bedrock::*`、`claude_thinking_continues_on_bedrock`（与 Task 41 共用样本）。
- [x] **Step 2–5**：确认失败 → 实现 → CP → Commit `feat(providers): add the bedrock adapter`。

### Task 37: vertex_ai 与 gemini 适配器（§7.3.8 #6–7，`infra-providers-google`）

**依赖：vertex_ai（GCP 服务账号）与 gemini 凭证、录制（用户提供）。**

**Files:** Create: `crates/infra-providers-google/src/{gemini.rs, vertex.rs, embeddings.rs}`；Modify: `crates/infra-providers-google/src/lib.rs`（Task 1 已建）、`crates/server/src/providers.rs`；Test: `suite/infra_providers/google.rs`、`e2e/recorded/{vertex,gemini}.rs`
**Interfaces:** 共享 Gemini 转换 `gemini::{to_generate_content(chat::Request) , from_response(…)}`（R2：Gemini 适配器实现 chat）；`VertexAdapter`（chat、messages（Claude，按 publisher 分派）、embeddings、countTokens）、`GeminiAdapter`（chat、embeddings）；`thoughtSignature` 只同族回传。
- [x] **Step 1**：请求方向：`google::chat_to_generate_content_roles_and_tools`、`vertex_claude_publisher_path`；录制：`e2e::recorded::{vertex,gemini}::*`、`grounding_server_tool_counted`。
- [x] **Step 2–5**：确认失败 → 实现 → CP → Commit `feat(providers): add vertex ai and gemini adapters`。

### Task 38: azure_ai 与 cohere 适配器（§7.3.8 #3、#9）

**依赖：azure_ai、cohere 凭证与录制（用户提供）。**

**Files:** Create: `crates/infra-providers-native/src/cohere.rs`；Modify: `crates/infra-providers-azure-ai/src/lib.rs`、`crates/infra-providers-native/src/lib.rs`（均由 Task 1 建）、`crates/server/src/providers.rs`；Test: `suite/infra_providers/{azure_ai,cohere}.rs`、`e2e/recorded/{azure_ai,cohere}.rs`
**Interfaces:** `AzureAiAdapter`（按模型选 OpenAI 形 chat / Anthropic 形 messages）；`CohereAdapter`（v2 chat，citations → annotations，`billed_units` 计量；embeddings `max_batch = 96`）。
- [x] **Step 1**：请求方向：`azure_ai::claude_models_use_messages_shape`、`cohere::v2_tool_results`；录制：各 `e2e::recorded::*`、`cohere_embeddings_split_at_96`。
- [x] **Step 2–5**：确认失败 → 实现 → CP → Commit `feat(providers): add azure ai and cohere adapters`。

### Task 39: compat 样板组：mistral、deepseek、xai、groq、fireworks_ai、together_ai（§7.3.8 #8、#10–14，§7.4.4，D13）

**依赖：上述 6 个 provider 凭证与录制（用户提供）。**

**Files:** Modify: `crates/infra-providers-compat/src/{adapter.rs, quirks/{mistral,deepseek,xai,groq,fireworks_ai,together_ai}.rs}`（Task 11b 已建；本任务补响应方向）；Test: `e2e/recorded/compat/*.rs`
**Interfaces:** 6 个钩子的 `rewrite_response`/`rewrite_chunk`/`classify_error`/`usage_extras`（deepseek cache hit/miss 计量、xai reasoning tokens 折叠与 finish_reason 修正、groq fake stream 还原等）；请求方向、`CompatAdapter` 与内置 spec 已在 Task 11b（P-1）。
- [x] **Step 1**：录制：`e2e::recorded::compat::<p>::*`（含 fireworks/together 的 tc、xai 的 resp、deepseek 的 msg，D14）；每个响应改写点一个录制用例。
- [x] **Step 2–5**：确认失败 → 实现 → CP → Commit `feat(providers): add response-side quirks of the compat providers`。

### Task 40: 18 个桥接器的响应与流方向（§7.5.3、§7.5.5，D18）

**依赖：Task 34–39 的录制（目标协议 chat/messages/responses 的上游样本）。**

**Files:** Modify: `crates/app/src/bridge/b*.rs`（响应与流方向）；Test: `tests/test_suite/suite/app/bridge/recorded.rs`、`e2e/recorded/bridges.rs`
**Interfaces:** 每个桥接器补 `response(dst: DstResp, cx) -> (SrcResp, LossyReport)`、`stream(dst: impl Stream<DstEvent>, cx) -> impl Stream<SrcEvent>`；tool call id 规范化并在响应中还原（§7.1）。
- [x] **Step 1: 写失败测试**：`bridge::recorded::<bridge>_<row>`（有损字段表每行至少一条录制；断言映射、`litellm_bridge_lossy_total` 计数、R5 reject/drop）；`stream_reasoning_maps_across`（`reasoning_content` ↔ `thinking_delta` ↔ `reasoning` item）；`e2e::recorded::bridges::two_successes_per_bridge_and_mode`（adr_010 §2 bridges 集合）。
- [x] **Step 2–5**：确认失败 → 实现 → CP（过滤 `app::bridge::recorded e2e::recorded::bridges`）→ Commit `feat(bridge): add response and stream directions for all bridges`。

### Task 41: 录制端到端：路由、连续性与亲和（§11 对应行）

**依赖：openai（加密 reasoning）、anthropic + bedrock（thinking 同族）、任一 provider 的 cache_read 录制。**

**Files:** Test: `tests/test_suite/suite/e2e/recorded/routing.rs`
- [x] **Step 1: 写失败测试**：`codex_store_false_encrypted_reasoning_returns_to_origin`（§11：原 deployment 熔断时按 `strip`/`fail` 执行，不出现 `invalid_encrypted_content`）；`claude_thinking_continues_on_bedrock`；`affinity_keeps_cache_read`（同会话命中同 deployment，第二轮 `cache_read_tokens > 0`）；`fallback_patterns_per_adr_010`（重试同 deployment、下一组、context_window_fallbacks、content_policy_fallbacks、全组冷却、通配捕获各 1，经 OpenAI 与 Anthropic 两种客户端协议）。
- [x] **Step 2–4**：确认失败 → 修复发现的缺陷 → CP（过滤 `e2e::recorded::routing`）。 - [ ] **Step 5: Commit**：`test(e2e): verify routing, continuity and affinity on recordings`。

### Task 42: 录制端到端：流式、缓存与批次（§11 对应行）

**依赖：Task 34–39 的流式与 embeddings 录制；续写用例另需支持预填的目标（anthropic、bedrock Claude、mistral 或 deepseek）的续写交换录制（录制批次中以同一已写出文本作预填录下，Task 33 流程）。**

**Files:** Test: `tests/test_suite/suite/e2e/recorded/{streaming.rs, cache.rs, embeddings.rs}`
- [x] **Step 1: 写失败测试**：`pre_commit_overload_falls_back`（机会样本存在时）；`pre_commit_cut_retries`（FaultProxy 在录制流首个内容帧前断）；`post_commit_cut_ends_per_protocol`（三协议）；`hedge_loser_settles_partial_recorded`（D39，录制版）；`mid_stream_continuation_chat_is_seamless`（P-18：group 开启续写，FaultProxy 在录制的 chat 流第 k 个内容帧后断开 → 续写在支持预填的 deployment（anthropic/bedrock Claude 或 mistral/deepseek `prefix`）上以录制的续写交换完成；客户端拼接文本 = 首段 + 续写去回显/去重发空白、只有一个 role delta、一个 `[DONE]`；账本两个 operation：首个 `PartialEvidence`、续写 `Authoritative`；include_usage 时最终 usage = 两者之和）、`mid_stream_continuation_messages_is_seamless`（messages 客户端协议同上，单一 `message_stop`）、`mid_stream_continuation_disabled_ends_with_error`（group 未开启 → 原提交点规则）；`stream_usage_not_requested_is_stripped_but_billed`（§11：账本有上游真实 usage，客户端无 usage chunk）；`stream_truncation_samples_partial_evidence`（adr_010 §2 两种截断）；`two_requests_same_cache_entry_settle_zero`；`embeddings_max_batch_1_is_2_plus_1_txns`（deployment 配置 `params.embeddings_max_batch = 1`（D45）、3 条输入、3 个不同的录制子批 → PG 事务恰为准入 1 + dispatch 1 + 结算 1，结果按输入顺序；2048 规模的事务结构由 Task 23 `fan_out_plan_2048_parts_one_admission` 证明，录制不重复使用同一样本凑数，adr_010 §2）；`embeddings_sub_batch_failure_fails_whole_and_bills_successes`（第二子批以 FaultProxy 复位）。
- [x] **Step 2–5**：确认失败 → 修复 → CP（过滤 `e2e::recorded::streaming e2e::recorded::cache e2e::recorded::embeddings`）→ Commit `test(e2e): verify streaming, cache and batching on recordings`。

### Task 43: SDK 流式契约（§11，D24）

**依赖：Task 34、35 的流式录制（或 Task 32 的 ollama live 作为 chat 流的替代上游）。**

**Files:** Create: `tests/test_suite/sdk/cases/{stream_openai.mjs, stream_anthropic.mjs}`；Test: `tests/test_suite/suite/sdk.rs`（追加）
- [x] **Step 1: 写失败测试**：`sdk::stream_openai_parses_chunks_and_usage`；`stream_post_commit_error_openai`（SDK 在迭代中抛错，未见 `[DONE]`）；`stream_anthropic_parses_events`；`stream_post_commit_error_anthropic`（SDK 收到 `error` 事件）；`cancel_mid_stream_settles_partial`。
- [x] **Step 2–5**：确认失败 → 修复 → CP（过滤 `sdk::stream`）→ Commit `test(sdk): verify streaming contracts with official sdks`。

### Task 44: G3 正式测量（adr_007 §5、adr_022）

**依赖：adr_007 §2 基准环境与 k6（用户提供）；首个端到端路径 = Task 26 的 server + Task 11b 的 compat spec deployment 指向 Task 31 的 `bench-upstream`（P-1、P-17）。**

**Files:** Create: `docs/bench/2026-p3-g3-k6.md`
- [ ] **Step 1**：按 adr_007 §5 运行协议（重建库、种子数据、校准、120 s 预热、600 s 采样、再校准，3 次新状态）。
- [ ] **Step 2**：计算 `Q50 ≤ Ceil_call,50 + 2·(H_adm + H_set)`、`Q99 ≤ Ceil_call,99 + 8·(H_adm + H_set)`；任一不满足 → 按 adr_007 §7 处理并向用户报告（阻塞 P3 退出与切换）。
- [ ] **Step 3: Commit**：`docs(bench): record the g3 k6 latency measurement`。

---

# 收尾

### Task 45: ADR 写入与设计、路线图、附录回写（§14，设计 ADR-001/002/008/015/016/017/018/024/036/037）——**已完成**（首轮 `49d9ab411f`、`02a88619c7`、`deea2897f1`、`f2aa4dfef7`，裁定 E-T45-1；Part B 回写补记见 E-T45-2，Step 2 的 `xtask zero-python` 退出码未复跑，见 E-T45-2 ④）

**Files:**
- Create: `docs/adrs/adr_023_direct_async_provider_traits.md`（ADR-001）、`adr_024_protocol_families_and_explicit_bridges.md`（002）、`adr_025_compile_time_plugins.md`（008）、`adr_026_cache_separate_from_responses.md`（015）、`adr_027_single_hop_bridges.md`（016）、`adr_028_candidate_selection_order.md`（017）、`adr_029_streaming_commit_point.md`（018）、`adr_030_continuity_domains_and_sealed_provenance.md`（024）、`adr_031_request_controls_namespace.md`（036）、`adr_032_declarative_provider_specs.md`（037）
- Modify: 设计文档：§14 两套编号映射补 10 条；§5.2 ports 表加 `provider`、`cache`、`health`、`plugin`、`continuity`、`telemetry`、`PricingRepo`、`DiscoveryRepo`；§7.3.8 家族修正（D13）与能力矩阵（D30，Task 10 已写）；§8.3 亲和并发读取（D21）与**提交点规则修订**（P-18、D46：开启 `mid_stream_continuation` 的 group 在提交点后上游失败时可以 assistant 预填在另一 deployment 续写，资格、候选、计费、协议范围与拼接规则按 D46；标 [用户决定]）；§8.5 续写拼接的响应不写缓存；§7.2 `Capabilities.assistant_prefill`；§6.3 `RoutingPolicy.mid_stream_continuation`；§8.16 PTU 族（D6）、`price_backfill`、`model_discovery`、`active_probe`、上游模型信息刷新推迟 P5（D35）；§8.18.1 `PipelineServices.billing` 由 `AdmissionService` 承担（D4）；§9 新表与列（D26）；§5.1/§11 不建 `test-support`（"router/bridge 的纯入口是 `app` 的 pub API；确有非 pub 访问需求时再建"，P-12）；§11 D2、D22–D24，以及 D20 的窄例外（"没有事务语义、且本阶段没有生产实现的 port 可在 test-suite 中实现"，含 `RandomDraw`，P-13、D43）；§7.4.7 `embeddings_max_batch` 收窄项（D45）；§8.13/§8.15 来源编码使用 `SubkeyPurpose::SourceEncoding`（D38 与设计一致，只补交叉引用）；§6.4 `EndpointFamily::Provisioned`；附录 A.1 15 行按"原生端点 ∩ Call 端点"的状态与凭证就绪（D14）、A.2 g01/g03/g49 三行（D15、D34）、A.3.3.1 七行改"已验收"与 D-T4（D7）、A.3.4、A.3.6（D16；continuation_prefill 行归 P3、Task 22b/42 用例 id，备注"先试同组其余 deployment 再走 fallback 链，与参考仅走 fallback 的差异"；Responses 客户端协议部分归 P4）、A.3.13（D17）；§11"post_call/on_stream_chunk 拒绝"行保持"实现中"至 P8
- Modify: 路线图：P3 节（D1 两层退出、执行期裁定摘要、P3 入口改为 Part B 入口、P3 退出中 A.1 范围按 D14 收窄）、**P4 节入口**（"P3 退出"改为"P3 核心退出；依赖录制的 P4 验收另需 P3 退出"，P-16）、后台任务归属 P3 行（D35）；本计划"执行期裁定"
- [x] **Step 1**：写 10 篇 ADR（格式按 `docs/adrs/AGENTS.md`）与回写。
- [x] **Step 2**：`ls docs/adrs` 列出 adr_023–adr_032；`xtask zero-python` 退出码 0。
- [x] **Step 3: Commit**：`docs(adr): record p3 provider, routing and pipeline decisions`。

### Task 46: 阶段收尾验证——**未完成**（Step 1 至 6 需要编译、xtask 与 live 环境，本轮只做文档，见 E-T46-1）

**Files:** 无新增；只在验证失败时修改相应源文件（提交正文说明原因）。
- [ ] **Step 1**：`cargo fmt --all -- --check && cargo clippy --profile release-fast --workspace --all-targets -- -D warnings`（报错一次读完、统一修复后只重跑一次）。
- [ ] **Step 2**：`xtask sqlx-prepare --check`、`xtask replay-scan`、`xtask zero-python`、`xtask deps` → 均 0。
- [ ] **Step 3**：`cargo build --profile release-fast --all-features` → 无 warning。
- [ ] **Step 4（核心退出）**：`cargo test --profile release-fast --test test_suite` → 0 failed、0 ignored；`dist/test_suite/skipped.tsv` 只含 Part B 与 P1/P2 遗留 live 组，逐条列入提交正文。
- [ ] **Step 5**：`cargo llvm-cov --profile release-fast -p litellm-test-suite --test test_suite --summary-only`（`LLVM_PROFILE_FILE` 指向 `target/`，E-T25-1 工具改进）：`crates/domain/src` 100%；`crates/app/src/{admission,billing,router}` 100%；`crates/app/src` 其余 ≥ 90%。
- [ ] **Step 6（P3 退出，D1）**：凭证、录制与环境到位时 `LITELLM_TEST_MODE=release cargo test … e2e:: sdk:: infra_providers::` → passed，且 `docs/bench/2026-p3-g3-k6.md` 结论为通过；否则保持"实现中"并列出缺失变量。
- [ ] **Step 7: Commit（仅当 Step 1–6 引起修改时）**：`chore(p3): fix findings from p3 gate run`（正文写明本任务全量编译次数）。

---

## 设计 ↔ 计划对照表

正向（设计条目 → 本计划任务）。只列 P3 负责的部分。

| 设计条目 | P3 负责的内容 | 任务 | 其他阶段 |
|---|---|---|---|
| §3 约束 | release-fast、唯一入口、DDL SSOT、`query!`、lints、零 Python | Global Constraints、9、46 | — |
| §4.1 排空 | SIGTERM 停止接收与关停态（26）、在途真实流排空并结算（32）；`/health/drain` | 25、26、32 | — |
| §4.2 第 1 步 | 认证、固定配置版本、解析控制参数 | 21、8 | — |
| §4.2 第 1a 步 | `gate` 接入请求路径 | 21 | — |
| §4.2 第 2 步 | 解析模型（含通配）、授权、冻结、取图上限配置 | 7、21、26 | 历史展开 P4；附属计划 P8/P9 |
| §4.2 第 3–6 步 | Redis 准入 + 亲和并发、路由、PG 准入、缓存查找、dispatch | 16、19、21 | 5a 附属 P8/P9 |
| §4.2 第 7–9 步 | post_call、结算、提交后成功 | 18、21、22 | — |
| §4.2 第 10 步 | 限流结算与释放（P2）、缓存写入 | 19、21 | 请求日志 P10 |
| §4.3 | `x-request-id`、`client_request_id`、traceparent、统一响应头、限流头、Retry-After/retry-after-ms | 24、25 | — |
| §5.1 | 新 crate（不建 test-support，P-12） | 1、45 | 其余 crate 随阶段 |
| §5.2 | 依赖白名单、新 port（provider、models、cache、health、continuity、plugin、telemetry、`RandomDraw`、`TeamDekRepo`、`PricingRepo`） | 1、5、9、14、15、16、17、18、19、21、27、45 | — |
| §5.3 | 大请求体单次反序列化、`spawn_blocking` 阈值 | 3、26 | — |
| §6.3 | fallback 目标重新授权、通配解析 ④⑤ | 7、16 | 访问组 P10 |
| §6.4（P3 部分） | `Provisioned` 族、`service_tier` 样板设置 | 2、34 | 其余 P5 |
| §6.5 | `AppError` 与协议映射表 | 24 | — |
| §7.1 | 协议族、`unsupported_params`、`x-litellm-dropped-params` | 3、4、5、12 | — |
| §7.2 | provider 端口、Call/timeouts、count_tokens、embeddings 分批、CostBoundProvider、usage 来源 | 5、23 | — |
| §7.3.2 / §7.3.8 | 15 个样板（家族以 A.1 为准，D13） | 10、11b、32、34–39、45 | 其余 P5 |
| §7.4.1–§7.4.5、§7.4.7 | spec schema、校验、hash、钩子、结算契约与上界、deployment 覆盖（含 D45 收窄） | 11、11b、39 | §7.4.6 P5 |
| §7.5.1–§7.5.3、§7.5.5 | R1–R5、18 个桥接器、有损表、测试 | 12、13、40 | §7.5.4 P4 |
| §8.2（P3 部分） | `fail_open` 接线、存活实例数、优先级头、准入失败 HTTP 化、lease_ttl 校验 | 21、24、26 | — |
| §8.3 | 策略、过滤器、候选顺序、连续性域、亲和、重试、cooldown 共享、全组不可用、K8s、通配熔断键、主动探活、fallback、截止时间、流式提交点；提交点后中途续写（§8.3 修订，P-18） | 6、7、15、16、20、22、22b、32、42 | 优先级排队与预算路由 P9 |
| §8.4 | CallPipeline、客户端断开、流式 usage、取图上限、Codex 加密 reasoning、embeddings/count_tokens | 21、22、23、34 | 其余端点族 P4 |
| §8.4.1 | 独立命名空间、强类型、放行规则、冻结点、审计、BYOK | 8、21 | 13.5 P8/P9 |
| §8.4.2 | 通配模型、允许范围、未知模型上界、补价、发现、`/v1/models` | 7、9、21、25、27、32 | 管理 API P10 |
| §8.5 | L1/L2 精确缓存、team DEK、逐次授权、零费用命中 | 14、19 | 语义/对象 P9 |
| §8.6 | `Plugin` port、PluginChain 语义（§11 拒绝行保持实现中，P-13） | 18 | 内置驱动与 §11 行验收 P8 |
| §8.9（P3 部分） | `Metrics` port 与注册表（21）；指标名、折叠与 span（28） | 21、28 | 映射与端点 P8 |
| §8.14.1 | K8s Service endpoint 连接层 | 20 | 管理 API P10 |
| §8.13 子密钥 / §8.15（来源编码） | AEAD 来源编码，密钥 `SubkeyPurpose::SourceEncoding` | 17 | Responses 存储 P4 |
| §8.16 P3 行 | 模型发现、主动探活、补价重算；上游模型信息刷新（D35 推迟） | 27、32 | P5 |
| §8.18.1（Call 部分） | `PipelineServices`、`CallEndpoint` | 21 | 其余形态 P4 |
| §8.23.13（event_logging） | `/api/event_logging/batch` | 25 | 其余 P9 |
| §9 | Task 9 DDL | 9 | — |
| §10 / adr_007 G3 | k6 工具（31）、本地冒烟（26）与正式测量（44） | 26、31、44 | P12 全量门槛 |
| §11 路由/流式/缓存/桥接行 | 见"P3 退出条件 → 测试"；测试数据规则 D2；FaultProxy（5） | 5、16、19、21–24、29、32、40–43 | — |
| §12 | protocol、providers、inference、cache-memory | 1、3–5、11、11b、14、21–23、32–39 | 其余 P5 |
| §14 | 设计 ADR-001/002/008/015/016/017/018/024/036/037 | 45 | — |
| §17 | 费用上界能力矩阵（样板） | 10 | 各家族 P5 |
| A.1（15 个样板） | A.1 原生端点 ∩ Call 端点（D14，含 fireworks/together tc、xai resp、ollama/openai/azure tc） | 11b、32、34–39 | 其余端点 P4/P5 |
| A.2-g01 | chat、completions、embeddings 及别名；`/queue` 不适用 | 25 | moderations/rerank P4 |
| A.2-g03 | messages、count_tokens、event_logging | 25 | — |
| A.2-g49 | `/health/backlog`、`/health/drain`、`/health/shared-status` | 25 | 其余 P8/P10 |
| A.3.3.1 | D-W1、D-T1、D-R1、D-H1、D-H2、D-B2、D-PTU1 HTTP 验收；D-T5 新增 | 24、45 | D-P4 P6；D-BT1/2 P4；D-S1 P9 |
| A.3.4 | local、redis（含 cluster、batch） | 14 | 语义/对象 P9 |
| A.3.6 | 基础路由（D16）；continuation_prefill（P-18、D46） | 6、7、16、20、22b、42 | 智能路由与预算路由 P9；responses_api_deployment 与 Responses 续写 P4 |
| A.3.13 | 13.1–13.4、13.6–13.9（D17） | 8、21 | 13.5 P8/P9 |
| 路线图"P2 转来的准入接线" | fail_open + 存活实例数、max_tokens、priority 头、AdmissionFailure→HTTP、lease_ttl 校验 | 26、21、24、26 | — |
| 路线图 PTU 统计族（E-T24-1） | `Provisioned` | 2、45 | — |
| P2 E-FR-1 ⑩ S2、N2 | 唯一账本入口、infra IdGen | 2 | S3 P10、S4 已接受 |
| 路线图 Review Focus（Lua 对照） | HealthStore Lua 与 domain 表驱动对照；压力键复用 P2 `pressure_key` | 15 | — |
| 预检扫描裁定 P-1–P-18 | 见"预检裁定（执行前）" | 各 P 行所列任务 | — |
| P6 跨计划裁定 P-19–P-25（P6 预检 X1–X13） | keyless `Principal`、认证 trait、`RequestContext`、凭证/IP 提取由 P6 T9′ 单一提供；`AuthError` 三变体映射；共享文件与门 | 4、5、6、21、24、25、26、执行顺序 | P6 T9′、T15、T29、T30、T31 |
| P3 Part B 实现期回写（E-T45-2）、E-T32-2 | `ClientHeaders`、凭证与宿主身份、令牌固定主机、客户端媒体门、count_tokens 原生集合、hook 契约补充、Bedrock 事件流上限、桥接器响应与流方向规则、探活失败结算；A.1 九行状态 | 32、34–40、45 | 其余 P4、P5 |

反向（任务 → 设计条目）：

| 任务 | 来源 |
|---|---|
| 1 | §5.1、§5.2、§12 |
| 2 | E-FR-1 S2/N2、E-T24-1、§8.16、§11（IdGen） |
| 3、4 | §7.1、§12 protocol |
| 5 | §7.2、ADR-001、§8.14、§11（故障注入，P-2） |
| 6、7 | §8.3、§6.3、§8.4.2.2、ADR-017、A.3.6、P-3 |
| 8 | §8.4.1、A.3.13、ADR-036 |
| 9 | §6.3、§7.4.3、§8.4.2（含发现表读写端口，P-7）、§8.5、§8.14.1（`K8sEndpoint`）、§9 |
| 10 | §17、§8.2 |
| 11 | §7.4、ADR-037 |
| 11b | §7.3.8、§7.4.3（内置 spec 与目录固定）、§7.4.4、A.1（compat 6 行）、P-1 |
| 12、13 | §7.5、ADR-002/016 |
| 14 | §8.5、A.3.4、§12 cache-memory |
| 15 | §8.3、P2 D39 |
| 16 | §8.3、§6.3、ADR-017、D43 |
| 17 | §8.13、§8.15、ADR-024 |
| 18 | §8.6、ADR-008 |
| 19 | §8.5、ADR-015、§11 |
| 20 | §8.14.1 |
| 21–23 | §4.2、§8.4、§8.4.1、§7.2、§8.9（`Metrics` port）、ADR-018 |
| 22b | §8.3（经用户决定修订）、§8.5（续写不缓存）、§8.7.1（`PartialEvidence`）、A.3.6 continuation_prefill、P-18 |
| 24 | §6.5（含 `LicenseRequired` 行）、§4.3、A.3.3.1、E-T21-1、P-22 |
| 25 | A.2-g01/g03/g49、§4.3、§8.4.2.4、§8.23.13（凭证/IP 提取经 P6 T9′，P-22） |
| 26 | §4.1、§8.12、§8.16、E-T21-2/E-T21-6/E-T23-2 |
| 27 | §8.4.2.3、§8.16 |
| 28 | §8.9 |
| 29、43 | §11 协议一致性 |
| 30、33 | §11 录制、adr_010 |
| 31、44 | §10、adr_007、adr_022 |
| 32 | §7.3.8 #15、§8.4.2.4、§8.3 主动探活、§8.16、§4.1（在途流排空）、A.3.13.1 `fastest_response` |
| 34–39 | §7.3.8、A.1 |
| 40–42 | §7.5.5、§11 |
| 45 | §14、回写（E-T45-2 补记 Part B：§7.3.8 回写段、§8.3 探活结算、A.1 九行状态） |
| 46 | §3、§11 |

## 审查结论

### writing-plans 自审

1. **设计覆盖**：逐条核对路线图 P3 覆盖清单（§4.2、§4.3、§6.5、§7.1–§7.5、§8.3、§8.4、§8.4.1、§8.4.2、§8.5、§8.6、§8.14.1、§8.9、§12、A.1、A.3.4、A.3.6、A.3.13、10 个设计 ADR）、退出条件 12 项、"P2 转来的准入接线"5 条、G3 正式测量、PTU 统计族、E-FR-1 ⑩ 的 S2/N2；路线图对照表中归 P3 的附加项（§4.1 排空、§5.3、§6.3 fallback 重新授权、A.2-g49 三行、§8.16 三个任务）。自审补上的遗漏：(a) 补价重算（§8.4.2.3 与 §11 通配行后半）原未计划，补 Task 27；(b) `/health/backlog|drain|shared-status`（P1 D24 转来）补入 Task 25；(c) §17 能力矩阵必须先于适配器，排为 Task 10 并作为 Task 11 与 32–39 的 Consumes；(d) 连续性来源编码属 §8.15 但 P3 连续性域依赖它，补 Task 17。
2. **步骤扫描**：每个代码任务有 Files、Consumes/Produces 签名、带取值的用例名、红/绿与提交信息；只写了测试无法确定的结构（DDL、映射表、调用顺序）。Part B 任务的请求方向用例可在 Part A 阶段先跑（已在各任务标注）。
3. **类型一致性**（与 `79f5eb5f63` 代码核对）：复用 `AdmissionService::{gate, max_output, admit, dispatch, settle, abandon}`、`CallPlan.requested_class`、`AdmissionFailure::{code, unavailable}`、`SettleError::Retry`、`Ticket::headers`、`LocalLimiter::new(watch::Receiver<u32>)`、`InstanceRegistry::live_instances`、domain `router::{should_cooldown, cooldown_scope, transition, admission}`、`cost::bound::{output_cap, price_upper_bound, BoundInputs}`、`Tokenizer`、`HttpClients::client`、`NameResolver`；`resolve_model_group` 改签名并迁移（PF6，不并存）；`Billing` 删除（D4、PF2）。跨任务名称：`ResolvedModel`、`RouteDecision`、`Protocol`、`Bridge`、`UpstreamError.sent`、`CacheKey`、`HealthKey`、`ProvenanceSealer`、`PipelineServices` 在定义任务与消费任务中一致。
4. **任务顺序**：domain 规则（6–8）与协议（3–4）先于引擎与 app；schema（9）先于依赖快照字段的 11、16、19；矩阵（10）先于 spec（11）；管道（21–23）在其全部依赖之后；server 接线（26）在路由（25）之后；Part B 在 Part A 之后且 ollama（无付费凭证）最先。
5. **Review Focus**：五类情况已在 Task 15、16、19、21、22（及 B 层 42、43）加测。
6. **篇幅**：无移植代码正文；代码块只有 DDL；映射表是 SSOT 契约。

### 设计 ↔ 计划匹配性审查

**核对范围**：路线图 P3 节全部内容与对照表中 P3 行（含 §4.1、§5.3、§6.3 的 +P3 部分）、后台任务归属 P3 行、ADR 归属 P3 行；P2 计划 E-T21-1/2/4/5/6、E-T23-2、E-T24-1、E-FR-1 ⑩、E-G3-1、E-T25-1 工具改进；设计 §4.1–§4.3、§5.1–§5.3、§6.3–§6.5、§7（全部小节）、§8.2–§8.6、§8.9、§8.14–§8.16、§8.18.1、§8.23.13、§9、§10、§11、§12、§14、§17、附录 A.1（15 行）、A.2-g01/g03/g49、A.3.3.1、A.3.4、A.3.6、A.3.13；adr_007 §4–§7、adr_010 §1–§5、adr_022。正向、反向两张表均无空行。

**发现的不匹配及处理**（均为 [设计方决定]，用户常设授权）：

1. `[不匹配] §7.3.8 把 xai/groq/fireworks_ai/together_ai 记为"openai_compat 配置"、ollama 记为"/v1 兼容端点" ↔ 附录 A.1（声明的唯一权威表）记为"有差异"与"原生协议（NDJSON）" → 建议修复：以 A.1 为准。` 已处理（D13），列入设计回写。
2. `[不匹配] A.3.6 continuation_prefill（提交点后续写） ↔ §8.3 提交点之后按协议写错误后结束 → 建议修复：推荐记"不适用"，但附录 A 对等是用户决定。` 已处理：**[用户决定] P3 实现**（P-18、D46、Task 22b、42），§8.3 由 Task 45 修订。
3. `[不匹配] §11"只有 Clock/IdGen 可替换" ↔ §8.6 PluginChain 在 P8 驱动前无法测试 → 建议修复：无财务语义的 Plugin port 允许测试实现，P8 用真实驱动重跑。` 已处理（D20，控制方有条件接受，P-13）：§11 拒绝行保持"实现中"至 P8，Task 45 写回窄例外。
4. `[不匹配] §8.3"亲和读取与限流脚本放在同一 Redis pipeline" ↔ 两者是不同 port → 建议修复：并发发出，串行往返仍 1 轮。` 已处理（D21）。
5. `[不匹配] 路线图 P3 入口"凭证与录制到位" ↔ 现无凭证 → 建议修复：两层退出，Part A 先行。` 已处理（D1），**修订路线图入口语义**。
6. `[不匹配] E-T21-5 max_tokens 留待 parity ↔ §8.2"输出限制必须实际传给上游" → 建议修复：发收紧值并记录差异 D-T5。` 已处理（D7）。
7. `[不匹配] §7.5.5"每行一条真实录制" ↔ 请求方向的输入是客户端请求 → 建议修复：请求方向用编写的客户端请求，响应方向用录制。` 已处理（D18）。
8. `[不匹配] A.1 样板行含 img/stt/batch 等非 Call 端点 ↔ P3 只做 Call 端点 → 建议修复：逐端点验收，行状态在全部端点前保持实现中。` 已处理（D14）。
9. `[不匹配] §8.18.1 PipelineServices.billing: BillingService ↔ E-FR-1 S2 唯一入口 → 建议修复：由 AdmissionService 承担。` 已处理（D4）。
10. `[不匹配] §8.16 上游模型信息刷新 ↔ 15 个样板无 remote_model_info 声明 → 建议修复：推迟 P5。` 已处理（D35）。
11. `[不匹配] A.2 /queue/chat/completions ↔ 排队属 §8.24.8（P9） → 建议修复：不适用（由 litellm.priority 取代）。` 已处理（D15）。
12. `[不匹配] §8.4.2.3 补价需要覆盖价写入 ↔ 管理 API 在 P10 → 建议修复：任务与用例在 P3，fixture 以 query! 写覆盖行。` 已处理（D37、Task 27）。
13. `[不匹配] §8.14.1 loopback 永禁 ↔ 本地测试只有回环 → 建议修复：非回环接口地址 + 固定 NameResolver。` 已处理（D25）。

**结论（初稿）**：处理后，P3 范围内的设计条目均有任务实现或有记录的阶段转移（§7.4.6、§7.5.4 → P4/P5；13.5 → P8/P9；排队与预算路由 → P9；上游模型信息刷新 → P5），每个任务均可追溯到设计条目，没有超出范围的任务。**需要用户提供**：见"用户需提供"一节（ollama、15 个 provider 凭证与录制、审阅人、adr_007 环境、k6、Node）。

### 预检修订后的复审（P-1–P-17 落地后，计划 @ 本次提交）

**writing-plans 自审（复审）**：

1. **覆盖**：Part A 现在自足——Task 11b 提供 Part A 唯一的 provider（compat 6 个 spec 与钩子请求方向），Task 21、22、24–26、29 的 deployment 与 Task 31/44 的基准路径都经它；FaultProxy（Task 5）与 `Metrics`（Task 21）都先于首个使用者；`DiscoveryRepo`（Task 9）先于 Task 25；D14 的新增端点（fireworks/together tc、xai resp、ollama/openai/azure tc）都有归属任务。
2. **步骤扫描**：Task 22、26 中需要真实流式上游的用例已移到 Task 32/42，Part A 只保留 Committer/domain 与无上游断言；Task 35 的机会样本写入 `skipped.tsv`；`bench-upstream` 只出现在基准用例（Task 26 `g3_k6_smoke`、31、44）。
3. **类型一致性（复核 scan 表 1 的 26 个 CONFLICT）**：`UpstreamErrorClass`、`Timeouts`、`FallbackPolicy`、`WildcardPolicy`（Task 7）、`ContinuityDomain`（Task 6）、`K8sEndpoint`（Task 9）、`RandomDraw`（Task 16）、`PipelineServices`（Task 21）、`DeploymentView`/`ResolvedCredentials`/`FrozenRequest`/`ListedModel`（Task 5）、`StoredSpec`（Task 11b）、`TeamDekRepo`（Task 19）、`DiscoveryRepo`（Task 9）各在一个任务中定义、其余任务引用；全文已无 `InferenceServices`、`ContinuityConstraint`、`ContinuityDomainRef`、`UpstreamErrorClassName`、`litellm-continuity-v1`、`test-support` 生产引用。分层：infra-postgres 不依赖 compat（spec 经 `CatalogStore` 参数传入）；app 不读 infra-providers-core（tokenizer 经 `Capabilities`）；domain 不依赖 ports。
4. **任务顺序**：轨 A 2 → 6 → 7 → 8 → 9 → 5 → 11 → 11b → 12 → 13 → 15 → 16 → 17 → 18 → 19 → 21 → … → 30；轨 B 3 → 4 → 10 → 14 → 20 → 31；跨轨门见"执行顺序与双轨"。每个非加法共享文件同一时刻只有一个任务在改：`infra-http/src/client.rs`（5 → 20 → 30）、`app/src/router/mod.rs`（15 → 16 → 17，同轨）、`app/src/auth/mod.rs`（7 → 21，同轨）、`suite/app/tenancy.rs`（7）、`xtask/src/{main.rs, lib.rs}`（31 → 30）、设计文档（10 → 45）、`infra-postgres/src/catalog.rs`（2 → 11b，同轨）、`billing/settle.rs`（2 → 19，同轨）；两个文件转目录分别归 Task 6、24。
5. **Review Focus**：不变（Task 15、16、19、21、22；B 层 42、43）。
6. **篇幅**：新增 Task 11b 与 P-1–P-17 表、D43–D45；无代码正文。

**设计 ↔ 计划匹配性复审**：

- **核对范围**：初稿范围 + 预检扫描全部四节（表 1 的 60 行、表 2 的 46 个任务、§3 (a)–(e)、§4 轨 B 集合、§5 R1–R19）+ 设计 §8.13（子密钥）。正向表新增/修改行：§4.1、§5.1、§5.2、§7.3.2/§7.3.8、§7.4.*、§8.6、§8.9、§8.13/§8.15、§10、§11、§12、A.1、A.3.6、"预检扫描裁定"；反向表新增 11b，修改 5、6、7、9、16、17、21–23、32。两张表均无空行。
- **新增不匹配及处理**：
  14. `[不匹配] §11"只有 Clock/IdGen 可替换" ↔ D43 RandomDraw 可替换 → 建议修复：并入 D20 的同一窄例外。` 已处理（D43、P-13），Task 45 回写。
  15. `[不匹配] §7.4.7 deployment 覆盖清单无批大小 ↔ Task 42 需要 max_batch = 1 → 建议修复：增加只能收窄的 embeddings_max_batch。` 已处理（D45），Task 45 回写 §7.4.7。
  16. `[不匹配] §5.1/§11 列出 litellm-test-support ↔ P3 不建（P-12） → 建议修复：回写"确有非 pub 访问需求时再建"。` 已处理（P-12、Task 45）。
  17. `[不匹配] 路线图 P4 入口"P3 退出" ↔ D1 核心退出 → 建议修复：改为"P3 核心退出；依赖录制的 P4 验收另需 P3 退出"。` 已处理（P-16、Task 45）。
- **未处理项**：无（第 2 条已由 P-18 结案）。
- **结论（复审）**：P3 范围内设计条目与计划任务双向一一可追溯；Part A 自足，D1 的前提成立。

### P-18 后的匹配性复审（受影响行）

- **核对范围**：设计 §8.3（提交点、候选顺序、fallback、截止时间）、§8.5（缓存来源授权）、§8.7.1（`PartialEvidence`）、§7.2（适配器能力）、§7.5 R3/R5（单跳、有损）、§6.3（`RoutingPolicy`）、A.3.6、A.3.13.1（请求级不新增参数）；计划 D16、D46、P-15、P-18、Task 22、22b、42、45，正向表 §8.3、A.3.6、"预检扫描裁定"行，反向表 22b 行；参考源 `REF/litellm/router.py`、`router_utils/pre_call_checks/continuation_prefill_check.py`、`litellm_core_utils/streaming_handler.py`、`litellm_core_utils/litellm_logging.py`、`responses/streaming_iterator.py`（非企业代码）。
- **正向**：A.3.6 continuation_prefill → 22b（domain/Committer、出站预填）+ 42（录制端到端）；§8.3 修订 → 22b + 45；§8.5 不缓存 → 22b `continued_response_is_not_cached` + 45；§7.2 `assistant_prefill` → 22b + 45。**反向**：22b 每个用例可追溯到 D46 的一条规则或参考行为；无超范围项（Responses 客户端协议续写明确归 P4）。
- **新增不匹配及处理**：
  18. `[不匹配] 参考只经跨组 fallback 路径续写 ↔ 本项目 retry→fallback 为单一 attempt 循环 → 建议修复：先同组其余 deployment 再 fallback 链，作为有记录的差异写入 A.3.6 备注。` 已处理（D46、Task 45）。
  19. `[不匹配] 参考把切断部分的用量并入续写的成功日志 ↔ 本项目每个 attempt 独立 operation（ADR-005/adr_018） → 建议修复：两个 operation 分别结算；客户端可见 usage 为两者之和。` 已处理（D46），账本规则与语句数不变。
  20. `[不匹配] 参考 Responses 对非 Claude 模型用"继续"user 指令（非预填） ↔ /v1/responses 在 P4 → 建议修复：归 P4，按同一 D46 规则另议。` 已处理（D46、P-18）。
- **结论**：受影响行双向可追溯，无未处理项。

### P6 跨计划裁定后的匹配性复审（P-19–P-25）

- **核对范围**：P6 预检扫描 X1–X13 与 R-4、R-8；本计划 E-T3-1 ③⑦；受影响的设计条目 §4.2 第 1 步（认证）、§4.3（来源 IP、`x-litellm-api-key`）、§6.5（`LicenseRequired`）、§8.3 亲和键、§8.13（子密钥）、§8.17.5、§9（schema 共享）；受影响任务 4、5、6、9、16、21、24、25、26 与执行顺序；正向表新增"P6 跨计划裁定"行，反向表 24、25 行。
- **结论**：认证入口、`RequestContext`、凭证/IP 提取、`AuthError` 新变体各只有一个定义点（P6 T9′），P3 只消费；状态码与 code 只由 P3 Task 24 的一个函数给出、P6 复用；`FrozenRequest` 与 `ContentSource` 与 E-T3-1 一致；共享文件均有加法协议或顺序门。无新增未处理项。

## 设计 ↔ 计划对照表（逐节补行，2026-12-05）

主表沿用上文，未改动。本表补齐 spec（`docs/superpowers/specs/2026-10-31-rust-rewrite-design.md`）每个 `##`/`###` 小节中主表没有以 `§<节号>` 列出的 27 节，每节一行。判定方法：在本计划正文（对照表以外）查找该节及其子节的 `§` 引用，按所在的任务标题归入"计划内"；没有引用的记"不在计划内"，并按路线图"设计 ↔ 计划对照表"的阶段列写明交付归属。"引用其他阶段已交付的内容"表示本计划在任务或说明中引用该节（接口、前置条件或约束），交付仍归路线图所列阶段。

| 设计条目 | 本计划中的对应 | 归属与说明 |
|---|---|---|
| §1 意图与背景 | 计划内（跨阶段约束，本计划遵守）：「用户需提供」一节、「审查结论」一节 | 路线图 跨阶段→P12 |
| §2 目标 / 非目标 / 反目标 | 计划内（跨阶段约束，本计划遵守）：「用户需提供」一节、「设计方决定（**[设计方决定]**，用户已授权；均在对应任务落地，Task 45 回写设计与路线图）」一节、「预检裁定（执行前）」一节、「执行期裁定（回写）」一节、Task 33、Task 34、Task 35 等 11 处 | 路线图 跨阶段 |
| §2.1 目标（V1 = 一刀切上线版本 = 全量能力对等） | 计划内（跨阶段约束，本计划遵守）：「设计方决定（**[设计方决定]**，用户已授权；均在对应任务落地，Task 45 回写设计与路线图）」一节 | 路线图 跨阶段→P12 |
| §2.2 非目标 | 不在计划内：跨阶段约束或总述，本计划不单独排任务（计划正文无 §2.2 及其子节的引用） | 路线图 P11（+跨阶段约束） |
| §2.3 反目标（技术上能跑但视为失败） | 不在计划内：跨阶段约束或总述，本计划不单独排任务（计划正文无 §2.3 及其子节的引用） | 路线图 跨阶段 |
| §2.4 零 Python 范围与许可证约束 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §2.4 及其子节的引用） | 交付归属 P0（+P11、P12） |
| §6.1 租户与身份 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §6.1 及其子节的引用） | 交付归属 P0（+P2） |
| §6.2 RBAC | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §6.2 及其子节的引用） | 交付归属 P0（+P6、P7、P10） |
| §6.6 状态机 | 计划内（引用其他阶段已交付的内容，不在本计划交付）：「执行期裁定（回写）」一节、Task 18 | 交付归属 P0 |
| §8.1 认证（app::auth + infra） | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.1 及其子节的引用） | 交付归属 P2（+P6） |
| §8.8 成本与模型目录 | 计划内（引用其他阶段已交付的内容，不在本计划交付）：Task 22b | 交付归属 P0（+P1） |
| §8.10 MCP 网关（app::mcp + infra-mcp） | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.10 及其子节的引用） | 交付归属 P7 |
| §8.11 管理 API（api-http::admin） | 计划内（引用其他阶段已交付的内容，不在本计划交付）：Task 25 | 交付归属 P10 |
| §8.17 授权机制 **[决定：实现授权机制；细节为设计方决定]** | 计划内（引用其他阶段已交付的内容，不在本计划交付）：「审查结论」一节 | 交付归属 P6 |
| §8.19 callback 集成 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.19 及其子节的引用） | 交付归属 P8 |
| §8.20 guardrail 框架 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.20 及其子节的引用） | 交付归属 P8 |
| §8.21 身份与单点登录 **[设计方决定，除注明者外]** | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.21 及其子节的引用） | 交付归属 P6 |
| §8.22 告警 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.22 及其子节的引用） | 交付归属 P8 |
| §8.24 智能路由 | 计划内（引用其他阶段已交付的内容，不在本计划交付）：「设计方决定（**[设计方决定]**，用户已授权；均在对应任务落地，Task 45 回写设计与路线图）」一节、「审查结论」一节 | 交付归属 P9 |
| §8.25 管理控制台 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.25 及其子节的引用） | 交付归属 P10 |
| §8.26 请求与错误日志 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.26 及其子节的引用） | 交付归属 P10 |
| §8.27 交付物（CLI、部署、扩展） | 计划内（引用其他阶段已交付的内容，不在本计划交付）：Task 3 | 交付归属 P11 |
| §13 一刀切上线 | 计划内（引用其他阶段已交付的内容，不在本计划交付）：「执行期裁定（回写）」一节 | 交付归属 P12 |
| §13.1 灾备 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §13.1 及其子节的引用） | 交付归属 P12（+P1） |
| §15 风险 | 不在计划内：跨阶段约束或总述，本计划不单独排任务（计划正文无 §15 及其子节的引用） | 路线图 跨阶段（P0-R） |
| §16 设计 Review 记录（三轮） | 不在计划内：跨阶段约束或总述，本计划不单独排任务（计划正文无 §16 及其子节的引用） | 路线图 不产生任务 |
| §16.1 原待定事项及其决定 | 不在计划内：跨阶段约束或总述，本计划不单独排任务（计划正文无 §16.1 及其子节的引用） | 路线图 跨阶段 |

### 双向审查结论

**核对范围**（2026-12-05，docs-closeout lane）：spec 全部 `##`/`###` 小节；本计划全部 49 个任务标题；上文主表、反向表与本表；路线图对照表的阶段列。

**正向（设计 → 计划）**：主表已覆盖的小节不变；本表补入 27 节，其中计划内 10 节（本阶段交付 0 节、跨阶段约束 3 节、引用其他阶段 7 节），不在计划内 17 节，每节写明原因与归属。计划内各行的归属由引用所在的任务标题或说明节得出，已逐行人工浏览确认引用指向该节；引用在任务以外的说明节（如 Global Constraints、裁定汇总）时记为该节。

**反向（计划 → 设计）**：本计划每个任务标题的编号都出现在对照表的首列或末列（范围写法按"a 至 b"展开后核对），没有无法追溯到设计条目的任务，无超范围项。

**不匹配清单与处理**：
- 无。"不在计划内"的各节在路线图中均归其他阶段，或属跨阶段约束与总述，本计划不承担交付。

结论：双向无未处理项；`~/.claude/hooks/check-plan-traceability.sh` 的 C3、C4 对本计划通过。

## 设计 ↔ 计划对照表补行（用户裁定 2026-12-06：ruling 71，unpriced-admission lane）

本计划 D 表与 Task 7、21、25 中关于 `unknown_model_policy: allow_unpriced` 与 `wildcard_unpriced_hard_budget_rejected` 的文字是历史记录，按 ruling 71 不再成立，不回改原文。

| 设计条目 | 计划任务 / 实现 | 状态 |
|---|---|---|
| §8.4.2.2 `allow_unpriced` 整体移除 | unpriced-admission lane G1：domain `UnknownModelPolicy` 删除，`WildcardPolicy` 经 `WildcardPolicyDocument` 加载，写 `allow_unpriced` 报 `WildcardPolicyError::AllowUnpricedRemoved`（指明自定义价或显式 0.0）；`inference::models::{servable, expand_wildcard}`、`inference::pipeline::check_wildcard` 删除放行分支；测试 `domain::models::a_wildcard_policy_naming_allow_unpriced_is_refused_with_the_replacement_named`、`app::models::wildcard_expansion`、`app::jobs_p3::discovery_writes_discovered_models` | 已实现，待编译验证 |
| §8.4.2.3 目录外模型：任何作用域拒绝；组内任一 deployment 缺价整组拒绝 | unpriced-admission lane G1：`inference::pipeline::bound_over` 让"任何作用域都拒绝"的原因优先；测试 `app::inference::pipeline::an_unpriced_model_is_refused_under_no_soft_or_hard_budget`、`app::inference::pipeline::unpriced_calls_are_refused_with_or_without_a_tag_hard_budget`（取代断言零预留放行的旧用例） | 已实现，待编译验证 |
| §11 测试表"未定价模型在三种作用域"行（原"通配 group 目录外模型 `allow_unpriced`"行） | 同上两个 pipeline 用例 | 已实现，待编译验证 |

### 双向审查结论（ruling 71 补行）

**核对范围**：本节三行与设计 §8.4.2.2、§8.4.2.3、§11 测试表行的 ruling 71 回写。**正向**：三个设计条目各有一行。**反向**：本节只追加 unpriced-admission lane 的实现，均可追溯到上述条目。**不匹配清单**：无。

## 设计 ↔ 计划对照表补行（用户裁定 2026-12-06：ruling 77，unpriced-admission lane）

| 设计条目 | 计划任务 / 实现 | 状态 |
|---|---|---|
| §8.2 输出上界收紧（E-T21-5）回写：客户端输出上限超过容量 400 拒绝 | D7 取代：`app::inference::pipeline::check_requested_output`（`output_cap_over` 非 router 路径，准入前）；测试 `app::inference::pipeline::chat_max_tokens_above_capacity_is_refused_with_the_limit_named`、`app::inference::success::both_output_caps_above_capacity_are_refused` | 已实现，待编译验证 |
| 附录 A.3.3.1 D-T5 行 | 同上 | 已实现，待编译验证 |

### 双向审查结论（ruling 77 补行）

**核对范围**：本节两行与设计 §8.2 E-T21-5 段、A.3.3.1 D-T5 行的 ruling 77 回写。**正向**：两个设计条目各有一行。**反向**：本节只追加该拒绝的实现，可追溯。**不匹配清单**：fallback 组重新收紧与 smart router 档位上限未改（DESIGN-GAP，已在设计回写中标出）。

## 设计 ↔ 计划对照表补行（用户裁定 2026-12-06：ruling 97，unpriced-admission lane）

| 设计条目 | 计划任务 / 实现 | 状态 |
|---|---|---|
| §8.2 E-T21-5 回写 ruling 97 ①：fallback 不降低客户端上限，容量不足者跳过，全部跳过时带头与字段 | `inference::attempt::{next_target, skipped_for_capacity, fits_requested_output, output_cap_for}`、`Frozen.requested_output`、`AppError::UpstreamFallbacksSkipped`（api-http 头 `x-litellm-fallbacks-skipped-for-capacity`、字段 `fallbacks_skipped_for_capacity`）；测试 `app::inference::pipeline::a_fallback_too_small_for_the_client_cap_is_skipped_and_the_cap_is_never_lowered`、`api_http::error::an_upstream_error_after_skipped_fallbacks_says_how_many_were_skipped` | 已实现，待编译验证 |
| §8.2 E-T21-5 回写 ruling 97 ②：smart router 只有容量覆盖客户端上限的档位有资格，无则 400 | `inference::pipeline::{smart_state, route_smart}`；测试 `app::inference::smart_complexity::a_caller_cap_above_every_tier_capacity_is_refused_with_the_limit_named` | 已实现，待编译验证 |

### 双向审查结论（ruling 97 补行）

**核对范围**：本节两行与设计 §8.2 E-T21-5 段 ruling 97 回写的 ①②。**正向**：两条各有一行（③ 见 P4 计划）。**反向**：本节只追加 ruling 97 的实现，可追溯。**不匹配清单**：无。

## 设计 ↔ 计划对照表补行（协调方按推荐裁定 2026-12-06：ruling 100，unpriced-admission lane）

| 设计条目 | 计划任务 / 实现 | 状态 |
|---|---|---|
| §8.2 E-T21-5 回写 ruling 100 ②：smart router 在策略运行前按容量过滤档位 | `router::smart::hook::SmartCtx::resolve`、`inference::pipeline::{smart_state, router_fallback, route_smart}`、`inference::group_output_capacity`、`covers_requested_output`；测试 `app::inference::smart_complexity::a_tier_too_small_for_the_caller_cap_is_skipped_and_the_big_one_serves_it_unchanged` | 已实现，待编译验证 |

### 双向审查结论（ruling 100 补行）

**核对范围**：本节一行与设计 §8.2 E-T21-5 段 ruling 100 回写的 ②。**正向**：有一行（① 见 P4 计划）。**反向**：只追加该实现，可追溯。**不匹配清单**：无。

## 设计 ↔ 计划对照表补行（2026-12-06，lane billing-controls）

**Spec:** docs/superpowers/specs/2026-10-31-rust-rewrite-design.md

主表沿用上文，未改动。本表登记审计 P2-1（常设规则，失败关闭）。

| 设计条目 | 内容 | 任务 |
|---|---|---|
| §8.19.5 请求级控制与附录 A.3.13.8 `x-litellm-disable-callbacks`（[协调方按推荐裁定 2026-12-06：依 ruling 14/71 与失败关闭常设规则]） | 旧头不再属于 `FOREIGN_HEADERS`（静默丢弃），改入 `legacy::HEADERS`，以 400 `Unknown` 拒绝并指名 `x-litellm-disable-integrations`；设计两处表述合并为一 | Task 8 补丁：`crates/domain/src/controls/{mod,legacy}.rs` |
| A.3.13.8 验收 | 旧头拒绝且不触达上游 | `app::inference::request_control_rows::a_disable_callbacks_header_is_refused_naming_its_successor_before_any_upstream_call`、`app::inference::request_control_effects::headers_other_components_own_are_not_controls_and_legacy_headers_name_their_successor`、`domain::controls::headers_carry_scalars_and_comma_lists` |

**双向审查结论**：正向与反向均无未处理项；提交 `fix(controls): refuse x-litellm-disable-callbacks ...` 只改上表所列文件与用例。

## 设计 ↔ 计划对照表补行（2026-12-06，复审 N5 测试文件部分，price-missing-ssot lane）

| 设计条目 | 计划任务 / 交付 | 说明 |
|---|---|---|
| §7.5 桥接（用户裁定 2026-12-06：ruling 72，B10 删除） | N5 测试部分：`suite/app/bridge/b7_b10.rs` → `b7_b9.rs`、`recorded_b6_b10.rs` → `recorded_b6_b9.rs`（`git mv`，文件实含 B7–B9 与 B6–B9 用例），`mod.rs`、`docs/parity/ledger.toml`、live-acceptance register 与本计划 Task 的过滤串同步 | 过滤 `app::bridge::b7_b9`、`app::bridge::recorded_b6_b9` |

**双向审查结论**（2026-12-06）：正向——ruling 72 的测试命名残留一行；反向——本行回指 §7.5 / ruling 72，无超范围项。不匹配清单：无。

## 设计 ↔ 计划对照表补行（协调方按推荐裁定 2026-12-06：ruling 125，lane caps-refuse）

**Spec:** docs/superpowers/specs/2026-10-31-rust-rewrite-design.md

主表沿用上文，未改动。本表登记 [协调方按推荐裁定 2026-12-06：ruling 125]（来源 reaudit-2026-12-06c 附录 A 的 I10、I12）。

| 设计条目 | 内容 | 任务 |
|---|---|---|
| §7.5.3 B8 `thinkingConfig.thinkingBudget`：拒绝 | 目标为 messages 时客户端写明的预算 ≥ `max_tokens` 以 400 `thinking_budget_above_limit` 拒绝，`param` 为该字段，任何策略下不下调；小于上限照常 Mapped | Task 13 补丁：`crates/app/src/bridge/b7.rs`（`messages_thinking` 带 `max_tokens`）、`crates/app/src/bridge/lossy.rs`（`BridgeError::ThinkingBudgetNotBelowOutputCap`）、`crates/api-http/src/error.rs`（代码与 `param`）；用例 `app::bridge::b7_b9::b8_to_messages_thinking_budget_not_below_max_tokens_is_refused_with_the_limit_named` |
| §7.5.3 B1、B6 档位预算 | `reasoning_effort` 按档位表换算的预算是服务端取值，仍保持在 `max_tokens` 以下（`sendable_thinking` 注释写明）；原用例 `b1_thinking_budget_stays_below_max_tokens`、`b6_thinking_budget_stays_below_max_tokens` 不变 | Task 12 补丁：`crates/app/src/bridge/b1.rs` 注释；strict-scan `CLAMP_ALLOWLIST` 一行写明理由 |
| §7.4.3 规则 4：`clamps` 不得指向上限参数 | 输出上限字段与 `n`、`top_logprobs`、`max_tool_calls`、`best_of`、`logprobs`、`dimensions` 上的钳制在加载期以 `SpecError::ClampOnLimit` 拒绝；采样参数仍可钳制；内置 spec 无此类钳制 | Task 11 补丁：`crates/infra-providers-core/src/params.rs`（`ParamShape::is_limit`、`LIMIT_PARAMS`）、`validate.rs`、`spec.rs`；用例 `infra_providers::spec::a_clamp_on_a_limit_parameter_is_refused_at_spec_load`；`cap_config_that_removes_or_raises_it_is_rejected` 改为期待拒绝，`apply_never_drops_or_raises_the_cap` 改名 `apply_never_drops_lowers_or_raises_the_cap` |

**双向审查结论**：核对范围为设计 §7.5.3 B8 表 `thinkingBudget` 行与 §7.4.3 规则 4 的 ruling 125 回写，以及 lane caps-refuse 的 bridge 与 providers 两个提交。正向，两处回写各有实现与用例行，B1/B6 档位预算保留的理由单列一行；反向，两个提交的每处改动都追溯到上表，`api-http/src/error.rs` 是新错误变体的必需映射。不匹配项：裁定原文写"chat→Messages"，但 chat 请求没有客户端写明的 `thinking.budget_tokens`（未知键由 `rec.unknown` 处理），客户端写明的预算只来自 B8，处理为在 B8→messages 拒绝、档位预算保留并在设计回写中写明。

## 设计 ↔ 计划对照表补行（2026-12-06，lane extra-allowlist，ruling 122）

**Spec:** docs/superpowers/specs/2026-10-31-rust-rewrite-design.md

| 设计条目 | 计划任务 / 交付 | 测试 |
|---|---|---|
| §7.2 ruling 122：app 唯一闸门（`unknown_keys`、`attempt::prepare` → `extra_gate::screen`，drop 只去顶层键） | `crates/app/src/inference/{extra_gate,attempt,mod}.rs` 与每个 `CallEndpoint` 实现 | `app::inference::extra_gate::*` |
| §7.2 ruling 122：`Provider::accepted_extra` 来源（矩阵、规格 `nested`、chat 缓存标记、`ServiceImpl::accepted_extra`、`MESSAGES_NESTED_EXTRA`） | `ports/src/provider.rs`、`infra-providers-core/src/{spec,validate,services,adapter,params}.rs`、Anthropic、Bedrock、Vertex、azure_ai 适配器、`openai.toml` | `infra_providers::extra_allowlist::*` |
| §7.2 ruling 122：规格 `nested` 加载校验 | `validate::nested_key_ok`、`SpecError::InvalidNestedKey` | `infra_providers::extra_allowlist::a_nested_key_below_a_field_the_type_does_not_name_fails_validation` |
| §7.2 ruling 122：Messages count_tokens 同名单 | `inference::count_tokens::ask` | 不在本 lane 新增用例（由闸门单元用例覆盖路径名单） |
| §7.2 ruling 122：Gemini generateContent 的 generationConfig/thinkingConfig/functionCall | `inference::gemini_native::reject_unknown_generation_config` | `app::inference::gemini_native::generate_content_unknown_generation_config_key_is_refused` |
| §7.2 / V11 身份透传：mistral moderations | `native_services/mistral_moderations.rs` | `infra_providers::extra_allowlist::mistral_moderations_unknown_field_is_refused_and_the_body_is_built_from_typed_fields` |
| §8.23.7 ruling 122：A2A params 白名单与 push 配置 | `agents/call.rs::{screened_params, method_params, pushes}` | `app::agents::call::a2a_message_send_unknown_param_or_push_config_is_refused_unsent` |
| §8.23.3 ruling 122：extraction / SystemOne 嵌套键 | `domain/src/decisions/{extraction,systemone}.rs`、`app/src/platform/decisions/mod.rs` | `domain::decisions`（extraction 解析用例）、`app::platform::decisions::fields_that_name_a_resource_do_not_go_upstream` |
| §7.2 ruling 122：搜索键 | `ports/src/search.rs::accepted_search_extra`、`search/caller.rs::serve` | `app::inference::search_call::search_unknown_field_is_refused_at_the_gateway` |
| §7.2 ruling 122：OpenAI vector store | `infra-providers-openai/src/vector_stores.rs::no_extra` | `infra_providers::openai_resources::vector_store_create_attach_search_with_unknown_field_are_refused` |
| §8.23.21 ruling 122：UI 插件请求头白名单 | `domain/src/platform/ui_plugin.rs::REQUEST_FORWARDED` | `domain::ui_plugin::ui_plugin_proxy_forwards_only_allowlisted_headers` |
| §8.23.3 ruling 136：删除 `SystemOneQuestion` / `IrQuestion` 请求侧 `extra` 与 app `question_extra` 检查 | `domain/src/decisions/{ir,systemone,openai}.rs`、`app/src/platform/decisions/mod.rs`、golden `systemone_to_ir_*` | `domain::decisions::systemone_to_ir_golden_per_question_kind`、`domain::decisions::systemone_question_unknown_key_is_refused_and_the_body_names_only_format_keys` |
| §8.23.7 ruling 136：A2A 1.0 形状 params 拒绝 | `agents/call.rs::screened_params`（已有） | `app::agents::call::a2a_message_send_unknown_param_or_push_config_is_refused_unsent` |
| §8.23.21 ruling 136：保持四头固定白名单 | `domain/src/platform/ui_plugin.rs::REQUEST_FORWARDED`（已有） | `domain::ui_plugin::ui_plugin_proxy_forwards_only_allowlisted_headers` |
| ruling 123（realtime / Gemini Live 帧，V13–V15） | 不在计划内：lane realtime-frames | — |

**双向审查结论**：正向——ruling 122 写回的每一条（§7.2 四项、§8.23.3、§8.23.7、§8.23.21）各有一行；反向——每个交付都回指 ruling 122 或 Appendix B 的 V 编号，无超范围项。不匹配清单：无。

## 设计 ↔ 计划对照表补行（协调方按推荐裁定 2026-12-06：ruling 126，budget-fallbacks lane）

**Spec:** docs/superpowers/specs/2026-10-31-rust-rewrite-design.md

主表沿用上文，未改动。本表登记收尾审计 T6（`budget_fallbacks` 在 crates 中缺失）。

| 设计条目 | 计划任务 / 实现 | 验收用例 |
|---|---|---|
| §8.3 Fallback"预算 fallback 链"：配置（`FallbackPolicy.budget`，请求不能指定） | `domain::router::fallback::{FallbackPolicy.budget, budget_chain}` | `domain::router::retry::the_budget_chain_is_never_chosen_by_an_upstream_error_and_keeps_each_group_once` |
| §8.3 触发条件（第一次准入被所请求组自身的按模型预算拒绝；owner 整体预算不触发） | `domain::router::fallback::opens_budget_chain`、`inference::pipeline::{serve, budget_fallback}` | `domain::router::retry::only_a_budget_on_the_requested_group_itself_opens_its_budget_chain`、`app::inference::budget_fallbacks::an_owner_budget_breach_does_not_open_the_budget_chain` |
| §8.3 目标重新授权（可见范围 SSOT），调用者不可见的跳过 | `router::Router::budget_fallback_targets` 与 `fallback_targets` 共用 `authorized_targets` → `fallback_target` | `app::inference::budget_fallbacks::a_budget_fallback_the_caller_cannot_see_is_not_used_and_the_breach_is_402` |
| §8.3 目标按自己的价格独立准入，命中后为服务组并标记 fallback | `inference::pipeline::{budget_fallback, retarget}`、`Frozen.budget_from`、`requested_group_id`、`attempt::serve_upstream` 的已尝试路径 | `app::inference::budget_fallbacks::a_model_budget_breach_is_served_by_the_budget_fallback_at_its_own_price` |
| §8.3 价格缺失按 `price_missing` 拒绝，不 clamp | 同上（`bound_over` + 准入） | `app::inference::budget_fallbacks::an_unpriced_budget_fallback_is_refused_price_missing_and_nothing_is_sent` |
| §8.3 目标自身预算拒绝时试下一个 | 同上 | `app::inference::budget_fallbacks::a_budget_fallback_over_its_own_budget_is_passed_over_for_the_next` |
| §8.3 无预算链时 402 照旧（通用链不是预算链） | 同上 | `app::inference::budget_fallbacks::a_model_budget_breach_without_a_budget_fallback_is_402_and_nothing_is_written` |
| §8.3 / §8.23.18 校验：自引用、成环、owner 可用性、全局默认值 | `domain::admin::fallback_graph::{every_target, check, check_defaults}` | `domain::fallback_graph::a_budget_chain_is_checked_like_the_other_chains` |
| §8.23.18 管理接口 body/回复增加 `budget`；被预算链引用的组不能删除 | `app::admin::routing::{FallbackDraft.budget, put_fallbacks, check_graph}`、`api_http::admin::routing::{FallbackBody, FallbacksReply}`、`infra_postgres::admin_models::fallback_referrers` | `app::admin::models_admin::delete_group_named_only_by_a_budget_chain_is_refused` |
| §8.3 不触发：重试或其他 fallback 的准入、smart router 组、`disable_fallbacks`、单次 attempt | `inference::pipeline::budget_fallback` 的前置判断 | 由上列用例覆盖重试外的主路径；smart、`disable_fallbacks`、单次 attempt 三个分支没有专门用例（变异候选） |
| 附录 A.3.3 `model_max_budget_limiter` 行 | 状态保持"实现中"，待 RC 运行验收（ruling 128 口径） | 同上六个 `app::inference::budget_fallbacks::*` |

### 双向审查结论（ruling 126 补行）

**核对范围**：设计 §8.3"预算 fallback 链"各小项（配置、触发、可证明未计费、逐个尝试、命中后、不触发、差异、测试）、§8.23.18 的 `budget` 回写与附录 A.3.3 行，对上表 11 行。**正向**：每个小项至少一行；"差异"（key 级改为组级、旧数据不导入）是设计说明，没有代码任务。**反向**：表中每个实现都回指 §8.3、§8.23.18 或 A.3.3，没有超范围项。**不匹配清单**：不触发的三个分支（smart、`disable_fallbacks`、单次 attempt）没有专门用例，已在表中写明并列为变异候选，未改设计。

## 设计 ↔ 计划对照表补行（协调方按推荐裁定 2026-12-06：ruling 130，closure-code-gaps lane）

| 设计条目 | 计划任务 / 实现 | 状态 |
|---|---|---|
| §A.3.13.1 `model` 逗号分隔（批量多模型）拒绝：模型组解析之前 400 `invalid_request`，错误信息点名 `model`，不发上游 | Task 8 补丁：`app::inference::pipeline` `freeze` 在 `resolve_requested_model` 之前调用 `names_several_models`；测试 `app::inference::request_control_rows::a_comma_separated_model_is_refused_before_any_upstream_call_even_when_each_name_resolves` | 已实现，待编译验证 |
| §A.3.13.1 名字解析不命中含逗号的名字，通配符 `*` 永不捕获逗号（所有解析路径：推理、count_tokens、models 读取、agents） | `domain::admission::models::{names_several_models, resolve_model_group}`；测试 `domain::models::a_comma_separated_model_resolves_to_no_group_even_under_a_matching_wildcard` | 已实现，待编译验证 |

### 双向审查结论（ruling 130 补行）

**核对范围**：本节两行与设计 §A.3.13.1"`model` 逗号分隔"行的 ruling 130 注。**正向**：拒绝时点与解析不命中各一行。**反向**：改动文件（`domain/admission/models.rs`、`app/inference/pipeline.rs`、上述两个测试）都追溯到上表。**不匹配清单**：无。

## 设计 ↔ 计划对照表补行（协调方按推荐裁定 2026-12-06：ruling 138，closure-code-gaps lane 第二轮）

| 设计条目 | 计划任务 / 实现 | 状态 |
|---|---|---|
| §A.3.13.1 `stream_timeout`、`x-litellm-stream-timeout`：收窄值写入 `ttft` 与 `idle` 并到达上游调用 | Task 21 补丁：`app::inference::controls::call_policy`；测试 `app::inference::controls::a_stream_timeout_shorter_than_a_silent_upstream_ends_the_stream_with_an_error_and_no_done` | 已实现，待编译验证 |
| §A.3.13.1 `timeout`、`request_timeout`、`x-litellm-timeout`：经 `total_non_stream` 到达上游（核对，无改动） | 既有 `call_policy` → `CallPolicy.timeouts` → 适配器 `attempt_deadline`；测试 `app::inference::controls::a_request_timeout_shorter_than_a_slow_upstream_ends_the_call_as_a_timeout_and_never_cools_the_deployment` | 已核对 |

### 双向审查结论（ruling 138 补行）

**核对范围**：本节两行与设计 §A.3.13.1 `stream_timeout` 行的 ruling 138 注与 `timeout` 行。**正向**：stream_timeout 生效与 timeout 核对各一行。**反向**：改动文件（`app/inference/controls.rs`）追溯到上表。**不匹配清单**：无。
