# P6 身份、SSO、SCIM 与授权机制 Implementation Plan

> **收尾勾选（2026-12-05，docs-closeout）**：按审计 `audit-final-2026-12-05.md` §F 判为 DONE 的任务，其步骤复选框已全部勾选；PARTIAL、NOT DONE、WAIVED、BLOCKED 的任务保持未勾选。勾选只表示代码与本机用例已交付，live 验收欠账不由勾选表示，见 `docs/superpowers/live-acceptance-register.md`。

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 管理面登录与身份全链路（本地账户、OIDC、SAML、会话与 CSRF、JIT 与角色映射、域名认领、邀请领取、SCIM v2、JWT/JWT→key/OAuth2 introspection/可信头/认证 webhook、IP 白名单与可信代理），以及离线授权（Ed25519 签名的授权文件与吊销列表、`FeatureId` 注册表与门控、limits、时钟高水位与授权状态机写库），在 §8.12 启动顺序中插入 `license_evaluation`；A.2 SSO/SCIM/登录/会话/JWT 映射、Onboarding/邀请、`/health/license` 与 A.3.7、A.3.12 门控部分在真实 PG、Redis 与真实 IdP（Keycloak）上验收。

**Architecture:** 纯规则进 domain（`domain::license` 的 `FeatureId` 注册表、`entitled`、`classify_write`、授权文档与吊销列表校验、生效选择、limits 执行点、`t_eval` 与回拨判定；`domain::identity` 的 IdP 种类与作用域、配置结构校验、角色映射上限链与同步差异、登录判定、可信代理逐跳解析、CIDR 交集、密码策略、会话时限、webhook 签名、SCIM 过滤器/PATCH/熔断；`domain::authz` 的 §8.21.12/§8.17.15 扩展），全部 pub 纯函数、100% 覆盖。协议与密码学进两个新 infra crate：`infra-license`（信封解析、`verify_strict`、内嵌公钥集合）与 `infra-identity`（`openidconnect` 经 `infra-http`、`bergshamra` 系列（纯 Rust）包装 `SamlVerifier` 与 adr_009 十项防线（adr_034）、JWKS/JWT、introspection、认证 webhook、argon2id、HIBP）；签发工具在不进入 server 依赖图的 `license-signer` crate（PKCS#11）。ports 新增 `license`、`identity`、`sessions`；infra-postgres 实现授权、身份、SCIM、邀请仓储；infra-redis 实现会话、一次性流程状态、SAML 重放缓存与登录限流。app 新增 `app::license`（评估器、导入、门控 `Gate`、任务）与 `app::identity`（API 认证链、本地账户与会话、登录编排、OIDC/SAML、域名认领、SCIM、邀请），`app::auth::Principal` 泛化为可无 key 的调用方（D2）。api-http 新增 P6 自有面：`/auth/v1/*`、`/onboarding/*`、`/scim/v2/*` 与 `/admin/v1` 的授权、身份、邀请、会话、`me`、`bootstrap` 资源（D1）。授权评估与 IdP 配置不进入配置快照结构体，各自订阅快照失效（D5）。

**Tech Stack:** P2 依赖不变（Rust 1.98.0 edition 2024、tokio、axum 0.8、sqlx 0.8.6、redis 1.8、moka、jiff、tracing、aes-gcm、hkdf、subtle、base64、sha2）。新增（Task 起始时按 crates.io 当日最新的兼容版本钉入根 `Cargo.toml`，安全相关的钉精确版本 `=x.y.z`，版本写入提交正文）：`ed25519-dalek 2`（`infra-license`，`verify_strict`）、`bergshamra-dsig`、`bergshamra-keys`、`bergshamra-xml`、`bergshamra-c14n`（均 `=0.11.1`）与 `uppsala =0.12.0`（只启用 `rustcrypto`，关闭 `legacy-algorithms`、`post-quantum`、`pkcs11`；`cargo vendor` 到 `vendor/` 并以 `[patch.crates-io]` 指向，`kryptering =0.7.0` 与 `rsa =0.10.0-rc.19` 由 bergshamra 间接钉死，记入 `cargo deny` 允许清单，adr_034）、`openidconnect 4`（关闭默认 reqwest feature，自实现 `AsyncHttpClient` 走 `infra-http`）、`jsonwebtoken`（须支持 RS/PS/ES/EdDSA，算法白名单由本项目强制）、`argon2 0.5`、`hmac 0.12`、`cookie 0.18`（api-http 解析与生成 Set-Cookie）、`hickory-resolver`（`infra-http` 的 TXT 查询）、`cryptoki`（仅 `license-signer`）；仅 test-suite：`quick-xml`（构造 SAML 攻击样本）、`ed25519-dalek`（测试签名）。本阶段不依赖任何系统 C 库（adr_034；CI 中仅测试用的 xmlsec1 交叉验证作业除外，它只存在于该作业容器，不进入开发者依赖与生产镜像）。外部服务：本机共享 PostgreSQL 16、Redis 8.x 单节点（命令集限 7.0）；Keycloak 26.x（用户在本机运行，D18）；live 组见"用户需提供"。

**Spec:** `docs/superpowers/specs/2026-10-31-rust-rewrite-design.md`（P6 覆盖：§8.1（UI 登录、CSRF）、§8.11.1、§8.17.1–§8.17.15（§8.17.10 的求值纯函数已在 P0：`crates/domain/src/state/license.rs`）、§8.21（除 §8.21.11）、§8.23.23、§6.2 与 §8.21.12 RBAC 扩展、设计 ADR-030、§8.12 启动顺序插入 `LicenseEvaluation`、§8.16 的 P6 任务行、§9 的 P6 表、§11 授权/SAML/SCIM 测试行、附录 A.2 SSO/SCIM/登录/会话/JWT 映射（A.2-g24）、Onboarding/邀请（A.2-g25）、`/health/license`（A.2-g49 一行）、A.3.3.1 D-P4、A.3.7、A.3.8 的授权与 SCIM 告警类型、A.3.12 门控部分；§3、§5.1、§5.2 为约束）。路线图：`docs/superpowers/plans/2026-11-01-rust-rewrite-roadmap.md` 的 P6 节、Global Constraints、"跨阶段的资源与编译纪律"、对照表中归 P6 的行（§6.2、§8.1、§8.11.1、§8.12、§8.17.*、§8.21.*、§8.23.23、A.2-g24/g25/g49、A.3.7、A.3.12）、后台任务归属表 P6 行（授权时钟、授权计数对账、域名认领验证）、Review Focus 第一条（P6 加完整启动顺序测试）。P0-R 冻结结果：R2 = P0-R 计划执行期裁定第 12、13、18、19 条（§8.17.4 表 B 已回写），R5 = `docs/adrs/adr_034_saml_pure_rust_xml_signature.md`（Accepted，取代 `docs/adrs/adr_009_saml_library_choice.md`；`bergshamra` 系列 + `SamlVerifier` 包装 + 沿用 adr_009 的 10 项防线，V1 不支持加密断言，Task 21 入口条件见该 ADR 与 Task 21，E-T21-0）。上一阶段接口：`docs/superpowers/plans/2026-11-01-rust-rewrite-p2-auth-admission-billing.md`（Global Constraints、`Authenticator`、`PrincipalRepo`、`TenancyRepo`、`Actor`/`AuditEntry`、`IdempotencyRepo`、`SecretRng`、`Job`/`LeaderLease`、`SnapshotHandle::subscribe_invalidations`）。参考源（只读）：`/Users/aidenpan/RustroverProjects/litellm`（`main` = `a713ed6bab`），下文以 `REF/` 表示；**`enterprise/` 与 `litellm/proxy/enterprise/` 不得打开**——授权、SSO、SCIM 的 [ENT] 行为一律按设计文档的行为规范实现。

## Global Constraints

- 工具链 `1.98.0`、edition 2024；**一切 cargo 命令带 `--profile release-fast`**，并且一律经 `lockf -k /Users/aidenpan/RustroverProjects/litellm/.worktrees/.cargo-compile.lock cargo …` 执行（与 track A、B 共用同一把锁，同一时刻全机只有一个编译）。运行测试前读 `uptime` 的 1 分钟负载，≥ 30 时等待（每 60 s 复查）后再跑。
- **唯一测试入口** `cargo test --profile release-fast --test test_suite`（package `litellm-test-suite`）；测试只在 `tests/test_suite/`；生产代码无 `#[cfg(test)]`、无 `cfg(test-support)` 之类的测试开关（D8）；测试临时目录在 `dist/test_suite/<用例名>/`。test-suite 用到的 crate 放 `[dependencies]`（P1 PF3/PF13、P2 R9）。
- **不用模拟数据**：PG、Redis 一律真实服务；IdP 一律真实 Keycloak（D18）或用户提供的真实租户（Okta、Entra、DNS、PKCS#11，live 组）；SAML/OIDC/JWT 攻击样本都从真实 Keycloak 签发的消息变换得到；SCIM 本地用例的请求体取自 RFC 7644 与 Okta/Entra 公开文档中的规范示例（D19，引用出处），真实 Okta/Entra 请求为录制回放（live）；认证 webhook 的对端是 test-suite 内按 §8.21.8 协议实现的真实 HTTP 服务（D20），不是第三方产品的模拟。授权文件与吊销列表由测试用 Ed25519 key（固定种子，只存在于 `tests/test_suite/fixtures/license/`）真实签名。可替换的只有 `Clock`、`IdGen`、`SecretRng`（§11、P2 D18）。
- 每个库 crate 根 `#![deny(warnings)]`、`#![forbid(unsafe_code)]`（`bergshamra`/`uppsala` 是外部依赖，不受此限）；`cargo clippy --profile release-fast --workspace --all-targets -- -D warnings`；生产代码禁止 `unwrap/expect/panic!/todo!/unreachable!`、禁止 `let _ = fallible()`、禁止索引切片；无 dead code（自己的改动产生的孤儿同步清理）；SSOT：同一规则只有一处实现（门控只经 `app::license::Gate`，认证链只经 `app::identity::api_auth::ApiAuthenticator`，客户端 IP 只经 `domain::net::client_ip`）。
- **SQL**：只用 `sqlx::query!`/`query_as!`/`query_scalar!`；禁止动态拼接 SQL、禁止 `SELECT *`；`.sqlx/` 入库，门禁 `xtask sqlx-prepare --check`；多行批量写用 `unnest($1::uuid[], …)`；timestamptz 读写沿用 P1 PF6（`ids::{ts_to_micros, ts_from_micros}`）。
- **DDL**：`scripts/schema.sql` 是唯一 DDL，不用迁移，删除重建；顺序"先改 `schema.sql` → `xtask db-reset dev` 与 `tpl` → 改 Rust → `xtask sqlx-prepare`"；DDL 变更单独提交为 `chore(db): <subject>`，先于依赖它的代码提交，并按"并行与合并协议"及时合入 track A。
- **分层**（§5.2，`xtask deps` 零违规）：`domain → util`（+纯计算库）；`ports → domain, util`；`app → ports, domain, util`（不依赖 infra）；`infra-license`、`infra-identity → ports, domain, util, infra-http, infra-secrets`；`api-http → app, domain, util`（不依赖 ports）；`license-signer → util, domain, infra-license`；`server` 不依赖 `license-signer`；`xtask` 可依赖 `license-signer`（§5.2 Tool 行）。新建 crate 同步更新根 `Cargo.toml` 的 `members`；`xtask/src/deps.rs` 已含 `Infra(_)` 与 `LicenseSigner` 层，不需要改分类表（Task 10、11 以 `xtask deps` 验证）。
- **Secret 纪律**：密码、会话 id、CSRF token、SCIM token、onboarding token、OIDC `code`/`code_verifier`、SAMLResponse 原文、JWT 原文、client_secret、webhook HMAC 密钥、授权签名私钥一律以 `util::secret::SecretValue` 或只在调用栈内的字节持有；绝不进入日志、span 字段、错误文本、`audit_log`、`event_outbox`、`idempotency_keys`、`Debug` 输出。会话、SCIM token、邀请 token 在存储侧只存 sha256。认证与登录失败日志只记 provider id、失败原因枚举、来源 IP 与 key/token 前缀。
- **共享 PG/Redis 安全**：只使用 `^litellm_rust_[0-9a-f]{8}_(dev|tpl|t_[0-9a-z]{26})$` 的库；连接只经 `LITELLM_TEST_PG_ADMIN_URL`；Redis 键一律在 `lgwtest:<wstag>:` 下；禁止 `FLUSH*`、`KEYS`、`CONFIG SET`、`CLIENT PAUSE`、`DEBUG`、`SHUTDOWN`；故障注入只针对本用例自有的后端与连接（P2 Task 1 的 `support::pg::terminate_own_backends`、`redis::kill_client`）。Keycloak 只操作本用例创建的 realm（`lgwtest-<wstag>-<case>`），用例结束即删除（D18）。
- **连接信息**只放 git 排除的 `test-env.local.sh`；本计划新增的环境变量见"用户需提供"，在 `tests/test_suite/ENVIRONMENT.md` 登记名称与含义，不登记值。
- **零 Python**（`xtask zero-python`）；不执行任何 Python；`vendor/` 下的 `bergshamra-*`、`uppsala`、`kryptering` 等全部 vendor 副本纳入扫描（不得含 Python 文件，含则删除并在提交正文说明）。
- **编译纪律**（"不要频繁编译，可以阶段性编译验证"；预检裁定 R-10，与 P3 计划对齐）：迭代期只用 `cargo check --profile release-fast -p <crate>`；"红"以 `cargo check --profile release-fast -p litellm-test-suite --tests` 编译失败（新用例引用的符号尚不存在）确认，不跑测试；每个任务一个检查点，只跑**一次**过滤测试（"绿"），命令 `lockf -k … cargo test --profile release-fast --test test_suite <本任务 Step 1 的用例前缀>`；完整合并门禁（clippy + build + 全量 test）只由控制方在合并检查点执行，任务本身不跑；报错一次读完、统一修复后只再编译一次。
- **提交**：`<type>(<scope>): <subject>` + 空行 + 正文 + 空行 + `Co-Authored-By: Claude Opus 4.6 <noreply@anthropic.com>`；subject 小写开头；只在本地 `feature/rust-rewrite-trackc`（track C 工作区 `/Users/aidenpan/RustroverProjects/litellm/.worktrees/rust-rewrite-trackc`）提交，不 push（预检裁定 R-8）。

**编译次数预算**（R-10）：代码任务 Task 1–31（不含纯 DDL 的 Task 7、8）每个**一次**过滤测试运行（29 次测试构建）；"红"只用 `cargo check -p litellm-test-suite --tests`（无代码生成，不计入）；Task 7、8 各一次 `xtask db-reset dev`、`db-reset tpl` 与过滤用例 `infra_postgres::schema`（2 次）；含 `query!` 的任务另跑一次 `xtask sqlx-prepare`（只做 `cargo check`）；Task 31 另有 `cargo build --profile release-fast -p litellm-server` 1 次（`ServerProcess` 用例需要新二进制）；Task 0、32 不编译；Task 33 全量 clippy 1 + build 1 + test 1 + llvm-cov 1。吸收 track A 的变更（协议第 3 条）并入本任务的那一次测试构建，不另计。合并检查点的完整门禁由控制方执行，不计入本计划预算。超出时在该任务提交正文写明原因。

**轨道与合并协议**（预检裁定 R-8，取代原 track B 协议）：track A = `feature/rust-rewrite`（P3 轨 A 与各阶段汇合点）；track B = `feature/rust-rewrite-trackb`（P3 轨 B，**本计划不在其上提交、不吸收它**）；track C = `feature/rust-rewrite-trackc`（本计划，自 track A `050b3982a9` 建立）。

1. **C 只吸收 A**：每个 P6 任务开始前 `git merge feature/rust-rewrite`（P3 轨 B 的提交经 A 间接到达）；冲突按第 2–4 条规则解决；其编译并入本任务的那一次测试构建。
2. **DDL 串行 cherry-pick 到 A**：Task 7、8 的 `chore(db)` 提交在 track C 完成后由控制方**依次**（不与 P3 的 `chore(db)` 同时 `db-reset`）`git -C <track A worktree> cherry-pick <sha>`，track A 随后 `xtask db-reset dev`/`tpl` 与 `xtask sqlx-prepare --check`、重跑 `infra_postgres::schema`。P6 新表追加在 `schema.sql` 末尾两个带标题的块（`-- 授权（§8.17；P6）`、`-- 身份（§8.21、§8.23.23；P6）`）；已有表的新列与删除列用块内 `ALTER TABLE`；**枚举型 CHECK 列表**（`event_outbox.kind`、`credentials.credential_kind`）原地编辑，冲突按集合并集解决（X6）。
3. **T9′ 接口先行合入 A**（X2、X3、X10）：Task 9′ 的**开工门**是 P3 Task 7 已合入 A（`app/src/auth/mod.rs` 的修改链为 P3 T7 → P6 T9′ → P3 T21）；**完成门**是 P3 Task 16 开工之前合入 A（P3 轨 A 在 T7 与 T16 之间还有 8、9、5、11、11b、12、13、15 共 8 个任务的缓冲）。若届时 P3 Task 6 已落地，T9′ 的合并提交把 `affinity_key` 的 key 参数改为 `Option<ApiKeyId>`（keyless → 不做 key 亲和）。合入后 P3 Task 21 Consumes P6 T9′（`Inbound { creds: Option<Credentials>, ctx: RequestContext, … }`），P3 `PipelineServices` 对 T9′ 的 `ApiAuthentication` trait 泛型，不命名 `ApiAuthenticator<…>`。其余共享文件只做加法。
4. **其他跨轨门**：Task 15 在 P3 Task 7 合入 A 之后（`suite/app/tenancy.rs` 是 P3 T7 的非加法文件；由 T9′ 的开工门自然满足）；Task 29 在 P3 Task 24 合入 A 之后（复用其 §6.5 单一映射函数，R-3）；Task 30、31 在 P3 Task 26 合入 A 之后（迁移 `AdmissionParts` 装配点、修改 `STARTUP_STEPS`，X8、X9）。
5. **一个编译**：三条轨道的全部 cargo 命令共用上述 `lockf` 锁；各轨 subagent 不得同时编译；合并门禁由控制方串行执行。
6. **SAML 依赖（`bergshamra` 系列与 `uppsala` 的 vendor 副本）随阶段末进入 A**（X7、R-11，E-T21-0 修订）：adr_034 之后 SAML 路径不再需要任何系统库，原"系统库先确认"的前提消失，第 5 条之外不再有环境检查；`vendor/` 不随 T7/T8/T9′ 早合，是否改为随 Task 21 早合由控制方另行决定（本条保持阶段末合入，不改变既有协议）。阶段末（Task 33 通过后）控制方确认 P3 当时无进行中的编译，再 `git -C <track A> merge --no-ff feature/rust-rewrite-trackc` 并做一次完整门禁；合入后 P3 的构建会多编译 `bergshamra`/`uppsala`（纯 Rust，无系统库链接，已告知 P3 控制方）。

与 P3 可能同时修改的文件（共享文件清单）：

| 文件 | P6 的改动 | 冲突处理 |
|---|---|---|
| 根 `Cargo.toml`、`Cargo.lock` | members 加 `crates/infra-license`、`crates/infra-identity`、`crates/license-signer`；`[workspace] exclude = ["vendor"]`（R-11）；workspace 依赖加 Tech Stack 所列 crate；`[patch.crates-io]` 指向 vendor 的 `bergshamra-*`/`uppsala`/`kryptering` | 加法；`Cargo.lock` 冲突时取并集后 `cargo check` 重新生成；SAML 依赖（bergshamra 系列）相关行只随阶段末进入 A |
| `scripts/schema.sql`、`.sqlx/` | 两个 P6 块 + `ALTER TABLE`；`event_outbox.kind` 加 `license`、`identity`；`credentials.credential_kind` 加 `identity_secret`、`saml_sp_keypair`（R-2） | 协议第 2 条；`.sqlx/` 冲突时在合并后重新 `xtask sqlx-prepare`；`schema_meta` 用例合并后重跑 |
| `crates/app/src/auth/mod.rs`、`crates/domain/src/{authz.rs, admission/scopes.rs, ids.rs, net.rs}`、`crates/infra-postgres/src/auth.rs` | Task 9′：无 key Principal、`Caller::External`、`AuthMethod`、`RequestContext`、`AuthError` 三变体、`IdentityProviderId`、`net::client_ip`；Task 18：`bootstrap` 增加初始密码 | 协议第 3 条（接口先行合入） |
| `crates/api-http/src/{lib.rs, auth.rs, client_ip.rs}`、`crates/api-http/Cargo.toml` | Task 9′：`auth::credentials`、`client_ip::request_context`（单一副本，R-5）；Task 28/29：`session`、`auth_v1`、`onboarding`、`scim`、`admin` | 加法；P3 Task 25 调用 T9′ 的两个函数，不自写提取；`AppError` → HTTP 的 §6.5 映射表归 P3 Task 24，表中显式列出 `LicenseRequired → 403 permission_error/license_required(details.feature_id)`、`Unavailable → 503`、`CsrfFailed → 403 csrf_failed`，P6 Task 29 只换管理信封、复用其映射函数（R-3） |
| `crates/app/src/admission/mod.rs`（`admit`/`priority_scope`）、`AdmissionParts` 装配点 | Task 30：`admit` 中 `priority_scope` 之前 `await gate.runtime(..)`，结果作为参数传入；`AdmissionParts` 加 `gate: Gate`（R-6） | Task 30 在 P3 Task 26 之后，由 Task 30 迁移 P3 T26 的装配调用点 |
| `crates/server/src/{startup.rs, config.rs}`、`tests/test_suite/suite/server/mod.rs`（`STARTUP_STEPS`） | Task 9′：`[server.trusted_proxies]`；Task 31：步骤 `license_evaluation`、`[session]`、`[license]`、`[identity]`、P6 路由与任务；`STARTUP_STEPS` 改为 11 项 | Task 31 在 P3 Task 26 之后；路由合并在同一 `Router::merge` 链中 |
| `crates/domain/src/credential.rs` | `CredentialKind` 加 `IdentitySecret`、`SamlSpKeypair`（D34、R-2） | 枚举并集 |
| `crates/infra-http/src/{lib.rs, txt.rs}` | 新 `txt.rs` 与 lib.rs 一行（Task 22） | 加法（不碰 P3 的 `client.rs` 修改链） |
| `crates/infra-secrets/src/keyring.rs` | `SubkeyPurpose::Onboarding`（Task 27，R-4） | 枚举加法 |
| `crates/infra-postgres/src/{lib.rs, tenancy.rs, keys.rs}`、`crates/ports/src/keys.rs` | 新模块；`create_org`/`create_team`/`create_user` 增加 `LimitContext`（Task 15）；`NewKey`/key 行加 `allowed_cidrs`、`allowed_routes`（Task 25） | 合并时迁移 P3 的调用点（若有） |
| `tests/test_suite/{Cargo.toml, src/lib.rs, suite/main.rs, suite/*/mod.rs, ENVIRONMENT.md}`、`suite/app/{tenancy.rs, cascade.rs, auth.rs}` | 新支撑模块、新用例模块、新环境变量；Task 15/18 的签名迁移 | 加法；P6 的 HTTP 用例放新顶层模块 `suite/http_identity/`，不碰 `suite/api_http/` |
| `docs/superpowers/specs/2026-10-31-rust-rewrite-design.md`、路线图 | Task 32 回写 | 只改 P6 所属章节与附录行；冲突逐段合并 |

**执行顺序（track C）**：`0 → 2 → 9′`（门：P3 T7 已在 A；完成后立即合入 A，须早于 P3 T16 开工）`→ 1 → 3 → 4 → 5 → 6 → 7`（cherry-pick 到 A）`→ 8`（cherry-pick 到 A）`→ 10 → 11 → 12 → 13 → 14 → 15 → 16 → 17 → 18 → 19 → 22 → 24 → 25 → 26 → 27 → 20 → 21 → 23 → 28 → 29`（门：P3 T24 已在 A）`→ 30 → 31`（门：P3 T26 已在 A）`→ 32 → 33 →` 阶段末整体合入 A（含 SAML 的 vendor 依赖，协议第 6 条）。Task 9′ 之所以排在 Task 1 之前：它只依赖 Task 2（`FeatureId`），不需要测试支撑。

**用户依赖与受阻任务**（R-17；Task 0 报告，控制方已告知用户）：

| 用户项 | 需要它的任务 | 缺失时 |
|---|---|---|
| Keycloak 26.x + JDK 21（`LITELLM_TEST_KEYCLOAK_*`） | 1（两个 harness 用例）、20、21、23（JWT 与 introspection 用例）、28（`oidc_and_saml_full_browser_flows`）、30（`l1_core_capabilities_survive_every_license_state` 的平台 OIDC 部分） | 这些用例在 local 模式记入 `skipped.tsv`；任务可完成实现与其余用例，但 P6 核心退出不成立（D31） |
| 都不需要（SAML 路径已无系统库依赖，adr_034；Keycloak 之外的前置只有 Task 21 的入口条件，见 Task 21） | 0、2–19、22、24–27 | 正常推进 |

live 项（Okta、Entra、DNS、PKCS#11、HIBP、生产公钥）不阻塞任何任务的核心部分，见"用户需提供"。

## Review Focus

设计隐含、主路径测试不会自然覆盖、最可能伤到使用者的五类情况，已作为测试加入所属任务：

1. **登录后的 `return_to` 开放重定向**：攻击者构造 `return_to=//evil.example`、`/\evil.example`、`https://evil.example`、`/%2F%2Fevil.example`、`javascript:…`、含 CR/LF 的值。期望：只接受以单个 `/` 开头、解码后仍是同源相对路径的值，其余一律替换为 `/`（不报错、不跳转到外部）。→ Task 6 `identity::return_to_accepts_only_same_origin_relative_paths`、Task 28 `http_identity::oidc_callback_never_redirects_off_origin`。
2. **同一 email 经两个不同 IdP 登录**：用户已由平台 OIDC 开户，又经组织 SAML 以相同 email 首次登录。期望：不按 email 自动关联（§8.21.4 第 1 步）；第二次 JIT 因 `users_email_live` 冲突得到明确的登录失败 `email_in_use`（D38），不创建第二个用户、不链接到第一个用户、不泄漏该 email 是否存在于其他组织之外的信息（错误页对外只显示"请联系管理员"）。→ Task 19 `identity::same_email_from_second_provider_is_not_linked`。
3. **伪造的 `X-Forwarded-For`**：客户端在请求里自带 `X-Forwarded-For: 1.2.3.4, <可信代理地址>`，经一层可信代理到达；多个 XFF 头、IPv6 带端口与方括号、空项与非法项混合。期望：从右向左逐跳剥离可信代理，取第一个不可信地址；客户端自带的左侧条目永不被采信；无法解析的条目使解析停止并取到该处为止的最后一个可信跳之前的地址（D4 写明规则）；可信头（oauth2-proxy）在非可信对端时被剥离。→ Task 9′ `identity::client_ip_ignores_client_supplied_left_entries`、Task 24 `identity::trusted_headers_from_untrusted_peer_are_stripped`。
4. **SCIM 以空集合 PUT/PATCH 替换组成员**（Entra 常见行为）：一次请求把 200 人的组成员替换为空。期望：按实际受影响人数（200）计入破坏性计数并触发熔断（阈值 `max(50, 10% × 活跃用户)`），返回 503 与 `Retry-After`，组成员关系不变；shadow 模式下只记录差异不落库。→ Task 26 `scim::empty_member_replace_counts_every_removed_member`。
5. **IdP 同步降级角色后旧会话继续可用**：用户以 org_admin 身份登录得到会话，随后 SCIM 或下一次 SSO 同步把角色降为 member。期望：降级事务同时递增 `users.session_epoch`，旧会话的下一次请求 401；CSRF token 随会话失效；不存在"角色已降、会话仍按旧角色授权"的窗口（管理请求按当前角色授权，§8.1）。→ Task 19 `identity::role_downgrade_by_sync_invalidates_sessions`、Task 26 `scim::deactivation_invalidates_sessions_and_blocks_keys`。

---

## P6 退出条件 → 测试

| 路线图退出条件 | 证明它的测试（任务） |
|---|---|
| §11 授权：到期前 30 天、到期、宽限期结束 | `app::license::state_walks_valid_expiring_grace_lapsed`（Task 13、14） |
| §11 授权：吊销列表导入后即刻 community | `app::license::srl_import_revokes_without_grace`（Task 13） |
| §11 授权：时钟回拨 1 天 | `app::license::clock_rollback_keeps_t_eval_and_alerts`（Task 14） |
| §11 授权：50 个 SCIM 开户争抢最后 1 个席位 | `app::scim::fifty_concurrent_provisions_take_exactly_one_last_seat`（Task 26） |
| §11 授权：任何状态下推理、key 认证、OIDC 登录、预算、审计、secret 解密可用（L-1） | `app::license::l1_core_capabilities_survive_every_license_state`（Task 30） |
| §11 SAML 攻击样本（XSW、未签名 Assertion、注释注入、XXE、SHA-1、KeyInfo 自带证书、重放） | `infra_identity::saml::*`（Task 21，用例名见该任务 Step 1） |
| §11 SCIM 批量停用超过阈值、`DELETE /Groups` | `app::scim::destructive_burst_trips_guard_with_503_and_alert`、`delete_group_detaches_without_deleting_team_or_keys`（Task 26） |
| A.2 SSO/SCIM/登录/会话/JWT 映射（50 行；`/sso/cli/*` 3 行 → P7，D29） | `http_identity::*`（Task 28、29），逐行对照见 Task 32 回写的附录 A.2 状态 |
| A.2 Onboarding/邀请（6 行） | `http_identity::onboarding::*`、`admin_invitations::*`（Task 27、28、29） |
| A.2 `/health/license` | `http_identity::admin_license::get_license_reports_state`（Task 29） |
| A.3.7（P6 部分） | 见 Task 32 回写的 A.3.7 状态表（每项一个用例前缀） |
| A.3.12 门控部分 | `domain::license::*`（Task 2、3）、`app::license::gate_matrix_*`（Task 30） |
| §8.12 完整启动顺序（路线图 Review Focus 第一条） | `server::p6_wiring::startup_steps_include_license_evaluation_in_order`、`license_failure_only_warns_and_ready_stays_true`（Task 31） |
| A.3.3.1 D-P4 | `app::admission::d_p4_unlicensed_priority_reservation_falls_back_to_fair_share`（Task 30） |

**两层退出（D31，同 P1/P2 D31）**：**核心退出** = 除 live 组外全部测试通过，其中 Keycloak 组（OIDC、SAML、JWT、introspection）**属于核心**——它是本机运行的真实 OSS IdP，与 PG/Redis 同为必需服务；**live 验收** = Okta/Entra SCIM 录制回放、Entra 组超额 Graph 回退、DNS TXT 域名认领、PKCS#11 签发、HIBP（需要外网），环境到位后以 `LITELLM_TEST_MODE=release` 通过才记"已验收"，此前对应附录行保持"实现中"，阻塞 P12 对等门禁、不阻塞 P7 入口。

---

## 用户需提供

| 项 | 环境变量 / 交付物 | 用途与依赖任务 | 是否核心 |
|---|---|---|---|
| Keycloak 26.x（本机运行，`kc.sh start-dev` 或任意容器运行时；需要 JDK 21） | `LITELLM_TEST_KEYCLOAK_URL`（如 `http://127.0.0.1:8180`）、`LITELLM_TEST_KEYCLOAK_ADMIN_USER`、`LITELLM_TEST_KEYCLOAK_ADMIN_PASSWORD`（master realm 管理员） | OIDC、SAML、JWT、introspection 的真实 IdP；Task 1、20、21、23、28 | 核心 |
| Okta 开发者租户（SCIM 录制） | `LITELLM_TEST_OKTA_ORG_URL`、`LITELLM_TEST_OKTA_API_TOKEN`、`LITELLM_TEST_OKTA_SCIM_APP_ID`，以及公网可达的录制网关地址 `LITELLM_TEST_PUBLIC_BASE_URL` | `LITELLM_TEST_MODE=record` 录制真实 SCIM 请求到 `tests/test_suite/fixtures/scim/okta/`；Task 26 | live |
| Entra 租户（SCIM 录制与组超额） | `LITELLM_TEST_ENTRA_TENANT_ID`、`LITELLM_TEST_ENTRA_CLIENT_ID`、`LITELLM_TEST_ENTRA_CLIENT_SECRET`（应用权限 `GroupMember.Read.All`、`Synchronization.ReadWrite.All`）、`LITELLM_TEST_ENTRA_OVERAGE_USER`、`LITELLM_TEST_ENTRA_OVERAGE_PASSWORD`（属于 > 200 个组、未启用 MFA 的测试用户，用于 ROPC 取得带 `_claim_names` 的 id_token）、`LITELLM_TEST_PUBLIC_BASE_URL` | SCIM 录制到 `fixtures/scim/entra/`；Graph 组超额回退；Task 20、26 | live |
| 用户控制的 DNS 域名 | `LITELLM_TEST_DNS_TXT_DOMAIN`、`LITELLM_TEST_DNS_TXT_TOKEN`（已发布在 `_litellm-verify.<domain>` 的 TXT 值），并设 `LITELLM_TEST_NETWORK=1` | 域名认领 DNS 验证；Task 22 | live |
| SoftHSM2（或真实 HSM）上的 Ed25519 测试 key | `LITELLM_TEST_PKCS11_MODULE`（`libsofthsm2.so` 路径）、`LITELLM_TEST_PKCS11_TOKEN_LABEL`、`LITELLM_TEST_PKCS11_PIN`、`LITELLM_TEST_PKCS11_KEY_LABEL` | `license-signer` 的 PKCS#11 签发；Task 11 | live |
| 外网（HIBP、DNS 负向用例） | `LITELLM_TEST_NETWORK=1`（已有变量） | Task 18、22 | live |
| 生产验签公钥清单 | `config/license/production-keys.toml` 的内容（`key_id`、`purpose`、Ed25519 公钥 hex、签发窗口），来自用户的 HSM/KMS | Task 11 的 `xtask license-keys --check`；P6 内允许为空清单（D8），P12 门禁要求非空 | P12 前 |

---

## 设计方决定（**[设计方决定]**，用户常设授权；均在对应任务中落地，Task 32 回写设计与路线图）

| # | 决定 | 依据 / 理由 | 任务 |
|---|---|---|---|
| D1 | **P6 交付自有 HTTP 面**：`/auth/v1/*`、`/onboarding/{get_token,claim_token}`、`/scim/v2/*`，以及 `/admin/v1` 下的 `bootstrap`、`license`、`license/entitlements`、`license/gated-configs`、`licenses`、`license-revocations`、`deployment-identity`、§8.21.14 全部身份资源、`invitations`、`me`（`GET`、`POST me/password`）、`sessions`。原因：A.2-g24/g25 与 `/health/license` 的验收对象是 HTTP 能力，路线图把它们归 P6。P6 建立 `api-http::admin` 的最小公共骨架（管理调用方提取：Bearer 管理 key 或会话 cookie + CSRF；管理 JSON 错误信封；`Idempotency-Key` 读取与 `IdempotencyRepo` 接线；`If-Match`/`version` 乐观并发；游标分页 `?cursor=&limit=`，limit 默认 50、上限 200），**P10 在该骨架上扩展，不另建**（SSOT）。`me/playground-keys`、`me/provider-connections`、`me/mcp-servers` → P10；`oauth-clients` 与 §8.10.12 授权服务器端点 → P7；utoipa OpenAPI 生成 → P10（P6 的 handler 只用 serde 类型，P10 补 `utoipa` 派生） | 路线图 P6 退出条件含 A.2 行；§8.11 约定 | 28、29 |
| D2 | **`Principal` 可无 key**：§8.21.8 的 JWT、introspection、webhook（`{user_id, team_id}` 与 `{service_account_id}`）产生的调用方没有 virtual key。`Principal.key: Option<ApiKeyId>`；新增 `Principal.via: AuthMethod { VirtualKey, Jwt { provider: IdentityProviderId }, Introspection { provider }, Webhook { provider }, TrustedHeader { provider } }`；`PrincipalFacts.key: Option<EntityFacts>`，作用域展开在 key 缺失时从 `project?/team` 开始；`Attribution.key` 本就可空（P2）。key 级限流与预算作用域只在有 key 时出现。**无 key 调用方的其余字段**（R-7）：`key_admission = KeyAdmission::default()`（tag、EndUser 来源、priority class 取 team 设置）；`scopes` 在 Task 9′ 恒为 `{Inference}`，由 Task 23 的 scope 映射扩展；`subject.caller = Caller::External { user: Option<UserId>, method: AuthMethod, scopes }`（新 domain 变体，管理动作只在含 `admin:*` scope 时按 grants 授权，Task 4 覆盖）；P3 Task 6 的 `affinity_key` 改收 `Option<ApiKeyId>`（keyless → 不做 key 亲和）。JWT→key 映射命中时 `key` 为被映射的 key、`via = Jwt`，`actor` 为 JWT subject（§8.21.8） | §8.21.8"Principal 归属"；P2 `Attribution.key: Option`；预检 R-7 | 4、9′、23 |
| D3 | **认证链单一入口**：`app::auth::Authenticator` 保持为 virtual key 认证器（P2）；新增 `app::identity::api_auth::ApiAuthenticator`，按 §8.21.8 固定顺序组合：可信头（仅可信对端）→ `sk-` virtual key → JWT（三段式且 `iss` 命中已启用 jwt provider）→ OAuth2 introspection（已配置）→ custom auth webhook（已配置；`mode = exclusive` 时接管全部非 `sk-` 凭证，`fallback_after_keys` 时在 key 认证失败后调用）；"格式不匹配"才进入下一种，"格式匹配但校验失败"直接 401。推理（P3）、管理（P6/P10）、MCP（P7）的入口都只经 Task 9′ 定义的 trait `app::identity::api_auth::ApiAuthentication`（`authenticate_inference`、`authenticate_admin`，RPITIT）调用，`ApiAuthenticator` 是其唯一实现；P3 `PipelineServices` 对该 trait 泛型而不命名 `ApiAuthenticator<…>`（R-8），因此 Task 23–25 扩充其内部泛型不波及 P3。HTTP 层的凭证提取 `api_http::auth::credentials` 也只有一份（R-5）。随后执行网络与路由控制（D4、Task 25）。master key 规则不变（推理入口从不比较） | §8.21.8；SSOT；预检 R-5、R-8 | 9′、23、24、25 |
| D4 | **客户端 IP**：`domain::net::client_ip(peer: IpAddr, xff: &[&str], trusted: &[IpNet], max_hops: u8) -> IpAddr`：对端不可信 → 对端；否则把全部 XFF 头按出现顺序以逗号拼成一个列表，令 `current = peer`、`hops = 0`，从右向左逐项：`hops == max_hops` → 返回 `current`；条目不可解析（或为空）→ 返回 `current`；可解析且不在可信 CIDR 内 → 返回该地址；可解析且可信 → `current = 该地址`、`hops += 1` 继续；列表耗尽 → 返回 `current`。即永不越过不可解析项或跳数上限向左采信（此时取到的是最近的可信代理地址，白名单判定因此失败关闭）。条目接受 `1.2.3.4`、`1.2.3.4:443`、`2001:db8::1`、`[2001:db8::1]:443`。引导配置 `[server.trusted_proxies] cidrs = []`、`xff_hops = 1`（1–8）。`client_ip` 与 `[server.trusted_proxies]` 由 Task 9′ 交付（自 Task 6 前移，X5），api-http 的 `client_ip::request_context`（单一副本）经 `ConnectInfo<SocketAddr>` 调用它，结果作为 P2 `source_ip` 参数与 `RequestContext.client_ip` | §8.21.9、§8.21.3；P2 D35 遗留"可信代理头在 P6 接入"；预检 R-5 | 9′、28、31 |
| D5 | **授权评估与 IdP 配置不进入 `Snapshot` 结构体**：`LicenseEvaluator` 与 `IdentityDirectory`（IdP、映射、平台认证设置、组织认证策略的进程内缓存）各自订阅 `SnapshotHandle::subscribe_invalidations()`，`All` 或相关组织失效时从 PG 重读；授权评估结果经 `LicenseHandle`（`ArcSwap<LicenseEvaluation>`）发布。语义与设计"随配置快照发布（§8.12）"等价（同一 revision 驱动），且不修改 P1 快照加载器（与 P3 并行时零冲突） | §8.17.4、§8.12；并行约束 | 13、16 |
| D6 | **授权状态写库由选主任务执行**：`license_evaluate` 为每实例本地循环（60 s，§8.16"不选主"），只更新内存评估与指标；新增选主任务 `license_state_record`（60 s，`admin_only = false`）比较内存评估与 `license_state` 行，状态变化时在一个以 `fence` 开头的事务中写 `license_state`、`audit_log`（`license.state_changed`）与 `license` outbox 事件；每日告警（`license_expiring`、`license_grace`、`license_over_limit`）也由它按 `dedup_key = <type>:<UTC 日期>` 写入 | §8.17.10"迁移的写库动作只由 leader 执行一次" 未指定载体 | 14 |
| D7 | **PG 时间与测试**：`LicenseRepo::clock_reading()` 自带一条 `SELECT transaction_timestamp(), high_water_at, rollback_detected_at FROM license_clock` 查询（不改动 P1 的 revision 校验查询）；评估器每 60 s 调用一次。测试**不偏移 PG 时间**：授权文件的 `not_before`/`expires_at` 以测试库读出的 `transaction_timestamp()` 为基准构造，app 层用例与边界的余量 ≥ 5 min（R-13），1 s 边界只在 Task 3 的 domain 用例（显式 `t_eval`）；回拨用例以测试夹具把 `license_clock.high_water_at` 置为 `pg_now + 1 day`。因此 P6 不需要 `litellm-test-support` crate | §8.17.7、§8.17.14；"可替换的只有 Clock、IdGen" | 3、12、13、14 |
| D8 | **验签公钥集合**：`infra-license::TrustedKeys` 由构造函数传入；server 只调用 `TrustedKeys::embedded()`（`crates/infra-license/src/keys.rs` 的常量表，含 `revoked_key_ids`）；测试 key 由 test-suite 从 `fixtures/license/test_keys.toml` 的固定种子构造后经 `TrustedKeys::new(..)` 注入，发布代码中不存在测试公钥，不需要 `cfg` 开关。生产公钥由用户提供；未提供前 `embedded()` 为空集合，任何授权验签失败 → community（满足 L-1）。`xtask license-keys --check` 比对 `keys.rs` 与 `config/license/production-keys.toml` 的指纹集合，并扫描 `crates/`、`xtask/` 中是否出现 `test_keys.toml` 内任一公钥的 hex | §8.17.11 CI ②③ | 10、11 |
| D9 | **签发后端**：`license-signer` 只提供 PKCS#11（`cryptoki`，机制 `CKM_EDDSA`）签名器，不提供软件私钥签名器；`xtask license sign|srl-sign|verify` 调用它。test-suite 为自身用例实现同一 `Ed25519Signer` trait（以 `ed25519-dalek::SigningKey` 持有测试种子）——测试代码，不进生产 | §8.17.11"私钥不可导出"；选型"在实现计划中确认" | 11 |
| D10 | **Redis 键族**（均经 `KeySpace::scoped`）：会话 `sess:{sha256(session_id)}`（值：JSON `SessionRecord`，TTL = min(空闲剩余, 绝对剩余)）与用户索引 `sessidx:{user_id}`（集合，元素为会话 hash，TTL 24 h 滑动）；OIDC `oidc:{state}`（TTL 600 s，GETDEL）；SAML `saml_req:{request_id}`（TTL 600 s，GETDEL）与 `saml_replay:{assertion_id}`（SET NX，TTL 至 `NotOnOrAfter + 60 s`）；一次性登录码 `login_code:{sha256}`（TTL 60 s，GETDEL，D30）；登录限流 `loginfail:{src}`、`loginfail_pair:{src}:{sha256(username)}`、`loginban:{src}`、`loginslow:{sha256(username)}` | §8.21.4、§8.21.10 | 17 |
| D11 | **登录限流实现**：一个 Lua 脚本 `login_throttle.lua` 原子完成"检查封禁 → 计失败 → 达 10 次即写 300 s 封禁"，按来源（IPv6 按 /64 聚合，`domain::identity::throttle_source`）与"来源 + 用户名"两路各执行一次；同一用户名跨来源失败只累计 `loginslow`，返回递增延迟 `min(5 s, 250 ms × 2^(n-1))` 并在 n = 20 时写 `identity` outbox 告警；参数来自 `platform_settings.auth.login_throttle`，可调不可关（`window_s ≥ 10`、`max_failures ≥ 1`、`ban_s ≥ 1`）。Redis 不可用时改用进程内计数（同一 domain 函数），不 fail-open（与 P2 D35 一致） | §8.21.10 登录限流 | 6、17、18 |
| D12 | **CSRF**：登录成功时生成 32 字节 CSRF token，会话记录只存其 sha256；响应设置非 HttpOnly 的 `litellm_csrf` cookie（`Secure; SameSite=Strict; Path=/`）；cookie 认证的不安全方法（POST/PUT/PATCH/DELETE）必须带 `X-CSRF-Token` 头，且 `sha256(头值) = 会话中的 hash`、头值与 cookie 值相同（双提交），否则 403 `csrf_failed`；Bearer 认证的请求不检查 CSRF。会话 cookie 名：`secure = true` 时 `__Host-litellm_session`，否则 `litellm_session`；`HttpOnly; Secure; SameSite=Strict; Path=/`，`domain` 来自引导配置（设置 domain 时不能用 `__Host-` 前缀，改名为 `litellm_session`） | §8.1、§8.21.10 | 18、28 |
| D13 | **会话**：id = 32 字节 `SecretRng` 的 base64url；Redis 只存 sha256；`SessionRecord { user_id, provider_id: Option<IdentityProviderId>, session_epoch, created_at, last_seen_at, absolute_expires_at, csrf_sha256, client_ip }`；每次请求校验 `record.session_epoch == users.session_epoch` 且用户 `status = active`（管理请求本就按当前角色读库，§8.1），`last_seen_at` 超过 60 s 才回写（减少写放大）；默认空闲 8 h、绝对 24 h，来自 `platform_settings.auth.session` | §8.21.10 会话 | 17、18 |
| D14 | **密码**：`argon2` crate，argon2id，m = 19456 KiB、t = 2、p = 1、输出 32 字节、盐 16 字节（`SecretRng`），PHC 字符串存 `users.password_hash`；校验在 `spawn_blocking` 中进行；参数低于当前值的 hash 在登录成功后重新计算（升级）。HIBP：`https://api.pwnedpasswords.com/range/<sha1 前 5 位>`，经 `infra-http`，默认关闭（`platform_settings.auth.password_policy.hibp = false`）；查询失败时按"未泄露"处理并 WARN（HIBP 是附加检查，不是认证路径） | §8.21.10 本地凭证 | 18 |
| D15 | **OIDC**：`openidconnect` 4，自实现其异步 HTTP client trait，内部用 `infra-http::OutboundClient`（`PoolKey` = provider origin，`UrlPolicy`：平台级 provider 用平台放行的内网例外 + 公网，组织级只用 `UrlPolicy::public_only()`）；discovery 与 JWKS 在 `IdentityDirectory` 中按 provider 缓存，discovery TTL 24 h、JWKS TTL 10 min、拉取失败可用过期副本 1 h；只用授权码 + PKCE S256；ID token 算法白名单 RS256/RS384/RS512/PS256/ES256/ES384/EdDSA，偏差 60 s | §8.21.4 OIDC | 20 |
| D16 | **JWT**：`jsonwebtoken`（只用其 RSA/EC/EdDSA 验签；`none` 与 HS* 在解析 header 后、取 key 前即拒绝）；`kid` 必填；未知 `kid` 触发每 provider 每分钟最多一次 JWKS 刷新；JWKS 最多 50 个 key（超出拒绝该 JWKS 并告警）；`exp - iat ≤ max_token_lifetime`（默认 24 h） | §8.21.8 JWT | 6、23 |
| D17 | **SAML 库（E-T21-0 取代原 adr_009 的 samael 决定）**：按 adr_034 用 `bergshamra-dsig`/`-keys`/`-xml`/`-c14n` `=0.11.1` 加 `uppsala =0.12.0`（只开 `rustcrypto`，关 `legacy-algorithms`、`post-quantum`、`pkcs11`），精确钉版本并 `cargo vendor` 到 `vendor/`，根 `[workspace] exclude = ["vendor"]`（R-11）；SAML 协议层在 `infra-identity` 自写；库的不安全默认值由包装层全部收紧（Task 21 逐条成测试）；包装层以 `SamlExpectations.now` 自行判定时间窗（R-12）；vendor 依赖只随阶段末进入 track A（协议第 6 条）；无系统 C 库；V1 不支持加密断言；Task 21 入口条件（musl 与 aarch64-linux 构建、xmlsec1 交叉对比、ADFS SHA-384/512 样本、其余候选库攻击样本）未满足时停止 Task 21 并向用户报告；出现 adr_034 触发条件时同样停止并报告（回退路径需要新 ADR，不在本计划内并行实现） | adr_034 | 21 |
| D18 | **真实 IdP = 本机 Keycloak**：本机没有容器运行时，Keycloak 由用户以发行版运行；测试经 admin REST 为每个用例建 realm `lgwtest-<wstag>-<case>`（client、用户、组、mapper、SAML client、签名算法），用例结束删除。Keycloak 在 loopback 上，平台级 provider 的 `UrlPolicy` 以平台内网例外放行 `127.0.0.0/8`；**组织级 provider 依 §8.21.2 ④ 不能访问 loopback**，因此组织级的协议端到端只验证"被拒绝"，组织作用域的 JIT/映射/域名逻辑在 `LoginOrchestrator` 层验收：其输入 `VerifiedAssertion` 是协议验证之后的 domain 值，Task 19 直接构造（与 P2 直接构造 `PrincipalFacts` 同理），平台级 Keycloak 端到端（Task 20、21）证明同一编排在真实 IdP 下成立 | §8.21.13"容器化的真实 Keycloak"；本机约束 | 1、19、20、21 |
| D19 | **SCIM 本地用例数据**：请求体取自 RFC 7644 §3.3、§3.5.2、§8 的示例与 Okta、Microsoft Entra 公开 SCIM 文档中的示例（每个 fixture 文件头注明来源 URL 与取用日期），作为规范 golden；真实 Okta/Entra 推送以 `LITELLM_TEST_MODE=record` 录制到 `fixtures/scim/{okta,entra}/`（脱敏后入库），回放用例在录制前按 live 规则跳过 | §8.21.13 SCIM；"不用模拟数据" | 26 |
| D20 | **webhook 对端**：custom auth webhook 与 custom SSO webhook 的对端是 test-suite 中按 §8.21.8 协议实现的真实 HTTP 服务（校验请求签名、按用例返回 allow/deny 并签名响应），它是本设计定义的协议的另一端，不是第三方产品的模拟 | §8.21.8；§11 | 1、24 |
| D21 | **onboarding token**：`aes-gcm` AES-256-GCM，key = 已有的 `KeyRing::derive_subkey(kek, SubkeyPurpose::Onboarding)`（info = `"litellm-subkey-v1|onboarding"`，§8.13 派生格式，R-4），明文 `{invitation_id, exp}`（JSON），token = base64url(12 字节 nonce ‖ 密文)；校验依次尝试 active 与 target KEK（KEK 轮换期间仍有效），过期 15 min；只给 `SubkeyPurpose` 加 `Onboarding` 变体，不新增派生函数或字节类型 | §8.23.23"KEK 派生子密钥"；预检 R-4 | 27 |
| D22 | **DNS TXT**：`infra-http` 新增 `TxtResolver`（`hickory-resolver`，系统配置，超时 5 s），`app` 经 `ports::identity::DnsTxtResolver` 使用；挑战值 `litellm-verify=<base64url(16 字节 SecretRng)>` 存 `org_email_domains.challenge_token`；任务 `domain_claim_verify`（10 min，选主）逐个检查 `pending` 认领；platform_admin 可人工批准（离线部署） | §8.21.5 域名认领 | 22 |
| D23 | **IdP 元数据刷新不设任务**：discovery（24 h）、JWKS（10 min / 1 h 过期副本）、SAML IdP metadata（存 DB，管理员更新）均为 `IdentityDirectory` 的进程内缓存，不进 JobScheduler；`POST identity-providers/{id}/jwks/refresh` 强制刷新本实例并 bump 全局 revision 使其他实例清缓存 | §8.21.4"每 24h 刷新"；§8.16 未列该任务 | 16、20、23 |
| D24 | **FeatureId 写入矩阵的范围**：domain 层对 42 个 FeatureId 逐一以代表性 `GatedConfig` 测试 Create/Expand/Narrow/Delete 四类判定（纯函数，全部覆盖）；app 层门控只在 P6 拥有写入点的特性上验收（`saml_sso`、`org_idp`、`scim`、`jwt_auth`、`jwt_key_mapping`、`oauth2_introspection`、`custom_sso_webhook`、`scoped_ip_allowlist`、`key_route_acl`）；其余特性的写入点在所属阶段实现时**必须**经 `app::license::Gate::check_write`（对照表"其他阶段"列逐项注明） | §8.17.14"三种 behavior 矩阵" | 2、30 |
| D25 | **D-P4**（R-6）：在 `app/src/admission/mod.rs` 的 `admit` 中、同步函数 `priority_scope` 之前 `await gate.runtime(PriorityReservation, "model_group:<id>")`，结果作为参数传入 `priority_scope`；`Gate` 为非泛型 `Clone` 类型，`AdmissionParts` 加 `gate: Gate`；`Skip` → 按公平份额（不执行该 group 的优先级份额），每 `(feature, group)` 每小时一条告警并计数；model group `admission` 的管理写入门控在 P10 的 model group 写用例中经 `Gate::check_write` 实现 | A.3.3.1 D-P4；§8.17.4 表 C | 30 |
| D26 | **§8.17.13 outbox 延迟投递 → P8**：P6 没有任何集成投递 worker；`event_outbox` 的 `feature_id`、`deferred_unlicensed` 列与投递侧逻辑随 P8 首个受控集成落地（P8 必须用 `Gate::runtime`）。P6 提供 `entitled()` 与 `Gate` | §8.17.13；YAGNI（无消费者的列是死 schema） | 32（对照表） |
| D27 | P2 `DeferredEffect::OauthGrantsRevoked` 的执行在 P7（授权服务器在 §8.10.12）；P6 只负责会话：禁用用户、角色变更、密码修改、IdP 移除均递增 `session_epoch`（P2 的 `disable_user` 已递增） | §8.21.10、§8.10.12 | 18、19 |
| D28 | `custom_public_routes`、`request_callback_override`、`guardrail_*`、`scoped_*`、`ent_guardrail.*`、`callback.*`、`alert.*`、`email_branding`、`ui_customization`、`auto_router`、`projects`、`worker_registry`、`admin_mcp`、`console_admin_assistant`、`enforced_params`、`key_duration_policy`、`passthrough_route_acl`、`team_metadata_validation_hook`、`mcp_idp_token_exchange` 的运行时与写入接线在其能力所属阶段（P3/P4/P7/P8/P9/P10），P6 交付 domain 定义与 `Gate` | 路线图 A.3.12"各能力在所属阶段" | 32 |
| D29 | A.2-g24 的 `/sso/cli/start`、`/sso/cli/complete/{login_id}`、`/sso/cli/poll/{key_id}` 由 §8.10.12 授权服务器承接 → P7（附录状态在 P6 记"实现中"）；`/scim/v2/placeholders` 与 `/scim/v2/placeholders/{user_id}/merge` 对应 `GET /admin/v1/user-identities` 与 `POST /admin/v1/user-identities/merge`（P6） | §8.21.14 公共端点表 | 28、29、32 |
| D30 | `POST /auth/v1/local/login` 默认直接设置会话 cookie；请求体 `{"response": "code"}` 时改为返回一次性登录码（60 s，`login_code:*`），`POST /auth/v1/local/exchange` 以登录码换取会话 cookie（对应旧 `/v3/login/exchange`，供不能直接接收跨源 cookie 的 console 开发服务使用） | §8.21.14 未定义 exchange 语义 | 18、28 |
| D31 | 两层退出（见"P6 退出条件"）；Keycloak 组属于核心 | 同 P1/P2 D31 | 33 |
| D32 | **验签顺序**：解析信封 → 查 `key_id`（未知、属于 `revoked_key_ids` 或 purpose 不符即拒）→ `verify_strict(prefix ‖ payload)` → 反序列化 payload → 检查 `issued_at` 落在该 key 的签发窗口 → `crit` → `install_id` → 吊销。与设计原文"先查签名时间窗再验签"相比，把时间窗检查移到验签之后，以保持"验签前不解析 payload"的不变量 | §8.17.3 两句之间的矛盾 | 3、10 |
| D33 | `event_outbox.kind` 增加 `license`（`LicenseOverLimit`、授权状态与每日告警、`license_feature_blocked`/`skipped`、`license_clock_rollback`）与 `identity`（`scim_change_guard_tripped`、登录跨来源递增延迟告警、`platform_admin` 保护告警、IdP 熔断告警）；`metadata` 含 `alert_type`（A.3.8 新告警类型名）。告警的路由与投递在 P8 | §8.17.12、§8.21.7；P2 D21 | 7、8、14、26 |
| D34 | `CredentialKind` 增加 `IdentitySecret`（OIDC/introspection 的 client_secret、webhook HMAC 密钥，载荷为单个 secret 字符串）与 `SamlSpKeypair`（PEM 私钥 + 证书链）；mTLS 客户端证书复用已有 `TlsClient`；Task 8 的 DDL 原地把 `identity_secret`、`saml_sp_keypair` 并入 `credentials.credential_kind` CHECK，枚举变体在 Task 16 第一步落地（R-2）。`identity_providers` 用 `credential_id` 与 `aux_credential_id` 两列引用（每种 kind 的含义由 domain 定义：OIDC/introspection → client_secret；SAML → SP 签名/解密 keypair 与轮换用的第二 keypair；webhook → HMAC 与可选 mTLS） | §8.21.2"secret 只能通过 credential_id 引用" | 8、16 |
| D35 | P6 后台任务：`license_clock_tick`（5 min，选主）、`license_state_record`（60 s，选主，D6）、`license_usage_reconcile`（每日 00:30 UTC，选主）、`domain_claim_verify`（10 min，选主，D22）；`license_evaluate` 为每实例本地循环（D6）。全部 `admin_only = false`（授权与域名状态对所有角色都必须推进） | §8.16 表 | 14、22、31 |
| D36 | A.2 `/health/license` 由 `GET /admin/v1/license` 承接（不保留旧路径别名，§2.1；设计 §16 "`/health/license` 别名"删除项） | §8.17.15、§2.1 | 29 |
| D37 | SCIM token 格式 `scim-<prefix8>-<secret32>`（base62，复用 P2 `domain::keys` 的字符表与拒绝采样）；只存 sha256 与 prefix；每 provider 有效 token 至多 2 个（插入时在 provider 行锁下计数） | §8.21.7 token | 26 |
| D38 | **JIT 与 email 唯一**：`users_email_live` 唯一索引保留；JIT 开户时 email 已被其他用户占用 → 登录失败 `email_in_use`（对外文案"无法自动开户，请联系管理员"），不链接、不建第二个用户；管理员可经邀请或 `user-identities/merge` 处理 | §8.21.4"禁止按 email 自动关联" 与 P2 唯一索引 | 19 |
| D39 | `users.idp_subject`（P2 DDL 中未被任何代码使用）由 `user_identities` 取代，P6 删除该列 | §8.21.4 以 `(provider_id, subject)` 查 `user_identities` | 8 |
| D40 | **bootstrap 设置首个管理员密码**：`POST /admin/v1/bootstrap` 请求体 `{email, password}`，密码经策略校验后以 argon2id 在 bootstrap 同一事务写入 `users.password_hash`；否则首个 platform_admin 无法登录 console | §8.1 bootstrap；§8.21.10 | 18 |
| D41 | **计数器始终维护**：`license_usage` 的计数在任何授权状态下都随实体写入维护（community 下不执行限制），保证导入授权时计数正确；口径：`users` = 未删除、`status = active` 且非 ServiceAccount 的用户，`orgs`/`teams` 排除 `is_system`，`idp_users` = 有至少一条受控通道链接（`user_identities.channel ∈ {saml, org_idp, scim, jwt, custom_sso}`）的 billable user | §8.17.9 | 8、15 |
| D42 | **SCIM 熔断计数放在 PG**：`scim_change_guard` 每 provider 一行，保存 15 个 1 分钟桶（`buckets jsonb`）、`tripped_at`、`approved_until`、`threshold_min`（默认 50，≥ 1）、`threshold_pct`（默认 0.10，0 < p ≤ 1）；破坏性写事务在业务行之前 `FOR UPDATE` 该行、以 domain 函数判定是否超限并累加，保证并发下不越过阈值且与业务写同事务提交 | §8.21.7 熔断；多实例一致 | 8、26 |
| D43 | SCIM 组：新增 `scim_groups`（`id, provider_id, display_name, team_id NULL, version, deleted_at`）与 `scim_group_members`（`group_id, user_id`），记录平台级 provider 未链接 team 的 Group 及其成员（`GET /Groups` 必须能返回它们）；`scim_group_links` 为管理员配置的 external group → team | §8.21.7"否则只记录 Group" | 8、26 |
| D44 | `key_route_acl` 的数据：`api_keys.allowed_routes text[]`（NULL = 不限制）与 `platform_settings.auth.admin_only_routes`（只允许带 `admin:*` scope 的 key 调用的推理路由前缀）；路由匹配为精确路径或以 `/*` 结尾的前缀 | §8.17.4 表 A `key_route_acl` | 8、25 |
| D45 | `GET /admin/v1/license/gated-configs` 的来源注册：`app::license::GatedConfigSource` trait（每个拥有受控配置的仓储实现一次，返回 `(feature, owner_org, object_kind, object_id, summary)`）；P6 注册身份 provider、组织/key/SCIM token 的 `allowed_cidrs`、key `allowed_routes`、`jwt_key_mappings`；后续阶段为其受控配置追加实现 | §8.17.15 | 13、29 |

## 文件结构

```
/
├── Cargo.toml*                              # members + 3 个新 crate；exclude = ["vendor"]（R-11）；workspace 依赖；[patch.crates-io] 指向 vendor
├── vendor/                                  # cargo vendor 的 bergshamra-*、uppsala、kryptering 源码（adr_034）
├── config/license/production-keys.toml      # 生产验签公钥清单（D8；P6 允许为空）
├── scripts/schema.sql*                      # 授权块（Task 7）、身份块（Task 8）
├── docs/adrs/adr_033_offline_license_mechanism.md   # 设计 ADR-030（Task 32）
├── crates/
│   ├── domain/src/
│   │   ├── license/{mod.rs, feature.rs, gate.rs, document.rs, select.rs, limits.rs, clock.rs}
│   │   ├── identity/{mod.rs, provider.rs, mapping.rs, login.rs, network.rs, password.rs, session.rs, throttle.rs, jwt.rs, webhook.rs, scim.rs}
│   │   ├── authz.rs*  net.rs*  credential.rs*  admission/scopes.rs*  lib.rs*
│   ├── ports/src/{license.rs, identity.rs, sessions.rs, auth.rs*, tenancy.rs*, keys.rs*, lib.rs*}
│   ├── app/src/
│   │   ├── license/{mod.rs, evaluator.rs, service.rs, gate.rs, jobs.rs}
│   │   ├── identity/{mod.rs, directory.rs, api_auth.rs, local.rs, sessions.rs, login.rs, sso.rs, providers.rs, domains.rs, scim.rs, onboarding.rs}
│   │   ├── auth/mod.rs*  auth/bootstrap.rs*  admission/mod.rs*（R-6）  lib.rs*
│   ├── infra-license/  (新)  src/{lib.rs, envelope.rs, keys.rs, verifier.rs}
│   ├── infra-identity/ (新)  src/{lib.rs, http_bridge.rs, oidc.rs, jwks.rs, introspection.rs, webhook.rs, password.rs, hibp.rs, saml/{mod.rs, guard.rs, verifier.rs, metadata.rs}}
│   ├── license-signer/ (新)  src/{lib.rs, pkcs11.rs, sign.rs}
│   ├── infra-postgres/src/{license.rs, identity.rs, logins.rs, scim.rs, invitations.rs, tenancy.rs*, auth.rs*, keys.rs*, lib.rs*}
│   ├── infra-redis/src/{sessions.rs, flow.rs, login_throttle.rs, lua/login_throttle.lua, lib.rs*}
│   ├── infra-http/src/{txt.rs, lib.rs*}
│   ├── infra-secrets/src/keyring.rs*                # SubkeyPurpose::Onboarding（R-4）
│   ├── api-http/src/{auth.rs, client_ip.rs, session.rs, auth_v1.rs, onboarding.rs, scim.rs, admin/{mod.rs, error.rs, extract.rs, bootstrap.rs, license.rs, identity.rs, invitations.rs, me.rs}, lib.rs*}
│   └── server/src/{startup.rs*, config.rs*, identity_wiring.rs}
├── xtask/src/{main.rs*, license_keys.rs}  xtask/Cargo.toml*
└── tests/test_suite/
    ├── Cargo.toml*  ENVIRONMENT.md*
    ├── src/{keycloak.rs, browser.rs, license_keys.rs, webhook_peer.rs, lib.rs*}
    ├── fixtures/{license/test_keys.toml, scim/{rfc7644,okta_docs,entra_docs,okta,entra}/*.json}
    └── suite/{domain/{license.rs, identity.rs, authz_identity.rs}, infra_license.rs, infra_identity/{mod.rs, oidc.rs, saml.rs, jwt.rs, webhook.rs, password.rs},
               infra_postgres/{license.rs, identity.rs, scim.rs}, infra_redis/sessions.rs,
               app/{license.rs, identity/{mod.rs, api_auth.rs, local.rs, login.rs, sso.rs, domains.rs, network.rs, scim.rs, onboarding.rs}},
               http_identity/{mod.rs, auth_v1.rs, scim.rs, onboarding.rs, admin_license.rs, admin_identity.rs, admin_invitations.rs},
               server/{mod.rs*（STARTUP_STEPS）, p6_wiring.rs}, xtask/{license.rs, single_api_authenticator.rs},
               app/{tenancy.rs*, cascade.rs*, auth.rs*}（签名迁移，R-16）}
```

依赖边（全部在 §5.2 白名单内）：`domain::license::document::KeyPurpose` 为 `ports::license` 与 `license-signer` 共用（R-1，`license-signer` 不依赖 ports）；`infra-license → ports, domain, util`；`infra-identity → ports, domain, util, infra-http, infra-secrets`；`license-signer → util, domain, infra-license`；`xtask → license-signer`；`server → infra-license, infra-identity`；`test-suite → infra-license, infra-identity, license-signer`。

## 预检裁定（执行前）

来源：`.superpowers/sdd/2026-11-02-rust-rewrite-p6-identity-sso-license/preflight-scan.md`（只读扫描，计划 @ `7c5c1f34aa`，P3 计划 @ `3588e1e34d`）。控制方已接受 R-1…R-17（具约束力）；均为 **[设计方决定]**，改变设计语义的条目在 Task 32 回写。

| # | 裁定（what） | 理由（why） | 代价（若不改） | 落地位置（where） |
|---|---|---|---|---|
| R-1 | `KeyPurpose { License, Srl }` 定义在 `domain::license::document`；`ports::license` 与 `license-signer` 都引用 domain | `xtask deps` 不允许 `license-signer → ports`；domain 是 SSOT | Task 11 `xtask deps` 失败，或同一枚举两条路径 | Task 3、10、11 |
| R-2 | Task 8 DDL 原地把 `'identity_secret','saml_sp_keypair'` 并入 `credentials.credential_kind` CHECK；`CredentialKind` 两个新变体与其名称往返用例在 Task 16 第一步落地 | DDL 与 domain 枚举同步 | provider 创建在 PG 层失败；需二次 `chore(db)` 与二次 cherry-pick | Task 8、16、D34 |
| R-3 | `AuthError::{LicenseRequired { feature }, Unavailable, CsrfFailed}` 三个变体在 Task 9′ 一次加齐；P3 Task 24 的 §6.5 映射表显式列出三者；状态码与 code 只由 P3 T24 的单一映射函数给出，Task 29 `AdminError` 只换管理信封 | P3 T24 的穷举用例与 §6.5 是 SSOT | P3 T24 在 A 上被打破三次；两份状态表分叉 | Task 9′、18、23、29，共享文件清单 |
| R-4 | onboarding token 复用已有 `KeyRing::derive_subkey(kek, SubkeyPurpose)`，新增 `SubkeyPurpose::Onboarding`（info = `"litellm-subkey-v1|onboarding"`）；删除原计划的 `Keyring::derive_subkey(info)` 与 `util::secret::SecretBytes` | §8.13 派生格式已有单一实现（P3 P-5 同一裁定） | 两套 HKDF 派生并存，违反 SSOT | Task 27、D21、Task 32（§8.23.23） |
| R-5 | `api_http::auth::credentials(&HeaderMap) -> Result<Option<Credentials>, AuthError>`（含 `x-litellm-api-key` 与 `Authorization` 不一致 → 401）与 `api_http::client_ip::request_context(..)` 由 Task 9′ 交付（单一副本），P3 Task 25 与 P6 Task 28、29 调用 | D3 单一入口延伸到 HTTP 层 | 两套提取规则分叉 | Task 9′、28、29 |
| R-6 | D-P4 接入点为 `app/src/admission/mod.rs` 的 `admit` 中、`priority_scope` 之前 `await gate.runtime(..)`，结果作为参数传入 `priority_scope`；`Gate` 为非泛型 `Clone` 类型；`AdmissionParts` 加 `gate: Gate`，Task 30 迁移 P3 T26 的装配点 | 份额入口是同步的 `priority_scope`（不在 `gate.rs`），同步路径不能写 outbox | 改错文件或在同步路径阻塞；`Gate` 泛型化会改变 P3 `PipelineServices` 类型 | Task 30、D25 |
| R-7 | 无 key Principal 语义固定（见 Task 9′）：`key: None`、`key_admission = KeyAdmission::default()`（team 设置生效）、`scopes` 在 T9′ 恒为 `{Inference}`、由 Task 23 的 scope 映射扩展；新增 `Caller::External { user: Option<UserId>, method: AuthMethod, scopes: BTreeSet<KeyScope> }`，Task 4 的 authz 矩阵覆盖它（管理动作只在含 `admin:*` scope 时按 grants 授权）；P3 T6 `affinity_key` 改收 `Option<ApiKeyId>` | `Principal.key_admission/scopes/subject` 非可选，原 T9"其余字段不变"无法成立；T23 管理调用需要 Caller | 后补 Caller 变体触动全部 `authz` match，并影响 P3 T16 | Task 4、9′、23，D2 |
| R-8 | P6 移到 track C（`feature/rust-rewrite-trackc`，自 A HEAD）；C 只吸收 A；T7/T8 串行 cherry-pick 到 A；T9′ 扩充并前移到 Task 2 之后，开工门 P3 T7 在 A、完成门早于 P3 T16 开工；T9′ 定义认证 trait，P3 `PipelineServices` 对 trait 泛型；T30/T31 在 P3 T26 之后；SAML vendor 依赖（原 samael，E-T21-0 改为 bergshamra 系列）只随阶段末合入 A | track B 正跑 P3 轨 B；让 P3 Part A 在最终接口上一次写成 | P3 T21/T24/T25/T26 在 A 上返工；B 上互相覆盖提交 | Global Constraints、轨道与合并协议、执行顺序、Task 9′ |
| R-9 | Task 33 的门禁不用裸 grep，改为 test-suite 用例 `xtask::single_api_authenticator`：读取 `crates/api-http/src` 与 `crates/app/src/inference` 源码，断言除 `app::identity::api_auth` 外无 `Authenticator::authenticate`/`authenticate_admin` 调用 | hook 拦截裸 grep；原范围漏掉 P3 app 层 | 门禁形同虚设 | Task 9′（用例先写）、33 |
| R-10 | 检查点规则与 P3 对齐："红" = `cargo check -p litellm-test-suite --tests` 编译失败；每任务一次过滤测试；完整门禁只由控制方在合并检查点执行；预算改为 29 次测试运行 | 用户"不要频繁编译"；三轨共用一把锁；SAML 依赖（原 samael，E-T21-0 后为 bergshamra 系列）增加构建成本 | 测试构建翻倍、锁等待拖慢 P3 | Global Constraints、编译次数预算、全部任务的 Step 2/4 |
| R-11 | 根 `[workspace] exclude = ["vendor"]`；Task 21 以 `cargo metadata --format-version 1` 断言 workspace members 不含 `bergshamra-*`、`uppsala`、`kryptering`（E-T21-0 由 samael 改为这些 vendor 依赖）；vendor 依赖只随阶段末合入 A | 第三方源码不受本仓库 lints/fmt 门禁 | clippy/fmt 全量门禁在 A 上失败；P3 提前背上第三方 vendor 的编译成本 | Task 21、协议第 6 条 |
| R-12 | `BergshamraSamlVerifier`（E-T21-0 更名自 `SamaelVerifier`）自行以 `SamlExpectations.now` 判定 NotBefore/NotOnOrAfter/IssueInstant；`bergshamra` 只做 XML-DSig 验签、不做 SAML 时间校验，因此无需像 samael（Task 0 Step 3 曾确认其硬编码 `Utc::now()`）那样配置或关闭库自身的墙钟检查 | 边界用例以 `Clock` 驱动 | 用例不确定或时间窗与设计不一致 | Task 0、21 |
| R-13 | app 层授权时间边界用例余量 ≥ 5 min（如 `not_before = pg_now + 10 min`）；1 s 边界只在 Task 3 的 domain 用例（显式 `t_eval`） | 构造与评估之间有真实时间流逝 | 高负载下随机失败 | Task 13、14，D7 |
| R-14 | `tid` 钉扎改为 domain 用例（Task 5 `email_trusted`/配置校验）+ Entra live；Keycloak 只测 `hd` | Keycloak issuer 不满足 `TenantPinned` 前提 | 用例无法实现或被迫放宽校验 | Task 5、20 |
| R-15 | stale-JWKS 用例的 realm 设 `accessTokenLifespan = 2h`（≤ `max_token_lifetime_s`） | 默认 5 min 令牌会先过期 | 断言了错误的拒绝原因 | Task 23 |
| R-16 | 补 Files：Task 15 加 `suite/app/{tenancy.rs, cascade.rs}`；Task 18 加 `suite/app/auth.rs`；Task 25 加 `crates/ports/src/keys.rs`、`crates/infra-postgres/src/keys.rs`（含轮换复制新列）；Task 31 改 `suite/server/mod.rs` 的 `STARTUP_STEPS` 常量；Task 1 的 `Realm` 改为显式 `async fn delete(self)`，`Drop` 只对未删除的 realm 记 WARN | Files 完整性；`Drop` 不能 `.await` | 执行时临时扩大范围、撞 P3 非加法文件；realm 泄漏 | Task 1、15、18、25、31 |
| R-17 | Task 0 把 Keycloak 26.x + JDK 21 与系统库安装列为"需用户动作"并立即报告（不并入"G3/live 未决可继续"的常设授权）；不阻塞两者都不需要的任务（见"用户依赖与受阻任务"表）。**E-T21-0 修订：系统库部分取消（SAML 改走纯 Rust，adr_034），只保留 Keycloak 26.x + JDK 21** | D31 把 Keycloak 定为核心；系统库改动本机环境 | 跑到 Task 20 才发现核心退出不可达 | Task 0、执行顺序 |

预检中的其余 X 项（X6、X8、X10–X13）已并入"轨道与合并协议"与共享文件清单；nit（`Gate::check_write` 的返回类型记法、共享文件表中 `resolver.rs` → `txt.rs`）已直接修正。

## 执行期裁定（回写）

执行中改变设计语义或范围的裁定逐条列出（编号 `E-T<任务>-<序号>`），合并前同步回写设计文档与本计划对照表。

| # | 来源 | 裁定 | 改动的设计章节 / 路线图 |
|---|---|---|---|
| E-T0-1 | Task 0 Step 1 | **P2 核心退出状态**：P2 execution ruling E-T25-1 确认工程门禁全部通过（1604 passed / 0 failed），但 P2 **核心退出未成立**（正式 G3 测量未做、live 验收保持"实现中"）。E-G3-1 记录用户 2026-11-02 决定"临时解除暂停，继续往下做"。P6 入口按与 track A 的 P3 同一前提继续（adr_007 §2 环境上的正式事务级 G3 测量仍是 P2 退出前提，不达标 → §15 评审，相关任务可能返工；含 HTTP 项的延迟门槛在 P3 测量，不达标阻塞 P3 退出） | P2 计划 E-G3-1、E-T25-1、E-FR-1；adr_022 |
| E-T0-2 | Task 0 Step 3 | **[samael 路线已被 E-T21-0 取代，本条仅作历史记录，其中的 samael 发现与系统库安装要求不再适用]** **adr_009 重跑评估（2026-11-02）**：① samael 0.0.22 仍为最新（2026-07-07 发布，未 yank，846 120 次下载，+6 028 较 2026-11-01）；② RustSec 与 GitHub 安全公告仍为空（404）；③ **Issue #82（xmlsec 1.2.3x 兼容）仍 OPEN**（2026-03-12 开启，最后更新 2026-05-18，有提交引用但未关闭）—— 0.0.22 在 xmlsec 1.2.3x 下签名验证因未注册子节点 ID 失败，影响 Response+Assertion 双签名场景；④ **PR #90（AES-192/256）仍 OPEN**（最后更新 2026-04-29，未合并）—— 0.0.22 只支持 AES-128-CBC/GCM，IdP 配置 AES-256 将失败；⑤ **DTD/外部实体处理未显式禁用**：0.0.22 `src/crypto/xmlsec/mod.rs` 使用 `XmlParser::default()` 解析，未设置 `XML_PARSE_NOENT`/`XML_PARSE_DTDLOAD`/`XML_PARSE_NONET` —— Task 21 必须在 `SamlVerifier` 包装层加前置守卫（adr_009 defense #1：拒绝 `<!DOCTYPE`/`<!ENTITY`、256 KiB、深度与属性数上限）；⑥ **时间校验以墙钟进行**：`validate_assertion` / `validate_parsed_response` 全部硬编码 `Utc::now()`，`max_issue_delay`（默认 90 s）与 `max_clock_skew`（默认 180 s）可配置为更宽，但**不能注入自定义时间源** —— 确认 R-12：Task 21 的 `SamlVerifier` 包装层以 `SamlExpectations.now` 自行判定时间窗，samael 内部检查配置为更宽（如 300 s）以不干扰包装层判定。**adr_009 触发条件 #3（signature-wrapping 或 bypass bug）未出现**，#82 与 DTD 问题可经包装层防御，Task 21 不阻塞。P6 结束前需在本机 Homebrew 安装 xmlsec1（兼容 1.2.2x 或确认 #82 已修复的 1.2.3x+）、libxml2、libtool、llvm（libclang）、openssl 并设置 `LIBCLANG_PATH` / `OPENSSL_DIR` | adr_009；Task 21（§8.21.4 defense #1, #5, #6, #10）；设计 §8.21.4 时间窗部分（补充 samael 内部检查宽容度设定）|
| E-T0-3 | Task 0 Step 4 | **用户依赖缺失（R-17）**：**[①（系统库）已被 E-T21-0 取消，不再需要用户安装 Homebrew 系统库；Keycloak 26.x + JDK 21 的要求不变]** ① 系统库未安装：`pkg-config` 不可用、`xmlsec1` 不可用 → Task 21 起的全部构建（21、23、28–33）无法编译，排在其后的任务顺延，不影响 0–20、22、24–27；② Keycloak 未配置：`LITELLM_TEST_KEYCLOAK_URL` 未设置 → Tasks 1（两个 harness 用例）、20、21、23（JWT 与 introspection 用例）、28（`oidc_and_saml_full_browser_flows`）、30（`l1_core_capabilities_survive_every_license_state` 的平台 OIDC 部分）的 Keycloak 组用例在 local 模式记入 `skipped.tsv`，任务可完成实现与其余用例，但 **P6 核心退出不成立**（D31）。**用户需在 Task 21 开工前提供**：Homebrew `brew install pkg-config libxml2 libxmlsec1 libtool llvm openssl@3`；Keycloak 26.x + JDK 21 本机运行（`kc.sh start-dev` 或容器），设置 `LITELLM_TEST_KEYCLOAK_URL`、`LITELLM_TEST_KEYCLOAK_ADMIN_USER`、`LITELLM_TEST_KEYCLOAK_ADMIN_PASSWORD`。控制方已于 2026-11-02 告知用户 | 预检裁定 R-17；"用户依赖与受阻任务"表；"用户需提供"表前两行 |
| E-T2-1 | Task 2 复审 | Task 2 已提前建立 `LicenseId`（`ids.rs`）与最小 `Limits`（四个 `Option<u64>`，`Default` 全 `None` = 不限），与 Task 3 的 Interfaces 逐字段一致：Task 3 的 `limits.rs` 改为 Modify（扩展而非新建），不再添加 `LicenseId`；`classify_write` 的 `f` 参数按设计 §8.17.4 保留（各 FeatureId 的 expand 规则扩展点）；Task 9′ 的 `ipnet` 依赖项已在 Task 2 加入，改为 no-op；`ent_guardrail.*` 的 `scope()` 为 PlatformOrOrg（计划规定），使用方在 Task 16 前须确认其含义；Task 2 测试矩阵的代表性 GatedConfig 形状在 Task 16 接入各使用点时按实际形状补测；红灯步骤按 R-10 只要求 `cargo check` 编译失败，本次未观察到，记为流程偏差，不返工 | Task 3、9′、16 |
| E-T3-1 | Task 3 复审 | ① 生效选择必须按候选逐个判定，禁止以 `Candidate.id` 在映射表中查找排除结果（同 id 候选互相覆盖会使伪造候选绕过签名校验，或使合法候选被拒绝）；候选的 id 取自已解析（已签名）的 `parsed.license_id`，删除独立的 id 字段，使两者相等由类型保证；回归用例：伪造的同 id 候选在两种顺序下都不得生效；② 额度计数缺失时失败关闭（硬点不得因缺失而放行），优先让调用方必须提供全部计数（类型表达）；③ 吊销 `revoked_at <= t_eval` 生效、忽略未知字段（`crit` 为必须理解机制）、已知额度的 null = 不限、issued_at 平局取较大 `LicenseId`：接受，平局规则由 Task 32 写回设计；④ 交给后续任务的约束：Task 10 须拒绝 format 与 purpose 不符的信封；Task 12/13 须强制 SRL `sequence > stored`，并定义 `licenses.id`（uuid）与 `LicenseId`（ULID）的映射；Task 13 构造 Invalid 候选时解析未验证载荷，须在代码中写明仅用于诊断且不参与生效选择；Task 14 须按 DDL 正则校验 auto_router 能力名；签发端（Task 10/11）不得输出 null 额度；⑤ Task 3 修复后的接口以代码为准：`UsageAfter` 的四个核心计数为必填字段，`auto_router` 能力计数缺失时在未授权下拒绝、已授权下放行；Task 14 须对 `auto_router:<cap>` 行 upsert（DDL 只预置四个核心行，仅 UPDATE 会使首个社区版 auto router 被拒绝）；Task 12 须保证未移除授权的 `license_id` 唯一（导入时重复则拒绝并写审计），至少以确定的 ORDER BY 加载 | Task 3、10–14、32 |
| E-T4-1（Task 4 复审，**[设计方决定]**，安全） | ① 对**其他用户**的写操作须有角色上限（S-1）：`Target.owner_reach: Option<OwnerReach { OrgOnly, AlsoOtherOrgs, NotInOrg, Platform }>` 由 domain 函数从授权行计算，`None` 一律拒绝；org_admin 对 `Sessions`、`UserIdentities`、`JwtKeyMappings` 的写要求 `OrgOnly` 或 `AlsoOtherOrgs`（所有者无平台角色且在本组织内）；`JwtKeyMappings` 的 `target.org` 为被映射 key 所在组织，且受同一上限约束（否则 org_admin 可把声明映射到 platform_admin 所有的 key 而提权）；② 合并用户（S-2）：新增 `authorize_merge(subject, from, into)`，要求两个用户的 `owner_reach` 均为 `OrgOnly`，比设计 §8.21.12 的文字更严（合并会跨组织搬移身份链接与 key），Task 32 写回设计；`Action::MergeUsers` 不再单独放行；③ 邮箱域名撤销仅 platform_admin（`ApproveEmailDomain`），org_admin 的 Write 只覆盖认领与验证；④ platform_viewer 可读 `Invitations`（§6.2"只读一切"）；⑤ 新增 `AdminResource::GatedConfigs`（platform_admin/platform_viewer 全局读，org_admin 只读本组织，不可写）与 `Action::DebugLogin`（仅 platform_admin，§8.21.14）；⑥ `if let Caller::Key` 等匹配改为穷尽 `match`，未来 `Caller::External` 不得跳过 `key_gate`；Task 9′ 的 Interfaces 与 Step 1 须加入用例 `external_caller_needs_admin_scope_for_admin_actions`（R-7）；⑦ Target 构造约定（Task 16/18/22/27/29 遵守）：org_admin 访问 provider 绑定资源要求 `provider_scope == Org(target.org)`；`scim-group-links` 按 `RoleMappings` 授权；`ReadEntitlements`：任意会话允许，key 带 `admin:read`/`admin:write` 允许，只有 `inference` 的 key 返回 `MissingKeyScope(AdminRead)`，MasterKey 按 grants；任何用户无需角色可查看自己的身份链接、查看/吊销自己的会话；⑧ **Task 27 约束**：邀请已存在邮箱的用户时不得复用该用户并重置其密码（否则 org_admin 可经邀请链接接管 platform_admin 账号）；已存在用户经邀请只能在认证后接受成员关系，设置密码仅限尚无凭据的新账号 | Task 4、9′、16、18、22、27、29、32 |
| E-T4-2（Task 4 安全补充，**[设计方决定]**） | 修订 E-T4-1 ①：身份链接与会话是用户级资源，对同时属于其他组织的用户操作会跨租户影响；org_admin 对 `Sessions`、`UserIdentities`、`JwtKeyMappings` 的**写**一律要求 `owner_reach == OrgOnly`（与合并用户同一规则），`AlsoOtherOrgs` 的用户由 platform_admin 处理；读仍只要求目标无平台角色（`OrgOnly` 或 `AlsoOtherOrgs`）；自助路径（自己的身份链接与会话）不受影响；`owner_reach = None` 读写都拒绝 | Task 4、16、18、22、29 |
| E-T4-3（Task 4 复审第 3 轮，**[设计方决定]**，安全） | ① N-1：`Action::Read(JwtKeyMappings)` 不再有 `owner_user.is_none() \|\|` 捷径，与 Sessions、UserIdentities 共用 `owner_within`；ServiceAccount 所有的 key 按其绑定角色行 `(RoleGrant{role, Team(key.team)\|Project(..)}, Some(key.org))` 计算 `owner_reach`；`None` 一律拒绝；② N-2：`owner_reach` 先看角色再看作用域，平台类角色无论挂在何种作用域都得 `Platform`（畸形行失败关闭）；③ Target 构造约定以 `authz.rs` 中 `owner_reach`/`authorize_merge` 的 rustdoc 为唯一来源（本计划 E-T4-1 ⑦ 指向它），补充：列表接口逐行以各自的 `owner_reach` 判定并过滤，无 owner 的列表级 Target 被拒绝；GatedConfigs 的 `org` 取行的 owner_org，全局行为 `None`（org_admin 不可见）；DebugLogin 与 Target 无关，仅 platform_admin；④ `OwnerReach::` 字面量不得出现在 domain 与 tests 之外，Task 16/18/22/27/29 的复审逐一检查（不改成私有构造：Target 其他字段同样由调用方给出，newtype 只能挡住字面量这一种错误） | Task 4、16、18、22、27、29 |
| E-T9p-1（Task 9′ 复审，**[设计方决定]**，安全） | ① P2 `Authenticator` 的方法改名为 `authenticate_key` 与 `authenticate_key_admin`；R-9 扫描按完整标识符匹配这两个名字与 `Authenticator`，不再匹配 `.authenticate(`（避免 Task 29 `Sessions::authenticate` 误报，并堵住经别名调用 `authenticate_admin` 的绕过）；扫描器自检同步更新；② 新增端到端用例：无 key 的 Principal 仍被 team rpm 限额拦截（经 `gate.rs` 路径）；③ External 调用方的审计身份（`actor_kind` 与 `audit_id`）在 Task 23/24 为外部调用方开放管理 scope 之前裁定（当前无 key 调用方只有 `{Inference}`，不会产生管理审计）；④ 转给后续：MCP OAuthDelegate 模式下 `x-litellm-api-key` 与 `Authorization` 不同时不得一律 401，P7 以模式参数实现（不另建提取器）；冲突 key 头导致的 401 记日志（P3 Task 25）；首个挂载认证路由的任务启用 `ConnectInfo<SocketAddr>`（P3 Task 25/26） | Task 9′、23、24、29、P3 Task 25/26、P7 |
| E-T5-1（Task 5 复审，**[设计方决定]**，安全） | **统一原则**：被引用实体（team、邀请、用户）的组织归属一律是数据库事实，只由仓储按 id 加载后传给 domain 比较；持久化 JSON 与请求只放 id，不存派生的 org（不采用 `DefaultTeam { org_id, team_id }`：那会让比较对象成为攻击者写入的值）。① S-1：`MappingTarget::Team` 的 org 只能来自按 id 从 `teams.org_id` 加载的结果，契约写入 rustdoc；`effective_grants` 在评估时再查；Task 16 用例 `create_mapping_with_team_of_other_org_rejected`，Task 19/26 加仓储用例；② S-2：新增 `team_refs()` 与 `check_team_refs(cfg, scope, loaded_orgs)`（返回 `other_org`/`not_found`），Task 16 写入时调用，Task 23 登录时再调用；③ S-3：`InvitationMatch { user, org, user_home_org }`，`verified_domain_org: Option<OrgId>` 取代布尔；Org(org) 作用域只在 email 可信 ∧ invitation.org == org ∧ verified_domain_org == Some(org) ∧ user_home_org == Some(org) 时链接，平台作用域只要求 email 可信；§8.21.2 ③ 在 domain 执行，不留给 Task 19；④ S-4：http 只允许平台作用域 + loopback 主机（introspection 等会收到客户端凭证的端点同样适用）；⑤ I-1：补齐边界用例（SCIM window/threshold_min、JWT 86401、email_domains、sts.windows.net、`is_empty` 守卫、platform_admin 豁免位置）；⑥ I-2：SCIM 熔断 `threshold_min` 上限 100（§8.21.7"不得关闭"），Task 32 写回设计；⑦ 组织策略取用户 `home_org` 的策略（已有用户），JIT 新用户取 provider 所属组织的策略；⑧ webhook 不可放行的凭证头复用 `domain::controls::is_never_forwarded`（SSOT，覆盖 `x-goog-api-key` 等）；⑨ 接口偏差全部接受（Team(OrgId,..)、LoginMethod+email、EffectiveGrants、RoleDoesNotFitTarget→422、`max_role_allowed`、`UserStatus` 为唯一定义、`pinned_tenant`），Task 16/18/19/20/23/26/29 的 Interfaces 按此执行；`required_groups` 取 ALL，Task 32 写回设计 | Task 5、16、18、19、20、23、26、29、32 |
| E-T5-2（Task 5 复审第 2 轮，**[设计方决定]**，安全） | ① F-1：`policy_org` 返回 `Some(org)` 而 `org_policies` 中缺该组织时返回 `LoginDenied::PolicyUnavailable`（失败关闭；DDL 中 `auth_policy` 为 `NOT NULL DEFAULT '{}'`，缺项只能是调用方漏加载）；平台 JIT 不需要组织策略，照常放行；用例：已有用户、邀请链接、组织 JIT 在空表下均为 `PolicyUnavailable`，平台 JIT 放行；Task 19 的 `LoginLookup` 必须加载 home、邀请、provider 三个组织的策略；② `OrgAuthPolicy` 加 `#[serde(default)]`，使数据库默认值 `'{}'` 可反序列化（保留 `deny_unknown_fields`），用例覆盖 `{}` | Task 5、19 |
| E-T6-1（Task 6 复审，**[设计方决定]**，安全） | ① `admin_only` 更名为 `admin_route_permitted`（返回"允许"，避免调用方取反）；② `claims_acceptable(iat: Option<i64>, exp: Option<i64>, ..)`，`None` → `JwtRejection::MissingClaim`；拒绝 `exp <= iat`；③ `ThrottleParams`：`max_failures ≤ 100`，`window_s`、`ban_s ≤ 86 400`（§8.21.10 不得关闭限流）；④ 新增 `network::allowlist_entry_valid`（拒绝 `::ffff:0:0/96` 内的网络，不做规范化）与 `network::route_pattern_valid`（拒绝 `/v1/chat*` 这类写入后匹配不到任何路由的条目），Task 16、25 与 SCIM token 的所有写入路径以 422 拒绝；⑤ `session.rs` 夹住 `remaining`，`last_seen_at` 在未来不得延长会话；`ForbiddenField` 的攻击者可控键名截断/转义后再进日志；`return_to` 设长度上限；⑥ 路由匹配：`P/*` 也匹配 `P`；非规范路由一律拒绝（axum 不把尾斜杠匹配到同一 handler，不损失合法路由），Task 25 以原始 `uri.path()` 为 `ctx.route`（不用 `MatchedPath`），日志原因 `route_not_canonical`，补回归用例；⑦ Task 24：custom auth webhook 的响应签名须绑定到对应请求（签名载荷含请求 id 或 nonce），防 300 s 内重放；⑧ Task 32 写回：`P/*` 规则、限流上限、`required_groups`、`JwtRejection::NonPositiveLifetime` 等 | Task 6、16、23、24、25、32 |
| E-T7-1（Task 7 完成，**[设计方决定]**） | ① §8.17.7 的 `WHERE leader_epoch = $mine` 按 P1 既有 fencing 模式实现：Task 14 在写 `license_clock`（及其他选主任务写入）的同一事务内 `SELECT leader_epoch FROM job_runs WHERE job_name = $1 FOR SHARE` 并与自身 epoch 比较，不一致则放弃写入；`license_clock` 不加列；Task 32 把设计措辞改为指向 `job_runs.leader_epoch`；② `licenses.id` 是全部行唯一的主键（存放 ULID），因此已移除授权不能以同一 id 重新插入：Task 12 对**相同信封**（`envelope_sha256` 相同）的重新导入恢复原行（清空 `removed_at`/`removed_by`，写审计），对同 id 而信封不同的导入拒绝（`license_id_conflict`，写审计）；③ `license_usage` 的 CHECK 允许 `auto_router:<cap>`，Task 14 以 upsert 写入（E-T3-1 ⑤ 已满足） | Task 12、14、32 |
| E-T10-1（Task 10 复审，**[设计方决定]**，安全） | ① `TrustedKeys::new` 拒绝同一公钥出现在多个 key_id 或两种用途下（`KeySetError::DuplicatePublicKey`，§8.17.11：license 与 SRL 密钥必须不同）；域分离用例改为：SRL 密钥对 `signing_input(LICENSE_FORMAT, srl)` 签名并装入 SRL 信封 → `BadSignature`，不再双重登记；② 无效或小阶公钥在 `TrustedKeys::new` 时拒绝（`KeySetError::InvalidPublicKey`），解码后的 `VerifyingKey` 缓存复用；`embedded()` 解析失败时退回空集合并记 ERROR（不阻止启动，L-1：无可信密钥 = 无有效授权），Task 11 的指纹检查在 CI 中发现坏的内置密钥；③ 签发窗口为半开区间 `[from, until)`（比 §8.17.11 的闭区间严格，与 `until <= from` 的 EmptyWindow 一致；Task 11 签发端以同一验证器自检），Task 32 回写设计；④ 测试密钥辅助 `TestKeys` 的方法返回 `Result<_, SupportError>`，Task 1 对 `tests/test_suite/src/license_keys.rs` 为 Modify；⑤ 素数阶密钥下没有输入能区分 `verify` 与 `verify_strict`（小阶 R 两者都拒，小阶 A 先被 `is_weak` 拦截），保留 S+ℓ 用例作规范 S 检查 | Task 1、10、11、32 |
| E-T11-1（Task 11 复审，**[设计方决定]**，安全） | ① M1：`license-keys --check` 增加语义比对：`embedded()` 与 `production-keys.toml` 的每个公钥指纹不得等于任何测试夹具公钥的 sha256（字节数组、hex、路径任何写法都能拦住），回归用例覆盖"测试密钥以字节数组写入内嵌表"；② M2：infra-license 暴露内嵌条目；`--check` 比对完整条目（key_id、purpose、公钥、window），不只比指纹；`xtask license sign` 拒绝与内嵌条目不完全相等的 key（`--keys` 指向的清单只能是内嵌表的同一份内容），使 E-T10-1 ③ 的自检与发行版内嵌表一致；③ 签名前预检 `key.purpose` 与文档类型一致，不一致不送 HSM；PKCS#11 私钥同时要求 `CKA_NEVER_EXTRACTABLE` 与 `CKA_ALWAYS_SENSITIVE`；④ 接口改动接受（`sign_*` 第三参数 `&TrustedKey`、`Ed25519Signer::public_key()`、`Ed25519Verifier::verify_document`），Task 32 回写计划与设计；⑤ P6 期间 manifest 为空导致无法签发属预期（D8），P12 门禁要求非空；⑥ Task 12/13 的测试夹具改用三参数 `sign_license`，需要无效载荷或 null limit 的夹具用 `TestKeys::sign_envelope`；PKCS#11 live 路径待用户提供 token 后运行 | Task 11、12、13、32、P12 |
| E-T12-1（Task 12 复审，**[设计方决定]**） | ① `record_state` 只在 `stored == rec.from` 时接受：在同一事务写入状态转换和/或告警；不一致时什么都不写（状态、审计、outbox 均不写），返回枚举"未写入"；Task 14 的 `from` 必须取自其评估所用的同一份 `LicenseInputs` 快照；② 同 id 不同信封返回 `LicenseRepoError::IdConflict { id }`（Task 13 映射），拒绝审计在单独事务中写入（须在导入回滚后保留）；并发插入撞上 23505 时同样按冲突处理并写审计；③ 计数核对用例覆盖四个计数器，包括不计入的情形（platform_oidc 链接、已禁用的 SAML 用户、`is_system` 组织/团队）；④ 告警与回拨审计的去重日期用 `t_eval` 的日期，不用可能已回拨的 `transaction_timestamp()`；⑤ `audit_log(at)` 加索引（单独的 `chore(db)` 提交），启动时 `max(at)` 不做全表扫描；⑥ 计划规则：Task 15 更新多个 `license_usage` 行时按名称升序（`idp_users` 在 `users` 之前），锁顺序为实体 → 用量行（按名称）→ `license_state`；新增 auto-router 表的任务扩展 `CORE_COUNTERS`；Task 15 保证删除组织时在同一事务软删除其 team；Task 14 在计数核对后清除 `over_limit_since`；接口偏差全部接受，Task 32 回写 | Task 12、13、14、15、32 |
| E-T13-1（Task 13 评审，**[设计方决定]**） | 必修：① 导入与 SRL 导入按 P2 `keys.rs` 模式在同一事务内写幂等记录（repo 写路径接收 `&IdempotencyKey`）：同键同请求返回已存报告（`InFlightOrCompleted`），同键不同信封返回 `IdempotencyMismatch`；键长 1..=255 在 app 校验。应修：② 评估器启动立即评估一次，再每 60 s；③ SRL 序号等于已存值：信封 sha256 相同 → `AlreadyImported`（无操作），不同 → `SrlRollback`；小于 → `SrlRollback`；④ `grace_until` 由 domain 暴露单一实现，溢出返回错误不吞掉；⑤ Gate 先查 moka 缓存再格式化字符串；⑥ repo `Duplicate` 到 `LicenseError::Duplicate` 的映射按来源显式区分（license IdConflict 与 SRL）；⑦ 补测试：评估失败保留上一次（L-1）、启动即评估与 60 s 周期、批内 SRL 回退、未知 feature/limit 每代次 WARN 一次。小修：`WriteClass::as_str`；`Copy` 枚举方法取 `self`；`principal_id` 移到 `IdempotencyKey` 所在模块；DB 持续失败时告警任务按 dedup key 节流不重复派生。接受不改：Narrowed 写的审计失败阻断写入（审计完整优先，fail-closed）；批量导入非原子（`ImportReport` 逐项给状态）；Gate 小时去重用 PG `t_eval`；list/view 读最近一次评估（§8.17.15）；超清单的 `record_gated_write`、`record_feature_alert`、`alert(dedup_key)` 与删除重复 `hex`。错了的代价：① 若 P2 模式不适配，需在 repo 侧再调整事务边界 | Task 13、14 |
| E-T13-2（Task 13 复审 1，**[设计方决定]**） | 复审 Approved（1f84f2c6ac）。接受：批量非原子下幂等槽位键 = sha256(key‖序号)，每槽记整批摘要；并发同键阻塞于行锁后取已存结果（同 P2 `take_slot`）；单独 `import_srl` 不收幂等键（§8.17.15 只对 `POST /admin/v1/licenses` 要求，同序号同信封本身无操作），E-T13-1 ① 的"SRL 导入"按此解读；写入失败（Duplicate、SrlRollback）回滚不留槽位，错误不缓存。修复（第 2 轮）：① `alert_once` 无 runtime 时撤销其去重项，告警不得静默抑制一小时；② Gate 告警缓存容量恢复 10_000；③ `grace_end` 溢出用专门变体（`LicenseError::GraceOverflow`），不得归为 Persistence；④ 周期测试证明 60 s：`advance(59s)` 后评估次数不变，`advance(1s)` 后加一；补批内部分失败后重放的测试（已提交槽位重放、失败项重新执行）。错了的代价：多一个错误变体 | Task 13 |
| E-T14-1（Task 14 评审，**[设计方决定]**） | 评审 Approved（323f704c36）。接受：`clear_over_limit`（fence → 用量行 `FOR UPDATE` → `license_state FOR UPDATE`，与锁序一致，新超限不被误清；无有效授权跳过）；`admin_only` false/false/true（选主 + epoch fence + `stored == from` 保证多实例只写一次）；`From<LicenseRepoError> for RunFailure`；R-10 顺序偏差只记录（红证据为编译失败）。三个任务的服务端注册由计划第 1251 行所在任务负责。修复（第 2 轮，小修）：① `entering_lapsed_alerts_once` 加跨 UTC 日运行，杀死去掉 `from != Lapsed` 条件的变异；② 补测试：`clear_over_limit` 内的 fence（旧 epoch → Fenced 无写）与"无有效授权 → 跳过"分支；③ `Written` 只在状态迁移时记 from/to，去掉与 repo 重复的 info；`Stale` 只记一处；④ `over_limit` 不读 `idp_users` 列（若锁序需要则保留行锁，不选列）。Task 15 核对：`over_limit_since` 在同一事务内于用量 UPDATE 之后设置 | Task 14、15 |
| E-T15-1（Task 15 评审，**[设计方决定]**） | 评审：spec ❌（缺一项）。必修 M1：软超限（`AllowOverLimit`）在实体事务内写 `license.limit_exceeded` 审计（§8.17.12，覆盖表第 1327 行分给 Task 12–15）：`adjust_usage` 把 `&AuditEntry` 与 `LimitPoint` 传入 `enter_over_limit`；审计 id 通过 `IdGen` 取新值（`audit_log.id` 为主键，不得复用原 id，也不得直接 `Ulid::new()`）；action `license.limit_exceeded`，target_kind `license_usage`，target_id 为计数名，details `{counter, value, limit, point}`；`admin_create_over_limit_succeeds_and_enters_grace` 增加对该审计行的断言。应修 S1：补两个测试，两个并发创建同时在上限处只有一个越过 Reject 判定；第二次 bootstrap 不重复计数。小修：`adjust_usage` 拆分以不超过 50 行并只 `match` 一次。接受：额外的 `limits` 参数（同事务清除所需，Task 32 回写）、`Tenancy::new` 三参数及超清单测试文件迁移、bootstrap 计数放在 `PgPrincipalRepo::bootstrap`、`counter_cap` 公开、告警日期取 `t_eval`（E-T12-1 ④）、R-10 顺序偏差与高负载编译（只记录）。错了的代价：审计多一行，不影响已有行为 | Task 15、32 |
| E-T16-1（Task 16 评审，**[设计方决定]**） | 评审 spec ❌（缺 PEM 强度校验）。必修 M1（R-2）：`domain::credential` 增加纯函数 `validate_keypair_pem`，`SamlSpKeypair` 分支对内联值调用；拒绝非 PEM、非私钥、RSA < 2048、P-256/P-384 以外的曲线、空证书链；依赖纯 Rust 的 `pem-rfc7468`/`pkcs8`/`spki`（确定性解析，非 IO，domain 已有同类纯依赖）；`CredentialService` 的创建、读取、seed 三处经 `parse_payload` 单点调用；`secret://` 引用写入时无法检查，同一函数在 Task 21 `SpKeys` 加载时对解析后的值强制执行（写入 Task 21 Interfaces，RSA-1024 失败测试）。应修 S1：app 在读到 `current` 后若 `current.version != expected_version` 立即返回 `VersionConflict`（`update_jwt_key_mapping`、`patch_auth_settings`）；`delete_jwt_key_mapping` 的 repo 语句带授权时读到的 `key_id`：`DELETE … WHERE id = $1 AND key_id = $2`，0 行返回 `VersionConflict`；每条路径补"过期 version"测试。S2：`destination()` 用无冲突编码（长度前缀或 JSON 数组），测试 `("a=b","c")` 与 `("a","b=c")` 编码不同。小修 N1：`create_jwt_key_mapping` 与 `list_jwt_key_mappings` 先对 provider 做 permit，再做 kind 检查，不可区分他人 provider 与不存在的 provider；N2：`enabled=true` 时重新校验存量 config，无效则拒绝。N4（Role 排名手写）归 Task 5 范围，Task 32 记录。接受：D34 槽位表、组织级 mapping 仅 `org_admin`、幂等记录由 repo 同事务写入、`confirm_platform_role` 只对平台目标为 true、update 仅 patch 带 config 时重新校验（L-4）、discovery/JWKS 缓存（D23）推迟到 Task 20/23 随消费者加入（二者 Interfaces 写明缓存挂在 `IdentityDirectory`）、R-10 顺序偏差与测试次数（只记录，计 Task 32 预算）。错了的代价：domain 多一个纯 Rust PEM 依赖 | Task 16、21、23 |
| E-T17-1（Task 17 评审，**[设计方决定]**） | 评审 spec ✅、Approved，无必修。接受：签名调整（仅 `eval` + 小段 Lua、`touch` 返回 `bool`、`record_failure` 返回 `FailureOutcome { state, slow_alert }`，Task 17 Interfaces 回写）、限流语义（按来源总数或 pair 数达 10 即封禁 300 s；`record_success` 不清来源计数；跨来源同名只增延迟、不封禁，第 20 次告警一次）、sha256 进键与索引 TTL、`SET NX PX` 按应用时钟。应修（第 1 轮小修）：① `delete_for_user` 改为 SMEMBERS → 逐个删除会话 → 仅对已删成员 `SREM`，中途失败可重试；② `record_failure` 在 store 边界调用 `validate_throttle`，`window_s = 0` 等非法参数拒绝而非静默关闭限流；③ domain 增加 `normalize_login_name`（trim + 小写），store 与 Task 18 登录处同用；小修：`first_use` 的 `until` 加上限（超出按上限）；用户名在 sha256 前加长度上限；`src` 用 newtype 保证可放入 hash tag；`list_for_user` 遇到单条损坏记录时跳过并记 WARN，不使整体失败；测试：`case_keys` 循环 SCAN 到游标为 0、来源被封期间用户名计数不变、`Corrupt`/`Timeout` 映射。调用方约束（写入 Task 18/19/20/21 Interfaces）：`first_use` 返回 `Err` 时必须 fail closed；来源必须由可信 IP 经 `throttle_source` 得到；`Allowed { delay }` 仅用于失败响应，成功登录不延迟。D11 的 Redis 不可用进程内回退归 Task 18。红证据顺序偏差只记录。错了的代价：无 | Task 17、18 |
| E-T18-1（Task 18 评审，**[设计方决定]**） | 评审 spec ✅、Approved（附写回）。M1 接口写回（Task 19–24、28、29 以此为准）：`LoginRepo` 增 `password_hash(user)`、`upgrade_password_hash(user, phc)`，`set_password` 返回新 `session_epoch`；`change_password` 位于 `LocalLogin` 且带 `ctx`；`logout` 返回 `Result<Option<Url>>`；domain 增 `DUMMY_PHC`；`IdpError`、`LoginError` 如代码所示。D11 偏差裁定（回应 E-T17-1 的"进程内回退归 Task 18"）：不做进程内登录计数——任何成功登录都需要 Redis（建会话或写登录码），故限流或会话存储出错时在密码检查之前返回 `Unavailable`（fail closed，也避免 503 与 401 暴露密码是否正确）；读取既有会话遇存储错误返回 `AuthError::Unavailable`（spec §8.21.10 未规定，按 fail closed）。HIBP：D14 规定查询失败视为"未泄露"并 WARN，策略默认关闭、仅设置密码时触发，接受；需要严格模式时另加策略字段。org_admin 的 `list`/`revoke` fail closed 并推迟，§8.21.12 行"org_admin 查看本组织成员"未实现，登记到 Task 29/32 Interfaces。慢登录第 20 次告警目前仅 WARN，身份 outbox 告警的归属：Task 19（有 outbox 端口时接入）。Task 28 路由必须对登出要求 CSRF；SSO-only 用户（无本地 hash）不能设置首个本地密码，Task 28 注明。应修（小修一轮）：S1 `HibpClient` 注入基础 URL（`with_endpoint`），用回环桩离线测试：只发 5 位哈希前缀、带 `Add-Padding`、`count = 0` 解析；S2 `dummy_hash_has_current_parameters_and_never_matches` 断言 `DUMMY_PHC` 可解析且参数等于 hasher 的当前参数；N1 补测试：仅改 status 不改 epoch，旧会话也失效；N2 补测试：sso_enforced 组织的 platform_admin 仍受 IP allowlist 与限流约束；N6 `set_password` 返回的 epoch 若无使用方则收回（改回返回单元）或在改密流程中使用。S3 分支门槛前：`cargo build -p litellm-server` 后重跑 `server::` 过滤（startup、config、seed、`p2_wiring`）与 `xtask::deps`，计入 Task 33 门槛。错了的代价：无 | Task 18、19、28、29、33 |
| E-T19-1（Task 19 评审，**[设计方决定]**） | 评审 spec ❌，必修 M1：平台 JIT 在邮箱不可信（`email_verified` 不是 `Some(true)`）时仍把断言邮箱存入 `users.email`（NOT NULL 且唯一，邀请按它找用户），攻击者可占用 `victim@corp`，使真正的主人得到 `EmailInUse` 且发给该邮箱的邀请落到攻击者账号。裁定：邮箱不可信时，JIT 用户不使用断言邮箱，改用占位邮箱 `<ulid>@jit.invalid`（新 ulid），不参与 `EmailInUse` 与邀请匹配；断言邮箱只保存在身份链接记录里；补测试（断言邮箱等于已有用户邮箱时，主人仍能登录，邀请不落到 JIT 用户）。应修：S2 域名无法解析时事务内复核返回 `Raced`，不跳过；S3 补软超限登录测试（`license.limit_exceeded` 审计加告警各一条）；S4 `users.platform_role_granted_by_provider_id` 加 CHECK 与 `platform_role` 关联（`platform_role` 为空时该列必为空），所有手工写 `platform_role` 的路径同时清除该列。接受：S1 SSO-only 部署最后一个 platform_admin 的保护只认带密码哈希的 active platform_admin，故此类部署无法经同步降级平台角色（fail closed，严于 §8.21.6；Task 28/33 评估是否从引导配置传入 `break_glass_available`）；`SsoWebhookClient` 的 `hmac_key` 参数写入 Task 24 Interfaces；`NoSsoWebhook` 在 Task 24 接入真实客户端之前，配置了 webhook 的 provider 的 SSO 登录一律 `WebhookFailed`；未授权的 webhook 按 §8.17.4 `block_request` 返回 `WebhookFailed`；`LastPlatformAdmin` 与 `Raced`（重试上限 2）；邀请链接时同事务消耗邀请并建立其成员关系；R-10 顺序偏差只记录。错了的代价：占位邮箱用户无法被邀请，需管理员手工处理 | Task 19、24、28、33；`users` DDL（S4 CHECK）；设计 §8.21.6 |
| E-T22-1（Task 22 评审，**[设计方决定]**） | 评审 spec ✅、Approved，无必修，4 条应修。接受：合并时 org_admin 对有平台角色/不存在/跨组织的用户一律得 `Forbidden`（无侧信道）；`MergeError` 增 `Inactive`/`NotFound`；IDN 顶级域（`xn--…`）不可认领是已知缺口（fail closed，非安全取舍；放开需改 CHECK 与 `claimable`，punycode 规范化已统一），登记；DNSSEC 不做（影响限于该域名的组织 JIT，且 JIT 仍需受信断言，E-T21-0b）；`infra-http` → `ports` 依赖允许；`hickory-resolver` 沿用 workspace 现有版本，Task 33 门槛前跑 `cargo outdated`/`cargo deny` 复核；两个 live DNS 用例在分支合并前用 `LITELLM_TEST_NETWORK`、`LITELLM_TEST_DNS_TXT_DOMAIN`、`LITELLM_TEST_DNS_TXT_TOKEN` 跑一次。应修（一轮小修）：① 合并时源用户在他组织 IdP 或平台 IdP 上的链接，非 platform_admin 的发起者一律拒绝（与解除链接的权限一致），补测试；② 合并同事务迁移 `scim_external_ids`、`scim_group_members` 到目标用户，并处理源用户的待处理 `invitations`（改挂目标用户或作废，择一并写明），Task 26 须写明：SCIM 永不重新激活 `disabled` 用户（合并把源设为 `disabled`，不是 `scim_deactivated`）；③ 角色"取较高"用显式 rank 函数（domain），不用 `Role` 的派生 `Ord`（它把 `BillingAdmin` 排在 Viewer/Member 之下，导致 billing_admin 成员关系被丢弃），补测试；④ 待验证认领加上限与过期：每组织待验证认领上限、待验证 TTL（验证任务中过期清理）、`verify_now` 对同一认领的最小调用间隔（用 `last_checked_at`），常量放 domain 命名常量并有表驱动测试，不硬编码在 SQL。小修：补合并的 `api_keys` 分支测试；文档写明"解除用户唯一登录方式链接后账号保持 active、无链接、下次 SSO 登录因 `EmailInUse` 被拒"并加测试；`verify_now` 在并发任务已验证时返回 `Verified`。错了的代价：待验证上限可能挡住合法的批量认领，上限可配置化留待 P10。 | Task 22、26 |
| E-T24-1（Task 24 评审，**[设计方决定]**） | 评审 spec ❌（M1 与 display_name 未落地）、需修。接受：回复签名绑定请求（载荷 `t.<request id>.<body>`，request id 为网关每次调用生成的 128 位随机 hex，不含 `.`；时间戳窗口 ±300 s；常量时间比较；密钥取自 provider credential；签名缺失或不符 `IdpError::Token`，不 fail open）——设计 §8.21.8 在 Task 32 回写此裁定与路由裁定；`RequestContext` 增 `method`、`webhook_headers`；`PrincipalRepo` 增 `by_key_id`、`external_user`、`external_service_account`；principal 不缓存（每次重读库，撤销即时生效）；服务端接线推迟到 Task 31；mTLS 客户端证书路径无测试（需 TLS 对端）接受。必修 M1：认证类 provider 的 `Shadow` 模式不得放行：在 `IdentityDirectory::build()` 中只用 `mode == Active` 的 provider 构建 `singletons` 与 `jwt`，`providers` 总表保持完整（SCIM shadow 与按 id 查找需要）；删除 `api_auth.rs` 里重复的 Active 过滤；`trusted_header()`、`sso_webhook()`、`introspection()`、`jwt_provider_for()`、认证 webhook 全部走同一过滤；测试：可信头 + shadow → 401，改为 Active 并 reload 后通过；shadow 的 SSO webhook 不被调用、登录不被补充；shadow 的认证 webhook 不被调用；目录层单元测试覆盖 `introspection` 与 `jwt_provider_for` 忽略 shadow。应修：S1 失败限流——webhook 外呼前检查该 IP 是否已被封，webhook 的 Deny/Token 结果计入同一个按 IP 失败计数器；测试：同一 IP 连续被拒 N 次 → 429 且对端不再被调用；S2 `display_name`：brief 要求写入，故 `users` 加可空列 `display_name TEXT`（`chore(db)` 单独提交，`CREATE TABLE` 原处修改），SSO webhook 返回的显示名经长度上限（≤ 128 字符）与控制字符过滤后落库，补测试；S3 补测试：跨组织 team、软删除的 user/key、被封的 team，经 webhook 与可信头两条路径；`CredentialWebhookSecrets` 用现有 KEK 夹具测试；S4 回写清单记入 Task 32（§8.21.8、可信头 `user_id` 语义、audit_id）；S5 External 调用方的 scopes 固定为 `{Inference}`（回答 E-T9p-1 第 3 条的遗留）：经 webhook 或可信头选中的实体只用于数据面推理 API；管理 API 由会话或带 admin scope 的 virtual key 认证；写入 Task 29 Interfaces 与测试（External 调管理路由 → 403 `missing_key_scope`）。小修：N2 配置了 `email_header` 但请求缺该头 → 401；N4 删除重复的 `p.row.enabled` 检查。N1、N3、N5 不强求。错了的代价：webhook/可信头无法用于管理 API，需要的部署用 virtual key 或会话 | Task 24、29、31、32 |
| E-T25-1（Task 25 评审，**[设计方决定]**） | 评审 spec 有条件通过、质量通过，无必修；已在已提交代码上独立证实此前三条自动安全发现（并集、`\|\| true`、`.any`）均只存在于未提交改坏试验。应修（一轮）：登录端点必须同时满足 `platform.ip_allowlist` 与 `login_ip_allowlist`（配了的层都要含 ip，§8.21.9 "平台白名单适用于登录端点"），`local.rs` 现仅用后者，补"只配 platform 层时登录对外部 IP 拒绝"测试并补 app 层 `Some(vec![])` key 白名单用例。接受：master key 受平台白名单约束（无 break-glass 豁免）、登录拒绝只计登录限流（`LocalLogin` 无 authfail limiter，偏差已写明）、认证先于白名单的 401/403 差异（nit）。登记：`ctx.route` 必须由 HTTP 边缘传入不含 query 的原始路径、`platform_settings` 写入前警告"当前请求 IP 不在新白名单内" → P10；`ApiAuthenticator` 生产构造必须走 `with_external`（加断言测试）→ Task 31；会话认证的管理调用（`Caller::Session`）纳入白名单层 → Task 28/29；受限 key 在 license 失效后无法继承签发（fail-closed）写入设计备注。错了的代价：登录白名单更严 | Task 25、28、29、31、P10 |
| E-T26-1（Task 26 评审，**[设计方决定]**） | 评审 spec 有条件通过、质量 Approved with changes，无必修；独立证实：status 只有三处写入且 `update_user_in` 在 `lock_user` 后重读，disabled 绝不被 SCIM 重新启用；token 严格格式才查库，明文不落库；IDOR 所有查询带 provider 与 org 过滤；filter/PATCH path/分页不 panic。应修（一轮）：S1 账户合并（Task 22 代码，`infra-postgres identity.rs` 约 :2006）把 `granted_by_provider_id` 非空的成员关系搬给目标用户会让目标永久保留 IdP 授予的角色（IdP 撤销后 `sync_grants` 因目标非 managed 而跳过）——裁定：合并时对来源用户由 provider 授予的成员关系丢弃、不迁移（目标由自己的授予来源决定权限，不得因合并获得更高权限），同时修改 `merged_in_foreign_accounts_*` 里钉死缺陷的断言并补目标 managed 与非 managed 两种用例；S2 合并后 `scim_external_ids` 不得指向非 managed 目标（同步卡死 404/409）：合并时删除来源的 external id 映射或随来源停用释放，补非 managed 目标用例；S3 `update_group_in` 与 `update_user_in` 的锁序统一（先 guard 行再按 id 升序锁用户），补并发测试；S4 回放用例按 E-LIVE-1：无 fixture 或未设 live 变量时显式 skip 并登记（不得静默通过、不得 panic），回放支持 POST 以外的方法；S5 补改坏变体：重新激活时因其他原因 blocked 的 key 保持 blocked（`unblock_keys` 无差别解封必须被杀）、并发重新激活抢席位、PUT 缺省 `active`；N1 PUT 缺省 `active` 时沿用当前值（不得重新激活 `scim_deactivated`），补测试；`hash_matches` 在按哈希查库之后是冗余比较：删除或在 `domain::keys` 补直接单测（二选一，优先删除）；N3 `reactivate_denied` 审计加节流（同用户同窗口至多一条）。登记不修：per-IP 认证失败节流、`/scim/v2` 请求体上限（≤1 MiB）、token 只能访问 `/scim/v2/*` 的路由层保证 → Task 28；N2 list 的 count 与 ids 同事务、N4 `last_used_at` 在 IP 检查之后更新、N5 shadow POST 的 201 → 接受或 Task 28；llvm-cov 在 Task 27 前补。安全敏感：修复后做范围复审。错了的代价：合并语义更保守（丢弃 provider 授予）| Task 26、22、28 |
| E-T26-2（Task 26 范围复审，**[设计方决定]**） | 复审 S1、S2、S4、S5、N1、N2、N3 均 ✅。必修一项：S3 锁序只靠代码保证不可接受（并发测试去掉锁后仍通过）——补确定性测试：测试事务先 `FOR UPDATE` 持有 guard 行，启动 `deactivate_user` / `update_group`，断言此时用户行（组行）可 `FOR UPDATE NOWAIT` 成功（证明先等 guard、未抢用户/组锁），去掉 `lock_guard` 的变体必须被杀；同轮修：账户合并路径（`identity.rs` 约 :1827 `lock_parties`）在写 `scim_group_members` 前按同一锁序先取组行锁，消除与 `update_group_in` 的交叉死锁（补确定性测试或在报告中以锁序断言证明），并删除 `domain/identity/scim.rs:253-254` 重复/矛盾的文档注释。单个提交，末尾 (E-T26-2)；完成后我核对提交即关账（不再复审）。错了的代价：无 | Task 26 |
| E-T27-1（Task 27 评审，**[设计方决定]**） | 评审 spec 有条件通过、质量 Approved with changes；独立证实：token 一次性为事务内 `FOR UPDATE` 加条件 UPDATE（非先读后写）、AEAD 校验无自写比较、明文不落库/日志/Debug、claim 资格 SQL 条件齐全、会话固定与 CSRF 正确（`end_all` + epoch+1 后新建会话）、错误无枚举。必修与应修（一轮）：M1 席位超限被映射为 503（`onboarding.rs` `repo_error` 把 `IdentityRepoError::Invalid("license limit …")` 当系统故障）——`OnboardingError` 增 `LicenseLimit` 变体并映射为明确的"超过授权用户数"（402/409 由 api-http 映射定），补 `limits: Some` 且已满的用例：断言错误、users 与 invitations 行数不变、并发邀请不超限；S1 **裁定 (a)**：`invite` 对非平台管理员，冲突邮箱属于其组织视野外的账户时不得返回 `Conflict`，而返回与"邮箱暂不可邀请"同形的统一错误（跨租户枚举是隔离破坏；`lock_invitee` 的全局 `lower(email)` 查询保留用于冲突判定，但对外错误按调用者视野折叠），并登记 Task 28 对 `invite` 加每 actor 限流与审计，补测试（org A 管理员邀请 org B 用户邮箱与不存在邮箱得到同形结果）；S2 `revoke` 对仍 pending（无密码、无其他成员关系、非 managed）的预建用户软删并释放席位（`adjust_usage`），过期邀请的清理任务登记 Task 28/32，补测试（撤销后席位释放、邮箱可被其他 org 邀请）；S3 `claim` 的 `accept` 与成员关系插入复查 org 与 team 存活（JOIN 存活条件或 `FOR KEY SHARE`），补测试（邀请后组织被软删则 claim 被拒）；S4 补跨用途重放测试（用其他 `SubkeyPurpose` 的子密钥封装同 payload 与 AAD 的 token 必须被 `InvalidToken` 拒）；`claim_grants_no_verified_identity_or_domain` 加强：claim 后该用户走域名 JIT 判定不被视为已验证邮箱或域所有者，且 `email_verified` 仍为 false；N1 `onboarding.rs:443-446` 的通配改为穷举匹配；N3 在 rustdoc 写明"claim 不重检邀请创建者当前权限（设计接受）"。接受：KEK 轮换窗口（concern 3，不让 `SubkeySource` 返回所有 KEK，以免扩大已弃用 KEK 的信任面）、N2 AAD 为常量（payload 已绑定 invitation 与 user）、N4 claim 后 `issue` 失败不回滚。登记：claim 得到 `InvalidToken` 时 UI 自动重取 token、未认证 get_token/claim 每源限流与 argon2 并发放大（8 路并发 8 次哈希）→ Task 28；`Onboarding`/`KeyRingSubkeys` 接入 server → Task 31；DNS live 用例 skip 登记 → Task 33。错了的代价：邀请冲突错误对管理员更不透明 | Task 27、28、31、33 |
| E-T27-2（Task 27 范围复审，**[设计方决定]**，修订 E-T27-1 的 S1） | 复审 M1、S2、S3、S4、N1、N3 ✅；S1 ❌：实现伪造"成功"（回滚后返回未入库的 id 与链接），`list`、`revoke`/`update`（NotFound）、`get_token`、席位已满时（新邮箱 LicenseLimit、视野外邮箱"成功"）都能区分；同时 E-T27-1 (a) 本身有缺陷：只要新邮箱成功而视野外邮箱报错，响应就可区分，统一错误无法消除枚举。**根因：邀请时预建全局唯一的用户行，使邮箱存在性在邀请时可观测。**裁定改设计：邀请不预建用户、不占席位、不在邀请时检查邮箱是否属于任何账户；`invitations` 行只带 org/team、邮箱、角色、邀请者、过期；同一邮箱可同时有多个 org 的 pending 邀请；已存在账户的判定只发生在 `claim`（对持有邮箱所发 token 的人，返回"该邮箱已有账户，请登录后联系管理员加入"，不泄露给邀请者）；席位在 `claim` 创建用户时计（超限返回 `LicenseLimit`，邀请本身不受席位限制，管理员可在邀请列表看到 pending 数）；撤销只作废邀请行（S2 的软删与释放席位路径随之删除，守卫测试迁移为 claim 资格测试）；邀请响应形状对所有邮箱一致（平台管理员亦然），不再有 `Conflict`。回写设计 §8.21 邀请小节与 A.3.7 对应行（Task 32）。受影响测试重写：枚举折叠改为"任意邮箱的邀请响应同形且后续 list/revoke/get_token 行为与邮箱是否属于已有账户无关"；席位测试改到 claim 路径（并发 claim 不超限、超限不留 user 行）；保留 M1/S3/S4/N1/N3 已通过的行为与测试（`LicenseLimit` 变体、org/team 存活复查、跨用途重放、穷举匹配、rustdoc）；`users_email_live` 唯一性冲突发生在 claim 事务内，需处理为"已有账户"错误（含并发两次 claim 同邮箱仅一次成功）。可选不阻塞：守卫独立测试（platform_role、managed、identity link 三条）随 claim 资格测试补齐；竞态用例不再需要。≤2 提交，末尾 (E-T27-2)，DDL 如需改只在 `scripts/schema.sql` 原处并单独 `chore(db)` 提交、`xtask sqlx-prepare`。错了的代价：邀请流程改动较大 | Task 27、32 |
| E-T27-3（Task 27 E-T27-2 评审，**[设计方决定]**） | 评审：无枚举面（邀请相关接口响应只依赖 org/team，`AccountExists` 只在持有效 AEAD token 的 claim 内产生）、claim 单事务回滚、23505 显式映射、并发 claim 与席位 `lock_usage` 成立。必修：M1 `invite` 把含明文 link token 的 `InvitationLink.url` 返回给邀请者，邀请者可 `get_token`+`claim` 为任意邮箱创建由其设置密码的账户（抢注）并探测 `AccountExists`——**裁定：邀请链接永不返回给邀请者**。`ports` 新增 `InvitationDelivery::deliver(&self, email: &str, link: SecretValue) -> Result<(), DeliveryError>`，`invite` 创建邀请后经该端口把链接只发往被邀请邮箱；`invite` 响应只含邀请 id、org/team、角色、邮箱（规范化）、`expires_at`；投递失败则整个 `invite` 失败并回滚邀请行（fail closed，不留不可达邀请）；生产实现随 P8 邮件通道与 Task 31 接线，在其落地前 server 不得暴露邀请创建路由（Task 31 验收含此项），测试使用记录型 fake（仅测试支架）。claim 创建的用户 `email_verified` 保持 false（本任务不认定邮箱已验证，由后续验证流程负责），补测试断言；rustdoc 写明。应修：S2 `LimitPoint::InviteUser` 改为硬点（claim 与 SCIM/JIT 建用户一致），同步 limits 表与测试，补应用层用例（`limits: Some` 且满额：claim 返回 `LicenseLimit`、users 行数不变、邀请仍 pending）；S1 删除永不匹配的 `logins.rs` `pending_invitation`（`JOIN users ON i.user_id`）死查询及其 `.sqlx`，`invitations.user_id` 列删除、`email` 改 NOT NULL，去掉 `CHECK(user_id OR email)` 与 `select_rows` 的 `coalesce(i.email,u.email)` 遗留（DDL 只在 `scripts/schema.sql` 原处改并单独 `chore(db)` 提交）；SSO 邀请匹配登记 Task 20/21，安全前提：仅当 IdP 断言 `email_verified=true` 且 provider 受信（该 org 的 provider 或已验证域名）时才按规范化 `invitations.email` 匹配，占位/`.invalid` 邮箱永不匹配，匹配只能消费邀请并建新用户，不得自动关联已有账户（除非该域已验证）；SSO 强制组织的邀请 claim 被 `PolicyRequiresSso` 拒绝时邀请保持 pending 至过期，接受。S3 已有账户（含平台管理员、SSO 用户）无法被邀请加入第二个 org：登记 Task 28/32——新增"已登录且邮箱已验证的账户接受邀请，只加成员关系不建用户"路径，设计 §8.21 写明当前限制。nit 一并：`role_team_check` 区分约束名，邮箱规范化在 `create` 前用与 DB `lower` 一致的规则校验；`update` 加入"同形"测试；plus-address 不规范化写入 rustdoc；`claim` 对已删 org 的 503 与 `accept` 失败的 `InvalidToken` 统一为 `InvalidToken`。登记：`accept` 的 `EXISTS` 存活检查 TOCTOU 窗口（改 `FOR SHARE` 的收益小）→ 接受。≤2 提交，末尾 (E-T27-3)。错了的代价：无邮件通道时邀请不可用 | Task 27、20、21、28、31、32 |
| E-T27-4（Task 27 E-T27-3 复审，**[设计方决定]**） | 复审 M1（响应无 token/url、收件人唯一为规范化邮箱、失败路径不外泄 token、claim 账户不被下游当作已验证）、S2、merge 作废邀请均 ✅，无阻断。补偿式删除（`discard`）等价于回滚：邀请行已提交但 token 未外泄，接受并在 rustdoc 注明。最后一小轮（单个提交 (E-T27-4)，复审免，由控制方核对提交关账）：删除因 SSO 邀请匹配移除而成死代码的 `LoginLookup.invitation/invitation_id`、`LoginPlan::LinkInvited`、`InvitationMatch`、`may_link_invitation` 及 app `login.rs`、`logins.rs` 中的不可达分支（Task 20/21 按安全前提重新引入）；`discard` 失败（含并发 revoke 的 NotFound）区分映射并补 rustdoc；merge 审计 details 记录作废邀请条数；对 "unknown-org 返回 InvalidToken" 做单变体隔离验证。登记：被删的 3 个 Task 19 SSO 邀请测试守卫的三类行为——首次登录关联、不可信邮箱/过期邀请不关联、邀请并发只消费一次——必须在 Task 20/21 重建，尤其是 infra 层并发用例；邀请邮箱仅 ASCII，国际化邮箱不支持（Task 20/21 的 SSO 邮箱匹配同样规则）；merge 按邮箱作废邀请为全 org 范围（变更前按 user_id 同为跨 org，非回归，被合并方邮箱本就占用，接受）。错了的代价：无 | Task 27、20、21 |
| E-T20-1（Task 20 评审，**[设计方决定]**） | 评审 spec 有条件通过、质量 Approved with changes、无必修；独立证实：手写 JWS 验签逐项无漏洞（alg 白名单、none/HMAC/crit 拒绝、jku/x5u/内嵌 jwk 不读、密钥族与算法绑定、固定 r‖s、EdDSA verify_strict、RSA≥2048）、id_token 校验齐全（iss/aud/azp/exp/nbf/iat/nonce 常量时间、Microsoft tid 与 Google hd 固定、身份键为 provider+sub）、授权码流程（state/nonce/verifier/binding 各 32 字节、PKCE S256 强制、GETDEL 一次性、binding 先于换码校验）、SSRF（全部经 `Bridge::client`、org provider `public_only`、重定向全关）、邀请消费原子条件更新、已有账户 `EmailInUse` 且邀请保持 pending。裁定：(1) 手写 JWS 偏离 D15（openidconnect+jsonwebtoken、TTL 10 分钟、过期副本 1h）接受并登记原因（openidconnect 不在 lock、密钥族与算法绑定需显式）；`infra-identity/src/jwks.rs` 为 P6 内 JWS 验签的 SSOT，**Task 23（JWT/introspection）必须复用，不得再写第二套**；Task 33 前评估 `jsonwebtoken` 的替换成本；JWKS TTL 1h、无过期副本为已落地行为，设计回写 Task 32。(2) `jit_enabled=false` 的 provider 仍可因邀请开户：接受（管理员的邀请动作即授权开户），rustdoc 写明并补用例（jit 关闭 + 有效邀请 -> 开户；jit 关闭 + 无邀请 -> 拒绝）。(3) Org 范围邀请匹配改为同样要求 `verified_domain_org == org`（与 `JitOrg` 一致）：org 自有 IdP 与邀请方同属一个租户，若不要求域名验证，该租户可对任意第三方邮箱发邀请并经自己的 IdP 断言，抢占全局唯一的 `users_email_live`；补测试（org provider、邀请邮箱域未验证 -> 不匹配；域已验证 -> 匹配；改坏变体被杀）。(4) Entra 默认不发 `email_verified`，因此无法消费邀请：接受并登记限制（是否引入 `xms_edov` 另议，Task 32 写入设计）。(5) 补测试：`crit` 头被拒（改坏版本被杀）、`jku` 与内嵌 `jwk` 头被忽略、ES 签名 DER 编码被拒、P-256 密钥冒充 ES384 被拒、无 kid 且多密钥的选择规则（固定为"仅在允许该算法的受信 JWKS 密钥中逐个验"并有用例）。(6) binding cookie 写入 Task 28 清单：HttpOnly、Secure、SameSite=Lax（Strict 会被 IdP 顶层跨站回跳丢掉）、Path 限定 `/auth/v1/oidc`、Max-Age≤600s、回调后清除；`oidc_start` 与回调响应 `Cache-Control: no-store`；Task 28 对终端用户只展示通用文案（`LicenseRequired`、`IdTokenRejected(check)` 不外露）。Task 31 接线清单：`OidcCredentials`、`RedisFlowStore`、`OpenIdClient`（`OidcSettings.platform_policy`）。(7) `claim_map.subject` 域层校验限制为白名单 `sub`、`oid`（拒绝 `email` 等可变标识，身份键恒为 provider+sub），补测试。nit：`OpenIdClient::graph_groups` 改 `pub(crate)`。接受不改：state 先于 binding 被取走（需先拿到 state，影响小）、JWKS 无单飞、private_key_jwt 未实现（登记 Task 21/28 之后按需）。关账前跑一次 `xtask sqlx-prepare --check`。≤2 提交，末尾 (E-T20-1)。错了的代价：邀请经 SSO 消费更严 | Task 20、23、28、31、32、33 |
| E-T21-2（Task 21 入口条件与实现中裁定，**[设计方决定]**） | 因没有 Keycloak、docker、xmlsec1 且不装系统库：(1) 真实 Keycloak 响应用例改为测试支架内纯 Rust 的 SAML IdP 响应构造器（`tests/test_suite/support/saml_idp.rs`）生成合法签名样本与全部攻击变体，Keycloak 版本写成 live 用例并按 E-LIVE-1 skip 登记；(2) Step 0 入口条件 1（Linux 目标编译）的结论：`cargo check --target <linux>` 对**整个 workspace** 在 macOS 上失败于 `ring 0.17.14` 的 build.rs（需要交叉 C 工具链，`ring` 经 reqwest/rustls 在 `infra-http` 中，非 SAML 引入；`aws-lc-sys` 也在图中），这是既有的构建属性，与 SAML 无关，Linux 本机构建使用标准 C 编译器（不是系统库）；"不依赖系统库"的承诺范围为：SAML 子树（`bergshamra-dsig`、`-keys`、`uppsala`、`kryptering`）在两个 Linux 目标、`CC`/`CXX` 为 `/nonexistent` 下 `cargo check` 通过（已验证，退出码 0），且依赖图无 `openssl-sys`、`libxml`、`xmlsec`；workspace 级 Linux 原生构建验证登记为 CI 欠账（在 CI 的 Linux 作业上构建并产出 distroless 镜像时验证，写入欠账总表）；`ring` 与 `aws-lc-sys` 并存是否可收敛为单一 crypto provider 登记 P11（部署交付物阶段）评估；(3) 入口条件 2（xmlsec1 交叉验证）只提交 CI 作业定义，已创建 `.github/workflows/saml-xmlsec1-crosscheck.yml`（仓库原无 CI 目录，作业定义属 adr_034 要求，接受），登记验证欠账；(4) 入口条件 4（对 saml-rs/risaml/nornir-auth-saml/saml 的攻击样本评估）本任务内不做，登记为欠账并沿用 adr_034 已有评估结论（评估是库选择的复核，不阻塞实现）；(5) 接口偏离接受：`Sso` 泛型增多（登记 Task 31 评估是否收敛为构造器结构）、`SamlExpectations` 增 `provider` 字段、`saml_acs` 的 `relay_state: Option<&str>`、拒绝文本用英文（拒绝原因仅限 app 层与审计，不对终端用户展示）；(6) **SP 发起的 SAML 必须有登录 CSRF 绑定**：与 OIDC 一致，`saml_start` 返回 `binding`（32 字节随机，仅存其 SHA-256 于 FlowStore 记录），`saml_acs` 多一个 `binding` 参数并在验签之前常量时间比较，Task 28 把它放进独立 cookie（属性同 OIDC：HttpOnly、Secure、SameSite=Lax、Path 限定、Max-Age≤600s、回调后清除）；IdP 发起（unsolicited）默认关闭，开启时无 binding 校验但受重放缓存与 allowed 配置约束，写入文档；(7) 依赖公告：`crypto-bigint 0.5.5`（经 `p256 0.13`）RUSTSEC-2026-0387（常数时间问题）与 SP 对 AuthnRequest 的 ECDSA 签名相关：先查是否有兼容 `kryptering`/`rsa` 钉死版本的修复版本（`p256 0.14`/`crypto-bigint 0.6`），可升级则升级，不可升级则 SP 签名在公告关闭前仅支持 RSA（`authn_requests_signed` 的 EC 密钥配置在加载时拒绝并写明原因），在 `deny.toml` 的忽略项里记录公告号、原因与复核日期，不得静默忽略；其余 7 条既有公告（`im`、`sized-chunks`、`bitmaps`、`hickory-proto`×2 等）不在 SAML 栈内，登记 Task 33 的依赖卫生清单，不在本任务处理；cargo-deny/cargo-audit 不能解析 CVSS 4.0 公告：升级工具，不可行则按 adr_034 的静态版本区间对照留证；(8) TDD 顺序偏差（实现先于测试）接受，但每条安全用例必须补改坏变体并证明被杀，以此抵偿；100k 属性用例在 256 KiB 上限下无法构造，`TooManyAttributes` 用例以 20k 属性验证，接受；XSW1–8 为自行重建，补注明来源与对照 adr_034 评估报告第 3 节；`DENIED_ALGORITHMS` 与允许表冗余按 brief 保留。错了的代价：无 | Task 21、28、31、33、P11 |
| E-T21-3（P12 同步登记，**[设计方决定]**） | P12 计划核对发现：登记册 G12 的 SCIM 录制驱动（Okta 与 Entra 的 SCIM 录制变量 `okta_recorded`、`entra_recorded` 目录）在代码里不存在，计划原文写了变量名但没有任务交付驱动；P12 Task 40b 的 G12 清偿依赖它。裁定：P6 Task 28 或 32 的收尾补一个任务"SCIM 录制回放驱动"（读取录制批次目录、按 E-LIVE-1 在缺录制时 skip），本阶段只交付驱动与假录制样例，真实录制仍是用户环境欠账；Entra 变量名以代码为准（`USER_OID`、`EXPECT_MIN_GROUPS`），计划原文的 `OVERAGE_USER`、`OVERAGE_PASSWORD` 作废。错了的代价：无 | Task 28、32、33、P12 |
| E-T21-4（Task 21 评审，**[设计方决定]**） | 评审：XSW 节点身份、严格模式、算法两层限制、guard、断言语义、重放与绑定、分层与 vendor、提交内容与报告一致均独立证实；18 个变异静态推演被测试杀死；缺失 `Algorithm` 属性由真实无属性样本独立覆盖。必修（一轮）：M `assertion.rs` 多 Assertion 分支 `many.iter().any(|a| many.iter().any(... doc.ancestors(*a).contains(b)))` 是 O(k²) 且每次分配，在验签之前对未认证输入可被拖垮阻塞池——`many.len() > 1` 直接拒绝，嵌套与多个的区分只用于审计且每个节点只算一次祖先（或只查 parent 链），补用例（2 万个同级 Assertion 在限定时间内返回）；S1 预检限制 `ds:Signature` 个数（合法响应最多 2 个，命名常量），补用例；S2 `SamlRejection::Algorithm(String)`、`Status(String)` 由攻击者控制且验签前进入 warn 日志，截断到 128 字节并 Debug 转义，补用例（含换行）；S3 重放保留宽限与接受宽限两个独立常量（`assertion.rs` `SKEW_MS`、`sso.rs` `REPLAY_SKEW_S`）合并为 ports 里的单一常量。同一轮应修：S4 XSW 样本对照 adr_034 评估报告 §3.1 编号（实现的 xsw8 重复 ID 对应 adr 的 XSW5，adr 的 XSW8——原 Assertion 放进已签名的 `ds:Object`——缺失，另缺"伪造 Assertion 复用原 ID 并带自己签名"）并补两个"只有 1 个 Assertion 但覆盖不对"的变体；S5 `deny.toml` 的 RUSTSEC-2023-0071 补复核日期并改写 reason（SP 用 RSA 私钥签 AuthnRequest 且 `saml_start` 是未认证路由，这正是该公告的私钥运算面，原文"只用公钥验证"不实）；S6 EC 的 SP 私钥按 E-T21-2(7) 在加载时拒绝（`SpKeypair::validated` 或 provider 配置校验），不是每次 `saml_start` 才拒；S7 `SpKeypair` 字段改私有以防绕过 `validated`，`SamlCredentials` 生产实现的挂钩登记 Task 31 接线清单；S8 预置证书过期：裁定写入时（provider 配置校验）拒绝已过期证书、30 天内到期告警，验签时不查日期（避免 IdP 证书轮换事故），运行期到期临近记 WARN，补测试替代现有仅固化现状的 `the_certificate_validity_dates_of_the_pinned_key_are_not_consulted`；S9 xmlsec1 钉 `xmlsec1=<ver>` 或日期快照源并在日志打印 `xmlsec1 --version`，已知限制（比对只覆盖每个样本的第一个签名）写进作业注释；S10 依赖审计"覆盖不完整"与 workspace 级 Linux 构建失败（ring/aws-lc）登记进 `docs/superpowers/live-acceptance-register.md` 与计划 Task 33、P11（绑定 Task 33 与 P11 Task 4、5）。接受不改：nit 各项（`AuthnStatement` 至少一个、`SessionNotOnOrAfter`、字符串判 `forbid_dtd`、`SigningKey::algorithm()` 无意义、`jiff::Timestamp::now()` 非注入 Clock、`ASSERTION_COVERED` 恒真分支、`redirect_endpoint` 允许 `http`、先 take 再比较绑定、IdP 发起省略 RelayState）登记 Task 28/33 的清理清单。编译纪律：代码与测试全部写完后统一做一次 `cargo check`、一次测试批跑；变异按"互不相交且各有不同预期杀手"的批量施加（每批最多 5 个，按失败测试名归因，歧义的单独重跑），不再逐个单独编译。≤2 提交，末尾 (E-T21-4)。错了的代价：无 | Task 21、28、31、33、P11 |
| E-T21-5（Task 21 修复轮登记，**[设计方决定]**） | 登记给 Task 31 接线清单：(1) 预置证书过期的"写入时拒绝"需把 `SamlVerifier::check_idp_metadata` 接入 provider 创建与更新路径（`providers.rs` 目前不泛型于验证器，Task 21 只交付了端口方法、实现、测试与 `saml_start` 的运行期 WARN，未接写入钩子）；(2) `SamlCredentials` 的生产实现必须经 `SpKeypair::validated`（字段已私有，EC 私钥加载时以 `rsa_required` 拒绝）构造 `SpKeys`（E-T16-1）；登记给 Task 33 与欠账总表：(3) 依赖审计不完整（cargo-deny 0.18.4、cargo-audit 0.21.2 无法解析 91 条 CVSS 4.0 公告，现行做法是在剔除这些公告的副本上扫描，不等价于完整审计，P11 Task 4 升级工具后重跑）；(4) workspace 级 Linux 目标构建失败于既有的 `ring`、`aws-lc` 构建脚本（需要标准 C 编译器，SAML 子树本身在两个 Linux 目标、`CC`/`CXX=/nonexistent` 下通过，P11 Task 5 在 Linux CI 验证，`ring` 与 `aws-lc-sys` 并存是否收敛评估归 P11）；(5) 变异未覆盖：`display_untrusted` 截断（在共享的 ports 文件，待 Task 23 合入后补）、O(k²) 嵌套检查的速度修复（只有 12,000 个同级 Assertion 的 2 秒用例，没有恢复二次扫描的变异）。错了的代价：无 | Task 31、33、P11 |
| E-T23-1（Task 23 评审，**[设计方决定]**，安全，已落地于 `df391719a6`、`d546fadae9`） | ① 回退团队必须落在 provider 的 `owner_org` 内：JWT 与 introspection 选团队时，`team: None` 的回退、`default_team` 回退与显式声明的团队都由 `Selection.scope_org`（取自 `provider.row.owner_org`）限定；`default_team` 在 provider 组织之外则拒绝并记 `team_outside_provider_scope` 警告，声明的团队在作用域之外即使有默认团队也拒绝，多个候选团队声明时取第一个在作用域内者；② 判决缓存键为 `sha256(方法 ‖ provider id ‖ token)` 加身份目录的 `generation`（`Directory` 快照内单调递增的重建计数，在查 provider 之前读取），同一 token 不跨方法、不跨 provider 共用判决，目录重建后旧判决失效；③ 回归测试：`jwt_fallback_team_is_confined_to_the_provider_org`、`default_team_outside_the_provider_org_is_refused`、`verdict_cache_is_dropped_when_the_directory_is_rebuilt`、`a_removed_issuer_does_not_keep_its_jwt_verdict`，另有多组织用户保持 provider 组织内团队的用例（`d546fadae9`）；"`owner_org` 被重载缩小"一例通过配置变更（`allow_admin_scopes`）覆盖，因 `owner_org` 按设计不可变而无直接用例；缓存键只去掉方法与 provider 而保留 generation 时无法单独杀死（重载总伴随 issuer 移除），变异 7 与键只能同杀；④ 同批登记的实现事实（Task 23 报告）：JWKS 缓存与 OIDC 共用，`MAX_KEYS` 由 32 改 50，拉取失败也启动每 provider 60 秒冷却，时间源改为调用方 `now`；API JWT 不校验 `azp`（只靠 audience）；PS384 与 PS512 在域层允许表但 `jwks.rs` 未实现，按 fail closed 以 `AlgNotAllowed` 拒绝；映射 scopes 只含 inference 与 mcp，`admin:*` 仅 `allow_admin_scopes` 时保留；JWT key 映射的 `actor = subject` 只写日志。设计已回写 §8.21.4 JWKS 缓存条目与 §8.21.8。接线清单（Task 31）：`ApiAuthenticator::with_bearer(TokenAuth::new(directory, JwtVerifier, HttpIntrospector, LoginOrchestrator, OidcCredentials 实现, Gate, clock))`。错了的代价：无 | Task 23、31、32 |
| E-T28-1（Task 28 修复轮，**[设计方决定]**，安全，已落地于 `94bae8cffb`） | 凭证失败一律按配置的 `login_throttle` 计数：不带账户的路由（SCIM token、`onboarding` 的 `get_token` 与 `claim_token`）此前经 `impl FailureGate for T: LoginThrottle` 以 `ThrottleParams::default()` 计数，管理员调整的阈值对这些路由不生效。改为 `ConfiguredThrottle<T, I>`，`count_failure` 读 `IdentityDirectory::auth_settings().login_throttle`，代码中不再有默认参数；`check` 不需要参数（封禁状态在记录失败时写入）。令牌路由与密码登录同一策略。回归用例 `http_identity::scim::token_failures_are_counted_with_the_configured_login_throttle`（失败上限配为 2 时第 3 次请求 429，配为 15 时连续 12 次失败仍 401）。设计已回写 §8.21.10、§8.21.7、§8.23.23。接线清单（Task 31）：以 `RedisLoginThrottle` 与目录构造 `ConfiguredThrottle`。错了的代价：无 | Task 28、31、32（批 2） |
| E-T28-2（Task 28 实现中裁定，**[设计方决定]**，设计优先于计划） | (1) SAML ACS 为每 provider 一个地址 `/auth/v1/saml/{provider_id}/acs`（设计 §8.21.14），Task 21 的固定 `/auth/v1/saml/acs` 改为按 provider 推导，app 层 SSO 用例与 Keycloak SAML live 用例同步更新；(2) SAML binding cookie 为 `Secure; SameSite=None`（明文开发配置退回 Lax），偏离 E-T21-2(6) 的"同 OIDC（Lax）"，理由是响应经跨站 POST 到达，Lax 不会附带，防登录 CSRF 由 `InResponseTo` 绑定与重放防护承担；OIDC 仍为 Lax；(3) route-facing trait（`SsoFlows`、`LocalFlows`、`SessionFlows`、`OnboardingFlows`、`ScimFlows`、`FailureGate`）放在 `app` 层，`xtask deps` 禁止 `api-http` 依赖 `ports`；(4) 浏览器流的 `error` 码只有 `login_failed` 与 `license_required`，`SsoError` 因 E-T20-1(6) 保持粗粒度，Task 28 接口里的 `email_in_use`、`throttled` 不在浏览器流输出；(5) ACS 成功与失败 303，OIDC 回调 302；JSON 的登录、exchange、claim 要求 `application/json`（否则 415）；`read_cookies` 取 `CookieConfig`（cookie 名取决于它）；(6) onboarding：`invite_link` 为邀请链接 token，`invitation_link` 为 onboarding token，旧 `user_id` 接受并忽略，`LicenseLimit` 映射 403 `license_limit_exceeded`；(7) SCIM：发现路由也先认证，请求体上限 1 MiB 在认证之后读取，每源失败节流（401 计数、成功不清零，存储故障 fail closed），onboarding 同一节流，SCIM token 只能访问 `/scim/v2/*` 是结构性的（只有 `Scim::authenticate` 解析 `scim-` 令牌）；(8) 邀请创建路由不暴露（P8 邮件通道，Task 31 验收项），`cookie` 0.18（关闭默认特性）加入依赖。**批 2 未交付、仍为未完成项**：邀请创建的每 actor 限流（随 Task 29 `invitations` 资源，审计已在 Task 27 落地）、"已登录且邮箱已验证的账户接受邀请"路径（登记 Task 29 与 Task 31 评估落点）、E-T21-3 的"SCIM 录制回放驱动"（读取录制批次目录、缺录制时按 E-LIVE-1 skip）：Task 28 没有交付，代码与测试中没有该驱动，仍登记为 Task 32 收尾前的待办，P12 Task 40b 的 G12 清偿继续依赖它。设计已回写 §8.21.4、§8.21.14、A.2-g24、A.2-g25。错了的代价：无 | Task 28、31、32（批 2） |
| E-LIVE-1（用户决定，**[用户决定]**） | 用户决定不安装 Keycloak 26 与 JDK 21，依赖它们的真实验证先跳过；规则与欠账登记见路线图（A 轨道）"live 验收欠账登记"。对本计划：Task 1 的 `keycloak.rs`、`browser.rs` 照常实现并通过编译；Task 20、21、23、28 照常实现，其 Keycloak 用例照常编写、环境缺失时按 live 约定跳过，**不得用模拟 IdP 替代**；验收行保持"实现中"，不记"已验收"。SAML（Task 21）因无法用真实签发的消息跑攻击套件，评审按加严处理：入口条件中的 musl 与 ARM 构建、xmlsec1 交叉对比、ADFS 样本、公开真实样本（如 samael 仓库的 xmlsec1 签发样本）必须尽量补做；攻击变体对公开样本做变换时必须标明出处。Task 33 阶段收尾：被跳过的用例名全部列出。 | Task 1、20、21、23、28、33 |
| E-T21-0（**[设计方决定]**，决定者：项目负责人（用户），2026-11-03；记录：控制方） | **SAML 验签改走纯 Rust，取代 adr_009 的 samael 加 xmlsec 决定，正式记录 `docs/adrs/adr_034_saml_pure_rust_xml_signature.md`（adr_009 Status 改为 Superseded by ADR 034）。** ① 谁决定：项目负责人，理由是 Linux 部署不想携带 libxml2、xmlsec1、OpenSSL 系统库，且 C 库在认证路径上的漏洞公告成本由网关承担。② 方案：`bergshamra-dsig`/`-keys`/`-xml`/`-c14n` `=0.11.1` 加 `uppsala =0.12.0`（只开 `rustcrypto`，关 `legacy-algorithms`、`post-quantum`、`pkcs11`）做验签引擎，SAML 协议层在 `infra-identity` 自写，精确钉版本并 vendor；库的不安全默认值（XSW 变体返回 VALID 且无 reduce、SHA-1 无法关闭、默认特性接受 MD5 与 1024 位 RSA、`verify(&str)` 允许 DOCTYPE、相对路径 Reference 验签前读文件、验签前执行 XSLT/XPath、属性数无上限、`element_text()` 注释注入截断）全部由包装层收紧并在 Task 21 逐条成测试。③ **V1 不支持加密断言（EncryptedAssertion）**：解密需要用 SP 私钥做 RSA-OAEP，受无补丁的 RUSTSEC-2023-0071（Marvin）影响（`rsa 0.9.10` 与 `kryptering` 钉死的 `=0.10.0-rc.19`）；收到加密断言明确拒绝、返回清晰错误、不尝试解密；这是对"与原项目全量对等"的一处已知偏离，已在设计附录 A.3.7 登记为已知缺口，使用加密断言的 IdP 须在 IdP 侧改为只签名不加密。④ **代价**：包装层约 6 至 7 人周（评估报告估计，不是承诺），相对 samael 路线增量约 2 至 3 人周；证据基础弱于 xmlsec1（单维护者、创建于 2026-02、加固 PR #27 自 2026-07-20 未合并、无披露流程）；XSW 与注释注入防护转入自有代码；Task 21 新增四项入口条件（musl 与 aarch64-linux 构建、xmlsec1 交叉对比、ADFS SHA-384/512 样本、其余候选库攻击样本）；CI 增加仅测试用的 xmlsec1 交叉验证作业（只存在于该作业容器）。⑤ **同时写入 Task 21 的评审要求**：SAML `email_verified` 必须为 `Some(true)` 才视为可信，IdP 没有声明时按不可信处理（Task 19 评审）；断言最大有效期不得超过 7 天（`NotOnOrAfter + 60 s - now` 不得超过 Task 17 的 `MAX_REPLAY_MS`，因为重放窗口必须不短于断言可被接受的时间，Task 17 评审）；`secret://` 引用的 SP 密钥在加载时对解析后的值再调 `domain::credential::validate_keypair_pem`（E-T16-1）。⑥ **连带变更**：去掉全部系统库与 `brew install` 依赖（Tech Stack、协议第 6 条、用户依赖与受阻任务表、"用户需提供"表、Task 0 Step 4、R-11、R-12、R-17、D17），保留 Keycloak 26.x + JDK 21 要求；SAML 实现类更名 `SamaelVerifier` -> `BergshamraSamlVerifier`；P6 计划原占用的 `adr_023`（设计 ADR-030 离线授权）顺延为 `adr_033`（P3 计划预留 `adr_023` 至 `adr_032`，SAML ADR 因此改为 `adr_034`，已由控制方裁定，与 P3 不冲突）。⑦ 回退：出现 adr_034 的触发条件（签名绕过 30 天未修、12 个月无活动、攻击套件无法全部通过）时停止并报告，回退路径为 xmlsec1 薄 FFI 封装或回到 samael，均需新 ADR。错了的代价：若 `bergshamra` 在入口条件阶段被发现不可用，Task 21 推迟，需重新决定库选择 | `docs/adrs/adr_034_saml_pure_rust_xml_signature.md`、`adr_009`；设计 §8.21.4、§14、§15、附录 A.3.7；路线图 P6 节与 ADR 归属表；本计划 Tech Stack、协议第 6 条、D17、Task 0、Task 21、Task 32 |
| E-T21-0b（**[设计方决定]**，决定者：项目控制方） | SAML 邮箱信任规则：SAML 协议没有 `email_verified` 概念，原写法"IdP 没有声明 `email_verified` 则为 `None`"会使所有 SAML provider 的 JIT 恒得到 `EmailUntrusted`，等于 SAML JIT 不可用。裁定：SAML 验证器只有当邮箱是从被已验证签名所覆盖的 Assertion 节点读出时才把 `VerifiedClaim.email_verified` 设为 `Some(true)`，邮箱不在签名覆盖的节点里则为 `None`（不可信）；即把"来自签名覆盖节点"等同于已验证。配套防线不变：组织级 JIT 仍要求邮箱域名属于该组织已验证的域名（Task 22）；`EmailInUse` 规则不变（同邮箱不自动链接已有用户）；邮箱规范化沿用 domain 的统一函数；Task 21 各配一个测试。信任模型：平台级 SAML provider 因此对其所有断言邮箱是完全信任的，这与平台管理员配置该 provider（证书预置并固定）的信任模型一致。代价：被攻陷或配置错误的平台级 IdP 可断言任意邮箱；替代方案是给 `SamlConfig` 增加可选的 `email_verified_attribute` 映射（由 IdP 的属性声明决定可信与否），V1 不做，列入后续。错了的代价：SAML IdP 实际不校验邮箱所有权时，平台级 provider 的 JIT 会信任未经验证的邮箱 | `docs/adrs/adr_034_saml_pure_rust_xml_signature.md`（无同类措辞，无需回写）、设计 §8.21.4 SAML 邮箱信任条目；本计划 Task 21 Interfaces 与测试、两张对照表的 §8.21.4 SAML 邮箱信任行 |
| E-T30-1（Task 30 实现中裁定，**[设计方决定]**，设计与代码优先于计划原文） | (1) D-P4 的接入点按代码现状落地：`Gate::runtime` 是同步函数，不 `await`；`AdmissionParts.gate` 为 `Arc<dyn RuntimeGate>`（`RuntimeGate` 是 P6 Task 13 已有的请求路径专用 trait），`AdmissionService` 的泛型参数不变；`priority_scope` 改取 `&dyn RuntimeGate` 而不是 `licensed: bool`，只在 group 容量已知、份额真会被执行时才查门控，所以无容量 group 不产生 `license_feature_skipped` 告警与计数；`Skip` 与 `Block` 都按未授权处理（该特性行为是 `skip_with_alert`，实际只会是 `Skip`）。(2) 服务端装配点（`startup.rs`）本任务只建 `LicenseHandle` 与 `Gate` 传给 `AdmissionParts`，评估写入端 `LicenseWriter` 在 Task 31 的 `license_evaluation` 步骤接线之前无人发布，期间生产实例按 community 处理 `priority_reservation`（公平份额）。这是 Task 31 的必接项，不是遗留缺陷。(3) 门控的写入侧（`Gate::check_write`）不变。错了的代价：低 | Task 30、31 |
| E-T30-2（Task 30，**[设计方决定]**） | SCIM token 轮换为"签发后继者"：`POST /admin/v1/identity-providers/{id}/scim-tokens/{token_id}/rotate`（需 `Idempotency-Key`），后继者沿用旧 token 的有效期长度与白名单，旧 token 保持有效直到被吊销（设计 §8.21.7"每个 provider 最多 2 个有效 token，便于轮换"），已有两个有效 token 时 409 `too_many_tokens`，被吊销或已过期的 token 不能轮换（404）。幂等摘要以 `scim_token.rotate` 加旧 token id 区分于创建。明文只在 201 响应里出现一次，重放得 409 `secret_already_issued` | Task 30 |
| E-T30-3（Task 30，**[设计方决定]**） | `scim-group-links` CRUD（`GET/POST .../scim-group-links`、`GET/PUT/DELETE .../scim-group-links/{external_group}`）按 `AdminResource::RoleMappings` 授权（`domain/authz.rs` 已登记）。写入时校验团队：存在、未删除、非系统团队，组织级 provider 只能链接本组织团队（运行时 `resolve_team` 本就忽略越界链接，这里在写入处拒绝，400）。链接只对之后创建的组生效，已有组与团队的关系不变。`external_group` 与 SCIM `displayName` 精确匹配，1 至 255 字节且无控制字符。每次写入同事务写审计 `scim.group_link.{create,update,delete}`，不涉及配置快照 | Task 30 |
| E-T30-4（Task 30，**[设计方决定]**） | 门控矩阵与 L-1 的落地范围：D24 的"四类真实写入"对六个 provider 类特性（`saml_sso`、`org_idp`、`scim`、`jwt_auth`、`oauth2_introspection`、`custom_sso_webhook`）逐一经 `ProviderAdmin` 执行创建、启用（扩大）、降低角色上限（收窄）、删除，对 `jwt_key_mapping` 执行创建与删除；`scoped_ip_allowlist` 与 `key_route_acl` 的白名单与路由 ACL 只能在创建 key 时写入（轮换复制、没有更新接口），所以只有创建类存在写入点，收窄类用 `Gate::check_write` 的既有用例覆盖。L-1 用例的"平台 OIDC 登录"部分是 Keycloak live 用例（`app::identity::sso`，无环境时按 E-LIVE-1 skip），`app::license::l1_*` 本身覆盖其余全部能力。四种状态由真实导入与改写已存签名构造（`support/license_kit.rs`），不直接写评估结果 | Task 30、33 |
| E-T30-5（Task 30，落实 E-T28-3，**[设计方决定]**） | SCIM 录制回放驱动在 `tests/test_suite/support/scim_replay.rs`：批目录里每个 JSON 文件是一次请求加期望状态与可选的响应子集，按文件名顺序回放，`{user}`、`{group}`、`{last}` 代入最近创建的资源 id。每个厂商始终回放入库样本（`okta_sample`、`entra_sample`，由公开文档写成），`<vendor>_recorded` 存在时追加回放，所以无租户时是回放不是 skip。同一批经两种传输发送：用例层（`ScimFlows::handle`，组织级 provider）与 HTTP 层（`/scim/v2`，平台级 provider）。真实录制仍是用户环境欠账，脱敏规则见 `fixtures/scim/SOURCE.md`；登记册 G12、第 49 与 50 行已更新 | Task 30、P12 Task 40b |
| E-T30-6（Task 30 的第二阶段，**[设计方决定]**） | 合并 A 后 `admin::error::AdminError` 的 `From<AuthError>` 不再自带状态表：状态与 `code` 取自 `error::auth_status_and_code`（`status_and_code` 的同一份映射），只保留信封消息。随单一映射带来的差异：持久化失败为 503 `persistence_unavailable`（原 500 `internal_error`），限流为 `auth_throttled`（原 `throttled`），外部依赖失败为 `auth_unavailable`（原 `unavailable`） | Task 29、30 |
| E-T31-1（Task 31 实现中裁定，**[设计方决定]**，设计与代码优先于计划原文） | (1) `license_evaluation` 在 `backlog_drain` 之后、`scheduler` 之前：`startup_high_water`、一次性导入、`evaluate_once`，三者失败都只 WARN（L-1）；`LicenseWriter` 只由此步骤构造的 `LicenseEvaluator` 持有，评估循环与 `IdentityDirectory::run` 在所有 role 启动，E-T30-1(2) 登记的"生产把 `priority_reservation` 当未授权"缺陷就此消除（回归：`license_evaluation_publishes_into_the_runtime_handle`，未发布的评估读出 epoch 的 `t_eval`）。(2) server 二进制只信任嵌入的生产公钥（D8），所以 `[license] import_file`/`import_secret_ref` 的"验签通过并入库"路径在 app 层验收：`LicenseService::import_bootstrap`（系统 actor，以内容 sha256 为幂等键，`one_time_license_import_is_deduplicated`），进程级用例验证拒绝路径只 WARN `license.rejected` 且 `/health/ready` 仍 200，计划原文"两个实例以同一文件启动 -> 1 行"在 server 进程内无法用测试密钥签名，按设计改为 app 层并发导入。(3) `[server] public_base_url` 缺失时以 `http://127.0.0.1:<listen 端口>/` 回退并 WARN `public_base_url_unset`；`[session] secure = false` 只在 `public_base_url` 为 `http://localhost` 或 `http://127.0.0.1` 时接受（否则退出码 2，只报键路径）；`[identity] login_return_default` 经 `Sso::with_default_return_to` 生效；`[license]` 两个来源互斥。(4) 邀请创建路由：`InvitationCreation::Withheld`（api-http `AdminState.invitation_creation`），`POST /admin/v1/invitations` 无处理器（405），列表、更新、撤销照常；生产 `InvitationDelivery` 为 fail closed 的 `WithheldDelivery`，P8 邮件通道落地时改 `Mounted` 并换投递实现。"已登录且邮箱已验证的账户接受邀请"与"邀请创建的每 actor 限流"的落点均为 P8（与邮件通道同一时刻才有可达路径）：限流放在 `Onboarding::invite` 用例内（两种传输共用），接受路径在 `claim` 之外另加已登录入口，设计 §8.21 写明当前限制。(5) `CredentialWebhookSecrets` 更名 `ProviderSecrets`，并实现 `OidcCredentials`、`SamlCredentials`（经 `SpKeypair::validated`，EC 私钥在加载时拒绝，E-T21-5(2)），凭证按 provider 所属组织作用域从配置快照取；`SubkeySource`、`SecretResolver` 增加 `Arc<T>` 实现，`KeyRingSubkeys` 随全局失效读取 KEK 状态 `follow`。(6) `ProviderAdmin::new` 增第 5 个参数 `Arc<dyn SamlVerifier>`：创建、带 config 的更新、启用时调用 `check_idp_metadata`，已过期证书与读不出的元数据拒绝（`IdentityError::Validation`），30 天内到期 WARN `saml_idp_certificate_ending`（E-T21-5(1)）。(7) 认证链单一实例：`ApiAuthentication for Arc<A>`，推理管线与管理面共用 `Arc<Api>`（`with_external` 加 `with_bearer`）；`Edge.identity_header_names`/`webhook_header_names` 改为 `AuthHeaderNames`（由 `IdentityDirectory` 现行配置给出），否则可信头与 webhook 头在生产恒为空。(8) 诊断：`POST identity-providers/{id}/test`（对应 `/sso/readiness`）、`POST .../jwks/refresh`（只刷新受理请求的实例，不 bump 全局 revision，其余实例按 TTL 与未知 kid 收敛，D23 的"清其他实例缓存"未实现）、`GET .../debug-login` 与公开回调 `GET /auth/v1/oidc/debug/callback`（只支持 OIDC，platform_admin，回调返回脱敏 claims，不建用户与会话，IdP 须登记该重定向 URI）。ConfiguredThrottle 以 `RedisLoginThrottle` 加目录构造，onboarding 与 SCIM 共用同一实例（E-T28-1）。错了的代价：低 | Task 31、32 |
| E-T32-1（Task 32 批 3、批 4 回写，**[设计方决定]**，设计与代码优先于计划原文） | (1) 域名认领的验证、批准、撤销路由按认领记录 id 寻址，`POST /admin/v1/org-email-domains/{id}/verify`、`/approve`、`/revoke`，设计 §8.21.14 原写 `/{domain}/verify`，改为与实现一致。理由：`org_email_domains_live` 只在未撤销的行上保证域名唯一，同一域名可以有多条已撤销的历史行，只有 id 无歧义，且用例本就按 id 加载行并校验角色上限。(2) `license_usage_reconcile` 的 `admin_only = true`（E-T14-1），D35 原写四个任务全部为 false，只有它是例外，设计 §8.16 按此回写。(3) `identity-providers/{id}/jwks/refresh` 只刷新受理请求的实例，不递增全局 revision，D23 的"其他实例清缓存"没有实现，其余实例按 TTL 与未知 `kid` 收敛，设计 §8.21.14 如实写明，跨实例即时刷新归 P10。(4) 授权类告警实际产生 `license_feature_skipped` 与 `license_usage_drift` 两个设计原清单之外的类型，A.3.8 补入。(5) A.2-g24 的 47 行与 A.2-g25 的 5 行记"已验收"（Task 31 接入 server 后），涉及真实 IdP 的行另注 Keycloak live 欠账（E-LIVE-1），A.3.7 的 OIDC、SAML、JWT 行保持"实现中"，`/invitation/new` 保持"实现中"（P8）。(6) 三项未交付内容如实写入设计与路线图，不得回写为已完成：已登录账户接受邀请与邀请创建的每 actor 限流（落点 P8 邮件通道）、`AdminAuth` 构造请求上下文没有身份头与 webhook 头名称（可信头与 webhook 认证只在推理路径生效，登记给 Task 33 审计与 P10）、`scoped_ip_allowlist` 与 `key_route_acl` 的授权矩阵只有创建一个写入点（登记给 P10）。错了的代价：低 | Task 32 |

**P6 入口核对总结（Task 0，2026-11-02；E-T21-0 之后，③ 的 samael 结论与 ④ 的系统库部分已取消，Keycloak 部分保留）**：**带条件通过**。① P2 核心退出按 2026-11-02 用户临时解除（与 P3 track A 同前提）；② R2（§8.17.4 表 B 含 P0-R 裁定 12/13/18/19）与 R5（adr_009 Accepted）成立；③ adr_009 重跑：samael 0.0.22 仍为最新且无新安全公告，Issue #82（xmlsec 1.2.3x）与 PR #90（AES-192/256）仍 OPEN，DTD 处理未显式禁用、时间校验硬编码墙钟 —— 确认 R-12（Task 21 包装层时间判定与前置守卫），adr_009 触发条件 #3 未出现，Task 21 不阻塞；④ 系统库与 Keycloak 未安装 → **Tasks 0–20, 22, 24–27 可正常推进；Tasks 21, 23, 28–33 需用户提供依赖后方可开工**（E-T0-3 列出安装命令）。控制方已告知用户。

---
### Task 0: P6 入口核对（不编译，只写结论）

**Files:**
- Modify: 本计划"执行期裁定（回写）"表（核对结论逐条记为 `E-T0-<n>`）

**Interfaces:**
- Consumes: 路线图 P6 入口（P2 退出；R2、R5 完成）；adr_009 第 4 项"P6 开始时重跑评估"；P2 计划 Task 25 的退出记录。
- Produces: 入口结论（通过 / 带条件通过 / 阻塞），供控制方决定是否开工。

- [x] **Step 1: P2 核心退出核对**：读 P2 计划"执行期裁定"与 Task 25 记录，确认核心退出成立（全量测试通过、G3 事务级正式测量状态）。G3 正式测量仍未在 adr_007 环境完成时，记 `E-T0-1`：P6 入口按用户 2026-11-02 对 P2 后续任务的临时解除处理（与 track A 的 P3 同一前提），并向用户报告该前提。
- [x] **Step 2: R2、R5 核对**：确认设计 §8.17.4 表 B 已含 P0-R 裁定第 12、13、18、19 条的归类（liteadmin 不移植、`enterprise_custom_auth` 并入 `custom_auth_webhook`、定时 key 轮换归核心、`console_admin_assistant`）；确认 `docs/adrs/adr_034_saml_pure_rust_xml_signature.md` 状态为 Accepted、`docs/adrs/adr_009_saml_library_choice.md` 状态为 Superseded by ADR 034（Task 0 已按当时的 adr_009 执行，E-T21-0 之后以 adr_034 为准）。
- [x] **Step 3: 重跑 adr_009 评估**（已于 2026-11-02 按当时的 samael 路线执行，E-T0-2；E-T21-0 之后 samael 路线被 adr_034 取代，本步不再重复，adr_034 的入口条件在 Task 21 核对）（只读公开信息，不读 `enterprise/`）：crates.io 上 `samael` 的最新版本与发布时间；RustSec 与 GitHub 公告；issue #82（xmlsec 1.2.3x）、#90（AES-192/256）的状态；0.0.22 源码中 libxml2 解析是否禁用 DTD/外部实体；0.0.22 源码中 NotBefore/NotOnOrAfter/IssueInstant 是否以墙钟校验、能否配置为更宽或关闭（R-12，结论决定 Task 21 包装层的时间判定方式）。结论写入 `E-T0-2`；出现 adr_009 第 3 项触发条件 → 阻塞 Task 21 并报告用户。
- [x] **Step 4: 本机服务核对**（原系统库核对 `pkg-config`/`xmlsec1` 已由 E-T21-0 取消，adr_034 之后 SAML 路径无系统库依赖）：`LITELLM_TEST_KEYCLOAK_URL` 可达（`GET <url>/realms/master/.well-known/openid-configuration` 返回 200）。缺失项逐条写入 `E-T0-3`，作为"需用户动作"立即报告（R-17：Keycloak 26.x + JDK 21 是核心依赖，系统库安装改动本机环境，二者都不属于"G3/live 未决可继续"的常设授权；控制方已于 2026-11-02 告知用户）。不阻塞两者都不需要的任务（0、2–19、22、24–27，见"用户依赖与受阻任务"表）；Step 4 本身不阻塞 Task 0 完成。
- [x] **Step 5: Commit**：`docs(plan): record p6 entry checks`。

---

### Task 1: P6 测试支撑（Keycloak realm、浏览器会话、授权测试 key、webhook 对端）

**Files:**
- Create: `tests/test_suite/src/{keycloak.rs, browser.rs, license_keys.rs, webhook_peer.rs}`、`tests/test_suite/fixtures/license/test_keys.toml`
- Modify: `tests/test_suite/src/lib.rs`、`tests/test_suite/Cargo.toml`（`[dependencies]` 加 `ed25519-dalek`、`quick-xml`、`hmac`、`base64`、`litellm-util`；根 `Cargo.toml` workspace 依赖加 `ed25519-dalek`、`quick-xml`、`hmac`）、`tests/test_suite/ENVIRONMENT.md`（"用户需提供"中的全部变量名与含义、Keycloak realm 规则）、`tests/test_suite/suite/harness.rs`
- Test: `tests/test_suite/suite/harness.rs`

**Interfaces:**
- Consumes: P1 `infra-http::{HttpClients, OutboundClient, PoolKey, UrlPolicy::with_allowed}`；`support::live::{mode, evaluate, skip_log}`；`litellm_util::secret::SecretValue`。
- Produces:
  - `keycloak::KeycloakAdmin::connect(case: &str) -> Result<Option<KeycloakAdmin>, SupportError>`（变量缺失时按 live 规则：local 记 `skipped.tsv` 返回 `None`，release/record 失败）；`KeycloakAdmin::create_realm(&self) -> Result<Realm, SupportError>`（名 `lgwtest-<wstag>-<case>`）；`Realm::delete(self) -> Result<(), SupportError>`（`async`，`DELETE /admin/realms/<name>`，每个用例末尾显式调用；`Drop` 只在未删除时记 WARN 写出遗留 realm 名，不做 I/O，R-16）；`Realm { pub name: String, pub issuer: Url }`；`Realm::oidc_client(&self, spec: OidcClientSpec { client_id, redirect_uri: Url, confidential: bool }) -> Result<ClientCreds { client_id: String, secret: Option<SecretValue> }, _>`；`Realm::saml_client(&self, spec: SamlClientSpec { entity_id, acs_url: Url, sign_document: bool, sign_assertions: bool, signature_algorithm: &'static str /*"RSA_SHA256"|"RSA_SHA1"*/, encrypt_assertions: bool }) -> Result<SamlClient { idp_metadata_xml: String }, _>`；`Realm::user(&self, spec: UserSpec { username, email, email_verified: bool, password: SecretValue, groups: Vec<String>, attributes: BTreeMap<String, Vec<String>> }) -> Result<UserId(String), _>`；`Realm::hardcoded_claim(&self, client_id, claim, value)`；`Realm::groups_claim(&self, client_id)`；`Realm::service_account_token(&self, client: &ClientCreds) -> Result<SecretValue, _>`
  - `browser::Browser::new(allow: Vec<IpNet>) -> Browser`（cookie 罐 + 手动重定向，最多 10 跳）；`get(&mut self, url: &Url) -> Result<Page { status, location: Option<Url>, body: String }, _>`；`post_form(&mut self, url, fields: &[(&str, &str)])`；`keycloak_login(&mut self, page: &Page, username, password: &SecretValue) -> Result<Page, _>`（解析 `kc-form-login` 的 action 并提交）；`saml_post_form(page: &Page) -> Result<SamlPost { acs: Url, saml_response: String, relay_state: Option<String> }, _>`
  - `license_keys::TestKeys::load() -> TestKeys`（读 `fixtures/license/test_keys.toml`：`lic-test-a`、`lic-test-b`（license 用途）、`srl-test-a`（srl 用途）、`lic-test-revoked`，每个含 32 字节种子 hex、签发窗口）；`TestKeys::signing_key(&self, key_id: &str) -> ed25519_dalek::SigningKey`；Task 10 在本模块追加 `TestKeys::trusted(&self) -> litellm_infra_license::TrustedKeys` 与 `sign_envelope(format: &str, key_id: &str, payload: &[u8]) -> Vec<u8>`（基于 Task 3 的 `signing_input`），Task 11 追加 `TestSigner(SigningKey)` 对 `Ed25519Signer` 的实现
  - `webhook_peer::WebhookPeer::start(secret: SecretValue, script: PeerScript) -> WebhookPeer { url: Url, received: Arc<Mutex<Vec<ReceivedCall>>> }`（本机 axum 服务；校验 `X-LiteLLM-Signature` ±300 s；按 `PeerScript` 返回 allow/deny/延迟/错误签名/超时）
- [x] **Step 1: 写失败测试**（`suite/harness.rs`）：
  - `harness::keycloak_realm_is_created_and_deleted`：建 realm、oidc client、用户；`GET <issuer>/.well-known/openid-configuration` → 200；`realm.delete().await` 后同一 URL → 404。
  - `harness::browser_completes_keycloak_password_login`：以 `response_type=code` 访问 authorize，`keycloak_login` 后 `location` 指向 redirect_uri 且带 `code` 与原 `state`。
  - `harness::test_keys_sign_and_verify`：每个测试种子签 `b"litellm-rs-license/1\0" ‖ payload`，`ed25519_dalek::VerifyingKey::verify_strict` 通过；改 1 字节失败。
  - `harness::webhook_peer_checks_and_signs`：时间戳偏 301 s 的请求被拒（401）；正确请求得到带签名的响应且签名可验证。
- [x] **Step 2: 红（R-10）**：`lockf -k /Users/aidenpan/RustroverProjects/litellm/.worktrees/.cargo-compile.lock cargo check --profile release-fast -p litellm-test-suite --tests` → 编译失败（新用例引用的符号尚不存在）；不跑测试。
- [x] **Step 3: 实现**支撑模块与 fixture（种子由 `SecretRng` 一次性生成后写入 fixture，提交正文注明"测试专用、非生产"）。
- [x] **Step 4: 绿（本任务唯一一次测试运行，R-10）**（无 Keycloak 时前两条记入 `skipped.tsv`，其余 passed）。
- [x] **Step 5: Commit**：`test(support): keycloak realms, browser flow, license test keys and webhook peer`。

---

### Task 2: domain `FeatureId` 注册表、`entitled` 与 `classify_write`（§8.17.4、§8.17.5）

**Files:**
- Create: `crates/domain/src/license/{mod.rs, feature.rs, gate.rs}`；Modify: `crates/domain/src/lib.rs`（`pub mod license;`）
- Test: `tests/test_suite/suite/domain/license.rs`（Modify `suite/domain/mod.rs`）

**Interfaces:**
- Consumes: P0 `state::license::{LicenseState, LicenseState::controlled_features_available}`；`ipnet::IpNet`（domain 已可用 `net` 模块；若 domain 尚无 `ipnet` 依赖，在 `crates/domain/Cargo.toml` 加 workspace `ipnet`——纯数据结构库）。
- Produces:
  - `license::feature::FeatureId`：42 个变体，稳定 id 与 §8.17.4 表 C 逐字一致（`saml_sso`、`org_idp`、`scim`、`jwt_auth`、`jwt_key_mapping`、`oauth2_introspection`、`custom_sso_webhook`、`mcp_idp_token_exchange`、`scoped_ip_allowlist`、`key_route_acl`、`enforced_params`、`key_duration_policy`、`passthrough_route_acl`、`custom_public_routes`、`guardrail_opt_out`、`guardrail_dynamic_params`、`scoped_guardrails`、`scoped_policies`、`scoped_prompts`、`ent_guardrail.llama_guard`、`ent_guardrail.llm_guard`、`ent_guardrail.secret_detection`、`ent_guardrail.banned_keywords`、`ent_guardrail.openai_moderation`、`ent_guardrail.google_text_moderation`、`team_metadata_validation_hook`、`scoped_callbacks`、`callback.gcs_bucket`、`callback.azure_blob`、`callback.gcs_pubsub`、`alert.pagerduty`、`alert.email_sendgrid`、`alert.email_resend`、`request_callback_override`、`priority_reservation`、`email_branding`、`ui_customization`、`auto_router`、`projects`、`worker_registry`、`admin_mcp`、`console_admin_assistant`）；`persisted_names!` 生成 `id()`/`FromStr`；`FeatureId::ALL: [FeatureId; 42]`；`behavior(self) -> UnlicensedBehavior { BlockRequest, DenyNewConfig, SkipWithAlert }`（按表 C：block 19 个、deny 8 个、skip 15 个）；`requires(self) -> Option<FeatureId>`（只有 `JwtKeyMapping → JwtAuth`；表 C 中"至少一种 SSO""jwt_auth 或 SSO"是配置前提，由拥有该配置的用例校验，不是授权依赖）；`scope(self) -> FeatureScope { Platform, PlatformOrOrg, Scoped, Request }`，取值：Platform = `oauth2_introspection, custom_sso_webhook, custom_public_routes, worker_registry, admin_mcp, ui_customization, email_branding, console_admin_assistant, callback.*, alert.*`；PlatformOrOrg = `saml_sso, org_idp, scim, jwt_auth, jwt_key_mapping, ent_guardrail.*, auto_router, projects, team_metadata_validation_hook`；Scoped = `scoped_ip_allowlist, key_route_acl, enforced_params, key_duration_policy, passthrough_route_acl, guardrail_opt_out, scoped_guardrails, scoped_policies, scoped_prompts, scoped_callbacks, priority_reservation`；Request = `guardrail_dynamic_params, request_callback_override, mcp_idp_token_exchange`
  - `license::feature::FeatureSet(u64)`：`empty()`、`all()`、`insert`、`contains`、`iter`
  - `license::gate::{LicenseEvaluation { pub state: LicenseState, pub features: FeatureSet, pub limits: Limits, pub effective_license: Option<LicenseId>, pub t_eval: Timestamp, pub expires_at: Option<Timestamp>, pub grace_until: Option<Timestamp>, pub over_limit_since: Option<Timestamp>, pub rollback_detected_at: Option<Timestamp> }, Entitlement { Entitled, Unlicensed { behavior: UnlicensedBehavior } }, entitled(eval: &LicenseEvaluation, f: FeatureId) -> Entitlement}`（`state.controlled_features_available() && features.contains(f) && requires(f) 也满足`）；`LicenseEvaluation::community(t_eval)`
  - `license::gate::{GatedConfig, WriteClass { Create, Expand, Neutral, Narrow, Disable, Delete }, classify_write(f: FeatureId, before: Option<&GatedConfig>, after: Option<&GatedConfig>) -> WriteClass}`；`GatedConfig { Cidrs(BTreeSet<IpNet>), Routes(BTreeSet<String>), Mounts(BTreeSet<String>), Destinations(BTreeSet<String>), Idp(IdpGate { enabled: bool, mappings: BTreeSet<String>, max_role_rank: u8 /*0 最高*/ }), Enabled(bool), Count(u64), DurationCap(Option<u64> /*秒，None = 不限*/), Opaque([u8; 32]) }`。规则：`(None, Some)` → Create；`(Some, None)` → Delete；集合型：after ⊋ before → Expand，after ⊊ before → Narrow，相等 → Neutral，不可比 → Expand；`Idp`：`enabled` 由 true→false 且其余不扩大 → Disable，新增 mapping 或 `max_role_rank` 变小（变高）→ Expand，只删除 mapping 或降低 max_role → Narrow；`Enabled(true→false)` → Disable、`false→true` → Expand；`Count` 增加 → Expand、减少 → Narrow；`DurationCap`：上限变大或变为 None → Expand；`Opaque` 不同 → Expand（无法判定按扩大，§8.17.5）；变体不一致 → Expand
  - `license::gate::write_allowed(entitlement: Entitlement, class: WriteClass) -> bool`（`Neutral|Narrow|Disable|Delete` 恒 true，L-4；`Create|Expand` 仅 `Entitled`）
- [x] **Step 1: 写失败测试**：
  - `license::feature_ids_match_design_table_c`：`FeatureId::ALL` 的 `id()` 集合与本任务列出的 42 个字符串逐一相等；`FromStr` 往返；未知 id → `Err`。
  - `license::behaviors_match_design_table_c`：block/deny/skip 三个集合分别等于本任务列出的成员（19/8/15）。
  - `license::entitled_requires_available_state_feature_and_dependency`：对 7 个 `LicenseState` × {含/不含 f} 判定；`jwt_key_mapping` 在只含它而不含 `jwt_auth` 时为 `Unlicensed { BlockRequest }`。
  - `license::classify_write_matrix_for_every_feature`（D24）：对 42 个特性各取一个代表 `GatedConfig`（同一测试内的表，例：`scoped_ip_allowlist` 用 `Cidrs`、`saml_sso` 用 `Idp`、`priority_reservation` 用 `Count`、`key_duration_policy` 用 `DurationCap`、`ui_customization` 用 `Opaque`），断言 Create/Expand/Narrow/Delete 四类各一次得到预期 `WriteClass`，并对每类断言 `write_allowed(Unlicensed{..}, class)` 与 L-4 一致。
  - `license::incomparable_or_unknown_changes_are_expand`：`Cidrs({10.0.0.0/8}) → Cidrs({192.168.0.0/16})` → Expand；`Opaque(a) → Opaque(b)` → Expand；变体不同 → Expand。
  - `license::idp_disable_and_mapping_changes`：enabled true→false → Disable；新增 mapping → Expand；max_role 由 member 升到 org_admin → Expand。
- [x] **Step 2: 红（R-10）**：`lockf -k /Users/aidenpan/RustroverProjects/litellm/.worktrees/.cargo-compile.lock cargo check --profile release-fast -p litellm-test-suite --tests` → 编译失败（新用例引用的符号尚不存在）；不跑测试。
- [x] **Step 3: 实现**。
- [x] **Step 4: 绿（本任务唯一一次测试运行，R-10）** → passed。
- [x] **Step 5: Commit**：`feat(domain): feature id registry, entitlement and gated write classification`。

---

### Task 3: domain 授权文档、吊销列表、生效选择、limits 与时钟（§8.17.3、§8.17.6–§8.17.9）

**Files:**
- Create: `crates/domain/src/license/{document.rs, select.rs, limits.rs, clock.rs}`
- Test: `tests/test_suite/suite/domain/license.rs`

**Interfaces:**
- Consumes: Task 2；P0 `state::license::{LicenseInput, LicenseFacts, LicenseInvalidity, evaluate_state}`；`ids`（新增 `LicenseId(Ulid)`，`define_ulid_id!`）。
- Produces:
  - `document::KeyPurpose { License, Srl }`（R-1：唯一定义处，`ports::license` 与 `license-signer` 都引用它；`format(self) -> &'static str` 分别为 `LICENSE_FORMAT`、`SRL_FORMAT`）
  - `document::{LICENSE_FORMAT: &str = "litellm-rs-license/1", SRL_FORMAT: &str = "litellm-rs-srl/1", signing_input(format: &str, payload: &[u8]) -> Vec<u8> /* format ‖ 0x00 ‖ payload */, Envelope { format: String, key_id: String, payload: Vec<u8>, signature: [u8; 64] }, parse_envelope(bytes: &[u8]) -> Result<Envelope, DocError> /* JSON；base64url 无填充；签名恰 64 字节 */, ParsedLicense { license_id: LicenseId, licensee_name: String, licensee_contact: String, install_id: Option<Uuid>, issued_at, not_before, expires_at: Timestamp, grace_days: u32, features: FeatureSet, unknown_features: Vec<String>, limits: Limits, unknown_limits: Vec<String>, min_srl_sequence: Option<u64> }, parse_license_payload(bytes: &[u8]) -> Result<ParsedLicense, DocError>, ParsedSrl { srl_id: String, sequence: u64, issued_at: Timestamp, revoked: Vec<Revocation { license_id: LicenseId, revoked_at: Timestamp, reason: String }> }, parse_srl_payload(bytes) -> Result<ParsedSrl, DocError>, DocError { Json(String), Format, BadBase64, BadSignatureLength, Window /*not_before > expires_at 或跨度 > 400 天*/, GraceTooLong /*> 30*/, UnknownCritical(String) }}`；`features = ["*"]` → `FeatureSet::all()`；`grace_days` 缺省 14；`KNOWN_CRITICAL: &[&str] = &[]`
  - `limits::{Limits { max_users, max_orgs, max_teams, max_idp_users: Option<u64> }, LimitCounter { Users, Orgs, Teams, IdpUsers, AutoRouter(String) } /* name(): "users"…"auto_router:<cap>" */, LimitPoint { ScimProvision, ScimReactivate, ScimBulk, ControlledJit, JwtUpsert, NewControlledLink, AdminCreateUser, InviteUser, PlatformOidcJit, CreateOrg, CreateTeamAdmin, CreateTeamScim, AutoRouterCreate { capability: String } }, counters_for(point: &LimitPoint) -> Vec<LimitCounter>, LimitOutcome { Allow, AllowOverLimit { counter: LimitCounter }, Reject { counter: LimitCounter } }, limit_outcome(point: &LimitPoint, after: &BTreeMap<LimitCounter, u64>, limits: Option<&Limits> /*None = community*/, auto_router_entitled: bool) -> LimitOutcome, over_limit(after_core: &BTreeMap<LimitCounter, u64>, limits: &Limits) -> bool}`：执行点表逐行照 §8.17.9（SCIM 三个点与受控 JIT、JWT upsert：`users`、`idp_users` 硬拒；新受控链接：`idp_users` 硬拒；管理创建/邀请/平台 OIDC JIT：`users` 越线 → `AllowOverLimit`；建组织 `orgs` 同；管理建 team `teams` 同、SCIM 建组 `teams` 硬拒；auto router 未授权时上限 1 硬拒、授权时不限）；community（`limits = None`）除 auto router 外一律 `Allow`
  - `select::{Candidate { parsed: ParsedLicense, signature_ok: bool } /* id() = parsed.license_id（E-T3-1：不再有独立 id 字段）*/, CandidateStatus { Effective, Superseded, PendingSrl, NotYetValid, InstallMismatch, Revoked, Invalid } /* 声明顺序即同 id 多候选时的状态优先序；Task 12/13 映射为字符串时必须显式 match，不得经判别值或 Ord */, Selection { effective: Option<ParsedLicense>, statuses: BTreeMap<LicenseId, CandidateStatus>, /* 私有 input */ }, select_effective(cands: &[Candidate], srl: Option<&ParsedSrl>, install_id: Uuid, t_eval: Timestamp) -> Selection /* 逐候选判定，不按 id 查表 */, license_input(sel: &Selection, over_limit_since: Option<Timestamp>) -> LicenseInput}`：生效 = 验签通过、未吊销、install_id 匹配或缺省、`srl.sequence ≥ min_srl_sequence`、`not_before ≤ t_eval` 中 `issued_at` 最新者，不合并 features；无生效者而存在 `PendingSrl`/`NotYetValid` → `LicenseInput::Present(srl_pending = true 或 not_before 未到)` 使状态为 `Pending`；全部被吊销或无效 → `Invalid(Revoked)`/`Absent`
  - `clock::{t_eval(pg_now: Timestamp, high_water: Timestamp) -> Timestamp /* max */, is_rollback(pg_now, high_water) -> bool /* pg_now < high_water - 10 min */, ROLLBACK_TOLERANCE: SignedDuration = 10 min, startup_high_water(stored: Timestamp, max_audit_at: Option<Timestamp>, max_spend_event_at: Option<Timestamp>) -> Timestamp}`
- [x] **Step 1: 写失败测试**：
  - `license::envelope_rejects_malformed_inputs`：缺字段、非 base64url、签名 63/65 字节、`format` 不是两个已知值之一。
  - `license::payload_validation_bounds`：跨度 400 天通过、400 天 + 1 s → `Window`；`grace_days = 30` 通过、31 → `GraceTooLong`；缺省 14；`crit = ["x"]` → `UnknownCritical("x")`；`features = ["scim","future_x"]` → features 含 scim 且 `unknown_features = ["future_x"]`；`["*"]` → 全部。
  - `license::signing_inputs_are_domain_separated`：`signing_input(LICENSE_FORMAT, p) != signing_input(SRL_FORMAT, p)`，前缀以单个 `0x00` 结尾。
  - `license::selection_picks_latest_valid_without_merging`：A（issued 1 月，features {scim}）与 B（issued 2 月，features {saml_sso}）→ 生效 B，A `Superseded`，features 只有 saml_sso；删除 B 后 A 生效。
  - `license::selection_excludes_revoked_mismatched_and_pending`：吊销 → `Revoked`；install_id 不同 → `InstallMismatch`；`min_srl_sequence = 5` 而 SRL 为 4 → `PendingSrl` 且状态求值为 `Pending`；`not_before` 在 t_eval 后 1 s → `NotYetValid`、`Pending`。
  - `license::limit_points_follow_design_table`：每个 `LimitPoint` 在 `after = limit` 时 `Allow`、`limit + 1` 时按表为 `Reject` 或 `AllowOverLimit`；`limits = None` 时除 auto router 外 `Allow`；`AutoRouterCreate` 未授权且已有 1 → `Reject`。
  - `license::rollback_and_t_eval`：`pg_now = hw - 10 min` 不是回拨，`hw - 10 min - 1 s` 是；`t_eval` 取较大值；`startup_high_water` 取三者最大。
- [x] **Step 2: 红（R-10）**：`lockf -k /Users/aidenpan/RustroverProjects/litellm/.worktrees/.cargo-compile.lock cargo check --profile release-fast -p litellm-test-suite --tests` → 编译失败（新用例引用的符号尚不存在）；不跑测试。
- [x] **Step 3: 实现**。
- [x] **Step 4: 绿（本任务唯一一次测试运行，R-10）** → passed。
- [x] **Step 5: Commit**：`feat(domain): license documents, effective selection, limits and clock rules`。

---

### Task 4: RBAC 扩展：身份与授权资源（§6.2、§8.21.12、§8.17.15）

**Files:**
- Modify: `crates/domain/src/authz.rs`
- Test: `tests/test_suite/suite/domain/authz_identity.rs`

**Interfaces:**
- Consumes: P0/P2 `authz::{authorize, Subject, Caller, Action, AdminResource, Target, Role}`。
- Produces:
  - `AdminResource` 新增：`IdentityProviders`、`RoleMappings`、`ScimTokens`、`ScimGuard`、`EmailDomains`、`JwtKeyMappings`、`UserIdentities`、`AuthSettings`（`platform_settings` 认证部分）、`AuthPolicy`（`organizations.auth_policy`）、`Sessions`、`Invitations`、`License`（授权与吊销列表）、`DeploymentIdentity`
  - `Action` 新增：`ApproveEmailDomain`、`ApproveScimGuard`、`MergeUsers`、`ConfirmPlatformRoleMapping`、`ReadEntitlements`
  - `Target` 新增字段 `provider_scope: Option<ProviderScope { Platform, Org(OrgId) }>`（`Default` 为 None；身份资源的 Target 由 DB 行构造，P10 carry (1)）
  - 判定（§8.21.12 表逐格）：平台级 provider 及其子资源（mappings、SCIM token、guard、jwt-key-mappings）只有 platform_admin 写、platform_viewer 读；组织级的由 platform_admin 或本组织 org_admin 写（`org_idp` 门控在 app 层，不在 authz）；`EmailDomains`：org_admin 发起（`Write`，本组织），`ApproveEmailDomain` 只 platform_admin；`UserIdentities`：platform_admin 全部、org_admin 本组织用户中由本组织 provider 链接的身份（Target.provider_scope = Org(本组织)）、member 只读自己的（Target.owner_user = 自己）；`MergeUsers`：platform_admin，或两个用户都在本组织且都无平台角色的 org_admin（后一条件由 app 以 DB 行构造两个 Target 并都通过时才允许）；`AuthSettings`：platform_admin 写、platform_viewer 读；`AuthPolicy`：platform_admin、本组织 org_admin 写；`Sessions`：platform_admin 全部、org_admin 本组织成员、本人；`Invitations`：platform_admin、本组织 org_admin、本团队 team_admin（§8.11.1）；`License`：platform_admin 写、platform_viewer 读；`ReadEntitlements`：任意有 admin scope 的 key 或任意会话；`DeploymentIdentity`：只 platform_admin（读亦然）；`ConfirmPlatformRoleMapping`：只 platform_admin；`ApproveScimGuard`：platform_admin（平台级 provider）或本组织 org_admin（本组织 provider）
- [x] **Step 1: 写失败测试**：`authz_identity::table_8_21_12_cell_by_cell`——以 §8.21.12 表（含本任务补充的授权资源）为数据，每格一个断言（角色 × 资源 × {Read, Write, 特权动作} × {平台级, 本组织, 他组织}），"—" 格为 Deny；`authz_identity::org_admin_cannot_touch_other_org_provider`；`authz_identity::viewer_never_reads_deployment_identity`；`authz_identity::entitlements_readable_by_any_admin_caller`（`Caller::Key` 带 `admin:read` 与 `Caller::Session` 均 Allow，仅 `inference` scope 的 key → `MissingKeyScope(AdminRead)`）。；`authz_identity::external_caller_needs_admin_scope_for_admin_actions`（R-7）：`Caller::External { scopes: {Inference}, .. }` 带 org_admin grants 调 `Write(IdentityProviders)` → `MissingKeyScope(AdminWrite)`；`scopes ⊇ {AdminWrite}` → 按 grants Allow；`Action::Inference` 对 `{Inference}` Allow。
- [x] **Step 2: 红（R-10）**：`lockf -k /Users/aidenpan/RustroverProjects/litellm/.worktrees/.cargo-compile.lock cargo check --profile release-fast -p litellm-test-suite --tests` → 编译失败（新用例引用的符号尚不存在）；不跑测试。
- [x] **Step 3: 实现**（只加新匹配臂；不改既有资源的判定）。
- [x] **Step 4: 绿（本任务唯一一次测试运行，R-10）**（同时 `domain::authz` 既有用例仍 passed）。
- [x] **Step 5: Commit**：`feat(domain): rbac rules for identity, session and license resources`。

---

### Task 5: domain 身份 A：provider 种类与作用域、配置结构、角色映射上限链、同步差异与登录判定（§8.21.2–§8.21.6）

**Files:**
- Create: `crates/domain/src/identity/{mod.rs, provider.rs, mapping.rs, login.rs}`；Modify: `crates/domain/src/{lib.rs, ids.rs}`（`IdentityProviderId` 已由 Task 9′ 交付；本任务加 `RoleMappingId`、`UserIdentityId`、`ScimTokenId`、`InvitationId`、`ScimGroupId`、`EmailDomainClaimId`）
- Test: `tests/test_suite/suite/domain/identity.rs`

**Interfaces:**
- Consumes: Task 2（`FeatureId`）、Task 4（`Role` 层级）、Task 9′（`IdentityProviderId`）；P2 `authz::role_ceiling_allows`。
- Produces:
  - `provider::{ProviderKind { Oidc, Saml, Scim, Jwt, Oauth2Introspection, Oauth2Proxy, CustomAuthWebhook, CustomSsoWebhook } /* persisted_names */, ProviderScope (re-export Task 4), allowed_scope(kind, scope) -> bool /* 组织级只允许 Oidc|Saml|Scim|Jwt */, required_features(kind, scope) -> Vec<FeatureId> /* §8.21.2 表：Oidc 平台 = []，组织 = [OrgIdp]；Saml = [SamlSso](+OrgIdp)；Scim = [Scim](+OrgIdp)；Jwt = [JwtAuth](+OrgIdp)；Oauth2Introspection = [Oauth2Introspection]；Oauth2Proxy、CustomAuthWebhook = []；CustomSsoWebhook = [CustomSsoWebhook] */, ProviderConfig { Oidc(OidcConfig), Saml(SamlConfig), Scim(ScimConfig), Jwt(JwtConfig), Introspection(IntrospectionConfig), Oauth2Proxy(TrustedHeaderConfig), AuthWebhook(AuthWebhookConfig), SsoWebhook(SsoWebhookConfig) }, validate_config(kind, scope, json: &serde_json::Value) -> Result<ProviderConfig, ConfigError>}`；各配置结构字段：`OidcConfig { template: OidcTemplate { Google { hd: Option<String> }, Microsoft { tenant_id: String, graph_groups: bool }, Generic }, issuer: Url, client_id: String, scopes: Vec<String> /*必含 openid*/, email_trust: EmailTrust { VerifiedClaim, TenantPinned }, claim_map: ClaimMap { subject: String = "sub", email, display_name, groups: Option<String> }, allowed_email_domains: Vec<String>, required_groups: Vec<String>, end_session_endpoint: Option<Url> }`（`TenantPinned` 要求 Microsoft 的 issuer 为 `https://login.microsoftonline.com/{tid}/v2.0` 且 tid 非 `common/organizations/consumers`，或 Google 带 `hd`）；`SamlConfig { idp_metadata_xml: String, idp_entity_id: String, sp_entity_id: String, want_assertions_signed: bool = true, allow_idp_initiated: bool = false, authn_requests_signed: bool, max_issue_delay_s: u32 = 90 (1..=300), allowed_signature_algorithms: Vec<String> /*只能是允许表子集，空 → 拒绝*/, nameid_format: Option<String>, attribute_map: ClaimMap, allowed_email_domains, required_groups }`；`ScimConfig { auto_create_team_org_id: Option<OrgId>, guard: GuardConfig { threshold_min: u32 = 50, threshold_pct: Decimal = 0.10, window_s: u32 = 900 } }`；`JwtConfig { issuer: String, audience: String, jwks_uri: Url, tenant_claim: Option<(String, String)> /*组织级多租户 issuer 必填*/, claim_map: JwtClaimMap { user_id, email, team_id, team_ids, org_id, roles, scopes, end_user }, max_token_lifetime_s: u32 = 86400, unregistered_behavior: Unregistered { Reject, DefaultTeam(TeamId) } = Reject, user_id_upsert: bool, allow_admin_scopes: bool, userinfo: Option<Url> }`；`IntrospectionConfig { endpoint: Url, client_id: String, expected_client_id: Option<String>, expected_aud: Option<String>, user_field: String, team_field: String }`；`TrustedHeaderConfig { user_id_header: String, email_header: Option<String>, team_header: Option<String> }`（头名拒绝含 role/roles/scope 的名字，大小写不敏感）；`AuthWebhookConfig { url: Url /*必须 https*/, header_allowlist: Vec<String>, forward_credential: bool = false, timeout_ms: u32 = 2000 (1..=5000), mode: WebhookMode { Exclusive, FallbackAfterKeys } }`；`SsoWebhookConfig { url: Url, timeout_ms }`
  - `mapping::{MappingMatch { Group(String), ClaimValue { claim: String, value: String }, ScimGroup(String) }, MappingTarget { Platform(Role), Org(OrgId, Role), Team(TeamId, Role) } (`type GrantTarget = MappingTarget`), RoleMapping { id, match_: MappingMatch, target: MappingTarget, confirm_platform_role: bool }, mapping_write_allowed(target: &MappingTarget, provider_scope: ProviderScope, provider_max_role: Role, creator_grants: &[RoleGrant], confirm: bool) -> Result<(), MappingError>, effective_grants(mappings: &[RoleMapping], assertion: &VerifiedAssertion, provider_scope, provider_max_role) -> BTreeSet<GrantTarget> /* 评估时再次校验上限，超限的条目被丢弃并返回在 dropped 中 */, RoleSync { Sync, JitOnly }, sync_diff(current_from_provider: &BTreeSet<GrantTarget>, desired: &BTreeSet<GrantTarget>, mode: RoleSync, first_login: bool) -> RoleDiff { add: Vec<GrantTarget>, remove: Vec<GrantTarget> }, MappingError { AboveProviderMax, AboveCreator, OrgProviderPlatformRole, OrgProviderOtherOrg, BillingAdminNotMappable, PlatformRoleNeedsConfirmation, OrgMaxAboveOrgAdmin }}`（`mapping.role ≤ provider.max_role ≤ 创建者角色`；组织级 provider 的 max_role ≤ org_admin、目标只能是本组织或本组织 team；`billing_admin` 永不可映射；平台角色需 `confirm_platform_role`）
  - `login::{VerifiedAssertion { provider: IdentityProviderId, subject: String, email: Option<String>, email_verified: Option<bool>, tenant: Option<String>, display_name: Option<String>, groups: Vec<String>, claims: BTreeMap<String, Vec<String>> }, email_trusted(cfg_trust: EmailTrust, a: &VerifiedAssertion, pinned_tenant: Option<&str>) -> bool, LoginFacts { linked_user: Option<LinkedUser { id, status, home_org }>, provider_scope, jit_enabled: bool, email_trusted: bool, email_domain_verified_for_org: bool, invitation: Option<InvitationMatch { user: UserId }>, allowed_email_domains: &[String], required_groups: &[String], groups: &[String], org_policy: Option<OrgAuthPolicy>, user_is_platform_admin: bool }, LoginPlan { Existing(UserId), LinkInvited(UserId), JitPlatform, JitOrg(OrgId) }, LoginDenied { Disabled, NotProvisioned, EmailUntrusted, DomainNotAllowed, MissingRequiredGroup, PolicyRequiresOtherProvider, LocalLoginDisabledByPolicy }, decide_login(f: &LoginFacts) -> Result<LoginPlan, LoginDenied>, OrgAuthPolicy { sso_enforced: bool, allowed_providers: Vec<IdentityProviderId> }, IdentityChannel { PlatformOidc, OrgIdp, Saml, Scim, Jwt, CustomSso, AgentEnrollment } /* persisted_names 与 `user_identities.channel` 一致；`controlled()` 对 OrgIdp|Saml|Scim|Jwt|CustomSso 为 true（D41） */}`：步骤顺序照 §8.21.4 回调后处理 1、2、5（命中链接 → Existing；否则邀请且 email 可信且域名匹配 → LinkInvited；否则平台级且 jit → JitPlatform（平台级 JIT 不要求 email 可信，因为不据 email 判断归属）；组织级须 jit_enabled ∧ email 可信 ∧ 域名已验证 → JitOrg；`allowed_email_domains`/`required_groups` 在第 5 步检查；platform_admin 不受组织策略约束）
- [x] **Step 1: 写失败测试**：
  - `identity::scope_table_8_21_2`：8 种 kind × 2 作用域的 `allowed_scope` 与 `required_features` 与设计表逐格一致。
  - `identity::config_validation_rejects_inline_secrets_and_bad_values`：配置 JSON 含 `client_secret`/`private_key`/`hmac_secret` 任一键 → `ConfigError::InlineSecret`；webhook `http://` → 拒；`timeout_ms = 5001` → 拒；SAML 允许表含 `rsa-sha1` 或为空 → 拒；可信头名 `X-Role` → 拒；组织级 JWT 的 issuer 为 `https://login.microsoftonline.com/common/v2.0` 且无 `tenant_claim` → 拒。
  - `identity::mapping_ceiling_chain`：org provider max_role=org_admin、映射 org_admin → Ok；映射 team_admin 到他组织 team → `OrgProviderOtherOrg`；映射 platform_admin 无确认 → `PlatformRoleNeedsConfirmation`；`billing_admin` → `BillingAdminNotMappable`；创建者 team_admin 设 max_role org_admin → `AboveCreator`。
  - `identity::evaluation_rechecks_lowered_max_role`：mapping 写入时 org_admin，provider max_role 随后降为 member → `effective_grants` 丢弃该条并在 dropped 中报告。
  - `identity::sync_diff_modes`：`Sync` 下 current {A,B}、desired {B,C} → add [C] remove [A]；`JitOnly` 且非首次登录 → 空 diff；首次登录 → add desired。
  - `identity::decide_login_steps`：逐条覆盖 `LoginPlan` 四种与 `LoginDenied` 七种；`email_verified = false` 且 `VerifiedClaim` → 组织级 JIT `EmailUntrusted`；`sso_enforced` 组织的用户经本地密码 → `LocalLoginDisabledByPolicy`，platform_admin 例外。
  - `identity::tid_pinning_rules`（R-14）：`TenantPinned` + Microsoft 模板：issuer `https://login.microsoftonline.com/<tid>/v2.0` 且断言 `tenant = <tid>` → `email_trusted = true`；`tenant` 为另一 tid → false；issuer 为 `common`/`organizations`/`consumers` → `validate_config` 拒绝。
- [x] **Step 2: 红（R-10）**：`lockf -k /Users/aidenpan/RustroverProjects/litellm/.worktrees/.cargo-compile.lock cargo check --profile release-fast -p litellm-test-suite --tests` → 编译失败（新用例引用的符号尚不存在）；不跑测试。
- [x] **Step 3: 实现**。
- [x] **Step 4: 绿（本任务唯一一次测试运行，R-10）** → passed。
- [x] **Step 5: Commit**：`feat(domain): identity providers, role mapping ceiling and login decision`。

---

### Task 6: domain 身份 B：客户端 IP、CIDR 白名单、密码策略、登录限流、会话时限、`return_to`、JWT 与 webhook 规则（§8.21.8–§8.21.10）

**Files:**
- Create: `crates/domain/src/identity/{network.rs, password.rs, throttle.rs, session.rs, jwt.rs, webhook.rs}`（`net::client_ip` 已由 Task 9′ 交付，本任务不改 `net.rs`）
- Test: `tests/test_suite/suite/domain/identity.rs`

**Interfaces:**
- Consumes: Task 5；`ipnet`、`sha2`；`hmac`（纯计算库，domain 新增依赖，用于 webhook 签名的规范计算）。
- Produces:
  - `identity::network::{CidrLayers { platform: Option<Vec<IpNet>>, org: Option<Vec<IpNet>>, key: Option<Vec<IpNet>>, scim_token: Option<Vec<IpNet>> }, allowed(ip: IpAddr, layers: &CidrLayers) -> Result<(), DeniedLayer> /* 每个已配置层都必须包含 ip；未配置层不限制；空列表 = 已配置且拒绝全部 */, route_allowed(route: &str, acl: Option<&[String]>) -> bool /* 精确或 `/*` 前缀 */, admin_route_permitted(route: &str, admin_only_routes: &[String], key_has_admin_scope: bool) -> bool /* 返回"允许"，E-T6-1 ① */}`
  - `identity::password::{PasswordPolicy { min_len: u8 = 12, hibp: bool = false }, validate_policy(p) -> Result<(), PolicyError> /* min_len 8..=128 */, check_password(p: &PasswordPolicy, candidate: &str) -> Result<(), PasswordRejection { TooShort { min }, TooLong /* > 128 字符 */ }>}`
  - `identity::throttle::{ThrottleParams { max_failures: u32 = 10, window_s: u32 = 60, ban_s: u32 = 300 }, validate_throttle(p) -> Result<(), PolicyError>, throttle_source(ip: IpAddr) -> String /* IPv4 原样，IPv6 取 /64 网络地址 */, slow_delay(failures_for_username: u32) -> Duration /* 0 次 → 0；n ≥ 1 → min(5 s, 250 ms × 2^(n-1)) */, SLOW_ALERT_AT: u32 = 20}`
  - `identity::session::{SessionPolicy { idle_s: u32 = 28800, absolute_s: u32 = 86400 }, validate_session_policy(p) /* 300 ≤ idle ≤ absolute ≤ 30 天 */, session_alive(created_at, last_seen_at, now, p) -> bool, ttl_for(created_at, last_seen_at, now, p) -> Duration, return_to(raw: Option<&str>) -> String /* Review Focus 1 */}`
  - `identity::jwt::{ALLOWED_ALGS: &[&str] = &["RS256","RS384","RS512","PS256","PS384","PS512","ES256","ES384","EdDSA"], header_acceptable(alg: &str, kid: Option<&str>) -> Result<(), JwtRejection>, claims_acceptable(iat: Option<i64>, exp: Option<i64>, nbf: Option<_>, now, max_lifetime_s, skew_s = 60) -> Result<(), JwtRejection>, JwtRejection { AlgNotAllowed, MissingKid, Expired, NotYetValid, LifetimeTooLong, MissingClaim, NonPositiveLifetime /* exp <= iat，E-T6-1 ② */, IssuerMismatch, AudienceMismatch, TenantMismatch, UnknownKid, BadSignature, JwksUnavailable }}`
  - `identity::webhook::{signature_header(secret: &[u8], t: i64, body: &[u8]) -> String /* "t=<t>, v1=<hex hmac-sha256(secret, t + "." + body)>" */, verify_signature(secret, header: &str, body, now: i64, tolerance_s: i64 = 300) -> Result<(), WebhookSigError>, AuthWebhookRequest { method, path, client_ip, headers: BTreeMap<String, String>, credential_sha256: String }, AuthWebhookResponse { decision: Allow|Deny, principal: Option<WebhookPrincipal { Key(ApiKeyId) | UserTeam(UserId, TeamId) | ServiceAccount(ServiceAccountId) }>, ttl_seconds: u32 }, parse_auth_webhook_response(bytes) -> Result<AuthWebhookResponse, WebhookError> /* 出现 role/roles/scopes/limits/models 等任何额外字段 → 拒绝 */, SsoWebhookResponse { display_name: Option<String>, groups: Vec<String> }, parse_sso_webhook_response(bytes)}`
- [x] **Step 1: 写失败测试**：
  - `identity::cidr_layers_intersect`：平台 {10/8}、key {10.1/16}：10.1.2.3 允许、10.2.0.1 拒（`DeniedLayer::Key`）；组织层为空列表 → 全拒；未配置层不限制。
  - `identity::password_policy_bounds`：min_len 7 → 拒、8 与 128 → 接受、129 → 拒；12 位默认下 11 字符 → `TooShort { min: 12 }`；129 字符 → `TooLong`。
  - `identity::throttle_aggregates_ipv6_per_64_and_delays`：`2001:db8:1:2:aaaa::1` 与 `2001:db8:1:2:bbbb::9` 同源；`slow_delay(1) = 250ms`、`(5) = 4s`、`(6) = 5s`。
  - `identity::session_idle_and_absolute`：created 0、last_seen 8 h − 1 s → alive；空闲 8 h → 不 alive；绝对 24 h 即使持续活动 → 不 alive；`ttl_for` 取二者剩余较小者。
  - `identity::return_to_accepts_only_same_origin_relative_paths`（Review Focus 1）：`/ui/keys?x=1` 原样；`//evil.example`、`/\evil.example`、`https://evil.example`、`/%2F%2Fevil.example`、`javascript:alert(1)`、`/a\r\nLocation: x`、`None` → `/`。
  - `identity::jwt_rules`：`none`、`HS256` → `AlgNotAllowed`；无 kid → `MissingKid`；`exp - iat = 24h + 1s` → `LifetimeTooLong`；偏差 60 s 边界两侧。
  - `identity::webhook_signatures_and_privilege_fields`：签名往返；偏 301 s → 拒；响应体含 `"role":"platform_admin"` → `WebhookError::ForbiddenField("role")`；`ttl_seconds` 解析。
- [x] **Step 2: 红（R-10）**：`lockf -k /Users/aidenpan/RustroverProjects/litellm/.worktrees/.cargo-compile.lock cargo check --profile release-fast -p litellm-test-suite --tests` → 编译失败（新用例引用的符号尚不存在）；不跑测试。
- [x] **Step 3: 实现**。
- [x] **Step 4: 绿（本任务唯一一次测试运行，R-10）** → passed。
- [x] **Step 5: Commit**：`feat(domain): client ip, allowlists, password, throttle, session and token rules`。

---

### Task 7: `schema.sql` 授权表（§8.17.6–§8.17.9、§9）——`chore(db)`，立即合入 track A

**Files:**
- Modify: `scripts/schema.sql`（末尾追加 `-- 授权（§8.17；P6）` 块；`event_outbox.kind` 原地加 `'license','identity'`，D33）
- Test: `tests/test_suite/suite/infra_postgres/schema.rs`（已有用例重跑，新增 `schema::p6_license_singletons_exist`）

**Interfaces:**
- Produces（DDL 契约，全文）：

```sql
-- 授权（§8.17；P6）
CREATE TABLE deployment_identity (id smallint PRIMARY KEY CHECK (id = 1), install_id uuid NOT NULL, created_at timestamptz NOT NULL DEFAULT now());
INSERT INTO deployment_identity (id, install_id) VALUES (1, gen_random_uuid());
CREATE TABLE licenses (
  id uuid PRIMARY KEY, envelope bytea NOT NULL, envelope_sha256 bytea NOT NULL UNIQUE CHECK (octet_length(envelope_sha256) = 32),
  key_id text NOT NULL, licensee_name text NOT NULL, issued_at timestamptz NOT NULL, not_before timestamptz NOT NULL,
  expires_at timestamptz NOT NULL, features text[] NOT NULL, imported_at timestamptz NOT NULL DEFAULT clock_timestamp(),
  imported_by text NOT NULL, removed_at timestamptz, removed_by text
);  -- 展示列只用于查询；每个实例自行从 envelope 验签（§8.17.6）
CREATE TABLE license_revocations (
  id smallint PRIMARY KEY CHECK (id = 1), envelope bytea NOT NULL, srl_id text NOT NULL,
  sequence bigint NOT NULL CHECK (sequence >= 0), issued_at timestamptz NOT NULL, imported_at timestamptz NOT NULL DEFAULT clock_timestamp()
);
CREATE TABLE license_clock (id smallint PRIMARY KEY CHECK (id = 1), high_water_at timestamptz NOT NULL, rollback_detected_at timestamptz);
INSERT INTO license_clock (id, high_water_at) VALUES (1, now());
CREATE TABLE license_state (
  id smallint PRIMARY KEY CHECK (id = 1),
  state text NOT NULL CHECK (state IN ('community','pending','valid','expiring','grace','over_limit_grace','lapsed')),
  effective_license_id uuid, t_eval timestamptz, over_limit_since timestamptz, updated_at timestamptz NOT NULL DEFAULT now()
);
INSERT INTO license_state (id, state) VALUES (1, 'community');
CREATE TABLE license_usage (name text PRIMARY KEY CHECK (name ~ '^(users|orgs|teams|idp_users|auto_router:[a-z0-9_]+)$'), value bigint NOT NULL DEFAULT 0 CHECK (value >= 0));
INSERT INTO license_usage (name) VALUES ('users'), ('orgs'), ('teams'), ('idp_users');
```

- [x] **Step 1: 写失败测试** `schema::p6_license_singletons_exist`：新库中 `deployment_identity`、`license_clock`、`license_state` 各 1 行，`license_usage` 4 行且值为 0；`event_outbox` 接受 `kind = 'license'` 与 `'identity'`。
- [x] **Step 2: 运行确认失败**：`… cargo test --profile release-fast --test test_suite infra_postgres::schema` → FAIL。
- [x] **Step 3: 改 `schema.sql`**；`… cargo run --profile release-fast -p xtask -- db-reset dev && … db-reset tpl`。
- [x] **Step 4: 运行确认通过**（`infra_postgres::schema` 全部 passed，含 `schema_meta` hash 用例）。
- [x] **Step 5: Commit**：`chore(db): license tables and outbox kinds for p6`；按并行协议第 1 条通知控制方合入 track A。

---

### Task 8: `schema.sql` 身份表与既有表的新列（§8.21、§8.23.23、§9）——`chore(db)`，立即合入 track A

**Files:**
- Modify: `scripts/schema.sql`（末尾追加 `-- 身份（§8.21、§8.23.23；P6）` 块）
- Test: `tests/test_suite/suite/infra_postgres/schema.rs`（新增 `schema::p6_identity_constraints`）

**Interfaces:**
- Produces（DDL 契约，全文）：

另有一处原地编辑（R-2，在 `credentials` 表定义处，不在 P6 块内）：`credential_kind` 的 CHECK 列表末尾追加 `'identity_secret','saml_sp_keypair'`。

```sql
-- 身份（§8.21、§8.23.23；P6）
ALTER TABLE users DROP COLUMN idp_subject,                                  -- D39
  ADD COLUMN password_hash text, ADD COLUMN password_changed_at timestamptz, ADD COLUMN managed_by_provider_id uuid;
ALTER TABLE organizations ADD COLUMN allowed_cidrs cidr[], ADD COLUMN auth_policy jsonb NOT NULL DEFAULT '{}';   -- NULL = 未配置该层
ALTER TABLE teams ADD COLUMN managed_by_provider_id uuid, ADD COLUMN scim_detached_at timestamptz;
ALTER TABLE memberships ADD COLUMN granted_by_provider_id uuid;
ALTER TABLE api_keys ADD COLUMN allowed_cidrs cidr[], ADD COLUMN allowed_routes text[];                            -- D44
CREATE TABLE identity_providers (
  id uuid PRIMARY KEY, owner_org uuid REFERENCES organizations (id), name text NOT NULL,
  kind text NOT NULL CHECK (kind IN ('oidc','saml','scim','jwt','oauth2_introspection','oauth2_proxy','custom_auth_webhook','custom_sso_webhook')),
  enabled boolean NOT NULL DEFAULT true, mode text NOT NULL DEFAULT 'active' CHECK (mode IN ('active','shadow')),
  config jsonb NOT NULL, credential_id uuid REFERENCES credentials (id), aux_credential_id uuid REFERENCES credentials (id),   -- D34
  max_role text NOT NULL CHECK (max_role IN ('platform_admin','platform_viewer','org_admin','team_admin','project_admin','member','viewer')),
  role_sync text NOT NULL DEFAULT 'sync' CHECK (role_sync IN ('sync','jit_only')), jit_enabled boolean NOT NULL DEFAULT false,
  jwt_issuer text, jwt_audience text, created_by_user_id uuid REFERENCES users (id), created_by_role text,
  created_at timestamptz NOT NULL DEFAULT now(), updated_at timestamptz NOT NULL DEFAULT now(),
  version bigint NOT NULL DEFAULT 1 CHECK (version >= 1), deleted_at timestamptz,
  CHECK (owner_org IS NULL OR kind IN ('oidc','saml','scim','jwt')),
  CHECK (owner_org IS NULL OR max_role IN ('org_admin','team_admin','project_admin','member','viewer')),
  CHECK ((kind = 'jwt') = (jwt_issuer IS NOT NULL AND jwt_audience IS NOT NULL))
);
CREATE UNIQUE INDEX identity_providers_owner_name ON identity_providers (owner_org, name) NULLS NOT DISTINCT WHERE deleted_at IS NULL;
CREATE UNIQUE INDEX identity_providers_jwt_iss_aud ON identity_providers (jwt_issuer, jwt_audience) WHERE kind = 'jwt' AND enabled AND deleted_at IS NULL;
ALTER TABLE users ADD FOREIGN KEY (managed_by_provider_id) REFERENCES identity_providers (id);
ALTER TABLE teams ADD FOREIGN KEY (managed_by_provider_id) REFERENCES identity_providers (id);
ALTER TABLE memberships ADD FOREIGN KEY (granted_by_provider_id) REFERENCES identity_providers (id);
CREATE TABLE idp_role_mappings (
  id uuid PRIMARY KEY, provider_id uuid NOT NULL REFERENCES identity_providers (id),
  match_kind text NOT NULL CHECK (match_kind IN ('group','claim_value','scim_group')), match_claim text, match_value text NOT NULL,
  target_platform_role text CHECK (target_platform_role IN ('platform_admin','platform_viewer')),
  target_org_id uuid REFERENCES organizations (id), target_team_id uuid REFERENCES teams (id),
  target_role text CHECK (target_role IN ('org_admin','team_admin','member','viewer')),
  confirm_platform_role boolean NOT NULL DEFAULT false, created_by_user_id uuid REFERENCES users (id), created_at timestamptz NOT NULL DEFAULT now(),
  CHECK (num_nonnulls(target_platform_role, target_org_id, target_team_id) = 1),
  CHECK ((target_platform_role IS NULL) = (target_role IS NOT NULL)),
  CHECK ((match_kind = 'claim_value') = (match_claim IS NOT NULL)),
  CHECK (target_platform_role IS NULL OR confirm_platform_role)
);
CREATE INDEX idp_role_mappings_provider ON idp_role_mappings (provider_id);
CREATE TABLE user_identities (
  id uuid PRIMARY KEY, user_id uuid NOT NULL REFERENCES users (id), provider_id uuid NOT NULL REFERENCES identity_providers (id),
  subject text NOT NULL, channel text NOT NULL CHECK (channel IN ('platform_oidc','org_idp','saml','scim','jwt','custom_sso','agent_enrollment')),
  linked_at timestamptz NOT NULL DEFAULT now(), linked_by text NOT NULL, last_login_at timestamptz,
  UNIQUE (provider_id, subject)
);
CREATE INDEX user_identities_user ON user_identities (user_id);
CREATE TABLE org_email_domains (
  id uuid PRIMARY KEY, domain text NOT NULL CHECK (domain = lower(domain) AND domain ~ '^[a-z0-9.-]+\.[a-z]{2,}$'),
  org_id uuid NOT NULL REFERENCES organizations (id), status text NOT NULL CHECK (status IN ('pending','verified','revoked')),
  challenge_token text NOT NULL, requested_by_user_id uuid REFERENCES users (id), verified_at timestamptz, verified_by text,
  last_checked_at timestamptz, created_at timestamptz NOT NULL DEFAULT now()
);
CREATE UNIQUE INDEX org_email_domains_live ON org_email_domains (domain) WHERE status <> 'revoked';   -- 全局只能被一个组织认领
CREATE TABLE scim_tokens (
  id uuid PRIMARY KEY, provider_id uuid NOT NULL REFERENCES identity_providers (id),
  token_hash bytea NOT NULL UNIQUE CHECK (octet_length(token_hash) = 32), token_prefix text NOT NULL CHECK (token_prefix ~ '^[0-9A-Za-z]{8}$'),
  expires_at timestamptz NOT NULL, allowed_cidrs cidr[], revoked_at timestamptz, last_used_at timestamptz,
  created_by text NOT NULL, created_at timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE scim_external_ids (
  provider_id uuid NOT NULL REFERENCES identity_providers (id), resource_type text NOT NULL CHECK (resource_type IN ('User','Group')),
  external_id text NOT NULL, resource_id uuid NOT NULL, PRIMARY KEY (provider_id, resource_type, external_id)
);
CREATE TABLE scim_groups (                                                  -- D43
  id uuid PRIMARY KEY, provider_id uuid NOT NULL REFERENCES identity_providers (id), display_name text NOT NULL,
  team_id uuid REFERENCES teams (id), created_at timestamptz NOT NULL DEFAULT now(), updated_at timestamptz NOT NULL DEFAULT now(),
  version bigint NOT NULL DEFAULT 1 CHECK (version >= 1), deleted_at timestamptz
);
CREATE TABLE scim_group_members (group_id uuid NOT NULL REFERENCES scim_groups (id), user_id uuid NOT NULL REFERENCES users (id), PRIMARY KEY (group_id, user_id));
CREATE TABLE scim_group_links (
  provider_id uuid NOT NULL REFERENCES identity_providers (id), external_group text NOT NULL, team_id uuid NOT NULL REFERENCES teams (id),
  created_by text NOT NULL, created_at timestamptz NOT NULL DEFAULT now(), PRIMARY KEY (provider_id, external_group)
);
CREATE TABLE scim_change_guard (                                            -- D42
  provider_id uuid PRIMARY KEY REFERENCES identity_providers (id), buckets jsonb NOT NULL DEFAULT '{}',
  threshold_min integer NOT NULL DEFAULT 50 CHECK (threshold_min >= 1), threshold_pct numeric NOT NULL DEFAULT 0.10 CHECK (threshold_pct > 0 AND threshold_pct <= 1),
  window_s integer NOT NULL DEFAULT 900 CHECK (window_s BETWEEN 60 AND 86400), tripped_at timestamptz, approved_until timestamptz
);
CREATE TABLE jwt_key_mappings (
  id uuid PRIMARY KEY, provider_id uuid NOT NULL REFERENCES identity_providers (id), claim_name text NOT NULL, claim_value text NOT NULL,
  key_id uuid NOT NULL REFERENCES api_keys (id), created_by text NOT NULL, created_at timestamptz NOT NULL DEFAULT now(),
  version bigint NOT NULL DEFAULT 1 CHECK (version >= 1), UNIQUE (provider_id, claim_name, claim_value)
);
CREATE TABLE platform_settings (id smallint PRIMARY KEY CHECK (id = 1), auth jsonb NOT NULL DEFAULT '{}', version bigint NOT NULL DEFAULT 1 CHECK (version >= 1), updated_at timestamptz NOT NULL DEFAULT now());
INSERT INTO platform_settings (id) VALUES (1);
CREATE TABLE invitations (
  id uuid PRIMARY KEY, org_id uuid NOT NULL REFERENCES organizations (id), team_id uuid REFERENCES teams (id), user_id uuid NOT NULL REFERENCES users (id),
  role text NOT NULL CHECK (role IN ('org_admin','team_admin','member','viewer')), token_sha256 bytea NOT NULL UNIQUE CHECK (octet_length(token_sha256) = 32),
  expires_at timestamptz NOT NULL, accepted_at timestamptz, revoked_at timestamptz, created_by text NOT NULL, created_at timestamptz NOT NULL DEFAULT now(),
  FOREIGN KEY (team_id, org_id) REFERENCES teams (id, org_id), CHECK ((role = 'org_admin') = (team_id IS NULL))
);
```

`invitations.token_sha256` 存邀请链接 token 的 hash（邀请链接是长期链接，onboarding token 是 15 min 的 AEAD 令牌，D21）。`platform_settings.auth` 的结构由 Task 16 的 domain `AuthSettings` 校验（`ip_allowlist`、`login_ip_allowlist`、`password_policy`、`login_throttle`、`session`、`admin_only_routes`）。

- [x] **Step 1: 写失败测试** `schema::p6_identity_constraints`：`credentials` 接受 `credential_kind = 'saml_sp_keypair'` 与 `'identity_secret'`（R-2）；组织级 `custom_auth_webhook` 插入失败（CHECK）；组织级 `max_role = 'platform_admin'` 失败；两个启用的 jwt provider 同 `(issuer, audience)` 失败；同域名两个非 revoked 认领失败、revoked 后可再认领；mapping 目标两列同时非空失败；`users.idp_subject` 列不存在；`platform_settings` 1 行。
- [x] **Step 2: 运行确认失败** → FAIL。
- [x] **Step 3: 改 `schema.sql`**；`db-reset dev`、`db-reset tpl`。
- [x] **Step 4: 运行确认通过**。
- [x] **Step 5: Commit**：`chore(db): identity, scim, invitation tables and new key, org, user columns`；通知控制方合入 track A。

---

### Task 9′: 接口先行：无 key Principal、`Caller::External`、`RequestContext`、认证 trait、凭证与客户端 IP 提取（D2、D3、D4，预检 R-3、R-5、R-7、R-8、R-9）——开工门 P3 Task 7 已在 A；完成后立即合入 A，须早于 P3 Task 16 开工

本任务把 P3 Part A 依赖的全部 P6 接口一次交付，使 P3 的 Task 16、21、24、25、26 在最终接口上一次写成（X2–X5）。它只依赖 Task 2（`FeatureId`），因此排在 Task 1 之前执行。

**Files:**
- Modify: `crates/domain/src/ids.rs`（`IdentityProviderId`，自 Task 5 前移）、`crates/domain/src/net.rs`（`client_ip`，自 Task 6 前移，D4）、`crates/domain/src/authz.rs`（`AuthMethod`、`Caller::External`，R-7）、`crates/domain/src/admission/scopes.rs`（`PrincipalFacts.key: Option<EntityFacts>`）、`crates/domain/Cargo.toml`（`ipnet`）
- Modify: `crates/app/src/auth/mod.rs`（`Principal.key: Option<ApiKeyId>`、`Principal.via`、`RequestContext`、`AuthError` 三个新变体，R-3）、`crates/app/src/admission/*`（读 `principal.key` 的位置改为 `Option`）、`crates/app/src/lib.rs`
- Create: `crates/app/src/identity/{mod.rs, api_auth.rs}`、`crates/api-http/src/{auth.rs, client_ip.rs}`；Modify: `crates/api-http/src/lib.rs`
- Modify: `crates/server/src/config.rs`（`[server.trusted_proxies]`，D4）
- Test: `tests/test_suite/suite/app/identity/{mod.rs, api_auth.rs}`、`tests/test_suite/suite/domain/{admission.rs, identity.rs}`、`tests/test_suite/suite/http_identity/{mod.rs, extract.rs}`、`tests/test_suite/suite/xtask/single_api_authenticator.rs`、`tests/test_suite/suite/server/config.rs`；Modify: `suite/app/mod.rs`、`suite/main.rs`、`suite/app/auth.rs`、`suite/app/admission/*.rs`（随签名迁移，断言不变）

**Interfaces:**
- Consumes: Task 2（`FeatureId`）；P2 `Authenticator::{authenticate, authenticate_admin}`、`Credentials`、`Actor`、`KeyAdmission`、`Subject`；P1 `BootstrapConfig`。
- Produces:
  - `domain::ids::IdentityProviderId`（`define_ulid_id!`）；`domain::net::client_ip(peer: IpAddr, xff: &[&str], trusted: &[IpNet], max_hops: u8) -> IpAddr`（D4 算法）
  - `domain::authz::AuthMethod { VirtualKey, Jwt { provider: IdentityProviderId }, Introspection { provider }, Webhook { provider }, TrustedHeader { provider } }`；`Caller::External { user: Option<UserId>, method: AuthMethod, scopes: BTreeSet<KeyScope> }`（`authorize` 中与 `Caller::Key` 走同一 `key_gate`：所需 scope 不在 `scopes` 中 → `MissingKeyScope`，否则按 `Subject.grants`；完整矩阵由 Task 4 覆盖）
  - **无 key Principal 的字段语义（R-7）**：`Principal { key: Option<ApiKeyId>, via: AuthMethod, … }`；`key: None` 时 `key_admission = KeyAdmission::default()`（tag、EndUser 来源与 priority class 取 team 设置）、`scopes = {Inference}`（Task 23 的 scope 映射扩展）、`subject.caller = Caller::External { .. }`、`facts.key = None`（作用域展开从 `project?, team` 起，无 key 级限流与预算作用域）、`membership` 按 user 的覆盖关系取（ServiceAccount 为 None）；不进 P2 的 Principal 缓存（各认证方法自有缓存）。P3 Task 6 的 `affinity_key` 收 `Option<ApiKeyId>`（keyless → 不做 key 亲和）
  - `app::auth::AuthError` 新增 `LicenseRequired { feature: FeatureId }`（403 `license_required`）、`Unavailable`（503，外部认证依赖故障，fail closed）、`CsrfFailed`（403 `csrf_failed`），P6 内不再增加 `AuthError` 变体；状态码与 code 只由 P3 Task 24 的 §6.5 映射函数给出（R-3）
  - `app::auth::RequestContext { pub peer: IpAddr, pub client_ip: IpAddr, pub route: String /* 匹配到的路由模板 */, pub trusted_peer: bool, pub identity_headers: BTreeMap<String, String> /* 仅 trusted_peer 时填入，否则为空（剥离） */ }`
  - `app::identity::api_auth::trait ApiAuthentication: Send + Sync { fn authenticate_inference(&self, creds: Option<&Credentials>, ctx: &RequestContext) -> impl Future<Output = Result<Arc<Principal>, AuthError>> + Send; fn authenticate_admin(&self, creds: Option<&Credentials>, ctx: &RequestContext) -> impl Future<Output = Result<Actor, AuthError>> + Send; }`（RPITIT；P3 `PipelineServices` 对它泛型，不命名 `ApiAuthenticator<…>`，R-8）；`ApiAuthenticator<…>` 是唯一实现（本任务只含 virtual key 路径，Task 23–25 依次加入 JWT、introspection、webhook、可信头与网络控制，只改其内部泛型参数）；P2 `Authenticator` 作为其内部构件，`source_ip = ctx.client_ip`
  - `api_http::auth::credentials(headers: &HeaderMap) -> Result<Option<Credentials>, AuthError>`（`Authorization: Bearer`、`x-api-key`、`x-litellm-api-key`；同时出现且值不一致 → `Unauthenticated`；单一副本，P3 Task 25 与 P6 Task 28、29 调用，R-5）；`api_http::client_ip::{TrustedProxies { cidrs: Vec<IpNet>, xff_hops: u8 }, request_context(parts: &http::request::Parts, peer: SocketAddr, tp: &TrustedProxies, route: &str, identity_header_names: &[String]) -> RequestContext}`
  - 引导配置 `[server.trusted_proxies] cidrs = []`、`xff_hops = 1`（1–8，越界退出码 2，只报键路径），`ServerSection::trusted_proxies() -> TrustedProxies`
- [x] **Step 1: 写失败测试**：
  - `domain::identity::client_ip_ignores_client_supplied_left_entries`（Review Focus 3）：peer 10.0.0.2（可信 10.0.0.0/8），XFF `"1.2.3.4, 203.0.113.9"` → 203.0.113.9；两个头 `["1.2.3.4", "203.0.113.9, 10.0.0.3"]` → 203.0.113.9；`"[2001:db8::1]:443"` 解析为 2001:db8::1；`"garbage, 10.0.0.3"` → 10.0.0.3；`max_hops = 1` 且 XFF `"203.0.113.9, 10.0.0.3"` → 10.0.0.3；peer 不可信时忽略 XFF。
  - `domain::admission::keyless_facts_expand_scopes_from_team`：`PrincipalFacts { key: None, … }` 展开 → `project?, team, membership?, org, end_user?, tag*`，不含 key 作用域。
  - `app::identity::api_auth::virtual_key_principal_reports_its_method`：有效 key → `key == Some(id)`、`via == VirtualKey`、`subject.caller` 为 `Caller::Key`。
  - `app::identity::api_auth::client_ip_from_context_feeds_failure_throttle`：`ctx.client_ip = 203.0.113.9`（peer 为可信代理）连续失败到阈值 → 429；同一 peer、不同 client_ip 不受影响。
  - `app::identity::api_auth::no_credentials_is_unauthenticated`：`creds = None` → 401。
  - `http_identity::extract::conflicting_key_headers_are_rejected`：`Authorization: Bearer sk-a…` 与 `x-litellm-api-key: sk-b…` 并存 → `Unauthenticated`；值相同 → `Some(Bearer)`；无头 → `None`。
  - `http_identity::extract::untrusted_peer_gets_no_identity_headers`：非可信 peer 带 `X-Forwarded-User` → `identity_headers` 为空、`client_ip = peer`。
  - `server::config::trusted_proxies_bounds`：`xff_hops = 0` 与 `9` → 退出码 2，错误只含 `server.trusted_proxies.xff_hops`。
  - `xtask::single_api_authenticator::only_api_auth_calls_the_virtual_key_authenticator`（R-9）：以 Rust 读取 `crates/api-http/src/**/*.rs` 与 `crates/app/src/**/*.rs`（`crates/app/src/inference` 由 P3 建立后自动纳入），断言除 `crates/app/src/identity/api_auth.rs` 与 `crates/app/src/auth/` 外没有文件引用 P2 `Authenticator` 类型或调用其 `authenticate`/`authenticate_admin`；不使用外部 grep。
- [x] **Step 2: 红（R-10）**：`lockf -k /Users/aidenpan/RustroverProjects/litellm/.worktrees/.cargo-compile.lock cargo check --profile release-fast -p litellm-test-suite --tests` → 编译失败（新用例引用的符号尚不存在）；不跑测试。
- [x] **Step 3: 实现**，并迁移 track C 上全部 `principal.key` 与 `Authenticator::authenticate` 的使用点（准入的 key 作用域、`Attribution.key`、Principal 缓存键不变）。
- [x] **Step 4: 绿（本任务唯一一次测试运行，R-10）**：`… --test test_suite app::identity::api_auth app::auth app::admission domain::admission domain::identity http_identity::extract server::config xtask::single_api_authenticator` → passed（P2 既有用例全部仍通过）。
- [x] **Step 5: Commit**：`refactor(auth): keyless principals, external caller, request context and single api authentication`；按协议第 3 条立即合入 track A（控制方在 A 上迁移届时已存在的 P3 调用点，含 P3 Task 6 的 `affinity_key`，并做一次 `cargo check` + 过滤测试）。

---

### Task 10: `infra-license` 与 `ports::license::LicenseVerifier`（§8.17.3、§8.17.8、§8.17.11）

**Files:**
- Create: `crates/infra-license/{Cargo.toml, src/{lib.rs, envelope.rs, keys.rs, verifier.rs}}`、`crates/ports/src/license.rs`；Modify: 根 `Cargo.toml`（member、`ed25519-dalek` workspace 依赖）、`crates/ports/src/lib.rs`
- Test: `tests/test_suite/suite/infra_license.rs`；Modify: `suite/main.rs`、`tests/test_suite/Cargo.toml`（`litellm-infra-license`）、`tests/test_suite/src/license_keys.rs`（`trusted`、`sign_envelope`）

**Interfaces:**
- Consumes: Task 3 `document::*`；Task 1 `TestKeys`。
- Produces:
  - `ports::license::{VerifiedLicense { key_id: String, envelope_sha256: [u8; 32], parsed: ParsedLicense }, VerifiedSrl { key_id, parsed: ParsedSrl }, LicenseRejection { Envelope(DocError), UnknownKey, RevokedKey, WrongPurpose, BadSignature, OutsideSigningWindow, Payload(DocError) }, trait LicenseVerifier: Send + Sync { fn verify_license(&self, envelope: &[u8]) -> Result<VerifiedLicense, LicenseRejection>; fn verify_srl(&self, envelope: &[u8]) -> Result<VerifiedSrl, LicenseRejection>; }}`（同步方法：纯 CPU；`KeyPurpose` 来自 `litellm_domain::license::document`，R-1）
  - `infra_license::{TrustedKey { key_id: &'static str | String, purpose: KeyPurpose, public_key: [u8; 32], window_from: Timestamp, window_until: Option<Timestamp> }, TrustedKeys::{embedded() -> TrustedKeys, new(keys: Vec<TrustedKey>, revoked: Vec<String>) -> Result<TrustedKeys, KeySetError>, fingerprints(&self) -> BTreeSet<String> /* hex(sha256(pubkey)) */}, Ed25519Verifier::new(keys: TrustedKeys) -> Ed25519Verifier /* impl LicenseVerifier */}`；`keys.rs` 常量表 `EMBEDDED: &[TrustedKey]` 与 `REVOKED_KEY_IDS: &[&str]`，P6 为空表（D8）
  - 验签顺序按 D32；`VerifyingKey::from_bytes` 拒绝小阶点（`is_weak()` 为真即 `UnknownKey` 记 ERROR），`verify_strict`
- [x] **Step 1: 写失败测试**（`infra_license::*`，签名由 `TestSigner` 产生）：
  - `infra_license::valid_license_verifies_and_parses`。
  - `infra_license::any_tampered_byte_is_rejected`：翻转 payload 任一字节 → `BadSignature`；翻转 signature 任一字节 → `BadSignature`。
  - `infra_license::unknown_or_revoked_key_rejected`：`key_id = "nope"` → `UnknownKey`；`lic-test-revoked` 列入 revoked → `RevokedKey`。
  - `infra_license::signing_window_enforced_after_signature`：`issued_at` 早于窗口 1 s → `OutsideSigningWindow`。
  - `infra_license::non_canonical_signature_rejected`：把签名的 S 加上群阶 ℓ（非规范，`verify` 可能接受）→ `verify_strict` 拒绝 → `BadSignature`。
  - `infra_license::cross_purpose_signatures_rejected`：以 license key 签 SRL 信封 → `WrongPurpose`；以 srl key 签名、但 `format` 写 license → `WrongPurpose`；把 license 签名挪到 SRL 信封（相同 payload）→ `BadSignature`（domain separation）。
  - `infra_license::unknown_critical_extension_rejects_whole_license`。
  - `infra_license::embedded_set_is_empty_in_p6`：`TrustedKeys::embedded().fingerprints()` 为空（D8；P12 前由 Task 11 的 xtask 校验与清单一致）。
- [x] **Step 2: 红（R-10）**：`lockf -k /Users/aidenpan/RustroverProjects/litellm/.worktrees/.cargo-compile.lock cargo check --profile release-fast -p litellm-test-suite --tests` → 编译失败（新用例引用的符号尚不存在）；不跑测试。
- [x] **Step 3: 实现**；`… cargo run --quiet --profile release-fast -p xtask -- deps` → 0 违规。
- [x] **Step 4: 绿（本任务唯一一次测试运行，R-10）**。
- [x] **Step 5: Commit**：`feat(license): ed25519 envelope verifier with embedded trusted keys`。

---

### Task 11: `license-signer` 与 `xtask license`（§8.17.11，D8、D9）

**Files:**
- Create: `crates/license-signer/{Cargo.toml, src/{lib.rs, sign.rs, pkcs11.rs}}`、`xtask/src/license_keys.rs`、`config/license/production-keys.toml`（空清单，带格式注释）；Modify: 根 `Cargo.toml`（member、`cryptoki`）、`xtask/Cargo.toml`（依赖 `litellm-license-signer`）、`xtask/src/main.rs`（子命令 `license sign|srl-sign|verify`、`license-keys --check`）
- Test: `tests/test_suite/suite/xtask/license.rs`；Modify: `tests/test_suite/src/license_keys.rs`（`impl Ed25519Signer for TestSigner`）、`tests/test_suite/Cargo.toml`（`litellm-license-signer`）

**Interfaces:**
- Consumes: Task 3（`signing_input`、格式常量、`KeyPurpose`）、Task 10（`TrustedKeys`、`Ed25519Verifier`）。
- Produces:
  - `license_signer::{trait Ed25519Signer { fn key_id(&self) -> &str; fn purpose(&self) -> litellm_domain::license::document::KeyPurpose /* R-1：不经 ports */; fn sign(&self, message: &[u8]) -> Result<[u8; 64], SignError>; }, sign_license(payload_json: &[u8], signer: &dyn Ed25519Signer) -> Result<Vec<u8> /*信封 JSON*/, SignError>, sign_srl(payload_json, signer), Pkcs11Signer::open(module: &Path, token_label: &str, pin: SecretValue, key_label: &str, key_id: String, purpose: KeyPurpose) -> Result<Pkcs11Signer, SignError>}`；`sign_*` 在输出前用 `Ed25519Verifier`（以 signer 的公钥构造）自检一次，失败即 `SignError::SelfCheck`
  - `xtask license sign --payload <file> --module <so> --token <label> --key <label> --key-id <id> --out <file>`（PIN 从环境变量 `LITELLM_SIGNER_PIN` 读取，不接受命令行参数）、`srl-sign` 同形、`verify --envelope <file> --keys config/license/production-keys.toml`
  - `xtask license-keys --check`：比对 `TrustedKeys::embedded().fingerprints()` 与 `production-keys.toml` 的指纹集合；扫描 `crates/` 与 `xtask/` 下全部文件中是否出现 `tests/test_suite/fixtures/license/test_keys.toml` 内任一公钥 hex 或种子 hex（命中即失败）；校验 `cargo metadata` 中 `litellm-server` 的依赖闭包不含 `litellm-license-signer`
- [x] **Step 1: 写失败测试**：
  - `xtask::license::check_passes_on_clean_tree`：在本仓库运行 `license_keys::check(root)` → Ok。
  - `xtask::license::check_fails_when_test_key_leaks_into_crates`：在 `dist/test_suite/license_leak/` 复制最小目录结构（`crates/x/src/lib.rs` 写入测试公钥 hex）→ `Err(TestKeyInProductionTree)`。
  - `xtask::license::server_closure_excludes_signer`：对真实 `cargo metadata` 断言。
  - `xtask::license::pkcs11_sign_roundtrip`（live：`LITELLM_TEST_PKCS11_*`）：经 SoftHSM 签发 license 与 SRL，`Ed25519Verifier` 以该公钥验签通过；签名器拒绝以 SRL 用途签 license。
- [x] **Step 2: 红（R-10）**：`lockf -k /Users/aidenpan/RustroverProjects/litellm/.worktrees/.cargo-compile.lock cargo check --profile release-fast -p litellm-test-suite --tests` → 编译失败（新用例引用的符号尚不存在）；不跑测试。
- [x] **Step 3: 实现**。
- [x] **Step 4: 绿（本任务唯一一次测试运行，R-10）**（pkcs11 用例无变量时记入 `skipped.tsv`）。
- [x] **Step 5: Commit**：`feat(license): pkcs11 license signer and xtask key gates`。

---
### Task 12: `LicenseRepo`（infra-postgres）（§8.17.6–§8.17.9）

**Files:**
- Create: `crates/infra-postgres/src/license.rs`；Modify: `crates/infra-postgres/src/lib.rs`、`crates/ports/src/license.rs`
- Test: `tests/test_suite/suite/infra_postgres/license.rs`

**Interfaces:**
- Consumes: Task 7 DDL；P1 `revision::bump(tx, ConfigScope::Global)` 与 `pg_notify`、`fence(tx, lease)`；P2 `AuditEntry`、outbox 写入辅助。
- Produces（`ports::license`）：
  - `NewLicenseRow { id: LicenseId, envelope: Vec<u8>, envelope_sha256: [u8; 32], key_id: String, licensee_name: String, issued_at, not_before, expires_at: Timestamp, features: Vec<String> }`；`NewSrlRow { envelope: Vec<u8>, srl_id: String, sequence: u64, issued_at: Timestamp }`
  - `StoredLicense { id, envelope: Vec<u8>, removed: bool }`；`ClockReading { pg_now: Timestamp, high_water_at: Timestamp, rollback_detected_at: Option<Timestamp> }`；`LicenseInputs { install_id: Uuid, licenses: Vec<StoredLicense> /*未删除*/, srl: Option<Vec<u8>>, clock: ClockReading, over_limit_since: Option<Timestamp>, usage: BTreeMap<String, u64>, recorded_state: LicenseState }`
  - `StateRecord { from: LicenseState, to: LicenseState, effective: Option<LicenseId>, t_eval: Timestamp, daily_alert: Option<&'static str> /* license_expiring|license_grace|license_over_limit|license_lapsed */ }`
  - `LicenseRepoError { Duplicate, SrlRollback { stored: u64, offered: u64 }, NotFound, Fenced, Persistence(String) }`
  - `trait LicenseRepo: Send + Sync`：`load_inputs(&self) -> Result<LicenseInputs, _>`（一个只读事务：install_id、未删除 licenses、SRL、`transaction_timestamp()` 与时钟行、`license_state`、`license_usage`）；`import_license(&self, audit: &AuditEntry, row: &NewLicenseRow)`（同事务写 `audit_log` `license.imported` 与 `admin_audit` outbox，bump `Global` revision；sha256 已存在 → `Duplicate`）；`remove_license(&self, audit, id)`（软删除 `removed_at`，bump global，审计 `license.removed`）；`import_srl(&self, audit, row: &NewSrlRow)`（`FOR UPDATE` 单行；`offered ≤ stored` → `SrlRollback`；bump global；审计 `srl.imported`）；`record_rejection(&self, audit, reason: &str, envelope_sha256: [u8; 32])`（审计 `license.rejected`，不存原文）；`clock_reading(&self) -> Result<ClockReading, _>`（D7）；`tick_clock(&self, lease: &LeaderLease) -> Result<ClockReading, _>`（`fence` 后 `UPDATE license_clock SET high_water_at = GREATEST(high_water_at, transaction_timestamp())`；若 `pg_now < high_water_at - 10 min` 且 `rollback_detected_at` 为空或早于本次，写 `rollback_detected_at`、审计 `license.clock_rollback`、`license` outbox（`alert_type = license_clock_rollback`，`dedup_key = license_clock_rollback:<UTC 日期>`））；`startup_high_water(&self) -> Result<Timestamp, _>`（`max(high_water_at, max(audit_log.at), max(spend_events.event_at))` 并回写 `GREATEST`）；`record_state(&self, lease, rec: &StateRecord) -> Result<bool /*是否写入*/, _>`（`fence`；`license_state` 行 `FOR UPDATE`，状态相同且无每日告警 → false；否则更新行、审计 `license.state_changed`（from/to/t_eval）、按需写 `license` outbox，`dedup_key = <alert_type>:<UTC 日期>`）；`reconcile_usage(&self, lease) -> Result<Vec<UsageDrift { counter: String, stored: u64, actual: u64 }>, _>`（按 D41 口径重新计数并修正，偏差写 `license` outbox 告警）
- [x] **Step 1: 写失败测试**：
  - `infra_postgres::license::import_is_idempotent_by_hash_and_bumps_global_revision`：同一信封导入两次 → 第二次 `Duplicate`；`config_revision` 全局行 +1 恰一次；`audit_log` 1 行，`action = 'license.imported'`，`details` 不含信封字节。
  - `infra_postgres::license::srl_sequence_only_increases`：导入 seq 5 → Ok；seq 5 → `SrlRollback { stored: 5, offered: 5 }`；seq 4 → Rollback；seq 6 → Ok。
  - `infra_postgres::license::remove_is_soft_and_keeps_envelope`。
  - `infra_postgres::license::clock_tick_is_fenced_and_detects_rollback`：旧 epoch → `Fenced`；以测试夹具（`query!`）把 `high_water_at` 置为 `transaction_timestamp() + interval '1 day'` 后 tick → `rollback_detected_at` 非空、审计与 outbox 各 1 行，再 tick 同日不重复 outbox（dedup）。
  - `infra_postgres::license::startup_high_water_cross_checks_append_only_tables`：插入一条 `at` 晚于高水位 2 h 的 `audit_log` 行 → `startup_high_water` 返回该时间且回写。
  - `infra_postgres::license::record_state_writes_only_on_change`。
  - `infra_postgres::license::reconcile_fixes_drift`：手工把 `license_usage.users` 改为 99（夹具）→ 修正为真实计数，返回 1 条 drift。
- [x] **Step 2: 红（R-10）**：`lockf -k /Users/aidenpan/RustroverProjects/litellm/.worktrees/.cargo-compile.lock cargo check --profile release-fast -p litellm-test-suite --tests` → 编译失败（新用例引用的符号尚不存在）；不跑测试。
- [x] **Step 3: 实现**；`xtask sqlx-prepare`。
- [x] **Step 4: 绿（本任务唯一一次测试运行，R-10）**。
- [x] **Step 5: Commit**：`feat(postgres): license, revocation, clock, state and usage repository`。

---

### Task 13: `app::license`：导入用例、评估器、`LicenseHandle` 与 `Gate`（§8.17.4–§8.17.8、§8.17.15 用例层，D5、D45）

**Files:**
- Create: `crates/app/src/license/{mod.rs, evaluator.rs, service.rs, gate.rs}`；Modify: `crates/app/src/lib.rs`
- Test: `tests/test_suite/suite/app/license.rs`；Modify: `suite/app/mod.rs`

**Interfaces:**
- Consumes: Task 2、3、10、12；P1 `SnapshotHandle::subscribe_invalidations`；P2 `Actor`、`IdempotencyRepo`、`authz::authorize`。
- Produces:
  - `LicenseError { Forbidden, LicenseRequired { feature: FeatureId }, Rejected(LicenseRejection), Duplicate, SrlRollback { stored: u64, offered: u64 }, IdempotencyMismatch, NotFound, Persistence(String) }`
  - `LicenseHandle`（`Clone`；`load(&self) -> Arc<LicenseEvaluation>`；`subscribe(&self) -> watch::Receiver<u64 /*评估代次*/>`）
  - `LicenseEvaluator<R: LicenseRepo, V: LicenseVerifier>::new(repo, verifier, handle_writer)`；`evaluate_once(&self) -> Result<Arc<LicenseEvaluation>, LicenseError>`（`load_inputs` → 逐个 `verify_license`（验签失败的记为 `Invalid`，不改 DB，L-1）→ `verify_srl` → `select_effective` → `license_input` → `evaluate_state(t_eval)` → 发布；未知 FeatureId/limit 记 WARN 一次/评估代次）；`run(&self, snapshot: SnapshotHandle, shutdown: CancellationToken)`（每 60 s 一次，`InvalidationScope::All` 时立即一次；失败只告警、保留上一次评估，L-1）
  - `LicenseService<R, V, I: IdempotencyRepo>`：`import(&self, actor: &Actor, envelopes: &[Vec<u8>], idem_key: &str) -> Result<ImportReport { licenses: Vec<(LicenseId, ImportStatus)>, srl: Option<u64> }, LicenseError>`（platform_admin；验签在写库之前，失败写 `license.rejected` 审计并返回原因；输入可为单个信封或"信封 + SRL 信封"的 JSON 数组）、`remove(&self, actor, id)`、`import_srl(&self, actor, envelope)`、`view(&self, actor) -> LicenseView`（`GET /admin/v1/license` 的内容：state、生效授权、features、limits、usage、t_eval、宽限截止、回拨标记、blocked/skipped 计数）、`entitlements(&self, actor) -> BTreeMap<&'static str, bool>`、`list(&self, actor) -> Vec<LicenseSummary>`（不含原文）、`install_id(&self, actor) -> Uuid`（只 platform_admin）
  - `Gate`（`Clone`）：`check_write(&self, actor: &Actor, f: FeatureId, before: Option<&GatedConfig>, after: Option<&GatedConfig>, object: &GatedObject { kind: &'static str, id: String, org: Option<OrgId> }) -> Result<WriteClass, LicenseError>`（未授权的 `Create|Expand` 返回 `LicenseError::LicenseRequired { feature }`；拒绝时写审计 `license.gated_write_denied`；`Narrow|Disable|Delete` 在未授权状态下写审计 `license.gated_config_narrowed`）；`runtime(&self, f: FeatureId, scope_key: &str) -> RuntimeDecision { Allowed, Skip, Block }`（Unlicensed 时按 behavior；`Skip`/`Block` 时累加进程内计数 `blocked_total{feature}`/`skipped_total{feature}`，并对 `(feature, scope_key)` 每小时至多一次写 `license` outbox 告警 `license_feature_blocked`/`license_feature_skipped`（进程内 moka 1 h 去重 + `dedup_key = <alert>:<feature>:<scope_key>:<UTC 小时>`））
  - `trait GatedConfigSource: Send + Sync { fn gated_configs(&self, org: Option<OrgId>) -> impl Future<Output = Result<Vec<GatedConfigEntry { feature: FeatureId, owner_org: Option<OrgId>, object_kind: &'static str, object_id: String, summary: String }>, LicenseError>> + Send; }`（D45；本任务不实现来源，Task 16、25 实现）
- [x] **Step 1: 写失败测试**（真实 PG；授权由 `TestSigner` 签，时间以测试库 `transaction_timestamp()` 为基准，D7）：
  - `app::license::state_walks_valid_expiring_grace_lapsed`：对 `expires_at` 分别取 `pg_now + 31d`、`+30d - 10min`、`-10min`、`-(14d) - 10min` 的四份授权（余量 ≥ 5 min，R-13；1 s 边界在 Task 3 的 domain 用例）（各自新库），评估结果依次 `valid`、`expiring`、`grace`、`lapsed`；`grace_days = 14`。
  - `app::license::pending_until_not_before_and_srl`：`not_before = pg_now + 10min` → `pending`（R-13）；`min_srl_sequence = 3`、本地 SRL 2 → `pending`，导入 SRL 3 后 `valid`。
  - `app::license::srl_import_revokes_without_grace`：生效授权被 SRL 吊销 → 下一次评估 `community`（无宽限），且 `licenses` 行与原文未被修改（L-2）。
  - `app::license::invalid_signature_never_blocks_core`：导入后把 DB 中 envelope 篡改 1 字节（夹具）→ 评估 `community`、评估器不报错退出、`ready` 不受影响。
  - `app::license::newest_valid_license_wins_and_old_resurfaces`：A 后 B；删除 B → A 重新生效。
  - `app::license::import_requires_platform_admin_and_idempotency_key`：org_admin → `Forbidden`；同幂等键不同信封 → `IdempotencyMismatch`。
  - `app::license::gate_write_and_runtime_semantics`：未授权时 `check_write(ScopedIpAllowlist, None, Some(Cidrs{..}))` → `LicenseRequired`、审计 1 行；`Narrow`/`Delete` 放行并审计 `license.gated_config_narrowed`；`runtime(SkipWithAlert 特性)` 两次 → `Skip` 两次、outbox 告警 1 行（同小时去重）、`skipped_total` = 2。
  - `app::license::evaluator_reloads_on_global_revision`：导入授权提交后，另一个评估器实例（模拟第二实例）在 `InvalidationScope::All` 到达后 ≤ 1 次评估内看到新状态。
- [x] **Step 2: 红（R-10）**：`lockf -k /Users/aidenpan/RustroverProjects/litellm/.worktrees/.cargo-compile.lock cargo check --profile release-fast -p litellm-test-suite --tests` → 编译失败（新用例引用的符号尚不存在）；不跑测试。
- [x] **Step 3: 实现**。
- [x] **Step 4: 绿（本任务唯一一次测试运行，R-10）**。
- [x] **Step 5: Commit**：`feat(app): license import, evaluator, handle and feature gate`。

---

### Task 14: 授权任务、状态写库、告警与审计（§8.17.7、§8.17.9、§8.17.10、§8.17.12，D6、D35）

**Files:**
- Create: `crates/app/src/license/jobs.rs`
- Test: `tests/test_suite/suite/app/license.rs`

**Interfaces:**
- Consumes: Task 12、13；P1 `Job`、`Schedule`、`LeaderLease`、`JobScheduler`（测试直接驱动 `run_once`）。
- Produces: `LicenseClockTick<R>`（`"license_clock_tick"`，`Schedule::Every(5 min)`，`admin_only = false`）；`LicenseStateRecord<R>`（`"license_state_record"`，`Every(60 s)`；比较 `LicenseHandle::load()` 与 `recorded_state`，并在 `expiring`/`grace`/`over_limit_grace` 每 UTC 日首次运行时带 `daily_alert`，进入 `lapsed` 时带 `license_lapsed`）；`LicenseUsageReconcile<R>`（`"license_usage_reconcile"`，`Schedule::DailyAt(00:30 UTC)`）
- [x] **Step 1: 写失败测试**：
  - `app::license::clock_rollback_keeps_t_eval_and_alerts`（§11）：生效授权 `expires_at = pg_now + 12h`；把 `high_water_at` 置为 `pg_now + 1 day`（夹具）后跑 `tick_clock` 与评估 → `t_eval = high_water_at`（未倒退），状态为 `grace`（按高水位而非 pg_now 判定），`rollback_detected_at` 已写，审计 `license.clock_rollback` 1 行、outbox 告警 1 行。
  - `app::license::state_record_writes_transitions_once_with_fencing`：两个调度器实例并发运行 → `license.state_changed` 审计 1 行；旧 epoch 的 lease → `Fenced` 且无写入。
  - `app::license::daily_alerts_are_deduplicated_per_day`：`expiring` 状态下同日运行 3 次 → `license_expiring` outbox 1 行。
  - `app::license::usage_reconcile_alerts_on_drift`。
- [x] **Step 2: 红（R-10）**：`lockf -k /Users/aidenpan/RustroverProjects/litellm/.worktrees/.cargo-compile.lock cargo check --profile release-fast -p litellm-test-suite --tests` → 编译失败（新用例引用的符号尚不存在）；不跑测试。
- [x] **Step 3: 实现**。
- [x] **Step 4: 绿（本任务唯一一次测试运行，R-10）**。
- [x] **Step 5: Commit**：`feat(app): license clock, state record and usage reconcile jobs`。

---

### Task 15: limits 在核心实体创建事务中的执行点（§8.17.9 核心通道行、over_limit，D41）

**Files:**
- Modify: `crates/ports/src/{tenancy.rs, license.rs}`（`LimitContext`）、`crates/infra-postgres/src/tenancy.rs`（`create_org`、`create_team`、`create_user`、`disable_user`、删除路径维护计数）、`crates/app/src/admin/tenancy.rs`（构造 `LimitContext`）、`crates/app/src/auth/bootstrap.rs`（bootstrap 计 users）；`tests/test_suite/suite/app/{tenancy.rs, cascade.rs}`（`create_org`/`create_team`/`create_user` 调用点迁移，R-16；`tenancy.rs` 是 P3 Task 7 的非加法文件，本任务在 P3 T7 合入 A 之后执行，由 Task 9′ 的开工门保证）
- Test: `tests/test_suite/suite/app/license.rs`

**Interfaces:**
- Consumes: Task 3 `limit_outcome`、`over_limit`；Task 12、13。
- Produces:
  - `ports::license::LimitContext { point: LimitPoint, limits: Option<Limits> /* community = None */, auto_router_entitled: bool }`；`LimitRejected { counter: String, value: u64, limit: u64 }`（`TenancyError` 新增变体 `LicenseLimit(LimitRejected)`）
  - 执行方式（每个实体写事务内、实体行之后、提交之前，锁顺序：实体行 → `license_usage` 行，§8.2 全局锁顺序表）：`UPDATE license_usage SET value = value + $d WHERE name = $1 RETURNING value`；按 `limit_outcome` 判定：`Reject` → 回滚并返回 `LicenseLimit`；`AllowOverLimit` → 同事务写 `license` outbox `LicenseOverLimit`（`dedup_key = license_over_limit:<counter>:<UTC 日期>`）并 `UPDATE license_state SET over_limit_since = COALESCE(over_limit_since, transaction_timestamp())`；任何核心计数全部回到上限以内时同事务清除 `over_limit_since`。停用/删除用户、删除组织与 team 在同事务递减对应计数。`TenancyRepo::{create_org, create_team, create_user}` 增加参数 `limit: &LimitContext`，bootstrap 的 platform_admin 用户计入 `users`（`platform-system` 组织与其 team 为 `is_system`，不计）
- [x] **Step 1: 写失败测试**：
  - `app::license::admin_create_over_limit_succeeds_and_enters_grace`（§8.17.14）：授权 `max_users = 2`、已有 2 个用户 → 管理 API 创建第 3 个成功；`license_state.over_limit_since` 非空；outbox `LicenseOverLimit` 1 行；评估结果 `over_limit_grace`。
  - `app::license::dropping_back_under_limit_clears_over_limit`：停用一个用户后 `over_limit_since` 为空。
  - `app::license::community_has_no_limits`：无授权创建 100 个组织全部成功，`over_limit_since` 始终为空，计数 = 100。
  - `app::license::counters_exclude_system_rows_and_service_accounts`。
- [x] **Step 2: 红（R-10）**：`lockf -k /Users/aidenpan/RustroverProjects/litellm/.worktrees/.cargo-compile.lock cargo check --profile release-fast -p litellm-test-suite --tests` → 编译失败（新用例引用的符号尚不存在）；不跑测试。
- [x] **Step 3: 实现**；`xtask sqlx-prepare`。
- [x] **Step 4: 绿（本任务唯一一次测试运行，R-10）**（`app::tenancy`、`app::cascade` 既有用例随签名迁移仍通过）。
- [x] **Step 5: Commit**：`feat(tenancy): enforce license usage counters in entity transactions`。

---

### Task 16: 身份配置仓储、`IdentityDirectory` 与 provider 管理用例（§8.21.2、§8.21.3、§8.21.6、§8.21.12、§8.21.14 用例层，D23、D34、D45）

**Files:**
- Create: `crates/ports/src/identity.rs`（仓储部分）、`crates/infra-postgres/src/identity.rs`、`crates/app/src/identity/{directory.rs, providers.rs}`；Modify: `crates/domain/src/credential.rs`（`IdentitySecret`、`SamlSpKeypair`）、`crates/domain/src/identity/mod.rs`（`AuthSettings`）
- Test: `tests/test_suite/suite/infra_postgres/identity.rs`、`tests/test_suite/suite/app/identity/providers.rs`；Modify: `tests/test_suite/suite/domain/credential.rs`（R-2）

**Interfaces:**
- Consumes: Task 4、5、6、8、13（`Gate`）；P1 `CredentialService`；P2 `IdempotencyRepo`、`Actor`。
- Produces:
  - `domain::identity::AuthSettings { ip_allowlist: Option<Vec<IpNet>>, login_ip_allowlist: Option<Vec<IpNet>>, password_policy: PasswordPolicy, login_throttle: ThrottleParams, session: SessionPolicy, admin_only_routes: Vec<String> }`，`validate_auth_settings(json) -> Result<AuthSettings, ConfigError>`
  - **第一步（R-2）**：`domain::credential::CredentialKind` 加 `IdentitySecret`（`"identity_secret"`）、`SamlSpKeypair`（`"saml_sp_keypair"`）及其结构校验（单 secret 字符串；PEM 私钥 + 证书链，私钥 RSA ≥ 2048 位或 EC P-256/P-384）；既有用例 `domain::credential::credential_kind_names_round_trip_and_serde` 同步覆盖两个新名称
  - `ports::identity::{ProviderRow { id, owner_org: Option<OrgId>, name, kind, enabled, mode: ProviderMode { Active, Shadow }, config: serde_json::Value, credential_id, aux_credential_id: Option<CredentialId>, max_role: Role, role_sync: RoleSync, jit_enabled: bool, created_by_role: Option<Role>, version: u64 }, NewProvider, ProviderPatch, MappingRow, JwtKeyMappingRow, IdentityRepoError { NotFound, VersionConflict, Duplicate, Invalid(String), Persistence(String) }, trait IdentityRepo}`：`create_provider(audit, &NewProvider)`、`update_provider(audit, id, expected_version, &ProviderPatch)`、`delete_provider(audit, id)`（软删除；同事务删除其 SCIM token、jwt-key-mappings，保留 `user_identities` 供审计）、`list_providers(owner: Option<OrgId>)`、`get_provider(id)`、`create_mapping`、`delete_mapping`、`list_mappings(provider)`、`create_jwt_key_mapping`（校验被映射 key 与 provider 同作用域：组织级 provider 只能映射 `api_keys.org_id = owner_org`）、`update_jwt_key_mapping`、`delete_jwt_key_mapping`、`list_jwt_key_mappings`、`get_auth_settings()`、`update_auth_settings(audit, expected_version, &AuthSettings)`、`get_auth_policy(org)`、`put_auth_policy(audit, org, &OrgAuthPolicy)`、`load_directory() -> DirectoryRows`（启用的全部 provider + mappings + 平台设置 + 各组织 auth_policy 与 allowed_cidrs，一个只读事务）。每个写方法一个事务，写实体、bump 受影响作用域 revision（平台级 → Global，组织级 → Org）、审计与 `admin_audit` outbox
  - `app::identity::directory::IdentityDirectory`（`Clone`；`ArcSwap<Directory>`；`provider(id)`、`jwt_provider_for(iss, aud)`、`introspection()`、`webhook()`、`sso_webhook()`、`trusted_header()`、`auth_settings()`、`org_policy(org)`、`org_cidrs(org)`；`run(snapshot, shutdown)` 订阅失效重载，D5；discovery/JWKS 缓存挂在此处，D23）
  - `app::identity::providers::ProviderAdmin<R, C, …>`：`create/update/delete/list/get`、`create_mapping/delete_mapping/list_mappings`、`jwt_key_mappings` CRUD、`auth_settings get/patch`、`auth_policy get/put`；顺序：授权（Target 取自 DB 行；provider_scope 由 owner_org）→ `domain::identity::validate_config` → `required_features(kind, scope)` 中每个特性 `Gate::check_write(…, before, after)`（`GatedConfig::Idp`；`scoped_ip_allowlist` 对组织 `allowed_cidrs` 用 `GatedConfig::Cidrs`；`jwt_key_mapping` 用 `Destinations`）→ mapping 上限链（`mapping_write_allowed`，creator 取 actor 当前 grants）→ credential 引用存在且同 owner、kind 与 D34 一致 → 仓储写入；实现 `GatedConfigSource`（provider 与组织 CIDR、jwt-key-mappings）
- [x] **Step 1: 写失败测试**：
  - `infra_postgres::identity::provider_write_bumps_scope_revision_and_audits`：组织级写 → 该组织 revision +1、全局不变；平台级 → 全局 +1。
  - `infra_postgres::identity::jwt_key_mapping_scope_is_enforced`：组织级 provider 映射他组织 key → `Invalid`。
  - `app::identity::providers::org_saml_requires_saml_sso_and_org_idp`：授权只含 `saml_sso` → 组织级 SAML 创建 `LicenseRequired(org_idp)`；两者都有 → Ok；平台级 OIDC 无授权 → Ok（核心）。
  - `app::identity::providers::unlicensed_admin_can_disable_and_delete`（L-4）：授权移除后 `enabled=false` 与删除成功，新增 mapping → `LicenseRequired`。
  - `app::identity::providers::credential_must_match_owner_and_kind`：组织级 provider 引用全局 credential → 拒；OIDC 引用 `TlsClient` kind → 拒。
  - `app::identity::providers::directory_reloads_on_revision`：写入后另一个 `IdentityDirectory` 在失效后看到新 provider。
  - `app::identity::providers::platform_role_mapping_requires_platform_admin_confirmation`：org_admin 无法创建；platform_admin 不带 confirm → 拒；带 confirm → Ok 且审计 `details.confirm_platform_role = true`。
- [x] **Step 2: 红（R-10）**：`lockf -k /Users/aidenpan/RustroverProjects/litellm/.worktrees/.cargo-compile.lock cargo check --profile release-fast -p litellm-test-suite --tests` → 编译失败（新用例引用的符号尚不存在）；不跑测试。
- [x] **Step 3: 实现**；`xtask sqlx-prepare`。
- [x] **Step 4: 绿（本任务唯一一次测试运行，R-10）**。
- [x] **Step 5: Commit**：`feat(identity): provider configuration repository, directory and admin use cases`。

---

### Task 17: Redis 会话、一次性流程状态、SAML 重放缓存与登录限流（D10、D11、D13）

**Files:**
- Create: `crates/ports/src/sessions.rs`、`crates/infra-redis/src/{sessions.rs, flow.rs, login_throttle.rs, lua/login_throttle.lua}`；Modify: `crates/infra-redis/src/lib.rs`、`crates/ports/src/lib.rs`
- Test: `tests/test_suite/suite/infra_redis/sessions.rs`

**Interfaces:**
- Consumes: P1 `RedisClient::{eval, cmd}`、`KeySpace::scoped`、`Script::new`；Task 6 `throttle_source`、`ThrottleParams`、`SessionPolicy`。
- Produces（`ports::sessions`）：
  - `SessionRecord { user_id: UserId, provider_id: Option<IdentityProviderId>, session_epoch: u64, created_at, last_seen_at, absolute_expires_at: Timestamp, csrf_sha256: [u8; 32], client_ip: IpAddr }`；`SessionHash([u8; 32])`
  - `trait SessionStore`：`create(&self, h: &SessionHash, rec: &SessionRecord, ttl: Duration)`（同时 `SADD sessidx:{user}`）、`get(&self, h) -> Option<SessionRecord>`、`touch(&self, h, last_seen, ttl)`、`delete(&self, h)`、`list_for_user(&self, user) -> Vec<(SessionHash, SessionRecord)>`（顺带 `SREM` 已过期成员）、`delete_for_user(&self, user) -> u64`
  - `trait FlowStore`：`put(&self, kind: FlowKind { Oidc, SamlRequest, LoginCode }, id: &str, value: &[u8], ttl)`、`take(&self, kind, id) -> Option<Vec<u8>>`（GETDEL）
  - `trait ReplayGuard`：`first_use(&self, assertion_id: &str, until: Timestamp) -> Result<bool, SessionStoreError>`（SET NX PX；Redis 不可用 → `Err(Unavailable)`，调用方 fail closed）
  - `trait LoginThrottle`：`check(&self, src: &str, username: &str) -> Result<ThrottleState { Allowed { delay: Duration }, Banned { retry_after: Duration } }, _>`、`record_failure(&self, src, username, p: &ThrottleParams) -> Result<ThrottleState, _>`、`record_success(&self, src, username)`（清 pair 与 slow 计数）
  - `SessionStoreError { Unavailable, Timeout, Corrupt }`（`Corrupt` 只报种类，不含值）
- [x] **Step 1: 写失败测试**（真实 Redis，键在 `lgwtest:` 下）：
  - `infra_redis::sessions::create_get_touch_delete`；`list_for_user_skips_expired`；`delete_for_user_removes_all`。
  - `infra_redis::sessions::flow_state_is_single_use`：`take` 第二次 → None；并发 8 个 `take` 恰 1 个取得。
  - `infra_redis::sessions::replay_guard_rejects_second_use_until_expiry`：同 id 第二次 → false；TTL 到后可再次 true；Redis 连接被 `kill_client` 后 → `Err(Unavailable)`。
  - `infra_redis::sessions::throttle_bans_after_ten_failures_per_source`：第 10 次失败后 `Banned { retry_after ≈ 300s }`；另一 /64 来源不受影响；同一 /64 内不同地址共享计数。
  - `infra_redis::sessions::cross_source_failures_only_slow_down`：同一用户名从 20 个来源各失败 1 次 → 不封禁，`delay` 递增至 5 s 上限，第 20 次返回告警标记。
  - `infra_redis::sessions::lua_matches_domain_slow_delay`：表驱动对照 `slow_delay(n)`。
- [x] **Step 2: 红（R-10）**：`lockf -k /Users/aidenpan/RustroverProjects/litellm/.worktrees/.cargo-compile.lock cargo check --profile release-fast -p litellm-test-suite --tests` → 编译失败（新用例引用的符号尚不存在）；不跑测试。
- [x] **Step 3: 实现**。
- [x] **Step 4: 绿（本任务唯一一次测试运行，R-10）**。
- [x] **Step 5: Commit**：`feat(redis): sessions, single-use flow state, saml replay guard and login throttle`。

---

### Task 18: 本地账户、会话、CSRF、登出与 bootstrap 初始密码（§8.1、§8.21.10，D11–D14、D30、D40）

**Files:**
- Create: `crates/infra-identity/{Cargo.toml, src/{lib.rs, password.rs, hibp.rs}}`、`crates/app/src/identity/{local.rs, sessions.rs}`、`crates/infra-postgres/src/logins.rs`（本地凭证与会话主体读取）；Modify: 根 `Cargo.toml`（member、`argon2`）、`crates/ports/src/{identity.rs, auth.rs}`（`PrincipalRepo::bootstrap` 增加 `password_hash: &str` 参数）、`crates/infra-postgres/src/auth.rs`、`crates/app/src/auth/bootstrap.rs`
- Test: `tests/test_suite/suite/app/identity/local.rs`、`tests/test_suite/suite/infra_identity/password.rs`；Modify: `tests/test_suite/suite/app/auth.rs`（`bootstrap` 的 7 处调用点迁移，R-16）

**Interfaces:**
- Consumes: Task 6、16（`AuthSettings`、`OrgAuthPolicy`）、Task 17；P2 `bootstrap` 用例、`authz::Caller::Session`。
- Produces:
  - `ports::identity::IdpError { Discovery, Jwks, Token, IdTokenRejected(String /*原因枚举名*/), PolicyViolation, Unavailable }`（本任务定义完整枚举，Task 20–24 使用；错误文本不含 secret）
  - `ports::identity::{trait PasswordHasher { fn hash(&self, pw: &SecretValue) -> impl Future<Output = Result<String, IdpError>> + Send; fn verify(&self, pw: &SecretValue, phc: &str) -> impl Future<Output = Result<PasswordCheck { Match { needs_rehash: bool }, Mismatch }, IdpError>> + Send; }, trait BreachedPasswords { fn is_breached(&self, pw: &SecretValue) -> impl Future<Output = Result<bool, IdpError>> + Send; }, trait LoginRepo { fn local_credentials(&self, email: &str) -> …Option<LocalCredential { user: UserId, phc: Option<String>, status, home_org: Option<OrgId>, is_platform_admin: bool }>; fn set_password(&self, audit, user, phc: &str) /* 同事务 session_epoch + 1、password_changed_at */; fn session_subject(&self, user) -> …Option<SessionSubject { status, session_epoch: u64, grants: Vec<RoleGrant> }>; }}`
  - `infra_identity::{Argon2Hasher::new() /* D14 参数 */, HibpClient::new(http: &HttpClients)}`
  - `app::identity::local::LocalLogin<…>`：`login(&self, email: &str, pw: SecretValue, ctx: &RequestContext, want_code: bool) -> Result<LoginResult { Session(IssuedSession { session_id: SecretValue, csrf: SecretValue, absolute_expires_at }) | Code(SecretValue) }, LoginError>`；顺序：`login_ip_allowlist`（Task 25 接入同一函数）→ `LoginThrottle::check`（Banned → 429）→ 读凭证 → `verify`（无论用户是否存在都执行一次哈希校验，避免时序预言机：不存在时对固定 dummy PHC 校验）→ 失败 `record_failure`，`delay > 0` 时在返回前等待该时长 → 成功：状态 active、组织 `sso_enforced` 检查（platform_admin 例外）、`needs_rehash` 时重算、`record_success`、建会话；`exchange(&self, code: SecretValue, ctx) -> Result<IssuedSession, LoginError>`
  - `app::identity::sessions::Sessions<…>`：`issue(user, provider: Option<_>, ctx) -> IssuedSession`、`authenticate(&self, session_id: &SecretValue, csrf_header: Option<&SecretValue>, csrf_cookie: Option<&SecretValue>, unsafe_method: bool, ctx) -> Result<Actor, AuthError>`（D12/D13：取记录 → `session_alive` → `session_subject` 校验 epoch 与 status → 不安全方法校验 CSRF 双提交 → `Actor { subject: Subject { caller: Session { user }, grants }, audit_id: user }` → 必要时 `touch`）、`logout(&self, session_id) -> Option<Url /* end_session_endpoint */>`、`list(&self, actor, user) -> Vec<SessionInfo>`、`revoke(&self, actor, session_hash)`；`change_password(&self, actor: &Actor, current: SecretValue, new: SecretValue) -> Result<IssuedSession, LoginError>`（策略 + HIBP → `set_password`（epoch + 1 使全部旧会话失效）→ 为本次请求签发新会话，Review Focus 5 同理）
  - `PrincipalRepo::bootstrap(&self, audit, user, email, password_hash: &str, platform_org, platform_team)`；`app::auth::bootstrap` 接受 `{email, password}`，密码先经默认策略与 `Argon2Hasher`（D40）
  - `LoginError { InvalidCredentials, Throttled { retry_after }, Disabled, PolicyRequiresSso, PasswordRejected(PasswordRejection), Breached, IpNotAllowed, Unavailable }`（对外 `InvalidCredentials` 不区分"用户不存在"与"密码错误"）
- [x] **Step 1: 写失败测试**：
  - `infra_identity::password::argon2id_parameters_and_rehash`：PHC 前缀 `$argon2id$v=19$m=19456,t=2,p=1$`；以 m=8192 生成的 hash 校验 → `Match { needs_rehash: true }`。
  - `app::identity::local::login_issues_session_and_csrf`：会话可用于 `Sessions::authenticate`（GET 无 CSRF 通过）；POST 无 `X-CSRF-Token` → `AuthError::CsrfFailed`（Task 9′ 交付的变体，R-3）；头与 cookie 不一致 → 403；一致 → Ok。
  - `app::identity::local::unknown_user_and_wrong_password_are_indistinguishable`：两种失败返回同一错误，且两者都执行了一次 argon2 校验（以 `SpanCapture` 断言 `password.verify` span 各 1 个）。
  - `app::identity::local::throttle_bans_after_ten_and_survives_restart_of_app_objects`：第 10 次后 429，重建 app 对象后仍 429（状态在 Redis）。
  - `app::identity::local::sso_enforced_org_blocks_password_but_not_platform_admin`。
  - `app::identity::local::session_epoch_bump_invalidates_existing_sessions`：P2 `disable_user` 后旧会话 → 401。
  - `app::identity::local::password_change_kills_other_sessions_and_reissues_current`。
  - `app::identity::local::idle_and_absolute_timeouts`（`Clock` 推进 8 h；24 h）。
  - `app::identity::local::login_code_exchange_is_single_use`（D30）。
  - `app::identity::local::bootstrap_sets_initial_password_and_admin_can_log_in`。
  - `app::identity::local::hibp_rejects_breached_password`（live：`LITELLM_TEST_NETWORK`；以公开已泄露密码 `password` 断言 `Breached`）。
  - `app::identity::local::session_material_never_logged`：登录、CSRF 失败、登出全过程的日志与 span 中不出现会话 id、CSRF token、密码的子串。
- [x] **Step 2: 红（R-10）**：`lockf -k /Users/aidenpan/RustroverProjects/litellm/.worktrees/.cargo-compile.lock cargo check --profile release-fast -p litellm-test-suite --tests` → 编译失败（新用例引用的符号尚不存在）；不跑测试。
- [x] **Step 3: 实现**；`xtask sqlx-prepare`；`xtask deps` → 0 违规。
- [x] **Step 4: 绿（本任务唯一一次测试运行，R-10）**。
- [x] **Step 5: Commit**：`feat(identity): local accounts, server sessions, csrf and bootstrap password`。

---

### Task 19: 登录编排 `resolve_login`：身份链接、JIT、邀请链接、角色同步、组织策略与 limits（§8.21.4 回调后处理、§8.21.5、§8.21.6、§8.17.9，D38）

**Files:**
- Create: `crates/app/src/identity/login.rs`；Modify: `crates/infra-postgres/src/logins.rs`、`crates/ports/src/identity.rs`
- Test: `tests/test_suite/suite/app/identity/login.rs`

**Interfaces:**
- Consumes: Task 5（`decide_login`、`effective_grants`、`sync_diff`）、Task 13（`LicenseHandle`）、Task 15（`LimitContext`）、Task 16（`IdentityDirectory`）、Task 18（`Sessions::issue`）。
- Produces:
  - `ports::identity::trait SsoWebhookClient { fn enrich(&self, p: &ProviderRow, cfg: &SsoWebhookConfig, hmac: &SecretValue, assertion: &VerifiedAssertion) -> …Result<SsoWebhookResponse, IdpError>; }`（本任务定义 trait 与第 3 步的调用点；实现由 Task 24 提供，在此之前 server 不注册该 provider kind 的实现，配置了 `custom_sso_webhook` 的登录返回 `LoginFailure::WebhookFailed`）
  - `ports::identity::LoginRepo` 增加：`login_facts(&self, provider: IdentityProviderId, subject: &str, email: Option<&str>) -> …LoginLookup { linked: Option<LinkedUser>, invitation: Option<InvitationMatch>, verified_domain_org: Option<OrgId>, current_provider_grants: BTreeSet<GrantTarget>, user_is_platform_admin: bool }`；`apply_login(&self, audit, plan: &AppliedPlan { plan: LoginPlan, provider, subject, channel: IdentityChannel, email: Option<String>, display_name, diff: RoleDiff, limit: LimitContext }) -> Result<LoginApplied { user: UserId, created: bool }, LoginRepoError { EmailInUse, LicenseLimit(LimitRejected), LastPlatformAdmin, Persistence(String) }>`（一个事务：JIT 建用户（`home_org`、`managed_by_provider_id`）或链接邀请用户、写 `user_identities`（`channel` 受控时 `idp_users` 计数与 `NewControlledLink`/`ControlledJit` 执行点）、按 diff 增删 `memberships`（`granted_by_provider_id = provider`）与平台角色、**角色或成员关系有删减时 `session_epoch + 1`**、最后一个持有本地凭证的 platform_admin 或 break-glass 不可用时拒绝移除其平台角色（`LastPlatformAdmin`，告警 `identity` outbox）、`last_login_at`、受影响组织 bump revision、审计 `identity.login_jit`/`identity.link`/`identity.role_sync`）
  - `app::identity::login::LoginOrchestrator::complete(&self, assertion: VerifiedAssertion, ctx: &RequestContext) -> Result<IssuedSession, LoginFailure { Denied(LoginDenied), EmailInUse, LicenseLimit, WebhookFailed, Unavailable }>`：`login_facts` → `decide_login` → custom SSO webhook（若配置且 `entitled`：只取 `display_name` 与经映射表生效的 groups 选择）→ `effective_grants` + `sync_diff` → `apply_login`（`LimitPoint`：平台 OIDC JIT → `PlatformOidcJit`；受控通道 JIT → `ControlledJit`；已有用户首次受控链接 → `NewControlledLink`）→ `Sessions::issue`
- [x] **Step 1: 写失败测试**（真实 PG/Redis；`VerifiedAssertion` 是本用例的输入值——协议验证之后的 domain 值，如同 P2 用例直接构造 `PrincipalFacts`——由测试按设计中的字段直接构造；协议层的真实 IdP 路径在 Task 20、21 以 Keycloak 端到端覆盖同一编排，D18）：
  - `app::identity::login::existing_link_logs_in_without_email_lookup`。
  - `app::identity::login::platform_jit_creates_roleless_user`：新用户无成员关系、无平台角色（§8.1"未映射用户只获得登录资格"）。
  - `app::identity::login::org_jit_requires_verified_domain_and_trusted_email`：域名 pending → `Denied(NotProvisioned)`；verified + `email_verified=false` → `EmailUntrusted`；全部满足 → `home_org` = 该组织、`idp_users` +1。
  - `app::identity::login::same_email_from_second_provider_is_not_linked`（Review Focus 2，D38）：`EmailInUse`；用户数不变；无新 `user_identities` 行。
  - `app::identity::login::invited_user_is_linked_on_first_login`。
  - `app::identity::login::role_downgrade_by_sync_invalidates_sessions`（Review Focus 5）：org_admin → member 后旧会话 401，手工授予的成员关系不受影响。
  - `app::identity::login::sync_cannot_remove_last_platform_admin`。
  - `app::identity::login::controlled_jit_hits_license_limit`：`max_idp_users = 1` 已满 → `LicenseLimit`，无用户行、无链接行。
  - `app::identity::login::required_groups_and_allowed_domains_enforced`。
- [x] **Step 2: 红（R-10）**：`lockf -k /Users/aidenpan/RustroverProjects/litellm/.worktrees/.cargo-compile.lock cargo check --profile release-fast -p litellm-test-suite --tests` → 编译失败（新用例引用的符号尚不存在）；不跑测试。
- [x] **Step 3: 实现**；`xtask sqlx-prepare`。
- [x] **Step 4: 绿（本任务唯一一次测试运行，R-10）**。
- [x] **Step 5: Commit**：`feat(identity): login orchestration with jit, linking, role sync and limits`。

---

### Task 20: OIDC 浏览器 SSO（§8.21.4 OIDC、§8.21.13，D15、D18）

**Files:**
- Create: `crates/infra-identity/src/{http_bridge.rs, oidc.rs, jwks.rs}`、`crates/app/src/identity/sso.rs`（OIDC 部分）；Modify: `crates/ports/src/identity.rs`（`OidcClient`）、根 `Cargo.toml`（`openidconnect`）
- Test: `tests/test_suite/suite/infra_identity/{mod.rs, oidc.rs}`、`tests/test_suite/suite/app/identity/sso.rs`

**Interfaces:**
- Consumes: Task 5（`OidcConfig`、`EmailTrust`、`VerifiedAssertion`）、Task 16（`IdentityDirectory` 的 discovery/JWKS 缓存）、Task 17（`FlowStore`）、Task 19。
- Produces:
  - `ports::identity::{OidcBegin { authorize_url: Url, state: String, nonce: SecretValue, pkce_verifier: SecretValue }, trait OidcClient { fn begin(&self, p: &ProviderRow, cfg: &OidcConfig, redirect_uri: &Url) -> …Result<OidcBegin, IdpError>; fn complete(&self, p, cfg, client_secret: Option<&SecretValue>, code: SecretValue, pkce_verifier: SecretValue, nonce: &SecretValue, redirect_uri: &Url) -> …Result<VerifiedAssertion, IdpError>; }}`（`IdpError` 见 Task 18）
  - `infra_identity::oidc::OpenIdClient::new(http: HttpClients)`（D15；Microsoft 模板且 `graph_groups` 时，id_token 含 `_claim_names.groups` 则以 client credentials 调 Graph `GET /v1.0/users/{oid}/transitiveMemberOf/microsoft.graph.group?$select=id,displayName`，分页至多 50 页）
  - `app::identity::sso::Sso<…>`：`oidc_start(&self, provider: IdentityProviderId, return_to: Option<&str>, ctx) -> Result<Url, SsoError>`（`entitled` 检查：组织级 → `org_idp`；`FlowStore::put(Oidc, state, {provider, nonce, verifier, return_to})`）；`oidc_callback(&self, state: &str, code: SecretValue, ctx) -> Result<(IssuedSession, String /*return_to*/), SsoError>`（`take` → `complete` → `LoginOrchestrator::complete`）
- [x] **Step 1: 写失败测试**（Keycloak，核心组）：
  - `infra_identity::oidc::pkce_s256_is_always_sent`：`authorize_url` 含 `code_challenge_method=S256`；Keycloak client 设为"PKCE required"时登录成功。
  - `app::identity::sso::oidc_end_to_end_platform_jit`：浏览器登录 → 回调 → 会话可用。
  - `app::identity::sso::state_replay_is_rejected`：同一回调 URL 第二次 → `SsoError::UnknownState`。
  - `app::identity::sso::nonce_mismatch_is_rejected`：以另一流程的 nonce 完成 → `IdTokenRejected("nonce")`。
  - `app::identity::sso::wrong_audience_is_rejected`：provider 配置 `client_id = B`，令牌签给 `A` → `IdTokenRejected("aud")`。
  - `app::identity::sso::email_verified_false_is_untrusted`：Keycloak 用户 `emailVerified=false` → 在平台级 provider 上登录后 `VerifiedAssertion.email_verified = Some(false)`，同一断言交给组织级 provider 的 `decide_login` 得到 `EmailUntrusted`。
  - `app::identity::sso::hd_pinning`：Keycloak hardcoded claim `hd=other.example` 而 provider `hd=acme.example` → `IdTokenRejected("hd")`（R-14：Keycloak issuer 不满足 `TenantPinned` 的 Microsoft issuer 前提，`tid` 钉扎由 Task 5 的 domain 用例 `identity::tid_pinning_rules` 与 live 用例 `entra_tid_pinning` 覆盖）。
  - `app::identity::sso::entra_tid_pinning`（live：Entra 变量）：租户固定 issuer 的 provider 收到另一租户的令牌 → `IdTokenRejected("iss")`；同租户 → 成功。
  - `app::identity::sso::org_provider_cannot_reach_loopback`：组织级 provider 的 issuer 为 Keycloak loopback 地址 → `IdpError::PolicyViolation`（§8.21.2 ④）。
  - `app::identity::sso::unlicensed_org_idp_blocks_login_but_platform_oidc_works`（L-1）：移除授权后组织级 provider 登录 → 403 `license_required(org_idp)`；平台级 OIDC 照常。
  - `app::identity::sso::entra_group_overage_falls_back_to_graph`（live：Entra 变量）：overage 用户登录后 groups 数 > 200 且映射生效。
- [x] **Step 2: 红（R-10）**：`lockf -k /Users/aidenpan/RustroverProjects/litellm/.worktrees/.cargo-compile.lock cargo check --profile release-fast -p litellm-test-suite --tests` → 编译失败（新用例引用的符号尚不存在）；不跑测试。
- [x] **Step 3: 实现**。
- [x] **Step 4: 绿（本任务唯一一次测试运行，R-10）**。
- [x] **Step 5: Commit**：`feat(identity): oidc authorization code flow with pkce over infra-http`。

---

### Task 21: SAML 2.0 SP：`SamlVerifier`（纯 Rust 验签）与 adr_009 十项防线（§8.21.4 SAML、§8.21.13、§11 SAML 行，D17、D18，adr_034，E-T21-0）

**Files:**
- Create: `crates/infra-identity/src/saml/{mod.rs, guard.rs, verifier.rs, metadata.rs}`、`vendor/`（`cargo vendor` 生成后只保留 `bergshamra-dsig`、`bergshamra-keys`、`bergshamra-xml`、`bergshamra-c14n`、`uppsala`、`kryptering`，其余依赖仍走 crates.io）；Modify: 根 `Cargo.toml`（`bergshamra-dsig`、`-keys`、`-xml`、`-c14n` 均 `version = "=0.11.1"`、`default-features = false, features = ["rustcrypto"]`（特性名以 0.11.1 的 `Cargo.toml` 为准，不启用 `legacy-algorithms`、`post-quantum`、`pkcs11`）；`uppsala = "=0.12.0"`；`[patch.crates-io]` 指向 `vendor/`；`[workspace] exclude = ["vendor"]`（R-11））、`deny.toml`（`rsa` 与 `crypto-bigint` 双版本的允许项，写明理由：由 `kryptering` 钉死，adr_034）、`crates/ports/src/identity.rs`（`SamlVerifier`）、`crates/app/src/identity/sso.rs`（SAML 部分）
- Test: `tests/test_suite/suite/infra_identity/saml.rs`、`tests/test_suite/suite/app/identity/sso.rs`、`tests/test_suite/suite/workspace.rs`（R-11 用例）

**Interfaces:**
- Consumes: Task 5（`SamlConfig`）、Task 16（`domain::credential::validate_keypair_pem`、`SamlSpKeypair` credential）、Task 17（`FlowStore`、`ReplayGuard`；重放窗口上限 `MAX_REPLAY_MS` = 7 天）、Task 19；adr_009 第 1–10 项（沿用）与 adr_034。
- Produces:
  - `ports::identity::SpKeys { current: SpKeypair { key_pem: SecretValue, cert_chain_pem: String }, next: Option<SpKeypair> }`（由 `SamlSpKeypair` credential 解密得到，D34；`next` 用于双证书轮换）。**加载规则（Task 16 评审 E-T16-1）**：通过 `secret://` 引用解析出的 SP 密钥在写入时无法检查，`SpKeys` 加载时必须对**解析后的值**再调用一次 `domain::credential::validate_keypair_pem`（与内联值同一函数，拒绝非 PEM、非私钥、RSA < 2048、P-256/P-384 以外的曲线、空证书链），失败返回配置错误而不是继续使用
  - `ports::identity::{SamlExpectations { sp_entity_id: String, acs_url: Url, in_response_to: Option<String>, allow_idp_initiated: bool, now: Timestamp }, VerifiedSaml { assertion_id: String, not_on_or_after: Timestamp, assertion: VerifiedAssertion }, SamlRejection { TooLarge, Doctype, TooDeep, TooManyAttributes, BadEncoding, EncryptedAssertionUnsupported /* 收到 EncryptedAssertion 即拒绝，不尝试解密 */, Structure(&'static str) /* multiple_assertions | nested_assertion | duplicate_id | unsigned_assertion | assertion_outside_signed_response | assertion_not_direct_child_of_response | unexpected_element | unexpected_reference_uri | unexpected_transform */, Algorithm(String), UntrustedKey, Signature, Clock(&'static str) /* 含 assertion_lifetime_exceeds_replay_window */, Audience, Recipient, Destination, InResponseTo, UnsolicitedNotAllowed, Status(String), Replay, ReplayCacheUnavailable, NameId }, trait SamlVerifier { fn authn_request(&self, cfg: &SamlConfig, sp_keys: Option<&SpKeys>, acs: &Url) -> Result<(String /*request id*/, Url), SamlRejection>; fn verify(&self, cfg: &SamlConfig, sp_keys: Option<&SpKeys>, saml_response_b64: &str, exp: &SamlExpectations) -> Result<VerifiedSaml, SamlRejection>; fn sp_metadata(&self, cfg, sp_keys, acs) -> Result<String, SamlRejection>; }}`（同步：CPU 工作在 app 中经 `spawn_blocking`）。`bergshamra`/`uppsala` 的类型不得出现在 `ports`、`app`、`domain` 的任何签名中（可替换边界）
  - `infra_identity::saml::{guard::pre_parse(decoded: &[u8]) -> Result<(), SamlRejection> /* ≤ 256 KiB；拒 `<!DOCTYPE`、`<!ENTITY`（不区分大小写，含 UTF-16 BOM 检测）；深度 ≤ 64；单元素属性 ≤ 32；发现 `EncryptedAssertion` 元素 → EncryptedAssertionUnsupported */, DENIED_ALGORITHMS: &[&str] /* SHA-1 签名与摘要、MD5、全部 HMAC、DSA、rsa-1_5；固定在代码中，不可配置 */, ALLOWED_SIGNATURE_ALGORITHMS, ALLOWED_DIGESTS, ALLOWED_TRANSFORMS /* 仅 enveloped-signature 与 exc-c14n */, preflight_signatures(doc) -> Result<(), SamlRejection> /* 验签前遍历全部 ds:Signature：SignatureMethod、DigestMethod、CanonicalizationMethod、Transforms 逐项过允许表；每个 Reference URI 只能是 `#id` 或空 */, parse_signed_document(decoded: &[u8]) -> Result<SignedDocument, SamlRejection> /* guard 与预检之后的唯一解析入口：`uppsala::Parser::new().with_forbid_dtd(true)`，验签调用 `verify_all_document_with_source`，永不调用 `bergshamra_dsig::verify(&str)`；`DsigContext::new()` 之外的构造（含 `new_permissive`）不可达，`strict_verification` 保持开启 */, BergshamraSamlVerifier::new() /* impl SamlVerifier：只加载 IdP metadata 中预置的 RSA/EC 公钥（HMAC/DSA 因而天然被拒），忽略 KeyInfo；节点身份取用：只采用被已验证 Reference 的 `resolved_node` 覆盖的 Assertion，Assertion 恰好 1 个且为根 Response 的直接子节点，URI 为空的 Reference 视为覆盖根元素，所有字段按固定路径读取；身份字段（NameID、属性值）读完整文本（拼接所有文本节点），遇注释节点即拒绝，任何位置禁止调用 `element_text()`；时间窗由包装层以 `SamlExpectations.now` 自行判定 NotBefore/NotOnOrAfter/IssueInstant（Conditions 与 SubjectConfirmationData，60 s 偏差，R-12）；断言最大有效期不得超过 7 天：`NotOnOrAfter + 60 s - now` 超过 Task 17 的 `MAX_REPLAY_MS`（7 天，引用同一常量，不另写一份）即拒绝，因为重放窗口必须不短于断言可被接受的时间；`ReplayGuard` 返回 `InvalidParams` 同样映射为拒绝 */}`
  - SAML 邮箱信任（E-T21-0b）：验证器把断言映射为 `VerifiedAssertion` 时，`email_verified` 只有在邮箱是从被已验证签名所覆盖的 Assertion 节点读出时才为 `Some(true)`；邮箱不在签名覆盖的节点里则为 `None`（不可信）。SAML 协议没有 `email_verified` 概念，且 SAML IdP 由管理员配置、其证书被预置并固定，因此签名覆盖的断言里的邮箱视为 IdP 声明的已验证邮箱。`decide_login` 对 SAML 断言仍按 `email_verified == Some(true)` 才视为 email 可信。配套防线：组织级 JIT 仍要求邮箱域名属于该组织已验证的域名（Task 22）；`EmailInUse` 规则不变（同邮箱不会自动链接已有用户）；邮箱规范化沿用 domain 的统一函数
  - `app::identity::sso::Sso::{saml_start(provider, return_to, ctx) -> Url /* saml_req:{id} */, saml_acs(provider, saml_response: SecretValue, relay_state: Option<String>, ctx) -> Result<(IssuedSession, String), SsoError> /* 验证 → ReplayGuard::first_use(assertion_id, not_on_or_after + 60 s)（Redis 不可用 → fail closed）→ LoginOrchestrator */, saml_metadata(provider) -> String}`；`saml_sso`（及组织级 `org_idp`）未授权 → `LicenseRequired`
- [x] **Step 0: 入口条件（adr_034 第五节，E-T21-0；全部满足才可开工，任一项失败停止并向用户报告，不并行实现备选）**：
  1. `cargo check --profile release-fast --target x86_64-unknown-linux-musl -p litellm-infra-identity` 与 `--target aarch64-unknown-linux-gnu` 通过，并在无 C 编译器的环境（容器或 `CC` 不可用）下构建通过；安装 `rustup target` 属本机环境改动，由控制方执行或经用户确认（每次 `cargo check` 经 `lockf` 锁，计入编译预算）
  2. xmlsec1 交叉验证作业落地：CI 作业定义已提交，在测试作业容器内（xmlsec1 只存在于该容器，不进入生产镜像与开发者依赖）同一批攻击样本与 Keycloak 响应同时喂给 xmlsec1 与本验证器，至少跑通一次且结果一致；不一致逐条裁定，记入 E-T21-1
  3. ADFS SHA-384/512 样本：修正 ruby-saml `adfs_response_sha{1,256,384,512}.xml` 的证书装载（评估时证书为双重编码，装载失败）后，SHA-384/512 样本验签通过，SHA-1 样本被预检拒绝
  4. 对 `saml-rs`、`risaml`、`nornir-auth-saml`、`saml` 跑同一批攻击样本，把结果记入 E-T21-1，确认没有比 `bergshamra` 加包装层更优的选择；任何一项发现使本任务的库选择失去依据时停止并报告
  5. 以下未验证项不属入口条件，在本任务内以失败优先测试补验：预置证书的 X.509 有效期检查（`skip_time_checks`）、DSA 样本、Reference 相对路径读 cwd 文件的实测、验签前 XSLT/XPath 执行的实测、属性数缩放曲线
- [x] **Step 1: 写失败测试**（全部以 Keycloak 签发的真实响应为基底，核心组；库不安全的默认值逐条成为测试，样本取自 adr_034 引用的评估报告第 3 节）：
  - `infra_identity::saml::genuine_response_verifies`（Keycloak 签发的真实响应，Response 与 Assertion 各签名一例）。
  - `workspace::vendor_is_excluded_from_members`（R-11）：`cargo metadata --format-version 1 --no-deps` 的 `workspace_members` 不含 `bergshamra-*`、`uppsala`、`kryptering`，且 `vendor/` 下无 Python 文件；另断言 `Cargo.lock` 中 `bergshamra-dsig` 为 `0.11.1`、`uppsala` 为 `0.12.0`，且依赖图无 `openssl-sys`、`libxml`、`xmlsec`。
  - `infra_identity::saml::xsw_variants_1_to_8_are_rejected`：8 个变体逐一（Somorovsky 等 2012 的 XSW1–XSW8 定义：签名 Response 中移动/复制 Assertion、签名 Assertion 克隆进 `Extensions`/`Object`/`Subject`、未签名 Assertion 包裹签名 Assertion）→ 拒绝，且断言任何变体都不会返回攻击者 Assertion 中的 NameID。库对 XSW1/2/3/4/6/7 返回 VALID（评估实测），所以此用例证明的是包装层的节点身份取用而不是库。
  - `infra_identity::saml::structural_attacks_are_rejected`：重复 ID、两个 Assertion（原 + 未签名伪造）、Assertion 在签名的 Response 之外、`ancestor_attack`（Assertion 嵌在伪造外层 Response 的 Issuer 里 → `assertion_not_direct_child_of_response`）、`object_attack`（`ds:Object` 内的 NameID 不被读取，固定路径读取）、签名覆盖元素 ≠ 消费元素、URI 为空的 Reference 视为覆盖根元素。
  - `infra_identity::saml::encrypted_assertion_is_rejected_without_decrypting`：Keycloak 开启断言加密（`saml.encrypt = true`）的真实响应，以及 SAML provider 配置了 SP 私钥与未配置私钥两种情形 → 都返回 `SamlRejection::EncryptedAssertionUnsupported`，错误信息明确指出"加密断言不受支持，请在 IdP 侧改为只签名不加密"；断言验证过程中没有任何 SP 私钥参与（以未提供 `sp_keys` 与提供无效私钥两种输入得到同一结果，且测试用的私钥读取点计数为 0）。这是拒绝路径的用例，不是解密能力。
  - `infra_identity::saml::unsigned_assertion_in_signed_response_rejected_by_default`（Keycloak 只签文档）→ `Structure("unsigned_assertion")`。
  - `infra_identity::saml::comment_injection_never_truncates_nameid`：`admin@acme.example<!---->.evil.example` → 返回完整字符串或拒绝，绝不返回 `admin@acme.example`（库的 `element_text()` 会截断，评估实测）；`response_node_text_attack2` 类样本读出完整文本。
  - `infra_identity::saml::xxe_and_entity_expansion_rejected_before_parse`：billion laughs、二次膨胀、外部实体、带外部 DTD 声明与参数实体的文档 → `Doctype`；同一载荷直接交给 `parse_signed_document`（绕过 guard）也被 `with_forbid_dtd(true)` 拒绝；`bergshamra_dsig::verify(&str)` 在生产代码中不可达（`xtask::deps` 或源码扫描用例断言 `crates/infra-identity/src` 无该调用，R-9 的 test-suite 形式）。
  - `infra_identity::saml::attribute_flood_and_oversize_rejected`：10 万属性文档在 `pre_parse` 阶段被拒绝（`TooManyAttributes`），耗时远低于库自身解析 16.6 秒的实测值；超过 256 KiB → `TooLarge`。
  - `infra_identity::saml::sha1_signed_response_rejected_unconditionally`：Keycloak 以 `RSA_SHA1` 签名的真实响应 → `Algorithm("…rsa-sha1")`；SHA-1 摘要（含 RSA-SHA256 + SHA-1 摘要、ECDSA + SHA-1 摘要）→ `Algorithm`；库对这些均返回 VALID（评估实测），所以此用例证明预检；配置试图把 SHA-1 加入允许表 → `validate_config` 拒绝（Task 5）。
  - `infra_identity::saml::weak_keys_and_md5_rejected`：RSA-1024 + SHA-256 与 MD5 → 拒绝（构建未启用 `legacy-algorithms`）；HMAC-SHA256 以预置 RSA 公钥 DER 作密钥（算法混淆）→ `Algorithm` 或 `UntrustedKey`。
  - `infra_identity::saml::reference_uri_and_transforms_restricted`：Reference URI 为相对路径或 `file:` → `Structure("unexpected_reference_uri")` 且在验签前被拒（测试在工作目录放置哨兵文件，断言它没有被读取）；含 XSLT/XPath 变换 → `Structure("unexpected_transform")`；只含 enveloped-signature 与 exc-c14n 的通过。
  - `infra_identity::saml::keyinfo_certificate_is_ignored`：第二个 Keycloak realm（攻击者 key）签发、KeyInfo 自带证书的响应，发给以第一个 realm metadata 配置的 provider → `UntrustedKey`；另有回归用例断言 `DsigContext::new_permissive()` 与关闭 `strict_verification` 的路径不可达（`signature_wrapping_attack2.xml` 样本在 permissive 下库返回 VALID，包装层必须 INVALID）。
  - `infra_identity::saml::clock_bounds_both_ends`：以 `Clock` 置于 `NotBefore - 61s`、`-60s`、`NotOnOrAfter + 59s`、`+60s`、`+61s`（Conditions 与 SubjectConfirmationData 各一组）。
  - `infra_identity::saml::assertion_lifetime_over_replay_window_rejected`：`NotOnOrAfter + 60 s - now` 恰为 7 天 → 接受；超出 1 秒 → `Clock("assertion_lifetime_exceeds_replay_window")`；该上限取自 Task 17 同一常量（常量改动时此用例随之变化）。
  - `infra_identity::saml::audience_recipient_destination_inresponseto`：每个字段错值与缺失各一例；为另一 provider 发起的请求 id → `InResponseTo`。
  - `infra_identity::saml::sp_keys_from_secret_ref_are_validated`：`secret://` 引用解析出的 SP 密钥为 RSA-1024、非 PEM、空证书链各一例 → `SpKeys` 加载失败（经 `domain::credential::validate_keypair_pem`，E-T16-1）。
  - `app::identity::sso::saml_replay_rejected_across_two_instances`：同一响应先后 POST 到两个 `Sso` 实例（共享 Redis）→ 第二次 `Replay`；`kill_client` 断开 Redis 后 → `ReplayCacheUnavailable`（fail closed）。
  - `app::identity::sso::idp_initiated_off_by_default`：无 InResponseTo 的响应 → `UnsolicitedNotAllowed`；开启后成功且仍受重放缓存约束。
  - `app::identity::sso::non_success_status_rejected`。
  - `app::identity::sso::saml_email_trusted_only_when_covered_by_signature`：邮箱位于被签名覆盖的 Assertion 内 -> `VerifiedAssertion.email_verified = Some(true)`，该 provider 上的 JIT 不因邮箱得到 `EmailUntrusted`；映射函数收到的邮箱节点不在签名覆盖的子树内 -> `email_verified = None`，组织级 JIT -> `EmailUntrusted`。
  - `app::identity::sso::saml_org_jit_still_requires_verified_domain`：邮箱已被签名覆盖但域名属于该组织 pending 的域名或其他组织的域名 → `Denied(NotProvisioned)`（Task 22 的域名防线对 SAML 同样生效）。
  - `app::identity::sso::saml_email_in_use_does_not_auto_link`：断言邮箱等于已有用户的邮箱且无身份链接 → `EmailInUse`，不自动链接已有用户。
  - `app::identity::sso::saml_email_normalized_by_domain_function`：断言邮箱大小写与首尾空白不同于库内邮箱 → 经 domain 统一规范化函数后与库内邮箱判定一致（同一个用户的 `EmailInUse`），SAML 路径不自带规范化实现。
  - `app::identity::sso::saml_end_to_end_with_sp_signed_authn_request`：`authn_requests_signed = true`，SP keypair 来自 `SamlSpKeypair` credential；metadata 含两个证书（轮换）。
- [x] **Step 2: 红（R-10）**：`lockf -k /Users/aidenpan/RustroverProjects/litellm/.worktrees/.cargo-compile.lock cargo check --profile release-fast -p litellm-test-suite --tests` → 编译失败（新用例引用的符号尚不存在）；不跑测试。
- [x] **Step 3: 实现**；`cargo vendor` 后核对 `vendor/` 中各 crate 无 Python 文件；`cargo deny check`、`cargo audit`（现版本解析不了 CVSS 4.0 公告时，先升级工具，或按 adr_034 评估报告的静态版本区间对照留证）；`xtask zero-python`、`xtask deps`。
- [x] **Step 4: 绿（本任务唯一一次测试运行，R-10）**。
- [x] **Step 5: Commit**：`feat(identity): pure-rust saml service provider with adr_009 defenses`（正文写明 `bergshamra-dsig`/`uppsala`/`kryptering` 的精确版本、入口条件 Step 0 各项的结果、xmlsec1 交叉验证作业的运行结果；无系统库要求，不再需要合入 track A 前的系统库确认）。

---

### Task 22: 组织 email 域名认领、DNS TXT 验证任务与身份链接管理（§8.21.5、§8.21.12、§8.21.14，D22）

**Files:**
- Create: `crates/infra-http/src/txt.rs`、`crates/app/src/identity/domains.rs`；Modify: `crates/infra-http/src/lib.rs`、`crates/ports/src/identity.rs`（`DnsTxtResolver`、`DomainRepo`、`UserIdentityRepo`）、`crates/infra-postgres/src/identity.rs`、根 `Cargo.toml`（`hickory-resolver`）
- Test: `tests/test_suite/suite/app/identity/domains.rs`

**Interfaces:**
- Consumes: Task 4、8、16、19。
- Produces:
  - `ports::identity::{trait DnsTxtResolver { fn txt(&self, name: &str) -> …Result<Vec<String>, IdpError>; }, trait DomainRepo { claim(audit, org, domain, challenge) -> Result<EmailDomainClaimId, DomainError { AlreadyClaimed, Invalid }>; pending(limit: u32) -> Vec<PendingClaim>; mark_verified(lease_or_audit: VerifyActor, id) /* bump 组织 revision */; mark_checked(lease, id); revoke(audit, id); list(org: Option<OrgId>) }, trait UserIdentityRepo { list(user: Option<UserId>, org: Option<OrgId>) -> Vec<UserIdentityRow>; unlink(audit, id) /* session_epoch + 1；受控通道时 idp_users 计数递减 */; merge(audit, from: UserId, into: UserId) -> Result<MergeReport, MergeError { SameUser, PlatformRole, CrossOrg, Conflict }> /* 一个事务：链接、成员关系（冲突时保留较高角色）、key 归属移交，源用户停用，两者 session_epoch + 1 */ }}`
  - `infra_http::TxtResolver::system() -> Result<TxtResolver, HttpError>`（`hickory-resolver`，超时 5 s）
  - `app::identity::domains::{EmailDomains::{claim(actor, org, domain) -> ClaimInfo { txt_name: "_litellm-verify.<domain>", txt_value: "litellm-verify=<token>" }, verify_now(actor, id), approve(actor, id) /* platform_admin 人工批准 */, revoke(actor, id), list(actor, org)}, DomainClaimVerify<R, D>（"domain_claim_verify"，Every(10 min)，`admin_only = false`）, IdentityLinks::{list, unlink, merge}}`
- [x] **Step 1: 写失败测试**：
  - `app::identity::domains::domain_is_claimable_by_only_one_org`：组织 B 认领 A 已认领（pending 或 verified）的域名 → `AlreadyClaimed`；A 撤销后 B 可认领。
  - `app::identity::domains::manual_approval_by_platform_admin_only`：org_admin 调 `approve` → `Forbidden`；platform_admin → verified、组织 revision +1。
  - `app::identity::domains::verify_job_marks_verified_on_matching_txt`（live：`LITELLM_TEST_DNS_TXT_*`）：以夹具把认领行的 `challenge_token` 设为 `LITELLM_TEST_DNS_TXT_TOKEN` → 任务运行后 verified。
  - `app::identity::domains::verify_job_leaves_pending_without_txt`（live：`LITELLM_TEST_NETWORK`，域名 `example.com`）→ 仍 pending、`last_checked_at` 更新。
  - `app::identity::domains::merge_rules`：两个用户都在本组织且无平台角色 → org_admin 可合并；任一有平台角色 → `PlatformRole`；跨组织 → `Forbidden`；合并后源用户的旧会话 401、链接与 key 归属移交。
  - `app::identity::domains::unlink_invalidates_sessions`。
- [x] **Step 2: 红（R-10）**：`lockf -k /Users/aidenpan/RustroverProjects/litellm/.worktrees/.cargo-compile.lock cargo check --profile release-fast -p litellm-test-suite --tests` → 编译失败（新用例引用的符号尚不存在）；不跑测试。
- [x] **Step 3: 实现**；`xtask sqlx-prepare`。
- [x] **Step 4: 绿（本任务唯一一次测试运行，R-10）**。
- [x] **Step 5: Commit**：`feat(identity): email domain claims with dns verification and identity links`。

---

### Task 23: API 认证：JWT、JWT → key 映射、OAuth2 introspection（§8.21.8，D3、D16）

**Files:**
- Create: `crates/infra-identity/src/introspection.rs`；Modify: `crates/infra-identity/src/jwks.rs`（JWT 验证）、`crates/ports/src/identity.rs`（`JwksSource`、`TokenIntrospector`）、`crates/app/src/identity/api_auth.rs`、`crates/infra-postgres/src/logins.rs`（`principal_for_user_team`、`principal_for_mapping`）
- Test: `tests/test_suite/suite/infra_identity/jwt.rs`、`tests/test_suite/suite/app/identity/api_auth.rs`；Task 1 的 `Realm` 支撑加 `set_access_token_lifespan(Duration)`

**Interfaces:**
- Consumes: Task 6（`jwt::*`）、Task 9′、13（`Gate`）、16（`IdentityDirectory`、`jwt_provider_for`）、19（JIT 规则：`user_id_upsert`）。
- Produces:
  - `ports::identity::{VerifiedJwt { provider: IdentityProviderId, subject: String, claims: serde_json::Map<String, Value>, expires_at: Timestamp }, trait JwksSource { fn verify_jwt(&self, p: &ProviderRow, cfg: &JwtConfig, token: &SecretValue, now: Timestamp) -> …Result<VerifiedJwt, JwtRejection>; }, IntrospectionResult { active: bool, claims: serde_json::Map<String, Value>, exp: Option<Timestamp> }, trait TokenIntrospector { fn introspect(&self, p, cfg: &IntrospectionConfig, client_secret: &SecretValue, token: &SecretValue) -> …Result<IntrospectionResult, IdpError>; }}`
  - `ApiAuthenticator` 新增路径：JWT（`iss` 未命中任何启用 provider → 格式不匹配，进入下一种；命中后 `Gate::runtime(JwtAuth, provider)`：`Block` → `AuthError::LicenseRequired(jwt_auth)`；校验 → 先查 `jwt_key_mappings`（`Gate::runtime(JwtKeyMapping)`）命中 → 以该 key 组装 Principal（`via = Jwt`，`actor = subject`）；否则按 `claim_map` 选 user/team（组织级 provider 的 org 固定为 owner_org，team 必须在作用域内且可用；解析不出按 `unregistered_behavior`）；`roles` 经 `idp_role_mappings`、`scopes` 经映射表转为 key scopes（`admin:*` 需 `allow_admin_scopes` 且受上限链约束）；`user_id_upsert` 视为 JIT（`LimitPoint::JwtUpsert`）；正结果按 `sha256(token)` 缓存到 `min(exp, 60 s)`）；introspection（仅平台级；`Gate::runtime(Oauth2Introspection)`；`active=true`，可选 `client_id`/`aud` 校验；正缓存 `min(exp - now, 60 s)`、负缓存 10 s；端点故障 → `AuthError::Unavailable`（503，fail closed）；`user_field`/`team_field` 只选已存在实体）
  - 端点故障使用 Task 9′ 已交付的 `AuthError::Unavailable`（503，R-3），本任务不新增 `AuthError` 变体
- [x] **Step 1: 写失败测试**（Keycloak，核心组）：
  - `infra_identity::jwt::keycloak_token_verifies_with_jwks`。
  - `infra_identity::jwt::algorithm_confusion_rejected`：以 realm RS256 公钥 PEM 作为 HMAC 密钥签的 HS256 令牌 → `AlgNotAllowed`（在取 key 之前）。
  - `infra_identity::jwt::unknown_kid_refreshes_at_most_once_per_minute`：两次未知 kid 相隔 10 s → JWKS 拉取 1 次（以 Keycloak 访问日志之外的方式断言：`SpanCapture` 中 `jwks.fetch` span 计数）。
  - `infra_identity::jwt::stale_jwks_served_for_one_hour`：realm 设 `accessTokenLifespan = 2h`（R-15，≤ `max_token_lifetime_s`），删除 realm（JWKS 404）后 `Clock` + 59 min 仍可验证缓存 key 签的令牌、+ 61 min → `JwksUnavailable`。
  - `infra_identity::jwt::oversized_jwks_rejected`：（Keycloak realm 生成 51 个 key provider）→ 拒绝并告警。
  - `app::identity::api_auth::jwt_principal_is_keyless_with_team_limits`：`key = None`、`via = Jwt`、team 来自 claim。
  - `app::identity::api_auth::org_provider_cannot_map_other_org_team_or_key`。
  - `app::identity::api_auth::multi_tenant_issuer_requires_tenant_pin`：`tid` claim 不符 → 401。
  - `app::identity::api_auth::jwt_key_mapping_uses_mapped_key_limits`。
  - `app::identity::api_auth::format_match_but_invalid_never_falls_through`：`iss` 命中但签名错 → 401，且未调用 introspection（span 计数 0）。
  - `app::identity::api_auth::unlicensed_jwt_auth_blocks_but_virtual_keys_work`（L-1）。
  - `app::identity::api_auth::introspection_active_and_cache`（Keycloak introspect 端点）：active → Principal；Keycloak 撤销会话后 60 s 内仍命中正缓存、之后 401；端点不可达 → 503。
  - `app::identity::api_auth::introspection_role_field_is_not_trusted`：introspection 结果含 `role=platform_admin` 且未映射 → 无平台角色。
- [x] **Step 2: 红（R-10）**：`lockf -k /Users/aidenpan/RustroverProjects/litellm/.worktrees/.cargo-compile.lock cargo check --profile release-fast -p litellm-test-suite --tests` → 编译失败（新用例引用的符号尚不存在）；不跑测试。
- [x] **Step 3: 实现**；`xtask sqlx-prepare`。
- [x] **Step 4: 绿（本任务唯一一次测试运行，R-10）**。
- [x] **Step 5: Commit**：`feat(identity): jwt, jwt-to-key mapping and oauth2 introspection authentication`。

---

### Task 24: custom auth webhook、custom SSO webhook 与 oauth2-proxy 可信头（§8.21.8，D20）

**Files:**
- Create: `crates/infra-identity/src/webhook.rs`；Modify: `crates/ports/src/identity.rs`（`AuthWebhookClient`、`SsoWebhookClient` 的实现所需类型；`SsoWebhookClient` trait 由 Task 19 定义）、`crates/app/src/identity/{api_auth.rs, login.rs}`
- Test: `tests/test_suite/suite/infra_identity/webhook.rs`、`tests/test_suite/suite/app/identity/api_auth.rs`

**Interfaces:**
- Consumes: Task 6（`webhook::*`）、Task 1（`WebhookPeer`）、Task 9′、16、19。
- Produces:
  - `ports::identity::trait AuthWebhookClient { fn decide(&self, p: &ProviderRow, cfg: &AuthWebhookConfig, hmac: &SecretValue, req: &AuthWebhookRequest, raw_credential: Option<&SecretValue>) -> …Result<AuthWebhookResponse, IdpError>; }`；`infra_identity::webhook::HttpWebhookClient::new(http)`（请求签名、响应签名校验、超时 `timeout_ms`、mTLS 用 `aux_credential_id` 的 `TlsClient`）；`SsoWebhookClient` 实现同一客户端
  - `ApiAuthenticator`：webhook 路径（`mode` 决定位置，D3）：允许结果按 `credential_sha256` 缓存 `min(ttl_seconds, 60 s)`、拒绝缓存 10 s；连续 5 次失败打开熔断 30 s 并写 `identity` outbox 告警；超时或错误 → 503；所选实体不可用 → 401；webhook 的 principal 只能是已存在实体；可信头路径：`ctx.trusted_peer` 且 `identity_headers` 含配置的 user 头 → 以 user（+可选 team）组装 Principal（`via = TrustedHeader`），角色只来自 DB
  - `LoginOrchestrator` 第 3 步：`SsoWebhookClient::enrich`（未授权 `custom_sso_webhook` → `Block`：登录失败 403，§8.17.4 表 C）
- [x] **Step 1: 写失败测试**：
  - `infra_identity::webhook::request_and_response_are_signed`：对端验证请求签名；篡改响应签名 → `IdpError::Token`（拒绝）。
  - `app::identity::api_auth::webhook_selects_existing_entities_only`：返回不存在的 user → 401；返回 `{key_id}` → 该 key 的 Principal。
  - `app::identity::api_auth::webhook_cannot_escalate`（提权回归，§8.21.13）：对端返回含 `role`/`scopes` 字段 → 解析失败 401；返回的 user 有 member 角色时管理调用按 member 授权。
  - `app::identity::api_auth::webhook_timeout_fails_closed`：对端延迟 3 s（timeout 2 s）→ 503；连续 5 次后熔断，告警 1 行。
  - `app::identity::api_auth::webhook_does_not_receive_raw_credential_by_default`：对端收到的请求体无原始凭证、含 `credential_sha256`；`forward_credential=true` 时只多 `Authorization` 头。
  - `app::identity::api_auth::trusted_headers_from_untrusted_peer_are_stripped`（Review Focus 3）：非可信对端带 `X-Forwarded-User` → 头被剥离、按无凭证 401；可信对端 → Principal。
  - `app::identity::api_auth::trusted_header_role_is_never_read`：配置中无法声明角色头（Task 5 已拒），请求带 `X-Forwarded-Groups: platform_admin` 不产生任何角色。
  - `app::identity::login::custom_sso_webhook_only_selects_mapped_groups`：webhook 返回未映射的组 → 无效果；返回 `display_name` → 写入；未授权 → 登录 403。
- [x] **Step 2: 红（R-10）**：`lockf -k /Users/aidenpan/RustroverProjects/litellm/.worktrees/.cargo-compile.lock cargo check --profile release-fast -p litellm-test-suite --tests` → 编译失败（新用例引用的符号尚不存在）；不跑测试。
- [x] **Step 3: 实现**。
- [x] **Step 4: 绿（本任务唯一一次测试运行，R-10）**。
- [x] **Step 5: Commit**：`feat(identity): signed auth and sso webhooks and trusted proxy headers`。

---

### Task 25: 网络控制与路由 ACL（§8.21.9、§8.17.4 `scoped_ip_allowlist`/`key_route_acl`，D4、D44）

**Files:**
- Modify: `crates/app/src/identity/api_auth.rs`、`crates/app/src/identity/local.rs`（登录端点白名单）、`crates/infra-postgres/src/{auth.rs, identity.rs}`（`PrincipalRecord` 读 key 的 `allowed_cidrs`、`allowed_routes`；组织 `allowed_cidrs` 来自 `IdentityDirectory`）、`crates/ports/src/auth.rs`（`KeyRecord` 加两字段）、`crates/app/src/admin/keys.rs`（`NewKey` 加 `allowed_cidrs`、`allowed_routes`，写入经 `Gate::check_write`）、`crates/ports/src/keys.rs`（`NewKey` 与存储行类型加两字段）、`crates/infra-postgres/src/keys.rs`（两处 `INSERT INTO api_keys`；轮换与领取复制 `allowed_cidrs`、`allowed_routes`，R-16）
- Test: `tests/test_suite/suite/app/identity/network.rs`；新增用例 `app::identity::network::rotation_copies_allowlist_and_routes`（轮换后的继任 key 保留两列）

**Interfaces:**
- Consumes: Task 6（`network::*`）、Task 9′、13、16。
- Produces: `ApiAuthenticator` 在认证成功后执行 `network::allowed(ctx.client_ip, CidrLayers { platform, org, key, scim_token: None })`（组织层与 key 层未授权 `scoped_ip_allowlist` 时**照常执行已有配置**，`deny_new_config`）→ `route_allowed(ctx.route, key.allowed_routes)` 与 `admin_route_permitted`；失败 → `AuthError::Forbidden` 并按 P2 `authfail:{ip}` 计数；`KeyRecord { …, allowed_cidrs: Option<Vec<IpNet>>, allowed_routes: Option<Vec<String>> }`；`Keys::create` 的 `NewKey` 增加同名字段；`GatedConfigSource` 实现（组织与 key 的 CIDR、key 路由）
- [x] **Step 1: 写失败测试**：
  - `app::identity::network::layers_are_intersected`：平台 {10/8}、组织 {10.1/16}、key {10.1.2/24}：10.1.2.9 通过；10.1.3.1 → 403；未配置的层不限制。
  - `app::identity::network::existing_scoped_allowlist_keeps_enforcing_without_license`（L-3）：授权移除后已配置的 key 白名单仍拒绝外部 IP；新建 key 带白名单 → `LicenseRequired(scoped_ip_allowlist)`；把白名单收窄 → 允许。
  - `app::identity::network::platform_allowlist_is_core`：无授权也可配置并生效。
  - `app::identity::network::route_acl_and_admin_only_routes`：`allowed_routes = ["/v1/embeddings"]` 的 key 调 `/v1/chat/completions` → 403；`admin_only_routes = ["/v1/fine_tuning/*"]` 下无 `admin:*` scope 的 key → 403。
  - `app::identity::network::login_endpoint_allowlist`：`login_ip_allowlist` 不含来源 → 本地登录 403（计入 `authfail`）。
  - `app::identity::network::denials_count_toward_ip_throttle`。
- [x] **Step 2: 红（R-10）**：`lockf -k /Users/aidenpan/RustroverProjects/litellm/.worktrees/.cargo-compile.lock cargo check --profile release-fast -p litellm-test-suite --tests` → 编译失败（新用例引用的符号尚不存在）；不跑测试。
- [x] **Step 3: 实现**；`xtask sqlx-prepare`。
- [x] **Step 4: 绿（本任务唯一一次测试运行，R-10）**。
- [x] **Step 5: Commit**：`feat(identity): layered ip allowlists and key route acl`。

---

### Task 26: SCIM v2 服务端（§8.21.7、§8.17.9 SCIM 行、§11 SCIM 行，D19、D37、D42、D43）

**Files:**
- Create: `crates/domain/src/identity/scim.rs`、`crates/infra-postgres/src/scim.rs`、`crates/app/src/identity/scim.rs`、`tests/test_suite/fixtures/scim/{rfc7644,okta_docs,entra_docs}/*.json`；Modify: `crates/ports/src/identity.rs`（`ScimRepo`）
- Test: `tests/test_suite/suite/domain/identity.rs`、`tests/test_suite/suite/infra_postgres/scim.rs`、`tests/test_suite/suite/app/identity/scim.rs`

**Interfaces:**
- Consumes: Task 3（`LimitPoint::{ScimProvision, ScimReactivate, ScimBulk, CreateTeamScim}`）、Task 5（`ScimConfig`、mapping）、Task 6、13（`Gate`）、15、16。
- 追加约束（E-T22-1）：SCIM 永不重新激活 `disabled` 的用户（用户合并把源用户置为 `disabled`，与 `scim_deactivated` 不同）；SCIM 推送命中 `scim_external_ids` 时指向的是合并后的目标用户；`active=true` 对 `disabled` 用户返回冲突而非激活。测试：合并后源用户 SCIM `active=true` 被拒，目标用户不受影响，席位计数不变。
- Produces:
  - `domain::identity::scim::{ScimFilter { UserNameEq(String), ExternalIdEq(String), DisplayNameEq(String) }, parse_filter(s: &str) -> Result<ScimFilter, ScimError::InvalidFilter> /* 只支持这三种，属性名大小写不敏感，值为 JSON 字符串 */, PatchOp { op: Add|Remove|Replace, path: Option<String>, value: Option<Value> }, apply_user_patch(current: &ScimUser, ops: &[PatchOp]) -> Result<ScimUserChange, ScimError>, apply_group_patch(current_members: &BTreeSet<UserId>, ops) -> Result<GroupChange { add: BTreeSet<UserId>, remove: BTreeSet<UserId>, display_name: Option<String> }, ScimError>, GuardWindow { buckets: BTreeMap<i64 /*分钟*/, u64> }, guard_admit(w: &mut GuardWindow, now_min: i64, affected: u64, active_managed_users: u64, cfg: &GuardConfig, approved_until: Option<Timestamp>, now: Timestamp) -> GuardDecision { Proceed, Trip { retry_after_s: u64 } } /* 阈值 = max(threshold_min, ceil(threshold_pct × active)) */, destructive_count(change) -> u64 /* 停用 1；移除成员按人数；替换为更小集合按差集人数 */, ScimError { InvalidFilter, InvalidPath, InvalidValue, Mutability, Uniqueness, NoTarget, TooMany } /* scimType 名称照 RFC 7644 §3.12 */}`
  - `ports::identity::trait ScimRepo`：`token_lookup(hash) -> Option<ScimTokenRow { id, provider, expires_at, revoked, allowed_cidrs }>`（并更新 `last_used_at`，节流 60 s）；`create_token(audit, provider, row) -> Result<(), ScimTokenError::TooMany>`（provider 行锁下计数 ≤ 2，D37）、`revoke_token`、`list_tokens`；`create_user`、`replace_user`、`patch_user`、`get_user`、`list_users(filter, start, count)`、`deactivate_user`（status → `scim_deactivated`、key → blocked(`owner_disabled`)、`session_epoch + 1`、计数递减；不删除）；`create_group`（默认建 `managed_by_provider_id` team 或按 `scim_group_links`/`auto_create_team_org_id`；平台级无链接 → 只建 `scim_groups` 行）、`patch_group`、`replace_group`、`get_group`、`list_groups`、`delete_group`（只解除本 provider 授予的成员关系、`teams.scim_detached_at = now`、不删 team 与 key）；每个破坏性写在一个事务中先 `FOR UPDATE scim_change_guard` 行并调用 `guard_admit`；`shadow` 模式的 provider 只计算差异并写审计 `scim.shadow_diff`，不写实体；`approve_guard(audit, provider, until)`、`reset_guard(audit, provider)`、`guard_state(provider)`；全部写事务内执行 `LimitContext`（D41）
  - `app::identity::scim::Scim<…>`：`authenticate(token: &SecretValue, ctx) -> Result<ScimCaller { provider, scope }, ScimHttpError>`（token 格式 → hash 查找 → 过期/吊销 → `allowed_cidrs` 与平台白名单（`scim_token` 层）→ `Gate::runtime(Scim)` 与组织级 `OrgIdp`：`Block` → 403 SCIM 错误、数据不变）；`users_*`、`groups_*`、`service_provider_config()`、`schemas()`、`resource_types()`；token 管理与 guard 管理用例（权限按 Task 4）；`ScimHttpError { status: u16, scim_type: Option<&'static str>, detail: String, retry_after: Option<u64> }`
- [x] **Step 1: 写失败测试**：
  - `domain::identity::scim_filter_and_patch`：RFC 7644 §3.5.2 示例（`fixtures/scim/rfc7644/patch_*.json`）逐个应用的结果；不支持的过滤器（`emails co "x"`）→ `InvalidFilter`。
  - `domain::identity::guard_threshold_and_window`：活跃 300 → 阈值 50；活跃 1000 → 100；15 分钟桶滑出后恢复；`approved_until` 内放行。
  - `app::identity::scim::okta_and_entra_doc_requests_round_trip`：`okta_docs/*.json`、`entra_docs/*.json`（公开文档示例）的创建、查询、PATCH 停用依次成功，响应符合 RFC 7643 资源结构。
  - `app::identity::scim::delete_user_deactivates_without_deleting`：用户行仍在、`status = scim_deactivated`、key blocked、会话 401。
  - `app::identity::scim::deactivation_invalidates_sessions_and_blocks_keys`（Review Focus 5）。
  - `app::identity::scim::delete_group_detaches_without_deleting_team_or_keys`（§11）：team 行、key 状态不变；只移除 `granted_by_provider_id = provider` 的成员关系；`scim_detached_at` 非空。
  - `app::identity::scim::destructive_burst_trips_guard_with_503_and_alert`（§11）：活跃 100 人，连续停用 51 人 → 第 51 个请求 503、`Retry-After`、`identity` outbox `scim_change_guard_tripped` 1 行；之后创建用户（非破坏性）仍 201；`approve_guard` 后继续。
  - `app::identity::scim::empty_member_replace_counts_every_removed_member`（Review Focus 4）：200 人的组 PUT `members: []` → 503，成员不变；shadow provider 同请求 → 200、无实体变化、审计 `scim.shadow_diff`。
  - `app::identity::scim::fifty_concurrent_provisions_take_exactly_one_last_seat`（§11、§8.17.14）：`max_users = 已有 + 1` → 50 个并发 `POST /Users` 恰 1 个 201、49 个 403（`detail = license_limit_exceeded`）、计数 = 上限。
  - `app::identity::scim::unlicensed_scim_returns_403_and_changes_nothing`：403 SCIM 错误体；数据与计数不变（L-2）。
  - `app::identity::scim::token_rules`：只能访问 SCIM（以 SCIM token 调推理 → 401）；第 3 个有效 token → `TooMany`；过期/吊销 → 401；`allowed_cidrs` 不含来源 → 403；明文只在创建响应中出现一次（全表文本检索为 0）。
  - `app::identity::scim::admin_group_promotion_only_via_confirmed_platform_mapping`：组织级 provider 的 `scim_group` 映射到 platform_admin → 写入即被拒；平台级经确认后生效。
  - `app::identity::scim::external_ids_are_idempotent`：同 `externalId` 重复 POST → 409 `uniqueness`。
  - `app::identity::scim::recorded_okta_requests_replay`、`recorded_entra_requests_replay`（live：录制 fixture 存在；`LITELLM_TEST_MODE=record` 时以 Okta/Entra 变量录制）。
- [x] **Step 2: 红（R-10）**：`lockf -k /Users/aidenpan/RustroverProjects/litellm/.worktrees/.cargo-compile.lock cargo check --profile release-fast -p litellm-test-suite --tests` → 编译失败（新用例引用的符号尚不存在）；不跑测试。
- [x] **Step 3: 实现**；`xtask sqlx-prepare`。
- [x] **Step 4: 绿（本任务唯一一次测试运行，R-10）**。
- [x] **Step 5: Commit**：`feat(identity): scim v2 server with change guard, shadow mode and seat limits`。

---

### Task 27: Onboarding 与邀请（§8.23.23、§8.11.1 `invitations`，D21）

**Files:**
- Create: `crates/infra-postgres/src/invitations.rs`、`crates/app/src/identity/onboarding.rs`；Modify: `crates/infra-secrets/src/keyring.rs`（`SubkeyPurpose::Onboarding`，R-4）、`crates/ports/src/{identity.rs, secrets.rs}`
- Test: `tests/test_suite/suite/app/identity/onboarding.rs`

**Interfaces:**
- Consumes: Task 4、15（`LimitPoint::InviteUser`）、16（组织 `auth_policy`）、18（`PasswordHasher`、`Sessions`、策略与 HIBP）。
- Produces:
  - `infra_secrets::SubkeyPurpose::Onboarding`（info = `"litellm-subkey-v1|onboarding"`；派生复用已有 `KeyRing::derive_subkey(&self, kek: &KekId, purpose: SubkeyPurpose) -> Result<Zeroizing<[u8; 32]>, EnvelopeError>`，不新增函数或字节类型，R-4）；`ports::secrets::trait SubkeySource { fn subkeys(&self, purpose: SubkeyPurpose) -> Result<Vec<Zeroizing<[u8; 32]>> /* [active, target?] */, KekError>; }`（app 侧只经该 trait 取 active 与 target KEK 的子密钥）
  - `ports::identity::trait InvitationRepo { create(audit, NewInvitation { id, org, team: Option<TeamId>, email, role, token_sha256, expires_at }, limit: &LimitContext) -> Result<(InvitationId, UserId), _> /* 用户不存在则预建（无密码）并计 users */; get_by_token(sha256) -> Option<InvitationRow>; list(org) ; revoke(audit, id); update(audit, id, expires_at, role); claim(audit, id, user, phc: &str) -> Result<(), ClaimError { AlreadyAccepted, Expired, Revoked }> /* 同事务 accepted_at IS NULL 条件更新、设密码、session_epoch + 1、成员关系 */ }`
  - `app::identity::onboarding::Onboarding<…>`：`invite(actor, org, team, email, role) -> InvitationLink { url: Url /* <public_base_url>/ui/onboarding?invite=<token> */ }`（组织启用 OIDC 且 `sso_enforced` 时改为返回该组织 provider 的 SSO 登录链接）；`get_token(invite_link_token: &SecretValue) -> Result<OnboardingToken { token: SecretValue, login_url: Url, expires_at }, OnboardingError>`（D21 AEAD，15 min）；`claim(token: SecretValue, user_id: UserId, password: SecretValue, ctx) -> Result<IssuedSession, OnboardingError>`（AEAD 解密 → 策略与 HIBP → `claim` → 删除该用户全部 Redis 会话 → 新会话）；`list/revoke/update`
- [x] **Step 1: 写失败测试**：
  - `app::identity::onboarding::invite_get_token_claim_end_to_end`：claim 后可登录；`accepted_at` 非空；该用户旧会话全部失效。
  - `app::identity::onboarding::claim_is_single_use_under_concurrency`：同 token 并发 8 次 claim → 恰 1 成功、其余 `AlreadyAccepted`。
  - `app::identity::onboarding::token_expires_after_fifteen_minutes`（`Clock` + 15 min + 1 s → `Expired`）。
  - `app::identity::onboarding::token_survives_kek_rotation_window`：生成 token 后启动 KEK 轮换（active → target）→ 仍可 claim。
  - `app::identity::onboarding::tampered_or_foreign_token_rejected`：翻转 1 字节 → 拒绝；以另一部署的 KEK 生成 → 拒绝。
  - `app::identity::onboarding::password_policy_and_breach_enforced`。
  - `app::identity::onboarding::team_admin_can_invite_only_into_own_team`；`org_admin` 不能邀请 `org_admin` 以上角色（角色上限）。
  - `app::identity::onboarding::sso_enforced_org_gets_sso_link`。
- [x] **Step 2: 红（R-10）**：`lockf -k /Users/aidenpan/RustroverProjects/litellm/.worktrees/.cargo-compile.lock cargo check --profile release-fast -p litellm-test-suite --tests` → 编译失败（新用例引用的符号尚不存在）；不跑测试。
- [x] **Step 3: 实现**；`xtask sqlx-prepare`。
- [x] **Step 4: 绿（本任务唯一一次测试运行，R-10）**。
- [x] **Step 5: Commit**：`feat(identity): invitations and onboarding claim with kek-derived tokens`。

---

### Task 28: api-http 公共面：客户端 IP、会话 cookie/CSRF、`/auth/v1/*`、`/onboarding/*`、`/scim/v2/*`（§8.21.14 公共端点表、A.2-g24/g25，D1、D4、D12、D30）

**Files:**
- Create: `crates/api-http/src/{session.rs, auth_v1.rs, onboarding.rs, scim.rs}`（`auth.rs`、`client_ip.rs` 已由 Task 9′ 交付，本任务只调用，R-5）；Modify: `crates/api-http/src/lib.rs`、`crates/api-http/Cargo.toml`（`cookie`）
- Test: `tests/test_suite/suite/http_identity/{mod.rs, auth_v1.rs, onboarding.rs, scim.rs}`；Modify: `suite/main.rs`

**Interfaces:**
- Consumes: Task 9′（`RequestContext`、`ApiAuthentication`、`api_http::auth::credentials`、`client_ip::request_context`）、18、20、21、26、27。
- Produces:
  - `api_http::session::{SessionCookies { session: Option<SecretValue>, csrf: Option<SecretValue> }, read_cookies(headers) -> SessionCookies, set_session_cookies(resp, issued: &IssuedSession, cfg: &CookieConfig { secure: bool, domain: Option<String> }), clear_session_cookies(resp, cfg)}`（D12 名称与属性）
  - `api_http::auth_v1::router(state: AuthV1State) -> Router`：`GET /auth/v1/providers`（登录页可展示的启用 provider：id、name、kind，仅 oidc/saml）、`GET /auth/v1/oidc/{provider_id}/login`（302 到 IdP）、`GET /auth/v1/oidc/callback`（成功：Set-Cookie + 302 到 `return_to`；失败：302 到 `/ui/login?error=<code>`，code ∈ `login_failed|license_required`，E-T28-2）、`GET /auth/v1/saml/{provider_id}/login`、`POST /auth/v1/saml/{provider_id}/acs`（成功与失败 303，`application/x-www-form-urlencoded`，`SAMLResponse` 体 ≤ 384 KiB）、`GET /auth/v1/saml/{provider_id}/metadata`（`application/samlmetadata+xml`）、`POST /auth/v1/local/login`（JSON `{email, password, response?}`；200 + Set-Cookie 或 `{code}`；401/429/403）、`POST /auth/v1/local/exchange`、`POST /auth/v1/logout`（删除会话、清 cookie；IdP 配置 `end_session_endpoint` 时 200 `{redirect}`）
  - `api_http::onboarding::router(state)`：`GET /onboarding/get_token?invite_link=`、`POST /onboarding/claim_token`（`{invitation_link, user_id, password}`，对等旧字段名）
  - `api_http::scim::router(state)`：`/scim/v2/{Users,Users/{id},Groups,Groups/{id},Schemas,Schemas/{id},ResourceTypes,ResourceTypes/{id},ServiceProviderConfig}`，`GET /scim/v2` 与 `/scim/v2/` 返回 ServiceProviderConfig 链接；`Content-Type: application/scim+json`；错误体照 RFC 7644 §3.12；503 带 `Retry-After`
- [x] **Step 1: 写失败测试**（in-process `tower::ServiceExt::oneshot`，`ConnectInfo` 注入 peer）：
  - `http_identity::auth_v1::local_login_sets_secure_cookies_and_csrf`：`Set-Cookie` 含 `__Host-litellm_session=…; HttpOnly; Secure; SameSite=Strict; Path=/` 与 `litellm_csrf=…; Secure; SameSite=Strict; Path=/`（无 HttpOnly）。
  - `http_identity::auth_v1::oidc_callback_never_redirects_off_origin`（Review Focus 1）：`return_to=//evil.example` 的流程回调 `Location: /`。
  - `http_identity::auth_v1::oidc_and_saml_full_browser_flows`（Keycloak）：Browser 经 `/auth/v1/oidc/{id}/login` 与 `/auth/v1/saml/{id}/login` 登录，拿到会话 cookie。
  - `http_identity::auth_v1::saml_acs_body_limit`：> 384 KiB → 413。
  - `http_identity::auth_v1::logout_clears_cookies_and_session`。
  - `http_identity::auth_v1::xff_from_trusted_proxy_drives_throttle_key`：经可信 peer 带不同 XFF 的两组失败互不影响。
  - `http_identity::onboarding::legacy_field_names_round_trip`。
  - `http_identity::scim::content_type_errors_and_retry_after`：错误体 `schemas = ["urn:ietf:params:scim:api:messages:2.0:Error"]`、`status` 为字符串；熔断 503 带 `Retry-After`。
  - `http_identity::scim::all_legacy_routes_answer`：A.2-g24 的 19 条 `/scim/v2*` 旧路径（除 placeholders 两条，D29）逐一以正确方法调用得到非 404/405。
- [x] **Step 2: 红（R-10）**：`lockf -k /Users/aidenpan/RustroverProjects/litellm/.worktrees/.cargo-compile.lock cargo check --profile release-fast -p litellm-test-suite --tests` → 编译失败（新用例引用的符号尚不存在）；不跑测试。
- [x] **Step 3: 实现**。
- [x] **Step 4: 绿（本任务唯一一次测试运行，R-10）**。
- [x] **Step 5: Commit**：`feat(api): auth v1, onboarding and scim http surfaces with session cookies`。

---

### Task 29: api-http 管理面：骨架与 P6 资源（§8.11.1、§8.17.15、§8.21.14，D1、D36、D45）

**Files:**
- Create: `crates/api-http/src/admin/{mod.rs, error.rs, extract.rs, bootstrap.rs, license.rs, identity.rs, invitations.rs, me.rs}`（开工门：P3 Task 24 已在 A，R-3）
- Test: `tests/test_suite/suite/http_identity/{admin_license.rs, admin_identity.rs, admin_invitations.rs}`

**Interfaces:**
- Consumes: Task 9′（`ApiAuthentication::authenticate_admin`、`api_http::auth::credentials`）、P3 Task 24（§6.5 映射函数）、13、16、18、22、25、26、27；P2 `IdempotencyRepo`。
- Produces:
  - `admin::extract::AdminCaller`（axum 提取器：`api_http::auth::credentials` 取得凭证 → `ApiAuthentication::authenticate_admin`；否则会话 cookie → `Sessions::authenticate`（不安全方法校验 CSRF）；都没有 → 401）；`admin::extract::IdempotencyKey(Option<String>)`（1–255 字符）；`admin::extract::IfMatch(Option<u64>)`；`admin::extract::Page { cursor: Option<String>, limit: u32 /* 默认 50，上限 200 */ }`
  - `admin::error::AdminError`（`IntoResponse`）：只负责管理面信封 JSON `{"error": {"code", "message", "details"}}`；HTTP 状态码与 `code` **一律调用 P3 Task 24 的 §6.5 单一映射函数**（含 `LicenseRequired → 403 license_required` 带 `details.feature_id`、`CsrfFailed → 403 csrf_failed`、`Unavailable → 503`），P6 不另写状态表（R-3）；管理面特有的 `VersionConflict` 409 与 `IdempotencyMismatch` 422 若不在该函数中，由 P6 加入同一函数（加法），不另建表；错误文本不含任何 secret
  - `admin::router(state: AdminState) -> Router`（P10 在其上 `merge` 其余资源）：`POST /admin/v1/bootstrap`（master key + `{email, password}`）；`GET /admin/v1/license`、`GET /admin/v1/license/entitlements`、`GET /admin/v1/license/gated-configs`、`GET/POST /admin/v1/licenses`、`GET/DELETE /admin/v1/licenses/{id}`、`GET/POST /admin/v1/license-revocations`、`GET /admin/v1/deployment-identity`；§8.21.14 身份资源全表（`identity-providers` CRUD + `test`、`debug-login`、`jwks/refresh`；`role-mappings`、`scim-tokens`（创建只返回一次明文，需幂等键）、`scim-guard`（GET、`approve`、`reset`）、`scim-group-links`；`org-email-domains`（发起、`{domain}/verify`、批准、撤销、列表）；`jwt-key-mappings`；`user-identities`（列表、解除、`merge`）；`platform-settings/auth`（GET、PATCH + If-Match）；`organizations/{id}/auth-policy`（GET、PUT）；`sessions`（列表、`DELETE /{id}`））；`invitations`（create、list、revoke、update）；`GET /admin/v1/me`、`POST /admin/v1/me/password`
  - `identity-providers/{id}/test`：discovery、JWKS、SAML metadata 解析、introspection/webhook 连通（各项 `ok|error:<kind>`）；`debug-login`：只 platform_admin，执行一次 SSO 并返回脱敏 claims（值中 email 保留域名部分、其余字符串只保留长度与前 2 字符）
- [x] **Step 1: 写失败测试**：
  - `http_identity::admin_license::get_license_reports_state`（A.2 `/health/license`）：无授权 → `state = community`；导入后 → `valid`、`features`、`usage`、`t_eval`。
  - `http_identity::admin_license::import_requires_idempotency_key_and_platform_admin`。
  - `http_identity::admin_license::entitlements_visible_to_any_admin_caller_without_licensee`：响应只有 `{feature_id: bool}`，不含 licensee 与 limits。
  - `http_identity::admin_license::gated_configs_lists_p6_sources`：未授权时存在组织白名单与 SAML provider → 两条记录，含收窄或删除入口（`object_kind`、`object_id`）。
  - `http_identity::admin_identity::csrf_required_for_cookie_writes_only`：会话 cookie 的 POST 无 CSRF → 403；Bearer 管理 key 的 POST 无 CSRF → 通过。
  - `http_identity::admin_identity::scim_token_plaintext_only_once`：创建 201 含明文；同幂等键重放 → 409 `secret_already_issued`；列表不含明文。
  - `http_identity::admin_identity::legacy_jwt_mapping_and_sso_settings_parity`：A.2-g24 的 `/jwt/key/mapping/{new,update,delete,info,list}`、`/get/sso_settings`、`/update/sso_settings`、`/add/allowed_ip`、`/delete/allowed_ip`、`/get/allowed_ips`、`/user/password/change`、`/session/logout`、`/sso/readiness`、`/sso/debug/login`、`/sso/debug/callback` 的能力分别经新资源完成（每条一个断言）。
  - `http_identity::admin_identity::version_conflict_is_409`：过期 `If-Match` → 409。
  - `http_identity::admin_invitations::legacy_invitation_routes_parity`：`/invitation/{new,info,update,delete}` 的能力经 `invitations` 资源完成。
  - `http_identity::admin_identity::bootstrap_then_login_then_manage`：master key bootstrap（含密码）→ 本地登录 → 以会话创建平台级 OIDC provider。
- [x] **Step 2: 红（R-10）**：`lockf -k /Users/aidenpan/RustroverProjects/litellm/.worktrees/.cargo-compile.lock cargo check --profile release-fast -p litellm-test-suite --tests` → 编译失败（新用例引用的符号尚不存在）；不跑测试。
- [x] **Step 3: 实现**。
- [x] **Step 4: 绿（本任务唯一一次测试运行，R-10）**。
- [x] **Step 5: Commit**：`feat(api): admin skeleton with license, identity, invitation and session resources`。

---

**E-T28-3（控制方，2026-11-06）**：Task 28 没有交付 E-T21-3 登记的 SCIM 录制回放驱动，核对代码与测试均不存在，P12 Task 40b 依赖它，P12 的 G12 live 债也依赖它。裁定落点为本任务（Task 30）：Task 30 在回归集之前先交付该驱动（`tests/test_suite/support` 下的回放驱动加至少一份录制样本的回放用例，按 E-LIVE-1 在无环境时回放而不是 skip），作为 Task 30 的第一步。"已登录账户接受邀请"路径与邀请创建的每 actor 限流依赖 Task 29 的 `invitations` 资源，落点为 Task 29 完成后的 Task 31 评估，评估结论写入 Task 31 报告。

### Task 30: 门控接线收尾、D-P4 与 L-1 回归集（§8.17.1、§8.17.5、§8.17.14，D24、D25）

**Files:**
- Modify: `crates/app/src/admission/mod.rs`（`admit` 中、同步函数 `priority_scope` 之前 `await gate.runtime(..)`，结果作为参数传入 `priority_scope`；`AdmissionParts` 加 `gate: Gate`，R-6）、P3 Task 26 的 `AdmissionService` 装配点（迁移；开工门：P3 Task 26 已在 A）
- Test: `tests/test_suite/suite/app/license.rs`、`tests/test_suite/suite/app/admission/mod.rs`

**Interfaces:**
- Consumes: Task 13（`Gate`）、P2 准入编排（`priority_reservation` 份额判定）、Task 16–27 的全部门控写入点。
- Produces: `admit` 在调用 `priority_scope(&plan, team, &p.key_admission, &group, licensed: bool)` 前 `await gate.runtime(FeatureId::PriorityReservation, &format!("model_group:{id}"))`，`Skip` → `licensed = false`，`priority_scope` 不执行该 group 的优先级份额（公平份额），其余步骤不变；`Gate` 是非泛型 `Clone` 类型，`AdmissionService` 的泛型参数不变（R-6）
- [x] **Step 1: 写失败测试**：
  - `app::admission::d_p4_unlicensed_priority_reservation_falls_back_to_fair_share`（A.3.3.1 D-P4）：group 配置份额、无授权 → 低优先级 class 的请求不因份额被拒；`license_feature_skipped` 告警每 `(feature, group)` 每小时 1 条、`skipped_total` 递增；有授权 → 份额照常执行（复用 P2 `ptu_and_priority_shares_are_enforced_by_admission` 的数据）。
  - `app::license::gate_matrix_p6_owned_features`（D24）：对 `saml_sso`、`org_idp`、`scim`、`jwt_auth`、`jwt_key_mapping`、`oauth2_introspection`、`custom_sso_webhook`、`scoped_ip_allowlist`、`key_route_acl` 各执行"创建、扩大、收窄、删除"四类真实写入 × {有授权, 无授权} → 无授权时前两类 403 `license_required`、后两类成功，且审计行与 §8.17.12 事件名一致。
  - `app::license::runtime_block_and_skip_responses_and_dedup`：`block_request` 特性（`jwt_auth`）→ 403 `license_required{feature_id}`；`skip_with_alert`（`priority_reservation`）→ 跳过；同一 `(feature, scope)` 一小时内告警 1 条。
  - `app::license::l1_core_capabilities_survive_every_license_state`（§11、§8.17.14）：对 `community`（无授权）、`lapsed`（过期 + 宽限结束）、被吊销、验签失败四种状态，分别验证：virtual key 推理认证与准入成功、平台 OIDC 登录（Keycloak）成功、本地密码登录成功、硬预算拒绝照常 402、`audit_log` 写入照常、credential 解密照常、`/health/ready` 为 ready、`GET /admin/v1/license` 可读。
  - `app::license::license_loss_never_mutates_data`（L-2）：授权失效前后对 users、memberships、api_keys、identity_providers、scim 表做内容摘要，相等。
- [x] **Step 2: 红（R-10）**：`lockf -k /Users/aidenpan/RustroverProjects/litellm/.worktrees/.cargo-compile.lock cargo check --profile release-fast -p litellm-test-suite --tests` → 编译失败（新用例引用的符号尚不存在）；不跑测试。
- [x] **Step 3: 实现**。
- [x] **Step 4: 绿（本任务唯一一次测试运行，R-10）**。
- [x] **Step 5: Commit**：`feat(license): gate priority reservation and pin core invariants under every license state`。

---

### Task 31: 服务端接线：`license_evaluation` 启动步骤、配置段、任务与路由（§8.12 启动顺序、§8.16、§8.21.3，D4、D5、D6、D35）

**Files:**
- Create: `crates/server/src/identity_wiring.rs`；Modify: `crates/server/src/{startup.rs, config.rs}`、`crates/server/Cargo.toml`（`litellm-infra-license`、`litellm-infra-identity`）
- Test: `tests/test_suite/suite/server/p6_wiring.rs`；Modify: `suite/server/mod.rs`（`STARTUP_STEPS` 常量由 10 项改为 11 项，新旧用例共用这一份，R-16）（开工门：P3 Task 26 已在 A）

**Interfaces:**
- Consumes: Task 13、14、16、17、18、20–29；P1/P2 `startup::start`、`Lifecycle::completed`、`JobScheduler::register`、`inbound::apply`。
- Produces:
  - 引导配置新段（`deny_unknown_fields`；错误只报键路径）：`[server.trusted_proxies] cidrs = [], xff_hops = 1`；`[session] cookie_domain = "", secure = true`（`secure = false` 只在 `public_base_url` 为 `http://localhost`/`127.0.0.1` 时允许，否则退出码 2）；`[license] import_file = "", import_secret_ref = ""`（一次性导入：advisory lock 下按内容 sha256 去重，语义同 seed，§8.17.6）；`[identity] login_return_default = "/ui"`
  - 启动步骤：`… backlog_drain → license_evaluation → scheduler → http_listen → ready`；`license_evaluation` = `startup_high_water()` → 可选一次性导入 → `LicenseEvaluator::evaluate_once()`（失败只 WARN 并发布 community，不改变退出码与 ready，L-1）→ 启动评估循环与 `IdentityDirectory::run` 到后台任务集
  - 调度器注册（所有 role）：`license_clock_tick`、`license_state_record`、`license_usage_reconcile`、`domain_claim_verify`
  - 路由：admin role 与 all role 挂载 `auth_v1`、`onboarding`、`scim`、`admin`；data-plane role 不挂载管理面（`/auth/v1/*` 与 `/scim/v2/*` 也只在 admin/all 上，§4.1 角色划分）
- [x] **Step 1: 写失败测试**（`ServerProcess`，需要新构建的 server 二进制）：
  - `server::p6_wiring::startup_steps_include_license_evaluation_in_order`（路线图 Review Focus 第一条）：`startup_step` 日志序列等于 `STARTUP_STEPS`（`bootstrap_config, secrets_kek, postgres, redis, listen, snapshot_load, backlog_drain, license_evaluation, scheduler, http_listen, ready`），不另写第二份列表。
  - `server::p6_wiring::license_failure_only_warns_and_ready_stays_true`：`[license] import_file` 指向签名无效的信封 → 进程启动、`/health/ready` 200、WARN 日志含 `license.rejected`、退出码不变。
  - `server::p6_wiring::one_time_license_import_is_deduplicated`：两个实例以同一文件同时启动 → `licenses` 1 行。
  - `server::p6_wiring::bad_trusted_proxy_config_exits_2`：`xff_hops = 9` → 退出码 2，错误只含 `server.trusted_proxies.xff_hops`。
  - `server::p6_wiring::p6_jobs_are_elected_on_every_role`：`job_runs` 中四个任务有 leader（以 `leader_instance_id` 断言）。
  - `server::p6_wiring::admin_surfaces_absent_on_data_plane`：data-plane 实例 `GET /auth/v1/providers` → 404；admin 实例 → 200。
- [x] **Step 2: 红（R-10）**：`lockf -k … cargo check --profile release-fast -p litellm-test-suite --tests` → 编译失败（新用例引用的符号不存在）；不跑测试。
- [x] **Step 3: 实现**；`lockf -k … cargo build --profile release-fast -p litellm-server`（本任务唯一一次 server 构建，`ServerProcess` 用例需要新二进制）。
- [x] **Step 4: 绿（本任务唯一一次测试运行，R-10）**。
- [x] **Step 5: Commit**：`feat(server): license evaluation startup step, identity config and p6 jobs`。

---

### Task 32: ADR 写入与设计、路线图、附录回写（§14 设计 ADR-030，不编译）

**Files:**
- Create: `docs/adrs/adr_033_offline_license_mechanism.md`（设计 ADR-030：Ed25519 签名的离线授权文件、`FeatureId` 注册表为受控能力唯一清单；Context / Decision / Alternatives（在线校验、共享密钥 HMAC、按能力分散布尔量）/ Consequences，引用 §8.17 与本计划 D2、D5–D9、D32）
- Modify: `docs/superpowers/specs/2026-10-31-rust-rewrite-design.md`：§14"两套编号的对应"加 030 → `adr_033`；§8.17.3（D32 验签顺序）、§8.17.4（D5"随配置快照发布"的实现方式）、§8.17.7（D7 时间读取载体）、§8.17.10 与 §8.16 表（D6 `license_state_record`、D35）、§8.17.11（D8、D9：PKCS#11/`cryptoki`、无测试开关）、§8.17.13（D26 → P8）、§8.21.2（D34 两个 credential 列、新 credential kind）、§8.21.4（D15、D17、D18、D38）、§8.21.7（D42、D43）、§8.21.8（D2 无 key Principal、D3 单一入口、D16）、§8.21.9（D4 算法与 `xff_hops`）、§8.21.10（D11–D14、D30、D40）、§8.21.14（D29、D30、D36）、§8.23.23（D21）、§8.12（新配置段、启动步骤）、§9（P6 新表与新列，含 `scim_groups`、`scim_group_members`、删除 `users.idp_subject`）、§5.2 ports 表（`LicenseVerifier`、`LicenseRepo`、`IdentityRepo`、`LoginRepo`、`ScimRepo`、`DomainRepo`、`UserIdentityRepo`、`InvitationRepo`、`SessionStore`、`FlowStore`、`ReplayGuard`、`LoginThrottle`、`PasswordHasher`、`BreachedPasswords`、`DnsTxtResolver`、`SsoWebhookClient`、`SubkeySource`）；附录 A.2-g24（47 行"已验收"，`/sso/cli/*` 3 行"实现中 → P7"）、A.2-g25（6 行）、A.2-g49 `/health/license`；A.3.3.1 D-P4；A.3.7 状态表（逐项 Rust 实现与用例前缀，MCP idp token exchange/bridge token → P7、agent subject enrollment → P9、CLI 登录 → P7/P11 保持"实现中"）；A.3.8 补授权与 SCIM 告警类型；A.3.12（门控部分已验收，各能力在所属阶段）
- Modify: `docs/superpowers/plans/2026-11-01-rust-rewrite-roadmap.md`：P6 节加"范围调整"（D1、D24、D26、D28、D29）与"live 验收"（D31）；P7 节入口加"OauthGrantsRevoked 执行、`/sso/cli/*`"（D27、D29）；P8 节加"§8.17.13 outbox 延迟列与投递 worker 必须经 `Gate::runtime`"（D26）；P10 节加"在 P6 的 `api-http::admin` 骨架上扩展、`utoipa` 派生、model group `admission` 写入经 `Gate::check_write`"（D1、D25）；ADR 归属表 P6 行填 `adr_033`；后台任务归属 P6 行加 `license_state_record`
- [x] **Step 1:** 写 ADR；逐条回写；本计划"执行期裁定"表中改变设计语义的条目一并回写。E-T21-0 已先行回写设计 §8.21.4、§14、§15 与附录 A.3.7 及路线图 P6 节（adr_034）；本任务写的离线授权 ADR 文件名为 `adr_033_offline_license_mechanism.md`（原 `adr_023` 与 P3 计划预留的 `adr_023` 至 `adr_032` 冲突，故 SAML ADR 为 `adr_034`、本 ADR 为 `adr_033`）。回写按"已落地且已验收"分批进行，进度如下（依赖 Task 28 至 31 的项目在其完成前不得提前回写）。
  - [x] **批 1（Task 20、21、23、27 已验收，已回写设计 §8.21.4、§8.21.5、§8.21.8、§8.23.23 与 A.3.7 三行状态）**：OIDC 自写授权码流程与 JWS 验签（偏离 `openidconnect` 与 `jsonwebtoken`，`jwks.rs` 为 SSOT，E-T20-1）及验签规则；JWKS 缓存 OIDC 与 JWT 共用及冷却语义（每 provider 每 `(provider, jwks_uri)` 60 秒，拉取失败也计入冷却，`MAX_KEYS` 50，OIDC `ttl=max_age` 无过期副本，JWT 10 分钟加 1 小时过期副本）；SAML 措辞（纯 Rust 验签引擎 `BergshamraSamlVerifier`，不再有 samael 与系统库）及防线实现细节（预检顺序与限值、XSW 节点身份取用与多 Assertion 直接拒绝、`ds:Signature` 个数上限 2、V1 不支持 `EncryptedAssertion`、RSA-only 的 SP 密钥与 EC 加载时拒绝、单一时钟偏差常量、拒绝文本 128 字节截断与转义、SP 发起绑定与 IdP 发起默认关闭、证书到期规则）；E-T23-1（回退团队限定在 provider 的 `owner_org`、判决缓存键含方法、provider 与目录 generation）；API JWT 只靠 audience 不校验 `azp`；PS384 与 PS512 在允许表但未实现、fail closed；邀请改为地址制（不预建用户、不占席位、链接只经 `InvitationDelivery` 发往被邀请邮箱、claim 才判定已有账户与计席位，E-T27-2 至 E-T27-4）与 SSO 邀请匹配规则（E-T20-1）；A.3.7 加 SSO、SAML、JWT 三行（状态"实现中"，用例层已验收）。
  - [x] **批 2（Task 28 已验收，已回写设计 §8.21.4、§8.21.5、§8.21.7、§8.21.10、§8.21.14、§8.23.23、A.2-g24、A.2-g25 与 A.3.7 的 OIDC、SAML 两行；E-T28-1、E-T28-2）**：SAML ACS 每 provider 一个 `/auth/v1/saml/{provider_id}/acs`、成功与失败 303；binding cookie 属性（OIDC 为 HttpOnly、Secure、SameSite=Lax、Path 限定、Max-Age 600 秒、流程结束清除；SAML 为 SameSite=None 加 Secure，偏离 E-T21-2(6) 的"同 OIDC（Lax）"，理由与由 `InResponseTo` 绑定及重放防护承担 CSRF 防线已写明）与 `Cache-Control: no-store`；浏览器流错误码只有 `login_failed` 与 `license_required`（`email_in_use`、`throttled` 不输出，E-T20-1(6)）；get_token、claim 与 SCIM 的每源失败节流、SCIM 请求体 1 MiB 上限；凭证失败一律按配置的 `login_throttle` 计数、令牌路由与密码登录同一策略（E-T28-1）；邀请创建路由在 P8 邮件通道前不暴露；route-facing trait 放 `app` 层；会话 cookie 的 HTTP 细节；A.2-g24 的 50 行中 31 行记"实现中"（Task 31 接入 server 后验收）、`/sso/cli/*` 3 行 P7、其余 16 行依赖 Task 29；A.2-g25 的 6 行中 2 行记"实现中"、4 行依赖 Task 29。**批 2 保留项（未交付，不得回写为已完成）**：邀请创建的每 actor 限流（依赖 Task 29 的 `invitations` 资源，审计已由 Task 27 落地）、"已登录账户接受邀请"路径（Task 28 未交付，登记 Task 29 与 Task 31 评估落点）、E-T21-3 的"SCIM 录制回放驱动"（Task 28 未交付，代码中没有，登记 Task 32 收尾前补做，P12 Task 40b 依赖）。
  - [x] **批 3（Task 29、30、31 已验收，已回写）**：§8.21.2（D34 两个 credential 列与新 credential kind）、§8.21.14 管理资源（D29、D30、D36）、A.2-g49 `/health/license`、A.3.3.1 D-P4、A.3.12 门控部分；§8.12（新配置段、启动步骤）、§8.16 表与 `license_state_record`（D6、D35）；E-T21-5 登记的接线（`check_idp_metadata` 接入 provider 写入路径、`SamlCredentials` 生产实现经 `SpKeypair::validated`）落地后把设计 §8.21.4 证书到期一条改写为"已接线"；`Onboarding`、`KeyRingSubkeys`、`OidcCredentials`、`RedisFlowStore`、`OpenIdClient` 接线及邀请创建路由在 P8 邮件通道前不暴露的验收；批 2 保留项（邀请创建的每 actor 限流、"已登录账户接受邀请"路径、E-T21-3 的 SCIM 录制回放驱动）落地后回写；A.2-g24 的 16 行与 A.2-g25 的 4 行随 Task 29 回写，A.2-g24 与 A.2-g25 的"实现中"在 Task 31 接入 server 后改"已验收"；`ConfiguredThrottle` 以 `RedisLoginThrottle` 与目录接线（E-T28-1）。
  - **批 3 回写结果**：设计 §8.21.2（D34 两个 credential 列与新 kind、`validate_keypair_pem`）、§8.21.4（证书到期改写为已接线，E-T21-5(1)(2)）、§8.21.13（SCIM 录制回放驱动已交付，E-T30-5）、§8.21.14（管理面实现状态：骨架约定、已落地资源、域名认领按认领记录 id 寻址、`/health/license` 由 `GET /admin/v1/license` 承接、SCIM token 轮换与组链接、诊断端点、错误映射收敛 E-T30-6、`AuthHeaderNames` 与各接线、邀请创建路由不暴露）、§8.23.23（邀请创建路由与限流、已登录账户接受邀请的限制）、§8.12（启动步骤共 11 步与四个配置段）、§8.16（`license_state_record` 与 `admin_only` 取值）、A.2-g24（47 行已验收）、A.2-g25（5 行已验收，`/invitation/new` 保持"实现中"）、A.2-g49（已验收）、A.3.3.1 D-P4（已验收，E-T30-1）、A.3.7（master key、OIDC、SAML、JWT 行更新，新增 SCIM、本地账户与会话、webhook 与可信头三行）、A.3.12（门控部分状态，E-T30-4）；E-T32-1 记录回写中的裁定。**批 3 保留项（未交付，不得回写为已完成）**：已登录账户接受邀请与邀请创建的每 actor 限流（落点 P8 邮件通道，已写入设计 §8.23.23、§8.21.14 与路线图 P8）、`AdminAuth` 构造请求上下文时没有身份头与 webhook 头名称（可信头与 webhook 认证只在推理路径生效，登记给 Task 33 审计与 P10，已写入设计 §8.21.14、A.3.7 与路线图 P10）、`scoped_ip_allowlist` 与 `key_route_acl` 的授权矩阵只有创建一个写入点（登记给 P10，已写入设计 §8.21.14、A.3.12 与路线图 P10）。 **[收尾核对 2026-12-05]**：上列批 3 保留项中，邀请创建的每 actor 限流已交付（用例 `app::identity::onboarding::invitations_are_rate_limited_per_actor`），`AdminAuth` 已带身份头名称（`crates/api-http/src/admin/extract.rs` 的 `with_header_names`，`AuthHeaderNames`）；不再是未交付项。
  - [x] **批 4（授权块，Task 10 至 15 已验收，已回写）**：`adr_033_offline_license_mechanism.md`；§14 两套编号 030 -> `adr_033`；§8.17.3（D32 验签顺序）、§8.17.4（D5）、§8.17.7（D7）、§8.17.10、§8.17.11（D8、D9）、§8.17.13（D26 -> P8）；§9（P6 新表与新列）；§5.2 ports 表；E-T10-1、E-T11-1、E-T12-1、E-T15-1、E-T16-1 等裁定；A.3.8 授权与 SCIM 告警类型；路线图 P6、P7、P8、P10 各节、ADR 归属表与后台任务归属表（D1、D24 至 D28、D31、D41）。
  - **批 4 回写结果**：`docs/adrs/adr_033_offline_license_mechanism.md` 已写入（编号确认前 `docs/adrs` 下不存在 `adr_033`）；设计 §14 两套编号与 "P6 已写入的正式 ADR" 段、§8.17.3（D32 验签顺序与半开签发窗口）、§8.17.4（D5 发布方式）、§8.17.6 至 §8.17.13（D6、D7、D8、D9、D26、D41、E-T7-1、E-T10-1、E-T11-1、E-T12-1、E-T13-1、E-T13-2、E-T14-1、E-T15-1）、§8.17.15（`GatedConfigSource` 来源）、§9（P6 表与新列、`event_outbox` 不含 `feature_id`、Redis 键族）、§6.1（删除 `idp_subject`）、§5.2 ports 表、A.3.8（实际产生的授权类告警）；路线图 P6、P7、P8、P10 各节、ADR 归属表与后台任务归属表。E-T16-1 已由批 3 的 §8.21.2 与 §8.21.4 承接。
- [x] **Step 2:** 自查：设计正文与本计划 D 表、对照表三者一致（逐条列出核对结果于提交正文）。
- [x] **Step 3: Commit**：`docs(spec): write back p6 decisions, adr_033 and appendix status`（批 3、批 4 合并为一次提交）。

---

### Task 33: 阶段收尾验证

**Files:** 无新增；只在验证失败时修改相应源文件（提交正文说明原因）。

- [ ] **Step 1: 格式与静态检查**：`lockf -k … cargo fmt --all -- --check && lockf -k … cargo clippy --profile release-fast --workspace --all-targets -- -D warnings` → 退出码 0（报错一次读完、统一修复后只再跑一次）。
- [ ] **Step 2: SQL 离线元数据**：`… cargo run --profile release-fast -p xtask -- sqlx-prepare --check` → 0。
- [ ] **Step 3: 全量构建**：`… cargo build --profile release-fast --all-features` → 无 warning。
- [ ] **Step 4: 全量测试（核心退出）**：负载 < 30 时 `… cargo test --profile release-fast --test test_suite` → 全部 passed、0 failed；`dist/test_suite/skipped.tsv` 只含 live 组（Okta/Entra/DNS/PKCS#11/HIBP 与 P1/P2 遗留 live 组），**不得含 Keycloak 组**（D31），逐条列入提交正文。
- [ ] **Step 5: 覆盖率**：`… cargo llvm-cov --profile release-fast -p litellm-test-suite --test test_suite --summary-only`：`crates/domain/src` 100%（含 `license/`、`identity/`）；`crates/app/src/license`、`crates/app/src/identity` 100%（关键业务模块：授权与身份）；`crates/app/src` 其余 ≥ 90%。
- [ ] **Step 6: 门禁**：`xtask zero-python`、`xtask deps`、`xtask license-keys --check` 均退出码 0；D3 单一入口由 Step 4 全量测试中的 `xtask::single_api_authenticator::only_api_auth_calls_the_virtual_key_authenticator`（Task 9′，扫描 `crates/api-http/src` 与 `crates/app/src`，含 P3 的 `crates/app/src/inference`）证明，不使用裸 grep（R-9）。
- [ ] **Step 7: live 验收（D31）**：环境到位时 `LITELLM_TEST_MODE=release … cargo test --profile release-fast --test test_suite -- app::identity::scim::recorded app::identity::sso::entra app::identity::domains::verify_job xtask::license::pkcs11 app::identity::local::hibp` → passed；否则保持"实现中"并在提交正文列出缺失变量。
- [ ] **Step 8: Commit（仅当 Step 1–7 引起修改时）**：`chore(p6): fix findings from p6 gate run`（正文写明本任务的全量编译次数）；随后按并行协议第 6 条整体合入 track A。
- **Step 6 依赖公告回写（[用户裁定 2026-12-06：ruling 75]，车道 config-deps，2026-12-06）**：`cargo deny check advisories` 的失败项处理如下，复审日期统一为 2027-01-15（cutover 2027-01-29 之前）。① hickory-resolver 升到 0.26.4（稳定版；RUSTSEC-2026-0118 对 >= 0.26.0-beta.1 不受影响，RUSTSEC-2026-0119 在 >= 0.26.1 修复）；0.26 在 Apple 目标上不再提供 `parse_resolv_conf`，K8s 发现改由 `resolv-conf` crate 自行读取 `resolv.conf`（`infra-http/src/k8s.rs::resolver_config`），TXT 解析改读 `Lookup::answers()` 中的 `RData::TXT`。② `im` 及其传递依赖 `bitmaps`、`sized-chunks` 的公告（RUSTSEC-2026-0248、2023-0126、2026-0247、2026-0251、2026-0255）按 deny.toml 写明的理由暂时忽略，替换见 Task 34。③ RUSTSEC-2023-0071（Marvin）续期：公告已标 rsa >= 0.10.0 修复且 0.10.0 已发布，但 bergshamra-keys 与 sqlx-mysql 仍带 rsa 0.9.10、kryptering 0.7.0 钉 0.10.0-rc.19，换版本不由我们完成；复审时发现 `util/jws.rs::sign_compact` 的 RS256 走未盲化的 `Signer::try_sign`，已改为 `RandomizedSigner::try_sign_with_rng`。待 bergshamra 跟进 kryptering 0.8 后把 util、infra-identity、infra-cloud-auth、test-suite 升到 rsa 0.10。④ RUSTSEC-2026-0387（crypto-bigint 0.5.5）续期：p256 0.14.0 已是稳定版，剩余暴露由我们升级 util、infra-cloud-auth、test-suite 的 p256 0.13 到 0.14 消除（rand_core 0.10 栈），在此之前保留豁免。③④ 的升级是后续任务，不在本车道内。Cargo.lock 由协调方在编译槽刷新。

### Task 34: 以 `imbl` 替换 `im`（配置快照的组织映射）

**来源：** [用户裁定 2026-12-06：ruling 75]；deny.toml 中 RUSTSEC-2026-0248、2023-0126、2026-0247、2026-0251、2026-0255 的忽略项以本任务为退出条件。

**Files:** Modify: 根 `Cargo.toml`（`im = "15.1"` 换成 `imbl` 当日最新稳定版）、`crates/app/Cargo.toml`、`crates/app/src/config/snapshot.rs`（`orgs`、`org_catalogs`）、`crates/app/src/config/reloader.rs`（`OrgCatalogs` 与组织映射的构建）、`deny.toml`（删除上述五条忽略）。

- [x] **Step 1:** 用 `imbl::HashMap` 原样替换 `im::HashMap`（只用到 HashMap，无 OrdSet、OrdMap、Vector），确认 `imbl` 及其传递依赖（`imbl-sized-chunks`、`bitmaps` 的替代）在 advisory-db 中无公告。
  - 车道 imbl-swap 回写（2026-12-06，只写代码，未运行 cargo）：根 `Cargo.toml` 改为 `imbl = "7.0.2"`（crates.io API 2026-12-06 读取：max_stable_version = newest_version = 7.0.2，发布于 2026-09-09，未撤回，rust_version 1.85，低于工作区 1.98）；`crates/app/Cargo.toml` 改为 `imbl.workspace = true`；`snapshot.rs` 的 `orgs`、`org_catalogs` 与 `reloader.rs` 的组织映射构建、`OrgCatalogs` 改为 `imbl::HashMap`（`imbl::HashMap<K, V>` 是 `GenericHashMap<K, V, RandomState, DefaultSharedPtr>` 的别名，用到的 `new`、`get`、`insert`、`remove`、`values`、`clone`、`collect` 均在）。imbl 7.0.2 的普通依赖：archery ^1.2.1、equivalent ^1.0.2、imbl-sized-chunks ^0.2.0、rand_core ^0.9、rand_xoshiro ^0.7、wide ^0.7；不再依赖 `bitmaps` 与 `sized-chunks`。公告核对（rustsec.org，2026-12-06）：imbl、archery、wide、safe_arch 无公告页；imbl-sized-chunks 有 RUSTSEC-2026-0292（`Chunk`/`InlineArray` 删除方法在元素 Drop panic 时二次释放），受影响 < 0.2.0、0.2.0 修复，imbl 7.0.2 要求 ^0.2.0，因此不受影响。许可证：imbl MPL-2.0+、archery MIT、wide 与 safe_arch Zlib OR Apache-2.0 OR MIT，均在 deny.toml 允许列表内。`deny.toml` 已删除五条 im 系忽略项。Cargo.lock 由协调方在编译槽刷新（会新增 imbl、imbl-sized-chunks、archery、wide、safe_arch、rand_xoshiro 0.7，移除仅由 im 引入的 im、bitmaps、sized-chunks、rand_xoshiro 0.6.0；equivalent、rand_core 0.9.5、bytemuck 已在锁文件中）。
- [ ] **Step 2:** 现有快照与重载用例不改即通过：`cargo test --release --test test_suite app::config`；`cargo deny check advisories` 在删掉五条忽略后退出码 0。
- [ ] **Step 3: Commit**：`chore(deps): replace im with imbl for the config snapshot maps`。

### Task 35: 移除预发布 `rsa 0.10.0-rc.19`（bergshamra 跟进 kryptering 0.8 之后）

**来源：** [协调方按推荐裁定 2026-12-06：ruling 109]（re-audit 2026-12-06b N8 / C4）；adr_034 "2026-12-06 预发布依赖的限期例外"段；deny.toml `[bans].skip` 的 `rsa@0.10.0-rc.19` 与 `crypto-bigint@0.7.10` 两条以本任务为退出条件。复审日期 2027-01-15。

**前置条件：** bergshamra 发布依赖 `kryptering 0.8`（rsa ^0.10，正式版 0.10.0 已于 2026-11-08 发布）的正式版。复审日仍未发布时，不在本任务内自行改 vendor 副本：按 adr_034 的替代路径另写 ADR，或由用户在否决例外时决定更换 SAML XML 签名引擎。

**Files:** Modify: 根 `Cargo.toml`（`bergshamra-*` 精确版本）、vendor 目录（重新 `cargo vendor`）、`deny.toml`（删除上述两条 skip；rsa 统一到 0.10 后同时删除 RUSTSEC-2023-0071 的忽略项）、`crates/util`、`crates/infra-identity`、`crates/infra-cloud-auth` 与 `tests/test_suite` 的 `Cargo.toml`（rsa 0.9 升 0.10，按 Task 33 Step 6 依赖公告回写 ③）、`docs/adrs/adr_034_saml_pure_rust_xml_signature.md`（记录移除）。

- [ ] **Step 1:** 在复审日（2027-01-15）或更早核对 crates.io：bergshamra 是否已发布依赖 kryptering 0.8 的版本；未发布则只在 adr_034 记录复审结果与下一复审日，本任务保持未开始。
- [ ] **Step 2:** 已发布时升级 bergshamra 并重新 vendor，确认 `Cargo.lock` 中不再有任何预发布版本（`rsa`、`crypto-bigint` 等），rsa 只剩 0.10 正式版。
- [ ] **Step 3:** 现有 SAML 验签与 JWS 用例不改即通过：`cargo test --release --test test_suite -- app::identity::sso infra_identity::saml util::jws`；`cargo deny check bans advisories` 在删掉两条 skip 与 RUSTSEC-2023-0071 忽略后退出码 0。
- [ ] **Step 4: Commit**：`chore(deps): drop the pre-release rsa pinned through kryptering 0.7`。

---
## 设计 ↔ 计划对照表

正向（设计条目 → 本计划任务）。只列 P6 负责的部分；同一条目的其余部分按路线图归属其他阶段（"其他阶段"列注明）。

| 设计条目 | P6 负责的内容 | 任务 | 其他阶段 |
|---|---|---|---|
| §2.4 不读取 `enterprise/` | 授权、SSO、SCIM 全部按设计行为规范实现；R2 结论只用文件名 | Global Constraints、0 | — |
| §3 约束 | release-fast（**[收尾核对 2026-12-05]** profile 口径以设计 §3 按用户裁定 2026-12-05 第 55 条改写后的文字为准）、唯一测试入口、DDL SSOT、`query!`、lints、无测试开关 | Global Constraints、7、8、33 | — |
| §5.1 crate 清单（`infra-identity`、`infra-license`、`license-signer`） | 三个新 crate；`KeyPurpose` 在 domain（R-1）；`vendor/` 排除出 workspace（R-11） | 10、11、18、20、21 | `test-support` 不需要（D7） |
| §5.2 依赖白名单与 ports 表 | 新 ports 与依赖边；`xtask deps` | 10、11、16–27、32（批 4）、33 | 设计 §5.2 已回写 P6 ports 与实现位置（批 4） |
| §6.2 RBAC + §8.21.12 扩展 | 身份、会话、邀请、授权资源的角色判定；`Caller::External`（无 key 外部调用方，R-7） | 9′、4 | §8.10.7 MCP 扩展 P7；§8.11 完整表 P10 |
| §8.1 管理 UI 登录方式（本地密码、OIDC、SAML） | 本地登录、OIDC、SAML、服务端会话 | 18、20、21、28 | CLI OAuth 登录 P7/P11 |
| §8.1 CSRF（双提交 + SameSite=Strict） | D12 | 18、28、29 | — |
| §8.1 bootstrap 与 break-glass | bootstrap HTTP + 初始密码（D40） | 18、29 | — |
| §8.1 无效 key 防护的来源 IP | 可信代理解析接入 `source_ip`（P2 D35 遗留） | 9′、28 | — |
| §8.11.1 `bootstrap`、`me`（GET、password、sessions）、`/auth/v1/*`、身份资源、`invitations` | HTTP 与用例 | 18、22、27、28、29 | `me/playground-keys`、`me/provider-connections`、`me/mcp-servers` P10；`oauth-clients` 与授权服务器端点 P7 |
| §8.11 约定（JSON、游标分页、If-Match、幂等） | `api-http::admin` 骨架（D1） | 29 | 其余资源与 `utoipa` P10 |
| §8.12 启动顺序插入 `LicenseEvaluation` | `license_evaluation` 步骤，失败只告警；`STARTUP_STEPS` 单一常量（R-16） | 31、32（批 3） | 设计 §8.12 已回写启动步骤（共 11 步） |
| §8.12 引导配置（`public_base_url`、可信代理、cookie、授权一次性导入） | `[server.trusted_proxies]`、`[session]`、`[license]`、`[identity]` | 31、32（批 3） | 设计 §8.12 已回写 `[server.trusted_proxies]`、`[session]`、`[license]`、`[identity]` |
| §8.16 P6 任务行（授权时钟、授权计数对账、域名认领验证、`license_evaluate` 本地循环） | 四个选主任务 + 本地循环（D6、D35） | 14、22、31、32（批 3） | 设计 §8.16 已回写 `license_state_record` 与 `admin_only` 取值（`license_usage_reconcile` 为 true，E-T14-1） |
| §8.17 前言（只做离线校验、不回连、不实现计量回传） | 无任何出站授权调用 | 10、13 | — |
| §8.17.1 不变量 L-1…L-6 | L-1/L-2 回归集；L-3 已有配置照常执行；L-4 收窄恒允许；L-5 同一时间源与 60 s 周期；L-6 发布镜像只有验签公钥 | 2、13、25、30、11 | L-6 的镜像扫描 P11 |
| §8.17.2 冻结核心清单 | 核心能力不经 `Gate`（平台 OIDC、本地登录、平台 IP 白名单、oauth2-proxy、custom auth webhook、授权状态查看） | 16、18、20、24、25、29、30 | 其余核心项随所属阶段 |
| §8.17.3 授权文件格式与校验步骤 | 信封、payload、`verify_strict`、`crit`、`install_id`（D32 顺序） | 3、10、32（批 4） | 设计 §8.17.3 已回写 D32 顺序与半开签发窗口 |
| §8.17.4 `FeatureId` 注册表、`entitled`、`classify_write` | 42 个 id、behavior、依赖、作用域、位集 | 2、32（批 4） | 各特性写入与运行时接线在所属阶段（D28）；D5 的发布方式已回写 §8.17.4 |
| §8.17.4 表 A/B 归类 | 只作为注册表与核心清单的依据 | 2 | — |
| §8.17.5 三种 behavior 语义 | `Gate::check_write`/`runtime`，403 `license_required`，告警去重与计数 | 13、30 | P3 协议映射需为 `LicenseRequired` 给出 403 |
| §8.17.6 存储与分发 | `licenses`、导入/软删除、一次性导入、global revision、生效选择 | 3、7、12、13、31、32（批 4） | E-T7-1 ②、E-T13-1、E-T13-2 已回写 §8.17.6 |
| §8.17.7 时间源与回拨 | `clock_reading`、高水位任务、回拨检测、启动交叉校验（D7） | 3、12、14、31、32（批 4） | D7 载体与 `job_runs` 围栏已回写 §8.17.7 |
| §8.17.8 吊销 | SRL 信封、sequence 单调、`min_srl_sequence`、无宽限；key 泄露靠 `revoked_key_ids` | 3、10、12、13、32（批 4） | SRL 序号规则已回写 §8.17.8 |
| §8.17.9 limits 与执行点 | 计数器、执行点表、over_limit、对账 | 3、15、19、23、26、14、32（批 4） | auto router 执行点 P9；E-T12-1、E-T15-1 已回写 §8.17.9 |
| §8.17.10 状态机与宽限 | P0 纯函数 + 评估器 + `license_state_record`（D6） | 13、14、32（批 4） | `license_state_record` 已回写 §8.17.10 |
| §8.17.11 签名密钥 | 内嵌公钥、签发窗口、PKCS#11 签发、CI 三项检查（D8、D9） | 10、11、32（批 4）、33 | 镜像符号扫描 P11；D8、D9、E-T10-1、E-T11-1 已回写 §8.17.11；PKCS#11 live 路径待用户提供 token |
| §8.17.12 审计与可观测 | 全部 `license.*` 审计事件、进程内计数、告警 outbox（D33） | 12–15、30、32（批 4） | Prometheus 导出 P8；告警类型已回写 A.3.8 |
| §8.17.13 受控集成 outbox | `entitled` 与 `Gate::runtime` | 13、32（批 4） | 延迟列与投递 worker P8（D26），已回写 §8.17.13 与 §9 |
| §8.17.14 测试要点 | 签名、状态机、回拨、吊销、limits 争抢、behavior 矩阵、L-1、outbox | 3、10、13、14、15、26、30 | outbox 补投 P8 |
| §8.17.15 管理 API | 全部 8 个端点 | 29、32（批 3） | `GatedConfigSource` 来源注册已回写 §8.17.15 |
| §8.21 前言（外部断言不能直接携带权限） | 角色只经映射；webhook/introspection/可信头/SCIM 提权回归 | 5、19、23、24、26 | — |
| §8.21.1 旧能力盘点 | 作为 A.2 对等核对依据 | 28、29、32 | — |
| §8.21.2 IdentityProvider 与作用域 | kind × 作用域、FeatureId、组织级硬约束①–④、credential 引用（D34） ；`credential_kind` CHECK 并集（R-2） | 5、8、16、20、32（批 3） | D34 两个 credential 列、新 `credential_kind` 与 `validate_keypair_pem` 已回写 §8.21.2 |
| §8.21.3 配置单一事实来源 | 引导配置 vs DB；旧环境变量一律不读 | 16、31 | — |
| §8.21.4 OIDC | PKCE、state/nonce、ID token 校验、email 可信度、模板、Graph 组超额 | 5、20 | — |
| §8.21.4 OIDC 实现期回写（自写授权码流程与 JWS 验签、`jwks.rs` 为 SSOT、验签规则、JWKS 缓存与 API JWT 共用及冷却语义、SSO 邀请匹配规则；E-T20-1、E-T23-1） | 设计已回写 §8.21.4；`jwks_cache.rs` 与 `jwks.rs` 的分工；`claim_map.subject` 白名单 | 20、23、32（批 1） | 是否换用 `jsonwebtoken` 在 Task 33 前评估；binding cookie 属性随 Task 28（批 2） |
| §8.21.4 SAML 库选择（adr_034 取代 adr_009 的 samael 决定）与 adr_009 十项防线（沿用） | `BergshamraSamlVerifier` 包装、库不安全默认值逐条收紧并成测试、攻击套件、SP metadata、AuthnRequest 签名与双证书；包装层以 `SamlExpectations.now` 判定时间窗（R-12） | 21（Task 0 已按旧 samael 路线执行，E-T0-2 仅作历史记录） | 镜像 CVE 扫描 P11（无系统 C 库，只覆盖 Rust 依赖） |
| §8.21.4 加密断言：V1 不支持（已知缺口，设计附录 A.3.7 登记） | `SamlRejection::EncryptedAssertionUnsupported`；用例 `encrypted_assertion_is_rejected_without_decrypting` | 21 | provider 配置页提示文案属管理 UI 所在阶段（P6 只提供拒绝错误信息） |
| §8.21.4 SAML 邮箱信任（邮箱来自签名覆盖的 Assertion 节点才为 `Some(true)`，E-T21-0b；组织级 JIT 域名、`EmailInUse`、规范化三道防线不变）与断言有效期 ≤ 7 天（等于 Task 17 重放窗口） | Task 21 Interfaces；用例 `saml_email_trusted_only_when_covered_by_signature`、`saml_org_jit_still_requires_verified_domain`、`saml_email_in_use_does_not_auto_link`、`saml_email_normalized_by_domain_function`、`assertion_lifetime_over_replay_window_rejected` | 21 | — |
| adr_034 入口条件（musl 与 aarch64-linux 构建、xmlsec1 交叉验证作业、ADFS SHA-384/512 样本、其余候选库攻击样本） | Task 21 Step 0 | 21 | — |
| E-T16-1：`secret://` SP 密钥加载时再调 `validate_keypair_pem` | Task 21 `SpKeys` 加载；用例 `sp_keys_from_secret_ref_are_validated` | 21 | — |
| §8.21.4 SAML 实现期回写（预检顺序与限值、多 Assertion 直接拒绝、`ds:Signature` 上限 2、单一时钟偏差常量、拒绝文本截断转义、SP 发起绑定、SP 密钥 RSA-only、证书到期规则；E-T21-2、E-T21-4、E-T21-5） | 设计已回写 §8.21.4；证书到期的"写入时拒绝"接线登记 Task 31 | 21、32（批 1、批 3） | `check_idp_metadata` 已接入 provider 写入路径并回写 §8.21.4（批 3，E-T21-5(1)(2)）；binding cookie 已于 Task 28 落地并回写（批 2，E-T28-2：SAML 为 SameSite=None） |
| §8.21.4 回调后处理 1–6 | `resolve_login` 编排 | 5、19、24 | — |
| §8.21.5 JIT、域名认领、邀请链接、账户合并 | 平台/组织 JIT、DNS TXT 任务、人工批准、`user-identities/merge` | 5、19、22、27 | — |
| §8.21.6 角色映射与上限 | 上限链、写入与评估双重校验、sync/jit_only、最后 platform_admin 保护 | 5、16、19 | — |
| §8.21.7 SCIM v2 | 路由、token、作用域、Group↔team、停用而非删除、熔断、影子模式、403、限额、externalId、过滤器子集 | 8、26、28、30、32（批 2、批 3） | HTTP 路由层已回写 §8.21.7（E-T28-1、E-T28-2）；录制回放驱动（E-T21-3、E-T28-3）已于 Task 30 交付（E-T30-5）并回写 §8.21.13；`scim-tokens` 的 `rotate` 与 `scim-group-links` 已回写 §8.21.14 |
| §8.21.8 JWT、JWT→key、OAuth2、可信头、认证 webhook、custom SSO webhook | 认证链单一入口（D3）、无 key Principal（D2） | 9′、23、24 | MCP 入站复用 P7；P3 推理入口经 `ApiAuthentication`（R-8） |
| §8.21.8 实现期回写（回退团队限定在 provider 的 `owner_org`、判决缓存键含方法、provider 与目录 generation、API JWT 不校验 `azp`、PS384 与 PS512 未实现 fail closed、scopes 与 key 映射细节；E-T23-1） | 设计已回写 §8.21.8；回归用例见 E-T23-1 | 23、32（批 1） | 接入 server Task 31 |
| §8.21.9 IP 白名单与可信代理 | `client_ip`（D4）、四层交集、登录端点白名单 | 9′、25、28 | HTTP 部分（登录端点白名单与 `client_ip` 在公共面的使用）随 Task 28 落地，设计 §8.21.9 正文无需改动，核对无偏差 |
| §8.21.10 本地账户、登录安全、会话、break-glass | argon2id、密码策略、HIBP、限流、会话、组织 `auth_policy`、登出 | 6、17、18、28、32（批 2） | CLI 登录 P7/P11；会话 cookie 与限流的 HTTP 部分已回写 §8.21.10（E-T28-1） |
| §8.21.11 MCP 身份流程 | — | — | P7 |
| §8.21.12 RBAC 补充 | 逐格 | 4 | — |
| §8.21.13 测试要点 | Keycloak OIDC/SAML、SCIM 录制、JWT、提权回归、限流与会话 | 18、20、21、23–26、30、32（批 3） | CLI 轮询 secret P7/P11；SCIM 录制回放驱动已交付并回写（E-T30-5） |
| §8.21.14 管理 API 与公共认证端点 | 全部资源与端点 | 28、29、30、31、32（批 2、批 3） | 公共端点表（批 2）与管理资源实现状态（批 3：域名认领按认领记录 id 寻址、诊断端点、错误映射收敛、装配、未交付项）已回写；`/authorize`、`/token`、device code 等 P7 |
| §8.23.23 Onboarding | 邀请、AEAD onboarding token、claim；子密钥经 `SubkeyPurpose::Onboarding`（R-4） | 27、28、29、31、32（批 2、批 3） | get_token 与 claim 的节流与字段名已回写 §8.23.23；邀请创建路由不暴露已回写（批 3）；每 actor 限流与已登录账户接受邀请未交付，落点 P8 |
| §8.21.5、§8.23.23 邀请实现期回写（地址制邀请、不预建用户、不占席位、链接只经 `InvitationDelivery` 发往被邀请邮箱、claim 才判定已有账户与计席位；E-T27-1 至 E-T27-4） | 设计已回写 §8.21.5、§8.23.23；`invitations` 去掉 `user_id` | 27、31、32（批 1、批 3） | 公共端点与每源限流已于 Task 28 落地（批 2）；邀请创建路由在 P8 邮件通道前不暴露已于 Task 31 落地并回写（批 3）；"已登录账户接受邀请"与邀请创建的每 actor 限流未交付，落点 P8（E-T31-1(4)） |
| §9 P6 表与新列 | 授权块、身份块 | 7、8、32（批 4） | `event_outbox.feature_id` 等 P8（D26），已回写 §9；`scim_groups`、`scim_group_members`、`users` 新列、删除 `idp_subject` 已回写 §9 与 §6.1 |
| §11 授权行、SAML 攻击样本与 SCIM 熔断行 | 见"P6 退出条件 → 测试" | 13、14、21、26、30 | — |
| §14 设计 ADR-030 | `adr_033` | 32（批 4） | `adr_033` 已写入，设计 §14 两套编号已回写 |
| §6.1 `User`（删除 `idp_subject`，外部身份经 `user_identities`） | 与 DDL 一致 | 8、32（批 4） | — |
| 路线图 P6、P7、P8、P10 各节、ADR 归属表与后台任务归属表（范围调整、live 验收、转出项） | 路线图回写 D1、D24 至 D29、D31、D41、E-T31-1 | 32（批 4） | P7 承接 `OauthGrantsRevoked` 与 `/sso/cli/*`；P8 承接 outbox 延迟投递、邀请创建与限流、告警投递；P10 承接 `AdminAuth` 头名称、key 更新门控、`utoipa` |
| E-T32-1（域名认领按 id 寻址、`admin_only` 例外、`jwks/refresh` 本实例、告警类型、A.2 状态口径、三项未交付） | 设计与路线图已回写，三项未交付项如实登记 | 32（批 3、批 4） | — |
| §15 SAML 风险（adr_034 改写为年轻、单维护者的纯 Rust 引擎；原 C 依赖风险已消除） | 入口条件、版本门（`Cargo.lock` 钉死与 vendor、`cargo audit`、`cargo deny`）、攻击套件进 CI、xmlsec1 交叉验证作业 | 21 | 镜像 CVE 扫描 P11 |
| §15 依赖公告（[用户裁定 2026-12-06：ruling 75]） | hickory 0.26.4 与调用点适配；`im` 忽略加理由与替换任务；Marvin 与 crypto-bigint 豁免复审续期（deny.toml、adr_034 复审记录） | 33（Step 6 回写）、34 | rsa 0.10 / p256 0.14 升级待后续任务 |
| A.2-g24（50 行） | 47 行（31 行 Task 28，16 行 Task 29，全部经 Task 31 接入 server） | 28、29、31、32（批 2、批 3） | `/sso/cli/*` 3 行 P7（D29）；47 行已验收，涉及真实 IdP 的行另记 Keycloak live 欠账（E-LIVE-1） |
| A.2-g25（6 行） | 5 行已验收（2 行 Task 28，3 行 Task 29），`/invitation/new` 保持"实现中" | 27、28、29、31、32（批 2、批 3） | 邀请创建路由在 P8 邮件通道前不暴露，`/invitation/new` 随 P8 验收 |
| A.2-g49 `/health/license` | `GET /admin/v1/license`（D36） | 29、32（批 3） | 其余 `/health*` 按 P1 D24；已回写 A.2 状态为已验收 |
| A.3.3.1 D-P4 | 未授权 `priority_reservation` 运行时 `skip_with_alert`，接入点 `admit` → `priority_scope`（R-6） | 30、31、32（批 3） | 管理写入门控 P10（D25）；已回写 A.3.3.1 的 D-P4 行与用例 id 表 |
| A.3.7 | JWT（含映射）、OAuth2（introspection、oauth2-proxy）、SSO（Google、Microsoft、Generic OIDC）、SAML、SCIM、custom auth、custom SSO、IP 白名单与可信代理、登录限流、密码策略、RBAC 与 route checks | 4、18–26、31、32（批 3、批 4） | MCP idp token exchange 与 bridge token P7；agent subject enrollment P9；CLI 登录 P7/P11；virtual key 已在 P2；A.3.7 状态表已逐项回写（OIDC、SAML、JWT 保持"实现中"，Keycloak live 欠账） |
| A.3.7 SSO、SAML、JWT 三行状态（批 1，状态"实现中"，E-LIVE-1） | 设计附录已加三行与加密断言用例路径更正 | 32（批 1） | 其余各项随批 2 至批 4 |
| A.3.8 新告警类型 | `license_expiring`、`license_grace`、`license_over_limit`、`license_lapsed`、`license_clock_rollback`、`license_feature_blocked`、`scim_change_guard_tripped` 以 outbox 事件产生 | 12–15、26、32（批 4） | 路由与投递 P8；A.3.8 已回写实际产生的类型（含 `license_feature_skipped`、`license_usage_drift`） |
| A.3.10 #12 `cleanup_expired_keys` | 不适用（会话在 Redis 带 TTL，§8.23.23） | 18（会话 TTL）、32 | — |
| A.3.12 门控部分 | 注册表、`Gate`、门控矩阵 | 2、13、30、32（批 3） | 各 [ENT] 能力在所属阶段；门控部分的状态已回写 A.3.12 |
| adr_009 第 1–10 项（adr_034 沿用，逐项标注来源） | 全部（第 10 项改为 `Cargo.lock` 钉死、vendor、`cargo audit`/`cargo deny`、攻击套件与交叉验证作业） | 21 | 第 10 项的镜像扫描部分 P11 |
| 路线图 Review Focus 第一条 | 完整启动顺序测试 | 31 | — |
| 路线图"跨阶段的资源与编译纪律" | 编译次数预算、`lockf`、不并行编译；检查点规则与 P3 对齐（R-10） | Global Constraints | — |
| §6.5 错误映射（`LicenseRequired`、`Unavailable`、`CsrfFailed`） | 三个 `AuthError` 变体一次加齐；管理信封复用 P3 T24 的单一映射函数（R-3） | 9′、29 | 映射表本体 P3 Task 24 |
| 预检冲突扫描 X1–X13（并行约束，非设计条目） | track C、合并协议、跨轨门（R-8、R-17） | 轨道与合并协议、执行顺序、0 | P3 计划对应任务（T6、T16、T21、T24、T25、T26） |

反向（任务 → 设计条目），每个任务都能追溯：

| 任务 | 设计条目 |
|---|---|
| Task 0 | 路线图 P6 入口；adr_009 第 4 项（已被 adr_034 取代，E-T21-0）；§15；预检 R-12、R-17 |
| Task 1 | §11（不用模拟数据、真实 IdP）、§8.21.13、§8.17.14；预检 R-16（`Realm::delete`） |
| Task 2 | §8.17.4、§8.17.5、A.3.12 |
| Task 3 | §8.17.3、§8.17.6–§8.17.9；预检 R-1 |
| Task 4 | §6.2、§8.21.12、§8.17.15 权限列；预检 R-7（`Caller::External` 矩阵） |
| Task 5 | §8.21.2、§8.21.4（回调后处理、email 可信度）、§8.21.5、§8.21.6、§8.21.8（配置字段）；预检 R-14 |
| Task 6 | §8.21.8（JWT、webhook）、§8.21.9（白名单层级）、§8.21.10 |
| Task 7 | §9、§8.17.6–§8.17.9、§8.17.12（outbox kind） |
| Task 8 | §9、§8.21.*、§8.23.23；预检 R-2 |
| Task 9′ | §8.21.8（顺序、Principal 归属、凭证提取）、§8.21.9（客户端 IP、可信代理配置）、§8.1、§6.2（`Caller::External`）、§6.5（`AuthError` 三变体）、预检 R-3、R-5、R-7、R-8、R-9 |
| Task 10 | §8.17.3、§8.17.8、§8.17.11；预检 R-1；D8、D32、E-T10-1（设计回写见 Task 32 批 4） |
| Task 11 | §8.17.11；预检 R-1；D9、E-T11-1（设计回写见 Task 32 批 4） |
| Task 12 | §8.17.6–§8.17.9、§8.17.12；E-T7-1、E-T12-1（设计回写见 Task 32 批 4） |
| Task 13 | §8.17.4–§8.17.8、§8.17.15、§8.12（随 revision 重新评估）；预检 R-13；D5、E-T13-1、E-T13-2（设计回写见 Task 32 批 4） |
| Task 14 | §8.17.7、§8.17.9、§8.17.10、§8.17.12、§8.16；D6、D35、E-T14-1（设计回写见 Task 32 批 3、批 4） |
| Task 15 | §8.17.9、§8.2 锁顺序；预检 R-16；D41、E-T15-1（设计回写见 Task 32 批 4） |
| Task 16 | §8.21.2、§8.21.3、§8.21.6、§8.21.12、§8.21.14；预检 R-2 |
| Task 17 | §8.21.4（Redis 一次性状态与重放缓存）、§8.21.10 |
| Task 18 | §8.1、§8.21.10；预检 R-3、R-16 |
| Task 19 | §8.21.4（回调后处理）、§8.21.5、§8.21.6、§8.17.9 |
| Task 20 | §8.21.4 OIDC、§8.21.13；预检 R-14；E-T20-1（设计回写见 Task 32 批 1） |
| Task 21 | §8.21.4 SAML、§8.21.13、adr_009 十项防线、adr_034、§15、设计附录 A.3.7 加密断言缺口；预检 R-11、R-12；E-T21-0、E-T16-1；E-T21-2、E-T21-4、E-T21-5（设计回写见 Task 32 批 1） |
| Task 22 | §8.21.5、§8.21.12、§8.21.14、§8.16 |
| Task 23 | §8.21.8 JWT/JWT→key/OAuth2、§8.17.4（`jwt_auth`、`jwt_key_mapping`、`oauth2_introspection`）；预检 R-3、R-15；E-T23-1（设计回写见 Task 32 批 1） |
| Task 24 | §8.21.8 可信头、custom auth webhook、custom SSO webhook |
| Task 25 | §8.21.9、§8.17.4（`scoped_ip_allowlist`、`key_route_acl`）；预检 R-16 |
| Task 26 | §8.21.7、§8.17.9、§11 SCIM 行 |
| Task 27 | §8.23.23、§8.11.1 `invitations`、§8.13（子密钥派生）；预检 R-4；E-T27-1 至 E-T27-4（设计回写见 Task 32 批 1） |
| Task 28 | §8.21.14 公共端点、§8.1 CSRF、A.2-g24/g25；预检 R-5；E-T28-1、E-T28-2（设计回写见 Task 32 批 2；保留项见批 2 清单） |
| Task 29 | §8.11.1、§8.17.15、§8.21.14、A.2-g24/g25/g49；预检 R-3、R-5；D1、D36、D45（设计回写见 Task 32 批 3） |
| Task 30 | §8.17.1、§8.17.5、§8.17.14、A.3.3.1 D-P4；预检 R-6；E-T28-3、E-T30-1 至 E-T30-6（设计回写见 Task 32 批 3） |
| Task 31 | §8.12、§8.16、§8.21.3、§4.1（role）；预检 R-16；E-T21-5、E-T31-1（设计回写见 Task 32 批 3） |
| Task 32 | §14、路线图"ADR 归属"、附录 A 状态；批 1 已回写 §8.21.4、§8.21.5、§8.21.8、§8.23.23、A.3.7 三行；批 2 已回写 §8.21.4、§8.21.5、§8.21.7、§8.21.10、§8.21.14、§8.23.23、A.2-g24、A.2-g25 与 A.3.7 的 OIDC、SAML 两行；批 3 已回写 §8.21.2、§8.21.4（证书到期已接线）、§8.21.13、§8.21.14（管理面）、§8.23.23、§8.12、§8.16、A.2-g24、g25、g49、A.3.3.1 D-P4、A.3.7、A.3.12；批 4 已写入 `adr_033` 并回写 §14、§8.17.3、§8.17.4、§8.17.6 至 §8.17.13、§8.17.15、§9、§6.1、§5.2、A.3.8 与路线图 P6、P7、P8、P10、ADR 归属表、后台任务归属表；E-T32-1 |
| Task 33 | §3、§11、§5.2、§8.17.11 CI；预检 R-9、R-10 |
| Task 34 | §15 依赖公告（[用户裁定 2026-12-06：ruling 75]，deny.toml 的 `im` 系忽略项的退出条件） |

## 审查结论

### writing-plans 自审

1. **设计覆盖**：逐条核对路线图 P6 覆盖清单（§8.1 UI 登录与 CSRF、§8.11.1、§8.17.1–§8.17.15、§8.21 除 §8.21.11、§8.23.23、§6.2 + §8.21.12、设计 ADR-030、§8.12 插入步骤）、退出条件（§11 授权五项、SAML 攻击样本、SCIM 熔断、A.2 三组、A.3.7、A.3.12）、后台任务归属 P6 行、Review Focus 第一条、P2 转来的 D-P4 与"可信代理头在 P6 接入"、P2 `DeferredEffect::OauthGrantsRevoked`、adr_009 十项防线与第 4 项重跑；每项在正向表中有任务或有记录的阶段转移。自审中补上的遗漏：(a) 首个 platform_admin 没有密码就无法登录 console → D40、Task 18；(b) 无 key 调用方（JWT/introspection/webhook）与 P2 `Principal.key` 必填冲突 → D2、Task 9；(c) SCIM 平台级未链接 team 的 Group 无处存放 → D43；(d) `users.idp_subject` 与 `user_identities` 重复 → D39；(e) §8.17.3 校验顺序自相矛盾 → D32；(f) 授权状态写库的载体未定义 → D6。
2. **步骤扫描**：每个代码任务给出 Files、Consumes/Produces 签名、带取值的失败用例、红/绿命令与提交信息；DDL 写全文（SSOT 契约）；只为测试与签名无法唯一确定的算法写了规则（D4 客户端 IP、D11 限流、D12 CSRF、D42 熔断计数、`classify_write` 的比较规则）。数值取自设计（60 s 偏差、600 s TTL、256 KiB、10 次/60 s/300 s、8 h/24 h、12/8/128 位、argon2id 19 MiB/2/1、`max(50, 10%)`、15 分钟、400 天、14/30 天、30 天宽限、10 min 回拨容差、2 s/5 s webhook 超时、JWKS 10 min/1 h/50 个/每分钟 1 次）或标为 [设计方决定] 的 D 项。
3. **类型一致性**（与 track B HEAD `79f5eb5f63` 的实际代码核对）：复用 `state::license::{LicenseState, LicenseInput, LicenseFacts, evaluate_state}`、`authz::{authorize, role_ceiling_allows, may_manage_member, Subject, Caller::Session, RoleGrant, Target}`、`Authenticator::{authenticate, authenticate_admin}`、`Credentials`、`AuthError`、`Principal`、`PrincipalFacts`、`PrincipalRepo::bootstrap`、`TenancyRepo::{create_org, create_team, create_user, disable_user}`（`disable_user` 已递增 `session_epoch`）、`Actor`、`AuditEntry`、`Attribution.key: Option`、`IdempotencyRepo`、`SecretRng`、`Job`/`Schedule`/`LeaderLease`、`SnapshotHandle::subscribe_invalidations`/`InvalidationScope`、`UrlPolicy::{public_only, with_allowed}`、`HttpClients::client`、`KeySpace::scoped`、`CredentialKind`、`xtask::deps` 的 `Infra(_)`/`LicenseSigner` 层。跨任务名称一致性已核：`LicenseHandle`、`Gate::{check_write, runtime}`、`LimitContext`、`LimitPoint`、`VerifiedAssertion`、`IssuedSession`、`RequestContext`、`ApiAuthenticator`、`IdentityDirectory`。
4. **Review Focus**：五类情况已加测（Task 6、19、24、26、28），见文首。
5. **篇幅**：设计中 P6 直接范围（§8.17、§8.21、§8.23.23 与 A.2 两组）约 90 KB；本计划约 220 KB，约为其 2.4 倍，主要由 DDL 全文、42 个 FeatureId 清单、两张对照表与用例断言构成；没有函数体，代码块只有 DDL。

### 设计 ↔ 计划匹配性审查

**核对范围**：路线图 P6 节（目标、覆盖、入口、退出）、Global Constraints、"跨阶段的资源与编译纪律"、对照表中归 P6 的全部行（§6.2、§8.1、§8.11.1、§8.12、§8.17、§8.17.1–§8.17.15、§8.21、§8.21.1–§8.21.14（除 .11）、§8.23.23、A.2-g24、A.2-g25、A.2-g49、A.3.7、A.3.12）、后台任务归属 P6 行、Review Focus 第一条、P2 计划中转给 P6 的条目（D35 可信代理、D-P4、C1 组织级开户、`OauthGrantsRevoked`）、P0-R 裁定第 12、13、16、18、19、26 条、adr_009 全文；设计 §2.4、§3、§5.1、§5.2、§6.2、§6.5（`LicenseRequired` 映射）、§8.1、§8.11、§8.11.1、§8.12、§8.16、§8.17、§8.21、§8.23.23、§9、§11、§14、§15、A.2（三组）、A.3.3.1、A.3.7、A.3.8、A.3.10 #12、A.3.12。正向、反向两张表均无空行。

**发现的不匹配及处理**：

1. `[不匹配] §8.21.8 JWT/introspection/webhook 调用方无 virtual key ↔ P2 Principal.key: ApiKeyId 必填 → 建议修复：Principal.key 可空 + AuthMethod，作用域展开从 team 起。` 已处理（D2、R-7、Task 9′，接口先行合入 track A）。
2. `[不匹配] §8.21.8 认证链 ↔ P2 Authenticator 只认 sk- key，且 P3 将并行接入推理入口 → 建议修复：ApiAuthenticator 为唯一入口，P2 Authenticator 作为其构件。` 已处理（D3、Task 9′、33 门禁）。
3. `[不匹配] §8.17.3"先查签名时间窗再验签" ↔ "验签前不解析 payload" → 建议修复：时间窗检查移到验签之后。` 已处理（D32），列入设计更正清单。
4. `[不匹配] §8.17.10 迁移写库"只由 leader 执行" ↔ §8.16 只列 license_evaluate（不选主）→ 建议修复：新增选主任务 license_state_record。` 已处理（D6），回写 §8.16。
5. `[不匹配] §8.17.7 pg_now 取自 §8.12 的 revision 校验查询 ↔ 修改 P1 重载器会与 P3 冲突且职责混合 → 建议修复：LicenseRepo::clock_reading 独立查询。` 已处理（D7）。
6. `[不匹配] §8.17.14"测试 DB 中设置 transaction_timestamp 的偏移，由 test-support 提供" ↔ PG 不支持偏移事务时间，且 test-support 会引入测试开关 → 建议修复：授权时间以测试库当前时间为基准构造，回拨以夹具抬高高水位。` 已处理（D7），回写 §8.17.14。
7. `[不匹配] §8.17.11"测试公钥由 cfg(test-support) 注入" ↔ 用户规则"生产代码无测试开关" → 建议修复：TrustedKeys 由构造函数传入，生产只用 embedded()，xtask 扫描测试公钥。` 已处理（D8）。
8. `[不匹配] §8.17.4"LicenseEvaluation 随配置快照发布" ↔ 修改快照结构会与 P3 冲突 → 建议修复：独立 LicenseHandle，由同一 revision 失效驱动。` 已处理（D5）。
9. `[不匹配] §8.17.13 outbox 延迟投递 ↔ P6 无集成与投递 worker → 建议修复：列与 worker 随 P8。` 已处理（D26），路线图 P8 承接。
10. `[不匹配] §8.21.13"容器化的真实 Keycloak" ↔ 本机无容器运行时 → 建议修复：用户运行 Keycloak 发行版，测试按 realm 隔离。` 已处理（D18）；**需要用户提供**。
11. `[不匹配] §8.21.2 ④ 组织级 IdP 只允许公网 https ↔ 本机 Keycloak 在 loopback → 建议修复：组织级协议端到端只验证被拒，组织逻辑以经平台级 verifier 验证的断言驱动。` 已处理（D18、Task 19、20）。
12. `[不匹配] §8.21.13 SCIM"Okta 与 Entra 的真实请求录制回放" ↔ 录制需要真实租户与公网地址 → 建议修复：本地以 RFC 与厂商公开文档示例为规范数据，真实录制为 live。` 已处理（D19、D31）；**需要用户提供**。
13. `[不匹配] §8.21.7"否则只记录 Group" ↔ §9 无存放未链接 Group 的表 → 建议修复：scim_groups、scim_group_members。` 已处理（D43），回写 §9。
14. `[不匹配] §8.21.7 熔断计数 ↔ 未规定存储，多实例需一致且与写事务原子 → 建议修复：PG 行锁 + 分钟桶。` 已处理（D42）。
15. `[不匹配] §8.21.14 /auth/v1/local/exchange 语义未定义 → 建议修复：一次性登录码换会话。` 已处理（D30）。
16. `[不匹配] §8.1 bootstrap 只创建用户 ↔ 首个 platform_admin 无法登录 → 建议修复：bootstrap 同事务设置初始密码。` 已处理（D40）。
17. `[不匹配] §8.21.4"禁止按 email 自动关联" ↔ P2 users_email_live 唯一索引 → 建议修复：JIT 遇 email 冲突即登录失败，交管理员处理。` 已处理（D38）。
18. `[不匹配] §8.23.23"KEK 派生子密钥" ↔ KEK 轮换期间旧 token → 建议修复：依次尝试 active 与 target。` 已处理（D21）。
19. `[不匹配] §8.17.4 表 C 依赖列"至少一种 SSO""jwt_auth 或 SSO" ↔ 不是 FeatureId → 建议修复：只有 jwt_key_mapping → jwt_auth 为授权依赖，其余为配置前提。` 已处理（Task 2）。
20. `[不匹配] §8.11 资源整体在 P10 ↔ A.2-g24/g25 与 /health/license 需要 HTTP 验收 → 建议修复：P6 建管理骨架与自有资源，P10 在其上扩展。` 已处理（D1）。
21. `[不匹配] A.2-g24 的 /sso/cli/* ↔ 授权服务器在 §8.10.12（P7）→ 建议修复：转 P7。` 已处理（D29）。
22. `[不匹配] §8.17.14 behavior 矩阵"对每个 FeatureId" ↔ 多数特性的配置对象在后续阶段才存在 → 建议修复：domain 全矩阵 + P6 自有特性的 app 矩阵，后续阶段必须经 Gate。` 已处理（D24、D28）。
23. `[不匹配] samael 的 C 依赖 ↔ 两条轨道共用一台机器，任何全量构建都需要系统库 → 建议修复：合入 track A 前确认系统库。` 已处理（协议第 5 条、D17）；**需要用户安装**。**[E-T21-0 之后作废：SAML 改走纯 Rust，不再有系统库依赖，本条仅作历史记录]**
24. `[不匹配] §8.17.12 指标 ↔ 本项目尚无指标导出（P8）→ 建议修复：P6 用进程内计数并在 GET /admin/v1/license 暴露，导出在 P8。` 已处理（Task 13），对照表注明。

**设计更正清单（Task 32 回写，不在本计划中修改设计文档）**：第 3、4、5、6、7、8、13、14、15、16、17、22 条；D2、D3、D4、D11–D14、D21、D23、D30、D33–D35、D39、D41、D44、D45；§9 新表与新列；§5.2 ports 表。

**结论**：处理后，P6 范围内的设计条目均有任务实现或有记录的阶段转移（第 9、21、22、24 条；§8.21.11 → P7；镜像扫描 → P11）；每个任务都能追溯到设计条目，没有超出范围的任务。第 10、12、23 条以及"用户需提供"一节中的环境**需要用户提供**；其余为 [设计方决定]，按用户常设授权裁定。

### 预检修订后复审（R-1…R-17，track C）

**writing-plans 自审（复跑）**：(1) 覆盖：R-1…R-17 每条都在"预检裁定"表的落地位置列中有对应任务或章节，并已逐条改入：R-1（Task 3、10、11 与依赖边）、R-2（Task 8 DDL、Task 16 第一步、D34）、R-3（Task 9′ 三变体，Task 18、23 不再加变体，Task 29 复用 P3 映射函数）、R-4（Task 27、D21）、R-5（Task 9′ 的 `api_http::auth` 与 `client_ip`，Task 28 删除重复）、R-6（Task 30、D25）、R-7（Task 9′、Task 4、D2）、R-8（轨道与合并协议、执行顺序、Task 9′ 门）、R-9（Task 9′ 用例、Task 33 Step 6）、R-10（Global Constraints、预算、全部任务 Step 2/4）、R-11（Task 21、根 `Cargo.toml`、协议第 6 条）、R-12（Task 0 Step 3、Task 21）、R-13（Task 13、D7）、R-14（Task 5、20）、R-15（Task 23）、R-16（Task 1、15、18、25、31）、R-17（Task 0 Step 4、"用户依赖与受阻任务"表）。(2) 步骤扫描：29 个代码任务的 Step 2 统一为 `cargo check -p litellm-test-suite --tests` 编译失败，Step 4 为唯一一次过滤测试；Task 7、8 保留 DDL 专用步骤；Task 31 的 server 构建移到 Step 3。(3) 类型一致性：`IdentityProviderId`、`net::client_ip`、`AuthMethod`、`Caller::External`、`RequestContext`、`ApiAuthentication`、`AuthError::{LicenseRequired, Unavailable, CsrfFailed}`、`api_http::auth::credentials`、`client_ip::request_context`、`TrustedProxies` 只在 Task 9′ 定义，Task 5、6、18、23、28、29 改为 Consumes；`KeyPurpose` 只在 `domain::license::document`；`SubkeyPurpose::Onboarding` 复用 P1 `KeyRing::derive_subkey`（已核对 `crates/infra-secrets/src/keyring.rs` 的现有签名）；`priority_scope` 的新参数 `licensed: bool` 与 Task 30 一致；`STARTUP_STEPS` 为唯一列表。全文已无 `SecretBytes`、`Keyring::`（大小写错误的旧名）、`admission/gate.rs`、"红、绿各一次"等旧表述。(4) Review Focus：第 3 条的用例随 `client_ip` 前移到 Task 9′，其余不变。(5) 篇幅：增加约 15 KB（裁定表、Task 9′、协议），未引入函数体。

**设计 ↔ 计划匹配性审查（复跑）**：核对范围 = 原范围 + 预检扫描 X1–X13 + P3 计划中被跨轨门引用的任务（T6、T7、T16、T21、T24、T25、T26）。正向表新增 §6.5 错误映射与"预检冲突扫描（并行约束）"两行，并在 §5.1、§6.2、§8.12、§8.21.2、§8.21.4 SAML、§8.23.23、A.3.3.1 D-P4、编译纪律行补入对应裁定；反向表 Task 0、1、3、4、5、8、9′、10、11、13、15、16、18、20、21、23、25、27–31、33 均已追溯到设计条目或预检裁定。新发现的不匹配：

25. `[不匹配] §6.5 映射表含 LicenseRequired ↔ P3 计划无该变体、P6 原计划 AuthError 分三次加变体 → 建议修复：T9′ 一次加齐，P3 T24 显式列出，P6 T29 复用其映射函数。` 已处理（R-3）。
26. `[不匹配] §8.13 子密钥派生格式 ↔ 原 D21 自定 info 与新函数 → 建议修复：SubkeyPurpose::Onboarding 复用 KeyRing::derive_subkey。` 已处理（R-4），Task 32 回写 §8.23.23。
27. `[不匹配] §5.2 license-signer 依赖白名单 ↔ 原计划 KeyPurpose 在 ports → 建议修复：移入 domain。` 已处理（R-1）。
28. `[不匹配] §8.21.2/§8.13 credentials.credential_kind CHECK ↔ 原 Task 8 未并入新 kind → 建议修复：Task 8 原地并集。` 已处理（R-2）。

两个方向均无未处理项。设计更正清单在原有基础上增加 R-4（§8.23.23）、R-7（§6.2 `Caller::External`、§8.21.8 无 key Principal 字段语义）、R-12（§8.21.4 时间窗判定由包装层负责），由 Task 32 回写。需要用户提供的项不变（Keycloak 26.x + JDK 21、系统库为核心；其余 live），控制方已告知用户。

**E-T21-0 匹配性复核（2026-11-03）**：核对范围为设计 §8.21.4（库选择、加密断言、10 项防线、加固条目、邮箱信任、断言有效期）、§11 SAML 行、§14（ADR 清单）、§15（SAML 风险行）、附录 A.3.7（加密断言缺口）、路线图 P6 节与 ADR 归属表，对应本计划 Tech Stack、Global Constraints、协议第 6 条、用户依赖与受阻任务表、"用户需提供"表、D17、文件结构、R-11、R-12、R-17、E-T0-2、E-T0-3、Task 0、Task 21、Task 32、两张对照表。正向（设计 -> 计划）：库选择、加密断言拒绝、10 项防线、邮箱信任、7 天上限、入口条件、E-T16-1 的 `secret://` 密钥校验在 Task 21 均有对应条目与用例；反向（计划 -> 设计）：Task 21 Step 0 的入口条件追溯到 adr_034 第五节，其余新增用例追溯到设计 §8.21.4 与 adr_034 第一节的收紧项。无未处理项。仍需控制方裁定的偏差有三处，见 `.superpowers/sdd/2026-11-02-rust-rewrite-p6-identity-sso-license/saml-adr-report.md`：`adr_023` 编号与 P3 计划预留的 `adr_023` 至 `adr_032` 冲突（控制方已裁定改为 `adr_034`，本 ADR 已改名）；协议第 6 条在系统库前提消失后是否仍保持阶段末合入 track A；SAML 邮箱信任规则（已由控制方裁定为 E-T21-0b：邮箱来自签名覆盖的 Assertion 节点即视为已验证，原"未声明则不可信"写法作废）。

**Task 32 批 3、批 4 回写核对（2026-11-06）**：核对范围为设计 §5.2、§6.1、§8.12、§8.16、§8.17.3 至 §8.17.15、§8.21.2、§8.21.4（证书到期）、§8.21.13、§8.21.14、§8.23.23、§9、§14、附录 A.2-g24、g25、g49、A.3.3.1 D-P4、A.3.7、A.3.8、A.3.12，路线图 P6、P7、P8、P10 各节、ADR 归属表与后台任务归属表，对应本计划 D1、D5 至 D9、D23 至 D29、D31、D32、D34 至 D36、D39、D41、D44、D45 与 E-T7-1、E-T10-1、E-T11-1、E-T12-1、E-T13-1、E-T13-2、E-T14-1、E-T15-1、E-T16-1、E-T21-5、E-T28-3、E-T30-1 至 E-T30-6、E-T31-1、E-T32-1，逐条对照 Task 10 至 15、29 至 31 的报告与代码。正向（设计 → 计划）：对照表每个设计条目在 Task 栏都有 32 的对应批次，且上表新增的三行（§6.1 `User`、路线图各节、E-T32-1）补齐了批 4 新写的条目。反向（计划 → 设计）：Task 10 至 15、29 至 31 的行都注明了设计回写位置，Task 32 行列出批 3 与批 4 实际回写的章节，没有凭空新增的设计条目。核对中发现并已写入的偏差共 6 项（见 E-T32-1）：域名认领按 id 寻址、`license_usage_reconcile` 的 `admin_only`、`jwks/refresh` 只刷新本实例（D23 未实现的部分）、两个新增告警类型、A.2 状态口径、三项未交付内容。**无未处理项**；三项未交付内容（已登录账户接受邀请与邀请创建的每 actor 限流落点 P8、`AdminAuth` 头名称登记 Task 33 审计与 P10、`scoped_ip_allowlist` 与 `key_route_acl` 授权矩阵登记 P10）是有落点的保留项，不是遗漏。

## 设计 ↔ 计划对照表（逐节补行，2026-12-05）

主表沿用上文，未改动。本表补齐 spec（`docs/superpowers/specs/2026-10-31-rust-rewrite-design.md`）每个 `##`/`###` 小节中主表没有以 `§<节号>` 列出的 40 节，每节一行。判定方法：在本计划正文（对照表以外）查找该节及其子节的 `§` 引用，按所在的任务标题归入"计划内"；没有引用的记"不在计划内"，并按路线图"设计 ↔ 计划对照表"的阶段列写明交付归属。"引用其他阶段已交付的内容"表示本计划在任务或说明中引用该节（接口、前置条件或约束），交付仍归路线图所列阶段。

| 设计条目 | 本计划中的对应 | 归属与说明 |
|---|---|---|
| §1 意图与背景 | 不在计划内：跨阶段约束或总述，本计划不单独排任务（计划正文无 §1 及其子节的引用） | 路线图 跨阶段→P12 |
| §2.1 目标（V1 = 一刀切上线版本 = 全量能力对等） | 计划内（跨阶段约束，本计划遵守）：「设计方决定（**[设计方决定]**，用户常设授权；均在对应任务中落地，Task 32 回写设计与路线图）」一节 | 路线图 跨阶段→P12 |
| §2.2 非目标 | 不在计划内：跨阶段约束或总述，本计划不单独排任务（计划正文无 §2.2 及其子节的引用） | 路线图 P11（+跨阶段约束） |
| §2.3 反目标（技术上能跑但视为失败） | 不在计划内：跨阶段约束或总述，本计划不单独排任务（计划正文无 §2.3 及其子节的引用） | 路线图 跨阶段 |
| §4.2 一次推理请求的生命周期 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §4.2 及其子节的引用） | 交付归属 P3（+P4） |
| §4.3 请求标识与响应头 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §4.3 及其子节的引用） | 交付归属 P0（+P3） |
| §5.3 运行时并发模型 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §5.3 及其子节的引用） | 交付归属 P1（+P3） |
| §6.3 模型与路由域 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §6.3 及其子节的引用） | 交付归属 P2（+P3） |
| §6.4 用量与成本 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §6.4 及其子节的引用） | 交付归属 P0（+P2、P5、P8、P9） |
| §6.6 状态机 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §6.6 及其子节的引用） | 交付归属 P0 |
| §7 Provider 层 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §7 及其子节的引用） | 交付归属 P3 |
| §7.1 协议族 + 显式桥接 **[设计方决定]** | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §7.1 及其子节的引用） | 交付归属 P3 |
| §7.2 Provider 端口（`litellm-ports::provider`） | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §7.2 及其子节的引用） | 交付归属 P3 |
| §7.3 Provider 覆盖策略 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §7.3 及其子节的引用） | 交付归属 P5（+P3） |
| §7.4 声明式 provider spec | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §7.4 及其子节的引用） | 交付归属 P3 |
| §7.5 网关级桥接矩阵 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §7.5 及其子节的引用） | 交付归属 P3 |
| §8.3 Router（app::router） | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.3 及其子节的引用） | 交付归属 P0（+P3） |
| §8.4 推理管道（app::inference） | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.4 及其子节的引用） | 交付归属 P3 |
| §8.5 响应缓存（app::cache + infra） | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.5 及其子节的引用） | 交付归属 P3（+P9） |
| §8.6 插件扩展点（ports::plugin）**[设计方决定]** | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.6 及其子节的引用） | 交付归属 P3 |
| §8.7 Spend 账本（可靠计费） | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.7 及其子节的引用） | 交付归属 P2 |
| §8.8 成本与模型目录 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.8 及其子节的引用） | 交付归属 P0（+P1） |
| §8.9 可观测性 | 不在计划内：跨阶段约束或总述，本计划不单独排任务（计划正文无 §8.9 及其子节的引用） | 路线图 跨阶段 |
| §8.14 出站 HTTP | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.14 及其子节的引用） | 交付归属 P1 |
| §8.15 Responses 状态存储 **[决定，网关自存]** | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.15 及其子节的引用） | 交付归属 P4 |
| §8.18 端点族与管道形态 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.18 及其子节的引用） | 交付归属 P4 |
| §8.19 callback 集成 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.19 及其子节的引用） | 交付归属 P8 |
| §8.20 guardrail 框架 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.20 及其子节的引用） | 交付归属 P8 |
| §8.22 告警 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.22 及其子节的引用） | 交付归属 P8 |
| §8.24 智能路由 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.24 及其子节的引用） | 交付归属 P9 |
| §8.25 管理控制台 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.25 及其子节的引用） | 交付归属 P10 |
| §8.26 请求与错误日志 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.26 及其子节的引用） | 交付归属 P10 |
| §8.27 交付物（CLI、部署、扩展） | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.27 及其子节的引用） | 交付归属 P11 |
| §10 非功能需求 **[设计方决定，待基准验证]** | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §10 及其子节的引用） | 交付归属 P0-R（+P12） |
| §12 移植矩阵（官方 crate → 新 crate） | 不在计划内：跨阶段约束或总述，本计划不单独排任务（计划正文无 §12 及其子节的引用） | 路线图 跨阶段 |
| §13 一刀切上线 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §13 及其子节的引用） | 交付归属 P12 |
| §13.1 灾备 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §13.1 及其子节的引用） | 交付归属 P12（+P1） |
| §16 设计 Review 记录（三轮） | 计划内（跨阶段约束，本计划遵守）：「设计方决定（**[设计方决定]**，用户常设授权；均在对应任务中落地，Task 32 回写设计与路线图）」一节 | 路线图 不产生任务 |
| §16.1 原待定事项及其决定 | 不在计划内：跨阶段约束或总述，本计划不单独排任务（计划正文无 §16.1 及其子节的引用） | 路线图 跨阶段 |
| §17 留给实现者的事项 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §17 及其子节的引用） | 交付归属 P0-R |

### 双向审查结论

**核对范围**（2026-12-05，docs-closeout lane）：spec 全部 `##`/`###` 小节；本计划全部 34 个任务标题；上文主表、反向表与本表；路线图对照表的阶段列。

**正向（设计 → 计划）**：主表已覆盖的小节不变；本表补入 40 节，其中计划内 2 节（本阶段交付 0 节、跨阶段约束 2 节、引用其他阶段 0 节），不在计划内 38 节，每节写明原因与归属。计划内各行的归属由引用所在的任务标题或说明节得出，已逐行人工浏览确认引用指向该节；引用在任务以外的说明节（如 Global Constraints、裁定汇总）时记为该节。

**反向（计划 → 设计）**：本计划每个任务标题的编号都出现在对照表的首列或末列（范围写法按"a 至 b"展开后核对），没有无法追溯到设计条目的任务，无超范围项。

**不匹配清单与处理**：
- 无。"不在计划内"的各节在路线图中均归其他阶段，或属跨阶段约束与总述，本计划不承担交付。

结论：双向无未处理项；`~/.claude/hooks/check-plan-traceability.sh` 的 C3、C4 对本计划通过。

## 设计 ↔ 计划对照表补行（ruling 109，docs-writeback lane，2026-12-06）

| 设计条目 | 计划任务 / 实现 | 状态 |
|---|---|---|
| §8.21.4 SAML 2.0 库选择（adr_034）：`kryptering 0.7.0` 经 `bergshamra =0.11.1` 精确钉入预发布 `rsa =0.10.0-rc.19`，作为有日期的例外保留，复审 2027-01-15，bergshamra 改用 kryptering 0.8 时移除（[协调方按推荐裁定 2026-12-06：ruling 109]） | Task 35（新增）；adr_034 "2026-12-06 预发布依赖的限期例外"段；deny.toml `[bans].skip` 的 `rsa@0.10.0-rc.19` 理由写明复审日与 ruling 109 | 例外已登记；Task 35 未开始（等待上游） |

### 双向审查结论（ruling 109 补行）

**核对范围**：设计 §8.21.4 SAML 库选择（经 adr_034）、adr_034 新增段、deny.toml `[bans].skip` 两条、ruling 101 与 ruling 75 的相关回写（Task 33 Step 6 ③）；本计划 Task 35。**正向**：ruling 109 的例外、复审日、移除条件与退路各在 adr_034、deny.toml 与 Task 35 中落地。**反向**：Task 35 的每个改动文件都追溯到本行，无超范围项。**不匹配清单**：设计正文未出现 `rc.19`，例外只记在 adr_034 与 deny.toml，设计不需要改动（ruling 109 不改变设计语义）。
