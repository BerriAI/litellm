| E-T1-6 | 两处核对结论（2026-12-02）。（a）**P7 与 P10 缺口（已由 E-T1-7 关闭）：管理 API 不接受网关 OAuth access token。**# P11 CLI、客户端与部署交付物 Implementation Plan

> **收尾勾选（2026-12-05，docs-closeout）**：按审计 `audit-final-2026-12-05.md` §F 判为 DONE 的任务，其步骤复选框已全部勾选；PARTIAL、NOT DONE、WAIVED、BLOCKED 的任务保持未勾选。勾选只表示代码与本机用例已交付，live 验收欠账不由勾选表示，见 `docs/superpowers/live-acceptance-register.md`。

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 交付设计 §8.27 的全部交付物与附录 A.4、A.4.1 的全部"未开始"行：类型化的 `litellm-client` crate、`litellm` CLI（含 `lite` 别名）、VS Code 扩展、Terraform provider、distroless 镜像、Helm chart、docker compose、部署用 Terraform 模块、Homebrew formula，以及支撑它们的构建、发布与供应链门禁，同时关闭路线图登记给 P11 的转来项（crypto provider 评估、workspace 级 Linux 原生构建、xmlsec1 交叉验证作业、`terminationGracePeriodSeconds`、依赖审计的 CVSS 4.0 问题、镜像零 Python 与 CVE 扫描）。

**Architecture:** `litellm-client` 只依赖 `litellm-protocol` 与 `litellm-util`，管理 API 的请求与响应类型由 `xtask openapi-client` 从 P10 导出的 OpenAPI 3.1 文档生成并纳入版本控制，CI 校验与文档一致，数据面类型复用 `litellm-protocol`。`litellm-cli` 只依赖 `litellm-client` 与 `litellm-util`，每个子命令是对 client 方法的薄封装，凭证存储、退出码映射与输出格式是 CLI 内唯一的横切实现。登录复用 P7 已落地的网关授权服务器（`/.well-known/litellm-cli-auth`、`/oauth/device_authorization`、`/token`、`/revoke`），CLI 不实现第二套 OAuth 服务端。VS Code 扩展（TS）与 Terraform provider（Go）是独立工具链的客户端，只经 HTTP 契约与网关对话，由 `test_suite` 以子进程方式验收。部署产物全部放在 `deploy/`，镜像只含 `litellm-server` 二进制、CA 证书与 tzdata，健康探针、`db-init`、优雅停机参数都从 server 已有的行为（`/health/live`、`/health/ready`、`/health/drain`、退出码、`shutdown_grace`）推出，不在 chart 里另立语义。所有本机不可验证的部分（无 Docker、Kubernetes、Helm、Go、Terraform）按 E-LIVE-1 写成会 skip 的用例并登记欠账，本机可做的静态校验用 Rust 测试完成。

**Tech Stack:** 沿用 P3 至 P8 依赖（Rust 1.98.0 edition 2024、tokio、clap 4.5、serde、toml、reqwest 0.12 的 `rustls-tls-native-roots`、humantime、sha2、hex）。新增依赖由第一个使用它的任务加入 workspace 与对应 crate，选型依据写进该任务提交正文：`keyring`（Task 14，特性见 OD-5）、`toml_edit`（Task 20）、`webbrowser`（Task 15）、`rustyline`（Task 19）、`clap_complete`（Task 25）、`tar`（Task 34，只读 OCI 层）、YAML 解析的 dev-dependency（Task 37，仅 `test_suite`）。非 Rust 工具链：Node 与 npm（VS Code 扩展，本机已有 Node，依赖按 `tests/test_suite/sdk/` 的先例用 `package-lock.json` 精确钉死并 `npm ci --ignore-scripts`）、Go 与 `terraform-plugin-framework`（Terraform provider，本机没有 Go）、`helm`、`kubeconform`、`hadolint`、`terraform`、`docker buildx`、`cosign`、`syft`（均本机没有，见"环境与验收"一节）。

**Spec:** `docs/superpowers/specs/2026-10-31-rust-rewrite-design.md`。本阶段覆盖 §2.2（`litellm-client` semver）、§2.4（镜像零 Python 扫描）、§5.1 的 `crates/client`、`crates/cli`、`clients/`、`deploy/` 行、§5.2 的 client 与 cli 依赖规则、§8.27.1 至 §8.27.4 全部、§8.10.12 的 CLI 登录复用（服务端在 P7，客户端在本阶段）、§16.1 第 6 项（`lite` 别名）与第 8 项（semver）、附录 A.4 全部行、附录 A.4.1 的核对。引用但不重复的范围：§8.12（启动顺序、引导配置、`check-config`）、§8.14（出站与 K8s Service endpoint，只在 chart 的 NetworkPolicy 与 ServiceAccount 上体现）、§8.16 与 `adr_013`（关停最坏耗时、退出码、就绪语义、`pg_monitor` 要求）。路线图：`docs/superpowers/plans/2026-11-01-rust-rewrite-roadmap.md` 的 P11 节与"live 验收欠账登记"。上一阶段：P10 计划（管理 API、OpenAPI 导出、`keys` 与 `system/kek` 等资源，同批起草，本计划只按"依赖 P10 管理 API"引用，其具体路径与错误信封以 P10 实际交付为准，Task 1 核对）、P7 计划 Task 25 至 28（授权服务器与 `/.well-known/litellm-cli-auth`）、P6 计划 E-T21-2（Linux 构建与 crypto provider 登记）、`docs/adrs/adr_013_runtime_environment_assumptions.md`、`docs/adrs/adr_034_saml_pure_rust_xml_signature.md`（在 C 轨 `.worktrees/rust-rewrite-trackc`，合入后进入本分支）、`docs/superpowers/live-acceptance-register.md`。

## Global Constraints

- 工具链 `1.98.0`、edition 2024（`rust-toolchain.toml`）。**一切 cargo 命令带 `--profile release-fast`，并以 `lockf -k /Users/aidenpan/RustroverProjects/litellm/.worktrees/.cargo-compile.lock` 为前缀**（各轨共享一把锁，同一时刻只有一个编译）。
- **唯一测试入口** `cargo test --profile release-fast --test test_suite`（package `litellm-test-suite`，入口 `tests/test_suite/suite/main.rs`）。生产代码无 `#[cfg(test)]`，临时目录在 `dist/test_suite/<用例名>/`。Node、Go、Terraform 的测试由 `test_suite` 以子进程拉起，不另设入口（§11）。**例外说明**：Node 与 Go 的测试源文件按各自工具链的要求放在 `clients/vscode/test/` 与 `clients/terraform-provider-litellm/` 下，这是对"测试只在 `tests/test_suite/`"的有记录的例外，它们仍只能经 `test_suite` 的子进程用例运行，不设独立 CI 入口。联网的步骤（`npm ci`、`tsc`、`go mod download`）受 `LITELLM_TEST_NETWORK=1` 门控，登记到 live 登记表的 G1 开关组（P11-G12）。
- **不用模拟数据（沿用 P3 D2、E-LIVE-1）**：网关一律用真实 `litellm-server` 子进程（`litellm_test_suite::server::ServerProcess::spawn(case, config_toml, args, env)`），PG 与 Redis 用真实服务。**窄例外**：测试需要的二进制归档、镜像层、OpenAPI 片段等输入文件由测试按被测格式的公开规范构造，并在用例旁写明所依据的规范，不冒充任何真实产物。依赖真实 Docker、Kubernetes、Helm、Go、Terraform、云账号、市场账号的验收一律 skip 并登记，不用模拟替代。
- **测试不得钉住第三方事实**：不在断言里写镜像基础层的摘要、工具的发行版本号、云厂商的价格或默认值。需要钉住的外部事实（distroless 基础镜像名、Terraform 插件协议版本）写在一处常量并引用设计章节与核对日期。
- 每个库 crate 根 `#![deny(warnings)]`、`#![forbid(unsafe_code)]`；`cargo clippy --profile release-fast --workspace --all-targets -- -D warnings`；生产代码禁止 `unwrap/expect/panic!/todo!/unreachable!`、禁止 `let _ = fallible()`、禁止索引切片；无 dead code；同一能力只有一个实现。
- **分层（§5.2，`xtask deps` 已含 `Layer::Client` 与 `Layer::Cli` 规则）**：`client` 只依赖 `util`、`protocol`（外加 reqwest 等第三方）；`cli` 只依赖 `util`、`client`；`server` 与 `sandbox-runner` 不得依赖 `client`、`cli`、`license-signer`；`client`、`cli` 不得依赖 `app`、`infra-*`、`api-http`、`server`。clippy 对 reqwest 的构建禁令对 client 是唯一例外，且 **TLS 校验相关的禁令必须保留**（Task 8）。
- **Secret 纪律**：access token、refresh token、API key、`drain_token`、KEK、数据库 URL、Terraform state 中的明文 key 只以 `litellm_util::secret::SecretValue` 或只在调用栈内的字节持有，绝不进入日志、`Debug`、错误文本、命令行参数、shell 历史、缓存文件（`statusline` 缓存只存网关回答）、指标标签。CLI 不接受任何以命令行参数传递凭证的选项（Review Focus 3）。
- **零 Python（§2.4）**：仓库与镜像零命中；`xtask zero-python` 扫描 `deploy/`、`clients/`（含 vendored 的 Node 与 Go 依赖不入库，`node_modules/` 已在 `.gitignore`）与镜像层（Task 34）。构建与发布脚本只用 shell、Rust `xtask` 或各自工具链。
- **供应链（AGENTS.md CI 规则）**：CI 中绝不 `curl | bash`；任何下载先落盘、校验官方 SHA-256 再安装；每个外部工具钉具体版本与完整 URL，不用 `latest` 或 `stable`；第三方 GitHub Action 按提交 SHA 钉死；容器基础镜像按摘要钉死；`npm ci --ignore-scripts`；`go.sum` 与 `package-lock.json` 入库。
- **Docker 与 Kubernetes 不可用**：本机没有 Docker、Kubernetes、Helm、Go、Terraform、cosign、syft、hadolint、kubeconform。依赖它们的用例经 `litellm_test_suite::live` 的约定 skip（`LITELLM_TEST_MODE=release` 下缺依赖即失败），写入 `dist/test_suite/skipped.tsv`，并登记到 `docs/superpowers/live-acceptance-register.md`（Task 43）。**安装任何工具前必须得到用户确认**，计划不自行安装。
- **编译纪律（CP，沿用 P3、P4、P8）**：迭代期只用 `lockf -k … cargo check --profile release-fast -p <crate>`；红灯以 `cargo check --profile release-fast -p litellm-test-suite --tests` 的编译失败确认；任务完成时依次 `cargo fmt --all -- --check`、clippy、`xtask zero-python`、`xtask deps`，最后**一次**过滤测试 `cargo test --profile release-fast --test test_suite <filter>`。需要 `ServerProcess` 的任务先跑一次 `cargo build --profile release-fast -p litellm-server`。运行测试前 `sysctl -n vm.loadavg` 1 分钟负载小于 30。报错一次读完、统一修复后只重跑一次。
- **提交**：`<type>(<scope>): <subject>` 加空行加正文加空行加 `Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>`，subject 小写开头，只在本地提交，不 push。每个任务 1 至 2 个提交。
- 面向人的文字（README、chart 的 NOTES、CHANGELOG、`--help` 文案、提交正文）遵循项目文风：不用 emoji，不用破折号，少用分号与冒号，用简单日常的工程用语。

**编译次数预算**：Task 8 至 12、13 至 25 各 1 次过滤测试运行（含一次 `cargo build -p litellm-server` 的 e2e 任务另加 1 次），Task 2、3 各 1 次 `cargo build -p litellm-server` 加 1 次过滤测试，Task 10 另有 1 次 `xtask openapi-client --check`，Task 43 一次全量 clippy、build、test、llvm-cov。Node、Go、Helm 类任务不涉及 cargo 编译，只有其 `test_suite` 子进程用例的 1 次过滤运行。超出时在提交正文写明原因。

## Review Focus

以下五类是设计隐含但没有任何任务的"功能测试"会天然覆盖、又最可能伤到使用者的输入或条件，每条的测试挂在末尾括号里的任务上（安全类的完整清单见"安全 Review Focus"一节）。

1. **服务端关停时间超过 Pod 的 `terminationGracePeriodSeconds`**。设计与示例配置给出最坏关停约 `2 x shutdown_grace + 5s + postgres.pools.close_timeout + 5s`（默认 100 秒），而 `/health/drain` 的等待（`drain_timeout`，默认 30 秒）发生在 preStop 阶段，也占用同一个宽限期。chart 默认值或用户覆盖值一旦小于两者之和，Pod 被 SIGKILL，未结算的调用只能靠恢复任务接管。期望：chart 在渲染时拒绝不足的取值（Task 35、37）。
2. **CLI 在没有桌面环境的机器上登录与存凭证**。SSH 会话没有浏览器，Linux 没有 Secret Service，keyring 不可用，HOME 可能是只读。期望：`--device` 流程可用，凭证退回 0600 文件并明确提示，只读 HOME 时给出可操作的错误而不是 panic 或明文落在别处（Task 14、15）。
3. **`configure`、`up`、`down` 在异常中断后留下被改写的 `~/.claude/settings.json` 与 `~/.codex/config.toml`**。进程被 SIGKILL、断电、两个终端同时运行、用户在两次运行之间手工编辑过文件。期望：写前备份，撤销记录可重放，`down` 能处理残留，手工编辑过的无关键不被还原覆盖（Task 20、21）。
4. **管理 API 字段增减或错误信封变化后，生成的 client 与 Terraform provider 悄悄失配**。期望：生成物与 OpenAPI 的漂移在 CI 中失败，provider 的 schema 与 OpenAPI 的资源字段有对照测试，未知响应字段不使客户端失败，必填字段缺失才失败（Task 10、28、30）。
5. **镜像或 chart 在升级时被当成"可以顺手跑 DDL"**。设计规定升级不运行任何 DDL，`db-init` 只在空库首装。期望：`db init` 在不属于本 schema 的非空库拒绝并给出 §9 的流程提示，在已是本 schema 的库上什么都不执行（OD-15），chart 的 `db-init` Job 只带 `helm.sh/hook: pre-install`，不带 `pre-upgrade`（Task 2、36）。

## 安全 Review Focus（逐条是测试要求）

| # | 要求 | 测试（任务） |
|---|---|---|
| S1 | CLI 凭证文件权限为 0600、目录 0700，启动时检查，权限过宽则拒绝使用并提示，不静默放宽 | `cli::credentials::file_store_creates_0600_and_refuses_wider_mode`（14） |
| S2 | CLI 没有任何以命令行值接收 token、API key 的选项，凭证只来自 keyring、凭证文件、环境变量 `LITELLM_API_KEY` 或 `--api-key-stdin`，因此不入 shell 历史 | `cli::surface::no_option_accepts_a_secret_value_on_the_command_line`（13） |
| S3 | 令牌、refresh token、API key 不出现在 stdout、stderr、日志、`Debug`、错误文本、`statusline` 缓存；`auth print-token` 是唯一显式输出 access token 的命令 | `cli::redaction::secrets_never_reach_output_except_print_token`（14、15、23） |
| S4 | TLS 校验不可被静默关闭：命令行与环境变量都没有关闭校验的入口，client 的 clippy 配置保留 `danger_accept_invalid_*` 禁令；非回环的 `http://` base URL 被拒绝 | 行为测试 `client::tls::invalid_certificate_fails_regardless_of_env_and_options`、`cli::surface::insecure_flags_and_env_are_rejected_or_ignored`、`client::transport::plain_http_to_non_loopback_is_refused`、`xtask::client_clippy::tls_bans_survive_the_crate_override`（8、13） |
| S5 | 自定义 CA 只能追加信任（`--ca-bundle`），不能替换系统信任库为"信任一切" | `client::tls::ca_bundle_adds_trust_and_wrong_ca_still_fails`（8） |
| S6 | `configure`、`up` 写入 Claude Code 与 Codex 配置时，key 以引用或受限文件形式写入，备份文件权限同原文件，撤销记录不含 key 明文 | `cli::configure::backup_keeps_mode_and_undo_record_holds_no_secret`（20） |
| S7 | 镜像最小权限：非 root（UID 65532）、只读根文件系统、无 shell、无包管理器、无 Python、CA 与 tzdata 之外无多余文件、基础镜像按摘要钉死、`HEALTHCHECK` 为 exec 形式 | `deploy::docker::final_stage_is_nonroot_distroless_without_shell`（32）、`xtask::zero_python::image_with_python_is_rejected`（34） |
| S8 | 镜像漏洞扫描：发布流水线对镜像与 SBOM 扫描，高危与严重漏洞使发布失败，忽略项带理由与复核日期 | `deploy::ci::image_workflow_scans_and_fails_on_high`（33，静态检查工作流文件）、真实扫描 live（欠账 P11-G3） |
| S9 | Helm 默认值的安全基线：`runAsNonRoot`、`readOnlyRootFilesystem`、`allowPrivilegeEscalation: false`、`capabilities.drop: [ALL]`、`seccompProfile: RuntimeDefault`、资源 requests 与 limits、`networkPolicy.enabled: true`、ServiceAccount 不挂载不需要的 token（`automountServiceAccountToken: false`，因 K8s endpoint 发现只用 DNS，不访问 K8s API，§8.14.1） | `deploy::helm::defaults_meet_the_security_baseline`（35、36，解析 `values.yaml`），`deploy::helm::rendered_pod_spec_meets_the_baseline`（37，helm 可用时） |
| S10 | chart 不含明文 secret：DSN、KEK、master key、drain token、license 都经 `existingSecret` 的 `secretKeyRef`，ConfigMap 只含 `secret://env/<VAR>` 引用 | `deploy::helm::no_plaintext_secret_in_values_or_templates`（35） |
| S11 | 供应链：工作流里没有管道执行远程脚本、所有下载有 SHA-256 校验、`uses:` 按 40 位 SHA 钉死、工具版本具体（不得出现 `latest`、`stable`）、`container:`、`image:` 与 `services:` 中的镜像按摘要钉死（Task 6 的 postgres 与 redis 服务容器也在内） | `deploy::ci::workflows_obey_supply_chain_rules`（6、7、33、42a，扫描 `.github/workflows/*.yml`，扫描器自身由 `deploy::ci::scanner_rejects_latest_stable_and_undigested_images` 用坏样例验证） |
| S12 | compose 默认不暴露 PG 与 Redis 到宿主，`drain_token` 与 master key 来自运维方生成的 Docker secret 文件而不是写在 compose 或环境变量里（[用户裁定 2026-12-05：compose 用 secret://file/ 挂载密钥文件]，原为 `.env`，见 E-T38-2），镜像非 root | `deploy::compose::defaults_expose_only_the_gateway_port`、`deploy::compose::gateway_secrets_are_file_references_to_mounted_docker_secrets`、`deploy::compose::no_secret_reaches_a_container_through_the_environment`（38） |
| S13 | Terraform provider 的 `litellm_key` 明文只在创建时写入 state 且标记 sensitive，之后不可读；provider 配置的 API key 为 sensitive 并支持环境变量 | Go 用例 `TestKeyResourceMarksPlaintextSensitiveAndNeverReadsItBack`（29） |
| S14 | 发布产物有校验和与签名，Homebrew formula 的 SHA-256 与 Release 资产一致，不在安装时下载并执行任何脚本 | `deploy::homebrew::formula_sha256_matches_release_checksums_file`（41） |

---

## 前置事实核对（写计划时在本分支只读核对，执行者不必重复，Task 1 只核对"可能已变"的项）

| 事实 | 来源 |
|---|---|
| workspace 当前没有 `crates/client`、`crates/cli`、`clients/`、`deploy/`、`.github/`、`deny.toml`；`xtask deps` 已识别 `litellm-client`、`litellm-cli`、`litellm-sandbox-runner`、`litellm-license-signer` | 根 `Cargo.toml` members 与 `xtask/src/deps.rs` 的 `layer_of`、`Layer::Client`、`Layer::Cli`，规则 `Client => Util \| Protocol`、`Cli => Util \| Client` |
| C 轨（`.worktrees/rust-rewrite-trackc`）已有 `.github/workflows/saml-xmlsec1-crosscheck.yml`、`deny.toml`、`vendor/`，合入 A 轨前本分支没有它们 | C 轨目录核对 |
| 现有 xmlsec1 作业用 `curl` 下载 `rustup-init` 且**不校验 SHA-256**，`actions/checkout@v4` 按标签而非 SHA 引用，与 AGENTS.md 的供应链规则不符 | 该工作流文件，Task 7 修正 |
| `litellm-server` 子命令只有 `check-config` 与 `schema-hash`，**没有** `db init`、`healthcheck`、`drain`；设计 §8.27.4 要求 `db init`，`schema.sql` 末行 `INSERT INTO schema_meta ... :'schema_sha256'` 使用 psql 变量，不能原样执行 | `crates/server/src/cli.rs`、`scripts/schema.sql` 第 630 行、`xtask/src/db.rs` 以 `psql -v schema_sha256=…` 应用 |
| 退出码：0 正常，1 其他，2 配置，3 `schema_meta` 不一致，4 依赖失败 | `crates/server/src/startup.rs` 的 `Exit`，`adr_013` |
| `/health/live`、`/health/ready` 无认证；`/health/drain` 仅在配置了 `[server] drain_token` 时存在，请求头 `X-Drain-Token`，等待最长 `drain_timeout`；`/health/backlog`、`/health/shared-status` 需 drain token 或 platform_admin | `crates/api-http/src/ops.rs` |
| 示例配置的 secret 引用环境变量：`LITELLM_PG_URL`、`LITELLM_PG_LISTEN_URL`、`LITELLM_REDIS_URL`、`LITELLM_KEK_K1`、`LITELLM_DRAIN_TOKEN`、`LITELLM_MASTER_KEY`；默认 `shutdown_grace = "30s"`、`drain_timeout = "30s"`、`postgres.pools.close_timeout = "30s"`，监听 `0.0.0.0:4000` | `config/litellm.example.toml` |
| `litellm_protocol::models::{ModelList, Model, LitellmModelInfo}` 已含 `x_litellm`；`litellm_util::framer::sse::{SseCodec, SseEvent, decode_all}` 与 `litellm_util::secret::SecretValue` 可被 client 复用 | `crates/protocol/src/models.rs`、`crates/util/src/` |
| 测试支架：`ServerProcess`、`live::{mode, evaluate, skip_log, require}` 在 `tests/test_suite/src/`；`tests/test_suite/sdk/` 是 Node 项目先例 | `tests/test_suite/src/{server.rs, live.rs}` |
| `Cargo.lock` 同时含 `ring 0.17.14` 与 `aws-lc-sys 0.47.0`；`sqlx` 特性为 `tls-rustls-ring-native-roots`，`reqwest` 为 `rustls-tls-native-roots` | 根 `Cargo.toml`、`Cargo.lock` |
| 本机已有 `node`、`cargo-audit 0.21.2`、`cargo-deny 0.18.4`；没有 docker、helm、kubeconform、hadolint、go、cosign、syft | `which` 核对 |
| K8s Service endpoint 只用 DNS，不访问 K8s API，不需要 RBAC | 设计 §8.14.1 旧行为核实段 |

## 开放决策（设计无明确判据，按推荐执行，用户可推翻）

| 编号 | 决策点 | 选项 | 推荐与理由 | 影响任务 |
|---|---|---|---|---|
| OD-1 | CI 托管位置（路线图对照表第 11 条遗留，设计 §11 未指定） | GitHub Actions、GitLab CI、只交付 xtask 命令 | **GitHub Actions**。C 轨已为 adr_034 落地 `.github/workflows/saml-xmlsec1-crosscheck.yml` 并被接受，仓库主机是 GitHub（PR 模板与 issue 模板都在 `.github/`），再引入第二套 CI 没有收益。所有门禁仍然是可在任何 CI 调用的 `xtask` 命令，工作流只做编排。**路线图要求先向用户确认再落地，所以这条不按推荐直接执行**：Task 1 Step 8 先问用户，确认前 Task 4、6、7、33、42a 不开工 | 4、6、7、33、42a（2026-11-12 用户裁定"CI later, not now"，五个任务推迟，见 E-OD1-1） |
| OD-2 | OpenAPI 到 client 类型与方法的生成方式 | (a) `progenitor`（对 3.1 支持不完整）；(b) `typify` 生成 schema 类型，`xtask` 另生成操作表（operationId、方法、路径模板、请求与响应类型名），手写一层泛型调用；(c) 完全自写生成器 | **(b)**。设计要求"生成物纳入版本控制，CI 校验与 OpenAPI 一致"，没有规定工具。(b) 只依赖成熟的类型生成，操作表由本仓库的 xtask 控制，不被 3.1 支持度卡住，方法层手写量小（泛型 `call::<Op>`） | 10 |
| OD-3 | CLI 退出码表（设计无定义） | 只有 0 与 1；按失败类别区分 | **区分**：0 成功，1 未分类，2 用法错误（clap 默认），3 未登录或令牌失效，4 权限不足（403），5 未找到（404），6 版本冲突或前置条件失败（409、412），7 网络或服务端不可用（含 5xx、429）。脚本与 CI 需要据此分支，且不与 `litellm-server` 的 0 至 4 混用（二者是不同二进制） | 13 |
| OD-4 | CLI 输出格式（设计无定义） | 只 JSON；`table` 与 `json`；再加 yaml | **`--output table\|json`**，stdout 是 TTY 时默认 `table`，否则 `json`。不做 yaml（无调用方，YAGNI）。`json` 输出是网关响应的原样字段，供 `jq` 使用 | 13 |
| OD-5 | CLI 凭证后端的 `keyring` 特性与静态链接 | Linux 用 Secret Service（`sync-secret-service`，需要 D-Bus 与系统库）；Linux 用内核 keyutils（`linux-native`，无系统库）；两者并用 | **macOS 用 `apple-native`，Windows 用 `windows-native`，Linux 默认 0600 文件存储，不用 `linux-native`**。`keyring` 的 `linux-native` 是内核会话密钥环，重启即失效，30 天的 refresh token 会静默丢失，不能作为默认。Secret Service 是否与 musl 静态链接真冲突**不凭推断下结论**：Task 14 在加依赖后用 `cargo tree -p litellm-cli -e normal` 与 `cargo check --target x86_64-unknown-linux-musl -p litellm-cli` 实证 `keyring` 3.x 的 `async-secret-service`（`zbus`，不需要 `libdbus`）与 `sync-secret-service` 各自是否引入系统库或使 musl 构建失败，再把实证结果写进 Task 14 提交正文与 ADR。若 `async-secret-service` 在 musl 下可行，Linux 默认顺序为 Secret Service 其次 0600 文件，否则只用文件。Windows 上 0600 无意义，`FileStore` 在 Windows **不提供**：只用 Credential Manager，不可用时报错并提示使用 `LITELLM_API_KEY`。设计 §8.27.1 写了 Secret Service，此处按实证结果收窄或保留，Task 43 回写 | 14、42b |
| OD-6 | `litellm-server` 增加 `healthcheck` 与 `drain` 子命令（设计只写了 `db init`、`check-config`） | 不加（distroless 无 shell 与 curl，compose 无法写 exec 健康检查，preStop 无法带 secret）；加 `healthcheck`；两个都加 | **两个都加**：`healthcheck [--ready]` 对回环地址 GET `/health/live` 或 `/health/ready`，退出码 0 或 1，用 tokio 的 TCP 写 HTTP/1.1，不新增依赖。`drain` 从环境变量 `LITELLM_DRAIN_TOKEN` 读 token，调用回环 `/health/drain`。理由：K8s 的 `httpGet` 探针不需要它们，但 Docker `HEALTHCHECK`、compose 与 preStop（token 不能以明文写进 Pod spec 的 `httpHeaders`）都需要。若被否决，compose 去掉健康检查依赖，chart 的 `drain.enabled` 默认关闭且文档写明限制 | 3、32、35、38 |
| OD-7 | Terraform provider 验收的网关来源 | testcontainers 中的网关（设计原文，需要 Docker）；`test_suite` 用 `ServerProcess` 拉起网关并把地址与 key 传给 `go test` | **默认 `ServerProcess`**，testcontainers 变体写成 live 用例（E-LIVE-1，skip）。本机有 PG 与 Redis 但没有 Docker，`ServerProcess` 路径可在本机跑（装有 Go 之后），与设计"`test_suite` 为唯一入口"一致。偏离设计字面，Task 31 写回 | 31 |
| OD-8 | 镜像签名与 SBOM | cosign keyless（GitHub OIDC，无长期密钥）；cosign 自管密钥；不签名。SBOM 用 CycloneDX 或 SPDX | **cosign keyless 加 CycloneDX（`syft` 生成镜像 SBOM，`cargo-cyclonedx` 生成源码级 SBOM）**。无长期私钥可泄露，验证者用 `cosign verify` 对照工作流身份。**需用户确认**使用 GitHub 仓库的 OIDC 与 Rekor 公共日志，默认工作流写好但不触发发布 | 33、42 |
| OD-9 | 对外发布目的地与账号 | crates.io、VS Code Marketplace 与 Open VSX、Terraform Registry（需要 GPG 签名密钥与注册）、Homebrew tap 仓库、OCI registry（镜像与 chart） | **默认只构建，不发布**。每个目的地都需要用户的账号、令牌或密钥，计划只交付"构建出可发布产物 + 发布工作流（`workflow_dispatch`，带 `publish: false` 默认值）+ 发布清单"，实际发布由用户确认后手动触发。`litellm-client` 的 crates.io 发布整体推迟（OD-16），本阶段不跑 `cargo publish`，也不跑其 dry-run | 12、27、30b、41、42a |
| OD-10 | 变更日志工具（设计只说发布与版本，未指定） | `git-cliff`（按 conventional commits 生成）；自写 `xtask changelog`；手写 | **`git-cliff`**，钉版本并校验 SHA-256，只在 CI 的发布工作流里运行，`cliff.toml` 入库，`CHANGELOG.md` 由发布工作流生成并提交到 Release 说明，不手写。提交信息已是 conventional commits，不重复造工具。需用户确认引入该工具（**[收尾核对 2026-12-05]** 已获批 2026-11-16，UD-55，见 `adr_044`；发布工作流尚未运行，Task 42b 未做） | 42 |
| OD-11 | CLI 对非 TLS 的远端 base URL | 允许并警告；拒绝；拒绝但允许显式开关 | **拒绝**非回环主机的 `http://`（`ClientError::InsecureTransport`），回环地址放行以便本地 compose 与测试，判定只认字面 `127.0.0.0/8`、`::1` 与字面名 `localhost`，**不做任何 DNS 解析判定**（解析结果在连接时可变，存在 TOCTOU 与 DNS 重绑定，裁定 E-T8-1，2026-11-12，与 VS Code 扩展的 E-T26-2 一致），其余一律必须 `https://`，`localhost.evil.test` 这类名字被拒绝。显式开关等于"可被静默关闭 TLS"，违反安全要求 S4。需要明文内网网关的用户在前面放 TLS 终结 | 8、13 |
| OD-12 | 版本号 | 一律 `0.1.0` 到 GA；client 与 API 主版本绑定后 `1.0.0` | **P12 门禁前全部 `0.y.z`**（workspace 当前 `0.1.0`，`publish = false`）。设计规定 client 主版本与 HTTP API 主版本绑定（`/admin/v1` 即主版本 1），因此 GA 发布时 `litellm-client` 为 `1.0.0`，CLI 与 server 同步到 `1.0.0`。`xtask release-check` 断言 client 主版本等于 OpenAPI 路径前缀的主版本 | 12、42 |
| OD-13 | Windows 目标 | 编译并测试；只编译；不做 | **只编译**（`x86_64-pc-windows-msvc`，CLI 二进制随 Release 发布，设计 §8.27.4 列出），不做运行测试，因为没有 Windows 环境，登记欠账 P11-G8。keyring 用 `windows-native` | 42 |
| OD-14 | AWS 与 GCP 部署模块的计算目标（设计 §8.27.3 只说保留旧模块的托管 PG、Redis、负载均衡、IAM 与 secret） | AWS：ECS Fargate 或 EKS。GCP：Cloud Run 或 GKE | **ECS Fargate 与 GKE（待 Task 40 核对后可改）**。ECS 的 `stopTimeout` 上限与 Cloud Run 的终止宽限都必须以官方文档核对并引用来源与核对日期，据评审 Cloud Run 终止宽限约 10 秒且不可配置（**未实证**），而最坏关停约 100 秒（默认值）无法覆盖。Task 39、40 先核对再定：Fargate 上限不足则 AWS 改 EKS（用 Helm chart，不另写模块）或在 README 明确降级并拒绝超限组合；Cloud Run 不成立则 GCP 改 GKE（同样用 Helm chart）或明确降级。不得在未核对时把默认值写成"足够" | 39、40 |
| OD-15 | `litellm-server db init` 在已初始化库上的行为（设计写"库非空时拒绝执行"） | 非空一律拒绝（退出 2）；非空且 `schema_meta` 哈希等于本二进制时幂等成功（退出 0，不执行任何语句），其他非空库才拒绝 | **幂等成功**。distroless 没有 shell，compose 的 `db-init` 服务无法写"失败也继续"，若一律拒绝则第二次 `compose up` 因 `service_completed_successfully` 失败。幂等分支不执行任何 DDL，"升级不运行 DDL"与"不属于本 schema 的库拒绝"两条设计意图都保持。`init` 在事务内先取 `pg_advisory_xact_lock`（固定常量键）使两个副本同时首装时只有一个执行建表，另一个等锁后看到已初始化并幂等成功。`db init` 与 `check-config` 走同一份完整配置加载（`config::load`），因此 `db-init` Job 或服务必须拿到配置里全部 `secret://env/*` 引用的环境变量，chart 与 compose 把它们一并注入。偏离设计字面（"非空拒绝"），Task 43 回写 | 2、36、38 |
| OD-16 | `litellm-client` 的发布方案（设计 §2.2 与 §8.27.1 自相矛盾：内部 crate 不发布，client 却只依赖 `litellm-protocol` 与 `litellm-util`，`cargo publish -p litellm-client` 必败） | A 发布 protocol 与 util 并承担其稳定性；B client 自带数据面类型，不依赖 protocol；C 推迟 | **本阶段 C（控制方裁定）**：发布整体推迟，默认只构建不发布，发布须用户确认。A 与 B 需**设计方裁定**，不在本阶段做。Task 12 只做 `cargo package --list` 与依赖闭包断言 | 12、42a |
| OD-17 | 交付物用哪个编译 profile（根 `Cargo.toml` 同时有 `release`（fat LTO）与 `release-fast`，`adr_007` 的门槛在 `release-fast` 上测） | `release`；`release-fast` | **`release-fast`**，所以"被门禁测过的"就是"发布出去的"，也符合用户规则。`release-fast` 继承 `release` 但 `incremental = true`、`lto = "thin"`，可复现构建须在工作流设 `CARGO_INCREMENTAL=0`（Task 42a）。若要换成 fat LTO，须先在 `adr_007` 基准环境上重测门槛，属 P12 | 32、42a |

---

## 文件结构（本计划创建或修改）

```
Cargo.toml                                   # Modify: members 加 crates/client、crates/cli；workspace.dependencies 加新依赖（共享文件）
Cargo.lock                                   # 共享文件
deny.toml                                    # 来自 C 轨；Modify（Task 4、5）
crates/
├── client/                                  # Create（Task 8 至 12）：litellm-client
│   ├── Cargo.toml、clippy.toml（crate 级，保留 TLS 禁令）
│   ├── openapi/admin-v1.json                # P10 导出的 OpenAPI 快照（Task 10）
│   └── src/{lib.rs, builder.rs, error.rs, auth.rs, page.rs, write.rs, admin/{mod.rs, generated.rs, ops.rs}, data/{mod.rs, chat.rs, models.rs, utils.rs, sessions.rs}}
├── cli/                                     # Create（Task 13 至 25）：litellm-cli，bin `litellm`
│   ├── Cargo.toml
│   └── src/{main.rs, cmd/{mod.rs, config.rs, auth.rs, keys.rs, models.rs, tenancy.rs, http.rs, chat.rs, agents.rs, configure.rs, updown.rs, statusline.rs, debug.rs, admin.rs, autoroute.rs, completion.rs}, store/{mod.rs, keyring.rs, file.rs}, output.rs, exit.rs, oauth/{mod.rs, pkce.rs, device.rs}, settings/{claude.rs, codex.rs, undo.rs}}
├── server/src/{cli.rs, main.rs, startup.rs}  # Modify（Task 2、3）：db init、healthcheck、drain
└── infra-postgres/src/{schema.rs, build.rs}  # Modify（Task 2）：嵌入 schema.sql 正文与 init 入口
xtask/src/{main.rs, openapi_client.rs, zero_python.rs, release_check.rs}   # Modify/Create（Task 10、12、34）
clients/
├── vscode/                                  # Create（Task 26、27）：package.json、package-lock.json、tsconfig.json、src/、test/
└── terraform-provider-litellm/              # Create（Task 28 至 31）：go.mod、go.sum、main.go、internal/{provider, resources, datasources}
deploy/
├── docker/{Dockerfile, Dockerfile.cli, .dockerignore}                       # Task 32
├── helm/litellm/{Chart.yaml, values.yaml, values.schema.json, templates/*, files/}   # Task 35、36
├── compose/{compose.yaml, .env.example, otel-collector.yaml}                # Task 38
├── terraform/{aws, gcp}/                                                    # Task 39、40
├── homebrew/litellm.rb                                                      # Task 41
└── prometheus/rules/litellm-slo.yaml        # P8 Task 36 创建，chart 引用，不复制（SSOT）
.github/workflows/{ci-linux.yml, supply-chain.yml, image.yml, release.yml, saml-xmlsec1-crosscheck.yml*}   # Task 6、4、33、42、7（*已存在于 C 轨）
cliff.toml                                   # Create（Task 42b）
tests/test_suite/
├── Cargo.toml、suite/main.rs                # Modify（共享文件）：登记 client、cli、deploy 模块
├── src/live.rs                              # Modify（Task 6）：require_tools
├── suite/{client, cli, deploy, xtask}/      # Create/Modify
└── ../../docs/superpowers/live-acceptance-register.md   # Modify（Task 43）
docs/adrs/adr_043_single_crypto_provider.md   # Create（Task 5）；adr_044_delivery_and_release.md（Task 42b）。编号由控制方预分配，P8 已钉 adr_040 至 adr_042
```

## 并行性与共享文件冲突清单

| 泳道 | 任务 | 独立性 |
|---|---|---|
| E 服务端与 CI 前置 | 1 至 7 | 先行。Task 2、3 改 `crates/server`，与 P9、P10、P12 同批改 `cli.rs`、`startup.rs`，**必须串行合并**，冲突时以并集为准并重跑 `cargo check` |
| A client 与 CLI | 8 至 25 | 串行链（同一 crate、同一 `Cargo.lock`）。Task 8 后 CLI 任务 14 至 25 内部只有 Task 16 至 18（keys、models、tenancy）、19（chat）、23 至 25 彼此无依赖，仍因共享 `crates/cli/src/cmd/mod.rs` 与 `Cargo.lock` 而**顺序合并** |
| B VS Code 扩展 | 26、27 | 只依赖 Task 1 与 `/v1/models` 契约，不碰 Cargo，**可与 A 并行** |
| C Terraform provider | 28、29a、29b、30a、30b、31 | 只依赖 OpenAPI 快照（Task 10 之后）与 Go 工具链，不碰 Cargo，**可与 A 并行**；Task 31 修改 `tests/test_suite` |
| D 部署产物 | 32 至 42 | 32、35、36、38 至 41 是纯文件加 Rust 静态测试，互相独立；33、42 改 `.github/workflows/`，与 6、7、4 的文件名不同但共享目录；34 改 `xtask` |
| 汇合 | 43 | 全部之后 |

**共享文件冲突清单**：根 `Cargo.toml` 与 `Cargo.lock`（Task 8、13、14、15、19、20 加依赖与 members，一律加法，`Cargo.lock` 冲突时取并集后 `cargo check` 重新生成）；`tests/test_suite/Cargo.toml` 与 `suite/main.rs`（每个新模块一行 `mod`，加法）；`xtask/src/main.rs`、`xtask/Cargo.toml`、`tests/test_suite/suite/xtask/mod.rs`（Task 10、12、34 加子命令、依赖与模块登记，与 P10、P12 共享，一律加法）；`deny.toml`（Task 4、5 修改）；`.github/workflows/`（按文件名分，Task 7 修改 C 轨既有的 xmlsec1 作业，Task 10 往 Task 6 的 `ci-linux.yml` 加一步，其余各建自己的文件）；`deny.toml`（Task 4、5 修改，其他不碰）；`config/litellm.example.toml`（本阶段不修改）；`docs/superpowers/live-acceptance-register.md` 与设计文档（只在 Task 43 修改）；`crates/server/src/{cli.rs, main.rs, startup.rs}`（只在 Task 2、3）。

---

## 标准步骤

任务里写作"Step 2 至 5：标准步骤"的，含义如下，不再逐任务重复。**红灯**：`lockf -k /Users/aidenpan/RustroverProjects/litellm/.worktrees/.cargo-compile.lock cargo check --profile release-fast -p litellm-test-suite --tests`，期望因新用例引用的符号或文件不存在而失败（只含 Node、Go、文件检查的用例，红灯为运行期失败，不需要编译）。**实现**：按任务的 Interfaces 写代码，迭代期只用 `cargo check --profile release-fast -p <crate>`。**绿灯**：先 `cargo fmt --all -- --check`、`cargo clippy --profile release-fast -p <crate> -- -D warnings`、`xtask zero-python`、`xtask deps`，需要 `ServerProcess` 的任务先 `cargo build --profile release-fast -p litellm-server`，最后一次 `lockf -k … cargo test --profile release-fast --test test_suite <过滤词>`，期望全部 passed，被 skip 的用例名逐条列入提交正文。**Commit**：只 `git add` 本任务的文件，提交信息按 Global Constraints 的格式。

---

### Task 1: 入口核对（不写代码，不编译）

**Files:** Modify: 本计划的"执行期回写"表（文末），无其他文件。

**Interfaces:**
- Consumes: P10 的退出报告与计划，P7 Task 25 至 28 的交付，C 轨合入状态。
- Produces: 一张"入口核对记录"，列出下列每项的实际路径或名称，后续任务以它为准。

- [x] **Step 1: 核对 P10 交付并记录实际名称**：管理 API 根路径（`/admin/v1`）、OpenAPI 文档的导出方式与路径（HTTP 路由或 `litellm-server` 子命令）、错误信封类型名与字段（`AdminError`）、`If-Match` 与 `Idempotency-Key` 的头名、游标分页的参数与响应字段名、`keys`、`model-groups`、`deployments`、`teams`、`users`、`orgs`、`credentials`、`router-profiles`、`system/kek`、`sessions/{id}/request-logs`、`request-logs/{id}/body` 的路径与方法、`/admin/v1/me`。缺哪项就把依赖它的任务标"阻塞于 P10"，不降低标准。
- [x] **Step 2: 核对数据面**：`GET /v1/models` 的 `x_litellm`（P3 Task 25 已含）、`/v1/utils/{token_counter,tokenize,detokenize,cost,supported_params,transform_request}` 与 `POST /v1/messages/count_tokens`（P4）。`GET /v1/sessions/{session_id}/summary`（设计 §8.27.1 的 statusline 依赖）在 P3 至 P10 的计划里**没有归属**，控制方裁定归 P8（§8.26.3 的 Redis 会话摘要），P8 计划将新增一个任务提供它，编号待回填。该任务是 **P11 的入口阻塞项**：未交付时 Task 23 不开工，不得让其用例永久 skip。在回写表登记"依赖 P8 新增任务，待回填编号"。
- [x] **Step 3: 核对 P7 授权服务器与 cli_login key 的签发契约**：`GET /.well-known/litellm-cli-auth` 的字段（`contract_version`、`issuer`、各 endpoint、`code_challenge_methods_supported = ["S256"]`）、`POST /register`（CLI 客户端只允许 loopback redirect）、`/authorize`、`/token`（含 `device_code` 与 `refresh_token` grant）、`/revoke`、`POST /oauth/device_authorization`。再逐项核对 P10 计划：用 CLI 的 OAuth 令牌调用 `POST /admin/v1/keys` 时，如何落成 `api_keys.origin = cli_login`（由令牌的客户端类型推出，还是请求字段）、该 key 的 scope 如何受限（不得超过令牌 scope，不得含管理 scope）、key 的 owner 与 TTL、同一用户同一 `integration:<agent>:<host>` 名称的复用与去重规则。P10 计划目前只在 `CHECK` 里提到 `cli_login` 这个取值，**签发契约缺失则登记为 P10 缺口**，Task 19、20、22 标"阻塞于 P10 的 cli_login 签发契约"。
- [x] **Step 4: 核对合入状态**：C 轨是否已合入（`.github/workflows/saml-xmlsec1-crosscheck.yml`、`deny.toml`、`vendor/`、`docs/adrs/adr_034_*.md` 存在）。未合入时 Task 4、5、7 的输入缺失，标"阻塞于 C 轨合入"，由控制方先合并。
- [x] **Step 5: 确认 OD-1 至 OD-17 的当前状态**（用户是否推翻过推荐），把结果写入回写表。
- [x] **Step 6: 核对 `xtask` 的 OpenAPI 导出命令**：P10 若交付了导出命令（预期名 `xtask openapi`），Task 10 的快照由它产出并复制，不再另写第二个导出器，`xtask openapi-client` 只负责从快照生成 client。记录实际命令名与输出路径。
- [x] **Step 7: 固化"Terraform 资源与数据源清单"**：从 P10 的实际资源列出一张表（Terraform 名、OpenAPI 路径、归属族：租户族、模型族、凭证与访问族、工具与集成族、数据源），写入回写表，Task 29a、29b、30a、30b 只实现表中本族的行，旧 provider 的名称只作线索，P10 没有的资源不进表。
- [x] **Step 8: 向用户确认 CI 托管位置（OD-1）**：路线图对照表第 11 条要求先确认再落地，推荐 GitHub Actions。**在用户确认前，Task 4、6、7、33、42a 不开工**（它们都创建或修改 `.github/workflows/`）。
- [x] **Step 9: 记录欠账组号起点**：读取 `docs/superpowers/live-acceptance-register.md` 与 P7 至 P10 计划已占用的最大 G 号 N，Task 43 把 P11-G1 起顺排为 G(N+1) 起，不重叠。
- [x] **Step 10: Commit** `docs(p11): record entry gate findings in the p11 plan`（只改本计划文件）。

---

### Task 2: `litellm-server db init`（空库首装，设计 §8.27.4）

**Files:**
- Modify: `crates/infra-postgres/build.rs`（除哈希外导出 `OUT_DIR` 下的 schema 正文）、`crates/infra-postgres/src/schema.rs`、`crates/server/src/{cli.rs, main.rs, startup.rs}`
- Test: `tests/test_suite/suite/infra_postgres/schema_init.rs`（并在该目录 `mod.rs` 登记）、`tests/test_suite/suite/server/db_init.rs`

**Interfaces:**
- Consumes: `litellm_infra_postgres::schema::{SCHEMA_SHA256, verify_schema, SchemaError}`、`PgPools`、`scripts/schema.sql`（末行 `INSERT INTO schema_meta (id, schema_sha256) VALUES (1, :'schema_sha256');` 是 psql 变量，`xtask db-reset` 以 `psql -v schema_sha256=<hash>` 应用）。
- Produces: `litellm_infra_postgres::schema::{SCHEMA_SQL: &str /* 编译期内嵌，不含末行的 psql 变量语句 */, init_empty(pool: &PgPool) -> Result<InitOutcome, InitError>, apply_schema(pool: &PgPool, body: &str, sha256: &str) -> Result<InitOutcome, InitError> /* init_empty 以常量调用它，测试可传入末句必然失败的正文 */}`；`InitOutcome::{Created, AlreadyInitialized}`；`InitError::{NotEmpty { tables: usize }, Db(sqlx::Error)}`；`litellm-server db init`（clap 子命令 `Command::Db { action: DbAction::Init }`），退出码沿用 `Exit`：`Created` 与 `AlreadyInitialized` 为 0，库非空且不属于本 schema 为 2（提示 §9 的重建流程），连接失败 4。
- 规则（OD-15）：`public` 模式没有任何用户表时，在**一个事务**内执行内嵌正文并写 `schema_meta`（哈希来自 `SCHEMA_SHA256`），返回 `Created`；非空且 `schema_meta` 哈希等于本二进制时不执行任何语句，返回 `AlreadyInitialized`；其余非空库返回 `NotEmpty`。升级路径不存在。`schema.sql` 含 PL/pgSQL `$$` 函数体，不得按分号切分，必须用简单查询协议整体执行（`sqlx::raw_sql`），这是仓库 clippy 对动态 SQL 禁令的**唯一**例外，只能对编译期常量使用，`apply_schema` 上加带理由的 `#[allow(clippy::disallowed_methods)]`。

- [x] **Step 1: 写失败测试**：`infra_postgres::schema_init::init_on_empty_database_creates_schema_and_verify_passes`（空库 init 得 `Created`，`verify_schema` 为 `Ok`）、`infra_postgres::schema_init::second_init_is_a_noop_and_executes_no_statements`（再次 init 得 `AlreadyInitialized`，表集合与 `schema_meta` 行不变）、`infra_postgres::schema_init::init_refuses_foreign_non_empty_database_and_changes_nothing`（先建一张无关表，得 `NotEmpty`，库中表集合不变）、`infra_postgres::schema_init::init_is_atomic_on_failure`（对 `apply_schema` 传入末句必然失败的正文，之后库仍无任何表）、`infra_postgres::schema_init::init_result_equals_xtask_db_reset_template`（对同一份 `schema.sql`，`init_empty` 产生的 `information_schema.columns` 与 `xtask db-reset tpl` 的模板库逐列一致）、`infra_postgres::schema_init::two_concurrent_inits_create_once_and_both_succeed`（两个连接同时 `init_empty`，一个 `Created` 一个 `AlreadyInitialized`）、`server::db_init::config_flag_is_accepted_after_the_subcommand`（`db init --config <f>` 与 `--config <f> db init` 都被接受）、`server::db_init::needs_the_full_config_and_its_secret_env_vars`（缺 `secret://env/*` 变量时退出 2）、`server::db_init::cli_exits_0_on_empty_and_on_repeat_2_on_foreign_4_on_unreachable`（`ServerProcess` 子命令，参数 `db init`，以退出码断言）、`infra_postgres::schema_init::embedded_body_is_schema_sql_minus_its_trailing_psql_statement`（读 `scripts/schema.sql`，断言它以该 psql 语句结尾，且 `SCHEMA_SQL` 等于去掉该语句后的正文，改动 `schema.sql` 末尾使二者不再一致时失败）。
- [x] **Step 2: 红灯**：`cargo check --profile release-fast -p litellm-test-suite --tests`，期望编译失败（符号未定义）。
- [x] **Step 3: 实现** `build.rs` 在 `OUT_DIR/schema_body.sql` 写入去掉末行 psql 语句后的正文并保持 `LITELLM_SCHEMA_SHA256` 不变（哈希仍对**原始文件**计算，与 `xtask` 一致）；`schema.rs` 增 `SCHEMA_SQL = include_str!(concat!(env!("OUT_DIR"), "/schema_body.sql"))`、`apply_schema` 与 `init_empty`；`cli.rs` 加 `Db` 子命令，并把 `--config` 改为 `global = true`（现状 `crates/server/src/cli.rs` 的 `--config` 与 `--role` 只在顶层，`litellm-server db init --config <f>` 会被 clap 拒绝，而 distroless 镜像里没有默认的 `./litellm.toml`，所有 exec 形式都必须显式带路径）；`main.rs` 分派；`startup.rs` 增 `db_init(path: &Path) -> ExitCode`：先走 `config::load(path)` 的完整配置加载与 secret 解析（与 `check-config`、启动同一口径，配置错误退出 2，不另写一套只读 `postgres.url` 的解析），再只连接 PG 执行 `init_empty`，不启动其余步骤。`apply_schema` 在事务开头执行 `SELECT pg_advisory_xact_lock($1)`（`sqlx::query!`，键为 `schema.rs` 中的命名常量），使两个副本并发首装时串行化。`build.rs` 断言 `scripts/schema.sql` 的最后一条非空语句恰为 `INSERT INTO schema_meta (id, schema_sha256) VALUES (1, :'schema_sha256');`，否则返回错误使编译失败（防止 `schema.sql` 末尾改动后静默内嵌错误正文）。
- [x] **Step 4: 构建与测试**：`cargo build --profile release-fast -p litellm-server`，再过滤测试 `infra_postgres::schema_init server::db_init`，期望 PASS。
- [x] **Step 5: Commit** `feat(server): add db init for empty databases` 正文说明升级不运行 DDL、OD-15 的幂等分支、`raw_sql` 例外的理由。

---

### Task 3: `litellm-server healthcheck` 与 `drain`（OD-6）

**Files:**
- Modify: `crates/server/src/{cli.rs, main.rs, startup.rs}`（新增 `crates/server/src/probe.rs`，Create）
- Test: `tests/test_suite/suite/server/probe.rs`

**Interfaces:**
- Consumes: 引导配置的 `server.listen`、`server.drain_timeout`、环境变量 `LITELLM_DRAIN_TOKEN`；`/health/live`、`/health/ready`、`/health/drain`（头 `X-Drain-Token`）。
- Produces: `litellm-server healthcheck [--ready]`：对 `server.listen` 的回环地址发 `GET /health/live`（`--ready` 时 `/health/ready`），HTTP 200 退出 0，其他或连接失败退出 1，总超时 3 秒，不打印 token 或响应体。`litellm-server drain`：读取 `LITELLM_DRAIN_TOKEN`，缺失退出 2，`GET /health/drain` 带 `X-Drain-Token`，响应 200 退出 0，401 或 429 退出 1，等待时长以服务端 `drain_timeout` 为界再加 5 秒客户端余量。两者用 `tokio::net::TcpStream` 写最小 HTTP/1.1 请求，不新增依赖，`listen` 为 `0.0.0.0` 或 `::` 时改连 `127.0.0.1` 或 `::1`。
- **调用形式与配置解析（评审修订）**：distroless 镜像没有默认配置路径，所有 exec 形式显式带路径：`["/litellm-server","--config","/etc/litellm/litellm.toml","healthcheck"]` 与 `["/litellm-server","--config","/etc/litellm/litellm.toml","drain"]`（`--config` 在 Task 2 已改为 `global`）。这两个子命令**只解析配置的 `[server]` 表**（`toml::Table` 取 `server.listen` 与 `server.drain_timeout`，后者用 `humantime`），不走完整配置加载，也不解析任何 `secret://` 引用，因此探针不依赖 PG、Redis、KEK 等环境变量，配置里其他表的错误不影响探针。
- 若 OD-6 被否决：删除本任务，Task 32、35、38 按各自"若 OD-6 否决"分支处理。

- [x] **Step 1: 写失败测试**：`server::probe::healthcheck_is_0_when_live_and_1_when_port_closed`、`server::probe::healthcheck_ready_flag_is_1_while_not_ready_and_0_when_ready`（用 `ServerProcess` 的启动阶段与就绪后各测一次）、`server::probe::drain_without_env_token_exits_2`、`server::probe::drain_with_right_token_exits_0_and_wrong_token_exits_1`、`server::probe::drain_token_is_never_printed_to_stdout_or_stderr`（Review Focus 与 S3）、`server::probe::wildcard_listen_address_connects_to_loopback`、`server::probe::healthcheck_works_without_any_secret_env_vars_set`（配置里含 `secret://env/*` 引用而变量全部未设，仍返回 0）、`server::probe::config_flag_is_accepted_after_the_subcommand`、`server::probe::missing_server_table_exits_2_with_a_message_naming_the_key_path`。
- [x] **Step 2: 红灯**：`cargo check -p litellm-test-suite --tests` 失败。
- [x] **Step 3: 实现** `probe.rs`：`pub(crate) async fn healthcheck(config: &Path, ready: bool) -> ExitCode` 与 `pub(crate) async fn drain(config: &Path) -> ExitCode`，`cli.rs` 加 `Healthcheck { #[arg(long)] ready: bool }` 与 `Drain`。
- [x] **Step 4: 构建与测试**：`cargo build --profile release-fast -p litellm-server` 后过滤 `server::probe`，期望 PASS。
- [x] **Step 5: Commit** `feat(server): add healthcheck and drain subcommands for distroless images`。

---

### Task 4: 依赖审计工具与 CVSS 4.0 公告（承接 P6 Task 33 登记项）

**状态（2026-11-12）：用户裁定"CI later, not now"，本任务推迟，不开工。不创建 `.github/workflows` 与任何 CI 配置，门禁只以 `xtask` 命令存在。见 E-OD1-1。**

**Files:**
- Modify: `deny.toml`（C 轨合入后存在）
- Create: `.github/workflows/supply-chain.yml`
- Test: `tests/test_suite/suite/deploy/audit.rs`（Create，目录 `deploy/mod.rs` 登记）

**Interfaces:**
- Consumes: 本机 `cargo-audit 0.21.2`、`cargo-deny 0.18.4`（本机已装），`Cargo.lock`。
- Produces: 一个结论与一个门禁。结论：当前版本能否解析带 CVSS 4.0 的公告。门禁：`supply-chain.yml` 以**钉死版本**的工具跑 `cargo deny check` 与 `cargo audit`，工具安装采用 `cargo install --locked --version <X> <crate>`（crates.io 校验和由 cargo 验证，满足"钉版本"）或下载预编译包并校验 SHA-256，不用管道执行脚本。

- [ ] **Step 0: 前置检查点**：确认 Task 1 Step 8 已取得用户对 CI 托管位置（OD-1）的确认，未确认不开工。
- [ ] **Step 1: 写失败测试**：`deploy::audit::every_deny_ignore_entry_has_reason_and_review_date`（解析 `deny.toml` 的 `[advisories] ignore`，每条必须有 `id` 与非空 `reason`，且 `reason` 含 `YYYY-MM-DD` 形式的复核日期，或含短语 `no patched release exists`，后者允许 C 轨 `deny.toml` 中 RUSTSEC-2023-0071 的既有英文理由）、`deploy::audit::workflow_installs_pinned_audit_tools`（解析 `supply-chain.yml`，断言安装命令含 `--locked --version` 或 `sha256sum -c`，且不含 `| sh`、`| bash`）。
- [ ] **Step 2: 红灯**：`cargo check -p litellm-test-suite --tests` 失败（文件未建时用例先写，工作流文件缺失则运行期红）。
- [ ] **Step 3: 复现问题并记录证据**：运行 `cargo audit` 与 `cargo deny check advisories`，把对 CVSS 4.0 公告的报错原文写进提交正文。若两者均能解析，结论写"无需处理"，仍交付工作流。
- [ ] **Step 4: 若不能解析**：先查两个工具的最新稳定版本是否已支持 CVSS 4.0（`cargo search cargo-audit`、`cargo search cargo-deny` 与各自 CHANGELOG），升级的版本号写进工作流。**升级本机工具需用户确认**。仍不能解析时，按 `adr_034` 评估报告的静态版本区间对照留证：在 `deny.toml` 为受影响公告写 `ignore`，`reason` 写公告号、受影响与已修复版本区间、本仓库实际版本、复核日期，不得静默忽略。
- [ ] **Step 5: 实现** `supply-chain.yml`（触发：`pull_request` 与每周 `schedule`，`permissions: contents: read`）。
- [ ] **Step 6: 过滤测试** `deploy::audit`，期望 PASS，再人工运行 `cargo deny check` 与 `cargo audit` 记录退出码。
- [ ] **Step 7: Commit** `ci(supply-chain): pin audit tools and record cvss 4.0 handling`。

---

### Task 5: `ring` 与 `aws-lc-sys` 并存的评估（P6 E-T21-2 登记）

**Files:**
- Create: `docs/adrs/adr_043_single_crypto_provider.md`（编号由控制方预分配，P8 已钉 `adr_040` 至 `adr_042`）
- Modify（仅当结论为收敛）：根 `Cargo.toml` 的 `sqlx`、`reqwest`、`aws-config` 等特性
- Test: `tests/test_suite/suite/deploy/crypto.rs`

**Interfaces:**
- Consumes: `cargo tree -i ring`、`cargo tree -i aws-lc-rs`、`cargo tree -i aws-lc-sys`（不编译）。
- Produces: 一份 ADR，回答三个问题并给出决定。1：谁拉入 `aws-lc-sys`（本分支 `Cargo.lock` 中 `aws-lc-rs` 被 `rustls`、`quinn-proto` 等引用，以 `cargo tree` 实测为准）。2：能否通过特性选择让 `rustls` 只用 `ring`（`reqwest` 的 `rustls-tls-native-roots` 与 `sqlx` 的 `tls-rustls-ring-native-roots` 已是 ring，AWS SDK 栈的默认 TLS 后端是否可切换）。3：对 CLI 的约束，CLI 的依赖图必须不含 `aws-lc-sys`，这样 musl 静态与 Windows 目标不需要 cmake 与 C 编译器之外的工具链。**推荐**：CLI 强制只用 `ring`；server 若 AWS SDK 栈无法脱离 `aws-lc`，则保留两者并在 ADR 记录原因、构建需要标准 C 编译器与 cmake（不是系统库）、`cargo audit` 同时覆盖两者；若能收敛，则收敛并让 Task 6 的 Linux 构建验证它。

- [x] **Step 1: 写失败测试**：`deploy::crypto::adr_records_provider_decision_and_cli_graph_has_no_aws_lc`（读 ADR 存在并含"决定"小节；Task 13 之后 CLI 的断言由 `cli::surface::cli_dependency_graph_has_no_aws_lc` 承担，本任务只断言 ADR 文件存在并含三个问题的回答标题，避免循环依赖）。
- [x] **Step 2: 红灯**：ADR 未写，用例失败。
- [x] **Step 3: 取证据**：三条 `cargo tree -i` 的输出原文贴入 ADR 的"证据"节。
- [x] **Step 4: 写 ADR 并决定**；若收敛则修改特性，随后 `cargo check --profile release-fast --workspace` 一次，确认无编译错误与新告警。
- [x] **Step 5: 过滤测试** `deploy::crypto`，期望 PASS。
- [x] **Step 6: Commit** `docs(adr): decide the crypto provider set for the gateway and the cli`。

---

### Task 6: workspace 级 Linux 原生构建验证与 CI 主工作流（P6 Task 21 的 CI 欠账）

**状态（2026-11-12）：用户裁定"CI later, not now"，本任务推迟，不开工。不创建 `.github/workflows` 与任何 CI 配置，门禁只以 `xtask` 命令存在。见 E-OD1-1。**

**Files:**
- Create: `.github/workflows/ci-linux.yml`
- Modify: `tests/test_suite/src/live.rs`（新增 `require_tools`）
- Test: `tests/test_suite/suite/deploy/ci.rs`

**Interfaces:**
- Consumes: `rust-toolchain.toml` 的 `channel`、`xtask` 命令（`zero-python`、`deps`、`sqlx-prepare --check`）、`cargo fmt`、clippy、`cargo build --profile release-fast --all-features`、测试入口。
- Produces: `ci-linux.yml`，矩阵 `ubuntu-24.04`（x86_64）与 `ubuntu-24.04-arm`（aarch64）。步骤：钉版本的 rustup（下载 `rustup-init`、校验 SHA-256 后执行，沿用工具版本具体 URL，不用 `curl | sh`）、`cargo fmt --check`、clippy `-D warnings`、`xtask zero-python`、`xtask deps`、`xtask sqlx-prepare --check`、**整个 workspace 的 `cargo build --profile release-fast --all-features`**（这是 P6 登记的欠账本身）、服务容器（PG 16 与 Redis 7，按摘要钉死）上的 `cargo test --profile release-fast --test test_suite`、CLI 的 musl 目标 `cargo check --target x86_64-unknown-linux-musl -p litellm-cli` 与 `aarch64-unknown-linux-musl`（Task 13 之后生效，之前该步骤以 `if: hashFiles('crates/cli/Cargo.toml') != ''` 守卫）、SAML 子树在 `CC=/nonexistent` 下 `cargo check` 的回归步骤（P6 已验证的"SAML 不需要系统库"承诺）。`live::require_tools(test: &str, tools: &[&str]) -> Result<bool, SupportError>`：基于从 `tests/test_suite/src/sdk.rs` 搬到 `src/live.rs` 的 `pub fn tool_available(program: &str) -> bool`（即 `sdk.rs` 现有的私有 `available`，`sdk.rs` 改为调用它，不留两份实现），缺失工具名以 `tool:<name>` 形式交给 `evaluate` 登记 skip（本地模式 skip，`release`/`record` 失败）。

- [ ] **Step 0: 前置检查点**：确认 Task 1 Step 8 已取得用户对 CI 托管位置（OD-1）的确认，未确认不开工。
- [ ] **Step 1: 写失败测试**：`deploy::ci::scanner_rejects_latest_stable_and_undigested_images`（S11 扫描器的坏样例：`@latest`、`stable`、`image: postgres:16`、`services:` 与 `container:` 下无摘要的镜像、`uses:` 按标签，各自被拒）、`deploy::ci::linux_workflow_builds_whole_workspace_on_both_arches`（解析 `ci-linux.yml`，断言矩阵含两种架构，含 `--all-features` 的 build 步骤与整个 workspace 的范围，不含 `-p` 限定的唯一构建）、`deploy::ci::workflows_obey_supply_chain_rules`（S11：扫描 `.github/workflows/*.yml`，无 `| sh`、`| bash`、`curl` 后无 `sha256sum -c`、`uses:` 不是 40 位 SHA）、`live::require_tools_skips_locally_and_fails_in_release_when_tool_missing`（对一个不存在的工具名，`Local` 返回 `Ok(false)` 并写 `skipped.tsv`，`Release` 返回错误）。
- [ ] **Step 2: 红灯**：`cargo check -p litellm-test-suite --tests` 失败。
- [ ] **Step 3: 实现** `require_tools` 与 `ci-linux.yml`，所有 `uses:` 按 SHA 钉死（SHA 与对应版本标签写在行尾注释，供复核），rustup-init 的 SHA-256 取官方 `.sha256` 旁路文件的值并写成工作流常量。
- [ ] **Step 4: 过滤测试** `deploy::ci live::require_tools`，期望 PASS。注意：工作流本身的真实运行无法在本机验证，登记欠账 P11-G1（需要用户 push 到 GitHub 触发），不记"已验收"。
- [ ] **Step 5: Commit** `ci(linux): build the whole workspace natively on x86_64 and aarch64`。

---

### Task 7: xmlsec1 交叉验证作业落地与供应链修正

**状态（2026-11-12）：用户裁定"CI later, not now"，本任务推迟，不开工。不创建 `.github/workflows` 与任何 CI 配置，门禁只以 `xtask` 命令存在。见 E-OD1-1。**

**Files:**
- Modify: `.github/workflows/saml-xmlsec1-crosscheck.yml`（C 轨合入后存在）
- Test: `tests/test_suite/suite/deploy/ci.rs`（追加）

**Interfaces:**
- Consumes: 既有作业（触发：`workflow_dispatch` 与对 SAML 源码、`vendor/**`、`Cargo.lock` 的 `pull_request`；容器 `ubuntu:24.04` 中 `apt-get install xmlsec1`；写语料的测试 `infra_identity::saml::crosscheck_corpus_is_written_for_the_xmlsec1_job`；逐样本比较 `xmlsec1 --verify` 与库的判决，不一致数必须为 0）。
- Produces: 修正后的同一作业文件。修正点：容器镜像按摘要钉死；`actions/checkout` 按 SHA；`rustup-init` 下载改为具体版本 URL 加 SHA-256 校验；`apt-get install` 的包列表保留（xmlsec1 只存在于此作业容器内，不进入任何构建、镜像或开发机，adr_034 第四节）。判决比较逻辑不改。

- [ ] **Step 0: 前置检查点**：确认 Task 1 Step 8 已取得用户对 CI 托管位置（OD-1）的确认，未确认不开工。
- [ ] **Step 1: 写失败测试**：`deploy::ci::xmlsec1_job_downloads_are_checksummed_and_actions_pinned`（对该文件应用 S11 的同一扫描器，当前文件因 `curl -sSf -o /tmp/rustup-init` 后无校验而失败）、`deploy::ci::xmlsec1_job_keeps_crosscheck_contract`（断言仍含 `crosscheck_corpus_is_written_for_the_xmlsec1_job`、`mismatches` 比较与 `test "$mismatches" -eq 0`）。
- [ ] **Step 2: 红灯**：运行期用例失败（本任务不需要新编译）。
- [ ] **Step 3: 修改工作流文件**，不改比较逻辑。
- [ ] **Step 4: 过滤测试** `deploy::ci`，期望 PASS。真实运行需要 GitHub，登记欠账 P11-G2（P6 E-T21-2 第 3 条验证欠账，本任务只负责落地定义与供应链合规）。
- [ ] **Step 5: Commit** `ci(saml): pin the xmlsec1 crosscheck job and verify its downloads`。

---

### Task 8: `litellm-client` 骨架与 TLS 不变量

**Files:**
- Create: `crates/client/{Cargo.toml, clippy.toml, src/{lib.rs, builder.rs, error.rs, auth.rs}}`
- Modify: 根 `Cargo.toml`（members 加 `crates/client`，`[workspace.dependencies]` 加 `litellm-client = { path = "crates/client" }`），`tests/test_suite/Cargo.toml`（dev-dependency `litellm-client`）
- Test: `tests/test_suite/suite/client/{mod.rs, tls.rs, transport.rs}`、`tests/test_suite/suite/xtask/client_clippy.rs`

**Interfaces:**
- Produces:
  - `litellm_client::ClientBuilder::{new(base_url: url::Url) -> ClientBuilder, auth(self, Auth) -> Self, ca_bundle_pem(self, pem: Vec<u8>) -> Self, user_agent(self, &str) -> Self, timeout(self, Duration) -> Self, build(self) -> Result<Client, ClientError>}`
  - `litellm_client::Auth::{None, Bearer(litellm_util::secret::SecretValue)}`
  - `litellm_client::ClientError`（`thiserror`）：`InsecureTransport { host: String }`、`InvalidCaBundle`、`Transport(String)`（不含 URL 查询与头，防泄露）、`Unauthenticated`、`Forbidden`、`NotFound`、`VersionConflict`、`PreconditionFailed`、`RateLimited { retry_after: Option<Duration> }`、`Server { status: u16 }`、`Api(ApiError)`、`Decode { path: String }`（只报字段路径，不回显取值）
  - `ApiError { status: u16, code: String, message: String, request_id: Option<String> }`，字段映射以 Task 1 记录的 P10 信封为准
- 规则：`build()` 在 base URL 为 `http://` 且主机不是回环（`127.0.0.1`、`::1`、`localhost`）时返回 `InsecureTransport`（OD-11），主机判定只认字面量：`127.0.0.0/8`、`::1` 与字面名 `localhost`，不做 DNS 解析判定，所以没有 `HostResolver`（E-T8-1，2026-11-12，用户裁定适用于 client 与 CLI，CLI 的 base URL 校验复用 client 的同一判定函数）。crate 内**唯一**构建 `reqwest::Client` 的位置是 `builder.rs`。`crates/client/clippy.toml` 是 crate 级配置，**逐条复制**根 `clippy.toml` 中 TLS 相关的 `disallowed-methods`（`danger_accept_invalid_certs`、`tls_danger_accept_invalid_certs`、`tls_danger_accept_invalid_hostnames`、`use_preconfigured_tls`、`tls_backend_preconfigured`）并只去掉 `Client::new`、`Client::builder`、`Client`、`ClientBuilder` 的构建禁令（crate 级 clippy.toml 会完全替代根配置，所以必须复制）。

- [x] **Step 1: 写失败测试**：`client::tls::invalid_certificate_fails_regardless_of_env_and_options`（行为测试：对自签证书的本地 TLS 服务，在设置 `LITELLM_INSECURE=1`、`SSL_CERT_FILE` 指向无关文件等环境下 `build()` 后请求仍以 `Transport` 失败，不做源码关键字扫描，因为 `InsecureTransport` 这类命名会误伤）、`client::tls::ca_bundle_adds_trust_and_wrong_ca_still_fails`（`ServerProcess` 无 TLS，故改用测试内以 `rcgen` 一类 dev 依赖生成自签证书的本地 TLS 回显服务，一例信任其 CA 成功、一例不提供 CA 失败，另一例提供不相关 CA 仍失败；dev 依赖选型写入提交正文）、`client::transport::plain_http_to_non_loopback_is_refused`（`http://example.test` 返回 `InsecureTransport`，`http://127.0.0.1:1` 与 `http://[::1]:1` 通过构建，`http://localhost:1` 与 `http://127.0.0.2:1` 通过，`http://localhost.evil.test:1` 被拒绝，且用例断言构建过程不发起任何 DNS 解析）、`xtask::client_clippy::tls_bans_survive_the_crate_override`（解析根与 `crates/client/clippy.toml`，断言根配置中每个含 `TLS verification must stay on` 的条目在 crate 配置里仍存在）、`xtask::deps::client_depends_only_on_util_and_protocol`（对真实 `cargo metadata` 跑 `CrateGraph::from_metadata` 加 `check`，断言无违规）。
- [x] **Step 2: 红灯**：`cargo check -p litellm-test-suite --tests` 失败。
- [x] **Step 3: 实现** crate 骨架、`ClientBuilder::build`（reqwest 的 `rustls-tls-native-roots`，仅追加 `add_root_certificate`，禁用重定向到不同 origin 时携带 `Authorization`：自定义 redirect policy 对跨 origin 重定向直接停止）、`ClientError` 与状态码映射。
- [x] **Step 4: 过滤测试** `client:: xtask::client_clippy xtask::deps`，并跑 `cargo clippy --profile release-fast -p litellm-client -- -D warnings` 与 `xtask deps`，期望全部通过。
- [x] **Step 5: Commit** `feat(client): add the litellm-client crate skeleton with tls invariants`。

---

### Task 9: client 的请求管线（认证、乐观并发、幂等、分页、重试）

**Files:**
- Create: `crates/client/src/{write.rs, page.rs, request.rs}`；Modify: `crates/client/src/{lib.rs, error.rs}`
- Test: `tests/test_suite/suite/client/pipeline.rs`

**Interfaces:**
- Consumes: Task 8 的 `Client`、`ClientError`，Task 1 记录的 P10 头名与分页字段。
- Produces:
  - `WriteOptions { if_match: Option<u64>, idempotency_key: Option<IdempotencyKey> }`，`IdempotencyKey::new_random() -> IdempotencyKey`（ULID 文本，沿用仓库 `ulid` 依赖），请求头名 `If-Match` 与 `Idempotency-Key`
  - `Page<T> { items: Vec<T>, next_cursor: Option<String> }` 与 `Client::paginate<T, F>(&self, first: F) -> impl Stream<Item = Result<T, ClientError>>`（游标原样回传，不解析）
  - `Client::request_json<Req: Serialize, Resp: DeserializeOwned>(&self, method: http::Method, path: &str, body: Option<&Req>, opts: WriteOptions) -> Result<Resp, ClientError>`，`pub(crate)`，仅供生成层与数据面调用
  - 重试规则：只对幂等方法（GET、HEAD、PUT、DELETE）与带 `Idempotency-Key` 的 POST 重试，最多 3 次，仅限连接错误、429（遵守 `Retry-After`）与 502、503、504，指数退避带抖动，其他不重试
  - 解码规则：响应里的未知字段忽略，必填字段缺失为 `Decode { path }`

- [x] **Step 1: 写失败测试**（对 `ServerProcess` 无法制造指定状态码，故用 `tests/test_suite/src/http_fixture.rs` 的本机 HTTP 夹具按 P10 契约返回**真实协议字节**，不冒充业务）：`client::pipeline::authorization_header_is_bearer_and_never_in_debug_output`、`client::pipeline::cross_origin_redirect_drops_credentials`、`client::pipeline::write_sends_if_match_and_idempotency_key_headers`、`client::pipeline::post_without_idempotency_key_is_never_retried_and_with_key_is`、`client::pipeline::retry_after_is_honored_for_429`、`client::pipeline::unknown_response_fields_are_ignored_and_missing_required_fields_fail_with_path`、`client::pipeline::status_codes_map_to_error_variants`（401、403、404、409、412、429、5xx 各一例）、`client::pipeline::error_text_never_contains_token_or_query_string`、`client::pipeline::paginate_follows_cursors_until_exhausted_and_stops_on_error`。
- [x] **Step 2: 红灯**；**Step 3: 实现**；**Step 4: 过滤测试** `client::pipeline` 期望 PASS。
- [x] **Step 5: Commit** `feat(client): add the request pipeline with if-match, idempotency and pagination`。

---

### Task 10: `xtask openapi-client` 与生成物漂移门禁（OD-2）

**Files:**
- Create: `xtask/src/openapi_client.rs`、`crates/client/openapi/admin-v1.json`、`crates/client/src/admin/{mod.rs, generated.rs, ops.rs}`；Modify: `xtask/src/main.rs`（命令登记）、`xtask/Cargo.toml`
- Test: `tests/test_suite/suite/xtask/openapi_client.rs`、`tests/test_suite/suite/client/admin_contract.rs`

**Interfaces:**
- Consumes: P10 导出的 OpenAPI 3.1 文档（Task 1 Step 6 记录的导出命令，预期为 P10 的 `xtask openapi`，快照由它产出并复制到 `crates/client/openapi/admin-v1.json`，本任务**不另写第二个导出器**），`typify`（选型写入提交正文，固定版本）。`xtask/src/main.rs`、`xtask/Cargo.toml` 与 `tests/test_suite/suite/xtask/mod.rs` 的改动是与 P10 共享的文件，一律加法。
- Produces: `xtask openapi-client [--check] [--spec <path>]`：读取 `crates/client/openapi/admin-v1.json`（或 `--spec`），生成 `generated.rs`（schema 类型，字段保持 OpenAPI 的名称与可空性）与 `ops.rs`（操作表：`pub struct Op { pub id: &'static str, pub method: &'static str, pub path: &'static str }` 常量，每个 operationId 一个）；`--check` 重新生成并与工作区文件逐字节比较，不一致退出非零并列出差异的文件。`crate::admin::AdminClient<'a>`，由 `Client::admin()` 取得，方法按资源分组（`keys()`、`teams()`、`models()`、`credentials()` 等），每个方法对应一个 operationId，内部走 `request_json`。生成文件头写明"由 xtask 生成，不手改"，并纳入 `rustfmt`。

- [x] **Step 1: 写失败测试**：`xtask::openapi_client::check_fails_when_generated_files_differ_from_spec`（改动快照中一个字段后 `--check` 非零）、`xtask::openapi_client::generation_is_deterministic`（连续两次生成逐字节相同）、`client::admin_contract::snapshot_equals_the_served_openapi_document`（`ServerProcess` 取 P10 的 OpenAPI 文档，与 `admin-v1.json` 规范化 JSON 后相等，Review Focus 4）、`client::admin_contract::every_operation_id_has_a_client_method`（解析快照的 operationId 集合与 `ops.rs` 常量集合相等）、`client::admin_contract::admin_error_envelope_decodes_into_api_error`（对 `ServerProcess` 发一个必然 404 的资源请求，得到 `NotFound` 且 `Api` 的 `code` 非空）。
- [x] **Step 2: 红灯**；**Step 3: 实现**生成器与首次生成（把生成物提交）；**Step 4: 运行** `cargo run --profile release-fast -p xtask -- openapi-client --check` 退出 0，再过滤测试，期望 PASS。
- [x] **Step 5: Commit** `feat(client): generate admin api types and operations from the openapi snapshot` 与 `ci` 提交把 `--check` 加入 `ci-linux.yml`（第二个提交）。

---

### Task 11: 数据面类型化调用与 A.4.1 核对

**Files:**
- Create: `crates/client/src/data/{mod.rs, chat.rs, models.rs, utils.rs, sessions.rs}`；Modify: `crates/client/src/lib.rs`
- Create（测试支架）: `tests/test_suite/src/sdk_replacement.rs`（常量 `SDK_REPLACEMENTS` 与 `SDK_NOT_APPLICABLE`）
- Test: `tests/test_suite/suite/client/data_plane.rs`、`tests/test_suite/suite/client/sdk_replacement.rs`

**Interfaces:**
- Consumes: `litellm_protocol::{chat::{Request, Response, Chunk}, models::{ModelList, Model, LitellmModelInfo}}`、`litellm_util::framer::sse::{SseCodec, SseEvent}`。
- Produces:
  - `Client::data() -> DataClient<'_>`；`DataClient::{models(&self) -> Result<ModelList, ClientError>, model(&self, id: &str, expand_model_info: bool) -> Result<Model, ClientError>, chat(&self, req: &chat::Request) -> Result<chat::Response, ClientError>, chat_stream(&self, req: &chat::Request) -> Result<impl Stream<Item = Result<chat::Chunk, ClientError>>, ClientError>, session_summary(&self, session_id: &str) -> Result<SessionSummary, ClientError>}`
  - `DataClient::utils() -> UtilsClient` 含 `token_counter`、`tokenize`、`detokenize`、`cost`、`supported_params`、`transform_request`，请求与响应类型按 P4 交付的 `litellm_protocol` 或 `litellm_app` 公共类型的**线格式**在 client 内自有定义（client 不得依赖 app），Task 1 核对字段
  - 流解码：`data: [DONE]` 终止，非 JSON 事件与超长事件返回 `Decode`，连接中断返回 `Transport`，调用方丢弃流即取消请求
- 另有 `DataClient::count_tokens(&self, req: &CountTokensRequest) -> Result<CountTokensResponse, ClientError>`（`POST /v1/messages/count_tokens`）与管理 API 的 `AdminClient::{price_overrides(), catalog_versions(), credentials().test(id), deployments().test(id), deployments().health_check(id)}`（由 Task 10 的生成层提供，本任务只验证其存在并可调用）。
- A.4.1 核对表（测试支架而非生产代码里维护，`tests/test_suite/src/sdk_replacement.rs`）：`SDK_REPLACEMENTS: &[(&str /* 设计表中的 SDK 函数 */, &str /* 方法与路径 */)]`，行集必须覆盖设计 A.4.1 中所有有替代端点的行，包括：`count_tokens`、`token_counter`、`tokenize`、`detokenize`、`cost`、`get_model_info` 与全部 `supports_*`、`supported_params`、`transform_request`、`get_valid_models`、`register_model` 与 `model_cost`（`price-overrides`、`catalog-versions`）、`validate_environment` 与 `check_valid_key`（`credentials/{id}/test`、`deployments/{id}/test`）、`health_check`（`deployments/{id}/health-check`）。`SDK_NOT_APPLICABLE: &[(&str, &str /* 设计表中的理由原文 */)]` 收录设计标"不适用"的行：`create_pretrained_tokenizer`、`create_tokenizer`、`stream_chunk_builder`、`trim_messages`、`get_token_count`、内部工具函数等。

- [x] **Step 1: 写失败测试**：`client::data_plane::models_decode_x_litellm_extension_and_ignore_unknown_fields`、`client::data_plane::chat_stream_yields_chunks_then_ends_on_done`、`client::data_plane::dropping_the_stream_cancels_the_upstream_request`（`ServerProcess` 加 P3 的 `fake_ollama` 慢流，断言服务端观察到取消）、`client::data_plane::sse_event_over_limit_is_a_decode_error_not_an_allocation`、`client::sdk_replacement::every_a41_replacement_endpoint_is_reachable_through_the_client`（逐行执行设计 A.4.1 表中有对应端点的行：`token_counter`、`tokenize`、`detokenize`、`cost`、`get_model_info`（`/v1/models/{id}?expand=model_info`）、`supported_params`、`transform_request`、`/v1/models`，断言得到成功响应或明确的 403，端点缺失（P4 未交付）按"上游缺口"skip 并登记）。
- [x] **Step 1b: 追加测试**：`client::sdk_replacement::replacement_table_equals_the_design_table`（读设计文档 A.4.1 表，取第一列的全部 SDK 函数名，断言每个名字恰好出现在 `SDK_REPLACEMENTS` 或 `SDK_NOT_APPLICABLE` 其中之一，且两个常量里没有设计表之外的名字，设计表增删一行即失败）、`client::sdk_replacement::not_applicable_rows_carry_the_design_reason_text`、`client::sdk_replacement::count_tokens_price_overrides_catalog_versions_and_test_endpoints_are_reachable`（`POST /v1/messages/count_tokens`、`price-overrides`、`catalog-versions`、`credentials/{id}/test`、`deployments/{id}/test`、`deployments/{id}/health-check` 各一次，成功或明确的 403，端点缺失按上游缺口 skip 登记）。
- [x] **Step 2: 红灯**；**Step 3: 实现**；**Step 4: 构建 `litellm-server` 一次后过滤测试** `client::data_plane client::sdk_replacement`，期望 PASS 或带记录的 skip。
- [x] **Step 5: Commit** `feat(client): add typed data plane calls and the sdk replacement check`。

---

### Task 12: client 的 semver、打包清单与 API 主版本绑定（发布整体推迟）

**Files:**
- Create: `xtask/src/release_check.rs`；Modify: `crates/client/Cargo.toml`（补 `description`、`repository`、`readme`、`license`、`keywords`、`rust-version`，`publish` 保持 `false`，OD-16）、`xtask/src/main.rs`、`xtask/Cargo.toml`
- Test: `tests/test_suite/suite/xtask/release_check.rs`（并在 `tests/test_suite/suite/xtask/mod.rs` 登记）

**Interfaces:**
- Produces: `xtask release-check`：断言 `litellm-client` 的主版本等于 `crates/client/openapi/admin-v1.json` 中路径前缀 `/admin/v<N>` 的 `N`（`0.y.z` 预发布阶段视为通过并打印 OD-12 提示）；断言 `cargo metadata` 中 `litellm-client` 的依赖闭包内的 workspace crate **只有** `litellm-protocol` 与 `litellm-util`（设计 §8.27.1，与 `xtask deps` 的 `Client => Util | Protocol` 同一规则，这里作为发布闭包的断言再查一次）；`cargo package --list -p litellm-client` 成功且清单不含 `openapi/` 以外的仓库私有路径。
- **发布整体推迟（控制方裁定）**：设计 §2.2 要求内部 crate 全部 `publish = false`，§8.27.1 又要求 client 只依赖 `litellm-protocol` 与 `litellm-util`，二者合起来使 `cargo publish -p litellm-client` 必然失败（依赖未发布）。本阶段**不发布** crates.io，也不跑 `cargo publish --dry-run`。发布方案写成需设计方裁定的开放决策 OD-16：方案 A 把 `litellm-protocol` 与 `litellm-util` 也设为可发布并承担其稳定性，方案 B 让 client 自带数据面类型而不依赖 `litellm-protocol`。裁定前 `litellm-client` 的 `publish` 保持 `false`，`release-check` 不要求它"唯一可发布"。

- [x] **Step 1: 写失败测试**：`xtask::release_check::client_major_follows_the_api_path_major`（用一份主版本 2 的路径前缀构造快照，断言版本 1.x 失败）、`xtask::release_check::client_dependency_closure_contains_only_protocol_and_util`（对真实 `cargo metadata` 断言，并构造一份多出 `litellm-domain` 的元数据断言失败）、`xtask::release_check::package_list_succeeds_for_the_client`（运行 `cargo package --list -p litellm-client`，不依赖网络）。
- [x] **Step 2 至 5**：标准步骤，过滤词 `xtask::release_check`，Commit `chore(client): bind the client major to the api and check its dependency closure`，提交正文写明发布推迟的原因与 OD-16。

---

### Task 13: `litellm-cli` 骨架、命令树、退出码与输出（OD-3、OD-4）

**Files:**
- Create: `crates/cli/{Cargo.toml, src/{main.rs, cmd/{mod.rs, completion.rs}, output.rs, exit.rs}}`；Modify: 根 `Cargo.toml`（members、`litellm-cli`）、`tests/test_suite/Cargo.toml`
- Test: `tests/test_suite/suite/cli/{mod.rs, surface.rs, exit_codes.rs, output.rs, completion.rs}`

**Interfaces:**
- Produces:
  - bin 名 `litellm`；顶层 `Cli { #[arg(long, global)] profile: Option<String>, #[arg(long, global)] base_url: Option<Url>, #[arg(long, global, value_enum)] output: Option<OutputFormat>, #[arg(long, global)] ca_bundle: Option<PathBuf>, #[command(subcommand)] command: Command }`，`Command` 含设计 §8.27.1 命令树的全部一级命令（`login`、`logout`、`whoami`、`auth`、`config`、`keys`、`models`、`model-groups`、`teams`、`users`、`orgs`、`credentials`、`http`、`chat`、`claude`、`codex`、`opencode`、`pi`、`configure`、`reconfigure`、`unconfigure`、`up`、`down`、`statusline`、`debug`、`admin`、`autoroute`、`completion`）。`Command` 枚举逐任务增长，**不放"尚未实现"的占位命令**：本任务只注册 `completion`（`litellm completion <bash|zsh|fish|powershell|elvish>`，`clap_complete`，输出到 stdout，修改根 `Cargo.toml` 加该依赖，文件 `crates/cli/src/cmd/completion.rs`），其余命令由各自任务加入，Task 25 以命令树对照测试收口
  - `OutputFormat::{Table, Json}`，`Output::render<T: Serialize + TableRow>(&self, value: &T, out: &mut dyn Write) -> io::Result<()>`，输出默认值规则（OD-4）
  - `CliExit::{Ok = 0, Other = 1, Usage = 2, NotLoggedIn = 3, Forbidden = 4, NotFound = 5, Conflict = 6, Unavailable = 7}`，`fn exit_for(error: &ClientError) -> CliExit` 是**唯一**映射点
  - 全局选项**没有**任何接收 secret 的值（S2）、没有 `--insecure`
  - `lite` 别名：二进制名由 `argv[0]` 无关，别名由 Homebrew 符号链接提供（Task 41），CLI 内部以 `litellm` 为程序名，`argv[0]` 为 `lite` 时行为不变（测试断言）
- [x] **Step 1: 写失败测试**：`cli::surface::no_option_accepts_a_secret_value_on_the_command_line`（遍历 `Cli::command()` 的全部命令与参数，断言不存在 id 含 `token`、`password`、`api_key`、`secret` 且接收值的选项，`--api-key-stdin` 是布尔开关）、`cli::surface::no_insecure_option_exists`、`cli::surface::cli_dependency_graph_has_no_aws_lc`（`cargo tree -p litellm-cli -i aws-lc-sys` 返回"未匹配任何包"，Task 5 的承接）、`cli::exit_codes::each_client_error_maps_to_its_documented_exit_code`（逐变体断言，改坏映射必须失败）、`cli::output::json_when_not_a_tty_and_table_when_tty`、`cli::output::json_output_is_the_gateway_response_fields_unchanged`、`cli::surface::argv0_lite_behaves_like_litellm`、`cli::completion::scripts_are_generated_for_every_supported_shell_and_contain_registered_commands`、`xtask::deps::cli_depends_only_on_util_and_client`。
- [x] **Step 2: 红灯**；**Step 3: 实现**；**Step 4: 过滤测试** `cli::surface cli::exit_codes cli::output xtask::deps`，期望 PASS。
- [x] **Step 5: Commit** `feat(cli): add the litellm cli skeleton with exit codes and output formats`。

---

### Task 14: 配置与凭证存储（OD-5、S1、S3）

**Files:**
- Create: `crates/cli/src/{store/{mod.rs, keyring.rs, file.rs}, cmd/config.rs}`；Modify: 根 `Cargo.toml`（加 `keyring`，特性见 OD-5）、`crates/cli/Cargo.toml`
- Test: `tests/test_suite/suite/cli/{config.rs, credentials.rs}`

**Interfaces:**
- Produces:
  - `trait EnvSource { fn var(&self, key: &str) -> Option<String>; }`（**新增**，全仓库此前没有该类型，实现 `ProcessEnv` 读进程环境，测试注入固定表）；`ConfigDir::resolve(env: &dyn EnvSource) -> Result<PathBuf, StoreError>`：`LITELLM_CONFIG_DIR`（测试与容器用）否则 `$HOME/.config/litellm`；目录权限 0700
  - `Profile { name: String, base_url: Url, ca_bundle: Option<PathBuf>, default_model: Option<String> }`，文件 `config.toml`（不含任何 secret）
  - `trait CredentialStore { fn load(&self, profile: &str) -> Result<Option<StoredCredentials>, StoreError>; fn save(&self, profile: &str, creds: &StoredCredentials) -> Result<(), StoreError>; fn delete(&self, profile: &str) -> Result<(), StoreError>; }`，实现 `KeyringStore`（macOS `apple-native`，Windows `windows-native`，Linux 视 OD-5 的实证结果用 Secret Service 或不启用，**不用 `linux-native`**，内核会话密钥环重启即失效）与 `FileStore`（Linux 与 macOS 的回退，`credentials.toml`，0600，**Windows 不提供 `FileStore`**，Windows 上 Credential Manager 不可用时返回 `StoreError::Unsupported` 并提示改用 `LITELLM_API_KEY`，因为 0600 在 Windows 上无意义，每次读取先检查模式，组或其他位非零则返回 `StoreError::InsecurePermissions { path, mode }` 并拒绝，不自动 `chmod`）
  - `StoredCredentials { access_token: SecretValue, refresh_token: Option<SecretValue>, expires_at: Timestamp, subject: String }`，`Debug` 为 `[REDACTED]`
  - 选择顺序：`LITELLM_API_KEY` 环境变量或 `--api-key-stdin`（ServiceAccount key，不落盘）高于 keyring，keyring 不可用或 Linux 未启用 keyring 时使用 `FileStore` 并在 stderr 打印一次说明（不含路径以外的内容）；`HOME` 只读时返回 `StoreError::Unwritable` 并提示设置 `LITELLM_CONFIG_DIR`
  - `litellm config get <key>`、`set <key> <value>`、`unset <key>`，键为 `base_url`、`ca_bundle`、`default_model`，试图 set 任何 secret 类键被拒绝
- [x] **Step 0: 实证 keyring 在 musl 下的行为（OD-5）**：加入 `keyring` 依赖后，分别以 `async-secret-service`（`zbus`）与 `sync-secret-service` 特性运行 `cargo tree -p litellm-cli -e normal` 查是否出现 `libdbus-sys` 等系统库绑定，再 `cargo check --profile release-fast --target x86_64-unknown-linux-musl -p litellm-cli`，把两条命令的结果写进提交正文与 `adr_044` 的 OD-5 小节，据此决定 Linux 默认是 Secret Service 加文件回退，还是只用文件。未实证前不得在文档里写"冲突"或"不冲突"。
- [x] **Step 1: 写失败测试**：`cli::credentials::file_store_creates_0600_and_refuses_wider_mode`、`cli::credentials::directory_is_0700`、`cli::credentials::keyring_unavailable_falls_back_to_file_with_one_notice`（`KeyringStore` 注入一个返回 `NoStorageAccess` 的后端，经 `CredentialStore` trait 依赖注入，不用 monkeypatch）、`cli::credentials::read_only_home_reports_actionable_error_without_panic`、`cli::credentials::env_api_key_never_touches_disk`、`cli::config::set_rejects_secret_keys_and_get_never_prints_credentials`、`cli::redaction::secrets_never_reach_output_except_print_token`（S3，先覆盖本任务产生的输出，Task 15、23 追加）。
- [x] **Step 2: 红灯**；**Step 3: 实现**；**Step 4: 过滤测试** `cli::credentials cli::config cli::redaction`；
- [x] **Step 5: Commit** `feat(cli): store profiles and credentials with strict file permissions`，正文写明 OD-5 对设计 §8.27.1 的收窄，并在 Task 43 回写设计。

---

### Task 15: `login`、`logout`、`whoami`、`auth print-token`（PKCE、device code、refresh）

**Files:**
- Create: `crates/cli/src/{oauth/{mod.rs, pkce.rs, device.rs}, cmd/auth.rs}`；Modify: 根 `Cargo.toml`（`webbrowser`）
- Test: `tests/test_suite/suite/cli/{login.rs, login_e2e.rs}`

**Interfaces:**
- Consumes: P7 授权服务器端点（Task 1 核对的实际名称）与 `Client`；`CredentialStore`。
- Produces:
  - `oauth::discover(client: &Client) -> Result<CliAuthDiscovery, AuthError>`，读取 `/.well-known/litellm-cli-auth`，要求 `code_challenge_methods_supported` 含 `S256`，`contract_version` 不识别时拒绝
  - `oauth::pkce::{Verifier::generate() -> Verifier /* 32 字节随机，base64url */, challenge_s256(&Verifier) -> String}`
  - `oauth::login_loopback(...)`：在 `127.0.0.1` 随机端口监听，注册客户端（`/register`，redirect URI 只为 loopback），`state` 32 字节随机并**常量时间**比较，回调只接受一次、一个固定路径，随后关闭监听；打开浏览器失败时打印授权 URL
  - `oauth::login_device(...)`：RFC 8628，打印 `user_code` 与 `verification_uri`，按 `interval` 轮询，处理 `authorization_pending`、`slow_down`、`expired_token`、`access_denied`
  - `oauth::refresh(...)`：refresh token 每次轮换，**成功后先持久化新 token 再使用**；遇 `invalid_grant`（含复用检测使 family 被撤销）清除本地凭证并返回 `CliExit::NotLoggedIn`
  - `litellm login [--profile] [--device]`、`logout`（调用 `/revoke` 后删除本地凭证，吊销失败也删除本地并以 stderr 提示）、`whoami`（`GET /admin/v1/me`）、`auth print-token`（仅此命令把 access token 写 stdout）
- [x] **Step 1: 写失败测试**：`cli::login::pkce_challenge_matches_rfc7636_vector`（RFC 7636 附录 B 的向量，出处与日期写在用例旁）、`cli::login::loopback_callback_rejects_wrong_state_and_second_callback`、`cli::login::discovery_without_s256_is_refused`、`cli::login::device_flow_handles_pending_slow_down_expired_and_denied`（本机 HTTP 夹具按 RFC 8628 字节响应，仅覆盖客户端状态机）、`cli::login::refresh_persists_rotated_token_before_use`（持久化失败时不使用新 token）、`cli::login::refresh_reuse_error_clears_credentials_and_exits_3`、`cli::login_e2e::pkce_login_then_whoami_then_logout_against_real_gateway`（`ServerProcess` 加真实 PG、Redis，以 P6 的本地密码账户完成浏览器授权步骤：测试以 HTTP 客户端代替浏览器提交登录与同意，**不使用模拟 IdP**）、`cli::login_e2e::device_flow_against_real_gateway`、`cli::login_e2e::refresh_token_reuse_revokes_whole_family`、`cli::login_e2e::disabled_user_cannot_refresh_and_all_grants_fail`（与设计 §11 CLI 登录行一致）、`cli::login_e2e::cli_token_cannot_call_inference`（令牌调用 `/v1/chat/completions` 得 401 或 403）、`cli::redaction::secrets_never_reach_output_except_print_token`（追加：login 全流程的 stdout、stderr 不含令牌）。
- [x] **Step 2: 红灯**；**Step 3: 实现**；**Step 4: 构建 `litellm-server` 一次，过滤测试** `cli::login cli::login_e2e cli::redaction`，期望 PASS（e2e 依赖 P7 与 P10 就绪，缺失则标阻塞）。
- [x] **Step 5: Commit** `feat(cli): add pkce and device code login with rotating refresh tokens`。

---

### Task 16: `keys` 命令族（含 `import`）

**Files:** Create: `crates/cli/src/cmd/keys.rs`；Test: `tests/test_suite/suite/cli/keys.rs`

**Interfaces:**
- Consumes: `AdminClient::keys()`（Task 10 生成）、`WriteOptions`。
- Produces: `litellm keys list|get|create|update|rotate|revoke|block|unblock|import`。`create` 与 `rotate` 的明文 key 只在响应中出现一次，只写 stdout（`--output json` 时在 `plaintext` 字段），不写日志与缓存；`update` 默认带 `If-Match` 为先 `get` 得到的 `version`；`import <file>` 读 CSV 或 JSON（按扩展名），**每行一个 `Idempotency-Key`**（`sha256(文件内容哈希 + 行号)` 的十六进制，使重跑同一文件幂等），逐行报告成功与失败并在存在失败时退出 `CliExit::Other`，不中途静默跳过，不回显 key 明文到进度输出。
- [x] **Step 1: 写失败测试**：`cli::keys::create_prints_plaintext_once_to_stdout_only`、`cli::keys::update_conflict_exits_6_and_does_not_retry`、`cli::keys::import_uses_a_stable_idempotency_key_per_row_and_rerun_creates_no_duplicates`（对 `ServerProcess` 导入两次，库中 key 数不变）、`cli::keys::import_reports_every_failed_row_and_exits_nonzero`、`cli::keys::import_progress_never_contains_key_plaintext`、`cli::keys::block_and_unblock_roundtrip`。
- [x] **Step 2 至 5**：红灯、实现、构建后过滤测试 `cli::keys`、Commit `feat(cli): add key management commands with idempotent import`。

---

### Task 17: `models`、`model-groups` 命令族（含 `import`）

**Files:** Create: `crates/cli/src/cmd/models.rs`；Test: `tests/test_suite/suite/cli/models.rs`

**Interfaces:**
- Produces: `litellm models list|get|add|update|delete|import`、`litellm model-groups list`，调用 `model-groups` 与 `deployments`。`import <seed.toml>` 解析与 §8.12 seed **同格式**的 TOML：CLI 不能依赖 `litellm-app`，所以 seed 文档类型与解析函数（`SeedDocument<E>`、`parse_seed`，端点类型为泛型）放在 `crates/util/src/seed.rs`，服务端（`litellm_app::config::seed`，`E = Endpoint`）与 CLI（`E = toml::Value`）共用同一份，单一权威实现；一致性用例仍保留，钉住两侧对同一文件给出同样的结果与同样的错误文字（回写 2026-12-03）。
- [x] **Step 1: 写失败测试**：`cli::models::seed_parse_agrees_with_server_parse_seed_on_the_same_fixture`（同一个测试用 seed 文件，`litellm_app::config::seed::parse_seed` 与 CLI 解析得到相同的 group 与 deployment 数与名称集合，`test_suite` 可依赖 app）、`cli::models::import_unknown_keys_are_rejected_like_the_server`、`cli::models::add_then_list_then_delete_roundtrip`、`cli::models::deployment_credentials_are_references_not_plaintext_in_output`。
- [x] **Step 2 至 5**：红灯、实现、过滤测试 `cli::models`、Commit `feat(cli): add model and model group commands`。

---

### Task 18: `teams`、`users`、`orgs`、`credentials`、`http`

**Files:** Create: `crates/cli/src/cmd/{tenancy.rs, http.rs}`；Test: `tests/test_suite/suite/cli/{tenancy.rs, http_cmd.rs}`

**Interfaces:**
- Produces: `litellm teams|users|orgs|credentials` 的 CRUD（对应 P10 资源，**`credentials` 的明文只能经 `--from-stdin` 或 `--from-file` 提供**，无命令行值选项，S2）；`litellm http <METHOD> <path> [--data <json>|@file|-]`：用当前登录态调用任意管理 API，**路径必须以 `/admin/v1/` 或 `/auth/v1/` 开头**，否则拒绝（防止把管理令牌发往数据面或被拼接到其他主机），不跟随跨 origin 重定向。
- [x] **Step 1: 写失败测试**：`cli::tenancy::org_team_user_crud_roundtrip`、`cli::tenancy::credential_plaintext_only_via_stdin_or_file`、`cli::http_cmd::rejects_paths_outside_admin_and_auth_prefixes`、`cli::http_cmd::data_from_stdin_and_file_are_sent_verbatim`、`cli::http_cmd::response_body_with_secret_fields_is_printed_as_returned_but_request_token_is_never_echoed`。
- [x] **Step 2 至 5**：红灯、实现、过滤测试 `cli::tenancy cli::http_cmd`、Commit `feat(cli): add tenancy, credential and raw http commands`。

---

### Task 19: `chat` 交互式 REPL

**Files:** Create: `crates/cli/src/cmd/chat.rs`；Modify: 根 `Cargo.toml`（`rustyline`）；Test: `tests/test_suite/suite/cli/chat.rs`

**Interfaces:**
- Consumes: `DataClient::{models, chat_stream}`；**数据面使用 virtual key，不是 CLI 的 OAuth 令牌**（令牌不能调用推理，§8.27.1），因此 `chat` 先经 `keys` 为当前用户取得或创建 `origin = cli_login` 的专用 key（**依赖 Task 1 Step 3 核对的 P10 签发契约：OAuth 令牌调用 `POST /admin/v1/keys` 如何落成 `cli_login`、scope 如何受限，契约缺失时本任务阻塞于 P10**）（若已存在同名且未过期的本地缓存引用则复用，key 明文只保存在凭证存储里）。
- Produces: `litellm chat [--model]`，REPL 命令 `/model`、`/save <file>`、`/load <file>`、`/history`、`/clear`、`/exit`，流式输出，Ctrl-C 取消当前流但不退出，Ctrl-D 退出；会话文件只含消息，不含 key。
- [x] **Step 1: 写失败测试**：`cli::chat::streams_tokens_as_they_arrive`（对 `ServerProcess` 加 `fake_ollama` 慢流，首个 token 在流结束前输出）、`cli::chat::ctrl_c_cancels_stream_and_keeps_session`、`cli::chat::save_and_load_roundtrip_without_key_material`、`cli::chat::uses_a_cli_login_key_not_the_oauth_token`（服务端日志或请求日志中该请求的认证对象是 virtual key，`api_keys.origin = cli_login`）、`cli::chat::slash_commands_are_parsed_not_sent_as_messages`。
- [x] **Step 2 至 5**：红灯、实现、过滤测试 `cli::chat`、Commit `feat(cli): add the interactive chat repl`。

---

### Task 20: `configure`、`reconfigure`、`unconfigure`（Claude Code 与 Codex 配置）

**Files:** Create: `crates/cli/src/{cmd/configure.rs, settings/{claude.rs, codex.rs, undo.rs}}`；Modify: 根 `Cargo.toml`（`toml_edit`）；Test: `tests/test_suite/suite/cli/configure.rs`

**Interfaces:**
- Produces:
  - `settings::claude::merge(existing: &serde_json::Value, patch: &ClaudePatch) -> serde_json::Value`（JSON 合并，只触碰 `env.ANTHROPIC_BASE_URL`、`env.ANTHROPIC_AUTH_TOKEN`、`statusLine` 等明确键，保留其余键与键序）；`settings::codex::edit(doc: toml_edit::DocumentMut, patch: &CodexPatch) -> toml_edit::DocumentMut`（`toml_edit` 保留注释与格式，写 provider 配置与可选 Stop hook）
  - `undo::UndoRecord { file: PathBuf, backup: PathBuf, touched: Vec<TouchedKey { path: Vec<String>, before: KeyBefore }>, created_at: Timestamp }`，`KeyBefore::{Absent, Value(serde_json::Value), InBackup}`，密钥类键（`env.ANTHROPIC_AUTH_TOKEN` 与 Codex 的 key 引用）的原值一律记为 `InBackup`，只指向备份文件，存 `<ConfigDir>/undo/<id>.json`（0600，**不含任何 key 明文**，包括用户先前已有的 token）
  - `unconfigure` 按记录**只还原被触碰的键**：若该键当前值不等于配置时写入的值（用户之后手工改过），保留用户的值并提示，不覆盖
  - key 的写入：写入的是为当前用户创建的专用 virtual key（`api_keys.origin = cli_login`，OAuth 令牌不能调用推理，§8.27.1），Claude 写 `env.ANTHROPIC_AUTH_TOKEN`，Codex 的 provider 配置用 `env_key` 指向环境变量名，由用户的 shell 提供。写入后的 settings 文件保持原文件的权限位（原文件不存在时创建为 0600），`unconfigure` 不吊销该 key，只提示用户可用 `litellm keys revoke` 处理。pi 在 Task 22 处理
  - 可选 statusline 与 Codex Stop hook 的安装写入的是对 `litellm statusline` 的调用
- [x] **Step 1: 写失败测试**：`cli::configure::json_merge_touches_only_declared_keys_and_preserves_order`、`cli::configure::toml_edit_preserves_comments_and_unrelated_tables`、`cli::configure::backup_is_written_before_any_change_and_keeps_file_mode`、`cli::configure::backup_keeps_mode_and_undo_record_holds_no_secret`（S6）、`cli::configure::unconfigure_restores_touched_keys_and_keeps_user_edits_made_after`（Review Focus 3）、`cli::configure::reconfigure_is_idempotent_and_does_not_stack_backups_unboundedly`（最多保留最近 N=5 份，N 为常量并文档化）、`cli::configure::invalid_existing_json_aborts_without_writing`、`cli::configure::read_only_target_reports_error_and_changes_nothing`、`cli::configure::codex_stop_hook_is_installed_and_removed_by_unconfigure_while_user_hooks_stay`（可选的 Codex Stop hook 写入 `~/.codex/config.toml`，`unconfigure` 只移除自己写入的 hook 条目）、`cli::configure::statusline_setting_in_claude_settings_is_restored_to_the_previous_value`。
- [x] **Step 2 至 5**：红灯、实现、过滤测试 `cli::configure`、Commit `feat(cli): configure claude code and codex with reversible edits`。

---

### Task 21: `up` 与 `down`

**Files:** Create: `crates/cli/src/cmd/updown.rs`；Test: `tests/test_suite/suite/cli/updown.rs`

**Interfaces:**
- Consumes: Task 20 的 `undo` 与 `settings::claude`。
- Produces: `litellm up [--model <profile>]`：写 `<ConfigDir>/up.lock`（含 pid 与启动时间，0600）并以文件锁防止两个终端同时 `up`，备份并修改 Claude settings，收到 SIGINT、SIGTERM、SIGHUP 或正常退出时还原；`litellm down`：读取撤销记录，若 `up.lock` 的 pid 已不存在（崩溃残留）则还原并清理，若进程仍在则提示用户先结束它，不强杀。
- [x] **Step 1: 写失败测试**：`cli::updown::up_restores_settings_on_sigterm_and_sigint`（以子进程运行 `litellm up`，发信号后文件逐字节等于原文件）、`cli::updown::down_recovers_after_sigkill_leaves_residue`、`cli::updown::second_up_is_refused_while_first_is_alive`、`cli::updown::down_refuses_to_touch_files_of_a_live_up`、`cli::updown::up_does_not_overwrite_edits_the_user_made_while_running`。
- [x] **Step 2 至 5**：红灯、实现、过滤测试 `cli::updown`、Commit `feat(cli): add up and down with crash recovery`。

---

### Task 22: `claude`、`codex`、`opencode`、`pi` 启动器

**Files:** Create: `crates/cli/src/cmd/agents.rs`；Test: `tests/test_suite/suite/cli/agents.rs`

**Interfaces:**
- Produces: `litellm claude|codex|opencode|pi [-- args]`：取得或创建名为 `integration:<agent>:<host>` 的 key（`<host>` 为本机主机名，先 `GET keys` 过滤复用，仅在没有可用 key 时 `POST keys`，带 `Idempotency-Key`），读取 `GET /v1/models` 的 `x_litellm`，注入环境变量后 `exec` 子进程（Claude Code 用 `ANTHROPIC_BASE_URL` 与 `ANTHROPIC_AUTH_TOKEN`，Codex 用 provider 配置，pi 写入 `models.json` 的 provider 项且 key 以 `$` 引用方式写入），子进程退出时清理临时项；key 经子进程环境传递，**不出现在命令行参数**。
- [x] **Step 1: 写失败测试**：`cli::agents::reuses_the_integration_key_instead_of_creating_a_new_one_each_run`、`cli::agents::injected_env_has_base_url_and_token_but_args_do_not`（用一个测试用 `env`-回显可执行文件作为被启动的"agent"，**可执行文件是测试构造的真实二进制，不是模拟网关**）、`cli::agents::pi_models_json_references_the_key_by_variable_not_value`、`cli::agents::temporary_entries_are_cleaned_on_child_exit_and_on_signal`、`cli::agents::exit_status_of_the_child_is_propagated`。
- [x] **Step 2 至 5**：红灯、实现、过滤测试 `cli::agents`、Commit `feat(cli): launch coding agents through the gateway`。

---

### Task 23: `statusline`

**Files:** Create: `crates/cli/src/cmd/statusline.rs`；Test: `tests/test_suite/suite/cli/statusline.rs`

**Interfaces:**
- Consumes: `DataClient::session_summary`，端点 `GET /v1/sessions/{session_id}/summary` 由 P8 新增任务提供（控制方裁定，编号待回填），是 **P11 入口阻塞项**：该端点未交付时本任务不开工，不用 skip 掩盖。
- Produces: `litellm statusline [--claude|--codex-hook]`：stdin 读 JSON（Claude Code statusLine 或 Codex Stop hook 的输入），输出路由到的模型、本会话请求数与费用；缓存文件在 `<ConfigDir>/statusline/<session>.json`（0600），**只保存网关的回答**，每个会话每 TTL（常量，默认 5 秒，写入 `--help`）最多请求一次网关；失败时输出降级文本并以退出码 0 返回（状态栏不能因网关故障报错）；冷启动目标毫秒级，测试用上限 300 ms 的宽松断言以避免抖动。
- [x] **Step 1: 写失败测试**：`cli::statusline::cache_holds_only_the_gateway_answer_and_no_key`（S3）、`cli::statusline::at_most_one_gateway_request_per_session_per_ttl`（`ServerProcess` 请求计数）、`cli::statusline::gateway_down_prints_degraded_text_and_exits_0`、`cli::statusline::cold_start_prints_within_300ms_with_a_warm_cache`、`cli::statusline::malformed_stdin_does_not_panic`、`cli::statusline::codex_hook_mode_reads_the_stop_hook_json_and_prints_the_summary`（`--codex-hook`，输入取 Codex Stop hook 的 JSON 形状，出处与核对日期写在用例旁）、`cli::statusline::codex_hook_mode_never_fails_the_hook_when_the_gateway_is_down`、`cli::statusline::session_summary_is_limited_to_the_key_owner`（用另一个用户的 key 取同一 session 得 404 或 403）。
- [x] **Step 2 至 5**：红灯、实现、过滤测试 `cli::statusline`、Commit `feat(cli): add the statusline command`。

**[实现期回写 2026-12-06，lane test-debt]** Step 1 的 `cli::statusline::codex_hook_mode_reads_the_stop_hook_json_and_prints_the_summary` 补写：输入取 Python 参考的 Codex Stop hook 形状 `{"hook_event_name":"Stop","session_id":...,"transcript_path":...}`（出处 `a713ed6bab:tests/unit/proxy/client/cli/test_statusline_script.py` 的 `TestCodexMode` 与 `statusline_script.py` 模块说明，核对日期 2026-12-06，写在用例旁），断言退出码 0、输出含摘要、只请求一次 `/v1/sessions/s1/summary` 且用 Codex 集成的 key。`codex_hook_mode_never_fails_the_hook_when_the_gateway_is_down` 改用同一输入并保存 Codex 集成的 key（原先保存的是 Claude 的 key，网关故障分支实际没有走到）。**DESIGN-GAP（待用户裁定）**：Python 参考的 Codex 模式输出 `{"systemMessage":"\n<摘要>"}` JSON，失败时什么都不输出（Codex 会拒绝非 JSON 的 hook 输出）；Rust 现状输出纯文本摘要，失败时输出 `litellm: unavailable`。设计 §8.27.1 未规定 Codex 模式的输出形态。新用例只断言输出含摘要文本，两种形态都成立。**[协调方按推荐裁定 2026-12-06：ruling 103]** 取 (a) 与参考一致：`crates/cli/src/cmd/statusline.rs` 的 Codex 模式成功时只输出 `{"systemMessage":"\n<摘要>"}`，失败时什么都不输出；两个 Codex 用例改为断言精确 JSON 与空输出；设计 §8.27.1 "Codex Stop hook" 段已回写。

---

### Task 24: `debug claude` 与 `debug install-claude-command`

**Files:** Create: `crates/cli/src/cmd/debug.rs`；Test: `tests/test_suite/suite/cli/debug.rs`

**Interfaces:**
- Produces: `litellm debug claude <session_id> [--out <file>]`：拉取 `sessions/{id}/request-logs`，对失败轮次与最近几轮（常量 N=3）拉取 `request-logs/{id}/body`，生成 Markdown 报告；**没有 `request_logs:read_body` 权限（403）时只输出元数据**并在报告首行注明；`install-claude-command` 写入 Claude Code 的 slash command 文件（路径固定在 `~/.claude/commands/`，写前备份，沿用 Task 20 的 `undo`）。报告写文件时权限 0600（可能含对话正文）。
- [x] **Step 1: 写失败测试**：`cli::debug::report_includes_bodies_only_with_read_body_permission`、`cli::debug::forbidden_body_degrades_to_metadata_only_and_says_so`、`cli::debug::report_file_is_0600`、`cli::debug::unknown_session_exits_5`、`cli::debug::install_claude_command_is_idempotent_and_backed_up`。
- [x] **Step 2 至 5**：红灯、实现、过滤测试 `cli::debug`、Commit `feat(cli): add session debug reports`。

---

### Task 25: `admin kek`、`autoroute configure`、`completion`

**Files:** Create: `crates/cli/src/cmd/{admin.rs, autoroute.rs}`；Test: `tests/test_suite/suite/cli/{admin.rs, autoroute.rs, surface.rs}`

**Interfaces:**
- Produces: `litellm admin kek status|rotate`（调用 `system/instances` 与 `system/kek`：GET 状态、POST 启动 rewrap，路径与方法以 Task 1 记录的 P10 为准；`rotate` 需要 `--yes` 或交互确认，且在状态为 `waiting_for_instances` 时打印哪些实例未加载新 KEK）；`litellm autoroute configure`（创建或更新 `router-profiles`，之后用 `litellm up --model <profile>`，设计规定 `autoroute start/stop` **不对等**，不实现，`--help` 说明原因）；`completion` 已在 Task 13 交付。
- [x] **Step 1: 写失败测试**：`cli::admin::kek_status_prints_phase_and_instances_without_key_material`、`cli::admin::kek_rotate_requires_confirmation_and_surfaces_missing_instances`、`cli::autoroute::configure_creates_then_updates_the_same_profile_idempotently`、`cli::autoroute::start_and_stop_are_not_commands_and_help_explains_why`、`cli::surface::command_tree_matches_design_8_27_1`（遍历 `Cli::command()` 的一级与二级命令，与设计 §8.27.1 命令表的集合相等，改动任一命令名必须失败）。
- [x] **Step 2 至 5**：标准步骤，过滤词 `cli::admin cli::autoroute cli::surface`，Commit `feat(cli): add kek admin and autoroute configure`。

---

### Task 26: VS Code 扩展：模型提供方与流式聊天

**Files:**
- Create: `clients/vscode/{package.json, package-lock.json, tsconfig.json, .vscodeignore, src/{extension.ts, models.ts, chat.ts, config.ts}, test/{models.test.ts, chat.test.ts, config.test.ts}}`
- Test: `tests/test_suite/suite/client/vscode.rs`（`test_suite` 以子进程方式运行 `node --test`）

**Interfaces:**
- Consumes: 数据面 `GET /v1/models`（`x_litellm`：`mode`、`max_input_tokens`、`max_output_tokens`、`input_cost_per_mtok`、`output_cost_per_mtok`、`supported_reasoning_efforts`、`capabilities`）与流式 `POST /v1/chat/completions`。
- Produces: 扩展把网关注册为 VS Code 的 language model provider；`models.ts` 的纯函数 `toModelInformation(m: GatewayModel): LanguageModelChatInformation`（显示价格、上下文上限、可选 reasoning effort）与 `parseModelList(body: unknown): GatewayModel[]`（未知字段忽略，缺 `id` 的条目丢弃并计数）；`chat.ts` 的流式 SSE 解码；`config.ts`：网关地址与 API key 配置，**API key 存 VS Code `SecretStorage`，不写 `settings.json`**，非回环主机拒绝 `http://`（与 OD-11 同口径）。
- 测试策略：扩展逻辑写成不依赖 `vscode` 模块的纯 TS 并用 Node 内置 `node:test` 运行（不新增测试框架依赖）；与 VS Code 宿主相关的 `@vscode/test-electron` 用例需要下载 VS Code 并联网，写成 live 用例（需用户确认联网，登记欠账 P11-G6）。依赖钉死：`package.json` 精确版本，`package-lock.json` 入库，`npm ci --ignore-scripts`，只含 `typescript`、`@types/vscode`、`@types/node` 等必要开发依赖，锁文件每个包带 `integrity`（沿用 `tests/test_suite/sdk/` 的先例与校验方式）。
- [x] **Step 1: 写失败测试**：`client::vscode::node_unit_tests_pass`（`require_tools(["node","npm"])` 加 `live::require` 的 `LITELLM_TEST_NETWORK=1`：`npm ci` 与 `tsc` 需要联网，沿用 `tests/test_suite/src/sdk.rs` 的先例，把其 `npm_ci` 与 `install_is_current` 抽成共享的 `src/node_project.rs` 供两处使用，登记到 G1 开关组，P11-G12；子进程 `node --test` 于 `clients/vscode/test`）、Node 侧用例：`models.test.ts` 的 `parses_x_litellm_and_ignores_unknown_fields`、`drops_entries_without_id_and_counts_them`、`reasoning_efforts_are_exposed_only_when_supported`；`chat.test.ts` 的 `decodes_sse_deltas_and_stops_at_done`、`cancellation_aborts_the_request`；`config.test.ts` 的 `rejects_plain_http_to_non_loopback`、`api_key_is_read_from_secret_storage_not_settings`。`client::vscode::lockfile_has_integrity_for_every_package_and_exact_versions`（扫描 `package-lock.json` 与 `package.json`）。
- [x] **Step 2: 红灯**：`client::vscode::*` 因文件缺失失败；**Step 3: 实现**；**Step 4: 过滤测试** `client::vscode`，需要 `node`（`require_tools`），本机有，期望 PASS。
- [x] **Step 5: Commit** `feat(vscode): add the gateway language model provider extension`。

---

### Task 27: VS Code 扩展打包与发布准备

**Files:** Create: `clients/vscode/{README.md, scripts/package.sh}`；Modify: `clients/vscode/package.json`；Test: `tests/test_suite/suite/client/vscode_package.rs`

**Interfaces:**
- Produces: 构建 `.vsix` 的脚本 `clients/vscode/scripts/package.sh`（`npm ci --ignore-scripts`、`tsc`、`vsce package`，`@vscode/vsce` 精确版本进锁文件，输出 `dist/litellm-vscode-<version>.vsix`）；清单字段 `publisher`、`engines.vscode`、`repository`、`license` 齐全。**不发布**（OD-9）：Marketplace 与 Open VSX 的发布步骤只存在于 Task 42 的 `release.yml` 中、默认 `publish: false`、需要用户提供令牌。
- [x] **Step 1: 写失败测试**：`client::vscode_package::package_script_builds_a_vsix_whose_manifest_matches_package_json`（`require_tools(["node","npm"])`，运行脚本，解压 `.vsix`（zip）读 `extension/package.json`）、`client::vscode_package::vsix_contains_no_source_maps_tests_or_node_modules_secrets`（只含声明文件列表内的内容）、`client::vscode_package::script_does_not_publish`（扫描脚本无 `vsce publish`、`ovsx publish`）。
- [x] **Step 2 至 4**：红灯、实现、过滤测试；**Step 5: Commit** `build(vscode): package the extension as a vsix without publishing`。

---

### Task 28: Terraform provider 骨架与 `litellm_key` 资源（端到端范例）

**Files:**
- Create: `clients/terraform-provider-litellm/{go.mod, go.sum, main.go, internal/{provider/provider.go, client/client.go, resources/key.go, resources/key_test.go}}`
- Test: `tests/test_suite/suite/client/terraform.rs`

**Interfaces:**
- Consumes: `/admin/v1`（Task 1 记录的路径、`If-Match`、`Idempotency-Key`、错误信封），OpenAPI 快照 `crates/client/openapi/admin-v1.json`（作为字段对照的唯一来源）。
- Produces: provider 配置块 `endpoint`（必填，`https://` 或回环 `http://`，其他拒绝）、`api_key`（`Sensitive`，环境变量 `LITELLM_API_KEY` 作回退，ServiceAccount key，带 `admin:write` scope，§6.1）、`ca_bundle_file`（只追加信任，无任何"跳过校验"属性，S4）；`litellm_key` 资源：属性对应 `keys` 资源字段，`version` 加 `If-Match` 做乐观并发，创建带 `Idempotency-Key`（由资源 ID 的确定性哈希生成，使重试不重复创建），明文 key `sensitive`、仅创建时写入 state、之后不读回（S13），"动作型资源"改为属性 `blocked = true`。使用 `terraform-plugin-framework`，Go 的小版本与依赖精确钉在 `go.mod` 与 `go.sum`。
- [x] **Step 1: 写失败测试（Go）**：`TestKeyResourceMarksPlaintextSensitiveAndNeverReadsItBack`、`TestKeyUpdateSendsIfMatchAndMapsConflictToDiagnostic`、`TestKeyCreateIsIdempotentAcrossRetries`、`TestProviderRejectsInsecureEndpointAndExposesNoInsecureAttribute`、`TestKeyBlockedAttributeReplacesBlockAction`；对照测试 `TestSchemaFieldsMatchOpenAPI`（读快照，断言资源 schema 的每个可写属性都在 OpenAPI 的 `keys` 请求体中，Review Focus 4）。`test_suite` 侧 `client::terraform::go_unit_tests_pass`：`require_tools(["go"])`，运行 `go test ./...`（单元，不依赖网关），本机无 Go 则 skip 并登记 P11-G5。
- [x] **Step 2: 红灯**（有 Go 时 `go vet` 失败）；**Step 3: 实现**；**Step 4: 有 Go 时过滤测试 `client::terraform` 期望 PASS，否则 skip 记录**；
- [x] **Step 5: Commit** `feat(terraform): add the provider skeleton and the key resource`。

---

### Task 29a: Terraform provider 资源（租户族）

**Files:** Create: `clients/terraform-provider-litellm/internal/resources/{org.go, team.go, user.go, membership.go}` 与同名 `_test.go`

**Interfaces:**
- Consumes: Task 28 的 provider 与 `internal/client` 包；Task 1 Step 7 固化的"Terraform 资源与数据源清单"表（每行写明 Terraform 名、OpenAPI 路径、归属族，**只收 P10 实际存在的资源**，旧 provider 的 `resource_team` 等名称只作线索）。本任务只实现该表中"租户族"的行。
- Produces: 每个资源一个 Go 文件，统一经 `internal/client` 的泛型 `Create/Read/Update/Delete`（`If-Match`、`Idempotency-Key`、Read 发现远端 404 即从 state 移除），`members` 块替代旧的 `*_member_add` 动作型资源，`blocked = true` 属性替代 `team_block`。
- [x] **Step 1: 写失败测试（Go）**：每个资源各一个 `Test<Resource>CreateReadUpdateDeleteRoundtrip`，通用的 `TestReadRemovesResourceFromStateWhenRemoteIs404`、`TestImportByIDSetsVersion`、`TestSchemaFieldsMatchOpenAPI`（Review Focus 4，覆盖本任务资源）、`TestMembersBlockReplacesMemberAddActions`。
- [x] **Step 2 至 5**：标准步骤（有 Go 时过滤词 `client::terraform`），Commit `feat(terraform): add tenancy resources`。

---

### Task 29b: Terraform provider 资源（模型族）

**Files:** Create: `clients/terraform-provider-litellm/internal/resources/{model_group.go, deployment.go, router_profile.go, price_override.go}` 与同名 `_test.go`

**Interfaces:**
- Consumes: Task 29a 的共用泛型与 Task 1 Step 7 的清单（"模型族"行）。
- Produces: 对应 §8.11 的 `model-groups`、`deployments`、`router-profiles`、`price-overrides`；deployment 的凭证只以 `credential_id` 引用，不接受明文。
- [x] **Step 1: 写失败测试（Go）**：每个资源的 roundtrip，`TestDeploymentRejectsInlineCredentialPlaintext`、`TestSchemaFieldsMatchOpenAPI`（覆盖本任务资源）。
- [x] **Step 2 至 5**：标准步骤，Commit `feat(terraform): add model resources`。

---

### Task 30a: Terraform provider 资源（凭证与访问族）

**Files:** Create: `clients/terraform-provider-litellm/internal/resources/{credential.go, access_group.go, jwt_key_mapping.go, project.go}` 与同名 `_test.go`

**Interfaces:**
- Consumes: Task 29a 的共用泛型与清单（"凭证与访问族"行）。
- Produces: 对应资源；`credential` 的明文属性 `Sensitive`、仅创建与更新时写入 state、不读回，且不出现在 plan 输出。
- [x] **Step 1: 写失败测试（Go）**：每个资源的 roundtrip，`TestCredentialPlaintextNeverAppearsInStateAfterReadOrPlanOutput`、`TestSchemaFieldsMatchOpenAPI`。
- [x] **Step 2 至 5**：标准步骤，Commit `feat(terraform): add credential and access resources`。

---

### Task 30b: Terraform provider 资源（工具与集成族）、数据源与发布清单

**Files:** Create: `clients/terraform-provider-litellm/internal/resources/{mcp_server.go, guardrail.go, prompt.go, vector_store.go}`、`internal/datasources/*.go`（每个 data source 一个文件，名单取自 Task 1 Step 7 的清单"数据源"行）与同名 `_test.go`；Create: `clients/terraform-provider-litellm/{README.md, .goreleaser.yaml, terraform-registry-manifest.json}`

**Interfaces:**
- Produces: 工具与集成族资源；data source 只读，按 id 或唯一名称查询；`TestEveryResourceAndDataSourceMapsToAnOpenAPIResource` 保证 provider 声明的名集合映射到 OpenAPI 路径集合，**不允许凭空资源**。发布产物的签名：Terraform Registry 要求 GPG 签名的校验和文件与 manifest，本任务只产出 `goreleaser` 配置草案与 manifest（工具钉版本、校验），实际签名与注册需要用户的 GPG 密钥与 Registry 账号（OD-9），默认不执行。
- [x] **Step 1: 写失败测试（Go）**：各资源 roundtrip、`TestEveryResourceAndDataSourceMapsToAnOpenAPIResource`、`TestDataSourceReadsByNameAndFailsClearlyWhenAmbiguous`、`TestManifestDeclaresProtocolVersion6`（协议版本常量写一处并引用核对日期）。
- [x] **Step 2 至 5**：标准步骤，Commit `feat(terraform): add tooling resources, data sources and the release manifest`。

---

### Task 31: Terraform 验收接入 `test_suite`（OD-7）

**Files:** Modify: `tests/test_suite/suite/client/terraform.rs`；Create: `clients/terraform-provider-litellm/internal/acceptance/acceptance_test.go`

**Interfaces:**
- Produces: `client::terraform::acceptance_against_a_real_gateway`：`require_tools(["go","terraform"])`，由 `ServerProcess` 启动网关（真实 PG 与 Redis）、通过 P10 的 bootstrap 创建一把 ServiceAccount key（`admin:write`），环境变量 `LITELLM_TF_ACC_BASE_URL`、`LITELLM_TF_ACC_API_KEY`、`TF_ACC=1` 传给 `go test ./internal/acceptance/...`；测试在 `dist/test_suite/<用例名>/` 工作。testcontainers 变体 `client::terraform::acceptance_against_a_containerized_gateway` 要求 Docker，写成 live 用例（skip，登记 P11-G4）。
- [ ] **Step 1: 写失败测试**：上述两个 Rust 用例（缺工具时 skip），Go 侧的 `TestAccKeyLifecycle`（apply、plan 无漂移、修改后 apply、destroy 后库中无该 key）、`TestAccKeyPlaintextOnlyInStateAtCreate`。
- [ ] **Step 2 至 5**：红灯、实现、过滤测试 `client::terraform`、Commit `test(terraform): run provider acceptance tests from the test suite`，正文写明偏离 testcontainers 字面的原因（OD-7），并在 Task 43 回写设计。

**[实现期回写 2026-12-06，lane test-debt；协调方按推荐裁定 2026-12-06：ruling 103]** testcontainers 变体 `client::terraform::acceptance_against_a_containerized_gateway` 删除：它是无启动逻辑的 `panic!` 桩（无工具时 skip 记 ok，有工具时必然失败），补全需要在 compose 栈上另开 `auth.break_glass` 的测试配置并重复 `ServerProcess` 用例的同一套 Go 验收。本任务的 Rust 用例只剩 `acceptance_against_a_real_gateway`（OD-7 的默认路径）；镜像由 `deploy::compose::real_compose_up_serves_ready` 等验收。P11-G4 欠账随之撤销（登记表与 `docs/parity/live_debts.toml` 由 lane live-debt-gate 删除该 id）。设计 §8.27.3、附录 A.4 Terraform provider 行、`adr_044` OD-7、`docs/parity/ledger.toml` 证据 a4-07 已同步。

---

### Task 32: distroless 镜像（server 与 CLI）

**Files:** Create: `deploy/docker/{Dockerfile, Dockerfile.cli, .dockerignore}`；Test: `tests/test_suite/suite/deploy/docker.rs`

**Interfaces:**
- Consumes: Task 3 的 `healthcheck`、Task 6 的矩阵构建产物。
- Produces:
  - `Dockerfile` 多阶段：builder 阶段（固定 Rust 版本镜像按摘要，`ARG BASE_DIGEST` 必须显式传入，缺省则构建失败，构建命令 `cargo build --profile release-fast --locked -p litellm-server`，不带 `--all-features` 之外的特性裁剪，因为设计规定只发一个全量构件）；最终阶段 `gcr.io/distroless/cc-debian12:nonroot`（设计 §8.27.4，需要 glibc），按摘要钉死；只复制 `litellm-server` 二进制（console 静态资源已编入）；CA 证书与 tzdata 由该基础镜像提供，**不再额外复制**，除非 `xtask` 检查发现缺失；`USER 65532:65532`；`ENTRYPOINT ["/litellm-server"]`；`HEALTHCHECK` 为 exec 形式 `["/litellm-server","--config","/etc/litellm/litellm.toml","healthcheck"]`（显式带路径，distroless 没有默认配置，OD-6，被否决则删除此行，Docker 层不设健康检查）；`EXPOSE 4000`；`--role` 与 `--config` 通过 `CMD` 默认值与 Pod args 传入；无 `RUN` 出现在最终阶段（distroless 没有 shell）。
  - `Dockerfile.cli`：同样的多阶段，目标是 `litellm` CLI 的 musl 静态二进制放入 `gcr.io/distroless/static-debian12:nonroot`（按摘要钉死，不用 `scratch`，保留 CA 证书与 tzdata），非 root，`ENTRYPOINT ["/litellm"]`。
  - 只读根文件系统：镜像本身不写任何路径，运行时由 chart 与 compose 设置 `readOnlyRootFilesystem` 并只挂载 `emptyDir` 到 `/tmp`（server 没有本地持久状态，`adr_013`）。
  - 多架构：`linux/amd64`、`linux/arm64`，由 `buildx` 构建（Task 33）。
- [ ] **Step 1: 写失败测试**（本机无 Docker，用 Rust 静态检查 Dockerfile 文本）：`deploy::docker::final_stage_is_nonroot_distroless_without_shell`（解析最后一个 `FROM`，是 `gcr.io/distroless/cc-debian12:nonroot@sha256:`，其后无 `RUN`，有 `USER` 且非 root 非 0，S7）、`deploy::docker::every_base_image_is_pinned_by_digest_or_required_arg`、`deploy::docker::entrypoint_and_healthcheck_use_exec_form`、`deploy::docker::final_stage_copies_only_the_server_binary`、`deploy::docker::build_uses_locked_and_the_release_fast_profile`、`deploy::docker::cli_image_is_nonroot_and_static`、`deploy::docker::real_image_build_and_run_is_skipped_without_docker`（`require_tools(["docker"])`，有 Docker 时真实构建、以非 root 运行、`docker inspect` 核对用户与只读根，登记 P11-G3）、`deploy::docker::hadolint_passes`（`require_tools(["hadolint"])`，skip 登记，安装需用户确认）。
- [ ] **Step 2: 红灯**；**Step 3: 实现**；**Step 4: 过滤测试** `deploy::docker`，期望静态用例 PASS，依赖工具的 skip。
- [ ] **Step 5: Commit** `build(docker): add distroless images for the server and the cli`。

---

### Task 33: 镜像流水线（多架构、SBOM、扫描、签名）

**状态（2026-11-12）：用户裁定"CI later, not now"，本任务推迟，不开工。不创建 `.github/workflows` 与任何 CI 配置，门禁只以 `xtask` 命令存在。见 E-OD1-1。**

**Files:** Create: `.github/workflows/image.yml`；Test: `tests/test_suite/suite/deploy/ci.rs`（追加）

**Interfaces:**
- Produces: `image.yml`：`buildx` 构建 `linux/amd64,linux/arm64`，`--provenance` 与 SBOM 附加，`syft` 生成 CycloneDX（工具按钉死版本下载并校验 SHA-256），漏洞扫描（`grype` 或 `trivy`，二选一，钉版本校验和，**HIGH 与 CRITICAL 使作业失败**，忽略项在 `.grype.yaml`（或 `.trivyignore`）中每条带理由与复核日期，S8），`xtask zero-python --image <tar>`（Task 34），`cosign` keyless 签名（OD-8，OIDC 权限 `id-token: write` 仅限签名作业），推送目的地为 OCI registry 的步骤受 `inputs.publish == 'true'` 守卫，默认 `false`（OD-9）。
- [ ] **Step 0: 前置检查点**：确认 Task 1 Step 8 已取得用户对 CI 托管位置（OD-1）的确认，未确认不开工。
- [ ] **Step 1: 写失败测试**：`deploy::ci::image_workflow_scans_and_fails_on_high`（断言含扫描步骤与失败阈值 HIGH）、`deploy::ci::image_workflow_publish_is_opt_in_and_signing_is_keyless`、`deploy::ci::ignore_entries_carry_reason_and_review_date`、`deploy::ci::workflows_obey_supply_chain_rules`（S11，对新文件生效）、`deploy::ci::image_workflow_runs_the_zero_python_image_scan`。
- [ ] **Step 2 至 5**：红灯、实现、过滤测试、Commit `ci(image): build, scan, attest and sign the images`，真实运行登记 P11-G3。

---

### Task 34: `xtask zero-python` 镜像扫描（设计 §2.4、路线图 P11 退出条件）

**Files:** Modify: `xtask/src/{zero_python.rs, main.rs, Cargo.toml}`；Test: `tests/test_suite/suite/xtask/zero_python.rs`（追加）

**Interfaces:**
- Consumes: 既有 `zero_python` 对仓库文件与 Dockerfile 指令的扫描。
- Produces: `xtask zero-python --image <path-to-oci-or-docker-save-tar>`：读取 tar，逐层（gzip 或非压缩）枚举文件路径，命中以下任一即失败：`.py`、`.pyc`、`.pyi`、`.ipynb`、名为 `python`、`python2`、`python3`、`python3.*`、`pip`、`pip3` 的文件或符号链接、`site-packages` 或 `dist-packages` 路径、`pyproject.toml`、`requirements*.txt`、`Pipfile*`、`poetry.lock`、`.python-version`、`tox.ini`、首行 shebang 含 `python` 的可执行文件（只检查前 128 字节）。输出命中清单与所在层。`tar` 依赖仅加入 `xtask`。
- [x] **Step 1: 写失败测试**（测试按 OCI 规范用 `tar` 在测试内构造层，规范出处写在用例旁）：`xtask::zero_python::image_with_python_is_rejected`、`xtask::zero_python::image_with_python_shebang_script_is_rejected`、`xtask::zero_python::image_with_site_packages_dir_is_rejected`、`xtask::zero_python::clean_distroless_like_image_passes`、`xtask::zero_python::whiteout_files_remove_earlier_layer_hits`（后一层的 `.wh.` 删除标记使前一层的 python 文件不算存在，防误报）、`xtask::zero_python::malformed_tar_is_an_error_not_a_pass`。
- [x] **Step 2 至 5**：红灯、实现、过滤测试 `xtask::zero_python`、Commit `feat(xtask): scan container images for python files`。

---

### Task 35: Helm chart 基础（Deployment、Service、ConfigMap、Secret 引用、探针、停机窗口）

**Files:**
- Create: `deploy/helm/litellm/{ci/test-values.yaml, Chart.yaml, values.yaml, values.schema.json, .helmignore, templates/{_helpers.tpl, deployment.yaml, service.yaml, configmap.yaml, serviceaccount.yaml, NOTES.txt}}`
- Test: `tests/test_suite/suite/deploy/helm.rs`；Modify: `tests/test_suite/Cargo.toml`（YAML 解析 dev-dependency，选型写入提交正文）

**Interfaces:**
- Produces（`values.yaml` 键名即契约）：`image.{repository, digest, pullPolicy}`（**必须给 `digest`**，不用可变标签）、`role`（`all`，Task 36 增 `split`）、`replicaCount`、`server.{listenPort: 4000, shutdownGrace: "30s", drainTimeout: "30s"}`、`postgres.closeTimeout: "30s"`、`terminationGracePeriodSeconds`（默认 **150**）、`config.bootstrap`（引导 TOML 文本，默认取自 `config/litellm.example.toml` 的最小可运行子集，只含 `secret://env/<VAR>` 引用）、`secrets.{pgUrl, pgListenUrl, redisUrl, kek, masterKey, license, drainToken}` 各为 `{existingSecret, key}`，`resources`、`podSecurityContext`、`containerSecurityContext`、`drain.enabled`（默认 `false`，需 `secrets.drainToken`，OD-6）。
  - 渲染要求：Deployment 的 `args` 为 `--config /etc/litellm/litellm.toml --role <role>`，ConfigMap 挂载为该文件；每个 secret 以 `valueFrom.secretKeyRef` 注入环境变量 `LITELLM_PG_URL`、`LITELLM_PG_LISTEN_URL`、`LITELLM_REDIS_URL`、`LITELLM_KEK_K1`、`LITELLM_MASTER_KEY`、`LITELLM_DRAIN_TOKEN`（与示例配置一致，授权导入变量名以 P6 回写到示例配置的为准，Step 0 核对）；`livenessProbe` 为 `httpGet /health/live`，`readinessProbe` 为 `httpGet /health/ready`，`startupProbe` 为 `httpGet /health/ready` 并给足启动窗口（§8.12 启动顺序含 schema、KEK、LISTEN、快照，`failureThreshold` 乘 `periodSeconds` 至少 120 秒）；`/health/ready` 在 SIGTERM 后即 503，故不需要为摘流量另设 readiness 钩子；`/tmp` 为 `emptyDir`，根文件系统只读；`automountServiceAccountToken: false`（K8s endpoint 发现只用 DNS，§8.14.1）；ServiceAccount 注解位供 IRSA 与 Workload Identity。
  - **停机窗口规则（Review Focus 1）**：`_helpers.tpl` 的 `litellm.minTerminationGrace` 计算 `(drain.enabled ? drainTimeout : 0) + 2 * shutdownGrace + 5 + postgres.closeTimeout + 5` 秒（humantime 字符串由 helper 解析为秒，只支持 `s`、`m`、`h` 后缀，其余在 schema 层拒绝），模板在 `terminationGracePeriodSeconds` 小于该值时 `fail` 并给出算式；`values.schema.json` 校验 `image.digest` 格式、`shutdownGrace` 与 `closeTimeout` 的时长格式。默认值 150 大于默认下的 100（不含 drain）与 130（含 drain）。
  - **drain 用法**：`drain.enabled = true` 时 `lifecycle.preStop.exec.command = ["/litellm-server","--config","/etc/litellm/litellm.toml","drain"]`，token 经 `LITELLM_DRAIN_TOKEN` 环境变量，不出现在 Pod spec 明文（OD-6）；否则不设 preStop。`/health/backlog` 与 `/health/shared-status` 不对外暴露 Service 之外的路径控制（它们需要 token 或 admin，chart 不做特别处理）。
- [ ] **Step 0: 核对** P6、P8 是否已向 `config/litellm.example.toml` 增加新必需键（授权导入、`/metrics` 端口），以实际为准更新 `config.bootstrap` 默认与环境变量清单。
- [ ] **Step 1: 写失败测试**（解析 `values.yaml` 与 `values.schema.json`，不需要 helm）：`deploy::helm::defaults_meet_the_security_baseline`（S9，读 `values.yaml` 的 `containerSecurityContext`、`podSecurityContext`：`runAsNonRoot: true`、`readOnlyRootFilesystem: true`、`allowPrivilegeEscalation: false`、`capabilities.drop` 含 `ALL`、`seccompProfile.type: RuntimeDefault`、`resources.requests` 与 `limits` 均有 cpu 与 memory）、`deploy::helm::no_plaintext_secret_in_values_or_templates`（S10，`values.yaml` 中 `secrets.*` 只含 `existingSecret` 与 `key`，模板文本中 `LITELLM_*` 环境变量只通过 `secretKeyRef`，无 `password:`、`token:` 字面值）、`deploy::helm::default_termination_grace_covers_the_documented_worst_case`（从 `values.yaml` 取 `shutdownGrace`、`drainTimeout`、`closeTimeout` 与 `terminationGracePeriodSeconds`，用与 helper 相同的算式在 Rust 里复算，断言默认值不小于）、`deploy::helm::probes_use_the_server_health_endpoints_and_startup_window_is_long_enough`、`deploy::helm::config_example_subset_passes_check_config`（把 `config.bootstrap` 默认值写入文件，用 `litellm-server check-config` 子进程校验退出 0）、`deploy::helm::chart_name_version_and_appversion_are_consistent_with_workspace_version`。
- [ ] **Step 2: 红灯**；**Step 3: 实现**；**Step 4: 过滤测试** `deploy::helm`，期望 PASS（仅静态部分）。
- [ ] **Step 5: Commit** `feat(helm): add the base chart with probes, secret references and a shutdown window check`。

---

### Task 36: Helm chart 扩展（db-init、伸缩、可用性、网络策略、监控、入口、角色拆分）

**Files:** Create: `deploy/helm/litellm/templates/{db-init-job.yaml, hpa.yaml, keda-scaledobject.yaml, pdb.yaml, networkpolicy.yaml, servicemonitor.yaml, prometheusrule.yaml, ingress.yaml, httproute.yaml}`；Modify: `values.yaml`、`values.schema.json`、`deployment.yaml`；Test: `tests/test_suite/suite/deploy/helm.rs`（追加）

**Interfaces:**
- Produces:
  - `db-init-job.yaml`：`helm.sh/hook: pre-install`、`helm.sh/hook-delete-policy: before-hook-creation,hook-succeeded`，`args: ["db","init","--config","/etc/litellm/litellm.toml"]`（Task 2），**没有** `pre-upgrade` 或 `post-upgrade`（设计：升级不运行任何 DDL，Review Focus 5），`backoffLimit` 小，PG 凭证与主 Deployment 同一 secret；`db init` 在不属于本 schema 的非空库退出 2，Job 失败使 `helm install` 失败，提示参考 §9 流程（OD-15）
  - `role: split`：渲染两个 Deployment（`--role data-plane` 与 `--role admin`）与对应 Service，`all` 时一个
  - `hpa.yaml` 与 `keda-scaledobject.yaml`（可选，按 §8.9 的并发指标 `max_concurrency` 相关指标伸缩，指标名以 P8 导出为准，Step 0 核对）
  - `pdb.yaml`：`minAvailable` 默认 1（`replicaCount > 1` 时渲染）
  - `networkpolicy.yaml`（`networkPolicy.enabled` 默认 **true**）：入口只允许来自 `ingress` 命名空间选择器与同命名空间监控的流量到 4000 与 metrics 端口；出口只允许 DNS（kube-dns，UDP 与 TCP 53）、PG 与 Redis（`networkPolicy.egress.{postgres, redis}` 的 CIDR 或选择器，必填，缺省拒绝）、443 出站到 provider（`networkPolicy.egress.providers` 默认 `0.0.0.0/0`，端口只放行 443，因此默认不会放行走 80 端口的云元数据服务）、`networkPolicy.egress.cloudMetadata.enabled`（默认 **false**）开启时才追加到 `169.254.169.254/32` 端口 80 的出口规则（GKE Workload Identity、AWS IMDS、Azure IMDS 的凭证获取需要它，设计 §8.14 允许云 SDK 访问其固定平台端点），values 注释与 NOTES 写明启用条件（使用 IRSA、Workload Identity 或节点身份时）与风险（Pod 被攻陷后可读取节点或工作负载身份令牌）。设计 §8.14 的"永不可达"封禁底线只针对**租户可控目标**，由应用层 `UrlPolicy` 承担，NetworkPolicy 不再对 `169.254.0.0/16` 一刀切；K8s Service endpoint 所需的 pod CIDR（`networkPolicy.egress.k8sServicePods`，默认空）
  - `servicemonitor.yaml`（`serviceMonitor.enabled` 默认 `false`，CRD 不一定存在）、`prometheusrule.yaml`：**规则内容取自 `deploy/prometheus/rules/litellm-slo.yaml`（P8 Task 36 交付）**，chart 用 `.Files.Get` 嵌入，不复制第二份（SSOT），该文件不存在时 Task 36 阻塞于 P8
  - `ingress.yaml` 与 `httproute.yaml`（Gateway API）互斥开关，TLS 终结由用户配置
  - 删除项确认：chart 不含 `liteadmin.yaml` 与 `migrations-job.yaml`
- [ ] **Step 0: 核对** P8 的指标端口与 `litellm-slo.yaml` 路径、KEDA 可用指标名。
- [ ] **Step 1: 写失败测试**：`deploy::helm::db_init_job_runs_only_on_pre_install`（文本检查模板含 `pre-install` 且不含 `pre-upgrade`、`post-upgrade`）、`deploy::helm::no_liteadmin_or_migrations_job_templates_exist`、`deploy::helm::network_policy_is_on_by_default_and_has_no_metadata_rule_until_enabled`、`deploy::helm::cloud_metadata_switch_adds_exactly_the_169_254_169_254_port_80_rule`、`deploy::helm::network_policy_egress_requires_postgres_and_redis_targets`（schema 层 `required`）、`deploy::helm::prometheus_rule_embeds_the_p8_slo_file_instead_of_copying_it`（模板含 `.Files.Get` 引用，chart 目录内无同名规则副本）、`deploy::helm::split_role_renders_two_deployments`（`helm` 可用时渲染，否则文本检查两处 `--role`）、`deploy::helm::service_account_does_not_automount_token_and_has_no_rbac_templates`（因无需 K8s API，§8.14.1）、`deploy::helm::pdb_only_when_more_than_one_replica`。
- [ ] **Step 2 至 5**：红灯、实现、过滤测试、Commit `feat(helm): add db-init, scaling, availability, network policy and monitoring templates`。

---

### Task 37: chart 的 `helm template` 与 `kubeconform` 校验（设计 §8.27.4）

**Files:** Modify: `tests/test_suite/suite/deploy/helm.rs`；Create: `tests/test_suite/suite/deploy/helm_render.rs`

**Interfaces:**
- Produces: `deploy::helm::render_default_and_every_mode_validates_with_kubeconform`：`require_tools(["helm","kubeconform"])`，对默认值与（`role=split`、`serviceMonitor.enabled`、`keda`、`hpa`、`ingress`、`httproute`、`drain.enabled`）组合各 `helm template` 一次，输出送 `kubeconform -strict -summary`，CRD 类资源用 `-ignore-missing-schemas` 并明确列出被忽略的 kind；`deploy::helm::rendered_pod_spec_meets_the_baseline`（S9，渲染后解析 Deployment 的 Pod spec 与上节 `values.yaml` 检查相同的字段）；`deploy::helm::template_fails_when_termination_grace_is_below_worst_case`（把 `terminationGracePeriodSeconds` 设为 90，`helm template` 退出非零且输出含算式，Review Focus 1）；`deploy::helm::template_fails_without_image_digest`。除这一例外，所有渲染用例都叠加 `deploy/helm/litellm/ci/test-values.yaml`（Create：只含格式合法的 `image.digest` 占位与测试用 `existingSecret` 名，不含任何真实值），因为默认 values 不带摘要（`image.digest` 必填）而单独 `helm template` 必败。本机没有 `helm` 与 `kubeconform`，全部 skip 并登记 P11-G7（安装需用户确认），**静态版本**（Task 35、36）已覆盖可在本机验证的部分。真实集群 `helm install` 到 kind 并跑一次滚动升级与 `db-init` 的验证需要 Docker 与 Kubernetes，登记 P11-G3。
- [ ] **Step 1 至 5**：写用例、红灯（无工具时 skip，所以"红"用 `cargo check --tests` 的编译失败确认）、实现（只是测试与辅助函数）、过滤测试 `deploy::helm`、Commit `test(helm): validate rendered manifests with kubeconform when available`。

---

### Task 38: docker compose 快速开始

**状态（2026-11-12）：部分完成，文件已写并做了 YAML 解析与 `check-config` 核对，未运行，Rust 用例与真实 `compose up` 待办，见 E-T38-1。**

**Files:** Create: `deploy/compose/{compose.yaml, .env.example, otel-collector.yaml, README.md}`；Test: `tests/test_suite/suite/deploy/compose.rs`

**Interfaces:**
- Produces: `compose.yaml`：服务 `db-init`（一次性，`command: ["db","init","--config","/etc/litellm/litellm.toml"]`，`restart: "no"`，`server` 以 `depends_on: db-init: condition: service_completed_successfully` 等待它，因 OD-15 的幂等分支，重复 `compose up` 时 `db-init` 在已初始化的库上同样退出 0）、`server`（镜像 `litellm-server`，`read_only: true`，`tmpfs: /tmp`，`user: "65532:65532"`，`cap_drop: [ALL]`，`security_opt: [no-new-privileges:true]`，健康检查 `["CMD","/litellm-server","--config","/etc/litellm/litellm.toml","healthcheck","--ready"]`，OD-6）、`postgres:16`（带 `synchronous_standby_names` 不可能在单机成立，故 compose 的引导配置设 `postgres.durability = "single_node_dev"`，文件头与 README 写明仅供试用、不具备设计的同步持久化保证，`adr_013`）、`redis:7`、可选 `otel-collector`（profile `observability`）。**端口只发布 `4000`**（S12），PG 与 Redis 只在内部网络。`.env.example` 含 `LITELLM_MASTER_KEY`、`LITELLM_KEK_K1`（示例值写成"请生成 32 字节随机数的 base64"的占位，**不提供可直接使用的默认密钥**）、`LITELLM_DRAIN_TOKEN`、`POSTGRES_PASSWORD`。
- 规则：镜像引用按摘要或由 `.env` 的必填变量提供，不用 `latest`。
- [ ] **Step 1: 写失败测试**：`deploy::compose::defaults_expose_only_the_gateway_port`、`deploy::compose::server_is_readonly_nonroot_with_dropped_capabilities`、`deploy::compose::env_example_has_no_usable_default_secrets`（占位值不是合法 32 字节 base64 的随机值，防止有人直接部署）、`deploy::compose::images_are_not_latest`、`deploy::compose::server_waits_for_db_init_completion_and_db_init_has_no_restart`、`deploy::compose::bootstrap_config_in_compose_passes_check_config`、`deploy::compose::real_compose_up_serves_ready`（`require_tools(["docker"])`，登记 P11-G3）。
- [ ] **Step 2 至 5**：红灯、实现、过滤测试 `deploy::compose`、Commit `feat(compose): add the local trial stack`。

---

### Task 39: 部署用 Terraform 模块（AWS）

**状态（2026-11-12）：部分完成，模块已写，未经 `terraform validate`，Rust 用例与 live 验证待办，见 E-T39-1。**

**Files:** Create: `deploy/terraform/aws/{main.tf, variables.tf, outputs.tf, versions.tf, README.md, modules/...}`；Test: `tests/test_suite/suite/deploy/terraform_modules.rs`

**Interfaces:**
- Produces: 只部署**单一** `litellm-server` 镜像，`role` 变量可选拆成 data-plane 与 admin 两组服务（ECS Fargate，OD-14）；托管 PG（Aurora，开启同步副本或等价的多 AZ 同步持久化并在文档说明与 `adr_013` 的对应关系，网关 DB 角色授予 `pg_monitor`）、Redis（ElastiCache，Cluster 模式可选）、负载均衡、IAM（任务角色只授予所需 secret 读取）、Secrets Manager 的 secret 引用；**没有迁移任务**，改为一次性 `db-init` 任务；`terminationGracePeriodSeconds` 的等价物是任务定义的 `stopTimeout`，其上限以 AWS 官方文档核对（来源与核对日期写入 README 与变量注释），变量 `validation` 块拒绝"最坏关停耗时（`2 x shutdown_grace + 5 + close_timeout + 5`，开启 drain 时再加 `drain_timeout`）超过该上限"的组合，并在 README 说明默认值下是否留有余量。
  - **OD-14（新增开放决策）**：AWS 目标是 ECS Fargate 还是 EKS。设计 §8.27.3 只说"保留旧模块的托管 PG、Redis、负载均衡、IAM 与 secret"。**推荐 ECS Fargate**（模块自洽，不要求用户已有集群，旧模块同为 ECS 形态时延续），EKS 用户使用 Helm chart。
- [ ] **Step 1: 写失败测试**（本机无 Terraform，用 Rust 对 `.tf` 文本做静态检查，不解析 HCL）：`deploy::terraform_modules::aws_has_no_migration_task_and_has_db_init_task`、`deploy::terraform_modules::aws_deploys_a_single_server_image_variable`、`deploy::terraform_modules::aws_secrets_are_references_not_literals`（`.tf` 中无 `password = "`、`secret = "` 字面量，`sensitive = true` 的变量）、`deploy::terraform_modules::aws_rejects_stop_timeout_above_ecs_limit`（变量 `validation` 块存在）、`deploy::terraform_modules::aws_grants_pg_monitor_documentation_exists`（README 含 `pg_monitor`）、`deploy::terraform_modules::terraform_validate_passes`（`require_tools(["terraform"])`，skip 登记 P11-G5，`terraform init -backend=false` 加 `validate`）。
- [ ] **Step 2 至 5**：红灯、实现、过滤测试、Commit `feat(terraform): add the aws deployment module`。

---

### Task 40: 部署用 Terraform 模块（GCP）

**状态（2026-11-12）：部分完成，Step 0 已核对并改为 GKE，模块已写，未经 `terraform validate`，外部负载均衡与 db-init 依赖 Task 36，见 E-T40-1。**

**Files:** Create: `deploy/terraform/gcp/{main.tf, variables.tf, outputs.tf, versions.tf, README.md}`；Test: `tests/test_suite/suite/deploy/terraform_modules.rs`（追加）

**Interfaces:**
- Produces: GCP 对应物：Cloud SQL（带高可用与同步复制说明，`pg_monitor`）、Memorystore、负载均衡、IAM 与 Workload Identity、Secret Manager 引用、Cloud Run 或 GKE 之一，**由 Step 0 的核对结果决定**（OD-14）。`db-init` 一次性任务，无迁移。
- **Step 0 核对（先于一切代码）**：读 Cloud Run 官方文档，确认 `SIGTERM` 之后的终止宽限是否固定（据评审约 10 秒且不可配置，**未实证**）、是否可配置、上限多少，把文档 URL 与核对日期写入 README 与变量注释。结论为"无法覆盖约 100 秒的最坏关停（`2 x shutdown_grace + 5 + close_timeout + 5`，开启 drain 时再加 `drain_timeout`）"时，不写 Cloud Run 模块，改为 GKE（模块调用 Helm chart，不另写 K8s 清单）或在 README 与变量校验中明确降级（缩小 `shutdown_grace` 并拒绝超限组合）。不得在未核对时把默认值写成足够。
- [ ] **Step 1: 写失败测试**：与 Task 39 同构的 `gcp_*` 用例，另加 `deploy::terraform_modules::gcp_termination_limit_is_cited_and_variable_validation_rejects_uncoverable_combinations`（README 含官方文档 URL 与核对日期，校验块拒绝最坏关停超过平台上限的组合）。
- [ ] **Step 2 至 5**：红灯、实现、过滤测试、Commit `feat(terraform): add the gcp deployment module`。

---

### Task 41: Homebrew formula（含 `lite` 别名）

**Files:** Create: `deploy/homebrew/litellm.rb`；Test: `tests/test_suite/suite/deploy/homebrew.rs`

**Interfaces:**
- Produces: formula 下载 GitHub Release 中预编译的 `litellm` CLI 二进制（macOS arm64 与 x86_64、Linux x86_64 与 aarch64），按 SHA-256 校验（`sha256` 字段与 Release 的 `litellm-<version>-checksums.txt` 一致），`bin.install "litellm"` 与 `bin.install_symlink "litellm" => "lite"`（§16.1 第 6 项），`test do` 块只运行 `litellm --version` 与 `litellm completion bash`，**不在安装时下载或执行任何其他脚本，不从 PyPI 解析依赖**。formula 的版本与 URL 由 Task 42 的发布工作流生成（`xtask` 或脚本填充模板），仓库内的 `litellm.rb` 是带占位 `sha256` 的模板，不能被误当成可安装的最终文件。tap 仓库的创建与推送需要用户（OD-9），默认不做。
- [x] **Step 1: 写失败测试**：`deploy::homebrew::formula_sha256_matches_release_checksums_file`（给定 `release.yml` 产生的 checksums 文件样例，由测试按 `sha256sum` 规范构造，断言模板填充器写入的每个平台 `sha256` 与之相等，S14）、`deploy::homebrew::formula_installs_litellm_and_lite_symlink_only`、`deploy::homebrew::formula_has_no_python_or_pypi_references`（零 Python）、`deploy::homebrew::template_placeholders_are_rejected_by_the_release_check`（占位 `sha256` 出现在发布产物中失败）。
- [x] **Step 2 至 5**：红灯、实现（含填充器，放 `xtask/src/release_check.rs` 的子命令 `release-check formula`）、过滤测试、Commit `feat(homebrew): add the formula template with the lite alias`。

---

### Task 42a: 发布工作流与可复现构建

**状态（2026-11-12）：用户裁定"CI later, not now"，本任务推迟，不开工。不创建 `.github/workflows` 与任何 CI 配置，门禁只以 `xtask` 命令存在。见 E-OD1-1。**

**Files:** Create: `.github/workflows/release.yml`；Test: `tests/test_suite/suite/deploy/release.rs`

**Interfaces:**
- Consumes: Task 1 Step 8 已取得用户对 CI 托管位置的确认（未确认则本任务阻塞，OD-1）。
- Produces: `release.yml`（`workflow_dispatch` 与 `v*` 标签触发，`permissions` 最小，**`inputs.publish` 默认 false**，OD-9）：
  - **目标矩阵**：`litellm` CLI：`x86_64-unknown-linux-musl`、`aarch64-unknown-linux-musl`（静态，OD-5）、`aarch64-apple-darwin`、`x86_64-apple-darwin`、`x86_64-pc-windows-msvc`（只编译，OD-13）；`litellm-server`：`x86_64-unknown-linux-gnu` 与 `aarch64-unknown-linux-gnu`（动态链接 glibc，与 distroless cc 一致，设计 §8.27.4）。macOS 目标在 macOS 运行器上原生构建。所有目标用 `--profile release-fast` 构建（OD-17）。
  - **可复现构建**：`--locked`、固定 `rust-toolchain.toml`、`SOURCE_DATE_EPOCH` 取标签提交时间、`RUSTFLAGS` 含 `--remap-path-prefix`、构建容器按摘要钉死，并设 `CARGO_INCREMENTAL=0`（`release-fast` 继承 `release` 后把 `incremental` 改成了 `true`，增量产物不可复现，现状见根 `Cargo.toml`）。`deploy::release::two_builds_of_the_cli_are_byte_identical` 只在 Linux 运行器的 CI 上断言，本机 macOS 的可复现性登记为"未验证"（P11-G1）。
  - 产物：CLI 二进制与 `litellm-<version>-checksums.txt`（SHA-256）、server 镜像（Task 33 工作流复用）、chart 的 OCI 推送（`helm package` 与 `helm push`，受 `publish` 守卫）、`.vsix`（Task 27 脚本）、Terraform provider（`goreleaser` 配置，GPG 签名受守卫，OD-9）、Homebrew formula 填充（Task 41）、`cargo package --list -p litellm-client`（Task 12，不发布）。
  - 校验和与签名：CLI 与 chart 经 `cosign sign-blob`、镜像经 `cosign sign`（keyless，OD-8）；SBOM 随 Release 上传。`cargo-cyclonedx` 的安装需用户确认（P11-G10）。
- [ ] **Step 0: 前置检查点**：确认用户已同意 CI 托管位置（OD-1）与 OD-8、OD-9 的默认值，未确认不开工。
- [ ] **Step 1: 写失败测试**：`deploy::release::workflow_covers_the_documented_target_matrix`、`deploy::release::server_is_dynamic_glibc_and_cli_linux_is_static_musl`、`deploy::release::all_builds_use_release_fast_locked_and_non_incremental`、`deploy::release::publish_steps_are_guarded_by_the_publish_input_defaulting_to_false`、`deploy::release::checksums_file_is_produced_and_signed`、`deploy::ci::workflows_obey_supply_chain_rules`（S11，覆盖 `release.yml`）。
- [ ] **Step 2 至 5**：标准步骤，过滤词 `deploy::release deploy::ci`，Commit `ci(release): build, checksum and sign the release artifacts without publishing by default`。实际发布流程运行登记 P11-G1、P11-G9（需要用户账号）。

---

### Task 42b: 版本一致性、变更日志与交付 ADR

**Files:** Create: `cliff.toml`、`docs/adrs/adr_044_delivery_and_release.md`；Modify: `xtask/src/release_check.rs`、`.github/workflows/release.yml`（加 git-cliff 步骤）；Test: `tests/test_suite/suite/xtask/release_check.rs`（追加）、`tests/test_suite/suite/deploy/release.rs`（追加）

**Interfaces:**
- Produces: `git-cliff` 按 conventional commits 生成 Release 说明（OD-10，需用户确认引入），`xtask release-check` 在发布前断言 workspace 版本、chart 的 `appVersion`、VS Code 扩展版本、provider 版本、client 主版本与 API 路径主版本一致（OD-12）。ADR 编号由控制方预分配：P8 已钉 `adr_040` 至 `adr_042`，P11 从 `adr_043` 起（Task 5 用 043，本任务用 044，开放决策 OD-16 的发布方案若被设计方裁定则用 045）。
- [ ] **Step 1: 写失败测试**：`xtask::release_check::versions_across_artifacts_agree`（构造一份不一致的版本组合，断言失败）、`deploy::release::cliff_config_exists_and_workflow_pins_git_cliff_by_version_and_checksum`、`deploy::release::adr_records_every_open_decision_outcome`（ADR 含 OD-1 至 OD-17 的最终状态小节）。
- [ ] **Step 2 至 5**：标准步骤，Commit `chore(release): check version agreement and generate release notes`，第二个提交 `docs(adr): record the delivery and release decisions`。

**[实现期回写 2026-12-06，lane test-debt]** `deploy::release::adr_records_every_open_decision_outcome` 已写（`tests/test_suite/suite/deploy/release.rs`，新文件）：`adr_044` 的 Decision 与"未裁定"两节必须逐个出现 OD-1 至 OD-17（整号匹配，`OD-1` 不算在 `OD-10` 里）。原 ADR 缺 OD-16 的结果（只在 Context 提到 `adr_045`），已在 Decision 补一条（方案 C，整体推迟）。**provider 版本仍为 `None`（`xtask/src/release_check.rs` 的 `collect_versions`）**：本任务只写"provider 版本"须一致，没有指定来源；树内没有 provider 版本的权威来源，`clients/terraform-provider-litellm/main.go` 是 `var version = "dev"`，真实版本由 goreleaser 在发布时从 tag 注入（`.goreleaser.yaml` 的 `-X main.version={{ .Version }}`）。按指令不猜数字。**[协调方按推荐裁定 2026-12-06：ruling 103]** 取 (b)：保持 `None`，不另设第二个版本来源；`xtask release-check versions` 增加可选 `--tag <发布 tag>`，`check_release_tag` 断言 tag 为 `v<workspace 版本>`（goreleaser 的 `.Version` 即去掉 `v` 的 tag，provider 版本由此等于 workspace 版本），用例 `xtask::release_check::versions::the_release_tag_must_be_v_followed_by_the_workspace_version`。`deploy::release::cliff_config_exists_and_workflow_pins_git_cliff_by_version_and_checksum` 仍未写：发布工作流随 CI 推迟（OD-1，E-OD1-1）。

---

### Task 43: P11 阶段收尾验证、欠账登记与设计回写

**Files:** Modify: `docs/superpowers/live-acceptance-register.md`、`docs/superpowers/specs/2026-10-31-rust-rewrite-design.md`（回写：§8.27.1 的 Linux 凭证存储默认文件（OD-5）、新增的 `healthcheck` 与 `drain`（OD-6）、`db init` 幂等与咨询锁（OD-15）、Terraform 验收方式（OD-7）、§8.27.4 的 Windows 目标只编译、附录 A.4 与 A.4.1 各行状态）、本计划"执行期回写"表

**Interfaces:** 无新增代码。

- [ ] **Step 1: 格式与静态检查**：`lockf -k … cargo fmt --all -- --check && lockf -k … cargo clippy --profile release-fast --workspace --all-targets -- -D warnings`，退出 0（报错一次读完、统一修复后只再跑一次）。
- [ ] **Step 2: 门禁命令**：`xtask zero-python`、`xtask deps`、`xtask sqlx-prepare --check`、`xtask openapi-client --check`、`xtask release-check` 均退出 0。
- [ ] **Step 3: 全量构建**：`cargo build --profile release-fast --all-features` 无 warning。
- [ ] **Step 4: 全量测试**：负载小于 30 时 `cargo test --profile release-fast --test test_suite`，全部 passed、0 failed，`dist/test_suite/skipped.tsv` 只含 live 组（列入提交正文）。
- [ ] **Step 5: 覆盖率**：`cargo llvm-cov --profile release-fast -p litellm-test-suite --test test_suite --summary-only`（`cargo-llvm-cov` 若本机没有，安装需用户确认，P11-G10）：`crates/client/src` 100%，`crates/cli/src` 不低于 90%（含 `exit.rs`、`store/`、`settings/` 100%），`xtask` 新增模块不低于 85%。
- [ ] **Step 6: 附录 A.4 与 A.4.1 状态核对**：对 A.4 每个"未开始"行逐行填"实现中"或"已验收"，**依赖 live 环境的行保持"实现中"**；对"不适用（附理由）"各行核对理由仍成立。A.4.1 以 `client::sdk_replacement::replacement_table_equals_the_design_table` 的结果为依据：设计表每一行要么有被验证的替代端点，要么在 `SDK_NOT_APPLICABLE` 中带原文理由。结果写入设计附录。
- [ ] **Step 7: 欠账登记**：在 live 验收欠账总表追加下列 P11 组。组号取 Task 1 Step 9 记录的登记表当前最大 G 号之后顺排（P11-Gk 对应 G(N+k-1)，不与其他阶段占用的编号重叠）。P11-G1 GitHub Actions 的真实运行（ci-linux、supply-chain、release、saml-xmlsec1-crosscheck 首次成功，含 aarch64 与可复现构建）；P11-G2 xmlsec1 交叉验证的首次通过；P11-G3 Docker 与 Kubernetes 上的镜像构建运行、kind 中 `helm install`、滚动升级、`db-init`、compose 起栈、真实漏洞扫描与 cosign 验签；P11-G4 testcontainers 变体的 Terraform 验收；P11-G5 Go 与 Terraform 的本机执行；P11-G6 VS Code 的 `@vscode/test-electron` 用例；P11-G7 helm、kubeconform、hadolint 的校验；P11-G8 Windows 运行验证；P11-G9 各发布目的地的真实发布；P11-G10 `cargo-cyclonedx`、`cargo-llvm-cov` 的安装确认；P11-G11 `docker compose config` 对 compose 文件的校验（需要 Docker）；P11-G12 VS Code 与 Go 的 `npm ci`、`tsc`、`go mod download` 需要联网，并入登记表的 G1 开关组（`LITELLM_TEST_NETWORK=1`）。
- [ ] **Step 7b: 台账回填与 parity 退出项**：回填 `docs/parity/ledger.toml` 本阶段对应的附录 A 行（状态与 test id，凡仍依赖 live 的行保持"实现中"并登记欠账），运行 `xtask parity --profile rc`，退出码 0。本步依赖 P12 Task 5 的工具层（`xtask parity`）已落地，工具层未就绪时本步写作"工具层落地后补做"，不阻塞阶段代码退出。阶段退出条件含本步（或其顺延记录）。
- [ ] **Step 8: 回写**：设计、本计划对照表与 OD 状态一致后提交 `docs(p11): write back p11 decisions and register live debts`。随后按并行协议由控制方合并。

---
## 环境与验收

| 项 | 本机现状 | 本机能做 | 需要用户确认或提供 | 登记 |
|---|---|---|---|---|
| Rust 构建、`cargo test`（含 `ServerProcess` 子进程、PG、Redis） | 有 | client、CLI、server 子命令、xtask 的全部用例 | 无 | 无 |
| Node 与 npm | 有 `node` | VS Code 扩展的 `node --test`、`.vsix` 打包 | 无（依赖锁定，`npm ci --ignore-scripts`） | P11-G6 仅 electron 用例 |
| Docker、buildx | 无 | Dockerfile 的 Rust 静态检查 | 安装 Docker | P11-G3 |
| Kubernetes（kind 等）、`helm`、`kubeconform` | 无 | chart 的 `values.yaml` 与模板文本静态检查（解析 YAML、文本断言、复算停机窗口） | 安装三者 | P11-G3、P11-G7 |
| `hadolint` | 无 | 无 | 安装 | P11-G7 |
| Go | 无 | 无（`require_tools` skip） | 安装 Go | P11-G5 |
| Terraform | 无 | `.tf` 的文本静态检查 | 安装 Terraform | P11-G5 |
| `cosign`、`syft`、`grype`/`trivy` | 无 | 工作流文件的静态检查 | 仅 CI 使用，无需本机安装，但需要 GitHub 仓库与 OIDC（OD-8） | P11-G3、P11-G9 |
| `cargo-audit`、`cargo-deny` | 有（0.21.2、0.18.4） | 运行并记录 CVSS 4.0 现象 | 升级到更新版本需确认 | Task 4 |
| GitHub Actions 运行 | 无 | 无 | 用户 push 到 GitHub 触发 | P11-G1、P11-G2 |
| npm、Go 模块的联网下载（`npm ci`、`tsc`、`go mod download`） | 本机可联网但默认不开 | 设 `LITELLM_TEST_NETWORK=1` 后可跑 VS Code 的 Node 用例 | 用户确认联网 | P11-G12 |
| `cargo-cyclonedx`、`cargo-llvm-cov` | 未确认 | 无 | 安装需用户确认 | P11-G10 |
| `docker compose config` 校验 | 无 Docker | compose 文件的 Rust 静态检查 | 安装 Docker | P11-G11 |
| 发布目的地账号与密钥 | 无 | 无 | 全部（OD-9） | P11-G9 |

没有 Docker 与 Kubernetes 时，E-LIVE-1 的规则适用：用例照常编写并通过编译，缺依赖时 skip 并记 `skipped.tsv`，对应验收行保持"实现中"，P12 严格发布模式前必须清偿。**没有任何安装动作由本计划自行执行。**

---

## 设计 ↔ 计划对照表

正向（设计条目到任务）。

| 设计条目 | 内容 | 任务 |
|---|---|---|
| §2.2 第 1 条 | 不发布 Python 包，不提供进程内 SDK crate，SDK 函数由网关与官方 SDK 替代 | 11（A.4.1 核对）、34（镜像零 Python）、各任务 Global Constraints |
| §2.2 第 2 条 | 唯一对外 crate 是 `litellm-client`，内部 crate `publish = false`，client 按 semver，主版本绑定 HTTP API | 8、12（发布推迟，OD-16）、42a |
| §2.4 | 镜像零 Python 扫描、`deploy/` 与 `clients/` 无 Python | 33、34、41 |
| §5.1 目录行 `crates/client`、`crates/cli`、`clients/`、`deploy/` | 目录与 crate 落位 | 8、13、26、28、32、35、38、39、40、41 |
| §5.2 client 与 cli 依赖规则、reqwest 例外 | `xtask deps` 与 clippy 例外 | 8、13 |
| §8.27.1 定位 | 只调用管理 API、`/auth/v1`、数据面，不连 PG 与 Redis | 8、9、11、13（依赖图用例） |
| §8.27.1 Crate 与依赖规则、OpenAPI 生成与 CI 一致 | `xtask openapi-client` | 10 |
| §8.27.1 存储 | keyring 与 0600 回退、profile 配置 | 14（OD-5） |
| 命令行 `login`、`logout`、`whoami`、`auth print-token` | PKCE、device、refresh、吊销 | 15 |
| `config get/set/unset`、`--profile`、`--base-url` | 本地配置 | 13、14 |
| `keys …`（含 `import` 带 `Idempotency-Key`） | key 管理 | 16 |
| `models …`、`model-groups list` | 模型与 import | 17 |
| `teams`、`users`、`orgs`、`credentials` | 租户与凭证 | 18 |
| `http <METHOD> <path>` | 通用调用 | 18 |
| `chat` | REPL、流式 | 19 |
| `claude\|codex\|opencode\|pi` | 启动器 | 22 |
| `configure`、`reconfigure`、`unconfigure` | 配置写入与撤销 | 20 |
| `up`、`down` | 临时路由与恢复 | 21 |
| `statusline [--claude\|--codex-hook]` | 状态栏 | 23 |
| `debug claude`、`debug install-claude-command` | 会话调试 | 24 |
| `admin kek status\|rotate` | KEK | 25 |
| `autoroute configure`；`autoroute start/stop` 不对等 | router profile | 25 |
| `completion <shell>` | 补全 | 13 |
| CLI 授权服务器（服务端） | 服务端在 P7，客户端消费 | 15（e2e 验证 P7 契约）、Task 1（核对） |
| §8.27.2 VS Code 扩展、`x_litellm` 模型列表、验收由 `test_suite` 拉起 | `clients/vscode/` | 26、27 |
| §8.27.3 Terraform provider（资源映射、`If-Match`、`Idempotency-Key`、sensitive 明文、动作型资源改属性、ServiceAccount 认证、`test_suite` 验收） | `clients/terraform-provider-litellm/` | 28、29a、29b、30a、30b、31（OD-7） |
| §8.27.3 部署用 Terraform 模块（aws、gcp，单镜像，role 可拆，托管 PG 与 Redis，db-init 取代迁移） | `deploy/terraform/` | 39、40 |
| §8.27.4 镜像（distroless、非 root、只读、多架构、`xtask zero-python` 扫描） | 镜像与扫描 | 32、33、34 |
| §8.27.4 Schema 初始化（`db init`、空库、非空拒绝、`db-init` Job 仅首装、升级不跑 DDL）（**[收尾核对 2026-12-05]** 按 OD-15：已是本 schema 的非空库幂等成功，其他非空库拒绝，并持 `SCHEMA_INIT_LOCK_KEY` 咨询锁，`crates/infra-postgres/src/schema.rs` 的 `apply_schema`；设计 §8.27.4 已回写） | server 子命令与 chart | 2、36、38 |
| §8.27.4 Helm chart（Deployment 可拆 role、Service、Ingress 或 Gateway API、HPA、KEDA、PDB、ServiceAccount、ConfigMap、Secret 引用、ServiceMonitor、PrometheusRule、NetworkPolicy、`terminationGracePeriodSeconds` 大于 `shutdown_grace`、删除 liteadmin 与 migrations-job、`helm template` 加 `kubeconform`） | `deploy/helm/litellm/` | 35、36、37 |
| §8.27.4 Homebrew（预编译二进制、SHA-256、`lite` 别名） | formula | 41 |
| §8.27.4 发布（CLI 静态二进制 Linux musl、macOS、Windows，镜像，chart OCI，`.vsix`，provider 签名，client 稳定性） | 发布工作流 | 42（OD-8、9、13） |
| §8.27.4 compose（`deploy/compose/`：server、PG 15 或以上、Redis、可选 OTel） | 快速开始 | 38 |
| §8.12 启动顺序、`check-config`、引导配置 | 引用不重复 | 35（`config_example_subset_passes_check_config`）、38 |
| §8.14、§8.14.1 | K8s endpoint 只用 DNS，不需 RBAC；出站底线 | 36（NetworkPolicy 与 ServiceAccount） |
| §8.16、`adr_013`、P3 E-T26-3 | 关停最坏耗时、退出码、`pg_monitor` | 35、36、39、40（停机窗口），39、40（`pg_monitor` 文档） |
| §8.10.12（CLI 登录复用） | 同一授权服务器 | 15 |
| §16.1 #6（`lite` 别名）、#8（semver） | | 41、12 |
| 附录 A.4 各行（见下表） | | 见下表 |
| 附录 A.4.1 | SDK 函数替代核对 | 11 |
| 路线图 P11 登记项 | crypto provider 评估 | 5 |
| | workspace 级 Linux 原生构建（P6 Task 21 欠账） | 6 |
| | 依赖审计 CVSS 4.0（P6 Task 33 登记） | 4 |
| | xmlsec1 交叉验证作业落地 | 7 |
| | `terminationGracePeriodSeconds` 约 2 x grace + 5s | 35、36、39、40 |
| | Helm 与 compose 的探针与 drain 用法 | 3、35、38 |
| | distroless 镜像、镜像 CVE 扫描与零 Python（P6 对照表"镜像扫描 P11"） | 32、33、34 |
| | 路线图对照表第 11 条（CI 工作流托管位置待确认） | OD-1、6、7 |

附录 A.4 逐行。

| A.4 行 | 处置 | 任务 |
|---|---|---|
| Python SDK | 不适用（附理由），核对替代端点 | 11 |
| `lite` CLI | `litellm` CLI | 13 至 25 |
| CLI PKCE 登录与 `/.well-known/litellm-cli-auth`，另增 device code | 客户端 | 15（服务端 P7） |
| Claude Code 与 Codex 配置、`up`/`down`、statusline、Codex Stop hook | | 20、21、23 |
| `lite debug claude` | | 24 |
| `lite autoroute start/stop` | 不适用（附理由），`autoroute configure` | 25 |
| `lite encryption migrate` | `litellm admin kek` | 25 |
| `litellm` / `litellm-proxy` 入口 | `litellm-server`（已有，P1），镜像入口 | 32 |
| 管理 UI | `console/`（P10） | 不属 P11 |
| VS Code 扩展 | | 26、27 |
| Terraform provider | | 28 至 31（含 29a、29b、30a、30b） |
| Terraform 部署模块 | | 39、40 |
| Helm chart | | 35 至 37 |
| Docker 镜像（含 Python） | distroless | 32 至 34 |
| docker compose 快速开始 | | 38 |
| Homebrew formula | | 41 |
| `litellm-core` 打包、`litellm-proxy-extras`、Helm `migrations-job`、liteadmin、CloudFormation、Moyai、产品遥测、Lens | 不适用（附理由）核对理由仍成立 | 43（Step 6） |
| 版本更新检查、博客 feed | `settings/release-check`（P10） | 不属 P11 |

反向（任务到设计条目）。

| 任务 | 来源条目 |
|---|---|
| 1 | 路线图 P11 入口（P10 退出）、P7 与 C 轨交接 |
| 2 | §8.27.4 Schema 初始化 |
| 3 | §8.27.4 镜像与 Helm（探针与 drain 的可执行性，OD-6），`adr_013` |
| 4 | P6 Task 33 登记项（CVSS 4.0），AGENTS.md 供应链规则 |
| 5 | P6 E-T21-2 第 2 条登记（crypto provider 收敛） |
| 6 | P6 E-T21-2 CI 欠账（workspace 级 Linux 构建），§11 CI 门禁 |
| 7 | P6 E-T21-2 第 3 条（xmlsec1 作业），`adr_034` 第四节 |
| 8 | §2.2、§5.2、§8.27.1 Crate 与依赖规则 |
| 9 | §8.27.1（`If-Match`、`Idempotency-Key` 经 §8.11 约定），§8.27.3 |
| 10 | §8.27.1（`xtask openapi-client`，CI 校验一致） |
| 11 | §8.27.1 定位（数据面），§8.27.2 `x_litellm`，A.4.1 |
| 12 | §2.2、§16.1 #8 |
| 13 | §8.27.1 命令树总览与 `completion` 行、A.4 `lite` CLI 行 |
| 14 | §8.27.1 存储 |
| 15 | §8.27.1 登录行、CLI 授权服务器段、§11 CLI 登录行 |
| 16 至 18 | §8.27.1 对应命令行 |
| 19 | §8.27.1 `chat` 行 |
| 20、21 | §8.27.1 `configure` 与 `up`/`down` 行，A.4 对应行 |
| 22 | §8.27.1 启动器行 |
| 23 | §8.27.1 `statusline` 行 |
| 24 | §8.27.1 `debug` 行 |
| 25 | §8.27.1 `admin kek`、`autoroute` 行，命令树对照 |
| 26、27 | §8.27.2、A.4 VS Code 行 |
| 28、29a、29b、30a、30b、31 | §8.27.3、A.4 Terraform provider 行 |
| 32 至 34 | §8.27.4 镜像、§2.4、P6 对照表"镜像扫描" |
| 35 至 37 | §8.27.4 Helm、`adr_013`、P3 E-T26-3 |
| 38 | §8.27.4 与 §5.1 `deploy/compose` |
| 39、40 | §8.27.3 部署用 Terraform 模块 |
| 41 | §8.27.4 Homebrew、§16.1 #6 |
| 42a | §8.27.4 发布（目标矩阵、可复现、签名） |
| 42b | §8.27.4 发布（版本与变更日志）、§16.1 #8 |
| 43 | 路线图 P11 退出、live 验收欠账登记规则 5、设计回写纪律 |

### 核对范围与结论

核对范围：设计 §2.2（两条）、§2.4（镜像行）、§5.1 与 §5.2 中与 client、cli、`clients/`、`deploy/` 相关的行、§8.27.1（定位、依赖规则、存储、命令表 17 行、`autoroute` 不对等、CLI 授权服务器）、§8.27.2、§8.27.3（provider 与部署模块）、§8.27.4（镜像、Schema 初始化、Helm、Homebrew、发布）、§16.1 第 6 与第 8 项、附录 A.4 全部 25 行、A.4.1；路线图 P11 节及 P3、P6 计划登记给 P11 的转来项；`adr_013`、`adr_034`。 **[收尾核对 2026-12-05]** 第一处不匹配的描述以 OD-5 为准：任务 14 的 Linux 默认是 0600 文件存储，不用内核 keyutils（`linux-native`）也不用 Secret Service；设计 §8.27.1 存储行已回写（2026-12-05，`adr_044`）。

结论：正向与反向各有一处需要说明，处理后无遗漏、无超范围。**[不匹配] 设计 §8.27.1 存储用 Secret Service ↔ 任务 14 只用 keyutils**：musl 静态发布与 D-Bus 冲突，按 OD-5 收窄，需写回设计，任务 43 承担。**[不匹配] 设计 §8.27.4 未列 `healthcheck` 与 `drain` 子命令 ↔ 任务 3**：distroless 无 shell 与 curl，compose 的 exec 健康检查与 preStop 带 secret 都做不到，按 OD-6 新增，被否决时任务 3 删除，任务 32、35、38 的相关项按各自分支处理。**[不匹配] 设计 §8.27.3 要求 testcontainers ↔ 任务 31 默认 `ServerProcess`**：按 OD-7 处理，testcontainers 变体保留为 live 用例。**[不匹配] 设计 §2.2 要求内部 crate 全部 `publish = false` ↔ 任务 12 的 client 依赖 `litellm-protocol` 与 `litellm-util`**：发布依赖链冲突，计划不自行裁定，默认只做 dry-run 并把冲突作为需用户确认项（OD-9 子项）。其余条目一一对应。A.4 中管理 UI（`console/`）与"版本更新检查、博客 feed"两行归 P10，不在本计划范围，已在表中注明。路线图对照表第 11 条（CI 托管位置）由 OD-1 处理。2026-11-12 用户裁定 CI 后做（E-OD1-1），对照表中归属 Task 4、6、7、33、42a 的行（S11、依赖审计、CI 主工作流、xmlsec1 作业、镜像流水线、发布工作流）在本阶段推迟，不算遗漏，也不算超范围。

## 执行期回写

（实现期由控制方在此追加，格式沿用 P3 至 P8：编号、裁定、理由、影响任务。Task 1 的入口核对记录写在这里。）

| 编号 | 裁定 | 来源 | 影响任务 |
|---|---|---|---|
| E-T5-1 | crypto provider：CLI 与 client 强制只用 `ring`（依赖图用例留给 Task 13）。server 本阶段保留 `ring` 与 `aws-lc` 并存。`aws-lc-sys` 的来源只有 `infra-cloud-auth` 下的两条：`aws-config` 默认 HTTPS 客户端（`aws-smithy-http-client` 的 `rustls-aws-lc`）与 `azure_core -> typespec_client_core -> reqwest 0.13.5` 的 `rustls`（固定 `__rustls-aws-lc-rs`）。`quinn-proto` 不是来源。收敛 server 需改 `infra-cloud-auth` 的 HTTP 客户端注入并编译验证，Task 5 的"收敛则改特性并 `cargo check`"分支未执行 | `docs/adrs/adr_043_single_crypto_provider.md`，`cargo tree --offline --locked` 实测（2026-11-12） | 5、13、42a |
| E-T26-1 | VS Code 扩展的测试用 Node 26 的原生类型剥离直接运行 `.ts`（`node --test test/*.test.ts`，无需 `tsc`、无需 `npm ci`），所以 `client::vscode::node_unit_tests_pass` 的联网门控只作用于 `typecheck` 与 `build`，不作用于 `node --test`。`parseModelList` 返回 `{models, dropped}` 以同时满足"返回条目"与"丢弃并计数"。`x_litellm.capabilities` 的键名设计未定义，暂按 §8.8 目录字段名 `supports_vision`、`supports_function_calling` 读取，待 P3、P10 的 `/v1/models` 生产者落地后核对。API key 只经 `litellm.setApiKey` 命令写入 `SecretStorage`，设置项只有 `litellm.baseUrl`。reasoning effort 的选择入口沿用旧扩展的 `configurationSchema` 与 `modelConfiguration`（旧扩展以 `vscode.proposed.d.ts` 声明，稳定版类型未含），是否依赖该提案 API 待用户确认。`package-lock.json` 的四个条目取自 `main:vscode-extension/package-lock.json`（真实 `integrity`），未经 `npm ci` 验证 | `clients/vscode/`，`main:vscode-extension/src/{models,provider}.ts` | 26、27 |
| E-T26-2 | 安全评审后修订 Task 26：`litellm.baseUrl` 声明 `scope: application` 与 `untrustedWorkspaces.restrictedConfigurations`，读取只取 `globalValue ?? defaultValue`，工作区值不被使用。存储的 key 与其输入时的 origin 绑定（`SecretStorage` 内为 `{origin, key}` JSON），origin 变化后不放行并要求重新设置。明文 http 只允许 `127.0.0.0/8`、`::1` 与字面名 `localhost`，不做 DNS 解析判定（TOCTOU，DNS 重绑定），因此扩展不再有 `HostResolver`，这收紧了 OD-11 的"解析结果全部回环"口径。Task 8 的 client 与 CLI 是否同样改为只认字面量，待用户确认（OD-11 原文用可注入解析器） | 控制方转来的安全评审 | 8、13、26 |
| E-T35-1 | Task 35 的 chart 基础。Step 0 核对：示例配置无新增必需键，`[license] import_secret_ref` 可选，故 `secrets.license` 注入环境变量 `LITELLM_LICENSE`（名称由 chart 定义，计划与示例配置均未给出，待确认）。`config.bootstrap` 是 SSOT 的 TOML 原文，`server.listenPort`、`shutdownGrace`、`drainTimeout`、`postgres.closeTimeout` 与它重复，故模板用正则断言两者一致，不一致 `fail`；bootstrap 引用了某 `LITELLM_*` 而对应 secret 未设时 `fail`，`drain.enabled` 要求 bootstrap 含 `drain_token` 引用。`image.digest` 的 schema 为严格 `sha256:` 格式，默认空值使无覆盖的渲染失败（fail closed），`ci/test-values.yaml` 补全。`role` 枚举暂为 `all`。默认值 `replicaCount: 2`、资源 requests 500m 与 512Mi、limits 2 与 1Gi、secret 键名（`pg-url` 等）是未经基准的选择，计划未给，P12 基准前待确认。preStop 的 `drain` 子命令与 `/litellm-server` 路径依赖 Task 3 与 Task 32，目前不存在 | `deploy/helm/litellm/`，`config/litellm.example.toml`，`crates/server/src/config.rs` | 35、36、37 |
| E-OD1-1 | CI 托管位置：用户裁定"CI later, not now"（2026-11-12）。Task 4、6、7、33、42a 推迟，不创建 `.github/workflows` 与任何 CI 配置，门禁只以 `xtask` 命令存在。S11 的扫描器与 `deploy::ci` 用例随这些任务推迟，不在本阶段验收。Task 43 把它们登记为推迟项而不是欠账，OD-1 的"先问用户"检查点视为已关闭 | 用户裁定，2026-11-12 | 4、6、7、33、42a、43 |
| E-T8-1 | 字面量回环规则适用于 client 与 CLI：`127.0.0.0/8`、`::1`、字面名 `localhost` 放行明文 http，其余一律 https，不做 DNS 解析判定，没有 `HostResolver`。OD-11 与 Task 8 的文字已改，Rust 代码在 Task 8 落地。这收紧了 E-T26-2 提出的问题，也让 S4 的行为测试不依赖解析器注入 | 用户裁定，2026-11-12 | 8、13 |
| E-T26-3 | `x_litellm.capabilities` 的键名已按代码核对：生产者 `crates/app/src/inference/models.rs` 的 `XLitellm.capabilities` 是 `Vec<String>`，值来自 `crates/domain/src/cost/catalog.rs` 的 `supports`（目录里为 `true` 的 `supports_*` 字段去掉前缀），所以线上形态是 `["vision","function_calling",...]`，不是 E-T26-1 假设的 `supports_vision` 键。`crates/protocol/src/models.rs` 的 `LitellmModelInfo.capabilities` 却声明为 `BTreeMap<String, bool>`，两者不一致（见 protocol 与 app 的待裁定项，不在本任务改）。扩展同时接受名称数组与布尔映射，去掉 `supports_` 前缀，取 `vision` 与 `function_calling`。`npm ci --ignore-scripts` 在 `clients/vscode` 成功（4 个包，lockfile 的 integrity 全部通过，无需改 lockfile），`tsc --noEmit` 首次失败：`verbatimModuleSyntax` 与 CommonJS 输出冲突，`findLast` 与 `Promise.withResolvers` 缺 `lib`。修正为去掉 `verbatimModuleSyntax`、`lib` 取 `ES2024`，`tsc --noEmit` 通过，`tsc --noEmit false` 产出 CommonJS，`node --test` 13 个通过 | `clients/vscode/`，上述 crates 只读核对，2026-11-12 | 26、27、43 |
| E-T35-2 | Helm 默认值 `replicaCount: 2`、requests `500m` 与 `512Mi`、limits `2` 与 `1Gi`、secret 键名与 `LITELLM_LICENSE` 环境变量名暂定接受，待 P12 基准后复核，在此之前标记为 provisional | 用户裁定，2026-11-12 | 35、36 |
| E-T38-1 | Task 38 的 compose。引导 TOML 以 compose `configs` 的 `content` 内联，不增文件（需要 Compose 2.23.1 或更新）。网关端口绑定 `127.0.0.1:4000`（比计划的"只发布 4000"更严）。`.env.example` 的值全部留空并写生成命令，compose 以 `${VAR:?}` 在空值时拒绝启动，比占位文本更强。新增 `stop_grace_period: 150s`（最坏关停 100 秒，开启 drain 为 130 秒，compose 默认 10 秒会在优雅停机中途 SIGKILL）。otel-collector 只带 OTLP 接收与 debug 导出，因 `config.rs` 尚无 `[telemetry.otlp]`，服务端暂不外送。postgres 与 redis 默认主版本标签，摘要钉死未做（离线无法解析）。栈的启动依赖 Task 2、3、32，目前均不存在 | `deploy/compose/` | 38、2、3、32 |
| E-T38-2 | [用户裁定 2026-12-05：compose 用 secret://file/ 挂载密钥文件]（ruling 54）取代 E-T38-1 的 `.env` 做法：`.env.example` 已删除；网关的 `server.drain_token`、`postgres.url`/`listen_url`、`[[kek]]` 来源、`auth.master_key` 引用 `secret://file/run/secrets/<name>`，postgres 用 `POSTGRES_PASSWORD_FILE`，Redis URL 无口令改为内联；secret 文件固定放在 compose 文件旁的 `./secrets/`（git 忽略，不经环境变量插值），README 给生成命令。compose 不做任何 `${...}` 插值、不用 env 文件：镜像直接写死精确标签（网关 `litellm-server:0.1.0` 即工作区版本，`postgres:16.6`、`redis:7.4.1`、`otel/opentelemetry-collector:0.114.0`），换镜像用 override 文件（`docker compose -f compose.yaml -f override.yaml`）；`images_are_not_latest` 改为 `images_are_named_directly_and_pinned_to_exact_tags`，新增 `live_compose_command_reads_only_the_compose_and_override_files`。`deploy::compose::env_example_has_no_usable_default_secrets` 由 `gateway_secrets_are_file_references_to_mounted_docker_secrets`、`no_secret_reaches_a_container_through_the_environment`、`secret_files_are_generated_by_the_operator_and_never_checked_in` 取代，live 用例在 dist 目录复制整套 compose、写 secret 文件与指定本地镜像的 override 文件（不传 `--env-file`），并断言 `docker compose config` 不显示任何值。后端见设计 §8.13 | `deploy/compose/`，`tests/test_suite/suite/deploy/compose.rs` | 38 |
| E-T39-1 | Task 39 的 AWS 模块。Fargate `stopTimeout` 取值 2 至 120 秒、默认 30、需 Linux 平台 1.3.0 以上（Amazon ECS API 参考 ContainerDefinition，2026-11-12 核对），默认最坏关停 100 秒可容纳，开启 drain 的默认值 130 秒超限，由变量校验拒绝，故 OD-14 保持 ECS Fargate，超过 120 秒的需求走 EKS 加 Helm。数据库用 RDS PostgreSQL Multi-AZ DB 集群（AWS 文档称半同步，至少一个 reader 确认）而不是设计原文的 Aurora，该集群能否通过网关的 `synchronous_standby_names` 与 `pg_stat_replication` 探针未实证，需 live 验证，不通过则 `sync_replication_unavailable` 且保持未就绪（fail closed）。`pg_monitor` 无法由 Terraform 授予，README 给出 SQL。Fargate 无配置文件机制且镜像无 shell，用摘要钉死的 config-writer 边车把引导 TOML 写入共享卷。Terraform 与 AWS provider 的 schema 未验证（无 terraform），Rust 静态用例与 `terraform_validate_passes` 待办（P11-G5） | `deploy/terraform/aws/`，AWS 文档 | 39、43 |
| E-T40-1 | Task 40 的 Step 0 核对结论（2026-11-12）：Cloud Run 容器契约写明 SIGTERM 后有"10 second period"，未说明可配置，service YAML 参考无任何终止宽限字段，无法覆盖默认最坏关停 100 秒，故不写 Cloud Run 模块，OD-14 的 GCP 目标定为 GKE Autopilot，模块用 `helm_release` 调用 Helm chart，不写 K8s 清单。`termination_grace_period_seconds` 由变量校验对照最坏关停公式，GKE 自身的上限未核对。Cloud SQL HA 的文档称写入同步复制到两个可用区磁盘后才提交，备库是否出现在 `pg_stat_replication` 文档未说明，网关探针能否通过未实证（与 E-T39-1 同一风险，fail closed）。外部 HTTPS 负载均衡未做（chart 在 Task 36 前无 Ingress，裸 `LoadBalancer` 会明文暴露，`service_type` 只允许 `ClusterIP` 与 `NodePort`），db-init 一次性任务依赖 Task 36 的 chart Job，之前由操作者手动执行，网关数据库角色与 `pg_monitor` 授权需手动。Terraform 与 provider schema 未验证，Rust 用例与 live 验证待办（P11-G5） | `deploy/terraform/gcp/`，Google Cloud 文档 | 40、36、43 |
| E-T1-1 | 入口核对 Step 1、6（P10 名称，2026-12-02，只读核对 `feature/server-cli` 基线 d2ebf72d87）。管理 API 根 `/admin/v1`。OpenAPI 导出已存在，不另写导出器：`litellm-server openapi [admin\|data-plane]` 打印文档，`xtask openapi [--check] [--server PATH]` 写 `console/openapi/admin.json` 与 `console/openapi/data_plane.json`，Task 10 的快照取自前者。错误信封 `{"error": {"code", "message", "details"}}`，Rust 类型 `AdminError`（`crates/api-http/src/admin/error.rs`，字段 `status`、`code`、`message`、`details`、`retry_after`），OpenAPI 名 `ErrorEnvelope`。头：`If-Match`（版本号加引号，弱校验与 `*` 拒绝，缺失时 `invalid_request`）、`Idempotency-Key`（1 至 255 个可见 ASCII，重复发送拒绝）、响应 `ETag`。分页：查询参数 `cursor`、`limit`（正整数，有上限），响应 `{"items": [...], "next_cursor": string\|null}`，游标不透明。已有路由：`keys`（list、read、create、patch、rotate、claim、revoke、block、unblock、bulk-update、logging-policy）、`budget-balances`、`budget-adjustments`、`model-groups`（含 aliases、fallbacks、routing-policy、cache-policy、visibility）、`deployments`、`credentials`（`credentials.rs`，含 `{id}/usage`）、`teams`、`users`、`organizations`、`projects`、`service-accounts`、`tags`、`grants`、`access-groups`、`system/kek`（GET 与 POST）、`request-logs`、`request-logs/{request_id}`、`request-logs/{request_id}/body`、`request-logs/erasure`、`sessions/{session_id}/request-logs`、`me`、`me/playground-keys`、`mcp-servers`、`search-tools`、`sandbox-*`、`integrations`、`guardrails`、`policies`、`prompts`、`agents`、`alert-*`。**缺失**：`router-profiles`（路由里没有该名称，现有的是 `model-groups/{id}/routing-policy` 与 `routing-defaults`，Task 17 与 Terraform 表以现有名称为准）。数据面：`POST /v1/messages/count_tokens` 与 `/utils/{model_info, supported_openai_params, token_counter, ...}` 在 `data_plane_openapi.rs` 登记，`GET /v1/models` 的 `x_litellm` 由 P3 提供。`/admin/v1/me` 存在 | 本分支只读核对 `crates/api-http/src/admin/`、`xtask/src/main.rs` | 8、9、10、11、16、17 |
| E-T1-2 | Step 2、3 的阻塞结论。（a）**更正（2026-12-02，见 E-T1-5）**：此处原写"`/v1/sessions/{id}/summary` 在 `crates/` 中没有任何路由"是核对错误，路由存在，Task 23 的阻塞解除。（b）P7 授权服务器已落地：`GET /.well-known/litellm-cli-auth` 返回 `CliAuthContract{contract_version: 1, issuer, authorization_endpoint, token_endpoint, device_authorization_endpoint, revocation_endpoint, code_challenge_methods_supported}`（`crates/api-http/src/oauth.rs`），`/register`、`/authorize`、`/token`、`/revoke`、`/oauth/device_authorization` 同文件，未配置授权服务器时全部 503。（c）**P10 缺口（已由 E-T1-5 关闭）：`api_keys.origin = cli_login` 没有签发路径。** DDL 的 CHECK 允许 `'manual','cli_login','jwt_mapping','playground'`（`scripts/schema.sql` 第 143 行），但 `ports::keys::KeyOrigin` 只有 `Manual` 与 `Playground` 两个变体，`POST /admin/v1/keys` 固定写 `Manual`（`app/admin/keys.rs`），没有从 OAuth 令牌的客户端类型推出 `cli_login` 的代码，也没有 scope 上限、owner、TTL 与 `integration:<agent>:<host>` 复用规则。设计 §8.27.1 只写"用 access token 为用户创建专用 key（`origin = cli_login`）"。该契约须设计方裁定，**Task 19、20、22 标"阻塞于 P10 的 cli_login 签发契约"**，不得用 `manual` 或 `playground` 顶替 | `crates/ports/src/keys.rs:86`，`crates/app/src/admin/keys.rs:280`，`scripts/schema.sql:143`，设计 §8.27.1 | 15、19、20、22、23 |
| E-T1-3 | Step 4、5、8、9。C 轨已合入：`.github/workflows/saml-xmlsec1-crosscheck.yml`、`deny.toml`、`docs/adrs/adr_034_saml_pure_rust_xml_signature.md` 在本分支存在（Task 7 的输入具备，但仍受 E-OD1-1 推迟）。OD-1 至 OD-17 无新的用户推翻，状态以本表前面各行为准（OD-1 已由 E-OD1-1 关闭为"CI 后做"）。欠账组号：`live-acceptance-register.md` 中按 `G<数字>` 检索的最大值为 G19，但登记表另以章节号编排（Task 27 记录"section 92"），P11-G 起点须在 Task 43 对照最终表再定，本任务不预占 | 本分支核对 | 4、5、7、43 |
| E-T1-4 | Step 7，Terraform 资源与数据源清单（只含 P10 已有路由，旧 provider 名称仅作线索）。租户族（Task 29a）：`litellm_organization`（`/organizations`）、`litellm_team`（`/teams`）、`litellm_project`（`/projects`）、`litellm_user`（`/users`）、`litellm_membership`（`/organizations/{id}/members`、`/teams/{id}/members`）、`litellm_service_account`（`/service-accounts`）、`litellm_tag`（`/tags`）、`litellm_limit_policy_template`（`/limit-policy-templates`）。模型族（Task 29b）：`litellm_model_group`（`/model-groups` 含 aliases、fallbacks、routing-policy、cache-policy、visibility 子资源）、`litellm_deployment`（`/deployments`）、`litellm_routing_defaults`（`/routing-defaults`）、`litellm_price_override` 不进表（路由未确认，Task 29b Step 0 核对 `pricing`）。凭证与访问族（Task 30a）：`litellm_credential`（`/credentials`）、`litellm_key`（`/keys`，明文只在创建响应出现，S13）、`litellm_grant`（`/grants`）、`litellm_access_group`（`/access-groups`）、`litellm_budget_adjustment` 不进表（动作而非资源）。工具与集成族（Task 30b）：`litellm_mcp_server`（`/mcp-servers`）、`litellm_search_tool`（`/search-tools`）、`litellm_sandbox_profile`、`litellm_sandbox_tool`、`litellm_integration`（`/integrations`）、`litellm_guardrail`（`/guardrails`）、`litellm_policy` 与 `litellm_policy_attachment`、`litellm_prompt`、`litellm_agent`、`litellm_alert_channel`、`litellm_alert_route`。数据源：`litellm_model_group`、`litellm_organization`、`litellm_team`、`litellm_credential`（按 id 或名称读）。`router-profiles` 不在表中（路由不存在）。清单随 P10 路由增减，Task 28 起以 `console/openapi/admin.json` 为准并由 Task 28 的对照测试核对 | `crates/api-http/src/admin/`，`console/openapi/admin.json` | 28、29a、29b、30a、30b |
| E-T1-5 | 关闭 E-T1-2 的两个阻塞（2026-12-02，用户裁定"按推荐执行并记录"）。（a）`GET /v1/sessions/{session_id}/summary` **已实现并挂载**：设计 §8.26.3，`crates/api-http/src/session_summary.rs`（路由常量 `SESSION_SUMMARY_PATH`，在 `inference.rs` 合并），读取经 `app::session_summary::SessionSummaries::read(principal, session_id)`，key 由调用主体与会话 id 推出，未知、过期、他人所有、过长的 id 都得同一个 404，Redis 取不到为 503，计入请求限流。测试 `api_http::session_summary`（owner、他人 404 与缺失一致、他人不能污染、无内容与身份字段、未认证 401）。因此 **Task 23 不再阻塞**，它的调用方是 `litellm statusline` 用的虚拟 key（cli_login key 满足），本任务没有写任何新代码。（b）`KeyOrigin::CliLogin` 签发契约已写入设计 §8.11 的"ApiKey 的种类与来源"：只经 `POST /admin/v1/me/cli-keys`，调用者为已登录控制台会话或 CLI 登录流程的网关 OAuth access token（须带 `admin:write`），owner 为本人且在其所选并属于其成员的 team，scope 只有 `inference`（加经请求且角色与令牌都允许的 `admin:read`），有效期 `[keys] cli_login_ttl` 默认 30 天且至多 365 天，同一用户同名 `integration:<agent>:<host>` 的旧 key 在同一事务内吊销，写 `key.create`/`key.revoke` 审计，与 playground key 共用 `Keys` 与 `KeyRepo::replace_session_key`。**对用户裁定的一处扩展，需确认**：用户裁定写"只发给控制台会话"，但 CLI 实际持有的是 OAuth access token（`Caller::External` 的 `GatewayOAuth`），不是会话 cookie，若只认会话则 CLI 永远调不通，所以同时接受该令牌。实现 `app::admin::keys::Keys::issue_cli_login`、`api_http::admin::me::cli_login_key`，测试 `http_identity::admin_cli_login_keys`（本机无法铸造 OAuth 令牌，令牌分支只有代码、没有测试，登记缺口）与 `server::config` 的 TTL 边界。**Task 19、20、22 的 cli_login 阻塞解除**，CLI 调 `POST /admin/v1/me/cli-keys` 取 key，其 `integration:<agent>:<host>` 名称与复用规则由服务端保证 | `crates/app/src/admin/keys.rs`，`crates/api-http/src/admin/me.rs`，`crates/ports/src/keys.rs`，`crates/infra-postgres/src/keys.rs`，设计 §8.11、§8.27.1 | 19、20、22、23 |
| E-T1-6 | 两处核对结论（2026-12-02）。（a）**P7 与 P10 缺口：管理 API 不接受网关 OAuth access token。** `AdminAuth::authenticate` 只经 `ApiAuthentication::authenticate_admin`（虚拟 key、JWT、introspection、webhook、可信头）或会话 cookie；`GatewayAdmission`（`app::oauth::grants`）只在 MCP 路由使用（`server/src/mcp_gateway.rs`），其 `Selection.scopes` 恒为 `{Mcp}`；`domain::authz::gateway_token_key_scopes` 只有定义与 domain 测试，`crates/` 里没有调用方。因此 CLI 登录得到的 token（P7 授权服务器已能签发带 `admin:read`、`admin:write` 的 grant，`oauth/device.rs`、`oauth/authorize.rs`）目前**无法调用任何 `/admin/v1` 路由**，包括 `POST /admin/v1/me/cli-keys`，也包括 Task 14 起 CLI 的全部管理命令。`Keys::issue_cli_login` 的 `GatewayOAuth` 分支是对的，但经 HTTP 链不可达，直到认证器增加管理面的网关令牌准入（令牌验证、grant 与用户重载、`gateway_token_key_scopes` 作为 `Caller::External.scopes`、角色取自用户本人）。这是认证面改动，须设计方裁定并由认证负责人实现，本任务不改。已有测试因此在应用层覆盖该分支：`app::cli_login_keys` 用 `gateway_token_key_scopes` 从真实 OAuth scope 推出 `Caller::External{GatewayOAuth}` 的调用者（不是经验证器铸造的真实令牌，因为验证器目前不会把它放进管理面）。**Task 14 之后的 CLI 管理命令阻塞于该准入**，Task 15 的登录本身（取得令牌）不受影响。（b）**自检发现并修正的缺陷**：`issue_cli_login` 原先对用户角色查 `Action::Inference`，但没有任何角色授权推理（`domain::authz` 的 `member_allows`、`viewer_allows`、`project_admin_allows`、`org_admin_allows` 的 `Action::Inference` 都是 `false`，推理由 key 的 scope 本身授权，`caller_gate` 之后直接 Allow），结果是任何人都会被 403。已删除该检查，`inference` 一律给出，门槛是自有 key 写入判定（`Write(Keys)` 在其 team，含成员关系）。"角色缺管理读"的拒绝用例不存在：在 team 内 `Write(Keys)` 与 `Read(Keys)` 总是同时授予或同时缺失（member：读写 `Keys`，`member_allows` 的 `Read(r)` 与 `Write(r)` 两处都含 `Keys`；project_admin 同；team_admin 与 org_admin 经 `org_manages` 含 `Keys`；viewer 只读不写；billing_admin 两者皆无），所以拒绝由"viewer 没有自有 key 写入"与"令牌缺 `admin:read`"两条承担，分别有测试 `a_viewer_cannot_get_a_key_with_or_without_admin_read` 与 `admin_read_needs_the_request_the_users_role_and_a_token_that_carries_it` | `crates/app/src/identity/api_auth.rs`，`crates/api-http/src/admin/extract.rs`，`crates/domain/src/authz.rs`，`tests/test_suite/suite/app/cli_login_keys.rs` | 14、15、16、19、20、22 |
| E-T1-7 | E-T1-6（a）的缺口已关闭（2026-12-02，用户裁定按推荐，写入设计 §8.21.8）：管理面接受网关 OAuth access token。`ApiAuthenticator` 增 `AdminTokens`（`recognizes`、`select`）与启动期 `attach_admin_tokens`（`OnceLock`，因为授权服务器的签名密钥在身份装配之后才解析），只有 `admin_caller` 的 `route(.., admin = true)` 询问它，所以同一个令牌在推理与 MCP 链上仍是未识别的凭证。实现是 `GatewayAdmission` 的 `AdminTokens`：与 MCP 共用 `live_grant`（audience 与 grant 重载，`granted` 也改用它，没有第二份），要求 `kind = cli`、无映射 key，选择的 scope 为令牌 scope 经 `gateway_token_key_scopes` 与 `{AdminRead, AdminWrite}` 的交集，空则 403；用户与成员关系由 `select_admin` 重新加载，停用或无成员关系 401。`mcp_gateway::attach_admin_tokens` 在每个角色上挂接（管理面只由 admin 角色提供，而 `gateway()` 只在数据面跑），与 `gateway_admission` 同一构造函数。测试 `http_identity::admin_gateway_tokens` 经真实 HTTP 链：令牌由真实 `GrantService` 与签名器铸造（`oauth` 在 `AdminRig` 中，与 oauth 套件同一个 rig）。**实现期假设需确认**：CLI 授权码流程的 grant 的 audience 取 `{public_base}/mcp`（device 流程如此，`oauth/device.rs`），授权码流程的 grant 取自授权请求的 resource，若其 audience 不是聚合资源则管理面拒绝（401），登录入口应请求聚合资源 | `crates/app/src/identity/api_auth.rs`，`crates/app/src/oauth/grants.rs`，`crates/server/src/{mcp_gateway,startup}.rs`，设计 §8.21.8 | 14、15、16、19、20、22 |
| E-T2-1 | Task 2 实现裁定。`db init` 用 `apply_schema` 在**一个事务**里先取 `pg_advisory_xact_lock`，查 `public` 的基表数：为 0 时以 `sqlx::raw_sql` 整体执行内嵌正文（含 `$$` 函数体，不得切分）并写 `schema_meta`；非 0 且 `schema_meta` 哈希等于本二进制时不执行任何语句（`AlreadyInitialized`）；其余非空库返回 `NotEmpty`，启动层映射为退出 2、`error_kind = database_not_empty`，提示含设计 §9 的重建流程。`schema_meta` 缺失或哈希不同都算"不属于本 schema"。`build.rs` 写 `OUT_DIR/schema_body.sql`（`schema.sql` 去掉末句 psql 变量语句），哈希仍按**原始文件**计算；末句不是预期语句、或正文其余位置出现 `:'schema_sha256'` 时构建失败。`raw_sql` 例外仅在 `schema::apply_schema`，对内嵌常量使用。`--config` 为全局选项，`db init` 走 `bootstrap` 与 `secrets_kek` 的完整配置加载（与启动同口径），只连接 PG 的 `admin` 池。偏离设计字面（"非空拒绝"）的幂等分支沿用 OD-15，Task 43 回写 | `crates/infra-postgres/{build.rs,src/schema.rs}`，`crates/server/src/{cli,main,startup}.rs` | 2、36、38、43 |
| E-T3-1 | Task 3 实现裁定。`healthcheck [--ready]` 与 `drain` 只解析配置的 `[server]` 表（`config::load_server_section`，沿用 `ServerSection` 的 serde 规则与键路径错误，不回显取值），不走完整加载。**与计划文字的差异**：计划写 `drain` 从环境变量 `LITELLM_DRAIN_TOKEN` 读取，但用户全局规则禁止在代码中直接读环境变量（`std::env::var`），而仓库的 `secret://env/<VAR>` 解析是唯一允许的环境入口，因此 `drain` 取 `server.drain_token`（行内值或 `secret://env/<VAR>` 引用，经 `litellm_infra_secrets::backends::env::read`），其余 `secret://` 后端不支持并退出 2。chart 与 compose 的 `server.drain_token = "secret://env/LITELLM_DRAIN_TOKEN"` 已满足，因此 preStop 的注入方式不变。退出码：`healthcheck` 200 为 0，其他或连接失败为 1，`[server]` 缺失或非法为 2；`drain` 200 为 0，401、429、超时为 1，缺 token 或 `[server]` 非法为 2。通配监听地址改连回环。请求为 `tokio::net::TcpStream` 上的最小 HTTP/1.1，`server` crate 的 `tokio` 增加 `io-util` 特性（不新增依赖）。token 只存在于请求头字符串，不出现在任何输出 | `crates/server/src/{probe.rs,config.rs,cli.rs,main.rs}` | 3、32、35、38 |
| E-T32-1 | Task 32 与 Task 38 中只依赖 Task 3 的部分：`deploy/docker/Dockerfile` 的 `HEALTHCHECK` 已是 exec 形式并带 `--config /etc/litellm/litellm.toml healthcheck`，compose 的 server 健康检查已用 `healthcheck --ready`，`db-init` 服务已调用 `db init --config`，这三处与 Task 2、3 交付的子命令名、参数形式一致，无需改文件。docker 与 compose 的真实运行无 Docker，记 **BLOCKED-LIVE**（Task 32 的真实构建与非 root 运行、Task 38 的 `docker compose up`、两次 `up` 的 `db-init` 幂等），登记欠账 P11-G3；Helm 的 `drain` preStop 与 `helm template` 无 helm，记 BLOCKED-LIVE（P11-G7） | `deploy/docker/Dockerfile`，`deploy/compose/compose.yaml` | 32、38、43 |

## 匹配性审查与修订记录

控制方的设计与计划匹配性审查结论为"需修订后启动"，8 条 P1 与若干 P2。修订前对每条先用代码核对，结果与处理如下。

| 编号 | 核对到的事实 | 处理 |
|---|---|---|
| P1-1 | `crates/server/src/cli.rs` 中 `--config` 与 `--role` 只在顶层，非 `global`，`db init --config` 会被 clap 拒绝，distroless 无默认 `./litellm.toml`。`config::load(path)` 与 `config::check(path)` 是现有完整加载入口 | Task 2 把 `--config` 改为 `global = true`，`db init` 走 `config::load`，所有 exec 形式显式带 `--config`；Task 3 的 `healthcheck` 与 `drain` 只解析 `[server]` 表，不解析 secret，补不依赖环境变量的用例；Task 32、35、38 的 HEALTHCHECK、preStop、compose 健康检查都带路径 |
| P1-2 | 设计 A.4.1 含 `count_tokens`、`price-overrides`、`catalog-versions`、`credentials/{id}/test`、`deployments/{id}/test、health-check` 与多条"不适用"行，原 Task 11 只验 8 条 utils 端点 | Task 11 补接口与用例，`SDK_REPLACEMENTS` 与 `SDK_NOT_APPLICABLE` 与设计表逐行相等由 `replacement_table_equals_the_design_table` 保证；Task 43 Step 6 覆盖 A.4.1 |
| P1-3 | `GET /v1/sessions/{id}/summary` 在 P3 至 P10 计划中无归属 | 控制方裁定归 P8 新增任务，Task 1 Step 2 与 Task 23 写成"依赖 P8 新增任务，待回填编号"的入口阻塞项，不再用 skip 掩盖 |
| P1-4 | P10 计划只在 `CHECK` 里提到 `api_keys.origin = cli_login` | Task 1 Step 3 逐项核对签发契约，缺失登记为 P10 缺口，Task 19、20、22 标阻塞 |
| P1-5 | 设计 §2.2 与 §8.27.1 合起来使 `cargo publish -p litellm-client` 必败 | 控制方裁定发布整体推迟。Task 12 改为 `cargo package --list` 与依赖闭包断言，不跑 publish 或其 dry-run，新增 OD-16 交设计方裁定 |
| P1-6 | 设计 §8.14 允许云 SDK 访问固定平台端点（元数据服务器） | Task 36 的 NetworkPolicy 不再默认封 `169.254.0.0/16`，新增 `networkPolicy.egress.cloudMetadata.enabled`（默认 false）并写明启用条件与风险，封禁底线只针对租户可控目标 |
| P1-7 | 路线图对照表第 11 条要求 CI 托管位置先向用户确认 | OD-1 改为先问用户，Task 1 Step 8 为确认检查点，Task 4、6、7、33、42a 均有 Step 0 前置检查 |
| P1-8 | 控制方转述评审：Cloud Run 终止宽限约 10 秒且不可配置（未实证），Fargate `stopTimeout` 有上限 | OD-14 改为先核对再定，Task 39、40 要求引用官方来源与核对日期，不成立则改 GKE、EKS 或明确降级。OD-5 改为 Linux 默认文件存储并要求用 `cargo tree` 与 musl 检查实证 `async-secret-service`。OD-15 补咨询锁与完整配置加载，偏离设计字面回写 |
| P2 | 见下 | Task 29、30 拆为 29a、29b、30a、30b，各含一个资源族，清单由 Task 1 Step 7 固化，去掉省略号；Task 26 改为需要联网并登记 G1 开关组；Task 20、23 补 Codex Stop hook 与 `--codex-hook` 用例；Task 14 定义新增的 `EnvSource`；`live::require_tools` 复用 `src/sdk.rs` 既有 `available`（搬为 `tool_available`）；Task 10 与 P10 的 `xtask openapi` 对齐；欠账组改名 P11-Gk 并由 Task 1 Step 9 与 Task 43 对齐登记表编号；ADR 由控制方预分配（P11 从 `adr_043` 起）；共享文件清单补 `xtask/src/main.rs`、`xtask/Cargo.toml`、`tests/test_suite/suite/xtask/mod.rs`、`deny.toml`；Task 4 判据允许 `no patched release exists`；S11 扫描器补 `latest`、`stable` 与 `container:`、`image:`、`services:` 摘要检查；S4 改为行为测试，`localhost` 经可注入解析器校验；Windows 不提供 `FileStore`；Task 37 增 `ci/test-values.yaml` 叠加文件；`Dockerfile.cli` 定为 distroless static；OD-17 定交付 profile 为 `release-fast` 并要求 `CARGO_INCREMENTAL=0`；Task 2 的 `build.rs` 断言 `schema.sql` 末句；非 Rust 测试放 `clients/` 的例外写入 Global Constraints；Task 42 拆为 42a 与 42b；欠账补 npm 联网、`cargo-cyclonedx` 与 `cargo-llvm-cov` 安装、`docker compose config` |

修订后的对照表复核：任务总数 46（29 拆 2、30 拆 2、42 拆 2，其余不变），设计条目到任务与任务到设计条目两个方向都已按新编号更新，无遗漏、无超范围。开放决策共 17 个，OD-1、OD-5、OD-14、OD-15 已按评审修改，OD-16、OD-17 为新增。

## 自检记录

- 设计覆盖：见上表，无遗漏项。
- 步骤扫描：每个任务的步骤都对应一个可检查动作，签名与测试名已给出，未使用"TBD"。开放项集中在"开放决策"表（OD-1 至 OD-17），均附推荐与理由，用户未推翻前按推荐执行。
- 类型一致性：`ClientError`、`WriteOptions`、`Client::admin()`、`Client::data()`、`CredentialStore`、`CliExit`、`UndoRecord`、`require_tools` 在定义任务与使用任务中同名同签名。
- 比例：本计划约为设计相关章节篇幅的两倍，主要因为交付物横跨五种工具链，每个任务只写签名、测试名与断言，未写函数体。

---

## 设计缺口登记（client 与 CLI 泳道，2026-12-02）

下列项目在设计里没有可实现的契约，按"不凭空发明"的规则不实现，等设计方裁定。

| 编号 | 缺口 | 设计出处 | 影响 |
|---|---|---|---|
| DESIGN-GAP P11-DG1 | `opencode` 与 `pi` 启动器：设计列出这两个一级命令（§8.27.1 命令树表与 Task 13 命令清单），但没有写它们的 provider 配置位置与形态（OpenCode 读什么、pi 的 `models.json` 在哪里、key 以什么方式引用），Task 22 只给了 pi 的"`$` 引用"一句。 | §8.27.1 命令树，Task 22 | Task 22 只交付 `claude` 与 `codex`。命令树对照测试 `cli::surface::command_tree_matches_design_8_27_1` 把这两项列为带原因的显式排除（`EXCLUDED_WITH_REASON`），设计补上契约后删除排除并实现 **[已解决 2026-12-04，按 Python 参考，用户裁定 2026-12-04：按实现接受；契约见设计 §8.27.1 的“opencode 与 pi 启动器的配置契约”；两项启动器已实现，排除表已删除]** |
| DESIGN-GAP P11-DG2 | Codex Stop hook 的安装与移除：Task 20 要求"可选的 Codex Stop hook 写入 `~/.codex/config.toml`，`unconfigure` 只移除自己写入的条目"，但设计没有写 hook 在该文件中的键名与形态，也没有写 hook 输入 JSON 的形状（`statusline --codex-hook` 目前假设含 `session_id`，未核实）。 | §8.27.1 `configure` 行，Task 20、23 | `configure codex` 不安装 hook；Task 20 的 `codex_stop_hook_is_installed_and_removed_by_unconfigure_while_user_hooks_stay` 不写。hook 输入形状与真实核对记入 live 登记表 **[已解决 2026-12-04，按 Python 参考，用户接受 2026-12-04：契约见设计 §8.27.1 的“Codex Stop hook”；`litellm codex` 与 `configure codex --statusline` 安装，`unconfigure codex` 移除；hook 输入形状仍待真实 Codex 核对]** |

## 设计 ↔ 计划对照表（逐节补行，2026-12-05）

主表沿用上文，未改动。本表补齐 spec（`docs/superpowers/specs/2026-10-31-rust-rewrite-design.md`）每个 `##`/`###` 小节中主表没有以 `§<节号>` 列出的 51 节，每节一行。判定方法：在本计划正文（对照表以外）查找该节及其子节的 `§` 引用，按所在的任务标题归入"计划内"；没有引用的记"不在计划内"，并按路线图"设计 ↔ 计划对照表"的阶段列写明交付归属。"引用其他阶段已交付的内容"表示本计划在任务或说明中引用该节（接口、前置条件或约束），交付仍归路线图所列阶段。

| 设计条目 | 本计划中的对应 | 归属与说明 |
|---|---|---|
| §1 意图与背景 | 不在计划内：跨阶段约束或总述，本计划不单独排任务（计划正文无 §1 及其子节的引用） | 路线图 跨阶段→P12 |
| §2.1 目标（V1 = 一刀切上线版本 = 全量能力对等） | 不在计划内：跨阶段约束或总述，本计划不单独排任务（计划正文无 §2.1 及其子节的引用） | 路线图 跨阶段→P12 |
| §2.3 反目标（技术上能跑但视为失败） | 不在计划内：跨阶段约束或总述，本计划不单独排任务（计划正文无 §2.3 及其子节的引用） | 路线图 跨阶段 |
| §3 约束 | 不在计划内：跨阶段约束或总述，本计划不单独排任务（计划正文无 §3 及其子节的引用） | 路线图 P0（跨阶段约束） |
| §4 总体架构 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §4 及其子节的引用） | 交付归属 P1 |
| §4.1 部署形态 **[设计方决定]** | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §4.1 及其子节的引用） | 交付归属 P1（+P3） |
| §4.2 一次推理请求的生命周期 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §4.2 及其子节的引用） | 交付归属 P3（+P4） |
| §4.3 请求标识与响应头 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §4.3 及其子节的引用） | 交付归属 P0（+P3） |
| §5.3 运行时并发模型 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §5.3 及其子节的引用） | 交付归属 P1（+P3） |
| §6 领域模型（`litellm-domain`） | 计划内（引用其他阶段已交付的内容，不在本计划交付）：Task 28 | 交付归属 P0 |
| §6.1 租户与身份 | 计划内（引用其他阶段已交付的内容，不在本计划交付）：Task 28 | 交付归属 P0（+P2） |
| §6.2 RBAC | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §6.2 及其子节的引用） | 交付归属 P0（+P6、P7、P10） |
| §6.3 模型与路由域 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §6.3 及其子节的引用） | 交付归属 P2（+P3） |
| §6.4 用量与成本 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §6.4 及其子节的引用） | 交付归属 P0（+P2、P5、P8、P9） |
| §6.5 领域错误 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §6.5 及其子节的引用） | 交付归属 P0（+P3） |
| §6.6 状态机 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §6.6 及其子节的引用） | 交付归属 P0 |
| §7 Provider 层 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §7 及其子节的引用） | 交付归属 P3 |
| §7.1 协议族 + 显式桥接 **[设计方决定]** | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §7.1 及其子节的引用） | 交付归属 P3 |
| §7.2 Provider 端口（`litellm-ports::provider`） | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §7.2 及其子节的引用） | 交付归属 P3 |
| §7.3 Provider 覆盖策略 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §7.3 及其子节的引用） | 交付归属 P5（+P3） |
| §7.4 声明式 provider spec | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §7.4 及其子节的引用） | 交付归属 P3 |
| §7.5 网关级桥接矩阵 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §7.5 及其子节的引用） | 交付归属 P3 |
| §8.1 认证（app::auth + infra） | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.1 及其子节的引用） | 交付归属 P2（+P6） |
| §8.2 准入控制（Admission） | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.2 及其子节的引用） | 交付归属 P0（+P2） |
| §8.3 Router（app::router） | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.3 及其子节的引用） | 交付归属 P0（+P3） |
| §8.4 推理管道（app::inference） | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.4 及其子节的引用） | 交付归属 P3 |
| §8.5 响应缓存（app::cache + infra） | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.5 及其子节的引用） | 交付归属 P3（+P9） |
| §8.6 插件扩展点（ports::plugin）**[设计方决定]** | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.6 及其子节的引用） | 交付归属 P3 |
| §8.7 Spend 账本（可靠计费） | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.7 及其子节的引用） | 交付归属 P2 |
| §8.8 成本与模型目录 | 计划内（引用其他阶段已交付的内容，不在本计划交付）：「执行期回写」一节 | 交付归属 P0（+P1） |
| §8.9 可观测性 | 计划内（跨阶段约束，本计划遵守）：Task 36 | 路线图 跨阶段 |
| §8.13 凭证与 Secret | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.13 及其子节的引用） | 交付归属 P1 |
| §8.15 Responses 状态存储 **[决定，网关自存]** | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.15 及其子节的引用） | 交付归属 P4 |
| §8.17 授权机制 **[决定：实现授权机制；细节为设计方决定]** | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.17 及其子节的引用） | 交付归属 P6 |
| §8.18 端点族与管道形态 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.18 及其子节的引用） | 交付归属 P4 |
| §8.19 callback 集成 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.19 及其子节的引用） | 交付归属 P8 |
| §8.20 guardrail 框架 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.20 及其子节的引用） | 交付归属 P8 |
| §8.21 身份与单点登录 **[设计方决定，除注明者外]** | 计划内（引用其他阶段已交付的内容，不在本计划交付）：「执行期回写」一节 | 交付归属 P6 |
| §8.22 告警 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.22 及其子节的引用） | 交付归属 P8 |
| §8.23 平台功能 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.23 及其子节的引用） | 交付归属 P9 |
| §8.24 智能路由 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.24 及其子节的引用） | 交付归属 P9 |
| §8.25 管理控制台 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.25 及其子节的引用） | 交付归属 P10 |
| §8.26 请求与错误日志 | 计划内（引用其他阶段已交付的内容，不在本计划交付）：Task 1、「执行期回写」一节 | 交付归属 P10 |
| §9 数据模型（`scripts/schema.sql` 概要） | 计划内（跨阶段约束，本计划遵守）：「Review Focus」一节、Task 2、Task 36、「执行期回写」一节 | 路线图 跨阶段（P1 起） |
| §10 非功能需求 **[设计方决定，待基准验证]** | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §10 及其子节的引用） | 交付归属 P0-R（+P12） |
| §12 移植矩阵（官方 crate → 新 crate） | 不在计划内：跨阶段约束或总述，本计划不单独排任务（计划正文无 §12 及其子节的引用） | 路线图 跨阶段 |
| §13 一刀切上线 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §13 及其子节的引用） | 交付归属 P12 |
| §13.1 灾备 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §13.1 及其子节的引用） | 交付归属 P12（+P1） |
| §14 ADR 清单（实现阶段写入 `docs/adrs/`） | 不在计划内：跨阶段约束或总述，本计划不单独排任务（计划正文无 §14 及其子节的引用） | 路线图 跨阶段 |
| §15 风险 | 不在计划内：跨阶段约束或总述，本计划不单独排任务（计划正文无 §15 及其子节的引用） | 路线图 跨阶段（P0-R） |
| §17 留给实现者的事项 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §17 及其子节的引用） | 交付归属 P0-R |

### 双向审查结论

**核对范围**（2026-12-05，docs-closeout lane）：spec 全部 `##`/`###` 小节；本计划全部 46 个任务标题；上文主表、反向表与本表；路线图对照表的阶段列。

**正向（设计 → 计划）**：主表已覆盖的小节不变；本表补入 51 节，其中计划内 7 节（本阶段交付 0 节、跨阶段约束 2 节、引用其他阶段 5 节），不在计划内 44 节，每节写明原因与归属。计划内各行的归属由引用所在的任务标题或说明节得出，已逐行人工浏览确认引用指向该节；引用在任务以外的说明节（如 Global Constraints、裁定汇总）时记为该节。

**反向（计划 → 设计）**：本计划每个任务标题的编号都出现在对照表的首列或末列（范围写法按"a 至 b"展开后核对），没有无法追溯到设计条目的任务，无超范围项。

**不匹配清单与处理**：
- 无。"不在计划内"的各节在路线图中均归其他阶段，或属跨阶段约束与总述，本计划不承担交付。

结论：双向无未处理项；`~/.claude/hooks/check-plan-traceability.sh` 的 C3、C4 对本计划通过。

## 设计 ↔ 计划对照表补行（协调方按推荐裁定 2026-12-06：ruling 138，closure-code-gaps lane 第二轮）

| 设计条目 | 计划任务 / 实现 | 状态 |
|---|---|---|
| §A.4.1 数据面工具端点只提供 `/v1/utils/*` 一种形式；旧 `/utils/token_counter`、`/utils/supported_openai_params`、`/utils/transform_request` 不再挂载，`/utils/model_info` 保留 | `api_http::inference::router`（`UtilCall`、`utils_route`）、`api_http::data_plane_openapi`、`server::p4_wiring::builtin_routes`；控制台 `TransformRequest.tsx` 与 `pages.json` 改新路径；测试 `api_http::gemini_routes::count_tokens_and_utils_routes_need_a_key_and_answer_in_their_shapes`、`api_http::capability_switch::*` 改新路径 | 已实现，待编译验证 |
| §A.4.1 `encode`/`decode` → `POST /v1/utils/tokenize`、`/v1/utils/detokenize`：只用 deployment 声明的公开 tokenizer，未声明 400，未知 id 400 | `ports::tokenizer::Tokenizer::{encode, decode}`（tiktoken、HF 实现；仅计数的 tokenizer 拒绝）；`app::inference::utils::Utils::{tokenize, detokenize}` | 已实现，待编译验证 |
| §A.4.1 `completion_cost` → `POST /v1/utils/cost`：可见 deployment 的目录价与 active `price_version`，无价计量列入 `price_missing` | `Utils::cost`（`usage_of`：chat、Responses、Messages 三种 usage） | 已实现，待编译验证 |
| §8.2（第 1712 行）工具端点只计 rpm、不建 billing operation | 三个新端点经 `counted_in_rate` | 已实现，待编译验证 |
| 真实网关验收 | 测试 `client::sdk_replacement::every_a41_replacement_endpoint_answers_through_the_client_from_a_real_gateway` | 待编译验证 |
| 生成产物 | `console/openapi/data_plane.json` 与相关客户端类型由生成命令重建 | 待重建 |

### 双向审查结论（ruling 138 补行）

**核对范围**：本节六行与设计附录 A.4.1 引言与 token_counter、encode/decode、completion_cost、supported_params、transform_request 各行，以及附录 A.2 g10 三行的 ruling 138 注。**正向**：路由形态、tokenize/detokenize、cost、计费规则、验收与生成产物各一行。**反向**：改动文件（`ports/tokenizer.rs`、`infra-tokenizer/{tiktoken,hf}.rs`、`app/inference/utils.rs`、`api-http/{inference,data_plane_openapi}.rs`、`server/p4_wiring.rs`、控制台两处、上述测试）都追溯到上表。**不匹配清单**：`app::admin::public_catalog` 的 `count_tokens` 端点标签仍写参考实现的 `/utils/token_counter`（目录展示用词，不是挂载声明），不在本计划内改动，报告中列出待裁定。

## 设计 ↔ 计划对照表补行（ruling 103 的 statusline 与 release-check，closure-docs lane，2026-12-06）

复审 2026-12-06c M8（T11）：ruling 103 只有 A.3.9 拆行一行（P7），Codex statusline 与 release-check 两部分没有行。设计 §8.27.3 本 lane 补写"版本"条。

| 设计条目 | 计划任务 / 实现 | 状态 |
|---|---|---|
| §8.27.1 Codex Stop hook（[协调方按推荐裁定 2026-12-06：ruling 103]）：hook 输入取 Python 参考形状；成功只输出 `{"systemMessage":...}`，任何失败什么都不输出，退出码恒为 0 | Task 23（`statusline`）；用例 `cli::statusline::codex_hook_mode_reads_the_stop_hook_json_and_prints_the_summary`、`cli::statusline::codex_hook_mode_never_fails_the_hook_when_the_gateway_is_down` | 已实现 |
| §8.27.3 版本（ruling 103）：provider 不设版本文件；`xtask release-check versions --tag` 断言 tag 为 `v<workspace 版本>` | Task 42b；`xtask/src/release_check.rs` 的 `check_release_tag`；用例 `xtask::release_check::versions::the_release_tag_must_be_v_followed_by_the_workspace_version` | 已实现 |
| §8.27.3 验收（ruling 103）：testcontainers 变体与 `client::terraform::acceptance_against_a_containerized_gateway` 删除 | Task 31；provider 验收由 `client::terraform::acceptance_against_a_real_gateway`（live 欠账）承担 | 已实现 |

### 双向审查结论（ruling 103 补行）

**核对范围**：设计 §8.27.1 Codex Stop hook 条与 §8.27.3 验收、版本两条中 ruling 103 段；本计划 Task 23、31、42b。**正向**：三部分各一行。**反向**：三行都回指上述段落。**不匹配清单**：无。
