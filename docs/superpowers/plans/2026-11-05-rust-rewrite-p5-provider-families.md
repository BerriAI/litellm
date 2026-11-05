# P5 Provider 家族全量 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 把附录 A.1 其余 200 个 provider（215 个减去 P3 的 15 个样板）按设计的五个家族实现并验收，补齐样板 provider 在 P3、P4 之后剩余的原生端点，并落地依赖 PG 计数或覆盖价的计价（免费额度、训练覆盖价）、HF tokenizer、Usage schema 扩展与 `service_tier` 归一化。

**Architecture:** 家族是实现方式的分界。OpenAI 兼容·纯配置只写 TOML spec，OpenAI 兼容·有差异写 spec 加一个编译期 `CompatQuirks` 钩子模块，二者都由 P3 的 `CompatAdapter` 执行（ADR-032），本阶段先把 spec 引擎从五个生成式协议扩展到 P4 的 Call 形态与资源、作业形态，再按批落地 provider。原生协议与云鉴权家族各写完整适配器，非常规鉴权由新的凭证提供者承担（`oauth_device`、`oauth_client_credentials`、`ibm_iam`、`oci_api_key`、`gdch_service_account`、`workload_identity`），适配器只读取已解析的令牌。媒体与工具类按端点形态进入 P4 的 Call、Resource、AsyncJob 端口，search 适配器在本阶段新增 `SearchProvider` 端口。没有凭证与 live 的现实决定了验收分三类证据（本机请求构造与桩、官方文档示例载荷、真实录制），只有录制能把附录 A.1 的行记为"已验收"，其余部分在本机完成并登记 live 欠账。

**Tech Stack:** P3、P4 依赖不变（Rust 1.98.0 edition 2024、tokio、axum 0.8、sqlx 0.8.6、reqwest 0.12、rust_decimal、jiff、phf、toml）。新增依赖由第一个使用它的任务加入：`tokenizers`（Task 6，HF tokenizer，参考实现用 0.23.1 加 `onig` 特性，版本以执行时核对为准）、OCI 请求签名所需的 RSA 库（Task 15，选型写入该提交正文）。测试仍由 `tests/test_suite` 唯一入口运行。

**Spec:** `docs/superpowers/specs/2026-10-31-rust-rewrite-design.md`（P5 覆盖：§6.4 的免费额度、训练覆盖价、Usage 服务计量扩展与 `service_tier`，§7.3.1 至 §7.3.7，§7.4.6，§7.4.2 的 spec schema 增量，§8.16 的"provider OAuth 令牌刷新"与"上游模型信息刷新"两行，§8.18.3 各族 provider，§17 的各族费用上界矩阵，附录 A.1 全部行与 A.2-g05 的 provider 覆盖，设计 ADR-032 与 `docs/adrs/adr_032_declarative_provider_specs.md`）。路线图 P5 节，P3 计划（D13、D14、D28、D30、D33、D35、E-T10-1、E-T11-1、E-T11-2、E-T11b-1、E-T11b-2、E-T21-1、E-T23-1、E-LIVE-1），P4 计划（Task 2、3、4、4b、14、21b 至 21e、24 至 26，OD-1 至 OD-3）。验收口径与欠账对齐 `docs/superpowers/live-acceptance-register.md`。

## Global Constraints

- 工具链 `1.98.0`、edition 2024；**一切 cargo 命令带 `--profile release-fast`，并以 `lockf -k /Users/aidenpan/RustroverProjects/litellm/.worktrees/.cargo-compile.lock` 为前缀**（各轨共享一把锁，同一时刻只有一个编译，沿用 P4）。
- **唯一测试入口** `cargo test --profile release-fast --test test_suite`（package `litellm-test-suite`）；测试只在 `tests/test_suite/`；生产代码无 `#[cfg(test)]`；临时目录在 `dist/test_suite/<用例名>/`。
- **不用模拟数据（沿用 P3 D2、E-LIVE-1）**：PG、Redis 一律真实服务，账本、免费额度计数、证明表不写内存版 repo。provider 的响应字节只来自真实录制或 live。三类允许的非 live 证据见"验收策略"：本机请求捕获（只证明本仓库发出了什么）、桩（只给 usage 数字，验证结算算术与控制流）、官方文档示例载荷（文件头注明来源 URL 与核对日期，不声称是真实字节）。三类都不能把附录 A.1 的行记为"已验收"。
- 每个库 crate 根 `#![deny(warnings)]`、`#![forbid(unsafe_code)]`；`cargo clippy --profile release-fast --workspace --all-targets -- -D warnings`；生产代码禁止 `unwrap/expect/panic!/todo!/unreachable!`、禁止 `let _ = fallible()`、禁止索引切片；无 dead code，自己的改动产生的孤儿同步清理；SSOT：同一能力一个实现，不留 `_v2`。
- **分层**（§5.2，`xtask deps` 强制）：`app` 不依赖任何 infra，`infra-providers-*` 只依赖 `infra-providers-core` 与公共 infra，族 crate 互不依赖。新建 crate 同步更新根 `Cargo.toml` 的 members 与 workspace 依赖行、`xtask/src/deps.rs` 的分类表，否则 `xtask deps` 以 `UnknownWorkspaceCrate` 失败。本阶段新建四个 crate：`infra-providers-media`（Task 38 创建）、`infra-providers-agents`（Task 40）、`infra-providers-search`（Task 41）、`infra-providers-vector`（Task 43）。
- **SQL/DDL**：只用 `sqlx::query!`/`query_as!`/`query_scalar!`，禁止动态 SQL 与 `SELECT *`；`scripts/schema.sql` 唯一，无迁移，顺序"改 `schema.sql`、`xtask db-reset dev`、改 Rust、`xtask sqlx-prepare`"，DDL 单独先提交 `chore(db): <subject>`。本阶段只有 Task 1 改 DDL。
- **共享 PG/Redis 安全**：只用名称匹配 `^litellm_rust_[0-9a-f]{8}_(dev|tpl|t_[0-9a-z]{26})$` 的库，Redis 键在 `lgwtest:<wstag>:` 下，禁止 `FLUSH*`、`KEYS`、`CONFIG SET`、`CLIENT PAUSE`、`DEBUG`、`SHUTDOWN`。
- **Secret 纪律**：新增凭证类型的全部材料（refresh token、device code、client secret、OCI 私钥、IBM API key、GDCH 服务账号 JSON、联邦令牌）只以 `SecretValue` 或 `Zeroizing` 持有，绝不进入日志、span、错误文本、`Debug`、指标标签、缓存键、录制文件。spec 的 `static_headers` 不得含认证头，沿用 §7.4.3 规则 3。
- **费用上界纪律**：每份新 spec 与每个新适配器的 `[cost_bound]` 或 `CostBoundProvider::bound` 只能引用有证据的格。`output_cap_enforced = true` 要求 spec 头部注释里有官方文档 URL、核对日期与原文摘录，缺证据按 `false` 处理并在台账标"矩阵未核实"（硬预算下 402 `cost_unbounded`，失败关闭，E-T10-1，入口矩阵的解释见 OD-10）。不得以猜测值或同类 provider 的值代替。
- **测试不得钉住第三方事实（AGENTS.md）**：不断言价格、字段默认值、上游行为的字面量，只断言本仓库保证的不变量（两处一致、值在范围内、字段由另一字段派生）。必须引用外部事实时，在断言旁写来源与日期。
- 不得执行 Python，不得阅读或移植参考仓库 `enterprise/` 与 `litellm/proxy/enterprise/`（§2.4）。参考实现只读 `litellm/llms/<provider>/` 与 `litellm/llms/openai_like/providers.json`。
- **编译纪律（CP，沿用 P3、P4）**：迭代期只用 `lockf -k … cargo check --profile release-fast -p <crate>`，红灯以 `cargo check --profile release-fast -p litellm-test-suite --tests` 的编译失败确认，不跑测试。任务完成时依次 `cargo fmt --all -- --check`、clippy、（含 `query!` 的任务）`xtask sqlx-prepare --check`、`xtask zero-python`、`xtask deps`（单独运行并检查退出码），最后**一次**过滤测试 `cargo test --profile release-fast --test test_suite <filter>`。运行测试前 `sysctl -n vm.loadavg` 1 分钟负载须小于 30。报错一次读完、统一修复后只重跑一次。
- **提交**：`<type>(<scope>): <subject>` 加空行加正文加空行加 `Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>`，subject 小写开头，只在本地提交，不 push。

**编译次数预算**：Task 1 一次 `db-reset` 加 `sqlx-prepare`，Task 2 至 43 每个代码任务 1 次 CP 过滤测试运行，含 `query!` 的任务（4、11、12）各加 1 次 `sqlx-prepare`，Task 8 与 Task 16 各加 1 次 `cargo build --profile release-fast -p litellm-server`（需要 `ServerProcess` 的用例），Task 44 全量 clippy 1 加 build 1 加 test 1。批次任务（18 至 43）每批 1 次 CP 过滤测试，批内多个 provider 不各编译一次。超出时在该任务提交正文写明原因。

## Review Focus

设计隐含、主路径测试不会自然覆盖、最可能伤到使用者的五类情况，已作为测试加入所属任务：

1. **用户可配置 base_url 与按模型拼 URL 的 SSRF**：spec 的 `base_url_override = "deployment"`、HF router 的 `model` 为 URL、baseten 专用部署 URL、clarifai 模型 URL、cloudflare 账户级 URL、OCI 区域端点、SageMaker 端点名、自托管的 langgraph、langflow、searxng、向量库。期望一律经 `UrlPolicy` 与凭证 origin 绑定，指向内网、元数据地址、重定向到内网都失败关闭，`allow_private_network` 只给内置本地类 spec 且仍需 platform_admin 对具体 deployment 放行。→ Task 11 `extra_endpoint_requires_price_and_url_policy`、Task 31 `huggingface_model_as_url_is_refused`、`baseten_dedicated_url_goes_through_url_policy`、Task 40 `self_hosted_agent_target_to_private_range_is_refused`、Task 41 `searxng_instance_url_goes_through_url_policy`。
2. **新增凭证类型的秘密泄露与令牌生命周期**：device flow 的 `user_code` 与 `device_code`、refresh token 轮换、client secret、OCI 私钥、IBM API key 换来的 Bearer、过期与吊销。期望任何路径的 `Debug`、日志、错误体都不含密文，刷新并发时单飞，refresh token 轮换失败不丢旧值，吊销后调用失败关闭而不是回退到其他凭证。→ Task 14 `token_providers_debug_and_errors_carry_no_secret`、`concurrent_refresh_is_single_flight`，Task 16 `refresh_token_rotation_failure_keeps_old_value`、`revoked_refresh_token_fails_closed`。
3. **usage 缺失、乱序、重复帧与计量单位缺价**：流式末块缺 usage、usage 在内容前、重复的末块 usage、`message_delta` 累计值被当增量相加、字符计价与图片张数等新计量没有价格来源。期望缺失按 `ContractEstimated`，重复不重复计费，累计值不重复相加，新计量在目录有价时 `price_missing` 为空，无价时显式 `price_missing` 而不是按 0 计费。→ Task 2 `new_service_units_price_without_price_missing_when_catalog_prices_them`、Task 9 `rerank_billed_units_not_double_counted`、各批 `<batch>_stream_usage_modes`。
4. **cost_unbounded 与 budget_exceeded 的区分和失败关闭**：无证据的新 spec 在硬预算作用域下必须是 402 `cost_unbounded`，预算真的不足时仍是 402 `budget_exceeded`，二者的 code 不得混用。免费额度不得抬高也不得降低上界。→ Task 4 `free_quota_does_not_change_the_upper_bound`、各批 `<batch>_hard_budget_without_evidence_is_unboundable`、Task 12 `unverified_spec_is_unboundable_under_hard_budget`。
5. **免费额度与覆盖价的计价正确性和并发**：免费额度只在结算事务内扣减，重复结算同一 operation 不重复扣，跨周期重置，多实例并发结算同一计数行不超发免费量，训练覆盖价缺失时 fine-tuning 在准入前失败关闭。→ Task 4 `free_units_are_never_deducted_twice_for_one_operation`、`concurrent_settlements_never_free_more_than_the_allowance`、Task 5 `fine_tuning_without_override_price_is_unboundable`。

### 评审缺陷类别清单（P3、P4 评审反复出现，每个任务评审必查）

| 类别 | 本阶段要查的位置 |
|---|---|
| 秘密不入日志、span、`Debug`、错误文本 | Task 11、14、15、16 的凭证类型，各批 spec 的 `static_headers`，OCI 签名头，Azure 的 query 凭证不得出现在错误 URL 中 |
| SSRF 与 base_url 校验（用户可配置 base_url 的 provider 必须经 `UrlPolicy`） | Task 10、11、31、36、37、40、41、43，所有 `base_url_override = "deployment"` 的 spec |
| 出站头白名单 | 各钩子的 `rewrite_request` 不得写入认证头、`x-forwarded-*`、`x-litellm-*`，`forward_headers` 沿用 §8.4.1 |
| 响应体与单行大小上限 | `MAX_RESPONSE_BYTES`、`MAX_ERROR_BYTES`、`MAX_NDJSON_LINE_BYTES` 对新协议的适用（图片 base64、音频字节流不得整体缓冲、OCR 文档、搜索结果条数、向量检索结果） |
| 错误映射不泄露上游内部 | 上游错误体不进入客户端错误，`provider_code` 限长限字符集，各批 `<batch>_upstream_error_never_reaches_client` |
| usage 缺失、乱序、重复帧的计费口径 | 各批 `<batch>_stream_usage_modes`，Task 3、9 |
| cost_unbounded 与 budget_exceeded 区分 | 各批 `<batch>_hard_budget_without_evidence_is_unboundable` |
| 测试不得钉住第三方事实 | 文档示例载荷夹具头部必须注明来源 URL 与核对日期，断言只写本仓库不变量 |
| live 用例编写但环境缺失时 skip（E-LIVE-1） | 各批 `e2e::p5_<batch>_live::*`，任务报告列出被跳过的用例名 |
| 每条安全或计费断言有"改坏版本必须被杀"的对照 | 各任务 Step 1 用括号标出被杀的改坏版本 |

---

## 范围与基线

**逐条核对过的代码事实**（计划里引用的符号要么在此列出，要么明确标"新增"，要么属 P4 计划的"新增"）：

| 事实 | 位置 | 对本阶段的含义 |
|---|---|---|
| `CompatAdapter::new(deps: CompatDeps, spec: Arc<ValidatedSpec>)`、`ports(self) -> ProviderPorts`、`credentials_for(&self, protocol: Option<SpecProtocol>, key: &SecretValue)`，一个适配器实例对应一份 spec 与一个 `ProviderId` | `crates/infra-providers-compat/src/adapter.rs` | 118 个 compat provider 每个一份 spec，一个适配器实例，`ProviderRegistry::new` 以 `Provider::id` 为键 |
| `SpecProtocol` 只有 `Chat`、`Responses`、`Messages`、`Embeddings`、`TextCompletion` 五个，`EndpointPaths` 已声明 `audio_transcriptions`、`audio_speech`、`image_generations`、`rerank`、`models`、`count_tokens` 路径字段但适配器不实现 | `crates/infra-providers-compat/src/spec.rs` | rerank、图片、音频、OCR、视频、files 的 compat 端点要先扩展引擎（Task 9、10） |
| 内置 spec 6 份（mistral、deepseek、xai、groq、fireworks_ai、together_ai）与 6 个钩子，`BUILTIN_SPECS` 与 `BUILTIN_QUIRKS`（`phf_map!`）是两处编译期注册表 | `crates/infra-providers-compat/src/lib.rs`、`src/quirks/mod.rs` | 每批都改这两处，是并行冲突点 |
| 生产启动以 `SpecSet::builtin(&[])` 构造，传入的 tokenizer 名单为空，因此任何写 `tokenizer:<name>` 的 spec 在生产都会 `UnknownTokenizer` 失败；`startup.rs` 另行装载 `o200k_base` 与 `cl100k_base` | `crates/server/src/startup.rs`（`SpecSet::builtin(&[])`、`fn tokenizers()`） | P3 评审 E-T23-1 的缺口，Task 6 关闭 |
| `infra-tokenizer` 只有 `TiktokenTokenizer`（`Encoding::{O200kBase, Cl100kBase}`），`ports::tokenizer::Tokenizer { count, name }` | `crates/infra-tokenizer/src/`、`crates/ports/src/tokenizer.rs` | HF tokenizer 是新增 |
| `ServiceUnit` 无文本输出字符、输入图片张数、输出像素、`BrowserOpen`、`AdditionalResult`、输出视频 token 的变体，`Usage` 也无对应来源；`Meter` 与 `Feature` 已有 `Input(Image)`、`Output(Pixel)`、`Output(Character)`、`Feature::BrowserOpen`、`Feature::AdditionalResult`，`key.rs` 已能解析 `browser_open_cost_per_request`、`cost_per_additional_result` | `crates/domain/src/usage/mod.rs`、`cost/{meter,apply,key}.rs` | Task 2 补来源。内嵌目录快照中两个 key 的条目数为 0，`output_cost_per_character` 4 条，`output_cost_per_pixel` 31 条，`input_cost_per_image` 99 条，`output_cost_per_video_token` 6 条（`crates/infra-catalog/data/model_prices_and_context_window.json`） |
| `Usage.service_tier` 字段存在（`ServiceTier::{Standard, Batch, Flex, Priority, Ultrafast, Balanced, Decisions}`），`CompatAdapter::usage` 不读响应顶层 `service_tier`，`chat::Response` 与 `chat::Chunk` 已有 `service_tier: Nullable<String>`，`responses::Response` 没有该类型化字段，顶层值落在 `extra` | `crates/domain/src/usage/mod.rs`、`adapter.rs`、`crates/protocol/src/{chat,responses}.rs` | Phase 0 终审 M3 的缺口，Task 3 关闭 |
| `Prices::free_requests() -> Option<&FreeRequests>` 与 `FreeRequests { count, period: FreePeriod::{Day, Month}, shared_group: Option<String> }` 已能从目录读出，但 `scripts/schema.sql` 没有 `free_quota_counters`，结算事务不扣减 | `crates/domain/src/cost/{price,lower}.rs`、`scripts/schema.sql` | Task 1、4。快照中 47 条 `search_free_requests` 全部带 `shared_group`，且全部是 Gemini 的 grounding 条目 |
| `Feature::TrainingToken` 与 `ServiceUnit::TrainingTokens` 存在，`BoundInputs.training_tokens_times_epochs` 存在，但 `key.rs` 没有 `training_cost_per_token` 的解析，覆盖价写入该字段名目前不会被识别 | `crates/domain/src/cost/{meter,bound,key}.rs` | Task 5 先核对再补 |
| `ProviderPorts` 只有 `chat`、`messages`、`responses`、`completions`、`embeddings`、`count_tokens`、`models` 七个端口加 `bound`，`Provider` trait 无凭证格式化方法，`ProductionCredentials` 按 provider 名分支，且只接受 `CredentialPayload::ApiKey` | `crates/ports/src/provider.rs`、`crates/server/src/providers.rs` | 20 多个原生适配器与非 api_key 凭证会让该分支无法扩展，Task 8 收敛 |
| `ResolvedCredentials` 只有 `Header`、`Query`、`AwsSigV4`、`GcpToken`、`AzureAd`、`None` | `crates/ports/src/provider.rs` | OCI 签名需要新增变体（Task 15） |
| `infra-cloud-auth` 有 `AwsAuth`、`AzureAuth`、`GcpAuth` 与单飞缓存 `TokenCache<T, E>`、`needs_refresh`，没有 client credentials、IBM IAM、GDCH、OCI、device flow | `crates/infra-cloud-auth/src/` | Task 14、15、16 |
| `CredentialKind` 的 16 个变体（含 `OauthDevice`、`OauthClientCredentials`、`IbmIam`、`OciApiKey`、`GdchServiceAccount`、`WorkloadIdentity`、`DatabricksOauth`）与 `credentials` 表的 CHECK 已在 P1 落地 | `crates/domain/src/credential.rs`、`scripts/schema.sql` | 类型与存储已有，缺运行时提供者 |
| `DeploymentParams` 已有 `extra_endpoints: BTreeSet<EndpointFamily>`、`params_remove`、`forward_headers`、`prompt_template`、`client_api_versions`、`provider: BTreeMap<String, String>`，`EndpointFamily` 已有 `Images`、`Audio`、`Moderations`、`Rerank`、`Ocr`、`Search`、`Video`、`Files`、`Batches`、`FineTuning` 等 | `crates/domain/src/router/policy.rs`、`usage/detail.rs` | 新 spec 端点以 `EndpointFamily` 对接，不新造枚举 |
| `catalog_provider_specs` 表与 `SpecSet::stored()` 已在 P3 落地；运行时追加 spec、证明表、`remote_model_info` 刷新都未实现 | `scripts/schema.sql`、`validate.rs` | Task 11、12 |
| 后台任务框架 `app::jobs::{Job, DynJob, Schedule, JobScheduler}`（`Schedule::{Every, Continuous, DailyAt}`） | `crates/app/src/jobs/{mod,scheduler}.rs` | Task 11（模型信息刷新）与 Task 16（令牌刷新）按此注册 |
| `infra-providers-openai`、`-google`、`-anthropic`、`-aws`、`-azure-ai` 的 `lib.rs` 仍只有文件头，P3 Part B 的 Task 34 至 38 与 P4 的 Task 21b 至 21e 尚未合入。`infra-providers-native` 只有 `ollama.rs` | 各 crate | **前置条件**：S 批（18 至 23）、E2（35）、F 批（36、37）依赖这些适配器代码合入，凭证只影响录制。未合入时这些批次顺延，不在本计划内重写它们 |
| P4 的端口与协议类型（`ImagesProvider`、`AudioProvider`、`ModerationsProvider`、`RerankProvider`、`OcrProvider`、`VideoProvider`、`FilesProvider`、`BatchesProvider`、`FineTuningProvider`、`VectorStoresProvider`、`RealtimeProvider`，以及 `protocol::{images, audio, moderations, rerank, ocr, files, ...}`）是 **P4 Task 2、3、4 的新增**，目前不存在，`ProviderPorts` 的对应字段名以 P4 Task 4 为准 | P4 计划 | 本计划的 Interfaces 对这些符号只写"按 P4 Task 4 的 trait 签名实现" |
| 测试支撑：`tests/test_suite/src/{live,replay,faults,fake_ollama,http_fixture}.rs`，`live::{mode, evaluate, skip_log, require}`、`TestMode::{Local, Release, Record}`、`FaultProxy`、`ReplayUpstream`、`xtask replay-import`、`replay-scan`（ADR-036 的 `fixtures/replay/<provider>/batches/<batch_id>/manifest.toml`） | `tests/test_suite/src/`、`xtask/src/replay.rs` | P5 沿用，不新建测试基础设施 |

**与设计的一处矛盾（需要设计方决定，见 OD-14）**：设计 §8.23.9 规定免费额度的扣减量在结算事务内由计数行决定，且 `free_quota_counters` 的锁排在 `budget_accounts` 之后（§8.2 锁顺序第 ④ 位），但结算金额是更新 `budget_accounts` 的输入，必须先知道扣减量。Task 4 的实现按推荐方案执行，设计方未裁定前该任务的事务部分不得合入。

## 验收策略

**三类证据，只有 R 类能让附录 A.1 的行变为"已验收"。**

| 类 | 证据 | 能证明 | 不能证明 |
|---|---|---|---|
| L | 本机请求捕获与类型化桩：`FaultProxy`（`CaptureThenReset`）与回环端口捕获本仓库发出的 URL、头、体与凭证注入；桩给定 usage 数字验证结算算术与控制流；已关闭端口验证连接失败与 `sent = false` | 请求构造、`base_url` 覆盖、凭证注入、错误分类的本仓库逻辑、cost_unbounded、`proven_zero` 声明、SSRF 拒绝、大小上限、结算算术 | 任何 provider 的真实线格式与真实计费 |
| D | 官方文档示例载荷夹具：从官方 API 参考页逐字复制的响应示例，文件头注明来源 URL 与核对日期（P4 Task 2 与 P3 E-T4-1 先例） | 响应解析与 usage 归一化对文档所写形态正确，错误体字段映射 | 文档与线上字节一致，流式分帧细节，未写入文档的行为 |
| R | 真实录制与回放，`LITELLM_TEST_MODE=release` 下回放通过，批次按 adr_010 与 P3 Task 33 的流程 | 线格式、流式聚合、provider 计费条款、usage 字段 | 无 |

**每个批次任务的三栏由"批次任务通用约定"给出**：L 类覆盖是通用用例与任务 Step 1 的测试名，D 类覆盖是 `<b>_doc_example_parses` 及其夹具来源，R 类欠账是 `e2e::p5_<b>_live::*`（缺凭证按 E-LIVE-1 skip 并写 `skipped.tsv`，行状态保持"实现中"）。**用例编写不得因缺凭证而省略，也不得用 L、D 类代替 R 类。**

**两层退出（OD-1，沿用 P3 D1）**：**核心退出** = 全部任务的 L、D 类用例通过且 `xtask deps`、clippy、sqlx 检查通过，A.1 各行仍为"实现中"，依赖 P5 端口的后续任务（P9 的 search 依赖 Task 17，OD-2）在核心退出后即可开工，其余阶段不等待 P5。D 类是否计入核心退出见 OD-9。**P5 退出** = 另加全部 R 类用例在 `LITELLM_TEST_MODE=release` 通过。用户尚未提供任何 provider 付费凭证，P5 退出当前不可达，如实保持"实现中"，登记为 live 欠账。

**补验分层与顺序（与 live-acceptance-register 的 G16 对齐，Task 44 把下表追加为 G18 至 G21，Task 45 执行录制）：**

| 层 | 内容 | 需要用户提供 | 与登记表的关系 | 补验顺序 |
|---|---|---|---|---|
| T0 | 自托管或无需密钥的服务，附录 B 标 T0 的 26 行（lm_studio、llamafile、xinference、hosted_vllm、vllm、docker_model_runner、lemonade、triton、petals、infinity、langgraph、langflow、a2a、ragflow、oobabooga、duckduckgo、searxng、milvus、mongodb、pg_vector、valkey、opensearch、litellm_proxy、openai_like、ollama、ollama_chat） | 本机安装对应开源服务。用户只决定过不安装 Ollama 与 Keycloak，其余是否安装未决，需要用户逐个确认 | 新增 G18，无费用 | 第 1 步。其中 litellm_proxy 可指向本仓库自己的网关，无需外部安装 |
| T1 | 单 API key 的 SaaS，附录 B 标 T1 的 147 行，含样板 provider 的剩余端点 | 每个 provider 一个专用密钥或专用项目，金额与免费额度待核实 | 沿用 G16 的凭证规则（专用凭证、关闭时间窗、录制钩子替换鉴权头） | 第 2 步，按批次顺序 C1 至 C6、D1 至 D4、E1、G1、G2、G4、G5、S1、S2、S6，先做 usage 与错误分支最丰富的批次 |
| T2 | 云账号：AWS、Azure、GCP、OCI、IBM、Snowflake、AgentCore，附录 B 标 T2 的 24 行 | 云账号与最小权限角色 | 与 G2 至 G4 同源（云凭证），新增 G19 | 第 3 步，批次 F1、F2、G3 中的 agentcore、G6 中的 s3_vectors、S3、S4、S5 |
| T3 | 订阅或企业 OAuth：chatgpt、github_copilot、databricks、databricks_agent、gigachat、sap、microsoft_365_copilot，共 7 行 | 订阅账号或企业租户，device flow 需要人工在浏览器确认 | 新增 G20，费用与可得性待核实 | 第 4 步 |
| 不实现 | 11 行（decisions 6、sandbox 2、cursor、pydantic_ai_agents、transcribe）由其他阶段承接 | 无 | 无 | 随承接阶段 |

分层依据只来自 A.1 的鉴权列与端点形态，不含任何价格或免费额度判断（待核实，登记表同口径）。每批录制的最小样本集：非流式成功、流式成功含 usage、认证失败、一个上游 4xx，其余由 adr_010 的 `N_min` 公式决定。

## 文件结构

```
/
├── scripts/schema.sql*                                   # Task 1（free_quota_counters、provider_spec_attestations、spend_events.free_units）
├── Cargo.toml*  Cargo.lock*  xtask/src/deps.rs*          # Task 6（tokenizers）、15（RSA）、38、40、41、43（新 crate）
├── config/litellm.example.toml*                          # Task 6（[tokenizers]）、11（[providers] spec_dirs、model_info_refresh）、16（[oauth]）
├── crates/
│   ├── domain/src/
│   │   ├── usage/{mod.rs*, service_tier.rs}              # Task 2、3
│   │   ├── cost/{apply.rs*, bound.rs*, key.rs*, free_quota.rs}   # Task 2、4、5
│   │   └── router/policy.rs*                             # Task 11（extra_endpoints 价格校验函数）
│   ├── ports/src/{provider.rs*, billing.rs*, search.rs, spec_attestation.rs}   # Task 4、8、12、15、17
│   ├── infra-tokenizer/src/{lib.rs*, hf.rs}              # Task 6
│   ├── infra-postgres/src/{billing/settle.rs*, spec_attestations.rs}   # Task 4、12
│   ├── infra-cloud-auth/src/{client_credentials.rs, ibm_iam.rs, gdch.rs, workload_identity.rs, oci.rs, device_flow.rs, lib.rs*}   # Task 14、15、16
│   ├── app/src/{providers/{mod.rs, aliases.rs, spec_loader.rs, attestation.rs}, jobs/{model_info_refresh.rs, oauth_refresh.rs}, billing/free_quota.rs}   # Task 4、11、12、13、16
│   ├── infra-providers-compat/src/{spec.rs*, validate.rs*, adapter.rs*, services.rs, quirks/mod.rs*, quirks/<provider>.rs}、specs/<id>.toml   # Task 9、10、11、24 至 33、18、19
│   ├── infra-providers-native/src/<provider>.rs          # Task 34、35、36、37
│   ├── infra-providers-{openai,azure-ai,aws,google,anthropic}/src/*   # Task 18 至 23、36、37、38、43
│   ├── infra-providers-{media,agents,search,vector}/src/<provider>.rs   # Task 38 至 43（新 crate）
│   └── server/src/providers.rs*                          # Task 8（装配与凭证分发），其余任务只经 Task 8 的加法式入口注册
├── tests/test_suite/
│   ├── fixtures/{provider_ledger.toml, doc_examples/<provider>/*.json, replay/<provider>/**}    # Task 7、各批
│   └── suite/{domain/{usage,cost}/p5_*.rs, infra_postgres/p5_*.rs, infra_providers/p5_<batch>.rs, infra_cloud_auth/p5_*.rs, app/providers/p5_*.rs, e2e/p5_*_live.rs}
```

（`*` = 修改已有文件。）

---

## Part A：共性能力

### Task 1: P5 DDL（§9，§6.4、§8.23.9、§7.4.6）

**Files:**
- Modify: `scripts/schema.sql`、`.sqlx/`（`xtask sqlx-prepare` 重新生成）
- Test: `tests/test_suite/suite/infra_postgres/p5_schema.rs`

**Interfaces:**
- Produces：`free_quota_counters(credential_id uuid NOT NULL REFERENCES credentials (id), shared_group text NOT NULL, period_start timestamptz NOT NULL, used bigint NOT NULL CHECK (used >= 0), PRIMARY KEY (credential_id, shared_group, period_start))`；`provider_spec_attestations(spec_id text NOT NULL, spec_hash bytea NOT NULL CHECK (octet_length(spec_hash) = 32), attested_by uuid NOT NULL REFERENCES users (id), contract_evidence jsonb NOT NULL, attested_at timestamptz NOT NULL DEFAULT now(), PRIMARY KEY (spec_id, spec_hash))`；`spend_events` 新增列 `free_units bigint NOT NULL DEFAULT 0 CHECK (free_units >= 0)`（设计 §8.23.9"被免除的单元在 UsageEvent 中记为 `free_units`"）。`shared_group` 的缺省取值是 OD-13，本任务不让该列可空，缺省时的键由 Task 4 的 domain 函数产生。

- [ ] **Step 1: 写失败测试**：`free_quota_counters_primary_key_rejects_duplicate_period`、`free_quota_used_cannot_be_negative`、`attestation_is_unique_per_spec_hash`（同 id 不同 hash 可并存，同 hash 重复被拒，改坏版本：主键只含 `spec_id` 必须失败）、`attestation_hash_must_be_32_bytes`、`spend_events_free_units_defaults_to_zero_and_rejects_negative`。
- [ ] **Step 2: 确认失败**：`cargo test --profile release-fast --test test_suite infra_postgres::p5_schema` 因表不存在而失败（红灯用 CP 的 test-suite 编译检查先确认测试文件可编译）。
- [ ] **Step 3: 改 `scripts/schema.sql`**，`xtask db-reset dev`，`xtask sqlx-prepare`。
- [ ] **Step 4: 过滤测试**同 Step 2，期望 PASS，并跑 `infra_postgres::schema` 过滤集确认 `schema_meta` hash 校验仍通过。
- [ ] **Step 5: 提交** `chore(db): add free quota counters, spec attestations and free_units for p5`。

### Task 2: Usage schema 扩展：字符、图片张数、像素、BrowserOpen、AdditionalResult、输出视频 token（§6.4 实现期回写 Phase 0 Task 17）

**Files:**
- Modify: `crates/domain/src/usage/mod.rs`（`ServiceUnit`）、`crates/domain/src/cost/{apply.rs, bound.rs}`
- Test: `tests/test_suite/suite/domain/usage/p5_service_units.rs`、`tests/test_suite/suite/domain/cost/p5_new_units.rs`

**Interfaces:**
- Consumes：`ServiceUnit`、`Usage.service: BTreeMap<ServiceUnit, Quantity>`、`apply::service_meter`（穷尽 match）、`Meter::{Input(InputUnit::Image), Output(OutputUnit::Pixel), Output(OutputUnit::Character), Output(OutputUnit::Token(TokenKind::Video)), Feature(Feature::BrowserOpen), Feature(Feature::AdditionalResult)}`、`cost::bound::BoundUnit`。
- Produces（**新增**）：`ServiceUnit::{TextCharsIn, TextCharsOut, ImageInCount, ImageOutPixels, BrowserOpens, AdditionalResults, VideoOutTokens}`。`service_meter` 映射：`TextCharsIn` 到 `Input(Character)`（与 `TtsCharacters` 同一 `Meter`，OD-4），`TextCharsOut` 到 `Output(Character)`，`ImageInCount` 到 `Input(Image)`，`ImageOutPixels` 到 `Output(Pixel)`，`BrowserOpens` 到 `Feature(BrowserOpen)`，`AdditionalResults` 到 `Feature(AdditionalResult)`，`VideoOutTokens` 到 `Output(Token(Video))`。`metered()` 对映射到同一 `Meter` 的 service 数量求和（`TtsCharacters` 与 `TextCharsIn` 不会同时非零，同时非零按新增的 `UsageError::AmbiguousMeter` 拒绝）。`BoundUnit` 为每个新单位补规则：`TextCharsIn` 取请求文本字符数精确，`ImageInCount` 取请求图片数，`ImageOutPixels` 取 `n × 宽 × 高`（`auto` 取模型最大尺寸，沿用 §6.4 `ImagePixels` 规则），`TextCharsOut`、`VideoOutTokens` 无规则时 `Unboundable { reason: "no_rule" }`，`BrowserOpens` 与 `AdditionalResults` 取请求声明的上限否则 `Unboundable`。BrowserOpen 与 AdditionalResult 的上游用量来源是 OD-5，本任务只落地计量单位与映射，不写任何适配器的填充。

- [ ] **Step 1: 写失败测试**：`service_units_round_trip_through_persisted_names`、`text_chars_in_and_tts_characters_map_to_the_same_meter`（改坏版本：映射到不同 meter 必须失败）、`both_char_units_nonzero_is_ambiguous`、`metered_sums_service_quantities_per_meter`、`new_service_units_price_without_price_missing_when_catalog_prices_them`（用内嵌目录快照里带 `output_cost_per_character`、`output_cost_per_pixel`、`input_cost_per_image`、`output_cost_per_video_token` 的真实条目各取一条，不断言金额，只断言 `price_missing` 为空且金额等于 `数量 × 该 meter 的 unit_price`）、`browser_open_and_additional_result_price_from_a_constructed_entry`（目录快照现有 0 条，用 `domain::cost::lower` 对一条按 `key.rs` 字段名构造的条目验证 `Feature::BrowserOpen` 与 `Feature::AdditionalResult` 有价时计价、无价时进入 `price_missing`）、`bound_rules_for_new_units_fail_closed_without_input`、`missing_price_for_a_nonzero_new_unit_is_listed_not_billed_as_zero`。
- [ ] **Step 2: CP 红灯**：`cargo check --profile release-fast -p litellm-test-suite --tests` 因变体不存在而失败。
- [ ] **Step 3: 实现变体、映射与 bound 规则**，所有穷尽 match 同步（`grep -rn "ServiceUnit::" crates` 的结果全部处理）。
- [ ] **Step 4: 过滤测试**：`cargo test --profile release-fast --test test_suite domain::usage::p5 domain::cost::p5_new_units`，再跑 P0 的 `domain::cost` 过滤集确认旧价格用例不变，期望 PASS。
- [ ] **Step 5: 提交** `feat(domain): add text character, image count, pixel and video token service units`。

### Task 3: `service_tier` 归一化与适配器填充点（Phase 0 终审 M3，§6.4）

**Files:**
- Create: `crates/domain/src/usage/service_tier.rs`
- Modify: `crates/domain/src/usage/mod.rs`（导出）、`crates/infra-providers-compat/src/adapter.rs`（`usage()` 之后设置 `Usage.service_tier`，非流式取响应顶层，流式取首个非空 chunk 的顶层）
- Test: `tests/test_suite/suite/domain/usage/p5_service_tier.rs`、`tests/test_suite/suite/infra_providers/p5_service_tier.rs`

**Interfaces:**
- Consumes：`chat::Response.service_tier`、`chat::Chunk.service_tier`（`Nullable<String>`，响应顶层字段）、`responses::Response.extra["service_tier"]`（Responses 响应没有类型化字段）、`Usage.service_tier`、`ServiceTier`。
- Produces（**新增**）：`domain::usage::service_tier::{from_wire(raw: &str) -> ServiceTier, TierReading { tier: ServiceTier, recognised: bool }, read(raw: Option<&str>) -> TierReading}`。映射按 OD-6 的推荐：`default` 与 `auto` 为 Standard，`flex` 为 Flex，`priority` 为 Priority，`scale` 为 Standard 且 `recognised = false`，未知值为 Standard 且 `recognised = false`，缺失为 Standard。适配器读取顶层值设置 `Usage.service_tier`，`recognised = false` 时记 WARN 日志（字段 `raw` 限长 32 并转义），**不读取 `usage` 对象内的 tier**。

- [ ] **Step 1: 写失败测试**：`default_and_auto_map_to_standard`、`flex_and_priority_map_to_their_tiers`、`scale_and_unknown_map_to_standard_and_are_flagged`、`absent_tier_is_standard`、`tier_is_read_from_the_response_top_level_not_usage`（响应体 `usage` 内放 `service_tier: "priority"`、顶层 `default`，期望 Standard，改坏版本：读 usage 内必须失败）、`stream_takes_the_first_non_null_chunk_tier`、`request_priority_with_response_default_bills_standard_and_logs`（请求带 `service_tier: priority` 而响应顶层 `default`，按响应计价，WARN 一次）、`price_selects_the_tier_rate_when_catalog_has_one`（目录条目有 `_priority` 价时 `CostBreakdown` 取该价，无则 `price_tier_fallback` 记录）。夹具响应取自官方 API 参考示例（文件头注明来源）。
- [ ] **Step 2: CP 红灯。**
- [ ] **Step 3: 实现 `service_tier` 模块与适配器设置。**
- [ ] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite p5_service_tier`，期望 PASS。
- [ ] **Step 5: 提交** `feat(usage): normalize the response-level service tier into usage`。

### Task 4: 免费额度：计数、结算内扣减与 `free_units`（§6.4 `search_free_requests`、§8.23.9、§8.2 锁顺序，OD-13、OD-14）

**Files:**
- Create: `crates/domain/src/cost/free_quota.rs`、`crates/app/src/billing/free_quota.rs`
- Modify: `crates/domain/src/cost/mod.rs`、`crates/ports/src/billing.rs`（`SettleItem` 增加 `free_quota: Option<FreeQuotaClaim>`）、`crates/infra-postgres/src/billing/settle.rs`、`crates/app/src/billing/mod.rs`
- Test: `tests/test_suite/suite/domain/cost/p5_free_quota.rs`、`tests/test_suite/suite/infra_postgres/p5_free_quota.rs`、`tests/test_suite/suite/app/billing/p5_free_quota.rs`

**Interfaces:**
- Consumes：`Prices::free_requests() -> Option<&FreeRequests>`、`CostBreakdown { total, lines, price_missing, .. }`、`CostLine { meter, quantity, unit_price, amount }`、`Meter::WebSearch(SearchTier)`、`SettleItem`、`SettlementBatch`、`settle::settle`（`infra-postgres/src/billing/settle.rs`）。
- Produces（**新增**）：`domain::cost::free_quota::{freed_units(allowance: u64, units: u64, total_after: u64) -> u64, period_start(period: FreePeriod, at: jiff::Timestamp) -> jiff::Timestamp, group_key(free: &FreeRequests, model: &str) -> String, FreeQuotaClaim { credential: CredentialId, group: String, period_start: jiff::Timestamp, allowance: u64, units: u64 }, discount(breakdown: CostBreakdown, freed: u64, meter: &Meter) -> Result<CostBreakdown, CostError>}`。`freed_units` 逐字对等设计公式 `max(0, min(units, allowance - (total_after - units)))`（用饱和算术）。`period_start` 取 UTC 日或月的起点。`group_key` 在 `shared_group` 缺省时取目录模型 id（OD-13 的推荐）。`discount` 把指定 meter 的行的 `quantity` 与 `amount` 按 `freed` 个单位扣减，`total` 同步，不改 `price_missing`。`SettleItem.free_quota: Option<FreeQuotaClaim>`（默认 `None`，全部既有构造点补 `free_quota: None`，`grep -rn "SettleItem {" crates tests` 作完成门禁）。`app::billing::free_quota::claim_for(prices: &Prices, usage: &Usage, credential: Option<CredentialId>, model: &str, at: jiff::Timestamp) -> Option<FreeQuotaClaim>`：目录条目无 `search_free_requests`、`credential` 为 `None`（BYOK 请求级凭证，OD-13 推荐不给折扣）、缓存命中、或 `server_tool_calls` 中无 web search 时返回 `None`，单位数按 `web_search_billing_unit` 取查询数或 1（`WebSearchUnit`，沿用 `Billed::ServerTool` 的规则）。事务：`settle` 在含 claim 的 item 上 `INSERT … ON CONFLICT DO NOTHING` 再 `SELECT … FOR UPDATE` 计数行，`UPDATE used = used + units RETURNING used` 得 `total_after`，以 `freed_units` 得扣减量，`discount` 后的金额写入 `spend_events.cost`，`free_units` 写入新列，预算账户用扣减后的金额。事务内锁顺序按 OD-14 的推荐为 `free_quota_counters`（按主键排序）先于 `budget_accounts`，设计方裁定前该部分不得合入，裁定回写 §8.2 与 §8.23.9。上界不扣减免费额度：准入路径不读计数表。

- [ ] **Step 1: 写失败测试**：`freed_units_matches_the_documented_formula`（表驱动，含 `total_after <= units`、`allowance` 已耗尽、`allowance` 恰好跨过的边界，改坏版本：用 `total_after` 代替 `total_after - units` 必须失败）、`period_start_is_utc_day_and_month_start`、`group_key_falls_back_to_the_model_id_when_shared_group_is_absent`、`claim_is_none_for_byok_cache_hit_and_entries_without_free_requests`、`discount_reduces_quantity_amount_and_total_consistently`、`free_quota_does_not_change_the_upper_bound`（准入上界与有无计数行无关）、`free_units_are_never_deducted_twice_for_one_operation`（同一 operation 重复结算，`used` 只增一次，改坏版本：幂等检查放在扣减之后必须失败）、`concurrent_settlements_never_free_more_than_the_allowance`（真实 PG，N 个并发 operation 共享一个计数行，`sum(free_units)` 不超过 `allowance`，改坏版本：不锁行必须失败）、`period_rollover_starts_a_new_counter_row`、`spend_event_records_free_units_and_discounted_cost`、`no_deadlock_between_a_claim_settlement_and_a_plain_settlement_on_the_same_budget_account`（并发 200 轮）。夹具价格取内嵌目录快照中带 `search_free_requests` 的真实条目，不断言金额字面量。
- [ ] **Step 2: CP 红灯。**
- [ ] **Step 3: 实现 domain 函数、`claim_for`、`SettleItem` 字段与事务**，`xtask sqlx-prepare`。
- [ ] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite p5_free_quota`，再跑 P2 的 `app::billing` 与 `infra_postgres::billing` 过滤集确认无回归，期望 PASS。
- [ ] **Step 5: 提交** `feat(billing): count search free quota in the settlement transaction`。

### Task 5: fine-tuning 训练覆盖价 `training_cost_per_token`（§6.4，§8.18.3 D 表）

**Files:**
- Modify: `crates/domain/src/cost/key.rs`（覆盖价字段名解析）、`crates/domain/src/cost/lower.rs`（仅在核对确认需要时）
- Test: `tests/test_suite/suite/domain/cost/p5_training_override.rs`、`tests/test_suite/suite/app/p5_training_override.rs`

**Interfaces:**
- Consumes：`Feature::TrainingToken`、`ServiceUnit::TrainingTokens`、`BoundUnit::TrainingTokens` 与 `BoundInputs.training_tokens_times_epochs`、`PriceKey::parse`、P2 的 `price_override_versions`、P4 Task 19 的 `FineTuningEndpoint`（上界 `训练文件 token 上界 × n_epochs`，缺覆盖价时 `Unboundable`，P4 Task 19 已写该行为，本任务不重复端点逻辑）。
- Produces：**Step 1 先核对**：`PriceKey::parse` 与 `lower` 对覆盖价内容里的 `training_cost_per_token` 键是否识别（代码核对：`key.rs` 与 `lower.rs` 目前没有该字段名，只有 `Feature::TrainingToken` 与 `ServiceUnit::TrainingTokens`）。未识别则在 `key.rs` 的 meter 表加 `"training_cost_per_token" => Meter::Feature(Feature::TrainingToken)`，且该键只在覆盖价内容中有效：目录快照里出现该键视为"未识别"（保持设计"目录无此字段"），不进入目录价格。

- [ ] **Step 1: 写失败测试**：`override_content_with_training_cost_per_token_prices_training_tokens`、`catalog_entry_with_training_cost_per_token_is_reported_unrecognised`（改坏版本：目录也接受必须失败）、`training_tokens_without_override_land_in_price_missing`、`override_revision_change_does_not_reprice_an_admitted_operation`（路线图 Review Focus：准入后修改覆盖价不影响已准入 operation）、`fine_tuning_without_override_price_is_unboundable`（经 P4 Task 19 的 `FineTuningEndpoint` 与桩，硬预算下 402 `cost_unbounded`，与 `budget_exceeded` code 不同）。
- [ ] **Step 2: CP 红灯。**
- [ ] **Step 3: 实现键解析**（核对结论写入提交正文）。
- [ ] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite p5_training_override`，期望 PASS。
- [ ] **Step 5: 提交** `feat(cost): recognise the training token override price`。

### Task 6: HF tokenizer 与 provider 到 tokenizer 的生产映射（E-T23-1，D33，OD-7）

**Files:**
- Create: `crates/infra-tokenizer/src/hf.rs`
- Modify: `crates/infra-tokenizer/{Cargo.toml, src/lib.rs}`、根 `Cargo.toml`（`tokenizers` 依赖）、`crates/server/src/startup.rs`（`SpecSet::builtin(&[])` 与 `fn tokenizers()` 改为同一来源）、`config/litellm.example.toml`（`[tokenizers]`）、`crates/server/src/config.rs`
- Test: `tests/test_suite/suite/infra_tokenizer/p5_hf.rs`、`tests/test_suite/suite/server/p5_tokenizer_wiring.rs`；夹具 `tests/test_suite/fixtures/tokenizer/hf/<name>/{texts.jsonl, SOURCE.md}`

**Interfaces:**
- Consumes：`ports::tokenizer::{Tokenizer, TokenizerError}`、`TiktokenTokenizer`、`Encoding`、`Capabilities.tokenizer: Option<&'static str>`、`validate(.., tokenizers: &[&'static str], ..)`、`startup.rs` 的 `Tokenizers = BTreeMap<&'static str, Arc<dyn Tokenizer>>`。
- Produces（**新增**）：`infra_tokenizer::hf::{HfTokenizer, HF_TOKENIZERS: &[HfPin]}`，`HfPin { name: &'static str, sha256: &'static str, file: &'static str }`；`HfTokenizer::load(pin: &HfPin, dir: &Path) -> Result<HfTokenizer, TokenizerError>` 读取 `<dir>/<file>`，核对 sha256 等于 `pin.sha256`，不符失败关闭；`impl Tokenizer for HfTokenizer`（`count` 对特殊 token 拼写按普通文本计数，与 tiktoken 实现一致）。`infra_tokenizer::builtin_names() -> Vec<&'static str>` 是 spec 校验与启动装载的**唯一**名单来源（tiktoken 两个加上已钉的 HF 名），`startup.rs` 把它传给 `SpecSet::builtin`，删除 `&[]`。`[tokenizers] dir`（tokenizer.json 所在目录，不编译进二进制，OD-7 推荐）缺文件时按名单项失败：引用该名的 spec 所在 deployment 为 `Unboundable` 并 ERROR，而不是回落到 o200k。首批 `HF_TOKENIZERS` 的内容由 Step 1 核对决定（候选是 A.1 中其模型发布方公开 tokenizer 的家族，每一项需要钉 sha256 与来源），**核对不到可验证 golden 的 provider 不钉**，维持 `context_window`。

- [ ] **Step 1: 核对并写失败测试**：先确定首批钉哪些 tokenizer（来源页、许可、sha256 与 golden 的生成工具写入 `SOURCE.md`，golden 由一次性外部工具产生，工具名与版本入档，不入仓），再写 `hf_count_matches_the_golden_file`（每个钉住的 tokenizer 一个 `texts.jsonl`，断言 `count == tokens`，输入覆盖中英文、emoji、特殊 token 拼写、空串、超长串）、`hf_load_rejects_a_file_with_the_wrong_sha256`（改坏版本：不核对必须失败）、`hf_load_missing_file_fails_closed_not_to_o200k`、`builtin_names_is_the_single_source_for_spec_validation_and_startup`、`production_spec_naming_a_pinned_tokenizer_validates`（用测试内 spec 片段，`tokenizer:<name>` 在生产构造路径下通过，改坏版本：`SpecSet::builtin(&[])` 必须失败）、`capabilities_tokenizer_is_some_for_a_spec_that_names_one`、`special_token_spelling_counts_as_ordinary_text`。
- [ ] **Step 2: CP 红灯。**
- [ ] **Step 3: 实现 `hf.rs`、`builtin_names`、`startup.rs` 与配置接线**。
- [ ] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite infra_tokenizer server::p5_tokenizer_wiring`，期望 PASS。
- [ ] **Step 5: 提交** `feat(tokenizer): add pinned hf tokenizers and wire spec tokenizer names in production`。

### Task 7: provider 台账与一致性门禁（附录 A.1 的机器可检查副本）

**Files:**
- Create: `tests/test_suite/fixtures/provider_ledger.toml`、`tests/test_suite/suite/app/providers/p5_ledger.rs`
- Modify: `tests/test_suite/suite/app/mod.rs`（加 `mod providers;`，共享文件）
- Test: 同上

**Interfaces:**
- Produces：`provider_ledger.toml` 的 215 行，每行 `{ id, family, mode = "spec"|"spec_quirks"|"native"|"cloud"|"media"|"p3_sample"|"deferred", task, tier, status = "not_started"|"implemented"|"n/a", deferred_to = "" }`，内容与本计划附录 B 逐行一致（Step 3 由附录 B 转写，`id` 集合必须等于设计 A.1 的 215 个 id）。门禁测试读取该文件，与运行时注册结果比对。

- [ ] **Step 1: 写失败测试**：`ledger_ids_are_unique_and_total_215`、`every_registered_builtin_spec_id_is_in_the_ledger_as_implemented`（遍历 `SpecSet::builtin` 的 id 与 aliases，缺一或多一都失败，改坏版本：注册表多一个 spec 不进台账必须失败）、`every_implemented_ledger_row_has_a_registered_adapter_or_spec`、`deferred_rows_name_the_owning_phase`、`ledger_tier_is_one_of_t0_to_t3_or_dash`。别名行的解析用例 `alias_rows_resolve_through_the_alias_table` 在 Task 13 才加入，Task 7 不含。
- [ ] **Step 2: CP 红灯。**
- [ ] **Step 3: 转写台账**（初始除 P3 样板 15 行与 deferred 11 行外全部 `not_started`），每个批次任务的 Step 把本批行改为 `implemented`。
- [ ] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite app::providers::p5_ledger`，期望 PASS。
- [ ] **Step 5: 提交** `test(providers): add the provider ledger and its consistency gate`。

### Task 8: provider 装配与凭证分发的单一入口（§7.2，§8.13，P3 Task 26 `providers.rs`）

**Files:**
- Modify: `crates/ports/src/provider.rs`、`crates/server/src/providers.rs`
- Create: `crates/app/src/providers/mod.rs`
- Test: `tests/test_suite/suite/app/providers/p5_assembly.rs`、`tests/test_suite/suite/server/p5_credentials.rs`

**Interfaces:**
- Consumes：`ProviderRegistry::new`、`ProviderPorts`、`Provider`、`ResolvedCredentials`、`ProductionCredentials`（现按 provider 名分支，只接受 `CredentialPayload::ApiKey`）、`CredentialKind`、`CredentialRow`。
- Produces（**新增**）：`Provider::credentials_for(&self, d: &DeploymentView<'_>, key: &SecretValue) -> Option<ResolvedCredentials>`（默认 `None`，api_key 型适配器覆盖，`CompatAdapter` 把现有 `credentials_for(Option<SpecProtocol>, &SecretValue)` 并入，`OllamaAdapter` 同），`ports::provider::CredentialSource`（trait，`fn resolve<'a>(&'a self, row: &'a CredentialRow, d: &'a DeploymentRow) -> BoxFuture<'a, Result<ResolvedCredentials, CredentialError>>`，`CredentialError` 不含秘密，`Debug` 手写），`server::providers::CredentialSources`（`CredentialKind` 到 `Arc<dyn CredentialSource>` 的映射，`ProductionCredentials` 按 `CredentialKind` 分发而不是按 provider 名，api_key 走 `Provider::credentials_for`）。`providers::build` 改为接收一个 `Vec<ProviderPorts>` 与 `CredentialSources`，**各族 crate 暴露自己的装配函数**（`infra_providers_compat::all(deps, specs) -> Result<Vec<ProviderPorts>, UnregisteredQuirk>`、`infra_providers_native::all(deps) -> Vec<ProviderPorts>` 等），后续批次只在各自 crate 的装配函数里加一行，`server/src/providers.rs` 不再随 provider 增长（P4 并行性说明的"共享文件"冲突由此消除）。凭证源按 `credential_kind` 决定：未配置源的 kind 返回 `AppError::Internal("the credential kind is not served by this provider")` 并 ERROR，与现行为一致。

- [ ] **Step 1: 写失败测试**：`api_key_credentials_resolve_through_provider_credentials_for`（行为与现状相同，改坏版本：仍按 provider 名分支必须失败）、`unconfigured_credential_kind_is_refused_without_leaking_the_payload`、`a_second_native_adapter_registers_without_touching_server_providers`（测试内最小适配器经 `native::all` 之外的装配入口注册，`ProviderRegistry` 能路由到它）、`credential_error_debug_and_display_carry_no_secret`、`registry_rejects_mixed_ports_across_family_crates`（沿用 P3 `RegistryError::MixedPorts`）。
- [ ] **Step 2: CP 红灯。**
- [ ] **Step 3: 实现 trait 方法、`CredentialSource`、`CredentialSources` 与各 crate 装配函数**，迁移 `OllamaAdapter` 与 `CompatAdapter` 的凭证格式化，删除 `ProductionCredentials` 中的 `adapters` 与 `ollama` 字段及 `serves`/`format` 的名称分支。
- [ ] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite p5_assembly p5_credentials`，另跑 `cargo build --profile release-fast -p litellm-server` 一次并跑 P3 的 `server::p3_wiring` 过滤集确认启动与凭证行为不变，期望 PASS。
- [ ] **Step 5: 提交** `refactor(providers): dispatch credentials by kind and register adapters per family crate`。

### Task 9: spec 引擎一：Call 形态服务（images、audio、rerank、moderations、OCR）（§7.4.2，§8.18.3 A 表，P4 Task 2、4）

**Files:**
- Create: `crates/infra-providers-compat/src/services.rs`
- Modify: `crates/infra-providers-compat/src/{spec.rs, validate.rs, adapter.rs, bound.rs}`
- Test: `tests/test_suite/suite/infra_providers/p5_services.rs`

**Interfaces:**
- Consumes：P4 Task 4 的端口 trait（`ImagesProvider::{generate, edit, variation}`、`AudioProvider::{transcribe, speech}`、`ModerationsProvider`、`RerankProvider`、`OcrProvider`，按其签名实现），P4 Task 2 的 `protocol::{images, audio, moderations, rerank, ocr}` 类型，`EndpointPaths`（已有 `image_generations`、`audio_transcriptions`、`audio_speech`、`rerank`）。
- Produces（**新增**）：`spec::SpecService`（`ImagesGenerate`、`ImagesEdit`、`AudioTranscription`、`AudioSpeech`、`Rerank`、`Moderations`、`Ocr`，`fn family(self) -> EndpointFamily`、`fn name(self) -> &'static str`）与 `ProviderSpec.services: BTreeMap<SpecService, ServiceSpec>`（TOML `[services.<name>]`，`schema_version` 保持 1，加法）；`EndpointPaths` 增 `image_edits`、`moderations`、`ocr`（可选）；`ServiceSpec { stream: bool, units: ServiceUnits, native: Option<String> }`，`native` 指向编译期注册的服务实现（`services::SERVICE_IMPLS: phf::Map<&'static str, &'static dyn ServiceImpl>`，`ServiceImpl` 按 P4 Task 4 的对应端口 trait 构造请求并解析响应），用于线格式不是 OpenAI 形的服务（设计 §7.3.2 "mistral 的 OCR 由同 crate 的 OCR port 实现"），`native` 为空时走通用 OpenAI 形实现。`ServiceUnits` 声明该服务的计量来源（`rerank = "search_units" | "queries" | "tokens"`，图片 `"count" | "pixels" | "tokens"`，音频 `"seconds" | "tokens"`，OCR `"pages"`，来源取自响应字段或请求）。`validate` 增规则：服务声明必须在 `endpoint.paths` 或默认路径可解，`units` 必须对应已注册的 `ServiceUnit`，`[cost_bound]` 对每个声明的服务可求值（沿用规则 8），无证据的服务按 `Unboundable`。`CompatAdapter::ports()` 为 spec 声明的服务填 `ProviderPorts` 的对应端口，其余端口为 `None`。`SpecCostBound` 对服务按 §6.4 的 CostBound 规则表求值（图片 `n × 档位`、音频容器头时长、rerank `ceil(documents / 100)`、OCR `pages`），规则的实现复用 domain 函数，不在 compat 内重写。multipart 请求体经 P4 Task 13 的流式层，适配器不整体缓冲文件。

- [ ] **Step 1: 写失败测试**：`spec_with_a_rerank_service_exposes_only_the_rerank_port`（改坏版本：多开其他端口必须失败）、`service_without_a_resolvable_path_is_rejected`、`service_units_must_name_a_registered_service_unit`、`rerank_request_is_built_with_declared_path_and_auth`（`FaultProxy` 捕获）、`rerank_billed_units_not_double_counted`（响应同时有 `billed_units.search_units` 与 `tokens` 时只计 search units，重复帧不重复计）、`images_generate_bound_uses_declared_units`、`audio_transcription_streams_multipart_without_buffering`（超过缓冲阈值的文件，内存峰值有界，改坏版本：整体缓冲必须失败）、`ocr_pages_exact_when_given`、`service_response_size_is_capped`（`MAX_RESPONSE_BYTES`，超限按 malformed 失败且不泄露体）、`service_without_evidence_is_unboundable_under_hard_budget`、`unsupported_service_on_a_deployment_is_filtered_by_capability`。D 类夹具取官方 API 参考示例（文件头注明来源 URL 与核对日期）。
- [ ] **Step 2: CP 红灯。**
- [ ] **Step 3: 实现 `SpecService`、spec 字段、校验、端口实现与 bound。**
- [ ] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite infra_providers::p5_services`，再跑 P3 的 `infra_providers::spec` 与 `infra_providers::compat` 过滤集确认 6 份内置 spec 的 `spec_hash` 不变（`schema_version` 与既有字段未改），期望 PASS。
- [ ] **Step 5: 提交** `feat(compat): declare call-shape services in provider specs`。

### Task 10: spec 引擎二：files 与 video 服务（§8.18.3 C、D 表，P4 Task 12、13、16、19）

**Files:**
- Modify: `crates/infra-providers-compat/src/{spec.rs, validate.rs, services.rs}`
- Test: `tests/test_suite/suite/infra_providers/p5_resource_services.rs`

**Interfaces:**
- Consumes：Task 9 的 `SpecService`，P4 Task 4 的 `FilesProvider`（`create_on/get_on/update_on/delete_on`）与 `VideoProvider`（`submit/poll/cancel/finalize`），P4 Task 4b 的 `DeploymentParams.failed_job_billing`。
- Produces：`SpecService::{Files, VideoCreate}`，`ServiceSpec` 增 `status_map`（provider 状态字面量到 `AsyncJobState` 的映射，未知字面量按 provider 原样保留且视为未终态，不改写，对齐 §8.18.3 evals 行"网关不改写"）与 `content_path`（video 内容下载路径）。`CompatAdapter::ports()` 为声明 `files` 或 `video` 的 spec 填 `FilesProvider` 与 `VideoProvider`。`provider_resource_id` 与 `provider_job_ref` 沿用 P4 的 `SecretValue` 纪律。

- [ ] **Step 1: 写失败测试**：`files_create_streams_multipart_with_boundary_and_purpose`（`FaultProxy` 捕获）、`files_content_download_streams_without_buffering`、`video_submit_poll_and_content_build_declared_requests`、`unknown_status_literal_is_kept_and_not_terminal`（改坏版本：未知字面量映射为失败必须失败）、`delete_404_is_reported_as_already_deleted`、`resource_ids_never_appear_in_debug_or_logs`、`files_and_video_ports_absent_unless_declared`。
- [ ] **Step 2: CP 红灯。**
- [ ] **Step 3: 实现。**
- [ ] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite p5_resource_services`，期望 PASS。
- [ ] **Step 5: 提交** `feat(compat): declare file and video services in provider specs`。

### Task 11: spec 引擎三：模型信息刷新、`extra_endpoints` 价格校验与 URL 安全（§7.3.3、§8.16 "上游模型信息刷新"，P3 D35）

**Files:**
- Create: `crates/app/src/jobs/model_info_refresh.rs`
- Modify: `crates/infra-providers-compat/src/{spec.rs, validate.rs, adapter.rs}`、`crates/domain/src/router/policy.rs`、`crates/app/src/jobs/mod.rs`
- Test: `tests/test_suite/suite/infra_providers/p5_model_info.rs`、`tests/test_suite/suite/domain/router/p5_extra_endpoints.rs`、`tests/test_suite/suite/app/jobs/p5_model_info_refresh.rs`

**Interfaces:**
- Consumes：`ModelListingProvider::list_models`、`ModelListingKind::{OpenaiModels, None}`、`DeploymentParams.extra_endpoints`、`PriceLookup`、`UrlPolicy`、`Transport::new`、`app::jobs::{Job, Schedule::Every}`。
- Produces（**新增**）：spec `[model_listing] remote_model_info = true`（只声明该项的 compat deployment 参与刷新），`ModelListingSpec.remote_model_info: bool`；每实例本地循环（不选主，沿用 §8.16 "每实例"约定）每 300 秒刷新，结果进入实例内缓存，不写库，`disable_model_info_refresh` 对应引导配置键 `[providers] model_info_refresh = true|false`。`domain::router::policy::check_extra_endpoints(params: &DeploymentParams, priced: &dyn Fn(EndpointFamily) -> bool) -> Result<(), PolicyError>`：`extra_endpoints` 中每个端点必须有对应计费单元的价格（目录或覆盖价）才通过，否则 `PolicyError::ExtraEndpointUnpriced(EndpointFamily)`（设计 §7.3.3，写入 API 在 P10 调用该函数）。运行时的 deployment 路由对 `extra_endpoints` 按 `UrlPolicy` 与凭证 origin 绑定执行，不新增放行。

- [ ] **Step 1: 写失败测试**：`only_deployments_declaring_remote_model_info_are_refreshed`（改坏版本：全部刷新必须失败）、`refresh_failure_keeps_the_previous_cache_and_logs`、`refresh_cache_is_never_written_to_the_database`、`refresh_request_goes_through_url_policy`（目标是内网地址时拒绝）、`extra_endpoint_without_price_is_rejected`、`extra_endpoint_requires_price_and_url_policy`（有价也不绕过 `UrlPolicy`）、`extra_endpoint_priced_by_override_is_accepted`、`refresh_job_is_per_instance_not_leader_only`。
- [ ] **Step 2: CP 红灯。**
- [ ] **Step 3: 实现，`xtask sqlx-prepare`（若有查询变更）。**
- [ ] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite p5_model_info p5_extra_endpoints`，期望 PASS。
- [ ] **Step 5: 提交** `feat(providers): refresh remote model info and price-check extra endpoints`。

### Task 12: 运行时追加 spec 与 `unverified`/`attested` 信任（§7.4.6，ADR-032，OD-8）

**Files:**
- Create: `crates/app/src/providers/{spec_loader.rs, attestation.rs}`、`crates/ports/src/spec_attestation.rs`、`crates/infra-postgres/src/spec_attestations.rs`
- Modify: `crates/infra-providers-compat/src/{spec.rs, validate.rs}`（`Trust` 取值与追加限制）、`crates/server/src/{config.rs, startup.rs}`（`providers.spec_dirs`）
- Test: `tests/test_suite/suite/app/providers/p5_spec_loader.rs`、`tests/test_suite/suite/infra_postgres/p5_spec_attestations.rs`

**Interfaces:**
- Consumes：`validate`、`KnownIds`、`Trust::{Builtin, Unverified, Attested}`、`SpecSet`、`provider_spec_attestations`（Task 1）、`audit_log` 表（P4 新增的 `AuditSink` 已合入时经它写入，否则由 `SpecAttestationRepo::attest` 在同事务写一行审计）。
- Produces（**新增**）：`ports::spec_attestation::SpecAttestationRepo`（`attest(spec_id, spec_hash, by, evidence) -> Result<()>`、`is_attested(spec_id, spec_hash) -> Result<bool>`）；`app::providers::spec_loader::{SpecDirs, LoadedSpecs, load(dirs: &[PathBuf], known: &KnownIds, tokenizers: &[&'static str], quirks: &QuirkRegistry, attested: &dyn Fn(&str, &[u8; 32]) -> bool) -> LoadReport}`，启动与文件变更时加载，单文件校验失败只拒绝该文件并告警，保留该 id 的上一个有效版本（last-good）。追加 spec 的限制在 `validate` 的追加模式里强制：`trust` 只能是 `unverified` 或 `attested`，不得声明 `allow_private_network`，不得引用钩子（`family = compat_config`），不得遮蔽内置 id 或别名；`unverified` 的 `output_cap_enforced` 一律按 `false`，`proven_zero_5xx` 必须为空；`attested` 仅当 `is_attested(spec_id, spec_hash)` 为真，spec 内容变化即 hash 变化，证明自动失效回到 `unverified`。违约处理：超出契约的上游用量（实际输出大于下发上限）照 §8.2 如实记账、告警、暂停该 deployment 的硬预算准入并把证明标记"违约待复核"（`SpecAttestationRepo::flag_breach`，**新增**）。引用失效：deployment 引用的 spec 被删除或校验失败且无 last-good 时该 deployment 置 disabled 并告警。**管理 API `POST /admin/v1/provider-specs/{id}/attestations` 归 P10**（OD-8），本任务只交付 repo、领域规则与加载器。

- [ ] **Step 1: 写失败测试**：`appended_spec_cannot_shadow_a_builtin_id_or_alias`、`appended_spec_cannot_reference_a_quirk_hook`、`appended_spec_cannot_allow_private_network`、`unverified_spec_is_unboundable_under_hard_budget`（改坏版本：信任声明里的 `output_cap_enforced` 必须失败）、`unverified_spec_cannot_declare_proven_zero_5xx`、`attestation_binds_to_the_exact_spec_hash`、`editing_an_attested_spec_drops_the_attestation`、`one_invalid_file_does_not_affect_others_and_keeps_last_good`、`removed_spec_disables_deployments_that_reference_it`、`contract_overage_pauses_hard_budget_admission_and_flags_the_attestation`、`spec_dirs_load_failure_never_logs_file_contents`。
- [ ] **Step 2: CP 红灯。**
- [ ] **Step 3: 实现，`xtask sqlx-prepare`。**
- [ ] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite p5_spec_loader p5_spec_attestations`，期望 PASS。
- [ ] **Step 5: 提交** `feat(providers): load runtime appended specs with unverified and attested trust`。

### Task 13: provider 别名表与变体选择（§7.3.4）

**Files:**
- Create: `crates/app/src/providers/aliases.rs`
- Modify: `crates/ports/src/provider.rs`（`ProviderRegistry::resolve`）、`tests/test_suite/suite/app/providers/p5_ledger.rs`（启用 `alias_rows_resolve_through_the_alias_table`）
- Test: `tests/test_suite/suite/app/providers/p5_aliases.rs`

**Interfaces:**
- Consumes：`ProviderSpec.aliases`、`KnownIds`、`ProviderRegistry::get`、`DeploymentRow.protocol`（变体表达为 deployment 的 `protocol` 字段）。
- Produces（**新增**）：`ProviderRegistry::resolve(&self, name: &str) -> Option<&ProviderPorts>`（先按 id，再按别名表），`app::providers::aliases::{AliasTable, AliasTable::from_adapters(..)}`，别名只存在于该表（管理 API 输入与 `/v1/models` 展示使用，P10 调用），不产生第二个适配器。附录 B 的别名与变体行（ai21_chat、nano-gpt、veniceai、custom_openai、aiohttp_openai 等）的验收内容是"该变体路由在父适配器中可用"。别名与内置 id、别名之间的冲突在加载时拒绝（沿用 `KnownIds`）。

- [ ] **Step 1: 写失败测试**：`alias_resolves_to_the_parent_adapter`、`alias_never_creates_a_second_registry_entry`（改坏版本：为别名再注册一个适配器必须失败）、`alias_colliding_with_an_id_is_rejected`、`variant_protocol_selects_the_parent_native_protocol`（例如 cohere_chat 选 cohere 适配器的 chat 协议）、`unknown_name_resolves_to_none`。
- [ ] **Step 2: CP 红灯。**
- [ ] **Step 3: 实现。**
- [ ] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite p5_aliases p5_ledger`，期望 PASS。
- [ ] **Step 5: 提交** `feat(providers): add the provider alias table and variant resolution`。

### Task 14: 凭证提供者一：`oauth_client_credentials`、`ibm_iam`、`gdch_service_account`、`workload_identity`（§7.3.5）

**Files:**
- Create: `crates/infra-cloud-auth/src/{client_credentials.rs, ibm_iam.rs, gdch.rs, workload_identity.rs}`
- Modify: `crates/infra-cloud-auth/src/lib.rs`、`crates/server/src/providers.rs`（`CredentialSources` 注册，经 Task 8 的入口）
- Test: `tests/test_suite/suite/infra_cloud_auth/p5_token_providers.rs`

**Interfaces:**
- Consumes：`TokenCache<T, E>`、`Fetched<T>`、`needs_refresh`、`CloudAuthError`、Task 8 的 `CredentialSource`、`CredentialPayload` 对应变体、`litellm-infra-http` 的出站客户端与 `UrlPolicy`。
- Produces（**新增**）：`ClientCredentialsAuth::new(token_url, client_id, client_secret, scope) -> Result<..>` 与 `token() -> Result<SecretValue, CloudAuthError>`（sap、gigachat、databricks M2M、microsoft_365_copilot 用），`IbmIamAuth`（API key 换 Bearer，端点固定为 IBM IAM 的 token 端点，不接受租户指定的主机），`GdchAuth`（服务账号 JSON 与 audience 换令牌），`WorkloadIdentityAuth`（anthropic、openai federation，只允许 platform_admin 全局凭证，已由 `credentials` 表 CHECK 约束 `owner_org IS NULL`）；各自实现 `CredentialSource`，令牌缓存与提前刷新复用 `TokenCache`。token 端点 URL 来自凭证，经 `UrlPolicy`（组织凭证只允许公网地址，沿用 E-T5-2 的 `Egress::Direct`）。

- [ ] **Step 1: 写失败测试**：`client_credentials_request_is_built_with_declared_fields`（回环端口捕获，只验证请求，不验证 IdP 响应字节）、`token_endpoint_goes_through_url_policy_and_refuses_private_targets`、`token_providers_debug_and_errors_carry_no_secret`（改坏版本：错误含 URL query 或 body 必须失败）、`concurrent_refresh_is_single_flight`、`token_is_refreshed_inside_the_window_and_not_before`、`expired_token_is_never_served`、`ibm_iam_endpoint_is_fixed_not_tenant_controlled`、`workload_identity_refuses_org_scoped_credentials`、`failed_refresh_with_a_still_valid_cached_token_serves_the_cache`。D 类夹具取各厂商官方 token 响应示例。live：`e2e::p5_token_live::{sap, gigachat, databricks_m2m, ibm_iam}`（skip，缺凭证）。
- [ ] **Step 2: CP 红灯。**
- [ ] **Step 3: 实现。**
- [ ] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite infra_cloud_auth::p5_token_providers`，期望 PASS。
- [ ] **Step 5: 提交** `feat(cloud-auth): add client credentials, ibm iam, gdch and workload identity token providers`。

### Task 15: 凭证提供者二：`oci_api_key` 请求签名（§7.3.5，oci 适配器的前置）

**Files:**
- Create: `crates/infra-cloud-auth/src/oci.rs`
- Modify: `crates/ports/src/provider.rs`（`ResolvedCredentials` 新增变体）、根 `Cargo.toml`（RSA 依赖）
- Test: `tests/test_suite/suite/infra_cloud_auth/p5_oci.rs`

**Interfaces:**
- Consumes：`CredentialPayload` 的 `oci_api_key` 变体（tenancy、user、fingerprint、私钥），`ResolvedCredentials`、`AwsCredentials` 的 trait 对象先例（`AwsSigV4(Arc<dyn AwsCredentials>)`）。
- Produces（**新增**）：`ports::provider::OciSigner`（trait：`fn sign(&self, request: &mut http::Request<Bytes>) -> Result<(), SigningError>`）与 `ResolvedCredentials::OciSignature(Arc<dyn OciSigner>)`，`Debug` 手写不含密钥；`infra_cloud_auth::oci::OciAuth::new(tenancy, user, fingerprint, private_key: SecretValue) -> Result<OciAuth, CloudAuthError>`，按 OCI 签名规范对 `(request-target)`、`date`、`host`，POST 与 PUT 另含 `x-content-sha256`、`content-length`、`content-type` 签名并写 `Authorization: Signature …`。私钥解析失败不回显内容。

- [ ] **Step 1: 写失败测试**：`oci_signature_headers_cover_the_documented_set_for_get_and_post`、`oci_signature_is_deterministic_for_a_fixed_date_and_key`、`oci_signature_verifies_with_the_matching_public_key`（测试内生成的一次性密钥对，只证明签名与公钥一致，不声称 OCI 接受）、`oci_signature_changes_when_any_signed_header_changes`（改坏版本：不签 body 摘要必须失败）、`oci_private_key_never_appears_in_debug_errors_or_logs`、`oci_invalid_key_error_carries_no_key_material`。live：`e2e::p5_oci_live::chat_roundtrip`（skip）。
- [ ] **Step 2: CP 红灯。**
- [ ] **Step 3: 实现。**
- [ ] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite infra_cloud_auth::p5_oci`，期望 PASS。
- [ ] **Step 5: 提交** `feat(cloud-auth): sign oci requests with api key credentials`。

### Task 16: 凭证提供者三：`oauth_device` 与"provider OAuth 令牌刷新"任务（§7.3.5，§8.16）

**Files:**
- Create: `crates/infra-cloud-auth/src/device_flow.rs`、`crates/app/src/jobs/oauth_refresh.rs`
- Modify: `crates/app/src/jobs/mod.rs`（注册）、`config/litellm.example.toml`（`[oauth]`）、`crates/server/src/{config.rs, startup.rs}`
- Test: `tests/test_suite/suite/infra_cloud_auth/p5_device_flow.rs`、`tests/test_suite/suite/app/jobs/p5_oauth_refresh.rs`

**Interfaces:**
- Consumes：`CredentialPayload::OauthDevice`（refresh token 信封加密存于 `credentials`，`version` 递增）、`CredentialService`（`open`、重写密文并递增 `version`）、`app::jobs::{Job, Schedule}`、`TokenCache`、`credentials.owner_user_id`（用户自有凭证：组织私有 credential，非空时只有该用户的 key 能路由到引用它的 deployment，设计 §7.3.5）。
- Produces（**新增**）：`DeviceFlow::{start(endpoint, client_id, scope) -> DeviceChallenge { user_code, verification_uri, interval, expires_in }, poll(&DeviceChallenge) -> PollOutcome::{Pending, SlowDown, Granted(RefreshToken), Denied, Expired}}`（`user_code` 与 `device_code` 的 `Debug` 手写遮蔽，`verification_uri` 经 `UrlPolicy`），`OauthRefreshJob`（实现 `Job`，`Schedule::Every`，每次选出临近过期的 `oauth_device` 凭证刷新 access token，refresh token 轮换时先写新密文成功再失效旧值，写失败保留旧值并告警）。管理 API 发起 device flow 归 P10，本任务交付流程与任务。吊销（`invalid_grant`）后凭证标记失效，调用失败关闭，不回退到其他凭证。

- [ ] **Step 1: 写失败测试**：`device_flow_polling_honours_interval_and_slow_down`、`device_flow_stops_at_expiry`、`user_code_and_device_code_never_reach_logs_or_debug`（改坏版本：`Debug` 派生必须失败）、`verification_uri_goes_through_url_policy`、`refresh_token_rotation_failure_keeps_old_value`、`revoked_refresh_token_fails_closed`、`concurrent_refresh_is_single_flight`、`user_owned_credential_routes_only_for_its_owner`（`owner_user_id` 非空，其他用户的 key 被候选过滤，改坏版本：不过滤必须失败）、`refresh_job_runs_only_on_the_leader_and_is_fenced`、`credential_version_increments_on_rotation`。live：`e2e::p5_device_live::{chatgpt, github_copilot, xai_oauth}`（skip，需要人工在浏览器确认，登记 T3）。
- [ ] **Step 2: CP 红灯。**
- [ ] **Step 3: 实现。**
- [ ] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite p5_device_flow p5_oauth_refresh`，另 `cargo build --profile release-fast -p litellm-server` 一次，期望 PASS。
- [ ] **Step 5: 提交** `feat(cloud-auth): add the oauth device flow and the provider token refresh job`。

### Task 17: `SearchProvider` 端口与 `protocol::search`（§7.2，§8.18.3 A 表 search 行，OD-2）

**Files:**
- Create: `crates/ports/src/search.rs`、`crates/protocol/src/search.rs`
- Modify: `crates/ports/src/{lib.rs, provider.rs}`（`ProviderPorts` 增 `search` 字段）、`crates/protocol/src/lib.rs`
- Test: `tests/test_suite/suite/protocol/p5_search.rs`、`tests/test_suite/suite/app/providers/p5_search_port.rs`

**Interfaces:**
- Consumes：`EndpointFamily::Search`、`ServiceUnit::SearchQueries { tier }`、`Call<'a, Req>`、`CallResult`、P4 Task 4 的端口风格（返回 `BoxFuture`，P3 D42）。
- Produces（**新增**）：`protocol::search::{Request { query, max_results, filters, .. }, Response { results, .. }}`（未知字段进 `extra`，大字段 `Box<RawValue>`，线格式取 Perplexity 形态，设计 §8.23.9）、`ports::search::SearchProvider::search(&self, call: Call<'a, search::Request>) -> BoxFuture<'a, Result<(search::Response, Usage), UpstreamError>>`、`ProviderPorts.search: Option<Arc<dyn SearchProvider>>`（并入 `port_ids`，`RegistryError::MixedPorts` 同样检查）。`Usage` 由适配器填 `service[SearchQueries { tier }]`（provider 报告查询数时 A，否则按请求声明 E，§8.18.3）。**路由 `/v1/search`、`search_tools` 资源、grants 归 P9（§8.23.9）**，本任务只交付端口与类型，用类型化桩验证。

- [ ] **Step 1: 写失败测试**：`search_request_keeps_unknown_fields_in_extra`、`search_response_round_trips_results`、`registry_rejects_mixed_ports_including_search`（改坏版本：`search` 不进 `port_ids` 必须失败）、`search_usage_counts_queries_not_results`、`stub_search_provider_implements_the_port`。D 类输入取官方 API 参考示例。
- [ ] **Step 2: CP 红灯。**
- [ ] **Step 3: 实现。**
- [ ] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite p5_search`，期望 PASS。
- [ ] **Step 5: 提交** `feat(ports): add the search provider port and protocol types`。

---

## 批次任务通用约定

批次任务（18 至 43）共用下列骨架与通用用例，各任务只写差异。`<b>` 是批次的小写 id（`s1`、`c1`、`d2` 等），`<p>` 是批内 provider id。附录 B 的行是批内 provider 的唯一权威清单，批次任务不得增删。

**骨架（每批同形）**：Step 1 核对与写失败测试，Step 2 CP 红灯，Step 3 实现并把本批台账行改为 `implemented`，Step 4 过滤测试并跑 `infra_postgres::catalog`（spec 批，内置 spec 集合变化会改变目录固定的 spec 行），Step 5 提交。Step 1 的核对部分是每批的第一个动作：对批内每个 provider 读参考实现（`litellm/llms/<p>/` 与 `litellm/llms/openai_like/providers.json` 条目，另可读 `litellm-rust/crates/llms/src/<p>/` 中已有的官方 Rust 实现，不读 `enterprise/`），取得官方文档证据，把差异与证据（URL、核对日期、原文摘录）写入 spec 或适配器的头部注释，按 `groq.toml` 的头部注释格式。证据缺失的格取保守值（`output_cap_enforced = false`、`input = "context_window"`、`stream_usage = "none"`、`proven_zero` 只含有文档依据的 4xx），台账 `note` 标"矩阵未核实"，不得借用同类 provider 的值。

**BT-S 通用用例（spec 批，写在 `tests/test_suite/suite/infra_providers/p5_<b>.rs`）：**
- `<b>_specs_validate`：本批全部 spec 通过 `validate`，`spec_hash` 两次加载一致，id 与 aliases 与内置集合无冲突（改坏版本：两份 spec 同 id 必须失败）。
- `<b>_request_matches_declared_params`：每个 `<p>` 以本仓库编写的请求经 `CompatAdapter` 发往 `FaultProxy` 的 `CaptureThenReset`，断言捕获的 URL、鉴权头、静态头、体等于 spec 参数矩阵的结果（renames、clamps、fixed、content 规则），输出上限参数名等于 `ValidatedSpec::output_cap_param` 且值等于收紧后的上界（改坏版本：改名丢掉上限必须失败，E-T11-1）。
- `<b>_auth_is_injected_only_as_declared`：凭证只出现在声明的头或 query，`static_headers` 不含认证类头名，`Debug` 与 tracing 输出不含密钥。
- `<b>_base_url_override_goes_through_url_policy`：`base_url_override = "deployment"` 的 spec 指向回环、内网、元数据地址与重定向到内网时失败关闭，组织 deployment 只能连公网地址（E-T5-2）。
- `<b>_error_status_map_covers_declared_rules`：`errors.rules` 与 `settlement.proven_zero` 的每个状态码得到声明的 `UpstreamErrorClass` 与结算依据，5xx 不出现在 `proven_zero` 除非 spec 带 `contract_evidence`（规则 7）。
- `<b>_upstream_error_never_reaches_client`：上游错误体含一个金丝雀字符串，客户端错误体、日志与 span 都不含它，`provider_code` 限长。
- `<b>_stream_usage_modes`：`stream_usage` 为 `always`、`stream_options`、`none` 各一例，期望 `Authoritative`、`Authoritative`、`ContractEstimated`；重复的末块 usage 不重复计费；缺失末块 usage 时按估算结算（改坏版本：把重复帧相加必须失败）。
- `<b>_hard_budget_without_evidence_is_unboundable`：无证据的 spec 在硬预算作用域下 402 `cost_unbounded`，有证据的 spec 可界定，预算不足时仍是 `budget_exceeded`，两个 code 不混用。
- `<b>_response_size_is_capped`：超过 `MAX_RESPONSE_BYTES` 的成功体与超过 `MAX_ERROR_BYTES` 的错误体不被整体缓冲，按 malformed 失败。
- D 类：`<b>_doc_example_parses`，夹具 `tests/test_suite/fixtures/doc_examples/<p>/{chat_response.json, chat_chunks.sse, error.json}` 逐字取自官方 API 参考页，头部注来源 URL 与核对日期，断言只写 usage 归一化与错误分类这类本仓库不变量。
- R 类：`e2e::p5_<b>_live::{<p>_chat_roundtrip, <p>_chat_stream_usage, <p>_unauthorized}`，缺凭证按 E-LIVE-1 skip 并写 `skipped.tsv`，行保持"实现中"。

**BT-D（有差异批）在 BT-S 之上增加**：每个钩子的 `<p>_quirk_<point>`（每个请求与响应改写点一个，`<point>` 取自 A.1 的差异摘要，例如 `message_conversion`），`<b>_quirk_never_writes_auth_or_forwarding_headers`（钩子产出的头不含 authorization、api-key、x-api-key、cookie、`x-forwarded-*`、`x-litellm-*`），`<b>_hook_never_raises_the_output_cap`（钩子执行前后各判一次上界，由可界定变为不可界定一律拒绝，E-T11b-1 ②），`<b>_hook_adds_no_param_outside_the_support_table`。钩子是每个 provider 一个 `crates/infra-providers-compat/src/quirks/<p>.rs`，变体共享父 provider 的模块，在 `quirks/mod.rs` 的 `BUILTIN_QUIRKS` 与 `mod` 行注册。

**BT-N（原生适配器批）**：每个适配器是 `crates/infra-providers-native/src/<p>.rs`（或其家族 crate），导出 `PROVIDER_ID`、`<Name>Deps`、`<Name>Adapter::{new, ports}`，实现 `Provider`（`capabilities`、`proven_zero_statuses`、`credentials_for`）、本适配器的端口与 `CostBoundProvider`，沿用 `ollama.rs` 的形态、`MAX_RESPONSE_BYTES`、`MAX_ERROR_BYTES` 与 `infra-providers-core` 的传输、帧、错误分类。通用用例 `<b>_request_construction`（L 类，捕获式）、`<b>_doc_example_parses`（D 类）、`<b>_error_status_map`、`<b>_upstream_error_never_reaches_client`、`<b>_stream_usage_modes`、`<b>_hard_budget_without_evidence_is_unboundable`、`<b>_response_size_and_line_caps`（`MAX_NDJSON_LINE_BYTES`、SSE 事件上限）、`<b>_base_url_goes_through_url_policy`，live 同 BT-S 的命名。

**BT-M（媒体、搜索、向量、agent 批）**：BT-N 的用例，加上按端点形态的计量用例（沿用 Task 9、10 的服务用例命名，计量单位取 Task 2 的 `ServiceUnit`），搜索批另有 `<b>_search_usage_counts_queries_not_results`，向量批另有 `<b>_collection_names_are_validated_before_use`。

**台账动作**：每批 Step 3 在 `tests/test_suite/fixtures/provider_ledger.toml` 把本批行的 `status` 改为 `implemented`，该文件由 Task 7 的门禁测试检查，漏改或多改都失败。

---

## Part B：样板 provider 的剩余端点

P3 把 15 个样板 provider 验收范围限定为"原生端点 与 Call 端点 {chat、msg、tc、emb、ct}（加 resp）的交集"，其余端点随 P4。P4 OD-1 只让 `infra-providers-openai` 实现 OpenAI 线格式的全部端口，google 只做 generateContent、interactions 与 Live，anthropic 只做 skills。因此样板 provider 在其他厂商线格式上的剩余端点没有承接者，本计划把它们划入 P5 的 S 批（OD-11）。每批依赖对应 P3 Part B 适配器代码已合入。行状态在全部原生端点验收前保持"实现中"，状态格列出已验收端点。

### Task 18: S1 compat 样板的 spec 可表达余项（mistral、xai、groq、fireworks_ai、together_ai）

**Files:**
- Modify: `crates/infra-providers-compat/specs/{mistral,xai,groq,fireworks_ai,together_ai}.toml`、`crates/infra-providers-compat/src/quirks/{mistral,xai,groq,fireworks_ai,together_ai}.rs`（仅在核对确认需要时）
- Test: `tests/test_suite/suite/infra_providers/p5_s1.rs`

**Interfaces:**
- Consumes：Task 9 的 `[services.*]`、Task 10 的 files 与 video、Task 7 台账、P3 的六份 spec 与钩子。
- Produces：端点分配（Step 1 逐项核对线格式是否为 OpenAI 形，是则走 spec，否则转 S2 并改台账批次）：groq 的 `stt`、`tts`，together_ai 与 fireworks_ai 的 `rerank`，fireworks_ai 的 `resp`，mistral 的 `stt`、`tts`、`mod`，xai 的 `stt`、`img`。spec 内容变化使 `spec_hash` 变化，下一次目录激活产生新版本（D28），旧 operation 固定旧 hash 不受影响。

- [ ] **Step 1: 核对并写失败测试**：BT-S 通用用例按本批 5 个 provider 参数化，另加 `groq_transcription_request_matches_declared_service`、`groq_speech_bound_uses_character_count`、`together_ai_and_fireworks_ai_rerank_bill_the_declared_unit`、`fireworks_ai_responses_forces_store_false`、`mistral_moderations_zero_priced_still_creates_an_operation`、`xai_image_bound_uses_declared_units`、`existing_spec_hashes_change_only_where_a_service_was_added`、`catalog_activation_pins_the_new_spec_hashes`（真实 PG，激活后 `catalog_provider_specs` 的 hash 等于 `spec_hash`，旧版本行不变）。
- [ ] **Step 2: CP 红灯。**
- [ ] **Step 3: 改 spec 与必要的钩子，台账更新。**
- [ ] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite p5_s1 infra_postgres::catalog`，期望 PASS。
- [ ] **Step 5: 提交** `feat(compat): add services to the compat sample specs`。

### Task 19: S2 mistral、xai、deepseek 的线格式特殊余项

**Files:**
- Create: `crates/infra-providers-compat/src/native_services/{mistral_ocr.rs, mistral_batches.rs, mistral_files.rs, xai_realtime.rs, xai_video.rs, xai_batches.rs, xai_files.rs, deepseek_search.rs, xai_search.rs}`（`native_services/mod.rs` 注册到 `services::SERVICE_IMPLS`）
- Modify: `crates/infra-providers-compat/specs/{mistral,xai,deepseek}.toml`
- Test: `tests/test_suite/suite/infra_providers/p5_s2.rs`

**Interfaces:**
- Consumes：Task 9 的 `ServiceImpl` 与 `ServiceSpec.native`，P4 Task 4 的 `OcrProvider`、`BatchesProvider`、`FilesProvider`、`RealtimeProvider`、`VideoProvider`，Task 17 的 `SearchProvider`。参考实现：`litellm-rust/crates/llms/src/mistral/ocr`、`litellm-rust/crates/llms/src/deepseek`。
- Produces：mistral 的 OCR（`pages_processed` 为权威计量）、batch jobs、files，xai 的 realtime、video、batch、files、search（xAI Live Search 与 server-side tools 的次数不可界定，沿用矩阵 `Unboundable`），deepseek 的 search。xai 响应 usage 中的 `cost_in_usd_ticks` 不参与结算（OD-15）。xAI 的 OAuth 模式凭证走 Task 16 的 `oauth_device`。

- [ ] **Step 1: 核对并写失败测试**：`mistral_ocr_pages_processed_is_the_authoritative_unit`、`mistral_ocr_url_document_goes_through_url_policy`、`mistral_batch_poll_maps_status_literals_without_rewriting_them`、`xai_realtime_session_update_and_turn_usage_are_read_from_response_done`、`xai_upstream_quoted_cost_never_changes_the_settled_amount`（改坏版本：用 `cost_in_usd_ticks` 结算必须失败，OD-15）、`xai_server_side_tools_are_unboundable_under_hard_budget`、`search_services_count_queries_not_results`、`native_service_impl_id_must_be_registered`（spec 声明了未注册的 `native` 标识被 `validate` 拒绝）。其余按 BT-S 的 D 类与 R 类，live 为 `e2e::p5_s2_live::*`。
- [ ] **Step 2: CP 红灯。**
- [ ] **Step 3: 实现各 `ServiceImpl` 并注册，改三份 spec，台账更新。**
- [ ] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite p5_s2 infra_postgres::catalog`，期望 PASS。
- [ ] **Step 5: 提交** `feat(compat): add mistral, xai and deepseek services with provider-specific wire formats`。

### Task 20: S3 azure 与 azure_ai 的剩余端点

**Files:**
- Create: `crates/infra-providers-openai/src/{azure_images.rs, azure_audio.rs, azure_video.rs, azure_files.rs, azure_batches.rs, azure_fine_tuning.rs, azure_vector_stores.rs, azure_assistants.rs, azure_containers.rs}`、`crates/infra-providers-azure-ai/src/{images.rs, rerank.rs, ocr.rs, vector_stores.rs, responses.rs}`
- Modify: `crates/infra-providers-openai/src/{lib.rs, azure.rs}`、`crates/infra-providers-azure-ai/src/lib.rs`
- Test: `tests/test_suite/suite/infra_providers/p5_s3.rs`

**Interfaces:**
- Consumes：P3 Task 34 的 `azure.rs`（部署路径、`api-version`、`api-key` 或 Azure AD）与 Task 38 的 azure_ai 适配器，P4 Task 4 的端口 trait，`DeploymentParams.client_api_versions`，`ResolvedCredentials::{Header, AzureAd}`。
- Produces：azure 在 Azure OpenAI 线格式上的 img、imgedit、stt、tts、video、batch、files、ft、vs、cont、asst，azure_ai 的 img、imgedit、rerank、ocr、vs、resp（agent 型归 Task 36 与 P9）。Azure 的 query 凭证与 `api-version` 不得出现在错误 URL 与日志里。azure ft 的训练价取 Task 5 的覆盖价。

- [ ] **Step 1: 核对并写失败测试**：BT-N 通用用例，另加 `azure_service_requests_use_the_deployment_path_and_api_version`（每个端点一例，`FaultProxy` 捕获）、`api_version_outside_the_allowed_set_is_refused`（改坏版本：透传客户端任意值必须失败）、`azure_error_urls_never_contain_query_credentials`、`azure_fine_tuning_without_override_price_is_unboundable`、`azure_ai_ocr_bills_pages_processed`、`azure_ai_rerank_declares_its_unit`。live：`e2e::p5_s3_live::*`（skip）。
- [ ] **Step 2: CP 红灯。**
- [ ] **Step 3: 实现与注册，台账更新（azure、azure_ai 行保持"实现中"）。**
- [ ] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite p5_s3`，期望 PASS。
- [ ] **Step 5: 提交** `feat(azure): add the remaining azure openai and azure ai endpoints`。

### Task 21: S4 bedrock 的剩余端点

**Files:**
- Create: `crates/infra-providers-aws/src/{responses.rs, images.rs, rerank.rs, audio.rs, realtime.rs, batches.rs, files.rs, vector_stores.rs}`
- Modify: `crates/infra-providers-aws/src/lib.rs`
- Test: `tests/test_suite/suite/infra_providers/p5_s4.rs`

**Interfaces:**
- Consumes：P3 Task 36 的 SigV4 与 Converse/Invoke，`AwsAuth::sign`，`ResolvedCredentials::AwsSigV4`，P4 Task 4 的端口，参考实现 `litellm-rust/crates/llms/src/{bedrock,bedrock_mantle}`。
- Produces：bedrock 的 resp、img、imgedit、rerank、rt、stt、batch、files、vs。Bedrock 的 `search`（agentcore）归 Task 40，`ragi/ragq` 归 P9，`pt` 归 P4。`stt` 若经 Transcribe 的异步作业，按 AsyncJob 形态并声明失败计费口径。

- [ ] **Step 1: 核对并写失败测试**：BT-N 通用用例，另加 `bedrock_service_requests_are_signed_for_the_declared_service_name_and_region`、`bedrock_guardrail_config_makes_the_bound_unboundable`（矩阵 [B 行]）、`bedrock_rerank_bills_declared_units`、`bedrock_batch_and_files_use_the_declared_s3_locations_through_url_policy`、`bedrock_realtime_turn_usage_is_read_from_the_declared_event`。live：`e2e::p5_s4_live::*`（skip，T2）。
- [ ] **Step 2: CP 红灯。**
- [ ] **Step 3: 实现与注册，台账更新。**
- [ ] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite p5_s4`，期望 PASS。
- [ ] **Step 5: 提交** `feat(bedrock): add the remaining bedrock endpoints`。

### Task 22: S5 vertex_ai 与 gemini 的剩余端点

**Files:**
- Create: `crates/infra-providers-google/src/{images.rs, audio.rs, rerank.rs, ocr.rs, video.rs, files.rs, batches.rs, fine_tuning.rs, vector_stores.rs}`
- Modify: `crates/infra-providers-google/src/lib.rs`
- Test: `tests/test_suite/suite/infra_providers/p5_s5.rs`

**Interfaces:**
- Consumes：P3 Task 37 的 Gemini 与 Vertex 适配器，P4 Task 21e 的 `native.rs`、`live.rs`，`GcpAuth::token`，参考实现 `litellm-rust/crates/llms/src/vertex_ai`。
- Produces：vertex_ai 的 img、imgedit、stt、tts、rerank、ocr、video、batch、files、ft、vs，gemini 的 img、imgedit、stt、tts、video、files、batch、vs。agent（agent_engine）与 `ragi/ragq` 归 P9，context caching 的 `cachedContents` 创建与引用若 P3 Task 37 未覆盖则本任务补（Step 1 先核对）。免费额度的 grounding 计数走 Task 4，这里只负责在响应映射里把 grounding 查询数写入 `server_tool_calls`，`toolUsePromptTokenCount` 按 §6.4 回写计入。

- [ ] **Step 1: 核对并写失败测试**：BT-N 通用用例，另加 `vertex_requests_use_the_location_and_project_from_deployment_params`、`gemini_media_resolution_bound_falls_back_to_context_window`（矩阵：多模态为估算）、`grounding_queries_land_in_server_tool_calls`、`tool_use_prompt_tokens_are_counted_not_dropped`、`vertex_fine_tuning_without_override_price_is_unboundable`、`vertex_ocr_bills_pages_processed`。live：`e2e::p5_s5_live::*`（skip）。
- [ ] **Step 2: CP 红灯。**
- [ ] **Step 3: 实现与注册，台账更新。**
- [ ] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite p5_s5`，期望 PASS。
- [ ] **Step 5: 提交** `feat(google): add the remaining vertex ai and gemini endpoints`。

### Task 23: S6 anthropic 的 batch 与 files，cohere 的 rerank 与 ocr

**Files:**
- Create: `crates/infra-providers-anthropic/src/{batches.rs, files.rs}`、`crates/infra-providers-native/src/{cohere_rerank.rs, cohere_ocr.rs}`
- Modify: `crates/infra-providers-anthropic/src/lib.rs`、`crates/infra-providers-native/src/lib.rs`
- Test: `tests/test_suite/suite/infra_providers/p5_s6.rs`

**Interfaces:**
- Consumes：P3 Task 35（anthropic）与 Task 38（cohere），P4 Task 21e 的 `skills.rs`，P4 Task 17 的 batch 作业框架，参考实现 `litellm-rust/crates/llms/{anthropic,cohere}`。
- Produces：anthropic 的 batch（provider 执行，`*_batches` 价格档，P4 Task 17 的 `batch_input_bounds`）与 files，cohere 的 rerank（`meta.billed_units.search_units` 为权威）与 ocr。cohere v2 的 `billed_units` 归一化沿用 `CohereBilledUnits::normalize`。

- [ ] **Step 1: 核对并写失败测试**：BT-N 通用用例，另加 `anthropic_batch_results_are_read_line_by_line_with_a_line_cap`、`anthropic_batch_price_tier_is_the_batches_tier`、`cohere_rerank_billed_units_not_double_counted`、`cohere_ocr_bills_pages_processed`。live：`e2e::p5_s6_live::*`（skip）。
- [ ] **Step 2: CP 红灯。**
- [ ] **Step 3: 实现与注册，台账更新。**
- [ ] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite p5_s6`，期望 PASS。
- [ ] **Step 5: 提交** `feat(providers): add anthropic batches and files, cohere rerank and ocr`。

---

## Part C：OpenAI 兼容·纯配置家族（68 行，6 批）

家族规则：线协议是 OpenAI 形，全部差异能用 spec 字段表达（§7.3.2），只写 `specs/<id>.toml`，不写钩子，`family = "compat_config"`，模板 `crates/infra-providers-compat/specs/` 下 P3 的内置 spec。每个批次任务的 Files 都是 Create `crates/infra-providers-compat/specs/<p>.toml`（批内每个 provider 一份，别名与变体并入父 spec 的 `aliases` 或 `[protocols]`）、Modify `crates/infra-providers-compat/src/lib.rs`（`BUILTIN_SPECS` 加行）、Test `tests/test_suite/suite/infra_providers/p5_<b>.rs`，Interfaces 的 Consumes 是 Task 7、8、9、BT-S，Produces 是批内 spec 与台账行。注意输出上限的改名必须保留上限（`providers.json` 的 `max_completion_tokens` 到 `max_tokens` 的 rename 其目标就是上限参数，E-T11-1）。

### Task 24: C1 chat 单协议批一（12 个）

批内：abliteration、ai21、ai21_chat（别名 ai21）、aihubmix、anyscale、apertis、cerebras、charity_engine、chutes、clf_ai_gateway、cognition、crusoe。差异来自 A.1：ai21 与 cerebras、clf_ai_gateway 只有参数支持表，apertis、charity_engine、chutes、crusoe 是 `max_completion_tokens` 到 `max_tokens` 的改名，anyscale"上游服务可用性以凭证实测为准"。

- [ ] **Step 1: 核对并写失败测试**：BT-S 通用用例（`<b>` = `c1`），另加 `ai21_chat_is_an_alias_not_a_second_spec`（经 Task 13 的别名表）、`rename_to_max_tokens_keeps_the_output_cap_for_the_four_renaming_specs`（改坏版本：改名后上限不在支持表必须失败）、`anyscale_is_marked_availability_unverified_in_the_ledger`（台账 `note` 含"上游可用性待凭证实测"）。
- [ ] **Step 2: CP 红灯。**
- [ ] **Step 3: 写 11 份 spec（ai21_chat 并入 ai21 的 `aliases`，其余各一份），注册，台账更新（12 行均改为 `implemented`）。**
- [ ] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite p5_c1 infra_postgres::catalog`，期望 PASS。
- [ ] **Step 5: 提交** `feat(compat): add the c1 config-only chat providers`。

### Task 25: C2 chat 单协议批二（12 个）

批内：darkbloom、datarobot、empower、galadriel、github、gmi、gradient_ai、helicone、inception、kyma、libertai、llamagate。差异：datarobot 与 gradient_ai"基址补路径"，inception 的参数表，libertai、llamagate、darkbloom 的 `max_completion_tokens` 改名。

- [ ] **Step 1: 核对并写失败测试**：BT-S 通用用例（`c2`），另加 `datarobot_and_gradient_ai_base_path_is_appended_not_replaced`（`FaultProxy` 捕获 URL，改坏版本：覆盖 base_url 路径必须失败）、`inception_params_table_drops_unsupported_params_per_policy`。
- [ ] **Step 2: CP 红灯。**
- [ ] **Step 3: 写 spec，注册，台账更新。**
- [ ] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite p5_c2 infra_postgres::catalog`，期望 PASS。
- [ ] **Step 5: 提交** `feat(compat): add the c2 config-only chat providers`。

### Task 26: C3 chat 单协议批三（11 个）

批内：maritalk、morph、poe、publicai、reka、scx-ai、streamlake、synthetic、venice、veniceai（别名 venice）、xiaomi_mimo。差异：maritalk 基址 `chat.maritaca.ai/api`（走 openai_like），publicai 的 `convert_content_list_to_string`，scx-ai 的 `temperature_max = 1.99` 钳制，streamlake 的 `max_tokens` 改名为 `max_completion_tokens` 与 `preserve_cache_control`。

- [ ] **Step 1: 核对并写失败测试**：BT-S 通用用例（`c3`），另加 `publicai_list_content_is_flattened_to_a_string`、`scx_ai_temperature_is_clamped`（改坏版本：不钳制必须失败）、`streamlake_cache_control_is_preserved`、`streamlake_cap_param_is_max_completion_tokens`（上界等于实际发送的上限）、`veniceai_resolves_to_the_venice_spec`。
- [ ] **Step 2: CP 红灯。**
- [ ] **Step 3: 写 spec，注册，台账更新。**
- [ ] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite p5_c3 infra_postgres::catalog`，期望 PASS。
- [ ] **Step 5: 提交** `feat(compat): add the c3 config-only chat providers`。

### Task 27: C4 多协议批（chat 加 responses 或 messages，13 个）

批内：aiand、coralbricks、cortecs、inferenceapis、openinfer、prism（chat、resp、msg），empiriolabs、neosantara、parasail、pinstripes、refuseless、tensormesh、zerogpu（chat、resp）。差异：parasail 的 `force_store_false`，empiriolabs、neosantara、pinstripes 的 `max_completion_tokens` 改名。

- [ ] **Step 1: 核对并写失败测试**：BT-S 通用用例（`c4`），另加 `responses_store_is_forced_false_for_every_responses_spec`（含 parasail，改坏版本：透传客户端 `store: true` 必须失败，§8.15）、`messages_spec_uses_anthropic_usage_mapping`、`responses_spec_with_a_stored_reference_is_unboundable_when_server_tools_are_unbounded`（E-T11-2 ①）、`native_protocols_are_preferred_over_bridges`（R1 原生优先，同 deployment 声明 resp 与 chat 时 resp 请求不桥接）。
- [ ] **Step 2: CP 红灯。**
- [ ] **Step 3: 写 spec，注册，台账更新。**
- [ ] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite p5_c4 infra_postgres::catalog`，期望 PASS。
- [ ] **Step 5: 提交** `feat(compat): add the c4 config-only multi-protocol providers`。

### Task 28: C5 chat 加 text completion 批（12 个）

批内：custom_openai（通用别名）、featherless_ai、hyperbolic、lambda_ai、llamafile（本地基址，鉴权无或 Bearer）、meta_llama、nano-gpt、nanogpt（合并为一个 spec，别名 nano-gpt）、v0、wandb、text-completion-inception（变体 inception）、nebius（chat、tc、emb）。

- [ ] **Step 1: 核对并写失败测试**：BT-S 通用用例（`c5`），另加 `text_completion_bound_multiplies_n_and_best_of_where_declared`（沿用矩阵 [O3]，不支持 `best_of` 的 spec 拒绝该参数）、`nano_gpt_and_nanogpt_share_one_spec_with_an_alias`、`text_completion_inception_routes_through_the_inception_spec`、`llamafile_private_network_requires_builtin_trust_and_admin_allowance`（`allow_private_network = true` 只给内置，仍需 platform_admin 对 deployment 放行，改坏版本：组织 deployment 可连内网必须失败）、`nebius_embeddings_respect_max_batch`、`custom_openai_alias_requires_a_deployment_base_url`。
- [ ] **Step 2: CP 红灯。**
- [ ] **Step 3: 写 spec，注册，台账更新。**
- [ ] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite p5_c5 infra_postgres::catalog`，期望 PASS。
- [ ] **Step 5: 提交** `feat(compat): add the c5 config-only text completion providers`。

### Task 29: C6 多端点与特殊鉴权批（8 个）

批内：hostinger_router（chat、emb，模型级 `claude-sonnet-5` 走 msg，`gpt-5.2` 走 resp）、lm_studio（chat、emb，`dec` 归 P9）、novita（chat、emb、rerank，静态归因头 `X-Novita-Source`）、nscale（chat、img）、openai_like（通用本体，鉴权可配，OD-12）、scaleway（chat、stt、rerank）、xinference（chat、img）、sarvam（自定义鉴权头 `api-subscription-key`）。

- [ ] **Step 1: 核对并写失败测试**：BT-S 通用用例（`c6`），另加 `hostinger_router_model_rules_select_endpoints_by_glob`（最后一条匹配生效）、`novita_attribution_header_is_a_static_non_secret_header`、`sarvam_auth_header_is_the_declared_one_not_authorization`、`nscale_and_xinference_image_services_bill_declared_units`、`scaleway_stt_and_rerank_use_declared_services`、`openai_like_requires_a_deployment_base_url_and_defaults_to_bearer`、`openai_like_custom_auth_header_needs_an_appended_spec`（OD-12 推荐：自定义头名走 Task 12 的追加 spec，该 spec 为 `unverified`，硬预算下不可用）、`lm_studio_dec_is_not_declared_in_p5`。
- [ ] **Step 2: CP 红灯。**
- [ ] **Step 3: 写 spec，注册，台账更新。**
- [ ] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite p5_c6 infra_postgres::catalog`，期望 PASS。
- [ ] **Step 5: 提交** `feat(compat): add the c6 config-only multi-endpoint providers`。

---

## Part D：OpenAI 兼容·有差异家族（44 行，4 批）

家族规则：线协议是 OpenAI 形，但旧代码覆盖了请求或响应转换、流解析、鉴权流程或 URL 计算中任一项且无法用 spec 字段表达（§7.3.2）。实现是 `specs/<p>.toml`（`family = "compat_quirks"`，`quirks = "<p>"`）加 `quirks/<p>.rs`，规则与 BT-D 一致。每个批次任务的 Files 是 Create `specs/<p>.toml` 与 `src/quirks/<p>.rs`，Modify `src/lib.rs`（`BUILTIN_SPECS`）与 `src/quirks/mod.rs`（`mod` 行与 `BUILTIN_QUIRKS`），Test `tests/test_suite/suite/infra_providers/p5_<b>.rs`。Interfaces 的 Consumes 是 `CompatQuirks`（`rewrite_request`、`rewrite_response`、`rewrite_chunk`、`classify_error`、`usage_extras`、`resolve_url`）、Task 7、8、9、BT-D。

### Task 30: D1 消息转换与响应覆盖批（13 个）

批内：amazon_nova、compactifai、friendliai、heroku、modelscope、nadir、oobabooga、sambanova、deepinfra、ovhcloud、moonshot、zai、bigmodel（zai 子类）。

- [ ] **Step 1: 核对并写失败测试**：BT-D 通用用例（`d1`），钩子用例 `amazon_nova_quirk_transform_response_override`、`compactifai_quirk_transform_response_override`、`nadir_quirk_transform_response_override`、`oobabooga_quirk_transform_response_override`、`friendliai_quirk_message_conversion`、`heroku_quirk_message_conversion`、`modelscope_quirk_message_conversion`、`sambanova_quirk_message_conversion`、`deepinfra_quirk_tool_message_content_conversion`、`ovhcloud_quirk_custom_stream_parser`、`moonshot_quirk_required_tool_choice_injects_a_message`、`moonshot_quirk_reasoning_content_backfill`、`zai_quirk_json_schema_unsupported_rewrites_the_prompt`、`zai_quirk_cache_control_stripped`、`bigmodel_inherits_the_zai_hook`，另加 `amazon_nova_own_cost_calculation_is_not_used_for_settlement`（Nova API 的自有成本计算不参与结算，OD-15）。
- [ ] **Step 2: CP 红灯。**
- [ ] **Step 3: 写 spec 与 13 个钩子（bigmodel 共享 zai 的模块），注册，台账更新。**
- [ ] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite p5_d1 infra_postgres::catalog`，期望 PASS。
- [ ] **Step 5: 提交** `feat(compat): add the d1 quirk providers with message and response rewrites`。

### Task 31: D2 自托管与按模型拼 URL 批（9 个，SSRF 面）

批内：docker_model_runner、lemonade、hosted_vllm、vllm（仅 HTTP 部分按 hosted_vllm，进程内推理不适用，§7.3.6）、baseten、clarifai、huggingface、ragflow、litellm_proxy。本批每个 provider 的 URL 都受租户可控输入影响，是 Review Focus 第 1 条的主要承载批。

- [ ] **Step 1: 核对并写失败测试**：BT-D 通用用例（`d2`），钩子用例 `docker_model_runner_quirk_engine_path_and_message_conversion`、`lemonade_quirk_model_listing_and_context_window_probe`、`hosted_vllm_quirk_file_to_video_url_and_custom_tool_conversion`、`baseten_quirk_dedicated_url_per_model_via_resolve_url`、`clarifai_quirk_model_url_converted_to_the_openai_endpoint`、`huggingface_quirk_router_url_per_model_and_tgi`、`ragflow_quirk_model_resolves_chat_or_agent_id`、`litellm_proxy_quirk_upstream_is_another_gateway`，安全用例 `huggingface_model_as_url_is_refused`（`model` 为 URL 时拒绝，改坏版本：拼进 URL 必须失败，§8.4.1）、`baseten_dedicated_url_goes_through_url_policy`（`resolve_url` 的结果仍经 `UrlPolicy` 与凭证 origin 绑定）、`clarifai_model_url_is_not_followed_across_origins`、`local_specs_allow_private_network_only_with_admin_allowance`（docker_model_runner、lemonade、hosted_vllm 为内置本地类，改坏版本：放行全部私网必须失败）、`vllm_in_process_inference_is_marked_not_applicable_in_the_ledger`、`litellm_proxy_forwards_no_client_credentials_to_the_upstream_gateway`、`lemonade_context_window_probe_result_is_bounded`。
- [ ] **Step 2: CP 红灯。**
- [ ] **Step 3: 写 spec 与 9 个钩子（vllm 无独立钩子，共享 hosted_vllm 并只声明 `model_listing`），注册，台账更新（vllm 行 `status = "n/a"` 的部分写入 `note`）。**
- [ ] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite p5_d2 infra_postgres::catalog`，期望 PASS。
- [ ] **Step 5: 提交** `feat(compat): add the d2 self-hosted and per-model url providers`。

### Task 32: D3 聚合网关与上游报价批（11 个）

批内：cometapi、edenai、openrouter、opencode_go、sail、perplexity、vercel_ai_gateway、nvidia_nim、codestral、text-completion-codestral（变体 codestral，FIM）、cloudflare。perplexity 的 `search` 经 Task 17 的端口（实现放本任务，端口调用归 P9），`dec`、`extr` 归 P9。

- [ ] **Step 1: 核对并写失败测试**：BT-D 通用用例（`d3`），钩子用例 `cometapi_quirk_cache_control_stripped_and_custom_stream_parse`、`edenai_quirk_upstream_quote_header_is_recorded_not_settled`、`openrouter_quirk_cache_control_moved_into_content`、`openrouter_quirk_provider_routing_params_are_passed_only_when_in_the_support_table`、`opencode_go_quirk_endpoint_selected_per_model`、`sail_quirk_extra_body_rewrite`、`perplexity_quirk_citations_to_annotations`、`perplexity_search_billing_fields_map_to_server_tool_calls`、`vercel_ai_gateway_quirk_model_listing`、`nvidia_nim_quirk_per_model_param_table`、`codestral_quirk_fim_completion`、`cloudflare_quirk_account_level_base_url_goes_through_url_policy`，计费用例 `upstream_quoted_costs_never_change_the_settled_amount`（edenai 头、openrouter usage 费用字段、opencode_go 上游报价，OD-15，改坏版本：采信上游报价必须失败）。
- [ ] **Step 2: CP 红灯。**
- [ ] **Step 3: 写 spec 与钩子，注册，台账更新。**
- [ ] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite p5_d3 infra_postgres::catalog`，期望 PASS。
- [ ] **Step 5: 提交** `feat(compat): add the d3 gateway and aggregator providers`。

### Task 33: D4 区域云、思考参数与 OAuth 凭证批（11 个）

批内：dashscope、qwen_ai_platform（变体 dashscope）、qwencloud（变体 dashscope）、minimax、tencent、volcengine、manus、meta（含 realtime）、chatgpt（`oauth_device`，responses-only，chat 经桥接 B5）、github_copilot（`oauth_device`）、databricks（PAT 或 `oauth_client_credentials` 的 M2M，鉴权走 Task 14）。依赖 Task 14、16。

- [ ] **Step 1: 核对并写失败测试**：BT-D 通用用例（`d4`），钩子用例 `dashscope_quirk_intl_and_cn_base_urls_and_async_task_header`、`dashscope_variants_share_the_hook_with_distinct_base_urls`、`minimax_quirk_intl_and_cn_base_urls_and_cache_control_stripped`、`tencent_quirk_thinking_payload_converted_per_model`、`volcengine_quirk_thinking_parameter_mapping`、`manus_quirk_agent_responses`、`meta_quirk_realtime_session`、`chatgpt_quirk_responses_only_provider_bridges_chat`、`github_copilot_quirk_initiator_and_vision_headers`、`github_copilot_quirk_anthropic_native_usage_normalisation`、`databricks_quirk_anthropic_thinking_json_mode_to_tool_and_cache_control_moved`，凭证用例 `chatgpt_and_github_copilot_use_the_oauth_device_credential_source`、`databricks_m2m_uses_client_credentials_and_pat_uses_api_key`、`oauth_providers_refuse_api_key_payloads_of_the_wrong_kind`。live：`e2e::p5_d4_live::*`（chatgpt、github_copilot、databricks 为 T3，其余 T1）。
- [ ] **Step 2: CP 红灯。**
- [ ] **Step 3: 写 spec 与钩子，注册，台账更新。**
- [ ] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite p5_d4 infra_postgres::catalog`，期望 PASS。
- [ ] **Step 5: 提交** `feat(compat): add the d4 regional cloud and oauth providers`。

---

## Part E：原生协议家族（15 行，2 批）

家族规则：线协议不是 OpenAI 形，完整协议适配器，规则与 BT-N 一致。prompt 渲染类适配器按 §7.5.1 R2 用 deployment 的 `prompt_template`（`DeploymentParams.prompt_template`）实现 chat，能力声明"chat：不支持 tools"，不算桥接。

### Task 34: E1 prompt 渲染与 REST 批（7 个）

**Files:**
- Create: `crates/infra-providers-native/src/{bytez.rs, nlp_cloud.rs, petals.rs, predibase.rs, replicate.rs, scaledown.rs, triton.rs}`
- Modify: `crates/infra-providers-native/src/lib.rs`（`pub mod` 与 `all(deps)` 装配）
- Test: `tests/test_suite/suite/infra_providers/p5_e1.rs`

**Interfaces:**
- Consumes：Task 8 的 `native::all` 装配入口，`CompletionProvider`、`ChatProvider`、`EmbeddingsProvider`，`DeploymentParams.prompt_template`，`infra-providers-core` 的传输与帧。
- Produces：bytez（chat，`Key` 鉴权），nlp_cloud（chat 经 prompt 渲染，`Token`），petals（tc 与 chat，prompt 渲染，仅 HTTP api_base 模式，进程内库模式不适用，§7.3.6），predibase（chat 经 prompt 渲染，tc），replicate（chat 经 prompt 渲染，tc，预测式 API 的创建与轮询在同一次调用内完成并受 `total_non_stream` 约束），scaledown（chat，`x-api-key`），triton（tc 的 generate 与 infer，emb）。

- [ ] **Step 1: 核对并写失败测试**：BT-N 通用用例（`e1`），另加 `prompt_template_renders_roles_deterministically`、`chat_without_a_prompt_template_is_refused_for_prompt_rendering_adapters`、`rendering_adapters_declare_no_tool_support`、`replicate_prediction_poll_is_bounded_by_the_request_budget`（改坏版本：无界轮询必须失败）、`replicate_prediction_url_from_the_response_goes_through_url_policy`（响应里的 `urls.get` 不得指向内网）、`triton_embeddings_respect_max_batch`、`petals_library_mode_is_not_applicable`。live：`e2e::p5_e1_live::*`（petals、triton 为 T0，其余 T1）。
- [ ] **Step 2: CP 红灯。**
- [ ] **Step 3: 实现与装配，台账更新（petals 的库模式写入 `note`）。**
- [ ] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite p5_e1`，期望 PASS。
- [ ] **Step 5: 提交** `feat(native): add the e1 prompt-rendering and rest providers`。

### Task 35: E2 双协议、OAuth 与变体批（8 个）

**Files:**
- Create: `crates/infra-providers-native/src/{snowflake.rs, gigachat.rs, sap.rs}`
- Modify: `crates/infra-providers-native/src/lib.rs`
- Test: `tests/test_suite/suite/infra_providers/p5_e2.rs`

**Interfaces:**
- Consumes：Task 13 的别名与变体解析，Task 14 的 `ClientCredentialsAuth`，P3 的 openai、anthropic、cohere、ollama 适配器（变体的父适配器）。
- Produces：snowflake（OpenAI 形与 Anthropic 形双协议，PAT 或 JWT 加 `X-Snowflake-Authorization-Token-Type`，emb），gigachat（`oauth_client_credentials` 的 Sber NGW 令牌，chat、emb、图片上传 files），sap（AI Core 服务密钥的 client credentials，chat、emb，编排协议）。变体只做路由验收：`aiohttp_openai`（别名 openai）、`anthropic_text`（`/v1/complete` 协议）、`cohere_chat`（cohere 的 chat 协议）、`ollama_chat`（ollama 的 `/api/chat`）、`text-completion-openai`（openai 的 tc，chat 经适配器内 prompt 渲染）。

- [ ] **Step 1: 核对并写失败测试**：BT-N 通用用例（`e2`），另加 `snowflake_selects_the_wire_format_by_model_and_declares_both`、`snowflake_token_type_header_matches_the_credential`、`gigachat_token_is_a_bearer_from_client_credentials`、`sap_service_key_never_reaches_logs`、`variant_rows_route_to_their_parent_adapter_protocol`（五个变体各一例，改坏版本：变体注册为第二个适配器必须失败）。live：`e2e::p5_e2_live::*`（snowflake T2，gigachat 与 sap T3）。
- [ ] **Step 2: CP 红灯。**
- [ ] **Step 3: 实现与装配，台账更新。**
- [ ] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite p5_e2`，期望 PASS。
- [ ] **Step 5: 提交** `feat(native): add snowflake, gigachat, sap and the native variant routes`。

---

## Part F：云鉴权家族（14 行，2 批）

家族规则：需要 SigV4、GCP OAuth、Azure AD、OCI 签名、IBM IAM 令牌交换、GDCH 服务账号中任一种，适配器加 `infra-cloud-auth` 凭证链（§7.3.2）。适配器只读取已解析的凭证，凭证由 Task 8 的 `CredentialSources` 提供。

### Task 36: F1 AWS 与 Azure 批（8 个）

**Files:**
- Create: `crates/infra-providers-aws/src/{bedrock_mantle.rs, sagemaker.rs}`、`crates/infra-providers-azure-ai/src/{agents.rs, doc_intelligence.rs}`、`crates/infra-providers-openai/src/{azure_speech.rs, azure_text.rs}`
- Modify: 各 crate `lib.rs`
- Test: `tests/test_suite/suite/infra_providers/p5_f1.rs`

**Interfaces:**
- Consumes：`AwsAuth::sign`、`AzureAuth::token`、P3 Task 36 的 SigV4 与 Task 34 的 `azure.rs`，参考实现 `litellm-rust/crates/llms/src/{bedrock_mantle,azure_ai}`。
- Produces：bedrock_mantle（chat、msg Claude、resp，SigV4 或 Bearer，`pt` 归 P4），sagemaker（chat 的 TGI messages 形、tc、emb 含 cohere 与 openai 形，SigV4，端点名来自 deployment）及变体 sagemaker_chat、sagemaker_nova，azure_ai/agents（resp，Azure AD，agent 协议归 P9），azure_ai/doc-intelligence（ocr，api-key），azure_speech（tts AVA，`Ocp-Apim-Subscription-Key`，区域主机由 region 参数派生，`pt` 归 P4），azure_text（azure 的 tc 变体与 containers）。

- [ ] **Step 1: 核对并写失败测试**：BT-N 通用用例（`f1`），另加 `sagemaker_endpoint_name_is_validated_and_url_is_derived_from_region`（改坏版本：端点名含 `/` 或 `..` 必须被拒）、`azure_speech_host_is_derived_from_a_validated_region_only`（SSRF，非法 region 失败）、`sagemaker_variants_route_to_the_sagemaker_adapter`、`bedrock_mantle_accepts_sigv4_or_bearer_by_credential_kind`、`doc_intelligence_ocr_bills_pages_processed`、`azure_text_containers_build_requests_on_the_azure_wire`、`azure_ai_agents_responses_use_azure_ad_tokens`。live：`e2e::p5_f1_live::*`（T2）。
- [ ] **Step 2: CP 红灯。**
- [ ] **Step 3: 实现与装配，台账更新。**
- [ ] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite p5_f1`，期望 PASS。
- [ ] **Step 5: 提交** `feat(cloud): add the f1 aws and azure provider rows`。

### Task 37: F2 Google、OCI 与 IBM 批（6 个）

**Files:**
- Create: `crates/infra-providers-google/src/{gdc.rs, agent_engine.rs}`、`crates/infra-providers-native/src/{oci.rs, watsonx.rs}`
- Modify: 各 crate `lib.rs`
- Test: `tests/test_suite/suite/infra_providers/p5_f2.rs`

**Interfaces:**
- Consumes：Task 14 的 `GdchAuth`、`IbmIamAuth`，Task 15 的 `OciAuth` 与 `ResolvedCredentials::OciSignature`，P3 Task 37 的 vertex 适配器（`vertex_ai_beta` 的父），`GcpAuth::token`。
- Produces：gdc（chat，GDCH 服务账号 JSON 加 audience），vertex_ai/agent_engine（chat SSE，GCP OAuth，agent 归 P9），vertex_ai_beta（vertex_ai 的变体：chat、gc、int，路由验收），oci（chat 的 generic 与 cohere 两种 schema，emb，区域端点经 `UrlPolicy`），watsonx（chat、tc、emb、rerank、stt，IBM IAM，`pt`、`a2a` 归 P4、P9）及变体 watsonx_text。

- [ ] **Step 1: 核对并写失败测试**：BT-N 通用用例（`f2`），另加 `oci_selects_generic_or_cohere_schema_by_model`、`oci_regional_endpoint_goes_through_url_policy`、`watsonx_project_and_space_ids_come_from_deployment_params`、`watsonx_iam_token_exchange_endpoint_is_fixed`、`gdc_audience_is_part_of_the_token_cache_key`、`vertex_ai_beta_routes_to_the_vertex_adapter`。live：`e2e::p5_f2_live::*`（T2）。
- [ ] **Step 2: CP 红灯。**
- [ ] **Step 3: 实现与装配，台账更新。**
- [ ] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite p5_f2`，期望 PASS。
- [ ] **Step 5: 提交** `feat(cloud): add the f2 google, oci and ibm provider rows`。

---

## Part G：媒体与工具类家族（59 行中 48 行入本阶段，6 批）

家族规则：主要端点不是对话类（图像、音频、视频、OCR、embedding 与 rerank 专用、search、vector store、agent 平台），按端点形态进入 P4 的 Call、Resource、AsyncJob 端口与本阶段的 `SearchProvider`（§7.3.2）。本家族 59 行中 11 行由其他阶段承接，不在本阶段实现：decisions 6 行（bespoke、eu_jev、laya、nace、typesafe、strands_decider，P4 OD-3 把 Decisions 整体移到 P9）、sandbox 2 行（opensandbox、e2b，P7 的 sandbox-runner）、cursor（P4 OD-2 待设计方补写）、pydantic_ai_agents（A2A registry，P9）、transcribe（P4 Task 25 的 passthrough 用量解析）。这些行在台账中是 `deferred`，`deferred_to` 写明承接阶段，OD-3 请设计方确认。

### Task 38: G1 embedding、rerank、OCR 与图像批（10 个，创建 `infra-providers-media`）

**Files:**
- Create: `crates/infra-providers-media/{Cargo.toml, src/{lib.rs, jina_ai.rs, voyage.rs, infinity.rs, reducto.rs, recraft.rs, stability.rs, black_forest_labs.rs, topaz.rs, aiml.rs}}`、`crates/infra-providers-aws/src/textract.rs`、`crates/infra-providers-compat/specs/aiml.toml`（aiml 的 chat 用 spec，图像用 media 适配器）
- Modify: 根 `Cargo.toml`（members 与 workspace 依赖）、`xtask/src/deps.rs`、`crates/infra-providers-aws/src/lib.rs`
- Test: `tests/test_suite/suite/infra_providers/p5_g1.rs`

**Interfaces:**
- Consumes：Task 8 的装配入口（`infra_providers_media::all(deps)`），P4 Task 4 的 `EmbeddingsProvider`（P3）、`RerankProvider`、`OcrProvider`、`ImagesProvider`，Task 2 的服务单位，参考实现 `litellm-rust/crates/llms/src/{aws_textract,reducto}`。
- Produces：jina_ai、voyage（含 contextual 与 multimodal embedding）、infinity 的 emb 与 rerank，reducto 与 aws_textract 的 ocr，aiml、recraft、stability、black_forest_labs 的 img 与 imgedit，topaz 的 imgvar 与 model_info。black_forest_labs 的异步出图在一次调用内轮询到完成，轮询受请求预算约束，结果 URL 经 `UrlPolicy`。

- [ ] **Step 1: 核对并写失败测试**：BT-M 通用用例（`g1`），另加 `rerank_billed_units_not_double_counted`（沿用 Task 9）、`voyage_multimodal_image_input_makes_the_bound_unbounded`（矩阵 `image_input = unbounded`）、`reducto_document_url_goes_through_url_policy`、`textract_ocr_bills_pages_processed`、`black_forest_labs_poll_is_bounded_and_result_url_goes_through_url_policy`、`image_response_base64_size_is_capped`、`topaz_variation_input_bounds_per_size`、`infinity_optional_bearer_is_not_required`、`aiml_chat_spec_validates_and_image_uses_the_media_adapter`。live：`e2e::p5_g1_live::*`（infinity 为 T0，aws_textract 为 T2，其余 T1）。
- [ ] **Step 2: CP 红灯。**
- [ ] **Step 3: 创建 crate、实现与装配，台账更新。**
- [ ] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite p5_g1`，`xtask deps` 单独运行，期望 PASS。
- [ ] **Step 5: 提交** `feat(media): add the g1 embedding, rerank, ocr and image providers`。

### Task 39: G2 音频、视频与生成式媒体批（8 个）

**Files:**
- Create: `crates/infra-providers-media/src/{soniox.rs, deepgram.rs, nvidia_riva.rs, elevenlabs.rs, runwayml.rs, fal_ai.rs, assemblyai.rs}`、`crates/infra-providers-aws/src/polly.rs`、`crates/infra-providers-compat/specs/assemblyai.toml`
- Modify: 各 crate `lib.rs`
- Test: `tests/test_suite/suite/infra_providers/p5_g2.rs`

**Interfaces:**
- Consumes：Task 8、9、10，P4 的 `AudioProvider`、`RealtimeProvider`、`VideoProvider` 与 Task 19 的 `failed_job_billing`。
- Produces：soniox（stt、rt），deepgram（stt，`Token` 鉴权），nvidia_riva（stt，NVCF function id），elevenlabs（stt、tts，`xi-api-key`），aws_polly（tts，SigV4），runwayml（img、tts、video，静态头 `X-Runway-Version`），fal_ai（img 十余个模型族、imgedit、video、chat），assemblyai（chat 的 LLM gateway 用 spec，STT 透传归 P4）。

- [ ] **Step 1: 核对并写失败测试**：BT-M 通用用例（`g2`），另加 `audio_upload_is_streamed_not_buffered`、`tts_response_is_streamed_and_first_byte_is_the_commit_point`、`runway_version_header_is_declared_static_not_secret`、`fal_ai_model_family_routes_by_prefix`、`video_failed_billing_follows_the_deployment_declaration`、`soniox_realtime_usage_is_read_per_turn`、`nvidia_riva_function_id_never_reaches_logs`、`assemblyai_gateway_spec_validates`。live：`e2e::p5_g2_live::*`（aws_polly 为 T2，其余 T1）。
- [ ] **Step 2: CP 红灯。**
- [ ] **Step 3: 实现与装配，台账更新。**
- [ ] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite p5_g2`，期望 PASS。
- [ ] **Step 5: 提交** `feat(media): add the g2 audio, video and generative media providers`。

### Task 40: G3 agent 平台 chat 适配器批（6 个，创建 `infra-providers-agents`）

**Files:**
- Create: `crates/infra-providers-agents/{Cargo.toml, src/{lib.rs, langgraph.rs, langflow.rs, microsoft_365_copilot.rs, databricks_agent.rs, a2a.rs}}`、`crates/infra-providers-aws/src/agentcore.rs`
- Modify: 根 `Cargo.toml`、`xtask/src/deps.rs`、`crates/infra-providers-aws/src/lib.rs`
- Test: `tests/test_suite/suite/infra_providers/p5_g3.rs`

**Interfaces:**
- Consumes：Task 8、14，Task 17 的 `SearchProvider`，P3 `protocol::a2a` 与桥接规则 R2（A2A 类适配器实现 chat），`ClientCredentialsAuth`（Graph 令牌），`AwsAuth::sign`。
- Produces：langgraph（chat，runs/stream SSE），langflow（chat，上游无流时转为一次性假流，a2a 归 P9），microsoft_365_copilot（chat，Graph conversation，假流，Azure AD client credentials），databricks_agent（chat，agent responses，PAT 或 M2M），a2a（chat 的 A2A message 转换，a2a 协议端点归 P9），agentcore（search 经 Task 17 的端口，SigV4 或 gateway token，agent 归 P9）。上游不报用量的 agent 平台按 `ContractEstimated`，假流的提交点是首个 chunk。

- [ ] **Step 1: 核对并写失败测试**：BT-M 通用用例（`g3`），另加 `self_hosted_agent_target_to_private_range_is_refused`（langgraph、langflow、a2a 的目标，改坏版本：放行内网必须失败）、`fake_stream_agents_commit_on_the_first_chunk_and_settle_estimated`、`agent_chat_usage_is_estimated_when_the_platform_reports_none`、`a2a_message_conversion_keeps_text_and_files_and_reports_loss`、`microsoft_graph_token_uses_client_credentials`、`databricks_agent_uses_m2m_or_pat_by_credential_kind`、`agentcore_search_uses_the_search_port_with_sigv4`、`agentcore_agent_protocol_is_not_declared_in_p5`。live：`e2e::p5_g3_live::*`（langgraph、langflow、a2a 为 T0，agentcore 为 T2，microsoft_365_copilot 与 databricks_agent 为 T3）。
- [ ] **Step 2: CP 红灯。**
- [ ] **Step 3: 创建 crate、实现与装配，台账更新。**
- [ ] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite p5_g3`，`xtask deps` 单独运行，期望 PASS。
- [ ] **Step 5: 提交** `feat(agents): add the g3 agent platform chat adapters`。

### Task 41: G4 搜索批一（9 个，创建 `infra-providers-search`）

**Files:**
- Create: `crates/infra-providers-search/{Cargo.toml, src/{lib.rs, duckduckgo.rs, searxng.rs, searchapi.rs, google_pse.rs, bing_grounding.rs, dataforseo.rs, fastcrw.rs, firecrawl.rs, linkup.rs}}`
- Modify: 根 `Cargo.toml`、`xtask/src/deps.rs`
- Test: `tests/test_suite/suite/infra_providers/p5_g4.rs`

**Interfaces:**
- Consumes：Task 17 的 `SearchProvider`、`protocol::search`，Task 8 的装配入口，`SearchTier`、`ServiceUnit::SearchQueries { tier }`，`AzureAuth::token`（bing_grounding）。
- Produces：九个搜索适配器，鉴权各异（duckduckgo 无，searxng 无或 Bearer 且实例 URL 由 deployment 提供，searchapi 与 google_pse 为 API key 或 query，bing_grounding 为 Azure AD，dataforseo 为 Basic，其余 Bearer）。`search_provider`、`api_key`、`api_base` 不允许调用方覆盖（设计 §8.23.9）。免费额度不作用于 `/search` 路由（§8.23.9），本批不调用 Task 4 的 claim。

- [ ] **Step 1: 核对并写失败测试**：BT-M 通用用例（`g4`），另加 `g4_search_usage_counts_queries_not_results`、`g4_request_construction`（九个各一例，`FaultProxy` 捕获）、`searxng_instance_url_goes_through_url_policy`、`caller_cannot_override_provider_key_or_base`（改坏版本：请求体里的 `api_base` 生效必须失败）、`google_pse_key_in_query_never_reaches_logs_or_errors`、`dataforseo_basic_credentials_are_not_logged`、`search_result_count_is_capped_by_max_results_and_response_size`、`search_free_quota_does_not_apply_to_search_endpoints`、`tiered_pricing_selects_the_tier_by_max_results`。live：`e2e::p5_g4_live::*`（duckduckgo 与 searxng 为 T0，bing_grounding 为 T2，其余 T1）。
- [ ] **Step 2: CP 红灯。**
- [ ] **Step 3: 创建 crate、实现与装配，台账更新。**
- [ ] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite p5_g4`，`xtask deps` 单独运行，期望 PASS。
- [ ] **Step 5: 提交** `feat(search): add the g4 search providers`。

### Task 42: G5 搜索批二（9 个）

**Files:**
- Create: `crates/infra-providers-search/src/{nimble.rs, tavily.rs, exa_ai.rs, parallel_ai.rs, apiserpent.rs, tinyfish.rs, you_com.rs, serper.rs, brave.rs}`
- Modify: `crates/infra-providers-search/src/lib.rs`
- Test: `tests/test_suite/suite/infra_providers/p5_g5.rs`

**Interfaces:**
- Consumes：同 Task 41。
- Produces：九个搜索适配器，鉴权为 Bearer、`x-api-key`、`X-API-Key`、`X-API-KEY`、`X-Subscription-Token`（brave）。

- [ ] **Step 1: 核对并写失败测试**：BT-M 通用用例（`g5`），另加 `g5_search_usage_counts_queries_not_results`、`g5_request_construction`、`auth_header_names_are_exactly_the_declared_ones`（九个，大小写不同的头名不混用）、`caller_cannot_override_provider_key_or_base`、`search_result_count_is_capped_by_max_results_and_response_size`。live：`e2e::p5_g5_live::*`（T1）。
- [ ] **Step 2: CP 红灯。**
- [ ] **Step 3: 实现与装配，台账更新。**
- [ ] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite p5_g5`，期望 PASS。
- [ ] **Step 5: 提交** `feat(search): add the g5 search providers`。

### Task 43: G6 向量库批（6 个加 ragflow 的 vs，创建 `infra-providers-vector`）

**Files:**
- Create: `crates/infra-providers-vector/{Cargo.toml, src/{lib.rs, milvus.rs, mongodb.rs, pg_vector.rs, valkey.rs, opensearch.rs}}`、`crates/infra-providers-aws/src/s3_vectors.rs`、`crates/infra-providers-compat/src/native_services/ragflow_vector_stores.rs`
- Modify: 根 `Cargo.toml`、`xtask/src/deps.rs`、`crates/infra-providers-aws/src/lib.rs`、`crates/infra-providers-compat/specs/ragflow.toml`（声明 `vector_stores` 的 native 实现）
- Test: `tests/test_suite/suite/infra_providers/p5_g6.rs`

**Interfaces:**
- Consumes：P4 Task 14 的 `VectorStoresProvider` 与存储计量，Task 8、9，`UrlPolicy::check_ip`，`redis` 客户端（valkey）。
- Produces：milvus（Bearer），mongodb 与 pg_vector（Bearer，经 sidecar 服务），valkey（Redis 协议凭证），opensearch（SigV4 或 basic），s3_vectors（SigV4），ragflow 的 vs。向量库不跨 provider 复制，单个 deployment（§8.18.3 C 表）。valkey 的连接目标是租户可配的非 HTTP 地址，解析后每个地址都经 `UrlPolicy::check_ip`，组织 deployment 只能连公网。

- [ ] **Step 1: 核对并写失败测试**：BT-M 通用用例（`g6`），另加 `g6_collection_names_are_validated_before_use`（含注入字符串与路径穿越，改坏版本：拼接未校验名称必须失败）、`valkey_connection_target_goes_through_the_address_policy`（含解析后指向内网、IPv4 映射 IPv6，改坏版本：只检查主机名必须失败）、`vector_search_result_count_and_size_are_capped`、`sidecar_url_goes_through_url_policy`、`vector_store_is_pinned_to_a_single_deployment`、`opensearch_basic_and_sigv4_are_selected_by_credential_kind`、`ragflow_vector_store_calls_use_the_ragflow_credential_only`。live：`e2e::p5_g6_live::*`（milvus、mongodb、pg_vector、valkey、opensearch 为 T0，s3_vectors 为 T2）。
- [ ] **Step 2: CP 红灯。**
- [ ] **Step 3: 创建 crate、实现与装配，台账更新。**
- [ ] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite p5_g6`，`xtask deps` 单独运行，期望 PASS。
- [ ] **Step 5: 提交** `feat(vector): add the g6 vector store providers`。

---

## Part H：回写、收尾与补验

### Task 44: 设计、路线图、登记表、ADR 回写与阶段收尾验证

**Files:**
- Modify: `docs/superpowers/specs/2026-10-31-rust-rewrite-design.md`（§6.4 服务单位与 `service_tier` 与免费额度、§7.3.2 至 §7.3.7 实现期回写、§7.4.2 的 `[services.*]` 与 `native`、§7.4.6 落点、§7.3.8 之后新增各族费用上界矩阵小节、§8.2 与 §8.23.9 的免费额度锁顺序按 OD-14 的裁定、§8.16 两行、附录 A.1 各行状态与"凭证就绪"列、A.2-g05）、`docs/superpowers/plans/2026-11-01-rust-rewrite-roadmap.md`（P5 的入口与两层退出、P5 行备注、设计对照表 P5 行）、`docs/superpowers/live-acceptance-register.md`（G18 至 G21 与 T0 至 T3）、`docs/adrs/`（新增 ADR：免费额度锁顺序与结算内扣减、服务声明与 `native` 服务实现注册表、HF tokenizer 钉住与分发，编号取目录下一个空号，由控制方确认）、本计划（执行期裁定回写）
- Test: `tests/test_suite/suite/app/providers/p5_ledger.rs`（终态断言）

**Interfaces:**
- Consumes：全部前序任务的台账、spec 头部证据与测试报告。
- Produces：设计中的矩阵小节由各批 spec 与适配器头部注释的证据汇总而成，格式同 §7.3.8 的 P3 矩阵（每格带官方文档 URL 与核对日期，未核实的格写"未核实"并按 `Unboundable` 处理）；附录 A.1 每行状态为"实现中"并列出已验收端点（当前为空），deferred 行写承接阶段，vllm 的进程内推理与 `custom`、`deprecated_providers` 写"不适用（附理由）"；§8.2 锁顺序与 §8.23.9 的修订以 OD-14 的裁定为准。

- [ ] **Step 1: 写失败测试**：`ledger_has_no_not_started_rows_at_phase_exit`、`every_implemented_row_has_a_live_test_name_in_the_ledger_or_a_recorded_exception`（每个 implemented 行有对应 `e2e::p5_<b>_live::*` 或登记的例外，改坏版本：删掉一个 live 用例必须失败）、`ledger_total_is_215_and_family_counts_match_the_design`（68、50、20、18、59）。
- [ ] **Step 2: CP 红灯。**
- [ ] **Step 3: 完成回写与 ADR，修正台账终态。**
- [ ] **Step 4: 阶段收尾验证**：`cargo fmt --all -- --check`、`cargo clippy --profile release-fast --workspace --all-targets -- -D warnings`、`xtask sqlx-prepare --check`、`xtask zero-python`、`xtask deps`（单独运行）、`cargo build --profile release-fast --all-features`、`cargo test --profile release-fast --test test_suite` 全量一次，期望全部通过，live 用例按 E-LIVE-1 skip 且 `dist/test_suite/skipped.tsv` 列出全部 `e2e::p5_*_live::*`。`domain::cost::free_quota` 与 `domain::usage::service_tier` 的覆盖率按关键业务模块要求核对（目标 100%）。任务总结写明全量编译次数。
- [ ] **Step 5: 提交** `docs(p5): write back design, roadmap, register and adrs for the provider families`。

### Task 45: live 补验执行程序（无新代码，凭证到位后按层执行，欠账清偿）

**Files:**
- Create: `tests/test_suite/fixtures/replay/<provider>/**`（录制样本与 `batches/<batch_id>/manifest.toml`，ADR-036）
- Modify: `tests/test_suite/fixtures/provider_ledger.toml`、设计附录 A.1、`docs/superpowers/live-acceptance-register.md`

**Interfaces:**
- Consumes：P3 Task 30、33 的录制与回放基础设施（`LITELLM_TEST_MODE=record`、`xtask replay-import`、`replay-scan`、`ReplayUpstream`），adr_010 的 `N_min`，用户提供的凭证（只放 git 排除的 `test-env.local.sh`，不进对话、提交与日志）。
- Produces：每个 provider 一个录制批次，批次通过 `LITELLM_TEST_MODE=release` 回放后，该 provider 在台账与 A.1 的对应端点才可改为"已验收"。

- [ ] **Step 1: T0 层**：用户确认并安装自托管服务后，按附录 B 标 T0 的行逐个以 `LITELLM_TEST_MODE=record` 运行对应 `e2e::p5_<b>_live::*`，`replay-scan` 无 secret 后 `replay-import`，人工审阅批次，`release` 回放通过则登记。
- [ ] **Step 2: T1 层**：按批次顺序 C1 至 C6、D1 至 D4、E1、G1、G2、G4、G5、S1、S2、S6，每个批次用专用凭证或专用项目与关闭的时间窗，录制钩子在捕获时替换鉴权头，批次关闭 72 小时后取用量导出对账（adr_010 的 O2，无导出的 provider 只靠人工审阅）。
- [ ] **Step 3: T2 层**：F1、F2、G3 的 agentcore、G6 的 s3_vectors、S3、S4、S5，云账号用最小权限角色，RDS 之外的费用小项优先。
- [ ] **Step 4: T3 层**：chatgpt、github_copilot、databricks、databricks_agent、gigachat、sap、microsoft_365_copilot，device flow 需要人工在浏览器确认，录制内容入库前脱敏。
- [ ] **Step 5: 回写**：台账与 A.1 的状态只改已 `release` 回放通过的端点，未通过的保持"实现中"并在登记表保留欠账，P12 严格发布模式前必须清偿。本任务在凭证未到位期间不执行，不影响 P5 核心退出。

---

## 并行性说明

**依赖顺序**：1 先行，{2、3、5、6、7} 之间互不依赖可并行，4 依赖 1（与 2 无文件交集），8 依赖 7（台账）且是所有适配器批次的前置，9 依赖 8 与 P4 Task 2、4，10 依赖 9 与 P4 Task 12、16，11 依赖 9，12 依赖 1、8，13 依赖 8，{14、15、16} 依赖 8，17 依赖 P4 Task 4 的端口风格。批次：C 批依赖 7、13，C4 与 C6 另依赖 9，D 批依赖 7、8、9、13，D4 另依赖 14、16，E1 依赖 8，E2 依赖 13、14，F 批依赖 14、15 与 P3 Task 34 至 38 的适配器代码，G1、G2 依赖 8、9、10，G3 依赖 14、17，G4、G5 依赖 17，G6 依赖 9 与 P4 Task 14，S 批依赖 P3 Part B 代码、P4 Task 21b 至 21e 与 9、10，44 依赖全部代码任务，45 依赖凭证。

**可并行的轨道**（每条轨道一个 worktree，编译仍串行，共用一把 `lockf` 锁）：

| 轨道 | 任务 | 说明 |
|---|---|---|
| 计价与 usage | 2、3、4、5 | 只改 domain 与 settle，4 是唯一改 `infra-postgres/src/billing/settle.rs` 的任务，且受 OD-14 阻塞 |
| tokenizer | 6 | 只改 `infra-tokenizer` 与 `startup.rs` 的两处 |
| 引擎链 | 7、8、9、10、11、12、13 | 9、10、11 同改 `infra-providers-compat/src/{spec,validate,adapter}.rs`，严格串行 |
| 凭证提供者 | 14、15、16 | 各自新建文件，`infra-cloud-auth/src/lib.rs` 与 `ports/src/provider.rs` 为加法式，15 改 `ResolvedCredentials`（非加法，排在 8 之后，14、16 之前合并） |
| C 批 | 24 至 29 | 只新建 spec 与测试文件，彼此互不依赖，可并行 |
| D 批 | 30 至 33 | 只新建 spec 与钩子，共享 `quirks/mod.rs` 与 `lib.rs` 的注册行，可并行但合并时机械解冲突 |
| 原生与云批 | 34 至 37 | 各自新建适配器文件，`lib.rs` 加法式，可并行 |
| 媒体与工具类批 | 38 至 43 | 38、40、41、43 各创建一个新 crate，4 个创建者之间只共享根 `Cargo.toml` 与 `xtask/src/deps.rs` 的加法行 |
| S 批 | 18 至 23 | 18、19 同改 compat 的 spec 与钩子，串行，20 至 23 各自独立 |

**会冲突的共享文件**（"加法式"指只加 `mod`、`pub use`、注册行、members、依赖行，按 P1 流程机械合并后跑一次加锁的 `cargo check`）：
- `tests/test_suite/suite/app/mod.rs`、`tests/test_suite/suite/infra_providers/mod.rs`、`tests/test_suite/suite/main.rs`、`tests/test_suite/Cargo.toml`：全部任务，加法式。
- `crates/infra-providers-compat/src/lib.rs`（`BUILTIN_SPECS`）与 `src/quirks/mod.rs`（`mod` 行与 `BUILTIN_QUIRKS` 的 `phf_map!`）：C、D、S1、S2、G1、G2 的 `aiml` 与 `assemblyai` 都加行，加法式，按 id 字母序插入，冲突取并集后重排。
- `crates/infra-providers-compat/src/services.rs` 的 `SERVICE_IMPLS`：9 建立，19、43 追加，加法式。
- `crates/infra-providers-compat/src/{spec.rs, validate.rs, adapter.rs}`：只有 3、9、10、11、12 改动，**批次任务不得修改这三个文件**，需要引擎改动时停下报告，另开引擎任务。
- `tests/test_suite/fixtures/provider_ledger.toml`：每批改自己的行，行不重叠，冲突取并集。
- `crates/ports/src/provider.rs`：8、13、15、17 非加法改动，顺序 8、13、15、17。
- `crates/infra-postgres/src/billing/settle.rs`、`crates/ports/src/billing.rs`、`crates/app/src/billing/mod.rs`：只有 4 改动。
- `scripts/schema.sql`、`.sqlx/`：只有 1 改动，合入后其余任务只用不改，确需改 DDL 时先停下报告。
- `Cargo.lock`、根 `Cargo.toml`、`xtask/src/deps.rs`：6（tokenizers）、15（RSA）、38、40、41、43（新 crate）各加依赖或 members，按加法合并后重新生成 lock，冲突取并集。
- `config/litellm.example.toml`：6、11、16 各加一节，加法式。
- `crates/app/src/inference/{mod.rs, services.rs, pipeline.rs, attempt.rs, settle.rs}` 与 `tests/test_suite/suite/app/inference/rig.rs`：**本阶段不改**，需要改动时停下报告。
- `crates/server/src/{startup.rs, config.rs, providers.rs}`：8 改 `providers.rs`，6 与 16 各改 `startup.rs` 与 `config.rs` 的一处，其余任务经各族 crate 的装配函数注册，不改 server。

**依赖录制与 live 的内容**：全部批次的响应字节、流式聚合与计费条款（R 类，登记欠账）。**可用本机请求捕获、桩与文档夹具完整覆盖的部分**：请求构造、`base_url` 与 URL 安全、凭证注入、错误分类、`proven_zero` 声明、cost_unbounded、结算算术、免费额度并发、令牌刷新与单飞、spec 加载与信任、台账一致性。

## 开放决策

下列事项设计没有明确判据，计划不自行发明，需要设计方决定。每项给出推荐，推荐值是各任务当前的执行依据，设计方否决时按否决结果改任务。

| # | 事项 | 影响任务 | 推荐与理由 |
|---|---|---|---|
| OD-1 **[待设计方决定]** | P5 是否沿用 P3 D1 的两层退出：核心退出（本机 L、D 类用例全过）与 P5 退出（另加全部 R 类在 release 模式通过）。路线图 P5 退出写"全部 provider 录制回放通过"，而用户尚未提供任何 provider 付费凭证 | 全部、44、45 | 推荐沿用。理由：与 P3 同形，凭证缺失不应阻塞后续阶段，A.1 行如实保持"实现中" |
| OD-2 **[待设计方决定]** | `SearchProvider` 端口、`protocol::search` 与 18 个搜索适配器归 P5 还是 P9。路线图把 search 端点归 P9，A.1 把 22 个 search provider 的适配器列入 P5 的行，P4 Task 4 的端口清单没有 `SearchProvider` | 17、32、41、42、40、19 | 推荐端口与适配器归 P5，`/v1/search` 路由、`search_tools` 资源与 grants 归 P9。理由：A.1 的行需要适配器才能验收，P9 不能在没有端口的情况下交付适配器 |
| OD-3 **[待设计方决定]** | 11 个不在 P5 实现的 A.1 行的承接：decisions 6 行与混合行的 `dec` 端点（P9，对应 P4 OD-3）、sandbox 2 行（P7）、cursor（P4 OD-2）、pydantic_ai_agents 与各行的 `a2a`、`agent` 端点（P9 的 A2A registry）、transcribe 与各行的 `pt` 端点（P4 Task 24 至 26）、RAG（`ragi/ragq`，P9）、litellm_proxy 的 skills（P9）、cloudflare 的 `extr`（P9，§8.23.3） | 附录 B、44 | 推荐按附录 B 的"承接备注"执行，路线图对照表同步。理由：这些端点的消费方在各自阶段，P5 无法独立验收 |
| OD-4 **[待设计方决定]** | 文本输入字符计量是否复用 `TtsCharacters`。`input_cost_per_character` 在目录里只有一个字段，`TtsCharacters` 已映射到 `Input(Character)` | 2 | 推荐新增 `TextCharsIn` 与 `TextCharsOut`，`TextCharsIn` 与 `TtsCharacters` 映射到同一 `Meter`，`metered` 对同 meter 求和，二者同时非零按 `AmbiguousMeter` 拒绝。理由：保持 `TtsCharacters` 的既有持久化名与调用点不变，又让 chat 文本字符计价有语义清晰的来源 |
| OD-5 **[待设计方决定]** | `BrowserOpen` 与 `AdditionalResult` 的上游用量来源。设计只写"由适配器填充"，内嵌目录快照中这两个价格字段的条目数为 0，A.1 没有任何 provider 标注它们 | 2 | 推荐本阶段只落地计量单位与 `apply` 映射并用构造的目录条目覆盖，适配器填充推迟到目录出现这些价格字段且有 provider 文档依据时。理由：没有依据就填充等于发明计量来源 |
| OD-6 **[待设计方决定]** | `service_tier` 的映射细节。设计写"`default`/`auto` 映射 Standard、`scale`/`flex`/`priority` 按 §6.4"，§6.4 没有给 `scale`。参考实现 `litellm/litellm_core_utils/llm_cost_calc/utils.py:95-103` 的映射表只有 `flex`、`balanced`、`priority`、`fast`（映射为 priority）、`ultrafast`，`scale` 不在表中，等价按标准价。另外请求要 `priority` 而响应缺失或为 `default` 时以哪个为准 | 3 | 推荐 `scale` 与未知值按 Standard 并记 WARN，缺失为 Standard，以响应顶层为准（设计 Phase 0 终审 M3），`fast` 是否映射 Priority 由设计方确认（参考实现有，当前 `domain::usage::ServiceTier` 无该字面量）。理由：与参考实现和设计文字一致，计费以上游实际执行的档位为准 |
| OD-7 **[待设计方决定]** | HF tokenizer 的来源与分发：`tokenizer.json` 如何获取与许可，编译进二进制还是运行时按目录加载，golden 如何生成（零 Python 规则下一次性外部工具的使用边界），首批钉哪些模型 | 6 | 推荐运行时按 `[tokenizers] dir` 加载并核对钉死的 sha256，不编译进二进制（体积与许可），golden 由一次性外部工具生成，工具名与版本入档，生成脚本不入仓。首批只钉能取得可验证 golden 的模型，其余 spec 保持 `context_window`。理由：不发明未经验证的 tokenizer 对应关系，错误的 tokenizer 会让输入上界偏小而放行超额请求 |
| OD-8 **[待设计方决定]** | `provider-specs` 证明的管理 API（`POST /admin/v1/provider-specs/{id}/attestations`）归 P5 还是 P10 | 12 | 推荐 P5 交付 repo、领域规则、加载器与违约处理，路由归 P10。理由：管理 API 统一在 P10 |
| OD-9 **[待设计方决定]** | 官方文档示例载荷夹具（D 类）能否支撑把"响应解析与 usage 归一化"记入核心退出。路线图与 P3 都要求 provider 行为只来自真实录制或 live | 全部批次 | 推荐可以记入核心退出，但行状态仍为"实现中"。理由：D 类夹具逐字取自官方文档并注明来源，只证明本仓库对文档所写形态的处理，不声称真实字节，没有它们则无凭证期间响应解析没有任何本机验证 |
| OD-10 **[待设计方决定]** | 路线图 P5 入口要求"该家族费用上界能力矩阵已确认"。约 200 个 provider 逐一核对官方文档工作量大，且部分文档缺失 | 18 至 43、44 | 推荐每批 Step 1 对批内 provider 取证，有证据的格写入 spec 头部注释，无证据的格取保守值（硬预算下 `Unboundable`）并在台账标"矩阵未核实"，"已验收"要求矩阵有据或附理由。理由：失败关闭，不借用同类 provider 的值，核对工作随批次摊开而不是阻塞入口 |
| OD-11 **[待设计方决定]** | 15 个样板 provider 在 P3、P4 之后剩余的原生端点（Task 18 至 23）归 P5。P3 写"其余原生端点随 P4"，P4 OD-1 只覆盖 openai、google、anthropic 的部分适配器 | 18 至 23 | 推荐归 P5 的 S 批。理由：A.1 的行要求全部原生端点验收，P4 没有承接者 |
| OD-12 **[待设计方决定]** | `openai_like` 的"鉴权可配"如何表达。spec 的 `auth.header` 与 `format` 是 spec 内容，不是 deployment 参数，§7.4.7 不允许 deployment 覆盖鉴权 | 29、12 | 推荐内置 `openai_like` 只用 `Authorization: Bearer`，`base_url_override = "deployment"`，自定义头名通过 Task 12 的追加 spec（`unverified`，硬预算下不可用）表达。理由：不放宽 §7.4.7 的覆盖边界 |
| OD-13 **[待设计方决定]** | 免费额度计数键的两个空缺：目录 `shared_group` 缺省时的键，调用没有 `credential_id`（BYOK 请求级凭证）时是否给折扣。快照中 47 条条目全部带 `shared_group` | 1、4 | 推荐 `shared_group` 缺省取目录模型 id，无 `credential_id` 不给折扣（按全价记账）。理由：快照事实上不会触发第一个分支，第二个分支没有计数主体，不给折扣不会少记金额 |
| OD-14 **[待设计方决定]** | 免费额度的结算事务锁顺序与金额依赖的矛盾：§8.2 把 `free_quota_counters` 排在 `budget_accounts` 之后，但扣减量决定结算金额，而金额是更新 `budget_accounts` 的输入 | 4、44 | 推荐含 claim 的结算事务把 `free_quota_counters`（按主键排序）放在 `budget_accounts` 之前，并回写 §8.2。理由：只有含 claim 的结算事务触及该表，且它们一律先锁计数表再锁预算账户，不存在先持有预算账户再请求计数表的事务，因此不成环。备选是在持有预算账户锁之后读计数表并重算，需要二次更新或接受金额与计数不一致，复杂且易错。**设计方裁定前 Task 4 的事务部分不得合入** |
| OD-15 **[待设计方决定]** | 上游自报费用（edenai 的 `x-edenai-cost` 头、openrouter 的 usage 费用字段、xai 的 `cost_in_usd_ticks`、opencode_go 的上游报价、amazon_nova 的自有成本计算）是否参与结算 | 19、30、32 | 推荐不参与结算，金额一律由目录价格与归一化 usage 计算（§6.4 `Cost = price.apply(usage)`），上游自报值只作为 evidence 记录供事后核对。理由：设计没有采信上游报价的规则，采信会让可被上游改变的数字进入账本 |

## 设计 ↔ 计划对照表

### 正向（设计条目 → 任务）

| 设计条目 | 内容 | 任务 |
|---|---|---|
| §6.4 Usage 服务计量扩展（Phase 0 Task 17 转来） | 文本输入输出字符、输入图片张数、输出像素、`BrowserOpen`、`AdditionalResult`、输出视频 token | 2（单位与映射），适配器填充随各批，OD-4、OD-5 |
| §6.4 `service_tier`（Phase 0 终审 M3） | 响应顶层归一化 | 3，各批的 `<b>_stream_usage_modes` 与适配器设置 |
| §6.4 `search_free_requests` | 免费额度，PG 计数，结算内扣减，`free_units` | 1、4，OD-13、OD-14 |
| §6.4 `training_cost_per_token` | 覆盖价 | 5（键解析），P4 Task 19（端点），S3、S5（azure、vertex 的 ft） |
| §6.4 目录字段到计量单位映射（余项） | 价格目录价格键的覆盖 | 2、5 |
| §7.3.1 盘点口径 | 215 个 provider 与 17 个非 provider | 7（台账 215 行）、附录 B、44 |
| §7.3.2 家族与判定规则 | 五个家族的实现方式 | 纯配置 24 至 29，有差异 30 至 33，原生 34、35，云鉴权 36、37，媒体与工具类 38 至 43 |
| §7.3.3 原生端点与桥接区分、`extra_endpoints` | 显式声明端点、价格校验 | 9、10（spec 声明），11（`check_extra_endpoints`） |
| §7.3.4 变体与别名 | 别名表，变体表达为 `protocol` | 13，24、26、28、35、36、37（变体行） |
| §7.3.5 非常规鉴权的凭证类型 | `oauth_device`、`oauth_client_credentials`、`ibm_iam`、`oci_api_key`、`gdch_service_account`、`workload_identity` | 8（分发）、14、15、16 |
| §7.3.6 不适用部分 | vllm 进程内、petals 库模式、custom、deprecated_providers | 31（vllm）、34（petals）、44（A.1 回写） |
| §7.3.7 非 provider 条目 | 17 个名称 | 7（台账不含）、44（A.1 末表） |
| §7.3.8 验收与样板 | 15 个样板 | P3，剩余端点 18 至 23 |
| §7.4.1 至 §7.4.5、§7.4.7 | spec 适用范围、schema、校验、钩子、结算契约、deployment 覆盖 | P3，增量 9、10、11，各批 |
| §7.4.6 运行时追加 spec | `spec_dirs`、last-good、`unverified`、`attested` | 1、12，OD-8 |
| §8.16 provider OAuth 令牌刷新 | 按令牌过期时间 | 16 |
| §8.16 上游模型信息刷新 | `remote_model_info`，300 秒，每实例 | 11 |
| §8.18.3 A 表 images、audio、rerank、OCR、moderations 的 provider | Call 形态各族 | 9、18 至 23、38、39 |
| §8.18.3 A 表 search 的 provider | `SearchProvider` | 17、19、32、40、41、42 |
| §8.18.3 B 表 realtime 的 provider | 各族 provider 的会话适配器 | 19（xai）、21（bedrock）、33（meta）、39（soniox） |
| §8.18.3 C 表 files、vector stores 的 provider | Resource 形态 | 10、20 至 22、43 |
| §8.18.3 D 表 batches、fine-tuning、video 的 provider | AsyncJob 形态 | 10、19 至 23、39、5 |
| §17 各族费用上界矩阵 | P5 入口确认 | 各批 Step 1，44 汇总，OD-10 |
| ADR-032（声明式 provider spec） | 引擎增量与追加 | 9 至 12、44 |
| 附录 A.1 家族统计（68、50、20、18、59） | 逐行逐族 | 附录 B 逐行对应任务，7 与 44 的计数门禁 |
| 附录 A.2-g05 的 provider 覆盖 | 图像、音频、视频、OCR | 9、20 至 23、38、39 |
| P3 E-T23-1 | tokenizer 生产映射恒 None | 6 |
| P3 D35 | 上游模型信息刷新推迟到 P5 | 11 |
| P3 D28、ADR-032 的目录固定 | 新增内置 spec 随目录版本固定 | 各 spec 批 Step 4 的 `infra_postgres::catalog` |
| 路线图 P5 入口（凭证与录制、矩阵确认） | 两层退出 | 验收策略、OD-1、45 |
| 路线图 P5 退出（A.1 全部行已验收或不适用，release 回放通过） | R 类 | 45，核心退出之外不可达（OD-1） |
| live-acceptance-register G16 | provider 凭证 | 验收策略的分层，44 追加 G18 至 G21 |

### 反向（任务 → 设计条目）

| 任务 | 设计条目 |
|---|---|
| 1 | §9（新表）、§6.4 免费额度、§8.23.9、§7.4.6 |
| 2 | §6.4 Usage 服务计量扩展 |
| 3 | §6.4 `service_tier`，Phase 0 终审 M3 |
| 4 | §6.4 `search_free_requests`、§8.2 锁顺序、§8.23.9 |
| 5 | §6.4 `training_cost_per_token`、§8.18.3 D 表 fine-tuning |
| 6 | §7.4.3 规则 8、§12 tokenizer 行，P3 E-T23-1、D33 |
| 7 | §7.3.1、附录 A.1（机器可检查副本） |
| 8 | §7.2、§8.13、§7.3.5（凭证类型分发） |
| 9、10 | §7.4.2、§7.3.3、§8.18.3 A、C、D 表（spec 声明），ADR-032 |
| 11 | §7.3.3 `extra_endpoints`、§8.16 上游模型信息刷新，P3 D35 |
| 12 | §7.4.6 |
| 13 | §7.3.4 |
| 14、15、16 | §7.3.5、§8.16 令牌刷新 |
| 17 | §7.2、§8.18.3 A 表 search、§8.23.9 |
| 18 至 23 | §7.3.8、A.1 样板行的剩余端点，§8.18.3 各表 |
| 24 至 29 | §7.3.2 纯配置家族，A.1 对应行 |
| 30 至 33 | §7.3.2 有差异家族，§7.4.4，A.1 对应行 |
| 34、35 | §7.3.2 原生协议家族，§7.5.1 R2，A.1 对应行 |
| 36、37 | §7.3.2 云鉴权家族，§7.3.5，A.1 对应行 |
| 38 至 43 | §7.3.2 媒体与工具类家族，§8.18.3 各表，A.1 对应行 |
| 44 | §7.3 各节、§7.4.2、§8.2、§8.16、§17、附录 A.1，路线图 P5 节，登记表 |
| 45 | 路线图 P5 退出，登记表，adr_010 |

### 核对范围与结论

**核对范围**：路线图 P5 节（目标、覆盖、入口、退出）与设计对照表 P5 行（§6.4 免费额度与训练覆盖价、§7.3 至 §7.3.7、§7.4.6、§8.18.3、A.1、A.2-g05）；设计 §6.4 全节、§7.3.1 至 §7.3.8 全文（含矩阵与证据表）、§7.4.1 至 §7.4.7 全文、§8.16 的两行、§8.18.3 的 A、B、C、D 表、§8.23.9、§8.2 锁顺序、§17、附录 A.1 全部 215 行；P3 计划的文件结构、Task 11、11b、32、34 至 39 与执行期裁定 D13、D14、D28、D30、D33、D35、D42、D45、E-T10-1、E-T11-1、E-T11-2、E-T11b-1、E-T11b-2、E-T21-1、E-T23-1、E-LIVE-1；P4 计划的 Task 2、3、4、4b、14、17、19、21b 至 21e、24 至 26、并行性说明与 OD-1 至 OD-14；live-acceptance-register 全文；真实代码（`infra-providers-compat`、`infra-providers-native`、`infra-providers-core`、`infra-tokenizer`、`ports::provider`、`domain::{usage, cost, credential, router::policy}`、`app::jobs`、`server::{providers, startup}`、`infra-cloud-auth`、`scripts/schema.sql`、内嵌目录快照、`tests/test_suite/src`）。

**机器核对**：附录 B 由 A.1 的 215 行逐行生成（不是手抄），核对结果为：215 个 id 无重复，与 A.1 的 id 集合相等，家族计数 68、50、20、18、59 与 §7.3.2 一致；批次任务（24 至 43）覆盖 189 行，另 15 行为 P3 样板（其中 13 行的剩余端点在 S1 至 S6，openai 与 ollama 无余项，ollama 仅剩 dec 归 P9）、11 行为 deferred，189 加 15 加 11 等于 215，每行恰好出现在一个主任务栏；各批 provider 数为 C1 12、C2 12、C3 11、C4 13、C5 12、C6 8、D1 13、D2 9、D3 11、D4 11、E1 7、E2 8、F1 8、F2 6、G1 10、G2 8、G3 6、G4 9、G5 9、G6 6。

**结论**：正向与反向各条均有对应任务，无遗漏，无超范围。有 4 处显式拆出（不排任务或由其他阶段承接）：decisions 与 a2a、agent、RAG、skills、extr、pt 等端点（OD-3）、sandbox 与 cursor（OD-3）、`/v1/search` 路由与 `search_tools` 资源（P9，OD-2）、证明管理 API（P10，OD-8）。**设计矛盾 1 处**：免费额度的锁顺序与金额依赖（OD-14，阻塞 Task 4 事务部分）。**不一致 2 处**：A.1 的 vllm 行把"HTTP 部分按 hosted_vllm 实现"与进程内推理不适用写在同一行，计划按 §7.3.6 处理为"部分不适用"并写入台账 `note`；路线图 P5 覆盖写"HF tokenizer（随需要它的 provider 家族）"，设计没有列出哪些家族需要，Task 6 只落地机制并要求取证后钉住（OD-7）。

### writing-plans 自审

（1）覆盖：对照表无空行，A.1 逐行在附录 B。（2）步骤：每步一个可检查动作，签名与测试名已定，批次任务引用"批次任务通用约定"的用例命名而不是重复列出，未写函数体。（3）类型一致：`CredentialSource` 在 Task 8 定义，Task 12、14、15、16 消费，`ServiceUnit` 新变体在 Task 2 定义，Task 4、5、9、10 引用，`SearchProvider` 在 Task 17 定义，Task 19、32、40、41、42 消费，`SpecService` 与 `SERVICE_IMPLS` 在 Task 9 定义，Task 10、19、43 消费，`FreeQuotaClaim` 在 Task 4 定义。引用的 P4 符号均标"P4 新增"，引用的 P3 符号逐个核对过存在。（4）Review Focus 五条均在所属任务 Step 1 有对应测试名。（5）比例：设计中 P5 直接范围是附录 A.1 的 215 行加约 10 个小节，本计划的体量主要来自两张对照表、开放决策与逐行附录，代码块只有目录树，无函数体。

---


## 附录 A：批次与家族汇总

| 批次 | 任务 | 行数 | 家族 | 实现方式 | 补验层（批内主要层，逐行见附录 B） |
|---|---|---|---|---|---|
| S1 | 18 | 5 个样板 | 有差异（P3 样板） | 改内置 spec 加服务声明 | T1 |
| S2 | 19 | 3 个样板 | 有差异（P3 样板） | 编译期注册的服务实现 | T1 |
| S3 | 20 | 2 个样板 | 云鉴权（P3 样板） | azure 与 azure_ai 原生适配器 | T2 |
| S4 | 21 | 1 个样板 | 云鉴权（P3 样板） | bedrock 原生适配器 | T2 |
| S5 | 22 | 2 个样板 | 云鉴权与原生（P3 样板） | vertex_ai 与 gemini 原生适配器 | T2 与 T1 |
| S6 | 23 | 2 个样板 | 原生（P3 样板） | anthropic 与 cohere 原生适配器 | T1 |
| C1 | 24 | 12 | OpenAI 兼容·纯配置 | spec | T1 |
| C2 | 25 | 12 | OpenAI 兼容·纯配置 | spec | T1 |
| C3 | 26 | 11 | OpenAI 兼容·纯配置 | spec | T1 |
| C4 | 27 | 13 | OpenAI 兼容·纯配置 | spec | T1 |
| C5 | 28 | 12 | OpenAI 兼容·纯配置 | spec | T0、T1 |
| C6 | 29 | 8 | OpenAI 兼容·纯配置 | spec | T0、T1 |
| D1 | 30 | 13 | OpenAI 兼容·有差异 | spec 加 quirks 钩子 | T1（含少量 T0） |
| D2 | 31 | 9 | OpenAI 兼容·有差异 | spec 加 quirks 钩子 | T0 为主 |
| D3 | 32 | 11 | OpenAI 兼容·有差异 | spec 加 quirks 钩子 | T1（含少量 T0） |
| D4 | 33 | 11 | OpenAI 兼容·有差异 | spec 加 quirks 钩子 | T1 与 T3 |
| E1 | 34 | 7 | 原生协议 | 原生适配器 | T1（含少量 T0） |
| E2 | 35 | 8 | 原生协议 | 原生适配器 | T1、T2、T3 |
| F1 | 36 | 8 | 云鉴权 | 原生适配器加云凭证 | T2 |
| F2 | 37 | 6 | 云鉴权 | 原生适配器加云凭证 | T2 |
| G1 | 38 | 10 | 媒体与工具类 | 媒体适配器 | T0、T1、T2 |
| G2 | 39 | 8 | 媒体与工具类 | 媒体适配器 | T1、T2 |
| G3 | 40 | 6 | 媒体与工具类 | agent 平台适配器 | T0、T2、T3 |
| G4 | 41 | 9 | 媒体与工具类 | 搜索适配器 | T0、T1、T2 |
| G5 | 42 | 9 | 媒体与工具类 | 搜索适配器 | T1 |
| G6 | 43 | 6 | 媒体与工具类 | 向量库适配器 | T0 与 T2 |
| 不实现 | 无 | 11 | 媒体与工具类 | 承接阶段 P4、P7、P9 | 无 |

## 附录 B：附录 A.1 逐行清单（215 行，家族与实现方式可核对）

来源为设计附录 A.1 的 215 行（`provider`、`家族`、`原生端点`、`鉴权` 四列逐字取自 A.1，由 A.1 表格生成而非手抄），"实现方式"列按家族与 Rust crate 列推出，"任务"列是本计划的承接任务，"补验层"见验收策略，"承接备注"列出该行中不在 P5 实现的端点及其承接阶段。"P3 样板已实现"的行，其剩余端点见任务列。

### B.1 OpenAI 兼容·纯配置（68 行）

| provider | 原生端点（A.1） | 鉴权 | 实现方式 | 任务 | 补验层 | 承接备注 |
|---|---|---|---|---|---|---|
| `abliteration` | chat | Bearer | spec | Task 24（C1） | T1 | 无 |
| `ai21` | chat | Bearer | spec | Task 24（C1） | T1 | 无 |
| `ai21_chat` | chat | Bearer | spec（别名 ai21） | Task 24（C1） | T1 | 无 |
| `aiand` | chat, resp, msg | Bearer | spec | Task 27（C4） | T1 | 无 |
| `aihubmix` | chat | Bearer | spec | Task 24（C1） | T1 | 无 |
| `anyscale` | chat | Bearer | spec | Task 24（C1） | T1 | 无 |
| `apertis` | chat | Bearer | spec | Task 24（C1） | T1 | 无 |
| `cerebras` | chat | Bearer | spec | Task 24（C1） | T1 | 无 |
| `charity_engine` | chat | Bearer | spec | Task 24（C1） | T1 | 无 |
| `chutes` | chat | Bearer | spec | Task 24（C1） | T1 | 无 |
| `clf_ai_gateway` | chat | Bearer | spec | Task 24（C1） | T1 | 无 |
| `cognition` | chat | Bearer | spec | Task 24（C1） | T1 | 无 |
| `coralbricks` | chat, resp, msg | Bearer | spec | Task 27（C4） | T1 | 无 |
| `cortecs` | chat, resp, msg | Bearer | spec | Task 27（C4） | T1 | 无 |
| `crusoe` | chat | Bearer | spec | Task 24（C1） | T1 | 无 |
| `custom_openai` | chat, tc | Bearer | spec（通用别名） | Task 28（C5） | T1 | 无 |
| `darkbloom` | chat | Bearer | spec | Task 25（C2） | T1 | 无 |
| `datarobot` | chat | Bearer | spec | Task 25（C2） | T1 | 无 |
| `empiriolabs` | chat, resp | Bearer | spec | Task 27（C4） | T1 | 无 |
| `empower` | chat | Bearer | spec | Task 25（C2） | T1 | 无 |
| `featherless_ai` | chat, tc | Bearer | spec | Task 28（C5） | T1 | 无 |
| `galadriel` | chat | Bearer | spec | Task 25（C2） | T1 | 无 |
| `github` | chat | Bearer | spec | Task 25（C2） | T1 | 无 |
| `gmi` | chat | Bearer | spec | Task 25（C2） | T1 | 无 |
| `gradient_ai` | chat | Bearer | spec | Task 25（C2） | T1 | 无 |
| `helicone` | chat | Bearer | spec | Task 25（C2） | T1 | 无 |
| `hostinger_router` | chat, emb（模型级：claude-sonnet-5→msg；gpt-5.2→resp） | Bearer | spec | Task 29（C6） | T1 | 无 |
| `hyperbolic` | chat, tc | Bearer | spec | Task 28（C5） | T1 | 无 |
| `inception` | chat | Bearer | spec | Task 25（C2） | T1 | 无 |
| `inferenceapis` | chat, resp, msg | Bearer | spec | Task 27（C4） | T1 | 无 |
| `kyma` | chat | Bearer | spec | Task 25（C2） | T1 | 无 |
| `lambda_ai` | chat, tc | Bearer | spec | Task 28（C5） | T1 | 无 |
| `libertai` | chat | Bearer | spec | Task 25（C2） | T1 | 无 |
| `llamafile` | chat, tc | 无 / Bearer | spec | Task 28（C5） | T0 | 无 |
| `llamagate` | chat | Bearer | spec | Task 25（C2） | T1 | 无 |
| `lm_studio` | chat, emb, dec | 无 / Bearer | spec | Task 29（C6） | T0 | dec 归 P9 |
| `maritalk` | chat | Bearer | spec | Task 26（C3） | T1 | 无 |
| `meta_llama` | chat, tc | Bearer | spec | Task 28（C5） | T1 | 无 |
| `morph` | chat | Bearer | spec | Task 26（C3） | T1 | 无 |
| `nano-gpt` | chat, tc | Bearer | spec（别名 nanogpt） | Task 28（C5） | T1 | 无 |
| `nanogpt` | chat, tc | Bearer | spec | Task 28（C5） | T1 | 无 |
| `nebius` | chat, tc, emb | Bearer | spec | Task 28（C5） | T1 | 无 |
| `neosantara` | chat, resp | Bearer | spec | Task 27（C4） | T1 | 无 |
| `novita` | chat, emb, rerank | Bearer | spec | Task 29（C6） | T1 | 无 |
| `nscale` | chat, img | Bearer | spec | Task 29（C6） | T1 | 无 |
| `openai_like` | chat, emb, msg, resp, pt | 可配 | spec | Task 29（C6） | T0 | pt 归 P4 Task 24-26 |
| `openinfer` | chat, resp, msg | Bearer | spec | Task 27（C4） | T1 | 无 |
| `parasail` | chat, resp | Bearer | spec | Task 27（C4） | T1 | 无 |
| `pinstripes` | chat, resp | Bearer | spec | Task 27（C4） | T1 | 无 |
| `poe` | chat | Bearer | spec | Task 26（C3） | T1 | 无 |
| `prism` | chat, resp, msg | Bearer | spec | Task 27（C4） | T1 | 无 |
| `publicai` | chat | Bearer | spec | Task 26（C3） | T1 | 无 |
| `refuseless` | chat, resp | Bearer | spec | Task 27（C4） | T1 | 无 |
| `reka` | chat | Bearer | spec | Task 26（C3） | T1 | 无 |
| `sarvam` | chat | api-subscription-key | spec | Task 29（C6） | T1 | 无 |
| `scaleway` | chat, stt, rerank | Bearer | spec | Task 29（C6） | T1 | 无 |
| `scx-ai` | chat | Bearer | spec | Task 26（C3） | T1 | 无 |
| `streamlake` | chat | Bearer | spec | Task 26（C3） | T1 | 无 |
| `synthetic` | chat | Bearer | spec | Task 26（C3） | T1 | 无 |
| `tensormesh` | chat, resp | Bearer | spec | Task 27（C4） | T1 | 无 |
| `text-completion-inception` | tc | Bearer | spec（变体 inception） | Task 28（C5） | T1 | 无 |
| `v0` | chat, tc | Bearer | spec | Task 28（C5） | T1 | 无 |
| `venice` | chat | Bearer | spec | Task 26（C3） | T1 | 无 |
| `veniceai` | chat | Bearer | spec（别名 venice） | Task 26（C3） | T1 | 无 |
| `wandb` | chat, tc | Bearer | spec | Task 28（C5） | T1 | 无 |
| `xiaomi_mimo` | chat | Bearer | spec | Task 26（C3） | T1 | 无 |
| `xinference` | chat, img | 无 / Bearer | spec | Task 29（C6） | T0 | 无 |
| `zerogpu` | chat, resp | Bearer | spec | Task 27（C4） | T1 | 无 |

### B.2 OpenAI 兼容·有差异（50 行）

| provider | 原生端点（A.1） | 鉴权 | 实现方式 | 任务 | 补验层 | 承接备注 |
|---|---|---|---|---|---|---|
| `amazon_nova` | chat | Bearer | spec + quirks | Task 30（D1） | T1 | 无 |
| `baseten` | chat, model_info | Bearer（`Api-Key`） | spec + quirks | Task 31（D2） | T1 | 无 |
| `bigmodel` | chat, msg, resp | Bearer / x-api-key | spec + quirks（zai 子类） | Task 30（D1） | T1 | 无 |
| `chatgpt` | resp, chat（经 resp） | OAuth device flow（ChatGPT 订阅） | spec + quirks | Task 33（D4） | T3 | 无 |
| `clarifai` | chat, model_info | Bearer（PAT） | spec + quirks | Task 31（D2） | T1 | 无 |
| `cloudflare` | chat, dec, extr | Bearer（account 级 URL） | spec + quirks | Task 32（D3） | T1 | dec 归 P9、extr 归 P9（§8.23.3） |
| `codestral` | chat（mistral 形）, tc（FIM） | Bearer | spec + quirks | Task 32（D3） | T1 | 无 |
| `cometapi` | chat, emb, img | Bearer | spec + quirks | Task 32（D3） | T1 | 无 |
| `compactifai` | chat | Bearer | spec + quirks | Task 30（D1） | T1 | 无 |
| `dashscope` | chat, msg, emb, rerank, img, imgedit, tts, video | Bearer | spec + quirks | Task 33（D4） | T1 | 无 |
| `databricks` | chat, msg（Claude 原生）, resp, emb, dec | PAT / OAuth M2M（client secret） | spec + quirks | Task 33（D4） | T3 | dec 归 P9 |
| `deepinfra` | chat, rerank | Bearer | spec + quirks | Task 30（D1） | T1 | 无 |
| `deepseek` | chat, msg（`/anthropic`）, search | Bearer | P3 样板已实现 | P3、Task 19（S2，search） | T1 | search 经 Task 17 的 SearchProvider |
| `docker_model_runner` | chat | 无 / Bearer | spec + quirks | Task 31（D2） | T0 | 无 |
| `edenai` | chat, msg, resp, emb, img, stt, tts, video, model_info | Bearer | spec + quirks | Task 32（D3） | T1 | 无 |
| `fireworks_ai` | chat, tc, resp, emb, rerank, dec, model_info | Bearer | P3 样板已实现 | P3、Task 18（S1） | T1 | dec 归 P9 |
| `friendliai` | chat | Bearer | spec + quirks | Task 30（D1） | T1 | 无 |
| `github_copilot` | chat, msg（Claude）, resp, emb | OAuth device flow（GitHub）→ Copilot token | spec + quirks | Task 33（D4） | T3 | 无 |
| `groq` | chat, stt, tts | Bearer | P3 样板已实现 | P3、Task 18（S1） | T1 | 无 |
| `heroku` | chat | Bearer | spec + quirks | Task 30（D1） | T1 | 无 |
| `hosted_vllm` | chat, resp, emb, rerank, stt, imgedit, video, files, dec, pt, model_info | Bearer（可选） | spec + quirks | Task 31（D2） | T0 | dec 归 P9、pt 归 P4 Task 24-26 |
| `huggingface` | chat, emb, rerank | Bearer | spec + quirks | Task 31（D2） | T1 | 无 |
| `lemonade` | chat, model_info | Bearer（可选） | spec + quirks | Task 31（D2） | T0 | 无 |
| `litellm_proxy` | chat, resp, img, imgedit, skills, model_info | Bearer | spec + quirks | Task 31（D2） | T0 | skills 归 P9 |
| `manus` | resp, files | Bearer | spec + quirks | Task 33（D4） | T1 | 无 |
| `meta` | chat, resp, msg, rt | Bearer | spec + quirks | Task 33（D4） | T1 | 无 |
| `minimax` | chat, msg, tts, video | Bearer | spec + quirks | Task 33（D4） | T1 | 无 |
| `mistral` | chat, emb, stt, tts, ocr, batch, files, mod | Bearer | P3 样板已实现 | P3、Task 18（S1）、Task 19（S2） | T1 | 无 |
| `modelscope` | chat, img | Bearer | spec + quirks | Task 30（D1） | T1 | 无 |
| `moonshot` | chat | Bearer | spec + quirks | Task 30（D1） | T1 | 无 |
| `nadir` | chat | Bearer | spec + quirks | Task 30（D1） | T1 | 无 |
| `nvidia_nim` | chat, emb, rerank（ranking API）, pt, model_info | Bearer | spec + quirks | Task 32（D3） | T1 | pt 归 P4 Task 24-26 |
| `oobabooga` | chat | Bearer | spec + quirks | Task 30（D1） | T0 | 无 |
| `opencode_go` | chat, msg, resp | Bearer | spec + quirks | Task 32（D3） | T1 | 无 |
| `openrouter` | chat, msg（官方 Rust）, resp, emb, img（经 chat）, imgedit, dec, model_info | Bearer | spec + quirks | Task 32（D3） | T1 | dec 归 P9 |
| `ovhcloud` | chat, emb, stt | Bearer | spec + quirks | Task 30（D1） | T1 | 无 |
| `perplexity` | chat, resp, emb, search, dec | Bearer | spec + quirks | Task 32（D3） | T1 | dec 归 P9、search 经 Task 17 的 SearchProvider |
| `qwen_ai_platform` | chat, emb, rerank, img, video | Bearer | spec + quirks（变体 dashscope） | Task 33（D4） | T1 | 无 |
| `qwencloud` | chat, emb, rerank, img, video | Bearer | spec + quirks（变体 dashscope） | Task 33（D4） | T1 | 无 |
| `ragflow` | chat, vs | Bearer | spec + quirks | Task 31（D2） | T0 | vs 归 Task 43 |
| `sail` | chat, resp, msg | Bearer | spec + quirks | Task 32（D3） | T1 | 无 |
| `sambanova` | chat, emb | Bearer | spec + quirks | Task 30（D1） | T1 | 无 |
| `tencent` | chat, msg, img, imgedit | Bearer | spec + quirks | Task 33（D4） | T1 | 无 |
| `text-completion-codestral` | tc（FIM） | Bearer | spec + quirks（变体 codestral） | Task 32（D3） | T1 | 无 |
| `together_ai` | chat, tc, emb, rerank | Bearer | P3 样板已实现 | P3、Task 18（S1） | T1 | 无 |
| `vercel_ai_gateway` | chat, emb | Bearer / Vercel OIDC | spec + quirks | Task 32（D3） | T1 | 无 |
| `vllm` | pt, model_info（HTTP） | Bearer / x-api-key | spec + quirks | Task 31（D2） | T0 | pt 归 P4 Task 24-26 |
| `volcengine` | chat, resp, emb, video | Bearer | spec + quirks | Task 33（D4） | T1 | 无 |
| `xai` | chat, resp, stt, rt, video, img, batch, files, search, model_info | Bearer / xAI OAuth | P3 样板已实现 | P3、Task 18（S1）、Task 19（S2） | T1 | search 经 Task 17 的 SearchProvider |
| `zai` | chat | Bearer | spec + quirks | Task 30（D1） | T1 | 无 |

### B.3 原生协议（20 行）

| provider | 原生端点（A.1） | 鉴权 | 实现方式 | 任务 | 补验层 | 承接备注 |
|---|---|---|---|---|---|---|
| `aiohttp_openai` | chat | Bearer | 原生适配器 openai（别名 openai） | Task 35（E2） | T1 | 无 |
| `anthropic` | msg, chat（适配器内转换）, ct, batch, files, skills, tc（legacy complete） | x-api-key / OAuth Bearer / WIF（anthropic_federation） | P3 样板已实现 | P3、P4 Task 21e（skills）、Task 23（S6） | T1 | skills 归 P9 |
| `anthropic_text` | tc（`/v1/complete`） | x-api-key | 原生适配器 anthropic（变体 anthropic） | Task 35（E2） | T1 | 无 |
| `bytez` | chat | Bearer（`Key`） | 原生适配器 native | Task 34（E1） | T1 | 无 |
| `cohere` | chat（v1/v2）, emb, rerank（v1/v2）, ocr | Bearer | P3 样板已实现 | P3、Task 23（S6） | T1 | 无 |
| `cohere_chat` | chat | Bearer | 原生适配器 native（变体 cohere） | Task 35（E2） | T1 | 无 |
| `gemini` | chat, gc, int, emb, img, imgedit, stt, tts（gemini tts 模型）, rt, video, files, batch（经 files）, vs, ct, agent（`gemini/agents`）, ragi | API key（`x-goog-api-key`/query） | P3 样板已实现 | P3、P4 Task 21e、Task 22（S5） | T1 | RAG 归 P9、a2a/agent 协议端点归 P9 |
| `gigachat` | chat, emb, files（图片上传）, pt | OAuth client credentials（Sber NGW）→ Bearer | 原生适配器 native | Task 35（E2） | T3 | pt 归 P4 Task 24-26 |
| `nlp_cloud` | chat（prompt 渲染） | Bearer（`Token`） | 原生适配器 native | Task 34（E1） | T1 | 无 |
| `ollama` | chat（`/api/chat`）, tc（`/api/generate`）, emb, dec, model_info | 无 / Bearer | P3 样板已实现 | P3（Task 32）、余项仅 dec 归 P9 | T0 | dec 归 P9 |
| `ollama_chat` | chat | 无 / Bearer | 原生适配器 native（变体 ollama） | Task 35（E2） | T0 | 无 |
| `openai` | chat, resp, tc, emb, img, imgedit, imgvar, stt, tts, mod, rt, video, batch, files, ft, vs, vsf, cont, evals, dec | Bearer；WIF（openai_federation） | P3 样板已实现 | P3、P4 OD-1（21b-21e） | T1 | dec 归 P9 |
| `petals` | tc / chat（prompt 渲染） | 无 | 原生适配器 native | Task 34（E1） | T0 | 无 |
| `predibase` | chat（prompt 渲染）, tc | Bearer | 原生适配器 native | Task 34（E1） | T1 | 无 |
| `replicate` | chat（prompt 渲染）, tc | Bearer | 原生适配器 native | Task 34（E1） | T1 | 无 |
| `sap` | chat, emb | OAuth client credentials（AI Core service key） | 原生适配器 native | Task 35（E2） | T3 | 无 |
| `scaledown` | chat | x-api-key | 原生适配器 native | Task 34（E1） | T1 | 无 |
| `snowflake` | chat（OpenAI 形与 Anthropic 形双协议）, emb | Bearer（PAT/JWT，`X-Snowflake-Authorization-Token-Type`） | 原生适配器 native | Task 35（E2） | T2 | 无 |
| `text-completion-openai` | tc（chat 经适配器内 prompt 渲染） | Bearer | 原生适配器 openai（变体 openai） | Task 35（E2） | T1 | 无 |
| `triton` | tc（generate/infer）, emb | Bearer（可选） | 原生适配器 native | Task 34（E1） | T0 | 无 |

### B.4 云鉴权（18 行）

| provider | 原生端点（A.1） | 鉴权 | 实现方式 | 任务 | 补验层 | 承接备注 |
|---|---|---|---|---|---|---|
| `azure` | chat, resp, tc, emb, img, imgedit, stt, tts（含 AVA `speech/`）, rt, video, batch, files, ft, vs, cont, asst, dec, search（bing_grounding）, pt | api-key / Azure AD（client secret、用户名密码、token provider） | P3 样板已实现 | P3、P4 Task 21b、Task 20（S3） | T2 | dec 归 P9、pt 归 P4 Task 24-26 |
| `azure_ai` | chat, msg（Claude）, ct（Claude）, resp, emb（含 Cohere）, img, imgedit, rerank, ocr, vs, agent, dec, pt, model_router | api-key / Azure AD | P3 样板已实现 | P3、Task 20（S3） | T2 | dec 归 P9、pt 归 P4 Task 24-26、a2a/agent 协议端点归 P9 |
| `azure_ai/agents` | resp（`AzureAIAgentResponsesAPIConfig`）, agent | Azure AD | 原生适配器 azure-ai + 云凭证 | Task 36（F1） | T2 | a2a/agent 协议端点归 P9 |
| `azure_ai/doc-intelligence` | ocr | api-key | 原生适配器 azure-ai + 云凭证 | Task 36（F1） | T2 | 无 |
| `azure_speech` | tts（AVA）, pt（`/azure_speech/*`） | Ocp-Apim-Subscription-Key | 原生适配器 openai + 云凭证 | Task 36（F1） | T2 | pt 归 P4 Task 24-26 |
| `azure_text` | tc, cont | api-key / Azure AD | 原生适配器 openai + 云凭证（变体 azure） | Task 36（F1） | T2 | 无 |
| `bedrock` | chat（Converse/Invoke/agentcore/invoke_agent）, msg（Invoke Claude、Claude Platform）, resp, ct, emb, img, imgedit, rerank, rt, stt, batch, files, vs, search（agentcore）, pt, ragi/ragq（KB） | SigV4 / Bedrock API key（`AWS_BEARER_TOKEN_BEDROCK`） | P3 样板已实现 | P3、Task 21（S4） | T2 | pt 归 P4 Task 24-26、RAG 归 P9 |
| `bedrock_mantle` | chat, msg（Claude）, resp, pt | SigV4 / Bearer | 原生适配器 aws + 云凭证 | Task 36（F1） | T2 | pt 归 P4 Task 24-26 |
| `gdc` | chat | GDCH 服务账号 → OAuth（audience 令牌） | 原生适配器 google + 云凭证 | Task 37（F2） | T2 | 无 |
| `oci` | chat（generic/cohere 两种 schema）, emb | OCI 请求签名（RSA，`x-content-sha256`） | 原生适配器 native + 云凭证 | Task 37（F2） | T2 | 无 |
| `sagemaker` | chat（TGI messages）, tc, emb（含 cohere/openai 形） | SigV4 | 原生适配器 aws + 云凭证 | Task 36（F1） | T2 | 无 |
| `sagemaker_chat` | chat | SigV4 | 原生适配器 aws + 云凭证（变体 sagemaker） | Task 36（F1） | T2 | 无 |
| `sagemaker_nova` | chat | SigV4 | 原生适配器 aws + 云凭证（变体 sagemaker） | Task 36（F1） | T2 | 无 |
| `vertex_ai` | chat（Gemini/Claude/Llama/Mistral/AI21/gpt-oss/Model Garden）, msg（Claude）, ct, gc, int, emb（text/multimodal/gemini）, img, imgedit, stt, tts, rerank, ocr, rt, video, batch, files, ft, vs, ragi/ragq（RAG engine）, agent（agent_engine）, context caching | GCP OAuth（SA、ADC、AWS WIF） | P3 样板已实现 | P3、P4 Task 21e、Task 22（S5） | T2 | RAG 归 P9、a2a/agent 协议端点归 P9 |
| `vertex_ai/agent_engine` | chat（SSE）, agent | GCP OAuth | 原生适配器 google + 云凭证 | Task 37（F2） | T2 | a2a/agent 协议端点归 P9 |
| `vertex_ai_beta` | chat, gc, int | GCP OAuth | 原生适配器 google + 云凭证（变体 vertex_ai） | Task 37（F2） | T2 | 无 |
| `watsonx` | chat, tc, emb, rerank, stt, pt, a2a（watsonx_orchestrate，`a2a_protocol/providers/watsonx_orchestrate`） | IBM IAM：API key 换 Bearer（`iam.cloud.ibm.com`） | 原生适配器 native + 云凭证 | Task 37（F2） | T2 | pt 归 P4 Task 24-26、a2a/agent 协议端点归 P9 |
| `watsonx_text` | tc | IBM IAM | 原生适配器 native + 云凭证（变体 watsonx） | Task 37（F2） | T2 | 无 |

### B.5 媒体与工具类（59 行）

| provider | 原生端点（A.1） | 鉴权 | 实现方式 | 任务 | 补验层 | 承接备注 |
|---|---|---|---|---|---|---|
| `a2a` | a2a, chat（A2A message 转换） | Bearer / 注册表凭证 | 适配器 agents | Task 40（G3） | T0 | a2a/agent 协议端点归 P9 |
| `agentcore` | search, agent（a2a 提供方 bedrock_agentcore） | SigV4 / gateway token | 适配器 aws | Task 40（G3） | T2 | a2a/agent 协议端点归 P9 |
| `aiml` | img, chat | Bearer | 适配器 media，chat 用 spec | Task 38（G1） | T1 | 无 |
| `apiserpent` | search | X-API-Key | 适配器 search | Task 42（G5） | T1 | 无 |
| `assemblyai` | chat（LLM gateway，纯配置）, pt（STT 透传） | Bearer / Authorization | 适配器 media，chat 用 spec | Task 39（G2） | T1 | pt 归 P4 Task 24-26 |
| `aws_polly` | tts | SigV4 | 适配器 aws | Task 39（G2） | T2 | 无 |
| `aws_textract` | ocr | SigV4 | 适配器 aws | Task 38（G1） | T2 | 无 |
| `bespoke` | dec | Bearer | 不实现（承接 P9） | P9（decisions，P4 OD-3），P5 不实现 | - | dec 归 P9 |
| `bing_grounding` | search | Azure AD | 适配器 search | Task 41（G4） | T2 | 无 |
| `black_forest_labs` | img, imgedit | x-key | 适配器 media | Task 38（G1） | T1 | 无 |
| `brave` | search | X-Subscription-Token | 适配器 search | Task 42（G5） | T1 | 无 |
| `cursor` | pt（`/cursor/*`） | Bearer（BYOK） | 不实现（承接 P4） | P4 OD-2（待设计方补写），P5 不实现 | - | pt 归 P4 Task 24-26 |
| `databricks_agent` | chat（agent responses） | PAT / OAuth M2M | 适配器 agents（变体 databricks 鉴权） | Task 40（G3） | T3 | 无 |
| `dataforseo` | search | Basic | 适配器 search | Task 41（G4） | T1 | 无 |
| `deepgram` | stt | Bearer（`Token`） | 适配器 media | Task 39（G2） | T1 | 无 |
| `duckduckgo` | search | 无 | 适配器 search | Task 41（G4） | T0 | 无 |
| `e2b` | sandbox | X-API-Key | 不实现（承接 P7） | P7（sandbox-runner，§8.10.13），P5 不实现 | - | 无 |
| `elevenlabs` | stt, tts | xi-api-key | 适配器 media | Task 39（G2） | T1 | 无 |
| `eu_jev` | dec | Bearer | 不实现（承接 P9） | P9（decisions，P4 OD-3），P5 不实现 | - | dec 归 P9 |
| `exa_ai` | search | x-api-key | 适配器 search | Task 42（G5） | T1 | 无 |
| `fal_ai` | img（十余个模型族）, imgedit, video, chat | Bearer（`Key`） | 适配器 media | Task 39（G2） | T1 | 无 |
| `fastcrw` | search | Bearer | 适配器 search | Task 41（G4） | T1 | 无 |
| `firecrawl` | search | Bearer | 适配器 search | Task 41（G4） | T1 | 无 |
| `google_pse` | search | API key（query） | 适配器 search | Task 41（G4） | T1 | 无 |
| `infinity` | emb, rerank | Bearer（可选） | 适配器 media | Task 38（G1） | T0 | 无 |
| `jina_ai` | emb, rerank | Bearer | 适配器 media | Task 38（G1） | T1 | 无 |
| `langflow` | chat（fake stream）, a2a | x-api-key | 适配器 agents | Task 40（G3） | T0 | a2a/agent 协议端点归 P9 |
| `langgraph` | chat（runs/stream SSE） | Bearer | 适配器 agents | Task 40（G3） | T0 | 无 |
| `laya` | dec | Bearer | 不实现（承接 P9） | P9（decisions，P4 OD-3），P5 不实现 | - | dec 归 P9 |
| `linkup` | search | Bearer | 适配器 search | Task 41（G4） | T1 | 无 |
| `microsoft_365_copilot` | chat（Graph conversation，fake stream） | Azure AD（Graph） | 适配器 agents | Task 40（G3） | T3 | 无 |
| `milvus` | vs | Bearer | 适配器 vector | Task 43（G6） | T0 | 无 |
| `mongodb` | vs | Bearer（sidecar） | 适配器 vector | Task 43（G6） | T0 | 无 |
| `nace` | dec | Bearer | 不实现（承接 P9） | P9（decisions，P4 OD-3），P5 不实现 | - | dec 归 P9 |
| `nimble` | search | Bearer | 适配器 search | Task 42（G5） | T1 | 无 |
| `nvidia_riva` | stt | Bearer（NVCF function id） | 适配器 media | Task 39（G2） | T1 | 无 |
| `opensandbox` | sandbox | 可配 | 不实现（承接 P7） | P7（sandbox-runner，§8.10.13），P5 不实现 | - | 无 |
| `opensearch` | vs | SigV4 / basic | 适配器 vector | Task 43（G6） | T0 | 无 |
| `parallel_ai` | search | x-api-key | 适配器 search | Task 42（G5） | T1 | 无 |
| `pg_vector` | vs | Bearer（sidecar） | 适配器 vector | Task 43（G6） | T0 | 无 |
| `pydantic_ai_agents` | a2a | 按 agent 注册 | 不实现（承接 P9） | P9（A2A registry），P5 不实现 | - | a2a/agent 协议端点归 P9 |
| `recraft` | img, imgedit | Bearer | 适配器 media | Task 38（G1） | T1 | 无 |
| `reducto` | ocr | Bearer | 适配器 media | Task 38（G1） | T1 | 无 |
| `runwayml` | img, tts, video | Bearer + `X-Runway-Version` | 适配器 media | Task 39（G2） | T1 | 无 |
| `s3_vectors` | vs | SigV4 | 适配器 aws | Task 43（G6） | T2 | 无 |
| `searchapi` | search | API key | 适配器 search | Task 41（G4） | T1 | 无 |
| `searxng` | search | 无 / Bearer | 适配器 search | Task 41（G4） | T0 | 无 |
| `serper` | search | X-API-KEY | 适配器 search | Task 42（G5） | T1 | 无 |
| `soniox` | stt, rt | Bearer | 适配器 media | Task 39（G2） | T1 | 无 |
| `stability` | img, imgedit | Bearer | 适配器 media | Task 38（G1） | T1 | 无 |
| `strands_decider` | dec | SigV4（AgentCore runtime） | 不实现（承接 P9） | P9（decisions，P4 OD-3），P5 不实现 | - | dec 归 P9 |
| `tavily` | search | Bearer | 适配器 search | Task 42（G5） | T1 | 无 |
| `tinyfish` | search | X-API-Key | 适配器 search | Task 42（G5） | T1 | 无 |
| `topaz` | imgvar, model_info | X-API-Key | 适配器 media | Task 38（G1） | T1 | 无 |
| `transcribe` | pt（AWS Transcribe） | SigV4 | 不实现（承接 P4） | P4 Task 25（passthrough 用量解析），P5 不实现 | - | pt 归 P4 Task 24-26 |
| `typesafe` | dec | Bearer + danger-zone 头 | 不实现（承接 P9） | P9（decisions，P4 OD-3），P5 不实现 | - | dec 归 P9 |
| `valkey` | vs | Redis 协议凭证 | 适配器 vector | Task 43（G6） | T0 | 无 |
| `voyage` | emb（含 contextual/multimodal）, rerank | Bearer | 适配器 media | Task 38（G1） | T1 | 无 |
| `you_com` | search | X-API-Key | 适配器 search | Task 42（G5） | T1 | 无 |
