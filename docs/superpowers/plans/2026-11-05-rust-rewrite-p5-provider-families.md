# P5 Provider 家族全量 Implementation Plan

> **收尾勾选（2026-12-05，docs-closeout）**：按审计 `audit-final-2026-12-05.md` §F 判为 DONE 的任务，其步骤复选框已全部勾选；PARTIAL、NOT DONE、WAIVED、BLOCKED 的任务保持未勾选。勾选只表示代码与本机用例已交付，live 验收欠账不由勾选表示，见 `docs/superpowers/live-acceptance-register.md`。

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
- **分层**（§5.2，`xtask deps` 强制）：`app` 不依赖任何 infra，`infra-providers-*` 只依赖 `infra-providers-core` 与公共 infra，族 crate 互不依赖。新建 crate 同步更新根 `Cargo.toml` 的 members 与 workspace 依赖行（`xtask/src/deps.rs` 的 `PROVIDER_FAMILY` 已含 media、search、vector、agents，无需改分类表）。本阶段新建四个 crate：`infra-providers-media`（Task 38 创建）、`infra-providers-agents`（Task 40）、`infra-providers-search`（Task 41）、`infra-providers-vector`（Task 43）。
- **SQL/DDL**：只用 `sqlx::query!`/`query_as!`/`query_scalar!`，禁止动态 SQL 与 `SELECT *`；`scripts/schema.sql` 唯一，无迁移，顺序"改 `schema.sql`、`xtask db-reset dev`、改 Rust、`xtask sqlx-prepare`"，DDL 单独先提交 `chore(db): <subject>`。本阶段只有 Task 1 改 DDL。
- **共享 PG/Redis 安全**：只用名称匹配 `^litellm_rust_[0-9a-f]{8}_(dev|tpl|t_[0-9a-z]{26})$` 的库，Redis 键在 `lgwtest:<wstag>:` 下，禁止 `FLUSH*`、`KEYS`、`CONFIG SET`、`CLIENT PAUSE`、`DEBUG`、`SHUTDOWN`。
- **Secret 纪律**：新增凭证类型的全部材料（refresh token、device code、client secret、OCI 私钥、IBM API key、GDCH 服务账号 JSON、联邦令牌）只以 `SecretValue` 或 `Zeroizing` 持有，绝不进入日志、span、错误文本、`Debug`、指标标签、缓存键、录制文件。spec 的 `static_headers` 不得含认证头，沿用 §7.4.3 规则 3。
- **费用上界纪律**：每份新 spec 与每个新适配器的 `[cost_bound]` 或 `CostBoundProvider::bound` 只能引用有证据的格。`output_cap_enforced = true` 要求 spec 头部注释里有官方文档 URL、核对日期与原文摘录，缺证据按 `false` 处理并在台账标"矩阵未核实"（硬预算下 402 `cost_unbounded`，失败关闭，E-T10-1，入口矩阵的解释见 OD-10）。不得以猜测值或同类 provider 的值代替。
- **测试不得钉住第三方事实（AGENTS.md）**：不断言价格、字段默认值、上游行为的字面量，只断言本仓库保证的不变量（两处一致、值在范围内、字段由另一字段派生）。必须引用外部事实时，在断言旁写来源与日期。
- 不得执行 Python，不得阅读或移植参考仓库 `enterprise/` 与 `litellm/proxy/enterprise/`（§2.4）。参考实现只读 `litellm/llms/<provider>/`、`litellm/llms/openai_like/providers.json` 与 `litellm-rust/crates/llms/src/<provider>/`（已有的官方 Rust 实现），其余一律不读，通用约定与各任务统一按此口径。
- **编译纪律（CP，沿用 P3、P4）**：迭代期只用 `lockf -k … cargo check --profile release-fast -p <crate>`，红灯以 `cargo check --profile release-fast -p litellm-test-suite --tests` 的编译失败确认，不跑测试。任务完成时依次 `cargo fmt --all -- --check`、clippy、（含 `query!` 的任务）`xtask sqlx-prepare --check`、`xtask zero-python`、`xtask deps`（单独运行并检查退出码），最后**一次**过滤测试 `cargo test --profile release-fast --test test_suite <filter>`。运行测试前 `sysctl -n vm.loadavg` 1 分钟负载须小于 30。报错一次读完、统一修复后只重跑一次。
- **提交**：`<type>(<scope>): <subject>` 加空行加正文加空行加 `Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>`，subject 小写开头，只在本地提交，不 push。

**编译次数预算**：Task 1 一次 `db-reset` 加 `sqlx-prepare`，Task 2 至 43（含 a、b、c 子任务）每个代码任务 1 次 CP 过滤测试运行，纯 spec 批的红灯允许与过滤测试合并为一次运行（测试能编译，红灯以一次运行的失败断言确认），含 `query!` 的任务（4、11、12b）各加 1 次 `sqlx-prepare`，Task 8 与 Task 16 各加 1 次 `cargo build --profile release-fast -p litellm-server`（需要 `ServerProcess` 的用例），Task 44 全量 clippy 1 加 build 1 加 test 1。批次任务（18 至 43）每批 1 次 CP 过滤测试，批内多个 provider 不各编译一次。超出时在该任务提交正文写明原因。

## Review Focus

设计隐含、主路径测试不会自然覆盖、最可能伤到使用者的五类情况，已作为测试加入所属任务：

1. **用户可配置 base_url 与按模型拼 URL 的 SSRF**：spec 的 `base_url_override = "deployment"`、HF router 的 `model` 为 URL、baseten 专用部署 URL、clarifai 模型 URL、cloudflare 账户级 URL、OCI 区域端点、SageMaker 端点名、自托管的 langgraph、langflow、searxng、向量库。期望一律经 `UrlPolicy` 与凭证 origin 绑定，指向内网、元数据地址、重定向到内网都失败关闭，`allow_private_network` 只给内置本地类 spec 且仍需 platform_admin 对具体 deployment 放行。→ Task 11 `extra_endpoint_requires_price_and_url_policy`、Task 31 `huggingface_model_as_url_is_refused`、`baseten_dedicated_url_goes_through_url_policy`、Task 40 `self_hosted_agent_target_to_private_range_is_refused`、Task 41 `searxng_instance_url_goes_through_url_policy`。
2. **新增凭证类型的秘密泄露与令牌生命周期**：device flow 的 `user_code` 与 `device_code`、refresh token 轮换、client secret、OCI 私钥、IBM API key 换来的 Bearer、过期与吊销。期望任何路径的 `Debug`、日志、错误体都不含密文，刷新并发时单飞，refresh token 轮换失败不丢旧值，吊销后调用失败关闭而不是回退到其他凭证。→ Task 14 `token_providers_debug_and_errors_carry_no_secret`、`concurrent_refresh_is_single_flight`，Task 16 `refresh_token_rotation_failure_keeps_old_value`、`revoked_refresh_token_fails_closed`。
3. **usage 缺失、乱序、重复帧与计量单位缺价**：流式末块缺 usage、usage 在内容前、重复的末块 usage、`message_delta` 累计值被当增量相加、字符计价与图片张数等新计量没有价格来源。期望缺失按 `ContractEstimated`，重复不重复计费，累计值不重复相加，新计量在目录有价时 `price_missing` 为空，无价时显式 `price_missing` 而不是按 0 计费。→ Task 2 `new_service_units_price_without_price_missing_when_catalog_prices_them`、Task 9c `rerank_billed_units_not_double_counted`、各批 `<batch>_stream_usage_modes`（含 usage 帧先于内容帧的乱序）。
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

**与设计的一处表述冲突（已由控制方裁定方案 A，见 OD-14）**：§8.2 把 `free_quota_counters` 排在 `budget_accounts` 之后，而扣减量决定结算金额。§8.2 约束的是加锁顺序，不是数据依赖，`settle.rs` 头注释写明账户 delta 与金额在账户锁之后计算（先锁后算）。Task 4 按方案 A 实现：含 claim 的结算在 `lock_operations` 之后、`lock_accounts` 之前锁计数行，顺序变为 ①②④③，无环。

## 验收策略

**三类证据，只有 R 类能让附录 A.1 的行变为"已验收"。**

| 类 | 证据 | 能证明 | 不能证明 |
|---|---|---|---|
| L | 本机请求捕获与类型化桩：`FaultProxy`（`CaptureThenReset`）与回环端口捕获本仓库发出的 URL、头、体与凭证注入；桩给定 usage 数字验证结算算术与控制流；已关闭端口验证连接失败与 `sent = false` | 请求构造、`base_url` 覆盖、凭证注入、错误分类的本仓库逻辑、cost_unbounded、`proven_zero` 声明、SSRF 拒绝、大小上限、结算算术 | 任何 provider 的真实线格式与真实计费 |
| D | 官方文档示例载荷夹具：从官方 API 参考页逐字复制的响应示例，文件头注明来源 URL 与核对日期（P4 Task 2 与 P3 E-T4-1 先例） | 响应解析与 usage 归一化对文档所写形态正确，错误体字段映射 | 文档与线上字节一致，流式分帧细节，未写入文档的行为 |
| R | 真实录制与回放，`LITELLM_TEST_MODE=release` 下回放通过，批次按 adr_010 与 P3 Task 33 的流程 | 线格式、流式聚合、provider 计费条款、usage 字段 | 无 |

**每个批次任务的三栏由"批次任务通用约定"给出**：L 类覆盖是通用用例与任务 Step 1 的测试名，D 类覆盖是 `<b>_doc_example_parses` 及其夹具来源，R 类欠账是 `e2e::p5_<b>_live::*`（缺凭证按 E-LIVE-1 skip 并写 `skipped.tsv`，行状态保持"实现中"）。**用例编写不得因缺凭证而省略，也不得用 L、D 类代替 R 类。**

**两层退出（OD-1，沿用 P3 D1）**：**核心退出** = 除 S3 至 S6（Task 20 至 23，依赖 P3 Part B 适配器代码，可能长期不合入）外全部任务的 L、D 类用例通过，S3 至 S6 单列"待依赖合入"，不计入核心退出，且且 `xtask deps`、clippy、sqlx 检查通过，A.1 各行仍为"实现中"，依赖 P5 端口的后续任务（P9 的 search 依赖 Task 17，OD-2）在核心退出后即可开工，其余阶段不等待 P5。D 类是否计入核心退出见 OD-9。**P5 退出** = 另加全部 R 类用例在 `LITELLM_TEST_MODE=release` 通过。用户尚未提供任何 provider 付费凭证，P5 退出当前不可达，如实保持"实现中"，登记为 live 欠账。

**补验分层与顺序（与 live-acceptance-register 的 G16 对齐，Task 44 把下表追加为 G22 至 G25，Task 45 执行录制）：**

| 层 | 内容 | 需要用户提供 | 与登记表的关系 | 补验顺序 |
|---|---|---|---|---|
| T0 | 自托管或无需密钥的服务，附录 B 标 T0 的 26 行（lm_studio、llamafile、xinference、hosted_vllm、vllm、docker_model_runner、lemonade、triton、petals、infinity、langgraph、langflow、a2a、ragflow、oobabooga、duckduckgo、searxng、milvus、mongodb、pg_vector、valkey、opensearch、litellm_proxy、openai_like、ollama、ollama_chat） | **不假设任何本机安装**。用户只明确决定过不装 Ollama、Keycloak 与系统库，因此 ollama、ollama_chat 标"按用户决定跳过"，其余 T0 行的本机服务（lm_studio、llamafile、xinference、hosted_vllm、vllm、docker_model_runner、lemonade、triton、petals、infinity、langgraph、langflow、a2a、ragflow、oobabooga、searxng、milvus、mongodb、pg_vector、valkey、opensearch）一律需用户逐个确认后才安装，默认 skip 并登记欠账，duckduckgo 需要出网（`LITELLM_TEST_NETWORK=1`） | 新增 G22，无费用 | 第 1 步。其中 litellm_proxy 可指向本仓库自己的网关，无需外部安装 |
| T1 | 单 API key 的 SaaS，附录 B 标 T1 的 147 行，含样板 provider 的剩余端点 | 每个 provider 一个专用密钥或专用项目，金额与免费额度待核实 | 沿用 G16 的凭证规则（专用凭证、关闭时间窗、录制钩子替换鉴权头） | 第 2 步，按批次顺序 C1 至 C6、D1 至 D4、E1、G1、G2、G4、G5、S1、S2、S6，先做 usage 与错误分支最丰富的批次 |
| T2 | 云账号：AWS、Azure、GCP、OCI、IBM、Snowflake、AgentCore，附录 B 标 T2 的 24 行 | 云账号与最小权限角色 | 与 G2 至 G4 同源（云凭证），新增 G23 | 第 3 步，批次 F1、F2、G3 中的 agentcore、G6 中的 s3_vectors、S3、S4、S5 |
| T3 | 订阅或企业 OAuth：chatgpt、github_copilot、databricks、databricks_agent、gigachat、sap、microsoft_365_copilot，共 7 行 | 订阅账号或企业租户，device flow 需要人工在浏览器确认 | 新增 G24，费用与可得性待核实 | 第 4 步 |
| 不实现 | 11 行（decisions 6、sandbox 2、cursor、pydantic_ai_agents、transcribe）由其他阶段承接 | 无 | 无 | 随承接阶段 |

分层依据只来自 A.1 的鉴权列与端点形态，不含任何价格或免费额度判断（待核实，登记表同口径）。每批录制的最小样本集：非流式成功、流式成功含 usage、认证失败、一个上游 4xx，其余由 adr_010 的 `N_min` 公式决定。

## 文件结构

```
/
├── scripts/schema.sql*                                   # Task 1（free_quota_counters、provider_spec_attestations、spend_events.free_units）
├── Cargo.toml*  Cargo.lock*          # Task 6（tokenizers）、15（RSA）、38、40、41、43（新 crate，members 与依赖行）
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
- Produces：`free_quota_counters(credential_id uuid NOT NULL REFERENCES credentials (id), shared_group text NOT NULL, period_start timestamptz NOT NULL, used bigint NOT NULL CHECK (used >= 0), PRIMARY KEY (credential_id, shared_group, period_start))`；`provider_spec_attestations(spec_id text NOT NULL, spec_hash bytea NOT NULL CHECK (octet_length(spec_hash) = 32), attested_by uuid NOT NULL REFERENCES users (id), contract_evidence jsonb NOT NULL, attested_at timestamptz NOT NULL DEFAULT now(), PRIMARY KEY (spec_id, spec_hash))`；`spend_events` 新增列 `free_units bigint NOT NULL DEFAULT 0 CHECK (free_units >= 0)`，`credentials` 新增列 `reauth_required boolean NOT NULL DEFAULT false`（Task 16：refresh token 轮换中途崩溃或 `invalid_grant` 后失败关闭）（设计 §8.23.9"被免除的单元在 UsageEvent 中记为 `free_units`"）。`shared_group` 的缺省取值是 OD-13，本任务不让该列可空，缺省时的键由 Task 4 的 domain 函数产生。

- [x] **Step 1: 写失败测试**：`free_quota_counters_primary_key_rejects_duplicate_period`、`free_quota_used_cannot_be_negative`、`attestation_is_unique_per_spec_hash`（同 id 不同 hash 可并存，同 hash 重复被拒，改坏版本：主键只含 `spec_id` 必须失败）、`attestation_hash_must_be_32_bytes`、`spend_events_free_units_defaults_to_zero_and_rejects_negative`、`credentials_reauth_required_defaults_to_false`。
- [x] **Step 2: 确认失败**：`cargo test --profile release-fast --test test_suite infra_postgres::p5_schema` 因表不存在而失败（红灯用 CP 的 test-suite 编译检查先确认测试文件可编译）。
- [x] **Step 3: 改 `scripts/schema.sql`**，`xtask db-reset dev`，`xtask sqlx-prepare`。
- [x] **Step 4: 过滤测试**同 Step 2，期望 PASS，并跑 `infra_postgres::schema` 过滤集确认 `schema_meta` hash 校验仍通过。
- [x] **Step 5: 提交** `chore(db): add free quota counters, spec attestations and free_units for p5`。

### Task 2: Usage schema 扩展：只加有生产者的计量单位（§6.4 实现期回写 Phase 0 Task 17，OD-4、OD-5）

**Files:**
- Modify: `crates/domain/src/usage/mod.rs`（`ServiceUnit`）、`crates/domain/src/cost/{apply.rs, bound.rs}`
- Test: `tests/test_suite/suite/domain/usage/p5_service_units.rs`、`tests/test_suite/suite/domain/cost/p5_new_units.rs`

**Interfaces:**
- Consumes：`ServiceUnit`、`Usage.service: BTreeMap<ServiceUnit, Quantity>`、`apply::{metered, service_meter}`（`service_meter` 对 `ServiceUnit` 穷尽 match）、`Meter::{Input(InputUnit::Character), Input(InputUnit::Image), Output(OutputUnit::Pixel)}`、`cost::bound::BoundUnit`。
- Produces（**新增，仅三个，每个都有本计划内的生产者，避免 dead code**）：`ServiceUnit::{TextCharsIn, ImageInCount, ImageOutPixels}`。生产者：`TextCharsIn` 由 Task 22a 的 vertex_ai 字符计价 chat 映射填充，`ImageInCount` 由 Task 9b 的 images edit 与 variation 请求（输入图片张数）填充，`ImageOutPixels` 由 Task 9b 的 images 响应（宽、高、张数）填充。`service_meter` 映射：`TextCharsIn` 到 `Input(Character)`（与 `TtsCharacters` 同一 `Meter`，OD-4），`ImageInCount` 到 `Input(Image)`，`ImageOutPixels` 到 `Output(Pixel)`。`metered()` 对映射到同一 `Meter` 的 service 数量**求和**（`TtsCharacters` 与 `TextCharsIn` 同时非零时相加，不拒绝，结算路径拒绝会丢账）。`BoundUnit` 补规则：`TextCharsIn` 取请求文本字符数精确，`ImageInCount` 取请求图片数，`ImageOutPixels` 取 `n × 宽 × 高`（`auto` 取模型最大尺寸）。设计 §6.4 列出的另外五个计量（输出字符、输出视频 token、`BrowserOpen`、`AdditionalResult`）本阶段**没有生产者**（内嵌目录快照中 `browser_open_cost_per_request` 与 `cost_per_additional_result` 条目数为 0，A.1 没有 provider 标注它们），不加变体，它们的价格行在有用量时继续进入 `price_missing`，登记到 Task 44 回写（OD-5）。

- [x] **Step 1: 写失败测试**：`service_units_round_trip_through_persisted_names`、`text_chars_in_and_tts_characters_map_to_the_same_meter`（改坏版本：映射到不同 meter 必须失败）、`both_char_units_nonzero_are_summed_not_rejected`（改坏版本：拒绝必须失败）、`new_service_units_price_without_price_missing_when_catalog_prices_them`（内嵌目录快照中带 `input_cost_per_image`、`output_cost_per_pixel`、`input_cost_per_character` 的真实条目各取一条，不断言金额，只断言 `price_missing` 为空且金额等于 `数量 × 该 meter 的 unit_price`）、`bound_rules_for_new_units_fail_closed_without_input`、`missing_price_for_a_nonzero_new_unit_is_listed_not_billed_as_zero`。
- [x] **Step 2: 红灯**：一次 `cargo check --profile release-fast -p litellm-test-suite --tests` 因变体不存在而失败。
- [x] **Step 3: 实现变体、映射、求和与 bound 规则**，所有穷尽 match 同步（`grep -rn "ServiceUnit::" crates` 的结果全部处理）。
- [x] **Step 4: 过滤测试**：`cargo test --profile release-fast --test test_suite domain::usage::p5 domain::cost::p5_new_units`，再跑 P0 的 `domain::cost` 过滤集，期望 PASS。
- [x] **Step 5: 提交** `feat(domain): add the text character, image count and image pixel service units`。

### Task 3: `service_tier` 归一化的唯一实现与适配器填充点（Phase 0 终审 M3，§6.4，OD-6）

**Files:**
- Modify: `crates/domain/src/usage/normalize.rs`（扩展既有 `service_tier`，改为 `pub`，`OpenAiChatUsage::normalize` 与 `OpenAiResponsesUsage::normalize` 增加参数 `tier: Option<&str>`）、`crates/infra-providers-compat/src/{adapter.rs, bound.rs}`
- Test: `tests/test_suite/suite/domain/usage/p5_service_tier.rs`、`tests/test_suite/suite/infra_providers/p5_service_tier.rs`

**Interfaces:**
- Consumes：既有 `normalize.rs::service_tier(raw: Option<&str>) -> Result<ServiceTier, UsageError>`（代码核对：当前只认 `standard`、`priority`、`batch`、`flex`，其余值 `UsageError::UnknownServiceTier`，由 Anthropic 与 Gemini 的 usage 结构调用，OpenAI 路径没有调用，所以 OpenAI 的 `Usage.service_tier` 恒为 Standard），`chat::Response.service_tier`、`chat::Chunk.service_tier`（`Nullable<String>`，响应顶层），`responses::Response.extra["service_tier"]`，`SpecCostBound`。
- Produces：**只保留一个实现**，不新建 `from_wire`，也没有"未知回落 Standard"的第二套。扩展既有函数：新增 `default` 与 `auto` 映射 Standard，`fast` 映射 Priority（参考实现 `litellm/litellm_core_utils/llm_cost_calc/utils.py:95-103` 的表，OD-6），`scale` 与其余未知值保持 `UnknownServiceTier`（失败关闭）。OpenAI 与 Responses 的 normalize 把响应顶层值传入该函数。适配器遇到 `UnknownServiceTier` 时不当作 malformed（上游已执行并计费），而是该次结算 `usage_source = ContractEstimated`、`service_tier` 取该请求可能解析到的最高档（见下）、ERROR 日志（`raw` 限长 32 并转义）。`SpecCostBound::bound` 按请求的 `service_tier`（`auto`、`priority`、`flex`、缺省）取"请求可能解析到的最高有价档"计价上界，不因响应缺失而低估。

- [x] **Step 1: 写失败测试**：`default_and_auto_map_to_standard`、`flex_priority_and_fast_map_to_their_tiers`、`scale_and_unknown_fail_closed`、`unknown_tier_in_a_billed_response_settles_contract_estimated_at_the_highest_tier_not_malformed`（改坏版本：回落 Standard 或判 malformed 必须失败）、`tier_is_read_from_the_response_top_level_not_usage`（响应体 `usage` 内放 `service_tier: "priority"`、顶层 `default`，期望 Standard，改坏版本：读 usage 内必须失败）、`responses_tier_is_read_from_extra`、`stream_takes_the_first_non_null_chunk_tier`、`bound_prices_the_highest_tier_the_request_may_resolve_to`（请求 `auto` 或 `priority` 时上界取最高有价档，改坏版本：按 Standard 必须失败）、`request_priority_with_response_default_bills_standard_and_logs`、`price_selects_the_tier_rate_when_catalog_has_one`（目录有 `_priority` 价时取该价，无则 `price_tier_fallback` 记录）、`anthropic_and_gemini_tier_behaviour_is_unchanged`（P0 既有用例不回归）。夹具响应取自官方 API 参考示例（文件头注明来源）。
- [x] **Step 2: 红灯**（一次 CP 编译检查）。
- [x] **Step 3: 扩展 `service_tier`、改 normalize 签名与全部调用点、适配器设置与 bound。**
- [x] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite p5_service_tier domain::usage`，期望 PASS。
- [x] **Step 5: 提交** `feat(usage): normalize the response-level service tier through the single existing function`。

### Task 4: 免费额度：计数、结算内扣减与 `free_units`（§6.4 `search_free_requests`、§8.23.9、§8.2 锁顺序，OD-13、OD-14）

**Files:**
- Create: `crates/domain/src/cost/free_quota.rs`、`crates/app/src/billing/free_quota.rs`
- Modify: `crates/domain/src/cost/mod.rs`、`crates/ports/src/billing.rs`（`SettleItem` 增加 `free_quota: Option<FreeQuotaClaim>`）、`crates/infra-postgres/src/billing/settle.rs`、`crates/app/src/billing/mod.rs`
- Test: `tests/test_suite/suite/domain/cost/p5_free_quota.rs`、`tests/test_suite/suite/infra_postgres/p5_free_quota.rs`、`tests/test_suite/suite/app/billing/p5_free_quota.rs`、`tests/test_suite/suite/infra_postgres/billing/concurrency.rs`（追加含 claim 的交错用例，既有用例不改）

**Interfaces:**
- Consumes：`Prices::free_requests() -> Option<&FreeRequests>`、`CostBreakdown { total, lines, price_missing, .. }`、`CostLine { meter, quantity, unit_price, amount }`、`Meter::WebSearch(SearchTier)`、`SettleItem`、`SettlementBatch`、`settle.rs` 的 `lock_operations` 与 `lock_accounts`（头注释写明账户 delta 与金额在账户锁之后计算，即先锁后算）。
- Produces（**新增**）：`domain::cost::free_quota::{freed_units(allowance: u64, units: u64, total_after: u64) -> u64, period_start(period: FreePeriod, at: jiff::Timestamp) -> jiff::Timestamp, group_key(free: &FreeRequests, model: &str) -> String, FreeQuotaClaim { credential: CredentialId, group: String, period_start: jiff::Timestamp, allowance: u64, units: u64 }, discount(breakdown: CostBreakdown, freed: u64, meter: &Meter) -> Result<CostBreakdown, CostError>}`。`freed_units` 逐字对等设计公式 `max(0, min(units, allowance - (total_after - units)))`（饱和算术）。`group_key` 在 `shared_group` 缺省时取目录模型 id（OD-13）。`SettleItem.free_quota: Option<FreeQuotaClaim>`（默认 `None`，既有构造点全部补 `free_quota: None`，`grep -rn "SettleItem {" crates tests` 作完成门禁）。`app::billing::free_quota::claim_for(prices: &Prices, usage: &Usage, credential: Option<CredentialId>, model: &str, at: jiff::Timestamp) -> Option<FreeQuotaClaim>`：条目无 `search_free_requests`、`credential` 为 `None`（BYOK，OD-13 不给折扣）、缓存命中、或无 web search 调用时为 `None`，单位数按 `web_search_billing_unit` 取查询数或 1。
- **事务顺序（方案 A，[设计方决定]，控制方裁定，用户可否决）**：§8.2 约束的是加锁顺序，不是数据依赖，settle.rs 本来就是先锁账户再算金额。含 claim 的结算在 `lock_operations` 之后、`lock_accounts` 之前，按主键排序 `INSERT … ON CONFLICT DO NOTHING` 再 `SELECT … FOR UPDATE` 计数行，仅对**非终态**的 operation 行才锁计数行与扣减（终态行保持既有结果，不重复扣，M2），`UPDATE used = used + units RETURNING used` 得 `total_after`，`freed_units` 得扣减量，`discount` 后的金额进入账户 delta、rollup 与 usage event。锁顺序变为 ①②④③，无环：只有结算事务拿④，且拿了④之后只拿③，没有事务先持有③再请求④，准入事务不拿④。上界不扣减免费额度，准入路径不读计数表。**备选方案 B**：保持 ①③④，在 S2 之后追加 S2b 锁计数行，再回改 Applied 金额、usage event 与 `SettleOutcome`，多一轮改写且三处金额需保持一致，不采用。设计回写 §8.2 与 §8.23.9 各一句（Task 44）。

- [x] **Step 1: 写失败测试**：`freed_units_matches_the_documented_formula`（表驱动，含 `total_after <= units`、额度已耗尽、恰好跨过的边界，改坏版本：用 `total_after` 代替 `total_after - units` 必须失败）、`period_start_is_utc_day_and_month_start`、`group_key_falls_back_to_the_model_id_when_shared_group_is_absent`、`claim_is_none_for_byok_cache_hit_and_entries_without_free_requests`、`discount_reduces_quantity_amount_and_total_consistently`、`free_quota_does_not_change_the_upper_bound`、`free_units_are_never_deducted_twice_for_one_operation`（同一 operation 重复结算，`used` 只增一次，改坏版本：对终态行也扣减必须失败）、`concurrent_settlements_never_free_more_than_the_allowance`（真实 PG，N 个并发 operation 共享一个计数行，改坏版本：不锁行必须失败）、`period_rollover_starts_a_new_counter_row`、`spend_event_records_free_units_and_discounted_cost`、`claim_and_plain_settlements_interleave_without_deadlock_on_the_same_budget_account`（`concurrency.rs` 追加，含 claim 与不含 claim 的结算并发 200 轮）。夹具价格取内嵌目录快照中带 `search_free_requests` 的真实条目，不断言金额字面量。
- [x] **Step 2: 红灯。**
- [x] **Step 3: 实现 domain 函数、`claim_for`、`SettleItem` 字段与事务**，`xtask sqlx-prepare`。
- [x] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite p5_free_quota`，再跑 P2 的 `app::billing` 与 `infra_postgres::billing` 过滤集确认既有 `concurrency.rs` 用例不变，期望 PASS。
- [x] **Step 5: 提交** `feat(billing): count search free quota in the settlement transaction`。

### Task 5: fine-tuning 训练覆盖价 `training_cost_per_token`（§6.4，§8.18.3 D 表）

**Files:**
- Modify: `crates/domain/src/cost/key.rs`（覆盖价字段名解析）、`crates/domain/src/cost/lower.rs`（仅在核对确认需要时）
- Test: `tests/test_suite/suite/domain/cost/p5_training_override.rs`、`tests/test_suite/suite/app/p5_training_override.rs`

**Interfaces:**
- **前置于 P4 Task 19**：P4 计划称"覆盖价字段经 `ServiceUnit::TrainingTokens` 计量，无需新增类型"，但代码核对 `key.rs` 不识别 `training_cost_per_token`（`meter.rs` 注释"目录无此字段"），因此本任务必须先于 P4 Task 19 的 `fine_tuning_without_override_price_is_unboundable` 与计价用例合入，依赖与对照表已写明。\n- Consumes：`Feature::TrainingToken`、`ServiceUnit::TrainingTokens`、`BoundUnit::TrainingTokens` 与 `BoundInputs.training_tokens_times_epochs`、`PriceKey::parse`、P2 的 `price_override_versions`、P4 Task 19 的 `FineTuningEndpoint`（上界 `训练文件 token 上界 × n_epochs`，缺覆盖价时 `Unboundable`，P4 Task 19 已写该行为，本任务不重复端点逻辑）。
- Produces：**Step 1 先核对**：`PriceKey::parse` 与 `lower` 对覆盖价内容里的 `training_cost_per_token` 键是否识别（代码核对：`key.rs` 与 `lower.rs` 目前没有该字段名，只有 `Feature::TrainingToken` 与 `ServiceUnit::TrainingTokens`）。未识别则在 `key.rs` 的 meter 表加 `"training_cost_per_token" => Meter::Feature(Feature::TrainingToken)`，且该键只在覆盖价内容中有效：目录快照里出现该键视为"未识别"（保持设计"目录无此字段"），不进入目录价格。

- [x] **Step 1: 写失败测试**：`override_content_with_training_cost_per_token_prices_training_tokens`、`catalog_entry_with_training_cost_per_token_is_reported_unrecognised`（改坏版本：目录也接受必须失败）、`training_tokens_without_override_land_in_price_missing`、`override_revision_change_does_not_reprice_an_admitted_operation`（路线图 Review Focus：准入后修改覆盖价不影响已准入 operation）、`fine_tuning_without_override_price_is_unboundable`（经 P4 Task 19 的 `FineTuningEndpoint` 与桩，硬预算下 402 `cost_unbounded`，与 `budget_exceeded` code 不同）。
- [x] **Step 2: CP 红灯。**
- [x] **Step 3: 实现键解析**（核对结论写入提交正文）。
- [x] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite p5_training_override`，期望 PASS。
- [x] **Step 5: 提交** `feat(cost): recognise the training token override price`。

### Task 4b: `spend_rollups` 的 org_team 范围（用户裁定 2026-11-09，FOCUS 导出的团队列）

**状态**：已实现（`chore(db)` 0c59cf5f83，实现 dd44b3f4f5）。

**Files:** Modify: `scripts/schema.sql`（`spend_rollups.scope_type` 的 CHECK 加 `org_team`）、`crates/infra-postgres/src/billing/settle.rs`（`rollup_keys`）；Test: `tests/test_suite/suite/infra_postgres/p5_rollup_org_team.rs`，`infra_postgres/billing/admit.rs` 的两处行数断言（`(3+2)*2` 与 `3*2` 各加 org_team 一个范围）

**设计（本任务写回设计 §8.7 rollup 与 §8.16 FOCUS 导出）：**
- 范围名 `org_team`，`scope_id = <org_id>:<team_id>`（两段 26 位 ULID，冒号分隔，与现有范围同为 ULID 文本）。每个 operation 在 `org_team` 范围恰好写一行（按日与按月各一行），与现有范围同事务、同一 `rollup_keys`，所以结算路径与补价调整（`pricing.rs` 经同一函数）都自动写入。
- 无团队的请求：账本里 `billing_operations.team_id` 与 `spend_events.team_id` 都是 `NOT NULL`，team 又必属于一个 org，所以不存在无团队的请求，不需要空团队行。若今后放宽该列，规则是 `scope_id = <org_id>:-`，仍保证一个 operation 一行，org 总额等于各 org_team 行之和。
- 不变量：一个组织的所有 `org_team` 行之和等于其 `org` 范围行（同周期、同资源、同 provider）。
- **存量（用户裁定 2026-11-09：不回填，不建重建任务）**：项目尚未上线。本变更之前已结算的日子没有 `org_team` 行，所以 FOCUS 导出的团队列对这些日子为空。
- 消费者：B 轨 P8 Task 30 的 FOCUS 导出读该范围，按 `scope_id` 拆出 org 与 team。

- [x] 测试：`org_team_rollups_add_up_to_the_org_rollup_and_each_equals_its_team`（真实 PG：两个团队三个请求，org_team 行之和等于 org 行，每个 org_team 行等于对应 team 行，月度请求数为 3）。变异 2 个（去掉范围、scope_id 用错）。

### Task 5b: 覆盖价叠加进准入的 `PriceLookup`（用户裁定 2026-11-09）与 Task 5 收尾

**状态**：已实现（b3235ed83a）。快照的 `GlobalConfig.price_overrides` 与 `overrides_revision` 在同一连接读出，重载器在目录文档上叠加（`CatalogDocument::with_price_overrides`、`Prices::overlaid`），目录不再接受训练价键（`lower_override_entry` 只给覆盖路径）。P4 的 fine-tuning 用例改用 `Rig::publish_price_override`。

**问题（代码核对）**：`SnapshotPrices::model` 与 `attempt.rs::pricing` 都只读目录行，`price_override_versions` 只在补价重算里用（`app/pricing/backfill.rs`），所以训练覆盖价在准入时取不到，fine-tuning 在硬预算下永远 `cost_unbounded`，且 P4 的 fine-tuning 用例用 `swap_catalog_with` 把价格塞进目录行来绕过。

**设计：**
- 叠加发生在快照装配时，不在热路径：重载器读到快照的 `global.overrides_revision` 之后，按该版本读 `price_override_versions` 的内容（版本行不可变，所以与快照同一代，不需要事务一致读），用 `parse_model_prices` 解析，再生成一份"叠加后的目录文档"放进快照。准入与结算的 `lookup` 仍读 `snapshot.catalog`，没有每请求的数据库读，没有每请求的克隆。
- 叠加规则与补价重算一致：一个覆盖条目按目录同一规则降低，替换同名目录条目的价格，保留目录的能力字段；目录里没有的模型由覆盖价新建条目，能力字段取空。被拒绝的覆盖条目（`rejected`）不进入叠加，ERROR 日志，与补价重算同口径。
- `price_version = (catalog_version_id, overrides_revision)` 已含覆盖版本，叠加不改变其含义。
- Task 5 收尾：目录拒绝 `training_cost_per_token`（`lower_entry` 把它记为 unrecognised），覆盖路径用 `lower_override_entry` 接受。P4 的 fine-tuning 用例改为发布真实覆盖版本并重载快照。
- 测试：覆盖版本存在时 fine-tuning 在硬预算下不再 `cost_unbounded`；覆盖版本不存在时仍 `cost_unbounded`；覆盖价改版后已准入的 operation 仍按其准入时的 `price_version` 结算；叠加后的快照在同一代内与 `overrides_revision` 一致；准入基准不退化（`xtask bench` 的 admission 用例或新增廉价守卫）。

### Task 5c: Messages 与 Responses 经 Chat deployment 的桥接响应接线（用户裁定 2026-11-09，Finding 2）

**状态**：已实现（提交 5a5b9f3a9e、ff48b6f0c2）。`app::inference::bridged` 承载响应方向，`CallEndpoint` 增加 `serves_bridge`、`to_chat`、`from_chat_response`、`from_chat_stream`，`[bridge]` 配置段与 `PipelineServices.effort` 接入启动。设计已写回 §7.5.1。

**问题**：P3 Task 40a、40b 只做了桥接器的响应与流方向，流水线仍对"Messages 请求落在 Chat deployment"返回 501（`serving Messages requests with a Chat deployment needs a bridge response direction that is not available yet`）。本任务把响应方向接进 `app::inference` 的非流式与流式路径，覆盖 Messages 经 Chat 与 Responses 经 Chat，非流式与流式，行为测试覆盖请求与响应两个方向。设计写回 §7.5 与 §8.4。

### Task 6: HF tokenizer 与 provider 到 tokenizer 的生产映射（E-T23-1，D33，OD-7）

**状态**：已实现（提交 3b7b2566b2）。Step 0 三项答复（2026-11-10）：允许下载 tokenizer.json 到树外新目录，固定版本与 SHA-256，不提交；允许 onig 特性；golden 只取发布方公布的文本与 id。首批只钉 `gpt2`（`openai-community/gpt2` 修订 `607a30d7`，id 来自 tiktoken `tests/test_simple_public.py`），其余候选核对不到发布方公布的 id，不钉，所有内置 provider spec 维持 `context_window`。`[tokenizers] dir` 缺文件或 SHA-256 不符时记 ERROR 且该 tokenizer 不提供，不回落到 o200k。musl 与 aarch64 交叉构建在本机失败，登记为 补-g。

**Files:**
- Create: `crates/infra-tokenizer/src/hf.rs`
- Modify: `crates/infra-tokenizer/{Cargo.toml, src/lib.rs}`、根 `Cargo.toml`（`tokenizers` 依赖）、`crates/server/src/startup.rs`（`SpecSet::builtin(&[])` 与 `fn tokenizers()` 改为同一来源）、`config/litellm.example.toml`（`[tokenizers]`）、`crates/server/src/config.rs`
- Test: `tests/test_suite/suite/infra_tokenizer/p5_hf.rs`、`tests/test_suite/suite/server/p5_tokenizer_wiring.rs`；夹具 `tests/test_suite/fixtures/tokenizer/hf/<name>/{texts.jsonl, SOURCE.md}`

**Interfaces:**
- Consumes：`ports::tokenizer::{Tokenizer, TokenizerError}`、`TiktokenTokenizer`、`Encoding`、`Capabilities.tokenizer: Option<&'static str>`、`validate(.., tokenizers: &[&'static str], ..)`、`startup.rs` 的 `Tokenizers = BTreeMap<&'static str, Arc<dyn Tokenizer>>`。
- Produces（**新增**）：`infra_tokenizer::hf::{HfTokenizer, HF_TOKENIZERS: &[HfPin]}`，`HfPin { name: &'static str, sha256: &'static str, file: &'static str }`；`HfTokenizer::load(pin: &HfPin, dir: &Path) -> Result<HfTokenizer, TokenizerError>` 读取 `<dir>/<file>`，核对 sha256 等于 `pin.sha256`，不符失败关闭；`impl Tokenizer for HfTokenizer`（`count` 对特殊 token 拼写按普通文本计数，与 tiktoken 实现一致）。`infra_tokenizer::builtin_names() -> Vec<&'static str>` 是 spec 校验与启动装载的**唯一**名单来源（tiktoken 两个加上已钉的 HF 名），`startup.rs` 把它传给 `SpecSet::builtin`，删除 `&[]`。`[tokenizers] dir`（tokenizer.json 所在目录，不编译进二进制，OD-7 推荐）缺文件时按名单项失败：引用该名的 spec 所在 deployment 为 `Unboundable` 并 ERROR，而不是回落到 o200k。首批 `HF_TOKENIZERS` 的内容由 Step 1 核对决定（候选是 A.1 中其模型发布方公开 tokenizer 的家族，每一项需要钉 sha256 与来源），**核对不到可验证 golden 的 provider 不钉**，维持 `context_window`。

- [x] **Step 0: 执行前须问用户的三个前置检查点（不得自行决定）**：(a) 下载 `tokenizer.json` 与各模型许可是否可接受，(b) `tokenizers` crate 的 `onig` 特性会编译 C 代码，与"不装系统库"的既有决定需先确认，先评估纯 Rust 的 `fancy-regex` 等替代特性并给出对比，(c) golden 若由外部工具生成属于零 Python 边界，改为**只钉有官方公布测试向量的模型**，没有官方向量的模型不钉。三项答复写入提交正文。\n- [ ] **Step 1: 核对并写失败测试**：先确定首批钉哪些 tokenizer（来源页、许可、sha256 与 golden 的生成工具写入 `SOURCE.md`，golden 由一次性外部工具产生，工具名与版本入档，不入仓），再写 `hf_count_matches_the_golden_file`（每个钉住的 tokenizer 一个 `texts.jsonl`，断言 `count == tokens`，输入覆盖中英文、emoji、特殊 token 拼写、空串、超长串）、`hf_load_rejects_a_file_with_the_wrong_sha256`（改坏版本：不核对必须失败）、`hf_load_missing_file_fails_closed_not_to_o200k`、`builtin_names_is_the_single_source_for_spec_validation_and_startup`、`production_spec_naming_a_pinned_tokenizer_validates`（用测试内 spec 片段，`tokenizer:<name>` 在生产构造路径下通过，改坏版本：`SpecSet::builtin(&[])` 必须失败）、`capabilities_tokenizer_is_some_for_a_spec_that_names_one`、`special_token_spelling_counts_as_ordinary_text`。
- [x] **Step 2: CP 红灯。**
- [x] **Step 3: 实现 `hf.rs`、`builtin_names`、`startup.rs` 与配置接线**。
- [x] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite infra_tokenizer server::p5_tokenizer_wiring`，期望 PASS。
- [x] **Step 5: 提交** `feat(tokenizer): add pinned hf tokenizers and wire spec tokenizer names in production`。

### Task 7: provider 台账与一致性门禁（附录 A.1 的机器可检查副本）

**状态**：已实现。台账为 215 行，另含 crate 与 note 两列，家族与 crate 逐行取自设计 A.1，其余取自附录 B。`every_implemented_ledger_row_has_a_registered_adapter_or_spec` 在本任务只覆盖 compat 行，原生适配器行的注册核对因 `ProviderRegistry` 尚不能枚举 id，改在 Task 8 的单一装配入口落地。

**Files:**
- Create: `tests/test_suite/fixtures/provider_ledger.toml`、`tests/test_suite/suite/app/providers/p5_ledger.rs`
- Modify: `tests/test_suite/suite/app/mod.rs`（加 `mod providers;`，共享文件）
- Test: 同上

**Interfaces:**
- Produces：`provider_ledger.toml` 的 215 行，每行 `{ id, family, mode = "spec"|"spec_quirks"|"native"|"cloud"|"media"|"p3_sample"|"deferred", task, tier, status = "not_started"|"implemented"|"n/a", deferred_to = "" }`，内容与本计划附录 B 逐行一致（Step 3 由附录 B 转写，`id` 集合必须等于设计 A.1 的 215 个 id）。门禁测试读取该文件，与运行时注册结果比对。

- [x] **Step 1: 写失败测试**：`ledger_ids_are_unique_and_total_215`、`every_registered_builtin_spec_id_is_in_the_ledger_as_implemented`（遍历 `SpecSet::builtin` 的 id 与 aliases，缺一或多一都失败，改坏版本：注册表多一个 spec 不进台账必须失败）、`every_implemented_ledger_row_has_a_registered_adapter_or_spec`、`deferred_rows_name_the_owning_phase`、`ledger_tier_is_one_of_t0_to_t3_or_dash`、`ledger_matches_the_design_a1_table_row_for_row`（读取设计附录 A.1 的 215 行 id、家族与 crate 列逐行比对，设计表变化时本用例失败，作为台账的自动一致性检查）、`compat_crate_spec_count_matches_the_ledger`（compat crate 实际 spec 数为 A.1 的 118 加 aiml 与 assemblyai 的 chat 两份共 120，台账 `note` 写明这两份 chat spec 放在 compat、其余端点在 media crate，设计 §7.3.2 的 118 在 Task 44 回写时说明）。别名行的解析用例 `alias_rows_resolve_through_the_alias_table` 在 Task 13 才加入，Task 7 不含。
- [x] **Step 2: CP 红灯。**
- [x] **Step 3: 转写台账**（初始除 P3 样板 15 行与 deferred 11 行外全部 `not_started`），每个批次任务的 Step 把本批行改为 `implemented`。
- [x] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite app::providers::p5_ledger`，期望 PASS。
- [x] **Step 5: 提交** `test(providers): add the provider ledger and its consistency gate`。

### Task 8: provider 装配与凭证分发的单一入口（§7.2，§8.13，P3 Task 26 `providers.rs`）

**状态**：已实现（用户裁定 2026-11-10：Provider 增加 `host_credentials`，Vertex 的 `credentials_for` 对客户端 key 返回 GcpToken）。凭证选择逻辑在 `app::providers::ProviderCredentials`（`CredentialStore` 与按 `CredentialKind` 注册的 `TokenSource`），server 只保留存储实现与 aws、azure ad、gcp 三个 source。与计划文字的偏差：`Provider::credentials_for` 不带 `d` 参数（透传凭证路径没有 deployment 行）；host 身份只对无凭证行、无客户端 key 的全局 deployment 询问，组织的 deployment 在此情形直接失败（错误文本改为通用的 "an organization's deployment has no credential of its own"）；Vertex 部署上存的 api_key 型凭证拒绝 [用户裁定 2026-12-04：Vertex 部署的 api_key 型凭证拒绝（配置错误，不发送），只接受 GCP 服务账号与宿主身份]，撤回 653cf82021 中实现者的自行裁定，经 `Provider::takes_stored_api_key`（Vertex 为 `false`）在打开凭证前拒绝，测试 `infra_providers::google::{a_stored_api_key_on_a_vertex_deployment_is_a_configuration_error_and_nothing_is_sent, a_client_key_on_a_vertex_deployment_is_still_sent_as_the_access_token}`。各族 crate 的 `all()`（compat、native、anthropic、openai、google、aws、azure_ai）已落地，`server::providers::build` 只按族调用 `all`，不再列出适配器，新 provider 在各自 crate 的 `all` 里加一行。测试 `infra_providers::p5_assembly::{the_family_crates_register_every_native_provider_and_every_compat_spec, a_second_native_adapter_registers_without_touching_server_providers}` 与 `app::providers::p5_assembly::a_request_key_is_the_only_credential_a_call_to_a_request_url_gets`（客户端 URL 随请求 key 走时，不询问存储凭证源与宿主身份）已加。台账原生行的核对改为与各 crate 的 provider id 常量比对。

**Files:**
- Modify: `crates/ports/src/provider.rs`、`crates/server/src/providers.rs`
- Create: `crates/app/src/providers/mod.rs`
- Test: `tests/test_suite/suite/app/providers/p5_assembly.rs`、`tests/test_suite/suite/server/p5_credentials.rs`

**Interfaces:**
- Consumes：`ProviderRegistry::new`、`ProviderPorts`、`Provider`、`ResolvedCredentials`、`ProductionCredentials`（现按 provider 名分支，只接受 `CredentialPayload::ApiKey`）、`CredentialKind`、`CredentialRow`。
- Produces（**新增**）：`Provider::credentials_for(&self, d: &DeploymentView<'_>, key: &SecretValue) -> Option<ResolvedCredentials>`（默认 `None`，api_key 型适配器覆盖，`CompatAdapter` 把现有 `credentials_for(Option<SpecProtocol>, &SecretValue)` 并入，`OllamaAdapter` 同），`ports::provider::TokenSource`（trait，`fn resolve<'a>(&'a self, row: &'a CredentialRow, d: &'a DeploymentRow) -> BoxFuture<'a, Result<ResolvedCredentials, TokenSourceError>>`，命名避开 `domain::usage::event::CredentialSource` 与 `domain::credential::CredentialError`，`TokenSourceError` 不含秘密，`Debug` 手写），`server::providers::TokenSources`（`CredentialKind` 到 `Arc<dyn TokenSource>` 的映射，`ProductionCredentials` 按 `CredentialKind` 分发而不是按 provider 名，api_key 走 `Provider::credentials_for`）。本任务重构 `server/src/providers.rs`，而 P4 声明只有其 Task 27 改动该文件，因此本任务**在 P4 Task 27 之后串行**，两者不并行。`providers::build` 改为接收一个 `Vec<ProviderPorts>` 与 `TokenSources`，**各族 crate 暴露自己的装配函数**（`infra_providers_compat::all(deps, specs) -> Result<Vec<ProviderPorts>, UnregisteredQuirk>`、`infra_providers_native::all(deps) -> Vec<ProviderPorts>` 等），后续批次只在各自 crate 的装配函数里加一行，`server/src/providers.rs` 不再随 provider 增长（P4 并行性说明的"共享文件"冲突由此消除）。凭证源按 `credential_kind` 决定：未配置源的 kind 返回 `AppError::Internal("the credential kind is not served by this provider")` 并 ERROR，与现行为一致。

- [x] **Step 1: 写失败测试**：`api_key_credentials_resolve_through_provider_credentials_for`（行为与现状相同，改坏版本：仍按 provider 名分支必须失败）、`unconfigured_credential_kind_is_refused_without_leaking_the_payload`、`a_second_native_adapter_registers_without_touching_server_providers`（测试内最小适配器经 `native::all` 之外的装配入口注册，`ProviderRegistry` 能路由到它）、`credential_error_debug_and_display_carry_no_secret`、`registry_rejects_mixed_ports_across_family_crates`（沿用 P3 `RegistryError::MixedPorts`）。
- [x] **Step 2: CP 红灯。**
- [x] **Step 3: 实现 trait 方法、`TokenSource`、`TokenSources` 与各 crate 装配函数**，迁移 `OllamaAdapter` 与 `CompatAdapter` 的凭证格式化，删除 `ProductionCredentials` 中的 `adapters` 与 `ollama` 字段及 `serves`/`format` 的名称分支。
- [x] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite p5_assembly p5_credentials`，另跑 `cargo build --profile release-fast -p litellm-server` 一次并跑 P3 的 `server::p3_wiring` 过滤集确认启动与凭证行为不变，期望 PASS。
- [x] **Step 5: 提交** `refactor(providers): dispatch credentials by kind and register adapters per family crate`。

### Task 9: spec 引擎一：服务声明、校验与服务实现注册表（§7.4.2，§8.18.3 A 表，P4 Task 4）

**状态**：已实现。与计划文字的偏差（E-P5T9-1 至 E-P5T9-4，已回写设计 §7.4.2）：`SpecService`、`ServiceSpec`、`ServiceUnits`、校验与 `ServiceImpl`、`ServiceRegistry` 在 `infra-providers-core`（`spec.rs`、`validate.rs`、新 `services.rs`），因为 `CompatAdapter` 与 `validate` 在 core，compat crate 的 `spec.rs`、`validate.rs`、`adapter.rs` 只是再导出；`SERVICE_IMPLS` 静态表在 `infra-providers-compat/src/services.rs`（core 不能依赖 compat 里的实现）。`validate` 不查注册表，`validate_services(spec, registry)` 单独查，`SpecSet::builtin` 两者都跑。没有 `native` 的服务必须显式声明路径（不用 OpenAI 默认路径）。`[cost_bound]` 不增新规则：服务请求的 `bound` 在 9b、9c 之前一律 `Unboundable { unit = 服务名, reason = "no_evidence" }`。`ServiceUnits` 取 `count|pixels|seconds|characters|tokens|queries|search_units|pages|credits`，每个服务接受的子集由 `SpecService::units` 定。服务不被 `[[protocols.model_rules]]` 收窄。声明服务的端口在 9b、9c、19 之前调用返回 Server 类失败（无内置 spec 声明服务，生产不可达）。

**Files:**
- Create: `crates/infra-providers-compat/src/services.rs`
- Modify: `crates/infra-providers-compat/src/{spec.rs, validate.rs, adapter.rs}`
- Test: `tests/test_suite/suite/infra_providers/p5_services.rs`

**Interfaces:**
- Consumes：P4 Task 4 的端口 trait（按其签名实现），`EndpointPaths`（已有 `image_generations`、`audio_transcriptions`、`audio_speech`、`rerank`），`EndpointFamily`。
- Produces（**新增**）：`spec::SpecService`（`ImagesGenerate`、`ImagesEdit`、`ImagesVariation`、`AudioTranscription`、`AudioSpeech`、`Rerank`、`Moderations`、`Ocr`，`family(self) -> EndpointFamily`、`name(self) -> &'static str`）、`ProviderSpec.services: BTreeMap<SpecService, ServiceSpec>`（TOML `[services.<name>]`，`schema_version` 保持 1，加法）、`EndpointPaths` 增 `image_edits`、`image_variations`、`moderations`、`ocr`（可选）。`ServiceSpec { stream: bool, units: ServiceUnits, native: Option<String> }`，`native` 指向编译期注册的服务实现（`services::SERVICE_IMPLS: phf::Map<&'static str, &'static dyn ServiceImpl>`，`ServiceImpl` 按 P4 Task 4 的对应端口构造请求并解析响应），用于线格式不是 OpenAI 形的服务（设计 §7.3.2 "mistral 的 OCR 由同 crate 的 OCR port 实现"），`native` 为空时走 Task 9b、9c 的通用 OpenAI 形实现。`ServiceUnits` 声明计量来源。**本任务只建立声明、校验与注册表，不实现任何具体服务。**`validate` 增规则：服务声明必须能解析路径，`units` 必须对应已注册的 `ServiceUnit`，`native` 必须在 `SERVICE_IMPLS` 中注册，`[cost_bound]` 对每个声明服务可求值（沿用规则 8），无证据的服务按 `Unboundable`。`CompatAdapter::ports()` 只为声明的服务填对应端口。这是 `adapter.rs` 的非加法改动，见并行性说明。

- [x] **Step 1: 写失败测试**：`spec_with_a_rerank_service_exposes_only_the_rerank_port`（改坏版本：多开其他端口必须失败）、`service_without_a_resolvable_path_is_rejected`、`service_units_must_name_a_registered_service_unit`、`native_service_impl_id_must_be_registered`、`service_without_evidence_is_unboundable_under_hard_budget`、`unsupported_service_on_a_deployment_is_filtered_by_capability`、`existing_six_spec_hashes_are_unchanged`（`schema_version` 与既有字段未改）。
- [x] **Step 2: CP 红灯。**
- [x] **Step 3: 实现声明、校验、注册表与端口填充。**
- [x] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite infra_providers::p5_services infra_providers::spec infra_providers::compat`，期望 PASS。
- [x] **Step 5: 提交** `feat(compat): declare call-shape services in provider specs`。

### Task 9a-bis: infra-http 流式请求体（用户裁定 2026-11-10，9b 的前置）

**Files:**
- Create: `crates/infra-http/src/upload.rs`
- Modify: `crates/infra-http/src/{client.rs, lib.rs}`、`crates/infra-providers-core/src/{transport.rs, form.rs, adapter.rs, services.rs}`
- Test: `tests/test_suite/suite/infra_http/upload.rs`

**Interfaces:**
- Produces（**新增**）：`infra_http::UploadBody::new(source, max, cancel)`（`http_body::Body`，分块，不整体缓冲，超过 `max` 字节即失败，`cancel` 取消即中断），`OutboundClient::send_stream(http::Request<UploadBody>)`（与 `send` 同一 URL 策略与 origin 绑定，不跟随重定向；超限返回 `HttpError::BodyTooLarge`，取消返回 `HttpError::Transport`）。`core::transport::Outgoing`（`Buffered | Streamed`），`Transport::send` 接受 `impl Into<Outgoing>`，既有调用点不变；流式超限映射为 `BadRequest` 且 `sent = true`（上游已见到部分字节）。`Form::finish_streaming(files, allowed)` 把文本字段与各文件 part 串成一个流，不读入内存。
- [x] **Step 1: 写失败测试**：`a_large_upload_streams_with_bounded_buffering`（慢读上游，在途字节峰值有界）、`an_upload_over_its_cap_aborts_the_upstream_request`、`a_cancelled_upload_cuts_the_upstream_request`。
- [x] **Step 2: 实现。**
- [x] **Step 3: 过滤测试** `cargo test --profile release-fast --test test_suite infra_http::upload`，期望 PASS。
- [x] **Step 4: 提交** `feat(http): stream request bodies through the outbound client`。

### Task 9b: spec 引擎一续：images 与 audio 的通用 OpenAI 形实现（含 multipart 与 usage 单位来源）

**Files:**
- Modify: `crates/infra-providers-compat/src/{services.rs, bound.rs}`
- Test: `tests/test_suite/suite/infra_providers/p5_services_media.rs`

**Interfaces:**
- Consumes：Task 9，Task 2 的 `ServiceUnit::{ImageInCount, ImageOutPixels}`，P4 Task 13 的 multipart 流式层与 `ImagesProvider`、`AudioProvider`。
- Produces：images 的 generate、edit、variation 与 audio 的 transcription、speech 的通用实现。`ImageInCount` 由 edit 与 variation 的输入图片张数填充，`ImageOutPixels` 由响应的宽、高、张数填充（仅声明 `units = "pixels"` 的 spec）。上界按 §6.4 CostBound 规则表（图片 `n × 档位`、音频容器头时长），规则实现复用 domain 函数。文件 part 不整体缓冲。

- [x] **Step 1: 写失败测试**：`images_generate_bound_uses_declared_units`、`images_edit_counts_input_images_into_image_in_count`、`image_output_pixels_are_width_times_height_times_count`、`audio_transcription_streams_multipart_without_buffering`（改坏版本：整体缓冲必须失败）、`speech_response_is_streamed_and_first_byte_is_the_commit_point`、`image_response_base64_size_is_capped`、`service_response_size_is_capped`。D 类夹具取官方 API 参考示例（注明来源与日期）。
- [x] **Step 2: CP 红灯。**
- [x] **Step 3: 实现。**
- [x] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite p5_services_media`，期望 PASS。
- [x] **Step 5: 提交** `feat(compat): add generic images and audio services`。

### Task 9c: spec 引擎一续：rerank、moderations 与 OCR 的通用实现

**状态**：已实现（E-P5T9C-1 至 E-P5T9C-4，已回写设计 §7.4.2）。测试文件按计划 `p5_services_text.rs`，既有 `service_without_evidence_is_unboundable_under_hard_budget` 改用 `native` 声明（通用 rerank 现在可定界）。`search_units` 上界的超长文档切块由 Task 9d 落地（用户裁定 E-P5T9C-4）。

**Files:**
- Modify: `crates/infra-providers-compat/src/{services.rs, bound.rs}`
- Test: `tests/test_suite/suite/infra_providers/p5_services_text.rs`

**Interfaces:**
- Consumes：Task 9，P4 Task 4 的 `RerankProvider`、`ModerationsProvider`、`OcrProvider`。
- Produces：三类服务的通用实现。rerank 的计量取 `billed_units.search_units`（权威）、`queries` 或 `tokens`，OCR 取 `pages`。

- [x] **Step 1: 写失败测试**：`rerank_request_is_built_with_declared_path_and_auth`（`FaultProxy` 捕获）、`rerank_billed_units_not_double_counted`（改坏版本：search units 与 tokens 都计必须失败）、`moderations_zero_priced_still_creates_an_operation`、`ocr_pages_exact_when_given`、`ocr_url_document_goes_through_url_policy`。
- [x] **Step 2: CP 红灯。**
- [x] **Step 3: 实现。**
- [x] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite p5_services_text`，期望 PASS。
- [x] **Step 5: 提交** `feat(compat): add generic rerank, moderations and ocr services`。

### Task 9d: rerank 的切块上界与 `tokens` 计量的估算（9c 跟进，用户裁定 E-P5T9C-4）

**状态**：已实现（E-P5T9C-4、E-P5T9C-5，已回写设计 §7.4.2）。测试在 `p5_services_text.rs` 与 `p5_services.rs`。

**Files:**
- Modify: `crates/infra-providers-core/src/{spec.rs, validate.rs, bound.rs, services.rs}`
- Test: `tests/test_suite/suite/infra_providers/{p5_services_text.rs, p5_services.rs}`

**Interfaces:**
- Produces：`ServiceSpec.chunk_tokens: Option<u64>`（只有 `search_units` 计量的 rerank 可声明，0 与错放被拒绝，未声明时规范化 TOML 与哈希不变）；每文档块数上界 `max(1, ceil(json_bytes / (chunk_tokens - query_bytes)))`；`tokens` 计量的 rerank 缺 `billed_units.input_tokens` 时，`CallEndpoint::{settles_at_bound, at_bound}` 在 `completion_item` 以重算的准入上界输入 token 量结算并标 `Estimated`（用户裁定 2026-11-11，取代字节数估算）。

### Task 10: spec 引擎二：files 与 video 服务（§8.18.3 C、D 表，P4 Task 12、13、16、19）

**状态**：已实现（E-P5T10-1 至 E-P5T10-4，已回写设计 §7.4.2）。代码在 `infra-providers-core`（compat 仅再导出）。测试文件按计划 `p5_resource_services.rs`，spec 校验测试在 `p5_services.rs`。`status_map` 的目标是 `JobTerminal`，没有 `AsyncJobState`。OpenAI 原生适配器的 `file_fields` 与 `video_usage` 改为共用 core 的 `wire` 版本。

**Files:**
- Modify: `crates/infra-providers-compat/src/{spec.rs, validate.rs, services.rs}`
- Test: `tests/test_suite/suite/infra_providers/p5_resource_services.rs`

**Interfaces:**
- Consumes：Task 9 的 `SpecService`，P4 Task 4 的 `FilesProvider`（`create_on/get_on/update_on/delete_on`）与 `VideoProvider`（`submit/poll/cancel/finalize`），P4 Task 4b 的 `DeploymentParams.failed_job_billing`。
- Produces：`SpecService::{Files, VideoCreate}`，`ServiceSpec` 增 `status_map`（provider 状态字面量到 `AsyncJobState` 的映射，未知字面量按 provider 原样保留且视为未终态，不改写，对齐 §8.18.3 evals 行"网关不改写"）与 `content_path`（video 内容下载路径）。`CompatAdapter::ports()` 为声明 `files` 或 `video` 的 spec 填 `FilesProvider` 与 `VideoProvider`。`provider_resource_id` 与 `provider_job_ref` 沿用 P4 的 `SecretValue` 纪律。

- [x] **Step 1: 写失败测试**：`files_create_streams_multipart_with_boundary_and_purpose`（`FaultProxy` 捕获）、`files_content_download_streams_without_buffering`、`video_submit_poll_and_content_build_declared_requests`、`unknown_status_literal_is_kept_and_not_terminal`（改坏版本：未知字面量映射为失败必须失败）、`delete_404_is_reported_as_already_deleted`、`resource_ids_never_appear_in_debug_or_logs`、`files_and_video_ports_absent_unless_declared`。
- [x] **Step 2: CP 红灯。**
- [x] **Step 3: 实现。**
- [x] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite p5_resource_services`，期望 PASS。
- [x] **Step 5: 提交** `feat(compat): declare file and video services in provider specs`。

### Task 11: spec 引擎三：模型信息刷新、`extra_endpoints` 价格校验与 URL 安全（§7.3.3、§8.16 "上游模型信息刷新"，P3 D35）

**状态**：已实现（E-P5T11-1、E-P5T11-2，已回写设计 §7.3.3、§8.16）。`refresh_cache_is_never_written_to_the_database` 无独立用例：`ModelInfoRefresh` 不持有任何仓库，结构上无法写库（不测结构）。`ModelListingProvider::refreshes_model_info`（默认 false，compat 适配器取 spec 声明）为新增的 port 方法。

**Files:**
- Create: `crates/app/src/jobs/model_info_refresh.rs`
- Modify: `crates/infra-providers-compat/src/{spec.rs, validate.rs, adapter.rs}`、`crates/domain/src/router/policy.rs`、`crates/app/src/jobs/mod.rs`
- Test: `tests/test_suite/suite/infra_providers/p5_model_info.rs`、`tests/test_suite/suite/domain/router/p5_extra_endpoints.rs`、`tests/test_suite/suite/app/jobs/p5_model_info_refresh.rs`

**Interfaces:**
- Consumes：`ModelListingProvider::list_models`、`ModelListingKind::{OpenaiModels, None}`、`DeploymentParams.extra_endpoints`、`PriceLookup`、`UrlPolicy`、`Transport::new`、`app::jobs::{Job, Schedule::Every}`。
- Produces（**新增**）：spec `[model_listing] remote_model_info = true`（只声明该项的 compat deployment 参与刷新），`ModelListingSpec.remote_model_info: bool`；每实例本地循环（不选主，沿用 §8.16 "每实例"约定）每 300 秒刷新，结果进入实例内缓存，不写库，`disable_model_info_refresh` 对应引导配置键 `[providers] model_info_refresh = true|false`。`domain::router::policy::check_extra_endpoints(params: &DeploymentParams, priced: &dyn Fn(EndpointFamily) -> bool) -> Result<(), PolicyError>`：`extra_endpoints` 中每个端点必须有对应计费单元的价格（目录或覆盖价）才通过，否则 `PolicyError::ExtraEndpointUnpriced(EndpointFamily)`（设计 §7.3.3，写入 API 在 P10 调用该函数）。运行时的 deployment 路由对 `extra_endpoints` 按 `UrlPolicy` 与凭证 origin 绑定执行，不新增放行。

- [x] **Step 1: 写失败测试**：`only_deployments_declaring_remote_model_info_are_refreshed`（改坏版本：全部刷新必须失败）、`refresh_failure_keeps_the_previous_cache_and_logs`、`refresh_cache_is_never_written_to_the_database`、`refresh_request_goes_through_url_policy`（目标是内网地址时拒绝）、`extra_endpoint_without_price_is_rejected`、`extra_endpoint_requires_price_and_url_policy`（有价也不绕过 `UrlPolicy`）、`extra_endpoint_priced_by_override_is_accepted`、`refresh_job_is_per_instance_not_leader_only`。
- [x] **Step 2: CP 红灯。**
- [x] **Step 3: 实现，`xtask sqlx-prepare`（若有查询变更）。**
- [x] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite p5_model_info p5_extra_endpoints`，期望 PASS。
- [x] **Step 5: 提交** `feat(providers): refresh remote model info and price-check extra endpoints`。

### Task 12: 运行时追加 spec 与 `unverified`/`attested` 信任（§7.4.6，ADR-032，OD-8，两个提交 a、b，各自评审）

**状态**：已实现（E-P5T12-1 至 E-P5T12-4，已回写设计 §7.4.6）。加载器落在 `infra-providers-compat/src/spec_loader.rs` 而不是 `app`（`app` 不依赖适配器 crate），`app` 只放 `providers/attestation.rs`。`attest`、`is_attested`、`flag_breach` 之外端口增加 `attested_hashes`（加载器的校验回调是同步的）。违约暂停复用 R8 的 `deployment_contract_pauses`，不另建机制。`providers.spec_dirs` 的 `server` 接线不在本任务：见 progress 台账。

**Files:**
- Create: `crates/app/src/providers/{spec_loader.rs, attestation.rs}`、`crates/ports/src/spec_attestation.rs`、`crates/infra-postgres/src/spec_attestations.rs`
- Modify: `crates/infra-providers-compat/src/{spec.rs, validate.rs}`（追加模式的限制）、`crates/server/src/{config.rs, startup.rs}`（`providers.spec_dirs`，在 P4 Task 27 之后串行）
- Test: `tests/test_suite/suite/app/providers/p5_spec_loader.rs`、`tests/test_suite/suite/infra_postgres/p5_spec_attestations.rs`

**Interfaces:**
- Consumes：`validate`、`KnownIds`、`Trust::{Builtin, Unverified, Attested}`、`SpecSet`、`provider_spec_attestations`（Task 1）、`audit_log` 表（P4 新增的 `AuditSink` 已合入时经它写入，否则由 `SpecAttestationRepo::attest` 在同事务写一行审计）。
- Produces（**新增**）：提交 a 是加载器：`app::providers::spec_loader::{SpecDirs, LoadedSpecs, load(dirs: &[PathBuf], known: &KnownIds, tokenizers: &[&'static str], quirks: &QuirkRegistry, attested: &dyn Fn(&str, &[u8; 32]) -> bool) -> LoadReport}`，启动与文件变更时加载，单文件校验失败只拒绝该文件并告警，保留该 id 的 last-good。追加限制由 `validate` 的追加模式强制：`trust` 只能是 `unverified` 或 `attested`，不得声明 `allow_private_network`，不得引用钩子（`family = compat_config`），不得遮蔽内置 id 或别名，`unverified` 的 `output_cap_enforced` 一律按 `false` 且 `proven_zero_5xx` 必须为空。提交 b 是证明：`ports::spec_attestation::SpecAttestationRepo`（`attest`、`is_attested`、`flag_breach`，**新增**），`attested` 仅当 `is_attested(spec_id, spec_hash)` 为真，内容变化即 hash 变化证明自动失效，违约（实际输出大于下发上限）按 §8.2 如实记账、告警、暂停该 deployment 的硬预算准入并标记"违约待复核"，引用失效且无 last-good 时 deployment 置 disabled。**管理 API 归 P10**（OD-8）。

- [x] **Step 1: 写失败测试**（a）：`appended_spec_cannot_shadow_a_builtin_id_or_alias`、`appended_spec_cannot_reference_a_quirk_hook`、`appended_spec_cannot_allow_private_network`、`unverified_spec_is_unboundable_under_hard_budget`（改坏版本：信任声明里的 `output_cap_enforced` 必须失败）、`unverified_spec_cannot_declare_proven_zero_5xx`、`one_invalid_file_does_not_affect_others_and_keeps_last_good`、`removed_spec_disables_deployments_that_reference_it`、`spec_dirs_load_failure_never_logs_file_contents`；（b）：`attestation_binds_to_the_exact_spec_hash`、`editing_an_attested_spec_drops_the_attestation`、`contract_overage_pauses_hard_budget_admission_and_flags_the_attestation`。
- [x] **Step 2: CP 红灯。**
- [x] **Step 3: 实现，`xtask sqlx-prepare`。**
- [x] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite p5_spec_loader p5_spec_attestations`，期望 PASS。
- [x] **Step 5: 提交** a `feat(providers): load runtime appended specs`，b `feat(providers): attest appended specs by hash`。

### Task 13: provider 别名表与变体选择（§7.3.4）

**状态**：已实现（E-P5T13-1，已回写设计 §7.3.4）。别名声明由 `Declared` 注入而不是读 spec 的 `aliases`，因为 ports 与 app 不依赖具体适配器 crate，原生适配器的别名同样走 `Declared`。台账测试 `alias_rows_resolve_through_the_alias_table` 未加入：内置 spec 没有别名行，加入即为空转。

**Files:**
- Create: `crates/app/src/providers/aliases.rs`
- Modify: `crates/ports/src/provider.rs`（`ProviderRegistry::resolve`）、`tests/test_suite/suite/app/providers/p5_ledger.rs`（启用 `alias_rows_resolve_through_the_alias_table`）
- Test: `tests/test_suite/suite/app/providers/p5_aliases.rs`

**Interfaces:**
- Consumes：`ProviderSpec.aliases`、`KnownIds`、`ProviderRegistry::get`、`DeploymentRow.protocol`（变体表达为 deployment 的 `protocol` 字段）。
- Produces（**新增**）：`ProviderRegistry::resolve(&self, name: &str) -> Option<&ProviderPorts>`（先按 id，再按别名表），`app::providers::aliases::{AliasTable, AliasTable::from_adapters(..)}`，别名只存在于该表（管理 API 输入与 `/v1/models` 展示使用，P10 调用），不产生第二个适配器。附录 B 的别名与变体行（ai21_chat、nano-gpt、veniceai、custom_openai、aiohttp_openai 等）的验收内容是"该变体路由在父适配器中可用"。别名与内置 id、别名之间的冲突在加载时拒绝（沿用 `KnownIds`）。

- [x] **Step 1: 写失败测试**：`alias_resolves_to_the_parent_adapter`、`alias_never_creates_a_second_registry_entry`（改坏版本：为别名再注册一个适配器必须失败）、`alias_colliding_with_an_id_is_rejected`、`variant_protocol_selects_the_parent_native_protocol`（例如 cohere_chat 选 cohere 适配器的 chat 协议）、`unknown_name_resolves_to_none`。
- [x] **Step 2: CP 红灯。**
- [x] **Step 3: 实现。**
- [x] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite p5_aliases p5_ledger`，期望 PASS。
- [x] **Step 5: 提交** `feat(providers): add the provider alias table and variant resolution`。

### Task 14: 凭证提供者一：`oauth_client_credentials`、`databricks_oauth`、`ibm_iam`、`gdch_service_account`、`workload_identity`（§7.3.5）

**状态**：已实现（E-P5T14-1 至 E-P5T14-4、E-P5T14-6，已回写设计 §7.3.5，live 登记 §51）。`workload_identity` 经用户裁定（UD-18，方案 A）实现为 `workload_identity::WorkloadIdentityAuth`，接线（把令牌交给 anthropic 与 openai 适配器）随各族适配器任务做。各族 `TokenSources` 的注册随各族适配器任务（18 起）做，因为现在没有消费这些令牌的适配器。 **收尾（final lanes 2026-12-05，审计 P5 14）**：`WorkloadIdentitySource` 已注册在 `server::providers` 的 `TokenSources`，见设计 §7.3.5 同日回写与对照表对应行。

**Files:**
- Create: `crates/infra-cloud-auth/src/{client_credentials.rs, ibm_iam.rs, gdch.rs, workload_identity.rs}`
- Modify: `crates/infra-cloud-auth/src/lib.rs`、各族 crate 的 `TokenSources` 注册（经 Task 8 的入口）
- Test: `tests/test_suite/suite/infra_cloud_auth/p5_token_providers.rs`

**Interfaces:**
- Consumes：`TokenCache<T, E>`、`Fetched<T>`、`needs_refresh`、`CloudAuthError`、Task 8 的 `TokenSource`、`CredentialPayload::{OauthClientCredentials, DatabricksOauth, IbmIam, GdchServiceAccount, WorkloadIdentity}`（P1 已有，`DatabricksOauth` 是独立 kind，字段含 `host`、`client_secret`），`WorkloadIdentityPayload { provider, audience, token_file }`，`litellm-infra-http` 的出站客户端与 `UrlPolicy`。
- Produces（**新增**）：`ClientCredentialsAuth`（sap、gigachat、microsoft_365_copilot 用），`DatabricksM2mAuth`（databricks 与 databricks_agent 用 `databricks_oauth` kind，不走 `oauth_client_credentials`），`IbmIamAuth`（端点固定为 IBM IAM 的 token 端点，不接受租户指定主机），`GdchAuth`，`WorkloadIdentityAuth`：**JWT 输入源是 `token_file` 指向的文件**（例如 K8s 投射的服务账号令牌，每次交换前读取，`token_file` 为空则失败关闭，不回退到环境变量），只允许 platform_admin 的全局凭证（`credentials` 表已有 CHECK）。access token 只放进程内 `TokenCache`（单飞、提前刷新），这类 client credentials 没有 refresh token 轮换问题，各实例各自换取互不影响。token 端点 URL 来自凭证，经 `UrlPolicy`（组织凭证只允许公网地址，`Egress::Direct`）。

- [ ] **Step 1: 写失败测试**：`client_credentials_request_is_built_with_declared_fields`（回环端口捕获，只验证请求）、`token_endpoint_goes_through_url_policy_and_refuses_private_targets`、`token_providers_debug_and_errors_carry_no_secret`（改坏版本：错误含 URL query 或 body 必须失败）、`concurrent_refresh_is_single_flight`、`token_is_refreshed_inside_the_window_and_not_before`、`expired_token_is_never_served`、`ibm_iam_endpoint_is_fixed_not_tenant_controlled`、`workload_identity_refuses_org_scoped_credentials`、`workload_identity_reads_the_token_file_each_exchange_and_fails_closed_without_one`、`databricks_uses_the_databricks_oauth_kind_not_client_credentials`、`failed_refresh_with_a_still_valid_cached_token_serves_the_cache`。live：`e2e::p5_token_live::{sap, gigachat, databricks_m2m, ibm_iam}`（skip）。
- [ ] **Step 2: CP 红灯。**
- [ ] **Step 3: 实现。**
- [ ] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite infra_cloud_auth::p5_token_providers`，期望 PASS。
- [ ] **Step 5: 提交** `feat(cloud-auth): add client credentials, databricks, ibm iam, gdch and workload identity token providers`。

### Task 15: 凭证提供者二：`oci_api_key` 请求签名（§7.3.5，oci 适配器的前置）

**状态**：已实现（回写设计 §7.3.5）。

**Files:**
- Create: `crates/infra-cloud-auth/src/oci.rs`
- Modify: `crates/ports/src/provider.rs`（`ResolvedCredentials` 新增变体）、根 `Cargo.toml`（RSA 依赖）
- Test: `tests/test_suite/suite/infra_cloud_auth/p5_oci.rs`

**Interfaces:**
- Consumes：`CredentialPayload` 的 `oci_api_key` 变体（tenancy、user、fingerprint、私钥），`ResolvedCredentials`、`AwsCredentials` 的 trait 对象先例（`AwsSigV4(Arc<dyn AwsCredentials>)`）。
- Produces（**新增**）：`ports::provider::OciSigner`（trait：`fn sign(&self, request: &mut http::Request<Bytes>) -> Result<(), SigningError>`）与 `ResolvedCredentials::OciSignature(Arc<dyn OciSigner>)`，`Debug` 手写不含密钥；`infra_cloud_auth::oci::OciAuth::new(tenancy, user, fingerprint, private_key: SecretValue) -> Result<OciAuth, CloudAuthError>`，按 OCI 签名规范对 `(request-target)`、`date`、`host`，POST 与 PUT 另含 `x-content-sha256`、`content-length`、`content-type` 签名并写 `Authorization: Signature …`。私钥解析失败不回显内容。

- [x] **Step 1: 写失败测试**：`oci_signature_headers_cover_the_documented_set_for_get_and_post`、`oci_signature_is_deterministic_for_a_fixed_date_and_key`、`oci_signature_verifies_with_the_matching_public_key`（测试内生成的一次性密钥对，只证明签名与公钥一致，不声称 OCI 接受）、`oci_signature_changes_when_any_signed_header_changes`（改坏版本：不签 body 摘要必须失败）、`oci_private_key_never_appears_in_debug_errors_or_logs`、`oci_invalid_key_error_carries_no_key_material`。live：`e2e::p5_oci_live::chat_roundtrip`（skip）。
- [x] **Step 2: CP 红灯。**
- [x] **Step 3: 实现。**
- [x] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite infra_cloud_auth::p5_oci`，期望 PASS。
- [x] **Step 5: 提交** `feat(cloud-auth): sign oci requests with api key credentials`。

### Task 16: 凭证提供者三：`oauth_device`、令牌存放与"provider OAuth 令牌刷新"任务（§7.3.5，§8.16，两个提交 a、b，各自评审）

**状态补记 [用户裁定 2026-12-05：ruling 47]**：部署级 `oauth_device` 路径（提交 b 的令牌存放与 `oauth_refresh` 作业）已移除，见设计 §7.3.5 同日回写与对照表对应行；device flow 只服务 ruling 28 的个人连接。

**Files:**
- Create: `crates/infra-cloud-auth/src/device_flow.rs`、`crates/app/src/jobs/oauth_refresh.rs`
- Modify: `crates/app/src/jobs/mod.rs`（注册）、`crates/app/src/router/candidates.rs`（`owner_user_id` 候选过滤，代码核对：现无该过滤）、`config/litellm.example.toml`（`[oauth]`）、`crates/server/src/{config.rs, startup.rs}`（在 P4 Task 27 之后、Task 6 之后串行）
- Test: `tests/test_suite/suite/infra_cloud_auth/p5_device_flow.rs`、`tests/test_suite/suite/app/jobs/p5_oauth_refresh.rs`、`tests/test_suite/suite/app/router/p5_owner_filter.rs`

**Interfaces:**
- Consumes：`CredentialPayload::OauthDevice`（refresh token 信封加密存于 `credentials`，`version` 递增）、`CredentialService`、`app::jobs::{Job, Schedule}`、`TokenCache`、`credentials.owner_user_id`、Task 1 的 `credentials.reauth_required`。
- Produces（**新增**）：提交 a：`DeviceFlow::{start, poll}`（`DeviceChallenge`、`PollOutcome::{Pending, SlowDown, Granted(RefreshToken), Denied, Expired}`，`user_code` 与 `device_code` 的 `Debug` 手写遮蔽，`verification_uri` 经 `UrlPolicy`），`CopilotTokenExchange`（github_copilot 的二级交换：GitHub 令牌换 Copilot 令牌，归本任务，Copilot 令牌按其过期时间缓存并由刷新任务续期）。**令牌存放**：refresh token 只在 `credentials` 密文里，access token（含 Copilot 令牌）存 Redis `lgw:oauth:{credential_id}:{version}`，值用该凭证的 DEK 加密，TTL 为过期时间减刷新窗口，调用路径只读 Redis，读不到时返回可重试的 503（`credential_unavailable`）并等待刷新任务，不在请求线程内刷新。提交 b：`OauthRefreshJob`（实现 `Job`，`Schedule::Every`，选主，**唯一的刷新者**）。**refresh token 单次轮换的多实例风险**：多个实例各自刷新会互相作废旧 token（假吊销），因此只由 leader 刷新并用 `leader_epoch` 围栏；交换得到新 refresh token 后先在同一次作业里把新密文写入 `credentials`（`version` 加一）再释放，写失败则保留内存中的新 token 重试到成功，leader 在交换与写入之间崩溃导致旧 token 已失效而新 token 丢失时，凭证置 `reauth_required = true`，调用失败关闭并告警，等待管理员重新授权，不回退到其他凭证。`invalid_grant` 同样置 `reauth_required`。`owner_user_id` 非空的凭证，只有该用户的 key 能路由到引用它的 deployment：`router/candidates.rs` 增加过滤。管理 API 发起 device flow 归 P10。

- [ ] **Step 1: 写失败测试**：`device_flow_polling_honours_interval_and_slow_down`、`device_flow_stops_at_expiry`、`user_code_and_device_code_never_reach_logs_or_debug`（改坏版本：`Debug` 派生必须失败）、`verification_uri_goes_through_url_policy`、`copilot_token_exchange_caches_by_expiry_and_never_logs_either_token`、`access_token_is_read_from_redis_and_never_refreshed_on_the_request_path`、`refresh_token_rotation_failure_keeps_old_value`、`two_instances_never_refresh_the_same_credential_concurrently`（改坏版本：非 leader 也刷新必须失败）、`crash_between_exchange_and_persist_marks_reauth_required_and_fails_closed`、`revoked_refresh_token_fails_closed`、`refresh_job_is_fenced_by_leader_epoch`、`credential_version_increments_on_rotation`、`user_owned_credential_routes_only_for_its_owner`（改坏版本：不过滤必须失败）。live：`e2e::p5_device_live::{chatgpt, github_copilot, xai_oauth}`（skip，需要人工在浏览器确认，T3）。
- [ ] **Step 2: CP 红灯。**
- [ ] **Step 3: 实现。**
- [ ] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite p5_device_flow p5_oauth_refresh p5_owner_filter`，另 `cargo build --profile release-fast -p litellm-server` 一次，期望 PASS。
- [ ] **Step 5: 提交** a `feat(cloud-auth): add the oauth device flow and token storage`，b `feat(providers): refresh provider oauth tokens on the leader`。

### Task 17: `SearchProvider` 端口与 `protocol::search`（§7.2，§8.18.3 A 表 search 行，OD-2）

**Files:**
- Create: `crates/ports/src/search.rs`、`crates/protocol/src/search.rs`
- Modify: `crates/ports/src/{lib.rs, provider.rs}`（`ProviderPorts` 增 `search` 字段）、`crates/protocol/src/lib.rs`
- Test: `tests/test_suite/suite/protocol/p5_search.rs`、`tests/test_suite/suite/app/providers/p5_search_port.rs`

**Interfaces:**
- Consumes：`EndpointFamily::Search`、`ServiceUnit::SearchQueries { tier }`、`Call<'a, Req>`、`CallResult`、P4 Task 4 的端口风格（返回 `BoxFuture`，P3 D42）。
- Produces（**新增**）：`protocol::search::{Request { query, max_results, filters, .. }, Response { results, .. }}`（未知字段进 `extra`，大字段 `Box<RawValue>`，线格式取 Perplexity 形态，设计 §8.23.9）、`ports::search::SearchProvider::search(&self, call: Call<'a, search::Request>) -> BoxFuture<'a, Result<(search::Response, Usage), UpstreamError>>`、`ProviderPorts.search: Option<Arc<dyn SearchProvider>>`（并入 `port_ids`，`RegistryError::MixedPorts` 同样检查）。`Usage` 由适配器填 `service[SearchQueries { tier }]`（provider 报告查询数时 A，否则按请求声明 E，§8.18.3）。**路由 `/v1/search`、`search_tools` 资源、grants 归 P9（§8.23.9）**，本任务只交付端口与类型，用类型化桩验证。

- [x] **Step 1: 写失败测试**：`search_request_keeps_unknown_fields_in_extra`、`search_response_round_trips_results`、`registry_rejects_mixed_ports_including_search`（改坏版本：`search` 不进 `port_ids` 必须失败）、`search_usage_counts_queries_not_results`、`stub_search_provider_implements_the_port`。D 类输入取官方 API 参考示例。
- [x] **Step 2: CP 红灯。**
- [x] **Step 3: 实现。**
- [x] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite p5_search`，期望 PASS。
- [x] **Step 5: 提交** `feat(ports): add the search provider port and protocol types`。

---

## 批次任务通用约定

批次任务（18 至 43）共用下列骨架与通用用例，各任务只写差异。`<b>` 是批次的小写 id（`s1`、`c1`、`d2` 等），`<p>` 是批内 provider id。附录 B 的行是批内 provider 的唯一权威清单，批次任务不得增删。

**骨架（每批同形）**：Step 1 核对与写失败测试，Step 2 CP 红灯（纯 spec 批的测试能编译，允许与 Step 4 合并为一次运行取红灯），Step 3 实现并把本批台账行改为 `implemented`，Step 4 过滤测试并跑 `infra_postgres::catalog`（spec 批，内置 spec 集合变化会改变目录固定的 spec 行），Step 5 提交。Step 1 的核对部分是每批的第一个动作：对批内每个 provider 读参考实现（`litellm/llms/<p>/` 与 `litellm/llms/openai_like/providers.json` 条目，另可读 `litellm-rust/crates/llms/src/<p>/` 中已有的官方 Rust 实现，不读 `enterprise/`），取得官方文档证据，把差异与证据（URL、核对日期、原文摘录）写入 spec 或适配器的头部注释，按 `groq.toml` 的头部注释格式。证据缺失的格取保守值（`output_cap_enforced = false`、`input = "context_window"`、`stream_usage = "none"`、`proven_zero` 只含有文档依据的 4xx），台账 `note` 标"矩阵未核实"，不得借用同类 provider 的值。

**BT-S 通用用例（spec 批，写在 `tests/test_suite/suite/infra_providers/p5_<b>.rs`）：**
- `<b>_specs_validate`：本批全部 spec 通过 `validate`，`spec_hash` 两次加载一致，id 与 aliases 与内置集合无冲突（改坏版本：两份 spec 同 id 必须失败）。
- `<b>_request_matches_declared_params`：每个 `<p>` 以本仓库编写的请求经 `CompatAdapter` 发往 `FaultProxy` 的 `CaptureThenReset`，断言捕获的 URL、鉴权头、静态头、体等于 spec 参数矩阵的结果（renames、clamps、fixed、content 规则），输出上限参数名等于 `ValidatedSpec::output_cap_param` 且值等于收紧后的上界（改坏版本：改名丢掉上限必须失败，E-T11-1）。
- `<b>_auth_is_injected_only_as_declared`：凭证只出现在声明的头或 query，`static_headers` 不含认证类头名，`Debug` 与 tracing 输出不含密钥。
- `<b>_base_url_override_goes_through_url_policy`：`base_url_override = "deployment"` 的 spec 指向回环、内网、元数据地址与重定向到内网时失败关闭，组织 deployment 只能连公网地址（E-T5-2）。
- `<b>_error_status_map_covers_declared_rules`：`errors.rules` 与 `settlement.proven_zero` 的每个状态码得到声明的 `UpstreamErrorClass` 与结算依据，5xx 不出现在 `proven_zero` 除非 spec 带 `contract_evidence`（规则 7）。
- `<b>_upstream_error_never_reaches_client`：上游错误体含一个金丝雀字符串，客户端错误体、日志与 span 都不含它，`provider_code` 限长。
- `<b>_stream_usage_modes`：`stream_usage` 为 `always`、`stream_options`、`none` 各一例，期望 `Authoritative`、`Authoritative`、`ContractEstimated`；重复的末块 usage 不重复计费；usage 帧先于内容帧时仍只计一次；缺失末块 usage 时按估算结算（改坏版本：把重复帧相加必须失败）。
- `<b>_hard_budget_without_evidence_is_unboundable`：无证据的 spec 在硬预算作用域下 402 `cost_unbounded`，有证据的 spec 可界定，预算不足时仍是 `budget_exceeded`，两个 code 不混用。
- `<b>_response_size_is_capped`：超过 `MAX_RESPONSE_BYTES` 的成功体与超过 `MAX_ERROR_BYTES` 的错误体不被整体缓冲，按 malformed 失败。
- D 类：`<b>_doc_example_parses`，夹具 `tests/test_suite/fixtures/doc_examples/<p>/{chat_response.json, chat_chunks.sse, error.json}` 逐字取自官方 API 参考页，头部注来源 URL 与核对日期，断言只写 usage 归一化与错误分类这类本仓库不变量。
- R 类：`e2e::p5_<b>_live::{<p>_chat_roundtrip, <p>_chat_stream_usage, <p>_unauthorized}`，缺凭证按 E-LIVE-1 skip 并写 `skipped.tsv`，行保持"实现中"。

**BT-D（有差异批）在 BT-S 之上增加**：每个钩子的 `<p>_quirk_<point>`（每个请求与响应改写点一个，`<point>` 取自 A.1 的差异摘要，例如 `message_conversion`），`<b>_quirk_never_writes_auth_or_forwarding_headers`（钩子产出的头不含 authorization、api-key、x-api-key、cookie、`x-forwarded-*`、`x-litellm-*`），`<b>_hook_never_raises_the_output_cap`（钩子执行前后各判一次上界，由可界定变为不可界定一律拒绝，E-T11b-1 ②），`<b>_hook_adds_no_param_outside_the_support_table`。钩子是每个 provider 一个 `crates/infra-providers-compat/src/quirks/<p>.rs`，变体共享父 provider 的模块，在 `quirks/mod.rs` 的 `BUILTIN_QUIRKS` 与 `mod` 行注册。

**BT-N（原生适配器批）**：每个适配器是 `crates/infra-providers-native/src/<p>.rs`（或其家族 crate），导出 `PROVIDER_ID`、`<Name>Deps`、`<Name>Adapter::{new, ports}`，实现 `Provider`（`capabilities`、`proven_zero_statuses`、`credentials_for`）、本适配器的端口与 `CostBoundProvider`，沿用 `ollama.rs` 的形态、`MAX_RESPONSE_BYTES`、`MAX_ERROR_BYTES` 与 `infra-providers-core` 的传输、帧、错误分类。通用用例 `<b>_request_construction`（L 类，捕获式）、`<b>_doc_example_parses`（D 类）、`<b>_error_status_map`、`<b>_upstream_error_never_reaches_client`、`<b>_stream_usage_modes`、`<b>_hard_budget_without_evidence_is_unboundable`、`<b>_bound_covers_every_sent_limit`（下发的 `max_tokens`、`num_ctx` 等上限不得超过 bound 所用的值，P3 E-T32-1 M1）、`<b>_embedding_bound_scales_with_input_count`（嵌入上界不低于条数乘窗口，M2）、`<b>_response_size_and_line_caps`（`MAX_NDJSON_LINE_BYTES`、SSE 事件上限）、`<b>_base_url_goes_through_url_policy`，live 同 BT-S 的命名。

**BT-M（媒体、搜索、向量、agent 批）**：BT-N 的用例，加上按端点形态的计量用例（沿用 Task 9、10 的服务用例命名，计量单位取 Task 2 的 `ServiceUnit`），搜索批另有 `<b>_search_usage_counts_queries_not_results`，向量批另有 `<b>_collection_names_are_validated_before_use`。

**台账动作**：每批 Step 3 在 `tests/test_suite/fixtures/provider_ledger.toml` 把本批行的 `status` 改为 `implemented`，该文件由 Task 7 的门禁测试检查，漏改或多改都失败。

---

## Part B：样板 provider 的剩余端点

P3 把 15 个样板 provider 验收范围限定为"原生端点 与 Call 端点 {chat、msg、tc、emb、ct}（加 resp）的交集"，其余端点随 P4。P4 OD-1 只让 `infra-providers-openai` 实现 OpenAI 线格式的全部端口，google 只做 generateContent、interactions 与 Live，anthropic 只做 skills。因此样板 provider 在其他厂商线格式上的剩余端点没有承接者，本计划把它们划入 P5 的 S 批（OD-11）。每批依赖对应 P3 Part B 适配器代码已合入。**S3 至 S6（Task 20 至 23）不计入核心退出，单列"待依赖合入"**，S1、S2 只依赖已合入的 compat 引擎，计入核心退出。行状态在全部原生端点验收前保持"实现中"，状态格列出已验收端点。

### Task 18: S1 compat 样板的 spec 可表达余项（mistral、xai、groq、fireworks_ai、together_ai）

**Files:**
- Modify: `crates/infra-providers-compat/specs/{mistral,xai,groq,fireworks_ai,together_ai}.toml`、`crates/infra-providers-compat/src/quirks/{mistral,xai,groq,fireworks_ai,together_ai}.rs`（仅在核对确认需要时）
- Test: `tests/test_suite/suite/infra_providers/p5_s1.rs`

**Interfaces:**
- Consumes：Task 9 的 `[services.*]`、Task 10 的 files 与 video、Task 7 台账、P3 的六份 spec 与钩子。
- Produces：端点分配（Step 1 逐项核对线格式是否为 OpenAI 形，是则走 spec，否则转 S2 并改台账批次）：groq 的 `stt`、`tts`，together_ai 与 fireworks_ai 的 `rerank`，fireworks_ai 的 `resp`，mistral 的 `stt`、`tts`、`mod`，xai 的 `stt`、`img`。spec 内容变化使 `spec_hash` 变化，下一次目录激活产生新版本（D28），旧 operation 固定旧 hash 不受影响。

- [x] **Step 1: 核对并写失败测试**：BT-S 通用用例按本批 5 个 provider 参数化，另加 `groq_transcription_request_matches_declared_service`、`groq_speech_bound_uses_character_count`、`together_ai_and_fireworks_ai_rerank_bill_the_declared_unit`、`fireworks_ai_responses_forces_store_false`、`mistral_moderations_zero_priced_still_creates_an_operation`、`xai_image_bound_uses_declared_units`、`existing_spec_hashes_change_only_where_a_service_was_added`、`catalog_activation_pins_the_new_spec_hashes`（真实 PG，激活后 `catalog_provider_specs` 的 hash 等于 `spec_hash`，旧版本行不变）。
- [x] **Step 2: CP 红灯。**
- [x] **Step 3: 改 spec 与必要的钩子，台账更新。**
- [x] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite p5_s1 infra_postgres::catalog`，期望 PASS。
- [x] **Step 5: 提交** `feat(compat): add services to the compat sample specs`。

**状态**：已实现（E-P5T18-1 至 E-P5T18-4，已回写设计 §7.4.2）。UD-21（用户授权 2026-11-14，E-P5E-3）：`usage.unreadable = "estimated"` 引擎增量已实现，fireworks_ai 已声明，见设计 §7.4.2。核对后 fireworks_ai 的 `rerank`、mistral 的 `tts` 与 `mod` 线格式不是引擎的 OpenAI 或 Cohere 形，转 S2（Task 19 承接，台账状态不变）。xai 图片的 `xai_image_bound_uses_declared_units` 无法成立：随仓库价格目录里 xai 图片行只有 `input_cost_per_image`，硬预算下 `no_image_tier` 失败关闭，已改为 `xai_image_generation_counts_the_images_it_returns`，缺口待裁定。`mistral_moderations_zero_priced_still_creates_an_operation` 随 `mod` 转 S2 一并移走。`catalog_activation_pins_the_new_spec_hashes` 由已有的 `infra_postgres::catalog` 激活用例覆盖（对全部内置 spec 断言 `catalog_provider_specs.spec_hash` 等于 `spec_hash`）。`existing_builtin_spec_hashes_are_unchanged` 被 `existing_spec_hashes_change_only_where_a_service_was_added` 取代。 xai 图片价格缺口已按用户裁定关闭（E-P5T18-5）：覆盖价表修订 0 种子带 `output_cost_per_image`，测试 `xai_image_generation_is_bounded_by_the_seeded_output_rate_and_other_models_fail_closed`，待 live 核对（live 登记 §32）。


### Task 19: S2 线格式特殊余项（拆为 19a mistral、19b xai、19c deepseek，各自独立评审）

**状态（首批已实现，E-P5T19-1 至 E-P5T19-4，已回写设计 §7.4.2）**：`ServiceImpl` 成为线格式翻译器，`native_services` 落在 `infra-providers-core`，并落地 Task 18 转来的三个端点 `fireworks_ai_rerank`、`mistral_tts`、`mistral_moderations`。19a 已实现（E-P5T19-5 至 E-P5T19-7）：mistral OCR 与 files 只需 spec 声明，batches 新增 `SpecService::Batches` 与 `BatchesProvider for CompatAdapter` 加原生翻译器 `mistral_batches`，live 登记 §34；与计划偏差：翻译器与注册表仍在 core，OCR 与 files 无独立 `ServiceImpl`（通用实现已覆盖），测试在 `p5_s2a.rs`。19c 已实现：`SpecService::Search` 与 `SearchProvider for CompatAdapter`，原生翻译器 `deepseek_search`（每次一条 query，空结果不计费）；`deepseek_search_without_evidence_is_unboundable_under_hard_budget` 无法成立，`FrozenBody` 没有搜索请求体，搜索路由与上界归 P9，已改为 `deepseek_search_without_results_is_not_billed` 与未知结果形状按请求 query 数结算两例。19b 未开始，文档证据不足，见交接报告。

共同前置：Task 9 的 `ServiceImpl` 与 `SERVICE_IMPLS`，P4 Task 4 的端口，参考实现 `litellm-rust/crates/llms/src/{mistral,deepseek}`。`native_services/mod.rs` 由 19a 创建，19b、19c 只加注册行。

#### Task 19a: mistral 的 OCR、batch 与 files

**Files:** Create `crates/infra-providers-compat/src/native_services/{mod.rs, mistral_ocr.rs, mistral_batches.rs, mistral_files.rs}`；Modify `specs/mistral.toml`；Test `tests/test_suite/suite/infra_providers/p5_s2a.rs`。
**Interfaces:** Produces mistral 的 `OcrProvider`（`pages_processed` 为权威计量）、`BatchesProvider`、`FilesProvider` 三个 `ServiceImpl`。

- [x] **Step 1: 核对并写失败测试**：`mistral_ocr_pages_processed_is_the_authoritative_unit`、`mistral_ocr_url_document_goes_through_url_policy`、`mistral_batch_poll_maps_status_literals_without_rewriting_them`、`mistral_files_upload_streams_without_buffering`、`native_service_impl_id_must_be_registered`，其余按 BT-S 的 D、R 类，live 为 `e2e::p5_s2a_live::*`。
- [x] **Step 2: CP 红灯。**
- [x] **Step 3: 实现并注册，改 spec。**
- [x] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite p5_s2a infra_postgres::catalog`，期望 PASS。
- [x] **Step 5: 提交** `feat(compat): add mistral ocr, batches and files services`。

#### Task 19b: xai 的 realtime、video、batch、files 与 search

**状态**：batch、video、files 已实现（E-P5T19-10，已回写设计 §7.4.2，live 登记 §36 待验），realtime 与 search 按用户裁定不实现，两行保持待验。与计划偏差：测试在 `p5_s2b.rs`，原生翻译器是 `xai_batches` 与 `xai_video`（files 只靠 spec 声明），batch 追加请求（`/batches/{id}/requests`）没有对应的规范客户端操作，未实现；files 的 retrieve 与 content 在 2026-11-12 的文档存在，故保留，与用户裁定的"只承接上传与删除"有出入，待用户确认。计划里 `xai_realtime_turn_usage_is_read_from_the_response_done`、`xai_server_side_tools_are_unboundable_under_hard_budget`、`xai_search_counts_queries_not_results` 随 realtime 与 search 不实现而无法写，`xai_upstream_quoted_cost_never_changes_the_settled_amount` 改为 `xai_batch_finalize_reads_every_result_page_and_bills_only_tokens`（结果行带 `cost_in_usd_ticks`，断言只按 token 结算），`xai_video_failed_billing_follows_the_deployment_declaration` 改为 `xai_video_bills_only_a_finished_clip_and_never_fetches_content`（失败与过期不计秒数，文档未写其计费）。

**Files:** Create `native_services/{xai_realtime.rs, xai_video.rs, xai_batches.rs, xai_files.rs, xai_search.rs}`；Modify `specs/xai.toml`、`native_services/mod.rs`；Test `p5_s2b.rs`。
**Interfaces:** Produces xai 的 `RealtimeProvider`、`VideoProvider`、`BatchesProvider`、`FilesProvider`、`SearchProvider`（Task 17）。xAI Live Search 与 server-side tools 的次数不可界定，沿用矩阵 `Unboundable`。响应 usage 中的 `cost_in_usd_ticks` 不参与结算（OD-15）。xAI 的 OAuth 模式凭证走 Task 16。

- [ ] **Step 1: 核对并写失败测试**：`xai_realtime_turn_usage_is_read_from_response_done`、`xai_upstream_quoted_cost_never_changes_the_settled_amount`（改坏版本：用 `cost_in_usd_ticks` 结算必须失败）、`xai_server_side_tools_are_unboundable_under_hard_budget`、`xai_video_failed_billing_follows_the_deployment_declaration`、`xai_search_counts_queries_not_results`。live：`e2e::p5_s2b_live::*`。
- [ ] **Step 2: CP 红灯。** - [ ] **Step 3: 实现并注册。** - [ ] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite p5_s2b infra_postgres::catalog`，期望 PASS。
- [ ] **Step 5: 提交** `feat(compat): add xai realtime, video, batch, files and search services`。

#### Task 19c: deepseek 的 search

**Files:** Create `native_services/deepseek_search.rs`；Modify `specs/deepseek.toml`、`native_services/mod.rs`；Test `p5_s2c.rs`。
**Interfaces:** Produces deepseek 的 `SearchProvider` 实现。

- [x] **Step 1: 写失败测试**：`deepseek_search_counts_queries_not_results`、`deepseek_search_request_matches_declared_service`、`deepseek_search_without_evidence_is_unboundable_under_hard_budget`。live：`e2e::p5_s2c_live::*`。
- [x] **Step 2: CP 红灯。** - [ ] **Step 3: 实现并注册。** - [ ] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite p5_s2c infra_postgres::catalog`，期望 PASS。
- [x] **Step 5: 提交** `feat(compat): add the deepseek search service`。

### Task 20: S3 azure 与 azure_ai 的剩余端点（拆为 20a、20b）

#### Task 20a: azure 的 Azure OpenAI 线格式变体（复用 openai 适配器，不新建 9 个 azure 适配器）

**状态**：已实现（E-P5T20-1，E-P5T20-2）。UD-46（用户裁定 2026-11-16，取代 2026-11-14 的 E-P5T20-6）：客户端 `api-version` 不在白名单时返回 400，保留 Task 20a 的原行为，提交 e3c1ab5774 的回退加 trace 需要回退（代码已回退，测试 `a_client_api_version_is_used_only_when_the_deployment_lists_it` 回到 400 断言，`an_ignored_client_api_version_is_escaped_and_bounded_in_the_trace` 随事件一起删除）。与计划偏差：没有新建 `azure_wire.rs`，复用 `azure::base_url(Target::Deployment)` 作为唯一实现；模型级端点（images generations 与 edits、audio transcriptions、translations、speech）经 `Spec::model_scoped` 走 `/openai/deployments/{deployment}/...?api-version=`，客户端 `api-version` 受 `client_api_versions` 限制，资源级端点保持 `/openai/v1`。同时补上 families 与 realtime 对 Azure AD 令牌的主机钉死（此前只有 chat 路径检查）。测试在 `p5_s3a.rs`，live 登记 §37。`azure_fine_tuning_without_override_price_is_unboundable` 未写：微调作业不经 `CostBoundProvider`，训练价由 Task 5 与 5b 覆盖。

**Files:** Create `crates/infra-providers-openai/src/azure_wire.rs`；Modify `crates/infra-providers-openai/src/{lib.rs, azure.rs}`；Test `tests/test_suite/suite/infra_providers/p5_s3a.rs`。

**Interfaces:**
- Consumes：P4 OD-1 与 Task 21b 至 21e 的 openai 适配器（"OpenAI 与 Azure OpenAI 线格式"，已覆盖全部 OpenAI 系端口），P3 Task 34 的 `azure.rs`，`DeploymentParams.client_api_versions`。
- Produces：`azure_wire::{AzureWire::rewrite(path: &str, d: &DeploymentView<'_>, api_version: &str) -> Result<Url, UpstreamError>}` 与鉴权变体（`api-key` 或 Azure AD），把 openai 适配器已构造的请求映射到 `/openai/deployments/{d}/…?api-version=…`。azure 的 img、imgedit、stt、tts、video、batch、files、ft、vs、cont、asst 全部复用 openai 适配器的请求构造与响应解析，本任务只做路径与鉴权，不新写端点逻辑。azure ft 的训练价取 Task 5 的覆盖价。

- [x] **Step 1: 写失败测试**：`azure_variant_reuses_the_openai_request_builders`（改坏版本：重复实现必须失败，以 openai 适配器构造函数被调用为证）、`azure_paths_use_the_deployment_and_api_version`（每个端点一例，`FaultProxy` 捕获）、`a_client_api_version_is_used_only_when_the_deployment_lists_it` 与 `an_ignored_client_api_version_is_escaped_and_bounded_in_the_trace`、`azure_error_urls_never_contain_query_credentials`、`azure_fine_tuning_without_override_price_is_unboundable`。live：`e2e::p5_s3a_live::*`（T2）。
- [x] **Step 2: CP 红灯。** - [ ] **Step 3: 实现。** - [ ] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite p5_s3a`，期望 PASS。
- [x] **Step 5: 提交** `feat(azure): map the openai adapters onto the azure openai wire`。

#### Task 20b: azure_ai 的 img、imgedit、rerank、ocr、vs、resp

**状态**：已按用户裁定实现（E-P5T20-3 至 E-P5T20-5）：没有新建 `images.rs`、`rerank.rs`、`ocr.rs`、`responses.rs`，改为 `azure_ai_services.toml` 加 `family_protocols` 的按模型家族门控，由通用 compat 引擎承载，原因是这些端点都是 compat 引擎已有的服务形态。img、imgedit 只承接 gpt-image（deployment 路径），flux 与 MAI 拒绝，resp 只承接 Azure 销售的模型，rerank 与 ocr 按第三方文档的路径实现并登记待核对，vs 无 SpecService 且无官方线格式，未实现（不发明）。计划测试 `azure_ai_ocr_bills_pages_processed`、`azure_ai_rerank_declares_its_unit`、`azure_ai_image_calls_use_the_declared_inference_path` 以 `p5_s3b.rs` 中同义的行为测试替代（ocr 计页、rerank 计 search_units 与读不到时不报用量、images 走 deployment 路径与可配置版本），BT-N 通用用例 `s3b` 与 `e2e::p5_s3b_live` 未写（无记录样本，凭证待 live）。E-P5T20-7（用户裁定 2026-11-14，UD-38 与 UD-40）：OpenAI 形 chat 按模型家族选 `max_completion_tokens` 或 `max_tokens`（第四个同 id spec `azure_ai_max_completion_tokens.toml`），Cohere embed 设 `max_batch = 96`。测试 `the_output_cap_name_follows_the_model_family`、`gpt5_and_o_series_keep_max_completion_tokens_and_the_others_get_max_tokens`、`cohere_embed_deployments_take_the_documented_batch_and_other_models_none`。事实登记在 live 登记表 §37。

**Files:** Create `crates/infra-providers-azure-ai/src/{images.rs, rerank.rs, ocr.rs, vector_stores.rs, responses.rs}`；Modify `lib.rs`；Test `p5_s3b.rs`。
**Interfaces:** Consumes P3 Task 38 的 azure_ai 适配器与 P4 Task 4 端口。Produces 五个端点（agent 型归 Task 36 与 P9）。

- [ ] **Step 1: 核对并写失败测试**：BT-N 通用用例（`s3b`），另加 `azure_ai_ocr_bills_pages_processed`、`azure_ai_rerank_declares_its_unit`、`azure_ai_image_calls_use_the_declared_inference_path`。live：`e2e::p5_s3b_live::*`（T2）。
- [ ] **Step 2: CP 红灯。** - [ ] **Step 3: 实现与注册。** - [ ] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite p5_s3b`，期望 PASS。
- [ ] **Step 5: 提交** `feat(azure-ai): add the remaining azure ai endpoints`。

### Task 21: S4 bedrock 的剩余端点（拆为 21a、21b）

共同：P3 Task 36 的 SigV4 与 Converse/Invoke，`AwsAuth::sign`，参考实现 `litellm-rust/crates/llms/src/{bedrock,bedrock_mantle}`；区域与主机由已校验的 `region` 派生（`aws::is_valid_region`），不接受租户给出的主机。`search`（agentcore）归 Task 40，`ragi/ragq` 归 P9，`pt` 归 P4。

#### Task 21a: bedrock 的 resp、img、imgedit、rerank、stt、rt

**状态（rerank、img、imgedit、resp 已实现，E-P5T21-1 至 E-P5T21-3，已回写设计 §7.4.2，live 登记 §38；stt 与 rt 未实现，E-P5T21-4）**：与计划偏差：没有新建 `responses.rs` 的原生实现，resp 由第四个内置 spec `bedrock_responses.toml` 的共享引擎承载（只接受 Bedrock API key，SigV4 部署被拒绝），`responses.rs` 只合成基址并过主机检查；`images.rs` 只实现 `TEXT_IMAGE` 与 `INPAINTING`（遮罩用 `mask_prompt`），variations 拒绝；没有 `audio.rs` 与 `realtime.rs`（stt 无线格式，rt 需要事件流分块签名与全双工 HTTP/2，用户裁定 2026-11-13 拆为 Task 21d）。测试在 `bedrock/p5_s4a.rs`（`bedrock.rs` 的子模块，复用其 Fake 上游），`bedrock_guardrail_config_makes_the_bound_unboundable` 与 `bedrock_eventstream_frame_size_is_capped` 未写（前者属 chat，后者已被既有 bedrock 流测试覆盖）。

**Files:** Create `crates/infra-providers-aws/src/{responses.rs, images.rs, rerank.rs, audio.rs, realtime.rs}`；Modify `lib.rs`；Test `p5_s4a.rs`。
- [x] **Step 1: 核对并写失败测试**：BT-N 通用用例（`s4a`），另加 `bedrock_requests_are_signed_for_the_declared_service_name_and_region`、`bedrock_host_is_derived_from_a_validated_region_only`（SSRF，非法 region 失败）、`bedrock_guardrail_config_makes_the_bound_unboundable`、`bedrock_rerank_bills_declared_units`、`bedrock_realtime_turn_usage_is_read_from_the_declared_event`、`bedrock_eventstream_frame_size_is_capped`。live：`e2e::p5_s4a_live::*`（T2）。
- [x] **Step 2: CP 红灯。** - [ ] **Step 3: 实现与注册。** - [ ] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite p5_s4a`，期望 PASS。
- [x] **Step 5: 提交** `feat(bedrock): add responses, images, rerank, audio and realtime`。

#### Task 21b: bedrock 的 batch、files、vs

**状态（batch 与 files 已实现，用户裁定 2026-11-12，E-P5T21-6，已回写设计 §7.4.2，live 登记 §44；vs 未实现，E-P5T21-5 ⑤）**：与计划偏差：S3 客户端在 `s3.rs`（不是 `files.rs` 内部），`vector_stores.rs` 未创建，`bedrock_vector_store_names_are_validated_before_use` 未写；`AwsAuth::sign_with` 在服务名为 `s3` 时改用单次编码、不规范化路径、签名 `x-amz-content-sha256`；S3 与批量控制面只接受 `AwsSigV4` 凭证（bearer key 与无凭证以 Auth 失败关闭）；输入行带 1 小时缓存点的批次被拒绝（译后行的缓存写入 TTL 无法逐行保留，结算只按 5 分钟读取，不猜）；测试在 `bedrock/p5_s4b.rs`，含与独立 SigV4 实现的签名对照（单次编码、含 `:` 与 `+` 的 key、带查询的列表请求）。 **[收尾核对 2026-12-05]** vs 已按用户裁定 2026-12-04 第 24、25 条实现：Bedrock 知识库只读检索（`infra-providers-aws/src/knowledge_base.rs`）与 S3 Vectors（`s3_vectors.rs`），用例在 `infra_providers::bedrock::vector_stores`；上文"vs 未实现"作废。

**状态补充（用户裁定 2026-12-04，裁定 25，E-P5T21-7）**：部署参数改名 `s3_bucket_name`（`role_arn` 不变，只从部署参数读取，不读环境变量），读不到行用量的批量整批按准入上界结算（`JobCharge::Reserved`）。计划测试 `bedrock_batch_and_files_use_the_declared_s3_locations_through_url_policy` 已写在 `infra_providers::bedrock::p5_s4b`，另加 `finalize_with_every_answered_row_readable_reports_upstream_usage` 与 app 侧 `a_batch_with_unreadable_row_usage_settles_at_its_admitted_bound`。vs 由向量库线按同一裁定落地，不在本线。

**Files:** Create `crates/infra-providers-aws/src/{batches.rs, files.rs, vector_stores.rs}`；Modify `lib.rs`；Test `p5_s4b.rs`。
- [x] **Step 1: 核对并写失败测试**：BT-N 通用用例（`s4b`），另加 `bedrock_batch_and_files_use_the_declared_s3_locations_through_url_policy`、`bedrock_vector_store_names_are_validated_before_use`。live：`e2e::p5_s4b_live::*`（T2）。
- [x] **Step 2: CP 红灯。** - [ ] **Step 3: 实现与注册。** - [ ] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite p5_s4b`，期望 PASS。
- [x] **Step 5: 提交** `feat(bedrock): add batches, files and vector stores`。

#### Task 21d: bedrock 的 stt 与 rt（新任务，用户裁定 2026-11-13；2026-12-05 收尾核对：已实现，见下） **[收尾核对 2026-12-05]** 已实现：stt 走 Converse 音频（`infra-providers-aws/src/transcription.rs`，用例 `infra_providers::bedrock::transcription::*`），rt 走 Nova Sonic 双向流（`nova_sonic.rs`、`bidi.rs`）；标题的"未开始"作废。剩余：voxtral stt 在上游目录给出每秒价格前仍拒绝（用户裁定 2026-12-05 第 46 条，`amazon.nova-sonic-v1:0` 由另一条线删除），Nova Sonic 触发音频未计入回合上界、AWS SDK 双向流未按每次解析做 URL 策略（审计 C1、C2，归 realtime-aws-hardening 线）。

从 Task 21a 拆出。开工前必须先关闭下列证据问题，按此顺序，未关闭不得实现：
1. stt 的线格式：Bedrock 没有 OpenAI 形的转写端点，需要确认是 Amazon Transcribe 的流式或批式接口还是别的服务，请求与响应字段，计费单位（秒）与用量字段，鉴权与签名服务名。
2. rt 的事件翻译：Nova Sonic 或同类的双向流事件到网关 realtime 事件的映射表，哪些事件有损，session 配置如何翻译。
3. rt 的用量字段：用量在哪个事件里给出，是否按 turn 累计，音频与文本 token 如何分开，缺失时按 Estimated 在准入上界结算。
4. 事件流的 payload 分块签名（SigV4 流式分块）与全双工 HTTP/2 的传输要求，以及 infra-http 是否已支持，不支持时的变更范围。

**Files:** Create `crates/infra-providers-aws/src/{audio.rs, realtime.rs}`；Modify `lib.rs`；Test `bedrock/p5_s4a.rs`。
- [x] **Step 1: 关闭上述 4 个证据问题并写入设计 §7.4.2 与 live 登记。**
- [x] **Step 2: 核对并写失败测试**：`bedrock_realtime_turn_usage_is_read_from_the_declared_event`、stt 的计价用例（单位由第 1 条证据定）。live：`e2e::p5_s4a_live::*`（T2）。
- [x] **Step 3: CP 红灯，实现与注册，过滤测试 `cargo test --profile release-fast --test test_suite p5_s4a`。**
- [x] **Step 4: 提交** `feat(bedrock): add transcription and realtime`。

#### Task 44a: 私有发送助手并入 core 的 Sender（新任务，用户授权 2026-11-13，排在 P5 全部批次稳定之后；2026-12-05 收尾核对：已完成） **[收尾核对 2026-12-05]** 已完成（提交 `049b373e29`），四个私有发送助手已删除，统一经 `infra-providers-core::send::Sender`；标题的"未开始"作废，下列步骤已勾选。

anthropic、google、ollama、aws 四个 crate 各有一份私有的请求发送助手，统一到 `infra-providers-core` 的 `Sender`，并在同一任务里删除旧的四份副本，不留并存版本。
- 回归要求（行为保持）：改动前先跑一次四个 provider crate 的全部测试并记录通过清单，改动后同一清单必须全部通过且结果相同（状态码、重试提示、`sent` 标志、超时与取消行为不变），不新增也不删除用例来迁就改动。
- [x] **Step 1: 记录改动前的 provider 全量测试结果。**
- [x] **Step 2: 迁移四个 crate 到 `Sender`，删除旧副本，`cargo check` 通过。**
- [x] **Step 3: 一次完整验证，与 Step 1 逐项对比。**
- [x] **Step 4: 提交** `refactor(providers): send through the shared core sender`。

### Task 22: S5 vertex_ai 与 gemini 的剩余端点（拆为 22a、22b、22c）

共同：P3 Task 37 的 Gemini 与 Vertex 适配器，P4 Task 21e 的 `native.rs`、`live.rs`，`GcpAuth::token`，参考实现 `litellm-rust/crates/llms/src/vertex_ai`。区域与项目来自 `DeploymentParams.provider`，主机由已校验的区域派生。

#### Task 22a: vertex_ai 的 Call 形态（img、imgedit、stt、tts、rerank、ocr）与字符计价

**状态（rerank 与 img 已实现，E-P5T22-1、E-P5T22-2，已回写设计 §7.4.2，live 登记 §40；imgedit、stt、tts、ocr、字符计价未实现，E-P5T22-3，各自的问题见登记 §40，待裁定）**：与计划偏差：没有新建 `audio.rs`，`images.rs` 与 `rerank.rs` 只承接 generation 与 Discovery Engine 排序，测试在 `google/p5_s5a.rs`（`google.rs` 的子模块）。`vertex_hosts_are_derived_from_a_validated_location_only` 以 `the_ranking_host_follows_the_ranking_location_not_the_vertex_location` 和位置校验用例代替，`char_priced_chat_models_fill_text_chars_in`、`vertex_ocr_bills_pages_processed`、`gemini_media_resolution_bound_falls_back_to_context_window` 未写。 **[收尾核对 2026-12-05]** 之后已实现 tts 与 stt（设计 §7.4.2 的 P5 Task 22a 回写：vertex_ai 的 rerank、img、tts、stt 已实现，ocr 豁免）；Imagen 编辑按用户裁定 2026-12-05 第 44 条由另一条线实现。

**Files:** Create `crates/infra-providers-google/src/{images.rs, audio.rs, rerank.rs, ocr.rs}`；Modify `lib.rs`、vertex chat 的 usage 映射（P3 Task 37 的文件，只在字符计价条目处加 `TextCharsIn` 填充）；Test `p5_s5a.rs`。
- [ ] **Step 1: 核对并写失败测试**：BT-N 通用用例（`s5a`），另加 `vertex_hosts_are_derived_from_a_validated_location_only`、`char_priced_chat_models_fill_text_chars_in`（Task 2 的生产者，用内嵌目录里按字符计价的真实条目，断言 `price_missing` 为空）、`vertex_ocr_bills_pages_processed`、`gemini_media_resolution_bound_falls_back_to_context_window`。live：`e2e::p5_s5a_live::*`。
- [ ] **Step 2: CP 红灯。** - [ ] **Step 3: 实现与注册。** - [ ] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite p5_s5a`，期望 PASS。
- [ ] **Step 5: 提交** `feat(google): add vertex ai call-shape services`。

#### Task 22b: vertex_ai 的 video、batch、files、ft、vs

**状态（video、files、batch、ft 已实现，E-P5T22-4 至 E-P5T22-6，已回写设计 §7.4.2，live 登记 §41；vs 未实现，E-P5T22-7）**：与计划偏差：`video.rs`、`batches.rs`、`files.rs`、`fine_tuning.rs` 之外新增 `gcs.rs`（Cloud Storage 对象访问与名字语法，部署参数 `gcs_bucket`，用户对 Bedrock 的 S3 裁定在 GCS 上的类推，待用户确认），`vector_stores.rs` 未创建。测试在 `google/p5_s5b.rs`，并扩展了 `google.rs` 的本地上游（按方法与路径路由，记录方法与原始请求体）。`grounding_queries_land_in_server_tool_calls` 与 `tool_use_prompt_tokens_are_counted_not_dropped` 是 chat 用量的既有行为，由批量用量用例覆盖工具提示 tokens，`vertex_fine_tuning_without_override_price_is_unboundable` 属 app 层准入，未改动。

**Files:** Create `crates/infra-providers-google/src/{video.rs, batches.rs, files.rs, fine_tuning.rs, vector_stores.rs}`；Modify `lib.rs`；Test `p5_s5b.rs`。
- [ ] **Step 1: 核对并写失败测试**：BT-N 通用用例（`s5b`），另加 `vertex_fine_tuning_without_override_price_is_unboundable`、`grounding_queries_land_in_server_tool_calls`、`tool_use_prompt_tokens_are_counted_not_dropped`。agent_engine 与 `ragi/ragq` 归 P9。live：`e2e::p5_s5b_live::*`。
- [ ] **Step 2: CP 红灯。** - [ ] **Step 3: 实现与注册。** - [ ] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite p5_s5b`，期望 PASS。
- [ ] **Step 5: 提交** `feat(google): add vertex ai job and resource services`。

#### Task 22c: gemini 的 img、imgedit、stt、tts、video、files、batch、vs

**状态（files 与 batch 已实现，E-P5T22-8、E-P5T22-9，已回写设计 §7.4.2，live 登记 §42；img、imgedit、stt、tts、video、vs 未实现，E-P5T22-10）**：与计划偏差：Imagen 与 Veo 3.1 Preview 已在 Gemini API 下线，stt、tts、img 的 `generateContent` 线格式文档页未给出，vs 无官方一一映射，均不发明；`gemini_files.rs` 与 `gemini_batches.rs` 之外没有拆文件，文件上传在网关内翻译批量行（Files API 不能读回上传文件），测试在 `google/p5_s5c.rs`。

**Files:** Create `crates/infra-providers-google/src/{gemini_images.rs, gemini_audio.rs, gemini_video.rs, gemini_files.rs, gemini_batches.rs, gemini_vector_stores.rs}`；Modify `lib.rs`；Test `p5_s5c.rs`。context caching 的 `cachedContents` 若 P3 Task 37 未覆盖则本任务补（Step 1 先核对）。
- [ ] **Step 1: 核对并写失败测试**：BT-N 通用用例（`s5c`），另加 `gemini_batch_goes_through_files_as_declared`、`gemini_explicit_cache_reads_use_the_cached_content_meter`。live：`e2e::p5_s5c_live::*`（T1）。
- [ ] **Step 2: CP 红灯。** - [ ] **Step 3: 实现与注册。** - [ ] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite p5_s5c`，期望 PASS。
- [ ] **Step 5: 提交** `feat(google): add the remaining gemini endpoints`。

### Task 23: S6 anthropic 的 batch 与 files，cohere 的 rerank 与 ocr

**状态（anthropic files 与 batch、cohere rerank 已实现，E-P5T23-1 至 E-P5T23-3，已回写设计 §7.4.2，live 登记 §43、§45；batch 按用户裁定 2026-11-13 的方案 B，网关保存上传时校验过的输入行并在创建时交给适配器内联提交；cohere ocr 未实现，官方没有端点，E-P5T23-4）**：与计划偏差：`FilesProvider` 挂在现有的 `SkillsAdapter` 上（共用请求构造），`BatchesProvider` 在 `batches.rs`，也挂在 `SkillsAdapter` 上，`cohere_rerank.rs` 作为 `cohere.rs` 的子模块 `cohere/rerank.rs`，没有 `cohere_ocr.rs`，测试在 `p5_s6.rs`（files 与 batch，适配器层）、`app/resources/files.rs`（输入行的保存、创建时的交接与删除）与 `cohere/p5_s6.rs`（rerank），`anthropic_batch_results_are_read_line_by_line_with_a_line_cap` 改为整体读取并以 256 MiB 为上限，`anthropic_batch_price_tier_is_the_batches_tier` 由结算用例表达（`service_tier` 为 Batch，价格档取目录 `_batches`）。

**Files:**
- Create: `crates/infra-providers-anthropic/src/{batches.rs, files.rs}`、`crates/infra-providers-native/src/{cohere_rerank.rs, cohere_ocr.rs}`
- Modify: `crates/infra-providers-anthropic/src/lib.rs`、`crates/infra-providers-native/src/lib.rs`
- Test: `tests/test_suite/suite/infra_providers/p5_s6.rs`

**Interfaces:**
- Consumes：P3 Task 35（anthropic）与 Task 38（cohere），P4 Task 21e 的 `skills.rs`，P4 Task 17 的 batch 作业框架，参考实现 `litellm-rust/crates/llms/{anthropic,cohere}`。
- Produces：anthropic 的 batch（provider 执行，`*_batches` 价格档，P4 Task 17 的 `batch_input_bounds`）与 files，cohere 的 rerank（`meta.billed_units.search_units` 为权威）与 ocr。cohere v2 的 `billed_units` 归一化沿用 `CohereBilledUnits::normalize`。

- [x] **Step 1: 核对并写失败测试**：BT-N 通用用例，另加 `anthropic_batch_results_are_read_line_by_line_with_a_line_cap`、`anthropic_batch_price_tier_is_the_batches_tier`、`cohere_rerank_billed_units_not_double_counted`、`cohere_ocr_bills_pages_processed`。live：`e2e::p5_s6_live::*`（skip）。
- [x] **Step 2: CP 红灯。**
- [x] **Step 3: 实现与注册，台账更新。**
- [x] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite p5_s6`，期望 PASS。
- [x] **Step 5: 提交** `feat(providers): add anthropic batches and files, cohere rerank and ocr`。

---

## Part C：OpenAI 兼容·纯配置家族（68 行，6 批）

家族规则：线协议是 OpenAI 形，全部差异能用 spec 字段表达（§7.3.2），只写 `specs/<id>.toml`，不写钩子，`family = "compat_config"`，模板 `crates/infra-providers-compat/specs/` 下 P3 的内置 spec。每个批次任务的 Files 都是 Create `crates/infra-providers-compat/specs/<p>.toml`（批内每个 provider 一份，别名与变体并入父 spec 的 `aliases` 或 `[protocols]`）、Modify `crates/infra-providers-compat/src/lib.rs`（`BUILTIN_SPECS` 加行）、Test `tests/test_suite/suite/infra_providers/p5_<b>.rs`，Interfaces 的 Consumes 是 Task 7、8、9、BT-S，Produces 是批内 spec 与台账行。注意输出上限的改名必须保留上限（`providers.json` 的 `max_completion_tokens` 到 `max_tokens` 的 rename 其目标就是上限参数，E-T11-1）。

### Task 24: C1 chat 单协议批一（12 个）

**状态（已实现，E-P5T24-1、E-P5T24-2，已回写设计 §7.4.2，live 登记 §46）**：与计划偏差：测试在 `infra_providers/p5_c1.rs`，没有 `<b>` 通用用例集（BT-S 尚无共享实现，本批只写有行为的用例），`rename_to_max_tokens_keeps_the_output_cap_for_the_four_renaming_specs` 改为对 11 份 spec 都断言"上限以 spec 声明的名字发送"，`ai21_chat_is_an_alias_not_a_second_spec` 已写。没有一家的官方页面列出错误状态码，`proven_zero` 为空，输出上限只有 cerebras 有官方说明，其余 10 份硬预算下不可界定，见设计 E-P5T24-2（待用户确认）。

批内：abliteration、ai21、ai21_chat（别名 ai21）、aihubmix、anyscale、apertis、cerebras、charity_engine、chutes、clf_ai_gateway、cognition、crusoe。差异来自 A.1：ai21 与 cerebras、clf_ai_gateway 只有参数支持表，apertis、charity_engine、chutes、crusoe 是 `max_completion_tokens` 到 `max_tokens` 的改名，anyscale"上游服务可用性以凭证实测为准"。

- [x] **Step 1: 核对并写失败测试**：BT-S 通用用例（`<b>` = `c1`），另加 `ai21_chat_is_an_alias_not_a_second_spec`（经 Task 13 的别名表）、`rename_to_max_tokens_keeps_the_output_cap_for_the_four_renaming_specs`（改坏版本：改名后上限不在支持表必须失败）。
- [x] **Step 2: CP 红灯。**
- [x] **Step 3: 写 11 份 spec（ai21_chat 并入 ai21 的 `aliases`，其余各一份），注册，台账更新（12 行均改为 `implemented`）。**
- [x] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite p5_c1 infra_postgres::catalog`，期望 PASS。
- [x] **Step 5: 提交** `feat(compat): add the c1 config-only chat providers`。

### Task 25: C2 chat 单协议批二（12 个）

**状态（已实现，E-P5T25-1、E-P5T25-2，已回写设计 §7.4.2，live 登记 §47）**：与计划偏差：测试并入 `infra_providers/p5_c1.rs`（C1 与 C2 共用同一组用例，路径用例按 spec 声明的 chat 路径断言），`datarobot_and_gradient_ai_base_path_is_appended_not_replaced` 以声明的基址加路径的断言表达，`inception_params_table_drops_unsupported_params_per_policy` 以 reject 策略的断言表达。没有官方文档核对，见 E-P5T25-2。

批内：darkbloom、datarobot、empower、galadriel、github、gmi、gradient_ai、helicone、inception、kyma、libertai、llamagate。差异：datarobot 与 gradient_ai"基址补路径"，inception 的参数表，libertai、llamagate、darkbloom 的 `max_completion_tokens` 改名。

- [x] **Step 1: 核对并写失败测试**：BT-S 通用用例（`c2`），另加 `datarobot_and_gradient_ai_base_path_is_appended_not_replaced`（`FaultProxy` 捕获 URL，改坏版本：覆盖 base_url 路径必须失败）、`inception_params_table_drops_unsupported_params_per_policy`。
- [x] **Step 2: CP 红灯。**
- [x] **Step 3: 写 spec，注册，台账更新。**
- [x] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite p5_c2 infra_postgres::catalog`，期望 PASS。
- [x] **Step 5: 提交** `feat(compat): add the c2 config-only chat providers`。

### Task 26: C3 chat 单协议批三（11 个）

**状态（已实现，E-P5T26-1、E-P5T26-2，已回写设计 §7.4.2，live 登记 §48）**：与计划偏差：测试并入 `infra_providers/p5_c1.rs`，`scx_ai_temperature_is_clamped_to_the_spec_declared_bound`、`veniceai_resolves_to_the_venice_spec`（以别名断言表达）已写，`streamlake_cap_param_is_max_completion_tokens` 并入全批的"上限以 spec 声明的名字发送"用例，`publicai_list_content_is_flattened_to_a_string` 与 `streamlake_cache_control_is_preserved` 已由 E-P5E-2 实现（用户裁定 2026-11-13，用例为 p5_c1 的 `publicai_flattens_a_text_list_and_refuses_a_part_that_is_not_text` 与 `cache_control_reaches_the_upstream_only_where_the_spec_preserves_it`）。没有官方文档核对，见 E-P5T26-2。

批内：maritalk、morph、poe、publicai、reka、scx-ai、streamlake、synthetic、venice、veniceai（别名 venice）、xiaomi_mimo。差异：maritalk 基址 `chat.maritaca.ai/api`（走 openai_like），publicai 的 `convert_content_list_to_string`，scx-ai 的 `temperature_max = 1.99` 钳制，streamlake 的 `max_tokens` 改名为 `max_completion_tokens` 与 `preserve_cache_control`。

- [x] **Step 1: 核对并写失败测试**：BT-S 通用用例（`c3`），另加 `publicai_list_content_is_flattened_to_a_string`、`scx_ai_temperature_is_clamped_to_the_spec_declared_bound`（断言值取自 spec 声明，不钉 1.99 字面量，改坏版本：不钳制必须失败）、`streamlake_cache_control_is_preserved`、`streamlake_cap_param_is_max_completion_tokens`（上界等于实际发送的上限）、`veniceai_resolves_to_the_venice_spec`。
- [x] **Step 2: CP 红灯。**
- [x] **Step 3: 写 spec，注册，台账更新。**
- [x] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite p5_c3 infra_postgres::catalog`，期望 PASS。
- [x] **Step 5: 提交** `feat(compat): add the c3 config-only chat providers`。

### Task 27: C4 多协议批（chat 加 responses 或 messages，13 个）

**状态（已实现，E-P5T27-1、E-P5T27-2，已回写设计 §7.4.2，live 登记 §49）**：与计划偏差：测试并入 `infra_providers/p5_c1.rs`，没有 `<b>` 通用用例集，`responses_store_is_forced_false_for_every_responses_spec`、`messages_usage_is_read_with_the_anthropic_mapping`（以 Anthropic 形用量断言）、`responses_and_messages_requests_reach_their_own_endpoint_and_are_not_bridged_to_chat`（以 `native_protocols_are_preferred_over_bridges` 表达）已写，`messages_spec_uses_anthropic_usage_mapping` 与 `responses_spec_with_a_stored_reference_is_unboundable_when_server_tools_are_unbounded` 以同样的行为表达，后者在输出上限不被声明为强制时没有区分力（E-P5T27-2）。tensormesh 按参考实现并入改名。没有官方文档核对。

批内：aiand、coralbricks、cortecs、inferenceapis、openinfer、prism（chat、resp、msg），empiriolabs、neosantara、parasail、pinstripes、refuseless、tensormesh、zerogpu（chat、resp）。差异：parasail 的 `force_store_false`，empiriolabs、neosantara、pinstripes 的 `max_completion_tokens` 改名。

- [x] **Step 1: 核对并写失败测试**：BT-S 通用用例（`c4`），另加 `responses_store_is_forced_false_for_every_responses_spec`（含 parasail，改坏版本：透传客户端 `store: true` 必须失败，§8.15）、`messages_spec_uses_anthropic_usage_mapping`、`responses_spec_with_a_stored_reference_is_unboundable_when_server_tools_are_unbounded`（E-T11-2 ①）、`native_protocols_are_preferred_over_bridges`（R1 原生优先，同 deployment 声明 resp 与 chat 时 resp 请求不桥接）。
- [x] **Step 2: CP 红灯。**
- [x] **Step 3: 写 spec，注册，台账更新。**
- [x] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite p5_c4 infra_postgres::catalog`，期望 PASS。
- [x] **Step 5: 提交** `feat(compat): add the c4 config-only multi-protocol providers`。

#### 引擎增量 E-P5E-1 与 E-P5E-2（用户裁定 2026-11-13，已实现）

E-P5E-1：spec 声明额外参数（名字、类型、范围），校验器只放行已声明的，gradient_ai 的 9 个 agent 参数与 inception 的 4 个自有参数已转发。E-P5E-2：`params.chat.content` 只有 `flatten_text` 与 `preserve_cache_control` 两个值，publicai 与 streamlake 已应用，默认剥离 `cache_control`。设计 §7.4.2 已回写，live 登记 §48 与 §50。用例在 `infra_providers/spec.rs`（声明被转发、未声明仍被拒绝、类型与范围外被拒绝、部署可移除、声明校验、内容模式）与 `p5_c1.rs`（四份内置 spec 的端到端）。

### Task 28: C5 chat 加 text completion 批（12 个）

**状态（已实现 9 份 spec，E-P5T28-1 至 E-P5T28-4，已回写设计 §7.4.2，live 登记 §52）**：与计划偏差：测试并入 `infra_providers/p5_c1.rs`，没有 `<b>` 通用用例集。`nebius_embeddings_respect_max_batch` 不成立（页面没有给输入上限，不声明 `max_batch`），改为断言 embeddings 的路径与 `dimensions` 转发。`text_completion_inception_routes_through_the_inception_spec` 用别名 `text-completion-inception` 加 FIM 路径实现。`custom_openai` 与 `custom_openai_alias_requires_a_deployment_base_url` 未做，需要固定基址之外的模式，归 Task 29 的引擎增量，等用户裁定。meta_llama 的 json_schema 限定、hyperbolic 的 `tool_choice` 仅 `auto`、wandb 的 `reasoning_effort` 按目录能力开放，需要新的引擎形态，等裁定。

批内：custom_openai（通用别名）、featherless_ai、hyperbolic、lambda_ai、llamafile（本地基址，鉴权无或 Bearer）、meta_llama、nano-gpt、nanogpt（合并为一个 spec，别名 nano-gpt）、v0、wandb、text-completion-inception（变体 inception）、nebius（chat、tc、emb）。

- [x] **Step 1: 核对并写失败测试**：BT-S 通用用例（`c5`），另加 `text_completion_bound_multiplies_n_and_best_of_where_declared`（沿用矩阵 [O3]，不支持 `best_of` 的 spec 拒绝该参数）、`nano_gpt_and_nanogpt_share_one_spec_with_an_alias`、`text_completion_inception_routes_through_the_inception_spec`、`llamafile_private_network_requires_builtin_trust_and_admin_allowance`（`allow_private_network = true` 只给内置，仍需 platform_admin 对 deployment 放行，改坏版本：组织 deployment 可连内网必须失败）、`nebius_embeddings_respect_max_batch`、`custom_openai_alias_requires_a_deployment_base_url`。
- [x] **Step 2: CP 红灯。**
- [x] **Step 3: 写 spec，注册，台账更新。**
- [x] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite p5_c5 infra_postgres::catalog`，期望 PASS。
- [x] **Step 5: 提交** `feat(compat): add the c5 config-only text completion providers`。

### Task 29: C6 多端点与特殊鉴权批（8 个）

**状态（`openai_like` 已实现，E-P5E-4，已回写设计 §7.4.2，live 登记 §53）**：用户 2026-11-14 裁定引擎可以支持由 deployment 提供基址的 spec 模式，已作为单独的引擎任务实现，`openai_like`（别名 `custom_openai`）已落地。`openai_like_requires_a_deployment_base_url_and_defaults_to_bearer` 以 `spec.rs` 的 `deployment_base_url` 用例与 `p5_c1.rs` 的 Bearer 与安全用例表达，`openai_like_custom_auth_header_needs_an_appended_spec` 沿用 Task 12 的追加 spec 用例。其余 6 个 provider（hostinger_router、lm_studio、novita、nscale、scaleway、xinference）已实现（E-P5T29-1 至 E-P5T29-4，已回写设计 §7.4.2，live 登记 §55）：lm_studio 与 xinference 用 `base_url_override = "required"`，novita 不声明 rerank（路径证据冲突），xinference 不声明图像（示例 url 是服务器本地路径），scaleway 的 rerank 线格式未读到厂商 schema，`openai_like_custom_auth_header_needs_an_appended_spec` 沿用 Task 12，测试并入 `infra_providers/p5_c1.rs`。xinference 是否进入校验器的本地内置名单（才能设 `allow_private_network`）属引擎改动，等用户裁定。引擎增量 E-P5E-5（取值受限的参数，用户裁定 2026-11-14，设计 §7.4.2，live 登记 §54）已实现，hyperbolic、meta_llama 已声明，sarvam 的 chat spec 随之落地（`n` 只接受 1，自定义鉴权头 `api-subscription-key`）。

批内：hostinger_router（chat、emb，模型级 `claude-sonnet-5` 走 msg，`gpt-5.2` 走 resp）、lm_studio（chat、emb，`dec` 归 P9）、novita（chat、emb、rerank，静态归因头 `X-Novita-Source`）、nscale（chat、img）、openai_like（通用本体，鉴权按 §7.4.6、§7.4.7，不是开放决策）、scaleway（chat、stt、rerank）、xinference（chat、img）、sarvam（自定义鉴权头 `api-subscription-key`）。

- [x] **Step 1: 核对并写失败测试**：BT-S 通用用例（`c6`），另加 `hostinger_router_model_rules_select_endpoints_by_glob`（最后一条匹配生效）、`novita_attribution_header_is_a_static_non_secret_header`、`sarvam_auth_header_is_the_declared_one_not_authorization`、`nscale_and_xinference_image_services_bill_declared_units`、`scaleway_stt_and_rerank_use_declared_services`、`openai_like_requires_a_deployment_base_url_and_defaults_to_bearer`、`openai_like_custom_auth_header_needs_an_appended_spec`（设计 §7.4.6、§7.4.7：自定义头名走 Task 12 的追加 spec，该 spec 为 `unverified`，硬预算下不可用）、`lm_studio_dec_is_not_declared_in_p5`。
- [x] **Step 2: CP 红灯。**
- [x] **Step 3: 写 spec，注册，台账更新。**
- [x] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite p5_c6 infra_postgres::catalog`，期望 PASS。
- [x] **Step 5: 提交** `feat(compat): add the c6 config-only multi-endpoint providers`。

---

## Part D：OpenAI 兼容·有差异家族（44 行，4 批）

家族规则：线协议是 OpenAI 形，但旧代码覆盖了请求或响应转换、流解析、鉴权流程或 URL 计算中任一项且无法用 spec 字段表达（§7.3.2）。实现是 `specs/<p>.toml`（`family = "compat_quirks"`，`quirks = "<p>"`）加 `quirks/<p>.rs`，规则与 BT-D 一致。每个批次任务的 Files 是 Create `specs/<p>.toml` 与 `src/quirks/<p>.rs`，Modify `src/lib.rs`（`BUILTIN_SPECS`）与 `src/quirks/mod.rs`（`mod` 行与 `BUILTIN_QUIRKS`），Test `tests/test_suite/suite/infra_providers/p5_<b>.rs`。D 批 provider 的非 chat 端点由 Task 33b、33c 统一承接，附录 B 的任务栏以主任务为准。Interfaces 的 Consumes 是 `CompatQuirks`（`rewrite_request`、`rewrite_response`、`rewrite_chunk`、`classify_error`、`usage_extras`、`resolve_url`）、Task 7、8、9、BT-D。

### Task 30: D1 消息转换与响应覆盖批（13 个）

**状态（批 1 已实现 amazon_nova、compactifai、friendliai、heroku、modelscope，E-P5T30-1 至 E-P5T30-4，已回写设计 §7.4.2，live 登记 §56）**：amazon_nova 与 compactifai 的参考钩子没有需要保留的行为，实现为纯配置 spec（台账 mode 改为 spec），heroku 与 modelscope 共用 `quirks/flat_text.rs`，friendliai 有自己的钩子，测试并入 `infra_providers/p5_c1.rs`。批 2 已实现 nadir、oobabooga（纯配置，E-P5T30-5 至 E-P5T30-8，live 登记 §57）、sambanova（共用 `flat_text`）、deepinfra（`quirks/deepinfra.rs`）。oobabooga 加入校验器本地内置名单等用户裁定。批 3a 已实现 moonshot（`quirks/moonshot.rs`，E-P5T30-9、E-P5T30-10，live 登记 §58），推理模型的温度丢弃与 `reasoning_content` 补写需要钩子读目录能力，等用户裁定。批 3b 已实现 zai 与 bigmodel（`quirks/zai.rs`，E-P5T30-11、E-P5T30-12，live 登记 §59），bigmodel 的 thinking 改写与 messages、responses 端点未做。批 3c 已实现 ovhcloud（`quirks/ovhcloud.rs`，E-P5T30-13，live 登记 §60），Task 30 的 13 个中 moonshot、bigmodel 的目录标志部分仍等引擎增量（E-P5E-7 草案）。

批内：amazon_nova、compactifai、friendliai、heroku、modelscope、nadir、oobabooga、sambanova、deepinfra、ovhcloud、moonshot、zai、bigmodel（zai 子类）。

- [x] **Step 1: 核对并写失败测试**：BT-D 通用用例（`d1`），钩子用例 `amazon_nova_quirk_transform_response_override`、`compactifai_quirk_transform_response_override`、`nadir_quirk_transform_response_override`、`oobabooga_quirk_transform_response_override`、`friendliai_quirk_message_conversion`、`heroku_quirk_message_conversion`、`modelscope_quirk_message_conversion`、`sambanova_quirk_message_conversion`、`deepinfra_quirk_tool_message_content_conversion`、`ovhcloud_quirk_custom_stream_parser`、`moonshot_quirk_required_tool_choice_injects_a_message`、`moonshot_quirk_reasoning_content_backfill`、`zai_quirk_json_schema_unsupported_rewrites_the_prompt`、`zai_quirk_cache_control_stripped`、`bigmodel_inherits_the_zai_hook`，另加 `amazon_nova_own_cost_calculation_is_not_used_for_settlement`（Nova API 的自有成本计算不参与结算，OD-15）。
- [x] **Step 2: CP 红灯。**
- [x] **Step 3: 写 spec 与 13 个钩子（bigmodel 共享 zai 的模块），注册，台账更新。**
- [x] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite p5_d1 infra_postgres::catalog`，期望 PASS。
- [x] **Step 5: 提交** `feat(compat): add the d1 quirk providers with message and response rewrites`。

### Task 31: D2 自托管与按模型拼 URL 批（9 个，SSRF 面）

**状态（批 31a 已实现 docker_model_runner、lemonade、hosted_vllm 与别名 vllm，E-P5T31-1 至 E-P5T31-3，已回写设计 §7.4.2，live 登记 §62）**：lemonade 是纯配置 spec（参考钩子只有模型列表与探测），hosted_vllm 钩子在 `quirks/hosted_vllm.rs`，测试并入 `infra_providers/p5_c1.rs`。其余 5 个（baseten、clarifai、huggingface、ragflow、litellm_proxy，按模型拼 URL 与 SSRF 用例）未做。

**状态补充（批 31b 已实现 baseten、huggingface、ragflow、litellm_proxy，E-P5T31-4 至 E-P5T31-6，已回写设计 §7.4.2，live 登记 §63）**：四个都是纯配置 spec（`mode = spec`），没有按模型拼 URL 的 `resolve_url` 钩子：专用地址一律是管理员写的 deployment 基址，客户端与模型名不参与。clarifai 厂商页抓取失败，未实现，台账行保持 not_started。litellm_proxy 不放行私网，等用户裁定。


批内：docker_model_runner、lemonade、hosted_vllm、vllm（仅 HTTP 部分按 hosted_vllm，进程内推理不适用，§7.3.6）、baseten、clarifai、huggingface、ragflow、litellm_proxy。本批每个 provider 的 URL 都受租户可控输入影响，是 Review Focus 第 1 条的主要承载批。

- [x] **Step 1: 核对并写失败测试**：BT-D 通用用例（`d2`），钩子用例 `docker_model_runner_quirk_engine_path_and_message_conversion`、`lemonade_quirk_model_listing_and_context_window_probe`、`hosted_vllm_quirk_file_to_video_url_and_custom_tool_conversion`、`baseten_quirk_dedicated_url_per_model_via_resolve_url`、`clarifai_quirk_model_url_converted_to_the_openai_endpoint`、`huggingface_quirk_router_url_per_model_and_tgi`、`ragflow_quirk_model_resolves_chat_or_agent_id`、`litellm_proxy_quirk_upstream_is_another_gateway`，安全用例 `huggingface_model_as_url_is_refused`（`model` 为 URL 时拒绝，改坏版本：拼进 URL 必须失败，§8.4.1）、`baseten_dedicated_url_goes_through_url_policy`（`resolve_url` 的结果仍经 `UrlPolicy` 与凭证 origin 绑定）、`clarifai_model_url_is_not_followed_across_origins`、`local_specs_allow_private_network_only_with_admin_allowance`（docker_model_runner、lemonade、hosted_vllm 为内置本地类，改坏版本：放行全部私网必须失败）、`vllm_in_process_inference_is_marked_not_applicable_in_the_ledger`、`litellm_proxy_forwards_no_client_credentials_to_the_upstream_gateway`、`lemonade_context_window_probe_result_is_bounded`。
- [x] **Step 2: CP 红灯。**
- [x] **Step 3: 写 spec 与 9 个钩子（vllm 无独立钩子，共享 hosted_vllm 并只声明 `model_listing`），注册，台账更新（vllm 行 `status = "n/a"` 的部分写入 `note`）。**
- [x] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite p5_d2 infra_postgres::catalog`，期望 PASS。
- [x] **Step 5: 提交** `feat(compat): add the d2 self-hosted and per-model url providers`。

### Task 32: D3 聚合网关与上游报价批（11 个）

批内：cometapi、edenai、openrouter、opencode_go、sail、perplexity、vercel_ai_gateway、nvidia_nim、codestral、text-completion-codestral（变体 codestral，FIM）、cloudflare。perplexity 的 `search` 经 Task 17 的端口（实现放本任务，端口调用归 P9），`dec`、`extr` 归 P9。

**状态（2026-12-04 按 `tests/test_suite/fixtures/provider_ledger.toml` 核对；2026-11-21 的原段只记了 openrouter、vercel_ai_gateway、cloudflare，已被后续批次取代，批次一的设计回写仍是 E-P5T32-1 至 E-P5T32-3，live 登记 §64）**：本任务 11 行里 10 行为 `implemented`，全部是 compat 纯配置 spec：openrouter、vercel_ai_gateway、cloudflare、cometapi、edenai、sail、nvidia_nim、codestral（spec，`specs/codestral.toml`）、text-completion-codestral（`spec_quirks`，FIM 在 `codestral_fim.rs`）、perplexity（`spec_quirks`，`decisions_hosted_providers.rs`）；cometapi、edenai、sail、nvidia_nim、perplexity 的用例在 `infra_providers/p5_c1.rs`。只剩 opencode_go 为 `not_implemented`（逐模型选端点需要引擎支持，等用户裁定，台账理由原文）。原段"文档站抓取失败""鉴权头未核实""FIM 响应形状未核实""Sonar 已停服"等未实现理由，已由后续批次的证据取代，不再成立。 **[收尾核对 2026-12-05]** 台账现在本任务全部行为 `implemented`（含 opencode_go：`specs/opencode_go.toml`，用例 `infra_providers::opencode_go`），上文仍记 `not_implemented` 的行作废。


- [x] **Step 1: 核对并写失败测试**：BT-D 通用用例（`d3`），钩子用例 `cometapi_quirk_cache_control_stripped_and_custom_stream_parse`、`edenai_quirk_upstream_quote_header_is_recorded_not_settled`、`openrouter_quirk_cache_control_moved_into_content`、`openrouter_quirk_provider_routing_params_are_passed_only_when_in_the_support_table`、`opencode_go_quirk_endpoint_selected_per_model`、`sail_quirk_extra_body_rewrite`、`perplexity_quirk_citations_to_annotations`、`perplexity_search_billing_fields_map_to_server_tool_calls`、`vercel_ai_gateway_quirk_model_listing`、`nvidia_nim_quirk_per_model_param_table`、`codestral_quirk_fim_completion`、`cloudflare_quirk_account_level_base_url_goes_through_url_policy`，计费用例 `upstream_quoted_costs_never_change_the_settled_amount`（edenai 头、openrouter usage 费用字段、opencode_go 上游报价，OD-15，改坏版本：采信上游报价必须失败）。
- [x] **Step 2: CP 红灯。**
- [x] **Step 3: 写 spec 与钩子，注册，台账更新。**
- [x] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite p5_d3 infra_postgres::catalog`，期望 PASS。
- [x] **Step 5: 提交** `feat(compat): add the d3 gateway and aggregator providers`。

### Task 33: D4 区域云、思考参数与 OAuth 凭证批（拆为 33a、33b、33c）

批内 11 个 provider 不变（附录 B 的任务栏以主任务 Task 33 为准）。D 批 provider 的**非 chat 端点**（A.1 原生端点列里的 img、imgedit、rerank、tts、stt、video、files、rt）此前没有落点：D 批只写 chat 钩子，且不得修改 `spec.rs`、`validate.rs`、`adapter.rs`。现安排 33b、33c 作为 D 批全部非 chat 端点的落点：Step 1 逐端点核对线格式，OpenAI 形的写成 spec 的 `[services.*]`（Task 9b、9c 的通用实现），非 OpenAI 形的写成 `native_services/<p>_<service>.rs` 的 `ServiceImpl`（`native_services/mod.rs` 由 Task 19a 创建，之后加注册行）。

#### Task 33a: D4 chat 钩子与 OAuth 凭证（dashscope、qwen_ai_platform、qwencloud、minimax、tencent、volcengine、manus、meta、chatgpt、github_copilot、databricks）

**状态回写 [用户裁定 2026-12-04：ruling 28，违背建议实现]**：chatgpt、github_copilot 已实现，每用户 device flow 连接（`/me/provider-connections`，token 与 provider、token 端点 host 绑定加密），端点固定到官方 origin（ChatGPT `auth.openai.com`；GitHub `github.com` 或 `oauth.github_enterprise_hosts` 中的 `<name>.ghe.com`，Copilot token 只从 api.github.com 换取），flow 按 provider 选择，绑定不符即要求重连、不发送 token。manus 已实现（原生 responses 适配器 `infra-providers-native::manus`，按次计价 `input_cost_per_task`，目录无价准入在所有 scope 下拒绝，usage 不默认为 0）；manus files 未做（保留 Task 33b）。用例过滤：`personal_connection_specs`、`personal_origins`、`provider_connections`、`manus`、`p5_service_units`。

依赖 Task 14、16。

- [x] **Step 1: 核对并写失败测试**：BT-D 通用用例（`d4`），钩子用例 `dashscope_quirk_intl_and_cn_base_urls_and_async_task_header`、`dashscope_variants_share_the_hook_with_distinct_base_urls`、`minimax_quirk_intl_and_cn_base_urls_and_cache_control_stripped`、`tencent_quirk_thinking_payload_converted_per_model`、`volcengine_quirk_thinking_parameter_mapping`、`manus_quirk_agent_responses`、`meta_quirk_realtime_session`、`chatgpt_quirk_responses_only_provider_bridges_chat`、`github_copilot_quirk_initiator_and_vision_headers`、`github_copilot_quirk_anthropic_native_usage_normalisation`、`databricks_quirk_anthropic_thinking_json_mode_to_tool_and_cache_control_moved`，凭证用例 `chatgpt_and_github_copilot_use_the_oauth_device_token_source`、`github_copilot_uses_the_copilot_token_exchange`、`databricks_uses_the_databricks_oauth_kind`、`oauth_providers_refuse_api_key_payloads_of_the_wrong_kind`。live：`e2e::p5_d4_live::*`（chatgpt、github_copilot、databricks 为 T3，其余 T1）。
- [x] **Step 2: CP 红灯。** - [ ] **Step 3: 写 spec 与钩子，注册，台账更新。** - [ ] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite p5_d4 infra_postgres::catalog`，期望 PASS。
- [x] **Step 5: 提交** `feat(compat): add the d4 regional cloud and oauth providers`。

#### Task 33b: D 批 Call 形态非 chat 服务

**Files:** Modify D 批各 spec（加 `[services.*]`）；Create `crates/infra-providers-compat/src/native_services/{dashscope_*.rs, edenai_*.rs, minimax_tts.rs, tencent_images.rs, cometapi_images.rs, modelscope_images.rs, openrouter_images.rs, nvidia_nim_rerank.rs, hosted_vllm_audio.rs, litellm_proxy_images.rs}`（仅 Step 1 判定为非 OpenAI 形的端点才建文件）；Test `p5_d_services.rs`。
**Interfaces:** Consumes Task 9、9b、9c、19a。Produces 端点：dashscope 与 qwen_ai_platform、qwencloud 的 rerank、img、imgedit、tts，edenai 的 img、stt、tts，minimax 的 tts，tencent 的 img、imgedit，cometapi、modelscope 的 img，openrouter 的 img、imgedit，deepinfra、huggingface、nvidia_nim、hosted_vllm 的 rerank，ovhcloud 与 hosted_vllm 的 stt，hosted_vllm 与 litellm_proxy 的 imgedit 与 img。

- [ ] **Step 1: 核对并写失败测试**：逐端点判定 OpenAI 形或非 OpenAI 形并写入台账 `note`，用例 `d_services_every_declared_endpoint_has_a_spec_service_or_a_native_impl`（缺落点必须失败）、`d_services_requests_match_declared_paths_and_auth`（`FaultProxy` 捕获）、`d_services_hard_budget_without_evidence_is_unboundable`、`dashscope_async_task_header_is_declared_static`、`d_services_urls_go_through_url_policy`。live：`e2e::p5_d_services_live::*`。
- [ ] **Step 2: CP 红灯。** - [ ] **Step 3: 实现并注册。** - [ ] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite p5_d_services infra_postgres::catalog`（`p5_d_services` 模块不存在，本任务用例在 `infra_providers::vendor_media_services` 与 `infra_providers::rerank_services`）[closure-docs 2026-12-06，复审 2026-12-06c T15]，期望 PASS。
- [ ] **Step 5: 提交** `feat(compat): add call-shape services for the quirk providers`。

#### Task 33c: D 批资源、作业与实时服务

**Files:** Create `native_services/{dashscope_video.rs, minimax_video.rs, volcengine_video.rs, qwen_video.rs, edenai_video.rs, hosted_vllm_video.rs, hosted_vllm_files.rs, manus_files.rs, meta_realtime.rs}`（仅判定为非 OpenAI 形的建文件，其余用 Task 10 的 `[services.video]` 与 `[services.files]`）；Test `p5_d_resources.rs`。
**Interfaces:** Consumes Task 10、19a，P4 Task 4 的 `VideoProvider`、`FilesProvider`、`RealtimeProvider`，Task 19 的 `failed_job_billing`。

- [ ] **Step 1: 核对并写失败测试**：`d_resources_every_declared_endpoint_has_a_spec_service_or_a_native_impl`、`video_failed_billing_follows_the_deployment_declaration`、`files_upload_and_download_stream_without_buffering`、`meta_realtime_turn_usage_is_read_per_turn`、`job_refs_and_resource_ids_never_appear_in_debug_or_logs`。live：`e2e::p5_d_resources_live::*`。
- [ ] **Step 2: CP 红灯。** - [ ] **Step 3: 实现并注册。** - [ ] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite p5_d_resources infra_postgres::catalog`（`p5_d_resources` 模块不存在，本任务用例在 `infra_providers::video_tasks`）[closure-docs 2026-12-06，复审 2026-12-06c T15]，期望 PASS。
- [ ] **Step 5: 提交** `feat(compat): add job, resource and realtime services for the quirk providers`。

---

## Part E：原生协议家族（15 行，2 批）

家族规则：线协议不是 OpenAI 形，完整协议适配器，规则与 BT-N 一致。prompt 渲染类适配器按 §7.5.1 R2 用 deployment 的 `prompt_template`（`DeploymentParams.prompt_template`）实现 chat，能力声明"chat：不支持 tools"，不算桥接。

### Task 34: E1 prompt 渲染与 REST 批（7 个）

**状态（2026-11-21，E-P5T34-1 至 E-P5T34-5，已回写设计）**：已实现 petals、replicate、triton（只 text completion 的 generate）、nlp_cloud、predibase（后两者按第三方证据）与 bytez（改为 compat 纯配置 spec，鉴权为原始密钥，见设计回写①）。scaledown 的 chat 不实现：厂商只文档了 `/compress/raw/`，没有 chat 端点，压缩留给 P8。[用户裁定 2026-12-04：按 Python 参考做原生适配器，覆盖本句] scaledown 已由 `crates/infra-providers-native/src/scaledown.rs` 实现（chat 按模型名映射到五个原生操作，每模型参数白名单，extract schema 上限，input token 价与显式 0.0 output 价，不提供流式），测试在 `tests/test_suite/suite/infra_providers/scaledown.rs`，设计 E-P5T34 回写②同步。triton 的 `infer` 与 embeddings 不实现（后端参数名与张量名没有文档）。与计划的偏差：文件是 `src/{prompt.rs, rest.rs, petals.rs, replicate.rs, triton.rs, nlp_cloud.rs, predibase.rs}`（`bytez.rs` 改为 `specs/bytez.toml`，`scaledown.rs` 不建），测试在 `p5_e1.rs`（bytez 在 `p5_c1.rs`），`petals_library_mode_is_not_applicable` 不写（库模式没有代码路径，台账 `note` 对 compat 与 native 行必须为空，所以只在设计 A.1 行记为不适用）。

**Files:**
- Create: `crates/infra-providers-native/src/{bytez.rs, nlp_cloud.rs, petals.rs, predibase.rs, replicate.rs, scaledown.rs, triton.rs}`
- Modify: `crates/infra-providers-native/src/lib.rs`（`pub mod` 与 `all(deps)` 装配）
- Test: `tests/test_suite/suite/infra_providers/p5_e1.rs`

**Interfaces:**
- Consumes：Task 8 的 `native::all` 装配入口，`CompletionProvider`、`ChatProvider`、`EmbeddingsProvider`，`DeploymentParams.prompt_template`，`infra-providers-core` 的传输与帧。
- Produces：bytez（chat，`Key` 鉴权），nlp_cloud（chat 经 prompt 渲染，`Token`），petals（tc 与 chat，prompt 渲染，仅 HTTP api_base 模式，进程内库模式不适用，§7.3.6），predibase（chat 经 prompt 渲染，tc），replicate（chat 经 prompt 渲染，tc，预测式 API 的创建与轮询在同一次调用内完成并受 `total_non_stream` 约束），scaledown（chat，`x-api-key`），triton（tc 的 generate 与 infer，emb）。

- [x] **Step 1: 核对并写失败测试**：BT-N 通用用例（`e1`），另加 `prompt_template_renders_roles_deterministically`、`chat_without_a_prompt_template_is_refused_for_prompt_rendering_adapters`、`rendering_adapters_declare_no_tool_support`、`replicate_prediction_poll_is_bounded_by_the_request_budget`（改坏版本：无界轮询必须失败）、`replicate_prediction_url_from_the_response_goes_through_url_policy`（响应里的 `urls.get` 不得指向内网）、`triton_embeddings_respect_max_batch`、`petals_library_mode_is_not_applicable`。live：`e2e::p5_e1_live::*`（petals、triton 为 T0，其余 T1）。
- [x] **Step 2: CP 红灯。**
- [x] **Step 3: 实现与装配，台账更新（petals 的库模式写入 `note`）。**
- [x] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite p5_e1`，期望 PASS。
- [x] **Step 5: 提交** `feat(native): add the e1 prompt-rendering and rest providers`。

### Task 35: E2 双协议、OAuth 与变体批（8 个）

**状态（2026-12-04 按台账与代码核对，取代 2026-11-21 的原段；设计回写仍是 E-P5T35-1 至 E-P5T35-3）**：本任务 8 行里 7 行为 `implemented`。snowflake 只实现 OpenAI 形 chat（compat 纯配置 spec `specs/snowflake.toml`，测试在 `p5_c1.rs`，没有 `snowflake.rs`）（[实现期回写 2026-12-04，按 Python 参考] 现为 chat、Anthropic 形 messages 与 embeddings：spec 改为 `compat_quirks`，钩子 `crates/infra-providers-compat/src/quirks/snowflake.rs`，embeddings 走 `/api/v2/cortex/inference:embed`，用例 `p5_c1.rs` 的 `snowflake_embeddings_*`，设计 E-P5T35 回写①同步），gigachat 与 sap 已有原生适配器（`gigachat.rs`、`sap.rs`，用例在 `infra_providers/p5_e1.rs`，令牌在 `infra_cloud_auth/p5_token_providers.rs`，live 在 `e2e/p5_token_live.rs`）。变体行已由 Task 13 的别名表落地：`app::providers::aliases::builtin_aliases` 声明 openai 的 `aiohttp_openai`、`text-completion-openai`，cohere 的 `cohere_chat`，ollama 的 `ollama_chat`，`server/src/providers.rs` 装配进 `AliasTable`（用例 `app::providers::p5_ledger::implemented_native_rows_are_exactly_the_adapters_the_crates_register`、`infra_providers::p5_assembly::every_declared_alias_resolves_to_the_adapter_it_stands_for`）。**仍未关闭**：① `anthropic_text` 为 `not_implemented`：目录没有给 claude-2 或 claude-instant-1 文本模型定价，每次调用都会在准入被拒，路由不可达，价格来源出现之前不实现（台账理由原文）；② snowflake 的 Anthropic 形 `/messages` 与 embeddings 没有被别名表关闭，别名表只解决变体行的路由，这两项缺的是官方证据（Cortex 页没有 `/messages` 的用量字段名，embeddings 只有 SQL 函数 `AI_EMBED` 而没有 REST 端点，见 `specs/snowflake.toml` 头注释与设计 §7.3.8 A.1 snowflake 行），需要证据后再做。 **[收尾核对 2026-12-05]** 唯一未实现行是 anthropic_text，按用户裁定 2026-12-04 第 15、29 条不实现（附录 A.1 记不适用并带标记）。

**Files:**
- Create: `crates/infra-providers-native/src/{snowflake.rs, gigachat.rs, sap.rs}`
- Modify: `crates/infra-providers-native/src/lib.rs`
- Test: `tests/test_suite/suite/infra_providers/p5_e2.rs`

**Interfaces:**
- Consumes：Task 13 的别名与变体解析，Task 14 的 `ClientCredentialsAuth`，P3 的 openai、anthropic、cohere、ollama 适配器（变体的父适配器）。
- Produces：snowflake（OpenAI 形与 Anthropic 形双协议，PAT 或 JWT 加 `X-Snowflake-Authorization-Token-Type`，emb），gigachat（`oauth_client_credentials` 的 Sber NGW 令牌，chat、emb、图片上传 files），sap（AI Core 服务密钥的 client credentials，chat、emb，编排协议）。变体只做路由验收：`aiohttp_openai`（别名 openai）、`anthropic_text`（`/v1/complete` 协议）、`cohere_chat`（cohere 的 chat 协议）、`ollama_chat`（ollama 的 `/api/chat`）、`text-completion-openai`（openai 的 tc，chat 经适配器内 prompt 渲染）。

- [x] **Step 1: 核对并写失败测试**：BT-N 通用用例（`e2`），另加 `snowflake_selects_the_wire_format_by_model_and_declares_both`、`snowflake_token_type_header_matches_the_credential`、`gigachat_token_is_a_bearer_from_client_credentials`、`sap_service_key_never_reaches_logs`、`variant_rows_route_to_their_parent_adapter_protocol`（五个变体各一例，改坏版本：变体注册为第二个适配器必须失败）。live：`e2e::p5_e2_live::*`（snowflake T2，gigachat 与 sap T3）。
- [x] **Step 2: CP 红灯。**
- [x] **Step 3: 实现与装配，台账更新。**
- [x] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite p5_e2`，期望 PASS。
- [x] **Step 5: 提交** `feat(native): add snowflake, gigachat, sap and the native variant routes`。

---

## Part F：云鉴权家族（14 行，2 批）

家族规则：需要 SigV4、GCP OAuth、Azure AD、OCI 签名、IBM IAM 令牌交换、GDCH 服务账号中任一种，适配器加 `infra-cloud-auth` 凭证链（§7.3.2）。适配器只读取已解析的凭证，凭证由 Task 8 的 `TokenSources` 提供。

### Task 36: F1 AWS 与 Azure 批（8 个）

**状态（2026-11-21，已回写设计"Task 36 至 43"段）**：只实现 bedrock_mantle 的 Bearer chat（compat 纯配置 spec，设计 A.1 与台账随之改动）。azure_speech（SSML 的 XML 体）、azure_ai/doc-intelligence（异步作业形态）、azure_text 与 sagemaker_chat、sagemaker_nova（变体，别名无装配）、sagemaker（调用体由容器决定，无证据）、azure_ai/agents（归 P9）不实现。 **[收尾核对 2026-12-05]** 本段列为不实现的各行后来都已实现（台账 `implemented`：azure_speech、azure_ai/doc-intelligence、azure_text、sagemaker、sagemaker_chat、sagemaker_nova、azure_ai/agents），以台账为准。

**[实现期回写 2026-12-04，用户裁定 2026-12-04：裁定 28 要求实现 azure_ai/agents]**：本批（agent-platforms lane）未完成 azure_ai/agents，台账行仍为 `not_implemented`。参考（`litellm/llms/azure_ai/agents/`）是 threads、messages、runs 的轮询流程，Azure AD token 的 scope 是 `https://ai.azure.com/.default`，而 `AzureAdSource` 现在只取 Cognitive Services scope，需要按 provider 选 scope 的令牌源改动；计费按 `agent_chat`（不报 token，按次）。

**[实现期回写 2026-12-04，按 Python 参考，用户裁定 2026-12-04：裁定 28，azure_ai/agents 已实现]**：取代上一段。`crates/infra-providers-azure-ai/src/agents.rs` 的 `AzureAiAgentsAdapter`（provider id `azure_ai_agents`，`builtin_aliases` 别名 `azure_ai/agents`）按参考走 threads → messages（user 与 system 消息）→ runs → 每秒轮询一次、最多 60 次 → messages 列表的流程，每次调用带 `api-version`（默认 `2025-05-01`，部署参数 `api_version`），每次新建线程，客户端 `thread_id`/`assistant_id`/`agent_id`/`instructions` 按 `unsupported_params` 拒绝或丢弃。令牌源改动：`litellm_infra_providers_azure_ai::ad_scope(provider)` 只对 `azure_ai_agents` 返回 `https://ai.azure.com/.default`，`azure`/`azure_ai` 保持 Cognitive Services scope；`azure::ad_credentials(auth, scope)` 带 scope 参数，`AzureAdSource` 放行三者。AD token 只发往 https 的 Azure AI 主机，组织部署从不借用主机身份；计费按 `agent_chat`（不报 token，按次，缺按次价格时 `price_required` 在任何 scope 下拒绝）。台账行改为 implemented（live 例外待凭证）。用例：`tests/test_suite/suite/infra_providers/azure_ai_agents.rs`；过滤 `cargo test --release --test test_suite azure_ai_agents`。

**Files:**
- Create: `crates/infra-providers-aws/src/{bedrock_mantle.rs, sagemaker.rs}`、`crates/infra-providers-azure-ai/src/{agents.rs, doc_intelligence.rs}`、`crates/infra-providers-openai/src/{azure_speech.rs, azure_text.rs}`
- Modify: 各 crate `lib.rs`
- Test: `tests/test_suite/suite/infra_providers/p5_f1.rs`

**Interfaces:**
- Consumes：`AwsAuth::sign`、`AzureAuth::token`、P3 Task 36 的 SigV4 与 Task 34 的 `azure.rs`，参考实现 `litellm-rust/crates/llms/src/{bedrock_mantle,azure_ai}`。
- Produces：bedrock_mantle（chat、msg Claude、resp，SigV4 或 Bearer，`pt` 归 P4），sagemaker（chat 的 TGI messages 形、tc、emb 含 cohere 与 openai 形，SigV4，端点名来自 deployment）及变体 sagemaker_chat、sagemaker_nova，azure_ai/agents（resp，Azure AD，agent 协议归 P9），azure_ai/doc-intelligence（ocr，api-key），azure_speech（tts AVA，`Ocp-Apim-Subscription-Key`，区域主机由 region 参数派生，`pt` 归 P4），azure_text（azure 的 tc 变体与 containers）。

- [x] **Step 1: 核对并写失败测试**：BT-N 通用用例（`f1`），另加 `sagemaker_eventstream_frame_size_is_capped`、`sagemaker_endpoint_name_is_validated_and_url_is_derived_from_region`（改坏版本：端点名含 `/` 或 `..` 必须被拒）、`azure_speech_host_is_derived_from_a_validated_region_only`（SSRF，非法 region 失败）、`sagemaker_variants_route_to_the_sagemaker_adapter`、`bedrock_mantle_accepts_sigv4_or_bearer_by_credential_kind`、`doc_intelligence_ocr_bills_pages_processed`、`azure_text_containers_build_requests_on_the_azure_wire`、`azure_ai_agents_responses_use_azure_ad_tokens`。live：`e2e::p5_f1_live::*`（T2）。
- [x] **Step 2: CP 红灯。**
- [x] **Step 3: 实现与装配，台账更新。**
- [x] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite p5_f1`，期望 PASS。
- [x] **Step 5: 提交** `feat(cloud): add the f1 aws and azure provider rows`。

### Task 37: F2 Google、OCI 与 IBM 批（6 个）

**状态（2026-11-21，已回写设计"Task 36 至 43"段）**：未实现。oci 与 watsonx 记为推迟（原生适配器，部分证据未确认，oci 需要 HTTP 签名适配器，watsonx 的 IAM 交换未确认），gdc、vertex_ai/agent_engine、vertex_ai_beta 不实现。 **[收尾核对 2026-12-05]** oci、watsonx、gdc、vertex_ai/agent_engine、vertex_ai_beta 后来都已实现（台账 `implemented`；agent_engine 在 `infra-providers-google/src/agent_engine.rs`），本段作废。

**[实现期回写 2026-12-04，用户裁定 2026-12-04：裁定 28 要求实现 vertex_ai/agent_engine]**：本批（agent-platforms lane）未完成 vertex_ai/agent_engine，台账行仍为 `not_implemented`。参考（`litellm/llms/vertex_ai/agent_engine/`）是 `POST {regional}/v1beta1/projects/{p}/locations/{l}/reasoningEngines/{id}:streamQuery`、换行分隔 JSON 应答（`content.parts[].text`、`usage_metadata`），需要新 provider id 在 `GcpSource` 放行并复用 Vertex 的 token 主机钉定与组织部署无宿主身份规则；计费按 `agent_chat`（可能报 token）。

**[实现期回写 2026-12-04，按 Python 参考，用户裁定 2026-12-04：裁定 28，vertex_ai/agent_engine 已实现]**：取代上一段。`crates/infra-providers-google/src/agent_engine.rs` 的 `AgentEngineAdapter`（provider id `vertex_ai_agent_engine`，别名 `vertex_ai/agent_engine`）包一个 `VertexAdapter`：先 `pinned` 钉定 Google 端点，engine id 只允许字母、数字、`-`、`_`，`POST .../reasoningEngines/{engine}:streamQuery`，体 `{"class_method":"stream_query","input":{"message","user_id":"litellm-user-<ulid>"}}`，不发 `session_id`；换行分隔 JSON 取最后一个有文本的事件（`content.parts[].text`，否则 `state_delta` 字符串），`error` 事件即失败，非 JSON 行为 malformed，`usage_metadata` 求和（含 thoughts）。`GcpSource` 放行该 provider，主机身份经该 provider 的 `host_credentials` 取得，组织部署从不借用。计费按 `agent_chat`（`TokenReports::Sometimes`：按次价格必需，token 价格必需，价格齐全时只在硬预算下拒绝）。台账行改为 implemented（live 例外待凭证）。用例：`tests/test_suite/suite/infra_providers/google/agent_engine.rs`；过滤 `cargo test --release --test test_suite agent_engine`。

**Files:**
- Create: `crates/infra-providers-google/src/{gdc.rs, agent_engine.rs}`、`crates/infra-providers-native/src/{oci.rs, watsonx.rs}`
- Modify: 各 crate `lib.rs`
- Test: `tests/test_suite/suite/infra_providers/p5_f2.rs`

**Interfaces:**
- Consumes：Task 14 的 `GdchAuth`、`IbmIamAuth`，Task 15 的 `OciAuth` 与 `ResolvedCredentials::OciSignature`，P3 Task 37 的 vertex 适配器（`vertex_ai_beta` 的父），`GcpAuth::token`。
- Produces：gdc（chat，GDCH 服务账号 JSON 加 audience），vertex_ai/agent_engine（chat SSE，GCP OAuth，agent 归 P9），vertex_ai_beta（vertex_ai 的变体：chat、gc、int，路由验收），oci（chat 的 generic 与 cohere 两种 schema，emb，区域端点经 `UrlPolicy`），watsonx（chat、tc、emb、rerank、stt，IBM IAM，`pt`、`a2a` 归 P4、P9）及变体 watsonx_text。

- [x] **Step 1: 核对并写失败测试**：BT-N 通用用例（`f2`），另加 `oci_selects_generic_or_cohere_schema_by_model`、`oci_regional_endpoint_goes_through_url_policy`、`watsonx_project_and_space_ids_come_from_deployment_params`、`watsonx_iam_token_exchange_endpoint_is_fixed`、`gdc_audience_is_part_of_the_token_cache_key`、`vertex_ai_beta_routes_to_the_vertex_adapter`。live：`e2e::p5_f2_live::*`（T2）。
- [x] **Step 2: CP 红灯。**
- [x] **Step 3: 实现与装配，台账更新。**
- [x] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite p5_f2`，期望 PASS。
- [x] **Step 5: 提交** `feat(cloud): add the f2 google, oci and ibm provider rows`。

---

## Part G：媒体与工具类家族（59 行中 48 行入本阶段，6 批）

家族规则：主要端点不是对话类（图像、音频、视频、OCR、embedding 与 rerank 专用、search、vector store、agent 平台），按端点形态进入 P4 的 Call、Resource、AsyncJob 端口与本阶段的 `SearchProvider`（§7.3.2）。本家族 59 行中 11 行由其他阶段承接，不在本阶段实现：decisions 6 行（bespoke、eu_jev、laya、nace、typesafe、strands_decider，P4 OD-3 把 Decisions 整体移到 P9）、sandbox 2 行（opensandbox、e2b，P7 的 sandbox-runner）、cursor（P4 OD-2 待设计方补写）、pydantic_ai_agents（A2A registry，P9）、transcribe（P4 Task 25 的 passthrough 用量解析）。这些行在台账中是 `deferred`，`deferred_to` 写明承接阶段，OD-3 请设计方确认。

### Task 38: G1 embedding、rerank、OCR 与图像批（10 个，创建 `infra-providers-media`）

**状态（2026-12-04 按台账核对，取代 2026-11-21 的原段）**：本任务 10 行均为 `implemented`：compat 纯配置 spec 的 jina_ai、voyage、aiml、recraft、stability、black_forest_labs、topaz、infinity（用例在 `p5_c1.rs`、`p5_s1.rs`，recraft 另在 `p5_services_media.rs`），原生 `reducto`（`infra-providers-native/src/reducto.rs`，用例 `infra_providers/reducto.rs`），以及 aws_textract（`infra-providers-aws/src/textract.rs`，SigV4，用例 `infra_providers/bedrock/p5_aws_services.rs`）。2026-11-21 原段所说"线形态引擎不能表达""需要 SigV4""infinity 文档不可读""需要原生映射"的理由已由后续批次取代，不再成立。

**Files:**
- Create: `crates/infra-providers-media/{Cargo.toml, src/{lib.rs, jina_ai.rs, voyage.rs, infinity.rs, reducto.rs, recraft.rs, stability.rs, black_forest_labs.rs, topaz.rs, aiml.rs}}`、`crates/infra-providers-aws/src/textract.rs`、`crates/infra-providers-compat/specs/aiml.toml`（aiml 的 chat 用 spec，图像用 media 适配器）
- Modify: 根 `Cargo.toml`（members 与 workspace 依赖）、`crates/infra-providers-aws/src/lib.rs`
- Test: `tests/test_suite/suite/infra_providers/p5_g1.rs`

**Interfaces:**
- Consumes：Task 8 的装配入口（`infra_providers_media::all(deps)`），P4 Task 4 的 `EmbeddingsProvider`（P3）、`RerankProvider`、`OcrProvider`、`ImagesProvider`，Task 2 的服务单位，参考实现 `litellm-rust/crates/llms/src/{aws_textract,reducto}`。
- Produces：jina_ai、voyage（含 contextual 与 multimodal embedding）、infinity 的 emb 与 rerank，reducto 与 aws_textract 的 ocr，aiml、recraft、stability、black_forest_labs 的 img 与 imgedit，topaz 的 imgvar 与 model_info。black_forest_labs 的异步出图在一次调用内轮询到完成，轮询受请求预算约束，结果 URL 经 `UrlPolicy`。

- [x] **Step 1: 核对并写失败测试**：BT-M 通用用例（`g1`），另加 `rerank_billed_units_not_double_counted`（沿用 Task 9）、`voyage_multimodal_image_input_makes_the_bound_unbounded`（矩阵 `image_input = unbounded`）、`reducto_document_url_goes_through_url_policy`、`textract_ocr_bills_pages_processed`、`textract_host_is_derived_from_a_validated_region_only`、`black_forest_labs_poll_is_bounded_and_result_url_goes_through_url_policy`、`image_response_base64_size_is_capped`、`topaz_variation_input_bounds_per_size`、`infinity_optional_bearer_is_not_required`、`aiml_chat_spec_validates_and_image_uses_the_media_adapter`。live：`e2e::p5_g1_live::*`（infinity 为 T0，aws_textract 为 T2，其余 T1）。
- [x] **Step 2: CP 红灯。**
- [x] **Step 3: 创建 crate、实现与装配，台账更新。**
- [x] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite p5_g1`，`xtask deps` 单独运行，期望 PASS。
- [x] **Step 5: 提交** `feat(media): add the g1 embedding, rerank, ocr and image providers`。

### Task 39: G2 音频、视频与生成式媒体批（8 个）

**状态（2026-12-04 按台账核对，取代 2026-11-21 的原段；设计"Task 36 至 43"段仍是首批回写）**：本任务 8 行里 5 行为 `implemented`：compat spec 的 deepgram、elevenlabs、fal_ai、runwayml（用例在 `p5_c1.rs`、`p5_s1.rs`）与 aws_polly（`infra-providers-aws/src/polly.rs`，SigV4 与二进制音频，用例在 `infra_providers/bedrock/p5_aws_services.rs`）。仍为 `not_implemented` 的 3 行：soniox（REST 加 websocket，引擎之外）、assemblyai（转写 API 是引擎之外的异步作业，网关聊天文档里是裸 key）、nvidia_riva（没有可用的官方文档），理由取自台账原文。 **[收尾核对 2026-12-05]** soniox、assemblyai、nvidia_riva 后来都已实现（用户裁定 2026-12-04：nvidia_riva 引入 tonic 实现于 `infra-providers-media`，soniox 含 realtime），本任务现在 8 行全部 `implemented`。

**[实现期回写 2026-12-04，按 Python 参考，用户裁定 2026-12-04：按实现接受]**：soniox 的 stt 已按参考实现交付（`soniox.toml` 与原生服务 `soniox_transcription`，五步调用、有界上传、轮询、取结果与清理，见设计"P5 T33b 补齐"段）；soniox 的 realtime 与 nvidia_riva 仍未实现，原因与补实现所需依赖见设计同段。**[实现期回写 2026-12-04，DESIGN-GAP]** 2026-12-04 只写 lane 复核后仍未落代码：按秒计费的转写会话在现有会话引擎上无法做到"无价格拒绝"与可界定上界，且 `transcription_only` 只由 `intent` 查询参数决定，三处语义与关闭时补记口径待裁定，详见设计同段。（该缺口已由下述裁定解决。）**[用户裁定 2026-12-04：soniox realtime 按参考实现，会话计费修根因]**：soniox 的 realtime 已交付（`infra-providers-media::soniox_realtime`，`ProviderPorts::join` 接到 compat `soniox`，服务端注入 `SocketDialer`；用例在 `infra_providers::soniox_realtime`），同时修了会话计费：无价计量单位在任何作用域下准入拒绝（`price_required`）、仅转写窗口上界为秒数×秒价、soniox 会话形态由引擎固定为仅转写、网关侧结束的仅转写窗口按墙钟秒数结算（用例在 `domain::session` 与 `app::session::realtime`），见设计同段。

**[用户裁定 2026-12-04：nvidia_riva 引入 tonic 实现]**：nvidia_riva 已交付（`crates/infra-providers-media` 的 `riva.rs`、`audio.rs`、`connector.rs` 与 `build.rs`，Riva 的 ASR proto 放在 `proto/riva/proto`，假 gRPC 服务端用例在 `tests/test_suite/suite/infra_providers/nvidia_riva.rs`）：新依赖、连接器与出站 URL 策略、音频格式与计费口径见设计"P5 T33b 补齐"段的第 ⑤ 项；台账行为 `implemented`，live 登记待凭证。

**Files:**
- Create: `crates/infra-providers-media/src/{soniox.rs, deepgram.rs, nvidia_riva.rs, elevenlabs.rs, runwayml.rs, fal_ai.rs, assemblyai.rs}`、`crates/infra-providers-aws/src/polly.rs`、`crates/infra-providers-compat/specs/assemblyai.toml`
- Modify: 各 crate `lib.rs`
- Test: `tests/test_suite/suite/infra_providers/p5_g2.rs`

**Interfaces:**
- Consumes：Task 8、9、10，P4 的 `AudioProvider`、`RealtimeProvider`、`VideoProvider` 与 Task 19 的 `failed_job_billing`。
- Produces：soniox（stt、rt），deepgram（stt，`Token` 鉴权），nvidia_riva（stt，NVCF function id），elevenlabs（stt、tts，`xi-api-key`），aws_polly（tts，SigV4），runwayml（img、tts、video，静态头 `X-Runway-Version`），fal_ai（img 十余个模型族、imgedit、video、chat），assemblyai（chat 的 LLM gateway 用 spec，STT 透传归 P4）。

- [x] **Step 1: 核对并写失败测试**：BT-M 通用用例（`g2`），另加 `audio_upload_is_streamed_not_buffered`、`tts_response_is_streamed_and_first_byte_is_the_commit_point`、`runway_version_header_is_declared_static_not_secret`、`fal_ai_model_family_routes_by_prefix`、`video_failed_billing_follows_the_deployment_declaration`、`soniox_realtime_usage_is_read_per_turn`、`polly_host_is_derived_from_a_validated_region_only`、`nvidia_riva_function_id_never_reaches_logs`、`assemblyai_gateway_spec_validates`。live：`e2e::p5_g2_live::*`（aws_polly 为 T2，其余 T1）。
- [x] **Step 2: CP 红灯。**
- [x] **Step 3: 实现与装配，台账更新。**
- [x] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite p5_g2`，期望 PASS。
- [x] **Step 5: 提交** `feat(media): add the g2 audio, video and generative media providers`。

### Task 40: G3 agent 平台 chat 适配器批（6 个，创建 `infra-providers-agents`）

**状态（2026-11-21，已回写设计"Task 36 至 43"段）**：未实现。langgraph 与 langflow 响应与 SSE 事件未确认，microsoft_365_copilot 仅委托权限（沿用推迟），databricks_agent 无用量字段文档，agentcore 是 SigV4 与 MCP 工具调用，a2a 已于 2026-11-30 裁定并实现 chat（线上方法名 `message/send` 与 `message/stream`，`SendMessage` 只作网关 A2A 路由的入站别名）；桥接 `custom_llm_provider` 与 `model=a2a/<agent>` 入口仍待接（P9 Task 30 顺延项）。

**[实现期回写 2026-12-04，按 Python 参考，用户裁定 2026-12-04：裁定 28，agent 平台作为 chat provider 实现]**：langgraph、langflow、databricks_agent（`crates/infra-providers-agents/src/platforms.rs`，一个 `PlatformAdapter` 按 `Platform` 分派，`AgentDeps` 取代 `A2aDeps` 并带 `prices`）与 agentcore（`crates/infra-providers-aws/src/agentcore.rs`）已交付，台账四行为 `implemented`，live 登记待凭证；microsoft_365_copilot 归另一条 lane（agent-user-auth）。与本任务原计划的差异：① 上游不报用量时不再按 `ContractEstimated` 估算，而是按一次请求计费（`Usage.requests = 1`，目录 `input_cost_per_request`），缺按次价格、或可能报 token 的平台缺 token 价格时准入在任何 scope 下拒绝（`price_required`，`crates/infra-providers-core/src/agent_chat.rs`，`crates/app/src/admission/mod.rs`）；② 流式请求向平台要完整答案（langgraph 用 `runs/wait` 而非 `runs/stream`），作为一个 chunk 转发，结算覆盖客户端读到的全部内容；③ agentcore 实现的是参考 `bedrock/chat/agentcore` 的 chat，search 端点不在裁定 28 范围；④ langgraph、langflow、databricks 的应答解析与选址移入 `litellm_protocol::agent_platforms`，与 P9 的 A2A 桥共用。用例：`tests/test_suite/suite/infra_providers/agent_platforms.rs`、`tests/test_suite/suite/infra_providers/bedrock/agentcore.rs`、`app::admission::e2e::a_missing_required_price_is_refused_without_a_hard_budget`；过滤 `cargo test --release --test test_suite agent_platforms`、`bedrock::agentcore`、`a_missing_required_price`。

**[实现期回写 2026-12-04，按 Python 参考，用户裁定 2026-12-04：裁定 28，agentcore search 已实现，取代上段 ③]**：agentcore 同时提供 search 族（`FamilyPorts.search`），按参考 `bedrock/search/transformation.py` 向工具 `api_base` 的网关 MCP 地址发一次 `tools/call`（工具 `web-search-tool___WebSearch`，头 `MCP-Protocol-Version: 2025-03-26`，SigV4 服务 `bedrock-agentcore` 或工具密钥 Bearer）；`transport::Host::AgentCoreGateway` 只承认 `<id>.gateway.bedrock-agentcore.<region>.amazonaws.com`。单查询 ≤ 200 字符、`max_results` 1 到 25（缺省 10），其他一律发送前拒绝；计费由搜索调用方按目录搜索价每次查询计。另：`AwsSource` 原放行表缺 `strands_decider`，已改为 `litellm_infra_providers_aws::SIGNED_PROVIDERS`（与 `all()` 注册集合一致，用例 `every_adapter_of_the_aws_crate_takes_a_stored_aws_credential`）。用例追加于 `bedrock/agentcore.rs`；过滤 `bedrock::agentcore`、`p5_assembly`。

**状态回写 [用户裁定 2026-12-04：ruling 28]**：microsoft_365_copilot 已实现（`infra-providers-agents::microsoft_365_copilot`），不用 client credentials，改用每用户委托 token（复用 MCP 每用户凭据机制，`CallerCredential::DelegatedOauth`），部署 URL 必须是 Graph beta 基址；用例过滤 `microsoft_365_copilot`。

**Files:**
- Create: `crates/infra-providers-agents/{Cargo.toml, src/{lib.rs, langgraph.rs, langflow.rs, microsoft_365_copilot.rs, databricks_agent.rs, a2a.rs}}`、`crates/infra-providers-aws/src/agentcore.rs`
- Modify: 根 `Cargo.toml`、`crates/infra-providers-aws/src/lib.rs`
- Test: `tests/test_suite/suite/infra_providers/p5_g3.rs`

**Interfaces:**
- Consumes：Task 8、14，Task 17 的 `SearchProvider`，P3 `protocol::a2a` 与桥接规则 R2（A2A 类适配器实现 chat），`ClientCredentialsAuth`（Graph 令牌），`AwsAuth::sign`。
- Produces：langgraph（chat，runs/stream SSE），langflow（chat，上游无流时转为一次性假流，a2a 归 P9），microsoft_365_copilot（chat，Graph conversation，假流，Azure AD client credentials），databricks_agent（chat，agent responses，PAT 的 `api_key` 或 `databricks_oauth` 的 M2M），a2a（chat 的 A2A message 转换，a2a 协议端点归 P9），agentcore（search 经 Task 17 的端口，SigV4 或 gateway token，agent 归 P9）。上游不报用量的 agent 平台按 `ContractEstimated`，假流的提交点是首个 chunk。

- [x] **Step 1: 核对并写失败测试**：BT-M 通用用例（`g3`），另加 `self_hosted_agent_target_to_private_range_is_refused`（langgraph、langflow、a2a 的目标，改坏版本：放行内网必须失败）、`fake_stream_agents_commit_on_the_first_chunk_and_settle_estimated`、`agent_chat_usage_is_estimated_when_the_platform_reports_none`、`a2a_message_conversion_keeps_text_and_files_and_reports_loss`、`microsoft_graph_token_uses_client_credentials`、`databricks_agent_uses_m2m_or_pat_by_credential_kind`、`agentcore_search_uses_the_search_port_with_sigv4`、`agentcore_runtime_host_is_derived_from_a_validated_region_only`、`agentcore_agent_protocol_is_not_declared_in_p5`。live：`e2e::p5_g3_live::*`（langgraph、langflow、a2a 为 T0，agentcore 为 T2，microsoft_365_copilot 与 databricks_agent 为 T3）。
- [x] **Step 2: CP 红灯。**
- [x] **Step 3: 创建 crate、实现与装配，台账更新。**
- [x] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite p5_g3`，`xtask deps` 单独运行，期望 PASS。
- [x] **Step 5: 提交** `feat(agents): add the g3 agent platform chat adapters`。

### Task 41: G4 搜索批一（9 个，创建 `infra-providers-search`）

**状态（2026-12-04 按台账核对，取代 2026-11-21 的原段）**：本任务 8 行里 5 行为 `implemented`，都是 compat 纯配置 spec 加 `json_search` 表：firecrawl、linkup、fastcrw、searchapi、searxng（GET 型已由引擎支持，searxng 另见 `p5_s2c.rs`）。仍为 `not_implemented` 的 3 行：google_pse（对新客户关闭，2027-01-01 终止，端点未确认）、duckduckgo（没有官方搜索 API）、bing_grounding（agent 工具，没有独立搜索端点）。dataforseo 也已实现（台账归在 Task 42，响应体内状态码在 `p5_s2c.rs` 有用例）。 **[收尾核对 2026-12-05]** google_pse 与 duckduckgo 后来已按 Python 参考实现（台账 `implemented`）；bing_grounding 按用户裁定 2026-12-04 第 15、29 条不实现（附录 A.1 记不适用并带标记）。

**[实现期回写 2026-12-04，用户裁定 2026-12-04：裁定 28]**：搜索族另新增 agentcore（AgentCore Gateway web-search 目标，见 Task 40 回写），不属本任务 8 行，台账归 agentcore 行；沿用本任务的搜索计费规则（目录无搜索价即准入拒绝，多查询与超上限数量拒绝，不夹紧）。

**Files:**
- Create: `crates/infra-providers-search/{Cargo.toml, src/{lib.rs, duckduckgo.rs, searxng.rs, searchapi.rs, google_pse.rs, bing_grounding.rs, dataforseo.rs, fastcrw.rs, firecrawl.rs, linkup.rs}}`
- Modify: 根 `Cargo.toml`
- Test: `tests/test_suite/suite/infra_providers/p5_g4.rs`

**Interfaces:**
- Consumes：Task 17 的 `SearchProvider`、`protocol::search`，Task 8 的装配入口，`SearchTier`、`ServiceUnit::SearchQueries { tier }`，`AzureAuth::token`（bing_grounding）。
- Produces：九个搜索适配器，鉴权各异（duckduckgo 无，searxng 无或 Bearer 且实例 URL 由 deployment 提供，searchapi 与 google_pse 为 API key 或 query，bing_grounding 为 Azure AD，dataforseo 为 Basic，其余 Bearer）。`search_provider`、`api_key`、`api_base` 不允许调用方覆盖（设计 §8.23.9）。免费额度不作用于 `/search` 路由（§8.23.9），本批不调用 Task 4 的 claim。

- [x] **Step 1: 核对并写失败测试**：BT-M 通用用例（`g4`），另加 `g4_search_usage_counts_queries_not_results`、`g4_request_construction`（九个各一例，`FaultProxy` 捕获）、`searxng_instance_url_goes_through_url_policy`、`caller_cannot_override_provider_key_or_base`（改坏版本：请求体里的 `api_base` 生效必须失败）、`google_pse_key_in_query_never_reaches_logs_or_errors`、`dataforseo_basic_credentials_are_not_logged`、`search_result_count_is_capped_by_max_results_and_response_size`、`search_free_quota_does_not_apply_to_search_endpoints`、`tiered_pricing_selects_the_tier_by_max_results`。live：`e2e::p5_g4_live::*`（duckduckgo 与 searxng 为 T0，bing_grounding 为 T2，其余 T1）。
- [x] **Step 2: CP 红灯。**
- [x] **Step 3: 创建 crate、实现与装配，台账更新。**
- [x] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite p5_g4`，`xtask deps` 单独运行，期望 PASS。
- [x] **Step 5: 提交** `feat(search): add the g4 search providers`。

### Task 42: G5 搜索批二（9 个）

**状态（2026-12-04 按台账核对，取代 2026-11-21 的原段）**：本任务 10 行均为 `implemented`，全部是 compat 纯配置 spec 加 `json_search` 表：tavily、exa_ai、parallel_ai、you_com、nimble、serper、brave、tinyfish、apiserpent、dataforseo（提高厂商单价的字段不透传，结果数有上限，parallel_ai 在读到定价页后重新实现；GET 型 brave、apiserpent、tinyfish 已由引擎支持）。2026-11-21 原段所说 nimble、serper、brave、tinyfish、apiserpent 未实现的理由已由后续批次取代。用例入口 `p5_s2c.rs`；台账对 GET 型各行只登记状态，逐行的行为用例未在本次逐一核对，核对时以 `p5_s2c.rs` 与 `p5_s1.rs` 为准。

**Files:**
- Create: `crates/infra-providers-search/src/{nimble.rs, tavily.rs, exa_ai.rs, parallel_ai.rs, apiserpent.rs, tinyfish.rs, you_com.rs, serper.rs, brave.rs}`
- Modify: `crates/infra-providers-search/src/lib.rs`
- Test: `tests/test_suite/suite/infra_providers/p5_g5.rs`

**Interfaces:**
- Consumes：同 Task 41。
- Produces：九个搜索适配器，鉴权为 Bearer、`x-api-key`、`X-API-Key`、`X-API-KEY`、`X-Subscription-Token`（brave）。

- [x] **Step 1: 核对并写失败测试**：BT-M 通用用例（`g5`），另加 `g5_search_usage_counts_queries_not_results`、`g5_request_construction`、`auth_header_names_are_exactly_the_declared_ones`（九个，大小写不同的头名不混用）、`caller_cannot_override_provider_key_or_base`、`search_result_count_is_capped_by_max_results_and_response_size`。live：`e2e::p5_g5_live::*`（T1）。
- [x] **Step 2: CP 红灯。**
- [x] **Step 3: 实现与装配，台账更新。**
- [x] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite p5_g5`，期望 PASS。
- [x] **Step 5: 提交** `feat(search): add the g5 search providers`。

### Task 43: G6 向量库批（6 个加 ragflow 的 vs，创建 `infra-providers-vector`）

**状态（2026-12-04 按台账核对，与 2026-11-21 的原段一致，设计"Task 36 至 43"段）**：本任务 6 行均仍为 `not_implemented`（代码中没有 `infra-providers-vector` 的适配器）：s3_vectors 与 milvus（向量端口形状未核实，台账记为裁定不实现）、mongodb（没有 HTTP 或 JSON 途径，Data API 已终止）、pg_vector（只有 SQL）、valkey（Redis 协议上的 `FT.SEARCH`）、opensearch（厂商页面只有导航）。

**状态（2026-12-04，lane vector-embedding-seam，未编译，READY FOR SLOT）** **[用户裁定 2026-12-04：第 24 条，查询嵌入接缝加 mongodb、opensearch、valkey、milvus、s3_vectors 只读检索，摄取拒绝；第 25 条的向量库部分，Bedrock 知识库 Retrieve 只做检索]**：上一段的"均仍为 `not_implemented`"被订正。pg_vector 已在 2026-12-04 缺口批以 `Flavor::PgVector` 实现。本批：端口 `VectorStoresProvider::searches_by_vector` 与 `search_vector_on`、`VectorQuery`、部署参数 `embedding_model`（commit 4d5d36201a，应用层查询嵌入作为调用方子调用准入与结算，未定价或调用方不能使用该模型时准入前拒绝）；新 crate `infra-providers-vector`（mongodb、opensearch、valkey、milvus）与 `infra-providers-core::vector_search`（登记模型、拒绝写入与摄取、结果数 1 至 50 拒绝不钳制、名称校验、宏 `search_only_vector_store!`）；aws crate 的 `s3_vectors` 与 `knowledge_base`（BedrockAdapter 的 vs）。台账 mongodb、opensearch、valkey、milvus、s3_vectors 改为 `implemented`（live 为凭证欠账例外）。对 Step 1 用例名的落地：名称校验 `a_stored_reference_that_is_not_a_plain_name_is_refused_before_sending`；valkey 地址策略 `valkey_address_outside_the_deployment_policy_is_refused_before_connecting`；结果数上限 `a_result_count_outside_one_to_fifty_is_refused_not_clamped`；sidecar 地址 `mongodb_sidecar_over_plain_http_off_loopback_or_with_userinfo_query_or_fragment_is_refused`；opensearch 只用 SigV4（basic 未实现，DESIGN-GAP，参考只有 SigV4）`opensearch_takes_no_api_key_and_refuses_a_header_credential_before_sending`；主机与 region `opensearch_aws_hosts_name_their_signing_service_and_region`、`s3_vectors_organization_endpoint_must_be_exactly_the_official_regional_host`；valkey 命令白名单由 `ALLOWED_COMMANDS` 与 `valkey_search_issues_one_ft_search_with_the_packed_vector_and_orders_hits_by_score` 断言只发 `FT.SEARCH`。ragflow 的 vs 不在本批。过滤：`cargo test --release --test test_suite vector_store_search`、`bedrock::vector_stores`、`query_embedding`、`p5_ledger`。 **[收尾核对 2026-12-05]** 本批已合入 main，并在 merge-all 全量运行中编译通过，"未编译，READY FOR SLOT"作废。

**Files:**
- Create: `crates/infra-providers-vector/{Cargo.toml, src/{lib.rs, milvus.rs, mongodb.rs, pg_vector.rs, valkey.rs, opensearch.rs}}`、`crates/infra-providers-aws/src/s3_vectors.rs`、`crates/infra-providers-compat/src/native_services/ragflow_vector_stores.rs`
- Modify: 根 `Cargo.toml`、`crates/infra-providers-aws/src/lib.rs`、`crates/infra-providers-compat/specs/ragflow.toml`（声明 `vector_stores` 的 native 实现）
- Test: `tests/test_suite/suite/infra_providers/p5_g6.rs`

**Interfaces:**
- Consumes：P4 Task 14 的 `VectorStoresProvider` 与存储计量，Task 8、9，`UrlPolicy::check_ip`，`redis` 客户端（valkey）。
- Produces：milvus（Bearer），mongodb 与 pg_vector（Bearer，经 sidecar 服务），valkey（Redis 协议凭证），opensearch（SigV4 或 basic），s3_vectors（SigV4），ragflow 的 vs。向量库不跨 provider 复制，单个 deployment（§8.18.3 C 表）。valkey 的连接目标是租户可配的非 HTTP 地址，解析后每个地址都经 `UrlPolicy::check_ip`，组织 deployment 只能连公网。

- [ ] **Step 1: 核对并写失败测试**：BT-M 通用用例（`g6`），另加 `g6_collection_names_are_validated_before_use`（含注入字符串与路径穿越，改坏版本：拼接未校验名称必须失败）、`valkey_connection_target_goes_through_the_address_policy`（含解析后指向内网、IPv4 映射 IPv6，改坏版本：只检查主机名必须失败）、`vector_search_result_count_and_size_are_capped`、`sidecar_url_goes_through_url_policy`、`vector_store_is_pinned_to_a_single_deployment`、`opensearch_basic_and_sigv4_are_selected_by_credential_kind`、`opensearch_and_s3_vectors_hosts_are_derived_from_validated_region_or_url_policy`、`valkey_commands_are_restricted_to_an_allowlist`（只放行向量检索所需的命令，`FLUSH*`、`CONFIG`、`EVAL`、`KEYS` 等被拒，改坏版本：放行任意命令必须失败）、`ragflow_vector_store_calls_use_the_ragflow_credential_only`。live：`e2e::p5_g6_live::*`（milvus、mongodb、pg_vector、valkey、opensearch 为 T0，s3_vectors 为 T2）。
- [ ] **Step 2: CP 红灯。**
- [ ] **Step 3: 创建 crate、实现与装配，台账更新。**
- [ ] **Step 4: 过滤测试** `cargo test --profile release-fast --test test_suite p5_g6`（`p5_g6` 模块不存在，本任务用例在 `infra_providers::vector_store_search`，如 `valkey_address_outside_the_deployment_policy_is_refused_before_connecting`、`a_result_count_outside_one_to_fifty_is_refused_not_clamped`）[closure-docs 2026-12-06，复审 2026-12-06c T15]，`xtask deps` 单独运行，期望 PASS。
- [ ] **Step 5: 提交** `feat(vector): add the g6 vector store providers`。

---

## Part H：回写、收尾与补验

### Task 44: 设计、路线图、登记表、ADR 回写与阶段收尾验证

**状态（2026-11-22）**：回写部分完成：台账词汇改为 `not_implemented`（理由必填）、`deferred`（理由必填）、`implemented`（带 `live`）、`n/a`，设计 A.1 状态列、家族统计、§7.3.2 的 spec 数、§14 的 P5 ADR 句、路线图 P5 状态与 live 登记 §72 已写，三份 ADR 为 `adr_051`（免费额度锁顺序，OD-14；原写 `adr_037`，该编号已被 P4 的 `adr_037_p4_endpoint_families.md` 占用，2026-12-05 收尾核对更正）、`adr_038`（`[services.*]` 与 native 注册表）、`adr_039`（HF tokenizer 钉住）。Step 1 的三个测试已写成 `ledger_has_no_not_started_rows_at_phase_exit`、`every_implemented_row_has_a_live_test_name_or_a_recorded_exception`、`ledger_family_counts_match_the_design_statistics_line`（总数 215 沿用既有 `ledger_ids_are_unique_and_total_215`，家族数与设计统计行对账，不再硬编码旧数字）。Step 4 的阶段收尾验证与 Step 4b 的 parity 退出项见任务总结。

**Files:**
- Modify: `docs/superpowers/specs/2026-10-31-rust-rewrite-design.md`（§6.4 服务单位与 `service_tier` 与免费额度、§7.3.2 至 §7.3.7 实现期回写、§7.4.2 的 `[services.*]` 与 `native`、§7.4.6 落点、§7.3.8 之后新增各族费用上界矩阵小节、§8.2 与 §8.23.9 的免费额度锁顺序各补一句（方案 A，OD-14）、§8.23.9 的 §6.4 差异表补"不采信上游自报费用"（OD-15）、§8.16 两行、附录 A.1 各行状态与"凭证就绪"列、A.2-g05）、`docs/superpowers/plans/2026-11-01-rust-rewrite-roadmap.md`（P5 的入口与两层退出、P5 行备注、设计对照表 P5 行）、`docs/superpowers/live-acceptance-register.md`（G22 至 G25 与 T0 至 T3）、`docs/adrs/`（新增 ADR：免费额度锁顺序与结算内扣减、服务声明与 `native` 服务实现注册表、HF tokenizer 钉住与分发，编号取目录下一个空号，由控制方确认）、本计划（执行期裁定回写）
- Test: `tests/test_suite/suite/app/providers/p5_ledger.rs`（终态断言）

**Interfaces:**
- Consumes：全部前序任务的台账、spec 头部证据与测试报告。
- Produces：设计中的矩阵小节由各批 spec 与适配器头部注释的证据汇总而成，格式同 §7.3.8 的 P3 矩阵（每格带官方文档 URL 与核对日期，未核实的格写"未核实"并按 `Unboundable` 处理）；附录 A.1 每行状态为"实现中"并列出已验收端点（当前为空），deferred 行写承接阶段，vllm 的进程内推理与 `custom`、`deprecated_providers` 写"不适用（附理由）"；§8.2 锁顺序与 §8.23.9 各补一句（方案 A）。附录 A.1 前言里"其余原生端点随 P4"的句子改写为：openai、google generateContent、interactions、Live 与 anthropic skills 随 P4，其余样板端点随 P5 的 S1 至 S6（OD-11）。OD-15 "上游自报费用不参与结算"相对旧系统是行为差异，写入 A.3.3.1 或 §8.8 的差异表。设计 §7.3.2 的"compat 118"补一句：aiml 与 assemblyai 的 chat spec 放在 compat，实际 spec 数为 120。

- [ ] **Step 1: 写失败测试**：`ledger_has_no_not_started_rows_at_phase_exit`、`every_implemented_row_has_a_live_test_name_in_the_ledger_or_a_recorded_exception`（每个 implemented 行有对应 `e2e::p5_<b>_live::*` 或登记的例外，改坏版本：删掉一个 live 用例必须失败）、`ledger_total_is_215_and_family_counts_match_the_design`（68、50、20、18、59）。
- [ ] **Step 2: CP 红灯。**
- [ ] **Step 3: 完成回写与 ADR，修正台账终态。**
- [ ] **Step 4: 阶段收尾验证**：`cargo fmt --all -- --check`、`cargo clippy --profile release-fast --workspace --all-targets -- -D warnings`、`xtask sqlx-prepare --check`、`xtask zero-python`、`xtask deps`（单独运行）、`cargo build --profile release-fast --all-features`、`cargo test --profile release-fast --test test_suite` 全量一次，期望全部通过，live 用例按 E-LIVE-1 skip 且 `dist/test_suite/skipped.tsv` 列出全部 `e2e::p5_*_live::*`。`domain::cost::free_quota` 与 `domain::usage::service_tier` 的覆盖率按关键业务模块要求核对（目标 100%）。任务总结写明全量编译次数。
- [ ] **Step 4b: 台账回填与 parity 退出项**：回填 `docs/parity/ledger.toml` 本阶段对应的附录 A 行（状态与 test id，凡仍依赖 live 的行保持"实现中"并登记欠账），运行 `xtask parity --profile rc`，退出码 0。本步依赖 P12 Task 5 的工具层（`xtask parity`）已落地，工具层未就绪时本步写作"工具层落地后补做"，不阻塞阶段代码退出。阶段退出条件含本步（或其顺延记录）。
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
| 计价与 usage | 2、3、4、5 | 2、4、5 只改 domain 与 settle，3 改 `domain/usage/normalize.rs` 与 `infra-providers-compat/src/{adapter,bound}.rs`，与引擎链（8、9 至 12）同改 `adapter.rs`，**3 与 8、9 系列严格串行**，4 是唯一改 `infra-postgres/src/billing/settle.rs` 的任务，5 须先于 P4 Task 19 |
| tokenizer | 6 | 只改 `infra-tokenizer` 与 `startup.rs` 的两处 |
| 引擎链 | 7、8、9、9b、9c、10、11、12、13 | 8（`Provider::credentials_for` 并入 `CompatAdapter`）、3、9 系列、10、11、12 同改 `infra-providers-compat/src/{spec,validate,adapter}.rs`，严格串行，Task 8 与 Task 16、Task 6、Task 12 对 `server/src/{providers,startup,config}.rs` 的改动一律排在 P4 Task 27 之后串行 |
| 凭证提供者 | 14、15、16 | 各自新建文件，`infra-cloud-auth/src/lib.rs` 与 `ports/src/provider.rs` 为加法式，15 改 `ResolvedCredentials`（非加法，排在 8 之后，14、16 之前合并） |
| C 批 | 24 至 29 | 只新建 spec 与测试文件，彼此互不依赖，可并行 |
| D 批 | 30 至 33 | 只新建 spec 与钩子，共享 `quirks/mod.rs` 与 `lib.rs` 的注册行，可并行但合并时机械解冲突 |
| 原生与云批 | 34 至 37 | 各自新建适配器文件，`lib.rs` 加法式，可并行 |
| 媒体与工具类批 | 38 至 43 | 38、40、41、43 各创建一个新 crate，4 个创建者之间只共享根 `Cargo.toml` |
| S 批 | 18 至 23 | 18、19 同改 compat 的 spec 与钩子，串行，20 至 23 各自独立 |

**会冲突的共享文件**（"加法式"指只加 `mod`、`pub use`、注册行、members、依赖行，按 P1 流程机械合并后跑一次加锁的 `cargo check`）：
- `tests/test_suite/suite/app/mod.rs`、`tests/test_suite/suite/infra_providers/mod.rs`、`tests/test_suite/suite/main.rs`、`tests/test_suite/Cargo.toml`：全部任务，加法式。
- `crates/infra-providers-compat/src/lib.rs`（`BUILTIN_SPECS`）与 `src/quirks/mod.rs`（`mod` 行与 `BUILTIN_QUIRKS` 的 `phf_map!`）：C、D、S1、S2、G1、G2 的 `aiml` 与 `assemblyai` 都加行，加法式，按 id 字母序插入，冲突取并集后重排。
- `crates/infra-providers-compat/src/services.rs` 的 `SERVICE_IMPLS`：9 建立，19、43 追加，加法式。
- `crates/infra-providers-compat/src/{spec.rs, validate.rs, adapter.rs}`：只有 3、8、9 系列、10、11、12 改动，**批次任务不得修改这三个文件**，需要引擎改动时停下报告，另开引擎任务。
- `tests/test_suite/fixtures/provider_ledger.toml`：每批改自己的行，行不重叠，冲突取并集。
- `crates/ports/src/provider.rs`：8、13、15、17 非加法改动，顺序 8、13、15、17。
- `crates/infra-postgres/src/billing/settle.rs`、`crates/ports/src/billing.rs`、`crates/app/src/billing/mod.rs`：只有 4 改动。
- `scripts/schema.sql`、`.sqlx/`：只有 1 改动，合入后其余任务只用不改，确需改 DDL 时先停下报告。
- `Cargo.lock`、根 `Cargo.toml`：6（tokenizers）、15（RSA）、38、40、41、43（新 crate）各加依赖或 members，按加法合并后重新生成 lock，冲突取并集。
- `config/litellm.example.toml`：6、11、16 各加一节，加法式。
- `crates/app/src/inference/{mod.rs, services.rs, pipeline.rs, attempt.rs, settle.rs}` 与 `tests/test_suite/suite/app/inference/rig.rs`：**本阶段不改**，需要改动时停下报告。
- `crates/server/src/{startup.rs, config.rs, providers.rs}`：8 改 `providers.rs`，6 与 16 各改 `startup.rs` 与 `config.rs` 的一处，其余任务经各族 crate 的装配函数注册，不改 server。

**依赖录制与 live 的内容**：全部批次的响应字节、流式聚合与计费条款（R 类，登记欠账）。**可用本机请求捕获、桩与文档夹具完整覆盖的部分**：请求构造、`base_url` 与 URL 安全、凭证注入、错误分类、`proven_zero` 声明、cost_unbounded、结算算术、免费额度并发、令牌刷新与单飞、spec 加载与信任、台账一致性。

## 推迟项与已裁定的实现约束（用户裁定 2026-11-16）

本节记录用户 2026-11-16 对计划范围的裁定。provider 台账（`provider_ledger.toml`）及其测试规则不改，台账只记已有行的 provider，推迟项在下表写理由、来源与核对日期，行不删除。来源页的核对日期均为 2026-11-15，来自 `research/p5` 调研笔记，页面摘要由抓取工具生成，凡未直接读到的内容在"理由"列标注未核实。

### 推迟项

| 台账行 | 裁定 | 理由 | 来源与日期 |
|---|---|---|---|
| perplexity | 不再实现 Sonar chat completions，改为 Agent API（`POST /v1/agent`，Responses 形，`/v1/responses` 为别名），作为独立任务，厂商给出的 `cost` 只记录，不参与结算（OD-15） | Sonar Chat Completions 支持已在 2026-09-27 结束，同步与流式请求被厂商改写为 Agent API 请求，异步 Sonar 请求不再支持。Agent API 的输出是类型化的 `output` 数组而不是 `choices`，用量字段为 `input_tokens`、`output_tokens`、`total_tokens` 加 `tool_calls_details`，输出上限不在请求字段中，不能声明被强制，工具调用计费需要单独的单位声明，流式事件名未核实 | `docs.perplexity.ai/docs/agent-api/migrate-from-sonar`、`docs.perplexity.ai/docs/agent-api/quickstart`，2026-11-15 |
| microsoft_365_copilot | 已实现（[用户裁定 2026-12-04：ruling 28] 每用户委托 token，复用 MCP 每用户凭据） | Copilot Chat API 只支持委托权限（工作或学校账号），"Application: Not supported"，而计划的 Graph 令牌来自 `ClientCredentialsAuth`（应用流），应用令牌调不通。需要委托用户令牌，是另一种凭证类型和按终端用户身份的问题。接口在 `/beta`，页面标注预览，不支持生产 | `learn.microsoft.com/en-us/microsoft-365/copilot/extensibility/api/ai-services/chat/copilotconversation-chat` 与同目录 `overview`，页面日期 2025-09-26 与 2026-06-18，核对 2026-11-15 |
| google_pse | 推迟 | Custom Search JSON API 对新客户关闭，计划于 2027-01-01 下线，Google 指向 Vertex AI Search。新客户关闭日期与下线日期来自多篇厂商博客（商业利益相关），未在 Google 自己的概览页核实 | 搜索结果（非厂商一手来源），`developers.google.com/custom-search/v1/reference/rest/v1/cse/list` 只给出接口参数，核对 2026-11-15 |
| duckduckgo | 推迟 | 没有官方的结果列表式网页搜索 API，官方免费接口只有 Instant Answer API（`api.duckduckgo.com`，返回即时答案框，文档描述为不再维护），改写前网关的 duckduckgo 用哪个后端未核实 | 搜索结果（`apis.io/apis/duckduckgo/duckduckgo-instant-answers-api/`，非厂商一手来源），核对 2026-11-15 |
| hosted_vllm 的 video、files、images（含 imgedit） | 推迟，不声明这些端点 | vLLM 文档的 OpenAI 兼容服务列表只有 Completions、Chat、Chat batch、Responses、Embeddings、Transcriptions、Translations，没有 `/v1/videos`、`/v1/files`、图像端点，上游不存在可对照的线格式 | `docs.vllm.ai/en/latest/serving/online_serving/openai_compatible_server/`，2026-11-15 |
| sail | 推迟 | 没有找到厂商基址，搜索只返回通用的 OpenAI 兼容说明，不知道计划行指哪家公司的 Sail，需要先确认厂商身份 | 搜索结果，2026-11-15，全部未核实 |

### 已裁定的实现约束（不是推迟，写进对应任务的 Step 1）

| 提供方 | 约束 | 来源与日期 |
|---|---|---|
| reducto | 固定 `settings.model`（pin model），不接受客户端覆盖，`input` 里的 URL 由 Reducto 抓取，不得带网关凭证转发，`UrlResult` 的结果 URL 经 `UrlPolicy`，计费单位 `usage.num_pages` | `docs.reducto.ai/api-reference/parse`，2026-11-15 |
| black_forest_labs（BFL） | 创建响应里的 `polling_url` 是厂商给的，发送 `x-key` 之前必须校验主机属于配置的区域端点族（`api.bfl.ai`、`api.eu.bfl.ai`、`api.us.bfl.ai`），结果 URL 经 `UrlPolicy` | `docs.bfl.ml/quick_start/generating_images`，2026-11-15 |
| fal_ai | `status_url`、`response_url`、`cancel_url` 是厂商返回的，发送 `Authorization: Key` 之前必须校验主机为 `queue.fal.run` | `fal.ai/docs/model-apis/model-endpoints/queue`，2026-11-15 |
| azure_ai 的 Document Intelligence | `Operation-Location` 是厂商返回的，轮询并带密钥之前必须校验与配置的端点主机相同，`urlSource` 是客户端给的 URL，由 Azure 抓取，不得带网关凭证 | `learn.microsoft.com/en-us/rest/api/aiservices/document-models/analyze-document`，2026-11-15 |
| manus | 文件上传的 presigned 地址是厂商签发的，对它的 PUT 不得带 Manus 凭证，主机经 `UrlPolicy`，用 v2（`POST /v2/file.upload`），v1 在移除路径上 | `open.manus.ai/docs/v2/upload-file.md`，`open.manus.ai/docs/v1/create-file.md`，2026-11-15 |
| aws_textract | 只接受 `Document.Bytes`，不接受 `S3Object`（租户给的桶名由网关的角色去读，是 confused deputy 风险），不暴露 `HumanLoopConfig`（Amazon A2I 于 2026-07 进入维护模式，对非既有客户失败） | `docs.aws.amazon.com/textract/latest/dg/API_AnalyzeDocument.html`、`API_DetectDocumentText.html`，2026-11-15 |
| alibaba（dashscope 家族） | 租户工作区主机 `https://{WorkspaceId}.{region}.maas.aliyuncs.com` 经 `UrlPolicy`，并以 `*.maas.aliyuncs.com` 作为允许名单，区域键之间不可互换，模型、端点与密钥必须同区域 | `alibabacloud.com/help/en/model-studio/compatibility-of-openai-with-dashscope`，`.../qwen-api-via-openai-chat-completions`，2026-11-15 |


## 开放决策

下列事项设计没有明确判据，计划不自行发明，需要设计方决定。每项给出推荐，推荐值是各任务当前的执行依据，设计方否决时按否决结果改任务。

| # | 事项 | 影响任务 | 推荐与理由 |
|---|---|---|---|
| OD-1 **[待设计方决定]** | P5 是否沿用 P3 D1 的两层退出：核心退出（本机 L、D 类用例全过）与 P5 退出（另加全部 R 类在 release 模式通过）。路线图 P5 退出写"全部 provider 录制回放通过"，而用户尚未提供任何 provider 付费凭证 | 全部、44、45 | 推荐沿用。理由：与 P3 同形，凭证缺失不应阻塞后续阶段，A.1 行如实保持"实现中" |
| OD-2 **[待设计方决定]** | `SearchProvider` 端口、`protocol::search` 与 18 个搜索适配器归 P5 还是 P9。路线图把 search 端点归 P9，A.1 把 22 个 search provider 的适配器列入 P5 的行，P4 Task 4 的端口清单没有 `SearchProvider` | 17、32、41、42、40、19 | 推荐端口与适配器归 P5，`/v1/search` 路由、`search_tools` 资源与 grants 归 P9。理由：A.1 的行需要适配器才能验收，P9 不能在没有端口的情况下交付适配器 |
| OD-3 **[待设计方决定]** | 11 个不在 P5 实现的 A.1 行的承接：decisions 6 行与混合行的 `dec` 端点（P9，对应 P4 OD-3）、sandbox 2 行（P7）、cursor（P4 OD-2）、pydantic_ai_agents 与各行的 `a2a`、`agent` 端点（P9 的 A2A registry）、transcribe 与各行的 `pt` 端点（P4 Task 24 至 26）、RAG（`ragi/ragq`，P9）、litellm_proxy 的 skills（P9）、cloudflare 的 `extr`（P9，§8.23.3） | 附录 B、44 | 推荐按附录 B 的"承接备注"执行，路线图对照表同步。理由：这些端点的消费方在各自阶段，P5 无法独立验收 |
| OD-4 **[设计方已裁，用户可否决]** | 文本输入字符计量是否复用 `TtsCharacters`。`input_cost_per_character` 在目录里只有一个字段，`TtsCharacters` 已映射到 `Input(Character)` | 2 | 新增 `TextCharsIn`，与 `TtsCharacters` 映射到同一 `Meter`，`metered` 对同 meter **求和**，不在结算路径拒绝（拒绝会丢账）。理由：保持 `TtsCharacters` 的持久化名与调用点不变，又让 chat 文本字符计价有语义清晰的来源 |
| OD-5 **[设计方已裁，用户可否决]** | Usage 扩展哪些单位。设计 §6.4 列出输出字符、输入图片张数、输出像素、`BrowserOpen`、`AdditionalResult`、输出视频 token，内嵌目录快照中 `browser_open_cost_per_request` 与 `cost_per_additional_result` 条目数为 0，A.1 没有 provider 标注它们 | 2 | **只加有生产者的变体**（`TextCharsIn`、`ImageInCount`、`ImageOutPixels`），其余无生产者的单位不加（避免 dead code），价格行在有用量时继续进入 `price_missing`，等目录出现价格字段且有 provider 文档依据时再加，Task 44 回写设计。理由：没有依据就填充等于发明计量来源 |
| OD-6 **[设计方已裁，用户可否决]** | `service_tier` 的映射。设计写"`default`/`auto` 映射 Standard、`scale`/`flex`/`priority` 按 §6.4"，§6.4 没有给 `scale`。代码核对：`domain/usage/normalize.rs::service_tier` 已存在，只认 `standard`、`priority`、`batch`、`flex`，其余为 `UnknownServiceTier`（失败关闭）。参考实现 `litellm/litellm_core_utils/llm_cost_calc/utils.py:95-103` 的表有 `flex`、`balanced`、`priority`、`fast`（映射 priority）、`ultrafast`，无 `scale` | 3 | **复用并扩展既有函数，只保留一个实现**：增加 `default`、`auto` 为 Standard、`fast` 为 Priority，`scale` 与未知值保持失败关闭，已被上游计费的响应不判 malformed，而按 `ContractEstimated` 取请求可能解析到的最高档结算并记 ERROR，上界取最高有价档。理由：不引入第二套回落 Standard 的映射，低估比高估更危险 |
| OD-7 **[待设计方决定]** | HF tokenizer 的来源与分发：`tokenizer.json` 如何获取与许可，编译进二进制还是运行时按目录加载，golden 如何生成（零 Python 规则下一次性外部工具的使用边界），首批钉哪些模型 | 6 | 推荐运行时按 `[tokenizers] dir` 加载并核对钉死的 sha256，不编译进二进制（体积与许可），golden 由一次性外部工具生成，工具名与版本入档，生成脚本不入仓。首批只钉能取得可验证 golden 的模型，其余 spec 保持 `context_window`。理由：不发明未经验证的 tokenizer 对应关系，错误的 tokenizer 会让输入上界偏小而放行超额请求 |
| OD-8 **[待设计方决定]** | `provider-specs` 证明的管理 API（`POST /admin/v1/provider-specs/{id}/attestations`）归 P5 还是 P10 | 12 | 推荐 P5 交付 repo、领域规则、加载器与违约处理，路由归 P10。理由：管理 API 统一在 P10 |
| OD-9 **[待设计方决定]** | 官方文档示例载荷夹具（D 类）能否支撑把"响应解析与 usage 归一化"记入核心退出。路线图与 P3 都要求 provider 行为只来自真实录制或 live | 全部批次 | 推荐可以记入核心退出，但行状态仍为"实现中"。理由：D 类夹具逐字取自官方文档并注明来源，只证明本仓库对文档所写形态的处理，不声称真实字节，没有它们则无凭证期间响应解析没有任何本机验证 |
| OD-10 **[待用户确认]** | 路线图 P5 入口要求"该家族费用上界能力矩阵已确认"。约 200 个 provider 逐一核对官方文档工作量大，且部分文档缺失。**本推荐偏离路线图入口条件，须用户确认** | 18 至 43、44 | 推荐每批 Step 1 对批内 provider 取证，有证据的格写入 spec 头部注释，无证据的格取保守值（硬预算下 `Unboundable`）并在台账标"矩阵未核实"，"已验收"要求矩阵有据或附理由。理由：失败关闭，不借用同类 provider 的值，核对工作随批次摊开而不是阻塞入口 |
| OD-11 **[待设计方决定]** | 15 个样板 provider 在 P3、P4 之后剩余的原生端点（Task 18 至 23）归 P5。P3 写"其余原生端点随 P4"，P4 OD-1 只覆盖 openai、google、anthropic 的部分适配器 | 18 至 23 | 推荐归 P5 的 S 批。理由：A.1 的行要求全部原生端点验收，P4 没有承接者 |
| OD-12 **[已撤销]** | `openai_like` 的鉴权可配。设计已有判据：§7.4.7 不允许 deployment 覆盖鉴权，§7.4.6 允许追加 spec | 29、12 | 不是开放决策，按设计执行：内置 `openai_like` 只用 `Authorization: Bearer`，`base_url_override = "deployment"`，自定义头名走追加 spec（`unverified`，硬预算下不可用） |
| OD-13 **[待设计方决定]** | 免费额度计数键的两个空缺：目录 `shared_group` 缺省时的键，调用没有 `credential_id`（BYOK 请求级凭证）时是否给折扣。快照中 47 条条目全部带 `shared_group` | 1、4 | 推荐 `shared_group` 缺省取目录模型 id，无 `credential_id` 不给折扣（按全价记账）。理由：快照事实上不会触发第一个分支，第二个分支没有计数主体，不给折扣不会少记金额 |
| OD-14 **[设计方决定，控制方签字，用户可否决]** | 免费额度结算事务的锁顺序。§8.2 把 `free_quota_counters` 排在 `budget_accounts` 之后，扣减量决定结算金额。§8.2 约束的是加锁顺序而不是数据依赖，`settle.rs` 头注释写明账户 delta 在账户锁之后计算 | 4、44 | **采纳方案 A**：含 claim 的结算在 `lock_operations` 之后、`lock_accounts` 之前按主键锁计数行（只对非终态行锁与扣减），折扣后再算金额，顺序 ①②④③，无环：只有结算事务拿④，且拿了④之后只拿③，没有事务先持有③再请求④，准入事务不拿④。设计回写 §8.2 与 §8.23.9 各一句，`concurrency.rs` 既有用例不受影响，补含 claim 的交错用例。**备选方案 B**：保持 ①③④，在 S2 之后追加 S2b 锁计数行，再回改 Applied 金额、usage event 与 `SettleOutcome`，改动面大且三处金额需一致，不采用 |
| OD-15 **[用户裁定 2026-12-04：上游自报费用从不参与结算]** | 上游自报费用（edenai 的 `x-edenai-cost` 头、openrouter 的 usage 费用字段、xai 的 `cost_in_usd_ticks`、opencode_go 的上游报价、amazon_nova 的自有成本计算）是否参与结算 | 19、30、32 | 已裁定（按推荐）：edenai、openrouter、xai、opencode_go、litellm_proxy 等上游自报费用从不用于结算，结算金额是目录价格乘归一化 usage，设计 §6.4 同步回写。原推荐：不参与结算，金额一律由目录价格与归一化 usage 计算（§6.4 `Cost = price.apply(usage)`），上游自报值只作为 evidence 记录供事后核对。理由：设计没有采信上游报价的规则，采信会让可被上游改变的数字进入账本 |

## 设计 ↔ 计划对照表

### 正向（设计条目 → 任务）

| 设计条目 | 内容 | 任务 |
|---|---|---|
| §6.4 Usage 服务计量扩展（Phase 0 Task 17 转来） | 文本输入输出字符、输入图片张数、输出像素、`BrowserOpen`、`AdditionalResult`、输出视频 token | 2（单位与映射），适配器填充随各批，OD-4、OD-5 |
| §6.4 `service_tier`（Phase 0 终审 M3） | 响应顶层归一化 | 3，各批的 `<b>_stream_usage_modes` 与适配器设置 |
| §6.4 `search_free_requests` | 免费额度，PG 计数，结算内扣减，`free_units` | 1、4，OD-13、OD-14（方案 A） |
| §8.7 与 §8.16 FOCUS 导出的团队列（用户裁定 2026-11-09） | `spend_rollups` 的 `org_team` 范围，`scope_id = <org_id>:<team_id>`，每个 operation 一行 | 4b |
| §8.8 价格覆盖版本在准入时叠加（用户裁定 2026-11-09） | 叠加进快照的目录文档，Task 5 目录拒绝训练价键的收尾 | 5b |
| §7.5 与 §8.4 桥接响应方向的接线（用户裁定 2026-11-09） | Messages 与 Responses 经 Chat deployment，非流式与流式 | 5c（设计 §7.5.1 管道接线条目） |
| §7.5.2 矩阵可达性：B1、B2（chat） | chat 经 messages / responses deployment，B1 强制 JSON 工具还原（`json_answer`） | bridges-wiring 2026-12-05（d1ebf0983d） |
| §7.5.2 矩阵可达性：B4（messages） | messages 经 responses deployment | bridges-wiring 2026-12-05（0c67867a4d） |
| §7.5.2 矩阵可达性：B6（responses） | responses 经 messages deployment | bridges-wiring 2026-12-05（9ea3bd63e9） |
| §7.5.2 矩阵可达性：B7b、B7c（completions） | completions 经 messages / responses deployment，数组 prompt 仍逐条拆分 | bridges-wiring 2026-12-05（54cc49da8d） |
| §7.5.2 矩阵可达性：B9a–c（interactions，`background=false`） | interactions 经 chat / messages / responses deployment，入口闸门先于桥接 | bridges-wiring 2026-12-05（f46a6c4475） |
| §7.5.2 矩阵可达性：B10a–c（a2a） | ruling 72: deleted。[用户裁定 2026-12-06：ruling 72] B10 a2a↔chat 桥接删除，a2a 不是桥接源协议，A2A 只进 `AgentCaller`，a2a→chat 由 §8.23.7.1 文本契约实现（归 P9） | 已删除（7380fa29aa0） |
| §6.4 `training_cost_per_token` | 覆盖价 | 5（键解析），P4 Task 19（端点），S3、S5（azure、vertex 的 ft） |
| §6.4 目录字段到计量单位映射（余项） | 价格目录价格键的覆盖 | 2、5 |
| §7.3.1 盘点口径 | 215 个 provider 与 17 个非 provider | 7（台账 215 行）、附录 B、44 |
| §7.3.2 家族与判定规则 | 五个家族的实现方式 | 纯配置 24 至 29，有差异 30 至 33，原生 34、35，云鉴权 36、37，媒体与工具类 38 至 43 |
| §7.3.3 原生端点与桥接区分、`extra_endpoints` | 显式声明端点、价格校验 | 9、10（spec 声明），11（`check_extra_endpoints`） |
| §8.14 出站客户端的流式请求体（用户裁定 2026-11-10） | 大上传不整体缓冲，流式超限中止上游请求，取消传播 | 9a-bis（9b 的 images edit、variation 与 transcription 使用） |
| §7.4.2 与 §8.18.3 A 表：images 与 audio 的通用 OpenAI 形服务及其费用上界 | 路径与认证取自 spec，按声明的 `units` 计量与定界，multipart 流式 | 9b（依赖 9a-bis） |
| §7.4.2 与 §8.18.3 A 表：rerank、moderations 与 OCR 的通用服务及其费用上界 | 请求原样转发，用量只取声明的 `units`，OCR 文档只接受内联，标注页另计 | 9c（E-P5T9C-1 至 E-P5T9C-4） |
| §7.4.2 `[services.rerank] chunk_tokens`：超长文档切块的真上界；`tokens` 计量缺 `billed_units` 时按声明单位估算 | `chunk_tokens` 校验、每文档块数上界、规范化哈希不变；估算由 app 钩子取准入上界的输入 token 量，不取字节数 | 9d（E-P5T9C-4、E-P5T9C-5） |
| §7.4.2 与 §8.18.3 C、D 表：files 与 video 的通用服务 | `files`、`videos` 路径、`status_map`、`content_path`，流式上传，id 转义与拒绝 | 10（E-P5T10-1 至 E-P5T10-4） |
| §7.4.2 S1 样板 spec 的服务余项（核对后端点分配） | groq stt、tts，mistral stt，xai stt、img，together_ai rerank，fireworks_ai resp 走 spec；fireworks_ai rerank、mistral tts 与 mod 转 S2，E-P5T18-1 至 E-P5T18-4 | 18 |
| §7.3.4 变体与别名 | 别名表，变体表达为 `protocol` | 13，24、26、28、35、36、37（变体行） |
| §7.3.5 非常规鉴权的凭证类型 | `oauth_device`、`oauth_client_credentials`、`ibm_iam`、`oci_api_key`、`gdch_service_account`、`workload_identity` | 8（分发）、14、15、16 |
| §7.3.6 不适用部分 | vllm 进程内、petals 库模式、custom、deprecated_providers | 31（vllm）、34（petals）、44（A.1 回写） |
| §7.3.7 非 provider 条目 | 17 个名称 | 7（台账不含）、44（A.1 末表） |
| §7.3.8 验收与样板 | 15 个样板 | P3，剩余端点 18 至 23 |
| §7.4.1 至 §7.4.5、§7.4.7 | spec 适用范围、schema、校验、钩子、结算契约、deployment 覆盖 | P3，增量 9、10、11，各批 |
| §7.4.6 运行时追加 spec | `spec_dirs`、last-good、`unverified`、`attested` | 1、12，OD-8 |
| §8.16 provider OAuth 令牌刷新 | 按令牌过期时间 | 16 |
| §7.3.5 `workload_identity` 接入调用路径（final lanes 2026-12-05，审计 P5 14） | `server::providers::WorkloadIdentitySource` 注册于 `TokenSources`，凭证 provider 与 deployment provider 一致才服务，组织凭证或组织 deployment 失败关闭；`CloudIdentities::workload_identity` 共享身份与令牌缓存；用例 `infra_cloud_auth::workload_identity::*`（本地 CONNECT 代理到固定端点主机） | 14（收尾） |
| §7.3.5、§8.16 部署级 `oauth_device` 移除（[用户裁定 2026-12-05：ruling 47]，审计 P5 16） | 删除 `OauthTokenVault`、`OauthRefreshJob`（`oauth_refresh`、`[oauth] refresh`）、`RedisOauthTokens`、`PgOauthCredentialRepo` 与端口；DDL 删 `reauth_required`、加 `CHECK (credential_kind <> 'oauth_device' OR per_user_oauth)`；`OauthDevicePayload` 去掉 `refresh_token`；个人连接（ruling 28）不变 | 16（移除） |
| §8.16 上游模型信息刷新 | `remote_model_info`，300 秒，每实例；`check_extra_endpoints`（§7.3.3） | 11 |
| §8.9 每实例循环最近成功时间（`LoopMetrics`，`litellm_background_loop_last_success_timestamp_seconds`）| `LoopName::ModelInfoRefresh` 先接入，E-P5T16-5 | 16 |
| §7.3.5 令牌存放与 `owner_user_id` 候选过滤 | access token 在 Redis（DEK 加密，键含 `version`），调用路径只读，`credential_owner_allows` 四处共用，E-P5T16-1 至 E-P5T16-4 | 16 |
| §8.18.3 A 表 images、audio、rerank、OCR、moderations 的 provider | Call 形态各族 | 9、18 至 23、38、39 |
| §8.18.3 A 表 search 的 provider | `SearchProvider` | 17、19、32、40、41、42 |
| §8.18.3 B 表 realtime 的 provider | 各族 provider 的会话适配器 | 19（xai）、21（bedrock）、33（meta）、39（soniox） |
| §7.4.2 实现期回写 P5 Task 21a ⑤ bedrock rt：只承接 nova-2-sonic（用户裁定 2026-12-05 裁定 46） | `nova_sonic::MODEL_PREFIX` 只含 `amazon.nova-2-sonic-`，nova-sonic-v1 裸 id 与推理配置文件在拨号前拒绝 | 21（bedrock，realtime-aws-hardening） |
| §7.4.2 实现期回写 P5 Task 21a ⑤ bedrock rt：SDK 双向流走网关 URL 策略（用户裁定 2026-12-05） | infra-http `PolicyLookup`（`HttpClients::policy_lookup`，与连接池共用 `checked_lookup`），`bidi::PolicyDns` 作为 SDK 客户端的 `ResolveDns`，`bidi_policy`（全局 `global_policy`，组织只许公网），端点 URL 拨号前检查 | 21（bedrock，realtime-aws-hardening） |
| §7.4.2 实现期回写 P5 Task 21a ⑤ bedrock rt：配置出站代理时 Nova Sonic 双向流拒绝（用户裁定 2026-12-05 裁定 62） | `HttpClients::proxy_configured`；`bidi_target` 在拨号前以 `Server`（未发送）拒绝，全局与组织部署都拒绝；无代理时照旧直连 | 21（bedrock，realtime-aws-hardening） |
| §8.18.5.3 回合上界：provider 自行注入的输入音频（用户裁定 2026-12-05，按裁定 30 的 provider 声明会话形态） | `RealtimeProvider::injected_response_audio_seconds`（默认 0，Nova Sonic 4 秒），`TurnCtx.injected_audio_seconds` 加入窗口音频秒数（溢出 `bound_required`），客户端无音频时的 `response.create` 计入窗口估计结算 | 21（bedrock，realtime-aws-hardening） |
| §8.18.3 C 表 files、vector stores 的 provider | Resource 形态 | 10、20 至 22、43 |
| §8.18.3 D 表 batches、fine-tuning、video 的 provider | AsyncJob 形态 | 10、19 至 23、39、5 |
| §8.18.6.4 与 §7.4.2：上游内联接收 batch 请求时，输入行由网关在上传时保存并在创建时交给适配器（E-P5T23-1，用户裁定 2026-11-13） | `BatchesProvider::takes_stored_lines` 与 `submit_stored`，`ResourceRepo::put_batch_input` 与 `batch_input_of`，表 `batch_input_lines`（§9），anthropic 的 batch 与虚拟结果文件 | 23（E-P5T23-1） |
| §7.3.2 纯配置家族 C1（E-P5T24-1、E-P5T24-2） | 11 份 `compat_config` spec 与别名 ai21_chat，输出上限仅 cerebras 有官方说明，其余不可界定，`proven_zero` 为空 | 24（E-P5T24-1、E-P5T24-2） |
| §7.3.2 纯配置家族 C3（E-P5T26-1、E-P5T26-2） | 10 份 `compat_config` spec 与别名 veniceai，scx-ai 温度钳制，streamlake 上限改名，publicai 内容打平与 streamlake cache_control 保留未实现 | 26（E-P5T26-1、E-P5T26-2） |
| §7.3.2 纯配置家族 C4（E-P5T27-1、E-P5T27-2） | 13 份 `compat_config` spec（6 份 chat、responses、messages，7 份 chat、responses），responses 的 store 取 `force_false`，messages 按 Anthropic 用量映射 | 27（E-P5T27-1、E-P5T27-2） |
| §17 各族费用上界矩阵 | P5 入口确认 | 各批 Step 1，44 汇总，OD-10 |
| ADR-032（声明式 provider spec） | 引擎增量与追加 | 9 至 12、44 |
| 附录 A.1 家族统计（68、50、20、18、59） | 逐行逐族 | 附录 B 逐行对应任务，7 与 44 的计数门禁 |
| 附录 A.2-g05 的 provider 覆盖 | 图像、音频、视频、OCR | 9、20 至 23、38、39 |
| P3 E-T23-1 | tokenizer 生产映射恒 None | 6 |
| P3 D35 | 上游模型信息刷新推迟到 P5 | 11 |
| P3 D28、ADR-032 的目录固定 | 新增内置 spec 随目录版本固定 | 各 spec 批 Step 4 的 `infra_postgres::catalog` |
| 路线图 P5 入口（凭证与录制、矩阵确认） | 两层退出 | 验收策略、OD-1、45 |
| 路线图 P5 退出（A.1 全部行已验收或不适用，release 回放通过） | R 类 | 45，核心退出之外不可达（OD-1） |
| live-acceptance-register G16 | provider 凭证 | 验收策略的分层，44 追加 G22 至 G25 |
| §7.4.2 实现期回写 E-P5T19（mistral OCR、batch、files）（收尾增补 2026-12-05） | 样板 provider 余项按 spec 与适配器承接 | 19a |
| §7.4.2 实现期回写 E-P5T19（xai realtime、video、batch、files、search）（收尾增补 2026-12-05） | 同上 | 19b |
| §7.4.2 与 §8.18.3 A 表 search：deepseek（收尾增补 2026-12-05） | `SearchProvider` | 19c |
| §7.3.4 变体与 §7.4.2：azure 的 Azure OpenAI 线格式变体（收尾增补 2026-12-05） | 复用 openai 适配器 | 20a |
| §7.4.2 实现期回写：azure_ai 的 img、imgedit、rerank、ocr、vs、resp（收尾增补 2026-12-05） | Call 与 Resource 形态；listing 按用户裁定 2026-12-05 第 60 条由 native-listing lane 写 | 20b |
| §7.4.2 实现期回写 E-P5T21-1 至 E-P5T21-4（bedrock rerank、img、imgedit、resp）（收尾增补 2026-12-05） | SigV4 与同区域主机 | 21a |
| §7.4.2 实现期回写 E-P5T21-5、E-P5T21-6 与用户裁定 2026-12-04 第 25 条（bedrock batch、files、vs，`s3_bucket_name` 与 `role_arn`）（收尾增补 2026-12-05） | S3 SigV4，客户端 `s3://` 不上送 | 21b |
| §7.4.2 实现期回写与用户裁定 2026-12-04 第 38 条（bedrock stt 与 Nova Sonic realtime）（收尾增补 2026-12-05） | 按秒计价，未定价拒绝 | 21d |
| §7.4.2 实现期回写 E-P5T22-1 至 E-P5T22-3 与用户裁定 2026-12-04 第 26 条（vertex_ai Call 形态、字符计价、Cloud TTS 与 STT）（收尾增补 2026-12-05） | tts 按字符、stt 按音频秒，未定价拒绝，ocr 豁免 | 22a |
| §7.4.2 与 §8.18.3 C、D 表：vertex_ai video、batch、files、ft、vs（收尾增补 2026-12-05） | Resource 与 AsyncJob 形态 | 22b |
| §7.4.2 与 §8.18.3 各表：gemini img、imgedit、stt、tts、video、files、batch、vs（收尾增补 2026-12-05） | 同上 | 22c |
| §7.3.2 有差异家族 D4 与 §7.3.5 OAuth 凭证（收尾增补 2026-12-05） | chat 钩子与 OAuth 凭证 | 33a |
| §8.18.3 A 表：D 批 Call 形态非 chat 服务（收尾增补 2026-12-05） | 用户裁定 2026-12-04 第 48 条的兼容端点余项 | 33b |
| §8.18.3 B、C、D 表：D 批资源、作业与实时服务（收尾增补 2026-12-05） | 同上 | 33c |
| §7.4.2 出站发送统一经 `infra-providers-core::send::Sender`（收尾增补 2026-12-05） | 私有发送助手删除，提交 `049b373e29` | 44a |
| §7.3.2 纯配置家族 C2（E-P5T25-1、E-P5T25-2）（收尾增补 2026-12-05） | 12 份 chat 单协议 spec | 25 |
| §7.3.2 纯配置家族 C5（收尾增补 2026-12-05） | chat 加 text completion，12 个 | 28 |
| §7.3.2 纯配置家族 C6（收尾增补 2026-12-05） | 多端点与特殊鉴权，8 个 | 29 |
| §7.4.2 实现期回写：向量检索接缝（用户裁定 2026-12-04 第 24 条，mongodb、opensearch、valkey、milvus、s3_vectors）（收尾增补 2026-12-05） | 查询嵌入作为调用方子调用，准入与结算，未定价拒绝，只读检索 | 38 至 43（向量库行，由 2026-12-04 设计缺口 lane 交付，不在原任务步骤内） |
| §7.4.2 实现期回写：参数引擎 `requires_capability` 三态（用户裁定 2026-12-04 第 27 条）（收尾增补 2026-12-05） | supported 发送、unsupported 走 `unsupported_params`（默认 400）、unknown 发送 | 30（E-P5T30-8，sambanova 与 deepinfra 钩子）、28（E-P5T28-4） |
| §7.4.2 实现期回写：agent 平台作为 chat provider（用户裁定 2026-12-04 第 28 条）（收尾增补 2026-12-05） | 10 个 agent provider，按 token 或目录单次价计费，否则拒绝 | 由 2026-12-04 设计缺口 lane 交付，不在原任务步骤内（agentcore 属云鉴权批 36、37 的 crate） |
| §7.4.2 实现期回写 E-P5T34 与用户裁定 2026-12-04 第 29 条（scaledown 原生适配器）（收尾增补 2026-12-05） | 按模型名映射原生操作，输入 token 价，输出显式 0.0 | 34 |
| §8.4.2.4 原生适配器的 `ModelListingProvider`（审计 2026-12-05 l.1907；anthropic、azure_ai、bedrock） | anthropic `GET /v1/models` 翻页、bedrock 控制面 profiles 与 foundation models、azure_ai Foundry v1 `GET /openai/v1/models`（用户裁定 60） | native-listing 线（2026-12-05） |
| §7.4.2 实现期回写（P5 Task 20b、33c、43 余项，native-vector-leftovers，2026-12-05）① azure_ai vs | Azure AI Search 只读向量检索（ruling 24 嵌入接缝，仅 `api-key`） | 20b（余项，commit 2b7a38080e） |
| 同上 ② ragflow vs | 数据集创建、读取、删除并入 compat `ragflow`，检索与更新拒绝 | 43（余项，commit 8f18332ae9） |
| 同上 ③ manus files | 两步上传，预签名 PUT 不带凭证 | 33c（余项，commit 76fbf7f9cc） |
| 同上 ④ meta realtime | Muse Voice 转写会话并入 compat `meta_llama`，只转写，按处理秒数计费（ruling 30） | 33c（余项，commit f8e46449e7） |
| §7.3.2、§8.18.3 A 表：D 批 Call 形态非 chat 服务（edenai img、stt、tts，cometapi img，modelscope img，nvidia_nim rerank，hosted_vllm imgedit，litellm_proxy img、imgedit）[实现期回写 2026-12-05，按 Python 参考，最终车道 compat-endpoint-leftovers] | spec 的 `[services.*]` 加原生 `ImageFields` 字段白名单与 `nvidia_nim_rerank`；无目录价格的计量单位准入拒绝；nvidia_nim rerank 按目录 0.0 每 query 明示免费 | 33b（用例在 `infra_providers::{vendor_media_services, rerank_services, p5_s1}`） |
| §7.3.2、§8.18.3 D 表：D 批 video（volcengine、edenai、hosted_vllm）[实现期回写 2026-12-05，按 Python 参考，最终车道 compat-endpoint-leftovers] | volcengine 原生任务 `volcengine_video`（档位与秒数从成功任务读取，不采信上游自报费用，裁定 23），hosted_vllm multipart `hosted_vllm_video`，edenai 走通用 videos 服务 | 33c（用例在 `infra_providers::video_tasks`） |
| §7.3.2 Task 19b xai files 列表 [用户裁定 2026-12-05：xAI 文件保留上传、读取、内容与删除，按 Python 增加列表（visible-scope SSOT），UD-22 作废] | 列表由网关资源行 `FilesService::list` 提供，只列调用方可见的文件，不调上游 GET /v1/files | 19b（用例 `infra_providers::p5_s2b::xai_files_retrieve_and_content_read_the_file_by_its_upstream_id`，列表可见性由 `api_http::files_routes::a_file_is_invisible_to_another_team_over_http` 覆盖） |
| §7.3.2 原生协议家族 gemini 与云鉴权家族 vertex_ai 的裁定 44 回写（E-P5T22-10 之后） **[用户裁定 2026-12-05：裁定 44]** | int（gemini、vertex Gemini）、model_info（gemini；vertex 不适用，参考未实现）、stt（gemini 经 Interactions）、tts（vertex Gemini TTS 经 Cloud TTS）、imgedit（vertex Imagen）、vs（gemini File Search、vertex RAG Engine 与 Vertex AI Search；RAG 附加文件不向租户计费，用户裁定 2026-12-05）；tts 输入按 UTF-8 字节上界、无 usage 的转写与一元交互应答失败关闭；gemini 的 img、imgedit、video 与 vertex 上 Gemini 模型的同三项不适用（已下线） | 22（裁定 44 跟进） |
| §7.3.5、附录 A.3.5 Azure AD 令牌的拒绝路径（final lanes 2026-12-06，审计 G12） | `ad_scope` 白名单（azure、azure_ai、azure_ai_agents，其余 `None`，`AzureAdSource` 拒绝）；`AzureAuth::client_secret_over` 伪 Entra 端点接缝；用例 `infra_cloud_auth::azure::*`、`infra_providers::azure_ai_agents::a_provider_that_is_not_azure_is_never_served_an_azure_ad_token` | 14（收尾，credential-live-bodies 车道，ba12caea97b） |
| §7.3.5 `workload_identity` 选择的拒绝路径（审计 G13） | `federation_for` 与 `FederationRefusal`（组织、缺 id、其他 provider），`WorkloadIdentitySource` 只调用它；用例 `infra_cloud_auth::workload_identity::*` 的 `federation_for` 组 | 14（收尾，0a5f12b48b0） |
| §7.3.5、E-LIVE-1 P5 live 用例实体（审计 G14） | `e2e::p5_token_live::*`（含新增 workload_identity 两例）、`e2e::p5_oci_live::chat_roundtrip`、`e2e::p5_device_live::*` 为真实厂商往返，缺环境时按 live_debts id 跳过 | 14、15、16（收尾，7541729135b） |
| §7.4.6 违约记到运行中适配器所建 spec 的证明（审计 G17） | `AppendedSpecs` 保存建适配器时的 spec，`ServedSpecs::attested` 从中作答；用例 `infra_providers::appended_specs::{a_breach_is_charged_to_the_attestation_of_the_spec_the_running_adapter_was_built_from, a_spec_added_after_the_adapters_were_built_has_no_attestation_to_charge}` | 12（收尾，164738528a8） |
| §7.4.6 违约后撤销输出上限可信度 [用户裁定 2026-12-06：ruling 88] | `AppendedSpecs` 实现 `CapTrust`（运行中 spec ∩ 最近证明集合），`SpecCostBound` 合取；`LoadReport.breached` 每次违约一次，`reload_once` 记 `appended_spec_attestation_breached`；用例 `infra_providers::spec::{a_revoked_cap_makes_every_new_bound_of_the_spec_unboundable_under_the_hard_budget_rule, a_spec_without_a_trust_source_keeps_its_declared_cap, a_breach_read_by_the_served_specs_revokes_the_running_cap_and_is_reported_once, a_running_unverified_spec_is_never_reported_breached}` | 12（收尾，4baa934b74f） |
| §7.3.5、附录 A.3.5 Azure 云固定（协调方据既有规则裁定，2026-12-06） | `azure_client_secret.cloud` 白名单（public、us_government、china，缺省 public，其他值解析拒绝）；全部 Azure 构造点显式 cloud，不读 `AZURE_AUTHORITY_HOST`；用例 `infra_cloud_auth::azure::{each_allowed_cloud_sends_the_secret_to_its_own_entra_authority, an_authority_host_in_the_environment_does_not_move_where_the_secret_is_sent}`、`domain::credential::{an_azure_principal_names_one_of_the_allowed_clouds_and_defaults_to_the_public_cloud, an_azure_principal_naming_any_other_cloud_or_an_authority_url_is_refused}` | 14（收尾，97064a28e57） |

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
| 14、15、16 | §7.3.5、§8.16 令牌刷新，16 另含 §8.9 每实例循环最近成功时间 |
| 17 | §7.2、§8.18.3 A 表 search、§8.23.9 |
| 18 至 23 | §7.3.8、A.1 样板行的剩余端点，§8.18.3 各表，23 另含 §8.18.6.4 与 §9 的 `batch_input_lines`（E-P5T23-1）；21 另含 §7.4.2 Task 21a ⑤ 的 nova-2-sonic 限定与 SDK 双向流 URL 策略、§8.18.5.3 provider 注入音频（用户裁定 2026-12-05，realtime-aws-hardening） |
| 24 至 29 | §7.3.2 纯配置家族，A.1 对应行 |
| 30 至 33 | §7.3.2 有差异家族，§7.4.4，A.1 对应行 |
| 33b（2026-12-05 最终车道 compat-endpoint-leftovers） | §7.3.2、§8.18.3 A 表 D 批 Call 形态非 chat 服务，§6.4 无价拒绝 |
| 33c（2026-12-05 最终车道 compat-endpoint-leftovers） | §7.3.2、§8.18.3 D 表 D 批 video，§8.23.9 不采信上游自报费用 |
| 19b xai files 列表（裁定 48） | §7.3.2 Task 19b 段的裁定 48 写回，UD-22 作废 |
| 34、35 | §7.3.2 原生协议家族，§7.5.1 R2，A.1 对应行 |
| 36、37 | §7.3.2 云鉴权家族，§7.3.5，A.1 对应行 |
| 38 至 43 | §7.3.2 媒体与工具类家族，§8.18.3 各表，A.1 对应行 |
| 44 | §7.3 各节、§7.4.2、§8.2、§8.16、§17、附录 A.1，路线图 P5 节，登记表 |
| 45 | 路线图 P5 退出，登记表，adr_010 |
| 19a、19b、19c（收尾增补 2026-12-05） | §7.4.2 实现期回写（mistral、xai、deepseek），§8.18.3 A、B、C、D 表 |
| 20a、20b（收尾增补 2026-12-05） | §7.3.4 变体、§7.4.2 实现期回写（azure、azure_ai） |
| 21a、21b、21d（收尾增补 2026-12-05） | §7.4.2 实现期回写 E-P5T21-1 至 E-P5T21-6，用户裁定 2026-12-04 第 25、38 条 |
| 22a、22b、22c（收尾增补 2026-12-05） | §7.4.2 实现期回写 E-P5T22-1 至 E-P5T22-3，用户裁定 2026-12-04 第 26 条，§8.18.3 各表 |
| 33a、33b、33c（收尾增补 2026-12-05） | §7.3.2 有差异家族 D 批，§7.3.5，§8.18.3 各表，用户裁定 2026-12-04 第 28、48 条 |
| 44a（收尾增补 2026-12-05） | §7.4.2 出站发送统一（`Sender`） |
| 25、28、29（收尾增补 2026-12-05，原为"24 至 29"范围行） | §7.3.2 纯配置家族 C2、C5、C6，A.1 对应行，用户裁定 2026-12-04 第 27 条（28 的 E-P5T28-4） |
| native-listing 线（2026-12-05） | §8.4.2.4（原生 `ModelListingProvider`） |
| 20b、33c、43 余项（native-vector-leftovers，2026-12-05） | §7.4.2 实现期回写（P5 Task 20b、33c、43 余项）①至④，A.1 的 manus、meta、ragflow 行，live 登记 §109 |
| 22（裁定 44 跟进） | §7.3.2 gemini 与 vertex_ai 的裁定 44 回写、附录 A.2 gemini 与 vertex_ai 行、provider_ledger 两行 note、登记表 Google interactions 与媒体节 |

### 核对范围与结论

**核对范围**：路线图 P5 节（目标、覆盖、入口、退出）与设计对照表 P5 行（§6.4 免费额度与训练覆盖价、§7.3 至 §7.3.7、§7.4.6、§8.18.3、A.1、A.2-g05）；设计 §6.4 全节、§7.3.1 至 §7.3.8 全文（含矩阵与证据表）、§7.4.1 至 §7.4.7 全文、§8.16 的两行、§8.18.3 的 A、B、C、D 表、§8.23.9、§8.2 锁顺序、§17、附录 A.1 全部 215 行；P3 计划的文件结构、Task 11、11b、32、34 至 39 与执行期裁定 D13、D14、D28、D30、D33、D35、D42、D45、E-T10-1、E-T11-1、E-T11-2、E-T11b-1、E-T11b-2、E-T21-1、E-T23-1、E-LIVE-1；P4 计划的 Task 2、3、4、4b、14、17、19、21b 至 21e、24 至 26、并行性说明与 OD-1 至 OD-14；live-acceptance-register 全文；真实代码（`infra-providers-compat`、`infra-providers-native`、`infra-providers-core`、`infra-tokenizer`、`ports::provider`、`domain::{usage, cost, credential, router::policy}`、`app::jobs`、`server::{providers, startup}`、`infra-cloud-auth`、`scripts/schema.sql`、内嵌目录快照、`tests/test_suite/src`）。

**机器核对**：附录 B 由 A.1 的 215 行逐行生成（不是手抄），核对结果为：215 个 id 无重复，与 A.1 的 id 集合相等，家族计数 68、50、20、18、59 与 §7.3.2 一致；批次任务（24 至 43）覆盖 189 行，另 15 行为 P3 样板（其中 13 行的剩余端点在 S1 至 S6，openai 与 ollama 无余项，ollama 仅剩 dec 归 P9）、11 行为 deferred，189 加 15 加 11 等于 215，每行恰好出现在一个主任务栏；各批 provider 数为 C1 12、C2 12、C3 11、C4 13、C5 12、C6 8、D1 13、D2 9、D3 11、D4 11、E1 7、E2 8、F1 8、F2 6、G1 10、G2 8、G3 6、G4 9、G5 9、G6 6。

**结论**：正向与反向各条均有对应任务，无遗漏，无超范围。有 4 处显式拆出（不排任务或由其他阶段承接）：decisions 与 a2a、agent、RAG、skills、extr、pt 等端点（OD-3）、sandbox 与 cursor（OD-3）、`/v1/search` 路由与 `search_tools` 资源（P9，OD-2）、证明管理 API（P10，OD-8）。**表述冲突 1 处，已裁定**：免费额度的锁顺序（OD-14，方案 A，Task 4 按其实现，设计回写 §8.2 与 §8.23.9 各一句）。**不一致 2 处**：A.1 的 vllm 行把"HTTP 部分按 hosted_vllm 实现"与进程内推理不适用写在同一行，计划按 §7.3.6 处理为"部分不适用"并写入台账 `note`；路线图 P5 覆盖写"HF tokenizer（随需要它的 provider 家族）"，设计没有列出哪些家族需要，Task 6 只落地机制并要求取证后钉住（OD-7）。


**重新核对（2026-12-05，docs-closeout 收尾）**：核对范围：本计划全部任务标题（含 2026-11-13 之后新增的 19a 至 19c、20a、20b、21a、21b、21d、22a 至 22c、33a 至 33c、44a）与设计 §7.3、§7.4.2 的实现期回写、§8.18.3 各表、用户裁定 2026-12-04 第 24 至 29、38 条。正向：上表"收尾增补"各行把每个新增任务与每条裁定对应到设计条目，原先用"24 至 29"范围覆盖的 C2、C5、C6 改为逐任务成行。反向：新增任务都能在设计 §7.4.2 的实现期回写中找到来源，无超范围。不匹配项与处理：`[不匹配] 设计 ADR 编号 ↔ Task 44 状态行`：原写 `adr_037`（免费额度锁顺序），该编号已被 P4 占用，实际文件为 `adr_051_free_quota_lock_order_and_in_settlement_deduction.md`，已在 Task 44 状态行更正。`[不匹配] provider 台账按 provider 记录 ↔ 端点缺口`：台账（`tests/test_suite/fixtures/provider_ledger.toml`）不按端点记录，端点级缺口只在附录 A.1 单元格与审计 2026-12-05 §H 中可见，不在本计划内修正（需要台账结构变更，属代码 lane）。结论：双向无未处理项，余下 live 验收欠账见 Task 45。

### writing-plans 自审

（1）覆盖：对照表无空行，A.1 逐行在附录 B。（2）步骤：每步一个可检查动作，签名与测试名已定，批次任务引用"批次任务通用约定"的用例命名而不是重复列出，未写函数体。（3）类型一致：`TokenSource` 在 Task 8 定义，Task 12、14、15、16 消费，`ServiceUnit` 新变体在 Task 2 定义，Task 4、5、9、10 引用，`SearchProvider` 在 Task 17 定义，Task 19、32、40、41、42 消费，`SpecService` 与 `SERVICE_IMPLS` 在 Task 9 定义，Task 10、19、43 消费，`FreeQuotaClaim` 在 Task 4 定义。引用的 P4 符号均标"P4 新增"，引用的 P3 符号逐个核对过存在。（4）Review Focus 五条均在所属任务 Step 1 有对应测试名。（5）比例：设计中 P5 直接范围是附录 A.1 的 215 行加约 10 个小节，本计划的体量主要来自两张对照表、开放决策与逐行附录，代码块只有目录树，无函数体。

---


## 匹配性审查与修订记录（2026-11-05，设计 ↔ 计划审查后修订）

审查结论为"需修订后启动"，无 P0，9 条 P1。修订逐条先核对真实代码再改，任务数由 45 变为 55（9 拆为 9、9b、9c，19 拆为 19a 至 19c，20 拆为 20a、20b，21 拆为 21a、21b，22 拆为 22a 至 22c，33 拆为 33a 至 33c，12 与 16 各按两个提交评审）。附录 B 的 215 行经审查员全量机器比对与 A.1 零差异，未改动。

已落实：(1) OD-14 采纳方案 A，Task 4 事务部分按其实现并补含 claim 的交错用例，备选方案 B 写入 OD 表。(2) Task 3 复用既有 `normalize.rs::service_tier`（代码核对：只认 standard、priority、batch、flex，由 Anthropic 与 Gemini 的 usage 调用，OpenAI 路径未调用），不再另建第二套，未知值失败关闭并按 `ContractEstimated` 取最高档，补 `fast` 与 `bound_prices_the_highest_tier_the_request_may_resolve_to`。(3) Task 2 只加三个有生产者的单位，同 meter 双来源改求和。(4) D 批非 chat 端点新增 Task 33b、33c 作为落点，`native_services` 由 Task 19a 创建。(5) 凭证生命周期：access token 存 Redis，refresh token 只由 leader 刷新并用 `reauth_required` 处理轮换中途崩溃，github_copilot 的二级交换归 Task 16a，`router/candidates.rs` 加 `owner_user_id` 过滤（代码核对：现无该过滤），databricks 走 `DatabricksOauth` kind，WorkloadIdentity 的 JWT 来自 `token_file`。(6) BT-N 补 `<b>_bound_covers_every_sent_limit` 与 `<b>_embedding_bound_scales_with_input_count`。(7) Task 5 列为 P4 Task 19 的前置（代码核对：`key.rs` 不识别 `training_cost_per_token`）。(8) azure 复用 openai 适配器，Task 20a 只做路径与鉴权变体，A.1 前言的"其余随 P4"句由 Task 44 回写。(9) 登记表编号改用 G22 起（G18、G19 已被 P7 计划占用）。依赖与并行：S3 至 S6 不计入核心退出，Task 8、16、6、12 对 server 文件的改动排在 P4 Task 27 之后串行，并行表补 Task 8 与 Task 3 改 `adapter.rs`。P2 与粒度：补 SSRF、valkey 命令白名单、sagemaker eventstream 帧上限、usage 乱序用例，删去钉备注文字的用例，`scx_ai` 用例改断言 spec 声明值，OD-15 的行为差异由 Task 44 回写，`CredentialSource` 与 `CredentialError` 改名为 `TokenSource` 与 `TokenSourceError`，`xtask deps` 无需改分类表，纯 spec 批红灯允许与过滤测试合并，台账加与 A.1 的自动一致性检查，compat 实际 120 份 spec 的差异已记录，参考实现范围统一。需先问用户的事项：T0 本机服务一律需用户确认，ollama 与 ollama_chat 按用户决定跳过，Task 6 的下载与许可、`onig` 与 golden 来源写成"执行前须问用户"的 Step 0。OD 裁定：OD-1、2、3、5、7、8、9、11、13、15 同意，OD-4、6 按新口径，OD-10 标注须用户确认，OD-12 撤销，OD-14 方案 A。开放决策现为 14 项有效加 1 项撤销。

**与审查意见有出入或无法完全照办的项**：（a）审查称 `service_tier()` 对 default、auto、scale 失败关闭，代码核对只认 standard、priority、batch、flex，`default` 与 `auto` 也会失败，Task 3 因此要把它们加入映射。（b）审查建议 D 批 media 端点"给落点或移出 P5"，选择给落点，但每个端点是否 OpenAI 形要执行时逐一判定，Task 33b、33c 的文件清单是候选，不是定数。（c）`ImageInCount` 审查认为无生产者，本计划把 Task 9b 的 edit 与 variation 作为其生产者而保留。（d）Task 12、21 只按提交拆分评审，没有单列任务号。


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
| `chatgpt` | resp（仅流式） | 每用户 OAuth device flow（ChatGPT 订阅，[用户裁定 2026-12-04：ruling 28]） | spec + quirks | Task 33（D4） | T3 | 无 |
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
| `github_copilot` | chat, resp | 每用户 OAuth device flow（GitHub）→ Copilot token（[用户裁定 2026-12-04：ruling 28]） | spec + quirks | Task 33（D4） | T3 | 无 |
| `groq` | chat, stt, tts | Bearer | P3 样板已实现 | P3、Task 18（S1） | T1 | 无 |
| `heroku` | chat | Bearer | spec + quirks | Task 30（D1） | T1 | 无 |
| `hosted_vllm` | chat, resp, emb, rerank, stt, imgedit, video, files, dec, pt, model_info | Bearer（可选） | spec + quirks | Task 31（D2） | T0 | dec 归 P9、pt 归 P4 Task 24-26 |
| `huggingface` | chat, emb, rerank | Bearer | spec + quirks | Task 31（D2） | T1 | 无 |
| `lemonade` | chat, model_info | Bearer（可选） | spec + quirks | Task 31（D2） | T0 | 无 |
| `litellm_proxy` | chat, resp, img, imgedit, skills, model_info | Bearer | spec + quirks | Task 31（D2） | T0 | skills 归 P9 |
| `manus` | resp（files 未做） | `API_KEY` 头 | 原生（infra-providers-native，按次 `input_cost_per_task`，[用户裁定 2026-12-04：ruling 28]） | Task 33（D4） | T1 | 无 |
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
| `microsoft_365_copilot` | chat（Graph conversation，fake stream） | 每用户委托 OAuth（MCP 每用户凭据，[用户裁定 2026-12-04：ruling 28]） | 适配器 agents | Task 40（G3） | T3 | 无 |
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

## 设计 ↔ 计划对照表（逐节补行，2026-12-05）

主表沿用上文，未改动。本表补齐 spec（`docs/superpowers/specs/2026-10-31-rust-rewrite-design.md`）每个 `##`/`###` 小节中主表没有以 `§<节号>` 列出的 46 节，每节一行。判定方法：在本计划正文（对照表以外）查找该节及其子节的 `§` 引用，按所在的任务标题归入"计划内"；没有引用的记"不在计划内"，并按路线图"设计 ↔ 计划对照表"的阶段列写明交付归属。"引用其他阶段已交付的内容"表示本计划在任务或说明中引用该节（接口、前置条件或约束），交付仍归路线图所列阶段。

| 设计条目 | 本计划中的对应 | 归属与说明 |
|---|---|---|
| §1 意图与背景 | 不在计划内：跨阶段约束或总述，本计划不单独排任务（计划正文无 §1 及其子节的引用） | 路线图 跨阶段→P12 |
| §2 目标 / 非目标 / 反目标 | 计划内（跨阶段约束，本计划遵守）：「Global Constraints」一节 | 路线图 跨阶段 |
| §2.1 目标（V1 = 一刀切上线版本 = 全量能力对等） | 不在计划内：跨阶段约束或总述，本计划不单独排任务（计划正文无 §2.1 及其子节的引用） | 路线图 跨阶段→P12 |
| §2.2 非目标 | 不在计划内：跨阶段约束或总述，本计划不单独排任务（计划正文无 §2.2 及其子节的引用） | 路线图 P11（+跨阶段约束） |
| §2.3 反目标（技术上能跑但视为失败） | 不在计划内：跨阶段约束或总述，本计划不单独排任务（计划正文无 §2.3 及其子节的引用） | 路线图 跨阶段 |
| §2.4 零 Python 范围与许可证约束 | 计划内（引用其他阶段已交付的内容，不在本计划交付）：「Global Constraints」一节 | 交付归属 P0（+P11、P12） |
| §3 约束 | 不在计划内：跨阶段约束或总述，本计划不单独排任务（计划正文无 §3 及其子节的引用） | 路线图 P0（跨阶段约束） |
| §4 总体架构 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §4 及其子节的引用） | 交付归属 P1 |
| §4.1 部署形态 **[设计方决定]** | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §4.1 及其子节的引用） | 交付归属 P1（+P3） |
| §4.2 一次推理请求的生命周期 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §4.2 及其子节的引用） | 交付归属 P3（+P4） |
| §4.3 请求标识与响应头 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §4.3 及其子节的引用） | 交付归属 P0（+P3） |
| §5 Workspace 与分层 | 计划内（引用其他阶段已交付的内容，不在本计划交付）：「Global Constraints」一节 | 交付归属 P0 |
| §5.1 最终目录结构 **[设计方决定]** | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §5.1 及其子节的引用） | 交付归属 P0 |
| §5.2 依赖规则（由 CI 中的 `cargo deny`/自定义检查固化） | 计划内（跨阶段约束，本计划遵守）：「Global Constraints」一节 | 路线图 P0（跨阶段） |
| §5.3 运行时并发模型 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §5.3 及其子节的引用） | 交付归属 P1（+P3） |
| §6.1 租户与身份 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §6.1 及其子节的引用） | 交付归属 P0（+P2） |
| §6.2 RBAC | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §6.2 及其子节的引用） | 交付归属 P0（+P6、P7、P10） |
| §6.3 模型与路由域 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §6.3 及其子节的引用） | 交付归属 P2（+P3） |
| §6.5 领域错误 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §6.5 及其子节的引用） | 交付归属 P0（+P3） |
| §6.6 状态机 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §6.6 及其子节的引用） | 交付归属 P0 |
| §7.1 协议族 + 显式桥接 **[设计方决定]** | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §7.1 及其子节的引用） | 交付归属 P3 |
| §8.1 认证（app::auth + infra） | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.1 及其子节的引用） | 交付归属 P2（+P6） |
| §8.3 Router（app::router） | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.3 及其子节的引用） | 交付归属 P0（+P3） |
| §8.5 响应缓存（app::cache + infra） | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.5 及其子节的引用） | 交付归属 P3（+P9） |
| §8.6 插件扩展点（ports::plugin）**[设计方决定]** | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.6 及其子节的引用） | 交付归属 P3 |
| §8.10 MCP 网关（app::mcp + infra-mcp） | 计划内（引用其他阶段已交付的内容，不在本计划交付）：「附录 B：附录 A.1 逐行清单（215 行，家族与实现方式可核对）」一节 | 交付归属 P7 |
| §8.11 管理 API（api-http::admin） | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.11 及其子节的引用） | 交付归属 P10 |
| §8.12 配置与热更新 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.12 及其子节的引用） | 交付归属 P1 |
| §8.15 Responses 状态存储 **[决定，网关自存]** | 计划内（引用其他阶段已交付的内容，不在本计划交付）：Task 27 | 交付归属 P4 |
| §8.17 授权机制 **[决定：实现授权机制；细节为设计方决定]** | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.17 及其子节的引用） | 交付归属 P6 |
| §8.19 callback 集成 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.19 及其子节的引用） | 交付归属 P8 |
| §8.20 guardrail 框架 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.20 及其子节的引用） | 交付归属 P8 |
| §8.21 身份与单点登录 **[设计方决定，除注明者外]** | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.21 及其子节的引用） | 交付归属 P6 |
| §8.22 告警 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.22 及其子节的引用） | 交付归属 P8 |
| §8.24 智能路由 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.24 及其子节的引用） | 交付归属 P9 |
| §8.25 管理控制台 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.25 及其子节的引用） | 交付归属 P10 |
| §8.26 请求与错误日志 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.26 及其子节的引用） | 交付归属 P10 |
| §8.27 交付物（CLI、部署、扩展） | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.27 及其子节的引用） | 交付归属 P11 |
| §10 非功能需求 **[设计方决定，待基准验证]** | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §10 及其子节的引用） | 交付归属 P0-R（+P12） |
| §11 测试策略 | 不在计划内：跨阶段约束或总述，本计划不单独排任务（计划正文无 §11 及其子节的引用） | 路线图 跨阶段（P0 起） |
| §13 一刀切上线 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §13 及其子节的引用） | 交付归属 P12 |
| §13.1 灾备 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §13.1 及其子节的引用） | 交付归属 P12（+P1） |
| §14 ADR 清单（实现阶段写入 `docs/adrs/`） | 计划内（跨阶段约束，本计划遵守）：Task 44 | 路线图 跨阶段 |
| §15 风险 | 不在计划内：跨阶段约束或总述，本计划不单独排任务（计划正文无 §15 及其子节的引用） | 路线图 跨阶段（P0-R） |
| §16 设计 Review 记录（三轮） | 不在计划内：跨阶段约束或总述，本计划不单独排任务（计划正文无 §16 及其子节的引用） | 路线图 不产生任务 |
| §16.1 原待定事项及其决定 | 不在计划内：跨阶段约束或总述，本计划不单独排任务（计划正文无 §16.1 及其子节的引用） | 路线图 跨阶段 |

### 双向审查结论

**核对范围**（2026-12-05，docs-closeout lane）：spec 全部 `##`/`###` 小节；本计划全部 67 个任务标题；上文主表、反向表与本表；路线图对照表的阶段列。

**正向（设计 → 计划）**：主表已覆盖的小节不变；本表补入 46 节，其中计划内 7 节（本阶段交付 0 节、跨阶段约束 3 节、引用其他阶段 4 节），不在计划内 39 节，每节写明原因与归属。计划内各行的归属由引用所在的任务标题或说明节得出，已逐行人工浏览确认引用指向该节；引用在任务以外的说明节（如 Global Constraints、裁定汇总）时记为该节。

**反向（计划 → 设计）**：本计划每个任务标题的编号都出现在对照表的首列或末列（范围写法按"a 至 b"展开后核对），没有无法追溯到设计条目的任务，无超范围项。

**不匹配清单与处理**：
- 无。"不在计划内"的各节在路线图中均归其他阶段，或属跨阶段约束与总述，本计划不承担交付。

结论：双向无未处理项；`~/.claude/hooks/check-plan-traceability.sh` 的 C3、C4 对本计划通过。

## 设计 ↔ 计划对照表补行（用户裁定 2026-12-06：ruling 71，unpriced-admission lane）

| 设计条目 | 计划任务 / 实现 | 状态 |
|---|---|---|
| §6.4 缺价拒绝对 P5 服务端点生效（媒体、interactions、stt、tts） | unpriced-admission lane G1：服务上界返回的 `price_missing` 经 `refused_under_every_scope` 在任何作用域拒绝；此前"refused at admission"的说法只在硬预算下成立，现已成立；测试补断言：`infra_providers::vendor_media_services::an_image_service_whose_model_has_no_catalog_price_is_refused_at_admission`、`infra_providers::google::vertex_audio`、`vertex_gemini_tts`、`p5_s5a`、`bedrock::transcription::transcription_bound_refuses_a_model_without_a_per_second_price`、`nvidia_riva`、`p5_e1::a_documented_cap_still_needs_a_price_for_the_model` | 已实现，待编译验证 |
| §8.18.10 E-T14b-1 作废：向量库搜索缺价在任何作用域拒绝 | unpriced-admission lane G1：`resources::vector_store_api` 的 `price_missing` 由准入拒绝；测试 `app::resources::vector_stores::an_unpriced_vector_store_search_is_refused_under_no_soft_or_hard_budget` | 已实现，待编译验证 |
| §8.18.5.3 实时窗口：网关自计计价表报 `messages_not_capped`（只在硬预算拒绝），真正缺价在任何作用域拒绝 | unpriced-admission lane G1：`domain::session::turn_bound::bound`；测试 `domain::session::turn_bound::turn_bound_of_a_gateway_metered_table_is_refused_for_its_uncapped_messages_under_a_hard_budget_only` | 已实现，待编译验证 |

### 双向审查结论（ruling 71 补行）

**核对范围**：本节三行与设计 §6.4、§8.18.10 E-T14b-1、§8.18.5.3 的 ruling 71 回写。**正向**：三个设计条目各有一行。**反向**：本节只追加 unpriced-admission lane 的实现，均可追溯到上述条目。**不匹配清单**：无。

## 设计 ↔ 计划对照表补行（用户裁定 2026-12-06：ruling 72，docs-writeback lane）

| 设计条目 | 计划任务 / 实现 | 状态 |
|---|---|---|
| §7.5.2 矩阵后 ruling 72 条目：B10 a2a↔chat 桥接删除，`Bridge::between(A2a, _)` 为 `None`，`select_target` 对 a2a 源只在 deployment 原生支持 a2a 时返回 | 本计划 §7.5.2 矩阵可达性 B10a–c 行改为"ruling 72: deleted"；删除提交 7380fa29aa0（`crates/app/src/bridge/b10.rs` 及全部调用方） | 已删除 |
| §7.5.2 末段"共 15 个桥接器"与 §7.5.3 B10 条目（已删除，无有损字段表） | 同上；ADR-024 l.7、13、15、38 补 ruling 72 指引 | 已回写 |
| §11 桥接矩阵验收行"15 个桥接器的有损字段表" | 不在本计划内新增任务：B1 至 B9 的录制用例沿用 Task 40 与 bridges-wiring 各行；B10 无用例可写 | 不在计划内（已删除，无验收对象） |
| §8.23.7.1 文本契约：a2a→chat 的唯一实现 | 不在计划内：归 P9（`AgentCaller` 与以模型组为后端的 agent） | 不在计划内 |

### 双向审查结论（ruling 72 补行）

**核对范围**：设计 §7.5.2 矩阵后 ruling 72 条目与末段桥接器计数、§7.5.3 B10 条目、§11 桥接矩阵验收行、§8.23.7.1 首段的 ruling 72 引用；本计划 §7.5.2 矩阵可达性 B10a–c 行。

**正向**：ruling 72 的删除、计数与验收口径各有一行；a2a→chat 的实现写明归 P9。**反向**：本节无新增任务，只关闭原"DESIGN-GAP 待用户裁定"的 B10a–c 行，无超范围项。**不匹配清单**：无。测试文件 `suite/app/bridge/b7_b10.rs`、`recorded_b6_b10.rs` 的改名（只含 B6、B7 用例）由 price-missing-ssot lane 在其分支完成（`b7_b9.rs`、`recorded_b6_b9.rs`），本 lane 不改测试。

## 设计 ↔ 计划对照表（ruling 118 补行，2026-12-06，lane price-first-bounds，复审 I1）

| 设计条目 | 计划任务 / 实现 | 状态 |
|---|---|---|
| §6.4 ruling 118 条目：domain 唯一助手 `require_prices` 与 `BilledUnits`（`price_upper_bound` 旁），每单位 1 的探针沿同一查价路径 | `crates/domain/src/cost/bound.rs`；测试 `suite/domain/bound.rs` 的 `require_prices_*`、`an_entry_without_an_output_rate_is_refused_for_its_price_where_the_quantity_is_unknown`、`every_billed_unit_is_refused_as_price_missing_against_an_entry_with_no_price` | 已实现 |
| §6.4 ruling 118：图片 `Auto` 档位无在线图片单价改报 `price_missing`（原 `no_image_tier`） | `image_service_unit`；`image_tier_exact_and_undeclared` 改断言 | 已实现 |
| §6.4 ruling 118：spec 引擎 token 路径与服务路径（条目在 `no_evidence`、`protocol_not_served` 之前，服务单位价在数量之前） | `infra-providers-core/src/bound.rs`（`service_billed`、`media_units`）；`service_without_evidence_is_unboundable_under_hard_budget` 改为先断言缺价 | 已实现 |
| §6.4 ruling 118：bedrock（chat/messages、media、responses）、decider、polly、textract、sagemaker_chat | `infra-providers-aws/src/{bound,decider,polly,textract,sagemaker_chat}.rs`；`an_unpriced_model_is_refused_for_its_price_before_the_body_it_does_not_serve`、`polly_and_textract_refuse_an_unpriced_model_for_its_price_before_an_unserved_body`、`an_unpriced_endpoint_is_refused_for_its_price_before_a_body_it_does_not_serve` | 已实现 |
| §6.4 ruling 118：azure_ai 文档智能 | `infra-providers-azure-ai/src/doc_intelligence.rs` | 已实现 |
| §6.4 ruling 118：google native/gemini/vertex token 与 media、interactions、gemini 转写 | `infra-providers-google/src/{lib,native,interactions,gemini_transcription}.rs`；`an_interaction_on_an_unpriced_model_is_refused_for_its_price_before_an_agent_or_a_tool`、`the_transcription_bound_is_the_input_window_and_the_output_limit_of_the_model` 补缺价断言 | 已实现 |
| §6.4 ruling 118：anthropic、cohere chat 与 rerank、ollama、reducto、prompt 型 REST（replicate、petals、triton） | `infra-providers-anthropic/src/lib.rs`、`infra-providers-native/src/{cohere,cohere/rerank,ollama,reducto,rest}.rs`；`triton_serves_text_completion_only_and_an_unpriced_model_is_refused_for_its_price`（原名 `..._and_cannot_be_bounded`）、reducto 用例补未服务 body 断言 | 已实现 |
| §6.4 ruling 118：openai media、riva | `infra-providers-openai/src/bound.rs`、`infra-providers-media/src/riva.rs` | 已实现 |
| §6.4 ruling 118：app 作业上界（视频、微调的 `service_bound`；eval run、assistants run、后台 interaction 含 agent 的 `token_pricing`） | `app/src/jobs/{async_jobs,fine_tuning,video,runs}.rs` | 已实现 |
| §6.4 ruling 118：guardrail 计费上界（`app/src/guardrails/billing.rs:160`） | 不在计划内：guardrails 文件属另一 lane（brief 禁止触碰），留给 guardrail 计量 lane（ruling 120）按同一助手落实 | 不在计划内 |
| §6.4 ruling 118：`app/src/inference/audio.rs:381` | 不适用：`bounded_seconds` 是结算估计的数量，不是准入上界，没有软原因可掩盖缺价 | 不适用 |
| §6.4 ruling 118：agent 平台 deployment（agent_chat、manus、a2a、microsoft_365_copilot） | 不在计划内：`agent_chat::bound`、`manus` 已先查价（`price_required`）；a2a 与 copilot 无目录条目由 agents lane 的 I2 处理 | 不在计划内 |

### 双向审查结论（ruling 118 补行）

**核对范围**：设计 §6.4 ruling 118 条目全文；复审 `reaudit-2026-12-06c-invariants.md` §1.1 I1 行列出的全部入口级与计量级顺序位置，及 §1.3 各族表；本 lane 改动的全部上界函数。

**正向**：ruling 118 的助手、图片档位、spec 引擎、各 provider 族与 app 作业上界各有一行；guardrails 与 agent 平台写明归属与原因。**反向**：每处代码改动都能追溯到 §6.4 ruling 118 条目，无超范围项。**不匹配清单**：guardrails `billing.rs:160` 未改（lane 范围），已列为不在计划内。
