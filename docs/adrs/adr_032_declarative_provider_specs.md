# ADR 032: OpenAI 兼容 provider 由声明式 spec 描述，结算契约与费用上界随价格版本固定

Status: Accepted **[设计方决定]**

## Context

设计 §14 ADR-037（设计 ADR-032 是"provider 按五个家族实现"，不是本 ADR）；设计 §7.4（声明式 provider spec）、§7.3.2（家族判定，附录 A.1 是唯一权威表）、§7.2（`CostBoundProvider`）、§8.7.1（结算依据矩阵）、§8.8（价格目录版本）、§9（`catalog_versions`）。实现位置：`crates/infra-providers-compat/{specs/*.toml, src/{spec,validate,adapter,bound,params}.rs, src/quirks/*.rs}`、`crates/infra-postgres/src/catalog.rs`（`catalog_provider_specs`）、`crates/ports/src/catalog.rs`（`CatalogStore` 的 `specs: &[StoredSpec]` 参数）、`crates/server`（`BUILTIN_SPECS` 到 `StoredSpec` 的装配）。P3 计划 D13、D28、D45、P-1、P-6、E-T5-1 ⑦、E-T11-1、E-T11-2、E-T11b-1、E-T11b-2。

附录 A.1 中大量 provider 讲的是同一种线协议：OpenAI chat 的变体，差异只在 base URL、鉴权头、少数参数改名与限制、错误分类、用量字段。逐个写适配器会复制同一套请求构造、SSE 解析、重试分类与用量归一化，并且每份复制都可能各自漏掉费用上界与结算契约。把差异收敛成数据，才能让"硬预算下是否可界定"和"哪些状态码证明未计费"在校验期而不是运行期被检查

## Decision

**spec 是 TOML 声明，通用适配器加编译期注册的差异钩子执行它。** 纯配置的 provider 完全由 spec 描述，有差异的 provider 在 spec 的 `quirks` 字段引用一个编译期注册的钩子模块（`phf` 静态表，`CompatQuirks` 钩子只做协议层改写，不接触计费、限流、路由，不得新增支持表之外的参数、改写用量归一化语义或绕过 `UrlPolicy`）。内置 spec 位于 `crates/infra-providers-compat/specs/<id>.toml`，以 `include_str!` 编译进二进制，构建期测试执行与运行时相同的 `validate`。P3 交付 `xai`、`groq`、`fireworks_ai`、`together_ai`、`mistral`、`deepseek` 六份内置 spec 与六个钩子的请求方向，响应方向随录制补齐。**家族以附录 A.1 为准（D13）**，这六个 provider 属于"OpenAI 兼容，有差异"，ollama 是原生协议，不走 `/v1` 兼容端点

**校验与费用上界不可被 spec 或 deployment 绕过。** `validate` 是同一个纯函数，任一错误整份 spec 拒绝。输出上限参数永不被 Drop，与 `n` 一样被拒绝：`validate` 拒绝任何会移除或抬高输出上限的配置（`params_remove`、`model_rules.remove`、`fixed`、`clamps.min`、未改名的第二个上限别名、以上限字段本身为源的改名，以及以上限别名为源而目标不是上限的改名），上限按整数读取，不经浮点。输出上限参数名按协议声明，由 `ValidatedSpec::output_cap_param(protocol)` 暴露，发往上游的上限用 domain 唯一的 `output_cap` 解析后写到该参数名下，且上界等于实际发送的上限（E-T11-1）。`SpecCostBound` 能表达"不可界定"的格（推理不计入上限、server tool、文件或 PDF 输入、Responses 请求引用服务端存储的 `prompt`、`previous_response_id`、`conversation`），遇到即返回 `Unboundable`，硬预算作用域下返回 402 `cost_unbounded`（E-T11-2）。deployment 只能收窄参数支持表，例如 `DeploymentParams.embeddings_max_batch` 只能小于等于适配器 `Capabilities.max_batch`（D45），不能放宽结算契约、费用上界或参数表

**spec 随价格目录版本固定（D28）。** 激活价格目录版本时，同事务把当时全部内置 spec 的 `(spec_id, spec_hash, content)` 写入 `catalog_provider_specs`，billing operation 固定的 `price_version` 因此也固定了 spec 契约，结算与事后核对可完整重算。运行时只使用与该版本 hash 一致的 spec，不一致则该 deployment 为 `Unboundable` 并记 ERROR。内置 spec 内容由 server 从 `infra_providers_compat::BUILTIN_SPECS` 取出，经 `CatalogStore` port 的参数传给 infra-postgres，因为 infra-postgres 与 infra-catalog 不能依赖 compat（P-6）

**安全约束随 spec 引擎一起落地（E-T5-1 ⑦、E-T11b-2）。** fireworks 的旧式 `$ref` 内联是有上限、只读展开的（借用的分层栈，作用域由内向外查找，不克隆任何作用域），不引入可构造的资源放大。适配器都尊重 deployment 的 `base_url` 覆盖，使回放与 live 走同一代码路径（D23）。运行时追加 spec 的受限信任模型（`unverified`、`attested`，设计 §7.4.6）在 P5 落地，P3 不实现追加

## Alternatives Considered

**每个兼容 provider 一个手写适配器**。重复同一套代码，并让费用上界与结算契约散落在各处，评审无法一次看全

**spec 允许声明任意改写逻辑（脚本或表达式）**。会让 spec 成为第二个插件系统，校验无法静态证明输出上限不被移除

**只在运行时校验 spec**。违规的内置 spec 要等到调用时才暴露，构建期测试与运行时执行同一个 `validate` 才能在发版前拦住

**spec 不随价格版本固定，按当前内置版本解释**。operation 的契约在 spec 升级后发生变化，事后核对无法重算当时的结算依据与费用上界

## Consequences

Benefits:

- 新增一个 OpenAI 兼容 provider 通常只需要一份 spec，硬预算相关的约束由同一个 `validate` 统一保证
- 价格版本固定 spec 契约，历史 operation 的结算与核对可复现

Costs:

- 激活价格目录版本时多写一批 spec 行，`catalog_versions` 与 `catalog_provider_specs` 的体积随内置 spec 数量增长
- 有差异的 provider 仍需要编译期钩子，改动钩子要发版，租户不能在运行时提供钩子
- 运行时追加 spec 推迟到 P5，P3 的 spec 集合只有内置六份
