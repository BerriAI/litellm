# ADR 030: 连续性域替代单 deployment 钉选，来源编码使用 AEAD 并只在已授权候选内生效

Status: Accepted **[设计方决定]**

## Context

设计 §14 ADR-024；设计 §8.3（连续性域与钉选）、§8.15（来源编码必须防伪造）、§8.13（KEK 派生子密钥）、§11（伪造或篡改的来源编码、Codex 加密 reasoning、Claude thinking 行）。实现位置：`crates/domain/src/router/continuity.rs`（`ContinuityDomain`、`continuity_outcome`）、`crates/domain/src/continuity.rs`（`Provenance` 及其二进制编码）、`crates/ports/src/continuity.rs`（`ProvenanceSealer`、`SealError`）、`crates/infra-secrets`（`KeyRingSealer`，使用 `SubkeyPurpose::SourceEncoding`）、`crates/app/src/router/provenance.rs`（`wrap`、`unwrap`）。P3 计划 D38、P-3、P-5、E-T6-1、E-T16-1 ③、E-T17-1。

请求历史里的某些状态只能在特定上游身份下回放。OpenAI 与 Azure 的加密 reasoning（`reasoning.encrypted_content`）绑定产生它的账户，Anthropic 的 thinking `signature` 可以在同一 provider 族内（Anthropic 直连、Bedrock、Vertex 上的 Claude）回放。旧系统把这种约束实现为"钉死产生状态的单个 deployment"，同一凭证的其他 deployment 明明可用，却因钉选无法承接，原 deployment 一旦熔断，请求就只能失败。官方实现的来源编码是普通 base64，客户端可以伪造 deployment id，把请求钉到未授权的 deployment，或探测其他组织私有 deployment 的 id

## Decision

**连续性域是候选集约束，不是单个 deployment。** 加密 reasoning 的域为产生它的 credential，同一凭证下的多个 deployment 都可用。thinking `signature` 的域为 provider 族，族由唯一的推导函数 `signature_family(&DeploymentView)` 给出（provider 加模型或 publisher，Anthropic、Bedrock、Vertex 上的 Claude 同族），适配器与来源编码共用同一个函数。有约束时候选集只保留同域 deployment，该步骤位于授权之后、健康与容量过滤之前（`adr_028`）。域内没有可用候选时，先在剩余 `ttft` 预算内等待最早恢复时间，仍不可用再按 group 配置执行 `strip`（剥离这些 item 后按正常候选集路由，记录有损）或 `fail`（默认，409 `PinnedTargetUnavailable`）。探测败者得到的等待到期时刻为 `now`，调用方不得据此自旋（E-T6-1）

**来源信息以 AEAD 封装在返回给客户端的不透明值里，无需查库。** 包裹格式为 `lcp1:<base64url(sealed)>:<原 opaque>`，其中 sealed 为 `ver ‖ kek_id_len ‖ kek_id ‖ nonce ‖ ct ‖ tag`，明文是 `Provenance { domain, team, issued_at_ms }` 的二进制编码。加密使用 AES-256-GCM，密钥为 P1 已有的 `KeyRing::derive_subkey(kek, SubkeyPurpose::SourceEncoding)`（`info = litellm-subkey-v1|source_encoding`），不新增派生（D38、P-5），附加数据绑定 team id 与头部（`ver`、`kek_id_len`、`kek_id`），因此一个 team 封装的值不能在另一个 team 打开，头部也不能被篡改。KEK id 是运维标签，可以明文。解密依次尝试已加载的全部 KEK，覆盖轮换期间。原 opaque 值不封装，因为 §8.15 只要求转发上游前还原。sealed 与 opaque 不互相绑定，同 team 内的拼接不获得额外权限

**无法验证的来源按"无来源"处理，不报错，不扩大权限。** 带 `lcp1:` 前缀但验证失败时记 WARN（只记固定原因码，不输出客户端可控内容，每原因码限速）、计数 `litellm_continuity_provenance_invalid_total`，并按 `NoProvenance` 原值不改写地转发，没有前缀不告警。连续性域只在当前请求已授权的候选集内生效，不能扩大可用 deployment。封装失败时退回裸 opaque 并记 ERROR，不让安全面越权。明文全程使用 `Zeroizing`，`seal` 与 `open` 的错误保留原因而不折叠为统一的 `Invalid`

**共享类型只定义一次（D44）。** `ContinuityDomain { Credential(CredentialId), ProviderFamily(String) }` 在 domain 定义并由 `domain::router` 重导出，`Provenance`、`ProvenanceSealer` 与 Router 都引用它，没有同义的第二个枚举。`ProvenanceSealer` 是 `ports::continuity` 的 port，`infra-secrets` 提供实现

## Alternatives Considered

**继续钉选单个 deployment**。同凭证的其他 deployment 无法承接，熔断即失败，且钉选目标的 id 必须随不透明值带给客户端

**用普通 base64 编码来源信息**。客户端可以伪造或探测 deployment id，这是官方实现的已知缺陷

**把来源信息存入 PG 或 Redis，客户端只持有引用**。Codex 风格的客户端 `store=false` 并自己携带完整 input，不依赖网关存储，查库会给每个携带加密 item 的请求增加一次往返，也让来源信息有了保留期与清理问题

**在 KEK 之外新增一套来源编码密钥**。设计 §8.13 已经定义 `SourceEncoding` 子密钥，新增派生会破坏 SSOT，也让 KEK 轮换多出一条要追踪的密钥路径

## Consequences

Benefits:

- 同一凭证或同一 provider 族内的 deployment 可以互相承接会话，熔断与容量不再导致续接失败
- 来源信息由网关签发、不可伪造，伪造或篡改的值只会被当作无来源，不会把请求导向未授权的 deployment

Costs:

- 封装值带 AEAD 头部，不透明值变长一个固定开销，SDK 与客户端必须把它当作不透明字符串原样往返
- 密文格式绑定头部（E-T17-1 ③ 在本任务内修改过格式，没有已发布数据），将来变更格式需要版本号 `lcp1` 之外的新前缀并兼容旧值的解密
- KEK 轮换期间 `open` 要依次尝试多个 KEK，轮换完成前不能下线旧 KEK
