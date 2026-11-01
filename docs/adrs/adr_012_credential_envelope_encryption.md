# ADR 012: 凭证信封加密（每记录 DEK + KEK 包裹），外部引用与宿主身份只限全局凭证

Status: Accepted

## Context

设计 §14 ADR-007；设计 §8.13（凭证与 Secret）、§7.3.5（凭证类型）、§6.3（owner 与 endpoint 绑定）、§5.3（明文缓存）、§8.10.5（状态子密钥）。实现位置：`crates/domain/src/{credential.rs, secret_ref.rs, scope.rs, net.rs}`（凭证结构校验、`SecretRef` 语法、`credential_aad`、内部地址范围表）、`crates/infra-secrets/src/{keyring.rs, envelope.rs}`（`KeyRing`、DEK/KEK、子密钥）、`crates/ports/src/{secrets.rs, credentials.rs}`（`Envelope`、`KekStore`、`WrappedDekRepo`、`CredentialRepo`）、`crates/infra-postgres/src/{credentials.rs, kek.rs, instances.rs}`（凭证写入的 KEK 守卫、`kek_state` 状态迁移与 rewrap、守卫注册）、`crates/app/src/secrets/{plaintext_cache.rs, credentials.rs, kek.rs}`、`crates/app/src/ops/heartbeat.rs`（`KekRewrapJob`、`HeartbeatLoop`）。计划 D15–D19、D37、D41、D42（P1 计划）。

网关保存上游 provider 的 API key、云凭证和 SA JSON。数据库备份、副本或一次只读 SQL 注入不应让这些凭证以明文出现；组织管理员也不应借网关自身的身份读取平台或其他租户的 secret。KEK 轮换期间，任何心跳未过期的实例都不应遇到解不开的 DEK。需要定下加密格式、密钥层次、外部引用的权限边界、轮换门槛和凭证写入的校验口径

## Decision

**密钥层次与格式（D17）。** 每条凭证记录用随机 DEK（AES-256-GCM，12 字节随机 nonce 前置）加密正文，DEK 再被 KEK 包裹。DEK 包裹的 AAD 是 `litellm-dek-v1|<kek_id>`，正文的 AAD 是 `credential:<credential_id>`（由 `domain::credential::credential_aad` 生成）。因此把 k1 包裹的 DEK 改标成 k2、把两条记录的密文互换、把密文挪到另一个凭证 id 下，都会 `Decrypt` 失败。子密钥用 HKDF-SHA256，`info = litellm-subkey-v1|<snake_case purpose>`，`SubkeyPurpose` 当前有 `SourceEncoding`、`McpCursor`、`BridgeEnvelope`、`UiPluginToken`；MCP continuation 在 P7 消费时增加自己的 `McpContinuation`，不复用 `McpCursor`。该格式取代设计 §8.10.5 原写的 `litellm:mcp:state:{purpose}:v1`

**KEK。** 引导配置 `[[kek]]` 列出多个 KEK（`id`、`source = "secret://…"`，值为 base64 的 32 字节）；长度不符、重复 id、非 base64 都在 `KeyRing::load` 失败（非 base64 归为 `Resolve(Malformed)`，不另设 `Crypto` 变体）。active KEK 存 DB `kek_state`（首次以列表第一项初始化），经 global revision 传播。实例注册受守卫（D16、D42）：`InstanceRegistry::register` 在一个事务内先 `SELECT active_kek_id FROM kek_state … FOR SHARE`，再在后续语句读在用 KEK 集合，以 `ports::secrets::check_loaded` 判定，通过才写心跳行，否则 `RegistryError::KekNotLoaded`、不写；启动时被拒即退出码 4（`error_kind = kek_not_loaded`）；心跳重注册被拒（任何 `KekNotLoaded`，含缺在用 KEK）则不注册，并把就绪的 KEK 检查标为 `registration_refused`（not ready），之后某次注册成功才清除，ERROR `heartbeat_reregister_refused` 只在进入被拒状态时记一次（之后 DEBUG）；运行中快照里的 active KEK 不在本实例 KeyRing 中时，就绪检查 `kek = active_not_loaded`、ready=false 并记 ERROR `kek_active_not_loaded`（D16）

**轮换门槛（D16，预检 PF8 修订）。** 轮换门槛数**所有**心跳未过期（`heartbeat.ttl` 默认 60s）的实例，不看 `ready`：存活但暂时 not ready 的实例恢复后也必须能解开新 DEK。心跳已过期、之后才重新加入的实例（重启或心跳循环重注册）由守卫注册拒绝。`KekRewrapJob`（admin、每 30s、租约围栏）：`waiting_for_instances` 时先读门槛，再调 `KekStore::activate(lease, target, ttl)`，后者在 `kek_state FOR UPDATE` 之后以 SQL 再查一次门槛（`NOT EXISTS` 未过期且缺 target 的心跳），返回 `ActivateOutcome::{Activated, InstancesMissing}`（后者只是继续等待）；之后分批（500）rewrap，只改 `wrapped_dek` 与 `kek_id`，不动密文与 `version`，CAS 比较未变才更新；`finish` 返回 `FinishOutcome::{Completed, DeksRemaining}`（后者是加锁前刚提交的旧 KEK 行，下一轮再 rewrap，不记 ERROR）。旧 KEK 在轮换完成前必须保留在配置中。心跳 `register` 的 `last_seen_at` 取 DB 时钟

**外部引用与宿主身份只限全局凭证。** `secret://` 外部引用与宿主默认云身份（IRSA、GCP ADC 等）只允许 `platform_admin` 在全局凭证中使用；组织凭证只能以内联加密方式存储（`validate_scope`，`ExternalReferenceNotAllowed`）。`SecretField` 以 `secret://` 开头即按 `SecretRef` 解析，解析失败是错误，不退回内联。凭证 URL 字段（`token_endpoint`、`iam_endpoint` 等）在所有作用域拒绝 userinfo、query、fragment（`UrlHasCredentials{field}`）；组织作用域另外拒绝 IP 字面量落入内部范围、`localhost` 与 `*.localhost`（`InternalAddress`），范围表是 `domain::net::is_internal_ip`，与 `infra-http` 的 `UrlPolicy`（D20）共用一份。写入时的检查只是提前反馈，权威执行在建连时（DNS rebinding 无效）

**写入与 KEK 迁移串行化（D42，执行期裁定）。** 凭证写入者（`insert`、`replace_sealed`、seed 导入）在写入事务内先 `SELECT active_kek_id FROM kek_state WHERE id = 1 FOR SHARE`，核对 `sealed.kek_id == active_kek_id`，不等即 `CredentialRepoError::StaleKek`（不写、不 bump）；KEK 迁移（`request_rotation`、`activate`、`finish`）一律"先锁后查"：先 `SELECT … FOR UPDATE` 锁 `kek_state`，再以独立语句检查前置条件并修改（READ COMMITTED 下，`UPDATE … WHERE NOT EXISTS (…)` 在等到行锁后不会以新快照重算子查询，所以门槛与"仍有旧 KEK 行"的检查必须放在加锁之后的新语句里）。实例注册按同一规则持 `FOR SHARE`：与 `activate` 的 `FOR UPDATE` 互斥，故要么 `activate` 的门槛看见新心跳，要么注册看见新的 active KEK。由此关闭两个竞态：`finish` 与仍用旧 KEK 的写入者之间、`activate` 与不持有目标 KEK 的新注册实例之间

**写入口径（D41，执行期裁定）。** `CredentialRepo::replace_sealed` 的签名带上已校验的所有者：

```
replace_sealed(id, expected_version, owner: &CredentialOwner { scope: ConfigScope, owner_user: Option<UserId>, kind: CredentialKind }, sealed)
```

`UPDATE … WHERE id = $1 AND version = $2 AND owner_org IS NOT DISTINCT FROM $o AND owner_user_id IS NOT DISTINCT FROM $u AND credential_kind = $k RETURNING owner_org, version`；无行即 `VersionConflict`（文档写作"no row matches id/version/owner"），不写、不 bump revision。`update_payload` 传入的就是它校验所用的 scope、owner_user 与 kind，不再由调用方另报。原因：只按 `id + version` 更新时，用 Global 作用域声称更新一条组织凭证，校验按调用者声称的作用域通过，却把外部引用写进了组织行（安全评审 HIGH）。并发 `replace_sealed(id, 1)` 两次恰好一个 `Ok(2)`、一个 `VersionConflict`，revision 只 bump 一次

**明文缓存（§5.3）。** 解密后的明文放 `app::secrets::PlaintextCache`（moka，TTL 300s、容量 10 000（取值来自计划 §5.3 与 Task 14 接口；P1 没有生产调用方，P2 接入 `CredentialService` 时由引导配置提供），键 `(CredentialId, version)`），值是 `Zeroizing<Vec<u8>>`；更新成功后按 id 驱逐该凭证所有版本。TTL 同时限定一次回滚到旧版本密文后旧明文的重新缓存窗口

## Alternatives Considered

**整库透明加密（TDE）或磁盘加密代替信封**。保护不到备份与副本之外的 SQL 读取路径，也无法做到按租户 crypto-shred

**每个租户共用一个 DEK**。DEK 泄露波及整个租户，轮换需要重新加密全部密文。按记录的 DEK 把轮换变成只改 `wrapped_dek` 的廉价操作

**KEK 直接加密正文**。KEK 轮换要重写全部密文，也无法证明"不触碰密文"

**把 `version` 放进记录 AAD**。可防 DB 写入者把行回滚到旧版本，但每次 rewrap 与更新都要重新加密正文。当前不做，见 Consequences

**轮换门槛只数 ready 的实例**。存活但暂时 not ready 的实例恢复后会遇到解不开的 DEK，违背"任何心跳未过期的实例都不会遇到解不开的 DEK"

**只靠调用方传入的作用域做更新校验**。见 D41，已被安全评审否决

## Consequences

Benefits:

- 备份与副本只含密文，KEK 在外部 secret manager，丢失 KEK 才会丢失凭证；轮换时密文不动
- 组织管理员借网关身份读 secret 的路径在写入口径与建连口径各有一道检查

Costs:

- 记录 AAD 不含 `version`：能写 DB 的人可以把一条记录回滚到它的旧密文版本。这是设计的取舍，P2 起的威胁模型要写明，缓解依赖 DB 权限与审计
- `hkdf` 的 PRK 与部分中间明文缓冲未擦除，只有 `SecretValue`、`Zeroizing` 包裹的值会清零，残余列表由阶段终审（P1 Task 29 之后的整分支评审）写入文档
- KEK 丢失等于该 KEK 包裹的全部凭证不可恢复，KEK 必须存放在有备份的外部 secret manager 中，灾备见设计 §13
- 云后端（AWS/GCP/Azure KMS 与 Secret Manager、Vault、CyberArk）依赖真实凭证的 live 验收（计划 D31），未跑过 release 模式前其行保持"实现中"
