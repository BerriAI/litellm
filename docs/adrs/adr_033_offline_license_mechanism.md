# ADR 033: 授权为 Ed25519 签名的离线授权文件，FeatureId 注册表是受控能力的唯一清单

Status: Accepted **[设计方决定]**

## Context

设计 §14 ADR-030；设计 §8.17（授权机制，全部小节）、§8.16（授权后台任务）、§8.12（启动顺序中的 `license_evaluation`）、§9（授权表）、附录 A.3.12。P6 计划 D5 至 D9、D25、D26、D32、D35、D41 与 E-T3-1、E-T7-1、E-T10-1、E-T11-1、E-T12-1、E-T13-1、E-T13-2、E-T14-1、E-T15-1、E-T30-1、E-T30-4、E-T31-1。实现位置：`crates/domain/src/license/`（`FeatureId` 注册表、`entitled`、`classify_write`、授权文档、吊销列表、生效选择、limits、时钟与状态机）、`crates/infra-license/`（`TrustedKeys`、信封验签）、`crates/license-signer/`（离线签发）、`crates/ports/src/license.rs`（`LicenseVerifier`、`LicenseRepo`）、`crates/infra-postgres/src/license.rs`、`crates/app/src/license/`（`LicenseService`、`LicenseEvaluator`、`LicenseHandle`、`Gate`、后台任务）。

旧系统用一个全局布尔量 `premium_user` 控制商业能力，约 288 处检查点分散在 41 个文件里，另有 `require_enterprise_license` 与直接读取环境变量的变体。授权有两种来源，RSA-PSS 离线签名，或回连厂商服务。这带来四个问题。判定点太多，漏查一处就是越权或误拒。回连服务让离线与受限网络部署无法使用。一批本该永远可用的核心能力被受控。授权失效后的行为是"启动报错"或"静默跳过"二选一，没有按能力区分。

## Decision

**授权文件是离线验签的信封，系统不回连任何服务。** 信封是 UTF-8 JSON，`payload` 为 base64url 编码的原始字节，Ed25519 签名覆盖 `format ‖ 0x00 ‖ payload 原始字节`。签名输入带 domain separation 前缀，授权（`litellm-rs-license/1`）与签名吊销列表 SRL（`litellm-rs-srl/1`）使用不同前缀与不同用途的密钥，一种文档的签名不能挪用到另一种文档。验签前不解析 payload，所以不需要 JSON 规范化。不实现旧系统的计量回传。

**验签顺序（D32）。** 解析信封，要求 `format` 与期望用途一致，查 `key_id`（未知、属于 `revoked_key_ids` 或用途不符即拒），`verify_strict` 验签，随后才反序列化 payload，检查 `issued_at` 落在该 key 的签发窗口内，再检查 `crit`、`install_id` 与吊销。相对设计原文"先查签名时间窗再验签"，窗口检查移到验签之后，以保持"验签前不解析 payload"这一不变量。签发窗口是半开区间 `[from, until)`（E-T10-1），比设计原文的闭区间严格，与空窗口的拒绝规则一致，签发端用同一个验证器自检。

**公钥内嵌，私钥离线（D8、D9）。** `infra-license::TrustedKeys` 由构造函数传入，server 只调用 `TrustedKeys::embedded()`，它读取常量表和 `revoked_key_ids`。内嵌表在构造时拒绝无效或小阶公钥、同一公钥出现在多个 key_id 或两种用途下、空窗口与重复 id（E-T10-1）；内嵌表本身无效时 server 退回空集合并记 ERROR，不阻止启动。测试公钥由 test-suite 从固定种子构造后注入，发布代码里不存在测试公钥，也没有 `cfg` 或环境变量形式的测试开关。生产公钥未提供前内嵌表为空，任何授权验签失败，系统处于 community（L-1）。私钥放在支持 Ed25519 的 HSM 中，经 PKCS#11（`cryptoki`，机制 `CKM_EDDSA`）访问，`license-signer` 只提供这一种签名器，不提供软件私钥签名器，并拒绝可导出或非敏感的私钥（同时要求 `CKA_EXTRACTABLE=false`、`CKA_NEVER_EXTRACTABLE=true`、`CKA_SENSITIVE=true`、`CKA_ALWAYS_SENSITIVE=true`）。`xtask license sign|srl-sign|verify` 调用它，签名前预检 key 的用途与文档类型一致，并要求签名使用的 key 与内嵌条目完全相等（E-T11-1）。CI 的 `xtask license-keys --check` 比对内嵌条目与 `config/license/production-keys.toml` 的完整条目，并以公钥指纹与文本扫描两层拦截测试公钥进入内嵌表，同时检查 `litellm-server` 的依赖闭包不含 signer。

**`FeatureId` 注册表是受控能力的唯一清单。** `domain::license::FeatureId` 的每个变体带稳定字符串 id、`unlicensed_behavior`（`block_request`、`deny_new_config`、`skip_with_alert` 三种之一）、依赖与作用域。判定是两个纯函数，运行时 `entitled(eval, feature)` 与管理写入 `classify_write(feature, before, after)`（Create、Expand、Neutral、Narrow、Disable、Delete），app 层的 `Gate::runtime` 与 `Gate::check_write` 是它们唯一的调用入口，handler 里不出现授权判断。一组冻结的核心能力永不受控（§8.17.2），失去授权不影响数据（L-2），收窄与删除受控配置恒允许（L-4）。

**评估与发布（D5、D6、D7）。** 授权评估与身份配置都不进入 `Snapshot` 结构体：`LicenseEvaluator` 订阅 `SnapshotHandle::subscribe_invalidations()`，全局失效时从 PG 重读，每 60 秒重算一次，结果经 `LicenseHandle`（`ArcSwap`）发布，请求路径的检查是一次位集查询。语义与"随配置快照发布"等价（同一 revision 驱动），并且不修改 P1 的快照加载器。评估失败保留上一次评估，只写 WARN。时间源只用 PG 的 `transaction_timestamp()`，`t_eval = max(pg_now, high_water_at)`，高水位由选主任务 `license_clock_tick` 每 5 分钟推进，回拨判定与高水位更新的规则只在 `domain::license::clock`。状态写库由选主任务 `license_state_record` 执行：只在库中状态等于评估所用快照的 `from` 时写入，同一事务写 `license_state`、`audit_log` 与 `license` outbox，不一致则什么都不写，多实例因此只会写一次。测试不偏移 PG 时间，授权文件的有效期以测试库读出的时间为基准构造。

**生效选择与吊销。** 在全部验签通过、未吊销、`install_id` 匹配、满足 `min_srl_sequence` 且 `not_before` 已到的授权中，取 `issued_at` 最新的一份，`issued_at` 相同取较大的 `license_id`，不合并 features。选择按候选逐个判定，候选的 id 取自已签名的 payload，不用独立字段在映射表里查找，伪造的同 id 候选因此无法绕过签名校验（E-T3-1）。SRL 是全量列表，`sequence` 单调递增，同序号同信封是无操作，同序号不同信封或更小序号视为回滚并拒绝；被吊销的授权没有宽限期，从 `max(revoked_at, 导入时刻)` 起无效。key 泄露只能靠发布新版本二进制把它列入 `revoked_key_ids`，不能靠 SRL，因为持有泄露 key 的攻击者可以伪造 SRL。

**limits 只约束受控通道（D41）。** `license_usage` 的计数在任何授权状态下都随实体写入维护，community 下不执行限制，保证导入授权时计数正确。计数在实体写事务内更新，锁顺序为实体行、用量行（按名称升序）、`license_state`。SCIM 与 SAML 等受控通道的开户硬拒绝，管理 API 与平台 OIDC 的越线只进入 `over_limit` 并设置 `over_limit_since`，核心创建永不因此被拒，30 天宽限期结束后所有 `FeatureId` 按未授权处理。每日对账任务重新计数并清除已回到上限以内的 `over_limit_since`。

**受控集成的 outbox 延迟投递归 P8（D26）。** P6 没有任何集成投递 worker，`event_outbox` 的 `feature_id` 与 `deferred_unlicensed` 列和投递侧逻辑随 P8 首个受控集成一起落地，P8 必须经 `Gate::runtime` 判定。无消费者的列是死 schema。P6 提供 `entitled()` 与 `Gate`。

## Alternatives Considered

**回连厂商服务做在线校验**。离线与受限网络部署无法使用，网络故障会变成授权故障，违反"授权状态不能让核心能力不可用"（L-1）。在线校验还需要计量回传，这是旧系统明确要去掉的行为。

**用共享密钥做 HMAC**。验签需要的密钥就是签发需要的密钥，发布到客户环境的二进制里一旦有这把密钥，任何人都能签发授权。Ed25519 让二进制里只有公钥（L-6），私钥可以留在 HSM 里不出现在任何构建产物中。

**按能力分散布尔量**。这正是旧系统的失败模式，每新增一个受控能力就多一个布尔量与多处检查点，没有人能穷举哪些能力受控，也无法对"失去授权后的行为"做矩阵测试。唯一的注册表让评审与测试可以逐个 id 穷举，三种 behavior 的写入矩阵在 domain 层对全部 42 个 id 做纯函数测试。

**把授权评估结果放进配置快照结构体**。要修改 P1 的快照加载器与它的重载路径，并且让授权评估与快照的一致性读取耦合在一起。单独订阅同一 revision 流得到相同的语义，改动范围只在新增代码里。

**让每个实例写库状态迁移**。N 个实例会重复写审计与告警，或者互相覆盖。选主加 fencing 加"库中状态等于 `from` 才写"的比较，使迁移只被记录一次。

## Consequences

Benefits:

- 受控能力只有一个清单，判定是纯函数，授权失效的行为按特性分别规定并可被矩阵测试穷举
- 发布二进制里只有验签公钥，没有签发私钥、签发工具与测试公钥，由 CI 的三项检查固化
- 授权状态的任何变化都不会让核心能力不可用，也不会改动数据，L-1 与 L-2 有回归集（`app::license::{l1_core_capabilities_survive_every_license_state, license_loss_never_mutates_data}`）

Costs:

- 离线模式下吊销只有在部署方导入 SRL 后才生效，实际约束靠短有效期授权兜底（推荐订阅类授权不超过 1 年）
- 离线授权无法对抗拥有 DB 超级用户权限并有意篡改全部追加表的运营者，高水位与回拨检测只能发现意外或随意的回拨
- 生产公钥由用户提供，在提供之前 `xtask license sign` 拒绝所有 key，server 把任何授权当作无效，P12 的发布门禁要求内嵌表非空
- PKCS#11 签发路径在无 token 的环境里没有真实运行过，`xtask::license::pkcs11_sign_roundtrip` 按 live 用例在环境变量缺失时跳过，登记在 live 验收欠账
- 受控集成的延迟投递与补投推迟到 P8，在此之前授权状态对集成没有运行时效果
