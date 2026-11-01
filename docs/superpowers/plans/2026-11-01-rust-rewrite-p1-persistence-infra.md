# P1 持久化、配置快照与基础设施 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `litellm-server` 按设计 §8.12 的启动顺序（授权评估除外，P6 插入）启动并 ready：引导配置 → secret 后端与 KEK → PG 与 `schema_meta` → Redis → LISTEN → 一致性快照（价格目录 last-good、业务配置、范围化 revision）→ 积压通知 → 选主调度器 → 监听端口；同时交付出站 HTTP 与 `UrlPolicy`、云凭证链、9 个 secret 后端、信封加密与 KEK 轮换、目录版本与刷新、Redis 基础、tokenizer、JSON 日志脱敏与 `/health/*`。

**Architecture:** 本阶段新建 12 个 crate：`litellm-ports`、`litellm-app`、`litellm-infra-{postgres,redis,secrets,cloud-auth,http,catalog,tokenizer,telemetry}`、`litellm-api-http`、`litellm-server`（`crates/infra-catalog/` 目录已存在，只有数据文件）。纯规则（持久化 serde 形态、凭证结构校验、`SecretRef` 语法、目录文档解析与完整性）进 domain；ports 定义 trait 与跨层数据；app 编排快照重载、调度器、KEK 轮换、目录刷新、seed 与就绪状态；infra 只做 IO；server 是唯一组合根，按 §8.12 顺序装配。`scripts/schema.sql` 是唯一 DDL，删除重建，`schema_meta` 由同一文件写入。

**Tech Stack:** Rust 1.98.0（edition 2024）；sqlx 0.8.6（`postgres`、`runtime-tokio`、`tls-rustls-ring-native-roots`、`macros`、`uuid`、`json`、`rust_decimal`，`default-features = false`，与本机 sqlx-cli 0.8.6 一致）、uuid 1、tokio 1（`rt-multi-thread`、`macros`、`time`、`net`、`signal`、`sync`、`process`）、tokio-util 0.7、axum 0.8.9、tower 0.5、tower-http 0.6（`limit`、`cors`）、hyper 1、hyper-util 0.1.20、reqwest 0.13（`rustls`、`http2`、`stream`，`default-features = false`）、rustls 0.23、http 1、url 2.5.8、ipnet 2、redis 1.8.0（`tokio-comp`、`cluster-async`、`connection-manager`、`script`）、moka 0.12.16（`future`）、arc-swap 1、im 15.1、aes-gcm 0.10、hkdf 0.12、sha2 0.10、hex 0.4、zeroize 1、base64 0.22、crc32c 0.6.8、flate2 1、tracing 0.1、tracing-subscriber 0.3（`json`、`env-filter`、`registry`、`fmt`）、aws-config 1.9.0、aws-sigv4 1.5.1、aws-credential-types 1.3.0、gcp_auth 0.12.7、azure_core 1.0.0、azure_identity 1.0.0、tiktoken-rs 0.12.0、clap 4；P0 已有依赖不变。外部服务：本机 PostgreSQL 16（共享）、Redis 7.x。

**Spec:** `docs/superpowers/specs/2026-10-31-rust-rewrite-design.md`（P1 覆盖：§4.1、§5.3、§7.3.5、§8.8、§8.9（日志）、§8.12、§8.13、§8.14、§8.16（框架）、§9（基础表）、§12（http、cloud-auth、secrets、redis、cache-memory、catalog、tokenizer 行）、§13.1（PG 持久性前提）、附录 A.3.5、A.2 `/health/*`、设计 ADR-006/007/013/020/025/026；§3、§5.2 为约束）。路线图：`docs/superpowers/plans/2026-11-01-rust-rewrite-roadmap.md` 的 P1 节与全部 P1 carry。参考源（只读）：`/Users/aidenpan/RustroverProjects/litellm`（`main` = `a713ed6bab`），下文以 `REF/` 表示，`REF/rs/` 表示 `REF/litellm-rust/crates/`。

## Global Constraints

- 工具链 `1.98.0`、edition 2024；**一切 cargo 命令带 `--profile release-fast`**（`[profile.release-fast]` 已在根 `Cargo.toml`）。
- **唯一测试入口** `cargo test --profile release-fast --test test_suite`（package `litellm-test-suite`）；测试只在 `tests/test_suite/`；生产代码无 `#[cfg(test)]`；测试临时目录在 `dist/test_suite/<用例名>/`。
- **不用模拟数据**：PG 与 Redis 一律是真实服务（§11）；目录用真实 `crates/infra-catalog/data/model_prices_and_context_window.json` 及其派生（删改条目）；外部 secret 后端用用户提供的真实凭证；本地 HTTP 测试服务器只提供真实目录文件或用于证明"连接从未到达"，不伪造 provider 业务响应。可替换的只有 `Clock`、`IdGen`（§11）。
- 每个库 crate 根 `#![deny(warnings)]`、`#![forbid(unsafe_code)]`；`cargo clippy --profile release-fast --workspace --all-targets -- -D warnings`；生产代码禁止 `unwrap/expect/panic!/todo!/unreachable!`、禁止 `let _ = fallible()`、禁止索引切片（workspace lints 已配置）。
- **SQL**：只用 `sqlx::query!`/`query_as!`/`query_scalar!`（编译期校验，`clippy.toml` 已禁止非宏形式与 `raw_sql`）；禁止动态拼接 SQL、禁止 `SELECT *`；离线元数据 `.sqlx/` 入库，门禁跑 `cargo sqlx prepare --check`（经 `xtask sqlx-prepare --check`）。
- **DDL**：`scripts/schema.sql` 是唯一 DDL（SSOT）；**无 `migrations/` 目录、不用 `sqlx migrate`**；所有环境删除重建；顺序固定为"先改 `schema.sql` → 重建库 → 改 Rust 结构 → `cargo sqlx prepare`"；DDL 与代码同一提交，含 DDL 的提交用 `chore(db): <subject>`（同一任务另有代码提交时，DDL 与其依赖的代码放进这一个 `chore(db)` 提交）。
- **分层**：按 §5.2 白名单；新 crate 同步加入根 `Cargo.toml` 的 `members`；`cargo run --profile release-fast -p xtask -- deps` 必须零违规（infra 之间只允许依赖 `infra-http`、`infra-cloud-auth`、`infra-secrets`）。
- **出站**：reqwest 只在 `litellm-infra-http` 中构建（`clippy.toml` 禁令）；全部 secret、KMS、目录与业务出站经 `infra-http` 与 `UrlPolicy`。
- **持久化 serde 类型**禁止 `#[serde(untagged)]`、internally tagged（`tag = …`）与 `flatten`（`arbitrary_precision` 下经内部缓冲的数字无法反序列化）；金额与数量序列化为十进制字符串。
- **测试环境**：PostgreSQL 16 本机共享（Homebrew，socket `/tmp`，端口 5432）——只使用名称匹配 `^litellm_rust_[0-9a-f]{8}_(dev|tpl|t_[0-9a-z]{26})$` 的数据库，绝不读写、修改或删除其他库（`LITELLM_TEST_PG_ADMIN_URL` 指向的维护库只被 `createdb`/`dropdb` 用来建删上述命名的库）；连接只经该环境变量（不在仓库中写入任何凭证）。Redis 只经 `LITELLM_TEST_REDIS_URL`，测试键一律带 `lgwtest:<wstag>:` 前缀。PG 与 Redis 缺失 → 测试失败；云凭证类依赖缺失 → `local` 模式记录跳过、`release`/`record` 模式失败（§11）。
- **已就绪的本机环境（控制方于 2026-11-01 准备，经用户同意）**：角色 `litellm_rust`（LOGIN、CREATEDB，非 superuser、非 CREATEROLE）；维护库 `litellm_rust_test`（属主 `litellm_rust`，不在受管命名正则内，测试代码不得删除它）；`LITELLM_TEST_PG_ADMIN_URL=postgres:///litellm_rust_test?host=/tmp&port=5432&user=litellm_rust`；Redis 为 Homebrew 8.10.3 单节点 `redis://127.0.0.1:6379`（仅监听本机）——本机接受 8.x，测试只使用 Redis 7.0 已有的命令，生产目标仍按 adr_007 为 7.2；环境变量写在未入库的 `test-env.local.sh`（已加入本地 git exclude），实施时 `source` 之。
- **编译纪律**：迭代期只用 `cargo check --profile release-fast -p <crate>`；每个任务红、绿各跑一次过滤测试；同一时刻只有一个编译（本机还有其他项目在编译）；阶段末一次全量 clippy + build + test。
- 提交：`<type>(<scope>): <subject>` + 空行 + 正文 + 空行 + `Co-Authored-By: Claude Opus 4.6 <noreply@anthropic.com>`；subject 首字母小写；只在本地 `feature/rust-rewrite` 提交，不 push。
- `enterprise/` 代码不得阅读或移植；不得引入 Python（`xtask zero-python`）。

**编译次数预算**：每个代码任务"红、绿"各一次过滤测试（Task 1–27 共 27 个任务，约 54 次增量编译）；Task 5 起凡新增或修改 `query!` 的任务另跑一次 `xtask sqlx-prepare`（只做 `cargo check`）；Task 26、27 的服务端子进程测试前各多一次 `cargo build --profile release-fast -p litellm-server`（共 4 次，原因：test-suite 按 §5.2 不得依赖 server，只能运行其二进制）；Task 28 不编译；Task 29 全量 clippy 1 + build 1 + test 1 + llvm-cov 1（domain 100% 覆盖，同 P0）+ release 模式 live 组 1（复用已编译产物）。超出时在该任务提交正文写明原因。

## Review Focus

设计隐含、主路径测试不会自然覆盖、最可能伤到使用者的五类情况，已作为测试加入所属任务：

1. **LISTEN 连接被悄悄断开（PgBouncer 重启、网络闪断）期间有写入**：期望立即清空缓存并停止 ready，重新订阅后全量重载、不漏任何变更。→ Task 9 `change_committed_right_after_resubscribe_is_never_missed`（20 轮）。
2. **`arbitrary_precision` 的副作用**：开启后其他 JSON 数字路径（`LimitPolicy` 的数字预算、jsonb 往返、外部标记枚举中的数字）必须仍可读。期望：全部仍可反序列化，精度不丢。→ Task 2 `limit_policy_numeric_budget_still_parses`、`usage_detail_round_trips_under_arbitrary_precision`。
3. **IP 字面量的各种写法与 DNS rebinding**：`http://2130706433/`、`http://0x7f000001/`、`http://0177.0.0.1/`、`http://127.1/`、`[::ffff:127.0.0.1]`、`64:ff9b::a9fe:a9fe`、解析到环回的主机名。期望：全部在建连前被拒，本地监听器收不到连接。→ Task 11 `ip_literal_encodings_are_normalized_and_denied`、`resolver_rejects_names_resolving_to_private_ips`。
4. **KEK 轮换时有实例心跳过期或稍后重新加入**：期望门槛只数"未过期且 ready"的实例；之后加入但未加载 active KEK 的实例拒绝启动，而不是解不开 DEK。→ Task 19 `stale_instances_are_ignored_by_gate`、`instance_without_active_kek_refuses_to_start`（Task 26）。
5. **锁连接断开时旧 leader 正持有围栏事务**：期望新 leader 的 epoch 递增等待旧事务提交，之后旧 leader 的下一个事务被拒。→ Task 18 `epoch_bump_waits_for_in_flight_fenced_tx`。

---

## P1 退出条件 → 测试

| 路线图退出条件 | 证明它的测试（任务） |
|---|---|
| revision 递增与回滚 | `infra_postgres::revision::bump_increments_only_its_scope`、`rolled_back_bump_does_not_advance_or_notify`（Task 7）；`app::config_reload::revision_increment_and_rollback_converge`（Task 9） |
| LISTEN 断线重连后先订阅再快照 | `infra_postgres::snapshot::terminated_listener_reports_lost`（Task 8）；`app::config_reload::listen_reconnect_resubscribes_then_full_reloads`、`change_committed_right_after_resubscribe_is_never_missed`（Task 9） |
| 局部重载不跳过其他组织 | `app::config_reload::partial_reload_does_not_skip_other_orgs`（Task 9） |
| KEK 轮换门槛 | `app::kek_rotation::rotation_waits_until_every_ready_instance_has_new_kek`、`stale_instances_are_ignored_by_gate`（Task 19） |
| `schema_meta` 不一致拒绝启动 | `infra_postgres::schema::tampered_schema_meta_is_rejected`（Task 5）；`server::startup::schema_mismatch_refuses_to_start`（Task 26） |
| 两个 leader 交错时旧 leader 被 `leader_epoch` 拒绝 | `infra_postgres::jobs::old_leader_transaction_is_rejected_after_takeover`、`epoch_bump_waits_for_in_flight_fenced_tx`（Task 18） |
| 附录 A.3.5（9 个 secret 后端） | local/env：Task 13；aws_secret_manager、aws_kms、google_secret_manager、google_kms、azure_key_vault：Task 16；hashicorp_vault、cyberark：Task 17；custom：不适用（D18）；Azure AD token provider、RDS IAM token：Task 12 |
| 附录 A.2 `/health/*` | `api_http::health::*`（Task 25）；`server::startup::*`（Task 26）；P1 验收的 6 行见 D24 |

§11 测试表中由 P1 负责的行：「低版本行更新…局部重载不得跳过其他组织变更…」（Task 7、9）、「吊销 key 后 LISTEN 断线重连」的 LISTEN 部分（Task 9；key 部分在 P2）、「KEK 轮换」与「KEK 轮换时有实例未加载新 KEK」（Task 19）、「两个 leader 交错」（Task 18）、「crate 依赖检查」（Task 29 门禁复跑）。

**本地无法测试、推迟到 adr_007 基准环境（P12 灾备演练）的项**：同步副本丢失时提交阻塞 → 持久化探针超时 → ready=false 并暂停新调用；故障切换到同步副本后已确认提交不丢；PITR 恢复门禁。本地只验证可本地证明的部分（Task 6）：`durability = sync_replicated` 时单节点不 ready、业务连接从不降低 `synchronous_commit`、探针确实是分配 xid 的写事务。

---

## 文件结构

```
/
├── Cargo.toml                         # members += 12 个新 crate；workspace 依赖（见 Tech Stack）
├── .cargo/config.toml                 # 新：[env] SQLX_OFFLINE = "true"
├── .sqlx/                             # 新：sqlx 离线元数据（入库）
├── config/litellm.example.toml        # 新：引导配置示例（含 PG 持久性前提说明）
├── scripts/schema.sql                 # 新：唯一 DDL
├── crates/
│   ├── util/src/{secret.rs*, compress.rs}            # *SecretValue 加 ZeroizeOnDrop；gzip 工具
│   ├── domain/src/
│   │   ├── usage/{mod.rs*, detail.rs*}, cost/{meter.rs*, apply.rs*, catalog.rs}, billing/{operation.rs*, settlement.rs*},
│   │   ├── state/api_key.rs*, ids.rs*（InstanceId）
│   │   ├── serde_pairs.rs             # 枚举为键的 map ↔ [key, value] 数组
│   │   ├── secret_ref.rs              # secret:// 语法
│   │   └── credential.rs              # credential_kind 与结构校验
│   ├── ports/src/{lib.rs, clock.rs, config.rs, catalog.rs, jobs.rs, ops.rs, secrets.rs, credentials.rs, tokenizer.rs}
│   ├── app/src/
│   │   ├── lib.rs
│   │   ├── config/{mod.rs, snapshot.rs, reloader.rs, seed.rs}
│   │   ├── catalog/{mod.rs, refresh.rs}
│   │   ├── jobs/{mod.rs, scheduler.rs}
│   │   ├── secrets/{mod.rs, credentials.rs, kek.rs}
│   │   └── ops/{mod.rs, heartbeat.rs, readiness.rs}
│   ├── infra-postgres/{build.rs, src/{lib.rs, error.rs, ids.rs, schema.rs, pools.rs, durability.rs, revision.rs, snapshot.rs, listener.rs, catalog.rs, credentials.rs, jobs.rs, instances.rs, kek.rs, seed.rs}}
│   ├── infra-redis/src/{lib.rs, config.rs, keys.rs, client.rs, script.rs, error.rs}
│   ├── infra-http/src/{lib.rs, policy.rs, resolver.rs, client.rs, error.rs}
│   ├── infra-cloud-auth/src/{lib.rs, cache.rs, aws.rs, gcp.rs, azure.rs, rds.rs, error.rs}
│   ├── infra-secrets/src/{lib.rs, resolver.rs, cache.rs, envelope.rs, keyring.rs, plaintext_cache.rs, error.rs,
│   │                      backends/{mod.rs, env.rs, aws_sm.rs, aws_kms.rs, gcp_sm.rs, gcp_kms.rs, azure_kv.rs, vault.rs, cyberark.rs}}
│   ├── infra-catalog/{data/…(已有), src/{lib.rs, embedded.rs, remote.rs}}
│   ├── infra-tokenizer/src/{lib.rs, tiktoken.rs, error.rs}
│   ├── infra-telemetry/src/{lib.rs, logging.rs, redact_layer.rs}
│   ├── api-http/src/{lib.rs, ops.rs, inbound.rs}
│   └── server/src/{main.rs, cli.rs, config.rs, startup.rs, signals.rs, hot_reload.rs}
├── xtask/src/{db.rs, catalog_sync.rs}  # + main.rs/lib.rs 子命令
└── tests/test_suite/
    ├── ENVIRONMENT.md                 # 本地服务与环境变量说明
    ├── src/{lib.rs*, env.rs, live.rs, pg.rs, redis.rs, http_fixture.rs, server.rs}
    ├── fixtures/{persist/*.json, tokenizer/{o200k,cl100k}_texts.jsonl, tokenizer/SOURCE.md}
    └── suite/{harness.rs, domain/{persist.rs, credential.rs, catalog_doc.rs},
               infra_postgres/{mod.rs, schema.rs, pools.rs, revision.rs, snapshot.rs, catalog.rs, credentials.rs, jobs.rs, instances.rs},
               app/{mod.rs, config_reload.rs, credentials.rs, scheduler.rs, kek_rotation.rs, catalog_refresh.rs, seed.rs},
               infra_http/{mod.rs, policy.rs, client.rs}, infra_cloud_auth.rs, infra_secrets/{mod.rs, resolver.rs, envelope.rs, live_cloud.rs, live_vault_cyberark.rs},
               infra_redis.rs, infra_tokenizer.rs, infra_telemetry.rs, api_http.rs, server/{mod.rs, startup.rs, config.rs, roles.rs, seed.rs},
               xtask/{db.rs, catalog_sync.rs}}
```

依赖边（全部在 §5.2 白名单内）：`ports → domain, util`；`app → ports, domain, util`；`infra-postgres → ports, domain, util`；`infra-redis → ports, util`；`infra-http → util`；`infra-cloud-auth → infra-http, util`；`infra-secrets → infra-http, infra-cloud-auth, ports, domain, util`；`infra-catalog → infra-http, ports, domain, util`；`infra-tokenizer → ports`；`infra-telemetry → util`；`api-http → app, domain, util`；`server → 全部`；`xtask → domain, infra-catalog, infra-http`（Tool 层允许，D28）；`test-suite → 除 server 外全部 + xtask`。

## 设计方决定（**[设计方决定]**，用户已授权；均在对应任务中落地，Task 28 回写设计或路线图）

| # | 决定 | 依据 / 理由 | 任务 |
|---|---|---|---|
| D1 | 测试不用 testcontainers（本机无 Docker）：使用本机共享 PG16 中按工作树标签命名的独立库 `litellm_rust_<wstag>_{dev,tpl,t_<ulid>}`（`wstag` = 工作树绝对路径 sha256 前 8 hex），每个用例从模板库克隆一库、结束即删；Redis 用键前缀 `lgwtest:<wstag>:<case>:<ulid>:` 隔离 | §11 要求真实 PG/Redis；用户环境事实；不同 worktree 互不干扰 | 1、5 |
| D2 | PG、Redis 是必需依赖（不可达即测试失败）；云凭证、远程网络、Redis Cluster、Vault/CyberArk 实例是 live 依赖：`LITELLM_TEST_MODE` 缺省 `local` 时缺失即写 `dist/test_suite/skipped.tsv` 并跳过，`release`/`record` 时失败 | §11"缺凭证在本地标 skipped 并列出原因，不能算通过；发布模式返回非零" | 1 |
| D3 | ULID 实体 id 在 PG 中为 `uuid` 列（`Uuid::from_u128(ulid.0)` 无损互转，转换函数只在 `infra-postgres::ids`） | P0 计划把列类型留给 P1；`uuid` 16 字节、可索引 | 5 |
| D4 | 状态与枚举列用 `text` + `CHECK`；Rust 侧映射为 domain 的 `as_str()`/`FromStr`（domain 不依赖 sqlx），并有"`as_str` 与 serde 名一致"的测试 | 分层：domain 无 IO 依赖 | 2、5 |
| D5 | 持久化 JSON 形态：外部标记、`snake_case`；以枚举为键的 map 序列化为按键排序的 `[key, value]` 数组；`Decimal`/`Money`/`Quantity` 为字符串；结构体 `#[serde(default, deny_unknown_fields)]`（缺字段按默认读，未知字段拒绝——回滚到旧二进制时宁可恢复失败告警，也不静默丢计量）；Usage 形态只做加法变更，且"能读新字段的版本"先于"写新字段的版本"发布 | 路线图 M5 carry；§13 同 schema 内二进制可互相回退 | 2 |
| D6 | workspace `serde_json` 增加 `arbitrary_precision`，`rust_decimal` 增加 `serde-arbitrary-precision` | carry：目录价格字面量保持原文；`Number::to_string()` 返回原字面量，`parse_price` 精确 | 2 |
| D7 | 目录条目失败隔离：单条目降级失败（`PriceError` 或非对象）只排除该条目并记入 `LoadReport.failed`，查找该模型视为"目录无此条目"（计价进入 `price_missing`，不按 0）；整版拒绝只由整体格式错误与完整性策略触发，完整性按**成功降级的条目数**计（至少 50、相对上一 active 版本收缩不超过 50%） | carry"条目失败隔离 vs 版本拒绝"；§8.8 完整性沿用官方 `REF/rs/model-catalog-refresh/src/policy.rs` | 4 |
| D8 | 目录文档解析、精确/大小写不敏感查找、能力字段与完整性规则是纯函数，放 `domain::cost::catalog`；gzip 放 `util::compress`；`infra-catalog` 只负责内嵌字节与远程拉取 | §5.2：ports/infra-postgres/xtask 都需要这些规则而不能互相依赖；单一实现 | 4、10 |
| D9 | 首次启动（该 `doc_kind` 无 active 版本）在同一事务中激活内嵌快照并递增 `global` revision；此后 active 只由选主的刷新任务（P10 起另有管理 API）改变 | §8.8"只有 DB 中标记为 active 的版本被使用" | 10 |
| D10 | `schema_meta` hash = `scripts/schema.sql` 原始字节的小写 hex sha256；文件末尾以 psql 变量 `:'schema_sha256'` 写入 `schema_meta`；`infra-postgres/build.rs` 编译期嵌入同一 hash；xtask 独立计算并由测试比对两者一致（xtask 不依赖 infra-postgres，避免 `.sqlx` 过期时 xtask 无法编译） | §8.12 启动校验；DDL SSOT | 5 |
| D11 | `xtask db-reset <name>`、`xtask sqlx-prepare [--check]` 封装删库重建与 prepare（dev 库为 `litellm_rust_<wstag>_dev`）；`.cargo/config.toml` 设 `SQLX_OFFLINE = "true"`；sqlx 取 0.8.6 与本机 sqlx-cli 一致 | 用户 DDL 规则的固定流程；避免 CLI 与库版本不配 | 5 |
| D12 | `postgres.durability = "sync_replicated"`（默认）\| `"single_node_dev"`：前者要求 `synchronous_standby_names` 非空且 `synchronous_commit ∈ {on, remote_write, remote_apply}`，否则不 ready（`postgres` 检查 = `sync_replication_unavailable`），后者启动时 WARN；持久化探针 = 一个调用 `pg_current_xact_id()` 的空写事务（分配 xid，提交需等待同步副本确认），超时 2s，最多每 5s 执行一次 | §4.1、§13.1"同步副本不可用时暂停新调用"；默认值偏安全 | 6 |
| D13 | Redis 启动不可达不阻断启动与 ready（`redis` 检查 = `degraded`，后台重连）；多 key 脚本的键 hash tag 不一致时在发送前拒绝（`CrossSlot`） | §8.12"失败按 §8.2 降级"、§4.1 Redis Cluster 约束 | 22、25 |
| D14 | NOTIFY 频道 `litellm_config`，payload `{"scope":"global","revision":N}` 或 `{"scope":"org","org_id":"<ulid>","revision":N}`；重载规则见 Task 9；`config_sync.check_interval` 默认 60s、`config_sync.deadline` 默认 120s | §8.12、§8.1 | 7、9 |
| D15 | 新增 port：`InstanceRegistry`、`KekStore`、`WrappedDekRepo`、`SeedRepo`、`JobRunRepo`、`CredentialRepo`（§5.2 表中未列方法集）；新增表 `kek_state`、`seed_imports`、`price_override_versions` 的种子行 | §8.13、§8.12 需要它们，§9 未列 | 5、15、18、19、27 |
| D16 | KEK：引导配置 `[[kek]]` 列表（`id`、`source = "secret://…"`，值为 base64 的 32 字节）；active KEK 存 DB `kek_state`，首次以列表第一项初始化；轮换门槛按"心跳未过期（`heartbeat.ttl` 默认 60s）且 ready 的实例"；实例未加载 active KEK 或任一在用 KEK 时启动失败（退出码 4） | §8.13 轮换五步；保证"任何实例都不会遇到解不开的 DEK" | 19、26 |
| D17 | 信封格式：AES-256-GCM，12 字节随机 nonce 前置；DEK 包裹 AAD = `litellm-dek-v1|<kek_id>`；凭证正文 AAD = `credential:<credential_id>`；子密钥 HKDF-SHA256，`info = litellm-subkey-v1|<purpose>` | §8.13 | 14 |
| D18 | `SecretRef` 语法见 Task 3；A.3.5 `local` = `secret://env/<VAR>`；`custom`（旧系统的用户 Python 类）记"不适用"：§2.4 不执行用户 Python，设计 ADR-031 以 webhook/CEL 取代用户代码，secret 读取在启动关键路径上，不提供 webhook 形式的 secret 后端 | §2.4、§8.13 | 3、28 |
| D19 | 云 SDK 的**凭证获取**（aws-config 的 IMDS/STS/SSO、azure_identity、gcp_auth 的元数据服务器）可使用其内置 HTTP 栈，仅限这些 SDK 的固定平台端点；所有 secret、KMS、目录与业务调用一律经 `infra-http`；不使用 vaultrs、AWS/GCP 服务 SDK（它们自建 HTTP 客户端）；连接池配置了出站代理时，`UrlPolicy` 只做 URL 与 IP 字面量检查（目标由代理解析） | §8.14"唯一 HTTP 客户端"与宿主身份的固定端点之间的边界 | 11、12、16、17 |
| D20 | `UrlPolicy` 拒绝范围（IPv4：0/8、10/8、100.64/10、127/8、169.254/16、172.16/12、192.0.0/24、192.0.2/24、192.168/16、198.18/15、198.51.100/24、203.0.113/24、224/4、240/4；IPv6：::/128、::1/128、fc00::/7、fe80::/10、ff00::/8、2001:db8::/32，`::ffff:0:0/96` 与 `64:ff9b::/96` 按内嵌 IPv4 再判）、拒绝主机名 `metadata.google.internal`、`metadata`、`instance-data`；默认不跟随重定向；带凭证的池按 `(origin, credential)` 隔离且拒绝发往其他 origin | §8.14 | 11 |
| D21 | 选主：每个任务一把会话级 advisory lock，key = `sha256("litellm-job:" + name)` 前 8 字节按大端解释为 `i64`；同一实例的全部任务锁在一条直连会话（`application_name = litellm_jobs`）；当选事务把 `job_runs.leader_epoch` 加 1；围栏 = 每个业务事务第一句 `SELECT leader_epoch … FOR SHARE` 比对 | §8.16 | 18 |
| D22 | 分区预创建与清理移到 P2（首个分区表 `spend_events`）；分区 DDL 由 `schema.sql` 中的 PL/pgSQL 函数执行，Rust 侧以静态 `query!("SELECT litellm_ensure_partitions($1, $2, $3)")` 调用 | P1 没有分区表；分区名与边界是计算值，不能在 Rust 中拼 DDL | 28（路线图回写） |
| D23 | `infra-cache-memory` 移到 P3（与 `CacheStore` port、A.3.4 local 后端一起）；HF tokenizer 移到 P5（需要它的 provider 家族） | P1 无消费方；infra 边规则禁止 `infra-secrets → infra-cache-memory`；YAGNI | 23、28 |
| D24 | P1 验收 A.2 的 6 行：`/health/liveliness`、`/health/liveness`、`/health/readiness` 的 GET 与 OPTIONS，新路径为 `/health/live`、`/health/ready`，不保留旧路径别名（§2.1 不要求路径相同）；关停中 live 与 ready 都返回 503（对等旧行为）；其余 `/health/*` 重新分配：`/health`、`/health/latest`、`/health/history`、`/health/deployment_warnings`(GET/PATCH)、`/health/readiness/details`（→ `system/dependencies`）、`/health/test_connection` → P10；`/health/backlog`、`/health/drain`、`/health/shared-status` → P3；`/health/services` → P8；`/health/license` → P6；独立端口 `/health` 与 `/metrics` → P8 | §4.1、§8.11.8、A.2-g49 | 25、28 |
| D25 | 入站：超过全局并发上限立即 503 `{"error":"overloaded"}` + `Retry-After: 1`；`/health/*` 不受并发上限；body 上限按 `Content-Length` 预检返回 413，流式 body 超限同样 413 | §4.1 | 25 |
| D26 | 引导配置热加载：每 5s 轮询配置文件 sha256；P1 只有 `log.level` 可热更新，其余字段变更记 WARN `config_change_requires_restart` 并忽略 | §8.12"文件变更热加载可热更新部分"；轮询可覆盖 K8s ConfigMap 的符号链接替换 | 26 |
| D27 | seed 只含全局 `credentials`、`model_groups`、`deployments`（P6/P8 扩展 IdP 与集成）；只在 `seed_imports` 为空时导入；之后出现不同 hash 记 WARN `seed_ignored_db_initialized`，不导入 | §8.12"首次启动导入，之后以 DB 为准" | 27 |
| D28 | `xtask catalog-sync` 依赖 `litellm-domain`（完整性规则）+ `litellm-infra-catalog`（拉取）+ `litellm-infra-http`；与刷新任务共用同一规则 | carry"xtask deps decision"；SSOT | 21 |
| D29 | 服务端测试以子进程运行预构建的 `target/release-fast/litellm-server`；support 校验二进制修改时间不早于 `crates/**`、`Cargo.lock`、`scripts/schema.sql` 中最新文件，否则失败并提示先 `cargo build --profile release-fast -p litellm-server` | §5.2 test-suite 不得依赖 server；防止测到旧二进制 | 26 |
| D30 | 退出码：0 正常；1 其他错误；2 用法或配置无效；3 `schema_meta` 不一致；4 启动依赖失败（PG 不可达、KEK 加载失败或缺失） | 运维可区分 | 26 |
| D31 | P1 退出分两层：**核心退出**（P2 入口）= 除云凭证 live 组外全部测试通过；**A.3.5 验收** = 对应后端在凭证到位后以 `LITELLM_TEST_MODE=release` 通过才记"已验收"，凭证未到位的行保持"实现中"，在 P12 parity 前补齐 | 用户决定"凭证由用户提供"；不用 mock | 29 |
| D32 | `billing_operations.settlement_contract`（`text NOT NULL CHECK (… IN ('metered','price_contract'))`）与 `settlement_basis`（`text NULL CHECK (… IN (五个值))`，仅 `resolve` 进入 settled 时为 NULL）：P1 落 domain 类型的 serde 与 `as_str/FromStr` 映射并在本计划"P2 交接"一节写定 DDL 片段，表本身在 P2 建立（其余列——租约 generation、预占外键——属于 P2） | carry；`billing_operations` 是 P2 的核心表 | 2、28 |
| D33 | `catalog_versions` 的费用上界规则表、provider spec 集合、MCP 工具价格表三列由 P3/P7 增加，并纳入版本内容 hash | 生产者在 P3/P7 | 5、28 |
| D34 | tokenizer 只提供 tiktoken（`o200k_base`、`cl100k_base`），`Tokenizer` trait 为同步方法（CPU 计算，调用方按 §5.3 决定是否 `spawn_blocking`） | §12 tokenizer 行；D23 | 23 |
| D35 | `api_keys` 在 P1 只建 id、归属、`state`、`block_reasons` 与约束（`ApiKeyState` 映射 carry），hash/prefix/`issued_at`/轮换列由 P2 增加；`credentials.owner_user_id` 的外键在 P2 建 `users` 时补 | DDL 逐阶段增长（路线图 Review Focus 第 2 条） | 5 |
| D36 | Redis Cluster 测试经 `LITELLM_TEST_REDIS_CLUSTER_URLS`（逗号分隔种子节点）live 门控 | 本机默认只有单节点 | 22 |

### 控制方裁定（计划审核时）

- D31 两层退出：接受。核心退出（不依赖云凭证）作为 P2 入口；A.3.5 云后端行在凭证到位并以 `LITELLM_TEST_MODE=release` 跑通后记为已验收，此前不阻塞 P2、阻塞 P12 对等门禁（与用户"全部凭证由我们提供"的决定一致）。
- D22/D23/D24 的路线图调整：接受，由 Task 28 回写路线图。
- Redis 8.x：本机接受（见 Global Constraints），命令集限定 7.0。

## P2 交接（本阶段写定、P2 落地的契约）

- `billing_operations` 结算列 DDL 片段（D32）：
  ```sql
  settlement_contract text NOT NULL CHECK (settlement_contract IN ('metered','price_contract')),
  settlement_basis    text CHECK (settlement_basis IN ('authoritative','proven_zero','contract_estimated','partial_evidence','unknown')),
  CHECK (state <> 'settled' OR settlement_basis IS NOT NULL OR resolved_by_resolution)
  ```
  （`resolved_by_resolution boolean NOT NULL DEFAULT false`，`resolve` 迁移置 true；P2 可替换为等价约束，但必须保证"只有人工 resolve 的 settled 行 basis 为空"。）Rust 映射使用 Task 2 的 `SettlementContract::as_str/FromStr`、`SettlementBasis::as_str/FromStr`。
- `spend_events`、`event_log` 等分区表的预创建/清理任务（D22）：`schema.sql` 增加 `litellm_ensure_partitions(parent regclass, granularity text, ahead integer)` 与 `litellm_drop_partitions_before(parent regclass, cutoff timestamptz)`，任务体经 Task 18 的 `Job` trait 注册，事务以 `fence` 开头。
- Principal 缓存失效订阅 `SnapshotHandle::subscribe_invalidations()`（Task 9）。

---
### Task 1: 本地测试环境与测试支撑（PG 独立库、Redis 前缀、live 门控）

**Files:**
- Create: `tests/test_suite/ENVIRONMENT.md`
- Create: `tests/test_suite/src/{env.rs, live.rs, pg.rs, redis.rs}`；Modify: `tests/test_suite/src/lib.rs`（模块与 `SupportError` 新变体）
- Create: `xtask/src/db.rs`（本任务只含命名与 createdb/dropdb）；Modify: `xtask/src/lib.rs`
- Modify: 根 `Cargo.toml`（workspace 依赖 `url`、`sha2`、`hex`、`redis`，`tokio` 增加 `time`、`net`、`signal`、`sync`、`process`）、`tests/test_suite/Cargo.toml`
- Test: `tests/test_suite/suite/harness.rs`；Modify: `tests/test_suite/suite/main.rs`

**Interfaces:**
- Consumes: 无
- Produces:
  - `xtask::db::workspace_tag(root: &Path) -> Result<String, XtaskError>`（canonical 绝对路径的 sha256 前 8 hex）
  - `xtask::db::DbKind { Dev, Template, Case(ulid::Ulid) }`、`xtask::db::owned_db_name(tag: &str, kind: &DbKind) -> String`（`litellm_rust_<tag>_dev`、`…_tpl`、`…_t_<ulid 小写>`）
  - `xtask::db::assert_owned_name(name: &str) -> Result<(), XtaskError>`（正则 `^litellm_rust_[0-9a-f]{8}_(dev|tpl|t_[0-9a-z]{26})$`；新变体 `XtaskError::ForeignDatabase(String)`）
  - `xtask::db::DbTarget { pub admin_url: url::Url, pub name: String }`、`DbTarget::url(&self) -> url::Url`（把 admin URL 的库名换成 `name`，保留 query 中的 `host`/`port`）、`xtask::db::create(t: &DbTarget, template: Option<&str>) -> Result<(), XtaskError>`（`createdb --maintenance-db=<admin> [-T tpl] <name>`）、`xtask::db::drop(t: &DbTarget) -> Result<(), XtaskError>`（`dropdb --if-exists --force --maintenance-db=<admin> <name>`）；两者先调用 `assert_owned_name`
  - `litellm_test_suite::env::TestEnv { pub pg_admin_url: url::Url, pub redis_url: String, pub redis_cluster_urls: Option<Vec<String>>, pub workspace_tag: String }`、`TestEnv::get() -> Result<&'static TestEnv, SupportError>`（`OnceLock`；缺 `LITELLM_TEST_PG_ADMIN_URL` 或 `LITELLM_TEST_REDIS_URL` → `SupportError::MissingService(&'static str)`）
  - `litellm_test_suite::live::{TestMode { Local, Release, Record }, mode() -> Result<TestMode, SupportError>, evaluate(mode: TestMode, test: &str, missing: &[&str], skip_log: &Path) -> Result<bool, SupportError>, require(test: &str, vars: &[&str]) -> Result<Option<BTreeMap<String, String>>, SupportError>}`：全部存在 → `Some`；缺失且 `Local` → 向 `dist/test_suite/skipped.tsv` 追加 `<test>\tmissing: A,B` 并 `eprintln!("SKIPPED {test}: missing …")`、返回 `None`；缺失且 `Release`/`Record` → `SupportError::MissingLiveDependency { test, missing }`；未知 `LITELLM_TEST_MODE` 值 → `SupportError::InvalidTestMode`
  - `litellm_test_suite::pg::TestDb::empty(case: &str) -> Result<TestDb, SupportError>`、`TestDb::url(&self) -> String`、`TestDb::name(&self) -> &str`；`Drop` 调 `xtask::db::drop`（失败只 `eprintln!`）
  - `litellm_test_suite::redis::TestRedis::new(case: &str) -> Result<TestRedis, SupportError>`、`TestRedis::prefix(&self) -> &str`（`lgwtest:<wstag>:<case>:<ulid>:`）、`TestRedis::connection(&self) -> Result<redis::aio::MultiplexedConnection, SupportError>`；`Drop` 以 `SCAN MATCH <prefix>*` + `UNLINK` 清理

`ENVIRONMENT.md` 必须写明：PostgreSQL ≥ 15（本机 16，共享，socket `/tmp`:5432）、Redis 7.x（≥ 7.0，单节点，无密码或密码只经 URL 环境变量）、可选 Redis Cluster 7.x（≥ 3 主）、libpq CLI（`psql`、`createdb`、`dropdb`）在 PATH、sqlx-cli 0.8.6；环境变量表（`LITELLM_TEST_PG_ADMIN_URL` 例 `postgres:///postgres?host=/tmp&port=5432`、`LITELLM_TEST_REDIS_URL` 例 `redis://127.0.0.1:6379`、`LITELLM_TEST_REDIS_CLUSTER_URLS`、`LITELLM_TEST_MODE`、`LITELLM_TEST_NETWORK=1`，以及 Task 12/16/17 的云凭证变量）；库命名、清理与"绝不触碰其他库"的规则；`skipped.tsv` 的含义（local 模式跳过不算通过）。

- [ ] **Step 1: 写失败测试**（`suite/harness.rs`）

```rust
use litellm_test_suite::{env::TestEnv, live, pg::TestDb, redis::TestRedis};
use xtask::db::{assert_owned_name, owned_db_name, DbKind};

#[test]
fn database_names_are_namespaced_and_foreign_names_are_refused() {
    let tag = &TestEnv::get().unwrap().workspace_tag;
    assert_eq!(tag.len(), 8);
    let case = owned_db_name(tag, &DbKind::Case(ulid::Ulid::nil()));
    assert_eq!(case, format!("litellm_rust_{tag}_t_00000000000000000000000000"));
    assert!(assert_owned_name(&case).is_ok());
    for foreign in ["postgres", "trading_system", "h_series_futures_trading_test", "_sqlx_test_abc", "litellm_rust_test", "litellm_rust_zzzzzzzz_dev"] {
        assert!(matches!(assert_owned_name(foreign), Err(xtask::XtaskError::ForeignDatabase(n)) if n == foreign));
    }
}

#[test]
fn empty_test_db_is_created_reachable_and_dropped() {
    let db = TestDb::empty("harness_empty").unwrap();
    let name = db.name().to_owned();
    let out = std::process::Command::new("psql").args(["-Atc", "select current_database()", &db.url()]).output().unwrap();
    assert_eq!(String::from_utf8(out.stdout).unwrap().trim(), name);
    drop(db);
    let admin = TestEnv::get().unwrap().pg_admin_url.to_string();
    let out = std::process::Command::new("psql")
        .args(["-v", &format!("n={name}"), "-Atc", "select count(*) from pg_database where datname = :'n'", &admin])
        .output().unwrap();
    assert_eq!(String::from_utf8(out.stdout).unwrap().trim(), "0");
}

#[tokio::test(flavor = "multi_thread")]
async fn redis_keys_are_prefixed_and_cleaned() {
    let other = TestRedis::new("harness_other").unwrap();
    let mut oc = other.connection().unwrap();
    let keep = format!("{}keep", other.prefix());
    redis::cmd("SET").arg(&keep).arg("1").query_async::<()>(&mut oc).await.unwrap();
    let r = TestRedis::new("harness_redis").unwrap();
    assert!(r.prefix().starts_with(&format!("lgwtest:{}:harness_redis:", TestEnv::get().unwrap().workspace_tag)));
    let key = format!("{}k", r.prefix());
    let mut c = r.connection().unwrap();
    redis::cmd("SET").arg(&key).arg("v").query_async::<()>(&mut c).await.unwrap();
    drop(r);
    let exists: i64 = redis::cmd("EXISTS").arg(&key).query_async(&mut oc).await.unwrap();
    assert_eq!(exists, 0);
    let kept: i64 = redis::cmd("EXISTS").arg(&keep).query_async(&mut oc).await.unwrap();
    assert_eq!(kept, 1);
}

#[test]
fn live_gate_skips_with_reason_in_local_mode_and_fails_in_release() {
    let dir = litellm_test_suite::dist_dir("harness_live").unwrap();
    let log = dir.join("skipped.tsv");
    let missing = ["LITELLM_TEST_NEVER_SET_7F3A"];
    assert_eq!(live::evaluate(live::TestMode::Local, "harness::x", &missing, &log).unwrap(), false);
    assert_eq!(std::fs::read_to_string(&log).unwrap(), "harness::x\tmissing: LITELLM_TEST_NEVER_SET_7F3A\n");
    let err = live::evaluate(live::TestMode::Release, "harness::x", &missing, &log).unwrap_err();
    assert!(matches!(err, litellm_test_suite::SupportError::MissingLiveDependency { .. }));
    assert_eq!(live::evaluate(live::TestMode::Release, "harness::y", &[], &log).unwrap(), true);
}
```

- [ ] **Step 2: 运行确认失败**：`cargo test --profile release-fast --test test_suite harness` → FAIL（unresolved imports）。
- [ ] **Step 3: 实现** support 四个模块与 `xtask::db` 的命名/建删函数，写 `ENVIRONMENT.md`。`TestDb`/`TestRedis` 的 case 名经 `dist_dir` 同一规则校验（单个普通路径分量）。
- [ ] **Step 4: 运行确认通过**（需要 controller 已按 `ENVIRONMENT.md` 启动 Redis 并导出两个环境变量）：同上 → passed。
- [ ] **Step 5: Commit**：`test(suite): add local service environment, namespaced test databases and live gating`。

---

### Task 2: 持久化 domain 类型的 serde 形态与 `arbitrary_precision`（M5 carry）

**Files:**
- Modify: 根 `Cargo.toml`（`serde_json` features 加 `arbitrary_precision`；`rust_decimal` features 加 `serde-arbitrary-precision`）
- Create: `crates/domain/src/serde_pairs.rs`（`pub(crate)`）
- Modify: `crates/domain/src/{lib.rs, ids.rs, usage/mod.rs, usage/detail.rs, cost/meter.rs, cost/apply.rs, billing/operation.rs, billing/settlement.rs, state/api_key.rs}`
- Test: `tests/test_suite/suite/domain/persist.rs`

**Interfaces:**
- Consumes: P0 的 `Usage`、`UsageDetail`、`Meter`、`CostBreakdown`、`SettlementContract`、`SettlementBasis`、`BillingOpState`、`ApiKeyState`
- Produces:
  - `Serialize + Deserialize`（D5 形态）：`ServiceTier`、`RegionClass`、`UsageSource`、`SearchTier`、`ServerToolKind`、`StorageKind`、`ImageSize`/`ImageQuality`/`VideoResolution`/`GuardrailUnitName`（`transparent` 字符串）、`ServiceUnit`、`Usage`、`EndpointFamily`、`UsageDetail`、`Meter`、`InputUnit`、`OutputUnit`、`TokenKind`、`CacheReadMode`、`CacheTtl`、`Feature`、`CostLine`、`CostBreakdown`、`SettlementContract`
  - `serde_pairs`：`Usage.server_tool_calls: BTreeMap<ServerToolKind, u64>` 与 `Usage.service: BTreeMap<ServiceUnit, Quantity>` 用 `#[serde(with = "crate::serde_pairs")]` 读写为 `[[key, value], …]`（按键排序；重复键 → 反序列化错误 `duplicate key`）
  - `SettlementContract::{as_str(&self) -> &'static str, FromStr}`、`SettlementBasis::{as_str, FromStr}`、`BillingOpState::{as_str, FromStr}`（`FromStr::Err = domain::billing::UnknownVariant(String)`）
  - `state::api_key::{ApiKeyStatus { PendingClaim, Active, Rotating, Blocked, Expired, Revoked }, ApiKeyStatus::as_str/FromStr, BlockReason::as_str/FromStr, ApiKeyState::to_parts(&self) -> (ApiKeyStatus, Vec<BlockReason>), ApiKeyState::from_parts(status: ApiKeyStatus, reasons: Vec<BlockReason>) -> Result<ApiKeyState, ApiKeyPartsError>}`；`ApiKeyPartsError { BlockedWithoutReasons, ReasonsOnNonBlocked }`（DB 列 `state` + `block_reasons text[]`，D4）
  - `ids::InstanceId`（加入 `define_ulid_id!` 列表）

规则：
- 所有 `snake_case`；枚举外部标记（单元变体为字符串，数据变体为单键对象）；`Usage`、`CostLine`、`CostBreakdown`、`UsageDetail` 各变体的字段 `#[serde(default, deny_unknown_fields)]`（`CostBreakdown`/`CostLine` 不设 `default`：缺字段即错误，它们只由计价函数产生）；所有字段总是序列化（不用 `skip_serializing_if`），使形态确定。
- `ApiKeyState::from_parts`：`Blocked` 必须带非空原因，其余状态必须无原因；`to_parts` 原因按 `BlockReason` 排序。

- [ ] **Step 1: 写失败测试**

```rust
use std::collections::BTreeMap;
use litellm_domain::{billing::*, cost::meter::*, state::api_key::*, usage::{*, detail::*}, money::Quantity};
use serde_json::json;

fn usage() -> Usage {
    Usage {
        input_uncached: 1200, cache_read: 300, output_text: 50, output_reasoning: 10,
        server_tool_calls: BTreeMap::from([(ServerToolKind::WebSearch { tier: SearchTier::Low }, 2)]),
        service: BTreeMap::from([(ServiceUnit::ImageCount { size: ImageSize::new("1024x1024"), quality: ImageQuality::new("hd") },
                                  Quantity::new("1".parse().unwrap()).unwrap())]),
        ..Default::default()
    }
}

#[test]
fn usage_serializes_to_pinned_shape() {
    assert_eq!(serde_json::to_value(usage()).unwrap(), json!({
        "input_uncached": 1200, "cache_read": 300, "cache_write_5m": 0, "cache_write_1h": 0, "cache_write_12h": 0,
        "output_text": 50, "output_reasoning": 10, "audio_in": 0, "audio_out": 0, "image_in": 0, "image_out": 0,
        "video_in": 0, "cache_read_audio": 0, "cache_read_image": 0, "citation": 0,
        "server_tool_calls": [[{"web_search": {"tier": "low"}}, 2]], "requests": 0,
        "service": [[{"image_count": {"size": "1024x1024", "quality": "hd"}}, "1"]],
        "service_tier": "standard", "region_class": null, "usage_source": "upstream"
    }));
}

#[test]
fn usage_missing_fields_default_and_unknown_fields_are_rejected() {
    let u: Usage = serde_json::from_value(json!({"output_text": 7})).unwrap();
    assert_eq!(u, Usage { output_text: 7, ..Default::default() });
    assert!(serde_json::from_value::<Usage>(json!({"output_txt": 7})).is_err());
    assert!(serde_json::from_value::<Usage>(json!({"server_tool_calls": [["google_maps", 1], ["google_maps", 2]]})).is_err());
}

#[test]
fn meter_shapes_are_externally_tagged_snake_case() {
    assert_eq!(serde_json::to_value(Meter::Input(InputUnit::Token(TokenKind::Text))).unwrap(), json!({"input": {"token": "text"}}));
    assert_eq!(serde_json::to_value(Meter::WallClockSecond).unwrap(), json!("wall_clock_second"));
    assert_eq!(serde_json::to_value(Meter::CacheRead { kind: TokenKind::Audio, mode: CacheReadMode::Explicit }).unwrap(),
               json!({"cache_read": {"kind": "audio", "mode": "explicit"}}));
}

#[test]
fn usage_detail_round_trips_under_arbitrary_precision() {
    // 四个变体逐一 to_string → from_str 相等（覆盖经文本解析的数字路径）
}

#[test]
fn cost_breakdown_round_trips_with_decimal_strings() {
    // 用 P0 cost_apply 的 claude-haiku-4-5 真实目录条目与 usage 计算 breakdown；
    // to_value 后 "total"、每行 "unit_price"/"amount" 为 JSON 字符串；from_value 与原值相等；
    // price_missing 为 Meter 数组；缺 "price_version" 反序列化失败。
}

#[test]
fn db_strings_match_serde_names() {
    for c in [SettlementContract::Metered, SettlementContract::PriceContract] {
        assert_eq!(json!(c.as_str()), serde_json::to_value(c).unwrap());
        assert_eq!(c.as_str().parse::<SettlementContract>().unwrap(), c);
    }
    assert_eq!(SettlementContract::PriceContract.as_str(), "price_contract");
    // SettlementBasis 五个值、BillingOpState 全部值同样断言；"settled_ish".parse() → Err(UnknownVariant)
}

#[test]
fn api_key_state_parts_round_trip_and_reject_inconsistent() {
    let blocked = ApiKeyState::Blocked(BlockReasons::single(BlockReason::OwnerDisabled).with(BlockReason::Admin));
    assert_eq!(blocked.to_parts(), (ApiKeyStatus::Blocked, vec![BlockReason::Admin, BlockReason::OwnerDisabled]));
    assert_eq!(ApiKeyState::from_parts(ApiKeyStatus::Blocked, vec![BlockReason::Admin, BlockReason::OwnerDisabled]).unwrap(), blocked);
    assert_eq!(ApiKeyState::from_parts(ApiKeyStatus::Blocked, vec![]), Err(ApiKeyPartsError::BlockedWithoutReasons));
    assert_eq!(ApiKeyState::from_parts(ApiKeyStatus::Active, vec![BlockReason::Admin]), Err(ApiKeyPartsError::ReasonsOnNonBlocked));
    assert_eq!(ApiKeyStatus::PendingClaim.as_str(), "pending_claim");
    assert_eq!(BlockReason::OwnerDisabled.as_str(), "owner_disabled");
}

#[test]
fn catalog_price_literal_text_survives_arbitrary_precision() {
    let v: serde_json::Value = serde_json::from_str(r#"{"p": 1.0000000000000000000000001, "q": 6E-9}"#).unwrap();
    let n = v["p"].as_number().unwrap();
    assert_eq!(n.to_string(), "1.0000000000000000000000001");
    assert_eq!(litellm_domain::cost::lower::parse_price("p", n).unwrap().per_unit().to_string(), "1.0000000000000000000000001");
    assert_eq!(litellm_domain::cost::lower::parse_price("q", v["q"].as_number().unwrap()).unwrap().per_unit(), "0.000000006".parse().unwrap());
}

#[test]
fn limit_policy_numeric_budget_still_parses() {
    let p: litellm_domain::limits::LimitPolicy =
        serde_json::from_value(json!({"budget": {"hard_limit": 10.5, "soft_limit": "5", "period": "month"}})).unwrap();
    assert_eq!(p.budget.unwrap().hard_limit.unwrap().amount(), "10.5".parse().unwrap());
}
```

（`Budget` 的 period 字段名与取值以 P0 `limits` 的现有 serde 为准；上面只锁定"数字形式的金额在 `arbitrary_precision` 下仍可解析"。）

- [ ] **Step 2: 运行确认失败**：`cargo test --profile release-fast --test test_suite domain::persist` → FAIL。
- [ ] **Step 3: 实现** derive 与 `serde_pairs`；为四个 label newtype 加 `#[serde(transparent)]`；不改任何业务函数。
- [ ] **Step 4: 运行确认通过**：`cargo test --profile release-fast --test test_suite domain` → 全部 passed（包含 P0 的 `price_literals_parse_exactly` 等，证明 `arbitrary_precision` 未破坏既有用例）。
- [ ] **Step 5: Commit**：`feat(domain): pin persisted serde shapes and enable arbitrary precision json`。

---

### Task 3: domain 凭证类型、结构校验与 `SecretRef` 语法（§7.3.5、§8.13）

**Files:**
- Create: `crates/domain/src/{secret_ref.rs, credential.rs}`；Modify: `crates/domain/src/lib.rs`、`crates/domain/Cargo.toml`（`url`）
- Test: `tests/test_suite/suite/domain/credential.rs`

**Interfaces:**
- Consumes: `litellm_util::secret::SecretValue`（`Deserialize`，无 `Serialize`）、`ids::{OrgId, UserId}`
- Produces:
  - `secret_ref::SecretRef`（`Display` 与 `FromStr` 互逆；`Err = SecretRefError { Scheme, Backend(String), Shape { backend: &'static str, reason: &'static str } }`）：

    | 语法 | 变体 |
    |---|---|
    | `secret://env/<VAR>`（`[A-Z_][A-Z0-9_]*`） | `Env { var }` |
    | `secret://aws-sm/<secret-id>[#<json-key>][?version_stage=<stage>]` | `AwsSm { secret_id, json_key: Option, version_stage: Option }` |
    | `secret://aws-kms/<base64 ciphertext>` | `AwsKms { ciphertext_b64 }` |
    | `secret://gcp-sm/projects/<p>/secrets/<s>[/versions/<v>]`（缺省 `latest`） | `GcpSm { project, secret, version }` |
    | `secret://gcp-kms/projects/<p>/locations/<l>/keyRings/<r>/cryptoKeys/<k>#<base64 ciphertext>` | `GcpKms { key_name, ciphertext_b64 }` |
    | `secret://azure-kv/<vault>/<name>[/<version>]` | `AzureKv { vault, name, version: Option }` |
    | `secret://vault/<mount>/<path…>#<field>` | `Vault { mount, path, field }` |
    | `secret://cyberark/<account>/<kind>/<id…>` | `CyberArk { account, kind, id }` |
  - `credential::CredentialKind`（14 个：`api_key`、`aws`、`gcp_service_account`、`azure_client_secret`、`azure_api_key`、`oauth_device`、`oauth_client_credentials`、`ibm_iam`、`oci_api_key`、`gdch_service_account`、`workload_identity`、`integration_secret`、`tls_client`、`databricks_oauth`），`as_str/FromStr`、serde
  - `credential::SecretField { Inline(SecretValue), Reference(SecretRef) }`：从字符串反序列化，以 `secret://` 开头即按 `SecretRef` 解析（解析失败是错误，不退回内联）
  - `credential::CredentialPayload`：每种 kind 一个变体（只 `Deserialize`，`deny_unknown_fields`），字段：

    | kind | 字段（未注明均必填） |
    |---|---|
    | api_key、azure_api_key | `api_key: SecretField` |
    | aws | `access_key_id: Option<String>`、`secret_access_key: Option<SecretField>`、`session_token: Option<SecretField>`、`role_arn: Option<String>`、`external_id: Option<String>` |
    | gcp_service_account | `service_account_json: Option<SecretField>`（缺省 = 宿主 ADC） |
    | azure_client_secret | `tenant_id`、`client_id`、`client_secret: SecretField` |
    | oauth_device | `client_id`、`token_endpoint: Url`、`refresh_token: SecretField`、`scopes: Vec<String>` |
    | oauth_client_credentials | `token_endpoint: Url`、`client_id`、`client_secret: SecretField`、`scope: Option<String>` |
    | ibm_iam | `api_key: SecretField`、`iam_endpoint: Option<Url>` |
    | oci_api_key | `tenancy_ocid`、`user_ocid`、`fingerprint`、`private_key_pem: SecretField` |
    | gdch_service_account | `service_account_json: SecretField`、`audience` |
    | workload_identity | `provider: WorkloadProvider { Anthropic, Openai }`、`audience`、`token_file: Option<String>` |
    | integration_secret | `values: BTreeMap<String, SecretField>`（非空） |
    | tls_client | `certificate_pem: String`、`private_key_pem: SecretField` |
    | databricks_oauth | `host: Url`、`client_id`、`client_secret: SecretField` |
  - `credential::parse_payload(kind: CredentialKind, json: &[u8]) -> Result<CredentialPayload, CredentialError>`
  - `credential::CredentialScope { Global, Org(OrgId) }`、`credential::validate_scope(p: &CredentialPayload, scope: &CredentialScope, owner_user: Option<UserId>) -> Result<(), CredentialError>`
  - `CredentialError { Json(String), AwsKeyPair, EmptyValues, NonHttpsUrl { field: &'static str }, ExternalReferenceNotAllowed, HostIdentityNotAllowed, WorkloadIdentityNotAllowed, OwnerUserRequiresOrg }`

规则（§8.13、§7.3.5）：`Url` 字段必须 `https`；aws 的 `access_key_id` 与 `secret_access_key` 必须同时存在或同时缺省；**宿主身份** = aws 无静态密钥（含只给 `role_arn` 的 assume-role）或 gcp 无 `service_account_json`；`Org` 作用域下任何 `Reference` 字段 → `ExternalReferenceNotAllowed`，宿主身份 → `HostIdentityNotAllowed`，`workload_identity` → `WorkloadIdentityNotAllowed`；`owner_user` 非空而作用域为 `Global` → `OwnerUserRequiresOrg`。

- [ ] **Step 1: 写失败测试**：`secret_ref_grammar_round_trips`（上表每行一个合法例 `parse → to_string` 恒等）、`secret_ref_rejects_malformed`（`secret://`、`secret://env/lower`、`secret://vault/kv/path`（缺 `#field`）、`secret://gcp-kms/...`（缺 `#`）、`secret://ftp/x`、`https://x`）、`each_kind_parses_minimal_payload`（14 例）、`unknown_payload_field_is_rejected`、`aws_half_key_pair_is_rejected`、`non_https_token_endpoint_is_rejected`、`org_scope_rejects_references_host_identity_and_workload_identity`、`global_scope_allows_references_and_host_identity`、`inline_secret_never_appears_in_debug`（`format!("{:?}", payload)` 不含内联明文）。
- [ ] **Step 2: 运行确认失败**：`cargo test --profile release-fast --test test_suite domain::credential` → FAIL。
- [ ] **Step 3: 实现两个模块**（`SecretRef::parse` 手写分段解析，不用正则引擎以外的依赖）。
- [ ] **Step 4: 运行确认通过** → passed。
- [ ] **Step 5: Commit**：`feat(domain): add credential kinds, payload validation and secret reference grammar`。

---

### Task 4: domain 目录文档：条目失败隔离、查找、能力字段与完整性；util gzip（§8.8，D7、D8）

**Files:**
- Create: `crates/domain/src/cost/catalog.rs`；Modify: `crates/domain/src/cost/mod.rs`、`crates/domain/Cargo.toml`（`sha2`、`hex`）
- Create: `crates/util/src/compress.rs`；Modify: `crates/util/src/lib.rs`、`crates/util/Cargo.toml`（`flate2`）
- Test: `tests/test_suite/suite/domain/catalog_doc.rs`

**Interfaces:**
- Consumes: `cost::lower::{lower_entry, LoweredEntry, PriceError}`
- Produces:
  - `cost::catalog::CatalogDocument { pub content_sha256: String, pub report: LoadReport, … }`，方法 `entry(&self, model: &str) -> Option<&CatalogEntry>`（先精确；再大小写不敏感，但仅当该小写键只对应一个条目时）、`loaded(&self) -> usize`、`models(&self) -> impl Iterator<Item = &str>`
  - `cost::catalog::CatalogEntry { pub lowered: LoweredEntry, pub capabilities: Capabilities }`
  - `cost::catalog::Capabilities { pub provider: Option<String>, pub mode: Option<String>, pub max_input_tokens: Option<u64>, pub max_output_tokens: Option<u64>, pub supports: BTreeSet<String> }`（`supports` = 值为 `true` 的 `supports_*` 键去掉前缀）
  - `cost::catalog::LoadReport { pub entries_total: usize, pub failed: BTreeMap<String, String>, pub unrecognized_pricing: BTreeMap<String, usize>, pub skipped_keys: BTreeSet<String> }`（`Serialize`，存入 `catalog_versions.load_report`）
  - `cost::catalog::parse_document(bytes: &[u8]) -> Result<CatalogDocument, CatalogError>`；`CatalogError { Json(String), NotAnObject }`；顶层键 `sample_spec` 进入 `skipped_keys`
  - `cost::catalog::IntegrityLimits { pub min_entries: usize, pub max_shrink_ratio: rust_decimal::Decimal }`（`Default` = 50、0.5，来自 `REF/rs/model-catalog-refresh/src/policy.rs`）、`cost::catalog::check_integrity(doc: &CatalogDocument, previous_loaded: Option<usize>, limits: &IntegrityLimits) -> Result<(), IntegrityError>`；`IntegrityError { TooFewEntries { loaded, min }, ShrankTooMuch { previous, loaded } }`（`loaded < previous × (1 − ratio)` 即收缩过多；恰好一半通过）
  - `litellm_util::compress::{gzip(bytes: &[u8]) -> Vec<u8>, gunzip_limited(bytes: &[u8], max: usize) -> Result<Vec<u8>, CompressError>}`；`CompressError { Corrupt, TooLarge { max } }`；目录解压上限常量 `cost::catalog::MAX_CATALOG_BYTES = 64 * 1024 * 1024`

- [ ] **Step 1: 写失败测试**：
  - `embedded_catalog_loads_with_zero_failures`：真实文件 → `report.failed` 为空、`loaded() ≥ 50`、`content_sha256` = 文件 sha256。若真实文件出现失败条目，这是 P0 降级规则的缺口，修 `lower_entry` 而不是放宽断言。
  - `failing_entry_is_isolated_not_fatal`：真实 JSON 中把某模型的 `input_cost_per_token` 改为字符串 `"abc"` → 文档仍加载；`failed` 恰含该模型；`entry(该模型) == None`；其他模型可查。
  - `non_object_document_is_rejected`（`[]`、`"x"`）与 `invalid_json_is_rejected`。
  - `lookup_is_exact_then_unique_case_insensitive`：`entry("CLAUDE-HAIKU-4-5")` 找到 `claude-haiku-4-5`；构造只差大小写的两个键时大小写不敏感查找返回 `None`、精确查找仍命中。
  - `capabilities_come_from_entry_fields`：对 `claude-haiku-4-5` 断言 `max_output_tokens`、`provider` 等于原 JSON 字段值。
  - `integrity_rejects_small_or_shrunk_catalogs`：保留前 49 个可降级条目 → `TooFewEntries`；`previous = N`、新版保留 `N/2 − 1` → `ShrankTooMuch`；保留 `ceil(N/2)` → Ok；失败条目不计入 loaded。
  - `gzip_round_trip_and_size_cap`：真实文件压缩再解压等于原文；`gunzip_limited(…, 1024)` → `TooLarge`；截断的 gzip → `Corrupt`。
- [ ] **Step 2: 运行确认失败**：`cargo test --profile release-fast --test test_suite domain::catalog_doc` → FAIL。
- [ ] **Step 3: 实现**。能力字段解析只读上表字段，其他非价格字段计入 `unrecognized_pricing` 的规则沿用 P0 `LoweringReport`。
- [ ] **Step 4: 运行确认通过** → passed。
- [ ] **Step 5: Commit**：`feat(domain): parse catalog documents with per-entry failure isolation and integrity limits`。

---
### Task 5: `scripts/schema.sql` 基础表、`schema_meta`、`xtask db-reset`/`sqlx-prepare` 与 `litellm-infra-postgres` 骨架（§9、§8.12，D3、D10、D11）

**Files:**
- Create: `scripts/schema.sql`、`.cargo/config.toml`、`.sqlx/`（生成）
- Create: `crates/infra-postgres/{Cargo.toml, build.rs, src/{lib.rs, error.rs, ids.rs, schema.rs}}`；Modify: 根 `Cargo.toml`（members、`sqlx`、`uuid`、`ulid` 加 `uuid` feature）
- Modify: `xtask/src/{db.rs, main.rs}`、`xtask/Cargo.toml`（`sha2`、`hex`、`url`、`ulid`）
- Modify: `tests/test_suite/src/pg.rs`（`TestDb::fresh`）、`tests/test_suite/Cargo.toml`（`sqlx`、`litellm-infra-postgres`）
- Test: `tests/test_suite/suite/infra_postgres/{mod.rs, schema.rs}`、`tests/test_suite/suite/xtask/db.rs`；`suite/domain/persist.rs` 增加 jsonb 往返

**Interfaces:**
- Consumes: Task 1 `xtask::db` 命名与建删；Task 2 serde 形态
- Produces:
  - `litellm_infra_postgres::schema::{SCHEMA_SHA256: &str, verify_schema(pool: &sqlx::PgPool) -> Result<(), SchemaError>}`；`SchemaError { Missing, Mismatch { expected: String, found: String }, Db(sqlx::Error) }`
  - `litellm_infra_postgres::ids::{to_uuid(u: ulid::Ulid) -> uuid::Uuid, from_uuid(u: uuid::Uuid) -> ulid::Ulid}`
  - `xtask::db::schema_sha256(root: &Path) -> Result<String, XtaskError>`、`xtask::db::reset(root: &Path, t: &DbTarget) -> Result<(), XtaskError>`（drop → create → `psql -1 -v ON_ERROR_STOP=1 -v schema_sha256=<hash> -f scripts/schema.sql <url>`）
  - CLI：`cargo run --profile release-fast -p xtask -- db-reset <dev|tpl>`；`… -- sqlx-prepare [--check]`（重建 dev 库后以 `DATABASE_URL=<dev url>` 运行 `cargo sqlx prepare --workspace [--check] -- --all-targets --profile release-fast`）
  - `litellm_test_suite::pg::TestDb::fresh(case: &str) -> Result<TestDb, SupportError>`（进程内首次调用以 `xtask::db::reset` 重建模板库 `…_tpl`，之后 `createdb -T …_tpl`；模板重建受进程内 `Mutex` 保护）、`TestDb::pool(&self) -> Result<sqlx::PgPool, SupportError>`（`max_connections = 8`）

`scripts/schema.sql`（P1 全部 DDL；后续阶段按同一流程追加）：

```sql
-- 唯一 DDL（SSOT）。应用：psql -1 -v ON_ERROR_STOP=1 -v schema_sha256=<本文件字节的 sha256> -f scripts/schema.sql
CREATE TABLE schema_meta (
  id smallint PRIMARY KEY CHECK (id = 1),
  schema_sha256 text NOT NULL CHECK (schema_sha256 ~ '^[0-9a-f]{64}$'),
  applied_at timestamptz NOT NULL DEFAULT now()
);
CREATE TABLE organizations (
  id uuid PRIMARY KEY, name text NOT NULL, limit_policy jsonb,
  created_at timestamptz NOT NULL DEFAULT now(), updated_at timestamptz NOT NULL DEFAULT now(),
  version bigint NOT NULL DEFAULT 1 CHECK (version >= 1), deleted_at timestamptz
);
CREATE UNIQUE INDEX organizations_name_live ON organizations (name) WHERE deleted_at IS NULL;
CREATE TABLE teams (
  id uuid PRIMARY KEY, org_id uuid NOT NULL REFERENCES organizations (id), name text NOT NULL, limit_policy jsonb,
  created_at timestamptz NOT NULL DEFAULT now(), updated_at timestamptz NOT NULL DEFAULT now(),
  version bigint NOT NULL DEFAULT 1 CHECK (version >= 1), deleted_at timestamptz
);
CREATE UNIQUE INDEX teams_org_name_live ON teams (org_id, name) WHERE deleted_at IS NULL;
CREATE TABLE config_revision (
  org_id uuid REFERENCES organizations (id),
  revision bigint NOT NULL DEFAULT 0 CHECK (revision >= 0),
  updated_at timestamptz NOT NULL DEFAULT now()
);
CREATE UNIQUE INDEX config_revision_scope ON config_revision (org_id) NULLS NOT DISTINCT;
INSERT INTO config_revision (org_id) VALUES (NULL);
CREATE TABLE api_keys (
  id uuid PRIMARY KEY, org_id uuid NOT NULL REFERENCES organizations (id), team_id uuid NOT NULL REFERENCES teams (id),
  state text NOT NULL CHECK (state IN ('pending_claim','active','rotating','blocked','expired','revoked')),
  block_reasons text[] NOT NULL DEFAULT '{}' CHECK (block_reasons <@ ARRAY['admin','owner_disabled']::text[]),
  created_at timestamptz NOT NULL DEFAULT now(), updated_at timestamptz NOT NULL DEFAULT now(),
  version bigint NOT NULL DEFAULT 1 CHECK (version >= 1),
  CHECK ((state = 'blocked') = (cardinality(block_reasons) > 0))
);
CREATE TABLE credentials (
  id uuid PRIMARY KEY, owner_org uuid REFERENCES organizations (id), owner_user_id uuid, name text NOT NULL,
  credential_kind text NOT NULL CHECK (credential_kind IN ('api_key','aws','gcp_service_account','azure_client_secret',
    'azure_api_key','oauth_device','oauth_client_credentials','ibm_iam','oci_api_key','gdch_service_account',
    'workload_identity','integration_secret','tls_client','databricks_oauth')),
  allowed_provider text, allowed_origins text[] NOT NULL DEFAULT '{}',
  ciphertext bytea NOT NULL, wrapped_dek bytea NOT NULL, kek_id text NOT NULL,
  created_at timestamptz NOT NULL DEFAULT now(), updated_at timestamptz NOT NULL DEFAULT now(),
  version bigint NOT NULL DEFAULT 1 CHECK (version >= 1),
  CHECK (owner_user_id IS NULL OR owner_org IS NOT NULL),
  CHECK (credential_kind <> 'workload_identity' OR owner_org IS NULL)
);
CREATE UNIQUE INDEX credentials_owner_name ON credentials (owner_org, name) NULLS NOT DISTINCT;
CREATE INDEX credentials_kek ON credentials (kek_id);
CREATE TABLE model_groups (
  id uuid PRIMARY KEY, owner_org uuid REFERENCES organizations (id), name text NOT NULL,
  created_at timestamptz NOT NULL DEFAULT now(), updated_at timestamptz NOT NULL DEFAULT now(),
  version bigint NOT NULL DEFAULT 1 CHECK (version >= 1)
);
CREATE UNIQUE INDEX model_groups_owner_name ON model_groups (owner_org, name) NULLS NOT DISTINCT;
CREATE TABLE deployments (
  id uuid PRIMARY KEY, model_group_id uuid NOT NULL REFERENCES model_groups (id), owner_org uuid REFERENCES organizations (id),
  provider text NOT NULL, endpoint jsonb NOT NULL, credential_id uuid REFERENCES credentials (id),
  admin_state text NOT NULL DEFAULT 'enabled' CHECK (admin_state IN ('enabled','disabled')),
  created_at timestamptz NOT NULL DEFAULT now(), updated_at timestamptz NOT NULL DEFAULT now(),
  version bigint NOT NULL DEFAULT 1 CHECK (version >= 1)
);
CREATE TABLE team_deks (
  team_id uuid PRIMARY KEY REFERENCES teams (id), wrapped_dek bytea NOT NULL, kek_id text NOT NULL,
  created_at timestamptz NOT NULL DEFAULT now(), version bigint NOT NULL DEFAULT 1 CHECK (version >= 1)
);
CREATE INDEX team_deks_kek ON team_deks (kek_id);
CREATE TABLE kek_state (
  id smallint PRIMARY KEY CHECK (id = 1), active_kek_id text NOT NULL, target_kek_id text,
  phase text NOT NULL DEFAULT 'idle' CHECK (phase IN ('idle','waiting_for_instances','rewrapping')),
  updated_at timestamptz NOT NULL DEFAULT now(),
  CHECK ((phase = 'idle' AND target_kek_id IS NULL)
      OR (phase = 'waiting_for_instances' AND target_kek_id IS NOT NULL AND target_kek_id <> active_kek_id)
      OR (phase = 'rewrapping' AND target_kek_id = active_kek_id))
);
CREATE TABLE catalog_versions (
  id uuid PRIMARY KEY, doc_kind text NOT NULL CHECK (doc_kind IN ('price_catalog','beta_headers')),
  content_sha256 text NOT NULL CHECK (content_sha256 ~ '^[0-9a-f]{64}$'), content_gz bytea NOT NULL,
  entry_count integer NOT NULL CHECK (entry_count >= 0), load_report jsonb NOT NULL,
  source text NOT NULL CHECK (source IN ('embedded','remote')), source_url text,
  is_active boolean NOT NULL DEFAULT false, created_at timestamptz NOT NULL DEFAULT now(), activated_at timestamptz,
  UNIQUE (doc_kind, content_sha256), CHECK ((source = 'remote') = (source_url IS NOT NULL))
);
CREATE UNIQUE INDEX catalog_versions_one_active ON catalog_versions (doc_kind) WHERE is_active;
CREATE TABLE price_override_versions (
  revision bigint PRIMARY KEY CHECK (revision >= 0), content jsonb NOT NULL, created_at timestamptz NOT NULL DEFAULT now()
);
INSERT INTO price_override_versions (revision, content) VALUES (0, '{}');
CREATE TABLE job_runs (
  job_name text PRIMARY KEY, leader_epoch bigint NOT NULL DEFAULT 0 CHECK (leader_epoch >= 0),
  leader_instance_id uuid, elected_at timestamptz, last_started_at timestamptz, last_success_at timestamptz,
  last_error text, consecutive_failures integer NOT NULL DEFAULT 0, total_failures bigint NOT NULL DEFAULT 0
);
CREATE TABLE instance_heartbeats (
  instance_id uuid PRIMARY KEY, role text NOT NULL CHECK (role IN ('all','data-plane','admin')),
  binary_version text NOT NULL, schema_sha256 text NOT NULL, kek_ids text[] NOT NULL,
  applied_revisions jsonb NOT NULL, ready boolean NOT NULL,
  started_at timestamptz NOT NULL, last_seen_at timestamptz NOT NULL
);
CREATE INDEX instance_heartbeats_last_seen ON instance_heartbeats (last_seen_at);
CREATE TABLE seed_imports (
  seed_sha256 text PRIMARY KEY CHECK (seed_sha256 ~ '^[0-9a-f]{64}$'),
  instance_id uuid NOT NULL, imported_at timestamptz NOT NULL DEFAULT now()
);
INSERT INTO schema_meta (id, schema_sha256) VALUES (1, :'schema_sha256');
```

- [ ] **Step 1: 写失败测试**
  - `xtask::db::embedded_schema_hash_matches_file`：`litellm_infra_postgres::schema::SCHEMA_SHA256 == xtask::db::schema_sha256(&workspace_root())`（防止 schema.sql 改了而二进制未重编）。
  - `xtask::db::reset_refuses_foreign_database`：`reset(root, &DbTarget { name: "postgres".into(), .. })` → `ForeignDatabase`，且未执行任何外部命令（`postgres` 库仍可连接）。
  - `xtask::db::repository_has_no_migration_artifacts`：仓库无 `migrations/` 目录；`Cargo.lock` 中 sqlx 无 `sqlx-migrate`/`migrate` feature 依赖项（读 `cargo metadata` 中 sqlx 的 features 不含 `migrate`）。
  - `infra_postgres::schema::fresh_db_passes_schema_verification`。
  - `infra_postgres::schema::tampered_schema_meta_is_rejected`：`UPDATE schema_meta SET schema_sha256 = repeat('0', 64)` 后 → `Err(SchemaError::Mismatch { expected: SCHEMA_SHA256.into(), found: "0".repeat(64) })`。
  - `infra_postgres::schema::missing_schema_meta_row_is_rejected`：`DELETE FROM schema_meta` → `Missing`。
  - `infra_postgres::schema::api_key_state_columns_enforce_parts`：插入 `('blocked', '{}')` 与 `('active', '{admin}')` 都违反 CHECK（23514）；`ApiKeyState::to_parts` 产生的列值插入后读回经 `from_parts` 相等。
  - `infra_postgres::schema::ulid_uuid_conversion_is_lossless`（随机 1000 个 ULID 往返）。
  - `domain::persist::persisted_types_round_trip_through_pg_jsonb`：`query_scalar!(r#"SELECT $1::jsonb AS "v!: serde_json::Value""#, value)` 往返 `Usage`、`CostBreakdown` 后反序列化与原值相等。
- [ ] **Step 2: 运行确认失败**：`cargo test --profile release-fast --test test_suite infra_postgres::schema` → FAIL。
- [ ] **Step 3: 实现**：写 `schema.sql`；`build.rs` 读取 `../../scripts/schema.sql` 计算 sha256 并 `cargo:rustc-env=LITELLM_SCHEMA_SHA256=…`、`cargo:rerun-if-changed=../../scripts/schema.sql`；`verify_schema` 用 `query_scalar!("SELECT schema_sha256 FROM schema_meta WHERE id = 1")`；xtask 子命令；`.cargo/config.toml` 写 `[env] SQLX_OFFLINE = "true"`。然后 `cargo run --profile release-fast -p xtask -- sqlx-prepare` 生成 `.sqlx/`。
- [ ] **Step 4: 运行确认通过**：`cargo test --profile release-fast --test test_suite -- infra_postgres::schema xtask::db domain::persist` → passed。
- [ ] **Step 5: Commit**（DDL 与代码同一提交）：`chore(db): add p1 base schema with schema_meta hash and db reset tooling`。

---

### Task 6: 连接池隔离与 PG 持久性就绪探针（§4.1、§5.3、§13.1，D12）

**Files:**
- Create: `crates/infra-postgres/src/{pools.rs, durability.rs}`
- Test: `tests/test_suite/suite/infra_postgres/pools.rs`

**Interfaces:**
- Consumes: Task 5
- Produces:
  - `PoolSizes { pub auth: u32, pub admission: u32, pub admin: u32, pub jobs: u32, pub analytics: u32 }`（`Default` = 8、32、8、4、4）
  - `PoolsConfig { pub url: SecretValue, pub read_replica_url: Option<SecretValue>, pub sizes: PoolSizes, pub acquire_timeout: Duration /*5s*/, pub analytics_statement_timeout: Duration /*30s*/, pub application_name: String }`
  - `PgPools::connect(cfg: &PoolsConfig) -> Result<PgPools, PoolError>`（每池 `min_connections = 1` 立即建连以验证可达；analytics 池走 `read_replica_url`，缺省走主库，并以 `after_connect` 设置 `statement_timeout`）；`auth()/admission()/admin()/jobs()/analytics() -> &PgPool`；`close(&self)`（排空后关闭，§5.3）
  - `Durability { SyncReplicated, SingleNodeDev }`（serde `snake_case`）、`DurabilityStatus { Ok, SingleNodeDev, SyncReplicationUnavailable { reason: String } }`
  - `durability::check(pool: &PgPool, d: Durability) -> Result<DurabilityStatus, PoolError>`
  - `durability::persist_probe(pool: &PgPool, timeout: Duration) -> Result<u64, PoolError>`（一个事务内 `SELECT pg_current_xact_id()::text::bigint` 后提交，返回 xid；超时 → `PoolError::ProbeTimeout`）
  - `PoolError { Connect(sqlx::Error), Acquire(sqlx::Error), ProbeTimeout, Db(sqlx::Error) }`

- [ ] **Step 1: 写失败测试**：
  - `pools_are_isolated`：`sizes.admin = 1`、`acquire_timeout = 300ms`；持有 admin 唯一连接时 admin 再取连接在约 300ms 后失败（`PoolTimedOut`），同时 admission 取连接成功。
  - `analytics_pool_applies_statement_timeout`：`analytics_statement_timeout = 200ms`，analytics 池执行 `SELECT pg_sleep(0.5)` → SQLSTATE `57014`；admission 池同一语句成功。
  - `pooled_sessions_never_lower_synchronous_commit`：每个池 `SHOW synchronous_commit` 均为 `on`。
  - `sync_replicated_on_single_node_is_unavailable`：本机 → `SyncReplicationUnavailable { reason }`，reason 含 `synchronous_standby_names`。
  - `single_node_dev_is_reported`：→ `SingleNodeDev`。
  - `persist_probe_commits_a_write_transaction`：返回的 xid 经 `SELECT pg_xact_status($1::text::xid8)` 为 `committed`。
- [ ] **Step 2: 运行确认失败**：`cargo test --profile release-fast --test test_suite infra_postgres::pools` → FAIL。
- [ ] **Step 3: 实现**；之后 `xtask sqlx-prepare`。
- [ ] **Step 4: 运行确认通过** → passed。
- [ ] **Step 5: Commit**：`feat(infra-postgres): isolate connection pools and probe durable commits`。

---

### Task 7: `litellm-ports` 与范围化 `config_revision`（§8.12，设计 ADR-026，D14）

**Files:**
- Create: `crates/ports/{Cargo.toml, src/{lib.rs, clock.rs, config.rs}}`；Modify: 根 `Cargo.toml` members
- Create: `crates/infra-postgres/src/revision.rs`
- Test: `tests/test_suite/suite/infra_postgres/revision.rs`

**Interfaces:**
- Consumes: Task 5、6
- Produces:
  - `ports::clock::{trait Clock: Send + Sync { fn now(&self) -> jiff::Timestamp; }, trait IdGen: Send + Sync { fn ulid(&self) -> ulid::Ulid; }}`；默认实现 `app::SystemClock`、`app::UlidGen` 在 Task 9 随 app crate 创建（§5.2"app 内默认实现"）
  - `ports::config::ConfigScope { Global, Org(OrgId) }`（`Ord`）
  - `ports::config::RevisionVector { pub global: u64, pub orgs: BTreeMap<OrgId, u64> }`，`get(&self, s: &ConfigScope) -> Option<u64>`
  - `ports::config::ConfigNotification { pub scope: ConfigScope, pub revision: u64 }`，`to_payload(&self) -> String`、`ConfigNotification::from_payload(s: &str) -> Result<ConfigNotification, NotificationError>`（D14 JSON 形态）
  - `ports::config::NOTIFY_CHANNEL: &str = "litellm_config"`
  - `litellm_infra_postgres::revision::{ensure_org_scope(conn: &mut PgConnection, org: OrgId) -> Result<(), RevisionError>, bump(conn: &mut PgConnection, scope: &ConfigScope) -> Result<u64, RevisionError>, read_all(conn: &mut PgConnection) -> Result<RevisionVector, RevisionError>}`；`RevisionError { UnknownScope(ConfigScope), Db(sqlx::Error) }`
  - `bump` 语义：`UPDATE config_revision SET revision = revision + 1, updated_at = now() WHERE org_id IS NOT DISTINCT FROM $1 RETURNING revision`（行锁；0 行 → `UnknownScope`），随后 `SELECT pg_notify($1, $2)`；调用方必须在写实体的同一事务中调用（§8.12），通知随提交投递、回滚即消失

- [ ] **Step 1: 写失败测试**（使用 `sqlx::postgres::PgListener` 直接观察通知）：
  - `bump_increments_only_its_scope`：两个组织 + global，bump A 两次、global 一次 → `read_all` = `{global: 1, A: 2, B: 0}`。
  - `rolled_back_bump_does_not_advance_or_notify`：事务中 bump A 后回滚 → `read_all` 不变；500ms 内监听器无通知；随后提交一次 bump → 收到 `revision = 原值 + 1`（无缺号）。
  - `notification_is_delivered_after_commit_with_scope_payload`：提交前监听器无通知，提交后收到；payload 解析为 `ConfigNotification { scope: Org(A), revision: 1 }`，JSON 只有 `scope`、`org_id`、`revision` 三个键。
  - `org_writes_do_not_serialize_across_orgs`：事务 1 bump A 不提交；事务 2 bump B 在 1s 内完成；事务 3（`SET LOCAL lock_timeout = '300ms'`）bump A → SQLSTATE `55P03`。
  - `revision_increments_independent_of_row_versions`（§11 表行）：在同一事务中更新低版本行（`max(version)` 与行数不变）+ bump、删除后插入（行数不变）+ bump → 每次 revision 都 +1。
  - `unknown_org_scope_is_an_error`。
- [ ] **Step 2: 运行确认失败**：`cargo test --profile release-fast --test test_suite infra_postgres::revision` → FAIL。
- [ ] **Step 3: 实现**；`xtask sqlx-prepare`。
- [ ] **Step 4: 运行确认通过** → passed。
- [ ] **Step 5: Commit**：`feat(ports): add config scopes and scoped revision bump with notify`。

---

### Task 8: `SnapshotSource`：一致性快照加载与"先订阅后快照"的 LISTEN（§8.12，设计 ADR-006）

**Files:**
- Modify: `crates/ports/src/config.rs`；Create: `crates/ports/src/{catalog.rs, secrets.rs}`（本任务只放快照需要的行类型）
- Create: `crates/infra-postgres/src/{snapshot.rs, listener.rs}`
- Test: `tests/test_suite/suite/infra_postgres/snapshot.rs`

**Interfaces:**
- Consumes: Task 3 `CredentialKind`；Task 7
- Produces（`ports::config`）：
  - 行类型：`OrgRow { id, name, limit_policy: Option<LimitPolicy>, version }`、`TeamRow { id, org_id, name, limit_policy: Option<LimitPolicy>, version }`、`ModelGroupRow { id, owner_org: Option<OrgId>, name, version }`、`DeploymentRow { id, model_group_id, owner_org: Option<OrgId>, provider: String, endpoint: serde_json::Value, credential_id: Option<CredentialId>, enabled: bool, version }`、`CredentialRow { id, owner_org: Option<OrgId>, owner_user_id: Option<UserId>, name, kind: CredentialKind, allowed_provider: Option<String>, allowed_origins: Vec<String>, sealed: ports::secrets::SealedRecord, version }`
  - `GlobalConfig { pub model_groups, pub deployments, pub credentials, pub active_catalog: Option<ports::catalog::CatalogVersionMeta>, pub kek: Option<ports::secrets::KekState> }`；`OrgConfig { pub org: OrgRow, pub teams, pub model_groups, pub deployments, pub credentials }`
  - `ConfigSnapshotData { pub revisions: RevisionVector, pub global: GlobalConfig, pub orgs: BTreeMap<OrgId, OrgConfig> }`；`PartialSnapshotData { pub revisions: RevisionVector, pub global: Option<GlobalConfig>, pub orgs: BTreeMap<OrgId, Option<OrgConfig>> /* None = 已删除 */ }`
  - `SubscriptionEvent { Notification(ConfigNotification), Lost }`
  - `trait SnapshotSource: Send + Sync { type Subscription: ConfigSubscription; fn subscribe(&self) -> impl Future<Output = Result<Self::Subscription, SnapshotError>> + Send; fn load_full(&self) -> impl Future<Output = Result<ConfigSnapshotData, SnapshotError>> + Send; fn load_scopes(&self, scopes: &BTreeSet<ConfigScope>) -> impl Future<Output = Result<PartialSnapshotData, SnapshotError>> + Send; fn read_revisions(&self) -> impl Future<Output = Result<RevisionVector, SnapshotError>> + Send; }`
  - `trait ConfigSubscription: Send { fn next(&mut self) -> impl Future<Output = SubscriptionEvent> + Send; }`
  - `SnapshotError { Db(String), Decode { table: &'static str, id: String, reason: String }, Subscribe(String) }`
  - `ports::catalog::{DocKind { PriceCatalog, BetaHeaders }, CatalogVersionMeta { pub id: CatalogVersionId, pub doc_kind: DocKind, pub content_sha256: String, pub entry_count: u32, pub source: CatalogOrigin { Embedded, Remote { url: String } } }}`
  - `ports::secrets::{KekId(String), SealedRecord { pub kek_id: KekId, pub wrapped_dek: Vec<u8>, pub ciphertext: Vec<u8> }, KekState { pub active: KekId, pub target: Option<KekId>, pub phase: RewrapPhase { Idle, WaitingForInstances, Rewrapping } }}`
  - `litellm_infra_postgres::snapshot::PgSnapshotSource::new(pools: &PgPools, listen_url: SecretValue, application_name: String) -> PgSnapshotSource`（构造不做 IO，§5.3）
- 语义：`load_*` 在一个 `REPEATABLE READ READ ONLY` 事务中读 revision 与实体（同一快照）；软删除组织（`deleted_at IS NOT NULL`）不进入 `orgs`；`subscribe` 建立新的直连（`application_name = <name>`）并执行 `LISTEN litellm_config`（自动提交，返回前已生效）；连接断开时 `next()` 返回 `Lost`，之后该订阅作废，调用方必须重新 `subscribe`（sqlx `PgListener::try_recv` 返回 `Ok(None)` 即断开）；无法解析的 payload 记 WARN 并当作 `Lost` 处理（迫使全量重载，不跳过）。

- [ ] **Step 1: 写失败测试**：
  - `full_load_is_consistent_with_revision_vector`：建 org A（`ensure_org_scope`）、team、全局 model group 与 deployment，各自同事务 bump；`load_full` 包含全部实体且 `revisions` 等于 `read_revisions()`。
  - `partial_load_returns_requested_scopes_and_full_vector`：`load_scopes({Org(A)})` 只含 A，`revisions` 含全部作用域。
  - `deleted_org_is_reported_as_none`。
  - `subscription_receives_notifications_after_subscribe_returns`。
  - `terminated_listener_reports_lost`：以 `SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE datname = current_database() AND application_name = $1` 终止监听连接 → `next()` 在 5s 内返回 `Lost`。
  - `invalid_stored_limit_policy_fails_decode_with_location`：org 的 `limit_policy = '{"budget":{"hard_limt":1}}'` → `SnapshotError::Decode { table: "organizations", id: A, .. }`。
- [ ] **Step 2: 运行确认失败**：`cargo test --profile release-fast --test test_suite infra_postgres::snapshot` → FAIL。
- [ ] **Step 3: 实现**；`xtask sqlx-prepare`。
- [ ] **Step 4: 运行确认通过** → passed。
- [ ] **Step 5: Commit**：`feat(infra-postgres): load consistent config snapshots and subscribe via listen`。

---

### Task 9: `app::config`：ArcSwap 分片快照与重载器（§5.3、§8.12、§8.1，设计 ADR-006/026）

**Files:**
- Create: `crates/app/{Cargo.toml, src/{lib.rs, config/{mod.rs, snapshot.rs, reloader.rs}}}`；Modify: 根 `Cargo.toml`（members、`arc-swap`、`im`）
- Test: `tests/test_suite/suite/app/{mod.rs, config_reload.rs}`

**Interfaces:**
- Consumes: Task 7、8
- Produces:
  - `app::{SystemClock, UlidGen}`（`ports::clock` 两个 trait 的默认实现，§5.2）
  - `app::config::Snapshot { pub revisions: RevisionVector, pub global: Arc<GlobalConfig>, pub orgs: im::HashMap<OrgId, Arc<OrgConfig>>, pub generation: u64 }`
  - `app::config::SyncState { Starting, Synced { confirmed_at: jiff::Timestamp }, Stale { reason: StaleReason, since: jiff::Timestamp } }`；`StaleReason { ListenLost, ReloadFailed(String) }`
  - `app::config::SnapshotHandle`（`Clone`）：`load(&self) -> Arc<Snapshot>`、`sync_state(&self) -> SyncState`、`is_admissible(&self, now: jiff::Timestamp, deadline: Duration) -> bool`（`Synced` 且 `now − confirmed_at ≤ deadline`）、`subscribe_invalidations(&self) -> tokio::sync::watch::Receiver<Invalidation>`；`Invalidation { pub generation: u64, pub scope: InvalidationScope { All, Orgs(BTreeSet<OrgId>) } }`
  - `app::config::ReloadConfig { pub check_interval: Duration /*60s*/, pub deadline: Duration /*120s*/ }`
  - `app::config::Reloader<S: SnapshotSource, C: Clock>`：`new(source: S, clock: C, cfg: ReloadConfig) -> (Reloader<S, C>, SnapshotHandle)`；`async fn start(&mut self) -> Result<(), ReloadError>`（subscribe → load_full → publish）；`async fn handle(&mut self, ev: SubscriptionEvent) -> Result<ReloadOutcome, ReloadError>`；`async fn periodic_check(&mut self) -> Result<ReloadOutcome, ReloadError>`；`async fn run(self, shutdown: tokio_util::sync::CancellationToken)`；`events(&self) -> tokio::sync::broadcast::Receiver<ReloaderEvent>`
  - `ReloadOutcome { Ignored, Partial(BTreeSet<OrgId>), Full }`；`ReloaderEvent { Subscribed, Lost, FullLoaded(RevisionVector), PartialLoaded(BTreeSet<OrgId>), ReloadFailed(String) }`（同时作为 §8.9 配置传播日志：每个事件记一条 INFO/WARN，含 revision 与耗时）

重载规则（设计 §8.12 的确定化，D14）：

```
handle(Notification n):
  applied = 当前 snapshot.revisions
  if n.revision <= applied[n.scope]                       -> Ignored
  if n.scope 为 Org 且 n.revision == applied[n.scope] + 1:
      p = load_scopes({n.scope})
      if p.revisions[n.scope] == n.revision 且 其余每个作用域 p.revisions == applied:
          发布：替换（或删除）orgs[n.scope]，revisions[n.scope] = n.revision，generation+1，失效 Orgs({org}) -> Partial
      else                                                -> full_reload()
  else（Global、缺号、未知作用域）                         -> full_reload()
handle(Lost):
  sync_state = Stale(ListenLost)；立即发布失效 All
  丢弃订阅；subscribe()（LISTEN 已生效）；full_reload()
full_reload(): d = load_full()；整体替换；revisions = d.revisions；generation+1；失效 All；sync_state = Synced(now)
periodic_check(): v = read_revisions()；v == applied -> sync_state = Synced(now)，Ignored；否则 full_reload()
任何加载失败：不改 snapshot 与 applied；sync_state = Stale(ReloadFailed)；run 循环按 1s、2s、4s… 至 30s 退避重试 full_reload
```

- [ ] **Step 1: 写失败测试**（真实 PG；需要逐步驱动的用例直接调用 `handle`/`periodic_check`，通知取自测试自己的 `PgListener`，以控制"丢失"）：
  - `revision_increment_and_rollback_converge`：提交的变更经 `run` 循环出现在快照；回滚的变更不出现，`revisions` 不变。
  - `listen_reconnect_resubscribes_then_full_reloads`（退出条件）：`run` 运行中终止监听连接；监听断开期间提交 org A 的变更（其 NOTIFY 丢失）；事件序列包含 `Lost`、`Subscribed`、`FullLoaded`（顺序如此），之后快照含该变更；`check_interval = 1h`（排除定期校验的兜底）；`Lost` 之后、`FullLoaded` 之前 `is_admissible` 为 false。
  - `change_committed_right_after_resubscribe_is_never_missed`（Review Focus 1）：20 轮：终止监听连接 → 等到 `Subscribed` 事件 → 立即提交一次变更 → 断言 5s 内快照含该变更（无论变更落在 `load_full` 之前还是之后），`check_interval = 1h`。
  - `partial_reload_does_not_skip_other_orgs`（退出条件）：手动驱动；提交 org B 变更（不喂其通知），再提交 org A 变更并喂 A 的通知 → `handle` 返回 `Full`，快照同时含 A 与 B 的变更，`revisions[B]` 等于 DB 值。
  - `consecutive_org_notification_reloads_only_that_org`：只有 A 变化时 → `Partial({A})`，`orgs[B]` 的 `Arc` 指针不变（`Arc::ptr_eq`），失效范围为 `Orgs({A})`。
  - `gap_or_global_notification_triggers_full_reload`。
  - `failed_reload_does_not_advance_applied_revision`：写入非法 `limit_policy` 并 bump → `handle` 返回 `Err`，`revisions` 不变，`sync_state = Stale(ReloadFailed)`；修正后再 bump → 收敛。
  - `periodic_check_recovers_a_lost_notification`。
  - `startup_load_converges_under_concurrent_updates`（§11"启动加载期间并发更新"）：`start` 与 50 次并发 bump 同时进行；排空通知后 `snapshot.revisions == read_revisions()`。
- [ ] **Step 2: 运行确认失败**：`cargo test --profile release-fast --test test_suite app::config_reload` → FAIL。
- [ ] **Step 3: 实现**。
- [ ] **Step 4: 运行确认通过** → passed。
- [ ] **Step 5: Commit**：`feat(app): publish sharded config snapshots with subscribe-then-snapshot reloads`。

---

### Task 10: `CatalogStore` 与 `litellm-infra-catalog` 内嵌快照（§8.8，设计 ADR-025，D9）

**Files:**
- Create: `crates/infra-catalog/{Cargo.toml, src/{lib.rs, embedded.rs}}`
- Modify: `crates/ports/src/catalog.rs`；Create: `crates/infra-postgres/src/catalog.rs`
- Modify: `crates/app/src/config/{snapshot.rs, reloader.rs}`（快照携带解析后的目录）
- Test: `tests/test_suite/suite/infra_postgres/catalog.rs`、`suite/app/config_reload.rs` 增加用例

**Interfaces:**
- Consumes: Task 4 `CatalogDocument`、`util::compress`；Task 7（global bump）
- Produces:
  - `litellm_infra_catalog::embedded::{EMBEDDED_PRICE_CATALOG: &[u8], document() -> Result<CatalogDocument, CatalogError>}`（`include_bytes!("../data/model_prices_and_context_window.json")`）
  - `ports::catalog::trait CatalogStore`：`upsert_embedded(&self, kind: DocKind, raw: &[u8], doc: &CatalogDocument) -> Result<UpsertOutcome, CatalogStoreError>`（`UpsertOutcome { pub id: CatalogVersionId, pub activated: bool }`）、`active(&self, kind: DocKind) -> Result<Option<CatalogVersionMeta>, CatalogStoreError>`、`load_document(&self, id: CatalogVersionId) -> Result<Arc<CatalogDocument>, CatalogStoreError>`
  - `CatalogStoreError { Db(String), Corrupt(String), NotFound(CatalogVersionId) }`
  - `PgCatalogStore::new(pools: &PgPools)`（使用 admin 池）
  - `app::config::Snapshot` 增加 `pub catalog: Option<Arc<CatalogDocument>>`；`Reloader` 的类型参数增加 `K: CatalogStore`：全量重载后若 `global.active_catalog.id` 与上一快照不同，调用 `load_document` 后与快照一起原子发布（失败 = 本次重载失败，不推进 revision）
- `upsert_embedded` 语义（一个事务）：`INSERT … ON CONFLICT (doc_kind, content_sha256) DO NOTHING`，查回 id；若该 `doc_kind` 无 active 行 → 置 active、`activated_at = now()`、bump `Global`；`content_gz = gzip(raw)`、`entry_count = doc.loaded()`、`load_report = to_value(doc.report)`。`load_document` 解压上限 `MAX_CATALOG_BYTES`，再 `parse_document`，校验 sha256 与行内一致（不一致 → `Corrupt`）。

- [ ] **Step 1: 写失败测试**：
  - `embedded_upsert_is_idempotent_by_content_hash`：调用两次，同一 id，行数 1，第二次 `activated = false`。
  - `first_upsert_activates_and_bumps_global_revision`。
  - `different_embedded_snapshot_does_not_change_active`：再 upsert 删除了一个条目的真实文件派生 → 新行 inactive，`active()` 仍是第一版（滚动发布不同二进制不会造成不同价格）。
  - `active_document_round_trips`：`load_document(active.id)` 的 `content_sha256` 与 `embedded::document()` 相等，`entry("claude-haiku-4-5")` 可查。
  - `at_most_one_active_per_kind`：测试 SQL 把第二行置 active → 唯一冲突（23505）。
  - `corrupt_stored_content_is_detected`：测试 SQL 改写 `content_gz` 为另一份内容的 gzip → `Corrupt`。
  - `app::config_reload::snapshot_carries_active_catalog_document`：`start` 后 `snapshot.catalog` 的 sha256 等于 active。
- [ ] **Step 2: 运行确认失败**：`cargo test --profile release-fast --test test_suite -- infra_postgres::catalog app::config_reload::snapshot_carries` → FAIL。
- [ ] **Step 3: 实现**；`xtask sqlx-prepare`。
- [ ] **Step 4: 运行确认通过** → passed。
- [ ] **Step 5: Commit**：`feat(infra-catalog): persist catalog versions and activate the embedded snapshot once`。

---
### Task 11: `litellm-infra-http`：唯一出站客户端与 `UrlPolicy`（§8.14，§12 http 行，D19、D20）

**Files:**
- Create: `crates/infra-http/{Cargo.toml, src/{lib.rs, policy.rs, resolver.rs, client.rs, error.rs}}`；Modify: 根 `Cargo.toml`
- Create: `tests/test_suite/src/http_fixture.rs`（本地 axum 服务器：静态响应、302、连接计数）
- Test: `tests/test_suite/suite/infra_http/{mod.rs, policy.rs, client.rs}`

**Interfaces:**
- Consumes: `litellm_util`
- Produces:
  - `UrlPolicy { allow_private: Vec<ipnet::IpNet> }`：`public_only()`、`with_allowed(nets: Vec<IpNet>)`、`check_ip(&self, ip: IpAddr) -> Result<(), PolicyViolation>`、`check_url(&self, url: &url::Url) -> Result<(), PolicyViolation>`（只允许 `http`/`https`；IP 字面量经 WHATWG 规范化后判定；拒绝 D20 的主机名）
  - `PolicyViolation { Scheme(String), PrivateAddress(IpAddr), DeniedHost(String), NoAddresses }`
  - `HttpConfig { pub connect_timeout: Duration /*10s*/, pub request_timeout: Duration /*600s*/, pub pool_idle_timeout: Duration /*90s*/, pub max_clients: usize /*1024*/, pub proxy: Option<url::Url>, pub user_agent: String }`
  - `TlsProfile { Default, ClientIdentity(Arc<ClientIdentity>) }`、`ClientIdentity::from_pem(cert_chain_pem: &[u8], key_pem: &SecretValue) -> Result<ClientIdentity, HttpError>`
  - `PoolKey { pub purpose: String, pub origin: String /*scheme://host:port*/, pub tls: TlsProfile, pub credential: Option<String> }`
  - `HttpClients::new(cfg: HttpConfig) -> Result<HttpClients, HttpError>`（`Clone`）；`HttpClients::client(&self, key: PoolKey, policy: UrlPolicy) -> Result<OutboundClient, HttpError>`（按 `(key, policy)` 缓存 reqwest 客户端，上限 `max_clients`，LRU 淘汰）
  - `OutboundClient::send(&self, req: http::Request<bytes::Bytes>) -> Result<OutboundResponse, HttpError>`：先 `check_url`；`credential` 非空时请求 origin 必须等于 `key.origin`（否则 `OriginMismatch`，不发送）；`redirect::Policy::none()`；HTTP/2 自动协商；DNS 解析经自定义 `reqwest::dns::Resolve`，任一解析地址违反策略即整体拒绝
  - `OutboundResponse { pub status: http::StatusCode, pub headers: http::HeaderMap }`，`bytes_limited(self, max: usize) -> Result<bytes::Bytes, HttpError>`
  - `HttpError { Policy(PolicyViolation), OriginMismatch { expected: String, actual: String }, Timeout, Connect(String), BodyTooLarge { max: usize }, Tls(String), Build(String) }`

- [ ] **Step 1: 写失败测试**：
  - `private_and_special_ranges_are_denied`（表驱动）：拒绝 `127.0.0.1`、`10.1.2.3`、`172.16.0.1`、`192.168.1.1`、`169.254.169.254`、`100.64.0.1`、`0.0.0.0`、`224.0.0.1`、`::1`、`fe80::1`、`fd00:ec2::254`、`::ffff:10.0.0.1`、`64:ff9b::a9fe:a9fe`；放行 `1.1.1.1`、`8.8.8.8`、`2606:4700:4700::1111`。
  - `ip_literal_encodings_are_normalized_and_denied`（Review Focus 3）：`http://2130706433/`、`http://0x7f000001/`、`http://0177.0.0.1/`、`http://127.1/`、`http://[::ffff:127.0.0.1]/` → `PrivateAddress(127.0.0.1 或其映射)`。
  - `denied_hostnames_and_schemes`：`http://metadata.google.internal/`、`file:///etc/passwd`、`gopher://x`。
  - `allowlist_permits_only_listed_private_cidr`：`with_allowed([127.0.0.0/8])` 放行 `127.0.0.1`，仍拒绝 `10.0.0.1`。
  - `resolver_rejects_names_resolving_to_private_ips`：本地服务器监听 `127.0.0.1:p`，`public_only` 请求 `http://localhost:p/` → `Policy(PrivateAddress(_))`，服务器连接计数为 0。
  - `redirects_are_not_followed`：`with_allowed([127.0.0.0/8])`，服务器 A 返回 302 到服务器 B → 响应状态 302，B 连接计数为 0。
  - `credential_bound_client_refuses_other_origin`：`credential = Some("c1")`、`origin = http://127.0.0.1:pA` 的客户端发往 `:pB` → `OriginMismatch`，B 连接计数为 0。
  - `body_limit_is_enforced`：服务器返回 2 KiB，`bytes_limited(1024)` → `BodyTooLarge`。
  - `public_https_request_succeeds`（live，`LITELLM_TEST_NETWORK`）：`https://example.com/` → 200。
- [ ] **Step 2: 运行确认失败**：`cargo test --profile release-fast --test test_suite infra_http` → FAIL。
- [ ] **Step 3: 实现**（移植 `REF/rs/http/src/{client.rs, pool.rs, tls.rs, proxy.rs}` 的构建与 TLS 部分，去掉 websocket 与 media；策略与解析器为新写）。
- [ ] **Step 4: 运行确认通过** → passed（live 用例在 local 模式记跳过）。
- [ ] **Step 5: Commit**：`feat(infra-http): add the single outbound client with connect-time url policy`。

---

### Task 12: `litellm-infra-cloud-auth`：AWS/GCP/Azure 凭证链、令牌缓存与 RDS IAM（§8.13，§12 cloud-auth 行，A.3.5 附带项）

**Files:**
- Create: `crates/infra-cloud-auth/{Cargo.toml, src/{lib.rs, cache.rs, aws.rs, gcp.rs, azure.rs, rds.rs, error.rs}}`
- Test: `tests/test_suite/suite/infra_cloud_auth.rs`

**Interfaces:**
- Consumes: Task 11 `HttpClients`（令牌端点调用，`UrlPolicy::public_only()`）
- Produces:
  - `cache::needs_refresh(expires_at: jiff::Timestamp, issued_at: jiff::Timestamp, now: jiff::Timestamp) -> bool`：剩余时间 < max(60s, 寿命的 10%) 即刷新；`cache::TokenCache<T>`（单飞刷新：并发请求共享一次刷新）
  - `aws::AwsAuth::new(cfg: AwsAuthConfig { pub region: String, pub static_keys: Option<(String, SecretValue, Option<SecretValue>)>, pub role_arn: Option<String>, pub external_id: Option<String> }) -> Result<AwsAuth, CloudAuthError>`（无静态密钥 → aws-config 默认链；有 `role_arn` → STS AssumeRole，凭证缓存按 `needs_refresh`）；`AwsAuth::sign(&self, req: &mut http::Request<bytes::Bytes>, service: &str, region: &str, at: std::time::SystemTime) -> Result<(), CloudAuthError>`（aws-sigv4 1.5.1，请求头签名）
  - `gcp::GcpAuth::{from_service_account_json(json: &SecretValue, scopes: &[&str]), application_default(scopes: &[&str])} -> Result<GcpAuth, CloudAuthError>`；`token(&self) -> Result<SecretValue, CloudAuthError>`
  - `azure::AzureAuth::{client_secret(tenant: &str, client_id: &str, secret: &SecretValue), default_chain()} -> Result<AzureAuth, CloudAuthError>`；`token(&self, scope: &str) -> Result<SecretValue, CloudAuthError>`
  - `rds::generate_auth_token(auth: &AwsAuth, host: &str, port: u16, user: &str, region: &str, at: SystemTime) -> Result<SecretValue, CloudAuthError>`（SigV4 预签名 `rds-db`，有效期 900s）
  - `CloudAuthError { Credentials(String), Sign(String), Token(String), InvalidServiceAccount(String) }`

- [ ] **Step 1: 写失败测试**：
  - `sigv4_matches_aws_test_suite_get_vanilla`：AWS SigV4 官方测试套件 `get-vanilla`：凭证 `AKIDEXAMPLE` / `wJalrXUtnFEMI/K7MDENG+bPxRfiCYEXAMPLEKEY`、区域 `us-east-1`、服务 `service`、时间 `20150830T123600Z`、`GET https://example.amazonaws.com/` → `Authorization` 等于 `AWS4-HMAC-SHA256 Credential=AKIDEXAMPLE/20150830/us-east-1/service/aws4_request, SignedHeaders=host;x-amz-date, Signature=5fa00fa31553b73ebf1942676e86291e8372ff2a2260956d9b8aae1d763fbf31`。
  - `refresh_window_rule`（表驱动）：寿命 3600s 剩余 361s → false、359s → true；寿命 300s 剩余 61s → false、59s → true。
  - `rds_token_is_presigned_url_for_rds_db`：用上面的静态凭证与固定时间生成 → 以 `host:port/?Action=connect&DBUser=user&X-Amz-Algorithm=AWS4-HMAC-SHA256` 开头，含 `X-Amz-Expires=900` 与 `%2Frds-db%2Faws4_request`。
  - `gcp_service_account_json_requires_fields`：缺 `private_key` 或 `client_email` → `InvalidServiceAccount`。
  - live（缺凭证即按 D2 处理）：`aws_default_chain_signs_sts_get_caller_identity`（`LITELLM_TEST_AWS_REGION` + 默认链；经 infra-http 调用 STS → 200 且含 `<Arn>`）、`gcp_service_account_token_fetch`（`LITELLM_TEST_GCP_SA_JSON_PATH`）、`azure_client_secret_token_fetch`（`LITELLM_TEST_AZURE_TENANT_ID`、`…_CLIENT_ID`、`…_CLIENT_SECRET`）、`rds_iam_token_authenticates`（`LITELLM_TEST_RDS_HOST`、`…_PORT`、`…_USER`、`…_DB`；以 sqlx 连接 RDS 成功）。
- [ ] **Step 2: 运行确认失败**：`cargo test --profile release-fast --test test_suite infra_cloud_auth` → FAIL。
- [ ] **Step 3: 实现**（移植 `REF/rs/auth-aws/src/{aws.rs, signer.rs}`、`REF/rs/auth-gcp/src/auth.rs`、`REF/rs/auth-azure/src/{native.rs, credential_provider_cache.rs}`，按 D19：凭证获取可用 SDK 内置 HTTP，令牌与 STS 调用经 infra-http）。
- [ ] **Step 4: 运行确认通过** → passed。
- [ ] **Step 5: Commit**：`feat(infra-cloud-auth): port aws, gcp and azure credential chains with token caching`。

---

### Task 13: `litellm-infra-secrets` 核心：解析器、env 后端与读缓存（§8.13，A.3.5 local）

**Files:**
- Create: `crates/infra-secrets/{Cargo.toml, src/{lib.rs, resolver.rs, cache.rs, error.rs, backends/{mod.rs, env.rs}}}`；Modify: `crates/ports/src/secrets.rs`
- Test: `tests/test_suite/suite/infra_secrets/{mod.rs, resolver.rs}`

**Interfaces:**
- Consumes: Task 3 `SecretRef`；Task 11、12
- Produces:
  - `ports::secrets::trait SecretResolver: Send + Sync { fn resolve(&self, r: &SecretRef) -> impl Future<Output = Result<SecretValue, SecretError>> + Send; }`
  - `ports::secrets::SecretError { NotFound, Denied, BackendNotConfigured(&'static str), Malformed(String), Integrity(String), Transport(String) }`（Display 不含 secret 值与完整 ref 中的密文）
  - `SecretsConfig { pub cache_ttl: Duration /*300s*/, pub aws: Option<AwsSecretsConfig>, pub gcp: Option<GcpSecretsConfig>, pub azure: Option<AzureSecretsConfig>, pub vault: Option<VaultConfig>, pub cyberark: Option<CyberArkConfig> }`（后四个在 Task 16/17 定义字段；本任务先定义为空结构以固定配置形态）
  - `Resolver::new(cfg: SecretsConfig, http: HttpClients) -> Result<Resolver, SecretError>`，实现 `SecretResolver`
  - `cache::ReadCache`：`get(&self, key: &str, now: jiff::Timestamp) -> Option<SecretValue>`、`insert(&self, key: &str, v: SecretValue, now: jiff::Timestamp)`；只缓存成功结果（错误与 `NotFound` 不缓存，对等 `REF/rs/secrets/PARITY.md` 的 `failed_or_missing_reads_are_not_cached`）
- env 后端：读进程环境变量；不存在或非 UTF-8 → `NotFound`/`Malformed`；env 不经缓存（读进程内存即可）。

- [ ] **Step 1: 写失败测试**：
  - `env_reference_resolves_process_variable`：`secret://env/CARGO_PKG_NAME` → `litellm-test-suite`（cargo 运行测试时设置）。
  - `missing_env_variable_is_not_found`：`secret://env/LITELLM_TEST_UNSET_VAR_7F3A` → `NotFound`。
  - `unconfigured_backend_is_explicit`：`secret://vault/kv/app#token` 在无 vault 配置时 → `BackendNotConfigured("vault")`。
  - `read_cache_ttl_rule`：`cache_ttl = 300s`，t0 写入，t0+299s 命中，t0+300s 未命中。
  - `error_display_never_contains_values`：`Malformed`、`Transport` 的 Display 不含传入的值文本。
- [ ] **Step 2: 运行确认失败**：`cargo test --profile release-fast --test test_suite infra_secrets::resolver` → FAIL。
- [ ] **Step 3: 实现**（参考 `REF/rs/secrets/src/{resolver.rs, source.rs}`、`REF/rs/secrets-types/src/cache.rs`；删除 `compatibility.rs`、`PythonSecretRead`、`os.environ/` 协议，§12）。
- [ ] **Step 4: 运行确认通过** → passed。
- [ ] **Step 5: Commit**：`feat(infra-secrets): add secret resolver with env backend and success-only read cache`。

---

### Task 14: 信封加密：KeyRing、DEK/KEK、子密钥与明文缓存（§8.13，设计 ADR-007，D17）

**Files:**
- Create: `crates/infra-secrets/src/{keyring.rs, envelope.rs, plaintext_cache.rs}`；Modify: `crates/ports/src/secrets.rs`
- Modify: `crates/util/src/secret.rs`、`crates/util/Cargo.toml`（`zeroize`）
- Test: `tests/test_suite/suite/infra_secrets/envelope.rs`、`suite/util/secret.rs` 增加用例

**Interfaces:**
- Consumes: Task 8 `SealedRecord`、`KekId`；Task 13 `SecretResolver`
- Produces:
  - `litellm_util::secret::SecretValue: zeroize::ZeroizeOnDrop`
  - `KekConfig { pub id: KekId, pub source: SecretRef }`；`KeyRing::load(cfgs: &[KekConfig], resolver: &impl SecretResolver) -> Result<KeyRing, EnvelopeError>`（值为 base64 的 32 字节；重复 id → `DuplicateKek`；长度不符 → `KekLength`）；`KeyRing::from_material(id: KekId, key: SecretValue) -> Result<KeyRing, EnvelopeError>`、`KeyRing::merge(self, other: KeyRing) -> Result<KeyRing, EnvelopeError>`；`kek_ids(&self) -> BTreeSet<KekId>`
  - `ports::secrets::trait Envelope: Send + Sync { fn seal(&self, kek: &KekId, aad: &[u8], plaintext: &[u8]) -> Result<SealedRecord, EnvelopeError>; fn open(&self, rec: &SealedRecord, aad: &[u8]) -> Result<zeroize::Zeroizing<Vec<u8>>, EnvelopeError>; fn rewrap(&self, from: &KekId, wrapped_dek: &[u8], to: &KekId) -> Result<Vec<u8>, EnvelopeError>; }`，`KeyRing` 实现之
  - `EnvelopeError { KekMissing(KekId), KekLength, DuplicateKek(KekId), Decrypt, Resolve(SecretError) }`
  - `SubkeyPurpose { SourceEncoding, McpCursor, BridgeEnvelope, UiPluginToken }`、`KeyRing::derive_subkey(&self, kek: &KekId, purpose: SubkeyPurpose) -> Result<zeroize::Zeroizing<[u8; 32]>, EnvelopeError>`（HKDF-SHA256，`info = "litellm-subkey-v1|" + purpose 的 snake_case 名`）
  - `credential_aad(id: CredentialId) -> Vec<u8>`（`"credential:" + ULID 字符串`）
  - `PlaintextCache::new(ttl: Duration /*300s*/, capacity: u64 /*10_000*/)`；`get(&self, id: CredentialId, version: u64) -> Option<Arc<Zeroizing<Vec<u8>>>>`、`insert(…)`、`evict_credential(&self, id: CredentialId)`

- [ ] **Step 1: 写失败测试**（KEK 材料用 `rand::rngs::OsRng` 生成的随机 32 字节——这是密钥而非业务数据）：
  - `seal_open_round_trip`；`open_with_wrong_aad_fails`；`ciphertext_swapped_between_records_fails`（A、B 两条记录交换 `ciphertext` → `Decrypt`）；`wrapped_dek_bound_to_kek_id`（把 k1 包裹的 DEK 标成 k2 → `Decrypt`）；`unknown_kek_fails_with_kek_missing`。
  - `rewrap_preserves_plaintext_and_changes_kek`：k1 封装 → `rewrap(k1, …, k2)` → 只含 k2 的 KeyRing 能 `open`。
  - `kek_material_must_be_32_bytes`、`duplicate_kek_ids_are_rejected`。
  - `subkeys_are_deterministic_and_purpose_separated`：同 KEK 同用途两次相等；不同用途不等；不同 KEK 不等。
  - `plaintext_cache_is_keyed_by_version_and_evicts`：插入 (id, v1)；查 (id, v2) 未命中；`evict_credential(id)` 后 (id, v1) 未命中。
  - `util::secret::secret_value_zeroizes_on_drop`：`fn assert_zod<T: zeroize::ZeroizeOnDrop>() {}` 对 `SecretValue` 编译通过。
- [ ] **Step 2: 运行确认失败**：`cargo test --profile release-fast --test test_suite -- infra_secrets::envelope util::secret` → FAIL。
- [ ] **Step 3: 实现**。
- [ ] **Step 4: 运行确认通过** → passed。
- [ ] **Step 5: Commit**：`feat(infra-secrets): add kek keyring, envelope encryption and versioned plaintext cache`。

---

### Task 15: `CredentialRepo` 与凭证用例（§8.13、§7.3.5）

**Files:**
- Create: `crates/ports/src/credentials.rs`、`crates/infra-postgres/src/credentials.rs`、`crates/app/src/secrets/{mod.rs, credentials.rs}`
- Test: `tests/test_suite/suite/infra_postgres/credentials.rs`、`tests/test_suite/suite/app/credentials.rs`

**Interfaces:**
- Consumes: Task 3（`parse_payload`、`validate_scope`）、Task 7（bump）、Task 9（快照）、Task 14（`Envelope`、`PlaintextCache`、`credential_aad`）
- Produces:
  - `ports::credentials::NewCredential { pub id: CredentialId, pub scope: CredentialScope, pub owner_user: Option<UserId>, pub name: String, pub kind: CredentialKind, pub allowed_provider: Option<String>, pub allowed_origins: Vec<String>, pub sealed: SealedRecord }`
  - `ports::credentials::trait CredentialRepo { fn insert(&self, c: &NewCredential) -> impl Future<Output = Result<u64 /*version*/, CredentialRepoError>> + Send; fn replace_sealed(&self, id: CredentialId, expected_version: u64, sealed: &SealedRecord) -> impl Future<Output = Result<u64, CredentialRepoError>> + Send; }`；两者在同一事务中 bump 凭证所属作用域（`owner_org` 为空 → `Global`）
  - `CredentialRepoError { DuplicateName, VersionConflict, Db(String) }`
  - `app::secrets::CredentialService<R: CredentialRepo, E: Envelope>`：`create(&self, scope: CredentialScope, owner_user: Option<UserId>, name: &str, kind: CredentialKind, payload_json: &[u8], active_kek: &KekId) -> Result<CredentialId, CredentialServiceError>`（先 `parse_payload` + `validate_scope`，再 `seal(aad = credential_aad(id))`，再 insert；校验失败不写库）、`update_payload(…)`（成功后 `PlaintextCache::evict_credential`）、`open(&self, row: &CredentialRow) -> Result<CredentialPayload, CredentialServiceError>`（缓存键 `(id, version)`）

- [ ] **Step 1: 写失败测试**：
  - `org_credential_with_external_reference_is_rejected_before_db`（返回 `Validation(ExternalReferenceNotAllowed)`，表中 0 行）。
  - `stored_ciphertext_does_not_contain_plaintext`：内联 `api_key = "sk-test-<随机 32 字符>"` → 表中 `ciphertext`、`wrapped_dek` 均不含该字节串。
  - `create_then_snapshot_then_open_round_trips`：经 Reloader 快照取 `CredentialRow` → `open` 得到相同 payload（比较 `expose()`）。
  - `update_bumps_version_notifies_and_evicts_old_plaintext`：更新后 version + 1、快照中为新密文、`open` 返回新值、缓存中 (id, 旧 version) 未命中。
  - `duplicate_name_in_same_owner_is_rejected`；`same_name_in_different_orgs_is_allowed`。
  - `owner_user_requires_org_is_enforced_by_db_and_domain`。
- [ ] **Step 2: 运行确认失败**：`cargo test --profile release-fast --test test_suite -- infra_postgres::credentials app::credentials` → FAIL。
- [ ] **Step 3: 实现**；`xtask sqlx-prepare`。
- [ ] **Step 4: 运行确认通过** → passed。
- [ ] **Step 5: Commit**：`feat(app): store envelope-encrypted credentials with scope validation`。

---

### Task 16: 云 secret 后端：AWS Secrets Manager、AWS KMS、GCP Secret Manager、GCP KMS、Azure Key Vault（A.3.5，§12 secrets 行）

**Files:**
- Create: `crates/infra-secrets/src/backends/{aws_sm.rs, aws_kms.rs, gcp_sm.rs, gcp_kms.rs, azure_kv.rs}`；Modify: `resolver.rs`、`Cargo.toml`（`crc32c`、`base64`、`litellm-infra-cloud-auth`）
- Test: `tests/test_suite/suite/infra_secrets/live_cloud.rs`

**Interfaces:**
- Consumes: Task 11、12、13
- Produces（配置字段）：`AwsSecretsConfig { pub region: String, pub role_arn: Option<String>, pub external_id: Option<String> }`、`GcpSecretsConfig { pub service_account_json: Option<SecretRef> /*缺省 ADC*/ }`、`AzureSecretsConfig { pub tenant_id: Option<String>, pub client_id: Option<String>, pub client_secret: Option<SecretRef> /*缺省 default_chain*/ }`

行为（移植 `REF/rs/secrets-{aws,google,azure}/src/*`，改为经 infra-http 的 REST 调用，D19）：

| 后端 | 请求 | 结果映射 |
|---|---|---|
| aws-sm | `POST https://secretsmanager.<region>.amazonaws.com/`，`X-Amz-Target: secretsmanager.GetSecretValue`，`Content-Type: application/x-amz-json-1.1`，body `{"SecretId":…, "VersionStage":…}`，SigV4 服务名 `secretsmanager` | `SecretString` → 值，有 `json_key` 时取该键（非字符串值 → `Malformed`）；`SecretBinary` → base64 解码后 UTF-8；`ResourceNotFoundException` → `NotFound`；`AccessDeniedException` → `Denied` |
| aws-kms | `POST https://kms.<region>.amazonaws.com/`，`X-Amz-Target: TrentService.Decrypt`，body `{"CiphertextBlob": b64}` | `Plaintext` base64 → UTF-8 |
| gcp-sm | `GET https://secretmanager.googleapis.com/v1/projects/{p}/secrets/{s}/versions/{v}:access`，Bearer（scope `https://www.googleapis.com/auth/cloud-platform`） | `payload.data` base64；`payload.dataCrc32c` 存在时必须匹配，否则 `Integrity`（不缓存）；404 → `NotFound`；403 → `Denied` |
| gcp-kms | `POST https://cloudkms.googleapis.com/v1/{key_name}:decrypt`，body `{"ciphertext": b64}` | `plaintext` base64 → UTF-8 |
| azure-kv | `GET https://{vault}.vault.azure.net/secrets/{name}[/{version}]?api-version=7.4`，Bearer（scope `https://vault.azure.net/.default`） | `value`；404 → `NotFound`；403 → `Denied` |

- [ ] **Step 1: 写失败测试**：
  - 非 live：`aws_sm_request_is_signed_for_secretsmanager`（用 Task 12 的固定凭证与时间构造请求 → `Authorization` 的凭证范围为 `/<region>/secretsmanager/aws4_request`，`X-Amz-Target` 正确）；`gcp_crc_mismatch_is_integrity_error`（对一段真实响应形态的 JSON 字节，函数 `gcp_sm::decode_access_response(bytes)` 在 CRC 不符时 → `Integrity`）。
  - live（变量缺失按 D2）：`aws_sm_reads_configured_secret`（`LITELLM_TEST_AWS_REGION`、`LITELLM_TEST_AWS_SM_SECRET_ID`、`LITELLM_TEST_AWS_SM_EXPECTED`）、`aws_sm_json_key_extraction`（`LITELLM_TEST_AWS_SM_JSON_SECRET_ID`、`…_JSON_KEY`、`…_JSON_EXPECTED`）、`aws_sm_missing_secret_is_not_found`（随机 id）、`aws_kms_decrypts`（`LITELLM_TEST_AWS_KMS_CIPHERTEXT_B64`、`…_EXPECTED`）、`gcp_sm_reads_and_verifies_crc`（`LITELLM_TEST_GCP_SM_SECRET`（完整资源名）、`…_EXPECTED`、`GOOGLE_APPLICATION_CREDENTIALS` 或 `LITELLM_TEST_GCP_SA_JSON_PATH`）、`gcp_sm_missing_is_not_found`、`gcp_kms_decrypts`（`LITELLM_TEST_GCP_KMS_KEY`、`…_CIPHERTEXT_B64`、`…_EXPECTED`）、`azure_kv_reads`（`LITELLM_TEST_AZURE_*` 三项 + `LITELLM_TEST_AZURE_KV_VAULT`、`…_SECRET`、`…_EXPECTED`）、`azure_kv_missing_is_not_found`。
- [ ] **Step 2: 运行确认失败**：`cargo test --profile release-fast --test test_suite infra_secrets::live_cloud` → FAIL（编译错误）。
- [ ] **Step 3: 实现五个后端**。
- [ ] **Step 4: 运行确认通过**：local 模式 → 非 live 用例 passed、live 用例按 `skipped.tsv` 记录；凭证已提供时 `LITELLM_TEST_MODE=release cargo test --profile release-fast --test test_suite infra_secrets::live_cloud` → 全部 passed（D31：A.3.5 验收以此为准）。
- [ ] **Step 5: Commit**：`feat(infra-secrets): add aws, gcp and azure secret and kms backends over infra-http`。

---

### Task 17: HashiCorp Vault 与 CyberArk Conjur 后端（A.3.5，§12 secrets-cyberark 行）

**Files:**
- Create: `crates/infra-secrets/src/backends/{vault.rs, cyberark.rs}`；Modify: `resolver.rs`
- Test: `tests/test_suite/suite/infra_secrets/live_vault_cyberark.rs`

**Interfaces:**
- Consumes: Task 11（`TlsProfile::ClientIdentity`）、Task 13
- Produces：
  - `VaultConfig { pub addr: url::Url, pub namespace: Option<String>, pub auth: VaultAuth }`；`VaultAuth { Token { token: SecretRef }, AppRole { role_id: String, secret_id: SecretRef, mount: String /*"approle"*/ }, Cert { cert_pem_path: PathBuf, key: SecretRef, role: Option<String>, mount: String /*"cert"*/ } }`
  - `CyberArkConfig { pub url: url::Url, pub account: String, pub login: String, pub api_key: SecretRef }`
- 行为（移植 `REF/rs/secrets-hashicorp/src/{secret_manager/read.rs, cert_login.rs}`、`REF/rs/secrets-cyberark/src/secret_manager/read.rs`，不用 vaultrs，D19）：Vault KV v2 `GET {addr}/v1/{mount}/data/{path}`，头 `X-Vault-Token`、可选 `X-Vault-Namespace`；取 `data.data.<field>`（缺字段 → `NotFound`）；AppRole/Cert 登录取 `auth.client_token` 与 `lease_duration`，按 `cache::needs_refresh` 重新登录；403 → `Denied`、404 → `NotFound`。Conjur：`POST {url}/authn/{account}/{login 经 URL 编码}/authenticate`（body = api_key）→ 令牌 base64 后以 `Authorization: Token token="<b64>"` 调 `GET {url}/secrets/{account}/{kind}/{id 经 URL 编码}`；令牌缓存 7 分钟（Conjur 令牌 8 分钟有效）；401 → 重新认证一次后重试；404 → `NotFound`。

- [ ] **Step 1: 写失败测试**（全部 live，变量缺失按 D2）：`vault_token_auth_reads_kv2_field`（`LITELLM_TEST_VAULT_ADDR`、`LITELLM_TEST_VAULT_TOKEN`、`LITELLM_TEST_VAULT_MOUNT`、`…_PATH`、`…_FIELD`、`…_EXPECTED`）、`vault_approle_auth_reads_kv2_field`（另加 `…_ROLE_ID`、`…_SECRET_ID`）、`vault_missing_path_is_not_found`、`vault_missing_field_is_not_found`、`cyberark_reads_variable`（`LITELLM_TEST_CYBERARK_URL`、`…_ACCOUNT`、`…_LOGIN`、`…_API_KEY`、`…_VARIABLE_ID`、`…_EXPECTED`）、`cyberark_missing_variable_is_not_found`、`cyberark_bad_api_key_is_denied`。
- [ ] **Step 2: 运行确认失败**：`cargo test --profile release-fast --test test_suite infra_secrets::live_vault_cyberark` → FAIL（编译错误）。
- [ ] **Step 3: 实现**。
- [ ] **Step 4: 运行确认通过**：同 Task 16 Step 4 的两种模式。Vault 可由 controller 在本机以 dev 模式启动（HashiCorp Vault 或 API 兼容的 OpenBao，见 `ENVIRONMENT.md`），CyberArk 需要用户提供的 Conjur 实例。
- [ ] **Step 5: Commit**：`feat(infra-secrets): add vault kv2 and cyberark conjur backends`。

---
### Task 18: JobScheduler、advisory lock 与 `leader_epoch` 围栏（§8.16，设计 ADR-020，D21）

**Files:**
- Create: `crates/ports/src/{jobs.rs, ops.rs}`（`Role` 放 `ops`）、`crates/infra-postgres/src/jobs.rs`、`crates/app/src/jobs/{mod.rs, scheduler.rs}`
- Test: `tests/test_suite/suite/infra_postgres/jobs.rs`、`tests/test_suite/suite/app/scheduler.rs`

**Interfaces:**
- Consumes: Task 6（jobs 池）、Task 7（`Clock`）
- Produces:
  - `ports::ops::Role { All, DataPlane, Admin }`（serde/`as_str`：`all`、`data-plane`、`admin`）、`Role::runs_admin_jobs(&self) -> bool`（Admin、All）、`Role::runs_data_plane_jobs(&self) -> bool`（DataPlane、All）
  - `ports::jobs::{JobName(pub &'static str), LeaderEpoch(pub u64), LeaderLease { pub job: JobName, pub epoch: LeaderEpoch, pub instance: InstanceId }}`
  - `ports::jobs::trait JobLock: Send + Sync { fn try_acquire(&self, job: JobName) -> impl Future<Output = Result<Option<LeaderLease>, JobError>> + Send; fn release(&self, lease: &LeaderLease) -> impl Future<Output = Result<(), JobError>> + Send; fn lost(&self) -> tokio::sync::watch::Receiver<bool>; }`
  - `ports::jobs::trait JobRunRepo: Send + Sync { record_start(&self, lease: &LeaderLease), record_success(&self, lease: &LeaderLease), record_failure(&self, lease: &LeaderLease, error: &str) }`（各返回 `impl Future<Output = Result<(), JobError>> + Send`，每个都带围栏）
  - `JobError { Fenced { mine: LeaderEpoch, current: LeaderEpoch }, LockLost, Db(String), Job(String) }`
  - `litellm_infra_postgres::jobs::{job_lock_key(job: &str) -> i64, PgJobLock::connect(listen_url: &SecretValue, instance: InstanceId, pools: &PgPools) -> Result<PgJobLock, JobError>, PgJobRunRepo::new(pools: &PgPools), fence(conn: &mut PgConnection, lease: &LeaderLease) -> Result<(), JobError>}`
  - `app::jobs::{Schedule { Every(Duration), Continuous }, Job trait { fn name(&self) -> JobName; fn schedule(&self) -> Schedule; fn admin_only(&self) -> bool; fn run_once(&self, lease: &LeaderLease) -> impl Future<Output = Result<(), JobError>> + Send; }, JobScheduler<L: JobLock, R: JobRunRepo, C: Clock>}`；`JobScheduler::new(lock, runs, clock, role: Role, election_interval: Duration /*5s*/)`、`register(&mut self, job: Box<dyn DynJob>)`（`DynJob` 为 `Job` 的对象安全包装，`run_once` 返回 `BoxFuture`）、`run(self, shutdown: CancellationToken)`
- 语义：`try_acquire` 在锁连接上 `SELECT pg_try_advisory_lock($1)`；成功后在 jobs 池事务中 `INSERT INTO job_runs (job_name) VALUES ($1) ON CONFLICT DO NOTHING` + `UPDATE job_runs SET leader_epoch = leader_epoch + 1, leader_instance_id = $2, elected_at = now() WHERE job_name = $1 RETURNING leader_epoch`；锁连接每 5s `SELECT 1`，失败 → `lost` 置 true，此后所有租约作废，调度器取消运行中的任务（`CancellationToken`）并重建锁连接；`fence` = `SELECT leader_epoch FROM job_runs WHERE job_name = $1 FOR SHARE`，不等即 `Fenced`（调用方事务随之回滚）。调度器：`role` 不运行的任务不尝试选主；`Every(d)` 在上次开始后 d 到期才运行；`run_once` 前后调用 `record_start`/`record_success|record_failure`，失败只记录并等待下个周期，不退出循环。

- [ ] **Step 1: 写失败测试**：
  - `job_lock_key_is_stable`：`job_lock_key("heartbeat_cleanup")` 等于 `sha256("litellm-job:heartbeat_cleanup")` 前 8 字节大端 `i64`（测试内用 sha2 计算比对）。
  - `only_one_instance_wins_the_lock`：两个 `PgJobLock` → 一个 `Some`、一个 `None`。
  - `each_election_increments_leader_epoch`：A 获胜 epoch 1，释放后 B 获胜 epoch 2。
  - `old_leader_transaction_is_rejected_after_takeover`（退出条件）：A 获胜（epoch 1）；以 `pg_terminate_backend` 终止 A 的锁连接（`application_name = litellm_jobs` 且 `datname = current_database()`）；B 获胜（epoch 2）；A 开事务 → `fence(&mut tx, &lease_a)` → `Fenced { mine: 1, current: 2 }`；A 在 `fence` 之后的写（`UPDATE job_runs SET last_error = 'a'`）随回滚不生效。
  - `epoch_bump_waits_for_in_flight_fenced_tx`（Review Focus 5）：A 事务内 `fence` 成功后保持未提交；B 的当选事务在另一任务中启动，500ms 后仍未返回；A 提交后 B 返回 epoch 2；A 下一个事务 `fence` → `Fenced`。
  - `app::scheduler::job_runs_only_on_the_leader`：两个调度器、同一个测试任务（任务体：开事务、调用 `fence`、提交），`Every(200ms)` 运行 2s → `job_runs.leader_instance_id` 只出现一个实例、`last_success_at` 非空。
  - `app::scheduler::lock_loss_cancels_running_job_and_reelects`：任务体 sleep 5s；终止锁连接 → 任务 1s 内被取消；之后重新当选 epoch 增加。
  - `app::scheduler::data_plane_does_not_elect_admin_jobs`：`Role::DataPlane` 调度器运行 1s → `job_runs` 无该任务行。
  - `app::scheduler::failure_is_recorded_and_loop_continues`：任务返回 `Err(Job("boom"))` → `consecutive_failures = 1`、`last_error = "boom"`，下个周期再次运行。
- [ ] **Step 2: 运行确认失败**：`cargo test --profile release-fast --test test_suite -- infra_postgres::jobs app::scheduler` → FAIL。
- [ ] **Step 3: 实现**；`xtask sqlx-prepare`。
- [ ] **Step 4: 运行确认通过** → passed。
- [ ] **Step 5: Commit**：`feat(app): add leader-elected job scheduler fenced by leader epoch`。

---

### Task 19: 实例心跳、心跳清理与 KEK 轮换门槛/rewrap（§8.13、§8.16，§11 两行 KEK，D16）

**Files:**
- Modify: `crates/ports/src/{ops.rs, secrets.rs}`；Create: `crates/infra-postgres/src/{instances.rs, kek.rs}`
- Create: `crates/app/src/ops/{mod.rs, heartbeat.rs}`、`crates/app/src/secrets/kek.rs`
- Test: `tests/test_suite/suite/infra_postgres/instances.rs`、`tests/test_suite/suite/app/kek_rotation.rs`

**Interfaces:**
- Consumes: Task 14（`Envelope::rewrap`、`KeyRing`）、Task 15、Task 18
- Produces:
  - `ports::ops::InstanceHeartbeat { pub instance: InstanceId, pub role: Role, pub binary_version: String, pub schema_sha256: String, pub kek_ids: BTreeSet<KekId>, pub applied_revisions: RevisionVector, pub ready: bool, pub started_at: jiff::Timestamp, pub last_seen_at: jiff::Timestamp }`
  - `ports::ops::trait InstanceRegistry { register(&self, hb: &InstanceHeartbeat); beat(&self, instance: InstanceId, kek_ids: &BTreeSet<KekId>, revisions: &RevisionVector, ready: bool); live_instances(&self, ttl: Duration) -> Vec<InstanceHeartbeat>; delete_expired(&self, lease: &LeaderLease, ttl: Duration) -> u64; }`（`delete_expired` 带围栏）
  - `ports::secrets::trait KekStore { initialize(&self, first: &KekId) -> KekState; state(&self) -> KekState; request_rotation(&self, target: &KekId) -> KekState; set_waiting(&self, lease: &LeaderLease); activate(&self, lease: &LeaderLease, target: &KekId) -> KekState /* active = target、phase = rewrapping、bump Global */; finish(&self, lease: &LeaderLease) /* phase = idle、target = NULL、bump Global */; }`（错误类型 `KekStoreError { InvalidTransition(String), Fenced(JobError), Db(String) }`）
  - `ports::secrets::{DekTable { Credentials, TeamDeks }, WrappedDekRow { pub table: DekTable, pub id: uuid::Uuid, pub kek_id: KekId, pub wrapped_dek: Vec<u8> }, trait WrappedDekRepo { next_batch(&self, lease: &LeaderLease, not_kek: &KekId, limit: u32) -> Vec<WrappedDekRow>; replace(&self, lease: &LeaderLease, row: &WrappedDekRow, new_kek: &KekId, new_wrapped: &[u8]) -> bool /* CAS：kek_id 与 wrapped_dek 未变才更新 */; kek_ids_in_use(&self) -> BTreeSet<KekId>; }}`（`replace` 不改 `version`、不改密文，§8.13"不触碰密文"；不触发 revision，因为快照中的 `SealedRecord` 仍可由旧 KEK 解开——见下"快照一致性"）
  - `app::ops::HeartbeatLoop::run(registry, snapshot: SnapshotHandle, keyring_ids: BTreeSet<KekId>, ready: tokio::sync::watch::Receiver<bool>, interval: Duration /*15s*/, shutdown: CancellationToken)`（每次心跳写 `snapshot.load().revisions` 与 `*ready.borrow()`；Task 26 传入 `ReadinessHandle::watch()`）
  - `app::ops::HeartbeatCleanupJob { ttl: Duration /*60s*/ }`（`JobName("heartbeat_cleanup")`、`Every(60s)`、`admin_only = true`）
  - `app::secrets::kek::KekRewrapJob { store, deks, registry, envelope, ttl, batch: u32 /*500*/ }`（`JobName("kek_rewrap")`、`Every(30s)`、`admin_only = true`）
  - `app::secrets::kek::check_loaded(loaded: &BTreeSet<KekId>, state: &KekState, in_use: &BTreeSet<KekId>) -> Result<(), KekReadinessError>`；`KekReadinessError { ActiveNotLoaded(KekId), InUseNotLoaded(BTreeSet<KekId>) }`（Task 26 启动时调用，失败退出码 4）

`KekRewrapJob::run_once` 算法：

```
s = store.state()
match s.phase:
  Idle                  -> return Ok
  WaitingForInstances   ->
      live = registry.live_instances(ttl).filter(|i| i.ready)
      missing = live 中 kek_ids 不含 s.target 的实例
      if missing 非空: store.set_waiting(lease)；WARN kek_rotation_waiting {target, missing}；return Ok
      store.activate(lease, target)             # 此后新封装用 target
  Rewrapping            -> (继续)
loop:
  batch = deks.next_batch(lease, &s.active_after_activation, 500)
  if batch 为空: store.finish(lease)；INFO kek_rotation_complete；return Ok
  for row in batch: new = envelope.rewrap(&row.kek_id, &row.wrapped_dek, &target)?；deks.replace(lease, &row, &target, &new)
```

快照一致性：rewrap 只改 `wrapped_dek` 与 `kek_id`，不改密文与 version；实例持有的旧 `SealedRecord` 仍可用旧 KEK 打开（旧 KEK 在轮换完成前必须保留在配置中——D16 的启动校验保证），下次全量重载后拿到新包裹。

- [ ] **Step 1: 写失败测试**（两个 `KeyRing` 各含 k1 或 k1+k2 的随机材料，凭证经 Task 15 用 k1 创建 20 条，另插 3 条 `team_deks`）：
  - `rotation_waits_until_every_ready_instance_has_new_kek`（退出条件）：心跳 A `{k1,k2}`、B `{k1}`，均 ready；`request_rotation(k2)`；运行任务 → phase `waiting_for_instances`、active 仍 k1、23 行 `kek_id` 全为 k1；B 心跳更新为 `{k1,k2}` → 再运行 → phase `idle`、active k2、23 行全为 k2；只含 k2 的 KeyRing 能打开全部 20 条凭证；任务期间每一时刻用含 k1+k2 的 KeyRing 都能打开全部凭证（每批后抽查）。
  - `stale_instances_are_ignored_by_gate`（Review Focus 4）：B 的 `last_seen_at` 早于 `now − ttl` → 门槛只看 A → 直接激活。
  - `not_ready_instances_are_ignored_by_gate`。
  - `rewrap_is_fenced`：旧租约运行 → `Fenced`，行不变。
  - `rewrap_cas_skips_rows_updated_concurrently`：取批后、`replace` 前用 `CredentialService::update_payload` 更新其中一条 → 该条 `replace` 返回 false；下一批以新行完成。
  - `check_loaded_rules`：`loaded {k1}`、active k2 → `ActiveNotLoaded(k2)`；`loaded {k2}`、active k2、in_use `{k1,k2}` → `InUseNotLoaded({k1})`；`loaded {k1,k2}` → Ok。
  - `kek_state_initializes_once`：两次 `initialize(k1)`、`initialize(k9)` → active 仍 k1。
  - `heartbeat_cleanup_deletes_only_expired`（`infra_postgres::instances`）。
- [ ] **Step 2: 运行确认失败**：`cargo test --profile release-fast --test test_suite -- app::kek_rotation infra_postgres::instances` → FAIL。
- [ ] **Step 3: 实现**；`xtask sqlx-prepare`。
- [ ] **Step 4: 运行确认通过** → passed。
- [ ] **Step 5: Commit**：`feat(app): gate kek rotation on live instance heartbeats and rewrap deks in fenced batches`。

---

### Task 20: 目录刷新任务与远程 `CatalogSource`（§8.8 刷新与供应链信任，§8.16"目录刷新"）

**Files:**
- Modify: `crates/ports/src/catalog.rs`、`crates/infra-postgres/src/catalog.rs`；Create: `crates/infra-catalog/src/remote.rs`、`crates/app/src/catalog/{mod.rs, refresh.rs}`
- Test: `tests/test_suite/suite/app/catalog_refresh.rs`

**Interfaces:**
- Consumes: Task 4、10、11、18
- Produces:
  - `ports::catalog::{FetchedCatalog { pub bytes: bytes::Bytes, pub url: String }, trait CatalogSource { fn fetch(&self) -> impl Future<Output = Result<FetchedCatalog, CatalogSourceError>> + Send; }}`；`CatalogSourceError { Http(String), Status(u16), TooLarge, ChecksumMismatch { expected: String, actual: String } }`
  - `CatalogStore::insert_and_activate(&self, lease: &LeaderLease, kind: DocKind, raw: &[u8], doc: &CatalogDocument, url: &str) -> Result<CatalogVersionId, CatalogStoreError>`（一个事务：`fence` → 按 hash 插入或复用 → 旧 active 置 false → 新行 active → bump `Global`）
  - `litellm_infra_catalog::remote::{RefreshSourceConfig { pub url: url::Url, pub expected_sha256: Option<String>, pub pinned_commit: Option<String>, pub allow_private: Vec<ipnet::IpNet>, pub max_bytes: usize /*64 MiB*/ }, RemoteCatalogSource::new(http: &HttpClients, cfg: RefreshSourceConfig) -> Result<RemoteCatalogSource, CatalogSourceError>}`；`pinned_commit` 存在时 URL 必须为 `https://raw.githubusercontent.com/<owner>/<repo>/<40 位 hex>/…` 且 hex 等于 `pinned_commit`（构造时校验）；默认 URL 常量 `DEFAULT_CATALOG_URL = "https://raw.githubusercontent.com/BerriAI/litellm/main/model_prices_and_context_window.json"`（§8.8：默认不开启刷新，开启时必须显式配置 URL）
  - `app::catalog::CatalogRefreshJob { source, store, limits: IntegrityLimits, interval: Duration }`（`JobName("catalog_refresh")`、`admin_only = true`）；`run_once`：fetch → `parse_document` → `check_integrity(previous = active.entry_count)` → sha 与 active 相同则不变 → 否则 `insert_and_activate`；任何失败保留 last-good，返回 `JobError::Job("catalog_refresh_failed: <原因>")`（调度器记录，ERROR 日志事件 `catalog_refresh_failed`，P8 接告警）

- [ ] **Step 1: 写失败测试**（本地 HTTP 服务器提供真实目录文件及其派生；`allow_private = [127.0.0.0/8]`）：
  - `refresh_activates_new_version_and_bumps_global_revision`：服务器提供修改了一个价格的真实文件 → 新版本 active、`global` revision + 1、运行中的 `Reloader` 在 5s 内发布含新目录的快照（`snapshot.catalog.content_sha256` 为新值）。
  - `identical_content_is_no_change`：提供与 active 相同字节 → 无新行、revision 不变。
  - `integrity_failure_keeps_last_good`：提供只含 40 个条目的派生 → active 不变，`job_runs.last_error` 以 `catalog_refresh_failed` 开头。
  - `expected_sha256_mismatch_is_rejected`。
  - `oversized_document_is_rejected`：`max_bytes = 1024` → `TooLarge`。
  - `pinned_commit_must_match_url`：URL 中 commit 与配置不同 → 构造失败。
  - `refresh_is_fenced`：旧租约调用 `insert_and_activate` → `Fenced`，无新行。
  - `official_source_is_reachable_and_valid`（live，`LITELLM_TEST_NETWORK`）：默认 URL 拉取 → `parse_document` 成功且通过完整性检查（previous = 内嵌快照条目数）。
- [ ] **Step 2: 运行确认失败**：`cargo test --profile release-fast --test test_suite app::catalog_refresh` → FAIL。
- [ ] **Step 3: 实现**（重试策略移植 `REF/rs/model-catalog-refresh/src/policy.rs` 的 `RetryPolicy` 默认值：3 次、单次超时 5s、指数退避基数 2s）；`xtask sqlx-prepare`。
- [ ] **Step 4: 运行确认通过** → passed。
- [ ] **Step 5: Commit**：`feat(app): refresh the price catalog under leader election with integrity checks`。

---

### Task 21: `xtask catalog-sync`（§5.1 xtask 目录刷新，D28）

**Files:**
- Create: `xtask/src/catalog_sync.rs`；Modify: `xtask/src/{lib.rs, main.rs}`、`xtask/Cargo.toml`（`litellm-domain`、`litellm-infra-catalog`、`litellm-infra-http`、`tokio`、`url`、`ipnet`）
- Test: `tests/test_suite/suite/xtask/catalog_sync.rs`

**Interfaces:**
- Consumes: Task 4（`parse_document`、`check_integrity`）、Task 20（`RemoteCatalogSource`）
- Produces:
  - `xtask::catalog_sync::{SyncOptions { pub url: url::Url, pub expected_sha256: Option<String>, pub allow_private: Vec<ipnet::IpNet>, pub target: PathBuf, pub check_only: bool }, SyncOutcome { Unchanged, WouldUpdate { old_sha256: String, new_sha256: String, loaded: usize, failed: usize }, Updated { old_sha256: String, new_sha256: String, loaded: usize, failed: usize } }, run(opts: &SyncOptions) -> Result<SyncOutcome, XtaskError>}`
  - CLI：`cargo run --profile release-fast -p xtask -- catalog-sync [--url URL] [--sha256 HEX] [--check]`（默认 URL = `DEFAULT_CATALOG_URL`，target = `crates/infra-catalog/data/model_prices_and_context_window.json`）；`--check` 时有差异退出码 1
- 行为：previous = 现有文件 `loaded()`；完整性不过 → `XtaskError::Catalog(..)` 且不写文件；写入为同目录临时文件 + `rename`（原子）；打印 `LoadReport` 摘要（失败条目名单）。不放进 git hook（避免提交时访问网络，路线图不匹配项 6）。

- [ ] **Step 1: 写失败测试**（target 指向 `dist_dir` 中的副本，本地服务器提供派生文件）：`sync_updates_file_when_valid`（文件字节等于服务器内容）、`sync_rejects_shrunk_catalog_and_leaves_file_untouched`（文件 sha 不变）、`check_mode_reports_without_writing`（`WouldUpdate`，文件不变）、`unchanged_when_identical`。
- [ ] **Step 2: 运行确认失败**：`cargo test --profile release-fast --test test_suite xtask::catalog_sync` → FAIL。
- [ ] **Step 3: 实现**。
- [ ] **Step 4: 运行确认通过** → passed；`cargo run --profile release-fast -p xtask -- deps` → 退出码 0。
- [ ] **Step 5: Commit**：`feat(xtask): add catalog-sync sharing the runtime integrity policy`。

---

### Task 22: `litellm-infra-redis`：连接、键空间、脚本与降级状态（§4.1、§9 Redis 键空间，§12 redis 行，D13、D36）

**Files:**
- Create: `crates/infra-redis/{Cargo.toml, src/{lib.rs, config.rs, keys.rs, client.rs, script.rs, error.rs}}`
- Test: `tests/test_suite/suite/infra_redis.rs`

**Interfaces:**
- Consumes: `litellm_util::secret::SecretValue`
- Produces:
  - `RedisConfig { pub mode: RedisMode, pub key_prefix: String /*"lgw:"*/, pub connect_timeout: Duration /*2s*/, pub response_timeout: Duration /*1s*/ }`、`RedisMode { Single { url: SecretValue }, Cluster { urls: Vec<SecretValue> } }`
  - `keys::KeySpace::new(prefix: &str)`；`KeySpace::scoped(&self, family: &str, scope: &str, id: &str, rest: &[&str]) -> String` → `{prefix}{family}:{{{scope}:{id}}}[:rest…]`（例：`lgw:rl:{key:01J…}:60`，与 §9 键空间一致）；`keys::hash_tag(key: &str) -> Option<&str>`（Redis 规则：第一个 `{` 与其后第一个 `}` 之间非空）
  - `RedisClient::connect_lazy(cfg: RedisConfig) -> RedisClient`（不阻塞、不失败；后台连接，指数退避 0.5s → 30s）；`status(&self) -> RedisStatus { Up, Down { since: jiff::Timestamp, error: String } }`；`ping(&self) -> Result<Duration, RedisError>`
  - `script::Script::new(lua: &'static str) -> Script`（预计算 SHA1）；`RedisClient::eval(&self, s: &Script, keys: &[String], args: &[Vec<u8>]) -> Result<redis::Value, RedisError>`（键 hash tag 不一致 → `CrossSlot`，不发送；`EVALSHA`，遇 `NOSCRIPT` 先 `SCRIPT LOAD` 再重试一次）
  - `RedisError { CrossSlot { keys: Vec<String> }, Down, Timeout, Command(String) }`

- [ ] **Step 1: 写失败测试**（键前缀用 `TestRedis::prefix()`）：
  - `scoped_keys_follow_keyspace_and_share_hash_tag`：`scoped("rl", "key", "01J", &["60"])` = `<prefix>rl:{key:01J}:60`；与 `conc` 键 `hash_tag` 相同。
  - `multi_key_script_with_different_tags_is_rejected_before_send`：`CrossSlot`，且服务器 `INFO commandstats` 中 `cmdstat_evalsha` 调用次数不变。
  - `evalsha_reloads_after_script_flush`：执行一次 → `SCRIPT FLUSH` → 再执行成功、结果相同。
  - `reconnects_after_client_kill`：`CLIENT KILL ID <id>`（`CLIENT ID` 取得）→ 下一次 `ping` 在 5s 内成功。
  - `unreachable_redis_reports_down_without_blocking`：URL 指向已关闭的本地端口 → `connect_lazy` 立即返回、`status()` 1s 内为 `Down`、`ping` → `Err(Down)`。
  - `cluster_keys_with_same_tag_land_in_one_slot`（live，`LITELLM_TEST_REDIS_CLUSTER_URLS`）：`CLUSTER KEYSLOT` 对同 tag 的 3 个键相同；脚本在集群上执行成功。
- [ ] **Step 2: 运行确认失败**：`cargo test --profile release-fast --test test_suite infra_redis` → FAIL。
- [ ] **Step 3: 实现**（移植 `REF/rs/redis-client/src/{client.rs, connection.rs, script.rs, namespace.rs}` 与 `REF/rs/cache-redis/src/topology.rs` 的集群部分；不移植 `test_support.rs`）。
- [ ] **Step 4: 运行确认通过** → passed。
- [ ] **Step 5: Commit**：`feat(infra-redis): add lazy redis client with hash-tagged keyspace and script loading`。

---

### Task 23: `litellm-infra-tokenizer`（§12 tokenizer 行，D34）

**Files:**
- Create: `crates/ports/src/tokenizer.rs`、`crates/infra-tokenizer/{Cargo.toml, src/{lib.rs, tiktoken.rs, error.rs}}`
- Create: `tests/test_suite/fixtures/tokenizer/{o200k_texts.jsonl, cl100k_texts.jsonl, SOURCE.md}`（复制自 `REF/rs/token-counter-fast/tests/fixtures/{o200k,cl100k}/texts.jsonl`，由 Python tiktoken 生成的已验证 golden；`SOURCE.md` 写源路径与 `a713ed6bab`）
- Test: `tests/test_suite/suite/infra_tokenizer.rs`

**Interfaces:**
- Produces:
  - `ports::tokenizer::{trait Tokenizer: Send + Sync { fn count(&self, text: &str) -> Result<u64, TokenizerError>; fn name(&self) -> &'static str; }, TokenizerError { Encode(String) }}`
  - `litellm_infra_tokenizer::{Encoding { O200kBase, Cl100kBase }, TiktokenTokenizer::new(e: Encoding) -> Result<TiktokenTokenizer, TokenizerError>}`（特殊 token 的拼写按普通文本计数，对等 `REF/rs/token-counter/README.md`）

- [ ] **Step 1: 写失败测试**：`o200k_counts_match_reference_fixture`、`cl100k_counts_match_reference_fixture`（每行 `count(text) == tokens`，含空串与特殊 token 拼写行）、`names_are_stable`（`"o200k_base"`、`"cl100k_base"`）。
- [ ] **Step 2: 运行确认失败**：`cargo test --profile release-fast --test test_suite infra_tokenizer` → FAIL。
- [ ] **Step 3: 实现**（移植 `REF/rs/token-counter-tiktoken/src/{lib.rs, ranks.rs}` 的编码选择）。
- [ ] **Step 4: 运行确认通过** → passed。
- [ ] **Step 5: Commit**：`feat(infra-tokenizer): add tiktoken o200k and cl100k token counting`。

---
### Task 24: `litellm-infra-telemetry`：tracing JSON 日志与 SecretRedactor（§8.9 日志，§12 util/tracing 行）

**Files:**
- Create: `crates/infra-telemetry/{Cargo.toml, src/{lib.rs, logging.rs, redact_layer.rs}}`
- Test: `tests/test_suite/suite/infra_telemetry.rs`

**Interfaces:**
- Consumes: `litellm_util::redaction::SecretRedactor`
- Produces:
  - `LogConfig { pub level: String /*EnvFilter 指令，默认 "info"*/ }`
  - `logging::build_subscriber<W: for<'a> tracing_subscriber::fmt::MakeWriter<'a> + Send + Sync + 'static>(cfg: &LogConfig, writer: W) -> Result<(impl tracing::Subscriber + Send + Sync, LogHandle), TelemetryError>`（测试用 `tracing::subscriber::with_default`）；`logging::init_global(cfg: &LogConfig) -> Result<LogHandle, TelemetryError>`（stdout）
  - `LogHandle::set_level(&self, directive: &str) -> Result<(), TelemetryError>`（`reload` 层，热更新）
  - 输出：每行一个 JSON 对象，字段 `timestamp`（RFC 3339 UTC）、`level`、`target`、`message`、`fields`（事件字段）、`span`（当前 span 名与字段）；`message` 与全部字符串字段在格式化前经 `SecretRedactor::redact`（移植 `REF/rs/tracing/src/{layer.rs, processing.rs}`）
  - `TelemetryError { Filter(String), Reload(String), Redactor(String) }`

- [ ] **Step 1: 写失败测试**（writer 写入内存缓冲）：`json_lines_have_timestamp_level_target_message_and_fields`；`secret_value_fields_are_redacted`（`info!(key = ?SecretValue::new("sk-live-abc123def456ghi789"))` 输出不含 `sk-live`）；`sensitive_keys_and_bearer_tokens_are_redacted`（字段 `authorization = "Bearer sk-abc…"`、消息 `"api_key=sk-… failed"` → 不含原值）；`token_count_fields_are_kept`（`prompt_tokens = 123` 原样保留，对等 P0 redaction 规则）；`level_reload_takes_effect`（初始 `info` 时 `debug!` 不输出，`set_level("debug")` 后输出）。
- [ ] **Step 2: 运行确认失败**：`cargo test --profile release-fast --test test_suite infra_telemetry` → FAIL。
- [ ] **Step 3: 实现**。
- [ ] **Step 4: 运行确认通过** → passed。
- [ ] **Step 5: Commit**：`feat(infra-telemetry): emit redacted json logs with reloadable level`。

---

### Task 25: 就绪状态、`/health/live|ready` 与入站保护（§4.1、A.2 `/health/*`，D24、D25）

**Files:**
- Create: `crates/app/src/ops/readiness.rs`；Modify: `crates/app/src/ops/mod.rs`
- Create: `crates/api-http/{Cargo.toml, src/{lib.rs, ops.rs, inbound.rs}}`
- Test: `tests/test_suite/suite/api_http.rs`

**Interfaces:**
- Consumes: Task 9（`SnapshotHandle`）、Task 6（`DurabilityStatus`）、Task 22（`RedisStatus` 的值经 server 转成 app 的 `RedisHealth`）
- Produces:
  - `app::ops::{Readiness::new(cfg: ReadinessConfig { pub config_deadline: Duration, pub probe_max_age: Duration /*15s*/ }) -> (ReadinessWriter, ReadinessHandle)}`；`ReadinessWriter`：`set_started()`、`set_shutting_down()`、`set_postgres(status: PostgresHealth { Ok, ProbeFailed(String), SyncReplicationUnavailable(String) }, at: jiff::Timestamp)`、`set_redis(h: RedisHealth { Up, Down })`；`ReadinessHandle`（`Clone`）：`report(&self, snapshot: &SnapshotHandle, now: jiff::Timestamp) -> ReadinessReport`、`watch(&self) -> tokio::sync::watch::Receiver<bool>`
  - `ReadinessReport { pub status: ReadyStatus { Starting, Ready, NotReady, ShuttingDown }, pub checks: BTreeMap<&'static str, &'static str> }`：`config` ∈ {`ok`, `stale`, `starting`}、`postgres` ∈ {`ok`, `probe_failed`, `probe_stale`, `sync_replication_unavailable`}、`redis` ∈ {`ok`, `degraded`}；Ready ⇔ started ∧ ¬shutting_down ∧ `config = ok`（`SnapshotHandle::is_admissible(now, config_deadline)`）∧ `postgres = ok` 且最近一次成功探针距今 ≤ `probe_max_age`；`redis = degraded` 不影响 Ready（D13）
  - `api_http::ops::router(readiness: ReadinessHandle, snapshot: SnapshotHandle, clock: Arc<dyn Clock>) -> axum::Router`：`GET /health/live` → 200 `{"status":"alive"}`（关停中 503 `{"status":"shutting_down"}`）；`GET /health/ready` → Ready 时 200 否则 503，body `{"status": "<ready|not_ready|starting|shutting_down>", "checks": {...}}`；两路径的 `OPTIONS` → 200、`Allow: GET, OPTIONS`、`Access-Control-Allow-Methods: GET, OPTIONS`；无认证（K8s 探针）
  - `api_http::inbound::{InboundConfig { pub max_body_bytes: usize /*33_554_432*/, pub max_concurrency: usize /*4096*/, pub data_plane_cors_origins: Vec<String>, pub admin_cors_origins: Vec<String> }, apply(router: axum::Router, health: axum::Router, cfg: &InboundConfig, plane: Plane { DataPlane, Admin }) -> axum::Router}`：body 上限（`Content-Length` 预检与流式均 413）；并发上限对 `health` 以外的路由生效，超限 503 `{"error":"overloaded"}` + `Retry-After: 1`；CORS 按平面配置，列表为空则不加任何 CORS 头
- server 侧（Task 26）每 5s 调用 `persist_probe` 并 `set_postgres`；心跳 `ready` 字段取 `watch()` 当前值。

- [ ] **Step 1: 写失败测试**（`tower::ServiceExt::oneshot`，真实 PG 驱动的 `SnapshotHandle`）：
  - `live_is_200_until_shutdown`；`ready_is_503_while_starting_and_200_after_sync`；`ready_requires_recent_postgres_probe`（探针时间早于 `probe_max_age` → 503，`checks.postgres = "probe_stale"`）；`sync_replication_unavailable_is_not_ready`；`redis_down_is_degraded_but_ready`；`stale_config_after_deadline_is_not_ready`（终止监听连接后超过 `config_deadline` → 503，`checks.config = "stale"`）；`shutting_down_makes_both_probes_503`；`options_return_allow_header`。
  - `body_over_limit_is_413`（`max_body_bytes = 1024`，`POST /health/live` 带 `Content-Length: 1025` → 413；无长度头的 2 KiB 流式 body → 413）；`concurrency_limit_sheds_with_503_but_health_is_exempt`（`max_concurrency = 1`，一个挂起的非健康请求占用时，第二个非健康请求 503 且带 `Retry-After: 1`，`/health/live` 仍 200；非健康路由用测试内注册在 `apply` 之下的挂起处理器）；`cors_default_adds_no_headers_and_configured_origin_is_allowed`。
- [ ] **Step 2: 运行确认失败**：`cargo test --profile release-fast --test test_suite api_http` → FAIL。
- [ ] **Step 3: 实现**。
- [ ] **Step 4: 运行确认通过** → passed。
- [ ] **Step 5: Commit**：`feat(api-http): add health probes backed by readiness state and inbound limits`。

---

### Task 26: `litellm-server`：引导配置、`check-config`、`--role`、§8.12 启动顺序与 SIGTERM（§4.1、§8.12、§5.3，D26、D29、D30）

**Files:**
- Create: `crates/server/{Cargo.toml, src/{main.rs, cli.rs, config.rs, startup.rs, signals.rs, hot_reload.rs}}`、`config/litellm.example.toml`
- Create: `tests/test_suite/src/server.rs`（子进程支撑，D29）
- Test: `tests/test_suite/suite/server/{mod.rs, startup.rs, config.rs, roles.rs}`

**Interfaces:**
- Consumes: Task 5–25 全部
- Produces:
  - CLI：`litellm-server [--config <path>] [--role all|data-plane|admin]`（缺省 `./litellm.toml`、`all`）；`litellm-server check-config <file> [--seed <file>]`；`litellm-server schema-hash`（打印嵌入的 `SCHEMA_SHA256`）
  - 引导配置（TOML，`deny_unknown_fields`，P1 的全部键）：

    ```toml
    [server]       # listen = "0.0.0.0:4000"; public_base_url; shutdown_grace = "30s"; header_read_timeout = "10s"
    [server.inbound]  # max_body_bytes = 33554432; max_concurrency = 4096; data_plane_cors_origins = []; admin_cors_origins = []
    [log]          # level = "info"（唯一可热更新键，D26）
    [postgres]     # url = "secret://env/LITELLM_PG_URL"（SecretRef 或明文 DSN）; listen_url（直连，必填）; read_replica_url; durability = "sync_replicated"
    [postgres.pools]  # auth/admission/admin/jobs/analytics; acquire_timeout = "5s"; analytics_statement_timeout = "30s"
    [redis]        # mode = "single"|"cluster"; url / urls（可为 SecretRef）; key_prefix = "lgw:"
    [secrets]      # cache_ttl = "300s"; [secrets.aws] [secrets.gcp] [secrets.azure] [secrets.vault] [secrets.cyberark]
    [[kek]]        # id = "k1"; source = "secret://env/LITELLM_KEK_K1"（至少一项）
    [config_sync]  # check_interval = "60s"; deadline = "120s"
    [heartbeat]    # interval = "15s"; ttl = "60s"
    [readiness]    # probe_interval = "5s"; probe_timeout = "2s"; probe_max_age = "15s"
    [catalog]      # refresh_enabled = false; refresh_url; refresh_interval = "6h"; expected_sha256; pinned_commit; allow_private_cidrs = []
    [seed]         # path（可选，Task 27）
    [http]         # connect_timeout = "10s"; request_timeout = "600s"; proxy; user_agent
    ```
    时长用 humantime 形式（`"30s"`、`"6h"`）；`refresh_enabled = true` 时 `refresh_url` 必填（§8.8 默认不开启、开启须显式 URL）。`config/litellm.example.toml` 逐键注释，并写明 §4.1/§13.1 的 PG 持久性前提（WAL 落盘、同步复制到故障切换候选、禁止提升未含已确认提交的副本；`single_node_dev` 只用于功能验证）。
  - 启动步骤（每步完成记 INFO `{"startup_step": "<名>"}`，顺序固定，P6 在 `backlog_drain` 与 `scheduler` 之间插入 `license_evaluation`）：`bootstrap_config` → `secrets_kek`（Resolver、KeyRing）→ `postgres`（`PgPools::connect`、`verify_schema`、`durability::check`、`upsert_embedded`、`KekStore::initialize`、`check_loaded`、实例注册、seed 导入（Task 27））→ `redis`（`connect_lazy`，不等待）→ `listen`（`Reloader` 订阅）→ `snapshot_load`（`load_full`：目录 last-good、业务配置、revision）→ `backlog_drain`（处理订阅后积压的通知）→ `scheduler`（按 role 注册任务：`heartbeat_cleanup`、`kek_rewrap`、`catalog_refresh`（仅 `refresh_enabled`）均为 admin 任务；心跳循环与探针循环所有 role 都运行）→ `http_listen`（绑定端口）→ `ready`（`set_started`）
  - 失败退出码（D30）：配置/CLI 错误 2；`SchemaError::Mismatch|Missing` 3（不绑定端口）；PG 不可达、KEK 加载失败、`KekReadinessError` 4；其他 1。错误日志事件 `startup_failed`，字段 `step`、`error_kind`（`schema_mismatch`、`kek_not_loaded` 等）
  - SIGTERM/SIGINT：`set_shutting_down` → 停止接受新连接（axum graceful shutdown）→ 在 `shutdown_grace` 内等待在途请求 → 取消调度器与循环（释放 advisory lock）→ `PgPools::close` → 退出 0（P3 增加流与结算排空）
  - `litellm_test_suite::server::{binary_path() -> Result<PathBuf, SupportError> /*StaleServerBinary { newest_source }*/, ServerProcess::spawn(case: &str, config_toml: &str, args: &[&str], env: &[(&str, &str)]) -> Result<ServerProcess, SupportError>, ServerProcess::{base_url, log_lines() -> Vec<serde_json::Value>, wait_for_log(pred, timeout), wait_ready(timeout), sigterm(), wait_exit(timeout) -> Result<std::process::ExitStatus, SupportError>}}`（端口取 `127.0.0.1:0` 绑定后释放的空闲端口；`sigterm` 调用系统 `kill -TERM <pid>`；进程在 `Drop` 时被 kill）

- [ ] **Step 1: 写失败测试**（配置中 PG 指向 `TestDb::fresh`，KEK 经 `secret://env/…` 由 `ServerProcess::spawn` 的 `env` 传入随机 base64；`durability = "single_node_dev"`，除非用例另行说明）：
  - `startup_steps_follow_section_8_12_order`：日志中 `startup_step` 序列恰为上面的 10 个名字。
  - `ready_only_after_startup_completes`：轮询 `/health/ready`，第一次 200 出现在 `ready` 步骤日志之后。
  - `schema_mismatch_refuses_to_start`（退出条件）：启动前 `UPDATE schema_meta …` → 退出码 3、日志 `error_kind = "schema_mismatch"`、端口从未监听（连接被拒）。
  - `redis_unreachable_still_becomes_ready_with_degraded_check`。
  - `sync_replicated_durability_on_single_node_is_never_ready`：`durability` 缺省 → 进程运行、`/health/ready` 503、`checks.postgres = "sync_replication_unavailable"`。
  - `instance_without_active_kek_refuses_to_start`（Review Focus 4）：DB `kek_state.active = k2`，配置只含 k1 → 退出码 4、`error_kind = "kek_not_loaded"`。
  - `roles::data_plane_does_not_run_admin_jobs`：同库启动 `data-plane` 与 `admin` 各一个 → 30s 内 `job_runs` 中 `heartbeat_cleanup`、`kek_rewrap` 的 `leader_instance_id` 只等于 admin 实例；两实例都写 `instance_heartbeats`。
  - `config::check_config_reports_errors_with_key_paths`：未知键 `postgres.urll` → 退出码 2、stderr 含 `postgres`；`refresh_enabled = true` 缺 `refresh_url` → 2；非法 `SecretRef` → 2；合法示例 `config/litellm.example.toml`（替换 env 引用后）→ 0。
  - `config::catalog_refresh_is_disabled_by_default`：缺省配置启动后 `job_runs` 无 `catalog_refresh` 行。
  - `sigterm_flips_health_then_exits_cleanly`：`sigterm()` 后 `/health/live` 立即 503 或连接拒绝，进程在 `shutdown_grace` 内以 0 退出，advisory lock 已释放（另一实例随即当选）。
  - `header_read_timeout_closes_slow_connections`：`header_read_timeout = "1s"`，原始 TCP 只发送 `GET /health/live HTTP/1.1\r\n` 后等待 → 2s 内连接被关闭。
  - `log_level_hot_reload_and_restart_required_warning`：改写配置文件 `log.level = "debug"` → 10s 内出现 debug 行；改 `server.listen` → WARN `config_change_requires_restart`，监听地址不变。
  - `schema_hash_subcommand_prints_embedded_hash`：输出等于 `xtask::db::schema_sha256`。
- [ ] **Step 2: 运行确认失败**：`cargo build --profile release-fast -p litellm-server && cargo test --profile release-fast --test test_suite server::` → FAIL（build 失败或测试失败）。
- [ ] **Step 3: 实现**（`main.rs` 只做 CLI 分派与 tokio runtime；装配全部在 `startup.rs`；配置结构在 `config.rs`，`SecretRef` 字段在 `secrets_kek` 步骤解析）。
- [ ] **Step 4: 运行确认通过**：`cargo build --profile release-fast -p litellm-server && cargo test --profile release-fast --test test_suite server::` → passed。
- [ ] **Step 5: Commit**：`feat(server): start the gateway in section 8.12 order with roles, health and graceful shutdown`。

---

### Task 27: seed 导入（§8.12 seed，D27）

**Files:**
- Create: `crates/app/src/config/seed.rs`、`crates/infra-postgres/src/seed.rs`；Modify: `crates/ports/src/config.rs`（`SeedRepo`）、`crates/server/src/{startup.rs, cli.rs}`
- Test: `tests/test_suite/suite/app/seed.rs`、`tests/test_suite/suite/server/seed.rs`

**Interfaces:**
- Consumes: Task 3、7、14、15、26
- Produces:
  - seed TOML（`deny_unknown_fields`）：`[[credentials]] name, kind, payload = { … }`（payload 可含 `secret://` 引用，全局作用域）；`[[model_groups]] name`；`[[deployments]] model_group, provider, endpoint = { … }, credential (可选，按 name 引用), enabled = true`
  - `app::config::seed::{SeedDocument, parse_seed(text: &str) -> Result<SeedDocument, SeedError>, validate(doc: &SeedDocument) -> Result<(), SeedError>, seed_sha256(text: &str) -> String}`；`SeedError { Toml(String), Credential { name: String, error: CredentialError }, DuplicateName { kind: &'static str, name: String }, UnknownReference { kind: &'static str, name: String } }`
  - `ports::config::{SeedRows { credentials: Vec<NewCredential>, model_groups: Vec<ModelGroupRow>, deployments: Vec<DeploymentRow> }, SeedOutcome { Imported, AlreadyImported, IgnoredDbInitialized { existing: String }, trait SeedRepo { fn import_once(&self, sha256: &str, instance: InstanceId, rows: &SeedRows) -> impl Future<Output = Result<SeedOutcome, SeedRepoError>> + Send; }}`
  - `import_once`：一个事务，先 `pg_advisory_xact_lock(job_lock_key("seed_import"))`；`seed_imports` 有同 hash → `AlreadyImported`；有不同 hash → `IgnoredDbInitialized`；为空 → 插入全部实体、`seed_imports` 行、bump `Global`
  - `app::config::seed::SeedImporter<R: SeedRepo, E: Envelope>::import(&self, text: &str, active_kek: &KekId, instance: InstanceId) -> Result<SeedOutcome, SeedError>`（先 `validate`，再按 Task 15 的规则封装凭证）；`check-config --seed` 只做 `parse_seed` + `validate`

- [ ] **Step 1: 写失败测试**：
  - `app::seed::validation_errors`：未知 `model_group` 引用、重复名、payload 校验失败（字段名带上 credential 名）。
  - `app::seed::same_seed_twice_imports_once`、`different_seed_after_init_is_ignored`（第二次返回 `IgnoredDbInitialized`，实体数不变）。
  - `server::seed::concurrent_instances_import_seed_once`：两个 server 进程同时以同一 seed 启动 → `seed_imports` 1 行、每种实体各 1 份，两个进程都 ready，快照中可见 seed 实体（经 `instance_heartbeats.applied_revisions` 的 global revision ≥ 1 断言）。
  - `server::seed::check_config_validates_seed_offline`：错误 seed → 退出码 2；不需要 PG（`LITELLM_TEST_PG_ADMIN_URL` 不传给子进程）。
- [ ] **Step 2: 运行确认失败**：`cargo build --profile release-fast -p litellm-server && cargo test --profile release-fast --test test_suite seed` → FAIL。
- [ ] **Step 3: 实现**；`xtask sqlx-prepare`。
- [ ] **Step 4: 运行确认通过**：同 Step 2 命令 → passed。
- [ ] **Step 5: Commit**：`feat(app): import the declarative seed exactly once under an advisory lock`。

---

### Task 28: ADR 写入与设计、路线图、附录 A 回写（§14，设计 ADR-006/007/013/020/025/026）

**Files:**
- Create: `docs/adrs/adr_011_db_config_listen_notify_snapshots.md`（设计 ADR-006）、`adr_012_credential_envelope_encryption.md`（ADR-007）、`adr_013_runtime_environment_assumptions.md`（ADR-013）、`adr_014_job_scheduler_advisory_lock_leader_epoch.md`（ADR-020）、`adr_015_price_version_catalog_content.md`（ADR-025）、`adr_016_scoped_config_revision.md`（ADR-026）
- Modify: `docs/superpowers/specs/2026-10-31-rust-rewrite-design.md`：§14"两套编号的对应"段补 6 条映射；§9 表增加 `kek_state`、`seed_imports` 行并标"实现期回写（P1）"；§5.2 ports 表增加 `InstanceRegistry`、`KekStore`、`WrappedDekRepo`、`SeedRepo`、`JobRunRepo`、`CredentialRepo`；§8.14 增加 D19 边界一句；§8.12 增加 D14 的重载规则与 payload 形态、启动步骤名；附录 A.3.5 九行与 A.2 的 6 行 `/health/*` 状态（A.3.5：env/local 与 custom 按 Task 13 与 D18 更新；云后端按 D31 依 release 运行结果填写）
- Modify: `docs/superpowers/plans/2026-11-01-rust-rewrite-roadmap.md`：P1 节注明 D22（分区任务移 P2）、D23（cache-memory 移 P3、HF tokenizer 移 P5）、D24（/health 行重新分配）；P2 节加入"P2 交接"三条；§12 行与 A.2-g49 行同步

**Interfaces:** 无代码接口。ADR 格式按 `docs/adrs/AGENTS.md`（Context 写设计编号与实现位置模块路径；Decision；Alternatives Considered；Consequences）。

- [ ] **Step 1: 写入六篇 ADR 与三处回写。**
- [ ] **Step 2: 验证**：`ls docs/adrs` 列出 adr_011–adr_016；`cargo run --quiet --profile release-fast -p xtask -- zero-python` 退出码 0。
- [ ] **Step 3: Commit**：`docs(adr): record p1 persistence and infrastructure decisions`。

---

### Task 29: 阶段收尾验证

**Files:** 无新增；只在验证失败时修改相应源文件（提交正文说明原因）。

- [ ] **Step 1: 格式与静态检查**：`cargo fmt --all -- --check && cargo clippy --profile release-fast --workspace --all-targets -- -D warnings` → 无输出、退出码 0（报错时一次读完、统一修复后只再跑一次）。
- [ ] **Step 2: SQL 离线元数据**：`cargo run --profile release-fast -p xtask -- sqlx-prepare --check` → 退出码 0。
- [ ] **Step 3: 全量构建**：`cargo build --profile release-fast --all-features` → `Finished`，无 warning。
- [ ] **Step 4: 全量测试（唯一入口，核心退出）**：`cargo test --profile release-fast --test test_suite` → 全部 passed、0 failed、0 ignored；`dist/test_suite/skipped.tsv` 只含云凭证、远程网络、Redis Cluster、Vault/CyberArk 的 live 用例，逐条列入提交正文。
- [ ] **Step 5: 覆盖率**：`cargo llvm-cov --profile release-fast -p litellm-test-suite --test test_suite --summary-only`，过滤 `crates/domain/src` → 100%（本阶段新增的 `serde_pairs`、`secret_ref`、`credential`、`cost/catalog` 均在内）。
- [ ] **Step 6: A.3.5 验收（D31）**：凭证已到位的后端运行 `LITELLM_TEST_MODE=release cargo test --profile release-fast --test test_suite -- infra_secrets infra_cloud_auth` → passed；按结果把附录 A.3.5 对应行改为"已验收"，其余保持"实现中"并在提交正文列出缺失的变量。
- [ ] **Step 7: 门禁**：`cargo run --quiet --profile release-fast -p xtask -- zero-python && cargo run --quiet --profile release-fast -p xtask -- deps` → 均退出码 0。
- [ ] **Step 8: Commit（仅当 Step 1–7 引起修改时）**：`chore(p1): fix findings from p1 gate run`（正文写明本任务的全量编译次数）。

---
## 设计 ↔ 计划对照表

正向（设计条目 → 本计划任务）。只列 P1 负责的部分；同一条目的其余部分按路线图归属其他阶段。

| 设计条目 | P1 负责的内容 | 任务 |
|---|---|---|
| §3 约束 | release-fast、唯一测试入口、DDL SSOT、`query!`、lints | Global Constraints、Task 5、Task 29 |
| §4.1 部署形态 | `--role` 与各 role 组件、`/health/live|ready`、ready 判定（配置已加载 + PG 持久化事务）、SIGTERM 停止接收与 `shutdown_grace`、入站上限、连接池隔离与只读副本、CORS、PgBouncer 下 LISTEN 与 advisory lock 走 `listen_url` 直连、Redis Cluster 约束、PG 持久性前提 | Task 6、8、18、22、25、26 |
| §5.2 依赖规则 | 新 crate 的依赖边、infra 共享边、xtask 依赖 | 文件结构、Task 21、Task 29 |
| §5.3 运行时并发模型 | `ArcSwap<Snapshot>` + `im::HashMap` 分片、单组织重建；凭证只存密文、首次使用解密、带 TTL 的 zeroize 明文缓存；server 独占 pool 与 LISTEN 生命周期、repository 构造不做 IO、关闭前排空 | Task 8、9、14、15、26 |
| §7.3.5 凭证类型扩展 | `credential_kind` 枚举与每种结构校验、`owner_user_id`、`workload_identity` 只限平台 | Task 3、5、15 |
| §8.8 成本与模型目录（infra） | 内嵌快照按内容 hash 幂等 upsert、只用 active 版本、`catalog_versions` 完整内容、条目失败隔离、完整性策略、选主刷新与 last-good、供应链（默认关闭、显式 URL、内容 hash / 固定 commit）、`xtask catalog-sync`、精确/大小写不敏感查找、能力字段 | Task 4、10、20、21 |
| §8.9 可观测性（日志） | tracing JSON 日志、SecretRedactor 接线；配置传播与后台任务状态以结构化日志与 `job_runs` 记录（指标映射在 P3/P8） | Task 9、18、24 |
| §8.12 配置与热更新 | 引导配置与热更新部分、业务配置在 DB、范围化 revision、同事务 bump + `pg_notify`、先订阅后快照、局部/全量重载规则、60s revision 校验、失败不推进、seed（advisory lock + hash）、`schema_meta`、`check-config`、启动顺序（授权评估 P6 插入） | Task 5、7、8、9、26、27 |
| §8.13 凭证与 Secret | 信封加密（DEK/KEK）、外部引用与宿主身份只限全局、云凭证链与令牌缓存、`credential_kind`、KEK 轮换五步与实例心跳门槛、版本键明文缓存与精确驱逐、team DEK 的 rewrap、HKDF 子密钥 | Task 3、12、13、14、15、16、17、19 |
| §8.14 出站 HTTP | 唯一 reqwest 构建点、按 (purpose, endpoint, TLS, credential) 分池、HTTP/2、代理、`UrlPolicy`（建连时校验解析 IP、默认禁止重定向、凭证池按 origin 隔离）、平台放行内网 | Task 11（K8s Service 分支 §8.14.1 在 P3） |
| §8.16 后台任务与选主 | `JobScheduler`、直连 advisory lock、`leader_epoch` 围栏、任务最近成功时间与失败次数、实例心跳（每实例 15s）与心跳清理、KEK rewrap、目录刷新 | Task 18、19、20 |
| §9 数据模型（基础表） | `schema_meta`、`organizations`、`teams`、`config_revision`、`api_keys`（状态列）、`credentials`、`model_groups`、`deployments`、`team_deks`、`catalog_versions`、`price_override_versions`、`job_runs`、`instance_heartbeats`；Redis 键空间 `lgw:` 与 hash tag；DDL 删除重建流程 | Task 5、22 |
| §11 测试策略（P1 部分） | 真实 PG/Redis、live 门控与 skipped 记录、P1 负责的测试表行 | Task 1、7、9、18、19、29 |
| §12 移植矩阵 | http、cloud-auth、secrets（含 cyberark）、redis、catalog、tokenizer、tracing（redactor 层）；cache-memory 见 D23 | Task 11、12、13、16、17、22、4/10/20、23、24 |
| §13.1 灾备（P1 部分） | PG 持久性前提写入示例配置与 ready 判定；本地可证部分的测试；同步副本丢失等推迟到 adr_007 环境 | Task 6、26 |
| §14 ADR | 设计 ADR-006/007/013/020/025/026 | Task 28 |
| 附录 A.3.5 | 9 个 secret 后端 + Azure AD token provider + RDS IAM token | Task 12、13、16、17、D18 |
| 附录 A.2 `/health/*` | liveliness/liveness/readiness 的 GET 与 OPTIONS（6 行） | Task 25、26、D24 |
| 附录 A.2-g29（P10+P1） | 目录刷新用例（HTTP 在 P10） | Task 20 |
| 路线图 P1 carry | M5 serde 形态；`settlement_contract`/`settlement_basis` 可空；条目失败隔离；`arbitrary_precision`；`ApiKeyState` serde/DB 映射；xtask catalog-sync 依赖决定 | Task 2、4、5、21、D32 |

反向（任务 → 设计条目）：

| 任务 | 设计依据 |
|---|---|
| Task 1 | §11（真实 PG/Redis、live 模式）、§3 |
| Task 2 | 路线图 M5 carry、§6.4（Usage/CostBreakdown 持久化）、§8.7.1（`settlement_contract`、`settlement_basis` 可空）、§6.6（ApiKeyState）、§8.8（价格字面量精度） |
| Task 3 | §7.3.5、§8.13（凭证类型、外部引用、宿主身份）、A.3.5（引用语法） |
| Task 4 | §8.8（解析、查找、完整性）、§12 catalog 行、carry（条目失败隔离） |
| Task 5 | §9、§8.12（`schema_meta`）、§3（DDL SSOT） |
| Task 6 | §4.1（连接隔离、持久性前提）、§5.3、§13.1 |
| Task 7 | §8.12（范围化 revision、NOTIFY）、设计 ADR-026 |
| Task 8 | §8.12（一致性快照、先订阅后快照）、§4.1（`listen_url`）、设计 ADR-006 |
| Task 9 | §5.3、§8.12、§8.1（LISTEN 断开清空缓存、同步期限与 ready）、§11 表行 |
| Task 10 | §8.8（内嵌快照、active、完整内容）、设计 ADR-025 |
| Task 11 | §8.14、§12 http 行 |
| Task 12 | §8.13（云凭证链）、§12 cloud-auth 行、A.3.5（Azure AD、RDS IAM） |
| Task 13 | §8.13（外部引用）、A.3.5 local、§12 secrets 行 |
| Task 14 | §8.13（信封加密、子密钥、明文缓存）、§5.3、设计 ADR-007 |
| Task 15 | §8.13、§7.3.5、§6.3（owner） |
| Task 16 | A.3.5、§12 secrets 行 |
| Task 17 | A.3.5、§12 secrets、secrets-cyberark 行 |
| Task 18 | §8.16、设计 ADR-020、§11 表行"两个 leader 交错" |
| Task 19 | §8.13（KEK 轮换）、§8.16（心跳清理、KEK rewrap）、§9 `instance_heartbeats`、§11 两行 KEK |
| Task 20 | §8.8（刷新、供应链）、§8.16（目录刷新）、A.2-g29 |
| Task 21 | §5.1（xtask 目录刷新）、§8.8、路线图不匹配项 6 |
| Task 22 | §4.1（Redis Cluster）、§9 Redis 键空间、§8.2（降级只在准入时生效）、§12 redis 行 |
| Task 23 | §12 tokenizer 行 |
| Task 24 | §8.9 日志、§12 util/tracing 行 |
| Task 25 | §4.1（health、入站、CORS）、A.2 `/health/*` |
| Task 26 | §4.1、§8.12（引导配置、启动顺序、check-config、热更新）、§5.3、§13.1 |
| Task 27 | §8.12 seed |
| Task 28 | §14、路线图"ADR 归属"表 |
| Task 29 | §3、§11、§5.2 |

## 审查结论

### writing-plans 自审

1. **设计覆盖**：上表逐条核对路线图 P1 覆盖清单（§4.1、§5.3、§7.3.5、§8.8、§8.9、§8.12、§8.13、§8.14、§8.16、§9、§12 七行、§13.1、A.3.5、A.2 `/health/*`、六个 ADR）与全部 P1 carry；每项都有任务，唯一不在 P1 落地的是 §12 cache-memory 行（D23，理由见匹配性审查第 3 条）。
2. **步骤扫描**：每个代码步骤给出文件、签名与设计取值；测试步骤给出用例名与断言，表驱动用例给出输入表。只为测试无法唯一确定的算法写了伪代码（Task 9 重载规则、Task 19 rewrap 流程）。DDL 全文写出，因为它是 SSOT 契约而非实现细节。
3. **类型一致性**：核对了跨任务名称——`ConfigScope`/`RevisionVector`/`ConfigNotification`（Task 7 定义，8、9、19 使用）、`SealedRecord`/`KekId`/`KekState`（Task 8 定义于 `ports::secrets`，14、15、19 使用）、`CatalogDocument`（Task 4，10、20、21 使用）、`LeaderLease`/`JobError`/`fence`（Task 18，10 之后的 `insert_and_activate`、19、20 使用）、`Role`（Task 18 定义于 `ports::ops`，19、26 使用）、`SnapshotHandle`（Task 9，25、26 使用）、`ReadinessHandle`（Task 25，其 `watch()` 由 Task 26 接到 Task 19 心跳的 `ready` 参数）、`job_lock_key`（Task 18，27 复用于 seed 锁）。自审中修正了三处：(a) 目录文档解析原放 infra-catalog，但 ports/infra-postgres/xtask 都要用且 infra 边规则不允许 `infra-postgres → infra-catalog`，改放 domain（D8）；(b) xtask 原计划依赖 infra-postgres 取 schema hash，会让 `.sqlx` 过期时 xtask 无法编译从而无法再生成 `.sqlx`，改为 xtask 独立计算并加一致性测试（D10）；(c) `UsageDetail` 原拟用 internally tagged，与 `arbitrary_precision` 冲突，改外部标记并写入 Global Constraints。
4. **Review Focus**：五类情况已在 Task 9、2、11、19/26、18 加测（见文首）。
5. **篇幅**：移植类任务（11、12、13、16、17、22、23、24）引用 `REF/rs/` 源文件而不抄写代码；代码块只有测试断言、DDL 与两段算法。

### 设计 ↔ 计划匹配性审查

**核对范围**：路线图 P1 节"覆盖"所列全部设计条目、退出条件 8 项、Phase 0 终审转来的 P1 carry（M5 及其附带的四项）、controller 指定的 xtask 依赖决定；设计 §3、§5.2 约束；用户全局规则（DDL、测试入口、编译纪律、提交格式）。正向、反向两张表均无空行。

**发现的不匹配及处理**：

1. `[不匹配] §11"计费、准入、预算…一律用 testcontainers 上的真实 PG 与 Redis" ↔ Task 1：本机无 Docker，PG16 由多个项目共享 → 建议修复：保留"真实服务"的本意，改用本机服务 + 按工作树命名的独立库与键前缀，测试代码只经 `xtask::db::assert_owned_name` 守卫过的库名操作。` 已处理（D1、Task 1/5），Task 28 回写 §11 一句"testcontainers 或等价的隔离真实服务"。
2. `[不匹配] §13.1/§4.1"同步复制、同步副本不可用时暂停新调用" ↔ 本地单节点 PG：无法制造同步副本丢失 → 建议修复：本地测可证明的部分（sync 模式单节点不 ready、业务连接不降低 synchronous_commit、探针为分配 xid 的写事务），副本丢失与故障切换推迟到 adr_007 基准环境（P12 灾备演练）。` 已处理（D12、Task 6、"本地无法测试"清单）。
3. `[不匹配] 路线图 P1 覆盖 §12 cache-memory 行 ↔ P1 内无消费方：`CacheStore` port 在 P3 定义，infra 边规则不允许 infra-secrets 依赖 infra-cache-memory（明文缓存只能在 infra-secrets 内实现） → 建议修复：cache-memory 与 A.3.4 local 后端一起移到 P3。` 已处理（D23），Task 28 回写路线图。
4. `[不匹配] 路线图后台任务归属"P1：分区预创建与清理" ↔ P1 没有分区表 → 建议修复：移到 P2（首个分区表 spend_events），并在 schema.sql 以 PL/pgSQL 函数承载分区 DDL，Rust 侧静态调用（避免动态 SQL）。` 已处理（D22、"P2 交接"）。
5. `[不匹配] 路线图"A.2 /health/* 行验收" ↔ A.2-g49 中 /health 前缀的 23 行：多数依赖后续阶段的能力（deployment 健康历史 P10、授权 P6、集成连通性 P8、准入统计与排空 P3） → 建议修复：P1 只验收 liveliness/liveness/readiness 的 GET+OPTIONS 共 6 行，其余逐行指定阶段。` 已处理（D24），Task 28 回写路线图与附录 A。
6. `[不匹配] carry"settlement_contract 列、settlement_basis 可空一并落地" ↔ billing_operations 是 P2 的核心表（租约、预占外键、恢复索引都在 P2） → 建议修复：P1 落 domain 类型的 serde 与 DB 字符串映射（含与 serde 名一致的测试），并在本计划"P2 交接"写定 DDL 片段，表在 P2 建立。` 已处理（D32、Task 2）。
7. `[不匹配] §8.12"每 60s 从主库读取这一个 revision" ↔ 同节"revision 的范围化（行数 = 组织数 + 1）" → 建议修复：定期校验读取整个 revision 向量（单次索引扫描），任何作用域不一致即全量重载，与"开销不随组织数增长"的设计意图一致（只有一次查询）。` 已处理（D14、Task 9），Task 28 回写 §8.12。
8. `[不匹配] §5.2 ports 全表 ↔ P1 需要的心跳、KEK 状态、DEK rewrap、seed、任务运行记录、凭证写入接口未列出 → 建议修复：新增 InstanceRegistry、KekStore、WrappedDekRepo、SeedRepo、JobRunRepo 与 CredentialRepo 的方法集。` 已处理（D15），Task 28 回写 §5.2。
9. `[不匹配] §9 表清单 ↔ KEK active 状态与 seed 导入记录需要持久化，§9 未列 → 建议修复：新增 kek_state、seed_imports。` 已处理（D15、D16、Task 5），Task 28 回写 §9。
10. `[不匹配] §8.14"UrlPolicy 是全部出站的唯一规则源" ↔ 云 SDK 的宿主身份凭证获取（IMDS、STS、Azure/GCP 元数据端点）使用 SDK 内置 HTTP 栈 → 建议修复：凭证获取限于 SDK 固定平台端点可走其内置栈；其余所有 secret/KMS/业务出站经 infra-http；不用 vaultrs 与 AWS/GCP 服务 SDK。` 已处理（D19），Task 28 回写 §8.14。
11. `[不匹配] §8.13"KEK 只有一个 active"未说明 active 标记存放位置与新实例加入规则 ↔ Task 19 需要可在多实例间一致切换的状态 → 建议修复：active 存 DB kek_state（经 global revision 传播），实例启动校验已加载 active 与在用 KEK，否则退出码 4。` 已处理（D16）。
12. `[不匹配] §8.8 catalog_versions 含"费用上界规则表、provider spec、MCP 工具价格" ↔ 它们的生产者在 P3/P7 → 建议修复：P1 只建目录内容列，P3/P7 增加三列并纳入版本内容 hash。` 已处理（D33）。
13. `[不匹配] §8.12 seed 含"平台级 IdP 与集成" ↔ 对应表在 P6/P8 → 建议修复：P1 的 seed 只含凭证、模型组、deployment，P6/P8 扩展 seed 结构。` 已处理（D27）。
14. `[不匹配] §11"test-suite 可依赖除 server 以外的全部 crate" ↔ 启动顺序、schema_meta 拒绝启动、role、SIGTERM 必须测 server 本身 → 建议修复：以子进程运行预构建二进制并校验新鲜度；编译预算中显式计入 4 次 server 构建。` 已处理（D29、Task 26/27、编译次数预算）。
15. `[不匹配] A.3.5 custom（用户 Python secret manager 类）↔ §2.4 不执行用户 Python → 建议修复：记"不适用（附理由）"。` 已处理（D18），Task 28 回写附录。
16. `[不匹配] §12 tokenizer 行（tiktoken + HF） ↔ P1 只有 OpenAI 族编码的需求，HF tokenizer 需要模型专用 tokenizer.json 且无已验证 golden → 建议修复：P1 只交付 tiktoken，HF 随需要它的 provider 家族在 P5。` 已处理（D23、D34）。
17. `[不匹配] 用户规则"DDL 唯一、无迁移、删除重建" ↔ §9"DDL 变更流程" → 核对结论：二者一致（§9 已写明不用迁移机制、生产为"备份 → 重建 → 转换脚本恢复"）；补充一点：转换脚本同样不得是 Python（§2.4），P11/P12 的运维脚本按 shell 或 xtask 编写。` 无需修复，记录在案。
18. `[不匹配] A.3.5 云后端验收 ↔ "凭证由用户提供、不用 mock" → 建议修复：P1 退出分核心退出与 A.3.5 验收两层（D31）；凭证未到位的行保持"实现中"，不阻塞 P2 入口，但阻塞 P12 parity。` 已处理（D31、Task 29 Step 6），**需要用户确认**这一分层。

**结论**：处理后，P1 范围内的设计条目均有任务实现或有记录的阶段转移（第 3、4、5、16 条），每个任务均可追溯到设计条目，没有超出范围的任务。第 18 条（退出分层）需要用户确认；第 1、7–14 条的设计回写在 Task 28 完成，合并前设计、计划、代码三者一致。
