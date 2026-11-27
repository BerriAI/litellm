# live 验收欠账总表

整理日期 2026-11-05。只读汇总，不改任何计划、设计或代码。数据来源与统计基线如下。

| 来源 | 基线 |
|---|---|
| A 轨 `.worktrees/rust-rewrite` 与 B 轨 `.worktrees/rust-rewrite-trackb`（B 已合入 A，两者同 HEAD） | `adaa5e26da`，分支 `feature/rust-rewrite` 与 `feature/rust-rewrite-trackb` |
| C 轨 `.worktrees/rust-rewrite-trackc` | `262b8deaa6`，分支 `feature/rust-rewrite-trackc` |
| 路线图"live 验收欠账登记"、P1、P2、P3、P6 计划 | 本 worktree 的计划文件，P6 的 E-LIVE-1 行取自 C 轨计划 |
| 两个 SDD 目录的 `RESUME.md`、`progress.md`、各任务报告 | 同上 |

本表不含任何真实密钥、地址或账号。所有变量只写名字与含义。

## 0. 摘要

| 项 | 数 |
|---|---|
| 已写入代码、当前会被 skip 的 live 用例（A 与 C 合并去重） | 51 |
| 其中 A 轨独有 / C 轨独有 / 两轨共有 | 9 / 14 / 28 |
| 需要用户提供或搭建的环境与凭据项（第 1 节 G1 至 G17，G1 为开关，G17 为录制流程人力） | 17 |
| 计划中尚未编写、但同样依赖 live 环境的用例与测量（粗估，待核实） | 至少 16 个具名用例（Task 32 约 10 至 11、Task 43 的 5、Task 35 的 1），加上 Task 21、23、28、30 的 Keycloak 用例、Task 34 至 42 的录制矩阵与两项正式测量 |
| 条件性 skip（机器无非回环网卡时才跳过，不计欠账） | 1（`infra_http::k8s::connects_to_pinned_pod_with_service_host`） |

按阶段（以用例所属任务的阶段计）。

| 阶段 | 用例数 | 说明 |
|---|---|---|
| P1 | 25 | 云与自托管 secret 后端 16，云凭证链 6，远程网络 1，Redis Cluster 1，目录远程刷新 1，与 P1 计划 Task 29 记录的 25 条一致 |
| P2 | 2 | Redis 主从切换长流 1，PG 故障切换长流 1 |
| P3 | 10 | Node SDK 官方客户端 8，Redis 缓存集群 1，k6 冒烟 1 |
| P6 | 14 | Keycloak 6，Entra 2，DNS TXT 2，HIBP 1，SCIM 录制回放 2，PKCS#11 1 |
| 合计 | 51 | |

按类型。

| 类型 | 用例数 | 是否需要付费账号 |
|---|---|---|
| 只需要开关 `LITELLM_TEST_NETWORK=1`（及本机 node、npm） | 14 | 否 |
| 云厂商凭证（AWS 6、GCP 4、Azure 3） | 13 | 视资源而定，见 G2 至 G4 |
| 自托管服务或本机工具（Vault 4、CyberArk 3、Redis Cluster 3、PG 故障切换 1、Keycloak 6、SoftHSM 1、k6 1） | 19 | 否，均有免费自托管形态，但需要搭建 |
| 第三方租户或域名（Entra 2、DNS TXT 1、Okta 与 Entra SCIM 录制 2） | 5 | 租户与域名可能产生费用，待核实 |
| 合计 | 51 | |

在 `LITELLM_TEST_MODE=release` 或 `record` 下，这 51 个用例缺变量时不再 skip 而是失败（`tests/test_suite/src/live.rs` 的 `evaluate`）。路线图规定这些欠账在 P12 严格发布模式切换前必须清偿。

最小投入结论见第 5 节。不付费、不装 Keycloak 与 Ollama 的前提下，最多能解锁 26 个。

## 1. 用户需要提供什么（按环境与凭据项分组）

"用例数"指当前已写入的 skip 用例。"阻塞"指保持"实现中"、不能记"已验收"的验收行与阶段门槛。变量名取自代码（`git grep`），与计划文字不一致处在第 6 节列出。

| 组 | 变量或交付物 | 含义 | 用例数 | 阻塞 | 付费 | 风险提示 |
|---|---|---|---|---|---|---|
| G1 开关 | `LITELLM_TEST_NETWORK=1`，本机 `node`、`npm` | 允许出站网络。SDK 用例会用 `npm ci --ignore-scripts` 安装锁定的官方 SDK | 14 只需它，另有 3 个与别的变量同用（Entra 2、DNS 1） | P1 的 http、目录刷新验收行；P3 Task 29 SDK 契约；P6 的 HIBP 与 DNS 负向用例 | 否 | 会访问公网（example.com、官方价格目录、HIBP、npm registry）。SDK 用例只向本机测试网关发测试 key |
| G1 开关 | `LITELLM_TEST_MODE` | `local`（默认，skip）、`release`、`record`（缺变量即失败） | 51 | P12 严格发布模式 | 否 | 切到 `release` 前必须清偿全部欠账 |
| G2 AWS | `LITELLM_TEST_AWS_REGION`，Secrets Manager 用 `LITELLM_TEST_AWS_SM_SECRET_ID`、`..._SM_EXPECTED`、`..._SM_JSON_SECRET_ID`、`..._SM_JSON_KEY`、`..._SM_JSON_EXPECTED`，KMS 用 `LITELLM_TEST_AWS_KMS_CIPHERTEXT_B64`、`..._KMS_EXPECTED`，默认凭证链由环境提供 | STS 默认凭证链签名、Secrets Manager 读取与缺失、KMS 解密 | 5（`infra_cloud_auth::aws` 1，`infra_secrets::live_cloud` 4） | P1 A.3.5 的 AWS 行 | 低，需要一个 secret、一个 KMS key | 使用只读、限定资源的专用角色。KMS 密文与期望明文属于测试数据，不要用生产密钥 |
| G2 RDS IAM | `LITELLM_TEST_RDS_HOST`、`..._PORT`、`..._USER`、`..._DB`（加 `LITELLM_TEST_AWS_REGION`） | RDS IAM 令牌真实登录 | 1 | P1 A.3.5 RDS IAM 行 | 是，需要一个 RDS 实例，金额待核实 | 实例需允许 IAM 认证，用完即删 |
| G3 GCP | `LITELLM_TEST_GCP_SA_JSON_PATH`（令牌用例），`LITELLM_TEST_GCP_SA_JSON`、`..._SM_SECRET`、`..._SM_EXPECTED`、`..._KMS_KEY`、`..._KMS_CIPHERTEXT_B64`、`..._KMS_EXPECTED` | 服务账号令牌、Secret Manager（含 CRC 校验）、KMS 解密 | 4 | P1 A.3.5 的 GCP 行 | 低 | 服务账号 JSON 是长期凭据，最小权限，用后轮换 |
| G4 Azure | `LITELLM_TEST_AZURE_TENANT_ID`、`..._CLIENT_ID`、`..._CLIENT_SECRET`，Key Vault 另加 `LITELLM_TEST_AZURE_KV_VAULT`、`..._KV_SECRET`、`..._KV_EXPECTED` | 客户端密钥换令牌、Key Vault 读取与缺失 | 3 | P1 A.3.5 的 Azure 行 | 低 | 同上 |
| G5 Vault | `LITELLM_TEST_VAULT_ADDR`、`..._TOKEN`、`..._MOUNT`、`..._PATH`、`..._FIELD`、`..._EXPECTED`，AppRole 另加 `..._ROLE_ID`、`..._SECRET_ID` | KV v2 读取（token 与 AppRole）、路径与字段缺失 | 4 | P1 A.3.5 的 Vault 行 | 否，可用 Vault dev 或 OpenBao 本机实例 | 只用开发实例，不要指向生产 Vault |
| G6 CyberArk | `LITELLM_TEST_CYBERARK_URL`、`..._ACCOUNT`、`..._LOGIN`、`..._API_KEY`、`..._VARIABLE_ID`、`..._EXPECTED` | Conjur 变量读取、缺失、错误 api key 被拒 | 3 | P1 A.3.5 的 CyberArk 行 | 否，Conjur OSS 可本机容器运行（是否满足用例要求待核实） | 同上 |
| G7 Redis Cluster | `LITELLM_TEST_REDIS_CLUSTER_URLS`（逗号分隔种子节点），主从切换另加 `LITELLM_TEST_REDIS_FAILOVER_CMD` | 集群 hash tag 同槽（`infra_redis`、`infra_cache` 各 1）与长流期间主从切换（P2，需两个变量） | 3 | P1 的 Redis Cluster 路径；P2 live 验收；P3 Task 14 缓存集群行 | 否，本机三主三从即可 | 切换命令只许操作一次性 Redis，绝不碰共享实例。测试只用 `lgwtest:` 前缀键 |
| G8 PG 故障切换 | `LITELLM_TEST_PG_FAILOVER_ADMIN_URL`、`LITELLM_TEST_PG_FAILOVER_CMD`，且 `LITELLM_TEST_PG_ADMIN_URL` 必须与前者同主机同端口 | 同步副本故障切换期间在途长流的租约与结算 | 1 | P2 live 验收 | 否，但需要一套一次性的主备 PostgreSQL | 切换命令只许操作一次性实例。用例开头会校验两个 URL 同主机，不符即失败 |
| G9 Keycloak | `LITELLM_TEST_KEYCLOAK_URL`、`..._ADMIN_USER`、`..._ADMIN_PASSWORD`（master realm 管理员），Keycloak 26 与 JDK 21 | OIDC、PKCE、email_verified、hd 钉扎、harness 的 realm 与浏览器登录 | 6，已写入 | P6 核心门槛（D31）；SAML Task 21、JWT Task 23、Task 28、Task 30 的同类用例尚未写入 | 否 | 用户已决定暂不安装（路线图 2026-11-03）。只在 loopback 访问，只创建 `lgwtest-` 前缀的 realm |
| G10 Entra | `LITELLM_TEST_ENTRA_TENANT_ID`、`..._CLIENT_ID`，组超额另加 `..._CLIENT_SECRET`、`..._USER_OID`、`..._EXPECT_MIN_GROUPS`，并需 `LITELLM_TEST_NETWORK=1` | 租户钉扎对 `common` 占位 issuer 的拒绝，Graph 分页读组 | 2 | P6 live 验收行 | 租户可能免费，待核实 | 应用权限只给读组。client secret 视为长期凭据 |
| G11 DNS | `LITELLM_TEST_DNS_TXT_DOMAIN`、`LITELLM_TEST_DNS_TXT_TOKEN`（已发布在 `_litellm-verify.<domain>` 的 TXT 值），`LITELLM_TEST_NETWORK=1` | 域名认领的真实 TXT 解析 | 1 需要域名，另 1（负向，example.com）只需外网 | P6 Task 22 live 行 | 域名与 DNS 托管费用待核实 | 只用测试域名，TXT 值是测试令牌 |
| G12 SCIM 录制 | 目录 `tests/test_suite/fixtures/scim/okta_recorded` 与 `entra_recorded`；录制期需要 Okta 与 Entra 租户及公网可达的网关地址 | 回放 Okta 与 Entra 真实 SCIM 请求。驱动已交付（P6 Task 30，`support/scim_replay.rs`），目录不存在时回放 `okta_sample`、`entra_sample` 而不是 skip；真实录制是用户环境欠账 | 0 skip（回放用例 4 个：`app::identity::scim` 与 `http_identity::scim` 各 okta、entra） | P6 SCIM live 行 | 租户与公网入口待核实 | 录制内容入库前必须脱敏，格式见 `fixtures/scim/SOURCE.md`。录制变量不存在，驱动只读目录 |
| G13 PKCS#11 | `LITELLM_TEST_PKCS11_MODULE`、`..._TOKEN_LABEL`、`..._PIN`、`..._KEY_LABEL`（SoftHSM2 或真实 HSM 上的 Ed25519 测试 key） | license 签发器的 PKCS#11 往返 | 1 | P6 Task 11 live 行 | 否，SoftHSM2 免费，本机当前未安装 | PIN 只放 git 排除的 `test-env.local.sh` |
| G14 G3 工具与基准环境 | 本机 `k6`；adr_007 第 2 节的基准环境（2 台网关、PgBouncer、PG 主 8 vCPU 64 GiB、Redis 3 主 3 从、mock 上游、16 vCPU 压测机），`calibration.toml`、`attestation.toml` | k6 冒烟 1 个用例（不出结论）。正式 G3 事务级测量与含 HTTP 的 k6 延迟测量不是 skip 用例，是人工运行的测量 | 1（冒烟，k6 当前未安装） | P2 退出前提（正式测量）；P3 Task 44，失败阻塞 P3 退出与切换 | 正式环境是，金额待核实 | 本机结果只能标 `non_conforming`，不得代替。负载 1 分钟均值 >= 35 时驱动会丢请求 |
| G15 Ollama | 本机或可达的 Ollama 与模型，变量 `LITELLM_TEST_OLLAMA_URL`（基址，不含 `/v1`）、`LITELLM_TEST_OLLAMA_MODEL`（目录中有价格的聊天模型）、`LITELLM_TEST_OLLAMA_EMBED_MODEL`（`embeddings_live` 用）；缺变量时 local 模式 skip 并写 `skipped.tsv`，release/record 失败 | P3 首个端到端路径与真实流式用例 | 8 个已写入并 skip（P3 Task 32，E-T32-1）：`infra_providers::ollama::{chat_non_stream_and_stream_live, embeddings_live, generate_tc_live}`，`e2e::ollama::{chat_through_gateway_settles_authoritative, stream_disconnect_partial_evidence_live, hedge_loser_cancelled_and_settled_partial_live, sigterm_drains_inflight_stream_live, fault_proxy_cut_after_commit_live}` | P3 Task 32 验收行、D39 对冲败者结算、探活计费、SDK 流式的替代上游 | 否 | 用户已决定暂不安装。补验另含：org-private 发现与探活无法对本机假 ollama 演示（组织 deployment 的 endpoint 必须是公网地址，回环与私网被校验与 UrlPolicy 拒绝），需有可达的私有或公网 Ollama 的环境 |
| G16 provider 凭证 | 15 个样板 provider 中除 Ollama 外 14 个的专用凭证：openai、azure（OpenAI）、anthropic、bedrock、vertex_ai、gemini、azure_ai、cohere、mistral、deepseek、xai、groq、fireworks_ai、together_ai | Task 33 至 44 的录制与回放，Task 40 至 43 依赖其录制 | 0（未写入） | P3 退出（`LITELLM_TEST_MODE=release` 下 Part B 全过）、P5 与 P12 对等 | 是，金额待核实 | 每个批次用专用凭证或专用项目、关闭时间窗，录制钩子在捕获时替换鉴权头。凭证只经 `SecretValue`，不得进日志与录制 |
| G17 录制流程人力 | 录制审阅人，批次关闭 72 小时后的 provider 用量导出（adr_010 的 O2） | Task 33 的批次流程与对账 | 0 | P3 退出、P12 离线回放门禁（R6） | 否 | 无导出的 provider 只靠人工审阅，见 adr_010 |

## 2. 全量被 skip 用例清单

测试路径为 `cargo test --profile release-fast --test test_suite` 下的完整路径（模块路径加函数名）。"轨"栏中 A 表示只在 A 轨存在，C 表示只在 C 轨存在，共表示两轨都有。"替代"栏说明能否用本机假上游替代。依路线图执行规则，live 用例不得被模拟上游或模拟 IdP 替代，下表"替代"栏指的是已存在、用于覆盖同一逻辑而非同一验收行的本地用例。

### 2.1 P1（25 个，共）

| # | 测试路径 | 任务 | skip 条件变量 | 轨 | 本地替代 |
|---|---|---|---|---|---|
| 1 | `infra_cloud_auth::aws::aws_default_chain_signs_sts_get_caller_identity` | P1 T12 | `LITELLM_TEST_AWS_REGION` | 共 | 签名构造由固定凭证用例覆盖，不能证明真实 STS 接受 |
| 2 | `infra_cloud_auth::azure::azure_client_secret_token_fetch` | P1 T12 | `LITELLM_TEST_AZURE_TENANT_ID`、`..._CLIENT_ID`、`..._CLIENT_SECRET` | 共 | 无 |
| 3 | `infra_cloud_auth::azure::token_errors_carry_no_urls` | P1 T12 | `LITELLM_TEST_NETWORK` | 共 | 无 |
| 4 | `infra_cloud_auth::gcp::gcp_service_account_token_fetch` | P1 T12 | `LITELLM_TEST_GCP_SA_JSON_PATH` | 共 | 无 |
| 5 | `infra_cloud_auth::gcp::application_default_never_falls_back_to_the_gcloud_cli` | P1 T12 | `LITELLM_TEST_NETWORK` | 共 | 无 |
| 6 | `infra_cloud_auth::rds::rds_iam_token_authenticates` | P1 T12 | `LITELLM_TEST_AWS_REGION`、`LITELLM_TEST_RDS_HOST`、`..._PORT`、`..._USER`、`..._DB` | 共 | 令牌生成格式由本地用例覆盖，真实认证无替代 |
| 7 | `infra_http::client::public_https_request_succeeds` | P1 T11 | `LITELLM_TEST_NETWORK` | 共 | 本机 HTTPS 夹具覆盖客户端逻辑，公网可达无替代 |
| 8 | `infra_redis::cluster_keys_with_same_tag_land_in_one_slot` | P1 T22 | `LITELLM_TEST_REDIS_CLUSTER_URLS` | 共 | 单点用例覆盖脚本逻辑 |
| 9 | `app::catalog_refresh::official_source_is_reachable_and_valid` | P1 T20 | `LITELLM_TEST_NETWORK` | 共 | 本地源用例覆盖解析与完整性检查 |
| 10 | `infra_secrets::live_cloud::aws_sm_reads_configured_secret` | P1 T16 | `LITELLM_TEST_AWS_REGION`、`..._AWS_SM_SECRET_ID`、`..._AWS_SM_EXPECTED` | 共 | 请求签名由非 live 用例覆盖 |
| 11 | `infra_secrets::live_cloud::aws_sm_json_key_extraction` | P1 T16 | `LITELLM_TEST_AWS_REGION`、`..._AWS_SM_JSON_SECRET_ID`、`..._JSON_KEY`、`..._JSON_EXPECTED` | 共 | 同上 |
| 12 | `infra_secrets::live_cloud::aws_sm_missing_secret_is_not_found` | P1 T16 | `LITELLM_TEST_AWS_REGION` | 共 | 同上 |
| 13 | `infra_secrets::live_cloud::aws_kms_decrypts` | P1 T16 | `LITELLM_TEST_AWS_REGION`、`..._AWS_KMS_CIPHERTEXT_B64`、`..._KMS_EXPECTED` | 共 | 无 |
| 14 | `infra_secrets::live_cloud::gcp_sm_reads_and_verifies_crc` | P1 T16 | `LITELLM_TEST_GCP_SM_SECRET`、`..._SM_EXPECTED`、`..._GCP_SA_JSON` | 共 | CRC 由 RFC 3720 官方向量用例覆盖 |
| 15 | `infra_secrets::live_cloud::gcp_sm_missing_is_not_found` | P1 T16 | `LITELLM_TEST_GCP_SM_SECRET`、`..._GCP_SA_JSON` | 共 | 无 |
| 16 | `infra_secrets::live_cloud::gcp_kms_decrypts` | P1 T16 | `LITELLM_TEST_GCP_KMS_KEY`、`..._KMS_CIPHERTEXT_B64`、`..._KMS_EXPECTED`、`..._GCP_SA_JSON` | 共 | 无 |
| 17 | `infra_secrets::live_cloud::azure_kv_reads` | P1 T16 | Azure 三变量加 `LITELLM_TEST_AZURE_KV_VAULT`、`..._KV_SECRET`、`..._KV_EXPECTED` | 共 | 无 |
| 18 | `infra_secrets::live_cloud::azure_kv_missing_is_not_found` | P1 T16 | Azure 三变量加 `LITELLM_TEST_AZURE_KV_VAULT` | 共 | 无 |
| 19 | `infra_secrets::live_vault_cyberark::vault_token_auth_reads_kv2_field` | P1 T17 | `LITELLM_TEST_VAULT_ADDR`、`..._TOKEN`、`..._MOUNT`、`..._PATH`、`..._FIELD`、`..._EXPECTED` | 共 | 本机无 Vault，计划全部走 live |
| 20 | `infra_secrets::live_vault_cyberark::vault_approle_auth_reads_kv2_field` | P1 T17 | 上行加 `..._ROLE_ID`、`..._SECRET_ID` | 共 | 同上 |
| 21 | `infra_secrets::live_vault_cyberark::vault_missing_path_is_not_found` | P1 T17 | `LITELLM_TEST_VAULT_ADDR`、`..._TOKEN`、`..._MOUNT`、`..._PATH`、`..._FIELD` | 共 | 同上 |
| 22 | `infra_secrets::live_vault_cyberark::vault_missing_field_is_not_found` | P1 T17 | 同上 | 共 | 同上 |
| 23 | `infra_secrets::live_vault_cyberark::cyberark_reads_variable` | P1 T17 | `LITELLM_TEST_CYBERARK_URL`、`..._ACCOUNT`、`..._LOGIN`、`..._API_KEY`、`..._VARIABLE_ID`、`..._EXPECTED` | 共 | 同上 |
| 24 | `infra_secrets::live_vault_cyberark::cyberark_missing_variable_is_not_found` | P1 T17 | `LITELLM_TEST_CYBERARK_URL`、`..._ACCOUNT`、`..._LOGIN`、`..._API_KEY` | 共 | 同上 |
| 25 | `infra_secrets::live_vault_cyberark::cyberark_bad_api_key_is_denied` | P1 T17 | CyberArk 四变量加 `..._VARIABLE_ID` | 共 | 同上 |

### 2.2 P2（2 个，共）

| # | 测试路径 | 任务 | skip 条件变量 | 轨 | 本地替代 |
|---|---|---|---|---|---|
| 26 | `app::billing::live::pg_failover_long_stream` | P2 T11 | `LITELLM_TEST_PG_FAILOVER_ADMIN_URL`、`..._PG_FAILOVER_CMD`、`LITELLM_TEST_PG_ADMIN_URL` | 共 | `terminate_own_backends` 模拟连接中断（D11），不等于真实同步副本切换 |
| 27 | `app::admission::live::redis_replica_switch_long_stream` | P2 T21 | `LITELLM_TEST_REDIS_CLUSTER_URLS`、`..._REDIS_FAILOVER_CMD` | 共 | `app::admission::e2e::long_stream_survives_redis_connection_loss`（`CLIENT KILL ID` 模拟） |

### 2.3 P3（10 个）

| # | 测试路径 | 任务 | skip 条件 | 轨 | 本地替代 |
|---|---|---|---|---|---|
| 28 | `infra_cache::redis::cluster_keys_share_slot` | P3 T14 | `LITELLM_TEST_REDIS_CLUSTER_URLS` | 共 | 单点用例 |
| 29 | `sdk::errors_openai_rate_limit_parsed` | P3 T29 | `LITELLM_TEST_NETWORK=1`、`node`、`npm` | A | 同名 `*_wire` 用例不依赖 Node，已覆盖线上字节 |
| 30 | `sdk::errors_openai_cost_unbounded_402` | P3 T29 | 同上 | A | `errors_openai_cost_unbounded_402_wire` |
| 31 | `sdk::errors_openai_budget_exceeded_402` | P3 T29 | 同上 | A | `errors_openai_budget_exceeded_402_wire` |
| 32 | `sdk::errors_openai_auth_401` | P3 T29 | 同上 | A | `errors_openai_auth_401_wire` |
| 33 | `sdk::errors_anthropic_rate_limit_parsed` | P3 T29 | 同上 | A | `errors_anthropic_rate_limit_wire` |
| 34 | `sdk::errors_anthropic_billing_cost_unbounded_402` | P3 T29 | 同上 | A | `errors_anthropic_billing_cost_unbounded_402_wire` |
| 35 | `sdk::errors_anthropic_billing_budget_exceeded_402` | P3 T29 | 同上 | A | `errors_anthropic_billing_budget_exceeded_402_wire` |
| 36 | `sdk::errors_invalid_control_400_names_param` | P3 T29 | 同上（函数内对两个 SDK 各调一次，skip 日志可能出现两行同名记录） | A | `errors_invalid_control_400_names_param_wire` |
| 37 | `bench_g3::g3_k6_smoke` | P3 T31 | 本机无 `k6` 可执行文件 | A | 无。注意它只是工具冒烟，结果恒为 `non_conforming`，不构成 G3 结论 |

编号 28 在 P3 计划里属 Task 14，但 P1 计划 Task 29 记录的 25 条不含它，所以 P1 25 条与 P3 的 10 条不重叠。

### 2.4 P6（14 个，C 轨）

| # | 测试路径 | 任务 | skip 条件 | 轨 | 本地替代 |
|---|---|---|---|---|---|
| 38 | `harness::keycloak_realm_is_created_and_deleted` | P6 T1 | `LITELLM_TEST_KEYCLOAK_URL`、`..._ADMIN_USER`、`..._ADMIN_PASSWORD` | C | 无，依路线图规则不得用模拟 IdP |
| 39 | `harness::browser_completes_keycloak_password_login` | P6 T1 | 同上 | C | 浏览器夹具的非 Keycloak 用例覆盖重定向与 cookie 逻辑 |
| 40 | `app::identity::sso::oidc_end_to_end_platform_jit_keycloak` | P6 T20 | Keycloak 三变量 | C | 授权码与 PKCE 的本地夹具用例 |
| 41 | `app::identity::sso::pkce_s256_is_always_sent_keycloak` | P6 T20 | 同上 | C | 同上 |
| 42 | `app::identity::sso::email_verified_false_is_untrusted_keycloak` | P6 T20 | 同上 | C | domain 层 `email_trusted` 用例 |
| 43 | `app::identity::sso::hd_pinning_keycloak` | P6 T20 | 同上 | C | domain 层钉扎规则用例 |
| 44 | `app::identity::sso::entra_tid_pinning` | P6 T20 | `LITELLM_TEST_ENTRA_TENANT_ID`、`..._CLIENT_ID`、`LITELLM_TEST_NETWORK` | C | domain 层 `identity::tid_pinning_rules` |
| 45 | `app::identity::sso::entra_group_overage_falls_back_to_graph` | P6 T20 | `LITELLM_TEST_ENTRA_TENANT_ID`、`..._CLIENT_ID`、`..._CLIENT_SECRET`、`..._USER_OID`、`..._EXPECT_MIN_GROUPS`、`LITELLM_TEST_NETWORK` | C | 无 |
| 46 | `app::identity::local::hibp_rejects_breached_password` | P6 T18 | `LITELLM_TEST_NETWORK` | C | 本地密码策略用例，不含真实 HIBP 应答 |
| 47 | `app::identity::domains::verify_job_marks_verified_on_matching_txt` | P6 T22 | `LITELLM_TEST_NETWORK`、`LITELLM_TEST_DNS_TXT_DOMAIN`、`..._DNS_TXT_TOKEN` | C | 脚本化解析器的本地用例，真实 `TxtResolver` 无替代 |
| 48 | `app::identity::domains::verify_job_leaves_pending_without_txt` | P6 T22 | `LITELLM_TEST_NETWORK` | C | 同上 |
| 49 | `app::identity::scim::recorded_okta_requests_replay`、`http_identity::scim::recorded_okta_requests_replay` | P6 T30 | 不再 skip：回放 `okta_sample`，`okta_recorded` 存在时追加回放；真实录制仍是欠账 | C | 样本由 Okta 公开文档写成，不代表真实租户的字节 |
| 50 | `app::identity::scim::recorded_entra_requests_replay`、`http_identity::scim::recorded_entra_requests_replay` | P6 T30 | 同上，`entra_sample` 与 `entra_recorded` | C | 同上 |
| 51 | `xtask::license::pkcs11_sign_roundtrip` | P6 T11 | `LITELLM_TEST_PKCS11_MODULE`、`..._TOKEN_LABEL`、`..._PIN`、`..._KEY_LABEL` | C | 软件密钥签发与验签用例 |

### 2.5 计划中尚未编写的 live 欠账（粗估，待核实）

| 阶段与任务 | 内容 | 依赖 | 已知数量 |
|---|---|---|---|
| P3 Task 32 | 8 个具名 live 用例（见 G15 行，变量 `LITELLM_TEST_OLLAMA_{URL,MODEL,EMBED_MODEL}`）；`count_tokens_estimated_header` 与 D39/SIGTERM/断流的等价用例对 `FakeOllama` 已在任何环境运行；另需补验 org-private 发现与探活 | G15 | 8 个 live 用例 + 1 项 org-private 补验 |
| P3 Task 33 至 42 | 14 个 provider 的录制批次、回放、桥接器响应方向、路由与流式端到端 | G16、G17 | 数量由 adr_010 的 `N_min` 公式决定，待核实。Task 33 的流程与清单已交付：`tests/test_suite/fixtures/replay/README.md`（批次流程、O2 导出放置、审阅签字）与 `e2e::record_plan::cells_cover_minimums`（由附录 A.1 的 15 行推导 73 格并核对清单（gemini ct 非原生，不适用），本地运行）。待补验：Task 33 Step 2（每批录制、导入、审阅、扫描、提交）与 Step 3（批次关闭 72 小时后的 O2 对账），依赖 G16、G17，尚无任何批次 |
| P3 Task 43 | `sdk::stream_openai_parses_chunks_and_usage` 等 5 个流式契约 | G1 加 Task 34、35 录制或 G15 | 5 |
| P3 Task 35 | `overload_before_commit_retried`：无机会样本时写 skip 行，属规定内的跳过 | G16 | 1，机会项最少为 0，release 下不失败但须列入发布报告 |
| P3 Task 34 | 17 个 skip 用例：`e2e::recorded::openai::{chat,resp,tc}_{non_stream,stream}`、`emb_non_stream`、`error_samples_401_400_404_context`，`e2e::recorded::azure::` 的同名 7 个加 `content_filter_sample`（无录制时 local 记 skip，release 失败），`e2e::recorded::openai::service_tier_flex_priced`（变量 `LITELLM_TEST_OPENAI_API_KEY`、`LITELLM_TEST_OPENAI_FLEX_MODEL`）。响应与流解析另有依据官方文档示例构造的夹具（标注 doc example, not recorded），录制到位后替换或确认 | G16 | 17（16 个录制格加 1 个 live）。回放为适配器层比较（F3、F5、F6、F9 与上游错误码），F1、F7、F8、F10 待网关层回放。Azure AD 经服务端解析凭证未接线，只验证 api-key 路径 |
| P3 Task 44 与 P2 Task 9 | 正式 G3 测量，非 skip 用例，是人工运行的协议 | G14 | 2 项测量 |
| P6 Task 21、23、28、30 | SAML 的 Keycloak 用例、JWT 与 introspection、`oidc_and_saml_full_browser_flows`、`l1_core_capabilities_survive_every_license_state` 的平台 OIDC 部分 | G9 | 待核实，任务尚未完成 |
| P6 Task 21 入口条件 | musl 与 aarch64 构建检查、xmlsec1 交叉对比、ADFS SHA-384/512 样本、公开真实样本 | 本机工具与公开样本 | 不是环境变量，是欠账登记中明确要补做的项 |
| P8 Task 22 | AgentOps 联调：`POST {auth_endpoint}` 以 `{"api_key"}` 换取 JWT（应答字段 `token`、`exp` 声明）、JWT 带 `Authorization: Bearer` 投递 OTLP、默认主机与 `auth_endpoint` 的真实值。换 token 的端点现按裁定只允许与 `endpoint` 同源，真实厂商若用不同主机则需改裁定。`live::agentops::roundtrip` 按 E-LIVE-1 skip | AgentOps 账号与 api key | 1 个 live 用例 + 厂商文档核对 |
| P8 Task 22、23、24 | 其余 OTLP 预设与 REST 驱动的请求形态取自旧实现与厂商公开文档，未经真实厂商接收验证：arize、arize_phoenix、langfuse、langtrace、logfire、weave_otel、levo、signoz、newrelic、mlflow、traceloop，langsmith、opik、braintrust、posthog、argilla，datadog_llm_observability、galileo、literalai、deepeval | 各厂商测试项目与 key | 每个驱动 1 个接收用例，待核实 |
| P8 Task 21b | 合成 span 的六种属性映射器（genai、openinference、langfuse、weave、langtrace、legacy）的属性名取自旧 V2 mapper 源码与厂商公开文档，未经真实后端接收与显示验证（含 langfuse 的 `langfuse.observation.*`、weave 的 `weave.display_name`、langtrace 的 `llm.prompts`）。OTLP 指标（delta sum）未经真实后端接收验证，且 delta 指标在崩溃重投时可能重复计数 | 各后端测试项目 | 每个映射器 1 个接收用例，待核实 |
| P8 Task 25 | helicone（路径按提供方族选择，key 只放 `Authorization` 头，旧实现还在 `meta` 里放 `Helicone-Auth`，厂商是否仍需要待核实，`Helicone-Request-Id` 作为幂等标识待核实）、lunary、athina（`external_reference_id` 作为事件引用）、promptlayer（key 在请求体，`track-request` 无幂等键）、greenscale（用 tags 携带事件 id）的请求形态取自旧实现，未经真实厂商接收验证 | 各厂商测试项目与 key | 每个驱动 1 个接收用例，待核实 |
| P8 Task 27 | gcs_bucket、gcs_pubsub、azure_blob、azure_sentinel 的请求形态取自旧实现与厂商文档，未经真实 Google 或 Azure 服务接收验证；`SdkTokens` 对真实服务账号与 AAD 主体的取 token、Azure Storage 的 account key 认证（未实现，需 SharedKey 签名与厂商向量） | GCP 项目与服务账号，Azure 租户、存储账户、数据收集端点 | 每个驱动 1 个接收用例，待核实 |
| P8 Task 28 | datadog、datadog_metrics、clickhouse、zerobus、supabase、pointfive 的请求形态取自旧实现与厂商文档，未经真实厂商接收验证（含 zerobus 的 OAuth resource 与 authorization_details、REST insert 路径，pointfive 的 upload-url 应答字段，clickhouse 的 insert_deduplication_token 在目标表引擎上的实际去重行为，supabase 的 request_logs 表需含 event_id 唯一列）；zerobus 目标表须与 COLUMNS 完全一致 | 各厂商测试项目，ClickHouse 实例与目标表，Databricks 工作区 | 每个驱动 1 个接收用例，待核实 |
| P8 Task 29 | lago 与 openmeter 的请求形态取自旧实现与厂商文档，未经真实厂商接收验证（含 Lago 对已存在 transaction_id 的 422 `value_already_exist` 应答，文档示例，openmeter 的 CloudEvent 去重与 subject 映射，事件携带的是内部 end_user id，目的地侧需按该 id 建客户） | Lago 与 OpenMeter 测试环境 | 每个驱动 1 个接收用例，待核实 |
| P8 Task 30 | focus 导出的 FOCUS 列集合（25 列，来自对 FOCUS 1.x 必选列的记忆，未对照规范核实），EffectiveCost、ContractedCost、ListCost 取 BilledCost，S3 SigV4 PUT 与 GCS media 上传的请求形态取自厂商文档，未经真实桶接收验证，parquet 文件未用 DuckDB 或云厂商 FinOps 工具读过 ，团队列取自 A 轨的 org_team 汇总行（scope_id `<org_id>:<team_id>`）作为 FOCUS SubAccountId；存量日子没有 org_team 行（用户裁定不回填），其团队列为空；只覆盖了部分日子的余量以空团队行导出，合计恒等于组织行| 真实 S3 与 GCS 桶，FOCUS 规范文本 | 每个存储 1 个上传用例，另需 1 个读取校验，待核实 |
| P8 Task 31 | vantage、mavvrik、ternary、cloudzero、datadog_cost_management 的请求形态取自旧实现与厂商文档，未经真实厂商接收验证：Vantage multipart 上传，Mavvrik 注册与 marker 协议及签名 URL 是否接受单次 PUT（旧实现为可续传会话），Ternary upload-url 应答与签名所需头，CloudZero billing_drops 鉴权（旧实现用 Bearer）与 replace_hourly 语义，Datadog custom_costs 请求体 | 五家厂商各自的测试环境 | 每个驱动 1 个接收用例，待核实 |

### 2.6 2026-11-06 补登记

第 0 节的 51 个用例统计基线仍是 2026-11-05，下表不改动那些数字。第一张表是 P6 Task 23 新写入、当前被 skip 的 Keycloak 用例，编号接 2.4 的 51 往后排，归 C 轨，缺变量时在 `LITELLM_TEST_MODE=release` 或 `record` 下失败。

| # | 测试路径 | 任务 | 缺什么环境 | 轨 | 影响的验收行 | 切换前必须补验的级别 |
|---|---|---|---|---|---|---|
| 52 | `infra_identity::jwt::keycloak_token_verifies_with_jwks` | P6 T23 | G9，Keycloak 26 与 JDK 21，`LITELLM_TEST_KEYCLOAK_*` | C | P6 JWT 校验验收行，保持"实现中" | `release` 模式通过，P12 严格发布模式切换前清偿，属 P6 核心门槛 |
| 53 | `infra_identity::jwt::keycloak_stale_jwks_served_for_one_hour` | P6 T23 | 同上，另需能让 JWKS 端点在测试中不可达 | C | JWKS 过期后一小时内沿用旧密钥的验收行 | 同上 |
| 54 | `app::identity::api_auth::introspection_active_and_cache_keycloak` | P6 T23 | 同上，需要 introspection 端点与客户端凭据 | C | introspection 活跃判定与缓存验收行 | 同上 |

下表是不对应单个已写入 skip 用例的欠账，按字母编号。

| 编号 | 欠账 | 缺什么环境或前提 | 影响的验收行 | 切换前必须补验的级别 |
|---|---|---|---|---|
| 补-a | 依赖审计不完整。91 条 CVSS 4.0 公告无法被审计工具解析，检查实际在精简后的公告副本上运行 | 能解析 CVSS 4.0 的审计工具版本，或能完整读取全部公告的环境 | 依赖审计验收行，P6 Task 33 收尾检查。当前只能记"实现中" | Task 33 收尾前在完整公告上重跑并通过，P12 切换前复核一次 |
| 补-b | workspace 级 Linux 目标构建在既有的 `ring` 与 `aws-lc` 构建脚本中失败，与 P6 新增代码无关 | Linux 目标的交叉编译工具链，或 Linux 构建机 | 发布与交叉构建验收行，含 P6 Task 21 的 musl 与 aarch64 构建检查入口条件 | P12 切换前必须在 Linux 目标上整体构建通过 |
| 补-c | 会话撤销用例未写。测试支撑（Keycloak 管理端封装）没有对应的 admin API，无法在 live 里触发撤销 | G9，且先补测试支撑的会话撤销封装，之后才能写用例 | P6 Task 23 的会话撤销验收行 | 用例写入并在 `release` 模式通过，P12 前清偿 |
| 补-d1 | P6 Task 21 的 xmlsec1 交叉校验 CI 任务从未运行过，签名校验结果没有与独立实现对比过 | 带 `xmlsec1` 的 CI 机或本机安装 | SAML 签名校验验收行 | 首次运行并通过后才能记"已验收"，P12 前清偿 |
| 补-d2 | 其他 SAML crate 的评估未做，当前只依据 adr_034 选定的纯 Rust 实现 | 无环境依赖，是评估工作 | adr_034 的备选对比记录 | 不阻塞切换，但需在 P6 Task 33 收尾前给出结论或明确放弃 |
| 补-d3 | SAML 的 live Keycloak 用例 skip | G9 | SAML 登录与断言校验的 live 验收行 | 同第 52 至 54 行，`release` 模式通过 |
| 补-e | P4 协议类型中三处测试输入缺官方完整示例。Gemini `generateContent` 响应体、`countTokens` 响应、interactions 带 `background` 的创建请求，官方文档只有字段清单，测试载荷按字段名构造。OpenAI 示例取自官方 OpenAPI 仓库，因 platform 站点返回 403 | 真实上游录制，需 provider 凭证（G16、G17） | P4 协议类型的线格式验收行 | 在 P4 Task 21 到 22 的录制中逐字段核对并补正，P12 前清偿 |
| 补-f1 | P3 覆盖率缺口。domain 为 98.50%，app 的 admission、billing、router 三块合计 89.32%，均低于关键业务模块 100% 的要求 | 无环境依赖，需补测试 | P3 覆盖率验收行 | P3 完整退出前补到规定值，或由用户确认放宽 |
| 补-f2 | P3 Part A 验收行保持"实现中"。Ollama live、SDK 契约、Redis 集群、k6 与 G3、Task 33 到 44 的录制、Step 6 release 端到端 | G15、G1、G7、G14、G16、G17 | P3 Part A 的对应验收行 | 全部在 `release` 模式通过后才能记"已验收"，P12 前清偿 |
| 补-g | P5 Task 6 引入 `tokenizers` 的 `onig` 特性（C 代码，用户 2026-11-10 许可）。`onig_sys` 的构建脚本在 `x86_64-unknown-linux-musl` 与 `aarch64-unknown-linux-gnu` 上找不到 C 交叉编译器（`x86_64-linux-musl-gcc`），`cargo check -p litellm-infra-tokenizer --target <t>` 失败。同一原因已在 补-b 登记。依赖审计这一步，`cargo deny check licenses bans sources` 通过，advisories 因 补-a 的 CVSS 4.0 解析问题无法整体运行，改为对本任务新增的 33 个 crate 在本机公告库逐个核对：`paste 1.0.15`（`tokenizers` 的传递依赖）有 RUSTSEC-2024-0436（unmaintained，无补丁版本），其余 `base64 0.13.1`、`crossbeam-deque 0.8.8` 均在补丁范围内 | Linux 目标的交叉编译工具链或 Linux 构建机；能解析 CVSS 4.0 的审计工具 | 发布与交叉构建验收行，依赖审计验收行 | 与 补-b 一并清偿，P12 切换前在 Linux 目标上构建通过；`paste` 随 `tokenizers` 升级复核 |

依据只取自路线图与各计划原文。文字未明确的写为待用户确认。

| 阶段 | 退出条件的相关文字 | 被哪些欠账卡住 | 能否先退出、欠账后补 |
|---|---|---|---|
| P1 | D31 两层退出。核心退出（P2 入口）是除云凭证 live 组外全部测试通过。A.3.5 验收是后端在 `release` 模式通过才记"已验收" | G2、G3、G4、G5、G6、G7（Redis Cluster 路径）、G1（P1 远程网络用例） | 明文：核心退出已成立（路线图记录"已退出（核心退出），live 验收待凭证"）。A.3.5 的 live 行"在 P12 parity 前补齐" |
| P2 | D31 两层退出。核心退出（P3 入口）是除 live 组外全部通过，加上 G3 先测有符合 adr_007 环境的结论。live 验收（PG 真实切换、Redis 主从切换）"此前不阻塞 P3，阻塞 P12 对等门禁" | live 部分是 G7、G8。核心部分是 G14 的正式 G3 事务级测量 | live 验收：明文可先退出、后补。正式 G3 测量：E-T25-1 写明"P2 核心退出未成立"，E-G3-1 记录用户 2026-11-02 临时解除暂停继续工作，同时写明正式测量"仍是 P2 退出前提"，失败可能返工。P3 入口在这种状态下是否算正式满足，文字未写，待用户确认 |
| P3 | D1 两层退出。核心退出是 Part A 全部通过。P3 退出需 Part B 在 `LITELLM_TEST_MODE=release` 通过。Task 44 失败阻塞 P3 退出与切换 | G15（Task 32）、G16、G17（Task 33 至 43）、G14（Task 44 的 k6 与基准环境）、G1（SDK 8 个用例，Task 43 的 5 个） | 计划原文："当前不可达，如实保持实现中"。核心退出已完成，P3 完整退出不能先退、后补。是否允许 P4 在 P3 Part B 未完成时开工，文字未明确，待用户确认 |
| P6 | D31 两层退出。核心退出是除 live 组外全部通过，且 Keycloak 组"属于核心"。live 组（Okta、Entra、DNS、PKCS#11、HIBP）"阻塞 P12 对等门禁、不阻塞 P7 入口" | Keycloak 组是 G9（6 个已写入加 Task 21、23、28、30）。live 组是 G10、G11、G12、G13、G1（HIBP） | live 组：明文可先退出。Keycloak 组：计划写"P6 核心退出不成立"，路线图欠账登记把 Keycloak 欠账推迟到 P12 前清偿，但未写 P6 能否在此状态下记退出并进入 P7，待用户确认 |
| P12 | 严格发布模式 `LITELLM_TEST_MODE=release`，缺任一变量即失败。欠账表写"否则不得切换" | 全部 51 个已写入用例，加上第 2.5 节的全部项 | 不能先退出，是硬门槛 |

补充说明如下。

1. 欠账表要求：依赖欠账的任务照常实现并编译，live 用例必须真实编写，不得用模拟 IdP 或模拟上游替代，对应验收行保持"实现中"。
2. 本表只登记。第 3 节所有"待用户确认"项，本文档不自行放宽。
3. G1 的 14 个纯网络用例与 SDK 的 8 个用例，计划文字没有说明它们是否构成任何阶段的核心退出条件。P3 计划只说 SDK 一半"按 E-LIVE-1 跳过并登记"，因此按 live 欠账处理。

## 4. 各阶段欠账一览（便于对照）

| 阶段 | 已写入 skip 用例 | 尚未编写 | 主要依赖组 |
|---|---|---|---|
| P1 | 25 | 0 | G1、G2、G3、G4、G5、G6、G7 |
| P2 | 2 | 正式 G3 测量 1 项 | G7、G8、G14 |
| P3 | 10 | Task 32 约 10 至 11、Task 33 至 44 若干、Task 43 的 5 个、正式 k6 测量 1 项 | G1、G7、G14、G15、G16、G17 |
| P6 | 14 | Task 21、23、28、30 的 Keycloak 用例与 SAML 入口条件 | G9、G10、G11、G12、G13 |

## 5. 推荐补验顺序与最小所需集合

按"投入小、解锁多、风险低"排序。累计数基于第 2 节已写入的 51 个用例。

| 步 | 动作 | 需用户提供 | 新增解锁 | 累计 | 备注 |
|---|---|---|---|---|---|
| 1 | 开 `LITELLM_TEST_NETWORK=1` | 只需同意本机出站网络，node 与 npm 本机已有 | 14（SDK 8、http、目录刷新、Azure 与 GCP 的无凭证用例、HIBP、DNS 负向） | 14 | 无费用，无凭证。P3 SDK 契约与 P1 两条网络验收行即可记"已验收" |
| 2 | 安装 k6 | 本机安装 | 1（冒烟，不出结论） | 15 | 为 Task 44 铺路。它不替代正式 G3 |
| 3 | 安装 SoftHSM2 并建 Ed25519 测试 key | 本机安装，提供四个 `LITELLM_TEST_PKCS11_*` | 1 | 16 | 免费 |
| 4 | 本机三主三从 Redis Cluster，加切换脚本 | `LITELLM_TEST_REDIS_CLUSTER_URLS`、`..._REDIS_FAILOVER_CMD` | 3（含 P2 主从切换长流） | 19 | 免费。切换脚本只能操作这套一次性集群 |
| 5 | 本机 Vault dev 或 OpenBao | `LITELLM_TEST_VAULT_*` | 4 | 23 | 免费。注意 AppRole 用例需 role id 与 secret id |
| 6 | 本机 Conjur OSS | `LITELLM_TEST_CYBERARK_*` | 3 | 26 | 免费，是否满足用例待核实 |
| 7 | 一次性主备 PostgreSQL | `LITELLM_TEST_PG_FAILOVER_*`，并让 `LITELLM_TEST_PG_ADMIN_URL` 指向同一集群 | 1 | 27 | 免费，运维成本较高 |
| 8 | Keycloak 26 与 JDK 21 | `LITELLM_TEST_KEYCLOAK_*` | 6，另让 Task 21、23、28、30 的同类用例可跑 | 33 | 免费。用户已决定暂不安装。P6 核心门槛 |
| 9 | 测试域名与 TXT | `LITELLM_TEST_DNS_TXT_*` | 1 | 34 | 域名费用待核实 |
| 10 | Entra 测试租户 | `LITELLM_TEST_ENTRA_*` | 2 | 36 | 租户费用待核实 |
| 11 | Okta 与 Entra SCIM 录制 | 两个租户、公网可达网关、录制批次 | 2 | 38 | 先要把录制变量补进代码，见第 6 节 |
| 12 | 云凭证，推荐顺序为 AWS（先 Secrets Manager 与 KMS，RDS 最后）、GCP、Azure | `LITELLM_TEST_AWS_*`、`..._GCP_*`、`..._AZURE_*`、`..._RDS_*` | 13（AWS 6、GCP 4、Azure 3） | 51 | 低费用，RDS 一项最贵 |

第 1 至 6 步合计 26 个，不需要任何云账号、不装 Keycloak 与 Ollama，符合用户 2026-11-03 的决定。

P3 的 provider 凭证不在上表，因为它们解锁的是尚未编写的 Task 33 至 44。建议顺序如下。

| 顺序 | 内容 | 理由（取自 P3 计划原文） |
|---|---|---|
| a | Ollama 与模型 | Task 32，无付费凭证，可作 Task 43 SDK 流式的替代上游，也承接 D39 与探活计费的真实验证 |
| b | openai 加 anthropic | Task 34、35，Task 41 要求 openai 加密 reasoning、anthropic 加 bedrock 的 thinking 同族，Task 43 依赖 Task 34、35 的流式录制 |
| c | bedrock | Task 36，Task 41 与 Task 42 的续写用例需要 |
| d | 其余 11 个：azure、vertex_ai、gemini、azure_ai、cohere、mistral、deepseek、xai、groq、fireworks_ai、together_ai | Task 37 至 39，Task 40 的 18 个桥接器依赖 Task 34 至 39 的全部录制 |

P3 退出要求 Part B 全部通过，计划文字没有给出可缩减的 provider 子集，因此不能以"最少几个"退出 P3，只能分批推进。该判断待用户确认。

## 6. 发现的不一致与待核实项

1. Entra 变量名。P6 计划的"用户需提供"表写 `LITELLM_TEST_ENTRA_OVERAGE_USER`、`..._OVERAGE_PASSWORD`、`LITELLM_TEST_PUBLIC_BASE_URL`，C 轨代码（`app/identity/sso.rs`）实际使用 `LITELLM_TEST_ENTRA_USER_OID`、`LITELLM_TEST_ENTRA_EXPECT_MIN_GROUPS`，且没有密码流程。本表以代码为准。
2. SCIM 录制目录。计划写 `fixtures/scim/okta/` 与 `fixtures/scim/entra/`，代码回放读 `fixtures/scim/okta_recorded` 与 `entra_recorded`。目前 `fixtures/scim/` 下是 `entra_docs`、`okta_docs`、`rfc7644` 三个规范示例目录和 `SOURCE.md`。
3. Okta 与 Entra 的 SCIM 录制变量（`LITELLM_TEST_OKTA_*`、`LITELLM_TEST_PUBLIC_BASE_URL`）只在 P6 计划里出现。P6 Task 30 交付的驱动只读目录，不使用变量，变量名作废。
4. P6 计划正文仍写 `samael` 与 `libxmlsec1` 等系统库。用户决定 SAML 用纯 Rust（`bergshamra` 与 `uppsala`，adr_034 取代 adr_009），因此系统库不再是用户依赖。计划原文未更新，本表按 RESUME 的用户决定处理，待计划回写后核对。
5. `LITELLM_TEST_OLLAMA_*` 的具体变量名只在 P3 计划里以通配形式出现，Task 32 尚未实现，待核实。

7. P6 Task 30（2026-11-06）：第 49、50 行的用例不再 skip，G12 回放驱动读取样本目录。上文各表的合计 51 仍把这两行算在内，C 合入 A 后由控制方重新核对计数（预期 49）。
6. `LITELLM_BENCH_*` 在 `ENVIRONMENT.md` 里是"基准驱动参数"，不是 skip 变量，代码中以通配形式出现，不计入第 1 节。
7. 所有金额、租户是否免费、Conjur OSS 是否满足 CyberArk 用例，均为待核实，本表没有可复核的数据来源。
8. C 轨与 A 轨尚未合并（C 到 A 的合并安排在 P6 阶段末）。合并后 51 个用例会出现在同一个 `skipped.tsv`，其中 28 个两边都有的不会重复计数。

## 7. 复核方法

不需要编译，也不需要运行测试。在对应 worktree 下执行以下命令即可复核。

```
git grep -n "live::require\|live::evaluate\|KeycloakAdmin::connect\|ensure_installed" -- tests/test_suite
git grep -ho "LITELLM_[A-Z0-9_]*" -- tests xtask crates | sort | uniq -c
```

清单与计数的核对要点如下。

| 项 | 复核 |
|---|---|
| P1 的 25 | 对照 P1 计划 Task 29 Step 4 的结果行 |
| 两轨共有 28 | A 轨独有 9（SDK 8、k6 1）加 C 轨独有 14（P6）加共有 28 等于 51。A 轨合计 37，C 轨合计 42 |
| 14 个纯网络用例 | SDK 8、`infra_http` 1、`catalog_refresh` 1、Azure 无凭证 1、GCP 无凭证 1、HIBP 1、DNS 负向 1 |
| 条件性 skip | `infra_http/k8s.rs` 的 `interface_ip()` 返回 `None` 时才 skip，普通机器不会触发 |
| 运行期实际清单 | `dist/test_suite/skipped.tsv`，每个测试进程首次使用时截断，只反映最近一次运行 |

用户提供凭据时，沿用既有约定：只放 git 排除的 `test-env.local.sh`，不进入对话、提交与日志。

## 8. P4 Task 7 登记

| 用例 | 变量 | 状态 |
|---|---|---|
| `e2e::p4_responses_live::create_continue_openai` | `LITELLM_TEST_OPENAI_API_KEY`、`LITELLM_TEST_OPENAI_RESPONSES_MODEL` | 缺变量时 skip 并写入 `skipped.tsv`。变量齐备时用例会失败并指出 OpenAI Responses 适配器（Task 21b）与服务端装配（Task 27）尚未接线，验收行保持"实现中" |

## 9. P3 Task 37 登记（vertex_ai 与 gemini）

代码与用例已写全，缺录制或凭证时 skip 并写入 `skipped.tsv`，验收行保持"实现中"。录制样本放 `tests/test_suite/fixtures/replay/<vertex_ai|gemini>/<family>/<mode>/`。

| 用例 | 变量或样本 | 说明 |
|---|---|---|
| `e2e::recorded::vertex::{chat,msg}_{non_stream,stream}`、`emb_non_stream`、`ct_non_stream` | 录制样本 `replay/vertex_ai/...` | chat 为 Gemini，msg 为 Claude rawPredict，ct 为 Claude count-tokens |
| `e2e::recorded::vertex::grounding_server_tool_counted` | 样本 `replay/vertex_ai/chat/non_stream/grounding_*` | grounding 查询计为 server tool |
| `e2e::recorded::vertex::{chat,claude,embeddings,grounding,thought_signature}_live` | `LITELLM_TEST_GCP_SA_JSON_PATH`、`LITELLM_TEST_VERTEX_PROJECT`、`LITELLM_TEST_VERTEX_LOCATION`、`LITELLM_TEST_VERTEX_GEMINI_MODEL`、`LITELLM_TEST_VERTEX_CLAUDE_MODEL`、`LITELLM_TEST_VERTEX_EMBEDDINGS_MODEL` | 真实 Vertex AI 调用 |
| `e2e::recorded::gemini::{chat_non_stream,chat_stream,emb_non_stream,grounding_server_tool_counted}` | 样本 `replay/gemini/...` | 同上 |
| `e2e::recorded::gemini::{chat,embeddings,grounding,thought_signature}_live` | `LITELLM_TEST_GEMINI_API_KEY`、`LITELLM_TEST_GEMINI_CHAT_MODEL`、`LITELLM_TEST_GEMINI_EMBEDDINGS_MODEL` | 真实 Gemini API 调用 |
| 响应与流解析 | 现用官方文档字段清单构造的夹具（2026-11-06 核对，doc example, not recorded） | 录制到位后替换或确认 |
| `fileData` 与客户端 `file_id` | P4 Task 21e 的托管文件所有权判定 | 现阶段 `gs://`、http(s)、`file_id` 一律拒绝，所有权可证明后再放开 |

## 10. P3 Task 36 登记（bedrock）

代码与用例已写全，缺录制或凭证时 skip 并写入 `skipped.tsv`，验收行保持"实现中"。录制样本放 `tests/test_suite/fixtures/replay/bedrock/<chat|msg|ct>/<mode>/`，其中 `chat` 是 Converse，`msg` 是 InvokeModel Claude，`ct` 是 CountTokens。

| 用例 | 变量或样本 | 说明 |
|---|---|---|
| `e2e::recorded::bedrock::{chat,msg}_{non_stream,stream}`、`ct_non_stream` | 录制样本 `replay/bedrock/...` | 适配器级回放，SigV4 与 live 同一代码路径，回放上游为回环地址 |
| `e2e::recorded::bedrock::error_samples_403_400_404_context` | 样本 `replay/bedrock/chat/non_stream/` 内 403、400、404 与 `context*` 命名的 400 样本 | adr_010 第 2 节必需的四类上游错误 |
| `e2e::recorded::bedrock::claude_thinking_continues_on_bedrock` | 样本 `replay/bedrock/chat/non_stream/claude_thinking_*`，含 `request-2.json` 与两次 exchange | 与 Task 41 共用，thinking 签名原样回传 |
| 响应与流解析 | 现用 AWS 官方文档字段清单构造的夹具（2026-11-06 核对，doc example, not recorded） | 录制到位后替换或确认 |
| 凭证 | G16 的 bedrock 项：AWS 访问密钥或 Bedrock API key，及一个可调用 Claude 与 Nova 的区域 | 录制期使用专用凭证 |
| 生产 SigV4 凭证装配 | 已在 Task 36b 接线，见第 15 节 | `ProductionCredentials` 把 `Aws` 载荷装配为 `AwsAuth`（缓存于 `CloudIdentities`） |

## 11. P3 Task 39 登记（compat 样板组响应方向）

六个钩子的响应与错误改写已实现，用例写全。缺录制时 skip 并写入 `skipped.tsv`，验收行保持"实现中"。录制样本放 `tests/test_suite/fixtures/replay/<provider>/<cell>/<mode>/`，provider 为 `mistral`、`deepseek`、`xai`、`groq`、`fireworks_ai`、`together_ai`。凭证在 G16 的对应 provider 项，用户后期提供。

| 用例 | 样本 cell | 说明 |
|---|---|---|
| `e2e::recorded::compat::<p>::{chat,emb,tc,msg,resp}_*` | `chat`、`emb`、`tc`、`msg`、`resp` | 按 D14：mistral 的 chat 与 emb，deepseek 的 chat 与 msg，xai 的 chat 与 resp，groq 的 chat，fireworks_ai 与 together_ai 的 chat、tc、emb，各含流式与非流式 |
| `e2e::recorded::compat::xai::{chat_tool_call_finish_reason,chat_reasoning_usage_*,resp_reasoning_usage}` | `chat_tool_call`、`chat_reasoning`、`resp_reasoning` | finish_reason 修正与 reasoning tokens 折叠 |
| `e2e::recorded::compat::deepseek::chat_cache_hit_*` | `chat_cache` | 缓存命中与未命中计量，样本必须有 `prompt_cache_hit_tokens` 大于 0 |
| `e2e::recorded::compat::groq::{chat_response_format_*,chat_reasoning_*}` | `chat_response_format`、`chat_reasoning` | fake stream 还原与 reasoning 字段改名，响应格式须为非原生 json_schema 的模型 |
| `e2e::recorded::compat::fireworks_ai::{chat_response_format_tools,chat_debug_fields_stripped}` | `chat_response_format`、`chat_debug` | schema 经工具往返，样本请求须带 `return_token_ids` 与 `perf_metrics_in_response` 以取得调试字段 |
| `e2e::recorded::compat::together_ai::chat_reasoning_*` | `chat_reasoning` | `reasoning` 到 `reasoning_content`，用 GPT-OSS 类模型 |
| `e2e::recorded::compat::{mistral,together_ai}::chat_error_context_window` | `chat_error` | 上下文超限 400，用于核对 `classify_error` 的短语表 |
| 响应与流解析 | 官方文档示例或参考实现行为构造的夹具（2026-11-06 核对，doc example, not recorded） | 录制到位后替换或确认 |
| xAI 用量折叠的计费侧 | 需要 core 的用量归一化支持 | 见任务报告 concerns，`UsageMapping` 目前对 xAI 的 reasoning 单列口径会得到错误计费 |

## 12. P3 Task 38 登记（azure_ai 与 cohere）

代码与用例已写全，缺录制或凭证时 skip 并写入 `skipped.tsv`，验收行保持"实现中"。录制样本放 `tests/test_suite/fixtures/replay/<azure_ai|cohere>/<family>/<mode>/`，azure_ai 的 `chat` 与 `emb` 样本按 Foundry 的 `/models` 路由录制，`msg` 与 `ct` 按 `/anthropic/v1/messages` 路由录制。

| 用例 | 变量或样本 | 说明 |
|---|---|---|
| `e2e::recorded::azure_ai::{chat,msg}_{non_stream,stream}`、`ct_non_stream`、`emb_non_stream` | 录制样本 `replay/azure_ai/...` | chat 为 OpenAI 形的非 Claude 模型，msg 与 ct 为 Foundry 上的 Claude，适配器级回放 |
| `e2e::recorded::azure_ai::live_claude_messages_and_count_tokens` | `LITELLM_TEST_AZURE_AI_API_KEY`、`LITELLM_TEST_AZURE_AI_BASE_URL`、`LITELLM_TEST_AZURE_AI_CLAUDE_MODEL` | 真实 Claude on Foundry，核对 count_tokens 原生且免费 |
| `e2e::recorded::cohere::{chat,emb}_non_stream`、`chat_stream` | 录制样本 `replay/cohere/...` | chat 样本应含 citations 与工具调用各一条，流式样本须含 message-end 以确认其是否带 usage |
| `e2e::recorded::cohere::cohere_embeddings_split_at_96` | 样本 `replay/cohere/emb/non_stream/` | 录制的每次调用不超过 96 条文本，适配器 `max_batch = 96` |
| `e2e::recorded::cohere::{live_chat_citations_and_billed_units,live_embeddings_at_the_limit}` | `LITELLM_TEST_COHERE_API_KEY`、`LITELLM_TEST_COHERE_MODEL`、`LITELLM_TEST_COHERE_EMBED_MODEL` | 真实 cohere v2，核对 annotations、billed_units 与 96 条上限 |
| 响应与流解析 | 官方文档字段清单构造的夹具（2026-11-06 核对，doc example, not recorded） | cohere 的 message-end 是否带 usage、message-start 与 content-start 的载荷，文档未写，待录制确认 |
| Azure AD 的服务端凭证装配 | 已在 Task 36b 接线，见第 15 节 | `AzureClientSecret` 载荷装配为 `AzureAuth` 并取 Cognitive Services 令牌 |
| cohere 错误 498 与 gpt-5 类 Foundry 模型的 `max_completion_tokens` | 录制批次 | 498 现按 BadRequest，gpt-5 类现统一改名为 `max_tokens`，待录制核实 |

## 13. P3 Task 40b 登记（桥接器 b6 到 b10 的响应与流方向）

代码与用例已写全。缺录制样本时 skip 并写入 `skipped.tsv`，验收行保持"实现中"。样本放 `tests/test_suite/fixtures/replay/bridges/<bridge>/<row>/`，内含 `dst.json`（上游响应体）、`expect.json`（客户端协议响应体）与 `expect-lossy.json`（有损字段名列表）。

| 用例 | 样本 | 说明 |
|---|---|---|
| `bridge::recorded::b6_{thinking_to_reasoning,encrypted_content_reasoning}` | `b6/<row>` | messages 上游含 thinking 签名与 redacted 块，核对不泄漏签名 |
| `bridge::recorded::b7_{choices_text,string_array_fans_out_in_order}` | `b7a/<row>` | chat 上游，扇出样本为各部分响应的合并 |
| `bridge::recorded::b8_{thought_signature_not_produced,usage_metadata}` | `b8b/<row>` | messages 上游，核对 usageMetadata 与不产生 thoughtSignature |
| `bridge::recorded::b9_outputs_from_target` | `b9b/outputs` | interactions 的 outputs 与 status 形态 |
| `bridge::recorded::b10_message_stream_events` | `b10b/message_send` | a2a task 与流事件 |
| 响应与流解析 | 文档示例构造的夹具（doc example, not recorded，形态依据 OpenAI chat、Anthropic messages、OpenAI responses 的官方文档，未在本任务内重新抓取） | 录制到位后替换或确认 |
| interactions 的响应与流事件形态 | 依据本仓库 protocol 夹具与 Gemini interactions 文档的记忆 | `step.*` 事件的 start 与 delta 载荷、`requires_action` 与 `incomplete` 状态未经录制核实 |
| a2a 流事件 | A2A 0.3 规范的 `status-update` 与 `artifact-update` | 不带 usage，按有损记录 |

## 14. P3 Task 40a 登记（桥接器 b1 到 b5 的响应与流方向）

代码与文档示例夹具用例已写全并运行。录制行缺样本时 skip 并写入 `skipped.tsv`，验收行保持"实现中"。样本放 `tests/test_suite/fixtures/replay/bridges/<bridge>/<row>/`，含 `upstream.json`（流为事件数组）与 `expect.json`（`output` 与 `lossy` 对）。

| 用例 | 样本 cell | 说明 |
|---|---|---|
| `bridge::recorded::b1_{response_thinking,response_stop_reason,response_format_forced_tool,usage_cache,stream}` | `b1/<row>` | Anthropic 上游的 thinking 与 signature、stop_reason 各值、强制单工具 JSON 还原、cache 用量 |
| `bridge::recorded::b2_{response_reasoning_item,response_refusal_item,usage_reasoning,stream}` | `b2/<row>` | OpenAI Responses 上游，reasoning item 须含 `encrypted_content`（store=false 加 include） |
| `bridge::recorded::b3_{response_reasoning_content,response_finish_reason,usage_cache,stream}` | `b3/<row>` | chat 形上游的 `reasoning_content`、finish_reason、cache 用量 |
| `bridge::recorded::b4_{response_reasoning,response_tool_use_id,response_web_search,usage_reasoning,stream}` | `b4/<row>` | Responses 上游，含 web_search_call 与 reasoning item |
| `bridge::recorded::b5_{response_items,response_finish_reason,usage_cache,stream}` | `b5/<row>` | chat 形上游的 message、tool_calls、finish_reason 与流 |
| 响应与流解析 | 官方文档字段清单构造的夹具（2026-11-07 核对，doc example, not recorded） | 录制到位后替换或确认 |
| `thinking_blocks.signature` 回传 | 需 Anthropic 与 Bedrock 录制 | B1 返回给 chat 客户端的 signature 由连续性包装层封装，同族回放需 Task 41 |
| B2 `reasoning_items` 扩展字段 | OpenAI 加密 reasoning 录制 | 扩展字段名为网关约定，客户端回传后由 B2 请求方向还原为 reasoning item |

## 15. P3 Task 36b 登记（云凭证生产装配：AWS SigV4 与 assume role、Azure AD）

代码与用例已写全。缺凭证时 skip 并写入 `skipped.tsv`，验收行保持"实现中"。

| 用例 | 变量 | 说明 |
|---|---|---|
| `infra_cloud_auth::identity::an_assumed_role_identity_signs_sts_get_caller_identity` | `LITELLM_TEST_AWS_REGION`、`LITELLM_TEST_AWS_ACCESS_KEY_ID`、`LITELLM_TEST_AWS_SECRET_ACCESS_KEY`、`LITELLM_TEST_AWS_ROLE_ARN` | 静态密钥加 assume role，真实 STS 接受签名且调用身份为 `assumed-role`，本地用例只能证明身份的构造与缓存键 |
| `infra_cloud_auth::identity::an_azure_principal_identity_fetches_a_cognitive_services_token` | `LITELLM_TEST_AZURE_TENANT_ID`、`..._CLIENT_ID`、`..._CLIENT_SECRET` | 真实 Entra ID 对服务主体签发 Cognitive Services 令牌 |
| 真实 bedrock 调用中 `Aws` 载荷签名被接受 | G16 的 bedrock 项 | 回环上游只证明签名使用了哪一组密钥，不证明 Bedrock 接受 |
| 真实 Azure OpenAI 与 Azure AI 经 `AzureClientSecret` 令牌调用 | G16 的 azure 项 | 令牌主机白名单由适配器用例覆盖，真实资源接受令牌无替代 |

## 16. P3 Task 36c 登记（类型化 ClientHeaders）

代码与用例已写全，本地用例证明客户端的 `api-version` 查询参数与 `anthropic-beta` 头只经 `Call.client_headers` 到达适配器，并由 deployment 自己的白名单决定是否放行。

| 用例 | 变量或样本 | 说明 |
|---|---|---|
| 真实 Azure OpenAI 接受白名单内的客户端 `api-version` | G16 的 azure 项 | 本地用例只证明 URL 上的版本取自客户端且在 `client_api_versions` 内 |
| 真实 Anthropic 接受合并后的 `anthropic-beta` | G16 的 anthropic 项 | 本地用例只证明头值为 deployment 配置与客户端请求的并集再经引导白名单过滤 |
| Azure SDK 默认附带的 `api-version` 不在白名单时的处理 | 无 | A.3.13.4 的两句话互相矛盾（"否则 400"与"按 deployment 版本处理并写 trace"），现按已实现并测试的 `resolve_api_version` 返回 400，待设计方裁定 |

## 17. P6 Task 33 覆盖率与依赖审计登记

覆盖率在独立的 llvm-cov 目标目录里重跑，`litellm-server` 与 `xtask` 先在该目录构建，全量 3992 个用例 0 失败（此前 9 个缺二进制的用例全部通过）。`crates/domain/src` 99.69%，`domain/license` 99.79%，`domain/identity` 99.82%，`app/license` 98.04%，`app/identity` 92.24%，`crates/app/src` 整体 92.00%。计划要求的 100% 未达到，剩余缺口如下。

| 缺口 | 位置 | 性质 |
|---|---|---|
| 创建者链最后一道 `role_ceiling_allows` 失败分支 | `domain/identity/mapping.rs` `mapping_write_allowed` | 前两道检查已蕴含它，按现有输入不可达，作为纵深防御保留 |
| 包络格式未知分支 | `app/license/service.rs` `check_envelope` | `parse_envelope` 已先拒绝未知格式，不可达 |
| 失效反馈通道关闭、非全局失效范围 | `app/license/evaluator.rs` `run` | `SnapshotHandle` 持有发送端使通道关闭不可达，非全局范围需组织级修订驱动，未做 |
| `grace_end` 溢出 | `app/license/evaluator.rs` `grace_until` | 授权载荷的窗口校验先拒绝过远的到期时间，导入不可达 |
| 告警去重竞争分支 | `app/license/gate.rs` `alert_once` | 只在并发插入同一键时进入 |
| 日志字段求值 | `app/license/jobs.rs` 的 `license_state_recorded` | tracing 在无订阅者时不求值字段，测试进程不装订阅者 |
| 诊断的 webhook 与 SSO webhook 检查、无 `@` 邮箱遮罩、IdP 失败分类 | `app/identity/diagnostics.rs` 约 90 行 | 管理 HTTP 夹具未接真实 webhook 客户端，需带 `WebhookPeer` 的诊断夹具，未做 |
| 仓库或 Redis 故障注入路径（`session_subject`、`reload`、`mark_checked` 等） | `app/identity/{sessions,directory,domains,local,login,onboarding,scim,api_auth}.rs` | 需要包装 `LoginRepo`、`IdentityRepo`、`DomainRepo` 的故障注入夹具，未做 |
| `LicenseAdminFlows`、`DomainAdminFlows`、`ProviderAdminFlows`、`ScimAdminFlows` 的转发方法 | `app/license/service.rs`、`app/identity/{domains,providers,scim}.rs` | 纯转发，只经真实装配的管理 HTTP 到达 |
| JWT 声明的布尔与数字取值、`email_verified` 字符串形式 | `app/identity/bearer.rs` | 需要对应形状的签名令牌用例，未做 |
| HIBP 命中与查询失败 | `app/identity/{local,onboarding}.rs` | 依赖 HIBP 实时服务或可注入的假服务，按 E-LIVE-1 留在 live 组 |

依赖审计工具本身无法运行，未伪造结果。`cargo deny check advisories` 失败于 cargo-deny 0.18.4 解析不了公告库中的 CVSS 4.0 条目（`RUSTSEC-2026-0073`），需要升级 cargo-deny 或更新公告库解析器后重跑。`cargo outdated` 失败于它为解析依赖复制的临时 `vendor/bergshamra-c14n` 目录缺失（工作区用 `vendor/` 路径依赖），需要对该工具加路径依赖支持或改用 `cargo update --dry-run` 手工核对 `hickory-resolver` 版本后补验。

### 17.1 覆盖率补缺与依赖审计复核

补缺后 `crates/domain/src` 99.70%（26 行未覆盖），`app/license` 98.89%，`app/identity` 95.97%（原 92.24%），`crates/app/src` 92.77%（原 92.00%）。全量 4012 个用例中 4007 通过，5 个新用例在该次运行里因用例自身假设错误失败，已修正，修正后的 `app::license::`、`app::identity::`、`http_identity::`、`domain::license` 共 410 个用例全部通过。上表的缺口处理如下。

不可达分支已从代码里去掉而不是写测试凑数。`mapping_write_allowed` 末尾的 `role_ceiling_allows` 检查被 `within_provider` 与 `max_role_allowed` 蕴含（平台提供方要求创建者持有平台 platform_admin，该授权触达任何目标，组织提供方要求创建者持有该组织的 org_admin，`within_provider` 又保证目标落在该组织内），已删除。`parse_envelope` 现在直接返回 `KeyPurpose`，`check_envelope` 的未知格式分支在类型上不存在。`grace_until` 溢出不可达，有效授权要求 `not_before` 不晚于当前评估时间且窗口不超过 400 天，宽限期最多再加 30 天，故 `grace_end` 改为饱和并删除 `LicenseError::GraceOverflow` 及其 HTTP 映射。evaluator 的失效通道关闭分支不可达，发送端与 `SnapshotHandle` 同属一个 `Shared`，已改用 `Ok(())` 模式匹配。`remember` 的零 TTL 提前返回被删除，TTL 为零的条目永远不满足 `until > now`，行为不变。诊断的 `debuggable` 重构为一次返回 OIDC 配置，两处不可达的 `let else` 随之消失。

仍未覆盖且保留的项。`gate.rs` `alert_once` 的并发去重竞争分支只在两个线程同时插入同一键时进入，没有确定性的触发方式，也不能删，外层 `contains_key` 快路径避免了每次决策分配键。`jobs.rs` 的两个日志字段行已有断言日志内容的用例，llvm-cov 仍把宏参数行记为未执行。`bearer.rs` 与 `api_auth.rs`、`login.rs`、`sso.rs`、`scim.rs` 中 `let ProviderConfig::X(cfg) = &provider.config else` 的防御分支不可达，但要在类型上消除需要让目录按种类返回带类型配置，是跨 13 处的改动，留作后续。`IdentityRepo` 的故障注入（`local.rs` 改密码路径、`onboarding.rs`、`scim.rs`）没有包装器，`LoginRepo` 与 `DomainRepo` 已有。JWT 签名检查的内省客户端密钥缺失分支需要换一个返回空密钥的 `TokenAuth` 装配，未做。`NoExternalAuth`、`NoBearerAuth` 之外的 `ScimToken` 拒绝原因与 `Caller::Session` 的管理员范围判断仍无用例。HIBP 命中与失败仍按 E-LIVE-1 留在 live 组。

依赖审计：cargo-deny 升到 0.20.2（下载包的 SHA-256 与官方 `.sha256` 侧文件一致后使用），`cargo deny check advisories` 现在能跑完并失败，真实结果为 `hickory-proto 0.25.2` 的 RUSTSEC-2026-0118（NSEC3 无界循环，只在启用 dnssec 特性并做 DNSSEC 验证时可达，本工作区以 `default-features = false` 使用 hickory-resolver）与 RUSTSEC-2026-0119（编码时 O(n²) 名字压缩，修复版本 hickory-proto 0.26.1），`im 15.1.0` 的 RUSTSEC-2023-0126（`OrdSet` 别名违规）与 RUSTSEC-2026-0248（未维护），`bitmaps 2.1.0` RUSTSEC-2026-0247 与 `sized-chunks 0.6.5` RUSTSEC-2026-0251（均未维护，无升级路径，经 `litellm-app` 引入的 `im`）。`cargo outdated` 仍无法运行，改用 `cargo update --dry-run --verbose`：`hickory-resolver` 0.25.2 落后于 0.26.3，另有 25 个同主版本内可升级的包，以及 aes-gcm、argon2、reqwest 0.13、sqlx 0.9、rsa 0.10、p256 0.14 等主版本落后。以上均未改动 `Cargo.toml`、`Cargo.lock` 与 `deny.toml`，待用户决定是升级 hickory-resolver 到 0.26、替换 `im`，还是在 `deny.toml` 登记带理由的忽略。
| `e2e::p4_responses_live::background_openai` | `LITELLM_TEST_OPENAI_API_KEY`、`LITELLM_TEST_OPENAI_RESPONSES_MODEL` | background 创建、轮询、`starting_after` 续传与 cancel 对真实 OpenAI 流字节的验收（P4 Task 9）。缺变量时 skip 并写入 `skipped.tsv`；变量齐备时因 Task 21b、Task 27 未接线而失败，验收行保持"实现中" |
## 18. P4 Task 17 登记
| 用例 | 变量 | 状态 |
| `e2e::p4_batches_live::openai_roundtrip` | `LITELLM_TEST_OPENAI_API_KEY`、`LITELLM_TEST_OPENAI_BATCH_MODEL` | 上传 batch 输入文件、创建、轮询、读取 output file 与结算对真实 OpenAI 字节的验收。缺变量时 skip 并写入 `skipped.tsv`；变量齐备时因 Task 21c、Task 27 未接线而失败，验收行保持"实现中" |
## 19. P4 Task 10 登记
| 用例 | 变量 | 状态 |
| `e2e::p4_realtime_live::openai_turn_billing` | `LITELLM_TEST_OPENAI_API_KEY`、`LITELLM_TEST_OPENAI_REALTIME_MODEL` | 回合 `response.done` 真实字节对每回合结算的验收。缺变量时 skip 并写入 `skipped.tsv`；变量齐备时因 Task 11、Task 27 未接线而失败，验收行保持"实现中" |
| `e2e::p4_realtime_live::gemini_live_turn_billing` | `LITELLM_TEST_GEMINI_API_KEY`、`LITELLM_TEST_GEMINI_LIVE_MODEL` | Gemini Live `usageMetadata` 真实字节验收。Gemini 事件夹具来自 https://ai.google.dev/api/live 的文档示例形状（核对日期 2026-11-07，doc example, not recorded）。缺变量时 skip；变量齐备时因 Task 21e、Task 27 未接线而失败 |
## 20. P4 Task 25 登记
| 用例 | 变量 | 状态 |
| `e2e::p4_passthrough_usage_live::recorded_exchanges_parse_for_every_handler` | `LITELLM_TEST_PASSTHROUGH_RECORDINGS`（目录，布局 `<handler>/<case>.json`，见用例文件头） | 14 个用量解析器（anthropic、assembly、azure_speech、cohere、comprehend_medical、cursor、deepgram_listen、fal_ai、gemini、openai、tinyfish、transcribe、vertex_ai_live、vertex）对真实录制字节的验收。单元夹具是凭记忆写出的官方文档形状（doc example from memory, not verified against source, not recorded），来源页面写在 `suite/domain/passthrough/usage.rs` 的夹具里，尚未对照原文核对，列入待核对清单：14 个夹具的字段名、Gemini Live `responseTokenCount` 与 `responseTokensDetails` 的命名、Anthropic 与 Vertex 批次创建响应的 id 形态。缺变量时 skip 并写入 `skipped.tsv`；变量齐备时缺任一处理器的录制即失败，验收行保持"实现中" |
## 21. P4 Task 19 登记
| 用例 | 变量 | 状态 |
| `e2e::p4_jobs_live::video_openai` | `LITELLM_TEST_OPENAI_API_KEY`、`LITELLM_TEST_OPENAI_VIDEO_MODEL` | 视频创建、remix、轮询、内容下载与 `failed_job_billing` 两种取值对真实 OpenAI 字节和计费条款的验收。缺变量时 skip 并写入 `skipped.tsv`；变量齐备时因 Task 21e、Task 27 未接线而失败，验收行保持"实现中" |
| `e2e::p4_jobs_live::fine_tune_openai` | `LITELLM_TEST_OPENAI_API_KEY`、`LITELLM_TEST_OPENAI_FINE_TUNE_MODEL` | fine-tuning 创建、轮询、取消与 `trained_tokens` 结算对真实 OpenAI 字节的验收。缺变量时 skip 并写入 `skipped.tsv`；变量齐备时因 Task 21c、Task 27 未接线而失败，验收行保持"实现中" |
## 22. P4 Task 26 登记
| 用例 | 变量 | 状态 |
| `e2e::p4_passthrough_ws_live::openai_realtime_turn_usage` | `LITELLM_TEST_OPENAI_API_KEY`、`LITELLM_TEST_OPENAI_REALTIME_MODEL` | OpenAI Realtime `response.created` 与 `response.done` 真实字节对 WebSocket passthrough 每窗口结算的验收。单元夹具是凭记忆写出的官方文档形状（doc example from memory, not verified against source, not recorded），待与第 20 节清单一并核对。缺变量时 skip 并写入 `skipped.tsv`；变量齐备时因 Task 27 未接线（内置 provider 路由、凭证装配）而失败，验收行保持"实现中" |
| `e2e::p4_passthrough_ws_live::deepgram_listen_window_billing` | `LITELLM_TEST_DEEPGRAM_API_KEY`、`LITELLM_TEST_DEEPGRAM_AUDIO_FILE` | Deepgram live `Results` 与 `Metadata` 真实字节对按窗口音频秒数结算的验收（Metadata 的 `duration` 与逐窗口 `Results` 累计秒数是否一致）。缺变量时 skip；变量齐备时因 Task 27 未接线而失败 |
| `e2e::p4_passthrough_ws_live::wss_egress_checks_the_certificate` | `LITELLM_TEST_WSS_ECHO_URL` | 出口经 TLS 与平台根证书连接公网 wss 端点的验收（本机用例只覆盖 `ws` 与地址策略，没有可信的本地 TLS 服务端）。缺变量时 skip；变量齐备时因 Task 27 未接线而失败 |
## 23. P4 Task 21 登记
| 用例 | 变量 | 状态 |
| `e2e::p4_media_live::image_generation_openai` | `LITELLM_TEST_OPENAI_API_KEY`、`LITELLM_TEST_OPENAI_IMAGE_MODEL` | images 生成（含 `partial_images` 流）对真实 OpenAI 用量字节的验收：`size=auto` 上界、按张数与 token 两种计价。缺变量时 skip 并写入 `skipped.tsv`；变量齐备时因 Task 21d、Task 27 未接线而失败，验收行保持"实现中" |
| `e2e::p4_media_live::transcription_openai` | `LITELLM_TEST_OPENAI_API_KEY`、`LITELLM_TEST_OPENAI_TRANSCRIPTION_MODEL`、`LITELLM_TEST_OPENAI_AUDIO_FILE` | 转写按容器头时长的上界与 `transcript.text.done` 的真实 usage 字节验收。缺变量时 skip；变量齐备时因 Task 21d、Task 27 未接线而失败 |
| `e2e::p4_media_live::speech_openai` | `LITELLM_TEST_OPENAI_API_KEY`、`LITELLM_TEST_OPENAI_SPEECH_MODEL` | speech 二进制响应与 `stream_format=sse` 的 `speech.audio.done` 真实 usage 字节验收，含按字符数的上界。缺变量时 skip；变量齐备时因 Task 21d、Task 27 未接线而失败 |
| `e2e::p4_media_live::moderations_openai` | `LITELLM_TEST_OPENAI_API_KEY`、`LITELLM_TEST_OPENAI_MODERATION_MODEL` | moderations 零价 token 仍生成 operation 的真实响应验收。缺变量时 skip；变量齐备时因 Task 21d、Task 27 未接线而失败 |
| `e2e::p4_media_live::rerank_cohere` | `LITELLM_TEST_COHERE_API_KEY`、`LITELLM_TEST_COHERE_RERANK_MODEL` | `meta.billed_units.search_units` 真实字节与 `ceil(documents / 100)` 上界的对照。缺变量时 skip；变量齐备时因 Task 27 未接线而失败 |
| `e2e::p4_media_live::ocr_mistral` | `LITELLM_TEST_MISTRAL_API_KEY`、`LITELLM_TEST_MISTRAL_OCR_MODEL` | OCR 的 `usage_info.pages_processed` 真实字节，与内联 PDF 页数上界的对照；URL 文档经网关抓取后内联发送。缺变量时 skip；变量齐备时因 Task 27 未接线而失败 |
P4 协议示例缺口（本表第 2.6 节补-e）中 images、audio、OCR 的请求与响应样例，单元夹具是由字段清单与官方文档构造的形状（doc example, not recorded），待上述录制核对。
## 24. P4 Task 21b 到 21e 登记
适配器单元用例只验证请求构造、状态字面量映射与用量求和，响应字节与计费真实性依赖下列用例。其中 realtime、media、batches、fine-tuning 与 video 沿用第 11 到 14 节已登记的用例，这里只登记新增。
| 用例 | 变量 | 状态 |
| `e2e::p4_openai_live::files_and_vector_store_roundtrip` | `LITELLM_TEST_OPENAI_API_KEY` | files 多段上传、内容下载、删除，以及 vector store 创建、挂文件、搜索、删除对真实 OpenAI 字节的验收。缺变量时 skip 并写入 `skipped.tsv`；变量齐备时因 Task 27 未接线而失败 |
| `e2e::p4_openai_live::assistants_run_roundtrip` | `LITELLM_TEST_OPENAI_API_KEY`、`LITELLM_TEST_OPENAI_ASSISTANT_MODEL` | assistants、thread、message 与非流式 run 的轮询、`requires_action` 与 `usage` 对真实字节的验收 |
| `e2e::p4_openai_live::containers_roundtrip` | `LITELLM_TEST_OPENAI_API_KEY` | containers 与 container files 创建、上传、删除的真实字节验收 |
| `e2e::p4_openai_live::evals_roundtrip` | `LITELLM_TEST_OPENAI_API_KEY`、`LITELLM_TEST_OPENAI_EVAL_MODEL` | evals 与 eval run 的轮询状态字面量（含 `canceled`）与 `per_model_usage` 对真实字节的验收，含多 model 用量求和是否与计价一致 |
| `e2e::p4_openai_live::azure_files_roundtrip` | `LITELLM_TEST_AZURE_OPENAI_ENDPOINT`、`LITELLM_TEST_AZURE_OPENAI_API_KEY` | Azure OpenAI v1 面（`/openai/v1/...`）下 files 的真实字节验收，含 `api-key` 头与可选 `api-version` |
| `e2e::p4_native_live::gemini_generate_content_stream` | `LITELLM_TEST_GEMINI_API_KEY`、`LITELLM_TEST_GEMINI_MODEL` | `generateContent` 与 `streamGenerateContent?alt=sse` 的真实 `usageMetadata` 字节，含 `thoughtsTokenCount` 与 `cachedContentTokenCount` 的归类 |
| `e2e::p4_native_live::gemini_live_session` | `LITELLM_TEST_GEMINI_API_KEY`、`LITELLM_TEST_GEMINI_LIVE_MODEL` | Live API 握手（`x-goog-api-key` 头、`setup.model` 改写）与 JSON 二进制帧的真实字节验收 |
| `e2e::p4_native_live::anthropic_skill_roundtrip` | `LITELLM_TEST_ANTHROPIC_API_KEY` | skills 多文件上传（`files[]`）、读取、删除的真实字节验收，含 `anthropic-version` 默认值 `2023-06-01` 是否被接受 |
已知的真实性缺口（单元用例无法证明）：OpenAI 握手被拒时（401、429）WebSocket 拒绝状态在 `UpstreamFault` 里丢失，当前归为 `Server` 类；token 计价的图片、转写与 TTS 模型没有每单位价格，成本上界按 fail closed 拒绝；视频无取消接口，`cancel` 恒返回 501 类 `BadRequest`；Azure 一律走 v1 面（`/openai/v1`），不支持旧的 `deployments/{name}` 路径与 `api-version` 必填形态。

## 25. P4 Task 28 登记

本机有 `node` 26 与锁定的 SDK 包（`openai` 7.41.0、`@anthropic-ai/sdk` 1.1.0，`npm ci --ignore-scripts` 已装），`LITELLM_TEST_NETWORK=1` 时 SDK 契约用例在本机运行。下列用例需要真实上游或 G3 环境，缺变量时 skip 并写入 `skipped.tsv`，变量齐备时在写完之前故意失败。

| 用例 | 变量 | 状态 |
|---|---|---|
| `e2e::p4_sdk_live::responses_lifecycle` | `LITELLM_TEST_OPENAI_API_KEY`、`LITELLM_TEST_OPENAI_RESPONSES_MODEL` | 官方 SDK 的 Responses create、retrieve、continue、delete、流式与 background 轮询。本机无可用上游：仅有 chat 的上游没有 Responses 响应方向（`bridge_unavailable`），为它写 Responses 字节桩违反 D2 |
| `e2e::p4_sdk_live::files_batches_create_roundtrip` | `LITELLM_TEST_OPENAI_API_KEY`、`LITELLM_TEST_OPENAI_BATCH_MODEL` | SDK 上传文件、创建并轮询 batch |
| `e2e::p4_sdk_live::realtime_session_turn` | `LITELLM_TEST_OPENAI_API_KEY`、`LITELLM_TEST_OPENAI_REALTIME_MODEL` | SDK Realtime 会话回合。官方 SDK 的 WebSocket 把密钥放在子协议里，该缺口已按用户 2026-11-09 的裁定解决（所有 WebSocket 路由接受 `openai-insecure-api-key.<key>`，头部优先），本机用与官方 SDK 相同的子协议列表（SDK 类本身只接受 wss，网关测试夹具无 TLS）通过 Node 原生 WebSocket 对带 stub 上游的网关验证连接；此用例补 SDK 类（wss）与真实上游的回合 |
| `e2e::p4_exit::realtime_turn_billing_matrix` | 同上 | 回合计费矩阵对真实字节 |
| `e2e::p4_exit::async_jobs_create_poll_cancel_deadline_and_stale_poller` | `LITELLM_TEST_OPENAI_API_KEY`、`LITELLM_TEST_OPENAI_BATCH_MODEL` | 作业创建、轮询、取消、时限与陈旧轮询者 |
| `e2e::p4_exit::managed_files_three_deployments_partial_failure_and_delete` | `LITELLM_TEST_OPENAI_API_KEY`、`LITELLM_TEST_OPENAI_FILES_DEPLOYMENTS` | 三个 deployment 上的托管文件部分失败与删除 |
| G3 完整混合负载（`xtask/bench/g3_hot_account.js`） | 本机 `k6`，adr_007 第 2 节环境，`P4_MODEL`、`REALTIME_MODEL`、`WS_URL` | 脚本已声明四个 P4 场景（Background Responses、资源、AsyncJob、并行 realtime，占混合负载 16.5%，每分钟速率保证份额精确），`bench_g3::g3_mix_scenarios_are_declared` 只检查声明。本机无 k6 且用户未提供 G3 环境，未运行，不出结论。运行方式：`k6 run xtask/bench/g3_hot_account.js`，环境变量见脚本头部，本机结果恒为 `non_conforming`，正式运行由用户在 adr_007 第 2 节环境执行 |

计划 `p4_exit.rs` 的另六个名字未写：`responses_cache_returns_distinct_ids`、`responses_incomplete_and_failed_are_stored_and_readable`、`service_account_continues_after_rotation`、`non_creator_reads_same_team_response_404_team_admin_200`、`background_responses_poll_resume_cancel_and_kill_9`、`embeddings_2048_parts_use_two_plus_one_pg_transactions`。其中前五项需要 Responses 上游或多 key 夹具，已由应用层用例覆盖同名行为（`app::responses::read::legacy_response_id_is_404`、`service_account_continues_after_key_rotation` 等），进程级版本是验证欠账。

## 26. P3 Task 41 至 43 登记（路由、流式、缓存、批次与 SDK 流式契约）

代码与用例已写全。缺录制样本或 SDK 环境时 skip 并写入 `skipped.tsv`，验收行保持"实现中"。录制样本放 `tests/test_suite/fixtures/replay/<provider>/<family>/<mode>/`，批次流程见该目录 README。录制到位后这些用例因网关级回放驱动（把多个录制交换喂给运行中的网关）尚未建成而失败，建成后才能验收。

| 用例 | 变量或样本 | 说明 |
|---|---|---|
| `e2e::recorded::routing::codex_store_false_encrypted_reasoning_returns_to_origin` | 样本 `replay/openai/resp/non_stream`，凭证 G16 的 openai 项 | 原 deployment 熔断时按 `strip` 或 `fail` 执行，不出现 `invalid_encrypted_content` |
| `e2e::recorded::routing::affinity_keeps_cache_read` | 样本 `replay/anthropic/msg/non_stream`，凭证 G16 的 anthropic 项 | 同会话命中同 deployment，第二轮 `cache_read_tokens` 大于 0 |
| `e2e::recorded::routing::fallback_patterns_per_adr_010` | 样本 `replay/openai/chat/non_stream` 与 `replay/anthropic/msg/non_stream` | adr_010 的六种 fallback 各一，经两种客户端协议 |
| `e2e::recorded::streaming::{pre_commit_overload_falls_back,pre_commit_cut_retries,post_commit_cut_ends_per_protocol,hedge_loser_settles_partial_recorded,stream_usage_not_requested_is_stripped_but_billed,stream_truncation_samples_partial_evidence}` | 样本 `replay/openai/chat/stream`、`replay/anthropic/msg/stream`、`replay/openai/resp/stream`、`replay/anthropic/msg/non_stream`（机会样本） | 提交点前后的截断与过载，截断样本由流录制派生 |
| `e2e::recorded::streaming::{mid_stream_continuation_chat_is_seamless,mid_stream_continuation_messages_is_seamless,mid_stream_continuation_disabled_ends_with_error}` | 样本 `replay/anthropic/chat/stream`、`replay/anthropic/msg/stream`、`replay/openai/chat/stream`，各含以同一已写出文本作预填的续写交换 | 续写拼接、账本两个 operation 与 usage 之和 |
| `e2e::recorded::cache::two_requests_same_cache_entry_settle_zero` | 样本 `replay/openai/chat/non_stream` | 命中缓存的第二个请求结算为零 |
| `e2e::recorded::embeddings_cases::{embeddings_max_batch_1_is_2_plus_1_txns,embeddings_sub_batch_failure_fails_whole_and_bills_successes}` | 样本 `replay/openai/emb/non_stream`，需三个不同子批 | `embeddings_max_batch = 1` 时事务数为 2 加 1，子批失败整体失败并为成功部分计费 |
| `sdk::{stream_openai_parses_chunks_and_usage,stream_post_commit_error_openai,cancel_mid_stream_settles_partial}` | `LITELLM_TEST_NETWORK=1`、`node` 与 `npm`（装官方 SDK） | 上游是 `FakeOllama`（D2 窄例外），不是录制。同名 `*_wire` 用例不需要 Node，已在本机运行。录制流到位后改用 Task 34、35 的流式样本作上游，才算验收 |
| `sdk::{stream_anthropic_parses_events,stream_post_commit_error_anthropic}` | 样本 `replay/anthropic/msg/stream` | Messages 客户端经 Chat deployment（Ollama）现在返回 501 "bridge response direction that is not available yet"，桥接响应方向（Task 40a、40b）尚未接进流水线，所以不能用 FakeOllama 做上游。样本到位且回放驱动建成后验收 |
| 发现 F-43-1：`include_usage` 的用量块（已关闭） | 无 | 用户裁定在流水线合成一次：客户端要求 usage 而上游只在带外报告时，流水线在 finish 之后、`[DONE]` 之前发一个空 choices 的用量块，数字与账本同源，上游已带用量块时不重复。OpenAI 形上游的真实字节仍待录制核对 |
| SDK 脚本 `sdk/cases/stream_{openai,anthropic}.mjs` | 同上 | 未在本机执行过（无网络与 Node），首次运行时核对 openai 与 anthropic SDK 对流内 `error` 帧的异常类型，以及 `stream.controller.abort()` 的用法 |

## 27. P5 Task 4b 登记（org_team 汇总范围）

| 事项 | 说明 |
|---|---|
| 存量日子无 org_team 行 | 用户裁定（2026-11-09）不回填，也不建重建任务。本变更之前已结算的日子在 `spend_rollups` 没有 `org_team` 行，所以 FOCUS 导出（P8 Task 30）的团队列对这些日子为空。项目未上线，没有受影响的生产数据 |

## 28. P8 Task 45 登记（webhook guardrail 的真实厂商往返）

代码与用例已写全，缺环境变量时 skip 并写入 `skipped.tsv`，验收行保持"实现中"。用例在 `tests/test_suite/suite/infra_guardrails/generic_api.rs` 的 `live` 模块，经公网出站（`PublicEgressProvider`，内网地址一律拒绝）。

| 用例 | 变量 | 说明 |
|---|---|---|
| `live::deepkeep::roundtrip` | `LITELLM_TEST_DEEPKEEP_API_BASE`、`LITELLM_TEST_DEEPKEEP_API_KEY`、`LITELLM_TEST_DEEPKEEP_FIREWALL_ID` | 真实 DeepKeep 防火墙返回的是可解析的判定，不是失败 |
| `live::reco::roundtrip` | `LITELLM_TEST_RECO_API_BASE`、`LITELLM_TEST_RECO_TENANT_ID` | 真实 Reco 租户端点接受 `X-Reco-Tenant-Id` 并返回可解析的判定 |
| `live::wingback::roundtrip` | `LITELLM_TEST_WINGBACK_API_KEY` | 默认端点 `https://api.wingback.ai/connectors` 返回可解析的判定 |
| `live::qostodian_nexus::roundtrip` | `LITELLM_TEST_QOSTODIAN_API_BASE` | 真实 Nexus 网关返回可解析的判定 |
| 入站头、end_user 与 email 的来源 | 真实厂商往返用上面各行的变量 | 流水线已把入站头与 end_user 经 `BindCtx.caller` 交给绑定器（E-T45-10）：实例声明 `headers` 或 `identity` 且组织同意（组织自有实例视为同意）才进 `RequestFacts`，凭证类头名一律剔除。真实厂商是否收到 `request_headers`、`end_user_id` 需在上面各行的往返用例里补断言。`email` 在调用路径上仍没有来源（`Principal` 不带邮箱），恒为空 |
| mTLS 客户端证书 | 无 | `EgressFactory` 没有客户端证书支持，V1 未实现（E-T45-8） |

## 29. P8 阶段收尾登记（Task 72，2026-11-25）

P8 的 live 欠账汇总。代码与用例已写全的行缺环境变量时 skip，验收行保持"实现中"。各驱动的具体请求形态登记见第 8 节起各 P8 任务行，本节只列收尾时核对出的欠账与它们的依赖。

| 项 | 依赖 | 说明 |
|---|---|---|
| Task 71：Azure Key Vault 与 GCP Secret Manager 的令牌路径 | 一个可写的 Azure Key Vault 与客户端密钥，一个可写的 GCP 项目与 service-account JSON | `writers` 四个后端的请求形态由 `FakeDestination` 验证，Azure 的 Entra 令牌与 GCP 的 service-account 访问令牌需对真实端点各取一次，结果是可用的写入而不是 401 |
| GCP service-account 令牌铸造 | 真实 service-account JSON | JWT 断言的 `aud`、`scope` 与签名算法需被 Google 令牌端点接受 |
| Entra 客户端密钥令牌铸造 | 真实租户与客户端密钥 | 令牌请求的 `scope` 形态需被 Entra 接受 |
| conduct guardrail 的实机抓包 | 一个 conduct 账号与抓包 | 契约测试仍为"实现中"（OD-8），请求与响应形态取自公开文档，未经真实端点验证 |
| 厂商请求形态验收 | 各厂商的测试账号 | 所有 SaaS、云与 local guardrail 驱动（Task 45 至 60）与 REST、OTLP、FinOps 集成驱动（Task 21 至 31）的请求形态取自旧实现与厂商公开文档，未经真实厂商接收验证；没有公开文档的厂商记为 `not_implemented` 与 deferred，不在此列 |
| Task 44：`apply` 与管理 API 的真实厂商往返 | 任一有价格的驱动账号（如 Bedrock） | `apply` 对有价格驱动的计费用例由类型化驱动验证，真实厂商返回的单元数与价格目录行的对账需 live |
| G6 正式测量 | 符合 `adr_007` §2 的环境 | 本机测量按 `non_conforming` 只作冒烟（见 `adr_042`），正式环境测量登记为欠账 |
| 覆盖率 | `cargo llvm-cov` 版本裁定 | 版本未裁定，本阶段未安装未运行，记 deferred（见 `adr_042` 与路线图 P8 节） |

## 30. P8 Python 参考驱动登记（2026-11-25，B 轨）

这批驱动的线格式取自本仓库 Python 实现（文件路径见各驱动模块头），没有厂商公开文档，用例只对本地假厂商运行，真实厂商往返全部是 live 欠账。安全规则优先于 Python：未知或缺失的判定一律 fail closed，凭证只用实例绑定凭证，客户端头与请求体不上送。

| 驱动 | 参考文件 | live 欠账 |
|---|---|---|
| `onyx` | `guardrail_hooks/onyx/onyx.py` | 真实 Onyx 接受只含 `messages` 的 `payload`（Python 发整个 `proxy_server_request`），key 在 URL 路径，日志与错误不含路径 |
| `airia` | `guardrail_hooks/airia/airia.py` | 网关接受空的 `images`、`tools`、`tool_calls` 与 null `model` |
| `ovalix` | `guardrail_hooks/ovalix/ovalix.py` | 端点（`/tracking/custom_application/checkpoint` 对 `/beta/checkpoint`）与鉴权头（Bearer 对 `x-api-key`）以实例配置为准，需对真实 Tracker 各验一次 |
| `noma_v2` | `guardrail_hooks/noma/noma_v2.py` | 服务接受只含 `inputs.texts` 的精简请求体 |
| `zscaler_ai_guard` | `guardrail_hooks/zscaler_ai_guard/zscaler_ai_guard.py` | 默认主机的区域、`policyId` 必填（不实现 Python 的按头解析策略） |
| `singulr` | `guardrail_hooks/singulr/singulr.py` | 响应方向不带原始 messages 时服务仍判定 |
| `alice` | `guardrail_hooks/alice/alice.py` | 不带 `request_data`（应用定位）时服务的判定行为 |
| `xecguard` | `guardrail_hooks/xecguard/xecguard.py` | `SAFE` 与 `UNSAFE` 之外的 `decision` 取值，grounding 与 logging_only 未实现 |
| `vigil_guard` | `guardrail_hooks/vigil_guard/vigil_guard.py` | 字段大小写（`sanitizedText`、`outputText`、`decision`）与 429、5xx 的单次重试未实现 |
| `prompt_security` | `guardrail_hooks/prompt_security/prompt_security.py` | `action` 的全部取值，只认 `allow`、`block`、`modify` |
| `pillar` | `guardrail_hooks/pillar/pillar.py` | 服务是否需要 model 与 provider 名，`plr_async` 与 `plr_persist` 未发送 |
| `lasso` | `guardrail_hooks/lasso/lasso.py` | finding 的 `action` 全集（只认 `BLOCK`、`AUTO_MASKING`、`WARN`），tool 块未发送 |
| `hiddenlayer` | `guardrail_hooks/hiddenlayer/hiddenlayer.py` | 头 `hl-runtime-action` 的 `allow`、`alert`、`redact` 取值，SaaS 令牌换取（另一 origin）未实现，v1 未实现 |
| `rubrik` | `integrations/rubrik.py` | 阻断由"应答与请求文本不同"推断，真实 webhook 的行为需 live；工具调用审核未实现 |
| `straiker` | `guardrail_hooks/straiker/straiker.py` | v1 信封接受精简内容（无 identity、无 tools）；v3 key（`sk_agt_`）被拒 |
| `aim`、`cato_networks` | `guardrail_hooks/aim/aim.py`、`cato_networks/cato_networks.py` | 仍为 `not_implemented`：守卫出口没有 WebSocket 能力 |
| `llm_shield_proxy` | `guardrail_hooks/llm_shield_proxy/` | 仍为 `not_implemented`：请求级 vault 与流式还原已存在（presidio 可逆脱敏用它），但没有厂商线格式文档 |
| realtime 输入转写护栏 | `guardrail_hooks`（realtime 钩子） | 真实 OpenAI realtime 会话里关闭自动回复后，转写完成事件带文本的时序与 `response.create` 推迟的行为；会话必须开启 `input_audio_transcription`；无 `on_violation`、`end_session_after_n_fails` |
| presidio `output_parse_pii` | `guardrail_hooks/presidio.py` | 真实 analyzer 上的多块文本 token 编号、客户端对还原后响应的处理；工具调用参数不还原，无截断 token 回退 |
