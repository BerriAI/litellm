# live 验收欠账总表

整理日期 2026-11-05。只读汇总，不改任何计划、设计或代码。数据来源与统计基线如下。

| 来源 | 基线 |
|---|---|
| A 轨 `.worktrees/rust-rewrite` 与 B 轨 `.worktrees/rust-rewrite-trackb`（B 已合入 A，两者同 HEAD） | `adaa5e26da`，分支 `feature/rust-rewrite` 与 `feature/rust-rewrite-trackb` |
| C 轨 `.worktrees/rust-rewrite-trackc` | `262b8deaa6`，分支 `feature/rust-rewrite-trackc` |
| 路线图"live 验收欠账登记"、P1、P2、P3、P6 计划 | 本 worktree 的计划文件，P6 的 E-LIVE-1 行取自 C 轨计划 |
| 两个 SDD 目录的 `RESUME.md`、`progress.md`、各任务报告 | 同上 |

本表不含任何真实密钥、地址或账号。所有变量只写名字与含义。

## 索引（2026-12-01，只列有哪些节，不改任何编号或正文）

已在 main 的节：

| 节号 | 主题 |
|---|---|
| 0 至 2.6 | 摘要、用户需提供的环境与凭据、全量 skip 清单（P1、P2、P3、P6、未编写项、2026-11-06 补登记） |
| 4 至 7 | 各阶段欠账一览、推荐补验顺序、不一致与待核实项、复核方法（本表没有第 3 节） |
| 8 至 17 | P4 Task 7，P3 Task 37、36、39、38、40b、40a、36b、36c，P6 Task 33 |
| 18 至 26 | P4 Task 17、10、25、19、26、21、21b 至 21e、28，P3 Task 41 至 43 |
| 27 至 45 | P5 Task 4b、9b、14、15、16、18、19、19a、19c、19b、20、21a、21b、22a 至 22c、23 |
| 46 至 50 | P7 Task 1、9、10、12、13 |
| 51、62、63（P8） | P8 Task 45、P8 阶段收尾（Task 72）、P8 Python 参考驱动 |
| 52 至 61（P5，第一组） | P5 Task 23 方案 B、Task 24 至 29 的纯配置 spec 批、引擎增量、Task 14 workload_identity、Task 28、Task 29、E-P5E-5 |
| 未编号 | P7 Tasks 33 至 37 与 24b（sandbox-runner、客户端、tool bridge、工具搜索） |
| 55 至 63（P5，第二组） | P5 Task 29 批 C6、Task 30 批 1 至 3c、E-P5E-7、Task 31 批 31a（62）、31b（63） |
| 64 至 91（P5） | P5 Task 32 至 43 的登记、已实现部分、计费订正、阶段收尾（72）、按 Python 参考补做与跟进批 C-2 至 C-19（73 至 91） |
| 94、93、92 | 提供方裁定批、A2A chat 适配器与 `a2a/<agent>` 入口、P11 Task 27 vsix 打包 |
| 95 | P10 控制台脚手架（2026-11-30；其中浏览器、OpenAPI 生成物、rust-embed、logo 与 favicon 四项已在 main 上清偿，正文待合并其余 P10 分支时改写） |

已知的编号重复与错位（历史原因，本次不改）：55 至 63 各出现两次（P8 与 P5 两条线各自接着编号，其中 62、63 同时是 P8 的两节），第 94 节排在第 93、92 节之前，P7 的一节没有编号。引用时请连同主题名一起写。

待合并时编号的节（各分支已写入，节号以 "(number at merge)" 占位，合并时接在 95 之后，不得与上表重复）：

| 分支 | 节标题 | 编号 |
|---|---|---|
| `feature/p10-ops` | P10 运维面登记（Tasks 14、15、21、22、23） | (number at merge) |
| `feature/p10-reqlogs` | request log chain（P10 Tasks 27 至 32） | (number at merge) |
| `feature/p10-pages`、`feature/p10-pages-data` | P10 页面批（Tasks 37、38、39、42、43）；两个分支指向同一提交，只补一次 | (number at merge) |
| `feature/mcp-oauth` | MCP 授权服务器：ID-JAG、token exchange、BYOK 与上游授权 | (number at merge) |
| `feature/guardrails-batch` | 旧 guardrail 名字收尾 | (number at merge) |
| `feature/a2a-followups` | post_call pipeline 的流式缓冲阶段；桥接 agent 的五个平台 | 分支上已写作 96、97，合并时核对是否与其他分支冲突 |

没有新增 register 节的分支（截至本索引，对比 main 没有 register 差异）：`feature/p10-tenancy`、`feature/p10-models`、`feature/p10-spend`、`feature/p10-maintenance`、`feature/mcp-assembly`、`feature/openapi-types`、`feature/p12-replay`。这些分支若在合并前追加 register 节，按同样方式占位。

## 0. 摘要

| 项 | 数 |
|---|---|
| 已写入代码、当前会被 skip 的 live 用例（A 与 C 合并去重） | 51 |
| 其中 A 轨独有 / C 轨独有 / 两轨共有 | 9 / 14 / 28 |
| 需要用户提供或搭建的环境与凭据项（第 1 节 G1 至 G17，G1 为开关，G17 为录制流程人力；P7 收尾另登记 G18 Docker、G19 Kubernetes，该行计数停留在 2026-11-05 基线，未重算） | 17 |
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
| G18 Docker（P7 Task 35，2026-12-02 登记） | Docker daemon（本机或远端）与 `LITELLM_TEST_DOCKER=1` | sandbox-runner 的 `docker` 后端：Docker Engine 客户端、`SandboxBackend` 实现，以及 `docker_container_has_limits_readonly_rootfs_no_caps_and_no_new_privileges`、`docker_egress_default_denies_and_allowlist_connect_works_and_metadata_is_blocked`。目前只有生成容器创建体的纯函数，runner 配置选 `docker` 时启动失败（`adr_048`） | 2（计划名，尚未写） | P7 阶段 live 验收行（A.2 stdio 相关行、设计 §8.10.13 egress 策略）；P9 harness 的 docker 路径 | 否 | 用例在一次性网络与容器中运行，只回收自己创建的资源；本机当前无 Docker |
| G19 Kubernetes（P7 Task 35，2026-12-02 登记） | kubeconfig（一次性命名空间）与 `LITELLM_TEST_K8S_KUBECONFIG` | sandbox-runner 的 `kubernetes` 后端：客户端、`SandboxBackend` 实现，以及 `kubernetes_pod_security_context_and_network_policy_are_applied`、`kubernetes_egress_blocks_metadata_and_cluster_services_even_if_listed`；Pod 清单尚未带 `package` 运行时的镜像代理环境变量 | 2（计划名，尚未写） | 同 G18 | 否 | 需要 CNI 支持 NetworkPolicy 的集群；命名空间由用例创建并删除 |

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
| `app::bridge::recorded_b6_b9::recorded_b6_{thinking_to_reasoning,encrypted_content_reasoning}` | `b6/<row>` | messages 上游含 thinking 签名与 redacted 块，核对不泄漏签名 |
| `app::bridge::recorded_b6_b9::recorded_b7_{choices_text,string_array_fans_out_in_order}` | `b7a/<row>` | chat 上游，扇出样本为各部分响应的合并 |
| `app::bridge::recorded_b6_b9::recorded_b8_{thought_signature_not_produced,usage_metadata}` | `b8b/<row>` | messages 上游，核对 usageMetadata 与不产生 thoughtSignature |
| `app::bridge::recorded_b6_b9::recorded_b9_outputs_from_target` | `b9b/outputs` | interactions 的 outputs 与 status 形态 |
| 响应与流解析 | 文档示例构造的夹具（doc example, not recorded，形态依据 OpenAI chat、Anthropic messages、OpenAI responses 的官方文档，未在本任务内重新抓取） | 录制到位后替换或确认 |
| interactions 的响应与流事件形态 | 依据本仓库 protocol 夹具与 Gemini interactions 文档的记忆 | `step.*` 事件的 start 与 delta 载荷、`requires_action` 与 `incomplete` 状态未经录制核实 |
| a2a 流事件 | A2A 0.3 规范的 `status-update` 与 `artifact-update` | 不带 usage，按有损记录 |

[用户裁定 2026-12-06：ruling 72] B10（a2a 与 chat 的桥接）已删除，原行 `bridge::recorded::b10_message_stream_events`（样本 `b10b/message_send`）随之删除，不再是欠账；a2a 到 chat 由 §8.23.7.1 的文本契约实现。上表用例 id 已改为 libtest id（2026-12-06，live-debt-gate），skip 行写的就是这些 id（`test_id!()`），缺样本属回放单元，不进 `live_debts.toml`。

## 14. P3 Task 40a 登记（桥接器 b1 到 b5 的响应与流方向）

代码与文档示例夹具用例已写全并运行。录制行缺样本时 skip 并写入 `skipped.tsv`，验收行保持"实现中"。样本放 `tests/test_suite/fixtures/replay/bridges/<bridge>/<row>/`，含 `upstream.json`（流为事件数组）与 `expect.json`（`output` 与 `lossy` 对）。

| 用例 | 样本 cell | 说明 |
|---|---|---|
| `app::bridge::recorded_b1_b5::recorded_b1::{response_thinking,response_stop_reason,response_format_forced_tool,usage_cache,stream}` | `b1/<row>` | Anthropic 上游的 thinking 与 signature、stop_reason 各值、强制单工具 JSON 还原、cache 用量 |
| `app::bridge::recorded_b1_b5::recorded_b2::{response_reasoning_item,response_refusal_item,usage_reasoning,stream}` | `b2/<row>` | OpenAI Responses 上游，reasoning item 须含 `encrypted_content`（store=false 加 include） |
| `app::bridge::recorded_b1_b5::recorded_b3::{response_reasoning_content,response_finish_reason,usage_cache,stream}` | `b3/<row>` | chat 形上游的 `reasoning_content`、finish_reason、cache 用量 |
| `app::bridge::recorded_b1_b5::recorded_b4::{response_reasoning,response_tool_use_id,response_web_search,usage_reasoning,stream}` | `b4/<row>` | Responses 上游，含 web_search_call 与 reasoning item |
| `app::bridge::recorded_b1_b5::recorded_b5::{response_items,response_finish_reason,usage_cache,stream}` | `b5/<row>` | chat 形上游的 message、tool_calls、finish_reason 与流 |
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
| Azure SDK 默认附带的 `api-version` 不在白名单时的处理 | 无 | 用户裁定 2026-11-16（UD-46，取代 2026-11-14 的 E-P5T20-6）：返回 400，已回写设计 A.3.13.4，本地用例覆盖，无需 live，代码已回退（e3c1ab5774 已撤销） |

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
| `e2e::p4_openai_live::assistants_run_usage_is_cumulative_across_requires_action` | `LITELLM_TEST_OPENAI_API_KEY`、`LITELLM_TEST_OPENAI_ASSISTANT_MODEL` | 只读实测：一个经过 `requires_action` 的 run，终态 `run.usage` 是否为整个 run 的累计值（用户裁定 UD-44 usage：实测前按累计值扣差结算，负差值 fail closed）；run 在 `requires_action` 时 usage 是否为 null；用户未授权 OpenAI 实测，未授权前跳过 |
| `e2e::p4_openai_live::assistants_run_stream_roundtrip` | `LITELLM_TEST_OPENAI_API_KEY`、`LITELLM_TEST_OPENAI_ASSISTANT_MODEL` | 流式 run（UD-44 Task 3 至 5，设计 §8.18.6.8 item 11）对真实 SSE 字节的验收：事件名与终态事件 `thread.run.completed` 带 `usage`，`thread.run.requires_action` 的流结束时 run 的 usage 是否为 null，客户端中途断开后 run 在上游被取消、该 run 的 usage 之后可否读到；`submit_tool_outputs` 的 `stream=true` 续接流。假服务器用例（`streamed_run_*`）已覆盖网关侧控制流；用户未授权 OpenAI 实测，未授权前跳过 |
| `e2e::p4_openai_live::assistants_run_roundtrip` | `LITELLM_TEST_OPENAI_API_KEY`、`LITELLM_TEST_OPENAI_ASSISTANT_MODEL` | assistants、thread、message 与非流式 run 的轮询、`requires_action` 与 `usage` 对真实字节的验收 |
| `e2e::p4_openai_live::containers_roundtrip` | `LITELLM_TEST_OPENAI_API_KEY` | containers 与 container files 创建、上传、删除的真实字节验收 |
| `e2e::p4_openai_live::evals_roundtrip` | `LITELLM_TEST_OPENAI_API_KEY`、`LITELLM_TEST_OPENAI_EVAL_MODEL` | evals 与 eval run 的轮询状态字面量（含 `canceled`）与 `per_model_usage` 对真实字节的验收，含多 model 用量求和是否与计价一致 |
| `e2e::p4_openai_live::azure_files_roundtrip` | `LITELLM_TEST_AZURE_OPENAI_ENDPOINT`、`LITELLM_TEST_AZURE_OPENAI_API_KEY` | Azure OpenAI v1 面（`/openai/v1/...`）下 files 的真实字节验收，含 `api-key` 头与可选 `api-version` |
| `e2e::p4_native_live::gemini_generate_content_stream` | `LITELLM_TEST_GEMINI_API_KEY`、`LITELLM_TEST_GEMINI_MODEL` | `generateContent` 与 `streamGenerateContent?alt=sse` 的真实 `usageMetadata` 字节，含 `thoughtsTokenCount` 与 `cachedContentTokenCount` 的归类 |
| `e2e::p4_native_live::gemini_live_session` | `LITELLM_TEST_GEMINI_API_KEY`、`LITELLM_TEST_GEMINI_LIVE_MODEL` | Live API 握手（`x-goog-api-key` 头、`setup.model` 改写）与 JSON 二进制帧的真实字节验收 |
| `e2e::p4_native_live::anthropic_skill_roundtrip` | `LITELLM_TEST_ANTHROPIC_API_KEY` | skills 多文件上传（`files[]`）、读取、删除的真实字节验收，含 `anthropic-version` 默认值 `2023-06-01` 是否被接受 |
已知的真实性缺口（单元用例无法证明）：OpenAI 握手被拒时（401、429）WebSocket 拒绝状态在 `UpstreamFault` 里丢失，当前归为 `Server` 类；token 计价的图片、转写与 TTS 模型没有每单位价格，成本上界按 fail closed 拒绝；视频无取消接口，`cancel` 恒返回 501 类 `BadRequest`；Azure 一律走 v1 面（`/openai/v1`），不支持旧的 `deployments/{name}` 路径与 `api-version` 必填形态。

## 25. P4 Task 28 登记

本机有 `node` 26 与锁定的 SDK 包（`openai` 7.41.0、`@anthropic-ai/sdk` 1.1.0，`npm ci --ignore-scripts` 已装），`LITELLM_TEST_NETWORK=1` 时 SDK 契约用例在本机运行。下列用例需要真实上游或 G3 环境，缺变量时 skip 并写入 `skipped.tsv`；变量齐备但本机用例尚未写成时，local 模式同样记为 skip（原因 `the live provider run (live register section 25)`），release 与 record 模式失败，因此 skip 不会被当作通过。

| 用例 | 变量 | 状态 |
|---|---|---|
| `e2e::p4_sdk_live::responses_lifecycle` | `LITELLM_TEST_OPENAI_API_KEY`、`LITELLM_TEST_OPENAI_RESPONSES_MODEL` | 官方 SDK 的 Responses create、retrieve、continue、delete、流式与 background 轮询。本机无可用上游：仅有 chat 的上游没有 Responses 响应方向（`bridge_unavailable`），为它写 Responses 字节桩违反 D2 |
| `e2e::p4_sdk_live::files_batches_create_roundtrip` | `LITELLM_TEST_OPENAI_API_KEY`、`LITELLM_TEST_OPENAI_BATCH_MODEL` | SDK 上传文件、创建并轮询 batch |
| `e2e::p4_sdk_live::realtime_session_turn` | `LITELLM_TEST_OPENAI_API_KEY`、`LITELLM_TEST_OPENAI_REALTIME_MODEL` | SDK Realtime 会话回合。官方 SDK 的 WebSocket 把密钥放在子协议里，该缺口已按用户 2026-11-09 的裁定解决（所有 WebSocket 路由接受 `openai-insecure-api-key.<key>`，头部优先），本机用与官方 SDK 相同的子协议列表（SDK 类本身只接受 wss，网关测试夹具无 TLS）通过 Node 原生 WebSocket 对带 stub 上游的网关验证连接；此用例补 SDK 类（wss）与真实上游的回合 |
| `e2e::p4_exit::realtime_turn_billing_matrix` | 无（2026-12-05 起为进程级用例） | 已写成进程级用例：真实服务进程、PG、Redis，上游是本机 Realtime 协议端点（`WsUpstream`，doc example, not recorded）。真实字节的回合计费仍由 `e2e::p4_realtime_live::openai_turn_billing` 验收 |
| `e2e::p4_exit::async_jobs_create_poll_cancel_deadline_and_stale_poller` | 无（2026-12-05 起为进程级用例） | 已写成进程级用例：两个服务进程，上游是本机 OpenAI files 与 batches 协议端点（doc example, not recorded）。真实字节由 `e2e::p4_batches_live::openai_roundtrip` 验收 |
| `e2e::p4_exit::managed_files_three_deployments_partial_failure_and_delete` | 无（2026-12-05 起为进程级用例） | 已写成进程级用例：三个本机 OpenAI files 协议端点（doc example, not recorded）。真实字节由 `e2e::p4_openai_live::files_and_vector_store_roundtrip` 验收 |
| G3 完整混合负载（`xtask/bench/g3_hot_account.js`） | 本机 `k6`，adr_007 第 2 节环境，`P4_MODEL`、`REALTIME_MODEL`、`WS_URL` | 脚本已声明四个 P4 场景（Background Responses、资源、AsyncJob、并行 realtime，占混合负载 16.5%，每分钟速率保证份额精确），`bench_g3::g3_mix_scenarios_are_declared` 只检查声明。本机无 k6 且用户未提供 G3 环境，未运行，不出结论。运行方式：`k6 run xtask/bench/g3_hot_account.js`，环境变量见脚本头部，本机结果恒为 `non_conforming`，正式运行由用户在 adr_007 第 2 节环境执行 |

计划 `p4_exit.rs` 的另六个名字已写成进程级用例（真实服务进程、PG、Redis；上游是 `p3_wiring` 的本机 OpenAI 兼容端点，Responses 经 chat 桥 B5 到达，不需要 Responses 字节桩）：`responses_cache_returns_distinct_ids`、`responses_incomplete_is_stored_readable_and_not_continuable`（原名 `responses_incomplete_and_failed_are_stored_and_readable`，按设计 §8.15 与条件加结果命名）、`service_account_continues_after_rotation`、`non_creator_reads_same_team_response_404_team_admin_200`、`background_responses_poll_resume_cancel_and_kill_9`、`embeddings_2048_parts_use_two_plus_one_pg_transactions`。仍是验证欠账的只有 failed 终态的进程级读取：chat 上游经桥不产生 `status = failed` 的 Responses 答案，需要 OpenAI Responses 的真实字节（`e2e::p4_responses_live::create_continue_openai` 与 `background_openai` 的跑通），应用层 `app::responses::create::incomplete_and_failed_terminals_are_stored_and_readable` 已覆盖。 [2026-12-05 补记] failed 终态的进程级读取已写成 `e2e::p4_exit::responses_failed_is_stored_readable_and_not_continuable`：deployment 的上游是本机原生 Responses 协议端点（`/v1/responses`，按 OpenAI 文档示例形状答 `status = failed`，doc example, not recorded），不是给仅有 chat 的上游写 Responses 字节桩。真实字节仍由上述两个 `p4_responses_live` 用例验收。`e2e::p4_sdk_live` 的三个用例保持 live 欠账，已列入 `docs/parity/live_debts.toml`（G16）。

## 26. P3 Task 41 至 43 登记（路由、流式、缓存、批次与 SDK 流式契约）

代码与用例已写全。缺录制样本或 SDK 环境时 skip 并写入 `skipped.tsv`，验收行保持"实现中"。录制样本放 `tests/test_suite/fixtures/replay/<provider>/<family>/<mode>/`，批次流程见该目录 README。网关级回放驱动（把多个录制交换喂给运行中的网关）已建成：通用的 `e2e::replay_all`（`tests/test_suite/suite/e2e/replay_all.rs`，含 b8 的 generateContent 与 b10 的 a2a 客户端）加上 `e2e/recorded/{routing,streaming,cache,embeddings,bridges}.rs` 里按 `Scenario` 写成的记录用例（`driver_pending` 壳已全部换成真实驱动）。缺样本时这些用例 skip 并写 `skipped.tsv`，有录制但没有所需形状的样本时同样写 `skipped.tsv`，不会空通过；它们验收的前提只剩录制样本与凭证。首批真实录制到位后，续写样本按末尾 assistant 消息识别、hedge 样本按两个相同请求体识别的形状判断要对着真实样本复核。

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
| `sdk::{stream_anthropic_parses_events,stream_post_commit_error_anthropic}` | 样本 `replay/anthropic/msg/stream` | 上游是 `FakeAnthropic`（`tests/test_suite/src/fake_anthropic.rs`，按 Anthropic 流式文档示例写成的 SSE 形状，经 anthropic deployment 的网关），不是录制，不声称真实字节。样本到位后由网关级回放驱动验收 |
| 发现 F-43-1：`include_usage` 的用量块（已关闭） | 无 | 用户裁定在流水线合成一次：客户端要求 usage 而上游只在带外报告时，流水线在 finish 之后、`[DONE]` 之前发一个空 choices 的用量块，数字与账本同源，上游已带用量块时不重复。OpenAI 形上游的真实字节仍待录制核对 |
| SDK 脚本 `sdk/cases/stream_{openai,anthropic}.mjs` | 同上 | 未在本机执行过（无网络与 Node），首次运行时核对 openai 与 anthropic SDK 对流内 `error` 帧的异常类型，以及 `stream.controller.abort()` 的用法 |

## 27. P5 Task 4b 登记（org_team 汇总范围）

| 事项 | 说明 |
|---|---|
| 存量日子无 org_team 行 | 用户裁定（2026-11-09）不回填，也不建重建任务。本变更之前已结算的日子在 `spend_rollups` 没有 `org_team` 行，所以 FOCUS 导出（P8 Task 30）的团队列对这些日子为空。项目未上线，没有受影响的生产数据 |

## 28. P5 Task 9b 登记（multipart 流式上传）

| 事项 | 说明 |
|---|---|
| E-LIVE-1：multipart 以未知长度分块发送 | Task 9a-bis 之后图片与音频的 multipart 请求体以 chunked 传输、不带 Content-Length 发出。部分上游可能拒绝分块的 multipart，只有真实录制能确认。未验收，留在 live 组 |
| 后续：OpenAI 音频与图片适配器仍整体缓冲 | OpenAI 家族的 audio 与 images 适配器仍通过 `read_parts` 把文件 part 整体读入内存，没有迁到流式请求体 |
| 后续：超限上传的适配器级映射无用例 | 适配器层对超限上传映射为 BadRequest 且 `sent = true` 没有用例（需要 512 MiB 上传），`upload_error` 的变异会存活 |

## 29. P5 Task 14 登记（令牌提供者）

代码与用例已写全。缺凭证时 skip 并写入 `skipped.tsv`，验收行保持"实现中"。

| 用例 | 变量 | 说明 |
|---|---|---|
| `e2e::p5_token_live::sap` | `LITELLM_TEST_SAP_TOKEN_URL`、`LITELLM_TEST_SAP_CLIENT_ID`、`LITELLM_TEST_SAP_CLIENT_SECRET` | client credentials 对真实令牌端点的字节验收，含表单体认证是否被接受 |
| `e2e::p5_token_live::gigachat` | `LITELLM_TEST_GIGACHAT_CLIENT_ID`、`LITELLM_TEST_GIGACHAT_CLIENT_SECRET` | 同上，含该服务是否要求 Basic 头而不是表单体认证 |
| `e2e::p5_token_live::databricks_m2m` | `LITELLM_TEST_DATABRICKS_HOST`、`LITELLM_TEST_DATABRICKS_CLIENT_ID`、`LITELLM_TEST_DATABRICKS_CLIENT_SECRET` | `/oidc/v1/token` 的 Basic 认证与 `all-apis` scope 的真实字节验收 |
| `e2e::p5_token_live::ibm_iam` | `LITELLM_TEST_IBM_IAM_API_KEY` | `iam.cloud.ibm.com/identity/token` 的 apikey 授权真实字节验收 |
| GDCH 令牌交换 | 无 live 用例 | 缺 GDCH 环境。用户裁定 2026-11-14（E-P5T14-5）：GDCH 只支持公共 CA，带 `ca_cert_path` 的服务账号文件在创建时被拒绝（400），运行时同样拒绝，无需 live |
| `workload_identity` | 无 | 等待用户裁定：现有凭证载荷缺少联合交换所需的字段，见 Task 14 报告 |

## 30. P5 Task 15 登记（OCI 请求签名）

| 用例 | 变量 | 说明 |
|---|---|---|
| `e2e::p5_oci_live::chat_roundtrip` | `LITELLM_TEST_OCI_TENANCY_OCID`、`LITELLM_TEST_OCI_USER_OCID`、`LITELLM_TEST_OCI_FINGERPRINT`、`LITELLM_TEST_OCI_PRIVATE_KEY_PEM`、`LITELLM_TEST_OCI_COMPARTMENT_ID` | OCI 是否接受 `rsa-sha256` 签名（含 `x-content-sha256`、`content-length`、`content-type`）的真实字节验收。单元用例只证明签名与公钥一致、覆盖文档规定的头集合 |

## 31. P5 Task 16 登记（OAuth device flow 与令牌刷新）

| 用例 | 变量 | 说明 |
|---|---|---|
| `e2e::p5_device_live::chatgpt` | `LITELLM_TEST_CHATGPT_DEVICE_CLIENT_ID` | device authorization 与 refresh grant 的真实字节验收，需要人工在浏览器确认 user code。单元用例只验证本仓库构造的请求与对应答的解析 |
| `e2e::p5_device_live::github_copilot` | `LITELLM_TEST_GITHUB_COPILOT_CLIENT_ID` | GitHub device flow 与 `copilot_internal/v2/token` 交换的真实字节验收，含 401、403、404 是否都表示 GitHub 令牌已失效 |
| `e2e::p5_device_live::xai_oauth` | `LITELLM_TEST_XAI_DEVICE_CLIENT_ID` | xAI OAuth 模式的 device flow 与 refresh grant（含 provider 是否轮换 refresh token）的真实字节验收 **[用户裁定 2026-12-05：ruling 47] 已移除**：部署级 `oauth_device` 路径删除，用例随之删除，此行不再是债务。 |

## 32. P5 Task 18 登记（S1 样板 spec 的服务余项）

所有线格式取自厂商文档（2026-11-11，文档示例），未用真实凭证录制。缺凭证时 skip 并写入 `skipped.tsv`，验收行保持"实现中"。凭证见 G16。

| 用例 | 变量 | 说明 |
|---|---|---|
| groq `audio/transcriptions` 与 `audio/speech` | `LITELLM_TEST_GROQ_API_KEY` | multipart 字段集，默认 `json` 响应无时长与用量，`verbose_json` 才带 `duration`；speech 响应格式文档写 wav 而默认值是 mp3，字节验收确认 |
| mistral `audio/transcriptions` | `LITELLM_TEST_MISTRAL_API_KEY` | 请求是否为 multipart、响应 `usage.prompt_audio_seconds` 的真实字节，以便决定是否用 hook 读取 |
| xai `/stt` 与 `images/generations` | `LITELLM_TEST_XAI_API_KEY` | `/stt` 的字段顺序要求（选项字段在 `file` 之前）与 `duration`；图片同步响应是否带用量；目录价缺口见设计 E-P5T18-4 |
| together_ai `rerank` | `LITELLM_TEST_TOGETHER_AI_API_KEY` | 响应 `usage` 的字段与计费单位（文档未写），决定是否改读 `usage.prompt_tokens` |
| fireworks_ai `responses` | `LITELLM_TEST_FIREWORKS_AI_API_KEY` | 响应 `usage` 字段名（文档写 `prompt_tokens`，OpenAI 形是 `input_tokens`），spec 声明 `usage.unreadable = "estimated"`（UD-21）：读不到时按准入上界结算，录制后改回 `malformed` 并固定字段名；另核对流式事件、`store=false` 是否被接受 |
| fireworks_ai `rerank`、mistral `tts` 与 `mod` | 无 | 线格式不是引擎的 OpenAI 或 Cohere 形，转 S2（Task 19），随该任务登记 |

## 33. P5 Task 18 登记（xai 图片输出价覆盖，E-P5T18-5）

| 用例 | 变量 | 说明 |
|---|---|---|
| xai `images/generations` 的计费 | `LITELLM_TEST_XAI_API_KEY` | `scripts/schema.sql` 修订 0 的覆盖价 `grok-imagine-image` 0.02、`grok-imagine-image-2.0` 0.04（来源 https://docs.x.ai/docs/models，取数 2026-11-11，页面抓取两次对 `grok-imagine-image` 是否列价的摘要不一致，需人工核对）待核对，并核对目录里 2.0 的 0.06 与官方页面 0.04 哪个是实际扣费。其余 xai 图片模型页面未列价，保持失败关闭 |

## 34. P5 Task 19 登记（首批原生服务：fireworks_ai rerank、mistral tts 与 moderations）

线格式取自厂商文档（2026-11-11，文档示例），未用真实凭证录制。缺凭证时 skip，验收行保持"实现中"。

| 用例 | 变量 | 说明 |
|---|---|---|
| fireworks_ai `rerank` | `LITELLM_TEST_FIREWORKS_AI_API_KEY` | 响应 `data` 与 `usage.prompt_tokens` 的真实字节，`documents` 对象形是否被拒，`task` 字段是否被接受 |
| mistral `audio/speech` | `LITELLM_TEST_MISTRAL_API_KEY` | `voice_id` 必填性、响应 `audio_data` 的 base64 变体（标准或 URL 安全）与是否带用量，`response_format` 的缺省值 |
| mistral `moderations` | `LITELLM_TEST_MISTRAL_API_KEY` | 响应是否带 `usage`，类别集合，`input` 为数组时的 `results` 对应关系 |

## 35. P5 Task 19a 登记（mistral 的 OCR、files 与 batches）

线格式取自厂商文档（2026-11-11，文档示例），未用真实凭证录制。缺凭证时 skip，验收行保持"实现中"。

| 用例 | 变量 | 说明 |
|---|---|---|
| mistral `ocr` | `LITELLM_TEST_MISTRAL_API_KEY`、`LITELLM_TEST_MISTRAL_OCR_MODEL` | `usage_info.pages_processed` 与内联 PDF 实际页数的对照，`doc_size_bytes` 的含义 |
| mistral `files` | `LITELLM_TEST_MISTRAL_API_KEY` | `purpose=batch` 上传的响应（`bytes` 文档示例为 null），`expires_after[...]` 字段是否被忽略或拒绝（上游用 `expiry`），删除不存在文件的状态码，下载内容是否为原始字节 |
| mistral `batch/jobs` | `LITELLM_TEST_MISTRAL_API_KEY` | `model` 是否必填，`timeout_hours` 取值范围，输出文件的行格式（是否带 `response.status_code` 与 `response.body.usage`，文档未写），取消已结束任务的状态码（实现按 409 读作已结束），`CANCELLATION_REQUESTED` 之后是否总以 CANCELLED 结束 |

## 36. P5 Task 19c 登记（deepseek 的 search，E-P5T19-8）

线格式取自厂商文档（2026-11-11，文档示例），未用真实凭证录制。缺凭证时 skip，验收行保持"实现中"。

| 用例 | 变量 | 说明 |
|---|---|---|
| deepseek `v1/tools/search` | `LITELLM_TEST_DEEPSEEK_API_KEY` | 响应 `results` 的真实字节，空结果是否确实不计费（文档写只有非空结果的 200 计费，对账余额变化确认），`count` 上限 50 与 `query` 128 字符上限的拒绝状态码，`localization` 之外的未知字段是否被忽略 |

## 37. P5 Task 19b 登记（xai 的 batch、video、files 已实现，realtime 与 search 未实现，E-P5T19-10）

线格式取自厂商文档（2026-11-12，docs.x.ai 的 batch API、video generation、managing files 页，文档示例，未用真实凭证录制）。缺凭证时 skip，验收行保持"实现中"。用户裁定：未实测的线格式事实登记待验，不编造计费数字，读不到的用量按准入上界结算（ContractEstimated），未知形状失败关闭。

| 用例 | 变量 | 说明 |
|---|---|---|
| xai batch | `LITELLM_TEST_XAI_API_KEY` | `POST /v1/batches` 带 `input_file_id` 时 JSONL 每行 `custom_id`、`method`、`url`、`body` 是否被接受（文档只在一句话里提到），创建后 `num_requests` 何时从 0 变为真实值（翻译器把 `num_requests == 0` 读作进行中），取消已结束批次的状态码（实现按 409 读作已结束），`:cancel` 之后 `num_cancelled` 是否使状态读作 cancelled，结果行 `batch_result.response` 的键是否恒为一个类型名（`chat_get_completion`、`responses` 等，其余形状不计费），`limit` 上限，`pagination_token` 是否在最后一页缺失或为空 |
| xai batch 追加请求 | 同上 | 文档的 `POST /batches/{id}/requests`（`batch_requests` 数组）没有对应的规范客户端操作（OpenAI 形的 batch 只有 `input_file_id`），未实现，等到有承接的端点再接 |
| xai video | 同上 | `POST /v1/videos/generations` 的 `duration` 1 至 15 与 `resolution` 480p、720p、1080p 之外的拒绝状态码，`expired` 是否真的作为 `status` 返回，失败与过期任务是否计费（文档未写，实现不计任何秒数），完成后的 `video.url` 有效期，轮询响应没有分辨率所以计费档位取 `auto`（价格表是否有该档待查），`respect_moderation` 为 false 时是否计费 |
| xai files | 同上 | 用户裁定写的是只承接上传与删除、拒绝 retrieve 与 content，但 2026-11-12 的 managing files 页写明 `GET /v1/files/{id}` 与 `/content` 存在，实现按文档保留四个操作。`expires_after` 在原始 HTTP 示例是秒数，OpenAI SDK 示例是 anchor 加 seconds 对象，实现沿用括号字段 `expires_after[anchor]`、`expires_after[seconds]`，需实测哪种被接受 |
| xai realtime（未实现） | 同上 | `response.done` 的 usage 载荷与单位文档未写，用 live 抓取的真实帧确定读取位置，之前不实现 |
| xai search（未实现） | 同上 | 没有独立的搜索端点，Live Search 与 server-side tools 的次数不可界定，不实现 |

## 38. P5 Task 20 登记（azure 的 deployment 路径，azure_ai 的剩余端点）

azure 的模型级端点（images generations 与 edits、audio transcriptions、translations、speech）改走 `/openai/deployments/{deployment}/...?api-version=`，路径与必填 api-version 取自微软 GA 参考页与 gpt-image 页（2026-11-12，文档示例，未用真实凭证录制）。v1 页（`/openai/v1/`）只展示了 generations 的 `api-version=preview`，没有 edits 的 v1 路径，所以选择 deployment 路径。资源级端点（files、batches、fine_tuning、vector_stores、assistants、containers、evals、video、realtime）保持 `/openai/v1`。

| 用例 | 变量 | 说明 |
|---|---|---|
| azure 模型级端点 | `LITELLM_TEST_AZURE_OPENAI_ENDPOINT`、`LITELLM_TEST_AZURE_OPENAI_API_KEY` | 每个端点在 deployment 路径与默认 `api-version` 下的真实状态码，`2025-02-01-preview` 是否被 images 与 audio 接受，speech 的流式格式 |
| azure Azure AD 主机钉死 | `LITELLM_TEST_AZURE_AD_TOKEN` | `.openai.azure.com`、`.services.ai.azure.com` 之外的主机一律拒绝，真实资源上的 bearer 是否被所有模型级与资源级端点接受 |
| azure_ai rerank（Task 20b，已实现，路径待核对） | `LITELLM_TEST_AZURE_AI_ENDPOINT`、`LITELLM_TEST_AZURE_AI_API_KEY` | `cohere-rerank*` 部署发往 `{resource}/providers/cohere/v2/rerank`，微软官方页只写 Foundry 暴露 Cohere 的 `v2/rerank`，路径、是否需要 `api-version`、api-key 头与 `meta.billed_units.search_units` 只见于第三方文档，待 live 核对，读不到用量时按准入上界结算 |
| azure_ai ocr（Task 20b，已实现，路径待核对） | 同上 | `mistral-document-ai*` 部署发往 `{resource}/providers/mistral/azure/ocr`，路径（第三方称）、请求体与 `usage_info.pages_processed` 官方页均未写，待 live 核对 |
| azure_ai img、imgedit（Task 20b，仅 gpt-image 已实现） | 同上 | `gpt-image*` 走 `{resource}/openai/deployments/{model}/images/generations 或 edits?api-version=`（默认 `2025-04-01-preview`，微软页示例主机为 `.openai.azure.com`，Foundry 主机 `.services.ai.azure.com` 是否接受该路径待核对）。flux 与 MAI 的线格式未记录，现一律拒绝，variation 无依据，一律拒绝 |
| azure_ai vs（Task 20b，2026-12-05 已按 Python 参考实现，见 §109） | 同上 | 参考实现是 Azure AI Search 的线格式，官方文档未核对，且没有对应的 `SpecService`，不发明，保持未实现 |
| azure_ai resp（Task 20b，仅 Azure 销售的模型已实现） | 同上 | 路径 `{resource}/openai/v1/responses?api-version=preview`，微软页示例主机为 `.openai.azure.com`，`.services.ai.azure.com` 是否接受、是否需要 `api-version`、usage 字段名待核对。非 Azure 销售的模型（claude、deepseek、llama、gpt-oss 等）一律拒绝 |
| azure_ai chat 的输出上限参数名（E-P5T20-7，UD-38） | `LITELLM_TEST_AZURE_AI_ENDPOINT`、`LITELLM_TEST_AZURE_AI_API_KEY` | `gpt-5*` 与 o 系列部署在 Foundry `/models/chat/completions` 上是否接受 `max_completion_tokens` 并拒绝 `max_tokens`，其余模型是否接受 `max_tokens` 而拒绝 `max_completion_tokens` |
| azure_ai Cohere embed 批上限（E-P5T20-7，UD-40） | 同上 | `Cohere-embed-*` 在 Foundry `/models/embeddings` 上超过 96 条是否被拒，96 来自 Cohere 官方 Embed 参考页（2026-11-14），微软页未读到逐字句子 |

## 39. P5 Task 21a 登记（bedrock 的 rerank、img、imgedit、resp、stt、rt 已实现，E-P5T21-1 至 E-P5T21-4）

线格式取自 AWS 文档（2026-11-12，Rerank API 页、Nova Canvas 请求结构页、bedrock-mantle 的 Responses 页、Bedrock 定价页，文档示例，未用真实凭证录制）。缺凭证时 skip，验收行保持"实现中"

| 用例 | 变量 | 说明 |
|---|---|---|
| bedrock rerank | `LITELLM_TEST_BEDROCK_*`（SigV4 或 `AWS_BEARER_TOKEN_BEDROCK`） | 主机 `bedrock-agent-runtime.{region}.amazonaws.com` 与 SigV4 签名名 `bedrock`（文档页未直接写签名名，取自 botocore 的 `signingName`，待核对），`numberOfResults` 是否可省略（实现总是发送），响应是否分页（`nextToken` 现被忽略并记 debug 日志，只返回首页），一个 query 的 100 个文档块与 500 或 512 token 的切块上限（定价页 Cohere 写 500、自管知识库一节写 512，实现取小者 500 作上界），响应没有计费字段所以按请求算出的 query 数结算（Estimated），对账账单确认 |
| bedrock img | 同上 | Titan Image Generator 与 Nova Canvas 的 `TEXT_IMAGE` 请求体取自 Nova 页（Titan 页未单独核对，实现假定同形），`numberOfImages` 上限、被 RAI 拦截的图是否计费（实现只按返回的图计费），`images` 与 `error` 同时出现时的状态码，Stability 与其他图像模型的线格式未核对，一律拒绝 |
| bedrock imgedit | 同上 | 只实现 `INPAINTING`，遮罩由非标准字段 `mask_prompt`（`maskPrompt`）给出。OpenAI 的 alpha 遮罩与 Nova 的黑白遮罩不能不解码图片就互转，`mask` 文件一律拒绝。OUTPAINTING、BACKGROUND_REMOVAL、IMAGE_VARIATION、虚拟试穿未实现，variations 端点一律拒绝，待用户裁定遮罩语义 |
| bedrock resp | 同上（Bedrock API key） | `POST {bedrock-runtime}/openai/v1/responses`，OpenAI 形，Bearer Bedrock API key。SigV4 在文档中支持 HTTP 请求，但共享引擎只承载头部凭证，SigV4 部署现被拒绝（Auth），待裁定是否另写原生 SigV4 路径。`max_output_tokens` 是否被强制执行页面未写，按未强制处理（硬预算下不可界定）。GPT OSS 在 runtime 端点不支持 Responses（页面明示），一律拒绝 |
| bedrock stt（live 欠账） | 同上（SigV4） | [用户裁定 2026-12-04：按 Python 参考以 Converse 转写实现，按音频秒计费，无价拒绝]。线格式取自参考 `a713ed6bab:litellm-rust/crates/llms/src/bedrock/audio_transcription/mod.rs` 及其测试（`POST /model/{id}/converse`，audio 块加固定指令，回复只取 text 块），未用真实凭证录制；待核对：voxtral 是否接受 Converse audio 块与四种格式、单次音频大小上限（网关只设 25 MiB 读取上限）、`mistral.voxtral-*` 以外有无音频输入模型。计费欠账：目录的 voxtral 行只有 token 价（mode chat），没有 `input_cost_per_second`，准入按 `price_missing` 拒绝，上线前须补每秒价 |
| bedrock rt（live 欠账） | 同上（SigV4，Nova Sonic 已开通的区域） | [用户裁定 2026-12-04：按 Python 参考实现 Nova Sonic，官方 SDK 双向流]。传输 `aws-sdk-bedrockruntime =1.153.0` 的 `invoke_model_with_bidirectional_stream`，事件形状取自参考 `litellm/llms/bedrock/realtime/transformation.py` 及其测试，测试用脚本化的事件流，未录制；待核对：`usageEvent` 字段（`totalInputTokens`、`details.total.{input,output}.{speechTokens,textTokens}`）为会话累计值、`additionalModelFields` 的 `generationStage`、`userSpeechStart/End` 事件是否存在、无客户端音频时 ready 触发音频是否仍需要。[用户裁定 2026-12-05：去掉 `amazon.nova-sonic-v1:0`，只承接 `amazon.nova-2-sonic-v1:0`（目录有其价格行），原 v1 无价计费欠账随之关闭] |

## 40. P5 Task 21b 登记（bedrock 的 batch、files、vs，设计步骤已做，未实现，E-P5T21-5）

下列事实取自 AWS 文档（2026-11-12，CreateModelInvocationJob、GetModelInvocationJob 与 Format and upload your batch inference data 三页，文档示例，未录制）

| 用例 | 变量 | 说明 |
|---|---|---|
| bedrock batch | `LITELLM_TEST_BEDROCK_*`、`LITELLM_TEST_BEDROCK_BATCH_ROLE_ARN`、`LITELLM_TEST_BEDROCK_S3_BUCKET` | 控制面 `POST /model-invocation-job`（主机 `bedrock.{region}.amazonaws.com`，签名名 `bedrock`），必填 `jobName`、`modelId`、`roleArn`、`inputDataConfig.s3InputDataConfig.s3Uri`、`outputDataConfig.s3OutputDataConfig.s3Uri`，可选 `modelInvocationType`（`InvokeModel` 或 `Converse`）、`timeoutDurationInHours`（24 至 168）、`clientRequestToken`。轮询 `GET /model-invocation-job/{jobIdentifier}`，状态 `Submitted`、`Validating`、`Scheduled`、`InProgress`、`Completed`、`PartiallyCompleted`、`Failed`、`Stopping`、`Stopped`、`Expired`，计数 `totalRecordCount`、`processedRecordCount`、`successRecordCount`、`errorRecordCount`。输入是 S3 上的 `.jsonl`，每行 `{recordId, modelInput}`，`modelInput` 随 `modelInvocationType` 取 InvokeModel 体或 Converse 体，输出在 S3 的 job 目录，行内含 `modelOutput`。待核对：停止作业的路径与状态码，输出文件名与行内 usage 字段（页面未给出，需录制），批量折扣是否在价格目录中，`roleArn` 与桶由谁配置 |
| bedrock files（未实现） | 同上 | Bedrock 没有 Files API，文件只能是 S3 对象，需要 S3 的 SigV4（签名名 `s3`）PUT、GET、DELETE 与桶配置，且客户端给出的 `s3://` 不得直接发往上游 |
| bedrock vs（未实现） | 同上 | 没有对应的官方线格式：OpenAI 向量库与 Bedrock 知识库（控制面 CreateKnowledgeBase 需要嵌入模型与存储配置）、S3 Vectors 不是一一映射，不发明 |

## 41. P5 Task 22a 登记（vertex_ai 的 rerank、img、tts、stt 已实现，imgedit 未实现，ocr 豁免，字符计价已裁定，E-P5T22-1 至 E-P5T22-3）

下列事实取自 Google Cloud 文档（2026-11-12，`rankingConfigs.rank`、排序 API 概览、Imagen 生成与编辑页，文档示例，未录制）

| 用例 | 变量 | 说明 |
|---|---|---|
| vertex rerank | `LITELLM_TEST_VERTEX_*`，可选 `LITELLM_TEST_VERTEX_RANKING_LOCATION` | `POST https://discoveryengine.googleapis.com/v1/projects/{project}/locations/global/rankingConfigs/default_ranking_config:rank`，模型 `semantic-ranker-default-004`、`semantic-ranker-fast-004` 或 `@latest`。待核对：一个计费 query 对应多少 records（实现按每 100 条一个 query 的保守上界，页面未写，价目页取回为空），项目字段是项目编号还是项目 id 都被接受，`us` 与 `eu` 位置的主机前缀，分数是否恒在 0 到 1 |
| vertex img | 同上 | `predict` 请求 `instances[{prompt}]`、`parameters{sampleCount 1 至 4, aspectRatio}`，响应 `predictions[{bytesBase64Encoded, mimeType, raiFilteredReason, prompt}]`。待核对：被安全过滤的预测是否计费（实现不计数），`raiFilteredReason` 在默认参数下是否返回（页面说需 `includeRaiReason`，因此全部被过滤时可能只得到空 predictions，实现按 malformed 处理），Imagen 4 的 `imagen-4.0-generate-001` 价格目录条目缺失，需要覆盖价 |
| vertex imgedit（未实现） | 同上 | `imagen-3.0-capability-001` 的 `referenceImages`（`REFERENCE_TYPE_RAW`、`REFERENCE_TYPE_MASK`）、`editMode`、`editConfig.baseSteps`，文档标注该模型 2026-06-30 下线并建议改用 `gemini-2.5-flash-image`。问题：是否仍为已下线模型实现 predict 编辑，还是把编辑改走 Gemini 图像输出（generateContent，归 Task 22c 的 gemini 形态）。遮罩语义与 Bedrock 同样不能不解码图片就互转 |
| vertex tts（已实现，用户裁定 2026-12-04） | 同上 | `POST https://texttospeech.googleapis.com/v1/text:synthesize`，模型 `chirp`，请求 `input{text}` 或 `input{ssml}`、`voice{languageCode,name}`、`audioConfig{audioEncoding,speakingRate}`，头 `x-goog-user-project`，响应 `audioContent`（base64）。用例 `infra_providers::google::vertex_audio::*` 只证明请求形态与读取文档形状（doc example, not recorded）。待核对：真实服务账号令牌（cloud-platform）被接受，`x-goog-user-project` 是否必需，aac 映射为 MP3 时上游实际编码，计费字符是否含 SSML 标记（实现按输入全部字符计数），`chirp` 之外的音色名在 chirp 价下是否同价 |
| vertex stt（已实现，用户裁定 2026-12-04） | 同上 | `POST https://{location}-speech.googleapis.com/v2/projects/{project}/locations/{location}/recognizers/_:recognize`（`global` 为 `speech.googleapis.com`），模型 `chirp_2`、`chirp_3`，内联 `content` 上限 10 MiB。待核对：响应 `metadata.totalBilledDuration` 是否恒返回及其取整粒度（实现读到即以它结算 Upstream，缺失按网关估算），`languageCodes: ["auto"]` 是否被 chirp_2 接受，chirp 模型可用区域 |
| vertex ocr（豁免：不适用，用户裁定 2026-12-04） | 同上 | 无可用线格式，不实现。原记录：Mistral OCR 的 Vertex 页（`partner-models/mistral-ocr`）当前返回 404，无法核对 rawPredict 路径与 `usage_info.pages_processed`，Document AI 是处理器形态（`processors/{id}:process`）。问题：承接哪一种，目录里只有 `vertex_ai/mistral-ocr-2505`（每页 0.0005）与 `deepseek-ocr-maas` |
| vertex 字符计价聊天（已裁定 2026-12-04） | 同上 | 目录同时有 token 价时按 token 结算，只有字符价的模型在准入以 `price_missing` 拒绝，网关不估算字符数（用例 `a_character_priced_chat_model_settles_by_tokens_and_a_character_only_one_is_refused`）。无 live 待核对项 |

## 42. P5 Task 22b 登记（vertex_ai 的 video、files、batch、ft 已实现，vs 未实现，E-P5T22-4 至 E-P5T22-7）

下列事实取自 Google Cloud 文档与 discovery 文档（2026-11-12，Veo 文本生成视频页、`predictLongRunning` 与 `fetchPredictOperation` 参考页、Vertex AI v1 discovery 的 `BatchPredictionJob` 与 `TuningJob`、Gemini 批量推理页、监督微调数据集页、storage v1 discovery，文档示例，未录制）。缺凭证时 skip，验收行保持"实现中"。用户裁定：未实测的线格式事实登记待验，不编造计费数字，读不到的用量按准入上界结算，未知形状失败关闭。

| 用例 | 变量 | 说明 |
|---|---|---|
| vertex video | `LITELLM_TEST_VERTEX_*` | `predictLongRunning` 的 `durationSeconds` 键名与类型（官方页只写取值 4、6、8 而不写键名，社区实现写 `durationSeconds`，有的以字符串发送），`resolution` 仅 Veo 3 系有效（Veo 2 收到会怎样），不发送 `storageUri` 时视频字节所在字段 `bytesBase64Encoded`（官方页只写字节随响应返回，字段名取自社区实现），响应体积上限（实现按 64 MiB 读取），被安全过滤时 `raiMediaFilteredCount` 与 `videos` 为空的形状以及是否计费（实现读作 Failed，计费由部署的 `failed_job_billing` 声明），已完成作业是否按请求秒数、是否含音频分档计费（实现按请求秒数在其分辨率档位计），`4k` 档位在目录里是否叫 `2160p`，取消操作没有文档支撑故 501 拒绝，`fetchPredictOperation` 对不存在操作的状态码（实现按 404 读作 NotFound） |
| vertex files（GCS） | `LITELLM_TEST_VERTEX_*`、`LITELLM_TEST_VERTEX_GCS_BUCKET` | 部署参数 `gcs_bucket`，网关对象全在 `litellm/` 下。待核对：`cloud-platform` 令牌对 `storage.googleapis.com` 的简单上传、`alt=media` 读取、删除、`prefix` 列出的真实状态码（storage v1 discovery 的范围列表含 `cloud-platform`），对象元数据 `size` 为字符串，Vertex 服务代理对该桶的读写权限由运营方授予，64 MiB 的缓冲与读取上限是否够用 |
| vertex batch | 同上 | 输入行 `{"request": ...}` 与 `request.labels.litellm_row` 是否被接受（`labels` 是 generateContent 的字段，页面没写批量行是否允许），输出行 `request` 是否原样回显 `labels`（实现靠它把输出行配回自定义 id，缺失即失败关闭），输出行 `status` 成功时的取值（实现把空字符串、null、缺失读作成功，非空读作失败），输出目录布局（页面未写，实现假定输出前缀下的时间戳子目录里有 `.jsonl` 对象，并只读 `.jsonl`），输出是否按输入顺序，已结束作业取消的状态码（实现按 400 与 409 读作已结束），`PAUSED` 与 `PARTIALLY_SUCCEEDED` 的语义（实现读作运行中与已完成），失败或过期作业是否对已完成行计费（实现有成功行就给出输出文件并按行用量结算），`completionStats` 计数是否含未完成行，作业 `name` 是否总是 `projects/{p}/locations/{l}/batchPredictionJobs/{id}`，`displayName` 的长度与字符限制，同一部署跨区域的作业，批量折扣在目录里的 `_batches` 档价格键 |
| vertex ft | 同上 | `tuningJobs` 请求的 `epochCount` 为数字还是 int64 字符串，`hyperParameters` 是否允许只给其一，`trainingDatasetUri` 与 Gemini 3 之后必须用 `rep` 多区域端点（页面写明，实现用部署的基址，运营方需把基址配成对应端点），监督微调数据集的 `systemInstruction` 与 `contents` 形状（页面核对），`totalBillableTokenCount` 是否为单个 epoch 的计费 tokens 以及总计费 tokens 是否等于它乘以 epoch 数（定价口径，文档页没有直接写，实现据此给 `Tokens`），未指定 `epochCount` 时回显的 `supervisedTuningSpec.hyperParameters.epochCount` 是否存在（不存在则作业不结算），`tuningDataStats` 是否只在作业成功后才有，`startTime` 是否标志进入过训练，取消已结束作业的状态码（实现按 400 与 409 读作已结束），`PARTIALLY_SUCCEEDED` 在微调里是否出现（实现读作运行中） |
| vertex vs（未实现） | 同上 | 没有官方一一映射：OpenAI 向量库与 Vertex 的 RAG Engine（归 P9）和 Vector Search（索引加端点）不是同一种资源，不发明 |

## 43. P5 Task 22c 登记（gemini 的 files 与 batch 已实现，img、imgedit、stt、tts、video、vs 未实现，E-P5T22-8 至 E-P5T22-10）

下列事实取自 Gemini API 文档与 v1beta discovery 文档（2026-11-12，批量模式页、Files API 页、discovery 的 `files`、`batches`、`GenerateContentBatch`、`BatchStats`、`File`，文档示例，未录制）。缺凭证时 skip，验收行保持"实现中"。用户裁定：未实测的线格式事实登记待验，不编造计费数字，读不到的用量按准入上界结算，未知形状失败关闭。

| 用例 | 变量 | 说明 |
|---|---|---|
| gemini files | `LITELLM_TEST_GEMINI_*` | 可续传上传的两步协议（页面写明的头），第一步响应头 `x-goog-upload-url` 的真实形状（实现接受与基址同主机、路径为 `/upload/v1beta/files` 或 `/resumable/upload/v1beta/files` 的绝对或相对地址，其余失败关闭），批量输入文件的 `Content-Type`（实现发 `application/jsonl`，页面的 SDK 示例写 `jsonl`），第二步是否需要 API key 头（页面示例不带，实现带，同主机故无泄漏风险），`File.state` 的 `ACTIVE` 之前创建批次是否被拒，`sizeBytes` 为字符串，`source` 取值 `GENERATED` 是否就是批量结果文件的来源，已删除文件的 get 与 delete 状态码（实现按 404 读作 NotFound 与 AlreadyGone），48 小时保留期到后的行为 |
| gemini batch | 同上 | `batchGenerateContent` 请求体键名（页面示例 snake_case，实现发 camelCase），输入行 `{"key", "request"}` 中 `generation_config` 与 camelCase 键的混用，应答里批次对象在 `metadata` 还是顶层（页面两处都有），状态前缀 `BATCH_STATE_` 与 `JOB_STATE_`（实现两者都读），结果文件名所在字段（页面写 `response.responsesFile` 与 `dest.fileName`，discovery 写 `output.responsesFile`，实现按 `response.responsesFile`、`response.output.responsesFile`、`output.responsesFile`、顶层 `output.responsesFile` 的顺序取第一个），结果行是否带 `key` 且是否按输入顺序，结果行失败时的键名（实现读 `error`，非空即失败），`batchStats` 的计数是否含未完成行，已结束批次的取消状态码（实现按 400 与 409 读作已结束），取消失败或过期的作业是否仍给出结果文件与对已完成行计费（实现有文件就按行用量结算，没有文件且成功数明确为 0 才结算为零），批次名的字符集与长度（实现按小写字母、数字、`-`，至多 64），批量折扣的 `_batches` 档价格键，下载地址 `/download/v1beta/{name}:download?alt=media` 对批量结果文件的真实行为与体积上限（实现按 256 MiB 读取） |
| gemini img、imgedit、video（未实现） | 同上 | Imagen 与 Veo 3.1 Preview 已在 Gemini API 下线（2026-11-12 页面），替代路径是 Interactions API 或 `generateContent` 的图像输出，没有核对过的 `generateContent` 请求与用量字段，图像输出按 token 计价，不发明 |
| gemini stt、tts（未实现） | 同上 | 语音页只给 Interactions API 的写法，`generateContent` 的请求体与响应音频部件未核对，OpenAI 转写与语音接口到 Gemini 的映射待裁定 |
| gemini vs（未实现） | 同上 | File Search store 不是 OpenAI 向量库的一一等价物，不发明 |

## 44. P5 Task 23 登记（anthropic 的 files 与 cohere 的 rerank 已实现，anthropic 的 batch 与 cohere 的 ocr 未实现，E-P5T23-1 至 E-P5T23-4）

下列事实取自 Anthropic 与 Cohere 文档（2026-11-12，Files API 页、Message Batches 参考页与批量处理页、Cohere v2 rerank 参考页，文档示例，未录制）。缺凭证时 skip，验收行保持"实现中"。用户裁定：未实测的线格式事实登记待验，不编造计费数字，读不到的用量按准入上界结算，未知形状失败关闭。

| 用例 | 变量 | 说明 |
|---|---|---|
| anthropic files | `LITELLM_TEST_ANTHROPIC_*` | `POST /v1/files` 的表单字段 `expires_in_seconds` 与 `file`（页面 curl 示例只有 `file`，参考页写明 `expires_in_seconds`），`Content-Type` 部件头可省（页面写明省略时自动检测），响应 `expires_at` 为 RFC 3339 或 null，`downloadable` 为假的文件下载返回 400（页面写明，实现读作 BadRequest），`content` 请求带 `Accept: application/json` 头是否被接受（实现沿用技能请求的头），过期文件的 404，工作区隔离（同一个 key 能读该工作区的全部文件，归属由网关的文件托管资源决定），OpenAI `purpose` 为 `user_data` 与 `vision` 的映射是设计裁定，待用户确认，64 MiB 缓冲上限与读取上限（Files API 上限 500 MB） |
| cohere rerank | `LITELLM_TEST_COHERE_*` | v2 请求体字段（`documents` 只收字符串，`top_n`、`max_tokens_per_doc`，页面不写 `return_documents`，网关回填），`meta.billed_units` 中 `search_units` 与 `input_tokens` 是否会同时出现（实现只计 `search_units`），v5 模型是否按 tokens 计价而目录价是 `input_cost_per_query`，search unit 的计数定义（页面未写，旧文档写一个查询最多 100 篇文档且超过 500 tokens 的文档切块计数，实现的上界按 `ceil(documents/100)`），`max_tokens_per_doc` 的截断是否影响计费，`relevant_spans` 与 `priority` 未转发，`rerank-v5.0-*` 的目录价键 |
| anthropic batch（已实现，用户裁定 2026-11-13，待验项见 §45） | 同上 | 批次创建需要内联全部请求，Files API 不能读回上传文件，网关保存上传时校验过的输入行，见设计 E-P5T23-1。已核对的线格式：`processing_status` 为 `in_progress`、`canceling`、`ended`，`request_counts` 的五个键，结果 JSONL 行与四种 `result.type`，`results_url` 的形态未核对（实现不跟随，按 id 派生 `/v1/messages/batches/{id}/results`），批次折扣 50% 对应目录的 `_batches` 档 |
| cohere ocr（未实现） | 同上 | 官方文档站没有 OCR 端点，不发明 |

## 45. P5 Task 21b 登记（bedrock 的 batch 与 files，E-P5T21-6，用户裁定 2026-11-12，vs 不实现）

下列事实取自 AWS 文档（2026-11-12，Format and upload your batch inference data、View the results of a batch inference job、CreateModelInvocationJob、GetModelInvocationJob、StopModelInvocationJob，文档示例，未录制）。缺凭证时 skip，验收行保持"实现中"。用户裁定：未实测的线格式事实登记待验，不编造计费数字，读不到的用量按准入上界结算（ContractEstimated），未知形状失败关闭，客户端给出的 `s3://` 地址从不发往上游。

| 用例 | 变量 | 说明 |
|---|---|---|
| bedrock s3 files | `LITELLM_TEST_BEDROCK_*`、`LITELLM_TEST_BEDROCK_S3_BUCKET` | 部署参数 `s3_bucket_name`（裁定 25，2026-12-04，原名 `s3_bucket`；不含 `.`）。待核对：SigV4 签名名 `s3` 时路径只编码一次、不规范化、带 `x-amz-content-sha256`（S3 的 SigV4 要求，AWS SDK 的做法，未对真实 S3 验证），virtual-hosted 地址 `{bucket}.s3.{region}.amazonaws.com`（中国区 `.cn`），PutObject、GetObject、DeleteObject、HeadObject 与 ListObjectsV2 的真实状态码与响应头（实现读 `content-length`，缺对象按 404 读作 NotFound 与 AlreadyGone），ListObjectsV2 的 XML 标签 `Key`、`IsTruncated`、`NextContinuationToken`，默认加密为 SSE-KMS 的桶（网关不发 SSE 头），64 MiB 缓冲与读取上限 |
| bedrock batch | `LITELLM_TEST_BEDROCK_*`、`LITELLM_TEST_BEDROCK_BATCH_ROLE_ARN` | 部署参数 `role_arn`。控制面主机 `bedrock.{region}.amazonaws.com` 的 `POST /model-invocation-job` 请求体键名与 `s3InputFormat: "JSONL"`、`modelInvocationType: "Converse"` 的取值（官方页写 `InvokeModel` 或 `Converse`），`clientRequestToken` 的格式（`[a-zA-Z0-9]{1,256}(-*[a-zA-Z0-9]){0,256}`），响应 `jobArn` 的形态，`recordId` 的取值与长度限制（页面只写 string，示例是 11 字符，实现写 11 位补零行号），输出文件名与目录层级（页面写每个输入文件有一个输出文件，实现读输出前缀下全部以 `.jsonl.out` 结尾的对象，不读 `manifest.json.out`），输出行 `modelOutput` 在 Converse 类型下是否带 `usage`（页面写格式与 Converse 响应体一致），输出顺序不保证，`PartiallyCompleted` 的输出是否完整可读（实现读作已完成），`Stopped` 的输出文件是否存在（实现有成功行才给出），停止已结束作业的状态码（实现按 400 读作已结束），失败或过期作业是否对已完成行计费（实现有成功行就按行用量结算），批量折扣的 `_batches` 档价格键，`jobIdentifier` 用 12 位标识与 ARN 的等价性 |
| bedrock vs（未实现） | 同上 | 没有官方一一映射，不发明 |

## 46. P7 Task 1 登记（sandbox 数据库角色权限）

| 事项 | 说明 |
|---|---|
| `infra_postgres::schema::sandbox_privileges_split_between_runner_and_gateway_roles` | 需要测试账号具备 `CREATEROLE`（或超级用户）。用例创建名带随机后缀的一次性角色，重放 `schema.sql` 末尾的授权块，断言 runner 角色读 `credentials` 被拒、网关角色写 `sandbox.instances` 与读底表被拒、只读视图可读。本机测试账号不具备，local 模式 skip 并写 `skipped.tsv`，release 与 record 模式失败。OD-14 |

## 47. P7 Task 9 登记（MCP 会话的 Redis Cluster 用例）

| 事项 | 说明 |
|---|---|
| `infra_redis::mcp::{cluster_claim_publish_and_index_steps_do_not_crossslot,cluster_create_append_and_enforce_cap_run_on_three_slots}` | 需要 `LITELLM_TEST_REDIS_CLUSTER_URLS`（G7）。用例在集群客户端上跑会话创建、`claim_stream`、经典发布订阅的 `Revoke`、事件追加、按组织列表与 `enforce_cap`，断言没有 `CROSSSLOT`。local 模式 skip 并写 `skipped.tsv`，release 与 record 模式失败。E-T9-2：分片发布订阅在 redis-rs 1.8.1 不可用，实例消息走经典发布订阅，集群消息广播代价在该环境首次运行时一并核对 |

## 48. P7 Task 10 登记（上游 MCP 客户端的公共 server 联调）

| 事项 | 说明 |
|---|---|
| `infra_mcp::upstream::live_public_server_roundtrip` | 需要 `LITELLM_TEST_MCP_PUBLIC_URL`（一个公共 streamable HTTP MCP server，无需认证）。用例以 `ProtocolPin::Auto` 经 `UrlPolicy::public_only` 连接并 `tools/list`。local 模式 skip 并写 `skipped.tsv`，release 前（E-LIVE-1）必须由用户提供 URL 后跑通。 |

## 49. P7 Task 12 登记（上游 OAuth client_credentials 的 Keycloak 联调）

| 事项 | 说明 |
|---|---|
| `infra_mcp::oauth::keycloak_client_credentials_roundtrip` | 需要 `LITELLM_TEST_KEYCLOAK_URL`、`..._ADMIN_USER`、`..._ADMIN_PASSWORD`（G9）。用例在 `lgwtest-` 前缀的 realm 中创建 confidential client，经 `TokenSource` 取 `client_credentials` 令牌并校验 `token_type`、`expires_in` 与缓存命中。local 模式 skip 并写 `skipped.tsv`，release 前必须在 Keycloak 可用后跑通。 |

## 50. P7 Task 13 登记（上游 OAuth 授权码流程的 Keycloak 联调）

| 事项 | 说明 |
|---|---|
| `infra_mcp::oauth::keycloak_authorization_code_with_identity_binding` | 需要 `LITELLM_TEST_KEYCLOAK_URL`、`..._ADMIN_USER`、`..._ADMIN_PASSWORD`（G9）。用例在 `lgwtest-` 前缀的 realm 中创建要求 PKCE 的 confidential client 与用户 alice，经 `Browser` 完成登录，以 `enforce` 绑定走通授权码交换，并断言同一浏览器会话（仍是 alice）为另一个网关用户完成授权时返回 `PrincipalMismatch`。id_token 校验用 `FakeIdTokenVerifier` 加载 realm 的 JWKS（真实校验器见 E-T13-2，落在 Task 25b）。local 模式 skip 并写 `skipped.tsv`，release 前必须在 Keycloak 可用后跑通。 |

## 51. P8 Task 45 登记（webhook guardrail 的真实厂商往返）

代码与用例已写全，缺环境变量时 skip 并写入 `skipped.tsv`，验收行保持"实现中"。用例在 `tests/test_suite/suite/infra_guardrails/generic_api.rs` 的 `live` 模块，经公网出站（`PublicEgressProvider`，内网地址一律拒绝）。

| 用例 | 变量 | 说明 |
|---|---|---|
| `live::deepkeep::roundtrip` | `LITELLM_TEST_DEEPKEEP_API_BASE`、`LITELLM_TEST_DEEPKEEP_API_KEY`、`LITELLM_TEST_DEEPKEEP_FIREWALL_ID` | 真实 DeepKeep 防火墙返回的是可解析的判定，不是失败 |
| `live::reco::roundtrip` | `LITELLM_TEST_RECO_API_BASE`、`LITELLM_TEST_RECO_TENANT_ID` | 真实 Reco 租户端点接受 `X-Reco-Tenant-Id` 并返回可解析的判定 |
| `live::wingback::roundtrip` | `LITELLM_TEST_WINGBACK_API_KEY` | 默认端点 `https://api.wingback.ai/connectors` 返回可解析的判定 |
| `live::qostodian_nexus::roundtrip` | `LITELLM_TEST_QOSTODIAN_API_BASE` | 真实 Nexus 网关返回可解析的判定 |
| 入站头、end_user 与 email 的来源 | 真实厂商往返用上面各行的变量 | 流水线已把入站头与 end_user 经 `BindCtx.caller` 交给绑定器（E-T45-10）：实例声明 `headers` 或 `identity` 且组织同意（组织自有实例视为同意）才进 `RequestFacts`，凭证类头名一律剔除。真实厂商是否收到 `request_headers`、`end_user_id` 需在上面各行的往返用例里补断言。`email` 在调用路径上仍没有来源（`Principal` 不带邮箱），恒为空 |
| mTLS 客户端证书 | 无 | `EgressFactory` 没有客户端证书支持，V1 未实现（E-T45-8） |

## 62. P8 阶段收尾登记（Task 72，2026-11-25）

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
| `decision_model` 与 `semantic_guard` 的真实模型往返 | 一个带 decisions 与 embeddings 部署的网关 | 类型化桩验证了子操作记账与回答对齐，真实 decisions 模型返回的 `answers[].name` 是否回显、`probability` 的取值范围，以及真实 embeddings 模型的向量长度需 live |
| `GuardrailMcpHooks` 的 MCP 端到端 | P7 的服务端 MCP 装配与一个真实上游 MCP 服务器 | 钩子的三个模式与描述扫描由真实快照与解析器验证，经 `ToolCallPipeline` 的 `-32001` 与 REST 403 映射、during 阻断对有副作用工具的 `aborted_by_plugin` 记录，需要服务端装配落地后验证（本分支没有） |

## 63. P8 Python 参考驱动登记（2026-11-25，B 轨）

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
## 52. P5 Task 23 登记（anthropic 的 batch，E-P5T23-1，用户裁定 2026-11-13，方案 B）

下列事实取自 Anthropic 文档（2026-11-12 与 2026-11-13，创建批次参考页、批量处理页、Files API 页，文档示例，未录制）。缺凭证时 skip，验收行保持"实现中"。用户裁定：未实测的线格式事实登记待验，不编造计费数字，读不到的用量按准入上界结算（ContractEstimated），未知形状失败关闭。

| 用例 | 变量 | 说明 |
|---|---|---|
| anthropic batch 创建 | `LITELLM_TEST_ANTHROPIC_*` | `POST /v1/messages/batches` 请求体 `requests[{custom_id, params}]`，`params` 与 Messages 请求体同形但不含 `stream`。待核对：`custom_id` 的正则 `^[a-zA-Z0-9_-]{1,64}$` 与网关对不符合的整批拒绝，`max_tokens: 0` 不能进批次的假设，创建响应是否带完整批次对象（实现要求 `id`、`processing_status` 与 `request_counts` 的五个键，缺任何一个按 malformed），批量 API 对 chat 参数（thinking、tools、`output_config`、`cache_control`）是否有额外限制（实现按 chat 调用同一规则翻译，上游拒绝时表现为整批 400），请求数 100000 与请求体 256 MB 的上限（实现取 256000000 字节） |
| anthropic batch 轮询与取消 | 同上 | `processing_status` 取值 `in_progress`、`canceling`、`ended`（其余按 in_progress）。待核对：已结束的批次里 `cancel_initiated_at` 是否保留（实现用它区分 cancelled 与 completed），已结束批次取消时的状态码（实现把 400 与 409 读作 AlreadyTerminal，与其他提供商同一假设），全部行过期的批次的计数形状（实现在 `expired` 等于总数时报 expired） |
| anthropic batch 结果 | 同上 | `GET /v1/messages/batches/{id}/results` 的响应类型（实现与同适配器的其他调用一样发 `Accept: application/json`，页面写明响应是 JSONL），每行 `result.type` 的四个取值（未知取值按 malformed），结果不保证按输入顺序（实现以 `custom_id` 对应，不重排），成功行的 `message.usage` 是否含 cache 创建与读取以及 `server_tool_use`，结果的可读窗口（创建后 29 天），超过 256 MiB 的结果不能读取，成功行数与计数 `succeeded` 不等时作业不结算 |
| anthropic batch 计费 | 同上 | 目录 `_batches` 档价格与页面写明的 50% 折扣由目录承担，适配器不算价。待核对：批次与 prompt cache 同用时 cache 命中为尽力而为（页面说明），账单以结果行的用量为准 |
| 用户待确认 | 无 | "译后的输入行"的解释：网关保存的是上传 tap 校验过的原始行，翻译为 Messages params 在适配器提交时做（设计 E-P5T23-1） |

## 53. P5 Task 24 登记（批 C1 的 11 份纯配置 spec，E-P5T24-1、E-P5T24-2）

下列事实取自 Cerebras、AI21、AiHubMix、Chutes 的文档与改写前网关的配置（2026-11-13，文档示例，未录制）。缺凭证时 skip，验收行保持"实现中"。用户裁定：未实测的线格式事实登记待验，不编造计费数字，未知形状失败关闭。

| 用例 | 变量 | 说明 |
|---|---|---|
| c1 chat（11 个） | `LITELLM_TEST_<PROVIDER>_*` | 基址与 Bearer 鉴权是否可达（abliteration、aihubmix、anyscale、apertis、charity_engine、chutes、clf_ai_gateway、cognition、crusoe 只有参考实现的基址）。anyscale 的托管服务已停。待核对：每家的错误状态码（实现 `proven_zero` 为空），流式 `usage` 是否出现（实现按估算），输出上限名 `max_tokens` 是否被接受（统一改名是设计裁定），输出上限是否被强制（只有 cerebras 有官方说明，其余硬预算下不可界定），`ai21` 的 `n` 流式时必须为 1 与带 `tools` 时 `stream` 必须为 false（文档写明，实现未预先拒绝，由上游返回 400） |

## 54. P5 Task 25 登记（批 C2 的 12 份纯配置 spec，E-P5T25-1、E-P5T25-2）

下列事实只取自改写前网关的配置（2026-11-13，未核对厂商文档，未录制）。缺凭证时 skip，验收行保持"实现中"。用户裁定：未实测的线格式事实登记待验，不编造计费数字，未知形状失败关闭。

| 用例 | 变量 | 说明 |
|---|---|---|
| c2 chat（12 个） | `LITELLM_TEST_<PROVIDER>_*` | 基址与 Bearer 鉴权是否可达，每家的错误状态码（实现 `proven_zero` 为空），流式 `usage` 是否出现（实现按估算），`max_tokens` 是否被接受，输出上限是否被强制（实现按不可界定），datarobot 的 `/api/v2/genai/llmgw/chat/completions` 与专用部署路径，gradient_ai 的 serverless 与 agent 两种路径，inception 与 gradient_ai 的自有参数（已按 E-P5E-1 声明类型，见 §50），helicone 与 github 的基址形状 |

## 55. P5 Task 26 登记（批 C3 的 10 份纯配置 spec，E-P5T26-1、E-P5T26-2）

下列事实只取自改写前网关的配置与计划（2026-11-13，未核对厂商文档，未录制）。缺凭证时 skip，验收行保持"实现中"。用户裁定：未实测的线格式事实登记待验，不编造计费数字，未知形状失败关闭。

| 用例 | 变量 | 说明 |
|---|---|---|
| c3 chat（10 个） | `LITELLM_TEST_<PROVIDER>_*` | 基址与 Bearer 鉴权是否可达（maritalk 的 `chat.maritaca.ai/api` 只来自计划），每家的错误状态码（实现 `proven_zero` 为空），流式 `usage`（实现按估算），输出上限是否被强制（实现按不可界定）。publicai 的内容列表打平与 streamlake 的 cache_control 保留（已实现，E-P5E-2，见 §50），scx-ai 温度上限 1.99 是否仍是上游的限制，streamlake 的 `max_completion_tokens` 是否被接受 |

## 56. P5 Task 27 登记（批 C4 的 13 份多协议纯配置 spec，E-P5T27-1、E-P5T27-2）

下列事实只取自改写前网关的配置与计划（2026-11-13，未核对厂商文档，未录制）。缺凭证时 skip，验收行保持"实现中"。用户裁定：未实测的线格式事实登记待验，不编造计费数字，未知形状失败关闭。

| 用例 | 变量 | 说明 |
|---|---|---|
| c4 chat、responses、messages（13 个） | `LITELLM_TEST_<PROVIDER>_*` | 基址与 Bearer 鉴权是否可达，responses 与 messages 的路径是否在基址之后追加，messages 端点是否用 Bearer 而不是 `x-api-key`，每家的错误状态码（实现 `proven_zero` 为空），流式 `usage`（实现按估算），输出上限是否被强制（实现按不可界定），responses 在 `store: false` 下是否仍接受 `previous_response_id`，各家 responses 与 messages 的参数表是否比实现声明的窄 |

## 57. P5 引擎增量登记（声明式额外参数与内容模式，E-P5E-1、E-P5E-2）

下列类型与行为取自参数名与改写前网关的实现（2026-11-13，未核对厂商文档，未录制）。缺凭证时 skip，验收行保持"实现中"。类型声明错误时合法值会被拒绝（失败关闭），所以这些都需要 live 确认。

| 用例 | 变量 | 说明 |
|---|---|---|
| gradient_ai agent 参数 | `LITELLM_TEST_GRADIENT_AI_*` | `k` 是否为整数及其取值范围，`kb_filters` 是否为数组，`retrieval_method` 与 `instruction_override` 是否为字符串，`include_functions_info`、`include_retrieval_info`、`include_guardrails_info`、`provide_citations`、`filter_kb_content_by_query_metadata` 是否为布尔，agent 端点是否真的接受这些字段 |
| inception 自有参数 | `LITELLM_TEST_INCEPTION_*` | `diffusing`、`realtime`、`reasoning_summary`、`reasoning_summary_wait` 是否都是布尔（`reasoning_summary_wait` 可能是数值） |
| publicai 内容打平 | `LITELLM_TEST_PUBLICAI_*` | 上游是否拒绝 content 列表，打平后文本是否需要分隔符（实现无分隔符拼接，与参考实现一致） |
| streamlake cache_control | `LITELLM_TEST_STREAMLAKE_*` | 上游是否接受并使用 `cache_control` 标记 |
| 默认剥离 cache_control | 全部 chat spec | 默认剥离是本次引入的行为，需要确认没有 compat 家族的上游依赖被转发的 `cache_control` |

## 58. P5 Task 14 登记（workload_identity，E-P5T14-6）

下列事实取自厂商文档（2026-11-14，未录制）。缺凭证时 skip，验收行保持"实现中"。

| 用例 | 变量 | 说明 |
|---|---|---|
| anthropic 联邦交换 | `LITELLM_TEST_ANTHROPIC_WIF_*` | `jwt-bearer` 交换的真实应答含 `access_token` 与 `expires_in`，`workspace_id` 在规则覆盖多个工作区时是否必填，令牌是否以 `Authorization: Bearer` 被 `/v1/messages` 接受，带 `jti` 的 JWT 重用时的失败状态 |
| openai 联邦交换 | `LITELLM_TEST_OPENAI_WIF_*` | `token-exchange` 交换的真实应答，换得的令牌用于 API 请求时的头（文档没写）与是否需要 `OpenAI-Organization` 或项目头，`expires_in` 是否不超过一小时 |

## 59. P5 Task 28 登记（批 C5 的 9 份纯配置 spec 与 inception FIM，E-P5T28-1 至 E-P5T28-4）

下列事实取自 2026-11-14 读到的厂商页（doc，未录制）与改写前网关的配置。缺凭证时 skip，验收行保持"实现中"。用户裁定：未实测的线格式事实登记待验，不编造计费数字，未知形状失败关闭。

| 用例 | 变量 | 说明 |
|---|---|---|
| featherless_ai chat | `LITELLM_TEST_FEATHERLESS_AI_API_KEY` | `/v1/completions` 官方不再支持，实现不声明，页面列出的 `top_k`、`min_p`、`repetition_penalty` 是否需要 `extra` 声明，`tools` 是否被接受，`stream_options` 是否被接受（实现拒绝），流式末块 `usage` 与 `cost` 字段 |
| hyperbolic chat | `LITELLM_TEST_HYPERBOLIC_API_KEY` | 基址 `https://api.hyperbolic.ai/inference/v1` 是否可达，`tool_choice` 页面只写 `auto`（实现只接受 `auto`，E-P5E-5），其它取值上游是否真的拒绝，`n`、`seed`、惩罚项是否被接受，`include_usage` 是否出现在最终块 |
| lambda_ai chat | `LITELLM_TEST_LAMBDA_AI_API_KEY` | 文档迁到 `docs.lambda.com` 后页上没有推理 API，基址 `https://api.lambda.ai/v1` 来自参考实现，是否仍可用，参数表与流式用量 |
| llamafile chat | 本地 llamafile 服务 | 默认端口 8080 的 `/v1/chat/completions`，是否不要求密钥，流式用量，参数表 |
| meta_llama chat | `LITELLM_TEST_META_LLAMA_API_KEY` | `https://api.llama.com/compat/v1` 是否仍服务，现行文档写 `https://api.meta.ai/v1`，`response_format` 只在 `json_schema` 时被接受（实现只接受该类型，E-P5E-5） |
| nano-gpt chat | `LITELLM_TEST_NANO_GPT_API_KEY` | 基址 `https://api.nano-gpt.com/api/v1`，`n`、`logit_bias`、`logprobs` 等参考实现参数是否被接受，`include_usage` 与 `usage.cost` |
| nebius chat、text completion、embeddings | `LITELLM_TEST_NEBIUS_API_KEY` | 基址 `https://api.tokenfactory.nebius.com/v1`，`seed`、`best_of` 页面没有列出（实现拒绝），embeddings 的单次输入上限页面没有写（实现不声明 `max_batch`），`service_tier` 值 |
| v0 chat | `LITELLM_TEST_V0_API_KEY` | `https://v0.app/docs/api/model` 返回 404，基址 `https://api.v0.dev/v1` 与只有 `stream`、`tools`、`tool_choice` 的参数表来自参考实现，是否接受输出上限参数 |
| wandb chat | `LITELLM_TEST_WANDB_API_KEY` | 页面只有 `model` 与 `messages`，其余参数来自参考实现，`reasoning_effort` 按目录能力开放（实现不声明），流式用量，`OpenAI-Project` 头 |
| inception FIM | `LITELLM_TEST_INCEPTION_API_KEY` | `POST /v1/fim/completions` 只带 `model`、`prompt`、`suffix`、`max_tokens`，响应形状与 `usage`，是否流式。Mercury API 到 2026-12-28 终止，之后该行不可录制 |

## 60. P5 Task 29 登记（openai_like 与由 deployment 提供基址的模式，E-P5E-4）

没有厂商文档，行为取自改写前网关的 `openai_like` 实现与本网关的安全契约（2026-11-14，未录制）。

| 用例 | 变量 | 说明 |
|---|---|---|
| openai_like chat、responses、messages、text completion、embeddings | `LITELLM_TEST_OPENAI_LIKE_BASE_URL` 与 `LITELLM_TEST_OPENAI_LIKE_API_KEY` | 对一个真实的 OpenAI 形上游，基址由 deployment 给出，Bearer 鉴权，各端点路径是否都在基址之后追加，responses 在 `store: false` 下是否仍接受 `previous_response_id`，messages 端点是否用 Bearer，流式用量（实现按估算），错误状态码（实现 `proven_zero` 为空） |

## 61. P5 引擎增量登记（取值受限的参数，E-P5E-5）

取值限制来自 2026-11-14 读到的厂商页（doc，未录制）。

| 用例 | 变量 | 说明 |
|---|---|---|
| sarvam chat | `LITELLM_TEST_SARVAM_API_KEY` | 页面把 `Authorization: Bearer` 与 `api-subscription-key` 并列且标后者可选，实现用后者，是否两者都被接受，`n > 1` 是否确实 400（实现在本地拒绝），`reasoning_effort` 的取值，流式 `usage`（页面没写，实现按估算），模型列表路径（页面没写，实现不声明） |
| hyperbolic `tool_choice`、meta_llama `response_format` | 各自的密钥 | 实现只放行页面写明的取值（`auto`、`json_schema`），其余取值是否其实被上游接受，若接受可放宽 |

## P7 Tasks 33 至 37 与 24b 登记（sandbox-runner、客户端、tool bridge、工具搜索）

| 事项 | 说明 |
|---|---|
| G18 Docker 后端 | `backend::docker::container_body` 只生成加固的容器创建体，本机没有 Docker 可连，Docker Engine 客户端、`SandboxBackend` 实现与用例 `docker_container_has_limits_readonly_rootfs_no_caps_and_no_new_privileges`、`docker_egress_default_denies_and_allowlist_connect_works_and_metadata_is_blocked` 未做。runner 配置选 `docker` 时启动失败。 |
| G19 Kubernetes 后端 | `backend::kubernetes` 只生成 Pod、Secret、NetworkPolicy 清单，没有集群可连，客户端、`SandboxBackend` 实现与 `kubernetes_pod_security_context_and_network_policy_are_applied`、`kubernetes_egress_blocks_metadata_and_cluster_services_even_if_listed` 未做。Pod 清单尚未带包镜像环境变量（`package` 运行时在 K8s 上的镜像代理映射）。 |
| runner 角色权限用例 | `sandbox_runner::runner_db_role_cannot_read_gateway_business_tables` 沿用第 46 节的 `CREATEROLE` 前提，本机不具备，未写。 |
| e2b 与 opensandbox 后端 | P9 Task 24 的内容，本轮不涉及。 |
| 多副本 runner 的路由 | 一个不在本进程持有、租约未过期的实例，`ensure` 返回 503 `instance_not_ready`，没有跨副本转发。 |

## 55. P5 Task 29 登记（批 C6 的 6 份纯配置 spec，E-P5T29-1 至 E-P5T29-4）

下列事实取自 2026-11-15 读到的厂商页（doc，未录制）与改写前网关的配置。缺凭证时 skip，验收行保持"实现中"。用户裁定：未实测的线格式事实登记待验，不编造计费数字，未知形状失败关闭。

| 用例 | 变量 | 说明 |
|---|---|---|
| hostinger_router chat、embeddings、messages、responses | `LITELLM_TEST_HOSTINGER_ROUTER_API_KEY` | 厂商页只有 chat completions 与 Bearer（`sk-hstgr-` 前缀），参数表、用量字段、错误码、messages 与 responses 路径、模型规则（`claude-sonnet-5` 走 messages、`gpt-5.2` 走 responses）都来自参考实现，messages 端点用 Bearer 还是 `x-api-key`，余额不足的状态码 |
| novita chat、embeddings | `LITELLM_TEST_NOVITA_API_KEY` | 基址 `https://api.novita.ai/openai/v1`，embeddings 路径页面没写（实现取 `/embeddings`），`max_tokens` 是否真的是硬上限且计入推理 token（实现按页面声明被强制），`X-Novita-Source` 头是否被接受，流式末块 `usage`，输入数上限，错误页的 400、401、403、429 是否未执行请求（实现 `proven_zero` 为空） |
| novita rerank | `LITELLM_TEST_NOVITA_API_KEY` | 路径是 `/openai/v1/rerank` 还是 `/v3/openai/rerank`，响应 `usage` 三个字段是否计费，实现未声明 |
| lm_studio chat、embeddings | 本地 LM Studio 服务 | `/v1/chat/completions` 与 `/v1/embeddings`，开启 API token 后 Bearer 是否被接受，`json_object` 是否确实被拒绝（实现只放行 `json_schema`），`tool_choice`、`stream_options` 是否被接受（实现不声明），流式用量 |
| nscale chat、images | `LITELLM_TEST_NSCALE_API_KEY` | `max_tokens` 与 `max_completion_tokens` 哪一个是上限（实现发 `max_tokens`），`tool_choice` 只接受 `auto` 与 `none`，图像 `size` 的取值与 `n` 的上限，`response_format` 是否被图像端点接受（页面只有 `b64_json`），指南页在访问码之后没读 |
| scaleway chat、transcription、rerank | `LITELLM_TEST_SCALEWAY_API_KEY` | 官方 OpenAPI schema 对抓取返回 403 没读到，chat 参数表只含指南页出现的八个，`/rerank` 的响应形状与计费字段，转写响应是否带 `duration` 或 `usage`，转写 `response_format` 取值与文件限制，流式用量 |
| xinference chat | 自建 Xinference 服务 | 鉴权开启时 Bearer 是否被接受，示例响应里 `usage` 为 `-1` 是否真实出现（真实出现时类型化响应拒绝负数，调用已执行却以 malformed 失败，需要引擎改动，等裁定），`stream`、`tools`、`reasoning_effort` 是否按页面工作，图像端点的 `url` 是否总是服务器本地路径，`b64_json` 何时出现，`n` 与 `size` |

## 56. P5 Task 30 批 1 登记（D1 的 amazon_nova、compactifai、friendliai、heroku、modelscope，E-P5T30-1 至 E-P5T30-4）

下列事实取自 2026-11-16 读到的厂商页（doc，未录制）与改写前网关的配置。缺凭证时 skip，验收行保持"实现中"。用户裁定：未实测的线格式事实登记待验，不编造计费数字，未知形状失败关闭。

| 用例 | 变量 | 说明 |
|---|---|---|
| amazon_nova chat | `LITELLM_TEST_AMAZON_NOVA_API_KEY` | 官方文档不可读，基址 `https://api.nova.amazon.com/v1` 与参数表来自参考实现，输出上限用 `max_tokens` 还是 `max_completion_tokens`，`reasoning_effort` 取值（AWS 页写 low 与 high，第三方写 low、medium、high），流式 `usage`，响应是否带 `usage.cost` |
| compactifai chat | `LITELLM_TEST_COMPACTIFAI_API_KEY` | 基址 `https://api.compactif.ai/v1`、`/models` 路径与参数表来自参考实现，`response_format` 是否被接受，工具调用与 JSON 模式，流式用量 |
| friendliai chat | `LITELLM_TEST_FRIENDLIAI_API_KEY` | 路径 `/serverless/v1/chat/completions`，回传 `reasoning_content` 是否被接受，`tools` 与 `response_format` 同时出现时的 422，页面只列 200 与 422，其它状态码，`reasoning_effort` 取值，是否需要 `X-Friendli-Team` |
| heroku chat | 一个带 Managed Inference 的 Heroku 应用（`INFERENCE_URL`、`INFERENCE_KEY`） | `content` 为列表（含 `image_url`）时是否被接受，页面写默认 `tool_choice` 为 `required`，`temperature` 超过 1.0 的状态，流式用量与错误码，`reasoning` 对象（响应）的形状，`allow_ignored_params` 未声明 |
| modelscope chat | `LITELLM_TEST_MODELSCOPE_API_KEY` | 页面无正文，参数表来自参考实现，视觉模型的 `image_url` 列表，打平文本列表是否需要分隔符（实现无分隔符拼接，与参考实现一致），流式用量，限流状态 |

## 57. P5 Task 30 批 2 登记（D1 的 nadir、oobabooga、sambanova、deepinfra，E-P5T30-5 至 E-P5T30-8）

下列事实取自 2026-11-16 读到的厂商页（doc，未录制）与改写前网关的配置。缺凭证时 skip，验收行保持"实现中"。用户裁定：未实测的线格式事实登记待验，不编造计费数字，未知形状失败关闭。

| 用例 | 变量 | 说明 |
|---|---|---|
| nadir chat | `LITELLM_TEST_NADIR_API_KEY` | 没有可读的厂商页，基址与参数表来自参考实现，`nadir_metadata.cost` 字段的真实形状（实现不读它），流式用量，错误状态 |
| oobabooga chat | 自建 text-generation-webui 服务 | 以 `--api-key` 启动时 Bearer 与参考实现的 `Token` 哪个被接受，响应是否带 `usage`（页面没写，缺失按估算），`top_k` 之外还有哪些参数被接受，流式用量。私网部署在 `LOCAL_SPECS` 裁定之前不可用 |
| sambanova chat | `LITELLM_TEST_SAMBANOVA_API_KEY` | 基址与鉴权头页面没写，`n` 大于 1 与工具同用的 400，没有工具能力的模型收到 `tools` 的应答，多模态模型的图片列表是否被接受，`top_k` 范围，`stream_options`，`logit_bias` 对不支持模型的应答 |
| deepinfra chat | `LITELLM_TEST_DEEPINFRA_API_KEY` | tool 消息内容为字符串是否确实必须，`tool_choice` 其它取值是否被接受，`mistralai/Mistral-7B-Instruct-v0.1` 的 `temperature = 0` 是否仍被拒绝，`engine_overloaded` 与 flex 的 429 是否确实不计费，`stream_options`，`reasoning_effort` 对非推理模型的应答 |

## 58. P5 Task 30 批 3a 登记（D1 的 moonshot，E-P5T30-9、E-P5T30-10）

下列事实取自 2026-11-16 读到的厂商页（doc，未录制）与改写前网关的配置。缺凭证时 skip，验收行保持"实现中"。

| 用例 | 变量 | 说明 |
|---|---|---|
| moonshot chat | `LITELLM_TEST_MOONSHOT_API_KEY` | 鉴权头（Bearer 来自参考实现），`kimi-k3.1-pro` 以外的模型对 `tool_choice = required` 的真实应答（实现改成末尾用户消息），`temperature` 超过 1 与 `n > 1` 且低温的真实应答，文本列表是否被接受，推理模型缺 `reasoning_content` 的 400 是否真实出现（实现不补，等引擎增量裁定），推理模型对非 1 温度的拒绝，`reasoning_effort` 对非 K3.1 Pro 的应答，错误状态与用量字段 |

## 59. P5 Task 30 批 3b 登记（D1 的 zai 与 bigmodel，E-P5T30-11、E-P5T30-12）

下列事实取自 2026-11-16 读到的厂商页（doc，未录制）与改写前网关的配置。缺凭证时 skip，验收行保持"实现中"。

| 用例 | 变量 | 说明 |
|---|---|---|
| zai chat | `LITELLM_TEST_ZAI_API_KEY` | `json_schema` 改成 `json_object` 加提示消息后上游是否按 schema 输出，`cache_control` 是否被接受（页面没写），`stream_options` 是否被接受（页面没写，实现声明了它），`temperature` 超过 1 的应答，`reasoning_effort` 对视觉模型只有 `max`、`high`、`low`，错误状态与业务码 |
| bigmodel chat | `LITELLM_TEST_BIGMODEL_API_KEY` | `1261` 与 `1301` 业务码是否确实出现在 `error.code`（页面没有列出），`stream_options.chunk_include_usage` 的真实行为，GLM-5.3 的 `reasoning_effort` 只接受 `low`、`high`、`max`，`thinking` 为 `disabled` 时对只能开启思考的模型的应答（实现不改写，等引擎增量裁定），`/api/coding/paas/v4` 基址 |

## 60. P5 Task 30 批 3c 登记（D1 的 ovhcloud，E-P5T30-13）

下列事实取自参考实现与 2026-11-16 读到的入门指南前半（doc，未录制）。缺凭证时 skip，验收行保持"实现中"。

| 用例 | 变量 | 说明 |
|---|---|---|
| ovhcloud chat | `LITELLM_TEST_OVHCLOUD_API_KEY` | 基址、鉴权头与参数表页面没写（来自参考实现），非流式响应的推理字段是 `reasoning` 还是 `reasoning_content`（实现两种都读作 `reasoning_content`），流式 `usage`，`stream_options` 是否被接受，流内 `error` 对象的形状，403 与 429 以外的错误状态 |

## 61. P5 引擎增量 E-P5E-7 登记（目录标志与按能力开放的参数）

下列取值取自 2026-11-17 读到的厂商页与目录，用户裁定未知模型按厂商当前行为开放。

| 用例 | 变量 | 说明 |
|---|---|---|
| 未知模型的档是否符合厂商现状 | 各厂商的密钥 | moonshot 档（推理、函数调用）下对非推理模型发占位 `reasoning_content` 是否被接受，zai 档（无 `response_schema`）下是否有模型其实接受 `json_schema`，sambanova 档（函数调用）下没有工具能力的模型的 400 形状，wandb 档（全 false）是否让真实的推理模型收不到 `reasoning_effort` |
| 目录命中的标志与上游真实能力是否一致 | 同上 | `supports_reasoning`、`supports_function_calling`、`supports_response_schema`、`thinking_always_on` 与厂商文档一致 |
| xinference 与 oobabooga 的私网部署 | 自建服务 | platform_admin 对具体 deployment 放行后，实际连到私网地址，未放行时被拒绝 |

## 62. P5 Task 31 批 31a 登记（D2 的 docker_model_runner、lemonade、hosted_vllm，E-P5T31-1 至 E-P5T31-3）

下列事实取自 2026-11-15 读到的厂商页（doc，未录制）。需要本地服务，缺则 skip，验收行保持"实现中"。

| 用例 | 变量 | 说明 |
|---|---|---|
| docker_model_runner chat、completions、embeddings | 本地 Docker Model Runner | `/engines/v1` 路径是否随版本变化（参考实现用 `/engines/llama.cpp`），模型名需要命名空间（`ai/smollm2`），用量与流式用量，`max_tokens` 是否被强制，函数调用与 `response_format` 对具体模型的支持 |
| lemonade chat、completions、embeddings | 本地 Lemonade 服务 | `LEMONADE_API_KEY` 开启后 Bearer 是否被接受，`max_tokens` 在 llama.cpp 与 vLLM 后端是否都生效，`tool_choice` 对象形在 llama.cpp 后端按 auto 处理，`top_k`、`repeat_penalty`、`enable_thinking` 的范围，流式末块 `usage` |
| hosted_vllm chat、completions、embeddings | 自建 vLLM 服务 | `--api-key` 的头格式（页面没写），`stream_options` 与 `max_tokens`、`max_completion_tokens` 的处理，自定义工具转函数工具后的行为，`video_url` 接受 data 地址，助手 `tool_use` 折叠后的会话是否被接受，`vllm` 别名 |

## 63. P5 Task 31 批 31b 登记（D2 的 baseten、huggingface、ragflow、litellm_proxy，E-P5T31-4 至 E-P5T31-6）

下列事实取自 2026-11-15 读到的厂商页（doc，未录制）。标"未核实"的项没有写进 spec，缺凭据或服务则 skip，验收行保持"实现中"。

| 用例 | 变量 | 说明 |
|---|---|---|
| baseten Model APIs chat | Baseten 密钥 | 共享基址 `https://inference.baseten.co/v1` 是否可用，支持的参数集（未核实，矩阵只放最小集），用量与流式 `stream_options`（未核实），输出上限是否被强制（未核实）；专用部署 `https://model-{id}.api.baseten.co/environments/production/sync/v1` 由管理员写进 deployment 基址，`Api-Key` 旧头未用 |
| huggingface router chat | HF token | `router.huggingface.co/v1` 的 chat，模型后缀 `:fastest`、`:cheapest`、`:preferred`、`:provider` 下的计价与用量（路由选厂商，未核实），支持的参数集、流式用量、输出上限（未核实）；专用 Inference Endpoint 与 hf-inference 任务地址的形状未核实，未声明 |
| ragflow chat | 自建 RAGFlow、API key、一个 chat_id | 基址含 `/api/v1/openai/{chat_id}`（一个助手一个 deployment），站点大纲仍列旧路径 `chats_openai`，HTTP 200 带业务码 `102` 的体是否被拒，`stream` 之外的 OpenAI 参数是否被忽略（未核实），agent 路径未声明，流式用量，输出上限（未核实） |
| litellm_proxy chat、completions、embeddings | 自建 LiteLLM Proxy | deployment 基址必填，客户端的 `api_base`、`api_key` 字段被拒绝而不发出，成本头不用于结算（OD-15），私网访问未放行（无用户裁定），各模型实际透传的参数 |
| clarifai | Clarifai PAT | 厂商页 `docs.clarifai.com` 三次抓取都解析失败，只有搜索摘要，URL、鉴权头、参数与用量全部未核实，未实现 |

## 64. P5 Task 32 登记（D3 的 openrouter、vercel_ai_gateway、cloudflare，E-P5T32-1 至 E-P5T32-3）

下列事实取自 2026-11-15 读到的厂商页（doc，未录制）。标"未核实"的项没有写进 spec，缺凭据则 skip，验收行保持"实现中"。

| 用例 | 变量 | 说明 |
|---|---|---|
| openrouter chat | OpenRouter 密钥 | 末块带 `usage` 且 `choices` 非空（与 OpenAI 不同），`stream_options.include_usage` 是否被接受，`cost`、`cost_details` 只作上游报价不用于结算（OD-15），`provider` 路由对象各字段是否被接受，`max_tokens` 是否被强制（未核实），Responses 路径未声明，回退模型列表（`models`、`route`）未声明 |
| vercel_ai_gateway chat、embeddings、models | Vercel AI Gateway 密钥 | 支持的参数集、用量与流式用量、`stream_options`（未核实，矩阵只放最小集），provider options、BYOK、回退、提示缓存的子页没读 |
| cloudflare chat、embeddings | Cloudflare 账号与 API token | 账号 id 在基址里，一个账号一个 deployment，支持的参数集、用量、输出上限（未核实），Responses 路径（两个 gpt-oss 模型，不支持流式）与 `options.rejectIfBusy` 未声明 |
| 未实现：cometapi、edenai、sail | 各自密钥 | 官方文档站抓取失败或文档互相矛盾（cometapi 与 sail 只有搜索摘要，edenai 的基址有两种写法），基址、路径、用量全部未核实 |
| 未实现：nvidia_nim | NVIDIA 密钥 | 主机与 `/v1/chat/completions` 已读到，鉴权头与逐模型参数限制没有读到（未核实） |
| 未实现：opencode_go | OpenCode Go 密钥 | 逐模型选择协议路径（Responses、Messages、Chat、Google）需要引擎里按模型选端点，且直连鉴权头没有写（未核实），待用户裁定 |
| 未实现：perplexity | Perplexity 密钥 | Sonar chat 支持已于 2026-09-27 结束，请求被改写成 Agent API，用量字段与搜索计费字段在读到的页面上都没有，待用户裁定是否仍做 |
| 未实现：codestral、text-completion-codestral | Mistral 密钥 | FIM 路径 `https://api.mistral.ai/v1/fim/completions` 已读到，但响应形状（chat 形还是 completions 形）没读到，转换钩子无证据，专用主机 `codestral.mistral.ai` 未核实 |

## 65. P5 Task 33 登记（D4 的 dashscope、qwen_ai_platform、qwencloud、minimax、tencent、volcengine chat，ovhcloud 与 hosted_vllm 的转写与 rerank，E-P5T33-1、E-P5T33-2）

下列事实取自 2026-11-15 读到的厂商页（doc，未录制）。标"未核实"的项没有写进 spec，缺凭据则 skip，验收行保持"实现中"。

| 用例 | 变量 | 说明 |
|---|---|---|
| dashscope、qwen_ai_platform、qwencloud chat | DashScope 密钥（按区域） | 密钥只在创建它的区域有效，默认基址取参考实现（`dashscope.aliyuncs.com`、`dashscope-intl.aliyuncs.com`），qwencloud 与 qwen_ai_platform 的品牌与主机对应只有参考实现一个来源（未核实），`enable_thinking` 为 false 时部分模型是否拒绝，输出上限是否强制与是否计入思考 token（未核实），Anthropic 形 `/apps/anthropic`、embeddings、`X-DashScope-Async` 头未声明 |
| minimax chat | MiniMax 密钥 | `thinking.type` 的 adaptive 与 disabled 对各模型的取值，`reasoning_effort` 取值，`service_tier` priority，`n` 只有 1，`cache_control` 是否被接受（页面没写，按计划剥离，参考实现保留），国内主机 `api.minimaxi.com` 页面上没有（未核实，部署自写基址） |
| tencent chat | TokenHub 密钥（按站点） | 基址取厂商页的 `tokenhub-intl.tencentmaas.com`，参考实现是 `tokenhub-intl.tencentcloudmaas.com`，两者不同，以厂商页为准，需录制确认哪个主机可用，输出上限参数名（未核实），`thinking.type` 为 adaptive 的模型集合取自目录标志 |
| volcengine chat | 火山方舟密钥 | `thinking.type` 的 auto 页面已读部分没有（参考实现允许），部分模型不支持 `stream_options.include_usage`，`max_tokens` 与 `max_completion_tokens` 不能同时设，输出上限是否强制（未核实） |
| ovhcloud 转写 | OVHcloud 密钥 | 默认 `response_format` 是 `verbose_json`，用量以秒计，匿名可用但有限流（spec 的鉴权未设可选） |
| hosted_vllm 转写与 rerank | 自建 vLLM 服务 | `/v1/audio/transcriptions` 只在 `diarized_json` 报用量，`/v1/rerank` 的 usage 结构未定义，二者按准入上界结算直到录制，非 vLLM 的服务可能两者都没有 |
| manus（[用户裁定 2026-12-04：ruling 28] 已实现，live 待验收） | Manus 密钥 | `API_KEY` 头、`/v1/responses`、`task_mode`/`agent_profile`、`createdAt` 字段与任务状态取值（completed、failed 等）的真实字节；单元用例只验证本仓库构造的请求与假服务的应答。files 已按 Python 参考实现，见 §109 |
| 未实现：meta | Meta 密钥 | 参考实现的 `api.meta.ai` 与旧 Llama API 是两套接口，厂商页没读，待用户裁定；Muse Voice realtime 转写已按 Python 参考实现，见 §109 |
| chatgpt、github_copilot（[用户裁定 2026-12-04：ruling 28] 已实现，live 待验收） | 订阅账号 | Codex 后端与 Copilot 后端无官方文档：流式事件、`ChatGPT-Account-Id` 头是否必需、Copilot 头与 usage 形态的真实字节；microsoft_365_copilot 需要有 Copilot 许可的租户与委托 token |
| 未实现：databricks | Databricks 工作区 | 鉴权头页面没写，流式每块都带 usage，spec 没有凭据类型字段 |
| 未实现：dashscope 系的 rerank、img、imgedit、tts、video，minimax 的 tts 与 video | 各自密钥 | 线格式不是 OpenAI 形，引擎的视频作业只支持"同一前缀下创建与按 id 轮询"，dashscope 的轮询在 `/api/v1/tasks/{id}`，minimax 用查询参数且业务错误在 200 里，`X-DashScope-Async` 头只能整份 spec 声明，扩引擎需单独裁定 |
| 未实现：tencent img、imgedit | 腾讯云密钥 | 签名接口（TC3-HMAC-SHA256 未核实），不是 Bearer |
| 未实现：modelscope img、deepinfra 与 huggingface rerank、openrouter img | 各自密钥 | 官方页面没内容或路径未核实，openrouter 的用量单位不明，编辑与生成同一路径 |
| 未实现：hosted_vllm 的 img、imgedit、video、files，volcengine 与 qwen 的 video，edenai、cometapi、nvidia_nim 各端点 | 各自密钥 | vLLM 不提供这些端点，其余未读到页面或属搁置项 |

## 66. P5 Task 34 登记（E1 的 petals、replicate、triton、nlp_cloud、predibase、bytez，E-P5T34-1 至 E-P5T34-5）

下列事实取自 2026-11-21 读到的页面（doc，未录制）。标"第三方"的项不是厂商文档，来源在对应 spec 或模块头注里，缺凭据则 skip，验收行保持"实现中"。

| 用例 | 变量 | 说明 |
|---|---|---|
| petals chat 与 text completion | 自建或公共 Petals HTTP 服务 | 来源只有 README（`chat.petals.dev`，不是生产服务），`outputs` 是否回显输入、HTTP 状态码、鉴权都没写（未核实），不提供流式，库模式不适用 |
| replicate chat 与 text completion | Replicate token | `input.prompt` 的字段名是参考实现的约定，厂商页不定义（未核实），采样参数不转发，`Prefer: wait` 与轮询间隔、取消行为需录制，计费按秒、用量估算 |
| triton text completion | 自建 Triton 服务 | 只有协议文档，后端（vLLM、TensorRT-LLM）的 `parameters` 名未核实，由 deployment 自写，鉴权协议未定义，embeddings 与 infer 未实现 |
| nlp_cloud chat | NLP Cloud token | 第三方：厂商自己的 Python 客户端（URL、`Token` 鉴权、请求字段）与参考实现（`generated_text`、`nb_input_tokens`、`nb_generated_tokens`、`length_no_input` 与 `remove_input` 的含义），docs.nlpcloud.com 返回 403，`stop` 字段名不一致而不转发，输出上限是否强制与 `max_length` 默认值未核实 |
| predibase chat | Predibase API token 与 tenant id | 第三方：Hugging Face TGI 的 `/generate` OpenAPI 与参考实现的 Predibase URL，Predibase 文档站已跳转，URL、Bearer 鉴权、默认主机 `serving.app.predibase.com` 均未经厂商核实，`details` 与 finish reason 未读 |
| bytez chat | Bytez 密钥 | 鉴权为原始密钥（用户裁定，页面如此），无用量对象与流式格式，默认输出上限 256，原生路由的 chat 输出形状未核实 |
| scaledown chat（classify、extract、summarize、compress、decisions） | Scaledown 密钥 | [用户裁定 2026-12-04：按 Python 参考做原生适配器] 来源是参考实现 `litellm/llms/scaledown/chat/transformation.py`（未经厂商核实）：除 `/compress/raw/` 外各原生路径、请求字段、`input_tokens` 与 `original_prompt_tokens`、decisions 的 `classify-1` 与 `usage` 形状、错误体都未核实，不提供流式 |

## 67. P5 Task 35 登记（snowflake chat，E-P5T35-1 至 E-P5T35-3）

下列事实取自 2026-11-21 读到的页面（doc，未录制，经摘要）。标"未核实"的项没有写进 spec。

| 用例 | 变量 | 说明 |
|---|---|---|
| snowflake chat | Snowflake 账号主机与令牌 | 输出上限参数名与是否强制（未核实，按 `max_tokens`），流式帧与错误 JSON 体（未核实），`response_format` 除 `json_schema` 外是否可用（未核实），会话令牌过期的 200 加 390112 响应，PAT、JWT、OAuth 三种令牌类型头可省略是否对三者都成立（页面说按令牌推断） |
| snowflake embeddings（`/api/v2/cortex/inference:embed`） | Snowflake 账号主机与令牌 | [实现期回写 2026-12-04，按 Python 参考] 来源只有参考实现（厂商页只有 SQL 函数 `AI_EMBED`）：路径、`{text, model}` 请求体、向量外的一层列表、`usage.total_tokens` 作为输入计数、错误体都未核实 |
| 未实现：snowflake 的 embeddings | 同上 | embeddings 在 `cortex/v1` 基址之外且答复要拆平嵌套列表（`/messages` 见 §76） |
| 未实现：gigachat | Sber 授权密钥 | `RqUID` 令牌请求头、俄罗斯可信根证书、新旧主机、`functions` 与 `tools`，需要用户裁定引擎项 |
| 未实现：sap | SAP AI Core 服务密钥 | 响应体、编排路径与用量字段没有官方证据 |
| 未实现：aiohttp_openai、anthropic_text、cohere_chat、ollama_chat、text-completion-openai | 无 | 别名表没有生产装配，待裁定 |

## 68. P5 Task 36 至 43 登记（E-P5T36-1 至 E-P5T43-1，证据见 scratchpad/research/p5/task36.md 至 task43.md）

下列条目取自 2026-11-21 经摘要读取的页面，没有进入 spec 的项都是未核实或引擎不能表达。

| 用例 | 变量 | 说明 |
|---|---|---|
| bedrock_mantle chat | Bedrock API key 与区域主机 | 路径前缀按模型不同（`/v1` 或 `/openai/v1`，错的前缀是 400），usage 与错误体只写"OpenAI 兼容"（未核实），SigV4 服务名两种说法冲突（未确认），messages 与 Responses 未实现 |
| 未实现：azure_speech | Azure Speech 密钥 | 请求体是 SSML 的 XML，区域有效性规则没有文档，错误体未确认 |
| 未实现：azure_ai/doc-intelligence | Azure 文档智能密钥 | 异步作业加 `Operation-Location`，"页"计费单位未确认 |
| 未实现：azure_text、sagemaker、sagemaker_chat、sagemaker_nova、azure_ai/agents | 各自凭证 | 变体行无别名装配，SageMaker 调用体与响应形、embedding 载荷未确认，agent 归 P9 |
| 推迟：oci、watsonx | OCI 与 IBM 凭证 | oci 需要 HTTP 签名适配器，SSE 与错误体未确认，watsonx 的 IAM 交换、`version` 必需性、生成响应字段、stt 端点未确认 |
| 未实现：vertex_ai/agent_engine、vertex_ai_beta | GCP 凭证 | agent 协议归 P9 桥接而 P9 尚无该桥，beta 是 `/v1beta1` 路径段的变体行（gdc 见 §76） |
| 未实现：Task 38 至 43 各行 | 各自密钥 | 见设计"Task 36 至 43"回写段与各 research 文件的 UNCONFIRMED 清单，a2a 方法名冲突搁置 |

## 69. P5 Task 38、41、42 的已实现部分登记（jina_ai 与七个搜索适配器，E-P5T38-1、E-P5T41-1）

下列条目取自 2026-11-21 经摘要读取的厂商页，标"未核实"的项没有进入 spec。

| 用例 | 变量 | 说明 |
|---|---|---|
| jina_ai embeddings 与 rerank | Jina 密钥 | 各模型接受哪些 embeddings 参数按模型而定，不合法的组合由上游拒绝，失败请求是否免费文档没写，rerank 用量按 token 读取、读不出时按准入上界结算 |
| tavily、exa_ai、firecrawl、linkup、parallel_ai、you_com、fastcrw 搜索 | 各自密钥 | 一次查询计一个单位，不读厂商的 credits 与 costDollars，linkup 的 `depth` 固定 standard，exa_ai 的流式与 `outputSchema`、firecrawl 的 `scrapeOptions` 未声明，除 tavily 与 exa_ai 外的错误码表只有部分文档，fastcrw 的错误与用量未文档 |
| 未实现：bing_grounding | Azure 凭证 | 一次调用计搜索与部署 token 两个单位，后者无目录价格（google_pse 与 duckduckgo 见 §76） |
| ~~未实现：s3_vectors、milvus~~ | 各自密钥 | **[用户裁定 2026-12-04：已按 Python 参考实现只读检索，见 §107]** |

## 70. P5 搜索适配器的计费订正（安全评审发现，按推荐项处理）

搜索服务按一个平价的查询单位计费，厂商自己的价格随档位、来源与数量变化，所以下列字段不再透传，按最便宜档固定，数量设上限。

| 适配器 | 不再透传或固定的项 | 结果数上限 |
|---|---|---|
| tavily | `search_depth` 固定 basic，`include_answer`、`include_raw_content` 不透传 | 20 |
| exa_ai | `type`、`contents` 不透传 | 10 |
| firecrawl | `sources`、`categories`、`scrapeOptions`、`timeout` 不透传 | 10 |
| linkup | `depth` 固定 standard，`outputType` 固定 searchResults | 10 |
| you_com | 无（`extraction` 不透传） | 10 |
| fastcrw | `sources` 不透传 | 5 |
| parallel_ai | `mode` 固定 fast（定价页：turbo 与 fast 是 basic 与 advanced 的五分之一，含 10 条结果），`max_chars_total` 不透传 | 10 |

超过上限的数量与表外字段在发送前以 `BadRequest` 拒绝。要按档位计费，需要服务映射能产出 `SearchQueries { tier }`，那是引擎改动，未做。

## 71. P5 搜索空查询的订正（安全评审发现，按推荐项处理）

空列表、空字符串、空白字符串与含空项的列表在发送前一律以 `BadRequest` 拒绝（`CompatAdapter::search` 的共用守卫，覆盖全部搜索服务），多个查询一律拒绝，没有厂商文档说明一次调用的查询个数上限。parallel_ai 的单个查询以长度为一的列表发送。

## 72. P5 阶段收尾汇总（Task 44）

台账层级与状态的分布（`provider_ledger.toml`，2026-11-22）：T0 的 14 行 `implemented`、12 行 `not_implemented`，T1 的 109 行 `implemented`、38 行 `not_implemented`，T2 的 6 行 `implemented`、15 行 `not_implemented`、3 行 `deferred`，T3 的 7 行全部 `not_implemented`，另有 11 行 `n/a`。每个 `implemented` 行的 `live` 字段是 `exception: live acceptance pending until credentials are provided (Task 45)`，真实录制按 Task 45 的 T0 至 T3 分层执行，凭证到位后才能把对应行改为已验收。`not_implemented` 与 `deferred` 的理由在台账 `reason` 字段与设计 A.1 状态列，各批的证据与未核实项见上面各节与 `scratchpad/research/p5/` 的研究记录。

## 73. P5 按 Python 参考补做的规格（2026-11-25 用户裁定）

按用户裁定，被卡的行以仓库当前 Python 实现为线格式参考，凭证只影响实机验收。已落地的 aiml、clarifai、cometapi、edenai、nvidia_nim、sail、codestral（chat）、voyage（embeddings 与 rerank）、recraft（图像生成）都是 Python 来源，未录制。偏离 Python 之处如下。clarifai 不改写模型名，由部署写完整的 clarifai.com 模型 URL。cometapi 不做 reasoning 到 reasoning_content 的流改写。edenai 不提取上游报价，按目录计价。nvidia_nim 对所有模型取最宽松参数集，厂商拒绝不支持的字段。sail 不翻译 service_tier，`service_tier` 与 `metadata` 在发送前拒绝，避免请求落在网关未计价的完成窗口。voyage 的主机由部署的 base 决定，不按密钥前缀选主机，rerank 的 `top_n` 发为 `top_k`。reducto 在 Python 里是空模块，保持 `not_implemented`。text-completion-codestral 的 FIM 端点以聊天形状回答补全，补全协议没有对应的响应映射，保持 `not_implemented`。

## 74. P5 跟进批 C-2（2026-11-25，Python 参考，未录制）

infinity、serper、nimble、brave、searchapi、searxng、tinyfish、apiserpent 来自仓库当前 Python 实现，没有对厂商页或实机的核对。需要实机核对的点：searchapi 是否接受 `Authorization: Bearer` 取代查询串里的 `api_key`（这里只发头，Python 发查询串）；nimble 的字段只来自 Python 示例，数量上限 10 是网关取值；apiserpent 的计费未读，quick 端点的数量上限 10 是网关取值；searxng 要自建实例，`format=json` 必须被该实例启用，带 `max_results` 的请求被拒绝；tinyfish 同样拒绝 `max_results`；brave 只读 `web.results`。infinity 与 searxng 是内置本机 spec，部署仍需 platform_admin 的私网放行。别名接线的五个变体行（aiohttp_openai、text-completion-openai、azure_text、cohere_chat、ollama_chat）只做名字解析，真实调用在各自父适配器的录制里覆盖。

## 75. P5 跟进批 C-3（2026-11-27，Python 参考，未录制）

dataforseo 来自仓库当前 Python 实现，没有对厂商页或实机的核对。需要实机核对的点：部署密钥是 login:password 的 base64，网关只发 `Basic {key}`（Python 由 login 与 password 现算）；depth 上限 10 是网关取值，对应厂商按每十条结果计价；body 里 status_code 的错误表没有读，除 20000 外一律按服务端失败并带上该码，不做细分。

## 76. P5 跟进批 C-4（2026-11-27，Python 参考，未录制）

databricks 来自仓库当前 Python 实现，没有对厂商页或实机的核对，第 905 行的未实现说明由本节取代。需要实机核对的点：Authorization Bearer 对 PAT 与 OAuth M2M 令牌都成立；流式每块带的 usage 是累计值（这里按最后一块计，若是增量会少计）；`/oidc/v1/token` 的 Basic 认证与 all-apis 范围；`databricks_oauth` 凭证只发给其工作区即部署基址的部署，基址不一致时拒绝。未做的部分：response_format 转工具、thinking、reasoning_effort、service_tier、AI gateway 路径、messages 与 embeddings 路由、messages 的空内容与并行工具调用改写，这些参数发送前被拒。gdc 的 `GdchSource` 已接入服务端的 TokenSources，但 gdc 适配器仍未实现，所以该来源在 provider 为 gdc 的部署出现之前不会被调用，真实 GDCH 令牌交换没有实机核对。

## 77. P5 跟进批 C-5（2026-11-27，Python 参考，未录制）

meta 作为 meta_llama 的别名，按裁定取 Llama API，没有单独的 spec。api.meta.ai 的 Model API（providers.json 里的 meta 条目，dev.meta.ai 文档描述的是它）与 meta realtime 没有实现；meta_llama 的 api.llama.com 主机是否仍在服务是 meta_llama 既有的实机核对点。perplexity 来自仓库当前 Python 实现，没有对厂商页或实机的核对，只声明 Agent API 的 `/v1/responses`（Sonar chat 已停），需要核对：HTTP 200 且 status 为 failed 的应答形状，usage 里的 cost 对象（只当附加字段保留，不读），`models` 数组参数，preset/ 模型前缀（Python 改发 preset 字段，这里不改写，模型名原样发出，厂商会拒；客户端自带的 preset 字段在发送前被拒）。

## 78. P5 跟进批 C-6（2026-11-27，Python 参考，未录制）

sap 来自仓库当前 Python 实现（chat/transformation.py 与 credentials.py），没有对厂商页或实机的核对，第 67 节的未实现说明由本节取代。部署基址由管理员填 orchestration 部署地址（含部署路径），网关只追加 `/v2/completion`，不做 `/lm/deployments` 发现，Python 的服务密钥文件、VCAP 与环境变量读取方式不做，凭证用 `oauth_client_credentials`（token 端点、client id、secret、可选 scope），只在 provider 为 sap 的部署上换令牌，没有主机身份回退，客户端自带的 key 按 Bearer 令牌直接使用。资源组取部署参数 `resource_group`，缺省 `default`。需要实机核对的点：`final_result` 的 choices 与 usage 形状、finish_reason 取值集合（这里只认 stop、length、content_filter，其他值按失败）、`max_tokens` 是否被所有底层模型强制（这里按未强制处理，所以带预算的调用会在准入时因无法给出上界而被拒）、错误体形状与 content filter 的 400、model.version 的 latest。未做的部分：tools、response_format、n、seed、logprobs、penalties、流式、fallback_sap_modules、grounding、masking、filtering、translation、placeholder_values、非文本消息、emb，这些在发送前被拒。

## 79. P5 跟进批 C-7（2026-11-27，Python 参考，未录制）

sagemaker 来自仓库当前 Python 实现（completion/transformation.py 与 handler.py），没有对厂商页或实机的核对，第 36 任务的未实现说明由本节取代。实现放在 native crate 的 prompt 适配器上，签名走 `AwsSigV4` 凭证加调用方给定的 service 与 region 作用域，没有给作用域的 AWS 凭证被拒，所以不会为适配器没声明的主机签名。需要实机核对的点：`/endpoints/{endpoint}/invocations` 的 TGI 载荷（`inputs`、`parameters` 的 `max_new_tokens`、`temperature`、`top_p`、`stop`）对具体容器是否成立（载荷由容器决定，部署若用别的容器形状会被拒或答错），应答里 `generation` 与 `generated_text` 取值，prompt 含 `<s>` 时去掉回显的规则，`runtime-fips` 主机，SigV4 service 名 `sagemaker`。组织部署只发 https、无端口、无用户信息、官方 `runtime[-fips].sagemaker.<region>.amazonaws.com[.cn]` 主机，且 region 参数若给出必须等于主机里的 region；平台部署可自带端点（与 Bedrock 的 D23 一致）；组织部署的正向路径需要真实 AWS 主机，本机只覆盖拒绝路径。没有 AWS 身份（客户端 key、无凭证、主机身份）一律拒绝，Python 的环境变量与默认凭证链不做。未做的部分：流式（invocations-response-stream）、n、零温度（Python 改成 0.01，这里拒绝）、inference component 与 custom attribute 头、emb、sagemaker_chat 与 sagemaker_nova（仍未实现）。

## 80. P5 跟进批 C-8（2026-11-27，Python 参考与官方文档，未录制）

aws_polly 来自仓库当前 Python 实现（aws_polly/text_to_speech/transformation.py），aws_textract 来自 AWS 官方 DetectDocumentText 文档，Python 没有参考，两者都没有核对实机。AWS crate 的主机允许名单改为按服务声明：组织部署只发 https、无端口、无用户信息、官方 `<service>[-fips].<region>.amazonaws.com[.cn]` 主机，且 region 参数若给出必须等于主机里的 region，服务名取自适配器声明的 `bedrock-runtime`、`polly` 或 `textract`，不匹配即拒绝，平台部署可自带端点。两者只用 AWS 身份，客户端 key、无凭证、主机身份一律拒绝。polly 的 `x-amzn-RequestCharacters` 头缺失时按输入字符数估算并标记为估算，大于输入字符数时按失败，应答不是 `audio/` 内容类型按失败。格式只认 mp3、opus（ogg_vorbis）、pcm，Python 把 wav 当 pcm、aac 与 flac 当 mp3 的映射会返回与请求不符的音频，这里拒绝。未知引擎不回退到 neural，直接拒绝。textract 只收内联 `data:` 文档并以 `Document.Bytes` 发送，不收 S3 对象、URL 与页选择，按一页计价与准入，应答声称多页按失败。目录价格里没有 textract，所以 textract 部署需要价格覆盖才能通过准入。需要实机核对的点：polly 的计费字符头在 SSML 输入下的取值，`polly-fips` 与 `textract-fips` 主机，textract 的 `x-amz-json-1.1` 内容类型与 `Page` 字段缺省取值，PDF 同步调用对多页文档的错误类型。s3_vectors（用户已裁定向量端口形状未核实）与 agentcore（需要 MCP 与 agent 运行时）仍未实现。

## 81. P5 跟进批 C-9（2026-11-27，Python 参考，未录制）

black_forest_labs 来自仓库当前 Python 实现（black_forest_labs/image_generation），没有对厂商页或实机的核对，是第一个走作业轮询引擎的行：创建作业后读 `polling_url`，用同一把 key 轮询到 Ready，最多 200 次且受本次尝试的窗口约束。需要实机核对的点：轮询地址必须与 deployment 的 base_url 同源，Python 只要求 bfl.ai 域名内，所以 `api.bfl.ai` 返回其他区域主机的轮询地址时会被拒绝，需要把 deployment 的 base_url 设成返回轮询地址的那个区域主机（传输层本来就只连 deployment 自己的源）；状态词只认 Pending、Ready、Content Moderated、Request Moderated、Error、Failed、Task not found，其他一律失败关闭；按张数计量，宽高不在网关侧限制，厂商若按百万像素计价则此处低估，需要核价；结果图片地址只原样返回不抓取，且必须是 https；`image_url`、`image_prompt_strength` 与图片编辑不声明。

## 82. P5 跟进批 C-10（2026-11-27，Python 参考，未录制）

fal_ai 来自仓库当前 Python 实现（fal_ai/image_generation），没有对厂商页或实机的核对。Python 调同步的 fal.run，这里改走 queue.fal.run：提交后读 `status_url` 到 COMPLETED，再读 `response_url` 取图。作业引擎的轮询应答多了"转到另一个地址"一步，两个地址都必须与 deployment 的 base_url 同源，三个地址（含 `cancel_url`）必须同源，否则在带凭证之前拒绝。只声明 flux/dev、flux/schnell、flux-pro/v1.1、flux-pro/v1.1-ultra，其余模型拒绝；Python 对未知尺寸回退到 landscape_4_3 或 16:9、把 b64_json 当 url 返回，这里拒绝；各模型族只收文档里写明的额外字段（seed、enable_safety_checker、num_inference_steps、guidance_scale、safety_tolerance、enhance_prompt、raw），这些字段表来自厂商模型页的记忆而非本次抓取。按张数计量，fal 对 flux 按百万像素计价，宽高不在网关侧限制，这里会低估，需要核价。超时放弃时 queue 作业不会被取消（`cancel_url` 只校验不调用），厂商可能继续计费。需要实机核对的点：COMPLETED 状态应答是否带 `response_url`、失败作业在状态应答里的 `error` 形状、`status_url` 的子路径与提交路径不同时的授权行为。imgedit、video 与 chat 不声明。

## 83. P5 跟进批 C-11（2026-11-27，Python 参考，未录制）

runwayml 来自仓库当前 Python 实现（runwayml/image_generation），没有读过厂商页，台账里原先的"没有可用官方文档"理由仍然成立，所以这一行只是照 Python 的形状实现，没有核对实机。提交到 `/v1/text_to_image`，用任务 id 轮询 `/v1/tasks/{id}`，两者都建在 deployment 自己的服务路径之下，不使用厂商给出的地址，任务 id 只收字母、数字、短横与下划线且不超过 128 个字符。作业引擎因此多了一种轮询目标（服务路径之下的片段）。只声明 gen4_image 与 gemini_2.5_flash，一次一张，Python 对未知尺寸回退 1920:1080 这里拒绝，尺寸表沿用 Python 的五项（1792:1024 与 1024:1792 是否被厂商接受未核对），只转发 seed。`X-Runway-Version` 固定为 Python 当前默认的 2024-11-06。按张数计量，厂商按 credits 计价，需要价格覆盖才能通过准入。需要实机核对的点：状态词表（PENDING、RUNNING、THROTTLED、SUCCEEDED、FAILED、CANCELLED），output 数组元素的形状，轮询头是否还需要版本号以外的头。video 与 tts 不声明，视频端点需要另走 VideoProvider 的作业流。

## 84. P5 跟进批 C-12（2026-11-28，Python 参考，未录制）

deepgram 来自仓库当前 Python 实现（deepgram/audio_transcription），没有读过厂商页。`POST {base}/listen?model=..&language=..`，音频作为整个请求体（`application/octet-stream`，流式、有大小上限），`Authorization: Token {key}`。引擎多了三个服务钩子：`target`（调用落在服务路径之下的片段与查询串）、`raw_audio`（转写把唯一的音频部分当整个请求体）与 `form_fields`（多部分转写的文本字段映射）。只发 model 与 language，其余转写字段（prompt、temperature、include、时间戳粒度、分块、说话人、流式、任何额外选项）一律拒绝，因为 Deepgram 的每个功能开关单独计价，response_format 只收 json 与 verbose_json。应答只读第一个声道的第一个候选及其 words，Python 的说话人分离分支因永远不发 diarize 而不可达，应答没有可读的 duration 时 fail closed。按应答 `metadata.duration` 的秒数计量，需要价格覆盖才能通过准入。需要实机核对的点：不带 Content-Type 与带 octet-stream 时对容器格式的自动识别，多声道音频的计费与 channels 数量，`detected_language` 是否只在 `detect_language` 打开时出现，错误体形状。翻译、流式与 tts 不声明。

## 85. P5 跟进批 C-13（2026-11-28，Python 参考，未录制）

elevenlabs 来自仓库当前 Python 实现（elevenlabs/text_to_speech 与 audio_transcription），没有读过厂商页，端点路径、请求字段与声音表都是 Python 里的形状。tts 是 `POST /v1/text-to-speech/{voice_id}?output_format=..`，声音（Python 的十个 OpenAI 名称，或只含字母、数字、短横、下划线且不超过 64 个字符的声音 id，声音对象可用 voice_id、id、name 指定）作为一个被转义的路径段，输出格式只收 Python 映射的四项或"编码加数字"形式的厂商名，aac 与 flac 这里拒绝（Python 原样透传给厂商）。speed 只在 0.7 到 1.2 内写入 voice_settings.speed，同时给了 voice_settings.speed 则拒绝。只转发 voice_settings、language_code、seed、previous_text、next_text、apply_text_normalization，instructions、sse 流式与其余字段拒绝。stt 是 multipart 的 `POST /v1/speech-to-text`，字段为 model_id、language_code、temperature（0 到 2），其余转写字段拒绝，应答里只取 type 为 word 的词，缺文本或时间则 fail closed，应答不带时长，所以按准入上界结算。按字符计量（tts）与按秒计量（stt）都需要价格覆盖才能通过准入。需要实机核对的点：十个声音 id 是否仍有效，language_code 是 ISO 639-3 还是 639-1，temperature 的取值范围，stt 应答是否含 duration 可用于计量，speed 的上下限，apply_text_normalization 的取值。

## 86. P5 跟进批 C-14（2026-11-28，Python 参考，未录制）

azure_speech 来自仓库当前 Python 实现（azure/text_to_speech），没有读过厂商页。`POST {base}/cognitiveservices/v1`，请求体是由纯文本输入拼出的 SSML（`application/ssml+xml`，文本做 XML 转义），输出格式放在 `X-Microsoft-OutputFormat` 头里，鉴权是 `Ocp-Apim-Subscription-Key`。引擎为此多了一个服务钩子 `raw_request`，让原生服务给出非 JSON 的请求体、内容类型与额外头（头名受原生代码约束，不来自客户端）。deployment 的 base_url 必须是所在区域的 tts 主机（`https://{region}.tts.speech.microsoft.com`），Python 把 cognitive services 主机改写成 tts 主机的逻辑这里没有做，默认主机只是占位。令牌鉴权不声明。声音只收 Python 的六个 OpenAI 名称或只含字母、数字、短横、下划线的 Azure 声音名，格式收 Python 映射的四项（aac 与 flac 拒绝，Python 悄悄回成 mp3）或带已知前缀的厂商名，speed 换算成 -50% 到 +200% 的 prosody rate 并四舍五入到整数（Python 是向零截断）。输入里已经带 speak 元素（Python 原样透传）、instructions、流式与 style、styledegree、role、lang 一律拒绝，因为透传的 SSML 可以换声音与口音而改变计费。按字符计量，需要价格覆盖才能通过准入，应答为空时 fail closed。需要实机核对的点：区域主机下 `/cognitiveservices/v1` 是否仍是正确路径，rate 的合法区间，格式名表，计费是否按 SSML 全文字符而不是纯文本字符，自定义神经声音是否另计。

## 87. P5 跟进批 C-15（2026-11-28，Python 参考，未录制）

topaz 来自仓库当前 Python 实现（topaz/image_variations），没有读过厂商页。`POST {base}/image/v1/enhance` 是 multipart 表单，一个 image 文件加文本字段 output_width、output_height、output_format，鉴权是 `X-API-Key`，应答就是图片字节，不是任务，所以这里不轮询（交办单写的 `/status/{id}` 在 Python 里不存在）。应答被包成一张 b64_json 图片。引擎为此多了两个钩子：变体的 multipart 文本字段可由原生服务改写（`form_fields` 之前只接在转写上），以及原生服务可声明应答是文件字节（`binary_answer`，请求头 Accept 为 `*/*`，Python 发的是 `image/jpeg`）。只收 n 为 1、response_format 为 b64_json（Python 把它原样当作 output_format 发出去，对 url 与 b64_json 都不成立，这里拒绝 url）、两边各为 1 到 32768 的整数 size、output_format 为 jpeg、jpg、png，其余字段一律拒绝，user 与 model 不转发，模型名不发给厂商（与 Python 一致，所以五个模型名在这里没有区别）。应答不是 JPEG 或 PNG，或超过 32 MiB 时 fail closed（Python 把任何字节都当图片）。按张数计量，需要价格覆盖才能通过准入。需要实机核对的点：厂商是否要求 model 字段，output_format 的合法取值（是否含 tiff），尺寸上限，Accept 头是否影响输出格式，应答在失败时是否也可能是 200 加 JSON，计费是否按输出像素。

## 88. P5 跟进批 C-16（2026-11-28，Python 参考，未录制）

stability 的文生图来自仓库当前 Python 实现（stability/image_generation 与 types/llms/stability.py），没有读过厂商页。`POST {base}/v2beta/stable-image/generate/{sd3|ultra|core}` 是 multipart 文本字段表单（prompt、output_format、aspect_ratio、negative_prompt、seed、style_preset，sd3 变体再加 model），鉴权是 Bearer，应答是 JSON，含 base64 图片与 finish_reason。引擎为此多了钩子 `form_request`（整个请求作为 multipart 文本字段发送，generate 调用也会带上 `target` 的路径段）。模型到端点用精确名单（sd3、六个 sd3 变体、stable-image-ultra、stable-image-core），Python 的子串匹配与"未知模型回落到 sd3 端点"这里拒绝。sd3 变体在这里作为 model 字段发出，Python 并不发（所以 Python 里各变体实际都落到默认模型）。size 只映射 Python 的五个尺寸，其余拒绝，size 与 aspect_ratio 并用拒绝。只收 n 为 1、response_format 为 b64_json、output_format 为 jpeg、png、webp（默认 png），以及上面几个字段，其余字段与流式一律拒绝。只有 finish_reason 为 SUCCESS 才算应答，CONTENT_FILTERED 作为对请求的拒绝（BadRequest），其他取值、errors 成员、不是 JPEG、PNG、WebP 的 base64 图片、超过 32 MiB 一律 fail closed（Python 只拒绝 CONTENT_FILTERED，其他 finish_reason 与空图片会放行）。按张数计量，需要价格覆盖才能通过准入。需要实机核对的点：model 字段是否接受六个变体名，各端点是否接受 output_format 与 negative_prompt，aspect_ratio 的合法取值表，finish_reason 的全部取值，seed 上限，style_preset 的字符集，Accept 为 application/json 时 ultra 与 core 是否同样返回 JSON。

## 89. P5 跟进批 C-17（2026-11-28，Python 参考，未录制）

oci 来自仓库当前 Python 实现（chat/transformation.py、generic.py、cohere.py、common_utils.py），没有对厂商页或实机的核对，第 37 任务的推迟说明由本节取代。实现放在 native crate 的 prompt 适配器上，签名走 `OciSignature` 凭证（`oci_api_key` 凭证的租户、用户、指纹和 RSA 私钥，只用凭证自带的身份，没有主机身份回退，客户端自带的 key 被拒），请求发到部署基址的 `/20231130/actions/chat`，请求体 `{compartmentId, servingMode, chatRequest}`，`cohere.*` 模型用 COHERE 形（`message`、`chatHistory`、`preambleOverride`、`stopSequences`），其余用 GENERIC 形（文本 part 的 messages）。compartment 取部署参数 `compartment_id`（必填），`serving_mode` 取 `ON_DEMAND`（缺省）或 `DEDICATED`（`endpoint_id` 缺省取模型名）。只为适配器可签名的端点签名：组织部署必须是 https、无端口、无用户信息、官方 `inference.generativeai.<region>.oci.<realm 域>` 主机（realm 域取 Python 表里的 19 个），region 参数若给出必须等于主机里的 region，网关级部署的基址由管理员设置，按原样签名，客户端给的 URL 从不被用。需要实机核对的点：签名头集合（`(request-target) date host x-content-sha256 content-length content-type`）OCI 是否接受、GENERIC 与 COHERE 载荷的字段名与大小写、`maxCompletionTokens` 的适用模型（Python 还查目录的 reasoning 标记，这里只按 `openai.*`（`openai.gpt-oss*` 除外）判断）、未给上限时按 Python 补 4096、finishReason 取值（只认 COMPLETE 与 MAX_TOKENS，其他值与带 toolCalls、非文本 part、多个 choice、顶层 error 的应答一律按失败，Python 会把其他取值当作 stop）、usage 缺 completionTokens 时按估算、错误体形状、各 realm 的主机。未做的部分：流式、工具与工具结果、图片、n、seed、response_format、reasoning_effort、emb、rerank、区域发现（`~/.oci/regions-config.json` 与 `OCI_REGION_METADATA`）。上限按未强制处理，所以带预算的调用会在准入时因无法给出上界而被拒。

## 90. P5 跟进批 C-18（2026-11-28，Python 参考，未录制）

watsonx 与 watsonx_text 来自仓库当前 Python 实现（watsonx/common_utils.py、chat/transformation.py、chat/handler.py、completion/transformation.py 与 types/llms/watsonx.py），没有对厂商页或实机的核对，第 37 任务的推迟说明由本节取代。实现放在 native crate 的 prompt 适配器上，两个适配器共用一个模块。鉴权走 `ibm_iam` 凭证：API key 在 IBM 固定端点 `https://iam.cloud.ibm.com/identity/token` 换成 Bearer，凭证里写了别的 `iam_endpoint` 一律拒绝（Python 允许用 `WATSONX_IAM_URL` 改端点），密钥只发给 IBM，只用凭证自带的 key，没有主机身份回退，客户端自带的 key 按 Bearer 直接发给部署基址。watsonx 发 `POST {base}/ml/v1/text/chat?version=`，body 是 `model_id`、`project_id`（没有则 `space_id`，两者都给时按 Python 取 project）、`messages`、`max_tokens`、`temperature`、`top_p`、`stop`、`seed`，按 chat completion 形状读应答。watsonx_text 发 `POST {base}/ml/v1/text/generation?version=`，body 是部署模板渲染的 `input`、`parameters`（`max_new_tokens`、`temperature`、`top_p`、`stop_sequences`、`random_seed`）和同样的范围字段，应答读 `results[0]`。`version` 取部署参数 `api_version`，缺省 `2024-03-13`。`deployment/<id>` 形的模型走 `/ml/v1/deployments/<id>/text/{chat,generation}` 且不带 model_id 与范围字段。部署必须给 `project_id` 或 `space_id`（deployment 模型除外），空值与两者都缺一律按配置错误在发送前失败。chat 只收 system、user、assistant 的纯文本消息，其余角色、非文本内容、工具、response_format、n 与流式都在发送前拒绝。应答带工具调用、不是恰好一个文本 choice、finish_reason 不在 stop、length、content_filter 内（生成接口为 eos_token、stop_sequence、max_tokens、token_limit，其他如 not_finished、cancelled、time_limit、error 一律按失败）都按失败，Python 对未知取值不拒绝。上限按未强制处理，所以带预算的调用会在准入时因无法给出上界而被拒。需要实机核对的点：`version` 的合法取值与是否必需、text/chat 是否接受 `stop` 与 `seed`、生成接口 `temperature` 在默认 greedy 解码下是否生效（Python 也不发 `decoding_method`）、`stop_reason` 的全部取值、各区域基址、IAM 响应字段（`access_token`、`expires_in`）、错误体形状、space 与 project 同时给出时的优先级。未做的部分：流式、工具、response_format、n、frequency_penalty 与 presence_penalty、decoding_method、moderations、zen API key 与自带 token、按模型名选 prompt 模板、emb、rerank、stt 与 a2a。

第 90 节补记（测试缺口）：服务端 `IbmIamSource` 拒绝凭证里非 IBM 固定端点的 `iam_endpoint`，该分支没有自动化测试，因为服务端的 TokenSource 目前没有测试挂载点（SAP、OCI、GDCH 的同类分支同样如此），由实机或后续服务端装配测试补上。适配器本身的变异检查（5 个变异体）都被各自的失败用例杀死。

## 91. P5 跟进批 C-19（2026-11-29，Python 参考，未录制）

gigachat 来自仓库当前 Python 实现（gigachat/chat/transformation.py、authenticator.py、utils.py），没有对厂商页或实机的核对，第 35 任务的未实现说明由本节取代。实现放在 native crate 的 prompt 适配器上，请求发到部署基址的 `/chat/completions`，body 是 `model`、`messages`、`max_tokens`、`temperature`、`top_p`，应答按 chat completion 形状读取，输入 token 数含 `precached_prompt_tokens`。`developer` 消息按 system 发，第一条之后的 system 按 user 发，temperature 为 0 时发 top_p 为 0 且不发 temperature，此时非零 top_p 一律拒绝（Python 取决于参数顺序）。令牌走 `oauth_client_credentials` 凭证：对凭证自带的 token endpoint 发 POST，HTTP Basic 认证（client_id:client_secret），每次请求带新的 `RqUID`（随机 UUID），表单体只有 `scope`（缺省 `GIGACHAT_API_PERS`），应答读 `access_token` 或 `tok`，过期时间读毫秒纪元的 `expires_at` 或 `exp`，缺省 300 秒，已过期的应答按失败。证书：服务的证书链不在平台信任库里，Python 靠关闭校验（`ssl_verify=False`）绕过，这里从不关闭校验。global 部署的 `ca_pem` 参数给出额外的 PEM 根证书（至少一张证书，不超过 64 KiB），追加在平台根证书之上，只作用于该部署的 API 主机与令牌端点，网关自己不携带也不下载任何根证书。组织部署一旦设置 `ca_pem`，在发送与取令牌之前就被拒绝，组织管理员不能增加信任根。只收 text 消息与 max_tokens、max_completion_tokens、temperature、top_p，工具、functions、response_format、stop（Python 静默丢弃）、流式、图片与文件、embeddings 一律拒绝或未做。带 function_call、不是恰好一个文本 choice、finish_reason 不是 stop 与 length 的应答按失败。上限按未强制处理，带预算的调用会在准入时因无法给出上界而被拒。需要实机核对的点：令牌端点是否接受 Basic 认证加表单 scope、`RqUID` 的格式要求、应答里 `expires_at` 的单位、finish_reason 的全部取值（含 blacklist、error）、`precached_prompt_tokens` 是否应计入输入、各 realm 的主机与端口、俄罗斯可信根证书能否直接作为 `ca_pem`。服务端 TokenSource（`ca_pem` 的组织拒绝与证书解析失败分支）没有自动化测试挂载点，由实机或服务端装配测试补上。

第 91 节补记（测试缺口）：没有 TLS 测试夹具，`TrustRoots` 追加到 `TlsProfile::ExtraRoots` 之后，经自定义根证书完成真实 TLS 握手的路径没有自动化测试，只有 PEM 解析、大小上限与组织部署拒绝由测试覆盖。握手成功与证书不在额外根里时握手失败这两个分支由实机或后续带 TLS 夹具的测试补上。

## 94. 提供方裁定批（2026-11-30，Python 参考，未录制）

这一批没有读过厂商页或实机，四项都留给凭证到位后的真实核对。cohere 498（UD-39）：Python 参考把 498 归 BadRequest，Rust 同；待核对 498 是否真的出现在生成之后，才能决定它是否可以进零结算清单，在此之前保持不进。anthropic-version（UD-41）：适配器缺省发 `2023-06-01`，部署参数 `anthropic_version` 可改；待核对官方接受的版本清单，以及 `2026-10-21` 及之后的版本是否确实拒绝 `temperature`、`top_p`、`top_k`（现按参考提交 `4bc7b81139` 的说法在参数矩阵里去掉这三项，没有实机证据）。strands_decider：SystemOne 体、SigV4 服务 `bedrock-agentcore`、会话头与运行时自报错误的映射来自 Python 参考（`strands_decider/decisions/transformation.py`），待核对真实 AgentCore 运行时对该请求体的应答、是否要求最短会话 id 长度、是否接受图片与资产，以及自报错误是否出现在非 2xx 状态里（现按 2xx 体读取，非 2xx 走按状态分类）；价格目录只有 `strands-decider-2B-hobson-v19` 一个条目且单价为 0（自托管，基础设施费另付），其他模型名按 `price_missing` 拒绝。UD-43：azure_ai 的 Claude `count_tokens` 取原生，待用 Foundry 的 `count_tokens` 核对它免费且被接受。
## 93. A2A chat 适配器与 `a2a/<agent>` 入口（2026-11-30，Python 参考，未录制）

`a2a` 适配器（`infra-providers-agents::a2a`）来自仓库当前 Python 实现（`litellm/llms/a2a/chat/transformation.py`、`common_utils.py`、`chat/streaming_iterator.py`），没有对任何真实 A2A agent 的核对，只有本地 `RecordingServer` 回放自写的应答。线上方法名是 `message/send` 与 `message/stream`（A2A 0.3，与 Python 一致，`SendMessage` 只作网关自己 A2A 路由的入站别名）。缺实机的分支：真实 agent 对 `configuration.blocking` 的处理（有的 agent 忽略它而先回 `submitted` 任务，此时取不到文本，调用以空文本完成），`message/stream` 的真实事件序列（`status-update` 的 `final` 位与 `artifact-update` 的拼接方式），`input-required` 与 `auth-required` 状态下的行为（适配器把它们当作未结束，流在其后断开按截断处理），以及带内联图片的 file part 是否被各 agent 接受。缺的是一个可调用的 A2A agent 端点，不需要云账号。

`model=a2a/<agent>` 入口（`app::agents::call::AgentCaller::chat`，由共享的 `/v1/chat/completions` 在 `Edge.agents` 装配时接入）同样只经本地回放验证。

## 92. P11 Task 27 vsix 打包登记（2026-12-01）

`@vscode/vsce` 4.1.1 已按精确版本锁进 `clients/vscode/package.json` 与 `package-lock.json`（用户 2026-11-30 授权的一次 `npm install --save-exact --save-dev --ignore-scripts`），`scripts/package.sh` 的真实打包已在本机跑通：vsix 含 8 个文件（清单、package.json、readme、LICENSE、`dist/src/*.js`），不含 source map、测试、src 与 node_modules。`client::vscode_package` 里两个真实打包用例需要 node、npm、unzip 与 `LITELLM_TEST_NETWORK=1`（`npm ci` 要联网），默认本地模式下按缺依赖跳过，所以联网打包只在显式开网络的环境里被覆盖，由发布环境补跑。未授权：向 VS Code Marketplace 或 Open VSX 发布。`vsce publish`、`ovsx publish` 与 token 都没有使用，`script_does_not_publish` 静态钉住脚本不含发布命令；发布需要用户自己的发布者账号与 token，由用户决定后另行登记。

## 95. P10 控制台脚手架（2026-11-30）

欠账：(1) `playground::key_obeys_budgets_and_rate_limits`（超预算 402、限流）需要带上游的数据面，未写；(2) Playwright 端到端（Task 45）未做，浏览器安装未获确认；(3) `console/openapi/admin.json` 与生成的 `schema.d.ts` 待 Task 7；(4) 生产嵌入（rust-embed）待获准下载该 crate，当前由 `[console] dist_dir` 目录提供；(5) `/ui/v1/logo`、`/ui/v1/favicon` 待 Task 33；(6) `/admin/v1/me` 的 `permissions` 与 `features` 待 Task 3 与 14，Aria 许可路径在测试里补丁 `/me`；(7) 数据面角色下 `/ui` 为 404 未用数据面进程验证；(8) `npm audit` 需要 `LITELLM_TEST_NETWORK=1`。

## 96. post_call pipeline 的流式缓冲阶段（2026-12-01）

`StageSpec::Pipeline` 只读流的文本：整条消息缓冲到 `StreamLimits.max_buffer`，消息结束时对完整文本运行 pipeline，所以流式 tool call 的参数它读不到。这一缺口按失败关闭处理而没有留作放行：请求带非空 `tools` 或 `functions` 且有 post_call pipeline 缓冲该流时在准入前以 400 拒绝；流里仍出现 tool call 时该流以 `PIPELINE_TOOL_REASON` 结束。剩下的是能力缺口而不是放行：带工具的流式请求在这类策略下不可用，补齐需要让缓冲阶段持有 tool call 并把它们交给步骤，留作后续，不需要凭证。缓冲上限取网关的 `StreamLimits`，超过上限的消息以 503 `guardrail_unavailable` 结束。本节没有实机项：用例只用本地驱动与 stub 上游。

## 97. 桥接 agent 的五个平台（2026-12-01，Python 参考，未录制）

langgraph（`POST {base}/runs/wait`）、langflow（`POST {base}/api/v1/run/{flow_id}`）、databricks_agent（serving endpoint 的 `/invocations`、统一的 `/serving-endpoints/responses`、Databricks App 的 `/responses`）、watsonx_orchestrate（IBM Cloud IAM 或 CP4D 换令牌，`/orchestrate/cpd/instances/{id}/v1/orchestrate/runs` 提交并轮询）、agentcore（官方 `bedrock-agentcore.{region}.amazonaws.com` 的 `runtimes/{arn}/invocations`，A2A `message/send` 信封）的请求与应答形状全部来自仓库当前 Python 实现，只用本地 `RecordingServer` 回放自写的应答验证，没有对任何真实平台核对。待实机核对的分支：langgraph 的 `runs/wait` 应答是否总含 `messages` 或 `values.messages`、最后一条 ai 消息的 content 是否可能是内容块列表；langflow 的 flow 不以 Chat Output 结尾时的应答；databricks 的 `output` 项类型与 App 的 `/responses` 是否接受只含 `input` 的体、是否要求 `model`；watsonx 的 run 状态集合（`completed`、`succeeded`、`failed`、`error`、`cancelled`）、轮询 2 秒 90 次是否够用、CP4D `authorize` 与 IAM 的应答字段；agentcore 是否接受 `messageId` 取网关请求 id、`contextId` 与会话头同值、会话 id 33 至 256 字符的限制、SigV4 服务名 `bedrock-agentcore`（`AwsCredentials::sign` 由 `infra-providers-aws` 实现，这里只用测试里的签名替身）、`.amazonaws.com.cn` 主机对 `aws-cn` 分区是否正确。未做：Databricks OAuth M2M 取令牌（凭证只支持头注入）、watsonx 令牌缓存（每次调用换一次令牌）、原生流（`message/stream` 取整段答案后以四个事件发出）、A2A `metadata` 转发（参考实现会合并转发，这里不转）。平台参数在专用列 `agents.bridge_config`（按 kind 分型，登记时校验）。databricks 回答里的 `usage` 字段形状（`input_tokens`、`output_tokens`）同样只来自 Python 参考，待实机核对；其余平台没有用量字段，按文本估算结算。缺的是各平台的可调用端点与凭证。

## 98. P10 页面批（p10-pages，Tasks 37、38、39、42、43，2026-12-01）

欠账与未验证项：(1) SCIM 一次性明文：网关侧由 `http_identity::admin_scim::scim_token_plaintext_is_in_the_creating_response_only`（带 scim 授权的进程内 AdminRig）覆盖；页面侧 `pages_admin_panel::scim_token_plaintext_is_shown_once_and_not_after_reload` 里那一次 POST 的应答由测试按网关自己的形状给出，因为服务进程只信任生产授权公钥，进程里不可能存在带 scim 授权的提供方。(2) 自锁确认（allowlist 写入排除当前 IP）属 p10-tenancy 的 Task 6，页面保留"尚不可用"说明。(3) 所有"网关没有该路由"的功能页面显示"尚不可用"并列出所缺路由，路由到位后改成列表或表单，不虚构调用。(4) Playwright 三个页面用例只在浏览器可用时跑。(5) 未用真实应答验证的形状：`mcp-settings/semantic-filter` 与 `platform-settings/auth` 的版本号在应答体的 `version` 里（没有 ETag），已按处理器源码改为 If-Match 取自该字段。

## 99. P10 运维面登记（Tasks 14、15、21、22、23；2026-12-01）

欠账（均为代码已写、未经真实依赖验证）：(1) 邀请投递：测试网关没有邮件通道，`accept_existing` 与 `resend` 只经记录型假 `InvitationDelivery` 验证；真实 SMTP 或 API 投递后，需验证重发链接只到达被邀请地址、旧链接立即失效。(2) SSO 已验证邮箱：`SessionRecord.sso_verified_email` 只在可信 provider 断言 `email_verified = true` 的 SSO 登录写入（`LoginOrchestrator::asserted_verified_email`），需用真实 OIDC provider（如 Keycloak）走一遍“登录、接受邀请”；本批次没有为登录路径写 provider 级测试。(3) 手动健康检查：`ActiveProbe::check_now` 对真实上游的调用与计费（`platform-system`、`org-system` 团队）未经真实上游验证，live 用例 `live::health_admin::manual_check_against_a_real_upstream` 未写。(4) 手动检查每 deployment 每分钟 1 次：窗口以库中最近 `manual` 行与本实例内存共同判定，多个实例同一瞬间并发各可多放行 1 次。(5) K8s pod 发现：`GET /deployments/{id}/k8s-pods` 的新查询只经假 `PodLookup` 验证，未对真实 CoreDNS 验证。(6) Redis cache flush：用有界 `SCAN` + `UNLINK` 按 namespace 的 hash tag 清除；集群模式下的行为只经单节点 Redis 验证。(7) secret 后端连接测试：`POST /system/secret-backends:test` 只报告配置状态，因为各后端没有不解析引用的连通性接口，真实连通性未验证。(8) 个人 provider 连接（`/me/provider-connections`）整体未实现，原因见 progress ledger。

(p10-ops 补充，2026-12-01) 个人 provider 连接：`live::provider_connections::github_device_flow`（真实 GitHub device flow、Copilot 席位检查与账户 login 查询）未写，现有测试只对本机假授权服务（`app::admin::provider_connections`）。手动健康检查的每分钟窗口由 Redis `SET NX PX` 保证，只经单个 Redis 与两个服务实例的测试验证；Redis 集群模式未验证。

## 100. request log chain (P10 Tasks 27 to 32)

欠账（实时或需要凭据）：(1) 请求日志写入器、PolicyCache 刷新与四个后台任务尚未接入 server 启动（需要 `[request_log]` 配置节与 `[postgres.pools] logging`），接入后需要一次带真实 PG 与 Redis 的端到端运行，核对 `request_logs` 行、rollup 精确计数与 `litellm_request_log_dropped_total`；(2) 正文加密只用可逆掩码替身测过，需要真实 `TeamSealer`（KEK 与 team DEK）读写的一次验收；(3) 流式请求的 served group、usage 与 cost、MCP、passthrough、A2A、WebSocket 关闭的请求日志钩子未接；(4) guardrail 决定与掩码正文没有调用方，正文在此之前不会保存；(5) 旧 `/spend/logs*`、`/gateway/*`、`/global/activity*`、`/model-insights*`、`/tag/*` 的对等 fixture 与 g33 行未写。

## 101. 旧 guardrail 名字收尾（2026-12-01）

javelin、aim、cato_networks、llm_shield_proxy 四个驱动来自 Python 参考（`git show a713ed6bab:litellm/proxy/guardrails/guardrail_hooks/<name>/`），没有厂商公开接口文档，只经本地假厂商验证，实机核对留给凭证到位后：(1) javelin：厂商已改名 Highflame，参考的默认主机 `api-dev.javelin.live` 是开发主机，驱动不设默认主机（`api_base` 必填）；待核对改名后 `/{version}/guardrail/{guard}/apply` 与 `x-javelin-apikey` 是否仍可用，以及干净应答是否省略 `assessments`（驱动按失败关闭，若实机省略需放宽）。(2) aim、cato_networks：`POST /fw/v1/analyze` 的请求与应答形状来自参考与 LiteLLM 公开页，Aim 自 2025-09 属 Cato；待核对 `api.aim.security`（Aim 页面仍列为默认主机，实机连通未验证）、两个厂商是否接受不带身份头（`x-*-user-email`、`x-*-gateway-key-alias`、`x-*-call-id` 因数据类别同意只发内容，不发送）的请求、post_call 只发回答不带请求时服务是否接受。WebSocket 流（`/fw/v1/analyze/stream`）不实现：驱动出口只有 HTTP，流式回答按流策略交给驱动的缓冲文本走 `/analyze`。(3) llm_shield_proxy：`/v1/guard/redact`、`/v1/guard/rehydrate` 只来自参考与仓库 README；`/v1/guard/rehydrate/stream` 不用，流式回答须选 `buffer_until_moderated`，否则占位符被切在两个窗口时会以碎片到达调用方（实机待验证）；参考对系统级文本用一次性 session（响应不还原），驱动里所有被检查文本共用请求的 session（`PiiVault::session_id`），系统提示里的原值若被模型复述会被还原，待核对。
pangea、crowdstrike_aidr：按 `not_implemented.toml` 记录的 2026-11-30 终止支持日期设为 retired（保存时拒绝，`driver_retired_service_ended`）；2026-12-01 联网复核没有找到厂商的终止支持公告（只确认 Pangea 已并入 CrowdStrike、产品仍在 CrowdStrike marketplace 列出），日期仍是 2026-11-15 记录的来源；若实际仍在运营，应改为用参考实现的驱动。lakera（-> lakera_v2）、noma（-> noma_v2）为 retired。agent_365 为 blocked：驱动拿不到调用方入站 token（凭证类请求头不进 `RequestFacts`），出口也固定在单一 origin，到不了 Entra token 端点。
pangea、crowdstrike_aidr 更正（2026-12-01，用户裁定覆盖上一段）：两者不再 retired，按 Python 参考实现驱动（`chat::AidrGuard`）。欠账：(1) 终止支持日期 2026-11-30 来自 2026-11-15 的记录，2026-12-01 联网复核没有找到厂商公告，服务是否仍在运营未知，两个驱动在服务终止后只会得到 transport 失败（按 `on_unreachable` 处理），需有凭证时实测。(2) 参考与文档不一致：参考读 `result.blocked`，文档写 `result.guard_output.blocked`；驱动两处任一为 true 即阻断，两处都没有布尔值则失败关闭（参考按放行）。(3) pangea 的 `/v1beta/guard` 不在文档页上；改写字段 pangea 读 `result.output.messages`，crowdstrike 读 `result.guard_output.messages`，来自参考，待实测；post_call 把回答作为 assistant 消息发 `event_type: output`（参考发 `input.choices`），服务是否接受待核对。(4) 不发 tools、model、user_id、extra_info（只发内容）。

## 102. MCP 授权服务器：ID-JAG、token exchange、BYOK 与上游授权（2026-12-01，未联网）

`app::oauth::exchange` 只经本地替身（`AssertionVerifier`、`PrincipalDirectory`、`ReplayGuard`）验证，没有对 Keycloak、Okta、Entra 的真实核对：ID-JAG 的 `aud` 取值（网关基址与 `{base}/mcp`）、`client_id` 声明是否必带、`cnf` 的出现形态、各 IdP 对 RFC 8693 `subject_token_type` 的接受范围，都按 RFC 7523、RFC 8693 与设计 §8.10.12 实现，待凭证到位后逐家核对。`/token` 的 HTTP Basic 客户端认证按 RFC 6749 §2.3.1（用户名与密码先做 form 编码），各客户端库的实际编码未核。`UpstreamConnect` 经 `AuthorizationCodeClient` 的授权码流在真实上游（带 DCR 或预注册客户端）上未跑过；CIMD（`client_id` 为 URL）只验证了本网关发布的文档形态与拉取侧的 URL 策略，没有对真实支持 CIMD 的授权服务器联调。
## 103. P10 数据页批（p10-pages-data，Tasks 40、41，2026-12-01）

这批页面按 feature/p10-models、p10-spend、p10-reqlogs、p10-ops、p10-tenancy 的路由处理器和 DTO 编写，那些分支合并前没有任何一页在真实网关上跑过，合并后要整批重跑 `console::pages_models`、`console::pages_usage` 与四个 Playwright 用例。欠账：(1) `pages_usage::request_body_viewer_requires_the_read_body_permission_and_renders_as_text` 与 `logs.spec.ts` 靠一次被网关拒绝的数据面请求（未知模型）产生带正文的请求日志，该请求是否进入请求日志、正文模式 `all` 下是否保存，只有合并后才能确认。(2) `spend-export.spec.ts` 等待后台任务把导出做成 `succeeded`，要求测试进程里的任务运行器在跑 `spend_export_build`。(3) `auto_router`、`passthrough_route_acl` 里只有后者有控件（key 的 `allowed_passthrough_routes`）；`router-profiles`、`tools`、`compliance-checks`、`subscription-accounts`、guardrail 评估设置在任何分支都没有路由，对应功能键显示“尚不可用”并列出设计里的路由名，`cost-optimization` 与 `models-and-endpoints` 的 `gated` 里因此不含 `auto_router`。(4) 价格覆盖的 PATCH 没有 If-Match（以 `revision` 为版本线），If-Match 的编辑路径由成本调整 `cost-adjustments` 承担。(5) 首页发行说明读 `console/src/pages/widgets/releaseNotes.json`，当前无条目，条目由发布流程写入。(6) `/utils/transform_request` 是数据面实际路由（设计写的是 `/v1/utils/transform_request`），能力 `transform_debug` 由网关判定。

## 104. MCP OAuth package, completion pass 3 (2026-12-01, not compiled, no network)

Bridge flow (`/{s}/authorize`, `/callback`, `/{s}/token`) against a real upstream authorization server with DCR or a pre-registered client: the upstream `state` and `iss` handling, the redirect URI the upstream accepts (the gateway callback), and the refresh token rotation of real upstreams are covered only by the in-memory fake. ID-JAG and token exchange against Keycloak, Okta and Entra with the production `IdentityAssertions` (audience values, `client_id` claim, `subject_token_type`) are covered only by the local fake IdP; the mapped key's limits are stored on the grant but no admission path reads them yet. A stdio tool call through the gateway with a real sandbox runner (`[sandbox_client]` with mTLS) is not run end to end: the connector against a real runner is tested without the production inputs, and the production inputs without a runner.

## 105. MCP draft OAuth relay (2026-12-01, not compiled, no network)

The draft relay (`/admin/v1/mcp-server-drafts/{id}/oauth/{register,authorize}` and the `/callback` hand-off) is covered against `FakeOAuthServer` and in-memory fakes only. Not run against a real authorization server with dynamic registration (Keycloak, Okta, Auth0, a real MCP server's own AS): which `error` codes real servers answer a refused RFC 7591 request with, whether they accept the gateway callback as the only redirect, whether they hand out `client_secret_expires_at` and registration management fields the gateway must ignore, and RFC 9728 resource documents whose `resource` differs from the server URL by a trailing slash or path. The admin console page that drives the relay (opens `authorization_url`, returns to `return_to`) is not part of this branch.

## (number at merge) P5 provider wiring (2026-12-02, not compiled, no network)

sagemaker_chat and sagemaker_nova: a real SageMaker endpoint per container (TGI Messages API, Nova): the real `PayloadPart` byte layout (raw event payload versus a JSON wrapper), whether `stream_options.include_usage` is honoured (otherwise every stream settles as estimated), the inference component header, the Nova body without `model`, and the catalog or override price of the endpoint name.

reducto: the upload leg (`POST /upload?extension=` with an empty JSON body, then `PUT` of the document bytes to the presigned address) is the documented flow but the reference page does not say how the file is encoded; it is checked only against a fake server. Needs a Reducto key: the real upload answer and PUT content type, `reducto://{file_id}` as parse input, `usage.credits` presence per model, the `url` result form (`force_url_result` or a large answer), and `settings.model` values `r-1`, `r-1-mini`, `legacy` (the vendor's default moves on 2026-12-07). Pages of the answer are one page holding every chunk because the documented chunk fields carry no page number. azure_ai/doc-intelligence: a real resource key for the analyze 202, the `Operation-Location` host (must equal the deployment's host), `Retry-After` pacing, `base64Source` size limit, and the `ocr_cost_per_page` catalog prices. text-completion-codestral: a real Codestral key for the FIM chat-shaped answer and its streamed deltas. Spec attestations: a platform attestation of an appended spec and a real contract overage to exercise `provider_spec_review`; the leader job and the 10 s directory reload were never run in a started server. vertex_ai_beta: no v1beta1 route is served, to be revisited when context caching is served.

## (number at merge) P6/P8 residuals (2026-12-02, not compiled, no network)

- Azure Storage SharedKey (`azure_blob` with `account_name` and `account_key`) is checked against the documented signature strings and a recomputed HMAC only; no real storage account accepted a signed DFS create, append or flush call. The page gives no key for its example signature, so no end-to-end signature vector exists.
- Trusted-header and authentication-webhook authentication on `/admin/v1` is covered with a context-reading fake authenticator; no real oauth2-proxy or webhook endpoint was used.

## (number at merge) P9 cache backends (semantic stores and object store L2, not compiled, no network)

Live cases not run, no credentials or services: `live::cache::{qdrant, valkey_semantic}` (a real Qdrant: collection creation with the first vector's dimension, the `has_id` and `range` filters, `score_threshold` semantics on cosine, API key header; a real Valkey: the five-key namespace scripts, `TIME` inside a script, `ZPOPMIN` eviction) and `live::cache::{s3, gcs, azure_blob}` (path-style addressing on real regional S3 endpoints and on S3-compatible stores, SigV4 with the host credential chain and with assumed roles; the GCS XML API with a real service account and ADC; Azure Blob with `x-ms-version` 2021-08-06 under a bearer token from a service principal and from the default chain). The fakes check the request construction, signing and error classification only; metadata header casing returned by the real services (`x-amz-meta-*`, `x-goog-meta-*`, `x-ms-meta-*` come back lowercased by HTTP/2 and as sent by HTTP/1) and the real status codes for expired credentials are unverified. Bucket lifecycle rules that reclaim expired objects are deployment configuration; the TTL check on read is authoritative.

## (number at merge) request log remainders and secret backend canaries
- `system/secret-backends:test` with a real `health_reference` against Vault, CyberArk, AWS Secrets Manager or KMS, GCP and Azure Key Vault: the suite proves the probe with a fake backend only (outcome, error class, latency, no value, no backend text). Needs a reachable backend with a canary secret per backend and credentials; record the error class of a wrong path (`not_found`) and of a refused token (`denied`).
- An MCP tool call over a real upstream server leaves one request log record with its cost: the suite uses the fake connector of the MCP call rig.

## (number at merge) workflows and compliance (2026-12-02, not compiled, no network)

Compliance: the golden inputs are built from the rule's own branches, not taken from real spend logs (the design asks for real `guardrail_information` samples, plan P9 debt table); a desensitised sample set from the reference deployment would pin the mode judgement against real shapes (string, list, `{default, tags}`). The admin check rebuilds its input from the gateway's own stores, so `model` comes from the requested model group of the first spend event and `mode` from the row's actual mode; a live run with a real request that went through pre_call and post_call guardrails should confirm the report reads as an operator expects. Workflows: the `/v1/workflows/runs*` routes are now mounted, but no external orchestrator has written to them; a live run of an orchestrator with a `workflows:write` service-account key (event ordering, status mapping, run visibility from the console) is not done.

## 106. MCP draft client secret migration (feature/mcp-debts, 2026-12-02, not compiled, no network)

A confidential client registered at a real authorization server through the draft relay and then saved (`POST /admin/v1/mcp-server-drafts/{id}/save`) is covered only against `FakeOAuthServer`, in-memory fakes and a real PostgreSQL credential store (`http_mcp::admin_servers::a_confidential_clients_secret_is_saved_as_a_credential_of_the_server_owner`). Not run: a live DCR server that returns a `client_secret` and then accepts the saved server's per-user authorization with that secret (`client_secret_basic`, and `client_secret_post` which the gateway currently cannot select, see the ledger), and the `client_secret_expires_at` of such a client (the client row expires, the credential row does not). Needs a DCR capable authorization server (Keycloak with open registration, or a vendor MCP server).

| `infra_mcp::fault_injection::adr008_s1_to_s8_on_redis_cluster` | 需要 `LITELLM_TEST_REDIS_CLUSTER_URLS`（G7）。两个 `litellm-server` 进程配置 `redis.mode = "cluster"`，跑 adr_008 S1 至 S8（持有流、未知会话 404、他实例服务并回放、他主体 404 无事件、第二条流使第一条结束）。local 模式 skip 并写 `skipped.tsv`，release 与 record 模式失败。进程写入的集群键靠 TTL 过期（单点前缀清理够不到集群） |

## (number at merge) Semantic tool filter (2026-12-02, not compiled)

The filter is covered only against a scripted embedding model, an in-memory index and a scripted tool source; the Redis index has its own test. Not run: a real embedding model group (context-overflow wording of each provider, which error maps to `EmbedFailure::ContextOverflow`), the Redis index under a real tool catalog, and the production tool source and embedder, which do not exist yet (see the P7 ledger).

## (number at merge) Semantic tool filter production path (2026-12-02, not compiled)

`SubCallRunner::embed_unbooked` and the `CatalogToolSource` classification run only against fakes: not run against a real embedding adapter (which upstream error class an over-long embedding input maps to, usage reporting of each adapter) nor against the real catalog and authorizer with a caller whose access differs from the platform's. The response headers `x-litellm-semantic-filter(-tools)` are covered by the typed pipeline only, not through a real proxy in front.

## (number at merge) Semantic tool filter overflow alert (2026-12-02), accepted design gap

The embedding-context-overflow alert of the semantic tool filter goes to `LogAlerts` (a structured `mcp_semantic_filter_context_overflow` warning), not to the alert router: the design defines no `AlertType` for it, so there is nothing to route. Accepted by the coordinator; an `AlertType` and its detector settings need a design decision first (design §8.10.11 asks for "退回不过滤并告警" without naming the alert).

## (number at merge) Managed agent identity (Entra)

Debt of P9 Task 31, 2026-12-02. The verification path (JWKS fetch, claim classification, owner-scope issuer trust, route allowlist) is covered by a local scripted provider; nothing ran against Microsoft Entra.

| Case | What a live run must show | Needs |
|---|---|---|
| Application token of a registered Enterprise application | `azp`, `tid`, `oid` equal to the binding's service principal and `roles` carrying the required roles are accepted, on a JWK Set the real tenant publishes | An Entra tenant, an app registration with an app role, a service principal |
| Delegated token | `scp` covers the required scopes and the person was registered as a verified subject by an interactive Microsoft login | The same tenant and a user |
| Native agent-user token | `xms_sub_fct` containing 13 is refused | An Entra agent-user identity |

## (number at merge) router controls: tag routing, provider budgets, priority queue

- The User-Agent for the tag regex fallback comes from the inbound request headers; routings made without a client request (the realtime session engine) carry none and never match a regex.
- Redis cluster-mode behaviour of the queue scripts (single slot per group) is untested against a real cluster.

## (number at merge) P9 gateway misc: Claude Code gateway telemetry, beta header catalog, decisions for six providers (2026-12-02, not compiled, no network)

Claude Code gateway (Task 53): the aliases were tested against typed stubs and the in-process inference router only; not run against a real Claude Code client (device flow through `/claude_code_gateway/oauth/*`, whether the client follows the issuer URLs the metadata names, which are the canonical ones). The telemetry sinks answer `{}` with 200; what OTLP exporters of the client do with that body is not recorded.

Beta header catalog (Task 51): the embedded document is the reference file as of a713ed6bab, not fetched. A real refresh from `raw.githubusercontent.com/.../anthropic_beta_headers_config.json`, the size of the live file against `MAX_BETA_CATALOG_BYTES` (1 MiB) and the 500 per mille shrink guard against a real edit of the file are not run. Whether Anthropic accepts the renamed betas (`advanced-tool-use-2025-11-20` as `tool-search-tool-2025-10-19` on Bedrock and Vertex) is the reference's claim; only the Anthropic adapter consumes the catalog, so no real Bedrock or Vertex call exercises the mapping.

Decisions (Task 15b), live cases `live::decisions_hosted_providers::<provider>` skip without credentials: openrouter `/alpha/decisions`, perplexity `/v1/decisions`, hosted_vllm and lm_studio `/v1/systemone` with images, databricks `ai_decide` (workspace root path, answer wrapper, `probability` rename) and serving endpoint `invocations`, azure_ai `/providers/microsoft/v1/systemone`. Open points: azure_ai accepts only deployment names starting with `microsoft-decision` (the reference accepts any name); a Databricks workspace behind a path prefix other than `/serving-endpoints`; whether openrouter reports `usage.cost` for decisions (not read on purpose); hosted_vllm and lm_studio image size limits (none declared, the reference declares none).

## (number at merge) policy templates and agent guardrails
- Remote policy template list: needs a reachable public URL and the real list format; the refresh runs once at startup (no periodic job). Live check: configure `[policy] templates_url`, start, `GET /admin/v1/policy-templates` shows the remote ids; a private address is refused.
- `SubCallAssist` billing end to end (origin `policy_template_assist` on the system team of the caller's organization) needs a live model; the budget-denied path is covered with a stand-in only.
- Databricks OAuth M2M for agents needs a live workspace and service principal; an agent on a Databricks App host is refused by the workspace binding.
- Agent guardrails check the message only (`pre_call`); the agent's answer is not checked.
- A stream of an agent with a `post_call` guardrail is held whole before it is sent (the client sees no event until the agent has finished); a live check measures the added latency against an agent that streams for long.

## (number at merge) compression, skills injection and code execution (2026-12-02, not compiled)

`live::skills::real_anthropic_skill_roundtrip` is not written: it needs an Anthropic key and a running sandbox runner with a `code_exec` backend, neither of which exists here. Owed at the first run with both: a request with `container.skills` of a stored skill with files against a real Claude model must (1) accept the Anthropic-format skill tools and the `litellm_code_execution` tool, (2) answer the model's `tool_use` through the real runner, and (3) return the final message with `litellm_generated_files`. Also owed: the Responses `code_interpreter` interception against a real OpenAI Responses model (the flat function tool format and the `function_call_output` rerun input), and the `compression_interception` retrieval rerun against a real `/v1/messages` model (the `tool_result` blocks and the `retrieval id` marker in the tool description must survive the provider unchanged). The plugins are not mounted in the server: mounting needs the pipeline's rerun path (`RerunModel`), see the ledger entry.

## (number at merge) P11 client 与 CLI（2026-12-02，未编译，无真实网关）

(1) `cli::login_e2e`（PKCE 登录、device 流程、`whoami`、`logout`、refresh token 复用撤销整个 family、停用用户的 refresh、CLI 令牌不能调用推理）没有在真实网关上跑过：现有的 `cli::login` 用例只用脚本化的 HTTP 对端回答 OAuth 线格式。需要真实 `litellm-server`、PG、Redis 与本地密码账户，并且依赖 feature/server-cli 的 `POST /admin/v1/me/cli-keys` 与管理面接受网关 OAuth 令牌（E-T1-6、E-T1-7，授权码流程的 grant audience 必须是聚合资源 `{public_base}/mcp`，登录入口已请求该资源，真实授权服务器是否把它写成 audience 待核对）。(2) Codex Stop hook 的输入 JSON 形状：`statusline --codex-hook` 假设含 `session_id`，没有对真实 Codex 核对（见 P11 计划 DESIGN-GAP P11-DG2）。(3) `client::sdk_replacement` 与 `client::data_plane` 对真实网关的 `/v1/utils/*`、`/v1/models/{id}?expand=model_info` 调用没有验证，本机用例只证明 client 发出的方法与路径。(4) OS keyring 只在 macOS 与 Windows 编译，没有在真实 Keychain 与 Credential Manager 上跑过；Linux 的 Secret Service 与 musl 构建证据（OD-5）未取得。(5) `webbrowser::open` 在真实桌面与 SSH 会话上的行为未核对。

## (number at merge) Terraform provider (P11 Tasks 28 to 31, 2026-12-02)

Debts: (1) P11-G5: Go and Terraform were not exercised: the provider was written without running `go` (no go.sum, nothing compiled, unit and acceptance tests never run); first GO step is `go mod tidy`, `go vet ./...`, `go test ./...`, then `client::terraform::acceptance_against_a_real_gateway` (needs `terraform`, network, PG and Redis). (2) P11-G4: the case `client::terraform::acceptance_against_a_containerized_gateway` was deleted by lane test-debt (2026-12-06); its debt row is removed, and Terraform acceptance is owed by `client::terraform::acceptance_against_a_real_gateway` (P11-G5). (3) Wire shapes were taken from console/openapi/admin.json and the handler sources only; not verified against a running gateway: the ETag on read of every resource (the provider falls back to the body `version`), the service-account role that may hold `admin:write` (the Rust case uses `platform_admin`), and whether a revoked key's GET answers 404 or a view with `deleted`. (4) Not managed (separate routes with their own version): model-group aliases, fallbacks, routing-policy, cache-policy, visibility; access-group members; team, project and tenant limit-policy, logging-policy and policy attachments by route. (5) Release: Registry signing and publication need the maintainer's GPG key and Registry account (OD-9); `.goreleaser.yaml` is a draft that nothing runs.

## P7 阶段收尾汇总（计划 Task 43，2026-12-02，MCP 网关与 sandbox-runner）

本节只汇总，逐项细节在各引用节。变量只写名字与含义，不登记值。P7 的 A.2 验收行（MCP 与 Tool 管理）在设计附录 A.2 全部记"实现中"，没有"已验收"：Task 41、42 的验收用例写在分支 `feature/mcp-interop-tests` 的提交 `22fde9a734`，**该分支已合入树 `989c3bd317`（2026-12-02 订正）**，用例尚未在合并后的树上运行与通过（见下），且下列 live 项未清偿。

| 项 | 用例或事项 | 变量与环境（含义） | 阻塞 | 登记位置 |
|---|---|---|---|---|
| Task 9、16、42 | `infra_redis::mcp::cluster_claim_publish_and_index_steps_do_not_crossslot`、`cluster_create_append_and_enforce_cap_run_on_three_slots`、`infra_mcp::sessions::s1_to_s8_on_redis_cluster`；Task 42 的 `infra_mcp::fault_injection::adr008_s1_to_s8_on_redis_cluster`（已写，`22fde9a734`，已合入树 `989c3bd317`，未运行） | `LITELLM_TEST_REDIS_CLUSTER_URLS`（G7，逗号分隔的集群节点 URL） | adr_008 后续测试 1 的集群部分 | 第 47 节 |
| Task 10 | `infra_mcp::upstream::live_public_server_roundtrip` | `LITELLM_TEST_MCP_PUBLIC_URL`（一个无需认证的公共 streamable HTTP MCP server） | 上游客户端的真实互通；计划"公共第三方 MCP server 与其 OAuth 凭证"项 | 第 48 节 |
| Task 12 | `infra_mcp::oauth::keycloak_client_credentials_roundtrip` | `LITELLM_TEST_KEYCLOAK_URL`、`..._ADMIN_USER`、`..._ADMIN_PASSWORD`（G9，Keycloak 26.x 加 JDK 21） | 上游 OAuth 出站验收 | 第 49 节 |
| Task 13 | `infra_mcp::oauth::keycloak_authorization_code_with_identity_binding` | 同 G9；用例经 `Browser` 登录 | 授权码流程与身份绑定验收 | 第 50 节 |
| Task 14 | `infra_mcp::oauth::live_okta_or_entra_token_exchange` | `LITELLM_TEST_IDP_EXCHANGE_URL`（IdP 的 token exchange 端点）、`LITELLM_TEST_IDP_CLIENT_ID`、`LITELLM_TEST_IDP_CLIENT_SECRET`、`LITELLM_TEST_IDP_SUBJECT_TOKEN`（待换的 subject token），可选 `LITELLM_TEST_IDP_AUDIENCE`、`LITELLM_TEST_IDP_PROFILE`（`entra_obo` 取 OBO，缺省 RFC 8693）。**计划写的变量名 `LITELLM_TEST_OKTA_*`、`LITELLM_TEST_ENTRA_*` 与代码不符，以代码为准**（P6 的 `LITELLM_TEST_ENTRA_*` 属 G10，是另一组用例） | token exchange 与 ID-JAG 的 IdP 侧验收；Okta 或 Entra 租户 | 本节；第 102、104 节 |
| Task 28 | ID-JAG 与 token exchange 对网关授权服务器的 Keycloak 用例 `http_mcp::oauth::keycloak_idjag_and_token_exchange_against_gateway_as` 与 `live_okta_or_entra_idjag`：均**未写**（只有本地假 IdP 的 `http_mcp::oauth::idjag_and_token_exchange_issue_gateway_credentials_through_the_token_route`） | G9、`LITELLM_TEST_IDP_*` 同 Task 14，另需 Okta 或 Entra 的 ID-JAG 配置 | 授权服务器的真实 IdP 联动验收；各 IdP 对 `aud`、`client_id` 声明、`cnf`、`subject_token_type` 的取值核对 | 第 102、104 节 |
| Task 28、25–27 | bridge 与 draft 中继对真实带 DCR 的授权服务器、CIMD 对真实支持方 | 带动态注册的授权服务器（Keycloak 开放注册、Auth0、厂商 MCP server 自带 AS） | 同上 | 第 104、105 节；分支 `feature/mcp-debts`（已合入树 `989c3bd317`）另有第 106 节（机密 client secret 迁移，`client_secret_post`） |
| Task 1、33 | `infra_postgres::schema::sandbox_privileges_split_between_runner_and_gateway_roles`；`sandbox_runner::runner_db_role_cannot_read_gateway_business_tables`（未写） | 具备 `CREATEROLE` 的测试账号（或超级用户） | runner 与网关数据库角色边界的断言 | 第 46 节、P7 Tasks 33 至 37 节 |
| Task 35 | Docker 与 Kubernetes 后端 | G18（`LITELLM_TEST_DOCKER=1`）、G19（`LITELLM_TEST_K8S_KUBECONFIG`） | `adr_048` 的隔离强度只对 `local` 后端有测试，容器后端只测到清单层 | 第 1 节 G18、G19；P7 Tasks 33 至 37 节 |
| Task 34 | `sandbox_runner::resource_limits_are_enforced_on_linux`（计划 OD-3 的用例名，**测试套件中尚不存在**） | 一台 Linux 主机（macOS 上 `RLIMIT_AS`、`RLIMIT_NPROC` 不可靠，应记 skip 并写明原因，不当作通过） | local 后端 rlimit 的真实验证；P7 台账 Task 37 行记"Linux 上的资源限制强制是 live 欠账" | P7 台账 |
| Task 36 | 带真实 runner 与 mTLS 的整条 stdio 工具调用（经网关全链路） | 一个运行中的 sandbox-runner 与证书 | 连接器对真实 runner 已测，整条链未测 | 第 104 节 |
| Task 41 | `mcp_interop::matrix_cell_*`（11 个有效单元格）、`invalid_cells_are_rejected_explicitly`、`security_regression_*` | 无 live 变量；已写在分支 `feature/mcp-interop-tests` 的提交 `22fde9a734`（已合入树 `989c3bd317`，`tests/test_suite/suite/mcp_interop.rs`），无效单元格的生产修复是否完成未核对，用例通过前不记验收 | P7 退出条件"MCP 互操作矩阵"与 A.2 的"已验收" | 本节 |
| Task 42 | `infra_mcp::fault_injection::sigkill_owner_then_resume_elsewhere`、`sigterm_drain_writes_retry_and_replays`、`three_instances_rolling_restart_keeps_sessions`、`redis_failover_midstream_fails_loudly_never_silently`（均已写，`22fde9a734`，已合入树 `989c3bd317`，未运行） | 真实 Redis；`redis_failover_midstream` 另需 `LITELLM_TEST_REDIS_FAILOVER_CMD`（一次性 Redis 的主从切换命令） | adr_008 后续测试 2、3（`sigkill_owner_then_resume_elsewhere`、`sigterm_drain_writes_retry_and_replays` 覆盖） | 本节；adr_008 文末 |

**原依赖未合并分支的 live 欠账（以下分支均已合入树 `989c3bd317`，2026-12-02 订正，逐项仍待在合并后的树上核对）**：`feature/mcp-semantic-filter` 的三节登记（语义过滤对真实 embedding 模型组、上下文超限错误的各厂商措辞、`SubCallRunner::embed_unbooked` 对真实适配器、响应头经真实代理）；`feature/mcp-debts` 的第 106 节；`feature/mcp-features` 的 sampling、elicitation、订阅与 progress 只对替身上游与真实 rmcp 处理器测过，无真实上游登记；`feature/tool-bridge` 的工具循环只对 `StubChat` 测过，无经真实 HTTP 路由加假 MCP 上游的端到端用例。

## (number at merge) P12 drill harness (Tasks 30 to 37, 2026-12-02, not compiled, no live environment)

Written and runnable locally (skip rows when a binary is missing): the drill target policy, the RTO rule, `drill_probe`, the ledger check, a local PostgreSQL outage, a Redis total loss on a Redis the case starts, a rolling restart of two instances with `/health/drain`, a dump and restore, the capability switch and the scheduled task inventory. None of it has been compiled or run.

BLOCKED-LIVE (cases written, need the environment of user input U4, G7, G8, G14; skipped in `local`, failing in `release`):
- `e2e::drills::pg_failover_under_load_meets_the_frozen_rto_and_rpo`: a disposable primary with a synchronous standby, `LITELLM_TEST_PG_FAILOVER_CMD`, a drill gateway and database (`litellm_drill_*`, attestation, confirmation), optionally the 30% mixed load. The RTO bound is the proposal of OD-5 (120 s, not frozen). The "no upstream call during the refusal window" part is read from the upstream mock of the drill environment by hand (the harness has no access to it).
- `e2e::drills::redis_cluster_failover_meets_the_frozen_rto_with_the_ledger_untouched`: a disposable Redis Cluster and `LITELLM_TEST_REDIS_FAILOVER_CMD`, a canary key with a rate limit. The RTO bound is the proposal of OD-5 (30 s, not frozen).
- `e2e::drills::binary_swap_within_one_schema_version_keeps_the_ledger_consistent`: `LITELLM_TEST_PREVIOUS_SERVER_BIN`. The plan says the previous binary exits with code 2 on a different schema hash. The server exits with 3 (`Exit::Schema`, `schema_mismatch`), the case asserts 3.

Not covered by any case (open, with the reason):
- Redis total loss (design 13.1): UI session invalidation, MCP session metadata and event cache loss, cold cache start, cooldown and affinity rebuild. They need a console login and an MCP session in the case and were not written.
- Rolling release (design 13): ordinary calls, background Responses, WebSocket sessions (passthrough over `WsUpstream`) and the async job hand-over (`app::async_jobs::poller`, typed stub) have cases. Process-level classes in `e2e/drills/rolling_sessions.rs` (written, not yet compiled or run): a realtime session over an OpenAI deployment pointed at the local `WsUpstream`, an MCP `Last-Event-ID` resume on another instance, and an async job (OpenAI video against a local HTTP fake) finished once by the replacement. Open: the Responses WebSocket has no local upstream (live case only). The plan id `rolling_restart_drains_each_connection_class` is deliberately not used.
- Rollback: the switches design 13 asks for (design line 7292) now exist (endpoints, providers, guardrails, smart routing, see `docs/release/dr-drills.md` and the design write-back). Open: the endpoint family table covers every served route of the data-plane table except the surfaces listed as exempt in `api_http::capability_switch` (identity, health, MCP, decisions, memory, traces, workflows, harness sessions, guardrail apply, session summary), for which no switch is ruled; a policy that requires a guardrail the switch removed (or a deleted one, as a mount or as a pipeline step) is refused 503 `policy_unresolvable` and tested at resolver level; the policy engine is wired on `feature/policy-a2a` (`SnapshotPolicySource` over `PolicyResolver<PgPolicyRepo>` replaces `NoPolicySource` in `crates/server/src/p8_wiring.rs`); process-level policy case owed after merge; the guardrail switch is tested at the client (a blocked request passes with the switch off), the smart routing switch only as "a request naming a router profile is refused with the switch on and off", because the call pipeline refuses every smart router group (`inference/pipeline.rs`) and no request is routed by a profile. Configuration rollback has one contract, the catalog rollback (`config_rollback_through_catalog_version_rollback_restores_the_previous_version`).
- KEK loss: covered by `kek_loss_without_backup_makes_the_instance_not_ready_and_leaves_the_ledger` (readiness and ledger only). Open: credential re-entry and Responses expiry after a KEK loss.
- Backup: the DEK plaintext check is `a_team_data_key_in_plaintext_is_in_no_table_and_no_log` (unwraps the key with the test copy of the KEK and scans a data-only dump and the server output in hex and base64 forms).
- Task 36 (closed 2026-12-02): lifting the maintenance mode is audited by `PgRestoreGate::record_maintenance`, the restore gate is `litellm-server restore-gate`; cases `lifting_maintenance_writes_an_audit_row` and `restore_never_resurrects_revoked_keys_or_deleted_resources`. Gate record types now also cover teams, projects, credentials, MCP servers, prompts, grants, memberships, model groups, deployments, search tools and agents (each repository has its delete, no DESIGN-GAP); still open: resources with no record type yet, and a hard refusal to lift without a verified gate (it is a WARN, design write-back in 13.1).
- Task 36 permission: the plan says `billing_admin`, the design (8.11, ruling of 2026-12-01) and the code say `platform_admin` only. The existing cases assert the ruling.
- Task 37: rows of A.3.10 and of the section 8.16 table without a `JobName` (per-instance loops and not implemented tasks) cannot be checked against the scheduler registry. They are listed in `app::jobs_inventory` (`InstanceLoop`, `NOT_A_SCHEDULED_JOB`) and stay open in the design (`未开始` rows 1, 2, 3, 14, 20). Design rows 1, 14 and 17 look stale against the code (the model info loop and the heartbeat cleanup exist). The roadmap prose list of job ownership is not parsed; the section 8.16 table is.
- The frozen RTO values of plan OD-5 are still proposals: PostgreSQL 120 s, Redis 30 s.

## (number at merge) P11 debt groups P11-G1 to P11-G12 (2026-12-02, filled at closeout; nothing was run)

The P11 plan (Task 43 Step 7) asked for twelve groups numbered after the largest G number of the register. They are kept under the labels the P11 reports already use (P11-G1 to P11-G12) and do not take global G numbers: G18 and G19 belong to P7, and the P5 plan has reserved G22 to G25, so a sequential mapping would collide. Switches are the existing G1 switch group (`LITELLM_TEST_NETWORK=1`, `LITELLM_TEST_MODE`). Variables are named, never valued. None of the rows is cleared: every case below is written or specified and none has run on the merged tree.

| Group | What is not verified | Case or command | Needs | State |
|---|---|---|---|---|
| P11-G1 | The real runs of the GitHub Actions workflows (`ci-linux`, `supply-chain`, `release`, `saml-xmlsec1-crosscheck` first success, aarch64, reproducible CLI build) | `deploy::ci` static cases; `deploy::release::two_builds_of_the_cli_are_byte_identical` on a Linux runner | A push to GitHub by the user. Only `.github/workflows/saml-xmlsec1-crosscheck.yml` exists; the other workflows are not written (ruling "CI later, not now", E-OD1-1, 2026-11-12) | BLOCKED-LIVE, mostly not written |
| P11-G2 | First pass of the xmlsec1 cross-check (P6 E-T21-2 verification debt) | `saml-xmlsec1-crosscheck.yml` | GitHub runner with `xmlsec1` | BLOCKED-LIVE |
| P11-G3 | Image build and run on Docker, `helm install` to kind, rolling upgrade, `db-init`, compose stack up, a real vulnerability scan and cosign verification | `deploy::docker`, `deploy::compose`, `deploy::helm` (static cases exist) | Docker, Kubernetes (kind), the user's OIDC and Rekor consent for cosign (P11 OD-8, not confirmed) | BLOCKED-LIVE |
| P11-G4 | Terraform acceptance with a containerized gateway | case deleted 2026-12-06 (lane test-debt); covered by `client::terraform::acceptance_against_a_real_gateway` (P11-G5) | The distroless image and a compose or testcontainers start | BLOCKED-LIVE |
| P11-G5 | Go and Terraform were never run: no `go.sum`, `go vet`, `go test`; the AWS and GCP modules were never `terraform validate`d | `client::terraform::acceptance_against_a_real_gateway`; `client::terraform::*`; `deploy::terraform_modules` | `go`, `terraform`, network (module download), PG and Redis | BLOCKED-LIVE |
| P11-G6 | VS Code host cases of the extension | `@vscode/test-electron` cases | A downloaded VS Code and network | BLOCKED-LIVE |
| P11-G7 | Chart and image linting | `helm template`, `kubeconform`, `hadolint` cases | The three tools (installation needs the user's confirmation); they skip locally | BLOCKED-LIVE |
| P11-G8 | Windows run of the CLI | Build target `x86_64-pc-windows-msvc` (compile only, P11 OD-13) | A Windows host | BLOCKED-LIVE |
| P11-G9 | Real publication to every destination (crates.io, VS Code Marketplace, Open VSX, Terraform Registry, Homebrew tap, OCI registry) | Release workflow with `publish: false` default | The user's accounts, tokens and signing keys. `litellm-client` publication is deferred as a whole (`adr_045`) | BLOCKED-LIVE, user decision |
| P11-G10 | Tool installs: `cargo-cyclonedx`, `cargo-llvm-cov`; the coverage numbers of the phase exit | `cargo llvm-cov` on the test suite | The user's confirmation to install | DEFERRED, not run |
| P11-G11 | `docker compose config` against the compose file | Static Rust checks exist; the tool check does not | Docker | BLOCKED-LIVE |
| P11-G12 | `npm ci`, `tsc` and `go mod download` need the network | `client::vscode::node_unit_tests_pass` and the SDK cases | `LITELLM_TEST_NETWORK=1`, `node`, `npm` | BLOCKED-LIVE; `src/extension.ts` has never been type-checked |

Also open for P11, recorded in the P11 ledger and not duplicated here: the `client and CLI` section above (login end to end, Codex Stop hook input, keyring on real stores), the Terraform provider section, and section 92 (vsix).

## (number at merge) P10 tenancy admin (Tasks 0 to 13, 2026-12-01; written, never compiled or run)

No live dependency. Unverified items, each needs the one checkpoint at the compile slot: (1) the SQL texts of `PgTenancyAdminRepo`, the audit read repository, the user, service account and end user repositories and the grant repositories were written without `cargo sqlx prepare`; the offline metadata under `.sqlx/` must be regenerated and checked; (2) the SQL-text mutants of these repositories were not run; (3) the `UpdateOrgProfile` ruling (a new action, fail closed, user-confirmed through the coordinator on 2026-12-01), the typed tenant defaults and the joinable-team rules are covered by app-level cases only, not by a browser. The p10 admin console pages that call these routes are in section 98 and 103.

## (number at merge) P10 spend, analytics and billing operations (Tasks 24 to 26, 2026-12-01; written, never compiled or run)

No live dependency. Unverified: (1) the grouped-sum and keyset queries of `PgSpendReadRepo` ran against no database; they read the analytics pool (the replica when configured), so replica lag is not measured; (2) the spend export job (`spend_exports` and chunks, encoders) was not run end to end with a real object store; (3) the billing operations resolve is audited in one transaction (`AuditedResolver::resolve_audited`); the interleaving with settlement was not exercised under load; (4) the SQL-text mutants were not run.

## (number at merge) P10 models, routing, pricing and passthrough admin (Tasks 16 to 20, 2026-12-01; written, never compiled or run)

Live debts: (1) `deployments:test-connection` (saved and draft) against a real upstream was not run; the org-private redirect-to-metadata refusal cannot be exercised offline (the refusal is by address, before any connection), so only the no-follow rule is tested, with a global deployment and two fixture servers. (2) Org-scoped price overrides and cost adjustments (`org_price_overrides`, `Markup`) are covered by app and snapshot cases; the new `org_deployment_priced_by` query needs `sqlx prepare`. Code debts that are not live (from the P10 ledger): `PUT /admin/v1/settings/routing-defaults` skips the live-global-group check that `PUT /routing-defaults` makes; `GET /model-groups` carries no price or capability fields; a credential used by a deleted group's deployments stays undeletable.

## (number at merge) P10 maintenance mode and billing import (Task 46b, 2026-12-01; written, never compiled or run)

Debts: (1) Destinations without event-id deduplication can see a repeat of usage events that were delivered before the restore: the imported `usage` outbox row keeps the original `event_id` and its metadata carries `imported: true`, but deliveries of the original pre-restore events cannot be deduplicated by the gateway. (2) A past month with no `spend_events` partition is refused by design (`litellm_ensure_partitions` cannot create past months); a restore that needs one needs the partition the restored database already has. (3) The `shadow_eval_job` scope id format of an imported record is assumed to be the job ULID (no producer was found in the tree). (4) The `maintenance`, `billing.import` and `restore-gate` cases are written, none ran: `server::p10_maintenance::*`, `app::admission::e2e::maintenance_refuses_admission_and_still_settles_work_in_flight`; the SQL-text mutants were not run.

## (number at merge) Amazon Transcribe passthrough (DESIGN-GAP, 2026-12-02)

Item `A1:transcribe` (provider ledger row `transcribe`, `tests/test_suite/fixtures/provider_ledger.toml`, mode `deferred`, status `n/a`, `deferred_to = "P4"`). The ledger row stays unchanged: `deferred_rows_name_the_owning_phase` and the `note` pin in `suite/app/providers/p5_ledger.rs` forbid a note on any row but `assemblyai`.

Findings against the tree at `989c3bd317` (read, nothing built):
- The ledger text "no AWS Transcribe usage parser" is stale. `crates/domain/src/passthrough/usage/unit.rs` `Transcribe` (`applies` = POST with `X-Amz-Target: Transcribe.StartTranscriptionJob`) exists and answers `Unparsed::Pending`, so the job bills the declared bound at creation (task-25 report: "comprehend_medical, tinyfish and transcribe bill the bound until a rate source exists"). Route prefix `/transcribe` and the `x-amz-target` header declaration are in `crates/domain/src/passthrough/provider.rs`.
- Transcribe is a passthrough route only (design appendix row, `llm_passthrough_endpoints.py:2018`), not an audio-transcription family provider: there is no spec TOML, no `AudioProvider` row, and no provider driver to extend. Job polling is not a provider-driver concern here; the design registers only provider batch creation as AsyncJob (design 8.18.9 usage paragraph), and Transcribe is not in that list.
- Design 8.18.9 UD-28 item 4 rules that SigV4 credentials (`transcribe`, `comprehendmedical`) cannot be injected by `PassthroughCredentials` and fail closed (`crates/app/src/passthrough/mod.rs:565`, `ResolvedCredentials` has only Header and Query forms). A working Transcribe route therefore needs a SigV4 injection port for passthrough that the design does not define.
- The Python reference (`a713ed6bab:litellm/proxy/pass_through_endpoints/llm_provider_handlers/transcribe_passthrough_logging_handler.py`, `llm_passthrough_endpoints.py:~1990-2080`) prices `StartTranscriptionJob` per second from the measured media length (S3 or HTTPS media fetch, soundfile probe, media-bucket allowlist, owner tags `litellm-owner`, job polling until COMPLETED/FAILED, refusal of unpriced operations and surcharge members). The Rust design has no contract for any of: media probing, owner-tagged jobs, the `transcribe_media_buckets` setting, the terminal-job poll, or a `transcribe/StartTranscriptionJob` per-second price entry. Implementing them would invent a contract, so nothing was written.

Open decisions for the design owner (each needs a design line before code):
1. Does the passthrough port gain SigV4 signing (reuse the existing SigV4 signer of `infra-providers-aws`), replacing the fail-closed rule of UD-28 item 4 for `transcribe`?
2. Is billing by measured media seconds required (needs the media probe and bucket allowlist and a per-second price for `transcribe/StartTranscriptionJob`, unpriced refused at admission), or does the declared bound at creation stay the settlement until a rate source exists?
3. Are `GetTranscriptionJob` and `DeleteTranscriptionJob` owner-scoped (Python tags jobs with the owner) and is a job poll registered as AsyncJob?

Live debt (blocked until 1 and 2 are decided and a real AWS account exists): `StartTranscriptionJob` through `/transcribe` with real SigV4 credentials, the billed seconds against the AWS invoice, and the provider error mapping (`BadRequestException`, `NotFoundException`, throttling).

Fake-server tests, the unpriced-model admission refusal and the error mapping tests named in the assignment were not written because no code path exists to exercise them (the route fails closed at credential injection before any upstream call).

## (number at merge) P11 launchers, Codex Stop hook, release notes (2026-12-04, not compiled)

Tests use real executables that print what they were started with, and a local HTTP server for `/v1/models`; no real agent CLI was started.

1. `litellm opencode`: the `OPENCODE_CONFIG_CONTENT` provider shape (`@ai-sdk/openai-compatible`, `{env:OPENAI_API_KEY}`, `reasoning_options`, `variants`) follows the Python reference at `a713ed6bab`; whether current OpenCode 1.x and 2.x accept it is unchecked. Needs a real OpenCode.
2. `litellm pi`: the `models.json` provider entry (`openai-completions`, `$LITELLM_PROXY_API_KEY`, `thinkingLevelMap`) follows the Python reference; whether current pi reads it, and that the `--model litellm/<id>` pin selects the model, is unchecked. Needs a real pi.
3. Codex Stop hook: `-c hooks.Stop=[{hooks=[{type="command",command=...}]}]` and the `hooks.Stop` table written by `configure codex --statusline` follow the Python reference; the JSON a real Codex sends to a Stop hook (`session_id` assumed by `statusline --codex-hook`) is unchecked. Needs a real Codex.
4. git-cliff: `cliff.toml` was written without running git-cliff; the template and parsers are unchecked against the pinned release. `xtask release-check changelog` checks the file's structure and the generated notes only.

## 76. P5 缺口批（2026-12-04，Python 参考，未录制）

google_pse、duckduckgo、gdc、pg_vector 与 snowflake 的 `/messages` 来自参考基线 `a713ed6bab` 的 Python 实现，没有对厂商页或实机的核对。需要实机核对的点：google_pse 的 `cx` 由调用字段给出（搜索工具参数可固定它），密钥在查询串里，网关不记录 URL；每日免费额度不抵扣，按 0.005 每查询计上界；该 API 2027-01-01 终止。duckduckgo 的 Instant Answer 不是网页搜索，答复常为空，空答复仍计一次免费查询；`format=json` 的内容类型可能是 `application/x-javascript`，网关只按字节解析。gdc 没有发参考实现的 `x-goog-user-project`（随部署变化，spec 只带静态头），需实机确认缺它是否被拒；GDC 主机多为私网地址，内置私网许可名单未授予 gdc，待裁定；基址由部署写成 `https://<host>/v1/projects/<project>/locations/<location>`。pg_vector 的 sidecar 是 `BerriAI/litellm-pgvector`，向量库单价目录没有，需按部署覆盖价表提供，否则计量单位无价准入拒绝；sidecar 是否在认证失败时返回 401 未核实，没有声明 `ProvenZero` 状态。snowflake `/messages` 的用量字段名按 Anthropic 形（input_tokens、output_tokens、缓存计数）读取，流式用量未核实、按估算，非 Claude 模型走此路由会被上游拒绝（参考实现按模型名分流，spec 不能）。

| 用例 | 变量 | 说明 |
|---|---|---|
| ~~未实现：mongodb、opensearch、valkey~~ | 各自凭证 | **[用户裁定 2026-12-04：已补查询嵌入接缝并实现只读检索，见 §107]** |
| 未实现：anthropic_text | Anthropic 密钥 | 参考基线价格表无 claude-2 与 claude-instant-1 文本模型价格，无价则准入拒绝 |

## 107. 向量检索接缝与 Bedrock 知识库（2026-12-04，Python 参考，未录制）

**[用户裁定 2026-12-04：第 24 条与第 25 条的向量库部分，按 Python 参考实现只读检索]** mongodb、opensearch、valkey、milvus、s3_vectors 与 Bedrock 知识库的请求形状来自参考基线 `a713ed6bab` 的 Python 实现（`litellm/llms/<provider>/vector_stores/transformation.py`），用例只对本机假服务核对请求，答复由测试写出，不声称是厂商字节。查询嵌入是调用方的子调用，用部署声明的 `embedding_model`，其价格与准入走 embeddings 的既有路径。

| 用例 | 变量 | 说明 |
|---|---|---|
| mongodb sidecar 检索 | sidecar 地址与 Bearer 密钥，既有 Atlas 集合与向量索引 | sidecar 是参考实现的 BETA 服务，答复形状（OpenAI 形检索页）与 `timeout_ms` 语义未核实；`mongodb_num_candidates` 缺省为结果数的 10 倍落在 100 至 10000 |
| opensearch knn 检索 | AWS 身份（`es` 或 `aoss`），既有 k-NN 索引 | knn 查询体、`_source.excludes` 与命中字段映射未核实；Serverless 按账户端点需要集合头而被拒；basic 认证未实现 |
| valkey `FT.SEARCH` | 服务器地址与密码，既有带向量字段的索引 | KNN 表达式、`DIALECT 2`、距离转分数 `1 - vector_distance` 未核实；`rediss` 走平台根证书校验，明文 `redis` 只给平台部署连回环或允许的私网，托管服务（证书主机名与 SNI）待实机核对 |
| milvus 检索 | Milvus 或 Zilliz 端点与 Bearer 密钥，既有集合 | 向量字段与文本字段由部署给出；`code` 非 0 的错误码表、`distance` 的方向（越大越近或越小越近随度量而定）未核实 |
| s3_vectors `QueryVectors` | AWS 身份（`s3vectors`），既有向量桶与索引 | 只保留带 `metadata.source_text` 的命中，`topK` 缺省 5，分数 `1 - distance` 截在 0 至 1；元数据字段名沿用参考实现写入时的约定，未核实 |
| Bedrock 知识库 Retrieve | AWS 身份（`bedrock`），既有知识库 | 过滤运算符映射与 `andAll`/`orAll` 至少两个元素的规则来自参考实现与 AWS 文档描述，未对实机核对；命中的 `x-amz-bedrock-kb-*` 元数据键未核实 |

## 108. agent 平台 chat provider（2026-12-04，用户裁定 28，Python 参考，未录制）

langgraph、langflow、databricks_agent 与 agentcore 的线格式来自参考基线 `a713ed6bab`，用例只用 `RecordingServer` 与 bedrock `Fake` 桩，没有厂商页或实机核对。需要实机核对的点：langgraph `runs/wait` 的应答是否总带 `messages` 或 `values.messages`，以及 `user` 改写为 `human` 是否被所有图接受；langflow 的 `outputs[0].outputs[0].results.message.text` 是否覆盖非 chat 输出的 flow（现按 malformed 拒绝）；databricks ResponsesAgent 的 `usage` 是否稳定出现（未出现按一次请求计费），`/serving-endpoints/responses` 统一入口与 Apps 主机的 OAuth token（现在 Apps 主机不在凭证的工作区内时拒绝）；agentcore 运行时 JSON 与 SSE 应答的真实形状、`metadata.usage` 的字段名，以及 Bearer JWT 是否被所有运行时接受。四个 provider 的价格目录都没有条目，部署必须由运营方写入 `input_cost_per_request`（databricks_agent 与 agentcore 另需 token 价格），否则准入拒绝（`price_required`）。 [用户裁定 2026-12-04：裁定 28 补齐] azure_ai/agents（provider id `azure_ai_agents`）、vertex_ai/agent_engine（provider id `vertex_ai_agent_engine`）与 agentcore search 随后实现，线格式按参考 `azure_ai/agents`、`vertex_ai/agent_engine`、`bedrock/search/transformation.py`，用例只用 `RecordingServer`、google 本地上游与 bedrock `Fake` 桩；两个 chat provider 同样需要运营方写入按次价格（agent_engine 另需 token 价格），agentcore search 需要目录的搜索价格，否则准入拒绝。

| 用例 | 变量 | 说明 |
|---|---|---|
| langgraph chat | LangGraph Platform 部署 URL 与密钥、assistant id | `runs/wait` 应答、角色改写、按次计费 |
| langflow chat | Langflow 实例 URL 与 `x-api-key`、flow id | flow 运行应答、最后一条 user 消息作输入 |
| databricks_agent chat | 工作区 URL、PAT 或 `databricks_oauth`、端点名 | 三种选址、`usage` 有无两种计费 |
| agentcore chat | AgentCore 运行时 ARN、AWS 凭证或 Bearer JWT | SigV4 服务 `bedrock-agentcore`、会话头、JSON 与 SSE 应答 |
| azure_ai/agents chat | Azure AI Foundry 项目端点、agent id（`asst_...`）、服务主体或 AD token | threads/messages/runs 轮询流程、`api-version=2025-05-01` 是否仍被接受、令牌 scope `https://ai.azure.com/.default`、`url_citation` 注解形状、按次计费 |
| vertex_ai/agent_engine chat | GCP 服务账号、project、location、reasoning engine id | `:streamQuery` 换行分隔 JSON 事件形状、无 `session_id` 时引擎是否接受、`usage_metadata` 字段名与每轮求和 |
| agentcore search | AgentCore Gateway MCP 地址（web-search 连接器目标）、AWS 凭证或网关 JWT | `tools/call` 体、`MCP-Protocol-Version: 2025-03-26` 是否被网关接受、文本块 JSON 与 `structuredContent` 的结果形状、搜索价目录条目 |

## 109. 向量库、文件与实时余项（native-vector-leftovers，2026-12-05，Python 参考，未录制）

依据 Python 参考 `a713ed6bab`（`git show a713ed6bab:litellm/llms/...`，2026-12-05 读取），只用假服务器与脚本化 socket 验证本仓库构造的请求与对应答的解读，没有对厂商录制。

| 项 | 需要的环境 | 待核对 |
|---|---|---|
| azure_ai vs 检索（Task 20b） | Azure AI Search 服务、admin 或 query `api-key`、带向量字段的索引、部署的 `embedding_model` | `POST {base}/indexes/{index}/docs/search?api-version=2024-07-01` 的 `vectorQueries` 体与 `@search.score`、`select=id,content` 的真实字节；参考用 `azure_search_service_name` 拼主机，本实现只取部署基址；Azure AD 令牌未实现 |
| ragflow vs 数据集管理（Task 43） | 自建 RAGFlow、API key | `POST/GET/DELETE /api/v1/datasets` 的 `code`/`data` 体、`create_time` 的毫秒单位、`chunk_method` 与 `pipeline_id` 互斥是否由服务端拒绝、删除不存在的数据集的状态码（本实现 404 视为已删除） |
| manus files（Task 33c） | Manus 密钥 | `POST /v1/files {filename}` 的 `upload_url` 是否为预签名 URL、PUT 是否需要 Content-Type、`status`、`created_at` 字段名与时间格式、`DELETE` 的 `deleted` 字段 |
| meta Muse Voice realtime（Task 33c） | Meta 密钥（Muse Voice 权限） | `wss://api.meta.ai/v1/asr/realtime` 的握手体（`authorization.accessToken` 是否要 `Bearer ` 前缀）、`sessionId` 应答、`speechStart`/`transcript`/`speechEnd`/`speechComplete`/`audioProgress` 帧与 `turnId` 类型、`endStream` 后的关闭方式、80 ms 包与实时节奏是否必需、`audioProcessedMs` 是否累计（本实现按累计取增量计费），以及目录 `meta/muse-voice-transcribe-1.0` 的每秒价 |

## (number at merge) Google interactions、模型列表与媒体（2026-12-05，用户裁定 44，Python 参考，未录制）

线格式来自参考基线 `a713ed6bab` 与 Google 文档示例，用例只用 `google` 测试模块的本地 `Upstream` 桩，没有实机核对。缺凭证时不跑实机，验收行保持"实现中"。未实测的线格式事实登记待验，读不到的用量按准入上界结算，未知形状失败关闭。

| 用例 | 变量 | 说明 |
|---|---|---|
| gemini / vertex_ai int | Gemini API key；GCP 服务账号、project、location | `api-revision` 头的取值、流式事件序列与 `interaction.completed` 的 usage 字段名、Vertex 取消用 `{id}:cancel` 而 Gemini 用 `{id}/cancel`、后台 agent 运行的轮询与删除状态码 |
| gemini model_info | Gemini API key | `models` 列表分页（`pageSize` 1000、`nextPageToken`）与名称前缀 `models/` |
| gemini stt（Interactions） | Gemini API key、转写模型 | 应答是否总带 usage（缺失即失败关闭）、`transcription_config` 的 `language_codes` 与 `mode`、`word_info` 注解的偏移格式（`"0.1s"`）、`input_tokens_by_modality` 的音频 token 数 |
| vertex_ai tts（Gemini TTS） | GCP 服务账号、Cloud TTS 已启用 | `text:synthesize` 的 `modelName`、`prompt` 字段，区域主机表（`us`、`eu`、`northamerica-northeast1`），音频 token = ceil(时长秒 × 25) 与实际账单是否一致，输入按 UTF-8 字节上界结算与实际输入 token 的差距，单次音频上限 655 秒与 4000 字节输入上限 |
| vertex_ai imgedit（Imagen） | GCP 服务账号、`imagen-3.0-capability-001` | `EDIT_MODE_INPAINT_INSERTION` 的 RAW 加 MASK 参考图、`maskMode` 与 `dilation`、`baseSteps`；目录暂无 Vertex Imagen 价格，准入拒绝 |
| gemini vs（File Search） | Gemini API key、File Search store | `fileSearchStores` 创建与删除状态码、`groundingMetadata` 的 `retrievedContext` 形状；Gemini 目录行无每次检索价，准入拒绝 |
| vertex_ai vs（RAG Engine） | GCP 服务账号、project、location、`gcs_bucket`（RAG 服务代理可读） | `ragCorpora` 创建回答为长时操作时的名称、`:retrieveContexts` 的 `contexts.contexts` 形状、`ragFiles:import` 的 `rag_file_transformation_config.rag_file_chunking_config.fixed_length_chunking` 字段（参考注明 REST 导入未必公开，用 SDK）、`ragFiles` 列表的 `gcsSource.uris` 与 `fileStatus.state`、`force=true` 删除；附加文件不向租户计费（用户裁定 2026-12-05）；目录无 RAG Engine 检索价，准入拒绝 |
| vertex_ai vs（Vertex AI Search） | GCP 服务账号、Discovery Engine 数据存储或 app | `discoveryengine.googleapis.com` 与 `us`/`eu` 多区域主机、`default_config` 与 `default_serving_config` 两种 serving config、文档与分块两种命中形状；按目录 `vertex_ai/search_api` 每次 0.0015 计价 |


## (number at merge) Live debts added 2026-12-05 (final audit, lane ops-evidence)

The audit (`audit-final-2026-12-05.md`) found that `docs/parity/live_debts.toml` missed the P5, P7, P8 and P9 live debts, so the release live-debt stage did not see them. The written cases below are now debts there, each with owner and reason. Owner of every debt is the user (`aidenpan`, ruling 57). Groups G20 to G26 continue the numbering of section 1.

| Group | Environment | Cases (`live_debts.toml` ids) |
|---|---|---|
| G20 P5 credential providers | SAP AI Core (`LITELLM_TEST_SAP_*`), GigaChat (`LITELLM_TEST_GIGACHAT_*`), Databricks M2M (`LITELLM_TEST_DATABRICKS_*`), IBM IAM (`LITELLM_TEST_IBM_IAM_API_KEY`), OCI (`LITELLM_TEST_OCI_*`) | `e2e::p5_token_live::sap`, `e2e::p5_token_live::gigachat`, `e2e::p5_token_live::databricks_m2m`, `e2e::p5_token_live::ibm_iam`, `e2e::p5_oci_live::chat_roundtrip` |
| G21 Hugging Face tokenizer files | `LITELLM_TEST_HF_TOKENIZER_DIR` with the pinned `gpt2/tokenizer.json` | `infra_tokenizer::p5_hf::hf_count_matches_the_golden_file`, `infra_tokenizer::p5_hf::hf_counts_hold_byte_level_bpe_properties`, `infra_tokenizer::p5_hf::special_token_spelling_counts_as_ordinary_text` |
| G7 Redis Cluster (P7) | `LITELLM_TEST_REDIS_CLUSTER_URLS` | `infra_redis::mcp::cluster_claim_publish_and_index_steps_do_not_crossslot`, `infra_redis::mcp::cluster_create_append_and_enforce_cap_run_on_three_slots`, `infra_mcp::sessions::s1_to_s8_on_redis_cluster`, `infra_mcp::fault_injection::adr008_s1_to_s8_on_redis_cluster` |
| G22 public MCP server | `LITELLM_TEST_MCP_PUBLIC_URL` | `infra_mcp::upstream::live_public_server_roundtrip` |
| G9 Keycloak (P7 IdP) | `LITELLM_TEST_KEYCLOAK_*` | `infra_mcp::oauth::keycloak_client_credentials_roundtrip`, `infra_mcp::oauth::keycloak_authorization_code_with_identity_binding` |
| G23 IdP token exchange (P7 IdP) | `LITELLM_TEST_IDP_*` (Okta or Entra) | `infra_mcp::oauth::live_okta_or_entra_token_exchange` |
| G24 PostgreSQL CREATEROLE | a test account with `CREATEROLE` | `infra_postgres::schema::sandbox_privileges_split_between_runner_and_gateway_roles` |
| G25 Linux host (PDF sandbox) | a Linux run of the suite on a landlock kernel; the case is compiled only on Linux, so it is missing from a macOS test list and stays unpaid there | `infra_documents::pdf_worker::on_linux_the_sandboxed_worker_cannot_read_write_or_connect_and_refuses_without_landlock` |
| G26 guardrail vendor accounts (P8) | DeepKeep, Reco, Wingback, Qostodian Nexus | `infra_guardrails::generic_api::live::deepkeep_roundtrip`, `infra_guardrails::generic_api::live::reco_roundtrip`, `infra_guardrails::generic_api::live::wingback_roundtrip`, `infra_guardrails::generic_api::live::qostodian_nexus_roundtrip` |
| G2, G3, G4, G5 secret writers (P8 Task 71) | writable AWS Secrets Manager, GCP Secret Manager, Azure Key Vault, Vault | `infra_secrets::writers::live_aws_write`, `infra_secrets::writers::live_gcp_write`, `infra_secrets::writers::live_azure_write`, `infra_secrets::writers::live_vault_write` |

Owed without a written test id, so not in `live_debts.toml` (a debt there needs an id that a run lists). Owner of each is the user; each enters `live_debts.toml` in the commit that writes its case.
- P5: the 208 provider-ledger rows with `live = "exception: ..."` are replay cells (plan P5 Task 45, adr_010), gated by `xtask replay-gate`, not by live debts.
- P7: the Docker and Kubernetes sandbox backends (G18, G19): container creation cases are not written (`tests/test_suite/suite/sandbox_runner/backends.rs` header). `sandbox_runner::resource_limits_are_enforced_on_linux` and `sandbox_runner::runner_db_role_cannot_read_gateway_business_tables` are plan names that do not exist.
- P8: the vendor request shapes of sections 62 and 63 run only against local fakes; they have no live cases.
- P9: the five bridged agent platforms (section 97), the harness sessions against a real harness install, and Microsoft Entra managed agent identity ("Managed agent identity (Entra)") have no live cases.
- `e2e::p5_device_live::{chatgpt, github_copilot, xai_oauth}` are left out on purpose: ruling 47 removes the deployment-level device flow they belong to.
- Native model listing (ruling 60; lane `feature/native-listing`, Python reference `a713ed6bab:litellm/llms/{anthropic/common_utils.py,bedrock/model_listing.py,azure_ai/common_utils.py}`): anthropic `GET /v1/models` paging, bedrock control-plane inference profiles and on-demand foundation models (SigV4 and Bedrock API key), azure_ai listing. That lane tests against fakes only (`infra_providers::{anthropic,bedrock,azure_ai}::listing::*`) and wrote no live case. Owner: the user. Needs an Anthropic key (G16), an AWS account with Bedrock in one region (G2), an Azure AI Foundry resource (G16). Proposed ids for the lane to write, each entering `live_debts.toml` (group G16 or G2) in the commit that writes it: `infra_providers::anthropic::listing::live_lists_every_page_of_the_real_account`, `infra_providers::bedrock::listing::live_lists_active_profiles_and_on_demand_models_of_one_region`, `infra_providers::azure_ai::listing::live_lists_the_models_of_a_foundry_resource`. They are not in `live_debts.toml` yet because `xtask::release::committed_live_debts_are_transcribed_from_the_register` requires each id to name an existing test.

Finding (not fixed here, outside the lane): several cases pass a skip key that differs from their test id (`"live::deepkeep::roundtrip"` for `infra_guardrails::generic_api::live::deepkeep_roundtrip`, the bare names of `infra_tokenizer::p5_hf`). In `local` mode such a skipped case is reported as ok with no matching `skipped.tsv` row, so only a `release` mode run, where a missing variable fails the case, pays these debts.


## 110. Gemini 托管 agents（2026-12-05，Python 参考，未录制）

`/v1beta/agents` 五条路由（设计 §8.18.3 C 表 Gemini 托管 agents 行）的线格式来自参考 `litellm/llms/gemini/agents/transformation.py` 与 `P/google_endpoints/agents_endpoints.py`，用例 `infra_providers::google::gemini_agents::*` 只用 google 本地上游 `Upstream`，没有厂商页或实机核对，不存在会 skip 的 live 用例，所以 `docs/parity/live_debts.toml` 没有对应条目（该文件只收会 skip 的用例 id）。补写 live 用例后再登记进该文件。需要实机核对的点：创建体带 `id` 时 Gemini 是否把它作为 agent id 并原样回在应答 `id` 中（现按应答 `id` 不等于生成的 id 即 malformed）；`litellm-<ulid 小写>` 是否满足 Gemini 的 id 规则；版本名是否恒为 `agents/{id}/versions/{v}`、`nextPageToken` 的字符集；删除不存在的 agent 是否回 404（现按 AlreadyGone）；`base_environment` 为字符串时的语义；body 中的 gs:// 源与工具 URL 被网关拒绝后，常见 agent 配置是否仍可用。

| 用例 | 变量 | 说明 |
|---|---|---|
| gemini agents 创建、读取、删除 | Gemini API 密钥（G16） | 生成 id 的回显、应答字段、删除幂等 |
| gemini agent versions | 同上，已有多个版本的 agent | 版本名形状、分页 token |

## (number at merge) Live debts added 2026-12-06 (lane live-debt-gate, audits 2026-12-06 G2, G3, P1-6)

A scan of every live-skip call site of the suite (`live::require`, `live::evaluate`, `KeycloakAdmin::connect`, the sdk and console helpers, `require_live`, the drill helpers) against `docs/parity/live_debts.toml` found 119 written cases that skip on a live dependency and had no debt, and 34 console, 30 bridge, 5 helm, 7 drill and 14 other sites whose skip id was not the libtest id. Both are closed:
- Skip ids are no longer typed. `litellm_test_suite::test_id!()` (`tests/test_suite/src/live.rs`) derives the libtest id from the test path; every site that wrote another id now uses it. This also closes the "Finding (not fixed here, outside the lane)" of the 2026-12-05 section above.
- The release live-debt stage (`xtask::release::live_skip_findings`) blocks, in rc and cutover, a `skipped.tsv` row whose id is not in the run's test list, and a live skip whose id names no debt. Opportunistic skips and missing recorded samples (`missing: recorded sample…`, replay cells of the adr_010 gate) need no debt.
- `e2e::p5_device_live::{chatgpt, github_copilot}` are debts again: they are the per-user device flow (ruling 28), which ruling 47 keeps; only the deployment-level `xai_oauth` case was removed. The earlier line that left them out is superseded.
- Not debts, on purpose: `infra_http::k8s::connects_to_pinned_pod_with_service_host` (skips only on a host without a non-loopback interface, section 0) and `console::supply_chain::generated_api_types_match_the_committed_openapi` (skips only when `console/openapi/admin.json` is absent; it is committed). If either ever skips, the live-debt stage reports it and blocks.

Owner of every debt is the user (`aidenpan`, ruling 57). New groups: G27 console toolchain (`node`, `npm`, the Playwright Chromium, `LITELLM_TEST_BROWSER=1`, outbound network); G28 drill host tools (`pg_dump` and `pg_restore` of the server major version, `redis-server`, the previous release binary in `LITELLM_TEST_PREVIOUS_SERVER_BIN`). The P11-G labels are those of the P11 section above.

| Group | Cases (`live_debts.toml` ids) |
|---|---|
| G1 | `e2e::p4_passthrough_ws_live::wss_egress_checks_the_certificate`, `sdk::stream_openai_parses_chunks_and_usage`, `sdk::stream_post_commit_error_openai`, `sdk::cancel_mid_stream_settles_partial`, `sdk::stream_anthropic_parses_events`, `sdk::stream_post_commit_error_anthropic`, `sdk_p4::responses_sdk_contract`, `sdk_p4::files_batches_sdk_contract`, `sdk_p4::realtime_sdk_contract`, `api_http::realtime_routes::a_native_websocket_with_the_sdk_subprotocols_opens_with_its_key` |
| G14 | `bench_g3::k6_scenario_scripts_parse_under_k6_inspect` |
| G16 | `e2e::p4_batches_live::openai_roundtrip`, `e2e::p4_jobs_live::video_openai`, `e2e::p4_jobs_live::fine_tune_openai`, `e2e::p4_media_live::image_generation_openai`, `e2e::p4_media_live::transcription_openai`, `e2e::p4_media_live::speech_openai`, `e2e::p4_media_live::moderations_openai`, `e2e::p4_media_live::rerank_cohere`, `e2e::p4_media_live::ocr_mistral`, `e2e::p4_native_live::gemini_generate_content_stream`, `e2e::p4_native_live::gemini_live_session`, `e2e::p4_native_live::anthropic_skill_roundtrip`, `e2e::p4_openai_live::files_and_vector_store_roundtrip`, `e2e::p4_openai_live::assistants_run_roundtrip`, `e2e::p4_openai_live::assistants_run_usage_is_cumulative_across_requires_action`, `e2e::p4_openai_live::containers_roundtrip`, `e2e::p4_openai_live::evals_roundtrip`, `e2e::p4_openai_live::azure_files_roundtrip`, `e2e::p4_passthrough_usage_live::recorded_exchanges_parse_for_every_handler`, `e2e::p4_passthrough_ws_live::openai_realtime_turn_usage`, `e2e::p4_passthrough_ws_live::deepgram_listen_window_billing`, `e2e::p4_realtime_live::openai_turn_billing`, `e2e::p4_realtime_live::gemini_live_turn_billing`, `e2e::p4_responses_live::create_continue_openai`, `e2e::p4_responses_live::background_openai`, `e2e::recorded::anthropic::cache_write_1h_and_read_meters`, `e2e::recorded::anthropic::thinking_signature_roundtrip_same_family`, `e2e::recorded::anthropic::live_every_cell_and_error_class`, `e2e::recorded::azure_ai::live_claude_messages_and_count_tokens`, `e2e::recorded::cohere::live_chat_citations_and_billed_units`, `e2e::recorded::cohere::live_embeddings_at_the_limit`, `e2e::recorded::gemini::chat_live`, `e2e::recorded::gemini::embeddings_live`, `e2e::recorded::gemini::grounding_live`, `e2e::recorded::gemini::thought_signature_live`, `e2e::recorded::openai::service_tier_flex_priced`, `e2e::recorded::vertex::chat_live`, `e2e::recorded::vertex::claude_live`, `e2e::recorded::vertex::embeddings_live`, `e2e::recorded::vertex::grounding_live`, `e2e::recorded::vertex::thought_signature_live` |
| G2 | `infra_cloud_auth::identity::an_assumed_role_identity_signs_sts_get_caller_identity` |
| G20 | `e2e::p5_device_live::chatgpt`, `e2e::p5_device_live::github_copilot` |
| G21 | `infra_tokenizer::p5_hf::hf_load_rejects_a_file_with_the_wrong_sha256`, `infra_tokenizer::p5_hf::builtin_names_is_the_single_source_for_spec_validation_and_startup` |
| G25 | `xtask::gates::host_probe::rss_sampler_reads_vmrss_of_a_real_child_process` |
| G27 | `console::aria::aria_vitest_suite_passes_against_a_real_gateway`, `console::e2e::shell`, `console::e2e::session_flow_with_real_cookies`, `console::e2e::aria`, `console::e2e::api_keys_page`, `console::e2e::change_password_page`, `console::e2e::prompts_page`, `console::e2e::credentials_page`, `console::e2e::cost_tracking_page`, `console::e2e::logs_page`, `console::e2e::spend_export_page`, `console::e2e::top`, `console::e2e::tenancy`, `console::e2e::admin_panel`, `console::e2e::models`, `console::e2e::usage`, `console::e2e::integrations`, `console::e2e::platform`, `console::e2e::csp_has_zero_violations_on_every_route`, `console::e2e::color_contrast_and_focus_visibility`, `console::e2e::three_states_for_every_page`, `console::pages_admin_panel::admin_panel_vitest_suite_passes_against_a_real_gateway`, `console::pages_models::model_pages_vitest_suite_passes_against_a_real_gateway`, `console::pages_top::top_level_pages_vitest_suite_passes_against_a_real_gateway`, `console::pages_platform::platform_pages_vitest_suite_passes_against_a_real_gateway`, `console::pages_integrations::integration_pages_vitest_suite_passes_against_a_real_gateway`, `console::pages_tenancy::tenancy_pages_vitest_suite_passes_against_a_real_gateway`, `console::pages_tenancy::budget_adjustment_forms_vitest_suite_passes_against_a_real_gateway`, `console::pages_usage::usage_pages_vitest_suite_passes_against_a_real_gateway`, `console::pages_shell::shell_vitest_suite_passes_against_a_real_gateway`, `console::supply_chain::npm_audit_has_no_high_or_critical_in_production_dependencies`, `console::supply_chain::build_output_has_no_inline_script_and_no_absolute_external_url`, `console::supply_chain::install_is_reproducible_and_skips_when_node_is_missing` |
| G28 | `e2e::drills::backup::dump_restore_into_a_fresh_database_preserves_the_ledger`, `e2e::drills::backup::a_team_data_key_in_plaintext_is_in_no_table_and_no_log`, `e2e::drills::maintenance::restore_never_resurrects_revoked_keys_or_deleted_resources`, `e2e::drills::redis_loss::redis_total_loss_degrades_per_section_13_1`, `e2e::drills::rollback::binary_swap_within_one_schema_version_keeps_the_ledger_consistent` |
| G4 | `infra_cloud_auth::identity::an_azure_principal_identity_fetches_a_cognitive_services_token` |
| G7 | `e2e::drills::redis_loss::redis_cluster_failover_meets_the_frozen_rto_with_the_ledger_untouched` |
| G8 | `e2e::drills::pg_failover::pg_failover_under_load_meets_the_frozen_rto_and_rpo` |
| G9 | `app::identity::sso::saml_end_to_end_keycloak`, `http_identity::auth_v1::oidc_and_saml_full_browser_flows`, `infra_identity::saml::genuine_response_verifies_keycloak`, `infra_identity::saml::keycloak_responses_with_sha1_encryption_or_document_only_signature_are_rejected` |
| P11-G12 | `client::vscode::node_unit_tests_pass`, `client::vscode_package::package_script_builds_a_vsix_whose_manifest_matches_package_json`, `client::vscode_package::vsix_contains_no_source_maps_tests_or_node_modules_secrets` |
| P11-G2 | `infra_identity::saml::crosscheck_corpus_is_written_for_the_xmlsec1_job` |
| P11-G3 | `deploy::compose::real_compose_up_serves_ready`, `deploy::docker::real_image_build_and_run_is_skipped_without_docker` |
| P11-G5 | `client::terraform::go_unit_tests_pass`, `client::terraform::acceptance_against_a_real_gateway`, `deploy::terraform_modules::terraform_validate_passes` |
| P11-G7 | `deploy::docker::hadolint_passes`, `deploy::helm_render::render_default_and_every_mode_validates_with_kubeconform`, `deploy::helm_render::rendered_pod_spec_meets_the_baseline`, `deploy::helm_render::template_fails_when_termination_grace_is_below_worst_case`, `deploy::helm_render::template_fails_without_image_digest`, `deploy::helm_render::rendered_prometheus_rule_carries_the_slo_groups_and_is_off_by_default` |

Reconciled 2026-12-06 with the parallel lanes (coordinator request; 215 debts in `live_debts.toml`, +8 and -1). The ids come from those branches and their tests land when they merge:
- Lane credential-live-bodies, G20: `e2e::p5_token_live::workload_identity_anthropic` (`LITELLM_TEST_ANTHROPIC_WIF_*`), `e2e::p5_token_live::workload_identity_openai` (`LITELLM_TEST_OPENAI_WIF_*`). The reasons of the SAP, GigaChat, Databricks, watsonx (`e2e::p5_token_live::ibm_iam`), OCI and GitHub Copilot debts now name the variables those cases require.
- Lane test-debt, [用户裁定 2026-12-06：ruling 95] Docker and Kubernetes sandbox backends waived for this release; the debts name the A.3 sandbox waiver row of that lane in `waived_by` (`A3.9:sandbox docker 与 kubernetes 后端`): G18 `sandbox_runner::backends::docker_container_has_limits_readonly_rootfs_no_caps_and_no_new_privileges`, `sandbox_runner::backends::docker_egress_default_denies_and_allowlist_connect_works_and_metadata_is_blocked`; G19 `sandbox_runner::backends::kubernetes_pod_security_context_and_network_policy_are_applied`, `sandbox_runner::backends::kubernetes_egress_blocks_metadata_and_cluster_services_even_if_listed`. Not waived, G25 Linux host: `sandbox_runner::backends::resource_limits_are_enforced_on_linux`. This supersedes the 2026-12-05 note that the sandbox backend cases are not written.
- Removed: `client::terraform::acceptance_against_a_containerized_gateway` (P11-G4), deleted by lane test-debt.
- Lane route-dispositions, [用户裁定 2026-12-06：ruling 92], G2, not waived: `infra_postgres::pools::rds_iam_pools_connect_to_real_rds_with_a_signed_token` (a real AWS RDS PostgreSQL instance with IAM auth enabled and a role allowed `rds-db:connect`).
- Not added: lane gateway-rigs has no `server::mcp_wiring::draft_relay_console_callback_against_a_public_authorization_server` test.

Measurements owed (not test ids, so not in `live_debts.toml`; owner the user, environment G14, the adr_007 section 2 benchmark environment): the formal P2 G3 hot-account measurement (`docs/bench/2026-p2-g3-hot-account.md`, absent; roadmap P2 exit precondition) and the formal P3 G3 k6 run (`docs/bench/2026-p3-g3-k6.md`, blank; only `bench_g3::g3_k6_smoke` is a debt). Both feed the P12 benchmark verdict (`docs/bench/p12-gates-template.md`), which the cutover BenchVerdicts stage refuses unless every gate g1 to g9 (with g6a, g6b, g6c and the g6 aggregate) is present and passes.

## (number at merge) Live debts added 2026-12-06 for ruling 127 (lane closure-tests, closure audit T5)

[协调方按推荐裁定 2026-12-06：ruling 127] Every live acceptance without a debt id gets a written case in `docs/parity/live_debts.toml`, so the release live-debt stage fails closed on it; benches and replay cells name their gate stage instead. The 12 cases below are new debts (227 in `live_debts.toml`). Each skips with `litellm_test_suite::test_id!()` as its id (`local`) and fails without its environment (`release`). Owner of every debt is the user (`aidenpan`, ruling 57).

| Rows (design appendix or plan step) | Group | Cases (`live_debts.toml` ids) |
|---|---|---|
| A.2 Chat `POST [/v1]/chat/completions` | G15 | `e2e::ollama::chat_through_gateway_settles_authoritative` (an existing debt; the row now cites it) |
| A.2 Chat `POST [/v1]/completions`, `POST /engines/{model}/completions`, `POST /openai/deployments/{model}/completions` | G15 | `e2e::ollama::completions_on_every_path_settle_the_real_providers_counts_live` |
| A.2 Chat `POST /engines/{model}/chat/completions`, `POST /openai/deployments/{model}/chat/completions` | G15 | `e2e::ollama::chat_on_the_alias_paths_settles_the_real_providers_counts_live` |
| A.2 Chat `POST [/v1]/embeddings`, `POST /engines/{model}/embeddings`, `POST /openai/deployments/{model}/embeddings` | G15 (also `LITELLM_TEST_OLLAMA_EMBED_MODEL`) | `e2e::ollama::embeddings_on_every_path_settle_the_real_providers_counts_live` |
| A.2 Anthropic `POST /v1/messages` | G15 | `e2e::ollama::messages_route_answers_in_the_anthropic_shape_and_settles_the_real_providers_counts_live` |
| A.2 Anthropic `POST /v1/messages/count_tokens` | G15 | `e2e::ollama::count_tokens_over_a_real_deployment_is_estimated_and_never_billed_live` |
| A.2 Google `GET /v1beta/agents`, `POST /v1beta/agents`, `DELETE /v1beta/agents/{name}`, `GET /v1beta/agents/{name}` (section 110: id echo, id rule, delete of a missing agent) | G16 (`LITELLM_TEST_GEMINI_API_KEY`) | `infra_providers::google::gemini_agents::live_agent_is_created_under_the_gateway_id_read_back_and_a_second_delete_is_already_gone` |
| A.2 Google `GET /v1beta/agents/{name}/versions` (section 110: version names, page token) | G16 | `infra_providers::google::gemini_agents::live_agent_versions_are_named_under_the_agent_and_page_with_a_safe_token` |
| A.3.6 `continuation_prefill` (P3 Task 22b, 42) | G16 (recordings) | `e2e::recorded::streaming::mid_stream_continuation_chat_is_seamless`, `e2e::recorded::streaming::mid_stream_continuation_messages_is_seamless`, `e2e::recorded::streaming::mid_stream_continuation_disabled_ends_with_error` |
| A.4.1 `completion`/`text_completion`/`embedding` and the other SDK calls (defers to A.2) | G15, G16 | the A.2 cases above, plus the existing P4 live debts of the families it lists (`e2e::p4_media_live::*`, `e2e::p4_responses_live::*`, `e2e::p4_batches_live::openai_roundtrip`, `e2e::p4_jobs_live::*`, `e2e::p4_openai_live::*`, `e2e::p4_native_live::*`) |
| P3 Task 33 Step 3 (O2 export reconciliation, plan p3:884) | G17 | `xtask::replay_gate::every_recorded_batch_is_reconciled_with_the_providers_own_export` |
| P2 Task 9 Step 6 (formal G3 hot-account run, plan p2:712) | G14 | `bench::hot_account_measurement_is_recorded_on_a_conforming_environment` |

Notes:
- The A.2 cases run the real `litellm-server` process over a real Ollama and settle on the counts Ollama reported to the client. Ollama is the one real provider of group G15. It needs no paid credential, so these rows are no longer blocked on the G16 recordings.
- This supersedes the statement in section 110 that the Gemini agents have no live case. The agent list is answered from the gateway's own resource rows, so its live part is the create answer that the first agents case checks.
- The continuation cases already failed in `release` without their recordings. They are debts now so the rc live-debt stage requires them to pass. The `missing: recorded sample` exemption of `live_skip_findings` applies only to cases that are not debts.
- The O2 case judges each committed batch manifest against the adr_010 section 6 batch rule: a complete `[reconciliation]` record, and the raw export in `o2/`. `xtask replay-gate` (`manifest_findings`, xtask/src/replay_gate/mod.rs:827) does not read the reconciliation record, so before this case nothing watched it.
- The hot-account case requires the committed record to name a `conforming` environment. The cutover BenchVerdicts stage also watches the run through the P12 verdict. This case makes the P2 step itself fail closed in `release`.
- Plan p2:1317 (P2 Task 46 Step 7) already names two debts: `app::billing::live::pg_failover_long_stream` and `app::admission::live::redis_replica_switch_long_stream`. No new case is needed.
