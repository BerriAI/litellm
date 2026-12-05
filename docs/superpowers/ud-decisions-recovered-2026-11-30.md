# 需用户裁定的决定清单（2026-11-12，只读汇总，未改任何仓库文件，未编译）

来源：P3 至 P12 计划（A 树 rust-rewrite 与 trackb、trackc 各自较新的版本）、`live-acceptance-register.md`（trackc 版最新）、`.superpowers/sdd/RESUME.md` 与 `SNAPSHOT-2026-11-07.md`、各任务报告、`p9-p12-parallelism-2026-11-12.md`、`task-count-2026-11-12.md`、设计文档。
约定：
- "硬阻塞"= 没有该答复就不能开工。"软阻塞"= 任务已按计划推荐值执行或可按推荐值执行，答复只确认或推翻。
- "计划推荐"取自计划原文。"我的推荐"只在计划没有推荐时给出，并标明是我的判断。
- 计划或报告没写出的选项，不替它们编造，标"未列举"。
- 任务数口径：来自 `task-count` 与计划里的"影响任务"列。凡我只能估算的写"约"。

共 58 条决定（UD-01 至 UD-58）。末尾附"疑似已过期、需核对的条目"和"不属于用户的决定"。

---

## A. 开工门槛与环境（用户独有，硬阻塞最多）

### UD-01 P10 OD-1：是否允许安装 Chromium（Playwright）
- 问题：能否执行 `npx playwright install chromium` 并加入 `@playwright/test`。
- 选项：
  - 同意（计划推荐）。P10 控制台逐页三态端到端按设计 §8.25.3 执行，能验证 cookie、CSP、对比度、布局。代价：下载二进制，联网。
  - 不同意或不答。Playwright 用例默认 skip 并登记欠账，P10 "控制台逐页三态端到端"退出条件保持未满足，不记"已验收"；D13 的 jsdom 加 axe 加真实网关只能覆盖不需浏览器的部分，是对设计的偏离。
- 推荐：同意。理由：没有真实浏览器无法验证 cookie、CSP 违规、对比度与布局（计划原文）。
- 阻塞：P10 T34（工程骨架，另需 T7 `xtask openapi`）、T45（Playwright harness），共 2 个直接硬阻塞；T35 至 T45 链上依赖 T34，最多约 12 个。
- 依赖：无前置决定。T34 还要 P10 T7。

### UD-02 P11 OD-1（Task 1 Step 8）：CI 托管位置
- 问题：CI 用 GitHub Actions、GitLab CI，还是只交付 `xtask` 命令。
- 选项：
  - GitHub Actions（计划推荐）。仓库主机是 GitHub，`.github/workflows/saml-xmlsec1-crosscheck.yml` 已被接受。所有门禁仍是 `xtask` 命令，工作流只编排。
  - GitLab CI。需另建一套，计划认为没有收益。
  - 只交付 `xtask` 命令。不创建 `.github/workflows/`，P11 的 CI 相关任务只能写成平台无关文档。
- 推荐：GitHub Actions，理由同计划。路线图要求先问用户再落地，所以不能默认执行。
- 阻塞：P11 T4（supply-chain 工作流）、T6（Linux 构建与 CI 主工作流）、T7（xmlsec1 作业修正）、T33（镜像流水线）、T42a（发布工作流），共 5 个。P12 T11 只是"文首注明"，不硬阻塞。
- 依赖：无。UD-03、UD-53、UD-54、UD-55 依赖它的答案。

### UD-03 P12 T0 问题 1（U1 与 OD-3）：CI 平台、Linux x86_64 runner、夜间 canary 调度
- 问题：P12 的严格模式作业、G7/G8 采样、夜间 canary 跑在哪个平台与 runner，何时调度。
- 选项（计划）：
  - A（计划推荐）：先只交付平台无关的 `xtask release-gate` 与作业说明，平台定了再加配置。
  - B：用户指定平台后，在 P12 Task 11 追加配置。
  - 调度部分：计划未列举备选，只说"7 天档的日程由 U1 的调度决定"（见 UD-17）。
- 推荐：A。设计只要求"CI 中的 `xtask zero-python`"，没指定平台。Linux x86_64 runner 是 G7、G8 与 `/proc` 采样的前提。
- 阻塞：P12 T11（作业说明，约 1 个，可先做）、夜间 canary（D12）与 G7/G8 采样所在的运行层任务（约 T23、T24、T31 至 T35，是否单独算看 UD-09、UD-08）。
- 依赖：与 UD-02 同一问题，建议用同一次提问同时拿到答案。

### UD-04 P12 T0 问题 2（U7 与 OD-7）：对等冻结日与目标切换日
- 问题：给出两个日期。回放录制窗口必须落在切换日前 90 天内、冻结日之后（adr_010 §3）。
- 选项：给日期（Task 29 据此倒排）；不给（Task 29 只交付排期公式与检查，不排日历）。用户已决定切换前必须补验 Keycloak 与 Ollama 相关 live 用例，补验时间计入倒排。
- 推荐：给日期。没有我可补充的依据。
- 阻塞：P12 T29（录制批次排期与执行），约 1 个，还影响 T40b 的时间倒排。
- 依赖：与 UD-07（凭证与环境）、UD-11 相关。

### UD-05 P12 T0 问题 3（U6）：录制人、审阅人、批准人名单
- 问题：三者两两不同的名单，写入 `docs/parity/approvers.toml`。
- 选项：给名单；不给（Task 3 的 `approvers.toml` 无法填，Task 6 的 waiver 作者校验无法生效）。
- 推荐：给名单。
- 阻塞：P12 T3（台账 schema 与加载器，`approvers.toml` 内容）、T6（棘轮与 waiver 作者校验），约 2 个。parallelism 把 T3 记为 Y1，但文件内容依赖该名单。
- 依赖：无。

### UD-06 P12 T0 问题 4（U5）：夜间 canary 的凭证与预算
- 问题：canary 使用哪些凭证，预算上限多少。
- 选项：计划未列举。缺失则 D12 的夜间全量运行（缺凭证即失败）无法落地。
- 推荐：未知，计划没给依据。
- 阻塞：D12 canary，具体任务编号计划未列。
- 依赖：UD-03（平台与调度）、UD-07（凭证）。

### UD-07 P3 Task 33、41 至 43、46 的 provider 凭证、录制审阅人与"能否缩减 provider 子集"
- 问题：用户何时、按什么顺序提供 provider 凭证与录制审阅人；P3 退出是否允许只验一部分 provider。
- 事实：P3 退出要求 Part B 在 `LITELLM_TEST_MODE=release` 通过，计划没有给出可缩减子集，登记册写"该判断待用户确认"（register 第 5 节末）。
- 选项：
  - 分批推进，顺序为 a Ollama 加模型，b openai 加 anthropic，c bedrock，d 其余 11 个（azure、vertex_ai、gemini、azure_ai、cohere、mistral、deepseek、xai、groq、fireworks_ai、together_ai）（登记册建议）。
  - 允许缩减子集退出 P3：计划原文不允许，需用户明确放宽。
  - 不提供：P3 保持"实现中"，Part A 核心退出已成立，Part B 与切换被卡。
- 推荐：分批推进，不缩减（登记册建议，与计划原文一致）。
- 阻塞：P3 T33、T41、T42、T43（凭证与录制）、T46（依赖 33 至 44），共 5 个；P12 T28、T29 共 2 个；P5 全部 R 类录制验收（"已验收"状态）。合计硬阻塞约 7 个，另加 P5 验收状态。
- 依赖：UD-12（P3 退出规则）。UD-04 的日期倒排依赖它。

### UD-08 登记册第 5 节的本机环境步骤（开 `LITELLM_TEST_NETWORK=1`、k6、SoftHSM2、Redis Cluster、Vault dev、Conjur、主备 PG）是否同意与按何顺序做
- 问题：步骤 1 至 7 需要用户同意或提供的本机环境。
- 选项（登记册）：
  - 步骤 1 开 `LITELLM_TEST_NETWORK=1`（无费用，解锁 14 个用例，含 SDK 8 个、HIBP、DNS 负向）；2 安装 k6；3 SoftHSM2 加 Ed25519 key；4 三主三从 Redis Cluster 加切换脚本；5 Vault dev 或 OpenBao；6 Conjur OSS；7 一次性主备 PG。前 6 步合计 26 个用例，不需要云账号。
  - 云凭证（AWS、GCP、Azure）和 Entra、DNS 域名：登记册标"费用待核实"。
  - 逐步选择性同意。
- 推荐：按登记册顺序，先同意步骤 1 和 2（零费用、解锁最多、最小）。理由取自登记册"投入小、解锁多、风险低"。
- 阻塞：解锁的是已写入的 live 用例，而非任务编号。同时覆盖 P12 的 U4（主备 PG 与 Redis Cluster 及切换命令）：P12 T31 至 T35 共 5 个。
- 依赖：无。步骤 8（Keycloak）见 UD-11。

### UD-09 G14 基准环境（P12 U2）
- 问题：adr_007 §2 的基准环境（2 台网关、PgBouncer、PG 主与同步备各 8 vCPU 64 GiB、Redis 3 主 3 从、mock 上游机、16 vCPU 压测机，加 k6、sockperf、memtier_benchmark、pgbench、OTel Collector）由谁提供。
- 选项：提供；不提供（正式 G3 事务级测量、G1 至 G9 完整混合负载测量无法做；P2 "核心退出"仍未成立，E-T25-1 与 E-G3-1）。计划未列举折中方案。
- 推荐：未知（无依据）。
- 阻塞：P3 T44、P12 T23、T24（约 3 个），P3 T46 间接。
- 依赖：UD-12（P2 正式 G3 是否算 P3 入口）。

### UD-10 P12 U9：上线维护窗口与通知渠道
- 问题：切换的维护窗口与通知渠道。
- 选项：计划未列举。
- 推荐：未知。
- 阻塞：P12 T39（切换 runbook 与上线检查清单），约 1 个。
- 依赖：UD-04。

### UD-11 P12 U10 与 P6 Keycloak：Keycloak 26 加 JDK 21、Ollama 的补验环境
- 问题：用户早先（E-LIVE-1，2026-11-02 与 11-03）决定不安装 Ollama 与 Keycloak，依赖它们的 live 验证先跳过。P12 又写"用户已决定切换前必须补验，不接受'用户没装'作为不适用"。需要用户确认现行口径与环境提供时点。
- 选项：
  - 切换前提供环境并补验（P12 T40b 现行写法；P6 核心退出里 Keycloak 组"属于核心"）。
  - 维持不安装：P6 Keycloak 欠账与 P3 Task 32 Ollama live 保持欠账，P12 严格模式不可能通过（缺任一变量即失败）。
- 推荐：确认现行口径"切换前补验"，并给时间点，因为 P12 是硬门槛。
- 阻塞：P12 T40b（1 个）；P6 Task 21、23、28、30 的 Keycloak 用例；P3 Task 32 的 8 个 live 用例。
- 依赖：UD-12、UD-04。

### UD-12 阶段退出口径：P2 的正式 G3、P3 Part B 未完成时 P4 开工、P6 无 Keycloak 时进入 P7
- 问题：登记册第 3 节列的三个"文字未写、待用户确认"项。工作事实上已越过这些点，需要用户追认或追回。
- 选项：
  - P2：正式 G3 测量缺失，P3 入口是否算正式满足。E-G3-1 记录用户 2026-11-02 临时解除暂停继续工作，正式测量"仍是 P2 退出前提，失败可能返工"。可追认，或要求在某节点前补测。
  - P3：Part B 未完成时 P4 已开工。可追认为允许，或要求 P3 完整退出前停止后续阶段的"已验收"登记。
  - P6：Keycloak 欠账推迟到 P12 前，是否允许 P6 记"退出"。
- 推荐：追认三项，但 P12 门禁仍要求补齐（登记册现行写法"明文可先退出、后补"对 P1 与 P2 live、P6 live 组成立）。这是我的归纳，计划对 P3 写的是"不能先退"，故 P3 一项需用户明确。
- 阻塞：这是口径确认，不直接卡任务，但决定 UD-07、UD-09、UD-11 是否算当前的门槛。
- 依赖：无。

### UD-13 覆盖率缺口：P3 补-f1 与 P6 Task 33
- 问题：P3 补-f1：domain 98.50%，app 的 admission、billing、router 合计 89.32%，均低于关键业务模块 100%。P6 Task 33：覆盖率未达标，Task 31 变异被分类器拒绝，`cargo outdated` 与 `cargo deny advisories` 无法运行，按欠账登记。
- 选项：
  - 补测试到规定值（P3 完整退出前）。
  - 用户确认放宽（登记册原文："或由用户确认放宽"）。
  - P6：补测试，或登记欠账；是否在独立 target 构建 `litellm-server` 与 `xtask` 后重跑 `llvm-cov`；`cargo outdated` 如何复核。
- 推荐：补测试（CLAUDE.md 要求关键业务模块 100%）。放宽需要用户明示。
- 阻塞：P3 T46（完整退出）与 P6 T33 收尾，约 2 个。
- 依赖：无。

---

## B. 阶段设计层的开放决定（计划已按推荐值执行或可执行，答复为确认或推翻）

### UD-14 P5 OD-10 [待用户确认]：费用上界能力矩阵的核对方式（偏离路线图入口条件）
- 问题：路线图 P5 入口要求"该家族费用上界能力矩阵已确认"，约 200 个 provider 逐一核对工作量大且部分文档缺失。
- 选项：
  - 计划推荐：每批 Step 1 对批内 provider 取证，有证据的格写入 spec 头部注释，无证据的格取保守值（硬预算下 `Unboundable`）并在台账标"矩阵未核实"，"已验收"要求矩阵有据或附理由。偏离路线图，须用户确认。
  - 按路线图：入口前全部核对完，才开 P5 批次。工作量大，会阻塞入口。
- 推荐：计划推荐（失败关闭，不借用同类 provider 的值，核对随批次摊开）。
- 阻塞：P5 T18 至 T43 与 T44；其中未做的 T21 至 T45 约 33 个。属软阻塞，T18 至 T21a 已按推荐值做完。
- 依赖：无。

### UD-15 P9 OD-10 [待用户确认]：含正文的 Redis 状态是否也受保留期最小值约束
- 问题：用户 2026-11-05 裁定（缓存 TTL、组织请求日志保留期、team 的 `body_retention_days` 取最小值，为 0 即不缓存）只落在响应缓存。P9 新增的含正文 Redis 状态（压缩原文、语义缓存条目、会话分类状态、adaptive 反馈、shadow 暂存）设计没说。
- 选项：
  - 计划推荐（默认按保守执行）：同一规则适用于全部含正文的 Redis 状态，保留期为 0 时功能退化（不压缩、不写语义缓存、无会话状态、跳过 adaptive 反馈、shadow 计 `withheld`），不报错。
  - 否决：只改这五个任务对 `RetentionCap` 的调用。
- 推荐：计划推荐。
- 阻塞：P9 T35、T36、T41b、T42、T46（5 个，软）。
- 依赖：无。

### UD-16 P12 OD-5 [待设计方决定]：RTO 目标取值
- 问题：设计 §13.1 "RTO 目标，计划阶段按环境冻结"的取值。
- 选项：计划建议值：PG 120 s（等于现有 `billing.pg_failover_rto` 默认值），Redis 全丢后 30 s 内 ready，实例重新调度由 G8 的 2 s 启动门槛覆盖不另设。冻结前 Task 31 与 32 取建议值并在演练报告标"未冻结"。改数需同步改配置默认值与 `lease_ttl > pg_failover_rto` 校验。
- 推荐：计划建议值。
- 阻塞：P12 T31、T32（软，约 2 个）。
- 依赖：UD-10、UD-08 的环境。

### UD-17 P12 D12 末句 [待设计方决定]：7 天档新鲜度（batch、fine-tune、video）的 canary 调度
- 问题：24 小时窗口的用例使该类运行只能每周一次，调度细节待定，回写设计 §11（Task 43）。
- 选项：计划未列举，只写"由 U1 的调度决定"。
- 推荐：未知。
- 阻塞：P12 T43 回写；canary 日程。
- 依赖：UD-03、UD-06。

### UD-26 P5 开放决策批（OD-1、2、3、7、8、9、11、13、15 待设计方决定；OD-4、5、6、14 设计方已裁、用户可否决）
计划推荐值是各任务当前执行依据。请用户批量确认或逐条否决。
- OD-1：P5 是否沿用 P3 D1 的两层退出（核心退出 = 本机 L、D 类用例；P5 退出 = 另加 R 类在 release 通过）。推荐沿用。影响全部、T44、T45。
- OD-2：`SearchProvider` 端口、`protocol::search` 与 18 个搜索适配器归 P5 还是 P9。推荐端口与适配器归 P5，`/v1/search` 路由与 `search_tools` 资源归 P9。（T17 已按此做完）
- OD-3：11 个不在 P5 实现的 A.1 行（decisions 6 行、sandbox 2 行、cursor、pydantic_ai_agents、transcribe 等）的承接。推荐按附录 B 的承接备注。影响附录 B、T44。
- OD-7：HF tokenizer 的来源与分发。推荐运行时按 `[tokenizers] dir` 加载并核对钉死的 sha256，golden 由一次性外部工具生成。（T6 已按此做完，onig 特性用户 2026-11-10 许可）
- OD-8：provider-specs 证明的管理 API 归 P5 还是 P10。推荐 P5 交付 repo、规则、加载器，路由归 P10。（与 UD-52 的 P10 OD-12 同一问题）
- OD-9：官方文档示例载荷夹具（D 类）能否支撑把"响应解析与 usage 归一化"记入核心退出。推荐可以，行状态仍为"实现中"。
- OD-11：15 个样板 provider 在 P3、P4 之后剩余的原生端点（T18 至 T23）归 P5 的 S 批。推荐归 P5。
- OD-13：免费额度计数键两个空缺。推荐 `shared_group` 缺省取目录模型 id，无 `credential_id` 不给折扣。
- OD-15：上游自报费用是否参与结算。推荐不参与，只作 evidence。
- 设计方已裁、用户可否决：OD-4 新增 `TextCharsIn` 与 `TtsCharacters` 同 meter 求和；OD-5 只加有生产者的 Usage 单位；OD-6 复用并扩展 `service_tier` 映射，`scale` 与未知值失败关闭；OD-14 免费额度结算锁顺序采纳方案 A（①②④③，备选方案 B 在 S2 之后追加锁计数行，改动面大，不采用）。
- 推荐：全部按计划推荐。
- 阻塞：软。所涉任务大多已做（T1 至 T21a）。
- 依赖：OD-8 与 UD-52（P10 OD-12）联动。

### UD-47 P8 开放决策批（OD-1、2、4、5、6、7、8、9 粒度、11、12、14、15 待设计方决定；OD-10 已确认 0/1/2；OD-3、OD-13 已裁；OD-9 部分已裁）
计划按推荐值执行，部分已落地（OD-2 控制方已接受）。
- OD-1：guardrail 挂载解析与 P9 策略引擎的边界。推荐 P8 实现实体挂载，经 `ports::guardrail::PolicySource` 留出策略来源，P8 生产实现返回空，P9 提供真实来源并复用同一 `resolve`。
- OD-2：OTLP gRPC 传输。推荐只实现 http/protobuf 与 http/json，`protocol = grpc` 在配置校验阶段以 `UnsupportedTransport` 拒绝，附录 A.3.1 登记"不适用"。
- OD-4：lago、openmeter 补价调整事件。推荐作为独立使用事件发送，带 `adjusts_event_id` 与 `adjustment = true`。
- OD-5：限额变更后再次越线是否再告警。推荐 dedup 键追加 `limit_fingerprint`。
- OD-6：告警升级。推荐 V1 不做自动升级，只用两级与 PagerDuty resolve，升级用 `alert_routes` 多路由表达。
- OD-7：独立端口 `/health` 与 `/metrics`。推荐 D2 的监听同时挂 `/health/live`、`/health/ready`、`/metrics`。
- OD-8：conduct 契约测试的"对真实 SDK 抓包"与零 Python 冲突。推荐夹具由阅读 SDK 0.2.x 源码手写，抓包拆成 live 用例。
- OD-9（粒度部分）：一个 outbox 行对应一个集成事件（operation 粒度），`UsageEvent` 加可选字段 `trace`、`timeline`、`error`。
- OD-11：`plugins` 与 `plugin_consents` 管理 API。推荐 P8 提供表、同意检查与 `/admin/v1/plugin-consents`，`plugins` 实例配置路由留 P10（与 UD-52 的 P10 OD-13 联动）。
- OD-12：secret 写入后端清单。推荐新增 `ports::secrets::SecretWriter`，只实现 vault、aws_sm、azure_kv、gcp_sm。
- OD-14：spend 捕获率核对的账单来源。推荐只交付框架与 OpenAI 适配器。
- OD-15：`cost_override` 的 post 插件入口。推荐 P8 不新增改写成本的驱动。
- 推荐：全部按计划推荐。
- 阻塞：软。P8 T1 至 T47 多数已按此做完，未做的 T37、T39、T39b、T43 起仍受 OD-1、OD-11 影响。OD-11 同时被 P10 T20 引用（P9-P12 分析标为 U）。
- 依赖：OD-11 联动 UD-52。

### UD-48 P9 孤儿路由 OD-3 与 OD-4：cursor 三条路由，Claude Code 网关的 `managed/settings`
- 问题：无阶段承接，等设计方补写。
- 选项（计划）：
  - OD-3：设计方补写一节（依据参考源 `response_api_endpoints/endpoints.py` 的 cursor 处理）后单独立项，附录 A 保持"待核实"。Task 53 只断言它们未注册。（P4 OD-2 也已推迟）
  - OD-4：oauth 四条与三条推理路由作为 `/claude_code_gateway` 前缀下对同名处理器的别名，`managed/settings` 不实现、附录 A 保持"待核实"。
  - 备选：指定一个阶段承接并补写设计。计划未列举细节。
- 推荐：计划推荐（不发明协议行为）。需用户指定"补写后由哪个阶段承接"。
- 阻塞：P9 T53（别名部分，约 1 个）。
- 依赖：无。

### UD-49 P9 OD-17：semantic router、complexity、adaptive 的大样本参考数据导出
- 问题：设计要求用旧库生成 ≥ 500 条参考判定、≥ 5,000 条 complexity 样本、K-S 检验，需运行旧 Python，与零 Python 纪律冲突。
- 选项：
  - 计划推荐：仓库内用参考源公式手算的表驱动 golden 与属性测试，大样本集登记为欠账，由用户在仓库外一次性导出数据文件（只有数据入仓）后补测。parity 行补齐前保持"实现中"。必须在 P12 严格发布模式前清偿，期间 Task 40 另补 complexity 边界属性测试。
  - 放弃大样本：需设计方改设计。计划未列举。
- 推荐：计划推荐，并请用户确认愿意在仓库外导出数据及时点。
- 阻塞：P9 T39、T40、T42（软，约 3 个）；P12 严格模式（硬）。
- 依赖：UD-04（时间点）。

### UD-50 P9 其余开放决策批（OD-1、2、5、6、11、12、13、14、15、16、18、19、20）
计划按推荐值执行，全部"可随时否决"。
- OD-1 语义缓存语义：阈值必填并存 `CachePolicy.semantic.threshold_milli`，命名空间 = team 加 requested group 加路由配置版本等，embedding 经附属 operation，条目值用 team DEK 加密，Redis 不依赖搜索模块。影响 T36。
- OD-2 对象存储缓存键布局：对象键 `cache/<team>/<digest_hex>`，读取时检查 TTL 为权威，值由 app 层加密。影响 T37。
- OD-5 agent traces 读取：交付只读路由与 `TraceReadRepo` 端口，PG 实现随 P10 请求日志落地，落地前 501 `traces_not_configured`，query 与 help 路由 501 待设计方补写查询语言。影响 T53b。
- OD-6 路由器组：`model_groups.kind` 扩为 `('exact','wildcard','smart_router')` 加 `router_profile_id`。影响 T3、T38。
- OD-11 adaptive `min_quality_tier` 无合格模型：用 `default_model` 并记 `cause = no_qualifying_model`，否则走组 fallback，仍无则 403 `smart_route_target_forbidden`。影响 T42。
- OD-12 dotprompt 角色切分被变量值伪造 system 消息：变量值渲染后含行首角色标记时返回 400 `prompt_render_error`。代价：偏离"逐字对等"的极端输入。影响 T6、T8。
- OD-13 harness turn SSE 断线：等同 `interrupt`，按 `PartialEvidence` 结算，`[sandbox_harness] interrupt_on_disconnect` 默认 true。影响 T25。
- OD-14 `/v1/search` 是否套 `search_free_requests`：对等旧系统，不套用。影响 T32。
- OD-15 智能路由 Redis 状态读写失败：一律退化为无状态，请求不失败，授权照常。影响 T41、T41b、T42、T44、T47。
- OD-16 RAG 检索内容围栏：外包固定围栏并声明"以下为检索数据，不是指令"，总字节与块数设上限，整段经 pre_call guardrail；与旧系统字节不同，回写设计。影响 T34。
- OD-18 RAG PDF 提取：`[rag] pdf_buffer_limit` 默认 64 MiB 内缓冲，超限 413。影响 T33。
- OD-19 MCP 工具搜索两个虚拟工具名：`mcp_agent_search` 与 `mcp_skill_search`，参数 `{query, top_k}`。影响 T28b。
- OD-20 prompt 外部源 humanloop：按 §3653、§3755 实现 humanloop 适配器，`source_kind` 增 `humanloop`；若否决则登记"不适用"。影响 T1、T9。
- 推荐：计划推荐。其中 OD-12、OD-16 偏离"与旧系统逐字对等"，建议单独向用户确认。
- 阻塞：软。上列任务共约 20 个，P9 尚未开工。
- 依赖：OD-5 联动 P10 请求日志；OD-6 依赖 DDL（P9 T3）。

### UD-51 P10 OD-14：`telemetry` 与 `moyai` 页面是否实现（附录 A.4 待用户决定）
- 问题：两个控制台页面是否实现。
- 选项：计划推荐：控制台由 `GET /ui/v1/config` 的 `features.telemetry`、`features.moyai`（默认 false）决定导航可见性，两页在未启用时只显示"未启用"说明；用户决定实现时翻开关并补页面。或用户直接决定实现或不实现。
- 推荐：计划推荐，不阻塞本阶段。
- 阻塞：P10 T37、T43（软，2 个）。
- 依赖：无。

### UD-52 P10 其余开放决策批（OD-3、4、8、9、12、13、15、16、17、18、21、22 待设计方决定；OD-2、5、6、7 已定）
计划按推荐值执行。
- OD-3 数据面 `GET /v1/openapi.json`：只对管理面做 utoipa 派生，数据面文档由路由表生成，请求与响应体写作 `object`。影响 T7、T40。
- OD-4 `audit_log` 防篡改：加 `BEFORE UPDATE OR DELETE OR TRUNCATE` 触发器抛错，不做哈希链，部署文档要求应用角色不授予 DELETE。影响 T1、T5b。
- OD-8 附录 A.2-g49 的 Python 运行时诊断行：`/debug/*`、`/memory-usage*`、`/lazy/warm/{name}`、`/otel-spans`、`/test` 记"不适用"，`/routes` 由 `GET /admin/v1/openapi.json` 取代，`/robots.txt` 由静态路由承接。影响 T7、T22、T47。
- OD-9 可访问性目标：WCAG 2.1 AA，jsdom 中 `axe-core` serious 与 critical 违规为零，对比度与焦点可见性只在 Playwright 检查（依赖 UD-01）。影响 T34、T36 至 T45。
- OD-12 provider spec 证明管理路由：P10 交付路由，P5 交付 repo 与规则。（与 UD-26 的 P5 OD-8 同一问题，P5 T12 的服务器装配仍 OPEN）影响 T20。
- OD-13 `plugins` 实例配置管理路由：P10 交付 CRUD，P8 交付 `plugin-consents`（与 UD-47 的 P8 OD-11 联动）。影响 T20。
- OD-15 登录后落地页与旧书签重定向：Task 36 从 `legacyPageRoutes.ts` 提取，登录后落地 `home`（有 `analytics:read`）否则 `chat`。影响 T35、T36。
- OD-16 自锁防护：写入使当前请求 IP 被排除时返回 409 `lockout_warning`，带 `X-Confirm-Lockout: true` 重发才执行。影响 T6。
- OD-17 能力集合存储：`api_keys.capabilities text[]` 与 `teams.capabilities text[]`，生效为并集。若否决则退回只读平台表。影响 T1、T3、T8、T13。
- OD-18 `teams?joinable=true` 与 `join`：`teams.joinable boolean NOT NULL DEFAULT false`，join 仅限同组织、角色固定 `member`、写审计。影响 T1、T8、T11。
- OD-21 `system/egress-ips`：引导配置 `[system] egress_ips`，只读返回。影响 T22。
- OD-22 team 元数据 schema 与 `team_metadata_validation_hook`：保持"不适用"，登记设计方裁定，若要实现需先定义数据模型。影响 T11、T38。
- 推荐：计划推荐。
- 阻塞：软，P10 尚未开工。上列涉及约 15 个任务。
- 依赖：OD-12 与 OD-13 联动 UD-26、UD-47；OD-9 联动 UD-01。

### UD-53 P11 OD-8：镜像签名与 SBOM
- 问题：是否同意使用 GitHub 仓库 OIDC 与 Rekor 公共日志做 cosign keyless 签名。
- 选项：cosign keyless 加 CycloneDX（`syft` 镜像 SBOM，`cargo-cyclonedx` 源码 SBOM），默认工作流写好但不触发发布（计划推荐，需用户确认）；cosign 自管密钥；不签名。
- 推荐：cosign keyless（无长期私钥可泄露）。
- 阻塞：P11 T33、T42（软加硬，T33 已被 UD-02 卡）。cosign、syft 本机未装。
- 依赖：UD-02。

### UD-54 P11 OD-9：对外发布目的地与账号
- 问题：crates.io、VS Code Marketplace 与 Open VSX、Terraform Registry（GPG）、Homebrew tap、OCI registry 哪些需要用户提供账号。
- 选项：默认只构建不发布（计划推荐）：产出可发布产物加 `workflow_dispatch` 且 `publish: false` 默认值的工作流加发布清单，实际发布由用户手动触发；或用户提供账号令牌使其可发布。`litellm-client` 的 crates.io 发布整体推迟（见 UD-57）。
- 推荐：默认只构建不发布。
- 阻塞：P11 T12、T27、T30b、T41、T42a（软，约 5 个）。
- 依赖：UD-02、UD-57。

### UD-55 P11 OD-10：变更日志工具
- 问题：是否同意引入 `git-cliff`。
- 选项：`git-cliff`（钉版本并校验 SHA-256，只在发布工作流运行，`cliff.toml` 入库）（计划推荐，需用户确认）；自写 `xtask changelog`；手写。
- 推荐：`git-cliff`（提交信息已是 conventional commits）。
- 阻塞：P11 T42（1 个，软）。
- 依赖：UD-02。

### UD-56 P11 OD-14：AWS 与 GCP 部署模块的计算目标
- 问题：AWS 用 ECS Fargate 还是 EKS，GCP 用 Cloud Run 还是 GKE。
- 选项：计划暂定 ECS Fargate 与 GKE，Task 39、40 先核对官方文档（ECS `stopTimeout` 上限、Cloud Run 终止宽限，后者据评审约 10 秒且不可配置，**未实证**）。Fargate 上限不足则 AWS 改 EKS（用 Helm chart）或明确降级；Cloud Run 不成立则 GCP 用 GKE。最坏关停约 100 秒（默认值）。
- 推荐：计划暂定，先核对后定。这一条首先是事实核对，用户只需在核对结果出来后确认降级方案。
- 阻塞：P11 T39、T40（软，2 个）。
- 依赖：无。

### UD-57 P11 OD-16：`litellm-client` 的发布方案（设计 §2.2 与 §8.27.1 自相矛盾）
- 问题：内部 crate 不发布，client 却只依赖 `litellm-protocol` 与 `litellm-util`，`cargo publish -p litellm-client` 必败。
- 选项：A 发布 protocol 与 util 并承担其稳定性；B client 自带数据面类型，不依赖 protocol；C 推迟（本阶段控制方已裁 C，默认只构建，发布须用户确认）。A 与 B 需设计方裁定，不在本阶段。
- 推荐：本阶段维持 C。A 与 B 需要设计取舍，计划未给推荐。
- 阻塞：P11 T12、T42a（软），P12 T39b（GA 切 1.0.0）的发布面。
- 依赖：UD-54、UD-58 的 OD-12。

### UD-58 P11 其余开放决策批（OD-2、3、4、5、6、7、11、12、13、15、17）
计划按推荐值执行，用户可推翻。
- OD-2 OpenAPI 到 client：`typify` 生成 schema 类型，`xtask` 另生成操作表，手写泛型调用层（T10）。备选 `progenitor`、自写生成器。
- OD-3 CLI 退出码：0 成功、1 未分类、2 用法、3 未登录、4 权限、5 未找到、6 版本冲突、7 网络或服务端不可用（T13）。备选只有 0 与 1。
- OD-4 CLI 输出：`--output table|json`，TTY 默认 table（T13）。备选只 JSON、再加 yaml。
- OD-5 凭证后端：macOS `apple-native`，Windows `windows-native`，Linux 默认 0600 文件，不用 `linux-native`，Secret Service 在 musl 下可否由 T14 实证后定（T14、T42b）。
- OD-6 `litellm-server` 增加 `healthcheck` 与 `drain` 子命令：两个都加（T3、T32、T35、T38）。备选不加、只加 `healthcheck`。
- OD-7 Terraform provider 验收的网关来源：默认 `ServerProcess`，testcontainers 变体写成 live（T31）。偏离设计字面。
- OD-11 CLI 对非 TLS 的远端 URL：拒绝非回环主机的 `http://`（T8、T13）。备选允许并警告、拒绝但允许显式开关。
- OD-12 版本号：P12 门禁前全部 `0.y.z`，GA 时 client 为 `1.0.0`（T12、T42，承接 P12 Task 39b）。
- OD-13 Windows 目标：只编译 `x86_64-pc-windows-msvc`，不做运行测试，登记欠账 P11-G8（T42）。备选编译并测试、不做。
- OD-15 `db init` 在已初始化库上：`schema_meta` 哈希等于本二进制时幂等成功，其他非空库拒绝，建表前取 `pg_advisory_xact_lock`（T2、T36、T38）。偏离设计字面"非空拒绝"。
- OD-17 交付物 profile：`release-fast`（T32、T42a）。备选 `release` fat LTO，须先在 adr_007 基准环境重测。
- 推荐：计划推荐。OD-11、OD-15、OD-17 偏离设计字面或影响发布，建议单独确认。
- 阻塞：软，P11 尚未开工，涉及约 15 个任务。
- 依赖：OD-12 联动 UD-57。

---

## C. P5 专项裁定（报告里登记的 open ruling）

### UD-18 workload_identity（P5 Task 14）
- 问题：`WorkloadIdentityPayload { provider, audience, token_file }` 缺联邦交换所需字段，如何处置。Anthropic WIF 文档列出 federation rule id、organization id、service account id、workspace id（交换端点与 grant type 未核实）；OpenAI 需 identity provider id 与 service account id。
- 选项（`p5-task-14-report.md`）：
  - A（报告推荐）：读官方参考后扩展 payload 与凭证 schema 校验，加入各 provider 字段，按 provider 实现读 `token_file` 的 jwt-bearer 交换，固定端点，仅 platform-admin 全局作用域。
  - B：把 `workload_identity` 从 P5 删除，Anthropic 与 OpenAI 继续用 API key。
  - C：对未核实的端点实现（不推荐，无证据）。
- 推荐：A，需先取得官方参考的证据。
- 阻塞：P5 T14 的 workload_identity 部分（1 个，硬）。
- 依赖：无。

### UD-19 GDCH `ca_cert_path`
- 问题：GDCH 服务账号的 `ca_cert_path` 目前没有被使用，`infra-http` 无自定义 CA 支持。
- 选项：报告只写出限制，没有列举处置选项。可推导：给 `infra-http` 增加自定义 CA 能力（范围扩大到出站客户端与 `UrlPolicy`）；或把 GDCH 限定为公共 CA 并在 spec 声明不支持该字段。未列举，需用户或设计方定。
- 推荐：我的判断：不静默忽略，二选一并写入 spec 校验（字段存在却不生效违反失败关闭）。
- 阻塞：P5 T37（gdc chat 适配，F2 批，软）。
- 依赖：无。

### UD-20 GDCH 签名用 `p256` 还是 `ring`（RUSTSEC-2026-0387）
- 问题：GDCH 用 `p256` 签 ES256，其 `crypto-bigint 0.5.5` 在 RUSTSEC-2026-0387（时序）下，目前记入 `deny.toml`。
- 选项：保持 `p256`（报告推荐，签名时间不对调用方可观测，直到采用 p256 0.14）；改用 `ring`（常数时间，但需 PKCS#8 私钥，不能直接解析 SEC1）。
- 推荐：保持 `p256`，p256 0.14 栈采用时再换（报告）。
- 阻塞：无（已实现），仅 `deny.toml` 豁免的确认。
- 依赖：无。

### UD-21 fireworks_ai Responses 的 usage 字段名
- 问题：fireworks_ai `responses` 响应 `usage` 字段名，文档写 `prompt_tokens`，OpenAI Responses 形是 `input_tokens`。现状靠录制才能确定（live register 第 535 行）。
- 选项：计划与登记册未列举处置方案。可推导的候选：只按文档 `prompt_tokens` 解析；两种名都接受；等 live 录制后定。
- 推荐：我的判断：等录制，期间 usage 读不到时按准入上界结算（计划对其他 Estimated 场景的统一做法）。需要用户确认是否接受此做法。
- 阻塞：P5 fireworks_ai responses 验收（软）。
- 依赖：UD-07（凭证）。

### UD-22 xai 文件 retrieve 与 content 保留与否
- 问题：用户裁定"只承接上传与删除"，但 2026-11-12 的 xAI 文档列出 retrieve 与 content，现已保留，与裁定有出入。
- 选项：保留（现状）；按裁定拒绝（删去 retrieve 与 content）。
- 推荐：我的判断：按文档保留，但需用户明确同意偏离。
- 阻塞：P5 T19b 的确认（软，1 个）。
- 依赖：无。
- 状态：[用户裁定 2026-12-05：xAI 文件保留上传、读取、内容与删除，按 Python 增加列表（visible-scope SSOT），UD-22 作废]（裁定 48）。列表由网关资源行提供，不调上游 GET /v1/files，见设计 Task 19b 段。

### UD-23 Bedrock batch、files、vs（E-P5T21-5，三个设计裁定）
- 问题：落地 Bedrock batch 与 files 需要三个裁定，未裁定前不写代码。
- 选项（设计 §7.4.2 E-P5T21-5）：
  - ① 文件存放：Bedrock 无 Files API，OpenAI 形文件只能映射为 S3 对象，需要部署参数 `s3_bucket` 与 `role_arn`，加 S3 的 SigV4（签名名 `s3`）上传、读取、删除，客户端给的 `s3://` 地址不得发往上游。
  - ② 批量输入翻译：OpenAI batch 行改写为 `{recordId, modelInput}`，复用 `converse::build` 转 Converse 体并设 `modelInvocationType = Converse`，结果行转回聊天响应并累加 `usage`；页面没给输出行的 usage 字段，读不到按准入上界结算。
  - ③ vs：没有官方一一映射的线格式，保持未实现，与 azure_ai 的 vs 同处理。
- 推荐：计划方案：① 部署参数 `s3_bucket`、`role_arn`，② 翻译为 Converse，③ 不实现。
- 阻塞：P5 T21b 的 batch 与 files（1 个，硬）。
- 依赖：无。

### UD-24 Bedrock stt 与 rt
- 问题：stt 无线格式依据（模型参数页没有语音转写模型，Nova Sonic 是语音到语音）；rt 是 `invoke-with-bidirectional-stream`，需要事件载荷分块签名与全双工 HTTP/2，现有 SigV4 只签请求头，事件翻译与 usage 字段均未核对。
- 选项：计划写"不发明，待用户裁定"，未列举选项。可推导：保持未实现并登记不适用；或另立任务做事件签名与 HTTP/2（工作量大，未估算）。
- 推荐：我的判断：保持未实现并登记。
- 阻塞：P5 T21 的 stt 与 rt 行（软）。
- 依赖：无。

### UD-25 xai 图片价格人工核对
- 问题：override 种子 0.02（`grok-imagine-image`）与 0.04（`grok-imagine-image-2.0`）取自 docs.x.ai（2026-11-11），与 catalog 中 0.06 不一致，待 live 验证（live register 32）。最新 override 修订会替换种子，P10 必须携带这些行。
- 选项：保持 override 种子（现状，用户已裁定关闭 E-P5T18-5，待 live 核对）；改用 catalog 0.06。
- 推荐：保持现状，live 凭证到位后核对。
- 阻塞：无（已实现），P10 需携带种子行。
- 依赖：UD-07。

---

## D. P4、P7、P8 的 open ruling

### UD-27 Anthropic 请求推导 `max_tokens` 上界所依据的假设
- 问题：E-FU-1（用户 2026-11-10 已裁）规定输入上界取请求体字节数、输出取 `max_tokens`，结算额以上界封顶并记 `capped_from`。隐含假设是"输入 token 数不超过请求体字节数"。RESUME 仍把"该假设"列为待用户裁定。
- 选项：计划与报告没有备选方案。已知兜底：`cache_control`、`service_tier`、`inference_geo`、`speed`、provider 自跑工具、无正数 `max_tokens` 一律不推导（fail closed）。
- 推荐：我的判断：确认该假设成立理由（Anthropic tokenizer 每 token 至少一个字节），或用户给出否决依据。未验证，需用户确认。
- 阻塞：无（已提交 `3137d42f51`），仅确认。
- 依赖：无。

### UD-28 provider 内置 passthrough 的通配路由（`/openai/{endpoint}`、`/anthropic/...`）
- 问题：设计 §8.18.9 首条写了内置通配前缀，但 `PassthroughService` 只认配置端点目标，没有基于 deployment 的目标解析与 `ProviderHeaderDecl`，E-T27-6 本任务不登记。
- 选项：计划与报告未列举备选。可推导：实现 deployment 目标解析加 `ProviderHeaderDecl` 并登记内置通配；或在设计里把它降为"不适用/后续"。
- 推荐：我的判断：先定是否在 P4 内补做。
- 阻塞：P4 T27 遗留项（软）；影响 P12 对等行。
- 依赖：无。

### UD-29 删除 `gemini_count_tokens_builds_request`（P4 Task 21e）
- 问题：`CountTokensProvider` 端口是 Anthropic Messages 形态，`GoogleAdapter` 声明 `count_tokens_native: false`，Gemini `countTokens` 在本地由 `app/inference/gemini_native.rs` 计数。
- 选项（`task-21e-report.md`）：新增 Gemini 形态的上游 count-tokens 端口（`ports/provider.rs`）加适配器方法；或按裁定删除该计划项。
- 推荐：计划 E-T27-8 建议删除（Gemini countTokens 在本地计数）。
- 阻塞：无（P4 全部已做），仅计划与台账收口。
- 依赖：无。

### UD-30 官方 SDK WebSocket 子协议密钥认证缺口
- 问题：官方 SDK 的 WebSocket 把 key 放在子协议里，网关只从头部认证，原生 WebSocket Realtime 形态无法连接（design 8.18.5、8.18.10、ADR 037、live register 16；task-11 与 task-29 报告）。
- 选项：计划与报告未列举。可推导：支持子协议传 key（需处理 key 出现在握手头与日志的泄露面）；或保持仅头部认证并在设计登记不适用。
- 推荐：我的判断：如支持子协议认证，必须保证 key 不进日志与错误文本；是否值得需用户定。
- 阻塞：无（行为未改），影响 SDK 契约的 WebSocket 形态。
- 依赖：无。

### UD-31 crypto-shred 悬空：孤儿 provider 副本与没有 deleter 的资源种类
- 问题（P4 follow-up 报告）：
  - 孤儿资源的 provider 引用在被销毁的 key 下，之后 provider 侧清理不可能（设计接受，orphaning 时有告警）。
  - 孤儿副本自身 `discard` 失败时留在 provider，仅记 ERROR（`file_copy_orphaned`），无补偿。
  - 没有注册 deleter 的资源种类停留在 `deleting` 并一直占着 shred。
  - 组织私有凭证不销毁（范围只含 team DEK）。
  - `TeamSealer` 明文 DEK 缓存 300 s，shred 后其他实例最长 5 分钟仍可读；备份保留包裹后的 DEK 直到过期。
- 选项：报告未列举。可推导：为无 deleter 的种类补 deleter 或设终态超时；为孤儿副本加补偿任务；org-private 凭证加 shred 设计；缩短或失效 DEK 缓存。
- 推荐：我的判断：先要用户定"无 deleter 种类是否应超时进入 orphaned"，因为它让 shred 无限期悬空。
- 阻塞：P4 follow-up 收口、P12 T41（切换后清理核对）相关项（软）。
- 依赖：无。

### UD-32 FailOpen 插件 panic 与超时是否 fail-closed（P8 Task 40b）
- 问题：`FailOpen` 绑定下，插件 panic 或 hook 预算超时由 `PluginBinding::settle` 记 warning 并跳过插件，pre_call 与 post_call 请求或响应原样通过，对脱敏类 guardrail 意味着原文放行。绑定预算 = 实例超时 × (重试 + 1) + 1 s，driver 超时通常先被 runner 折成拒绝，后备只拦"卡住或 panic 的插件"。编辑无法写回时已改为 503 `guardrail_unavailable`（与失败模式无关）。
- 选项：保持（文档化的 `on_unreachable` fail-open）；改为 panic 与后备超时一律 fail-closed（至少对会改写内容的 guardrail 如脱敏）。
- 推荐：我的判断：对会改写内容的 guardrail，panic 与后备超时 fail-closed，否则 FailOpen 会泄露原文。需用户确认。
- 阻塞：P8 T40b 相关与 T39、T39b（软）。
- 依赖：无。

### UD-33 Gemini 内置工具无 `functionDeclarations` 时仍无定义（P8 Task 47b）
- 问题：`googleSearch`、`codeExecution` 等内置项没有 `functionDeclarations` 键，仍不产生工具定义，`tool_permission` 无法对它们按类型名以外的粒度检查（`block_code_execution` 也无工具定义路径）。
- 选项：报告未列举。"Open for the user"。
- 推荐：未知。
- 阻塞：无。
- 依赖：无。

### UD-34 SAML 登录的 assertion 捕获与登录时 RFC 8693 换 refresh token（E-T14-1 7a）
- 问题：`SamlVerifier` 不保留原始 assertion，SAML 没有 refresh token，换 token 需要为每个 IdP client 单独决策。`subject_source = refresh_token` 目前只对 OIDC 登录带回的 refresh token 有效。
- 选项：计划写"需用户决定后另排任务"，未列举。可推导：SAML 登录不支持 `subject_source = refresh_token`（在配置校验时拒绝）；或另排任务实现 assertion 保留与逐 IdP 的换 token 策略。
- 推荐：我的判断：先在配置校验层拒绝 SAML 与该 subject_source 的组合，另排任务不是紧急项。
- 阻塞：P7 T40（装配）不阻塞，但影响 SAML 用户的 MCP token exchange 功能。
- 依赖：无。

### UD-35 per-user MCP 表缺级联删除（`mcp_user_variables`、`mcp_sso_assertions`、`mcp_user_credentials`）
- 问题：这三张表在组织或用户删除时没有级联（P7 Task 13b、14 报告），"与之前的 credentials 表一致，未改"。
- 选项：报告未列举。可推导：加外键级联或在删除级联用例里显式清理；或保留（残留加密行，org DEK 销毁后不可读）。
- 推荐：我的判断：纳入既有 `app::cascade`，因为含加密凭证与用户标识，残留属合规风险。需用户确认范围。
- 阻塞：无硬阻塞，P7 T1 的 DDL 已落地，改动需 `chore(db)`。
- 依赖：UD-31（同属级联与 shred 议题）。

---

## E. P3 Task 45 遗留（E-T45-2 ⑤ 与设计 §7.3.8 第 11 条，均"未裁定"）

计划把以下八项记为"等控制方或用户决定，本轮不做"。计划与设计均未列举选项。

### UD-36 流式 fan-out 合并
- 问题：只实现了响应体合并，流式 fan-out 合并未实现。选项：未列举。推荐：未知。阻塞：无（P3 Part B 的完整对等）。

### UD-37 b8 的 `thought: true` 片段
- 问题：目标返回推理时一律发 `thought: true` 片段，不看请求是否要求。选项：未列举。推荐：我的判断：按请求是否要求推理决定是否发出（对等行为需用户确认）。

### UD-38 Foundry 的 gpt-5 与 o 系列 `max_completion_tokens`
- 问题：azure_ai 的 spec 对所有非 Claude 模型把 `max_completion_tokens` 改名为 `max_tokens`，Foundry 的 gpt-5 与 o 系列需要 `max_completion_tokens`。选项：未列举。推荐：我的判断：按模型家族门控（azure_ai 已有 `family_protocols` 机制），否则这些模型的输出上限参数会被上游拒绝。

### UD-39 cohere 错误 498 的归类
- 问题：目前暂归 BadRequest。选项：未列举。推荐：未知，需 cohere 官方文档证据。

### UD-40 azure_ai 上 Cohere embed 的 `max_batch`
- 问题：未设。P3 T32 评审对 ollama 有同类结论（上界取窗口乘条数或设 `max_batch` 让管道拆分）。选项：未列举。推荐：我的判断：设一个有官方依据的 `max_batch`，否则按条数乘窗口取上界。

### UD-41 anthropic 的 `anthropic-version`
- 问题：官方示例用 `2026-10-21`，适配器发 `2023-06-01`，待真实凭证核对。选项：保持 `2023-06-01`；改为官方示例版本；做成 spec 可配置。推荐：未知，需真实凭证验证（依赖 UD-07）。

### UD-42 provider crate 里的私有请求发送辅助代码与 core `Sender` 去重
- 问题：anthropic、google、ollama、aws 各有一份私有请求发送辅助，core 的 `Sender` 目前只有 cohere 使用。选项：未列举。推荐：我的判断：统一到 core `Sender`，属重构，建议排在 P5 批次稳定后（CLAUDE.md 要求公共模块抽象但禁止自动架构优化，需用户授权）。

### UD-43 azure_ai 上的 `ct`（count_tokens）是否原生
- 问题：Task 33 报告里 azure_ai 的 `ct` 是否原生未裁定。SNAPSHOT 的"通用"项写"azure_ai countTokens 原生（§7.2）"，与此是否一致需核对。选项：未列举。推荐：未知。

- UD-36 至 UD-43 共同阻塞：P3 T45 的收口记录（软），不卡后续阶段。共同依赖：UD-07 影响其中 UD-39、UD-41 的取证。

---

## F. 其他历史未答复项（SNAPSHOT 末节，RESUME 称 ledger 里没有找到答复）

### UD-44 E-T20-a：assistants run 的 `stream=true` 在创建前拒绝
- 问题：计划原文要求 Call 形态加断连部分结算，实现是"创建前拒绝，不新增流式端点"。设计 §3695 已写入该行为，但没有找到用户答复。
- 选项：保留拒绝并回写设计（建议）；按计划原文支持流式加断连部分结算。
- 推荐：保留拒绝（SNAPSHOT 建议，设计已写）。
- 阻塞：无。

### UD-45 `x-litellm-response-cost` 是否含附属项费用
- 问题：设计 §184 写"计入 spend 的费用合计，含附属 operation"，SNAPSHOT 建议"保持只含主调用，总额以 `spend_events` 按 `request_id` 汇总"，两者矛盾。设计 §4119 还写含 in_spend 的 guardrail 费用。
- 选项：只含主调用；含附属 operation（设计原文）。
- 推荐：我的判断：以设计原文为准，除非用户明确要求变更，因为 header 与 spend 的一致性是 parity 行。
- 阻塞：P8 T65、T66（settle 相关，软）；P12 对等行。

### UD-46 A.3.13.4 `api-version` 规则
- 问题：现为"不在白名单则 400"，与设计"SDK 默认版本按 deployment 版本处理并写 trace"自相矛盾（设计行 8876）。
- 选项：保留 400（SNAPSHOT 建议）；改为按 deployment 版本处理并写 trace。
- 推荐：保留 400，回写设计。
- 阻塞：无（P5 T20a 已按白名单实现）。

---

## 推荐提问顺序

排序原则：先问"前置最少且解锁任务最多"的，同一答案能顺带解决的合并成同一次提问，纯确认类（软阻塞）放后面，按风险高低排。

1. UD-02 P11 CI 托管（同时拿到 UD-03 的答案，同一问题，解锁 P11 五个任务加 P12 T11）
2. UD-01 P10 Chromium（解锁 P10 T34、T45，链上约 12 个）
3. UD-14 P5 OD-10 能力矩阵（已按推荐执行，确认后 P5 约 33 个任务不再带偏离风险）
4. UD-07 P3 provider 凭证、审阅人、不缩减子集（硬阻塞 P3 五个加 P12 两个；先问是否允许不缩减，再问提供顺序）
5. UD-12 阶段退出口径（决定 UD-07、UD-09、UD-11 是否算当前门槛）
6. UD-18 workload_identity（计划与报告已有推荐 A，只需一个选择）
7. UD-23 Bedrock batch 与 files 三个裁定（有计划推荐，解锁 T21b）
8. UD-32 FailOpen fail-closed（安全相关，影响 P8 后续）
9. UD-31 crypto-shred 悬空（安全与合规相关）
10. UD-08 本机环境步骤（先同意 `LITELLM_TEST_NETWORK=1` 与 k6）
11. UD-04 冻结日与切换日，UD-05 名单，UD-06 canary 凭证与预算（P12 T0 其余三问，与 UD-03 同批问最合适，但依赖 UD-02）
12. UD-09 基准环境，UD-11 Keycloak 与 Ollama 补验环境，UD-10 维护窗口
13. UD-13 覆盖率缺口
14. UD-15 P9 OD-10 保留期，UD-16 RTO，UD-17 canary 7 天档
15. UD-19 至 UD-22、UD-24、UD-25（P5 其他专项，小）
16. UD-27 至 UD-30、UD-33 至 UD-35（P4、P7、P8 的 open ruling）
17. UD-36 至 UD-43（P3 Task 45 遗留八项，可一次说明后逐项问）
18. UD-44 至 UD-46（历史未答复三项）
19. UD-48、UD-49、UD-51、UD-53 至 UD-57（P9 至 P11 需用户确认的少数项）
20. UD-26、UD-47、UD-50、UD-52、UD-58（各阶段按推荐执行的"批量确认"项，最后一次性确认，除非用户想推翻个别条目）

## 数量与排名

共 58 条决定。其中硬阻塞（无答复不能开工）的：UD-01、02、03、04、05、06、07、09、10、11、18、23，约 12 条；其余为软阻塞或纯确认。

按解锁任务数排名前 5（硬阻塞优先，软阻塞单列）：
1. UD-07 P3 provider 凭证与录制审阅人：硬阻塞约 7 个（P3 T33、41、42、43、46，P12 T28、T29），另加 P5 全部 R 类验收。
2. UD-02 P11 CI 托管：硬阻塞 5 个（P11 T4、6、7、33、42a），顺带 UD-03 解锁 P12 T11 与 canary。
3. UD-08 本机环境步骤（含 U4 主备 PG 与 Redis Cluster）：P12 T31 至 T35 共 5 个，另解锁已写入的 live 用例。
4. UD-01 P10 Chromium：硬阻塞 2 个（T34、T45），链上最多约 12 个。
5. UD-09 基准环境：约 3 个（P3 T44、P12 T23、T24）。

按软阻塞规模：UD-14 P5 OD-10（约 33 个）、UD-50 P9 批（约 20 个）、UD-52 P10 批（约 15 个）、UD-58 P11 批（约 15 个）。

## 疑似已过期、需核对（未计入 58 条）

- Vertex `api_key` 作为 access token（P5 Task 8 报告"决定未经用户"）：P5 计划 Task 8 状态行已写"用户裁定 2026-11-10"，ledger 仍写"awaiting the user's review"。以计划为准，建议向用户一句话确认即可。
- P6 Task 16 的 PEM 密钥强度检查"ruling pending"：P6 计划 E-T16-1 已写入处置（加载时对解析后的值调用 `validate_keypair_pem`），视为已结案。
- P4 OD-1 至 OD-14、P7 OD-1 至 OD-14（除 OD-5 为设计原文）：均标"设计方已定：采纳推荐"，不属未决。
- P12 控制方已裁定的 OD-1、2、4、6、8、9、10：不再讨论。

## 不属于用户的决定（只供协调者知晓）

- P3 Task 45 备忘第 7、8 条：adr_022 修订与 adr_010 manifest 位置的 ADR 编号分配，"待控制方裁定"（与 P6 的 adr_033 及以后编号冲突）。
- 三分支合并顺序与编号冲突（G1、G2、G8）：协调者事项。
- P8 Task 16b 是否已满足"P6 Gate 合入 B"：需核对，不是用户决定。
- P5 T12 的服务器装配（`providers.spec_dirs`、热更新、违约标记任务）ledger 仍 OPEN：工作项，不是决定。
- 编译锁与机器资源（G3）：协调者调度，不需用户裁定。

