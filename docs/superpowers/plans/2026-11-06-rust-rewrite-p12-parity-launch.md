# P12 对等验收、性能与上线门禁 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 把设计 §13 的五道切换前门禁变成可由 Rust `xtask` 机器核对的流程：附录 A 与 §11 发布矩阵的 parity 台账、`release` 与 `record` 严格模式、adr_007 的 G1 至 G9 正式压测与 G3 定稿、adr_010 的离线回放门禁、§13.1 的灾备与回滚演练、切换 runbook 与值守手册。凡需要用户环境或凭证的验收，工具与文档先交付，运行结果以 skip 登记和"未通过"状态如实阻塞切换。

**Architecture:** 门禁逻辑全部落在 `xtask`（纯函数加子命令，不含 sqlx），需要访问 PG 的测量与演练驱动放在 `tests/test_suite/bin/`（与 `bench_hot_account`、`bench_outbox` 并列），断言用例放在 `tests/test_suite/suite/`。台账是一个 TOML 文件，把设计附录 A 的每一行和 §11 场景表的每一行绑定到具体 test id，`xtask parity` 读取设计 Markdown、台账、一次严格模式全量运行的 libtest 输出与 `skipped.tsv`，三者互相核对。`xtask release-gate` 按固定顺序编排全部门禁并写发布报告，平台无关，CI 只需调用它。

**Tech Stack:** Rust 1.98.0（edition 2024）、`xtask`（新增依赖 `serde`、`toml`、`jiff`，均已在 workspace 中）、test-suite 的 `[[bin]]`、k6（开环）、`sockperf`、`memtier_benchmark`、`pgbench`、OTel Collector file exporter。零 Python，壳脚本不引入。

**Spec:** `docs/superpowers/specs/2026-10-31-rust-rewrite-design.md` 的 §1、§2.1、§10、§11、§13、§13.1、附录 A（A.1 至 A.4、A.4.1）与 §14 中 ADR-028、ADR-029。冻结的方法与门槛：`docs/adrs/adr_007_performance_gates_and_benchmark_baseline.md`、`adr_010_offline_replay_acceptance.md`、`adr_022`、`adr_035`、`adr_036`。路线图 P12 节与"live 验收欠账登记"。欠账总表 `docs/superpowers/live-acceptance-register.md`。前置计划：P3（`2026-11-02-rust-rewrite-p3-inference-router-providers.md`，E-LIVE-1、D31、Task 30 至 33、44）、P4、P5（`provider_ledger.toml`）、P6（`.worktrees/rust-rewrite-trackc` 上的计划，E-LIVE-1）、P7、P8（D31 的 G6 驱动）。P9、P10、P11 按路线图引用，其符号以各自计划落地为准。

## Global Constraints

- 工具链 `1.98.0`、edition 2024。一切 cargo 命令带 `--profile release-fast`，并沿用 P8 的约定以 `lockf -k /Users/aidenpan/RustroverProjects/litellm/.worktrees/.cargo-compile.lock` 为前缀（同一时刻只有一个编译）。
- 唯一测试入口 `cargo test --profile release-fast --test test_suite`。测试只在 `tests/test_suite/`，生产代码无 `#[cfg(test)]`，临时目录在 `dist/test_suite/<用例名>/`。门禁产物放 `dist/release/`。
- 不用模拟数据。parity 抽取器的测试直接读真实的设计文档，libtest 输出解析的夹具取自本仓真实运行的输出（文件头注明命令与日期）。压测数据集是合成租户（adr_007 §4），不含真实租户数据，不属于测试数据，不得用于功能验收。
- `xtask` 不含 sqlx `query!`（P3 E-T31-3，否则 `xtask sqlx-prepare` 无法离线重建）。访问 PG 的驱动放 test-suite 的 `[[bin]]`，沿用 `bench_hot_account` 的 sqlx 用法，`xtask sqlx-prepare --check` 必须通过。
- 生产代码禁止 `unwrap/expect/panic!`、`let _ = fallible()`、索引切片，库与 bin 根 `#![deny(warnings)]`、`#![forbid(unsafe_code)]`。无 dead code，自己的改动产生的孤儿同步清理。同一能力只有一个实现（无 `_v2`）。
- 门槛数值与测量方法只来自 adr_007，P12 不得改数、不得改方法。方法变更必须先有 superseding ADR，ADR 编号由控制方在写入时取下一个空号（本计划称"新 ADR"，不预占编号）。
- 严格模式语义（设计 §11）：`LITELLM_TEST_MODE=release` 与 `record` 下，适用的 live 用例、官方 SDK 契约测试或故障恢复测试缺依赖、缺凭证、跳过或失败，入口均返回非零。
- 许可证：不得读取或移植 `enterprise/` 与 `litellm/proxy/enterprise/`，本阶段不读取任何参考仓库代码。
- 演练与压测的破坏性操作只允许发生在显式声明的一次性目标上，绝不触碰共享测试库（`litellm_rust_test` 与 `litellm_rust_*`）和任何生产数据。
- 编译纪律（CP）：迭代期只用 `cargo check --profile release-fast -p <crate>`，每个任务只跑本任务过滤后的测试一次，阶段末全量 clippy、build、test 各一次。运行测试前 `sysctl -n vm.loadavg` 1 分钟负载小于 30。
- 提交：`<type>(<scope>): <subject>` 加空行加正文加空行加 `Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>`，只在本地提交，不 push。人写文档遵循仓库文风（不用 emoji、不用破折号、少用分号与冒号）。

**编译次数预算**：纯 xtask 任务（1 至 10、12、13、16 至 22、25、26、30）各 1 次 CP 过滤测试加 1 次 `cargo check`。含 `[[bin]]` 的任务（14、19、30、31 至 35）各加 1 次 `cargo build --profile release-fast -p litellm-test-suite --bins`。需要 `ServerProcess` 的任务（27、34、38）各加 1 次 `cargo build --profile release-fast -p litellm-server`。Task 43 全量 clippy 1 加 build 1 加 test 1。超出时在任务提交正文写明原因。

## Review Focus

设计隐含、主路径测试不会自然覆盖、最可能伤到使用者的八类情况，各自已作为测试或检查加入所属任务：

1. **台账与测试 id 的绑定被篡改**：删除或改名一个失败的测试、把 `已验收` 行的 evidence 悄悄缩短、把行改成 `不适用` 而无人签字。期望 parity 失败。-> Task 5 `accepted_row_with_unlisted_test_id_fails`、`accepted_row_whose_test_is_missing_from_the_list_fails`，Task 6 `shrunk_evidence_against_base_revision_fails`、`accepted_to_not_applicable_without_approved_waiver_fails`。
2. **skip 伪装成通过**：用例在 release 下提前 `return` 而不经 `live`、`skipped.tsv` 被第二次测试进程截断、全量运行被 `--skip` 或过滤参数缩小、`#[ignore]` 的用例。期望门禁失败。-> Task 7 `ignore_attribute_is_rejected`、`direct_reads_of_test_env_outside_live_are_rejected`，Task 8 `extra_libtest_arguments_are_refused`、`two_test_invocations_are_refused`，Task 4 `ignored_and_filtered_out_tests_are_not_passes`。
3. **演练在非一次性目标上做破坏性操作**：把演练指向生产库、共享测试库或不带声明的地址。期望拒绝且不连接。-> Task 30 `drill_refuses_every_target_outside_its_policy`（含 `litellm_rust_test`、`litellm_rust_*`、无 attestation、确认串不符）。
4. **压测数据含真实租户数据或被误用**：压测库里存在非合成组织、报告打印连接串。期望播种器拒绝非空库、报告不含 URL。-> Task 14 `seeder_refuses_a_database_that_already_has_organizations`、`report_never_contains_a_database_url`。
5. **压测结论被事后放宽**：在环境不合规时给出通过结论、把 p99 的 H 代入 G3 的 Q99 上限、三次运行只取最好一次。期望 `non_conforming` 无结论，上限只按 adr_007 公式，三次必须全过。-> Task 13 `g3_q99_bound_uses_h_at_p50`，Task 21 `outside_envelope_yields_no_verdict`、`one_failing_run_of_three_fails_the_gate`。
6. **runbook 的权限与审计**：特权步骤用共享 master key 执行、步骤没有审计行、切换后 break-glass 凭证未轮换。期望 runbook 每个特权步骤写明角色与审计验证命令，预发演练实测审计行存在。-> Task 39 `rehearsal_privileged_steps_leave_audit_rows`。
7. **回放录制含 secret 或已过期**：入库样本带授权头、批次窗口超过 90 天、录制人与审阅人相同。期望门禁失败。-> Task 26 `batch_older_than_90_days_fails`、`recorder_equal_to_reviewer_fails`，Task 8 `replay_scan_runs_in_every_profile`。
8. **发布报告与各阶段产物不属于同一 tip**：parity、压测、回放、演练分别在不同提交上通过后拼成一份报告。期望报告生成器拒绝。-> Task 9 `artifacts_from_different_tips_are_refused`、`dirty_tree_is_refused_in_cutover_profile`。

---

## 实现现状核对（本计划引用的真实符号，起草时在 `.worktrees/rust-rewrite-trackb` 只读核对）

| 能力 | 真实现状 | 计划处理 |
|---|---|---|
| live 门控 | `tests/test_suite/src/live.rs`：`TestMode::{Local, Release, Record}`、`mode() -> Result<TestMode, SupportError>`、`evaluate(mode, test, missing, skip_log) -> Result<bool, SupportError>`、`skip_log() -> Result<&'static Path, SupportError>`、`require(test, vars)`。`Local` 缺依赖时向 `dist/test_suite/skipped.tsv` 追加 `<test>\tmissing: A,B` 并返回 false，`Release` 与 `Record` 返回 `SupportError::MissingLiveDependency`。`skipped.tsv` 在每个测试进程首次使用时截断 | 沿用。Task 8 要求全量运行只能是一次 cargo 调用，否则前一进程的 skip 行丢失 |
| 现有 live 用例 | `suite/harness.rs` 中的用例覆盖 `evaluate` 的 Local 与 Release 两种行为及 `skip_log` 的截断。SDK 经 `src/sdk.rs` 的 `missing_dependencies()` 再 `evaluate`，其余经 `live::require`。51 个被 skip 的用例清单见欠账总表 | 沿用，不改语义 |
| `#[ignore]` | `tests/test_suite` 与 `xtask` 中为零（`git grep` 无命中） | Task 7 把零命中固化为门禁 |
| xtask 子命令 | `replay-import`、`replay-scan`、`zero-python`、`deps`、`db-reset`、`sqlx-prepare`、`catalog-sync`、`bench-upstream`、`ttfb-probe`、`k6-quantiles`。**没有** `parity`、`replay`（只有 `replay-import` 与 `replay-scan`）、`release-gate`。路线图与设计里的"`xtask replay`"指这两者 | 新增 Task 5、8、9、10、18、20、21、22、26 的子命令 |
| 回放组件 | `tests/test_suite/src/replay.rs`：`ReplayUpstream`、`Sample`、`Expect`、`Observed`、`Mismatch`、`compare(expect, observed) -> Vec<Mismatch>`、`MAX_SAMPLE_BYTES`。`infra-http::record::{RecordConfig, ExchangeRecorder}`。xtask 的 `replay::{import, scan, exit_code, DEFAULT_FIXTURES}`。`tests/test_suite/fixtures/replay/` 目录尚不存在，没有任何录制批次 | Task 25 至 27 在其上建门禁，不重写比较逻辑 |
| 压测工具 | test-suite bins：`bench_hot_account`、`bench_outbox`、`billing_probe`。xtask：`bench-upstream`、`ttfb-probe`（`ttfb_probe::{ProbeArgs, run, write_report}`）、`k6-quantiles`（`k6_quantiles::{compute, G3Quantiles, FAILURE_MS}`）。`xtask/bench/g3_hot_account.js`。测试 `bench::hot_account_driver_smoke`、`bench::incomplete_attestation_is_rejected`、`bench_g3::g3_k6_smoke`。`Calibration`、`Attestation`、`ENVELOPE` 与 `Θ_max` 公式是 `bench_hot_account.rs` 的私有项 | Task 12 把它们迁到 `xtask::gates`，避免第二份实现 |
| 压测报告 | `docs/bench/2026-p3-g3-k6.md` 是空模板。`docs/bench/2026-p2-g3-hot-account.md`（P2 Task 9 live 运行后提交）在本 worktree 不存在 | Task 23、24 [运行] |
| 灾备相关配置 | `billing.pg_failover_rto` 默认 120 s，`billing.lease_ttl` 默认 600 s，`lease_ttl > pg_failover_rto` 由 `crates/app/src/billing/lease.rs` 的 `validate` 强制（`ConfigError::LeaseTtlNotAboveRto`）。`[server] shutdown_grace` 默认 30 s（`crates/server/src/config.rs`）。`/health/live`、`/health/ready`、`/health/backlog`、`/health/drain`、`/health/shared-status` 在 `crates/api-http/src/ops.rs`。`check-config <file>` 在 `crates/server/src/startup.rs` | 演练与 runbook 直接引用 |
| PITR 恢复门禁 | 设计 §11 与 §13.1 要求"新库在维护模式拒绝计费调用"与按原 id 幂等导入责任记录。代码、其他阶段计划与设计均**没有**维护模式开关或导入工具的机制（P1 计划只写"推迟到 P12 灾备演练"） | 开放决策 OD-4，Task 36 为条件任务 |
| 台账与 CI | 没有 `docs/parity/`，没有 CI 配置（无 `.github`），没有 `deploy/` | 台账由 Task 3 创建，CI 见 OD-3 |
| `billing_operations` | `scripts/schema.sql` 中 `state IN ('reserved','dispatched','async_pending','uncertain','settled','cancelled')`，`created_at timestamptz` | G9 的 SQL 判据取自它 |
| 其他阶段交付（以各自落地为准，起草时只引用计划） | P5 `tests/test_suite/fixtures/provider_ledger.toml`（215 行，Task 7）。P8 D31 的 `outbox.sequencer_batch` span 与 1M 行预填驱动（Task 9、10）。P4 的 `billing.session_turn_txn` span。P8 的 `JobScheduler` 注册表访问器与 `AlertType` 全集。P11 的镜像与 Helm PrometheusRule | 各任务第一步用 codegraph 核对真实名字，不存在则登记缺口给所属阶段，不在 P12 发明 |

## 计划裁定（本计划新增，设计无明文处，用户可推翻）

| 编号 | 裁定 | 理由 |
|---|---|---|
| D1 **[设计方决定]** | **台账是证据映射，状态仍以设计附录 A 为准。** 附录 A.1、A.2、A.4 以及 A.3 中带 `状态` 列的表（A.3.3.1 的 D-* 用例表、A.3.5、A.3.7、A.3.10 的状态表）的状态只读设计 Markdown。A.3 中没有 `状态` 列的清单（A.3.1 名称网格、A.3.2、A.3.4、A.3.6、A.3.8、A.3.9、A.3.11、A.3.12、A.3.13.x 参数表）与 A.4.1，其状态写在台账的 `[[item_status]]`。每行状态只有一个权威来源 | 设计序言说状态列"在实现过程中维护"，但这些表没有该列。两处各写一份会漂移 |
| D2 **[设计方决定]** | **行 id 文法**（抽取器唯一产生，台账只引用）：A.1 为 `A1:<provider>`；A.2 为 `A2-g<NN>:<方法> <旧路径>`，`NN` 是能力域在附录 A.2 中的出现序号 01 至 49（沿用 P1 D24 与 P5 的 `A.2-gNN` 记法）；A.3 为 `A3.<节号>:<首列文本>`；A.4 为 `A4:<旧交付物>`；A.4.1 为 `A41:<SDK 函数列首格>`；§11 场景表为 `S11:<首列文本>` | 设计没有行号，按内容寻址比按序号稳定 |
| D3 **[设计方决定]** | **evidence 记录** `kind ∈ {replay, live, local, sdk, bench, drill, rehearsal}`，`fresh ∈ {release_run, canary_72h, async_7d}`（对应设计 §11 分层门禁的 72 小时与 7 天）。`replay`、`live`、`local`、`sdk` 必须列 test id，`bench`、`drill`、`rehearsal` 列产物文件路径（`verdict.toml` 或演练记录）并要求其 `tip_sha` 与本次发布一致。域选择器 `A2-gNN:*` 只允许在填写 `reviewer` 与 `note` 时使用，并计入报告的 `coarse_rows` 供人工复核 | 908 行逐行写 evidence 不现实，但粗粒度必须有人负责 |
| D4 **[设计方决定]** | **两个门禁档位。** `--profile rc`（内部灰度，设计 §13 门禁 5 的前置）允许 `docs/parity/exemptions.toml` 中逐行签字的豁免，报告显著标出。`--profile cutover` 不接受任何豁免，等于设计 §13 门禁 1 的字面要求。豁免记录含 `row`、`reason`、`proposer`、`approver`（必须是用户或用户书面指定的代理人，且不得等于 proposer，沿用 adr_010 §7）、`expires`（UTC 日期） | 设计只有"100% 或不适用"一档，灰度期需要可审计的中间态，但切换不得放宽 |
| D5 | **严格运行只有一次 cargo 调用。** `xtask release-gate` 先 `cargo test … -- --list` 取全集，再在同一环境一次性运行全部测试，禁止过滤、`--skip`、多次调用。`skipped.tsv` 在 `release` 档只允许 adr_010 §2 的机会样本原因行，其余任何行失败 | `skipped.tsv` 每进程截断，多次调用会丢 skip 记录。机会样本是设计允许的 0 样本项 |
| D6 | **P12 的新 live 变量不预占 G 编号。** 登记到欠账总表时取届时下一个空闲 G 号，本计划用 `U1` 至 `U9` 指代（见"用户需提供"） | P9、P10、P11 同期起草，可能也登记 G26 起的编号 |
| D7 | **工具层与运行层分开。** 带 `[运行]` 标记的任务需要 P0 至 P11 全部退出与用户环境，其余任务（工具、驱动、文档、台账抽取）只需 P8 退出即可开工，使 `xtask parity` 早于 P12 落地，兑现路线图 Review Focus 的"每阶段退出时 `xtask parity` 确认本阶段行均有 test_suite 用例 id" | 路线图原文把 P12 入口定为 P0 至 P11 全部退出，工具层提前是对它的一处放宽，见 OD-2 |
| D8 | **回滚只在 Rust 系统内。** 设计 §13 与 ADR-029 明确不回退到 Python，任务书中的"回滚到旧系统 runbook"按设计改写为：不可回头点之前的中止（流量根本未切换）、不可回头点之后的三层 Rust 内回滚（版本、能力开关、配置） | 照任务书字面会违反设计的 `[决定]` |
| D9 | **不发明迁移工具。** 设计 §13"上线 [决定：不做迁移，无历史数据]"，新旧并行只存在于上线窗口内的"停止试用中 Python 实例"，没有数据同步、双写与影子流量 | 设计已决定 |

## 开放决策

每项给出完整方案、推荐与理由。逐个向用户确认，已确认的不再讨论。

| 编号 | 决策点 | 方案 | 推荐与理由 |
|---|---|---|---|
| OD-1 **[待设计方决定]** | 仍依赖 live 或凭证的未验收行在发布门禁里如何处理 | A：`cutover` 与 `rc` 都严格，未验收行一律阻塞。B：`rc` 允许逐行签字豁免，`cutover` 严格（D4 的做法）。C：`cutover` 也允许逐行签字豁免，带豁免上线 | 推荐 B。设计 §13 门禁 1 要求 100%，C 违反它且没有判据说明豁免的上限，A 让灰度无法在凭证陆续到位的过程中进行。B 的机制已在 Task 6 实现，用户不签字则等同 A |
| OD-2 **[待设计方决定]** | 是否允许 D7 把工具层提前到 P8 退出之后开工 | A：允许。B：严格按路线图，P0 至 P11 全部退出后才开工 | 推荐 A。工具层不依赖 P9 至 P11 的代码，越早落地，P9 至 P11 每个阶段退出时就能用 `xtask parity` 而不是人工核对清单 |
| OD-3 **[待设计方决定]，需用户提供** | CI 平台与 runner（仓库中没有任何 CI 配置） | A：先只交付平台无关的 `xtask release-gate` 与作业说明文档，平台确定后再加配置。B：用户指定平台后在 Task 11 追加配置文件 | 推荐 A。设计只要求"CI 中的 `xtask zero-python`"，没有指定平台。Linux x86_64 runner 是 G7、G8 与 `/proc` 采样的前提 |
| OD-4 **[待设计方决定]** | PITR 恢复门禁（设计 §13.1、§11 PITR 行）的程序化支持 | A：P12 只交付 runbook 与人工核对 SQL，§11 PITR 行保持"实现中"，在严格档下阻塞 `cutover`。B：先由设计方补一节设计（维护模式开关、责任记录幂等导入接口、恢复后授权与资源状态核对），再由 Task 36 实现 | 推荐 B。§11 明确该行"必须进入发布矩阵"，而全仓没有对应机制，A 等于永久阻塞。设计未定义接口，P12 不自行发明，Task 36 在设计回写前不得开工 |
| OD-5 **[待设计方决定]** | §13.1"RTO 目标，计划阶段按环境冻结"的取值 | A：PG 120 s（等于现有 `billing.pg_failover_rto` 默认值），Redis 全丢后 30 s 内 ready，实例重新调度后 30 s 内 ready（等于 `shutdown_grace` 默认值）。B：用户按实际环境另给数值 | 推荐 A。120 s 已被 `lease_ttl > pg_failover_rto` 的启动校验与 P2 D7 引用，改数需同步改配置默认值。30 s 两项是本计划的建议值，设计只写"秒级" |
| OD-6 **[需用户提供]** | adr_007 §2 基准环境与 k6、预发环境、一次性主备 PG 与 Redis Cluster | 见"用户需提供"U2 至 U4 | 环境到位前所有 `[运行]` 任务只产出脚本与文档，gate 状态为"未通过" |
| OD-7 **[待设计方决定]，需用户提供** | 对等冻结日与目标切换日 | 回放录制窗口必须落在切换日前 90 天内、冻结日之后（adr_010 §3，路线图 P12）。需要用户给两个日期，计划据此倒排 Task 29 | 无日期则 Task 29 只交付排期公式与检查，不排日历 |
| OD-8 **[待设计方决定]** | 切换后"值守模式"的周期与"缩短告警阈值"的数值（设计 §13 只有定性描述） | A：14 个日历天，Task 38 基线文件中的每个阈值给出"常态值"与"值守值"两列，值守值为常态的一半 B：用户另定 | 推荐 A 作为起点。两个数值都是本计划的建议，不是设计内容，用户可改，基线文件是唯一落点 |
| OD-9 **[需用户提供]** | 夜间 canary 的执行者、凭证与费用预算 | 设计 §11 要求 live canary 每晚运行、结果 72 小时内有效，异步族（batch、fine-tune、video）按 7 天 | 未提供时 `live` 类 evidence 只能在发布前现跑，`canary_72h` 的行在 `cutover` 下仍可通过但报告标注"发布前现跑" |
| OD-10 **[待设计方决定]** | 发布报告与豁免、waiver 记录的签署与存放方式 | A：报告与记录进仓库，`approver` 字段为用户姓名或代理人，靠 git 提交身份追溯。B：另加签名（如 git 签名提交或 detached 签名文件） | 推荐 A 起步，`xtask parity` 的 `--against` 棘轮（Task 6）已防止静默缩水。要密码学签名需用户指定方案 |

## 用户需提供（P12 全部运行层任务的前提，登记到欠账总表时取新 G 号，D6）

| 编号 | 内容 | 用途 |
|---|---|---|
| U1 | CI 平台与 Linux x86_64 runner | 严格模式作业、G7 与 G8 采样、夜间 canary |
| U2 | adr_007 §2 的基准环境：2 台网关、PgBouncer、PG 主与同步备（各 8 vCPU 64 GiB）、Redis 3 主 3 从、mock 上游机、16 vCPU 压测机，以及 `k6`、`sockperf`、`memtier_benchmark`、`pgbench`、OTel Collector | Task 23、24 |
| U3 | 预发环境与全部 provider 凭证（含 G16 与 P5 的 G22 至 G25）、录制审阅人、provider 用量导出（O2） | Task 28、29 |
| U4 | 一次性的主备 PG 与 Redis Cluster 及其切换命令（对应欠账总表 G7、G8 的变量） | Task 31 至 35 |
| U5 | 夜间 canary 的凭证与预算 | OD-9 |
| U6 | 录制人、审阅人、批准人的名单（三者两两不同） | adr_010 §3、§7，D4 |
| U7 | 对等冻结日与目标切换日 | OD-7 |
| U8 | 容器运行时与镜像仓库访问（导出镜像根文件系统做零 Python 扫描） | Task 39 |
| U9 | 上线维护窗口与通知渠道 | Task 39 |

## 文件结构

```
xtask/
├── Cargo.toml                                  # Task 3（serde、toml、jiff）
├── bench/mixed.js                              # Task 16（G1 混合场景）
├── bench/conditional.js                        # Task 17
└── src/
    ├── main.rs, lib.rs                         # 每个新子命令改（共享文件）
    ├── parity/{mod.rs, rows.rs, ledger.rs, results.rs, gate.rs, ratchet.rs}   # Task 1 至 6
    ├── strict_scan.rs                          # Task 7
    ├── release.rs                              # Task 8、9（release-gate、release-report）
    ├── coverage_gate.rs                        # Task 10
    ├── gates/{mod.rs, calibration.rs, ceilings.rs, verdict.rs, compare.rs}    # Task 12、13、21、22
    ├── span_quantiles.rs, host_probe.rs        # Task 18、20（span-quantiles、rss-sampler、startup-probe）
    ├── replay_gate/{mod.rs, manifest.rs, o2.rs}# Task 25、26
    └── drill.rs                                # Task 30（目标策略与时间线计算）
tests/test_suite/
├── Cargo.toml                                  # Task 14、19、30（[[bin]]）
├── bin/{bench_seed.rs, bench_sql_checks.rs, drill_probe.rs}               # Task 14、19、30
├── src/{lib.rs, live.rs, bench_dataset.rs}     # Task 7（live）、14（bench_dataset）
├── suite/main.rs, suite/xtask/{mod.rs, parity.rs, strict_scan.rs, release.rs, gates.rs, replay_gate.rs, drill.rs, coverage_gate.rs}
├── suite/e2e/{replay_all.rs, drills.rs}        # Task 27、31 至 35
├── suite/app/jobs_p12.rs                       # Task 37
├── suite/release/baseline.rs                   # Task 38
└── fixtures/xtask/{libtest_list.txt, libtest_run.txt, llvm_cov_summary.json}   # Task 4、10（真实输出）
docs/
├── parity/{ledger.toml, exemptions.toml, waivers.toml, coverage_exceptions.toml, alert_baseline.toml}   # Task 3、6、10、38、42
├── bench/{p12-gates-template.md, results/<date>/…}                        # Task 22 至 24
├── release/{ci-jobs.md, dr-drills.md, cutover-runbook.md, go-live-checklist.md, oncall-handbook.md, cleanup-attestation.toml}   # Task 11、31 至 41
└── adrs/                                       # Task 24、43（新 ADR，编号由控制方定）
```

## 并行性与共享文件冲突清单

Part A（Task 1 至 11）内部串行：5 依赖 1 至 4，6 依赖 5，8 依赖 5 与 7，9 依赖 8。Part B 的纯 xtask 任务（12、13、18、20、21、22）与 Part A 互不依赖，可并行开发但**同一时刻只有一个编译**。14 依赖 12 的迁移已合入（同改 `bench_hot_account.rs`）。Part C 的 25、26 依赖 Task 1 的抽取器（waiver anchor 校验）。Part D 的 30 先于 31 至 35。Part E 的 37、38 独立，39 依赖 9、21、26、31 至 35 的产物格式。Task 42 系列依赖 5，且应在各阶段的验收行回写之后做。

共享文件（并行时按"取并集"合并）：`xtask/src/{main.rs, lib.rs}`、`xtask/Cargo.toml`、`tests/test_suite/{Cargo.toml, src/lib.rs, suite/main.rs, suite/xtask/mod.rs}`、`tests/test_suite/bin/bench_hot_account.rs`（Task 12、14 同改，串行）、`docs/superpowers/live-acceptance-register.md`、`tests/test_suite/ENVIRONMENT.md`、路线图。P9、P10、P11 同期也会改 `suite/main.rs` 与 `Cargo.toml`，冲突时取并集。设计附录 A 的行状态由各阶段回写，P12 只在用户批准的"不适用"转换时才改行（Task 6 的 waiver 流程）。

---

## Part A：parity 台账与严格发布模式

### Task 1: 附录 A.1 与 A.2 行抽取器

**Files:**
- Create: `xtask/src/parity/{mod.rs, rows.rs}`
- Modify: `xtask/src/lib.rs`（`pub mod parity;`）、`xtask/Cargo.toml`（`serde`、`toml`、`jiff`）
- Test: `tests/test_suite/suite/xtask/parity.rs`（新建，并在 `suite/xtask/mod.rs` 登记）

**Interfaces:**
- Produces（供 Task 2 至 6）：
  - `parity::rows::RowStatus { NotStarted, InProgress, Accepted, NotApplicable, ToVerify }`，`RowStatus::parse(cell: &str) -> Result<(RowStatus, Option<String>), XtaskError>`（取单元格首个词，`不适用（理由）` 的括号内为理由，取值词只有设计序言列出的五个）。
  - `parity::rows::RowId(pub String)`，`Row { pub id: RowId, pub status: Option<(RowStatus, Option<String>)>, pub enterprise: bool, pub credentials_ready: Option<bool> }`（`status` 为 None 表示设计里没有状态列，见 D1）。
  - `parity::rows::Inventory { pub rows: Vec<Row>, pub a2_domain_counts: Vec<(u8, usize)>, pub baseline_commit: String }`。
  - `parity::rows::extract_a1_a2(design: &str) -> Result<Inventory, XtaskError>`。

- [ ] **Step 1: 写失败测试**（读真实设计文件 `docs/superpowers/specs/2026-10-31-rust-rewrite-design.md`）：`parity::a1_has_215_provider_rows_with_family_counts_68_50_20_18_59`、`parity::a1_non_provider_rows_are_not_counted_as_providers`（17 个非 provider 条目不进 `A1:` 集合）、`parity::a2_has_908_rows_in_49_domains_and_each_domain_matches_its_heading_count`（域标题括号里的"N 条"与抽到的行数逐域相等，总和 908）、`parity::a2_row_ids_are_unique`、`parity::a2_domain_numbers_follow_heading_order_g01_to_g49`（g01 为 Chat 域、g49 为 Health 域，与 P1 D24 一致）、`parity::a2_enterprise_rows_total_73`、`parity::a2_trailing_sections_are_not_domain_rows`（运行时注册、未接入 30 条、多处定义三节不进 908）、`parity::status_parse_takes_the_leading_word_and_the_reason_in_parentheses`、`parity::baseline_commit_is_a713ed6bab`（序言与 §13 写的对等基线）。
- [ ] **Step 2: 运行确认失败**：`cargo test --profile release-fast --test test_suite xtask::parity`，期望因 `xtask::parity` 不存在而编译失败。
- [ ] **Step 3: 实现** `extract_a1_a2`。逐行扫描 Markdown，`### A.1` 到 `### A.2` 之间取表格行（第一格去反引号为 provider，倒数第一格为状态，倒数第二格为"凭证就绪"是或否）。`### A.2` 下 `#### ` 标题按出现序给 `NN`，只有标题含"（N 条"的才是能力域。行 id 按 D2。
- [ ] **Step 4: 运行确认通过**，同一过滤。
- [ ] **Step 5: 提交** `feat(xtask): extract appendix a1 and a2 rows for the parity gate`。

### Task 2: A.3、A.4、A.4.1 与 §11 场景表行抽取器

**Files:**
- Modify: `xtask/src/parity/rows.rs`
- Test: `tests/test_suite/suite/xtask/parity.rs`

**Interfaces:**
- Consumes: Task 1 的 `Row`、`RowId`、`RowStatus`。
- Produces: `rows::extract_a3_a4(design: &str) -> Result<Vec<Row>, XtaskError>`（A.3.x 各节 id 为 `A3.<节号>:<首列文本>`，A.3.1 的名称网格逐名一行，有 `状态` 列的表读状态，其余 `status: None`；A.4 为 `A4:`；A.4.1 为 `A41:`，`status: None`）；`rows::extract_s11(design: &str) -> Result<Vec<Row>, XtaskError>`（§11"集成与故障注入"表，`S11:` 前缀，`status: None`）。

- [ ] **Step 1: 写失败测试**：`parity::a3_1_lists_56_callback_names`（设计写的 56 个可注册名）、`parity::a3_4_has_8_cache_backends_and_a3_5_has_9_secret_backends`（取自标题括号）、`parity::a3_10_has_22_jobs`、`parity::a3_3_1_cases_carry_status_from_the_design`、`parity::a3_13_parameter_tables_have_no_design_status`（`status` 为 None，归台账）、`parity::a4_has_27_rows_and_a41_has_26_rows`（以抽取时设计正文的表行数为准，测试常量旁注明设计行号）、`parity::s11_table_rows_are_extracted_and_ids_are_unique`（起草时点 61 行，同样以设计行号核对）、`parity::every_extracted_id_has_a_known_prefix`。
- [ ] **Step 2: 运行确认失败**，过滤 `xtask::parity`。
- [ ] **Step 3: 实现** 两个函数。表头识别：第一格为"名称""旧 hook""项""#""旧参数 / 头""UI 能力""旧交付物""SDK 函数（证据）"，场景表首格为"场景"。网格表（A.3.1）的单元格按 `名称` 逐格拆行，`[ENT]` 后缀保留在 id 外、记 `enterprise`。
- [ ] **Step 4: 运行确认通过**。
- [ ] **Step 5: 提交** `feat(xtask): extract appendix a3, a4 and the section 11 matrix rows`。

### Task 3: 台账 schema 与加载器

**Files:**
- Create: `xtask/src/parity/ledger.rs`、`docs/parity/ledger.toml`（只含 `[meta]`，条目由 Task 42 系列回填）、`docs/parity/exemptions.toml`、`docs/parity/waivers.toml`（均只含空表头）
- Modify: `xtask/src/parity/mod.rs`
- Test: `tests/test_suite/suite/xtask/parity.rs`

**Interfaces:**
- Produces:
  - `ledger::EvidenceKind { Replay, Live, Local, Sdk, Bench, Drill, Rehearsal }`、`ledger::Freshness { ReleaseRun, Canary72h, Async7d }`。
  - `ledger::Evidence { pub id: String, pub rows: Vec<String>, pub tests: Vec<String>, pub artifact: Option<String>, pub kind: EvidenceKind, pub fresh: Freshness, pub reviewer: Option<String>, pub note: Option<String> }`。
  - `ledger::ItemStatus { pub row: String, pub status: RowStatus, pub reason: Option<String> }`。
  - `ledger::Exemption { row, reason, proposer, approver, expires: jiff::civil::Date }`，`ledger::Waiver { row, reason, proposer, approver, anchor: String }`。
  - `ledger::Ledger { pub meta_baseline: String, pub evidence: Vec<Evidence>, pub item_status: Vec<ItemStatus> }`，`Ledger::load(path: &Path) -> Result<Ledger, XtaskError>`；`load_exemptions`、`load_waivers` 同形。
  - `Ledger::expand(&self, inventory_ids: &BTreeSet<String>) -> Result<BTreeMap<String, Vec<&Evidence>>, XtaskError>`（展开 `A2-gNN:*` 选择器，未知行 id 与无 reviewer 的选择器报错）。

- [ ] **Step 1: 写失败测试**：`parity::ledger_rejects_unknown_row_ids`、`parity::selector_without_reviewer_is_rejected`、`parity::selector_expands_to_every_row_of_the_domain`、`parity::bench_evidence_requires_an_artifact_and_replay_evidence_requires_tests`、`parity::duplicate_evidence_ids_are_rejected`、`parity::not_applicable_item_status_requires_a_reason`、`parity::exemption_with_equal_proposer_and_approver_is_rejected`、`parity::expired_exemption_is_ignored_with_a_finding`。夹具是测试自建的小 TOML 与真实抽取的 id 集合。
- [ ] **Step 2: 运行确认失败**。
- [ ] **Step 3: 实现** 上述类型与 `load`（`serde` 加 `toml`，`deny_unknown_fields`）。TOML 形态：`[meta] baseline = "a713ed6bab"`、`[[evidence]]`、`[[item_status]]`。
- [ ] **Step 4: 运行确认通过**。
- [ ] **Step 5: 提交** `feat(xtask): add the parity ledger schema and loader`。

### Task 4: libtest 与 skipped.tsv 解析

**Files:**
- Create: `xtask/src/parity/results.rs`、`tests/test_suite/fixtures/xtask/libtest_list.txt`、`tests/test_suite/fixtures/xtask/libtest_run.txt`（真实输出，文件头不可加注释，故在同目录 `SOURCE.md` 记录命令、日期与 tip SHA）
- Test: `tests/test_suite/suite/xtask/parity.rs`

**Interfaces:**
- Produces:
  - `results::TestOutcome { Ok, Failed, Ignored }`。
  - `results::Run { pub listed: BTreeSet<String>, pub outcomes: BTreeMap<String, TestOutcome>, pub skipped: Vec<SkipRow> }`，`SkipRow { pub test: String, pub reason: String }`。
  - `results::parse_list(text: &str) -> BTreeSet<String>`（取 `<id>: test` 行）、`results::parse_run(text: &str) -> BTreeMap<String, TestOutcome>`（取 `test <id> ... ok|FAILED|ignored` 行）、`results::parse_skipped(tsv: &str) -> Result<Vec<SkipRow>, XtaskError>`、`results::load(list: &Path, run: &Path, skipped: &Path) -> Result<Run, XtaskError>`。

- [ ] **Step 1: 生成夹具**：在本仓对一个小过滤（如 `harness::`）真实运行 `cargo test --profile release-fast --test test_suite harness:: -- --list` 与不带 `--list` 的运行，输出存入 `fixtures/xtask/`，`SOURCE.md` 记录命令、日期、`git rev-parse HEAD`。
- [ ] **Step 2: 写失败测试**：`parity::list_parser_reads_every_harness_test_id`、`parity::run_parser_maps_ok_failed_and_ignored`（夹具里没有 FAILED 时，用同文件拼接的真实失败行以外的构造不允许，故该用例以一行 `test x ... FAILED` 的内联文本验证解析器，它不冒充任何运行结果）、`parity::skipped_parser_splits_test_and_reason_on_the_first_tab`、`parity::ignored_and_filtered_out_tests_are_not_passes`（被 filtered out 的 id 不在 `outcomes` 中）。
- [ ] **Step 3: 运行确认失败**。
- [ ] **Step 4: 实现** 四个解析函数与 `load`。解析只依赖 libtest 的 pretty 输出，遇到无法识别的 `test ` 行报错而不是忽略。
- [ ] **Step 5: 运行确认通过并提交** `feat(xtask): parse libtest list, run output and skipped.tsv`。

### Task 5: parity 门禁评估与 `xtask parity`

**Files:**
- Create: `xtask/src/parity/gate.rs`
- Modify: `xtask/src/main.rs`（子命令 `parity`）、`xtask/src/parity/mod.rs`
- Test: `tests/test_suite/suite/xtask/parity.rs`

**Interfaces:**
- Consumes: Task 1 至 4。
- Produces:
  - `gate::Profile { Rc, Cutover }`。
  - `gate::Finding { pub rule: Rule, pub row: Option<String>, pub detail: String }`，`gate::Rule { R1UnknownStatus, R2NotAccepted, R3EvidenceMissing, R3TestNotPassed, R4ReasonMissing, R5Orphan, R6Stale, R7CredentialsNotReady, R8Ratchet, R9Counts }`。
  - `gate::Report { pub findings: Vec<Finding>, pub accepted: usize, pub not_applicable: usize, pub open: Vec<String>, pub coarse_rows: Vec<String>, pub exemptions_used: Vec<String> }`。
  - `gate::evaluate(inv: &[Row], ledger: &Ledger, run: &Run, profile: Profile, as_of: jiff::Timestamp) -> Report`。
  - CLI：`xtask parity --profile rc|cutover --design <path> --ledger <path> --list <file> --run <file> --skipped <file> [--canary-dir <dir>] [--out <file>]`，退出码 0 通过、1 有 finding、2 用法错误。

规则（每条一个 `Rule`）：R1 每个设计行（含 §11 场景行）要么有设计状态要么有 `item_status`。R2 `cutover` 下状态只能是 `已验收` 或 `不适用`，`rc` 下其余状态只报告、被有效豁免覆盖的不算 finding。R3 `已验收` 行至少一条 evidence，每个 test id 必须在 `listed` 中且 `outcomes` 为 `Ok`、不在 `skipped` 中，`Bench`、`Drill`、`Rehearsal` 的产物须存在且其 `tip_sha` 等于当前。R4 `不适用` 必须带非空理由。R5 evidence 引用的行必须存在。R6 `canary_72h` 与 `async_7d` 的 evidence 要求 `--canary-dir` 下最近一次含该 test id 为 `ok` 的运行不超过 72 小时与 7 天，目录缺省时记为"发布前现跑"并要求本次 `run` 通过（OD-9）。R7 A.1 行 `已验收` 要求"凭证就绪"为是，且（P5 交付后）`provider_ledger.toml` 对应行为 `implemented`。R9 计数核对 215、908、49 与基线提交 `a713ed6bab`。

- [ ] **Step 1: 写失败测试**：`parity::accepted_row_without_evidence_fails`、`parity::accepted_row_with_unlisted_test_id_fails`、`parity::accepted_row_whose_test_is_missing_from_the_list_fails`、`parity::accepted_row_whose_test_is_in_skipped_fails_even_when_outcome_is_ok`、`parity::not_applicable_without_reason_fails`、`parity::cutover_rejects_an_in_progress_row_and_rc_reports_it`、`parity::stale_canary_evidence_fails_at_73_hours_and_passes_at_71`、`parity::a1_accepted_row_with_credentials_not_ready_fails`、`parity::s11_rows_need_evidence_like_any_other_row`、`parity::report_lists_coarse_selector_rows`、`parity::empty_ledger_on_the_real_design_reports_every_row_open`（真实设计文件，期望 `accepted` 为设计中当前"已验收"行数且 `cutover` 退出码为 1）。
- [ ] **Step 2: 运行确认失败**。
- [ ] **Step 3: 实现** `evaluate` 与 CLI（解析函数只调用 Task 1 至 4，不重复解析）。报告以 JSON 写 `--out`，同时向 stdout 打印 `rule row detail` 行。
- [ ] **Step 4: 运行确认通过**。
- [ ] **Step 5: 提交** `feat(xtask): add xtask parity with rc and cutover profiles`。

### Task 6: 棘轮、豁免与 waiver 流程

**Files:**
- Create: `xtask/src/parity/ratchet.rs`
- Modify: `xtask/src/parity/{gate.rs, mod.rs}`、`xtask/src/main.rs`（`--against <rev>`、`--exemptions`、`--waivers`）
- Test: `tests/test_suite/suite/xtask/parity.rs`

**Interfaces:**
- Consumes: Task 3 的 `Exemption`、`Waiver`，Task 5 的 `gate::evaluate`。
- Produces: `ratchet::load_at(root: &Path, rev: &str, rel: &str) -> Result<String, XtaskError>`（经 `git show <rev>:<rel>`，沿用 `xtask::repo` 的 git 调用方式）；`ratchet::compare(base: &Ledger, head: &Ledger, base_design_rows: &[Row], head_design_rows: &[Row], waivers: &[Waiver]) -> Vec<Finding>`（`Rule::R8Ratchet`）。

规则：相对基准版本，任何在基准中为 `已验收` 的行，若在当前版本 evidence 的 test id 集合缩小、或状态变为 `不适用`、或被移出设计，必须有一条 `waiver` 且 `anchor` 指向存在的设计条目，`approver != proposer`；`不适用` 转换要求 `approver` 在 waiver 里显式出现。`waivers.toml` 不能删除条目（棘轮同样适用于它）。

- [ ] **Step 1: 写失败测试**（在 `dist/test_suite/` 下用真实 `git init` 的临时仓库提交两版台账）：`parity::shrunk_evidence_against_base_revision_fails`、`parity::accepted_to_not_applicable_without_approved_waiver_fails`、`parity::waiver_with_equal_proposer_and_approver_is_rejected`、`parity::waiver_anchor_must_exist_in_the_design`、`parity::removed_waiver_entry_fails`、`parity::exemption_is_honoured_in_rc_and_refused_in_cutover`、`parity::added_evidence_never_fails_the_ratchet`。
- [ ] **Step 2: 运行确认失败**。
- [ ] **Step 3: 实现** `load_at` 与 `compare`，把 R8 接入 `gate::evaluate` 的可选参数。
- [ ] **Step 4: 运行确认通过**。
- [ ] **Step 5: 提交** `feat(xtask): add the parity ratchet and the exemption and waiver records`。

### Task 7: `live::skip_opportunistic` 与测试源码守卫

**Files:**
- Create: `xtask/src/strict_scan.rs`
- Modify: `tests/test_suite/src/live.rs`、`xtask/src/main.rs`（`strict-scan`）、`xtask/src/lib.rs`
- Test: `tests/test_suite/suite/xtask/strict_scan.rs`（新建并登记）、`tests/test_suite/suite/harness.rs`（追加一条）

**Interfaces:**
- Produces:
  - `live::skip_opportunistic(test: &str, skip_log: &Path) -> Result<(), SupportError>`（**新增**，写 `<test>\tmissing: no opportunistic sample (adr_010 §2)`，不分模式。第一步用 codegraph 核对 P3 Task 35 是否已落地同义函数，若已有则复用并删除本函数）。
  - `strict_scan::Violation { pub path: PathBuf, pub line: usize, pub rule: ScanRule }`，`ScanRule { IgnoreAttribute, DirectTestEnvRead, DirectSkipLogWrite }`，`strict_scan::scan(root: &Path) -> Result<Vec<Violation>, XtaskError>`。规则：`tests/test_suite` 与 `xtask` 的 `.rs` 中出现 `#[ignore` 即违规。`LITELLM_TEST_` 开头的环境变量字面量经 `std::env::var` 读取只允许出现在 `src/live.rs`、`src/env.rs`、`src/sdk.rs`（SDK 经 `missing_dependencies` 再 `evaluate`），其他位置须改走 `live::require`。字面量 `skipped.tsv` 只允许出现在 `live.rs`（经 `evaluate` 与 `skip_log()` 写入是合法路径，直接打开该文件写入是违规）。

- [ ] **Step 1: 写失败测试**：`strict_scan::ignore_attribute_is_rejected`、`strict_scan::direct_reads_of_test_env_outside_live_are_rejected`、`strict_scan::the_real_repository_has_zero_violations`（对真实仓库，若有命中，本任务逐处改为 `live::require` 或在该处写明不可改的理由并加入允许清单，清单文件在 `strict_scan.rs` 内以常量给出并逐项注明理由）、`harness::skip_opportunistic_writes_the_fixed_reason_in_every_mode`。
- [ ] **Step 2: 运行确认失败**。
- [ ] **Step 3: 实现** `skip_opportunistic` 与 `scan`（逐行文本扫描，不解析 Rust 语法，行内注释中的命中同样违规以防藏匿）。
- [ ] **Step 4: 运行确认通过**。
- [ ] **Step 5: 提交** `feat(xtask): add strict scan guards and the opportunistic skip helper`。

### Task 8: `xtask release-gate` 编排与严格运行

**Files:**
- Create: `xtask/src/release.rs`
- Modify: `xtask/src/main.rs`、`xtask/src/lib.rs`
- Test: `tests/test_suite/suite/xtask/release.rs`（新建并登记）

**Interfaces:**
- Consumes: Task 4、5、7，P0 至 P3 已有的 `zero-python`、`deps`、`sqlx-prepare --check`、`replay-scan`。
- Produces:
  - `release::Stage { Preconditions, Static, Build, StrictRun, Parity, StrictScan, Coverage, ReplayGate, BenchVerdicts, DrillRecords, ImageScan, Report }`。
  - `release::StageResult { pub stage: Stage, pub ok: bool, pub detail: String }`。
  - `release::plan(profile: Profile) -> Vec<Stage>`、`release::check_test_args(args: &[String]) -> Result<(), XtaskError>`（拒绝 `--skip`、`--exact`、过滤串、`--ignored`、`--include-ignored`）、`release::check_skipped(run: &Run, allowed_reason: &str) -> Vec<Finding>`。
  - CLI：`xtask release-gate --profile rc|cutover --out dist/release [--images <dir>...] [--canary-dir <dir>]`，各阶段失败不中断，全部执行后汇总，任一失败退出码 1。

阶段顺序固定：Preconditions（工作树干净、`LITELLM_TEST_MODE` 由编排器自己对子进程设为 `release`、取 tip SHA）、Static（`cargo fmt --all -- --check`、`cargo clippy --profile release-fast --workspace --all-targets -- -D warnings`、`xtask sqlx-prepare --check`、`xtask zero-python`、`xtask deps`、`xtask replay-scan`，`deps` 单独运行）、Build（`cargo build --profile release-fast --all-features`）、StrictRun（先 `--list`，再**一次**不带过滤的运行，输出落 `dist/release/{list,run}.txt`，复制 `dist/test_suite/skipped.tsv`）、其余阶段读各自产物。

- [ ] **Step 1: 写失败测试**：`release::extra_libtest_arguments_are_refused`、`release::two_test_invocations_are_refused`（编排器对第二次调用报错，测试用 `plan` 的结果断言只有一个 `StrictRun`）、`release::skipped_rows_other_than_the_opportunistic_reason_fail`、`release::an_ok_run_with_a_skipped_row_for_the_same_test_still_fails_parity`、`release::replay_scan_runs_in_every_profile`、`release::stages_run_in_the_documented_order`、`release::mode_variable_is_forced_to_release_for_children`。
- [ ] **Step 2: 运行确认失败**。
- [ ] **Step 3: 实现** `plan`、`check_test_args`、`check_skipped` 与命令执行（`std::process::Command`，不经 shell）。
- [ ] **Step 4: 运行确认通过**。
- [ ] **Step 5: 提交** `feat(xtask): add the release gate orchestrator with a single strict test run`。

### Task 9: 发布报告

**Files:**
- Modify: `xtask/src/release.rs`、`xtask/src/main.rs`（`release-report`）
- Test: `tests/test_suite/suite/xtask/release.rs`

**Interfaces:**
- Produces: `release::Report { pub tip_sha: String, pub profile: Profile, pub image_digests: Vec<String>, pub config_sha256: Vec<(String, String)>, pub sdk_locks: Vec<(String, String)>, pub catalog_sha256: String, pub stages: Vec<StageResult>, pub totals: Totals, pub skipped: Vec<SkipRow>, pub exemptions: Vec<String>, pub waivers: Vec<String>, pub n_min: Option<u64>, pub replay_samples: Option<u64> }`，`release::write_report(report: &Report, dir: &Path) -> Result<(), XtaskError>`（写 `report.json` 与 `report.md`）。字段对应设计 §11 的"tip SHA、镜像摘要、配置版本、SDK 锁定版本、模型目录版本与每项实际执行结果"。SDK 锁定版本取自 `tests/test_suite/sdk/package-lock.json` 的包名与版本，目录版本取 `crates/infra-catalog/data/model_prices_and_context_window.json`（`xtask/src/main.rs` 的 `CATALOG_TARGET`）的 sha256，xtask 不依赖 test-suite。

- [ ] **Step 1: 写失败测试**：`release::artifacts_from_different_tips_are_refused`（各阶段产物自带 `tip_sha`，不一致即拒绝）、`release::dirty_tree_is_refused_in_cutover_profile`、`release::report_carries_every_field_the_design_names`、`release::sdk_lock_versions_come_from_the_lock_file`、`release::report_never_contains_a_database_url_or_secret_pattern`（对输出文本跑 `xtask::replay::scan_bytes`）。
- [ ] **Step 2: 运行确认失败**。
- [ ] **Step 3: 实现** `Report` 与 `write_report`，报告 Markdown 末尾列出豁免与 waiver 的 `approver`。
- [ ] **Step 4: 运行确认通过**。
- [ ] **Step 5: 提交** `feat(xtask): add the release report`。

### Task 10: 覆盖率门禁

**Files:**
- Create: `xtask/src/coverage_gate.rs`、`docs/parity/coverage_exceptions.toml`、`tests/test_suite/fixtures/xtask/llvm_cov_summary.json`（真实 `cargo llvm-cov --json --summary-only` 输出，`SOURCE.md` 记录）
- Modify: `xtask/src/main.rs`、`xtask/src/lib.rs`
- Test: `tests/test_suite/suite/xtask/coverage_gate.rs`（新建并登记）

**Interfaces:**
- Produces: `coverage_gate::Thresholds`（设计 §11：`litellm-domain` 100%、`app::admission`、`app::billing`、`app::router` 100%、`litellm-app` 其余 90%）；`coverage_gate::check(summary: &serde_json::Value, thresholds: &Thresholds, exceptions: &[Exception]) -> Vec<Finding>`；`Exception { pub path: String, pub lines: Vec<u32>, pub reason: String }`（P2 E-T25-1 已接受的 9 行例外是首批来源，逐条抄入并引用该裁定）。CLI：`xtask coverage-gate --summary <json> [--exceptions <toml>]`。

- [ ] **Step 1: 生成夹具**：对 `litellm-domain` 与 `litellm-app` 真实运行 `cargo llvm-cov --profile release-fast --test test_suite --json --summary-only`（一次），保存输出与 `SOURCE.md`。
- [ ] **Step 2: 写失败测试**：`coverage_gate::domain_below_100_fails`、`coverage_gate::admission_billing_router_modules_must_be_100`、`coverage_gate::other_app_modules_need_90`、`coverage_gate::listed_exception_lines_are_subtracted_and_unlisted_ones_are_not`、`coverage_gate::exception_without_reason_is_rejected`。
- [ ] **Step 3: 运行确认失败，实现，运行确认通过**。
- [ ] **Step 4: 提交** `feat(xtask): add the coverage gate from design section 11`。

### Task 11: CI 作业说明（平台无关）

**Files:**
- Create: `docs/release/ci-jobs.md`
- Test: 无（文档任务，评审按下列条目核对）

- [ ] **Step 1: 写文档**，包含四个作业的定义，每个只写调用的命令与前置环境：`strict-release`（`LITELLM_TEST_MODE=release` 经 `xtask release-gate --profile cutover`，Linux x86_64，PG、Redis 与全部 live 变量）、`record`（`LITELLM_TEST_MODE=record`，同样严格，产物是回放样本，不是门禁作业）、`nightly-canary`（每晚跑全部 live 用例，结果目录供 `--canary-dir`，72 小时与 7 天的有效期含义）、`pre-commit`（`xtask zero-python --staged`、`xtask strict-scan`）。写明 `record` 与 `release` 的区别：前者运行 live 并保存出站请求与原始上游响应，后者读回放。写明"不得为让作业变绿而给 `release-gate` 加参数"。
- [ ] **Step 2: 若 OD-3 已选 B**，追加平台配置文件，并在文档注明文件位置。未选则本步跳过，文档开头注明"平台待用户指定（OD-3）"。
- [ ] **Step 3: 提交** `docs(release): describe the strict release, record and canary jobs`。

---

## Part B：压测与性能（adr_007 G1 至 G9）

### Task 12: 把 `Calibration`、`Attestation`、`ENVELOPE` 迁到 `xtask::gates`

**Files:**
- Create: `xtask/src/gates/{mod.rs, calibration.rs}`
- Modify: `tests/test_suite/bin/bench_hot_account.rs`（删除私有的 `Primitive`、`Calibration`、`Host`、`NetworkFacts`、`GatewayFacts`、`PgBouncerFacts`、`PostgresFacts`、`RedisFacts`、`Attestation`、`ENVELOPE` 及其 impl，改用 `xtask::gates::calibration`）、`xtask/src/lib.rs`
- Test: `tests/test_suite/suite/bench.rs`（既有，两条用例作回归锁）、`tests/test_suite/suite/xtask/gates.rs`（新建并登记）

**Interfaces:**
- Produces: `gates::calibration::{Primitive, Calibration, ENVELOPE, Attestation}` 与原先完全相同的 `serde` 形态（`R`、`r`、`p`、`C`，`deny_unknown_fields`），`Calibration::{load, within_envelope, h_adm_ms, h_set_ms, theta_max_rps}`、`Attestation::load`，全部 `pub`。这是纯迁移，行为与报告字段不变。

- [ ] **Step 1: 写失败测试**：`gates::calibration_round_trips_the_bench_smoke_file`（用 `bench.rs` 的 `ENVELOPE` 文本）、`gates::theta_max_at_the_envelope_is_200_rps`、`gates::incomplete_attestation_is_rejected`。
- [ ] **Step 2: 运行确认失败**，过滤 `xtask::gates`。
- [ ] **Step 3: 实现** 迁移，`bench_hot_account.rs` 改为 `use xtask::gates::calibration::{...}`，不留重复定义。
- [ ] **Step 4: 回归**：`cargo test --profile release-fast --test test_suite bench::`，期望 `hot_account_driver_smoke` 与 `incomplete_attestation_is_rejected` 仍通过（报告里 `theta_max_rps` 仍为 200）。
- [ ] **Step 5: 提交** `refactor(xtask): share the adr_007 calibration and attestation types with the drivers`。

### Task 13: G1 至 G9 的门槛公式

**Files:**
- Create: `xtask/src/gates/ceilings.rs`
- Test: `tests/test_suite/suite/xtask/gates.rs`

**Interfaces:**
- Produces: `ceilings::Quantile { P50, P99 }`；`ceilings::Shape { CallNonStream, CallStream, AsyncJobCreate, ResourceCreate, BackgroundCreate, PollOrResourceGet }`；`g1_ceiling_ms(shape, q, c: &Calibration) -> f64`（`P_q` 为 1.0 与 5.0 ms）；`g2_ceiling_ms(q, c) -> f64`（`P'_q` 为 0.8 与 4.0）；`g3_bounds_ms(shape, c) -> (f64, f64)`（`Ceil_call,50 + 2·(H_adm+H_set)` 与 `Ceil_call,99 + 8·(H_adm+H_set)`，**H 一律取 p50**，仅 `CallNonStream` 与 `CallStream`）；`g4_ceiling_ms(q, c) -> f64`（`10p + C + T_q`，`T` 为 0.3 与 1.0）；`g5_model_per_minute(c) -> f64`（`60·64/(L_poll + 2p + C)`，`L_poll` 为 100 ms，只作对照）；常量 `G5_MIN_PER_INSTANCE_MINUTE = 12_000`、`G6A_P50_MS = 50.0`、`G6A_P99_MS = 150.0`、`G6B_MIN_EVENTS_PER_S = 40_000`、`G6C_P50_MS = 250.0`、`G6C_P99_MS = 1_000.0`、`G7_MAX_RSS_BYTES = 150_000_000`、`G8_MAX_STARTUP_S = 2.0`、`G9_MAX_AGE_S = 600`。

- [ ] **Step 1: 写失败测试**（期望值是 adr_007 §6 在 envelope 处的核对值）：`gates::g1_ceilings_at_the_envelope_match_adr_007`（非流式 11.8/36.2，流式 11.55/35.4，AsyncJob 创建 11.0/33.8，Resource 创建 6.7/21.4，后台创建 5.75/19.0，轮询与 GET 1.95/8.0）、`gates::g2_ceiling_at_the_envelope_is_7_45_and_23_2`、`gates::g3_bounds_at_the_envelope_are_21_8_and_76_2_for_non_stream`、`gates::g3_q99_bound_uses_h_at_p50`（把 `p99` 的 `p` 与 `C` 调大、`p50` 不变，Q99 上限的 H 项不变）、`gates::g4_ceiling_at_the_envelope_is_5_8_and_17_0`、`gates::g5_model_is_about_37_500_per_minute_at_the_envelope`、`gates::faster_environment_tightens_every_ceiling`。
- [ ] **Step 2: 运行确认失败，实现，运行确认通过**。
- [ ] **Step 3: 提交** `feat(xtask): add the adr_007 gate formulas`。

### Task 14: 合成租户数据集与 `bench_seed`

**Files:**
- Create: `tests/test_suite/src/bench_dataset.rs`、`tests/test_suite/bin/bench_seed.rs`
- Modify: `tests/test_suite/bin/bench_hot_account.rs`（把 `Dataset`、`Org`、`Team`、`Key`、`seed_tenants` 与规模常量 `ORGS`、`TEAMS_PER_ORG`、`KEYS_PER_TEAM`、`KEY_BUDGET_EVERY`、`MODEL_GROUPS`、`DEPLOYMENTS_PER_GROUP` 迁到 `bench_dataset`）、`tests/test_suite/Cargo.toml`（`[[bin]] bench_seed`）、`tests/test_suite/src/lib.rs`
- Test: `tests/test_suite/suite/bench.rs`

**Interfaces:**
- Produces: `bench_dataset::{Dataset, build(seed: u64) -> Dataset, seed_tenants(pool: &PgPool, data: &Dataset) -> Result<(), SupportError>}`（形态沿用 `bench_hot_account.rs` 现有定义，1000 组织、每组织 5 团队、每团队 4 key，共 20,000 key）。`bench_seed --db-url <url> --keys-out <dir>`：目标库名必须匹配 `litellm_bench_[a-z0-9_]+`（复用 `xtask::bench_outbox::check_target` 的 `TargetPolicy`，第一步核对其真实枚举），库必须是空库，写入数据集并把热点组织 key 与按 Zipf s = 1.0 加权的背景 key 清单写到 `--keys-out`（给 k6 的 `HOT_API_KEYS`、`BACKGROUND_API_KEYS`）。

- [ ] **Step 1: 写失败测试**：`bench::seeder_refuses_a_database_that_already_has_organizations`、`bench::seeder_refuses_non_bench_database_names`（`litellm_rust_test`、`litellm_rust_*`、生产样式名）、`bench::background_key_list_is_zipf_weighted_with_s_1`（最热组织 key 数与第 k 名之比近似 k）、`bench::report_never_contains_a_database_url`、`bench::hot_account_driver_smoke`（回归锁，迁移后仍通过）。
- [ ] **Step 2: 运行确认失败，实现迁移与 `bench_seed`，运行确认通过**（过滤 `bench::`）。
- [ ] **Step 3: 提交** `refactor(test-suite): share the adr_007 tenant dataset and add the bench seeder`。

### Task 15: 目的地 mock 与 realtime mock 的覆盖核对

**Files:**
- Modify: `xtask/src/bench_upstream.rs`（仅当缺口存在）
- Test: `tests/test_suite/suite/bench_g3.rs`

- [ ] **Step 1: 核对** adr_007 §4 要求的 mock 行为：非流式 50 ms 加 128 输出 token（已有）、流式 30 ms 首事件加 31 个 5 ms 间隔（已有）、后台 Responses 32 事件每 10 ms、文件上传 20 ms、batch submit 50 ms、batch poll 100 ms 保持 `in_progress`、realtime 每回合 `response.create` 后 2 s 返回 `response.done` 带 usage、webhook 目的地 5 ms 返回 200。逐项对照 `bench_upstream::serve` 的实际行为，缺口写成清单。
- [ ] **Step 2: 对每个缺口写失败测试**（沿用 `bench_g3::bench_upstream_matches_adr_007_shape` 的风格，每个行为一个 `bench_g3::bench_upstream_<behavior>` 用例），确认失败。
- [ ] **Step 3: 实现缺口**，保持 mock 只用于基准、永不作为功能测试的 provider（P3 P-17），`serve` 的签名不变。
- [ ] **Step 4: 运行确认通过并提交** `feat(xtask): complete the adr_007 mock upstream behaviors`。若 Step 1 核对无缺口则本任务只提交一条核对记录到任务报告，不产生提交。

### Task 16: G1 混合场景 k6 脚本与按形态的分位数

**Files:**
- Create: `xtask/bench/mixed.js`
- Modify: `xtask/src/k6_quantiles.rs`（新增 `compute_shapes`，保持 `compute` 与 `G3Quantiles` 不变）、`xtask/src/main.rs`（`k6-quantiles --shapes`）
- Test: `tests/test_suite/suite/bench_g3.rs`

**Interfaces:**
- Produces: `k6_quantiles::compute_shapes(raw: impl BufRead) -> Result<ShapeQuantiles, XtaskError>`；`ShapeQuantiles { pub per_shape: BTreeMap<String, SeriesQuantiles> }`，键为 `call_nonstream`、`call_stream`、`bg_create`、`bg_poll`、`resource_get`、`resource_create`、`asyncjob_create`。过滤口径沿用 adr_035：只取 `scenario=sample`，预热丢弃，失败与超时按 `FAILURE_MS` 的无穷大计入，nearest-rank。
- `mixed.js` 场景：全部 `constant-arrival-rate`，每网关实例 1,000 req/s，占比 38 / 42 / 4 / 4 / 8.5 / 3 / 0.5（adr_007 §4），计费请求 5% 打热点组织、95% 按 Zipf 分给其余 999 个组织，另有每实例 200 个 realtime WebSocket 会话（20% 在热点组织，每回合 `response.done` 后思考 3 s）。120 s 预热加 600 s 采样。环境变量沿用 `GATEWAY_URL`、`DIRECT_URL`、`HOT_API_KEYS`、`BACKGROUND_API_KEYS`、`GATEWAY_INSTANCES`、`SUMMARY_OUT`。

- [ ] **Step 1: 写失败测试**：`bench_g3::k6_shape_quantiles_keep_only_the_sampling_window`、`bench_g3::k6_shape_quantiles_count_failures_as_infinite`、`bench_g3::k6_shape_quantiles_refuse_a_run_without_sample_points`（风格与既有 `k6_quantiles_*` 用例一致，输入由 `k6_point` 辅助构造）。
- [ ] **Step 2: 运行确认失败，实现 `compute_shapes`，运行确认通过**。
- [ ] **Step 3: 写 `mixed.js`**，并在 `k6 inspect xtask/bench/mixed.js` 下检查脚本可解析（k6 缺失时记录跳过原因，按 `live::require` 登记，不得静默）。
- [ ] **Step 4: 提交** `feat(xtask): add the adr_007 mixed scenario script and per-shape quantiles`。

### Task 17: §10 条件项的单独计量

**Files:**
- Create: `xtask/bench/conditional.js`
- Test: 无自动化断言（计量输出，不判定）；`tests/test_suite/suite/bench_g3.rs` 加一条脚本可解析的检查

设计 §10 末句要求"每个条件项都必须在压测中单独计量"，adr_007 §1 同样说"不属于这些门槛但各自单独测量"。条件项清单：认证回源、EndUser 策略、Responses 历史展开、托管资源引用解析、多模态取图、限流补偿、冷却探测权、精确输入计数、前置附属 dispatch、rebound、L2 精确缓存、长流租约续约、post guardrail、每次 retry 与 fallback、embeddings fan-out、请求日志入队。

- [ ] **Step 1: 写 `conditional.js`**：每个条件项一个独立的 k6 场景，名称 `cond_<item>`，各自 `constant-arrival-rate`，输出 `conditional.json`，只含分位数与错误率，不带门槛判定。
- [ ] **Step 2: 在 `docs/bench/p12-gates-template.md`（Task 22 创建）追加"条件项"表**，每项一行：往返预算（取自 §10 表）、测得 p50 与 p99、错误率。未实现的条件路径（依赖 P9 至 P11 的项）在表里写"所属阶段未交付"，不空着。
- [ ] **Step 3: 提交** `feat(xtask): add the single-measurement scenarios for the section 10 conditional rows`。

### Task 18: span 分位数（G4、G6a、G6c）

**Files:**
- Create: `xtask/src/span_quantiles.rs`
- Modify: `xtask/src/main.rs`、`xtask/src/lib.rs`
- Test: `tests/test_suite/suite/xtask/gates.rs`

**Interfaces:**
- Produces: `span_quantiles::compute(spans: impl BufRead, span_name: &str) -> Result<SpanQuantiles, XtaskError>`，`SpanQuantiles { pub count: u64, pub p50_ms: f64, pub p99_ms: f64 }`，输入为 OTel Collector file exporter 的 JSON Lines，按 span 名过滤，持续时间取 `endTimeUnixNano - startTimeUnixNano`，nearest-rank，**不用 Prometheus 直方图**（adr_007 §5）。CLI：`xtask span-quantiles --file <jsonl> --span billing.session_turn_txn|outbox.sequencer_batch`。

- [ ] **Step 1: 核对** P4 与 P8 落地的 span 名与属性：`billing.session_turn_txn`、`outbox.sequencer_batch`（P8 D31）。不存在的在任务报告里登记给所属阶段，并让 CLI 对未知 span 名报错而不是返回零。
- [ ] **Step 2: 写失败测试**：`gates::span_quantiles_use_nearest_rank_over_raw_durations`、`gates::span_quantiles_fail_on_an_absent_span_name`、`gates::span_quantiles_ignore_other_spans`。输入文件按 OTel file exporter 的真实 JSONL 形态写成最小样例，文件头注明字段取自 OTLP 规范、不冒充真实运行。
- [ ] **Step 3: 运行确认失败，实现，运行确认通过**。
- [ ] **Step 4: 提交** `feat(xtask): add the span quantile tool for g4 and g6`。

### Task 19: G5 与 G9 的 SQL 检查驱动

**Files:**
- Create: `tests/test_suite/bin/bench_sql_checks.rs`
- Modify: `tests/test_suite/Cargo.toml`（`[[bin]] bench_sql_checks`）
- Test: `tests/test_suite/suite/bench.rs`

**Interfaces:**
- Produces: `bench_sql_checks seed-async-jobs --db-url <url> --count 100000`（按 adr_007 G5 在所有组织间均分，目标库规则同 Task 14）、`bench_sql_checks async-minute-buckets --db-url <url> --from <ts> --to <ts>`（输出每分钟被领取且推进事务已提交的作业数，取窗口内最小值，与 `G5_MIN_PER_INSTANCE_MINUTE` 比较由 Task 21 做）、`bench_sql_checks backlog --db-url <url>`（输出 `uncertain` 数与"非终态且 `created_at` 早于 `clock_timestamp() - interval '10 minutes'`"的数，非终态指 `state IN ('reserved','dispatched','async_pending')`）。输出为 TOML。

- [ ] **Step 1: 核对** P4 落地的 `async_jobs` 表与领取推进的列名（codegraph 核对，本任务起草时该表尚不存在于 `scripts/schema.sql`）。缺失则任务阻塞并回报控制方。
- [ ] **Step 2: 写失败测试**（真实 PG）：`bench::backlog_check_counts_uncertain_and_old_non_terminal_rows`（造 3 个 reserved 其中 1 个超 10 分钟、2 个 uncertain，期望 `uncertain = 2`、`old_non_terminal = 1`）、`bench::seed_async_jobs_refuses_non_bench_databases`、`bench::minute_buckets_report_the_smallest_bucket`。
- [ ] **Step 3: 运行确认失败，实现，运行确认通过**（需 `cargo build -p litellm-test-suite --bins` 一次）。
- [ ] **Step 4: 提交** `feat(test-suite): add the g5 and g9 sql check driver`。

### Task 20: G7 内存采样与 G8 启动探针

**Files:**
- Create: `xtask/src/host_probe.rs`
- Modify: `xtask/src/main.rs`、`xtask/src/lib.rs`
- Test: `tests/test_suite/suite/xtask/gates.rs`

**Interfaces:**
- Produces: `host_probe::rss_samples(pid: u32, settle: Duration, window: Duration, every: Duration) -> Result<RssReport, XtaskError>`（读 `/proc/<pid>/status` 的 `VmRSS`，非 Linux 报错，adr_007 G7：稳定 60 s 后每秒采样 300 s，取最大值）；`host_probe::startup_runs(bin: &Path, args: &[String], ready_url: &str, runs: u32) -> Result<StartupReport, XtaskError>`（adr_007 G8：`exec` 前记录时刻，每 10 ms 轮询 `/health/ready`，到首个 200 的时间，20 次冷启动取最大值）。CLI：`xtask rss-sampler --pid <n>`、`xtask startup-probe --bin <path> --config <file> --ready-url <url> --runs 20`。

- [ ] **Step 1: 写失败测试**：`gates::rss_sampler_reads_vmrss_of_a_real_child_process`（Linux 下起一个真实子进程，其他平台按 `live::require` 记 skip，不得静默）、`gates::rss_sampler_refuses_a_missing_pid`、`gates::startup_probe_times_a_real_http_server_to_first_200`（用 `fake_ollama` 之外的最小真实回环 HTTP 服务，报告含最大值）。
- [ ] **Step 2: 运行确认失败，实现，运行确认通过**。
- [ ] **Step 3: 提交** `feat(xtask): add the g7 rss sampler and the g8 startup probe`。

### Task 21: `xtask bench-verdict`

**Files:**
- Create: `xtask/src/gates/verdict.rs`
- Modify: `xtask/src/gates/mod.rs`、`xtask/src/main.rs`
- Test: `tests/test_suite/suite/xtask/gates.rs`

**Interfaces:**
- Consumes: Task 12、13、16、18、19、20 的输出，既有 `ttfb-probe` 报告与 `bench_hot_account` 的 `report.toml`。
- Produces: `verdict::Environment { Conforming, NonConforming }`；`verdict::GateResult { pub gate: String, pub environment: Environment, pub runs: Vec<RunResult>, pub conclusion: Conclusion }`，`Conclusion { Pass, Fail, NoVerdict }`；`verdict::evaluate(inputs: &VerdictInputs) -> Verdict`；输出 `verdict.toml`（含 `tip_sha`、`k6_version`、校准前后值与实际使用值、归属 `attestation`）。CLI：`xtask bench-verdict --dir docs/bench/results/<date> --out <file>`。规则：校准值超出 `ENVELOPE` 或 attestation 不完整则整次 `NonConforming`，结论 `NoVerdict`，**不得事后宣布无效**（环境合规后才算数）；每个门禁三次全新状态运行必须全部通过；失败或超时计为无穷延迟，错误率须不高于 0.01%，任何 `dropped_iterations` 使该次失败；G3 另报告 `Θ_hot` 与效率，效率小于 0.7 的失败标"先修实现"，大于等于 0.7 的失败标"触发 §15 分片评审，停止"，两种都不是通过。

- [ ] **Step 1: 写失败测试**：`gates::outside_envelope_yields_no_verdict`、`gates::one_failing_run_of_three_fails_the_gate`、`gates::dropped_iterations_fail_the_run`、`gates::g3_failure_with_efficiency_below_0_7_says_fix_the_implementation`、`gates::g3_failure_with_efficiency_at_or_above_0_7_says_sharding_review`、`gates::g6_requires_all_three_of_a_b_c`、`gates::verdict_records_tip_sha_and_tool_versions`。
- [ ] **Step 2: 运行确认失败，实现，运行确认通过**。
- [ ] **Step 3: 提交** `feat(xtask): add the adr_007 benchmark verdict tool`。

### Task 22: 结果目录、模板与回归对比

**Files:**
- Create: `xtask/src/gates/compare.rs`、`docs/bench/p12-gates-template.md`
- Modify: `xtask/src/main.rs`（`bench-compare`）
- Test: `tests/test_suite/suite/xtask/gates.rs`

**Interfaces:**
- Produces: 结果布局 `docs/bench/results/<yyyy-mm-dd>/{verdict.toml, attestation.toml, calibration/, raw/}`（原始样本随结果保存，adr_007 §5）。`compare::diff(base: &Verdict, head: &Verdict) -> Vec<Delta>`，`Delta { pub gate: String, pub metric: String, pub base: f64, pub head: f64, pub margin_shrink: f64 }`。CLI：`xtask bench-compare --base <verdict.toml> --head <verdict.toml> [--warn-margin-shrink 0.2]`，对比只提示，门禁以 Task 21 为准，`--warn-margin-shrink` 的 0.2 是本计划取值，不是设计数值。模板按 `docs/bench/2026-p3-g3-k6.md` 的结构扩展到 G1 至 G9，含环境记录、校准表、上限表、三次运行表、条件项表、结论。

- [ ] **Step 1: 写失败测试**：`gates::compare_reports_margin_shrink_per_metric`、`gates::compare_never_changes_a_gate_conclusion`、`gates::compare_refuses_verdicts_from_different_environments`（环境记录不同的两次不可比）。
- [ ] **Step 2: 运行确认失败，实现，运行确认通过**，写模板。
- [ ] **Step 3: 提交** `feat(xtask): add the benchmark result layout, template and comparison`。

### Task 23: [运行] P2 的 G3 吞吐正式测量

**Files:**
- Create: `docs/bench/2026-p2-g3-hot-account.md`、`docs/bench/results/<date>/…`

前置：U2 基准环境。P2 的 `bench_hot_account` 与 adr_022 把吞吐部分（150 req/s 完成率与错误率、`Θ_hot`、效率）留作 P2 退出前提，用户 2026-11-01 与 11-02 的决定是此前只做 `non_conforming` 冒烟。

- [ ] **Step 1**：按 P2 计划 Task 9 Step 6 的流程运行，三次全新状态，`--environment-attestation` 与 `--calibration` 来自 U2 的真实测量，输出与原始样本入 `docs/bench/results/<date>/`。
- [ ] **Step 2**：`xtask bench-verdict` 得 G3 吞吐结论。通过则写 `docs/bench/2026-p2-g3-hot-account.md`。失败按 adr_007 §7：效率小于 0.7 先修实现，大于等于 0.7 停止并向用户发起 §15 账户分片评审，不得继续后续运行层任务。
- [ ] **Step 3**：环境未到位时本任务不执行，在欠账总表登记 U2 为阻塞项，并在发布报告中保持"G3 吞吐：未测量"。
- [ ] **Step 4: 提交** `docs(bench): record the formal g3 hot account measurement`（仅在有结果时）。

### Task 24: [运行] G1 至 G9 完整混合负载正式测量与 G3 延迟定稿

**Files:**
- Create: `docs/bench/results/<date>/…`、新 ADR（取代 `adr_035` 的"临时结论"一句）
- Modify: `docs/superpowers/plans/2026-11-01-rust-rewrite-roadmap.md`（P3 节"G3 正式测量"条目回写）

前置：U2，P4 至 P8 端点就绪（Background Responses、Resource、AsyncJob、realtime、outbox 排序器）。`adr_035` 规定 P3 的 G3 延迟结论是临时结论，须在 P4、P5 端点就绪后最迟切换前，以 adr_007 原文的完整混合负载重测并取代。

- [ ] **Step 1**：用 `bench_seed`、`mixed.js`、`bench_outbox`（总流入补足到 5,000 events/s，速率按 P3 Task 31 E-T31-3 的推导式）、`ttfb-probe`、`bench_sql_checks` 与 P8 的 G6 预填驱动，对 G1 至 G9 各跑三次全新状态。校准工具 `sockperf`、`memtier_benchmark`、`pgbench` 的原始输出入 `calibration/`。
- [ ] **Step 2**：`xtask bench-verdict` 与 `xtask bench-compare`（对 P3 的临时结论文件 `docs/bench/2026-p3-g3-k6.md` 的记录）。
- [ ] **Step 3**：写新 ADR 记录"G3 延迟两项以完整混合负载重测并取代 adr_035 的临时结论"及结论。失败按 adr_007 §7，不得改数、改方法或异步记账绕过。
- [ ] **Step 4**：环境未到位则不执行，发布报告保持"G1 至 G9：未测量"，阻塞 `cutover`。
- [ ] **Step 5: 提交** `docs(bench): record the formal adr_007 gate runs and finalize g3`（仅在有结果时）。

---

## Part C：离线回放（设计 §13 门禁 4，adr_010）

### Task 25: 批次 manifest 与 O2 对账公式

**Files:**
- Create: `xtask/src/replay_gate/{mod.rs, manifest.rs, o2.rs}`
- Modify: `xtask/src/lib.rs`
- Test: `tests/test_suite/suite/xtask/replay_gate.rs`（新建并登记）

**Interfaces:**
- Produces: `manifest::Manifest { pub batch_id: String, pub provider: String, pub window_start: jiff::Timestamp, pub window_end: jiff::Timestamp, pub gateway_tip_sha: String, pub price_version: String, pub credential_label: String, pub recorder: String, pub reviewer: String, pub discount_factor: f64, pub reconciliation: Option<Reconciliation>, pub waivers: Vec<WaiverRecord> }`，位置 `tests/test_suite/fixtures/replay/<provider>/batches/<batch_id>/manifest.toml`（`adr_036`），`manifest::load(path) -> Result<Manifest, XtaskError>`。`o2::usage_within(sum_gw: f64, provider_total: f64, granularity: f64, lines: u64) -> bool`（`|Σu_gw − U_prov| ≤ g × n_lines`）、`o2::estimated_usage_within(sum_est: f64, provider_total: f64) -> bool`（5%）、`o2::cost_within(d: f64, sum_gw: f64, c_bill: f64, lines: u64, quantum: f64, estimated_cost_sum: f64) -> bool`（`|d·Σc_gw − C_bill| ≤ n·q/2 + 0.001·C_bill`，估算样本加 `0.05 × Σc_est`，`C_bill < 5.00` USD 时返回 `NotReconcilable` 而不是布尔，故返回类型为 `O2Outcome { Within, Outside, NotReconcilable }`）。

- [ ] **Step 1: 写失败测试**：`replay_gate::manifest_loads_the_adr_036_location_and_rejects_unknown_fields`、`replay_gate::usage_tolerance_is_zero_for_whole_token_exports`、`replay_gate::estimated_usage_tolerance_is_five_percent`、`replay_gate::cost_below_five_usd_is_not_reconcilable`、`replay_gate::discount_factor_scales_the_gateway_sum`。
- [ ] **Step 2: 运行确认失败，实现，运行确认通过**。
- [ ] **Step 3: 提交** `feat(xtask): add the replay batch manifest and the adr_010 o2 formulas`。

### Task 26: `xtask replay-gate`

**Files:**
- Modify: `xtask/src/replay_gate/mod.rs`、`xtask/src/main.rs`
- Test: `tests/test_suite/suite/xtask/replay_gate.rs`

**Interfaces:**
- Consumes: Task 1 的 A.1 行（`不适用` 行 id 作 waiver 锚点），Task 25，`tests/test_suite/dist/test_suite/replay_results.json`（Task 27 产出）。
- Produces: `replay_gate::n_min(a1: &[Row], catalog: &Path, fixtures: &Path) -> Result<u64, XtaskError>`（adr_010 §2 公式：各 cell 最少样本、meter 覆盖、tier 覆盖、流截断、必需错误类、网关错误行、桥接行、路由模式之和，由 A.1 与固定目录快照算出）；`replay_gate::check(manifests: &[Manifest], results: &ReplayResults, as_of: jiff::Timestamp, rehearsal_tip: &str, tip: &str) -> Vec<Finding>`。CLI：`xtask replay-gate --fixtures <dir> --results <json> --as-of <ts> --tip <sha> --rehearsal <file>`。检查项：每个 cell 的最少样本与全部通过（来自 `replay_results.json`）、窗口结束距 `as_of` 不超过 90 天、`recorder != reviewer`、waiver 的锚点存在（锚点为 A.1 `不适用` 行或设计章节条目）、`approver != proposer`、`sample` 数不小于 `N_min`、无未匹配的出站请求与未使用的录制 exchange（F2）、预发演练 tip 与本次一致。

- [ ] **Step 1: 写失败测试**：`replay_gate::batch_older_than_90_days_fails`（89 天通过）、`replay_gate::recorder_equal_to_reviewer_fails`、`replay_gate::waiver_anchored_to_a_non_not_applicable_row_fails`、`replay_gate::actual_sample_count_below_n_min_fails`、`replay_gate::unmatched_outbound_request_fails`、`replay_gate::rehearsal_on_a_different_tip_fails`、`replay_gate::empty_fixtures_directory_reports_every_cell_missing`（当前仓库没有任何录制，期望全部 cell 缺失）。
- [ ] **Step 2: 运行确认失败，实现，运行确认通过**。
- [ ] **Step 3: 提交** `feat(xtask): add xtask replay-gate`。

### Task 27: 通用回放驱动 `e2e::replay_all`

**Files:**
- Create: `tests/test_suite/suite/e2e/replay_all.rs`
- Modify: `tests/test_suite/suite/e2e/mod.rs`
- Test: 同上

**Interfaces:**
- Consumes: `litellm_test_suite::replay::{Sample, ReplayUpstream, Observed, compare}`、`fixture_path`。
- Produces: 用例 `e2e::replay_all::every_sample_replays_against_its_expectation`：枚举 `fixtures/replay/**` 下全部样本目录，逐个启动网关（配置夹具由样本自带，`Clock` 与 `IdGen` 固定，deployment 的 `Endpoint::Url` 指向 `ReplayUpstream` 回环地址，adr_010 §4），比较 F1 至 F10，写 `dist/test_suite/replay_results.json`（每个样本一条 `{id, cell, pass, mismatches}`）。任何样本失败则用例整体失败并在失败信息中列出全部失败样本，不做重试（adr_010 §6）。目录为空时该用例通过并在 JSON 中写空集（空集由 `replay-gate` 判为全部 cell 缺失，而不是由本用例）。

- [ ] **Step 1: 核对** P3 Task 34 至 44 与 P5 已落地的逐 provider 回放用例（`e2e::recorded::<provider>::*` 与 `e2e::p5_<batch>_*`），避免与它们重复：本用例是全量门禁驱动，按 provider 的专项用例保留作定位用途。
- [ ] **Step 2: 写失败测试**：`e2e::replay_all::a_single_mismatching_sample_fails_the_whole_run_and_is_named`（临时构造的样本目录放 `dist/test_suite/`，样本字节用本仓真实录制过的最小样例，没有则该用例以 `live::require` 记 skip，不伪造 provider 响应）、`e2e::replay_all::results_json_has_one_entry_per_sample`。
- [ ] **Step 3: 运行确认失败，实现，运行确认通过**。
- [ ] **Step 4: 提交** `test(e2e): add the generic replay driver for gate 4`。

### Task 28: 有状态族预发演练记录与流程

**Files:**
- Create: `docs/release/rehearsal-procedure.md`、`docs/release/rehearsals/README.md`
- Modify: `xtask/src/replay_gate/mod.rs`（`Rehearsal` 记录解析）
- Test: `tests/test_suite/suite/xtask/replay_gate.rs`

**Interfaces:**
- Produces: `replay_gate::Rehearsal { pub tip_sha: String, pub environment: String, pub date: jiff::civil::Date, pub families: Vec<RehearsalFamily> }`，`RehearsalFamily { pub family: String, pub provider: String, pub lifecycle_steps: Vec<String>, pub test_ids: Vec<String> }`，`replay_gate::load_rehearsal(path) -> Result<Rehearsal, XtaskError>`。覆盖 adr_010 §2 列出的有状态族：Responses 续接与 background、WebSocket Responses、realtime 与 Live、MCP 会话、files、vector stores 与其 search、RAG、assistants 与 runs、containers、evals、skills、batches、fine-tuning、video、passthrough 会话。每个 `(族, 原生声明该族的 provider)` 至少一个完整生命周期：create、use、query、continue 或 poll、cancel、delete 或 expire，加上 §11 表中该族的失败步骤。

- [ ] **Step 1: 写失败测试**：`replay_gate::rehearsal_with_a_missing_lifecycle_step_fails`、`replay_gate::rehearsal_for_a_family_without_a_provider_pair_is_incomplete`、`replay_gate::rehearsal_test_ids_must_be_ok_in_the_record_mode_run`。
- [ ] **Step 2: 运行确认失败，实现，运行确认通过**，写流程文档（比较口径取 adr_010 §8，F1 至 F4、不含内容值的 F5、F6 对照同一捕获交换里 provider 上报的 usage、F7 为 `Σ lines` 精确值、F8、F9 的 a c d e f 项、终态机）。
- [ ] **Step 3: 提交** `feat(xtask): add the stateful rehearsal record and its procedure`。

### Task 29: [运行] 录制批次排期与执行

**Files:**
- Create: `docs/release/replay-schedule.md`

- [ ] **Step 1**：按 OD-7 的两个日期倒排：对等冻结日（设计 §13，之后上游新增能力不再进入门禁）、录制窗口（切换日前 90 天内、冻结日之后）、O2 导出读取不早于批次窗口结束后 72 小时（adr_010 §5）、批次静默期各 10 分钟。无日期时本文件只写公式与检查命令（`xtask replay-gate --as-of`），不写日历。
- [ ] **Step 2**：按 P3 Task 33 的批次流程（`tests/test_suite/fixtures/replay/README.md`，该文件由 P3 Task 33 创建，本计划不重复其内容）以 `LITELLM_TEST_MODE=record` 运行，经 `xtask replay-import` 入库，`xtask replay-scan` 门禁，`manifest.toml` 补对账记录。折扣或非美元计价账户的 O2 对账按 adr_010 §5（只记价格页与核对日期）。
- [ ] **Step 3**：凭证与导出未到位的 provider，其 cell 在 `replay-gate` 中保持缺失并阻塞 `cutover`。
- [ ] **Step 4: 提交** `docs(release): schedule the replay recording window against the parity freeze date`。

---

## Part D：灾备与回滚演练（设计 §13.1、ADR-029）

### Task 30: 演练目标策略与 `drill_probe`

**Files:**
- Create: `xtask/src/drill.rs`、`tests/test_suite/bin/drill_probe.rs`、`docs/release/dr-drills.md`
- Modify: `xtask/src/lib.rs`、`tests/test_suite/Cargo.toml`（`[[bin]] drill_probe`）
- Test: `tests/test_suite/suite/xtask/drill.rs`（新建并登记）

**Interfaces:**
- Produces: `drill::check_target(url: &Url, attestation: &Path, confirm: &str) -> Result<String, XtaskError>`（目标库名须匹配 `litellm_drill_[a-z0-9_]+`，须有 attestation 文件声明该目标是一次性环境，须传入与库名完全相同的确认串，沿用 `bench_outbox::check_target` 的拒绝风格，错误信息不含 URL）；`drill::rto_from_timeline(rows: &[TimelineRow]) -> Option<Duration>`（从第一次 `/health/ready` 非 200 或第一个金融请求失败，到连续 N 次 ready 且金融请求成功）；`drill_probe timeline --gateway <url> --interval 100ms --out <tsv>`（同时轮询 `/health/ready` 与一个计费 canary 请求，写时间线）；`drill_probe ledger-check --db-url <url> --acked <tsv>`（检查 RPO：每个客户端已确认的计费请求在账本都有 operation 与结算或 uncertain 行，无重复结算，`reserved` 总额与非终态 operation 的占用一致，恢复后无非预期 `uncertain`）。

- [ ] **Step 1: 写失败测试**：`drill::drill_refuses_every_target_outside_its_policy`（`litellm_rust_test`、`litellm_rust_<tag>_dev`、`litellm_bench_x`、无 attestation、确认串不符、生产样式库名，每种断言拒绝且未发生连接）、`drill::rto_is_measured_from_first_failure_to_stable_recovery`、`drill::rto_is_none_when_the_gateway_never_failed`、`drill::ledger_check_flags_an_acked_request_without_a_ledger_row`（真实 PG，造一个已确认但无行的请求）、`drill::ledger_check_flags_a_double_settlement`。
- [ ] **Step 2: 运行确认失败，实现，运行确认通过**。
- [ ] **Step 3: 在 `dr-drills.md` 写**通用约定：每个演练的前置（U4）、attestation 样式、停止条件、证据文件（时间线 TSV、`ledger-check` 输出、`/health/backlog` 前后快照）。
- [ ] **Step 4: 提交** `feat(test-suite): add the drill target policy and the drill probe`。

### Task 31: PG 故障切换演练

**Files:**
- Create: `tests/test_suite/suite/e2e/drills.rs`（本文件由 31 至 35 共用，新建并登记）
- Modify: `docs/release/dr-drills.md`

**Interfaces:**
- Consumes: `app::billing::live::pg_failover_long_stream`（既有，P2 Task 11）与其变量 `LITELLM_TEST_PG_FAILOVER_ADMIN_URL`、`LITELLM_TEST_PG_FAILOVER_CMD`，Task 30。
- Produces: 用例 `e2e::drills::pg_failover_under_load_meets_the_frozen_rto_and_rpo`：在混合负载（`mixed.js` 的 30% 档）下触发 `LITELLM_TEST_PG_FAILOVER_CMD`，断言：RPO 为 0（`ledger-check` 无缺行）、网关在失败窗口内对新计费调用返回 503 而不发新上游调用（§13.1，§4.1）、在途长流在 `lease_ttl` 内以原 `lease_generation` 正常结算或被接管后经 `submit_evidence` 转 `settled`（设计 §11 表"PG 故障切换期间的在途长流"）、RTO 不超过 OD-5 冻结值（缺省取 `billing.pg_failover_rto` 即 120 s）、`lease_ttl > pg_failover_rto` 的启动校验在演练配置里为真、恢复后无非预期 `uncertain`。变量缺失按 `live::require` 处理，`release` 失败。

- [ ] **Step 1: 写测试**（上述用例，缺变量时 skip）与 `dr-drills.md` 的 PG 一节：步骤、停止条件、证据、回退（演练后一次性实例销毁）。
- [ ] **Step 2: 本地运行**确认缺变量时按 `skipped.tsv` 记录且编译通过，过滤 `e2e::drills::pg_failover`。
- [ ] **Step 3: [运行]** U4 到位后以 `LITELLM_TEST_MODE=release` 运行，结果文件作为 `kind = "drill"` 的 evidence 产物。
- [ ] **Step 4: 提交** `test(e2e): add the pg failover drill under load`。

### Task 32: Redis 全丢与主从切换演练

**Files:**
- Modify: `tests/test_suite/suite/e2e/drills.rs`、`docs/release/dr-drills.md`

**Interfaces:**
- Consumes: 既有 `app::admission::e2e::redis_flush_does_not_change_financial_truth`（本地，前缀内删除）、`app::admission::live::redis_replica_switch_long_stream`，变量 `LITELLM_TEST_REDIS_CLUSTER_URLS` 与 `LITELLM_TEST_REDIS_FAILOVER_CMD`。
- Produces: 用例 `e2e::drills::redis_total_loss_degrades_per_section_13_1`，断言设计 §13.1 表中 Redis 一行列出的全部后果：限流窗口与并发许可清零、cooldown 与亲和重建、缓存冷启动、UI 会话失效须重新登录、MCP 会话元数据与事件缓存丢失、账本与预算不变（前后账本总额逐项相等）。`[ratelimit] fail_open` 为 false 时新请求按 fail_closed 拒绝（设计 §11"Redis 主从切换期间的长流"），在途流不被取消。RTO 不超过 OD-5（缺省 30 s 内 ready）。

- [ ] **Step 1: 写测试与文档一节**，缺变量按 `live::require` 处理。
- [ ] **Step 2: 本地运行确认编译与 skip 记录**，过滤 `e2e::drills::redis`。
- [ ] **Step 3: [运行]** U4 到位后运行，产物作 `drill` evidence。
- [ ] **Step 4: 提交** `test(e2e): add the redis loss and failover drill`。

### Task 33: 滚动发布与 drain 演练

**Files:**
- Modify: `tests/test_suite/suite/e2e/drills.rs`、`docs/release/dr-drills.md`

**Interfaces:**
- Consumes: `ServerProcess`（`litellm_test_suite::server`，既有）、`/health/drain`（需 `[server] drain_token`）、`/health/backlog`、`shutdown_grace`（默认 30 s，P3 E-T26-3 记最坏关停耗时约 `2 x shutdown_grace + 5 s`）。
- Produces: 用例 `e2e::drills::rolling_restart_drains_each_connection_class`：两个 `ServerProcess` 共享同一 PG 与 Redis，逐个 SIGTERM 并重启，期间负载持续。断言设计 §13"长连接与发布"：普通流在 `shutdown_grace` 内完成，realtime 与 Responses WebSocket 断开并按 §8.18.5.4 结算，MCP 会话以 `Last-Event-ID` 在另一实例续传，background Responses 在 `shutdown_grace` 内继续、到期未完成的主动取消上游并按 `PartialEvidence` 结算、状态 `failed`（`gateway_shutdown`），异步作业由其他实例继续轮询。结束后 `bench_sql_checks backlog` 的 `uncertain` 为 0（G9）。该用例用本机进程即可运行，不依赖 U4，realtime 与 MCP 部分依赖 P4、P7 已落地的客户端夹具（codegraph 核对名字，缺失的子项登记给所属阶段）。

- [ ] **Step 1: 写测试与文档一节**，`#[serial_test::serial(pg_heavy)]`。
- [ ] **Step 2: 构建 `litellm-server` 一次并运行**，过滤 `e2e::drills::rolling`，期望通过。
- [ ] **Step 3: 提交** `test(e2e): add the rolling restart and drain drill`。

### Task 34: Rust 内回滚演练（版本、能力开关、配置）

**Files:**
- Modify: `tests/test_suite/suite/e2e/drills.rs`、`docs/release/dr-drills.md`、`tests/test_suite/ENVIRONMENT.md`

**Interfaces:**
- Consumes: `ServerProcess`、`litellm-server check-config`、`schema_meta` 启动校验。新增 live 变量 `LITELLM_TEST_PREVIOUS_SERVER_BIN`（上一个 Rust 版本的 `litellm-server` 二进制路径，缺失按 `live::require`，`release` 下失败）。
- Produces: 设计 §11 表"Rust 系统内回滚演练"一行的三个用例：`e2e::drills::binary_swap_within_one_schema_version_keeps_the_ledger_consistent`（新版本跑负载并停止，旧版本在同一库启动，`schema_meta` hash 相同则两者都能 ready、账本一致、未决 operation 由恢复任务接管；hash 不同则旧版本按设计拒绝启动，断言退出码 2 而不是静默运行）、`e2e::drills::disabling_one_capability_affects_only_that_capability`、`e2e::drills::config_rollback_converges_the_snapshot`（审计记录与版本可回退到上一个已知良好版本，所有实例经通知或定期校验收敛）。

- [ ] **Step 1: 核对** 引导配置中真实存在的能力开关键（`crates/server/src/config.rs`、`config/litellm.example.toml`）。设计 §13 要求新 provider 家族、新端点族、智能路由、guardrail 等"可单独关闭"，对核对中发现没有开关的能力，在任务报告登记给所属阶段，不在 P12 发明开关，该能力在用例里标"开关缺失"并使 §11 该行保持"实现中"。
- [ ] **Step 2: 写测试与文档一节**，缺 `LITELLM_TEST_PREVIOUS_SERVER_BIN` 时 skip 记录。
- [ ] **Step 3: 运行**（构建一次 server，本机可用上一个提交的构建作旧二进制），过滤 `e2e::drills::binary_swap`、`e2e::drills::disabling`、`e2e::drills::config_rollback`。
- [ ] **Step 4: 提交** `test(e2e): add the rust-internal rollback drills`。

### Task 35: 备份恢复演练（含 PITR 的有条件部分）

**Files:**
- Modify: `tests/test_suite/suite/e2e/drills.rs`、`docs/release/dr-drills.md`

**Interfaces:**
- Produces: 用例 `e2e::drills::dump_restore_into_a_fresh_database_preserves_the_ledger`（`pg_dump -F c` 与 `pg_restore` 到一个 `litellm_drill_*` 新库，账本、预算账户、rollup 总额逐项一致，`schema_meta` 校验通过，不含 DEK 的明文）、`e2e::drills::kek_loss_without_backup_is_the_documented_outcome`（设计 §13.1 KEK 一行：凭证需重新录入、Responses 视为过期、账本不受影响）。PITR 的 runbook 部分（保留原时间线与 WAL、隔离副本提取责任记录、恢复门禁核对）只写文档；程序化部分依赖 OD-4，由 Task 36 条件任务承接。

- [ ] **Step 1: 写测试与文档一节**，备份命令沿用仓库已有约定（`pg_dump -U postgres -d trading_system` 样式不适用，本项目库名由 U4 提供），演练只对一次性库执行。
- [ ] **Step 2: 本地运行**确认通过或 skip 记录，过滤 `e2e::drills::dump_restore`、`e2e::drills::kek_loss`。
- [ ] **Step 3: 提交** `test(e2e): add the backup restore and kek loss drills`。

### Task 36: [条件任务，依赖 OD-4 选 B] 维护模式与恢复门禁

**Files:** 待设计回写后确定。**在设计方补出机制并回写 §13.1 前不得开工**，本任务只占位，列出设计必须回答的四个问题：维护模式的开关形态与持久化位置（PG 与重启语义）、被拒绝的请求类别与错误码（计费调用与自动恢复重放必须被拒）、按原 `operation_id` 与 `event_id` 幂等导入责任记录的接口与权限（建议 `billing_admin`，是否需要新能力）、解除维护模式前的核对清单怎样留审计。设计回写后，补 §11 表 PITR 行的用例 `e2e::drills::pitr_restore_gate_blocks_billing_until_reconciled` 与 `e2e::drills::restore_never_resurrects_revoked_keys_or_deleted_resources`。

- [ ] **Step 1**：OD-4 未决时只在任务报告中记录阻塞，不产生提交。

---

## Part E：切换 runbook、检查清单与值守

### Task 37: A.3.10 的 22 个定时任务逐项核对

**Files:**
- Create: `tests/test_suite/suite/app/jobs_p12.rs`
- Modify: `tests/test_suite/suite/app/mod.rs`

**Interfaces:**
- Consumes: `app::jobs::{Job, DynJob, JobScheduler}`、`ports::jobs::JobName`，以及 P1 至 P10 各阶段在启动装配中注册的任务集合。注册表访问器的真实名字以 P8 Task 66、67（`job_metrics_cover_every_registered_job` 遍历的那个）落地为准，第一步用 codegraph 核对。
- Produces: 用例 `app::jobs_p12::every_a3_10_job_is_registered_or_documented_not_applicable`（读 Task 2 抽取的 A.3.10 22 行，每行的"新映射"要么是启动装配里已注册的 `JobName`，要么在设计里记为不适用且带理由，缺一失败）、`app::jobs_p12::no_registered_job_is_missing_from_the_roadmap_ownership_list`（路线图"后台任务归属"一节列出的任务名都在注册表中，反之亦然）。

- [ ] **Step 1: 核对访问器，写失败测试，运行确认失败**（过滤 `app::jobs_p12`）。
- [ ] **Step 2: 实现测试**（只读注册表与设计抽取结果，不改生产代码），运行确认通过。无注册表访问器时登记给 P8，不新增生产 API 只为本测试。
- [ ] **Step 3: 提交** `test(app): check the 22 background jobs of appendix a3.10 one by one`。

### Task 38: 观测与告警基线

**Files:**
- Create: `docs/parity/alert_baseline.toml`、`docs/release/alert-baseline.md`、`tests/test_suite/suite/release/{mod.rs, baseline.rs}`
- Modify: `tests/test_suite/suite/main.rs`（`mod release;`）

**Interfaces:**
- Produces: `alert_baseline.toml` 的每个 `[[rule]]` 含 `name`、`category`（设计 §8.9 的六类：请求、计费、配置传播、后台任务、outbox 与目的地、授权与 MCP）、`metric`、`threshold_normal`、`threshold_on_call`（OD-8 的值守值）、`window`、`severity`。用例 `release::baseline::every_baseline_metric_is_exposed_by_a_running_server`（起 `ServerProcess`，抓取 P8 的 `/metrics` 端口，断言每个 `metric` 名出现在暴露文本中，只比名字不比数值）、`release::baseline::every_section_8_9_category_has_at_least_one_rule`、`release::baseline::on_call_thresholds_are_never_looser_than_normal`。基线覆盖设计 §8.9 列出的类：未决 operation 数与最老年龄、恢复任务滞后、outbox 与 `event_log` 积压与各目的地游标延迟、`price_missing`、准入与结算事务时延与锁等待、异步作业轮询吞吐、配置快照版本与年龄与 NOTIFY 延迟与 LISTEN 重连、后台任务最近成功时间与失败次数、请求失败率与上游时延与 TTFT、请求日志丢弃计数（`litellm_request_log_dropped_total`）。

- [ ] **Step 1: 核对** P8 暴露的真实指标名（本计划只引用设计与 P3 已落地的名字，如 `litellm_requests_total`、`litellm_request_failures_total`、`litellm_request_duration_seconds`、`litellm_gateway_overhead_seconds`）。未实现的指标登记给 P8。
- [ ] **Step 2: 写失败测试，运行确认失败**（过滤 `release::baseline`，构建 server 一次）。
- [ ] **Step 3: 写基线文件与说明文档**（人读文档写明每条规则的第一响应动作指向 Task 40）。
- [ ] **Step 4: 运行确认通过并提交** `feat(release): add the alert baseline and the check that every metric is exposed`。

### Task 39: 切换 runbook 与上线检查清单

**Files:**
- Create: `docs/release/cutover-runbook.md`、`docs/release/go-live-checklist.md`、`docs/release/cleanup-attestation.toml`
- Modify: `xtask/src/release.rs`（`cutover` 档读取清单中机器可核对的项）
- Test: `tests/test_suite/suite/xtask/release.rs`、`tests/test_suite/suite/e2e/drills.rs`

**Interfaces:**
- Produces: runbook 章节与顺序。T-90 至 T-0 的准备：对等冻结、录制窗口、基准环境、演练。"新旧并行"只指上线窗口内的两件事：试用中的 Python 实例在窗口内停止，以及内部灰度期间的租户只在新系统使用（设计 §13 门禁 5）。数据迁移：无（D9）。新系统建组织、团队、模型、凭证与授权文件的方法按 P10、P11 交付的 CLI 与 Terraform provider，runbook 只引用其命令。`db init` 只在空库运行，Helm `db-init` Job 只首次安装运行，升级不运行 DDL。**不可回头点**：客户端切到新入口。其前的中止判据：`xtask release-gate --profile cutover` 任一阶段失败、预发演练失败、灰度期出现未决 operation 积压、G9 失败。其后的回滚只有 Rust 内三层（D8）。值守模式按 OD-8。切换后清理：不保留任何 Python LiteLLM 实例、镜像、部署配置与运维脚本（设计 §13"清理"），`cleanup-attestation.toml` 记录每个环境的核对日期与核对人，`xtask zero-python` 与镜像扫描（P11 交付的命令，U8）在报告里留证。
- 权限与审计（Review Focus 6）：每个特权步骤写明执行角色（`platform_admin`、`billing_admin`、运维）与审计验证命令，master key 只作 break-glass，切换后轮换并记审计。runbook 里每条命令都以真实路径为准（`/health/live`、`/health/ready`、`/health/backlog`、`/health/drain`、`GET /admin/v1/billing-operations?state=uncertain`、`POST /admin/v1/billing-operations/{id}/resolve`）。
- `release::Cutover { pub gates_green: bool, pub no_exemptions: bool, pub same_tip: bool, pub replay_fresh: bool, pub bench_conforming: bool, pub drills_recorded: bool, pub cleanup_attested: bool }`，由 `release-gate --profile cutover` 计算，go-live 清单里这些项直接引用其输出。

- [ ] **Step 1: 写失败测试**：`release::cutover_profile_fails_when_any_exemption_is_present`、`release::cutover_profile_fails_without_a_cleanup_attestation`、`e2e::drills::rehearsal_privileged_steps_leave_audit_rows`（预发或本机 `ServerProcess` 上执行 runbook 中的特权步骤序列：建组织、签发 key、`resolve` 一个 uncertain，断言每步在 `audit_log` 有行，`audit_log` 表见 `scripts/schema.sql`）。
- [ ] **Step 2: 运行确认失败，实现 `Cutover` 与用例，运行确认通过**。
- [ ] **Step 3: 写两份文档**，文风遵循仓库约定（不用破折号、少用分号与冒号），每个步骤一个可核对的动作与预期结果。
- [ ] **Step 4: 提交** `docs(release): add the cutover runbook and the go-live checklist`。

### Task 40: 值守手册

**Files:**
- Create: `docs/release/oncall-handbook.md`

- [ ] **Step 1: 写手册**，按告警类别（Task 38 基线与 P8 的 27 种告警类型，类型名以 P8 `AlertType` 落地为准）给出：现象、第一响应动作、升级条件、要查的真实端点与指标。必须覆盖：uncertain 人工核对（`billing_admin` 经 `resolve`，写 `billing_resolutions`，预算按核对金额释放）、单组织大量 uncertain 只停该组织在该 deployment 的准入、leader 切换与 outbox 堆积、PG 故障切换与 `lease_ttl`、Redis 全丢后的预期后果、KEK 轮换前置（所有实例已加载新 KEK）、能力开关关闭步骤、配置回退步骤、`/health/drain` 的使用。每条动作带验证命令。
- [ ] **Step 2: 核对** 手册里出现的每个端点、配置键与指标名都在代码或设计中存在（逐个 codegraph 或 Read 确认，不凭记忆），不存在的删除而不是保留。
- [ ] **Step 3: 提交** `docs(release): add the on-call handbook`。

### Task 41: 切换后清理核对

**Files:**
- Modify: `docs/release/cleanup-attestation.toml`、`docs/release/cutover-runbook.md`

- [ ] **Step 1**：`cleanup-attestation.toml` 的记录形态：`[[environment]] name`、`checked_by`、`checked_at`、`python_instances = 0`、`python_images = 0`、`python_deploy_configs = 0`、`python_ops_scripts = 0`。`release-gate --profile cutover` 要求每个已知环境一条。
- [ ] **Step 2**：该任务在切换后执行，设计 §13 的"清理"是上线的收尾。切换前只交付文件骨架与检查。
- [ ] **Step 3: 提交** `docs(release): add the post-cutover cleanup attestation`（骨架部分随 Task 39 提交，本任务只在切换后追加记录）。

---

## Part F：台账回填与阶段收尾

回填的规则：每个任务只为**当前设计中状态已是"已验收"**的行写 evidence，其余行不写，由 `xtask parity` 报告为 open。evidence 的 test id 必须取自各阶段计划与代码里真实存在的用例，第一步先用 `xtask`（Task 4 的 `--list` 输出）核对存在性。

### Task 42a: 回填 A.1（215 个 provider 行）
**Files:** `docs/parity/ledger.toml`。依据 P5 的 `provider_ledger.toml` 与各批 live 用例（`e2e::p5_<batch>_live::*`），一个家族一条 evidence，`kind = "replay"`（回放）加一条 `kind = "live"`（`fresh = "canary_72h"`，batch、fine-tune、video 族用 `async_7d`）。- [ ] **Step 1** 写 `parity::ledger_covers_every_a1_row_that_the_design_marks_accepted`；- [ ] **Step 2** 回填并运行；- [ ] **Step 3** 提交 `chore(parity): backfill the ledger for appendix a1`。

### Task 42b: 回填 A.2 的 g01 至 g12
**Files:** `docs/parity/ledger.toml`。覆盖 Chat、Responses 与 Realtime、Messages、Google 原生、Images 与 Audio 与 Video 与 OCR、Files 与 Batches 与 Fine-tuning、Vector stores、Assistants 与 Containers 与 Evals、Skills、utils、Passthrough、Claude Code 网关。P3、P4、P5 的验收用例，`p4_exit.rs` 中的具名用例（如 `responses_cache_returns_distinct_ids`）。- [ ] **Step 1** 测试 `parity::ledger_covers_every_a2_g01_to_g12_row_marked_accepted`；- [ ] **Step 2** 回填；- [ ] **Step 3** 提交 `chore(parity): backfill the ledger for appendix a2 g01 to g12`。

### Task 42c: 回填 A.2 的 g13 至 g25
**Files:** `docs/parity/ledger.toml`。覆盖 Claude Code 插件市场、MCP（93 行，P7）、A2A、Agent traces、Workflows、Memory、Decisions、Guardrails（P8）、Policies、Prompts、Tool 管理、SSO 与 SCIM（P6）、Onboarding。其中 MCP 互操作矩阵（5 个协议版本乘 3 种传输）的用例用域选择器时必须带 `reviewer`。- [ ] Step 1 至 3 同上，提交 `chore(parity): backfill the ledger for appendix a2 g13 to g25`。

### Task 42d: 回填 A.2 的 g26 至 g49
**Files:** `docs/parity/ledger.toml`。覆盖 Keys 至 Health（P2、P3、P8、P9、P10）。`/health/*` 行按 P1 D24 的分配：P1 验收 6 行，其余分属 P3、P6、P8、P10。- [ ] Step 1 至 3 同上，提交 `chore(parity): backfill the ledger for appendix a2 g26 to g49`。

### Task 42e: 回填 A.3 与 §11 场景表
**Files:** `docs/parity/ledger.toml`。`[[item_status]]` 给无状态列的 A.3 清单逐项写状态，evidence 绑定用例。§11 场景表 61 行（起草时点）每行绑定：本地用例、live 用例或 `drill` 产物，P12 自己的演练行绑定 Task 31 至 35 的用例。A.3.3.1 的 D-* 行按 P3 验收后的状态。- [ ] Step 1 写 `parity::every_s11_row_has_an_evidence_entry_or_is_reported_open`；- [ ] Step 2 回填；- [ ] Step 3 提交 `chore(parity): backfill the ledger for appendix a3 and the section 11 matrix`。

### Task 42f: 回填 A.4 与 A.4.1
**Files:** `docs/parity/ledger.toml`。依据 P11（CLI、VS Code 扩展、Terraform provider、镜像、Helm、compose、Homebrew）的验收用例。`不适用` 行的理由由设计原文携带，不重复。- [ ] Step 1 至 3 同上，提交 `chore(parity): backfill the ledger for appendix a4`。

### Task 43: 阶段收尾、回写与全量验证

**Files:**
- Modify: `docs/superpowers/plans/2026-11-01-rust-rewrite-roadmap.md`（P12 节状态、`xtask parity` 已落地、ADR 归属表 P12 行、live 欠账表追加 U1 至 U9）、`docs/superpowers/live-acceptance-register.md`（追加 P12 行，新 G 号取下一个空号）、设计 `docs/superpowers/specs/2026-10-31-rust-rewrite-design.md`（§11 回写 D1、D2、D3、D4、D5 与 `xtask parity`、`release-gate`、`strict-scan` 的实现事实，§13.1 回写 OD-5 的取值，附录 A 的 A.3 无状态列说明改为"状态在 `docs/parity/ledger.toml`"）、`tests/test_suite/ENVIRONMENT.md`（`LITELLM_TEST_PREVIOUS_SERVER_BIN` 与 drill 变量）、本计划（执行期裁定与对照表回写）、`docs/adrs/`（新 ADR：parity 台账与严格发布模式，取代路线图中"P12 落地前用人工核对清单"的临时做法）

- [ ] **Step 1: 阶段收尾验证**（各一次）：`cargo fmt --all -- --check`、`cargo clippy --profile release-fast --workspace --all-targets -- -D warnings`、`xtask sqlx-prepare --check`、`xtask zero-python`、`xtask deps`（单独）、`cargo build --profile release-fast --all-features`、`cargo test --profile release-fast --test test_suite`，期望全部通过，`dist/test_suite/skipped.tsv` 只含欠账总表内的 live 项加本计划新增的 U 类项。
- [ ] **Step 2**：`xtask parity --profile rc` 对真实设计与台账运行，期望只有"未验收"与"缺 evidence"的 finding，没有 R1、R4、R5、R9 类的结构性 finding，把 open 行数写入提交正文。
- [ ] **Step 3**：回写设计、路线图、欠账总表与本计划，设计 ↔ 计划对照表同步更新。设计、计划、代码三者不一致时禁止合并。
- [ ] **Step 4: 提交** `docs(plan): write back the p12 results to the design, roadmap and register`。

---

## 设计 ↔ 计划对照表

正向（设计条目 -> 任务）。

| 设计条目 | 要求 | 任务 |
|---|---|---|
| §1 | 完整替换，零遗留，切换后无 Python 实例 | 8（`zero-python` 阶段）、39、41（清理核对） |
| §2.1 第 1 项 | 纯 Rust，零 Python | 8、39（镜像扫描留证） |
| §2.1 第 2 项 | 不兼容旧 API 与配置 | D9（无迁移）、39 |
| §2.1 第 3 项 | 附录 A 全部行"已验收"或"不适用" | 1 至 6、42a 至 42f |
| §2.1 第 4 项 | 企业能力由授权机制开放 | 5（A.2 `[ENT]` 行同一规则，抽取器记 `enterprise`）、42c |
| §2.1 第 5 项 | 官方 crate 筛选移植 | 不适用（P0 至 P5 已落实，非 P12 范围） |
| §10 指标表 | 网关开销 G1、首字节 G2、热点 G3、outbox G6、内存 G7、启动 G8、未决积压 G9 | 12、13、16、18、19、20、21、23、24 |
| §10 计费责任与可用性 | 已确认提交不丢，PG 不可提交时停新计费调用 | 30、31（RPO 与 503）、19（G9） |
| §10 往返清单 | 每个条件项单独计量 | 17 |
| §10 门槛已冻结 | 数值与方法只经 ADR 修订 | 13（只用 adr_007 公式）、21、24（新 ADR） |
| §11 入口与覆盖率 | 唯一入口，domain 与 admission、billing、router 100%，app 其余 90% | 8（一次 cargo 调用）、10 |
| §11 凭证与录制 | 用户提供凭证，录制入库，secret 扫描 | 26、27、29（`replay-scan` 入 8） |
| §11 零 Python 门禁 | 仓库、构建、测试、运行镜像 | 8、39 |
| §11 对等矩阵门禁 | 每个"已验收"有 test id | 1 至 6 |
| §11 Provider 与发布门禁 | release 与 record 缺依赖失败，分层 72 小时与 7 天，报告字段 | 7、8、9、3（`fresh` 字段）、5（R6） |
| §11 协议一致性 | MCP 矩阵、Playwright、VS Code 与 Terraform、SDK 契约 | 42c、42f（evidence `kind = "sdk"` 与 `local`） |
| §11 集成与故障注入表 | 每行必须进发布矩阵 | 2（`S11:` 行抽取）、42e |
| §11 压力验收 | k6 开环加 Rust TTFB 探针，span 采样，检查未决 operation | 16、18、19、21 |
| §11 P2 回写（故障注入本地方式） | 只终止本用例后端与 CLIENT KILL | 30（目标策略沿用同一原则） |
| §13 门禁 1 | 附录 A 100% | 5、6 |
| §13 门禁 2 | 零 Python | 8、39 |
| §13 门禁 3 | 严格发布模式全部通过，含压测 | 8、21、23、24 |
| §13 门禁 4 | 离线回放加有状态族预发演练 | 25 至 29 |
| §13 门禁 5 | 全部组织、模型、凭证、授权文件就绪，内部灰度 | 39（runbook 与清单）、5（`rc` 档） |
| §13 对等基线冻结 | 基线 `a713ed6bab`，冻结日 | 1（基线提交核对）、29（排期）、OD-7 |
| §13 上线 | 不做迁移，不可回头点与中止判据 | D9、39 |
| §13 回滚 | Rust 内版本、开关、配置三层 | D8、34 |
| §13 清理 | 无 Python 实例、镜像、配置、脚本 | 39、41 |
| §13 长连接与发布 | 按连接类型排空 | 33 |
| §13.1 PG 节点故障 | RPO 0，RTO 分钟级，同步副本 | 31、OD-5 |
| §13.1 PG 逻辑损坏与 PITR | 隔离副本、恢复门禁 | 35（runbook）、36（条件）、OD-4 |
| §13.1 Redis | 全丢后果 | 32 |
| §13.1 KEK | 丢失且无备份的后果 | 35 |
| §13.1 实例 | 重新调度，恢复任务接管 | 33 |
| §13.1 单区域 | 跨区域不在 V1 | 不适用（非范围） |
| 附录 A.1 | 215 个 provider 行与凭证就绪列 | 1、5（R7）、42a |
| 附录 A.2 | 908 行，49 域 | 1、42b 至 42d |
| 附录 A.3 | 非路由能力，A.3.10 的 22 个任务 | 2、37、42e |
| 附录 A.4 与 A.4.1 | 交付物与 SDK 替代 | 2、42f |
| ADR-028、ADR-029 | 完整替换与 Rust 内回滚的验证 | 8、34、39 |
| 路线图 P12 的 R6 与 adr_010 | 回放验收标准 | 25 至 29 |
| 路线图 P3 节 G3 重测（adr_035） | 完整混合负载重测取代临时结论 | 24 |
| 路线图 P2 节 G3 吞吐正式测量 | adr_007 §2 环境上的事务级测量 | 23 |
| 欠账总表 | 51 个被 skip 的用例，U 类环境 | 7、8（skip 即失败）、43（登记） |

反向（任务 -> 设计条目）。

| 任务 | 来源 |
|---|---|
| 1 至 4 | 附录 A 序言（每行是门禁项、状态取值）、§11 对等矩阵门禁 |
| 5 | §11 对等矩阵门禁、§13 门禁 1、§11 发布门禁（72 小时与 7 天） |
| 6 | §13 门禁 1 防止静默放宽，adr_010 §7 的 waiver 规则 |
| 7 | §11 发布门禁（skipped 即失败，不能运行时静默跳过） |
| 8 | §11 发布门禁、§13 门禁 2 与 3 |
| 9 | §11 发布门禁末句（发布报告字段） |
| 10 | §11 覆盖率 |
| 11 | §11"CI 中的 `xtask zero-python`"与 `record` 模式 |
| 12 至 15 | §10 与 adr_007 §2 至 §5（共享类型、数据集、mock） |
| 16、17 | §10 往返清单末句、§11 压力验收、adr_007 §4 |
| 18 至 20 | adr_007 §5、G4、G5、G6、G7、G8、G9 |
| 21、22 | adr_007 §6、§7，§10"不能测试后降低阈值" |
| 23、24 | 路线图 P2、P3 节 G3 条目，adr_035 |
| 25 至 29 | §13 门禁 4，adr_010 全文 |
| 30 至 35 | §13.1，§13 回滚，§11 表对应行 |
| 36 | §13.1 PITR 恢复门禁，§11 PITR 行（依赖设计回写） |
| 37 | 路线图 P12 覆盖"A.3.10（22 个定时任务逐项核对）" |
| 38 | §8.9 SLO 告警规则、§13"值守模式：缩短告警阈值" |
| 39 至 41 | §13 上线、runbook、清理、门禁 5 |
| 42a 至 42f | 附录 A 全部、§11 发布矩阵 |
| 43 | 设计纪律：实现期回写，设计、计划、代码一致才可合并 |

## 核对范围与结论

核对范围：设计 §1、§2.1、§10（含往返清单）、§11（全文，含 P2、P3 实现期回写）、§13、§13.1、§14 的 ADR-028、ADR-029、§17、附录 A 的结构（A.1 至 A.4.1）与序言；路线图 P12 节、各阶段退出条件、"live 验收欠账登记"与"后台任务归属"；欠账总表全文；adr_007、adr_010、adr_022、adr_035、adr_036 全文；P3、P4、P5、P6（经路线图与 E-LIVE-1 引用）、P7、P8 计划中与门禁、skip、G3、录制、台账、live 变量相关的条目；`xtask` 与 `tests/test_suite` 中 `live.rs`、`replay.rs`、`bench*`、`k6_quantiles.rs`、`ttfb_probe.rs`、`bench_outbox.rs`、`main.rs` 的真实代码。

正向（设计到任务）与反向（任务到设计）逐行核对后，没有遗漏，没有超范围任务。以下偏差已显式处理：

1. 任务书的"回滚到旧系统 runbook"与设计 §13 `[决定]` 冲突，按 D8 改为 Rust 内回滚。
2. 设计没有 PITR 恢复门禁的维护模式与导入机制，只在 §11 与 §13.1 描述了结果，P12 不发明，列 OD-4，Task 36 为条件任务。
3. 附录 A.3 多数清单没有状态列，设计序言与 A.3 导语却说每项有状态，按 D1 以台账承接，Task 43 回写设计。
4. 路线图把 P12 入口定为 P0 至 P11 全部退出，D7 把工具层提前，列 OD-2。
5. 设计只有"100% 或不适用"一档，D4 增加 `rc` 档承载灰度期的逐行豁免，`cutover` 不放宽，列 OD-1。
6. `xtask replay` 不存在（只有 `replay-import`、`replay-scan`），路线图的措辞按真实命令处理。
7. `docs/bench/2026-p2-g3-hot-account.md`、`tests/test_suite/fixtures/replay/`、P5 的 `provider_ledger.toml`、P8 的 G6 预填驱动与 `outbox.sequencer_batch` span、P4 的 `async_jobs` 表在本 worktree 均尚不存在，相关任务第一步先核对真实名字，缺失登记给所属阶段。

## writing-plans 自审

1. **覆盖**：设计 §1、§2.1、§10、§11、§13、§13.1 与附录 A 各条在对照表中都有任务，没有空行。
2. **步骤**：每步一个可检查动作，签名与测试名已定，没有函数体，"待设计方决定"的地方全部进开放决策表（OD-1 至 OD-10）并带推荐与理由，没有"TBD"。运行层任务（23、24、28、29、31 至 35 的 live 部分）在环境缺失时的行为（skip 登记、阻塞状态）写明。
3. **类型一致**：`RowStatus`、`RowId`、`Row`、`Inventory`、`Evidence`、`Ledger`、`Run`、`Finding`、`Rule`、`Profile`、`Calibration`、`Verdict`、`Manifest`、`Rehearsal` 在定义任务（1、3、4、5、12、21、25、28）与使用任务中名称与字段一致。
4. **Review Focus**：八条均在所属任务 Step 1 有对应测试名。
5. **比例**：代码块只有文件树，任务以 Interfaces 的签名与行为规则为主。

## 起草中不能照办或不确定的项

1. 回滚到旧系统（D8），见上。
2. PITR 维护模式没有设计（OD-4）。
3. libtest 输出解析依赖 pretty 格式，格式变化会使 Task 4 的真实夹具测试失败，这是有意的哨兵。
4. P9、P10、P11 同期起草，其符号只按路线图引用，Task 37、38、39 的真实名字须在执行时用 codegraph 核对。
5. 起草时没有运行任何 cargo 命令，所有"真实现状"均来自只读核对，执行前以 `git log` 与 codegraph 再确认一次。
