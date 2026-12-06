# P12 对等验收、性能与上线门禁 Implementation Plan

> **收尾勾选（2026-12-05，docs-closeout）**：按审计 `audit-final-2026-12-05.md` §F 判为 DONE 的任务，其步骤复选框已全部勾选；PARTIAL、NOT DONE、WAIVED、BLOCKED 的任务保持未勾选。勾选只表示代码与本机用例已交付，live 验收欠账不由勾选表示，见 `docs/superpowers/live-acceptance-register.md`。

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 把设计 §13 的五道切换前门禁变成可由 Rust `xtask` 机器核对的流程：附录 A 与 §11 发布矩阵的 parity 台账、`release` 与 `record` 严格模式、adr_007 的 G1 至 G9 正式压测与 G3 定稿、adr_010 的离线回放门禁、§13.1 的灾备与回滚演练、切换 runbook 与值守手册。凡需要用户环境或凭证的验收，工具与文档先交付，运行结果以 skip 登记和"未通过"状态如实阻塞切换。

**Architecture:** 门禁逻辑全部落在 `xtask`（纯函数加子命令，不含 sqlx），需要访问 PG 的测量与演练驱动放在 `tests/test_suite/bin/`（与 `bench_hot_account`、`bench_outbox` 并列），断言用例放在 `tests/test_suite/suite/`。台账是一个 TOML 文件，把设计附录 A 的每一行和 §11 场景表的每一行绑定到具体 test id，`xtask parity` 读取设计 Markdown（状态的唯一来源，D1）、台账、若干次严格模式全量运行的 libtest 输出与 `skipped.tsv`，三者互相核对，产物有效性按源码 tip 判定（D10）。`xtask release-gate` 按固定顺序编排全部门禁并写发布报告，平台无关，CI 只需调用它。

**Tech Stack:** Rust 1.98.0（edition 2024）、`xtask`（新增依赖 `serde`、`toml`、`jiff`，当前 `xtask/Cargo.toml` 没有它们，workspace 已定义的沿用其版本，新增到 workspace 的取最新稳定且发布满两周的版本）、test-suite 的 `[[bin]]`、k6（开环）、`sockperf`、`memtier_benchmark`、`pgbench`、OTel Collector file exporter。零 Python，壳脚本不引入。

**Spec:** `docs/superpowers/specs/2026-10-31-rust-rewrite-design.md` 的 §1、§2.1、§10、§11、§13、§13.1、附录 A（A.1 至 A.4、A.4.1）与 §14 中 ADR-028、ADR-029。冻结的方法与门槛：`docs/adrs/adr_007_performance_gates_and_benchmark_baseline.md`、`adr_010_offline_replay_acceptance.md`、`adr_022`、`adr_035`、`adr_036`。路线图 P12 节与"live 验收欠账登记"。欠账总表 `docs/superpowers/live-acceptance-register.md`。前置计划：P3（`2026-11-02-rust-rewrite-p3-inference-router-providers.md`，E-LIVE-1、D31、Task 30 至 33、44）、P4、P5（`provider_ledger.toml`）、P6（`.worktrees/rust-rewrite-trackc` 上的计划，E-LIVE-1）、P7、P8（D31 的 `bench_sequencer` 与 `outbox.sequencer_batch` span）。P9、P10、P11 按路线图引用，其符号以各自计划落地为准。

## Global Constraints

- 工具链 `1.98.0`、edition 2024。一切 cargo 命令带 `--profile release-fast`，并沿用 P8 的约定以 `lockf -k /Users/aidenpan/RustroverProjects/litellm/.worktrees/.cargo-compile.lock` 为前缀（同一时刻只有一个编译）。
- 唯一测试入口 `cargo test --profile release-fast --test test_suite`。测试只在 `tests/test_suite/`，生产代码无 `#[cfg(test)]`，临时目录在 `dist/test_suite/<用例名>/`。门禁产物放 `dist/release/`。
- 不用模拟数据。parity 抽取器的测试直接读真实的设计文档，libtest 输出解析的夹具取自本仓真实运行的输出（文件头注明命令与日期）。压测数据集是合成租户（adr_007 §4），不含真实租户数据，不属于测试数据，不得用于功能验收。
- `xtask` 不含 sqlx `query!`（P3 E-T31-3，否则 `xtask sqlx-prepare` 无法离线重建）。访问 PG 的驱动放 test-suite 的 `[[bin]]`，沿用 `bench_hot_account` 的 sqlx 用法，`xtask sqlx-prepare --check` 必须通过。
- 生产代码禁止 `unwrap/expect/panic!`、`let _ = fallible()`、索引切片，库与 bin 根 `#![deny(warnings)]`、`#![forbid(unsafe_code)]`。无 dead code，自己的改动产生的孤儿同步清理。同一能力只有一个实现（无 `_v2`）。
- 门槛数值与测量方法只来自 adr_007，P12 不得改数、不得改方法。方法变更必须先有 superseding ADR，P12 的 ADR 编号由控制方预分配，自 `adr_050` 起。
- 严格模式语义（设计 §11）：`LITELLM_TEST_MODE=release` 与 `record` 下，适用的 live 用例、官方 SDK 契约测试或故障恢复测试缺依赖、缺凭证、跳过或失败，入口均返回非零。
- 许可证：不得读取或移植 `enterprise/` 与 `litellm/proxy/enterprise/`，本阶段不读取任何参考仓库代码。
- 演练与压测的破坏性操作只允许发生在显式声明的一次性目标上，绝不触碰共享测试库（`litellm_rust_test` 与 `litellm_rust_*`）和任何生产数据。
- 编译纪律（CP）：迭代期只用 `cargo check --profile release-fast -p <crate>`，每个任务只跑本任务过滤后的测试一次，阶段末全量 clippy、build、test 各一次。运行测试前 `sysctl -n vm.loadavg` 1 分钟负载小于 30。
- 提交：`<type>(<scope>): <subject>` 加空行加正文加空行加 `Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>`，只在本地提交，不 push。人写文档遵循仓库文风（不用 emoji、不用破折号、少用分号与冒号）。

**编译次数预算**：纯 xtask 任务（1 至 10、12、13、16 至 22、25、26、30）各 1 次 CP 过滤测试加 1 次 `cargo check`。含 `[[bin]]` 的任务（14、19、30、31 至 35）各加 1 次 `cargo build --profile release-fast -p litellm-test-suite --bins`。需要 `ServerProcess` 的任务（27、34、38）各加 1 次 `cargo build --profile release-fast -p litellm-server`。Task 43 全量 clippy 1 加 build 1 加 test 1。超出时在任务提交正文写明原因。

## Review Focus

设计隐含、主路径测试不会自然覆盖、最可能伤到使用者的八类情况，各自已作为测试或检查加入所属任务：

1. **台账与测试 id 的绑定被篡改**：删除或改名一个失败的测试、把 `已验收` 行的 evidence 悄悄缩短、把行改成 `不适用` 而无人签字。期望 parity 失败。-> Task 5 `accepted_row_with_unlisted_test_id_fails`、`accepted_row_whose_test_is_missing_from_the_list_fails`、`not_applicable_with_an_empty_or_placeholder_reason_fails`、`not_applicable_without_waiver_or_design_marker_fails_even_from_not_started`，Task 6 `shrunk_evidence_against_the_rc_head_fails`、`cutover_requires_an_rc_report`、`waiver_introduced_by_its_proposer_is_rejected`。
2. **skip 伪装成通过**：用例在 release 下提前 `return` 而不经 `live`、`skipped.tsv` 被第二次测试进程截断、全量运行被 `--skip` 或过滤参数缩小、`#[ignore]` 的用例。期望门禁失败。-> Task 7 `ignore_attribute_is_rejected`、`env_reads_through_a_constant_are_rejected_outside_the_allowlist`、`a_live_test_without_a_live_call_is_rejected`，Task 8 `extra_libtest_arguments_are_refused`、`two_test_invocations_are_refused`、`stale_skipped_file_is_removed_before_the_run`，Task 4 `ignored_and_filtered_out_tests_are_not_passes`、`slow_test_notice_lines_are_informational_and_the_final_ok_still_counts`。残余风险：67 处 `return;` 不逐个判定，见 Task 7。
3. **演练在非一次性目标上做破坏性操作**：把演练指向生产库、共享测试库或不带声明的地址。期望拒绝且不连接。-> Task 30 `drill_refuses_every_target_outside_its_policy`（含 `litellm_rust_test`、`litellm_rust_*`、无 attestation、确认串不符）。
4. **压测数据含真实租户数据或被误用**：压测库里存在非合成组织、报告打印连接串。期望播种器拒绝非空库、报告不含 URL。-> Task 14 `seeder_refuses_a_database_that_already_has_organizations`、`report_never_contains_a_database_url`。
5. **压测结论被事后放宽**：在环境不合规时给出通过结论、把 p99 的 H 代入 G3 的 Q99 上限、三次运行只取最好一次。期望 `non_conforming` 无结论，上限只按 adr_007 公式，三次必须全过。-> Task 13 `g3_q99_bound_uses_h_at_p50`，Task 21 `outside_envelope_yields_no_verdict`、`one_failing_run_of_three_fails_the_gate`。
6. **runbook 的权限与审计**：特权步骤用共享 master key 执行、步骤没有审计行、切换后 break-glass 凭证未轮换。期望 runbook 每个特权步骤写明角色与审计验证命令，预发演练实测审计行存在。-> Task 39 `rehearsal_privileged_steps_leave_audit_rows`。
7. **回放录制含 secret 或已过期**：入库样本带授权头、批次窗口超过 90 天、录制人与审阅人相同。期望门禁失败。-> Task 26 `batch_older_than_90_days_fails`、`recorder_equal_to_reviewer_fails`，Task 8 `replay_scan_runs_in_every_profile`。
8. **发布报告与各阶段产物不属于同一 tip**：parity、压测、回放、演练分别在不同源码上通过后拼成一份报告（"所记 tip 等于 HEAD"永远不成立，改用 D10 的源码 tip 规则）。期望报告生成器拒绝。-> Task 9 `artifacts_with_an_invalid_source_tip_are_refused`、`dirty_tree_is_refused_in_cutover_profile`，Task 5 `artifact_tip_is_valid_when_only_artifact_paths_changed_since`。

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
| PITR 恢复门禁 | 设计 §11 与 §13.1 要求"新库在维护模式拒绝计费调用"与按原 id 幂等导入责任记录。代码、其他阶段计划与设计均**没有**维护模式开关或导入工具的机制（P1 计划只写"推迟到 P12 灾备演练"） | OD-4 已裁定为带外维护开关加管理 CLI 导入，实现归 P2 与 P10，Task 36 只写验收用例 |
| 台账与 CI | 没有 `docs/parity/`，没有 CI 配置（无 `.github`），没有 `deploy/` | 台账由 Task 3 创建，CI 见 OD-3 |
| `billing_operations` | `scripts/schema.sql` 中 `state IN ('reserved','dispatched','async_pending','uncertain','settled','cancelled')`，`created_at timestamptz` | G9 的 SQL 判据取自它 |
| 其他阶段交付（以各自落地为准，起草时只引用计划） | P5 `tests/test_suite/fixtures/provider_ledger.toml`（215 行，Task 7）。P8 D31 的 `outbox.sequencer_batch` span（Task 9）与 G6 驱动 `bench_sequencer`（Task 10，`tests/test_suite/bin/bench_sequencer.rs`、`xtask/src/bench_sequencer.rs`，`--db-url URL --prefill N`，输出每批 span 耗时样本与总吞吐，沿用 `xtask::bench_outbox::check_target`）。P11 的 `xtask openapi-client --check`、`xtask release-check`、`xtask zero-python --image <tar>`、client 的 crate 级 `clippy.toml`。P4 的 `billing.session_turn_txn` span。P8 的 `JobScheduler` 注册表访问器与 `AlertType` 全集。P11 的镜像与 Helm PrometheusRule | 各任务第一步用 codegraph 核对真实名字，不存在则登记缺口给所属阶段，不在 P12 发明 |

## 计划裁定（本计划新增，设计无明文处，用户可推翻）

| 编号 | 裁定 | 理由 |
|---|---|---|
| D1 **[设计方决定，控制方裁定方案 B]** | **状态只有一个来源：设计附录 A。** parity 只读设计 Markdown，台账只做"行到测试"的证据映射。附录 A.3 与 A.4.1 中目前是散文、网格或无状态列的清单，由 Task 2a 在设计里改成带 key 列与 `状态` 列的表，之后 parity 不再有第二份状态。台账不设 `[[item_status]]`，也没有过渡期 | 设计序言说状态列"在实现过程中维护"，但 A.3.2、A.3.4、A.3.8、A.3.9、A.3.12 是逗号分隔散文，A.3.1 是名称网格，A.3.6、A.3.3.1、A.3.10、A.3.3 的表头与表数各不相同，两处各写一份会漂移 |
| D2 **[设计方决定]** | **行 id 文法**（抽取器唯一产生，台账只引用）：A.1 为 `A1:<provider>`。A.2 为 `A2-g<NN>:<方法> <旧路径>`，`NN` 是能力域在附录 A.2 中的出现序号（沿用 P1 D24 与 P5 的 `A.2-gNN` 记法）。A.3 为 `A3.<节号>:<key 列文本>`。A.4 为 `A4:<旧交付物>`。A.4.1 为 `A41:<SDK 函数列首格>`。§11 场景表为 `S11:<首列文本>`。key 列在其表内必须唯一，Task 2a 保证 | 设计没有行号，按内容寻址比按序号稳定 |
| D3 **[设计方决定]** | **evidence 记录**：`kind ∈ {replay, live, local, sdk, bench, drill, rehearsal}`，`fresh ∈ {hours72, days7}`（设计 §11 分层门禁的 72 小时与 7 天，见 D12），`license_gate: bool`（该证据是否含授权开关用例，见 R10）。`replay`、`live`、`local`、`sdk` 列 test id，`bench`、`drill`、`rehearsal` 列产物路径并要求其源码 tip 有效（D10）。域选择器 `A2-gNN:*` 只允许在 A.3、A.4、A.4.1 与 §11 场景行使用，且必须填 `reviewer` 与 `note`，`cutover` 下 **A.1 与 A.2 禁用选择器**，必须逐行列出 | 908 行的粗粒度证据无法由机器判断是否真覆盖，A.1 与 A.2 占全部行的绝大部分，逐行列出可以由脚本生成列表文本，但列表本身进仓库受棘轮保护 |
| D4 **[设计方决定，控制方裁定]** | **两个门禁档位，没有豁免。** `--profile rc` 只报告 open 行，不因 open 行失败，结构性问题（R1、R3、R4、R5、R9、R10、R11）仍然失败。`--profile cutover` 对 open 行也失败，等于设计 §13 门禁 1 的字面要求。没有 `exemptions.toml`。`不适用` 的签字只走 `waivers.toml`（R4），设计 §13 补一句"带审阅理由的不适用须有 waiver 或设计方决定标记"（Task 43 回写） | 设计只有"100% 或不适用"一档，灰度期靠 rc 报告 open 行就够了，豁免会成为绕过门禁的后门 |
| D5 | **严格运行只有一次测试调用。** `xtask release-gate` 先 `cargo test … -- --list` 取全集（不执行测试），再以 `cargo llvm-cov --no-report --profile release-fast --test test_suite` 一次性运行全部测试，之后 `cargo llvm-cov report --json --summary-only` 只读取覆盖率数据，不再运行测试。禁止过滤、`--skip`、多次调用。运行前先删除 `dist/test_suite/skipped.tsv`，运行后该文件存在才是本次产物。`skipped.tsv` 在 `release` 档只允许 adr_010 §2 的机会样本原因行 | `skipped.tsv` 每进程截断，多次调用会丢 skip 记录，陈旧文件会被当成本次产物。覆盖率与功能测试共用一次运行，避免第二次测试调用 |
| D6 | **复用欠账总表既有 G 号，不新开。** 基准环境为 G14，provider 凭证与录制流程为 G16 与 G17（含 P5 的 G22 至 G25），Redis 与 PG 切换为 G7 与 G8，Keycloak 为 G9，Ollama 为 G15。非环境项（CI 平台、日期、名单、窗口）不登记 G 号 | 总表已有这些组，重复登记会使"51 个 skip"的清偿账对不上 |
| D7 **[设计方决定，控制方同意]** | **工具层与运行层分开。** 带 `[运行]` 标记的任务需要 P0 至 P11 全部退出与用户环境，其余任务只需 P8 退出即可开工。Task 43 同步改路线图 P12 的入口句。P4 至 P11 各计划需要加一条"回填台账并以 `xtask parity --profile rc` 为退出项"，清单见本计划报告，由控制方分发 | 路线图 Review Focus 要求每阶段退出时确认本阶段行均有 test id，P12 落地前只有人工核对清单 |
| D8 | **回滚只在 Rust 系统内。** 设计 §13 与 ADR-029 不回退到 Python，任务书的"回滚到旧系统 runbook"改写为：不可回头点之前的中止（流量根本未切换）与之后的三层 Rust 内回滚（版本、能力开关、配置） | 照字面会违反设计的 `[决定]` |
| D9 | **不发明迁移工具。** 设计 §13"上线 [决定：不做迁移，无历史数据]"，新旧并行只存在于上线窗口内的"停止试用中 Python 实例"，没有数据同步、双写与影子流量 | 设计已决定 |
| D10 **[设计方决定，控制方裁定]** | **源码 tip 与产物有效性。** 源码 tip 是最后一次改动源码路径的提交，源码路径为 `crates/`、`xtask/`、`scripts/`、`config/`、`tests/`（不含 `tests/test_suite/fixtures/replay/`）、根 `Cargo.toml`、`Cargo.lock`、`rust-toolchain.toml`、`clippy.toml`。任何产物（压测 verdict、演练记录、回放结果、运行产物）记录其所依据的源码 tip，**有效当且仅当该 tip 与当前 `HEAD` 之间的 diff 只触及 `docs/parity/`、`docs/bench/results/`、`docs/release/`、`tests/test_suite/fixtures/replay/`**。"产物 tip 等于 HEAD"永远不成立（产物自己提交后 HEAD 必变），故不用它。实现为 `xtask::repo::{source_tip, artifact_only_diff}`（Task 5）。写入新 ADR（编号由控制方预分配，P12 自 `adr_050` 起） | 录制样本是数据，各自带批次 tip，若算作源码会使每次新录制都使压测与演练作废 |
| D11 | **GA 版本。** P11 OD-12 把"GA 前全部 `0.y.z`，GA 时 `litellm-client` 为 `1.0.0`，CLI 与 server 同步"交给 P12，由 Task 39b 承接 | 设计 §2.2：client 主版本与 HTTP API 主版本绑定 |
| D12 **[设计方决定，控制方裁定方案 2]** | **canary 就是同一条 release-gate 命令的全量运行。** 夜间作业运行 `xtask release-gate --profile rc`，产物目录 `dist/release/<run-id>/` 含 `list.txt`、`run.txt`、`skipped.tsv`、`report.json`（含 `started_at` 与源码 tip）。切换时的 `release-gate --profile cutover --runs <dir>...` 消费这些产物，要求每个 evidence 的 test id 在至少一次有效运行（D10）中为 `ok`，且该运行不早于 72 小时（`fresh = hours72`）或 7 天（`days7`，batch、fine-tune、video 等有 24 小时窗口的异步族）。每次运行本身都是 `release` 模式全量，缺凭证即失败，所以不存在"canary 通过而 release 运行里 live 缺席"的状态。落地时 7 天档的日程由 U1 的调度决定，24 小时窗口的用例使该类运行只能每周一次，该调度细节记为 [待设计方决定]，回写设计 §11（Task 43） | 设计 §11 的分层门禁与 D5 的"单次全量、缺凭证失败"原先互相冲突 |

## 控制方已裁定的决策（不再讨论）

| 编号 | 裁定 | 落点 |
|---|---|---|
| OD-1 | rc 只报告 open 行，删 `exemptions.toml`，只保留 `waivers.toml` 管"不适用"的签字，设计 §13 补一句 | D4，Task 3、5、6、43 |
| OD-2 | 采用方案 A，工具层提前，同步改路线图入口句 | D7，Task 43 |
| OD-4 | 采用方案 B：带外维护开关（引导配置 `billing.maintenance = true`，数据面实例拒绝新计费调用与恢复重放，`/health/ready` 暴露该状态）加管理 CLI 子命令按原 `operation_id` 与 `event_id` 幂等导入（权限 `billing_admin`），解除即去掉开关重新部署并写审计。实现归 P2 与 P10（由控制方同步到 P10 计划），P12 只写验收用例 | Task 36 |
| OD-6 | 同意，复用既有 G 号 | D6 |
| OD-8 | 同意，值守周期 14 个日历天，基线文件每个阈值给"常态值"与"值守值"，值守值为常态的一半（用户确认） | Task 38 |
| OD-9 | 随 D12 解决 | D12 |
| OD-10 | 采用方案 A（报告与记录进仓库），加提交作者校验：waiver 的 `approver` 必须在 `docs/parity/approvers.toml`（U6 名单）内，且引入该条目的提交作者不得等于 `proposer`。**[用户裁定 2026-12-05：ruling 57]** 名单只有一人时，该人可同时是 proposer、approver 与引入提交的作者（`Approvers::holds_every_role`） | Task 6 |

## 开放决策

| 编号 | 决策点 | 方案 | 推荐与理由 |
|---|---|---|---|
| OD-3 **[开工前须问用户]** | CI 平台与 runner（仓库中没有任何 CI 配置） | A：先只交付平台无关的 `xtask release-gate` 与作业说明，平台确定后再加配置。B：用户指定平台后在 Task 11 追加配置 | 推荐 A。设计只要求"CI 中的 `xtask zero-python`"，没有指定平台。Linux x86_64 runner 是 G7、G8 与 `/proc` 采样的前提 |
| OD-5 **已决定 [用户裁定 2026-12-05：RTO 按建议值冻结]（用户裁定 2026-12-05 第 64 条）** | §13.1"RTO 目标，计划阶段按环境冻结"的取值 | 建议值：PG 120 s（等于现有 `billing.pg_failover_rto` 默认值），Redis 全丢后 30 s 内 ready。实例重新调度的恢复由 G8 的 2 s 启动门槛覆盖，不另设数值 | 已冻结于设计 §13.1：PG 120 s、Redis 全丢后 30 s 内 ready、实例由 G8 的 2 s 启动门槛覆盖；Task 31 与 32 按冻结值断言；以后改数需同步改配置默认值与 `lease_ttl > pg_failover_rto` 校验 |
| OD-7 **已决定（用户裁定 2026-12-05 第 58、66 条）** | 对等冻结日与目标切换日 | 回放录制窗口必须落在切换日前 90 天内、冻结日之后（adr_010 §3，路线图 P12）。需要用户给两个日期，计划据此倒排 Task 29。用户已决定切换前必须补验 Keycloak 与 Ollama 相关 live 用例（Task 40b），补验所需时间计入倒排 | 无日期则 Task 29 只交付排期公式与检查，不排日历。**[用户裁定 2026-12-05：T_review 5 天，T_live 7 天]**：冻结日 2026-12-31、切换日 2027-01-29（第 58 条），日历已在 `docs/release/replay-schedule.md` 的"Dated schedule"一节按 UTC 求值：批次最早开始 2026-12-31，最晚结束 2027-01-21，同凭证最长链 `T_record` 不超过 21 天，Keycloak 与 Ollama 补验最迟 2027-01-22 开始 |

## 用户需提供（P12 全部运行层任务的前提）

| 编号 | 内容 | 用途 |
|---|---|---|
| U1 | CI 平台与 Linux x86_64 runner，夜间 canary 的调度（**开工前须问用户**） | 严格模式作业、G7 与 G8 采样、D12 的 canary |
| U2（G14） | adr_007 §2 的基准环境：2 台网关、PgBouncer、PG 主与同步备（各 8 vCPU 64 GiB）、Redis 3 主 3 从、mock 上游机、16 vCPU 压测机，以及 `k6`、`sockperf`、`memtier_benchmark`、`pgbench`、OTel Collector | Task 23、24 |
| U3（G16、G17、P5 的 G22 至 G25） | 预发环境与全部 provider 凭证、录制审阅人、provider 用量导出（O2） | Task 28、29 |
| U4（G7、G8） | 一次性的主备 PG 与 Redis Cluster 及其切换命令 | Task 31 至 35 |
| U5 | 夜间 canary 的凭证与预算（**开工前须问用户**） | D12 |
| U6 | 录制人、审阅人、批准人名单（三者两两不同），写入 `docs/parity/approvers.toml`（**开工前须问用户**）。**[用户裁定 2026-12-05：ruling 57]** 用户是每个角色的唯一批准人，`approvers.toml` 只列用户一人，单人名单下允许一人兼任全部角色（adr_050 决定 7）；各 waiver 行仍待用户逐行批准 | adr_010 §3、§7，Task 6 |
| U7 | 对等冻结日与目标切换日（**已答复**：用户裁定 2026-12-05 第 58 条给出两个日期，第 66 条给出 `T_review` 5 天与 `T_live` 7 天）。**[用户裁定 2026-12-05：ruling 58]** 2026-12-31 与 2027-01-29 | OD-7 |
| U9 | 上线维护窗口与通知渠道 | Task 39 |
| U10（G9、G15） | Keycloak 26 与 JDK 21、Ollama 与模型的补验环境，**切换前由用户提供，可提前**。用户已决定不接受"用户没装"作为不适用 | Task 40b |

零 Python 镜像扫描不需要容器运行时：P11 Task 34 的 `xtask zero-python --image <tar>` 直接读 OCI 或 docker save 的 tar，tar 来自 P11 的构建产物，故没有 U8。

## 文件结构

```
xtask/
├── Cargo.toml                                  # Task 1（新增 serde、toml、jiff）
├── bench/mixed.js                              # Task 16（G1 混合场景）
├── bench/conditional.js                        # Task 17
└── src/
    ├── main.rs, lib.rs                         # 每个新子命令改（共享文件）
    ├── parity/{mod.rs, rows.rs, ledger.rs, results.rs, gate.rs, ratchet.rs}   # Task 1 至 6（2a 为设计回写）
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
├── parity/{ledger.toml, waivers.toml, approvers.toml, live_debts.toml, coverage_exceptions.toml, alert_baseline.toml}   # Task 3、6、10、38、40b、42
├── bench/{p12-gates-template.md, results/<date>/…}                        # Task 22 至 24
├── release/{ci-jobs.md, dr-drills.md, cutover-runbook.md, go-live-checklist.md, oncall-handbook.md, cleanup-attestation.toml, rc/<date>/report.json}   # Task 9、11、31 至 41
└── adrs/                                       # Task 24、43（新 ADR，编号由控制方定）
```

## 并行性与共享文件冲突清单

Part A（Task 0 至 11）内部串行：2a 先于 2，5 依赖 1 至 4，6 依赖 5，8 依赖 5 与 7，9 依赖 8。Part B 的纯 xtask 任务（12、13、18、20、21、22）与 Part A 互不依赖，可并行开发但**同一时刻只有一个编译**。14 依赖 12 的迁移已合入（同改 `bench_hot_account.rs`）。Part C 的 25、26 依赖 Task 1 的抽取器（waiver anchor 校验）。Part D 的 30 先于 31 至 35。Part E 的 37、38 独立，39 依赖 9、21、26、31 至 35 的产物格式。Task 42 系列依赖 5，且应在各阶段的验收行回写之后做。

共享文件（并行时按"取并集"合并）：`xtask/src/{main.rs, lib.rs}`、`xtask/Cargo.toml`、`tests/test_suite/{Cargo.toml, src/lib.rs, suite/main.rs, suite/xtask/mod.rs}`、`tests/test_suite/bin/bench_hot_account.rs`（Task 12、14 同改，串行）、`docs/superpowers/live-acceptance-register.md`、`tests/test_suite/ENVIRONMENT.md`、路线图。P9、P10、P11 同期也会改 `suite/main.rs` 与 `Cargo.toml`，冲突时取并集。`xtask/src/release.rs`（本计划）与 P11 的 `xtask/src/release_check.rs` 同名邻近，两者是不同模块，`release-gate` 只调用 `release-check` 子命令，不引用其内部符号。`xtask/src/repo.rs` 由 Task 5 增加函数。设计附录 A 的行状态由各阶段回写，P12 的 Task 2a 把 A.3 与 A.4.1 改成带状态列的表，此后只在 waiver 流程批准的"不适用"转换时才改行。

---

## Part A：parity 台账与严格发布模式

### Task 0: 开工前检查点（只提问，不产生提交）

- [ ] **Step 1: 向用户提问并记录答复**（一次只问一个，按此顺序）：U1 与 OD-3（CI 平台与 runner、夜间 canary 调度），U7 与 OD-7（对等冻结日与目标切换日），U6（录制人、审阅人、批准人名单，写入 Task 3 的 `docs/parity/approvers.toml`），U5（canary 凭证与预算）。未答复的项，依赖它的任务保持阻塞并在任务报告中列出，不得替用户决定。

### Task 1: 附录 A.1 与 A.2 行抽取器

**Files:**
- Create: `xtask/src/parity/{mod.rs, rows.rs}`
- Modify: `xtask/src/lib.rs`（`pub mod parity;`）、`xtask/Cargo.toml`（新增 `serde`、`toml`、`jiff`，当前 `xtask/Cargo.toml` 没有它们，沿用 workspace 已定义的版本，新增到 workspace 的依赖取最新稳定且发布满两周的版本）
- Test: `tests/test_suite/suite/xtask/parity.rs`（新建，并在 `suite/xtask/mod.rs` 登记）

**Interfaces:**
- Produces（供 Task 2、3、5、6）：
  - `parity::rows::RowStatus { NotStarted, InProgress, Accepted, NotApplicable, ToVerify }`，`RowStatus::parse(cell: &str) -> Result<(RowStatus, Option<String>), XtaskError>`（取单元格首个词，`不适用（理由）` 的括号内为理由，取值词只有设计序言列出的五个）。
  - `parity::rows::RowId(pub String)`，`Row { pub id: RowId, pub status: (RowStatus, Option<String>), pub reason_cell: Option<String>, pub enterprise: bool, pub credentials_ready: Option<bool>, pub marker: bool }`（`marker` 为状态格含 `[设计方决定` 或 `[用户决定` 标记）。每个设计行必有状态，没有状态列的表在 Task 2a 之后不存在。
  - `parity::rows::Inventory { pub rows: Vec<Row>, pub a2_domain_counts: Vec<(u8, usize)>, pub baseline_commit: String }`。
  - `parity::rows::extract_a1_a2(design: &str) -> Result<Inventory, XtaskError>`。

- [x] **Step 1: 写失败测试**（读真实设计文件 `docs/superpowers/specs/2026-10-31-rust-rewrite-design.md`，断言对设计**结构**而非写死的数字，设计被各阶段回写后仍成立）：`parity::a1_rows_equal_the_table_rows_and_family_counts_equal_the_design_statement`（A.1 表行数等于"215 个 provider 逐行列出"一句里的数，各家族计数等于"家族统计"一句里的数）、`parity::a1_non_provider_entries_are_not_counted_as_providers`、`parity::a2_domains_are_the_headings_that_state_a_count_and_do_not_say_not_counted`（域标题须含"（N 条"且不含"不计入总数"，因此"源码中定义但未接入 app 的路由（30 条，不计入总数…）"与"运行时注册路由（不计入总数）"不是域）、`parity::a2_each_domain_row_count_equals_its_heading_count_and_the_sum_equals_the_a2_preamble`（总和等于 A.2 导语"共 N 条已接入 app 的路由"的 N）、`parity::a2_row_ids_are_unique`、`parity::a2_first_domain_is_chat_and_last_is_health_and_numbers_follow_heading_order`、`parity::a2_enterprise_rows_equal_the_preamble_statement`、`parity::a2_trailing_sections_are_excluded_from_the_domain_rows`、`parity::status_parse_takes_the_leading_word_and_the_reason_in_parentheses`、`parity::baseline_commit_is_the_one_the_design_names`（序言与 §13 所写的对等基线提交）。
- [x] **Step 2: 运行确认失败**：`cargo test --profile release-fast --test test_suite xtask::parity`，期望因 `xtask::parity` 不存在而编译失败。
- [x] **Step 3: 实现** `extract_a1_a2`。逐行扫描 Markdown，`### A.1` 到 `### A.2` 之间取表格行（第一格去反引号为 provider，倒数第一格为状态，倒数第二格为"凭证就绪"）。`### A.2` 下 `#### ` 标题含"（N 条"且不含"不计入总数"者为能力域，按出现序给 `NN`。行 id 按 D2。
- [x] **Step 4: 运行确认通过**，同一过滤。
- [x] **Step 5: 提交** `feat(xtask): extract appendix a1 and a2 rows for the parity gate`。

### Task 2a: 设计回写，把附录 A.3 与 A.4.1 的清单改成带 key 列与状态列的表（控制方裁定方案 B）

**Files:**
- Modify: `docs/superpowers/specs/2026-10-31-rust-rewrite-design.md`（附录 A.3.1 至 A.3.13.9、A.4.1）
- Test: `tests/test_suite/suite/xtask/parity.rs`

**Interfaces:**
- Produces（供 Task 2、5）：附录 A.3 与 A.4.1 的每个清单都是一张 Markdown 表，**第一列是节内唯一的 key**，含 `状态` 列（取值同 A.1 序言），`不适用` 行带理由格，每节开头有一句"共 N 项"。现状（起草时核对）：A.3.1 是 4 列名称网格，A.3.2、A.3.4、A.3.8、A.3.9、A.3.12 是逗号分隔散文或表外清单，A.3.3 有两张表（首列同名、状态表首列是合并名），A.3.3.1 表头是 `编号`，A.3.6 表头是 `类别|项`，A.3.10 有两张表（22 行任务表无状态、状态表只有 5 行），A.3.11 的列是 `处理`，A.3.13.x 的列是 `阶段`，A.4.1 无状态列。

- [x] **Step 1: 先记录现状**：对每个小节记下当前形态与项数（任务报告里列表），A.3.2 以设计所述 64 个 guardrail 名、A.3.8 以设计所述 27 个告警类型加 `ops_*` 项为准，核对时以设计正文为准，不靠记忆。
- [x] **Step 2: 写失败测试**：`parity::every_a3_section_is_a_table_with_a_unique_key_column_and_a_status_column`、`parity::every_a3_section_states_its_item_count_and_the_table_has_that_many_rows`、`parity::a4_1_rows_have_a_status`、`parity::no_a3_section_is_prose_or_a_grid`。运行确认失败（过滤 `xtask::parity`）。
- [x] **Step 3: 改设计**：把每个清单改成表。A.3.3 合并两张表为 `旧 hook | 旧行为 | 新归属 | 新行为 / 差异 | 状态`，A.3.10 合并为一张 22 行表（带 `状态` 与 `依据`），A.3.6 改成 `项 | 类别 | 状态`，A.3.1 网格改成每名一行，其余按此。状态按设计 §13 规则填：设计里各阶段已回写的状态原样保留，其余按所属阶段计划的进度填 `未开始` 或 `实现中`，**不得新增 `已验收`**。`不适用` 只能保留设计已决定的，并带理由与 `[设计方决定…]` 标记，设计没有决定过的不得自行标 `不适用`。
- [x] **Step 4: 运行确认通过并提交** `docs(design): turn the appendix a3 and a4.1 lists into keyed status tables`。

### Task 2: A.3、A.4、A.4.1 与 §11 场景表行抽取器

**Files:**
- Modify: `xtask/src/parity/rows.rs`
- Test: `tests/test_suite/suite/xtask/parity.rs`

**Interfaces:**
- Consumes: Task 1 的 `Row`、`RowId`、`RowStatus`，Task 2a 的表形态。
- Produces: `rows::extract_a3_a4(design: &str) -> Result<Vec<Row>, XtaskError>`（`A3.<节号>:`、`A4:`、`A41:`，状态一律来自表的 `状态` 列）；`rows::extract_s11(design: &str) -> Result<Vec<Row>, XtaskError>`（§11"集成与故障注入"表，`S11:` 前缀，该表没有状态列，状态由台账 evidence 是否存在推出，故 `Row.status` 为 `NotStarted`，由 Task 5 的 R3 处理）。

- [x] **Step 1: 写失败测试**：`parity::a3_section_row_counts_equal_the_counts_each_section_states`（A.3.1 的 56 个可注册名、A.3.2、A.3.4、A.3.5、A.3.8、A.3.10 等以各节自述的"共 N 项"为准，不写死数字）、`parity::a3_3_1_cases_carry_status_from_the_design`、`parity::a4_and_a4_1_rows_are_extracted_with_their_status_cells`、`parity::s11_table_rows_are_extracted_and_ids_are_unique`、`parity::every_extracted_id_has_a_known_prefix`、`parity::a3_row_ids_are_unique_across_sections`。
- [x] **Step 2: 运行确认失败**，过滤 `xtask::parity`。
- [x] **Step 3: 实现** 两个函数。表头识别以 Task 2a 约定的 key 列与 `状态` 列为准，遇到不符合约定的表报错而不是跳过。`[ENT]` 后缀保留在 id 外、记 `enterprise`。
- [x] **Step 4: 运行确认通过**。
- [x] **Step 5: 提交** `feat(xtask): extract appendix a3, a4 and the section 11 matrix rows`。

### Task 3: 台账 schema 与加载器

**Files:**
- Create: `xtask/src/parity/ledger.rs`、`docs/parity/ledger.toml`（只含 `[meta]`，条目由 Task 42 系列回填）、`docs/parity/waivers.toml`（空表头）、`docs/parity/approvers.toml`（Task 0 取得的 U6 名单）
- Modify: `xtask/src/parity/mod.rs`
- Test: `tests/test_suite/suite/xtask/parity.rs`

**Interfaces:**
- Produces:
  - `ledger::EvidenceKind { Replay, Live, Local, Sdk, Bench, Drill, Rehearsal }`、`ledger::Freshness { Hours72, Days7 }`。
  - `ledger::Evidence { pub id: String, pub rows: Vec<String>, pub tests: Vec<String>, pub artifact: Option<String>, pub kind: EvidenceKind, pub fresh: Freshness, pub license_gate: bool, pub reviewer: Option<String>, pub note: Option<String> }`。
  - `ledger::Waiver { pub row: String, pub reason: String, pub proposer: String, pub approver: String, pub anchor: String }`、`ledger::Approvers(pub Vec<String>)`。
  - `ledger::Ledger { pub meta_baseline: String, pub evidence: Vec<Evidence> }`，`Ledger::load(path: &Path) -> Result<Ledger, XtaskError>`；`load_waivers`、`load_approvers` 同形。
  - `Ledger::expand(&self, inventory_ids: &BTreeSet<String>) -> Result<BTreeMap<String, Vec<&Evidence>>, XtaskError>`（展开 `A2-gNN:*` 选择器，未知行 id 与无 reviewer 的选择器报错）。

- [x] **Step 1: 写失败测试**：`parity::ledger_rejects_unknown_row_ids`、`parity::selector_without_reviewer_is_rejected`、`parity::selector_expands_to_every_row_of_the_domain`、`parity::bench_evidence_requires_an_artifact_and_replay_evidence_requires_tests`、`parity::duplicate_evidence_ids_are_rejected`、`parity::waiver_with_equal_proposer_and_approver_is_rejected`。夹具是测试自建的小 TOML 与真实抽取的 id 集合。
- [x] **Step 2: 运行确认失败**。
- [x] **Step 3: 实现** 上述类型与 `load`（`serde` 加 `toml`，`deny_unknown_fields`）。TOML 形态：`[meta] baseline = "a713ed6bab"`、`[[evidence]]`。
- [x] **Step 4: 运行确认通过**。
- [x] **Step 5: 提交** `feat(xtask): add the parity ledger schema and loader`。

### Task 4: libtest 与 skipped.tsv 解析

**Files:**
- Create: `xtask/src/parity/results.rs`、`tests/test_suite/fixtures/xtask/libtest_list.txt`、`tests/test_suite/fixtures/xtask/libtest_run.txt`（真实输出，同目录 `SOURCE.md` 记录命令、日期与 tip SHA）
- Test: `tests/test_suite/suite/xtask/parity.rs`

**Interfaces:**
- Produces:
  - `results::TestOutcome { Ok, Failed, Ignored }`。
  - `results::Run { pub listed: BTreeSet<String>, pub outcomes: BTreeMap<String, TestOutcome>, pub skipped: Vec<SkipRow> }`，`SkipRow { pub test: String, pub reason: String }`。
  - `results::parse_list(text: &str) -> BTreeSet<String>`（取 `<id>: test` 行）、`results::parse_run(text: &str) -> Result<BTreeMap<String, TestOutcome>, XtaskError>`（取 `test <id> ... ok|FAILED|ignored` 行）、`results::parse_skipped(tsv: &str) -> Result<Vec<SkipRow>, XtaskError>`、`results::load(list: &Path, run: &Path, skipped: Option<&Path>) -> Result<Run, XtaskError>`（`skipped` 缺失表示本次运行没有 skip 行，由 release-gate 先删除旧文件保证，D5）。
  - 信息行白名单：`running N tests`、`test result: …`、`failures:` 块与其下的失败输出，以及 libtest 对慢用例输出的 `test <id> has been running for over 60 seconds`。live、drill 与 k6 用例必然触发后者，它是信息行，**不是**未识别的 test 行，不影响该用例随后出现的 `... ok`。

- [x] **Step 1: 生成夹具**：对一个小过滤（如 `harness::`）真实运行 `cargo test --profile release-fast --test test_suite harness:: -- --list` 与不带 `--list` 的运行，输出存入 `fixtures/xtask/`，`SOURCE.md` 记录命令、日期、`git rev-parse HEAD`。
- [x] **Step 2: 写失败测试**：`parity::list_parser_reads_every_harness_test_id`、`parity::run_parser_maps_ok_failed_and_ignored`（FAILED 行以单行内联文本验证解析器，它不冒充任何运行结果）、`parity::slow_test_notice_lines_are_informational_and_the_final_ok_still_counts`（`test x has been running for over 60 seconds` 后接 `test x ... ok`，结果为 `Ok`）、`parity::a_truly_unrecognised_test_line_is_an_error`、`parity::skipped_parser_splits_test_and_reason_on_the_first_tab`、`parity::ignored_and_filtered_out_tests_are_not_passes`（被 filtered out 的 id 不在 `outcomes` 中）。
- [x] **Step 3: 运行确认失败**。
- [x] **Step 4: 实现** 四个解析函数与 `load`。
- [x] **Step 5: 运行确认通过并提交** `feat(xtask): parse libtest list, run output and skipped.tsv`。

### Task 5: parity 门禁评估、源码 tip 与 `xtask parity`

**Files:**
- Create: `xtask/src/parity/gate.rs`
- Modify: `xtask/src/repo.rs`（`source_tip`、`artifact_only_diff`）、`xtask/src/main.rs`（子命令 `parity`）、`xtask/src/parity/mod.rs`
- Test: `tests/test_suite/suite/xtask/parity.rs`

**Interfaces:**
- Consumes: Task 1 至 4。
- Produces:
  - `repo::source_tip(root: &Path) -> Result<String, XtaskError>`（最后一次改动 D10 源码路径的提交）、`repo::artifact_only_diff(root: &Path, from: &str, to: &str) -> Result<bool, XtaskError>`（`from` 与 `to` 之间的 diff 只触及 D10 允许的产物路径）。
  - `gate::Profile { Rc, Cutover }`。
  - `gate::ParityFinding { pub rule: ParityRule, pub row: Option<String>, pub detail: String, pub blocking: bool }`，`gate::ParityRule { R1MissingStatus, R2NotAccepted, R3EvidenceMissing, R3TestNotPassed, R4ReasonMissing, R4ReasonPlaceholder, R4NoWaiver, R5Orphan, R6Stale, R7CredentialsNotReady, R8Ratchet, R9Counts, R10EnterpriseGate, R11SelectorNotAllowed }`（与 `xtask::replay::{Finding, Rule}` 重名，故前缀 `Parity`）。
  - `gate::RunArtifact { pub run: Run, pub started_at: jiff::Timestamp, pub source_tip: String, pub tip_valid: bool }`。
  - `gate::Report { pub findings: Vec<ParityFinding>, pub accepted: usize, pub not_applicable: usize, pub open: Vec<String>, pub coarse_rows: Vec<String> }`。
  - `gate::evaluate(inv: &[Row], ledger: &Ledger, waivers: &[Waiver], approvers: &Approvers, runs: &[RunArtifact], profile: Profile, as_of: jiff::Timestamp) -> Report`。
  - CLI：`xtask parity --profile rc|cutover --design <path> --ledger <path> --runs <dir>... [--against <rev>] [--rc-report <file>] [--out <file>]`，退出码 0 通过、1 有阻塞 finding、2 用法错误。

规则：R1 每个设计行有状态（Task 2a 之后恒成立，作为哨兵）。R2 `rc` 下 `未开始`、`实现中`、`待核实` 只列入 `open`，`blocking = false`，`cutover` 下 `blocking = true`。R3 `已验收` 行至少一条 evidence，每个 test id 必须在某次**有效**运行（`tip_valid`）的 `listed` 中且 `outcomes` 为 `Ok`、不在该运行的 `skipped` 中，`Bench`、`Drill`、`Rehearsal` 的产物须存在且其源码 tip 有效（D10）。R4 `不适用` 行：读设计的理由格（A.1、A.2 为状态格括号内文本，A.3、A.4、A.4.1 为 `依据` 或 `理由` 列），为空或只含占位字面量（`附理由`、`理由`、`待补`、`TBD`、`无`、`同上`、`n/a`、`-`）则 `R4ReasonMissing` 或 `R4ReasonPlaceholder`，括号内非空不等于有理由。**凡 `不适用` 行，无论设计状态由谁写**，须满足二者之一：`waivers.toml` 有该行的记录（`approver != proposer`，`approver` 在 `approvers.toml` 内，作者校验见 Task 6），或状态格带 `[设计方决定` 或 `[用户决定` 标记，否则 `R4NoWaiver`。R5 evidence 引用的行必须存在。R6 evidence 的 `fresh` 要求引用的运行 `started_at` 距 `as_of` 不超过 72 小时或 7 天（D12）。R7 A.1 行 `已验收` 要求"凭证就绪"为是，且（P5 交付后）`provider_ledger.toml` 对应行为 `implemented`。R9 计数核对：行集合与设计序言所述计数一致（A.1 的 215 类数字取自设计原文而不是本计划），基线提交与设计一致。R10 `enterprise = true` 的 `已验收` 行，其 evidence 中至少一条 `license_gate = true`（设计 §2.1 第 4 项：企业能力按授权开放，须含授权开关用例）。R11 `cutover` 下 A.1 与 A.2 行不得经选择器取得 evidence。

- [x] **Step 1: 写失败测试**：`parity::accepted_row_without_evidence_fails`、`parity::accepted_row_with_unlisted_test_id_fails`、`parity::accepted_row_whose_test_is_missing_from_the_list_fails`、`parity::accepted_row_whose_test_is_in_skipped_fails_even_when_outcome_is_ok`、`parity::not_applicable_with_an_empty_or_placeholder_reason_fails`（`不适用（附理由）` 必须失败）、`parity::not_applicable_without_waiver_or_design_marker_fails_even_from_not_started`、`parity::not_applicable_with_a_valid_waiver_passes`、`parity::rc_reports_open_rows_without_failing`、`parity::cutover_fails_on_open_rows`、`parity::run_evidence_is_stale_at_73_hours_and_valid_at_71`、`parity::run_with_an_invalid_source_tip_is_not_evidence`、`parity::artifact_tip_is_valid_when_only_artifact_paths_changed_since`、`parity::artifact_tip_is_invalid_when_a_crate_file_changed`（真实临时 git 仓库，位于 `dist/test_suite/`）、`parity::a1_accepted_row_with_credentials_not_ready_fails`、`parity::enterprise_row_without_a_license_gate_evidence_fails`、`parity::selector_for_an_a2_row_is_refused_in_cutover`、`parity::s11_rows_need_evidence_like_any_other_row`、`parity::report_lists_coarse_selector_rows`、`parity::empty_ledger_on_the_real_design_reports_every_non_accepted_row_open`（真实设计文件，期望 `cutover` 退出码为 1）。
- [x] **Step 2: 运行确认失败**。
- [x] **Step 3: 实现** `source_tip`、`artifact_only_diff`（经 `git` 命令，沿用 `xtask::repo` 的调用方式）、`evaluate` 与 CLI。报告以 JSON 写 `--out`，同时向 stdout 打印 `rule row detail` 行。
- [x] **Step 4: 运行确认通过**。
- [x] **Step 5: 提交** `feat(xtask): add xtask parity with rc and cutover profiles and the source tip rule`。
- **实现期回写（2026-12-06，lane parity-s11，审计 P0-1）**：原实现把 §11 行一律抽成 `未开始`，`evaluate` 不读 evidence 就记 R2，`cutover` 永远不能通过，§11 evidence 的 test id 也从不校验。现为：§11 行的状态是 `RowStatus::FromEvidence`（没有状态格可解析成它）；台账无 evidence 时为 open（R2，`cutover` 阻塞、`rc` 只报告）；有 evidence 时按"已验收"走 `accepted_findings`，test id 须在有效运行中通过（R3）、在新鲜窗口内（R6），产物须有效（R3），`[ENT]` 行须有 `license_gate`（R10），evidence 不能凭文本使行通过；棘轮把基线台账有 evidence 的 §11 行视为已验收，丢掉全部 evidence 或任一 test id 即 R8。R9 新增 A.1 计数核对：抽取器读 A.1 序言"其中 N 个 provider 逐行列出"（缺此句即抽取失败），与 `A1:` 行数比较。用例：`parity::gate_rules::{s11_rows_need_evidence_like_any_other_row, s11_evidence_never_passes_a_row_by_its_text_alone, s11_drill_evidence_with_an_invalid_artifact_fails, enterprise_s11_row_needs_a_license_gate_evidence, s11_row_that_loses_its_evidence_or_a_test_fails_the_ratchet_and_gaining_evidence_does_not, s11_drill_evidence_removed_since_the_baseline_fails_the_ratchet, empty_ledger_on_the_real_design_reports_every_non_accepted_row_open, counts_check_flags_an_a1_row_count_that_differs_from_the_design_statement, real_design_and_ledger_pass_every_count_check}`、`parity::a1_stated_provider_count_is_read_from_the_design_and_a_section_without_it_is_an_error`。

### Task 6: 棘轮、waiver 作者校验与 cutover 基线

**Files:**
- Create: `xtask/src/parity/ratchet.rs`
- Modify: `xtask/src/parity/{gate.rs, mod.rs}`、`xtask/src/main.rs`（`--rc-report`）
- Test: `tests/test_suite/suite/xtask/parity.rs`

**Interfaces:**
- Consumes: Task 3 的 `Waiver`、`Approvers`，Task 5 的 `gate::evaluate`。
- Produces: `ratchet::load_at(root: &Path, rev: &str, rel: &str) -> Result<String, XtaskError>`（经 `git show <rev>:<rel>`）；`ratchet::introducing_author(root: &Path, rel: &str, key: &str) -> Result<String, XtaskError>`（引入该条目的最早提交的作者）；`ratchet::compare(base: &Ledger, head: &Ledger, base_rows: &[Row], head_rows: &[Row]) -> Vec<ParityFinding>`（`R8Ratchet`）；`ratchet::RcReport { pub source_tip: String, pub head_at_report: String }`，`ratchet::load_rc_report(path: &Path) -> Result<RcReport, XtaskError>`。

规则：（a）相对基线，任何在基线中为 `已验收` 的行，若 evidence 的 test id 集合缩小、或被移出设计，`R8Ratchet`，不接受 waiver 以外的理由，`waivers.toml` 同受棘轮约束，不能删除条目。（b）**cutover 不接受调用者给的 `--against`**：必须传 `--rc-report`，基线取该报告记录的 `head_at_report` 处的台账与设计行，且 `head_at_report` 必须是当前 `HEAD` 的祖先，否则失败。`rc` 档可选 `--against <rev>`。这样 `--against HEAD` 无法使棘轮失效。（c）waiver 校验：`approver` 在 `approvers.toml` 内，且 `introducing_author` 不等于 `proposer`。`不适用` 的转换由 Task 5 的 R4 统一约束，不在棘轮里重复判定。

- [x] **Step 1: 写失败测试**（在 `dist/test_suite/` 下用真实 `git init` 的临时仓库提交两版台账）：`parity::shrunk_evidence_against_the_rc_head_fails`、`parity::cutover_requires_an_rc_report`、`parity::cutover_has_no_against_argument_and_uses_the_rc_report_head`、`parity::rc_report_head_that_is_not_an_ancestor_of_head_fails`、`parity::against_head_in_rc_is_a_noop_and_never_accepted_in_cutover`、`parity::waiver_introduced_by_its_proposer_is_rejected`、`parity::approver_outside_the_approvers_list_is_rejected`、`parity::removed_waiver_entry_fails`、`parity::added_evidence_never_fails_the_ratchet`。
- [x] **Step 2: 运行确认失败**。
- [x] **Step 3: 实现**，把 R8 与 waiver 校验接入 `gate::evaluate`。
- [x] **Step 4: 运行确认通过**。
- [x] **Step 5: 提交** `feat(xtask): add the parity ratchet and waiver author checks`。

### Task 7: `live::skip_opportunistic` 与测试源码守卫

**Files:**
- Create: `xtask/src/strict_scan.rs`
- Modify: `tests/test_suite/src/live.rs`、`xtask/src/main.rs`（`strict-scan`）、`xtask/src/lib.rs`
- Test: `tests/test_suite/suite/xtask/strict_scan.rs`（新建并登记）、`tests/test_suite/suite/harness.rs`（追加）

**Interfaces:**
- Produces:
  - `live::skip_opportunistic(test: &str, skip_log: &Path) -> Result<(), SupportError>`（**新增**，写 `<test>\tmissing: no opportunistic sample (adr_010 §2)`，不分模式。第一步用 codegraph 核对 P3 Task 35 是否已落地同义函数，已有则复用并不新增）。
  - `strict_scan::Violation { pub path: PathBuf, pub line: usize, pub rule: ScanRule }`，`ScanRule { IgnoreAttribute, DirectEnvRead, DirectSkipFileWrite, LiveTestWithoutGate }`，`strict_scan::scan(root: &Path) -> Result<Vec<Violation>, XtaskError>`。规则：`tests/test_suite` 与 `xtask` 的 `.rs` 中出现 `#[ignore` 即违规。**任何** `env::var(` 或 `env::var_os(` 调用（不看参数，因此常量间接引用 `PG_ADMIN_VAR` 也被捕获）只允许出现在允许清单内：`tests/test_suite/src/{live.rs, env.rs, sdk.rs}`、`tests/test_suite/bin/bench_hot_account.rs`（约 688 行直接读 `PG_ADMIN_VAR`）、`xtask/src/db.rs`（约 175 行读 `PG_ADMIN_VAR`），其余命中由实现者逐处改为 `live::require` 或加入清单并注明理由，清单以常量形式在 `strict_scan.rs` 内给出。**（复审 2026-12-06b N19 回写）**：needle 加 `env::vars(`、`env::vars_os(`；`crates/` 也按 DirectEnvRead 扫描，只放行 `CRATE_ENV_READS` 所列文件（路径、行数、设计依据），同一文件的读取行数超过登记数时该文件每一处读取都报出。字面量 `skipped.tsv` 只允许出现在 `live.rs`（经 `evaluate` 与 `skip_log()` 写入是合法路径，直接打开该文件写入是违规）。名称含 `_live` 或位于名为 `live` 的模块中的测试函数，函数体内必须出现 `live::`（否则 `LiveTestWithoutGate`）。
  - **残余风险（如实记录）**：suite 里有 67 处 `return;`，无法逐个判定它是否是 live 缺依赖时的提前返回，本扫描不覆盖不带 `_live` 命名、也不在 `live` 模块里的提前返回。补偿：release 运行语义（缺依赖在 `live::*` 处失败）、`LiveTestWithoutGate`、评审时对 `return;` 的审查。

- [x] **Step 1: 写失败测试**：`strict_scan::ignore_attribute_is_rejected`、`strict_scan::env_reads_through_a_constant_are_rejected_outside_the_allowlist`、`strict_scan::allowlisted_files_may_read_the_env`、`strict_scan::skipped_tsv_literal_outside_live_is_rejected`、`strict_scan::a_live_test_without_a_live_call_is_rejected`、`strict_scan::the_real_repository_has_zero_violations`、`harness::skip_opportunistic_writes_the_fixed_reason_in_every_mode`、`harness::record_mode_fails_like_release`（既有用例只覆盖 `Local` 与 `Release`，补 `Record`：缺依赖返回 `SupportError::MissingLiveDependency`）。
- [x] **Step 2: 运行确认失败**。
- [x] **Step 3: 实现** `skip_opportunistic` 与 `scan`（逐行文本扫描，不解析 Rust 语法，行内注释中的命中同样违规以防藏匿）。
- [x] **Step 4: 运行确认通过**。
- [x] **Step 5: 提交** `feat(xtask): add strict scan guards and the opportunistic skip helper`。

### Task 8: `xtask release-gate` 编排与严格运行

**Files:**
- Create: `xtask/src/release.rs`
- Modify: `xtask/src/main.rs`、`xtask/src/lib.rs`
- Test: `tests/test_suite/suite/xtask/release.rs`（新建并登记）

**Interfaces:**
- Consumes: Task 4、5、7，既有 `zero-python`、`deps`、`sqlx-prepare --check`、`replay-scan`，P11 的 `xtask openapi-client --check`（P11 Task 10）、`xtask release-check`（P11 Task 42b 前后落地，名字与参数第一步用 codegraph 核对）、`xtask zero-python --image <tar>`（P11 Task 34）。
- Produces:
  - `release::Stage { Preconditions, Static, Build, StrictRun, Coverage, Parity, StrictScan, ReplayGate, BenchVerdicts, DrillRecords, LiveDebts, ImageScan, Report }`。
  - `release::StageResult { pub stage: Stage, pub ok: bool, pub detail: String }`。
  - `release::plan(profile: Profile) -> Vec<Stage>`、`release::check_test_args(args: &[String]) -> Result<(), XtaskError>`（拒绝 `--skip`、`--exact`、过滤串、`--ignored`、`--include-ignored`）、`release::check_skipped(run: &Run, allowed_reason: &str) -> Vec<ParityFinding>`、`release::path_has_python(path: &OsStr) -> Option<PathBuf>`（扫描 `PATH` 中名为 `python`、`python3`、`python3.*`、`pip`、`pip3` 的可执行文件）。
  - CLI：`xtask release-gate --profile rc|cutover --out dist/release [--runs <dir>...] [--rc-report <file>] [--images <tar>...]`。各阶段失败不中断，全部执行后汇总，任一失败退出码 1。每次运行写 `dist/release/<run-id>/{list.txt, run.txt, skipped.tsv, report.json}`（D12 的 canary 产物形态）。

阶段顺序固定：Preconditions（工作树干净、对子进程强制 `LITELLM_TEST_MODE=release`、取源码 tip 与 `HEAD`、删除陈旧的 `dist/test_suite/skipped.tsv`、核对 `cargo llvm-cov` 版本与 `llvm-tools-preview` 组件已安装，`cutover` 档另加"`PATH` 中没有 python"，对应设计 §11"构建与测试在不含 Python 解释器的镜像中执行"）、Static（`cargo fmt --all -- --check`、`cargo clippy --profile release-fast --workspace --all-targets -- -D warnings`（含 P11 的 client crate 级 `clippy.toml` TLS 禁令）、`xtask sqlx-prepare --check`、`xtask zero-python`、`xtask deps` 单独运行、`xtask replay-scan`、`xtask openapi-client --check`、`xtask release-check`）、Build（`cargo build --profile release-fast --all-features`）、StrictRun（D5）、Coverage（`cargo llvm-cov report`，Task 10）、其余阶段读各自产物。ImageScan 对每个 `--images` 的 tar 运行 `xtask zero-python --image`。LiveDebts 见 Task 40b。

**实现期回写（release-gates，协调者裁定 2026-12-03）**：（a）DrillRecords 阶段读取 `docs/release/drills/<yyyy-mm-dd>.toml`（字段 `source_tip`、`environment`、`date`、`[[drills]] { case, artifact }`，文件名等于 `date`，`artifact` 须是仓库内已提交的文件，未知键拒绝，格式见 `docs/release/drills/README.md`）；`source_tip` 对 HEAD 无效（D10）的记录不覆盖任何用例；`docs/parity/required_drills.toml` 列出须被有效记录覆盖的用例（需一次性环境的三个演练：PG 故障切换、Redis 集群切换、Redis 全损）。缺覆盖在 `cutover` 下阻断、在 `rc` 下只报告；记录格式错误或 artifact 缺失在两档都失败。（b）Parity 与 LiveDebts 阶段把进行中的运行作为证据，起始时间与源码 tip 由门禁自己提供（`report.json` 要到 Report 阶段才写，之前读取它是缺陷）。（c）`xtask live-debts --list` 打印欠账清单。


- [x] **Step 1: 写失败测试**：`release::extra_libtest_arguments_are_refused`、`release::two_test_invocations_are_refused`（`plan` 的结果只有一个 `StrictRun`）、`release::skipped_rows_other_than_the_opportunistic_reason_fail`、`release::an_ok_run_with_a_skipped_row_for_the_same_test_still_fails_parity`、`release::stale_skipped_file_is_removed_before_the_run`、`release::replay_scan_runs_in_every_profile`、`release::stages_run_in_the_documented_order`、`release::mode_variable_is_forced_to_release_for_children`、`release::cutover_precondition_fails_when_python_is_on_path`（已改名为 `xtask::release::cutover_precondition_fails_when_an_interpreter_is_on_the_path`）[closure-docs 2026-12-06，复审 2026-12-06c T15]（测试在 `dist/test_suite/` 建一个含名为 `python3` 的可执行文件的目录并置于 `PATH`）、`release::rc_profile_does_not_require_python_free_path`。
- [x] **Step 2: 运行确认失败**。
- [x] **Step 3: 实现** `plan`、`check_test_args`、`check_skipped`、`path_has_python` 与命令执行（`std::process::Command`，不经 shell）。
- [x] **Step 4: 运行确认通过**。
- [x] **Step 5: 提交** `feat(xtask): add the release gate orchestrator with a single strict test run`。

### Task 9: 发布报告

**Files:**
- Modify: `xtask/src/release.rs`、`xtask/src/main.rs`（`release-report`）
- Test: `tests/test_suite/suite/xtask/release.rs`

**Interfaces:**
- Produces: `release::Report { pub source_tip: String, pub head: String, pub profile: Profile, pub image_digests: Vec<String>, pub config_sha256: Vec<(String, String)>, pub sdk_locks: Vec<(String, String)>, pub catalog_sha256: String, pub stages: Vec<StageResult>, pub totals: Totals, pub skipped: Vec<SkipRow>, pub waivers: Vec<String>, pub n_min: Option<u64>, pub replay_samples: Option<u64>, pub open_rows: Vec<String> }`，`release::write_report(report: &Report, dir: &Path) -> Result<(), XtaskError>`（写 `report.json` 与 `report.md`）。字段对应设计 §11 的"tip SHA、镜像摘要、配置版本、SDK 锁定版本、模型目录版本与每项实际执行结果"。SDK 锁定版本取自 `tests/test_suite/sdk/package-lock.json` 的包名与版本，目录版本取 `crates/infra-catalog/data/model_prices_and_context_window.json`（`xtask/src/main.rs` 的 `CATALOG_TARGET`）的 sha256，xtask 不依赖 test-suite。`rc` 档的报告是 Task 6 `RcReport` 的来源，故含 `source_tip` 与 `head`，并提交到 `docs/release/rc/<date>/report.json`。

- [x] **Step 1: 写失败测试**：`release::artifacts_with_an_invalid_source_tip_are_refused`（产物所记源码 tip 与 `HEAD` 之间的 diff 触及源码路径即拒绝，只触及 D10 产物路径则接受）、`release::dirty_tree_is_refused_in_cutover_profile`、`release::report_carries_every_field_the_design_names`、`release::sdk_lock_versions_come_from_the_lock_file`、`release::report_never_contains_a_database_url_or_secret_pattern`（对输出文本跑 `xtask::replay::scan_bytes`）、`release::rc_report_round_trips_into_the_ratchet_rc_report`。
- [x] **Step 2: 运行确认失败**。
- [x] **Step 3: 实现** `Report` 与 `write_report`，报告 Markdown 末尾列出 waiver 的 `approver`。
- [x] **Step 4: 运行确认通过**。
- [x] **Step 5: 提交** `feat(xtask): add the release report`。

### Task 10: 覆盖率门禁

**Files:**
- Create: `xtask/src/coverage_gate.rs`、`docs/parity/coverage_exceptions.toml`、`tests/test_suite/fixtures/xtask/llvm_cov_summary.json`（真实 `cargo llvm-cov report --json --summary-only` 输出，`SOURCE.md` 记录）
- Modify: `xtask/src/main.rs`、`xtask/src/lib.rs`
- Test: `tests/test_suite/suite/xtask/coverage_gate.rs`（新建并登记）

**Interfaces:**
- Consumes: Task 8 的 StrictRun 以 `cargo llvm-cov --no-report` 运行（D5），覆盖率数据来自 `cargo llvm-cov report`，不是第二次测试运行。前置声明：`cargo-llvm-cov` 与 `llvm-tools-preview` 组件须预装，版本钉死并记入 `docs/release/ci-jobs.md`（Task 11）。
- Produces: `coverage_gate::Thresholds`（设计 §11：`litellm-domain` 100%、`app::admission`、`app::billing`、`app::router` 100%、`litellm-app` 其余 90%）；`coverage_gate::check(summary: &serde_json::Value, thresholds: &Thresholds, exceptions: &[Exception]) -> Vec<ParityFinding>`；`Exception { pub path: String, pub lines: Vec<u32>, pub reason: String }`（P2 E-T25-1 已接受的 9 行例外是首批来源，逐条抄入并引用该裁定）。CLI：`xtask coverage-gate --summary <json> [--exceptions <toml>]`。

- [ ] **Step 1: 生成夹具**：在本仓真实运行 `cargo llvm-cov --no-report --profile release-fast --test test_suite` 后 `cargo llvm-cov report --json --summary-only`，保存输出与 `SOURCE.md`。
- [ ] **Step 2: 写失败测试**：`coverage_gate::domain_below_100_fails`、`coverage_gate::admission_billing_router_modules_must_be_100`、`coverage_gate::other_app_modules_need_90`、`coverage_gate::listed_exception_lines_are_subtracted_and_unlisted_ones_are_not`、`coverage_gate::exception_without_reason_is_rejected`。
- [ ] **Step 3: 运行确认失败，实现，运行确认通过**。
- [ ] **Step 4: 提交** `feat(xtask): add the coverage gate from design section 11`。

### Task 11: CI 作业说明（平台无关）

**Files:**
- Create: `docs/release/ci-jobs.md`
- Test: 无（文档任务，评审按下列条目核对）

- [ ] **Step 1: 写文档**，包含四个作业，每个只写调用的命令与前置环境：`strict-release`（`xtask release-gate --profile cutover --rc-report <file> --runs <dir>...`，Linux x86_64，PG、Redis 与全部 live 变量）、`canary`（每晚运行 `xtask release-gate --profile rc`，D12：与 strict-release 是同一条命令的全量运行，产物目录保留不少于 7 天，调度由 U1 决定）、`record`（`LITELLM_TEST_MODE=record`，同样严格，产物是回放样本，不是门禁作业）、`pre-commit`（`xtask zero-python --staged`、`xtask strict-scan`）。写明 `record` 与 `release` 的区别：前者运行 live 并保存出站请求与原始上游响应，后者读回放。写明 `cargo-llvm-cov` 与 `llvm-tools-preview` 的钉死版本、"不得为让作业变绿而给 `release-gate` 加参数"、7 天档日程为 [待设计方决定]（D12）。
- [ ] **Step 2: 若 OD-3 已选 B**，追加平台配置文件，并在文档注明文件位置。未选则本步跳过，文档开头注明"平台待用户指定（OD-3）"。
- [ ] **Step 3: 提交** `docs(release): describe the strict release, canary and record jobs`。


## Part B：压测与性能（adr_007 G1 至 G9）

### Task 12: 把 `Calibration`、`Attestation`、`ENVELOPE` 迁到 `xtask::gates`

**Files:**
- Create: `xtask/src/gates/{mod.rs, calibration.rs}`
- Modify: `tests/test_suite/bin/bench_hot_account.rs`（删除私有的 `Primitive`、`Calibration`、`Host`、`NetworkFacts`、`GatewayFacts`、`PgBouncerFacts`、`PostgresFacts`、`RedisFacts`、`Attestation`、`ENVELOPE` 及其 impl，改用 `xtask::gates::calibration`）、`xtask/src/lib.rs`
- Test: `tests/test_suite/suite/bench.rs`（既有，两条用例作回归锁）、`tests/test_suite/suite/xtask/gates.rs`（新建并登记）

**Interfaces:**
- Produces: `gates::calibration::{Primitive, Calibration, ENVELOPE, Attestation}` 与原先完全相同的 `serde` 形态（`R`、`r`、`p`、`C`，`deny_unknown_fields`），`Calibration::{load, within_envelope, h_adm_ms, h_set_ms, theta_max_rps}`、`Attestation::load`，全部 `pub`。这是纯迁移，行为与报告字段不变。

- [x] **Step 1: 写失败测试**：`gates::calibration_round_trips_the_bench_smoke_file`（用 `bench.rs` 的 `ENVELOPE` 文本）、`gates::theta_max_at_the_envelope_is_200_rps`、`gates::incomplete_attestation_is_rejected`。
- [x] **Step 2: 运行确认失败**，过滤 `xtask::gates`。
- [x] **Step 3: 实现** 迁移，`bench_hot_account.rs` 改为 `use xtask::gates::calibration::{...}`，不留重复定义。
- [x] **Step 4: 回归**：`cargo test --profile release-fast --test test_suite bench::`，期望 `hot_account_driver_smoke` 与 `incomplete_attestation_is_rejected` 仍通过（报告里 `theta_max_rps` 仍为 200）。
- [x] **Step 5: 提交** `refactor(xtask): share the adr_007 calibration and attestation types with the drivers`。

### Task 13: G1 至 G9 的门槛公式

**Files:**
- Create: `xtask/src/gates/ceilings.rs`
- Test: `tests/test_suite/suite/xtask/gates.rs`

**Interfaces:**
- Produces: `ceilings::Quantile { P50, P99 }`；`ceilings::Shape { CallNonStream, CallStream, AsyncJobCreate, ResourceCreate, BackgroundCreate, PollOrResourceGet }`；`g1_ceiling_ms(shape, q, c: &Calibration) -> f64`（`P_q` 为 1.0 与 5.0 ms）；`g2_ceiling_ms(q, c) -> f64`（`P'_q` 为 0.8 与 4.0）；`g3_bounds_ms(shape, c) -> (f64, f64)`（`Ceil_call,50 + 2·(H_adm+H_set)` 与 `Ceil_call,99 + 8·(H_adm+H_set)`，**H 一律取 p50**，仅 `CallNonStream` 与 `CallStream`）；`g4_ceiling_ms(q, c) -> f64`（`10p + C + T_q`，`T` 为 0.3 与 1.0）；`g5_model_per_minute(c) -> f64`（`60·64/(L_poll + 2p + C)`，`L_poll` 为 100 ms，只作对照）；常量 `G5_MIN_PER_INSTANCE_MINUTE = 12_000`、`G6A_P50_MS = 50.0`、`G6A_P99_MS = 150.0`、`G6B_MIN_EVENTS_PER_S = 40_000`、`G6C_P50_MS = 250.0`、`G6C_P99_MS = 1_000.0`、`G7_MAX_RSS_BYTES = 150_000_000`、`G8_MAX_STARTUP_S = 2.0`、`G9_MAX_AGE_S = 600`。

- [x] **Step 1: 写失败测试**（期望值是 adr_007 §6 在 envelope 处的核对值）：`gates::g1_ceilings_at_the_envelope_match_adr_007`（非流式 11.8/36.2，流式 11.55/35.4，AsyncJob 创建 11.0/33.8，Resource 创建 6.7/21.4，后台创建 5.75/19.0，轮询与 GET 1.95/8.0）、`gates::g2_ceiling_at_the_envelope_is_7_45_and_23_2`、`gates::g3_bounds_at_the_envelope_are_21_8_and_76_2_for_non_stream`、`gates::g3_q99_bound_uses_h_at_p50`（把 `p99` 的 `p` 与 `C` 调大、`p50` 不变，Q99 上限的 H 项不变）、`gates::g4_ceiling_at_the_envelope_is_5_8_and_17_0`、`gates::g5_model_is_about_37_500_per_minute_at_the_envelope`、`gates::faster_environment_tightens_every_ceiling`。
- [x] **Step 2: 运行确认失败，实现，运行确认通过**。
- [x] **Step 3: 提交** `feat(xtask): add the adr_007 gate formulas`。

### Task 14: 合成租户数据集与 `bench_seed`

**Files:**
- Create: `tests/test_suite/src/bench_dataset.rs`、`tests/test_suite/bin/bench_seed.rs`
- Modify: `tests/test_suite/bin/bench_hot_account.rs`（把 `Dataset`、`Org`、`Team`、`Key`、`seed_tenants` 与规模常量 `ORGS`、`TEAMS_PER_ORG`、`KEYS_PER_TEAM`、`KEY_BUDGET_EVERY`、`MODEL_GROUPS`、`DEPLOYMENTS_PER_GROUP` 迁到 `bench_dataset`）、`tests/test_suite/Cargo.toml`（`[[bin]] bench_seed`）、`tests/test_suite/src/lib.rs`
- Test: `tests/test_suite/suite/bench.rs`

**Interfaces:**
- Produces: `bench_dataset::{Dataset, build(seed: u64) -> Dataset, seed_tenants(pool: &PgPool, data: &Dataset) -> Result<(), SupportError>}`（形态沿用 `bench_hot_account.rs` 现有定义，1000 组织、每组织 5 团队、每团队 4 key，共 20,000 key）。`bench_seed --db-url <url> --keys-out <dir>`：目标库名必须匹配 `litellm_bench_[a-z0-9_]+`（复用 `xtask::bench_outbox::check_target(url, TargetPolicy::BenchDatabase)`（真实枚举为 `BenchDatabase` 与 `OwnedTestCase`）），库必须是空库，写入数据集并把热点组织 key 与按 Zipf s = 1.0 加权的背景 key 清单写到 `--keys-out`（给 k6 的 `HOT_API_KEYS`、`BACKGROUND_API_KEYS`）。

- [x] **Step 1: 写失败测试**：`bench::seeder_refuses_a_database_that_already_has_organizations`、`bench::seeder_refuses_non_bench_database_names`（`litellm_rust_test`、`litellm_rust_*`、生产样式名）、`bench::background_key_list_is_zipf_weighted_with_s_1`（最热组织 key 数与第 k 名之比近似 k）、`bench::report_never_contains_a_database_url`、`bench::hot_account_driver_smoke`（回归锁，迁移后仍通过）。
- [x] **Step 2: 运行确认失败，实现迁移与 `bench_seed`，运行确认通过**（过滤 `bench::`）。
- [x] **Step 3: 提交** `refactor(test-suite): share the adr_007 tenant dataset and add the bench seeder`。

### Task 15: 目的地 mock 与 realtime mock 的覆盖核对

**Files:**
- Modify: `xtask/src/bench_upstream.rs`（仅当缺口存在）
- Test: `tests/test_suite/suite/bench_g3.rs`

- [x] **Step 1: 核对** adr_007 §4 要求的 mock 行为：非流式 50 ms 加 128 输出 token（已有）、流式 30 ms 首事件加 31 个 5 ms 间隔（已有）、后台 Responses 32 事件每 10 ms、文件上传 20 ms、batch submit 50 ms、batch poll 100 ms 保持 `in_progress`、realtime 每回合 `response.create` 后 2 s 返回 `response.done` 带 usage、webhook 目的地 5 ms 返回 200。逐项对照 `bench_upstream::serve` 的实际行为，缺口写成清单。
- [x] **Step 2: 对每个缺口写失败测试**（沿用 `bench_g3::bench_upstream_matches_adr_007_shape` 的风格，每个行为一个 `bench_g3::bench_upstream_<behavior>` 用例），确认失败。
- [x] **Step 3: 实现缺口**，保持 mock 只用于基准、永不作为功能测试的 provider（P3 P-17），`serve` 的签名不变。
- [x] **Step 4: 运行确认通过并提交** `feat(xtask): complete the adr_007 mock upstream behaviors`。若 Step 1 核对无缺口则本任务只提交一条核对记录到任务报告，不产生提交。

### Task 16: G1 混合场景 k6 脚本与按形态的分位数

**Files:**
- Create: `xtask/bench/mixed.js`
- Modify: `xtask/src/k6_quantiles.rs`（新增 `compute_shapes`，保持 `compute` 与 `G3Quantiles` 不变）、`xtask/src/main.rs`（`k6-quantiles --shapes`）
- Test: `tests/test_suite/suite/bench_g3.rs`

**Interfaces:**
- Produces: `k6_quantiles::compute_shapes(raw: impl BufRead) -> Result<ShapeQuantiles, XtaskError>`；`ShapeQuantiles { pub per_shape: BTreeMap<String, SeriesQuantiles> }`，键为 `call_nonstream`、`call_stream`、`bg_create`、`bg_poll`、`resource_get`、`resource_create`、`asyncjob_create`。过滤口径沿用 adr_035：只取 `scenario=sample`，预热丢弃，失败与超时按 `FAILURE_MS` 的无穷大计入，nearest-rank。
- `mixed.js` 场景：全部 `constant-arrival-rate`，每网关实例 1,000 req/s，占比 38 / 42 / 4 / 4 / 8.5 / 3 / 0.5（adr_007 §4），计费请求 5% 打热点组织、95% 按 Zipf 分给其余 999 个组织，另有每实例 200 个 realtime WebSocket 会话（20% 在热点组织，每回合 `response.done` 后思考 3 s）。120 s 预热加 600 s 采样。环境变量 `RATE_FACTOR`（默认 1.0，缩放全部到达率，adr_007 G5 的"混合场景 50% 速率"取 0.5），以及沿用 `GATEWAY_URL`、`DIRECT_URL`、`HOT_API_KEYS`、`BACKGROUND_API_KEYS`、`GATEWAY_INSTANCES`、`SUMMARY_OUT`。

- [x] **Step 1: 写失败测试**：`bench_g3::k6_shape_quantiles_keep_only_the_sampling_window`、`bench_g3::k6_shape_quantiles_count_failures_as_infinite`、`bench_g3::k6_shape_quantiles_refuse_a_run_without_sample_points`（风格与既有 `k6_quantiles_*` 用例一致，输入由 `k6_point` 辅助构造）。
- [x] **Step 2: 运行确认失败，实现 `compute_shapes`，运行确认通过**。
- [x] **Step 3: 写 `mixed.js`**，并在 `k6 inspect xtask/bench/mixed.js` 下检查脚本可解析（k6 缺失时记录跳过原因，按 `live::require` 登记，不得静默）。
- [x] **Step 4: 提交** `feat(xtask): add the adr_007 mixed scenario script and per-shape quantiles`。

### Task 17: §10 条件项的单独计量

**Files:**
- Create: `xtask/bench/conditional.js`
- Test: 无自动化断言（计量输出，不判定）；`tests/test_suite/suite/bench_g3.rs` 加一条脚本可解析的检查

设计 §10 末句要求"每个条件项都必须在压测中单独计量"，adr_007 §1 同样说"不属于这些门槛但各自单独测量"。条件项清单（取自设计 §10 的各形态表，仅"条件"类）。Call 形态：认证回源、EndUser 策略、Responses 历史展开、托管资源引用解析、多模态取图、限流补偿、冷却探测权、精确输入计数、前置附属 dispatch 与上游调用、rebound、L2 精确缓存、长流租约续约、post guardrail、每次 retry 与 fallback、embeddings 与 RAG fan-out。background Responses：取消、流式续传 GET。Session：认证回源、每回合转写 guardrail。AsyncJob：batch 创建读取 `batch_input_bounds`、取消请求。Resource：需要 provider 视图的 GET。**"10 请求日志入队"在设计 §10 表中是必选且非关键路径，不是条件项，不进本表**，其丢弃计数与队列行为由 P10 的请求日志用例与基线指标 `litellm_request_log_dropped_total` 覆盖。

- [x] **Step 1: 写 `conditional.js`**：每个条件项一个独立的 k6 场景，名称 `cond_<item>`，各自 `constant-arrival-rate`，输出 `conditional.json`，只含分位数与错误率，不带门槛判定。
- [x] **Step 2: 在 `docs/bench/p12-gates-template.md`（Task 22 创建）追加"条件项"表**，每项一行：往返预算（取自 §10 表）、测得 p50 与 p99、错误率。未实现的条件路径（依赖 P9 至 P11 的项）在表里写"所属阶段未交付"，不空着。
- [x] **Step 3: 提交** `feat(xtask): add the single-measurement scenarios for the section 10 conditional rows`。

### Task 18: span 分位数（G4、G6a、G6c）

**Files:**
- Create: `xtask/src/span_quantiles.rs`
- Modify: `xtask/src/main.rs`、`xtask/src/lib.rs`
- Test: `tests/test_suite/suite/xtask/gates.rs`

**Interfaces:**
- Produces: `span_quantiles::compute(spans: impl BufRead, span_name: &str) -> Result<SpanQuantiles, XtaskError>`，`SpanQuantiles { pub count: u64, pub p50_ms: f64, pub p99_ms: f64 }`，输入为 OTel Collector file exporter 的 JSON Lines，按 span 名过滤，持续时间取 `endTimeUnixNano - startTimeUnixNano`，nearest-rank，**不用 Prometheus 直方图**（adr_007 §5）。CLI：`xtask span-quantiles --file <jsonl> --span billing.session_turn_txn|outbox.sequencer_batch`。

- [x] **Step 1: 核对** P4 与 P8 落地的 span 名与属性：`billing.session_turn_txn`、`outbox.sequencer_batch`（P8 D31）。不存在的在任务报告里登记给所属阶段，并让 CLI 对未知 span 名报错而不是返回零。
- [x] **Step 2: 写失败测试**：`gates::span_quantiles_use_nearest_rank_over_raw_durations`、`gates::span_quantiles_fail_on_an_absent_span_name`、`gates::span_quantiles_ignore_other_spans`。输入文件按 OTel file exporter 的真实 JSONL 形态写成最小样例，文件头注明字段取自 OTLP 规范、不冒充真实运行。
- [x] **Step 3: 运行确认失败，实现，运行确认通过**。
- [x] **Step 4: 提交** `feat(xtask): add the span quantile tool for g4 and g6`。

### Task 19: G5、G6c 与 G9 的 SQL 检查驱动

**Files:**
- Create: `tests/test_suite/bin/bench_sql_checks.rs`
- Modify: `tests/test_suite/Cargo.toml`（`[[bin]] bench_sql_checks`）
- Test: `tests/test_suite/suite/bench.rs`

**Interfaces:**
- Produces: `bench_sql_checks seed-async-jobs --db-url <url> --count 100000`（按 adr_007 G5 在所有组织间均分，目标库规则同 Task 14）、`bench_sql_checks async-minute-buckets --db-url <url> --from <ts> --to <ts>`（输出每分钟被领取且推进事务已提交的作业数，取窗口内最小值，与 `G5_MIN_PER_INSTANCE_MINUTE` 比较由 Task 21 做）、`bench_sql_checks backlog --db-url <url>`（输出 `uncertain` 数与"非终态且 `created_at` 早于 `clock_timestamp() - interval '10 minutes'`"的数，非终态指 `state IN ('reserved','dispatched','async_pending')`）。输出为 TOML。另有 `bench_sql_checks outbox-lag --db-url <url> --from <ts> --to <ts>`（adr_007 G6c：每个事件的滞后 = `event_log` 的排序时间减 `event_outbox.created_at`，两者都用主库的 `clock_timestamp()` 写入，输出 p50 与 p99，nearest-rank。`event_log` 的排序时间列名以 P8 Task 1 落地为准，第一步核对，缺失则回报控制方）。所有子命令带 `--policy bench|owned-test-case`（默认 `bench`，映射 `xtask::bench_outbox::TargetPolicy::{BenchDatabase, OwnedTestCase}`），`owned-test-case` 供 Task 33 在本机 `litellm_rust_*` 用例库上运行，`bench` 会拒绝这类库。

- [x] **Step 1: 核对** P4 落地的 `async_jobs` 表与领取推进的列名（codegraph 核对，本任务起草时该表尚不存在于 `scripts/schema.sql`）。缺失则任务阻塞并回报控制方。
- [x] **Step 2: 写失败测试**（真实 PG）：`bench::backlog_check_counts_uncertain_and_old_non_terminal_rows`（造 3 个 reserved 其中 1 个超 10 分钟、2 个 uncertain，期望 `uncertain = 2`、`old_non_terminal = 1`）、`bench::seed_async_jobs_refuses_non_bench_databases`、`bench::owned_test_case_policy_accepts_a_case_database_and_refuses_the_maintenance_database`、`bench::outbox_lag_reports_nearest_rank_percentiles_over_real_rows`、`bench::minute_buckets_report_the_smallest_bucket`。
- [x] **Step 3: 运行确认失败，实现，运行确认通过**（需 `cargo build -p litellm-test-suite --bins` 一次）。
- [x] **Step 4: 提交** `feat(test-suite): add the g5 and g9 sql check driver`。

**执行期裁定（2026-12-02，控制方采纳推荐项）**：（1）`outbox-lag` 不是 `bench_sql_checks` 的子命令。`event_outbox` 行在排序后被删除，`event_log` 只有 `sequenced_at`，两表之间没有可读的入口时间，故按 adr_042 的决定在注入侧采集：注入器记录每批的入口时间，结束后按 `event_id` 读取 `event_log.sequenced_at` 计算 nearest-rank 分位数。该采集由 adr_042 登记的欠账承担（`bench_sequencer` 的并发注入参数，复用 `bench_outbox` 的批次计划与 `insert_batch`），不属于本任务，Task 21 的 G6c 输入取自它的输出。（2）`async-minute-buckets` 是设计缺口：adr_007 G5 要求"被领取且推进事务已提交"的每分钟作业数，而 `scripts/schema.sql` 的 `async_jobs`（第 1358 至 1375 行）没有逐次推进的时间列（`poll_generation` 只计数，`next_poll_at` 被覆盖），设计 §8.18.6 也没有定义这样的列。不加列，记为设计缺口，待设计方裁定（在 `async_jobs` 记录推进时间，或由 G5 驱动在应用侧计数）后再实现。**[用户裁定 2026-12-04：已裁定，见本任务末尾的 `state_changed_at` 段，此缺口关闭]**（3）`seed-async-jobs` 经 `PgBillingRepo::accept_async` 逐个作业落库：KEK 来自 `--bench-config`，团队 DEK 经 `PgTeamDekRepo` 与 `KeyRing`，提供者引用用 `job_aad` 封存，没有原始 SQL 捷径。

**实现期回写（P5 缺口批，E-P5G-1 至 E-P5G-7，2026-12-04）** **[用户裁定 2026-12-04：按实现接受；实现期回写 2026-12-04，按 Python 参考]**：被卡的 provider 行改以参考基线 `a713ed6bab` 的 Python 实现为线格式参考，安全与计费规则优先。① google_pse：纯配置 spec 加原生服务 `google_pse_search`（`GET /customsearch/v1`，密钥走查询串，`auth.kind = "query"`，`auth.header = "key"`，参考 `google_pse/search/transformation.py`）；`cx` 是调用字段且必填（缺失则发送前拒绝），`max_results` 超 10 拒绝不钳制（参考实现 `min(…, 10)` 钳制，计费规则优先），多个查询拒绝（参考实现拼成一次请求，会按查询数多计），`country` 映射 `gl`（大写）、单个 `search_domain_filter` 映射 `siteSearch` 加 `siteSearchFilter=i`（多个域名拒绝，参考实现只取第一个会丢弃其余），调用自带 `key`、`q`、`num` 一律拒绝；没有 `items` 的答复是空结果仍计一次查询；目录价 0.005 每查询已存在。该 API 2027-01-01 终止，无 live。② duckduckgo：纯配置 spec 加原生服务 `duckduckgo_search`（Instant Answer，`GET https://api.duckduckgo.com/?q=&format=json`，无认证，目录价 0.0），结果按参考实现映射（摘要，再相关主题，主题组展开，标题与摘要以首个 " - " 切分，无分隔则标题取前 50 字符加省略号）；厂商没有数量参数而参考实现在客户端截断，这里与 tinyfish 一致，带 `max_results` 的请求拒绝；只放行厂商的四个 0 或 1 开关。③ gdc：纯配置 spec（OpenAI 形 chat，部署写 `/v1/projects/{project}/locations/{location}` 基址，Bearer 令牌取自 `gdch_service_account` 凭证的令牌源或参考实现里"非服务账号文件的 key 即令牌"的形态）；参考实现发的 `x-goog-user-project` 随部署变化而 spec 只带静态头，未发（live 欠账）；GDC 主机通常是私网地址，而内置私网许可名单（`validate.rs` 的 `LOCAL_SPECS`）涉及准入安全，不授予 gdc **[用户裁定 2026-12-04：按实现接受，gdc 不进 `LOCAL_SPECS`；私网 GDC 主机只经 `http.egress.allow_private_cidrs` 放行]**，否则部署只能写 URL 策略接受的主机。④ pg_vector：参考实现继承 OpenAI 向量库配置，sidecar 为 OpenAI 形（`{api_base}/v1/vector_stores/...`，Bearer）；在 `infra-providers-openai` 增 `Flavor::PgVector`（只服务 vector_stores，部署写 sidecar 根，路由在 `/v1` 之下，Bearer 由适配器格式化，不声明 `ProvenZero` 状态）。目录没有 pg_vector 的向量库单价，计量单位无价时准入拒绝，需按部署的覆盖价表提供，不虚构价格。⑤ snowflake：声明 Anthropic 形 `POST /messages`（参考实现对 Claude 模型的路由；同一 Bearer 与 `anthropic-version: 2023-06-01`，用量走 Anthropic 映射，流式用量未核实按估算），chat 仍走 `chat/completions`；embeddings 不实现：参考实现发到 `cortex/inference:embed`，在 `cortex/v1` 基址之外，且答复要把嵌套的 embedding 列表拆平，没有声明式服务能表达。⑥ anthropic_text 不实现：参考基线的价格表没有 claude-2 与 claude-instant-1 文本模型的价格（只有 bedrock 的 `anthropic.claude-instant-v1` 系列，另一个 provider 与线格式），每次调用都会因未定价在准入被拒、路由不可达，不虚构价格。bing_grounding 不实现：参考实现经 Foundry Responses API 与 `BING_GROUNDING_MODEL` 指定的模型部署，一次调用计两个单位（搜索 0.014 每查询，加部署 token，后者目录无价），且需要项目端点、连接 id 与 Entra 令牌或 Azure key，按"未定价计量单位准入拒绝"不实现。⑦ **DESIGN-GAP（mongodb、opensearch、valkey）**：参考实现都是对既有集合或索引的只读检索，由网关先用 `litellm_embedding_model` 嵌入查询再检索（opensearch 为 SigV4 签名的 knn `_search`，mongodb 经 sidecar，valkey 为 Redis 协议的 FT.SEARCH）。`VectorStoresProvider` 是 OpenAI 的资源 API（create、files、search），没有查询嵌入接缝（infra provider 不能调用路由器，查询嵌入的 token 是第二个计量单位，`search_on` 的 `Usage` 载不下），也没有把既有索引登记为 store 的办法；补上要改端口与 `app::resources` 的搜索计价，属设计变更，按"无设计依据不虚构"记录，不实现。agent_engine 不实现：线格式已读（`POST …/reasoningEngines/{id}:streamQuery`，body `{class_method: stream_query, input: {message, user_id, session_id}}`，SSE 事件流，用量只有 token 计数器估算），但 agent 协议归 P9 桥接，`crates/infra-a2a/src/bridges` 现有 agentcore、databricks_agent、langflow、langgraph、watsonx_orchestrate，没有 vertex agent engine 桥，记为 P9 缺口。

**[实现期回写 2026-12-04，按用户指令，用户接受 2026-12-04]**：`outbox-lag` 现为 `bench_sql_checks` 子命令。`scripts/schema.sql` 的 `event_log` 增加 `enqueued_at timestamptz NOT NULL DEFAULT clock_timestamp()`，排序器 `insert_log` 把 `event_outbox.created_at` 复制进去（排序时间 `sequenced_at` 仍取排序器时钟）；`bench_sql_checks outbox-lag --db-url <url> --from <rfc3339> --to <rfc3339> [--policy ...]` 在 `sequenced_at ∈ [from, to)` 内以 `percentile_disc`（即 nearest-rank）输出 `events`、`p50_ms`、`p99_ms`，窗口为空或有事件的排序早于入口时都失败。上文裁定（1）中注入侧采集（`bench_sequencer --inject-rate`）保留，它按事件 ID 取回注入时间，与本子命令是两条独立来源。注意：`enqueued_at` 来自主库时钟，`sequenced_at` 来自应用时钟，正式测量须在同一台主机或时钟同步的环境运行。`async-minute-buckets` 的设计缺口已由下段用户裁定关闭。

**[用户裁定 2026-12-04：`async_jobs.state_changed_at timestamptz NOT NULL`]**：`scripts/schema.sql` 的 `async_jobs` 增加该列（默认 `now()`，插入时与 `created_at` 同值），仓库里每条改 `state` 的 UPDATE（`advance_in`、`park_in`、`revert_continue_in`、`finish_late_in`、`billing::admit` 的续跑状态写、结算效果 `finish_job` 与 `suspend_job`）同语句写 `CASE WHEN state = $2 THEN state_changed_at ELSE now() END`，状态不变的写（领取、改期、唤醒、取消请求）不动它。`bench_sql_checks async-minute-buckets --db-url <url> --from <rfc3339> --to <rfc3339> [--policy ...]`（两端必须落在整分钟上）按 `state_changed_at` 对窗口内每个整分钟计数，没有状态变化的分钟计 0，输出 `minutes`、`min_per_minute`、`total`（TOML），与 `G5_MIN_PER_INSTANCE_MINUTE` 的比较仍由 Task 21 做。口径：只计状态变化（保持 `running` 的轮询推进不计），同一作业一分钟内多次变化只留最后一次。用例 `bench::sql_checks::minute_bucket_arguments_need_an_ordered_window_on_whole_minutes`、`bench::sql_checks::minute_buckets_refuse_a_case_database_under_the_bench_policy`、`bench::seed_async_jobs::minute_buckets_report_the_smallest_bucket`、`infra_postgres::billing::async_jobs::state_changed_at_moves_on_a_state_change_and_stays_on_a_claim_or_reschedule`。

### Task 20: G7 内存采样与 G8 启动探针

**Files:**
- Create: `xtask/src/host_probe.rs`
- Modify: `xtask/src/main.rs`、`xtask/src/lib.rs`
- Test: `tests/test_suite/suite/xtask/gates.rs`

**Interfaces:**
- Produces: `host_probe::rss_samples(pid: u32, settle: Duration, window: Duration, every: Duration) -> Result<RssReport, XtaskError>`（读 `/proc/<pid>/status` 的 `VmRSS`，非 Linux 报错，adr_007 G7：稳定 60 s 后每秒采样 300 s，取最大值）；`host_probe::startup_runs(bin: &Path, args: &[String], ready_url: &str, runs: u32) -> Result<StartupReport, XtaskError>`（adr_007 G8：`exec` 前记录时刻，每 10 ms 轮询 `/health/ready`，到首个 200 的时间，20 次冷启动取最大值）。CLI：`xtask rss-sampler --pid <n>`、`xtask startup-probe --bin <path> --config <file> --ready-url <url> --runs 20`。

- [x] **Step 1: 写失败测试**：`gates::rss_sampler_reads_vmrss_of_a_real_child_process`（Linux 下起一个真实子进程，其他平台按 `live::require` 记 skip，不得静默）、`gates::rss_sampler_refuses_a_missing_pid`、`gates::startup_probe_times_a_real_http_server_to_first_200`（用 `fake_ollama` 之外的最小真实回环 HTTP 服务，报告含最大值）。
- [x] **Step 2: 运行确认失败，实现，运行确认通过**。
- [x] **Step 3: 提交** `feat(xtask): add the g7 rss sampler and the g8 startup probe`。

### Task 21: `xtask bench-verdict`

**Files:**
- Create: `xtask/src/gates/verdict.rs`
- Modify: `xtask/src/gates/mod.rs`、`xtask/src/main.rs`
- Test: `tests/test_suite/suite/xtask/gates.rs`

**Interfaces:**
- Consumes: Task 12、13、16、18、19、20 的输出，既有 `ttfb-probe` 报告与 `bench_hot_account` 的 `report.toml`。G6 的三项数据来源各自明确：G6a 取 P8 `bench_sequencer`（`--prefill 1000000` 无其他负载）输出的每批 `outbox.sequencer_batch` span 耗时样本，G6b 取同一次运行输出的总吞吐（5 分钟排空，不低于 `G6B_MIN_EVENTS_PER_S`），G6c 取混合场景下 `bench_sql_checks outbox-lag` 的 p50 与 p99。`bench_sequencer` 的输出格式第一步用 Read 核对 P8 Task 10 落地后的实际形态，再决定解析方式。
- Produces: `verdict::Environment { Conforming, NonConforming }`；`verdict::GateResult { pub gate: String, pub environment: Environment, pub runs: Vec<RunResult>, pub conclusion: Conclusion }`，`Conclusion { Pass, Fail, NoVerdict }`；`verdict::evaluate(inputs: &VerdictInputs) -> Verdict`；输出 `verdict.toml`（含 `source_tip`（D10）、`k6_version`、校准前后值与实际使用值、归属 `attestation`）。CLI：`xtask bench-verdict --dir docs/bench/results/<date> --out <file>`。规则：校准值超出 `ENVELOPE` 或 attestation 不完整则整次 `NonConforming`，结论 `NoVerdict`，**不得事后宣布无效**（环境合规后才算数）；每个门禁三次全新状态运行必须全部通过；失败或超时计为无穷延迟，错误率须不高于 0.01%，任何 `dropped_iterations` 使该次失败；G3 另报告 `Θ_hot` 与效率，效率小于 0.7 的失败标"先修实现"，大于等于 0.7 的失败标"触发 §15 分片评审，停止"，两种都不是通过。

- [x] **Step 1: 写失败测试**：`gates::outside_envelope_yields_no_verdict`、`gates::one_failing_run_of_three_fails_the_gate`、`gates::dropped_iterations_fail_the_run`、`gates::g3_failure_with_efficiency_below_0_7_says_fix_the_implementation`、`gates::g3_failure_with_efficiency_at_or_above_0_7_says_sharding_review`、`gates::g6_requires_all_three_of_a_b_c`、`gates::verdict_records_tip_sha_and_tool_versions`。
- [x] **Step 2: 运行确认失败，实现，运行确认通过**。
- [x] **Step 3: 提交** `feat(xtask): add the adr_007 benchmark verdict tool`。

### Task 22: 结果目录、模板与回归对比

**Files:**
- Create: `xtask/src/gates/compare.rs`、`docs/bench/p12-gates-template.md`
- Modify: `xtask/src/main.rs`（`bench-compare`）
- Test: `tests/test_suite/suite/xtask/gates.rs`

**Interfaces:**
- Produces: 结果布局 `docs/bench/results/<yyyy-mm-dd>/{verdict.toml, attestation.toml, calibration/, raw/}`（原始样本随结果保存，adr_007 §5）。`compare::diff(base: &Verdict, head: &Verdict) -> Vec<Delta>`，`Delta { pub gate: String, pub metric: String, pub base: f64, pub head: f64, pub margin_shrink: f64 }`。CLI：`xtask bench-compare --base <verdict.toml> --head <verdict.toml> [--warn-margin-shrink 0.2]`，对比只提示，门禁以 Task 21 为准，`--warn-margin-shrink` 的 0.2 是本计划取值，不是设计数值。模板按 `docs/bench/2026-p3-g3-k6.md` 的结构扩展到 G1 至 G9，含环境记录、校准表、上限表、三次运行表、条件项表、结论。

- [x] **Step 1: 写失败测试**：`gates::compare_reports_margin_shrink_per_metric`、`gates::compare_never_changes_a_gate_conclusion`、`gates::compare_refuses_verdicts_from_different_environments`（环境记录不同的两次不可比）。
- [x] **Step 2: 运行确认失败，实现，运行确认通过**，写模板。
- [x] **Step 3: 提交** `feat(xtask): add the benchmark result layout, template and comparison`。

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
- Create: `docs/bench/results/<date>/…`（含结论文档，**不新增 ADR**：`adr_035` 只要求重测并取代结论，不需要新的决定）
- Modify: `docs/adrs/adr_035_g3_p3_measurement_deviation.md`（仅状态行加一句注记"P3 的临时结论已由 `docs/bench/results/<date>` 取代"，Decision 与 Context 不改）、`docs/superpowers/plans/2026-11-01-rust-rewrite-roadmap.md`（P3 节"G3 正式测量"条目回写）

前置：U2，P4 至 P8 端点就绪（Background Responses、Resource、AsyncJob、realtime、outbox 排序器）。`adr_035` 规定 P3 的 G3 延迟结论是临时结论，须在 P4、P5 端点就绪后最迟切换前，以 adr_007 原文的完整混合负载重测并取代。

- [ ] **Step 1**：用 `bench_seed`、`mixed.js`、`bench_outbox`（总流入补足到 5,000 events/s，速率按 P3 Task 31 E-T31-3 的推导式）、`ttfb-probe`、`bench_sql_checks` 与 P8 Task 10 的 `bench_sequencer`（G6a、G6b），对 G1 至 G9 各跑三次全新状态，G5 以 `RATE_FACTOR=0.5` 运行 `mixed.js`。校准工具 `sockperf`、`memtier_benchmark`、`pgbench` 的原始输出入 `calibration/`。
- [ ] **Step 2**：`xtask bench-verdict` 与 `xtask bench-compare`（对 P3 的临时结论文件 `docs/bench/2026-p3-g3-k6.md` 的记录）。
- [ ] **Step 3**：把结论写入结果文档，并在 `adr_035` 状态行加注记。失败按 adr_007 §7，不得改数、改方法或异步记账绕过。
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

- [x] **Step 1: 写失败测试**：`replay_gate::manifest_loads_the_adr_036_location_and_rejects_unknown_fields`、`replay_gate::usage_tolerance_is_zero_for_whole_token_exports`、`replay_gate::estimated_usage_tolerance_is_five_percent`、`replay_gate::cost_below_five_usd_is_not_reconcilable`、`replay_gate::discount_factor_scales_the_gateway_sum`。
- [x] **Step 2: 运行确认失败，实现，运行确认通过**。
- [x] **Step 3: 提交** `feat(xtask): add the replay batch manifest and the adr_010 o2 formulas`。

### Task 26: `xtask replay-gate`

**Files:**
- Modify: `xtask/src/replay_gate/mod.rs`、`xtask/src/main.rs`
- Test: `tests/test_suite/suite/xtask/replay_gate.rs`

**Interfaces:**
- Consumes: Task 1 的 A.1 行（`不适用` 行 id 作 waiver 锚点），Task 25，`tests/test_suite/dist/test_suite/replay_results.json`（Task 27 产出）。
- Produces: `replay_gate::n_min(design: &str, a1: &[Row], catalog: &Path, crates: &Path, fixtures: &Path) -> Result<NMin, XtaskError>`（`NMin.floor() -> Option<u64>`，输入无来源时为 `None`，见下方 E-P12-N1）（adr_010 §2 公式：各 cell 最少样本、meter 覆盖、tier 覆盖、流截断、必需错误类、网关错误行、桥接行、路由模式之和，由 A.1 与固定目录快照算出）；`replay_gate::check(&CheckInputs) -> Vec<ReplayFinding>`（`ReplayRule` 是回放门禁自己的规则枚举，不复用 `ParityRule`；`CheckInputs` 含 manifests、results、as_of、a1、design、n_min、rehearsal_source_tip、root）。CLI：`xtask replay-gate --fixtures <dir> --results <json> --as-of <ts> --root <repo> --rehearsal <file> [--record-run <dir>]`。检查项：每个 cell 的最少样本与全部通过（来自 `replay_results.json`）、窗口结束距 `as_of` 不超过 90 天、`recorder != reviewer`、waiver 的锚点存在（锚点为 A.1 `不适用` 行或设计章节条目）、`approver != proposer`、`sample` 数不小于 `N_min`、无未匹配的出站请求与未使用的录制 exchange（F2）、预发演练所记源码 tip 有效（D10，调用 `repo::artifact_only_diff`）。

- [x] **Step 1: 写失败测试**：`replay_gate::batch_older_than_90_days_fails`（89 天通过）、`replay_gate::recorder_equal_to_reviewer_fails`、`replay_gate::waiver_anchored_to_a_non_not_applicable_row_fails`、`replay_gate::actual_sample_count_below_n_min_fails`、`replay_gate::unmatched_outbound_request_fails`、`replay_gate::rehearsal_with_an_invalid_source_tip_fails`、`replay_gate::empty_fixtures_directory_reports_every_cell_missing`（当前仓库没有任何录制，期望全部 cell 缺失）。
- [x] **Step 2: 运行确认失败，实现，运行确认通过**。
- [x] **Step 3: 提交** `feat(xtask): add xtask replay-gate`。

**实现期回写（P12，E-P12-N1 至 E-P12-N4，控制方裁定 2026-12-01，**[设计方决定]**）**：
- **E-P12-N1（`n_min` 的四个输入的来源）**：(a) cell 的 `non_stream`、`stream` 模式取设计 §8.18.3 表 A 的 `流式` 列（chat、msg、resp、tc、gc、int、img、imgedit、stt、tts 有流式，emb、imgvar、rerank、ocr、search、mod、ct 无），provider spec 的 `[protocols.<协议>] stream = false` 可关闭该 provider 的流式（`crates/infra-providers-*/specs/*.toml`）；(b) meter 取 pinned 目录里该 provider 与该族对应 `mode`（chat 族取 `chat`，resp 取 `responses` 与 `chat`，tc 取 `completion` 与 `chat`，其余见 `FAMILIES`）的全部有正价的价格字段，tier、batches、flex、priority、balanced 变体并为同一 meter，ct 不计费记 0，目录里没有该 provider 与 mode 的条目时该 cell 的 meter 无来源，`NMin.unresolved` 逐 cell 列出，地板为未定义，`replay-gate` 失败关闭；(c) `context_window` 错误类只对表 A 计量单位为 tokens 的族（chat、msg、resp、tc、emb、mod、gc、int）计；(d) 网关错误行取设计 §6.5 映射表的行数减去 `IdempotencyMismatch`（管理 API 幂等键，§8.11）与 `Upstream`（非网关产生）。
- **E-P12-N2**：`compact` 在 A.1 无端点缩写，不计入 cell；`stt` 一个缩写覆盖转写与翻译，记一个族；B7 至 B10 每个标题下的表各记一次，不按目标（a、b、c）乘三；"有损行"取 §7.5.3 各表的全部行（§7.5.5 要求每行一条录制）。
- **E-P12-N3**：`replay_results.json` 是 `{id, cell, pass, mismatches}` 的数组，`cell = <provider>/<family>/<mode>`，F2 失败是以 `F2` 开头的 mismatch；cell 的最少样本按（provider, family）对取下界（模式数 × 单模式下限）。
- **E-P12-N4**：`e2e::replay_all` 只枚举与校验样本并写 `dist/test_suite/replay_results.json`；样本的网关配置是 `gateway.toml`（回放根目录一份共享文件，样本目录可有同名覆盖文件，格式见设计 §11 的"回放网关配置"，未知键拒绝，凭证只允许占位符 `replay-placeholder`）；驱动对能加载的样本启动网关进程与 `ReplayUpstream`、发客户端请求、按 F1 至 F10 比较，声明了凭证的 deployment 不回放（网关无法解密占位凭证）并按样本名失败，没有样本时写空数组。预发演练记录由 `replay_gate::check_rehearsal` 核对：A.1 声明的有状态族（`STATEFUL_ENDPOINTS`）与 provider 的每一对必须出现、六组生命周期步骤各至少一个、test id 在 `record` 模式运行中为 ok；MCP 会话、RAG、passthrough 会话在 A.1 没有缩写，其对无法由 A.1 推出。

### Task 27: 通用回放驱动 `e2e::replay_all`

**Files:**
- Create: `tests/test_suite/suite/e2e/replay_all.rs`
- Modify: `tests/test_suite/suite/e2e/mod.rs`
- Test: 同上

**Interfaces:**
- Consumes: `litellm_test_suite::replay::{Sample, ReplayUpstream, Observed, compare}`、`fixture_path`。
- Produces: 用例 `e2e::replay_all::every_sample_replays_against_its_expectation`：枚举 `fixtures/replay/**` 下全部样本目录，逐个启动网关（配置夹具由样本自带，`Clock` 与 `IdGen` 固定，deployment 的 `Endpoint::Url` 指向 `ReplayUpstream` 回环地址，adr_010 §4），比较 F1 至 F10，写 `dist/test_suite/replay_results.json`（每个样本一条 `{id, cell, pass, mismatches}`）。任何样本失败则用例整体失败并在失败信息中列出全部失败样本，不做重试（adr_010 §6）。目录为空时该用例通过并在 JSON 中写空集（空集由 `replay-gate` 判为全部 cell 缺失，而不是由本用例）。

- [x] **Step 1: 核对** P3 Task 34 至 44 与 P5 已落地的逐 provider 回放用例（`e2e::recorded::<provider>::*` 与 `e2e::p5_<batch>_*`），避免与它们重复：本用例是全量门禁驱动，按 provider 的专项用例保留作定位用途。
- [x] **Step 2: 写失败测试**：`e2e::replay_all::a_single_mismatching_sample_fails_the_whole_run_and_is_named`（临时构造的样本目录放 `dist/test_suite/`，样本字节用本仓真实录制过的最小样例，没有则该用例以 `live::require` 记 skip，不伪造 provider 响应）、`e2e::replay_all::results_json_has_one_entry_per_sample`。
- [x] **Step 3: 运行确认失败，实现，运行确认通过**。
- [x] **Step 4: 提交** `test(e2e): add the generic replay driver for gate 4`。

### Task 28: 有状态族预发演练记录与流程

**Files:**
- Create: `docs/release/rehearsal-procedure.md`、`docs/release/rehearsals/README.md`
- Modify: `xtask/src/replay_gate/mod.rs`（`Rehearsal` 记录解析）
- Test: `tests/test_suite/suite/xtask/replay_gate.rs`

**Interfaces:**
- Produces: `replay_gate::Rehearsal { pub source_tip: String, pub environment: String, pub date: jiff::civil::Date, pub families: Vec<RehearsalFamily> }`，`RehearsalFamily { pub family: String, pub provider: String, pub lifecycle_steps: Vec<String>, pub test_ids: Vec<String> }`，`replay_gate::load_rehearsal(path) -> Result<Rehearsal, XtaskError>`。覆盖 adr_010 §2 列出的有状态族：Responses 续接与 background、WebSocket Responses、realtime 与 Live、MCP 会话、files、vector stores 与其 search、RAG、assistants 与 runs、containers、evals、skills、batches、fine-tuning、video、passthrough 会话。每个 `(族, 原生声明该族的 provider)` 至少一个完整生命周期：create、use、query、continue 或 poll、cancel、delete 或 expire，加上 §11 表中该族的失败步骤。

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

- [x] **Step 1: 写失败测试**：`drill::drill_refuses_every_target_outside_its_policy`（`litellm_rust_test`、`litellm_rust_<tag>_dev`、`litellm_bench_x`、无 attestation、确认串不符、生产样式库名，每种断言拒绝且未发生连接）、`drill::rto_is_measured_from_first_failure_to_stable_recovery`、`drill::rto_is_none_when_the_gateway_never_failed`、`drill::ledger_check_flags_an_acked_request_without_a_ledger_row`（真实 PG，造一个已确认但无行的请求）、`drill::ledger_check_flags_a_double_settlement`。
- [x] **Step 2: 运行确认失败，实现，运行确认通过**。
- [x] **Step 3: 在 `dr-drills.md` 写**通用约定：每个演练的前置（U4）、attestation 样式、停止条件、证据文件（时间线 TSV、`ledger-check` 输出、`/health/backlog` 前后快照）。
- [x] **Step 4: 提交** `feat(test-suite): add the drill target policy and the drill probe`。

### Task 31: PG 故障切换演练

**Files:**
- Create: `tests/test_suite/suite/e2e/drills.rs`（本文件由 31 至 35 共用，新建并登记）
- Modify: `docs/release/dr-drills.md`

**Interfaces:**
- Consumes: `app::billing::live::pg_failover_long_stream`（既有，P2 Task 11）与其变量 `LITELLM_TEST_PG_FAILOVER_ADMIN_URL`、`LITELLM_TEST_PG_FAILOVER_CMD`，Task 30。
- Produces: 用例 `e2e::drills::pg_failover_under_load_meets_the_frozen_rto_and_rpo`：在混合负载（`mixed.js` 的 30% 档）下触发 `LITELLM_TEST_PG_FAILOVER_CMD`，断言：RPO 为 0（`ledger-check` 无缺行）、网关在失败窗口内对新计费调用返回 503 而不发新上游调用（§13.1，§4.1）、在途长流在 `lease_ttl` 内以原 `lease_generation` 正常结算或被接管后经 `submit_evidence` 转 `settled`（设计 §11 表"PG 故障切换期间的在途长流"）、RTO 不超过设计 §13.1 冻结值 120 s（用户裁定 2026-12-05 第 64 条，等于 `billing.pg_failover_rto` 默认值）、`lease_ttl > pg_failover_rto` 的启动校验在演练配置里为真、恢复后无非预期 `uncertain`。变量缺失按 `live::require` 处理，`release` 失败。

- [ ] **Step 1: 写测试**（上述用例，缺变量时 skip）与 `dr-drills.md` 的 PG 一节：步骤、停止条件、证据、回退（演练后一次性实例销毁）。
- [ ] **Step 2: 本地运行**确认缺变量时按 `skipped.tsv` 记录且编译通过，过滤 `e2e::drills::pg_failover`。
- [ ] **Step 3: [运行]** U4 到位后以 `LITELLM_TEST_MODE=release` 运行，结果文件作为 `kind = "drill"` 的 evidence 产物。
- [ ] **Step 4: 提交** `test(e2e): add the pg failover drill under load`。

### Task 32: Redis 全丢与主从切换演练

**Files:**
- Modify: `tests/test_suite/suite/e2e/drills.rs`、`docs/release/dr-drills.md`

**Interfaces:**
- Consumes: 既有 `app::admission::e2e::redis_flush_does_not_change_financial_truth`（本地，前缀内删除）、`app::admission::live::redis_replica_switch_long_stream`，变量 `LITELLM_TEST_REDIS_CLUSTER_URLS` 与 `LITELLM_TEST_REDIS_FAILOVER_CMD`。
- Produces: 用例 `e2e::drills::redis_total_loss_degrades_per_section_13_1`，断言设计 §13.1 表中 Redis 一行列出的全部后果：限流窗口与并发许可清零、cooldown 与亲和重建、缓存冷启动、UI 会话失效须重新登录、MCP 会话元数据与事件缓存丢失、账本与预算不变（前后账本总额逐项相等）。`[ratelimit] fail_open` 为 false 时新请求按 fail_closed 拒绝（设计 §11"Redis 主从切换期间的长流"），在途流不被取消。RTO 不超过设计 §13.1 冻结值：全部丢失后 30 s 内 ready（用户裁定 2026-12-05 第 64 条）。

- [ ] **Step 1: 写测试与文档一节**，缺变量按 `live::require` 处理。
- [ ] **Step 2: 本地运行确认编译与 skip 记录**，过滤 `e2e::drills::redis`。
- [ ] **Step 3: [运行]** U4 到位后运行，产物作 `drill` evidence。
- [ ] **Step 4: 提交** `test(e2e): add the redis loss and failover drill`。

### Task 33: 滚动发布与 drain 演练

**Files:**
- Modify: `tests/test_suite/suite/e2e/drills.rs`、`docs/release/dr-drills.md`

**Interfaces:**
- Consumes: `ServerProcess`（`litellm_test_suite::server`，既有）、`/health/drain`（需 `[server] drain_token`）、`/health/backlog`、`shutdown_grace`（默认 30 s，P3 E-T26-3 记最坏关停耗时约 `2 x shutdown_grace + 5 s`）。
- Produces: 用例 `e2e::drills::rolling_restart_drains_each_connection_class`：两个 `ServerProcess` 共享同一 PG 与 Redis，逐个 SIGTERM 并重启，期间负载持续。断言设计 §13"长连接与发布"：普通流在 `shutdown_grace` 内完成，realtime 与 Responses WebSocket 断开并按 §8.18.5.4 结算，MCP 会话以 `Last-Event-ID` 在另一实例续传，background Responses 在 `shutdown_grace` 内继续、到期未完成的主动取消上游并按 `PartialEvidence` 结算、状态 `failed`（`gateway_shutdown`），异步作业由其他实例继续轮询。结束后 `bench_sql_checks backlog --policy owned-test-case` 的 `uncertain` 为 0（G9）。该用例用本机进程即可运行，不依赖 U4，realtime 与 MCP 部分依赖 P4、P7 已落地的客户端夹具（codegraph 核对名字，缺失的子项登记给所属阶段）。

- [x] **Step 1: 写测试与文档一节**，`#[serial_test::serial(pg_heavy)]`。
- [x] **Step 2: 构建 `litellm-server` 一次并运行**，过滤 `e2e::drills::rolling`，期望通过。
- [x] **Step 3: 提交** `test(e2e): add the rolling restart and drain drill`。

### Task 34: Rust 内回滚演练（版本、能力开关、配置）

**Files:**
- Modify: `tests/test_suite/suite/e2e/drills.rs`、`docs/release/dr-drills.md`、`tests/test_suite/ENVIRONMENT.md`

**Interfaces:**
- Consumes: `ServerProcess`、`litellm-server check-config`、`schema_meta` 启动校验。新增 live 变量 `LITELLM_TEST_PREVIOUS_SERVER_BIN`（上一个 Rust 版本的 `litellm-server` 二进制路径，缺失按 `live::require`，`release` 下失败）。
- Produces: 设计 §11 表"Rust 系统内回滚演练"一行的三个用例：`e2e::drills::binary_swap_within_one_schema_version_keeps_the_ledger_consistent`（新版本跑负载并停止，旧版本在同一库启动，`schema_meta` hash 相同则两者都能 ready、账本一致、未决 operation 由恢复任务接管；hash 不同则旧版本按设计拒绝启动，断言退出码 2 而不是静默运行）、`e2e::drills::disabling_one_capability_affects_only_that_capability`、`e2e::drills::config_rollback_converges_the_snapshot`（审计记录与版本可回退到上一个已知良好版本，所有实例经通知或定期校验收敛）。

- [x] **Step 1: 核对** 引导配置中真实存在的能力开关键（`crates/server/src/config.rs`、`config/litellm.example.toml`）。设计 §13 要求新 provider 家族、新端点族、智能路由、guardrail 等"可单独关闭"，对核对中发现没有开关的能力，在任务报告登记给所属阶段，不在 P12 发明开关，该能力在用例里标"开关缺失"并使 §11 该行保持"实现中"。
- [x] **Step 2: 写测试与文档一节**，缺 `LITELLM_TEST_PREVIOUS_SERVER_BIN` 时 skip 记录。
- [x] **Step 3: 运行**（构建一次 server，本机可用上一个提交的构建作旧二进制），过滤 `e2e::drills::binary_swap`、`e2e::drills::disabling`、`e2e::drills::config_rollback`。
- [x] **Step 4: 提交** `test(e2e): add the rust-internal rollback drills`。

### Task 35: 备份恢复演练（含 PITR 的 runbook 部分）

**Files:**
- Modify: `tests/test_suite/suite/e2e/drills.rs`、`docs/release/dr-drills.md`

**Interfaces:**
- Produces: 用例 `e2e::drills::dump_restore_into_a_fresh_database_preserves_the_ledger`（`pg_dump -F c` 与 `pg_restore` 到一个 `litellm_drill_*` 新库，账本、预算账户、rollup 总额逐项一致，`schema_meta` 校验通过，不含 DEK 的明文）、`e2e::drills::kek_loss_without_backup_is_the_documented_outcome`（设计 §13.1 KEK 一行：凭证需重新录入、Responses 视为过期、账本不受影响）。PITR 的 runbook 部分（保留原时间线与 WAL、隔离副本提取责任记录、恢复门禁核对）只写文档；程序化部分（维护开关与导入）由 Task 36 的验收用例覆盖，实现归 P2 与 P10。

- [x] **Step 1: 写测试与文档一节**，备份命令沿用仓库已有约定（`pg_dump -U postgres -d trading_system` 样式不适用，本项目库名由 U4 提供），演练只对一次性库执行。
- [x] **Step 2: 本地运行**确认通过或 skip 记录，过滤 `e2e::drills::dump_restore`、`e2e::drills::kek_loss`。
- [x] **Step 3: 提交** `test(e2e): add the backup restore and kek loss drills`。

### Task 36: 维护开关与恢复门禁的验收用例（OD-4 方案 B，实现归 P2 与 P10）

**Files:**
- Modify: `tests/test_suite/suite/e2e/drills.rs`、`docs/release/dr-drills.md`

**Interfaces:**
- Consumes（由 P2 与 P10 交付，控制方同步到 P10 计划，P12 不实现）：引导配置 `billing.maintenance = true`，数据面实例据此拒绝新计费调用与恢复重放，`/health/ready` 暴露该状态。管理 CLI 子命令按原 `operation_id` 与 `event_id` 幂等导入责任记录，权限 `billing_admin`，子命令名与参数以 P10 落地为准，第一步用 codegraph 核对。解除维护即去掉开关重新部署并写审计行。
- Produces: 设计 §11 表 PITR 行与 §13.1 恢复门禁的验收用例：`e2e::drills::maintenance_switch_rejects_billed_calls_and_recovery_replay_and_ready_reports_it`、`e2e::drills::idempotent_import_by_operation_id_and_event_id_does_not_double_count`（重复导入不双计，证据不足保持阻断）、`e2e::drills::import_requires_billing_admin`、`e2e::drills::lifting_maintenance_writes_an_audit_row`、`e2e::drills::restore_never_resurrects_revoked_keys_or_deleted_resources`（恢复点之后的 key 吊销、权限收窄与资源删除在恢复后仍然有效）。

- [x] **Step 1: 核对** P2 与 P10 是否已交付上述开关与 CLI。未交付则本任务阻塞并回报控制方，用例不得先于实现提交。
- [x] **Step 2: 写失败测试，运行确认失败**（过滤 `e2e::drills::maintenance`、`e2e::drills::idempotent_import`、`e2e::drills::import_requires`、`e2e::drills::lifting`、`e2e::drills::restore_never`，构建 server 一次）。
- [x] **Step 3: 在 `dr-drills.md` 写 PITR 一节**：保留原时间线与 WAL、隔离副本提取责任记录、按恢复门禁核对后解除维护模式的步骤与证据。
- [x] **Step 4: 运行确认通过并提交** `test(e2e): add the maintenance switch and restore gate acceptance cases`。

## Part E：切换 runbook、检查清单与值守

### Task 37: A.3.10 的 22 个定时任务逐项核对

**Files:**
- Create: `tests/test_suite/suite/app/jobs_p12.rs`
- Modify: `tests/test_suite/suite/app/mod.rs`

**Interfaces:**
- Consumes: `app::jobs::{Job, DynJob, JobScheduler}`、`ports::jobs::JobName`，以及 P1 至 P10 各阶段在启动装配中注册的任务集合。注册表访问器的真实名字以 P8 Task 66、67（`job_metrics_cover_every_registered_job` 遍历的那个）落地为准，第一步用 codegraph 核对。
- Produces: 用例 `app::jobs_p12::every_a3_10_job_is_registered_or_documented_not_applicable`（读 Task 2 抽取的 A.3.10 22 行，每行的"新映射"要么是启动装配里已注册的 `JobName`，要么在设计里记为不适用且带理由，缺一失败）、`app::jobs_p12::no_registered_job_is_missing_from_the_roadmap_ownership_list`（路线图"后台任务归属"一节列出的任务名都在注册表中，反之亦然）。

- [x] **Step 1: 核对访问器，写失败测试，运行确认失败**（过滤 `app::jobs_p12`）。
- [x] **Step 2: 实现测试**（只读注册表与设计抽取结果，不改生产代码），运行确认通过。无注册表访问器时登记给 P8，不新增生产 API 只为本测试。
- [x] **Step 3: 提交** `test(app): check the 22 background jobs of appendix a3.10 one by one`。

### Task 37b: PG 连接池的 RDS IAM 令牌认证与 DB 健康看门狗（[用户裁定 2026-12-06：ruling 92]）

来源：附录 A.3.10"DB 健康看门狗、Prisma IAM token 刷新循环"行（审计 2026-12-06 D4）；契约写在设计 §8.13 回写（ruling 92）。参考 `litellm/proxy/db/prisma_client.py` 的 `_token_refresh_loop`（提前 180 s 刷新）与 `litellm/proxy/utils.py` 的 `_db_health_watchdog_loop`（30 s、5 s 探测超时、15 s 冷却、只读重建退避上限 600 s）。

**Files:**
- Modify: `crates/infra-cloud-auth/src/rds.rs`（`RdsTokenIssuer`）
- Create: `crates/infra-postgres/src/pool_auth.rs`（`PgCredential`、`DbTokenSource`、刷新任务）、`crates/infra-postgres/src/pool_watchdog.rs`（`PoolWatchdog`）
- Modify: `crates/infra-postgres/src/{pools,error,lib,jobs,listener,responses,snapshot}.rs`、`crates/server/src/{config,startup,p4_wiring}.rs`、`config/litellm.example.toml`
- Test: `tests/test_suite/suite/infra_postgres/pools.rs`、`tests/test_suite/suite/infra_cloud_auth/rds.rs`、`tests/test_suite/suite/server/p3_wiring.rs`

- [x] **Step 1: 令牌源与凭证**：`RdsTokenIssuer::issue(host, port, user)` 返回令牌与到期时刻；`PgCredential::{Url, RdsIam}`，`PgPools::connect_with` 每池签发一次，签发失败 `PoolError::IamToken`，不退回密码。
- [x] **Step 2: 刷新**：池内任务在最早到期前 `refresh_before` 全部重签后 `set_connect_options`，已打开连接保留；失败记 ERROR 并按 `retry_interval` 重试；`LISTEN` 与任务锁会话每次建连取当前令牌。
- [x] **Step 3: 看门狗**：`PoolWatchdog::check` 探测六个池，超时或连接类错误、主库会话只读时重建（冷却与加倍退避），server 监督循环 `db_watchdog` 写 ERROR 并发运维告警。
- [x] **Step 4: 配置与启动**：`[postgres.rds_iam]`、`[postgres.watchdog]` 校验（退出码 2），解析后的 URL 经 `pools::check_iam_url`（无密码、TLS），`step = postgres`、`error_kind = postgres_rds_iam_invalid`（复审 2026-12-06b N14：原记在 `secrets_kek` 步骤下，已改正，用例断言 `step`）。
- [x] **Step 5: 用例**（编译与运行由协调方在 slot 内执行）：过滤 `infra_postgres::pools`、`infra_cloud_auth::rds`、`server::p3_wiring::rds_iam_and_watchdog_rules`；真实 RDS 为 live 用例 `infra_postgres::pools::rds_iam_pools_connect_to_real_rds_with_a_signed_token`（欠账，登记归 live-debt-gate 通道）。
- [x] **Step 6: 提交** `feat(postgres): RDS IAM token authentication of the pools and a DB health watchdog`。
- [x] **Step 7（[协调方按推荐裁定 2026-12-06：ruling 105]）**：最后一个 `PgPools` 句柄丢弃时停止刷新任务（`StopOnDrop`），用例 `infra_postgres::pools::dropping_every_handle_of_a_pool_set_stops_its_token_refresh`。

### Task 38: 观测与告警基线

**Files:**
- Create: `docs/parity/alert_baseline.toml`、`docs/release/alert-baseline.md`、`tests/test_suite/suite/release/{mod.rs, baseline.rs}`
- Modify: `tests/test_suite/suite/main.rs`（`mod release;`）

**Interfaces:**
- Produces: `alert_baseline.toml` 的每个 `[[rule]]` 含 `name`、`category`（设计 §8.9 的六类：请求、计费、配置传播、后台任务、outbox 与目的地、授权与 MCP）、`metric`、`threshold_normal`、`threshold_on_call`（OD-8 的值守值）、`window`、`severity`。用例 `release::baseline::every_baseline_metric_is_exposed_by_a_running_server`（起 `ServerProcess`，抓取 P8 的 `/metrics` 端口，断言每个 `metric` 名出现在暴露文本中，只比名字不比数值）、`release::baseline::every_section_8_9_category_has_at_least_one_rule`、`release::baseline::on_call_thresholds_are_never_looser_than_normal`。基线覆盖设计 §8.9 列出的类：未决 operation 数与最老年龄、恢复任务滞后、outbox 与 `event_log` 积压与各目的地游标延迟、`price_missing`、准入与结算事务时延与锁等待、异步作业轮询吞吐、配置快照版本与年龄与 NOTIFY 延迟与 LISTEN 重连、后台任务最近成功时间与失败次数、请求失败率与上游时延与 TTFT、请求日志丢弃计数（`litellm_request_log_dropped_total`）。

- [x] **Step 1: 核对** P8 暴露的真实指标名（本计划只引用设计与 P3 已落地的名字，如 `litellm_requests_total`、`litellm_request_failures_total`、`litellm_request_duration_seconds`、`litellm_gateway_overhead_seconds`）。未实现的指标登记给 P8。
- [x] **Step 2: 写失败测试，运行确认失败**（过滤 `release::baseline`，构建 server 一次）。
- [x] **Step 3: 写基线文件与说明文档**（人读文档写明每条规则的第一响应动作指向 Task 40）。
- [x] **Step 4: 运行确认通过并提交** `feat(release): add the alert baseline and the check that every metric is exposed`。

### Task 39: 切换 runbook 与上线检查清单

**Files:**
- Create: `docs/release/cutover-runbook.md`、`docs/release/go-live-checklist.md`、`docs/release/cleanup-attestation.toml`
- Modify: `xtask/src/release.rs`（`cutover` 档读取清单中机器可核对的项）
- Test: `tests/test_suite/suite/xtask/release.rs`、`tests/test_suite/suite/e2e/drills.rs`

**Interfaces:**
- Produces: runbook 章节与顺序。T-90 至 T-0 的准备：对等冻结、录制窗口、基准环境、演练。"新旧并行"只指上线窗口内的两件事：试用中的 Python 实例在窗口内停止，以及内部灰度期间的租户只在新系统使用（设计 §13 门禁 5）。数据迁移：无（D9）。新系统建组织、团队、模型、凭证与授权文件的方法按 P10、P11 交付的 CLI 与 Terraform provider，runbook 只引用其命令。`db init` 只在空库运行，Helm `db-init` Job 只首次安装运行，升级不运行 DDL。**不可回头点**：客户端切到新入口。其前的中止判据：`xtask release-gate --profile cutover` 任一阶段失败、预发演练失败、灰度期出现未决 operation 积压、G9 失败。其后的回滚只有 Rust 内三层（D8）。值守模式按 OD-8。切换后清理：不保留任何 Python LiteLLM 实例、镜像、部署配置与运维脚本（设计 §13"清理"），`cleanup-attestation.toml` 记录每个环境的核对日期与核对人，`xtask zero-python` 与镜像扫描（P11 Task 34 的 `xtask zero-python --image <tar>`，tar 来自 P11 的构建产物，不需要容器运行时）在报告里留证。
- 权限与审计（Review Focus 6）：每个特权步骤写明执行角色（`platform_admin`、`billing_admin`、运维）与审计验证命令，master key 只作 break-glass，切换后轮换并记审计。runbook 里每条命令都以真实路径为准（`/health/live`、`/health/ready`、`/health/backlog`、`/health/drain`、`GET /admin/v1/billing-operations?state=uncertain`、`POST /admin/v1/billing-operations/{id}/resolve`）。
- `release::Cutover { pub gates_green: bool, pub no_open_rows: bool, pub artifacts_valid: bool, pub replay_fresh: bool, pub bench_conforming: bool, pub drills_recorded: bool, pub live_debts_cleared: bool, pub python_free_path: bool, pub version_ga: bool, pub cleanup_attested: bool }`，由 `release-gate --profile cutover` 计算，go-live 清单里这些项直接引用其输出。**[用户裁定 2026-12-06：ruling 90]** `cleanup_attested` 已移出 `Cutover`（九项），清理核验改由切换后的 `release::post_cutover_check` 与 `xtask post-cutover-check` 承担；用例 `release::cutover_profile_fails_without_a_cleanup_attestation` 由 `xtask::release::cutover_state::cutover_conditions_do_not_include_the_cleanup_attestation` 与 `xtask::release::cutover_state::post_cutover_check_blocks_without_a_complete_cleanup_attestation` 取代。

- [x] **Step 1: 写失败测试**：`release::cutover_profile_fails_while_any_row_is_open`、`release::cutover_profile_fails_without_a_cleanup_attestation`、`e2e::drills::rehearsal_privileged_steps_leave_audit_rows`（预发或本机 `ServerProcess` 上执行 runbook 中的特权步骤序列：建组织、签发 key、`resolve` 一个 uncertain，断言每步在 `audit_log` 有行，`audit_log` 表见 `scripts/schema.sql`）。
- [x] **Step 2: 运行确认失败，实现 `Cutover` 与用例，运行确认通过**。
- [x] **Step 3: 写两份文档**，文风遵循仓库约定（不用破折号、少用分号与冒号），每个步骤一个可核对的动作与预期结果。
- [x] **Step 4: 提交** `docs(release): add the cutover runbook and the go-live checklist`。

### Task 40: 值守手册

**Files:**
- Create: `docs/release/oncall-handbook.md`

- [x] **Step 1: 写手册**，按告警类别（Task 38 基线与 P8 的 27 种告警类型，类型名以 P8 `AlertType` 落地为准）给出：现象、第一响应动作、升级条件、要查的真实端点与指标。必须覆盖：uncertain 人工核对（`billing_admin` 经 `resolve`，写 `billing_resolutions`，预算按核对金额释放）、单组织大量 uncertain 只停该组织在该 deployment 的准入、leader 切换与 outbox 堆积、PG 故障切换与 `lease_ttl`、Redis 全丢后的预期后果、KEK 轮换前置（所有实例已加载新 KEK）、能力开关关闭步骤、配置回退步骤、`/health/drain` 的使用。每条动作带验证命令。
- [x] **Step 2: 核对** 手册里出现的每个端点、配置键与指标名都在代码或设计中存在（逐个 codegraph 或 Read 确认，不凭记忆），不存在的删除而不是保留。
- [x] **Step 3: 提交** `docs(release): add the on-call handbook`。

### Task 41: 切换后清理核对

**Files:**
- Modify: `docs/release/cleanup-attestation.toml`、`docs/release/cutover-runbook.md`

- [ ] **Step 1**：`cleanup-attestation.toml` 的记录形态：`[[environment]] name`、`checked_by`、`checked_at`、`python_instances = 0`、`python_images = 0`、`python_deploy_configs = 0`、`python_ops_scripts = 0`。`release-gate --profile cutover` 要求每个已知环境一条。**[用户裁定 2026-12-06：ruling 90]** 改为 T-0 之后的 `xtask post-cutover-check` 要求每个已知环境一条，未通过即阻断上线收尾；不再是 `release-gate --profile cutover` 的条件。
- [ ] **Step 2**：该任务在切换后执行，设计 §13 的"清理"是上线的收尾。切换前只交付文件骨架与检查。
- [ ] **Step 3: 提交** `docs(release): add the post-cutover cleanup attestation`（骨架部分随 Task 39 提交，本任务只在切换后追加记录）。

### Task 39b: GA 版本切到 1.0.0（承接 P11 OD-12，D11）

**Files:**
- Modify: 根 `Cargo.toml`（`[workspace.package] version`）、`Cargo.lock`、`docs/release/cutover-runbook.md`
- Test: `tests/test_suite/suite/xtask/release.rs`

**Interfaces:**
- Consumes: P11 的 `xtask release-check`（断言 `litellm-client` 主版本等于 `crates/client/openapi/admin-v1.json` 路径前缀 `/admin/v<N>` 的 `N`，`0.y.z` 阶段视为通过并打印 OD-12 提示，P11 Task 12 与 42b 相关）。
- Produces: GA 时 `litellm-client`、`litellm-cli` 与 server 同步为 `1.0.0`。`release-gate --profile cutover` 在 Preconditions 里要求 `release-check` 不再打印"0.y.z 预发布"提示，即版本已切换。

- [ ] **Step 1: 写失败测试**：`release::cutover_precondition_fails_while_the_client_version_is_pre_1_0`、`release::cutover_precondition_passes_when_client_major_equals_the_admin_api_major`。（两名不存在：主版本一致由 `xtask::release_check::the_client_major_must_equal_the_api_path_major_from_ga_on` 覆盖（`0.1.0` 报 `PreRelease`、`2.0.0` 对 `/admin/v1` 拒绝）；"客户端为 1.0 之前时 cutover 前置条件失败"没有用例，列给 lane closure-tests）[closure-docs 2026-12-06，复审 2026-12-06c T15]
- [ ] **Step 2: 运行确认失败，切换版本，运行确认通过**（过滤 `release::cutover_precondition`，`xtask release-check` 与 `xtask deps` 各运行一次）。版本切换在 `rc` 报告之后、`cutover` 之前完成，属于源码改动，故其后需要重新运行 `release-gate`（D10）。**[用户裁定 2026-12-06：ruling 90]** 版本切换在冻结发布候选 tip 之前提交，该提交即发布候选 tip；基准、演练、预发演练与 cutover 门禁都在其上产生记录，源码 tip 有效性规则不变（用例 `xtask::release::records_on_the_bumped_rc_tip_stay_valid_and_records_from_before_the_bump_are_stale`）。
- [ ] **Step 3: 提交** `chore(release): bump the client, cli and server to 1.0.0 for ga`。

### Task 40b: [运行] 登记册欠账清偿（用户已决定切换前必须补验，不接受"没装"作为不适用）

**Files:**
- Create: `docs/parity/live_debts.toml`
- Modify: `xtask/src/release.rs`（`LiveDebts` 阶段）、`docs/superpowers/live-acceptance-register.md`
- Test: `tests/test_suite/suite/xtask/release.rs`

**Interfaces:**
- Produces: `docs/parity/live_debts.toml` 抄录登记册第 2 节的 51 个已写入的 live 用例 id（G1 至 G13 与 G15 的用例，P3 Task 32 落地后的 Ollama 用例并入），每条 `{ test = "<完整 test id>", group = "G9", waived_by = "" }`，`waived_by` 非空时必须指向 `waivers.toml` 中一条经设计允许的"不适用"记录。`release::live_debts_stage(debts: &LiveDebts, runs: &[RunArtifact], waivers: &[Waiver]) -> Vec<ParityFinding>`。cutover 的 Preconditions 加"登记册全部 skip 已清偿或有设计允许的不适用"：每个 id 须在某次有效运行中为 `ok`，否则失败。
- 清偿任务（每组一个检查项，不装系统库，凭据缺失的标"需用户提供"，U10 与既有 U2 至 U4）：G1 开 `LITELLM_TEST_NETWORK=1`（含 node 与 npm，无费用）。G2 至 G4 云凭证（AWS 的 RDS IAM 一项最贵）。G5 Vault 开发实例。G6 Conjur。G7 Redis Cluster 与切换命令。G8 一次性主备 PG 与切换命令。**G9 Keycloak 26 与 JDK 21（需用户提供，可提前）**。G10 Entra 租户。G11 测试域名与 TXT。G12 Okta 与 Entra 的 SCIM 录制（登记册第 6 节记录：录制变量与驱动在代码里尚不存在，需 P6 补驱动后才能录制，列入同步清单）。G13 SoftHSM2 与 Ed25519 测试 key。**G15 Ollama 与模型（需用户提供，可提前）**，对应 P3 Task 32 的 live 用例与 SDK 流式用例。

- [ ] **Step 1: 写失败测试**：`release::every_live_debt_test_id_must_be_ok_in_a_valid_run`、`release::live_debt_ids_must_exist_in_the_test_list`、`release::a_waived_debt_needs_a_matching_waiver_record`、`release::live_debt_stage_is_blocking_in_cutover_and_reporting_in_rc`。
- [ ] **Step 2: 运行确认失败，实现，运行确认通过**，抄录 51 个 id（以登记册第 2 节与 `--list` 输出核对，不凭记忆）。**实现期回写**：实际 id 数为 60（登记册第 2 节第 1 至 48 行与第 51 行共 49 个，第 52 至 54 行 3 个，G15 的 8 个 Ollama 用例；第 49、50 行 SCIM 回放用例已不再 skip，不计入欠账），`waived_by` 指向 `waivers.toml` 记录的 `row`，阶段接受 profile 参数（cutover 阻断、rc 只报告）。
- [ ] **Step 3: [运行]** 用户提供各组环境后，以 `LITELLM_TEST_MODE=release` 清偿，每清偿一组在登记册把该组改为已清偿并附运行产物路径。
- [ ] **Step 4: 提交** `feat(xtask): add the live debt stage and the live debt list`。

---

## Part F：台账回填与阶段收尾

回填的规则：每个任务只为**当前设计中状态已是"已验收"**的行写 evidence，其余行不写，由 `xtask parity` 报告为 open。evidence 的 test id 必须取自各阶段计划与代码里真实存在的用例，第一步先用 `xtask`（Task 4 的 `--list` 输出）核对存在性。

### Task 42a: 回填 A.1（215 个 provider 行）
**Files:** `docs/parity/ledger.toml`。依据 P5 的 `provider_ledger.toml` 与各批 live 用例（`e2e::p5_<batch>_live::*`），一个家族一条 evidence，`kind = "replay"`（回放）加一条 `kind = "live"`（`fresh = "hours72"`，batch、fine-tune、video 族用 `days7`）。- [ ] **Step 1** 写 `parity::ledger_covers_every_a1_row_that_the_design_marks_accepted`（不存在：同一规则由通用用例 `xtask::parity::accepted_row_without_evidence_fails` 断言，门禁对已验收而无 evidence 的行报 R3）[closure-docs 2026-12-06，复审 2026-12-06c T15]；- [ ] **Step 2** 回填并运行；- [ ] **Step 3** 提交 `chore(parity): backfill the ledger for appendix a1`。

### Task 42b: 回填 A.2 的 g01 至 g12
**Files:** `docs/parity/ledger.toml`。覆盖 Chat、Responses 与 Realtime、Messages、Google 原生、Images 与 Audio 与 Video 与 OCR、Files 与 Batches 与 Fine-tuning、Vector stores、Assistants 与 Containers 与 Evals、Skills、utils、Passthrough、Claude Code 网关。P3、P4、P5 的验收用例，`p4_exit.rs` 中的具名用例（如 `responses_cache_returns_distinct_ids`）。- [ ] **Step 1** 测试 `parity::ledger_covers_every_a2_g01_to_g12_row_marked_accepted`（不存在：同一规则由通用用例 `xtask::parity::accepted_row_without_evidence_fails` 断言，门禁对已验收而无 evidence 的行报 R3）[closure-docs 2026-12-06，复审 2026-12-06c T15]；- [ ] **Step 2** 回填；- [ ] **Step 3** 提交 `chore(parity): backfill the ledger for appendix a2 g01 to g12`。

### Task 42c: 回填 A.2 的 g13 至 g25
**Files:** `docs/parity/ledger.toml`。覆盖 Claude Code 插件市场、MCP（93 行，P7）、A2A、Agent traces、Workflows、Memory、Decisions、Guardrails（P8）、Policies、Prompts、Tool 管理、SSO 与 SCIM（P6）、Onboarding。其中 MCP 互操作矩阵（5 个协议版本乘 3 种传输）的用例用域选择器时必须带 `reviewer`。- [ ] Step 1 至 3 同上，提交 `chore(parity): backfill the ledger for appendix a2 g13 to g25`。

### Task 42d1: 回填 A.2 的 g26 至 g37
**Files:** `docs/parity/ledger.toml`。覆盖 Keys、Users 与 Teams 与 Orgs、Models、模型目录、Anthropic beta headers、智能路由、Router 设置、Spend 与 Analytics 与 Audit、Budgets 与 Tags、成本设置、FinOps 导出、Subscription accounts（按设计 A.2 的出现序 g26 至 g37，第一步核对每个域号对应的标题）。- [ ] Step 1 至 3 同上，提交 `chore(parity): backfill the ledger for appendix a2 g26 to g37`。

### Task 42d2: 回填 A.2 的 g38 至 g49
**Files:** `docs/parity/ledger.toml`。覆盖 Cache 管理至 Health（g38 至 g49，P2、P3、P8、P9、P10）。`/health/*` 行按 P1 D24 的分配：P1 验收 6 行，其余分属 P3、P6、P8、P10。- [ ] Step 1 至 3 同上，提交 `chore(parity): backfill the ledger for appendix a2 g38 to g49`。

### Task 42e: 回填 A.3 与 §11 场景表
**Files:** `docs/parity/ledger.toml`。A.3 各清单的状态已在设计的表里（Task 2a），这里只绑定 evidence。§11 场景表每行绑定：本地用例、live 用例或 `drill` 产物，P12 自己的演练行绑定 Task 31 至 35 的用例。A.3.3.1 的 D-* 行按 P3 验收后的状态。- [x] Step 1 写 `parity::gate_rules::every_s11_row_has_an_evidence_entry_or_is_reported_open`（2026-12-06，lane parity-s11：真实设计与真实台账，`rc`、无运行、产物一律无效；有 evidence 的 §11 行不在 open 且必有 R3，没有的只报 R2 并列入 open，测试把 open 清单打印到 stderr）；- [ ] Step 2 回填；- [ ] Step 3 提交 `chore(parity): backfill the ledger for appendix a3 and the section 11 matrix`。

### Task 42f: 回填 A.4 与 A.4.1
**Files:** `docs/parity/ledger.toml`。依据 P11（CLI、VS Code 扩展、Terraform provider、镜像、Helm、compose、Homebrew）的验收用例。`不适用` 行的理由由设计原文携带，不重复。- [ ] Step 1 至 3 同上，提交 `chore(parity): backfill the ledger for appendix a4`。

### Task 42g: 无路由、无处置的 A.2 与 A.3.12 行（[用户裁定 2026-12-06：ruling 91]）

来源：审计 2026-12-06 D3。

**Files:**
- Modify: `crates/api-http/src/{inference,capability_switch,request_log_mw,data_plane_openapi,resources}.rs`、`crates/protocol/src/vector_stores.rs`、`crates/ports/src/provider.rs`、`crates/infra-providers-openai/src/vector_stores.rs`、`crates/app/src/resources/{vector_stores,vector_store_api}.rs`
- Modify: `docs/parity/ledger.toml`、`tests/test_suite/fixtures/admin/parity/{g26-keys,g28-models}.toml`、设计附录 A.2 g04、g07、g26、g28 与 A.3.12 的行
- Test: `tests/test_suite/suite/api_http/{gemini_routes,capability_switch,resources_routes}.rs`、`tests/test_suite/suite/app/resources/vector_stores.rs`、`tests/test_suite/suite/infra_providers/{openai_resources,ragflow_vector_stores}.rs`

- [x] **Step 1: 无前缀 Gemini**：`POST /models/{*spec}` 挂同一个 `gemini` 处理函数与策略（`generateContent`、`streamGenerateContent`、`countTokens`），能力开关与请求日志归 Gemini 族，数据面表登记；原"已验收"的无前缀 `generateContent` 行此前并未挂载，改绑真正请求它的用例。
- [x] **Step 2: vector store files 更新与内容**：`POST .../files/{file_id}`（只收 `attributes`）经 `ManagedResourceService::update`（可见范围 SSOT），`GET .../files/{file_id}/content` 改写 provider id 并带下载头；端口默认发送前拒绝，`OpenAiFamilies` 按参考实现；不计费（第 68 条）。
- [x] **Step 3: 不适用**：旧 `/vector_store/{new,info,list,update,delete}`、`/key/health`、`/credentials/{name}/jwks`、A.3.12"enterprise routes"与"UI CRUD"，状态格括号内写理由并带裁定标记，不需要 waiver；g26、g28 parity fixture 同步。
- [x] **Step 4: 提交**（三个提交，见 progress.md 的 route-dispositions 节）。

### Task 43: 阶段收尾、回写与全量验证

**Files:**
- Modify: `docs/superpowers/plans/2026-11-01-rust-rewrite-roadmap.md`（P12 节状态、`xtask parity` 已落地、ADR 归属表 P12 行、live 欠账表追加 U1、U5 至 U7、U9、U10 的非环境项，环境项沿用 G7、G8、G9、G14 至 G17 既有号；P12 入口句改为"工具层在 P8 退出后可开工，运行层需 P0 至 P11 全部退出与用户环境"，D7）、`docs/superpowers/live-acceptance-register.md`（追加 P12 行，环境项沿用既有 G 号，不新开）、设计 `docs/superpowers/specs/2026-10-31-rust-rewrite-design.md`（§11 回写 D1 至 D5、D10、D12 与 `xtask parity`、`release-gate`、`strict-scan` 的实现事实，其中分层门禁一句改为"canary 即同一条 release-gate 命令的全量运行，消费其产物并校验源码 tip"，7 天档日程标 [待设计方决定]；§13 补一句"带审阅理由的不适用须有 waiver 或设计方决定标记，rc 档只报告 open 行"；§13.1 回写 OD-5 的取值并补维护开关与导入机制（OD-4 方案 B，与 P2、P10 同步）；附录 A 序言说明状态只在设计表里，台账只做证据映射）、`tests/test_suite/ENVIRONMENT.md`（`LITELLM_TEST_PREVIOUS_SERVER_BIN` 与 drill 变量）、本计划（执行期裁定与对照表回写）、`docs/adrs/adr_050_*.md`（编号由控制方预分配：parity 台账、源码 tip 规则与严格发布模式，取代路线图中"P12 落地前用人工核对清单"的临时做法）

- [ ] **Step 1: 阶段收尾验证**（各一次）：`cargo fmt --all -- --check`、`cargo clippy --profile release-fast --workspace --all-targets -- -D warnings`、`xtask sqlx-prepare --check`、`xtask zero-python`、`xtask deps`（单独）、`cargo build --profile release-fast --all-features`、`cargo test --profile release-fast --test test_suite`，期望全部通过，`dist/test_suite/skipped.tsv` 只含欠账总表内的 live 项加本计划新增的 U 类项。
- [ ] **Step 2**：`xtask parity --profile rc` 对真实设计与台账运行，期望只有 open 行报告（`rc` 不因此失败），没有 R1、R3、R4、R5、R9、R10、R11 类的结构性 finding，把 open 行数写入提交正文。
- [ ] **Step 3**：回写设计、路线图、欠账总表与本计划，设计 ↔ 计划对照表同步更新。设计、计划、代码三者不一致时禁止合并。
- [ ] **Step 4: 提交** `docs(plan): write back the p12 results to the design, roadmap and register`。

---

## 设计 ↔ 计划对照表

正向（设计条目 -> 任务）。

| 设计条目 | 要求 | 任务 |
|---|---|---|
| §1 | 完整替换，零遗留，切换后无 Python 实例 | 8（`zero-python` 与 PATH 检查）、39、41（清理核对） |
| §2.1 第 1 项 | 纯 Rust，零 Python | 8、39（镜像扫描留证） |
| §2.1 第 2 项 | 不兼容旧 API 与配置 | D9（无迁移）、39 |
| §2.1 第 3 项 | 附录 A 全部行"已验收"或"不适用" | 1、2a、2 至 6、42a 至 42f |
| §2.1 第 4 项 | 企业能力由授权机制开放，须含授权开关用例 | 5（R10）、3（`license_gate`）、42c |
| §2.1 第 5 项 | 官方 crate 筛选移植 | 不适用（P0 至 P5 已落实，非 P12 范围） |
| §10 指标表 | 网关开销 G1、首字节 G2、热点 G3、outbox G6、内存 G7、启动 G8、未决积压 G9 | 12、13、16、18、19、20、21、23、24 |
| §10 计费责任与可用性 | 已确认提交不丢，PG 不可提交时停新计费调用 | 30、31（RPO 与 503）、19（G9） |
| §10 往返清单 | 每个条件项单独计量，必选非关键路径行（含请求日志入队）不算条件项 | 17 |
| §10 门槛已冻结 | 数值与方法只经 ADR 修订 | 13（只用 adr_007 公式）、21、24（结果文档与 adr_035 状态行注记，不新增 ADR） |
| §11 入口与覆盖率 | 唯一入口，domain 与 admission、billing、router 100%，app 其余 90% | 8（一次测试调用，D5）、10（llvm-cov 包一层） |
| §11 凭证与录制 | 用户提供凭证，录制入库，secret 扫描 | 26、27、29（`replay-scan` 入 8） |
| §11 零 Python 门禁 | 仓库、构建与测试环境、运行镜像 | 8（PATH 检查与镜像扫描）、39 |
| §11 对等矩阵门禁 | 每个"已验收"有 test id | 1 至 6 |
| §11 Provider 与发布门禁 | release 与 record 缺依赖失败，分层 72 小时与 7 天，报告字段 | 7、8、9、3（`fresh`）、5（R6）、D12 |
| §11 协议一致性 | MCP 矩阵、Playwright、VS Code 与 Terraform、SDK 契约 | 42c、42f（evidence `kind = "sdk"` 与 `local`） |
| §11 集成与故障注入表 | 每行必须进发布矩阵 | 2（`S11:` 行抽取）、5（`FromEvidence`：无 evidence 为 open，有 evidence 按已验收走 R3、R6、R10，2026-12-06 回写）、6（R8 对 §11 evidence）、42e |
| §11 压力验收 | k6 开环加 Rust TTFB 探针，span 采样，检查未决 operation | 16、18、19、21 |
| §11 P2 回写（故障注入本地方式） | 只终止本用例后端与 CLIENT KILL | 30（目标策略沿用同一原则） |
| §13 门禁 1 | 附录 A 100%，带审阅理由的不适用 | 5（R2、R4）、6、D4 |
| §13 门禁 1（[用户裁定 2026-12-05：ruling 57]） | `approvers.toml` 只列用户一人；单人名单下一人可兼任提议、批准、引入提交、录制与审阅，两人以上恢复两两不同（adr_050 决定 7） | 3（`Approvers::holds_every_role`、`parse_waivers`）、5（R4）、6（作者校验）、26（`RecorderIsReviewer`、`WaiverApproverIsProposer`） |
| §13 门禁 2 | 零 Python | 8、39 |
| §13 门禁 3 | 严格发布模式全部通过，含压测、SDK 契约与故障注入 | 8、21、23、24、31 至 36、40b |
| §11 Provider 与发布门禁（live-debt-gate 回写 2026-12-06） | skip 行 id 等于 libtest id（`test_id!()` 派生）；live skip 无欠账行或 id 不在测试清单即阻断（rc 与 cutover） | 8、40b（`live_skip_findings`，`live_debts.toml` 215 条（208 条加 2026-12-06 与并行 lane 对账的 +8、-1；`suite/xtask/release.rs` 断言 215）） |
| §13 门禁 3（live-debt-gate 回写 2026-12-06） | 基准裁决须恰含 G1–G9 全部门槛（g6a、g6b、g6c 与 g6 聚合），缺少、重复或未知即不通过 | 8、21（`Verdict::gate_set_problems`、`bench_verdicts_stage`） |
| §13 清理（[用户裁定 2026-12-06：ruling 90]） | 清理核验移出切换门禁，T-0 之后由 `post-cutover-check` 校验并阻断上线收尾 | 39（`Cutover` 九项）、41（`post_cutover_check`） |
| §13 上线（[用户裁定 2026-12-06：ruling 90]） | 1.0.0 版本号在冻结发布候选 tip 之前提交，记录在该 tip 上产生且保持有效 | 39b、40b |
| §13 门禁 4 | 离线回放加有状态族预发演练 | 25 至 29 |
| §13 门禁 5 | 全部组织、模型、凭证、授权文件就绪，内部灰度 | 39（runbook 与清单）、5（`rc` 档） |
| §13 对等基线冻结 | 基线 `a713ed6bab`，冻结日 | 1（基线提交核对）、29（排期）、OD-7 |
| §13 对等基线冻结（[用户裁定 2026-12-05：ruling 58]） | 冻结日 2026-12-31，切换日 2027-01-29，严格门禁 2027-01-28，录制窗口 2027-01-01 至 2027-01-25 减 `T_review` | 29（`docs/release/replay-schedule.md` 日历）、39（runbook 与检查单日期）、40b（live 欠账环境 2027-01-25 前到位）、31 至 32（演练 2027-01-27 前） |
| §13 门禁 3（live 欠账，最终审计 2026-12-05） | 每条 live 欠账有 owner 与 reason；P5、P7、P8 已写用例入 `live_debts.toml`；必需演练 id 为完整测试路径 | 8（`live_debts` 与 `drill_records` 阶段）、31、32、40b |
| §8.13 `secret://file/` 宿主文件引用与 §8.27.4 compose（[用户裁定 2026-12-05：compose 用 secret://file/ 挂载密钥文件]，ruling 54） | 只由 `Resolver::bootstrap()` 读引导配置中的文件引用；运行期解析、`SecretProbe` 与凭证写入（admin API、种子，所有作用域）拒绝；绝对路径、无 `.` `..` 空段；去一个结尾换行；缺失 `NotFound`、空 `Malformed`、不回显内容；compose 以 Docker secrets 挂到 `/run/secrets/<name>`，删除 `.env.example` | 不在原任务表内：协调者授权由 ops-evidence 车道补建（提交 `f481aae0cf` 设计、`78b79b5e8a` 后端与用例、`912ef75f82` compose）；用例见 progress.md「ops-evidence」节 |
| §13 上线 | 不做迁移，不可回头点与中止判据 | D9、39 |
| §13 回滚 | Rust 内版本、开关、配置三层 | D8、34 |
| §13 清理 | 无 Python 实例、镜像、配置、脚本 | 39、41 |
| §13 长连接与发布 | 按连接类型排空 | 33 |
| §13.1 PG 节点故障 | RPO 0，RTO 分钟级，同步副本 | 31、OD-5 |
| §13.1 PG 逻辑损坏与 PITR | 隔离副本、恢复门禁、维护开关与导入 | 35（runbook）、36（验收用例，实现归 P2 与 P10） |
| §13.1 Redis | 全丢后果 | 32 |
| §13.1 KEK | 丢失且无备份的后果 | 35 |
| §13.1 实例 | 重新调度，恢复任务接管 | 33 |
| §13.1 单区域 | 跨区域不在 V1 | 不适用（非范围） |
| 附录 A.1 | provider 行与凭证就绪列 | 1、5（R7）、42a |
| 附录 A.2 | 全部已接入路由与能力域 | 1、42b、42c、42d1、42d2 |
| 附录 A.3 | 非路由能力，A.3.10 的 22 个任务（**[收尾核对 2026-12-05]** 与设计 A.3.10 一致：设计表列 22 个编号任务，另列 16 项 22 项之外的调度与循环，共 38 项；审计 2026-12-05 所说"27"未能在设计表中复现，按设计计数保留 22） | 2a、2、37、42e |
| 附录 A.4 与 A.4.1 | 交付物与 SDK 替代 | 2a、2、42f、39b（版本） |
| ADR-028、ADR-029 | 完整替换与 Rust 内回滚的验证 | 8、34、39 |
| 路线图 P12 的 R6 与 adr_010 | 回放验收标准 | 25 至 29 |
| 路线图 P3 节 G3 重测（adr_035） | 完整混合负载重测取代临时结论 | 24 |
| 路线图 P2 节 G3 吞吐正式测量 | adr_007 §2 环境上的事务级测量 | 23 |
| 路线图"live 验收欠账登记"与欠账总表 | 51 个被 skip 的用例清偿后才能切换 | 7、8（skip 即失败）、40b、43（登记） |
| P11 OD-12 | GA 时 client、CLI、server 为 1.0.0 | 39b |
| §13.1 RTO 冻结值（用户裁定 2026-12-05 第 64 条，OD-5 已决定）（收尾增补 2026-12-05） | PG 节点故障 120 s（等于 `billing.pg_failover_rto` 默认值）、Redis 全部丢失后 30 s 内 ready、实例重新调度由 G8 的 2 s 启动门槛覆盖；配置默认值已一致，无代码改动 | 31、32、33 |
| §13 对等冻结日与 adr_010 §3 录制窗口的日历（用户裁定 2026-12-05 第 58、66 条，OD-7 与 U7 已决定）（收尾增补 2026-12-05） | 冻结日 2026-12-31、切换日 2027-01-29、`T_review` 5 天、`T_live` 7 天；按 UTC 求值的日历写入 `docs/release/replay-schedule.md` | 29、40b |
| ADR-029 的 ADR 文件（收尾增补 2026-12-05） | 设计 ADR-029 落为 `docs/adrs/adr_055_rollback_only_inside_rust.md`，验证用例 `e2e::drills::rollback::*` 三条；设计 §14 ADR 表 029 行已指向 `adr_055` | 34、39 |
| 附录 A.2 g49 运维行与 `/metrics`（用户裁定 2026-12-05 第 52 条）（收尾增补 2026-12-05） | `/metrics` 两行"已验收"，g49 计数为 10 加 `/metrics` | 1、42b |
| 附录 A.3.2 agent_365（用户裁定 2026-12-05 第 49 条）（收尾增补 2026-12-05） | "不适用"加 waiver；waiver 写入 `docs/parity/waivers.toml` 由 parity lane 负责 | 1、6 |
| 设计四处 DESIGN-GAP 改标（用户裁定 2026-12-05 第 50 条）（收尾增补 2026-12-05） | 标为"按现状接受，失败关闭"，不再是门禁阻断项 | 1 |
| §11 与全局编译规则的 profile（用户裁定 2026-12-05 第 55 条）（收尾增补 2026-12-05） | 设计 §3 约束表（构建、测试两行）、§5.1 目录树的 `Cargo.toml` 注释与 §11 测试入口行改写为第 55 条的口径 | 8、43 |

反向（任务 -> 设计条目）。

| 任务 | 来源 |
|---|---|
| 0 | 设计无明文，是 OD-3、OD-7 与 U1、U5、U6 的前置提问 |
| 1、2a、2 至 4 | 附录 A 序言（每行是门禁项、状态取值）、§11 对等矩阵门禁 |
| 5 | §11 对等矩阵门禁、§13 门禁 1、§11 发布门禁（72 小时与 7 天）、§2.1 第 4 项 |
| 6 | §13 门禁 1 防止静默放宽，adr_010 §7 的 waiver 规则 |
| 7 | §11 发布门禁（skipped 即失败，不能运行时静默跳过） |
| 8 | §11 发布门禁、§11 零 Python 门禁、§13 门禁 2 与 3 |
| 9 | §11 发布门禁末句（发布报告字段） |
| 10 | §11 覆盖率 |
| 11 | §11"CI 中的 `xtask zero-python`"与 `record` 模式 |
| 12 至 15 | §10 与 adr_007 §2 至 §5（共享类型、数据集、mock） |
| 16、17 | §10 往返清单末句、§11 压力验收、adr_007 §4、G5 |
| 18 至 20 | adr_007 §5、G4、G5、G6、G7、G8、G9 |
| 21、22 | adr_007 §6、§7，§10"不能测试后降低阈值" |
| 23、24 | 路线图 P2、P3 节 G3 条目，adr_035 |
| 25 至 29 | §13 门禁 4，adr_010 全文 |
| 30 至 35 | §13.1，§13 回滚，§11 表对应行 |
| 36 | §13.1 PITR 恢复门禁，§11 PITR 行（OD-4 方案 B） |
| 37 | 路线图 P12 覆盖"A.3.10（22 个定时任务逐项核对）" |
| 38 | §8.9 SLO 告警规则、§13"值守模式：缩短告警阈值" |
| 39、39b、40、41 | §13 上线、runbook、清理、门禁 5，P11 OD-12 |
| 40b | 路线图"live 验收欠账登记"（切换前必须清偿），用户后续决定：切换前补验 Keycloak 与 Ollama |
| 42a 至 42f | 附录 A 全部、§11 发布矩阵 |
| 43 | 设计纪律：实现期回写，设计、计划、代码一致才可合并 |

## 核对范围与结论


**[收尾核对 2026-12-05]** 补核：上表"收尾增补"五行是 docs-closeout lane 按用户裁定 2026-12-05 第 49、50、52、55 条与 ADR-029 文件化写入的设计条目，任务列取本计划已有任务，反向表无新增任务。§13.1 RTO 已按用户裁定 2026-12-05 第 64 条冻结（OD-5 已决定，见上表第 64 条行）。

核对范围：设计 §1、§2.1、§10（含往返清单）、§11（全文，含 P2、P3 实现期回写）、§13、§13.1、§14 的 ADR-028、ADR-029、§17、附录 A 的结构（A.1 至 A.4.1）与序言。路线图 P12 节、各阶段退出条件、"live 验收欠账登记"与"后台任务归属"。欠账总表全文。adr_007、adr_010、adr_022、adr_035、adr_036 全文。P3、P4、P5、P6（经路线图与 E-LIVE-1 引用）、P7、P8、P11 计划中与门禁、skip、G3、录制、台账、live 变量、版本、镜像扫描相关的条目。`xtask` 与 `tests/test_suite` 中 `live.rs`、`replay.rs`、`bench*`、`k6_quantiles.rs`、`ttfb_probe.rs`、`bench_outbox.rs`、`main.rs`、`db.rs` 的真实代码。

正向（设计到任务）与反向（任务到设计）逐行核对后，没有遗漏，没有超范围任务。以下偏差已显式处理：

1. 任务书的"回滚到旧系统 runbook"与设计 §13 `[决定]` 冲突，按 D8 改为 Rust 内回滚。
2. 设计没有 PITR 维护模式与导入机制，控制方裁定方案 B（带外开关加 CLI 导入，实现归 P2 与 P10），P12 只写验收用例（Task 36）。
3. 附录 A.3 多数清单没有状态列，控制方裁定方案 B，Task 2a 回写设计，台账不再承载状态（D1）。
4. 路线图把 P12 入口定为 P0 至 P11 全部退出，D7 把工具层提前，Task 43 改入口句。
5. 设计只有"100% 或不适用"一档，D4 用 rc 与 cutover 两档，rc 只报告 open 行，不设豁免。
6. `xtask replay` 不存在（只有 `replay-import`、`replay-scan`），路线图的措辞按真实命令处理。
7. `docs/bench/2026-p2-g3-hot-account.md`、`tests/test_suite/fixtures/replay/`、P5 的 `provider_ledger.toml`、P8 的 `bench_sequencer` 与 `outbox.sequencer_batch` span、P4 的 `async_jobs` 表在本 worktree 均尚不存在，相关任务第一步先核对真实名字，缺失登记给所属阶段。

## 匹配性审查与修订记录（审查结论"需修订后启动"，2 个 P0 与全部 P1、P2 已处理）

每条先用 codegraph 或 Read 核对再改。

**P0**

| 编号 | 问题 | 处置 |
|---|---|---|
| P0-1 | "产物 tip 等于当前 tip"永远不成立 | D10 定义源码 tip 与"仅触及产物路径"的有效性规则，`xtask::repo::{source_tip, artifact_only_diff}`（Task 5），Task 9、21、26 改用，新 ADR 自 `adr_050` 起。与控制方措辞的一处差异：D10 的源码路径把 `tests/test_suite/fixtures/replay/` 排除在外并列入产物路径（回放录制是数据，自带批次 tip，否则每次新录制都使压测与演练作废），待控制方确认 |
| P0-2 | R4 的"括号内非空"等于空检，`未开始 -> 不适用` 无人签字 | R4 读理由格并拒绝占位字面量（`R4ReasonPlaceholder`），凡 `不适用` 行须有 waiver（approver 不等于 proposer 且在名单内）或设计方决定标记（`R4NoWaiver`），Task 5、6 |

**P1**

| 编号 | 处置 |
|---|---|
| 3 | cutover 不接受调用者的 `--against`，基线取 rc 报告记录的 `head_at_report` 并要求是 `HEAD` 的祖先，approver 校验含名单与"引入提交作者不等于 proposer"（Task 6） |
| 4 | cutover 下 A.1 与 A.2 禁用选择器（R11，D3） |
| 5 | 控制方裁定方案 B，新增 Task 2a 回写设计，删除台账 `[[item_status]]` |
| 6 | Task 4 把 `test X has been running for over 60 seconds` 明确解析为信息行，补两个测试 |
| 7 | 控制方裁定方案 2，D12：canary 即同一条 release-gate 命令的全量运行，release-gate 消费其产物并校验源码 tip，回写设计 §11（Task 43），OD-9 取消 |
| 8 | Task 21 写明 G6a、G6b 取 `bench_sequencer`、G6c 取新增的 `bench_sql_checks outbox-lag`，名字对齐 P8（`bench_sequencer`，`--db-url URL --prefill N`） |
| 9 | Task 8 阶段补 P11 的 `xtask release-check`、`openapi-client --check`、client 的 crate 级 clippy 配置与 `zero-python --image`，Task 39b 承接 1.0.0，删除 U8 |
| 10 | D7 保留，需同步到其他阶段的清单见报告 |
| 11 | U10 与 Task 40b 与 live_debts 阶段，OD-7 相应改 |

**P2**

| 问题 | 处置 |
|---|---|
| Task 1 域识别规则误判"（30 条，不计入总数）"小节 | 规则改为排除含"不计入总数"的标题，并加用例 |
| Task 7 守卫被常量间接引用绕过，`bench_hot_account.rs` 与 `xtask/src/db.rs` 直接读 `PG_ADMIN_VAR`，67 处 `return;`，`skipped.tsv` 陈旧，缺 `record` 用例 | 改扫 `env::var(`，允许清单含这两处，残余风险如实记录并加 `LiveTestWithoutGate`，release-gate 先删文件，补 `harness::record_mode_fails_like_release` |
| Task 10 的 llvm-cov 是第二次测试运行 | D5 改为 StrictRun 本身用 `cargo llvm-cov --no-report` 包一层，覆盖率只读报告，前置声明版本 |
| Task 19、33 目标库策略会拒绝本机库 | `bench_sql_checks` 加 `--policy bench\|owned-test-case`，Task 33 用后者（真实枚举 `TargetPolicy::{BenchDatabase, OwnedTestCase}`） |
| Task 16 缺 G5 的 50% 速率 | `RATE_FACTOR`，G5 取 0.5 |
| Task 24 不需要新 ADR | 只写结果文档并在 `adr_035` 状态行注记 |
| 零 Python 门禁"构建与测试在不含 Python 解释器的镜像中执行" | cutover Preconditions 加 PATH 检查，补用例 |
| §10 末句"请求日志入队"不是条件项 | Task 17 改清单，补 background、Session、AsyncJob、Resource 的条件项 |
| §2.1 第 4 项 | evidence 加 `license_gate`，R10 |
| 42d 过大 | 拆 42d1 与 42d2 |
| 共享文件 | 登记 `xtask/src/release*.rs` 与 P11 `release_check.rs` 同名邻近、P9 至 P11 也改 `suite/main.rs` |
| `xtask::replay::{Finding, Rule}` 重名 | 本计划改用 `ParityFinding`、`ParityRule` |
| xtask 无 serde、toml、jiff | 标为新增依赖，版本规则写入 Task 1 |
| 读真实设计的计数断言与行号注释会失效 | 全部改为对设计结构与设计自述计数的断言，不写行号与写死数字 |

## writing-plans 自审

1. **覆盖**：设计 §1、§2.1、§10、§11、§13、§13.1 与附录 A 各条在对照表中都有任务，没有空行。
2. **步骤**：每步一个可检查动作，签名与测试名已定，没有函数体。已裁定的决策列入"控制方已裁定"，仍开放的只有 OD-3、OD-5、OD-7，均带推荐与理由。运行层任务在环境缺失时的行为（skip 登记、阻塞状态）写明。Task 36 的 Files 已固定。
3. **类型一致**：`RowStatus`、`RowId`、`Row`、`Inventory`、`Evidence`、`Ledger`、`Waiver`、`Approvers`、`Run`、`RunArtifact`、`ParityFinding`、`ParityRule`、`Profile`、`Calibration`、`Verdict`、`Manifest`、`Rehearsal` 在定义任务与使用任务中名称与字段一致。
4. **Review Focus**：八条均在所属任务 Step 1 有对应测试名。
5. **比例**：代码块只有文件树，任务以 Interfaces 的签名与行为规则为主。

## 起草中不能照办或不确定的项

1. 回滚到旧系统（D8），见上。
2. 设计中 7 天档与"每晚运行"的日程关系：含 24 小时窗口的异步族用例使该类全量运行只能每周一次，日程细节记为 [待设计方决定]（D12）。
3. libtest 输出解析依赖 pretty 格式，格式变化会使 Task 4 的真实夹具测试失败，这是有意的哨兵。
4. P9、P10、P11 同期起草，其符号只按路线图引用，Task 37、38、39 的真实名字须在执行时用 codegraph 核对。
5. SCIM 录制驱动在代码里尚不存在（登记册第 6 节），Task 40b 的 G12 需要 P6 补驱动。
6. 起草与修订中没有运行任何 cargo 命令，所有"真实现状"均来自只读核对，执行前以 `git log` 与 codegraph 再确认一次。

## 设计 ↔ 计划对照表（逐节补行，2026-12-05）

主表沿用上文，未改动。本表补齐 spec（`docs/superpowers/specs/2026-10-31-rust-rewrite-design.md`）每个 `##`/`###` 小节中主表没有以 `§<节号>` 列出的 51 节，每节一行。判定方法：在本计划正文（对照表以外）查找该节及其子节的 `§` 引用，按所在的任务标题归入"计划内"；没有引用的记"不在计划内"，并按路线图"设计 ↔ 计划对照表"的阶段列写明交付归属。"引用其他阶段已交付的内容"表示本计划在任务或说明中引用该节（接口、前置条件或约束），交付仍归路线图所列阶段。

| 设计条目 | 本计划中的对应 | 归属与说明 |
|---|---|---|
| §2.2 非目标 | 计划内（跨阶段约束，本计划遵守）：「计划裁定（本计划新增，设计无明文处，用户可推翻）」一节 | 路线图 P11（+跨阶段约束） |
| §2.3 反目标（技术上能跑但视为失败） | 不在计划内：跨阶段约束或总述，本计划不单独排任务（计划正文无 §2.3 及其子节的引用） | 路线图 跨阶段 |
| §2.4 零 Python 范围与许可证约束 | 计划内：Task 8（`xtask release-gate` 编排 §11 零 Python 门禁，镜像扫描用 P11 Task 34 的 `xtask zero-python --image`，见本计划"计划裁定"一节）；本节编号原未在计划正文出现，2026-12-05 逐节核对时按语义补入 | 路线图归属 P0（+P11、P12） |
| §4.1 部署形态 **[设计方决定]** | 计划内（引用其他阶段已交付的内容，不在本计划交付）：Task 31 | 交付归属 P1（+P3） |
| §4.2 一次推理请求的生命周期 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §4.2 及其子节的引用） | 交付归属 P3（+P4） |
| §4.3 请求标识与响应头 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §4.3 及其子节的引用） | 交付归属 P0（+P3） |
| §5.2 依赖规则（由 CI 中的 `cargo deny`/自定义检查固化） | 不在计划内：跨阶段约束或总述，本计划不单独排任务（计划正文无 §5.2 及其子节的引用） | 路线图 P0（跨阶段） |
| §5.3 运行时并发模型 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §5.3 及其子节的引用） | 交付归属 P1（+P3） |
| §6.1 租户与身份 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §6.1 及其子节的引用） | 交付归属 P0（+P2） |
| §6.2 RBAC | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §6.2 及其子节的引用） | 交付归属 P0（+P6、P7、P10） |
| §6.3 模型与路由域 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §6.3 及其子节的引用） | 交付归属 P2（+P3） |
| §6.4 用量与成本 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §6.4 及其子节的引用） | 交付归属 P0（+P2、P5、P8、P9） |
| §6.5 领域错误 | 计划内（引用其他阶段已交付的内容，不在本计划交付）：Task 26 | 交付归属 P0（+P3） |
| §6.6 状态机 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §6.6 及其子节的引用） | 交付归属 P0 |
| §7.1 协议族 + 显式桥接 **[设计方决定]** | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §7.1 及其子节的引用） | 交付归属 P3 |
| §7.2 Provider 端口（`litellm-ports::provider`） | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §7.2 及其子节的引用） | 交付归属 P3 |
| §7.3 Provider 覆盖策略 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §7.3 及其子节的引用） | 交付归属 P5（+P3） |
| §7.4 声明式 provider spec | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §7.4 及其子节的引用） | 交付归属 P3 |
| §7.5 网关级桥接矩阵 | 计划内（引用其他阶段已交付的内容，不在本计划交付）：Task 26 | 交付归属 P3 |
| §8.1 认证（app::auth + infra） | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.1 及其子节的引用） | 交付归属 P2（+P6） |
| §8.2 准入控制（Admission） | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.2 及其子节的引用） | 交付归属 P0（+P2） |
| §8.3 Router（app::router） | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.3 及其子节的引用） | 交付归属 P0（+P3） |
| §8.4 推理管道（app::inference） | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.4 及其子节的引用） | 交付归属 P3 |
| §8.5 响应缓存（app::cache + infra） | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.5 及其子节的引用） | 交付归属 P3（+P9） |
| §8.6 插件扩展点（ports::plugin）**[设计方决定]** | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.6 及其子节的引用） | 交付归属 P3 |
| §8.7 Spend 账本（可靠计费） | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.7 及其子节的引用） | 交付归属 P2 |
| §8.8 成本与模型目录 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.8 及其子节的引用） | 交付归属 P0（+P1） |
| §8.10 MCP 网关（app::mcp + infra-mcp） | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.10 及其子节的引用） | 交付归属 P7 |
| §8.11 管理 API（api-http::admin） | 计划内（引用其他阶段已交付的内容，不在本计划交付）：Task 26 | 交付归属 P10 |
| §8.12 配置与热更新 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.12 及其子节的引用） | 交付归属 P1 |
| §8.13 凭证与 Secret | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.13 及其子节的引用） | 交付归属 P1 |
| §8.14 出站 HTTP | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.14 及其子节的引用） | 交付归属 P1 |
| §8.15 Responses 状态存储 **[决定，网关自存]** | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.15 及其子节的引用） | 交付归属 P4 |
| §8.16 后台任务与选主 | 不在计划内：跨阶段约束或总述，本计划不单独排任务（计划正文无 §8.16 及其子节的引用） | 路线图 P1（跨阶段） |
| §8.17 授权机制 **[决定：实现授权机制；细节为设计方决定]** | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.17 及其子节的引用） | 交付归属 P6 |
| §8.18 端点族与管道形态 | 计划内（引用其他阶段已交付的内容，不在本计划交付）：Task 19、Task 26、Task 33 | 交付归属 P4 |
| §8.19 callback 集成 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.19 及其子节的引用） | 交付归属 P8 |
| §8.20 guardrail 框架 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.20 及其子节的引用） | 交付归属 P8 |
| §8.21 身份与单点登录 **[设计方决定，除注明者外]** | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.21 及其子节的引用） | 交付归属 P6 |
| §8.22 告警 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.22 及其子节的引用） | 交付归属 P8 |
| §8.23 平台功能 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.23 及其子节的引用） | 交付归属 P9 |
| §8.24 智能路由 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.24 及其子节的引用） | 交付归属 P9 |
| §8.25 管理控制台 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.25 及其子节的引用） | 交付归属 P10 |
| §8.26 请求与错误日志 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.26 及其子节的引用） | 交付归属 P10 |
| §8.27 交付物（CLI、部署、扩展） | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.27 及其子节的引用） | 交付归属 P11 |
| §9 数据模型（`scripts/schema.sql` 概要） | 不在计划内：跨阶段约束或总述，本计划不单独排任务（计划正文无 §9 及其子节的引用） | 路线图 跨阶段（P1 起） |
| §12 移植矩阵（官方 crate → 新 crate） | 不在计划内：跨阶段约束或总述，本计划不单独排任务（计划正文无 §12 及其子节的引用） | 路线图 跨阶段 |
| §15 风险 | 计划内（跨阶段约束，本计划遵守）：Task 21、Task 23 | 路线图 跨阶段（P0-R） |
| §16 设计 Review 记录（三轮） | 不在计划内：跨阶段约束或总述，本计划不单独排任务（计划正文无 §16 及其子节的引用） | 路线图 不产生任务 |
| §16.1 原待定事项及其决定 | 不在计划内：跨阶段约束或总述，本计划不单独排任务（计划正文无 §16.1 及其子节的引用） | 路线图 跨阶段 |
| §17 留给实现者的事项 | 计划内（引用其他阶段已交付的内容，不在本计划交付）：「核对范围与结论」一节 | 交付归属 P0-R |

### 双向审查结论

**核对范围**（2026-12-05，docs-closeout lane）：spec 全部 `##`/`###` 小节；本计划全部 53 个任务标题；上文主表、反向表与本表；路线图对照表的阶段列。

**正向（设计 → 计划）**：主表已覆盖的小节不变；本表补入 51 节，其中计划内 9 节（本阶段交付 1 节、跨阶段约束 2 节、引用其他阶段 6 节），不在计划内 42 节，每节写明原因与归属。计划内各行的归属由引用所在的任务标题或说明节得出，已逐行人工浏览确认引用指向该节；引用在任务以外的说明节（如 Global Constraints、裁定汇总）时记为该节。

**反向（计划 → 设计）**：本计划每个任务标题的编号都出现在对照表的首列或末列（范围写法按"a 至 b"展开后核对），没有无法追溯到设计条目的任务，无超范围项。

**不匹配清单与处理**：
- [不匹配] §2.4 零 Python 范围与许可证约束 ↔ 无 `§2.4` 引用：路线图把切换门禁中的零 Python 核对列给 P12。处理：语义上由 Task 8（release-gate 编排 §11 零 Python 门禁）承担，本表该行已记为计划内并注明来源；不需要新增任务。

结论：双向无未处理项；`~/.claude/hooks/check-plan-traceability.sh` 的 C3、C4 对本计划通过。

## 设计 ↔ 计划对照表（ruling 91、92 增补，2026-12-06，route-dispositions lane）

上文主表与逐节表不变。下表只列本次用户裁定改动的设计条目；§8.13 与 §8.18 在逐节表中记"不在计划内"，就裁定 91、92 改动的部分而言改由本计划 Task 37b、42g 交付，其余部分归属不变。

| 设计条目 | 要求 | 任务 |
|---|---|---|
| §8.13 回写：PG 连接池的 RDS IAM 令牌认证与 DB 健康看门狗（[用户裁定 2026-12-06：ruling 92]） | `[postgres.rds_iam]` 显式配置、AWS 身份取现有凭证链、到期前刷新且已打开连接保留、签发失败拒绝新连接不退回密码、URL 无密码且要求 TLS；`[postgres.watchdog]` 探测、重建、运维告警 | 37b |
| §8.18.3 C 表回写：vector store files 的更新与内容（[用户裁定 2026-12-06：ruling 91]） | 只收 `attributes`、可见范围 SSOT、provider id 改写、下载头、只 OpenAI 线格式实现、不计费 | 42g |
| 附录 A.2 g04 无前缀 `/models/{m}:countTokens`、`:streamGenerateContent`、`:generateContent`（ruling 91） | 与 `/v1beta/models/{*spec}` 同一处理函数与策略，路由经数据面表登记，拒绝用例，行带用例 id | 42g |
| 附录 A.2 g07 `POST`/`GET .../files/{file_id}[/content]`（ruling 91） | 同 §8.18.3 C 表回写行，行带用例 id | 42g |
| 附录 A.2 g07 旧 `/vector_store/{new,info,list,update,delete}`（ruling 91） | 不适用：由 `/admin/v1/vector-stores` 取代，括号内写理由并带裁定标记 | 42g |
| 附录 A.2 g26 `/key/health`（ruling 91） | 不适用：由 §8.26 健康检查覆盖；fixture `g26-keys.toml` 同步 | 42g |
| 附录 A.2 g28 `/credentials/{name}/jwks`（ruling 91） | 不适用：由 P6 身份 JWKS 覆盖；fixture `g28-models.toml` 同步 | 42g |
| 附录 A.3.12"enterprise routes"与"UI CRUD"（ruling 91） | 不适用：没有可对等的具体路由 | 42g |
| 附录 A.3.10"DB 健康看门狗、Prisma IAM token 刷新循环"（ruling 92） | 行改为已验收并带用例 id，真实 RDS 记 live 欠账 | 37b |

反向（任务 -> 设计条目）。

| 任务 | 来源 |
|---|---|
| 37b | §8.13 回写（ruling 92）、附录 A.3.10"DB 健康看门狗、Prisma IAM token 刷新循环" |
| 42g | §8.18.3 C 表回写（ruling 91）、附录 A.2 g04、g07、g26、g28 与 A.3.12 的上述行 |

### 双向审查结论（ruling 91、92）

**核对范围**：审计 2026-12-06 的 D3、D4 两项与其证据行；用户裁定 91、92 的每一条要求；设计 §8.13、§8.18.3 C 表、附录 A.2 g04、g07、g26、g28、A.3.10、A.3.12 的对应行；本计划 Task 37b、42g。

**正向（设计 → 计划）**：裁定 91 的构建项（无前缀 Gemini 两条加此前未挂载的 `generateContent`，vector store file 更新与内容）与五类不适用行都落在 Task 42g；裁定 92 的配置、令牌刷新、失败关闭、看门狗与 live 欠账都落在 Task 37b。无遗漏。

**反向（计划 → 设计）**：Task 37b、42g 的每个步骤都能追溯到上表的设计条目，无超范围项。

**不匹配清单与处理**：
- [不匹配] 附录 A.2 g04 无前缀 `generateContent` 行原为"已验收" ↔ 代码无此路由（原用例只请求 `/v1beta` 形式）：处理：Task 42g Step 1 挂载 `/models/{*spec}`，行与 ledger 改绑真正请求无前缀路径的用例。
- [不匹配] 裁定 91 要求的标记 `[用户裁定 2026-12-06：ruling 91]` ↔ parity 门禁只把 `[设计方决定` 与 `[用户决定` 识别为免 waiver 的标记（`xtask/src/parity/rows.rs` 的 `build_row`）：处理：状态格同时带两者（`[用户裁定 2026-12-06：ruling 91][用户决定]`，与裁定 45 的写法一致），不改门禁代码。

结论：双向无未处理项。

## 设计 ↔ 计划对照表（复审 2026-12-06b N14、N19 增补，startup-env-hygiene lane）

上文各表不变。下表只列本次复审改动的设计条目。

| 设计条目 | 要求 | 任务 |
|---|---|---|
| §8.13 回写 URL 规则（ruling 92）：`postgres_rds_iam_invalid` 的启动步骤 | RDS IAM 的 URL、AWS 身份与签发器拒绝都记在 `step = postgres`，不记在 `secrets_kek`；用例 `server::p3_wiring::rds_iam_and_watchdog_rules_exit_2_and_iam_without_tls_refuses_to_start` 断言 `step` | 37b |
| §8.13 `secret://env/` secret 后端、附录 A.3.5 local 行（N19） | `infra-secrets/src/backends/env.rs` 的环境读取是 secret 后端，不是配置来源；登记 `CRATE_ENV_READS`（1 行） | 7 |
| §8.13 宿主身份规则、附录 A.3.5 Azure AD 行（N19） | `infra-cloud-auth/src/azure.rs` 的 `default_chain` 读环境服务主体与 workload identity 文件，只服务平台全局凭证；登记（1 行） | 7 |
| §8.14 与云 SDK 的边界：GCP ADC 只取环境变量指向的文件与元数据服务器（N19） | `infra-cloud-auth/src/gcp.rs` 的 `application_default_provider`；登记（1 行） | 7 |
| §8.27.1 CLI 存储、P11 计划 S2 与 Task 14（N19） | `cli/src/store/mod.rs` 的 `ProcessEnv` 是 CLI 唯一的 `EnvSource`；登记（1 行） | 7 |
| §8.19.7 旧 `OTEL_*` 变量（N19，实现期回写；[协调方按推荐裁定 2026-12-06：ruling 115]） | `server/src/startup.rs` 的 `report_legacy_otel_variables` 只读变量名、不读值；设计补记；登记（1 行）；用例 `infra_telemetry::platform_otel::legacy_otel_variables_are_reported_by_name_and_never_by_value`、`xtask::strict_scan::crates_are_scanned_only_for_star_projections_env_reads_and_refusal_reasons` | 7 |
| §11 测试策略的 strict scan 的 DirectEnvRead 规则扩到 `crates/`（N19） | needle 加 `env::vars(`、`env::vars_os(`；`crates/` 按 `CRATE_ENV_READS`（路径、行数、理由）放行，同一文件多出一行即全部报出；`infra-postgres/build.rs` 的 cargo 变量（2 行）；`tests/test_suite/bin/stdio_mcp_fixture.rs` 加入 `ENV_ALLOWLIST` | 7 |

## 设计 ↔ 计划对照表（parity-ledger lane 增补，2026-12-06）

来源：复审 2026-12-06b（`reaudit-2026-12-06b-p7-p12.md`）的 N11、N12 与"附录状态格陈旧"待办。上文各表不变；下表只列本 lane 改动状态格或台账的设计条目。回填规则同 Part F：只为状态格为"已验收"的行写 evidence，每个用例先核对存在并核对其请求本行路由（或格内写明的新路径）或断言本行行为；live 欠账行与"覆盖部分行为"行不改。

| 设计条目 | 要求 | 任务 |
|---|---|---|
| 附录 A.2 g02、g06、g07、g08、g11、g14、g21、g31、g37、g41、g43、g46 中已是"已验收"而台账无 evidence 的 37 行（N11） | 按格内用例绑定 evidence，`[ENT]` 行带 `license_gate = true` | 42b、42c、42d1、42d2 |
| 附录 A.3.11"健康历史、最新健康状态、部署告警"，A.3.13.5 `include_guardrail_response`、`prompt_id…`，A.3.13.8 `x-litellm-disable-callbacks`（N11） | 按格内用例绑定 evidence | 42e |
| 附录 A.2 g24 `/login`、`/v2/login`、`/v3/login`、`/scim/v2/placeholders`、`.../merge`、`/sso/debug/login`，g25 `/onboarding/get_token`，g49 `/health/license`（R10） | 核心保留的企业行：授权、community、过期三种条件下同答的用例，`license_gate = true` | 42c、42d2 |
| 附录 A.1 bigmodel、sambanova、snowflake、wandb 与 A.2 g42 `/get/latest_release_info` 的台账用例名（N12） | 改指重命名后的用例，核对覆盖同一行为 | 42a、42d2 |
| 附录 A.2 g11 裁定 45 的 8 个云 passthrough 行 | 状态格改"已验收"并绑定 evidence | 42b |
| 附录 A.2 g14 中"已验收待 Task 41 与 live 证据"且用例在树的 37 行 | Task 41 已合入；状态格改"已验收"并绑定 evidence；无用例的 `/v1/mcp/access_groups`、`POST .../oauth-user-credential` 不改 | 42c |
| 附录 A.2 g04 `POST /interactions`，g21 policy all-versions 删除与 validate，g39 external-logs，g42 latest-release，g46 `/plugin-proxy/*` | 状态格改"已验收"并绑定 evidence；g04 读取、删除、取消三行与 g25 `/invitation/new` 保持"实现中"，改正陈旧理由 | 42b、42c、42d2 |
| 附录 A.2 g33 裁定 67 的 25 个 analytics 行 | 状态格改"已验收"并绑定 evidence | 42d1 |
| 附录 A.3.1 `vector_store_pre_call_hook`、A.3.3 `autorouter_baseline_cache`、A.3.4 redis batch、A.3.5 file、A.3.6 `responses_api_deployment` 与 P9 的 6 个智能路由行、A.3.9 compliance 与 onboarding | 状态格改"已验收"并绑定 evidence | 42e |
| 附录 A.4.1"版本更新检查、博客 feed" | 状态格改"已验收"并绑定 evidence；其余 A.4、A.4.1 行记 live 欠账，不改 | 42f |

反向（任务 -> 设计条目）。

| 任务 | 来源 |
|---|---|
| 37b | §8.13 回写 URL 规则（N14 步骤字段） |
| 7 | §8.13、§8.14、§8.19.7、§8.27.1、附录 A.3.5 的环境读取放行行与 §11 测试策略的 strict scan（N19） |

### 双向审查结论（复审 2026-12-06b N14、N19）

**核对范围**：复审 2026-12-06b-p7-p12 的 N14 与"Checked and clean"中的 `std::env` 读取清单；设计 §8.13 URL 规则、§8.13 secret 后端与宿主身份、§8.14 云 SDK 边界、§8.19.7、§8.27.1、附录 A.3.5 的 local 与 Azure AD 行；P11 计划 S2 与 Task 14；用户裁定 1-112 中涉及环境变量的条目（40、54、98，均不放行也不禁止这五处）；本计划 Task 7、Task 37b Step 4。

**正向（设计 → 计划）**：N14 的步骤字段要求落在 Task 37b Step 4，用例断言 `step`。N19 的五处环境读取逐一对到设计条目（上表），全部放行登记，没有需要改为配置输入的；strict scan 规则扩到 `crates/` 落在 Task 7（strict scan）。无遗漏。

**反向（计划 → 设计）**：本节改动的每一步都能追溯到上表条目，无超范围项。

**不匹配清单与处理**：
- [不匹配] §8.13 URL 规则只写 `error_kind` ↔ 代码把拒绝记在 `secrets_kek` 步骤：处理：设计补写 `step = postgres`，代码改为 `POSTGRES`，用例加断言。
- [不匹配] §8.19.7 只写旧 `OTEL_*` 与配置键一一对应 ↔ 代码在启动时列举环境变量名并打 WARN：处理：设计补记已交付行为（P8 Task 36），代码不变；是否保留该提示请协调方确认（见 lane 报告）。
- [不匹配] strict scan 的 DirectEnvRead 只扫 `tests/test_suite` 与 `xtask` ↔ 常设规则"配置不走环境变量"覆盖生产代码：处理：规则扩到 `crates/`，按行数放行。

结论：双向无未处理项。

| 42a | 附录 A.1 bigmodel、sambanova、snowflake、wandb 的台账用例名（N12） |
| 42b | 附录 A.2 g02、g04、g06、g07、g08、g11 的上述行 |
| 42c | 附录 A.2 g14、g21、g24、g25 的上述行 |
| 42d1 | 附录 A.2 g31、g33、g37 的上述行 |
| 42d2 | 附录 A.2 g39、g41、g42、g43、g46、g49 的上述行 |
| 42e | 附录 A.3.1、A.3.3、A.3.4、A.3.5、A.3.6、A.3.9、A.3.11、A.3.13.5、A.3.13.8 的上述行 |
| 42f | 附录 A.4.1"版本更新检查、博客 feed" |

### 双向审查结论（parity-ledger lane）

**核对范围**：复审 N11 的 43 个 R3 行与 14 个 R10 行，N12 的 5 个用例名，附录中仍为"实现中"或"未开始"的非 A.1、非 §11 行（239 行）逐行核对；`xtask/src/parity/{gate,ledger,rows,ratchet}.rs` 的 R2 至 R11 判据。

**正向（设计 → 计划）**：上表每个设计条目都落在 Part F 的回填任务上，无遗漏。

**反向（计划 → 设计）**：本 lane 只改状态格与 `docs/parity/ledger.toml`，每个 evidence 块都能追溯到上表的一行，无超范围项。

**不匹配清单与处理**：
- [不匹配] A.2 g14 `/mcp-rest/test/tools/list` 格内用例 ↔ 该用例只请求 `/mcp-rest/test/connection`：处理：格与 evidence 改指 `http_mcp::admin_servers::test_connection_goes_through_url_policy_and_returns_only_sanitized_class`。
- [不匹配] A.2 g25 `/invitation/new` 格写"生产装配不暴露" ↔ 代码已挂载（`server::p8_wiring::invitation_route_is_exposed_only_with_a_delivery_implementation`）：处理：改正理由，状态保持"实现中"，因格内要求的创建每 actor 限流没有专用用例。
- [不匹配] A.2 g04 interactions 格写"`InteractionsProvider` 尚无实现者" ↔ `infra-providers-google` 已实现：处理：创建行改"已验收"，读取、删除、取消三行改正理由并保持"实现中"（没有网关级用例）。

结论：双向无未处理项；状态仍为"实现中"的行见 progress.md 本 lane 一节。

## 设计 ↔ 计划对照表补行（协调方按推荐裁定 2026-12-06：ruling 125 与 reaudit 2026-12-06c 机械检查，lane caps-refuse）

**Spec:** docs/superpowers/specs/2026-10-31-rust-rewrite-design.md

主表沿用上文，未改动。本表登记 Task 7 `strict_scan` 的四条新规则（来源 reaudit-2026-12-06c 附录 A 的 `ClampedClientValue` 提议、模式 4 的 actor 助手禁令、模式 6 的 `_actor` 与矩阵覆盖检查）。

| 设计条目 | 内容 | 任务 |
|---|---|---|
| §8.21.14 上限拒绝不截断：`ClampedClientValue` | `crates/` 中写有客户端上限字样的行调用 `.min(`/`.clamp(` 即违规，`CLAMP_ALLOWLIST`（文件、行内文本、理由）放行附录 A 的 OK 行；`session/realtime.rs` 一行标"fixed by lane realtime-frames"，合并后由协调方删除 | Task 7 补丁：`xtask/src/strict_scan.rs`；用例 `xtask::strict_scan::a_clamp_of_a_client_limit_in_crates_outside_the_allowlist_is_rejected` |
| §8.21.14 handler 不做授权判断：`UnusedActorInFlows` | `impl ... *Flows for ...`（含 `flows!` 形式）中的 `_actor` 参数即违规；`admin/system.rs` 的 `egress_ips` 标"fixed by lane visible-scope-sweep (I76)" | Task 7 补丁；用例 `xtask::strict_scan::an_unused_actor_in_an_admin_flows_impl_is_rejected_and_elsewhere_is_not` |
| §8.21.14 可见范围 SSOT：`ActorScopeHelperCopy` | `fn actor_orgs`/`fn actor_teams` 只能定义在 `ACTOR_SCOPE_HELPER_ALLOWLIST` 的五个文件；`platform/mod.rs` 为常设，其余四个标"fixed by lane visible-scope-sweep" | Task 7 补丁；用例 `xtask::strict_scan::a_new_copy_of_the_actor_scope_helpers_is_rejected_outside_the_allowlist` |
| §8.21.14 矩阵覆盖：`AdminResourceWithoutMatrixRow` | `AdminResource` 每个变体在 `authz_matrix.toml` 至少一行；当前 42 个变体无行，逐个列入 `MATRIX_ROW_PENDING`（`McpToolPrices`、`System` 标"fixed by lane visible-scope-sweep"） | Task 7 补丁；用例 `xtask::strict_scan::an_admin_resource_without_a_matrix_row_is_rejected_unless_it_is_pending`、`xtask::strict_scan::every_pending_matrix_resource_is_a_variant_of_admin_resource` |
| §8.21.14 清单理由 | 新清单每项在 `crates/` 下且写明理由；真实仓库零违规 | 用例 `xtask::strict_scan::every_new_allowlist_entry_is_under_crates_and_names_a_reason`、`xtask::strict_scan::the_real_repository_has_zero_violations`；`crates_are_scanned_only_for_star_projections_env_reads_and_refusal_reasons` 改名 `crates_are_not_scanned_for_the_test_only_rules` |

**双向审查结论**：核对范围为设计 §8.21.14 骨架约定段的两处回写（ruling 125 机械检查、模式 4/6 机械检查）与提交 `feat(xtask): strict scan refuses ...`。正向，四条规则与清单理由各有一行；反向，该提交只改 `xtask/src/strict_scan.rs` 与其 suite 文件，全部追溯到上表。不匹配项：审计称"只有 `McpToolPrices` 无矩阵行"，实际 42 个变体无行，处理为逐个列入 `MATRIX_ROW_PENDING`（新变体不得无行），补写矩阵行不在本 lane 范围。

## 设计 ↔ 计划对照表补行（协调方按推荐裁定 2026-12-06：ruling 134，lane authz-matrix-rows）

**Spec:** docs/superpowers/specs/2026-10-31-rust-rewrite-design.md

主表沿用上文，未改动。ruling 134：`AdminResource` 每个变体在 `tests/test_suite/fixtures/admin/authz_matrix.toml` 有行。本 lane 为 `MATRIX_ROW_PENDING` 中除 `McpToolPrices`、`System`（lane visible-scope-sweep）外的 40 个变体补行，行描述 `domain::authz::authorize` 现行规则，不改授权行为。矩阵用例新增 8 个关系（`own_org_provider`、`other_org_provider`、`platform_provider`、`own_org_owner_org_only`、`own_org_owner_other_orgs_too`、`own_org_owner_platform`、`own_org_provider_owner_org_only`、`own_org_provider_owner_other_orgs_too`），使身份资源与 owner 上限资源也有 allow 行。

| 设计条目 | 内容 | 任务 |
|---|---|---|
| §6.2 RBAC：每个资源有对应权限 | 40 个变体的矩阵行；用例 `domain::authz_matrix::every_role_scope_resource_action_cell_matches_the_table` | Task 7 补丁（矩阵覆盖规则的数据侧） |
| §8.11.2 users、memberships、tags、end-users、access-groups、grants、tenant-defaults | `Users`、`Memberships`、`Tags`、`EndUsers`、`AccessGroups`、`Grants`、`TenantDefaults` 行（P；O；memberships 另有 T 与 viewer 读） | 同上 |
| §8.11.1 invitations、oauth-clients | `Invitations`（P；O；T）、`OauthClients`（现行规则仅 P，见 progress 发现 F2） | 同上 |
| §8.11.4 model-groups、deployments | `ModelGroups`、`Deployments` 行（P 全局，O 组织私有） | 同上 |
| §6.2 插件权限 | `Plugins` 行 | 同上 |
| §8.11.8 audit-logs | `AuditLogs` 行（P；O 读） | 同上 |
| §8.21.12 RBAC 补充 | `IdentityProviders`、`RoleMappings`、`ScimTokens`、`ScimGuard`、`EmailDomains`、`JwtKeyMappings`、`UserIdentities`、`AuthSettings`、`AuthPolicy`、`Sessions` 行；新用例 `app::identity::scim::scim_guard_state_and_reset_are_refused_outside_the_providers_owner` | 同上 |
| §8.17.15 授权管理 API | `License`、`DeploymentIdentity`、`GatedConfigs` 行 | 同上 |
| §8.10.7、§8.10.23 MCP 授权 | `McpOpenapiSpecs`、`McpStdioSpecs`、`McpToolsets`、`McpGrants`、`McpSubmissions`、`McpSessions`、`McpUserCredentials`、`McpPermissions`、`McpSettings`、`McpCatalog` 行 | 同上 |
| §8.11.5 tools | `Tools` 行（平台 Target；O 经 `McpServers` 到达本组织 server 的工具） | 同上 |
| §8.11 平台级资源 | `ProviderSpecs`、`Cache`、`JobRuns` 行 | 同上 |

**双向审查结论**：核对范围为 ruling 134、`feature/caps-refuse` 的 `MATRIX_ROW_PENDING`（42 项）、`crates/domain/src/authz.rs` 的 `role_allows`、`org_manages`、`within_owner_ceiling`、`org_admin_provider_allows`、`self_service_allows`，以及各用例构造 Target 的位置。正向：40 个变体各有行，`McpToolPrices`、`System` 不在本 lane。反向：两个提交只改矩阵 toml、矩阵用例与 scim 用例，全部追溯到上表。不匹配项（规则窄于设计，未改行为，见 progress 本 lane 发现）：§8.10.23 `mcp-settings` 组织覆盖与 `mcp-catalog` 的 org_admin 读、§8.11.5 `tools` 的 O、T 作用域、§8.11.1 `oauth-clients` 的 M 作用域与路由缺失；`McpSubmissions` 变体无用例使用。结论：本 lane 范围内双向无未处理项，上述发现交协调方裁定。

## 设计 ↔ 计划对照表补行（协调方按推荐裁定 2026-12-06：ruling 137，lane authz-design-alignment）

**Spec:** docs/superpowers/specs/2026-10-31-rust-rewrite-design.md

主表沿用上文，未改动。ruling 137 对 lane authz-matrix-rows 的发现 F1 至 F5 裁定：规则按设计边界放宽或删除，每个放宽的 allow 格旁边加 deny 格，每条边界一个拒绝用例。设计回写见 §8.10.23 表后、§8.11.1 表后（`oauth-clients` 接口契约）、§8.11.5 表后。

| 设计条目 | 内容 | 任务 |
|---|---|---|
| §8.10.23 `mcp-server-submissions` RBAC（`mcp_server:submit` / `mcp_submission:review`） | F1：删除无用例检查的 `AdminResource::McpSubmissions`、权限名 `mcp_submissions:*`、矩阵行与 `domain::authz_identity` 中的引用；提交与审批继续用 `Action::McpSubmit`、`McpReviewSubmission` | Task 7 补丁（ruling 137 F1） |
| §8.10.23 `mcp-settings`（`org_admin` 组织覆盖） | F3：`McpSettings` 进入 `org_manages`；`app::mcp::settings` 的组织覆盖读写以该组织为 Target，平台文档保持平台 Target；矩阵行 own_org allow、other_org 与 platform deny；用例 `app::mcp::settings::an_org_admin_reads_and_narrows_its_own_organizations_override`、`app::mcp::settings::an_org_admin_is_refused_the_platform_document_and_another_organizations_override`、`http_mcp::admin_me::settings_org_admin_writes_its_own_override_and_is_refused_the_platform_and_other_orgs`、`domain::authz_identity::mcp_settings_override_is_read_and_written_by_its_own_org_admin_only` | Task 7 补丁（ruling 137 F3） |
| §8.10.23 `mcp-catalog/*`（`platform_viewer`/`org_admin` 及以上） | F4：`org_admin_allows` 读 `McpCatalog`；`app::mcp::embedded_catalog` 以 `visible_scope` 判定读者；矩阵行 own_org read allow、write deny、other_org deny、project_admin deny；用例 `http_mcp::admin_me::catalogs_are_read_by_platform_viewers_and_org_admins_and_refused_to_team_roles`、`domain::authz_identity::mcp_catalog_is_read_by_an_org_admin_in_its_own_organization_only` | Task 7 补丁（ruling 137 F4） |
| §8.11.5 `tools`（P；O；T 本团队覆盖） | F5：`Tools` 进入 `org_manages`，`team_admin_allows` 读写 `Tools`；`app::mcp::tool_registry` 的列表、详情与覆盖写以 `tools` 的 `visible_scope` 加团队所属组织判定，覆盖写改用 `tools:write`；矩阵行 O、T 的 allow 与相邻 deny；用例 `http_mcp::admin_catalog::team_admin_reads_its_organizations_tools_with_only_its_own_team_overrides`、`domain::authz_identity::tools_are_written_by_the_owning_org_admin_and_by_a_team_admin_at_its_own_team_only` | Task 7 补丁（ruling 137 F5；含 cherry-pick 的 visible-scope-sweep `7e017ff8b21`） |
| §8.11.1 `oauth-clients`（`oauth_clients:read/write`，P；M） | F2：契约写回设计；`self_service_allows` 让调用方读写自己的授权；`app::oauth::grants::OAuthClientAdmin`、端口 `GrantAdminRepo::revoke_audited`、`PgGrants` 实现（审计与吊销同一事务）；路由 `GET /admin/v1/oauth-clients`、`DELETE /admin/v1/oauth-clients/{grant_id}`（`TABLE_ROUTES`）；矩阵行；用例 `app::oauth::refresh::oauth_grants_are_listed_and_revoked_by_their_user_and_a_platform_admin_only`、`domain::authz_identity::every_user_lists_and_revokes_its_own_oauth_grants_and_only_a_platform_admin_anothers`；`http_identity::admin_me` 无角色用户的权限名清单增加 `oauth_clients:read/write` | Task 7 补丁（ruling 137 F2） |

**双向审查结论**：核对范围为 ruling 137 的 F1 至 F5、设计 §8.10.23、§8.11.1、§8.11.5 的 RBAC 与作用域列、`crates/domain/src/authz.rs` 的 `org_manages`、`org_admin_allows`、`team_admin_allows`、`self_service_allows`，以及 `app::mcp::{settings, embedded_catalog, tool_registry}`、`app::oauth::grants` 构造 Target 的位置。正向：五项各有任务与拒绝用例。反向：本 lane 的提交只改上表列出的规则、用例、路由、端口与测试，外加设计回写与本节，全部追溯到上表。不匹配项：无。偏差记录：F5 的覆盖写入者从 `keys:write` 改为 `tools:write`，`project_admin` 与 key 持有者不再能写工具覆盖（设计无 M、project 作用域，按边界收窄）；F4 中 `platform_viewer` 原本已可读，未改。结论：双向无未处理项。

## 设计 ↔ 计划对照表（协调方按推荐裁定 2026-12-06：ruling 130，closure-code-gaps lane）

| 设计条目 | 计划任务 / 实现 | 状态 |
|---|---|---|
| §13 第 4 项 离线回放验收：批次 O2 记录缺失、`pending` 或不完整时切换门禁拒绝（adr_010 §6） | `xtask::replay_gate::manifest::Manifest::reconciliation_gap`（唯一判定）、`ReplayRule::BatchUnreconciled`（`manifest_findings`）；测试 `xtask::replay_gate::gate::a_batch_whose_reconciliation_is_missing_or_pending_fails_at_cutover`、`xtask::replay_gate::gate::a_not_reconcilable_batch_passes_only_with_its_reason_and_price_evidence`；`every_recorded_batch_is_reconciled_with_the_providers_own_export` 复用判定并另查 `o2/` | 已实现，待编译验证 |

**双向审查结论**：核对范围为设计 §13 第 4 项的 ruling 130 注与 adr_010 §6 批次判定。正向一行覆盖缺失、pending、不完整三种拒绝；反向改动文件（`xtask/src/replay_gate/{manifest,mod}.rs`、`suite/xtask/replay_gate.rs`）都追溯到本行。不匹配清单：无。

## 设计 ↔ 计划对照表（协调方按推荐裁定 2026-12-06：ruling 138，closure-code-gaps lane 第二轮）

| 设计条目 | 计划任务 / 实现 | 状态 |
|---|---|---|
| §2（对外契约）`litellm-client` 主版本与 `/admin/v<N>` 绑定：切换门禁 Preconditions 在 llvm-cov 与 rustup 主机检查之前拒绝 `0.y.z` 预发布与主版本不等的客户端 | Task 39b 补丁：`xtask::release::client_follows_admin_api`（复用 `release_check::check_client_major`、`api_path_major`），`preconditions` 在 cutover profile 下先调用；测试 `xtask::release::cutover_precondition_fails_while_the_client_version_is_pre_1_0`、`xtask::release::cutover_precondition_passes_when_client_major_equals_the_admin_api_major` | 已实现，待编译验证 |

**双向审查结论**：核对范围为设计 §2 对外契约段的 ruling 138 注与 P11 OD-12。正向一行覆盖预发布、主版本不等与检查次序；反向改动文件（`xtask/src/release.rs`）追溯到本行。不匹配清单：无。

## 设计 ↔ 计划对照表补行（ruling 105，closure-docs lane，2026-12-06）

复审 2026-12-06c M11（T11）：ruling 105 只在 Task 37b 的步骤里出现，没有对照表行。

| 设计条目 | 要求 | 任务 |
|---|---|---|
| §8.13 RDS IAM 回写（[协调方按推荐裁定 2026-12-06：ruling 105]）①：不改 parity 门禁，裁定 91 的不适用行保持双标记 | 文档约束，无代码 | 42g |
| §8.13 ruling 105 ②：测试库保持 `trust`，错误令牌被拒由真实 RDS 的 live 用例覆盖 | live 欠账（route-dispositions lane 登记的 RDS id） | 37b |
| §8.13 ruling 105 ③：最后一个 `PgPools` 句柄被丢弃时令牌刷新任务停止 | 用例 `infra_postgres::pools::dropping_every_handle_of_a_pool_set_stops_its_token_refresh` | 37b |

反向（任务 -> 设计条目）。

| 任务 | 来源 |
|---|---|
| 37b | §8.13 ruling 105 ②③ |
| 42g | §8.13 ruling 105 ① |

### 双向审查结论（ruling 105 补行）

**核对范围**：设计 §8.13 ruling 105 条的三点；本计划 Task 37b、42g。**正向**：三点各一行。**反向**：两个任务都回指该条。**不匹配清单**：无。

## 设计 ↔ 计划对照表（closure-docs lane 增补，2026-12-06）

来源：复审 2026-12-06c（`reaudit-2026-12-06c-closure.md`）T1、T2、T3、T7、T9、T10、T12 与协调方裁定 115-117、127-129。上文各表不变；下表只列本 lane 改动状态格、标记或台账的设计条目。翻转规则：只有用例在仓库记录的最近全量运行（`e4bbc59ed1`，12919 passed）的树中、且读过用例体确认覆盖本行时才改"已验收"并同提交写 evidence（ruling 128）。

| 设计条目 | 要求 | 任务 |
|---|---|---|
| §8.2 E-T21-5 ruling 100 标记、B7 字符串数组 prompt 流式合并的 UD-36 标记（T2、T3） | 改为 `[协调方按推荐裁定 …]`（ruling 129） | 42e |
| 附录 A.3.1 `vector_store_pre_call_hook`、A.3.4 redis batch、A.3.6 `responses_api_deployment`、A.3.3.1 D-T5（T1） | 无记录的运行：状态格回到"实现中"（ruling 128） | 42e |
| 附录 A.3.3.1 D-T5 状态格（T10） | 改指 `app::inference::pipeline::chat_max_tokens_above_capacity_is_refused_with_the_limit_named` | 42e |
| 附录 A.1 a2a、soniox（T12） | 改正陈旧文字，状态不变 | 42a |
| 附录 A.2 g14 `POST /v1/mcp/server/{id}/oauth-user-credential`（T7） | 映射改为 `POST /authorize/connect`，fixture `g14-mcp.toml` 同步，状态不变 | 42c |
| 附录 A.2 g07、g10、g14、g25 的 4 个陈旧行（T9） | 改"已验收"并绑定 `stale-*` evidence | 42b、42c |
| 附录 A.3.1、A.3.2、A.3.3、A.3.6、A.3.8、A.3.9、A.3.12、A.3.13.1、A.3.13.3、A.3.13.5、A.3.13.7 的 44 个陈旧行（T9） | 同上 | 42e |
| 附录 A.4 的 4 个陈旧行（T9） | 同上 | 42f |
| 附录 A.2 g01、g03、g04 agents、A.3.6 `continuation_prefill`、A.4.1 completion 行（T5，ruling 127） | 状态格写明 lane closure-tests 的 live 欠账 id，状态不变 | 42b、42e、42f |
| 附录 A.2 g04、g05、g21、g33、g46，A.3.7、A.3.10、A.3.13.1 的 14 个 C-test 行 | 状态格写明 lane closure-tests 的专用用例，无记录的运行，状态不变 | 42b、42c、42d1、42d2、42e |

反向（任务 -> 设计条目）。

| 任务 | 来源 |
|---|---|
| 42a | 附录 A.1 a2a、soniox |
| 42b | 附录 A.2 g01、g03、g04、g05、g07、g10 的上述行 |
| 42c | 附录 A.2 g14、g21、g25 的上述行 |
| 42d1 | 附录 A.2 g33 的上述行 |
| 42d2 | 附录 A.2 g46 的上述行 |
| 42e | §8.2 与 B7 标记，附录 A.3.x 的上述行 |
| 42f | 附录 A.4、A.4.1 的上述行 |

### 双向审查结论（closure-docs lane）

**核对范围**：复审 T1、T2、T3、T7、T9（95 个 S 行逐行读用例体）、T10、T12 与 ruling 127 的 T5 行、C-test 行；`xtask/src/parity/{gate,rows,ledger}.rs` 的 R2、R3、R5、R9、R10。

**正向（设计 → 计划）**：上表每个设计条目都落在 Part F 的回填任务上。**反向（计划 → 设计）**：本 lane 只改状态格、标记、fixture `g14-mcp.toml` 与 `docs/parity/ledger.toml`，每个 `stale-*` evidence 块都追溯到上表一行。

**不匹配清单与处理**：
- [不匹配] 95 个 S 行中 43 行的用例不覆盖本行要求（ENT 行无授权门控用例、只测拒绝不测效果、只有 live 登记无用例 id、用例晚于记录的运行）：处理：保持"实现中"，逐行理由见 progress.md 本 lane 一节，缺的用例列给 lane closure-tests。
- [不匹配] A.2 g14 `POST .../oauth-user-credential` 映射到只有 DELETE 的管理路由 ↔ 用户 token 由授权流程存入：处理：映射改为 `POST /authorize/connect`；路由级用例缺失，保持"实现中"。

结论：双向无未处理项。

## 设计 ↔ 计划对照表补行（合并分支 merge-1206c 的 strict_scan 清单收尾，2026-12-06）

**Spec:** docs/superpowers/specs/2026-10-31-rust-rewrite-design.md

主表沿用上文，未改动。

| 设计条目 | 内容 | 任务 |
|---|---|---|
| §8.21.14 矩阵覆盖：`AdminResourceWithoutMatrixRow` 无例外 | 每个变体都已有矩阵行，删除 `MATRIX_ROW_PENDING` 与其放行判断（含已删除变体 `McpSubmissions`） | `xtask/src/strict_scan.rs::matrix_row_violations`；用例 `xtask::strict_scan::an_admin_resource_without_a_matrix_row_is_rejected` |
| §8.21.14 `UnusedActorInFlows` 无例外 | `egress_ips` 已做 system 读与 `McpServers` 写判断，删除放行清单 | `xtask/src/strict_scan.rs::unused_actor_violations`；用例 `xtask::strict_scan::an_unused_actor_in_an_admin_flows_impl_is_rejected_and_elsewhere_is_not` |
| §8.21.14 `ClampedClientValue`、`ActorScopeHelperCopy` 清单 | 删除已合入修复的项：realtime `asked.min(cap)`，以及 `agents/service.rs`、`policy/{admin,preview,templates}.rs` 的 actor 助手 | `CLAMP_ALLOWLIST`、`ACTOR_SCOPE_HELPER_ALLOWLIST`；用例 `xtask::strict_scan::the_real_repository_has_zero_violations` |

**双向审查结论**：核对范围为设计 §8.21.14 骨架约定段的 merge-1206c 回写与本次收尾提交。正向，回写的三项各有一行；反向，提交只改 `xtask/src/strict_scan.rs`、其 suite 文件与上述设计句，全部追溯到上表。不匹配清单：无。
