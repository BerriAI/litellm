# ADR 050: 对等台账、源码 tip 规则与严格发布模式

Status: Accepted **[设计方决定，控制方裁定，用户可否决]**（P12 计划 D1、D3、D4、D5、D10、D12；设计 §11 的 P12 回写；本记录写于 2026-12-02，记录已在计划与代码里的决定，不是新决定）

## Context

设计 §13 的切换门禁要求附录 A 的每一行"已验收"或带理由"不适用"。附录只有 Markdown，没有机器可检的证据；产物（压测 verdict、演练记录、回放结果）自己提交后 `HEAD` 必变，"产物 tip 等于 HEAD"永远不成立；设计 §11 的分层门禁（canary 每晚、72 小时有效）与"单次全量、缺凭证失败"原先互相冲突。

## Decision

1. **状态只有一个来源：设计附录 A**。`docs/parity/ledger.toml` 只做"行到证据"的映射，没有第二份状态（D1）。行 id 由抽取器按内容寻址产生（`A1:`、`A2-gNN:`、`A3.<节>:`、`A4:`、`A41:`、`S11:`，D2）。
2. **证据记录**：`kind` 为 replay、live、local、sdk、bench、drill、rehearsal，`fresh` 为 `hours72` 或 `days7`；域选择器只允许用在 A.3、A.4、A.4.1 与 §11 场景行，且须填 `reviewer` 与 `note`；`cutover` 下 A.1 与 A.2 必须逐行列出（D3，`xtask/src/parity/ledger.rs`、`gate.rs`）。
3. **两个档位，没有豁免文件**：`xtask parity --profile rc` 只报告 open 行，结构性问题仍失败；`--profile cutover` 对 open 行也失败。"不适用"的签字只走 `docs/parity/waivers.toml` 与 `approvers.toml`（规则 R4），或设计里的 `[设计方决定]` 标记（D4）。
4. **源码 tip**：最后一次改动源码路径的提交，源码路径为 `crates/`、`xtask/`、`scripts/`、`config/`、`tests/`（不含 `tests/test_suite/fixtures/replay/`）、根 `Cargo.toml`、`Cargo.lock`、`rust-toolchain.toml`、`clippy.toml`。产物记录所依据的源码 tip，有效当且仅当该 tip 与 `HEAD` 之间的 diff 只触及 `docs/parity/`、`docs/bench/results/`、`docs/release/`、`tests/test_suite/fixtures/replay/`（D10，`xtask/src/repo.rs` 的 `source_tip`、`tip_valid`；`xtask/src/release.rs` 用它校验 verdict）。
5. **严格发布模式只有一次测试调用**：`xtask release-gate` 先列出全集（不执行），再一次性运行全部测试，覆盖率读自同一次运行；禁止过滤、`--skip`、多次调用；运行前删除 `dist/test_suite/skipped.tsv`；`release` 档的 skip 只允许 adr_010 §2 的机会样本原因（D5）。（计划写的 `release-fast` profile 已被用户 2026-11-24 的"只用 `release`"裁定取代。）
6. **canary 就是同一条 release-gate 命令的全量运行**：夜间作业运行 `--profile rc`，写 `dist/release/<run-id>/{list.txt, run.txt, skipped.tsv, report.json}`；切换时 `--profile cutover --runs <dir>...` 消费这些产物，要求每个 evidence 在至少一次有效运行中为 `ok`，且不早于 72 小时或 7 天。缺凭证即失败，所以不存在"canary 通过而 release 运行里 live 缺席"（D12）。7 天档的日程是 **[待设计方决定]**，取决于用户对 CI 平台的答复（U1）。

## Alternatives Considered

- 台账自带状态（`[[item_status]]`）：与设计附录两处漂移，不采用。
- 豁免文件：会成为绕过门禁的后门，不采用。
- 产物 tip 等于 HEAD：永远不成立，不采用。
- canary 作为较弱的单独检查：与 release 运行脱节，不采用。

## Consequences

门禁判断可复算、可审计；产物自己的提交不会使自己作废，而源码改动会使压测与演练作废。代价：回放样本单独带批次 tip，90 天新鲜度另行检查。

当前状态（树 `989c3bd317`，未编译未运行）：`xtask/src/parity/` 与 `xtask/src/release.rs` 已在树里，`approvers.toml` 与 `waivers.toml` 为空（U6 待用户，见 `docs/superpowers/u6-approver-proposal.md`），夜间 canary 调度未落地（U1、U5）。
