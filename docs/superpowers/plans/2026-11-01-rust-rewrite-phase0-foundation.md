# P0 清理、骨架与领域基础 Implementation Plan

> **收尾勾选（2026-12-05，docs-closeout）**：按审计 `audit-final-2026-12-05.md` §F 判为 DONE 的任务，其步骤复选框已全部勾选；PARTIAL、NOT DONE、WAIVED、BLOCKED 的任务保持未勾选。勾选只表示代码与本机用例已交付，live 验收欠账不由勾选表示，见 `docs/superpowers/live-acceptance-register.md`。

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在 `feature/rust-rewrite` 上删除旧实现，建立 Rust workspace、唯一测试入口、零 Python 与依赖白名单门禁，移植 util，并以 100% 覆盖实现 domain 的全部纯规则（限额、周期、限流、状态机、结算依据、用量归一化、计价、cooldown、授权、领域错误）。

**Architecture:** 只创建本阶段需要的 4 个 package：`litellm-util`、`litellm-domain`、`xtask`、`litellm-test-suite`。domain 只依赖纯库（serde、serde_json、rust_decimal、jiff、ulid、thiserror），不做 IO、不依赖 async runtime。所有测试在 `tests/test_suite/suite/` 下按被测 crate 分模块，经 pub API 测试。官方 crate 的代码按 §12 移植：去掉 `expect/unwrap`、去掉 Python 兼容语义、金额从 f64 改为 `Decimal`，原 crate 内联的 `#[cfg(test)]` 用例迁到 test_suite。

**Tech Stack:** Rust 1.98.0、edition 2024；serde 1、serde_json 1（`float_roundtrip`）、rust_decimal 1.41、jiff 0.2.37（`tzdb-bundle-always`）、ulid 1、thiserror 2、subtle 2.6、veil 0.3.0、fancy-regex 0.19.2、bytes 1、tokio-util 0.7、futures-util 0.3、aws-smithy-eventstream =0.61.4、aws-smithy-types 1.6.1；测试用 rstest 0.26.1、proptest 1.7、tokio 1、toml 0.8。

**Spec:** `docs/superpowers/specs/2026-10-31-rust-rewrite-design.md`。路线图：`docs/superpowers/plans/2026-11-01-rust-rewrite-roadmap.md`（本计划是其中的 P0）。参考源（只读）：`/Users/aidenpan/RustroverProjects/litellm`（`main` = `a713ed6bab`），下文以 `REF/` 表示该路径。

## Global Constraints

- 工具链 `1.98.0`、edition 2024（§3）；根 `Cargo.toml` 的 `[profile.release-fast]`：`inherits = "release"`、`lto = "thin"`、`codegen-units = 16`、`incremental = true`、`debug-assertions = false`、`overflow-checks = false`。
- 一切 cargo 命令带 `--profile release-fast`。迭代期只用 `cargo check --profile release-fast -p <crate>`；每个任务的红/绿只跑 `cargo test --profile release-fast --test test_suite <filter>`；同一时刻只有一个编译（subagent 串行）；阶段末只做一次全量 clippy + build + test（Task 21）。
- 测试只在 `tests/test_suite/`（package `litellm-test-suite`，唯一 `[[test]] name = "test_suite"`）；生产代码无 `#[cfg(test)]`；测试临时目录在 `dist/test_suite/<用例名>/`。
- 不用模拟数据：纯规则用设计文档中的值；目录与计价用真实 `crates/infra-catalog/data/model_prices_and_context_window.json`；provider usage 用 `REF/tests/integration/cost_calculation/cases/*.py` 中已验证的 golden 载荷（fixture 内写明源文件与行号）；band/rate 用 `REF/litellm-rust/crates/model-catalog/tests/price_lookup_reference.json`。
- 每个库 crate 根：`#![deny(warnings)]`、`#![forbid(unsafe_code)]`；workspace lints 禁止 `unwrap_used`、`expect_used`、`panic`、`todo`、`unimplemented`、`unreachable`、`indexing_slicing`、`let_underscore_must_use`、`let_underscore_future`、`dbg_macro`；`cargo clippy --profile release-fast --workspace --all-targets -- -D warnings` 必须通过。
- 金额一律 `rust_decimal::Decimal`，禁止 f64 记账（§6.4）；目录数字从 JSON 字面量精确解析。
- 时间一律 UTC（`jiff::Timestamp`）；预算周期按 UTC 日历对齐，Week 按 ISO-8601（§6.1）。
- 状态机统一形态：`transition(from, event) -> Result<to, InvalidTransition>`（§6.6）；billing 迁移另返回预占效果。
- 零 Python：新增文件不得有 Python 扩展名或 Python 包管理文件；hook 与脚本不得调用 Python（§2.4）。
- `enterprise/` 代码不得阅读或移植（§2.4）。
- 提交格式：`<type>(<scope>): <subject>` + 空行 + 正文 + 空行 + `Co-Authored-By: Claude Opus 4.6 <noreply@anthropic.com>`；subject 首字母小写（`.githooks/commit-msg` 要求）；只在本地 `feature/rust-rewrite` 提交，不 push。

**编译次数预算**：Task 1、Task 20 不编译；Task 2–19 每个任务"红、绿"各一次过滤测试（`cargo test --profile release-fast --test test_suite <filter>`），共 36 次增量编译，迭代中的 `cargo check` 不计入；Task 3 另有一次 `cargo run -p xtask` 验证 hook；阶段末（Task 21）`cargo clippy` 1 次 + `cargo build --all-features` 1 次 + `cargo test --test test_suite` 1 次 + `cargo llvm-cov` 1 次（§11 要求 domain 覆盖率 100%，插桩编译无法与普通测试共用产物，这是超出"一次全量 build + test"基线的唯一一次，原因已在此说明）。若某任务需要第三次过滤测试运行，在该任务提交正文中写明原因。

## Review Focus

设计隐含但单个任务的主路径测试不会自然覆盖、最可能出问题的五类输入，已作为测试加入对应任务：

1. **目录价格字面量的精度**：`6E-9`、`1.25E-6`、`0.0000045` 这类科学计数与长小数必须精确变成 `Decimal`，不能经 f64 漂移。期望：`Decimal` 与字面量逐位相等。→ Task 15 `price_literals_parse_exactly`。
2. **上游 usage 自相矛盾**：OpenAI `cached_tokens > prompt_tokens`、DeepSeek `hit + miss ≠ prompt_tokens`、`reasoning_tokens > completion_tokens`。期望：返回 `UsageError`，不饱和到 0、不静默少计。→ Task 14 `inconsistent_reports_are_errors`。
3. **非 UTC 时间输入跨午夜**：带 `+08:00` 偏移的时间点落在 UTC 前一天/前一月。期望：周期按 UTC 计算。→ Task 9 `period_uses_utc_even_for_offset_input`。
4. **限流窗口长时间空闲后再访问**：上次写入的窗口距今 ≥ 2 个窗口。期望：previous 与 current 都按 0 计，不把陈旧计数带入估计。→ Task 10 `rotate_after_idle_gap_forgets_stale_counts`。
5. **零 Python 扫描的文件名变体**：`requirements-dev.txt`、`docs/x/REQUIREMENTS.TXT`、深层目录中的 `.python-version`、shebang 为 `#!/usr/bin/env python3` 的无扩展名脚本。期望：全部命中。→ Task 3 `name_variants_are_detected`、`shebang_scripts_are_detected`。

---

## 文件结构

```
/
├── Cargo.toml                         # workspace：members、[workspace.package]、[workspace.dependencies]、[workspace.lints]、profiles
├── rust-toolchain.toml                # 1.98.0
├── clippy.toml                        # reqwest/sqlx 禁令（§5.1）
├── .gitignore                         # /target/、/dist/、.DS_Store、.env
├── .githooks/commit-msg               # 保留（纯 shell，已有）
├── .githooks/pre-commit               # 新增：调用 xtask zero-python --staged
├── LICENSE                            # 保留
├── docs/superpowers/**                # 保留
├── docs/adrs/**                       # 保留；Task 20 新增 adr_002–adr_006，更新 AGENTS.md
├── crates/
│   ├── infra-catalog/data/model_prices_and_context_window.json   # 从仓库根移入（crate 本身在 P1 创建）
│   ├── util/                          # litellm-util
│   │   └── src/{lib.rs, error.rs, secret.rs, redaction.rs, framer/{mod.rs, error.rs, framed.rs, sse.rs, aws_event_stream.rs}}
│   └── domain/                        # litellm-domain
│       └── src/
│           ├── lib.rs
│           ├── money.rs               # Money、UnitPrice、Quantity
│           ├── ids.rs                 # RequestId、ResponseId、实体 id
│           ├── resource.rs            # ResourceKind、ResourceRef、TargetRef
│           ├── limits/{mod.rs, policy.rs, period.rs, budget.rs, scope.rs}
│           ├── ratelimit.rs           # 滑动窗口计数器与结算差额
│           ├── state/{mod.rs, api_key.rs, request.rs, deployment.rs, plugin.rs, session.rs, async_job.rs, managed_resource.rs, response.rs, mcp_session.rs, license.rs}
│           ├── billing/{mod.rs, operation.rs, settlement.rs, roles.rs}
│           ├── usage/{mod.rs, detail.rs, normalize.rs}
│           ├── cost/{mod.rs, meter.rs, price.rs, schedule.rs, key.rs, lower.rs, apply.rs, version.rs}
│           ├── router/{mod.rs, cooldown.rs, health.rs}
│           ├── authz.rs
│           └── error.rs               # DomainError
├── xtask/                             # package xtask（lib + bin）
│   └── src/{lib.rs, main.rs, repo.rs, zero_python.rs, deps.rs}
└── tests/test_suite/                  # package litellm-test-suite
    ├── Cargo.toml                     # [lib] src/lib.rs；[[test]] name = "test_suite", path = "suite/main.rs"
    ├── src/lib.rs                     # 测试支撑：workspace_root、fixture、dist 目录、目录 JSON 读取
    ├── fixtures/usage/*.json          # golden usage 载荷（带 _source）
    ├── fixtures/cost/price_lookup_reference.json
    ├── fixtures/cost/golden_costs.json
    └── suite/
        ├── main.rs
        ├── workspace.rs
        ├── xtask/{mod.rs, zero_python.rs, deps.rs}
        ├── util/{mod.rs, error.rs, secret.rs, redaction.rs, framer_sse.rs, framer_aws.rs, framer_chaining.rs}
        └── domain/{mod.rs, money.rs, ids.rs, limits.rs, ratelimit.rs, state_key.rs, state_lifecycle.rs, billing.rs, usage.rs, cost_lower.rs, cost_rate.rs, cost_apply.rs, router.rs, authz.rs}
```

决定（计划层面锁定）：
- package 名 = `litellm-` + 目录名（`crates/infra-http` → `litellm-infra-http`），`xtask` 例外；`xtask deps` 依赖此规则分类。
- 实体 id 为 ULID newtype（显示为 26 位 Crockford 串）；PG 中的列类型在 P1 的 `schema.sql` 决定（ULID 与 UUID 同为 128 位，可无损互转）。
- domain 统一使用 `jiff` 作为时间库（官方 `cost` crate 的 off-peak 依赖 jiff，且目录中 `tencent/deepseek-v4-pro-0813` 的 `weekday_timezone = "Asia/Shanghai"` 需要时区库；`time` crate 不带时区数据库）。
- 官方 `framer` 的 `aws`/`sse` feature 不保留：§5.1 规定 feature 不用于发布裁剪，util 总是编译两种 framer。

---

### Task 1: Phase 0 清理（§5.1）

**Files:**
- Delete: 除 `LICENSE`、`docs/superpowers/`、`docs/adrs/`、`.githooks/commit-msg` 以外的全部已跟踪文件（含 `.cargo/config.toml`、`.github/`、`.circleci/`、`rust-toolchain.toml`、`.gitignore` 等，后两者在 Task 2 重写）
- Move: `model_prices_and_context_window.json` → `crates/infra-catalog/data/model_prices_and_context_window.json`
- Delete（不保留）：`provider_endpoints_support.json`

**Interfaces:**
- Consumes: 无
- Produces: 只含保留项与目录快照的工作树；`crates/infra-catalog/data/model_prices_and_context_window.json`（Task 15–17 的真实目录数据来源）

保留 `.githooks/commit-msg` 的依据：它是纯 POSIX shell，已强制 `<type>(<scope>): <subject>` 格式，不调用 Python；基线 `a713ed6bab` 的 `.githooks/` 中没有 §5.1 提到的价格同步 hook（核实命令见 Step 1），目录快照同步改为 P1 的 `xtask catalog-sync`。

- [x] **Step 1: 记录清理前事实**

Run: `git ls-files .githooks && git grep -n "python" -- .githooks; git ls-files | wc -l`
Expected: 只列出 `.githooks/commit-msg`；`git grep` 无输出；文件总数约 15106。

- [x] **Step 2: 移动目录快照并删除其余内容**

```bash
mkdir -p crates/infra-catalog/data
git mv model_prices_and_context_window.json crates/infra-catalog/data/model_prices_and_context_window.json
git ls-files -z | grep -zv -E '^(LICENSE|docs/superpowers/|docs/adrs/|\.githooks/commit-msg|crates/infra-catalog/data/model_prices_and_context_window\.json)' | xargs -0 git rm -q --
git status --porcelain --ignored   # 列出未跟踪/被忽略的残留，逐项确认
```

残留只按旧实现的顶层目录名删除（不使用 `git clean -x`，避免误删 worktree 中与旧实现无关的本地文件）：

```bash
for d in .agents .cargo .circleci .devcontainer .github .semgrep backend ci_cd cookbook db_scripts docker enterprise examples gateway helm litellm litellm-proxy-extras litellm-rust litellm_cli migrations packaging scripts skills terraform tests ui vscode-extension node_modules .venv; do
  [ -e "$d" ] && rm -rf -- "$d"
done
```

`git status --porcelain --ignored` 中仍存在、但不属于上面目录的条目，记录在提交正文中并保留，交由用户决定。

- [x] **Step 3: 验证工作树**

Run: `git ls-files | sed 's#/.*##' | sort -u` 和 `git ls-files | grep -c -E '\.(py|ipynb)$|pyproject\.toml|requirements.*\.txt|poetry\.lock|Pipfile|tox\.ini|\.python-version|uv\.lock'`
Expected: 顶层只有 `.githooks`、`LICENSE`、`crates`、`docs`；第二条输出 `0`。

- [x] **Step 4: Commit**

```bash
git commit -m "chore(repo): remove python implementation for rust rewrite" -m "Phase 0 cleanup per design section 5.1. Keep LICENSE, docs/superpowers, docs/adrs and the pure-shell commit-msg hook. Move model_prices_and_context_window.json to crates/infra-catalog/data; drop provider_endpoints_support.json." -m "Co-Authored-By: Claude Opus 4.6 <noreply@anthropic.com>"
```

---

### Task 2: Workspace 骨架与唯一测试入口

**Files:**
- Create: `Cargo.toml`、`rust-toolchain.toml`、`clippy.toml`、`.gitignore`
- Create: `crates/util/Cargo.toml`、`crates/util/src/lib.rs`
- Create: `crates/domain/Cargo.toml`、`crates/domain/src/lib.rs`
- Create: `xtask/Cargo.toml`、`xtask/src/lib.rs`、`xtask/src/main.rs`
- Create: `tests/test_suite/Cargo.toml`、`tests/test_suite/src/lib.rs`、`tests/test_suite/suite/main.rs`、`tests/test_suite/suite/workspace.rs`

**Interfaces:**
- Consumes: Task 1 的工作树
- Produces:
  - `litellm_test_suite::workspace_root() -> std::path::PathBuf`（`CARGO_MANIFEST_DIR/../..`）
  - `litellm_test_suite::fixture_path(rel: &str) -> PathBuf`（`tests/test_suite/fixtures/<rel>`）
  - `litellm_test_suite::read_json(path: &Path) -> Result<serde_json::Value, SupportError>`
  - `litellm_test_suite::dist_dir(case: &str) -> Result<PathBuf, SupportError>`（删除并重建 `dist/test_suite/<case>/`）
  - `litellm_test_suite::catalog_path() -> PathBuf`（`crates/infra-catalog/data/model_prices_and_context_window.json`）
  - `pub enum SupportError { Io(std::io::Error), Json(serde_json::Error) }`（thiserror）

根 `Cargo.toml` 的确定内容：

```toml
[workspace]
resolver = "3"
members = ["crates/util", "crates/domain", "xtask", "tests/test_suite"]

[workspace.package]
version = "0.1.0"
edition = "2024"
rust-version = "1.98"
license = "MIT"
publish = false

[workspace.dependencies]
litellm-util = { path = "crates/util" }
litellm-domain = { path = "crates/domain" }
xtask = { path = "xtask" }
serde = { version = "1.0", features = ["derive"] }
serde_json = { version = "1.0", features = ["float_roundtrip"] }
thiserror = "2.0"
rust_decimal = { version = "1.41", features = ["serde"] }
jiff = { version = "0.2.37", default-features = false, features = ["std", "serde", "tzdb-bundle-always"] }
ulid = { version = "1", features = ["serde"] }
subtle = "2.6"
veil = "0.3.0"
fancy-regex = "0.19.2"
bytes = "1"
futures-util = { version = "0.3", default-features = false, features = ["sink", "std"] }
tokio-util = { version = "0.7", features = ["codec", "io"] }
aws-smithy-eventstream = "=0.61.4"
aws-smithy-types = "1.6.1"
tokio = { version = "1", features = ["rt-multi-thread", "macros"] }
toml = "0.8"
rstest = "0.26.1"
proptest = "1.7.0"

[workspace.lints.rust]
unsafe_code = "forbid"
unused_must_use = "deny"

[workspace.lints.clippy]
unwrap_used = "deny"
expect_used = "deny"
panic = "deny"
todo = "deny"
unimplemented = "deny"
unreachable = "deny"
indexing_slicing = "deny"
let_underscore_must_use = "deny"
let_underscore_future = "deny"
dbg_macro = "deny"

[profile.release]
opt-level = 3
lto = "fat"
codegen-units = 1
debug = false
incremental = false
strip = "symbols"

[profile.release-fast]
inherits = "release"
lto = "thin"
codegen-units = 16
incremental = true
debug-assertions = false
overflow-checks = false
```

`clippy.toml`（§5.1："reqwest 只能在 infra-http 构建；禁止非 `query!` SQL"；条目沿用 `REF/litellm-rust/clippy.toml`，去掉 pyo3 条目；P0 依赖图里没有 reqwest/sqlx，因此每条带 `allow-invalid = true`，避免"路径无法解析"告警在 `-D warnings` 下失败）：`disallowed-methods` 列 `reqwest::Client::new`、`reqwest::Client::builder`、`reqwest::ClientBuilder::{danger_accept_invalid_certs, tls_danger_accept_invalid_certs, tls_danger_accept_invalid_hostnames, identity, use_preconfigured_tls, tls_backend_preconfigured}`、`sqlx::{query, query_as, query_scalar, query_with, query_as_with, query_scalar_with, raw_sql}`；`disallowed-types` 列 `reqwest::Client`、`reqwest::ClientBuilder`。

`tests/test_suite/Cargo.toml`：`[lib] path = "src/lib.rs"`、`autotests = false`、`[[test]] name = "test_suite" path = "suite/main.rs" harness = true`；`[dependencies]`：`serde_json`、`thiserror`；`[dev-dependencies]`：`litellm-util`、`litellm-domain`、`xtask`、`serde`、`toml`、`rstest`、`proptest`、`tokio`、`bytes`、`futures-util`、`rust_decimal`、`jiff`、`ulid`、`aws-smithy-eventstream`、`aws-smithy-types`；`[lints] workspace = true`。`suite/main.rs` 顶部 `#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::indexing_slicing)]`（只作用于测试 target）。

`.gitignore`：`/target/`、`/dist/`、`.DS_Store`、`.env`。`rust-toolchain.toml`：`channel = "1.98.0"`、`profile = "minimal"`、`components = ["rustfmt", "clippy"]`。每个新 crate 的 `Cargo.toml` 用 `version.workspace = true` 等继承并写 `[lints] workspace = true`；`src/lib.rs` 首两行 `#![deny(warnings)]`、`#![forbid(unsafe_code)]`。

- [x] **Step 1: 写失败测试 `suite/workspace.rs`**

```rust
#[test]
fn release_fast_profile_matches_user_rules() {
    let manifest: toml::Value = toml::from_str(&std::fs::read_to_string(
        litellm_test_suite::workspace_root().join("Cargo.toml")).unwrap()).unwrap();
    let p = &manifest["profile"]["release-fast"];
    assert_eq!(p["inherits"].as_str(), Some("release"));
    assert_eq!(p["debug-assertions"].as_bool(), Some(false));
    assert_eq!(p["overflow-checks"].as_bool(), Some(false));
    assert_eq!(manifest["workspace"]["package"]["edition"].as_str(), Some("2024"));
}

#[test]
fn toolchain_is_pinned_to_1_98_0() {
    let t: toml::Value = toml::from_str(&std::fs::read_to_string(
        litellm_test_suite::workspace_root().join("rust-toolchain.toml")).unwrap()).unwrap();
    assert_eq!(t["toolchain"]["channel"].as_str(), Some("1.98.0"));
}

#[test]
fn only_one_test_target_exists() {
    let m: toml::Value = toml::from_str(&std::fs::read_to_string(
        litellm_test_suite::workspace_root().join("tests/test_suite/Cargo.toml")).unwrap()).unwrap();
    let tests = m["test"].as_array().unwrap();
    assert_eq!(tests.len(), 1);
    assert_eq!(tests[0]["name"].as_str(), Some("test_suite"));
}
```

- [x] **Step 2: 运行，确认失败**

Run: `cargo test --profile release-fast --test test_suite workspace::`
Expected: FAIL（首次：`Cargo.toml` 尚不存在时 cargo 报 "could not find Cargo.toml"；骨架就绪后测试编译通过即转绿）。

- [x] **Step 3: 按上文内容创建全部骨架文件**

`xtask/src/main.rs` 此时只解析子命令名并对未知子命令返回退出码 2（Task 3、4 填充）；`crates/util/src/lib.rs`、`crates/domain/src/lib.rs` 只有 crate 级属性与模块文档注释。

- [x] **Step 4: 运行，确认通过**

Run: `cargo test --profile release-fast --test test_suite workspace::`
Expected: 3 passed。

- [x] **Step 5: Commit**

```bash
git add Cargo.toml rust-toolchain.toml clippy.toml .gitignore crates/util crates/domain xtask tests/test_suite
git commit -m "build(workspace): add rust workspace skeleton and single test entry" -m "Root manifest with release-fast profile and deny lints, toolchain 1.98.0, clippy bans for reqwest and unchecked sqlx, and the litellm-test-suite package with the only test target." -m "Co-Authored-By: Claude Opus 4.6 <noreply@anthropic.com>"
```

---

### Task 3: `xtask zero-python` 与 git hook（§2.4）

**Files:**
- Create: `xtask/src/repo.rs`、`xtask/src/zero_python.rs`、`.githooks/pre-commit`
- Modify: `xtask/src/lib.rs`、`xtask/src/main.rs`、`xtask/Cargo.toml`（依赖 `thiserror`、`serde_json`）
- Test: `tests/test_suite/suite/xtask/{mod.rs, zero_python.rs}`

**Interfaces:**
- Consumes: Task 2 的 `dist_dir`、`workspace_root`
- Produces:
  - `xtask::XtaskError`（thiserror：`Io`、`Git{status: i32, stderr: String}`、`Utf8`、`Json`、`Metadata(String)`）
  - `xtask::repo::workspace_root() -> Result<PathBuf, XtaskError>`（`git rev-parse --show-toplevel`）
  - `xtask::repo::FileSet { Tracked, Staged }`
  - `xtask::repo::list_files(root: &Path, set: FileSet) -> Result<Vec<PathBuf>, XtaskError>`（Tracked：`git ls-files -z --cached --others --exclude-standard`；Staged：`git diff --cached --name-only -z --diff-filter=ACMR`）
  - `xtask::zero_python::HitRule { Extension(String), FileName(String), RequirementsTxt, Shebang, ScriptInvokesPython { line: usize } }`
  - `xtask::zero_python::PythonHit { pub path: PathBuf, pub rule: HitRule }`
  - `xtask::zero_python::classify_path(rel: &Path) -> Option<HitRule>`
  - `xtask::zero_python::is_script_like(rel: &Path) -> bool`
  - `xtask::zero_python::scan_content(rel: &Path, content: &str) -> Vec<HitRule>`
  - `xtask::zero_python::scan(root: &Path, files: &[PathBuf]) -> Result<Vec<PythonHit>, XtaskError>`
  - CLI：`cargo run --profile release-fast -p xtask -- zero-python [--staged]`，有命中时逐行打印 `path: rule` 并以退出码 1 结束

规则（§2.4 列出的文件 + 基线中实际出现的 Python 包管理与源文件形态）：
- 扩展名（不区分大小写）：`py`、`pyi`、`pyc`、`pyo`、`pyd`、`pyx`、`ipynb`。
- 文件名（不区分大小写，任意目录层级）：`pyproject.toml`、`poetry.lock`、`pipfile`、`pipfile.lock`、`tox.ini`、`.python-version`、`setup.cfg`、`uv.lock`（基线根目录存在 `uv.lock`）。
- `requirements*.txt`（不区分大小写）。
- 内容检查只针对"脚本类"文件：`.githooks/` 下全部文件、`*.sh`、`build.rs`、`Makefile`、`Dockerfile*`、`*.yml`/`*.yaml`（任意目录）。第一行 shebang 含 `python` → `Shebang`；任一行匹配 `(^|[\s;&|(\x60])(python[0-9.]*|pip[0-9.]*|pytest|poetry)(\s|$)` → `ScriptInvokesPython{line}`（行号从 1 起）。无扩展名且首行为 shebang 的文件也视为脚本类。

`.githooks/pre-commit`（POSIX sh，可执行）：`exec cargo run --quiet --profile release-fast -p xtask -- zero-python --staged`。

- [x] **Step 1: 写失败测试**

```rust
use std::path::Path;
use xtask::zero_python::{classify_path, scan, scan_content, HitRule};

#[rstest::rstest]
#[case("litellm/main.py", "py")]
#[case("notebooks/a.IPYNB", "ipynb")]
#[case("stubs/x.pyi", "pyi")]
fn python_extensions_are_detected(#[case] p: &str, #[case] ext: &str) {
    assert_eq!(classify_path(Path::new(p)), Some(HitRule::Extension(ext.into())));
}

#[rstest::rstest]
#[case("pyproject.toml")] #[case("a/b/poetry.lock")] #[case("Pipfile")] #[case("tox.ini")]
#[case("deep/dir/.python-version")] #[case("uv.lock")] #[case("setup.cfg")]
fn python_tool_files_are_detected(#[case] p: &str) {
    assert!(matches!(classify_path(Path::new(p)), Some(HitRule::FileName(_))));
}

#[rstest::rstest]
#[case("requirements.txt")] #[case("requirements-dev.txt")] #[case("docs/x/REQUIREMENTS.TXT")]
fn name_variants_are_detected(#[case] p: &str) {
    assert_eq!(classify_path(Path::new(p)), Some(HitRule::RequirementsTxt));
}

#[test]
fn rust_and_docs_files_are_clean() {
    for p in ["Cargo.toml", "crates/domain/src/lib.rs", "docs/adrs/adr_001_x.md", "LICENSE"] {
        assert_eq!(classify_path(Path::new(p)), None, "{p}");
    }
}

#[test]
fn script_invocations_are_detected() {
    let hits = scan_content(Path::new(".githooks/pre-commit"), "#!/bin/sh\nset -e\npython3 tools/sync.py\n");
    assert_eq!(hits, vec![HitRule::ScriptInvokesPython { line: 3 }]);
    assert!(scan_content(Path::new("ci/build.sh"), "cargo build\n").is_empty());
}

#[test]
fn shebang_scripts_are_detected() {
    let dir = litellm_test_suite::dist_dir("zero_python_shebang").unwrap();
    std::fs::create_dir_all(dir.join("bin")).unwrap();
    std::fs::write(dir.join("bin/sync"), "#!/usr/bin/env python3\nprint(1)\n").unwrap();
    let hits = scan(&dir, &[std::path::PathBuf::from("bin/sync")]).unwrap();
    assert_eq!(hits.len(), 1);
    assert_eq!(hits[0].rule, HitRule::Shebang);
}

#[test]
fn repository_has_no_python() {
    let root = litellm_test_suite::workspace_root();
    let files = xtask::repo::list_files(&root, xtask::repo::FileSet::Tracked).unwrap();
    assert!(!files.is_empty());
    assert_eq!(scan(&root, &files).unwrap(), vec![]);
}
```

- [x] **Step 2: 运行，确认失败**

Run: `cargo test --profile release-fast --test test_suite xtask::zero_python`
Expected: FAIL，编译错误 `unresolved import xtask::zero_python`。

- [x] **Step 3: 实现 `repo.rs`、`zero_python.rs`、`main.rs` 的 `zero-python` 子命令与 `.githooks/pre-commit`**

`scan` 对每个文件先 `classify_path`，再对脚本类文件读内容调用 `scan_content`；文件不可读按 `XtaskError::Io` 返回，不跳过。

- [x] **Step 4: 运行，确认通过；再验证 hook 实际可执行**

Run: `cargo test --profile release-fast --test test_suite xtask::zero_python` → Expected: 全部 passed。
Run: `chmod +x .githooks/pre-commit && git config core.hooksPath .githooks && .githooks/pre-commit; echo $?` → Expected: 输出 `0`。

- [x] **Step 5: Commit**

```bash
git add xtask .githooks/pre-commit tests/test_suite/suite
git commit -m "feat(xtask): add zero-python repository scan and pre-commit hook" -m "Implements the design section 2.4 repository gate: python extensions, packaging files, requirements*.txt and python invocations in hooks, scripts and workflow files. The pre-commit hook runs the scan on staged files." -m "Co-Authored-By: Claude Opus 4.6 <noreply@anthropic.com>"
```

---

### Task 4: `xtask deps` 依赖白名单检查（§5.2）

**Files:**
- Create: `xtask/src/deps.rs`
- Modify: `xtask/src/lib.rs`、`xtask/src/main.rs`
- Test: `tests/test_suite/suite/xtask/deps.rs`

**Interfaces:**
- Consumes: `xtask::XtaskError`、`xtask::repo::workspace_root`
- Produces:
  - `xtask::deps::Layer { Util, Protocol, Domain, Ports, App, Infra(String), ApiHttp, Server, SandboxRunner, Client, Cli, LicenseSigner, TestSupport, TestSuite, Tool }`
  - `xtask::deps::layer_of(package: &str) -> Option<Layer>`（`litellm-util`→Util、`litellm-infra-<x>`→`Infra("<x>")`、`litellm-test-support`→TestSupport、`litellm-test-suite`→TestSuite、`xtask`→Tool，其余按 §5.1 名称）
  - `xtask::deps::CrateGraph`；`CrateGraph::from_edges<'a>(nodes: &[&'a str], edges: &[(&'a str, &'a str)]) -> CrateGraph`；`CrateGraph::from_metadata(json: &serde_json::Value) -> Result<CrateGraph, XtaskError>`（只取 workspace 成员之间的边，normal/dev/build 三类依赖都计入）
  - `xtask::deps::Violation { Forbidden { from: String, to: String }, UnknownWorkspaceCrate { name: String }, SelfDependency { name: String }, Cycle { path: Vec<String> } }`
  - `xtask::deps::check(graph: &CrateGraph) -> Vec<Violation>`（结果按 `Ord` 排序，便于断言）
  - `xtask::deps::cargo_metadata(root: &Path) -> Result<serde_json::Value, XtaskError>`（`cargo metadata --format-version 1 --no-deps --offline`）
  - CLI：`cargo run --profile release-fast -p xtask -- deps`，违规时打印并以 1 退出

允许边（行依赖列，其余一律禁止，逐条来自 §5.2）：
- util → 无；protocol → util；domain → util；ports → util、protocol、domain；app → util、protocol、domain、ports；api-http → util、protocol、domain、app；server → util、protocol、domain、ports、app、任意 infra、api-http；client → util、protocol；cli → util、client；license-signer → util、domain、`infra-license`；test-support → util、protocol、domain、ports、app；sandbox-runner → util、domain、ports、`infra-http`、`infra-secrets`。
- infra-X → util、protocol、domain、ports；以及 `infra-http`、`infra-cloud-auth`、`infra-secrets`（X 自身除外）；以及族边：`infra-providers-{openai,compat,anthropic,aws,google,azure-ai,native,media,search,vector,agents}` → `infra-providers-core`；`infra-integrations-{tracing,logs,sinks,metrics,finops}` → `infra-integrations-core`；`infra-guardrails-{saas,cloud,local}` → `infra-guardrails-core`；`infra-integrations-core`、`infra-guardrails-core` → `infra-plugins`。
- test-suite → 除 server 外的任意 crate；tool（xtask）→ 任意非 dev-only 生产 crate。
- 任何生产 crate（除 test-support、test-suite、tool 外）依赖 test-support、test-suite 或 tool → `Forbidden`。
- 自依赖 → `SelfDependency`；任何环 → `Cycle`（DFS，`path` 从字典序最小节点开始并以该节点结束）；无法分类的 workspace 成员 → `UnknownWorkspaceCrate`。

- [x] **Step 1: 写失败测试（图来自 §11"crate 依赖检查的允许图与禁止图"一行与 §5.2 文字）**

```rust
use xtask::deps::{check, CrateGraph, Violation};

fn v(from: &str, to: &str) -> Violation { Violation::Forbidden { from: from.into(), to: to.into() } }

#[test]
fn provider_adapter_may_depend_on_providers_core() {
    let g = CrateGraph::from_edges(
        &["litellm-infra-providers-openai", "litellm-infra-providers-core", "litellm-infra-http", "litellm-ports"],
        &[("litellm-infra-providers-openai", "litellm-infra-providers-core"),
          ("litellm-infra-providers-openai", "litellm-infra-http"),
          ("litellm-infra-providers-core", "litellm-ports")]);
    assert_eq!(check(&g), vec![]);
}

#[test]
fn core_must_not_depend_on_a_concrete_adapter() {
    let g = CrateGraph::from_edges(&["litellm-infra-providers-core", "litellm-infra-providers-openai"],
        &[("litellm-infra-providers-core", "litellm-infra-providers-openai")]);
    assert_eq!(check(&g), vec![v("litellm-infra-providers-core", "litellm-infra-providers-openai")]);
}

#[test]
fn unrelated_infra_must_not_depend_on_providers_core() {
    let g = CrateGraph::from_edges(&["litellm-infra-redis", "litellm-infra-providers-core"],
        &[("litellm-infra-redis", "litellm-infra-providers-core")]);
    assert_eq!(check(&g), vec![v("litellm-infra-redis", "litellm-infra-providers-core")]);
}

#[test]
fn semantic_cache_must_not_depend_on_provider_crates() {
    let g = CrateGraph::from_edges(&["litellm-infra-cache-semantic", "litellm-infra-providers-openai"],
        &[("litellm-infra-cache-semantic", "litellm-infra-providers-openai")]);
    assert_eq!(check(&g), vec![v("litellm-infra-cache-semantic", "litellm-infra-providers-openai")]);
}

#[test]
fn server_must_not_depend_on_test_support() {
    let g = CrateGraph::from_edges(&["litellm-server", "litellm-test-support"],
        &[("litellm-server", "litellm-test-support")]);
    assert_eq!(check(&g), vec![v("litellm-server", "litellm-test-support")]);
}

#[test]
fn api_http_must_not_touch_infra_or_ports() {
    let g = CrateGraph::from_edges(&["litellm-api-http", "litellm-infra-postgres", "litellm-ports"],
        &[("litellm-api-http", "litellm-infra-postgres"), ("litellm-api-http", "litellm-ports")]);
    assert_eq!(check(&g), vec![v("litellm-api-http", "litellm-infra-postgres"), v("litellm-api-http", "litellm-ports")]);
}

#[test]
fn domain_must_not_depend_on_protocol() {
    let g = CrateGraph::from_edges(&["litellm-domain", "litellm-protocol"], &[("litellm-domain", "litellm-protocol")]);
    assert_eq!(check(&g), vec![v("litellm-domain", "litellm-protocol")]);
}

#[test]
fn cycles_are_rejected() {
    let g = CrateGraph::from_edges(&["litellm-infra-http", "litellm-infra-secrets"],
        &[("litellm-infra-http", "litellm-infra-secrets"), ("litellm-infra-secrets", "litellm-infra-http")]);
    assert!(check(&g).contains(&Violation::Cycle { path: vec![
        "litellm-infra-http".into(), "litellm-infra-secrets".into(), "litellm-infra-http".into()] }));
}

#[test]
fn unknown_workspace_crate_is_reported() {
    let g = CrateGraph::from_edges(&["litellm-misc"], &[]);
    assert_eq!(check(&g), vec![Violation::UnknownWorkspaceCrate { name: "litellm-misc".into() }]);
}

#[test]
fn real_workspace_has_no_violations() {
    let root = litellm_test_suite::workspace_root();
    let g = CrateGraph::from_metadata(&xtask::deps::cargo_metadata(&root).unwrap()).unwrap();
    assert_eq!(check(&g), vec![]);
}
```

- [x] **Step 2: 运行，确认失败**

Run: `cargo test --profile release-fast --test test_suite xtask::deps`
Expected: FAIL，`unresolved import xtask::deps`。

- [x] **Step 3: 实现 `deps.rs` 与 `deps` 子命令**

- [x] **Step 4: 运行，确认通过**

Run: `cargo test --profile release-fast --test test_suite xtask::deps`
Expected: 10 passed。

- [x] **Step 5: Commit**

```bash
git add xtask tests/test_suite/suite/xtask
git commit -m "feat(xtask): enforce crate dependency whitelist from cargo metadata" -m "Encodes the design section 5.2 matrix, the infra family edges, dev-only crate isolation, self dependency and cycle detection." -m "Co-Authored-By: Claude Opus 4.6 <noreply@anthropic.com>"
```

---

### Task 5: `util::error`（移植 `error` crate）

**Files:**
- Create: `crates/util/src/error.rs`（来源 `REF/litellm-rust/crates/error/src/lib.rs:1-58`）
- Modify: `crates/util/src/lib.rs`、`crates/util/Cargo.toml`（`thiserror`）
- Test: `tests/test_suite/suite/util/{mod.rs, error.rs}`（来源同文件 `:60-132` 的内联测试）

**Interfaces:**
- Produces（签名与来源一致）：`litellm_util::error::Report<'a>`（`Report::new(&dyn Error) `，`Display` 逐层渲染且每层只出现一次）、`litellm_util::error::find<'a, T: Error + 'static>(error: &'a (dyn Error + 'static)) -> Option<&'a T>`、`litellm_util::error::Source`（`Arc<dyn Error + Send + Sync>`，`Source::new`、`From<Box<dyn Error + Send + Sync>>`、`Deref`、按指针相等的 `PartialEq`/`Eq`、`Clone`）

- [x] **Step 1: 迁移测试**：把来源 `:60-132` 的 `Outer`/`Leaf` 测试类型与 4 组用例（`report_renders_every_layer_once` 的 4 个 case、`find_reaches_the_typed_cause_anywhere_in_the_chain` 的 4 个 case、`find_answers_none_when_the_chain_has_no_such_cause`、`a_clone_shares_its_cause`）原样写入 `suite/util/error.rs`，导入改为 `litellm_util::error::{find, Report, Source}`。
- [x] **Step 2: 运行确认失败**：`cargo test --profile release-fast --test test_suite util::error` → FAIL（`unresolved import litellm_util::error`）。
- [x] **Step 3: 移植 `error.rs`**（逐行移植，无行为变化）。
- [x] **Step 4: 运行确认通过**：同上命令 → 全部 passed。
- [x] **Step 5: Commit**：`feat(util): port error report chain from official error crate`（正文注明来源路径；Co-Authored-By 行）。

---

### Task 6: `util::secret` 与 `util::redaction`

**Files:**
- Create: `crates/util/src/secret.rs`（来源 `REF/litellm-rust/crates/secret-value/src/secret_value.rs`）
- Create: `crates/util/src/redaction.rs`（来源 `REF/litellm-rust/crates/tracing/src/redaction.rs:1-112`）
- Modify: `crates/util/src/lib.rs`、`crates/util/Cargo.toml`（`serde`、`subtle`、`veil`、`fancy-regex`）
- Test: `tests/test_suite/suite/util/{secret.rs, redaction.rs}`（redaction 用例来源同文件 `:114-140`）

**Interfaces:**
- Produces:
  - `litellm_util::secret::SecretValue`：`new(impl Into<String>) -> Self`、`expose(&self) -> &str`；`Debug` 输出 `[REDACTED]`；`PartialEq` 用 `subtle::ConstantTimeEq`；`Hash`；`Serialize` 输出 `"[REDACTED]"`、`Deserialize` 读原值（与来源一致）
  - `litellm_util::redaction::REDACTED: &str = "REDACTED"`
  - `litellm_util::redaction::RedactionError`（thiserror，包装 `fancy_regex::Error`）
  - `litellm_util::redaction::SecretRedactor::new(minimum_custom_key_length: usize) -> Result<Self, RedactionError>`（来源用 `.expect` 编译正则，此处改为返回错误）
  - `redact(&self, &str) -> String`、`try_redact(&self, &str) -> Result<String, RedactionError>`、`try_redact_structured(&self, key: Option<&str>, value: &str) -> Result<String, RedactionError>`、`try_redact_internal(&self, &str) -> Result<String, RedactionError>`

与来源的差异：`try_redact_internal` 删除对 `"Traceback (most recent call last):"` 的截断（Python 回溯格式，属于 §2.3 反目标中的 Python 兼容语义）；`DEFAULT_MINIMUM_CUSTOM_KEY_LENGTH = 16` 改为 `pub const`（测试需要）。

- [x] **Step 1: 写失败测试**

```rust
use litellm_util::secret::SecretValue;
use litellm_util::redaction::{SecretRedactor, REDACTED, DEFAULT_MINIMUM_CUSTOM_KEY_LENGTH};

#[test]
fn secret_value_never_prints_plaintext() {
    let s = SecretValue::new("sk-live-0123456789abcdef");
    assert_eq!(format!("{s:?}"), "SecretValue([REDACTED])");
    assert_eq!(serde_json::to_string(&s).unwrap(), "\"[REDACTED]\"");
    assert_eq!(s.expose(), "sk-live-0123456789abcdef");
    assert_eq!(s, SecretValue::new("sk-live-0123456789abcdef"));
}

// 下列 11 个 case 原样迁自 redaction.rs:117-127
#[rstest::rstest]
#[case::bearer("auth failed: Bearer abcdefghijklmnop", "auth failed: REDACTED")]
#[case::sk_key("key sk-abcdefghijklmnopqrstuvwxyz rejected", "key REDACTED rejected")]
#[case::short_sk_key_is_kept("sk-abc", "sk-abc")]
#[case::query_param("GET /v1?api_key=secret123&x=1", "GET /v1?REDACTED&x=1")]
#[case::dict_repr("{'api_key': 'abcdefghij'}", "{'REDACTED'}")]
#[case::url_credentials("postgres://user:pass@host/db", "postgres://REDACTED@host/db")]
#[case::case_insensitive("BEARER ABCDEFGHIJKLMNOP", "REDACTED")]
#[case::aws_key("AKIAABCDEFGHIJKLMNOP", "REDACTED")]
#[case::sas_signature("https://x.blob/a?sv=1&sig=abc%2B=", "https://x.blob/a?sv=1&REDACTED")]
#[case::password_needs_word_boundary("db_password=hunter2", "REDACTED")]
#[case::plain_text_is_kept(r#"{"message": "rejected"}"#, r#"{"message": "rejected"}"#)]
fn redacts_known_secret_shapes(#[case] input: &str, #[case] expected: &str) {
    assert_eq!(SecretRedactor::new(DEFAULT_MINIMUM_CUSTOM_KEY_LENGTH).unwrap().redact(input), expected);
}

#[test]
fn sk_threshold_follows_the_minimum_custom_key_length() {
    let r = SecretRedactor::new(8).unwrap();
    assert_eq!(r.redact("sk-abcde"), REDACTED);
    assert_eq!(r.redact("sk-abcd"), "sk-abcd");
}

#[test]
fn internal_details_are_redacted_without_python_traceback_handling() {
    let r = SecretRedactor::new(DEFAULT_MINIMUM_CUSTOM_KEY_LENGTH).unwrap();
    assert_eq!(r.try_redact_internal("connect 10.0.0.12 failed").unwrap(), "connect REDACTED failed");
    assert_eq!(r.try_redact_internal("x\nTraceback (most recent call last):\ny").unwrap(),
               "x\nTraceback (most recent call last):\ny");
}
```

- [x] **Step 2: 运行确认失败**：`cargo test --profile release-fast --test test_suite util::`（以模块前缀过滤，同时覆盖 secret 与 redaction）→ FAIL（unresolved import）。
- [x] **Step 3: 移植两文件**（按上面的差异说明）。
- [x] **Step 4: 运行确认通过**：`cargo test --profile release-fast --test test_suite util::` → 全部 passed。
- [x] **Step 5: Commit**：`feat(util): port secret value and secret redactor`。

---

### Task 7: `util::framer`（SSE 与 AWS event-stream）

**Files:**
- Create: `crates/util/src/framer/{mod.rs, error.rs, framed.rs, sse.rs, aws_event_stream.rs}`（来源 `REF/litellm-rust/crates/framer/src/` 同名文件）
- Modify: `crates/util/Cargo.toml`（`bytes`、`futures-util`、`tokio-util`、`aws-smithy-eventstream`、`aws-smithy-types`）
- Test: `tests/test_suite/suite/util/{framer_sse.rs, framer_aws.rs, framer_chaining.rs}`（来源 `REF/litellm-rust/crates/framer/tests/{sse.rs, aws_event_stream.rs, chaining.rs}` 与 `tests/support/mod.rs`）

**Interfaces:**
- Produces（与来源一致，去掉 cfg feature）：`litellm_util::framer::frames<S, B, E, D>(input: S, codec: D) -> impl Stream<Item = Result<D::Item, D::Error>> + Send`；`sse::{SseEvent, SseCodec, SseBlock, SseBlockCodec, decode_all}`；`aws_event_stream::AwsEventStreamCodec`；`error::{SseError, EventStreamError}`。P3 的 provider 流解析消费这些类型。

移植要求：来源中的切片索引改为 `get(..)` + 返回 `EventStreamError::Truncated`/`InvalidLength`，满足 `indexing_slicing` 禁令；不改变解码结果。来源测试中的 proptest 往返用例（`sse.rs`、`aws_event_stream.rs` 中以 `Strategy` 生成事件的用例）一并迁移：它们检验编解码不变量（解码(编码(x)) = x），输入是协议允许的任意值而不是业务数据。

- [x] **Step 1: 迁移测试**：把三个来源测试文件全部用例迁入对应 `suite/util/framer_*.rs`，导入改为 `litellm_util::framer::...`，`support/mod.rs` 的辅助函数并入各文件顶部。用例清单以来源为准，至少包括：SSE 的 `lines_the_spec_ignores_do_not_change_the_event`（7 个 case）、`dispatch_follows_the_data_buffer`（7 个 case）、`eof_between_events_ends_the_stream_cleanly`、未终止事件丢弃用例；AWS 的 `a_corrupt_crc_is_malformed`、`a_length_outside_the_frame_bounds_fails_before_buffering`（0、15、16 MiB+1、u32::MAX）、`eof_inside_a_frame_is_truncation`、`a_frame_at_exactly_the_maximum_length_decodes`、`a_frame_one_byte_over_the_maximum_length_is_rejected_by_its_prelude`、`an_empty_body_yields_nothing`、`a_complete_frame_precedes_a_truncated_following_frame`、`a_body_error_after_a_complete_frame_preserves_its_cause`；chaining 的 `a_truncated_envelope_after_an_sse_event_keeps_the_event_and_its_cause`。
- [x] **Step 2: 运行确认失败**：`cargo test --profile release-fast --test test_suite util::framer` → FAIL（unresolved import）。
- [x] **Step 3: 移植 framer 源文件**（按移植要求）。
- [x] **Step 4: 运行确认通过**：同上 → 全部 passed，用例数与来源一致。
- [x] **Step 5: Commit**：`feat(util): port sse and aws event-stream framers`。

---

### Task 8: domain 基础：money、ids、resource

**Files:**
- Create: `crates/domain/src/{money.rs, ids.rs, resource.rs}`
- Modify: `crates/domain/src/lib.rs`、`crates/domain/Cargo.toml`（`serde`、`serde_json`、`thiserror`、`rust_decimal`、`jiff`、`ulid`）
- Test: `tests/test_suite/suite/domain/{mod.rs, money.rs, ids.rs}`

**Interfaces:**
- Produces:
  - `money::Money(Decimal)`：`ZERO`、`new(Decimal) -> Money`、`amount(&self) -> Decimal`、`checked_add(self, Money) -> Result<Money, MoneyError>`、`checked_sub`、`is_negative(&self) -> bool`；`Ord`、`Serialize/Deserialize`（字符串）
  - `money::UnitPrice(Decimal)`：`new(Decimal) -> Result<UnitPrice, MoneyError>`（负数 → `Negative`）、`per_unit(&self) -> Decimal`、`times(&self, q: Quantity) -> Result<Money, MoneyError>`、`scaled(&self, factor: Decimal) -> Result<UnitPrice, MoneyError>`
  - `money::Quantity(Decimal)`：`new(Decimal) -> Result<Quantity, MoneyError>`（负数 → `Negative`）、`from_u64(u64) -> Quantity`、`value(&self) -> Decimal`
  - `money::MoneyError { Negative, Overflow }`
  - `ids::RequestId`：`from_ulid(Ulid) -> RequestId`、`ulid(&self) -> Ulid`、`timestamp_ms(&self) -> u64`、`Display` = `"req_" + 26 位 ULID`、`FromStr`（§4.3）
  - `ids::ResponseId`：同上，前缀 `"resp_"`（§8.15）
  - `ids::IdError { MissingPrefix { expected: &'static str }, InvalidUlid }`
  - 实体 id（宏生成，ULID newtype，`new(Ulid)`、`ulid()`、`Display`/`FromStr` 为裸 ULID、`Copy + Ord + Hash + Serialize/Deserialize`）：`OrgId`、`TeamId`、`ProjectId`、`UserId`、`ApiKeyId`、`ServiceAccountId`、`TagId`、`ModelGroupId`、`DeploymentId`、`CredentialId`、`McpServerId`、`McpToolId`、`SearchToolId`、`VectorStoreId`、`GuardrailId`、`AgentId`、`PassthroughEndpointId`、`SandboxProfileId`、`ContainerId`、`OperationId`、`EventId`、`CatalogVersionId`
  - `ids::EndUserRef(String)`：`new(impl Into<String>) -> Result<EndUserRef, IdError>`（空串 → `IdError::Empty`），`as_str()`；EndUser 的 id 是外部标识（§6.1）
  - `resource::ResourceKind { ModelGroup, McpServer, McpTool, SearchTool, VectorStore, Guardrail, Agent, Passthrough, Container, SandboxProfile }`（§6.4），`as_str()` 返回 snake_case（`"model_group"` 等）
  - `resource::ResourceRef { ModelGroup(ModelGroupId), McpServer(McpServerId), McpTool(McpToolId), SearchTool(SearchToolId), VectorStore(VectorStoreId), Guardrail(GuardrailId), Agent(AgentId), Passthrough(PassthroughEndpointId), Container(ContainerId), SandboxProfile(SandboxProfileId) }`，`kind(&self) -> ResourceKind`
  - `resource::TargetRef { ModelGroup(ModelGroupId), SearchTool(SearchToolId), VectorStore(VectorStoreId), Passthrough(PassthroughEndpointId) }`（§8.18.1 `CallEndpoint::target`）

- [x] **Step 1: 写失败测试**

```rust
use std::str::FromStr;
use rust_decimal::Decimal;
use litellm_domain::money::{Money, MoneyError, Quantity, UnitPrice};
use litellm_domain::ids::{IdError, RequestId, ResponseId};

fn d(s: &str) -> Decimal { Decimal::from_str_exact(s).unwrap() }

#[test]
fn unit_price_times_quantity_is_exact() {
    // claude-haiku-4-5 的 cache_creation_input_token_cost = 1.25E-6（真实目录），× 9216
    let p = UnitPrice::new(d("0.00000125")).unwrap();
    assert_eq!(p.times(Quantity::from_u64(9216)).unwrap(), Money::new(d("0.01152")));
}

#[test]
fn negative_prices_and_quantities_are_rejected() {
    assert_eq!(UnitPrice::new(d("-0.1")), Err(MoneyError::Negative));
    assert_eq!(Quantity::new(d("-1")), Err(MoneyError::Negative));
}

#[test]
fn money_overflow_is_an_error() {
    assert_eq!(Money::new(Decimal::MAX).checked_add(Money::new(Decimal::ONE)), Err(MoneyError::Overflow));
}

#[test]
fn request_id_is_req_prefixed_ulid_with_recoverable_time() {
    let u = ulid::Ulid::from_parts(1_793_491_200_000, 42); // 2026-11-01T00:00:00Z
    let id = RequestId::from_ulid(u);
    let s = id.to_string();
    assert!(s.starts_with("req_") && s.len() == 30);
    assert_eq!(RequestId::from_str(&s).unwrap(), id);
    assert_eq!(id.timestamp_ms(), 1_793_491_200_000);
}

#[test]
fn request_id_parsing_rejects_wrong_prefix_and_bad_ulid() {
    assert_eq!(RequestId::from_str("resp_01JBX0000000000000000000AA"), Err(IdError::MissingPrefix { expected: "req_" }));
    assert_eq!(RequestId::from_str("req_not-a-ulid"), Err(IdError::InvalidUlid));
    assert!(ResponseId::from_str("resp_01JBX0000000000000000000AA").is_ok());
}
```

- [x] **Step 2: 运行确认失败**：`cargo test --profile release-fast --test test_suite domain::`（此时 domain 只有 money 与 ids 两组测试）→ FAIL（unresolved import）。
- [x] **Step 3: 实现三个模块**（实体 id 用一个 `macro_rules! define_ulid_id` 生成）。
- [x] **Step 4: 运行确认通过**：同上 → passed。
- [x] **Step 5: Commit**：`feat(domain): add money, request ids and resource references`。

---

### Task 9: `domain::limits`：LimitPolicy、预算周期、预算判定、告警阈值（§6.1、§8.2、§8.22.2）

**Files:**
- Create: `crates/domain/src/limits/{mod.rs, policy.rs, period.rs, budget.rs, scope.rs}`
- Test: `tests/test_suite/suite/domain/limits.rs`

**Interfaces:**
- Consumes: `Money`、`ResourceRef`
- Produces:
  - `limits::BudgetPeriod { Day, Week, Month, Total }`
  - `limits::Budget { pub hard_limit: Option<Money>, pub soft_limit: Option<Money>, pub period: BudgetPeriod }`
  - `limits::TpmBasis { Input, Output, Total }`（`Default = Total`）
  - `limits::RateLimits { pub rpm: Option<u64>, pub tpm: Option<u64>, pub tpm_basis: TpmBasis, pub max_concurrency: Option<u32>, pub tpd: Option<u64> }`
  - `limits::LimitPolicy { pub budget: Option<Budget>, pub rate: Option<RateLimits>, pub resource_budgets: BTreeMap<ResourceRef, Budget> }`，`validate(&self) -> Result<(), LimitPolicyError>`；serde（P1 的 JSONB 列）
  - `limits::LimitPolicyError { NegativeLimit { field: &'static str }, SoftAboveHard }`（`resource_budgets` 内的错误同样返回这两种）
  - `limits::period_start(period: BudgetPeriod, at: jiff::Timestamp) -> jiff::civil::Date`（UTC 日历；Total = 1970-01-01）
  - `limits::period_id(period: BudgetPeriod, at: jiff::Timestamp) -> String`（Day `YYYY-MM-DD`、Week `YYYY-Www`（ISO 年）、Month `YYYY-MM`、Total `total`）
  - `limits::AccountBalance { pub hard_limit: Option<Money>, pub soft_limit: Option<Money>, pub settled: Money, pub reserved: Money, pub adjustments: Money }`
  - `limits::BudgetDecision { Admit, Exceeded { available: Money } }`
  - `limits::check_reservation(balance: &AccountBalance, upper_bound: Money) -> BudgetDecision`
  - `limits::AlertThreshold { SoftLimit, Pct85, Pct95, Pct100 }`
  - `limits::crossed_thresholds(balance: &AccountBalance, settled_before: Money, settled_after: Money) -> Vec<AlertThreshold>`
  - `limits::ScopeKind { Key, Project, Team, Membership, Org, EndUser, Tag, ModelGroup, AgentSession, McpServer, ShadowEvalJob }`、`limits::LimitScope { pub kind: ScopeKind, pub id: String, pub resource: Option<ResourceRef> }`（DomainError 使用；`resource` 表示资源级预算超限，实现 `Display`，Phase 0 终审裁定）

规则（逐条来自设计）：
- `validate`：`None` 不限；`hard_limit = 0` 合法（表示禁止调用）；任何负数 → `NegativeLimit`；`soft_limit > hard_limit`（二者都存在时）→ `SoftAboveHard`（§6.1）。
- **Phase 0 终审裁定**：校验只在反序列化中执行（`Budget` 经原始形态 `try_from` 校验，`Budget`/`RateLimits`/`LimitPolicy` 均 `deny_unknown_fields`），不再保留公开的 `LimitPolicy::validate`（单一校验路径）；字段拼写错误（如 `hard_limt`、`rpms`）反序列化失败，而非被读成不限额。下方测试示例的 `.validate()` 断言改为对 JSON 反序列化结果断言。
- `check_reservation`：`hard_limit = None` → `Admit`；`hard_limit = 0` → 恒 `Exceeded { available: 0 }`（§6.1"禁止调用"，与上界大小无关）；否则当 `settled + reserved + upper_bound ≤ hard_limit + adjustments` 时 `Admit`，否则 `Exceeded { available: hard_limit + adjustments − settled − reserved }`（§8.2 与 §9 `budget_accounts` 的可用额度公式合并）。
- `crossed_thresholds`：阈值点 = `soft_limit`、`0.85 × E`、`0.95 × E`、`1.00 × E`，其中 `E = hard_limit + adjustments`；"越过"定义为 `settled_before < t ≤ settled_after`；按 SoftLimit、Pct85、Pct95、Pct100 顺序返回；无 hard_limit 时只判 SoftLimit（§8.2、§8.22.2"首次越过 soft limit、85%、95%、100%"）。

- [x] **Step 1: 写失败测试**

```rust
use jiff::Timestamp;
use litellm_domain::limits::*;
use litellm_domain::money::Money;

fn m(s: &str) -> Money { Money::new(rust_decimal::Decimal::from_str_exact(s).unwrap()) }
fn ts(s: &str) -> Timestamp { s.parse().unwrap() }
fn bal(hard: Option<&str>, soft: Option<&str>, settled: &str, reserved: &str, adj: &str) -> AccountBalance {
    AccountBalance { hard_limit: hard.map(m), soft_limit: soft.map(m), settled: m(settled), reserved: m(reserved), adjustments: m(adj) }
}

#[test]
fn validate_rules_from_section_6_1() {
    let ok = |h: Option<&str>, s: Option<&str>| LimitPolicy { budget: Some(Budget { hard_limit: h.map(m), soft_limit: s.map(m), period: BudgetPeriod::Month }), ..Default::default() }.validate();
    assert_eq!(ok(None, None), Ok(()));
    assert_eq!(ok(Some("0"), None), Ok(()));
    assert_eq!(ok(Some("-1"), None), Err(LimitPolicyError::NegativeLimit { field: "hard_limit" }));
    assert_eq!(ok(Some("10"), Some("20")), Err(LimitPolicyError::SoftAboveHard));
    assert_eq!(ok(Some("10"), Some("10")), Ok(()));
}

#[rstest::rstest]
#[case(BudgetPeriod::Month, "2026-10-31T23:59:59Z", "2026-10-01", "2026-10")]
#[case(BudgetPeriod::Month, "2026-11-01T00:00:00Z", "2026-11-01", "2026-11")]
#[case(BudgetPeriod::Week, "2027-01-01T12:00:00Z", "2026-12-28", "2026-W53")]
#[case(BudgetPeriod::Week, "2024-12-30T00:00:00Z", "2024-12-30", "2025-W01")]
#[case(BudgetPeriod::Week, "2026-11-01T08:00:00Z", "2026-10-26", "2026-W44")]
#[case(BudgetPeriod::Day, "2026-02-28T23:59:59Z", "2026-02-28", "2026-02-28")]
#[case(BudgetPeriod::Total, "2026-11-01T00:00:00Z", "1970-01-01", "total")]
fn periods_are_utc_calendar_aligned(#[case] p: BudgetPeriod, #[case] at: &str, #[case] start: &str, #[case] id: &str) {
    assert_eq!(period_start(p, ts(at)).to_string(), start);
    assert_eq!(period_id(p, ts(at)), id);
}

#[test]
fn period_uses_utc_even_for_offset_input() {
    let at: Timestamp = "2026-11-01T07:30:00+08:00".parse().unwrap(); // = 2026-10-31T23:30Z
    assert_eq!(period_id(BudgetPeriod::Month, at), "2026-10");
    assert_eq!(period_id(BudgetPeriod::Day, at), "2026-10-31");
}

#[test]
fn hard_budget_reservation_rules() {
    // 附录 A.3.3.1 D-B2：剩余 0.01、上界 0.05 → 拒绝
    assert_eq!(check_reservation(&bal(Some("10"), None, "9.99", "0", "0"), m("0.05")), BudgetDecision::Exceeded { available: m("0.01") });
    assert_eq!(check_reservation(&bal(Some("10"), None, "9.95", "0", "0"), m("0.05")), BudgetDecision::Admit);
    assert_eq!(check_reservation(&bal(Some("10"), None, "9.95", "0.01", "0"), m("0.05")), BudgetDecision::Exceeded { available: m("0.04") });
    assert_eq!(check_reservation(&bal(Some("10"), None, "9.99", "0", "1"), m("0.05")), BudgetDecision::Admit);
    assert_eq!(check_reservation(&bal(None, None, "1000", "0", "0"), m("5")), BudgetDecision::Admit);
    assert_eq!(check_reservation(&bal(Some("0"), None, "0", "0", "0"), m("0")), BudgetDecision::Exceeded { available: m("0") });
}

#[test]
fn soft_alert_thresholds_fire_once_per_crossing() {
    let b = bal(Some("100"), Some("50"), "0", "0", "0");
    assert_eq!(crossed_thresholds(&b, m("40"), m("90")), vec![AlertThreshold::SoftLimit, AlertThreshold::Pct85]);
    assert_eq!(crossed_thresholds(&b, m("90"), m("100")), vec![AlertThreshold::Pct95, AlertThreshold::Pct100]);
    assert_eq!(crossed_thresholds(&b, m("50"), m("60")), vec![]);
    let soft_only = bal(None, Some("50"), "0", "0", "0");
    assert_eq!(crossed_thresholds(&soft_only, m("49"), m("51")), vec![AlertThreshold::SoftLimit]);
}
```

- [x] **Step 2: 运行确认失败**：`cargo test --profile release-fast --test test_suite domain::limits` → FAIL（unresolved import）。
- [x] **Step 3: 实现**：周期用 `at.to_zoned(jiff::tz::TimeZone::UTC).date()`；Week 起点 `date.iso_week_date()` 的同周周一；id 中周年取 ISO 年。
- [x] **Step 4: 运行确认通过**：同上 → passed。
- [x] **Step 5: Commit**：`feat(domain): add limit policy validation, utc budget periods and budget checks`。

---

### Task 10: `domain::ratelimit`：滑动窗口计数器与结算差额（§8.2、附录 A.3.3.1）

**Files:**
- Create: `crates/domain/src/ratelimit.rs`
- Test: `tests/test_suite/suite/domain/ratelimit.rs`

**Interfaces:**
- Consumes: `limits::TpmBasis`
- Produces:
  - `ratelimit::WindowSpec { pub length_ms: u64 }`，`WindowSpec::MINUTE = 60_000`
  - `ratelimit::WindowState { pub window_index: u64, pub current: u64, pub previous: u64 }`（Redis 中保存的形态）
  - `ratelimit::SlidingCounts { pub previous: u64, pub current: u64, pub elapsed_in_current_ms: u64 }`
  - `ratelimit::rotate(spec: WindowSpec, state: WindowState, now_ms: u64) -> (WindowState, SlidingCounts)`（now 落在同窗口：不变；下一窗口：previous = current、current = 0；≥ 2 个窗口后：二者为 0）
  - `ratelimit::estimate_scaled(spec: WindowSpec, c: SlidingCounts) -> Option<u128>`（溢出 → `None`，`check` 据此拒绝；实现期裁定） = `previous × (length − elapsed) + current × length`（单位：计数×毫秒，避免小数）
  - `ratelimit::LimitCheck { Admit, LimitIsZero, Rejected { retry_after_ms: Option<u64> } }`（`None` = 单次请求自身就超过限额，等待也不会通过）
  - `ratelimit::check(limit: u64, cost: u64, spec: WindowSpec, c: SlidingCounts) -> LimitCheck`
  - `ratelimit::RetryAfter { secs: u64 }`，`RetryAfter::from_millis_ceil(ms: u64) -> RetryAfter`（向上取整到整秒，A.3.3.1"retry-after 为整数秒"）
  - `ratelimit::SettleTarget { ReservationWindow { delta: i64 }, CurrentWindow { add: u64 }, Dropped }`
  - `ratelimit::settle_delta(reserved_window: u64, now_window: u64, reserved: u64, actual: u64) -> Result<SettleTarget, RateLimitError>`（差额超出 i64 → `RateLimitError::DeltaOverflow`，禁止截断；实现期裁定）
  - `ratelimit::settle_daily(reserved_day: jiff::civil::Date, today: jiff::civil::Date, reserved: u64, actual: u64) -> Result<SettleTarget, RateLimitError>`（同上）
  - `ratelimit::InputTokens { pub uncached: u64, pub cache_read: u64 }`
  - `ratelimit::reserved_tokens(basis: TpmBasis, count_cache_read: bool, input: InputTokens, max_output: u64, n: u32) -> Option<u64>`（溢出 → `None`，调用方必须拒绝；禁止饱和到 `u64::MAX`，因为 `limit == u64::MAX` 时会被放行；实现期裁定）
  - `ratelimit::RateLimitError { DeltaOverflow }`；`rotate` 在时钟回拨（now 早于已存窗口）时保留计数并令 `elapsed_in_current_ms = 0`（previous 全权重，保守）

算法（测试只确定部分取值，此处固定实现）：

```text
check(limit, cost, L, c):
  limit == 0                      → LimitIsZero                         (A.3.3.1 D-Z1)
  cost > limit                    → Rejected{None}                      (A.3.3.1 D-T1)
  admit iff previous×(L−t) + (current+cost)×L ≤ limit×L                 (t = elapsed_in_current_ms)
  否则 retry_after_ms = Δ，按"之后无新请求"求最早可准入时刻：
    若 current+cost ≤ limit 且 previous > 0：
       R = limit − current − cost
       Δa = ceil((previous×(L−t) − R×L) / previous)
       若 t + Δa < L → Δ = Δa
    否则（或 t+Δa ≥ L）进入下一窗口，当前计数成为 previous：
       s = current == 0 ? 0 : ceil(L × (current − (limit − cost)) / current)，下限 0
       Δ = (L − t) + s
settle_delta(rw, nw, reserved, actual):
  diff = actual − reserved（有符号）
  nw ∈ {rw, rw+1}（预占窗口仍在滑动范围内） → ReservationWindow{delta: diff}
  否则 diff > 0 → CurrentWindow{add: diff}；diff ≤ 0 → Dropped        (§8.2)
settle_daily：同一 UTC 日 → ReservationWindow{diff}；否则同上规则
reserved_tokens(basis, ccr, input, max_output, n):
  in  = input.uncached + (ccr ? input.cache_read : 0)
  out = max_output × n
  Input → in；Output → out；Total → in + out                            (§8.2、A.3.3.1 D-T1/D-T2)
```

全部中间运算用 `u128`/`checked_*`，溢出按"拒绝"处理（`Rejected{None}`），不 panic。

- [x] **Step 1: 写失败测试**

```rust
use litellm_domain::ratelimit::*;
use litellm_domain::limits::TpmBasis;

const L: WindowSpec = WindowSpec::MINUTE;

#[test]
fn d_w1_weighted_previous_window_rejects_at_one_second_past_the_boundary() {
    // rpm=10，上一窗口 0:59 发了 10 个，当前窗口第 1 秒（1:01）再发 1 个
    let c = SlidingCounts { previous: 10, current: 0, elapsed_in_current_ms: 1_000 };
    assert_eq!(estimate_scaled(L, c), Some(590_000)); // = 10 × (1 − 1/60) × 60_000
    assert_eq!(check(10, 1, L, c), LimitCheck::Rejected { retry_after_ms: Some(5_000) });
    assert_eq!(RetryAfter::from_millis_ceil(5_000).secs, 5);
    let later = SlidingCounts { elapsed_in_current_ms: 6_000, ..c };
    assert_eq!(check(10, 1, L, later), LimitCheck::Admit);
}

#[test]
fn retry_after_rolls_into_next_window_when_current_is_full() {
    let c = SlidingCounts { previous: 0, current: 10, elapsed_in_current_ms: 30_000 };
    // 当前窗口已满：需等到下一窗口里 current×(L−s) ≤ (10−1)×L → s = 6_000
    assert_eq!(check(10, 1, L, c), LimitCheck::Rejected { retry_after_ms: Some(36_000) });
}

#[test]
fn d_z1_zero_limit_and_d_t1_oversized_request() {
    let idle = SlidingCounts { previous: 0, current: 0, elapsed_in_current_ms: 0 };
    assert_eq!(check(0, 1, L, idle), LimitCheck::LimitIsZero);
    let need = reserved_tokens(TpmBasis::Total, false, InputTokens { uncached: 900, cache_read: 0 }, 500, 1).unwrap();
    assert_eq!(need, 1_400);
    assert_eq!(check(1_000, need, L, idle), LimitCheck::Rejected { retry_after_ms: None });
}

#[test]
fn d_t2_cache_read_counting_and_n_multiplier() {
    let i = InputTokens { uncached: 200, cache_read: 800 };
    assert_eq!(reserved_tokens(TpmBasis::Input, false, i, 0, 1), Some(200));
    assert_eq!(reserved_tokens(TpmBasis::Input, true, i, 0, 1), Some(1_000));
    let i2 = InputTokens { uncached: 900, cache_read: 0 };
    assert_eq!(reserved_tokens(TpmBasis::Total, false, i2, 500, 3), Some(2_400));
    assert_eq!(reserved_tokens(TpmBasis::Output, false, i2, 500, 3), Some(1_500));
}

#[test]
fn rotate_after_idle_gap_forgets_stale_counts() {
    let s = WindowState { window_index: 100, current: 7, previous: 3 };
    assert_eq!(rotate(L, s, 100 * 60_000 + 10).1, SlidingCounts { previous: 3, current: 7, elapsed_in_current_ms: 10 });
    assert_eq!(rotate(L, s, 101 * 60_000 + 10).1, SlidingCounts { previous: 7, current: 0, elapsed_in_current_ms: 10 });
    assert_eq!(rotate(L, s, 102 * 60_000 + 10).1, SlidingCounts { previous: 0, current: 0, elapsed_in_current_ms: 10 });
}

#[test]
fn settlement_adjusts_reservation_window_or_only_adds_positive_diff() {
    assert_eq!(settle_delta(100, 100, 1_400, 1_000), Ok(SettleTarget::ReservationWindow { delta: -400 }));
    assert_eq!(settle_delta(100, 101, 1_400, 1_000), Ok(SettleTarget::ReservationWindow { delta: -400 }));
    assert_eq!(settle_delta(100, 102, 1_000, 1_400), Ok(SettleTarget::CurrentWindow { add: 400 }));
    assert_eq!(settle_delta(100, 102, 1_400, 1_000), Ok(SettleTarget::Dropped));
    let d1: jiff::civil::Date = "2026-10-31".parse().unwrap();
    let d2: jiff::civil::Date = "2026-11-01".parse().unwrap();
    assert_eq!(settle_daily(d1, d1, 500, 300), Ok(SettleTarget::ReservationWindow { delta: -200 }));
    assert_eq!(settle_daily(d1, d2, 300, 500), Ok(SettleTarget::CurrentWindow { add: 200 }));
    assert_eq!(settle_daily(d1, d2, 500, 300), Ok(SettleTarget::Dropped));
}
```

- [x] **Step 2: 运行确认失败**：`cargo test --profile release-fast --test test_suite domain::ratelimit` → FAIL。
- [x] **Step 3: 按上面的算法实现。**
- [x] **Step 4: 运行确认通过**：同上 → passed。
- [x] **Step 5: Commit**：`feat(domain): add sliding window rate limit algorithm and settlement rules`。

---

### Task 11: `domain::state`：ApiKey（含 block_reasons）、请求、Deployment 管理态、插件结果折算（§6.6）

**Files:**
- Create: `crates/domain/src/state/{mod.rs, api_key.rs, request.rs, deployment.rs, plugin.rs}`
- Test: `tests/test_suite/suite/domain/state_key.rs`

**Interfaces:**
- Produces:
  - `state::InvalidTransition { pub from: &'static str, pub event: &'static str }`（thiserror；全部状态机共用）
  - `state::api_key::{BlockReason { Admin, OwnerDisabled }, BlockReasons, ApiKeyState, ApiKeyEvent, transition}`
    - `BlockReasons`：非空集合，只能由 `BlockReasons::single(BlockReason)` 构造，`contains`、`iter`
    - `ApiKeyState { PendingClaim, Active, Rotating, Blocked(BlockReasons), Expired, Revoked }`，`can_authenticate(&self) -> bool`（仅 Active、Rotating）、`is_terminal(&self) -> bool`、`name(&self) -> &'static str`
    - `ApiKeyEvent { Claim, ClaimExpired, CancelClaim, Rotate, GraceElapsed, Revoke, Block(BlockReason), Unblock(BlockReason), Expire }`
    - `transition(from: &ApiKeyState, event: &ApiKeyEvent) -> Result<ApiKeyState, InvalidTransition>`
  - `state::request::{RequestState, RequestEvent, transition}`：状态 `Accepted, Admitted, Dispatched, Streaming, Completed, Rejected, Failed, ClientCancelled, AbortedByPlugin`；事件 `Admit, Dispatch, FirstContent, Complete, Reject, Fail, ClientCancel, PluginAbort`
  - `state::deployment::{AdminState { Enabled, Disabled }, AdminEvent { Enable, Disable }, transition}`
  - `state::plugin::{PluginOutcome { Continue, Modify, Reject { status: u16, message: String } }, FailureMode { FailOpen, FailClosed }, PluginFault { Error(String), Timeout }, fold(plugin_id: &str, result: Result<PluginOutcome, PluginFault>, mode: FailureMode) -> PluginOutcome}`

合法迁移表（其余组合一律 `Err(InvalidTransition)`）：

| 对象 | from | event | to |
|---|---|---|---|
| ApiKey | PendingClaim | Claim / ClaimExpired / CancelClaim | Active / Expired / Revoked |
| ApiKey | Active | Rotate / Revoke / Expire / Block(r) | Rotating / Revoked / Expired / Blocked({r}) |
| ApiKey | Rotating | GraceElapsed / Revoke | Expired / Revoked |
| ApiKey | Blocked(S) | Revoke / Expire | Revoked / Expired |
| ApiKey | Blocked(S) | Block(r) | Blocked(S ∪ {r})（r 已在 S 中时原样返回） |
| ApiKey | Blocked(S)，r ∈ S | Unblock(r) | S∖{r} 为空 → Active，否则 Blocked(S∖{r}) |
| Request | Accepted | Admit / Reject | Admitted / Rejected |
| Request | Admitted | Dispatch / Complete（缓存命中、mock） | Dispatched / Completed |
| Request | Dispatched | FirstContent / Complete | Streaming / Completed |
| Request | Streaming | Complete | Completed |
| Request | Accepted、Admitted、Dispatched、Streaming | Fail / ClientCancel / PluginAbort | Failed / ClientCancelled / AbortedByPlugin |
| Deployment 管理态 | Enabled / Disabled | Disable / Enable | Disabled / Enabled |

依据：§6.6 ApiKey 行与 `ApiKey.block_reasons` 行（"blocked 当且仅当集合非空；禁用 User 只加 owner_disabled；恢复只移除它；blocked 到期 → expired"）、§6.1 轮换与领取、§6.6 请求行（缓存命中在第 5b 步完成而不 dispatch，§4.2）。`fold`：`Ok(o)` 原样返回；`Err(_)` 在 `FailOpen` 下为 `Continue`，在 `FailClosed` 下为 `Reject { status: 503, message: format!("plugin {plugin_id} unavailable") }`（§6.6 `PluginOutcome` 行；503 与 §8.20.4 fail_closed 的状态码一致）。

- [x] **Step 1: 写失败测试（完整迁移表穷举）**

```rust
use litellm_domain::state::api_key::{transition, ApiKeyEvent as E, ApiKeyState as S, BlockReason as R, BlockReasons};
use litellm_domain::state::plugin::{fold, FailureMode, PluginFault, PluginOutcome};

fn blocked(rs: &[R]) -> S {
    let mut s = S::Blocked(BlockReasons::single(rs[0]));
    for r in &rs[1..] { s = transition(&s, &E::Block(*r)).unwrap(); }
    s
}

#[test]
fn api_key_transition_table_is_exhaustive() {
    let states = vec![S::PendingClaim, S::Active, S::Rotating, blocked(&[R::Admin]), blocked(&[R::OwnerDisabled]),
                      blocked(&[R::Admin, R::OwnerDisabled]), S::Expired, S::Revoked];
    let events = vec![E::Claim, E::ClaimExpired, E::CancelClaim, E::Rotate, E::GraceElapsed, E::Revoke,
                      E::Block(R::Admin), E::Block(R::OwnerDisabled), E::Unblock(R::Admin), E::Unblock(R::OwnerDisabled), E::Expire];
    let expected = |s: &S, e: &E| -> Option<S> { match (s, e) {
        (S::PendingClaim, E::Claim) => Some(S::Active),
        (S::PendingClaim, E::ClaimExpired) => Some(S::Expired),
        (S::PendingClaim, E::CancelClaim) => Some(S::Revoked),
        (S::Active, E::Rotate) => Some(S::Rotating),
        (S::Active | S::Rotating | S::Blocked(_), E::Revoke) => Some(S::Revoked),
        (S::Active | S::Blocked(_), E::Expire) => Some(S::Expired),
        (S::Rotating, E::GraceElapsed) => Some(S::Expired),
        (S::Active, E::Block(r)) => Some(blocked(&[*r])),
        (S::Blocked(rs), E::Block(r)) => { let mut v: Vec<R> = rs.iter().copied().collect(); if !v.contains(r) { v.push(*r); } Some(blocked(&v)) }
        (S::Blocked(rs), E::Unblock(r)) if rs.contains(*r) => {
            let rest: Vec<R> = rs.iter().copied().filter(|x| x != r).collect();
            Some(if rest.is_empty() { S::Active } else { blocked(&rest) }) }
        _ => None,
    }};
    for s in &states { for e in &events {
        match expected(s, e) {
            Some(to) => assert_eq!(transition(s, e).unwrap(), to, "{s:?} + {e:?}"),
            None => assert!(transition(s, e).is_err(), "{s:?} + {e:?} must be invalid"),
        }
    }}
}

#[test]
fn only_active_and_rotating_keys_authenticate() {
    assert!(S::Active.can_authenticate() && S::Rotating.can_authenticate());
    for s in [S::PendingClaim, blocked(&[R::Admin]), S::Expired, S::Revoked] { assert!(!s.can_authenticate()); }
}

#[test]
fn restoring_user_keeps_admin_block() {
    let s = blocked(&[R::Admin, R::OwnerDisabled]);
    assert_eq!(transition(&s, &E::Unblock(R::OwnerDisabled)).unwrap(), blocked(&[R::Admin]));
}

#[test]
fn request_state_table_is_exhaustive() { /* 同上穷举模式，期望表按上文 Request 行 */ }

#[test]
fn plugin_faults_fold_by_failure_mode() {
    assert_eq!(fold("pii", Err(PluginFault::Timeout), FailureMode::FailOpen), PluginOutcome::Continue);
    assert_eq!(fold("pii", Err(PluginFault::Error("boom".into())), FailureMode::FailClosed),
               PluginOutcome::Reject { status: 503, message: "plugin pii unavailable".into() });
    assert_eq!(fold("pii", Ok(PluginOutcome::Modify), FailureMode::FailClosed), PluginOutcome::Modify);
}
```

`request_state_table_is_exhaustive` 与 Deployment 管理态测试按同一"状态 × 事件穷举 + 期望表"模式写出（期望表即上文迁移表的对应行）。

- [x] **Step 2: 运行确认失败**：`cargo test --profile release-fast --test test_suite domain::state_key` → FAIL。
- [x] **Step 3: 实现四个模块。**
- [x] **Step 4: 运行确认通过**：同上 → passed。
- [x] **Step 5: Commit**：`feat(domain): add api key, request, deployment and plugin state machines`。

---

### Task 12: `domain::state`：会话/回合、异步作业、托管资源与绑定、Response、MCP 会话、授权状态（§6.6、§8.17.10、§8.18.5–§8.18.7）

**Files:**
- Create: `crates/domain/src/state/{session.rs, async_job.rs, managed_resource.rs, response.rs, mcp_session.rs, license.rs}`
- Test: `tests/test_suite/suite/domain/state_lifecycle.rs`

**Interfaces:**
- Produces（每个模块都有 `transition(from, event) -> Result<_, InvalidTransition>`，表外组合为 `Err`）：
  - `state::session::{SessionState { Connecting, Open, Closing, Closed }, SessionEvent { Established, ConnectFailed, CloseRequested, UpstreamClosedAndSettled }}`：Connecting–Established→Open、–ConnectFailed→Closed；Open–CloseRequested→Closing；Closing–UpstreamClosedAndSettled→Closed（§6.6 RealtimeSession 行）
  - `state::session::{TurnState { Armed, Active, Settling, Settled }, TurnEvent { ResponseCreated, TranscriptionStarted, ResponseDone, TranscriptionDone, WindowExpired, SessionClosed, SettlementCommitted }}`：Armed–ResponseCreated/TranscriptionStarted→Active；Armed/Active–ResponseDone/TranscriptionDone/WindowExpired/SessionClosed→Settling；Settling–SettlementCommitted→Settled（§6.6 SessionTurn 行）
  - `state::async_job::{AsyncJobState { Submitting, Running, Cancelling, Finalizing, Finished, FailedToSubmit, TimedOut, Lost }, AsyncJobEvent { ProviderAccepted, SubmitFailed, PollRunning, CancelRequested { provider_terminal: bool }, PollTerminal, FinalizeOk, FinalizeFailed, DeadlinePassed, PollNotFound, EvidenceSubmitted }}`：迁移逐条取 §8.18.6.2 状态图，另加 Cancelling–CancelRequested{_}→Cancelling（§8.18.6.5"幂等"）、TimedOut/Lost–EvidenceSubmitted→Finished（§6.6）
  - `state::managed_resource::{ResourceState { Creating, Active, Deleting, Deleted, Orphaned }, ResourceEvent { BindingsSatisfied, BindingsInsufficient, CreatingTimedOut, Delete, Expired, TeamDeleted, AllBindingsGone, RetriesExhausted, ReconcileDeleted, AdminAbandon }}`（§8.18.7.2；CreatingTimedOut 对应补偿任务"creating 超过 1 小时"）
  - `state::managed_resource::{BindingState { Creating, Active, Deleting, Deleted, Failed }, BindingEvent { Created, CreateFailed, Delete, DeleteSucceeded, DeleteFailed }}`：Creating→Active/Failed；Active–Delete→Deleting；Deleting–DeleteSucceeded→Deleted（含 provider 404）；Deleting–DeleteFailed→Deleting（§6.6 Binding 行）
  - `state::managed_resource::MinBindings { All, Any }`、`bindings_satisfied(active: usize, placement: usize, min: MinBindings) -> bool`、`binding_retries_exhausted(attempts: u32, first_attempt_at: jiff::Timestamp, now: jiff::Timestamp) -> bool`（`attempts ≥ 24` 或 `now − first ≥ 7 天`，§8.18.7.2）；`bindings_satisfied` 的 `All` 规则为 `placement > 0 && active >= placement`（空 placement 永不满足，fail closed；实现期裁定）
  - `state::response::{ResponseState { Queued, InProgress, Completed, Failed, Incomplete, Cancelled, Deleted, Expired }, ResponseEvent { FirstContent, Complete, Fail, MarkIncomplete, Cancel, ExecutorLost, Delete, Expire }}`；`can_continue_from(&self) -> bool`（仅 Completed）、`is_readable(&self) -> bool`（Completed/Failed/Incomplete/Cancelled）。迁移：Queued–FirstContent→InProgress、–Cancel→Cancelled、–Fail/ExecutorLost→Failed；InProgress–Complete/Fail/MarkIncomplete/Cancel/ExecutorLost→Completed/Failed/Incomplete/Cancelled/Failed；四个生成终态–Delete/Expire→Deleted/Expired（§6.6 Response 行）
  - `state::mcp_session::{McpSessionState { Active, Terminated }, McpSessionEvent { Terminate }}`
  - `state::license::{LicenseState { Community, Pending, Valid, Expiring, Grace, OverLimitGrace, Lapsed }, LicenseFacts { pub not_before: Timestamp, pub expires_at: Timestamp, pub grace_days: u32, pub over_limit_since: Option<Timestamp>, pub srl_pending: bool }, LicenseInvalidity { Revoked, SignatureInvalid, InstallIdMismatch }, LicenseInput { Absent, Invalid(LicenseInvalidity), Present(LicenseFacts) }, evaluate_state(input: &LicenseInput, t_eval: Timestamp) -> LicenseState}`；`LicenseState::controlled_features_available(&self) -> bool`（Valid、Expiring、Grace、OverLimitGrace）

授权状态求值（§8.17.10 状态图；授权是时间驱动的，因此用求值函数而不是事件迁移）：

```text
Absent | Invalid(_)                       → Community（吊销/验签失败/install_id 不符，无宽限）
t < not_before 或 srl_pending             → Pending
E = t ≥ expires_at + grace_days → Lapsed；t ≥ expires_at → Grace；t ≥ expires_at − 30d → Expiring；否则 Valid
E ∈ {Valid, Expiring} 且 over_limit_since = s：t ≥ s + 30d → Lapsed，否则 OverLimitGrace
否则 E
```

- [x] **Step 1: 写失败测试**：每个对象一个"状态 × 事件穷举 + 期望表"测试（模式同 Task 11），另加：

```rust
use litellm_domain::state::license::*;
use litellm_domain::state::managed_resource::*;

fn ts(s: &str) -> jiff::Timestamp { s.parse().unwrap() }

#[rstest::rstest]
#[case("2027-10-01T00:00:00Z", LicenseState::Valid)]
#[case("2027-10-02T00:00:00Z", LicenseState::Expiring)]      // expires_at − 30 天，含边界
#[case("2027-11-01T00:00:00Z", LicenseState::Grace)]         // 到期
#[case("2027-11-15T00:00:00Z", LicenseState::Lapsed)]        // 宽限 14 天结束
fn license_states_follow_section_8_17_10(#[case] t: &str, #[case] want: LicenseState) {
    let f = LicenseFacts { not_before: ts("2026-11-01T00:00:00Z"), expires_at: ts("2027-11-01T00:00:00Z"),
                           grace_days: 14, over_limit_since: None, srl_pending: false };
    assert_eq!(evaluate_state(&LicenseInput::Present(f), ts(t)), want);
}

#[test]
fn revocation_goes_straight_to_community_and_over_limit_has_30_days() {
    assert_eq!(evaluate_state(&LicenseInput::Invalid(LicenseInvalidity::Revoked), ts("2027-01-01T00:00:00Z")), LicenseState::Community);
    let f = LicenseFacts { not_before: ts("2026-11-01T00:00:00Z"), expires_at: ts("2027-11-01T00:00:00Z"), grace_days: 14,
                           over_limit_since: Some(ts("2027-01-01T00:00:00Z")), srl_pending: false };
    assert_eq!(evaluate_state(&LicenseInput::Present(f.clone()), ts("2027-01-30T23:59:59Z")), LicenseState::OverLimitGrace);
    assert_eq!(evaluate_state(&LicenseInput::Present(f), ts("2027-01-31T00:00:00Z")), LicenseState::Lapsed);
    assert!(!LicenseState::Lapsed.controlled_features_available());
    assert!(LicenseState::Grace.controlled_features_available());
}

#[test]
fn binding_retry_limit_is_24_attempts_or_7_days() {
    let t0 = ts("2026-11-01T00:00:00Z");
    assert!(!binding_retries_exhausted(23, t0, ts("2026-11-07T23:59:59Z")));
    assert!(binding_retries_exhausted(24, t0, ts("2026-11-02T00:00:00Z")));
    assert!(binding_retries_exhausted(1, t0, ts("2026-11-08T00:00:00Z")));
    assert!(bindings_satisfied(1, 3, MinBindings::Any));
    assert!(!bindings_satisfied(2, 3, MinBindings::All));
    assert!(!bindings_satisfied(0, 0, MinBindings::All));
}
```

- [x] **Step 2: 运行确认失败**：`cargo test --profile release-fast --test test_suite domain::state_lifecycle` → FAIL。
- [x] **Step 3: 实现六个模块。**
- [x] **Step 4: 运行确认通过**：同上 → passed。
- [x] **Step 5: Commit**：`feat(domain): add session, async job, managed resource, response, mcp session and license state machines`。

---

### Task 13: `domain::billing`：operation 迁移表、fencing、结算依据矩阵（§8.7、§8.7.1、§8.18.1）

**Files:**
- Create: `crates/domain/src/billing/{mod.rs, operation.rs, settlement.rs, roles.rs}`
- Test: `tests/test_suite/suite/domain/billing.rs`

**Interfaces:**
- Consumes: `state::InvalidTransition`
- Produces:
  - `billing::BillingOpState { Reserved, Dispatched, AsyncPending, Uncertain, Settled, Cancelled }`
  - `billing::SettlementBasis { Authoritative, ProvenZero, ContractEstimated, PartialEvidence, Unknown }`
  - `billing::SettlementContract { Metered, PriceContract }`（`PriceContract` = MCP 有价格工具调用，§8.10.16）
  - `billing::BillingEvent { Admit, Accrue { basis: SettlementBasis }, Dispatch, Rebound, CacheHitSettle, AbortBeforeDispatch, LeaseExpired, Settle { basis: SettlementBasis }, SettleNotInvoked, AsyncJobAccepted, AsyncCancelRequested, AsyncJobFinished { basis: SettlementBasis }, AsyncJobTimeout, AsyncJobLost, SubmitEvidence { basis: SettlementBasis }, Resolve, ResolveNotExecuted }`
  - `billing::ReservationEffect { Reserve, Increase, Keep, ConvertToSettled, Release }`
  - `billing::BillingStep { pub to: BillingOpState, pub effect: ReservationEffect, pub basis: Option<SettlementBasis> }`
  - `billing::BillingOutcome { Applied(BillingStep), AlreadyFinal(BillingOpState) }`
  - `billing::transition(from: Option<BillingOpState>, event: &BillingEvent, contract: SettlementContract) -> Result<BillingOutcome, InvalidTransition>`
  - `billing::Fencing { None, LeaseGeneration, PollGeneration, EvidenceOnly }`、`billing::fencing(from: Option<BillingOpState>, event: &BillingEvent) -> Fencing`
  - `billing::CallEnd { CompletedWithUsage, CompletedEstimated, ErrorBeforeCommit { no_charge_declared: bool }, NotInvoked, Partial { reason: PartialReason }, NoEvidence }`、`billing::PartialReason { ClientCancelled, StreamInterrupted, PluginAborted }`
  - `billing::classify(end: &CallEnd) -> SettlementBasis`
  - `billing::SafetyFactor`：`new(Decimal) -> Result<SafetyFactor, BillingRuleError>`（< 1 → `BillingRuleError::SafetyFactorBelowOne`）、`DEFAULT`（1.2）
  - `billing::PartialEvidence { pub observed_input: Option<u64>, pub forwarded_output: u64, pub safety_factor: SafetyFactor, pub reason: PartialReason }`、`billing::PartialTokens { pub input: u64, pub output: u64 }`、`billing::partial_billable_tokens(e: &PartialEvidence) -> Result<PartialTokens, BillingRuleError>`（`BillingRuleError::TokenOverflow`：Decimal 乘法溢出或向上取整后超出 u64；实现期裁定，禁止饱和）
  - `billing::roles::{Slot(pub u16), OperationRole { Primary, Attached(AttachedRole), StorageAccrual }, AttachedRole { GuardrailPre, GuardrailDuring, GuardrailPost, GuardrailLogging, RouterClassifier, RouterEmbedding, CacheEmbedding, ToolFilterEmbedding, Compaction, RagEmbedding, RagRerank, RagVectorSearch }, ChargePolicy { Billable, MeteredOnly }, UsageOrigin { User, RouterClassifier, RouterEmbedding, Compaction, ShadowEval, Judge, Harness, RagSubcall, Estimator, Probe, System }, CredentialSource { Deployment, Request }}`；`Slot::PRIMARY = Slot(0)`；`ChargePolicy::counts_toward_budget(&self) -> bool`（仅 Billable，§8.7.1）；`UsageOrigin::counts_as_request(&self) -> bool`（仅 User，§6.4）

迁移表（`from = None` 表示 operation 尚不存在；Settled、Cancelled 上的任何事件返回 `AlreadyFinal`；其余组合 `Err`）：

| from | event | contract | to | effect | basis |
|---|---|---|---|---|---|
| None | Admit | 任意 | Reserved | Reserve | — |
| None | Accrue{ContractEstimated} | 任意 | Settled | ConvertToSettled | ContractEstimated |
| Reserved | Dispatch | 任意 | Dispatched | Keep | — |
| Reserved / Dispatched | Rebound | 任意 | 不变 | Increase | — |
| Reserved | CacheHitSettle | 任意 | Settled | ConvertToSettled | ProvenZero |
| Reserved | AbortBeforeDispatch / LeaseExpired | 任意 | Cancelled | Release | — |
| Dispatched | Settle{b}，b ∈ {Authoritative, ProvenZero, ContractEstimated, PartialEvidence} | Metered（PriceContract 仅 b = Authoritative，其余 Err；§8.10.16，实现期裁定） | Settled | ConvertToSettled | b |
| Dispatched | SettleNotInvoked | Metered（PriceContract → Err：有价格工具调用不是附属 operation 或 realtime 回合窗口；实现期裁定） | Settled | ConvertToSettled | ProvenZero |
| Dispatched | Settle{Unknown} / LeaseExpired | Metered | Uncertain | Keep | — |
| Dispatched | Settle{Unknown} / LeaseExpired | PriceContract | Settled | ConvertToSettled | Authoritative |
| Dispatched | AsyncJobAccepted | Metered（PriceContract → Err：有价格工具调用不进入 async_pending/uncertain；实现期裁定） | AsyncPending | Keep | — |
| AsyncPending | AsyncCancelRequested | 任意 | AsyncPending | Keep | — |
| AsyncPending | AsyncJobFinished{b}，b ∈ {Authoritative, ProvenZero, PartialEvidence} | 任意 | Settled | ConvertToSettled | b |
| AsyncPending | AsyncJobTimeout / AsyncJobLost | 任意 | Uncertain | Keep | — |
| Uncertain | SubmitEvidence{b}，b ∈ {Authoritative, PartialEvidence} | 任意 | Settled | ConvertToSettled | b |
| Uncertain | Resolve | 任意 | Settled | ConvertToSettled | —（核对依据写 `billing_resolutions`） |
| Uncertain | ResolveNotExecuted | 任意 | Cancelled | Release | — |

计划层面的两处取值决定（设计未写明，按语义选择，Task 21 Review 时复核）：缓存命中与 mock 的零费用结算记 `ProvenZero`（"settled 0"，§8.7.1 ProvenZero 的结算方式）；`partial_billable_tokens` 只对"已转发 output"乘 `safety_factor` 并向上取整，已观测 input 是上游报告值不乘系数（§8.7.1 PartialEvidence 行"已观测 input + 已转发 output token 数 × safety_factor"，§8.18.5.4 写法相同；向上取整与 §15"safety_factor ≥ 1 偏向多计"一致）。

fencing：`from = None` → `None`；`SubmitEvidence` → `EvidenceOnly`；`from = AsyncPending` → `PollGeneration`；其余 → `LeaseGeneration`（§8.7.1"所有写入校验 lease generation，submit_evidence 除外；async_pending 的写入校验 poll_generation"）。

`classify`：CompletedWithUsage → Authoritative；CompletedEstimated → ContractEstimated；ErrorBeforeCommit{true} → ProvenZero；ErrorBeforeCommit{false} → Unknown（契约未声明不计费时不能证明为零）；NotInvoked → ProvenZero；Partial{_} → PartialEvidence；NoEvidence → Unknown。

- [x] **Step 1: 写失败测试**

```rust
use litellm_domain::billing::*;
use BillingEvent as E; use BillingOpState as S; use SettlementBasis as B;

#[test]
fn billing_transition_table_is_exhaustive() {
    // 对 from ∈ {None, 6 个状态} × 全部事件（带 basis 的事件对 5 个 basis 各取一次）× 两种 contract 穷举，
    // 期望值由上文迁移表逐行给出；表外组合断言 Err，Settled/Cancelled 断言 AlreadyFinal。
}

#[test]
fn section_11_settlement_matrix_cases() {
    // 提交点前 429/529（契约声明不计费）→ ProvenZero
    assert_eq!(classify(&CallEnd::ErrorBeforeCommit { no_charge_declared: true }), B::ProvenZero);
    // Claude Code 取消流 → PartialEvidence
    assert_eq!(classify(&CallEnd::Partial { reason: PartialReason::ClientCancelled }), B::PartialEvidence);
    // estimated 上游正常结束 → ContractEstimated
    assert_eq!(classify(&CallEnd::CompletedEstimated), B::ContractEstimated);
    // dispatched 后 kill -9 → Unknown → uncertain，且只有这一种保留预占
    assert_eq!(classify(&CallEnd::NoEvidence), B::Unknown);
    let step = transition(Some(S::Dispatched), &E::Settle { basis: B::Unknown }, SettlementContract::Metered).unwrap();
    assert_eq!(step, BillingOutcome::Applied(BillingStep { to: S::Uncertain, effect: ReservationEffect::Keep, basis: None }));
}

#[test]
fn priced_mcp_tool_never_becomes_uncertain() {
    let s = transition(Some(S::Dispatched), &E::LeaseExpired, SettlementContract::PriceContract).unwrap();
    assert_eq!(s, BillingOutcome::Applied(BillingStep { to: S::Settled, effect: ReservationEffect::ConvertToSettled, basis: Some(B::Authoritative) }));
}

#[test]
fn terminal_states_return_existing_result() {
    assert_eq!(transition(Some(S::Settled), &E::Settle { basis: B::Authoritative }, SettlementContract::Metered).unwrap(), BillingOutcome::AlreadyFinal(S::Settled));
    assert_eq!(transition(Some(S::Cancelled), &E::Dispatch, SettlementContract::Metered).unwrap(), BillingOutcome::AlreadyFinal(S::Cancelled));
}

#[test]
fn fencing_rules() {
    assert_eq!(fencing(Some(S::Uncertain), &E::SubmitEvidence { basis: B::Authoritative }), Fencing::EvidenceOnly);
    assert_eq!(fencing(Some(S::AsyncPending), &E::AsyncJobTimeout), Fencing::PollGeneration);
    assert_eq!(fencing(Some(S::Dispatched), &E::Settle { basis: B::Authoritative }), Fencing::LeaseGeneration);
    assert_eq!(fencing(None, &E::Admit), Fencing::None);
}

#[test]
fn partial_evidence_applies_safety_factor_to_forwarded_output() {
    let e = PartialEvidence { observed_input: Some(1_840), forwarded_output: 412, safety_factor: SafetyFactor::DEFAULT, reason: PartialReason::ClientCancelled };
    assert_eq!(partial_billable_tokens(&e), PartialTokens { input: 1_840, output: 495 }); // ceil(412 × 1.2 = 494.4)
    assert!(SafetyFactor::new(rust_decimal::Decimal::new(99, 2)).is_err());
}

#[test]
fn metered_only_and_origin_rules() {
    assert!(ChargePolicy::Billable.counts_toward_budget());
    assert!(!ChargePolicy::MeteredOnly.counts_toward_budget());
    assert!(UsageOrigin::User.counts_as_request());
    assert!(!UsageOrigin::Probe.counts_as_request());
}
```

`billing_transition_table_is_exhaustive` 的期望函数逐行写出上表（与 Task 11 的穷举模式相同），是本任务的主测试。

- [x] **Step 2: 运行确认失败**：`cargo test --profile release-fast --test test_suite domain::billing` → FAIL。
- [x] **Step 3: 实现四个模块。**
- [x] **Step 4: 运行确认通过**：同上 → passed。
- [x] **Step 5: Commit**：`feat(domain): add billing operation transitions and settlement basis matrix`。

---

### Task 14: `domain::usage`：Usage 模型与 provider 归一化表（§6.4）

**Files:**
- Create: `crates/domain/src/usage/{mod.rs, detail.rs, normalize.rs}`
- Create: `tests/test_suite/fixtures/usage/*.json`（12 个，内容见下）
- Test: `tests/test_suite/suite/domain/usage.rs`

**Interfaces:**
- Consumes: `money::Quantity`、ids、`resource::TargetRef`
- Produces:
  - `usage::Usage`（字段与 §6.4 一致，全部 `pub`，`Default`）：`input_uncached, cache_read, cache_write_5m, cache_write_1h, cache_write_12h, output_text, output_reasoning, audio_in, audio_out, image_in, image_out, video_in, cache_read_audio, cache_read_image, citation: u64`、`server_tool_calls: BTreeMap<ServerToolKind, u64>`、`requests: u64`、`service: BTreeMap<ServiceUnit, Quantity>`、`service_tier: ServiceTier`、`region_class: Option<RegionClass>`、`usage_source: UsageSource`；方法 `prompt_total(&self) -> u64`（input_uncached + cache_read + cache_write_5m/1h/12h + audio_in + image_in + video_in + cache_read_audio + cache_read_image，checked，溢出返回 `UsageError::Overflow`，用于 `_above_Nk_tokens` 分档）
  - `usage::ServiceTier { Standard, Batch, Flex, Priority, Ultrafast, Balanced, Decisions }`（`Default = Standard`）、`usage::RegionClass { Eu, Us, Regional }`、`usage::UsageSource { Upstream, Estimated }`
  - `usage::SearchTier { Low, Medium, High }`、`usage::ServerToolKind { WebSearch { tier: SearchTier }, GoogleMaps }`
  - `usage::{ImageSize(Box<str>), ImageQuality(Box<str>), VideoResolution(Box<str>), GuardrailUnitName(Box<str>)}`（来源 `REF/litellm-rust/crates/cost/src/price/meter.rs:89-166` 的 newtype 形态）、`usage::StorageKind { VectorStore, FileSearch, Container }`
  - `usage::ServiceUnit`：§6.4 代码块中的全部变体，`SearchQueries { tier: Option<SearchTier> }`
  - `usage::detail::{EndpointFamily, UsageDetail}`：`EndpointFamily` 变体取 §8.18.1 形态表中的端点族：`Chat, Messages, Responses, TextCompletion, Embeddings, Images, Audio, Moderations, Rerank, Ocr, Search, VectorStoreSearch, GenerateContent, Interactions, RagQuery, RagIngest, Passthrough, Containers, Realtime, WsResponses, Files, VectorStores, VectorStoreFiles, Assistants, Threads, Evals, Skills, Batches, FineTuning, Video, EvalRuns, AssistantRuns`；`UsageDetail { Llm { requested_group: ModelGroupId, served_group: ModelGroupId, deployment: DeploymentId, provider: String, usage: Usage, cache_hit: bool }, Service { family: EndpointFamily, target: TargetRef, deployment: Option<DeploymentId>, provider: String, usage: Usage }, Tool { mcp_server: McpServerId, tool: McpToolId, calls: u32 }, Storage { resource: ContainerId, day: jiff::civil::Date, usage: Usage } }`（Storage 的资源 id 在 P4 换成托管资源 id 类型时同步修改）
  - `usage::normalize::{AnthropicUsage, OpenAiChatUsage, OpenAiResponsesUsage, GeminiUsageMetadata, BedrockConverseUsage, DeepSeekUsage, CohereBilledUnits, CacheWriteTtl { FiveMinutes, OneHour }, UsageError}`：均 `#[derive(Deserialize)]`，字段名与 provider 线格式一致（Gemini、Bedrock 用 `#[serde(rename_all = "camelCase")]`，缺省数值字段 `#[serde(default)]`）；每个类型 `normalize(&self) -> Result<Usage, UsageError>`，Bedrock 为 `normalize(&self, ttl: CacheWriteTtl)`
  - `usage::normalize::UsageError { CachedExceedsPrompt { prompt: u64, cached: u64 }, ReasoningExceedsCompletion { completion: u64, reasoning: u64 }, HitMissMismatch { prompt: u64, hit: u64, miss: u64 }, Overflow, UnknownServiceTier(String), CacheWriteMismatch { total: u64, five_m: u64, one_h: u64 }, MissingField(&'static str) }`（非 `Copy`）
  - 实现期裁定（Task 14 review，fail closed，防少计费）：核心计数缺失 = 未报告而非 0 → `MissingField`（OpenAI chat prompt/completion_tokens、Responses input/output_tokens、Anthropic input/output_tokens、DeepSeek prompt/completion_tokens、Gemini promptTokenCount、Cohere input_tokens；Gemini `candidatesTokenCount` 为 0 时被省略，缺省 0）；service_tier 缺省 Standard、已知字符串映射、未知字符串 → `UnknownServiceTier`（Anthropic 与 Gemini `serviceTier` 同规则）；Anthropic `cache_creation` 明细与 `cache_creation_input_tokens` 同时存在而 5m+1h ≠ 总数 → `CacheWriteMismatch`；明细与缓存字段的缺失仍计 0。

映射（§6.4 表逐行；Bedrock Invoke 与 Vertex 上的 Claude 复用 `AnthropicUsage`）：
- Anthropic：`input_uncached = input_tokens`、`cache_read = cache_read_input_tokens`、`cache_write_5m/1h = cache_creation.ephemeral_5m/1h_input_tokens`；没有 `cache_creation` 明细而有 `cache_creation_input_tokens` 时全部计入 `cache_write_5m`；`output_text = output_tokens`；`service_tier` 字符串 `"priority"`/`"batch"`/`"flex"` 映射到同名档，缺省 Standard。
- OpenAI chat：`input_uncached = prompt − cached`、`cache_read = cached`、`output_reasoning = reasoning`、`output_text = completion − reasoning`。
- OpenAI Responses：同上，字段为 `input_tokens`/`input_tokens_details.cached_tokens`/`output_tokens`/`output_tokens_details.reasoning_tokens`。
- Gemini：`input_uncached = promptTokenCount − cachedContentTokenCount`、`cache_read = cachedContentTokenCount`、`output_text = candidatesTokenCount`、`output_reasoning = thoughtsTokenCount`。
- Bedrock Converse：`input_uncached = inputTokens`、`cache_read = cacheReadInputTokens`、`cacheWriteInputTokens` 按请求 `cachePoint` 的 TTL 计入 5m 或 1h（缺省 5m）、`output_text = outputTokens`。
- DeepSeek：要求 `hit + miss = prompt_tokens`，`cache_read = hit`、`input_uncached = miss`；output 规则同 OpenAI chat。
- Cohere v2：只读 `meta.billed_units`：`input_uncached = input_tokens`、`output_text = output_tokens`。
- 全部：`requests = 1`、`usage_source = Upstream`；减法一律 `checked_sub`，不够减返回对应 `UsageError`。

Fixtures（每个文件形如 `{"_source": "<REF 相对路径>:<行号>", "usage": {...}}`；`usage` 原样复制源文件该行区间的 usage 对象）：

| 文件 | `_source` | 期望 `Usage`（未列字段为 0） |
|---|---|---|
| `anthropic_cache_write_5m.json` | `tests/integration/cost_calculation/cases/anthropic.py:160-165` | input_uncached 512、cache_write_5m 9216、output_text 350 |
| `anthropic_cache_write_1h.json` | `…/anthropic.py:212-217` | input_uncached 512、cache_write_5m 2048、cache_write_1h 7168、output_text 350 |
| `anthropic_cache_read.json` | `…/anthropic.py:108` | input_uncached 640、cache_read 12288、output_text 380 |
| `anthropic_priority.json` | `…/anthropic.py:263` | input_uncached 1840、output_text 412、service_tier Priority |
| `openai_chat_reasoning.json` | `…/openai.py:2439-2444` | input_uncached 1240、output_text 560、output_reasoning 3480 |
| `openai_responses_cached.json` | `…/openai.py:389-394` | input_uncached 640、cache_read 12288、output_text 380 |
| `gemini_cached.json` | `…/gemini.py:189-196`（usageMetadata） | input_uncached 640、cache_read 12288、output_text 380 |
| `gemini_thoughts.json` | `…/gemini.py:435-442` | input_uncached 1240、output_text 560、output_reasoning 3480 |
| `bedrock_converse_cache_read.json` | `…/bedrock_converse.py:102` | input_uncached 640、cache_read 12288、output_text 380 |
| `bedrock_converse_cache_write.json` | `…/bedrock_converse.py:151-157` | input_uncached 512、cache_write_5m 9216、output_text 350 |
| `deepseek_cache_hit.json` | `…/misc.py:575-582` | input_uncached 640、cache_read 1200、output_text 412 |
| `cohere_embed_billed_units.json` | `…/misc.py:178`（`meta.billed_units`） | input_uncached 11 |

（共 12 个文件；这些是官方 cost parity golden 用例：provider 线格式 usage，期望金额由 Python 实现验证。仓库中没有入库的 live 录制，live 录制在 P3/P5 的录制里程碑后追加到同一测试。）

- [x] **Step 1: 写失败测试**

```rust
use litellm_domain::usage::{Usage, ServiceTier};
use litellm_domain::usage::normalize::*;

fn load<T: serde::de::DeserializeOwned>(name: &str) -> T {
    let v = litellm_test_suite::read_json(&litellm_test_suite::fixture_path(&format!("usage/{name}"))).unwrap();
    assert!(v["_source"].as_str().unwrap().starts_with("tests/integration/cost_calculation/cases/"));
    serde_json::from_value(v["usage"].clone()).unwrap()
}
fn u(f: impl FnOnce(&mut Usage)) -> Usage { let mut x = Usage { requests: 1, ..Default::default() }; f(&mut x); x }

#[test]
fn anthropic_rows() {
    assert_eq!(load::<AnthropicUsage>("anthropic_cache_write_1h.json").normalize().unwrap(),
               u(|x| { x.input_uncached = 512; x.cache_write_5m = 2048; x.cache_write_1h = 7168; x.output_text = 350; }));
    assert_eq!(load::<AnthropicUsage>("anthropic_priority.json").normalize().unwrap(),
               u(|x| { x.input_uncached = 1840; x.output_text = 412; x.service_tier = ServiceTier::Priority; }));
    // …anthropic_cache_write_5m、anthropic_cache_read 按上表
}

#[test]
fn openai_subtracts_cached_and_reasoning() {
    assert_eq!(load::<OpenAiChatUsage>("openai_chat_reasoning.json").normalize().unwrap(),
               u(|x| { x.input_uncached = 1240; x.output_text = 560; x.output_reasoning = 3480; }));
    assert_eq!(load::<OpenAiResponsesUsage>("openai_responses_cached.json").normalize().unwrap(),
               u(|x| { x.input_uncached = 640; x.cache_read = 12288; x.output_text = 380; }));
}

#[test]
fn gemini_bedrock_deepseek_cohere_rows() {
    assert_eq!(load::<GeminiUsageMetadata>("gemini_thoughts.json").normalize().unwrap(),
               u(|x| { x.input_uncached = 1240; x.output_text = 560; x.output_reasoning = 3480; }));
    assert_eq!(load::<BedrockConverseUsage>("bedrock_converse_cache_write.json").normalize(CacheWriteTtl::FiveMinutes).unwrap(),
               u(|x| { x.input_uncached = 512; x.cache_write_5m = 9216; x.output_text = 350; }));
    assert_eq!(load::<DeepSeekUsage>("deepseek_cache_hit.json").normalize().unwrap(),
               u(|x| { x.input_uncached = 640; x.cache_read = 1200; x.output_text = 412; }));
    assert_eq!(load::<CohereBilledUnits>("cohere_embed_billed_units.json").normalize().unwrap(),
               u(|x| { x.input_uncached = 11; }));
    // …gemini_cached、bedrock_converse_cache_read 按上表
}

#[test]
fn bedrock_cache_write_follows_request_ttl() {
    let b = load::<BedrockConverseUsage>("bedrock_converse_cache_write.json");
    assert_eq!(b.normalize(CacheWriteTtl::OneHour).unwrap().cache_write_1h, 9216);
}

#[test]
fn inconsistent_reports_are_errors() {
    // §6.4 减法规则的边界（规则输入，非 provider 载荷）
    let bad: OpenAiChatUsage = serde_json::from_value(serde_json::json!(
        {"prompt_tokens": 10, "completion_tokens": 5, "prompt_tokens_details": {"cached_tokens": 11}})).unwrap();
    assert_eq!(bad.normalize(), Err(UsageError::CachedExceedsPrompt { prompt: 10, cached: 11 }));
    let ds: DeepSeekUsage = serde_json::from_value(serde_json::json!(
        {"prompt_tokens": 1840, "completion_tokens": 1, "prompt_cache_hit_tokens": 1200, "prompt_cache_miss_tokens": 600})).unwrap();
    assert_eq!(ds.normalize(), Err(UsageError::HitMissMismatch { prompt: 1840, hit: 1200, miss: 600 }));
    let r: OpenAiChatUsage = serde_json::from_value(serde_json::json!(
        {"prompt_tokens": 1, "completion_tokens": 5, "completion_tokens_details": {"reasoning_tokens": 6}})).unwrap();
    assert_eq!(r.normalize(), Err(UsageError::ReasoningExceedsCompletion { completion: 5, reasoning: 6 }));
}
```

- [x] **Step 2: 写入 12 个 fixture 并运行确认失败**：`cargo test --profile release-fast --test test_suite domain::usage` → FAIL（unresolved import）。
- [x] **Step 3: 实现三个模块。**
- [x] **Step 4: 运行确认通过**：同上 → passed。
- [x] **Step 5: Commit**：`feat(domain): add usage model and provider usage normalization tables`（正文列出 fixture 来源）。

---

### Task 15: `domain::cost`：计量、价格键与目录条目降级（§6.4 目录字段映射、§8.8）

**Files:**
- Create: `crates/domain/src/cost/{mod.rs, meter.rs, key.rs, lower.rs}`；`price.rs`、`schedule.rs` 在本任务只建数据类型（Task 16 实现查询逻辑）
- Test: `tests/test_suite/suite/domain/cost_lower.rs`

**Interfaces:**
- Consumes: `usage::{SearchTier, ImageSize, VideoResolution, GuardrailUnitName}`、`money::UnitPrice`
- Produces:
  - `cost::meter::{Meter, TokenKind, InputUnit, OutputUnit, CacheReadMode, CacheTtl, Feature}`：移植 `REF/litellm-rust/crates/cost/src/price/meter.rs:1-136`；`Meter::WebSearch(SearchTier)`、`Meter::Guardrail(GuardrailUnitName)`、`OutputUnit::Image(Option<ImageSize>)`、`OutputUnit::Second(Option<VideoResolution>)` 改用 usage 中的同名 newtype（单一定义）；新增 §6.4 表中而来源没有的计量：`Feature::{FileSearchCall, ComputerUseTokenIn, ComputerUseTokenOut, DbuTokenIn, DbuTokenOut}`、`Meter::Storage(StorageKind)`
  - `cost::price::{RateTier { Standard, Priority, Flex, Ultrafast, Balanced }, Band, When, Channel { Online, Batch, Decisions }, Price, Prices, Billing, TextUnit, BandEdge, CacheReadFallback, WallClock, WebSearchUnit, TierScope, OffPeak, OffPeakRates, Adjustments, Uplift, Residency, FreeRequests { pub count: u64, pub period: String, pub shared_group: Option<String> }}`：移植 `REF/litellm-rust/crates/cost/src/price.rs:1-160`，`UnitPrice` 换成 `money::UnitPrice`（Decimal），`Multiplier` 换成 `Decimal`；`ServiceTier` 改名 `RateTier`（`usage::ServiceTier` 才是 §6.4 的用量字段，含 Batch/Decisions，二者经 `From<ServiceTier> for (Channel, RateTier)` 转换：Batch → (Batch, Standard)，Decisions → (Decisions, Standard)，其余 → (Online, 同名)）；`Prices` 增加 `free_requests: Option<FreeRequests>` 字段（P5 使用）
  - `cost::schedule::{Schedule, Window, UtcWindow, Weekday}`：移植 `REF/litellm-rust/crates/cost/src/schedule.rs:1-90`，`weekday_timezone: Option<jiff::tz::TimeZone>`
  - `cost::key::{PriceKey, BaseField, TierSuffix, Threshold}`：`PriceKey::parse(field: &str) -> Option<PriceKey>`，`PriceKey { pub meter: Meter, pub band: Band, pub tier: Option<TierSuffix>, pub cache_ttl: Option<CacheTtl> }`；语法移植 `REF/litellm-rust/crates/model-catalog/src/wire/flat_key.rs:1-200`（`{meter}[_above_{N}k_tokens|_above_{N}_tokens|_above_{N}s_interval][_{tier}]`，`_above_1hr`/`_above_12hr` 属于基名）
  - `cost::lower::{lower_entry, LoweredEntry, LoweringReport, PriceError}`：`lower_entry(entry: &serde_json::Map<String, serde_json::Value>) -> Result<LoweredEntry, PriceError>`；`LoweredEntry { pub prices: Prices, pub report: LoweringReport }`；`LoweringReport { pub unrecognized_pricing: BTreeSet<String> }`（键名含 `cost`、`pricing`、`uplift`、`billing_unit`、`free_requests` 但不在映射表内的字段；能力字段不由 domain 解析，P1 的 infra-catalog 处理）；`PriceError { InvalidNumber { field: String }, InvalidShape { field: String }, NegativePrice { field: String } }`
  - `cost::lower::parse_price(field: &str, n: &serde_json::Number) -> Result<UnitPrice, PriceError>`：`n.to_string()` 先试 `Decimal::from_str_exact`，失败再试 `Decimal::from_scientific`；不经过 f64

降级规则移植 `REF/litellm-rust/crates/model-catalog/src/lower.rs`（`tier_prices` 把 `tiered_pricing` 降为分档费率、`search_context_prices` 降为 `Meter::WebSearch`、`billing()` 推出 `Billing`（含 `litellm_provider == "xai"` → `BandEdge::Inclusive`，对等 Python `_uses_inclusive_token_thresholds`）、uplift 降为 `Adjustments`、`off_peak` 降为 `OffPeak`），读取源从 `EntryWire` 改为 `serde_json::Map`；§6.4 表中来源未覆盖的字段（`file_search_cost_per_1k_calls`、`file_search_cost_per_gb_per_day`、`vector_store_cost_per_gb_per_day`、`computer_use_*_cost_per_1k_tokens`、`input/output_dbu_cost_per_token`、`search_free_requests`）按 §6.4 表新增。

- [x] **Step 1: 写失败测试**

```rust
use litellm_domain::cost::key::PriceKey;
use litellm_domain::cost::lower::{lower_entry, parse_price};
use litellm_domain::cost::meter::*;
use litellm_domain::cost::price::*;

#[test]
fn spec_example_key_parses_into_four_parts() {
    // §6.4 示例
    let k = PriceKey::parse("cache_creation_input_token_cost_above_12hr_above_272k_tokens_priority").unwrap();
    assert_eq!(k.meter, Meter::CacheWrite { kind: TokenKind::Text, ttl: CacheTtl::TwelveHours });
    assert_eq!(k.band, Band::over_prompt_tokens(272_000));
    assert_eq!(k.tier, Some(TierSuffix::Service(RateTier::Priority)));
    assert_eq!(PriceKey::parse("input_cost_per_token_batches").unwrap().tier, Some(TierSuffix::Batches));
    assert_eq!(PriceKey::parse("input_cost_per_video_per_second_above_8s_interval").unwrap().meter,
               Meter::Input(InputUnit::VideoSecond { over_seconds: std::num::NonZeroU64::new(8) }));
    assert_eq!(PriceKey::parse("max_input_tokens"), None);
}

#[test]
fn price_literals_parse_exactly() {
    for (lit, want) in [("6E-9", "0.000000006"), ("1.25E-6", "0.00000125"), ("0.0000045", "0.0000045"), ("1E-7", "0.0000001")] {
        let n: serde_json::Number = serde_json::from_str(lit).unwrap();
        assert_eq!(parse_price("x", &n).unwrap().per_unit(), rust_decimal::Decimal::from_str_exact(want).unwrap(), "{lit}");
    }
}

#[test]
fn every_pricing_field_in_the_real_catalog_is_recognized() {
    let catalog = litellm_test_suite::read_json(&litellm_test_suite::catalog_path()).unwrap();
    let entries = catalog.as_object().unwrap();
    assert!(entries.len() > 4_000);
    let mut lowered = 0;
    for (name, entry) in entries {
        if name == "sample_spec" { continue; }            // 文档样例，值为说明文字
        let Some(obj) = entry.as_object() else { continue };
        let out = lower_entry(obj).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert!(out.report.unrecognized_pricing.is_empty(), "{name}: {:?}", out.report.unrecognized_pricing);
        lowered += 1;
    }
    assert_eq!(lowered, entries.len() - 1);
}

#[test]
fn claude_haiku_4_5_lowers_to_catalog_rates() {
    let catalog = litellm_test_suite::read_json(&litellm_test_suite::catalog_path()).unwrap();
    let p = lower_entry(catalog["claude-haiku-4-5"].as_object().unwrap()).unwrap().prices;
    let rate = |m: Meter| p.rate(&m, RateTier::Standard, Band::Base).map(|r| r.per_unit().to_string());
    assert_eq!(rate(Meter::Input(InputUnit::Token(TokenKind::Text))).as_deref(), Some("0.000001"));
    assert_eq!(rate(Meter::CacheWrite { kind: TokenKind::Text, ttl: CacheTtl::OneHour }).as_deref(), Some("0.000002"));
}
```

（`claude_haiku_4_5_lowers_to_catalog_rates` 用到 Task 16 的 `Prices::rate`；本任务先实现 `rate` 的最简精确查找（`(tier, band)` 精确命中），Task 16 补全回退顺序。）

- [x] **Step 2: 运行确认失败**：`cargo test --profile release-fast --test test_suite domain::cost_lower` → FAIL。
- [x] **Step 3: 移植 meter、price 数据类型、schedule 数据类型、key、lower。**
- [x] **Step 4: 运行确认通过**：同上 → passed。
- [x] **Step 5: Commit**：`feat(domain): port price meters, catalog keys and entry lowering with decimal prices`。

---

### Task 16: `domain::cost`：分档、费率回退与 off-peak（移植 `Prices::band/rate` 与 schedule）

**Files:**
- Modify: `crates/domain/src/cost/{price.rs, schedule.rs}`
- Create: `tests/test_suite/fixtures/cost/price_lookup_reference.json`（`cp REF/litellm-rust/crates/model-catalog/tests/price_lookup_reference.json`，内容不改；文件头的 `python_reference_commit` 字段记录其生成基线）
- Test: `tests/test_suite/suite/domain/cost_rate.rs`

**Interfaces:**
- Produces（移植 `REF/litellm-rust/crates/cost/src/price.rs:200-245` 与 `schedule.rs`）：
  - `Prices::off_peak(&self) -> Option<&OffPeak>`、`OffPeak::schedule(&self) -> &Schedule`、`OffPeak::rates(&self) -> &OffPeakRates`（与来源 `price.rs:195-256` 同名）
  - `Prices::band(&self, tier: RateTier, prompt_tokens: u64) -> Band`（取所有 Online、`sets_prompt_band` 的计量中 prompt 越过的最高档，`BandEdge::Inclusive` 时等于下限也算越过）
  - `Prices::rate(&self, meter: &Meter, tier: RateTier, band: Band) -> Option<UnitPrice>`（依次尝试 `(tier, band)`、`(Standard, band)`、`(tier, Base)`、`(Standard, Base)`，再按 `Meter::fallback()` 递归；缓存读缺价回退到输入价）
  - `Prices::rate_for_channel(&self, meter: &Meter, channel: Channel, tier: RateTier, band: Band) -> Option<ChannelRate>`，`ChannelRate { pub price: UnitPrice, pub served: Channel }`（Batch/Decisions 渠道缺价时回退 Online，`served != channel` 即由调用方记录 `price_tier_fallback`，§8.18.6.4；精确渠道查找私有，同渠道内的计量回退不算 tier 回退；实现期裁定：单一 API 避免回退信号丢失）
  - `Schedule::contains(&self, at: jiff::Timestamp) -> bool`：小时窗口按 UTC 判断，起点含、终点不含，起点 ≥ 终点表示跨午夜，起点 = 终点表示全天；星期按 `weekday_timezone`（缺省 UTC）判断（对等 `REF/litellm/litellm_core_utils/llm_cost_calc/utils.py:458-580`）
  - `Prices::off_peak_rate(&self, meter: &Meter, at: jiff::Timestamp) -> Option<UnitPrice>`（在 off-peak 窗口内且 `OffPeakRates` 有该计量价时返回）
  - **Phase 0 终审裁定（取代上面三个公开函数）**：唯一公开的取价入口为 `Prices::billed_rate(&self, meter: &Meter, channel: Channel, tier: RateTier, band: Band, at: jiff::Timestamp) -> Option<ChannelRate>`，内部依次处理 off-peak、tier/band 回退、计量回退与渠道回退；`rate`、`rate_for_channel`、`off_peak_rate` 不再公开（已删除），对应测试经 `billed_rate`/`apply` 断言（SSOT：避免后续阶段调用到跳过 off-peak 或渠道的旧入口）

- [x] **Step 1: 写失败测试**

```rust
#[test]
fn band_and_rate_match_the_python_reference() {
    // 迁移 REF/litellm-rust/crates/model-catalog/tests/price_lookup.rs:1-90 的判定逻辑：
    // 每个 model：info + litellm_provider（inclusive ? "xai" : "openai"）→ lower_entry；
    // 每个 check (tier, prompt, [input, output, cache_write_5m, cache_write_1h, cache_read])
    // → band(tier, prompt) 后对 5 个计量取 rate，缺价按 0，与参考值逐个比较（Decimal 与参考 f64 的十进制字面量比较）。
    // 断言：models.len() > 50，mismatches 为空。
}

#[rstest::rstest]
#[case("2026-11-02T02:00:00Z", false)] // 周一 02:00：不在 00-01、04-06、10-24
#[case("2026-11-02T05:00:00Z", true)]  // 周一 05:00
#[case("2026-11-02T10:00:00Z", true)]  // 周一 10:00，"10:00-00:00" 起点含
#[case("2026-11-03T00:59:59Z", true)]  // 周二 00:59:59
#[case("2026-11-03T01:00:00Z", false)] // 周二 01:00，终点不含
#[case("2026-11-07T12:00:00Z", true)]  // 周六全天
fn deepseek_flash_off_peak_windows(#[case] at: &str, #[case] off_peak: bool) {
    let catalog = litellm_test_suite::read_json(&litellm_test_suite::catalog_path()).unwrap();
    let p = lower_entry(catalog["deepseek-flash"].as_object().unwrap()).unwrap().prices;
    assert_eq!(p.off_peak().unwrap().schedule().contains(at.parse().unwrap()), off_peak);
}

#[test]
fn weekday_timezone_entry_lowers_and_evaluates() {
    let catalog = litellm_test_suite::read_json(&litellm_test_suite::catalog_path()).unwrap();
    let p = lower_entry(catalog["tencent/deepseek-v4-pro-0813"].as_object().unwrap()).unwrap().prices;
    // 2026-11-08T16:30Z = 上海周一 00:30，按小时窗口落在 10:00-00:00 内
    assert!(p.off_peak().unwrap().schedule().contains("2026-11-08T16:30:00Z".parse().unwrap()));
}
```

- [x] **Step 2: 运行确认失败**：`cargo test --profile release-fast --test test_suite domain::cost_rate` → FAIL。
- [x] **Step 3: 实现 band/rate 回退与 schedule。**
- [x] **Step 4: 运行确认通过**：同上 → passed。
- [x] **Step 5: Commit**：`feat(domain): port prompt bands, rate fallback and off-peak schedule`。

---

### Task 17: `domain::cost::apply` 与 `PriceVersion`（§6.4 Cost、§8.8）

**Files:**
- Create: `crates/domain/src/cost/{apply.rs, version.rs}`
- Create: `tests/test_suite/fixtures/cost/golden_costs.json`
- Test: `tests/test_suite/suite/domain/cost_apply.rs`

**Interfaces:**
- Consumes: `Usage`、`Prices`、`Quantity`、`UnitPrice`、`Money`
- Produces:
  - `cost::version::{PriceVersion { pub catalog: CatalogVersionId, pub overrides: OverridesRevision }, OverridesRevision(pub u64)}`（§8.8 `price_version = (catalog_version_id, overrides_revision)`；`Copy + Eq + Ord + Serialize/Deserialize`）
  - `cost::apply::PricingContext { pub at: jiff::Timestamp, pub explicit_cache: bool, pub price_version: PriceVersion }`（`explicit_cache`：请求使用 Gemini cachedContent 时为真，§6.4）
  - `cost::apply::CostLine { pub meter: Meter, pub quantity: Quantity, pub unit_price: UnitPrice, pub amount: Money }`
  - `cost::apply::CostBreakdown { pub total: Money, pub lines: Vec<CostLine>, pub price_missing: BTreeSet<Meter>, pub price_version: PriceVersion }`，`is_complete(&self) -> bool`（`price_missing` 为空）
  - `cost::apply::CostError { Money(MoneyError), Usage(UsageError) }`
  - `cost::apply::apply(prices: &Prices, usage: &Usage, ctx: &PricingContext) -> Result<CostBreakdown, CostError>`
  - `cost::apply` 内部的 Usage 字段 → 计量映射表（§6.4"目录字段 → 计量单位映射"的反向；Phase 0 终审裁定为私有，原 `meters_for` 公开函数已删除）

计价规则：
- 渠道与档：`(channel, tier) = From<usage.service_tier>`；`band = prices.band(tier, usage.prompt_total()?)`。
- 每个非零计量：`billed_rate(meter, channel, tier, band, ctx.at)`（off-peak 在取价内部替换 tier/band 价）；取到价（`ChannelRate.served` ≠ 请求渠道时记录 `price_tier_fallback`）→ 一行 `CostLine`；取不到 → 计量放入 `price_missing`，不计 0（§6.4"不按 0 计费静默通过"）。
- `output_reasoning` 缺 reasoning 价时按 output 价（§6.4 表）：官方 `Meter::fallback()`（`REF/litellm-rust/crates/cost/src/price/meter.rs:116-136`）只有缓存读写回退，移植时新增 `Output(ReasoningToken) → Output(Token(Text))` 一条；音频、图片等其他计量没有回退，缺价即进入 `price_missing`；`cache_read` 在 `explicit_cache` 时用 `CacheReadMode::Explicit`。
- uplift：`usage.region_class` 为 `Eu`/`Us` 且 `Adjustments` 有对应 `Residency` 乘数、`Regional` 且有 `NonGlobalEndpoint` 乘数时，对每行金额乘以该乘数。
- `ServiceUnit` 中需要覆盖价或外部数据的单位（`TrainingTokens`、`SandboxSeconds`、`SandboxSessions`；`GuardrailUnits` 按 region 解析在 P8；`SearchQueries` 的免费额度扣减在 P5）在目录中没有对应费率时进入 `price_missing`。
- 金额全部 `Decimal` 精确运算，不做中间舍入。

`golden_costs.json`（期望金额来自 `REF/tests/integration/cost_calculation/cases/anthropic.py` 的 `ExactExpected`；该模型的期望值与真实目录 `claude-haiku-4-5` 条目逐项相符，已人工核算；deepseek-flash 的期望值由真实目录价格与 §8.8 off-peak 规则直接相乘得出）：

```json
[
  {"name": "claude-haiku-4-5-cache_read", "_source": "anthropic.py:70-118", "model": "claude-haiku-4-5",
   "usage_fixture": "usage/anthropic_cache_read.json", "report": "anthropic", "at": "2026-11-02T02:00:00Z",
   "total": "0.0037688"},
  {"name": "claude-haiku-4-5-cache_write_5m", "_source": "anthropic.py:122-170", "model": "claude-haiku-4-5",
   "usage_fixture": "usage/anthropic_cache_write_5m.json", "report": "anthropic", "at": "2026-11-02T02:00:00Z",
   "total": "0.013782"},
  {"name": "claude-haiku-4-5-cache_write_1h", "_source": "anthropic.py:174-222", "model": "claude-haiku-4-5",
   "usage_fixture": "usage/anthropic_cache_write_1h.json", "report": "anthropic", "at": "2026-11-02T02:00:00Z",
   "total": "0.019158"},
  {"name": "deepseek-flash-peak", "_source": "catalog deepseek-flash × usage misc.py:575-582", "model": "deepseek-flash",
   "usage_fixture": "usage/deepseek_cache_hit.json", "report": "deepseek", "at": "2026-11-02T02:00:00Z",
   "total": "0.0006936"},
  {"name": "deepseek-flash-off-peak-weekday", "_source": "同上", "model": "deepseek-flash",
   "usage_fixture": "usage/deepseek_cache_hit.json", "report": "deepseek", "at": "2026-11-02T05:00:00Z",
   "total": "0.0003468"},
  {"name": "deepseek-flash-off-peak-weekend", "_source": "同上", "model": "deepseek-flash",
   "usage_fixture": "usage/deepseek_cache_hit.json", "report": "deepseek", "at": "2026-11-07T12:00:00Z",
   "total": "0.0003468"}
]
```

核算（便于 Review）：haiku cache_read = 640×1E-6 + 12288×1E-7 + 380×5E-6 = 0.00064 + 0.0012288 + 0.0019；5m = 512×1E-6 + 9216×1.25E-6 + 350×5E-6；1h = 512×1E-6 + 2048×1.25E-6 + 7168×2E-6 + 350×5E-6；deepseek-flash 峰时 = 640×3E-7 + 1200×6E-9 + 412×1.2E-6，谷时 = 640×1.5E-7 + 1200×3E-9 + 412×6E-7。

- [x] **Step 1: 写失败测试**

```rust
#[test]
fn golden_costs_match_exactly() {
    // 读 golden_costs.json；对每条：读真实目录条目 → lower_entry；读 usage_fixture → 按 report 选择归一化类型；
    // ctx = PricingContext { at, explicit_cache: false, price_version: 固定值 };
    // assert_eq!(apply(..).total, Money::new(Decimal::from_str_exact(total))) 且 is_complete()。
}

#[test]
fn missing_price_is_flagged_not_zero() {
    let catalog = litellm_test_suite::read_json(&litellm_test_suite::catalog_path()).unwrap();
    let p = lower_entry(catalog["claude-haiku-4-5"].as_object().unwrap()).unwrap().prices;
    let mut u = Usage { input_uncached: 10, audio_out: 5, requests: 1, ..Default::default() }; // 该模型无音频输出价
    let b = apply(&p, &u, &ctx("2026-11-02T02:00:00Z")).unwrap();
    assert!(b.price_missing.contains(&Meter::Output(OutputUnit::Token(TokenKind::Audio))));
    assert_eq!(b.total, Money::new(dec("0.00001")));               // 只含已定价的 10 × 1E-6
    u.audio_out = 0;
    assert!(apply(&p, &u, &ctx("2026-11-02T02:00:00Z")).unwrap().is_complete());
}

#[test]
fn reasoning_without_price_bills_at_output_rate() {
    let catalog = litellm_test_suite::read_json(&litellm_test_suite::catalog_path()).unwrap();
    let p = lower_entry(catalog["claude-haiku-4-5"].as_object().unwrap()).unwrap().prices; // 无 reasoning 价
    let u = Usage { output_reasoning: 100, requests: 1, ..Default::default() };
    assert_eq!(apply(&p, &u, &ctx("2026-11-02T02:00:00Z")).unwrap().total, Money::new(dec("0.0005"))); // 100 × 5E-6
}

#[test]
fn tiered_pricing_uses_prompt_band() {
    // 真实目录 dashscope/qwen-flash：tiered_pricing [0,256000) 输入 5E-8，[256000,1000000) 输入 2.5E-7
    let catalog = litellm_test_suite::read_json(&litellm_test_suite::catalog_path()).unwrap();
    let p = lower_entry(catalog["dashscope/qwen-flash"].as_object().unwrap()).unwrap().prices;
    let small = Usage { input_uncached: 1_000, requests: 1, ..Default::default() };
    let large = Usage { input_uncached: 300_000, requests: 1, ..Default::default() };
    assert_eq!(apply(&p, &small, &ctx("2026-11-02T02:00:00Z")).unwrap().total, Money::new(dec("0.00005")));
    assert_eq!(apply(&p, &large, &ctx("2026-11-02T02:00:00Z")).unwrap().total, Money::new(dec("0.075")));
}
```

（`ctx`、`dec` 为测试文件内的小辅助函数。）

- [x] **Step 2: 写 fixture 并运行确认失败**：`cargo test --profile release-fast --test test_suite domain::cost_apply` → FAIL。
- [x] **Step 3: 实现 `apply.rs`、`version.rs`。**
- [x] **Step 4: 运行确认通过**：同上 → passed。
- [x] **Step 5: Commit**：`feat(domain): add decimal cost application and price version`（正文写明官方 cost crate 无 calculate，计价行为对等 Python generic_cost_per_token 并以 golden 金额验证）。

---

### Task 18: `domain::router`：cooldown 触发规则与 deployment 健康 FSM（§8.3、§6.6）

**Files:**
- Create: `crates/domain/src/router/{mod.rs, cooldown.rs, health.rs}`
- Test: `tests/test_suite/suite/domain/router.rs`

**Interfaces:**
- Produces:
  - `router::cooldown::FailureClass { RateLimited, Auth, PaymentRequired, NotFound, Timeout, BadRequest, ContextWindow, ContentPolicy, PayloadTooLarge, GatewayConnection, Server, Other }`
  - `router::cooldown::MinuteStats { pub requests: u64, pub failures: u64 }`
  - `router::cooldown::AllowedFails { pub limit: Option<u32>, pub configured_for_class: bool }`
  - `router::cooldown::effective_allowed_fails(deployment: Option<AllowedFails>, group: Option<AllowedFails>) -> Option<AllowedFails>`（deployment 级优先）
  - `router::cooldown::CooldownInput { pub status: u16, pub class: FailureClass, pub single: bool, pub lone: bool, pub allowed_fails: Option<AllowedFails>, pub minute: MinuteStats }`
  - `router::cooldown::should_cooldown(input: &CooldownInput) -> bool`
  - `router::cooldown::is_retryable_status(status: u16) -> bool`（408、409、429、≥ 500）
  - `router::cooldown::counts_toward_failure_rate(class: FailureClass) -> bool`（BadRequest、ContextWindow、ContentPolicy、PayloadTooLarge → false）
  - `router::cooldown::{CooldownScope { Global, OrgOnly }, cooldown_scope(org_failures: u64, total_failures: u64) -> CooldownScope}`（org 占比 > 80% → OrgOnly）
  - `router::health::{HealthState { Healthy, CoolingDown { until_ms: u64 }, Probing }, HealthEvent { Trip { now_ms: u64, cooldown_ms: u64 }, ProbeGranted { now_ms: u64 }, ProbeSucceeded, ProbeFailed { now_ms: u64, cooldown_ms: u64 }, ProbeExpired { now_ms: u64, cooldown_ms: u64 } }, Admission { Admit, Probe, Reject { retry_at_ms: u64 } }, transition, admission(state: &HealthState, now_ms: u64, probe_right: bool) -> Admission, DEFAULT_COOLDOWN_MS: u64 = 5_000}`

`should_cooldown` 的判定顺序（规则 1–6 取自 §8.3，按 `REF/litellm/router_utils/cooldown_handlers.py:480-555` 核实；规则 0 取自同文件 `_is_cooldown_required` `:257-300`，它在调用链上先于规则 1–6 执行，§8.3 的规则列表没有写出，本计划补入并在 Task 21 Review 中记录）：

```text
0. class == GatewayConnection → false；4xx 且 status ∉ {401, 402, 404, 408, 429} → false
未配置 allowed_fails：
1. single 且 status == 402 → false
2. status == 429 且 !single → true
3. failures == requests 且 requests ≥ 1000 → true（含 single）
4. failures × 2 > requests 且 requests ≥ 5 且 !single → true
5. !is_retryable_status(status) → true（含 single）
6. → false
配置了 allowed_fails（已按 deployment 优先合并）：
   lone 且 !configured_for_class → false；limit = Some(n) 且 failures > n → true；否则 false
```

`MinuteStats.failures` 由调用方只累计 `counts_toward_failure_rate` 为真的失败（§8.3 租户归因）。

健康 FSM（移植 `REF/litellm-rust/crates/circuit-breaker/src/breaker.rs:53-120` 的 step 语义：Open 到期后 Admit 转 HalfOpen 并发出唯一 Probe；阈值计数换成 §8.3 规则，`Shared`/观察者等进程内封装不移植，因为共享状态在 Redis，见 P3）：
- Healthy–Trip→CoolingDown{now+cd}；CoolingDown–Trip→CoolingDown{max(until, now+cd)}；CoolingDown–ProbeGranted{now}（now ≥ until）→Probing，now < until → Err；Probing–ProbeSucceeded→Healthy；Probing–ProbeFailed→CoolingDown{now+cd}；Probing–ProbeExpired→CoolingDown{now+cd}（探测结果丢失，对应探测键 TTL；实现期裁定）；其余 Err。所有 `now+cd` 用 `saturating_add`：溢出即冷却到最大时刻（fail closed，实现期裁定，不得因溢出返回 Err 而保持 Healthy）。
- `admission`：Healthy → Admit；CoolingDown 且 now < until → Reject{until}；CoolingDown 且 now ≥ until 且 probe_right → Probe；否则 Reject{max(until, now)}；Probing → Reject{now}（"未取得探测权者视为仍在冷却"）。

- [x] **Step 1: 写失败测试**

```rust
use litellm_domain::router::cooldown::*;
use litellm_domain::router::health::*;

fn inp(status: u16, class: FailureClass, single: bool, req: u64, fail: u64) -> CooldownInput {
    CooldownInput { status, class, single, lone: single, allowed_fails: None, minute: MinuteStats { requests: req, failures: fail } }
}

#[rstest::rstest]
#[case::r1_single_402(inp(402, FailureClass::PaymentRequired, true, 1, 1), false)]
#[case::r2_429_multi(inp(429, FailureClass::RateLimited, false, 1, 1), true)]
#[case::r2_429_single_falls_through(inp(429, FailureClass::RateLimited, true, 3, 1), false)]
#[case::r3_all_fail_1000_single(inp(500, FailureClass::Server, true, 1000, 1000), true)]
#[case::r3_999_not_enough(inp(500, FailureClass::Server, true, 999, 999), false)]
#[case::r4_60pct_of_10(inp(500, FailureClass::Server, false, 10, 6), true)]
#[case::r4_needs_5_requests(inp(500, FailureClass::Server, false, 4, 3), false)]
#[case::r4_not_single(inp(500, FailureClass::Server, true, 10, 6), false)]
#[case::r5_401(inp(401, FailureClass::Auth, true, 1, 1), true)]
#[case::r5_404(inp(404, FailureClass::NotFound, false, 1, 1), true)]
#[case::r0_400_never(inp(400, FailureClass::BadRequest, false, 10, 10), false)]
#[case::r0_413_never(inp(413, FailureClass::PayloadTooLarge, false, 10, 10), false)]
#[case::r0_connection(inp(503, FailureClass::GatewayConnection, false, 10, 10), false)]
#[case::r6_408_retryable(inp(408, FailureClass::Timeout, true, 1, 1), false)]
fn cooldown_rule_table(#[case] i: CooldownInput, #[case] want: bool) {
    assert_eq!(should_cooldown(&i), want);
}

#[test]
fn allowed_fails_policy() {
    let mut i = inp(500, FailureClass::Server, true, 10, 3);
    i.allowed_fails = Some(AllowedFails { limit: Some(2), configured_for_class: false });
    assert!(!should_cooldown(&i));                  // lone 且该类未配置
    i.allowed_fails = Some(AllowedFails { limit: Some(2), configured_for_class: true });
    assert!(should_cooldown(&i));                   // 3 > 2
    assert_eq!(effective_allowed_fails(Some(AllowedFails { limit: Some(9), configured_for_class: true }),
                                       Some(AllowedFails { limit: Some(1), configured_for_class: true })).unwrap().limit, Some(9));
}

#[test]
fn tenant_attribution() {
    assert!(!counts_toward_failure_rate(FailureClass::ContextWindow));
    assert!(counts_toward_failure_rate(FailureClass::Server));
    assert_eq!(cooldown_scope(81, 100), CooldownScope::OrgOnly);
    assert_eq!(cooldown_scope(80, 100), CooldownScope::Global);
}

#[test]
fn breaker_admits_one_probe_after_cooldown() {
    let s = transition(&HealthState::Healthy, &HealthEvent::Trip { now_ms: 1_000, cooldown_ms: DEFAULT_COOLDOWN_MS }).unwrap();
    assert_eq!(s, HealthState::CoolingDown { until_ms: 6_000 });
    assert_eq!(admission(&s, 5_999, true), Admission::Reject { retry_at_ms: 6_000 });
    assert_eq!(admission(&s, 6_000, false), Admission::Reject { retry_at_ms: 6_000 });
    assert_eq!(admission(&s, 6_000, true), Admission::Probe);
    let p = transition(&s, &HealthEvent::ProbeGranted { now_ms: 6_000 }).unwrap();
    assert_eq!(admission(&p, 6_001, true), Admission::Reject { retry_at_ms: 6_001 });
    assert_eq!(transition(&p, &HealthEvent::ProbeSucceeded).unwrap(), HealthState::Healthy);
    assert_eq!(transition(&p, &HealthEvent::ProbeFailed { now_ms: 7_000, cooldown_ms: 5_000 }).unwrap(), HealthState::CoolingDown { until_ms: 12_000 });
    assert!(transition(&s, &HealthEvent::ProbeGranted { now_ms: 5_000 }).is_err());
}
```

- [x] **Step 2: 运行确认失败**：`cargo test --profile release-fast --test test_suite domain::router` → FAIL。
- [x] **Step 3: 实现两个模块。**
- [x] **Step 4: 运行确认通过**：同上 → passed。
- [x] **Step 5: Commit**：`feat(domain): add cooldown trigger rules and deployment health breaker`。

---

### Task 19: `domain::authz` 基础判定与 `DomainError`（§6.2、§6.5）

**Files:**
- Create: `crates/domain/src/{authz.rs, error.rs}`
- Test: `tests/test_suite/suite/domain/authz.rs`

**Interfaces:**
- Consumes: ids、`limits::LimitScope`、`ratelimit::RetryAfter`
- Produces:
  - `authz::Role { PlatformAdmin, PlatformViewer, OrgAdmin, TeamAdmin, ProjectAdmin, Member, Viewer, BillingAdmin }`
  - `authz::RoleScope { Platform, Org(OrgId), Team(TeamId), Project(ProjectId) }`、`authz::RoleGrant { pub role: Role, pub scope: RoleScope }`
  - `authz::KeyScope { Inference, Mcp, AdminRead, AdminWrite, GuardrailsApply, WorkflowsWrite, KeyClaimSelf }`
  - `authz::Caller { Session { user: UserId }, Key { key: ApiKeyId, owner_user: Option<UserId>, scopes: BTreeSet<KeyScope> } }`
  - `authz::Subject { pub caller: Caller, pub grants: Vec<RoleGrant> }`（`grants` = owner user 的当前角色，或 ServiceAccount 创建时绑定的角色，§8.1）
  - `authz::AdminResource { Organizations, Teams, Users, Memberships, Keys, Tags, Limits, ModelGroups, Deployments, Credentials, McpServers, Plugins, Spend, BillingOperations, AuditLogs, RequestLogs }`
  - `authz::Action { Inference, Mcp, Read(AdminResource), Write(AdminResource), RotateKey, ClaimKey, ResolveBilling, ReadRequestLogBody }`
  - `authz::Target { pub org: Option<OrgId>, pub team: Option<TeamId>, pub project: Option<ProjectId>, pub owner_user: Option<UserId>, pub key: Option<ApiKeyId> }`（`org = None` 表示全局资源）
  - `authz::Decision { Allow, Deny(DenyReason) }`、`authz::DenyReason { MissingKeyScope(KeyScope), NotPermitted, ClaimNotSelf }`
  - `authz::authorize(subject: &Subject, action: &Action, target: &Target) -> Decision`
  - `error::DomainError`（thiserror，`PartialEq`）：`Unauthenticated`、`Forbidden`、`BudgetExceeded { scope: LimitScope }`、`RateLimited { scope: LimitScope, retry_after: RetryAfter }`、`ModelNotFound`、`ModelNotAllowed`、`ContextWindowExceeded`、`ContentPolicy`、`InvalidRequest { reason: String }`、`EndUserCapacityExceeded`、`PreviousResponseNotCompleted`、`PinnedTargetUnavailable`、`SecretAlreadyIssued { key: ApiKeyId }`、`CascadeConflict { blocking: u64 }`、`IdempotencyMismatch`、`Unboundable`、`ResourceNotReady`、`JobNotCancellable`、`BackgroundRequiresStore`、`SessionLimitReached`、`UnsupportedMediaType`
  - 本阶段不加入的变体及其落地阶段：`LicenseRequired`（P6，需要 FeatureId）、`GuardrailBlocked`（P8，字段由 §8.20.6 定义）；`GuardrailUnavailable`、`McpError`、`PersistenceUnavailable`、`Upstream`、`PayloadTooLarge`、`NotFound` 属于 `AppError`（P2/P3）。

P0 基础权限表（§6.2 角色表的直接展开；§8.11 各资源表的完整权限在 P10，§8.21.12 在 P6，§8.10.7 在 P7）：
- Key 调用：`Inference` 需 `KeyScope::Inference`；`Mcp` 需 `Mcp`；`Read(_)` 需 `AdminRead`；`Write(_)`、`RotateKey`、`ResolveBilling`、`ReadRequestLogBody` 需 `AdminWrite`；缺 scope → `Deny(MissingKeyScope(..))`。`ClaimKey`：带 `KeyClaimSelf` 且 `target.key == 本 key` → Allow，带 `KeyClaimSelf` 但目标不是自己 → `Deny(ClaimNotSelf)`；`KeyClaimSelf` 不授予其他任何动作（§6.2）。
- Session 调用不能执行 `Inference`（`Deny(NotPermitted)`）。
- 角色（满足 scope 检查后按 grants 判定，任一 grant 允许即 Allow）：
  - PlatformAdmin：一切。
  - PlatformViewer：一切 `Read(_)`；`ReadRequestLogBody` 不允许（§8.11 读正文例外）。
  - OrgAdmin(o)：`target.org == Some(o)` 时对 Teams、Users、Memberships、Keys、Tags、Limits、ModelGroups、Deployments、Credentials、McpServers、Plugins 的 Read/Write，`RotateKey`；Spend、AuditLogs、RequestLogs、Organizations 的 Read；`target.org == None`（全局资源）的 Write 不允许。
  - TeamAdmin(t)：`target.team == Some(t)` 时 Memberships、Keys 的 Read/Write，`RotateKey`、`ClaimKey`（代领）；Teams、Spend、Limits 的 Read。
  - ProjectAdmin(p)：`target.project == Some(p)` 时 Keys、Limits 的 Read/Write，`RotateKey`。
  - Member(t)：`target.team == Some(t)` 且 `target.owner_user == 本人` 时 Keys 的 Read/Write、`RotateKey`，Spend 的 Read。
  - Viewer(t)：`target.team == Some(t)` 时 Teams、Memberships、Keys、Spend、Limits 的 Read。
  - BillingAdmin：`ResolveBilling`、`Read(BillingOperations)`、`Read(Spend)`（全局）。

- [x] **Step 1: 写失败测试**：表驱动 `#[rstest]`，每个 case 给出 `(subject, action, target, expected)`，至少覆盖：platform_viewer 读任意 → Allow、写 → Deny、读正文 → Deny；org_admin 写本组织 team → Allow、写他组织 → Deny、写全局 model group → Deny、写本组织私有 credential → Allow；team_admin 写本 team key → Allow、写 team 本身 → Deny；project_admin 写本 project limits → Allow；member 写自己的 key → Allow、写他人 key → Deny、读自己 spend → Allow；viewer 写 → Deny；billing_admin `ResolveBilling` → Allow、写 Teams → Deny；只有 `inference` scope 的 key（owner 为 platform_admin）读管理资源 → `Deny(MissingKeyScope(AdminRead))`；`admin:read` key（owner org_admin）读本组织 team → Allow、写 → `Deny(MissingKeyScope(AdminWrite))`；`key:claim_self` key claim 自己 → Allow、claim 他人 → `Deny(ClaimNotSelf)`、读任意 → Deny；Session 调用 `Inference` → `Deny(NotPermitted)`。另加：

```rust
#[test]
fn rate_limited_error_carries_whole_second_retry_after() {
    let e = DomainError::RateLimited { scope: LimitScope { kind: ScopeKind::Key, id: "01JBX0000000000000000000AA".into() },
                                       retry_after: RetryAfter::from_millis_ceil(1_001) };
    assert!(matches!(e, DomainError::RateLimited { retry_after: RetryAfter { secs: 2 }, .. }));
}
```

- [x] **Step 2: 运行确认失败**：`cargo test --profile release-fast --test test_suite domain::authz` → FAIL。
- [x] **Step 3: 实现 `authz.rs`、`error.rs`。**
- [x] **Step 4: 运行确认通过**：同上 → passed。
- [x] **Step 5: Commit**：`feat(domain): add basic rbac decision function and domain errors`。

---

### Task 20: ADR 写入（§14）与 `docs/adrs/AGENTS.md` 更新

**Files:**
- Create: `docs/adrs/adr_002_calendar_aligned_budget_periods.md`（设计 ADR-003）、`adr_003_delete_old_implementation_on_branch.md`（ADR-009）、`adr_004_disjoint_usage_fields.md`（ADR-021）、`adr_005_settlement_basis_matrix.md`（ADR-023）、`adr_006_full_replacement_zero_python.md`（ADR-028）
- Modify: `docs/adrs/AGENTS.md`

**Interfaces:** 无代码接口。每篇 ADR 按 `docs/adrs/AGENTS.md` 的格式：标题 `# ADR NNN: …`、`Status: Accepted`、Context、Decision、Alternatives Considered、Consequences；内容取自设计文档相应章节（ADR-003 ← §6.1/§8.2；ADR-009 ← §5.1；ADR-021 ← §6.4；ADR-023 ← §8.7.1；ADR-028 ← §1、§2.4、§13），每篇在 Context 中注明"设计 §14 ADR-0xx"与本计划的实现位置（模块路径）。`AGENTS.md` 只改第一段：把"for the Python SDK and proxy"改为"for the Rust gateway"，删除指向已删除的 `litellm-rust/docs/adrs/` 的链接，保留编号与流程规则原文（§2.4"文档不再提供 Python 用法"）。`adr_001` 不改（§6.4 引用其信息保留原则）。

- [x] **Step 1: 写入五篇 ADR 与 AGENTS.md 修改。**
- [x] **Step 2: 验证**：Run `ls docs/adrs && cargo run --quiet --profile release-fast -p xtask -- zero-python` → Expected：列出 adr_001–adr_006 与 AGENTS.md；扫描退出码 0（xtask 已在 Task 3 编译，此处为增量运行，不计入编译预算）。
- [x] **Step 3: Commit**：`docs(adr): record phase 0 architecture decisions`。

---

### Task 21: 阶段收尾验证

**Files:** 无新增；只在验证失败时修改相应源文件（修复后在提交正文中说明）。

**Interfaces:** 无。

- [x] **Step 1: 格式与静态检查**

Run: `cargo fmt --all -- --check && cargo clippy --profile release-fast --workspace --all-targets -- -D warnings`
Expected: 无输出、退出码 0。若有报错：一次读完全部报错，统一修复后再运行一次（编译纪律）。

- [x] **Step 2: 全量构建**

Run: `cargo build --profile release-fast --all-features`
Expected: `Finished` 且无 warning。

- [x] **Step 3: 全量测试（唯一入口）**

Run: `cargo test --profile release-fast --test test_suite`
Expected: 全部 passed，0 failed，0 ignored。

- [x] **Step 4: domain 覆盖率（§11 要求 100%）**

Run: `cargo llvm-cov --profile release-fast -p litellm-test-suite --test test_suite --summary-only`，再以 `cargo llvm-cov report --profile release-fast --summary-only` 过滤 `crates/domain/src` 各文件（测试目标在 `litellm-test-suite` 包内，`--package litellm-domain` 无此目标；实现期更正，与 PF20 一致）
Expected: `litellm-domain` 行覆盖率 100%，退出码 0。未覆盖的行：补测试（属于本阶段某任务的规则）或删除无用代码，不得为覆盖率加注释豁免。

- [x] **Step 5: 门禁命令**

Run: `cargo run --quiet --profile release-fast -p xtask -- zero-python && cargo run --quiet --profile release-fast -p xtask -- deps`
Expected: 两条退出码均为 0。

- [x] **Step 6: Commit（仅当 Step 1–5 引起修改时）**

```bash
git commit -am "chore(phase0): fix findings from phase 0 gate run" -m "Describe each fix and why the gate flagged it; state the number of full builds run in this task." -m "Co-Authored-By: Claude Opus 4.6 <noreply@anthropic.com>"
```

---

## 设计 ↔ 计划对照表

正向（设计条目 → 本计划任务）。只列 P0 负责的条目；同一条目的其余部分在路线图中归属后续阶段（见路线图对照表）。

| 设计条目 | P0 负责的内容 | 任务 |
|---|---|---|
| §2.4 零 Python（仓库、Git hooks 两行） | 仓库扫描、hook 改写 | Task 1、Task 3 |
| §3 约束（工具链、构建、测试、代码） | toolchain、release-fast、lints、唯一测试入口 | Task 2、Task 21 |
| §4.3 请求标识 | `req_` + ULID 的 `RequestId` | Task 8 |
| §5.1 最终目录结构 | 删除旧实现、移动目录快照、骨架、clippy.toml、`.githooks` | Task 1、Task 2、Task 3 |
| §5.2 依赖规则 | `xtask deps` 白名单、族边、dev-only 隔离、无环 | Task 4 |
| §6.1 租户与身份（值对象部分） | `LimitPolicy` 校验、`Budget` 周期（UTC、ISO 周、Total）、EndUser 外部标识类型 | Task 8、Task 9 |
| §6.2 RBAC（基础） | 角色、key scope、`authorize` | Task 19 |
| §6.4 用量与成本 | Usage/ServiceUnit/UsageDetail、ResourceKind、归一化表、目录字段映射、`PriceKey::parse`、计价（含分档、off-peak、uplift）、`price_missing` | Task 8、Task 13（roles）、Task 14、Task 15、Task 16、Task 17 |
| §6.5 领域错误 | `DomainError` | Task 19 |
| §6.6 状态机 | ApiKey（含 block_reasons）、Deployment 管理态与健康态、请求、billing_operations、Realtime/WS 会话、SessionTurn、AsyncJob、ManagedResource、Binding、授权状态、McpSession、Response、PluginOutcome | Task 11、Task 12、Task 13、Task 18 |
| §8.2 准入控制（纯规则） | 滑动窗口计数器、retry-after、TPM 预占口径、结算差额、tpd 日窗口、硬预算判定 | Task 9、Task 10 |
| §8.3 Router（纯规则） | cooldown 触发规则（含租户归因）、熔断 FSM | Task 18 |
| §8.7.1 结算依据矩阵与迁移表 | 迁移表（含 slot/async_pending/MCP 有价格工具例外）、fencing、结算依据分类、PartialEvidence 系数 | Task 13 |
| §8.8 成本与模型目录（纯规则） | `PriceVersion`、目录条目降级、精确价格解析 | Task 15、Task 17 |
| §8.17.10 授权状态机 | 状态求值纯函数 | Task 12 |
| §8.18.1（类型） | `Slot`、`OperationRole`、`AttachedRole`、`ChargePolicy`、`EndpointFamily`、`TargetRef` | Task 8、Task 13、Task 14 |
| §8.22.2 budget_alerts（判定） | 阈值越线纯函数 | Task 9 |
| §11 测试策略 | 唯一入口、fixture 规则、dist 临时目录、domain 100% 覆盖 | Task 2、Task 14–17、Task 21 |
| §12 移植矩阵（util、domain::cost、circuit-breaker FSM 三行） | error、secret-value、tracing redactor、framer、cost、model-catalog 的降级部分、breaker step 语义 | Task 5、Task 6、Task 7、Task 15、Task 16、Task 18 |
| §14 ADR 清单 | ADR-003/009/021/023/028 | Task 20 |

反向（任务 → 设计条目）：

| 任务 | 设计依据 |
|---|---|
| Task 1 | §5.1、§2.4、ADR-009 |
| Task 2 | §3、§5.1、§11 |
| Task 3 | §2.4、§5.1（`.githooks`）、§11"零 Python 门禁" |
| Task 4 | §5.2、§11"crate 依赖检查"行 |
| Task 5、6、7 | §12 util 行、§8.9（SecretRedactor） |
| Task 8 | §4.3、§6.1、§6.4（ResourceKind）、§8.15（`resp_` 前缀）、§8.18.1（TargetRef） |
| Task 9 | §6.1、§8.2、§8.22.2、§9（budget_accounts 可用额度公式） |
| Task 10 | §8.2、附录 A.3.3.1 |
| Task 11 | §6.6、§6.1、§4.2 |
| Task 12 | §6.6、§8.17.10、§8.18.5–§8.18.7、§8.15 |
| Task 13 | §8.7、§8.7.1、§8.18.1、§6.4（origin、charge） |
| Task 14 | §6.4 |
| Task 15、16、17 | §6.4、§8.8、§12 cost 行 |
| Task 18 | §8.3、§6.6、§12 circuit-breaker 行 |
| Task 19 | §6.2、§6.5、§8.1（管理调用角色来源） |
| Task 20 | §14、§2.4（文档行） |
| Task 21 | §3、§11 |

## 审查结论

### writing-plans 自审

1. **设计覆盖**：上表逐条核对了任务说明给定的 P0 范围（a）–（f）与设计中可归入 P0 的纯规则条目，均有任务对应。
2. **步骤扫描**：每个代码步骤给出了文件、签名与设计中的具体取值；测试步骤给出了用例名与断言。只为测试无法唯一确定的算法写了伪代码（Task 10 滑动窗口与 retry-after、Task 12 授权状态求值、Task 18 cooldown 判定顺序）。穷举型测试（Task 11、12、13）给出了期望表，测试体按统一模式编写。
3. **类型一致性**：核对了跨任务使用的名称：`Money/UnitPrice/Quantity`（Task 8 定义，Task 9、13、15–17 使用）、`ServiceTier`（usage，Task 14）与 `RateTier`/`Channel`（cost，Task 15）的转换、`ImageSize`/`VideoResolution`/`GuardrailUnitName`/`SearchTier` 只在 usage 定义一次并被 cost 复用、`InvalidTransition`（Task 11 定义，Task 12、13、18 使用）、`LimitScope`（Task 9）与 `RetryAfter`（Task 10）被 `DomainError`（Task 19）使用、`CatalogVersionId`（Task 8）被 `PriceVersion`（Task 17）使用。自审中修正了四处：(a) Task 15 的测试调用 `Prices::rate`，已注明 Task 15 先实现精确查找、Task 16 补全回退；(b) 官方 `Meter::fallback()` 没有 reasoning → output 回退，Task 17 明确移植时新增这一条（否则 `reasoning_without_price_bills_at_output_rate` 无法通过，且违反 §6.4 表）；(c) Task 1 原先用 `git clean -X` 清残留，可能误删 worktree 中与旧实现无关的本地文件，改为按旧实现顶层目录名逐个删除；(d) Task 14 fixture 数量更正为 12，Task 6、8 的过滤命令改为单一模块前缀。
4. **Review Focus**：五类输入均已在对应任务中加测（见文首）。
5. **篇幅**：计划只含签名、规则表与测试断言；移植类任务（5、6、7、15、16）引用来源文件与行号而不抄写代码。

### 设计 ↔ 计划匹配性审查

**核对范围**：任务说明给定的 P0 范围（a）清理、（b）骨架、（c）test_suite、（d）xtask 两个检查、（e）util 移植、（f）domain 基础的全部子项；设计 §2.4、§3、§4.3、§5.1、§5.2、§6.1–§6.6、§8.2、§8.3、§8.7.1、§8.8、§8.17.10、§8.22.2、§11、§12、§14 中属于纯规则或仓库骨架的内容。正向、反向两张表均无空行。

**发现的不匹配及处理**：

1. `[不匹配] §5.1"把 .githooks 中同步价格文件的 hook 改写" ↔ Task 1/3：基线 .githooks 只有纯 shell 的 commit-msg，没有价格同步 hook → 建议修复：保留 commit-msg，新增调用 xtask zero-python 的 pre-commit；目录快照同步作为 P1 的 xtask catalog-sync。` 已处理（Task 1 Step 1 记录核实命令）。
2. `[不匹配] 任务说明"用真实录制的 provider usage 载荷" ↔ Task 14：参考仓库没有入库的 live 录制 → 建议修复：使用官方 cost parity golden 用例并在 fixture 中注明源文件与行号，live 录制在 P3/P5 后追加到同一测试。` 已处理；需用户知悉 golden 载荷是官方测试中的 provider 线格式 usage，而非线上抓包。
3. `[不匹配] §8.8"移植 cost（Decimal 定价）" ↔ 官方 cost crate：金额为 f64，且没有 calculate → 建议修复：移植数据模型与 band/rate 并改为 Decimal，apply 新写并以 golden 金额验证。` 已处理（Task 15–17）。
4. `[不匹配] §8.3 cooldown 规则 1–6 ↔ 参考源调用链：规则之前还有 _is_cooldown_required 前置过滤（除 401/402/404/408/429 外的 4xx 与网关连接错误不冷却），设计未写 → 建议修复：作为规则 0 纳入 domain 函数并测试；它与 §8.3 租户归因的意图一致（400/413 不让共享 deployment 冷却）。` 已处理（Task 18），提请设计方确认。
5. `[不匹配] §6.4 全部单位的计价 ↔ P0：免费额度需要 PG 计数、训练与 sandbox 价格只来自覆盖价、guardrail 单价按 region 解析 → 建议修复：P0 完成其余全部计价，这三类在 P5/P8/P9 落地，此前记 price_missing。` 已处理（Task 17），与路线图 §6.4 行一致。
6. `[不匹配] §8.7.1 未写明缓存命中零费用结算的 basis 与 PartialEvidence 系数作用范围 ↔ Task 13 需要具体取值 → 建议修复：缓存命中记 ProvenZero；系数只乘已转发 output 并向上取整。` 已在 Task 13 写明理由，提请设计方确认。
7. `[不匹配] §11 domain 覆盖率 100% ↔ 编译纪律"阶段末一次全量 build + test" → 建议修复：编译预算中显式增加一次 llvm-cov 插桩运行并写明原因。` 已处理（文首编译次数预算、Task 21 Step 4）。
8. `[不匹配] §6.5 列出的部分错误变体依赖后续阶段的类型（LicenseRequired 需要 FeatureId，GuardrailBlocked 的字段由 §8.20.6 定义）↔ Task 19 → 建议修复：P0 只加入不依赖后续类型的变体，其余在 P6、P8 加入；AppError 级变体在 P2/P3。` 已在 Task 19 的 Interfaces 中逐项列出落地阶段。

**结论**：处理后，P0 范围内的设计条目均有任务实现，每个任务均可追溯到设计条目，没有超出范围的任务。第 2、4、6 条需要用户或设计方确认。

## 设计 ↔ 计划对照表（逐节补行，2026-12-05）

主表沿用上文，未改动。本表补齐 spec（`docs/superpowers/specs/2026-10-31-rust-rewrite-design.md`）每个 `##`/`###` 小节中主表没有以 `§<节号>` 列出的 37 节，每节一行。判定方法：在本计划正文（对照表以外）查找该节及其子节的 `§` 引用，按所在的任务标题归入"计划内"；没有引用的记"不在计划内"，并按路线图"设计 ↔ 计划对照表"的阶段列写明交付归属。"引用其他阶段已交付的内容"表示本计划在任务或说明中引用该节（接口、前置条件或约束），交付仍归路线图所列阶段。

| 设计条目 | 本计划中的对应 | 归属与说明 |
|---|---|---|
| §1 意图与背景 | 计划内（跨阶段约束，本计划遵守）：Task 20 | 路线图 跨阶段→P12 |
| §2.1 目标（V1 = 一刀切上线版本 = 全量能力对等） | 不在计划内：跨阶段约束或总述，本计划不单独排任务（计划正文无 §2.1 及其子节的引用） | 路线图 跨阶段→P12 |
| §2.2 非目标 | 不在计划内：跨阶段约束或总述，本计划不单独排任务（计划正文无 §2.2 及其子节的引用） | 路线图 P11（+跨阶段约束） |
| §2.3 反目标（技术上能跑但视为失败） | 计划内（跨阶段约束，本计划遵守）：Task 6 | 路线图 跨阶段 |
| §4.1 部署形态 **[设计方决定]** | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §4.1 及其子节的引用） | 交付归属 P1（+P3） |
| §5.3 运行时并发模型 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §5.3 及其子节的引用） | 交付归属 P1（+P3） |
| §6.3 模型与路由域 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §6.3 及其子节的引用） | 交付归属 P2（+P3） |
| §7 Provider 层 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §7 及其子节的引用） | 交付归属 P3 |
| §7.1 协议族 + 显式桥接 **[设计方决定]** | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §7.1 及其子节的引用） | 交付归属 P3 |
| §7.2 Provider 端口（`litellm-ports::provider`） | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §7.2 及其子节的引用） | 交付归属 P3 |
| §7.3 Provider 覆盖策略 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §7.3 及其子节的引用） | 交付归属 P5（+P3） |
| §7.4 声明式 provider spec | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §7.4 及其子节的引用） | 交付归属 P3 |
| §7.5 网关级桥接矩阵 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §7.5 及其子节的引用） | 交付归属 P3 |
| §8.4 推理管道（app::inference） | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.4 及其子节的引用） | 交付归属 P3 |
| §8.5 响应缓存（app::cache + infra） | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.5 及其子节的引用） | 交付归属 P3（+P9） |
| §8.6 插件扩展点（ports::plugin）**[设计方决定]** | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.6 及其子节的引用） | 交付归属 P3 |
| §8.10 MCP 网关（app::mcp + infra-mcp） | 计划内（引用其他阶段已交付的内容，不在本计划交付）：Task 13、Task 19 | 交付归属 P7 |
| §8.11 管理 API（api-http::admin） | 计划内（引用其他阶段已交付的内容，不在本计划交付）：Task 19 | 交付归属 P10 |
| §8.12 配置与热更新 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.12 及其子节的引用） | 交付归属 P1 |
| §8.13 凭证与 Secret | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.13 及其子节的引用） | 交付归属 P1 |
| §8.14 出站 HTTP | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.14 及其子节的引用） | 交付归属 P1 |
| §8.16 后台任务与选主 | 不在计划内：跨阶段约束或总述，本计划不单独排任务（计划正文无 §8.16 及其子节的引用） | 路线图 P1（跨阶段） |
| §8.19 callback 集成 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.19 及其子节的引用） | 交付归属 P8 |
| §8.20 guardrail 框架 | 计划内（引用其他阶段已交付的内容，不在本计划交付）：Task 11、Task 19、「审查结论」一节 | 交付归属 P8 |
| §8.21 身份与单点登录 **[设计方决定，除注明者外]** | 计划内（引用其他阶段已交付的内容，不在本计划交付）：Task 19 | 交付归属 P6 |
| §8.23 平台功能 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.23 及其子节的引用） | 交付归属 P9 |
| §8.24 智能路由 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.24 及其子节的引用） | 交付归属 P9 |
| §8.25 管理控制台 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.25 及其子节的引用） | 交付归属 P10 |
| §8.26 请求与错误日志 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.26 及其子节的引用） | 交付归属 P10 |
| §8.27 交付物（CLI、部署、扩展） | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.27 及其子节的引用） | 交付归属 P11 |
| §10 非功能需求 **[设计方决定，待基准验证]** | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §10 及其子节的引用） | 交付归属 P0-R（+P12） |
| §13 一刀切上线 | 计划内（引用其他阶段已交付的内容，不在本计划交付）：Task 20 | 交付归属 P12 |
| §13.1 灾备 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §13.1 及其子节的引用） | 交付归属 P12（+P1） |
| §15 风险 | 计划内（跨阶段约束，本计划遵守）：Task 13 | 路线图 跨阶段（P0-R） |
| §16 设计 Review 记录（三轮） | 不在计划内：跨阶段约束或总述，本计划不单独排任务（计划正文无 §16 及其子节的引用） | 路线图 不产生任务 |
| §16.1 原待定事项及其决定 | 不在计划内：跨阶段约束或总述，本计划不单独排任务（计划正文无 §16.1 及其子节的引用） | 路线图 跨阶段 |
| §17 留给实现者的事项 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §17 及其子节的引用） | 交付归属 P0-R |

### 双向审查结论

**核对范围**（2026-12-05，docs-closeout lane）：spec 全部 `##`/`###` 小节；本计划全部 21 个任务标题；上文主表、反向表与本表；路线图对照表的阶段列。

**正向（设计 → 计划）**：主表已覆盖的小节不变；本表补入 37 节，其中计划内 8 节（本阶段交付 0 节、跨阶段约束 3 节、引用其他阶段 5 节），不在计划内 29 节，每节写明原因与归属。计划内各行的归属由引用所在的任务标题或说明节得出，已逐行人工浏览确认引用指向该节；引用在任务以外的说明节（如 Global Constraints、裁定汇总）时记为该节。

**反向（计划 → 设计）**：本计划每个任务标题的编号都出现在对照表的首列或末列（范围写法按"a 至 b"展开后核对），没有无法追溯到设计条目的任务，无超范围项。

**不匹配清单与处理**：
- 无。"不在计划内"的各节在路线图中均归其他阶段，或属跨阶段约束与总述，本计划不承担交付。

结论：双向无未处理项；`~/.claude/hooks/check-plan-traceability.sh` 的 C3、C4 对本计划通过。
