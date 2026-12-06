# P2 认证、准入与计费核心 Implementation Plan

> **收尾勾选（2026-12-05，docs-closeout）**：按审计 `audit-final-2026-12-05.md` §F 判为 DONE 的任务，其步骤复选框已全部勾选；PARTIAL、NOT DONE、WAIVED、BLOCKED 的任务保持未勾选。勾选只表示代码与本机用例已交付，live 验收欠账不由勾选表示，见 `docs/superpowers/live-acceptance-register.md`。

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Call 形态第 1、1a、3、5、6、8、10 步（§4.2）的认证、准入与计费部分在真实 PG/Redis 上成立：virtual key 认证组装 `Principal`；每作用域一个 Lua 脚本完成限流与并发许可；一次计费调用在 PG 中有完整的意图（`billing_operations`）、硬预算预占（`budget_accounts`/`budget_reservations`）、dispatch、结算（`spend_events`/`spend_rollups`/`event_outbox`）、租约恢复、积压隔离、归档与墓碑；租户实体、EndUser 自动创建、key 签发/轮换/领取/吊销与级联矩阵作为 app 用例落地（HTTP 在 P3/P10）；G3 热点账户吞吐在最小准入/结算事务完成后立即测量。

**Architecture:** 纯规则（作用域展开、模型解析顺序、tag 可信性、优先级份额、CostBound 规则表、key 格式与 hash、账户确定性 id、`PartialEvidence → Usage`、角色上限）进 domain，全部 pub 纯函数、100% 覆盖；ports 新增 `billing`、`auth`、`tenancy`、`keys`、`limits`、`end_users`、`idempotency` 模块（trait 方法返回 `impl Future + Send`，与 P1 一致）；infra-postgres 实现每个方法为一个完整事务，事务内语句数受 adr_007 §1 上限约束并以 span 字段可观测；infra-redis 实现每作用域 Lua（算法以 domain 为准，表驱动对照）；app 编排 `Authenticator`、`AdmissionService`、`Billing`、恢复与后台任务、租户与 key 用例。api-http 本阶段不新增路由。`scripts/schema.sql` 继续是唯一 DDL。

**Tech Stack:** P1 已有依赖不变（Rust 1.98.0 edition 2024、sqlx 0.8.6、tokio、redis 1.8.1、moka 0.12.16、jiff、rust_decimal、tracing）。新增：`subtle 2.6`（已在 workspace，常量时间比较）、`rand`（workspace 已有 `0.8`，app 增加依赖以使用 `OsRng` 作为 `SecretRng` 默认实现，R11）、`moka` 的 `future` feature（workspace 当前只开 `sync`，Principal 与 EndUser 缓存为异步回源，Task 19 修改根 `Cargo.toml`）、`base62`（不引入：base62 编码由 domain 手写 62 字符表，见 Task 6）、仅 test-suite：`hdrhistogram 7`（G3 驱动的原始样本分位数用 nearest-rank 自算，HdrHistogram 只做 3 位有效数字的辅助统计，见 Task 9）、`libc`（不引入：`std::process::Child::kill` 在 Unix 上即发送 SIGKILL）。外部服务：本机共享 PostgreSQL 16、Redis 8.x 单节点（命令集限 7.0）；adr_007 基准环境（G3 正式测量，live）。

**Spec:** `docs/superpowers/specs/2026-10-31-rust-rewrite-design.md`（P2 覆盖：§6.1、§6.3、§6.4（UsageEvent、CostBound 规则表）、§8.1（key 格式、缓存、负缓存、bootstrap、管理调用角色来源）、§8.2、§8.7、§8.7.1（`BillingRepo` 全部迁移、租约、恢复、积压隔离、归档、墓碑）、§8.11.3（key 用例与幂等、budget-adjustments 用例）、§8.19.3（业务事务写 `event_outbox`）、§8.24.8（`priority_reservation` 准入判定）、§8.16 的 P2 任务行（分区预创建与清理、billing 恢复、billing 归档、幂等记录清理、key 生命周期、PTU 固定成本分摊）、§9（本阶段表）、§11（计费相关测试行）、§15（账户分片评审触发）、附录 A.3.3、A.3.3.1、A.3.7（virtual key）、A.3.10（#4、#8、#13、#15、#16）、设计 ADR-004/005/010/012/027；§3、§5.2 为约束）。路线图：`docs/superpowers/plans/2026-11-01-rust-rewrite-roadmap.md` 的 P2 节、P1"范围调整"与"P2 交接"、Phase 0 终审转来的 M1/M2/M7、P10 节 Phase 0 Task 19 转来的两条安全约束（Target 取自 DB 行、角色上限，P2 构造推理请求的 Target 同样适用）。性能门槛：`docs/adrs/adr_007_performance_gates_and_benchmark_baseline.md`（G3、§1 语句上限、§5 测量方法、§7 判定规则）。上一阶段：`docs/superpowers/plans/2026-11-01-rust-rewrite-p1-persistence-infra.md`（接口与 Global Constraints 沿用）。参考源（只读）：`/Users/aidenpan/RustroverProjects/litellm`（`main` = `a713ed6bab`），下文以 `REF/` 表示；旧限流器行为以附录 A.3.3.1 的"旧"列为准，不移植其代码。

## Global Constraints

- 工具链 `1.98.0`、edition 2024；**一切 cargo 命令带 `--profile release-fast`**。
- **唯一测试入口** `cargo test --profile release-fast --test test_suite`（package `litellm-test-suite`）；测试只在 `tests/test_suite/`；生产代码无 `#[cfg(test)]`；测试临时目录在 `dist/test_suite/<用例名>/`。本阶段在 test-suite package 增加两个 `[[bin]]`（`billing_probe`、`bench_hot_account`，D10、D2），由集成测试经 `env!("CARGO_BIN_EXE_<name>")` 启动；它们不是第二个测试入口，不含 `#[test]`。
- **test-suite 依赖（R9，沿用 P1 PF3/PF13）**：`tests/test_suite/src/*.rs` 与 `[[bin]]` 用到的 crate 必须在 `[dependencies]`（不是 `[dev-dependencies]`）；本阶段需要移动或新增的（`litellm-domain`、`rust_decimal`、`jiff`、`serde`、`sha2`、`clap`、`hdrhistogram`、`tracing-subscriber`）分别在 Task 1、8、9、11 的 Files 中列出；bin 受 workspace lints 约束（无 unwrap/expect，错误以退出码 1 结束）。
- **不用模拟数据**：PG 与 Redis 一律真实服务（§11）；价格来自真实 `crates/infra-catalog/data/model_prices_and_context_window.json` 经 P1 `upsert_embedded` 激活的版本；限流与预算的输入取设计文档与附录 A.3.3.1 表中的数值。可替换的只有 `Clock`、`IdGen`（§11）。**没有内存版 `BillingRepo`、`RateLimiter` 或任何财务语义的第二份实现**；Redis 降级时的进程内计数器直接调用 domain 函数（§11"算法单一实现"）。G3 驱动中的固定时延"上游"是 adr_007 §4 定义的基准工具，不用于任何正确性验收。
- 每个库 crate 根 `#![deny(warnings)]`、`#![forbid(unsafe_code)]`；`cargo clippy --profile release-fast --workspace --all-targets -- -D warnings`；生产代码禁止 `unwrap/expect/panic!/todo!/unreachable!`、禁止 `let _ = fallible()`、禁止索引切片；无 dead code（自己的改动产生的孤儿同步清理）。
- **SQL**：只用 `sqlx::query!`/`query_as!`/`query_scalar!`（编译期校验）；禁止动态拼接 SQL、禁止 `SELECT *`；离线元数据 `.sqlx/` 入库，门禁 `xtask sqlx-prepare --check`。测试中的故障注入与篡改语句同样写成宏形式。多行批量写一律 `unnest($1::uuid[], …)` 绑定数组，不拼 `VALUES` 列表。分区 DDL 只在 `schema.sql` 的 PL/pgSQL 函数中出现（P1 D22），Rust 静态调用。
- **timestamptz**：沿用 P1 PF6——读 `(extract(epoch from col) * 1000000)::bigint AS "col_us!"`，写 `timestamptz 'epoch' + $n::bigint * interval '1 microsecond'`，转换只经 `litellm_infra_postgres::ids::{ts_to_micros, ts_from_micros}`。**金额**：`numeric` 列 ↔ `rust_decimal::Decimal`（sqlx `rust_decimal` feature 已开），Rust 侧读出后以 `Money::new`（不校验符号；非负由列 CHECK 与 domain 计算保证）或 `Quantity::new`（校验非负，返回 `Result`）构造，不出现 f64（R11）。
- **DDL**：`scripts/schema.sql` 是唯一 DDL（SSOT），无 `migrations/`、不用 `sqlx migrate`，删除重建；顺序固定"先改 `schema.sql` → `xtask db-reset` 重建 dev 库 → 改 Rust → `xtask sqlx-prepare`"；DDL 变更单独提交为 `chore(db): <subject>`，先于依赖它的代码提交（代码与 `.sqlx/` 在其后的提交中；用户 CLAUDE.md 规则）。`schema_meta` hash 随文件自动变化（P1 D10）。
- **分层**（§5.2）：`api-http` 不依赖 ports；`app` 不依赖任何 infra；domain 只依赖 util 与纯库（本阶段新增 `sha2` 给 domain，用于 key hash 与账户确定性 id，纯计算库）；infra 之间只允许依赖 `infra-http`、`infra-cloud-auth`、`infra-secrets`（`infra-redis` 与 `infra-postgres` 互不依赖）；`xtask deps` 零违规。
- **Secret 纪律**：key 明文（`sk-…`）只存在于签发调用的返回值与调用方内存，类型为 `util::secret::SecretValue`（`Debug`/`Display` 打码、`ZeroizeOnDrop`）；绝不进入日志、span 字段、错误文本、`audit_log`、`event_outbox`、`idempotency_keys`、`Debug` 输出。master key 同样。认证失败日志只记 key 前缀（`sk-<prefix8>`）与来源 IP。
- **共享 PG/Redis 安全**：只使用名称匹配 `^litellm_rust_[0-9a-f]{8}_(dev|tpl|t_[0-9a-z]{26})$` 的库；连接只经 `LITELLM_TEST_PG_ADMIN_URL`；Redis 键一律带 `lgwtest:<wstag>:` 前缀，只用 Redis 7.0 已有命令；**绝不终止其他库的后端**——测试中的 `pg_terminate_backend` 必须同时以 `datname = current_database()` 与本用例连接的 `application_name` 过滤（`support::pg::terminate_own_backends`，Task 1）；Redis 只 `CLIENT KILL ID <本用例连接 id>`，禁止 `FLUSHALL`、`CLIENT PAUSE`、`DEBUG`、`CONFIG SET`、`SHUTDOWN`（它们影响共享实例上的其他使用者）。"Redis 清空"类用例只删除本用例前缀下的键（`SCAN MATCH lgwtest:<wstag>:<case>:*` + `UNLINK`）。
- **测试 PG 连接预算**：沿用 P1 PF15（`TestDb::pool()` 2 条、`test_pool_sizes()` 约 6 条）。以下用例组加 `#[serial_test::serial(pg_heavy)]`：`infra_postgres::billing::concurrency::*`、`app::billing::recovery::*`、`app::billing::crash::*`、`app::jobs_p2::*`、`bench::*`、`app::admission::e2e::*`。
- **编译纪律**：迭代期只用 `cargo check --profile release-fast -p <crate>`；每任务红、绿各一次过滤测试；同一时刻只有一个编译（与其他 worktree 共用 `lockf -k` 锁，沿用 P1 流程裁定）；阶段末一次全量 clippy + build + test。
- **提交**：`<type>(<scope>): <subject>` + 空行 + 正文 + 空行 + `Co-Authored-By: Claude Opus 4.6 <noreply@anthropic.com>`；subject 小写开头；只在本地 `feature/rust-rewrite` 提交，不 push。
- `enterprise/` 代码不得阅读或移植；不得引入 Python（`xtask zero-python`）。

**编译次数预算**：代码任务 Task 1–23 每个"红、绿"各一次过滤测试（约 44 次增量编译）；含 `query!` 的任务另跑一次 `xtask sqlx-prepare`（只做 `cargo check`）；Task 9 另有 `cargo build --profile release-fast -p litellm-test-suite --bins` 1 次（基准驱动在基准环境运行前构建）；Task 11 的 `billing_probe` 随测试构建，不另计；Task 23 服务端接线另有 `cargo build --profile release-fast -p litellm-server` 1 次（ServerProcess 测试需要新二进制，P1 D29）；Task 24 不编译；Task 25 全量 clippy 1 + build 1 + test 1 + llvm-cov 1（domain、`app::admission`、`app::billing` 100%）。超出时在该任务提交正文写明原因。

**执行顺序（R11、R2）**：编号保持依赖序，但执行时把只依赖 domain 的 Task 5、6 放到 Task 9 之后，使 G3 尽早测量：1 → 2 → 3 → 4 → 7 → 8 → 9（G3 先测）→ 并行可做 5、6、13、14、15、16、17、19、20 → G3 结论回写后 10 → 11 → 12 → 18 → 21 → 22 → 23 → 24 → 25。Task 8 只依赖 2、3、4、7（不依赖 5、6）；被 G3 门禁暂停的任务见 D2。

## Review Focus

设计隐含、主路径测试不会自然覆盖、最可能伤到使用者的五类情况，已作为测试加入所属任务：

1. **同一组织的并发请求在新周期第一笔时同时建账户行**：多个准入事务同时 `INSERT … ON CONFLICT DO NOTHING` 新周期的 `budget_accounts` 再 `FOR UPDATE`，若插入顺序与加锁顺序不一致会死锁；若账户 id 不确定则两个事务各插一行。期望：账户 id 由自然键确定性生成（D4），插入与加锁同序，64 个并发首笔准入无死锁（SQLSTATE `40P01` 计数 = 0），每个自然键恰一行。→ Task 8 `first_admissions_of_a_new_period_never_deadlock`。
2. **结算 ACK 丢失后，原 worker 重试与恢复任务同时结算同一 operation**：期望只有一次账户转换、一条 `spend_events`、一次 rollup 增量与一行 outbox；后到者得到 `AlreadyFinal` 并按 M2 视为幂等成功返回已有结果。→ Task 11 `ack_loss_replay_and_recovery_race_settle_once`。
3. **Redis 主从切换（连接中断）期间的长流**：并发许可续约失败不得取消在途流；许可 TTL 内续约恢复后无影响；同一时刻的新请求按 `fail_closed` 拒绝（503）而不是放行。→ Task 21 `long_stream_survives_redis_connection_loss`。
4. **策略降额与准入并发**：管理员把 hard_limit 降到"已用 + 预占"之下的同时有准入事务在等账户锁。期望：降额事务与准入事务按同一锁顺序串行化，降额提交后的准入一律 402，已有预占不被撤销，`settled + reserved` 可大于新的 hard_limit 但不再增长。→ Task 10 `lowering_hard_limit_blocks_new_admissions_but_keeps_reservations`。
5. **key 轮换的签发结果丢失**：rotate/claim 提交后响应丢失、调用方以同一 `Idempotency-Key` 重试或并发 claim。期望：最多一次签发、重试返回 409 `secret_already_issued` 与 key id、`idempotency_keys`/`audit_log`/`event_outbox`/日志中无明文；事务回滚时同键可重试。→ Task 16 `claim_is_issued_at_most_once_and_never_persists_plaintext`。

---

## P2 退出条件 → 测试

| 路线图退出条件 | 证明它的测试（任务） |
|---|---|
| 并发竞争最后一份预算 | `infra_postgres::billing::concurrency::last_budget_race_never_overcommits`、`long_input_fallback_and_unknown_cost_cannot_bypass_budget`（Task 8、10） |
| 三个时点 kill -9 | `app::billing::crash::kill_after_reserved_commit_cancels_safely`、`kill_after_dispatched_commit_keeps_uncertain_reservation`、`kill_after_upstream_completion_keeps_uncertain_reservation`（Task 11） |
| ACK 丢失重放 | `app::billing::recovery::ack_loss_replay_and_recovery_race_settle_once`（Task 11）、`app::jobs_p2::replay_after_archive_is_rejected_by_tombstone`（Task 12） |
| 跨月 | `infra_postgres::billing::transitions::settle_never_rederives_period_or_partition`、`admission_period_comes_from_transaction_time`、`later_attempt_uses_root_anchor`（Task 10）、`app::billing::recovery::cross_month_replay_keeps_event_at`（Task 11） |
| EndUser 上限并发 | `app::end_users::concurrent_unknown_users_respect_cap`、`same_identity_never_takes_two_slots`、`default_zero_budget_never_reaches_upstream`（Task 20）、`app::admission::e2e::failed_admission_releases_redis_permits`（Task 21） |
| 自动轮换领取 | `app::keys::pending_claim_survives_restart_and_has_no_secret`、`claim_is_issued_at_most_once_and_never_persists_plaintext`、`rolled_back_issue_can_retry_with_same_key`、`lost_response_recovery_by_revoke_and_reissue`（Task 16、22） |
| 结算依据矩阵四种结局 | `app::billing::settlement_matrix_four_outcomes`（Task 10、11） |
| PG 故障切换在途长流 | 本地：`app::billing::recovery::in_flight_stream_survives_connection_loss_and_settles_with_original_generation`、`taken_over_worker_submits_evidence`（Task 11）；live：`app::billing::live::pg_failover_long_stream`（D11，adr_007 环境） |
| uncertain 积压隔离 | `app::admission::backlog_blocks_only_the_offending_org_on_that_deployment`、`platform_threshold_blocks_deployment_for_all`（Task 11、21） |
| Redis 主从切换长流 | 本地：`app::admission::e2e::long_stream_survives_redis_connection_loss`（Task 21）；live：`app::admission::live::redis_replica_switch_long_stream`（D11，`LITELLM_TEST_REDIS_CLUSTER_URLS`） |
| A.3.3.1 D-* 行为差异 | `infra_redis::limiter_diff::*`（Task 18，逐条用例名见该任务） |
| A.3.7 virtual key | `app::auth::*`（Task 19） |
| G3 先测 | `bench::hot_account_driver_smoke`（本地，工具与语句上限）；基准环境运行报告 `docs/bench/2026-p2-g3-hot-account.md`（Task 9，live） |

§11 测试表中由 P2 负责的其余行：「Redis 清空、PG 中断、PG 安全故障切换」（Task 11、21）、「吊销 key 后 LISTEN 断线重连」的 key 部分（Task 19）、「uncertain 人工核对」的用例层（Task 10；HTTP 与 RBAC 端点在 P10）、「月初零点附近持续写入」（Task 12）、「短图片 URL…硬预算准入」中 CostBound 规则表部分（Task 4；适配器输入在 P3/P5）。

**本地无法测试、推迟到 live 环境的项（D11、D31 式两层退出）**：真实 PG 同步副本故障切换（P12 灾备演练环境或 adr_007 环境）；Redis Cluster 与主从切换（`LITELLM_TEST_REDIS_CLUSTER_URLS`）；G3 的正式测量（adr_007 §2 环境）。本地以可证明的部分代替：终止本用例自己的 PG 后端模拟连接中断、`CLIENT KILL ID` 本用例 Redis 连接模拟切换。

---

## 文件结构

```
/
├── Cargo.toml*                          # workspace 依赖：rand（移入）、hdrhistogram（test-suite）
├── scripts/schema.sql*                  # 本阶段新增表与列（Task 7、13），分区函数（Task 7）
├── crates/
│   ├── domain/src/
│   │   ├── ids.rs*                      # EndUserId、MembershipId（PF4）
│   │   ├── billing/{roles.rs*, settlement.rs*, usage_convert.rs}   # name/FromStr；M1 转换
│   │   ├── limits/{scope.rs*, policy.rs*, account.rs}              # FromStr；RateLimits 扩展；账户确定性 id
│   │   ├── resource.rs*                 # ResourceKind FromStr
│   │   ├── usage/mod.rs*                # Usage::estimated（M7）
│   │   ├── cost/bound.rs                # CostBound 规则表与 UpperBound（§6.4）
│   │   ├── admission/{mod.rs, scopes.rs, models.rs, tags.rs, end_user.rs, priority.rs, headers.rs}
│   │   ├── keys.rs                      # key 格式、hash、轮换规则
│   │   └── authz.rs*                    # 角色上限 role_ceiling_allows
│   ├── ports/src/{lib.rs*, clock.rs*, billing.rs, auth.rs, tenancy.rs, keys.rs, limits.rs, end_users.rs, idempotency.rs, config.rs*}
│   ├── app/src/
│   │   ├── lib.rs*                      # OsSecretRng
│   │   ├── auth/{mod.rs, cache.rs, bootstrap.rs}
│   │   ├── admission/{mod.rs, gate.rs, degrade.rs, backlog.rs}
│   │   ├── billing/{mod.rs, lease.rs, recovery.rs}
│   │   ├── end_users.rs
│   │   ├── admin/{mod.rs, tenancy.rs, cascade.rs, keys.rs}
│   │   └── jobs/{partitions.rs, archive.rs, idempotency_cleanup.rs, key_lifecycle.rs, ptu.rs}
│   ├── infra-postgres/src/{billing/{mod.rs, admit.rs, settle.rs, lease.rs, archive.rs}, tenancy.rs, keys.rs, auth.rs, end_users.rs, idempotency.rs, partitions.rs, snapshot.rs*}
│   └── infra-redis/src/{limiter/{mod.rs, scripts.rs, keys.rs}, lua/{scope_admit.lua, scope_compensate.lua, scope_settle.lua, permit.lua, iterations.lua}}
├── docs/bench/2026-p2-g3-hot-account.md # Task 9 基准环境报告（live 运行后提交）
└── tests/test_suite/
    ├── Cargo.toml*                      # [[bin]] billing_probe、bench_hot_account
    ├── bin/{billing_probe.rs, bench_hot_account.rs}
    ├── src/{lib.rs*, tenant.rs, spans.rs, pg.rs*, redis.rs*}
    └── suite/{domain/{admission.rs, bound.rs, keys.rs, billing_p2.rs}, infra_postgres/{billing/{mod.rs, admit.rs, transitions.rs, concurrency.rs}, tenancy.rs, partitions.rs},
               infra_redis/{limiter.rs, limiter_equivalence.rs, limiter_diff.rs}, app/{auth.rs, admission/{mod.rs, e2e.rs}, billing/{mod.rs, recovery.rs, crash.rs}, end_users.rs, tenancy.rs, cascade.rs, keys.rs, jobs_p2.rs}, bench.rs}
```

依赖边（全部在 §5.2 白名单内）：`domain → util`（+ `sha2`）；`ports → domain, util`；`app → ports, domain, util`；`infra-postgres → ports, domain, util`；`infra-redis → ports, domain, util`（本阶段新增 `domain`：Lua 参数用 domain 类型，§5.2 允许 infra → domain）；`test-suite` 新增 bin 目标依赖已有的 lib 依赖。

## 设计方决定（**[设计方决定]**，用户已授权；均在对应任务中落地，Task 24 回写设计与路线图；adr_022 修订（Amends）adr_007 §G3 的测量方法与时点，R2）

| # | 决定 | 依据 / 理由 | 任务 |
|---|---|---|---|
| D1 | P2 交付 app 层服务（`Authenticator`、`AdmissionService`、`Billing`、租户与 key 用例），**不新增 HTTP 路由**：推理端点在 P3，`/admin/v1` 在 P10。验收通过 app/infra 的公共 API 在真实 PG/Redis 上进行。限流响应头（A.3.3.1 D-H1/D-H2）P2 产出 domain 值 `RateLimitHeaders`（数值与名称），HTTP 写出在 P3；429 响应体文本由 domain `rate_limit_message()` 生成，P3 的 api-http 只做封装 | 路线图 P2 目标"认证、准入与计费部分"；§5.2 api-http 只做协议映射 | 5、19、21 |
| D2 | **G3 先测为事务级驱动**：adr_007 的 G3 在 HTTP 路径上用 k6 测量，而 P2 没有推理端点（P3）。P2 在 Task 8（最小准入/结算事务）之后立即以 test-suite 的 `bench_hot_account` 驱动按 adr_007 §5 的协议（重建库与数据集、校准、120 s 预热、600 s 采样、3 次新状态运行、开环到达、从 50 req/s 起每 120 s 加 25 req/s 的阶梯）直接驱动 `PgBillingRepo` 的 admit → dispatch →（固定时延 50 ms 非流式 / 185 ms 流式，各半）→ settle，测得 `Θ_hot` 与 `Θ_max = 1/(H_adm + H_set)`（`H_adm = 2p + C`、`H_set = 3p + C`，p 与 C 取 adr_007 §3 校准值的 p50），按 adr_007 §7 判定：效率 < 0.7 先修实现，≥ 0.7 且 150 req/s 达不到（完成率 < 0.99 或错误率 > 0.01%）立即发起 §15 账户分片评审，G3 的延迟两项（`Q50/Q99` 上限）含 HTTP 往返项，在 P3 首个端到端路径可运行时由 k6 正式测量（数值不变）。**adr_022 明确修订（Amends: adr_007 §6 G3 与 §7"阻塞 P2 退出"一句）测量方法与时点，按用户的常设授权以 [设计方决定] 直接 Accepted（R2）**。**门禁（按路线图原文"早于在热点账户路径上叠加更多功能…评审结论回写设计后再继续"）**：G3 结论（符合 adr_007 环境的运行报告，及触发时的 §15 评审结论）回写前，暂停全部热点账户路径工作——Task 10、11、12、18、21、22（它们修改或依赖准入/结算事务体、账户锁内语句、或在其上叠加准入步骤）；按依赖图可并行推进的任务为 Task 5、6、13、14、15、16、17、19、20（不改账本事务体；Task 20 的 EndUser 解析已移出准入事务，R1；Task 14 需要的 `refresh_limit_copies` 已移入 Task 8，故不被阻塞）以及 Task 23（服务端接线）中不涉及被暂停任务的部分；被暂停任务所依赖的前置均已在 Task 1–9 完成。基准环境是 live 依赖：未提供时 Task 9 只完成本地冒烟（`environment = non_conforming`，不构成判定），被暂停的任务保持暂停并向用户报告（不跳过） | 路线图 P2"G3 先测"；adr_007 §5/§7；P2 无 HTTP 推理路径；§11"不能测试后降低阈值" | 9、24 |
| D3 | **事务语句结构固定**（adr_007 §1 上限，含 `BEGIN` 不含 `COMMIT`）：准入 = `BEGIN` + S1 写/读 operation（单语句 CTE，含归档表围栏）+ S2 新周期账户 `INSERT … ON CONFLICT DO NOTHING`（按 id 排序）+ S3 `SELECT … FROM budget_accounts WHERE id = ANY($1) ORDER BY id FOR UPDATE`（加锁）+ S4 单语句 CTE（更新 reserved 与策略副本、插入 `budget_reservations`）= 5，加锁后 1；无预算作用域时只有 `BEGIN` + S1 = 2；重复准入在 S1 后直接提交。dispatch = `BEGIN` + 1 条 `UPDATE … RETURNING` = 2。结算 = `BEGIN` + S1 operation `FOR UPDATE` + S2 账户 `FOR UPDATE`（加锁）+ S3 单语句 CTE（账户、reservations、operation 终态、`spend_events`、`spend_rollups`）+ S4 单语句 CTE（`event_outbox` 的 usage/告警行与超额暂停行，R8）= 5，加锁后 2；结算命中已归档 operation 的重放路径 = `BEGIN` + S1 + S1b（`billing_operation_tombstones` 主键查询）= 3，不加账户锁（R9）；同一批次部分已归档、部分仍在主表时 = `BEGIN` + S1 + S1b + 正常结算的 S2、S3、S4 = 6 条，等于 adr_007 结算上限 6（加锁后仍为 2），在上限内（re-review #6）。EndUser 自动创建不在准入事务内（D15，R1），准入没有任何条件性额外语句。每个事务在 span（`billing.admit_txn`、`billing.dispatch_txn`、`billing.settle_txn`）上记录 `db.statements` 与 `db.statements_after_lock`，测试经捕获层断言，G3 驱动报告观测最大值 | adr_007 §1"超过上限即新往返，需要设计评审"；§8.2 锁顺序；§8.7 单事务转换 | 8、9、10、12 |
| D4 | `budget_accounts.id` = `domain::limits::account_id(scope, resource, period_type, period_start)`：自然键的规范文本 `"{scope_kind}|{scope_id}|{resource_kind|-}|{resource_id|-}|{period_type}|{YYYY-MM-DD}"` 的 sha256 前 16 字节作为 UUID（version 位置为 8、variant RFC 4122，即 UUIDv8）；"按主键顺序"由此在插入前即可确定，S2 与 S3 同序 | §8.2"新周期账户行先按主键顺序 INSERT … ON CONFLICT DO NOTHING，再按同一顺序 FOR UPDATE"；随机 id 无法在插入前排序 | 2、7、8 |
| D5 | 账户行携带 `hard_limit`、`soft_limit`、`policy_version`（所属实体的 `version`）副本。准入在锁内比较：快照中的策略版本 > 账户 `policy_version` → S4 同时写入新限额与版本；≤ → 以账户行为准（账户是最新权威）。配置更新（`app::admin::tenancy::update_limit_policy`）在同一事务内锁定该实体当前周期的全部账户（按 id 序）并更新副本与版本；降额到"已用 + 预占"之下时阻止新准入、不撤销已有预占。残余窗口：配置提交后、某实例快照收敛前首次插入新周期账户时会写入旧副本，下一笔来自已收敛实例的准入即更正；快照收敛受 P1 同步期限约束（超期 ready=false 拒绝准入） | §8.2"验证最新策略版本…配置更新也锁定相关账户并更新策略版本" | 8、10、14 |
| D6 | 预算周期锚点：根请求第一个准入事务以 `transaction_timestamp()` 为锚（写入 `billing_operations.period_anchor` 与 `event_at`），同一 `request_id` 之后的 attempt/part/slot 以 `PeriodAnchor::Root` 准入时 S1 读取该请求已存在 operation 的 `period_anchor`（同一语句内子查询，不增加语句），不接受调用方传入的时间；结算只读取 reservation 指向的账户与 operation 的 `event_at`，从不按当前时间重算周期或分区键。PG 时间不可在测试中控制，跨月以结构证明（结算在 `Clock` 位于下月时只触及原账户与原分区）并有一个以 `support::billing::backdate_admitted_operation`（测试侧故障注入，`query!`）把已准入 operation 及其账户移到上月边界的端到端用例 | §6.1、§8.2"周期由准入事务中的 PG 事务时间决定""跨日流和重试在该周期结算"；§8.7"重试保留原 event_at" | 8、10、11 |
| D7 | 租约时间一律用 PG `clock_timestamp()`（避免实例时钟偏差）；`billing.lease_ttl` 默认 600 s、续约间隔 `ttl/5`；配置校验 `lease_ttl > billing.pg_failover_rto`（默认 120 s），否则启动失败（退出码 2，P1 D30）；`dispatch` 设置 `lease_owner = instance_id`、`lease_generation = generation + 1`、`lease_until = clock_timestamp() + ttl`；续约 `UPDATE … WHERE id = ANY($1) AND lease_generation = $g AND state = 'dispatched'`，0 行 → `LeaseLost`（调用方停止续约，结算时以 `submit_evidence` 提交） | §8.7"租约 TTL 必须大于 PG 故障切换 RTO 上限（配置校验强制）" | 11 |
| D8 | billing 恢复是**每个 data-plane/all 实例的本地循环**（每 60 s，不经 JobScheduler 选主），以 `FOR UPDATE SKIP LOCKED LIMIT 100` 领取 `lease_until < clock_timestamp()` 的 reserved/dispatched 行，迁移经 domain `transition(…, LeaseExpired, contract)`，写入带 `lease_generation` CAS。**宽限**：本实例启动后、以及本实例观测到 PG 由不可用恢复为可用后的一个 `lease_ttl` 内（信号源：P1 `ReadinessHandle` 只有 `report()` 与 `watch() -> Receiver<bool>`，不暴露 PG 状态变化，因此新增 `app::ops::pg_health::{PgHealthFeed::new() -> (PgHealthSender, PgHealthReceiver)}`，内部为 `watch::channel<PostgresHealth>`；server 的 `probe_loop` 每次探测后在调用 `ReadinessWriter::set_postgres` 的同时 `send` 该结果（Task 23 接线），`RecoveryLoop` 把 `ProbeFailed(_)`/`SyncReplicationUnavailable(_)` → `Ok` 的转换视为"恢复"，R6），不接管 dispatched（reserved 照常取消）。原 worker 是否已终止的判定（人工释放前置条件）：generation 已被接管且接管后超过一个完整 TTL 未见旧 generation 写入，或旧 `lease_owner` 不在未过期的 `instance_heartbeats` 中（P1 Task 19 `InstanceRegistry::live_instances`） | §8.16"billing 恢复：每分钟，多实例 SKIP LOCKED"；§8.7 宽限窗口与人工释放判定 | 11 |
| D9 | uncertain 积压隔离：`billing_backlog(org_id, deployment_id, uncertain_count)` 计数表在进入/离开 uncertain 的同一事务中增减（结算事务的 S3 CTE、恢复迁移语句内）；阈值 `billing.backlog.org_deployment_threshold` 默认 100、`billing.backlog.platform_deployment_threshold` 默认 1000。准入不在 PG 事务中读取它（不增加语句）：每实例 `BacklogGuard` 每 10 s 从计数表加载"被阻断的 (org, deployment) 与 deployment"集合，准入前在内存判定，越线返回 503 `billing_backlog_exceeded` 并告警事件 `uncertain_backlog`（outbox，P8 投递）。阻断生效延迟 ≤ 10 s，是安全阀而非财务约束 | §8.7"按 (org, deployment) 计数…单个租户不能让全局共享 deployment 对其他租户停用"；adr_007 语句上限 | 11、21 |
| D10 | 崩溃时点测试：test-suite package 的 `[[bin]] billing_probe`（`tests/test_suite/bin/billing_probe.rs`）连接用例库，执行到指定时点（`--stop-after reserved|dispatched|upstream-complete`）后在 stdout 打印 `READY <operation_id>` 并阻塞；测试读到该行后 `Child::kill()`（Unix 上为 SIGKILL）。测试经 `env!("CARGO_BIN_EXE_billing_probe")` 取路径，cargo 随集成测试构建该 bin | §11"故障由进程终止注入"；§5.2 test-suite 不依赖 server，P2 无 server 推理路径 | 11 |
| D11 | 故障切换类 §11 行两层：**本地**以 `support::pg::terminate_own_backends(db, application_name)`（只终止 `datname = current_database()` 且 `application_name` 匹配本用例的后端）模拟 PG 连接中断，以 `RedisClient::connection_id()` + `CLIENT KILL ID` 模拟 Redis 切换；**live**：真实同步副本故障切换（`LITELLM_TEST_PG_FAILOVER_ADMIN_URL` 与运维钩子 `LITELLM_TEST_PG_FAILOVER_CMD`）与 Redis 主从切换（`LITELLM_TEST_REDIS_CLUSTER_URLS` + `LITELLM_TEST_REDIS_FAILOVER_CMD`）按 P1 D2 的 live 规则（`local` 跳过并记 `skipped.tsv`，`release` 失败） | 共享 PG/Redis 安全规则；P1 D2/D31/D36 | 11、21 |
| D12 | Lua 算术与 domain 单一实现：Lua 只做原子封装——按 domain `ratelimit::{rotate, check}` 的同一整数公式（`previous × (L − t) + (current + cost) × L ≤ limit × L`）判定；Redis Lua 数字为 double，因此 domain 增加 `RateLimits` 上限校验：`rpm`、`tpm`、`tpd` ≤ 10_000_000_000、`max_concurrency` ≤ 1_000_000，窗口固定 60 000 ms，使所有中间值 < 2^53 精确；`retry_after` 不在 Lua 中计算——拒绝时脚本返回该计数器的 `(previous, current, elapsed_ms)`，Rust 调 domain `check` 的同一路径得出 `retry_after_ms`。表驱动对照用例在真实 Redis 上逐项比较 domain 与 Lua 的判定 | §11"算法单一实现…Lua 只做原子封装…逐项对照"；路线图 Review Focus 第 4 条 | 2、17 |
| D13 | Redis 键（生产前缀 `lgw:`，测试 `lgwtest:<wstag>:<case>:`，均经 P1 `KeySpace::scoped`）：`rl:{<scope_kind>:<scope_id>}:{rpm|tpm}` 为一个 hash（字段 `w`、`cur`、`prev`），TTL 120 s；`rl:{…}:tpd:<YYYY-MM-DD>`（UTC 日计数），TTL 2 天；`conc:{…}` 为 ZSET（member = request token，score = 到期毫秒）；模型级限额作用域的 tag 为 `{<owner_kind>_mg:<owner_id>:<model_group_id>}`；优先级份额计数 `rl:{mg:<id>}:class:<label>:{rpm|tpm}` 与该 group 计数同 tag；迭代计数 `iter:{<org_id>:<session_id>}`；认证失败 `authfail:{ip:<ip>}`、`authfail_prefix:{prefix:<prefix8>}`（`KeySpace::scoped` 恒生成 `{kind:id}` 形式，执行期回写 Task 17）；上游压力信号 `hs:{deployment:<id>}:fail`（D39） | §9 Redis 键空间；§4.1 Cluster 约束 | 17、19 |
| D14 | model group 准入配置：`model_groups.admission jsonb NOT NULL DEFAULT '{}'`（domain `GroupAdmission { priority_reservation: BTreeMap<String, Decimal>, default_priority: Decimal /*0.25*/, saturation_threshold: Decimal /*0.50*/, default_max_output_tokens: Option<u64> }`，经快照下发）；group 容量 = 已启用 deployment 的 `rpm`/`tpm` 之和（`deployments.rpm`、`deployments.tpm` 新列，可空，任一缺失则该维度容量未知，优先级份额在该维度不执行）；`priority_class` 为 `teams`/`projects`/`api_keys` 列（team 优先于 key），请求头 `x-litellm-priority` 只能降级到 key 允许的集合内且份额不高于基准类（domain `effective_class` 以归一化份额强制，R-ruling）（P2 提供 domain 判定，头解析在 P3） | §8.24.8 准入维度；A.3.3.1 优先级行、D-P1–D-P3 | 5、13、17、18 |
| D15 | **EndUser 自动创建移出准入事务（R1）**：（执行期补充：E-T20-1 语句结构与组织行锁、E-T20-2 继承默认策略 D15-a）独立的短事务 `EndUserRepo::resolve_end_user(org: OrgId, ext: &EndUserRef) -> Result<EndUserRow, EndUserError>`，在 Redis 第 3 步与准入 S1 之前执行（仅当实例缓存与无锁主键查询都未命中时）；返回真实 `EndUserId`，此后 Redis 键、准入批次 `Attribution.end_user`、operation 的 `end_user_id` 与 end_user 预算账户全部使用该 id。准入事务因此始终在 adr_007 的 5 条语句上限内，无条件行例外、无需设计评审。事务体：`BEGIN` + 单语句 CTE——`WITH q AS (SELECT used FROM org_end_user_quota WHERE org_id = $1 FOR UPDATE), ins AS (INSERT INTO end_users … SELECT … FROM q, organizations o WHERE o.id = $1 AND q.used < o.end_user_cap ON CONFLICT (org_id, external_id) DO NOTHING RETURNING id), upd AS (UPDATE org_end_user_quota SET used = used + (SELECT count(*) FROM ins) WHERE org_id = $1) SELECT (SELECT id FROM ins), (SELECT used FROM q)`；返回 id 为空且 `used >= cap` → 同事务写一行 `event_outbox(kind = 'end_user_capacity', dedup_key = 'end_user_capacity:<org>:<UTC 小时>')` 后提交，返回 `EndUserCapacityExceeded`（403；此时尚未取得任何 Redis 许可）；为空且未达上限 → 并发方已创建，同事务再执行一条主键查询取 id（不计数）。该事务只锁配额行，不触及账户锁，与 §8.2 锁顺序 ②（`org_end_user_quota` 在 `budget_accounts` 之前）不冲突：两者不在同一事务。`org_end_user_quota` 行由 `organizations` 插入触发器创建（与 P1 PF12 同一触发器函数）。代价：自动创建的 EndUser 即使随后准入失败也保留（占用名额），与"同一身份不重复占名额"一致，记入审查结论 | §6.1 EndUser 自动创建与锁规则；§8.2 锁顺序 ②；adr_007 §1 | 13、20 |
| D16 | EndUser 读取：实例内 moka 缓存（TTL 60 s，按 `(org_id, external_id)`），未命中一次主键查询；变更（管理用例 `set_end_user_policy`、`block_end_user`）在同一事务 `pg_notify('litellm_end_users', '{"org_id":…,"external_id":…}')`，缓存精确驱逐；LISTEN 复用 P1 监听连接（同一条直连会话再 `LISTEN litellm_end_users`），**按频道分派**（R5）：`PgConfigSubscription::next` 当前把每条通知按 `ConfigNotification::from_payload` 解析、解析失败即 `Lost`（强制全量重载），因此改为按 `notification.channel()` 分派——`litellm_config` 走原路径，`litellm_end_users` 解析为 `EndUserNotification` 并经 `SubscriptionEvent::EndUser(EndUserNotification)` 交给 EndUser 缓存，不触发配置重载、不置 `Lost`；未知频道记 WARN 并忽略。连接断开（`Lost`）时同时清空 EndUser 缓存；EndUser 不进快照、不 bump revision | §6.1"EndUser 策略读取路径"；P1 `listener.rs` 现状 | 20 |
| D17 | Principal 缓存失效按组织：凡影响 Principal 的写（key、team、org、project、membership、grant、ServiceAccount、user 状态）在同一事务 bump 受影响组织的 revision（user 变更 bump 该用户全部 key 与成员关系所在组织），经 P1 `SnapshotHandle::subscribe_invalidations()` 清空这些组织的 Principal 条目（反向索引 `OrgId → BTreeSet<KeyHash>`）；`InvalidationScope::All`（含 LISTEN 断开）清空全部；不做 key 级精确驱逐 | §8.1"无法精确定位时只清空受影响组织"；ADR-016 | 14、16、19 |
| D18 | API key：`sk-<prefix8>-<secret32>`，两段均为 base62（`0-9A-Za-z`）随机字符，由 `ports::clock::SecretRng::fill(&mut [u8])` 的字节按拒绝采样映射（每字节 `< 248` 取 `% 62`，否则丢弃）；hash = `sha256(完整 key 的 UTF-8 字节)`（32 字节，`bytea UNIQUE`）；认证以 hash 走唯一索引查找，取回后以 `subtle::ConstantTimeEq` 再比较一次；不匹配格式的 token 直接 401 且不回源 PG（不进负缓存）。`SecretRng` 默认实现 `app::OsSecretRng`（`rand::rngs::OsRng`），测试也用它（随机性不替换） | §8.1 key 格式与常量时间比较 | 6、16、19 |
| D19 | `grants` 逐阶段增长：P2 只建 `model_group_id` 资源列与 `org_id`/`team_id`/`project_id` 被授予列，`CHECK (num_nonnulls(model_group_id) = 1)` 与 `CHECK (num_nonnulls(org_id, team_id, project_id) = 1)`；后续阶段随资源表增加可空外键列并在同一 `chore(db)` 中把 CHECK 扩展到全部资源列 | §6.1 grants；资源表尚不存在时无法建外键；路线图 Review Focus 第 2 条 | 13、14 |
| D20 | 模型访问：`allowed_models` 存 model group **名字** `text[]`（空 = 继承上级）；解析顺序 ①–③（team 别名、组织私有 exact、已授权全局 exact，含别名）在 P2 落地为 domain `resolve_model_group`；④⑤ 通配 group 与访问组名（`access_groups`）在 P3/P10 扩展同一函数（`ModelGroupRow` 增加 `kind` 时）；交集按解析后的 `ModelGroupId` 计算 | §6.3 解析顺序；§8.4.2.2 匹配规则在 P3 | 5 |
| D21 | `event_outbox` 在 P2 的列：`created_seq bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY`、`event_id uuid UNIQUE`、`kind`（`usage`、`usage_failed`、`budget_alert`、`key_lifecycle`、`admin_audit`、`uncertain_backlog`、`failed_tracking_spend`、`contract_overage`、`end_user_capacity`、`ops`——与 Task 7 DDL 的 CHECK 逐项一致，R10）、`org_id`、`team_id`、`metadata jsonb`（§8.19.4 元数据，无正文）、`payload_ref uuid`（P8 正文引用，P2 恒为 NULL）、`dedup_key text`（唯一部分索引）、`created_at`；`feature_id`、`deferred_unlicensed` 在 P6 加。**真实语义（R10，不承诺"每阈值只触发一次"）**：软预算告警在每次结算中按 `crossed_thresholds(settled_before, settled_after, 当时生效的限额)` 判定，只要该次结算使 settled 从阈值线下方跨到上方就产生一条；阈值线随 `hard_limit`/`soft_limit` 降额与 `adjust_budget`（`adjustments` 提高可用额度）移动，因此同一 `(scope, period, threshold)` 可在降额后（线移到已用额度之下后再次被跨越时）或调整后（线上移后再次被跨越时）**再次**告警；`dedup_key = budget_alert:<scope>:<period>:<threshold>` 只在行仍在 `event_outbox` 时抑制重复（同一时刻并发结算的重复），排序器（P8）搬走后不再约束。**P8 必须承接（required carry）**：把去重迁到 `event_log`（持久唯一约束或等价去重表），并决定"限额变更后再次跨越"是否应告警；在此之前下游可能收到同一阈值的多条告警 | §8.19.3 写入端；§8.2 软预算去重 | 7、10 |
| D22 | `spend_rollups` 主键 `(scope_type, scope_id, period_type, period_start, resource_kind, resource_id, provider)`，`provider NOT NULL`；P2 写入的 scope_type：`key`、`team`、`org`、`project`、`membership`、`end_user`、`tag`（每个生效 tag 一行）；period_type `day` 与 `month`；一次结算的全部 rollup 行在 S3 CTE 的单条 `INSERT … SELECT … ORDER BY <主键> ON CONFLICT DO UPDATE` 中按主键序写入；`MeteredOnly` 只加 `metered_only_cost` 与用量列，不加 `cost`；`requests` 只计 `origin = user` | §8.7 rollup；§9；§8.7.1 计费政策 | 7、8、10 |
| D23 | 分区：`spend_events` 按 `event_at` 月分区 + DEFAULT；`billing_operations_archive` 按 `request_month`（`request_id` ULID 时间戳所在 UTC 月）月分区，主键 `(request_month, operation_id)`、唯一 `(request_month, request_id, attempt_index, part_index, slot)`，准入 S1 与结算的墓碑检查以该月份裁剪到单分区。预创建任务（每日）：两表各提前 3 个月；清理任务（每日）：`cutoff = least(now − spend_events.retention（默认 13 个月）, 最早未终态 operation 的 event_at 所在月初)`，经 `litellm_drop_partitions_before('spend_events', cutoff)` DETACH + DROP；可选 `spend_events_max_bytes` 在同一任务内从最旧分区起删除直到不超出、同样不越过 cutoff；DEFAULT 分区有行即 ERROR 日志 `partition_default_has_rows` 并发 `ops` 告警事件 | §8.16 分区预创建/清理；§8.7.1 墓碑与"未决分区不得清理"；P1 D22 | 7、12 |
| D24 | CostBound 规则表（§6.4）在 domain 实现为 `cost::bound::unit_upper_bound(unit, &BoundInputs) -> Result<Quantity, Unboundable>` 与 `price_upper_bound(prices, &UnitBounds, ctx) -> Result<UpperBound, Unboundable>`（off-peak 不降价：取非 off-peak 价，与 §6.4 一致）；P2 只交付规则与价格乘法，各适配器给出 `BoundInputs`（精确计数、tokenizer、容器头时长等）在 P3/P5。**D24-a [设计方决定]**：`BoundUnit` 覆盖 `Usage` 全部 token 字段与全部 `ServiceUnit` 种类；共享同一上游上限的 token 组把整个上限记在组内最贵的计量上（`token_bound_usage`，最贵 = 对每个候选分配用 `price_upper_bound` 计价取最高（按请求服务档与输入总量决定的价格带，平局取第一个））：输出 = text + reasoning（请求允许该模态时再加 audio/image 输出 token）共享 `output_cap × n`，输入 = uncached + cache_write 共享 `input_tokens`，cache_read 只会降低费用、按 0 界定。**D24-b**：`BoundUnit::ServerToolCalls` 对 server tool fail-closed（按 prompt 计价的行每工具 1 次；按 query 计价的行取请求 `server_tool_max_calls`，缺失 `missing_input`）；`AudioIn/ImageIn/VideoIn`、`Citation`、`AudioOutSeconds`、`VideoInSeconds`、`ComputerUseTokensIn/Out`、`DbuTokensIn/Out` 暂无规则，返回 `Unboundable { reason: "no_rule" }`，由 P3/P5 适配器补规则；`Auto` 图片档在入口全部基础档在线单价（分档与扁平 `output_cost_per_image`）中取最高；`Unboundable.unit` 用每个 InputUnit/OutputUnit/Feature 变体的静态标签（不含尺寸等动态载荷）；上界按非 off-peak 价由 `apply_peak`/`Prices::peak_rate` 直接查价，不克隆 `Prices`；`CostError` 按变体映射为 `Unboundable`（overflow/negative/invalid_usage）；`From<Unboundable> for DomainError` 待首个调用方（Task 8 准入）需要时再加 ；路线图 P2 覆盖"CostBound 规则表" | 4 |
| D25 | M1：`domain::billing::partial_usage(e: &PartialEvidence, admitted_prompt: u64) -> Result<Usage, BillingRuleError>`——`observed_input` 为 `None` 时以准入时的 prompt 计数代替（不乘系数），input 记入 `input_uncached`，`ceil(forwarded × factor)` 记入 `output_text`，`usage_source = Estimated`；M2：`app::billing` 对 `BillingOutcome::AlreadyFinal` 一律返回 `Ok(SettleResult::Existing { state, amount })`，其他状态机的 `InvalidTransition` 原样上抛；M7：`Usage::estimated()` 构造器（`usage_source = Estimated`），`ContractEstimated` 结算路径断言 `usage_source == Estimated` | 路线图 Phase 0 终审 M1/M2/M7 | 3、10 |
| D26 | 级联矩阵在 P2 落地的行：删除 Team（有 active key → 409 列数；`cascade=revoke` 同事务吊销 key 与 ServiceAccount 后软删除）、删除 Team/Org 时有未决 operation → 409 列数、删除 Organization（须先删全部 team；软删除组织私有 ModelGroup/Deployment、吊销 grants）、移除团队成员（同事务吊销其在该 team 的 key）、禁用 User（active key → blocked(`owner_disabled`)、pending_claim 吊销、`session_epoch` 递增）、删除全局资源有 grant 引用 → 409、删除 Credential 有 deployment 引用 → 409。软删除依赖 Task 13 为 `model_groups`、`deployments` 增加的 `deleted_at`（快照查询过滤已删除行，R4）。**"删除 Deployment（有 async_pending 作业或 active 托管资源绑定时 409）"整行推迟到 P4**（其判定对象 `async_jobs`、`managed_resource_bindings` 在 P4 建立；P2 不提供 deployment 删除用例，R4）。各行的后续阶段钩子（Responses 不可访问 P4、L2 namespace 作废 P3、延迟 crypto-shred P4、授权服务器 grant 吊销 P6、async/托管资源引用 P4）在 P2 以 `CascadeEffects` 返回值中的"待后续阶段处理"列表表示，不做空实现 | §6.1 级联矩阵 | 15 |
| D27 | key 生命周期默认值：轮换宽限 `keys.rotation_grace` 24 h；领取期限 `keys.claim_window` 7 天；周期自动轮换由 key 的 `rotation_interval`（可空）与 `next_rotation_at` 驱动；`key_lifecycle` 任务每分钟：rotating 且 `grace_until ≤ now` → expired；`expires_at ≤ now` 的 active/blocked → expired；pending_claim 且 `claim_expires_at ≤ now` → expired（旧 key 不变）；`next_rotation_at ≤ now` 且无有效 pending → 建 pending_claim（每前任最多一条，部分唯一索引保证，任务重试不重复）；时间取 `Clock`（业务时间可在测试替换），每个事务以 `fence` 开头 | §6.1 key 轮换；§8.16 key 生命周期；A.3.10 #13 | 16、22 |
| D28 | 幂等：`idempotency_keys(principal_id text, key text, request_sha256 text, completed boolean, resource_id text, response jsonb, created_at, expires_at)`，主键 `(principal_id, key)`；`principal_id` 形如 `user:<ulid>` / `key:<ulid>`；请求摘要 = 规范化 JSON（键排序，剔除 secret 字段）的 sha256；与业务写同一事务；含明文的签发响应只存 `resource_id`；同键不同摘要 → 422 `IdempotencyMismatch`；`completed` 的签发记录重放 → 409 `secret_already_issued` + key id；24 h 过期由"幂等记录清理"（每小时，随 Task 16 交付，R3）删除 | §8.11 幂等；§8.11.3 | 7、16 |
| D29 | bootstrap 状态持久化在单行表 `bootstrap_state(id = 1, initialized_at, initialized_by_user_id)`（行不存在 = `uninitialized`）；`POST /admin/v1/bootstrap` 的用例 `app::auth::bootstrap(master_key, email)` 在一个事务中创建首个 `platform_admin` 用户、`platform-system` team（所属的平台系统组织 `platform-system`）与该行，行已存在 → 409；`initialized` 后 master key 只在 `break_glass = true` 时可用于管理调用（每次写 `audit_log` 与 `admin_audit` outbox 事件），任何时候都不能调用推理 | §8.1 bootstrap 状态机；派生判定（"存在 platform_admin"）会在管理员被全部降级后退回 uninitialized，形成重新 bootstrap 的后门 | 13、19 |
| D30 | system team：bootstrap 创建平台组织 `platform-system` 与其 team `platform-system`；每个组织创建时同事务创建 `org-system` team（`teams.is_system = true`，不可删除、不可加成员）。PTU 固定成本分摊每日 00:15 UTC 为上一 UTC 日结算：对 `ptu_count IS NOT NULL AND cost_per_ptu_per_hour IS NOT NULL` 的 deployment，活跃小时 = `ceil((日末 − max(日初, created_at)) ÷ 1 h)`（deployment 当前 `admin_state = enabled` 时；当前 disabled 记 0 并跳过；不追溯管理态历史），`accrue` 金额 = `ptu_count × cost_per_ptu_per_hour × hours`，`UsageDetail::Service`、`ProvisionedSeconds = hours × 3600`、资源 `(model_group, id)`、basis `ContractEstimated`、`origin = system`，operation 幂等键 = `request_id` 由 `(deployment, day)` 确定性派生：`Ulid::from_parts(该日 00:00Z 的毫秒, derived_id("ptu", [deployment, day]) 的低 80 位)`（时间部分取该日，使 D23 按 request ULID 月份的归档分区正确），失败发 `failed_tracking_spend` 事件 | A.3.10 #8；§8.16 PTU 行 | 13、22 |
| D31 | P2 退出分两层（同 P1 D31）：**核心退出**（P3 入口）= 除 live 组外全部测试通过 + G3 先测有符合 adr_007 环境的结论（D2）；**live 验收**（PG 真实故障切换、Redis 主从切换/Cluster）在凭证与环境到位后以 `LITELLM_TEST_MODE=release` 通过才记"已验收"，此前不阻塞 P3，阻塞 P12 parity | 用户决定"凭证与环境由用户提供"；不用 mock | 25 |
| D32 | ports 层的准入批次不携带 `Principal`：`ports::billing::AdmissionBatch { request_id, anchor: PeriodAnchor, attribution: Attribution, budgets: Vec<BudgetScope>, ops: Vec<OperationSpec> }`（EndUser 已在准入前由 `resolve_end_user` 解析为真实 id，经 `Attribution.end_user` 传入，D15/R1）——app 由 `Principal` 与快照解析出生效的预算作用域（含策略版本）与归属（org/team/project/key/user/end_user/tags），repo 只做事务；设计 §8.18.1 的 `AdmissionBatch { principal, period, ops }` 是 app 层形态，二者由 `app::billing::to_port_batch` 单向转换 | §5.2 infra 不依赖 app；repo 不应理解 Principal 组装规则 | 8 |
| D33 | trait 形态：ports trait 方法返回 `impl Future<Output = …> + Send`（P1 惯例，不引入 async_trait）；设计 §8.18.1 的 `BillingService` 是 app 中的具体类型 `app::billing::Billing<R: BillingRepo>`，`accept_async` 与 async_pending 相关迁移在 P4（需要 `async_jobs` 表）随 `AsyncJobRepo` 加入，P2 的 `BillingRepo` 不预留空方法 | P1 惯例；YAGNI；§8.18.6 在 P4 | 8、10 |
| D34 | Redis 降级：限流作用域可配置 `fail_open`（默认 fail_closed）——Redis `Down`/`Timeout` 时以进程内计数器调用 domain `rotate/check`，限额 = `ceil(limit ÷ live_instances)`（`live_instances` 取 P1 `InstanceRegistry::live_instances(ttl)` 的数量，每 15 s 刷新，最少 1）并告警（WARN `ratelimit_degraded` + `ops` 事件，由 Task 21 编排在走 `LocalLimiter` 时发出；`LocalLimiter` 本身不记日志）；并发许可恒为 fail_closed，只作用于准入（503 `concurrency_unavailable`）；在途续约失败不取消调用；仅涉及可降级功能时实例保持 ready | §8.2 Redis 故障规则 | 17、21 |
| D35 | 认证失败防护：hash 不存在的 key 进入负缓存（TTL 10 s，容量 100 000）；每来源 IP 与每 key 前缀各一个 Redis 计数（`authfail:{ip}`、`authfail_prefix:{prefix8}`，60 s 滑动窗口，复用作用域 Lua），超过 `auth.fail_threshold`（默认每分钟 20 次）返回 429 并不再回源 PG；来源 IP 在 P2 取 socket 对端地址（可信代理头在 P6 §8.21.9 接入同一参数） | §8.1 无效 key 防护 | 19 |
| D36 | 业务时间与租约时间：key 生命周期、claim 期限、宽限期、EndUser 缓存等业务时间取 `Clock`（测试可替换，SQL 以参数传入）；PG 侧租约、周期锚点、`event_at` 取 PG 时间（D6、D7） | §11"只有 Clock/IdGen 可替换"；§6.1 周期由 PG 事务时间决定 | 6、16、22 |
| D37 | 测试租户夹具 `litellm_test_suite::tenant`：Task 7–12 的账本测试以 `query!` 直接插入最小 org/team/key 行（这是测试数据的建立，不是财务语义的第二份实现）；Task 14 之后的用例层测试一律经 `app::admin::tenancy` 用例建租户 | 账本任务先于租户用例（Task 8 必须尽早完成以测 G3） | 1、7、14 |
| D38 | `LimitPolicy` 增加 `resource_rates: BTreeMap<ResourceRef, RateLimits>`（`serde_pairs` 形态，默认空）表达"按 key/team/org/project 的模型级限额"；`RateLimits` 增加 `enforce: Enforce { Always, OnUpstreamPressure }`（默认 Always）与 `count_cache_read: bool`（默认 false）；均为加法变更（P1 D5"只做加法、读新字段的版本先发布"） | A.3.3.1 作用域行、`dynamic` 行、D-T2；§8.2 | 2 |
| D39 | `on_upstream_pressure` 的压力信号：P2 读取 Redis `hs:{deployment}` 的失败计数（键与写入方在 P3 Router），P2 只实现读取与"每分钟 ≥ 1 次即视为有压力"的判定；P3 写入前该信号恒为"无压力"（作用域限额因此不执行），P3 的 `hs` 写入任务中加对照用例。**执行期回写（Task 17）**：失败计数键为 `hs:{deployment:<id>}:fail`，与限流窗口计数同形的 hash（字段 `w`、`cur`、`prev`，分钟滑动窗口，TTL 120 s）；读取经 `RateLimiter::upstream_pressure(deployment)`（`scope_admit` 的只读预检），滑动估计 ≥ 1 次/分钟即有压力；结果经 `AdmitRequest.upstream_pressure` 传入准入。P3 写入方必须按此键名与形状写入 | A.3.3.1 `dynamic` 行；`hs:*` 生产者在 P3 | 17 |

### 控制方裁定（计划审核时）

（计划审核时填写。）

## 预检裁定（执行前）

编写本计划时对照现有代码（初稿：`feature/rust-rewrite` @ `5e95b48bd6`；设计匹配评审轮复核：`/Users/aidenpan/RustroverProjects/litellm/.worktrees/rust-rewrite` HEAD `191ad68e10`，已含 P1 Task 19 与 Task 26）做的冲突扫描。实施以任务正文为准。

| # | 发现 | 裁定 | 修改的任务 / 章节 |
|---|---|---|---|
| PF1 | 初稿时 P1 Task 19、26、27 尚未实现；复核（`191ad68e10`）时 Task 19（`ports::ops::InstanceRegistry::{register, beat, live_instances(ttl) -> Vec<InstanceHeartbeat>, delete_expired(lease, ttl)}`、`app::ops::heartbeat::{HeartbeatLoop::run(registry, heartbeat, snapshot, ready: watch::Receiver<bool>, interval, shutdown), HeartbeatCleanupJob}`、`KekStore` 的 `ActivateOutcome`/`FinishOutcome`、`CredentialRepoError::StaleKek`（P1 D42））与 Task 26（`crates/server`：`startup.rs` 的 `scheduler`、`probe_loop`、`HeartbeatLoop` 接线；test-suite `ServerProcess`）已落地，Task 27（seed）仍未落地 | P2 不消费 seed 与 KEK/凭证接口（`ActivateOutcome`、`FinishOutcome`、`StaleKek` 与 P2 无交集，已核对）；P2 使用的 P1 接口按实际代码书写：`app::ops::readiness::PostgresHealth { Ok, ProbeFailed(String), SyncReplicationUnavailable(String) }`、`ReadinessHandle::{report(), watch() -> Receiver<bool>}`（不提供 PG 状态流，故 Task 11 新增 `PgHealthFeed`）、`SnapshotHandle::is_admissible(&self, now: jiff::Timestamp, deadline: Duration) -> bool`、`litellm_infra_postgres::jobs::fence` 只在 infra 内部使用（app 经 port 方法传 `&LeaderLease`）、`PgConfigSubscription` 当前只处理 `litellm_config`（Task 20 改为按频道分派）、`RedisClient::{eval, connection_id}`；服务端接线为新增的 Task 23（R6、R7） | Task 8、11、12、17、19–23 |
| PF2 | `ScopeKind`、`ResourceKind` 用 `as_str()`（P0），与 P1 D4 的 `name()` 惯例不同 | 不改名（改名会波及 P0/P1 调用点且无收益）；为二者补 `FromStr`，DB 映射只经 `as_str/FromStr` 这一条路径（SSOT） | Task 2 |
| PF3 | `OperationRole`、`AttachedRole`、`ChargePolicy`、`UsageOrigin`、`CredentialSource`、`PartialReason` 无 `name()/FromStr` | 补齐（D4 惯例），并加"`name()` 与 serde 名一致"测试 | Task 2 |
| PF4 | domain 无 `EndUserId`、`MembershipId`（`EndUserRef` 是外部字符串） | 新增两个 ULID id；`EndUserRef` 保留为外部标识 | Task 2 |
| PF5 | `ports::config::{ModelGroupRow, DeploymentRow, OrgRow, TeamRow}` 缺准入所需字段（别名、admission 配置、rpm/tpm、allowed_models、blocked、tags 与 EndUser 设置） | Task 13 扩展这些行类型与 `snapshot.rs` 的查询（加法），P1 的快照测试随之更新 | Task 13 |
| PF6 | `api_keys` 只有 P1 的状态列（P1 D35） | Task 13 增加 hash/prefix/`issued_at`/轮换/归属列与签发 CHECK；`credentials.owner_user_id` 的外键随 `users` 补上（P1 D35） | Task 13 |
| PF7 | xtask 不得依赖 infra-postgres（P1 D10），G3 驱动需要 `PgBillingRepo` | 驱动放 test-suite 的 `[[bin]]`（D2） | Task 9 |
| PF8 | `RateLimits` 无 `enforce`/`count_cache_read`，`LimitPolicy` 无模型级限额 | D38 加法扩展 | Task 2 |
| PF9 | 设计 §8.18.1 的 trait 用 `#[async_trait]` 与 `Arc<dyn …>` | D33：ports 用 `impl Future + Send`，app 用泛型具体类型；P3 组装 `PipelineServices` 时再决定 dyn 包装 | Task 8、21 |
| PF10 | `api_keys.org_id` 与 `team_id` 无一致性约束；`authz::Target` 信任调用方（路线图 P10 carry） | `teams` 增加 `UNIQUE (id, org_id)`，`api_keys`、`projects`、`memberships`、`billing_operations` 以 `(team_id, org_id)` 复合外键引用；app 构造 `Target` 一律取自 DB 行 | Task 7、13、14 |
| PF11 | 设计 §8.18.1 `BillingService::accept_async`、§8.7.1 async_pending 迁移需要 `async_jobs`（P4） | D33：P2 不实现，P4 加 | Task 10 |
| PF12 | adr_007 G3 以 HTTP k6 测量，P2 无推理端点 | D2 | Task 9 |
| PF13 | domain 已有 `limits::check_reservation`、`crossed_thresholds`、`ratelimit::{rotate, check, settle_delta, settle_daily, reserved_tokens}`、`billing::{transition, fencing, classify, partial_billable_tokens}` | 一律复用，不在 infra/app 中重写判定；Lua 按 D12 封装 | Task 8、10、19 |
| PF14 | test-suite 的 `[[bin]]` 会随 `--test test_suite` 一同构建 | 计入编译预算（两个小 bin，复用 lib 依赖）；bin 中禁止 `unwrap/expect`（受 workspace lints 约束，返回 `SupportError` 并以退出码 1 结束） | Task 9、11 |

## 执行期裁定（回写）

（执行中改变设计语义的裁定逐条写入本节，格式同 P1 计划。）

| # | 裁定 | 落地 |
|---|---|---|
| C1（Task 14 审核） | **[设计方决定]** 用户级写入（禁用、改 email、删除）只能由 platform_admin 执行，或对该用户在**全部**组织中的角色逐一通过 `authz::may_manage_member`；P2 的 `create_user` 只允许 platform_admin（组织级用户开通随 SSO/SCIM 在 P6）。租户用例一律先授权再做存在性与归属检查：`org`/`team` 与 DB 行不符 → `Forbidden`；对非平台写入者，缺失行同样报 `Forbidden`（不暴露其他租户的 id 是否存在）；成员关系的限额写入同样经 `may_manage_member` | Task 14（`app::admin::tenancy`）；用户编辑/禁用用例（Task 15 级联、P6/P10）按本条实现；列入设计更正清单（§6.1、§8.11.2） |
| C2（Task 15 审核） | **[设计方决定]** 全局加锁顺序：组织 → team → project → model group → key（级联删除对父行 `FOR UPDATE`、子行写入对父行 `FOR KEY SHARE` 并重查存活，均按此顺序；key 按 id 序加锁）。移除**任一**成员关系（含组织级）同事务吊销该用户在该成员关系作用域内的 live key（组织级 → 该组织内全部 live key），除非该用户的其他成员关系仍覆盖该 key 所在 team/project（S1）。禁用用户时仓储在锁住用户行后重算其组织集合，与用例授权所用集合不同 → `Forbidden`；已禁用用户再次禁用为无操作（不递增 `session_epoch`、不 bump、不审计）。系统组织不可删除（`Validation`） | Task 15（`infra-postgres::tenancy`、`app::admin::cascade`）；Task 16 key 签发/轮换/领取须遵循同一加锁顺序 |
| C3（Task 15 审核，承接） | 「删除全局资源：被 fallback 链引用时拒绝」推迟到 P3/P4（P2 无 fallback 表）；别名指向已删除的 model group 时解析为 `None`、不回退（有意为之）；`CascadeConflict` 映射到 `DomainError::CascadeConflict` 时是否保留 `kind`，在 P3/P10 api 层决定；`ActiveKeys` 计入所有 live key（pending_claim/active/rotating/blocked）与删除 model group 时软删除其 deployment 列入设计更正清单 | P3/P4（fallback）、P3/P10（错误映射）、Task 24（设计更正） |
| E-T17-1 | Task 17 接口加法（审核接受）：`AdmitRequest.upstream_pressure`、`RateLimiter::{upstream_pressure, compensate}`、`ScopeGrant.{rpm_window, rpm_cost, priority: Option<GrantedClass>}`（补偿所需窗口随 grant 携带）、`LimiterError::InvalidRequest`；`hs:{deployment:<id>}:fail` 的形状绑定 P3 写入方（D39）；`authfail` 键形式按 `KeySpace::scoped`（D13）；`ratelimit_degraded` 告警归 Task 21（D34）。出错作用域若 `take_permit`，准入失败时幂等 `ZREM` 其许可；客户端超时但服务端已执行的脚本计数无法识别补偿，其膨胀以窗口（rpm/tpm 两分钟内）或 UTC 日（tpd）为界 | Task 17、21，D13、D34、D39 |
| D27-a（Task 16 审核） | **[设计方决定]** 待领取 key 由 owner 本人领取；有权为该 owner 签发 key 的管理员也可代领：`Action::ClaimKey` 对各角色与 `Write(Keys)` 对齐（member 限 `owner_user == me`，org_admin 经 `org_manages(Keys)`，team_admin、project_admin 在其作用域内），`Keys::claim` 仍以 `check_owner`（`may_manage_member` / ServiceAccount 绑定角色上限）作为代领上限。revoke/block/unblock 同样经 `check_owner`；unblock 不走 owner 本人路径（owner 不能解除对自己 key 的管理员封禁，须由高于 owner 的管理员解除）。幂等摘要覆盖规范化的 `{"op": create|rotate|claim, "target": <key id 或 null>, "body": 请求}`，同一幂等键用于不同目标 → 422。ServiceAccount 绑定角色为 project_admin 时，角色上限按 key 所在 project 判定，无 project 的 key 拒绝 | Task 16（`domain::authz`、`app::admin::keys`）；设计 §6.1 领取两处已回写；Task 24 设计更正清单 |
| E-T16-1（Task 16 审核记录） | F5：每个 ServiceAccount key 均带 `key:claim_self`（§6.1），因此 ServiceAccount 的管理型 key 不能代领同队其他 key——有意为之。F6：claim 在事务内重查 owner、父实体存活与状态，但不在事务内重查调用方自身授权（与 Task 14/15 一致，授权在用例层基于 DB 行完成）。偏差 7：用户 owner 须 active 且有覆盖该 key 所在 team/project 的成员关系，无成员关系的 platform_admin 不能拥有 key。偏差 10：任务写入 `create_pending`/`apply_lifecycle` 只记 `key_lifecycle` outbox 事件，不写 `audit_log`（`apply_lifecycle` 状态变化时 bump 组织 revision）。Task 16 接口偏差 1–12 经审核接受（`KeyWrite`、`KeyError::{Validation, Fenced}`、`KeyRepo::{load, service_account}`、`KeyRequest`/`OwnerRef`、`KeyScope` 持久化名称等，见 task-16-report） | Task 16、19、22、24 |
| E-T20-1（Task 20 审核，D15 补充） | `resolve_end_user` 的语句结构：`BEGIN` + S1（单语句 CTE：先对存活组织行 `FOR KEY SHARE`——READ COMMITTED 下等待后重查 `deleted_at`，并发删除的组织不创建、不计数；再以该 CTE 给出的键对 `org_end_user_quota` 行 `FOR UPDATE`，即 C2 的"组织 → 其配额行"顺序；`used < end_user_cap` 时插入并计数一次）。未插入时：组织不存在或已删除 → `NotFound`（不再查询）；否则 S2 按 `(org_id, external_id)` 查询——**达到上限时同样先查**（同一身份抢最后一个名额的落败方必须得到已有行而非 `CapacityExceeded`），找到即返回且不计数；未找到且 `used >= cap` → S3 写 `end_user_capacity` outbox 行（`dedup_key = end_user_capacity:<org>:<UTC 小时>`）后提交并返回 `CapacityExceeded`。语句数 ≤ 3，告警路径 4；准入事务不变，恒为 5 条以内（R1）。新增 `EndUserError::NotFound`（组织不存在/已删除、`block` 的未知 EndUser）：**Task 21 必须映射**（组织已不存在 → `DomainError::Forbidden`），与 `AutoCreateDisabled` → 403 `Forbidden`、`CapacityExceeded` → `DomainError::EndUserCapacityExceeded` 一并实现 | Task 20（`infra-postgres::end_users`）、Task 21 |
| E-T20-2（D15-a，**[设计方决定]**） | 自动创建的 EndUser 存 `limit_policy = NULL`（继承）；有效策略在使用时计算：`domain::admission::end_user::effective_policy(own, org_default) = own.or(org_default)`，账户策略副本的 `policy_version = end_user.version + organizations.version`（`domain::admission::end_user::policy_version`；两者单调递增，继承 ↔ 显式切换与组织默认值变更都使其增大，准入 S4 据此采纳新副本，D5）。app 侧 `app::end_users::effective_policy(row, &org.org) -> EffectivePolicy { policy, version }` 供 Task 21 构造 end_user 预算/限流作用域。`TenancyRepo::set_limit_policy(LimitTarget::EndUser)` 以写入前后的**有效**策略、按合并版本刷新副本（组织行无锁读取；并发的默认值变更带更高合并版本，由准入采纳）。继承用户没有需单独刷新的显式副本：组织默认值变更的写入方（P10）必须同事务递增 `organizations.version`，现有账户在下一次准入时采纳 | Task 20、Task 21、P10 |
| E-T20-3（Task 20 审核） | `EndUserRepo::block(&self, audit: &AuditEntry, org, ext, blocked)`：同事务写 `audit_log` 与 `admin_audit` outbox（与租户写入共用 `write_audit`）并 `pg_notify('litellm_end_users')`；值未变时不写、不审计、不通知；授权在 app 层（P10 `end-users` 用例） | Task 20、P10 |
| E-T20-4（Task 20 审核） | `EndUserRepo` 不提供 `set_policy`：EndUser 策略的唯一写入方是已有的 `TenancyRepo::set_limit_policy(LimitTarget::EndUser)`（授权、审计、副本刷新），其事务内改为 `pg_notify('litellm_end_users')`（仍不 bump 配置 revision）。`EndUserCache` 先插入再复查 epoch，epoch 变化即失效该键（`evict`/`clear` 先递增 epoch 再失效，覆盖全部交错）；监听器对不可读的 EndUser 通知只记录错误种类与 payload 长度（payload 含外部身份，PII） | Task 20 |
| E-T20-5（承接） | Task 21：达到上限后每个未知身份都要执行一次 `resolve_end_user`（配额行锁 + 一次查询，告警按小时去重）；Task 21 增加按组织的短 TTL"已满额"负缓存，或在其审查结论中明确接受该代价。Task 23：在 `Reloader::run` 之前 spawn `EndUserCache::follow(reloader.end_user_invalidations(), shutdown)`。P10：任何 EndUser 删除必须同事务递减 `org_end_user_quota.used` | Task 21、23、P10 |
| E-T19-1（Task 19 安全审核，D29/D35 补充，**[设计方决定]**） | 来源 IP 的限速标记在 `authenticate`、`authenticate_admin`、`bootstrap` 中**最先**检查（先于解析与任何 master key 比较）；每个格式不符的 token、每次 master key 比较失败（管理路径继续按 virtual key 判定，任何失败计一次；`bootstrap` 的错误 master key 计一次）都计入该 IP。推理入口 `authenticate` **从不**与 master key 比较：master key 形状或非 `sk-` 的 token 与任何错误/未知凭证同为 401（去除 403/401 预言机）；管理路径保留比较（受限速）。`bootstrap(master_key, email, source_ip)` 增加来源 IP。`Authenticator::new` 拒绝短于 32 字符的 master key（`Validation`，`MASTER_KEY_MIN_CHARS`），Task 23 在配置加载时同样校验 | Task 19（`app::auth`）、Task 23、P10 |
| E-T19-2（**[设计方决定]**，覆盖 Task 19 偏差 10） | `authenticate`（推理入口）对缺少 `KeyScope::Inference` 的 key 返回 `Forbidden`（403），不入缓存；缓存命中时再次检查；Task 21 的 `authorize(Inference)` 保留为第二层 | Task 19、21 |
| E-T19-3（D35 细化） | key 前缀的限速标记只作用于回源 PostgreSQL 的路径（正缓存未命中之后）；IP 标记仍最先检查。已缓存的合法 key 在其前缀被攻击时继续可用 | Task 19 |
| E-T19-4（D35 细化） | 认证失败计数在 Redis 出错时改用进程内计数（同一阈值，domain `rotate`/`check` 的分钟滑动窗口，拒绝的命中不计），不 fail-open；多实例时每实例各自计数 | Task 19 |
| E-T19-5（D29 补充） | `bootstrap` 事务的第一条语句是 `pg_advisory_xact_lock(job_lock_key("bootstrap"))`，随后检查 `bootstrap_state`：并发 bootstrap 排队后一律 `Conflict`，不会因 email/组织名唯一冲突得到 `Validation`（无 DDL 变更） | Task 19（`infra-postgres::auth`） |
| E-T19-6（D20 补充） | `EntityFacts.allowed_models` 改为 `domain::admission::scopes::AllowedModels { Inherit, Only(BTreeSet<ModelGroupId>) }`：空名字列表 = `Inherit`；非空列表解析为 `Only`（名字均已失效时为空集 = 不允许任何模型），取代 nil id 哨兵。Task 19 其余偏差（`KeyRecord`/`scope_live`/`team_blocked`、`IdGen` 参数、`AuthConfig.master_key`、`AuthError::{Conflict, Validation}`、`authenticate_admin` 与 `Caller::MasterKey`/`AuditActorKind::MasterKey`、`invalidate_entries_if` 按组织驱逐、本地限速标记、快照落后 → `NotReady`）经审核接受 | Task 5、19、21、24 |
| E-T19-7（承接） | Task 23：在 `Reloader::run` 之前 spawn `Authenticator::run_invalidation`；Task 23/P10：把来源 IP（P2 为 socket 对端地址）接入 `bootstrap` 与两个认证入口，并在配置加载时校验 master key 长度 | Task 23、P10 |
| E-T23-1（Task 23 拆分，**[用户决定：G3 正式测量延后]**） | Task 23 拆为 23a 与 23b。**23a（已实施）**：`[auth]`（`cache_ttl`/`cache_capacity`/`negative_ttl`/`fail_threshold`/`break_glass`，默认值取自 `AuthConfig::default()`；`master_key` 为 `SecretField`：内联值在加载时、`secret://` 引用在 `secrets_kek` 解析后按 `MASTER_KEY_MIN_CHARS` 校验，不足 → 退出码 2、`error_kind = master_key_invalid`、只报键路径 `auth.master_key`）；`Authenticator`（`PgPrincipalRepo` + `RedisLimiter`，本地回退见 E-T19-4）与 `EndUserCache`（TTL 60 s、容量 100 000 为启动常量）在 `backlog_drain` 之后、`Reloader::run` 之前订阅并 spawn `run_invalidation`/`follow`（E-T19-7、E-T20-5），构造失败归 `scheduler` 步骤（例外：`Authenticator` 因 master key 无效而构造失败时归 `secrets_kek` / `master_key_invalid`，见 E-FR-1 N1）；`IdempotencyCleanup` 无条件注册（`admin_only` 由调度器过滤）；启动步骤名不变（P1 D40）。来源 IP 接入 `bootstrap`/`authenticate`/`authenticate_admin` 归 P10（P2 无对应 HTTP 路由，不新建路由）。**23b（G3 结论回写后，与 Task 10、11、12、18、21、22 同步）**：`[billing]`（含 `backlog`、`retention`，`lease_ttl <= pg_failover_rto` → 退出码 2）、`RecoveryLoop`/`BacklogGuard`、`probe_loop` 的 `PgHealthSender::send`、`partition_maintenance`/`billing_archive`/`key_lifecycle`/`ptu_fixed_cost` 注册、`[keys] rotation_grace`/`claim_window`（服务端唯一消费者为 Task 22 `KeyLifecycle { policy: RotationPolicy }`，P10 的 key 路由之前不在 23a 引入），以及本任务 Step 1 中对应的五个用例 | Task 23、P10 |
| E-T10-1（Task 10 接口偏离） | ① `Accrual` 去掉独立 `key`（用 `spec.key`，SSOT），新增 `budgets: Vec<BudgetScope>`；② 新增只读 `BillingRepo::operation_scope(op) -> OperationScope { org, team, project }`，`resolve_as` 由操作行构造授权 Target（R10）；③ `AdmitError::Billing(BillingError)` 只承载 NotFound/InvalidTransition/StaleGeneration（显式映射），新增 `BillingError::{Forbidden, AccountNotFound, Conflict}`（并发重复 accrue → 可重试 Conflict）；④ `Billing::new(repo, instance)`，dispatch/接管使用该 instance；⑤ `Billing` 不持有 Clock：调用方传 `Pricing { prices, adjustments, ctx }`，定价时刻 = 操作 `event_at`，账户/周期/分区不重算（D6）；⑥ `settle()` 只接受 CacheHitSettle/SettleNotInvoked/Settle；⑦ M7 只在 repo 一处强制（contract_estimated 必带估算用量）；⑧ rebound 按账户 id 序逐账户核对限额副本，拒绝降低上界、换价格版本、已终态操作；⑨ `adjust_budget` 不建账户、金额 > 0、理由 1..1000 字符，经共享 `write_audit` 写 `audit_log` + `admin_audit` outbox（org/team 取自 AccountKey 作用域，金额与理由入 metadata）；⑩ 无暂停时 `clear_contract_pause` 为无审计的 no-op；⑪ `bound::exceeds` 按上游上限族比较，不比较 requests 与 server-tool 次数，仅 Authoritative + Metered 合同 + 有 deployment 时判超额 | Task 10、Task 24 |
| E-T10-2（人工核对的范围，**[设计方决定]**） | 人工核对（`resolve_as`/`resolve_not_executed_as`）只作用于 `uncertain` 操作；对 dispatched 操作在接管前即以 InvalidTransition 拒绝、零写入、不递增 generation（防止截断在途结算，审查 M1）。接管的可接受状态规则位于 domain，与 `transition`/`fencing` 同处；P2 只允许从 `uncertain` 接管。dispatched 且租约过期的接管归 Task 11 恢复循环，届时在 domain 规则中扩展。master key 与无属主密钥调用 `resolve_as` 一律 Forbidden（`billing_resolutions.actor_user_id NOT NULL`）。核对为金额仅支持带 deployment 的模型组操作，其他 uncertain 操作（guardrail/tool/service）只能 `resolve_not_executed`；放宽归非 LLM 操作可进入 uncertain 的阶段 | Task 10、Task 11 |
| E-T10-3（价格版本保证的延期项） | P2 无覆盖价格簿：账本拒绝标注为其他价格版本的成本，但不校验调用方传入的 `Prices` 与入场版本一致。引入价格簿的阶段须改为账本/app 按 `PriceVersion` 自行解析价格 | 引入价格簿的阶段 |
| E-T10-4（积压计数一致性） | `billing_backlog` 只在 S3 内增减（D9），减量要求对应增量行存在；Task 11 的恢复（进入/离开 uncertain）必须走同一结算引擎或同样维护计数 | Task 11 |
| E-T11-1（恢复与租约，**[设计方决定]**） | 接管规则在 domain：`TakeOver { Resolution, Recovery { lease_expired } }`，Resolution 只允许 `uncertain`（E-T10-2 不变），Recovery 允许租约过期的 `reserved`/`dispatched`；`admit` 在既有 INSERT 中设置 `lease_until`（admit 仍 5/1）；`LeaseKeeper` 续约本请求的全部操作（含尚为 reserved 的附属操作，按同一 request 限定）；`PgHealthFeed::channel()`；`RecoveryLoop::run` 不取 `registry`/`clock`（租约时间取 PG 时钟、宽限用单调 `Instant`）；当前 PG 健康非 `Ok` 视同宽限；`decide` 仅在呈交世代小于当前世代时提前返回 `StaleGeneration`；`claim_expired` 为建议性认领，世代 CAS 为唯一权威，P2 接受多实例争用；宽限只针对 dispatched（设计原文），租约丢失的 reserved 附属操作由在线网关拒绝派发（失败关闭，Task 21 映射错误）；`uncertain_backlog` outbox 告警归 Task 21；必然失败行（非模型组的价格合同）饥饿问题归 MCP 阶段之前；`worker_is_gone` 的 DB 输入（前任属主、接管时刻）归 P10 | Task 11、Task 21、P10 |
| E-T11-1-P10（`worker_is_gone` 接线，**[设计方决定]**，P10 vector-prompts 通道，2026-12-02，协调者指令"据代码与裁定决定"） | **裁定：接线，不删除。** 依据：E-T10-2 只拒绝对 *dispatched* 的人工核对（"人工核对…只作用于 `uncertain` 操作；对 dispatched 操作在接管前即以 InvalidTransition 拒绝"），并没有让 uncertain 的竞态不可能：E-T11-1 的恢复在宽限后把 dispatched 转 `uncertain`，转换时用 `bump_lease` 接管租约（`lease_owner` 被改写为恢复实例，generation + 1），而被接管的 worker 仍可能在运行并继续调用上游（E-T11-1 自己允许它之后 `submit_evidence`，计划 `recovery::taken_over_worker_submits_evidence`）；此时 `resolve_not_executed` 会在上游仍在执行时释放预占。设计 §8.7 因此要求"人工释放之前必须确认原 worker 已终止"。实现：DDL `billing_operations.taken_over_from`、`taken_over_at`（`bump_lease` 在**第一次**接管时记录前任属主与接管时刻，之后保持，因为 `lease_owner` 会被覆盖）；`BillingOpsRepo::worker_facts`；`worker_is_gone` 改为取 `lease_owner: Option<InstanceId>`（不再取 `ExpiredOp`，它只读该字段）；`WorkerCheck`/`HeartbeatWorkerCheck`（读 `instance_heartbeats`，TTL 取 `[heartbeat] ttl`）；`BillingOpsAdmin::resolve` 对 uncertain 操作在接管前判定，原 worker 未被证明已终止则 409 `state_conflict`，零写入、不递增 generation；心跳表读不出为 503，不当作"已终止"。已知取舍：worker 自己以 `Settle{Unknown}` 转入 uncertain 且从未被接管时，`taken_over_at` 为空，只要其实例仍在心跳内就拒绝，直到实例消失或租约被恢复接管后满一个 TTL（按设计字面，失败关闭） | Task 11、P10 Task 26 |
| E-T18-1（限流差异用例的缺口） | `RedisLimiter::settle` 的窗口与 tpd 日期键只取 Redis `TIME`（D-W2，作为 Task 17 补修）；模型组容量（启用部署之和，任一缺容量 → Unknown）、PTU 容量、D-T3 输出上界链（max_tokens → 组默认 → 上下文容量 → Unboundable）为 domain 纯函数，D-T3/D-P1/D-P2/D-PTU1 用例调用之，Task 21 消费；503/402/400/`limit_is_zero`/`reset_at` 的 HTTP 映射由 Task 21 以具名用例覆盖；D-P4 归 P6，D-BT1/D-BT2 归 P4 | Task 17、Task 18、Task 21 |
| E-T22-1（固定期间计提的期间锚点，**[设计方决定]**，D6/D36 的例外） | 固定成本计提（PTU，按日）由调用方给出期间锚点 = 被计提那一天的 UTC 起点；预算周期与分区按该锚点确定，`event_at` 仍取 PG 时间（D36 不变）。仓库校验锚点不晚于当前 PG 时间且不早于回溯窗口下限，否则 `InvalidBatch`。仅 `Accrual` 适用；admit/settle 仍不接受调用方时间（D6 不变）。PTU 失败日在后续运行中按有界回溯窗口重试（per-day 派生 `request_id` 幂等）；failed_tracking_spend 告警按"每原因每小时"去重并带最老年龄与 provider；`Schedule::DailyAt` 选举后取 `last_started` 之后的首个定点；`create_pending` 前移前任 `next_rotation_at` 一个间隔；`due_keys` 不得被永久跳过的 key 饿死；D30 分摊公式位于 domain | Task 22、Task 24（回写设计 §8.2、§8.7.1） |
| E-T12-1（分区与归档，**[设计方决定]**） | 归档候选按 `terminal_at < LEAST(now − older_than, 保留分区下界)` 并 `ORDER BY terminal_at` 走部分索引（`event_at ≤ terminal_at`），在 jobs 池执行；`PartitionMaintenanceRepo` 增 `report_default_rows`（DEFAULT 分区有行 → ops 告警，按日）与 `sizes`（`max_bytes` 用）；`retention_months: u32` + `Clock`；容量上限删除边界 = min(当月, 最早未决 op 所在月) 再扣除跨月余量，永不删当月；`lock_timeout` 默认 500 ms 常量，23b 改为配置；**不变量**：任何重放/补算的 request id 时间不得早于 `now − older_than`（归档与同键 admit/accrue 重叠时会重新插入），因此 PTU 回溯窗口必须小于 `older_than`（Task 22 校验配置），P3 request_id 来源须遵守；23b 启动时在接受流量前同步执行一次 `ensure` | Task 12、Task 22、Task 23b、P3 |
| E-G3-1（G3 正式测量，**[用户决定]** 2026-11-01、2026-11-02） | 2026-11-01 用户选择"先跑冒烟，正式环境以后补"：Task 9 只做本地非一致冒烟（标签 non_conforming，不出结论）；2026-11-02 用户选择"临时解除暂停，继续往下做"：Task 10、11、12、18、21、22、23b、24、25 以本地冒烟为依据继续。adr_007 §2 环境上的正式事务级 G3 测量仍是 **P2 退出前提**；不达标 → §15 账户分片评审，相关任务可能返工。含 HTTP 项的延迟门槛在 P3 以 k6 测量，不达标阻塞 P3 退出与切换（**[设计方决定]**，adr_022） | Task 9、Task 24、Task 25、P3 |
| E-T24-1（Task 24 拆分与遗留，**[设计方决定]**） | Task 24 拆为第一部分（ADR 017–022、截至 Task 22 的全部裁定回写设计、路线图、附录 A.3.3.1 映射；提交 9657b33c9c）与第二部分（Task 21、23b 的裁定与依赖其测试的附录行，共 13 项 TODO，见 task-24-report）；adr_007 正文不改，仅在状态行下加一行由 adr_022 修订的指引；PTU 计提沿用 `EndpointFamily::Chat`，是否引入 Provisioned 族归 P3 定价 | Task 24、P3 |
| E-T21-1（准入编排接口，**[设计方决定]**） | ① `CallPlan.end_user: RequestIdentities`，EndUser 在 `admit` 内、全部非 end-user 检查之后解析，调用方不预先解析；② `AdmissionFailure` 增 `Forbidden`/`TagNotAllowed`/`PtuShareExceeded`/`RateLimiterUnavailable`/`LeaseLost`/`InvalidPlan`，`BacklogBlocked`/`Unboundable` 带原因；503 类别 = `unavailable()`（Backlog/Concurrency/RateLimiter/Persistence/NotReady/LeaseLost）；`InvalidPlan` 为调用方缺陷（P3 映射 500 并记 ERROR）；`code()` 为 P3 错误码唯一来源；③ 429 载荷装箱 `RateLimited(Box<RateLimitRejection>)`，`reset_at` = 拒绝时刻 + `retry_after`，`limit_is_zero` 时两者为 `None`、`code = limit_is_zero`；④ 过期实体与 blocked 同为 403，`code()` 区分 `expired`/`blocked`；删除的 org 与 team 同为 `Forbidden` | Task 21、P3 |
| E-T21-2（限流降级开关） | P2 的 `fail_open` 为网关级配置（`[ratelimit] fail_open`，默认 false，23b 接线），对全部限流作用域生效；作用域级配置需扩展 `LimitPolicy`，推迟到出现需求的阶段（设计 §8.2/D34 更正）；并发许可恒 fail_closed；`ratelimit_degraded` WARN 每服务每分钟至多一次，`ops` outbox 每实例每小时一行 | Task 21、Task 23b |
| E-T21-3（ports 增量） | `AdmitError::TeamDeleted`（S1 内 `team_live FOR KEY SHARE` 重查，admit 仍 5/1，映射 `Blocked(team)`）；`BillingRepo::alert(AdmissionAlert)` 为单条非事务 INSERT 写 `event_outbox`，`dedup_key = <kind>:<subject>:<PG UTC 小时>`；`AdmissionAlert { UncertainBacklog{org, deployment}, RateLimitDegraded{instance} }`；`uncertain_backlog` 由 BacklogGuard 刷新写入（不在请求路径），实例内存按小时去重只写新主体 | Task 21 |
| E-T21-4（key 级属性，**[设计方决定]**） | `Principal` 携带 key 的 `allowed_tags`、`default_tags`、`end_user_sources`、`priority_class` 与 `membership`（覆盖该 key 的最具体成员关系，D32；ServiceAccount 为 None），由 `PrincipalRepo` 同一查询读出（单一来源）；`admit` 在 Redis 之前调用 `check_request_tags`（未授权/他团队/未注册 tag → `TagNotAllowed`；key 与 team 的 default_tags 总是附加，沿用 Task 5 domain 语义，防止绕过 tag 预算）；EndUser 来源与优先级 class 取 key 级；请求头降级由 P3 填 `CallPlan.requested_class` | Task 21、P3 |
| E-T21-5（输出上界收紧） | **[用户裁定 2026-12-06：ruling 77] 客户端值超过容量改为 400 拒绝，不收紧（只有 group 默认值仍收紧）。** `output_cap` 结果不超过已知 context capacity，预占与上界用收紧值；发往上游的 `max_tokens` 用收紧值还是原值由 P3 parity 用例决定 | Task 21、P3 |
| E-T21-6（续约起点与降级结算） | 并发许可自 Redis 准入成功起由 Ticket 每 TTL/3 续约（覆盖 dispatch 前步骤）；PG 租约自 dispatch 起由 LeaseKeeper 续约，dispatch 前由 `lease_ttl`（默认 600 s，须远大于 dispatch 前最大时延，23b 校验）覆盖，超时 → 恢复取消 → `LeaseLost`（失败关闭）；Redis 准入后即挂 drop 守卫，admit future 被取消时补偿计数并释放许可；`LocalLimiter` 无 settle，降级期间 tpm 保持预占值（保守，以窗口为界） | Task 21、Task 23b |
| E-T23-2（23b 接线，**[设计方决定]**） | `[ratelimit] fail_open` 不在 23b 接线：其唯一读者 `AdmissionService` 在 P2 无调用方，接线会产生无用配置；随 P3 请求路径接线（修订 E-T21-2 的"23b 接线"）。`ptu_count`/`tpm > 0` 由 schema `CHECK (> 0)` 保证，P2 配置文件不承载这两个字段；P10 的部署管理写入须校验。`lease_ttl` 远大于 dispatch 前窗口只做文档说明（P2 无可配置的上界可比较）。归档 `older_than` = 2 × `lease_ttl` + `reconciliation_sla`（无独立配置键）；归档用 `SKIP LOCKED`，不设 `lock_timeout`，仅分区维护的 `lock_timeout` 可配置（默认 500 ms）；`billing.accrual_lookback_days` 单值同时供账本窗口与 PTU 任务；启动时 `postgres` 步骤内同步 `ensure` 分区，失败退出码 4（`partition_ensure_failed`）；恢复循环与 BacklogGuard 只在 data-plane/all 角色启动（均由后台任务集持有，关停时宽限内 join、超时 abort），四个任务在所有角色注册、由调度器按 `admin_only` 选主；`billing.partition_lock_timeout` 为 1 ms–2147483647 ms 整毫秒，`retention.spend_events` 为 1–1200 个月；PG 健康探测测试以 `TestDb::close_to_new_connections`（只对本测试库设 `CONNECTION LIMIT 0` 并终止本角色在该库的连接）制造探测失败，选择此法的理由（sqlx 取连接时会替换失效空闲连接）为阅读默认配置的推断、未实测 | Task 23b、P3、P10 |
| E-T25-1（P2 收尾验证结论，**[设计方决定]**） | 工程门禁全部通过（fmt、clippy、sqlx 检查、构建 0 warning、全量 1604 passed / 0 failed、zero-python、deps；skipped 仅 live 组）。覆盖率：domain 全部 100%（`bound.rs` 汇总计 1 行而逐行视图无未执行行，按工具差异记录）；`app/admission`、`app/billing` 剩余 9 行接受为例外：6 行为含方法调用的 `tracing` 字段表达式（已执行、日志断言覆盖，llvm-cov 不计）、2 行为真实仓库下不可达的任务 panic 处理（保留，删除会改变 panic 时行为）、`gate.rs:78`（限流拒绝后回滚失败需 Redis 调用中途断连，无确定性注入手段）；app 其余文件 ≥ 90%，总行覆盖 88.01%。P2 **核心退出未成立**：正式 G3 测量未做（E-G3-1）；live 验收保持"实现中"（缺 `LITELLM_TEST_PG_FAILOVER_ADMIN_URL`、`LITELLM_TEST_PG_FAILOVER_CMD`、`LITELLM_TEST_REDIS_CLUSTER_URLS`、`LITELLM_TEST_REDIS_FAILOVER_CMD`）。`bench::hot_account_driver_smoke` 在 1 分钟负载 ≥ 35 时会丢请求（errors 0），负载 ≤ 29 时 4 次全通过——门禁运行须在低负载下进行。插桩的 server 子进程把 `.profraw` 写入 `tests/test_suite/`，覆盖率流程需在结束时清理（P3 工具改进：设置 `LLVM_PROFILE_FILE` 到 target 目录） | Task 25、P3 |
| E-P7T19a-1（P2 账本契约变更，**[用户决定，P7 Task 19 的 T19-a]**） | `ports::billing::OperationSpec` 增加 `server: Option<McpServerId>`，工具调用的 operation 带着它所在的 server；`infra-postgres::billing::admit::covers(scope, op)` 对 `scope.resource` 的判定由"等于 `op.resource`"改为"等于 `op.resource`，或等于 `ResourceRef::McpServer(server)`（op 带 server 时）"，主体账户（`resource` 为空）仍计入每个 operation，模型与附属 operation 的规则不变（它们的 `server` 恒为 `None`）。结算沿用预占时记下的账户，所以只有准入处读取该字段，`accrue_in` 的 `covers` 调用不受影响（accrual 的 `server` 为 `None`）。准入的 `pending_tool` 另外把主体链上 `(mcp_server, server_id)` 的预算作用域（`resource_budget_scopes`，只含预算）加入工具调用的作用域。测试：`hard_budget_by_mcp_server_denies_402`、`a_server_budget_reserves_only_its_own_servers_calls`，`covers()` 的两个变异（去掉 server 子句、对任意 server 计入）各由一个测试杀死。 | P7 Task 19、20 |
| E-FR-1（P2 终审裁定，**[设计方决定]**） | ① 限额策略写入（`refresh_copies`/`refresh_limit_copies`）对 owner 与 resource 账户在一条语句内按账户 id 全局排序加锁，与准入/结算一致（M1）；② key 级预算账户与限流作用域按 **key 谱系根**（首个 key 的 id）归属：轮换出的 successor 与 predecessor 共用同一 D4 账户与 `rl:{key:<root>}`，轮换不重置 key 级预算与计数（M2）；③ 签发/轮换 key 时 `allowed_tags`、`default_tags` 必须是 team `allowed_tags` 的子集且在组织已注册（M3）；④ 结算批次按操作各自的世代判定 fencing：未 dispatch 的 reserved 操作以世代 0 判定，不因批次 lease 世代判为 stale；`settle` 释放批次内未 dispatch 的预占（M4）；⑤ `AdmissionService::settle` 遇可重试的 `Persistence` 时保留 ticket 可重试，`LeaseLost` 时转 `submit_evidence`，LeaseKeeper 在结算成功后才停止（M5）；⑥ 恢复与人工结案对无 deployment 的操作与价格契约操作使用通用的按操作行重建的明细；无 deployment 的计量操作进入 uncertain 时计入组织级 backlog；`claim_expired` 对处理失败的行记下次尝试时刻，失败行不得阻塞其他行的恢复（M6，取代 E-T11-1 中"饥饿问题归 MCP 阶段之前"）；⑦ 续约周期由限流器的 permit TTL 与 `BillingConfig.lease_ttl` 推导，单一来源（S1）；⑧ "成员关系覆盖 key" 规则以 domain 函数为唯一定义，SQL 实现以测试对照（S5）；⑨ 后续尝试的预算账户取根的期间锚点、rollup 与分区取 `event_at`，跨期 fallback 允许两者不同（S6，写入 §8.7）；⑩ 推迟：P3 选定唯一的账本编排入口（`Billing` 与 `AdmissionService` 二选一，S2）；P10 在暴露 `adjust_budget`/`clear_contract_pause` 前加 app 层授权（S3）；`limit()` 返回前被取消的 Redis 写入以窗口/许可 TTL 为界接受（S4，同 E-T17-1）；infra 改用 `IdGen` 生成 id 归 P3（N2）。**实施（8e48bc13f4、a3398f634b、ed4819d16d）**：③ 同时在领取时执行（领取为 successor 签发带复制标签的密钥）；⑥ 组织级积压同时阻断该组织无 deployment 的准入（`OrgUnplaced`）并告警，`claim_expired` 按 `COALESCE(recovery_retry_at, lease_until)` 排序；N1 修订 E-T23-1 的步骤归属；②③④⑤⑥⑦⑧ 已回写设计 §6.1、§8.2、§8.7 | P2 终审、P3、P10 |
| E-FR-2（P2 终审复审 R1，**[设计方决定]**） | key 限额是**谱系属性**，唯一存放在谱系根行：`api_keys.limit_policy` 只允许出现在根行（DDL `CHECK (lineage_root_id = id OR limit_policy IS NULL)`），新增根行专用的 `limit_version bigint NOT NULL DEFAULT 1`，与行的 `version` 分离。认证组装 Principal 时按 `lineage_root_id` 读取根行的 `limit_policy` 与 `limit_version`，作为 key 作用域的预算策略与 `policy_version`；轮换、领取不复制限额；`set_state`、级联等状态变更只递增 `version`，不触碰 `limit_version`；`set_limit_policy(LimitTarget::Key)` 写根行（`FOR UPDATE` 串行化同谱系并发写入）并递增 `limit_version`，取代 E-FR-1 ② 中"successor 复制版本、写入取谱系最大版本 + 1"。必测：轮换 → 改 successor 限额 → block/unblock predecessor → 用 predecessor 准入，共享账户仍是修改后的限额；同谱系两 key 并发改限额，两次写入的 `limit_version` 不同且最终副本为后提交者。代价（若错）：key 限额无法按单个 key 区分，与"轮换不重置 key 级预算"的语义一致，接受 | P2 终审 |

---
### Task 1: 测试支撑（span 捕获、自有后端终止、Redis 连接终止、前缀清理）

**Files:**
- Create: `tests/test_suite/src/spans.rs`
- Modify: `tests/test_suite/src/{lib.rs（pub mod spans）, pg.rs, redis.rs}`、`tests/test_suite/Cargo.toml`（`tracing-subscriber` 移到 `[dependencies]`，lib 目标需要）、`tests/test_suite/ENVIRONMENT.md`（P2 新增的 live 变量：`LITELLM_TEST_PG_FAILOVER_ADMIN_URL`、`LITELLM_TEST_PG_FAILOVER_CMD`、`LITELLM_TEST_REDIS_FAILOVER_CMD`、`LITELLM_BENCH_*`，见 Task 9、11、21）
- Test: `tests/test_suite/suite/harness.rs`（追加）

**Interfaces:**
- Consumes: P1 `TestDb`（`name()`、`pool()`）、`TestRedis`（`prefix()`、`connection()`）、`SupportError`
- Produces:
  - `litellm_test_suite::spans::{SpanCapture::install() -> SpanCapture /*线程局部 subscriber guard，捕获 span 关闭时的字段*/, SpanCapture::closed(&self, name: &str) -> Vec<BTreeMap<String, String>>}`
  - `litellm_test_suite::pg::terminate_own_backends(db: &TestDb, application_name: &str) -> Result<u64, SupportError>`：`SELECT count(pg_terminate_backend(pid)) FROM pg_stat_activity WHERE datname = current_database() AND application_name = $1 AND pid <> pg_backend_pid()`（`query_scalar!`）；`current_database()` 必须等于 `db.name()`，否则 `SupportError`（守卫：绝不触及其他库）
  - `litellm_test_suite::redis::{kill_client(redis: &TestRedis, client_id: i64) -> Result<(), SupportError> /*CLIENT KILL ID*/, unlink_case_keys(redis: &TestRedis) -> Result<u64, SupportError> /*SCAN MATCH <prefix>* COUNT 500 + UNLINK，只删本用例前缀*/}`

- [x] **Step 1: 写失败测试**：
  - `harness::span_capture_records_fields`：在 `SpanCapture` 下创建 `tracing::info_span!("billing.admit_txn", db.statements = 5_u64, db.statements_after_lock = 1_u64)` 并关闭 → `closed("billing.admit_txn")` 恰一条，字段 `db.statements = "5"`。
  - `harness::terminate_own_backends_spares_other_databases`：用例库 A、B 各开一条 `application_name = 'p2_term_probe'` 的连接；在 A 上调用 → 返回 1；B 的连接 `SELECT 1` 仍成功；A 的连接下一次查询报连接错误。
  - `harness::kill_client_only_kills_given_connection`：两个 `RedisClient`（同一 `TestRedis` 前缀）取 `connection_id()`，`kill_client(id1)` 后 client2 `ping` 成功、client1 下一次 `eval` 返回 `RedisError::Down`。
  - `harness::unlink_case_keys_keeps_other_prefixes`：写入本用例前缀 3 个键与另一用例前缀 1 个键 → 返回 3，另一键仍存在。
- [x] **Step 2: 运行确认失败**：`cargo test --profile release-fast --test test_suite harness::` → FAIL（未定义）。
- [x] **Step 3: 实现**；`xtask sqlx-prepare`（新增 `query_scalar!`）。
- [x] **Step 4: 运行确认通过** → passed。
- [x] **Step 5: Commit**：`test(test-suite): add span capture and own-resource fault injection helpers`。

---

### Task 2: domain 持久化名、id 与限额值对象补全（PF2/3/4/8，D12、D38，M7）

**Files:**
- Modify: `crates/domain/src/{ids.rs, billing/roles.rs, billing/settlement.rs, limits/scope.rs, limits/policy.rs, limits/mod.rs, resource.rs, usage/mod.rs}`、`crates/domain/Cargo.toml`（`sha2`，供 Task 4–6）
- Create: `crates/domain/src/limits/account.rs`
- Test: `tests/test_suite/suite/domain/billing_p2.rs`；Modify: `suite/domain/mod.rs`

**Interfaces:**
- Consumes: P0/P1 domain（`UnknownVariant`、`define_ulid_id!`、`serde_pairs`、`BudgetPeriod`、`period_start`、`LimitScope`）
- Produces:
  - `ids::{EndUserId, MembershipId}`（`define_ulid_id!`）
  - `OperationRole::name(&self) -> &'static str`（`primary`、`attached`、`storage_accrual`）与 `OperationRole::attached(&self) -> Option<AttachedRole>`；`OperationRole::from_parts(role: &str, attached: Option<&str>) -> Result<OperationRole, UnknownVariant>`；`AttachedRole::name/FromStr`（12 个 snake_case 名）；`ChargePolicy`、`UsageOrigin`、`CredentialSource`、`PartialReason` 的 `name()/FromStr`
  - `impl FromStr for ScopeKind`、`impl FromStr for ResourceKind`（经各自 `as_str`，PF2）；`ResourceRef::from_parts(kind: ResourceKind, id: Ulid) -> ResourceRef`、`ResourceRef::id(&self) -> Ulid`
  - `limits::policy::{Enforce { Always, OnUpstreamPressure }（#[default] Always）, RateLimits { …, #[serde(default)] enforce: Enforce, #[serde(default)] count_cache_read: bool }, LimitPolicy { …, #[serde(default, with = "crate::serde_pairs")] resource_rates: BTreeMap<ResourceRef, RateLimits> }}`；`RateLimits` 反序列化时校验 `rpm/tpm/tpd ≤ RATE_LIMIT_MAX = 10_000_000_000`、`max_concurrency ≤ 1_000_000`（`LimitPolicyError::RateTooLarge { field }`）
  - `BudgetPeriod::name/FromStr`（`day`、`week`、`month`、`total`，`period_type` 列；不另设 `PeriodType`，SSOT）
  - `limits::account::{AccountKey { pub scope: LimitScope, pub period: BudgetPeriod, pub period_start: jiff::civil::Date }, account_id(key: &AccountKey) -> [u8; 16]}`：规范文本见 D4（`AccountKey::canonical(&self) -> String`），取 sha256 前 16 字节，`b[6] = (b[6] & 0x0f) | 0x80`、`b[8] = (b[8] & 0x3f) | 0x80`（UUIDv8 位型）；domain 不依赖 uuid，infra 以 `Uuid::from_bytes` 转换；`limits::account::derived_id(namespace: &str, parts: &[&str]) -> [u8; 16]` 为同一算法的通用形式（`account_id` 与 D30 的 PTU 幂等键共用，唯一实现）
  - `usage::Usage::estimated() -> Usage`（全零、`usage_source = Estimated`，M7）
- [x] **Step 1: 写失败测试**（`suite/domain/billing_p2.rs`）：
  - `role_names_match_serde`：对每个 `OperationRole`（含 12 个 `Attached`）、`ChargePolicy`、`UsageOrigin`（11 个）、`CredentialSource`、`PartialReason`：`name()` 等于 `serde_json::to_value` 的字符串（`Attached(x)` 比对 `attached` + `x.name()`），`FromStr(name())` 往返相等；`FromStr("bogus")` → `UnknownVariant("bogus")`。
  - `scope_and_resource_kinds_parse`：11 个 `ScopeKind`、10 个 `ResourceKind` 的 `as_str` 往返。
  - `rate_limits_extension_is_additive`：P1 形态 JSON `{"rpm":10,"tpm":null,"max_concurrency":2,"tpd":null}` 仍可读，`enforce = Always`、`count_cache_read = false`；`{"rpm":10000000001,…}` → `RateTooLarge { field: "rpm" }`；`resource_rates` 往返为 `[[{"model_group":"<ulid>"}, {...}]]` 数组形态。
  - `account_id_is_deterministic_and_version8`：同一 `AccountKey` 两次相等；`period_start` 改一天则不同；字节 6 高 4 位 = 8、字节 8 高 2 位 = `0b10`；规范文本 = `"team|<ulid>|-|-|month|2026-11-01"`。
  - `usage_estimated_sets_source`：`Usage::estimated().usage_source == UsageSource::Estimated`；`Usage::default().usage_source == UsageSource::Upstream`（M7 断言）。
- [x] **Step 2: 运行确认失败**：`cargo test --profile release-fast --test test_suite domain::billing_p2` → FAIL。
- [x] **Step 3: 实现**。
- [x] **Step 4: 运行确认通过** → passed；`cargo llvm-cov` 留到 Task 25。
- [x] **Step 5: Commit**：`feat(domain): add persisted names, end-user and membership ids, rate limit extensions`。

---

### Task 3: domain 结算用量转换、`UsageEvent` 与终态幂等约定（§6.4，M1、M2，D25）

**Files:**
- Create: `crates/domain/src/billing/usage_convert.rs`、`crates/domain/src/usage/event.rs`（`UsageEvent`）；Modify: `crates/domain/src/usage/mod.rs`；Modify: `crates/domain/src/billing/mod.rs`（`pub use`）
- Test: `tests/test_suite/suite/domain/billing_p2.rs`（追加）

**Interfaces:**
- Consumes: Task 2；P0 `PartialEvidence`、`partial_billable_tokens`、`BillingOutcome`
- Produces:
  - `billing::partial_usage(e: &PartialEvidence, admitted_prompt: u64) -> Result<Usage, BillingRuleError>`：`input = e.observed_input.unwrap_or(admitted_prompt)`（不乘系数）→ `input_uncached`；`output = partial_billable_tokens(e)?.output` → `output_text`；`usage_source = Estimated`；其余字段 0
  - `billing::BillingOutcome::is_already_final(&self) -> bool`
  - `usage::event::UsageEvent`（§6.4"一个类型"）：`{ event_id: EventId, operation_id: OperationId, request_id: RequestId, attempt_index: u16, part_index: u32, slot: Slot, role: OperationRole, origin: UsageOrigin, parent_operation_id: Option<OperationId>, parent_request_id: Option<RequestId>, org: OrgId, team: TeamId, project: Option<ProjectId>, key: Option<ApiKeyId>, user: Option<UserId>, end_user: Option<EndUserId>, tags: Vec<String>, resource: ResourceRef, charge: ChargePolicy, settlement_basis: Option<SettlementBasis>, price_version: PriceVersion, cost: Money, price_missing: bool, status: UsageEventStatus { Settled, Resolved }, detail: UsageDetail, session_id: Option<String>, credential_source: Option<CredentialSource>, event_at: jiff::Timestamp }`（`Serialize/Deserialize`，P1 D5 形态：外部标记、`deny_unknown_fields`、金额为字符串）；它是 `spend_events` 行与 `event_outbox(kind = usage).metadata` 的唯一来源（Task 8 组装一次、两处写入）；`family`、`job_id`、`controls_used` 的取值在 P3/P4 加入（加法变更）
- [x] **Step 1: 写失败测试**：
  - `partial_usage_uses_admitted_prompt_when_input_unreported`（M1）：`observed_input = None`、`forwarded_output = 10`、factor 1.2、`admitted_prompt = 900` → `input_uncached = 900`、`output_text = 12`、`usage_source = Estimated`。
  - `partial_usage_prefers_observed_input`：`observed_input = Some(700)`、`admitted_prompt = 900` → `input_uncached = 700`（Anthropic `message_start` 值优先）。
  - `partial_usage_rounds_output_up`：`forwarded_output = 7`、factor 1.2 → `output_text = 9`（`ceil(8.4)`）。
  - `partial_usage_overflow_is_error`：`forwarded_output = u64::MAX`、factor 1.2 → `Err(TokenOverflow)`。
  - `repeated_terminal_event_is_already_final`（M2）：`transition(Some(Settled), &Settle{Authoritative}, Metered)` → `AlreadyFinal(Settled)` 且 `is_already_final()`；`transition(Some(Cancelled), &Dispatch, Metered)` → `AlreadyFinal(Cancelled)`。
  - `usage_event_serde_shape`：构造一个 `UsageEvent`（`Llm` 明细、`cost = 0.12`）→ JSON 中 `cost` 为字符串 `"0.12"`、`detail` 为 `{"llm": {...}}`、未知字段被拒；往返相等。
- [x] **Step 2: 运行确认失败**：`cargo test --profile release-fast --test test_suite domain::billing_p2` → FAIL。
- [x] **Step 3: 实现**。
- [x] **Step 4: 运行确认通过** → passed。
- [x] **Step 5: Commit**：`feat(domain): convert partial evidence to usage with the admitted prompt count`。

---

### Task 4: domain CostBound 规则表与 `UpperBound`（§6.4，D24）

**Files:**
- Create: `crates/domain/src/cost/bound.rs`；Modify: `crates/domain/src/cost/mod.rs`
- Test: `tests/test_suite/suite/domain/bound.rs`；Modify: `suite/domain/mod.rs`

**Interfaces:**
- Consumes: P0 `cost::{Prices, Meter, apply, PricingContext}`、`usage::{Usage, ServiceUnit}`、`money::{Money, Quantity}`、`error::DomainError::Unboundable`
- Produces:
  - `cost::bound::Unboundable { pub unit: &'static str, pub reason: &'static str }`（`thiserror`）
  - `cost::bound::BoundInputs`（每单位一个可选字段，名称与 §6.4 表一一对应）：`input_tokens: Option<u64>`（精确计数 → tokenizer → 上下文容量，由调用方按优先级给出最终值）、`output_cap: Option<u64>`（下发给上游的上限）、`n: u32`、`image_n`、`image_tier: Option<ImageTierBound /*Exact(size, quality) | Auto*/>`、`image_pixels: Option<(u32, u32)>`、`audio_seconds: Option<Decimal>`、`tts_chars: Option<u64>`、`video_out_seconds: Option<Decimal>`、`ocr_pages: Option<u64>`、`ocr_max_credit_per_page: Option<Decimal>`、`queries: Option<u64>`、`rerank_documents: Option<u64>`、`file_search_max_calls: Option<u64>`、`training_tokens_times_epochs: Option<u64>`、`guardrail_chars: Option<u64>`、`guardrail_unit_chars: Option<u64>`、`guardrail_checks: Option<u64>`、`text_messages: Option<u64>`、`sandbox_max_session_seconds: Option<u64>`、`provisioned_timeout_seconds: Option<Decimal>`、`streaming: bool`
  - `cost::bound::unit_upper_bound(unit: BoundUnit, inp: &BoundInputs) -> Result<Quantity, Unboundable>`（`BoundUnit` = `Usage` 的 token 字段组与 `ServiceUnit` 种类的并集，`StorageGbDays` 返回 `Ok(0)` 并由调用方走 `accrue`）
  - `cost::bound::UpperBound { pub amount: Money, pub units: BTreeMap<Meter, Quantity>, pub price_version: PriceVersion }`（`Serialize/Deserialize`，P1 D5 形态，存入 `billing_operations.bound_units`）
  - `cost::bound::price_upper_bound(prices: &Prices, adjustments: &Adjustments, units: &Usage, ctx: &PricingContext) -> Result<UpperBound, Unboundable>`：以 `apply` 计价，`ctx.at` 取不落入 off-peak 窗口的时刻语义（调用方传入 `PricingContext { at, … }` 时由本函数忽略 off-peak 覆盖层，§6.4"上界按非 off-peak 价"）；`price_missing` 非空 → `Unboundable { unit: <首个缺价 meter>, reason: "price_missing" }`（§6.4"硬预算作用域下该组合在准入时即拒绝"）
- [x] **Step 1: 写失败测试**（表驱动，取值来自 §6.4 CostBound 表）：
  - `token_bound_multiplies_output_by_n`：`input_tokens = 1000`、`output_cap = 256`、`n = 3` → input 1000、output 768。
  - `token_bound_without_output_cap_is_unboundable`：`output_cap = None` → `Unboundable { unit: "output_text", .. }`。
  - `image_auto_tier_takes_highest`：`image_n = 2`、`Auto`，档位价取真实目录 `dall-e-3` 条目 → 数量 2、单价取该条目最高尺寸档。
  - `audio_seconds_fall_back_to_bytes_at_8kbps`：容器头缺失，`bytes = 96_000` → 96 s（`bytes × 8 / 8000`），且受 provider 最大时长 3600 s 截断。
  - `rerank_search_units_ceil_per_hundred`：`documents = 250`、`queries = 2` → `ceil(250/100) × 2 = 6`。
  - `guardrail_units_ceil`：`chars = 2500`、`unit_chars = 1000`、`checks = 3` → 9。
  - `provisioned_streaming_is_unboundable`：`streaming = true` → `Unboundable { unit: "provisioned_seconds", reason: "streaming" }`；非流式 `timeout = 600` → 600。
  - `storage_is_not_reserved`：`StorageGbDays` → `Ok(0)`。
  - `file_search_without_limit_is_unboundable`：`file_search_max_calls = None` → `Unboundable`。
  - `price_bound_ignores_off_peak`：真实目录中带 `off_peak_pricing` 的条目（实现者从 `data/model_prices_and_context_window.json` 选取首个，测试内按名查找并断言该条目确有 off-peak 窗口），`ctx.at` 落在 off-peak 窗口内 → 上界金额等于非 off-peak 价计算值。
  - `price_bound_rejects_missing_price`：真实条目 `gpt-4o` 上 `audio_in = 10`（该条目无音频价）→ `Unboundable { reason: "price_missing" }`。
- [x] **Step 2: 运行确认失败**：`cargo test --profile release-fast --test test_suite domain::bound` → FAIL。
- [x] **Step 3: 实现**。
- [x] **Step 4: 运行确认通过** → passed。
- [x] **Step 5: Commit**：`feat(domain): add cost-bound rules per unit and priced upper bounds`。

---

### Task 5: domain 准入规则（作用域、模型解析、tag、EndUser 来源、优先级份额、限流头，D1、D14、D20）

**Files:**
- Create: `crates/domain/src/admission/{mod.rs, scopes.rs, models.rs, tags.rs, end_user.rs, priority.rs, headers.rs}`；Modify: `crates/domain/src/lib.rs`（`pub mod admission`）
- Test: `tests/test_suite/suite/domain/admission.rs`；Modify: `suite/domain/mod.rs`

**Interfaces:**
- Consumes: Task 2（`LimitPolicy`、`RateLimits`、`ScopeKind`、`LimitScope`、`EndUserId`、`MembershipId`）；P0 `ids`、`ratelimit::{check, LimitCheck, RetryAfter, SlidingCounts, WindowSpec}`、`state::api_key::ApiKeyState`
- Produces:
  - `admission::scopes::{EntityFacts { pub scope: LimitScope, pub policy: Option<LimitPolicy>, pub policy_version: u64, pub blocked: bool, pub expired: bool, pub allowed_models: Option<BTreeSet<ModelGroupId>> }, PrincipalFacts { pub key: EntityFacts, pub project: Option<EntityFacts>, pub team: EntityFacts, pub membership: Option<EntityFacts>, pub org: EntityFacts, pub end_user: Option<EntityFacts>, pub tags: Vec<EntityFacts> }, ScopeRejection { Blocked(LimitScope), Expired(LimitScope), ModelNotAllowed }}`
  - `admission::scopes::admission_scopes(p: &PrincipalFacts, served: ModelGroupId) -> Result<Vec<EffectiveScope>, ScopeRejection>`：顺序固定 `key, project?, team, membership?, org, end_user?, tag*`；任一 blocked/expired → 拒绝；每个实体有 `resource_budgets`/`resource_rates` 中 `ModelGroup(served)` 项时追加对应的模型作用域（`LimitScope::with_resource`）；`EffectiveScope { scope: LimitScope, budget: Option<Budget>, rate: Option<RateLimits>, policy_version: u64 }`
  - `admission::scopes::allowed_models(p: &PrincipalFacts) -> Option<BTreeSet<ModelGroupId>>`：各层非空集合的交集，空值继承上级（`None` = 不限）
  - `admission::models::{ModelCandidate { pub id: ModelGroupId, pub owner_org: Option<OrgId>, pub name: String, pub aliases: Vec<String>, pub granted: bool }, resolve_model_group(requested: &str, team_aliases: &BTreeMap<String, ModelGroupId>, caller_org: OrgId, candidates: &[ModelCandidate]) -> Option<ModelGroupId>}`：顺序 ① team 别名 → ② 本组织私有 exact 名或别名 → ③ `granted` 的全局 exact 名或别名；team 别名命中的目标必须对调用方可见（本组织私有或已授权全局，与 ②/③ 同一判据），否则返回 `None` 且不再落到 ②/③（M1）（D20；④⑤ 在 P3 扩展）
  - `admission::tags::{TagCheck { Accept(Vec<String>), Reject { tag: String } }, check_request_tags(requested: &[String], allowed: &BTreeSet<String>, default_tags: &[String]) -> TagCheck}`：去掉 `!`/`&` 前缀后须在 `allowed` 中，`!tag` 免检且不参与预算；结果 = 请求 tag（不含 `!` 项）∪ default tags，去重排序
  - `admission::end_user::{EndUserSource { Header, BodyUser, AnthropicMetadataUserId, SafetyIdentifier }, DEFAULT_SOURCES: [EndUserSource; 2] = [Header, BodyUser], RequestIdentities { pub header: Option<String>, pub body_user: Option<String>, pub anthropic_user_id: Option<String>, pub safety_identifier: Option<String> }, pick_end_user(sources: &[EndUserSource], ids: &RequestIdentities) -> Option<EndUserRef>}`
  - `admission::priority::{normalize_shares(raw: &BTreeMap<String, Decimal>, default_priority: Decimal) -> BTreeMap<String, Decimal>, saturation(used_scaled: u128, limit: u64, spec: WindowSpec) -> Decimal, class_limit(capacity: u64, share: Decimal) -> u64, effective_class(team: Option<&str>, key: Option<&str>, header: Option<&str>, key_allowed: &BTreeSet<String>, shares: &BTreeMap<String, Decimal>) -> Option<String>}`（权重和 > 1 归一化；`class_limit = floor(capacity × share)`；header 只能降级：仅当 header 类在 `key_allowed` 内、且在归一化 `shares` 中的份额 ≤ 基准类（team 类，否则 key 类，否则 `DEFAULT_CLASS`）的份额时生效，未知类或基准类份额未知则忽略 header）；`admission::priority::{PtuShareExceeded, ptu_share_check(estimate_tokens: u64, ptu_capacity_tpm: u64, share: Decimal) -> Result<(), PtuShareExceeded>}`（`estimate > floor(capacity × share)` → 拒绝，A.3.3.1 PTU 行，400 `request_exceeds_ptu_share`）
  - `admission::headers::{RateLimitHeaders { pub generic: Vec<(String, String)>, pub per_scope: Vec<(String, String)> }, ScopeUsage { pub scope: LimitScope, pub limit_requests: Option<u64>, pub remaining_requests: Option<u64>, pub limit_tokens: Option<u64>, pub remaining_tokens: Option<u64>, pub reset_ms: Option<u64> }, render(usages: &[ScopeUsage], per_scope: bool) -> RateLimitHeaders, v3_scope_name(kind: ScopeKind) -> &'static str, rate_limit_message(scope: &LimitScope, kind: LimitKind, limit: u64, remaining: u64, reset_at: jiff::Timestamp) -> String}`（逐作用域头与 429 文本共用 `scope_name`：v3 名，模型级作用域为 `model_per_<v3>`，文本另附 ` on <resource>`；同名逐作用域头只保留最紧的一个；通用 reset 头为 `<ms>ms`；L1/L2）
- [x] **Step 1: 写失败测试**：
  - `scopes_are_ordered_and_model_scopes_added`：key、team、org 各有策略，team 的 `resource_budgets` 含 `ModelGroup(g)` → 结果顺序 `[key, team, team on model_group g, org]`。
  - `blocked_team_rejects` / `expired_key_rejects`。
  - `allowed_models_intersect_and_inherit`：key `None`、team `{a,b}`、org `{b,c}` → `{b}`；全部 `None` → `None`。
  - `served_group_outside_allowed_is_rejected`：`ModelNotAllowed`。
  - `resolution_order`（表驱动）：同名 `gpt-4o` 同时存在 team 别名 → 别名目标；组织私有与全局同名 → 私有；全局未授权 → `None`；全局已授权 → 全局；别名命中全局 exact 的 `aliases` → 该组。
  - `tags_require_allowed_except_exclusions`：请求 `["prod","!beta","&eu"]`、allowed `{prod, eu}`、default `["team-x"]` → `Accept(["eu","prod","team-x"])`；请求 `["secret"]` → `Reject { tag: "secret" }`。
  - `end_user_defaults_ignore_metadata_user_id`：仅 `anthropic_user_id` 有值、默认来源 → `None`；header 与 body 都有 → header。
  - `priority_shares_normalize_like_v3`（D-P2 的 domain 部分）：`{"high": 0.9}`、default 0.25 → `high = 0.9/1.15 ≈ 0.7826`、`default = 0.2174`（断言到 4 位小数）。
  - `header_can_only_downgrade`（D-P3 domain 部分）：shares `{high 0.6, low 0.2, default 0.2}`：team `high`、header `low`（在 allowed）→ `low`；header `high` 而基准 `low` → 忽略，得 `low`；份额相等 → 生效；未知 header 类 → 忽略；team 与 key 皆无时基准为 `default`。
  - `ptu_share_exceeded`（D-PTU1 domain 部分）：容量 1000、份额 0.25 → 估算 250 通过、251 拒绝。
  - `headers_render_tightest_and_v3_names`（D-H1 domain 部分）：key 剩 5/10、team 剩 2/100 → 通用 `x-ratelimit-remaining-requests: 2`、`x-ratelimit-limit-requests: 100`；逐作用域 `x-ratelimit-api_key-remaining-requests: 5`、`x-ratelimit-team-remaining-requests: 2`；`per_scope = false` 时只有通用头。
  - `rate_limit_message_matches_v3_text`：`"Rate limit exceeded for api_key: <key_id>. Limit type: requests. Current limit: 10, Remaining: 0. Limit resets at: 2026-11-01 00:01:00 UTC"`。
- [x] **Step 2: 运行确认失败**：`cargo test --profile release-fast --test test_suite domain::admission` → FAIL。
- [x] **Step 3: 实现**。
- [x] **Step 4: 运行确认通过** → passed。
- [x] **Step 5: Commit**：`feat(domain): add admission scope expansion, model resolution, tag and priority rules`。

---

### Task 6: domain key 规则与角色上限（§8.1、§6.1，D18、D27，路线图 P10 carry (2)）

**Files:**
- Create: `crates/domain/src/keys.rs`；Modify: `crates/domain/src/{lib.rs, authz.rs}`
- Test: `tests/test_suite/suite/domain/keys.rs`；Modify: `suite/domain/mod.rs`

**Interfaces:**
- Consumes: Task 2；P0 `authz::{Role, RoleScope, RoleGrant}`、`state::api_key::{ApiKeyState, ApiKeyEvent, transition}`
- Produces:
  - `keys::{KeyPrefix([u8; 8]) /*base62 ASCII*/, KeyHash(pub [u8; 32]), ParsedKey { pub prefix: KeyPrefix, pub hash: KeyHash }, KeyFormatError { WrongShape, NotEnoughEntropy }}`；`Cargo.toml` 增加 `subtle`（workspace 已有）
  - `keys::render_key(prefix_bytes: &[u8], secret_bytes: &[u8]) -> Result<(String, KeyPrefix), KeyFormatError>`：输入为 `SecretRng` 产生的原始随机字节，拒绝采样（`b < 248` → `ALPHABET[b % 62]`）直到凑满 8 + 32 个字符，字节不足 → `KeyFormatError::NotEnoughEntropy`（调用方再取字节）；输出 `sk-<8>-<32>`
  - `keys::parse_key(token: &str) -> Result<ParsedKey, KeyFormatError>`：严格匹配 `^sk-[0-9A-Za-z]{8}-[0-9A-Za-z]{32}$`（不用正则库，逐字节判断），hash = `sha256(token)`
  - `keys::hash_matches(stored: &KeyHash, presented: &KeyHash) -> bool`（`subtle::ConstantTimeEq`；domain 依赖 `subtle`，纯库）
  - `keys::RotationPolicy { pub grace: jiff::SignedDuration /*24h*/, pub claim_window: jiff::SignedDuration /*7d*/ }`、`keys::lifecycle_due(state: &ApiKeyState, facts: &KeyTimes, now: Timestamp) -> Option<ApiKeyEvent>`（`KeyTimes { expires_at, grace_until, claim_expires_at, next_rotation_at }`；优先级：rotating 宽限到期 → `GraceElapsed`；pending 领取到期 → `ClaimExpired`；active/blocked 到期 → `Expire`）
  - `authz::role_ceiling_allows(actor: &[RoleGrant], granted: Role, at: &Target) -> bool`（`at` 为与 `authorize` 相同的 DB 加载 `Target`；覆盖按 id 精确匹配：Platform 恒覆盖，Org(o)→`at.org==Some(o)`，Team(t)→`at.team==Some(t)`，Project(p)→`at.project==Some(p)`，且持有的 role/scope 对须合法（与 `grant_allows` 共用 `grant_reaches`）；`granted` 须适配 `at` 的作用域层级（platform 级角色仅限无 org/team/project 的 Target，OrgAdmin 限 org 级，TeamAdmin/Member/Viewer 限 team 级，ProjectAdmin 限 project 级），否则 false；被授予/被修改的角色不高于操作者覆盖该 Target 的最高角色；层级 `PlatformAdmin > OrgAdmin > TeamAdmin > ProjectAdmin > Member > Viewer`，`PlatformViewer`、`BillingAdmin` 只能由 `PlatformAdmin` 授予）；`authz::Role::name/FromStr`（DB 列）
- [x] **Step 1: 写失败测试**：
  - `render_and_parse_round_trip`：固定字节序列（测试内写死 64 字节，含 ≥ 248 的值验证被跳过）→ 渲染结果匹配格式，`parse_key` 得到相同前缀与 `sha256(token)`。
  - `parse_rejects_wrong_shapes`（表驱动）：`sk-abc`、`sk-ABCDEFGH-<31 字符>`、`sk-ABCDEFG!-…`、前后空格、`Bearer sk-…` → `WrongShape`。
  - `rejection_sampling_has_no_modulo_bias_inputs`：字节 248–255 不产生字符；全 255 输入 → `NotEnoughEntropy`。
  - `constant_time_match`：相同 → true；最后一字节不同 → false。
  - `lifecycle_due_priority`（表驱动，`now = 2026-11-01T00:00Z`）：rotating 且 `grace_until = now` → `GraceElapsed`；pending 且 `claim_expires_at < now` → `ClaimExpired`；blocked 且 `expires_at < now` → `Expire`；active 无到期 → `None`。
  - `role_ceiling`（路线图 P10 carry (2)）：TeamAdmin(team T) 授予 `Member@T` → true、授予 `OrgAdmin@org` → false、授予 `TeamAdmin@T2`（其他 team）→ false；OrgAdmin(org O) 授予 `TeamAdmin` 于 Target{org: O, team: T} → true、于 Target{org: O2, team: T} → false（无需调用方断言祖先关系，Target 由 DB 行构造，见 Task 14）、授予 `PlatformViewer` → false；`granted` 与 Target 层级不符（如 team 级 Target 上授予 OrgAdmin、org 级 Target 上授予 PlatformAdmin/Member）→ false；不合法的持有授权（如 OrgAdmin@Team）被忽略；PlatformAdmin 授予 `BillingAdmin` → true。
- [x] **Step 2: 运行确认失败**：`cargo test --profile release-fast --test test_suite domain::keys` → FAIL。
- [x] **Step 3: 实现**。
- [x] **Step 4: 运行确认通过** → passed。
- [x] **Step 5: Commit**：`feat(domain): add api key format, hashing, lifecycle rules and role ceiling`。

---
### Task 7: `schema.sql` 账本表与分区函数（§8.7、§8.7.1、§8.19.3、§9，P1 D22/D32 交接，D3、D4、D21–D23）

**Files:**
- Modify: `scripts/schema.sql`（追加下列 DDL；`teams` 增加 `UNIQUE (id, org_id)`，PF10）
- Create: `crates/infra-postgres/src/partitions.rs`；Modify: `crates/infra-postgres/src/lib.rs`
- Create: `tests/test_suite/src/tenant.rs`（D37：`TenantFixture::insert_org_team_key(pool) -> Result<FixtureIds { org, team, key }, SupportError>`，`query!` 直接插入；Task 13 改为同时写签发列）；Modify: `tests/test_suite/src/lib.rs`
- Test: `tests/test_suite/suite/infra_postgres/partitions.rs`、`suite/infra_postgres/billing/mod.rs`（schema 约束用例）；Modify: `suite/infra_postgres/mod.rs`

**DDL（契约，逐字落地；列顺序可调整，约束不可省略）：**

```sql
-- teams 的 CREATE TABLE 内追加：UNIQUE (id, org_id)（PF10，供复合外键；schema.sql 不用 ALTER）

CREATE TABLE billing_operations (
  id uuid PRIMARY KEY,
  request_id uuid NOT NULL,
  attempt_index integer NOT NULL CHECK (attempt_index BETWEEN 0 AND 65535),
  part_index bigint NOT NULL CHECK (part_index BETWEEN 0 AND 4294967295),
  slot integer NOT NULL CHECK (slot BETWEEN 0 AND 65535),
  role text NOT NULL CHECK (role IN ('primary','attached','storage_accrual')),
  attached_role text CHECK (attached_role IN ('guardrail_pre','guardrail_during','guardrail_post','guardrail_logging',
    'router_classifier','router_embedding','cache_embedding','tool_filter_embedding','compaction','rag_embedding','rag_rerank','rag_vector_search')),
  parent_operation_id uuid,                  -- 逻辑引用，不建外键：父子可能在不同批次归档（Task 12）
  charge_policy text NOT NULL CHECK (charge_policy IN ('billable','metered_only')),
  origin text NOT NULL CHECK (origin IN ('user','router_classifier','router_embedding','compaction','shadow_eval','judge',
    'harness','rag_subcall','estimator','probe','system')),
  settlement_contract text NOT NULL CHECK (settlement_contract IN ('metered','price_contract')),
  state text NOT NULL CHECK (state IN ('reserved','dispatched','async_pending','uncertain','settled','cancelled')),
  settlement_basis text CHECK (settlement_basis IN ('authoritative','proven_zero','contract_estimated','partial_evidence','unknown')),
  resolved_by_resolution boolean NOT NULL DEFAULT false,
  org_id uuid NOT NULL, team_id uuid NOT NULL, project_id uuid, key_id uuid, user_id uuid, end_user_id uuid,
  membership_id uuid,                        -- 实现期回写（Task 8）：结算的 membership rollup 作用域（D22）
  tags text[] NOT NULL DEFAULT '{}',
  tag_ids uuid[] NOT NULL DEFAULT '{}',      -- 实现期回写（Task 8）：与 tags 逐项对应；tag rollup 以 TagId 为 scope_id（名称只在组织内唯一，D22）
  resource_kind text NOT NULL, resource_id uuid NOT NULL, deployment_id uuid REFERENCES deployments (id), provider text,
  catalog_version_id uuid NOT NULL REFERENCES catalog_versions (id),
  overrides_revision bigint NOT NULL REFERENCES price_override_versions (revision),
  upper_bound numeric NOT NULL CHECK (upper_bound >= 0), bound_units jsonb NOT NULL,
  period_anchor timestamptz NOT NULL, event_id uuid NOT NULL UNIQUE, event_at timestamptz NOT NULL,
  lease_owner uuid, lease_generation bigint NOT NULL DEFAULT 0 CHECK (lease_generation >= 0), lease_until timestamptz,
  dispatched_at timestamptz, terminal_at timestamptz,
  settled_amount numeric CHECK (settled_amount >= 0), evidence jsonb, response_saved boolean NOT NULL DEFAULT false,
  async_job_id uuid, session_id text,
  created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
  UNIQUE (request_id, attempt_index, part_index, slot),
  FOREIGN KEY (team_id, org_id) REFERENCES teams (id, org_id),
  CHECK ((role = 'attached') = (attached_role IS NOT NULL)),
  CHECK (cardinality(tag_ids) = cardinality(tags)),
  CHECK (state <> 'settled' OR settlement_basis IS NOT NULL OR resolved_by_resolution),
  CHECK (NOT resolved_by_resolution OR state = 'settled'),
  CHECK ((state IN ('settled','cancelled')) = (terminal_at IS NOT NULL)),
  CHECK (state <> 'dispatched' OR (lease_owner IS NOT NULL AND lease_until IS NOT NULL AND dispatched_at IS NOT NULL))
);
CREATE INDEX billing_operations_hanging ON billing_operations (state, dispatched_at);
CREATE INDEX billing_operations_lease ON billing_operations (lease_until) WHERE state IN ('reserved','dispatched');
CREATE INDEX billing_operations_open_event_at ON billing_operations (event_at) WHERE state NOT IN ('settled','cancelled');
CREATE INDEX billing_operations_terminal ON billing_operations (terminal_at) WHERE state IN ('settled','cancelled');

CREATE TABLE billing_operations_archive (
  request_month date NOT NULL, operation_id uuid NOT NULL, request_id uuid NOT NULL,
  attempt_index integer NOT NULL, part_index bigint NOT NULL, slot integer NOT NULL,
  final_state text NOT NULL CHECK (final_state IN ('settled','cancelled')), terminal_at timestamptz NOT NULL,
  archived_at timestamptz NOT NULL DEFAULT clock_timestamp(),
  PRIMARY KEY (request_month, operation_id),
  UNIQUE (request_month, request_id, attempt_index, part_index, slot)
) PARTITION BY RANGE (request_month);
CREATE TABLE billing_operations_archive_default PARTITION OF billing_operations_archive DEFAULT;
-- 按 operation_id 的墓碑索引（不分区，R9）：结算/证据提交在主表未命中时以主键查它；与归档同事务写入
CREATE TABLE billing_operation_tombstones (
  operation_id uuid PRIMARY KEY, request_month date NOT NULL,
  final_state text NOT NULL CHECK (final_state IN ('settled','cancelled')), settled_amount numeric CHECK (settled_amount >= 0)
);

CREATE TABLE billing_resolutions (
  id uuid PRIMARY KEY, operation_id uuid NOT NULL,   -- 不建外键：operation 归档后核对记录永久保留（§8.7.1）
  decision text NOT NULL CHECK (decision IN ('settled','not_executed')),
  verified_amount numeric CHECK (verified_amount >= 0), evidence jsonb NOT NULL, actor_user_id uuid NOT NULL,
  amount_before numeric NOT NULL, amount_after numeric NOT NULL, created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
  CHECK ((decision = 'settled') = (verified_amount IS NOT NULL))
);

CREATE TABLE budget_accounts (
  id uuid PRIMARY KEY,                       -- domain::limits::account_id（D4）
  scope_kind text NOT NULL CHECK (scope_kind IN ('key','project','team','membership','org','end_user','tag','model_group',
    'agent_session','mcp_server','shadow_eval_job')),
  scope_id text NOT NULL, resource_kind text, resource_id uuid,
  period_type text NOT NULL CHECK (period_type IN ('day','week','month','total')), period_start date NOT NULL,
  hard_limit numeric CHECK (hard_limit >= 0), soft_limit numeric CHECK (soft_limit >= 0), policy_version bigint NOT NULL,
  settled numeric NOT NULL DEFAULT 0 CHECK (settled >= 0), reserved numeric NOT NULL DEFAULT 0 CHECK (reserved >= 0),
  adjustments numeric NOT NULL DEFAULT 0 CHECK (adjustments >= 0),
  created_at timestamptz NOT NULL DEFAULT clock_timestamp(), updated_at timestamptz NOT NULL DEFAULT clock_timestamp(),
  CHECK ((resource_kind IS NULL) = (resource_id IS NULL)),
  UNIQUE NULLS NOT DISTINCT (scope_kind, scope_id, resource_kind, resource_id, period_type, period_start)
);
CREATE TABLE budget_reservations (
  operation_id uuid NOT NULL REFERENCES billing_operations (id), account_id uuid NOT NULL REFERENCES budget_accounts (id),
  amount numeric NOT NULL CHECK (amount >= 0),
  state text NOT NULL DEFAULT 'held' CHECK (state IN ('held','settled','released')),
  settled_amount numeric CHECK (settled_amount >= 0),
  PRIMARY KEY (operation_id, account_id),
  CHECK ((state = 'settled') = (settled_amount IS NOT NULL))
);
CREATE INDEX budget_reservations_account ON budget_reservations (account_id) WHERE state = 'held';
CREATE TABLE budget_adjustments (
  id uuid PRIMARY KEY, account_id uuid NOT NULL REFERENCES budget_accounts (id), amount numeric NOT NULL CHECK (amount > 0),
  reason text NOT NULL CHECK (length(reason) BETWEEN 1 AND 1000), actor_user_id uuid NOT NULL,
  created_at timestamptz NOT NULL DEFAULT clock_timestamp()
);
CREATE TABLE billing_backlog (
  org_id uuid NOT NULL, deployment_id uuid NOT NULL, uncertain_count bigint NOT NULL DEFAULT 0 CHECK (uncertain_count >= 0),
  PRIMARY KEY (org_id, deployment_id)
);
-- 超出目录/契约上界的上游用量（§8.2，R8）：暂停该 deployment 的硬预算准入，直至管理员清除（P2 用例层，HTTP 在 P10）
CREATE TABLE deployment_contract_pauses (
  deployment_id uuid PRIMARY KEY REFERENCES deployments (id), operation_id uuid NOT NULL, meters jsonb NOT NULL,
  paused_at timestamptz NOT NULL DEFAULT clock_timestamp()
);

CREATE TABLE spend_events (
  event_at timestamptz NOT NULL, event_id uuid NOT NULL, operation_id uuid NOT NULL,
  request_id uuid NOT NULL, attempt_index integer NOT NULL, part_index bigint NOT NULL, slot integer NOT NULL,
  role text NOT NULL, attached_role text, origin text NOT NULL, parent_operation_id uuid, parent_request_id uuid,
  org_id uuid NOT NULL, team_id uuid NOT NULL, project_id uuid, key_id uuid, user_id uuid, end_user_id uuid,
  tags text[] NOT NULL DEFAULT '{}',
  resource_kind text NOT NULL, resource_id uuid NOT NULL, deployment_id uuid, provider text,
  charge_policy text NOT NULL, settlement_basis text, status text NOT NULL CHECK (status IN ('settled','resolved')),
  catalog_version_id uuid NOT NULL, overrides_revision bigint NOT NULL,
  cost numeric NOT NULL CHECK (cost >= 0), price_missing boolean NOT NULL,
  detail jsonb NOT NULL, cost_breakdown jsonb NOT NULL, evidence jsonb,
  credential_source text, controls_used jsonb NOT NULL DEFAULT '[]',
  PRIMARY KEY (event_at, event_id)
) PARTITION BY RANGE (event_at);
CREATE TABLE spend_events_default PARTITION OF spend_events DEFAULT;
CREATE INDEX spend_events_request ON spend_events (request_id);
CREATE INDEX spend_events_tags ON spend_events USING gin (tags);

CREATE TABLE spend_rollups (
  scope_type text NOT NULL CHECK (scope_type IN ('key','team','org','project','membership','end_user','tag')),
  scope_id text NOT NULL, period_type text NOT NULL CHECK (period_type IN ('day','month')), period_start date NOT NULL,
  resource_kind text NOT NULL, resource_id uuid NOT NULL, provider text NOT NULL,
  cost numeric NOT NULL DEFAULT 0, metered_only_cost numeric NOT NULL DEFAULT 0,
  input_tokens bigint NOT NULL DEFAULT 0, output_tokens bigint NOT NULL DEFAULT 0,
  cache_read_tokens bigint NOT NULL DEFAULT 0, cache_write_tokens bigint NOT NULL DEFAULT 0, requests bigint NOT NULL DEFAULT 0,
  PRIMARY KEY (scope_type, scope_id, period_type, period_start, resource_kind, resource_id, provider)
);

CREATE TABLE event_outbox (
  created_seq bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY, event_id uuid NOT NULL UNIQUE,
  kind text NOT NULL CHECK (kind IN ('usage','usage_failed','budget_alert','key_lifecycle','admin_audit','uncertain_backlog',
    'failed_tracking_spend','contract_overage','end_user_capacity','ops')),   -- 与 D21 的清单逐项一致（R10）
  org_id uuid, team_id uuid, metadata jsonb NOT NULL, payload_ref uuid, dedup_key text,
  created_at timestamptz NOT NULL DEFAULT clock_timestamp()
);
CREATE UNIQUE INDEX event_outbox_dedup ON event_outbox (dedup_key) WHERE dedup_key IS NOT NULL;

CREATE TABLE idempotency_keys (
  principal_id text NOT NULL, key text NOT NULL CHECK (length(key) BETWEEN 1 AND 255),
  request_sha256 text NOT NULL CHECK (request_sha256 ~ '^[0-9a-f]{64}$'), completed boolean NOT NULL DEFAULT false,
  resource_id text, response jsonb, created_at timestamptz NOT NULL DEFAULT clock_timestamp(), expires_at timestamptz NOT NULL,
  PRIMARY KEY (principal_id, key)
);
CREATE INDEX idempotency_keys_expiry ON idempotency_keys (expires_at);

-- 分区函数（P1 D22）：分区名与边界是计算值，只在此处以 format() 生成 DDL
CREATE FUNCTION litellm_ensure_partitions(parent regclass, granularity text, ahead integer) RETURNS integer LANGUAGE plpgsql AS $$ … $$;
CREATE FUNCTION litellm_drop_partitions_before(parent regclass, cutoff timestamptz) RETURNS integer LANGUAGE plpgsql AS $$ … $$;
```

分区函数规格（函数体由实施者写出，行为由下列测试固定）：`granularity ∈ {'month','day'}`，其他值 `RAISE EXCEPTION`；分区名 `<parent>_pYYYYMM` / `<parent>_pYYYYMMDD`；范围以 UTC 计（函数级 `SET TimeZone = 'UTC' SET DateStyle = 'ISO'` 子句：只在函数执行期间生效、返回时恢复调用方设置，DateStyle 固定是因为 drop 函数解析 `pg_get_expr` 的边界文本）；两个函数开头 `PERFORM pg_advisory_xact_lock(parent::oid::bigint)`，并发调用者串行化（后到者看到已提交的分区，返回 0）；从当前月（日）起创建到 `ahead` 个月（日）之后，已存在则跳过，返回新建个数；分区键为 `date` 列（archive 的 `request_month`）时边界取 date，为 `timestamptz` 时取 `timestamptz`（以 `pg_partitioned_table`/`pg_attribute` 读取键类型）；`litellm_drop_partitions_before` 只处理名称匹配上述模式且上界 ≤ `cutoff` 的分区：`ALTER TABLE … DETACH PARTITION` + `DROP TABLE`，从不触及 DEFAULT 分区，返回删除个数。

**Interfaces:**
- Consumes: P1 `schema.rs`（`schema_meta`）、`ids`、`xtask db-reset/sqlx-prepare`
- Produces:
  - `litellm_infra_postgres::partitions::{PartitionedTable { SpendEvents, BillingArchive }, ensure(conn: &mut PgConnection, t: PartitionedTable, ahead_months: i32) -> Result<i32, DbError>, drop_before(conn: &mut PgConnection, t: PartitionedTable, cutoff: jiff::Timestamp) -> Result<i32, DbError>, default_rows(conn: &mut PgConnection, t: PartitionedTable) -> Result<i64, DbError>}`（静态 `query_scalar!("SELECT litellm_ensure_partitions('spend_events'::regclass, 'month', $1)")` 等，每张表一条宏语句）
  - `PartitionedTable::name(&self) -> &'static str`
- [x] **Step 1: 写失败测试**：
  - `infra_postgres::partitions::ensure_creates_months_ahead_idempotently`：`ensure(SpendEvents, 3)` → 4（当月 + 3）；再次 → 0；`pg_inherits` 中 `spend_events_pYYYYMM` 共 4 个 + `spend_events_default`。
  - `concurrent_ensure_calls_serialize`（Task 7 评审）：连接 A 在未提交事务中 `ensure(SpendEvents, 3)` → 4，连接 B 的 `ensure` 等待 advisory 锁（`pg_stat_activity` 锁等待为证），A 提交后 B 返回 0；两者均成功，分区各只一个。
  - `ensure_rejects_unknown_granularity`：在测试中以 `query_scalar!("SELECT litellm_ensure_partitions('spend_events'::regclass, 'week', 1)")` → SQLSTATE `P0001`。
  - `drop_before_skips_default_and_newer`：`ensure(SpendEvents, 3)` 后以 `cutoff = 下月 1 日 00:00Z` 调用 → 返回 1（只删当月分区，其上界 = cutoff）；DEFAULT 与下月起的 3 个分区仍在；以 `cutoff = 当月 15 日` 调用 → 0（上界晚于 cutoff 的分区不删）。
  - `archive_partitions_use_date_bounds`：`ensure(BillingArchive, 1)` 后插入 `request_month = 当月 1 日` 的行落在 `billing_operations_archive_pYYYYMM`（`tableoid::regclass` 断言）。
  - `infra_postgres::billing::schema::settled_requires_basis_unless_resolved`：直接 `query!` 插入 `state='settled'`、`settlement_basis=NULL`、`resolved_by_resolution=false` → `23514`；`resolved_by_resolution=true` → 成功。
  - `attached_role_matches_role`：`role='attached'`、`attached_role=NULL` → `23514`。
  - `operation_key_is_unique`：同 `(request_id, attempt_index, part_index, slot)` 两行 → `23505`。
  - `team_must_belong_to_org`：`billing_operations` 以 org B、team∈A 插入 → `23503`（PF10）。
  - `outbox_dedup_is_unique_only_when_set`：两行 `dedup_key = NULL` 成功，两行同 key → `23505`。
  - `account_natural_key_unique_with_null_resource`：两行同自然键（`resource_kind/id` 均 NULL）不同 id → `23505`。
- [x] **Step 2: 运行确认失败**：`cargo test --profile release-fast --test test_suite -- infra_postgres::partitions infra_postgres::billing::schema` → FAIL。
- [x] **Step 3: 实现**：先改 `schema.sql` → `cargo run --profile release-fast -p xtask -- db-reset <dev>` → 写 Rust → `xtask sqlx-prepare`。
- [x] **Step 4: 运行确认通过** → passed；`infra_postgres::schema::*`（P1）仍通过（`schema_meta` hash 随文件变化）。
- [x] **Step 5: Commit**：`chore(db): add billing ledger, budget accounts, outbox and partition functions`。

---

### Task 8: `BillingRepo` 最小事务：admit / dispatch / settle（§8.2、§8.7、§8.18.1，D3–D6、D22、D32、D33）

**Files:**
- Create: `crates/ports/src/billing.rs`；Modify: `crates/ports/src/lib.rs`
- Create: `crates/infra-postgres/src/billing/{mod.rs, admit.rs, settle.rs}`；Modify: `crates/infra-postgres/src/lib.rs`
- Create: `crates/app/src/billing/mod.rs`；Modify: `crates/app/src/lib.rs`
- Create: `tests/test_suite/src/billing.rs`（`backdate_admitted_operation(pool, op, to: jiff::Timestamp)`：以 `query!` 把已准入 operation 的 `period_anchor`/`event_at` 与其 reservation 迁到目标周期的账户（不存在则按 D4 建行），用于 D6 跨周期用例；Task 10、11 复用）；Modify: `tests/test_suite/src/lib.rs`、`tests/test_suite/Cargo.toml`（lib 目标用到的 `litellm-domain`、`rust_decimal`、`jiff`、`serde`、`sha2` 从 `[dev-dependencies]` 移到 `[dependencies]`，R9）
- Test: `tests/test_suite/suite/infra_postgres/billing/{admit.rs, concurrency.rs}`

**Interfaces:**
- Consumes: Task 2–4、7；P1 `PgPools::admission()`、`ids::{to_uuid, from_uuid, ts_*}`、`ports::clock::Clock`；P0 `billing::{transition, BillingEvent, BillingOutcome, ReservationEffect, SettlementContract, SettlementBasis}`、`limits::{check_reservation, crossed_thresholds, AccountBalance}`、`cost::apply`
- Produces（ports，全部 `Serialize` 不要求；金额 `Money`）：
  - `ports::billing::{OperationKey { pub request_id: RequestId, pub attempt_index: u16, pub part_index: u32, pub slot: Slot }, PeriodAnchor { Transaction, Root }, Attribution { pub org: OrgId, pub team: TeamId, pub project: Option<ProjectId>, pub key: Option<ApiKeyId>, pub user: Option<UserId>, pub membership: Option<MembershipId>, pub end_user: Option<EndUserId>, pub tags: Vec<(TagId, String)> }, BudgetScope { pub scope: LimitScope, pub budget: Budget /*period 取 budget.period；period_start 由 repo 依锚点以 domain period_start 计算*/, pub policy_version: u64 }, OperationSpec { pub key: OperationKey, pub role: OperationRole, pub parent: Option<OperationKey>, pub origin: UsageOrigin, pub resource: ResourceRef, pub deployment: Option<DeploymentId>, pub provider: Option<String>, pub contract: SettlementContract, pub charge: ChargePolicy, pub bound: UpperBound }, AdmissionBatch { pub request_id: RequestId, pub anchor: PeriodAnchor, pub attribution: Attribution, pub budgets: Vec<BudgetScope>, pub ops: Vec<OperationSpec> }}`
  - `ports::billing::{Admitted { pub ops: Vec<AdmittedOp { pub key: OperationKey, pub id: OperationId, pub event_at: jiff::Timestamp, pub replayed: bool }> }, AdmitError { BudgetExceeded { scope: LimitScope, available: Money }, Conflict /*重复准入并发进行中，调用方重读*/, Fenced /*归档墓碑命中*/, RootMissing, Persistence(String) }}`
  - `ports::billing::{Lease { pub owner: InstanceId, pub generation: u64 }, Dispatched { pub lease: Lease, pub lease_until: jiff::Timestamp }, BillingError { NotFound(OperationId), InvalidTransition { from: &'static str, event: &'static str }, StaleGeneration { presented: u64, current: u64 }, Persistence(String) }}`
  - `ports::billing::{SettleItem { pub op: OperationId, pub event: BillingEvent, pub usage_detail: UsageDetail, pub cost: CostBreakdown, pub evidence: Option<serde_json::Value> }, SettlementBatch { pub lease: Option<Lease>, pub items: Vec<SettleItem> }, Settled { pub items: Vec<SettledItem { pub op: OperationId, pub outcome: SettleOutcome { Applied { state: BillingOpState, amount: Money }, Existing { state: BillingOpState, amount: Option<Money> } } }> }}`
  - `ports::billing::trait BillingRepo: Send + Sync { fn admit(&self, b: AdmissionBatch) -> impl Future<Output = Result<Admitted, AdmitError>> + Send; fn dispatch(&self, ops: &[OperationId], owner: InstanceId) -> impl Future<Output = Result<Dispatched, BillingError>> + Send; fn settle(&self, b: SettlementBatch) -> impl Future<Output = Result<Settled, BillingError>> + Send; }`（Task 10–12 在同一 trait 上增加方法）
  - `litellm_infra_postgres::billing::{PgBillingRepo::new(pools: &PgPools, cfg: BillingConfig { pub lease_ttl: Duration }) -> PgBillingRepo}`；span 名与字段见 D3
  - `app::billing::{Billing<R: BillingRepo, C: Clock>::new(repo: R, clock: C), settle_one(&self, …) -> Result<SettleOutcome, BillingError>}`（M2：`AlreadyFinal` → `SettleOutcome::Existing`）
  - 限额副本更新不作为 trait 方法（它必须与实体写在同一事务）：`litellm_infra_postgres::billing::refresh_limit_copies(tx: &mut PgConnection, scope: &LimitScope, budget: Option<Budget>, policy_version: u64) -> Result<u64, DbError>`——按 id 序 `FOR UPDATE` 该作用域当前周期（含模型作用域）的全部账户并写入新副本与版本，由 Task 14 的实体写事务调用（D5）（自 Task 10 移入，使 Task 14 不受 G3 门禁阻塞，R2）
- 语义（D3 语句结构，伪代码只写钉死的部分）：

```text
admit(b):
  BEGIN
  S1  WITH want(id, request_id, attempt_index, part_index, slot, …) AS (SELECT u.id, u.request_id, u.attempt_index, u.part_index, u.slot, … FROM unnest($ids, $request, $attempt, $part, $slot, …) AS u(id, request_id, attempt_index, part_index, slot, …)),
           root AS (SELECT period_anchor FROM billing_operations WHERE request_id = $req ORDER BY created_at LIMIT 1),  -- 仅 anchor=Root
           fenced AS (SELECT 1 FROM billing_operations_archive WHERE request_month = $month AND request_id = $req AND (attempt,part,slot) IN want),
           ins AS (INSERT INTO billing_operations (…, state='reserved', period_anchor = COALESCE((SELECT … FROM root), transaction_timestamp()),
                   event_at = transaction_timestamp()) SELECT … FROM want WHERE NOT EXISTS (SELECT 1 FROM fenced)
                   ON CONFLICT (request_id, attempt_index, part_index, slot) DO NOTHING RETURNING …)
      SELECT …ins…, …existing rows…, (SELECT count(*) FROM fenced), (SELECT period_anchor FROM root)
      → fenced>0 ⇒ ROLLBACK, Fenced；anchor=Root 且 root 为空 ⇒ RootMissing；全部已存在 ⇒ COMMIT, replayed=true（不预占）；
        部分存在部分新建（不应发生：同一批次同生同灭）⇒ Conflict
  若 budgets 为空 ⇒ COMMIT（2 条语句）
  period_start ← domain period_start(budget.period, anchor)（锚点为 S1 返回值）；ids ← account_id（D4），排序
  S2  INSERT INTO budget_accounts (id, …, hard_limit, soft_limit, policy_version) SELECT … FROM unnest(…) ORDER BY id ON CONFLICT (id) DO NOTHING
  S3  SELECT id, hard_limit, soft_limit, policy_version, settled, reserved, adjustments FROM budget_accounts WHERE id = ANY($ids) ORDER BY id FOR UPDATE
      对每个账户：policy_version 规则（D5）得到生效限额 → domain check_reservation(balance, Σ 计入该账户的 bound)；
      MeteredOnly 的 op 不计入任何账户；任一 Exceeded ⇒ ROLLBACK, BudgetExceeded{第一个失败作用域（按作用域展开顺序）}
  S4  WITH acc AS (UPDATE budget_accounts SET reserved = reserved + d.delta, hard_limit = …, soft_limit = …, policy_version = GREATEST(…), updated_at = clock_timestamp()
                   FROM unnest(…) d WHERE …), res AS (INSERT INTO budget_reservations … SELECT … FROM unnest(…)) SELECT 1
  COMMIT
dispatch(ops, owner): BEGIN; UPDATE billing_operations SET state='dispatched', lease_owner=$o, lease_generation=lease_generation+1,
      lease_until=clock_timestamp()+$ttl, dispatched_at=clock_timestamp() WHERE id=ANY($1) AND state='reserved' RETURNING id, lease_generation;
      返回行数 ≠ 输入数 ⇒ ROLLBACK，逐个报告 InvalidTransition；COMMIT
settle(b):
  BEGIN
  S1  SELECT id, state, settlement_contract, lease_generation, … FROM billing_operations WHERE id = ANY($1) ORDER BY id FOR UPDATE
      每项 domain transition(from, event, contract)：AlreadyFinal ⇒ 记 Existing（读 settled_amount）；Applied ⇒ 校验 fencing（LeaseGeneration ⇒ b.lease.generation == 行值，否则 StaleGeneration）
      S1 返回行数 < 输入数（operation 已归档）⇒ S1b `SELECT operation_id, final_state, settled_amount FROM billing_operation_tombstones WHERE operation_id = ANY($missing)`：
      命中 ⇒ Existing；未命中 ⇒ NotFound；该路径只读、立即 COMMIT（墓碑重放路径 = BEGIN + S1 + S1b = 3 条，不加账户锁，R9）
  S2  SELECT a.id, a.hard_limit, a.soft_limit, a.policy_version, a.settled, a.reserved, a.adjustments FROM budget_accounts a
      WHERE a.id IN (SELECT r.account_id FROM budget_reservations r WHERE r.operation_id = ANY($applied)) ORDER BY a.id FOR UPDATE
      alerts ← crossed_thresholds(每账户 before/after)
      overage ← 每个 op 的实际计量是否超出 operation 的 bound_units（domain `cost::bound::exceeds(bound, usage) -> Vec<Meter>`，R8）
  S3  WITH acc AS (UPDATE budget_accounts … reserved -= Σheld, settled += Σactual（MeteredOnly 不加）),
           res AS (UPDATE budget_reservations SET state='settled', settled_amount=… WHERE …),
           op AS (UPDATE billing_operations SET state=…, settlement_basis=…, settled_amount=…, evidence=…, terminal_at=clock_timestamp() WHERE …),
           ev AS (INSERT INTO spend_events (event_at = op.event_at, event_id = op.event_id, …) SELECT …),
           ru AS (INSERT INTO spend_rollups … SELECT … ORDER BY <pk> ON CONFLICT (<pk>) DO UPDATE SET cost = spend_rollups.cost + EXCLUDED.cost, …)
      SELECT 1
  S4  WITH ob AS (INSERT INTO event_outbox (event_id, kind, org_id, team_id, metadata, dedup_key) SELECT … FROM unnest(…)   -- usage 每 op 一行 + budget_alert + contract_overage
                  ON CONFLICT (dedup_key) WHERE dedup_key IS NOT NULL DO NOTHING RETURNING 1),
           pz AS (INSERT INTO deployment_contract_pauses (deployment_id, operation_id, meters, paused_at) SELECT … FROM unnest(…)   -- 仅有超额时（R8）
                  ON CONFLICT (deployment_id) DO NOTHING RETURNING 1)
      SELECT (SELECT count(*) FROM ob), (SELECT count(*) FROM pz)
  COMMIT
```

- [x] **Step 1: 写失败测试**（`suite/infra_postgres/billing/admit.rs`，租户经 Task 7 夹具；价格版本取 P1 `upsert_embedded` 激活的目录与覆盖版本 0；`SpanCapture` 断言语句数）：
  - `admit_creates_reserved_operation_and_reservations`：key 与 team 各 hard 10.00 USD/Month，bound 0.50 → 两个账户 `reserved = 0.50`、两行 `budget_reservations`（`held`）、operation `reserved`、`event_at = period_anchor`、`period_start` = 当前 UTC 月 1 日。
  - `admit_statement_counts_match_adr_007`：上例 span `billing.admit_txn` 的 `db.statements = 5`、`db.statements_after_lock = 1`；无预算作用域时 `db.statements = 2`；`dispatch` 为 2；`settle` 为 5 与 2。
  - `replayed_admission_reserves_nothing`：同一批次第二次 `admit` → `replayed = true`，账户 `reserved` 仍为 0.50。
  - `budget_exceeded_rolls_back_everything`：team 剩余 0.30、bound 0.50 → `BudgetExceeded { scope: team, available: 0.30 }`；`billing_operations`、`budget_reservations` 无新行，key 账户 `reserved` 不变。
  - `metered_only_does_not_touch_accounts`：`ChargePolicy::MeteredOnly` 的 op → 无 reservation 行。
  - `refresh_limit_copies_updates_current_period_accounts`：team 当前周期有账户（hard 1.00、version 1）→ 在一个事务内调用 `refresh_limit_copies(team, hard 0.50, 2)` → 返回 1，账户 `hard_limit = 0.50`、`policy_version = 2`；其他 team 的账户不变。
  - `dispatch_then_settle_authoritative`：dispatch → `lease_generation = 1`、`lease_until - dispatched_at = lease_ttl`；settle 的实际金额 `A` = `apply` 对激活目录中 `gpt-4o` 条目、`input_uncached = 1000, output_text = 100` 的 `total`（测试内调用 `apply` 求得，不写死数值）→ 账户 `reserved = 0`、`settled = A`；一行 `spend_events`（`event_at` 与 operation 相同）；rollup 行数 = 作用域数 × 2（day、month），org/month 行 `cost = A`、`input_tokens = 1000`、`requests = 1`；一行 `event_outbox(kind='usage')`。
  - `duplicate_settle_is_existing`（M2）：同一 settle 再执行 → `SettleOutcome::Existing { state: Settled, amount: Some(A) }`，账户、事件、rollup、outbox 计数不变。
  - `stale_generation_is_rejected`：以 `generation = 0` 结算 → `StaleGeneration { presented: 0, current: 1 }`，无写入。
  - `concurrency::last_budget_race_never_overcommits`（§11）：team 剩余 1.00；64 个并发 `admit`（各 bound 0.05，不同 request）→ 恰 20 个成功、44 个 `BudgetExceeded`，`reserved = 1.00`。
  - `concurrency::cross_period_last_budget_race`（R10）：同一 team 当前月剩余 0.50、上月（经 `backdate_admitted_operation` 构造的根请求，D6）账户剩余 0.30；32 个并发准入一半以 `PeriodAnchor::Root` 落在上月、一半落在当月（各 bound 0.05）→ 上月恰 6 个成功、当月恰 10 个成功，两个账户各自 `reserved` 等于其剩余额度，互不借用。
  - `concurrency::first_admissions_of_a_new_period_never_deadlock`（Review Focus 1）：新 org（无账户行），64 个并发准入涉及 key/team/org 三个新账户 → 无 `40P01`（错误计数 0），`budget_accounts` 恰 3 行。
  - `concurrency::settle_and_admit_interleave_without_deadlock`：32 个结算与 32 个准入并发作用于同一组账户 → 全部完成、无 `40P01`。
- [x] **Step 2: 运行确认失败**：`cargo test --profile release-fast --test test_suite infra_postgres::billing` → FAIL。
- [x] **Step 3: 实现**；`xtask sqlx-prepare`。
- [x] **Step 4: 运行确认通过** → passed。
- [x] **Step 5: Commit**：`feat(infra-postgres): add billing admission, dispatch and settlement transactions`。

---

### Task 9: G3 热点账户先测（adr_007 §5、§7，§15，D2，live）

**Files:**
- Create: `tests/test_suite/bin/bench_hot_account.rs`；Modify: `tests/test_suite/Cargo.toml`（`[[bin]] name = "bench_hot_account" path = "bin/bench_hot_account.rs"`；`hdrhistogram`、`clap` 加入 `[dependencies]`）、根 `Cargo.toml`（workspace `hdrhistogram = "7"`）
- Test: `tests/test_suite/suite/bench.rs`；Modify: `suite/main.rs`（`mod bench`）
- Create（live 运行后）：`docs/bench/2026-p2-g3-hot-account.md`

**Interfaces:**
- Consumes: Task 8（`PgBillingRepo`、`AdmissionBatch`）；Task 7 夹具；P1 `PgPools`
- Produces（CLI，不是库 API）：`bench_hot_account --pg-url <pooler url> --direct-url <url> --calibration <toml> --instances 2 --pool-admission 32 --hot-rate <req/s|step> --background-rate 500 --warmup 120s --window 600s --runs 3 --out <dir>`；`--calibration` 文件为 adr_007 §3 四个原语的 p50/p99（运营方以 sockperf/memtier/pgbench 测得，见 ENVIRONMENT.md）；`--smoke` 只运行 5 s、20 req/s，报告标 `environment = "non_conforming"`
- 行为（adr_007 §4/§5 的 PG 部分）：数据集 = 1000 组织 × 5 team × 4 key，全部组织与 team、10% key 有 hard 预算（额度足够大永不拒绝）；1 个热点组织；开环到达（tokio 按到达时刻 spawn，不等待前一个完成；在途数超过 `instances × pool_admission × 4` 记为 dropped 并使本次运行失败，对应 k6 `dropped_iterations`）；每个请求 `admit → dispatch → sleep(50ms | 185ms 各半) → settle(Authoritative, 128 output tokens)`；`--instances 2` 用两个独立 `PgPools` 模拟两个网关实例；记录每请求 `admit 开始 → settle 提交` 时延、每事务 span 的 `db.statements` 与锁持有时间（S3 返回到 COMMIT 返回）；阶梯：热点组织从 50 req/s 起每 120 s 加 25 req/s，直到"完成率 < 0.99 或错误率 > 0.01%"，报告最后通过的 `Θ_hot`；`Θ_max = 1/(H_adm + H_set)`，`H_adm = 2p + C`、`H_set = 3p + C`（p50）；输出 `report.toml`（原始样本 nearest-rank 分位数、`Θ_hot`、`Θ_max`、效率、150 req/s 档的完成率与错误率、观测到的最大语句数、校准值、环境标记、git SHA）
- [ ] **Step 1: 写失败测试**（`suite/bench.rs`，`#[serial_test::serial(pg_heavy)]`）：
  - `bench::hot_account_driver_smoke`：以 `env!("CARGO_BIN_EXE_bench_hot_account")` 对用例库运行 `--smoke`（校准文件取 adr_007 §3 包络 p50：R 0.25、r 0.30、p 0.40、C 1.50 ms）→ 退出码 0；`report.toml` 中 `environment = "non_conforming"`、`theta_max_rps = 200`（`1/((2×0.4+1.5)+(3×0.4+1.5)) = 1/5.0ms`）、`max_statements.admit = 5`、`max_statements_after_lock.admit = 1`、`max_statements.settle = 5`、`max_statements_after_lock.settle = 2`、`completed > 0`、`dropped = 0`。
- [ ] **Step 2: 运行确认失败**：`cargo test --profile release-fast --test test_suite bench::` → FAIL。
- [ ] **Step 3: 实现**。
- [ ] **Step 4: 运行确认通过** → passed。
- [ ] **Step 5: Commit**：`test(bench): add the hot-account billing driver for the g3 measurement`。
- [ ] **Step 6（live，adr_007 §2 环境，D2/D31）**：`cargo build --profile release-fast -p litellm-test-suite --bins`；`cargo run --profile release-fast -p xtask -- db-reset dev`（数据库须为 owned 名，驱动每次运行经 `LITELLM_TEST_PG_ADMIN_URL` 以 `xtask::db::reset` 重建；PgBouncer 指向该库，`max_prepared_statements > 0`）；运营方按 adr_007 §3 校准并写 `calibration.toml`，并填写 `attestation.toml`（adr_007 §2 拓扑事实：各主机角色的数量/vCPU/内存/实例类型、网络同 AZ/子网/带宽、网关 tokio 线程与构建 profile、PgBouncer 版本与 `pool_mode`/`default_pool_size`/`max_client_conn`/`max_prepared_statements`、PG 版本、`pg_test_fsync` 结果、`synchronous_commit`/`synchronous_standby_names` 等 §2 全部 PG 设置、Redis 版本与集群拓扑；每个字段必填，缺字段则驱动拒绝运行）；两次调用均带 `--environment-attestation attestation.toml`（无此参数一律 `environment = "non_conforming"`；有此参数时仅当校准值在 §3 包络内才标 `conforming`，证明内容原样写入 `report.toml`）：`bench_hot_account --pg-url <pgbouncer> --direct-url <direct> --calibration calibration.toml --environment-attestation attestation.toml --instances 2 --pool-admission 32 --background-rate 500 --warmup 120s --window 600s --runs 3 --hot-rate 150 --out dist/bench/g3-150`，再以 `--hot-rate step --out dist/bench/g3-step` 跑阶梯；负载后重新校准，前后取大者超出包络则该次运行无效（§3），修环境后重跑；以 `--runs 3` 在新状态（`xtask db-reset` + 数据集）上运行，热点组织 150 req/s（流式/非流式各半）+ 其余组织 500 req/s/实例，再跑阶梯。按 adr_007 §7：任一次运行在 150 req/s 档完成率 < 0.99 或错误率 > 0.01% 时——效率 `Θ_hot/Θ_max < 0.7` → 定位锁内耗时（语句数、池等待、锁顺序）并修复后重测；`≥ 0.7` → 停止 P2 中修改准入/结算事务体的任务（Task 10–12），提交 §15 账户分片评审材料（报告 + 原始样本），评审结论回写设计后继续。结果写入 `docs/bench/2026-p2-g3-hot-account.md`（提交：`docs(bench): record the p2 g3 hot-account measurement`）。环境未提供时向用户报告并暂停 Task 10–12（D2），不得以本地结果代替。**[协调方按推荐裁定 2026-12-06：ruling 127]** live 欠账 id：`bench::hot_account_measurement_is_recorded_on_a_conforming_environment`（`docs/parity/live_debts.toml`，G14，lane closure-tests），release gate 的 live-debt 阶段据此拦截。

---
### Task 10: `BillingRepo` 全部 P2 迁移、结算依据矩阵、软预算告警与预算调整（§8.7.1、§8.2、§8.11.3，D5、D21、D25、D33）

**前置**：Task 9 Step 6 已有符合环境的结论且未触发分片评审（D2）。

**Files:**
- Modify: `crates/ports/src/billing.rs`、`crates/infra-postgres/src/billing/{mod.rs, admit.rs, settle.rs}`、`crates/app/src/billing/mod.rs`
- Test: `tests/test_suite/suite/infra_postgres/billing/transitions.rs`、`tests/test_suite/suite/app/billing/mod.rs`；Modify: `suite/app/mod.rs`

**Interfaces:**
- Consumes: Task 3（`partial_usage`）、Task 4（`UpperBound`）、Task 8
- Produces（`BillingRepo` 新增方法，均为单事务、写入经 domain `transition` 与 `fencing`）：
  - `rebound(&self, op: OperationId, new_bound: UpperBound, lease: Option<Lease>) -> Result<(), AdmitError>`：锁 operation → 按 D3 的 S3/S4 形态只对增量加锁预占；不足 → `BudgetExceeded`，状态不变
  - `abort_before_dispatch(&self, ops: &[OperationId]) -> Result<Settled, BillingError>`（reserved → cancelled，释放）
  - `SettleItem.event` 覆盖 `CacheHitSettle`、`SettleNotInvoked`、`Settle { basis: 五种 }`（Unknown → uncertain，保留预占，`billing_backlog` +1（D9））、`Accrue` 不经此路径
  - `accrue(&self, a: Accrual { pub key: OperationKey, pub attribution: Attribution, pub spec: OperationSpec, pub detail: UsageDetail, pub cost: CostBreakdown }) -> Result<Settled, BillingError>`：一个事务完成"建 operation（settled、basis `ContractEstimated`）+ 账户 `settled` 增加（无硬预算检查）+ 事件 + rollup + outbox"，以 `OperationKey` 幂等
  - `submit_evidence(&self, op: OperationId, basis: SettlementBasis, detail: UsageDetail, cost: CostBreakdown, evidence: serde_json::Value) -> Result<SettleOutcome, BillingError>`（uncertain → settled，不校验 generation，`billing_backlog` −1）
  - `take_over(&self, op: OperationId, owner: InstanceId) -> Result<Lease, BillingError>`（generation + 1，供人工核对与恢复，§8.7.1 回写）
  - `resolve(&self, op: OperationId, lease: Lease, verified: Money, evidence: serde_json::Value, actor: UserId) -> Result<SettleOutcome, BillingError>`（写 `billing_resolutions`，`resolved_by_resolution = true`、basis NULL、`spend_events.status = 'resolved'`）；`resolve_not_executed(&self, op, lease, evidence, actor)`（→ cancelled，释放）
  - `adjust_budget(&self, account: AccountKey, amount: Money, reason: String, actor: UserId) -> Result<(), BillingError>`（锁账户、`adjustments += amount`、写 `budget_adjustments`、`policy_version` 不变、`admin_audit` outbox；§8.11.3"调整写入审计，并递增策略版本"→ 账户 `policy_version` 在本阶段解释为限额副本版本，调整另记 `updated_at`；见审查结论第 7 条）
  - `app::billing::{settlement_basis_for(end: CallEnd) -> SettlementBasis /*= domain classify*/, Billing::settle_partial(&self, op, e: PartialEvidence, admitted_prompt: u64, …)}`（M1）
  - `app::billing::Billing::{resolve_as(&self, actor: &Subject, op: OperationId, verified: Money, evidence: serde_json::Value), resolve_not_executed_as(&self, actor: &Subject, op: OperationId, evidence: serde_json::Value)} -> Result<SettleOutcome, BillingError>`：先以 domain `authorize(actor, &Action::ResolveBilling, &target)`（Target 由 operation 行的 org/team 构造）判定，`Deny` → `BillingError::Forbidden`；通过后 `take_over` → `resolve`（R10，§8.7.1 `billing:resolve`；HTTP 端点在 P10）
  - 契约超额（§8.2，R8）：domain `cost::bound::exceeds(bound: &UpperBound, usage: &Usage) -> Vec<Meter>`（Task 4 文件内补入，本任务实现与测试）；结算照实记账（不截断到上界），S4 同一语句写 `event_outbox(kind = 'contract_overage', dedup_key = 'contract_overage:<deployment>:<operation>')` 与 `deployment_contract_pauses` 行；`BillingRepo::{contract_pauses(&self) -> Result<BTreeSet<DeploymentId>, BillingError>, clear_contract_pause(&self, deployment: DeploymentId, actor: UserId) -> Result<(), BillingError>}`（清除写 `audit_log` 与 `admin_audit` outbox）
- [x] **Step 1: 写失败测试**：
  - `transitions::rebound_increases_reservation_or_fails_unchanged`：bound 0.10 → rebound 0.30 成功（账户 `reserved` +0.20）；剩余不足时 rebound → `BudgetExceeded`，`reserved` 与 operation 不变。
  - `transitions::cache_hit_settles_zero_proven`：reserved → `CacheHitSettle` → settled、basis `proven_zero`、`settled_amount = 0`、预占释放、`spend_events.cost = 0`。
  - `transitions::abort_before_dispatch_releases`。
  - `transitions::settle_not_invoked_for_attached`：`Attached(GuardrailPost)` dispatched → `SettleNotInvoked` → proven_zero。
  - `transitions::price_contract_unknown_settles_authoritative`：`PriceContract` 的 op `Settle{Unknown}` → settled Authoritative（不进 uncertain）。
  - `transitions::uncertain_keeps_reservation_and_counts_backlog`：`Settle{Unknown}` → uncertain、`reserved` 不变、`billing_backlog(org, deployment) = 1`；`submit_evidence(Authoritative)` → settled、计数 0。
  - `transitions::resolve_writes_resolution_and_releases`：uncertain（预占 0.50）→ `take_over` → `resolve(0.20)` → 账户 `reserved −0.50`、`settled +0.20`、`billing_resolutions` 一行 `amount_before = 0.50`、`amount_after = 0.20`、operation `settlement_basis IS NULL`；以旧 generation 再 `resolve` → `StaleGeneration`。
  - `transitions::accrue_is_idempotent_and_skips_hard_budget`：team 剩余 0、accrue 1.00 → 成功（不检查硬预算）；同 key 再 accrue → `Existing`，账户只加一次。
  - `transitions::soft_budget_alert_on_threshold_crossing`（D21 真实语义）：soft 5.00、hard 10.00；结算使 settled 4.90 → 5.10 → outbox 一行 `budget_alert`（dedup `budget_alert:team:<id>:month:2026-11-01:soft_limit`），再结算到 8.60 → 新增 `pct85` 一行；限额不变时再结算到 8.70 → 无新行；`adjust_budget(+2.00)` 使 85% 线移到 10.20 后结算到 10.30 → 再产生一条 `pct85`（outbox 中仍有旧行时以 dedup 抑制，测试先删除旧行模拟排序器已搬走，断言新行出现）。
  - `transitions::lowering_hard_limit_blocks_new_admissions_but_keeps_reservations`（Review Focus 4）：hard 1.00、已预占 0.80；并发：事务 A 调 `refresh_limit_copies(hard = 0.50, version + 1)` 与 16 个准入 → A 提交后的准入全部 `BudgetExceeded`；已有 0.80 预占仍为 held；`settled + reserved` 不再增长。
  - `transitions::admission_period_comes_from_transaction_time`：`period_start` = `date_trunc('month', transaction_timestamp())`（测试以 `query_scalar!("SELECT (date_trunc('month', now() AT TIME ZONE 'UTC'))::date")` 对照）。
  - `transitions::settle_never_rederives_period_or_partition`（D6）：admit 后把 `Clock` 置为下月 1 日 00:00:05Z 再 settle → 只更新原账户（`period_start` 为本月），`spend_events.event_at` 等于 operation 的 `event_at`。
  - `transitions::later_attempt_uses_root_anchor`：attempt 0 准入；以 `support::billing::backdate_admitted_operation(op0, 上月最后一秒)` 把根 operation 的 `period_anchor`/`event_at` 移到上月；attempt 1 以 `PeriodAnchor::Root` 准入 → 其账户 `period_start` 为上月 1 日；`RootMissing`：未知 request 以 Root 准入 → 错误。
  - `app::billing::price_version_fixed_at_admission`（路线图 Review Focus 第 3 条）：准入后在 `price_override_versions` 插入新版本并把覆盖价改为 0 → 结算金额仍按准入时的 `PriceVersion` 计算（不等于 0），`spend_events.overrides_revision` = 准入时的值。
  - `app::billing::settlement_matrix_four_outcomes`（§11，与 Task 11 的崩溃用例共同组成该行）：由 `CallEnd` 驱动——提交点前 429 与 529（overloaded）各一例、契约声明不计费 → 均 ProvenZero/0（R10）；Claude Code 取消流（`Partial{ClientCancelled}`，`observed_input = Some(1200)`、`forwarded_output = 300`、factor 1.2）→ PartialEvidence，`spend_events.detail.usage.input_uncached = 1200`、`output_text = 360`、`evidence` 含三字段；`CompletedEstimated` → ContractEstimated 且 `usage_source = estimated`（M7 断言）；`NoEvidence` → uncertain 且只有这一种保留预占。
  - `app::billing::partial_without_reported_input_uses_admitted_prompt`（M1）：`observed_input = None`、准入 prompt 计数 900 → `input_uncached = 900`。
  - `app::billing::resolve_requires_billing_resolve_permission`（R10）：`billing_admin` 与 `platform_admin` → 成功；`org_admin`、`member` → `Forbidden`，operation 仍 uncertain、无 `billing_resolutions` 行。
  - `transitions::contract_overage_is_recorded_alerted_and_pauses_deployment`（R8）：bound 的 `output_text` 上界 256、上游报告 400 → 按 400 照实结算（`spend_events` 金额含超出部分）、outbox 一行 `contract_overage`、`deployment_contract_pauses` 有该 deployment，span `billing.settle_txn` 仍为 5/2；同一 op 重放不重复；`clear_contract_pause` 后行消失。
  - `app::billing::budget_adjustment_raises_available`：hard 1.00、settled 1.00 → 准入 402；`adjust_budget(+0.50)` 后 bound 0.40 准入成功；`budget_adjustments` 一行、`audit` outbox 一行，`spend_events` 不变。
  - `concurrency::long_input_fallback_and_unknown_cost_cannot_bypass_budget`（§11）：剩余 1.00；op A bound 0.90 → uncertain（保留）；fallback attempt B bound 0.20 → `BudgetExceeded`；rebound 使上界变大超出 → 402。
- [x] **Step 2: 运行确认失败**：`cargo test --profile release-fast --test test_suite -- infra_postgres::billing::transitions app::billing` → FAIL。
- [x] **Step 3: 实现**；`xtask sqlx-prepare`。
- [x] **Step 4: 运行确认通过** → passed。
- [x] **Step 5: Commit**：`feat(infra-postgres): complete billing transitions, evidence, resolution and budget alerts`。

---

### Task 11: 租约、恢复、崩溃时点、ACK 丢失重放、积压隔离与故障切换（§8.7，§11 多行，D7–D11）

**Files:**
- Create: `crates/infra-postgres/src/billing/lease.rs`、`crates/app/src/billing/{lease.rs, recovery.rs}`、`crates/app/src/ops/pg_health.rs`（Modify `crates/app/src/ops/mod.rs`）、`crates/app/src/admission/backlog.rs`（`BacklogGuard`，Task 21 接入准入）
- Create: `tests/test_suite/bin/billing_probe.rs`、`tests/test_suite/src/process.rs`（`wait_for_line`）；Modify: `tests/test_suite/src/billing.rs`、`tests/test_suite/Cargo.toml`（`[[bin]] name = "billing_probe"`）、`tests/test_suite/src/lib.rs`
- Test: `tests/test_suite/suite/app/billing/{recovery.rs, crash.rs}`

**Interfaces:**
- Consumes: Task 8、10；P1 Task 19 `InstanceRegistry::live_instances`（PF1）、P1 `app::ops::readiness::PostgresHealth { Ok, ProbeFailed(String), SyncReplicationUnavailable(String) }`（P1 `ReadinessHandle` 只有 `report()` 与 `watch() -> Receiver<bool>`，不提供 PG 状态变化，故本任务新增 `PgHealthFeed`，R6）、`ports::clock::Clock`
- Produces:
  - `BillingRepo::{renew(&self, ops: &[OperationId], lease: Lease) -> impl Future<Output = Result<jiff::Timestamp, BillingError>>（D7，0 行 → `BillingError::LeaseLost`）, claim_expired(&self, limit: u32, skip_dispatched: bool) -> Vec<ExpiredOp { id, state, contract, generation, lease_owner, org, deployment }>, expire(&self, op: OperationId, observed_generation: u64, owner: InstanceId) -> Result<ExpireOutcome { Cancelled, Uncertain, SettledByContract }, BillingError>, backlog(&self, org_threshold: u64, platform_threshold: u64) -> Result<BacklogSnapshot { pub blocked_pairs: BTreeSet<(OrgId, DeploymentId)>, pub blocked_deployments: BTreeSet<DeploymentId> }, BillingError>}`（`BillingError` 增加 `LeaseLost`）
  - `app::billing::lease::LeaseKeeper::spawn(repo, ops: Vec<OperationId>, lease: Lease, interval: Duration /*ttl/5*/) -> LeaseKeeperHandle`（`stop()`；`lost()` → `watch::Receiver<bool>`；续约失败只记 WARN、不取消调用）
  - `app::billing::recovery::{RecoveryConfig { pub interval: Duration /*60s*/, pub batch: u32 /*100*/, pub lease_ttl: Duration }, RecoveryLoop::run(repo, registry, pg_health: PgHealthReceiver, clock, cfg, shutdown)}`；`app::ops::pg_health::{PgHealthFeed::new() -> (PgHealthSender, PgHealthReceiver), PgHealthSender::send(&self, h: PostgresHealth), PgHealthReceiver::last_recovery(&self) -> Option<std::time::Instant>}`（`watch::channel<PostgresHealth>` 的包装；接收端记录最近一次非 `Ok` → `Ok` 转换的时刻；server 的 `probe_loop` 在 Task 23 接线）（D8 宽限；对 `PriceContract` 的过期 dispatched 按价格表 `Authoritative` 结算，依 operation 列而非重新推导，§8.7.1 回写）
  - `app::billing::recovery::worker_is_gone(lease_owner: Option<InstanceId>, live: &BTreeSet<InstanceId>, taken_over_at: Option<Timestamp>, now: Timestamp, ttl: Duration) -> bool`（D8 判定，供人工核对前置检查）
  - `app::admission::backlog::BacklogGuard::{spawn(repo, cfg: BacklogConfig { org_deployment_threshold: u64 /*100*/, platform_deployment_threshold: u64 /*1000*/, refresh: Duration /*10s*/ }, shutdown) -> BacklogGuard, check(&self, org: OrgId, deployment: DeploymentId, hard_budget: bool) -> Result<(), BacklogBlocked>}`，`BacklogBlocked { Org, Platform, ContractPaused }`（同一 10 s 刷新另加载 `contract_pauses()`；带硬预算作用域的准入命中暂停集合 → `ContractPaused`（503 `deployment_contract_paused`），无硬预算作用域的准入不受影响，R8）
  - 配置校验：`billing::validate(cfg) -> Result<(), ConfigError::LeaseTtlNotAboveRto>`（`lease_ttl > pg_failover_rto`，D7）
  - `billing_probe` CLI：`--db-url <url> --stop-after reserved|dispatched|upstream-complete --fixture <json>`；打印 `READY <operation_id>` 后 `sleep` 直至被杀
- [ ] **Step 1: 写失败测试**（`#[serial_test::serial(pg_heavy)]`；测试配置 `lease_ttl = 3s`、`pg_failover_rto = 1s`、恢复间隔 200 ms）：
  - `crash::kill_after_reserved_commit_cancels_safely`：probe 停在 reserved → SIGKILL → 恢复（宽限只针对 dispatched）→ operation `cancelled`、预占释放、无 `spend_events`；"未发送"可证（从未 dispatched）。
  - `crash::kill_after_dispatched_commit_keeps_uncertain_reservation`：停在 dispatched → SIGKILL → 过 TTL 且过宽限 → `uncertain`、预占保留、`billing_backlog = 1`、`lease_generation = 2`；恢复从不重放上游（probe 退出后无第二次 dispatch 记录：operation 的 `dispatched_at` 未变）。
  - `crash::kill_after_upstream_completion_keeps_uncertain_reservation`：probe 在"上游完成、结算前"（`--stop-after upstream-complete`，已观测用量写入 probe 的 stdout 证据行）被杀 → `uncertain`；随后以证据 `submit_evidence(Authoritative)` → settled，账户只转换一次。
  - `crash::validate_rejects_ttl_not_above_rto`：`lease_ttl = 1s`、`rto = 1s` → `LeaseTtlNotAboveRto`。
  - `recovery::ack_loss_replay_and_recovery_race_settle_once`（Review Focus 2）：把 op 置为 uncertain（`Settle{Unknown}`）模拟"提交结果未知"，然后并发发起 8 个原 worker 的 `submit_evidence` 重试与 8 个恢复路径的 `submit_evidence`（同一证据）→ 恰一个 `Applied`、其余 `Existing`；另一组：dispatched op 的 `settle` 成功后丢弃返回值，worker 以同一请求重试 `settle` 3 次 → 均 `Existing`；`spend_events` 1 行、rollup 增量一次、outbox `usage` 1 行。
  - `recovery::cross_month_replay_keeps_event_at`：`backdate_admitted_operation` 把 dispatched op 移到上月最后一秒后结算 ACK 丢失重放（`Clock` 位于下月）→ `spend_events.event_at` = 上月最后一秒（落在上月分区），重放 `Existing`。
  - `recovery::in_flight_stream_survives_connection_loss_and_settles_with_original_generation`（§11 PG 故障切换行，本地层）：dispatched 且 `LeaseKeeper` 运行；`terminate_own_backends(db, "<admission 池 application_name>")` 两次（间隔 500 ms）→ 续约在重连后成功、`lease_generation` 仍为 1；结算以 generation 1 成功。
  - `recovery::taken_over_worker_submits_evidence`：停止续约使租约过期并被恢复接管为 uncertain（generation 2）→ 原 worker 以 generation 1 `settle` → `StaleGeneration`；改用 `submit_evidence` → settled。
  - `recovery::no_takeover_within_ttl_after_pg_recovery`：`PgHealthSender` 依次发送 `ProbeFailed("timeout")`、`Ok` 后的一个 TTL 内，过期 dispatched 不被接管（仍 dispatched）；过期 reserved 被取消；TTL 后被接管；只发送 `SyncReplicationUnavailable` → `Ok` 同样触发宽限。
  - `app::admission::contract_pause_blocks_only_hard_budget_admissions`（R8）：deployment D 在暂停集合中 → `check(A, D, true)` 拒绝 `ContractPaused`，`check(A, D, false)` 通过；`clear_contract_pause` 后 ≤ 10 s 恢复。
  - `recovery::skip_locked_allows_parallel_recovery`：两个 `RecoveryLoop` 实例、50 个过期 op → 每个 op 恰被迁移一次（`lease_generation = 2`），无重复写。
  - `recovery::worker_is_gone_rules`（表驱动）：旧 owner 不在 live 集合 → true；在 live 集合且接管后不足一个 TTL → false；接管后超过一个 TTL → true。
  - `app::admission::backlog_blocks_only_the_offending_org_on_that_deployment`：org A 在 deployment D 上 101 个 uncertain（阈值 100）→ `check(A, D, false)` 拒绝；`check(B, D, false)`、`check(A, D2, false)` 通过。
  - `app::admission::platform_threshold_blocks_deployment_for_all`：platform 阈值 150，A、B 各 80 → `check(C, D, false)` 拒绝。
  - `app::billing::live::pg_failover_long_stream`（live，D11）：`LITELLM_TEST_PG_FAILOVER_*` 缺失时按 P1 D2 记 skipped；存在时对真实主备执行故障切换脚本，断言在途 operation 以原 generation 结算或经 `submit_evidence` 结算、已确认终态不丢。
- [ ] **Step 2: 运行确认失败**：`cargo test --profile release-fast --test test_suite -- app::billing::recovery app::billing::crash app::admission::backlog` → FAIL。
- [ ] **Step 3: 实现**；`xtask sqlx-prepare`。
- [ ] **Step 4: 运行确认通过** → passed（live 用例在 `local` 模式记 skipped）。
- [ ] **Step 5: Commit**：`feat(app): add billing leases, recovery, backlog isolation and crash-point coverage`。

---

### Task 12: 分区预创建与清理、billing 归档与墓碑（§8.16 两个任务行，§8.7.1 墓碑，D23；R3）

**Files:**
- Create: `crates/ports/src/partitions.rs`、`crates/infra-postgres/src/billing/archive.rs`、`crates/app/src/jobs/{partitions.rs, archive.rs}`；Modify: `crates/ports/src/lib.rs`、`crates/infra-postgres/src/partitions.rs`（实现 port）、`crates/app/src/jobs/mod.rs`
- Test: `tests/test_suite/suite/app/jobs_p2.rs`

**Interfaces:**
- Consumes: Task 7（`litellm_infra_postgres::partitions` 的三个函数，只在 infra 内部使用）、Task 8/10；P1 `app::jobs::{Job, Schedule}`、`ports::jobs::{LeaderLease, JobError}`（**app 不调用 infra**：围栏 `fence` 只在 infra 的 repo 实现内部执行，app 经 port 方法传入 `&LeaderLease`，R3/R6）
- Produces:
  - `ports::partitions::{PartitionedTable { SpendEvents, BillingArchive }（`name()`）, trait PartitionMaintenanceRepo: Send + Sync { fn ensure(&self, lease: &LeaderLease, t: PartitionedTable, ahead_months: i32) -> impl Future<Output = Result<i32, JobError>> + Send; fn drop_before(&self, lease: &LeaderLease, t: PartitionedTable, cutoff: jiff::Timestamp) -> impl Future<Output = Result<i32, JobError>> + Send; fn default_rows(&self, t: PartitionedTable) -> impl Future<Output = Result<i64, JobError>> + Send; fn open_operation_floor(&self) -> impl Future<Output = Result<Option<jiff::Timestamp>, JobError>> + Send /*最早未终态 operation 的 event_at*/; }`；`litellm_infra_postgres::partitions::PgPartitionMaintenance::new(pools: &PgPools)` 实现它（每个写方法一个事务，以 `fence` 开头）
  - `BillingRepo::archive_batch(&self, lease: &LeaderLease, older_than: Duration, limit: u32) -> Result<u64, BillingError>`：一个事务（infra 内以 `fence` 开头），选取 `terminal_at < now − older_than` 且其 `event_at` 所在分区已越过 `spend_events.retention` 的终态 op（`FOR UPDATE SKIP LOCKED LIMIT $n`），在同一条 CTE 语句中插入 `billing_operations_archive`（`request_month` = request ULID 月）与 `billing_operation_tombstones`（按 operation_id，供结算重放路径 S1b，D3/R9），并删除主表行与其 `budget_reservations`（`billing_resolutions` 与 `parent_operation_id` 不建外键）
  - `app::jobs::{PartitionMaintenance<P: PartitionMaintenanceRepo> { ahead_months: 3, retention: 13 个月, max_bytes: Option<u64> } as Job（"partition_maintenance"，Every(24h)，admin_only true）, BillingArchive<B: BillingRepo> { older_than: max_lease_ttl × 2 + reconciliation_sla（默认 30 天） } as Job（"billing_archive"，Every(24h)，admin_only true）}`；`cutoff` 计算（D23）在 app：`min(now − retention, month_start(open_operation_floor))`；`admin_only` 是"哪些 role 运行该任务"的唯一权威：server 在所有 role 上注册全部任务，由 P1 `JobScheduler` 按 `!admin_only || role.runs_admin_jobs()` 过滤（re-review #2）
  - 幂等记录清理任务（`IdempotencyCleanup`）不在本任务：它依赖 Task 16 定义的 `IdempotencyRepo`，随 Task 16 交付（R3，顺序一致）
- **承接说明（Task 7 评审）**：
  - `PartitionMaintenance` 先做 `default_rows` 检查与告警（ERROR `partition_default_has_rows` + `ops` 事件），再调 `ensure`；`ensure` 的错误原样上报（不吞、不改写）——DEFAULT 中已有某月的行会使该月 `CREATE … PARTITION OF` 失败并回滚整个 `ensure` 调用（D23），告警在前才不会被该失败掩盖。
  - 维护事务内 `SET LOCAL lock_timeout`（`CREATE … PARTITION OF` 与 `DETACH PARTITION` 对父表取 ACCESS EXCLUSIVE 锁，不得长时间阻塞结算写入）；超时即本次失败、下次运行重试。
- [x] **Step 1: 写失败测试**（`#[serial_test::serial(pg_heavy)]`）：
  - `jobs_p2::partitions_are_created_three_months_ahead`：运行一次 → `spend_events` 与 `billing_operations_archive` 各有当月 + 3 个分区。
  - `jobs_p2::default_partition_rows_are_reported`：以 `query!` 删除当月分区后写入一行 spend_event（落入 DEFAULT）→ 任务记 ERROR `partition_default_has_rows`（日志捕获断言）与一行 `event_outbox(kind='ops')`。
  - `jobs_p2::cleanup_skips_partitions_with_open_operations`：保留期设为 0、存在一个 event_at 在当月的 uncertain op → 当月分区不被删除；op 终态后再运行 → 删除。
  - `jobs_p2::month_start_writes_never_hit_default`（§11"月初零点附近持续写入"）：`ensure` 后对"当月最后一秒"与"下月第一秒"的 `event_at`（经 `backdate_admitted_operation` 构造）各结算一笔 → 均落在命名分区，DEFAULT 计数 0。
  - `jobs_p2::archive_moves_old_final_operations`：终态且超期的 op → 主表无该行、archive 与 tombstones 各一行；未决与未超期的不动。
  - `jobs_p2::replay_after_archive_is_rejected_by_tombstone`（§11 ACK 丢失行"明细清理后墓碑仍阻止重复结算"）：归档后以同一 `OperationKey` 再 `admit` → `AdmitError::Fenced`；以原 operation id `settle` → `Existing`（来自 tombstones），span `billing.settle_txn` 的 `db.statements = 3`、`db.statements_after_lock = 0`。
  - `jobs_p2::fenced_job_writes_nothing`：以旧 epoch 的 lease 调 `archive_batch`、`PartitionMaintenanceRepo::drop_before` → `JobError::Fenced`，主表与分区不变。
- [x] **Step 2: 运行确认失败**：`cargo test --profile release-fast --test test_suite app::jobs_p2` → FAIL。
- [x] **Step 3: 实现**；`xtask sqlx-prepare`。
- [x] **Step 4: 运行确认通过** → passed。
- [x] **Step 5: Commit**：`feat(app): add partition maintenance and billing archive jobs behind ports`。

---
### Task 13: `schema.sql` 租户与身份表、`api_keys` 签发列、快照行扩展（§6.1、§6.3、§9，P1 D35，PF5、PF6、PF10，D14、D15、D19、D29、D30）

**Files:**
- Modify: `scripts/schema.sql`、`crates/ports/src/config.rs`（行类型加法扩展）、`crates/infra-postgres/src/snapshot.rs`（查询加列）、`tests/test_suite/src/tenant.rs`（夹具写签发列，D37）
- Test: `tests/test_suite/suite/infra_postgres/tenancy.rs`（约束）；Modify: `suite/infra_postgres/snapshot.rs`（P1 用例断言新字段）

**DDL（契约）：**

```sql
-- organizations 追加列
  allowed_models text[] NOT NULL DEFAULT '{}', is_system boolean NOT NULL DEFAULT false,
  end_user_auto_create boolean NOT NULL DEFAULT true, end_user_cap integer NOT NULL DEFAULT 100000 CHECK (end_user_cap >= 0),
  end_user_default_policy jsonb,
-- organizations 插入触发器函数（P1 PF12 的同一函数）追加：INSERT INTO org_end_user_quota (org_id) VALUES (NEW.id) ON CONFLICT DO NOTHING
-- teams 追加列
  allowed_models text[] NOT NULL DEFAULT '{}', model_aliases jsonb NOT NULL DEFAULT '{}', blocked boolean NOT NULL DEFAULT false,
  allowed_tags text[] NOT NULL DEFAULT '{}', default_tags text[] NOT NULL DEFAULT '{}',
  end_user_sources text[] NOT NULL DEFAULT '{header,body_user}', priority_class text, is_system boolean NOT NULL DEFAULT false,
  ptu_share numeric CHECK (ptu_share > 0 AND ptu_share <= 1)
  -- UNIQUE (id, org_id) 已在 Task 7 加入，此处不重复（R11）

CREATE TABLE users (
  id uuid PRIMARY KEY, email text NOT NULL, idp_subject text,
  status text NOT NULL DEFAULT 'active' CHECK (status IN ('active','disabled','scim_deactivated')),
  platform_role text CHECK (platform_role IN ('platform_admin','platform_viewer','billing_admin')),
  home_org_id uuid REFERENCES organizations (id), session_epoch bigint NOT NULL DEFAULT 0,
  created_at timestamptz NOT NULL DEFAULT now(), updated_at timestamptz NOT NULL DEFAULT now(),
  version bigint NOT NULL DEFAULT 1 CHECK (version >= 1), deleted_at timestamptz
);
CREATE UNIQUE INDEX users_email_live ON users (lower(email)) WHERE deleted_at IS NULL;
-- credentials.owner_user_id 补外键 REFERENCES users (id)（P1 D35）
CREATE TABLE projects (
  id uuid PRIMARY KEY, org_id uuid NOT NULL, team_id uuid NOT NULL, name text NOT NULL, limit_policy jsonb,
  allowed_models text[] NOT NULL DEFAULT '{}', priority_class text,
  created_at …, updated_at …, version …, deleted_at timestamptz,
  FOREIGN KEY (team_id, org_id) REFERENCES teams (id, org_id), UNIQUE (id, team_id)
);
CREATE TABLE memberships (
  id uuid PRIMARY KEY, user_id uuid NOT NULL REFERENCES users (id), org_id uuid NOT NULL REFERENCES organizations (id),
  team_id uuid, role text NOT NULL CHECK (role IN ('org_admin','team_admin','project_admin','member','viewer')),
  project_id uuid, limit_policy jsonb, created_at …, updated_at …, version …,
  FOREIGN KEY (team_id, org_id) REFERENCES teams (id, org_id),
  FOREIGN KEY (project_id, team_id) REFERENCES projects (id, team_id),
  CHECK ((role = 'org_admin') = (team_id IS NULL)), CHECK ((role = 'project_admin') = (project_id IS NOT NULL)),
  UNIQUE NULLS NOT DISTINCT (user_id, org_id, team_id, project_id)
);
CREATE TABLE service_accounts (
  id uuid PRIMARY KEY, org_id uuid NOT NULL, team_id uuid NOT NULL, name text NOT NULL,
  role text NOT NULL CHECK (role IN ('team_admin','project_admin','member','viewer')),
  status text NOT NULL DEFAULT 'active' CHECK (status IN ('active','disabled')), created_by_user_id uuid NOT NULL REFERENCES users (id),
  created_at …, updated_at …, version …, deleted_at timestamptz,
  FOREIGN KEY (team_id, org_id) REFERENCES teams (id, org_id)
);
CREATE TABLE tags (
  id uuid PRIMARY KEY, org_id uuid NOT NULL REFERENCES organizations (id), name text NOT NULL, limit_policy jsonb,
  created_at …, updated_at …, version …, deleted_at timestamptz
);
CREATE UNIQUE INDEX tags_org_name_live ON tags (org_id, name) WHERE deleted_at IS NULL;
CREATE TABLE end_users (
  id uuid PRIMARY KEY, org_id uuid NOT NULL REFERENCES organizations (id), external_id text NOT NULL CHECK (length(external_id) BETWEEN 1 AND 512),
  limit_policy jsonb, blocked boolean NOT NULL DEFAULT false, created_at timestamptz NOT NULL DEFAULT now(), version …,
  UNIQUE (org_id, external_id)
);
CREATE TABLE org_end_user_quota (org_id uuid PRIMARY KEY REFERENCES organizations (id), used integer NOT NULL DEFAULT 0 CHECK (used >= 0));
CREATE TABLE grants (
  id uuid PRIMARY KEY, model_group_id uuid REFERENCES model_groups (id),
  org_id uuid REFERENCES organizations (id), team_id uuid REFERENCES teams (id), project_id uuid REFERENCES projects (id),
  created_by_user_id uuid NOT NULL REFERENCES users (id), created_at timestamptz NOT NULL DEFAULT now(),
  CHECK (num_nonnulls(model_group_id) = 1), CHECK (num_nonnulls(org_id, team_id, project_id) = 1),
  UNIQUE NULLS NOT DISTINCT (model_group_id, org_id, team_id, project_id)
);
-- api_keys 追加列（P1 D35）
  owner_user_id uuid REFERENCES users (id), owner_service_account_id uuid REFERENCES service_accounts (id), project_id uuid,
  name text, key_hash bytea UNIQUE CHECK (octet_length(key_hash) = 32), key_prefix text CHECK (key_prefix ~ '^[0-9A-Za-z]{8}$'), issued_at timestamptz,
  scopes text[] NOT NULL DEFAULT '{inference}', allowed_models text[] NOT NULL DEFAULT '{}', allowed_tags text[] NOT NULL DEFAULT '{}',
  default_tags text[] NOT NULL DEFAULT '{}', end_user_sources text[], limit_policy jsonb, priority_class text, bound_role text,
  kind text NOT NULL DEFAULT 'standard' CHECK (kind IN ('standard','sandbox_session','oauth_session')),
  origin text NOT NULL DEFAULT 'manual' CHECK (origin IN ('manual','cli_login','jwt_mapping')),
  expires_at timestamptz, predecessor_key_id uuid REFERENCES api_keys (id), claim_expires_at timestamptz, grace_until timestamptz,
  rotation_interval_s bigint CHECK (rotation_interval_s > 0), next_rotation_at timestamptz, deleted_at timestamptz,
  FOREIGN KEY (team_id, org_id) REFERENCES teams (id, org_id),
  CHECK (num_nonnulls(owner_user_id, owner_service_account_id) = 1),
  CHECK ((issued_at IS NULL) = (key_hash IS NULL) AND (key_hash IS NULL) = (key_prefix IS NULL)),
  CHECK (issued_at IS NOT NULL OR state IN ('pending_claim','expired','revoked')),
  CHECK (state <> 'pending_claim' OR (predecessor_key_id IS NOT NULL AND claim_expires_at IS NOT NULL AND issued_at IS NULL)),
  CHECK (state <> 'rotating' OR grace_until IS NOT NULL),
  CHECK ((owner_service_account_id IS NULL) = (bound_role IS NULL))
CREATE UNIQUE INDEX api_keys_one_pending_per_predecessor ON api_keys (predecessor_key_id) WHERE state = 'pending_claim';
CREATE INDEX api_keys_team ON api_keys (team_id) WHERE deleted_at IS NULL;
-- model_groups 追加：aliases text[] NOT NULL DEFAULT '{}', admission jsonb NOT NULL DEFAULT '{}'（D14）
-- model_groups 与 deployments 各追加：deleted_at timestamptz（R4：§6.1 软删除；P1 快照查询 snapshot.rs 同步加 WHERE deleted_at IS NULL；(owner_org, name) 唯一索引改为 WHERE deleted_at IS NULL 的部分唯一索引）
-- deployments 追加：rpm bigint CHECK (rpm > 0), tpm bigint CHECK (tpm > 0), ptu_count integer CHECK (ptu_count > 0),
--                    cost_per_ptu_per_hour numeric CHECK (cost_per_ptu_per_hour >= 0)
CREATE TABLE audit_log (
  id uuid PRIMARY KEY, at timestamptz NOT NULL DEFAULT clock_timestamp(), actor_kind text NOT NULL CHECK (actor_kind IN ('user','key','master_key','system')),
  actor_id text NOT NULL, action text NOT NULL, target_kind text NOT NULL, target_id text NOT NULL, org_id uuid, details jsonb NOT NULL DEFAULT '{}'
);
CREATE INDEX audit_log_org_at ON audit_log (org_id, at);
CREATE TABLE bootstrap_state (id smallint PRIMARY KEY CHECK (id = 1), initialized_at timestamptz NOT NULL DEFAULT now(), initialized_by_user_id uuid NOT NULL REFERENCES users (id));
```

（`…` 表示与 P1 实体表相同的 `created_at`、`updated_at`、`version` 三列定义。）

**Interfaces:**
- Consumes: Task 2（`LimitPolicy`、`EndUserId`、`MembershipId`）、Task 5（`GroupAdmission` 定义于 `domain::admission::priority`）；P1 `SnapshotSource`、`ConfigSnapshotData`
- Produces（ports 行类型加法扩展，P1 快照查询同步）：
  - `OrgRow { …, allowed_models: Vec<String>, end_user_auto_create: bool, end_user_cap: u32, end_user_default_policy: Option<LimitPolicy>, is_system: bool }`
  - `TeamRow { …, allowed_models: Vec<String>, model_aliases: BTreeMap<String, String>, blocked: bool, allowed_tags: Vec<String>, default_tags: Vec<String>, end_user_sources: Vec<EndUserSource>, priority_class: Option<String>, ptu_share: Option<Decimal>, is_system: bool }`
  - `ModelGroupRow { …, aliases: Vec<String>, admission: GroupAdmission }`；`DeploymentRow { …, rpm: Option<u64>, tpm: Option<u64>, ptu_count: Option<u32>, cost_per_ptu_per_hour: Option<Decimal> }`
  - `OrgConfig { …, projects: Vec<ProjectRow>, tags: Vec<TagRow>, grants: Vec<GrantRow> }`（`ProjectRow { id, team_id, name, limit_policy, allowed_models, priority_class, version }`、`TagRow { id, name, limit_policy, version }`、`GrantRow { id, model_group_id, grantee: Grantee { Org(OrgId) | Team(TeamId) | Project(ProjectId) } }`；全局 model group 的 grant 按被授予方所在组织放入该组织的 `OrgConfig`，§6.3"已授权给调用方"）
- [x] **Step 1: 写失败测试**：
  - `tenancy::schema::issued_key_requires_hash_prefix_and_issued_at`：`state='active'`、`key_hash` 为空 → `23514`。
  - `tenancy::schema::one_pending_claim_per_predecessor`：同一前任两行 pending → `23505`；前一行置 expired 后再插入成功。
  - `tenancy::schema::key_has_exactly_one_owner`：两个 owner 都空 → `23514`。
  - `tenancy::schema::service_account_key_binds_a_role`：SA 所有的 key `bound_role` 为空 → `23514`。
  - `tenancy::schema::grant_references_exactly_one_resource_and_grantee`。
  - `tenancy::schema::org_insert_creates_quota_and_revision_rows`：插入组织 → `org_end_user_quota.used = 0`、`config_revision` 行存在（P1 PF12）。
  - `tenancy::schema::membership_role_shape`：`org_admin` 带 team → `23514`；`member` 无 team → `23514`。
  - `snapshot::org_config_carries_projects_tags_and_grants`（扩展 P1 用例）：建 project、tag、全局 model group 并授予该组织 → `load_full()` 的 `OrgConfig` 含三者；`ModelGroupRow.admission.default_priority = 0.25`（默认值）。
  - `snapshot::soft_deleted_groups_and_deployments_are_excluded`（R4）：软删除一个组织私有 model group 及其 deployment → `load_full()` 不含二者；同名新组可再创建（部分唯一索引）。
- [x] **Step 2: 运行确认失败**：`cargo test --profile release-fast --test test_suite -- infra_postgres::tenancy infra_postgres::snapshot` → FAIL。
- [x] **Step 3: 实现**（schema 先行 → `db-reset` → Rust → `sqlx-prepare`）；P1 的快照与重载测试全部仍通过。
- [x] **Step 4: 运行确认通过** → passed。
- [x] **Step 5: Commit**：`chore(db): add users, memberships, projects, service accounts, tags, end users, grants and key issuance columns`。

---

### Task 14: 租户用例：组织、team、project、用户、成员、ServiceAccount、tag、grant 与限额写入（§6.1、§6.3、§8.11.2 的 P2 子集，路线图 P10 carry (1)(2)，D5、D17、D30）

**Files:**
- Create: `crates/ports/src/tenancy.rs`、`crates/infra-postgres/src/tenancy.rs`、`crates/app/src/admin/{mod.rs, tenancy.rs}`；Modify: 各 `lib.rs`
- Test: `tests/test_suite/suite/app/tenancy.rs`

**Interfaces:**
- Consumes: Task 6（`role_ceiling_allows`、`Role::name`）、Task 8（`refresh_limit_copies`）、Task 13；P1 `revision::bump`、`ports::clock::{Clock, IdGen}`；P0 `authz::{authorize, Subject, Action, Target}`
- Produces:
  - `ports::tenancy::{Actor { pub subject: Subject, pub audit_id: String }, NewOrg { name }, NewTeam { org, name }, NewProject { team, name }, NewUser { email, platform_role: Option<Role> }, NewMembership { user, org, team: Option<TeamId>, project: Option<ProjectId>, role: Role }, NewServiceAccount { team, name, role: Role }, NewTag { org, name, policy: Option<LimitPolicy> }, NewGrant { model_group: ModelGroupId, grantee: Grantee }, LimitTarget { Org(OrgId) | Team(TeamId) | Project(ProjectId) | Key(ApiKeyId) | Membership(MembershipId) | Tag(TagId) | EndUser(EndUserId) }, TenancyError { Forbidden, RoleAboveActor, NotFound, Conflict(String), Validation(String), Persistence(String) }}`
  - `ports::tenancy::trait TenancyRepo`（每方法一个事务，写实体 + 同事务 bump 受影响组织 revision（D17）+ `audit_log` 行 + `admin_audit` outbox 行）：`create_org(&self, actor_audit: &str, o: NewOrg, id: OrgId, system_team: TeamId) -> Result<(), TenancyError>`（同事务建 `org-system` team，D30）、`create_team`、`create_project`、`create_user`、`add_membership`、`create_service_account`、`create_tag`、`grant`、`revoke_grant`、`set_limit_policy(&self, target: LimitTarget, policy: Option<LimitPolicy>, expected_version: u64) -> Result<u64, TenancyError>`（版本 CAS；同事务 `refresh_limit_copies`）、`load_target(&self, r: TargetRef) -> Result<Target, TenancyError>`（Target 一律由 DB 行构造：读 team 行得 org，读 project 行得 team 与 org，P10 carry (1)）
  - `app::admin::tenancy::Tenancy<R: TenancyRepo, C: Clock, G: IdGen>` 的同名用例：每个先 `repo.load_target` 构造 `Target` → `authorize(actor.subject, Write(resource), target)` → 涉及角色的写入以同一个 `Target` 另调 `role_ceiling_allows(actor_grants, granted, &target)`（P10 carry (2)）→ `LimitPolicy` 经 domain 校验 → repo
- [x] **Step 1: 写失败测试**：
  - `tenancy::create_org_bumps_revision_and_creates_system_team`：org 的 revision = 1（触发器建行后 bump 一次）；`teams` 有 `org-system`、`is_system = true`；`audit_log` 一行、outbox `admin_audit` 一行。
  - `tenancy::target_comes_from_db_rows_not_input`（P10 carry (1) 负向）：OrgAdmin(org A) 以 `team_id ∈ B` 调 `create_project` → `Forbidden`（Target 由 DB 得 org B），B 无新行。
  - `tenancy::team_admin_cannot_grant_org_admin`（P10 carry (2)）：TeamAdmin(T) `add_membership(role = OrgAdmin)` → `RoleAboveActor`；`role = Member` → 成功。
  - `tenancy::org_admin_cannot_touch_platform_admin`：OrgAdmin 修改平台管理员的成员关系 → `RoleAboveActor`。
  - `tenancy::service_account_role_not_above_creator`：Member 创建 `team_admin` 角色的 SA → `RoleAboveActor`。
  - `tenancy::set_limit_policy_is_versioned_and_refreshes_accounts`：team 已有当前周期账户 → `set_limit_policy(hard 0.50, expected_version = 1)` 返回 2，账户 `hard_limit = 0.50`、`policy_version = 2`；以 `expected_version = 1` 再写 → `Conflict`。
  - `tenancy::invalid_policy_is_rejected`：soft > hard → `Validation`，无写入。
  - `tenancy::grant_makes_global_group_resolvable`：grant 前 `resolve_model_group`（以快照 `OrgConfig` 构造候选）→ `None`；grant 后 → 该组；`revoke_grant` 后 → `None`；每次写 bump 该组织 revision。
  - `tenancy::tag_names_unique_per_org`：同组织同名 → `Conflict`，不同组织可同名。
- [x] **Step 2: 运行确认失败**：`cargo test --profile release-fast --test test_suite app::tenancy` → FAIL。
- [x] **Step 3: 实现**；`xtask sqlx-prepare`。
- [x] **Step 4: 运行确认通过** → passed。
- [x] **Step 5: Commit**：`feat(app): add tenancy use cases with db-sourced targets and role ceilings`。

---

### Task 15: 生命周期级联矩阵（§6.1 级联表，D26）

**Files:**
- Create: `crates/app/src/admin/cascade.rs`；Modify: `crates/ports/src/tenancy.rs`、`crates/infra-postgres/src/tenancy.rs`
- Test: `tests/test_suite/suite/app/cascade.rs`

**Interfaces:**
- Consumes: Task 14、Task 8（`billing_operations` 未决计数）
- Produces:
  - `TenancyRepo::{delete_team(&self, team: TeamId, cascade: CascadeMode { Reject, Revoke }) -> Result<CascadeEffects, TenancyError>, delete_org(&self, org: OrgId) -> Result<CascadeEffects, TenancyError>, remove_member(&self, membership: MembershipId) -> Result<CascadeEffects, TenancyError>, disable_user(&self, user: UserId) -> Result<CascadeEffects, TenancyError>, delete_model_group(&self, id: ModelGroupId) -> …, delete_credential(&self, id: CredentialId) -> …}`
  - `TenancyError::CascadeConflict { kind: ConflictKind { ActiveKeys, PendingOperations, Teams, Grants, Deployments }, count: u64 }`（映射 `DomainError::CascadeConflict`）
  - `CascadeEffects { pub revoked_keys: u64, pub blocked_keys: u64, pub revoked_pending: u64, pub disabled_service_accounts: u64, pub bumped_orgs: BTreeSet<OrgId>, pub deferred: Vec<DeferredEffect { ResponsesInaccessible, L2NamespaceRetired, DekCryptoShred, OauthGrantsRevoked } > }`（`deferred` 列出由 P3/P4/P6 消费的效果，D26；P2 不做空实现）
- [x] **Step 1: 写失败测试**：
  - `cascade::delete_team_with_active_keys_is_409`：2 个 active key → `CascadeConflict { ActiveKeys, 2 }`，team 未删除。
  - `cascade::delete_team_with_revoke_cascade`：`Revoke` → key 全部 revoked、SA disabled、team `deleted_at` 非空，同一事务（中途注入失败——以并发事务持有某 key 行锁并设 `lock_timeout` 300 ms → 整体回滚，无部分吊销）。
  - `cascade::pending_operations_block_team_and_org_deletion`：team 下有 reserved/dispatched/uncertain op 各 1 → `CascadeConflict { PendingOperations, 3 }`。
  - `cascade::delete_org_requires_no_teams`：有非系统 team → `CascadeConflict { Teams, n }`；删除后组织私有 model group/deployment 软删除、grants 删除、`deferred` 含 `DekCryptoShred`、账本行仍在。
  - `cascade::org_deletion_soft_deletes_private_resources_and_reloads_snapshot`（R4）：删除组织后其私有 `model_groups`/`deployments` 的 `deleted_at` 非空，快照重载后不再出现；全局资源不受影响。
  - `cascade::remove_member_revokes_their_team_keys`：成员在 T 的 2 个 key revoked，其在 T2 的 key 不变。
  - `cascade::disable_user_blocks_keys_and_revokes_pending`：active key → blocked(`owner_disabled`)；已 admin 封禁的 key → reasons `{admin, owner_disabled}`；rotating key → revoked（§6.6 回写）；pending_claim → revoked；`session_epoch` +1；涉及的每个组织 revision +1。
  - `cascade::global_resource_with_grant_is_409`、`cascade::credential_referenced_by_deployment_is_409`。
- [x] **Step 2: 运行确认失败**：`cargo test --profile release-fast --test test_suite app::cascade` → FAIL。
- [x] **Step 3: 实现**；`xtask sqlx-prepare`。
- [x] **Step 4: 运行确认通过** → passed。
- [x] **Step 5: Commit**：`feat(app): enforce the lifecycle cascade matrix for teams, orgs, members and users`。

---

### Task 16: key 用例与幂等（§6.1 key 轮换/待领取/领取、§8.11、§8.11.3，D18、D27、D28，§11 自动轮换行）

**Files:**
- Create: `crates/ports/src/{keys.rs, idempotency.rs}`、`crates/infra-postgres/src/{keys.rs, idempotency.rs}`、`crates/app/src/admin/keys.rs`；Modify: `crates/ports/src/clock.rs`（`SecretRng`）、`crates/app/src/lib.rs`（`OsSecretRng`）、`crates/app/Cargo.toml`（`rand`）、根 `Cargo.toml`（`rand` 移入 workspace 依赖）
- Test: `tests/test_suite/suite/app/keys.rs`

**Interfaces:**
- Consumes: Task 6（`render_key`、`parse_key`、`KeyHash`、`lifecycle_due`）、Task 13–14；P0 `state::api_key::transition`；P1 `util::secret::SecretValue`
- Produces:
  - `ports::clock::trait SecretRng: Send + Sync { fn fill(&self, buf: &mut [u8]); }`；`app::OsSecretRng`
  - `ports::idempotency::{IdempotencyKey { pub principal_id: String, pub key: String, pub request_sha256: [u8; 32] }, IdemState { New, InFlightOrCompleted { resource_id: Option<String>, response: Option<serde_json::Value> }, Mismatch }}`；`trait IdempotencyRepo { fn lookup(&self, k: &IdempotencyKey) -> impl Future<Output = Result<IdemState, KeyError>> + Send; fn delete_expired(&self, lease: &LeaderLease) -> …; }`（写入只在业务事务内，由 `KeyRepo` 方法完成）
  - `ports::keys::{NewKey { pub id: ApiKeyId, pub team: TeamId, pub project: Option<ProjectId>, pub owner: KeyOwner { User(UserId) | ServiceAccount(ServiceAccountId, Role) }, pub name: String, pub scopes: BTreeSet<KeyScope>, pub allowed_models: Vec<String>, pub allowed_tags: Vec<String>, pub default_tags: Vec<String>, pub limit_policy: Option<LimitPolicy>, pub expires_at: Option<Timestamp>, pub rotation_interval: Option<Duration> }, IssuedSecret { pub hash: KeyHash, pub prefix: KeyPrefix }, Issued { pub key: ApiKeyId, pub secret: SecretValue }, KeyError { Forbidden, NotFound, InvalidTransition(InvalidTransition), SecretAlreadyIssued { key: ApiKeyId }, IdempotencyMismatch, ClaimExpired, OwnerUnavailable, Persistence(String) }}`
  - **加锁顺序（Task 15 审核 C2）**：签发、轮换、领取、吊销、封禁在事务内按「组织 → team → project → key（id 序）」加锁；签发与领取对 team（及 project 所在 team）与 owner 用户行取 `FOR KEY SHARE`（用户行同时校验 `status = active`）并重查存活，使其与 `delete_team`、`delete_org`、`remove_member`、`disable_user` 级联串行化而不死锁
  - `ports::keys::trait KeyRepo`（每方法一个事务；签发类方法同事务写 `idempotency_keys(completed = true, resource_id)`、`audit_log`、`key_lifecycle` outbox（只含 id 与时间）、bump 组织 revision）：`create(&self, k: NewKey, s: IssuedSecret, idem: &IdempotencyKey, now: Timestamp)`、`rotate(&self, predecessor: ApiKeyId, new_id: ApiKeyId, s: IssuedSecret, grace_until: Timestamp, idem: &IdempotencyKey, now)`（锁前任且须 active；同事务吊销该前任已有 pending）、`create_pending(&self, predecessor: ApiKeyId, new_id: ApiKeyId, claim_expires_at: Timestamp, lease: &LeaderLease)`（`ON CONFLICT` 部分唯一索引 → 已存在则 no-op）、`claim(&self, pending: ApiKeyId, s: IssuedSecret, grace_until, idem, now)`（锁前任与 pending；重查 owner/team/org 可用、前任 active、未过期）、`revoke`、`block(reason)`、`unblock(reason)`、`apply_lifecycle(&self, key: ApiKeyId, event: ApiKeyEvent, lease: &LeaderLease, now)`
  - `app::admin::keys::Keys<R: KeyRepo, I: IdempotencyRepo, T: TenancyRepo, S: SecretRng, C: Clock, G: IdGen>`：`create/rotate/claim(&self, actor: &Actor, …, idem_key: &str, request: &serde_json::Value) -> Result<Issued, KeyError>`——顺序：权限（Target 由 DB 行，`Action::Write(Keys)`/`RotateKey`/`ClaimKey`；ServiceAccount 前任 key 以 `key:claim_self` 只能 claim 自身，P0 `ClaimNotSelf`）→ `lookup`（`Mismatch` → 422；已完成 → `SecretAlreadyIssued { key }`）→ 生成 secret（`SecretRng` → `render_key`）→ repo 事务 → 返回明文一次
- [x] **Step 1: 写失败测试**：
  - `keys::create_returns_plaintext_once_and_persists_only_hash`：返回 `sk-…` 匹配格式；`api_keys.key_hash = sha256(明文)`、`key_prefix` = 第 4–11 字符；对 `api_keys`、`idempotency_keys`、`audit_log`、`event_outbox` 全表的文本列与 jsonb 做 `LIKE '%' || <secret32> || '%'` 检索 → 0 行；`SpanCapture` 与日志捕获中无该子串。
  - `keys::same_idempotency_key_different_request_is_422`。
  - `keys::retry_after_success_is_409_with_key_id`：同键同请求重试 → `SecretAlreadyIssued { key }`，不生成第二个 hash。
  - `keys::rolled_back_issue_can_retry_with_same_key`：首次签发事务因并发持有 team 行锁 + `lock_timeout` 失败 → 无 `idempotency_keys` 行；同键重试成功。
  - `keys::rotate_requires_active_and_revokes_existing_pending`：前任 rotating 时再 rotate（新幂等键）→ `InvalidTransition`；前任有 pending 时 rotate → 该 pending revoked；前任 `rotating`、`grace_until = now + 24h`。
  - `keys::pending_claim_survives_restart_and_has_no_secret`（§11）：`create_pending` → 行 `issued_at/key_hash/key_prefix` 为空；丢弃全部 app 对象并以新连接池重建（模拟重启）→ `claim` 成功签发。
  - `keys::claim_is_issued_at_most_once_and_never_persists_plaintext`（Review Focus 5，§11）：同一 pending 并发 8 个 `claim`（同一幂等键 4 个、不同幂等键 4 个）→ 恰 1 个 `Issued`，其余 `SecretAlreadyIssued { key }` 或 `InvalidTransition`；明文检索同第一条用例为 0。
  - `keys::claim_rechecks_owner_and_expiry`：owner 禁用后 claim → `OwnerUnavailable`；`claim_expires_at` 已过 → `ClaimExpired`，旧 key 状态不变。
  - `keys::service_account_predecessor_claims_only_itself`：SA 前任 key（scopes `{key:claim_self}`）claim 自身的 pending → 成功；claim 其他 key → `Forbidden`；调用其他管理操作 → `Forbidden`。
  - `keys::lost_response_recovery_by_revoke_and_reissue`（§11）：claim 成功后丢弃明文 → 以旧 key（仍在宽限期）`revoke` 新 key → 以新幂等键 `rotate` 旧 key 失败（旧 key 已 rotating）→ 由 team_admin 以新幂等键 `create` 新 key 成功；旧 key 的 `grace_until` 未被延长。
  - `keys::active_record_cannot_be_claimed_again_after_idempotency_expiry`：删除幂等记录后再 claim 已 active 的记录 → `InvalidTransition`。
- [x] **Step 2: 运行确认失败**：`cargo test --profile release-fast --test test_suite app::keys` → FAIL。
- [x] **Step 3: 实现**；`xtask sqlx-prepare`。
- [x] **Step 4: 运行确认通过** → passed。
- [x] **Step 4b（R3）幂等记录清理任务**：`app::jobs::IdempotencyCleanup<I: IdempotencyRepo>` as Job（"idempotency_cleanup"，Every(1h)）调用 `IdempotencyRepo::delete_expired(&lease)`（infra 内以 `fence` 开头；`admin_only true`，re-review #2）；用例 `jobs_p2::idempotency_records_expire`：`expires_at < now` 的行被删、未过期保留；旧 epoch 的 lease → `JobError::Fenced`。
- [x] **Step 5: Commit**：`feat(app): issue, rotate and claim keys at most once with idempotency records`。

---

### Task 17: Redis 限流与并发许可：每作用域 Lua、补偿、结算、续约与降级（§8.2，A.3.3.1 统一语义，D12、D13、D34、D39）

**Files:**
- Create: `crates/ports/src/limits.rs`、`crates/infra-redis/src/limiter/{mod.rs, scripts.rs, keys.rs}`、`crates/infra-redis/src/lua/{scope_admit.lua, scope_compensate.lua, scope_settle.lua, permit.lua, iterations.lua}`（`include_str!`）；Modify: `crates/infra-redis/{src/lib.rs, Cargo.toml（litellm-domain）}`、`crates/ports/src/lib.rs`
- Create: `crates/app/src/admission/degrade.rs`（进程内降级计数，调用 domain）
- Test: `tests/test_suite/suite/infra_redis/{limiter.rs, limiter_equivalence.rs}`；Modify: `suite/infra_redis.rs` → `suite/infra_redis/mod.rs`（目录化，原用例移入 `client.rs`，内容不变）

**Interfaces:**
- Consumes: Task 2（`RateLimits`、`Enforce`、`RATE_LIMIT_MAX`）、Task 5（`EffectiveScope`、`priority::*`、`headers::ScopeUsage`）；P0 `ratelimit::{rotate, check, settle_delta, settle_daily, reserved_tokens, RetryAfter, WindowSpec}`；P1 `RedisClient::eval`、`KeySpace::scoped`、`Script::new`、`RedisError`
- Produces:
  - `ports::limits::{ScopeRequest { pub scope: LimitScope, pub limits: RateLimits, pub rpm_cost: u64 /*0 或 1*/, pub tpm_cost: u64, pub take_permit: bool, pub priority: Option<PriorityCheck { pub class: String, pub share: Decimal, pub saturation_threshold: Decimal, pub capacity_rpm: Option<u64>, pub capacity_tpm: Option<u64> }> }, AdmitRequest { pub request_token: String /*ULID*/, pub scopes: Vec<ScopeRequest>, pub precheck_only: bool /*第 1a 步*/, pub upstream_pressure: bool /*D39，执行期回写*/ }, ScopeGrant { pub scope: LimitScope, pub window_index: u64 /*tpm 窗口*/, pub rpm_window: u64, pub day: jiff::civil::Date, pub rpm_cost: u64, pub reserved_tokens: u64, pub permit: bool, pub priority: Option<GrantedClass { pub class: String, pub rpm_window: u64, pub tpm_window: u64 }>, pub usage: ScopeUsage } /*补偿所需的窗口与成本随 grant 携带，执行期回写*/, Rejection { kind, retry_after, limit_is_zero }::{from_check, into_outcome}, window_usage(..) -> ScopeUsage, AdmitOutcome { Admitted(Vec<ScopeGrant>), Rejected { scope: LimitScope, kind: LimitKind { Requests, Tokens, Concurrency, DailyTokens, PriorityShare, IterationCap }, retry_after: Option<RetryAfter>, limit_is_zero: bool, compensated: bool } }, LimiterError { Unavailable, Timeout, Command(String), InvalidRequest(String) /*rpm_cost > 1 或 tpm_cost > RATE_LIMIT_MAX，EVALSHA 前拒绝、不写入*/ }}`
  - `ports::limits::trait RateLimiter: Send + Sync { fn admit(&self, r: &AdmitRequest) -> impl Future<Output = Result<AdmitOutcome, LimiterError>> + Send; fn settle(&self, grants: &[ScopeGrant], actual_tokens: u64) -> impl Future<Output = Result<(), LimiterError>> + Send /*pipeline，不阻塞响应*/; fn hit_counter(&self, scope: &AuthFailureScope, limit: u64) -> impl Future<Output = Result<LimitCheck, LimiterError>> + Send /*认证失败计数，D35；`ports::limits::AuthFailureScope { Ip(std::net::IpAddr), KeyPrefix(KeyPrefix) }`，独立于 `ScopeKind`（不进账户与 rollup），键为 D13 的 `authfail:{ip:<ip>}`／`authfail_prefix:{prefix:<prefix8>}`，R9*/; fn incr_iterations(&self, org: OrgId, session: &str, max: u64) -> impl Future<Output = Result<LimitCheck, LimiterError>> + Send; fn compensate(&self, grants: &[ScopeGrant], token: &str) -> impl Future<Output = Result<(), LimiterError>> + Send /*精确回滚已准入 grant 的计数与 token 的许可（D-C2），执行期回写*/; fn upstream_pressure(&self, deployment: DeploymentId) -> impl Future<Output = Result<bool, LimiterError>> + Send /*D39，执行期回写*/; }`
  - `ports::limits::trait ConcurrencyLimiter: Send + Sync { fn renew(&self, scopes: &[LimitScope], token: &str, ttl: Duration) -> impl Future<Output = Result<u32, LimiterError>> + Send; fn release(&self, scopes: &[LimitScope], token: &str) -> impl Future<Output = Result<(), LimiterError>> + Send; }`（续约/释放均校验 token，只动自己的 member）
  - `litellm_infra_redis::limiter::{RedisLimiter::new(client: RedisClient, keys: KeySpace, permit_ttl: Duration /*默认 30s，续约 ttl/3*/) -> RedisLimiter}`
  - `app::admission::degrade::LocalLimiter::{new(live_instances: watch::Receiver<u32>), admit(&self, r: &AdmitRequest) -> AdmitOutcome, compensate(&self, grants: &[ScopeGrant])}`（D34；只调 domain `rotate/check/check_daily/uncount` 与优先级份额函数，限额 `ceil(limit / n)`；`take_permit` 且有 `max_concurrency` 的作用域返回 `Rejected { kind: Concurrency }`；不记日志，`ratelimit_degraded` 告警由 Task 21 发出）
- 语义：每个 `ScopeRequest` 一次 `EVALSHA scope_admit`（该作用域全部键同 hash tag，D13），各作用域**并行**发出（`futures::join_all`）；任一 `Rejected` → 对已 `Admitted` 的作用域并行发 `scope_compensate`（回滚其 rpm/tpm/tpd 增量并移除许可，D-C2）；`scope_admit` 内顺序：许可 ZSET 先 `ZREMRANGEBYSCORE` 清过期 → rpm → tpm（`tpm_cost` 由调用方以 `reserved_tokens` 计算）→ tpd（UTC 日键）→ 优先级份额（仅 group 饱和度 ≥ 阈值时检查 class 计数）→ 并发（`ZCARD < max`）；全部通过才写入（全有或全无）；时间取脚本内 `redis.call('TIME')`；`precheck_only` 只判定不写；拒绝时返回该计数器 `(prev, cur, elapsed_ms)`，Rust 以 domain `check` 计算 `retry_after`（D12）；`enforce = OnUpstreamPressure` 且无压力（D39）时该作用域不判定 rpm/tpm（仍计数）；`settle` 对每个 grant 用 domain `settle_delta`/`settle_daily` 得到 `SettleTarget`，以 `scope_settle` 应用到预占窗口或当前窗口
- [x] **Step 1: 写失败测试**：
  - `limiter_equivalence::domain_and_lua_agree`（路线图 Review Focus 第 4 条，D12）：表驱动 ≥ 40 行，每行 `(limit, cost, prev, cur, elapsed_ms)`（覆盖 limit 0、cost > limit、恰好等于、previous 权重 0/满、窗口末 59 999 ms、`RATE_LIMIT_MAX` 边界）：先以测试专用的状态写入（`HSET` 到本用例前缀键，`query` 之外的 redis 命令）构造计数器，再 `precheck_only` 调 Lua → 判定与 domain `check` 完全一致；拒绝时 Rust 侧 `retry_after` 与 domain 一致。
  - `limiter::rpm_sliding_window_matches_d_w1`（A.3.3.1 D-W1 的计数器层）：rpm 10；在窗口 0 的第 59 s 写入 10 次后，窗口 1 的第 1 s 第 1 个请求 → `Rejected{Requests}`，`retry_after.secs` 为整数且 = domain 计算值。
  - `limiter::tpm_reserves_input_plus_capped_output`（D-T1）：tpm 1000、输入 900、`max_output` 500 → `Rejected{Tokens}`。
  - `limiter::cross_scope_failure_compensates`（D-C2）：key 通过、team rpm 已满 → 结果 `Rejected{scope: team, compensated: true}`，key 的 rpm 计数与许可 ZSET 均恢复原值。
  - `limiter::limit_zero_is_flagged`（D-Z1）：`limit_is_zero = true`。
  - `limiter::permit_ttl_and_token_checked_renew`（D-C1、D-C3）：max_concurrency 2 → 第 3 个拒绝；以错误 token `renew` → 0；以正确 token `renew` 延长；不续约时 TTL 后第 3 个通过。
  - `limiter::settle_adjusts_reservation_window`：预占 1400、实际 600 → 同窗口计数 −800；跨两个窗口后结算实际 2000 → 当前窗口 +600、预占窗口不变（domain `settle_delta`）。
  - `limiter::tpd_uses_utc_day_key`：tpd 键名含 `YYYY-MM-DD`（Redis `TIME` 的 UTC 日期），TTL ≤ 172 800 s。
  - `limiter::priority_share_only_when_saturated`（D-P1/D-P2 计数器层）：group tpm 容量 1000、已用 400（40% < 50%）→ 默认类请求 600 tokens 通过；已用 600（60%）、默认类份额 0.2174 → 超出 217 的请求 `Rejected{PriorityShare}`。
  - `limiter::keys_share_one_slot_per_scope`：每个作用域的全部键 `hash_tag` 相同（P1 `CrossSlot` 守卫不触发）。
  - `limiter::redis_down_fails_closed_by_default` / `fail_open_uses_domain_share`（D34、D-R1）：`kill_client` 后 `admit` → `LimiterError::Unavailable`；降级配置下 `LocalLimiter`（live 实例数 4、rpm 10）每实例份额 `ceil(10 ÷ 4) = 3`，第 4 个请求被拒（断言值由 domain 公式计算）。
- [x] **Step 2: 运行确认失败**：`cargo test --profile release-fast --test test_suite infra_redis::limiter` → FAIL。
- [x] **Step 3: 实现**。
- [x] **Step 4: 运行确认通过** → passed。
- [x] **Step 5: Commit**：`feat(infra-redis): add per-scope atomic rate limit and concurrency scripts checked against domain`。

---

### Task 18: 附录 A.3.3.1 行为差异用例与 A.3.3 限流类 hook（D-* 全部 P2 可覆盖行，D14、D38）

**Files:**
- Test: `tests/test_suite/suite/infra_redis/limiter_diff.rs`（每条 D-* 一个用例，用例名即附录编号小写，便于 `xtask parity` 关联）
- Modify（仅当用例暴露缺口时）：Task 5、17 的实现文件

**Interfaces:**
- Consumes: Task 5、8、10、17；P1 `TestRedis`、`TestDb`
- Produces: 无新接口；附录 A.3.3.1 行到用例 id 的映射（Task 24 写入附录状态列）

**用例（真实 Redis 与 PG；"新期望"列逐条断言）：**

| 用例 | 断言 |
|---|---|
| `d_w1` | rpm 10，窗口 0 第 59 s 发 10 个，窗口 1 第 1 s 再发：第 1 个即被拒，`retry_after` 整数秒 |
| `d_w2` | 窗口序号与键名只来自 Redis `TIME`（`RedisLimiter` 不接受 `Clock`，不读实例时区）：两个实例对同一作用域写入同一键，合计计数 = 两者之和 |
| `d_a1` | 2 个 `RedisLimiter` 实例各并发 10 个（rpm 10）→ 合计通过恰 10 |
| `d_t1` | tpm 1000、输入 900、max_tokens 500 → 429 Tokens |
| `d_t2` | `tpm_basis = input`、输入 1000 其中 cache_read 800：`count_cache_read = false` 计 200，`true` 计 1000（经 `reserved_tokens`） |
| `d_t3` | 未设 max_tokens：group `default_max_output_tokens = 300` → 预占输出 300；未配置时 → domain 上下文容量上界（`Unboundable` 时硬预算作用域拒绝，经 Task 4） |
| `d_t4` | 客户端中途断开：`PartialEvidence` 结算，差额以 `settle_delta` 回调到预占窗口（Task 10 的结算 + 本任务的限流结算） |
| `d_c1` | max_parallel 2、单流持续 > 60 s（以续约维持；测试用 permit TTL 3 s、续约 1 s，持续 7 s）→ 期间第 3 个始终拒绝 |
| `d_c2` | 被 rpm 拒绝的请求不计入任何作用域、不占许可 |
| `d_c3` | 持有者不续约（模拟崩溃）→ TTL（3 × 续约间隔）后许可消失 |
| `d_z1` | 限额 0 → `limit_is_zero`，错误码 `limit_is_zero` |
| `d_r1` | Redis 不可用：默认 fail_closed（503）；`fail_open` → `ceil(limit ÷ 实例数)` 并告警 |
| `d_h1` | 成功响应头：通用最紧 + 逐作用域 v3 名（domain `render`，D1） |
| `d_h2` | 429 `retry-after` 为真实最早可准入秒数（整数），`reset_at` 为真实恢复时间 |
| `d_p1` | 模型 tpm 1000、3 个无优先级 key、已用 400 → 饱和度 40% 不执行池限额，可用到 1000 |
| `d_p2` | 饱和度 60%、`high` 0.9、默认 0.25 → 份额归一化 0.78/0.22，按份额拒绝 |
| `d_p3` | team 与 key 都有 priority → team 优先；请求头只能降级 |
| `d_b1` | 按模型预算 `period = Month`（旧 `30d`）→ 账户 `period_start` 为当月 1 日（经 Task 8 的准入） |
| `d_b2` | 按模型预算剩余 0.01、上界 0.05 → `BudgetExceeded`（402），无超支 |
| `d_s1` | `agent_session` 作用域预算剩余 0.01、上界 0.05 → `BudgetExceeded { scope: agent_session }`（错误码 `session_budget_exceeded` 的 domain 映射；agent session 的来源在 P9，本用例以 `LimitScope::owner(AgentSession, "<session>")` 直接构造预算作用域） |
| `d_i1` | 两组织相同 session_id、max_iterations 3 → 计数按组织隔离（`iter:{org:session}`），各自第 4 次被拒 |
| `d_ptu1` | team `ptu_share = 0.25`、group 中 PTU deployment（`ptu_count` 非空）的 `tpm` 之和 = 1000 → 估算 300 tokens 的请求被 Task 5 的 `ptu_share_check` 拒绝为 `request_exceeds_ptu_share`（400），250 通过 |
| E-P1H-1 | P1 交接闭环（M-8 后台任务监督） | P1 计划"P2 交接"最后一条已由分支 `feature/server-cli` 落地，细节与不重启理由见 P1 计划 E29。就绪新增 `tasks` 检查（任务结束时出现，值 `task_ended`），状态 `not_ready`。验收：`server::task_supervision::a_loop_that_ends_early_is_named_and_readiness_goes_off`（六个循环逐个）、`healthy_loops_keep_readiness_and_log_no_ended_task`、`unknown_fault_task_name_is_a_configuration_error`。待合并后一次编译验证 | `crates/server/src/{startup,config}.rs`、`crates/app/src/ops/readiness.rs` |

不在 P2 覆盖、在附录中标注归属阶段的行：`d_p4`（未授权的 `priority_reservation` 按 §8.17.4 表 C `skip_with_alert`，需要授权机制 → P6）、`d_bt1`/`d_bt2`（batch 文件解析与 `enqueued_tokens` 释放 → P4；P2 交付 `enqueued_tokens` 作用域的 `ScopeKind` 与 tpd 计数原语，P4 接入）。A.3.3 表中 `batch_redis_get`、`model_budget_shared_windows` 记"不适用（附理由）"（Task 24）；`model_max_budget_limiter` 的 `budget_fallbacks`（预算类错误触发 fallback）在 P3 随 fallback 链实现，P2 交付其前提（402 `BudgetExceeded` 携带作用域）。

- [x] **Step 1: 写失败测试**（上表全部用例）。
- [x] **Step 2: 运行确认失败**：`cargo test --profile release-fast --test test_suite infra_redis::limiter_diff` → FAIL（用例文件新建；若个别用例因 Task 17 已覆盖而直接通过，在提交正文列出）。
- [x] **Step 3: 实现缺口**：只修 Task 5、17 中被用例暴露的偏差（不新增接口）；`xtask sqlx-prepare`（若有 SQL 变更）。
- [x] **Step 4: 运行确认通过** → passed。
- [x] **Step 5: Commit**：`test(infra-redis): cover the a.3.3.1 limiter behavior differences on real redis`。

---
### Task 19: 认证：virtual key → Principal、缓存与失效、负缓存与失败限速、bootstrap 与 break-glass、管理角色来源（§8.1，A.3.7 virtual key，D17、D18、D29、D35）

**Files:**
- Create: `crates/ports/src/auth.rs`、`crates/infra-postgres/src/auth.rs`、`crates/app/src/auth/{mod.rs, cache.rs, bootstrap.rs}`；Modify: `crates/app/Cargo.toml`（`moka` 已在 workspace）
- Test: `tests/test_suite/suite/app/auth.rs`

**Interfaces:**
- Consumes: Task 5（`PrincipalFacts`、`allowed_models`）、Task 6、Task 13–16；P1 `SnapshotHandle::{load, subscribe_invalidations, is_admissible(&self, now: jiff::Timestamp, deadline: Duration) -> bool}`（R6）；Task 17 的 `RateLimiter::hit_counter`（认证失败计数，D35）
- Produces:
  - `ports::auth::{PrincipalRecord { pub key: KeyRow, pub team: TeamId, pub org: OrgId, pub project: Option<ProjectRow>, pub owner: OwnerRecord { User { id, status, platform_role, memberships: Vec<MembershipRow> } | ServiceAccount { id, status, role } }, pub membership_policy: Option<(MembershipId, Option<LimitPolicy>, u64)> }, trait PrincipalRepo { fn by_hash(&self, h: &KeyHash) -> impl Future<Output = Result<Option<PrincipalRecord>, AuthRepoError>> + Send; fn bootstrap_state(&self) -> …; fn bootstrap(&self, user: UserId, email: &str, platform_org: OrgId, platform_team: TeamId) -> …; }`
  - `app::auth::{Principal { pub key: ApiKeyId, pub org: OrgId, pub team: TeamId, pub project: Option<ProjectId>, pub user: Option<UserId>, pub scopes: BTreeSet<KeyScope>, pub facts: PrincipalFacts, pub subject: Subject, pub snapshot_generation: u64 }, AuthConfig { pub cache_ttl: Duration /*60s*/, pub cache_capacity: u64, pub negative_ttl: Duration /*10s*/, pub fail_threshold: u64 /*20/min*/, pub break_glass: bool, pub config_deadline: Duration /*与 P1 config_sync.deadline 一致，默认 120s*/ }, Credentials { Bearer(SecretValue) | XApiKey(SecretValue) | XLitellmApiKey(SecretValue) }（`util::secret::SecretValue`，`Debug` 打码，R9）, AuthError { Unauthenticated, Throttled { retry_after: RetryAfter }, Forbidden, NotReady, Persistence }}`
  - `app::auth::Authenticator<P: PrincipalRepo, L: RateLimiter, C: Clock>::{new(repo, limiter, snapshot: SnapshotHandle, clock, cfg), authenticate(&self, creds: &Credentials, source_ip: IpAddr) -> Result<Arc<Principal>, AuthError>, run_invalidation(&self, shutdown)}`：顺序 = 格式校验（失败 → `Unauthenticated`，计入 IP 失败计数）→ 失败计数超阈值 → `Throttled` → `snapshot.is_admissible(clock.now(), cfg.config_deadline)` 为 false → `NotReady`（503）→ 负缓存命中 → `Unauthenticated` → 正缓存 → 回源 `by_hash` → 常量时间比较 → 状态检查（`can_authenticate`、owner active、team 未 blocked、`expires_at`）→ 组装（effective limits 来自快照中 org/team/project 行与 key/membership 行）
  - `app::auth::admin_subject(record: &PrincipalRecord) -> Subject`：带 `admin:*` scope 的 key 以 owner user 的**当前**角色（`platform_role` + memberships）执行；SA key 以 `bound_role`；master key 只在 `initialized && break_glass` 时为 `PlatformAdmin`，且 `Action::Inference` 一律拒绝
  - `app::auth::bootstrap::{BootstrapState { Uninitialized, Initialized }, bootstrap(&self, master_key: &SecretValue, email: &str) -> Result<UserId, AuthError>}`
- [x] **Step 1: 写失败测试**：
  - `auth::valid_key_yields_principal_with_effective_limits`：经 `Keys::create` 签发的 key → `Principal.team/org` 正确，`facts.team.policy` = 快照中 team 策略，`scopes = {inference}`。
  - `auth::header_variants_are_equivalent`：`Bearer`、`x-api-key`、`x-litellm-api-key` 三种得到同一 Principal。
  - `auth::malformed_token_never_queries_pg`：`Bearer abc` → `Unauthenticated`，`by_hash` 调用计数（`PgPools` 的 auth 池 `pg_stat_activity`/span 计数）为 0。
  - `auth::unknown_hash_is_negatively_cached`：同一随机格式正确 key 两次 → 第二次不回源（span 计数 1）；10 s 后（`Clock` 前进不影响 moka 的真实时间——负缓存 TTL 用测试配置 300 ms）再回源。
  - `auth::failure_flood_from_one_ip_is_throttled`：同 IP 21 个无效 key → 第 21 个 `Throttled`，且不回源。
  - `auth::revoked_key_stops_after_invalidation`：认证成功（入缓存）→ `revoke`（同事务 bump org）→ 1 s 内 `authenticate` → `Unauthenticated`。
  - `auth::listen_loss_clears_cache_and_refuses_until_reload`（§11"吊销 key 后 LISTEN 断线重连"的 key 部分）：入缓存 → 以 `terminate_own_backends(db, "<listen application_name>")` 断开 LISTEN 的同时在另一连接吊销 key → 在快照重载完成前 `authenticate` → `NotReady`；重载后 → `Unauthenticated`。
  - `auth::rotating_key_authenticates_until_grace_elapses`：rotate 后旧 key 仍可认证；`apply_lifecycle(GraceElapsed)` 后不可。
  - `auth::blocked_team_or_disabled_owner_rejects`。
  - `auth::admin_role_follows_current_user_role`：admin key 的 owner 由 OrgAdmin 降为 Member 后 → `admin_subject` 的 grants 为 Member（不使用缓存中的旧角色：管理调用每次以 `by_hash` 读当前角色，§8.1"不依赖过期的 Principal 角色"）。
  - `auth::bootstrap_once_then_master_key_is_break_glass_only`：未初始化 → `bootstrap(master, "admin@example.com")` 成功并建 `platform-system` 组织与 team；再次 → `Conflict`；`break_glass = false` 时 master key 管理调用 → `Forbidden`；`true` 时成功并写 `audit_log`（`actor_kind = master_key`）与 outbox；任何情况下 master key 推理 → `Forbidden`。
  - `auth::pending_claim_never_authenticates`。
- [x] **Step 2: 运行确认失败**：`cargo test --profile release-fast --test test_suite app::auth` → FAIL。
- [x] **Step 3: 实现**；`xtask sqlx-prepare`。
- [x] **Step 4: 运行确认通过** → passed。
- [x] **Step 5: Commit**：`feat(app): authenticate virtual keys into principals with scoped cache invalidation`。

---

### Task 20: EndUser 识别、独立的 `resolve_end_user` 事务、配额、缓存与按频道分派的 LISTEN（§6.1、§8.2 锁顺序 ②，D15、D16，R1、R5，§11 EndUser 行）

**Files:**
- Create: `crates/ports/src/end_users.rs`、`crates/infra-postgres/src/end_users.rs`、`crates/app/src/end_users.rs`；Modify: `crates/ports/src/{lib.rs, config.rs}`（`SubscriptionEvent::EndUser`）、`crates/infra-postgres/src/listener.rs`（按频道分派，R5）、`crates/app/src/config/reloader.rs`（`SubscriptionEvent::EndUser` 转交给 EndUser 失效通道，不触发重载）
- Test: `tests/test_suite/suite/app/end_users.rs`、`tests/test_suite/suite/infra_postgres/snapshot.rs`（追加 R5 用例）

**Interfaces:**
- Consumes: Task 5（`pick_end_user`）、Task 13；P1 `PgConfigSubscription`（`listener.rs`：现状为每条通知按 `ConfigNotification::from_payload` 解析、失败即 `Lost`）、`ports::config::{SubscriptionEvent, ConfigSubscription}`、`app::config::reloader::Reloader`
- Produces:
  - `ports::end_users::{EndUserRow { pub id: EndUserId, pub org: OrgId, pub external_id: EndUserRef, pub policy: Option<LimitPolicy>, pub blocked: bool, pub version: u64 }, EndUserError { CapacityExceeded, AutoCreateDisabled, NotFound, Persistence(String) }, EndUserNotification { pub org: OrgId, pub external_id: EndUserRef }}`
  - `ports::end_users::trait EndUserRepo: Send + Sync { fn get(&self, org: OrgId, ext: &EndUserRef) -> impl Future<Output = Result<Option<EndUserRow>, EndUserError>> + Send; fn resolve_end_user(&self, org: OrgId, ext: &EndUserRef) -> impl Future<Output = Result<EndUserRow, EndUserError>> + Send /*D15 的独立短事务：插入或取得，配额行锁判定上限，上限时写 end_user_capacity outbox 行*/; fn block(&self, audit: &AuditEntry, org: OrgId, ext: &EndUserRef, blocked: bool) -> impl Future<Output = Result<(), EndUserError>> + Send; }`（`block` 同事务写 `audit_log` + `admin_audit` outbox 并 `pg_notify('litellm_end_users', …)`；无 `set_policy`：EndUser 策略唯一写入方为 `TenancyRepo::set_limit_policy(LimitTarget::EndUser)`，同事务 notify，见执行期裁定 E-T20-4）
  - `ports::config::SubscriptionEvent::EndUser(EndUserNotification)`（加法变更）；`PgConfigSubscription` 在同一直连会话上额外 `LISTEN litellm_end_users`，`next()` 按 `notification.channel()` 分派：`litellm_config` → 原逻辑；`litellm_end_users` → `EndUser(…)`（payload 不可读 → WARN 并丢弃该条，**不**置 `Lost`）；其他频道 → WARN 忽略
  - **去掉 `SubscriptionEvent` 的 `Copy`（re-review #1）**：P1 `ports/src/config.rs:189` 为 `#[derive(Debug, Clone, Copy, PartialEq, Eq)]`，`EndUser(EndUserNotification)` 含 `EndUserRef(String)`，不能是 `Copy`；改为 `#[derive(Debug, Clone, PartialEq, Eq)]`（`EndUserNotification` 派生 `Debug, Clone, PartialEq, Eq`）。依赖按值移动、不需要 `Copy` 的生产调用点（逐一核对后保持按值）：`app/src/config/reloader.rs:139–142`（`handle(&mut self, ev: SubscriptionEvent)` 按值 `match`）、`:183`（`ev = subscription.next() => self.handle(ev)`，只用一次）、`infra-postgres/src/listener.rs:46–60`（`lose()` 与 `next()` 构造并返回）；测试侧 `suite/infra_postgres/snapshot.rs` 与 `suite/app/config_reload.rs` 中若有对同一事件先比较再复用的写法，改为 `.clone()` 或按引用比较（实施时以编译错误为准一次性修完）
  - `app::end_users::{EndUserCache::new(repo, ttl /*60s*/, capacity), resolve(&self, org: &OrgConfig, team: &TeamRow, key_sources: Option<&[EndUserSource]>, ids: &RequestIdentities) -> Result<EndUserResolution { None, Known(EndUserRow) }, EndUserError>, evict(&self, n: &EndUserNotification), clear(&self)}`：缓存与一次无锁主键查询都未命中时调用 `resolve_end_user`（组织关闭自动创建 → `AutoCreateDisabled`，403），得到真实 `EndUserId` 后才进入 Redis 第 3 步与 PG 准入（D15/R1）；`Reloader` 收到 `EndUser(n)` 调 `evict`，收到 `Lost` 时同时 `clear`
- [x] **Step 1: 写失败测试**（并发用例 `#[serial_test::serial(pg_heavy)]`）：
  - `end_users::known_user_is_one_unlocked_read`：已存在的 EndUser 首次解析 → 一次主键查询，不执行 `resolve_end_user`；随后命中缓存不查库。
  - `end_users::unknown_user_is_created_before_admission`：首个请求 → `end_users` 一行、`org_end_user_quota.used = 1`；随后的准入 span `billing.admit_txn` 仍为 `db.statements = 5`（准入事务内无 EndUser 语句，R1），operation 的 `end_user_id` 等于该行 id，Redis 的 end_user 作用域键使用同一 id。
  - `end_users::concurrent_unknown_users_respect_cap`（§11）：`end_user_cap = 10`、已有 9；32 个不同未知身份并发 `resolve_end_user` → 恰 1 个新建成功、31 个 `CapacityExceeded`；`used = 10`；outbox 恰一行 `end_user_capacity`（同一小时 dedup，R10）；已有 EndUser 的请求仍成功。
  - `end_users::same_identity_never_takes_two_slots`（§11）：同一未知身份 16 个并发 → `end_users` 一行、`used` +1、16 个调用都得到同一 id。
  - `end_users::default_zero_budget_never_reaches_upstream`（§11）：组织默认 EndUser 策略 `hard_limit = 0` → 准入 `BudgetExceeded`（end_user 作用域），无 operation 处于 dispatched。
  - `end_users::auto_create_disabled_is_403`。
  - `end_users::metadata_user_id_ignored_by_default`：只有 `metadata.user_id` → `EndUserResolution::None`，不创建行。
  - `end_users::policy_change_evicts_cache`：缓存后 `block` → 1 s 内 `resolve` 返回 blocked。
  - `infra_postgres::snapshot::end_user_notify_does_not_mark_lost`（R5）：订阅后 `pg_notify('litellm_end_users', '{"org_id":"<A>","external_id":"u1"}')` → `next()` 返回 `EndUser(..)`，随后 `bump(Org(A))` → 返回 `Notification { scope: Org(A), .. }`（订阅仍存活）；不可读的 `litellm_end_users` payload → 不返回 `Lost`。
  - `app::config_reload::end_user_notify_does_not_reload`（R5）：`Reloader` 运行中发送 EndUser 通知 → 快照 `generation` 不变、`subscribe_invalidations` 无新值、EndUser 缓存条目被驱逐；配置通知仍触发重载（`generation` +1）；LISTEN 断开 → EndUser 缓存清空且配置全量重载。
- [x] **Step 2: 运行确认失败**：`cargo test --profile release-fast --test test_suite -- app::end_users infra_postgres::snapshot app::config_reload` → FAIL（P1 原有用例仍通过）。
- [x] **Step 3: 实现**；`xtask sqlx-prepare`。
- [x] **Step 4: 运行确认通过** → passed。
- [x] **Step 5: Commit**：`feat(app): resolve end users in their own transaction and dispatch listen channels`。

---
### Task 21: `app::admission` 编排：轻量闸门、准入、dispatch、结算与清理（§4.2 第 1a、3、5、6、8、10 步，§8.2，§8.18.1/§8.18.8，设计 ADR-012/027，D1、D9、D11、D32、D34）

**Files:**
- Create: `crates/app/src/admission/{mod.rs, gate.rs}`；Modify: `crates/app/src/admission/{backlog.rs, degrade.rs}`、`crates/app/src/billing/mod.rs`（`to_port_batch`）
- Test: `tests/test_suite/suite/app/admission/{mod.rs, e2e.rs}`

**Interfaces:**
- Consumes: Task 5、8、10、11、17、19、20；P1 `SnapshotHandle`、`ReadinessHandle`
- Produces:
  - `app::admission::{AdmissionShape { pub counts_rpm: bool, pub counts_tpm: bool, pub counts_concurrency: bool, pub billable: bool }, AdmissionShape::COUNT_TOKENS /*只计 rpm、不建 operation（§8.2）*/, AdmissionShape::CALL}`
  - `app::admission::{CallPlan { pub served_group: ModelGroupId, pub deployment: Option<DeploymentId>, pub provider: Option<String>, pub tags: Vec<String>, pub end_user: EndUserResolution, pub input: InputTokens, pub max_output: u64, pub n: u32, pub ops: Vec<PlannedOp { pub key: OperationKey, pub role: OperationRole, pub parent: Option<OperationKey>, pub origin: UsageOrigin, pub resource: ResourceRef, pub contract: SettlementContract, pub charge: ChargePolicy, pub bound: UpperBound }> }, AdmissionFailure { RateLimited { scope: LimitScope, kind: LimitKind, retry_after: Option<RetryAfter>, headers: RateLimitHeaders, message: String }, BudgetExceeded { scope: LimitScope }, ModelNotAllowed, Blocked(LimitScope), EndUserCapacityExceeded, EndUserAutoCreateDisabled, BacklogBlocked, ConcurrencyUnavailable, PersistenceUnavailable, NotReady, Unboundable }}`（`AdmissionFailure::to_domain(&self) -> Option<DomainError>`；`PersistenceUnavailable`/`ConcurrencyUnavailable`/`BacklogBlocked`/`NotReady` 映射为 P3 `AppError` 的 503，P2 只给出类别）
  - `app::admission::AdmissionService<B: BillingRepo, L: RateLimiter + ConcurrencyLimiter, E: EndUserRepo, C: Clock, G: IdGen>::{gate(&self, p: &Principal, shape: AdmissionShape) -> Result<(), AdmissionFailure> /*1a：key 与 team 的 rpm 与并发，precheck_only*/, admit(&self, p: &Principal, shape: AdmissionShape, plan: CallPlan) -> Result<Ticket, AdmissionFailure> /*3 + 5*/, dispatch(&self, t: &mut Ticket, keys: &[OperationKey]) -> Result<(), AdmissionFailure> /*6，启动 LeaseKeeper 与许可续约*/, settle(&self, t: Ticket, items: Vec<SettleItem>, actual_tokens: u64) -> Result<Settled, BillingError> /*8 + 10*/, abandon(&self, t: Ticket) /*未 dispatch 的退出路径：abort_before_dispatch + 补偿*/}`
  - `app::admission::Ticket`：持有 `ScopeGrant`、request token、`LeaseKeeperHandle`、已准入 operation；`Drop` 时若未经 `settle`/`abandon` 结束，`tokio::spawn` 一个清理任务（释放许可与限流补偿；不改变 PG 财务状态——未结算的 dispatched 由恢复处理），并记 ERROR `ticket_dropped_without_finish`
- 编排顺序（固定）：`snapshot.is_admissible(clock.now(), deadline)`（P1 签名 `is_admissible(&self, now: jiff::Timestamp, deadline: Duration) -> bool`，R6）→ key/project/team/membership/org/tag 的 blocked/expired 与模型权限检查（`admission_scopes` 中不涉及 end_user 的部分，re-review #4：先于 EndUser 解析，被拒请求不会创建 EndUser 行）→ EndUser 解析（`EndUserCache::resolve`，未知身份经独立的 `resolve_end_user` 事务取得真实 id，D15/R1；此步失败时尚未取得任何 Redis 许可）→ end_user 作用域的 blocked 检查与其预算/限流作用域并入 → `BacklogGuard::check` → Redis `admit`（Redis 不可用：限流作用域按配置 `fail_open` 走 `LocalLimiter`，并在此记 WARN `ratelimit_degraded` 并写 `ops` 事件（D34，本任务负责，Task 17 回写），并发 fail_closed → `ConcurrencyUnavailable`）→ PG `admit`（失败时以 `RateLimiter::compensate(grants, token)` 并行补偿 Redis；降级路径以 `LocalLimiter::compensate`）→ 返回 `Ticket`；`settle` 先 PG 结算（提交确认后才可发最终成功，§4.2 第 9 步由 P3 调用方执行），再以 pipeline 异步执行限流结算与许可释放（失败只告警，依赖 TTL）
- [ ] **Step 1: 写失败测试**（`e2e` 组 `#[serial_test::serial(pg_heavy)]`）：
  - `admission::e2e::call_shape_happy_path`：签发 key（Task 16）→ `authenticate`（Task 19）→ `gate` → `admit` → `dispatch` → `settle(Authoritative)` → 账户、事件、rollup、outbox 各一次；Redis 许可 ZSET 为空、rpm 计数 1、tpm 计数 = 实际 tokens（结算差额已回调）。
  - `admission::e2e::budget_rejection_compensates_redis`：PG 402 → 各作用域 rpm/tpm 计数与许可恢复原值；无 operation。
  - `admission::e2e::failed_admission_releases_redis_permits`（§11 EndUser 行）：`EndUserCapacityExceeded` 发生在 Redis 之前 → 各作用域计数与许可均未变化；end_user 作用域 hard 0 的 PG 拒绝发生在 Redis 之后 → 许可释放、计数回滚。
  - `admission::e2e::persistence_unavailable_never_dispatches`（§11"PG 中断"）：admission 池以 `terminate_own_backends` 持续终止（每 50 ms，2 s）期间 `admit` → `PersistenceUnavailable`，无任何 operation 进入 dispatched，Redis 已补偿。
  - `admission::e2e::redis_flush_does_not_change_financial_truth`（§11"Redis 清空"）：在途调用期间 `unlink_case_keys` → `settle` 成功、账户与账本正确；之后新请求的限流从零计数。
  - `admission::e2e::long_stream_survives_redis_connection_loss`（Review Focus 3，§11"Redis 主从切换期间的长流"，本地层）：许可 TTL 3 s、续约 1 s；dispatched 的"长流"持有 Ticket 6 s；第 2 s 时 `kill_client(limiter 连接)` → 续约失败 WARN，流不被取消；Redis 在 TTL 内重连后续约恢复；断开期间新请求 `ConcurrencyUnavailable`（503）；流结束后正常结算。
  - `admission::e2e::count_tokens_counts_rpm_only`：`AdmissionShape::COUNT_TOKENS` → rpm +1、tpm 与许可不变、无 operation。
  - `admission::e2e::attached_and_fan_out_ops_share_transactions`（设计 ADR-027/034 的计费部分）：主调用 + 2 个附属（`GuardrailPre`、`RouterEmbedding`）+ 2048 个 fan-out part → 准入 1 个事务（span 1 个 `billing.admit_txn`，`db.statements = 5`）、dispatch 1 个、结算 1 个；2051 个 operation 各一行 `spend_events`，附属 `parent_operation_id` 指向主调用。
  - `admission::e2e::model_not_allowed_and_blocked_are_rejected_before_redis`：Redis 计数不变。
  - `admission::e2e::rejected_principal_creates_no_end_user`（re-review #4）：请求携带未知 `user`，分别以 blocked key、expired key、无该模型权限的 key 发起 → 均被拒绝，`end_users` 与 `org_end_user_quota.used` 不变、无 `end_user_capacity` outbox 行；同一请求以正常 key 发起 → 创建一行。
  - `admission::e2e::backlog_blocked_is_503_before_pg`：BacklogGuard 阻断 → 无 PG 写入。
  - `admission::e2e::ticket_drop_cleans_permits`：`admit` 后丢弃 Ticket → 1 s 内许可释放，日志 ERROR `ticket_dropped_without_finish`。
  - `app::admission::live::redis_replica_switch_long_stream`（live，D11）：`LITELLM_TEST_REDIS_CLUSTER_URLS` 与 `LITELLM_TEST_REDIS_FAILOVER_CMD` 缺失时记 skipped；存在时在长流期间执行主从切换，断言同上。
- [ ] **Step 2: 运行确认失败**：`cargo test --profile release-fast --test test_suite app::admission` → FAIL。
- [ ] **Step 3: 实现**。
- [ ] **Step 4: 运行确认通过** → passed（live 在 `local` 记 skipped）。
- [ ] **Step 5: Commit**：`feat(app): orchestrate the call-shape gate, admission, dispatch and settlement`。

---

### Task 22: key 生命周期任务与 PTU 固定成本分摊任务（§8.16 两行，A.3.10 #8、#13，D27、D30、D36）

**Files:**
- Create: `crates/app/src/jobs/{key_lifecycle.rs, ptu.rs}`；Modify: `crates/app/src/jobs/mod.rs`、`crates/ports/src/keys.rs`（`due_keys`）、`crates/infra-postgres/src/keys.rs`
- Test: `tests/test_suite/suite/app/jobs_p2.rs`（追加）

**Interfaces:**
- Consumes: Task 6（`lifecycle_due`）、Task 10（`accrue`）、Task 13、Task 16（`KeyRepo::{apply_lifecycle, create_pending}`）；P1 `app::jobs::Job`、`ports::jobs::LeaderLease`（围栏只在 infra 的 repo 实现内部执行，R3、R6）、`Clock`
- 审计（E-T16-1）：`create_pending` 与 `apply_lifecycle` 由任务写入，只记 `key_lifecycle` outbox 事件，不写 `audit_log`；`create_pending` 对非 active 前任返回 `InvalidTransition`、对不可用 owner/父实体返回 `OwnerUnavailable`/`NotFound`，任务记录并跳过该 key，不使整次运行失败
- Produces:
  - `KeyRepo::due_keys(&self, now: Timestamp, limit: u32) -> Result<Vec<DueKey { id, state, times: KeyTimes, has_pending: bool }>, KeyError>`（索引扫描 `expires_at`、`grace_until`、`claim_expires_at`、`next_rotation_at`）
  - `app::jobs::{KeyLifecycle { policy: RotationPolicy } as Job（"key_lifecycle"，Every(60s)，admin_only true）, PtuAccrual as Job（"ptu_fixed_cost"，每日 00:15 UTC：`Schedule::Every(24h)` 加首轮对齐到 00:15，见下）}`；PTU 的 `request_id` = `RequestId::from_ulid(Ulid::from_parts(day_start_ms, low80(derived_id("ptu", [deployment, day]))))`（D4 的同一派生函数，时间部分为该日以保证归档分区正确，D30）
  - `app::jobs::align_daily(now: Timestamp, at: civil::Time) -> Duration`（首次运行等待到下一个 `at`；与 P1 `last_started` 共同保证每天一次）
- [x] **Step 1: 写失败测试**（`Clock` 可替换，D36）：
  - `jobs_p2::grace_elapsed_expires_rotating_key`：rotating 且 `grace_until < now` → expired；认证失败。
  - `jobs_p2::unclaimed_pending_expires_without_touching_predecessor`。
  - `jobs_p2::auto_rotation_creates_one_pending_even_on_retry`：`next_rotation_at < now`，任务运行两次（模拟重试）→ 恰一条 pending、`next_rotation_at` 前移一个间隔；前任仍 active。
  - `jobs_p2::expired_blocked_key_becomes_expired`。
  - `jobs_p2::ptu_accrues_once_per_deployment_day`：PTU deployment `ptu_count = 2`、`cost_per_ptu_per_hour = 1.50`、全天启用 → 一笔 `accrue` 72.00、`origin = system`、basis `contract_estimated`、`ProvisionedSeconds = 86400`、归属组织私有 → `org-system` team / 全局 → `platform-system` team；重跑 → `Existing`，账户只加一次。
  - `jobs_p2::ptu_partial_first_day_and_disabled`：当日 10:20 创建 → `ceil(13 h 40 min)` = 14 小时、金额 `2 × 1.50 × 14 = 42.00`；disabled → 无 accrue。
  - `jobs_p2::ptu_failure_emits_failed_tracking_spend`：目标组织的 `org-system` team 被测试以 `query!` 软删除（模拟系统 team 缺失）→ outbox 一行 `failed_tracking_spend`，任务记录失败、下周期重试。
  - `jobs_p2::align_daily_waits_until_0015`：`now = 00:10` → 5 min；`now = 00:20` → 23 h 55 min。
- [x] **Step 2: 运行确认失败**：`cargo test --profile release-fast --test test_suite app::jobs_p2` → FAIL。
- [x] **Step 3: 实现**；`xtask sqlx-prepare`。
- [x] **Step 4: 运行确认通过** → passed。
- [x] **Step 5: Commit**：`feat(app): add key lifecycle and ptu fixed-cost accrual jobs`。

---

### Task 23: 服务端接线：按 role 注册 P2 的循环与任务，`billing.*`/`auth.*`/`keys.*` 配置（§8.12 启动顺序、§8.16，D7、D8、D9、D27、R6、R7）

**前置**：P1 Task 26（`litellm-server`、`startup.rs` 的 `scheduler`/`probe_loop`、`ServerProcess`）已在 `feature/rust-rewrite` 落地（PF1）；本任务的 Task 10–22 部分在 G3 结论回写后执行（D2）。

**Files:**
- Modify: `crates/server/src/{config.rs, startup.rs}`、`crates/server/Cargo.toml`（若需新依赖）
- Test: `tests/test_suite/suite/server/p2_wiring.rs`；Modify: `suite/server/mod.rs`

**Interfaces:**
- Consumes: Task 11（`RecoveryLoop`、`BacklogGuard`、`PgHealthFeed`、`billing::validate`）、Task 12（`PartitionMaintenance`、`BillingArchive`）、Task 16（`IdempotencyCleanup`）、Task 17（`RedisLimiter`）、Task 19（`Authenticator`、`AuthConfig`）、Task 20（`EndUserCache` 接入 `Reloader`）、Task 22（`KeyLifecycle`、`PtuAccrual`）；P1 `startup.rs` 的 `scheduler(…)`（`JobScheduler::register(Box<dyn DynJob>)`）、`probe_loop(…)`（调用 `ReadinessWriter::set_postgres(PostgresHealth, Timestamp)`）、`HeartbeatLoop::run` 的模板（`select!` + `CancellationToken`）、`ports::ops::Role::runs_admin_jobs()`、P1 D29 `ServerProcess::spawn(case, config_toml, args, env)`
- Produces（配置，`deny_unknown_fields`，默认值即 D 项取值）：
  - `[billing] lease_ttl = "600s"`、`pg_failover_rto = "120s"`、`recovery_interval = "60s"`、`recovery_batch = 100`、`[billing.backlog] org_deployment_threshold = 100`、`platform_deployment_threshold = 1000`、`refresh = "10s"`、`[billing.retention] spend_events = "13 months"`、`reconciliation_sla = "30d"`、`spend_events_max_bytes`（可选）；`lease_ttl <= pg_failover_rto` → `check-config` 与启动均以退出码 2 失败（D7，P1 D30）
  - `[auth] cache_ttl = "60s"`、`cache_capacity = 100000`、`negative_ttl = "10s"`、`fail_threshold = 20`、`break_glass = false`
  - `[keys] rotation_grace = "24h"`、`claim_window = "7d"`
- 接线（按 role，P1 `Role`）：`data-plane`/`all` 运行 `RecoveryLoop`（每实例本地循环，D8）与 `BacklogGuard`；所有 role 的 `JobScheduler` 都注册 `partition_maintenance`、`billing_archive`、`idempotency_cleanup`、`key_lifecycle`、`ptu_fixed_cost`，五者均为 `admin_only = true`，由 P1 调度器按 role 过滤（`admin_only` 为唯一权威，server 不按 role 分支注册，re-review #2）；`probe_loop` 在 `set_postgres` 的同时 `PgHealthSender::send` 同一结果（R6）；启动步骤名不变（P1 D40），新循环在 `scheduler` 步骤内启动
- [x] **Step 1: 写失败测试**（`suite/server/**` 全部 `#[serial_test::serial(pg_heavy)]`，构建一次 `cargo build --profile release-fast -p litellm-server`，P1 D29）：
  - `server::p2_wiring::ttl_not_above_rto_exits_2`：`lease_ttl = "60s"`、`pg_failover_rto = "60s"` → `check-config` 与启动退出码均为 2，stderr 含 `lease_ttl_not_above_rto`。
  - `server::p2_wiring::unknown_billing_key_is_rejected`：`[billing] bogus = 1` → 退出码 2。
  - `server::p2_wiring::admin_role_registers_p2_jobs`：`--role admin` 启动 → 30 s 内 `job_runs` 出现 `partition_maintenance`、`billing_archive`、`idempotency_cleanup`、`key_lifecycle` 四行以及 `ptu_fixed_cost` 一行（选主在到期前即发生：`leader_instance_id` = 该实例、`leader_epoch ≥ 1`、`last_started_at` 可为空；不新增日志，re-review #3）。
  - `server::p2_wiring::data_plane_runs_recovery_not_admin_jobs`：`--role data-plane` → 日志有 `billing_recovery_started`，`job_runs` 中上述五个任务的行均不存在或 `leader_instance_id` ≠ 该实例（data-plane 永不当选，re-review #2）；预置一个租约已过期的 reserved op（`billing_probe --stop-after reserved` 后 SIGKILL）→ 恢复宽限后被取消。
  - `server::p2_wiring::probe_feeds_pg_health`：启动后先以 `query_scalar!("SELECT DISTINCT application_name FROM pg_stat_activity WHERE datname = current_database() AND pid <> pg_backend_pid()")` 取得该服务实例在本用例库上的全部 `application_name`（不硬编码池名；库名经 `TestDb::name()` 守卫），再对每个名字调用 `terminate_own_backends`——即终止该实例在本库上的全部池连接（含 admission、auth、admin、jobs 与 LISTEN），使一次探测失败、随后重连恢复（re-review #5） → 日志 `billing_recovery_grace_started`（R6 的信号经 `PgHealthFeed` 到达 `RecoveryLoop`）。
- [x] **Step 2: 运行确认失败**：`cargo test --profile release-fast --test test_suite server::p2_wiring` → FAIL。
- [x] **Step 3: 实现**。
- [x] **Step 4: 运行确认通过** → passed（P1 的 `server::*` 用例仍通过）。
- [x] **Step 5: Commit**：`feat(server): wire p2 billing loops, jobs and configuration by role`。

---
### Task 24: ADR 写入与设计、路线图、附录 A 回写（§14，设计 ADR-004/005/010/012/027，D2）

**Files:**
- Create: `docs/adrs/adr_017_pg_sole_budget_and_ledger_authority.md`（设计 ADR-004）、`adr_018_per_attempt_operation_and_unpartitioned_idempotency.md`（ADR-005）、`adr_019_global_and_org_private_resource_ownership.md`（ADR-010）、`adr_020_intent_before_call_and_settle_before_success.md`（ADR-012）、`adr_021_fan_out_parts_batched_admission.md`（ADR-027）、`adr_022_g3_early_transaction_level_measurement.md`（无设计编号；正文首行 `Amends: adr_007 §6 G3 与 §7（"阻塞 P2 退出"一句）`：G3 的 Θ_hot/效率判定改为 P2 的事务级先测，含 HTTP 项的延迟门槛在 P3 首个端到端路径以 k6 测量，数值与公式不变；状态 Accepted，标注 [设计方决定]（用户常设授权，R2）；adr_007 正文不编辑，在 adr_007 的读者指引处由 adr_022 反向引用）
- Modify: `docs/superpowers/specs/2026-10-31-rust-rewrite-design.md`：§14"两套编号的对应"补 5 条映射；§5.2 ports 表增加 `PrincipalRepo`、`TenancyRepo`（P2 子集）、`KeyRepo`、`IdempotencyRepo`、`EndUserRepo`、`BillingRepo`（P2 方法集）、`RateLimiter`/`ConcurrencyLimiter`（方法集）、`SecretRng`；§9 增加 `billing_backlog`、`bootstrap_state`、`billing_operation_tombstones`、`billing_operations.{membership_id, tag_ids}`（Task 8：membership 与 tag rollup 只从 operation 行取归属，tag rollup 以 TagId 为 scope_id）、`deployment_contract_pauses`、`audit_log` 的 P2 列，补 `teams.{ptu_share, is_system, allowed_tags, default_tags, end_user_sources, priority_class}`、`organizations.{is_system, end_user_*}`、`model_groups.{admission, aliases, deleted_at}`、`deployments.{rpm, tpm, ptu_count, cost_per_ptu_per_hour, deleted_at}`、`end_users`/`org_end_user_quota`（触发器建行）、`event_outbox` 的 P2 列与 kind（D21），标"实现期回写（P2）"；§8.2 增加 D3 的事务语句结构、D4 账户确定性 id、D5 策略副本规则、D15 EndUser 独立事务（R1）、D12 Lua 数值上限、D38 `LimitPolicy.resource_rates` 与 `RateLimits` 扩展、契约超额暂停（R8）；§8.7 增加 D7（租约用 PG 时钟、`pg_failover_rto`）、D8（恢复为每实例本地循环与两个宽限）、D9（积压计数表与 10 s 内存阻断）；§8.1 增加 D18、D29、D35；§6.1 增加 D30（system team）；§6.3 增加 D20；§8.16 表"billing 恢复"注明不经 JobScheduler；§11 增加 D10（test-suite bin）与 D11（本地故障注入方式）；§8.19.3/§8.19.4 增加 D21 的真实告警语义与 P8 必须承接的 dedup 迁移；§8.12 增加 `litellm_end_users` 频道与按频道分派（R5）；§6.1 级联矩阵"删除 Deployment"注明 P4（R4）；附录 A.3.3 两项"不适用"与各限流 hook 状态、A.3.3.1 每条 D-* 的用例 id 与状态（D-P4 → P6、D-BT1/2 → P4）、A.3.7 virtual key "已验收"、A.3.10 #4/#15/#16"不适用"确认、#8/#13 已验收
- Modify: `docs/superpowers/plans/2026-11-01-rust-rewrite-roadmap.md`：P2 节加 D2（G3 先测为事务级、正式 k6 测量在 P3）、D31（两层退出）、D-P4 → P6、D-BT1/2 → P4；P3 节入口加"G3 正式测量（adr_007，k6）"；后台任务归属行"billing 恢复（每实例本地循环）"
- Modify: 本计划"执行期裁定（回写）"一节（执行中的裁定）

**Interfaces:** 无代码接口。ADR 格式按 `docs/adrs/AGENTS.md`。

- [x] **Step 1: 写入六篇 ADR 与三处回写。**
- [x] **Step 2: 验证**：`ls docs/adrs` 列出 adr_017–adr_022；`cargo run --quiet --profile release-fast -p xtask -- zero-python` 退出码 0。
- [x] **Step 3: Commit**：`docs(adr): record p2 billing, admission and ownership decisions`。

---

### Task 25: 阶段收尾验证

**Files:** 无新增；只在验证失败时修改相应源文件（提交正文说明原因）。

- [ ] **Step 1: 格式与静态检查**：`cargo fmt --all -- --check && cargo clippy --profile release-fast --workspace --all-targets -- -D warnings` → 退出码 0（报错一次读完、统一修复后只再跑一次）。
- [ ] **Step 2: SQL 离线元数据**：`cargo run --profile release-fast -p xtask -- sqlx-prepare --check` → 退出码 0。
- [ ] **Step 3: 全量构建**：`cargo build --profile release-fast --all-features` → 无 warning。
- [ ] **Step 4: 全量测试（核心退出）**：`cargo test --profile release-fast --test test_suite` → 全部 passed、0 failed、0 ignored；`dist/test_suite/skipped.tsv` 只含 live 组（`pg_failover_long_stream`、`redis_replica_switch_long_stream`、P1 遗留 live 组），逐条列入提交正文。
- [ ] **Step 5: 覆盖率**：`cargo llvm-cov --profile release-fast -p litellm-test-suite --test test_suite --summary-only`：`crates/domain/src` 100%；`crates/app/src/admission`、`crates/app/src/billing` 100%（§11）；`crates/app/src` 其余 ≥ 90%。
- [ ] **Step 6: G3 结论核对（D2）**：`docs/bench/2026-p2-g3-hot-account.md` 存在且 `environment = "adr_007"`、3 次运行均记录；结论为"通过"或"已发起 §15 评审且结论已回写设计"。不满足 → P2 核心退出不成立，向用户报告。**[协调方按推荐裁定 2026-12-06：ruling 127]** live 欠账 id：`bench::hot_account_measurement_is_recorded_on_a_conforming_environment`（同 Step 6 of Task 9，lane closure-tests）。
- [ ] **Step 7: live 验收（D31）**：环境到位时 `LITELLM_TEST_MODE=release cargo test --profile release-fast --test test_suite -- app::billing::live app::admission::live` → passed；否则保持"实现中"并在提交正文列出缺失变量。
- [ ] **Step 8: 门禁**：`cargo run --quiet --profile release-fast -p xtask -- zero-python && cargo run --quiet --profile release-fast -p xtask -- deps` → 均退出码 0。
- [ ] **Step 9: Commit（仅当 Step 1–8 引起修改时）**：`chore(p2): fix findings from p2 gate run`（正文写明本任务的全量编译次数）。

---
## 设计 ↔ 计划对照表

正向（设计条目 → 本计划任务）。只列 P2 负责的部分；同一条目的其余部分按路线图归属其他阶段（在"其他阶段"列注明）。

| 设计条目 | P2 负责的内容 | 任务 | 其他阶段 |
|---|---|---|---|
| §3 约束 | release-fast、唯一测试入口、DDL SSOT、`query!`、lints | Global Constraints、7、13、25 | — |
| §4.2 第 1 步（认证、固定 principal 与配置版本） | virtual key → `Principal`（含快照 generation） | 19 | 请求级控制参数 P3 |
| §4.2 第 1a 步（轻量闸门） | key 与 team 的 rpm 与并发预检（同一 Lua 的 precheck 形式） | 17、21 | — |
| §4.2 第 3 步（Redis 限流与并发许可） | 每作用域 Lua、并行发出、补偿 | 17、21 | — |
| §4.2 第 5 步（PG 准入事务） | 主调用、附属、fan-out part 一次建立并预占 | 8、21 | 附属计划冻结 P3/P8/P9 |
| §4.2 第 6 步（PG dispatch） | 批量 reserved → dispatched，提交后才可发上游 | 8、21 | provider 调用 P3 |
| §4.2 第 8 步（PG 结算） | 主调用、附属、part 批量结算 | 8、10、21 | Responses/async job/托管资源附带写入 P4 |
| §4.2 第 10 步（限流结算、并发释放、outbox） | pipeline 异步结算与释放；结算事务写 outbox | 17、21、8 | 缓存写入 P3；请求日志 P10 |
| §5.2 依赖规则 | infra-redis → domain 边；ports 新模块；app 不依赖 infra；api-http 不变 | 文件结构、17、25 | — |
| §5.2 ports 全表 | `PrincipalRepo`、`TenancyRepo`（子集）、`BillingRepo`（P2 方法集）、`IdempotencyRepo`、`RateLimiter`/`ConcurrencyLimiter`；新增 `KeyRepo`、`EndUserRepo`、`SecretRng` | 8、10–12、14–17、19、20、24 | 其余方法随各阶段 |
| §5.3 运行时并发模型 | 有界 mpsc 不保存计费事件（结算同步写 PG）；repository 借用池 | 8、21 | — |
| §6.1 实体表与 `LimitPolicy` | users、memberships、projects、service_accounts、tags、end_users、api_keys 全列；`LimitPolicy` 加法扩展 | 2、13、14 | 访问组 P10；JWT→key P6 |
| §6.1 EndUser 自动创建、上限、默认策略、读取路径、识别来源 | 准入前的独立 `resolve_end_user` 事务（R1）、配额行锁、上限告警、缓存与按频道分派的 NOTIFY（R5）、来源优先级 | 5、13、20 | — |
| §6.1 Tag 可信性 | `allowed_tags` 检查、default tags | 5、21 | tag 路由 P9 |
| §6.1 Key 种类、必须属于 Team、轮换/待领取/领取、ServiceAccount 领取 | key 用例、`key:claim_self`、签发约束 | 6、13、16 | sandbox/oauth key 签发 P7/P9 |
| §6.1 生命周期级联矩阵 | D26 所列各行 | 15 | 延迟效果 P3/P4/P6 |
| §6.1 grants（不使用多态外键） | `model_group_id` 列与被授予三列（D19） | 13、14 | 其余资源列随资源表 |
| §6.1 预算周期由 PG 事务时间决定 | `period_anchor`、根锚点 | 8、10 | — |
| §6.2 RBAC / key scopes | 角色 DB 名、角色上限、`key:claim_self` 只领取自身 | 6、14、16、19 | 权限静态表扩展 P6/P10 |
| §6.3 资源归属、唯一性、解析顺序 ①–③、grants 校验、served_group 计入模型级预算 | `resolve_model_group`、模型作用域按 served_group | 5、14、21 | ④⑤ 通配 P3；fallback 重新授权 P3 |
| §6.4 `UsageEvent` | 单一类型，spend_events 与 outbox 元数据同源 | 3、8 | family/job_id/controls_used P3/P4 |
| §6.4 CostBound 规则表 | 全部单位的上界规则与价格上界 | 4 | 各适配器输入 P3/P5 |
| §6.4 `price_missing` 硬预算拒绝 | `price_upper_bound` → `Unboundable` | 4 | — |
| §6.5 领域错误 | `BudgetExceeded`、`RateLimited`、`EndUserCapacityExceeded`、`SecretAlreadyIssued`、`CascadeConflict`、`IdempotencyMismatch`、`Unboundable` 的产生点 | 10、14–21 | HTTP 映射 P3 |
| §6.6 ApiKey 状态机与 `block_reasons` | 用例按 domain `transition` 迁移 | 15、16、22 | — |
| §6.6 billing_operations 状态机 | 全部 P2 迁移 | 8、10、11 | async_pending 迁移 P4 |
| §8.1 key 格式、hash、常量时间比较 | D18 | 6、16、19 | — |
| §8.1 解析顺序与 moka 缓存、失效、LISTEN 断开、同步期限 | D17 | 19 | JWT/OAuth2/webhook 链 P6 |
| §8.1 无效 key 防护 | 负缓存、IP 与前缀计数 → 429 | 17、19 | 可信代理 P6 |
| §8.1 bootstrap 状态机与 break-glass | D29 | 13、19 | HTTP P10 |
| §8.1 管理调用的角色来源 | `admin_subject` | 19 | UI 登录 P6 |
| §8.2 作用域、blocked/expired、模型权限交集、模型作用域 | `admission_scopes`、`allowed_models` | 5、21 | — |
| §8.2 每作用域一个 Lua、并行、补偿、结算 pipeline | Task 17 | 17、21 | — |
| §8.2 滑动窗口、tpd UTC 日、tpm 口径、n 倍预占、结算差额 | domain 复用 + Lua 封装 | 17、18 | — |
| §8.2 并发许可 token + TTL + TTL/3 续约 | `ConcurrencyLimiter` | 17、21 | — |
| §8.2 count_tokens 只计 rpm | `AdmissionShape::COUNT_TOKENS` | 21 | 端点 P3 |
| §8.2 作用域统一（project、model_group、agent_session、mcp_server、enqueued_tokens、priority_reservation、enforce、count_cache_read） | 作用域与原语 | 2、5、17、18 | agent_session 来源 P9；mcp_server P7；enqueued_tokens 接入 P4 |
| §8.2 锁顺序 ①–④ 与新周期账户 upsert 顺序 | D3、D4；② `org_end_user_quota` 在独立事务中（D15/R1），不与账户锁同事务 | 8、20 | ④ free_quota_counters P5 |
| §8.2 超出目录契约的上游用量：如实记账、告警、暂停该 deployment 的硬预算准入 | `cost::bound::exceeds`、`deployment_contract_pauses`、`BacklogGuard` 暂停集合（R8） | 7、10、11、21 | 清除暂停的 HTTP P10 |
| §8.2 硬预算原子检查、批量预占、rebound、402/429/503、重复准入、配置更新锁账户 | | 8、10、14、21 | — |
| §8.2 每 attempt 新 operation、周期固定、未知费用占用 | | 8、10、11 | — |
| §8.2 软预算告警 outbox 去重 | | 10 | 投递 P8 |
| §8.2 Redis 故障 fail_open/fail_closed、ready 规则 | D34（`LocalLimiter` 在 17；WARN `ratelimit_degraded` + `ops` 事件在 21） | 17、21 | — |
| §8.7 PG 唯一权威、事务流程 | | 8 | — |
| §8.7 operation 唯一键、slot、fan-out 批量 2+1 | | 7、8、21 | — |
| §8.7 租约、generation、TTL > RTO、恢复宽限、submit_evidence、reserved 过期取消、dispatched 过期 → uncertain | D7、D8 | 10、11 | — |
| §8.7 结算同序锁、唯一事件、rollup、outbox；缓存命中零费用 | | 8、10 | — |
| §8.7 崩溃不静默结案、人工释放前置判定 | `worker_is_gone` | 11 | HTTP P10 |
| §8.7 积压隔离 | D9 | 11、21 | 告警投递 P8 |
| §8.7 spend_events 分区、固定 event_at、保留、墓碑、rollup 永久 | D23 | 7、12 | — |
| §8.7 PG 故障期间不接收新计费调用、在途不返回最终成功 | | 21、11 | — |
| §8.7.1 结算依据矩阵与迁移表（P2 部分）、`settlement_contract`、`settlement_basis` 可空、resolve 接管 generation | | 3、7、10、11 | async_pending 行 P4 |
| §8.7.1 墓碑围栏与归档 | | 12 | — |
| §8.7.1 计费政策 MeteredOnly | | 8、10 | — |
| §8.7.1 人工核对落地面（用例层） | `take_over`、`resolve`、`resolve_not_executed`；app 层 `resolve_as` 以 `Action::ResolveBilling` 授权（R10） | 10 | HTTP 与 RBAC 端点 P10 |
| §8.11 幂等（`Idempotency-Key`、422、记录与业务同事务、含明文不入表） | D28 | 7、16 | HTTP P10 |
| §8.11.3 key 用例（create/rotate/claim/revoke/block/unblock）与签发规则 | | 16 | list/get/update/bulk-update 与 HTTP P10 |
| §8.11.3 budget-adjustments | `adjust_budget` | 10 | HTTP P10 |
| §8.16 分区预创建、分区清理 | | 12 | 其他分区表随各阶段 |
| §8.16 billing 恢复、billing 归档、幂等记录清理、key 生命周期、PTU 固定成本分摊 | 经 port 调用，围栏在 infra（R3） | 11、12、16、22、23 | — |
| §8.12 启动顺序与引导配置（P2 新增的 `billing.*`/`auth.*`/`keys.*`、按 role 的循环与任务注册） | 服务端接线（R7） | 23 | — |
| §8.12 LISTEN/NOTIFY（新增 `litellm_end_users` 频道，不触发配置重载） | 按频道分派（R5） | 20 | — |
| §8.18.1 `AdmissionBatch`/`OperationSpec`/`OperationKey`/`Slot`/`OperationRole`/`BillingService` | D32、D33 | 8、10、21 | `accept_async` P4；`PipelineServices` 组装 P3 |
| §8.18.8 附属 operation 批量准入/派发/结算、`settle_not_invoked`、MeteredOnly | 计费原语 | 8、10、21 | 计划冻结与调用 P3/P8/P9 |
| §8.19.3 业务事务写 `event_outbox`（一行、event_id 唯一、dedup_key） | D21 | 7、8、10、14、16 | 排序器与投递 P8 |
| §8.24.8 priority_reservation 准入判定、请求头降级 | D14 | 5、17、18 | 排队维度 P9；授权门控 P6 |
| §9 本阶段表 | Task 7、13 的 DDL | 7、13 | — |
| §9 Redis 键空间 | D13 | 17、19 | — |
| §10 / adr_007 §1 语句上限 | D3 span 断言 | 8、9、10、20 | — |
| §10 / adr_007 G3 | D2 先测 | 9 | 正式 k6 测量 P3 |
| adr_007 G9（混合场景后无 uncertain、无超 10 分钟的未终态 operation） | P2 交付判定所需的查询基础（`billing_backlog`、`billing_operations_open_event_at` 索引）；门禁运行归 P12 混合压测（需完整管道），P3 起的 k6 运行同时报告 | 7、11 | **G9 归属 P12**（R10） |
| §11 计费、准入、预算用真实 PG/Redis，无内存版 | Global Constraints | 全部 | — |
| §11 算法单一实现与表驱动对照 | D12 | 17 | — |
| §11 覆盖率 domain、app::admission、app::billing 100% | | 25 | — |
| §11 表"并发竞争最后一份硬预算" | | 8、10 | — |
| §11 表"三个时点 kill -9" | | 11 | — |
| §11 表"ACK 丢失、重复恢复、跨月重投、墓碑" | | 11、12 | — |
| §11 表"Redis 清空、PG 中断、PG 安全故障切换" | | 21、11（live D11） | 故障切换演练 P12 |
| §11 表"月初零点附近持续写入" | | 12 | — |
| §11 表"吊销 key 后 LISTEN 断线重连"（key 部分） | | 19 | — |
| §11 表"EndUser 上限并发" | | 20、21 | — |
| §11 表"自动轮换待领取、并发 claim、回滚、丢失响应" | | 16、22 | — |
| §11 表"结算依据矩阵四种结局" | | 10、11 | — |
| §11 表"PG 故障切换在途长流" | | 11（live D11） | — |
| §11 表"uncertain 人工核对"（用例层） | | 10 | HTTP/RBAC P10 |
| §11 表"单个组织大量 uncertain" | | 11、21 | — |
| §11 表"Redis 主从切换期间的长流" | | 21（live D11） | — |
| §11 表"embeddings 2048 条…2+1 次事务"（计费部分） | | 21 | 端点与 provider P3 |
| §11 表"短图片 URL…硬预算准入"（规则表部分） | | 4 | 适配器输入 P3/P5 |
| §11 压力验收"压测脚本在 P2 实现" | G3 事务级驱动 | 9 | k6 场景 P3、P12 |
| §12 移植矩阵 | P2 无新 crate；`infra-redis` 的限流脚本为新写（官方无对应） | 17 | — |
| §14 设计 ADR-004/005/010/012/027 | adr_017–adr_021 | 24 | — |
| §15 同租户预算账户争用 → 分片评审 | G3 先测与 0.7 判定 | 9 | — |
| §15 每请求 3 次同步提交、不合并 reserved/dispatched | 事务结构保持 3 次 | 8 | — |
| §15 billing_operations 主表膨胀 → 归档 | | 12 | — |
| A.3.3 限流类 hook（parallel_request_limiter v1/v3、dynamic v1/v3、model_max_budget_limiter、max_budget_per_session_limiter、max_iterations_limiter、proxy_track_cost_callback）与两项"不适用" | | 17、18、24 | batch 类 P4；guardrail/Responses/skills/智能路由/key 事件 hook 见路线图 |
| A.3.3.1 统一语义表 | | 17 | — |
| A.3.3.1 D-W1…D-PTU1（P2 可覆盖行） | 逐条用例 | 18 | D-P4 → P6；D-BT1/2 → P4 |
| A.3.7 virtual key | | 16、19 | 其余身份 P6 |
| A.3.10 #4、#15、#16（不适用确认） | | 24 | — |
| A.3.10 #8 PTU、#13 key 轮换 | | 22 | — |
| 路线图 M1 / M2 / M7 | D25 | 3、10、2 | — |
| 路线图 P10 carry (1) Target 取自 DB 行 / (2) 角色上限 | | 14、6、19 | §8.11 HTTP 验收 P10 |
| 路线图 Review Focus：价格版本跨阶段一致 | `price_version_fixed_at_admission` | 10 | — |
| 路线图 Review Focus：domain 与 Lua 双实现 | D12 | 17 | cooldown 对照 P3 |
| P1 交接：`billing_operations` 结算列、组织 revision 触发器、分区函数、`subscribe_invalidations` | | 7、14、12、19 | — |

反向（任务 → 设计条目）：

| 任务 | 设计依据 |
|---|---|
| Task 1 | §11（真实服务与故障注入）、共享环境安全规则 |
| Task 2 | §6.1（LimitPolicy、RateLimits）、§6.4（ResourceKind）、§8.7（role/charge/origin 列）、§8.2（账户顺序）、A.3.3.1（enforce、count_cache_read）、M7 |
| Task 3 | §6.4（UsageEvent）、§8.7.1（PartialEvidence）、§6.6（终态）、M1、M2 |
| Task 4 | §6.4 CostBound、§8.2 upper_bound、off-peak 规则 |
| Task 5 | §8.2（作用域、模型权限）、§6.3（解析顺序）、§6.1（tag、EndUser 来源）、§8.24.8（优先级）、A.3.3.1（响应头、429 文本、PTU） |
| Task 6 | §8.1（key 格式、比较）、§6.1（轮换规则、角色不高于创建者）、§6.6、路线图 P10 carry (2) |
| Task 7 | §9（账本表）、§8.7、§8.7.1、§8.19.3、§8.16（分区函数）、P1 交接 |
| Task 8 | §8.2（锁顺序、硬预算）、§8.7、§8.18.1、§10/adr_007 §1、§11 并发预算行 |
| Task 9 | adr_007 G3/§5/§7、§15、§11 压力验收 |
| Task 10 | §8.7.1、§8.2（rebound、软预算、配置降额）、§8.11.3（budget-adjustments）、§11 结算依据矩阵行、路线图 Review Focus（价格版本）、M1、M2 |
| Task 11 | §8.7（租约、恢复、积压）、§8.16 billing 恢复、§11 kill -9 / ACK / 跨月 / PG 故障切换 / 积压行 |
| Task 12 | §8.16（分区、归档）、§8.7.1 墓碑、§11 月初写入行、§5.2（app 经 port，R3） |
| Task 13 | §9（租户、身份、key 签发约束）、§6.1、§6.3、§8.1 bootstrap、P1 D35 |
| Task 14 | §6.1、§6.3（grants、解析输入）、§8.12（revision bump）、§8.2（配置更新锁账户）、路线图 P10 carry |
| Task 15 | §6.1 级联矩阵 |
| Task 16 | §6.1 key 轮换/领取、§8.11 幂等、§8.11.3、§11 自动轮换行 |
| Task 17 | §8.2（Redis 部分）、§9 Redis 键、§11 算法单一实现、A.3.3.1 统一语义 |
| Task 18 | A.3.3.1 D-* 行、A.3.3 限流类 hook |
| Task 19 | §8.1、A.3.7 virtual key、§11 吊销 key 行 |
| Task 20 | §6.1 EndUser、§8.2 锁顺序 ②、§8.12 LISTEN（R5）、§11 EndUser 行 |
| Task 21 | §4.2 第 1a/3/5/6/8/10 步、§8.2、§8.18.1、§8.18.8、设计 ADR-012/027/034（计费部分）、§11 Redis/PG 行 |
| Task 22 | §8.16（key 生命周期、PTU）、A.3.10 #8、#13 |
| Task 23 | §8.12（引导配置、启动步骤）、§8.16（按 role 注册）、§8.7（租约配置校验）、§4.1（role） |
| Task 24 | §14、路线图"ADR 归属"、附录 A 状态 |
| Task 25 | §3、§11、§5.2、adr_007 |

## 审查结论

### writing-plans 自审

1. **设计覆盖**：逐条核对路线图 P2 覆盖清单（§6.1、§6.3、§6.4、§8.1、§8.2、§8.7、§8.7.1、§8.11.3、§8.19.3、§8.24.8 优先级判定、A.3.3、A.3.3.1、A.3.7、设计 ADR-004/005/010/012/027）、退出条件 10 行 + A.3.3.1 + A.3.7 + G3、§8.16 的 6 个 P2 任务、P1"P2 交接"4 条、M1/M2/M7、P10 carry 两条、路线图 Review Focus 两条（价格版本、Lua 对照）；每项都在上表有任务。自审中补上的遗漏：(a) §6.4 `UsageEvent` 原未定义为 domain 类型，补入 Task 3 并规定它是 `spend_events` 与 outbox 元数据的唯一来源；(b) A.3.3.1 D-PTU1 需要 `teams.ptu_share` 与 domain `ptu_share_check`，补入 Task 13 与 Task 5；(c) §8.11.3 的 budget-adjustments 用例补入 Task 10。
2. **步骤扫描**：每个代码任务给出 Files、Consumes/Produces 签名、带断言与取值的失败用例、红/绿命令与提交信息；只为测试无法唯一确定的算法写了伪代码（Task 8 的三个事务结构、D15 的 EndUser 语句）；DDL 写出全文，因为它是 SSOT 契约。数值取自设计（rpm/tpm 场景值取自 A.3.3.1 表、EndUser 默认上限 100 000、宽限 24 h、租约 600 s、TTL/5、负缓存 10 s、缓存 60 s、soft/85/95/100 阈值、safety_factor 1.2）或标为 [设计方决定] 的 D 项。
3. **类型一致性**（与 P1 代码核对）：复用而不重写 `ratelimit::{rotate, check, settle_delta, settle_daily, reserved_tokens}`、`limits::{check_reservation, crossed_thresholds, period_start}`、`billing::{transition, fencing, classify, partial_billable_tokens}`、`cost::apply`、`KeySpace::scoped`、`RedisClient::{eval, connection_id}`、`PgPools`、`ids::{to_uuid, ts_*}`、`revision::bump`、`fence`、`Job`、`SnapshotHandle::subscribe_invalidations`；`ScopeKind`/`ResourceKind` 沿用 `as_str`（PF2）；不新设 `PeriodType`（复用 `BudgetPeriod`，自审修正）；`account_id` 与 PTU 幂等键共用 `derived_id`（自审修正，SSOT）；`OperationKey`/`Slot`/`OperationRole` 用 domain 已有类型；ports 方法风格与 P1 一致（`impl Future + Send`，D33）。跨任务名称核对：`AdmissionBatch`/`OperationSpec`/`BudgetScope`/`Attribution`/`Lease`/`SettleItem`（Task 8 定义，10、11、20、21 使用）、`ScopeGrant`/`AdmitRequest`（Task 17，21 使用）、`Principal`（Task 19，21 使用）、`EndUserResolution`（Task 20，21 使用）、`Actor`/`Target` 构造（Task 14，15、16 使用）、`KeyTimes`/`lifecycle_due`（Task 6，22 使用）。
4. **任务顺序**：最小准入/结算事务（Task 8）之前只放其直接依赖（domain 1–4、schema 7），G3 先测为 Task 9（路线图要求"立即"）；Task 10–12 以 G3 结论为前置；限流器（17）先于依赖它的认证失败计数（19）——自审中把原先排在限流器之前的认证与 EndUser 任务后移重编号。
5. **Review Focus**：五类情况已在 Task 8、11、21、10、16 加测（见文首）。
6. **篇幅**：移植类内容无；代码块只有 DDL、三个事务的语句结构与 D 项中的单条 SQL；其余为签名、用例名与断言。

### 设计 ↔ 计划匹配性审查

**核对范围**：路线图 P2 节全部内容（目标、覆盖、入口、G3 先测、退出 10 行、M1/M2/M7、P2 交接 4 条）、P1 计划"P2 交接"与执行期裁定中指向 P2 的条目（E2、E14、D32、D35、PF12）、路线图 P10 节的 Phase 0 Task 19 carry、路线图 Review Focus、后台任务归属表的 P2 行、ADR 归属表 P2 行；设计 §4.2、§5.2、§6.1–§6.6、§8.1、§8.2、§8.7、§8.7.1、§8.11、§8.11.3、§8.16、§8.18.1、§8.18.8、§8.19.3、§8.24.8、§9、§10、§11、§12、§14、§15、A.3.3、A.3.3.1、A.3.7、A.3.10；adr_007 全文。正向、反向两张表均无空行。

**发现的不匹配及处理**：

1. `[不匹配] adr_007 G3（k6 经 HTTP 测量、失败阻塞 P2 退出）↔ P2 无推理端点（P3） → 建议修复：P2 以事务级驱动按同一协议先测 Θ_hot/Θ_max 并按 §7 的 0.7 规则判定是否发起 §15 评审；含 HTTP 项的延迟两条在 P3 首个端到端路径由 k6 正式测量。` 已处理（D2、Task 9、24）：adr_022 明确修订（Amends）adr_007 §6 G3 与 §7 相应一句，按用户常设授权以 [设计方决定] Accepted（控制方 R2）；G3 结论回写前暂停热点账户路径任务（D2 列出暂停与可并行的任务）。
2. `[不匹配] G3 需要 adr_007 §2 基准环境 ↔ 本机共享单节点 PG/Redis → 建议修复：本地只做驱动冒烟（non_conforming，不构成判定）；正式运行为 live 依赖，环境未提供时暂停 Task 10–12 并报告用户。` 已处理（D2、D31、Task 9 Step 6）。**需要用户提供**基准环境。
3. `[不匹配] §8.18.1 AdmissionBatch { principal, period, ops } 与 #[async_trait] dyn 服务 ↔ §5.2（infra 不理解 Principal 组装）与 P1 的 impl Future 惯例 → 建议修复：ports 层批次携带解析后的预算作用域与归属；app 中 Billing 为泛型具体类型；accept_async 随 P4。` 已处理（D32、D33），Task 24 回写 §8.18.1 注释。
4. `[不匹配] §8.16 表把"billing 恢复"列在选主任务表内，同时注明"多实例 SKIP LOCKED" → 建议修复：恢复为每实例本地循环，以 SKIP LOCKED 与 generation CAS 保证互斥。` 已处理（D8），Task 24 回写 §8.16。
5. `[不匹配] §8.7"PG 刚恢复后的一个 TTL 窗口内不接管 dispatched"未定义"刚恢复"的观测方式 → 建议修复：以本实例启动与本实例观测到的 PG 不可用→可用转换为起点。` 已处理（D8）。
6. `[不匹配] §8.2"验证最新策略版本" + §8.11.3"调整…递增策略版本" ↔ 账户行在锁内本就是最新权威 → 建议修复：账户携带限额副本与实体版本（D5），预算调整直接写 `adjustments` 列（锁内可见），不递增实体策略版本；设计 §8.11.3 该句改为"调整在账户锁内写入，准入在同一锁下读取"。` 已处理（D5、Task 10），列入设计更正清单。
7. `[不匹配] §8.19.3 event_outbox.dedup_key 唯一部分索引 ↔ 排序器搬走后删除 outbox 行，去重随之失效 → 建议修复：P2 以"跨越阈值"判定保证单次触发；P8 把 dedup 迁移到 event_log。` 已处理（D21），列入设计更正清单与 P8 carry。
8. `[不匹配] §9 grants 的 CHECK 覆盖全部资源列 ↔ 多数资源表在后续阶段才建立 → 建议修复：逐阶段增加列并扩展 CHECK。` 已处理（D19）。
9. `[不匹配] §6.3 解析顺序 ④⑤ 依赖 §8.4.2.2 通配匹配（P3）与访问组（P10） → 建议修复：P2 落地 ①–③，同一函数在 P3/P10 扩展。` 已处理（D20）。
10. `[不匹配] §11 跨月验收 ↔ 周期取 PG 事务时间、测试无法控制 PG 时钟 → 建议修复：结构证明（结算从不重算周期/分区）+ 测试侧回拨夹具的端到端用例。` 已处理（D6、Task 10、11）。
11. `[不匹配] §11 PG 安全故障切换、Redis 主从切换 ↔ 本机共享单节点、禁止影响其他使用者 → 建议修复：本地以终止自有后端/连接模拟，真实切换为 live 组。` 已处理（D11、D31）。
12. `[不匹配] §8.1 bootstrap 状态机未规定持久化位置 → 建议修复：单行 bootstrap_state 表（派生判定会形成重新 bootstrap 的后门）。` 已处理（D29），Task 24 回写 §9。
13. `[不匹配] §8.7 积压隔离需要在准入时判定 ↔ adr_007 准入语句上限不允许再加一条读计数的语句 → 建议修复：计数表随迁移维护，准入前按 10 s 刷新的内存集合判定。` 已处理（D9）。
14. `[不匹配] §6.1 EndUser 在准入事务中创建 ↔ adr_007 §1 准入 5 条语句上限` → 已按控制方 R1 改为：EndUser 在准入之前的独立 `resolve_end_user` 短事务中创建或取得，准入事务始终在上限内，无例外、无需设计评审（D15、D3、Task 20）。代价：随后准入失败时新建的 EndUser 仍占名额（同一身份不重复占），已在 D15 记录。
15. `[不匹配] A.3.3.1 D-P4（未授权 priority_reservation）、D-BT1/D-BT2（batch）、D-S1（agent session 来源） ↔ 授权机制 P6、batch P4、agent P9 → 建议修复：D-P4 → P6、D-BT1/2 → P4（P2 交付原语）；D-S1 在 P2 以直接构造的 agent_session 预算作用域验证。` 已处理（Task 18、24）。
16. `[不匹配] A.3.10 #8"按活跃小时数""org-system team"在 §6.1 未定义（只有 platform-system） → 建议修复：活跃小时按当前管理态与创建时间计算；每组织建 org-system team。` 已处理（D30），列入设计更正清单（§6.1 增加 org-system）。
17. `[不匹配] §11 只描述"唯一 [[test]]" ↔ 崩溃时点与基准驱动需要独立进程 → 建议修复：test-suite package 的 [[bin]]，经 CARGO_BIN_EXE 启动，不含 #[test]。` 已处理（D10、D2），Task 24 回写 §11。
18. `[不匹配] §8.24.8 priority_reservation 的"group 容量"来源未定义 → 建议修复：已启用 deployment 的 rpm/tpm 之和，任一缺失则该维度不执行份额。` 已处理（D14）。
19. `[不匹配] A.3.3.1 dynamic 行的压力信号 hs:{deployment} ↔ 写入方在 P3 → 建议修复：P2 只实现读取与判定，P3 写入前恒为无压力。` 已处理（D39）。
20. `[不匹配] P1 Task 19/26/27 在代码中未实现 ↔ P2 Consumes 引用它们 → 建议修复：P2 入口要求 P1 核心退出，开工前核对签名。` 已处理（PF1）。

**设计更正清单（Task 24 回写或提交用户裁定，不在本计划中修改设计文档）**：第 1、3、4、6、7、12、16、17 条；§5.2 ports 表（新增与扩展的 port，含 `PartitionMaintenanceRepo`、`EndUserRepo::resolve_end_user`、`AuthFailureScope`）；§9 新表与新列（`billing_backlog`、`bootstrap_state`、`billing_operation_tombstones`、`deployment_contract_pauses`、`audit_log`、`end_users`/`org_end_user_quota` 与组织触发器、`teams.{ptu_share, is_system, …}`、`organizations.{is_system, end_user_*}`、`model_groups.{admission, aliases, deleted_at}`、`deployments.{rpm, tpm, ptu_*, deleted_at}`）；§8.2 的 D12（Lua 数值上限）、D38（`resource_rates`、`enforce`、`count_cache_read`）、契约超额暂停（R8）、EndUser 独立事务（R1）；§8.12 的 `litellm_end_users` 频道（R5）；§8.19.3/§8.19.4 的告警真实语义与 P8 dedup 承接（D21）；§6.1 级联矩阵「删除 Deployment」归 P4（R4）。；C1（用户级写入的角色上限与 `create_user` 仅 platform_admin，§6.1、§8.11.2 `users` 行）。；C2/C3（§6.1：级联加锁顺序、移除成员关系按作用域吊销 key（S1）、系统组织不可删除、`ActiveKeys` 计入所有 live key、删除 model group 软删除其 deployment；「删除全局资源被 fallback 链引用时拒绝」归 P3/P4）。（原第 14 条已按 R1 消除，不再需要语句上限例外。）

**结论**：处理后，P2 范围内的设计条目均有任务实现或有记录的阶段转移（第 8、9、15、19 条；G9 → P12；ResolveBilling 的 HTTP/RBAC 端点 → P10；删除 Deployment → P4），每个任务均可追溯到设计条目，没有超出范围的任务。第 2 条（adr_007 基准环境）**需要用户提供**；其余（含第 1 条 adr_022）为 [设计方决定]，按用户授权裁定。

### 设计 ↔ 计划匹配评审（第 2 轮，控制方裁定 R1–R11）

控制方评审结论 NEEDS_FIXES；以下裁定均为 **[设计方决定]**（用户常设授权），逐条记录处理位置。复核时以 `/Users/aidenpan/RustroverProjects/litellm/.worktrees/rust-rewrite` HEAD `191ad68e10` 的实际代码核对 Consumes 签名（PF1）。

| # | 评审发现 | 处理 | 位置 |
|---|---|---|---|
| R1 (P0) | EndUser 自动创建放在准入事务内，需要对 adr_007 语句上限开条件性例外 | EndUser 改为在 Redis 第 3 步与准入 S1 之前的独立 `resolve_end_user` 短事务（单 CTE 插入或取得 + 配额行锁判上限 + 上限告警），返回真实 id，Redis 键、`Attribution.end_user`、operation 与账户都用它；准入事务恒为 5 条以内；删除 D3/D15 的条件行例外与原更正第 14 条；上限并发用例改在该事务上 | D3、D15、D32、Task 20、21、审查第 14 条 |
| R2 (P0) | adr_022 只"补充"且待确认；G3 门禁范围不明；`refresh_limit_copies` 在 Task 10 使 Task 14 被误阻塞 | adr_022 明确 `Amends: adr_007 §6 G3 与 §7`，按常设授权 Accepted；按路线图原文，G3 结论回写前暂停 Task 10、11、12、18、21、22，可并行 Task 5、6、13–17、19、20 与 Task 23 的无关部分；`refresh_limit_copies` 移入 Task 8 并加用例 | D2、Task 8、24、执行顺序 |
| R3 (P0) | Task 12 的 app 任务直接调用 infra（`partitions::*`、`fence`）；幂等清理先于 `IdempotencyRepo` 定义 | 新增 `ports::partitions::PartitionMaintenanceRepo { ensure, drop_before, default_rows, open_operation_floor }`（写方法带 `&LeaderLease`，infra 内 `fence`）；`IdempotencyCleanup` 移到 Task 16（`IdempotencyRepo::delete_expired(&lease)`），Task 12 不再含它 | Task 12、16、D28、对照表 |
| R4 (P0) | 级联软删除组织私有 ModelGroup/Deployment 但两表无 `deleted_at`；"删除 Deployment"行无处落地 | Task 13 为 `model_groups`、`deployments` 加 `deleted_at`，快照查询过滤、唯一索引改为部分索引；Task 15 落地并测软删除与快照；D26 把"删除 Deployment"整行明确推迟到 P4 | Task 13、15、D26 |
| R5 (P0) | `litellm_end_users` NOTIFY 会被 P1 `PgConfigSubscription` 当作不可读配置通知而触发全量重载 | `PgConfigSubscription::next` 按频道分派，新增 `SubscriptionEvent::EndUser`；EndUser 通知不置 `Lost`、不重载；`Lost` 时清空 EndUser 缓存；两个用例 | D16、Task 20 |
| R6 (P0) | 计划使用了不存在的 P1 接口（`PostgresHealth` 变体名、`ReadinessHandle` 的 PG 状态流、`is_admissible` 签名、app 直接用 `fence`） | 按实际代码书写；新增 `app::ops::pg_health::PgHealthFeed`（server `probe_loop` 发送，`RecoveryLoop` 消费）；`is_admissible(now, deadline)`；`fence` 只在 infra 内；PF1 更新为 `191ad68e10` 的复核结果（Task 19/26 已落地，Task 27 未落地，与 P2 无交集的 KEK/凭证接口已核对） | D8、PF1、Task 11、12、19、21、22 |
| R7 (P1) | 缺少服务端接线 | 新增 Task 23：按 role 注册恢复循环、积压守卫与 5 个任务，解析校验 `billing.*`/`auth.*`/`keys.*`（TTL ≤ RTO → 退出码 2），`ServerProcess` 用例；原 Task 23/24 顺延为 24/25 | Task 23、编译预算、对照表 |
| R8 (P1) | §8.2"超出目录契约的上游用量如实记账、告警并暂停该 deployment 的硬预算准入"未落地 | domain `cost::bound::exceeds`；结算照实记账，S4 同语句写 `contract_overage` outbox 与 `deployment_contract_pauses`（语句数不变）；`BacklogGuard` 加载暂停集合，只拒绝带硬预算作用域的准入；`clear_contract_pause` 用例 | Task 7、8、10、11、对照表 |
| R9 (P1) | 伪代码含 `SELECT *`/`a.*`；`Credentials` 用 `String` 持有明文；认证失败计数的作用域类型未定义；test-suite 依赖位置；归档后按 operation_id 结算的查找路径未定义 | 伪代码改为显式列；`Credentials::*` 持有 `SecretValue`；`AuthFailureScope { Ip, KeyPrefix }`；Global Constraints 增加 test-suite 依赖条款并在各任务 Files 列出；新增不分区的 `billing_operation_tombstones`（归档同事务写入），结算重放路径 BEGIN + S1 + S1b = 3 条，计入 D3 并有 span 断言 | Task 7、8、12、17、19、D3、Global Constraints |
| R10 (P1) | D21"每阈值只触发一次"不成立；kind 清单不一致；EndUser 上限告警未断言；矩阵缺 529；缺跨周期最后一份预算；G9 归属；ResolveBilling 授权 | D21 改写真实语义并把 P8 dedup 迁移列为必须承接；kind 清单与 DDL 一致；`end_user_capacity` outbox 断言；矩阵用例加 529；Task 8 加 `cross_period_last_budget_race`；对照表声明 G9 → P12；Task 10 加 `resolve_as` 与 `resolve_requires_billing_resolve_permission`（HTTP/RBAC 端点仍在 P10） | D21、Task 7、8、10、20、对照表 |
| R11 (nit) | 更正清单不全；`UNIQUE (id, org_id)` 重复；`rand`/`Money::new` 表述错误；G3 可更早测 | 更正清单补全（D12、D38、`is_system`、`deleted_at`、`end_users`/`org_end_user_quota`、新表等）；删除 Task 13 中的重复约束；`rand` 已在 workspace、`moka` 需开 `future`；`Money::new` 不校验符号的事实写明；执行顺序把 Task 5、6 放到 Task 9 之后 | Tech Stack、Global Constraints、Task 13、执行顺序、更正清单 |

**本轮核对范围与结论**：逐条核对 R1–R11 涉及的 D 项、PF 表、Task 7、8、10–25 的 Files/Interfaces/用例与两张对照表；正向表新增 §8.2 契约超额、§8.12 LISTEN 频道与服务端接线、adr_007 G9 四行，反向表新增 Task 23 并顺延 Task 24、25。两个方向均无未处理项。仍需用户提供的只有 adr_007 基准环境（D2、D31）。

**复审（re-review）补充**：P0/P1 均已解决；新发现 6 项全部处理（[设计方决定]）：

| # | 发现 | 处理 | 位置 |
|---|---|---|---|
| 1 | `SubscriptionEvent` 派生 `Copy`，加入含 `String` 的 `EndUser(EndUserNotification)` 后不再成立 | Task 20 写明去掉 `Copy`，列出依赖按值移动的调用点（`reloader.rs:139–142`、`:183`，`listener.rs:46–60`）与测试侧需改 `.clone()` 的位置 | Task 20 |
| 2 | 任务的 role 归属有两处来源（server 按 role 注册 vs `admin_only`） | `admin_only` 为唯一权威：server 在所有 role 上注册全部任务，调度器过滤；`partition_maintenance`、`billing_archive`、`idempotency_cleanup` 改为 `admin_only = true`（与 `key_lifecycle`、`ptu_fixed_cost` 一致）；Task 23 断言 data-plane 实例永不当选 | Task 12、16、23 |
| 3 | `job_registered` 日志在 P1 `JobScheduler` 中不存在 | 改为以 `job_runs` 行的 `leader_instance_id`/`leader_epoch` 断言（选主先于到期），不新增日志 | Task 23 |
| 4 | 被拒的调用方仍可能先创建 EndUser 行 | 编排顺序改为先做 key/project/team/membership/org/tag 的 blocked/expired 与模型权限检查，再解析 EndUser，end_user 作用域的 blocked 检查在其后；新增 `rejected_principal_creates_no_end_user` | Task 21 |
| 5 | `probe_feeds_pg_health` 假定了池的 `application_name` | 先按本用例库 `datname` 从 `pg_stat_activity` 取得实际名字，再逐个终止；写明终止的是该实例在本库上的全部池连接（含 LISTEN） | Task 23 |
| 6 | 部分归档、部分在主表的混合批次结算语句数未说明 | D3 补充：S1 + S1b + 正常结算 = 6 条，等于 adr_007 结算上限 6，加锁后仍为 2 | D3 |

## 设计 ↔ 计划对照表（逐节补行，2026-12-05）

主表沿用上文，未改动。本表补齐 spec（`docs/superpowers/specs/2026-10-31-rust-rewrite-design.md`）每个 `##`/`###` 小节中主表没有以 `§<节号>` 列出的 35 节，每节一行。判定方法：在本计划正文（对照表以外）查找该节及其子节的 `§` 引用，按所在的任务标题归入"计划内"；没有引用的记"不在计划内"，并按路线图"设计 ↔ 计划对照表"的阶段列写明交付归属。"引用其他阶段已交付的内容"表示本计划在任务或说明中引用该节（接口、前置条件或约束），交付仍归路线图所列阶段。

| 设计条目 | 本计划中的对应 | 归属与说明 |
|---|---|---|
| §2 目标 / 非目标 / 反目标 | 计划内（跨阶段约束，本计划遵守）：「P2 退出条件 → 测试」一节、「执行期裁定（回写）」一节、Task 9、「审查结论」一节 | 路线图 跨阶段 |
| §2.1 目标（V1 = 一刀切上线版本 = 全量能力对等） | 不在计划内：跨阶段约束或总述，本计划不单独排任务（计划正文无 §2.1 及其子节的引用） | 路线图 跨阶段→P12 |
| §2.2 非目标 | 不在计划内：跨阶段约束或总述，本计划不单独排任务（计划正文无 §2.2 及其子节的引用） | 路线图 P11（+跨阶段约束） |
| §2.3 反目标（技术上能跑但视为失败） | 不在计划内：跨阶段约束或总述，本计划不单独排任务（计划正文无 §2.3 及其子节的引用） | 路线图 跨阶段 |
| §2.4 零 Python 范围与许可证约束 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §2.4 及其子节的引用） | 交付归属 P0（+P11、P12） |
| §4.3 请求标识与响应头 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §4.3 及其子节的引用） | 交付归属 P0（+P3） |
| §5.1 最终目录结构 **[设计方决定]** | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §5.1 及其子节的引用） | 交付归属 P0 |
| §7.1 协议族 + 显式桥接 **[设计方决定]** | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §7.1 及其子节的引用） | 交付归属 P3 |
| §7.2 Provider 端口（`litellm-ports::provider`） | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §7.2 及其子节的引用） | 交付归属 P3 |
| §7.3 Provider 覆盖策略 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §7.3 及其子节的引用） | 交付归属 P5（+P3） |
| §7.4 声明式 provider spec | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §7.4 及其子节的引用） | 交付归属 P3 |
| §7.5 网关级桥接矩阵 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §7.5 及其子节的引用） | 交付归属 P3 |
| §8.3 Router（app::router） | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.3 及其子节的引用） | 交付归属 P0（+P3） |
| §8.4 推理管道（app::inference） | 计划内（引用其他阶段已交付的内容，不在本计划交付）：「设计方决定（**[设计方决定]**，用户已授权；均在对应任务中落地，Task 24 回写设计与路线图；adr_022 修订（Amends）adr_007 §G3 的测量方法与时点，R2）」一节、「审查结论」一节 | 交付归属 P3 |
| §8.5 响应缓存（app::cache + infra） | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.5 及其子节的引用） | 交付归属 P3（+P9） |
| §8.6 插件扩展点（ports::plugin）**[设计方决定]** | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.6 及其子节的引用） | 交付归属 P3 |
| §8.8 成本与模型目录 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.8 及其子节的引用） | 交付归属 P0（+P1） |
| §8.9 可观测性 | 不在计划内：跨阶段约束或总述，本计划不单独排任务（计划正文无 §8.9 及其子节的引用） | 路线图 跨阶段 |
| §8.10 MCP 网关（app::mcp + infra-mcp） | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.10 及其子节的引用） | 交付归属 P7 |
| §8.13 凭证与 Secret | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.13 及其子节的引用） | 交付归属 P1 |
| §8.14 出站 HTTP | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.14 及其子节的引用） | 交付归属 P1 |
| §8.15 Responses 状态存储 **[决定，网关自存]** | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.15 及其子节的引用） | 交付归属 P4 |
| §8.17 授权机制 **[决定：实现授权机制；细节为设计方决定]** | 计划内（引用其他阶段已交付的内容，不在本计划交付）：Task 18 | 交付归属 P6 |
| §8.20 guardrail 框架 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.20 及其子节的引用） | 交付归属 P8 |
| §8.21 身份与单点登录 **[设计方决定，除注明者外]** | 计划内（引用其他阶段已交付的内容，不在本计划交付）：「设计方决定（**[设计方决定]**，用户已授权；均在对应任务中落地，Task 24 回写设计与路线图；adr_022 修订（Amends）adr_007 §G3 的测量方法与时点，R2）」一节 | 交付归属 P6 |
| §8.22 告警 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.22 及其子节的引用） | 交付归属 P8 |
| §8.23 平台功能 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.23 及其子节的引用） | 交付归属 P9 |
| §8.25 管理控制台 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.25 及其子节的引用） | 交付归属 P10 |
| §8.26 请求与错误日志 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.26 及其子节的引用） | 交付归属 P10 |
| §8.27 交付物（CLI、部署、扩展） | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §8.27 及其子节的引用） | 交付归属 P11 |
| §13 一刀切上线 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §13 及其子节的引用） | 交付归属 P12 |
| §13.1 灾备 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §13.1 及其子节的引用） | 交付归属 P12（+P1） |
| §16 设计 Review 记录（三轮） | 不在计划内：跨阶段约束或总述，本计划不单独排任务（计划正文无 §16 及其子节的引用） | 路线图 不产生任务 |
| §16.1 原待定事项及其决定 | 不在计划内：跨阶段约束或总述，本计划不单独排任务（计划正文无 §16.1 及其子节的引用） | 路线图 跨阶段 |
| §17 留给实现者的事项 | 不在计划内：本计划没有任务以本节为交付来源（计划正文无 §17 及其子节的引用） | 交付归属 P0-R |

### 双向审查结论

**核对范围**（2026-12-05，docs-closeout lane）：spec 全部 `##`/`###` 小节；本计划全部 25 个任务标题；上文主表、反向表与本表；路线图对照表的阶段列。

**正向（设计 → 计划）**：主表已覆盖的小节不变；本表补入 35 节，其中计划内 4 节（本阶段交付 0 节、跨阶段约束 1 节、引用其他阶段 3 节），不在计划内 31 节，每节写明原因与归属。计划内各行的归属由引用所在的任务标题或说明节得出，已逐行人工浏览确认引用指向该节；引用在任务以外的说明节（如 Global Constraints、裁定汇总）时记为该节。

**反向（计划 → 设计）**：本计划每个任务标题的编号都出现在对照表的首列或末列（范围写法按"a 至 b"展开后核对），没有无法追溯到设计条目的任务，无超范围项。

**不匹配清单与处理**：
- 无。"不在计划内"的各节在路线图中均归其他阶段，或属跨阶段约束与总述，本计划不承担交付。

结论：双向无未处理项；`~/.claude/hooks/check-plan-traceability.sh` 的 C3、C4 对本计划通过。

## 设计 ↔ 计划对照表补行（用户裁定 2026-12-06：ruling 71，unpriced-admission lane）

| 设计条目 | 计划任务 / 实现 | 状态 |
|---|---|---|
| §6.4 `Price` 缺价：未定价计量单位在任何作用域准入拒绝 | unpriced-admission lane G1：`domain::cost::bound::PRICE_MISSING` 并入 `Unboundable::refused_under_every_scope`；`app::admission::AdmissionService::pending` 的判定不变（唯一决策点）；测试 `domain::bound::a_missing_price_is_refused_under_every_scope_and_other_reasons_only_under_a_hard_budget`、`app::admission::e2e::a_missing_price_is_refused_under_no_soft_or_hard_budget` | 已实现，待编译验证 |
| §8.7.1 裁定 39/42 回写：按预留结算不再由缺价零预留到达；无法定价的用量走 `settle_at_reservation` | unpriced-admission lane G9：`app::billing::settle_item_at_reservation`，`session::engine` 与 `resources::vector_store_api` 的无法定价分支改走它 | 已实现，待编译验证 |
| §8.10.8 第 5 步、E-P7T19-3：工具价格显式 0.0，`ToolCallPlan.price: Money` | unpriced-admission lane G1（MCP 部分）：`domain::mcp::price::price_for` 返回 `Money`，准入按"价格非 0 或硬预算"预占 | 已实现，待编译验证 |

### 双向审查结论（ruling 71 补行）

**核对范围**：本节三行与设计 §6.4、§8.7.1 裁定 39/42 回写、§8.10.8、§8.10.16 的 ruling 71 回写。**正向**：三个设计条目各有一行。**反向**：本节只追加 unpriced-admission lane 的实现，均可追溯到上述条目。**不匹配清单**：无。

## 设计 ↔ 计划对照表补行（2026-12-06，审计 L4 infra-hygiene）

审计 `audit-2026-12-06-p0-p6.md` 的 G11、G19、G22 在本计划的交付面上关闭（分支 `feature/infra-hygiene`）。主表与 2026-12-05 补行表不变。

| 设计条目 | 计划任务 / 交付 | 说明 |
|---|---|---|
| §3 约束（禁止 `SELECT *`） | G11：`request_log/analytics.rs` 六处 `page` CTE、`keys.rs` 到期扫描的 `dated` CTE、`request_log/maintenance.rs` 的 `RETURNING`、`test_suite/src/tenant.rs` 三条种子插入改为显式列；`xtask strict-scan` 新增 `SelectStar` 规则（`query!`/`query_as!`/`query_scalar!` 文本，扫描 `crates/`、`tests/test_suite`、`xtask`） | 用例 `xtask::strict_scan::star_projections_in_sqlx_macro_text_are_rejected_and_other_stars_are_not`、`xtask::strict_scan::crates_are_scanned_only_for_star_projections_env_reads_and_refusal_reasons`（原名 `crates_are_scanned_only_for_star_projections`，env-read lane 改名）、`the_real_repository_has_zero_violations` |
| §8.12 实现期回写（P2）未关闭事项 S2 | G19：`ensure_unfenced` 记 `partitions.ensure_unfenced_txn`（`db.statements` = 3、`db.statements_after_lock` = 0、`db.lock_held_us`） | 用例 `app::jobs_p2::start_up_unfenced_ensure_records_its_statements_and_lock_hold_on_its_span` |
| §8.12 实现期回写（P2）未关闭事项 S4 | G19：`billing.lease_ttl ≤ billing.retention.reconciliation_sla`，超出以退出码 2 拒绝（`lease_ttl_above_reconciliation_sla`），推导见设计同节新增条目（§8.7 恢复、§8.7.1 墓碑围栏） | 用例 `server::config::lease_ttl_above_the_reconciliation_sla_is_refused_and_equal_to_it_is_accepted` |
| §8.12 实现期回写（P2）未关闭事项 S4 的上界（[协调方按推荐裁定 2026-12-06：ruling 102]） | G19：`billing.retention.reconciliation_sla` ≤ 1200 个月（同 `retention.spend_events`），超出以退出码 2 拒绝，不截断（`crates/server/src/config.rs` 的配置校验） | 用例 `server::config::reconciliation_sla_above_1200_months_is_refused_and_1200_months_is_accepted`（closure-docs lane 补行，复审 2026-12-06c M6） |
| §8.2 covers 规则（用户裁定 35）与 §5.2 分层 | G22：规则只在 `domain::limits::LimitScope::covers`；`infra-postgres` 的 `billing/admit.rs` 校验与 `billing/settle.rs` 计提调用它，infra 副本删除 | 用例 `domain::limits::owner_scope_covers_every_operation_and_resource_scope_covers_its_own_and_child_operations`；既有准入用例 `app::admission` 的 ruling 35 用例回归 |

**双向审查结论**（2026-12-06）：正向——G11、G19 两项、ruling 102 的 SLA 上界、G22 各有一行交付与用例；反向——本节每行都回指上列设计条目，无超范围项。不匹配清单：无。

## 设计 ↔ 计划对照表补行（2026-12-06，复审 N7 price-missing-ssot lane）

复审 `reaudit-2026-12-06b-p0-p6.md` N7 在本计划交付面上关闭（分支 `feature/price-missing-ssot`）。语义不变，设计无需回写。

| 设计条目 | 计划任务 / 交付 | 说明 |
|---|---|---|
| §6.4 `Price` 缺价拒绝（用户裁定 2026-12-06：ruling 71）的唯一权威原因码 | N7：`app` 的 guardrails/billing、jobs/{async_jobs,batches,runs}、mcp/semantic_filter、sandbox/billing、inference/search/caller 与全部 provider bound 改用 `litellm_domain::cost::bound::PRICE_MISSING`；`manus.rs` 私有副本删除；`resources/misc.rs` 改调 `crate::inference::zero_bound`，私有副本删除 | 既有缺价拒绝用例回归（`domain::bound`、`app::inference::search_call`、`app::async_jobs::batches`、`infra_providers::*` 的 `price_missing` 断言） |
| §3 约束（静态检查）与 §6.4 | N7：`xtask strict-scan` 新增 `RetypedRefusalReason` 规则：`crates/` 生产代码中 `"price_missing"`/`"price_required"`/`"bound_required"` 字面量在 `REFUSAL_REASON_ALLOWLIST`（定义文件、告警种类、结算证据键）外即违规 | 用例 `xtask::strict_scan::a_refusal_reason_literal_in_crates_outside_the_allowlist_is_rejected`、`every_refusal_reason_allowlist_entry_names_a_reason`、`xtask::strict_scan::crates_are_scanned_only_for_star_projections_env_reads_and_refusal_reasons`（原名 `crates_are_scanned_only_for_star_projections_and_refusal_reasons`，env-read lane 改名）、`the_real_repository_has_zero_violations` |

**双向审查结论**（2026-12-06）：正向——§6.4 原因码 SSOT 与静态检查各一行；反向——本节两行都回指上列设计条目，无超范围项。不匹配清单：无。
