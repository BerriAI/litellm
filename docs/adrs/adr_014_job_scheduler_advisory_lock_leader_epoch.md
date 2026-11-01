# ADR 014: 后台任务统一调度，选主用直连 DSN 上的 advisory lock，`leader_epoch` 围栏业务事务

Status: Accepted

## Context

设计 §14 ADR-020；设计 §8.16（后台任务与选主）、§4.1（`--role`）、§13.1。实现位置：`crates/ports/src/{jobs.rs, ops.rs}`（`JobLock`、`JobRunRepo`、`LeaderLease`、`Role`）、`crates/infra-postgres/src/jobs.rs`（`PgJobLock`、`PgJobRunRepo`、`fence`、`job_lock_key`）、`crates/app/src/jobs/{mod.rs, scheduler.rs}`（`Job`、`JobScheduler`）、`crates/app/src/ops/heartbeat.rs`（`HeartbeatLoop`、`HeartbeatCleanupJob`）、`crates/app/src/secrets/kek.rs`（`KekRewrapJob`）（Task 19 已落地）。计划 D21、D22、PF7（P1 计划）。

许多周期任务只能由一个实例执行：分区清理、目录激活、KEK rewrap、key 生命周期等。会话级 advisory lock 在持锁连接断开时自动释放，足以做选主，但锁连接与业务事务不在同一条连接上（锁在直连会话，业务事务走 pooler），锁连接断开后旧 leader 可能仍在执行。如果不加围栏，旧 leader 与新 leader 会双写

## Decision

**选主（D21）。** 每个任务一把会话级 advisory lock，key = `sha256("litellm-job:" + name)` 前 8 字节按大端解释为 `i64`（`job_lock_key`）。同一实例的全部任务锁在一条直连会话上（`postgres.listen_url`，PgBouncer transaction pooling 下会话级锁不可用），该连接的 `application_name = litellm_jobs_<instance ulid 小写>`，每实例唯一（预检 PF7：原先共用 `litellm_jobs`，按名终止连接时会误杀其他实例的锁连接）。锁连接由一个 actor 持有，每 5s `SELECT 1` 并被动读取以尽快发现断开；失败即 `lost` 置 true，所有租约作废，调度器取消运行中的任务并重建锁连接

**围栏。** 当选事务把 `job_runs.leader_epoch` 加 1，并写入 `leader_instance_id`、`elected_at`。任务的每个业务事务第一句 `SELECT leader_epoch FROM job_runs WHERE job_name = $1 FOR SHARE`（`fence`），与租约持有的 epoch 比较，不等即 `Fenced { mine, current }`，调用方事务随之回滚。`FOR SHARE` 使"新 leader 的 epoch 递增"必须等在途的围栏事务提交，所以旧 leader 的下一个事务才会被拒，而不是与新 leader 交错写

**选举受 `lock_timeout` 约束（Task 18 执行期裁定）。** 选举事务内先 `SET LOCAL lock_timeout = <election_interval>`。若不设，一个冻结的实例持着围栏事务会让选举永远阻塞，关停也因 `elect` 在运行循环里被内联等待而挂起。超时则解锁并返回 `Err`，epoch 不变；测试覆盖"选举被另一持有者的围栏事务阻塞时，shutdown 仍能返回"

**周期不随 leader 切换重置（Task 18 执行期裁定）。** `Every(d)` 任务"上次开始后 d 到期才运行"。`last_started_at` 若只在内存里，每次发布或故障切换新 leader 都会立即重跑所有每日、每小时任务。因此选举事务 `RETURNING last_started_at`（epoch 微秒）经 `LeaderLease.last_started` 带给调度器初始化 `next_due`，新 leader 不会重跑在其周期内已开始的任务。已知局限：`next_due` 比较的是 DB 的 `now()`（`last_started_at`）与实例 `Clock`，两者时钟偏差会平移周期，最终评审前文档化或改用 DB 时间

**调度器。** `role` 不运行的任务不尝试选主（`admin_only` 且 role 为 `data-plane` 时不运行）；`run_once` 前后调用 `record_start` 与 `record_success`/`record_failure`（每个都带围栏），失败只记录（`last_error`、`consecutive_failures`、`total_failures`）并等待下个周期，不退出循环；`JobError::Job(s)` 的 `Display` 原样输出 `s`，目录刷新依赖这一点把 `catalog_refresh_failed: …` 前缀存入 `last_error`。被围栏拒绝（`Fenced`）的运行释放其租约。除标注"不选主"或多实例 `SKIP LOCKED` 领取的任务外，设计 §8.16 的任务都经此调度

**分区任务移到 P2（D22）。** P1 没有分区表，分区预创建与清理随首个分区表 `spend_events` 移到 P2；分区 DDL 由 `schema.sql` 中的 PL/pgSQL 函数执行，Rust 侧以静态 `query!("SELECT litellm_ensure_partitions($1, $2, $3)")` 调用，任务事务以 `fence` 开头

**心跳与 KEK rewrap（Task 19 已落地）。** `HeartbeatLoop`（每个实例都跑，不选主）每 15s（`heartbeat.interval`）`beat` 一次，上报模板里的 KEK、当前快照的 revision 与就绪 `watch` 的值，`last_seen_at` 取 DB 时钟；行被清理（`NotRegistered`）时以完整心跳模板重新 `register`（WARN `heartbeat_reregistered`），该注册与启动注册同为 KEK 守卫注册，被拒则不注册、就绪 `kek = registration_refused`（直到注册成功），ERROR `heartbeat_reregister_refused` 只在进入被拒状态时记一次。`heartbeat_cleanup`（每 60s）与 `kek_rewrap`（每 30s）为 admin 任务，事务以 `fence` 开头；`kek_rewrap` 与 `catalog_refresh` 的运行失败共用 `app::jobs::RunFailure`（围栏错误原样上交，其余记 ERROR `<job>_failed` 并写入 `job_runs.last_error`）。门槛与算法按 ADR 012、D16、D42，此处不重复

## Alternatives Considered

**Kubernetes lease 或 Redis 锁选主**。把选主与业务事务放在不同的系统上，围栏仍需 PG；advisory lock 已在 PG 内，不引入额外依赖

**只用 advisory lock，不加围栏**。锁连接断开到旧 leader 发现之间有窗口，旧 leader 的 pooler 事务仍可能提交，分区 DROP、目录激活、rewrap 会被双写

**事务内用 `WHERE leader_epoch = $mine` 作业务条件**。要求每个业务 SQL 都带这个条件，容易漏；统一以 `fence` 作为事务第一句更易审计

**所有实例共用一个 `application_name`**。按名终止连接的运维动作或测试会误杀其他实例的锁连接，也使故障注入无法精确指向某个实例

**选举不设 `lock_timeout`**。见上，冻结实例可使选举与关停无限期挂起

## Consequences

Benefits:

- 同一时刻只有一个实例执行带围栏的任务，leader 切换时旧 leader 最多完成其已持有围栏的事务，之后一律被拒
- 周期任务的节奏跨 leader 保持，发布与故障切换不会触发突发重跑

Costs:

- 每个任务的业务事务都必须以 `fence` 开头，漏写就失去围栏保证；Task 19、20 之后新增任务要按这个约定
- 锁连接是一条额外的直连 PG 连接，数量随实例线性增长，需计入 PG 连接预算
- `next_due` 的 DB 时间与实例时钟之间存在偏差风险，待最终评审处理
