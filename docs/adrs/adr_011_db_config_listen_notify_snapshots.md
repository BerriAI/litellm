# ADR 011: 业务配置存 DB，经 LISTEN/NOTIFY 与 ArcSwap 快照热更新；引导配置用 TOML

Status: Accepted

## Context

设计 §14 ADR-006；设计 §8.12（配置与热更新）、§5.3（ArcSwap 分片快照）、§8.1（LISTEN 断开与同步期限）、§4.1（`postgres.listen_url` 直连）。实现位置：`crates/infra-postgres/src/{snapshot.rs, listener.rs, revision.rs}`（一致性快照与订阅）、`crates/app/src/config/{snapshot.rs, reloader.rs, seed.rs}`（`Snapshot`、`Reloader`、seed；`seed.rs` 属 Task 27，尚未实现）、`crates/ports/src/config.rs`（`SnapshotSource`、`ConfigSubscription`、`ConfigNotification`、`RevisionVector`）、`crates/server/src/{config.rs, startup.rs, hot_reload.rs}`（引导配置与启动顺序，Task 26 尚未实现）。计划 D10、D14、D26、D27、D40（P1 计划 `2026-11-01-rust-rewrite-p1-persistence-infra.md`）。

网关是 N 个无状态实例，业务配置（模型组、deployment、凭证、组织、team、预算等）必须由所有实例看到同一份结果，并且不能因为一次通知丢失而让某个实例长期使用旧配置。需要定下四件事：配置放在哪里、变更如何传播、实例如何在"订阅"和"加载"之间不漏变更、引导配置与业务配置如何分工

## Decision

**两类配置，各有唯一来源。** 引导配置（监听地址、PG/Redis 连接、secret 后端、KEK 引用、日志级别、限流与超时默认值等）是 TOML 文件，启动时读取。业务配置只存 PG，经管理 API 修改；引导配置不声明业务配置，避免同一能力两个配置源。P1 的引导配置只有 `log.level` 可热更新：每 5s 轮询配置文件的 sha256（可覆盖 K8s ConfigMap 的符号链接替换），其余字段变更记 WARN `config_change_requires_restart` 并忽略（D26）

**变更传播。** 每个写业务配置的事务在同一事务内更新实体、递增 `config_revision`（ADR 016 定义其按作用域分行），并执行 `pg_notify('litellm_config', payload)`。NOTIFY 随提交投递，回滚即消失。payload 为 `{"scope":"global","revision":N}` 或 `{"scope":"org","org_id":"<ulid>","revision":N}`，不含 secret（D14）

**先订阅后快照。** `Reloader` 公开三个启动步骤，`start` 依次执行，Task 26 的 `listen`、`snapshot_load`、`backlog_drain` 三个 `startup_step` 与之一一对应（D40）：

1. `subscribe()`：在直连 DSN 的专用命名连接上执行并提交 `LISTEN litellm_config`，返回时 LISTEN 已生效
2. `load_initial()`：在一个 `REPEATABLE READ READ ONLY` 事务里读 revision 向量与全部实体（同一快照），价格目录的 active 文档随快照一起加载。未先 `subscribe` 则返回 `NotSubscribed`
3. `drain_backlog()`：重新读 revision 向量，与已应用的不等即全量重载，相等即 `Ignored`；订阅期间排队的旧通知在运行循环中按 `revision <= applied` 忽略

**重载规则**（D14，确定化 §8.12）：通知的 revision 不大于已应用值则忽略；是某个组织的下一个连续 revision 且读取时其余作用域未变则只重建该组织，快照中其他组织的 `Arc` 指针不变；`Global`、缺号、未知作用域、读取时 revision 已超过通知一律全量重载。快照与已应用 revision 原子发布，不用组织的局部重载冒充更高的全局 revision。LISTEN 连接断开（`Lost`）是终态：状态置 `Stale(ListenLost)` 并立即发布 `All` 失效，丢弃订阅，重新订阅后再全量重载。任何加载失败都不改快照与已应用 revision，状态置 `Stale(ReloadFailed)`，按 1s 起步、30s 封顶的退避重试。每 `config_sync.check_interval`（默认 60s）读一次 revision 向量兜底，任何作用域不一致即全量重载；`config_sync.deadline`（默认 120s）内未确认同步则 `is_admissible` 为假，就绪检查随之失败

**价格目录**随快照发布：全量重载后若 `global.active_catalog.id` 与上一快照不同，则 `CatalogStore::load_document` 后与快照原子发布，失败即本次重载失败；id 相同则复用上一快照的 `Arc`（ADR 015）

**启动校验。** `schema_meta` 保存 `scripts/schema.sql` 原始字节的小写 hex sha256，`infra-postgres/build.rs` 在编译期嵌入同一 hash，不一致拒绝启动（退出码 3）。xtask 独立计算该 hash 并由测试比对两者，xtask 因此不依赖 `infra-postgres`，`.sqlx` 过期时 xtask 仍可编译并再生成它（D10）

**seed。** seed 文件只含全局 `credentials`、`model_groups`、`deployments`（P6/P8 扩展 IdP 与集成），只在 `seed_imports` 为空时导入；之后出现不同 hash 记 WARN `seed_ignored_db_initialized` 并不导入；导入在 `job_lock_key("seed_import")` 的 advisory lock 下执行，同一 hash 只导入一次（D27，Task 27 尚未实现）

## Alternatives Considered

**业务配置放文件或 ConfigMap**。多实例改动不原子，管理 API 的写入也无处落地，也无法在同一事务内与实体一起提交

**定期轮询取代 NOTIFY**。传播延迟等于轮询周期，轮询周期缩短会放大 PG 负载。保留 NOTIFY 做低延迟路径，60s 的 revision 向量读取只做兜底

**先快照后订阅**。快照读完到 LISTEN 生效之间的提交会被漏掉。先订阅再快照，快照之前的通知可忽略，之后的通知不会丢

**LISTEN 放在 PgBouncer 的 pooler 连接上**。transaction pooling 下会话级 LISTEN 不可用，因此使用独立的直连 DSN

**xtask 依赖 `infra-postgres` 取 schema hash**。`.sqlx` 过期时 xtask 无法编译，也就无法再生成 `.sqlx`，形成死锁

## Consequences

Benefits:

- 所有实例对同一 revision 收敛到同一快照，断线、丢通知、并发启动都有明确的回退路径（全量重载），不会跳过其他组织的变更
- 失败不推进 revision，实例要么在旧配置上保持一致，要么在超过同步期限后停止准入，不会用半新半旧的数据

Costs:

- 每次全量重载读取全部配置，规模增长后需要在 P12 压测中核对；局部重载只覆盖单个组织的连续变更
- 只有 `log.level` 可热更新，其余引导配置变更都需要重启
- 依赖一条专用的直连 PG 连接，该连接的断开会让实例进入 `Stale` 直到重订阅完成
