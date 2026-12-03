# ADR 013: 临时盘、Redis Cluster、PgBouncer 下运行，PG 同步持久化是财务保证的部署前提

Status: Accepted

## Context

设计 §14 ADR-013；设计 §4.1（基础设施约束、连接与查询隔离、入站保护、CORS）、§13.1（灾备）、§8.2（Redis 降级只在准入时生效）、§8.14（出站）。实现位置：`crates/infra-postgres/src/{pools.rs, durability.rs}`（连接池隔离、持久性检查与探针）、`crates/infra-redis/src/{client.rs, keys.rs, script.rs}`（懒连接、hash tag、`CrossSlot`）、`crates/app/src/ops/readiness.rs`、`crates/api-http/src/{ops.rs, inbound.rs}`（就绪状态、`/health/live|ready`、入站保护）、`crates/server/`（`--role`、退出码、SIGTERM、配置加载，Task 26 已落地）。计划 D2、D12、D13、D24、D25、D30、D36、PF15（P1 计划）。

网关的计费与预算以 PG 为唯一权威。部署形态决定这些保证能否成立：实例跑在只有临时盘的 K8s 里，Redis 可能是 Cluster，PG 前可能有 PgBouncer（transaction pooling）。如果不把这些前提写成可检查的条件，一次同步副本丢失或一次主从切换就会把"已确认的提交"丢掉，或者让会话级特性（LISTEN、advisory lock）悄悄失效

## Decision

生产部署必须满足以下条件，且每一条都对应一个运行时检查或拒绝路径：

**实例无本地持久状态。** 临时盘，不依赖本地持久化。Redis 不承载唯一一份计费事实（限流、cooldown、缓存、会话是可重建的状态），PG 保存业务配置、调用意图、预算账户和账本

**PG：同步持久化是前提（D12）。** `postgres.durability = "sync_replicated"`（默认）或 `"single_node_dev"`。前者要求 `synchronous_standby_names` 非空、`synchronous_commit ∈ {on, remote_write, remote_apply}`，并且 `pg_stat_replication` 里存在 `sync` 或 `quorum` 的备库，否则就绪检查为 `sync_replication_unavailable`（fail closed）；后者启动时 WARN，只用于功能验证。业务连接从不降低 `synchronous_commit`。就绪还要求一个持久化探针：一个调用 `pg_current_xact_id()` 的空写事务（分配 xid，提交需等待同步副本确认），超时 2s，最多每 5s 执行一次，最近一次成功探针距今超过 `probe_max_age`（15s）即 `probe_stale`（取值来自计划 D12 与 Task 25，由 Task 26 的引导配置提供）。`durability::check` 只检查设置，连通性由 `persist_probe` 证明，就绪必须两者都满足。`pg_stat_replication` 的 `sync_state` 需要网关 DB 角色具备 `pg_monitor`，否则就绪 fail closed；该要求写入 P11 的部署文档。同步副本丢失时提交阻塞、故障切换后已确认提交不丢、PITR 属于本地单节点无法证明的部分，推迟到 adr_007 的基准环境（P12 灾备演练）

**PG：连接池隔离，LISTEN 与 advisory lock 走直连。** 认证回源、准入与结算、管理写、后台任务各自一个池（`auth`、`admission`、`admin`、`jobs`），互不挤占；spend 与审计分析走 `analytics` 池，配置了 `postgres.read_replica_url` 时走只读副本，否则走主库，两种情况都带独立的 `statement_timeout`（经连接启动参数设置，不允许为 0；经 PgBouncer 时该启动参数需要 PgBouncer 的 `ignore_startup_parameters` 放行）。`close()` 对每个池有界（`close_timeout`，默认 30s，超时 WARN），避免 SIGTERM 后被一个未归还的连接无限拖住。`LISTEN/NOTIFY` 与会话级 advisory lock 使用单独配置的直连 DSN `postgres.listen_url`，因为 PgBouncer transaction pooling 下它们不可用（ADR 011、ADR 014）

**Redis：不可达不阻断启动（D13、D36）。** 客户端懒连接，后台指数退避（0.5s 到 30s）重连；`redis` 就绪检查为 `degraded`，不影响 ready，降级策略只在准入时生效（设计 §8.2）。supervisor 在 Up 时每 5s（`health_interval`）发 `PING`，超时或出错即标记 Down，避免静默分区仍显示 Up；连接代数（generation）保证旧连接的错误不会误丢新连接。Redis 错误对外只给固定类别文本，不带驱动消息（驱动消息可能含 URL 中的口令）。Cluster 模式不依赖跨 slot 的多 key 原子操作：多 key 脚本的键 hash tag 不一致时在发送前以 `CrossSlot` 拒绝。Cluster 路径的测试经 `LITELLM_TEST_REDIS_CLUSTER_URLS` live 门控，未跑过前保持"实现中"

**就绪与入站（D24、D25，Task 25 已落地）。** `/health/live`、`/health/ready`（不保留旧路径别名），关停中两者都返回 503。Ready ⇔ 已启动 ∧ 非关停 ∧ 配置在同步期限内 ∧ PG 检查与最近探针 ∧ KEK 检查（ADR 012）；`redis = degraded` 不影响。入站：超过全局并发上限立即 503 `{"error":"overloaded"}` + `Retry-After: 1`，`/health/*` 不受并发上限；并发许可由信号量中间件持有到响应 **body 结束**（错误或丢弃同样释放），不是到响应头发出——tower 的并发限制器在返回响应头时就释放许可，SSE 流会因此不受限。body 上限按 `Content-Length` 预检返回 413，流式 body 超限同样 413。CORS 数据面与管理面分别配置，默认均为空，列表在配置加载时预解析为 `HeaderValue`，非法字符串在加载时即被拒绝（Task 26 的配置加载按此执行）

**退出码（D30，Task 26 已落地）。** 0 正常；1 其他错误；2 用法或配置无效；3 `schema_meta` 不一致；4 启动依赖失败（PG 不可达、KEK 加载失败或缺失），运维可据此区分。失败的步骤记 ERROR `startup_failed { step, error_kind }`，映射由子进程测试逐项覆盖：`config_invalid`（键、类型、取值格式、跨字段规则、明文连接 URL 语法）→ 2；`secrets_config_invalid`（`Resolver::new` 拒绝的后端配置）→ 2；`secret_url_invalid`（`secret://` 解析出的 PG/Redis URL 不合语法，`secrets_kek` 步骤）→ 2；`seed_invalid`、`seed_conflict` → 2；`schema_mismatch`、`schema_missing` → 3；`postgres_unreachable`、`postgres_error`、`secret_resolve_failed`、`kek_load_failed`、`kek_not_loaded`、`seed_stale_kek` → 4。配置错误只给键路径与错误类别，从不回显取值（TOML 类型错误会引用取值，统一经 `util::error::value_free_de_message` 去值），`check-config`、启动日志与热加载 WARN `config_reload_failed` 同一口径；Redis URL 不合语法是配置错误，不会表现为永久 `Down`

**测试环境（D1、D2、PF15）。** 本机无 Docker，测试使用共享 PG16 中按工作树标签命名的独立库与 Redis 键前缀；PG 与 Redis 不可达即测试失败，云凭证、远程网络、Redis Cluster、Vault/CyberArk 是 live 依赖，`local` 模式记录跳过，`release`/`record` 模式失败。共享 PG 的连接预算由 `max_connections = 300`（本机 Homebrew PG16 的 `postgresql.conf`；11 线程实测单库最多 22 条连接，`api_http::*` 峰值 175）与 `test_pool_sizes()` 控制；`pg_heavy` 串行组只保留计划列出的组与启动子进程（`litellm-server`、drill probe、sandbox runner、`node`/vitest）的用例，其余 PG 用例按默认线程数并行

## Alternatives Considered

**默认 `single_node_dev` 或自动退回异步提交**。同步副本不可用时仍接受新调用，已确认的提交可能在故障切换后丢失，违背"只有同步提交才有财务保证"

**PG 就绪只靠设置检查**。设置正确但备库已断开时仍显示 ready，所以加持久化探针与 `pg_stat_replication` 检查

**LISTEN 与 advisory lock 走 pooler**。transaction pooling 下会话状态不属于调用方，通知丢失、锁被其他会话持有，无法保证

**并发许可到响应头为止**。长流（SSE）不占许可，并发上限形同虚设

**Redis 不可达时拒绝启动**。Redis 只承载可重建状态，降级由准入路径按 §8.2 处理，拒绝启动会把一次缓存故障放大为全站不可用

## Consequences

Benefits:

- 每个前提都有对应的就绪状态、退出码或启动校验，违反时拒绝服务而不是静默降低保证
- 池隔离使分析查询、后台任务与管理写不会挤占准入与结算

Costs:

- 部署必须提供同步副本，并授予网关 DB 角色 `pg_monitor`，否则就绪 fail closed
- 同步副本丢失、故障切换与 PITR 在本地无法验证，要等 P12 的基准环境
- Cluster 路径中任一节点的 I/O 错误会重建整个 ClusterConnection，在真实集群上跑过之前保持"实现中"
- 并发许可持有到 body 结束，意味着 body 读取慢的客户端占用许可更久，需要靠 `header_read_timeout` 与全局并发上限配合
