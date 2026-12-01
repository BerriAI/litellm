# ADR 046: 请求与错误日志异步批量写入、尽力而为，不走 outbox，金额只从账本读取

Status: Accepted **[设计方决定]**（设计 ADR-040，P10 计划 Task 47；P10 从 `adr_046` 起编号）。决定内容来自设计 §8.26.3，实现位于 `feature/p10-reqlogs`，**尚未合入 main**：本 ADR 写的是决定，不是已验收的实现状态。实现位置、度量数字与用例名待该分支合入后核对（TODO(pending merge of feature/p10-reqlogs)）。

## Context

设计 §14 的编号为 ADR-040，仓库内的编号按 `docs/adrs/` 的实际序列取 046（映射在设计 §14）。依据：设计 §8.26.1 至 §8.26.5、§8.6、§8.7、§10、§4.1，路线图 P10。

控制台的 logs 页、usage 的错误分析、guardrails-monitor 与 `debug` 命令要看到逐请求日志，**包括被拒绝的请求**（认证失败、越权、参数非法、限流、预算不足、网关内部错误）。被拒绝的请求没有结算事务，也没有业务事务。

outbox（§8.6、§8.7）的用途是"必须与业务事务同时提交"的事件。请求日志不属于这一类：日志丢失不影响财务，也不影响授权。同时 §4.1 要求已确认提交的数据同步复制，准入与结算事务在关键路径上，任何额外写入都会增加同步复制要提交的数据量（§10 的预算）。

## Decision

请求日志**直接批量写入 PostgreSQL，不经 outbox，不进入任何业务事务**，写入是异步且尽力而为的：

1. api-http 中间件在入口创建 `RequestLogContext`，管线各步骤补字段；响应结束后（非流式写完 body、流式结束或中断、WebSocket 关闭）由 domain 纯函数 `classify_outcome()` 计算 `outcome`，再执行脱敏、截断与采样判定。热路径上只做字段收集，脱敏与入队在响应发送之后。
2. `RequestLogSink::try_record` 非阻塞，永不 `await`；进入有界 `mpsc`（默认容量 50,000），队列满则丢弃并计数 `litellm_request_log_dropped_total{reason=queue_full}`。
3. 每实例一个 `RequestLogWriter` 任务，使用独立连接池配额 `postgres.pools.logging`（默认 4 个连接），`statement_timeout` 默认 5 s。明细每 500 ms 或累计 2,000 条一次 `INSERT … SELECT FROM UNNEST`（`sqlx::query!`，静态 SQL），正文在 writer 任务内用 team DEK 加密后写 `request_log_bodies`。
4. 事务内 `SET LOCAL synchronous_commit = off`：这类数据不属于 §4.1 的"已确认提交"，崩溃时可丢失最后不到一秒的数据，换取不占用同步复制带宽。
5. 写入失败时指数退避重试 3 次，仍失败就丢弃这一批并计数（`reason=write_failed`）；连续失败超过 1 分钟发出 `request_log_write_failing` 告警事件。停机时在 `shutdown_grace` 内先刷 rollup 再刷明细，超时的部分丢弃并计数（`reason=shutdown`）。
6. rollup 在内存中按维度键累加，每 10 s 一次 `INSERT … ON CONFLICT DO UPDATE SET x = x + EXCLUDED.x`，不受明细队列满的影响，所以除实例崩溃外计数是精确的。
7. **金额只从账本读取**：`request_logs.cost_display` 只是单条日志详情的展示冗余，来自结算结果，结算未完成时为空；任何汇总、报表、导出的金额一律来自 `spend_events` 与 `spend_rollups`，`cost_display` 永不被聚合（由静态测试断言，计划 D16）。
8. 读副本：配置了 `postgres.read_replica_url` 时，请求日志查询走只读副本，写入永远走主库。
9. Redis 会话摘要（`lgw:sess_sum:{team}:{session_id}`，TTL 24 小时）由 §4.2 第 10 步异步 `HINCRBY`，可丢失，丢失时从 `request_logs` 回源。

## Alternatives Considered

**把日志写进业务事务（准入或结算事务）**。被拒绝的请求没有可依附的事务；对被接受的请求，会把一行宽表写入放进同步复制的关键路径，增加提交体积与尾延迟，并且日志写入失败会反过来使计费或授权失败，把一个可丢失的数据绑成了强一致数据。

**走 outbox（`event_outbox` 加排序器加游标）**。outbox 保证"至少一次且与业务事务原子"，而请求日志既不需要原子性也不需要至少一次；按请求写一行 outbox 再由排序器搬运，会让 5,000 events/s 的结算事件路径与日志共用同一个单写者排序器（`adr_040`），日志洪泛会挤占结算事件的吞吐（`adr_007` G6 的门槛）。被拒绝的请求仍然没有事务可挂。

**同步直写（每请求一次 INSERT，不批量）**。每请求一次往返，写放大与连接占用随 QPS 线性增长，且直接落在响应路径上。

## Consequences

Benefits:

- 日志洪泛、队列满或日志库变慢只丢日志，不影响准入、结算与响应时延（热路径只做字段收集，入队在响应之后）
- 批量 `UNNEST` 插入把写放大降到每 500 ms 或 2,000 条一次
- 被拒绝的请求与成功的请求走同一条写入路径，错误分析不缺数据
- 汇总金额只有账本一个来源，日志表中的展示金额不会与账本分叉

Costs:

- 日志不保证完整：队列满、写入连续失败与停机超时都会丢弃，必须靠 `litellm_request_log_dropped_total` 与 `request_log_write_failing` 观测，不得把日志当作审计依据（审计走 `audit_log`，且有触发器防篡改）
- `synchronous_commit = off` 使崩溃时丢失最后不到一秒的数据
- rollup 在实例崩溃时丢失内存中尚未落盘的累加量
- 需要独立的连接池配额与读副本配置，并把"请求日志入队"登记为 §10 预算表的非关键路径一行
