# ADR 046: 请求日志直接批量写入、尽力而为，不走 outbox，也不进入业务事务

Status: Accepted **[设计方决定]**（设计 ADR-040，P10 计划 Task 28、47）

## Context

设计 §8.26.1 要求每个到达数据面的请求都有一行运维数据，包括从未创建 billing operation 的请求：认证失败（401）、权限不足（403）、参数错误（400）、限流（429）、硬预算拒绝（402）、持久化不可用（503）。这些请求没有业务事务。`spend_events` 是财务事实，在结算事务内同步写入；`request_logs` 是运维与审阅数据，金额只作展示用冗余。

依据：设计 §8.26.3、§4.1（"已确认提交"要求同步复制）、§10（关键路径预算）、§8.6 与 §8.7（outbox 的适用范围）。实现位置：`crates/app/src/request_log/queue.rs`、`hook.rs`，`crates/infra-postgres/src/request_log/writer.rs`、`rollup.rs`，`crates/api-http/src/request_log_mw.rs`，`scripts/schema.sql`（`request_logs`、`request_log_bodies`、`request_rollups`）。

## Decision

响应结束后由 api-http 中间件把记录交给 `RequestLogSink::try_record`：非阻塞、永不 await，进入有界 mpsc（默认容量 50,000），队列满则丢弃并计数。每实例一个 `RequestLogWriter` 任务在独立连接池配额（`postgres.pools.logging`，默认 4 个连接）上批量写入（`INSERT … SELECT FROM UNNEST`，静态 SQL，`statement_timeout` 默认 5 s），事务内 `SET LOCAL synchronous_commit = off`。失败时指数退避重试 3 次，仍失败就丢弃整批并递增 `litellm_request_log_dropped_total{reason}`，连续失败超过 1 分钟发出 `request_log_write_failing` 告警。rollup 在内存中按维度键累加，每 10 s 以 `ON CONFLICT DO UPDATE SET x = x + EXCLUDED.x` 写入，计数发生在入队尝试之前，所以明细队列满不影响 rollup，除实例崩溃外计数精确。停机时在 `shutdown_grace` 内先刷新 rollup，再刷新明细，超时部分丢弃并计数。金额、预算与导出一律不读这里的 `cost_display`。

## Alternatives Considered

**写进准入或结算事务**。被拒绝的请求没有可附着的事务；对成功请求，会把关键路径上同步复制提交的数据量放大，日志写入变慢会直接拖慢准入与结算，且日志不可用会连带使请求失败，而日志丢失本不影响财务或授权。

**走 outbox**（§8.6、§8.7）。outbox 的前提是事件必须与业务事务同时提交，请求日志没有这个要求；每个请求一行 outbox 再由排序器搬到 `event_log` 会让写放大翻倍并与计费事件争用单写者排序器的吞吐（`adr_040`、`adr_042` 的 G6 门槛），而日志不需要至少一次投递。

**同步写入并在失败时让请求失败**。把一个运维数据的可用性变成推理请求的可用性，违反"日志不影响请求与财务"的边界。

## Consequences

Benefits:

- 热路径只收集字段，脱敏、截断与入队在响应发送之后执行，客户端可见延迟不增加
- 日志存储故障或拥塞只表现为有计数、有告警的丢弃，不影响请求、授权与账本
- 明细、正文与 rollup 的故障域分开：正文单独成表且保留期更短，rollup 精确计数

Costs:

- 明细可以丢失（队列满、写入失败、崩溃时最后不到一秒的数据），所以任何需要完整性的结论都必须来自 `spend_*`，由静态用例固化"金额只读 `spend_*`"
- 需要独立连接池配额、丢弃指标与写入失败告警，并在运维文档中说明丢失语义
- 正文保存规则（护栏知识三态、掩码代数、block 清空，设计 §8.26.5）要在写入端 fail closed，宁可不保存也不保存错误版本
