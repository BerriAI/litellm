# ADR 055: 回滚只在 Rust 系统内进行（版本、能力开关、配置），不回退到 Python

Status: Accepted **[设计方决定，2026-10-31 用户范围修订；本文件为 2026-12-05 收尾补写]**（设计 ADR-029；编号取 `docs/adrs/` 下一个空号，正式文件 `adr_029` 已被设计 ADR-018 的 `adr_029_streaming_commit_point.md` 占用，两者无关，见设计 §14 的编号对应）

## Context

设计 §13 与 §1 的运行与运维约束：切换是单向的，切换完成即下线旧 Python 系统并从环境中移除，此后不存在任何可回退的 Python 实例（用户 2026-10-31 的范围修订"完整替换 Python，不做任何遗留"，设计 §16 与 `adr_006`）。上线后仍需要在故障时恢复服务，所以回滚手段必须全部落在 Rust 系统内部，并且在切换前演练过。设计 §14 的 ADR 表列了 ADR-029，但此前没有正式文件（2026-12-05 审计 G(1)）。

## Decision

回滚只有三层，全部在 Rust 系统内：

1. **版本回退**：回退到上一个 Rust 版本。同一 schema 版本内的二进制可以互相回退且计费状态一致；跨 schema 的回退按设计 §9 的"备份 → 重建 → 恢复"执行，不引入迁移机制。
2. **能力开关**：新上线的能力可在引导配置中单独关闭，故障时只关闭出问题的能力，随下次启动生效（设计 §13 的 P12 drills 回写，协调者裁定 2026-12-02）：端点族 `[endpoints] disabled`（封闭集合，关闭的族在认证与准入之前返回 503 `capability_disabled`，不预留、不计费、不调上游）、provider 家族 `[providers] disabled`（未知名称退出码 2）、`[guardrails] enabled = false`、`[routing] smart_enabled = false`；策略所需的 guardrail 因开关关闭而不在快照中时按 fail_closed 返回 503 `policy_unresolvable`，不静默跳过。
3. **配置回退**：配置与路由策略的变更有审计记录与版本，可回退到上一个已知良好的版本（价格目录经 catalog version 回滚）。

不提供任何回退到 Python 的路径。上线 runbook 的"不可回头点"之前发现门禁未满足即中止上线，这不属于回退到 Python。切换后的第一个周期按值守模式运行。

## 验证

- 设计 §11 的演练行"Rust 系统内回滚演练：版本回退、单项能力关闭、配置回退"。
- 用例：`e2e::drills::rollback::binary_swap_within_one_schema_version_keeps_the_ledger_consistent`、`e2e::drills::rollback::disabling_one_capability_affects_only_that_capability`、`e2e::drills::rollback::config_rollback_through_catalog_version_rollback_restores_the_previous_version`；能力开关的路由覆盖见 `api_http::capability_switch`。
- 发布记录：P12 的演练记录（`docs/release/drills/`）在可丢弃环境里实跑后补入，属 live 债务，不在本 ADR 的结论内。

## Alternatives Considered

- 保留一套可切回的 Python 部署作为回退：与用户的零 Python 决定（`adr_006`）冲突，也会让两个系统的账本分叉，不采用。
- 双写影子期后再切换：用户没有可镜像的生产流量（设计 §13 门禁第 4 项改为离线回放），不采用。

## Consequences

故障恢复只能依靠 Rust 版本、能力开关与配置版本，所以同一 schema 版本内的二进制兼容性、开关的隔离性与配置回退的收敛是发布门禁的一部分（设计 §11、§13）。跨 schema 的回退需要停机与"备份 → 重建 → 恢复"，代价高，DDL 变更须经过设计 §9 的流程审查。
