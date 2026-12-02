# ADR 053: 平台 Redis 状态键带组织段，读写失败一律退化为无状态

Status: Accepted **[设计方决定，控制方签字，用户可否决]**（设计 §8.24 的实现期回写；P9 计划 D9、OD-10、OD-15、OD-21、OD-22，Task 56；本记录写于 2026-12-02）

## Context

设计 §8.24 把智能路由的 Redis 状态键写成 `{profile}:{session}`（`lgw:saff` 亲和、`lgw:cxs` 会话分类状态、`lgw:ads` adaptive 反馈）。路由器可以是全局的，session id 由客户端给出：不同组织可以使用同一个 session id，不带组织段时一个组织能读写另一个组织的状态。另外 P9 新增的 Redis 状态含正文或正文派生物（压缩原文、语义缓存条目、会话分类状态），保留期规则原先只落在响应缓存。

依据：设计 §8.24、§8.5、§8.14（租户隔离）；P3 Task 45b 的保留期上限 `domain::cache::cache_ttl`。

## Decision

1. **键带 `{org}` 段**：`lgw:saff`、`lgw:cxs`、`lgw:ads` 在 `{profile}:{session}` 之前加组织段。文中 `{...}` 是占位符，不是 Redis hash tag；这些键没有 hash tag，`{org}` 段不当 hash tag（避免热点集中在一个 slot），若以后 `lgw:saff` 与 `lgw:cxs` 共用 Lua 再统一 tag。
2. **其余平台键同样按租户划界**：语义缓存键为 `{prefix}sem:{team:<team>}:<namespace digest>:<part>`，同一 team 的命名空间共用 team 的 hash tag，所以一次 team 级 flush 找得到全部（`crates/infra-cache-semantic/src/redis.rs:62`）；compression 的密文 AAD 为 `lgw:cmp:{team}:{key_id}:{call}`（`crates/app/src/platform/compression/plugin.rs:58`）。
3. **读写失败退化为无状态**（OD-15）：亲和视为未命中，熔断视为关闭并告警，反馈跳过，语义缓存视为未命中；请求不失败，授权检查照常。智能路由是偏好，不是安全边界，硬预算与授权在别处保证。
4. **含正文的 Redis 状态受同一保留期规则约束**（OD-10，**默认按保守执行**，用户可否决）：缓存 TTL 取"缓存 TTL、组织请求日志保留期、team 的 `body_retention_days`"的最小值，保留期为 0 时功能退化（不压缩、不写语义缓存、无会话状态、跳过 adaptive 反馈、shadow 计 `withheld`），不报错。
5. **保留期源不可读时失败关闭**（OD-21）：`RetentionError::Unavailable` 时缓存不写，宁可不缓存也不超期；真实源只在配置快照未就绪时返回 `Unavailable` 并计数告警。
6. 缓存 TTL 以整秒计，亚秒级保留期向下取整为 0 即不写（OD-22）；保留期列以天为单位，亚秒级只会出现在测试注入的源。

## Alternatives Considered

- 把 `{org}` 当 hash tag：同组织的键落同一 slot，但全局路由器的热点集中到一个 slot，不采用。
- Redis 失败时让请求失败：智能路由故障会放大成全站故障，不采用。
- 只对响应缓存应用保留期：含正文状态可以活得比合规期限长，不采用。

## Consequences

跨组织同名 session 不再互相可见；Redis 不可用时路由质量下降但请求与授权不受影响。保留期为 0 的组织得不到压缩、语义缓存与会话分类，这是有意的。

当前状态（树 `989c3bd317`，未编译未运行）：语义缓存与 compression 的键已在代码里；`lgw:saff`、`lgw:cxs`、`lgw:ads` 在该树里没有出现，其实现属 `feature/smart-routing-runtime`，**pending lane**，该 lane 合入时本 ADR 的第 1 与第 3 条以其代码为准核对。
