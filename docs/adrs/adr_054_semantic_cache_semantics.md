# ADR 054: 语义缓存的语义：阈值必填、命名空间隔离、值用 team 密钥加密、逐次授权复核

Status: Accepted **[设计方决定，控制方签字，用户可否决]**（P9 计划 OD-1、OD-2、D16，Task 36、37、56；设计 §8.5、附录 A.3.4；本记录写于 2026-12-02）

## Context

设计 §8.5 与 A.3.4 只列了缓存的三个后端，没有写相似度阈值、命名空间、embedding 模型来源、条目内容、后端数据结构与容量。语义缓存的最大风险是缓存投毒与跨租户命中：宁可降低命中率。本机 Redis 不能假设装有搜索模块。

依据：设计 §8.5、§8.18.8（`CacheEmbedding` 附属 operation）、§8.13（team DEK）；P3 Task 45b 的保留期上限。

## Decision

1. **阈值必填**：`CachePolicy.semantic.threshold_milli` 存在才启用，缺省即不启用；每个 requested group 一个策略（`group_semantic_policy`，`crates/app/src/cache/semantic.rs:211`）。
2. **命名空间**：team、requested group、路由配置版本、插件策略版本、规范化控制项摘要，加上除最后一个问题之外的整个请求（`namespace_of`，`semantic.rs:455`）；匹配只在同一命名空间内。
3. **embedding 经附属 operation**（`AttachedRole::CacheEmbedding`，`crates/domain/src/billing/roles.rs:35`），与主调用同一准入与结算。
4. **条目值用 team DEK 加密**，AAD 绑定命名空间摘要与条目 id（`aad`，`semantic.rs:480`）；向量明文不含正文。
5. **Redis 后端不依赖搜索模块**：有界集合加进程内 top-k，每命名空间默认 1000 条，超出淘汰最旧（`crates/infra-cache-semantic/src/redis.rs:39`）。
6. **命中与精确缓存同一套逐次授权复核**（`authorize_entry`，`crates/app/src/cache/mod.rs:408`）；embedding、后端、解密、解码、授权任何一步出错都是未命中，不是错误。
7. **对象存储缓存（s3、gcs、azure-blob）**实现 `CacheStore`，对象键 `cache/<team>/<digest_hex>`，元数据存 `stored_at_ms` 与 `ttl_s`，读取时检查 TTL 为权威，生命周期规则由部署侧配置，值由 app 层加密（OD-2）。与 L2 同一接口，不引入第二套授权与加密路径。
8. 保留期上限只有一个函数 `domain::cache::cache_ttl`；保留期为 0 即不写（见 `adr_053`）。

## Alternatives Considered

- 向量库自带的租户过滤：隔离依赖外部系统的过滤正确性，不采用。
- 命中后跳过授权复核：缓存投毒可越权，不采用。
- 依赖 RediSearch：本机 Redis 没有，部署多一个硬依赖，不采用。

## Consequences

命中率低于不隔离的方案，换来跨租户与跨配置版本不会命中；每个命中多一次授权复核。验证见 `app::cache::semantic::semantic_namespace_isolates_teams_groups_and_config_versions` 与 `infra_cache_semantic::redis::redis_backend_is_bounded_at_1000_entries_per_namespace_and_evicts_oldest`（树 `989c3bd317`，未运行）。
