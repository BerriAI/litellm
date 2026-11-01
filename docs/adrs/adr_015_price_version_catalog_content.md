# ADR 015: price_version = (目录版本, 覆盖价版本)，目录存完整内容，只有 DB 中 active 的版本被使用

Status: Accepted

## Context

设计 §14 ADR-025；设计 §8.8（成本与模型目录）、§8.7（每个 operation 固定 `price_version`）、§7.4.3、§8.16（目录刷新）。实现位置：`crates/domain/src/cost/catalog.rs`（`CatalogDocument`、`parse_document`、`check_integrity`、`content_sha256`）、`crates/util/src/compress.rs`（gzip）、`crates/ports/src/catalog.rs`（`CatalogStore`、`CatalogSource`）、`crates/infra-postgres/src/catalog.rs`（`PgCatalogStore`）、`crates/infra-catalog/src/{embedded.rs, remote.rs}`、`crates/app/src/catalog/refresh.rs`（`CatalogRefreshJob`）、`xtask/src/catalog_sync.rs`（`xtask catalog-sync`）。计划 D7、D8、D9、D23、D28、D33（P1 计划）。

计费的金额必须可重算：一个 operation 准入时用哪一版价格，结算与事后核对就必须用同一版，即使其间目录刷新、覆盖价被修改、二进制滚动发布。官方目录来自 GitHub raw 的 main 分支，内容不受我们控制，既可能损坏、缩水，也可能被供应链污染

## Decision

**价格版本（设计 §8.8）。** `price_version = (catalog_version_id, overrides_revision)`。`catalog_versions` 保存目录的**完整内容**（gzip 压缩的 `content_gz`，`content_sha256`，`entry_count`，`load_report`，`source` 为 `embedded` 或 `remote`，`is_active`），实例重启从 DB 加载 active 版本。`(doc_kind, content_sha256)` 唯一，每个 `doc_kind`（`price_catalog`、`beta_headers`）至多一个 active 行（部分唯一索引）。价格覆盖、工具价格与成本调整写入时生成不可变的 `price_override_versions` 行，`overrides_revision` 指向它。P3/P7 再为 `catalog_versions` 增加费用上界规则表、provider spec 集合、MCP 工具价格表三列并纳入版本内容 hash（D33）

**纯规则放 domain（D8）。** 目录文档解析、精确优先再唯一的大小写不敏感查找、能力字段与完整性规则是纯函数，放 `domain::cost::catalog`；gzip 放 `util::compress`；`infra-catalog` 只管内嵌字节与远程拉取。原因：ports、infra-postgres、xtask 都需要这些规则，而 §5.2 不允许它们互相依赖。`content_sha256` 只有 `domain::cost::catalog::content_sha256` 一个实现，`parse_document` 也用它（Task 10 执行期裁定）

**条目失败隔离（D7）。** 单条目降级失败（`PriceError` 或非对象）只排除该条目并记入 `LoadReport.failed`，查找该模型视为"目录无此条目"，计价进入 `price_missing`，不按 0；非整数的 `max_*_tokens` 记入 `LoadReport.malformed_capabilities`，不再静默丢弃。整版拒绝只由整体格式错误与完整性策略触发。完整性按**成功降级的条目数**计：至少 50 个，且相对上一 active 版本收缩不超过 50%（`loaded < previous × (1 − ratio)` 即拒绝，恰好一半通过），取值沿用官方 `model-catalog-refresh` 的 `policy.rs`

**只有 active 版本被使用，首次激活串行化（D9）。** 启动时内嵌快照以内容 hash 幂等 `upsert_embedded`；只有该 `doc_kind` 无 active 版本时才在同一事务里激活并 bump `global` revision（事务开头先 `SELECT … FROM config_revision WHERE org_id IS NULL FOR UPDATE`，避免不同二进制同时启动时第二个事务撞 `catalog_versions_one_active` 的 23505）。此后 active 只由选主的刷新任务改变，滚动发布期间新旧二进制的内嵌快照不同也不会让不同实例用不同价格。`upsert_embedded` 在事务前校验 `sha256(raw) == doc.content_sha256`，不一致 fail closed（`Mismatch`），否则字节与摘要不符的行会毒化 `(doc_kind, content_sha256)` 这个键；`load_document` 解压（上限 `MAX_CATALOG_BYTES` 64 MiB）后同样核对行内 sha256，不一致为 `Corrupt`；gzip 不吞错，成员后的尾随字节判 `Corrupt`。`active` 与快照读取共用一个 `fetch_active_meta(conn, kind)`，不再各写一份行映射

**刷新（设计 §8.8、§8.16；Task 20 执行期裁定）。** 刷新由选主的 `catalog_refresh` 任务执行：fetch → `parse_document` → 完整性检查 → 与 active 相同 sha 则不改动 → 否则 `insert_and_activate`（一个事务：`fence` → 按 hash 插入或复用 → 旧 active 置 false → 新行 active → bump `Global`）。顺序是**完整性检查先于"同 sha"检查**：一个已退化的 active 版本应持续告警，而不是被"内容未变"掩盖；刷新本身什么也不写。任何失败保留 last-good 并让 `job_runs.last_error` 以 `catalog_refresh_failed: ` 开头。远程 URL 不得带 query、fragment、userinfo（构造时 `CatalogSourceError::Config`），因为 `source_url` 会入库，带 token 的镜像 URL 不得落库。`pinned_commit` 存在时 URL 必须是 `https://raw.githubusercontent.com/<owner>/<repo>/<40 位 hex>/…` 且 hex 与配置一致。两条激活路径（`upsert_embedded`、`insert_and_activate`）的 `created_at`/`activated_at` 都由应用侧按 epoch 微秒写入（D38、PF6）。重试 3 次、单次 5s、退避基数 2.0、最长等待 30s、抖动 0–1s，取自官方 `RetryPolicy` 的默认值

**供应链信任（设计 §8.8）。** 默认**不开启**远程刷新，开启必须显式配置 URL，并可配置期望的内容 sha256 或固定 commit；出站走 `infra-http` 的 `UrlPolicy`。`xtask catalog-sync` 依赖 `litellm-domain`（完整性规则）、`litellm-infra-catalog`（拉取）与 `litellm-infra-http`，与刷新任务共用同一套规则（D28）

**范围调整。** `infra-cache-memory` 移到 P3（与 `CacheStore` port、A.3.4 local 后端一起），HF tokenizer 移到 P5，P1 只保留 tiktoken（D23、D34）

## Alternatives Considered

**只存目录版本号，内容用内嵌文件**。远程刷新后的版本无处保存，重启后无法重算

**每个实例各自刷新并本地缓存**。不同实例在同一时刻可能使用不同价格，operation 的固定版本无法跨实例核对

**一条目失败即整版拒绝**。官方目录中单个条目的格式问题会让整个刷新失败，价格长期停在旧版

**完整性按条目总数而非成功降级条目数计**。大量条目降级失败的目录会被当成完整版本激活

**"同 sha 无变化"检查在完整性检查之前**。已退化的 active 版本会因内容未变而不再告警

## Consequences

Benefits:

- 任何 operation 的金额都能用其固定的 `price_version` 重算；滚动发布与刷新不会造成实例间价格分歧
- 目录损坏、缩水、被污染时保留 last-good 并告警，不会拖垮计费

Costs:

- 每个目录版本存完整压缩内容，DB 占用随版本数增长，需要清理策略（P3 起随新增列再评估）
- 重载时需解压并解析整份目录，大小由 `MAX_CATALOG_BYTES` 限制
- 单条目降级失败使对应模型进入 `price_missing`，需要运维通过覆盖价补价（后续由 `spend_adjustment` 事件补账）
