# ADR 016: config_revision 按作用域分行（global + 每个组织），缓存清空范围不超过单个组织

Status: Accepted

## Context

设计 §14 ADR-026；设计 §8.12（revision 的范围化）、§5.3（按组织分片的快照）、§8.1（Principal 缓存）、§9（`config_revision` 表）。实现位置：`scripts/schema.sql`（`config_revision` 表与 `organizations` 触发器）、`crates/domain/src/scope.rs`（`ConfigScope`）、`crates/ports/src/config.rs`（`RevisionVector`、`ConfigNotification`）、`crates/infra-postgres/src/revision.rs`（`bump`、`read_all`、`ensure_org_scope`）、`crates/app/src/config/{snapshot.rs, reloader.rs}`（局部重载与失效范围）。计划 D14、D37、PF12（P1 计划）。

如果 `config_revision` 是全局单行，所有组织的管理写都会在这一行上串行，也无法让缓存失效只波及受影响的组织：任意一个组织的成员变更都会清空全部认证缓存。多租户网关需要写互不串行、失效有界

## Decision

**每个作用域一行。** `config_revision` 有 `global` 一行（`org_id IS NULL`）加每个组织一行。组织内的写入只锁并递增本组织的行，不同组织的管理写互不串行；影响全局资源的写入递增 `global` 行。`bump` 是 `UPDATE config_revision SET revision = revision + 1, updated_at = now() WHERE org_id IS NOT DISTINCT FROM $1 RETURNING revision`，随后 `SELECT pg_notify('litellm_config', payload)`；0 行为 `UnknownScope`。调用方必须在写实体的同一事务中调用，通知随提交投递，回滚时 revision 与通知一并消失，不以 sequence 或实体的 `max(version)` 代替（删除后再插入时行数与 `max(version)` 都可能不变，revision 仍须前进）

**唯一的作用域类型（D37）。** `ConfigScope { Global, Org(OrgId) }` 只定义一次，位于 `domain::scope`（`domain::credential::validate_scope` 需要它，domain 不能依赖 ports），`ports::config` 以 `pub use` 重导出；凭证作用域直接使用它，不设 `CredentialScope`

**组织行由触发器建立（PF12）。** `schema.sql` 的 `AFTER INSERT ON organizations` 触发器自动写入该组织的 `config_revision` 行；生产路径只需 `INSERT INTO organizations`，并在同事务 bump `Org(id)`，不得另写 `config_revision` 行。`revision::ensure_org_scope` 幂等，只供测试使用

**通知与向量。** payload 为 `{"scope":"global","revision":N}` 或 `{"scope":"org","org_id":"<ulid>","revision":N}`（D14）。`RevisionVector { global, orgs }` 是一次一致读取的全部作用域 revision，序列化为 `{"global": 3, "orgs": {"<ulid>": 2}}`，心跳以它上报已应用的 revision。快照与已应用 revision 一起原子发布，局部重载只替换通知所指的那个组织（条件见 ADR 011 的重载规则），其他组织的 `Arc` 指针保持不变

**失效范围有界。** `Invalidation { generation, scope: All | Orgs(set) }`：组织的连续局部重载只发布 `Orgs({org})`，`Global`、缺号、LISTEN 丢失与全量重载发布 `All`。Principal 缓存项绑定其配置 generation，不能被使用新 generation 的请求复用，防止驱逐期间旧回源结果重新入缓存。任何单个组织的成员变更或 OIDC JIT 开户都不会清空其他组织的认证缓存。60s 一致性校验读整个 revision 向量（行数 = 组织数 + 1，单次索引扫描），任何作用域不一致即全量重载，开销不随组织数增长

## Alternatives Considered

**全局单行 revision**。所有写串行于一行，任何变更都清空全部缓存，租户数增长后成为瓶颈

**每个实体类型一个 revision**。订阅者要监听多个计数器，作用域与失效范围的对应关系不清晰，也无法表达"某个组织的变更"

**用 sequence 或 `max(version)` 当 revision**。sequence 在回滚时不回退，`max(version)` 在删除后再插入时不前进，两者都违背"同一事务内更新、回滚时一并回滚"的约定

**组织行由应用代码创建**。漏掉一次创建就让 `bump` 返回 `UnknownScope`，触发器把这个不变量放在数据库里

**定期校验只读 `global` 行**。组织内的丢通知会被漏掉；读整个向量仍是一次查询

## Consequences

Benefits:

- 不同组织的管理写互不串行，缓存失效范围最多到单个组织
- 丢通知、断线与缺号都由向量比较发现并回退到全量重载，不会跳过某个组织的变更

Costs:

- `config_revision` 的行数随组织数线性增长，每次全量校验读取整个向量（仍是一次索引扫描）
- 影响全局资源的写入仍串行于 `global` 行，并使所有实例全量重载
- 实现者必须记住：写某个组织的实体就 bump 该组织，写全局资源就 bump `Global`，bump 的位置错了不会有编译期提示，只能靠测试（`bump_increments_only_its_scope`、`partial_reload_does_not_skip_other_orgs`）发现
