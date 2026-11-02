# ADR 019: 资源归属为全局 + 组织私有，`(owner_org, name)` 唯一，私有优先解析

Status: Accepted

## Context

设计 §14 ADR-010；设计 §6.1（grants、级联矩阵）、§6.2（RBAC）、§6.3（资源归属、唯一性、解析顺序）、§8.2（模型权限交集）、§9（`model_groups`、`deployments`、`credentials`、`grants`）。实现位置：`scripts/schema.sql`（`owner_org` 列、部分唯一索引、`grants` 与复合外键）、`crates/domain/src/admission/{models.rs, scopes.rs}`（`resolve_model_group`、`AllowedModels`）、`crates/domain/src/authz.rs`、`crates/ports/src/tenancy.rs`（`TenancyRepo` 的 grant 与级联方法）、`crates/infra-postgres/src/{tenancy.rs, snapshot.rs}`、`crates/app/src/admin/{tenancy.rs, cascade.rs}`。P2 计划 D19、D20、D26、D30、PF10、R4、C1、C2、C3、E-T19-6。

旧系统的模型、deployment 与凭证没有租户归属：要么全局可见，要么靠 key/team 的模型列表收窄。多租户网关需要让组织自带私有模型与凭证（BYOK），同时允许平台把全局资源有选择地授权给组织，并且两者可以同名

## Decision

**两种归属。** `ModelGroup`、`Deployment`、`Credential`（以及 P7 的 `McpServer`）带 `owner_org: Option<OrgId>`：`None` 为全局资源，只有 `platform_admin` 可管理；`Some(org)` 为组织私有资源，由该组织的 `org_admin` 管理，只对该组织可见

**唯一性只在存活行中成立（R4）。** `model_groups` 与 `deployments` 有 `deleted_at`（软删除），`(owner_org, name)` 唯一由 `NULLS NOT DISTINCT … WHERE deleted_at IS NULL` 的部分唯一索引保证；快照查询过滤已删除行。全局资源与各组织的私有资源可以同名

**解析顺序（D20）。** 第一个命中即停：① team 的 `model_aliases`（别名 → `model_group_id`）；② 调用方组织私有 exact group 的名字与别名；③ 已授权给调用方的全局 exact group 的名字与别名；④ 组织私有 wildcard；⑤ 已授权全局 wildcard。P2 在 domain `resolve_model_group` 落地 ①–③，④⑤ 在 P3/P10 扩展同一函数。别名指向已删除的 group 时解析为 `None`，不回退到后续步骤（C3，有意为之）。解析结果始终是 `model_group_id`，此后路由、预算与 fallback 只用 id

**模型权限（E-T19-6）。** `allowed_models` 在 DB 中存 model group 名字（`text[]`，空 = 继承上级），解析后为 `AllowedModels { Inherit, Only(BTreeSet<ModelGroupId>) }`：非空但名字全部失效时为空集，即不允许任何模型；交集按解析后的 id 计算

**授权不用多态外键（D19）。** `grants` 每种可授予资源一个可空外键列，`CHECK (num_nonnulls(<资源列>) = 1)`，被授予对象 `org_id`/`team_id`/`project_id` 同理。资源表尚不存在时无法建外键，因此逐阶段增加：P2 只有 `model_group_id`，后续阶段随资源表在同一 `chore(db)` 中增加列并扩展 CHECK

**归属取自 DB 行（PF10）。** `teams` 有 `UNIQUE (id, org_id)`，`api_keys`、`projects`、`memberships`、`service_accounts`、`billing_operations` 以 `(team_id, org_id)` 复合外键引用，账本与 key 的 team 一定属于其 org。用例构造授权 `Target` 一律取自 DB 行，不信任调用方传入的组织；对非平台写入者，缺失或不属于该组织的行一律报 `Forbidden`，不暴露其他租户的 id 是否存在（C1）

**系统组织与 team（D30）。** bootstrap 创建平台组织与 team `platform-system`；每个组织创建时同事务创建 `org-system` team（`is_system = true`，不可删除、不可加成员）。系统组织不可删除（C2）。平台级固定成本（全局 PTU deployment）计入 `platform-system`，组织私有的计入该组织的 `org-system`

**级联与加锁顺序（D26、C2）。** 全局加锁顺序：组织 → team → project → model group → key（父行删除 `FOR UPDATE`，子行写入对父行 `FOR KEY SHARE` 并重查存活，key 按 id 序）。删除组织须先删除其全部 team，随后同事务软删除组织私有 ModelGroup/Deployment 并吊销 grants；删除全局资源有 grant 引用时 409；删除 model group 同时软删除其 deployment。"删除 Deployment" 的判定对象（异步作业、托管资源绑定）在 P4 建立，P2 不提供 deployment 删除用例

## Alternatives Considered

**只有全局资源，组织靠 grants 使用**。组织无法自带凭证（BYOK），平台管理员要代管所有组织的私有凭证

**私有资源名全局唯一**。组织之间互相可见对方的命名，且新组织可能因他人占用名字而无法创建同名模型

**多态 `grants(resource_type, resource_id)`**。数据库无法保证引用完整性，资源删除后会留下悬空授权

**别名指向已删除 group 时继续按后续步骤解析**。管理员删除 group 后，同名的全局 group 会静默接管该 team 的流量，权限与计费归属在无人察觉时改变

## Consequences

Benefits:

- 组织私有与全局资源可以同名而不互相遮蔽；fallback 按 id 引用，私有同名组不会遮蔽全局链中的目标
- 引用完整性与租户一致性由外键与 CHECK 保证，授权 `Target` 不能被调用方伪造

Costs:

- `grants` 的资源列与 CHECK 随阶段增长，每增加一种可授予资源都要改 DDL
- 解析 ④⑤ 与访问组在 P3/P10 才落地，P2 的模型权限只覆盖 exact group
- 实现者写任何父子实体事务都必须遵循同一加锁顺序，违反时只会在并发测试中以死锁暴露
