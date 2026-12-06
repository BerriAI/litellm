//! Lifecycle cascade matrix (plan Task 15; design §6.1, §6.6, D26; reviews M1, C2, F3, C1;
//! Task 15 review F1–F5, S1).

use std::collections::BTreeSet;
use std::time::Duration;

use litellm_app::UlidGen;
use litellm_app::admin::tenancy::Tenancy;
use litellm_app::license::LicenseHandle;
use litellm_domain::authz::Role;
use litellm_domain::ids::{
    ApiKeyId, CredentialId, DeploymentId, EventId, GrantId, MembershipId, ModelGroupId, OrgId,
    SandboxProfileId, ServiceAccountId, TeamId, UserId,
};
use litellm_infra_postgres::ids::{from_uuid, to_uuid};
use litellm_infra_postgres::pools::{PgPools, PoolSizes, PoolsConfig};
use litellm_infra_postgres::snapshot::PgSnapshotSource;
use litellm_infra_postgres::tenancy::PgTenancyRepo;
use litellm_ports::config::{Grantee, SnapshotSource};
use litellm_ports::tenancy::{
    AuditActorKind, AuditEntry, CascadeEffects, CascadeMode, ConflictKind, DeferredEffect,
    NewGrant, NewMembership, NewProject, NewServiceAccount, NewTeam, TenancyError, TenancyRepo,
};
use litellm_test_suite::pg::test_pool_sizes;
use litellm_test_suite::tenant::{fixture_key_hash, fixture_key_prefix};
use litellm_util::secret::SecretValue;
use sqlx::PgPool;
use sqlx::types::Uuid;
use ulid::Ulid;

use super::tenancy::{Harness, harness};
use crate::infra_postgres::billing::activate_embedded_catalog;
use crate::support::bounded;

/// Who owns a test key.
#[derive(Debug, Clone, Copy)]
pub(super) enum Owner {
    User(UserId),
    ServiceAccount(ServiceAccountId),
}

/// Inserts an issued `active` key of `team` (D35 issuance columns).
pub(super) async fn insert_key(pool: &PgPool, org: OrgId, team: TeamId, owner: Owner) -> ApiKeyId {
    let id = Ulid::new();
    let (user, sa) = match owner {
        Owner::User(u) => (Some(to_uuid(u.ulid())), None),
        Owner::ServiceAccount(s) => (None, Some(to_uuid(s.ulid()))),
    };
    sqlx::query!(
        "INSERT INTO api_keys (id, lineage_root_id, org_id, team_id, state, owner_user_id,
                               owner_service_account_id, bound_role, key_hash, key_prefix, issued_at)
         VALUES ($1, $1, $2, $3, 'active', $4, $5, CASE WHEN $5::uuid IS NOT NULL THEN 'member' END,
                 $6, $7, now())",
        to_uuid(id),
        to_uuid(org.ulid()),
        to_uuid(team.ulid()),
        user,
        sa,
        fixture_key_hash(id),
        fixture_key_prefix(id)
    )
    .execute(pool)
    .await
    .unwrap();
    ApiKeyId::new(id)
}

/// Inserts a `pending_claim` successor of `predecessor` for its owner `user`.
async fn insert_pending(
    pool: &PgPool,
    org: OrgId,
    team: TeamId,
    user: UserId,
    predecessor: ApiKeyId,
) -> ApiKeyId {
    let id = Ulid::new();
    sqlx::query!(
        "INSERT INTO api_keys (id, lineage_root_id, org_id, team_id, state, owner_user_id,
                               predecessor_key_id, claim_expires_at)
         VALUES ($1, $5, $2, $3, 'pending_claim', $4, $5, now() + interval '7 days')",
        to_uuid(id),
        to_uuid(org.ulid()),
        to_uuid(team.ulid()),
        to_uuid(user.ulid()),
        to_uuid(predecessor.ulid())
    )
    .execute(pool)
    .await
    .unwrap();
    ApiKeyId::new(id)
}

async fn block_by_admin(pool: &PgPool, key: ApiKeyId) {
    sqlx::query!(
        "UPDATE api_keys SET state = 'blocked', block_reasons = '{admin}' WHERE id = $1",
        to_uuid(key.ulid())
    )
    .execute(pool)
    .await
    .unwrap();
}

async fn start_rotation(pool: &PgPool, key: ApiKeyId) {
    sqlx::query!(
        "UPDATE api_keys SET state = 'rotating', grace_until = now() + interval '1 day'
          WHERE id = $1",
        to_uuid(key.ulid())
    )
    .execute(pool)
    .await
    .unwrap();
}

async fn set_terminal(pool: &PgPool, key: ApiKeyId, state: &str) {
    sqlx::query!(
        "UPDATE api_keys SET state = $2 WHERE id = $1",
        to_uuid(key.ulid()),
        state
    )
    .execute(pool)
    .await
    .unwrap();
}

/// `(state, block_reasons)` of a key.
async fn key_state(pool: &PgPool, key: ApiKeyId) -> (String, Vec<String>) {
    let r = sqlx::query!(
        "SELECT state, block_reasons FROM api_keys WHERE id = $1",
        to_uuid(key.ulid())
    )
    .fetch_one(pool)
    .await
    .unwrap();
    (r.state, r.block_reasons)
}

fn state(name: &str) -> (String, Vec<String>) {
    (name.to_owned(), Vec::new())
}

fn blocked(reasons: &[&str]) -> (String, Vec<String>) {
    (
        "blocked".to_owned(),
        reasons.iter().map(|r| (*r).to_owned()).collect(),
    )
}

/// Whether a row of `table` with `id` has `deleted_at` set (`None` if there is no such row).
async fn deleted(pool: &PgPool, table: &str, id: Ulid) -> Option<bool> {
    let id = to_uuid(id);
    match table {
        "organizations" => sqlx::query_scalar!(
            r#"SELECT deleted_at IS NOT NULL AS "d!" FROM organizations WHERE id = $1"#,
            id
        )
        .fetch_optional(pool)
        .await
        .unwrap(),
        "teams" => sqlx::query_scalar!(
            r#"SELECT deleted_at IS NOT NULL AS "d!" FROM teams WHERE id = $1"#,
            id
        )
        .fetch_optional(pool)
        .await
        .unwrap(),
        "projects" => sqlx::query_scalar!(
            r#"SELECT deleted_at IS NOT NULL AS "d!" FROM projects WHERE id = $1"#,
            id
        )
        .fetch_optional(pool)
        .await
        .unwrap(),
        "model_groups" => sqlx::query_scalar!(
            r#"SELECT deleted_at IS NOT NULL AS "d!" FROM model_groups WHERE id = $1"#,
            id
        )
        .fetch_optional(pool)
        .await
        .unwrap(),
        "deployments" => sqlx::query_scalar!(
            r#"SELECT deleted_at IS NOT NULL AS "d!" FROM deployments WHERE id = $1"#,
            id
        )
        .fetch_optional(pool)
        .await
        .unwrap(),
        other => panic!("no soft-delete probe for `{other}`"),
    }
}

async fn insert_deployment(
    pool: &PgPool,
    group: ModelGroupId,
    owner: Option<OrgId>,
    credential: Option<CredentialId>,
) -> DeploymentId {
    let id = Ulid::new();
    sqlx::query!(
        "INSERT INTO deployments (id, model_group_id, owner_org, provider, endpoint, upstream_model, credential_id)
         VALUES ($1, $2, $3, 'openai', '{\"kind\":\"url\",\"base_url\":\"https://api.openai.com\"}'::jsonb, 'gpt-4o', $4)",
        to_uuid(id),
        to_uuid(group.ulid()),
        owner.map(|o| to_uuid(o.ulid())),
        credential.map(|c| to_uuid(c.ulid()))
    )
    .execute(pool)
    .await
    .unwrap();
    DeploymentId::new(id)
}

async fn insert_credential(pool: &PgPool, owner: Option<OrgId>, name: &str) -> CredentialId {
    let id = Ulid::new();
    sqlx::query!(
        "INSERT INTO credentials (id, owner_org, name, credential_kind, ciphertext, wrapped_dek,
                                  kek_id)
         VALUES ($1, $2, $3, 'api_key', '\\x00'::bytea, '\\x00'::bytea, 'kek-test')",
        to_uuid(id),
        owner.map(|o| to_uuid(o.ulid())),
        name
    )
    .execute(pool)
    .await
    .unwrap();
    CredentialId::new(id)
}

/// Inserts a billing operation of `team` in `state` (terminal states get `terminal_at`, a
/// dispatched one its lease, as the schema requires).
pub(super) async fn insert_op(
    pool: &PgPool,
    catalog: Uuid,
    org: OrgId,
    team: TeamId,
    state: &str,
) -> Uuid {
    let id = to_uuid(Ulid::new());
    sqlx::query!(
        "INSERT INTO billing_operations
           (id, request_id, attempt_index, part_index, slot, role, charge_policy, origin,
            settlement_contract, state, settlement_basis, org_id, team_id, resource_kind,
            resource_id, catalog_version_id, overrides_revision, upper_bound, bound_units,
            period_anchor, event_id, event_at, lease_owner, lease_until, dispatched_at, terminal_at)
         VALUES ($1, gen_random_uuid(), 0, 0, 0, 'primary', 'billable', 'user', 'metered', $2::text,
                 CASE WHEN $2::text = 'settled' THEN 'authoritative' END, $3, $4, 'model_group',
                 gen_random_uuid(), $5, 0, 0, '{}', transaction_timestamp(), gen_random_uuid(),
                 transaction_timestamp(),
                 CASE WHEN $2::text = 'dispatched' THEN gen_random_uuid() END,
                 CASE WHEN $2::text = 'dispatched' THEN now() + interval '1 hour' END,
                 CASE WHEN $2::text = 'dispatched' THEN now() END,
                 CASE WHEN $2::text IN ('settled', 'cancelled') THEN clock_timestamp() END)",
        id,
        state,
        to_uuid(org.ulid()),
        to_uuid(team.ulid()),
        catalog
    )
    .execute(pool)
    .await
    .unwrap();
    id
}

async fn system_team(pool: &PgPool, org: OrgId) -> TeamId {
    let id = sqlx::query_scalar!(
        "SELECT id FROM teams WHERE org_id = $1 AND is_system",
        to_uuid(org.ulid())
    )
    .fetch_one(pool)
    .await
    .unwrap();
    TeamId::new(from_uuid(id))
}

async fn membership(
    h: &Harness,
    user: UserId,
    org: OrgId,
    team: Option<TeamId>,
    role: Role,
) -> MembershipId {
    let m = NewMembership {
        user,
        org,
        team,
        project: None,
        role,
    };
    h.tenancy.add_membership(&h.root, m).await.unwrap()
}

async fn grant(h: &Harness, group: ModelGroupId, grantee: Grantee) -> GrantId {
    let g = NewGrant {
        model_group: group,
        grantee,
    };
    h.tenancy.grant(&h.root, g).await.unwrap()
}

async fn grant_count(pool: &PgPool, id: GrantId) -> i64 {
    sqlx::query_scalar!(
        r#"SELECT count(*) AS "n!" FROM grants WHERE id = $1"#,
        to_uuid(id.ulid())
    )
    .fetch_one(pool)
    .await
    .unwrap()
}

/// The tenancy use cases over their own pools (`admin` connections for concurrent callers),
/// optionally with sessions that give up a lock wait after 300 ms.
async fn own_tenancy(
    h: &Harness,
    admin: u32,
    lock_timeout: bool,
) -> (PgPools, Tenancy<PgTenancyRepo, UlidGen>) {
    let url = h.db.url();
    let sep = if url.contains('?') { '&' } else { '?' };
    let url = if lock_timeout {
        format!("{url}{sep}options=-c%20lock_timeout%3D300ms")
    } else {
        url
    };
    let cfg = PoolsConfig {
        url: SecretValue::new(url),
        read_replica_url: None,
        sizes: PoolSizes {
            admin,
            ..test_pool_sizes()
        },
        acquire_timeout: Duration::from_secs(5),
        analytics_statement_timeout: Duration::from_secs(30),
        admission_statement_timeout: Duration::from_secs(30),
        application_name: "litellm-test-cascade-lock-timeout".to_owned(),
        close_timeout: Duration::from_secs(30),
    };
    let pools = PgPools::connect(&cfg).await.unwrap();
    let tenancy = Tenancy::new(PgTenancyRepo::new(&pools), UlidGen, LicenseHandle::new().0);
    (pools, tenancy)
}

/// Waits until at least `n` sessions of this database wait for a lock.
async fn lock_waiters(pool: &PgPool, n: i64) {
    loop {
        let waiting = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM pg_stat_activity
                WHERE datname = current_database() AND wait_event_type = 'Lock'"#
        )
        .fetch_one(pool)
        .await
        .unwrap();
        if waiting >= n {
            return;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
}

const TEAM_DEFERRED: [DeferredEffect; 3] = [
    DeferredEffect::ResponsesInaccessible,
    DeferredEffect::L2NamespaceRetired,
    DeferredEffect::DekCryptoShred,
];

#[tokio::test]
async fn delete_team_with_active_keys_is_409() {
    bounded(async {
        let h = harness("cascade_team_active_keys").await;
        let org = h.org("acme").await;
        let team = h.team(org, "t").await;
        let user = h.user("u@example.test", None).await;
        let k1 = insert_key(&h.pool, org, team, Owner::User(user)).await;
        let k2 = insert_key(&h.pool, org, team, Owner::User(user)).await;
        let gone = insert_key(&h.pool, org, team, Owner::User(user)).await;
        set_terminal(&h.pool, gone, "revoked").await;
        let revision = h.revision(org).await;

        assert_eq!(
            h.tenancy
                .delete_team(&h.root, team, CascadeMode::Reject)
                .await,
            Err(TenancyError::CascadeConflict {
                kind: ConflictKind::ActiveKeys,
                count: 2
            })
        );
        assert_eq!(deleted(&h.pool, "teams", team.ulid()).await, Some(false));
        assert_eq!(key_state(&h.pool, k1).await, state("active"));
        assert_eq!(key_state(&h.pool, k2).await, state("active"));
        assert_eq!(h.revision(org).await, revision);

        // The system team goes only with its organization.
        let system = system_team(&h.pool, org).await;
        assert!(matches!(
            h.tenancy
                .delete_team(&h.root, system, CascadeMode::Revoke)
                .await,
            Err(TenancyError::Validation(_))
        ));
        assert_eq!(deleted(&h.pool, "teams", system.ulid()).await, Some(false));
    })
    .await;
}

#[tokio::test]
async fn delete_team_with_revoke_cascade() {
    bounded(async {
        let h = harness("cascade_team_revoke").await;
        let org = h.org("acme").await;
        let team = h.team(org, "t").await;
        let user = h.user("u@example.test", None).await;
        let member = membership(&h, user, org, Some(team), Role::Member).await;
        let active = insert_key(&h.pool, org, team, Owner::User(user)).await;
        let admin_blocked = insert_key(&h.pool, org, team, Owner::User(user)).await;
        block_by_admin(&h.pool, admin_blocked).await;
        let rotating = insert_key(&h.pool, org, team, Owner::User(user)).await;
        start_rotation(&h.pool, rotating).await;
        let pending = insert_pending(&h.pool, org, team, user, active).await;
        let sa = h
            .tenancy
            .create_service_account(
                &h.root,
                NewServiceAccount {
                    team,
                    name: "bot".to_owned(),
                    role: Role::Member,
                },
            )
            .await
            .unwrap();
        let sa_key = insert_key(&h.pool, org, team, Owner::ServiceAccount(sa)).await;
        let project = h
            .tenancy
            .create_project(
                &h.root,
                NewProject {
                    team,
                    name: "p".to_owned(),
                },
            )
            .await
            .unwrap();
        let global = h.insert_group(None, "global").await;
        let team_grant = grant(&h, global, Grantee::Team(team)).await;
        let revision = h.revision(org).await;
        let audit = h.audit_rows().await;
        let keys = [active, admin_blocked, rotating, pending, sa_key];
        let mut before = Vec::new();
        for k in keys {
            before.push(key_state(&h.pool, k).await);
        }

        // A concurrent transaction holds one key's row lock; with a 300 ms lock timeout the
        // cascade fails part-way and nothing of it remains.
        let (lt_pools, lt) = own_tenancy(&h, 1, true).await;
        let mut blocker = h.pool.begin().await.unwrap();
        sqlx::query!(
            "SELECT id FROM api_keys WHERE id = $1 FOR UPDATE",
            to_uuid(rotating.ulid())
        )
        .fetch_one(&mut *blocker)
        .await
        .unwrap();
        match lt.delete_team(&h.root, team, CascadeMode::Revoke).await {
            Err(TenancyError::Persistence(msg)) => assert!(msg.contains("lock timeout"), "{msg}"),
            other => panic!("expected the lock timeout to abort the cascade, got {other:?}"),
        }
        blocker.rollback().await.unwrap();
        lt_pools.close().await.unwrap();
        for (k, was) in keys.iter().zip(&before) {
            assert_eq!(&key_state(&h.pool, *k).await, was, "{k} changed");
        }
        let sa_status = sqlx::query_scalar!(
            "SELECT status FROM service_accounts WHERE id = $1",
            to_uuid(sa.ulid())
        )
        .fetch_one(&h.pool)
        .await
        .unwrap();
        assert_eq!(sa_status, "active");
        assert_eq!(deleted(&h.pool, "teams", team.ulid()).await, Some(false));
        assert_eq!(
            deleted(&h.pool, "projects", project.ulid()).await,
            Some(false)
        );
        assert_eq!(grant_count(&h.pool, team_grant).await, 1);
        assert_eq!(h.revision(org).await, revision);
        assert_eq!(h.audit_rows().await, audit);

        let effects = h
            .tenancy
            .delete_team(&h.root, team, CascadeMode::Revoke)
            .await
            .unwrap();
        assert_eq!(
            effects,
            CascadeEffects {
                revoked_keys: 4,
                blocked_keys: 0,
                revoked_pending: 1,
                disabled_service_accounts: 1,
                bumped_orgs: BTreeSet::from([org]),
                deferred: TEAM_DEFERRED.to_vec(),
            }
        );
        for k in keys {
            assert_eq!(key_state(&h.pool, k).await, state("revoked"), "{k}");
        }
        let sa_status = sqlx::query_scalar!(
            "SELECT status FROM service_accounts WHERE id = $1",
            to_uuid(sa.ulid())
        )
        .fetch_one(&h.pool)
        .await
        .unwrap();
        assert_eq!(sa_status, "disabled");
        assert_eq!(deleted(&h.pool, "teams", team.ulid()).await, Some(true));
        assert_eq!(
            deleted(&h.pool, "projects", project.ulid()).await,
            Some(true)
        );
        assert_eq!(grant_count(&h.pool, team_grant).await, 0);
        let memberships = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM memberships WHERE id = $1"#,
            to_uuid(member.ulid())
        )
        .fetch_one(&h.pool)
        .await
        .unwrap();
        assert_eq!(memberships, 0);
        assert_eq!(h.revision(org).await, revision + 1);
        let audit_row = sqlx::query!(
            "SELECT a.action, a.target_id, e.kind FROM audit_log a
               JOIN event_outbox e ON e.event_id = a.id
              WHERE a.action = 'team.delete'"
        )
        .fetch_one(&h.pool)
        .await
        .unwrap();
        assert_eq!(
            (audit_row.target_id, audit_row.kind.as_str()),
            (team.to_string(), "admin_audit")
        );
        // Deleting again finds no live team.
        assert_eq!(
            h.tenancy
                .delete_team(&h.root, team, CascadeMode::Revoke)
                .await,
            Err(TenancyError::NotFound)
        );
    })
    .await;
}

#[tokio::test]
async fn pending_operations_block_team_and_org_deletion() {
    bounded(async {
        let h = harness("cascade_pending_operations").await;
        let catalog = activate_embedded_catalog(&h.db).await;
        let org = h.org("acme").await;
        let team = h.team(org, "t").await;
        let mut open = Vec::new();
        for s in ["reserved", "dispatched", "uncertain"] {
            open.push(insert_op(&h.pool, catalog, org, team, s).await);
        }
        insert_op(&h.pool, catalog, org, team, "settled").await;
        insert_op(&h.pool, catalog, org, team, "cancelled").await;
        let revision = h.revision(org).await;

        for mode in [CascadeMode::Reject, CascadeMode::Revoke] {
            assert_eq!(
                h.tenancy.delete_team(&h.root, team, mode).await,
                Err(TenancyError::CascadeConflict {
                    kind: ConflictKind::PendingOperations,
                    count: 3
                })
            );
        }
        // Pending operations are checked before the remaining teams, across all teams.
        let system = system_team(&h.pool, org).await;
        open.push(insert_op(&h.pool, catalog, org, system, "async_pending").await);
        assert_eq!(
            h.tenancy.delete_org(&h.root, org).await,
            Err(TenancyError::CascadeConflict {
                kind: ConflictKind::PendingOperations,
                count: 4
            })
        );
        assert_eq!(deleted(&h.pool, "teams", team.ulid()).await, Some(false));
        assert_eq!(h.revision(org).await, revision);

        sqlx::query!(
            "UPDATE billing_operations SET state = 'cancelled', terminal_at = clock_timestamp()
              WHERE id = ANY($1)",
            &open
        )
        .execute(&h.pool)
        .await
        .unwrap();
        h.tenancy
            .delete_team(&h.root, team, CascadeMode::Reject)
            .await
            .unwrap();
        h.tenancy.delete_org(&h.root, org).await.unwrap();
        assert_eq!(
            deleted(&h.pool, "organizations", org.ulid()).await,
            Some(true)
        );
    })
    .await;
}

#[tokio::test]
async fn delete_org_requires_no_teams() {
    bounded(async {
        let h = harness("cascade_org_requires_no_teams").await;
        let catalog = activate_embedded_catalog(&h.db).await;
        let org = h.org("acme").await;
        let team = h.team(org, "t").await;
        let private = h.insert_group(Some(org), "private").await;
        let private_dep = insert_deployment(&h.pool, private, Some(org), None).await;
        let global = h.insert_group(None, "global").await;
        let to_org = grant(&h, global, Grantee::Org(org)).await;
        let private_to_team = grant(&h, private, Grantee::Team(team)).await;
        let ledger_op = insert_op(&h.pool, catalog, org, team, "settled").await;
        let system = system_team(&h.pool, org).await;
        let user = h.user("ops@example.test", None).await;
        let system_key = insert_key(&h.pool, org, system, Owner::User(user)).await;

        assert_eq!(
            h.tenancy.delete_org(&h.root, org).await,
            Err(TenancyError::CascadeConflict {
                kind: ConflictKind::Teams,
                count: 1
            })
        );
        assert_eq!(
            deleted(&h.pool, "model_groups", private.ulid()).await,
            Some(false)
        );
        assert_eq!(grant_count(&h.pool, to_org).await, 1);

        h.tenancy
            .delete_team(&h.root, team, CascadeMode::Reject)
            .await
            .unwrap();
        assert_eq!(grant_count(&h.pool, private_to_team).await, 0);
        let revision = h.revision(org).await;
        let effects = h.tenancy.delete_org(&h.root, org).await.unwrap();
        assert!(effects.deferred.contains(&DeferredEffect::DekCryptoShred));
        assert!(
            effects
                .deferred
                .contains(&DeferredEffect::ResponsesInaccessible)
        );
        assert_eq!(effects.revoked_keys, 1);
        assert_eq!(effects.bumped_orgs, BTreeSet::from([org]));
        assert_eq!(key_state(&h.pool, system_key).await, state("revoked"));
        assert_eq!(
            deleted(&h.pool, "organizations", org.ulid()).await,
            Some(true)
        );
        assert_eq!(deleted(&h.pool, "teams", system.ulid()).await, Some(true));
        assert_eq!(
            deleted(&h.pool, "model_groups", private.ulid()).await,
            Some(true)
        );
        assert_eq!(
            deleted(&h.pool, "deployments", private_dep.ulid()).await,
            Some(true)
        );
        assert_eq!(
            deleted(&h.pool, "model_groups", global.ulid()).await,
            Some(false)
        );
        assert_eq!(grant_count(&h.pool, to_org).await, 0);
        assert_eq!(h.revision(org).await, revision + 1);
        // The ledger stays.
        let ops = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM billing_operations WHERE id = $1"#,
            ledger_op
        )
        .fetch_one(&h.pool)
        .await
        .unwrap();
        assert_eq!(ops, 1);
        let audit = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM audit_log WHERE action = 'organization.delete'"#
        )
        .fetch_one(&h.pool)
        .await
        .unwrap();
        assert_eq!(audit, 1);
    })
    .await;
}

#[tokio::test]
async fn org_deletion_soft_deletes_private_resources_and_reloads_snapshot() {
    bounded(async {
        let h = harness("cascade_org_private_resources").await;
        let gone = h.org("gone").await;
        let kept = h.org("kept").await;
        let gone_group = h.insert_group(Some(gone), "private").await;
        let gone_dep = insert_deployment(&h.pool, gone_group, Some(gone), None).await;
        let kept_group = h.insert_group(Some(kept), "private").await;
        let kept_dep = insert_deployment(&h.pool, kept_group, Some(kept), None).await;
        let global = h.insert_group(None, "global").await;
        let global_dep = insert_deployment(&h.pool, global, None, None).await;
        // An organization-owned deployment inside the global group goes with its organization.
        let gone_in_global = insert_deployment(&h.pool, global, Some(gone), None).await;

        let listen = format!("litellm-test-cascade-listen-{}", Ulid::new());
        let source = PgSnapshotSource::new(&h.pools, SecretValue::new(h.db.url()), listen);
        let before = source.load_full().await.unwrap();
        assert!(before.orgs.contains_key(&gone));

        h.tenancy.delete_org(&h.root, gone).await.unwrap();
        assert_eq!(
            deleted(&h.pool, "model_groups", gone_group.ulid()).await,
            Some(true)
        );
        assert_eq!(
            deleted(&h.pool, "deployments", gone_dep.ulid()).await,
            Some(true)
        );
        assert_eq!(
            deleted(&h.pool, "deployments", gone_in_global.ulid()).await,
            Some(true)
        );
        assert_eq!(
            deleted(&h.pool, "model_groups", kept_group.ulid()).await,
            Some(false)
        );
        assert_eq!(
            deleted(&h.pool, "deployments", kept_dep.ulid()).await,
            Some(false)
        );
        assert_eq!(
            deleted(&h.pool, "model_groups", global.ulid()).await,
            Some(false)
        );
        assert_eq!(
            deleted(&h.pool, "deployments", global_dep.ulid()).await,
            Some(false)
        );

        let after = source.load_full().await.unwrap();
        assert!(!after.orgs.contains_key(&gone));
        let kept_cfg = &after.orgs[&kept];
        let groups: Vec<ModelGroupId> = kept_cfg.model_groups.iter().map(|g| g.id).collect();
        assert_eq!(groups, vec![kept_group]);
        let deps: Vec<DeploymentId> = kept_cfg.deployments.iter().map(|d| d.id).collect();
        assert_eq!(deps, vec![kept_dep]);
        let globals: Vec<ModelGroupId> = after.global.model_groups.iter().map(|g| g.id).collect();
        assert_eq!(globals, vec![global]);
        let global_deps: Vec<DeploymentId> =
            after.global.deployments.iter().map(|d| d.id).collect();
        assert_eq!(global_deps, vec![global_dep]);
    })
    .await;
}

#[tokio::test]
async fn remove_member_revokes_their_team_keys() {
    bounded(async {
        let h = harness("cascade_remove_member").await;
        let org = h.org("acme").await;
        let t = h.team(org, "t").await;
        let t2 = h.team(org, "t2").await;
        let user = h.user("u@example.test", None).await;
        let other = h.user("v@example.test", None).await;
        let in_t = membership(&h, user, org, Some(t), Role::Member).await;
        let in_t2 = membership(&h, user, org, Some(t2), Role::Member).await;
        membership(&h, other, org, Some(t), Role::Member).await;
        let k1 = insert_key(&h.pool, org, t, Owner::User(user)).await;
        let k2 = insert_key(&h.pool, org, t, Owner::User(user)).await;
        block_by_admin(&h.pool, k2).await;
        let k3 = insert_key(&h.pool, org, t2, Owner::User(user)).await;
        let theirs = insert_key(&h.pool, org, t, Owner::User(other)).await;
        let revision = h.revision(org).await;

        let effects = h.tenancy.remove_member(&h.root, in_t).await.unwrap();
        assert_eq!(
            effects,
            CascadeEffects {
                revoked_keys: 2,
                bumped_orgs: BTreeSet::from([org]),
                ..CascadeEffects::default()
            }
        );
        assert_eq!(key_state(&h.pool, k1).await, state("revoked"));
        assert_eq!(key_state(&h.pool, k2).await, state("revoked"));
        assert_eq!(key_state(&h.pool, k3).await, state("active"));
        assert_eq!(key_state(&h.pool, theirs).await, state("active"));
        let left: Vec<Uuid> = sqlx::query_scalar!(
            "SELECT id FROM memberships WHERE user_id = $1",
            to_uuid(user.ulid())
        )
        .fetch_all(&h.pool)
        .await
        .unwrap();
        assert_eq!(left, vec![to_uuid(in_t2.ulid())]);
        assert_eq!(h.revision(org).await, revision + 1);
        assert_eq!(
            h.tenancy.remove_member(&h.root, in_t).await,
            Err(TenancyError::NotFound)
        );
    })
    .await;
}

#[tokio::test]
async fn disable_user_blocks_keys_and_revokes_pending() {
    bounded(async {
        let h = harness("cascade_disable_user").await;
        let a = h.org("a").await;
        let b = h.org("b").await;
        let c = h.org("c").await;
        let ta = h.team(a, "ta").await;
        let tb = h.team(b, "tb").await;
        let user = h.user("u@example.test", None).await;
        let other = h.user("v@example.test", None).await;
        membership(&h, user, a, Some(ta), Role::Member).await;
        let active = insert_key(&h.pool, a, ta, Owner::User(user)).await;
        let admin_blocked = insert_key(&h.pool, a, ta, Owner::User(user)).await;
        block_by_admin(&h.pool, admin_blocked).await;
        let rotating = insert_key(&h.pool, a, ta, Owner::User(user)).await;
        start_rotation(&h.pool, rotating).await;
        let pending = insert_pending(&h.pool, a, ta, user, active).await;
        let expired = insert_key(&h.pool, a, ta, Owner::User(user)).await;
        set_terminal(&h.pool, expired, "expired").await;
        // A key in an organization where the user holds no membership.
        let in_b = insert_key(&h.pool, b, tb, Owner::User(user)).await;
        let theirs = insert_key(&h.pool, a, ta, Owner::User(other)).await;
        let (rev_a, rev_b, rev_c) = (
            h.revision(a).await,
            h.revision(b).await,
            h.revision(c).await,
        );
        let epoch = sqlx::query_scalar!(
            "SELECT session_epoch FROM users WHERE id = $1",
            to_uuid(user.ulid())
        )
        .fetch_one(&h.pool)
        .await
        .unwrap();

        let effects = h.tenancy.disable_user(&h.root, user).await.unwrap();
        assert_eq!(
            effects,
            CascadeEffects {
                revoked_keys: 1,
                blocked_keys: 3,
                revoked_pending: 1,
                disabled_service_accounts: 0,
                bumped_orgs: BTreeSet::from([a, b]),
                deferred: vec![DeferredEffect::OauthGrantsRevoked],
            }
        );
        assert_eq!(
            key_state(&h.pool, active).await,
            blocked(&["owner_disabled"])
        );
        assert_eq!(
            key_state(&h.pool, admin_blocked).await,
            blocked(&["admin", "owner_disabled"])
        );
        assert_eq!(key_state(&h.pool, rotating).await, state("revoked"));
        assert_eq!(key_state(&h.pool, pending).await, state("revoked"));
        assert_eq!(key_state(&h.pool, expired).await, state("expired"));
        assert_eq!(key_state(&h.pool, in_b).await, blocked(&["owner_disabled"]));
        assert_eq!(key_state(&h.pool, theirs).await, state("active"));
        let row = sqlx::query!(
            "SELECT status, session_epoch FROM users WHERE id = $1",
            to_uuid(user.ulid())
        )
        .fetch_one(&h.pool)
        .await
        .unwrap();
        assert_eq!(
            (row.status.as_str(), row.session_epoch),
            ("disabled", epoch + 1)
        );
        assert_eq!(h.revision(a).await, rev_a + 1);
        assert_eq!(h.revision(b).await, rev_b + 1);
        assert_eq!(h.revision(c).await, rev_c);
    })
    .await;
}

#[tokio::test]
async fn global_resource_with_grant_is_409() {
    bounded(async {
        let h = harness("cascade_global_group_grant").await;
        let org = h.org("acme").await;
        let other = h.org("other").await;
        let team = h.team(org, "t").await;
        let global = h.insert_group(None, "global").await;
        let global_dep = insert_deployment(&h.pool, global, None, None).await;
        let to_org = grant(&h, global, Grantee::Org(org)).await;

        assert_eq!(
            h.tenancy.delete_model_group(&h.root, global).await,
            Err(TenancyError::CascadeConflict {
                kind: ConflictKind::Grants,
                count: 1
            })
        );
        assert_eq!(
            deleted(&h.pool, "model_groups", global.ulid()).await,
            Some(false)
        );
        h.tenancy.revoke_grant(&h.root, to_org).await.unwrap();
        h.tenancy.delete_model_group(&h.root, global).await.unwrap();
        assert_eq!(
            deleted(&h.pool, "model_groups", global.ulid()).await,
            Some(true)
        );
        assert_eq!(
            deleted(&h.pool, "deployments", global_dep.ulid()).await,
            Some(true)
        );

        // A private group's grants go with it; only its organization's admins may delete it.
        let private = h.insert_group(Some(org), "private").await;
        let private_dep = insert_deployment(&h.pool, private, Some(org), None).await;
        let to_team = grant(&h, private, Grantee::Team(team)).await;
        let admin = h.user("admin@example.test", None).await;
        let admin = h.member(admin, org, None, Role::OrgAdmin).await;
        let stranger = h.user("stranger@example.test", None).await;
        let stranger = h.member(stranger, other, None, Role::OrgAdmin).await;
        assert_eq!(
            h.tenancy.delete_model_group(&stranger, private).await,
            Err(TenancyError::Forbidden)
        );
        let global2 = h.insert_group(None, "global2").await;
        assert_eq!(
            h.tenancy.delete_model_group(&admin, global2).await,
            Err(TenancyError::Forbidden)
        );
        let revision = h.revision(org).await;
        let effects = h.tenancy.delete_model_group(&admin, private).await.unwrap();
        assert_eq!(effects.bumped_orgs, BTreeSet::from([org]));
        assert_eq!(grant_count(&h.pool, to_team).await, 0);
        assert_eq!(
            deleted(&h.pool, "model_groups", private.ulid()).await,
            Some(true)
        );
        assert_eq!(
            deleted(&h.pool, "deployments", private_dep.ulid()).await,
            Some(true)
        );
        assert_eq!(h.revision(org).await, revision + 1);
    })
    .await;
}

#[tokio::test]
async fn model_group_grant_paths_ignore_mcp_grants() {
    bounded(async {
        let h = harness("cascade_mcp_grants").await;
        let org = h.org("acme").await;
        let user = h.user("ops@example.test", None).await;
        let group = h.insert_group(None, "global").await;
        let server = Ulid::new();
        sqlx::query!(
            "INSERT INTO mcp_servers (id, name, transport, url, auth)
             VALUES ($1, 'files', 'http', 'https://mcp.example.test/mcp', '{}')",
            to_uuid(server)
        )
        .execute(&h.pool)
        .await
        .unwrap();
        let mcp_grant = Ulid::new();
        sqlx::query!(
            "INSERT INTO grants (id, mcp_server_id, org_id, created_by_user_id) VALUES ($1, $2, $3, $4)",
            to_uuid(mcp_grant),
            to_uuid(server),
            to_uuid(org.ulid()),
            to_uuid(user.ulid())
        )
        .execute(&h.pool)
        .await
        .unwrap();
        let mcp_grant = GrantId::new(mcp_grant);

        assert_eq!(
            h.tenancy.revoke_grant(&h.root, mcp_grant).await,
            Err(TenancyError::NotFound)
        );
        assert_eq!(grant_count(&h.pool, mcp_grant).await, 1);

        h.tenancy.delete_model_group(&h.root, group).await.unwrap();
        assert_eq!(grant_count(&h.pool, mcp_grant).await, 1);
    })
    .await;
}

#[tokio::test]
async fn credential_referenced_by_deployment_is_409() {
    bounded(async {
        let h = harness("cascade_credential_in_use").await;
        let org = h.org("acme").await;
        let other = h.org("other").await;
        let used = insert_credential(&h.pool, Some(org), "used").await;
        let unused = insert_credential(&h.pool, Some(org), "unused").await;
        let group = h.insert_group(Some(org), "g").await;
        insert_deployment(&h.pool, group, Some(org), Some(used)).await;

        assert_eq!(
            h.tenancy.delete_credential(&h.root, used).await,
            Err(TenancyError::CascadeConflict {
                kind: ConflictKind::Deployments,
                count: 1
            })
        );
        let stranger = h.user("stranger@example.test", None).await;
        let stranger = h.member(stranger, other, None, Role::OrgAdmin).await;
        assert_eq!(
            h.tenancy.delete_credential(&stranger, unused).await,
            Err(TenancyError::Forbidden)
        );
        assert_eq!(
            h.tenancy
                .delete_credential(&stranger, CredentialId::new(Ulid::new()))
                .await,
            Err(TenancyError::Forbidden)
        );
        let admin = h.user("admin@example.test", None).await;
        let admin = h.member(admin, org, None, Role::OrgAdmin).await;
        let revision = h.revision(org).await;
        let effects = h.tenancy.delete_credential(&admin, unused).await.unwrap();
        assert_eq!(effects.bumped_orgs, BTreeSet::from([org]));
        let left: Vec<Uuid> = sqlx::query_scalar!("SELECT id FROM credentials ORDER BY id")
            .fetch_all(&h.pool)
            .await
            .unwrap();
        assert_eq!(left, vec![to_uuid(used.ulid())]);
        assert_eq!(h.revision(org).await, revision + 1);
    })
    .await;
}

/// Review C2: the cascade locks its parent row first and child inserts take `FOR KEY SHARE` on
/// their parent, so a child insert racing a cascade either lands before it (and is cascaded)
/// or fails after it; no child is left on a deleted parent.
#[tokio::test]
async fn no_child_is_left_attached_to_a_deleted_parent() {
    bounded(async {
        let h = harness("cascade_child_insert_race").await;
        let org = h.org("acme").await;
        let team = h.team(org, "t").await;
        let user = h.user("u@example.test", None).await;
        let key = insert_key(&h.pool, org, team, Owner::User(user)).await;
        // The racing inserts run on their own connections (the harness admin pool has one).
        let (children_pools, children) = own_tenancy(&h, 2, false).await;

        // Hold the cascade between its parent lock and its key scan, start the child inserts,
        // then let the cascade finish.
        let mut blocker = h.pool.begin().await.unwrap();
        sqlx::query!(
            "SELECT id FROM api_keys WHERE id = $1 FOR UPDATE",
            to_uuid(key.ulid())
        )
        .fetch_one(&mut *blocker)
        .await
        .unwrap();
        let delete = h.tenancy.delete_team(&h.root, team, CascadeMode::Revoke);
        let project = async {
            lock_waiters(&h.pool, 1).await;
            let p = NewProject {
                team,
                name: "late".to_owned(),
            };
            children.create_project(&h.root, p).await
        };
        let sa = async {
            lock_waiters(&h.pool, 2).await;
            let s = NewServiceAccount {
                team,
                name: "late-bot".to_owned(),
                role: Role::Member,
            };
            children.create_service_account(&h.root, s).await
        };
        let release = async {
            lock_waiters(&h.pool, 3).await;
            blocker.commit().await.unwrap();
        };
        let (deleted_team, project, sa, ()) = tokio::join!(delete, project, sa, release);
        deleted_team.unwrap();
        assert_eq!(project, Err(TenancyError::NotFound));
        assert_eq!(sa, Err(TenancyError::NotFound));
        let live_children = sqlx::query_scalar!(
            r#"SELECT (SELECT count(*) FROM projects WHERE team_id = $1 AND deleted_at IS NULL)
                    + (SELECT count(*) FROM service_accounts WHERE team_id = $1 AND status = 'active')
                    AS "n!""#,
            to_uuid(team.ulid())
        )
        .fetch_one(&h.pool)
        .await
        .unwrap();
        assert_eq!(live_children, 0);

        // The same for a team created while its organization is being deleted.
        let system = system_team(&h.pool, org).await;
        let system_key = insert_key(&h.pool, org, system, Owner::User(user)).await;
        let mut blocker = h.pool.begin().await.unwrap();
        sqlx::query!(
            "SELECT id FROM api_keys WHERE id = $1 FOR UPDATE",
            to_uuid(system_key.ulid())
        )
        .fetch_one(&mut *blocker)
        .await
        .unwrap();
        let delete = h.tenancy.delete_org(&h.root, org);
        let late_team = async {
            lock_waiters(&h.pool, 1).await;
            let t = NewTeam {
                org,
                name: "late".to_owned(),
                limit_policy: None,
                allowed_models: None,
            };
            children.create_team(&h.root, t).await
        };
        let release = async {
            lock_waiters(&h.pool, 2).await;
            blocker.commit().await.unwrap();
        };
        let (deleted_org, late_team, ()) = tokio::join!(delete, late_team, release);
        deleted_org.unwrap();
        assert_eq!(late_team, Err(TenancyError::NotFound));
        let live_teams = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM teams WHERE org_id = $1 AND deleted_at IS NULL"#,
            to_uuid(org.ulid())
        )
        .fetch_one(&h.pool)
        .await
        .unwrap();
        assert_eq!(live_teams, 0);
        children_pools.close().await.unwrap();
    })
    .await;
}

/// Review F3: a cascade deletes the grants of the grantees and groups it deletes, so revoking
/// such a grant is never needed.
#[tokio::test]
async fn cascades_take_the_grants_of_deleted_grantees_along() {
    bounded(async {
        let h = harness("cascade_grants_of_deleted").await;
        let org = h.org("acme").await;
        let team = h.team(org, "t").await;
        let project = h
            .tenancy
            .create_project(
                &h.root,
                NewProject {
                    team,
                    name: "p".to_owned(),
                },
            )
            .await
            .unwrap();
        let global = h.insert_group(None, "global").await;
        let to_team = grant(&h, global, Grantee::Team(team)).await;
        let to_project = grant(&h, global, Grantee::Project(project)).await;
        let to_org = grant(&h, global, Grantee::Org(org)).await;

        h.tenancy
            .delete_team(&h.root, team, CascadeMode::Reject)
            .await
            .unwrap();
        assert_eq!(grant_count(&h.pool, to_team).await, 0);
        assert_eq!(grant_count(&h.pool, to_project).await, 0);
        assert_eq!(grant_count(&h.pool, to_org).await, 1);
        assert_eq!(
            h.tenancy.revoke_grant(&h.root, to_team).await,
            Err(TenancyError::NotFound)
        );
    })
    .await;
}

/// Authorize first (ruling C1): every cascade authorizes against the DB-loaded target; a
/// foreign or missing id is `Forbidden` to anyone but a platform writer, and user-level writes
/// need `may_manage_member` in every organization of the user.
#[tokio::test]
async fn cascades_authorize_before_revealing_anything() {
    bounded(async {
        let h = harness("cascade_authorize_first").await;
        let a = h.org("a").await;
        let b = h.org("b").await;
        let ta = h.team(a, "ta").await;
        let tb = h.team(b, "tb").await;
        let admin_a = h.user("admin-a@example.test", None).await;
        let admin_a = h.member(admin_a, a, None, Role::OrgAdmin).await;
        let rev_b = h.revision(b).await;

        assert_eq!(
            h.tenancy
                .delete_team(&admin_a, tb, CascadeMode::Revoke)
                .await,
            Err(TenancyError::Forbidden)
        );
        assert_eq!(
            h.tenancy
                .delete_team(&admin_a, TeamId::new(Ulid::new()), CascadeMode::Revoke)
                .await,
            Err(TenancyError::Forbidden)
        );
        assert_eq!(
            h.tenancy
                .delete_team(&h.root, TeamId::new(Ulid::new()), CascadeMode::Revoke)
                .await,
            Err(TenancyError::NotFound)
        );
        assert_eq!(
            h.tenancy.delete_org(&admin_a, a).await,
            Err(TenancyError::Forbidden)
        );
        assert_eq!(
            h.tenancy.delete_org(&admin_a, b).await,
            Err(TenancyError::Forbidden)
        );
        let foreign_member = h.user("b-member@example.test", None).await;
        let foreign = membership(&h, foreign_member, b, Some(tb), Role::Member).await;
        assert_eq!(
            h.tenancy.remove_member(&admin_a, foreign).await,
            Err(TenancyError::Forbidden)
        );
        assert_eq!(
            h.tenancy
                .remove_member(&admin_a, MembershipId::new(Ulid::new()))
                .await,
            Err(TenancyError::Forbidden)
        );

        // A team admin cannot remove the organization admin's team membership.
        let lead = h.user("lead@example.test", None).await;
        let lead = h.member(lead, a, Some(ta), Role::TeamAdmin).await;
        let boss = h.user("boss@example.test", None).await;
        membership(&h, boss, a, None, Role::OrgAdmin).await;
        let boss_in_ta = membership(&h, boss, a, Some(ta), Role::Member).await;
        assert_eq!(
            h.tenancy.remove_member(&lead, boss_in_ta).await,
            Err(TenancyError::RoleAboveActor)
        );
        let plain = h.user("plain@example.test", None).await;
        let plain_in_ta = membership(&h, plain, a, Some(ta), Role::Member).await;
        h.tenancy.remove_member(&lead, plain_in_ta).await.unwrap();

        // Disabling a user needs every organization of the user.
        let both = h.user("both@example.test", None).await;
        membership(&h, both, a, Some(ta), Role::Member).await;
        membership(&h, both, b, Some(tb), Role::Member).await;
        assert_eq!(
            h.tenancy.disable_user(&admin_a, both).await,
            Err(TenancyError::Forbidden)
        );
        let platform = h.user("ops@example.test", Some(Role::PlatformAdmin)).await;
        membership(&h, platform, a, Some(ta), Role::Member).await;
        assert_eq!(
            h.tenancy.disable_user(&admin_a, platform).await,
            Err(TenancyError::RoleAboveActor)
        );
        let loner = h.user("loner@example.test", None).await;
        assert_eq!(
            h.tenancy.disable_user(&admin_a, loner).await,
            Err(TenancyError::Forbidden)
        );
        assert_eq!(
            h.tenancy
                .disable_user(&admin_a, UserId::new(Ulid::new()))
                .await,
            Err(TenancyError::Forbidden)
        );
        assert_eq!(
            h.tenancy
                .disable_user(&h.root, UserId::new(Ulid::new()))
                .await,
            Err(TenancyError::NotFound)
        );
        let only_a = h.user("only-a@example.test", None).await;
        membership(&h, only_a, a, Some(ta), Role::Member).await;
        h.tenancy.disable_user(&admin_a, only_a).await.unwrap();
        // A team admin has no `users:write`.
        let only_a2 = h.user("only-a2@example.test", None).await;
        membership(&h, only_a2, a, Some(ta), Role::Member).await;
        assert_eq!(
            h.tenancy.disable_user(&lead, only_a2).await,
            Err(TenancyError::Forbidden)
        );
        assert_eq!(
            h.revision(b).await,
            rev_b + 2,
            "only the two memberships added in b"
        );
        let statuses: Vec<String> = sqlx::query_scalar!(
            "SELECT status FROM users WHERE id = ANY($1) ORDER BY id",
            &[to_uuid(both.ulid()), to_uuid(platform.ulid())]
        )
        .fetch_all(&h.pool)
        .await
        .unwrap();
        assert_eq!(statuses, vec!["active".to_owned(), "active".to_owned()]);
    })
    .await;
}

/// Review F1: the system organization is never deleted.
#[tokio::test]
async fn delete_org_refuses_the_system_org() {
    bounded(async {
        let h = harness("cascade_system_org").await;
        let id = Ulid::new();
        sqlx::query!(
            "INSERT INTO organizations (id, name, is_system) VALUES ($1, 'platform-system', true)",
            to_uuid(id)
        )
        .execute(&h.pool)
        .await
        .unwrap();
        let org = OrgId::new(id);
        let revision = h.revision(org).await;
        assert!(matches!(
            h.tenancy.delete_org(&h.root, org).await,
            Err(TenancyError::Validation(_))
        ));
        assert_eq!(deleted(&h.pool, "organizations", id).await, Some(false));
        assert_eq!(h.revision(org).await, revision);
    })
    .await;
}

/// Ruling S1: removing any membership revokes the user's live keys in its scope (an
/// organization membership: the whole organization) unless another of the user's memberships
/// still covers the key.
#[tokio::test]
async fn removing_a_membership_revokes_keys_no_other_membership_covers() {
    bounded(async {
        let h = harness("cascade_remove_member_scope").await;
        let org = h.org("acme").await;
        let other_org = h.org("other").await;
        let t1 = h.team(org, "t1").await;
        let t2 = h.team(org, "t2").await;
        let elsewhere = h.team(other_org, "x").await;
        let user = h.user("u@example.test", None).await;
        let org_admin = membership(&h, user, org, None, Role::OrgAdmin).await;
        let in_t1 = membership(&h, user, org, Some(t1), Role::Member).await;
        membership(&h, user, other_org, Some(elsewhere), Role::Member).await;
        let k1 = insert_key(&h.pool, org, t1, Owner::User(user)).await;
        let k2 = insert_key(&h.pool, org, t2, Owner::User(user)).await;
        let kx = insert_key(&h.pool, other_org, elsewhere, Owner::User(user)).await;

        // The team membership is still covered by the organization membership.
        let effects = h.tenancy.remove_member(&h.root, in_t1).await.unwrap();
        assert_eq!(effects.revoked_keys, 0);
        assert_eq!(key_state(&h.pool, k1).await, state("active"));

        // Re-add it; removing the organization membership now revokes only what it alone
        // covered (t2), not the t1 key covered by the team membership or the other org's key.
        membership(&h, user, org, Some(t1), Role::Member).await;
        let effects = h.tenancy.remove_member(&h.root, org_admin).await.unwrap();
        assert_eq!(
            effects,
            CascadeEffects {
                revoked_keys: 1,
                bumped_orgs: BTreeSet::from([org]),
                ..CascadeEffects::default()
            }
        );
        assert_eq!(key_state(&h.pool, k1).await, state("active"));
        assert_eq!(key_state(&h.pool, k2).await, state("revoked"));
        assert_eq!(key_state(&h.pool, kx).await, state("active"));
    })
    .await;
}

/// Review F2: `remove_member` locks its team before the membership and keys (the cascades'
/// order), so racing a team cascade it waits and then finds the team gone; no deadlock.
#[tokio::test]
async fn remove_member_racing_a_team_cascade_never_deadlocks() {
    bounded(async {
        let h = harness("cascade_remove_member_race").await;
        let org = h.org("acme").await;
        let team = h.team(org, "t").await;
        let user = h.user("u@example.test", None).await;
        let other = h.user("v@example.test", None).await;
        let member = membership(&h, user, org, Some(team), Role::Member).await;
        insert_key(&h.pool, org, team, Owner::User(user)).await;
        // A later millisecond gives a larger id: the cascade locks the member's key first and
        // then waits on this one.
        tokio::time::sleep(Duration::from_millis(3)).await;
        let held = insert_key(&h.pool, org, team, Owner::User(other)).await;
        let (children_pools, children) = own_tenancy(&h, 1, false).await;

        let mut blocker = h.pool.begin().await.unwrap();
        sqlx::query!(
            "SELECT id FROM api_keys WHERE id = $1 FOR UPDATE",
            to_uuid(held.ulid())
        )
        .fetch_one(&mut *blocker)
        .await
        .unwrap();
        let delete = h.tenancy.delete_team(&h.root, team, CascadeMode::Revoke);
        let remove = async {
            lock_waiters(&h.pool, 1).await;
            children.remove_member(&h.root, member).await
        };
        let release = async {
            lock_waiters(&h.pool, 2).await;
            blocker.commit().await.unwrap();
        };
        let (deleted_team, removed, ()) = tokio::join!(delete, remove, release);
        assert_eq!(deleted_team.map(|e| e.revoked_keys), Ok(2));
        assert_eq!(removed, Err(TenancyError::NotFound));
        children_pools.close().await.unwrap();
    })
    .await;
}

/// Review F3: a grant locks its grantee before its model group (organization → team → group,
/// the cascades' order), so racing an organization cascade it waits and then finds the
/// organization gone; no deadlock.
#[tokio::test]
async fn grant_racing_an_org_cascade_never_deadlocks() {
    bounded(async {
        let h = harness("cascade_grant_race").await;
        let org = h.org("acme").await;
        let private = h.insert_group(Some(org), "private").await;
        let system = system_team(&h.pool, org).await;
        let user = h.user("ops@example.test", None).await;
        let held = insert_key(&h.pool, org, system, Owner::User(user)).await;
        let (children_pools, children) = own_tenancy(&h, 1, false).await;

        let mut blocker = h.pool.begin().await.unwrap();
        sqlx::query!(
            "SELECT id FROM api_keys WHERE id = $1 FOR UPDATE",
            to_uuid(held.ulid())
        )
        .fetch_one(&mut *blocker)
        .await
        .unwrap();
        let delete = h.tenancy.delete_org(&h.root, org);
        let granted = async {
            lock_waiters(&h.pool, 1).await;
            let g = NewGrant {
                model_group: private,
                grantee: Grantee::Org(org),
            };
            children.grant(&h.root, g).await
        };
        let release = async {
            lock_waiters(&h.pool, 2).await;
            blocker.commit().await.unwrap();
        };
        let (deleted_org, granted, ()) = tokio::join!(delete, granted, release);
        deleted_org.unwrap();
        assert_eq!(granted, Err(TenancyError::NotFound));
        assert_eq!(
            deleted(&h.pool, "model_groups", private.ulid()).await,
            Some(true)
        );
        children_pools.close().await.unwrap();
    })
    .await;
}

/// Review F4: the repository refuses when the user's organizations changed after the use case
/// authorized against them.
#[tokio::test]
async fn disable_user_refuses_a_stale_authorized_org_set() {
    bounded(async {
        let h = harness("cascade_disable_stale_orgs").await;
        let a = h.org("a").await;
        let b = h.org("b").await;
        let ta = h.team(a, "ta").await;
        let tb = h.team(b, "tb").await;
        let user = h.user("u@example.test", None).await;
        membership(&h, user, a, Some(ta), Role::Member).await;
        let authorized = BTreeSet::from([a]);
        // A membership in b appears after authorization.
        membership(&h, user, b, Some(tb), Role::Member).await;
        let (rev_a, rev_b) = (h.revision(a).await, h.revision(b).await);

        let repo = PgTenancyRepo::new(&h.pools);
        let audit = AuditEntry {
            id: EventId::new(Ulid::new()),
            actor_kind: AuditActorKind::User,
            actor_id: h.root.audit_id.clone(),
        };
        assert_eq!(
            repo.disable_user(&audit, user, Some(&authorized), None)
                .await,
            Err(TenancyError::Forbidden)
        );
        let status = sqlx::query_scalar!(
            "SELECT status FROM users WHERE id = $1",
            to_uuid(user.ulid())
        )
        .fetch_one(&h.pool)
        .await
        .unwrap();
        assert_eq!(status, "active");
        assert_eq!((h.revision(a).await, h.revision(b).await), (rev_a, rev_b));
        let current = BTreeSet::from([a, b]);
        assert!(
            repo.disable_user(&audit, user, Some(&current), None)
                .await
                .unwrap()
                .is_some()
        );
    })
    .await;
}

/// Review F5: disabling an already-disabled user changes nothing.
#[tokio::test]
async fn disabling_a_disabled_user_is_a_no_op() {
    bounded(async {
        let h = harness("cascade_disable_twice").await;
        let org = h.org("acme").await;
        let team = h.team(org, "t").await;
        let user = h.user("u@example.test", None).await;
        membership(&h, user, org, Some(team), Role::Member).await;
        let key = insert_key(&h.pool, org, team, Owner::User(user)).await;
        h.tenancy.disable_user(&h.root, user).await.unwrap();
        let epoch = sqlx::query_scalar!(
            "SELECT session_epoch FROM users WHERE id = $1",
            to_uuid(user.ulid())
        )
        .fetch_one(&h.pool)
        .await
        .unwrap();
        let (revision, audit) = (h.revision(org).await, h.audit_rows().await);

        assert_eq!(
            h.tenancy.disable_user(&h.root, user).await,
            Ok(CascadeEffects::default())
        );
        let again = sqlx::query_scalar!(
            "SELECT session_epoch FROM users WHERE id = $1",
            to_uuid(user.ulid())
        )
        .fetch_one(&h.pool)
        .await
        .unwrap();
        assert_eq!(again, epoch);
        assert_eq!(h.revision(org).await, revision);
        assert_eq!(h.audit_rows().await, audit);
        assert_eq!(key_state(&h.pool, key).await, blocked(&["owner_disabled"]));
    })
    .await;
}

async fn mcp_server(pool: &PgPool, name: &str) -> Uuid {
    let id = to_uuid(Ulid::new());
    sqlx::query!(
        "INSERT INTO mcp_servers (id, name, transport, url, auth)
         VALUES ($1, $2, 'http', 'https://mcp.example.test/rpc', '{\"kind\":\"none\"}'::jsonb)",
        id,
        name
    )
    .execute(pool)
    .await
    .unwrap();
    id
}

async fn identity_provider(pool: &PgPool, name: &str) -> Uuid {
    let id = to_uuid(Ulid::new());
    sqlx::query!(
        "INSERT INTO identity_providers (id, name, kind, config, max_role)
         VALUES ($1, $2, 'oidc', '{}'::jsonb, 'member')",
        id,
        name
    )
    .execute(pool)
    .await
    .unwrap();
    id
}

async fn seed_mcp_state(pool: &PgPool, user: UserId, org: OrgId, server: Uuid, idp: Uuid) {
    let (user, org) = (to_uuid(user.ulid()), to_uuid(org.ulid()));
    sqlx::query!(
        "INSERT INTO mcp_user_variables (id, user_id, org_id, server_id, ciphertext, dek_wrapped)
         VALUES ($1, $2, $3, $4, '\\x00'::bytea, '\\x00'::bytea)",
        to_uuid(Ulid::new()),
        user,
        org,
        server
    )
    .execute(pool)
    .await
    .unwrap();
    sqlx::query!(
        "INSERT INTO mcp_sso_assertions (id, user_id, org_id, idp_id, ciphertext, dek_wrapped, expires_at)
         VALUES ($1, $2, $3, $4, '\\x00'::bytea, '\\x00'::bytea, now() + interval '1 hour')",
        to_uuid(Ulid::new()),
        user,
        org,
        idp
    )
    .execute(pool)
    .await
    .unwrap();
    sqlx::query!(
        "INSERT INTO mcp_user_credentials (id, user_id, org_id, server_id, kind, ciphertext, dek_wrapped)
         VALUES ($1, $2, $3, $4, 'api_key', '\\x00'::bytea, '\\x00'::bytea)",
        to_uuid(Ulid::new()),
        user,
        org,
        server
    )
    .execute(pool)
    .await
    .unwrap();
}

/// How many variables, assertions and credentials the organization holds.
async fn org_mcp_state(pool: &PgPool, org: OrgId) -> (i64, i64, i64) {
    let row = sqlx::query!(
        r#"SELECT (SELECT count(*) FROM mcp_user_variables WHERE org_id = $1) AS "variables!",
                  (SELECT count(*) FROM mcp_sso_assertions WHERE org_id = $1) AS "assertions!",
                  (SELECT count(*) FROM mcp_user_credentials WHERE org_id = $1) AS "credentials!""#,
        to_uuid(org.ulid())
    )
    .fetch_one(pool)
    .await
    .unwrap();
    (row.variables, row.assertions, row.credentials)
}

/// How many variables, assertions and credentials the user holds, in every organization.
async fn user_mcp_state(pool: &PgPool, user: UserId) -> (i64, i64, i64) {
    let row = sqlx::query!(
        r#"SELECT (SELECT count(*) FROM mcp_user_variables WHERE user_id = $1) AS "variables!",
                  (SELECT count(*) FROM mcp_sso_assertions WHERE user_id = $1) AS "assertions!",
                  (SELECT count(*) FROM mcp_user_credentials WHERE user_id = $1) AS "credentials!""#,
        to_uuid(user.ulid())
    )
    .fetch_one(pool)
    .await
    .unwrap();
    (row.variables, row.assertions, row.credentials)
}

#[tokio::test]
async fn deleting_an_organization_purges_its_users_mcp_state_and_only_its_own() {
    bounded(async {
        let h = harness("cascade_org_mcp_state").await;
        let gone = h.org("gone").await;
        let kept = h.org("kept").await;
        let server = mcp_server(&h.pool, "tools").await;
        let idp = identity_provider(&h.pool, "login").await;
        let in_gone = h.user("u@example.test", None).await;
        let in_kept = h.user("v@example.test", None).await;
        seed_mcp_state(&h.pool, in_gone, gone, server, idp).await;
        seed_mcp_state(&h.pool, in_kept, kept, server, idp).await;
        assert_eq!(org_mcp_state(&h.pool, gone).await, (1, 1, 1));

        h.tenancy.delete_org(&h.root, gone).await.unwrap();
        assert_eq!(org_mcp_state(&h.pool, gone).await, (0, 0, 0));
        assert_eq!(org_mcp_state(&h.pool, kept).await, (1, 1, 1));
    })
    .await;
}

#[tokio::test]
async fn disabling_a_user_purges_their_mcp_state_in_every_organization_and_only_theirs() {
    bounded(async {
        let h = harness("cascade_user_mcp_state").await;
        let a = h.org("a").await;
        let b = h.org("b").await;
        let (first, second) = (
            mcp_server(&h.pool, "first").await,
            mcp_server(&h.pool, "second").await,
        );
        let (idp_one, idp_two) = (
            identity_provider(&h.pool, "one").await,
            identity_provider(&h.pool, "two").await,
        );
        let user = h.user("u@example.test", None).await;
        let other = h.user("v@example.test", None).await;
        seed_mcp_state(&h.pool, user, a, first, idp_one).await;
        seed_mcp_state(&h.pool, user, b, second, idp_two).await;
        seed_mcp_state(&h.pool, other, a, first, idp_two).await;
        assert_eq!(user_mcp_state(&h.pool, user).await, (2, 2, 2));

        h.tenancy.disable_user(&h.root, user).await.unwrap();
        assert_eq!(user_mcp_state(&h.pool, user).await, (0, 0, 0));
        assert_eq!(user_mcp_state(&h.pool, other).await, (1, 1, 1));
    })
    .await;
}

/// An organization's private agents are retired with it: unreachable, ungranted and out of every
/// access group, and their identities stop authenticating.
#[tokio::test]
async fn delete_org_retires_the_organizations_private_agents() {
    bounded(async {
        let h = harness("cascade_org_agents").await;
        let org = h.org("acme").await;
        let user = h.user("ops@example.test", None).await;
        let agent = Ulid::new();
        sqlx::query!(
            "INSERT INTO agents (id, owner_org, name, card, card_version, backend_kind, backend_url)
             VALUES ($1, $2, 'private', '{}', '1.0', 'a2a', 'https://agent.example.com/')",
            to_uuid(agent),
            to_uuid(org.ulid())
        )
        .execute(&h.pool)
        .await
        .unwrap();
        sqlx::query!(
            "INSERT INTO agent_identities (agent_id, provider, issuer, tenant_id, client_id)
             VALUES ($1, 'entra', 'issuer', 'tenant', 'client')",
            to_uuid(agent)
        )
        .execute(&h.pool)
        .await
        .unwrap();
        let group = Ulid::new();
        sqlx::query!(
            "INSERT INTO access_groups (id, owner_org, name) VALUES ($1, $2, 'group')",
            to_uuid(group),
            to_uuid(org.ulid())
        )
        .execute(&h.pool)
        .await
        .unwrap();
        sqlx::query!(
            "INSERT INTO access_group_members (id, access_group_id, agent_id) VALUES ($1, $2, $3)",
            to_uuid(Ulid::new()),
            to_uuid(group),
            to_uuid(agent)
        )
        .execute(&h.pool)
        .await
        .unwrap();
        sqlx::query!(
            "INSERT INTO grants (id, agent_id, org_id, created_by_user_id) VALUES ($1, $2, $3, $4)",
            to_uuid(Ulid::new()),
            to_uuid(agent),
            to_uuid(org.ulid()),
            to_uuid(user.ulid())
        )
        .execute(&h.pool)
        .await
        .unwrap();

        h.tenancy.delete_org(&h.root, org).await.unwrap();

        let row = sqlx::query!(
            r#"SELECT deleted_at IS NOT NULL AS "deleted!", enabled FROM agents WHERE id = $1"#,
            to_uuid(agent)
        )
        .fetch_one(&h.pool)
        .await
        .unwrap();
        assert!(row.deleted && !row.enabled);
        let counts = sqlx::query!(
            r#"SELECT (SELECT count(*) FROM grants WHERE agent_id = $1) AS "grants!",
                      (SELECT count(*) FROM access_group_members WHERE agent_id = $1) AS "members!",
                      (SELECT count(*) FROM retired_agents WHERE original_agent_id = $1) AS "retired!",
                      (SELECT count(*) FROM agent_identities WHERE agent_id = $1 AND active) AS "active!""#,
            to_uuid(agent)
        )
        .fetch_one(&h.pool)
        .await
        .unwrap();
        assert_eq!(
            (counts.grants, counts.members, counts.retired, counts.active),
            (0, 0, 1, 0)
        );
    })
    .await;
}

/// An organization's private search tools are soft-deleted with it, so the name is free again and
/// no caller resolves one.
#[tokio::test]
async fn delete_org_removes_the_organizations_private_search_tools() {
    bounded(async {
        let h = harness("cascade_org_search_tools").await;
        let org = h.org("acme").await;
        let other = h.org("other").await;
        let (mine, theirs) = (Ulid::new(), Ulid::new());
        for (id, owner) in [(mine, org), (theirs, other)] {
            sqlx::query!(
                "INSERT INTO search_tools (id, owner_org, name, provider) VALUES ($1, $2, 'web', 'brave')",
                to_uuid(id),
                to_uuid(owner.ulid())
            )
            .execute(&h.pool)
            .await
            .unwrap();
        }

        h.tenancy.delete_org(&h.root, org).await.unwrap();

        let live = sqlx::query_scalar!(
            r#"SELECT id FROM search_tools WHERE deleted_at IS NULL"#
        )
        .fetch_all(&h.pool)
        .await
        .unwrap();
        assert_eq!(live, vec![to_uuid(theirs)]);
    })
    .await;
}

/// An organization's sandbox profiles go with it: the profile, its tool, the grants of it to other
/// organizations and its price entry, while another organization's profile stays untouched.
#[tokio::test]
async fn delete_org_retires_the_organizations_sandbox_profiles() {
    bounded(async {
        let h = harness("cascade_org_sandbox_profiles").await;
        let org = h.org("acme").await;
        let other = h.org("other").await;
        let grantor = h.user("grantor@example.com", None).await;
        let (mine, theirs, tool) = (Ulid::new(), Ulid::new(), Ulid::new());
        for (id, owner) in [(mine, org), (theirs, other)] {
            sqlx::query!(
                "INSERT INTO sandbox_profiles (id, owner_org, name, backend, max_session_seconds, max_turn_seconds, price_per_second, price_per_session)
                 VALUES ($1, $2, 'dev', 'docker', 60, 30, 0, 0)",
                to_uuid(id),
                to_uuid(owner.ulid())
            )
            .execute(&h.pool)
            .await
            .unwrap();
        }
        sqlx::query!(
            "INSERT INTO sandbox_tools (id, owner_org, name, backend, profile_id)
             VALUES ($1, $2, 'run', 'docker', $3)",
            to_uuid(tool),
            to_uuid(org.ulid()),
            to_uuid(mine)
        )
        .execute(&h.pool)
        .await
        .unwrap();
        sqlx::query!(
            "INSERT INTO sandbox_tools (id, owner_org, name, backend, profile_id)
             VALUES ($1, NULL, 'shared', 'docker', $2)",
            to_uuid(Ulid::new()),
            to_uuid(mine)
        )
        .execute(&h.pool)
        .await
        .unwrap();
        sqlx::query!(
            "INSERT INTO grants (id, sandbox_profile_id, org_id, created_by_user_id) VALUES ($1, $2, $3, $4)",
            to_uuid(Ulid::new()),
            to_uuid(mine),
            to_uuid(other.ulid()),
            to_uuid(grantor.ulid())
        )
        .execute(&h.pool)
        .await
        .unwrap();
        let entries = serde_json::json!({
            "model_price_overrides": {
                format!("sandbox_profile/{}", SandboxProfileId::new(mine)): {"input_cost_per_token": 1},
                format!("sandbox_profile/{}", SandboxProfileId::new(theirs)): {"input_cost_per_token": 1},
            }
        });
        sqlx::query!(
            "INSERT INTO price_override_versions (revision, content)
             SELECT COALESCE(max(revision), 0) + 1, $1 FROM price_override_versions",
            entries
        )
        .execute(&h.pool)
        .await
        .unwrap();

        h.tenancy.delete_org(&h.root, org).await.unwrap();

        let live = sqlx::query_scalar!("SELECT id FROM sandbox_profiles WHERE deleted_at IS NULL")
            .fetch_all(&h.pool)
            .await
            .unwrap();
        let tools = sqlx::query_scalar!("SELECT id FROM sandbox_tools WHERE deleted_at IS NULL")
            .fetch_all(&h.pool)
            .await
            .unwrap();
        let grants = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM grants WHERE sandbox_profile_id = $1"#,
            to_uuid(mine)
        )
        .fetch_one(&h.pool)
        .await
        .unwrap();
        let newest = sqlx::query_scalar!(
            "SELECT content FROM price_override_versions ORDER BY revision DESC LIMIT 1"
        )
        .fetch_one(&h.pool)
        .await
        .unwrap();
        let priced: BTreeSet<String> = newest["model_price_overrides"]
            .as_object()
            .unwrap()
            .keys()
            .cloned()
            .collect();
        assert_eq!(live, vec![to_uuid(theirs)]);
        assert!(tools.is_empty());
        assert_eq!(grants, 0);
        assert_eq!(
            priced,
            BTreeSet::from([format!("sandbox_profile/{}", SandboxProfileId::new(theirs))])
        );
    })
    .await;
}
