use std::collections::{BTreeMap, BTreeSet};
use std::time::Duration;

use litellm_domain::credential::CredentialKind;
use litellm_domain::ids::{
    CatalogVersionId, CredentialId, DeploymentId, ModelGroupId, OrgId, TeamId,
};
use litellm_infra_postgres::catalog::PgCatalogStore;
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::pools::{PgPools, PoolsConfig};
use litellm_infra_postgres::revision::{bump, ensure_org_scope};
use litellm_infra_postgres::snapshot::PgSnapshotSource;
use litellm_ports::catalog::{CatalogStore, CatalogStoreError};
use litellm_ports::config::{
    ConfigNotification, ConfigScope, ConfigSubscription, SnapshotError, SnapshotSource,
    SubscriptionEvent,
};
use litellm_test_suite::pg::{TestDb, test_pool_sizes};
use litellm_util::secret::SecretValue;
use sqlx::PgPool;
use ulid::Ulid;

use super::bounded;

struct Harness {
    _db: TestDb,
    pool: PgPool,
    pools: PgPools,
    source: PgSnapshotSource,
    listen_name: String,
}

async fn harness(case: &str) -> Harness {
    let db = TestDb::fresh(case).unwrap();
    let pool = db.pool().await.unwrap();
    let cfg = PoolsConfig {
        url: SecretValue::new(db.url()),
        read_replica_url: None,
        sizes: test_pool_sizes(),
        acquire_timeout: Duration::from_secs(5),
        analytics_statement_timeout: Duration::from_secs(30),
        application_name: "litellm-test-snapshot-pools".to_owned(),
        close_timeout: Duration::from_secs(30),
    };
    let pools = PgPools::connect(&cfg).await.unwrap();
    let listen_name = format!("litellm-test-listen-{}", Ulid::new());
    let source = PgSnapshotSource::new(&pools, SecretValue::new(db.url()), listen_name.clone());
    Harness {
        _db: db,
        pool,
        pools,
        source,
        listen_name,
    }
}

impl Harness {
    async fn close(self) {
        self.pool.close().await;
        self.pools.close().await.unwrap();
    }
}

async fn insert_org(pool: &PgPool, name: &str) -> OrgId {
    let id = Ulid::new();
    sqlx::query!(
        "INSERT INTO organizations (id, name) VALUES ($1, $2)",
        to_uuid(id),
        name
    )
    .execute(pool)
    .await
    .unwrap();
    OrgId::new(id)
}

async fn insert_team(pool: &PgPool, org: OrgId, name: &str) -> TeamId {
    let id = Ulid::new();
    sqlx::query!(
        "INSERT INTO teams (id, org_id, name) VALUES ($1, $2, $3)",
        to_uuid(id),
        to_uuid(org.ulid()),
        name
    )
    .execute(pool)
    .await
    .unwrap();
    TeamId::new(id)
}

async fn insert_group(pool: &PgPool, owner: Option<OrgId>, name: &str) -> ModelGroupId {
    let id = Ulid::new();
    sqlx::query!(
        "INSERT INTO model_groups (id, owner_org, name) VALUES ($1, $2, $3)",
        to_uuid(id),
        owner.map(|o| to_uuid(o.ulid())),
        name
    )
    .execute(pool)
    .await
    .unwrap();
    ModelGroupId::new(id)
}

async fn insert_credential(pool: &PgPool, owner: Option<OrgId>, name: &str) -> CredentialId {
    let id = Ulid::new();
    sqlx::query!(
        "INSERT INTO credentials (id, owner_org, name, credential_kind, allowed_provider, \
         allowed_origins, ciphertext, wrapped_dek, kek_id) \
         VALUES ($1, $2, $3, 'api_key', 'openai', ARRAY['https://api.openai.com'], $4, $5, 'kek-1')",
        to_uuid(id),
        owner.map(|o| to_uuid(o.ulid())),
        name,
        b"cipher".as_slice(),
        b"wrapped".as_slice()
    )
    .execute(pool)
    .await
    .unwrap();
    CredentialId::new(id)
}

async fn insert_deployment(
    pool: &PgPool,
    group: ModelGroupId,
    owner: Option<OrgId>,
    credential: Option<CredentialId>,
) -> DeploymentId {
    let id = Ulid::new();
    sqlx::query!(
        "INSERT INTO deployments (id, model_group_id, owner_org, provider, endpoint, credential_id) \
         VALUES ($1, $2, $3, 'openai', '{\"base_url\":\"https://api.openai.com\"}'::jsonb, $4)",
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

async fn bump_committed(pool: &PgPool, scope: &ConfigScope) -> u64 {
    let mut tx = pool.begin().await.unwrap();
    let rev = bump(&mut tx, scope).await.unwrap();
    tx.commit().await.unwrap();
    rev
}

#[tokio::test]
async fn full_load_is_consistent_with_revision_vector() {
    bounded(async {
        let h = harness("snapshot_full_load").await;
        let org = insert_org(&h.pool, "a").await;
        {
            let mut conn = h.pool.acquire().await.unwrap();
            ensure_org_scope(&mut conn, org).await.unwrap();
        }
        let team = insert_team(&h.pool, org, "t").await;
        let org_group = insert_group(&h.pool, Some(org), "org-group").await;
        let global_group = insert_group(&h.pool, None, "global-group").await;
        let cred = insert_credential(&h.pool, None, "global-cred").await;
        let dep = insert_deployment(&h.pool, global_group, None, Some(cred)).await;
        let org_dep = insert_deployment(&h.pool, org_group, Some(org), None).await;
        bump_committed(&h.pool, &ConfigScope::Org(org)).await;
        bump_committed(&h.pool, &ConfigScope::Global).await;

        let full = h.source.load_full().await.unwrap();
        assert_eq!(full.revisions, h.source.read_revisions().await.unwrap());
        assert_eq!(full.revisions.global, 1);
        assert_eq!(full.revisions.orgs, BTreeMap::from([(org, 1)]));

        assert_eq!(full.global.model_groups.len(), 1);
        assert_eq!(full.global.model_groups[0].id, global_group);
        assert_eq!(full.global.model_groups[0].name, "global-group");
        assert_eq!(full.global.model_groups[0].owner_org, None);
        assert_eq!(full.global.deployments.len(), 1);
        let d = &full.global.deployments[0];
        assert_eq!(d.id, dep);
        assert_eq!(d.model_group_id, global_group);
        assert_eq!(d.provider, "openai");
        assert_eq!(d.credential_id, Some(cred));
        assert!(d.enabled);
        assert_eq!(d.endpoint["base_url"], "https://api.openai.com");
        assert_eq!(full.global.credentials.len(), 1);
        let c = &full.global.credentials[0];
        assert_eq!(c.id, cred);
        assert_eq!(c.kind, CredentialKind::ApiKey);
        assert_eq!(c.allowed_provider.as_deref(), Some("openai"));
        assert_eq!(c.allowed_origins, vec!["https://api.openai.com".to_owned()]);
        assert_eq!(c.sealed.kek_id.0, "kek-1");
        assert_eq!(c.sealed.ciphertext, b"cipher");
        assert_eq!(c.sealed.wrapped_dek, b"wrapped");
        assert_eq!(full.global.active_catalog, None);
        assert_eq!(full.global.kek, None);

        assert_eq!(full.orgs.len(), 1);
        let oc = &full.orgs[&org];
        assert_eq!(oc.org.id, org);
        assert_eq!(oc.org.name, "a");
        assert_eq!(oc.org.limit_policy, None);
        assert_eq!(oc.teams.len(), 1);
        assert_eq!(oc.teams[0].id, team);
        assert_eq!(oc.teams[0].org_id, org);
        assert_eq!(oc.model_groups.len(), 1);
        assert_eq!(oc.model_groups[0].id, org_group);
        assert_eq!(oc.deployments.len(), 1);
        assert_eq!(oc.deployments[0].id, org_dep);
        assert!(oc.credentials.is_empty());
        h.close().await;
    })
    .await;
}

#[tokio::test]
async fn partial_load_returns_requested_scopes_and_full_vector() {
    bounded(async {
        let h = harness("snapshot_partial_load").await;
        let a = insert_org(&h.pool, "a").await;
        let b = insert_org(&h.pool, "b").await;
        insert_group(&h.pool, Some(b), "b-group").await;
        bump_committed(&h.pool, &ConfigScope::Org(a)).await;
        bump_committed(&h.pool, &ConfigScope::Org(b)).await;
        bump_committed(&h.pool, &ConfigScope::Org(b)).await;

        let part = h
            .source
            .load_scopes(&BTreeSet::from([ConfigScope::Org(a)]))
            .await
            .unwrap();
        assert_eq!(part.global, None);
        assert_eq!(part.orgs.keys().copied().collect::<Vec<_>>(), vec![a]);
        assert!(part.orgs[&a].is_some());
        assert_eq!(part.revisions.orgs, BTreeMap::from([(a, 1), (b, 2)]));

        let global = h
            .source
            .load_scopes(&BTreeSet::from([ConfigScope::Global]))
            .await
            .unwrap();
        assert!(global.global.is_some());
        assert!(global.orgs.is_empty());
        h.close().await;
    })
    .await;
}

#[tokio::test]
async fn deleted_org_is_reported_as_none() {
    bounded(async {
        let h = harness("snapshot_deleted_org").await;
        let a = insert_org(&h.pool, "a").await;
        let b = insert_org(&h.pool, "b").await;
        sqlx::query!(
            "UPDATE organizations SET deleted_at = now() WHERE id = $1",
            to_uuid(a.ulid())
        )
        .execute(&h.pool)
        .await
        .unwrap();
        bump_committed(&h.pool, &ConfigScope::Org(a)).await;

        let part = h
            .source
            .load_scopes(&BTreeSet::from([ConfigScope::Org(a), ConfigScope::Org(b)]))
            .await
            .unwrap();
        assert_eq!(part.orgs[&a], None);
        assert!(part.orgs[&b].is_some());
        let full = h.source.load_full().await.unwrap();
        assert_eq!(full.orgs.keys().copied().collect::<Vec<_>>(), vec![b]);
        h.close().await;
    })
    .await;
}

#[tokio::test]
async fn subscription_receives_notifications_after_subscribe_returns() {
    bounded(async {
        let h = harness("snapshot_subscribe").await;
        let org = insert_org(&h.pool, "a").await;
        let mut sub = h.source.subscribe().await.unwrap();
        let rev = bump_committed(&h.pool, &ConfigScope::Org(org)).await;
        let event = tokio::time::timeout(Duration::from_secs(5), sub.next())
            .await
            .unwrap();
        assert_eq!(
            event,
            SubscriptionEvent::Notification(ConfigNotification {
                scope: ConfigScope::Org(org),
                revision: rev
            })
        );
        let rev = bump_committed(&h.pool, &ConfigScope::Global).await;
        let event = tokio::time::timeout(Duration::from_secs(5), sub.next())
            .await
            .unwrap();
        assert_eq!(
            event,
            SubscriptionEvent::Notification(ConfigNotification {
                scope: ConfigScope::Global,
                revision: rev
            })
        );
        drop(sub);
        h.close().await;
    })
    .await;
}

#[tokio::test]
async fn terminated_listener_reports_lost() {
    bounded(async {
        let h = harness("snapshot_terminated").await;
        let mut sub = h.source.subscribe().await.unwrap();
        let killed = sqlx::query_scalar!(
            "SELECT pg_terminate_backend(pid) FROM pg_stat_activity \
             WHERE datname = current_database() AND application_name = $1",
            h.listen_name
        )
        .fetch_all(&h.pool)
        .await
        .unwrap();
        assert_eq!(killed.len(), 1);
        let event = tokio::time::timeout(Duration::from_secs(5), sub.next())
            .await
            .unwrap();
        assert_eq!(event, SubscriptionEvent::Lost);
        let again = tokio::time::timeout(Duration::from_secs(5), sub.next())
            .await
            .unwrap();
        assert_eq!(again, SubscriptionEvent::Lost);
        drop(sub);
        h.close().await;
    })
    .await;
}

#[tokio::test]
async fn invalid_stored_limit_policy_fails_decode_with_location() {
    bounded(async {
        let h = harness("snapshot_bad_policy").await;
        let a = insert_org(&h.pool, "a").await;
        sqlx::query!(
            "UPDATE organizations SET limit_policy = '{\"budget\":{\"hard_limt\":1}}'::jsonb \
             WHERE id = $1",
            to_uuid(a.ulid())
        )
        .execute(&h.pool)
        .await
        .unwrap();
        match h.source.load_full().await {
            Err(SnapshotError::Decode { table, id, .. }) => {
                assert_eq!(table, "organizations");
                assert_eq!(id, a.to_string());
            }
            other => panic!("expected a decode error, got {other:?}"),
        }
        h.close().await;
    })
    .await;
}

#[tokio::test]
async fn soft_deleted_team_is_excluded() {
    bounded(async {
        let h = harness("snapshot_deleted_team").await;
        let a = insert_org(&h.pool, "a").await;
        let live = insert_team(&h.pool, a, "live").await;
        let gone = insert_team(&h.pool, a, "gone").await;
        sqlx::query!(
            "UPDATE teams SET deleted_at = now() WHERE id = $1",
            to_uuid(gone.ulid())
        )
        .execute(&h.pool)
        .await
        .unwrap();
        bump_committed(&h.pool, &ConfigScope::Org(a)).await;
        let full = h.source.load_full().await.unwrap();
        let ids: Vec<TeamId> = full.orgs[&a].teams.iter().map(|t| t.id).collect();
        assert_eq!(ids, vec![live]);
        h.close().await;
    })
    .await;
}

#[tokio::test]
async fn catalog_load_document_of_unknown_id_is_not_found() {
    bounded(async {
        let h = harness("snapshot_catalog_not_found").await;
        let store = PgCatalogStore::new(&h.pools);
        let id = CatalogVersionId::new(Ulid::new());
        assert_eq!(
            store.load_document(id).await.unwrap_err(),
            CatalogStoreError::NotFound(id)
        );
        h.close().await;
    })
    .await;
}
