use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;
use std::time::Duration;

use litellm_app::UlidGen;
use litellm_domain::admission::end_user::EndUserSource;
use litellm_domain::admission::priority::GroupAdmission;
use litellm_domain::credential::CredentialKind;
use litellm_domain::ids::{
    CatalogVersionId, CredentialId, DeploymentId, EndUserRef, GrantId, ModelGroupId, OrgId,
    ProjectId, TagId, TeamId,
};
use litellm_domain::router::policy::Endpoint;
use litellm_infra_postgres::catalog::PgCatalogStore;
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::pools::{PgPools, PoolsConfig};
use litellm_infra_postgres::revision::{bump, ensure_org_scope};
use litellm_infra_postgres::snapshot::PgSnapshotSource;
use litellm_ports::catalog::{CatalogStore, CatalogStoreError};
use litellm_ports::config::{
    ConfigNotification, ConfigScope, ConfigSubscription, Grantee, SnapshotError, SnapshotSource,
    SubscriptionEvent,
};
use litellm_ports::end_users::{self, EndUserNotification};
use litellm_test_suite::pg::{TestDb, test_pool_sizes};
use litellm_util::secret::SecretValue;
use rust_decimal::Decimal;
use sqlx::PgPool;
use ulid::Ulid;
use url::Url;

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
        admission_statement_timeout: Duration::from_secs(30),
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
        "INSERT INTO deployments (id, model_group_id, owner_org, provider, endpoint, upstream_model, credential_id) \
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
        assert!(full.global.model_groups[0].aliases.is_empty());
        assert_eq!(
            full.global.model_groups[0]
                .settings
                .as_ref()
                .map(|s| &s.admission),
            Some(&GroupAdmission::default())
        );
        assert_eq!(full.global.deployments.len(), 1);
        let d = &full.global.deployments[0];
        assert_eq!(d.id, dep);
        assert_eq!(d.model_group_id, global_group);
        assert_eq!(d.provider, "openai");
        assert_eq!(d.credential_id, Some(cred));
        assert!(d.enabled);
        assert_eq!(
            d.endpoint,
            Endpoint::Url {
                base_url: Url::parse("https://api.openai.com").unwrap()
            }
        );
        assert_eq!(d.upstream_model, "gpt-4o");
        assert_eq!(
            (d.rpm, d.tpm, d.ptu_count, d.cost_per_ptu_per_hour),
            (None, None, None, None)
        );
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
        assert!(oc.org.allowed_models.is_empty());
        assert!(oc.org.end_user_auto_create);
        assert_eq!(oc.org.end_user_cap, 100_000);
        assert_eq!(oc.org.end_user_default_policy, None);
        assert!(!oc.org.is_system);
        assert_eq!(oc.teams.len(), 1);
        let t = &oc.teams[0];
        assert_eq!(t.id, team);
        assert_eq!(t.org_id, org);
        assert!(t.allowed_models.is_empty());
        assert!(t.model_aliases.is_empty());
        assert!(!t.blocked);
        assert!(t.allowed_tags.is_empty());
        assert!(t.default_tags.is_empty());
        assert_eq!(
            t.end_user_sources,
            vec![EndUserSource::Header, EndUserSource::BodyUser]
        );
        assert_eq!(t.priority_class, None);
        assert_eq!(t.ptu_share, None);
        assert!(!t.is_system);
        assert_eq!(oc.model_groups.len(), 1);
        assert_eq!(oc.model_groups[0].id, org_group);
        assert_eq!(oc.deployments.len(), 1);
        assert_eq!(oc.deployments[0].id, org_dep);
        assert!(oc.credentials.is_empty());
        assert!(oc.projects.is_empty());
        assert!(oc.tags.is_empty());
        assert!(oc.grants.is_empty());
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
        let store = PgCatalogStore::new(&h.pools, Arc::new(UlidGen));
        let id = CatalogVersionId::new(Ulid::new());
        assert_eq!(
            store.load_document(id).await.unwrap_err(),
            CatalogStoreError::NotFound(id)
        );
        h.close().await;
    })
    .await;
}

async fn insert_user(pool: &PgPool) -> Ulid {
    let id = Ulid::new();
    sqlx::query!(
        "INSERT INTO users (id, email) VALUES ($1, $2)",
        to_uuid(id),
        format!("{id}@example.test")
    )
    .execute(pool)
    .await
    .unwrap();
    id
}

async fn insert_grant(
    pool: &PgPool,
    group: ModelGroupId,
    grantee: Grantee,
    creator: Ulid,
) -> GrantId {
    let id = Ulid::new();
    let (org, team, project) = match grantee {
        Grantee::Org(o) => (Some(to_uuid(o.ulid())), None, None),
        Grantee::Team(t) => (None, Some(to_uuid(t.ulid())), None),
        Grantee::Project(p) => (None, None, Some(to_uuid(p.ulid()))),
    };
    sqlx::query!(
        "INSERT INTO grants (id, model_group_id, org_id, team_id, project_id, created_by_user_id) \
         VALUES ($1, $2, $3, $4, $5, $6)",
        to_uuid(id),
        to_uuid(group.ulid()),
        org,
        team,
        project,
        to_uuid(creator)
    )
    .execute(pool)
    .await
    .unwrap();
    GrantId::new(id)
}

#[tokio::test]
async fn org_config_carries_projects_tags_and_grants() {
    bounded(async {
        let h = harness("snapshot_projects_tags_grants").await;
        let creator = insert_user(&h.pool).await;
        let org = insert_org(&h.pool, "a").await;
        let other = insert_org(&h.pool, "b").await;
        let team = insert_team(&h.pool, org, "t").await;
        let other_team = insert_team(&h.pool, other, "t").await;
        let project = ProjectId::new(Ulid::new());
        sqlx::query!(
            "INSERT INTO projects (id, org_id, team_id, name, limit_policy, allowed_models, \
             priority_class) VALUES ($1, $2, $3, 'p', '{\"rate\":{\"rpm\":10}}'::jsonb, \
             ARRAY['gpt-4o'], 'high')",
            to_uuid(project.ulid()),
            to_uuid(org.ulid()),
            to_uuid(team.ulid())
        )
        .execute(&h.pool)
        .await
        .unwrap();
        let tag = TagId::new(Ulid::new());
        sqlx::query!(
            "INSERT INTO tags (id, org_id, name) VALUES ($1, $2, 'prod')",
            to_uuid(tag.ulid()),
            to_uuid(org.ulid())
        )
        .execute(&h.pool)
        .await
        .unwrap();
        let global = insert_group(&h.pool, None, "gpt-4o").await;
        sqlx::query!(
            "UPDATE model_groups SET aliases = ARRAY['gpt4'], \
             admission = '{\"priority_reservation\":{\"high\":0.9},\"default_max_output_tokens\":512}'::jsonb \
             WHERE id = $1",
            to_uuid(global.ulid())
        )
        .execute(&h.pool)
        .await
        .unwrap();
        let dep = insert_deployment(&h.pool, global, None, None).await;
        sqlx::query!(
            "UPDATE deployments SET rpm = 600, tpm = 90000, ptu_count = 2, \
             cost_per_ptu_per_hour = 1.25 WHERE id = $1",
            to_uuid(dep.ulid())
        )
        .execute(&h.pool)
        .await
        .unwrap();
        sqlx::query!(
            "UPDATE organizations SET end_user_cap = 7, end_user_auto_create = false, \
             allowed_models = ARRAY['gpt-4o'], end_user_default_policy = '{\"rate\":{\"rpm\":1}}'::jsonb \
             WHERE id = $1",
            to_uuid(org.ulid())
        )
        .execute(&h.pool)
        .await
        .unwrap();
        sqlx::query!(
            "UPDATE teams SET model_aliases = '{\"fast\":\"gpt-4o\"}'::jsonb, blocked = true, \
             allowed_tags = ARRAY['prod'], default_tags = ARRAY['team-x'], \
             end_user_sources = ARRAY['safety_identifier','anthropic_metadata_user_id'], \
             priority_class = 'low', ptu_share = 0.25 WHERE id = $1",
            to_uuid(team.ulid())
        )
        .execute(&h.pool)
        .await
        .unwrap();
        let to_org = insert_grant(&h.pool, global, Grantee::Org(org), creator).await;
        let to_team = insert_grant(&h.pool, global, Grantee::Team(team), creator).await;
        let to_project = insert_grant(&h.pool, global, Grantee::Project(project), creator).await;
        let to_other = insert_grant(&h.pool, global, Grantee::Team(other_team), creator).await;

        let full = h.source.load_full().await.unwrap();
        let g = &full.global.model_groups[0];
        assert_eq!(g.aliases, vec!["gpt4".to_owned()]);
        let admission = &g.settings.as_ref().unwrap().admission;
        assert_eq!(
            admission.priority_reservation,
            BTreeMap::from([("high".to_owned(), Decimal::new(9, 1))])
        );
        assert_eq!(admission.default_priority, Decimal::new(25, 2));
        assert_eq!(admission.saturation_threshold, Decimal::new(50, 2));
        assert_eq!(admission.default_max_output_tokens, Some(512));
        let d = &full.global.deployments[0];
        assert_eq!(
            (d.rpm, d.tpm, d.ptu_count, d.cost_per_ptu_per_hour),
            (Some(600), Some(90_000), Some(2), Some(Decimal::new(125, 2)))
        );

        let oc = &full.orgs[&org];
        assert_eq!(oc.org.end_user_cap, 7);
        assert!(!oc.org.end_user_auto_create);
        assert_eq!(oc.org.allowed_models, vec!["gpt-4o".to_owned()]);
        assert_eq!(
            oc.org.end_user_default_policy.as_ref().and_then(|p| p.rate).and_then(|r| r.rpm),
            Some(1)
        );
        let t = &oc.teams[0];
        assert_eq!(
            t.model_aliases,
            BTreeMap::from([("fast".to_owned(), "gpt-4o".to_owned())])
        );
        assert!(t.blocked);
        assert_eq!(t.allowed_tags, vec!["prod".to_owned()]);
        assert_eq!(t.default_tags, vec!["team-x".to_owned()]);
        assert_eq!(
            t.end_user_sources,
            vec![
                EndUserSource::SafetyIdentifier,
                EndUserSource::AnthropicMetadataUserId
            ]
        );
        assert_eq!(t.priority_class.as_deref(), Some("low"));
        assert_eq!(t.ptu_share, Some(Decimal::new(25, 2)));

        assert_eq!(oc.projects.len(), 1);
        let p = &oc.projects[0];
        assert_eq!((p.id, p.team_id, p.name.as_str()), (project, team, "p"));
        assert_eq!(p.limit_policy.as_ref().and_then(|l| l.rate).and_then(|r| r.rpm), Some(10));
        assert_eq!(p.allowed_models, vec!["gpt-4o".to_owned()]);
        assert_eq!(p.priority_class.as_deref(), Some("high"));
        assert_eq!(p.version, 1);
        assert_eq!(oc.tags.len(), 1);
        assert_eq!((oc.tags[0].id, oc.tags[0].name.as_str()), (tag, "prod"));
        assert_eq!((oc.tags[0].limit_policy.clone(), oc.tags[0].version), (None, 1));

        let mut grants: Vec<(GrantId, ModelGroupId, Grantee)> = oc
            .grants
            .iter()
            .map(|g| (g.id, g.model_group_id, g.grantee))
            .collect();
        grants.sort_by_key(|g| g.0);
        let mut expected = vec![
            (to_org, global, Grantee::Org(org)),
            (to_team, global, Grantee::Team(team)),
            (to_project, global, Grantee::Project(project)),
        ];
        expected.sort_by_key(|g| g.0);
        assert_eq!(grants, expected);
        let other_grants: Vec<GrantId> = full.orgs[&other].grants.iter().map(|g| g.id).collect();
        assert_eq!(other_grants, vec![to_other]);

        let part = h
            .source
            .load_scopes(&BTreeSet::from([ConfigScope::Org(other)]))
            .await
            .unwrap();
        let loaded = part.orgs[&other].as_ref().unwrap();
        assert_eq!(loaded.grants.len(), 1);
        assert!(loaded.projects.is_empty() && loaded.tags.is_empty());
        h.close().await;
    })
    .await;
}

#[tokio::test]
async fn soft_deleted_groups_and_deployments_are_excluded() {
    bounded(async {
        let h = harness("snapshot_soft_deleted_groups").await;
        let org = insert_org(&h.pool, "a").await;
        let gone = insert_group(&h.pool, Some(org), "private").await;
        let gone_dep = insert_deployment(&h.pool, gone, Some(org), None).await;
        let kept = insert_group(&h.pool, Some(org), "kept").await;
        let kept_dep = insert_deployment(&h.pool, kept, Some(org), None).await;
        sqlx::query!(
            "UPDATE deployments SET deleted_at = now() WHERE id = $1",
            to_uuid(gone_dep.ulid())
        )
        .execute(&h.pool)
        .await
        .unwrap();
        sqlx::query!(
            "UPDATE model_groups SET deleted_at = now() WHERE id = $1",
            to_uuid(gone.ulid())
        )
        .execute(&h.pool)
        .await
        .unwrap();
        let again = insert_group(&h.pool, Some(org), "private").await;

        let full = h.source.load_full().await.unwrap();
        let oc = &full.orgs[&org];
        let mut groups: Vec<ModelGroupId> = oc.model_groups.iter().map(|g| g.id).collect();
        groups.sort();
        let mut expected = vec![kept, again];
        expected.sort();
        assert_eq!(groups, expected);
        let deps: Vec<DeploymentId> = oc.deployments.iter().map(|d| d.id).collect();
        assert_eq!(deps, vec![kept_dep]);

        let err = sqlx::query!(
            "INSERT INTO model_groups (id, owner_org, name) VALUES ($1, $2, 'private')",
            to_uuid(Ulid::new()),
            to_uuid(org.ulid())
        )
        .execute(&h.pool)
        .await
        .unwrap_err();
        assert_eq!(
            err.as_database_error().and_then(|e| e.constraint()),
            Some("model_groups_owner_name")
        );
        h.close().await;
    })
    .await;
}

/// Task 13 review M1: a deployment whose model group alone is soft-deleted is not loaded, for
/// both global and private groups.
#[tokio::test]
async fn deployments_of_a_soft_deleted_group_are_excluded() {
    bounded(async {
        let h = harness("snapshot_deleted_group_only").await;
        let org = insert_org(&h.pool, "a").await;
        let private = insert_group(&h.pool, Some(org), "private").await;
        let private_dep = insert_deployment(&h.pool, private, Some(org), None).await;
        let global = insert_group(&h.pool, None, "global").await;
        let global_dep = insert_deployment(&h.pool, global, None, None).await;
        let kept = insert_group(&h.pool, Some(org), "kept").await;
        let kept_dep = insert_deployment(&h.pool, kept, Some(org), None).await;
        let before = h.source.load_full().await.unwrap();
        assert_eq!(before.global.deployments.len(), 1);
        assert_eq!(before.orgs[&org].deployments.len(), 2);

        sqlx::query!(
            "UPDATE model_groups SET deleted_at = now() WHERE id = ANY($1)",
            &[to_uuid(private.ulid()), to_uuid(global.ulid())]
        )
        .execute(&h.pool)
        .await
        .unwrap();

        let full = h.source.load_full().await.unwrap();
        assert!(
            full.global.deployments.is_empty(),
            "{global_dep:?} is loaded"
        );
        let deps: Vec<DeploymentId> = full.orgs[&org].deployments.iter().map(|d| d.id).collect();
        assert_eq!(deps, vec![kept_dep], "{private_dep:?} is loaded");
        let part = h
            .source
            .load_scopes(&BTreeSet::from([
                ConfigScope::Global,
                ConfigScope::Org(org),
            ]))
            .await
            .unwrap();
        assert!(part.global.as_ref().unwrap().deployments.is_empty());
        assert_eq!(part.orgs[&org].as_ref().unwrap().deployments.len(), 1);
        h.close().await;
    })
    .await;
}

#[tokio::test]
async fn tag_names_with_the_account_joiner_fail_decode_with_location() {
    bounded(async {
        let h = harness("snapshot_bad_tag_names").await;
        let org = insert_org(&h.pool, "a").await;
        let team = insert_team(&h.pool, org, "t").await;
        sqlx::query!(
            "UPDATE teams SET default_tags = ARRAY['team|x'] WHERE id = $1",
            to_uuid(team.ulid())
        )
        .execute(&h.pool)
        .await
        .unwrap();
        match h.source.load_full().await {
            Err(SnapshotError::Decode { table, id, reason }) => {
                assert_eq!(table, "teams");
                assert_eq!(id, team.to_string());
                assert!(reason.contains("default_tags `team|x`"), "{reason}");
            }
            other => panic!("expected a decode error, got {other:?}"),
        }
        sqlx::query!(
            "UPDATE teams SET default_tags = '{}', allowed_tags = ARRAY['a|b'] WHERE id = $1",
            to_uuid(team.ulid())
        )
        .execute(&h.pool)
        .await
        .unwrap();
        assert!(matches!(
            h.source.load_full().await,
            Err(SnapshotError::Decode { table: "teams", .. })
        ));
        sqlx::query!(
            "UPDATE teams SET allowed_tags = '{}' WHERE id = $1",
            to_uuid(team.ulid())
        )
        .execute(&h.pool)
        .await
        .unwrap();
        sqlx::query!(
            "INSERT INTO tags (id, org_id, name) VALUES ($1, $2, 'bad|tag')",
            to_uuid(Ulid::new()),
            to_uuid(org.ulid())
        )
        .execute(&h.pool)
        .await
        .unwrap();
        assert!(matches!(
            h.source.load_full().await,
            Err(SnapshotError::Decode { table: "tags", .. })
        ));
        h.close().await;
    })
    .await;
}

/// R5: an end-user notification arrives as `EndUser` on the configuration subscription, an
/// unreadable one is dropped, and neither kills the subscription.
#[tokio::test]
async fn end_user_notify_does_not_mark_lost() {
    bounded(async {
        let h = harness("snapshot_end_user_notify").await;
        let org = insert_org(&h.pool, "a").await;
        let mut sub = h.source.subscribe().await.unwrap();
        let payload = format!(r#"{{"org_id":"{org}","external_id":"u1"}}"#);
        sqlx::query!(
            "SELECT pg_notify($1, $2)",
            end_users::NOTIFY_CHANNEL,
            payload
        )
        .fetch_one(&h.pool)
        .await
        .unwrap();
        let event = tokio::time::timeout(Duration::from_secs(5), sub.next())
            .await
            .unwrap();
        assert_eq!(
            event,
            SubscriptionEvent::EndUser(EndUserNotification {
                org,
                external_id: EndUserRef::new("u1").unwrap(),
            })
        );

        for unreadable in ["not json", r#"{"org_id":"nope","external_id":"u1"}"#] {
            sqlx::query!(
                "SELECT pg_notify($1, $2)",
                end_users::NOTIFY_CHANNEL,
                unreadable
            )
            .fetch_one(&h.pool)
            .await
            .unwrap();
        }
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
        drop(sub);
        h.close().await;
    })
    .await;
}
