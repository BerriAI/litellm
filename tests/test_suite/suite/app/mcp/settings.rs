//! Semantic discovery settings over the real repository on real PostgreSQL (plan P7 Task 24).

use std::time::Duration;

use litellm_app::UlidGen;
use litellm_app::mcp::settings::{SettingsError, SettingsFlows, SettingsService};
use litellm_domain::authz::{Caller, Role, RoleGrant, RoleScope, Subject};
use litellm_domain::ids::{OrgId, UserId};
use litellm_domain::mcp::semantic::{
    SemanticFilterOverride, SemanticFilterSettings, SettingsInvalid,
};
use litellm_infra_postgres::mcp_settings::PgMcpSettingsRepo;
use litellm_infra_postgres::pools::{PgPools, PoolsConfig};
use litellm_ports::tenancy::Actor;
use litellm_test_suite::pg::{TestDb, test_pool_sizes};
use litellm_test_suite::tenant::{FixtureIds, TenantFixture};
use litellm_util::secret::SecretValue;
use sqlx::PgPool;
use ulid::Ulid;

use crate::support::bounded;

struct Env {
    _db: TestDb,
    pool: PgPool,
    pools: PgPools,
    ids: FixtureIds,
    service: SettingsService<PgMcpSettingsRepo, UlidGen>,
}

fn actor(user: Ulid, grant: RoleGrant) -> Actor {
    Actor {
        subject: Subject {
            caller: Caller::Session {
                user: UserId::new(user),
            },
            grants: vec![grant],
        },
        audit_id: "test".to_owned(),
    }
}

fn platform_admin(env: &Env) -> Actor {
    actor(
        env.ids.user,
        RoleGrant {
            role: Role::PlatformAdmin,
            scope: RoleScope::Platform,
        },
    )
}

fn org_admin(env: &Env) -> Actor {
    actor(
        env.ids.user,
        RoleGrant {
            role: Role::OrgAdmin,
            scope: RoleScope::Org(OrgId::new(env.ids.org)),
        },
    )
}

async fn env(case: &str) -> Env {
    let db = TestDb::fresh(case).unwrap();
    let pool = db.pool().await.unwrap();
    let pools = PgPools::connect(&PoolsConfig {
        url: SecretValue::new(db.url()),
        read_replica_url: None,
        sizes: test_pool_sizes(),
        acquire_timeout: Duration::from_secs(5),
        analytics_statement_timeout: Duration::from_secs(30),
        admission_statement_timeout: Duration::from_secs(30),
        application_name: "litellm-test-mcp-settings".to_owned(),
        close_timeout: Duration::from_secs(30),
    })
    .await
    .unwrap();
    let ids = TenantFixture::insert_org_team_key(&pool).await.unwrap();
    Env {
        service: SettingsService::new(PgMcpSettingsRepo::new(&pools), UlidGen),
        _db: db,
        pool,
        pools,
        ids,
    }
}

impl Env {
    async fn close(self) {
        self.pool.close().await;
        self.pools.close().await.unwrap();
    }
}

fn platform_settings() -> SemanticFilterSettings {
    SemanticFilterSettings {
        enabled: true,
        embedding_model_group: Some("embeddings".to_owned()),
        top_k: 10,
        similarity_threshold: 0.3,
        min_tools: 20,
    }
}

async fn audit_count(pool: &PgPool) -> i64 {
    sqlx::query_scalar!(
        r#"SELECT count(*) AS "count!" FROM audit_log WHERE action = 'mcp_settings.put'"#
    )
    .fetch_one(pool)
    .await
    .unwrap()
}

#[tokio::test]
async fn an_org_admin_is_refused_the_platform_document_and_another_organizations_override() {
    bounded(async {
        let env = env("mcp_settings_authz").await;
        let other = OrgId::new(Ulid::new());
        let denied = org_admin(&env);
        assert_eq!(
            env.service.platform(&denied).await,
            Err(SettingsError::Forbidden)
        );
        assert_eq!(
            env.service
                .put_platform(&denied, platform_settings(), None)
                .await,
            Err(SettingsError::Forbidden)
        );
        assert_eq!(
            env.service.org(&denied, other).await,
            Err(SettingsError::Forbidden)
        );
        assert_eq!(
            env.service
                .put_org(&denied, other, SemanticFilterOverride::default(), None)
                .await,
            Err(SettingsError::Forbidden)
        );
        assert_eq!(audit_count(&env.pool).await, 0);
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn an_org_admin_reads_and_narrows_its_own_organizations_override() {
    bounded(async {
        let env = env("mcp_settings_org_admin").await;
        let org = OrgId::new(env.ids.org);
        env.service
            .put_platform(&platform_admin(&env), platform_settings(), None)
            .await
            .unwrap();
        let own = org_admin(&env);
        let narrowing = SemanticFilterOverride {
            top_k: Some(8),
            ..Default::default()
        };
        let stored = env
            .service
            .put_org(&own, org, narrowing.clone(), None)
            .await
            .unwrap();
        assert_eq!(stored.version, Some(1));
        assert_eq!(stored.effective.top_k, 8);
        let read = env.service.org(&own, org).await.unwrap();
        assert_eq!(read.over, Some(narrowing));
        // The override still only narrows, whoever writes it.
        let widening = SemanticFilterOverride {
            top_k: Some(50),
            ..Default::default()
        };
        assert_eq!(
            env.service.put_org(&own, org, widening, Some(1)).await,
            Err(SettingsError::Invalid(SettingsInvalid::WidensGlobal(
                "top_k"
            )))
        );
        assert_eq!(audit_count(&env.pool).await, 2);
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn platform_settings_default_until_written_and_versions_guard_every_replace() {
    bounded(async {
        let env = env("mcp_settings_versions").await;
        let admin = platform_admin(&env);
        let initial = env.service.platform(&admin).await.unwrap();
        assert_eq!(initial.version, None);
        assert_eq!(initial.settings, SemanticFilterSettings::default());

        let first = env
            .service
            .put_platform(&admin, platform_settings(), None)
            .await
            .unwrap();
        assert_eq!(first.version, Some(1));
        assert_eq!(
            env.service
                .put_platform(&admin, platform_settings(), None)
                .await,
            Err(SettingsError::VersionConflict),
            "a second create must not replace the document"
        );
        assert_eq!(
            env.service
                .put_platform(&admin, platform_settings(), Some(7))
                .await,
            Err(SettingsError::VersionConflict)
        );
        let mut changed = platform_settings();
        changed.top_k = 4;
        let second = env
            .service
            .put_platform(&admin, changed.clone(), Some(1))
            .await
            .unwrap();
        assert_eq!(second.version, Some(2));
        assert_eq!(
            env.service.platform(&admin).await.unwrap().settings,
            changed
        );

        let mut invalid = platform_settings();
        invalid.top_k = 0;
        assert_eq!(
            env.service.put_platform(&admin, invalid, Some(2)).await,
            Err(SettingsError::Invalid(SettingsInvalid::TopK))
        );
        assert_eq!(audit_count(&env.pool).await, 2);
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn org_override_can_only_narrow_and_a_later_platform_change_clamps_it() {
    bounded(async {
        let env = env("mcp_settings_override").await;
        let admin = platform_admin(&env);
        let org = OrgId::new(env.ids.org);
        env.service
            .put_platform(&admin, platform_settings(), None)
            .await
            .unwrap();

        let widening = SemanticFilterOverride {
            top_k: Some(50),
            ..Default::default()
        };
        assert_eq!(
            env.service.put_org(&admin, org, widening, None).await,
            Err(SettingsError::Invalid(SettingsInvalid::WidensGlobal(
                "top_k"
            )))
        );
        assert_eq!(env.service.org(&admin, org).await.unwrap().over, None);

        let narrowing = SemanticFilterOverride {
            top_k: Some(8),
            similarity_threshold: Some(0.5),
            ..Default::default()
        };
        let stored = env
            .service
            .put_org(&admin, org, narrowing, None)
            .await
            .unwrap();
        assert_eq!(stored.version, Some(1));
        assert_eq!(stored.effective.top_k, 8);
        assert_eq!(env.service.effective(org).await.unwrap().top_k, 8);

        let mut tighter = platform_settings();
        tighter.top_k = 3;
        env.service
            .put_platform(&admin, tighter, Some(1))
            .await
            .unwrap();
        let effective = env.service.effective(org).await.unwrap();
        assert_eq!(effective.top_k, 3);
        assert!((effective.similarity_threshold - 0.5).abs() < f32::EPSILON);

        let other = OrgId::new(Ulid::new());
        assert_eq!(
            env.service
                .put_org(&admin, other, SemanticFilterOverride::default(), None)
                .await,
            Err(SettingsError::NotFound)
        );
        env.close().await;
    })
    .await;
}

#[tokio::test]
async fn a_disabled_platform_ignores_overrides_and_unreadable_settings_fail_closed() {
    bounded(async {
        let env = env("mcp_settings_closed").await;
        let admin = platform_admin(&env);
        let org = OrgId::new(env.ids.org);
        let mut off = platform_settings();
        off.enabled = false;
        env.service.put_platform(&admin, off, None).await.unwrap();
        assert!(!env.service.effective(org).await.unwrap().enabled);

        env.service
            .put_platform(&admin, platform_settings(), Some(1))
            .await
            .unwrap();
        sqlx::query!(
            "INSERT INTO mcp_settings (id, owner_org, value) VALUES ($1, $2, '{\"semantic_filter\": {\"top_k\": \"many\"}}')",
            litellm_infra_postgres::ids::to_uuid(Ulid::new()),
            litellm_infra_postgres::ids::to_uuid(env.ids.org),
        )
        .execute(&env.pool)
        .await
        .unwrap();
        assert_eq!(
            env.service.effective(org).await,
            Err(SettingsError::Unreadable)
        );
        env.close().await;
    })
    .await;
}
