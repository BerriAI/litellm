//! Two organizations with a team, a project and a key each, a gateway-wide model group with a
//! deployment, guardrail rows written to the test database, the real snapshot loader and reloader
//! publishing them, and the real license machinery behind the gate. Tests change rows with
//! [`GuardrailFixture`] and call [`GuardrailWorld::publish`] to make the resolver see them.

use std::sync::Arc;
use std::time::Duration;

use litellm_app::UlidGen;
use litellm_app::config::{ReloadConfig, Reloader, SnapshotHandle};
use litellm_app::guardrails::resolver::{
    DriverFacts, GuardrailResolver, ManifestDrivers, NoPolicySource,
};
use litellm_app::providers::aliases::{AliasTable, AliasedSource, CapabilitySwitches};
use litellm_app::{OsRandom, SystemClock};
use litellm_domain::admission::models::ModelGroupKind;
use litellm_domain::authz::{Caller, Role, RoleGrant, RoleScope, Subject};
use litellm_domain::ids::{ApiKeyId, DeploymentId, ModelGroupId, OrgId, ProjectId, TeamId, UserId};
use litellm_domain::router::policy::{DeploymentParams, Endpoint};
use litellm_infra_postgres::catalog::PgCatalogStore;
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::pools::{PgPools, PoolsConfig};
use litellm_infra_postgres::revision::bump;
use litellm_infra_postgres::snapshot::PgSnapshotSource;
use litellm_ports::clock::RandomDraw;
use litellm_ports::config::ConfigScope;
use litellm_ports::guardrail::{PolicySource, ResolveCtx};
use litellm_ports::tenancy::Actor;
use litellm_test_suite::pg::{TestDb, test_pool_sizes};
use litellm_test_suite::tenant::{
    FixtureOrg, FixtureTeam, GroupPolicy, GuardrailFixture, ModelFixture, TenantFixture,
};
use litellm_util::secret::SecretValue;
use sqlx::PgPool;
use ulid::Ulid;
use url::Url;

use super::license_kit::LicenseKit;

pub(crate) struct Tenant {
    pub(crate) org: OrgId,
    pub(crate) team: TeamId,
    pub(crate) other_team: TeamId,
    pub(crate) project: ProjectId,
    pub(crate) key: ApiKeyId,
}

impl Tenant {
    pub(crate) fn ctx(&self) -> ResolveCtx {
        ResolveCtx {
            org: Some(self.org),
            team: Some(self.team),
            project: Some(self.project),
            key: Some(self.key),
            model_group: None,
            tags: Vec::new(),
            policy: Default::default(),
        }
    }
}

pub(crate) struct GuardrailWorld {
    pub(crate) db: TestDb,
    pub(crate) pool: PgPool,
    pub(crate) pools: PgPools,
    pub(crate) root: Actor,
    pub(crate) kit: LicenseKit,
    pub(crate) a: Tenant,
    pub(crate) b: Tenant,
    pub(crate) group: ModelGroupId,
    pub(crate) deployment: DeploymentId,
    pub(crate) other_deployment: DeploymentId,
    reloader: Reloader<AliasedSource<PgSnapshotSource>, PgCatalogStore, SystemClock>,
    pub(crate) handle: SnapshotHandle,
}

async fn tenant(pool: &PgPool, name: &str) -> Tenant {
    let (org, team, other_team, key) = (Ulid::new(), Ulid::new(), Ulid::new(), Ulid::new());
    TenantFixture::insert_tenants(
        pool,
        &[FixtureOrg {
            id: org,
            name: format!("{name}-{org}"),
            teams: vec![
                FixtureTeam {
                    id: team,
                    name: format!("{name}-team-{team}"),
                    keys: vec![key],
                },
                FixtureTeam {
                    id: other_team,
                    name: format!("{name}-other-{other_team}"),
                    keys: Vec::new(),
                },
            ],
        }],
    )
    .await
    .unwrap();
    let org = OrgId::new(org);
    let project = GuardrailFixture::project(pool, org, team, &format!("{name}-project"))
        .await
        .unwrap();
    Tenant {
        org,
        team: TeamId::new(team),
        other_team: TeamId::new(other_team),
        project: ProjectId::new(project),
        key: ApiKeyId::new(key),
    }
}

impl GuardrailWorld {
    pub(crate) async fn new(case: &str) -> GuardrailWorld {
        GuardrailWorld::new_with(case, CapabilitySwitches::default()).await
    }

    /// A world whose snapshots pass through the capability switches, as the server's do.
    pub(crate) async fn new_with(case: &str, switches: CapabilitySwitches) -> GuardrailWorld {
        let db = TestDb::fresh(case).unwrap();
        let pool = db.pool().await.unwrap();
        let cfg = PoolsConfig {
            url: SecretValue::new(db.url()),
            read_replica_url: None,
            sizes: test_pool_sizes(),
            acquire_timeout: Duration::from_secs(5),
            analytics_statement_timeout: Duration::from_secs(30),
            admission_statement_timeout: Duration::from_secs(30),
            application_name: "litellm-test-guardrail-world".to_owned(),
            close_timeout: Duration::from_secs(30),
        };
        let pools = PgPools::connect(&cfg).await.unwrap();
        let root_user = UserId::new(Ulid::new());
        sqlx::query!(
            "INSERT INTO users (id, email, platform_role) VALUES ($1, 'root@example.test', 'platform_admin')",
            to_uuid(root_user.ulid())
        )
        .execute(&pool)
        .await
        .unwrap();
        let root = Actor {
            subject: Subject {
                caller: Caller::Session { user: root_user },
                grants: vec![RoleGrant {
                    role: Role::PlatformAdmin,
                    scope: RoleScope::Platform,
                }],
            },
            audit_id: root_user.to_string(),
        };
        let kit = LicenseKit::new(&pools, &pool, root.clone());
        let a = tenant(&pool, "alpha").await;
        let b = tenant(&pool, "beta").await;
        let group = ModelFixture::group(
            &pool,
            None,
            "shared-group",
            ModelGroupKind::Exact,
            &GroupPolicy::default(),
        )
        .await
        .unwrap();
        let endpoint = Endpoint::Url {
            base_url: Url::parse("https://example.invalid/v1").unwrap(),
        };
        let params = DeploymentParams::default();
        let deployment =
            ModelFixture::deployment(&pool, group, "openai", &endpoint, "model-one", &params)
                .await
                .unwrap();
        let other_deployment =
            ModelFixture::deployment(&pool, group, "openai", &endpoint, "model-two", &params)
                .await
                .unwrap();
        let source = AliasedSource::new(
            PgSnapshotSource::new(
                &pools,
                SecretValue::new(db.url()),
                format!("litellm-test-guardrail-listen-{}", Ulid::new()),
            ),
            AliasTable::default(),
        )
        .with_switches(switches);
        let catalog = PgCatalogStore::new(&pools, Arc::new(UlidGen));
        let (mut reloader, handle) = Reloader::new(
            source,
            catalog,
            SystemClock,
            ReloadConfig {
                check_interval: Duration::from_secs(3600),
                deadline: Duration::from_secs(120),
            },
        );
        reloader.start().await.unwrap();
        GuardrailWorld {
            db,
            pool,
            pools,
            root,
            kit,
            a,
            b,
            group,
            deployment,
            other_deployment,
            reloader,
            handle,
        }
    }

    /// Bumps every configuration scope, as the admin writes of Task 44 will, and reloads.
    pub(crate) async fn publish(&mut self) {
        let mut tx = self.pool.begin().await.unwrap();
        for scope in [
            ConfigScope::Global,
            ConfigScope::Org(self.a.org),
            ConfigScope::Org(self.b.org),
        ] {
            bump(&mut tx, &scope).await.unwrap();
        }
        tx.commit().await.unwrap();
        self.reloader.periodic_check().await.unwrap();
    }

    pub(crate) fn resolver_with(
        &self,
        policies: Arc<dyn PolicySource>,
        drivers: Arc<dyn DriverFacts>,
        draw: Arc<dyn RandomDraw>,
    ) -> GuardrailResolver {
        GuardrailResolver::new(
            self.handle.clone(),
            self.kit.runtime_gate(),
            policies,
            drivers,
            draw,
            Arc::new(litellm_infra_postgres::audit::PgAuditSink::new(&self.pools)),
        )
    }

    pub(crate) fn resolver(&self) -> GuardrailResolver {
        self.resolver_with(
            Arc::new(NoPolicySource),
            Arc::new(ManifestDrivers),
            Arc::new(OsRandom),
        )
    }

    pub(crate) async fn close(self) {
        self.pool.close().await;
        self.pools.close().await.unwrap();
    }
}
