//! `SnapshotResources` over a real configuration snapshot loaded from PostgreSQL (design §8.10.12):
//! to a user of another organization an organization's private server is indistinguishable from a
//! name nobody uses, and an anonymous caller is shown platform resources only.

use std::sync::Arc;
use std::time::Duration;

use litellm_app::SystemClock;
use litellm_app::UlidGen;
use litellm_app::config::{ReloadConfig, Reloader, SnapshotHandle};
use litellm_app::oauth::authorize::{ResourceAuth, ResourceDirectory, SnapshotResources};
use litellm_domain::ids::{EventId, McpServerId, OrgId, TeamId, UserId};
use litellm_domain::mcp::auth::UpstreamAuth;
use litellm_domain::mcp::server::{
    ApprovalStatus, McpServerDef, NetworkExposure, ProtocolPin, UpstreamTransport, Visibility,
};
use litellm_domain::mcp::session::RouteScope;
use litellm_infra_catalog::embedded::EMBEDDED_PRICE_CATALOG;
use litellm_infra_postgres::catalog::PgCatalogStore;
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::mcp_servers::PgMcpServerRepo;
use litellm_infra_postgres::pools::{PgPools, PoolsConfig};
use litellm_infra_postgres::snapshot::PgSnapshotSource;
use litellm_ports::catalog::{CatalogStore, DocKind};
use litellm_ports::mcp::McpServerRepo;
use litellm_ports::tenancy::{AuditActorKind, AuditEntry};
use litellm_test_suite::pg::{TestDb, test_pool_sizes};
use litellm_util::secret::SecretValue;
use sqlx::PgPool;
use ulid::Ulid;
use url::Url;

use crate::support::bounded;

struct Env {
    db: TestDb,
    pool: PgPool,
    pools: PgPools,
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
        application_name: "litellm-test-oauth-resources".to_owned(),
        close_timeout: Duration::from_secs(30),
    })
    .await
    .unwrap();
    Env { db, pool, pools }
}

impl Env {
    async fn org(&self, name: &str) -> OrgId {
        let id = Ulid::new();
        sqlx::query!(
            "INSERT INTO organizations (id, name) VALUES ($1, $2)",
            to_uuid(id),
            name
        )
        .execute(&self.pool)
        .await
        .unwrap();
        OrgId::new(id)
    }

    async fn team(&self, org: OrgId, name: &str) -> TeamId {
        let id = TeamId::new(Ulid::new());
        sqlx::query!(
            "INSERT INTO teams (id, org_id, name) VALUES ($1, $2, $3)",
            to_uuid(id.ulid()),
            to_uuid(org.ulid()),
            name
        )
        .execute(&self.pool)
        .await
        .unwrap();
        id
    }

    async fn user(&self) -> UserId {
        let id = UserId::new(Ulid::new());
        sqlx::query!(
            "INSERT INTO users (id, email) VALUES ($1, 'creator@example.test')",
            to_uuid(id.ulid())
        )
        .execute(&self.pool)
        .await
        .unwrap();
        id
    }

    async fn server(&self, owner: Option<OrgId>, name: &str, auth: UpstreamAuth, by: UserId) {
        let def = McpServerDef {
            owner_org: owner,
            name: name.to_owned(),
            alias: None,
            short_prefix: None,
            transport: UpstreamTransport::Http,
            url: Some(Url::parse("https://mcp.example.org/mcp").unwrap()),
            protocol: ProtocolPin::Auto,
            stdio_spec: None,
            openapi_spec: None,
            auth,
            static_headers: Default::default(),
            forward_headers: Vec::new(),
            visibility: Visibility::Granted,
            network_exposure: NetworkExposure::Public,
            approval_status: ApprovalStatus::Active,
        };
        PgMcpServerRepo::new(&self.pools)
            .create(
                &AuditEntry {
                    id: EventId::new(Ulid::new()),
                    actor_kind: AuditActorKind::System,
                    actor_id: "suite".to_owned(),
                },
                McpServerId::new(Ulid::new()),
                &def,
                litellm_domain::money::Money::ZERO,
                &litellm_ports::mcp::ServerCredentialRefs::default(),
                by,
                None,
                None,
            )
            .await
            .unwrap();
    }

    async fn snapshot(&self) -> SnapshotHandle {
        let source = PgSnapshotSource::new(
            &self.pools,
            SecretValue::new(self.db.url()),
            format!("litellm-test-oauth-resources-{}", Ulid::new()),
        );
        let catalog = PgCatalogStore::new(&self.pools, Arc::new(UlidGen));
        let doc = litellm_domain::cost::catalog::parse_document(EMBEDDED_PRICE_CATALOG).unwrap();
        catalog
            .upsert_embedded(DocKind::PriceCatalog, EMBEDDED_PRICE_CATALOG, &doc, &[])
            .await
            .unwrap();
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
        handle
    }

    async fn close(self) {
        self.pool.close().await;
        self.pools.close().await.unwrap();
        drop(self.db);
    }
}

fn server(name: &str) -> RouteScope {
    RouteScope::Server(name.to_owned())
}

#[tokio::test]
async fn an_org_private_name_looks_like_an_unused_one_to_a_user_of_another_org() {
    bounded(async {
        let e = env("oauth_resources_private_name").await;
        let (alpha, beta) = (e.org("alpha").await, e.org("beta").await);
        let (alpha_team, beta_team) = (e.team(alpha, "a").await, e.team(beta, "b").await);
        let creator = e.user().await;
        e.server(Some(alpha), "alpha_private", UpstreamAuth::None, creator)
            .await;
        e.server(None, "shared_platform", UpstreamAuth::None, creator)
            .await;
        e.server(
            None,
            "relayed_platform",
            UpstreamAuth::OauthDelegate { dcr_bridge: true },
            creator,
        )
        .await;
        let resources = SnapshotResources(e.snapshot().await);

        // A user of the owning organization sees its private server.
        assert!(resources.exists(&server("alpha_private"), &[alpha_team]));
        // A user of another organization gets the answer an unused name gets.
        assert_eq!(
            resources.exists(&server("alpha_private"), &[beta_team]),
            resources.exists(&server("nobody_uses_this"), &[beta_team]),
        );
        assert!(!resources.exists(&server("alpha_private"), &[beta_team]));
        // A user who is in no team sees platform resources only.
        assert!(!resources.exists(&server("alpha_private"), &[]));
        assert!(resources.exists(&server("shared_platform"), &[]));
        // An anonymous caller is shown platform resources only, and the private and the unused
        // name answer alike.
        assert!(!resources.public(&server("alpha_private")));
        assert_eq!(
            resources.public(&server("alpha_private")),
            resources.public(&server("nobody_uses_this"))
        );
        assert!(resources.public(&server("shared_platform")));
        // How a platform server authorizes follows its auth; a private one is never described.
        assert_eq!(
            resources.auth(&server("relayed_platform")),
            ResourceAuth::Relay
        );
        assert_eq!(
            resources.auth(&server("shared_platform")),
            ResourceAuth::Gateway
        );
        assert_eq!(
            resources.auth(&server("alpha_private")),
            ResourceAuth::Gateway
        );
        e.close().await;
    })
    .await;
}
