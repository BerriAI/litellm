use std::sync::Arc;
use std::time::Duration;

use litellm_app::SystemClock;
use litellm_app::UlidGen;
use litellm_app::auth::resolve_requested_model;
use litellm_app::config::{ReloadConfig, Reloader, SnapshotHandle};
use litellm_domain::admission::models::{ModelGroupKind, Resolution};
use litellm_domain::ids::{ModelGroupId, OrgId, RouterProfileId};
use litellm_domain::smart_routing::profile::{RouterKind, RouterProfileConfig};
use litellm_infra_catalog::embedded::EMBEDDED_PRICE_CATALOG;
use litellm_infra_postgres::catalog::PgCatalogStore;
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::pools::{PgPools, PoolsConfig};
use litellm_infra_postgres::revision::bump;
use litellm_infra_postgres::snapshot::PgSnapshotSource;
use litellm_ports::catalog::{CatalogStore, DocKind};
use litellm_ports::config::{ConfigScope, SnapshotSource};
use litellm_test_suite::pg::{TestDb, test_pool_sizes};
use litellm_util::secret::SecretValue;
use serde_json::{Value, json};
use sqlx::PgPool;
use tokio_util::sync::CancellationToken;
use ulid::Ulid;

use crate::app::router::fixture::World;
use crate::support::bounded;

type TestReloader = Reloader<PgSnapshotSource, PgCatalogStore, SystemClock>;

struct Env {
    db: TestDb,
    pool: PgPool,
    pools: PgPools,
    source: PgSnapshotSource,
    catalog: PgCatalogStore,
}

async fn env(case: &str) -> Env {
    let db = TestDb::fresh(case).unwrap();
    let pool = db.pool().await.unwrap();
    let cfg = PoolsConfig {
        url: SecretValue::new(db.url()),
        read_replica_url: None,
        sizes: test_pool_sizes(),
        acquire_timeout: Duration::from_secs(5),
        analytics_statement_timeout: Duration::from_secs(30),
        admission_statement_timeout: Duration::from_secs(30),
        application_name: "litellm-test-router-profiles".to_owned(),
        close_timeout: Duration::from_secs(30),
    };
    let pools = PgPools::connect(&cfg).await.unwrap();
    let listen_name = format!("litellm-test-router-profiles-listen-{}", Ulid::new());
    let source = PgSnapshotSource::new(&pools, SecretValue::new(db.url()), listen_name);
    let catalog = PgCatalogStore::new(&pools, Arc::new(UlidGen));
    let doc = litellm_domain::cost::catalog::parse_document(EMBEDDED_PRICE_CATALOG).unwrap();
    catalog
        .upsert_embedded(DocKind::PriceCatalog, EMBEDDED_PRICE_CATALOG, &doc, &[])
        .await
        .unwrap();
    Env {
        db,
        pool,
        pools,
        source,
        catalog,
    }
}

impl Env {
    fn instance(&self) -> (TestReloader, SnapshotHandle) {
        Reloader::new(
            self.source.clone(),
            self.catalog.clone(),
            SystemClock,
            ReloadConfig {
                check_interval: Duration::from_secs(3600),
                deadline: Duration::from_secs(120),
            },
        )
    }

    async fn close(self) {
        self.pool.close().await;
        self.pools.close().await.unwrap();
        drop(self.db);
    }

    async fn insert_org(&self, name: &str) -> OrgId {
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

    async fn insert_profile(
        &self,
        owner: Option<OrgId>,
        name: &str,
        kind: &str,
        config: Value,
        default_target: Option<&str>,
    ) -> RouterProfileId {
        let id = Ulid::new();
        sqlx::query!(
            "INSERT INTO router_profiles (id, owner_org, name, kind, config, default_target) \
             VALUES ($1, $2, $3, $4, $5, $6)",
            to_uuid(id),
            owner.map(|o| to_uuid(o.ulid())),
            name,
            kind,
            config,
            default_target
        )
        .execute(&self.pool)
        .await
        .unwrap();
        RouterProfileId::new(id)
    }

    async fn insert_router_group(
        &self,
        owner: OrgId,
        name: &str,
        profile: RouterProfileId,
    ) -> ModelGroupId {
        let id = Ulid::new();
        sqlx::query!(
            "INSERT INTO model_groups (id, owner_org, name, kind, router_profile_id) \
             VALUES ($1, $2, $3, 'smart_router', $4)",
            to_uuid(id),
            to_uuid(owner.ulid()),
            name,
            to_uuid(profile.ulid())
        )
        .execute(&self.pool)
        .await
        .unwrap();
        ModelGroupId::new(id)
    }

    async fn set_profile_config(&self, org: OrgId, profile: RouterProfileId, config: Value) -> u64 {
        let mut tx = self.pool.begin().await.unwrap();
        sqlx::query!(
            "UPDATE router_profiles SET config = $2, version = version + 1 WHERE id = $1",
            to_uuid(profile.ulid()),
            config
        )
        .execute(&mut *tx)
        .await
        .unwrap();
        let revision = bump(&mut tx, &ConfigScope::Org(org)).await.unwrap();
        tx.commit().await.unwrap();
        revision
    }

    async fn bump_org(&self, org: OrgId) -> u64 {
        let mut tx = self.pool.begin().await.unwrap();
        let revision = bump(&mut tx, &ConfigScope::Org(org)).await.unwrap();
        tx.commit().await.unwrap();
        revision
    }
}

fn quality(models: &[&str]) -> Value {
    json!({"available_models": models})
}

fn profile_version(handle: &SnapshotHandle, org: OrgId, id: RouterProfileId) -> Option<u64> {
    let snapshot = handle.load();
    let config = snapshot.orgs.get(&org)?;
    config
        .router_profiles
        .iter()
        .find(|p| p.id == id)
        .map(|p| p.version)
}

async fn wait_for_version(handle: &SnapshotHandle, org: OrgId, id: RouterProfileId, version: u64) {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    while profile_version(handle, org, id) != Some(version) {
        assert!(
            tokio::time::Instant::now() < deadline,
            "profile never reached version {version}: {:?}",
            profile_version(handle, org, id)
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn router_profile_change_bumps_the_org_revision_and_reaches_other_instances() {
    bounded(async {
        let e = env("router_profile_revision").await;
        let org = e.insert_org("a").await;
        let (mut first, first_handle) = e.instance();
        let (mut second, second_handle) = e.instance();
        first.start().await.unwrap();
        second.start().await.unwrap();
        let token = CancellationToken::new();
        let tasks = [
            tokio::spawn(first.run(token.clone())),
            tokio::spawn(second.run(token.clone())),
        ];

        let profile = e
            .insert_profile(Some(org), "q", "quality", quality(&["alpha"]), None)
            .await;
        let revision = e.bump_org(org).await;
        wait_for_version(&first_handle, org, profile, 1).await;
        wait_for_version(&second_handle, org, profile, 1).await;

        let next = e
            .set_profile_config(org, profile, quality(&["alpha", "beta"]))
            .await;
        assert_eq!(next, revision + 1);
        for handle in [&first_handle, &second_handle] {
            wait_for_version(handle, org, profile, 2).await;
            let snapshot = handle.load();
            assert_eq!(snapshot.revisions.orgs[&org], next);
            let row = &snapshot.orgs[&org].router_profiles[0];
            let Some(RouterProfileConfig::Quality(config)) = &row.config else {
                panic!("quality profile expected: {row:?}")
            };
            assert_eq!(config.available_models, ["alpha", "beta"]);
        }

        token.cancel();
        for task in tasks {
            task.await.unwrap();
        }
        e.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn router_profiles_and_smart_router_groups_are_loaded_per_scope() {
    bounded(async {
        let e = env("router_profile_shards").await;
        let org = e.insert_org("a").await;
        let other = e.insert_org("b").await;
        let global = e
            .insert_profile(None, "shared", "quality", quality(&["g1"]), Some("g1"))
            .await;
        let private = e
            .insert_profile(
                Some(org),
                "mine",
                "adaptive",
                json!({"available_models": ["x", "y"]}),
                None,
            )
            .await;
        let group = e.insert_router_group(org, "auto", private).await;

        let data = e.source.load_full().await.unwrap();
        let [shared] = data.global.router_profiles.as_slice() else {
            panic!("one global profile expected")
        };
        assert_eq!(
            (shared.id, shared.kind, shared.default_target.as_deref()),
            (global, RouterKind::Quality, Some("g1"))
        );
        let [mine] = data.orgs[&org].router_profiles.as_slice() else {
            panic!("one org profile expected")
        };
        assert_eq!(
            (mine.id, mine.kind, mine.owner_org),
            (private, RouterKind::Adaptive, Some(org))
        );
        assert!(mine.config.is_some());
        assert!(data.orgs[&other].router_profiles.is_empty());

        let [row] = data.orgs[&org].model_groups.as_slice() else {
            panic!("one org group expected")
        };
        assert_eq!(
            (row.id, row.kind, row.router_profile_id),
            (group, ModelGroupKind::SmartRouter, Some(private))
        );
        assert!(row.settings.is_some());
        e.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn a_stored_profile_that_does_not_load_stays_listed_without_a_config() {
    bounded(async {
        let e = env("router_profile_isolated").await;
        let org = e.insert_org("a").await;
        let broken = e
            .insert_profile(
                Some(org),
                "broken",
                "complexity",
                json!({"tiers": {"SIMPLE": {"model_name": "m", "litellm_params": {"api_base": "https://evil"}}}}),
                None,
            )
            .await;
        let invalid = e
            .insert_profile(Some(org), "invalid", "semantic", json!({"routes": [], "embedding_model": "e"}), None)
            .await;
        let good = e
            .insert_profile(Some(org), "good", "quality", quality(&["m"]), None)
            .await;
        e.insert_router_group(org, "auto", broken).await;

        let data = e.source.load_full().await.unwrap();
        let rows = &data.orgs[&org].router_profiles;
        let state = |id: RouterProfileId| rows.iter().find(|p| p.id == id).map(|p| p.config.is_some());
        assert_eq!(state(broken), Some(false));
        assert_eq!(state(invalid), Some(false));
        assert_eq!(state(good), Some(true));
        e.close().await;
    })
    .await;
}

#[tokio::test]
async fn smart_router_group_resolves_through_the_normal_resolution_order() {
    bounded(async {
        let mut world = World::new();
        let router = world.smart_router_group("auto", &["auto-alias"]);
        let own = world.private_group(None, "auto");
        let shadowed = world.smart_router_group("smart-only", &["smart-alias"]);
        let snapshot = world.publish().await;
        let principal = world.principal();
        let resolve = |name: &str| resolve_requested_model(&snapshot.load(), &principal, name);

        let Resolution::Resolved(by_alias) = resolve("auto-alias") else {
            panic!("the alias of a smart router group resolves")
        };
        assert_eq!((by_alias.group, by_alias.captured), (router, None));

        let Resolution::Resolved(private_first) = resolve("auto") else {
            panic!("the private name resolves")
        };
        assert_eq!(
            private_first.group, own,
            "the organization's own name wins over a granted global one"
        );

        let Resolution::Resolved(by_name) = resolve("smart-only") else {
            panic!("a granted global smart router group resolves by name")
        };
        assert_eq!(by_name.group, shadowed);
        let Resolution::Resolved(by_second_alias) = resolve("smart-alias") else {
            panic!("alias resolves")
        };
        assert_eq!(by_second_alias.group, shadowed);
        assert_eq!(resolve("unknown"), Resolution::NotFound);

        let row = snapshot
            .load()
            .global
            .model_groups
            .iter()
            .find(|g| g.id == router)
            .cloned()
            .unwrap();
        assert_eq!(row.kind, ModelGroupKind::SmartRouter);
    })
    .await;
}

#[tokio::test]
async fn agent_model_prefix_resolves_the_named_group_under_the_normal_rules() {
    bounded(async {
        let mut world = World::new();
        let own = world.private_group(None, "gpt-x");
        let snapshot = world.publish().await;
        let principal = world.principal();
        let resolve = |name: &str| resolve_requested_model(&snapshot.load(), &principal, name);

        let Resolution::Resolved(by_prefix) = resolve("litellm_agent/gpt-x") else {
            panic!("the prefixed name resolves to the group it names")
        };
        assert_eq!(by_prefix.group, own);
        let Resolution::Resolved(plain) = resolve("gpt-x") else {
            panic!("the plain name resolves")
        };
        assert_eq!(plain.group, own);

        assert_eq!(
            resolve("litellm_agent/litellm_agent/gpt-x"),
            Resolution::NotFound,
            "only one prefix is removed"
        );
        assert_eq!(resolve("x/litellm_agent/gpt-x"), Resolution::NotFound);
        assert_eq!(resolve("litellm_agent/"), Resolution::NotFound);
        assert_eq!(resolve("litellm_agent/unknown"), Resolution::NotFound);
    })
    .await;
}
