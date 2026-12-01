//! Price overrides, cost adjustments and the estimate (plan P10; design §8.8, §8.11.4) over real
//! PostgreSQL and the embedded price catalog, with principals built directly.

use std::time::Duration;

use litellm_app::admin::failure::{AdminFailure, FieldError};
use litellm_app::admin::pricing::{
    AdjustmentDraft, CostAdjustmentPatch, EstimateRequest, PricingAdmin, RequestedVersion,
};
use litellm_app::{SystemClock, UlidGen};
use litellm_domain::authz::{Caller, Role, RoleGrant, RoleScope, Subject};
use litellm_domain::cost::catalog::parse_document;
use litellm_domain::ids::{CatalogVersionId, OrgId, UserId};
use litellm_domain::usage::Usage;
use litellm_infra_catalog::embedded::EMBEDDED_PRICE_CATALOG;
use litellm_infra_postgres::admin_pricing::PgPricingAdminRepo;
use litellm_infra_postgres::catalog::PgCatalogStore;
use litellm_infra_postgres::pools::{PgPools, PoolsConfig};
use litellm_infra_postgres::pricing::PgPricingRepo;
use litellm_ports::billing::PricingRepo;
use litellm_ports::catalog::{CatalogStore, DocKind};
use litellm_ports::pricing_admin::PriceOverrideRepo;
use litellm_ports::tenancy::Actor;
use litellm_test_suite::pg::{TestDb, test_pool_sizes};
use litellm_util::secret::SecretValue;
use rust_decimal::Decimal;
use serde_json::{Map, Value, json};
use sqlx::PgPool;
use std::sync::Arc;
use ulid::Ulid;

pub(super) struct Env {
    _db: TestDb,
    pub(super) pool: PgPool,
    pub(super) pools: PgPools,
}

pub(super) async fn env(case: &str) -> Env {
    let db = TestDb::fresh(case).unwrap();
    let pool = db.pool().await.unwrap();
    let pools = PgPools::connect(&PoolsConfig {
        url: SecretValue::new(db.url()),
        read_replica_url: None,
        sizes: test_pool_sizes(),
        acquire_timeout: Duration::from_secs(5),
        analytics_statement_timeout: Duration::from_secs(30),
        admission_statement_timeout: Duration::from_secs(30),
        application_name: "litellm-test-pricing-admin".to_owned(),
        close_timeout: Duration::from_secs(30),
    })
    .await
    .unwrap();
    Env {
        _db: db,
        pool,
        pools,
    }
}

impl Env {
    pub(super) fn url(&self) -> String {
        self._db.url()
    }

    /// The embedded catalog as the active version, as after a first start.
    pub(super) async fn seed_catalog(&self) -> CatalogVersionId {
        let store = PgCatalogStore::new(&self.pools, Arc::new(UlidGen));
        let document = parse_document(EMBEDDED_PRICE_CATALOG).unwrap();
        store
            .upsert_embedded(
                DocKind::PriceCatalog,
                EMBEDDED_PRICE_CATALOG,
                &document,
                &[],
            )
            .await
            .unwrap();
        store
            .active(DocKind::PriceCatalog)
            .await
            .unwrap()
            .unwrap()
            .id
    }
}

pub(super) fn actor(grants: Vec<RoleGrant>) -> Actor {
    let user = UserId::new(Ulid::new());
    Actor {
        subject: Subject {
            caller: Caller::Session { user },
            grants,
        },
        audit_id: user.to_string(),
    }
}

pub(super) fn platform_admin() -> Actor {
    actor(vec![RoleGrant {
        role: Role::PlatformAdmin,
        scope: RoleScope::Platform,
    }])
}

pub(super) fn platform_viewer() -> Actor {
    actor(vec![RoleGrant {
        role: Role::PlatformViewer,
        scope: RoleScope::Platform,
    }])
}

pub(super) fn org_admin() -> Actor {
    actor(vec![RoleGrant {
        role: Role::OrgAdmin,
        scope: RoleScope::Org(OrgId::new(Ulid::new())),
    }])
}

pub(super) fn member() -> Actor {
    actor(Vec::new())
}

type Pricing =
    PricingAdmin<PgPricingAdminRepo, PgPricingAdminRepo, PgCatalogStore, SystemClock, UlidGen>;

fn pricing(env: &Env) -> Pricing {
    PricingAdmin::new(
        PgPricingAdminRepo::new(&env.pools),
        PgPricingAdminRepo::new(&env.pools),
        PgCatalogStore::new(&env.pools, Arc::new(UlidGen)),
        SystemClock,
        UlidGen,
    )
}

fn fields(value: Value) -> Map<String, Value> {
    value.as_object().unwrap().clone()
}

fn usage_1000_in_500_out() -> Usage {
    Usage {
        input_uncached: 1000,
        output_text: 500,
        ..Usage::default()
    }
}

fn request(model: &str, version: RequestedVersion) -> EstimateRequest {
    EstimateRequest {
        model: model.to_owned(),
        provider: None,
        usage: usage_1000_in_500_out(),
        at: None,
        version,
    }
}

const LATEST: RequestedVersion = RequestedVersion {
    catalog: None,
    overrides: None,
};

fn validation_path(failure: &AdminFailure) -> &str {
    match failure {
        AdminFailure::Validation { fields } => fields[0].path.as_str(),
        other => panic!("expected a validation failure, got {other:?}"),
    }
}

async fn revision_count(pool: &PgPool) -> i64 {
    sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM price_override_versions"#)
        .fetch_one(pool)
        .await
        .unwrap()
}

#[tokio::test]
async fn override_write_creates_the_next_revision_and_backfill_sees_it() {
    let env = env("pricing_override_revision").await;
    let admin = pricing(&env);
    let before = PgPricingAdminRepo::new(&env.pools).latest().await.unwrap();
    let revision = admin
        .create_override(
            &platform_admin(),
            "gpt-4o",
            fields(json!({"input_cost_per_token": 0.001, "output_cost_per_token": 0.002})),
        )
        .await
        .unwrap();
    assert_eq!(revision, before.revision + 1);
    let page = admin
        .list_overrides(&platform_viewer(), None, 50)
        .await
        .unwrap();
    assert_eq!(page.revision, revision);
    assert!(page.items.iter().any(|e| e.key == "gpt-4o"));
    // The earlier revision is untouched: versions are immutable.
    let old = PgPricingAdminRepo::new(&env.pools)
        .at_revision(before.revision)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(old, before.content);
    // The write is audited and the global revision moved.
    let audited = sqlx::query_scalar!(
        r#"SELECT count(*) AS "n!" FROM audit_log WHERE action = 'price_override.create' AND target_id = 'gpt-4o'"#
    )
    .fetch_one(&env.pool)
    .await
    .unwrap();
    assert_eq!(audited, 1);
    // The backfill reads the newest version and has not covered it yet.
    let latest = PgPricingRepo::new(&env.pools)
        .latest_overrides()
        .await
        .unwrap()
        .unwrap();
    assert_eq!(latest.revision, revision);
    assert!(!latest.finished);
    assert_eq!(
        latest.content["model_price_overrides"]["gpt-4o"]["input_cost_per_token"],
        json!(0.001)
    );
}

#[tokio::test]
async fn an_entry_that_does_not_lower_is_refused_and_publishes_nothing() {
    let env = env("pricing_override_invalid").await;
    let admin = pricing(&env);
    let count = revision_count(&env.pool).await;
    let bad = admin
        .create_override(
            &platform_admin(),
            "gpt-4o",
            fields(json!({"input_cost_per_token": "not a number"})),
        )
        .await
        .unwrap_err();
    assert_eq!(validation_path(&bad), "price");
    let empty = admin
        .create_override(&platform_admin(), "gpt-4o", Map::new())
        .await
        .unwrap_err();
    assert_eq!(validation_path(&empty), "price");
    let reserved = admin
        .create_override(
            &platform_admin(),
            "sandbox_profile/01",
            fields(json!({"input_cost_per_token": 0.1})),
        )
        .await
        .unwrap_err();
    assert_eq!(validation_path(&reserved), "key");
    assert_eq!(
        revision_count(&env.pool).await,
        count,
        "nothing was published"
    );
}

#[tokio::test]
async fn create_twice_conflicts_and_merge_and_remove_need_the_entry() {
    let env = env("pricing_override_lifecycle").await;
    let admin = pricing(&env);
    let root = platform_admin();
    let price = || fields(json!({"input_cost_per_token": 0.001}));
    admin.create_override(&root, "m1", price()).await.unwrap();
    let twice = admin
        .create_override(&root, "m1", price())
        .await
        .unwrap_err();
    assert_eq!(validation_path(&twice), "key");
    assert_eq!(
        admin
            .update_override(&root, "absent", price())
            .await
            .unwrap_err(),
        AdminFailure::NotFound
    );
    assert_eq!(
        admin.delete_override(&root, "absent").await.unwrap_err(),
        AdminFailure::NotFound
    );
    // A merge keeps the fields it does not name and `null` removes one.
    admin
        .update_override(&root, "m1", fields(json!({"output_cost_per_token": 0.002})))
        .await
        .unwrap();
    admin
        .update_override(&root, "m1", fields(json!({"input_cost_per_token": null})))
        .await
        .unwrap();
    let page = admin.list_overrides(&root, None, 50).await.unwrap();
    let entry = page.items.iter().find(|e| e.key == "m1").unwrap();
    assert_eq!(entry.price, fields(json!({"output_cost_per_token": 0.002})));
    admin.delete_override(&root, "m1").await.unwrap();
    let page = admin.list_overrides(&root, None, 50).await.unwrap();
    assert!(page.items.iter().all(|e| e.key != "m1"));
}

#[tokio::test]
async fn concurrent_writers_never_lose_each_others_entries() {
    let env = env("pricing_override_concurrent").await;
    let admin = Arc::new(pricing(&env));
    let before = PgPricingAdminRepo::new(&env.pools).latest().await.unwrap();
    let write = |key: &'static str| {
        let admin = Arc::clone(&admin);
        tokio::spawn(async move {
            admin
                .create_override(
                    &platform_admin(),
                    key,
                    fields(json!({"input_cost_per_token": 0.001})),
                )
                .await
                .unwrap()
        })
    };
    let (a, b) = (write("model-a"), write("model-b"));
    let mut revisions = [a.await.unwrap(), b.await.unwrap()];
    revisions.sort_unstable();
    assert_eq!(revisions, [before.revision + 1, before.revision + 2]);
    let page = admin
        .list_overrides(&platform_admin(), None, 100)
        .await
        .unwrap();
    for key in ["model-a", "model-b"] {
        assert!(page.items.iter().any(|e| e.key == key), "{key} was lost");
    }
}

#[tokio::test]
async fn estimate_does_not_write_and_honors_the_requested_price_version() {
    let env = env("pricing_estimate").await;
    let catalog = env.seed_catalog().await;
    let admin = pricing(&env);
    let base = PgPricingAdminRepo::new(&env.pools).latest().await.unwrap();
    let revision = admin
        .create_override(
            &platform_admin(),
            "gpt-4o",
            fields(json!({"input_cost_per_token": 0.001, "output_cost_per_token": 0.002})),
        )
        .await
        .unwrap();
    let counts = |pool: &PgPool| {
        let pool = pool.clone();
        async move {
            let versions = revision_count(&pool).await;
            let audits = sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM audit_log"#)
                .fetch_one(&pool)
                .await
                .unwrap();
            (versions, audits)
        }
    };
    let before = counts(&env.pool).await;
    let newest = admin
        .estimate(&member(), request("gpt-4o", LATEST))
        .await
        .unwrap();
    // 1000 input tokens at 0.001 and 500 output tokens at 0.002.
    assert_eq!(newest.breakdown.total.amount(), Decimal::from(2));
    assert_eq!(newest.price_version.overrides.0, revision);
    assert_eq!(newest.price_version.catalog, catalog);
    assert!(newest.breakdown.price_missing.is_empty());
    // The revision before the override prices the model at the catalog's rates.
    let old = admin
        .estimate(
            &member(),
            request(
                "gpt-4o",
                RequestedVersion {
                    catalog: Some(catalog),
                    overrides: Some(base.revision),
                },
            ),
        )
        .await
        .unwrap();
    assert_ne!(old.breakdown.total.amount(), Decimal::from(2));
    assert_eq!(old.price_version.overrides.0, base.revision);
    assert_eq!(
        counts(&env.pool).await,
        before,
        "an estimate writes nothing"
    );
    // A revision or catalog version that does not exist is refused.
    let missing_revision = admin
        .estimate(
            &member(),
            request(
                "gpt-4o",
                RequestedVersion {
                    catalog: None,
                    overrides: Some(revision + 100),
                },
            ),
        )
        .await
        .unwrap_err();
    assert_eq!(
        validation_path(&missing_revision),
        "price_version.overrides_revision"
    );
    let missing_catalog = admin
        .estimate(
            &member(),
            request(
                "gpt-4o",
                RequestedVersion {
                    catalog: Some(CatalogVersionId::new(Ulid::new())),
                    overrides: None,
                },
            ),
        )
        .await
        .unwrap_err();
    assert_eq!(
        validation_path(&missing_catalog),
        "price_version.catalog_version_id"
    );
}

#[tokio::test]
async fn estimate_refuses_a_model_nothing_prices() {
    let env = env("pricing_estimate_unpriced").await;
    env.seed_catalog().await;
    let admin = pricing(&env);
    let refused = admin
        .estimate(&member(), request("no-such-model-anywhere", LATEST))
        .await
        .unwrap_err();
    assert_eq!(validation_path(&refused), "model");
}

fn draft(provider: &str, margin: Decimal, from: &str, to: Option<&str>) -> AdjustmentDraft {
    AdjustmentDraft {
        provider: Some(provider.to_owned()),
        model_group: None,
        margin,
        discount: Decimal::ZERO,
        effective_from: from.parse().unwrap(),
        effective_to: to.map(|t| t.parse().unwrap()),
    }
}

#[tokio::test]
async fn cost_adjustment_is_immutable_versioned_and_platform_only() {
    let env = env("pricing_adjustment").await;
    let admin = pricing(&env);
    let root = platform_admin();
    let repo = PgPricingAdminRepo::new(&env.pools);
    let created = admin
        .create_adjustment(
            &root,
            draft("openai", Decimal::new(10, 2), "2026-01-01T00:00:00Z", None),
        )
        .await
        .unwrap();
    assert_eq!(created.version, 1);
    let latest = repo.latest().await.unwrap();
    assert_eq!(created.overrides_revision, latest.revision);
    let snapshot = |content: &Value| content["cost_adjustments"].clone();
    assert_eq!(snapshot(&latest.content).as_array().unwrap().len(), 1);
    assert_eq!(snapshot(&latest.content)[0]["margin"], json!("0.10"));
    // An update is a new version row; the one the creation published keeps its content.
    let updated = admin
        .update_adjustment(
            &root,
            created.id,
            created.version,
            CostAdjustmentPatch {
                margin: Some(Decimal::new(20, 2)),
                ..CostAdjustmentPatch::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(updated.version, 2);
    assert_eq!(updated.overrides_revision, created.overrides_revision + 1);
    let first = repo
        .at_revision(created.overrides_revision)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(snapshot(&first)[0]["margin"], json!("0.10"));
    let second = repo
        .at_revision(updated.overrides_revision)
        .await
        .unwrap()
        .unwrap();
    assert_eq!(snapshot(&second)[0]["margin"], json!("0.20"));
    // A stale version is refused.
    assert_eq!(
        admin
            .update_adjustment(
                &root,
                created.id,
                created.version,
                CostAdjustmentPatch::default()
            )
            .await
            .unwrap_err(),
        AdminFailure::VersionConflict
    );
    // Two live adjustments of one target never overlap; a different interval is fine.
    let overlap = admin
        .create_adjustment(
            &root,
            draft("openai", Decimal::new(5, 2), "2026-06-01T00:00:00Z", None),
        )
        .await
        .unwrap_err();
    assert_eq!(validation_path(&overlap), "effective_from");
    admin
        .create_adjustment(
            &root,
            draft(
                "anthropic",
                Decimal::new(5, 2),
                "2026-06-01T00:00:00Z",
                None,
            ),
        )
        .await
        .unwrap();
    // Out-of-range values never reach the table.
    let discount = AdjustmentDraft {
        discount: Decimal::ONE,
        ..draft("openai", Decimal::ZERO, "2030-01-01T00:00:00Z", None)
    };
    assert_eq!(
        admin.create_adjustment(&root, discount).await.unwrap_err(),
        AdminFailure::Validation {
            fields: vec![FieldError {
                path: "discount".to_owned(),
                reason: "must be at least 0 and below 1".to_owned()
            }]
        }
    );
    // Deleting hides the row and publishes a snapshot without it.
    admin.delete_adjustment(&root, created.id).await.unwrap();
    assert_eq!(
        admin.get_adjustment(&root, created.id).await.unwrap_err(),
        AdminFailure::NotFound
    );
    let after = repo.latest().await.unwrap();
    assert_eq!(snapshot(&after.content).as_array().unwrap().len(), 1);
    // Only the platform writes: an organization administrator and a member are refused, and
    // a platform viewer may read.
    for who in [org_admin(), member(), platform_viewer()] {
        assert_eq!(
            admin
                .create_adjustment(
                    &who,
                    draft("mistral", Decimal::ZERO, "2026-01-01T00:00:00Z", None)
                )
                .await
                .unwrap_err(),
            AdminFailure::Forbidden
        );
        assert_eq!(
            admin.delete_adjustment(&who, updated.id).await.unwrap_err(),
            AdminFailure::Forbidden
        );
    }
    assert_eq!(
        admin
            .list_adjustments(&org_admin(), None, 10)
            .await
            .unwrap_err(),
        AdminFailure::Forbidden
    );
    assert_eq!(
        admin
            .list_adjustments(&platform_viewer(), None, 10)
            .await
            .unwrap()
            .len(),
        1
    );
}

#[tokio::test]
async fn org_admin_can_estimate_but_not_write_overrides() {
    let env = env("pricing_org_admin").await;
    env.seed_catalog().await;
    let admin = pricing(&env);
    let org = org_admin();
    // Estimating is open to any signed-in caller.
    assert!(
        admin
            .estimate(&org, request("gpt-4o", LATEST))
            .await
            .is_ok()
    );
    // Overrides are one document for every tenant: an organization administrator can neither
    // write nor read it, and a platform viewer reads without writing.
    let count = revision_count(&env.pool).await;
    let price = || fields(json!({"input_cost_per_token": 0.001}));
    for who in [org_admin(), member(), platform_viewer()] {
        assert_eq!(
            admin
                .create_override(&who, "gpt-4o", price())
                .await
                .unwrap_err(),
            AdminFailure::Forbidden
        );
        assert_eq!(
            admin
                .update_override(&who, "gpt-4o", price())
                .await
                .unwrap_err(),
            AdminFailure::Forbidden
        );
        assert_eq!(
            admin.delete_override(&who, "gpt-4o").await.unwrap_err(),
            AdminFailure::Forbidden
        );
    }
    assert_eq!(
        admin.list_overrides(&org, None, 10).await.unwrap_err(),
        AdminFailure::Forbidden
    );
    assert!(
        admin
            .list_overrides(&platform_viewer(), None, 10)
            .await
            .is_ok()
    );
    assert_eq!(
        revision_count(&env.pool).await,
        count,
        "no refusal wrote anything"
    );
}
