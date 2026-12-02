//! Price overrides, cost adjustments and the estimate (plan P10; design §8.8, §8.11.4) over real
//! PostgreSQL and the embedded price catalog, with principals built directly.

use std::time::Duration;

use jiff::Timestamp;
use litellm_app::admin::failure::{AdminFailure, FieldError};
use litellm_app::admin::pricing::{
    AdjustmentDraft, CostAdjustmentPatch, EstimateRequest, PricingAdmin, RequestedVersion,
};
use litellm_app::billing::{Pricing as SettlePricing, settle_item_for_end};
use litellm_app::catalog::SnapshotPrices;
use litellm_app::config::{ReloadConfig, Reloader, SnapshotHandle};
use litellm_app::{SystemClock, UlidGen};
use litellm_domain::authz::{Caller, Role, RoleGrant, RoleScope, Subject};
use litellm_domain::billing::CallEnd;
use litellm_domain::cost::apply::PricingContext;
use litellm_domain::cost::catalog::{CatalogEntry, parse_document};
use litellm_domain::cost::meter::Meter;
use litellm_domain::cost::price::{Price, When};
use litellm_domain::cost::version::{OverridesRevision, PriceVersion};
use litellm_domain::ids::{CatalogVersionId, ModelGroupId, OperationId, OrgId, UserId};
use litellm_domain::usage::Usage;
use litellm_domain::usage::detail::UsageDetail;
use litellm_infra_catalog::embedded::EMBEDDED_PRICE_CATALOG;
use litellm_infra_postgres::admin_pricing::PgPricingAdminRepo;
use litellm_infra_postgres::catalog::PgCatalogStore;
use litellm_infra_postgres::pools::{PgPools, PoolsConfig};
use litellm_infra_postgres::pricing::PgPricingRepo;
use litellm_infra_postgres::snapshot::PgSnapshotSource;
use litellm_ports::billing::PricingRepo;
use litellm_ports::catalog::{CatalogStore, DocKind};
use litellm_ports::config::DeploymentRow;
use litellm_ports::pricing_admin::PriceOverrideRepo;
use litellm_ports::provider::{PriceLookup, ProviderId};
use litellm_ports::tenancy::Actor;
use litellm_test_suite::pg::{TestDb, test_pool_sizes};
use litellm_util::secret::SecretValue;
use rust_decimal::Decimal;
use serde_json::{Map, Value, json};
use sqlx::PgPool;
use std::sync::Arc;
use ulid::Ulid;

use super::model_rig::{Rig, deployment_draft};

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
        model_group: None,
        org: None,
        cache_prediction: None,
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
            None,
            "gpt-4o",
            fields(json!({"input_cost_per_token": 0.001, "output_cost_per_token": 0.002})),
        )
        .await
        .unwrap();
    assert_eq!(revision, before.revision + 1);
    let page = admin
        .list_overrides(&platform_viewer(), None, None, 50)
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
            None,
            "gpt-4o",
            fields(json!({"input_cost_per_token": "not a number"})),
        )
        .await
        .unwrap_err();
    assert_eq!(validation_path(&bad), "price");
    let empty = admin
        .create_override(&platform_admin(), None, "gpt-4o", Map::new())
        .await
        .unwrap_err();
    assert_eq!(validation_path(&empty), "price");
    let reserved = admin
        .create_override(
            &platform_admin(),
            None,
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
    admin
        .create_override(&root, None, "m1", price())
        .await
        .unwrap();
    let twice = admin
        .create_override(&root, None, "m1", price())
        .await
        .unwrap_err();
    assert_eq!(validation_path(&twice), "key");
    assert_eq!(
        admin
            .update_override(&root, None, "absent", price())
            .await
            .unwrap_err(),
        AdminFailure::NotFound
    );
    assert_eq!(
        admin
            .delete_override(&root, None, "absent")
            .await
            .unwrap_err(),
        AdminFailure::NotFound
    );
    // A merge keeps the fields it does not name and `null` removes one.
    admin
        .update_override(
            &root,
            None,
            "m1",
            fields(json!({"output_cost_per_token": 0.002})),
        )
        .await
        .unwrap();
    admin
        .update_override(
            &root,
            None,
            "m1",
            fields(json!({"input_cost_per_token": null})),
        )
        .await
        .unwrap();
    let page = admin.list_overrides(&root, None, None, 50).await.unwrap();
    let entry = page.items.iter().find(|e| e.key == "m1").unwrap();
    assert_eq!(entry.price, fields(json!({"output_cost_per_token": 0.002})));
    admin.delete_override(&root, None, "m1").await.unwrap();
    let page = admin.list_overrides(&root, None, None, 50).await.unwrap();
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
                    None,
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
        .list_overrides(&platform_admin(), None, None, 100)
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
            None,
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
                .create_override(&who, None, "gpt-4o", price())
                .await
                .unwrap_err(),
            AdminFailure::Forbidden
        );
        assert_eq!(
            admin
                .update_override(&who, None, "gpt-4o", price())
                .await
                .unwrap_err(),
            AdminFailure::Forbidden
        );
        assert_eq!(
            admin
                .delete_override(&who, None, "gpt-4o")
                .await
                .unwrap_err(),
            AdminFailure::Forbidden
        );
    }
    assert_eq!(
        admin
            .list_overrides(&org, None, None, 10)
            .await
            .unwrap_err(),
        AdminFailure::Forbidden
    );
    assert!(
        admin
            .list_overrides(&platform_viewer(), None, None, 10)
            .await
            .is_ok()
    );
    assert_eq!(
        revision_count(&env.pool).await,
        count,
        "no refusal wrote anything"
    );
}

// ---------------------------------------------------------------------------------------------
// Organization-scoped price overrides and cost adjustments applied at runtime (design §8.8).
// ---------------------------------------------------------------------------------------------

fn dec(raw: &str) -> Decimal {
    raw.parse().unwrap()
}

fn rig_pricing(rig: &Rig) -> Pricing {
    PricingAdmin::new(
        PgPricingAdminRepo::new(&rig.pools),
        PgPricingAdminRepo::new(&rig.pools),
        PgCatalogStore::new(&rig.pools, Arc::new(UlidGen)),
        SystemClock,
        UlidGen,
    )
}

/// The embedded catalog as the active version, as after a first start.
async fn seed_embedded_catalog(rig: &Rig) -> CatalogVersionId {
    let store = PgCatalogStore::new(&rig.pools, Arc::new(UlidGen));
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

/// The snapshot a data plane instance holds after loading the database as it is now.
async fn loaded(rig: &Rig) -> SnapshotHandle {
    let (mut reloader, handle) = Reloader::new(
        PgSnapshotSource::new(
            &rig.pools,
            SecretValue::new(rig.url()),
            format!("litellm-test-pricing-{}", Ulid::new()),
        ),
        PgCatalogStore::new(&rig.pools, Arc::new(UlidGen)),
        SystemClock,
        ReloadConfig {
            check_interval: Duration::from_secs(3600),
            deadline: Duration::from_secs(120),
        },
    );
    reloader.start().await.unwrap();
    handle
}

/// A `gpt-4o` deployment of `group`, written by `by`.
async fn gpt4o_deployment(rig: &Rig, by: &Actor, group: ModelGroupId) {
    let mut draft = deployment_draft(group, "https://unused.example.com");
    draft.upstream_model = "gpt-4o".to_owned();
    rig.models.create_deployment(by, draft).await.unwrap();
}

fn gpt4o_row(rows: &[DeploymentRow]) -> DeploymentRow {
    rows.iter()
        .find(|row| row.upstream_model == "gpt-4o")
        .unwrap()
        .clone()
}

fn input_rate(entry: &CatalogEntry) -> Decimal {
    entry
        .lowered
        .prices
        .get(&Price::online(Meter::TEXT_INPUT, When::default()))
        .unwrap()
        .per_unit()
}

fn catalog_input_rate() -> Decimal {
    let document = parse_document(EMBEDDED_PRICE_CATALOG).unwrap();
    input_rate(document.entry("gpt-4o").unwrap())
}

const CHEAP_RATES: &str =
    r#"{"input_cost_per_token": 0.0000001, "output_cost_per_token": 0.0000002}"#;

fn cheap() -> Map<String, Value> {
    fields(serde_json::from_str(CHEAP_RATES).unwrap())
}

#[tokio::test]
async fn org_admin_cannot_write_or_change_a_global_override() {
    let rig = Rig::new("pricing_org_global_refused", true).await;
    seed_embedded_catalog(&rig).await;
    let admin = rig_pricing(&rig);
    admin
        .create_override(&rig.root, None, "gpt-4o", cheap())
        .await
        .unwrap();
    let count = revision_count(&rig.pool).await;
    // An organization administrator holds the pricing permission for its own organization and
    // for nothing gateway-wide: create, change and remove of a global entry are all refused.
    assert_eq!(
        admin
            .create_override(&rig.admin_a, None, "gpt-4o-mini", cheap())
            .await
            .unwrap_err(),
        AdminFailure::Forbidden
    );
    assert_eq!(
        admin
            .update_override(&rig.admin_a, None, "gpt-4o", cheap())
            .await
            .unwrap_err(),
        AdminFailure::Forbidden
    );
    assert_eq!(
        admin
            .delete_override(&rig.admin_a, None, "gpt-4o")
            .await
            .unwrap_err(),
        AdminFailure::Forbidden
    );
    assert_eq!(
        admin
            .list_overrides(&rig.admin_a, None, None, 10)
            .await
            .unwrap_err(),
        AdminFailure::Forbidden
    );
    assert_eq!(
        revision_count(&rig.pool).await,
        count,
        "no refusal wrote anything"
    );
}

#[tokio::test]
async fn an_org_override_prices_its_own_private_deployment_and_no_other() {
    let rig = Rig::new("pricing_org_override_scope", true).await;
    let catalog = seed_embedded_catalog(&rig).await;
    let admin = rig_pricing(&rig);
    let global = rig.group(&rig.root, None, "global-gpt").await;
    let private_a = rig.group(&rig.admin_a, Some(rig.org_a), "a-gpt").await;
    let private_b = rig.group(&rig.admin_b, Some(rig.org_b), "b-gpt").await;
    gpt4o_deployment(&rig, &rig.root, global.id).await;
    gpt4o_deployment(&rig, &rig.admin_a, private_a.id).await;
    gpt4o_deployment(&rig, &rig.admin_b, private_b.id).await;
    let before = revision_count(&rig.pool).await;
    let revision = admin
        .create_override(&rig.admin_a, Some(rig.org_a), "gpt-4o", cheap())
        .await
        .unwrap();
    assert_eq!(revision_count(&rig.pool).await, before + 1);

    let handle = loaded(&rig).await;
    let snapshot = handle.load();
    let at = Timestamp::now();
    let global_row = gpt4o_row(&snapshot.global.deployments);
    let row_a = gpt4o_row(&snapshot.orgs[&rig.org_a].deployments);
    let row_b = gpt4o_row(&snapshot.orgs[&rig.org_b].deployments);
    let rate = |row: &DeploymentRow| input_rate(&snapshot.priced_entry(row, "gpt-4o", at).unwrap());
    assert_eq!(rate(&row_a), dec("0.0000001"), "its own deployment");
    assert_eq!(
        rate(&global_row),
        catalog_input_rate(),
        "a global deployment keeps the catalog price: an organization never lowers what it pays on platform models"
    );
    assert_eq!(
        rate(&row_b),
        catalog_input_rate(),
        "another organization's deployment never sees the entry"
    );
    assert_ne!(rate(&row_a), rate(&global_row));

    // The admission bound looks the price up through the same snapshot, per deployment.
    let version = PriceVersion {
        catalog,
        overrides: OverridesRevision(revision),
    };
    let prices = SnapshotPrices::new(handle.clone());
    let provider = ProviderId("openai".to_owned());
    let bound_rate = |row: &DeploymentRow| {
        input_rate(
            &prices
                .model_for(&version, row, &provider, "gpt-4o", at)
                .unwrap(),
        )
    };
    assert_eq!(bound_rate(&row_a), dec("0.0000001"));
    assert_eq!(bound_rate(&global_row), catalog_input_rate());
    assert_eq!(bound_rate(&row_b), catalog_input_rate());

    // The estimate of the organization's own administrator prices the same way.
    let own = admin
        .estimate(
            &rig.admin_a,
            EstimateRequest {
                org: Some(rig.org_a),
                ..request("gpt-4o", LATEST)
            },
        )
        .await
        .unwrap();
    let settled = snapshot.priced_entry(&row_a, "gpt-4o", at).unwrap();
    assert_eq!(
        own.breakdown.total.amount(),
        dec("0.0000001") * Decimal::from(1000) + dec("0.0000002") * Decimal::from(500)
    );
    assert_eq!(own.breakdown.total.amount(), {
        let cost = litellm_domain::cost::apply::apply(
            &settled.lowered.prices,
            &settled.lowered.adjustments,
            &usage_1000_in_500_out(),
            &PricingContext {
                at,
                explicit_cache: false,
                price_version: version,
            },
        )
        .unwrap();
        cost.total.amount()
    });
    let plain = admin
        .estimate(&rig.admin_a, request("gpt-4o", LATEST))
        .await
        .unwrap();
    assert_ne!(
        plain.breakdown.total, own.breakdown.total,
        "without the organization the estimate is the catalog's"
    );
}

#[tokio::test]
async fn another_orgs_override_is_invisible_and_never_applies() {
    let rig = Rig::new("pricing_org_override_foreign", true).await;
    seed_embedded_catalog(&rig).await;
    let admin = rig_pricing(&rig);
    let private_a = rig.group(&rig.admin_a, Some(rig.org_a), "a-gpt").await;
    let private_b = rig.group(&rig.admin_b, Some(rig.org_b), "b-gpt").await;
    gpt4o_deployment(&rig, &rig.admin_a, private_a.id).await;
    gpt4o_deployment(&rig, &rig.admin_b, private_b.id).await;
    admin
        .create_override(&rig.admin_a, Some(rig.org_a), "gpt-4o", cheap())
        .await
        .unwrap();
    let count = revision_count(&rig.pool).await;
    // Organization B's administrator addresses organization A's entries: there is nothing to see.
    assert_eq!(
        admin
            .list_overrides(&rig.admin_b, Some(rig.org_a), None, 10)
            .await
            .unwrap_err(),
        AdminFailure::NotFound
    );
    assert_eq!(
        admin
            .update_override(&rig.admin_b, Some(rig.org_a), "gpt-4o", cheap())
            .await
            .unwrap_err(),
        AdminFailure::NotFound
    );
    assert_eq!(
        admin
            .delete_override(&rig.admin_b, Some(rig.org_a), "gpt-4o")
            .await
            .unwrap_err(),
        AdminFailure::NotFound
    );
    assert_eq!(
        admin
            .create_override(&rig.admin_b, Some(rig.org_a), "gpt-4o-mini", cheap())
            .await
            .unwrap_err(),
        AdminFailure::NotFound
    );
    assert_eq!(
        admin
            .estimate(
                &rig.admin_b,
                EstimateRequest {
                    org: Some(rig.org_a),
                    ..request("gpt-4o", LATEST)
                }
            )
            .await
            .unwrap_err(),
        AdminFailure::NotFound
    );
    // Its own listing holds nothing of A's, and A sees the entry.
    assert!(
        admin
            .list_overrides(&rig.admin_b, Some(rig.org_b), None, 10)
            .await
            .unwrap()
            .items
            .is_empty()
    );
    let seen = admin
        .list_overrides(&rig.admin_a, Some(rig.org_a), None, 10)
        .await
        .unwrap();
    assert_eq!(seen.items.len(), 1);
    assert_eq!(seen.items[0].key, "gpt-4o");
    assert_eq!(
        revision_count(&rig.pool).await,
        count,
        "no refusal wrote anything"
    );

    let handle = loaded(&rig).await;
    let snapshot = handle.load();
    let row_b = gpt4o_row(&snapshot.orgs[&rig.org_b].deployments);
    assert_eq!(
        input_rate(
            &snapshot
                .priced_entry(&row_b, "gpt-4o", Timestamp::now())
                .unwrap()
        ),
        catalog_input_rate()
    );
}

#[tokio::test]
async fn an_org_override_must_name_a_model_of_its_own_private_deployments() {
    let rig = Rig::new("pricing_org_override_target", true).await;
    seed_embedded_catalog(&rig).await;
    let admin = rig_pricing(&rig);
    let global = rig.group(&rig.root, None, "global-gpt").await;
    gpt4o_deployment(&rig, &rig.root, global.id).await;
    let before = revision_count(&rig.pool).await;
    // The model exists only as a platform deployment: the organization has nothing to price.
    let refused = admin
        .create_override(&rig.admin_a, Some(rig.org_a), "gpt-4o", cheap())
        .await
        .unwrap_err();
    assert_eq!(validation_path(&refused), "key");
    // A platform administrator writing for an organization is held to the same rule.
    let refused = admin
        .create_override(&rig.root, Some(rig.org_a), "gpt-4o", cheap())
        .await
        .unwrap_err();
    assert_eq!(validation_path(&refused), "key");
    assert_eq!(revision_count(&rig.pool).await, before);
    // A member of the organization cannot write its entries.
    let private_a = rig.group(&rig.admin_a, Some(rig.org_a), "a-gpt").await;
    gpt4o_deployment(&rig, &rig.admin_a, private_a.id).await;
    assert!(matches!(
        admin
            .create_override(&rig.member, Some(rig.org_a), "gpt-4o", cheap())
            .await
            .unwrap_err(),
        AdminFailure::NotFound | AdminFailure::Forbidden
    ));
    admin
        .create_override(&rig.admin_a, Some(rig.org_a), "gpt-4o", cheap())
        .await
        .unwrap();
    // Removing the last entry leaves no empty map of the organization in the version.
    admin
        .delete_override(&rig.admin_a, Some(rig.org_a), "gpt-4o")
        .await
        .unwrap();
    let latest = PgPricingAdminRepo::new(&rig.pools).latest().await.unwrap();
    assert!(latest.content.get("org_price_overrides").is_none());
}

fn adjustment(
    provider: Option<&str>,
    group: Option<ModelGroupId>,
    margin: &str,
    discount: &str,
) -> AdjustmentDraft {
    AdjustmentDraft {
        provider: provider.map(str::to_owned),
        model_group: group,
        margin: dec(margin),
        discount: dec(discount),
        effective_from: Timestamp::now()
            .checked_sub(jiff::SignedDuration::from_secs(3600))
            .unwrap(),
        effective_to: None,
    }
}

/// What a `gpt-4o` call of 1000 input and 500 output tokens costs when settled under the
/// snapshot a data plane instance holds now, and what the estimate says for the same call.
struct Priced {
    settled: Decimal,
    estimated: Decimal,
    evidence: Option<Value>,
    estimate_adjustment: Option<String>,
}

async fn price_gpt4o_call(rig: &Rig, admin: &Pricing, group: ModelGroupId) -> Priced {
    let handle = loaded(rig).await;
    let snapshot = handle.load();
    let at = Timestamp::now();
    let row = gpt4o_row(&snapshot.global.deployments);
    let entry = snapshot.priced_entry(&row, "gpt-4o", at).unwrap();
    let version = PriceVersion {
        catalog: snapshot.global.active_catalog.as_ref().unwrap().id,
        overrides: OverridesRevision(snapshot.global.overrides_revision),
    };
    let pricing = SettlePricing {
        prices: &entry.lowered.prices,
        adjustments: &entry.lowered.adjustments,
        ctx: PricingContext {
            at,
            explicit_cache: false,
            price_version: version,
        },
    };
    let detail = UsageDetail::Llm {
        requested_group: group,
        served_group: group,
        deployment: row.id,
        provider: "openai".to_owned(),
        captured_model: None,
        usage: usage_1000_in_500_out(),
        cache_hit: false,
    };
    let item = settle_item_for_end(
        OperationId::new(Ulid::new()),
        CallEnd::CompletedWithUsage,
        detail,
        &pricing,
    )
    .unwrap();
    let estimate = admin
        .estimate(
            &member(),
            EstimateRequest {
                provider: Some("openai".to_owned()),
                at: Some(at),
                model_group: Some(group),
                ..request("gpt-4o", LATEST)
            },
        )
        .await
        .unwrap();
    Priced {
        settled: item.cost.total.amount(),
        estimated: estimate.breakdown.total.amount(),
        evidence: item.evidence,
        estimate_adjustment: estimate.adjustment.map(|markup| markup.id),
    }
}

fn applied_id(evidence: &Option<Value>) -> Option<&str> {
    evidence
        .as_ref()?
        .get("cost_adjustment")?
        .get("id")?
        .as_str()
}

#[tokio::test]
async fn a_cost_adjustment_changes_the_settled_cost_and_the_estimate_identically() {
    let rig = Rig::new("pricing_adjustment_applied", true).await;
    seed_embedded_catalog(&rig).await;
    let admin = rig_pricing(&rig);
    let group = rig.group(&rig.root, None, "global-gpt").await;
    gpt4o_deployment(&rig, &rig.root, group.id).await;

    // With no adjustment both are the base price, and the settlement records none.
    let base = price_gpt4o_call(&rig, &admin, group.id).await;
    assert!(base.settled > Decimal::ZERO);
    assert_eq!(base.settled, base.estimated);
    assert_eq!(base.evidence, None);
    assert_eq!(base.estimate_adjustment, None);

    // A margin raises both by the same amount and the settlement says which adjustment did it.
    let margin = admin
        .create_adjustment(&rig.root, adjustment(Some("openai"), None, "0.25", "0"))
        .await
        .unwrap();
    let marked_up = price_gpt4o_call(&rig, &admin, group.id).await;
    assert_eq!(marked_up.settled, base.settled * dec("1.25"));
    assert_eq!(marked_up.settled, marked_up.estimated);
    assert_eq!(
        applied_id(&marked_up.evidence),
        Some(margin.id.to_string().as_str())
    );
    assert_eq!(
        marked_up.estimate_adjustment.as_deref(),
        Some(margin.id.to_string().as_str())
    );

    // A discount lowers both.
    admin.delete_adjustment(&rig.root, margin.id).await.unwrap();
    let discount = admin
        .create_adjustment(&rig.root, adjustment(Some("openai"), None, "0", "0.5"))
        .await
        .unwrap();
    let discounted = price_gpt4o_call(&rig, &admin, group.id).await;
    assert_eq!(discounted.settled, base.settled * dec("0.5"));
    assert_eq!(discounted.settled, discounted.estimated);
    assert_eq!(
        applied_id(&discounted.evidence),
        Some(discount.id.to_string().as_str())
    );

    // Margin and discount of one adjustment compound: (1 + margin) x (1 - discount).
    admin
        .delete_adjustment(&rig.root, discount.id)
        .await
        .unwrap();
    admin
        .create_adjustment(&rig.root, adjustment(Some("openai"), None, "0.5", "0.2"))
        .await
        .unwrap();
    let both = price_gpt4o_call(&rig, &admin, group.id).await;
    assert_eq!(both.settled, base.settled * dec("1.2"));
    assert_eq!(both.settled, both.estimated);

    // The model group's own adjustment wins over the provider's; they never stack.
    admin
        .create_adjustment(&rig.root, adjustment(None, Some(group.id), "1", "0"))
        .await
        .unwrap();
    let grouped = price_gpt4o_call(&rig, &admin, group.id).await;
    assert_eq!(grouped.settled, base.settled * dec("2"));
    assert_eq!(grouped.settled, grouped.estimated);
}

#[tokio::test]
async fn a_cost_adjustment_applies_only_inside_its_interval_and_to_its_target() {
    let rig = Rig::new("pricing_adjustment_scope", true).await;
    seed_embedded_catalog(&rig).await;
    let admin = rig_pricing(&rig);
    let group = rig.group(&rig.root, None, "global-gpt").await;
    gpt4o_deployment(&rig, &rig.root, group.id).await;
    let base = price_gpt4o_call(&rig, &admin, group.id).await;
    // Not yet in force.
    let mut later = adjustment(Some("openai"), None, "1", "0");
    later.effective_from = Timestamp::now()
        .checked_add(jiff::SignedDuration::from_secs(3600))
        .unwrap();
    let pending = admin.create_adjustment(&rig.root, later).await.unwrap();
    let priced = price_gpt4o_call(&rig, &admin, group.id).await;
    assert_eq!(priced.settled, base.settled);
    assert_eq!(priced.estimated, base.estimated);
    admin
        .delete_adjustment(&rig.root, pending.id)
        .await
        .unwrap();
    // Already over.
    let mut over = adjustment(Some("openai"), None, "1", "0");
    over.effective_to = Some(
        Timestamp::now()
            .checked_sub(jiff::SignedDuration::from_secs(60))
            .unwrap(),
    );
    admin.create_adjustment(&rig.root, over).await.unwrap();
    let priced = price_gpt4o_call(&rig, &admin, group.id).await;
    assert_eq!(priced.settled, base.settled);
    assert_eq!(priced.estimated, base.estimated);
    // Another provider's adjustment does not touch this deployment.
    admin
        .create_adjustment(&rig.root, adjustment(Some("anthropic"), None, "1", "0"))
        .await
        .unwrap();
    let priced = price_gpt4o_call(&rig, &admin, group.id).await;
    assert_eq!(priced.settled, base.settled);
    assert_eq!(priced.estimated, base.estimated);
}

// ---------------------------------------------------------------------------------------------
// One pricing function for every billing path, pinned in time, estimate and settlement alike.
// ---------------------------------------------------------------------------------------------

fn total_of(entry: &CatalogEntry, at: Timestamp, version: PriceVersion) -> Decimal {
    litellm_domain::cost::apply::apply(
        &entry.lowered.prices,
        &entry.lowered.adjustments,
        &usage_1000_in_500_out(),
        &PricingContext {
            at,
            explicit_cache: false,
            price_version: version,
        },
    )
    .unwrap()
    .total
    .amount()
}

#[tokio::test]
async fn the_seeded_revision_zero_prices_reach_the_snapshot_from_startup() {
    let rig = Rig::new("pricing_revision_zero", true).await;
    seed_embedded_catalog(&rig).await;
    let handle = loaded(&rig).await;
    let snapshot = handle.load();
    assert_eq!(snapshot.global.overrides_revision, 0);
    let content = snapshot.global.price_overrides.as_ref().unwrap();
    assert!(content["model_price_overrides"]["xai/grok-imagine-image"].is_object());
    // The overlay is applied: the entry prices an image output, which the catalog row alone lacks.
    let entry = snapshot
        .catalog
        .as_ref()
        .unwrap()
        .entry("xai/grok-imagine-image")
        .unwrap();
    assert!(
        litellm_app::admin::models::family_priced(
            &entry.lowered.prices,
            litellm_domain::usage::detail::EndpointFamily::Images
        ),
        "the revision-0 output rate is laid over the catalog"
    );
}

#[tokio::test]
async fn a_call_without_a_model_group_is_adjusted_at_the_providers_level() {
    let rig = Rig::new("pricing_adjustment_provider_level", true).await;
    let catalog = seed_embedded_catalog(&rig).await;
    let admin = rig_pricing(&rig);
    admin
        .create_adjustment(&rig.root, adjustment(Some("openai"), None, "0.5", "0"))
        .await
        .unwrap();
    let group_only = admin
        .create_adjustment(
            &rig.root,
            adjustment(None, Some(ModelGroupId::new(Ulid::new())), "9", "0"),
        )
        .await;
    // A group that does not exist is refused, and must not have been adjusted for.
    assert!(group_only.is_err());
    let handle = loaded(&rig).await;
    let snapshot = handle.load();
    let at = Timestamp::now();
    let version = PriceVersion {
        catalog,
        overrides: OverridesRevision(snapshot.global.overrides_revision),
    };
    let base = total_of(
        snapshot.catalog.as_ref().unwrap().entry("gpt-4o").unwrap(),
        at,
        version,
    );
    // The shared function, as every path without a deployment calls it.
    let markup = snapshot.adjustment_for("openai", None, at);
    let entry = snapshot
        .entry_for(None, "openai", "gpt-4o", markup.clone())
        .unwrap();
    assert_eq!(total_of(&entry, at, version), base * dec("1.5"));
    assert!(snapshot.adjustment_for("anthropic", None, at).is_none());
    // The price lookup the sandbox and search paths use applies the same adjustment.
    let prices = SnapshotPrices::new(handle.clone());
    let looked = prices
        .model_at(&version, &ProviderId("openai".to_owned()), "gpt-4o", at)
        .unwrap();
    assert_eq!(total_of(&looked, at, version), base * dec("1.5"));
    assert_eq!(markup.unwrap().margin, dec("0.5"));
}

#[tokio::test]
async fn the_bound_and_the_settlement_share_one_adjustment_across_a_window_boundary() {
    let rig = Rig::new("pricing_adjustment_boundary", true).await;
    let catalog = seed_embedded_catalog(&rig).await;
    let admin = rig_pricing(&rig);
    let group = rig.group(&rig.root, None, "global-gpt").await;
    gpt4o_deployment(&rig, &rig.root, group.id).await;
    // A margin that ends one hour from now.
    let end = Timestamp::now()
        .checked_add(jiff::SignedDuration::from_secs(3600))
        .unwrap();
    let mut window = adjustment(Some("openai"), None, "1", "0");
    window.effective_to = Some(end);
    admin.create_adjustment(&rig.root, window).await.unwrap();
    let handle = loaded(&rig).await;
    let snapshot = handle.load();
    let row = gpt4o_row(&snapshot.global.deployments);
    let version = PriceVersion {
        catalog,
        overrides: OverridesRevision(snapshot.global.overrides_revision),
    };
    let admitted_at = end.checked_sub(jiff::SignedDuration::from_secs(1)).unwrap();
    let settled_at = end.checked_add(jiff::SignedDuration::from_secs(1)).unwrap();
    let provider = ProviderId("openai".to_owned());
    // The bound is taken at admission, at the instant the operation records.
    let prices = SnapshotPrices::new(handle.clone());
    let bound_entry = prices
        .model_for(&version, &row, &provider, "gpt-4o", admitted_at)
        .unwrap();
    let bound = total_of(&bound_entry, admitted_at, version);
    // The settlement resolves at the same pinned instant, not at its own time.
    let settled_pinned = total_of(
        &snapshot.priced_entry(&row, "gpt-4o", admitted_at).unwrap(),
        settled_at,
        version,
    );
    assert_eq!(settled_pinned, bound);
    // Resolving at the settlement's own time would drop the margin: the pin is what keeps the
    // settled amount within the bound.
    let unpinned = total_of(
        &snapshot.priced_entry(&row, "gpt-4o", settled_at).unwrap(),
        settled_at,
        version,
    );
    assert!(unpinned < bound);
    assert!(settled_pinned <= bound);
}

#[tokio::test]
async fn the_estimate_picks_the_adjustment_settlement_picks_for_the_served_provider() {
    let rig = Rig::new("pricing_adjustment_estimate_provider", true).await;
    seed_embedded_catalog(&rig).await;
    let admin = rig_pricing(&rig);
    let group = rig.group(&rig.root, None, "served-by-ollama").await;
    let mut draft = deployment_draft(group.id, "https://unused.example.com");
    draft.provider = "ollama".to_owned();
    draft.upstream_model = "gpt-4o".to_owned();
    rig.models
        .create_deployment(&rig.root, draft)
        .await
        .unwrap();
    // An adjustment of the provider that serves the group, not of the catalog's provider.
    let served = admin
        .create_adjustment(&rig.root, adjustment(Some("ollama"), None, "0.5", "0"))
        .await
        .unwrap();
    admin
        .create_adjustment(&rig.root, adjustment(Some("openai"), None, "3", "0"))
        .await
        .unwrap();
    let handle = loaded(&rig).await;
    let snapshot = handle.load();
    let row = snapshot.global.deployments[0].clone();
    let settled = snapshot
        .adjustment_for(&row.provider, Some(row.model_group_id), Timestamp::now())
        .unwrap();
    assert_eq!(settled.id, served.id.to_string());
    let estimate = admin
        .estimate(
            &member(),
            EstimateRequest {
                model_group: Some(group.id),
                ..request("gpt-4o", LATEST)
            },
        )
        .await
        .unwrap();
    assert_eq!(estimate.adjustment.unwrap().id, settled.id);
}

#[tokio::test]
async fn an_estimate_never_reveals_a_private_group_of_another_organization() {
    let rig = Rig::new("pricing_estimate_group_visibility", true).await;
    seed_embedded_catalog(&rig).await;
    let admin = rig_pricing(&rig);
    let private_a = rig.group(&rig.admin_a, Some(rig.org_a), "a-ollama").await;
    let mut draft = deployment_draft(private_a.id, "https://unused.example.com");
    draft.provider = "ollama".to_owned();
    draft.upstream_model = "gpt-4o".to_owned();
    rig.models
        .create_deployment(&rig.admin_a, draft)
        .await
        .unwrap();
    admin
        .create_adjustment(&rig.root, adjustment(Some("ollama"), None, "0.5", "0"))
        .await
        .unwrap();
    let ask = |actor: Actor, group: ModelGroupId| {
        let admin = &admin;
        async move {
            admin
                .estimate(
                    &actor,
                    EstimateRequest {
                        model_group: Some(group),
                        ..request("gpt-4o", LATEST)
                    },
                )
                .await
        }
    };
    let foreign = ask(rig.admin_b.clone(), private_a.id).await.unwrap_err();
    let absent = ask(rig.admin_b.clone(), ModelGroupId::new(Ulid::new()))
        .await
        .unwrap_err();
    assert!(matches!(foreign, AdminFailure::NotFound), "got {foreign:?}");
    assert!(matches!(absent, AdminFailure::NotFound), "got {absent:?}");
    let own = ask(rig.admin_a.clone(), private_a.id).await.unwrap();
    assert!(
        own.adjustment.is_some(),
        "the owner's own estimate resolves the serving provider's adjustment"
    );
}

#[tokio::test]
async fn a_margin_and_an_org_override_reach_every_pricing_seam_the_billing_paths_use() {
    let rig = Rig::new("pricing_seams_margin_and_override", true).await;
    let catalog = seed_embedded_catalog(&rig).await;
    let admin = rig_pricing(&rig);
    let private_a = rig.group(&rig.admin_a, Some(rig.org_a), "a-gpt").await;
    gpt4o_deployment(&rig, &rig.admin_a, private_a.id).await;
    admin
        .create_override(&rig.admin_a, Some(rig.org_a), "gpt-4o", cheap())
        .await
        .unwrap();
    admin
        .create_adjustment(&rig.root, adjustment(Some("openai"), None, "1", "0"))
        .await
        .unwrap();
    let handle = loaded(&rig).await;
    let snapshot = handle.load();
    let at = Timestamp::now();
    let row = gpt4o_row(&snapshot.orgs[&rig.org_a].deployments);
    let version = PriceVersion {
        catalog,
        overrides: OverridesRevision(snapshot.global.overrides_revision),
    };
    let own_rate = dec("0.0000001");
    let doubled = |entry: &CatalogEntry| total_of(entry, at, version);
    let expected = {
        let plain = snapshot.priced_entry(&row, "gpt-4o", at).unwrap();
        assert_eq!(plain.lowered.adjustments.markup().unwrap().margin, dec("1"));
        doubled(&plain)
    };
    // Deployment-bound families (jobs, batches, runs, probe, session, containers, vector stores,
    // guardrail-less service calls) price through `priced_entry`: override first, then margin.
    let bound = snapshot.priced_entry(&row, "gpt-4o", at).unwrap();
    let rate = input_rate(&bound);
    assert_eq!(rate, own_rate, "the organization's override is the rate");
    assert_eq!(doubled(&bound), expected);
    // The lookup the adapters' bounds use agrees with it, at the recorded instant.
    let prices = SnapshotPrices::new(handle.clone());
    let provider = ProviderId("openai".to_owned());
    let looked = prices
        .model_for(&version, &row, &provider, "gpt-4o", at)
        .unwrap();
    assert_eq!(doubled(&looked), expected);
    // Group-less families (guardrails, passthrough, sandbox, search, attached items) price at the
    // provider's level through `entry_for` and `model_at`: the margin applies, the organization's
    // override never does (they have no private deployment).
    let markup = snapshot.adjustment_for("openai", None, at);
    let gateway = snapshot
        .entry_for(None, "openai", "gpt-4o", markup)
        .unwrap();
    assert_eq!(
        doubled(&gateway),
        total_of(
            snapshot.catalog.as_ref().unwrap().entry("gpt-4o").unwrap(),
            at,
            version
        ) * dec("2")
    );
    let by_lookup = prices.model_at(&version, &provider, "gpt-4o", at).unwrap();
    assert_eq!(doubled(&by_lookup), doubled(&gateway));
}

#[tokio::test]
async fn a_group_less_bound_and_its_settlement_share_one_adjustment_across_a_window_boundary() {
    let rig = Rig::new("pricing_group_less_boundary", true).await;
    let catalog = seed_embedded_catalog(&rig).await;
    let admin = rig_pricing(&rig);
    let end = Timestamp::now()
        .checked_add(jiff::SignedDuration::from_secs(3600))
        .unwrap();
    let mut window = adjustment(Some("openai"), None, "1", "0");
    window.effective_to = Some(end);
    admin.create_adjustment(&rig.root, window).await.unwrap();
    let handle = loaded(&rig).await;
    let snapshot = handle.load();
    let version = PriceVersion {
        catalog,
        overrides: OverridesRevision(snapshot.global.overrides_revision),
    };
    let priced_at = end.checked_sub(jiff::SignedDuration::from_secs(1)).unwrap();
    let settled_at = end.checked_add(jiff::SignedDuration::from_secs(1)).unwrap();
    let prices = SnapshotPrices::new(handle.clone());
    let provider = ProviderId("openai".to_owned());
    let bound = total_of(
        &prices
            .model_at(&version, &provider, "gpt-4o", priced_at)
            .unwrap(),
        priced_at,
        version,
    );
    // The settlement of a passthrough call, a job poll or a guardrail resolves at the instant the
    // operation recorded, not at the time it settles.
    let at_recorded = snapshot.adjustment_for("openai", None, priced_at);
    let entry = snapshot
        .entry_for(None, "openai", "gpt-4o", at_recorded)
        .unwrap();
    assert!(total_of(&entry, settled_at, version) <= bound);
    let at_own_time = snapshot.adjustment_for("openai", None, settled_at);
    assert!(at_own_time.is_none(), "the window closed in between");
}

#[tokio::test]
async fn a_deployment_bound_lookup_prices_at_the_instant_it_is_given() {
    let rig = Rig::new("pricing_model_for_instant", true).await;
    let catalog = seed_embedded_catalog(&rig).await;
    let admin = rig_pricing(&rig);
    let private_a = rig.group(&rig.admin_a, Some(rig.org_a), "a-gpt").await;
    gpt4o_deployment(&rig, &rig.admin_a, private_a.id).await;
    let end = Timestamp::now()
        .checked_add(jiff::SignedDuration::from_secs(3600))
        .unwrap();
    let mut window = adjustment(Some("openai"), None, "1", "0");
    window.effective_to = Some(end);
    admin.create_adjustment(&rig.root, window).await.unwrap();
    let handle = loaded(&rig).await;
    let snapshot = handle.load();
    let row = gpt4o_row(&snapshot.orgs[&rig.org_a].deployments);
    let version = PriceVersion {
        catalog,
        overrides: OverridesRevision(snapshot.global.overrides_revision),
    };
    let prices = SnapshotPrices::new(handle.clone());
    let provider = ProviderId("openai".to_owned());
    let inside = end.checked_sub(jiff::SignedDuration::from_secs(1)).unwrap();
    let outside = end.checked_add(jiff::SignedDuration::from_secs(1)).unwrap();
    let priced = |at: Timestamp| {
        let entry = prices
            .model_for(&version, &row, &provider, "gpt-4o", at)
            .unwrap();
        total_of(&entry, at, version)
    };
    assert_eq!(
        priced(inside),
        priced(outside) * dec("2"),
        "the margin applies at an instant inside its window and not after it"
    );
}

mod cache_prediction {
    use litellm_app::admin::pricing::{CachePrediction, CachePredictionAsk};
    use litellm_app::inference::PromptCacheObservations;
    use litellm_domain::cache::prefix::ObservedUsage;
    use litellm_domain::ids::{DeploymentId, TeamId};
    use litellm_infra_redis::prompt_cache::RedisPromptCache;
    use litellm_infra_redis::{KeySpace, RedisClient, RedisConfig, RedisMode};
    use litellm_ports::prompt_cache::{ObservationScope, PromptCacheStore};
    use litellm_test_suite::redis::TestRedis;
    use zeroize::Zeroizing;

    use super::*;
    use crate::infra_redis::limiter::connect;

    const FINGERPRINT_KEY: [u8; 32] = [3; 32];
    const MODEL: &str = "claude-sonnet-4-5";
    /// 1000 uncached input tokens at 3e-6.
    const COLD: &str = "0.003";
    /// 200 uncached at 3e-6 and 800 cache reads at 3e-7.
    const WARM: &str = "0.00084";

    fn observations(store: Arc<dyn PromptCacheStore>) -> Arc<PromptCacheObservations> {
        Arc::new(PromptCacheObservations::with_keys(
            store,
            vec![Zeroizing::new(FINGERPRINT_KEY)],
        ))
    }

    fn body() -> Value {
        json!({
            "model": MODEL,
            "max_tokens": 64,
            "system": "You are terse.",
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "long shared context", "cache_control": {"type": "ephemeral"}},
                {"type": "text", "text": "and the question"},
            ]}],
        })
    }

    fn org_admin_of(org: OrgId) -> Actor {
        actor(vec![RoleGrant {
            role: Role::OrgAdmin,
            scope: RoleScope::Org(org),
        }])
    }

    fn now_ms() -> i64 {
        Timestamp::now().as_millisecond()
    }

    struct World {
        env: Env,
        redis: TestRedis,
        observations: Arc<PromptCacheObservations>,
        scope: ObservationScope,
    }

    async fn world(case: &str) -> World {
        let env = env(case).await;
        env.seed_catalog().await;
        let redis = TestRedis::new(case).unwrap();
        let store = Arc::new(RedisPromptCache::new(
            connect(&redis).await,
            KeySpace::new(redis.prefix()),
        ));
        World {
            env,
            redis,
            observations: observations(store),
            scope: ObservationScope {
                org: OrgId::new(Ulid::new()),
                team: TeamId::new(Ulid::new()),
                deployment: DeploymentId::new(Ulid::new()),
            },
        }
    }

    impl World {
        fn admin(&self) -> Pricing {
            pricing(&self.env).with_prompt_cache(Arc::clone(&self.observations))
        }

        fn ask(&self, team: TeamId) -> EstimateRequest {
            EstimateRequest {
                usage: Usage {
                    input_uncached: 1000,
                    ..Usage::default()
                },
                org: Some(self.scope.org),
                cache_prediction: Some(CachePredictionAsk {
                    team,
                    deployment: self.scope.deployment,
                    request: body(),
                }),
                ..request(MODEL, LATEST)
            }
        }

        /// What a settled call that wrote 800 cached tokens `age_ms` ago reports.
        async fn settle_write(&self, age_ms: i64) {
            let now = now_ms();
            self.observations
                .record(
                    &self.scope,
                    &body(),
                    ObservedUsage {
                        input_total: 1000,
                        cache_read: 0,
                        cache_write_5m: 800,
                        cache_write_1h: 0,
                    },
                    (now - age_ms, now),
                )
                .await
                .unwrap();
        }
    }

    fn total(estimate: &litellm_app::admin::pricing::Estimate) -> Decimal {
        estimate.breakdown.total.amount()
    }

    fn dec(text: &str) -> Decimal {
        text.parse().unwrap()
    }

    #[tokio::test]
    async fn no_observation_before_the_settled_call_and_a_prediction_after_it() {
        let w = world("cache_prediction_after_settle").await;
        let admin = w.admin();
        let caller = org_admin_of(w.scope.org);
        let before = admin.estimate(&caller, w.ask(w.scope.team)).await.unwrap();
        assert_eq!(
            before.cache_prediction,
            Some(CachePrediction {
                cached_tokens_expected: 0,
                expires_at_ms: None,
                deployment: w.scope.deployment,
            })
        );
        assert_eq!(total(&before), dec(COLD));

        let now = now_ms();
        w.settle_write(1_000).await;
        let after = admin.estimate(&caller, w.ask(w.scope.team)).await.unwrap();
        let prediction = after.cache_prediction.unwrap();
        assert_eq!(prediction.cached_tokens_expected, 800);
        assert_eq!(prediction.deployment, w.scope.deployment);
        let expires = prediction.expires_at_ms.unwrap();
        assert!(
            expires >= now - 1_000 + 300_000 && expires <= now_ms() + 300_000,
            "{expires}"
        );
        assert_eq!(total(&after), dec(WARM));
    }

    #[tokio::test]
    async fn an_expired_observation_predicts_nothing() {
        let w = world("cache_prediction_expiry").await;
        let admin = w.admin();
        let caller = org_admin_of(w.scope.org);
        // The 5 minute entry was written 400 s ago: it expired 100 s ago.
        w.settle_write(400_000).await;
        let estimate = admin.estimate(&caller, w.ask(w.scope.team)).await.unwrap();
        let prediction = estimate.cache_prediction.unwrap();
        assert_eq!(prediction.cached_tokens_expected, 0);
        assert_eq!(prediction.expires_at_ms, None);
        assert_eq!(total(&estimate), dec(COLD));
        // Ten seconds before its expiry it still predicts.
        w.settle_write(290_000).await;
        let estimate = admin.estimate(&caller, w.ask(w.scope.team)).await.unwrap();
        assert_eq!(
            estimate.cache_prediction.unwrap().cached_tokens_expected,
            800
        );
    }

    #[tokio::test]
    async fn another_teams_observation_is_never_used() {
        let w = world("cache_prediction_other_team").await;
        w.settle_write(1_000).await;
        let admin = w.admin();
        let caller = org_admin_of(w.scope.org);
        let other_team = TeamId::new(Ulid::new());
        let estimate = admin.estimate(&caller, w.ask(other_team)).await.unwrap();
        assert_eq!(estimate.cache_prediction.unwrap().cached_tokens_expected, 0);
        assert_eq!(total(&estimate), dec(COLD));
        // The organization is part of the scope too: another organization's observation of the
        // same team id, deployment and prompt is not this one.
        let foreign_org = OrgId::new(Ulid::new());
        let mut foreign = w.ask(w.scope.team);
        foreign.org = Some(foreign_org);
        let estimate = admin
            .estimate(&org_admin_of(foreign_org), foreign)
            .await
            .unwrap();
        assert_eq!(estimate.cache_prediction.unwrap().cached_tokens_expected, 0);
    }

    #[tokio::test]
    async fn a_caller_who_cannot_read_the_scope_gets_nothing_of_it() {
        let w = world("cache_prediction_authorization").await;
        w.settle_write(1_000).await;
        let admin = w.admin();
        // Another organization's administrator addresses this organization.
        let intruder = org_admin_of(OrgId::new(Ulid::new()));
        assert_eq!(
            admin
                .estimate(&intruder, w.ask(w.scope.team))
                .await
                .unwrap_err(),
            AdminFailure::NotFound
        );
        // A caller with no grant in the organization cannot read the team's observations.
        assert_eq!(
            admin
                .estimate(&member(), w.ask(w.scope.team))
                .await
                .unwrap_err(),
            AdminFailure::NotFound
        );
        // The prediction needs the organization the observations belong to.
        let mut without_org = w.ask(w.scope.team);
        without_org.org = None;
        let refused = admin
            .estimate(&org_admin_of(w.scope.org), without_org)
            .await
            .unwrap_err();
        assert_eq!(validation_path(&refused), "predict_cache");
    }

    #[tokio::test]
    async fn without_the_flag_the_estimate_is_unchanged() {
        let w = world("cache_prediction_flag_off").await;
        w.settle_write(1_000).await;
        let admin = w.admin();
        let caller = org_admin_of(w.scope.org);
        let mut plain = w.ask(w.scope.team);
        plain.cache_prediction = None;
        let estimate = admin.estimate(&caller, plain).await.unwrap();
        assert_eq!(estimate.cache_prediction, None);
        assert_eq!(total(&estimate), dec(COLD));
        let bare = pricing(&w.env)
            .estimate(&caller, {
                let mut plain = w.ask(w.scope.team);
                plain.cache_prediction = None;
                plain
            })
            .await
            .unwrap();
        assert_eq!(bare, estimate);
    }

    #[tokio::test]
    async fn with_redis_down_the_estimate_is_the_cold_one_without_a_prediction() {
        let mut w = world("cache_prediction_redis_down").await;
        w.settle_write(1_000).await;
        let dead = Arc::new(RedisPromptCache::new(
            RedisClient::connect_lazy(RedisConfig::new(RedisMode::Single {
                url: litellm_util::secret::SecretValue::new("redis://127.0.0.1:1".to_owned()),
            })),
            KeySpace::new(w.redis.prefix()),
        ));
        w.observations = observations(dead);
        let estimate = w
            .admin()
            .estimate(&org_admin_of(w.scope.org), w.ask(w.scope.team))
            .await
            .unwrap();
        assert_eq!(estimate.cache_prediction, None);
        assert_eq!(total(&estimate), dec(COLD));
    }

    #[tokio::test]
    async fn a_team_scoped_caller_never_reads_another_teams_observation() {
        let w = world("cache_prediction_team_scope").await;
        w.settle_write(1_000).await;
        let admin = w.admin();
        let team_a = TeamId::new(Ulid::new());
        let team_admin_of_a = actor(vec![RoleGrant {
            role: Role::TeamAdmin,
            scope: RoleScope::Team(team_a),
        }]);
        let member_of_a = actor(vec![RoleGrant {
            role: Role::Member,
            scope: RoleScope::Team(team_a),
        }]);
        // The observation belongs to the team of `w.scope`, not to team A of the caller.
        for caller in [team_admin_of_a, member_of_a] {
            assert_eq!(
                admin
                    .estimate(&caller, w.ask(w.scope.team))
                    .await
                    .unwrap_err(),
                AdminFailure::NotFound
            );
        }
    }

    #[tokio::test]
    async fn expected_cached_tokens_never_exceed_the_input_and_the_price_is_never_negative() {
        let w = world("cache_prediction_cap").await;
        // 800 cached tokens are observed; the request has only 500 input tokens.
        w.settle_write(1_000).await;
        let mut small = w.ask(w.scope.team);
        small.usage = Usage {
            input_uncached: 500,
            ..Usage::default()
        };
        let estimate = w
            .admin()
            .estimate(&org_admin_of(w.scope.org), small)
            .await
            .unwrap();
        assert_eq!(
            estimate.cache_prediction.unwrap().cached_tokens_expected,
            500
        );
        // 500 cache reads at 3e-7, nothing left uncached.
        assert_eq!(total(&estimate), dec("0.00015"));
        assert!(total(&estimate) > Decimal::ZERO);
    }
}
