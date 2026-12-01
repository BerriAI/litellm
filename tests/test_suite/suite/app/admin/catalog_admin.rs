//! Catalog versions of the management API (plan P10; design §8.8, §8.11.4) over real PostgreSQL,
//! the embedded price catalog and a loopback catalog server.

use std::sync::Arc;
use std::time::Duration;

use ipnet::IpNet;
use litellm_app::admin::catalog::{CatalogAdmin, RefreshOutcome};
use litellm_app::admin::failure::AdminFailure;
use litellm_app::config::{ReloadConfig, Reloader, SnapshotHandle};
use litellm_app::{SystemClock, UlidGen};
use litellm_domain::cost::catalog::{IntegrityLimits, content_sha256, parse_document};
use litellm_domain::ids::CatalogVersionId;
use litellm_infra_catalog::embedded::EMBEDDED_PRICE_CATALOG;
use litellm_infra_catalog::remote::{RefreshSourceConfig, RemoteCatalogSource, RetryPolicy};
use litellm_infra_http::{HttpClients, HttpConfig};
use litellm_infra_postgres::admin_pricing::PgCatalogAdminRepo;
use litellm_infra_postgres::catalog::PgCatalogStore;
use litellm_infra_postgres::snapshot::PgSnapshotSource;
use litellm_ports::catalog::{CatalogOrigin, CatalogStore, DocKind};
use litellm_test_suite::catalog_fixture::{
    Server, catalog_truncated_to_40, catalog_with_changed_price,
};
use litellm_util::secret::SecretValue;
use tokio_util::sync::CancellationToken;
use ulid::Ulid;

use super::pricing_admin::{Env, env, member, org_admin, platform_admin, platform_viewer};
use crate::support::bounded;

type Admin = CatalogAdmin<PgCatalogAdminRepo, PgCatalogStore, RemoteCatalogSource, UlidGen>;

fn admin(env: &Env, source: Option<RemoteCatalogSource>) -> Admin {
    CatalogAdmin::new(
        PgCatalogAdminRepo::new(&env.pools, Arc::new(UlidGen)),
        store(env),
        source,
        IntegrityLimits::default(),
        UlidGen,
    )
}

fn store(env: &Env) -> PgCatalogStore {
    PgCatalogStore::new(&env.pools, Arc::new(UlidGen))
}

fn loopback() -> Vec<IpNet> {
    vec!["127.0.0.0/8".parse().unwrap()]
}

fn remote(server: &Server, allow_private: Vec<IpNet>) -> RemoteCatalogSource {
    RemoteCatalogSource::new(
        &HttpClients::new(HttpConfig::default()).unwrap(),
        RefreshSourceConfig {
            url: server.url(),
            expected_sha256: None,
            pinned_commit: None,
            allow_private,
            max_bytes: 64 * 1024 * 1024,
            retry: RetryPolicy {
                backoff_base_seconds: 0.01,
                jitter_max_seconds: 0.0,
                max_wait: Duration::from_millis(100),
                ..RetryPolicy::default()
            },
        },
    )
    .unwrap()
}

async fn global_revision(env: &Env) -> i64 {
    sqlx::query_scalar!("SELECT revision FROM config_revision WHERE org_id IS NULL")
        .fetch_one(&env.pool)
        .await
        .unwrap()
}

async fn version_count(env: &Env) -> i64 {
    sqlx::query_scalar!(r#"SELECT count(*) AS "n!" FROM catalog_versions"#)
        .fetch_one(&env.pool)
        .await
        .unwrap()
}

async fn active_sha(env: &Env) -> String {
    store(env)
        .active(DocKind::PriceCatalog)
        .await
        .unwrap()
        .unwrap()
        .content_sha256
}

/// Stores `raw` as a version of `kind` that is not made active (another version of the kind
/// is active), and returns its id.
async fn inactive_version(env: &Env, kind: DocKind, raw: &[u8]) -> CatalogVersionId {
    let outcome = store(env)
        .upsert_embedded(kind, raw, &parse_document(raw).unwrap(), &[])
        .await
        .unwrap();
    assert!(!outcome.activated);
    outcome.id
}

async fn wait_for_catalog(handle: &SnapshotHandle, sha256: &str) {
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    loop {
        let current = handle
            .load()
            .catalog
            .as_ref()
            .map(|c| c.content_sha256.clone());
        if current.as_deref() == Some(sha256) {
            return;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "snapshot never showed catalog {sha256}: {current:?}"
        );
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
}

fn refresh_failed(failure: &AdminFailure) -> bool {
    matches!(failure, AdminFailure::InvalidRequest { reason } if reason.starts_with("catalog_refresh_failed"))
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn activate_and_rollback_bump_global_revision_and_snapshot_follows() {
    bounded(async {
        let env = env("catalog_admin_activate").await;
        let embedded_sha = content_sha256(EMBEDDED_PRICE_CATALOG);
        let first = env.seed_catalog().await;
        let changed = catalog_with_changed_price().unwrap();
        let changed_sha = content_sha256(&changed);
        let second = inactive_version(&env, DocKind::PriceCatalog, &changed).await;
        let admin = admin(&env, None);
        let root = platform_admin();
        let (mut reloader, handle) = Reloader::new(
            PgSnapshotSource::new(
                &env.pools,
                SecretValue::new(env.url()),
                format!("litellm-test-catalog-admin-{}", Ulid::new()),
            ),
            store(&env),
            SystemClock,
            ReloadConfig {
                check_interval: Duration::from_secs(3600),
                deadline: Duration::from_secs(120),
            },
        );
        reloader.start().await.unwrap();
        assert_eq!(
            handle.load().catalog.as_ref().unwrap().content_sha256,
            embedded_sha
        );
        let token = CancellationToken::new();
        let task = tokio::spawn(reloader.run(token.clone()));

        let before = global_revision(&env).await;
        admin
            .activate(&root, second, DocKind::PriceCatalog)
            .await
            .unwrap();
        assert_eq!(global_revision(&env).await, before + 1);
        assert_eq!(active_sha(&env).await, changed_sha);
        wait_for_catalog(&handle, &changed_sha).await;
        // Activating the active version changes nothing.
        admin
            .activate(&root, second, DocKind::PriceCatalog)
            .await
            .unwrap();
        assert_eq!(global_revision(&env).await, before + 1);
        // A version that is not the active one cannot be rolled back.
        assert_eq!(
            admin
                .rollback(&root, first, DocKind::PriceCatalog)
                .await
                .unwrap_err(),
            AdminFailure::VersionConflict
        );
        // Rolling back the active version restores the one active before it.
        let restored = admin
            .rollback(&root, second, DocKind::PriceCatalog)
            .await
            .unwrap();
        assert_eq!(restored, first);
        assert_eq!(global_revision(&env).await, before + 2);
        assert_eq!(active_sha(&env).await, embedded_sha);
        wait_for_catalog(&handle, &embedded_sha).await;
        assert!(
            !admin.get(&root, second).await.unwrap().is_active,
            "the rolled-back version is no longer active"
        );
        let audited = sqlx::query_scalar!(
            r#"SELECT count(*) AS "n!" FROM audit_log WHERE action IN ('catalog.activate', 'catalog.rollback')"#
        )
        .fetch_one(&env.pool)
        .await
        .unwrap();
        assert_eq!(audited, 2);
        token.cancel();
        task.await.unwrap();
    })
    .await;
}

#[tokio::test]
async fn rollback_without_an_earlier_version_is_refused() {
    let env = env("catalog_admin_no_previous").await;
    let first = env.seed_catalog().await;
    let before = global_revision(&env).await;
    assert_eq!(
        admin(&env, None)
            .rollback(&platform_admin(), first, DocKind::PriceCatalog)
            .await
            .unwrap_err(),
        AdminFailure::VersionConflict
    );
    assert_eq!(global_revision(&env).await, before);
}

#[tokio::test]
async fn cannot_activate_a_version_of_another_doc_kind() {
    let env = env("catalog_admin_kind").await;
    env.seed_catalog().await;
    let beta_raw = br#"{"anthropic": {"beta-x": "x"}}"#;
    let beta = store(&env)
        .upsert_embedded(
            DocKind::BetaHeaders,
            beta_raw,
            &parse_document(beta_raw).unwrap(),
            &[],
        )
        .await
        .unwrap()
        .id;
    let admin = admin(&env, None);
    let before = (global_revision(&env).await, active_sha(&env).await);
    let refused = admin
        .activate(&platform_admin(), beta, DocKind::PriceCatalog)
        .await
        .unwrap_err();
    assert!(
        matches!(&refused, AdminFailure::Validation { fields } if fields[0].path == "doc_kind"),
        "{refused:?}"
    );
    let rolled = admin
        .rollback(&platform_admin(), beta, DocKind::PriceCatalog)
        .await
        .unwrap_err();
    assert!(
        matches!(&rolled, AdminFailure::Validation { fields } if fields[0].path == "doc_kind"),
        "{rolled:?}"
    );
    assert_eq!(
        (global_revision(&env).await, active_sha(&env).await),
        before
    );
    // Named with its own kind it is the version that is active already.
    admin
        .activate(&platform_admin(), beta, DocKind::BetaHeaders)
        .await
        .unwrap();
    assert_eq!(global_revision(&env).await, before.0);
}

#[tokio::test]
async fn platform_only() {
    let env = env("catalog_admin_platform_only").await;
    let first = env.seed_catalog().await;
    let changed = catalog_with_changed_price().unwrap();
    let second = inactive_version(&env, DocKind::PriceCatalog, &changed).await;
    let admin = admin(&env, None);
    let before = (global_revision(&env).await, active_sha(&env).await);
    for who in [org_admin(), member()] {
        assert_eq!(
            admin.list(&who, None, None, 10).await.unwrap_err(),
            AdminFailure::Forbidden
        );
        assert_eq!(
            admin.get(&who, first).await.unwrap_err(),
            AdminFailure::Forbidden
        );
        assert_eq!(
            admin
                .activate(&who, second, DocKind::PriceCatalog)
                .await
                .unwrap_err(),
            AdminFailure::Forbidden
        );
        assert_eq!(
            admin
                .rollback(&who, first, DocKind::PriceCatalog)
                .await
                .unwrap_err(),
            AdminFailure::Forbidden
        );
        assert_eq!(
            admin.refresh(&who).await.unwrap_err(),
            AdminFailure::Forbidden
        );
    }
    // A platform viewer reads and cannot switch or refresh.
    let viewer = platform_viewer();
    assert_eq!(admin.list(&viewer, None, None, 10).await.unwrap().len(), 2);
    assert_eq!(
        admin
            .activate(&viewer, second, DocKind::PriceCatalog)
            .await
            .unwrap_err(),
        AdminFailure::Forbidden
    );
    assert_eq!(
        admin.refresh(&viewer).await.unwrap_err(),
        AdminFailure::Forbidden
    );
    assert_eq!(
        (global_revision(&env).await, active_sha(&env).await),
        before
    );
    // Listing filters by kind and pages by id.
    let page = admin
        .list(&platform_admin(), Some(DocKind::BetaHeaders), None, 10)
        .await
        .unwrap();
    assert!(page.is_empty());
    let first_page = admin
        .list(&platform_admin(), Some(DocKind::PriceCatalog), None, 1)
        .await
        .unwrap();
    let rest = admin
        .list(
            &platform_admin(),
            Some(DocKind::PriceCatalog),
            Some(first_page[0].id),
            10,
        )
        .await
        .unwrap();
    assert_eq!((first_page.len(), rest.len()), (1, 1));
    assert_ne!(first_page[0].id, rest[0].id);
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn refresh_url_goes_through_url_policy() {
    bounded(async {
        let env = env("catalog_admin_refresh_policy").await;
        env.seed_catalog().await;
        let changed = catalog_with_changed_price().unwrap();
        let server = Server::start(&changed, 0).await.unwrap();
        // The source of a gateway whose policy allows public addresses only never connects to a
        // loopback server; the active version stays.
        let sealed = admin(&env, Some(remote(&server, Vec::new())));
        let before = (global_revision(&env).await, active_sha(&env).await);
        let refused = sealed.refresh(&platform_admin()).await.unwrap_err();
        assert!(refresh_failed(&refused), "{refused:?}");
        assert_eq!(
            server.requests(),
            0,
            "the policy refused before any connection"
        );
        assert_eq!(
            (global_revision(&env).await, active_sha(&env).await),
            before
        );
        assert_eq!(version_count(&env).await, 1);
        // With the loopback range allowed the same source fetches, activates and records its URL.
        let open = admin(&env, Some(remote(&server, loopback())));
        let outcome = open.refresh(&platform_admin()).await.unwrap();
        let RefreshOutcome::Activated(id) = outcome else {
            panic!("expected an activation, got {outcome:?}");
        };
        assert_eq!(active_sha(&env).await, content_sha256(&changed));
        assert_eq!(global_revision(&env).await, before.0 + 1);
        let info = open.get(&platform_admin(), id).await.unwrap();
        assert!(info.is_active);
        assert_eq!(
            info.source,
            CatalogOrigin::Remote {
                url: server.url().to_string()
            }
        );
        // Fetching the document that is active already changes nothing.
        assert_eq!(
            open.refresh(&platform_admin()).await.unwrap(),
            RefreshOutcome::Unchanged
        );
        assert_eq!(global_revision(&env).await, before.0 + 1);
        assert_eq!(version_count(&env).await, 2);
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn refresh_failure_keeps_the_active_version() {
    bounded(async {
        let env = env("catalog_admin_refresh_failure").await;
        env.seed_catalog().await;
        let good = active_sha(&env).await;
        let before = global_revision(&env).await;
        // No source configured.
        let none = admin(&env, None)
            .refresh(&platform_admin())
            .await
            .unwrap_err();
        assert!(matches!(none, AdminFailure::InvalidRequest { .. }));
        // A document that fails the integrity limits (it shrinks the catalog to 40 entries).
        let truncated = Server::start(&catalog_truncated_to_40().unwrap(), 0)
            .await
            .unwrap();
        let shrunk = admin(&env, Some(remote(&truncated, loopback())))
            .refresh(&platform_admin())
            .await
            .unwrap_err();
        assert!(refresh_failed(&shrunk), "{shrunk:?}");
        // A source that answers 503 every time.
        let down = Server::start(EMBEDDED_PRICE_CATALOG, usize::MAX)
            .await
            .unwrap();
        let unavailable = admin(&env, Some(remote(&down, loopback())))
            .refresh(&platform_admin())
            .await
            .unwrap_err();
        assert!(refresh_failed(&unavailable), "{unavailable:?}");
        // Bytes that are not a catalog.
        let junk = Server::start(b"not json", 0).await.unwrap();
        let broken = admin(&env, Some(remote(&junk, loopback())))
            .refresh(&platform_admin())
            .await
            .unwrap_err();
        assert!(refresh_failed(&broken), "{broken:?}");
        assert_eq!(active_sha(&env).await, good);
        assert_eq!(global_revision(&env).await, before);
        assert_eq!(version_count(&env).await, 1);
    })
    .await;
}
