use std::sync::Arc;
use std::time::Duration;

use litellm_app::UlidGen;
use litellm_domain::cost::catalog::parse_document;
use litellm_domain::ids::CatalogVersionId;
use litellm_domain::ids::InstanceId;
use litellm_infra_catalog::embedded::{EMBEDDED_PRICE_CATALOG, document};
use litellm_infra_postgres::catalog::PgCatalogStore;
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::jobs::PgJobLock;
use litellm_infra_postgres::pools::{PgPools, PoolsConfig};
use litellm_infra_postgres::revision::read_all;
use litellm_infra_providers_compat::quirks::builtin_registry;
use litellm_infra_providers_compat::spec::{KnownIds, ProviderSpec};
use litellm_infra_providers_compat::validate::{SpecSet, validate};
use litellm_ports::catalog::{
    CatalogOrigin, CatalogStore, CatalogStoreError, DocKind, StoredSpec, UpsertOutcome,
    specs_sha256,
};
use litellm_ports::jobs::{JobLock, JobName};
use litellm_test_suite::pg::{TestDb, test_pool_sizes};
use litellm_util::compress::gzip;
use litellm_util::secret::SecretValue;
use sqlx::PgPool;
use ulid::Ulid;

use super::bounded;
use crate::support::catalog_without;

struct Harness {
    _db: TestDb,
    pool: PgPool,
    pools: PgPools,
    store: PgCatalogStore,
}

async fn harness(case: &str, admin_connections: u32) -> Harness {
    let db = TestDb::fresh(case).unwrap();
    let pool = db.pool().await.unwrap();
    let mut sizes = test_pool_sizes();
    sizes.admin = admin_connections;
    let cfg = PoolsConfig {
        url: SecretValue::new(db.url()),
        read_replica_url: None,
        sizes,
        acquire_timeout: Duration::from_secs(10),
        analytics_statement_timeout: Duration::from_secs(30),
        admission_statement_timeout: Duration::from_secs(30),
        application_name: "litellm-test-catalog-pools".to_owned(),
        close_timeout: Duration::from_secs(30),
    };
    let pools = PgPools::connect(&cfg).await.unwrap();
    let store = PgCatalogStore::new(&pools, Arc::new(UlidGen));
    Harness {
        _db: db,
        pool,
        pools,
        store,
    }
}

impl Harness {
    async fn close(self) {
        self.pool.close().await;
        self.pools.close().await.unwrap();
    }

    async fn upsert(&self, raw: &[u8]) -> UpsertOutcome {
        upsert(&self.store, raw).await
    }

    async fn upsert_pinned(&self, raw: &[u8], specs: &[StoredSpec]) -> UpsertOutcome {
        let doc = parse_document(raw).unwrap();
        self.store
            .upsert_embedded(DocKind::PriceCatalog, raw, &doc, specs)
            .await
            .unwrap()
    }

    async fn global_revision(&self) -> u64 {
        let mut conn = self.pool.acquire().await.unwrap();
        read_all(&mut conn).await.unwrap().global
    }

    async fn rows(&self) -> i64 {
        sqlx::query_scalar!("SELECT count(*) AS \"n!\" FROM catalog_versions")
            .fetch_one(&self.pool)
            .await
            .unwrap()
    }

    async fn active_rows(&self) -> i64 {
        sqlx::query_scalar!("SELECT count(*) AS \"n!\" FROM catalog_versions WHERE is_active")
            .fetch_one(&self.pool)
            .await
            .unwrap()
    }
}

async fn upsert(store: &PgCatalogStore, raw: &[u8]) -> UpsertOutcome {
    let doc = parse_document(raw).unwrap();
    store
        .upsert_embedded(DocKind::PriceCatalog, raw, &doc, &[])
        .await
        .unwrap()
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn embedded_upsert_is_idempotent_by_content_hash() {
    bounded(async {
        let h = harness("catalog_idempotent", 1).await;
        let first = h.upsert(EMBEDDED_PRICE_CATALOG).await;
        let second = h.upsert(EMBEDDED_PRICE_CATALOG).await;
        assert!(first.activated);
        assert_eq!(second.id, first.id);
        assert!(!second.activated);
        assert_eq!(h.rows().await, 1);
        h.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn first_upsert_activates_and_bumps_global_revision() {
    bounded(async {
        let h = harness("catalog_first_activation", 1).await;
        assert_eq!(h.global_revision().await, 0);
        assert_eq!(h.store.active(DocKind::PriceCatalog).await.unwrap(), None);

        let out = h.upsert(EMBEDDED_PRICE_CATALOG).await;
        assert!(out.activated);
        assert_eq!(h.global_revision().await, 1);

        let doc = document().unwrap();
        let active = h
            .store
            .active(DocKind::PriceCatalog)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(active.id, out.id);
        assert_eq!(active.doc_kind, DocKind::PriceCatalog);
        assert_eq!(active.content_sha256, doc.content_sha256);
        assert_eq!(usize::try_from(active.entry_count).unwrap(), doc.loaded());
        assert_eq!(active.source, CatalogOrigin::Embedded);

        let activated_at = sqlx::query_scalar!(
            "SELECT activated_at IS NOT NULL AS \"set!\" FROM catalog_versions WHERE id = $1",
            to_uuid(out.id.ulid())
        )
        .fetch_one(&h.pool)
        .await
        .unwrap();
        assert!(activated_at);

        // The second call neither activates nor bumps.
        assert!(!h.upsert(EMBEDDED_PRICE_CATALOG).await.activated);
        assert_eq!(h.global_revision().await, 1);
        h.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn different_embedded_snapshot_does_not_change_active() {
    bounded(async {
        let h = harness("catalog_other_snapshot", 1).await;
        let first = h.upsert(EMBEDDED_PRICE_CATALOG).await;
        let other = h.upsert(&catalog_without("gpt-4o")).await;
        assert_ne!(other.id, first.id);
        assert!(!other.activated);
        assert_eq!(h.rows().await, 2);
        assert_eq!(h.active_rows().await, 1);
        assert_eq!(h.global_revision().await, 1);
        let active = h
            .store
            .active(DocKind::PriceCatalog)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(active.id, first.id);
        h.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn active_document_round_trips() {
    bounded(async {
        let h = harness("catalog_round_trip", 1).await;
        h.upsert(EMBEDDED_PRICE_CATALOG).await;
        let active = h
            .store
            .active(DocKind::PriceCatalog)
            .await
            .unwrap()
            .unwrap();
        let loaded = h.store.load_document(active.id).await.unwrap();
        let embedded = document().unwrap();
        assert_eq!(loaded.content_sha256, embedded.content_sha256);
        assert_eq!(loaded.loaded(), embedded.loaded());
        assert_eq!(loaded.report, embedded.report);
        assert!(loaded.entry("claude-haiku-4-5").is_some());
        h.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn at_most_one_active_per_kind() {
    bounded(async {
        let h = harness("catalog_one_active", 1).await;
        h.upsert(EMBEDDED_PRICE_CATALOG).await;
        let other = h.upsert(&catalog_without("gpt-4o")).await;
        let err = sqlx::query!(
            "UPDATE catalog_versions SET is_active = true WHERE id = $1",
            to_uuid(other.id.ulid())
        )
        .execute(&h.pool)
        .await
        .unwrap_err();
        let code = err.as_database_error().and_then(|e| e.code());
        assert_eq!(code.as_deref(), Some("23505"), "{err}");
        assert_eq!(h.active_rows().await, 1);
        h.close().await;
    })
    .await;
}

async fn overwrite_content(h: &Harness, id: CatalogVersionId, content_gz: Vec<u8>) {
    sqlx::query!(
        "UPDATE catalog_versions SET content_gz = $2 WHERE id = $1",
        to_uuid(id.ulid()),
        content_gz
    )
    .execute(&h.pool)
    .await
    .unwrap();
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn corrupt_stored_content_is_detected() {
    bounded(async {
        let h = harness("catalog_corrupt", 1).await;
        let out = h.upsert(EMBEDDED_PRICE_CATALOG).await;

        // A valid catalog whose digest differs from the recorded one.
        overwrite_content(&h, out.id, gzip(&catalog_without("gpt-4o")).unwrap()).await;
        let err = h.store.load_document(out.id).await.unwrap_err();
        assert!(
            matches!(&err, CatalogStoreError::Corrupt(m) if m.contains("digest")),
            "{err}"
        );

        // Bytes that are not gzip at all.
        overwrite_content(&h, out.id, b"not gzip".to_vec()).await;
        let err = h.store.load_document(out.id).await.unwrap_err();
        assert!(matches!(err, CatalogStoreError::Corrupt(_)), "{err}");
        h.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn concurrent_first_upserts_activate_exactly_once() {
    bounded(async {
        let h = harness("catalog_concurrent_first", 2).await;
        assert_eq!(h.global_revision().await, 0);
        let derived = catalog_without("gpt-4o");
        let (a, b) = tokio::join!(
            upsert(&h.store, EMBEDDED_PRICE_CATALOG),
            upsert(&h.store, &derived)
        );
        assert_ne!(a.id, b.id);
        assert_eq!(usize::from(a.activated) + usize::from(b.activated), 1);
        let winner = if a.activated { a.id } else { b.id };
        let active = h
            .store
            .active(DocKind::PriceCatalog)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(active.id, winner);
        assert_eq!(h.rows().await, 2);
        assert_eq!(h.active_rows().await, 1);
        assert_eq!(h.global_revision().await, 1);
        h.close().await;
    })
    .await;
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn upsert_rejects_raw_bytes_that_do_not_match_the_document() {
    bounded(async {
        let h = harness("catalog_digest_mismatch", 1).await;
        // A document parsed from catalog A, stored together with the bytes of catalog B.
        let doc_a = parse_document(EMBEDDED_PRICE_CATALOG).unwrap();
        let raw_b = catalog_without("gpt-4o");
        let err = h
            .store
            .upsert_embedded(DocKind::PriceCatalog, &raw_b, &doc_a, &[])
            .await
            .unwrap_err();
        assert_eq!(err, CatalogStoreError::Mismatch);
        assert_eq!(h.rows().await, 0);
        assert_eq!(h.global_revision().await, 0);
        h.close().await;
    })
    .await;
}

const SPEC_LEASE_JOB: JobName = JobName("catalog_refresh");

/// `specs` with `id`'s text edited by `from -> to`, its hash recomputed by the validator.
fn with_edited_spec(specs: &[StoredSpec], id: &str, from: &str, to: &str) -> Vec<StoredSpec> {
    specs
        .iter()
        .map(|spec| {
            if spec.spec_id != id {
                return spec.clone();
            }
            assert!(spec.content.contains(from), "{id} lacks {from:?}");
            let content = spec.content.replacen(from, to, 1);
            let parsed = ProviderSpec::from_toml(&content).unwrap();
            let valid = validate(parsed, &KnownIds::default(), &[], builtin_registry()).unwrap();
            StoredSpec {
                spec_id: spec.spec_id.clone(),
                spec_hash: valid.hash(),
                content,
            }
        })
        .collect()
}

#[tokio::test]
#[serial_test::serial(pg_heavy)]
async fn catalog_activation_pins_specs() {
    bounded(async {
        let h = harness("catalog_pins_specs", 2).await;
        let builtin = SpecSet::builtin(&litellm_infra_providers_openai::adapter::TOKENIZERS, &litellm_infra_providers_openai::QUIRKS).unwrap();
        let specs = builtin.stored();
        assert_eq!(specs.len(), litellm_infra_providers_compat::BUILTIN_SPECS.len());

        let first = h.upsert_pinned(EMBEDDED_PRICE_CATALOG, &specs).await;
        assert!(first.activated);
        let pinned = h.store.specs_of(first.id).await.unwrap();
        assert_eq!(pinned, specs);
        for spec in &pinned {
            let parsed = ProviderSpec::from_toml(&spec.content).unwrap();
            let registry = if builtin_registry().contains_key(spec.spec_id.as_str()) {
                builtin_registry()
            } else {
                &litellm_infra_providers_openai::QUIRKS
            };
            let tokenizers = litellm_infra_providers_openai::adapter::TOKENIZERS;
            let valid = validate(parsed, &KnownIds::default(), &tokenizers, registry).unwrap();
            assert_eq!(spec.spec_hash, valid.hash(), "{}", spec.spec_id);
            assert_eq!(spec.spec_hash, builtin.get(&spec.spec_id).unwrap().hash());
        }
        let stored_hashes = sqlx::query_scalar!(
            "SELECT spec_hash FROM catalog_provider_specs WHERE catalog_version_id = $1 ORDER BY spec_id",
            to_uuid(first.id.ulid())
        )
        .fetch_all(&h.pool)
        .await
        .unwrap();
        let expected: Vec<String> = specs.iter().map(|s| hex::encode(s.spec_hash)).collect();
        assert_eq!(stored_hashes, expected, "hashes are stored as lowercase hex");
        let active = h.store.active(DocKind::PriceCatalog).await.unwrap().unwrap();
        assert_eq!(active.specs_sha256, specs_sha256(&specs));

        let again = h.upsert_pinned(EMBEDDED_PRICE_CATALOG, &specs).await;
        assert_eq!((again.id, again.activated), (first.id, false), "same document and specs");
        assert_eq!(h.global_revision().await, 1);

        let changed = with_edited_spec(
            &specs,
            "deepseek",
            "proven_zero = [400, 401, 402, 422, 429]",
            "proven_zero = [400, 401, 402, 429]",
        );
        let other_raw = catalog_without("gpt-4o");
        let other = h.upsert_pinned(&other_raw, &changed).await;
        assert!(other.activated, "a spec change re-pins the active version");
        assert_ne!(other.id, first.id);
        let active = h.store.active(DocKind::PriceCatalog).await.unwrap().unwrap();
        assert_eq!(active.id, other.id);
        assert_eq!(
            active.content_sha256,
            document().unwrap().content_sha256,
            "the active document is kept; only its specs change"
        );
        assert_eq!(active.specs_sha256, specs_sha256(&changed));
        assert_eq!(h.store.specs_of(other.id).await.unwrap(), changed);
        assert_eq!(h.store.specs_of(first.id).await.unwrap(), pinned, "the earlier version keeps its specs");
        assert_eq!(h.global_revision().await, 2);
        assert_eq!(h.active_rows().await, 1);
        assert_eq!(h.rows().await, 3, "first, the other document, and the re-pinned first document");

        let lock = PgJobLock::connect(
            &SecretValue::new(h._db.url()),
            InstanceId::new(Ulid::new()),
            &h.pools,
            Duration::from_millis(200),
        )
        .await
        .unwrap();
        let lease = lock.try_acquire(SPEC_LEASE_JOB).await.unwrap().unwrap();
        let doc = parse_document(&other_raw).unwrap();
        let url = "http://127.0.0.1/catalog.json";
        let remote = h
            .store
            .insert_and_activate(&lease, DocKind::PriceCatalog, &other_raw, &doc, url, &specs)
            .await
            .unwrap();
        assert_ne!(remote, other.id);
        assert_eq!(h.store.specs_of(remote).await.unwrap(), specs);
        let same = h
            .store
            .insert_and_activate(&lease, DocKind::PriceCatalog, &other_raw, &doc, url, &specs)
            .await
            .unwrap();
        assert_eq!(same, remote, "the same document and specs reuse the version");
        assert_eq!(h.global_revision().await, 3);
        lock.close().await;
        h.close().await;
    })
    .await;
}
