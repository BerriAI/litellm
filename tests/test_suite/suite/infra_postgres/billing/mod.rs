use std::time::Duration;

use litellm_domain::cost::catalog::parse_document;
use litellm_infra_catalog::embedded::EMBEDDED_PRICE_CATALOG;
use litellm_infra_postgres::catalog::PgCatalogStore;
use litellm_infra_postgres::ids::to_uuid;
use litellm_infra_postgres::pools::{PgPools, PoolsConfig};
use litellm_ports::catalog::{CatalogStore, DocKind};
use litellm_test_suite::pg::{TestDb, test_pool_sizes};
use litellm_util::secret::SecretValue;
use sqlx::types::Uuid;

use super::bounded;

mod schema;

/// Activates the real embedded price catalog in `db` (P1 `upsert_embedded`) and returns its
/// `catalog_versions.id`, which every `billing_operations` row references.
async fn activate_embedded_catalog(db: &TestDb) -> Uuid {
    let cfg = PoolsConfig {
        url: SecretValue::new(db.url()),
        read_replica_url: None,
        sizes: test_pool_sizes(),
        acquire_timeout: Duration::from_secs(10),
        analytics_statement_timeout: Duration::from_secs(30),
        application_name: "litellm-test-billing-catalog".to_owned(),
        close_timeout: Duration::from_secs(30),
    };
    let pools = PgPools::connect(&cfg).await.unwrap();
    let doc = parse_document(EMBEDDED_PRICE_CATALOG).unwrap();
    let outcome = PgCatalogStore::new(&pools)
        .upsert_embedded(DocKind::PriceCatalog, EMBEDDED_PRICE_CATALOG, &doc)
        .await
        .unwrap();
    pools.close().await.unwrap();
    to_uuid(outcome.id.ulid())
}

fn sqlstate(err: sqlx::Error) -> Option<String> {
    err.as_database_error()
        .and_then(|e| e.code())
        .map(|c| c.into_owned())
}
