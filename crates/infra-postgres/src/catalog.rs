//! Stored catalog versions (design §8.8).

use std::sync::Arc;

use litellm_domain::cost::catalog::{CatalogDocument, MAX_CATALOG_BYTES, parse_document};
use litellm_domain::ids::CatalogVersionId;
use litellm_ports::catalog::{CatalogStore, CatalogStoreError};
use litellm_util::compress::gunzip_limited;
use sqlx::PgPool;

use crate::ids::to_uuid;
use crate::pools::PgPools;

/// Reads catalog versions through the admin pool.
#[derive(Debug, Clone)]
pub struct PgCatalogStore {
    pool: PgPool,
}

impl PgCatalogStore {
    pub fn new(pools: &PgPools) -> PgCatalogStore {
        PgCatalogStore {
            pool: pools.admin().clone(),
        }
    }
}

impl CatalogStore for PgCatalogStore {
    async fn load_document(
        &self,
        id: CatalogVersionId,
    ) -> Result<Arc<CatalogDocument>, CatalogStoreError> {
        let row = sqlx::query!(
            "SELECT content_gz, content_sha256 FROM catalog_versions WHERE id = $1",
            to_uuid(id.ulid())
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(|e| CatalogStoreError::Db(e.to_string()))?
        .ok_or(CatalogStoreError::NotFound(id))?;
        let bytes = gunzip_limited(&row.content_gz, MAX_CATALOG_BYTES)
            .map_err(|e| CatalogStoreError::Corrupt(format!("{id}: {e}")))?;
        let document =
            parse_document(&bytes).map_err(|e| CatalogStoreError::Corrupt(format!("{id}: {e}")))?;
        if document.content_sha256 != row.content_sha256 {
            return Err(CatalogStoreError::Corrupt(format!(
                "{id}: content digest {} does not match the stored digest {}",
                document.content_sha256, row.content_sha256
            )));
        }
        Ok(Arc::new(document))
    }
}
