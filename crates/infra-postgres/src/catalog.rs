//! Stored catalog versions (design §8.8).

use std::sync::Arc;

use litellm_domain::cost::catalog::{
    CatalogDocument, MAX_CATALOG_BYTES, content_sha256, parse_document,
};
use litellm_domain::ids::CatalogVersionId;
use litellm_ports::catalog::{
    CatalogOrigin, CatalogStore, CatalogStoreError, CatalogVersionMeta, DocKind, StoredSpec,
    UpsertOutcome,
};
use litellm_ports::clock::IdGen;
use litellm_ports::config::ConfigScope;
use litellm_ports::jobs::LeaderLease;
use litellm_util::compress::{gunzip_limited, gzip};
use sqlx::{PgConnection, PgPool};

use crate::ids::{from_uuid, to_uuid, ts_to_micros};
use crate::jobs::fence;
use crate::pools::PgPools;
use crate::revision::bump;

/// Reads catalog versions through the admin pool; new version ids come from `ids` (D5).
#[derive(Clone)]
pub struct PgCatalogStore {
    pool: PgPool,
    ids: Arc<dyn IdGen>,
}

impl std::fmt::Debug for PgCatalogStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PgCatalogStore").finish_non_exhaustive()
    }
}

impl PgCatalogStore {
    pub fn new(pools: &PgPools, ids: Arc<dyn IdGen>) -> PgCatalogStore {
        PgCatalogStore {
            pool: pools.admin().clone(),
            ids,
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

    async fn upsert_embedded(
        &self,
        kind: DocKind,
        raw: &[u8],
        doc: &CatalogDocument,
        specs: &[StoredSpec],
    ) -> Result<UpsertOutcome, CatalogStoreError> {
        let encoded = EncodedVersion::new(raw, doc)?;
        let mut tx = self.pool.begin().await.map_err(db)?;
        lock_global_revision(&mut tx).await?;
        let id = insert_version(&mut tx, &*self.ids, kind, &encoded, doc, None).await?;
        let has_active = sqlx::query_scalar!(
            "SELECT EXISTS (SELECT 1 FROM catalog_versions \
             WHERE doc_kind = $1 AND is_active) AS \"present!\"",
            kind_name(kind)
        )
        .fetch_one(&mut *tx)
        .await
        .map_err(db)?;
        if !has_active {
            mark_active(&mut tx, id).await?;
            pin_specs(&mut tx, id, specs).await?;
            bump(&mut tx, &ConfigScope::Global)
                .await
                .map_err(|e| CatalogStoreError::Db(e.to_string()))?;
        }
        tx.commit().await.map_err(db)?;
        Ok(UpsertOutcome {
            id: CatalogVersionId::new(from_uuid(id)),
            activated: !has_active,
        })
    }

    async fn active(&self, kind: DocKind) -> Result<Option<CatalogVersionMeta>, CatalogStoreError> {
        let mut conn = self.pool.acquire().await.map_err(db)?;
        fetch_active_meta(&mut conn, kind).await
    }

    async fn insert_and_activate(
        &self,
        lease: &LeaderLease,
        kind: DocKind,
        raw: &[u8],
        doc: &CatalogDocument,
        url: &str,
        specs: &[StoredSpec],
    ) -> Result<CatalogVersionId, CatalogStoreError> {
        let encoded = EncodedVersion::new(raw, doc)?;
        let mut tx = self.pool.begin().await.map_err(db)?;
        fence(&mut tx, lease)
            .await
            .map_err(CatalogStoreError::Fenced)?;
        lock_global_revision(&mut tx).await?;
        let id = insert_version(&mut tx, &*self.ids, kind, &encoded, doc, Some(url)).await?;
        let active = sqlx::query_scalar!(
            "SELECT id FROM catalog_versions WHERE doc_kind = $1 AND is_active",
            kind_name(kind)
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(db)?;
        if active != Some(id) {
            sqlx::query!(
                "UPDATE catalog_versions SET is_active = false WHERE doc_kind = $1 AND is_active",
                kind_name(kind)
            )
            .execute(&mut *tx)
            .await
            .map_err(db)?;
            mark_active(&mut tx, id).await?;
            bump(&mut tx, &ConfigScope::Global)
                .await
                .map_err(|e| CatalogStoreError::Db(e.to_string()))?;
        }
        pin_specs(&mut tx, id, specs).await?;
        tx.commit().await.map_err(db)?;
        Ok(CatalogVersionId::new(from_uuid(id)))
    }

    async fn specs_of(
        &self,
        version: CatalogVersionId,
    ) -> Result<Vec<StoredSpec>, CatalogStoreError> {
        let rows = sqlx::query!(
            "SELECT spec_id, spec_hash, content FROM catalog_provider_specs \
             WHERE catalog_version_id = $1 ORDER BY spec_id",
            to_uuid(version.ulid())
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?;
        rows.into_iter()
            .map(|r| {
                let mut spec_hash = [0u8; 32];
                hex::decode_to_slice(&r.spec_hash, &mut spec_hash).map_err(|e| {
                    CatalogStoreError::Corrupt(format!("{version}: spec `{}` hash: {e}", r.spec_id))
                })?;
                Ok(StoredSpec {
                    spec_id: r.spec_id,
                    spec_hash,
                    content: r.content,
                })
            })
            .collect()
    }
}

/// Pins `specs` to version `id`; a spec already pinned to it keeps its row (D28: a version's spec
/// contract never changes).
async fn pin_specs(
    conn: &mut PgConnection,
    id: uuid::Uuid,
    specs: &[StoredSpec],
) -> Result<(), CatalogStoreError> {
    for spec in specs {
        sqlx::query!(
            "INSERT INTO catalog_provider_specs (catalog_version_id, spec_id, spec_hash, content) \
             VALUES ($1, $2, $3, $4) ON CONFLICT (catalog_version_id, spec_id) DO NOTHING",
            id,
            spec.spec_id,
            hex::encode(spec.spec_hash),
            spec.content
        )
        .execute(&mut *conn)
        .await
        .map_err(db)?;
    }
    Ok(())
}

/// Makes version `id` active, stamping the app-side time as epoch microseconds.
async fn mark_active(conn: &mut PgConnection, id: uuid::Uuid) -> Result<(), CatalogStoreError> {
    sqlx::query!(
        "UPDATE catalog_versions SET is_active = true, \
         activated_at = timestamptz 'epoch' + $2::bigint * interval '1 microsecond' \
         WHERE id = $1",
        id,
        ts_to_micros(jiff::Timestamp::now())
    )
    .execute(conn)
    .await
    .map_err(db)?;
    Ok(())
}

/// A catalog document prepared for storage.
struct EncodedVersion {
    content_gz: Vec<u8>,
    entry_count: i32,
    load_report: serde_json::Value,
}

impl EncodedVersion {
    /// Checks that `raw` is the document `doc` was parsed from, then compresses and encodes it.
    fn new(raw: &[u8], doc: &CatalogDocument) -> Result<Self, CatalogStoreError> {
        if content_sha256(raw) != doc.content_sha256 {
            return Err(CatalogStoreError::Mismatch);
        }
        let content_gz = gzip(raw)
            .map_err(|e| CatalogStoreError::Encode(format!("cannot compress catalog: {e}")))?;
        let entry_count = i32::try_from(doc.loaded())
            .map_err(|_| CatalogStoreError::Encode("entry count exceeds i32".to_owned()))?;
        let load_report = serde_json::to_value(&doc.report)
            .map_err(|e| CatalogStoreError::Encode(format!("cannot encode load report: {e}")))?;
        Ok(Self {
            content_gz,
            entry_count,
            load_report,
        })
    }
}

/// Serializes concurrent activations: a second transaction waits here and then sees the first
/// one's active row instead of hitting `catalog_versions_one_active`.
async fn lock_global_revision(conn: &mut PgConnection) -> Result<(), CatalogStoreError> {
    sqlx::query_scalar!("SELECT revision FROM config_revision WHERE org_id IS NULL FOR UPDATE")
        .fetch_one(conn)
        .await
        .map_err(db)?;
    Ok(())
}

/// Inserts the version keyed by its digest (an existing row is kept as is) and returns its id.
/// `url` is the remote source; `None` stores an embedded version.
async fn insert_version(
    conn: &mut PgConnection,
    ids: &dyn IdGen,
    kind: DocKind,
    encoded: &EncodedVersion,
    doc: &CatalogDocument,
    url: Option<&str>,
) -> Result<uuid::Uuid, CatalogStoreError> {
    let source = if url.is_some() { "remote" } else { "embedded" };
    sqlx::query!(
        "INSERT INTO catalog_versions \
         (id, doc_kind, content_sha256, content_gz, entry_count, load_report, source, source_url) \
         VALUES ($1, $2, $3, $4, $5, $6, $7, $8) \
         ON CONFLICT (doc_kind, content_sha256) DO NOTHING",
        to_uuid(ids.ulid()),
        kind_name(kind),
        doc.content_sha256,
        encoded.content_gz,
        encoded.entry_count,
        encoded.load_report,
        source,
        url
    )
    .execute(&mut *conn)
    .await
    .map_err(db)?;
    sqlx::query_scalar!(
        "SELECT id FROM catalog_versions WHERE doc_kind = $1 AND content_sha256 = $2",
        kind_name(kind),
        doc.content_sha256
    )
    .fetch_one(conn)
    .await
    .map_err(db)
}

/// The active version of `kind` on `conn`; shared by [`CatalogStore::active`] and the snapshot
/// loader so the row mapping exists once.
pub(crate) async fn fetch_active_meta(
    conn: &mut PgConnection,
    kind: DocKind,
) -> Result<Option<CatalogVersionMeta>, CatalogStoreError> {
    let row = sqlx::query!(
        "SELECT id, content_sha256, entry_count, source, source_url FROM catalog_versions \
         WHERE doc_kind = $1 AND is_active",
        kind_name(kind)
    )
    .fetch_optional(conn)
    .await
    .map_err(db)?;
    row.map(|r| {
        let id = CatalogVersionId::new(from_uuid(r.id));
        let source = match (r.source.as_str(), r.source_url) {
            ("embedded", None) => CatalogOrigin::Embedded,
            ("remote", Some(url)) => CatalogOrigin::Remote { url },
            (other, _) => {
                return Err(CatalogStoreError::Corrupt(format!(
                    "{id}: unknown source `{other}`"
                )));
            }
        };
        let entry_count = u32::try_from(r.entry_count).map_err(|_| {
            CatalogStoreError::Corrupt(format!("{id}: entry_count {}", r.entry_count))
        })?;
        Ok(CatalogVersionMeta {
            id,
            doc_kind: kind,
            content_sha256: r.content_sha256,
            entry_count,
            source,
        })
    })
    .transpose()
}

fn kind_name(kind: DocKind) -> &'static str {
    match kind {
        DocKind::PriceCatalog => "price_catalog",
        DocKind::BetaHeaders => "beta_headers",
    }
}

fn db(e: sqlx::Error) -> CatalogStoreError {
    CatalogStoreError::Db(e.to_string())
}
