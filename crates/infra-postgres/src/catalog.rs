//! Stored catalog versions (design §8.8).

use std::sync::Arc;

use litellm_domain::cost::catalog::{
    CatalogDocument, MAX_CATALOG_BYTES, content_sha256, parse_document,
};
use litellm_domain::ids::CatalogVersionId;
use litellm_ports::catalog::{
    CatalogOrigin, CatalogStore, CatalogStoreError, CatalogVersionMeta, DocKind, DocumentSummary,
    StoredSpec, UpsertOutcome, specs_sha256,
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
use crate::sandbox_profiles::OVERRIDES_KEY;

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
        self.upsert_encoded(kind, &encoded, &doc.content_sha256, specs)
            .await
    }

    async fn upsert_embedded_raw(
        &self,
        kind: DocKind,
        raw: &[u8],
        summary: &DocumentSummary,
    ) -> Result<UpsertOutcome, CatalogStoreError> {
        let encoded = EncodedVersion::for_summary(raw, summary)?;
        self.upsert_encoded(kind, &encoded, &summary.content_sha256, &[])
            .await
    }

    async fn load_raw(
        &self,
        id: CatalogVersionId,
        max_bytes: usize,
    ) -> Result<Vec<u8>, CatalogStoreError> {
        let row = sqlx::query!(
            "SELECT content_gz, content_sha256 FROM catalog_versions WHERE id = $1",
            to_uuid(id.ulid())
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(|e| CatalogStoreError::Db(e.to_string()))?
        .ok_or(CatalogStoreError::NotFound(id))?;
        let bytes = gunzip_limited(&row.content_gz, max_bytes)
            .map_err(|e| CatalogStoreError::Corrupt(format!("{id}: {e}")))?;
        if content_sha256(&bytes) != row.content_sha256 {
            return Err(CatalogStoreError::Corrupt(format!(
                "{id}: content digest does not match the stored digest"
            )));
        }
        Ok(bytes)
    }

    async fn insert_and_activate_raw(
        &self,
        lease: &LeaderLease,
        kind: DocKind,
        raw: &[u8],
        summary: &DocumentSummary,
        url: &str,
    ) -> Result<CatalogVersionId, CatalogStoreError> {
        let encoded = EncodedVersion::for_summary(raw, summary)?;
        self.activate_encoded(lease, kind, &encoded, &summary.content_sha256, url, &[])
            .await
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
        self.activate_encoded(lease, kind, &encoded, &doc.content_sha256, url, specs)
            .await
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

/// Pins `specs` to version `id`. The version is keyed by their digest, so a row already there is
/// the same spec (D28: a version's spec contract never changes).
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
pub(crate) struct EncodedVersion {
    pub(crate) content_gz: Vec<u8>,
    pub(crate) entry_count: i32,
    pub(crate) load_report: serde_json::Value,
}

impl EncodedVersion {
    /// [`EncodedVersion::new`] for a document described by `summary` instead of a parsed price
    /// catalog.
    pub(crate) fn for_summary(
        raw: &[u8],
        summary: &DocumentSummary,
    ) -> Result<Self, CatalogStoreError> {
        if content_sha256(raw) != summary.content_sha256 {
            return Err(CatalogStoreError::Mismatch);
        }
        let content_gz = gzip(raw)
            .map_err(|e| CatalogStoreError::Encode(format!("cannot compress catalog: {e}")))?;
        let entry_count = i32::try_from(summary.entry_count)
            .map_err(|_| CatalogStoreError::Encode("entry count exceeds i32".to_owned()))?;
        Ok(Self {
            content_gz,
            entry_count,
            load_report: summary.load_report.clone(),
        })
    }

    /// Checks that `raw` is the document `doc` was parsed from, then compresses and encodes it.
    pub(crate) fn new(raw: &[u8], doc: &CatalogDocument) -> Result<Self, CatalogStoreError> {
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
pub(crate) async fn lock_global_revision(conn: &mut PgConnection) -> Result<(), CatalogStoreError> {
    sqlx::query_scalar!("SELECT revision FROM config_revision WHERE org_id IS NULL FOR UPDATE")
        .fetch_one(conn)
        .await
        .map_err(db)?;
    Ok(())
}

/// Inserts the version keyed by its document and spec digests (an existing row is kept as is),
/// pins `specs` to it and returns its id. `url` is the remote source; `None` stores an embedded
/// version.
pub(crate) async fn insert_version(
    conn: &mut PgConnection,
    ids: &dyn IdGen,
    new: NewVersion<'_>,
) -> Result<uuid::Uuid, CatalogStoreError> {
    let source = if new.url.is_some() {
        "remote"
    } else {
        "embedded"
    };
    let specs_digest = specs_sha256(new.specs);
    sqlx::query!(
        "INSERT INTO catalog_versions \
         (id, doc_kind, content_sha256, specs_sha256, content_gz, entry_count, load_report, source, \
         source_url) \
         VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9) \
         ON CONFLICT (doc_kind, content_sha256, specs_sha256) DO NOTHING",
        to_uuid(ids.ulid()),
        kind_name(new.kind),
        new.content_sha256,
        specs_digest,
        new.encoded.content_gz,
        new.encoded.entry_count,
        new.encoded.load_report,
        source,
        new.url
    )
    .execute(&mut *conn)
    .await
    .map_err(db)?;
    let id = version_id(conn, new.kind, new.content_sha256, &specs_digest).await?;
    pin_specs(conn, id, new.specs).await?;
    Ok(id)
}

pub(crate) struct NewVersion<'a> {
    pub(crate) kind: DocKind,
    pub(crate) encoded: &'a EncodedVersion,
    pub(crate) content_sha256: &'a str,
    pub(crate) url: Option<&'a str>,
    pub(crate) specs: &'a [StoredSpec],
}

async fn version_id(
    conn: &mut PgConnection,
    kind: DocKind,
    content_sha256: &str,
    specs_digest: &str,
) -> Result<uuid::Uuid, CatalogStoreError> {
    sqlx::query_scalar!(
        "SELECT id FROM catalog_versions \
         WHERE doc_kind = $1 AND content_sha256 = $2 AND specs_sha256 = $3",
        kind_name(kind),
        content_sha256,
        specs_digest
    )
    .fetch_one(conn)
    .await
    .map_err(db)
}

/// The version with `active`'s document and `specs` pinned (stored once), for a spec change
/// that leaves the catalog document as it is.
async fn repinned_version(
    conn: &mut PgConnection,
    ids: &dyn IdGen,
    active: &CatalogVersionMeta,
    specs: &[StoredSpec],
) -> Result<uuid::Uuid, CatalogStoreError> {
    let specs_digest = specs_sha256(specs);
    sqlx::query!(
        "INSERT INTO catalog_versions \
         (id, doc_kind, content_sha256, specs_sha256, content_gz, entry_count, load_report, source, \
         source_url) \
         SELECT $1, doc_kind, content_sha256, $2, content_gz, entry_count, load_report, source, \
         source_url FROM catalog_versions WHERE id = $3 \
         ON CONFLICT (doc_kind, content_sha256, specs_sha256) DO NOTHING",
        to_uuid(ids.ulid()),
        specs_digest,
        to_uuid(active.id.ulid())
    )
    .execute(&mut *conn)
    .await
    .map_err(db)?;
    let id = version_id(conn, active.doc_kind, &active.content_sha256, &specs_digest).await?;
    pin_specs(conn, id, specs).await?;
    Ok(id)
}

/// Makes `id` the only active version of `kind` and bumps the global revision; a no-op when it
/// already is. Returns whether it changed.
pub(crate) async fn switch_active(
    conn: &mut PgConnection,
    kind: DocKind,
    current: Option<uuid::Uuid>,
    id: uuid::Uuid,
) -> Result<bool, CatalogStoreError> {
    if current == Some(id) {
        return Ok(false);
    }
    sqlx::query!(
        "UPDATE catalog_versions SET is_active = false WHERE doc_kind = $1 AND is_active",
        kind_name(kind)
    )
    .execute(&mut *conn)
    .await
    .map_err(db)?;
    mark_active(conn, id).await?;
    bump(conn, &ConfigScope::Global)
        .await
        .map_err(|e| CatalogStoreError::Db(e.to_string()))?;
    Ok(true)
}

/// The active version of `kind` on `conn`; shared by [`CatalogStore::active`] and the snapshot
/// loader so the row mapping exists once.
pub(crate) async fn fetch_active_meta(
    conn: &mut PgConnection,
    kind: DocKind,
) -> Result<Option<CatalogVersionMeta>, CatalogStoreError> {
    let row = sqlx::query!(
        "SELECT id, content_sha256, specs_sha256, entry_count, source, source_url \
         FROM catalog_versions WHERE doc_kind = $1 AND is_active",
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
            specs_sha256: r.specs_sha256,
            entry_count,
            source,
        })
    })
    .transpose()
}

pub(crate) fn kind_name(kind: DocKind) -> &'static str {
    match kind {
        DocKind::PriceCatalog => "price_catalog",
        DocKind::BetaHeaders => "beta_headers",
    }
}

fn db(e: sqlx::Error) -> CatalogStoreError {
    CatalogStoreError::Db(e.to_string())
}

/// The sources of the public cost map through the admin pool: the active price catalog as stored
/// and the gateway-wide entries of the newest override version, never an organization's own.
#[derive(Debug, Clone)]
pub struct PgPublicCostMap {
    pool: PgPool,
}

impl PgPublicCostMap {
    pub fn new(pools: &PgPools) -> PgPublicCostMap {
        PgPublicCostMap {
            pool: pools.admin().clone(),
        }
    }
}

fn cost_map_db(error: impl std::fmt::Display) -> litellm_ports::admin::ModelRepoError {
    litellm_ports::admin::ModelRepoError::Persistence(error.to_string())
}

impl litellm_ports::admin::PublicCostMapSource for PgPublicCostMap {
    async fn versions(
        &self,
    ) -> Result<Option<litellm_ports::admin::CostMapVersions>, litellm_ports::admin::ModelRepoError>
    {
        let row = sqlx::query!(
            r#"SELECT (SELECT id FROM catalog_versions
                        WHERE doc_kind = 'price_catalog' AND is_active) AS "catalog?",
                      (SELECT max(revision) FROM price_override_versions) AS "overrides?""#
        )
        .fetch_one(&self.pool)
        .await
        .map_err(cost_map_db)?;
        Ok(row.catalog.map(|id| litellm_ports::admin::CostMapVersions {
            catalog: id.to_string(),
            overrides: row.overrides.unwrap_or(0),
        }))
    }

    async fn documents(
        &self,
    ) -> Result<Option<litellm_ports::admin::CostMapDocuments>, litellm_ports::admin::ModelRepoError>
    {
        let Some(row) = sqlx::query!(
            "SELECT id, content_gz FROM catalog_versions
              WHERE doc_kind = 'price_catalog' AND is_active"
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(cost_map_db)?
        else {
            return Ok(None);
        };
        let bytes = gunzip_limited(&row.content_gz, MAX_CATALOG_BYTES).map_err(cost_map_db)?;
        let catalog = serde_json::from_slice(&bytes).map_err(cost_map_db)?;
        let overrides = sqlx::query!(
            "SELECT revision, content FROM price_override_versions ORDER BY revision DESC LIMIT 1"
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(cost_map_db)?;
        let (revision, global_overrides) = match overrides {
            Some(row) => (
                row.revision,
                match row.content.get(OVERRIDES_KEY) {
                    Some(serde_json::Value::Object(entries)) => entries.clone(),
                    _ => serde_json::Map::new(),
                },
            ),
            None => (0, serde_json::Map::new()),
        };
        Ok(Some(litellm_ports::admin::CostMapDocuments {
            versions: litellm_ports::admin::CostMapVersions {
                catalog: row.id.to_string(),
                overrides: revision,
            },
            catalog,
            global_overrides,
        }))
    }
}

impl PgCatalogStore {
    /// Stores the encoded embedded version and activates it when `kind` has no active version;
    /// an active version with other pinned specs is re-pinned (D28).
    async fn upsert_encoded(
        &self,
        kind: DocKind,
        encoded: &EncodedVersion,
        content_sha256: &str,
        specs: &[StoredSpec],
    ) -> Result<UpsertOutcome, CatalogStoreError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        lock_global_revision(&mut tx).await?;
        let new = NewVersion {
            kind,
            encoded,
            content_sha256,
            url: None,
            specs,
        };
        let embedded = insert_version(&mut tx, &*self.ids, new).await?;
        let active = fetch_active_meta(&mut tx, kind).await?;
        let target = match &active {
            None => embedded,
            Some(meta) if meta.specs_sha256 == specs_sha256(specs) => to_uuid(meta.id.ulid()),
            Some(meta) => repinned_version(&mut tx, &*self.ids, meta, specs).await?,
        };
        let current = active.map(|meta| to_uuid(meta.id.ulid()));
        let activated = switch_active(&mut tx, kind, current, target).await?;
        tx.commit().await.map_err(db)?;
        let id = if activated { target } else { embedded };
        Ok(UpsertOutcome {
            id: CatalogVersionId::new(from_uuid(id)),
            activated,
        })
    }

    /// Stores the encoded remote version and makes it the active one of `kind`, in one
    /// transaction that starts with the lease's fence.
    async fn activate_encoded(
        &self,
        lease: &LeaderLease,
        kind: DocKind,
        encoded: &EncodedVersion,
        content_sha256: &str,
        url: &str,
        specs: &[StoredSpec],
    ) -> Result<CatalogVersionId, CatalogStoreError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        fence(&mut tx, lease)
            .await
            .map_err(CatalogStoreError::Fenced)?;
        lock_global_revision(&mut tx).await?;
        let new = NewVersion {
            kind,
            encoded,
            content_sha256,
            url: Some(url),
            specs,
        };
        let id = insert_version(&mut tx, &*self.ids, new).await?;
        let current = fetch_active_meta(&mut tx, kind)
            .await?
            .map(|meta| to_uuid(meta.id.ulid()));
        switch_active(&mut tx, kind, current, id).await?;
        tx.commit().await.map_err(db)?;
        Ok(CatalogVersionId::new(from_uuid(id)))
    }
}
