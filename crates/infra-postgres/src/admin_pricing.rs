//! Price override versions, cost adjustments and catalog versions for the management API
//! (design §8.8, §8.11.4). Each write is one transaction: the change, the audit row with its
//! outbox event and the bump of the global configuration revision.

use litellm_domain::cost::backfill::ORG_PRICES_KEY;
use litellm_domain::cost::catalog::CatalogDocument;
use litellm_domain::ids::{CatalogVersionId, ModelGroupId, OrgId};
use litellm_ports::catalog::{CatalogOrigin, DocKind, StoredSpec};
use litellm_ports::clock::IdGen;
use litellm_ports::config::ConfigScope;
use litellm_ports::pricing_admin::{
    AdjustmentTarget, CatalogAdminRepo, CatalogVersionInfo, CostAdjustment, CostAdjustmentPatch,
    CostAdjustmentRepo, EntryChange, EntryCheck, GroupServing, NewCostAdjustment, OverrideDocument,
    PriceOverrideRepo, PricingAdminError,
};
use litellm_ports::tenancy::AuditEntry;
use rust_decimal::Decimal;
use serde_json::{Map, Value, json};
use sqlx::{PgConnection, PgPool};
use std::sync::Arc;
use ulid::Ulid;
use uuid::Uuid;

use crate::catalog::{
    EncodedVersion, NewVersion, fetch_active_meta, insert_version, kind_name, lock_global_revision,
    switch_active,
};
use crate::ids::{from_uuid, to_uuid, ts_from_micros, ts_to_micros};
use crate::pools::PgPools;
use crate::revision::bump;
use crate::sandbox_profiles::{OVERRIDES_KEY, PRICE_LOCK};
use crate::tenancy::{Audited, write_audit_details};

/// The key of the live cost adjustments inside a price override version.
const ADJUSTMENTS_KEY: &str = "cost_adjustments";

fn db(e: impl std::fmt::Display) -> PricingAdminError {
    PricingAdminError::Persistence(e.to_string())
}

/// Constraint violations of the writes below are caller errors, not persistence failures.
fn write_error(e: sqlx::Error) -> PricingAdminError {
    let classified = e
        .as_database_error()
        .and_then(|d| match d.code().as_deref() {
            Some("23503") => Some(PricingAdminError::Invalid {
                path: "model_group_id",
                reason: "the model group does not exist".to_owned(),
            }),
            Some("23514") => Some(PricingAdminError::Invalid {
                path: "body",
                reason: "the values violate a constraint".to_owned(),
            }),
            _ => None,
        });
    classified.unwrap_or_else(|| db(e))
}

fn to_u64(raw: i64) -> Result<u64, PricingAdminError> {
    u64::try_from(raw).map_err(|_| db(format!("negative value {raw}")))
}

fn timestamp(us: i64) -> Result<jiff::Timestamp, PricingAdminError> {
    ts_from_micros(us).map_err(db)
}

async fn audit(
    conn: &mut PgConnection,
    entry: &AuditEntry,
    action: &str,
    target_kind: &str,
    target_id: String,
    details: &Value,
) -> Result<(), PricingAdminError> {
    audit_in(conn, entry, None, action, target_kind, target_id, details).await
}

/// [`audit`] of a write inside `org`, which the organization's own audit view then lists.
async fn audit_in(
    conn: &mut PgConnection,
    entry: &AuditEntry,
    org: Option<OrgId>,
    action: &str,
    target_kind: &str,
    target_id: String,
    details: &Value,
) -> Result<(), PricingAdminError> {
    write_audit_details(
        conn,
        entry,
        Audited {
            action,
            target_kind,
            target_id,
            org,
            team: None,
        },
        details,
    )
    .await
    .map_err(db)
}

/// Takes the lock every writer of `price_override_versions` shares.
async fn lock_prices(conn: &mut PgConnection) -> Result<(), PricingAdminError> {
    sqlx::query!(
        "SELECT pg_advisory_xact_lock(hashtextextended($1, 0))",
        PRICE_LOCK
    )
    .execute(conn)
    .await
    .map(|_| ())
    .map_err(db)
}

async fn newest(conn: &mut PgConnection) -> Result<(i64, Value), PricingAdminError> {
    let row = sqlx::query!(
        "SELECT revision, content FROM price_override_versions ORDER BY revision DESC LIMIT 1"
    )
    .fetch_one(conn)
    .await
    .map_err(db)?;
    Ok((row.revision, row.content))
}

/// The entries of `org`, or the gateway-wide ones when `None`, created when absent; `None` when
/// the content holds something else where a map belongs.
fn entries_of(
    root: &mut Map<String, Value>,
    org: Option<OrgId>,
) -> Option<&mut Map<String, Value>> {
    match org {
        None => root
            .entry(OVERRIDES_KEY.to_owned())
            .or_insert_with(|| json!({}))
            .as_object_mut(),
        Some(org) => root
            .entry(ORG_PRICES_KEY.to_owned())
            .or_insert_with(|| json!({}))
            .as_object_mut()?
            .entry(org.to_string())
            .or_insert_with(|| json!({}))
            .as_object_mut(),
    }
}

/// Drops the maps of `org` that hold no entry, so that an organization without entries has none
/// in the version.
fn prune_org(root: &mut Map<String, Value>, org: OrgId) {
    let Some(Value::Object(orgs)) = root.get_mut(ORG_PRICES_KEY) else {
        return;
    };
    let key = org.to_string();
    if orgs
        .get(&key)
        .and_then(Value::as_object)
        .is_some_and(Map::is_empty)
    {
        orgs.remove(&key);
    }
    if orgs.is_empty() {
        root.remove(ORG_PRICES_KEY);
    }
}

/// Inserts the revision after `revision` with `content` and returns it.
async fn publish(
    conn: &mut PgConnection,
    revision: i64,
    content: &Value,
) -> Result<i64, PricingAdminError> {
    let next = revision
        .checked_add(1)
        .ok_or_else(|| db("revision overflow"))?;
    sqlx::query!(
        "INSERT INTO price_override_versions (revision, content) VALUES ($1, $2)",
        next,
        content
    )
    .execute(conn)
    .await
    .map_err(db)?;
    Ok(next)
}

/// Prices, cost adjustments and catalog versions through the admin pool.
#[derive(Clone)]
pub struct PgPricingAdminRepo {
    pool: PgPool,
}

impl PgPricingAdminRepo {
    pub fn new(pools: &PgPools) -> PgPricingAdminRepo {
        PgPricingAdminRepo {
            pool: pools.admin().clone(),
        }
    }
}

impl PriceOverrideRepo for PgPricingAdminRepo {
    async fn latest(&self) -> Result<OverrideDocument, PricingAdminError> {
        let mut conn = self.pool.acquire().await.map_err(db)?;
        let (revision, content) = newest(&mut conn).await?;
        Ok(OverrideDocument {
            revision: to_u64(revision)?,
            content,
        })
    }

    async fn at_revision(&self, revision: u64) -> Result<Option<Value>, PricingAdminError> {
        let Ok(revision) = i64::try_from(revision) else {
            return Ok(None);
        };
        sqlx::query_scalar!(
            "SELECT content FROM price_override_versions WHERE revision = $1",
            revision
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(db)
    }

    async fn change_entry(
        &self,
        entry: &AuditEntry,
        org: Option<OrgId>,
        key: &str,
        change: EntryChange,
        check: EntryCheck<'_>,
    ) -> Result<u64, PricingAdminError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        lock_prices(&mut tx).await?;
        let (revision, mut content) = newest(&mut tx).await?;
        let shape = || {
            PricingAdminError::Persistence(
                "the newest override content has no entry map".to_owned(),
            )
        };
        let root = content.as_object_mut().ok_or_else(shape)?;
        let invalid = |reason: String| PricingAdminError::Invalid {
            path: "price",
            reason,
        };
        let (action, fields) = {
            let models = entries_of(root, org).ok_or_else(shape)?;
            match change {
                EntryChange::Create(fields) => {
                    if models.contains_key(key) {
                        return Err(PricingAdminError::AlreadyExists);
                    }
                    check(&fields).map_err(invalid)?;
                    let names: Vec<String> = fields.keys().cloned().collect();
                    models.insert(key.to_owned(), Value::Object(fields));
                    ("price_override.create", names)
                }
                EntryChange::Merge(fields) => {
                    let Some(Value::Object(existing)) = models.get_mut(key) else {
                        return Err(PricingAdminError::NotFound);
                    };
                    let names: Vec<String> = fields.keys().cloned().collect();
                    for (name, value) in fields {
                        if value.is_null() {
                            existing.remove(&name);
                        } else {
                            existing.insert(name, value);
                        }
                    }
                    check(existing).map_err(invalid)?;
                    ("price_override.update", names)
                }
                EntryChange::Remove => {
                    models.remove(key).ok_or(PricingAdminError::NotFound)?;
                    ("price_override.delete", Vec::new())
                }
            }
        };
        if let Some(org) = org {
            prune_org(root, org);
        }
        let next = publish(&mut tx, revision, &content).await?;
        audit_in(
            &mut tx,
            entry,
            org,
            action,
            "price_override",
            key.to_owned(),
            &json!({"revision": next, "fields": fields, "org": org.map(|org| org.to_string())}),
        )
        .await?;
        bump(&mut tx, &ConfigScope::Global).await.map_err(db)?;
        tx.commit().await.map_err(db)?;
        to_u64(next)
    }

    async fn group_serving(
        &self,
        group: ModelGroupId,
        model: &str,
    ) -> Result<Option<GroupServing>, PricingAdminError> {
        let row = sqlx::query!(
            r#"SELECT g.owner_org AS "owner_org?",
                      (SELECT d.provider FROM deployments d
                        WHERE d.model_group_id = g.id AND d.deleted_at IS NULL
                          AND d.owner_org IS NOT DISTINCT FROM g.owner_org
                          AND (d.upstream_model = $2 OR d.provider || '/' || d.upstream_model = $2)
                        ORDER BY d.id LIMIT 1) AS "provider?"
                 FROM model_groups g
                WHERE g.id = $1 AND g.deleted_at IS NULL"#,
            to_uuid(group.ulid()),
            model
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(db)?;
        Ok(row.map(|row| GroupServing {
            owner: row.owner_org.map(|org| OrgId::new(from_uuid(org))),
            provider: row.provider,
        }))
    }

    async fn org_deployment_priced_by(
        &self,
        org: OrgId,
        key: &str,
    ) -> Result<bool, PricingAdminError> {
        sqlx::query_scalar!(
            r#"SELECT EXISTS (
                 SELECT 1 FROM deployments
                  WHERE owner_org = $1 AND deleted_at IS NULL
                    AND (upstream_model = $2 OR provider || '/' || upstream_model = $2)
               ) AS "found!""#,
            to_uuid(org.ulid()),
            key
        )
        .fetch_one(&self.pool)
        .await
        .map_err(db)
    }
}

struct AdjustmentRow {
    id: Uuid,
    provider: Option<String>,
    model_group_id: Option<Uuid>,
    margin: Decimal,
    discount: Decimal,
    from_us: i64,
    to_us: Option<i64>,
    overrides_revision: i64,
    created_by: String,
    version: i64,
    created_us: i64,
}

impl AdjustmentRow {
    fn into_adjustment(self) -> Result<CostAdjustment, PricingAdminError> {
        let target = match (self.provider, self.model_group_id) {
            (Some(provider), None) => AdjustmentTarget::Provider(provider),
            (None, Some(group)) => {
                AdjustmentTarget::ModelGroup(ModelGroupId::new(from_uuid(group)))
            }
            _ => return Err(db("a cost adjustment must have exactly one target")),
        };
        Ok(CostAdjustment {
            id: from_uuid(self.id),
            target,
            margin: self.margin,
            discount: self.discount,
            effective_from: timestamp(self.from_us)?,
            effective_to: self.to_us.map(timestamp).transpose()?,
            overrides_revision: to_u64(self.overrides_revision)?,
            created_by: self.created_by,
            version: to_u64(self.version)?,
            created_at: timestamp(self.created_us)?,
        })
    }
}

async fn fetch_adjustment(
    conn: &mut PgConnection,
    id: Uuid,
    for_update: bool,
) -> Result<Option<CostAdjustment>, PricingAdminError> {
    let row = if for_update {
        sqlx::query_as!(
            AdjustmentRow,
            r#"SELECT id, provider, model_group_id, margin, discount,
                      (extract(epoch from effective_from) * 1000000)::bigint AS "from_us!",
                      (extract(epoch from effective_to) * 1000000)::bigint AS "to_us",
                      overrides_revision, created_by, version,
                      (extract(epoch from created_at) * 1000000)::bigint AS "created_us!"
                 FROM cost_adjustments WHERE id = $1 AND deleted_at IS NULL FOR UPDATE"#,
            id
        )
        .fetch_optional(conn)
        .await
    } else {
        sqlx::query_as!(
            AdjustmentRow,
            r#"SELECT id, provider, model_group_id, margin, discount,
                      (extract(epoch from effective_from) * 1000000)::bigint AS "from_us!",
                      (extract(epoch from effective_to) * 1000000)::bigint AS "to_us",
                      overrides_revision, created_by, version,
                      (extract(epoch from created_at) * 1000000)::bigint AS "created_us!"
                 FROM cost_adjustments WHERE id = $1 AND deleted_at IS NULL"#,
            id
        )
        .fetch_optional(conn)
        .await
    }
    .map_err(db)?;
    row.map(AdjustmentRow::into_adjustment).transpose()
}

async fn live_adjustments(
    conn: &mut PgConnection,
) -> Result<Vec<CostAdjustment>, PricingAdminError> {
    let rows = sqlx::query_as!(
        AdjustmentRow,
        r#"SELECT id, provider, model_group_id, margin, discount,
                  (extract(epoch from effective_from) * 1000000)::bigint AS "from_us!",
                  (extract(epoch from effective_to) * 1000000)::bigint AS "to_us",
                  overrides_revision, created_by, version,
                  (extract(epoch from created_at) * 1000000)::bigint AS "created_us!"
             FROM cost_adjustments WHERE deleted_at IS NULL ORDER BY id"#
    )
    .fetch_all(conn)
    .await
    .map_err(db)?;
    rows.into_iter()
        .map(AdjustmentRow::into_adjustment)
        .collect()
}

fn target_columns(target: &AdjustmentTarget) -> (Option<&str>, Option<Uuid>) {
    match target {
        AdjustmentTarget::Provider(provider) => (Some(provider.as_str()), None),
        AdjustmentTarget::ModelGroup(group) => (None, Some(to_uuid(group.ulid()))),
    }
}

fn snapshot_entry(adjustment: &CostAdjustment) -> Value {
    let (provider, group) = match &adjustment.target {
        AdjustmentTarget::Provider(provider) => (Some(provider.clone()), None),
        AdjustmentTarget::ModelGroup(group) => (None, Some(group.to_string())),
    };
    json!({
        "id": adjustment.id.to_string(),
        "provider": provider,
        "model_group_id": group,
        "margin": adjustment.margin.to_string(),
        "discount": adjustment.discount.to_string(),
        "effective_from": adjustment.effective_from.to_string(),
        "effective_to": adjustment.effective_to.map(|at| at.to_string()),
    })
}

/// Publishes the next override version whose `cost_adjustments` holds `live`, and returns it.
async fn publish_adjustments(
    conn: &mut PgConnection,
    live: &[CostAdjustment],
) -> Result<i64, PricingAdminError> {
    let (revision, mut content) = newest(conn).await?;
    let root = content
        .as_object_mut()
        .ok_or_else(|| db("the newest override content is not an object"))?;
    root.insert(
        ADJUSTMENTS_KEY.to_owned(),
        Value::Array(live.iter().map(snapshot_entry).collect()),
    );
    publish(conn, revision, &content).await
}

/// Two live adjustments of one target must not apply at the same time.
async fn refuse_overlap(
    conn: &mut PgConnection,
    except: Uuid,
    target: &AdjustmentTarget,
    from: jiff::Timestamp,
    to: Option<jiff::Timestamp>,
) -> Result<(), PricingAdminError> {
    let (provider, group) = target_columns(target);
    let clash = sqlx::query_scalar!(
        r#"SELECT count(*) AS "n!" FROM cost_adjustments
            WHERE deleted_at IS NULL AND id <> $1
              AND provider IS NOT DISTINCT FROM $2 AND model_group_id IS NOT DISTINCT FROM $3
              AND tstzrange(effective_from, effective_to)
                  && tstzrange(timestamptz 'epoch' + $4::bigint * interval '1 microsecond',
                               timestamptz 'epoch' + $5::bigint * interval '1 microsecond')"#,
        except,
        provider,
        group,
        ts_to_micros(from),
        to.map(ts_to_micros)
    )
    .fetch_one(conn)
    .await
    .map_err(db)?;
    if clash > 0 {
        return Err(PricingAdminError::Invalid {
            path: "effective_from",
            reason: "the interval overlaps a live adjustment of the same target".to_owned(),
        });
    }
    Ok(())
}

impl CostAdjustmentRepo for PgPricingAdminRepo {
    async fn list(
        &self,
        after: Option<Ulid>,
        limit: u32,
    ) -> Result<Vec<CostAdjustment>, PricingAdminError> {
        let rows = sqlx::query_as!(
            AdjustmentRow,
            r#"SELECT id, provider, model_group_id, margin, discount,
                      (extract(epoch from effective_from) * 1000000)::bigint AS "from_us!",
                      (extract(epoch from effective_to) * 1000000)::bigint AS "to_us",
                      overrides_revision, created_by, version,
                      (extract(epoch from created_at) * 1000000)::bigint AS "created_us!"
                 FROM cost_adjustments
                WHERE deleted_at IS NULL AND ($1::uuid IS NULL OR id > $1)
                ORDER BY id LIMIT $2"#,
            after.map(to_uuid),
            i64::from(limit)
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?;
        rows.into_iter()
            .map(AdjustmentRow::into_adjustment)
            .collect()
    }

    async fn get(&self, id: Ulid) -> Result<Option<CostAdjustment>, PricingAdminError> {
        let mut conn = self.pool.acquire().await.map_err(db)?;
        fetch_adjustment(&mut conn, to_uuid(id), false).await
    }

    async fn create(
        &self,
        entry: &AuditEntry,
        new: &NewCostAdjustment,
    ) -> Result<CostAdjustment, PricingAdminError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        lock_prices(&mut tx).await?;
        let id = to_uuid(new.id);
        refuse_overlap(
            &mut tx,
            id,
            &new.target,
            new.effective_from,
            new.effective_to,
        )
        .await?;
        let (provider, group) = target_columns(&new.target);
        let mut live = live_adjustments(&mut tx).await?;
        // The revision row comes first (the adjustment row references it) and carries the snapshot
        // with this adjustment already in it.
        let pending = CostAdjustment {
            id: new.id,
            target: new.target.clone(),
            margin: new.margin,
            discount: new.discount,
            effective_from: new.effective_from,
            effective_to: new.effective_to,
            overrides_revision: 0,
            created_by: new.created_by.clone(),
            version: 1,
            created_at: new.effective_from,
        };
        live.push(pending);
        let revision = publish_adjustments(&mut tx, &live).await?;
        sqlx::query!(
            "INSERT INTO cost_adjustments
               (id, provider, model_group_id, margin, discount, effective_from, effective_to,
                overrides_revision, created_by)
             VALUES ($1, $2, $3, $4, $5,
                     timestamptz 'epoch' + $6::bigint * interval '1 microsecond',
                     timestamptz 'epoch' + $7::bigint * interval '1 microsecond', $8, $9)",
            id,
            provider,
            group,
            new.margin,
            new.discount,
            ts_to_micros(new.effective_from),
            new.effective_to.map(ts_to_micros),
            revision,
            new.created_by
        )
        .execute(&mut *tx)
        .await
        .map_err(write_error)?;
        audit(
            &mut tx,
            entry,
            "cost_adjustment.create",
            "cost_adjustment",
            new.id.to_string(),
            &json!({"revision": revision}),
        )
        .await?;
        bump(&mut tx, &ConfigScope::Global).await.map_err(db)?;
        let created = fetch_adjustment(&mut tx, id, false)
            .await?
            .ok_or_else(|| db("the created adjustment is not readable"))?;
        tx.commit().await.map_err(db)?;
        Ok(created)
    }

    async fn update(
        &self,
        entry: &AuditEntry,
        id: Ulid,
        expected_version: u64,
        patch: &CostAdjustmentPatch,
    ) -> Result<CostAdjustment, PricingAdminError> {
        let expected =
            i64::try_from(expected_version).map_err(|_| PricingAdminError::VersionConflict)?;
        let mut tx = self.pool.begin().await.map_err(db)?;
        lock_prices(&mut tx).await?;
        let raw = to_uuid(id);
        let current = fetch_adjustment(&mut tx, raw, true)
            .await?
            .ok_or(PricingAdminError::NotFound)?;
        if current.version != expected_version {
            return Err(PricingAdminError::VersionConflict);
        }
        let merged = CostAdjustment {
            margin: patch.margin.unwrap_or(current.margin),
            discount: patch.discount.unwrap_or(current.discount),
            effective_from: patch.effective_from.unwrap_or(current.effective_from),
            effective_to: patch.effective_to.unwrap_or(current.effective_to),
            ..current
        };
        if merged
            .effective_to
            .is_some_and(|to| to <= merged.effective_from)
        {
            return Err(PricingAdminError::Invalid {
                path: "effective_to",
                reason: "the interval must end after it starts".to_owned(),
            });
        }
        refuse_overlap(
            &mut tx,
            raw,
            &merged.target,
            merged.effective_from,
            merged.effective_to,
        )
        .await?;
        let live: Vec<CostAdjustment> = live_adjustments(&mut tx)
            .await?
            .into_iter()
            .map(|row| if row.id == id { merged.clone() } else { row })
            .collect();
        let revision = publish_adjustments(&mut tx, &live).await?;
        let updated = sqlx::query_scalar!(
            r#"UPDATE cost_adjustments
                  SET margin = $3, discount = $4,
                      effective_from = timestamptz 'epoch' + $5::bigint * interval '1 microsecond',
                      effective_to = timestamptz 'epoch' + $6::bigint * interval '1 microsecond',
                      overrides_revision = $7, version = version + 1
                WHERE id = $1 AND version = $2 AND deleted_at IS NULL
            RETURNING id AS "id!""#,
            raw,
            expected,
            merged.margin,
            merged.discount,
            ts_to_micros(merged.effective_from),
            merged.effective_to.map(ts_to_micros),
            revision
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(write_error)?;
        if updated.is_none() {
            return Err(PricingAdminError::VersionConflict);
        }
        audit(
            &mut tx,
            entry,
            "cost_adjustment.update",
            "cost_adjustment",
            id.to_string(),
            &json!({"revision": revision}),
        )
        .await?;
        bump(&mut tx, &ConfigScope::Global).await.map_err(db)?;
        let stored = fetch_adjustment(&mut tx, raw, false)
            .await?
            .ok_or_else(|| db("the updated adjustment is not readable"))?;
        tx.commit().await.map_err(db)?;
        Ok(stored)
    }

    async fn delete(&self, entry: &AuditEntry, id: Ulid) -> Result<(), PricingAdminError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        lock_prices(&mut tx).await?;
        let raw = to_uuid(id);
        fetch_adjustment(&mut tx, raw, true)
            .await?
            .ok_or(PricingAdminError::NotFound)?;
        let live: Vec<CostAdjustment> = live_adjustments(&mut tx)
            .await?
            .into_iter()
            .filter(|row| row.id != id)
            .collect();
        let revision = publish_adjustments(&mut tx, &live).await?;
        sqlx::query!(
            "UPDATE cost_adjustments
                SET deleted_at = now(), overrides_revision = $2, version = version + 1
              WHERE id = $1",
            raw,
            revision
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?;
        audit(
            &mut tx,
            entry,
            "cost_adjustment.delete",
            "cost_adjustment",
            id.to_string(),
            &json!({"revision": revision}),
        )
        .await?;
        bump(&mut tx, &ConfigScope::Global).await.map_err(db)?;
        tx.commit().await.map_err(db)
    }
}

/// Catalog versions through the admin pool; new version ids come from `ids`.
#[derive(Clone)]
pub struct PgCatalogAdminRepo {
    pool: PgPool,
    ids: Arc<dyn IdGen>,
}

impl PgCatalogAdminRepo {
    pub fn new(pools: &PgPools, ids: Arc<dyn IdGen>) -> PgCatalogAdminRepo {
        PgCatalogAdminRepo {
            pool: pools.admin().clone(),
            ids,
        }
    }
}

struct VersionRow {
    id: Uuid,
    doc_kind: String,
    content_sha256: String,
    specs_sha256: String,
    entry_count: i32,
    source: String,
    source_url: Option<String>,
    is_active: bool,
    created_us: i64,
    activated_us: Option<i64>,
}

fn kind_of(name: &str) -> Result<DocKind, PricingAdminError> {
    match name {
        "price_catalog" => Ok(DocKind::PriceCatalog),
        "beta_headers" => Ok(DocKind::BetaHeaders),
        other => Err(db(format!("unknown document kind `{other}`"))),
    }
}

impl VersionRow {
    fn into_info(self) -> Result<CatalogVersionInfo, PricingAdminError> {
        let source = match (self.source.as_str(), self.source_url) {
            ("embedded", None) => CatalogOrigin::Embedded,
            ("remote", Some(url)) => CatalogOrigin::Remote { url },
            (other, _) => return Err(db(format!("unknown catalog source `{other}`"))),
        };
        Ok(CatalogVersionInfo {
            id: CatalogVersionId::new(from_uuid(self.id)),
            doc_kind: kind_of(&self.doc_kind)?,
            content_sha256: self.content_sha256,
            specs_sha256: self.specs_sha256,
            entry_count: u32::try_from(self.entry_count).map_err(|_| db("negative entry count"))?,
            source,
            is_active: self.is_active,
            created_at: timestamp(self.created_us)?,
            activated_at: self.activated_us.map(timestamp).transpose()?,
        })
    }
}

/// The kind of version `id`, locked; `NotFound` when there is none, `KindMismatch` when it is
/// another kind than `kind`.
async fn lock_version(
    conn: &mut PgConnection,
    id: Uuid,
    kind: DocKind,
) -> Result<bool, PricingAdminError> {
    let row = sqlx::query!(
        "SELECT doc_kind, is_active FROM catalog_versions WHERE id = $1 FOR UPDATE",
        id
    )
    .fetch_optional(conn)
    .await
    .map_err(db)?
    .ok_or(PricingAdminError::NotFound)?;
    if kind_of(&row.doc_kind)? != kind {
        return Err(PricingAdminError::KindMismatch);
    }
    Ok(row.is_active)
}

impl CatalogAdminRepo for PgCatalogAdminRepo {
    async fn list(
        &self,
        kind: Option<DocKind>,
        after: Option<CatalogVersionId>,
        limit: u32,
    ) -> Result<Vec<CatalogVersionInfo>, PricingAdminError> {
        let rows = sqlx::query_as!(
            VersionRow,
            r#"SELECT id, doc_kind, content_sha256, specs_sha256, entry_count, source, source_url,
                      is_active,
                      (extract(epoch from created_at) * 1000000)::bigint AS "created_us!",
                      (extract(epoch from activated_at) * 1000000)::bigint AS "activated_us"
                 FROM catalog_versions
                WHERE ($1::text IS NULL OR doc_kind = $1) AND ($2::uuid IS NULL OR id > $2)
                ORDER BY id LIMIT $3"#,
            kind.map(kind_name),
            after.map(|id| to_uuid(id.ulid())),
            i64::from(limit)
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?;
        rows.into_iter().map(VersionRow::into_info).collect()
    }

    async fn get(
        &self,
        id: CatalogVersionId,
    ) -> Result<Option<CatalogVersionInfo>, PricingAdminError> {
        let row = sqlx::query_as!(
            VersionRow,
            r#"SELECT id, doc_kind, content_sha256, specs_sha256, entry_count, source, source_url,
                      is_active,
                      (extract(epoch from created_at) * 1000000)::bigint AS "created_us!",
                      (extract(epoch from activated_at) * 1000000)::bigint AS "activated_us"
                 FROM catalog_versions WHERE id = $1"#,
            to_uuid(id.ulid())
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(db)?;
        row.map(VersionRow::into_info).transpose()
    }

    async fn activate(
        &self,
        entry: &AuditEntry,
        id: CatalogVersionId,
        kind: DocKind,
    ) -> Result<(), PricingAdminError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        lock_global_revision(&mut tx).await.map_err(db)?;
        let raw = to_uuid(id.ulid());
        lock_version(&mut tx, raw, kind).await?;
        let current = fetch_active_meta(&mut tx, kind)
            .await
            .map_err(db)?
            .map(|meta| to_uuid(meta.id.ulid()));
        let changed = switch_active(&mut tx, kind, current, raw)
            .await
            .map_err(db)?;
        if changed {
            audit(
                &mut tx,
                entry,
                "catalog.activate",
                "catalog_version",
                id.to_string(),
                &json!({"doc_kind": kind_name(kind), "previous": current.map(|c| from_uuid(c).to_string())}),
            )
            .await?;
        }
        tx.commit().await.map_err(db)
    }

    async fn rollback(
        &self,
        entry: &AuditEntry,
        id: CatalogVersionId,
        kind: DocKind,
    ) -> Result<CatalogVersionId, PricingAdminError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        lock_global_revision(&mut tx).await.map_err(db)?;
        let raw = to_uuid(id.ulid());
        if !lock_version(&mut tx, raw, kind).await? {
            return Err(PricingAdminError::NotActive);
        }
        let previous = sqlx::query_scalar!(
            "SELECT id FROM catalog_versions
              WHERE doc_kind = $1 AND NOT is_active AND activated_at IS NOT NULL
              ORDER BY activated_at DESC, id DESC LIMIT 1",
            kind_name(kind)
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(db)?
        .ok_or(PricingAdminError::NoPrevious)?;
        switch_active(&mut tx, kind, Some(raw), previous)
            .await
            .map_err(db)?;
        let restored = CatalogVersionId::new(from_uuid(previous));
        audit(
            &mut tx,
            entry,
            "catalog.rollback",
            "catalog_version",
            restored.to_string(),
            &json!({"doc_kind": kind_name(kind), "from": id.to_string()}),
        )
        .await?;
        tx.commit().await.map_err(db)?;
        Ok(restored)
    }

    async fn insert_remote(
        &self,
        entry: &AuditEntry,
        raw: &[u8],
        doc: &CatalogDocument,
        url: &str,
        specs: &[StoredSpec],
    ) -> Result<CatalogVersionId, PricingAdminError> {
        let encoded = EncodedVersion::new(raw, doc).map_err(db)?;
        let mut tx = self.pool.begin().await.map_err(db)?;
        lock_global_revision(&mut tx).await.map_err(db)?;
        let new = NewVersion {
            kind: DocKind::PriceCatalog,
            encoded: &encoded,
            content_sha256: &doc.content_sha256,
            url: Some(url),
            specs,
        };
        let id = insert_version(&mut tx, &*self.ids, new).await.map_err(db)?;
        let current = fetch_active_meta(&mut tx, DocKind::PriceCatalog)
            .await
            .map_err(db)?
            .map(|meta| to_uuid(meta.id.ulid()));
        switch_active(&mut tx, DocKind::PriceCatalog, current, id)
            .await
            .map_err(db)?;
        let version = CatalogVersionId::new(from_uuid(id));
        audit(
            &mut tx,
            entry,
            "catalog.refresh",
            "catalog_version",
            version.to_string(),
            &json!({"content_sha256": doc.content_sha256}),
        )
        .await?;
        tx.commit().await.map_err(db)?;
        Ok(version)
    }
}
