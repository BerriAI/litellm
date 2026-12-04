//! The refresh schedule and the audited on-demand activation of the Anthropic beta header catalog
//! (design §8.23.19). The versions themselves are `catalog_versions` rows of `doc_kind =
//! 'beta_headers'`, written through the same helpers as the price catalog.

use std::sync::Arc;

use litellm_domain::ids::CatalogVersionId;
use litellm_ports::catalog::{
    BetaHeaderRepo, BetaHeaderSchedule, CatalogStoreError, DocKind, DocumentSummary,
};
use litellm_ports::clock::IdGen;
use litellm_ports::jobs::LeaderLease;
use litellm_ports::tenancy::AuditEntry;
use serde_json::json;
use sqlx::PgPool;

use crate::catalog::{
    EncodedVersion, NewVersion, fetch_active_meta, insert_version, lock_global_revision,
    switch_active,
};
use crate::ids::{from_uuid, to_uuid, ts_from_micros, ts_to_micros};
use crate::jobs::fence;
use crate::pools::PgPools;
use crate::tenancy::{Audited, write_audit_details};

#[derive(Clone)]
pub struct PgBetaHeaderRepo {
    pool: PgPool,
    ids: Arc<dyn IdGen>,
}

impl PgBetaHeaderRepo {
    pub fn new(pools: &PgPools, ids: Arc<dyn IdGen>) -> PgBetaHeaderRepo {
        PgBetaHeaderRepo {
            pool: pools.admin().clone(),
            ids,
        }
    }
}

fn db(e: impl std::fmt::Display) -> CatalogStoreError {
    CatalogStoreError::Db(e.to_string())
}

async fn audit(
    conn: &mut sqlx::PgConnection,
    entry: &AuditEntry,
    action: &str,
    target_id: String,
    details: &serde_json::Value,
) -> Result<(), CatalogStoreError> {
    write_audit_details(
        conn,
        entry,
        Audited {
            action,
            target_kind: "beta_header_catalog",
            target_id,
            org: None,
            team: None,
        },
        details,
    )
    .await
    .map_err(db)
}

impl BetaHeaderRepo for PgBetaHeaderRepo {
    async fn schedule(&self) -> Result<Option<BetaHeaderSchedule>, CatalogStoreError> {
        let row = sqlx::query!(
            r#"SELECT interval_hours, last_error,
                      (extract(epoch from last_run_at) * 1000000)::bigint AS "last_run_us",
                      (extract(epoch from updated_at) * 1000000)::bigint AS "updated_us!"
                 FROM beta_header_schedule WHERE id = 1"#
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(db)?;
        row.map(|r| {
            Ok::<_, CatalogStoreError>(BetaHeaderSchedule {
                interval_hours: u32::try_from(r.interval_hours).map_err(db)?,
                last_run_at: r.last_run_us.map(ts_from_micros).transpose().map_err(db)?,
                last_error: r.last_error,
                updated_at: ts_from_micros(r.updated_us).map_err(db)?,
            })
        })
        .transpose()
    }

    async fn set_schedule(
        &self,
        entry: &AuditEntry,
        interval_hours: u32,
    ) -> Result<(), CatalogStoreError> {
        let hours = i32::try_from(interval_hours).map_err(db)?;
        let mut tx = self.pool.begin().await.map_err(db)?;
        sqlx::query!(
            "INSERT INTO beta_header_schedule (id, interval_hours, updated_at)
             VALUES (1, $1, timestamptz 'epoch' + $2::bigint * interval '1 microsecond')
             ON CONFLICT (id) DO UPDATE SET interval_hours = EXCLUDED.interval_hours,
                                            updated_at = EXCLUDED.updated_at,
                                            last_run_at = NULL, last_error = NULL",
            hours,
            ts_to_micros(jiff::Timestamp::now())
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?;
        audit(
            &mut tx,
            entry,
            "beta_headers.schedule",
            "schedule".to_owned(),
            &json!({"interval_hours": interval_hours}),
        )
        .await?;
        tx.commit().await.map_err(db)
    }

    async fn clear_schedule(&self, entry: &AuditEntry) -> Result<bool, CatalogStoreError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        let removed = sqlx::query!("DELETE FROM beta_header_schedule WHERE id = 1")
            .execute(&mut *tx)
            .await
            .map_err(db)?
            .rows_affected()
            > 0;
        if removed {
            audit(
                &mut tx,
                entry,
                "beta_headers.unschedule",
                "schedule".to_owned(),
                &json!({}),
            )
            .await?;
        }
        tx.commit().await.map_err(db)?;
        Ok(removed)
    }

    async fn record_run(
        &self,
        lease: &LeaderLease,
        at: jiff::Timestamp,
        error: Option<&str>,
    ) -> Result<(), CatalogStoreError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        fence(&mut tx, lease)
            .await
            .map_err(CatalogStoreError::Fenced)?;
        sqlx::query!(
            "UPDATE beta_header_schedule
                SET last_run_at = timestamptz 'epoch' + $1::bigint * interval '1 microsecond',
                    last_error = $2
              WHERE id = 1",
            ts_to_micros(at),
            error
        )
        .execute(&mut *tx)
        .await
        .map_err(db)?;
        tx.commit().await.map_err(db)
    }

    async fn insert_remote(
        &self,
        entry: &AuditEntry,
        raw: &[u8],
        summary: &DocumentSummary,
        url: &str,
    ) -> Result<CatalogVersionId, CatalogStoreError> {
        let encoded = EncodedVersion::for_summary(raw, summary)?;
        let mut tx = self.pool.begin().await.map_err(db)?;
        lock_global_revision(&mut tx).await?;
        let new = NewVersion {
            kind: DocKind::BetaHeaders,
            encoded: &encoded,
            content_sha256: &summary.content_sha256,
            url: Some(url),
            specs: &[],
        };
        let id = insert_version(&mut tx, &*self.ids, new).await?;
        let current = fetch_active_meta(&mut tx, DocKind::BetaHeaders)
            .await?
            .map(|meta| to_uuid(meta.id.ulid()));
        switch_active(&mut tx, DocKind::BetaHeaders, current, id).await?;
        let version = CatalogVersionId::new(from_uuid(id));
        audit(
            &mut tx,
            entry,
            "beta_headers.reload",
            version.to_string(),
            &json!({"content_sha256": summary.content_sha256}),
        )
        .await?;
        tx.commit().await.map_err(db)?;
        Ok(version)
    }
}
