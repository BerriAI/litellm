//! Provider budgets in PostgreSQL (design §8.24.8): the budget of one provider for the platform
//! (`owner_org` NULL) or for one organization. Every write bumps the configuration revision of
//! its scope and records its audit entry with the outbox event in the same transaction.

use litellm_domain::ids::{OrgId, ProviderBudgetId};
use litellm_domain::router::budget_window::BudgetPeriod;
use litellm_ports::budget_window::{
    NewProviderBudget, ProviderBudgetRepo, ProviderBudgetRepoError, ProviderBudgetSettings,
    StoredProviderBudget,
};
use litellm_ports::config::ConfigScope;
use litellm_ports::platform::AdminReach;
use litellm_ports::tenancy::AuditEntry;
use rust_decimal::Decimal;
use serde_json::{Value, json};
use sqlx::{PgConnection, PgPool};
use uuid::Uuid;

use crate::ids::{from_uuid, to_uuid, ts_from_micros};
use crate::memories::reach_params;
use crate::pools::PgPools;
use crate::revision::bump;
use crate::tenancy::{Audited, write_audit_details};

const SCOPE_PROVIDER_INDEX: &str = "provider_budgets_owner_org_provider_key";

#[derive(Clone)]
pub struct PgProviderBudgetRepo {
    pool: PgPool,
}

impl PgProviderBudgetRepo {
    pub fn new(pools: &PgPools) -> PgProviderBudgetRepo {
        PgProviderBudgetRepo {
            pool: pools.admin().clone(),
        }
    }
}

fn db(error: impl std::fmt::Display) -> ProviderBudgetRepoError {
    ProviderBudgetRepoError::Db(error.to_string())
}

fn write_error(error: sqlx::Error) -> ProviderBudgetRepoError {
    let classified =
        error
            .as_database_error()
            .and_then(|d| match (d.code().as_deref(), d.constraint()) {
                (Some("23505"), Some(SCOPE_PROVIDER_INDEX)) => {
                    Some(ProviderBudgetRepoError::Duplicate)
                }
                (Some("23503"), _) => Some(ProviderBudgetRepoError::DanglingReference),
                _ => None,
            });
    classified.unwrap_or_else(|| db(error))
}

fn org_uuid(owner: Option<OrgId>) -> Option<Uuid> {
    owner.map(|org| to_uuid(org.ulid()))
}

async fn bump_scope(
    conn: &mut PgConnection,
    owner: Option<OrgId>,
) -> Result<(), ProviderBudgetRepoError> {
    let scope = owner.map_or(ConfigScope::Global, ConfigScope::Org);
    bump(conn, &scope).await.map(|_| ()).map_err(db)
}

async fn audit(
    conn: &mut PgConnection,
    entry: &AuditEntry,
    action: &str,
    target_id: String,
    owner: Option<OrgId>,
    details: &Value,
) -> Result<(), ProviderBudgetRepoError> {
    let what = Audited {
        action,
        target_kind: "provider_budget",
        target_id,
        org: owner,
        team: None,
    };
    write_audit_details(conn, entry, what, details)
        .await
        .map_err(db)
}

struct BudgetDbRow {
    id: Uuid,
    owner_org: Option<Uuid>,
    provider: String,
    budget_limit: Option<Decimal>,
    time_period: String,
    created_us: i64,
    updated_us: i64,
    version: i64,
}

impl BudgetDbRow {
    fn into_stored(self) -> Result<StoredProviderBudget, ProviderBudgetRepoError> {
        Ok(StoredProviderBudget {
            id: ProviderBudgetId::new(from_uuid(self.id)),
            owner_org: self.owner_org.map(|org| OrgId::new(from_uuid(org))),
            provider: self.provider,
            budget_limit: self.budget_limit,
            period: self.time_period.parse::<BudgetPeriod>().map_err(db)?,
            created_at: ts_from_micros(self.created_us).map_err(db)?,
            updated_at: ts_from_micros(self.updated_us).map_err(db)?,
            version: u64::try_from(self.version).map_err(db)?,
        })
    }
}

async fn fetch_budget(
    conn: &mut PgConnection,
    id: ProviderBudgetId,
) -> Result<Option<StoredProviderBudget>, ProviderBudgetRepoError> {
    let row = sqlx::query_as!(
        BudgetDbRow,
        r#"SELECT id, owner_org, provider, budget_limit, time_period,
                  (extract(epoch from created_at) * 1000000)::bigint AS "created_us!",
                  (extract(epoch from updated_at) * 1000000)::bigint AS "updated_us!",
                  version
             FROM provider_budgets WHERE id = $1"#,
        to_uuid(id.ulid())
    )
    .fetch_optional(conn)
    .await
    .map_err(db)?;
    row.map(BudgetDbRow::into_stored).transpose()
}

impl ProviderBudgetRepo for PgProviderBudgetRepo {
    async fn create(
        &self,
        entry: &AuditEntry,
        new: &NewProviderBudget,
    ) -> Result<StoredProviderBudget, ProviderBudgetRepoError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        sqlx::query!(
            "INSERT INTO provider_budgets (id, owner_org, provider, budget_limit, time_period)
             VALUES ($1, $2, $3, $4, $5)",
            to_uuid(new.id.ulid()),
            org_uuid(new.owner_org),
            new.provider,
            new.budget_limit,
            new.period.to_string()
        )
        .execute(&mut *tx)
        .await
        .map_err(write_error)?;
        bump_scope(&mut tx, new.owner_org).await?;
        audit(
            &mut tx,
            entry,
            "provider_budget.create",
            new.id.to_string(),
            new.owner_org,
            &json!({"provider": new.provider, "period": new.period.to_string()}),
        )
        .await?;
        let stored = fetch_budget(&mut tx, new.id)
            .await?
            .ok_or(ProviderBudgetRepoError::NotFound)?;
        tx.commit().await.map_err(db)?;
        Ok(stored)
    }

    async fn get(
        &self,
        id: ProviderBudgetId,
    ) -> Result<Option<StoredProviderBudget>, ProviderBudgetRepoError> {
        let mut conn = self.pool.acquire().await.map_err(db)?;
        fetch_budget(&mut conn, id).await
    }

    async fn list_all(&self) -> Result<Vec<StoredProviderBudget>, ProviderBudgetRepoError> {
        let rows = sqlx::query_as!(
            BudgetDbRow,
            r#"SELECT id, owner_org, provider, budget_limit, time_period,
                      (extract(epoch from created_at) * 1000000)::bigint AS "created_us!",
                      (extract(epoch from updated_at) * 1000000)::bigint AS "updated_us!",
                      version
                 FROM provider_budgets ORDER BY id"#
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?;
        rows.into_iter().map(BudgetDbRow::into_stored).collect()
    }

    async fn list_in(
        &self,
        reach: &AdminReach,
    ) -> Result<Vec<StoredProviderBudget>, ProviderBudgetRepoError> {
        let (all, orgs) = reach_params(reach);
        let rows = sqlx::query_as!(
            BudgetDbRow,
            r#"SELECT id, owner_org, provider, budget_limit, time_period,
                      (extract(epoch from created_at) * 1000000)::bigint AS "created_us!",
                      (extract(epoch from updated_at) * 1000000)::bigint AS "updated_us!",
                      version
                 FROM provider_budgets WHERE $1 OR owner_org = ANY($2) ORDER BY id"#,
            all,
            &orgs
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?;
        rows.into_iter().map(BudgetDbRow::into_stored).collect()
    }

    async fn update(
        &self,
        entry: &AuditEntry,
        id: ProviderBudgetId,
        expected_version: u64,
        settings: &ProviderBudgetSettings,
    ) -> Result<u64, ProviderBudgetRepoError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        let uuid = to_uuid(id.ulid());
        sqlx::query_scalar!(
            "SELECT id FROM provider_budgets WHERE id = $1 FOR UPDATE",
            uuid
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(db)?
        .ok_or(ProviderBudgetRepoError::NotFound)?;
        let current = fetch_budget(&mut tx, id)
            .await?
            .ok_or(ProviderBudgetRepoError::NotFound)?;
        if current.version != expected_version {
            return Err(ProviderBudgetRepoError::VersionConflict);
        }
        let version = sqlx::query_scalar!(
            "UPDATE provider_budgets SET budget_limit = $2, time_period = $3,
                    version = version + 1, updated_at = now()
              WHERE id = $1
          RETURNING version",
            uuid,
            settings.budget_limit,
            settings.period.to_string()
        )
        .fetch_one(&mut *tx)
        .await
        .map_err(write_error)?;
        bump_scope(&mut tx, current.owner_org).await?;
        audit(
            &mut tx,
            entry,
            "provider_budget.update",
            id.to_string(),
            current.owner_org,
            &json!({"provider": current.provider, "period": settings.period.to_string()}),
        )
        .await?;
        tx.commit().await.map_err(db)?;
        u64::try_from(version).map_err(db)
    }

    async fn delete(
        &self,
        entry: &AuditEntry,
        id: ProviderBudgetId,
    ) -> Result<(), ProviderBudgetRepoError> {
        let mut tx = self.pool.begin().await.map_err(db)?;
        let uuid = to_uuid(id.ulid());
        sqlx::query_scalar!(
            "SELECT id FROM provider_budgets WHERE id = $1 FOR UPDATE",
            uuid
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(db)?
        .ok_or(ProviderBudgetRepoError::NotFound)?;
        let current = fetch_budget(&mut tx, id)
            .await?
            .ok_or(ProviderBudgetRepoError::NotFound)?;
        sqlx::query!("DELETE FROM provider_budgets WHERE id = $1", uuid)
            .execute(&mut *tx)
            .await
            .map_err(db)?;
        bump_scope(&mut tx, current.owner_org).await?;
        audit(
            &mut tx,
            entry,
            "provider_budget.delete",
            id.to_string(),
            current.owner_org,
            &json!({"provider": current.provider}),
        )
        .await?;
        tx.commit().await.map_err(db)
    }
}
