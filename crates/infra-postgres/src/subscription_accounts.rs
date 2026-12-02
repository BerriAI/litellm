//! Management reads and writes of the subscription accounts (design §8.23.20): every write
//! records its audit row and bumps the owner scope's configuration revision in the transaction
//! that changes the account.

use std::collections::BTreeMap;

use litellm_domain::ids::{OrgId, SubscriptionAccountId};
use litellm_domain::platform::subscription::AccountFields;
use litellm_ports::config::ConfigScope;
use litellm_ports::subscription::{
    AccountDraft, AccountRow, AccountVisibility, SubscriptionAdminRepo, SubscriptionStoreError,
};
use litellm_ports::tenancy::AuditEntry;
use rust_decimal::Decimal;
use sqlx::{PgConnection, PgPool};
use uuid::Uuid;

use crate::ids::{from_uuid, to_uuid};
use crate::pools::PgPools;
use crate::revision::bump;
use crate::tenancy::{Audited, write_audit_details};

const NAME_INDEX: &str = "subscription_accounts_owner_name_live";
const ACCOUNT_INDEX: &str = "subscription_accounts_owner_account_live";

/// The accounts through the admin pool.
#[derive(Debug, Clone)]
pub struct PgSubscriptionAdminRepo {
    pool: PgPool,
}

impl PgSubscriptionAdminRepo {
    pub fn new(pools: &PgPools) -> PgSubscriptionAdminRepo {
        PgSubscriptionAdminRepo {
            pool: pools.admin().clone(),
        }
    }
}

fn db(error: impl std::fmt::Display) -> SubscriptionStoreError {
    SubscriptionStoreError::Db(error.to_string())
}

fn corrupt(column: &'static str) -> SubscriptionStoreError {
    SubscriptionStoreError::Corrupt(format!("column {column}"))
}

fn write_error(error: sqlx::Error) -> SubscriptionStoreError {
    match &error {
        sqlx::Error::Database(d)
            if matches!(d.constraint(), Some(NAME_INDEX | ACCOUNT_INDEX)) =>
        {
            SubscriptionStoreError::Duplicate
        }
        _ => db(error),
    }
}

/// The columns of one stored account.
struct Raw {
    id: Uuid,
    owner_org: Option<Uuid>,
    name: String,
    provider: String,
    account_id: String,
    label: Option<String>,
    monthly_fee: Decimal,
    currency: String,
    billing_period_start: String,
    version: i64,
}

impl Raw {
    fn into_row(self) -> Result<AccountRow, SubscriptionStoreError> {
        Ok(AccountRow {
            id: SubscriptionAccountId::new(from_uuid(self.id)),
            version: u64::try_from(self.version).map_err(|_| corrupt("version"))?,
            draft: AccountDraft {
                org: self.owner_org.map(|o| OrgId::new(from_uuid(o))),
                fields: AccountFields {
                    name: self.name,
                    provider: self.provider,
                    account_id: self.account_id,
                    label: self.label,
                    monthly_fee: self.monthly_fee,
                    currency: self.currency,
                    billing_period_start: self
                        .billing_period_start
                        .parse()
                        .map_err(|_| corrupt("billing_period_start"))?,
                },
            },
        })
    }
}

fn scope_of(org: Option<OrgId>) -> ConfigScope {
    org.map_or(ConfigScope::Global, ConfigScope::Org)
}

fn visibility(visible: &AccountVisibility) -> (bool, Vec<Uuid>) {
    match visible {
        AccountVisibility::All => (true, Vec::new()),
        AccountVisibility::Orgs(orgs) => (false, orgs.iter().map(|o| to_uuid(o.ulid())).collect()),
    }
}

async fn audit_and_bump(
    conn: &mut PgConnection,
    audit: &AuditEntry,
    action: &'static str,
    id: SubscriptionAccountId,
    org: Option<OrgId>,
    name: &str,
) -> Result<(), SubscriptionStoreError> {
    write_audit_details(
        conn,
        audit,
        Audited {
            action,
            target_kind: "subscription_account",
            target_id: id.to_string(),
            org,
            team: None,
        },
        &serde_json::json!({ "name": name }),
    )
    .await
    .map_err(db)?;
    bump(conn, &scope_of(org)).await.map_err(db)?;
    Ok(())
}

impl PgSubscriptionAdminRepo {
    /// Why a write of `id` in owner scope `scope` changed nothing: `Conflict` when the account is
    /// there at another version, `NotFound` otherwise.
    async fn miss(
        &self,
        conn: &mut PgConnection,
        id: SubscriptionAccountId,
        scope: Option<OrgId>,
    ) -> SubscriptionStoreError {
        let found = sqlx::query_scalar!(
            "SELECT version FROM subscription_accounts
             WHERE id = $1 AND owner_org IS NOT DISTINCT FROM $2 AND deleted_at IS NULL",
            to_uuid(id.ulid()),
            scope.map(|o| to_uuid(o.ulid())),
        )
        .fetch_optional(conn)
        .await;
        match found {
            Ok(Some(_)) => SubscriptionStoreError::Conflict,
            Ok(None) => SubscriptionStoreError::NotFound,
            Err(error) => db(error),
        }
    }
}

impl SubscriptionAdminRepo for PgSubscriptionAdminRepo {
    async fn get(&self, id: SubscriptionAccountId) -> Result<AccountRow, SubscriptionStoreError> {
        sqlx::query_as!(
            Raw,
            r#"SELECT id, owner_org, name, provider, account_id, label, monthly_fee, currency,
                      billing_period_start::text AS "billing_period_start!", version
               FROM subscription_accounts
               WHERE id = $1 AND deleted_at IS NULL"#,
            to_uuid(id.ulid()),
        )
        .fetch_optional(&self.pool)
        .await
        .map_err(db)?
        .ok_or(SubscriptionStoreError::NotFound)?
        .into_row()
    }

    async fn list(
        &self,
        visible: &AccountVisibility,
        after: Option<SubscriptionAccountId>,
        limit: u32,
    ) -> Result<Vec<AccountRow>, SubscriptionStoreError> {
        let (all, orgs) = visibility(visible);
        sqlx::query_as!(
            Raw,
            r#"SELECT id, owner_org, name, provider, account_id, label, monthly_fee, currency,
                      billing_period_start::text AS "billing_period_start!", version
               FROM subscription_accounts
               WHERE deleted_at IS NULL
                 AND ($1::boolean OR owner_org = ANY($2::uuid[]))
                 AND ($3::uuid IS NULL OR id > $3)
               ORDER BY id
               LIMIT $4"#,
            all,
            &orgs,
            after.map(|a| to_uuid(a.ulid())),
            i64::from(limit),
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?
        .into_iter()
        .map(Raw::into_row)
        .collect()
    }

    async fn usage_rows(
        &self,
        visible: &AccountVisibility,
    ) -> Result<Vec<(AccountRow, Vec<String>)>, SubscriptionStoreError> {
        let (all, orgs) = visibility(visible);
        let accounts = sqlx::query_as!(
            Raw,
            r#"SELECT id, owner_org, name, provider, account_id, label, monthly_fee, currency,
                      billing_period_start::text AS "billing_period_start!", version
               FROM subscription_accounts
               WHERE deleted_at IS NULL AND ($1::boolean OR owner_org = ANY($2::uuid[]))
               ORDER BY provider, account_id, id"#,
            all,
            &orgs,
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?;
        let ids: Vec<Uuid> = accounts.iter().map(|a| a.id).collect();
        let covered = sqlx::query!(
            r#"SELECT d.subscription_account_id AS "account!", mg.name
               FROM deployments d
               JOIN model_groups mg ON mg.id = d.model_group_id
               WHERE d.subscription_account_id = ANY($1::uuid[])
                 AND d.deleted_at IS NULL AND mg.deleted_at IS NULL
               ORDER BY mg.name"#,
            &ids,
        )
        .fetch_all(&self.pool)
        .await
        .map_err(db)?;
        let mut names: BTreeMap<Uuid, Vec<String>> = BTreeMap::new();
        for row in covered {
            let list = names.entry(row.account).or_default();
            if !list.contains(&row.name) {
                list.push(row.name);
            }
        }
        accounts
            .into_iter()
            .map(|raw| {
                let groups = names.remove(&raw.id).unwrap_or_default();
                raw.into_row().map(|row| (row, groups))
            })
            .collect()
    }

    async fn create(
        &self,
        audit: &AuditEntry,
        id: SubscriptionAccountId,
        draft: &AccountDraft,
    ) -> Result<AccountRow, SubscriptionStoreError> {
        let f = &draft.fields;
        let mut tx = self.pool.begin().await.map_err(db)?;
        let version = sqlx::query_scalar!(
            r#"INSERT INTO subscription_accounts
                 (id, owner_org, name, provider, account_id, label, monthly_fee, currency,
                  billing_period_start)
               VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9::text::date)
               RETURNING version AS "version!""#,
            to_uuid(id.ulid()),
            draft.org.map(|o| to_uuid(o.ulid())),
            f.name,
            f.provider,
            f.account_id,
            f.label,
            f.monthly_fee,
            f.currency,
            f.billing_period_start.to_string(),
        )
        .fetch_one(&mut *tx)
        .await
        .map_err(write_error)?;
        audit_and_bump(
            &mut tx,
            audit,
            "subscription_account.create",
            id,
            draft.org,
            &f.name,
        )
        .await?;
        tx.commit().await.map_err(db)?;
        Ok(AccountRow {
            id,
            version: u64::try_from(version).map_err(|_| corrupt("version"))?,
            draft: draft.clone(),
        })
    }

    async fn update(
        &self,
        audit: &AuditEntry,
        id: SubscriptionAccountId,
        expected_version: u64,
        draft: &AccountDraft,
    ) -> Result<AccountRow, SubscriptionStoreError> {
        let f = &draft.fields;
        let expected = i64::try_from(expected_version).map_err(|_| corrupt("version"))?;
        let mut tx = self.pool.begin().await.map_err(db)?;
        let updated = sqlx::query_scalar!(
            r#"UPDATE subscription_accounts
               SET name = $3, provider = $4, account_id = $5, label = $6, monthly_fee = $7,
                   currency = $8, billing_period_start = $9::text::date,
                   version = version + 1, updated_at = now()
               WHERE id = $1 AND version = $2 AND deleted_at IS NULL
                 AND owner_org IS NOT DISTINCT FROM $10
               RETURNING version AS "version!""#,
            to_uuid(id.ulid()),
            expected,
            f.name,
            f.provider,
            f.account_id,
            f.label,
            f.monthly_fee,
            f.currency,
            f.billing_period_start.to_string(),
            draft.org.map(|o| to_uuid(o.ulid())),
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(write_error)?;
        let Some(version) = updated else {
            return Err(self.miss(&mut tx, id, draft.org).await);
        };
        audit_and_bump(
            &mut tx,
            audit,
            "subscription_account.update",
            id,
            draft.org,
            &f.name,
        )
        .await?;
        tx.commit().await.map_err(db)?;
        Ok(AccountRow {
            id,
            version: u64::try_from(version).map_err(|_| corrupt("version"))?,
            draft: draft.clone(),
        })
    }

    async fn delete(
        &self,
        audit: &AuditEntry,
        id: SubscriptionAccountId,
        scope: Option<OrgId>,
        expected_version: u64,
    ) -> Result<(), SubscriptionStoreError> {
        let expected = i64::try_from(expected_version).map_err(|_| corrupt("version"))?;
        let mut tx = self.pool.begin().await.map_err(db)?;
        let name = sqlx::query_scalar!(
            "UPDATE subscription_accounts
             SET deleted_at = now(), version = version + 1, updated_at = now()
             WHERE id = $1 AND version = $2 AND deleted_at IS NULL
               AND owner_org IS NOT DISTINCT FROM $3
             RETURNING name",
            to_uuid(id.ulid()),
            expected,
            scope.map(|o| to_uuid(o.ulid())),
        )
        .fetch_optional(&mut *tx)
        .await
        .map_err(db)?;
        let Some(name) = name else {
            return Err(self.miss(&mut tx, id, scope).await);
        };
        audit_and_bump(
            &mut tx,
            audit,
            "subscription_account.delete",
            id,
            scope,
            &name,
        )
        .await?;
        tx.commit().await.map_err(db)
    }
}
