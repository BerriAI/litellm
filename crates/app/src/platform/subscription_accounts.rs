//! Management of the subscription accounts (design §8.23.20, §8.11.7): who may write which
//! account, the rules an account must satisfy, and the fixed cost of a date range.
//!
//! A gateway-wide account is the platform's: it is authorized against a target without an
//! organization, which no organization role reaches. An organization's account is its
//! administrator's. The fixed cost is computed when a range is asked for and never written to a
//! ledger.

use jiff::civil::Date;
use litellm_domain::admin::{VisibleScope, visible_scope};
use litellm_domain::authz::{Action, AdminResource};
use litellm_domain::ids::{EventId, SubscriptionAccountId};
use litellm_domain::platform::subscription::{
    AccountFields, BillingPeriod, MAX_USAGE_DAYS, SUBSCRIPTION_BACKED_PROVIDERS, billing_periods,
    fixed_cost, validate,
};
use litellm_ports::clock::IdGen;
use litellm_ports::idempotency::{IdemOutcome, IdempotencyKey, IdempotencyLedger};
pub use litellm_ports::subscription::{AccountDraft, AccountRow};
use litellm_ports::subscription::{
    AccountVisibility, SubscriptionAdminRepo, SubscriptionStoreError,
};
use litellm_ports::tenancy::Actor;
use rust_decimal::Decimal;
use serde_json::{Value, json};

use super::allowed;
use crate::admin::failure::{AdminFailure, FieldError};
use crate::admin::idempotent::{principal_id, request_digest};
use crate::admin::spend::parse_day;
use crate::admin::tenancy::audit_entry;

/// What a create answered.
#[derive(Debug, Clone, PartialEq)]
pub enum Created {
    New(Box<AccountRow>),
    /// The same request already ran: what it answered.
    Replay(Value),
}

/// The fields of an account a PATCH changes; `None` leaves a field alone, the inner `None` of the
/// label clears it. The owner, the provider and the provider account never change.
#[derive(Debug, Clone, Default)]
pub struct AccountPatch {
    pub name: Option<String>,
    pub label: Option<Option<String>>,
    pub monthly_fee: Option<Decimal>,
    pub currency: Option<String>,
    pub billing_period_start: Option<Date>,
}

impl AccountPatch {
    fn apply(self, mut fields: AccountFields) -> AccountFields {
        if let Some(name) = self.name {
            fields.name = name;
        }
        if let Some(label) = self.label {
            fields.label = label;
        }
        if let Some(fee) = self.monthly_fee {
            fields.monthly_fee = fee;
        }
        if let Some(currency) = self.currency {
            fields.currency = currency;
        }
        if let Some(start) = self.billing_period_start {
            fields.billing_period_start = start;
        }
        fields
    }
}

/// One account of a usage reply: its fee, the model groups it covers and the fixed cost of the
/// range, in the account's own currency.
#[derive(Debug, Clone, PartialEq)]
pub struct AccountUsage {
    pub account: AccountRow,
    pub deployments: Vec<String>,
    pub billing_periods: Vec<BillingPeriod>,
    pub fixed_cost: Decimal,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Usage {
    pub start_date: Date,
    pub end_date: Date,
    pub accounts: Vec<AccountUsage>,
}

/// The providers an account may be recorded for.
pub fn subscription_providers() -> [&'static str; 1] {
    SUBSCRIPTION_BACKED_PROVIDERS
}

/// An account as the API shows it.
pub fn account_json(row: &AccountRow) -> Value {
    let f = &row.draft.fields;
    json!({
        "id": row.id,
        "org_id": row.draft.org,
        "name": f.name,
        "provider": f.provider,
        "account_id": f.account_id,
        "label": f.label,
        "monthly_fee": f.monthly_fee.to_string(),
        "currency": f.currency,
        "billing_period_start": f.billing_period_start.to_string(),
        "version": row.version,
    })
}

/// A usage reply as the API shows it.
pub fn usage_json(usage: &Usage) -> Value {
    json!({
        "start_date": usage.start_date.to_string(),
        "end_date": usage.end_date.to_string(),
        "subscription_providers": subscription_providers(),
        "accounts": usage.accounts.iter().map(|a| json!({
            "account": account_json(&a.account),
            "deployments": a.deployments,
            "billing_periods": a.billing_periods.iter().map(|p| json!({
                "start": p.start.to_string(),
                "end": p.end.to_string(),
            })).collect::<Vec<_>>(),
            "fixed_cost": a.fixed_cost.to_string(),
        })).collect::<Vec<_>>(),
    })
}

fn field(path: &str, reason: &str) -> AdminFailure {
    AdminFailure::Validation {
        fields: vec![FieldError {
            path: path.to_owned(),
            reason: reason.to_owned(),
        }],
    }
}

fn store_failure(error: SubscriptionStoreError) -> AdminFailure {
    match error {
        SubscriptionStoreError::Duplicate => AdminFailure::Conflict,
        SubscriptionStoreError::Conflict => AdminFailure::VersionConflict,
        SubscriptionStoreError::NotFound => AdminFailure::NotFound,
        SubscriptionStoreError::Db(detail) | SubscriptionStoreError::Corrupt(detail) => {
            tracing::error!(%detail, "subscription account storage failed");
            AdminFailure::Persistence
        }
    }
}

fn checked(fields: &AccountFields) -> Result<(), AdminFailure> {
    validate(fields).map_err(|issues| AdminFailure::Validation {
        fields: issues
            .into_iter()
            .map(|issue| FieldError {
                path: issue.path.to_owned(),
                reason: issue.reason.to_owned(),
            })
            .collect(),
    })
}

fn digest_of(draft: &AccountDraft) -> [u8; 32] {
    let f = &draft.fields;
    request_digest(
        "subscription-accounts-create",
        None,
        &json!({
            "org_id": draft.org,
            "name": f.name,
            "provider": f.provider,
            "account_id": f.account_id,
            "label": f.label,
            "monthly_fee": f.monthly_fee.to_string(),
            "currency": f.currency,
            "billing_period_start": f.billing_period_start.to_string(),
        }),
    )
}

/// The management use cases of the accounts.
pub struct SubscriptionAccountAdmin<R, I, G> {
    repo: R,
    idempotency: I,
    ids: G,
}

impl<R, I, G> SubscriptionAccountAdmin<R, I, G>
where
    R: SubscriptionAdminRepo,
    I: IdempotencyLedger,
    G: IdGen,
{
    pub fn new(repo: R, idempotency: I, ids: G) -> Self {
        Self {
            repo,
            idempotency,
            ids,
        }
    }

    /// A write to a missing account and to one the caller cannot see are both refused alike,
    /// except for a caller who may write everywhere (D3).
    fn write_denied(actor: &Actor) -> AdminFailure {
        if allowed(
            actor,
            Action::Write(AdminResource::SubscriptionAccounts),
            None,
        ) {
            AdminFailure::NotFound
        } else {
            AdminFailure::Forbidden
        }
    }

    async fn load_for_write(
        &self,
        actor: &Actor,
        id: SubscriptionAccountId,
    ) -> Result<AccountRow, AdminFailure> {
        let row = match self.repo.get(id).await {
            Ok(row) => row,
            Err(SubscriptionStoreError::NotFound) => return Err(Self::write_denied(actor)),
            Err(other) => return Err(store_failure(other)),
        };
        if allowed(
            actor,
            Action::Write(AdminResource::SubscriptionAccounts),
            row.draft.org,
        ) {
            Ok(row)
        } else {
            Err(AdminFailure::Forbidden)
        }
    }

    /// The accounts the caller may read, as a query bound; a caller that reads none is refused.
    fn visibility(actor: &Actor) -> Result<AccountVisibility, AdminFailure> {
        match visible_scope(&actor.subject, AdminResource::SubscriptionAccounts) {
            VisibleScope::Platform => Ok(AccountVisibility::All),
            VisibleScope::Orgs(orgs) => Ok(AccountVisibility::Orgs(orgs.into_iter().collect())),
            VisibleScope::Scoped { orgs, .. } if !orgs.is_empty() => {
                Ok(AccountVisibility::Orgs(orgs.into_iter().collect()))
            }
            _ => Err(AdminFailure::Forbidden),
        }
    }

    /// The account `id`, if the caller may read it; a missing one and one the caller cannot see
    /// are the same `NotFound` (D3).
    pub async fn get(
        &self,
        actor: &Actor,
        id: SubscriptionAccountId,
    ) -> Result<AccountRow, AdminFailure> {
        let row = self.repo.get(id).await.map_err(store_failure)?;
        if allowed(
            actor,
            Action::Read(AdminResource::SubscriptionAccounts),
            row.draft.org,
        ) {
            Ok(row)
        } else {
            Err(AdminFailure::NotFound)
        }
    }

    /// The accounts the caller may read, ordered by id after `after`.
    pub async fn list(
        &self,
        actor: &Actor,
        after: Option<SubscriptionAccountId>,
        limit: u32,
    ) -> Result<Vec<AccountRow>, AdminFailure> {
        let visible = Self::visibility(actor)?;
        self.repo
            .list(&visible, after, limit)
            .await
            .map_err(store_failure)
    }

    /// The accounts the caller may read with the fixed cost of `[start_date, end_date]`: the fee
    /// once per billing period that starts inside the range, however many deployments share the
    /// account.
    pub async fn usage(
        &self,
        actor: &Actor,
        start_date: Option<&str>,
        end_date: Option<&str>,
    ) -> Result<Usage, AdminFailure> {
        let visible = Self::visibility(actor)?;
        let start = parse_day("start_date", start_date)?;
        let end = parse_day("end_date", end_date)?;
        if end < start {
            return Err(field("end_date", "must not be before `start_date`"));
        }
        let days = start
            .until(end)
            .map_err(|_| field("end_date", "is out of range"))?
            .get_days();
        if days > MAX_USAGE_DAYS {
            return Err(field(
                "end_date",
                &format!("the range may span at most {MAX_USAGE_DAYS} days"),
            ));
        }
        let rows = self
            .repo
            .usage_rows(&visible)
            .await
            .map_err(store_failure)?;
        let accounts = rows
            .into_iter()
            .map(|(account, deployments)| {
                let periods =
                    billing_periods(account.draft.fields.billing_period_start, start, end);
                let cost = fixed_cost(account.draft.fields.monthly_fee, periods.len());
                AccountUsage {
                    account,
                    deployments,
                    billing_periods: periods,
                    fixed_cost: cost,
                }
            })
            .collect();
        Ok(Usage {
            start_date: start,
            end_date: end,
            accounts,
        })
    }

    /// Creates the account `draft` describes (its `org` is the owner) under the caller's
    /// idempotency key.
    pub async fn create(
        &self,
        actor: &Actor,
        idem_key: &str,
        draft: AccountDraft,
    ) -> Result<Created, AdminFailure> {
        if !allowed(
            actor,
            Action::Write(AdminResource::SubscriptionAccounts),
            draft.org,
        ) {
            return Err(AdminFailure::Forbidden);
        }
        checked(&draft.fields)?;
        let record = IdempotencyKey {
            principal_id: principal_id(actor),
            key: idem_key.to_owned(),
            request_sha256: digest_of(&draft),
        };
        match self.idempotency.begin(&record).await {
            Err(error) => {
                tracing::error!(%error, "the idempotency claim of an account create failed");
                return Err(AdminFailure::Persistence);
            }
            Ok(IdemOutcome::Fresh) => {}
            Ok(IdemOutcome::Mismatch) => return Err(AdminFailure::IdempotencyMismatch),
            Ok(IdemOutcome::Replay { status: 0, .. }) => {
                return Err(AdminFailure::IdempotencyInProgress);
            }
            Ok(IdemOutcome::Replay {
                body: Some(body), ..
            }) => return Ok(Created::Replay(body)),
            Ok(IdemOutcome::Replay { body: None, .. }) => return Err(AdminFailure::Persistence),
        }
        let id = SubscriptionAccountId::new(self.ids.ulid());
        let audit = audit_entry(actor, EventId::new(self.ids.ulid()));
        match self.repo.create(&audit, id, &draft).await {
            Ok(row) => {
                if let Err(error) = self
                    .idempotency
                    .complete(&record, 201, &account_json(&row))
                    .await
                {
                    tracing::error!(%error, "the idempotency record of an account create was not completed");
                }
                Ok(Created::New(Box::new(row)))
            }
            Err(error) => {
                if let Err(release) = self.idempotency.abandon(&record).await {
                    tracing::error!(error = %release, "an idempotency record could not be released");
                }
                Err(store_failure(error))
            }
        }
    }

    /// Changes the account `id` at `expected_version`.
    pub async fn update(
        &self,
        actor: &Actor,
        id: SubscriptionAccountId,
        expected_version: u64,
        patch: AccountPatch,
    ) -> Result<AccountRow, AdminFailure> {
        let current = self.load_for_write(actor, id).await?;
        if current.version != expected_version {
            return Err(AdminFailure::VersionConflict);
        }
        let draft = AccountDraft {
            org: current.draft.org,
            fields: patch.apply(current.draft.fields),
        };
        checked(&draft.fields)?;
        let audit = audit_entry(actor, EventId::new(self.ids.ulid()));
        self.repo
            .update(&audit, id, expected_version, &draft)
            .await
            .map_err(store_failure)
    }

    /// Deletes the account `id`; at `expected_version` when the caller names one.
    pub async fn delete(
        &self,
        actor: &Actor,
        id: SubscriptionAccountId,
        expected_version: Option<u64>,
    ) -> Result<(), AdminFailure> {
        let current = self.load_for_write(actor, id).await?;
        let version = expected_version.unwrap_or(current.version);
        let audit = audit_entry(actor, EventId::new(self.ids.ulid()));
        self.repo
            .delete(&audit, id, current.draft.org, version)
            .await
            .map_err(store_failure)
    }
}

/// What the HTTP layer needs from the account use cases.
pub trait SubscriptionAccountFlows: Send + Sync + 'static {
    fn list(
        &self,
        actor: &Actor,
        after: Option<SubscriptionAccountId>,
        limit: u32,
    ) -> impl std::future::Future<Output = Result<Vec<AccountRow>, AdminFailure>> + Send;

    fn get(
        &self,
        actor: &Actor,
        id: SubscriptionAccountId,
    ) -> impl std::future::Future<Output = Result<AccountRow, AdminFailure>> + Send;

    fn usage(
        &self,
        actor: &Actor,
        start_date: Option<&str>,
        end_date: Option<&str>,
    ) -> impl std::future::Future<Output = Result<Usage, AdminFailure>> + Send;

    fn create(
        &self,
        actor: &Actor,
        idem_key: &str,
        draft: AccountDraft,
    ) -> impl std::future::Future<Output = Result<Created, AdminFailure>> + Send;

    fn update(
        &self,
        actor: &Actor,
        id: SubscriptionAccountId,
        expected_version: u64,
        patch: AccountPatch,
    ) -> impl std::future::Future<Output = Result<AccountRow, AdminFailure>> + Send;

    fn delete(
        &self,
        actor: &Actor,
        id: SubscriptionAccountId,
        expected_version: Option<u64>,
    ) -> impl std::future::Future<Output = Result<(), AdminFailure>> + Send;
}

impl<R, I, G> SubscriptionAccountFlows for SubscriptionAccountAdmin<R, I, G>
where
    R: SubscriptionAdminRepo + 'static,
    I: IdempotencyLedger + 'static,
    G: IdGen + 'static,
{
    async fn list(
        &self,
        actor: &Actor,
        after: Option<SubscriptionAccountId>,
        limit: u32,
    ) -> Result<Vec<AccountRow>, AdminFailure> {
        SubscriptionAccountAdmin::list(self, actor, after, limit).await
    }

    async fn get(
        &self,
        actor: &Actor,
        id: SubscriptionAccountId,
    ) -> Result<AccountRow, AdminFailure> {
        SubscriptionAccountAdmin::get(self, actor, id).await
    }

    async fn usage(
        &self,
        actor: &Actor,
        start_date: Option<&str>,
        end_date: Option<&str>,
    ) -> Result<Usage, AdminFailure> {
        SubscriptionAccountAdmin::usage(self, actor, start_date, end_date).await
    }

    async fn create(
        &self,
        actor: &Actor,
        idem_key: &str,
        draft: AccountDraft,
    ) -> Result<Created, AdminFailure> {
        SubscriptionAccountAdmin::create(self, actor, idem_key, draft).await
    }

    async fn update(
        &self,
        actor: &Actor,
        id: SubscriptionAccountId,
        expected_version: u64,
        patch: AccountPatch,
    ) -> Result<AccountRow, AdminFailure> {
        SubscriptionAccountAdmin::update(self, actor, id, expected_version, patch).await
    }

    async fn delete(
        &self,
        actor: &Actor,
        id: SubscriptionAccountId,
        expected_version: Option<u64>,
    ) -> Result<(), AdminFailure> {
        SubscriptionAccountAdmin::delete(self, actor, id, expected_version).await
    }
}
