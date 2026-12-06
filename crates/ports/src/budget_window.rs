//! Provider budget routing (design §8.24.8): the shared window counters the router reads, the
//! settled spend that feeds them, and the stored provider budgets.
//!
//! The counters are a routing preference, never the hard budget of §8.2: a store that is down
//! makes the filter step aside, it never blocks a call.

use std::future::Future;
use std::time::Duration;

use futures_util::future::BoxFuture;
use litellm_domain::ids::{DeploymentId, OrgId, ProviderBudgetId};
use litellm_domain::router::budget_window::{BudgetPeriod, CounterKey};
use rust_decimal::Decimal;

use crate::tenancy::AuditEntry;

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum BudgetWindowError {
    #[error("the window counters are unavailable")]
    Unavailable,
    #[error("the counter amount cannot be stored: {0}")]
    Amount(String),
}

/// The window counters, one per `(kind, id, window start)` (key `lgw:bw:...`).
pub trait BudgetWindow: Send + Sync {
    /// Adds `amount` to the counter; the counter lives `ttl` after its last addition, so a
    /// window that ended leaves nothing behind.
    fn add<'a>(
        &'a self,
        key: &'a CounterKey,
        amount: Decimal,
        ttl: Duration,
    ) -> BoxFuture<'a, Result<(), BudgetWindowError>>;

    /// The spend of every key in one round trip, zero for a counter that does not exist.
    fn read_many<'a>(
        &'a self,
        keys: &'a [CounterKey],
    ) -> BoxFuture<'a, Result<Vec<Decimal>, BudgetWindowError>>;
}

/// What one settled model call cost on one deployment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DeploymentSpend {
    pub deployment: DeploymentId,
    pub amount: Decimal,
}

/// Told, after a settlement transaction committed, what its model calls cost. The ledger is
/// already written when this runs; the implementation must not wait on anything slow.
pub trait SettledSpend: Send + Sync {
    fn settled(&self, spend: Vec<DeploymentSpend>);
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoredProviderBudget {
    pub id: ProviderBudgetId,
    /// `None` is the platform-wide budget.
    pub owner_org: Option<OrgId>,
    pub provider: String,
    /// `None` is no limit: the provider is never left out for its spend.
    pub budget_limit: Option<Decimal>,
    pub period: BudgetPeriod,
    pub created_at: jiff::Timestamp,
    pub updated_at: jiff::Timestamp,
    pub version: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NewProviderBudget {
    pub id: ProviderBudgetId,
    pub owner_org: Option<OrgId>,
    pub provider: String,
    pub budget_limit: Option<Decimal>,
    pub period: BudgetPeriod,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProviderBudgetSettings {
    pub budget_limit: Option<Decimal>,
    pub period: BudgetPeriod,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ProviderBudgetRepoError {
    #[error("not found")]
    NotFound,
    #[error("the scope already has a budget for the provider")]
    Duplicate,
    #[error("the organization does not exist")]
    DanglingReference,
    #[error("the provider budget changed since it was read")]
    VersionConflict,
    #[error("database error: {0}")]
    Db(String),
}

/// Provider budgets in PostgreSQL. Every write bumps the configuration revision of its scope and
/// records its audit entry in the same transaction.
pub trait ProviderBudgetRepo: Send + Sync {
    fn create(
        &self,
        audit: &AuditEntry,
        new: &NewProviderBudget,
    ) -> impl Future<Output = Result<StoredProviderBudget, ProviderBudgetRepoError>> + Send;

    fn get(
        &self,
        id: ProviderBudgetId,
    ) -> impl Future<Output = Result<Option<StoredProviderBudget>, ProviderBudgetRepoError>> + Send;

    fn list_all(
        &self,
    ) -> impl Future<Output = Result<Vec<StoredProviderBudget>, ProviderBudgetRepoError>> + Send;

    /// The budgets an administrator's visible scope `reach` covers: every budget, or those owned by
    /// its organizations.
    fn list_in(
        &self,
        reach: &crate::platform::AdminReach,
    ) -> impl Future<Output = Result<Vec<StoredProviderBudget>, ProviderBudgetRepoError>> + Send;

    fn update(
        &self,
        audit: &AuditEntry,
        id: ProviderBudgetId,
        expected_version: u64,
        settings: &ProviderBudgetSettings,
    ) -> impl Future<Output = Result<u64, ProviderBudgetRepoError>> + Send;

    fn delete(
        &self,
        audit: &AuditEntry,
        id: ProviderBudgetId,
    ) -> impl Future<Output = Result<(), ProviderBudgetRepoError>> + Send;
}
