//! Reading the current budget accounts of one owner (design §8.11 `budget-balances`; plan P10
//! Task 13).

use std::future::Future;

use litellm_domain::ids::{ApiKeyId, OrgId, TeamId, UserId};
use litellm_domain::money::Money;

use crate::tenancy::TenancyError;

/// One budget account of the current period: what is settled, what is held, what was credited by
/// adjustments and the limits it enforces.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BalanceRow {
    pub scope_kind: String,
    pub scope_id: String,
    pub resource_kind: Option<String>,
    pub resource_id: Option<String>,
    pub period: String,
    pub period_start: String,
    pub hard_limit: Option<Money>,
    pub soft_limit: Option<Money>,
    pub settled: Money,
    pub reserved: Money,
    pub adjustments: Money,
}

/// Where a user may read its own balances: everywhere, or in these organizations and teams.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct BalanceReach {
    pub all: bool,
    pub orgs: Vec<OrgId>,
    pub teams: Vec<TeamId>,
}

pub trait BudgetReadRepo: Send + Sync {
    /// The accounts of `(scope_kind, scope_id)` whose period contains now (UTC), every period
    /// type and resource included, ordered by period and resource. `resource_kind` keeps only
    /// the accounts of that resource kind (`Some("-")`: the owner's own budget, no resource).
    fn current_balances(
        &self,
        scope_kind: &str,
        scope_id: &str,
        resource_kind: Option<&str>,
    ) -> impl Future<Output = Result<Vec<BalanceRow>, TenancyError>> + Send;

    /// The current accounts of the user's own scopes (its memberships and the keys it owns) that
    /// lie in the organizations and teams `reach` names.
    fn current_balances_of_user(
        &self,
        user: UserId,
        reach: &BalanceReach,
        resource_kind: Option<&str>,
    ) -> impl Future<Output = Result<Vec<BalanceRow>, TenancyError>> + Send;

    /// The current accounts of one key's own scope (its lineage root) and nothing else.
    fn current_balances_of_key(
        &self,
        key: ApiKeyId,
        resource_kind: Option<&str>,
    ) -> impl Future<Output = Result<Vec<BalanceRow>, TenancyError>> + Send;
}
