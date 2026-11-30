//! Reading the current budget accounts of one owner (design §8.11 `budget-balances`; plan P10
//! Task 13).

use std::future::Future;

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

pub trait BudgetReadRepo: Send + Sync {
    /// The accounts of `(scope_kind, scope_id)` whose period contains now (UTC), every period
    /// type and resource included, ordered by period and resource.
    /// `resource_kind` keeps only the accounts of that resource kind (`Some("-")`: the owner's own
    /// budget, no resource).
    fn current_balances(
        &self,
        scope_kind: &str,
        scope_id: &str,
        resource_kind: Option<&str>,
    ) -> impl Future<Output = Result<Vec<BalanceRow>, TenancyError>> + Send;

    /// The current accounts of the user's own scopes: its memberships and the keys it owns.
    fn current_balances_of_user(
        &self,
        user: litellm_domain::ids::UserId,
        resource_kind: Option<&str>,
    ) -> impl Future<Output = Result<Vec<BalanceRow>, TenancyError>> + Send;
}
