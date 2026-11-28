//! Customer budgets selected for a single request.

use jiff::Timestamp;
use litellm_callbacks_budgets::CustomerWindow;
use litellm_gateway_auth_core::{
    customer::{CustomerHierarchy, CustomerScope},
    record::BudgetWindow,
};
use litellm_redis_store::spend_counters::{CustomerScope as Scope, SpendCounter};

pub(super) fn scopes(
    hierarchy: &CustomerHierarchy,
) -> impl Iterator<Item = (Scope, &CustomerScope)> {
    std::iter::once((Scope::Organization, &hierarchy.organization))
        .chain(hierarchy.team().map(|scope| (Scope::Team, scope)))
        .chain(
            hierarchy
                .member
                .as_ref()
                .map(|scope| (Scope::Member, scope)),
        )
}

pub(crate) fn supported(hierarchy: &CustomerHierarchy) -> bool {
    scopes(hierarchy).all(|(_, scope)| {
        scope.budget_reset_at.is_none()
            && scope.budget_limits.is_empty()
            && scope.allowed_models.as_ref().is_none_or(Vec::is_empty)
            && scope.rpm_limit.is_none()
            && scope.tpm_limit.is_none()
            && scope
                .model_rpm_limit
                .as_ref()
                .is_none_or(|limits| limits.is_empty())
            && scope
                .model_tpm_limit
                .as_ref()
                .is_none_or(|limits| limits.is_empty())
    })
}

pub(super) fn window(
    kind: Scope,
    scope: &CustomerScope,
    budget: &BudgetWindow,
) -> Option<CustomerWindow> {
    let start = budget.window_start?;
    let start = Timestamp::from_millisecond(start.as_millisecond()).ok()?;
    Some(CustomerWindow {
        counter_key: SpendCounter::customer_window(
            kind.clone(),
            &scope.id,
            &budget.budget_duration,
            start,
        ),
        entity_type: kind.to_string(),
        entity_id: scope.id.clone(),
        window_duration: Some(budget.budget_duration.clone()),
        window_start: Some(start.to_string()),
    })
}
