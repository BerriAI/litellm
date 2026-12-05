//! Read use cases of guardrail usage (design §8.22.6): daily totals from `guardrail_rollups` and
//! the per-request outcomes of `guardrail_results`. Rows carry the organization they belong to,
//! so a caller sees only the organizations it may read, and a platform reader sees all.

use jiff::civil::Date;
use litellm_domain::ids::GuardrailId;
pub use litellm_ports::guardrail::{
    GuardrailUsageRepo, ResultLogCursor, ResultLogFilter, ResultLogRow, UsageBucket,
    UsageDayBucket, UsageTotals, UsageWindow,
};
use litellm_ports::integration::Visibility;

use super::admin::{
    Actor, GuardrailAdminError, Page, invalid, page_limit, readable, store_failure, target_of,
    visibility,
};

pub const MAX_WINDOW_DAYS: i64 = 366;

/// A window of whole days. Both ends are optional, and when both are given they must be in
/// order and no more than a year apart.
pub fn usage_window(
    from: Option<Date>,
    to: Option<Date>,
) -> Result<UsageWindow, GuardrailAdminError> {
    if let (Some(from), Some(to)) = (from, to) {
        let days = from
            .until(to)
            .map(|span| i64::from(span.get_days()))
            .map_err(|_| invalid("to", "window"))?;
        if !(0..=MAX_WINDOW_DAYS).contains(&days) {
            return Err(invalid("to", "window"));
        }
    }
    Ok(UsageWindow { from, to })
}

pub struct GuardrailUsage<S> {
    store: S,
}

impl<S: GuardrailUsageRepo> GuardrailUsage<S> {
    pub fn new(store: S) -> Self {
        Self { store }
    }

    fn reach(&self, actor: &Actor) -> Result<Visibility, GuardrailAdminError> {
        let granted = visibility(actor);
        let reach = Visibility {
            platform: granted.platform && readable(actor, &target_of(None)).is_ok(),
            orgs: granted
                .orgs
                .into_iter()
                .filter(|org| readable(actor, &target_of(Some(*org))).is_ok())
                .collect(),
            teams: Vec::new(),
        };
        if reach.platform || !reach.orgs.is_empty() {
            Ok(reach)
        } else {
            Err(GuardrailAdminError::Forbidden)
        }
    }

    pub async fn overview(
        &self,
        actor: &Actor,
        window: UsageWindow,
    ) -> Result<Vec<UsageBucket>, GuardrailAdminError> {
        self.store
            .overview(&self.reach(actor)?, window)
            .await
            .map_err(store_failure)
    }

    pub async fn detail(
        &self,
        actor: &Actor,
        guardrail: GuardrailId,
        window: UsageWindow,
    ) -> Result<Vec<UsageDayBucket>, GuardrailAdminError> {
        self.store
            .daily(&self.reach(actor)?, guardrail, window)
            .await
            .map_err(store_failure)
    }

    pub async fn logs(
        &self,
        actor: &Actor,
        filter: &ResultLogFilter,
        window: UsageWindow,
        after: Option<&ResultLogCursor>,
        limit: Option<u32>,
    ) -> Result<Page<ResultLogRow, ResultLogCursor>, GuardrailAdminError> {
        let limit = page_limit(limit)?;
        let items = self
            .store
            .results(&self.reach(actor)?, filter, window, after, limit)
            .await
            .map_err(store_failure)?;
        let next = (items.len() == usize::try_from(limit).unwrap_or(usize::MAX))
            .then(|| items.last())
            .flatten()
            .map(|row| ResultLogCursor {
                created_micros: row.created_micros,
                request_id: row.request_id,
                guardrail: row.guardrail,
                mode: row.mode.clone(),
            });
        Ok(Page { items, next })
    }
}
