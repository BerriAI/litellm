//! What the router profile API shows beyond the profile itself (design §8.24.4, §8.24.7): the
//! adaptive router's state, the session summary of a key, and the license allowances of the
//! gated router capabilities.
//!
//! The adaptive state is a profile read: it is visible to whoever may read the profile and shows
//! counters and cell deltas, never message content. The session summary is open to any caller
//! that has an identity of its own and only ever reads the rows written under that identity.

use std::collections::BTreeSet;
use std::sync::Arc;

use litellm_domain::admin::{VisibleScope, visible_scope};
use litellm_domain::authz::{Action, AdminResource, Caller};
use litellm_domain::ids::{ApiKeyId, OrgId, RouterProfileId, UserId};
use litellm_domain::license::feature::FeatureId;
use litellm_domain::license::gate::{Entitlement, entitled};
use litellm_domain::license::limits::{LimitCounter, counter_cap};
use litellm_domain::smart_routing::profile::{RouterKind, RouterProfileConfig};
use litellm_domain::smart_routing::rollup::bounded_session_id;
use litellm_ports::adaptive::{AdaptiveStore, AdaptiveStoreError};
use litellm_ports::router_profiles::{
    ProfileRow, ProfileVisibility, RouterProfileAdminRepo, RouterProfileStoreError,
};
use litellm_ports::smart_insight::{
    BenchmarkWindow, GroupBenchmark, InsightStoreError, RollupPrincipal, SessionRollup,
    SmartBenchmarkRepo, SmartInsightRepo,
};
use litellm_ports::tenancy::Actor;
use rust_decimal::Decimal;
use serde_json::{Value, json};

use super::adaptive::AdaptiveAccumulator;
use crate::admin::failure::{AdminFailure, FieldError};
use crate::license::LicenseHandle;
use crate::platform::allowed;

/// The router capabilities the `auto_router` license gates, in the order they are listed.
pub const GATED_CAPABILITIES: [&str; 4] = ["heuristic_v2", "capability", "llm_v2", "customization"];

/// Days a benchmark covers when the caller names none, the last day included.
const DEFAULT_WINDOW_DAYS: i64 = 30;

/// Profiles read per store page while looking for adaptive ones.
const SCAN_PAGE: u32 = 200;

/// What an availability check asks about: a profile that is saved (its capabilities count as
/// held by this router) and/or a configuration about to be saved.
#[derive(Debug, Clone)]
pub struct AvailabilityQuery {
    pub org: Option<OrgId>,
    pub profile: Option<RouterProfileId>,
    pub config: Option<Value>,
}

fn store_failure(error: RouterProfileStoreError) -> AdminFailure {
    match error {
        RouterProfileStoreError::NotFound => AdminFailure::NotFound,
        other => {
            tracing::error!(error = %other, "router profile storage failed");
            AdminFailure::Persistence
        }
    }
}

fn adaptive_failure(error: AdaptiveStoreError) -> AdminFailure {
    tracing::error!(%error, "adaptive router storage failed");
    AdminFailure::Persistence
}

fn insight_failure(error: InsightStoreError) -> AdminFailure {
    tracing::error!(%error, "smart router rollup storage failed");
    AdminFailure::Persistence
}

fn number(value: &rust_decimal::Decimal) -> Value {
    serde_json::to_value(value).unwrap_or(Value::Null)
}

/// The savings of a session: unknown (`None`) when turns were routed and neither an estimate nor
/// a saving was recorded, because zero would read as "saved nothing".
fn savings_cohort(
    turns: u64,
    estimated_turns: u64,
    spend: &rust_decimal::Decimal,
    saved: &rust_decimal::Decimal,
) -> Option<(rust_decimal::Decimal, rust_decimal::Decimal)> {
    if turns > 0 && estimated_turns == 0 && saved.is_zero() {
        return None;
    }
    Some((*saved, *spend + *saved))
}

/// The session summary as the API shows it.
pub fn session_json(session_id: &str, row: &SessionRollup) -> Value {
    let compared = savings_cohort(row.turns, row.estimated_turns, &row.cost, &row.saved_cost);
    let estimated = savings_cohort(
        row.turns,
        row.estimated_turns,
        &row.estimated_actual_cost,
        &row.estimated_saved_cost,
    );
    let baseline_model = row
        .baseline_models
        .as_object()
        .filter(|models| models.len() == 1)
        .and_then(|models| models.keys().next().cloned());
    json!({
        "session_id": session_id,
        "router": row.router,
        "router_type": row.router_type,
        "turns": row.turns,
        "last_model": row.last_model,
        "spend": number(&row.cost),
        "savings_estimated_turns": row.estimated_turns,
        "savings_estimated_actual_spend": number(&row.estimated_actual_cost),
        "saved_spend": compared.as_ref().map(|(saved, _)| number(saved)),
        "baseline_spend": compared.as_ref().map(|(_, baseline)| number(baseline)),
        "savings_estimated_baseline_spend": estimated.as_ref().map(|(_, baseline)| number(baseline)),
        "baseline_model": baseline_model,
        "baseline_models": row.baseline_models,
    })
}

/// `part / whole` in percent with two decimals; unknown when there is no whole.
fn percent(part: u64, whole: u64) -> Option<Value> {
    if whole == 0 {
        return None;
    }
    let ratio = Decimal::from(part) * Decimal::ONE_HUNDRED / Decimal::from(whole);
    Some(number(&ratio.round_dp(2)))
}

/// `total / count` with two decimals; unknown when there is nothing to average over.
fn average(total: Decimal, count: u64) -> Option<Value> {
    if count == 0 {
        return None;
    }
    Some(number(&(total / Decimal::from(count)).round_dp(2)))
}

/// One router group's benchmark as the API shows it.
pub fn benchmark_json(group: &GroupBenchmark) -> Value {
    let compared = savings_cohort(
        group.turns,
        group.estimated_turns,
        &group.cost,
        &group.saved_cost,
    );
    let saved_percent = compared.as_ref().and_then(|(saved, baseline)| {
        if baseline.is_zero() {
            None
        } else {
            Some(number(
                &(*saved * Decimal::ONE_HUNDRED / *baseline).round_dp(2),
            ))
        }
    });
    let classifier_complete = group.classifier_cost_recorded_turns >= group.turns;
    json!({
        "router": group.router,
        "router_type": group.router_type,
        "turns": group.turns,
        "total_tokens": group.total_tokens,
        "spend": number(&group.cost),
        "saved_spend": compared.as_ref().map(|(saved, _)| number(saved)),
        "baseline_spend": compared.as_ref().map(|(_, baseline)| number(baseline)),
        "saved_percent": saved_percent,
        "savings_estimated_turns": group.estimated_turns,
        "savings_estimated_actual_spend": number(&group.estimated_actual_cost),
        "savings_estimated_saved_spend": number(&group.estimated_saved_cost),
        "classifier_spend": number(&group.classifier_cost),
        "classifier_spend_complete": classifier_complete,
        "avg_tokens_per_turn": average(Decimal::from(group.total_tokens), group.token_recorded_turns),
        "sessions": group.sessions,
        "avg_turns_per_session": average(Decimal::from(group.session_turns), group.sessions),
        "avg_tokens_per_session": average(Decimal::from(group.session_tokens), group.sessions),
        "avg_session_seconds": rust_decimal::Decimal::from_f64_retain(group.session_seconds)
            .and_then(|seconds| average(seconds, group.sessions)),
        "cache": {
            "covered_turns": group.covered_turns,
            "unordered_turns": group.unordered_turns,
            "hit_percent": percent(group.cache_hits, group.covered_turns),
            "same_model_hit_percent": percent(group.same_hits, group.same_turns),
            "first_visit_hit_percent": percent(group.first_visit_hits, group.first_visit_turns),
            "return_hit_percent": percent(group.return_hits, group.return_turns),
            "return_expired_misses": group.return_expired_misses,
            "return_within_ttl_misses": group.return_within_ttl_misses,
            "ttl_5m_turns": group.ttl_5m_turns,
            "ttl_1h_turns": group.ttl_1h_turns,
        },
        "tier_turns": group.tier_turns,
    })
}

/// What a benchmark asks about; absent days default to the last [`DEFAULT_WINDOW_DAYS`] days.
#[derive(Debug, Clone, Copy)]
pub struct BenchmarkQuery {
    pub start: Option<jiff::civil::Date>,
    pub end: Option<jiff::civil::Date>,
    pub key: Option<ApiKeyId>,
    pub user: Option<UserId>,
}

fn today() -> jiff::civil::Date {
    jiff::Timestamp::now()
        .to_zoned(jiff::tz::TimeZone::UTC)
        .date()
}

fn window_of(query: BenchmarkQuery) -> Result<BenchmarkWindow, AdminFailure> {
    let end = query.end.unwrap_or_else(today);
    let start = match query.start {
        Some(start) => start,
        None => end
            .checked_sub(jiff::Span::new().days(DEFAULT_WINDOW_DAYS - 1))
            .map_err(|_| AdminFailure::Validation {
                fields: vec![FieldError {
                    path: "end_date".to_owned(),
                    reason: "out of range".to_owned(),
                }],
            })?,
    };
    if end < start {
        return Err(AdminFailure::Validation {
            fields: vec![FieldError {
                path: "end_date".to_owned(),
                reason: "must not be before start_date".to_owned(),
            }],
        });
    }
    Ok(BenchmarkWindow {
        start,
        end,
        key: query.key,
        user: query.user,
    })
}

/// The use cases behind the router profile reads that are not the profile.
pub struct RouterProfileInsight<R, S, I> {
    profiles: R,
    adaptive: S,
    rollups: I,
    instance: Arc<AdaptiveAccumulator>,
    license: LicenseHandle,
}

impl<R, S, I> RouterProfileInsight<R, S, I>
where
    R: RouterProfileAdminRepo,
    S: AdaptiveStore,
    I: SmartInsightRepo + SmartBenchmarkRepo,
{
    pub fn new(
        profiles: R,
        adaptive: S,
        rollups: I,
        instance: Arc<AdaptiveAccumulator>,
        license: LicenseHandle,
    ) -> Self {
        Self {
            profiles,
            adaptive,
            rollups,
            instance,
            license,
        }
    }

    /// The adaptive profile `id`, if the caller may read it; a missing profile, one the caller
    /// cannot see and one of another kind are the same `NotFound`.
    async fn readable_adaptive(
        &self,
        actor: &Actor,
        id: RouterProfileId,
    ) -> Result<ProfileRow, AdminFailure> {
        let row = self.profiles.get(id).await.map_err(store_failure)?;
        let visible = allowed(
            actor,
            Action::Read(AdminResource::RouterProfiles),
            row.draft.org,
        );
        if visible && row.draft.kind() == RouterKind::Adaptive {
            Ok(row)
        } else {
            Err(AdminFailure::NotFound)
        }
    }

    async fn state_of(&self, row: &ProfileRow) -> Result<Value, AdminFailure> {
        let cells = self
            .adaptive
            .cells(row.id)
            .await
            .map_err(adaptive_failure)?;
        let sessions = self
            .adaptive
            .session_totals(row.id)
            .await
            .map_err(adaptive_failure)?;
        let instance = self.instance.counters();
        Ok(json!({
            "profile_id": row.id,
            "org_id": row.draft.org,
            "name": row.draft.name,
            "cells": cells.iter().map(|cell| json!({
                "request_type": cell.request_type.name(),
                "model": cell.model,
                "alpha_delta": cell.alpha_delta,
                "beta_delta": cell.beta_delta,
                "total_samples": cell.total_samples,
            })).collect::<Vec<_>>(),
            "sessions": sessions.iter().map(|totals| json!({
                "model": totals.model,
                "sessions": totals.sessions,
                "misalignment": totals.misalignment,
                "stagnation": totals.stagnation,
                "disengagement": totals.disengagement,
                "satisfaction": totals.satisfaction,
                "failure": totals.failure,
                "loops": totals.loops,
                "exhaustion": totals.exhaustion,
            })).collect::<Vec<_>>(),
            "instance": {
                "pending_updates": instance.pending,
                "flushed_updates": instance.flushed,
                "dropped_over_cap": instance.dropped_over_cap,
                "unknown_model": instance.unknown_model,
                "failed_flushes": instance.failed_flushes,
                "dropped_pending_full": instance.dropped_pending_full,
            },
        }))
    }

    /// The state of one adaptive profile.
    pub async fn adaptive_state(
        &self,
        actor: &Actor,
        id: RouterProfileId,
    ) -> Result<Value, AdminFailure> {
        let row = self.readable_adaptive(actor, id).await?;
        self.state_of(&row).await
    }

    /// The states of the adaptive profiles the caller may read, ordered by id after `after`.
    pub async fn adaptive_states(
        &self,
        actor: &Actor,
        after: Option<RouterProfileId>,
        limit: u32,
    ) -> Result<Vec<(RouterProfileId, Value)>, AdminFailure> {
        let visibility = match visible_scope(&actor.subject, AdminResource::RouterProfiles) {
            VisibleScope::Platform => ProfileVisibility::All,
            VisibleScope::Orgs(orgs) => ProfileVisibility::Orgs(orgs.into_iter().collect()),
            VisibleScope::Scoped { orgs, .. } if !orgs.is_empty() => {
                ProfileVisibility::Orgs(orgs.into_iter().collect())
            }
            _ => return Err(AdminFailure::Forbidden),
        };
        let wanted = usize::try_from(limit).unwrap_or(usize::MAX);
        let mut cursor = after;
        let mut found: Vec<ProfileRow> = Vec::new();
        while found.len() < wanted {
            let page = self
                .profiles
                .list(&visibility, cursor, SCAN_PAGE)
                .await
                .map_err(store_failure)?;
            let Some(last) = page.last().map(|row| row.id) else {
                break;
            };
            let full = page.len() >= usize::try_from(SCAN_PAGE).unwrap_or(usize::MAX);
            found.extend(
                page.into_iter()
                    .filter(|row| row.draft.kind() == RouterKind::Adaptive),
            );
            if !full {
                break;
            }
            cursor = Some(last);
        }
        found.truncate(wanted);
        let mut states = Vec::with_capacity(found.len());
        for row in &found {
            states.push((row.id, self.state_of(row).await?));
        }
        Ok(states)
    }

    /// The caller's own auto-routed session: the rows written under the caller's key (or, for a
    /// console session, its user). A caller with neither, and a session with no flushed turn, are
    /// `NotFound`.
    pub async fn session(&self, actor: &Actor, session_id: &str) -> Result<Value, AdminFailure> {
        if session_id.trim().is_empty() {
            return Err(AdminFailure::Validation {
                fields: vec![FieldError {
                    path: "session_id".to_owned(),
                    reason: "must not be empty".to_owned(),
                }],
            });
        }
        let principal = match &actor.subject.caller {
            Caller::Key { key, .. } => RollupPrincipal::Key(*key),
            Caller::Session { user }
            | Caller::External {
                user: Some(user), ..
            } => RollupPrincipal::User(*user),
            Caller::MasterKey | Caller::External { user: None, .. } => {
                return Err(AdminFailure::NotFound);
            }
        };
        let row = self
            .rollups
            .session(principal, &bounded_session_id(session_id))
            .await
            .map_err(insight_failure)?
            .ok_or(AdminFailure::NotFound)?;
        Ok(session_json(session_id, &row))
    }

    /// The benchmarks of the router groups of profile `id` over a window, for a caller who may
    /// read the profile; a profile the caller cannot see is `NotFound`.
    pub async fn benchmarks(
        &self,
        actor: &Actor,
        id: RouterProfileId,
        query: BenchmarkQuery,
    ) -> Result<Value, AdminFailure> {
        let row = self.profiles.get(id).await.map_err(store_failure)?;
        if !allowed(
            actor,
            Action::Read(AdminResource::RouterProfiles),
            row.draft.org,
        ) {
            return Err(AdminFailure::NotFound);
        }
        let window = window_of(query)?;
        let groups = self
            .rollups
            .benchmarks(id, &window)
            .await
            .map_err(insight_failure)?;
        Ok(json!({
            "profile_id": id,
            "start_date": window.start.to_string(),
            "end_date": window.end.to_string(),
            "routers": groups.iter().map(benchmark_json).collect::<Vec<_>>(),
        }))
    }

    /// How many routers may still use each gated capability. A caller who may write profiles at
    /// `query.org` asks; the capabilities of the saved profile count as held by this router, and
    /// the configuration about to be saved is checked against what is left.
    pub async fn availability(
        &self,
        actor: &Actor,
        query: AvailabilityQuery,
    ) -> Result<Value, AdminFailure> {
        let mut owner = query.org;
        let mut owned: BTreeSet<&'static str> = BTreeSet::new();
        if let Some(id) = query.profile {
            let row = match self.profiles.get(id).await {
                Ok(row) => row,
                Err(error) => return Err(store_failure(error)),
            };
            owner = row.draft.org;
            owned = row.draft.config.licensed_capabilities();
        }
        if !allowed(actor, Action::Write(AdminResource::RouterProfiles), owner) {
            return Err(AdminFailure::Forbidden);
        }
        let claimed = match query.config {
            None => BTreeSet::new(),
            Some(config) => {
                match RouterProfileConfig::from_stored(RouterKind::Complexity, config) {
                    Ok(parsed) => parsed.licensed_capabilities(),
                    Err(issue) => {
                        return Err(AdminFailure::Validation {
                            fields: vec![FieldError {
                                path: issue.path,
                                reason: issue.code.name().to_owned(),
                            }],
                        });
                    }
                }
            }
        };
        let published = self.license.published();
        let entitled_now = matches!(
            entitled(&published.evaluation, FeatureId::AutoRouter),
            Entitlement::Entitled
        );
        let mut allowances = Vec::with_capacity(GATED_CAPABILITIES.len());
        let mut denied: Option<&'static str> = None;
        for capability in GATED_CAPABILITIES {
            let counter = LimitCounter::AutoRouter(capability.to_owned());
            let limit = counter_cap(&counter, None, entitled_now);
            let held = published.usage.get(&counter.name()).copied().unwrap_or(0);
            let mine = owned.contains(capability);
            let available = mine || limit.is_none_or(|cap| held < cap);
            if claimed.contains(capability) && !mine && !available && denied.is_none() {
                denied = Some(capability);
            }
            allowances.push(json!({
                "key": capability,
                "limit": limit,
                "remaining": limit.map(|cap| cap.saturating_sub(held)),
                "used_by_this_router": mine,
                "available": available,
            }));
        }
        Ok(json!({
            "allowances": allowances,
            "error": denied.map(|capability| {
                format!("{capability} has no available allowance; choose another option or free an existing allowance")
            }),
        }))
    }
}

/// What the HTTP layer needs from these use cases.
pub trait RouterProfileInsightFlows: Send + Sync + 'static {
    fn adaptive_state(
        &self,
        actor: &Actor,
        id: RouterProfileId,
    ) -> impl std::future::Future<Output = Result<Value, AdminFailure>> + Send;

    fn adaptive_states(
        &self,
        actor: &Actor,
        after: Option<RouterProfileId>,
        limit: u32,
    ) -> impl std::future::Future<Output = Result<Vec<(RouterProfileId, Value)>, AdminFailure>> + Send;

    fn session(
        &self,
        actor: &Actor,
        session_id: &str,
    ) -> impl std::future::Future<Output = Result<Value, AdminFailure>> + Send;

    fn availability(
        &self,
        actor: &Actor,
        query: AvailabilityQuery,
    ) -> impl std::future::Future<Output = Result<Value, AdminFailure>> + Send;

    fn benchmarks(
        &self,
        actor: &Actor,
        id: RouterProfileId,
        query: BenchmarkQuery,
    ) -> impl std::future::Future<Output = Result<Value, AdminFailure>> + Send;
}

impl<R, S, I> RouterProfileInsightFlows for RouterProfileInsight<R, S, I>
where
    R: RouterProfileAdminRepo + 'static,
    S: AdaptiveStore + 'static,
    I: SmartInsightRepo + SmartBenchmarkRepo + 'static,
{
    async fn adaptive_state(
        &self,
        actor: &Actor,
        id: RouterProfileId,
    ) -> Result<Value, AdminFailure> {
        RouterProfileInsight::adaptive_state(self, actor, id).await
    }

    async fn adaptive_states(
        &self,
        actor: &Actor,
        after: Option<RouterProfileId>,
        limit: u32,
    ) -> Result<Vec<(RouterProfileId, Value)>, AdminFailure> {
        RouterProfileInsight::adaptive_states(self, actor, after, limit).await
    }

    async fn session(&self, actor: &Actor, session_id: &str) -> Result<Value, AdminFailure> {
        RouterProfileInsight::session(self, actor, session_id).await
    }

    async fn availability(
        &self,
        actor: &Actor,
        query: AvailabilityQuery,
    ) -> Result<Value, AdminFailure> {
        RouterProfileInsight::availability(self, actor, query).await
    }

    async fn benchmarks(
        &self,
        actor: &Actor,
        id: RouterProfileId,
        query: BenchmarkQuery,
    ) -> Result<Value, AdminFailure> {
        RouterProfileInsight::benchmarks(self, actor, id, query).await
    }
}
