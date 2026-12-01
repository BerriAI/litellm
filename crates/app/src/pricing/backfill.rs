//! Price backfill (design §8.4.2.3, plan D37, ruling E-T27-1): usage events that settled
//! `price_missing` and are still within retention get a `spend_adjustment` event for the meters
//! they could not be priced for, under the newest price-override version.
//!
//! Every run scans the newest version, finished or not: an operation admitted under an older
//! version can settle after an earlier pass, and the `(event, version)` key makes a repeated
//! pass add nothing twice. A later version adds only the difference to what earlier adjustments
//! added. The amounts are net and never refunded: when a later version lowers the price of one
//! meter and prices another, the new meter's amount is first absorbed by what the lowered meter
//! was over-billed. An event that cannot be priced is skipped with an ERROR and counted, so it
//! does not keep the version from being recorded as done.

use std::num::NonZeroU32;
use std::time::Duration;

use litellm_domain::cost::apply::{CostError, PricingContext};
use std::collections::BTreeMap;

use litellm_domain::cost::backfill::{
    CostAdjustments, ModelPrices, OverrideError, ParsedOverrides, adjustment, explicit_cache,
    parse_model_prices, parse_org_prices,
};
use litellm_domain::cost::lower::LoweredEntry;
use litellm_domain::cost::version::{OverridesRevision, PriceVersion};
use litellm_domain::ids::{EventId, OrgId};
use litellm_domain::money::Money;
use litellm_domain::router::policy::CAPTURE_PLACEHOLDER;
use litellm_ports::billing::{
    ADJUSTMENT_OUTBOX_BATCH, AdjustmentItem, BackfillCandidate, EventCursor, PricingError,
    PricingRepo,
};
use litellm_ports::clock::IdGen;
use litellm_ports::jobs::LeaderLease;

/// The adjustments one run writes at most; the rest stays for the next run, which skips what is
/// already applied (a version that prices millions of events must not fill the outbox at once).
pub const MAX_ADJUSTMENTS_PER_RUN: u64 = 10_000;

/// What bounds a run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BackfillConfig {
    /// How far back events are backfilled; older events are left as they settled.
    pub retention: Duration,
    /// Events read and adjusted per transaction, at most `ADJUSTMENT_OUTBOX_BATCH`.
    pub batch: NonZeroU32,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum BackfillError {
    #[error(transparent)]
    Pricing(#[from] PricingError),
    #[error("override version {revision} is unreadable: {source}")]
    Overrides {
        revision: u64,
        source: OverrideError,
    },
}

/// What a finished run did, for the newest override version.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BackfillReport {
    pub revision: u64,
    pub applied: u64,
    pub already_applied: u64,
    /// Events whose model the version does not price, or adds nothing for.
    pub unchanged: u64,
    /// Events of a wildcard deployment that does not record the captured model, or without a
    /// deployment: their model is unknown.
    pub unresolved: u64,
    /// Events that could not be priced (an amount overflow) and were skipped.
    pub failed: u64,
    /// The run stopped at `MAX_ADJUSTMENTS_PER_RUN` with events left; the version is not recorded
    /// as done.
    pub truncated: bool,
}

enum Outcome {
    Adjust(AdjustmentItem),
    Unchanged,
    Unresolved,
}

/// Backfills the newest override version; `None` when there is none.
pub async fn run<R: PricingRepo, G: IdGen>(
    repo: &R,
    ids: &G,
    lease: &LeaderLease,
    cfg: BackfillConfig,
) -> Result<Option<BackfillReport>, BackfillError> {
    let Some(latest) = repo.latest_overrides().await? else {
        return Ok(None);
    };
    let revision = latest.revision;
    let parsed = parse_model_prices(&latest.content)
        .map_err(|source| BackfillError::Overrides { revision, source })?;
    for (model, error) in &parsed.rejected {
        tracing::error!(event = "price_override_rejected", revision, model, %error);
    }
    let mut report = BackfillReport {
        revision,
        ..BackfillReport::default()
    };
    let orgs = parse_org_prices(&latest.content)
        .map_err(|source| BackfillError::Overrides { revision, source })?;
    let adjustments = CostAdjustments::parse(&latest.content)
        .map_err(|source| BackfillError::Overrides { revision, source })?;
    let held = Held {
        global: parsed.prices,
        orgs,
        adjustments,
    };
    if !held.global.is_empty() || held.orgs.values().any(|org| !org.prices.is_empty()) {
        scan(repo, ids, lease, cfg, &held, &mut report).await?;
    }
    if !latest.finished && !report.truncated {
        repo.mark_revision(lease, revision).await?;
    }
    if report.unresolved > 0 {
        tracing::warn!(
            event = "price_backfill_unresolved",
            revision,
            unresolved = report.unresolved
        );
    }
    Ok(Some(report))
}

async fn scan<R: PricingRepo, G: IdGen>(
    repo: &R,
    ids: &G,
    lease: &LeaderLease,
    cfg: BackfillConfig,
    held: &Held,
    report: &mut BackfillReport,
) -> Result<(), BackfillError> {
    let revision = report.revision;
    let batch = cfg
        .batch
        .get()
        .min(u32::try_from(ADJUSTMENT_OUTBOX_BATCH).unwrap_or(u32::MAX));
    let mut after: Option<EventCursor> = None;
    loop {
        let page = repo
            .missing_since(revision, cfg.retention, after, batch)
            .await?;
        let mut items = Vec::new();
        for candidate in &page {
            match outcome(held, ids, revision, candidate) {
                Ok(Outcome::Adjust(item)) => items.push(item),
                Ok(Outcome::Unchanged) => report.unchanged += 1,
                Ok(Outcome::Unresolved) => report.unresolved += 1,
                Err(error) => {
                    report.failed += 1;
                    tracing::error!(
                        event = "price_backfill_event_failed",
                        revision,
                        spend_event = %candidate.at.event_id,
                        %error
                    );
                }
            }
        }
        let room = MAX_ADJUSTMENTS_PER_RUN.saturating_sub(report.applied);
        let cut = items.len() > usize::try_from(room).unwrap_or(usize::MAX);
        items.truncate(usize::try_from(room).unwrap_or(usize::MAX));
        if !items.is_empty() {
            let applied = repo.apply_adjustments(lease, revision, items).await?;
            report.applied += u64::from(applied.applied);
            report.already_applied += u64::from(applied.already_applied);
        }
        if cut || report.applied >= MAX_ADJUSTMENTS_PER_RUN {
            report.truncated = cut || page.len() == usize::try_from(batch).unwrap_or(usize::MAX);
            return Ok(());
        }
        after = page.last().map(|candidate| candidate.at);
        if page.len() < usize::try_from(batch).unwrap_or(usize::MAX) {
            return Ok(());
        }
    }
}

/// The model of an event: the deployment's, with a wildcard deployment's `{capture}` filled by
/// the model the event recorded; `None` when that is not recorded.
fn model_of(candidate: &BackfillCandidate) -> Option<String> {
    let template = candidate.upstream_model.as_deref()?;
    if !template.contains(CAPTURE_PLACEHOLDER) {
        return Some(template.to_owned());
    }
    let captured = candidate.captured_model.as_deref()?;
    Some(template.replace(CAPTURE_PLACEHOLDER, captured))
}

/// What an override version holds: the gateway-wide prices, each organization's own and the live
/// cost adjustments.
struct Held {
    global: ModelPrices,
    orgs: BTreeMap<OrgId, ParsedOverrides>,
    adjustments: CostAdjustments,
}

impl Held {
    /// The entry that prices `model` for an event of `candidate`, as settlement under this version
    /// would: the organization's entry over the gateway-wide one for a private deployment, with
    /// the cost adjustment in force when the operation was priced (its recorded instant, else the
    /// event's time) laid over the rates.
    fn entry(
        &self,
        candidate: &BackfillCandidate,
        provider: &str,
        model: &str,
    ) -> Option<LoweredEntry> {
        let own = candidate
            .owner_org
            .and_then(|org| self.orgs.get(&org))
            .and_then(|org| org.prices.lookup(provider, model));
        let base = self.global.lookup(provider, model);
        let mut entry = match (own, base) {
            (Some(own), Some(base)) => LoweredEntry {
                prices: base.prices.overlaid(&own.prices),
                adjustments: base.adjustments.clone(),
                report: base.report.clone(),
            },
            (Some(only), None) | (None, Some(only)) => only.clone(),
            (None, None) => return None,
        };
        if let Some(markup) =
            self.adjustments.resolve(
                provider,
                candidate.model_group,
                candidate.priced_at.unwrap_or(candidate.at.event_at),
            )
        {
            entry.adjustments = entry.adjustments.with_markup(markup);
        }
        Some(entry)
    }
}

/// What the version adds for one event: the original's missing meters priced under the model's
/// entry, less what earlier adjustments added. A version that prices them lower adds nothing.
fn outcome<G: IdGen>(
    held: &Held,
    ids: &G,
    revision: u64,
    candidate: &BackfillCandidate,
) -> Result<Outcome, CostError> {
    let Some(model) = model_of(candidate) else {
        return Ok(Outcome::Unresolved);
    };
    let provider = candidate.provider.as_deref().unwrap_or_default();
    let Some(entry) = held.entry(candidate, provider, &model) else {
        return Ok(Outcome::Unchanged);
    };
    let ctx = PricingContext {
        at: candidate.at.event_at,
        explicit_cache: explicit_cache(&candidate.missing),
        price_version: PriceVersion {
            catalog: candidate.price_version.catalog,
            overrides: OverridesRevision(revision),
        },
    };
    let breakdown = adjustment(&candidate.detail, &candidate.missing, &entry, &ctx)?;
    let amount = breakdown.total.checked_sub(candidate.adjusted)?;
    if amount <= Money::ZERO {
        return Ok(Outcome::Unchanged);
    }
    Ok(Outcome::Adjust(AdjustmentItem {
        event_at: candidate.at.event_at,
        adjusts: candidate.at.event_id,
        event_id: EventId::new(ids.ulid()),
        amount,
        breakdown,
    }))
}
