//! Price backfill (design §8.4.2.3, plan D37): once an override version prices a model, the
//! usage events of that model that settled `price_missing` and are still within retention get a
//! `spend_adjustment` event for the meters they could not be priced for. A later version adds
//! only what the earlier adjustments did not already add, and a version is recorded as done
//! only after every event was handled, so an interrupted run is repeated by the next one.

use std::num::NonZeroU32;
use std::time::Duration;

use litellm_domain::cost::apply::PricingContext;
use litellm_domain::cost::backfill::{ModelPrices, OverrideError, adjustment, parse_model_prices};
use litellm_domain::cost::version::{OverridesRevision, PriceVersion};
use litellm_domain::ids::EventId;
use litellm_domain::money::Money;
use litellm_domain::router::policy::CAPTURE_PLACEHOLDER;
use litellm_ports::billing::{
    AdjustmentItem, BackfillCandidate, EventCursor, PricingError, PricingRepo,
};
use litellm_ports::clock::IdGen;
use litellm_ports::jobs::LeaderLease;

/// What bounds a run.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BackfillConfig {
    /// How far back events are backfilled; older events are left as they settled.
    pub retention: Duration,
    /// Events read and adjusted per transaction.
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
    /// Events that could not be priced; the version is not recorded and the next run tries again.
    #[error("{failed} events of override version {revision} could not be adjusted")]
    Incomplete { revision: u64, failed: u64 },
}

/// What a finished run did, for one override version.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct BackfillReport {
    pub revision: u64,
    pub applied: u64,
    pub already_applied: u64,
    /// Events whose model the version does not price, or adds nothing for.
    pub unchanged: u64,
    /// Events of a wildcard deployment or without a deployment: their model is not recorded.
    pub unresolved: u64,
}

enum Outcome {
    Adjust(AdjustmentItem),
    Unchanged,
    Unresolved,
}

/// Backfills the newest override version nobody finished; `None` when there is none.
pub async fn run<R: PricingRepo, G: IdGen>(
    repo: &R,
    ids: &G,
    lease: &LeaderLease,
    cfg: BackfillConfig,
) -> Result<Option<BackfillReport>, BackfillError> {
    let Some(pending) = repo.pending_overrides().await? else {
        return Ok(None);
    };
    let revision = pending.revision;
    let parsed = parse_model_prices(&pending.content)
        .map_err(|source| BackfillError::Overrides { revision, source })?;
    for (model, error) in &parsed.rejected {
        tracing::error!(event = "price_override_rejected", revision, model, %error);
    }
    let mut report = BackfillReport {
        revision,
        ..BackfillReport::default()
    };
    let mut failed = 0_u64;
    let mut after: Option<EventCursor> = None;
    loop {
        let page = repo
            .missing_since(revision, cfg.retention, after, cfg.batch.get())
            .await?;
        let mut items = Vec::new();
        for candidate in &page {
            match outcome(&parsed.prices, ids, revision, candidate) {
                Ok(Outcome::Adjust(item)) => items.push(item),
                Ok(Outcome::Unchanged) => report.unchanged += 1,
                Ok(Outcome::Unresolved) => report.unresolved += 1,
                Err(error) => {
                    failed += 1;
                    tracing::error!(
                        event = "price_backfill_event_failed",
                        revision,
                        spend_event = %candidate.at.event_id,
                        %error
                    );
                }
            }
        }
        if !items.is_empty() {
            let applied = repo.apply_adjustments(lease, revision, items).await?;
            report.applied += u64::from(applied.applied);
            report.already_applied += u64::from(applied.already_applied);
        }
        after = page.last().map(|candidate| candidate.at);
        if page.len() < usize::try_from(cfg.batch.get()).unwrap_or(usize::MAX) {
            break;
        }
    }
    if failed > 0 {
        return Err(BackfillError::Incomplete { revision, failed });
    }
    repo.mark_revision(lease, revision).await?;
    Ok(Some(report))
}

/// What the version adds for one event: the original's missing meters priced under the model's
/// entry, less what earlier adjustments added. A version that prices them lower adds nothing.
fn outcome<G: IdGen>(
    prices: &ModelPrices,
    ids: &G,
    revision: u64,
    candidate: &BackfillCandidate,
) -> Result<Outcome, litellm_domain::cost::apply::CostError> {
    let Some(model) = candidate
        .upstream_model
        .as_deref()
        .filter(|model| !model.contains(CAPTURE_PLACEHOLDER))
    else {
        return Ok(Outcome::Unresolved);
    };
    let provider = candidate.provider.as_deref().unwrap_or_default();
    let Some(entry) = prices.lookup(provider, model) else {
        return Ok(Outcome::Unchanged);
    };
    let ctx = PricingContext {
        at: candidate.at.event_at,
        explicit_cache: false,
        price_version: PriceVersion {
            catalog: candidate.price_version.catalog,
            overrides: OverridesRevision(revision),
        },
    };
    let breakdown = adjustment(&candidate.detail, &candidate.missing, entry, &ctx)?;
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
