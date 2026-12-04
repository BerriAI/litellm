//! Settlement of a call's operations (design §4.2 steps 8–10, §8.7.1): the pricing of an
//! operation, the items of each way a call ends, and the retries of a ledger write that
//! PostgreSQL did not confirm.

use std::collections::BTreeSet;
use std::time::Duration;

use litellm_domain::billing::CallEnd;
use litellm_domain::cost::apply::PricingContext;
use litellm_domain::cost::catalog::CatalogEntry;
use litellm_domain::cost::price::{Adjustments, Prices};
use litellm_domain::cost::version::PriceVersion;
use litellm_domain::ids::OperationId;
use litellm_domain::ids::{DeploymentId, ModelGroupId};
use litellm_domain::integrations::policy::{ContentMode, RequestOverride};
use litellm_domain::usage::detail::UsageDetail;
use litellm_domain::usage::{ServiceUnit, Usage, UsageSource};
use litellm_ports::billing::{OperationKey, SettleItem, Settled};
use litellm_ports::provider::UpstreamError;
use litellm_ports::telemetry::TokenDirections;
use rust_decimal::Decimal;
use rust_decimal::prelude::ToPrimitive;

use super::services::CallAdmission;
use crate::admission::{SettleError, Ticket};
use crate::auth::Principal;
use crate::billing::{Pricing, settle_item_for_end};
use crate::error::AppError;
use crate::integrations::CallContent;

/// Pause before the first retry of a ledger write that PostgreSQL did not confirm; it grows with each.
const SETTLE_BACKOFF: Duration = Duration::from_millis(100);

/// An attempt's admitted operation, resolved once before the dispatch so that nothing after it
/// can fail to find the operation or its admission time.
#[derive(Debug, Clone, Copy)]
pub(super) struct Admitted {
    pub(super) op: OperationId,
    pub(super) key: OperationKey,
    pub(super) event_at: jiff::Timestamp,
    /// When the operation moved to dispatched; `None` before the dispatch.
    pub(super) dispatched: Option<jiff::Timestamp>,
    /// When the stream committed its first chunks; only a stream has one.
    pub(super) first_token: Option<jiff::Timestamp>,
}

impl Admitted {
    pub(super) fn of(ticket: &Ticket, key: &OperationKey) -> Result<Admitted, AppError> {
        let op = ticket.operation(key).ok_or(AppError::Internal(
            "the attempt's operation was not admitted",
        ))?;
        let event_at = ticket
            .operations()
            .iter()
            .find(|admitted| admitted.key == *key)
            .map(|admitted| admitted.event_at)
            .ok_or(AppError::Internal(
                "the attempt's operation was not admitted",
            ))?;
        Ok(Admitted {
            op,
            key: *key,
            event_at,
            dispatched: None,
            first_token: None,
        })
    }
}

/// The prices an operation settles under: its catalog entry (a model the catalog does not price
/// settles with no rates, so its usage is reported as `price_missing`, §8.4.2.3) and the pricing
/// context of its admission.
pub(crate) struct OwnedPricing {
    prices: Prices,
    adjustments: Adjustments,
    ctx: PricingContext,
}

impl OwnedPricing {
    pub(crate) fn new(
        entry: Option<&CatalogEntry>,
        event_at: jiff::Timestamp,
        version: PriceVersion,
    ) -> OwnedPricing {
        OwnedPricing::from_rates(
            entry.map(|e| (e.lowered.prices.clone(), e.lowered.adjustments.clone())),
            event_at,
            version,
        )
    }

    /// Pricing over the rates of `rates`, none settling with no rates (usage reported as
    /// `price_missing`).
    pub(crate) fn from_rates(
        rates: Option<(Prices, Adjustments)>,
        event_at: jiff::Timestamp,
        version: PriceVersion,
    ) -> OwnedPricing {
        let (prices, adjustments) = rates.unwrap_or_default();
        OwnedPricing {
            prices,
            adjustments,
            ctx: PricingContext {
                at: event_at,
                explicit_cache: false,
                price_version: version,
            },
        }
    }

    pub(crate) fn view(&self) -> Pricing<'_> {
        Pricing {
            prices: &self.prices,
            adjustments: &self.adjustments,
            ctx: self.ctx,
        }
    }
}

/// What a call to a deployment served: the model call detail of its usage event.
pub(super) fn llm_detail(
    requested: ModelGroupId,
    served: ModelGroupId,
    deployment: DeploymentId,
    provider: &str,
    captured: Option<&str>,
    usage: Usage,
) -> UsageDetail {
    UsageDetail::Llm {
        requested_group: requested,
        served_group: served,
        deployment,
        provider: provider.to_owned(),
        captured_model: captured.map(str::to_owned),
        usage,
        cache_hit: false,
    }
}

/// How a successful call ends: on the upstream's own figures, or on the adapter's estimate.
pub(crate) fn completed(usage: &Usage) -> CallEnd {
    match usage.usage_source {
        UsageSource::Upstream => CallEnd::CompletedWithUsage,
        UsageSource::Estimated => CallEnd::CompletedEstimated,
    }
}

/// How a failed attempt ends (§8.7.1): a request that never left is not invoked; a status the adapter
/// contract declares as not billed is proven zero; any other outcome after the send (a 5xx, a
/// timeout, a reset) cannot prove that nothing was generated and settles as unknown.
pub(crate) fn failed(error: &UpstreamError, proven_zero: &BTreeSet<u16>) -> CallEnd {
    match (error.sent, error.status) {
        (false, _) => CallEnd::NotInvoked,
        (true, status) => CallEnd::ErrorBeforeCommit {
            no_charge_declared: status.is_some_and(|s| proven_zero.contains(&s)),
        },
    }
}

/// The images and the seconds of video a call generated, as the media metrics count them.
pub(super) fn media_generated(usage: &Usage) -> (u64, u64) {
    let units = |pick: fn(&ServiceUnit) -> bool| {
        usage
            .service
            .iter()
            .filter(|(unit, _)| pick(unit))
            .map(|(_, quantity)| Decimal::from(*quantity).ceil().to_u64().unwrap_or(0))
            .fold(0, u64::saturating_add)
    };
    let images = units(|unit| matches!(unit, ServiceUnit::ImageCount { .. }));
    let video = units(|unit| matches!(unit, ServiceUnit::VideoOutSeconds { .. }));
    (usage.image_out.saturating_add(images), video)
}

/// The tokens a call used, as the rate limiter counts them.
pub(super) fn tokens_of(usage: &Usage) -> u64 {
    [
        usage.input_uncached,
        usage.cache_read,
        usage.cache_write_5m,
        usage.cache_write_1h,
        usage.cache_write_12h,
        usage.output_text,
        usage.output_reasoning,
    ]
    .into_iter()
    .fold(0, u64::saturating_add)
}

/// The token directions of a call beyond input and output, as the token metric counts them.
pub(super) fn extra_tokens(usage: &Usage) -> TokenDirections {
    TokenDirections {
        cache_read: usage.cache_read,
        cache_write: [
            usage.cache_write_5m,
            usage.cache_write_1h,
            usage.cache_write_12h,
        ]
        .into_iter()
        .fold(0, u64::saturating_add),
        reasoning: usage.output_reasoning,
        audio_in: usage.audio_in,
        audio_out: usage.audio_out,
    }
}

/// The settlement item of an attempt that did not complete.
pub(super) fn failed_item(
    op: OperationId,
    error: &UpstreamError,
    proven_zero: &BTreeSet<u16>,
    detail: UsageDetail,
    pricing: &Pricing<'_>,
) -> Result<SettleItem, AppError> {
    settle_item_for_end(op, failed(error, proven_zero), detail, pricing)
        .map_err(|_| AppError::Internal("the failed attempt cannot be settled"))
}

/// Settles `items` and `ticket`'s remaining reservations, retrying a write PostgreSQL did not
/// confirm (§4.2 step 8); `actual_tokens` is what the rate limiter settles to.
pub(crate) async fn settle_with_retries(
    admission: &dyn CallAdmission,
    retries: u32,
    ticket: Ticket,
    items: Vec<SettleItem>,
    actual_tokens: u64,
) -> Result<Settled, AppError> {
    crate::request_log::RequestLogContext::with_current(|log| log.note_settlement(&items));
    let mut ticket = ticket;
    let mut items = items;
    for retry in 0..=retries {
        match admission.settle(ticket, items, actual_tokens).await {
            Ok(settled) => return Ok(settled),
            Err(SettleError::Uncertain { .. }) => return Err(AppError::SettlementUncertain),
            Err(SettleError::Failed(error)) => return Err(AppError::Admission(error.into())),
            Err(SettleError::Retry(again)) => {
                tracing::warn!(event = "settlement_retry", retry, error = %again.error);
                ticket = again.ticket;
                items = again.items;
                if retry < retries {
                    tokio::time::sleep(SETTLE_BACKOFF * (retry + 1)).await;
                }
            }
        }
    }
    Err(AppError::SettlementUnavailable)
}

/// Seals the content of a completed call under its logging policy and attaches it to the
/// settlement item of `op`, so the settlement transaction stores it beside the usage event. A
/// call whose policy keeps no content costs nothing here: the request and response are not
/// serialized.
///
/// `redact` is the request's `litellm.logging.redact` (A.3.13.8): `true` keeps at most redacted
/// content whatever the policy allows (it only tightens); `false` asks to relax, which the
/// logging policy honours only when it allows request overrides and never past redacted
/// content (the capability to ask was judged with the controls).
pub(super) async fn attach_content(
    content: &dyn CallContent,
    principal: &Principal,
    redact: Option<bool>,
    request: &serde_json::Value,
    response: &(impl serde::Serialize + Sync),
    op: OperationId,
    items: &mut [SettleItem],
) {
    let relax = (redact == Some(false)).then_some(RequestOverride {
        content: ContentMode::Full,
    });
    let Some(mut plan) = content.plan(principal, relax) else {
        return;
    };
    if redact == Some(true) {
        plan.mode = plan.mode.min(ContentMode::Redacted);
    }
    let Ok(response) = serde_json::to_value(response) else {
        tracing::warn!(
            event = "event_content_not_kept",
            reason = "response_not_serializable"
        );
        return;
    };
    let Some(item) = items.iter_mut().find(|item| item.op == op) else {
        return;
    };
    item.meta.payload = content.seal(&plan, request, &response).await;
}
