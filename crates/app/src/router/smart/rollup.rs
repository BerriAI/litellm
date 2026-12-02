//! The consumer that folds the settled user turns of routed requests into the session and daily
//! rollups (design §8.24.7). It reads `usage` events from the event log like any internal
//! consumer: asynchronously, never in the settlement transaction, one event at a time in log
//! order. Only a settled turn of the caller itself counts; a sub-call of the router (classifier,
//! embedding, compaction) or of an offline evaluation has another origin and never does.

use futures_util::future::BoxFuture;
use litellm_domain::billing::UsageOrigin;
use litellm_domain::integrations::{
    DeliveryError, EventBody, EventKind, IntegrationEvent,
};
use litellm_domain::smart_routing::rollup::{bounded_session_id, cache_facts};
use litellm_domain::usage::detail::UsageDetail;
use litellm_domain::usage::event::{UsageEvent, UsageEventStatus};
use litellm_ports::smart_rollups::{RollupTurn, SmartRollupStore};

use crate::integrations::InternalConsumer;

pub const ROLLUP_CONSUMER_NAME: &str = "smart_router_rollup";

const CONSUMED: &[EventKind] = &[EventKind::Usage];

/// The turn a usage event is, if it is one that counts.
pub fn turn_of(event: &UsageEvent) -> Option<RollupTurn> {
    if event.origin != UsageOrigin::User || event.status != UsageEventStatus::Settled {
        return None;
    }
    let UsageDetail::Llm {
        served_group,
        usage,
        ..
    } = &event.detail
    else {
        return None;
    };
    let session = event
        .session_id
        .as_deref()
        .filter(|id| !id.trim().is_empty())
        .map(bounded_session_id);
    let total_tokens = usage.input_uncached
        + usage.cache_read
        + usage.cache_write_5m
        + usage.cache_write_1h
        + usage.cache_write_12h
        + usage.output_text
        + usage.output_reasoning;
    Some(RollupTurn {
        event_id: event.event_id,
        event_at: event.event_at,
        org: event.org,
        key: event.key,
        user: event.user,
        session,
        served_group: *served_group,
        cache: cache_facts(
            true,
            usage.cache_read,
            usage.cache_write_1h,
            usage.cache_write_5m,
            0,
        ),
        total_tokens,
        cost: event.cost.amount(),
    })
}

fn usage_of(event: &IntegrationEvent) -> Option<UsageEvent> {
    match &event.body {
        EventBody::Usage(usage) => Some(usage.as_ref().clone()),
        EventBody::Other(value) => serde_json::from_value(value.clone()).ok(),
    }
}

pub struct SmartRollupConsumer<S> {
    store: S,
}

impl<S: SmartRollupStore> SmartRollupConsumer<S> {
    pub fn new(store: S) -> SmartRollupConsumer<S> {
        SmartRollupConsumer { store }
    }
}

impl<S: SmartRollupStore> InternalConsumer for SmartRollupConsumer<S> {
    fn name(&self) -> &'static str {
        ROLLUP_CONSUMER_NAME
    }

    fn consumes(&self) -> &'static [EventKind] {
        CONSUMED
    }

    fn handle<'a>(
        &'a self,
        batch: &'a [IntegrationEvent],
    ) -> BoxFuture<'a, Result<(), DeliveryError>> {
        Box::pin(async move {
            for event in batch {
                let Some(turn) = usage_of(event).as_ref().and_then(turn_of) else {
                    continue;
                };
                if let Err(error) = self.store.apply_turn(&turn).await {
                    tracing::warn!(event = "smart_rollup_failed", %error);
                    return Err(DeliveryError::Retryable { retry_after: None });
                }
            }
            Ok(())
        })
    }
}
