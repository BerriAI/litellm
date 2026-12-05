//! `alert_router` (design §8.22.1, §8.22.3): the internal consumer that turns event log rows into
//! alerts, drops repeats inside the type's dedup window, honours silences, picks the channels of
//! the matching routes and hands the alert to the channel sender, now or as one digest summary.
//!
//! A repeat is counted in `alert_state` and never delivered. The digest windows and the token
//! buckets live in memory: the router holds one cursor lease, so a single instance owns them.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::Duration;

use futures_util::future::BoxFuture;
use jiff::Timestamp;
use litellm_domain::alerting::{
    Alert, AlertEvent, AlertRoute, BucketState, DigestKey, DigestWindow, Silence, TokenBucket,
    alert_of, dedup_window, matches, silenced, take,
};
use litellm_domain::ids::ChannelId;
use litellm_domain::integrations::{DeliveryError, EventKind, IntegrationEvent};
use litellm_ports::alerting::{AlertFilter, AlertRepo, FilterRejection, RenderedAlert};
use litellm_ports::clock::Clock;
use litellm_ports::integration::RepoError;

use super::channels::{ChannelSender, RATE_LIMITED};
use crate::integrations::InternalConsumer;

pub const ROUTER_NAME: &str = "alert_router";

const CONSUMED: &[EventKind] = &[
    EventKind::BudgetAlert,
    EventKind::KeyLifecycle,
    EventKind::AdminAudit,
    EventKind::Alert,
    EventKind::Ops,
    EventKind::License,
    EventKind::Identity,
    EventKind::Mcp,
    EventKind::UncertainBacklog,
    EventKind::FailedTrackingSpend,
    EventKind::ContractOverage,
    EventKind::EndUserCapacity,
];

pub const DEFAULT_BUCKET: TokenBucket = TokenBucket {
    capacity: 30,
    refill_per_s: 1.0,
};

struct Digest {
    interval: Duration,
    window: DigestWindow,
}

pub struct AlertRouter {
    repo: Arc<dyn AlertRepo>,
    sender: Arc<ChannelSender>,
    clock: Arc<dyn Clock>,
    filter: Arc<dyn AlertFilter>,
    bucket: TokenBucket,
    buckets: Mutex<HashMap<ChannelId, BucketState>>,
    digests: Mutex<HashMap<(ChannelId, DigestKey), Digest>>,
}

fn retry(error: RepoError) -> DeliveryError {
    tracing::warn!(%error, "alert router store failed");
    DeliveryError::Retryable { retry_after: None }
}

/// The filter of a router that was given no evaluator: a route or silence with a CEL filter does
/// not match, because an alert is never sent on a condition nobody checked.
struct RejectFilters;

impl AlertFilter for RejectFilters {
    fn check(&self, _source: &str) -> Result<(), FilterRejection> {
        Err(FilterRejection::Unsupported)
    }

    fn passes(&self, _source: &str, _alert: &Alert) -> bool {
        false
    }
}

fn scope_label(alert: &AlertEvent) -> String {
    let org = alert
        .alert
        .org
        .map_or_else(String::new, |org| org.to_string());
    let team = alert
        .alert
        .team
        .map_or_else(String::new, |team| team.to_string());
    format!("{org}/{team}")
}

/// The message names the type, level, owner and the one request id; it never repeats event
/// metadata, which may carry what the request said.
fn rendered(alert: &AlertEvent) -> RenderedAlert {
    let a = &alert.alert;
    RenderedAlert {
        alert_type: a.alert_type,
        level: a.level,
        title: if alert.resolved {
            format!("{} resolved", a.alert_type.name())
        } else {
            format!("{} ({:?})", a.alert_type.name(), a.level)
        },
        body: format!(
            "{} ({:?}) scope={} request_id={}",
            a.alert_type.name(),
            a.level,
            scope_label(alert),
            alert.request_id.as_deref().unwrap_or("-")
        ),
        dedup_key: alert.dedup_key.clone(),
        count: 1,
        resolved: alert.resolved,
        budget_scope: alert.budget_scope.clone(),
        key: alert.key,
    }
}

impl AlertRouter {
    pub fn new(
        repo: Arc<dyn AlertRepo>,
        sender: Arc<ChannelSender>,
        clock: Arc<dyn Clock>,
    ) -> AlertRouter {
        AlertRouter {
            repo,
            sender,
            clock,
            filter: Arc::new(RejectFilters),
            bucket: DEFAULT_BUCKET,
            buckets: Mutex::new(HashMap::new()),
            digests: Mutex::new(HashMap::new()),
        }
    }

    pub fn with_filter(mut self, filter: Arc<dyn AlertFilter>) -> AlertRouter {
        self.filter = filter;
        self
    }

    pub fn with_bucket(mut self, bucket: TokenBucket) -> AlertRouter {
        self.bucket = bucket;
        self
    }

    fn take_token(&self, channel: ChannelId, now: Timestamp) -> bool {
        let mut buckets = self.buckets.lock().unwrap_or_else(PoisonError::into_inner);
        let state = buckets
            .entry(channel)
            .or_insert_with(|| BucketState::full(&self.bucket, now));
        let (next, taken) = take(&self.bucket, *state, now);
        *state = next;
        taken
    }

    async fn deliver(&self, channel: ChannelId, msg: &RenderedAlert) -> Result<(), RepoError> {
        if self.take_token(channel, self.clock.now()) {
            self.sender.send(channel, msg).await?;
        } else {
            self.sender.skip(channel, msg, RATE_LIMITED).await?;
        }
        Ok(())
    }

    fn hold(&self, channel: ChannelId, interval: Duration, alert: &AlertEvent, now: Timestamp) {
        let key = DigestKey {
            alert_type: alert.alert.alert_type,
            group_key: scope_label(alert),
        };
        let mut digests = self.digests.lock().unwrap_or_else(PoisonError::into_inner);
        match digests.remove(&(channel, key.clone())) {
            Some(held) => {
                let window = held.window.absorb(now);
                digests.insert((channel, key), Digest { window, ..held });
            }
            None => {
                let window = DigestWindow::open(key.clone(), rendered(alert).body, now);
                digests.insert((channel, key), Digest { interval, window });
            }
        }
    }

    /// Sends the summaries whose interval has elapsed.
    pub async fn flush(&self, now: Timestamp) -> Result<(), RepoError> {
        let due: Vec<(ChannelId, DigestWindow)> = {
            let mut digests = self.digests.lock().unwrap_or_else(PoisonError::into_inner);
            let ready: Vec<(ChannelId, DigestKey)> = digests
                .iter()
                .filter(|(_, held)| held.window.due(held.interval, now))
                .map(|(key, _)| key.clone())
                .collect();
            ready
                .into_iter()
                .filter_map(|key| digests.remove(&key).map(|held| (key.0, held.window)))
                .collect()
        };
        for (channel, window) in due {
            let alert_type = window.key.alert_type;
            let msg = RenderedAlert {
                alert_type,
                level: alert_type.default_level(),
                title: format!("{} x{}", alert_type.name(), window.count),
                body: format!(
                    "{}\nfirst: {}\nlast: {}\ncount: {}",
                    window.first_message, window.started_at, window.last_at, window.count
                ),
                dedup_key: format!("digest:{}:{}", alert_type.name(), window.started_at),
                count: window.count,
                resolved: false,
                budget_scope: None,
                key: None,
            };
            self.deliver(channel, &msg).await?;
        }
        Ok(())
    }

    async fn route(
        &self,
        alert: &AlertEvent,
        routes: &[AlertRoute],
        silences: &[Silence],
    ) -> Result<(), RepoError> {
        let now = self.clock.now();
        let window = dedup_window(alert.alert.alert_type).duration();
        let state = self
            .repo
            .touch_state(alert.alert.alert_type, &alert.dedup_key, now, window)
            .await?;
        if state.count > 1
            || silenced(silences, &alert.alert, now, &|source, alert| {
                self.filter.passes(source, alert)
            })
        {
            return Ok(());
        }
        let mut channels: Vec<(ChannelId, Option<Duration>)> = Vec::new();
        for route in routes.iter().filter(|route| {
            matches(route, &alert.alert, &|source, alert| {
                self.filter.passes(source, alert)
            })
        }) {
            if !channels
                .iter()
                .any(|(channel, _)| *channel == route.channel)
            {
                channels.push((route.channel, route.digest_interval));
            }
        }
        for (channel, digest) in channels {
            match digest {
                Some(interval) => self.hold(channel, interval, alert, now),
                None => self.deliver(channel, &rendered(alert)).await?,
            }
        }
        Ok(())
    }
}

impl InternalConsumer for AlertRouter {
    fn name(&self) -> &'static str {
        ROUTER_NAME
    }

    fn consumes(&self) -> &'static [EventKind] {
        CONSUMED
    }

    fn handle<'a>(
        &'a self,
        batch: &'a [IntegrationEvent],
    ) -> BoxFuture<'a, Result<(), DeliveryError>> {
        Box::pin(async move {
            let now = self.clock.now();
            self.flush(now).await.map_err(retry)?;
            let routes = self.repo.routes().await.map_err(retry)?;
            let silences = self.repo.silences(now).await.map_err(retry)?;
            for alert in batch.iter().filter_map(alert_of) {
                self.route(&alert, &routes, &silences)
                    .await
                    .map_err(retry)?;
            }
            Ok(())
        })
    }
}
