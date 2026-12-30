mod keys;
mod types;

use std::{
    sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    },
    time::Duration,
};

use futures_util::{StreamExt, stream::BoxStream};
use litellm_redis_client::{CallTag, RedisClient, current_tag, tagged};
use tokio::{runtime::Handle, sync::Semaphore};

pub use self::keys::channel;
pub use self::types::Invalidation;
use crate::{
    auth_cache::AuthCache,
    spend_counters::{SpendCounter, SpendCounters},
};

const MAX_PENDING_PUBLISHES: usize = 1024;
const MAX_IN_FLIGHT_PUBLISHES: usize = 16;
const BULK_EVICTION_WAIT: Duration = Duration::from_secs(2);

/// The `litellm_proxy.auth_cache_invalidation` channel every worker shares. Publishing is best
/// effort and never holds up the caller: a publish runs in the background, at most 16 hold a
/// connection at once, and past 1024 waiting ones a new one is dropped with a warning, so a Redis
/// that accepts connections but never replies cannot wedge the pool or the request.
#[derive(Clone)]
pub struct CacheInvalidation {
    client: RedisClient,
    channel: Arc<str>,
    runtime: Handle,
    in_flight: Arc<Semaphore>,
    pending: Arc<AtomicUsize>,
}

impl CacheInvalidation {
    /// `namespace` is `RedisCache.namespace`, which Python prefixed the channel with even when empty.
    pub fn new(client: RedisClient, namespace: Option<&str>, runtime: Handle) -> Self {
        Self {
            channel: channel(namespace).into(),
            client,
            runtime,
            in_flight: Arc::new(Semaphore::new(MAX_IN_FLIGHT_PUBLISHES)),
            pending: Arc::new(AtomicUsize::new(0)),
        }
    }

    pub fn runtime(&self) -> &Handle {
        &self.runtime
    }

    pub fn channel(&self) -> &str {
        &self.channel
    }

    /// `publish_cache_invalidation`: one `PUBLISH` in the background. `false` when it was
    /// dropped because too many publishes are already waiting.
    pub fn publish(&self, invalidation: &Invalidation) -> bool {
        self.publish_with_tag(invalidation, current_tag())
    }

    pub fn publish_tagged(&self, invalidation: &Invalidation, tag: CallTag) -> bool {
        self.publish_with_tag(invalidation, Some(tag))
    }

    fn publish_with_tag(&self, invalidation: &Invalidation, tag: Option<CallTag>) -> bool {
        let payload = invalidation.encode().into_bytes();
        let client = self.client.clone();
        let channel = self.channel.clone();
        let cache_key = invalidation.cache_key().to_owned();
        self.spawn(1, tag, async move {
            if let Err(error) = client.publish(&channel, &[payload]).await {
                tracing::warn!("auth cache invalidation publish for {cache_key:?} failed: {error}");
            }
        })
        .is_some()
    }

    /// `broadcast_evictions`: one pipeline of `PUBLISH`es, waited for at most two seconds.
    pub async fn broadcast_evictions(&self, cache_keys: &[String]) {
        if cache_keys.is_empty() {
            return;
        }
        let payloads: Vec<_> = cache_keys
            .iter()
            .map(|cache_key| Invalidation::Evict(cache_key.clone()).encode().into_bytes())
            .collect();
        let client = self.client.clone();
        let channel = self.channel.clone();
        let count = cache_keys.len();
        let Some(task) = self.spawn(count, current_tag(), async move {
            if let Err(error) = client.publish(&channel, &payloads).await {
                tracing::warn!("auth cache invalidation publish for {count} keys failed: {error}");
            }
        }) else {
            return;
        };
        drop(tokio::time::timeout(BULK_EVICTION_WAIT, task).await);
    }

    /// Every message other workers publish, and this worker's own, decoded; undecodable ones are
    /// skipped. It resubscribes after a lost connection.
    pub fn subscribe(&self) -> BoxStream<'static, Invalidation> {
        self.client
            .subscribe(&self.channel)
            .filter_map(|payload| std::future::ready(Invalidation::decode(&payload)))
            .boxed()
    }

    fn spawn(
        &self,
        keys: usize,
        tag: Option<CallTag>,
        publish: impl Future<Output = ()> + Send + 'static,
    ) -> Option<tokio::task::JoinHandle<()>> {
        let pending = self.pending.fetch_add(1, Ordering::AcqRel);
        if pending >= MAX_PENDING_PUBLISHES {
            self.pending.fetch_sub(1, Ordering::AcqRel);
            tracing::warn!(
                keys,
                pending,
                "auth cache invalidation publish dropped: publishes already waiting on Redis; \
                 other workers keep their cached copy until its TTL expires"
            );
            return None;
        }
        let in_flight = self.in_flight.clone();
        let waiting = self.pending.clone();
        Some(litellm_call_scope::spawn_in_call_on(
            &self.runtime,
            async move {
                if let Ok(_permit) = in_flight.acquire_owned().await {
                    match tag {
                        Some(tag) => tagged(tag, publish).await,
                        None => publish.await,
                    }
                }
                waiting.fetch_sub(1, Ordering::AcqRel);
            },
        ))
    }
}

/// What a message does to this worker's native caches: an eviction drops the auth cache's copy, and
/// both kinds reach the spend counters, which own the `spend:*` keys and the `spend_db_floor:`
/// marker a spend reset sets beside each, as Python's subscriber writes both into
/// `spend_counter_cache`'s memory. A `spend_reset:` message is a reset Redis refused another worker,
/// which this one sends again (see [`SpendCounters::resend_reset`]).
pub fn apply(
    invalidation: &Invalidation,
    auth_cache: &AuthCache,
    spend_counters: &Arc<SpendCounters>,
) {
    let cache_key = invalidation.cache_key();
    if let Ok(counter) = SpendCounter::parse_resend(cache_key) {
        let cap = match invalidation {
            Invalidation::Set { value, .. } => Some(*value),
            Invalidation::Evict(_) => None,
        };
        spend_counters.resend_reset(counter, cap);
        return;
    }
    let counter = SpendCounter::parse(cache_key).ok();
    let floor = SpendCounter::parse_floor(cache_key).ok();
    let applied = match invalidation {
        Invalidation::Evict(_) => {
            auth_cache
                .delete_local(cache_key)
                .and_then(|()| match (&counter, &floor) {
                    (Some(counter), _) => spend_counters.delete_local(counter),
                    (None, Some(floor)) => spend_counters.delete_floor(floor),
                    (None, None) => Ok(()),
                })
        }
        Invalidation::Set { value, ttl, .. } => {
            let ttl = Invalidation::memory_ttl(*ttl);
            match (&counter, &floor) {
                (Some(counter), _) => spend_counters.set_local(counter, *value, ttl),
                (None, Some(floor)) => spend_counters.set_floor(floor, *value, ttl),
                (None, None) => Ok(()),
            }
        }
    };
    if let Err(error) = applied {
        tracing::warn!(%error, cache_key = invalidation.cache_key(), "applying an auth cache invalidation failed");
    }
}
