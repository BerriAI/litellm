//! The request priority queue on Redis (design §8.24.8). One group's queue is three sorted sets
//! under the group's hash tag: `pq:{group:<id>}` orders the waiting requests by score,
//! `pq_exp:{group:<id>}` holds each entry's expiry (an entry whose instance crashed is dropped
//! by the next enqueue or rank), and `pq_p:{group:<id>}:<principal>` holds one principal's
//! entries for its cap. The wake-up channel is `pq_wake:{group:<id>}`. Members are opaque request
//! and instance ids; no tenant text enters Redis.
//!
//! One Redis subscription per group serves every waiter of the instance: waiters take a
//! broadcast receiver, so a queue of a thousand does not hold a thousand connections.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};

use futures_util::StreamExt;
use futures_util::future::BoxFuture;
use futures_util::stream::{self, BoxStream};
use litellm_domain::ids::ModelGroupId;
use litellm_domain::router::priority_queue::{QueueLimits, Refusal};
use litellm_ports::priority_queue::{PriorityQueue, QueueEntry, QueueError};
use redis::Value;
use tokio::sync::broadcast;
use tokio::sync::broadcast::error::RecvError;

use crate::client::RedisClient;
use crate::error::RedisError;
use crate::keys::KeySpace;
use crate::script::Script;

/// Notifications a slow waiter may miss before it falls back to its poll.
const WAKE_BACKLOG: usize = 16;

type Listeners = Arc<Mutex<HashMap<ModelGroupId, broadcast::Sender<()>>>>;

pub struct RedisPriorityQueue {
    client: RedisClient,
    keys: KeySpace,
    enqueue: Script,
    rank: Script,
    remove: Script,
    listeners: Listeners,
}

impl RedisPriorityQueue {
    pub fn new(client: RedisClient, keys: KeySpace) -> RedisPriorityQueue {
        RedisPriorityQueue {
            client,
            keys,
            enqueue: Script::new(include_str!("lua/priority_queue_enqueue.lua")),
            rank: Script::new(include_str!("lua/priority_queue_rank.lua")),
            remove: Script::new(include_str!("lua/priority_queue_remove.lua")),
            listeners: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    fn queue_key(&self, group: ModelGroupId) -> String {
        self.keys.scoped("pq", "group", &group.to_string(), &[])
    }

    fn expiry_key(&self, group: ModelGroupId) -> String {
        self.keys.scoped("pq_exp", "group", &group.to_string(), &[])
    }

    fn principal_key(&self, entry: &QueueEntry) -> String {
        self.keys.scoped(
            "pq_p",
            "group",
            &entry.group.to_string(),
            &[&entry.principal],
        )
    }

    fn wake_channel(&self, group: ModelGroupId) -> String {
        self.keys
            .scoped("pq_wake", "group", &group.to_string(), &[])
    }

    /// The broadcast sender of `group`, and whether this call created it, in which case the
    /// caller starts the task that feeds it from Redis.
    fn sender(&self, group: ModelGroupId) -> (broadcast::Sender<()>, bool) {
        let mut listeners = self
            .listeners
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        match listeners.get(&group) {
            Some(sender) => (sender.clone(), false),
            None => {
                let (sender, _) = broadcast::channel(WAKE_BACKLOG);
                listeners.insert(group, sender.clone());
                (sender, true)
            }
        }
    }

    /// Relays the group's Redis channel to its waiters until none is left or the subscription is
    /// lost; then the group's entry is dropped so the next waiter subscribes again.
    fn feed(&self, group: ModelGroupId, sender: broadcast::Sender<()>) {
        let client = self.client.clone();
        let channel = self.wake_channel(group);
        let listeners = Arc::clone(&self.listeners);
        tokio::spawn(async move {
            match client.subscribe(&channel).await {
                Ok(mut messages) => {
                    while messages.next().await.is_some() {
                        if sender.send(()).is_err() {
                            break;
                        }
                    }
                }
                Err(error) => {
                    tracing::debug!(event = "priority_queue_subscribe_failed", %error);
                }
            }
            listeners
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .remove(&group);
        });
    }
}

fn unavailable(error: RedisError) -> QueueError {
    tracing::debug!(event = "priority_queue_redis_failed", %error);
    QueueError::Unavailable
}

impl PriorityQueue for RedisPriorityQueue {
    fn enqueue<'a>(
        &'a self,
        entry: &'a QueueEntry,
        score: u64,
        limits: &'a QueueLimits,
    ) -> BoxFuture<'a, Result<Result<(), Refusal>, QueueError>> {
        Box::pin(async move {
            let keys = [
                self.queue_key(entry.group),
                self.expiry_key(entry.group),
                self.principal_key(entry),
            ];
            let ttl_ms = u64::try_from(limits.member_ttl.as_millis())
                .unwrap_or(u64::MAX)
                .max(1);
            let args = [
                entry.member.clone().into_bytes(),
                score.to_string().into_bytes(),
                limits.max_len.to_string().into_bytes(),
                limits.max_per_principal.to_string().into_bytes(),
                ttl_ms.to_string().into_bytes(),
            ];
            match self
                .client
                .eval(&self.enqueue, &keys, &args)
                .await
                .map_err(unavailable)?
            {
                Value::Int(1) => Ok(Ok(())),
                Value::Int(0) => Ok(Err(Refusal::GroupFull)),
                Value::Int(-1) => Ok(Err(Refusal::PrincipalFull)),
                _ => Err(QueueError::Unavailable),
            }
        })
    }

    fn rank<'a>(&'a self, entry: &'a QueueEntry) -> BoxFuture<'a, Result<Option<u64>, QueueError>> {
        Box::pin(async move {
            let keys = [self.queue_key(entry.group), self.expiry_key(entry.group)];
            let args = [entry.member.clone().into_bytes()];
            match self
                .client
                .eval(&self.rank, &keys, &args)
                .await
                .map_err(unavailable)?
            {
                Value::Nil => Ok(None),
                Value::Int(rank) => Ok(u64::try_from(rank).ok()),
                _ => Err(QueueError::Unavailable),
            }
        })
    }

    fn remove<'a>(&'a self, entry: &'a QueueEntry) -> BoxFuture<'a, Result<(), QueueError>> {
        Box::pin(async move {
            let keys = [
                self.queue_key(entry.group),
                self.expiry_key(entry.group),
                self.principal_key(entry),
            ];
            let args = [entry.member.clone().into_bytes()];
            self.client
                .eval(&self.remove, &keys, &args)
                .await
                .map(drop)
                .map_err(unavailable)
        })
    }

    fn notify<'a>(&'a self, group: ModelGroupId) -> BoxFuture<'a, ()> {
        Box::pin(async move {
            if let Err(error) = self.client.publish(&self.wake_channel(group), b"1").await {
                tracing::debug!(event = "priority_queue_notify_failed", %error);
            }
        })
    }

    fn subscribe<'a>(&'a self, group: ModelGroupId) -> BoxFuture<'a, BoxStream<'static, ()>> {
        Box::pin(async move {
            let (sender, first) = self.sender(group);
            let receiver = sender.subscribe();
            if first {
                self.feed(group, sender);
            }
            stream::unfold(receiver, |mut receiver| async move {
                loop {
                    match receiver.recv().await {
                        Ok(()) | Err(RecvError::Lagged(_)) => return Some(((), receiver)),
                        Err(RecvError::Closed) => return None,
                    }
                }
            })
            .boxed()
        })
    }
}
