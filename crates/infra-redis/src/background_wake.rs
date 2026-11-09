//! The wake-up of the readers of a background Response (design §8.18.4.1): the executor
//! publishes the highest persisted `seq` on `lgw:bg:{response_id}` after each batch of events, and
//! a follower on any instance reads the increment from PostgreSQL when the message arrives. The
//! message carries no event body, and a lost one costs the follower at most its polling period.

use futures_util::StreamExt;
use futures_util::future::BoxFuture;
use futures_util::stream::{self, BoxStream};
use litellm_domain::ids::ResponseId;
use litellm_ports::responses::EventWake;

use crate::client::RedisClient;
use crate::keys::KeySpace;

/// [`EventWake`] over Redis publish/subscribe.
#[derive(Debug, Clone)]
pub struct RedisEventWake {
    client: RedisClient,
    keys: KeySpace,
}

impl RedisEventWake {
    pub fn new(client: RedisClient, keys: KeySpace) -> RedisEventWake {
        RedisEventWake { client, keys }
    }
}

fn max_seq_of(message: &[u8]) -> Option<u64> {
    std::str::from_utf8(message).ok()?.parse().ok()
}

impl EventWake for RedisEventWake {
    fn publish<'a>(&'a self, id: &'a ResponseId, max_seq: u64) -> BoxFuture<'a, ()> {
        Box::pin(async move {
            let channel = self.keys.background(&id.to_string());
            if let Err(error) = self
                .client
                .publish(&channel, max_seq.to_string().as_bytes())
                .await
            {
                tracing::debug!(event = "background_wake_publish_failed", %error);
            }
        })
    }

    fn subscribe<'a>(&'a self, id: &'a ResponseId) -> BoxFuture<'a, BoxStream<'static, u64>> {
        Box::pin(async move {
            let channel = self.keys.background(&id.to_string());
            match self.client.subscribe(&channel).await {
                Ok(messages) => messages
                    .filter_map(|message| std::future::ready(max_seq_of(&message)))
                    .boxed(),
                Err(error) => {
                    tracing::debug!(event = "background_wake_subscribe_failed", %error);
                    stream::empty().boxed()
                }
            }
        })
    }
}
