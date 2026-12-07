//! A response cache stored in Redis, under the keys and with the expiry `RedisCache` gives the
//! entries `litellm.Cache` writes: `GET` to read and `SET ... EX` to write, through the one shared
//! `RedisClient`, which applies the namespace.

use std::time::Duration;

use litellm_cache::{BaseCache, CacheCodec, Error, ExactCacheContext};
use litellm_redis_client::{RedisClient, commands};

pub struct RedisCache<C> {
    client: RedisClient,
    codec: C,
    default_ttl: Duration,
}

impl<C: CacheCodec> RedisCache<C> {
    /// `default_ttl` is what a write that names no expiry of its own expires after.
    pub fn new(client: RedisClient, codec: C, default_ttl: Duration) -> Self {
        Self {
            client,
            codec,
            default_ttl,
        }
    }
}

/// Redis is only reached asynchronously, so the sync methods are unsupported.
impl<C: CacheCodec> BaseCache for RedisCache<C> {
    type Value = C::Value;
    type Context = ExactCacheContext;

    fn get_ttl(&self, context: &ExactCacheContext) -> Option<Duration> {
        Some(context.ttl.unwrap_or(self.default_ttl))
    }

    fn set_cache(&self, _: &str, _: C::Value, _: &ExactCacheContext) -> Result<(), Error> {
        Err(Error::UnsupportedOperation)
    }

    fn get_cache(&self, _: &str, _: &ExactCacheContext) -> Result<Option<C::Value>, Error> {
        Err(Error::UnsupportedOperation)
    }

    async fn async_set_cache(
        &self,
        key: &str,
        value: C::Value,
        context: ExactCacheContext,
    ) -> Result<(), Error> {
        let encoded = self.codec.encode(&value)?;
        let ttl = context.ttl.unwrap_or(self.default_ttl);
        self.client
            .send(commands::set(key, encoded, ttl))
            .await
            .map_err(Error::unavailable)
    }

    async fn async_get_cache(
        &self,
        key: &str,
        _: &ExactCacheContext,
    ) -> Result<Option<C::Value>, Error> {
        self.client
            .send(commands::get::<Vec<u8>>(key))
            .await
            .map_err(Error::unavailable)?
            .map(|bytes| self.codec.decode(&bytes))
            .transpose()
    }
}

#[cfg(test)]
mod tests {
    use litellm_cache_response::{CacheEntry, ResponseCacheCodec};
    use litellm_redis_client::{
        Credentials, Namespace, RedisConfig, Timeouts, Ttl,
        commands::{set, ttl},
    };
    use litellm_redis_testing::{RedisDeployment, Topology};
    use litellm_redis_types::{Cluster, Node, Standalone, Target};
    use rstest::rstest;
    use serde_json::json;

    use super::*;

    const DEFAULT_TTL: Duration = Duration::from_secs(60);

    fn client(deployment: &RedisDeployment) -> RedisClient {
        let target = match deployment {
            RedisDeployment::Standalone(server) => Target::Standalone(Standalone {
                host: "127.0.0.1".to_owned(),
                port: server.port(),
                db: 0,
                tls: None,
            }),
            RedisDeployment::Cluster(cluster) => Target::Cluster(Cluster {
                nodes: cluster
                    .nodes()
                    .map(|(host, port)| Node {
                        host: host.to_owned(),
                        port,
                    })
                    .collect(),
                tls: None,
            }),
        };
        RedisClient::new(RedisConfig {
            target,
            credentials: Credentials::NONE,
            namespace: Namespace::default(),
            timeouts: Timeouts::new(Duration::from_millis(500), None),
            breaker: None,
            events: None,
            health_check: None,
            keepalive: true,
        })
        .unwrap()
    }

    fn entry() -> CacheEntry {
        CacheEntry {
            timestamp: Some(1_730_000_000.5),
            response: json!({"id": "msg_1", "content": [{"type": "text", "text": "hi"}]}),
        }
    }

    #[rstest]
    #[case::the_default(None, DEFAULT_TTL)]
    #[case::the_writes_own(Some(Duration::from_secs(600)), Duration::from_secs(600))]
    #[tokio::test]
    async fn a_written_entry_reads_back_until_its_ttl(
        #[values(Topology::Standalone, Topology::Cluster)] topology: Topology,
        #[case] asked: Option<Duration>,
        #[case] expiry: Duration,
    ) {
        let deployment = RedisDeployment::start(topology).await.unwrap();
        let raw = client(&deployment);
        let cache = RedisCache::new(client(&deployment), ResponseCacheCodec, DEFAULT_TTL);
        let context = ExactCacheContext { ttl: asked };

        let before = cache.async_get_cache("entry", &context).await.unwrap();
        cache
            .async_set_cache("entry", entry(), context.clone())
            .await
            .unwrap();

        assert_eq!(before, None);
        assert_eq!(
            cache.async_get_cache("entry", &context).await.unwrap(),
            Some(entry())
        );
        let Ttl::Expires(remaining) = raw.send(ttl("entry")).await.unwrap() else {
            panic!("the entry has no TTL");
        };
        assert!(remaining <= expiry && remaining + Duration::from_secs(5) > expiry);
        assert_eq!(cache.get_ttl(&context), Some(expiry));
    }

    #[rstest]
    #[tokio::test]
    async fn an_entry_that_does_not_decode_is_invalid_not_a_failure() {
        let deployment = RedisDeployment::start(Topology::Standalone).await.unwrap();
        client(&deployment)
            .send(set("garbled", "{not json", DEFAULT_TTL))
            .await
            .unwrap();
        let cache = RedisCache::new(client(&deployment), ResponseCacheCodec, DEFAULT_TTL);

        let read = cache
            .async_get_cache("garbled", &ExactCacheContext::default())
            .await;

        assert!(matches!(read, Err(Error::InvalidEntry(_))), "{read:?}");
    }

    #[rstest]
    #[tokio::test]
    async fn an_unreachable_redis_is_unavailable() {
        let deployment = RedisDeployment::start(Topology::Standalone).await.unwrap();
        let cache = RedisCache::new(client(&deployment), ResponseCacheCodec, DEFAULT_TTL);
        deployment.stop().await.unwrap();

        let read = cache
            .async_get_cache("entry", &ExactCacheContext::default())
            .await;

        assert!(matches!(read, Err(Error::Unavailable(_))), "{read:?}");
    }
}
