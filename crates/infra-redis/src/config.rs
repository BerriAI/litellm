use std::time::Duration;

use litellm_util::secret::SecretValue;
use redis::IntoConnectionInfo;

use crate::error::RedisError;

const DEFAULT_KEY_PREFIX: &str = "lgw:";
const DEFAULT_CONNECT_TIMEOUT: Duration = Duration::from_secs(2);
const DEFAULT_RESPONSE_TIMEOUT: Duration = Duration::from_secs(1);
const DEFAULT_HEALTH_INTERVAL: Duration = Duration::from_secs(5);

/// Redis topology; URLs may embed a password and are therefore secrets.
#[derive(Debug, Clone)]
pub enum RedisMode {
    /// One node.
    Single {
        /// `redis://[user:password@]host:port[/db]`.
        url: SecretValue,
    },
    /// Redis Cluster seed nodes.
    Cluster {
        /// Seed node URLs.
        urls: Vec<SecretValue>,
    },
}

/// Checks that `url` is a node URL the client accepts (the parser `connect` uses), without
/// connecting: a malformed URL would otherwise only show as a client that stays `Down`.
pub fn check_url(url: &SecretValue) -> Result<(), RedisError> {
    url.expose()
        .into_connection_info()
        .map(drop)
        .map_err(|_| RedisError::InvalidUrl)
}

/// Connection settings of a [`crate::RedisClient`].
#[derive(Debug, Clone)]
pub struct RedisConfig {
    /// Topology and endpoints.
    pub mode: RedisMode,
    /// Prefix of every key built through [`crate::KeySpace`].
    pub key_prefix: String,
    /// Maximum time to establish a connection.
    pub connect_timeout: Duration,
    /// Maximum time to wait for a reply.
    pub response_timeout: Duration,
    /// Interval of the `PING` that detects a connection that silently stopped answering.
    pub health_interval: Duration,
}

impl RedisConfig {
    /// `mode` with the default prefix `lgw:`, 2 s connect and 1 s response timeouts and a 5 s health interval.
    pub fn new(mode: RedisMode) -> Self {
        Self {
            mode,
            key_prefix: DEFAULT_KEY_PREFIX.to_owned(),
            connect_timeout: DEFAULT_CONNECT_TIMEOUT,
            response_timeout: DEFAULT_RESPONSE_TIMEOUT,
            health_interval: DEFAULT_HEALTH_INTERVAL,
        }
    }
}
