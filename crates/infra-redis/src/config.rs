use std::time::Duration;

use litellm_util::secret::SecretValue;

const DEFAULT_KEY_PREFIX: &str = "lgw:";
const DEFAULT_CONNECT_TIMEOUT: Duration = Duration::from_secs(2);
const DEFAULT_RESPONSE_TIMEOUT: Duration = Duration::from_secs(1);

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
}

impl RedisConfig {
    /// `mode` with the default prefix `lgw:`, 2 s connect and 1 s response timeouts.
    pub fn new(mode: RedisMode) -> Self {
        Self {
            mode,
            key_prefix: DEFAULT_KEY_PREFIX.to_owned(),
            connect_timeout: DEFAULT_CONNECT_TIMEOUT,
            response_timeout: DEFAULT_RESPONSE_TIMEOUT,
        }
    }

    pub(crate) fn secrets(&self) -> Vec<&SecretValue> {
        match &self.mode {
            RedisMode::Single { url } => vec![url],
            RedisMode::Cluster { urls } => urls.iter().collect(),
        }
    }
}
