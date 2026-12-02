//! Prompt-cache prefix observations on Redis (design §8.3 affinity slot): [`PromptCacheStore`]
//! over `pcp:{deployment:<id>}:org:<org>:team:<team>:<fingerprint>`. Every observation of one
//! deployment shares the slot of its health keys; the owner organization and team are part of
//! the key, so a reader of another team addresses another key. The value is the JSON of a
//! [`CacheObservation`] (fingerprint, cached tokens, expiry; never prompt text).

use futures_util::future::BoxFuture;
use litellm_domain::cache::prefix::{CacheObservation, OBSERVATION_RETENTION};
use litellm_ports::prompt_cache::{ObservationScope, PromptCacheError, PromptCacheStore};
use redis::Value;

use crate::client::RedisClient;
use crate::error::RedisError;
use crate::keys::KeySpace;
use crate::script::Script;

/// [`PromptCacheStore`] on Redis.
pub struct RedisPromptCache {
    client: RedisClient,
    keys: KeySpace,
    get: Script,
    set: Script,
}

impl RedisPromptCache {
    pub fn new(client: RedisClient, keys: KeySpace) -> RedisPromptCache {
        RedisPromptCache {
            client,
            keys,
            get: Script::new(include_str!("lua/prompt_cache_get.lua")),
            set: Script::new(include_str!("lua/prompt_cache_set.lua")),
        }
    }

    fn key(&self, scope: &ObservationScope, fingerprint: &str) -> String {
        self.keys.scoped(
            "pcp",
            "deployment",
            &scope.deployment.to_string(),
            &[
                "org",
                &scope.org.to_string(),
                "team",
                &scope.team.to_string(),
                fingerprint,
            ],
        )
    }
}

impl PromptCacheStore for RedisPromptCache {
    fn record<'a>(
        &'a self,
        scope: &'a ObservationScope,
        observation: &'a CacheObservation,
    ) -> BoxFuture<'a, Result<(), PromptCacheError>> {
        Box::pin(async move {
            let record = serde_json::to_vec(observation)
                .map_err(|error| PromptCacheError::Backend(error.to_string()))?;
            let retention = u64::try_from(OBSERVATION_RETENTION.as_millis()).unwrap_or(u64::MAX);
            let keys = [self.key(scope, &observation.fingerprint)];
            let args = [record, retention.to_string().into_bytes()];
            self.client
                .eval(&self.set, &keys, &args)
                .await
                .map(drop)
                .map_err(failure)
        })
    }

    fn read<'a>(
        &'a self,
        scope: &'a ObservationScope,
        fingerprints: &'a [String],
    ) -> BoxFuture<'a, Result<Vec<Option<CacheObservation>>, PromptCacheError>> {
        Box::pin(async move {
            if fingerprints.is_empty() {
                return Ok(Vec::new());
            }
            let keys: Vec<String> = fingerprints
                .iter()
                .map(|fingerprint| self.key(scope, fingerprint))
                .collect();
            let reply = self
                .client
                .eval(&self.get, &keys, &[])
                .await
                .map_err(failure)?;
            let Value::Array(stored) = reply else {
                return Err(PromptCacheError::Backend("unexpected reply".to_owned()));
            };
            if stored.len() != fingerprints.len() {
                return Err(PromptCacheError::Backend(
                    "unexpected reply length".to_owned(),
                ));
            }
            Ok(stored
                .iter()
                .zip(fingerprints)
                .map(|(value, fingerprint)| decode(value, fingerprint))
                .collect())
        })
    }
}

/// The observation stored for `fingerprint`; a record that does not parse, or names another
/// fingerprint, is no observation.
fn decode(value: &Value, fingerprint: &str) -> Option<CacheObservation> {
    let Value::BulkString(raw) = value else {
        return None;
    };
    serde_json::from_slice::<CacheObservation>(raw)
        .ok()
        .filter(|observation| observation.fingerprint == fingerprint)
}

fn failure(error: RedisError) -> PromptCacheError {
    match error {
        RedisError::Down => PromptCacheError::Unavailable,
        RedisError::Timeout => PromptCacheError::Timeout,
        other => PromptCacheError::Backend(other.to_string()),
    }
}
