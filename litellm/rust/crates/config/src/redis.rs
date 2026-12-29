use std::{borrow::Cow, collections::BTreeMap};

use serde::{Deserialize, Deserializer};
use veil::Redact;

use crate::{LiteLlmSettings, Object, Value};

/// A Redis section as `config.yaml` spells it, before any surface reads it.
#[derive(Clone, Default, Deserialize, Redact)]
#[serde(transparent)]
pub struct RedisSettings {
    #[redact(with = "[REDACTED]")]
    fields: BTreeMap<String, Value>,
}

impl RedisSettings {
    pub fn fields(&self) -> &BTreeMap<String, Value> {
        &self.fields
    }
}

/// The `cache_params` keys that alone leave the proxy on the Redis `REDIS_*` names.
const BESIDE_THE_REDIS: [&str; 2] = ["exact_cache_scope", "password_refresh"];

#[derive(Clone, Debug)]
pub enum CacheSettings {
    /// `type: redis`, or no key but [`BESIDE_THE_REDIS`], which points the proxy at `REDIS_*`.
    Redis(Box<RedisSettings>),
    /// `type: local`, or any other key without a `type`: the memory of the process.
    Local(LocalCacheSettings),
    Other(Object),
}

/// The `cache_params` of a cache kept in the memory of the process.
#[derive(Clone, Debug)]
pub struct LocalCacheSettings(pub(crate) Object);

impl Default for CacheSettings {
    fn default() -> Self {
        Self::Redis(Box::default())
    }
}

impl<'de> Deserialize<'de> for CacheSettings {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let fields = BTreeMap::<String, Value>::deserialize(deserializer)?;
        let kind = match fields.get("type") {
            None if fields
                .keys()
                .all(|key| BESIDE_THE_REDIS.contains(&key.as_str())) =>
            {
                "redis"
            }
            None => "local",
            Some(kind) => kind.as_str().unwrap_or_default(),
        };
        Ok(match kind {
            "redis" => Self::Redis(Box::new(RedisSettings { fields })),
            "local" => Self::Local(LocalCacheSettings(Object::from_fields(fields))),
            _ => Self::Other(Object::from_fields(fields)),
        })
    }
}

impl LiteLlmSettings {
    /// The response cache the proxy builds: none unless `cache` is on, and the `REDIS_*` Redis
    /// when `cache_params` is left out.
    pub fn response_cache(&self) -> Option<Cow<'_, CacheSettings>> {
        (self.cache == Some(true)).then(|| {
            self.cache_params
                .as_ref()
                .map_or_else(|| Cow::Owned(CacheSettings::default()), Cow::Borrowed)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{CacheSettings, RedisSettings};
    use crate::Config;
    use rstest::rstest;

    #[rstest]
    #[case::off("cache: false\n  cache_params: {type: local}", "none")]
    #[case::unset("cache_params: {type: local}", "none")]
    #[case::on("cache: true", "redis")]
    #[case::no_params("cache: true\n  cache_params: {}", "redis")]
    #[case::redis("cache: true\n  cache_params: {type: redis, host: redis}", "redis")]
    #[case::local("cache: true\n  cache_params: {type: local}", "local")]
    #[case::no_type("cache: true\n  cache_params: {ttl: 60}", "local")]
    #[case::a_scope_alone("cache: true\n  cache_params: {exact_cache_scope: key}", "redis")]
    #[case::a_password_refresh_alone(
        "cache: true\n  cache_params: {password_refresh: true}",
        "redis"
    )]
    #[case::a_scope_beside_a_ttl(
        "cache: true\n  cache_params: {exact_cache_scope: key, ttl: 60}",
        "local"
    )]
    #[case::another_type("cache: true\n  cache_params: {type: s3}", "other")]
    #[case::null_type("cache: true\n  cache_params: {type: null}", "other")]
    fn cache_and_cache_params_name_the_response_cache(
        #[case] settings: &str,
        #[case] expected: &str,
    ) {
        let config = Config::from_yaml(&format!("litellm_settings:\n  {settings}")).unwrap();
        let named = match config.litellm_settings.response_cache().as_deref() {
            None => "none",
            Some(CacheSettings::Redis(_)) => "redis",
            Some(CacheSettings::Local(_)) => "local",
            Some(CacheSettings::Other(_)) => "other",
        };
        assert_eq!(named, expected);
    }

    #[rstest]
    #[case::scalar(serde_json::json!("credential-value"))]
    #[case::object(serde_json::json!({"secret": "credential-value"}))]
    #[case::array(serde_json::json!(["credential-value"]))]
    fn credentials_are_redacted(#[case] password: serde_json::Value) {
        let settings: RedisSettings = serde_json::from_value(serde_json::json!({
            "host": "redis", "password": password,
        }))
        .unwrap();
        let debug = format!("{settings:?}");
        assert!(!debug.contains("credential-value"));
        assert!(debug.contains("[REDACTED]"));
    }
}
