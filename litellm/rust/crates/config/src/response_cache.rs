//! What `litellm.Cache` reads from a `type: redis` or `type: local` `cache_params` besides where
//! Redis is, as the proxy's `init_cache` hands it over. A value `Cache` would read some other way than this does is
//! [`Unread`], so a consumer can leave the config to Python instead of guessing.

use std::{collections::BTreeMap, time::Duration};

use crate::{LocalCacheSettings, RedisSettings, Value};

/// `DEFAULT_CACHING_SUPPORTED_CALL_TYPES` in `litellm/types/caching.py`, which `Cache` caches
/// while `supported_call_types` is unset.
const DEFAULT_CALL_TYPES: [&str; 14] = [
    "completion",
    "acompletion",
    "embedding",
    "aembedding",
    "atranscription",
    "transcription",
    "atext_completion",
    "text_completion",
    "arerank",
    "rerank",
    "responses",
    "aresponses",
    "anthropic_messages",
    "aanthropic_messages",
];

/// `BaseCache`'s `default_ttl`, which `RedisCache` keeps while `default_redis_ttl` is unset.
const DEFAULT_REDIS_TTL: Duration = Duration::from_secs(60);

/// `InMemoryCache`'s `default_ttl`.
const DEFAULT_LOCAL_TTL: Duration = Duration::from_secs(600);

/// `Cache`'s `max_messages` default.
const DEFAULT_MAX_MESSAGES: i64 = 4;

/// `ExactCacheScope.KEY`, the default, which shares an answer between the calls of one key alone.
const KEY_SCOPE: &str = "key";

/// `CacheMode` in `litellm/types/caching.py`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, strum::EnumString)]
pub enum CacheMode {
    /// Every call of a supported type is cached unless it opts out.
    #[strum(serialize = "default_on")]
    DefaultOn,
    /// Only a call that opts in with `cache: {use-cache: true}` is cached.
    #[strum(serialize = "default_off")]
    DefaultOff,
}

/// The response cache a `cache_params` configures, beside its connection.
#[derive(Clone, Debug, PartialEq)]
pub struct ResponseCacheSettings {
    /// `Cache.supported_call_types`: `supported_call_types` less `excluded_call_types`, and `None`
    /// where Python's is `None`, which caches nothing.
    call_types: Option<Box<[String]>>,
    pub mode: CacheMode,
    /// What each write expires after, for Redis in the whole seconds redis-py's `int(ttl)` sends.
    pub ttl: Duration,
    /// More messages than this are neither looked up nor stored, `None` for no limit.
    pub max_messages: Option<i64>,
}

impl ResponseCacheSettings {
    /// Whether a call Python names `call_type` (an `original_function.__name__`) is cached.
    pub fn caches(&self, call_type: &str) -> bool {
        self.call_types
            .iter()
            .flatten()
            .any(|supported| supported == call_type)
    }
}

/// The `cache_params` key whose value is not read as `Cache` reads it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
#[error("cache_params.{0} is not read")]
pub struct Unread(pub &'static str);

/// A key as `Cache(**cache_params)` receives it: left out, an explicit `None`, or a value.
enum Given<'a> {
    Absent,
    Null,
    Set(&'a Value),
}

impl RedisSettings {
    pub fn response_cache(&self) -> Result<ResponseCacheSettings, Unread> {
        CacheParams(self.fields()).response_cache(redis_ttl)
    }
}

impl LocalCacheSettings {
    pub fn response_cache(&self) -> Result<ResponseCacheSettings, Unread> {
        CacheParams(&self.0).response_cache(local_ttl)
    }
}

/// The keywords `Cache(**cache_params)` receives.
#[derive(Clone, Copy)]
struct CacheParams<'a>(&'a BTreeMap<String, Value>);

impl<'a> CacheParams<'a> {
    fn response_cache(
        self,
        ttl: fn(Self) -> Result<Duration, Unread>,
    ) -> Result<ResponseCacheSettings, Unread> {
        match self.given("exact_cache_scope") {
            Given::Absent => {}
            Given::Set(Value::String(scope)) if scope == KEY_SCOPE => {}
            Given::Null | Given::Set(_) => return Err(Unread("exact_cache_scope")),
        }
        let call_types = self.call_types()?;
        let mode = match self.given("mode") {
            Given::Absent | Given::Null => CacheMode::DefaultOn,
            Given::Set(Value::String(mode)) => mode.parse().map_err(|_| Unread("mode"))?,
            Given::Set(_) => return Err(Unread("mode")),
        };
        let max_messages = match self.given("max_messages") {
            Given::Absent => Some(DEFAULT_MAX_MESSAGES),
            Given::Null => None,
            Given::Set(value) => Some(value.as_i64().ok_or(Unread("max_messages"))?),
        };
        Ok(ResponseCacheSettings {
            call_types,
            mode,
            ttl: ttl(self)?,
            max_messages,
        })
    }

    fn given(self, key: &str) -> Given<'a> {
        match self.0.get(key) {
            None => Given::Absent,
            Some(Value::Null) => Given::Null,
            Some(value) => Given::Set(value),
        }
    }

    fn names(self, key: &'static str) -> Result<Option<Vec<String>>, Unread> {
        match self.given(key) {
            Given::Absent | Given::Null => Ok(None),
            Given::Set(Value::Sequence(names)) => names
                .iter()
                .map(|name| name.as_str().map(str::to_owned).ok_or(Unread(key)))
                .collect::<Result<_, _>>()
                .map(Some),
            Given::Set(_) => Err(Unread(key)),
        }
    }

    /// `supported_call_types` with `excluded_call_types` taken out, as `Cache.__init__` does only
    /// when both are set and the exclusions are not empty.
    fn call_types(self) -> Result<Option<Box<[String]>>, Unread> {
        let supported = match self.given("supported_call_types") {
            Given::Absent => Some(DEFAULT_CALL_TYPES.map(str::to_owned).to_vec()),
            Given::Null => None,
            Given::Set(_) => self.names("supported_call_types")?,
        };
        let excluded = self.names("excluded_call_types")?.unwrap_or_default();
        Ok(supported.map(|supported| {
            supported
                .into_iter()
                .filter(|call_type| !excluded.contains(call_type))
                .collect()
        }))
    }

    /// What `read` makes of the first of `keys` that is set, none when they are all left out.
    fn first_ttl<const N: usize>(
        self,
        keys: [&'static str; N],
        read: fn(&Value) -> Option<Duration>,
    ) -> Result<Option<Duration>, Unread> {
        keys.into_iter()
            .find_map(|key| match self.given(key) {
                Given::Absent | Given::Null => None,
                Given::Set(value) => Some(read(value).ok_or(Unread(key))),
            })
            .transpose()
    }
}

/// `Cache.ttl`, which `default_in_redis_ttl` replaces when set, else `int(default_redis_ttl)`,
/// else 60 seconds. A value `int()` reads as under a second fails every write in Python, so it is
/// unread too.
fn redis_ttl(params: CacheParams<'_>) -> Result<Duration, Unread> {
    params
        .first_ttl(
            ["default_in_redis_ttl", "ttl", "default_redis_ttl"],
            whole_seconds,
        )
        .map(|ttl| ttl.unwrap_or(DEFAULT_REDIS_TTL))
}

/// `Cache.ttl`, which `default_in_memory_ttl` replaces when set, else `InMemoryCache`'s ten
/// minutes. A value that is no time to keep an answer for is unread.
fn local_ttl(params: CacheParams<'_>) -> Result<Duration, Unread> {
    params
        .first_ttl(["default_in_memory_ttl", "ttl"], |value| {
            Duration::try_from_secs_f64(value.as_f64()?)
                .ok()
                .filter(|ttl| !ttl.is_zero())
        })
        .map(|ttl| ttl.unwrap_or(DEFAULT_LOCAL_TTL))
}

fn whole_seconds(value: &Value) -> Option<Duration> {
    let seconds = match value {
        Value::Number(number) => number.as_u64().or_else(|| {
            number
                .as_f64()
                .filter(|seconds| seconds.is_finite())
                .map(|seconds| seconds as u64)
        }),
        _ => None,
    }?;
    (seconds >= 1).then(|| Duration::from_secs(seconds))
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;

    fn read(yaml: &str) -> Result<ResponseCacheSettings, Unread> {
        let settings: RedisSettings = serde_yaml_ng::from_str(yaml).unwrap();
        settings.response_cache()
    }

    fn read_local(yaml: &str) -> Result<ResponseCacheSettings, Unread> {
        LocalCacheSettings(serde_yaml_ng::from_str(yaml).unwrap()).response_cache()
    }

    #[rstest]
    #[case::unset("type: local", Ok(600.0))]
    #[case::ttl("ttl: 30", Ok(30.0))]
    #[case::a_fraction_is_kept("ttl: 0.5", Ok(0.5))]
    #[case::default_in_memory_ttl_wins("ttl: 30\ndefault_in_memory_ttl: 90", Ok(90.0))]
    #[case::a_redis_ttl_is_not_read("default_in_redis_ttl: 30\ndefault_redis_ttl: 30", Ok(600.0))]
    #[case::zero("ttl: 0", Err(Unread("ttl")))]
    #[case::text("default_in_memory_ttl: \"90\"", Err(Unread("default_in_memory_ttl")))]
    fn a_local_write_expires_after_the_memory_ttl(
        #[case] yaml: &str,
        #[case] seconds: Result<f64, Unread>,
    ) {
        assert_eq!(
            read_local(yaml).map(|settings| settings.ttl.as_secs_f64()),
            seconds
        );
    }

    #[rstest]
    #[case::unset("type: redis", true)]
    #[case::listed("supported_call_types: [anthropic_messages]", true)]
    #[case::only_the_async_name("supported_call_types: [aanthropic_messages]", false)]
    #[case::empty("supported_call_types: []", false)]
    #[case::none("supported_call_types: null", false)]
    #[case::others_only("supported_call_types: [acompletion, aresponses]", false)]
    #[case::excluded("excluded_call_types: [anthropic_messages]", false)]
    #[case::excluded_from_a_list(
        "supported_call_types: [anthropic_messages, acompletion]\nexcluded_call_types: [anthropic_messages]",
        false
    )]
    #[case::other_exclusions("excluded_call_types: [aembedding, embedding]", true)]
    #[case::no_exclusions("excluded_call_types: []", true)]
    fn messages_are_cached_only_when_supported_call_types_names_them(
        #[case] yaml: &str,
        #[case] cached: bool,
    ) {
        assert_eq!(read(yaml).unwrap().caches("anthropic_messages"), cached);
    }

    #[rstest]
    #[case::unset("type: redis", 60)]
    #[case::ttl("ttl: 600", 600)]
    #[case::a_fraction_is_truncated("ttl: 600.9", 600)]
    #[case::default_in_redis_ttl_wins("ttl: 600\ndefault_in_redis_ttl: 30", 30)]
    #[case::ttl_over_default_redis_ttl("ttl: 600\ndefault_redis_ttl: 30", 600)]
    #[case::default_redis_ttl("default_redis_ttl: 30", 30)]
    #[case::null_ttl("ttl: null\ndefault_redis_ttl: 30", 30)]
    fn each_write_expires_after_the_ttl_python_sends(#[case] yaml: &str, #[case] seconds: u64) {
        assert_eq!(read(yaml).unwrap().ttl, Duration::from_secs(seconds));
    }

    #[rstest]
    #[case::unset("type: redis", Some(4))]
    #[case::set("max_messages: 10", Some(10))]
    #[case::no_limit("max_messages: null", None)]
    fn max_messages_defaults_to_four(#[case] yaml: &str, #[case] limit: Option<i64>) {
        assert_eq!(read(yaml).unwrap().max_messages, limit);
    }

    #[rstest]
    #[case::unset("type: redis", CacheMode::DefaultOn)]
    #[case::null("mode: null", CacheMode::DefaultOn)]
    #[case::on("mode: default_on", CacheMode::DefaultOn)]
    #[case::off("mode: default_off", CacheMode::DefaultOff)]
    fn mode_is_read_as_cache_mode(#[case] yaml: &str, #[case] mode: CacheMode) {
        assert_eq!(read(yaml).unwrap().mode, mode);
    }

    #[rstest]
    #[case::call_types_not_a_list(
        "supported_call_types: anthropic_messages",
        "supported_call_types"
    )]
    #[case::call_type_not_text("supported_call_types: [1]", "supported_call_types")]
    #[case::exclusions_not_a_list("excluded_call_types: embedding", "excluded_call_types")]
    #[case::unknown_mode("mode: sometimes", "mode")]
    #[case::text_ttl("ttl: \"600\"", "ttl")]
    #[case::zero_ttl("ttl: 0.5", "ttl")]
    #[case::negative_ttl("ttl: -5", "ttl")]
    #[case::text_default_in_redis_ttl("default_in_redis_ttl: soon", "default_in_redis_ttl")]
    #[case::text_default_redis_ttl("default_redis_ttl: \"30\"", "default_redis_ttl")]
    #[case::answers_shared_by_a_team("exact_cache_scope: team", "exact_cache_scope")]
    #[case::fractional_max_messages("max_messages: 4.5", "max_messages")]
    fn a_value_cache_would_read_another_way_is_unread(
        #[case] yaml: &str,
        #[case] key: &'static str,
    ) {
        assert_eq!(read(yaml), Err(Unread(key)));
    }
}
