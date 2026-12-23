use std::{collections::BTreeSet, num::NonZeroUsize, time::Duration};

use litellm_python_compat::{
    Value as PyValue,
    flags::{lax_bool, str_to_bool_or_truthy},
    lenient::{IsTrue, LaxBool, Lenient, StrBool, Truthy},
    number::seconds,
    pydantic::{validate_float, validate_int},
};
use litellm_secret_value::SecretValue;
use serde::{Deserialize, Deserializer, de::Error as _};
use serde_with::{Map, serde_as};
use veil::Redact;

use crate::{
    AdditionalFields, AddressList, CacheSettings, JwtAuthSettings, LitellmRole, Object,
    PassThroughEndpoint, PriorityReservation, PriorityReservationSettings, RedisSettings,
    RolePermissions, RouteList, Spelled, Value, value::one_or_many,
};

#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct UserHeaderMapping {
    pub header_name: String,
    pub litellm_user_role: LitellmRole,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
#[serde(try_from = "String")]
pub struct Affix(String);

impl TryFrom<String> for Affix {
    type Error = &'static str;

    fn try_from(text: String) -> Result<Self, Self::Error> {
        match text.is_empty() {
            true => Err("a user id prefix or suffix must not be empty"),
            false => Ok(Self(text)),
        }
    }
}

impl Affix {
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

#[derive(Clone, Debug, Deserialize, PartialEq, Eq)]
#[serde(try_from = "UserIdAffixRule")]
pub enum UserIdAffix {
    Prefix(Affix),
    Suffix(Affix),
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct UserIdAffixRule {
    prefix: Option<Affix>,
    suffix: Option<Affix>,
}

impl TryFrom<UserIdAffixRule> for UserIdAffix {
    type Error = &'static str;

    fn try_from(rule: UserIdAffixRule) -> Result<Self, Self::Error> {
        match (rule.prefix, rule.suffix) {
            (Some(prefix), None) => Ok(Self::Prefix(prefix)),
            (None, Some(suffix)) => Ok(Self::Suffix(suffix)),
            _ => Err("a strip_user_id_affixes rule names exactly one of prefix or suffix"),
        }
    }
}

fn strip_user_id_affixes<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Box<[UserIdAffix]>, D::Error> {
    Ok(Option::<Box<[UserIdAffix]>>::deserialize(deserializer)?.unwrap_or_default())
}

fn cost_discounts<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Vec<(String, f64)>, D::Error> {
    use litellm_python_compat::Value as Python;
    let Some(Python::Dict(entries)) = Option::<Python>::deserialize(deserializer)? else {
        return Ok(Vec::new());
    };
    Ok(entries
        .into_iter()
        .filter_map(|(key, fraction)| match key {
            Python::Str(key) => Some((
                key,
                validate_float(&fraction).filter(|fraction| fraction.is_finite())?,
            )),
            _ => None,
        })
        .collect())
}

fn user_header_mappings<'de, D: serde::Deserializer<'de>>(
    deserializer: D,
) -> Result<Box<[UserHeaderMapping]>, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Shape {
        One(UserHeaderMapping),
        Many(Box<[UserHeaderMapping]>),
    }
    Ok(match Option::<Shape>::deserialize(deserializer)? {
        None => Box::default(),
        Some(Shape::One(mapping)) => Box::new([mapping]),
        Some(Shape::Many(mappings)) => mappings,
    })
}

/// `general_settings.user_api_key_cache_ttl` as the proxy reads it at startup: `float(value)` seconds
/// handed to the auth cache store, which reads a negative number as zero and refuses infinity and
/// NaN, so the proxy does not start over a value refused here.
fn user_api_key_cache_ttl<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<Duration>, D::Error> {
    Option::<litellm_python_compat::Value>::deserialize(deserializer)?
        .map(|value| {
            validate_float(&value)
                .and_then(|value| seconds(value).ok())
                .ok_or_else(|| D::Error::custom("expected a finite number of seconds"))
        })
        .transpose()
}

/// `general_settings.user_api_key_cache_max_size` as `ConfigGeneralSettings` validates it: a lax
/// `int` greater than zero, so the proxy does not start over a value refused here.
fn user_api_key_cache_max_size<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<NonZeroUsize>, D::Error> {
    Option::<litellm_python_compat::Value>::deserialize(deserializer)?
        .map(|value| {
            validate_int(&value)
                .and_then(|number| usize::try_from(number).ok())
                .and_then(NonZeroUsize::new)
                .ok_or_else(|| D::Error::custom("expected an integer greater than zero"))
        })
        .transpose()
}

#[derive(Clone, Debug, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum TracingStoreKind {
    Clickhouse,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClickHouseStoreSettings {
    #[serde(rename = "type")]
    pub kind: TracingStoreKind,
    pub url: Option<SecretValue>,
    pub database: Option<String>,
    pub retention_days: Option<Spelled<f64>>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
pub enum TracingStoreSettings {
    ClickHouse(ClickHouseStoreSettings),
}

#[derive(Clone, Default, Debug, Deserialize)]
#[serde(default)]
pub struct TracingSettings {
    pub store: Option<TracingStoreSettings>,
    #[serde(flatten)]
    pub additional_fields: AdditionalFields,
}

/// Wraps present null and invalid flag values so admission can distinguish them from an omitted key.
fn lax_bool_with_presence<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<Option<bool>>, D::Error> {
    let value =
        serde_with::de::DeserializeAsWrap::<Option<bool>, LaxBool>::deserialize(deserializer)?;
    Ok(Some(value.into_inner()))
}

fn transaction_buffer_flag<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<Option<bool>, D::Error> {
    Ok(Some(
        PyValue::deserialize(deserializer)
            .ok()
            .is_some_and(|value| str_to_bool_or_truthy(&value)),
    ))
}

/// A flag the proxy turns on only when it `is True`, read here by `lax_bool` as every flag is.
/// The two agree on a boolean and disagree on a value `lax_bool` reads as on, such as `"true"` or
/// `1`, which the proxy reads as off.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IsTrueFlag {
    Bool(bool),
    Lax(Option<bool>),
}

impl IsTrueFlag {
    pub fn is_on(self) -> bool {
        matches!(self, Self::Bool(true) | Self::Lax(Some(true)))
    }

    /// On here, where the proxy reads it as off.
    pub fn is_on_only_by_lax_bool(self) -> bool {
        matches!(self, Self::Lax(Some(true)))
    }
}

impl<'de> Deserialize<'de> for IsTrueFlag {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Ok(match PyValue::deserialize(deserializer).ok() {
            Some(PyValue::Bool(on)) => Self::Bool(on),
            written => Self::Lax(written.and_then(|value| lax_bool(&value))),
        })
    }
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq)]
#[serde(untagged)]
pub enum RetentionPeriod {
    Days(i64),
    Text(String),
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq)]
#[serde(untagged)]
pub enum StorageSize {
    Bytes(i64),
    Text(String),
}

#[serde_as]
#[derive(Clone, Debug, Deserialize)]
#[serde(default)]
pub struct GeneralSettings {
    pub completion_model: Option<String>,
    pub max_in_flight_requests_per_worker: Option<u64>,
    pub max_queued_requests_per_worker: Option<u64>,
    pub admission_queue_timeout_seconds: f64,
    pub master_key: Option<SecretValue>,
    pub litellm_license: Option<SecretValue>,
    pub database_url: Option<SecretValue>,
    pub tracing: Option<TracingSettings>,
    pub database_connection_pool_limit: Option<u64>,
    pub database_connection_timeout: Option<f64>,
    pub database_connect_timeout: Option<f64>,
    pub database_socket_timeout: Option<f64>,
    pub database_max_idle_connection_lifetime: Option<f64>,
    pub database_connection_pool_timeout: Option<Spelled<f64>>,
    pub database_statement_timeout: Option<Spelled<f64>>,
    pub database_lock_timeout: Option<Spelled<f64>>,
    pub database_idle_in_transaction_session_timeout: Option<Spelled<f64>>,
    #[serde_as(as = "StrBool")]
    pub database_disable_prepared_statements: bool,
    pub max_parallel_requests: Option<u64>,
    pub global_max_parallel_requests: Option<u64>,
    pub max_request_size_mb: Option<f64>,
    pub max_response_size_mb: Option<u64>,
    /// `None` when neither the config nor `PROXY_CONFIG_RELOAD_INTERVAL_SECONDS` sets it.
    pub proxy_config_reload_interval_seconds: Option<i64>,
    #[serde(default, with = "serde_with::rust::double_option")]
    pub proxy_batch_write_at: Option<Option<f64>>,
    pub background_health_checks: Option<bool>,
    pub health_check_interval: u64,
    pub health_check_concurrency: Option<u64>,
    pub store_model_in_db: Option<bool>,
    #[serde(deserialize_with = "transaction_buffer_flag")]
    pub use_redis_transaction_buffer: Option<bool>,
    #[serde(deserialize_with = "crate::value::when_present")]
    pub use_spend_logs_ledger: Option<Lenient<bool>>,
    #[serde(deserialize_with = "crate::value::when_present")]
    pub disable_spend_logs: Option<Lenient<bool>>,
    #[serde(default, deserialize_with = "lax_bool_with_presence")]
    pub disable_error_logs: Option<Option<bool>>,
    #[serde(default, deserialize_with = "lax_bool_with_presence")]
    pub store_prompts_in_spend_logs: Option<Option<bool>>,
    #[serde(default, with = "serde_with::rust::double_option")]
    pub maximum_spend_logs_retention_period: Option<Option<RetentionPeriod>>,
    #[serde(default, with = "serde_with::rust::double_option")]
    pub maximum_spend_logs_retention_interval: Option<Option<String>>,
    #[serde(default, with = "serde_with::rust::double_option")]
    pub maximum_autorouter_session_retention_period: Option<Option<RetentionPeriod>>,
    #[serde(default, with = "serde_with::rust::double_option")]
    pub maximum_health_check_retention_period: Option<Option<RetentionPeriod>>,
    #[serde(default, with = "serde_with::rust::double_option")]
    pub maximum_daily_tag_spend_retention_period: Option<Option<RetentionPeriod>>,
    #[serde(default, with = "serde_with::rust::double_option")]
    pub maximum_spend_logs_size: Option<Option<StorageSize>>,
    pub forward_client_headers_to_llm_api: Option<bool>,
    pub cancel_on_disconnect: Option<bool>,
    pub return_raw_model_name: Option<bool>,
    pub infer_model_from_keys: Option<bool>,
    pub enable_public_model_hub: bool,
    pub dangerously_permit_weak_or_unset_master_key: Option<bool>,
    pub plugins: Option<Box<[Object]>>,
    pub coordination_redis: Option<RedisSettings>,
    pub mcp_allowed_hosts: Option<Box<[String]>>,
    pub mcp_allowed_origins: Box<[String]>,
    pub pass_through_endpoints: Option<Box<[PassThroughEndpoint]>>,
    /// `general_settings.get(...) is True`, how the proxy reads each auth flag.
    #[serde_as(as = "IsTrue")]
    pub enable_jwt_auth: bool,
    #[serde_as(as = "IsTrue")]
    pub enable_oauth2_auth: bool,
    #[serde_as(as = "IsTrue")]
    pub enable_oauth2_proxy_auth: bool,
    #[serde_as(as = "IsTrue")]
    pub allow_user_auth: bool,
    #[serde_as(as = "StrBool")]
    pub allow_requests_on_db_unavailable: bool,
    #[serde_as(as = "IsTrue")]
    pub allow_client_side_credentials: bool,
    #[serde_as(as = "IsTrue")]
    pub disable_budget_reservation: bool,
    pub public_routes: Option<RouteList>,
    pub allowed_ips: Option<AddressList>,
    #[serde_as(as = "IsTrue")]
    pub use_x_forwarded_for: bool,
    #[serde(deserialize_with = "crate::value::when_present")]
    pub allowed_routes: Option<RouteList>,
    pub custom_auth: Option<String>,
    pub litellm_key_header_name: Option<String>,
    pub required_customer_headers: Box<[String]>,
    pub litellm_jwtauth: Option<JwtAuthSettings>,
    pub role_permissions: Option<Box<[RolePermissions]>>,
    /// `bool(general_settings.get("enforce_rbac"))`
    #[serde_as(as = "Truthy")]
    pub enforce_rbac: bool,
    pub user_header_name: Option<String>,
    /// Which tokens a TPM limit counts: `input`, `output`, or anything else for their total.
    pub token_rate_limit_type: Option<String>,
    #[serde(deserialize_with = "strip_user_id_affixes")]
    pub strip_user_id_affixes: Box<[UserIdAffix]>,
    #[serde(deserialize_with = "user_header_mappings")]
    pub user_header_mappings: Box<[UserHeaderMapping]>,
    #[serde(deserialize_with = "user_api_key_cache_ttl")]
    pub user_api_key_cache_ttl: Option<Duration>,
    #[serde(deserialize_with = "user_api_key_cache_max_size")]
    pub user_api_key_cache_max_size: Option<NonZeroUsize>,
    #[serde(flatten)]
    pub additional_fields: AdditionalFields,
}

/// Where a request's spend is settled: from the delivery stored beside its spend log, or from the
/// balance and daily aggregates worked out at request time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AccountingMode {
    Ledger,
    Legacy,
}

/// The three `general_settings` flags that decide how a request's spend is written. Each is its
/// own axis: `use_spend_logs_ledger`, `use_redis_transaction_buffer`, and `disable_spend_logs`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpendSettings {
    pub accounting: AccountingMode,
    pub buffered: bool,
    pub keep_logs: bool,
}

impl Default for SpendSettings {
    fn default() -> Self {
        Self {
            accounting: AccountingMode::Ledger,
            buffered: false,
            keep_logs: true,
        }
    }
}

impl SpendSettings {
    /// The `general_settings` key of the first flag `other` reads differently.
    pub fn differs_on(&self, other: &Self) -> Option<&'static str> {
        [
            (
                self.buffered != other.buffered,
                "use_redis_transaction_buffer",
            ),
            (self.accounting != other.accounting, "use_spend_logs_ledger"),
            (self.keep_logs != other.keep_logs, "disable_spend_logs"),
        ]
        .into_iter()
        .find_map(|(differs, key)| differs.then_some(key))
    }
}

impl GeneralSettings {
    /// The spend settings as written, or the key whose value is no boolean. A request the
    /// gateway serves is settled from its delivery whatever `use_spend_logs_ledger` says: the
    /// flag only decides whether the Python proxy's own requests use deliveries too.
    pub fn spend(&self) -> Result<SpendSettings, &'static str> {
        let flag = |setting: &Option<Lenient<bool>>, default: bool, key: &'static str| match setting
        {
            Some(value) => value.valid().copied().ok_or(key),
            None => Ok(default),
        };
        Ok(SpendSettings {
            accounting: flag(&self.use_spend_logs_ledger, false, "use_spend_logs_ledger")
                .map(|_everywhere| AccountingMode::Ledger)?,
            buffered: self.use_redis_transaction_buffer == Some(true),
            keep_logs: !flag(&self.disable_spend_logs, false, "disable_spend_logs")?,
        })
    }
}

impl Default for GeneralSettings {
    fn default() -> Self {
        Self {
            completion_model: None,
            max_in_flight_requests_per_worker: None,
            max_queued_requests_per_worker: None,
            admission_queue_timeout_seconds: 1.0,
            master_key: None,
            litellm_license: None,
            database_url: None,
            tracing: None,
            database_connection_pool_limit: Some(10),
            database_connection_timeout: Some(60.0),
            database_connect_timeout: None,
            database_socket_timeout: None,
            database_max_idle_connection_lifetime: Some(60.0),
            database_connection_pool_timeout: None,
            database_statement_timeout: None,
            database_lock_timeout: None,
            database_idle_in_transaction_session_timeout: None,
            database_disable_prepared_statements: false,
            max_parallel_requests: None,
            global_max_parallel_requests: None,
            max_request_size_mb: None,
            max_response_size_mb: None,
            proxy_config_reload_interval_seconds: None,
            proxy_batch_write_at: None,
            background_health_checks: None,
            health_check_interval: 300,
            health_check_concurrency: None,
            store_model_in_db: None,
            use_redis_transaction_buffer: None,
            use_spend_logs_ledger: None,
            disable_spend_logs: None,
            disable_error_logs: None,
            store_prompts_in_spend_logs: None,
            maximum_spend_logs_retention_period: None,
            maximum_spend_logs_retention_interval: None,
            maximum_autorouter_session_retention_period: None,
            maximum_health_check_retention_period: None,
            maximum_daily_tag_spend_retention_period: None,
            maximum_spend_logs_size: None,
            forward_client_headers_to_llm_api: None,
            cancel_on_disconnect: None,
            return_raw_model_name: None,
            infer_model_from_keys: None,
            enable_public_model_hub: false,
            dangerously_permit_weak_or_unset_master_key: None,
            plugins: None,
            coordination_redis: None,
            mcp_allowed_hosts: None,
            mcp_allowed_origins: Box::default(),
            pass_through_endpoints: None,
            enable_jwt_auth: false,
            enable_oauth2_auth: false,
            enable_oauth2_proxy_auth: false,
            allow_user_auth: false,
            allow_requests_on_db_unavailable: false,
            allow_client_side_credentials: false,
            disable_budget_reservation: false,
            public_routes: None,
            allowed_ips: None,
            use_x_forwarded_for: false,
            allowed_routes: None,
            custom_auth: None,
            litellm_key_header_name: None,
            required_customer_headers: Box::default(),
            litellm_jwtauth: None,
            role_permissions: None,
            enforce_rbac: false,
            user_header_name: None,
            token_rate_limit_type: None,
            strip_user_id_affixes: Box::default(),
            user_header_mappings: Box::default(),
            user_api_key_cache_ttl: None,
            user_api_key_cache_max_size: None,
            additional_fields: AdditionalFields::default(),
        }
    }
}

/// Callback entries can carry credentials inline, so only whether they are set is printed.
#[serde_as]
#[derive(Clone, Default, Deserialize, Redact)]
#[serde(default)]
pub struct LiteLlmSettings {
    pub ssl_verify: Option<Spelled<bool>>,
    pub ssl_certificate: Option<String>,
    pub ssl_security_level: Option<String>,
    pub ssl_ecdh_curve: Option<String>,
    pub force_ipv4: Option<bool>,
    pub http2: Option<bool>,
    pub aiohttp_trust_env: Option<bool>,
    pub disable_aiohttp_trust_env: Option<bool>,
    pub disable_aiohttp_transport: Option<bool>,
    #[serde_as(as = "LaxBool")]
    pub drop_params: Option<bool>,
    #[serde_as(as = "LaxBool")]
    pub include_cost_in_streaming_usage: Option<bool>,
    #[serde_as(as = "LaxBool")]
    pub modify_params: Option<bool>,
    #[serde_as(as = "LaxBool")]
    pub enable_anthropic_prompt_caching: Option<bool>,
    /// `bool(value)`, as Python's `litellm.reasoning_auto_summary or ...` reads the setting.
    #[serde_as(as = "Truthy")]
    pub reasoning_auto_summary: bool,
    #[serde_as(as = "LaxBool")]
    pub use_chat_completions_url_for_anthropic_messages: Option<bool>,
    #[serde_as(as = "LaxBool")]
    pub route_all_chat_openai_to_responses: Option<bool>,
    #[serde_as(as = "LaxBool")]
    pub gemini_live_defer_setup: Option<bool>,
    #[serde_as(as = "LaxBool")]
    pub return_response_headers: Option<bool>,
    pub anthropic_prompt_caching_ttl: Option<String>,
    pub model_cost_map_url: Option<SecretValue>,
    pub blog_posts_url: Option<SecretValue>,
    pub anthropic_beta_headers_url: Option<SecretValue>,
    pub autorouter_presets_url: Option<SecretValue>,
    pub request_timeout: Option<Spelled<f64>>,
    pub num_retries: Option<u64>,
    pub cache: Option<bool>,
    pub cache_params: Option<CacheSettings>,
    #[serde_as(as = "LaxBool")]
    pub enable_redis_auth_cache: Option<bool>,
    #[serde_as(as = "LaxBool")]
    pub store_audit_logs: Option<bool>,
    #[serde_as(as = "IsTrue")]
    pub strip_base64_files_from_logs: bool,
    #[serde(deserialize_with = "one_or_many")]
    #[redact(fixed = 3)]
    pub callbacks: Option<Vec<Value>>,
    #[serde(deserialize_with = "one_or_many")]
    #[redact(fixed = 3)]
    pub success_callback: Option<Vec<Value>>,
    #[serde(deserialize_with = "one_or_many")]
    #[redact(fixed = 3)]
    pub failure_callback: Option<Vec<Value>>,
    /// As written, since Python records nothing for a lone string, which it walks letter by letter.
    #[redact(fixed = 3)]
    pub service_callback: Option<Value>,
    pub json_logs: Option<bool>,
    pub set_verbose: Option<bool>,
    /// As written: the proxy leaves `/metrics` open only when this is exactly `false`.
    pub require_auth_for_metrics_endpoint: Option<Value>,
    pub prometheus_emit_stream_label: Option<IsTrueFlag>,
    pub prometheus_exclude_metrics: Option<Lenient<BTreeSet<String>>>,
    pub prometheus_exclude_labels: Option<Lenient<BTreeSet<String>>>,
    pub prometheus_initialize_budget_metrics: Option<Lenient<bool>>,
    /// In the order written, which the proxy's dict keeps.
    #[serde_as(as = "Option<Map<_, _>>")]
    pub priority_reservation: Option<Vec<(String, PriorityReservation)>>,
    pub priority_reservation_settings: Option<PriorityReservationSettings>,
    /// The fraction each `<provider>` or `<provider>/<model pattern>` key takes off a call's cost,
    /// in the order written, which breaks a tie between two patterns. A value `float()` does not
    /// read or reads as NaN or an infinity is no discount, and so is a setting that is no mapping.
    #[serde(deserialize_with = "cost_discounts")]
    pub cost_discount_config: Vec<(String, f64)>,
    #[serde(flatten)]
    pub additional_fields: AdditionalFields,
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use std::{num::NonZeroUsize, time::Duration};

    use super::{
        AccountingMode, Affix, GeneralSettings, IsTrueFlag, LiteLlmSettings, RetentionPeriod,
        UserIdAffix,
    };
    use crate::{Config, JwtAuthSettings, RouteList};

    /// Expected values from `str_to_bool(value) if isinstance(value, str) else value` read as a condition,
    /// how `get_transaction_buffer_redis_cache` and `should_commit_spend_updates_to_redis` read the setting.
    #[rstest]
    #[case::text_true("\"true\"", true)]
    #[case::padded_text("\" True \"", true)]
    #[case::text_false("\"false\"", false)]
    #[case::yes_is_not_true("\"yes\"", false)]
    #[case::on_is_not_true("\"on\"", false)]
    #[case::text_one_is_not_true("\"1\"", false)]
    #[case::number_one("1", true)]
    #[case::number_zero("0", false)]
    #[case::boolean("true", true)]
    #[case::null("null", false)]
    fn the_transaction_buffer_flag_reads_like_str_to_bool(
        #[case] value: &str,
        #[case] expected: bool,
    ) {
        let config = Config::from_yaml(&format!(
            "general_settings:\n  use_redis_transaction_buffer: {value}"
        ))
        .unwrap();
        assert_eq!(
            config.general_settings.use_redis_transaction_buffer == Some(true),
            expected
        );
    }

    #[rstest]
    #[case::defaults("{}", Ok((AccountingMode::Ledger, false, true)))]
    #[case::explicitly_unbuffered("{use_redis_transaction_buffer: false}", Ok((AccountingMode::Ledger, false, true)))]
    #[case::unbuffered_ledger_off("{use_spend_logs_ledger: false}", Ok((AccountingMode::Ledger, false, true)))]
    #[case::unbuffered_without_logs("{disable_spend_logs: true}", Ok((AccountingMode::Ledger, false, false)))]
    #[case::buffered_ledger("{use_redis_transaction_buffer: true}", Ok((AccountingMode::Ledger, true, true)))]
    #[case::buffered_ledger_off(
        "{use_redis_transaction_buffer: true, use_spend_logs_ledger: false}",
        Ok((AccountingMode::Ledger, true, true))
    )]
    #[case::buffered_ledger_without_logs(
        "{use_redis_transaction_buffer: true, disable_spend_logs: true}",
        Ok((AccountingMode::Ledger, true, false))
    )]
    #[case::buffered_ledger_off_without_logs(
        "{use_redis_transaction_buffer: true, use_spend_logs_ledger: false, disable_spend_logs: true}",
        Ok((AccountingMode::Ledger, true, false))
    )]
    #[case::quoted_ledger_flag(
        "{use_redis_transaction_buffer: true, use_spend_logs_ledger: 'false'}",
        Err("use_spend_logs_ledger")
    )]
    #[case::null_log_flag("{disable_spend_logs: null}", Err("disable_spend_logs"))]
    fn spend_reads_each_flag_on_its_own_axis(
        #[case] settings: &str,
        #[case] expected: Result<(AccountingMode, bool, bool), &str>,
    ) {
        let config = Config::from_yaml(&format!("general_settings: {settings}")).unwrap();
        assert_eq!(
            config.general_settings.spend().map(|spend| (
                spend.accounting,
                spend.buffered,
                spend.keep_logs
            )),
            expected
        );
    }

    #[rstest]
    #[case::same("{}", "{}", None)]
    #[case::buffer(
        "{use_redis_transaction_buffer: true}",
        "{}",
        Some("use_redis_transaction_buffer")
    )]
    #[case::accounting("{use_spend_logs_ledger: false}", "{}", None)]
    #[case::logs("{disable_spend_logs: true}", "{}", Some("disable_spend_logs"))]
    #[case::buffer_before_accounting(
        "{use_redis_transaction_buffer: true, use_spend_logs_ledger: false}",
        "{}",
        Some("use_redis_transaction_buffer")
    )]
    fn spend_settings_name_the_flag_that_differs(
        #[case] asked: &str,
        #[case] running: &str,
        #[case] key: Option<&str>,
    ) {
        let spend = |settings: &str| {
            Config::from_yaml(&format!("general_settings: {settings}"))
                .unwrap()
                .general_settings
                .spend()
                .unwrap()
        };
        assert_eq!(spend(asked).differs_on(&spend(running)), key);
    }

    #[rstest]
    #[case::fractions_in_the_order_written(
        r#"{vertex_ai: 0.1, "anthropic/claude-*": 0.2, anthropic: 0.05}"#,
        &[("vertex_ai", 0.1), ("anthropic/claude-*", 0.2), ("anthropic", 0.05)]
    )]
    #[case::a_fraction_written_as_text(r#"{anthropic: "0.25"}"#, &[("anthropic", 0.25)])]
    #[case::a_value_float_does_not_read("{anthropic: x.xx, openai: 0.1}", &[("openai", 0.1)])]
    #[case::a_fraction_that_is_not_finite(
        r#"{anthropic: .nan, vertex_ai: .inf, bedrock: -.inf, azure: "nan", openai: 0.1}"#,
        &[("openai", 0.1)]
    )]
    #[case::no_mapping("[anthropic]", &[])]
    #[case::null("null", &[])]
    fn cost_discount_config_keeps_the_fractions_a_call_can_be_discounted_by(
        #[case] written: &str,
        #[case] expected: &[(&str, f64)],
    ) {
        let config = Config::from_yaml(&format!(
            "litellm_settings:\n  cost_discount_config: {written}\n"
        ))
        .unwrap();

        assert_eq!(
            config.litellm_settings.cost_discount_config,
            expected
                .iter()
                .map(|(key, fraction)| ((*key).to_owned(), *fraction))
                .collect::<Vec<_>>()
        );
    }

    #[rstest]
    fn general_settings_keep_written_values_and_nulls() {
        let settings: GeneralSettings = serde_yaml_ng::from_str(
            "proxy_batch_write_at: 60.5\n\
             disable_error_logs: false\n\
             store_prompts_in_spend_logs: null\n\
             maximum_spend_logs_retention_period: 0\n\
             maximum_spend_logs_retention_interval: \"duration\"\n",
        )
        .unwrap();

        assert_eq!(settings.proxy_batch_write_at, Some(Some(60.5)));
        assert_eq!(settings.disable_error_logs, Some(Some(false)));
        assert_eq!(settings.store_prompts_in_spend_logs, Some(None));
        assert_eq!(
            settings.maximum_spend_logs_retention_period,
            Some(Some(RetentionPeriod::Days(0)))
        );
        assert_eq!(
            settings.maximum_spend_logs_retention_interval,
            Some(Some("duration".to_owned()))
        );
    }

    #[rstest]
    #[case::disable_error_logs_text("disable_error_logs: \"false\"\n", Some(Some(false)), None)]
    #[case::store_prompts_text("store_prompts_in_spend_logs: \"true\"\n", None, Some(Some(true)))]
    #[case::invalid_flag_text("disable_error_logs: \"invalid\"\n", Some(None), None)]
    fn general_settings_flags_use_lax_bool(
        #[case] yaml: &str,
        #[case] disable_error_logs: Option<Option<bool>>,
        #[case] store_prompts_in_spend_logs: Option<Option<bool>>,
    ) {
        let settings: GeneralSettings = serde_yaml_ng::from_str(yaml).unwrap();

        assert_eq!(settings.disable_error_logs, disable_error_logs);
        assert_eq!(
            settings.store_prompts_in_spend_logs,
            store_prompts_in_spend_logs
        );
    }

    #[rstest]
    #[case::left_out("{}\n", (false, false))]
    #[case::null("prometheus_emit_stream_label: null\n", (false, false))]
    #[case::the_boolean_true("prometheus_emit_stream_label: true\n", (true, false))]
    #[case::the_boolean_false("prometheus_emit_stream_label: false\n", (false, false))]
    #[case::text_true("prometheus_emit_stream_label: \"true\"\n", (true, true))]
    #[case::the_number_one("prometheus_emit_stream_label: 1\n", (true, true))]
    #[case::text_false("prometheus_emit_stream_label: \"false\"\n", (false, false))]
    #[case::a_word_that_is_no_flag("prometheus_emit_stream_label: maybe\n", (false, false))]
    fn an_is_true_flag_is_read_by_lax_bool_and_knows_where_the_proxy_reads_it_off(
        #[case] yaml: &str,
        #[case] expected: (bool, bool),
    ) {
        let settings: LiteLlmSettings = serde_yaml_ng::from_str(yaml).unwrap();
        let flag = settings.prometheus_emit_stream_label;

        assert_eq!(
            (
                flag.is_some_and(IsTrueFlag::is_on),
                flag.is_some_and(IsTrueFlag::is_on_only_by_lax_bool)
            ),
            expected
        );
    }

    #[rstest]
    #[case::stored_json_booleans(
        r#"{"general_settings":{"disable_error_logs":false,"store_prompts_in_spend_logs":true}}"#,
        Some(Some(false)),
        Some(Some(true))
    )]
    #[case::stored_json_text_flags(
        r#"{"general_settings":{"disable_error_logs":"false","store_prompts_in_spend_logs":"true"}}"#,
        Some(Some(false)),
        Some(Some(true))
    )]
    #[case::stored_json_numeric_flags(
        r#"{"general_settings":{"disable_error_logs":0,"store_prompts_in_spend_logs":1}}"#,
        Some(Some(false)),
        Some(Some(true))
    )]
    fn stored_json_general_settings_flags_use_lax_bool(
        #[case] json: &str,
        #[case] disable_error_logs: Option<Option<bool>>,
        #[case] store_prompts_in_spend_logs: Option<Option<bool>>,
    ) {
        let document: crate::Value = serde_json::from_str(json).unwrap();
        let config = crate::Config::from_value(document).unwrap();

        assert_eq!(
            config.general_settings.disable_error_logs,
            disable_error_logs
        );
        assert_eq!(
            config.general_settings.store_prompts_in_spend_logs,
            store_prompts_in_spend_logs
        );
    }

    #[rstest]
    fn fractional_proxy_batch_write_at_is_deserializable() {
        let settings: GeneralSettings =
            serde_yaml_ng::from_str("proxy_batch_write_at: 60.5\n").unwrap();

        assert_eq!(settings.proxy_batch_write_at, Some(Some(60.5)));
    }

    #[rstest]
    #[case::text("\"period\"", RetentionPeriod::Text("period".to_owned()))]
    #[case::days("7", RetentionPeriod::Days(7))]
    fn retention_period_keeps_string_and_integer_shapes(
        #[case] value: &str,
        #[case] expected: RetentionPeriod,
    ) {
        let yaml = format!("maximum_spend_logs_retention_period: {value}\n");
        let settings: GeneralSettings = serde_yaml_ng::from_str(&yaml).unwrap();

        assert_eq!(
            settings.maximum_spend_logs_retention_period,
            Some(Some(expected))
        );
    }

    #[rstest]
    fn new_general_settings_fields_default_to_unset() {
        let default = GeneralSettings::default();
        let parsed: GeneralSettings = serde_yaml_ng::from_str("{}\n").unwrap();
        let unset = (None, None, None, None, None);

        assert_eq!(
            (
                default.proxy_batch_write_at,
                default.disable_error_logs,
                default.store_prompts_in_spend_logs,
                default.maximum_spend_logs_retention_period,
                default.maximum_spend_logs_retention_interval,
            ),
            unset
        );
        assert_eq!(
            (
                parsed.proxy_batch_write_at,
                parsed.disable_error_logs,
                parsed.store_prompts_in_spend_logs,
                parsed.maximum_spend_logs_retention_period,
                parsed.maximum_spend_logs_retention_interval,
            ),
            unset
        );
    }

    #[test]
    fn jwt_auth_settings_hide_unknown_fields() {
        let settings: JwtAuthSettings =
            serde_json::from_value(serde_json::json!({"future_secret": "credential-value"}))
                .unwrap();

        let debug = format!("{settings:?}");

        assert!(!debug.contains("credential-value"), "{debug}");
        assert!(debug.contains("[REDACTED]"), "{debug}");
    }

    #[rstest]
    #[case::left_out(serde_json::json!({}), None)]
    #[case::written_with_no_value(
        serde_json::json!({"allowed_routes": null}),
        Some(RouteList::Malformed)
    )]
    #[case::written_as_text(
        serde_json::json!({"allowed_routes": "/health"}),
        Some(RouteList::Malformed)
    )]
    #[case::a_list(
        serde_json::json!({"allowed_routes": ["/health"]}),
        Some(RouteList::Valid(Box::from(["/health".to_owned()])))
    )]
    fn allowed_routes_is_a_list_wherever_the_key_is_written(
        #[case] general: serde_json::Value,
        #[case] expected: Option<RouteList>,
    ) {
        let settings: GeneralSettings = serde_json::from_value(general).unwrap();

        assert_eq!(settings.allowed_routes, expected);
    }

    #[rstest]
    #[case::a_word_for_on(serde_json::json!("on"), Some(true))]
    #[case::a_word_that_is_no_flag(serde_json::json!("banana"), None)]
    fn a_flag_key_written_as_text_is_read_by_the_one_flag_rule(
        #[case] written: serde_json::Value,
        #[case] expected: Option<bool>,
    ) {
        let settings: LiteLlmSettings =
            serde_json::from_value(serde_json::json!({"modify_params": written})).unwrap();

        assert_eq!(settings.modify_params, expected);
    }

    #[test]
    fn unset_text_flags_are_false() {
        let general: GeneralSettings = serde_json::from_value(serde_json::json!({})).unwrap();
        assert!(!general.allow_requests_on_db_unavailable && !general.enforce_rbac);
    }

    #[rstest]
    #[case::int(serde_json::json!(1), 1.0)]
    #[case::fraction(serde_json::json!(0.5), 0.5)]
    fn a_request_size_limit_is_an_int_or_a_float(
        #[case] limit: serde_json::Value,
        #[case] expected: f64,
    ) {
        let settings: GeneralSettings =
            serde_json::from_value(serde_json::json!({"max_request_size_mb": limit})).unwrap();
        assert_eq!(settings.max_request_size_mb, Some(expected));
    }

    #[rstest]
    #[case::unset(serde_json::json!({}), None)]
    #[case::null(serde_json::json!({"user_api_key_cache_ttl": null}), None)]
    #[case::int(serde_json::json!({"user_api_key_cache_ttl": 600}), Some(Duration::from_secs(600)))]
    #[case::fraction(serde_json::json!({"user_api_key_cache_ttl": 1.5}), Some(Duration::from_millis(1500)))]
    #[case::text(serde_json::json!({"user_api_key_cache_ttl": " 600 "}), Some(Duration::from_secs(600)))]
    #[case::negative_is_zero(serde_json::json!({"user_api_key_cache_ttl": -5}), Some(Duration::ZERO))]
    fn the_auth_cache_ttl_is_read_as_float_reads_it(
        #[case] written: serde_json::Value,
        #[case] expected: Option<Duration>,
    ) {
        let settings: GeneralSettings = serde_json::from_value(written).unwrap();

        assert_eq!(settings.user_api_key_cache_ttl, expected);
    }

    #[rstest]
    #[case::unset(serde_json::json!({}), None)]
    #[case::null(serde_json::json!({"user_api_key_cache_max_size": null}), None)]
    #[case::int(serde_json::json!({"user_api_key_cache_max_size": 500}), NonZeroUsize::new(500))]
    #[case::whole_float(serde_json::json!({"user_api_key_cache_max_size": 500.0}), NonZeroUsize::new(500))]
    #[case::text(serde_json::json!({"user_api_key_cache_max_size": "500"}), NonZeroUsize::new(500))]
    fn the_auth_cache_size_is_read_as_pydantic_reads_an_int(
        #[case] written: serde_json::Value,
        #[case] expected: Option<NonZeroUsize>,
    ) {
        let settings: GeneralSettings = serde_json::from_value(written).unwrap();

        assert_eq!(settings.user_api_key_cache_max_size, expected);
    }

    #[rstest]
    #[case::ttl_text_that_is_no_number(serde_json::json!({"user_api_key_cache_ttl": "soon"}))]
    #[case::ttl_infinity(serde_json::json!({"user_api_key_cache_ttl": "inf"}))]
    #[case::ttl_nan(serde_json::json!({"user_api_key_cache_ttl": "nan"}))]
    #[case::size_zero(serde_json::json!({"user_api_key_cache_max_size": 0}))]
    #[case::size_negative(serde_json::json!({"user_api_key_cache_max_size": -1}))]
    #[case::size_fraction(serde_json::json!({"user_api_key_cache_max_size": 1.5}))]
    #[case::size_text_that_is_no_int(serde_json::json!({"user_api_key_cache_max_size": "many"}))]
    fn an_auth_cache_setting_the_proxy_would_not_start_with_is_refused(
        #[case] written: serde_json::Value,
    ) {
        assert!(serde_json::from_value::<GeneralSettings>(written).is_err());
    }

    fn affix(text: &str) -> Affix {
        Affix::try_from(text.to_owned()).unwrap()
    }

    #[rstest]
    #[case::unset("{}", vec![])]
    #[case::null("strip_user_id_affixes: null", vec![])]
    #[case::in_written_order(
        "strip_user_id_affixes:\n  - suffix: _example\n  - prefix: ext-",
        vec![UserIdAffix::Suffix(affix("_example")), UserIdAffix::Prefix(affix("ext-"))],
    )]
    fn user_id_affixes_keep_the_written_order(
        #[case] yaml: &str,
        #[case] expected: Vec<UserIdAffix>,
    ) {
        let settings: GeneralSettings = serde_yaml_ng::from_str(yaml).unwrap();

        assert_eq!(settings.strip_user_id_affixes.into_vec(), expected);
    }

    #[rstest]
    #[case::empty_suffix("strip_user_id_affixes:\n  - suffix: \"\"")]
    #[case::empty_prefix("strip_user_id_affixes:\n  - prefix: \"\"")]
    #[case::two_keys_in_one_entry("strip_user_id_affixes:\n  - suffix: _example\n    prefix: ext-")]
    #[case::no_key("strip_user_id_affixes:\n  - {}")]
    #[case::unknown_key("strip_user_id_affixes:\n  - infix: _example")]
    #[case::bare_text("strip_user_id_affixes:\n  - _example")]
    fn a_user_id_affix_rule_the_proxy_would_not_start_with_is_refused(#[case] yaml: &str) {
        assert!(serde_yaml_ng::from_str::<GeneralSettings>(yaml).is_err());
    }
}
