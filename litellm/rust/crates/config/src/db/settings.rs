//! The settings rows of `LiteLLM_Config` layered over the config document, the way
//! `ProxyConfig._update_config_from_db` and `SettingsStore` in `litellm/proxy/config_resolvers/`
//! layer them.
//!
//! The overlay works on the document after its includes are merged and before any `os.environ/`
//! reference is resolved, which is where the proxy runs it. That way an `os.environ/` reference a
//! stored value holds resolves like one in the file, and the stored `environment_variables` land in
//! the document's own `environment_variables`, which `config-load` puts in front of the environment
//! every reference is read from. Nothing here touches the process environment.
//!
//! The rules, per section:
//! - The file wins per key. A stored value only fills a key the file does not declare, and a key
//!   the file declares, even as `null`, keeps the file's value. A stored `null` counts as absent
//! - `general_settings` takes only the keys the proxy manages from that row, and never the keys it
//!   reads from the `LiteLLM_UISettings` table instead. Those keys come from the `ui_settings` column
//!   of that table, which the file still wins over
//! - `litellm_settings` takes only the keys a stored row changes in the proxy
//! - `general_settings.coordination_redis` is the stored block when it names a connection target,
//!   over the file's, as `init_coordination_redis_from_db` applies it after the file's. A stored
//!   block that names none is dropped
//! - `general_settings.pass_through_endpoints` is the stored endpoints followed by each file
//!   endpoint whose `path` no stored endpoint has
//! - `environment_variables` drops the names [`StoredEnvironmentPolicy`] keeps to the proxy's own
//!   environment, in any case, and adds each stored name upper-cased beside the name as stored, as
//!   the proxy exports both

mod keys;

use std::collections::{BTreeMap, BTreeSet};

use litellm_env::Lookup;
use litellm_python_compat::flags::str_to_bool;
use litellm_secret_value::SecretValue;
use serde::Deserialize;
use serde_yaml_ng::Mapping;

use crate::{Object, Value};

/// A variable the proxy never takes from the database, only from its own environment:
/// `MCP_STDIO_ENABLED_ENV_VAR` in `litellm/proxy/mcp_server/stdio_gate.py`.
const MCP_STDIO_ENABLED: &str = "LITELLM_ENABLE_MCP_STDIO";
const PASS_THROUGH_ENDPOINTS: &str = "pass_through_endpoints";
const COORDINATION_REDIS: &str = "coordination_redis";
/// `CoordinationRedisParams.has_connection_target` in `litellm/proxy/_types.py`.
const REDIS_TARGETS: [&str; 4] = ["host", "url", "startup_nodes", "sentinel_nodes"];

/// `ProxyConfig.DB_ALLOWED_HOST_RUNTIME_ENV_KEYS_ENV_VAR`: the comma-separated host runtime names
/// the database may set.
pub const ALLOWED_HOST_RUNTIME_KEYS: &str = "LITELLM_ALLOW_DB_HOST_RUNTIME_ENV_KEYS";
/// `ProxyConfig.DB_AWS_ENDPOINT_OVERRIDES_ENV_VAR`: `true` lets the database set AWS endpoints.
pub const AWS_ENDPOINT_OVERRIDES: &str = "LITELLM_ALLOW_DB_AWS_ENDPOINT_OVERRIDES";
/// `ProxyConfig._DB_HOST_RUNTIME_BLOCKED_ENV_KEYS`, sorted. `NO_PROXY` is not one of them.
const HOST_RUNTIME_KEYS: &[&str] = &[
    "DYLD_INSERT_LIBRARIES",
    "DYLD_LIBRARY_PATH",
    "HOME",
    "LD_AUDIT",
    "LD_LIBRARY_PATH",
    "LD_PRELOAD",
    "LOGNAME",
    "PATH",
    "PYTHONHOME",
    "PYTHONPATH",
    "PYTHONSTARTUP",
    "SHELL",
    "USER",
];
/// `ProxyConfig._DB_AWS_ENDPOINT_OVERRIDE_ENV_KEYS`, sorted.
const AWS_ENDPOINT_KEYS: &[&str] = &[
    "AWS_BEDROCK_RUNTIME_ENDPOINT",
    "AWS_CONTAINER_CREDENTIALS_FULL_URI",
    "AWS_COST_EXPLORER_ENDPOINT",
    "AWS_EC2_METADATA_SERVICE_ENDPOINT",
    "AWS_ENDPOINT_URL",
    "AWS_ENDPOINT_URL_S3",
    "AWS_ENDPOINT_URL_STS",
    "AWS_STS_ENDPOINT",
];
/// `ProxyConfig._DB_AWS_ENDPOINT_URL_PREFIX`: every service-specific AWS endpoint.
const AWS_ENDPOINT_URL_PREFIX: &str = "AWS_ENDPOINT_URL_";

/// Which stored `environment_variables` the proxy takes from the database, as
/// `ProxyConfig._is_blocked_db_env_key` decides. The proxy reads the two controls only from its
/// own process environment, so a stored row or the config file never changes them. Host runtime
/// names and AWS endpoints are kept apart: each has its own control, and neither control opens the
/// other. The default takes neither, which is what a proxy without the controls set does.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StoredEnvironmentPolicy {
    allowed_host_runtime_keys: BTreeSet<String>,
    aws_endpoint_overrides: bool,
}

impl StoredEnvironmentPolicy {
    /// The policy the controls in `process`, the proxy's own environment, set. The AWS control is
    /// read by `str_to_bool`, not the one flag rule, so it opens in Rust only on the `true` that
    /// opens it in the Python proxy.
    pub fn from_process(process: &dyn Lookup) -> Self {
        let allowed_host_runtime_keys = process
            .get(ALLOWED_HOST_RUNTIME_KEYS)
            .unwrap_or_default()
            .split(',')
            .map(str::trim)
            .filter(|name| !name.is_empty())
            .map(str::to_uppercase)
            .collect();
        let aws_endpoint_overrides = process
            .get(AWS_ENDPOINT_OVERRIDES)
            .and_then(|text| str_to_bool(&text))
            .unwrap_or(false);
        Self {
            allowed_host_runtime_keys,
            aws_endpoint_overrides,
        }
    }

    /// Whether a stored variable named `name`, in any case, is layered into the config.
    fn takes(&self, name: &str) -> bool {
        let name = name.to_uppercase();
        if [
            MCP_STDIO_ENABLED,
            ALLOWED_HOST_RUNTIME_KEYS,
            AWS_ENDPOINT_OVERRIDES,
        ]
        .contains(&&*name)
        {
            return false;
        }
        if HOST_RUNTIME_KEYS.binary_search(&&*name).is_ok() {
            return self.allowed_host_runtime_keys.contains(&name);
        }
        if AWS_ENDPOINT_KEYS.binary_search(&&*name).is_ok()
            || name.starts_with(AWS_ENDPOINT_URL_PREFIX)
        {
            return self.aws_endpoint_overrides;
        }
        true
    }
}

/// A section of the config a `LiteLLM_Config` row of the same name layers over.
#[derive(
    Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, strum::IntoStaticStr, strum::VariantArray,
)]
pub enum Section {
    #[strum(serialize = "environment_variables")]
    EnvironmentVariables,
    #[strum(serialize = "general_settings")]
    GeneralSettings,
    #[strum(serialize = "litellm_settings")]
    LitellmSettings,
    #[strum(serialize = "router_settings")]
    RouterSettings,
}

/// The `param_value` of each settings row of `LiteLLM_Config`, decrypted by the caller, and the
/// `LiteLLM_UISettings` row. A missing row, a `null` one or one that is not a JSON object is an
/// empty section. A stored variable the caller could not decrypt, or that is `null`, is left out of
/// `environment_variables`, and so is one `environment_policy` does not take.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(default)]
pub struct SettingsRows {
    pub general_settings: Object,
    pub router_settings: Object,
    pub litellm_settings: Object,
    pub environment_variables: BTreeMap<String, SecretValue>,
    pub ui_settings: UiSettings,
    #[serde(skip)]
    pub environment_policy: StoredEnvironmentPolicy,
}

/// The `ui_settings` column of the `LiteLLM_UISettings` row, read as
/// `sync_ui_settings_to_general_settings` in
/// `litellm/proxy/ui_crud_endpoints/proxy_setting_endpoints.py` reads it. The column holds either
/// the settings object or, as some writers save it, that object's JSON text as a JSON string. A
/// missing row, or a value that is neither, is no settings.
#[derive(Clone, Debug, Default)]
pub struct UiSettings(Object);

impl UiSettings {
    /// The settings in `column`, the column's JSON text as the database returns it.
    pub fn from_json(column: &str) -> Self {
        serde_json::from_str(column).unwrap_or_default()
    }
}

impl std::ops::Deref for UiSettings {
    type Target = Object;

    fn deref(&self) -> &Object {
        &self.0
    }
}

impl<'de> Deserialize<'de> for UiSettings {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(untagged)]
        enum Stored {
            Object(Object),
            Text(String),
            Other(serde::de::IgnoredAny),
        }
        Ok(match Stored::deserialize(deserializer)? {
            Stored::Object(settings) => Self(settings),
            Stored::Text(text) => serde_json::from_str(&text).map(Self).unwrap_or_default(),
            Stored::Other(_) => Self::default(),
        })
    }
}

/// A key the file sets to something other than the stored value, so the stored value is never
/// used. The proxy logs each one with `config_ownership_message`.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Shadowed {
    pub section: Section,
    pub key: String,
}

/// The document with the stored settings layered in, and the stored keys the file shadows.
#[derive(Clone)]
pub struct Overlaid {
    pub document: Value,
    pub shadowed: Box<[Shadowed]>,
}

/// `document` holds decrypted stored values and the master key, so `Debug` leaves it out.
impl std::fmt::Debug for Overlaid {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Overlaid")
            .field("document", &"<redacted>")
            .field("shadowed", &self.shadowed)
            .finish()
    }
}

/// `document` with `rows` layered under it. Call it only when the proxy would read the database,
/// as [`super::switches::store_model_in_db`] says.
pub fn overlay(document: Value, rows: &SettingsRows) -> Overlaid {
    let Value::Mapping(mut document) = document else {
        return Overlaid {
            document,
            shadowed: Box::default(),
        };
    };
    let mut shadowed = Vec::new();
    for &section in <Section as strum::VariantArray>::VARIANTS {
        let name = Value::String(<&str>::from(section).to_owned());
        let file = document.remove(&name);
        let (merged, keys) = merge_stored_section(section, file, rows.section_values(section));
        shadowed.extend(keys.into_iter().map(|key| Shadowed { section, key }));
        if let Some(merged) = merged {
            document.insert(name, merged);
        }
    }
    shadowed.sort();
    Overlaid {
        document: Value::Mapping(document),
        shadowed: shadowed.into(),
    }
}

impl SettingsRows {
    /// The rows the proxy reads whenever it has a database, `store_model_in_db` or not: the UI
    /// settings (`sync_ui_settings_to_general_settings`) and the saved `coordination_redis` block
    /// (`init_coordination_redis_from_db`).
    #[must_use]
    pub fn always_read(self) -> Self {
        Self {
            general_settings: self
                .general_settings
                .iter()
                .filter(|(key, _)| *key == COORDINATION_REDIS)
                .map(|(key, value)| (key.clone(), value.clone()))
                .collect(),
            ui_settings: self.ui_settings,
            ..Self::default()
        }
    }

    /// The non-null stored values the proxy applies to `section`.
    fn section_values(&self, section: Section) -> Mapping {
        match section {
            Section::GeneralSettings => {
                let ui = |key: &str| keys::UI_SETTINGS.binary_search(&key).is_ok();
                let mut stored = to_applied_mapping(&self.general_settings, |key| {
                    keys::MANAGED_GENERAL_SETTINGS.binary_search(&key).is_ok() && !ui(key)
                });
                stored.extend(to_applied_mapping(&self.ui_settings.0, ui));
                stored
            }
            Section::RouterSettings => to_applied_mapping(&self.router_settings, |_| true),
            Section::LitellmSettings => to_applied_mapping(&self.litellm_settings, |key| {
                keys::STORED_LITELLM_SETTINGS.binary_search(&key).is_ok()
            }),
            Section::EnvironmentVariables => self.environment(),
        }
    }

    fn environment(&self) -> Mapping {
        let stored = self
            .environment_variables
            .iter()
            .filter(|(name, _)| self.environment_policy.takes(name));
        let upper = stored
            .clone()
            .map(|(name, value)| (name.to_uppercase(), value));
        stored
            .map(|(name, value)| (name.clone(), value))
            .chain(upper)
            .map(|(name, value)| {
                (
                    Value::String(name),
                    Value::String(value.expose().to_owned()),
                )
            })
            .collect()
    }
}

fn to_applied_mapping(row: &Object, applies: impl Fn(&str) -> bool) -> Mapping {
    row.iter()
        .filter(|(key, value)| !value.is_null() && applies(key))
        .map(|(key, value)| (Value::String(key.clone()), value.clone()))
        .collect()
}

/// The file's `section` with `stored` under it, `None` when the document should not have the
/// section, and the keys the file shadows.
fn merge_stored_section(
    section: Section,
    file: Option<Value>,
    mut stored: Mapping,
) -> (Option<Value>, Vec<String>) {
    let mut merged = match file {
        Some(Value::Mapping(own)) => own,
        file if stored.is_empty() => return (file, Vec::new()),
        _ => Mapping::new(),
    };
    if section == Section::GeneralSettings {
        let key = Value::String(PASS_THROUGH_ENDPOINTS.into());
        let declared = merged.remove(&key).filter(|value| !value.is_null());
        let endpoints = stored.remove(&key);
        if declared.is_some() || endpoints.is_some() {
            merged.insert(key, pass_through_endpoints(endpoints, declared));
        }
    }
    if section == Section::GeneralSettings {
        let key = Value::String(COORDINATION_REDIS.into());
        if let Some(saved) = stored.remove(&key).filter(names_redis_target) {
            merged.insert(key, saved);
        }
    }
    let mut shadowed = Vec::new();
    for (key, value) in stored {
        match merged.get(&key) {
            Some(own) if *own != value => shadowed.extend(key.as_str().map(str::to_owned)),
            Some(_) => {}
            None => {
                merged.insert(key, value);
            }
        }
    }
    (Some(Value::Mapping(merged)), shadowed)
}

fn names_redis_target(block: &Value) -> bool {
    REDIS_TARGETS
        .iter()
        .any(|target| block.get(target).is_some_and(|value| !value.is_null()))
}

/// `_pass_through_endpoints_beside_db`: every stored endpoint, then each file endpoint whose
/// `path` no stored endpoint has. A value that is not a list counts as no endpoints.
fn pass_through_endpoints(stored: Option<Value>, declared: Option<Value>) -> Value {
    let stored = endpoints(stored);
    let paths: Vec<_> = stored.iter().filter_map(path).cloned().collect();
    let beside = endpoints(declared)
        .into_iter()
        .filter(|endpoint| path(endpoint).is_none_or(|path| !paths.contains(path)));
    Value::Sequence(stored.iter().cloned().chain(beside).collect())
}

fn endpoints(value: Option<Value>) -> Vec<Value> {
    match value {
        Some(Value::Sequence(endpoints)) => endpoints,
        _ => Vec::new(),
    }
}

/// An endpoint's `path` as Python's `endpoint.get("path")` reads it, `None` for an endpoint that
/// is not a mapping.
fn path(endpoint: &Value) -> Option<&Value> {
    const NULL: &Value = &Value::Null;
    match endpoint {
        Value::Mapping(endpoint) => Some(endpoint.get(PASS_THROUGH_PATH).unwrap_or(NULL)),
        _ => None,
    }
}

const PASS_THROUGH_PATH: &str = "path";

#[cfg(test)]
mod tests {
    use rstest::rstest;
    use serde::Deserialize;

    use super::{
        Section, SettingsRows, Shadowed, StoredEnvironmentPolicy, UiSettings, keys, overlay,
    };
    use crate::Value;

    /// The policy a process environment holding only `controls` sets.
    fn policy(controls: &'static [(&'static str, &'static str)]) -> StoredEnvironmentPolicy {
        StoredEnvironmentPolicy::from_process(&|name: &str| {
            controls
                .iter()
                .find(|(control, _)| *control == name)
                .map(|(_, value)| (*value).to_owned())
        })
    }

    fn yaml(text: &str) -> Value {
        litellm_yaml::from_str(text).expect("test YAML parses")
    }

    fn rows(json: &str) -> SettingsRows {
        serde_json::from_str(json).expect("test rows parse")
    }

    #[test]
    fn debug_output_leaves_the_overlaid_document_out() {
        let overlaid = overlay(
            yaml("general_settings: {master_key: sk-file-secret}"),
            &rows(r#"{"general_settings": {"master_key": "sk-stored-secret"}}"#),
        );
        let printed = format!("{overlaid:?}");
        assert!(!printed.contains("secret"), "{printed}");
        assert!(printed.contains("master_key"), "{printed}");
    }

    fn shadowed(keys: &[(Section, &str)]) -> Box<[Shadowed]> {
        keys.iter()
            .map(|&(section, key)| Shadowed {
                section,
                key: key.to_owned(),
            })
            .collect()
    }

    #[rstest]
    #[case::stored_value_fills_a_key_the_file_leaves_unset(
        "general_settings: {max_parallel_requests: 1}",
        r#"{"general_settings": {"global_max_parallel_requests": 5}}"#,
        "general_settings: {max_parallel_requests: 1, global_max_parallel_requests: 5}",
        &[]
    )]
    #[case::stored_team_guardrail_settings_fill_general_settings(
        "general_settings: {max_parallel_requests: 1}",
        r#"{"general_settings": {"team_guardrails_apply_to_all_teams": true, "team_guardrails_resolve_os_environ": true}}"#,
        "general_settings: {max_parallel_requests: 1, team_guardrails_apply_to_all_teams: true, team_guardrails_resolve_os_environ: true}",
        &[]
    )]
    #[case::file_value_wins_and_shadows_a_different_stored_value(
        "router_settings: {num_retries: 1}",
        r#"{"router_settings": {"num_retries": 3, "timeout": 30}}"#,
        "router_settings: {num_retries: 1, timeout: 30}",
        &[(Section::RouterSettings, "num_retries")]
    )]
    #[case::equal_stored_value_is_not_shadowed(
        "router_settings: {num_retries: 3}",
        r#"{"router_settings": {"num_retries": 3}}"#,
        "router_settings: {num_retries: 3}",
        &[]
    )]
    #[case::file_null_still_owns_the_key(
        "general_settings: {completion_model: null}",
        r#"{"general_settings": {"completion_model": "db-model"}}"#,
        "general_settings: {completion_model: null}",
        &[(Section::GeneralSettings, "completion_model")]
    )]
    #[case::a_saved_coordination_redis_wins_over_the_file(
        "general_settings: {coordination_redis: {host: file}}",
        r#"{"general_settings": {"coordination_redis": {"host": "saved"}}}"#,
        "general_settings: {coordination_redis: {host: saved}}",
        &[]
    )]
    #[case::a_saved_coordination_redis_without_a_target_is_dropped(
        "general_settings: {coordination_redis: {host: file}}",
        r#"{"general_settings": {"coordination_redis": {"port": 6379, "host": null}}}"#,
        "general_settings: {coordination_redis: {host: file}}",
        &[]
    )]
    #[case::a_saved_coordination_redis_without_a_target_fills_nothing(
        "general_settings: {completion_model: file-model}",
        r#"{"general_settings": {"coordination_redis": {"port": 6379}}}"#,
        "general_settings: {completion_model: file-model}",
        &[]
    )]
    #[case::stored_null_counts_as_absent(
        "general_settings: {}",
        r#"{"general_settings": {"completion_model": null}}"#,
        "general_settings: {}",
        &[]
    )]
    #[case::stored_null_adds_no_section(
        "model_list: []",
        r#"{"router_settings": {"num_retries": null}}"#,
        "model_list: []",
        &[]
    )]
    #[case::general_settings_key_the_proxy_does_not_manage_is_dropped(
        "general_settings: {}",
        r#"{"general_settings": {"not_a_general_setting": 1}}"#,
        "general_settings: {}",
        &[]
    )]
    #[case::general_settings_key_from_the_ui_settings_table_is_dropped(
        "general_settings: {}",
        r#"{"general_settings": {"forward_client_headers_to_llm_api": true}}"#,
        "general_settings: {}",
        &[]
    )]
    #[case::ui_settings_value_fills_general_settings(
        "general_settings: {master_key: sk-file}",
        r#"{"ui_settings": {"forward_client_headers_to_llm_api": true}}"#,
        "general_settings: {master_key: sk-file, forward_client_headers_to_llm_api: true}",
        &[]
    )]
    #[case::ui_settings_saved_as_json_text_is_read(
        "general_settings: {}",
        r#"{"ui_settings": "{\"forward_client_headers_to_llm_api\": true}"}"#,
        "general_settings: {forward_client_headers_to_llm_api: true}",
        &[]
    )]
    #[case::ui_settings_value_wins_over_the_general_settings_row(
        "general_settings: {}",
        r#"{"general_settings": {"forward_client_headers_to_llm_api": false}, "ui_settings": {"forward_client_headers_to_llm_api": true}}"#,
        "general_settings: {forward_client_headers_to_llm_api: true}",
        &[]
    )]
    #[case::file_wins_over_ui_settings_and_shadows_it(
        "general_settings: {forward_client_headers_to_llm_api: false}",
        r#"{"ui_settings": {"forward_client_headers_to_llm_api": true}}"#,
        "general_settings: {forward_client_headers_to_llm_api: false}",
        &[(Section::GeneralSettings, "forward_client_headers_to_llm_api")]
    )]
    #[case::ui_settings_key_that_is_no_runtime_flag_is_dropped(
        "general_settings: {}",
        r#"{"ui_settings": {"enable_chat_ui": true, "master_key": "sk-ui"}}"#,
        "general_settings: {}",
        &[]
    )]
    #[case::ui_settings_null_counts_as_absent(
        "general_settings: {}",
        r#"{"ui_settings": {"forward_client_headers_to_llm_api": null}}"#,
        "general_settings: {}",
        &[]
    )]
    #[case::unreadable_ui_settings_text_is_no_settings(
        "general_settings: {}",
        r#"{"ui_settings": "{not json"}"#,
        "general_settings: {}",
        &[]
    )]
    #[case::ui_settings_that_are_not_an_object_are_no_settings(
        "model_list: []",
        r#"{"ui_settings": ["forward_client_headers_to_llm_api"]}"#,
        "model_list: []",
        &[]
    )]
    #[case::ui_settings_create_the_general_settings_section(
        "model_list: []",
        r#"{"ui_settings": {"disable_custom_api_keys": true}}"#,
        "{model_list: [], general_settings: {disable_custom_api_keys: true}}",
        &[]
    )]
    #[case::litellm_settings_key_a_row_cannot_change_is_dropped(
        "litellm_settings: {}",
        r#"{"litellm_settings": {"drop_params": true, "cache": true}}"#,
        "litellm_settings: {}",
        &[]
    )]
    #[case::litellm_settings_overridable_key_and_callbacks_are_applied(
        "litellm_settings: {}",
        r#"{"litellm_settings": {"turn_off_message_logging": true, "callbacks": ["langfuse"]}}"#,
        "litellm_settings: {turn_off_message_logging: true, callbacks: [langfuse]}",
        &[]
    )]
    #[case::shadow_is_reported_only_for_a_litellm_settings_key_a_row_can_change(
        "litellm_settings: {drop_params: false, turn_off_message_logging: false}",
        r#"{"litellm_settings": {"drop_params": true, "turn_off_message_logging": true}}"#,
        "litellm_settings: {drop_params: false, turn_off_message_logging: false}",
        &[(Section::LitellmSettings, "turn_off_message_logging")]
    )]
    #[case::pass_through_endpoints_are_stored_first_then_file_paths_not_stored(
        "general_settings: {pass_through_endpoints: [{path: /a, target: file}, {path: /b, target: file}]}",
        r#"{"general_settings": {"pass_through_endpoints": [{"path": "/b", "target": "db"}, {"path": "/c", "target": "db"}]}}"#,
        "general_settings: {pass_through_endpoints: [{path: /b, target: db}, {path: /c, target: db}, {path: /a, target: file}]}",
        &[]
    )]
    #[case::file_endpoint_without_path_is_dropped_beside_a_stored_one_without_path(
        "general_settings: {pass_through_endpoints: [{target: file}, other]}",
        r#"{"general_settings": {"pass_through_endpoints": [{"target": "db"}]}}"#,
        "general_settings: {pass_through_endpoints: [{target: db}, other]}",
        &[]
    )]
    #[case::stored_pass_through_endpoints_create_the_section(
        "model_list: []",
        r#"{"general_settings": {"pass_through_endpoints": [{"path": "/x"}]}}"#,
        "{model_list: [], general_settings: {pass_through_endpoints: [{path: /x}]}}",
        &[]
    )]
    #[case::file_null_pass_through_endpoints_without_stored_ones_is_dropped(
        "general_settings: {pass_through_endpoints: null, master_key: sk-file}",
        "{}",
        "general_settings: {master_key: sk-file}",
        &[]
    )]
    #[case::stored_pass_through_endpoints_that_are_not_a_list_count_as_none(
        "general_settings: {pass_through_endpoints: [{path: /a}]}",
        r#"{"general_settings": {"pass_through_endpoints": "nope"}}"#,
        "general_settings: {pass_through_endpoints: [{path: /a}]}",
        &[]
    )]
    #[case::stored_variables_are_added_upper_cased_and_the_mcp_stdio_flag_is_dropped(
        "environment_variables: {}",
        r#"{"environment_variables": {"lower_name": "v", "litellm_enable_mcp_stdio": "true", "LITELLM_ENABLE_MCP_STDIO": "true"}}"#,
        "environment_variables: {lower_name: v, LOWER_NAME: v}",
        &[]
    )]
    #[case::file_variable_wins_over_a_stored_one(
        "environment_variables: {SHARED: file}",
        r#"{"environment_variables": {"SHARED": "db", "REFERENCE": "os.environ/OTHER"}}"#,
        "environment_variables: {SHARED: file, REFERENCE: os.environ/OTHER}",
        &[(Section::EnvironmentVariables, "SHARED")]
    )]
    #[case::section_the_file_leaves_null_takes_the_stored_values(
        "router_settings: null",
        r#"{"router_settings": {"num_retries": 2}}"#,
        "router_settings: {num_retries: 2}",
        &[]
    )]
    #[case::section_the_file_leaves_null_stays_null_without_rows(
        "router_settings: null",
        "{}",
        "router_settings: null",
        &[]
    )]
    #[case::sections_without_rows_are_left_alone(
        "{model_list: [{model_name: m}], include: [other.yaml]}",
        r#"{"router_settings": {"num_retries": 2}}"#,
        "{model_list: [{model_name: m}], include: [other.yaml], router_settings: {num_retries: 2}}",
        &[]
    )]
    fn overlay_layers_stored_settings_under_the_file(
        #[case] file: &str,
        #[case] stored: &str,
        #[case] expected: &str,
        #[case] expected_shadowed: &[(Section, &str)],
    ) {
        let overlaid = overlay(yaml(file), &rows(stored));

        assert_eq!(overlaid.document, yaml(expected));
        assert_eq!(overlaid.shadowed, shadowed(expected_shadowed));
    }

    const HOST_ALLOWED: &[(&str, &str)] =
        &[("LITELLM_ALLOW_DB_HOST_RUNTIME_ENV_KEYS", " home , path ")];
    const AWS_ALLOWED: &[(&str, &str)] = &[("LITELLM_ALLOW_DB_AWS_ENDPOINT_OVERRIDES", " True ")];
    const BOTH_ALLOWED: &[(&str, &str)] = &[
        ("LITELLM_ALLOW_DB_HOST_RUNTIME_ENV_KEYS", "HOME"),
        ("LITELLM_ALLOW_DB_AWS_ENDPOINT_OVERRIDES", "true"),
    ];
    const AWS_NOT_TRUE: &[(&str, &str)] = &[("LITELLM_ALLOW_DB_AWS_ENDPOINT_OVERRIDES", "1")];

    #[rstest]
    #[case::other_names_are_taken(&[], "OPENAI_API_KEY", true)]
    #[case::no_proxy_is_taken(&[], "NO_PROXY", true)]
    #[case::lower_no_proxy_is_taken(&[], "no_proxy", true)]
    #[case::host_runtime_name_is_dropped(&[], "HOME", false)]
    #[case::lower_host_runtime_name_is_dropped(&[], "ld_preload", false)]
    #[case::ld_audit_is_dropped(&[], "LD_AUDIT", false)]
    #[case::aws_endpoint_is_dropped(&[], "AWS_BEDROCK_RUNTIME_ENDPOINT", false)]
    #[case::lower_aws_endpoint_is_dropped(&[], "aws_sts_endpoint", false)]
    #[case::aws_endpoint_url_is_dropped(&[], "AWS_ENDPOINT_URL", false)]
    #[case::aws_service_endpoint_url_is_dropped(&[], "AWS_ENDPOINT_URL_BEDROCK_RUNTIME", false)]
    #[case::lower_aws_service_endpoint_url_is_dropped(&[], "aws_endpoint_url_secrets_manager", false)]
    #[case::aws_metadata_endpoint_is_dropped(&[], "AWS_EC2_METADATA_SERVICE_ENDPOINT", false)]
    #[case::aws_credentials_uri_is_dropped(&[], "AWS_CONTAINER_CREDENTIALS_FULL_URI", false)]
    #[case::aws_cost_explorer_endpoint_is_dropped(&[], "AWS_COST_EXPLORER_ENDPOINT", false)]
    #[case::other_aws_names_are_taken(&[], "AWS_REGION_NAME", true)]
    #[case::mcp_stdio_flag_is_dropped(BOTH_ALLOWED, "litellm_enable_mcp_stdio", false)]
    #[case::host_runtime_control_is_dropped(
        BOTH_ALLOWED,
        "LITELLM_ALLOW_DB_HOST_RUNTIME_ENV_KEYS",
        false
    )]
    #[case::aws_control_is_dropped(BOTH_ALLOWED, "litellm_allow_db_aws_endpoint_overrides", false)]
    #[case::allowed_host_runtime_name_is_taken(HOST_ALLOWED, "home", true)]
    #[case::second_allowed_host_runtime_name_is_taken(HOST_ALLOWED, "PATH", true)]
    #[case::unlisted_host_runtime_name_stays_dropped(HOST_ALLOWED, "LD_PRELOAD", false)]
    #[case::host_runtime_control_leaves_aws_endpoints_dropped(
        HOST_ALLOWED,
        "AWS_ENDPOINT_URL_S3",
        false
    )]
    #[case::aws_control_takes_aws_endpoints(AWS_ALLOWED, "AWS_BEDROCK_RUNTIME_ENDPOINT", true)]
    #[case::aws_control_takes_aws_endpoint_urls(
        AWS_ALLOWED,
        "AWS_ENDPOINT_URL_BEDROCK_RUNTIME",
        true
    )]
    #[case::aws_control_leaves_host_runtime_names_dropped(AWS_ALLOWED, "HOME", false)]
    #[case::aws_control_other_than_true_leaves_aws_endpoints_dropped(
        AWS_NOT_TRUE,
        "AWS_ENDPOINT_URL",
        false
    )]
    #[case::both_controls_take_both(BOTH_ALLOWED, "HOME", true)]
    fn stored_environment_policy_takes_names(
        #[case] controls: &'static [(&'static str, &'static str)],
        #[case] name: &str,
        #[case] taken: bool,
    ) {
        assert_eq!(policy(controls).takes(name), taken);
    }

    #[rstest]
    #[case::default_policy_keeps_stored_endpoints_out_and_file_ones_in(
        &[],
        "environment_variables: {AWS_ENDPOINT_URL_S3: file}",
        "environment_variables: {AWS_ENDPOINT_URL_S3: file, NO_PROXY: internal, no_proxy: internal, OTHER: v}"
    )]
    #[case::aws_control_takes_stored_endpoints_and_the_file_still_wins(
        AWS_ALLOWED,
        "environment_variables: {AWS_ENDPOINT_URL_S3: file}",
        "environment_variables: {AWS_ENDPOINT_URL_S3: file, AWS_BEDROCK_RUNTIME_ENDPOINT: stored, aws_endpoint_url_bedrock_runtime: stored, AWS_ENDPOINT_URL_BEDROCK_RUNTIME: stored, NO_PROXY: internal, no_proxy: internal, OTHER: v}"
    )]
    #[case::host_runtime_control_takes_only_listed_names(
        HOST_ALLOWED,
        "environment_variables: {}",
        "environment_variables: {HOME: /stored, NO_PROXY: internal, no_proxy: internal, OTHER: v}"
    )]
    fn overlay_layers_only_the_stored_variables_the_policy_takes(
        #[case] controls: &'static [(&'static str, &'static str)],
        #[case] file: &str,
        #[case] expected: &str,
    ) {
        let rows = SettingsRows {
            environment_policy: policy(controls),
            ..rows(
                r#"{"environment_variables": {
                    "AWS_BEDROCK_RUNTIME_ENDPOINT": "stored",
                    "aws_endpoint_url_bedrock_runtime": "stored",
                    "AWS_ENDPOINT_URL_S3": "stored",
                    "HOME": "/stored",
                    "LD_PRELOAD": "stored",
                    "LITELLM_ALLOW_DB_AWS_ENDPOINT_OVERRIDES": "true",
                    "LITELLM_ALLOW_DB_HOST_RUNTIME_ENV_KEYS": "LD_PRELOAD",
                    "no_proxy": "internal",
                    "OTHER": "v"
                }}"#,
            )
        };

        let overlaid = overlay(yaml(file), &rows);

        assert_eq!(overlaid.document, yaml(expected));
    }

    #[rstest]
    #[case::object(r#"{"forward_client_headers_to_llm_api": true}"#)]
    #[case::json_text(r#""{\"forward_client_headers_to_llm_api\": true}""#)]
    fn ui_settings_column_reads_as_the_settings_object(#[case] column: &str) {
        let rows = SettingsRows {
            ui_settings: UiSettings::from_json(column),
            ..SettingsRows::default()
        };

        let overlaid = overlay(yaml("general_settings: {}"), &rows);

        assert_eq!(
            overlaid.document,
            yaml("general_settings: {forward_client_headers_to_llm_api: true}")
        );
    }

    #[derive(Deserialize)]
    struct Fixture {
        tables: Tables,
        cases: Vec<FixtureCase>,
    }

    #[derive(Deserialize)]
    struct Tables {
        managed_general_settings: Vec<String>,
        ui_settings: Vec<String>,
        stored_litellm_settings: Vec<String>,
    }

    #[derive(Deserialize)]
    struct FixtureCase {
        name: String,
        file: Value,
        rows: SettingsRows,
        merged: Value,
        shadowed: Vec<(String, String)>,
    }

    /// Written once by `scripts/generate_db_settings_fixtures.py` from the Python proxy.
    fn fixture() -> Fixture {
        serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/generated/db_settings.json"
        )))
        .expect("generated/db_settings.json parses")
    }

    #[rstest]
    #[case::managed_general_settings(keys::MANAGED_GENERAL_SETTINGS, |tables: Tables| tables.managed_general_settings)]
    #[case::ui_settings(keys::UI_SETTINGS, |tables: Tables| tables.ui_settings)]
    #[case::stored_litellm_settings(keys::STORED_LITELLM_SETTINGS, |tables: Tables| tables.stored_litellm_settings)]
    fn key_table_matches_python(#[case] table: &[&str], #[case] python: fn(Tables) -> Vec<String>) {
        assert_eq!(table, python(fixture().tables).as_slice());
    }

    #[rstest]
    #[case::general_settings_file_wins_and_db_fills("general_settings_file_wins_and_db_fills")]
    #[case::router_and_litellm_settings("router_and_litellm_settings")]
    #[case::pass_through_endpoints_union("pass_through_endpoints_union")]
    #[case::db_only_sections("db_only_sections")]
    #[case::environment_variables("environment_variables")]
    #[case::ui_settings_object("ui_settings_object")]
    #[case::ui_settings_json_text("ui_settings_json_text")]
    #[case::ui_settings_unreadable("ui_settings_unreadable")]
    #[case::ui_settings_not_an_object("ui_settings_not_an_object")]
    #[case::no_rows("no_rows")]
    fn overlay_matches_python(#[case] name: &str) {
        let case = fixture()
            .cases
            .into_iter()
            .find(|case| case.name == name)
            .expect("fixture has the case");

        let overlaid = overlay(case.file, &case.rows);

        assert_eq!(overlaid.document, case.merged);
        let shadowed: Vec<_> = overlaid
            .shadowed
            .iter()
            .map(|shadowed| {
                (
                    <&str>::from(shadowed.section).to_owned(),
                    shadowed.key.clone(),
                )
            })
            .collect();
        assert_eq!(shadowed, case.shadowed);
    }
}
