//! What every vendor driver does with its configuration: the keys the framework itself reads
//! are set aside, the rest must match the driver's own typed form exactly.

use litellm_domain::guardrails::input::FRAMEWORK_PARAMS;
use litellm_ports::guardrail::ResolvedGuardrail;
use litellm_ports::integration::ConfigError;
use serde::de::DeserializeOwned;
use serde_json::Value;

pub fn invalid(path: &str) -> ConfigError {
    ConfigError::InvalidField {
        path: path.to_owned(),
    }
}

/// The configuration of `cfg` as `T`; an unknown or mistyped key is refused and named by its
/// path, never by its value.
pub fn parse<T: DeserializeOwned>(cfg: &ResolvedGuardrail) -> Result<T, ConfigError> {
    let own = match &cfg.config {
        Value::Object(map) => Value::Object(
            map.iter()
                .filter(|(key, _)| !FRAMEWORK_PARAMS.contains(&key.as_str()))
                .map(|(key, value)| (key.clone(), value.clone()))
                .collect(),
        ),
        other => other.clone(),
    };
    serde_path_to_error::deserialize(own).map_err(|error| invalid(&error.path().to_string()))
}

/// The most characters a local driver judges when its instance sets no `max_input_chars`; they
/// scan in time that grows with the text, so an unbounded text is a request to spend it all.
pub const LOCAL_MAX_INPUT_CHARS: usize = 4_000_000;
