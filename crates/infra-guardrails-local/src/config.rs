//! What every local driver does with its configuration.

use litellm_ports::guardrail::ResolvedGuardrail;
use litellm_ports::integration::ConfigError;
use serde::de::DeserializeOwned;

pub(crate) fn invalid(path: &str) -> ConfigError {
    ConfigError::InvalidField {
        path: path.to_owned(),
    }
}

/// The configuration of `cfg` as `T`; an unknown or mistyped key is refused and named by its
/// path, never by its value.
pub(crate) fn parse<T: DeserializeOwned>(cfg: &ResolvedGuardrail) -> Result<T, ConfigError> {
    serde_path_to_error::deserialize(&cfg.config)
        .map_err(|error| invalid(&error.path().to_string()))
}
