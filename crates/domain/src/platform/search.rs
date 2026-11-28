//! Search tools (design §8.23.9): the name and settings a tool may carry and the layered
//! allowlist that decides which tools a caller may use.

use std::collections::BTreeSet;

use serde_json::{Map, Value};
use url::Url;

pub const NAME_MAX: usize = 64;
pub const PARAMS_MAX_BYTES: usize = 16 * 1024;
pub const PARAMS_MAX_DEPTH: usize = 8;

const SECRET_MARKERS: [&str; 9] = [
    "key",
    "secret",
    "token",
    "password",
    "passwd",
    "authorization",
    "credential",
    "bearer",
    "cookie",
];

pub fn valid_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= NAME_MAX
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
}

pub fn valid_provider(provider: &str) -> bool {
    !provider.is_empty()
        && provider.len() <= NAME_MAX
        && provider
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || matches!(c, '_' | '-'))
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum ParamsInvalid {
    #[error("`{0}` looks like a secret, a credential belongs in `credential_id`")]
    SecretKey(String),
    #[error("`api_base` must be an https url without credentials, query or fragment")]
    ApiBase,
    #[error("the settings nest deeper than {PARAMS_MAX_DEPTH} levels")]
    TooDeep,
    #[error("the settings are larger than {PARAMS_MAX_BYTES} bytes")]
    TooLarge,
}

/// The settings of a tool are plain and non-sensitive: a key that names a secret is refused at any
/// depth, so a credential cannot be stored where the API would return it.
pub fn validate_params(params: &Map<String, Value>) -> Result<(), ParamsInvalid> {
    let size = serde_json::to_vec(params).map_or(usize::MAX, |bytes| bytes.len());
    if size > PARAMS_MAX_BYTES {
        return Err(ParamsInvalid::TooLarge);
    }
    check_keys(params, 1)?;
    match params.get("api_base") {
        None => Ok(()),
        Some(Value::String(text)) => check_api_base(text),
        Some(_) => Err(ParamsInvalid::ApiBase),
    }
}

fn check_keys(map: &Map<String, Value>, depth: usize) -> Result<(), ParamsInvalid> {
    if depth > PARAMS_MAX_DEPTH {
        return Err(ParamsInvalid::TooDeep);
    }
    for (key, value) in map {
        let lowered = key.to_ascii_lowercase();
        if SECRET_MARKERS.iter().any(|marker| lowered.contains(marker)) {
            return Err(ParamsInvalid::SecretKey(key.clone()));
        }
        check_value(value, depth + 1)?;
    }
    Ok(())
}

fn check_value(value: &Value, depth: usize) -> Result<(), ParamsInvalid> {
    match value {
        Value::Object(map) => check_keys(map, depth),
        Value::Array(items) => {
            if depth > PARAMS_MAX_DEPTH {
                return Err(ParamsInvalid::TooDeep);
            }
            items
                .iter()
                .try_for_each(|item| check_value(item, depth + 1))
        }
        _ => Ok(()),
    }
}

fn check_api_base(text: &str) -> Result<(), ParamsInvalid> {
    let url = Url::parse(text).map_err(|_| ParamsInvalid::ApiBase)?;
    let plain = url.scheme() == "https"
        && url.host_str().is_some()
        && url.username().is_empty()
        && url.password().is_none()
        && url.query().is_none()
        && url.fragment().is_none();
    if plain {
        Ok(())
    } else {
        Err(ParamsInvalid::ApiBase)
    }
}

/// The search tools a principal may use: one list per layer (key, project, team, user). A layer
/// that lists nothing does not restrict, unless the organization denies by default, and then it
/// allows nothing. A listed layer must contain the name, so the layers intersect.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SearchToolAllowance {
    layers: Vec<BTreeSet<String>>,
    deny_by_default: bool,
}

impl SearchToolAllowance {
    pub fn deny_all() -> SearchToolAllowance {
        SearchToolAllowance {
            layers: Vec::new(),
            deny_by_default: true,
        }
    }

    pub fn from_layers<I>(layers: I, deny_by_default: bool) -> SearchToolAllowance
    where
        I: IntoIterator<Item = Vec<String>>,
    {
        SearchToolAllowance {
            layers: layers
                .into_iter()
                .map(|names| names.into_iter().collect())
                .collect(),
            deny_by_default,
        }
    }

    pub fn permits(&self, name: &str) -> bool {
        if self.layers.is_empty() {
            return !self.deny_by_default;
        }
        self.layers.iter().all(|layer| {
            if layer.is_empty() {
                !self.deny_by_default
            } else {
                layer.contains(name)
            }
        })
    }
}
