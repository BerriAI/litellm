//! Search tools (design §8.23.9): the name and settings a tool may carry and the layered
//! allowlist that decides which tools a caller may use.

use std::collections::{BTreeMap, BTreeSet};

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

/// The most fallbacks one tool may list unless `[search] max_fallbacks` says otherwise.
pub const DEFAULT_MAX_FALLBACKS: usize = 3;
/// The largest `[search] max_fallbacks` the configuration accepts.
pub const MAX_FALLBACKS_LIMIT: usize = 10;

/// Why a tool's fallback list is refused (user ruling 2026-12-04): a fallback is another tool of
/// the same owner, named once, never the tool itself, the list is bounded and the fallbacks of all
/// the owner's tools form no cycle.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum FallbacksInvalid {
    #[error("a fallback name is not valid")]
    InvalidName,
    #[error("a tool cannot be its own fallback")]
    SelfReference,
    #[error("a fallback is listed twice")]
    Duplicate,
    #[error("more fallbacks are listed than the limit of {0}")]
    TooMany(usize),
    #[error("a fallback names no tool of the same owner")]
    Unknown,
    #[error("the fallbacks form a cycle")]
    Cycle,
}

/// The checks of a fallback list that need nothing but the list: valid names, not the tool itself,
/// each once, at most `max`. A list over the limit is refused, never shortened.
pub fn check_fallback_list(
    name: &str,
    fallbacks: &[String],
    max: usize,
) -> Result<(), FallbacksInvalid> {
    if fallbacks.len() > max {
        return Err(FallbacksInvalid::TooMany(max));
    }
    let mut seen = BTreeSet::new();
    for fallback in fallbacks {
        if !valid_name(fallback) {
            return Err(FallbacksInvalid::InvalidName);
        }
        if fallback == name {
            return Err(FallbacksInvalid::SelfReference);
        }
        if !seen.insert(fallback.as_str()) {
            return Err(FallbacksInvalid::Duplicate);
        }
    }
    Ok(())
}

/// The checks against the owner's other live tools (`others`: name to its fallbacks, the tool
/// itself left out): every fallback is one of them, and following fallbacks from the tool never
/// comes back to it.
pub fn check_fallback_graph(
    name: &str,
    fallbacks: &[String],
    others: &BTreeMap<String, Vec<String>>,
) -> Result<(), FallbacksInvalid> {
    if fallbacks
        .iter()
        .any(|fallback| !others.contains_key(fallback))
    {
        return Err(FallbacksInvalid::Unknown);
    }
    let mut stack: Vec<&str> = fallbacks.iter().map(String::as_str).collect();
    let mut visited = BTreeSet::new();
    while let Some(next) = stack.pop() {
        if next == name {
            return Err(FallbacksInvalid::Cycle);
        }
        if !visited.insert(next) {
            continue;
        }
        if let Some(further) = others.get(next) {
            stack.extend(further.iter().map(String::as_str));
        }
    }
    Ok(())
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
