//! The seed file format (design §8.12): a TOML file of `[[credentials]]`, `[[model_groups]]` and
//! `[[deployments]]`. The server imports it at startup and `litellm models import` sends the same
//! file through the management API, so both read it with this one parser: the same keys, the same
//! refusal of unknown keys, the same errors.
//!
//! A deployment's `endpoint` is generic: the server reads it as its typed endpoint, the CLI keeps
//! it as the TOML value it forwards.
//!
//! Credential payloads are secrets. They are never part of an error or of `Debug` output.

use std::fmt;

use serde::Deserialize;
use serde::de::DeserializeOwned;

use crate::error::value_free_de_message;

/// A parsed seed file. The `bound` replaces the `E: Default` that serde would infer from the
/// `#[serde(default)]` on `deployments`: only the vector defaults, never an endpoint.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields, bound(deserialize = "E: Deserialize<'de>"))]
pub struct SeedDocument<E = toml::Value> {
    #[serde(default)]
    pub credentials: Vec<SeedCredential>,
    #[serde(default)]
    pub model_groups: Vec<SeedModelGroup>,
    #[serde(default)]
    pub deployments: Vec<SeedDeployment<E>>,
}

/// A `[[credentials]]` entry. `kind` and `payload` are kept untyped until they are validated: a
/// TOML type error quotes the offending value, and a secret pasted into either key must not
/// surface. `Debug` omits both.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SeedCredential {
    pub name: String,
    pub kind: String,
    pub payload: toml::Value,
}

impl fmt::Debug for SeedCredential {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("SeedCredential")
            .field("name", &self.name)
            .finish_non_exhaustive()
    }
}

/// A `[[model_groups]]` entry.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SeedModelGroup {
    pub name: String,
}

/// A `[[deployments]]` entry of an exact model group; `credential` refers to a seed credential
/// by name.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SeedDeployment<E = toml::Value> {
    pub model_group: String,
    pub provider: String,
    pub endpoint: E,
    pub upstream_model: String,
    #[serde(default)]
    pub credential: Option<String>,
    #[serde(default = "enabled_by_default")]
    pub enabled: bool,
    /// How a failed video job of the deployment is billed, `charged` or `free`: a video deployment
    /// must declare it (user ruling 76). Kept as text here; the server checks the value.
    #[serde(default)]
    pub failed_job_billing: Option<String>,
}

fn enabled_by_default() -> bool {
    true
}

/// A seed file that is not valid TOML, or has a key or type the format does not allow outside
/// credential `kind` and `payload`. It locates the fault by line and never quotes the file nor a
/// value a type error would name.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error("{message} (line {line})")]
pub struct SeedSyntaxError {
    pub message: String,
    pub line: usize,
}

/// Parses `text`.
pub fn parse_seed<E: DeserializeOwned>(text: &str) -> Result<SeedDocument<E>, SeedSyntaxError> {
    toml::from_str(text).map_err(|error| SeedSyntaxError {
        message: value_free_de_message(error.message()),
        line: error
            .span()
            .and_then(|span| text.get(..span.start))
            .map_or(0, |head| head.matches('\n').count())
            .saturating_add(1),
    })
}
