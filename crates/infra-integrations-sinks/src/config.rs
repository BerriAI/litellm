//! What a `generic_api` destination's configuration says, read once and refused when anything in
//! it is unknown: fields, preset, event kinds, header names, template variables and urls.

use std::collections::{BTreeMap, BTreeSet};
use std::str::FromStr;

use http::{HeaderName, HeaderValue};
use litellm_domain::integrations::{
    EventKind, IntegrationScope, Template, TemplateError, is_secret_name,
};
use litellm_ports::integration::ConfigError;
use litellm_util::secret::SecretValue;
use serde::Deserialize;
use serde_json::Value;
use url::Url;

use crate::presets::{self, Preset, PresetName};

const RESERVED_HEADERS: [&str; 12] = [
    "host",
    "content-length",
    "content-type",
    "content-encoding",
    "transfer-encoding",
    "connection",
    "keep-alive",
    "te",
    "trailer",
    "upgrade",
    "expect",
    "idempotency-key",
];

const RESERVED_PREFIXES: [&str; 2] = ["x-litellm-", "proxy-"];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LogFormat {
    JsonArray,
    Ndjson,
    Single,
}

impl LogFormat {
    pub fn as_str(self) -> &'static str {
        match self {
            LogFormat::JsonArray => "json_array",
            LogFormat::Ndjson => "ndjson",
            LogFormat::Single => "single",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SigningConfig {
    pub secret_ref: String,
    pub secret_next_ref: Option<String>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct SigningWire {
    secret_ref: String,
    secret_next_ref: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Wire {
    endpoint: Option<String>,
    #[serde(default)]
    headers: BTreeMap<String, String>,
    log_format: Option<LogFormat>,
    event_kinds: Option<Vec<String>>,
    signing: Option<SigningWire>,
    template: Option<String>,
}

#[derive(Debug, Clone)]
pub struct GenericApiConfig {
    pub endpoint: Url,
    pub log_format: LogFormat,
    /// `None` accepts every kind the driver consumes.
    pub event_kinds: Option<BTreeSet<EventKind>>,
    pub headers: Vec<(HeaderName, Template)>,
    pub signing: Option<SigningConfig>,
    pub template: Option<PresetName>,
}

fn invalid(path: &str) -> ConfigError {
    ConfigError::InvalidField {
        path: path.to_owned(),
    }
}

fn reserved(name: &HeaderName) -> bool {
    let name = name.as_str();
    RESERVED_HEADERS.contains(&name) || RESERVED_PREFIXES.iter().any(|p| name.starts_with(p))
}

/// A header a tenant may set: a valid name outside the framework's own set and a value that
/// only substitutes `{{secrets.NAME}}`.
pub(crate) fn header(name: &str, value: &str) -> Result<(HeaderName, Template), TemplateError> {
    let parsed = HeaderName::from_str(name)
        .ok()
        .filter(|parsed| !reserved(parsed))
        .ok_or(TemplateError::BadName)?;
    Ok((parsed, Template::parse(value)?))
}

pub const CONSUMED: [EventKind; 2] = [EventKind::Usage, EventKind::UsageFailed];

/// The kinds named, `None` when one is unknown or is not a kind this driver consumes.
pub(crate) fn kinds_of(names: &[String]) -> Option<BTreeSet<EventKind>> {
    names
        .iter()
        .map(|name| EventKind::from_str(name).ok())
        .map(|kind| kind.filter(|kind| CONSUMED.contains(kind)))
        .collect()
}

fn endpoint_of(text: &str, scope: &IntegrationScope) -> Result<Url, ConfigError> {
    let url = Url::parse(text).map_err(|_| invalid("endpoint"))?;
    let allowed = match url.scheme() {
        "https" => true,
        "http" => matches!(scope, IntegrationScope::Global),
        _ => false,
    };
    if allowed {
        Ok(url)
    } else {
        Err(ConfigError::UrlRefused)
    }
}

fn signing_of(wire: Option<SigningWire>) -> Result<Option<SigningConfig>, ConfigError> {
    let Some(wire) = wire else {
        return Ok(None);
    };
    if !is_secret_name(&wire.secret_ref) {
        return Err(invalid("signing.secret_ref"));
    }
    if wire
        .secret_next_ref
        .as_deref()
        .is_some_and(|next| !is_secret_name(next) || next == wire.secret_ref)
    {
        return Err(invalid("signing.secret_next_ref"));
    }
    Ok(Some(SigningConfig {
        secret_ref: wire.secret_ref,
        secret_next_ref: wire.secret_next_ref,
    }))
}

fn headers_of(
    explicit: &BTreeMap<String, String>,
    preset: Option<&Preset>,
) -> Result<Vec<(HeaderName, Template)>, ConfigError> {
    let mut headers: Vec<(HeaderName, Template)> = Vec::new();
    for (name, value) in explicit {
        let (parsed, template) =
            header(name, value).map_err(|_| invalid(&format!("headers.{name}")))?;
        if headers.iter().any(|(own, _)| *own == parsed) {
            return Err(invalid(&format!("headers.{name}")));
        }
        headers.push((parsed, template));
    }
    let inherited: Vec<(HeaderName, Template)> = preset
        .into_iter()
        .flat_map(Preset::headers)
        .filter(|(name, _)| !headers.iter().any(|(own, _)| own == name))
        .cloned()
        .collect();
    headers.extend(inherited);
    Ok(headers)
}

impl GenericApiConfig {
    /// `scope` decides whether a plain `http` endpoint is acceptable: only the platform's own
    /// (global) destinations may use it, every tenant destination needs `https`.
    pub fn parse(config: &Value, scope: &IntegrationScope) -> Result<Self, ConfigError> {
        let wire: Wire = serde_path_to_error::deserialize(config)
            .map_err(|error| invalid(&error.path().to_string()))?;
        let preset = wire
            .template
            .as_deref()
            .map(|name| presets::lookup(name).map_err(|_| invalid("template")))
            .transpose()?;
        let endpoint = wire
            .endpoint
            .as_deref()
            .or_else(|| preset.and_then(|preset| preset.endpoint()))
            .ok_or_else(|| invalid("endpoint"))?;
        let event_kinds = match (&wire.event_kinds, preset) {
            (Some(names), _) if names.is_empty() => return Err(invalid("event_kinds")),
            (Some(names), _) => Some(kinds_of(names).ok_or_else(|| invalid("event_kinds"))?),
            (None, Some(preset)) => preset.event_kinds().cloned(),
            (None, None) => None,
        };
        Ok(GenericApiConfig {
            endpoint: endpoint_of(endpoint, scope)?,
            log_format: wire
                .log_format
                .or_else(|| preset.and_then(|preset| preset.log_format()))
                .unwrap_or(LogFormat::JsonArray),
            event_kinds,
            headers: headers_of(&wire.headers, preset)?,
            signing: signing_of(wire.signing)?,
            template: preset.map(Preset::name),
        })
    }

    /// A kind the driver consumes that the configured filter, when there is one, lets through.
    pub fn accepts(&self, kind: EventKind) -> bool {
        CONSUMED.contains(&kind)
            && self
                .event_kinds
                .as_ref()
                .is_none_or(|accepted| accepted.contains(&kind))
    }

    /// The first secret the headers or the signing name that `secrets` does not hold.
    pub fn missing_secret(&self, secrets: &BTreeMap<String, SecretValue>) -> Option<String> {
        let signing = self
            .signing
            .iter()
            .flat_map(|signing| {
                std::iter::once(&signing.secret_ref).chain(&signing.secret_next_ref)
            })
            .map(String::as_str);
        self.headers
            .iter()
            .flat_map(|(_, template)| template.secret_names())
            .chain(signing)
            .find(|name| !secrets.contains_key(*name))
            .map(str::to_owned)
    }

    /// The tenant's headers with their secrets substituted. Values are marked sensitive so no
    /// `Debug` output shows them. `None` when a value is not a legal header value.
    pub fn rendered_headers(
        &self,
        secrets: &BTreeMap<String, SecretValue>,
    ) -> Result<Vec<(HeaderName, HeaderValue)>, RenderError> {
        self.headers
            .iter()
            .map(|(name, template)| {
                let text = template
                    .render(|key| secrets.get(key).map(SecretValue::expose))
                    .map_err(RenderError::MissingSecret)?;
                let mut value =
                    HeaderValue::from_str(&text).map_err(|_| RenderError::IllegalValue)?;
                value.set_sensitive(true);
                Ok((name.clone(), value))
            })
            .collect()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RenderError {
    MissingSecret(String),
    IllegalValue,
}
