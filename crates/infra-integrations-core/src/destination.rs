//! What every driver that posts to a tenant-named url shares: the headers a tenant may set (a
//! valid name outside the framework's own set, a value that only substitutes `{{secrets.NAME}}`)
//! and the scheme rule for the destination url.

use std::collections::BTreeMap;
use std::str::FromStr;

use http::{HeaderName, HeaderValue};
use litellm_domain::integrations::{DeliveryError, IntegrationScope, Template, TemplateError};
use litellm_ports::integration::ConfigError;
use litellm_util::secret::SecretValue;
use url::Url;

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

fn reserved(name: &HeaderName) -> bool {
    let name = name.as_str();
    RESERVED_HEADERS.contains(&name) || RESERVED_PREFIXES.iter().any(|p| name.starts_with(p))
}

/// A header a tenant may set: a valid name outside the framework's own set and a value that
/// only substitutes `{{secrets.NAME}}`.
pub fn header(name: &str, value: &str) -> Result<(HeaderName, Template), TemplateError> {
    let parsed = HeaderName::from_str(name)
        .ok()
        .filter(|parsed| !reserved(parsed))
        .ok_or(TemplateError::BadName)?;
    Ok((parsed, Template::parse(value)?))
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RenderError {
    MissingSecret(String),
    IllegalValue,
}

/// The headers with their secrets substituted. Values are marked sensitive so no `Debug` output
/// shows them.
pub fn render_headers(
    headers: &[(HeaderName, Template)],
    secrets: &BTreeMap<String, SecretValue>,
) -> Result<Vec<(HeaderName, HeaderValue)>, RenderError> {
    headers
        .iter()
        .map(|(name, template)| {
            let text = template
                .render(|key| secrets.get(key).map(SecretValue::expose))
                .map_err(RenderError::MissingSecret)?;
            let mut value = HeaderValue::from_str(&text).map_err(|_| RenderError::IllegalValue)?;
            value.set_sensitive(true);
            Ok((name.clone(), value))
        })
        .collect()
}

/// The destination url: `https` for every scope, plain `http` only for the platform's own
/// (global) destinations, any other scheme refused.
pub fn endpoint(text: &str, scope: &IntegrationScope) -> Result<Url, ConfigError> {
    let url = Url::parse(text).map_err(|_| ConfigError::InvalidField {
        path: "endpoint".to_owned(),
    })?;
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

fn permanent(reason: &'static str) -> DeliveryError {
    DeliveryError::PermanentBatch { reason }
}

/// A stored configuration the driver no longer accepts, as a fixed reason.
pub fn config_failure(error: &ConfigError) -> DeliveryError {
    match error {
        ConfigError::UrlRefused => permanent("endpoint_refused"),
        ConfigError::MissingSecret { .. } => permanent("missing_secret"),
        ConfigError::InvalidField { .. } | ConfigError::UnsupportedTransport => {
            permanent("config_invalid")
        }
    }
}

pub fn render_failure(error: &RenderError) -> DeliveryError {
    match error {
        RenderError::MissingSecret(_) => permanent("missing_secret"),
        RenderError::IllegalValue => permanent("header_value_invalid"),
    }
}
