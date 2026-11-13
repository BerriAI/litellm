//! What an `otel` destination's configuration says, read once and refused when anything in it
//! is unknown: fields, protocol, mapper, header names, template variables and urls.

use std::collections::BTreeMap;

use http::HeaderName;
use litellm_domain::integrations::{IntegrationScope, Template};
use litellm_infra_integrations_core::destination::{self, header};
use litellm_ports::integration::ConfigError;
use litellm_util::secret::SecretValue;
use serde::Deserialize;
use serde_json::Value;
use url::Url;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OtlpProtocol {
    HttpProtobuf,
    HttpJson,
}

impl OtlpProtocol {
    pub fn as_str(self) -> &'static str {
        match self {
            OtlpProtocol::HttpProtobuf => "http/protobuf",
            OtlpProtocol::HttpJson => "http/json",
        }
    }

    pub fn content_type(self) -> &'static str {
        match self {
            OtlpProtocol::HttpProtobuf => "application/x-protobuf",
            OtlpProtocol::HttpJson => "application/json",
        }
    }
}

/// The attribute namespace spans are written in (the old V2 mappers, plan Task 21b).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
pub enum Mapper {
    #[serde(rename = "genai")]
    GenAi,
    #[serde(rename = "openinference")]
    OpenInference,
    #[serde(rename = "langfuse")]
    Langfuse,
    #[serde(rename = "weave")]
    Weave,
    #[serde(rename = "langtrace")]
    Langtrace,
    #[serde(rename = "legacy")]
    Legacy,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Wire {
    endpoint: Option<String>,
    protocol: Option<String>,
    #[serde(default)]
    headers: BTreeMap<String, String>,
    mapper: Option<Mapper>,
    #[serde(default)]
    legacy_span_names: bool,
    #[serde(default)]
    metrics: bool,
}

#[derive(Debug, Clone)]
pub struct OtlpConfig {
    /// The url traces are posted to, used as written.
    pub endpoint: Url,
    pub protocol: OtlpProtocol,
    pub headers: Vec<(HeaderName, Template)>,
    pub mapper: Mapper,
    pub legacy_span_names: bool,
    /// Where usage metrics go: the trace url with its last path segment `traces` replaced by
    /// `metrics`, `None` when metrics are off.
    pub metrics_endpoint: Option<Url>,
}

fn metrics_url(traces: &Url) -> Option<Url> {
    let base = traces.path().strip_suffix("/traces")?;
    let mut url = traces.clone();
    url.set_path(&format!("{base}/metrics"));
    Some(url)
}

pub(super) fn invalid(path: &str) -> ConfigError {
    ConfigError::InvalidField {
        path: path.to_owned(),
    }
}

pub(super) fn protocol_of(text: Option<&str>) -> Result<OtlpProtocol, ConfigError> {
    match text {
        None | Some("http/protobuf") => Ok(OtlpProtocol::HttpProtobuf),
        Some("http/json") => Ok(OtlpProtocol::HttpJson),
        Some("grpc") => Err(ConfigError::UnsupportedTransport),
        Some(_) => Err(invalid("protocol")),
    }
}

pub(super) fn headers_of(
    explicit: &BTreeMap<String, String>,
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
    Ok(headers)
}

impl OtlpConfig {
    /// `scope` decides whether a plain `http` endpoint is acceptable: only the platform's own
    /// (global) destinations may use it, every tenant destination needs `https`. A `grpc`
    /// protocol is refused with [`ConfigError::UnsupportedTransport`].
    pub fn parse(config: &Value, scope: &IntegrationScope) -> Result<Self, ConfigError> {
        let wire: Wire = serde_path_to_error::deserialize(config)
            .map_err(|error| invalid(&error.path().to_string()))?;
        let protocol = protocol_of(wire.protocol.as_deref())?;
        let endpoint = wire
            .endpoint
            .as_deref()
            .ok_or_else(|| invalid("endpoint"))?;
        let endpoint = destination::endpoint(endpoint, scope)?;
        let metrics_endpoint = if wire.metrics {
            Some(metrics_url(&endpoint).ok_or_else(|| invalid("metrics"))?)
        } else {
            None
        };
        Ok(OtlpConfig {
            endpoint,
            protocol,
            headers: headers_of(&wire.headers)?,
            mapper: wire.mapper.unwrap_or(Mapper::GenAi),
            legacy_span_names: wire.legacy_span_names,
            metrics_endpoint,
        })
    }

    /// The first secret the headers name that `secrets` does not hold.
    pub fn missing_secret(&self, secrets: &BTreeMap<String, SecretValue>) -> Option<String> {
        self.headers
            .iter()
            .flat_map(|(_, template)| template.secret_names())
            .find(|name| !secrets.contains_key(*name))
            .map(str::to_owned)
    }
}
