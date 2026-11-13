//! The OTLP vendors that are destinations of the `otlp` driver (design §8.19.2 A, §8.19.7, plan
//! Task 22). A preset fixes what the vendor decides: the path its collector listens on, the
//! headers that authenticate, the attribute mapper and the vendor specific settings. What the
//! tenant writes is the base `endpoint`, the vendor settings and the secrets, and a secret
//! only ever reaches a header the preset names.

use std::collections::BTreeMap;
use std::str::FromStr;

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use http::{HeaderName, HeaderValue};
use litellm_domain::integrations::{IntegrationKind, IntegrationScope, Template};
use litellm_infra_integrations_core::DriverDeps;
use litellm_infra_integrations_core::destination::{self, RenderError, render_headers};
use litellm_ports::integration::ConfigError;
use litellm_util::secret::SecretValue;
use serde_json::{Map, Value};
use url::Url;

use super::OtlpDriver;
use super::config::{Mapper, OtlpProtocol, headers_of, invalid, protocol_of};

const MAX_SETTING_BYTES: usize = 256;
const OTLP_GRPC_PORT: u16 = 4317;

#[derive(Debug, Clone, Copy)]
enum Piece {
    Lit(&'static str),
    Secret(&'static str),
    Setting(&'static str),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Encoding {
    Plain,
    Basic,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Need {
    Always,
    Tenants,
    Optional,
}

#[derive(Debug)]
struct HeaderRule {
    name: &'static str,
    pieces: &'static [Piece],
    encoding: Encoding,
    need: Need,
}

#[derive(Debug)]
struct Setting {
    key: &'static str,
    required: bool,
}

/// The vendors whose collector only takes spans from a JWT minted from the tenant's api key.
#[derive(Debug)]
pub struct Exchange {
    pub secret: &'static str,
    setting: &'static str,
}

#[derive(Debug)]
pub struct Preset {
    pub kind: IntegrationKind,
    pub mapper: Mapper,
    path: &'static str,
    settings: &'static [Setting],
    headers: &'static [HeaderRule],
    cloud_host: Option<&'static str>,
    exchange: Option<Exchange>,
}

const fn rule(
    name: &'static str,
    pieces: &'static [Piece],
    encoding: Encoding,
    need: Need,
) -> HeaderRule {
    HeaderRule {
        name,
        pieces,
        encoding,
        need,
    }
}

const fn setting(key: &'static str, required: bool) -> Setting {
    Setting { key, required }
}

const BEARER_API_KEY: &[Piece] = &[Piece::Lit("Bearer "), Piece::Secret("api_key")];

static ARIZE_HEADERS: [HeaderRule; 2] = [
    rule(
        "space_id",
        &[Piece::Secret("space_id")],
        Encoding::Plain,
        Need::Always,
    ),
    rule(
        "api_key",
        &[Piece::Secret("api_key")],
        Encoding::Plain,
        Need::Always,
    ),
];

static PHOENIX_SETTINGS: [Setting; 1] = [setting("project_name", false)];
static PHOENIX_HEADERS: [HeaderRule; 2] = [
    rule(
        "authorization",
        BEARER_API_KEY,
        Encoding::Plain,
        Need::Optional,
    ),
    rule(
        "x-project-name",
        &[Piece::Setting("project_name")],
        Encoding::Plain,
        Need::Optional,
    ),
];

static LANGFUSE_HEADERS: [HeaderRule; 2] = [
    rule(
        "authorization",
        &[
            Piece::Secret("public_key"),
            Piece::Lit(":"),
            Piece::Secret("secret_key"),
        ],
        Encoding::Basic,
        Need::Always,
    ),
    rule(
        "x-langfuse-ingestion-version",
        &[Piece::Lit("4")],
        Encoding::Plain,
        Need::Always,
    ),
];

static LANGTRACE_HEADERS: [HeaderRule; 1] = [rule(
    "x-api-key",
    &[Piece::Secret("api_key")],
    Encoding::Plain,
    Need::Always,
)];

static LOGFIRE_HEADERS: [HeaderRule; 1] = [rule(
    "authorization",
    &[Piece::Secret("token")],
    Encoding::Plain,
    Need::Always,
)];

static WEAVE_SETTINGS: [Setting; 1] = [setting("project_id", true)];
static WEAVE_HEADERS: [HeaderRule; 2] = [
    rule(
        "authorization",
        &[Piece::Lit("api:"), Piece::Secret("api_key")],
        Encoding::Basic,
        Need::Always,
    ),
    rule(
        "project_id",
        &[Piece::Setting("project_id")],
        Encoding::Plain,
        Need::Always,
    ),
];

static LEVO_SETTINGS: [Setting; 2] = [setting("org_id", true), setting("workspace_id", true)];
static LEVO_HEADERS: [HeaderRule; 3] = [
    rule(
        "authorization",
        BEARER_API_KEY,
        Encoding::Plain,
        Need::Always,
    ),
    rule(
        "x-levo-organization-id",
        &[Piece::Setting("org_id")],
        Encoding::Plain,
        Need::Always,
    ),
    rule(
        "x-levo-workspace-id",
        &[Piece::Setting("workspace_id")],
        Encoding::Plain,
        Need::Always,
    ),
];

static SIGNOZ_HEADERS: [HeaderRule; 1] = [rule(
    "signoz-ingestion-key",
    &[Piece::Secret("ingestion_key")],
    Encoding::Plain,
    Need::Tenants,
)];

static AGENTOPS_SETTINGS: [Setting; 1] = [setting("auth_endpoint", true)];

static NEWRELIC_HEADERS: [HeaderRule; 1] = [rule(
    "api-key",
    &[Piece::Secret("license_key")],
    Encoding::Plain,
    Need::Always,
)];

static MLFLOW_SETTINGS: [Setting; 1] = [setting("experiment_id", true)];
static MLFLOW_HEADERS: [HeaderRule; 2] = [
    rule(
        "x-mlflow-experiment-id",
        &[Piece::Setting("experiment_id")],
        Encoding::Plain,
        Need::Always,
    ),
    rule(
        "authorization",
        &[
            Piece::Secret("username"),
            Piece::Lit(":"),
            Piece::Secret("password"),
        ],
        Encoding::Basic,
        Need::Optional,
    ),
];

static TRACELOOP_HEADERS: [HeaderRule; 1] = [rule(
    "authorization",
    BEARER_API_KEY,
    Encoding::Plain,
    Need::Always,
)];

const fn preset(
    kind: IntegrationKind,
    mapper: Mapper,
    path: &'static str,
    settings: &'static [Setting],
    headers: &'static [HeaderRule],
) -> Preset {
    Preset {
        kind,
        mapper,
        path,
        settings,
        headers,
        cloud_host: None,
        exchange: None,
    }
}

pub static ARIZE: Preset = preset(
    IntegrationKind::Arize,
    Mapper::OpenInference,
    "v1/traces",
    &[],
    &ARIZE_HEADERS,
);

pub static ARIZE_PHOENIX: Preset = Preset {
    cloud_host: Some("app.phoenix.arize.com"),
    ..preset(
        IntegrationKind::ArizePhoenix,
        Mapper::OpenInference,
        "v1/traces",
        &PHOENIX_SETTINGS,
        &PHOENIX_HEADERS,
    )
};

pub static LANGFUSE: Preset = preset(
    IntegrationKind::Langfuse,
    Mapper::Langfuse,
    "api/public/otel/v1/traces",
    &[],
    &LANGFUSE_HEADERS,
);

pub static LANGFUSE_OTEL: Preset = preset(
    IntegrationKind::LangfuseOtel,
    Mapper::Langfuse,
    "api/public/otel/v1/traces",
    &[],
    &LANGFUSE_HEADERS,
);

pub static LANGTRACE: Preset = preset(
    IntegrationKind::Langtrace,
    Mapper::Langtrace,
    "api/trace",
    &[],
    &LANGTRACE_HEADERS,
);

pub static LOGFIRE: Preset = preset(
    IntegrationKind::Logfire,
    Mapper::GenAi,
    "v1/traces",
    &[],
    &LOGFIRE_HEADERS,
);

pub static WEAVE_OTEL: Preset = preset(
    IntegrationKind::WeaveOtel,
    Mapper::Weave,
    "otel/v1/traces",
    &WEAVE_SETTINGS,
    &WEAVE_HEADERS,
);

pub static LEVO: Preset = preset(
    IntegrationKind::Levo,
    Mapper::GenAi,
    "",
    &LEVO_SETTINGS,
    &LEVO_HEADERS,
);

pub static SIGNOZ: Preset = preset(
    IntegrationKind::Signoz,
    Mapper::GenAi,
    "v1/traces",
    &[],
    &SIGNOZ_HEADERS,
);

pub static AGENTOPS: Preset = Preset {
    exchange: Some(Exchange {
        secret: "api_key",
        setting: "auth_endpoint",
    }),
    ..preset(
        IntegrationKind::Agentops,
        Mapper::GenAi,
        "v1/traces",
        &AGENTOPS_SETTINGS,
        &[],
    )
};

pub static NEWRELIC: Preset = preset(
    IntegrationKind::Newrelic,
    Mapper::GenAi,
    "v1/traces",
    &[],
    &NEWRELIC_HEADERS,
);

pub static MLFLOW: Preset = preset(
    IntegrationKind::Mlflow,
    Mapper::GenAi,
    "v1/traces",
    &MLFLOW_SETTINGS,
    &MLFLOW_HEADERS,
);

pub static TRACELOOP: Preset = preset(
    IntegrationKind::Traceloop,
    Mapper::GenAi,
    "v1/traces",
    &[],
    &TRACELOOP_HEADERS,
);

pub static ALL: [&Preset; 13] = [
    &ARIZE,
    &ARIZE_PHOENIX,
    &LANGFUSE,
    &LANGFUSE_OTEL,
    &LANGTRACE,
    &LOGFIRE,
    &WEAVE_OTEL,
    &LEVO,
    &SIGNOZ,
    &AGENTOPS,
    &NEWRELIC,
    &MLFLOW,
    &TRACELOOP,
];

macro_rules! preset_drivers {
    ($($driver:ident => $preset:ident),+ $(,)?) => {
        $(
            pub struct $driver;

            impl $driver {
                #[expect(
                    clippy::new_ret_no_self,
                    reason = "the generated registry builds every driver with `<Type>::new(deps)`"
                )]
                pub fn new(_deps: &DriverDeps) -> OtlpDriver {
                    OtlpDriver::preset(&$preset)
                }
            }
        )+
    };
}

preset_drivers! {
    Arize => ARIZE,
    ArizePhoenix => ARIZE_PHOENIX,
    Langfuse => LANGFUSE,
    LangfuseOtel => LANGFUSE_OTEL,
    Langtrace => LANGTRACE,
    Logfire => LOGFIRE,
    WeaveOtel => WEAVE_OTEL,
    Levo => LEVO,
    Signoz => SIGNOZ,
    Agentops => AGENTOPS,
    Newrelic => NEWRELIC,
    Mlflow => MLFLOW,
    Traceloop => TRACELOOP,
}

impl Preset {
    pub fn of(kind: IntegrationKind) -> Option<&'static Preset> {
        ALL.iter().copied().find(|preset| preset.kind == kind)
    }

    pub fn exchange(&self) -> Option<&Exchange> {
        self.exchange.as_ref()
    }

    /// The secrets the preset reads, in the order its headers use them.
    pub fn secret_names(&self) -> Vec<&'static str> {
        let from_headers = self
            .headers
            .iter()
            .flat_map(|rule| rule.pieces)
            .filter_map(|piece| match piece {
                Piece::Secret(name) => Some(*name),
                Piece::Lit(_) | Piece::Setting(_) => None,
            });
        let mut names: Vec<&'static str> = from_headers.collect();
        names.extend(self.exchange.as_ref().map(|exchange| exchange.secret));
        names.dedup();
        names
    }

    /// The configuration keys the preset accepts besides `endpoint`, `protocol` and `headers`.
    pub fn setting_keys(&self) -> Vec<&'static str> {
        self.settings.iter().map(|setting| setting.key).collect()
    }

    fn accepts(&self, key: &str) -> bool {
        matches!(key, "endpoint" | "protocol" | "headers")
            || self.settings.iter().any(|setting| setting.key == key)
    }

    fn owns_header(&self, name: &HeaderName) -> bool {
        self.headers.iter().any(|rule| rule.name == name.as_str())
            || (self.exchange.is_some() && name.as_str() == "authorization")
    }
}

/// What a preset destination's configuration says: the url spans are posted to, the protocol,
/// the vendor settings and the tenant's own extra headers.
#[derive(Debug, Clone)]
pub struct PresetConfig {
    preset: &'static Preset,
    pub endpoint: Url,
    pub protocol: OtlpProtocol,
    settings: BTreeMap<&'static str, String>,
    tenant_headers: Vec<(HeaderName, Template)>,
    global: bool,
    strict: bool,
    auth_endpoint: Option<Url>,
}

fn text_of<'a>(map: &'a Map<String, Value>, key: &str) -> Result<Option<&'a str>, ConfigError> {
    match map.get(key) {
        None => Ok(None),
        Some(Value::String(text)) => Ok(Some(text.as_str())),
        Some(_) => Err(invalid(key)),
    }
}

fn speaks_grpc(url: &Url) -> bool {
    matches!(url.scheme(), "grpc" | "grpcs")
        || (url.port() == Some(OTLP_GRPC_PORT) && !url.path().contains("/v1/traces"))
}

fn plain_setting(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= MAX_SETTING_BYTES
        && HeaderValue::from_str(value).is_ok()
        && value.trim() == value
}

fn headers_in(map: &Map<String, Value>) -> Result<BTreeMap<String, String>, ConfigError> {
    let Some(value) = map.get("headers") else {
        return Ok(BTreeMap::new());
    };
    serde_path_to_error::deserialize(value).map_err(|error| {
        let path = error.path().to_string();
        if path == "." {
            invalid("headers")
        } else {
            invalid(&format!("headers.{path}"))
        }
    })
}

/// `url` with `suffix` as the end of its path: nothing is added when the path already ends with
/// it, and only the missing trailing segments are added when it ends with the first ones.
fn with_traces_path(mut url: Url, suffix: &str) -> Url {
    if suffix.is_empty() {
        return url;
    }
    let wanted: Vec<&str> = suffix.split('/').filter(|part| !part.is_empty()).collect();
    let mut have: Vec<String> = url
        .path()
        .split('/')
        .filter(|part| !part.is_empty())
        .map(str::to_owned)
        .collect();
    let shared = (0..=wanted.len().min(have.len()))
        .rev()
        .find(|count| {
            let tail = have.len() - count;
            have.get(tail..)
                .zip(wanted.get(..*count))
                .is_some_and(|(have, wanted)| have.iter().eq(wanted.iter()))
        })
        .unwrap_or(0);
    have.extend(wanted.iter().skip(shared).map(|part| (*part).to_owned()));
    url.set_path(&format!("/{}", have.join("/")));
    url
}

fn settings_of(
    preset: &'static Preset,
    map: &Map<String, Value>,
) -> Result<BTreeMap<&'static str, String>, ConfigError> {
    let mut settings = BTreeMap::new();
    for wanted in preset.settings {
        match text_of(map, wanted.key)? {
            Some(value) if plain_setting(value) => {
                settings.insert(wanted.key, value.to_owned());
            }
            Some(_) => return Err(invalid(wanted.key)),
            None if wanted.required => return Err(invalid(wanted.key)),
            None => {}
        }
    }
    Ok(settings)
}

fn auth_endpoint_of(
    exchange: &Exchange,
    settings: &BTreeMap<&'static str, String>,
    endpoint: &Url,
    scope: &IntegrationScope,
) -> Result<Url, ConfigError> {
    let text = settings
        .get(exchange.setting)
        .ok_or_else(|| invalid(exchange.setting))?;
    let url = destination::endpoint(text, scope).map_err(|error| match error {
        ConfigError::InvalidField { .. } => invalid(exchange.setting),
        other => other,
    })?;
    if url.origin() == endpoint.origin() {
        Ok(url)
    } else {
        Err(ConfigError::UrlRefused)
    }
}

impl PresetConfig {
    /// A `grpc` protocol, a `grpc://` endpoint or the OTLP gRPC port are refused with
    /// [`ConfigError::UnsupportedTransport`]. A token exchange endpoint must share the origin
    /// of `endpoint`, so the credential only travels where `endpoint` was approved.
    pub fn parse(
        preset: &'static Preset,
        config: &Value,
        scope: &IntegrationScope,
    ) -> Result<Self, ConfigError> {
        let map = config.as_object().ok_or_else(|| invalid(""))?;
        if let Some(key) = map.keys().find(|key| !preset.accepts(key)) {
            return Err(invalid(key));
        }
        let protocol = protocol_of(text_of(map, "protocol")?)?;
        let text = text_of(map, "endpoint")?.ok_or_else(|| invalid("endpoint"))?;
        let given = Url::parse(text).map_err(|_| invalid("endpoint"))?;
        if speaks_grpc(&given) {
            return Err(ConfigError::UnsupportedTransport);
        }
        let endpoint = destination::endpoint(text, scope)?;
        let settings = settings_of(preset, map)?;
        let explicit = headers_in(map)?;
        let tenant_headers = headers_of(&explicit)?;
        if let Some(name) = explicit.keys().find(|name| {
            HeaderName::from_str(name)
                .ok()
                .is_some_and(|parsed| preset.owns_header(&parsed))
        }) {
            return Err(invalid(&format!("headers.{name}")));
        }
        let auth_endpoint = preset
            .exchange
            .as_ref()
            .map(|exchange| auth_endpoint_of(exchange, &settings, &endpoint, scope))
            .transpose()?;
        let cloud = preset
            .cloud_host
            .is_some_and(|host| endpoint.host_str() == Some(host));
        Ok(PresetConfig {
            preset,
            endpoint: if cloud {
                endpoint
            } else {
                with_traces_path(endpoint, preset.path)
            },
            protocol,
            settings,
            tenant_headers,
            global: matches!(scope, IntegrationScope::Global),
            strict: cloud,
            auth_endpoint,
        })
    }

    pub fn preset(&self) -> &'static Preset {
        self.preset
    }

    /// The token exchange endpoint and the name of the secret it takes, for the vendors that
    /// mint a JWT from the api key.
    pub fn exchange(&self) -> Option<(&Url, &'static str)> {
        self.preset
            .exchange
            .as_ref()
            .zip(self.auth_endpoint.as_ref())
            .map(|(exchange, url)| (url, exchange.secret))
    }

    fn render_rule(
        &self,
        rule: &HeaderRule,
        secrets: &BTreeMap<String, SecretValue>,
    ) -> Result<Option<(HeaderName, HeaderValue)>, RenderError> {
        let required = match rule.need {
            Need::Always => true,
            Need::Tenants => !self.global,
            Need::Optional => self.strict,
        };
        let mut text = String::new();
        let mut absent: Option<&str> = None;
        let mut present = false;
        for piece in rule.pieces {
            match piece {
                Piece::Lit(literal) => text.push_str(literal),
                Piece::Secret(name) => match secrets.get(*name) {
                    Some(value) => {
                        present = true;
                        text.push_str(value.expose());
                    }
                    None => {
                        absent.get_or_insert(*name);
                    }
                },
                Piece::Setting(key) => match self.settings.get(key) {
                    Some(value) => text.push_str(value),
                    None => return Ok(None),
                },
            }
        }
        if let Some(name) = absent {
            return if required || present {
                Err(RenderError::MissingSecret(name.to_owned()))
            } else {
                Ok(None)
            };
        }
        let text = match rule.encoding {
            Encoding::Plain => text,
            Encoding::Basic => format!("Basic {}", STANDARD.encode(text)),
        };
        let name = HeaderName::from_str(rule.name).map_err(|_| RenderError::IllegalValue)?;
        let mut value = HeaderValue::from_str(&text).map_err(|_| RenderError::IllegalValue)?;
        value.set_sensitive(true);
        Ok(Some((name, value)))
    }

    /// The preset's headers with their secrets in, then the tenant's extra headers. A header
    /// whose secrets are all absent is left out when it is optional, one with only some of its
    /// secrets is an error.
    pub fn headers(
        &self,
        secrets: &BTreeMap<String, SecretValue>,
    ) -> Result<Vec<(HeaderName, HeaderValue)>, RenderError> {
        let mut headers = Vec::new();
        for rule in self.preset.headers {
            headers.extend(self.render_rule(rule, secrets)?);
        }
        headers.extend(render_headers(&self.tenant_headers, secrets)?);
        Ok(headers)
    }
}
