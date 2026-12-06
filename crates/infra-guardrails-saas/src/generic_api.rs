//! `generic_guardrail_api` (§8.20.9): the webhook protocol every driver of this crate speaks.
//!
//! One check posts the request to `{api_base}{path}` and reads `{action, blocked_reason, texts}`
//! back. What leaves the gateway is bounded by the instance's data categories, the body is signed
//! when the instance has an HMAC secret, header values leave only on an allowlist, and an answer
//! can rewrite the texts that were sent and nothing else.

use std::collections::{BTreeMap, BTreeSet};
use std::marker::PhantomData;

use futures_util::future::BoxFuture;
use http::header::{HeaderName, HeaderValue};
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::driver_kind::DriverKind;
use litellm_domain::guardrails::failure::DriverFailure;
use litellm_domain::guardrails::input::{
    Direction, GuardrailInput, McpPayload, RequestFacts, Role, ToolCall, ToolDef,
    is_credential_name,
};
use litellm_domain::guardrails::verdict::Verdict;
use litellm_domain::integrations::consent::{DataCategory, declared_categories};
use litellm_infra_guardrails_core::config::{invalid, parse};
use litellm_infra_guardrails_core::envelope;
use litellm_infra_guardrails_core::vendor_http::{Signing, VendorCall, secret_header_value};
use litellm_ports::guardrail::{
    Capabilities, DriverMetering, GuardrailCx, GuardrailDriver, ModeSet, ResolvedGuardrail,
    Unmetered,
};
use litellm_ports::integration::ConfigError;
use serde::Deserialize;
use serde_json::{Map, Value, json};
use url::Url;
use uuid::Uuid;

pub const WEBHOOK_MODES: [Mode; 6] = [
    Mode::PreCall,
    Mode::PostCall,
    Mode::DuringCall,
    Mode::PreMcpCall,
    Mode::DuringMcpCall,
    Mode::PostMcpCall,
];

const SCHEMA_VERSION: u8 = 1;
const HMAC_SECRET: &str = "hmac_secret";
const HMAC_SECRET_NEXT: &str = "hmac_secret_next";
const API_KEY_HEADER: &str = "x-api-key";
const PRESENT: &str = "[present]";
const ECHOED_KEYS: [&str; 4] = ["images", "tools", "tool_calls", "structured_messages"];
const FLAVOR_KEYS: [&str; 3] = ["firewall_id", "tenant_id", "app_id"];
const RAW_HEADERS: [&str; 7] = [
    "host",
    "accept-encoding",
    "connection",
    "accept",
    "content-type",
    "user-agent",
    "content-length",
];
const RAW_HEADER_PREFIXES: [&str; 2] = ["x-stainless-", "x-litellm-"];
const IDENTITY_WORDS: [&str; 8] = [
    "user", "customer", "team", "org", "email", "tenant", "account", "member",
];
const MIN_PATTERN_PREFIX: usize = 4;
const OWNED_STATIC_HEADERS: [&str; 8] = [
    "authorization",
    "proxy-authorization",
    "cookie",
    "x-api-key",
    "x-litellm-signature",
    "content-type",
    "content-length",
    "host",
];

/// What sets one webhook driver apart: its own config key and where its value goes.
pub enum Specific {
    None,
    /// The config value `key` goes to `additional_provider_specific_params.<param>`.
    BodyParam {
        key: &'static str,
        param: &'static str,
        required: bool,
    },
    /// The config value `key`, a UUID, goes out as the request header `header`.
    TenantHeader {
        key: &'static str,
        header: &'static str,
    },
}

pub struct Flavor {
    pub name: &'static str,
    pub modes: &'static [Mode],
    pub path: &'static str,
    /// The secret that carries the vendor key, sent as `x-api-key`.
    pub key_secret: &'static str,
    pub key_required: bool,
    pub specific: Specific,
    /// Header names whose values leave in `request_headers`, besides the instance's own list.
    pub forwarded: &'static [&'static str],
}

pub trait FlavorSpec: Send + Sync + 'static {
    const FLAVOR: Flavor;
}

#[derive(Debug, Clone, Copy, Default)]
pub struct GenericGuardrailApi;

impl FlavorSpec for GenericGuardrailApi {
    const FLAVOR: Flavor = Flavor {
        name: "generic_guardrail_api",
        modes: &WEBHOOK_MODES,
        path: "/beta/litellm_basic_guardrail_api",
        key_secret: "api_key",
        key_required: false,
        specific: Specific::None,
        forwarded: &[],
    };
}

pub type GenericGuardrailApiDriver = Webhook<GenericGuardrailApi>;

#[derive(Debug, Default)]
pub struct Webhook<F: FlavorSpec>(PhantomData<F>);

impl<F: FlavorSpec> Webhook<F> {
    pub fn new() -> Webhook<F> {
        Webhook(PhantomData)
    }
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    api_base: Option<String>,
    #[serde(default)]
    headers: BTreeMap<String, String>,
    #[serde(default)]
    forwarded_headers: Vec<String>,
    #[serde(default)]
    additional_provider_specific_params: Map<String, Value>,
    #[serde(default)]
    allow_insecure_http: bool,
    firewall_id: Option<String>,
    tenant_id: Option<String>,
    app_id: Option<String>,
}

impl Config {
    fn flavor_value(&self, key: &str) -> Option<&str> {
        match key {
            "firewall_id" => self.firewall_id.as_deref(),
            "tenant_id" => self.tenant_id.as_deref(),
            "app_id" => self.app_id.as_deref(),
            _ => None,
        }
    }
}

struct Settings {
    base: Url,
    headers: Vec<(HeaderName, HeaderValue)>,
    forwarded: Vec<String>,
    params: Map<String, Value>,
    categories: BTreeSet<DataCategory>,
}

fn base_url(config: &Config, name: &str) -> Result<Url, ConfigError> {
    let default = DriverKind::from_name(name).and_then(DriverKind::default_api_base);
    let raw = config
        .api_base
        .as_deref()
        .or(default)
        .ok_or_else(|| invalid("api_base"))?;
    let url = Url::parse(raw).map_err(|_| invalid("api_base"))?;
    let scheme_ok = match url.scheme() {
        "https" => true,
        "http" => config.allow_insecure_http,
        _ => false,
    };
    let clean = url.host_str().is_some()
        && url.username().is_empty()
        && url.password().is_none()
        && url.query().is_none()
        && url.fragment().is_none();
    if scheme_ok && clean {
        Ok(url)
    } else {
        Err(invalid("api_base"))
    }
}

fn static_headers(
    config: &Config,
    flavor: &Flavor,
) -> Result<Vec<(HeaderName, HeaderValue)>, ConfigError> {
    let mut headers = config
        .headers
        .iter()
        .map(|(name, value)| {
            let name = HeaderName::try_from(name.as_str()).map_err(|_| invalid("headers"))?;
            if OWNED_STATIC_HEADERS.contains(&name.as_str()) {
                return Err(invalid("headers"));
            }
            let value = HeaderValue::from_str(value).map_err(|_| invalid("headers"))?;
            Ok((name, value))
        })
        .collect::<Result<Vec<_>, ConfigError>>()?;
    if let Specific::TenantHeader { key, header } = &flavor.specific {
        let tenant = config.flavor_value(key).ok_or_else(|| invalid(key))?;
        Uuid::parse_str(tenant).map_err(|_| invalid(key))?;
        headers.push((
            HeaderName::from_static(header),
            HeaderValue::from_str(tenant).map_err(|_| invalid(key))?,
        ));
    }
    Ok(headers)
}

fn flavor_params(config: &Config, flavor: &Flavor) -> Result<Map<String, Value>, ConfigError> {
    let own_key = match &flavor.specific {
        Specific::None => None,
        Specific::BodyParam { key, .. } | Specific::TenantHeader { key, .. } => Some(*key),
    };
    if let Some(stray) = FLAVOR_KEYS
        .iter()
        .find(|key| Some(**key) != own_key && config.flavor_value(key).is_some())
    {
        return Err(invalid(stray));
    }
    let mut params = config.additional_provider_specific_params.clone();
    if let Specific::BodyParam {
        key,
        param,
        required,
    } = &flavor.specific
    {
        match config.flavor_value(key) {
            Some(value) => {
                params.insert((*param).to_owned(), Value::String(value.to_owned()));
            }
            None if *required => return Err(invalid(key)),
            None => {}
        }
    }
    Ok(params)
}

fn forwarded_names(config: &Config, flavor: &Flavor) -> Result<Vec<String>, ConfigError> {
    let valid = |name: &str| {
        let (stem, glob) = match name.strip_suffix('*') {
            Some(prefix) => (prefix, true),
            None => (name, false),
        };
        !stem.is_empty()
            && stem.chars().all(|c| c.is_ascii_alphanumeric() || c == '-')
            && (!glob || (stem.ends_with('-') && stem.len() >= MIN_PATTERN_PREFIX))
    };
    if !config.forwarded_headers.iter().all(|name| valid(name)) {
        return Err(invalid("forwarded_headers"));
    }
    Ok(config
        .forwarded_headers
        .iter()
        .map(String::as_str)
        .chain(flavor.forwarded.iter().copied())
        .map(str::to_ascii_lowercase)
        .collect())
}

fn settings(cfg: &ResolvedGuardrail, flavor: &Flavor) -> Result<Settings, ConfigError> {
    let config: Config = parse(cfg)?;
    let kind = DriverKind::from_name(flavor.name).ok_or_else(|| invalid("driver"))?;
    Ok(Settings {
        base: base_url(&config, flavor.name)?,
        headers: static_headers(&config, flavor)?,
        forwarded: forwarded_names(&config, flavor)?,
        params: flavor_params(&config, flavor)?,
        categories: declared_categories(kind.data_categories(), &cfg.config)
            .map_err(|_| invalid("data_categories"))?,
    })
}

/// The part of `input` the instance's categories let leave (texts always travel, every driver
/// declares `content`): positions are the same as in the input, so a verdict on what was sent
/// maps straight back onto the request.
fn sent_input(input: &GuardrailInput, categories: &BTreeSet<DataCategory>) -> GuardrailInput {
    let mut sent = input.clone();
    if !categories.contains(&DataCategory::Images) {
        sent.images.clear();
    }
    if !categories.contains(&DataCategory::Tools) {
        sent.tools.clear();
        sent.tool_calls.clear();
        sent.mcp = None;
    }
    sent
}

fn role_name(role: Role) -> &'static str {
    match role {
        Role::System => "system",
        Role::User => "user",
        Role::Assistant => "assistant",
        Role::Tool => "tool",
        Role::Other => "other",
    }
}

fn tool_json(tool: &ToolDef) -> Value {
    let mut function = Map::new();
    function.insert("name".to_owned(), json!(tool.name));
    if let Some(description) = &tool.description {
        function.insert("description".to_owned(), json!(description));
    }
    if let Some(parameters) = &tool.parameters {
        function.insert("parameters".to_owned(), parameters.clone());
    }
    let mut out = Map::new();
    out.insert(
        "type".to_owned(),
        json!(tool.kind.as_deref().unwrap_or("function")),
    );
    out.insert("function".to_owned(), Value::Object(function));
    if let Some(server) = &tool.server {
        out.insert("server".to_owned(), json!(server));
    }
    Value::Object(out)
}

fn tool_call_json(call: &ToolCall) -> Value {
    let arguments = match &call.arguments {
        Value::String(text) => text.clone(),
        other => other.to_string(),
    };
    let mut out = Map::new();
    if let Some(id) = &call.id {
        out.insert("id".to_owned(), json!(id));
    }
    out.insert(
        "type".to_owned(),
        json!(call.kind.as_deref().unwrap_or("function")),
    );
    out.insert(
        "function".to_owned(),
        json!({ "name": call.name, "arguments": arguments }),
    );
    if let Some(server) = &call.server {
        out.insert("server".to_owned(), json!(server));
    }
    Value::Object(out)
}

fn names_any(name: &str, words: &[&str]) -> bool {
    words.iter().any(|word| name.contains(word))
}

fn raw_header_allowed(name: &str, forwarded: &[String], identity: bool) -> bool {
    if is_credential_name(name) {
        return false;
    }
    if RAW_HEADERS.contains(&name) {
        return true;
    }
    if !identity && names_any(name, &IDENTITY_WORDS) {
        return false;
    }
    RAW_HEADER_PREFIXES
        .iter()
        .any(|prefix| name.starts_with(prefix))
        || forwarded
            .iter()
            .any(|pattern| match pattern.strip_suffix('*') {
                Some(prefix) => name.starts_with(prefix),
                None => pattern == name,
            })
}

/// Every inbound header by name: the value when the allowlist covers it and it cannot be a
/// credential, `[present]` otherwise.
fn request_headers(
    facts: &RequestFacts,
    forwarded: &[String],
    identity: bool,
) -> Map<String, Value> {
    facts
        .headers
        .iter()
        .map(|(name, value)| {
            let name = name.to_ascii_lowercase();
            let shown = if raw_header_allowed(&name, forwarded, identity) {
                value.as_str()
            } else {
                PRESENT
            };
            (name, json!(shown))
        })
        .collect()
}

/// Opaque ids always, the person behind the request only with the `identity` category.
fn request_data(facts: &RequestFacts, categories: &BTreeSet<DataCategory>) -> Map<String, Value> {
    let mut data = Map::new();
    let mut put = |key: &str, value: Option<String>| {
        if let Some(value) = value {
            data.insert(key.to_owned(), Value::String(value));
        }
    };
    put("key_id", facts.key.map(|id| id.to_string()));
    put("org_id", facts.org.map(|id| id.to_string()));
    put("team_id", facts.team.map(|id| id.to_string()));
    if categories.contains(&DataCategory::Identity) {
        put("user_id", facts.user.map(|id| id.to_string()));
        put("end_user_id", facts.end_user.clone());
        put("user_email", facts.email.clone());
    }
    data
}

fn mcp_json(sent: &GuardrailInput, mode: Mode) -> Option<Value> {
    if !matches!(
        mode,
        Mode::PreMcpCall | Mode::DuringMcpCall | Mode::PostMcpCall
    ) {
        return None;
    }
    let call = sent.mcp.as_ref()?;
    let (field, payload) = match &call.payload {
        McpPayload::Arguments(value) => ("arguments", value),
        McpPayload::Result(value) => ("result", value),
    };
    Some(json!({ "server": call.server, "tool": call.tool, field: payload }))
}

fn request_body(
    flavor: &Flavor,
    cx: &GuardrailCx<'_>,
    sent: &GuardrailInput,
    settings: &Settings,
) -> Value {
    let mut body = Map::new();
    body.insert("schema_version".to_owned(), json!(SCHEMA_VERSION));
    body.insert(
        "input_type".to_owned(),
        json!(match sent.direction {
            Direction::Request => "request",
            Direction::Response => "response",
        }),
    );
    body.insert("mode".to_owned(), json!(cx.mode.name()));
    body.insert("guardrail".to_owned(), json!(flavor.name));
    body.insert("model".to_owned(), json!(sent.model.to_string()));
    body.insert(
        "texts".to_owned(),
        json!(
            sent.texts
                .iter()
                .map(|t| t.text.as_str())
                .collect::<Vec<_>>()
        ),
    );
    if !sent.images.is_empty() {
        body.insert(
            "images".to_owned(),
            Value::Array(
                sent.images
                    .iter()
                    .map(|image| {
                        json!({ "media_type": image.media_type, "size_bytes": image.size_bytes })
                    })
                    .collect(),
            ),
        );
    }
    if !sent.tools.is_empty() {
        body.insert(
            "tools".to_owned(),
            Value::Array(sent.tools.iter().map(tool_json).collect()),
        );
    }
    if !sent.tool_calls.is_empty() {
        body.insert(
            "tool_calls".to_owned(),
            Value::Array(sent.tool_calls.iter().map(tool_call_json).collect()),
        );
    }
    if let Some(messages) = &sent.structured_messages {
        body.insert(
            "structured_messages".to_owned(),
            Value::Array(
                messages
                    .iter()
                    .map(|m| json!({ "role": role_name(m.role), "content": m.text }))
                    .collect(),
            ),
        );
    }
    if let Some(mcp) = mcp_json(sent, cx.mode) {
        body.insert("mcp".to_owned(), mcp);
    }
    body.insert(
        "request_data".to_owned(),
        Value::Object(request_data(cx.request, &settings.categories)),
    );
    if settings.categories.contains(&DataCategory::Headers) {
        body.insert(
            "request_headers".to_owned(),
            Value::Object(request_headers(
                cx.request,
                &settings.forwarded,
                settings.categories.contains(&DataCategory::Identity),
            )),
        );
    }
    body.insert(
        "additional_provider_specific_params".to_owned(),
        Value::Object(settings.params.clone()),
    );
    Value::Object(body)
}

/// A field that can only be rewritten at a position the gateway can apply (`texts`) is checked
/// by the verdict. Every other field an answer repeats must be exactly what was sent: a changed
/// or extra value would be an edit the request cannot take, so it is a failure, not a pass.
fn echoes_what_was_sent(answer: &Value, body: &Value) -> bool {
    ECHOED_KEYS.iter().all(|key| match answer.get(key) {
        None | Some(Value::Null) => true,
        Some(returned) => body.get(key) == Some(returned),
    })
}

async fn exchange<F: FlavorSpec>(cx: &GuardrailCx<'_>) -> Result<Verdict, DriverFailure> {
    let flavor = &F::FLAVOR;
    let settings = settings(cx.cfg, flavor).map_err(|_| DriverFailure::Error)?;
    let sent = sent_input(cx.input, &settings.categories);
    let body = request_body(flavor, cx, &sent, &settings);
    let mut call = VendorCall::new(cx.egress, &settings.base);
    for (name, value) in &settings.headers {
        call = call.header(name.clone(), value.clone());
    }
    match cx.cfg.secrets.get(flavor.key_secret) {
        Some(key) => {
            call = call.header(
                HeaderName::from_static(API_KEY_HEADER),
                secret_header_value(key)?,
            );
        }
        None if flavor.key_required => return Err(DriverFailure::Error),
        None => {}
    }
    match (
        cx.cfg.secrets.get(HMAC_SECRET),
        cx.cfg.secrets.get(HMAC_SECRET_NEXT),
    ) {
        (Some(secret), secret_next) => {
            call = call.signed(Signing {
                secret,
                secret_next,
                now: cx.now.as_second(),
            });
        }
        (None, Some(_)) => return Err(DriverFailure::Error),
        (None, None) => {}
    }
    let answer = call.post_json(flavor.path, &body).await?;
    if !echoes_what_was_sent(&answer, &body) {
        return Err(DriverFailure::Error);
    }
    envelope::parse(&answer)?.into_verdict(flavor.name, &sent)
}

impl<F: FlavorSpec> GuardrailDriver for Webhook<F> {
    fn name(&self) -> &'static str {
        F::FLAVOR.name
    }

    fn supported_modes(&self) -> ModeSet {
        ModeSet::of(F::FLAVOR.modes)
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities {
            block: true,
            modify: true,
            flag: true,
            ..Capabilities::default()
        }
    }

    /// The vendor's charge is the operator's, under its own contract or deployment (ruling 120).
    fn metering(&self, _cfg: &ResolvedGuardrail) -> DriverMetering {
        DriverMetering::Unmetered(Unmetered::OperatorBorne)
    }

    fn check<'a>(
        &'a self,
        cx: &'a GuardrailCx<'a>,
    ) -> BoxFuture<'a, Result<Verdict, DriverFailure>> {
        Box::pin(exchange::<F>(cx))
    }

    fn validate<'a>(
        &'a self,
        cfg: &'a ResolvedGuardrail,
    ) -> BoxFuture<'a, Result<(), ConfigError>> {
        Box::pin(async move { settings(cfg, &F::FLAVOR).map(|_| ()) })
    }
}
