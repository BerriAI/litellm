//! `microsoft_purview` (§8.20.10): Microsoft Graph data security APIs, `protectionScopes/compute`
//! then `processContent`, for the one Entra user the instance names. A request is evaluated as
//! the activity `uploadText` and a response as `downloadText`.
//!
//! The calls and the answers are from the public Graph reference (2026-11-21). The flow of the
//! reference is followed: scopes are computed first and content is evaluated only when a scope
//! applies to the activity. A scope in `evaluateInline` mode may block the call, one in any
//! other mode is evaluated but never blocks. Nothing is assumed about an answer: a status
//! other than 200 with a JSON body, a non-empty `processingErrors` and an action that is not an
//! object are failures, never an allow. `block` blocks (or flags in `audit_only` mode), `warn`
//! flags, everything else is ignored.
//!
//! The entity is the user the instance names (`user_object_id`) or, with `user_from_principal`, the
//! authenticated principal's own email as the Graph user principal name. That email reaches the
//! driver only when the instance is given the identity data class, and a request without a usable
//! one fails closed. The Python `user_id_field` (a caller-supplied metadata key) is not honored,
//! it is the untrusted source the reference itself refuses to send to Graph.
//!
//! Unverified: the size limit of one call (the chunk default is the gateway's own bound), the
//! required subfields of `deviceMetadata` (sent empty), whether a 200 with processing errors
//! means the content was evaluated, and the billing meter (the answer reports no usage, so the
//! driver declares no metering). The entity is the user the instance names: mapping the
//! requesting end user to an Entra object id is not available from the request, so every
//! request is evaluated against that one user's policies. The `ETag` the compute answer
//! carries is not reused: compute runs on every check.

use futures_util::future::BoxFuture;
use http::header::{AUTHORIZATION, HeaderName, HeaderValue};
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::driver_kind::DriverKind;
use litellm_domain::guardrails::failure::DriverFailure;
use litellm_domain::guardrails::input::{Direction, TextRef};
use litellm_domain::guardrails::verdict::Verdict;
use litellm_infra_cloud_auth::CloudIdentities;
use litellm_infra_cloud_auth::azure::AzureCloud;
use litellm_infra_guardrails_core::config::{invalid, parse};
use litellm_infra_guardrails_core::vendor_http::endpoint;
use litellm_ports::guardrail::{
    Capabilities, DriverMetering, GuardrailCx, GuardrailDriver, ModeSet, ResolvedGuardrail,
    Unmetered,
};
use litellm_ports::integration::ConfigError;
use litellm_util::secret::SecretValue;
use serde::Deserialize;
use serde_json::{Value, json};
use url::Url;

use litellm_infra_guardrails_core::native::{
    bearer_header, blocked, checked_base, exactly_one, flagged, json_answer, max_calls, pieces,
    secret, send_json, within_bound,
};

const CATEGORY: &str = "microsoft_purview";
const GRAPH_SCOPE: &str = "https://graph.microsoft.com/.default";
const CLIENT_SECRET: &str = "client_secret";
const BEARER_TOKEN: &str = "bearer_token";
const APP_NAME: &str = "litellm";
const APP_VERSION: &str = "1.0";
const APP_LOCATION_TYPE: &str = "microsoft.graph.policyLocationApplication";
const OFFLINE: &str = "evaluateOffline";
const DEFAULT_CHUNK_CHARS: usize = 100_000;
const CHUNK_RANGE: std::ops::RangeInclusive<usize> = 100..=1_000_000;

#[derive(Debug, Clone, Copy, Default, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum Enforcement {
    #[default]
    Block,
    AuditOnly,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    client_id: String,
    user_object_id: Option<String>,
    #[serde(default)]
    user_from_principal: bool,
    tenant_id: Option<String>,
    api_base: Option<String>,
    #[serde(default)]
    allow_insecure_http: bool,
    #[serde(default)]
    enforcement: Enforcement,
    max_chunk_chars: Option<usize>,
    max_calls_per_request: Option<usize>,
}

struct Settings {
    base: Url,
    client_id: String,
    user: UserSource,
    tenant_id: Option<String>,
    enforcement: Enforcement,
    max_chunk_chars: usize,
    max_calls: usize,
}

fn is_guid(text: &str) -> bool {
    text.len() == 36
        && text.bytes().enumerate().all(|(at, b)| {
            if matches!(at, 8 | 13 | 18 | 23) {
                b == b'-'
            } else {
                b.is_ascii_hexdigit()
            }
        })
}

#[derive(Debug)]
enum UserSource {
    Fixed(String),
    PrincipalEmail,
}

fn is_upn(text: &str) -> bool {
    let Some((name, domain)) = text.split_once('@') else {
        return false;
    };
    let plain = |part: &str, extra: &[u8]| {
        !part.is_empty()
            && part.len() <= 255
            && part
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || extra.contains(&b))
    };
    plain(name, b"._-+") && plain(domain, b".-")
}

fn is_tenant(text: &str) -> bool {
    !text.is_empty()
        && text.len() <= 255
        && text
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'.')
}

fn settings(cfg: &ResolvedGuardrail) -> Result<Settings, ConfigError> {
    let wire: Config = parse(cfg)?;
    exactly_one(cfg, CLIENT_SECRET, BEARER_TOKEN)?;
    if !is_guid(&wire.client_id) {
        return Err(invalid("client_id"));
    }
    let user = match (wire.user_object_id, wire.user_from_principal) {
        (Some(id), false) if is_guid(&id) => UserSource::Fixed(id),
        (None, true) => UserSource::PrincipalEmail,
        (Some(_), false) => return Err(invalid("user_object_id")),
        _ => return Err(invalid("user_from_principal")),
    };
    match (secret(cfg, CLIENT_SECRET), &wire.tenant_id) {
        (Some(_), Some(tenant)) if is_tenant(tenant) => {}
        (None, None) => {}
        _ => return Err(invalid("tenant_id")),
    }
    let max_chunk_chars = wire.max_chunk_chars.unwrap_or(DEFAULT_CHUNK_CHARS);
    if !CHUNK_RANGE.contains(&max_chunk_chars) {
        return Err(invalid("max_chunk_chars"));
    }
    let raw = wire
        .api_base
        .as_deref()
        .or(DriverKind::MicrosoftPurview.default_api_base())
        .ok_or_else(|| invalid("api_base"))?;
    Ok(Settings {
        base: checked_base(raw, wire.allow_insecure_http)?,
        client_id: wire.client_id,
        user,
        tenant_id: wire.tenant_id,
        enforcement: wire.enforcement,
        max_chunk_chars,
        max_calls: max_calls(wire.max_calls_per_request)?,
    })
}

/// What the scopes computed for the activity ask of the check.
#[derive(Debug, PartialEq, Eq)]
enum Scope {
    NoneApplies,
    Offline,
    Inline,
}

fn applies(scope: &Value, activity: &str) -> bool {
    scope
        .get("activities")
        .and_then(Value::as_str)
        .is_none_or(|activities| activities.split(',').any(|a| a.trim() == activity))
}

fn scope_of(answer: &Value, activity: &str) -> Option<Scope> {
    let applicable: Vec<&Value> = answer
        .get("value")?
        .as_array()?
        .iter()
        .filter(|scope| applies(scope, activity))
        .collect();
    Some(if applicable.is_empty() {
        Scope::NoneApplies
    } else if applicable.iter().any(|scope| {
        scope
            .get("executionMode")
            .and_then(Value::as_str)
            .is_none_or(|mode| mode != OFFLINE)
    }) {
        Scope::Inline
    } else {
        Scope::Offline
    })
}

#[derive(Debug, Default, PartialEq, Eq)]
struct Actions {
    block: bool,
    warn: bool,
}

fn actions_of(answer: &Value) -> Option<Actions> {
    if answer
        .get("processingErrors")
        .and_then(Value::as_array)
        .is_some_and(|errors| !errors.is_empty())
    {
        return None;
    }
    let mut found = Actions::default();
    let list = match answer.get("policyActions") {
        None | Some(Value::Null) => return Some(found),
        Some(list) => list.as_array()?,
    };
    for action in list {
        let action = action.as_object()?;
        let restriction = action.get("restrictionAction").and_then(Value::as_str);
        let kind = action.get("action").and_then(Value::as_str);
        found.block |= restriction == Some("block") || kind == Some("blockAccess");
        found.warn |= restriction == Some("warn");
    }
    Some(found)
}

fn app_location(client_id: &str) -> Value {
    json!({ "@odata.type": APP_LOCATION_TYPE, "value": client_id })
}

#[derive(Default)]
pub struct MicrosoftPurviewDriver {
    identities: CloudIdentities,
}

impl MicrosoftPurviewDriver {
    pub fn new() -> Self {
        Self::default()
    }

    async fn authorization(
        &self,
        cfg: &ResolvedGuardrail,
        s: &Settings,
    ) -> Result<(HeaderName, HeaderValue), DriverFailure> {
        if let Some(token) = secret(cfg, BEARER_TOKEN) {
            return Ok((AUTHORIZATION, bearer_header(token)?));
        }
        let (Some(tenant), Some(client_secret)) = (&s.tenant_id, secret(cfg, CLIENT_SECRET)) else {
            return Err(DriverFailure::Error);
        };
        let token: SecretValue = self
            .identities
            .azure_client_secret(tenant, &s.client_id, client_secret, AzureCloud::Public)
            .map_err(|_| DriverFailure::Error)?
            .token(GRAPH_SCOPE)
            .await
            .map_err(|_| DriverFailure::Error)?;
        Ok((AUTHORIZATION, bearer_header(&token)?))
    }

    async fn compute(
        &self,
        cx: &GuardrailCx<'_>,
        s: &Settings,
        user: &str,
        activity: &str,
    ) -> Result<Scope, DriverFailure> {
        let url = endpoint(&s.base, &user_path(user, "protectionScopes/compute"))?;
        let body = json!({
            "activities": activity,
            "locations": [app_location(&s.client_id)],
            "integratedAppMetadata": { "name": APP_NAME, "version": APP_VERSION },
        });
        let credential = self.authorization(cx.cfg, s).await?;
        let response = send_json(cx.egress, &url, vec![credential], &body).await?;
        scope_of(&json_answer(&response)?, activity).ok_or(DriverFailure::Error)
    }

    async fn process(
        &self,
        cx: &GuardrailCx<'_>,
        s: &Settings,
        user: &str,
        activity: &str,
        text: &str,
        at: usize,
    ) -> Result<Actions, DriverFailure> {
        let url = endpoint(&s.base, &user_path(user, "processContent"))?;
        let stamp = cx.now.to_string();
        let run = cx.now.as_nanosecond();
        let body = json!({ "contentToProcess": {
            "contentEntries": [{
                "@odata.type": "microsoft.graph.processConversationMetadata",
                "identifier": format!("{APP_NAME}-{run}-{at}"),
                "content": { "@odata.type": "microsoft.graph.textContent", "data": text },
                "name": format!("{APP_NAME} message"),
                "correlationId": format!("{APP_NAME}-{run}"),
                "sequenceNumber": at,
                "isTruncated": false,
                "createdDateTime": stamp,
                "modifiedDateTime": stamp,
            }],
            "activityMetadata": { "activity": activity },
            "deviceMetadata": {},
            "integratedAppMetadata": { "name": APP_NAME, "version": APP_VERSION },
            "protectedAppMetadata": {
                "name": APP_NAME,
                "version": APP_VERSION,
                "applicationLocation": app_location(&s.client_id),
            },
        } });
        let credential = self.authorization(cx.cfg, s).await?;
        let response = send_json(cx.egress, &url, vec![credential], &body).await?;
        if response.status != 200 {
            return Err(DriverFailure::Error);
        }
        actions_of(&json_answer(&response)?).ok_or(DriverFailure::Error)
    }
}

fn user_path(user: &str, operation: &str) -> String {
    format!("/v1.0/users/{user}/dataSecurityAndGovernance/{operation}")
}

fn user_of<'a>(cx: &'a GuardrailCx<'_>, s: &'a Settings) -> Result<&'a str, DriverFailure> {
    match &s.user {
        UserSource::Fixed(id) => Ok(id),
        UserSource::PrincipalEmail => cx
            .request
            .email
            .as_deref()
            .filter(|email| is_upn(email))
            .ok_or(DriverFailure::Error),
    }
}

impl GuardrailDriver for MicrosoftPurviewDriver {
    fn name(&self) -> &'static str {
        "microsoft_purview"
    }

    fn supported_modes(&self) -> ModeSet {
        ModeSet::of(&[Mode::PreCall, Mode::PostCall])
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities {
            block: true,
            flag: true,
            ..Capabilities::default()
        }
    }

    /// The vendor's charge is the operator's, under its own Microsoft licence (ruling 120).
    fn metering(&self, _cfg: &ResolvedGuardrail) -> DriverMetering {
        DriverMetering::Unmetered(Unmetered::OperatorBorne)
    }

    fn check<'a>(
        &'a self,
        cx: &'a GuardrailCx<'a>,
    ) -> BoxFuture<'a, Result<Verdict, DriverFailure>> {
        Box::pin(async move {
            let s = settings(cx.cfg).map_err(|_| DriverFailure::Error)?;
            let texts: Vec<&TextRef> = cx
                .input
                .texts
                .iter()
                .filter(|t| !t.text.is_empty())
                .collect();
            let pieces = pieces(&texts, s.max_chunk_chars);
            if pieces.is_empty() {
                return Ok(Verdict::Allow);
            }
            within_bound(pieces.len().saturating_add(1), s.max_calls)?;
            let activity = match cx.input.direction {
                Direction::Request => "uploadText",
                Direction::Response => "downloadText",
            };
            let user = user_of(cx, &s)?;
            let scope = self.compute(cx, &s, user, activity).await?;
            if scope == Scope::NoneApplies {
                return Ok(Verdict::Allow);
            }
            let mut seen = Actions::default();
            for (at, piece) in pieces.iter().enumerate() {
                let found = self
                    .process(cx, &s, user, activity, &piece.body, at)
                    .await?;
                seen.block |= found.block;
                seen.warn |= found.warn;
            }
            let enforced = scope == Scope::Inline && s.enforcement == Enforcement::Block;
            Ok(match (seen.block, seen.warn) {
                (true, _) if enforced => blocked(self.name(), CATEGORY),
                (false, false) => Verdict::Allow,
                _ => flagged(CATEGORY),
            })
        })
    }

    fn validate<'a>(
        &'a self,
        cfg: &'a ResolvedGuardrail,
    ) -> BoxFuture<'a, Result<(), ConfigError>> {
        Box::pin(async move { settings(cfg).map(|_| ()) })
    }
}
