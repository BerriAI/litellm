//! `bedrock` (§8.20.10): Amazon Bedrock `ApplyGuardrail`. The request is signed with SigV4 and
//! only with the static keys of the instance's own secrets: the default credential chain, an
//! instance profile or an assumed role are never consulted, so a tenant's guardrail cannot
//! borrow the identity of the host it runs on.
//!
//! The shape of the call is from the public API reference (`ApplyGuardrail`,
//! `GuardrailContentBlock`, `GuardrailTextBlock`). Not taken from it, and so declared here and
//! marked unverified: the signing name and the default host of the runtime endpoint. Images are
//! not sent: the reference does not say how their bytes are encoded.

use std::num::NonZeroU64;
use std::time::SystemTime;

use bytes::Bytes;
use futures_util::future::BoxFuture;
use http::Method;
use http::header::CONTENT_TYPE;
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::failure::DriverFailure;
use litellm_domain::guardrails::input::{Direction, TextRef};
use litellm_domain::guardrails::verdict::{
    BlockPresentation, BlockStatus, Blocked, Detection, DetectionLabel, GuardrailEdits, TextEdit,
    Verdict,
};
use litellm_domain::usage::GuardrailUnitName;
use litellm_infra_cloud_auth::aws::{AwsAuth, AwsAuthConfig, is_valid_region};
use litellm_infra_guardrails_core::config::{invalid, parse};
use litellm_infra_guardrails_core::vendor_http::{MAX_RESPONSE_BYTES, classify_status, endpoint};
use litellm_ports::egress::EgressError;
use litellm_ports::guardrail::{
    Capabilities, GuardrailCx, GuardrailDriver, Metering, ModeSet, ResolvedGuardrail, UnitBasis,
    UnitRule,
};
use litellm_ports::integration::ConfigError;
use litellm_util::secret::SecretValue;
use serde::Deserialize;
use serde_json::{Value, json};
use url::Url;

const SIGNING_SERVICE: &str = "bedrock";
const ACCESS_KEY: &str = "access_key_id";
const SECRET_KEY: &str = "secret_access_key";
const SESSION_TOKEN: &str = "session_token";
const BLOCK_REASON: &str = "the request was blocked by the cloud guardrail";
const CATEGORY: &str = "bedrock_guardrail";
const IDENTIFIER_MAX: usize = 2048;
/// Characters sent in one `ApplyGuardrail` call. The reference gives no per-request limit, so
/// this is the gateway's own bound and unverified as a vendor fact; an instance can change it.
const DEFAULT_CHUNK_CHARS: usize = 10_000;
const CHUNK_RANGE: std::ops::RangeInclusive<usize> = 100..=1_000_000;
/// Characters one billed text unit covers when the cost of a check is bounded before it runs.
/// Taken from the vendor's pricing description, not from the API reference: unverified.
const CHARS_PER_UNIT: u64 = 1000;
const USAGE_UNITS: [&str; 8] = [
    "contentPolicyUnits",
    "contentPolicyImageUnits",
    "topicPolicyUnits",
    "sensitiveInformationPolicyUnits",
    "sensitiveInformationPolicyFreeUnits",
    "contextualGroundingPolicyUnits",
    "automatedReasoningPolicyUnits",
    "wordPolicyUnits",
];
const CATALOG_PROVIDER: &str = "bedrock";
const CATALOG_MODEL: &str = "guardrails";
const ANONYMIZED: &str = "ANONYMIZED";
const NONE: &str = "NONE";

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    guardrail_id: String,
    guardrail_version: String,
    region: String,
    api_base: Option<String>,
    max_chunk_chars: Option<usize>,
}

struct Settings {
    max_chunk_chars: usize,
    guardrail_id: String,
    guardrail_version: String,
    region: String,
    base: Url,
}

fn alphanumeric(text: &str) -> bool {
    !text.is_empty()
        && text
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit())
}

/// A guardrail id or the ARN of one, as the API reference's pattern allows.
fn identifier_ok(id: &str) -> bool {
    if id.len() > IDENTIFIER_MAX {
        return false;
    }
    if alphanumeric(id) {
        return true;
    }
    let parts: Vec<&str> = id.split(':').collect();
    let [arn, partition, service, region, account, resource] = parts.as_slice() else {
        return false;
    };
    *arn == "arn"
        && partition.starts_with("aws")
        && *service == "bedrock"
        && (1..=20).contains(&region.len())
        && region
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'-')
        && account.len() == 12
        && account.bytes().all(|b| b.is_ascii_digit())
        && resource
            .strip_prefix("guardrail/")
            .is_some_and(alphanumeric)
}

fn version_ok(version: &str) -> bool {
    version == "DRAFT"
        || (version.len() <= 8
            && version.bytes().all(|b| b.is_ascii_digit())
            && !version.starts_with('0')
            && !version.is_empty())
}

fn settings(cfg: &ResolvedGuardrail) -> Result<Settings, ConfigError> {
    let wire: Config = parse(cfg)?;
    if !identifier_ok(&wire.guardrail_id) {
        return Err(invalid("guardrail_id"));
    }
    if !version_ok(&wire.guardrail_version) {
        return Err(invalid("guardrail_version"));
    }
    if !is_valid_region(&wire.region) {
        return Err(invalid("region"));
    }
    for key in [ACCESS_KEY, SECRET_KEY] {
        if cfg.secrets.get(key).is_none_or(|s| s.expose().is_empty()) {
            return Err(invalid(&format!("secrets.{key}")));
        }
    }
    let raw = wire
        .api_base
        .unwrap_or_else(|| format!("https://bedrock-runtime.{}.amazonaws.com", wire.region));
    let base = Url::parse(&raw).map_err(|_| invalid("api_base"))?;
    if !matches!(base.scheme(), "http" | "https") || base.host_str().is_none() {
        return Err(invalid("api_base"));
    }
    let max_chunk_chars = wire.max_chunk_chars.unwrap_or(DEFAULT_CHUNK_CHARS);
    if !CHUNK_RANGE.contains(&max_chunk_chars) {
        return Err(invalid("max_chunk_chars"));
    }
    Ok(Settings {
        max_chunk_chars,
        guardrail_id: wire.guardrail_id,
        guardrail_version: wire.guardrail_version,
        region: wire.region,
        base,
    })
}

/// Everything but the unreserved characters is percent-encoded, so an ARN stays one path
/// segment.
fn encode_segment(segment: &str) -> String {
    let mut out = String::with_capacity(segment.len());
    for b in segment.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'.' | b'_' | b'~') {
            out.push(char::from(b));
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

fn static_auth(cfg: &ResolvedGuardrail, region: &str) -> Result<AwsAuth, DriverFailure> {
    let (Some(access), Some(secret)) = (cfg.secrets.get(ACCESS_KEY), cfg.secrets.get(SECRET_KEY))
    else {
        return Err(DriverFailure::Error);
    };
    let token: Option<SecretValue> = cfg
        .secrets
        .get(SESSION_TOKEN)
        .filter(|t| !t.expose().is_empty())
        .cloned();
    AwsAuth::new(AwsAuthConfig {
        region: region.to_owned(),
        static_keys: Some((access.expose().to_owned(), secret.clone(), token)),
        role_arn: None,
        external_id: None,
    })
    .map_err(|_| DriverFailure::Error)
}

fn apply_body(source: &str, texts: &[&str]) -> Value {
    json!({
        "source": source,
        "content": texts.iter().map(|t| json!({ "text": { "text": t } })).collect::<Vec<_>>(),
    })
}

/// A stretch of one input text, at most `max` characters long.
struct Piece {
    text: usize,
    body: String,
}

fn pieces(texts: &[&TextRef], max: usize) -> Vec<Piece> {
    let mut out = Vec::new();
    for (index, text) in texts.iter().enumerate() {
        let mut rest = text.text.as_str();
        while !rest.is_empty() {
            let end = rest
                .char_indices()
                .nth(max)
                .map_or(rest.len(), |(at, _)| at);
            let (head, tail) = rest.split_at(end);
            out.push(Piece {
                text: index,
                body: head.to_owned(),
            });
            rest = tail;
        }
    }
    out
}

/// Consecutive pieces packed into calls of at most `max` characters each.
fn calls(pieces: &[Piece], max: usize) -> Vec<std::ops::Range<usize>> {
    let mut out = Vec::new();
    let mut start = 0;
    let mut chars = 0;
    for (at, piece) in pieces.iter().enumerate() {
        let len = piece.body.chars().count();
        if at > start && chars + len > max {
            out.push(start..at);
            start = at;
            chars = 0;
        }
        chars += len;
    }
    if start < pieces.len() {
        out.push(start..pieces.len());
    }
    out
}

/// Whether the intervention only anonymized what it found: every `action` the assessments name is
/// `ANONYMIZED` or `NONE` and at least one is `ANONYMIZED`. An action the reference does not
/// list counts as blocking.
fn anonymized_only(answer: &Value) -> bool {
    fn walk(node: &Value, seen: &mut (bool, bool)) {
        match node {
            Value::Object(map) => {
                for (key, value) in map {
                    if key == "action" {
                        match value.as_str() {
                            Some(ANONYMIZED) => seen.0 = true,
                            Some(NONE) => {}
                            _ => seen.1 = true,
                        }
                    } else {
                        walk(value, seen);
                    }
                }
            }
            Value::Array(items) => items.iter().for_each(|item| walk(item, seen)),
            _ => {}
        }
    }
    let mut seen = (false, false);
    if let Some(assessments) = answer.get("assessments") {
        walk(assessments, &mut seen);
    }
    seen.0 && !seen.1
}

fn outputs(answer: &Value) -> Option<Vec<String>> {
    answer
        .get("outputs")?
        .as_array()?
        .iter()
        .map(|item| item.get("text")?.as_str().map(str::to_owned))
        .collect()
}

fn report_usage(cx: &GuardrailCx<'_>, answer: &Value) {
    let Some(usage) = answer.get("usage").and_then(Value::as_object) else {
        return;
    };
    for name in USAGE_UNITS {
        let count = usage.get(name).and_then(Value::as_u64).unwrap_or(0);
        cx.units.report(GuardrailUnitName::new(name), count);
    }
}

fn blocked(name: &str) -> Verdict {
    let report = Detection {
        categories: DetectionLabel::new(CATEGORY).into_iter().collect(),
        score: None,
        entities: Vec::new(),
    };
    Verdict::Block(Blocked {
        guardrail: name.to_owned(),
        reason: BLOCK_REASON.to_owned(),
        categories: report.categories.clone(),
        detection: Some(report),
        presentation: BlockPresentation::Error {
            status: BlockStatus::BadRequest,
        },
    })
}

#[derive(Debug, Default)]
pub struct BedrockDriver;

impl BedrockDriver {
    pub fn new() -> Self {
        Self
    }

    async fn apply(
        &self,
        cx: &GuardrailCx<'_>,
        s: &Settings,
        texts: &[&str],
    ) -> Result<Value, DriverFailure> {
        let source = match cx.input.direction {
            Direction::Request => "INPUT",
            Direction::Response => "OUTPUT",
        };
        let path = format!(
            "/guardrail/{}/version/{}/apply",
            encode_segment(&s.guardrail_id),
            encode_segment(&s.guardrail_version)
        );
        let url = endpoint(&s.base, &path)?;
        let payload =
            serde_json::to_vec(&apply_body(source, texts)).map_err(|_| DriverFailure::Error)?;
        let mut request = http::Request::builder()
            .method(Method::POST)
            .uri(url.as_str())
            .header(CONTENT_TYPE, "application/json")
            .body(Bytes::from(payload))
            .map_err(|_| DriverFailure::Error)?;
        static_auth(cx.cfg, &s.region)?
            .sign(
                &mut request,
                SIGNING_SERVICE,
                &s.region,
                SystemTime::from(cx.now),
            )
            .await
            .map_err(|_| DriverFailure::Error)?;
        let response = cx
            .egress
            .send(request)
            .await
            .map_err(EgressError::driver_failure)?;
        if let Some(failure) = classify_status(response.status) {
            return Err(failure);
        }
        if response.body.len() > MAX_RESPONSE_BYTES {
            return Err(DriverFailure::Error);
        }
        serde_json::from_slice(&response.body).map_err(|_| DriverFailure::Error)
    }
}

impl GuardrailDriver for BedrockDriver {
    fn name(&self) -> &'static str {
        "bedrock"
    }

    fn supported_modes(&self) -> ModeSet {
        ModeSet::of(&[
            Mode::PreCall,
            Mode::PostCall,
            Mode::DuringCall,
            Mode::PreMcpCall,
            Mode::DuringMcpCall,
        ])
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities {
            block: true,
            modify: true,
            flag: true,
            ..Capabilities::default()
        }
    }

    fn metering(&self, _cfg: &ResolvedGuardrail) -> Option<Metering> {
        let per_unit = NonZeroU64::new(CHARS_PER_UNIT)?;
        Some(Metering {
            provider: CATALOG_PROVIDER.to_owned(),
            model: CATALOG_MODEL.to_owned(),
            units: USAGE_UNITS
                .iter()
                .map(|name| UnitRule {
                    unit: GuardrailUnitName::new(name),
                    basis: if *name == "contentPolicyImageUnits" {
                        UnitBasis::Images
                    } else {
                        UnitBasis::Chars { per_unit }
                    },
                })
                .collect(),
            in_spend: true,
            free_on_failure: false,
        })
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
            let mut replaced: Vec<Option<String>> = vec![None; pieces.len()];
            for call in calls(&pieces, s.max_chunk_chars) {
                let bodies: Vec<&str> = pieces
                    .get(call.clone())
                    .ok_or(DriverFailure::Error)?
                    .iter()
                    .map(|p| p.body.as_str())
                    .collect();
                let answer = self.apply(cx, &s, &bodies).await?;
                report_usage(cx, &answer);
                match answer.get("action").and_then(Value::as_str) {
                    Some(NONE) => {}
                    Some("GUARDRAIL_INTERVENED") if anonymized_only(&answer) => {
                        match outputs(&answer) {
                            Some(out) if out.len() == bodies.len() => {
                                let slots =
                                    replaced.get_mut(call.clone()).ok_or(DriverFailure::Error)?;
                                for (slot, text) in slots.iter_mut().zip(out) {
                                    *slot = Some(text);
                                }
                            }
                            _ => return Ok(blocked(self.name())),
                        }
                    }
                    Some("GUARDRAIL_INTERVENED") => return Ok(blocked(self.name())),
                    _ => return Err(DriverFailure::Error),
                }
            }
            if replaced.iter().all(Option::is_none) {
                return Ok(Verdict::Allow);
            }
            let report = Detection {
                categories: DetectionLabel::new(CATEGORY).into_iter().collect(),
                score: None,
                entities: Vec::new(),
            };
            if !matches!(cx.mode, Mode::PreCall | Mode::PostCall) {
                return Ok(Verdict::Flag(report));
            }
            let edits = texts
                .iter()
                .enumerate()
                .map(|(index, text)| TextEdit {
                    path: text.path.clone(),
                    span: None,
                    replacement: pieces
                        .iter()
                        .zip(&replaced)
                        .filter(|(piece, _)| piece.text == index)
                        .map(|(piece, out)| out.as_deref().unwrap_or(&piece.body))
                        .collect::<String>(),
                })
                .filter(|edit| {
                    texts
                        .iter()
                        .any(|t| t.path == edit.path && t.text != edit.replacement)
                })
                .collect();
            Ok(Verdict::Modify(GuardrailEdits {
                texts: edits,
                ..GuardrailEdits::default()
            }))
        })
    }

    fn validate<'a>(
        &'a self,
        cfg: &'a ResolvedGuardrail,
    ) -> BoxFuture<'a, Result<(), ConfigError>> {
        Box::pin(async move { settings(cfg).map(|_| ()) })
    }
}
