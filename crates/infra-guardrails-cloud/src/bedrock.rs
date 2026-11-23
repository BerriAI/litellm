//! `bedrock` (§8.20.10): Amazon Bedrock `ApplyGuardrail`. The request is signed with SigV4 and
//! only with the static keys of the instance's own secrets: the default credential chain, an
//! instance profile or an assumed role are never consulted, so a tenant's guardrail cannot
//! borrow the identity of the host it runs on.
//!
//! The shape of the call is from the public API reference (`ApplyGuardrail`,
//! `GuardrailContentBlock`, `GuardrailTextBlock`). Not taken from it, and so declared here and
//! marked unverified: the signing name and the default host of the runtime endpoint. Images are
//! not sent: the reference does not say how their bytes are encoded.

use std::time::SystemTime;

use bytes::Bytes;
use futures_util::future::BoxFuture;
use http::Method;
use http::header::CONTENT_TYPE;
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::failure::DriverFailure;
use litellm_domain::guardrails::input::Direction;
use litellm_domain::guardrails::verdict::{
    BlockPresentation, BlockStatus, Blocked, Detection, DetectionLabel, Verdict,
};
use litellm_infra_cloud_auth::aws::{AwsAuth, AwsAuthConfig, is_valid_region};
use litellm_infra_guardrails_core::config::{invalid, parse};
use litellm_infra_guardrails_core::vendor_http::{MAX_RESPONSE_BYTES, classify_status, endpoint};
use litellm_ports::egress::EgressError;
use litellm_ports::guardrail::{
    Capabilities, GuardrailCx, GuardrailDriver, ModeSet, ResolvedGuardrail,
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

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    guardrail_id: String,
    guardrail_version: String,
    region: String,
    api_base: Option<String>,
}

struct Settings {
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
    Ok(Settings {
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
            ..Capabilities::default()
        }
    }

    fn check<'a>(
        &'a self,
        cx: &'a GuardrailCx<'a>,
    ) -> BoxFuture<'a, Result<Verdict, DriverFailure>> {
        Box::pin(async move {
            let s = settings(cx.cfg).map_err(|_| DriverFailure::Error)?;
            let texts: Vec<&str> = cx
                .input
                .texts
                .iter()
                .map(|t| t.text.as_str())
                .filter(|t| !t.is_empty())
                .collect();
            if texts.is_empty() {
                return Ok(Verdict::Allow);
            }
            let answer = self.apply(cx, &s, &texts).await?;
            match answer.get("action").and_then(Value::as_str) {
                Some("NONE") => Ok(Verdict::Allow),
                Some("GUARDRAIL_INTERVENED") => {
                    let report = Detection {
                        categories: DetectionLabel::new(CATEGORY).into_iter().collect(),
                        score: None,
                        entities: Vec::new(),
                    };
                    Ok(Verdict::Block(Blocked {
                        guardrail: self.name().to_owned(),
                        reason: BLOCK_REASON.to_owned(),
                        categories: report.categories.clone(),
                        detection: Some(report),
                        presentation: BlockPresentation::Error {
                            status: BlockStatus::BadRequest,
                        },
                    }))
                }
                _ => Err(DriverFailure::Error),
            }
        })
    }

    fn validate<'a>(
        &'a self,
        cfg: &'a ResolvedGuardrail,
    ) -> BoxFuture<'a, Result<(), ConfigError>> {
        Box::pin(async move { settings(cfg).map(|_| ()) })
    }
}
