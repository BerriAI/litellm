//! What the native vendor drivers share: how a long text is cut into the calls a vendor accepts,
//! the endpoint and credential rules every driver applies and the verdicts they return.

use crate::config::invalid;
use crate::vendor_http::{MAX_RESPONSE_BYTES, classify_status};
use bytes::Bytes;
use http::Method;
use http::header::{CONTENT_TYPE, HeaderName, HeaderValue};
use litellm_domain::guardrails::Mode;
use litellm_domain::guardrails::failure::DriverFailure;
use litellm_domain::guardrails::input::TextRef;
use litellm_domain::guardrails::verdict::{
    BlockPresentation, BlockStatus, Blocked, Detection, DetectionLabel, GuardrailEdits, TextEdit,
    Verdict,
};
use litellm_ports::egress::{Egress, EgressError, EgressResponse};
use litellm_ports::guardrail::ResolvedGuardrail;
use litellm_ports::integration::ConfigError;
use litellm_util::secret::SecretValue;
use serde_json::Value;
use url::Url;

const BLOCK_REASON: &str = "the request was blocked by the guardrail";

/// A stretch of one input text, at most `max` characters long.
pub struct Piece {
    pub text: usize,
    pub body: String,
}

pub fn pieces(texts: &[&TextRef], max: usize) -> Vec<Piece> {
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

pub fn blocked(guardrail: &str, category: &str) -> Verdict {
    let report = Detection {
        categories: DetectionLabel::new(category).into_iter().collect(),
        score: None,
        entities: Vec::new(),
    };
    Verdict::Block(Blocked {
        guardrail: guardrail.to_owned(),
        reason: BLOCK_REASON.to_owned(),
        categories: report.categories.clone(),
        detection: Some(report),
        presentation: BlockPresentation::Error {
            status: BlockStatus::BadRequest,
        },
    })
}

/// Vendor calls one request may make when an instance does not say. Each call is billed or
/// rate limited by the vendor, so a request that would need more is refused whole instead of
/// being checked in part. The gateway's own bound, unverified as a vendor fact.
const DEFAULT_MAX_CALLS: usize = 32;
const MAX_CALLS_RANGE: std::ops::RangeInclusive<usize> = 1..=1000;

pub fn max_calls(configured: Option<usize>) -> Result<usize, ConfigError> {
    let max = configured.unwrap_or(DEFAULT_MAX_CALLS);
    if MAX_CALLS_RANGE.contains(&max) {
        Ok(max)
    } else {
        Err(invalid("max_calls_per_request"))
    }
}

/// The calls a request needs against what it may make: more is a failure before the first call.
pub fn within_bound(needed: usize, max: usize) -> Result<(), DriverFailure> {
    if needed > max {
        return Err(DriverFailure::Error);
    }
    Ok(())
}

/// The endpoint a driver sends credentials to. It must be `https` (`http` only when the
/// instance says so, for a vendor behind a trusted internal hop), name a host, and carry no
/// userinfo, query or fragment, so a credential never rides along to an address the
/// configuration did not plainly state.
pub fn checked_base(raw: &str, allow_insecure_http: bool) -> Result<Url, ConfigError> {
    let url = Url::parse(raw).map_err(|_| invalid("api_base"))?;
    let scheme_ok = match url.scheme() {
        "https" => true,
        "http" => allow_insecure_http,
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

pub fn secret<'a>(cfg: &'a ResolvedGuardrail, name: &str) -> Option<&'a SecretValue> {
    cfg.secrets.get(name).filter(|s| !s.expose().is_empty())
}

/// Exactly one of the two secrets must be set, so which credential goes out is never a guess.
pub fn exactly_one(cfg: &ResolvedGuardrail, first: &str, second: &str) -> Result<(), ConfigError> {
    match (secret(cfg, first), secret(cfg, second)) {
        (Some(_), None) | (None, Some(_)) => Ok(()),
        (None, None) => Err(invalid(&format!("secrets.{first}"))),
        (Some(_), Some(_)) => Err(invalid(&format!("secrets.{second}"))),
    }
}

pub fn bearer_header(token: &SecretValue) -> Result<HeaderValue, DriverFailure> {
    let mut value = HeaderValue::from_str(&format!("Bearer {}", token.expose()))
        .map_err(|_| DriverFailure::Error)?;
    value.set_sensitive(true);
    Ok(value)
}

/// POSTs `body` as JSON with `headers` and returns the response as it came, so a driver
/// that reads the status itself can. A transport failure is classified, nothing else is.
pub async fn send_json(
    egress: &dyn Egress,
    url: &Url,
    headers: Vec<(HeaderName, HeaderValue)>,
    body: &Value,
) -> Result<EgressResponse, DriverFailure> {
    let payload = serde_json::to_vec(body).map_err(|_| DriverFailure::Error)?;
    let mut request = http::Request::builder()
        .method(Method::POST)
        .uri(url.as_str())
        .header(CONTENT_TYPE, "application/json")
        .body(Bytes::from(payload))
        .map_err(|_| DriverFailure::Error)?;
    for (name, value) in headers {
        request.headers_mut().insert(name, value);
    }
    egress
        .send(request)
        .await
        .map_err(EgressError::driver_failure)
}

/// The JSON of a successful answer. A non-2xx status, an oversized body and a body that is not
/// JSON are failures.
pub fn json_answer(response: &EgressResponse) -> Result<Value, DriverFailure> {
    if let Some(failure) = classify_status(response.status) {
        return Err(failure);
    }
    if response.body.len() > MAX_RESPONSE_BYTES {
        return Err(DriverFailure::Error);
    }
    serde_json::from_slice(&response.body).map_err(|_| DriverFailure::Error)
}

/// The verdict of a check whose vendor returned rewritten text for some pieces (`replaced`, one
/// slot per piece). Only `pre_call` and `post_call` can change what is sent on, so any other
/// mode reports the rewrite as a flag.
pub fn rewritten(
    mode: Mode,
    category: &str,
    texts: &[&TextRef],
    pieces: &[Piece],
    replaced: &[Option<String>],
) -> Verdict {
    let report = Detection {
        categories: DetectionLabel::new(category).into_iter().collect(),
        score: None,
        entities: Vec::new(),
    };
    if !matches!(mode, Mode::PreCall | Mode::PostCall) {
        return Verdict::Flag(report);
    }
    let edits = texts
        .iter()
        .enumerate()
        .map(|(index, text)| TextEdit {
            path: text.path.clone(),
            span: None,
            replacement: pieces
                .iter()
                .zip(replaced)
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
    Verdict::Modify(GuardrailEdits {
        texts: edits,
        ..GuardrailEdits::default()
    })
}

pub fn flagged(category: &str) -> Verdict {
    Verdict::Flag(Detection {
        categories: DetectionLabel::new(category).into_iter().collect(),
        score: None,
        entities: Vec::new(),
    })
}
