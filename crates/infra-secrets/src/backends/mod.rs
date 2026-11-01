//! Backend implementations.
//!
//! Every remote call goes through [`Transport`] (infra-http with `UrlPolicy`, D19). Errors
//! carry fixed text plus the backend name: never a URL, a response body or a secret.

pub mod aws_kms;
pub mod aws_sm;
pub mod azure_kv;
pub mod cyberark;
pub mod env;
pub mod gcp_kms;
pub mod gcp_sm;
pub mod vault;

use std::future::Future;
use std::time::{Duration, SystemTime};

use base64::Engine;
use base64::alphabet::STANDARD as STANDARD_ALPHABET;
use base64::engine::{DecodePaddingMode, GeneralPurpose, GeneralPurposeConfig};
use bytes::Bytes;
use http::StatusCode;
use jiff::Timestamp;
use litellm_domain::secret_ref::SecretRef;
use litellm_infra_cloud_auth::aws::{AwsAuth, is_valid_region};
use litellm_infra_cloud_auth::cache::needs_refresh;
use litellm_infra_http::{HttpClients, HttpError, PoolKey, TlsProfile, UrlPolicy};
use litellm_ports::secrets::SecretError;
use litellm_util::secret::SecretValue;
use serde::Deserialize;
use url::Url;
use zeroize::Zeroizing;

/// Secrets are at most 64 KiB (AWS) / 64 KiB (GCP); a response beyond 1 MiB is not one.
const MAX_RESPONSE_BYTES: usize = 1 << 20;

/// Standard alphabet; padding is optional so references copied without `=` still decode.
const LENIENT_BASE64: GeneralPurpose = GeneralPurpose::new(
    &STANDARD_ALPHABET,
    GeneralPurposeConfig::new().with_decode_padding_mode(DecodePaddingMode::Indifferent),
);

/// Sends backend requests through the pooled, policy-checked outbound client.
pub struct Transport {
    http: HttpClients,
    policy: UrlPolicy,
}

impl Transport {
    pub fn new(http: HttpClients, policy: UrlPolicy) -> Self {
        Self { http, policy }
    }

    /// Sends `req` and returns status and body. The client is bound to the request's origin,
    /// so a redirect or a rewritten URL can never carry the credential elsewhere.
    pub async fn send(
        &self,
        backend: &'static str,
        req: http::Request<Bytes>,
    ) -> Result<(StatusCode, Bytes), SecretError> {
        self.send_with_tls(backend, TlsProfile::Default, req).await
    }

    /// [`Transport::send`] over a connection that presents `tls` (Vault certificate login).
    pub async fn send_with_tls(
        &self,
        backend: &'static str,
        tls: TlsProfile,
        req: http::Request<Bytes>,
    ) -> Result<(StatusCode, Bytes), SecretError> {
        let origin = Url::parse(&req.uri().to_string())
            .ok()
            .and_then(|url| PoolKey::origin_of(&url))
            .ok_or_else(|| malformed(backend, "endpoint is not an absolute url"))?;
        let key = PoolKey {
            purpose: format!("secrets/{backend}"),
            origin,
            tls,
            credential: Some(backend.to_owned()),
        };
        let client = self
            .http
            .client(key, self.policy.clone())
            .map_err(|e| transport_error(backend, &e))?;
        let response = client
            .send(req)
            .await
            .map_err(|e| transport_error(backend, &e))?;
        let status = response.status;
        let body = response
            .bytes_limited(MAX_RESPONSE_BYTES)
            .await
            .map_err(|e| transport_error(backend, &e))?;
        Ok((status, body))
    }
}

pub(crate) fn malformed(backend: &str, what: &str) -> SecretError {
    SecretError::Malformed(format!("{backend}: {what}"))
}

pub(crate) fn integrity(backend: &str, what: &str) -> SecretError {
    SecretError::Integrity(format!("{backend}: {what}"))
}

fn transport_error(backend: &str, err: &HttpError) -> SecretError {
    // The variant is the only part kept: its message may carry addresses or peer details.
    let class = match err {
        HttpError::Policy(_) => "outbound url policy refused the request",
        HttpError::OriginMismatch { .. } => "request origin does not match the endpoint",
        HttpError::Timeout => "request timed out",
        HttpError::Connect(_) => "connection failed",
        HttpError::BodyTooLarge { .. } => "response body is too large",
        HttpError::Tls(_) | HttpError::Build(_) | HttpError::Request(_) => {
            "outbound client rejected the request"
        }
        HttpError::Transport(_) => "transport error",
    };
    SecretError::Transport(format!("{backend}: {class}"))
}

pub(crate) fn credentials_unavailable(backend: &str) -> SecretError {
    SecretError::Transport(format!("{backend}: credentials unavailable"))
}

/// Status mapping shared by the REST backends: 2xx is fine, 404 is a missing secret, 401 and
/// 403 are a denial, anything else is a backend failure.
pub(crate) fn check_status(backend: &str, status: StatusCode) -> Result<(), SecretError> {
    if status.is_success() {
        Ok(())
    } else if status == StatusCode::NOT_FOUND {
        Err(SecretError::NotFound)
    } else if status == StatusCode::UNAUTHORIZED || status == StatusCode::FORBIDDEN {
        Err(SecretError::Denied)
    } else {
        Err(SecretError::Transport(format!(
            "{backend}: unexpected http status {}",
            status.as_u16()
        )))
    }
}

/// The decoded bytes are zeroized on drop: they are usually secret plaintext.
pub(crate) fn decode_base64(
    backend: &str,
    what: &str,
    b64: &str,
) -> Result<Zeroizing<Vec<u8>>, SecretError> {
    LENIENT_BASE64
        .decode(b64)
        .map(Zeroizing::new)
        .map_err(|_| malformed(backend, what))
}

/// Copies `bytes` straight into a [`SecretValue`]; the caller's buffer stays its own to wipe.
pub(crate) fn utf8_secret(backend: &str, bytes: &[u8]) -> Result<SecretValue, SecretError> {
    std::str::from_utf8(bytes)
        .map(SecretValue::new)
        .map_err(|_| malformed(backend, "secret is not valid UTF-8"))
}

/// Re-encodes a reference's ciphertext in the standard alphabet with padding, the form both
/// KMS APIs expect.
pub(crate) fn normalize_ciphertext(backend: &str, b64: &str) -> Result<String, SecretError> {
    let bytes = decode_base64(backend, "ciphertext is not valid base64", b64)?;
    Ok(base64::engine::general_purpose::STANDARD.encode(bytes.as_slice()))
}

/// Path segment of a resource name: non-empty, not a dot segment, no control characters.
pub(crate) fn check_segment(backend: &str, segment: &str) -> Result<(), SecretError> {
    if segment.is_empty()
        || segment == "."
        || segment == ".."
        || segment.chars().any(char::is_control)
    {
        Err(malformed(backend, "invalid resource name segment"))
    } else {
        Ok(())
    }
}

/// `https://<service>.<region>.amazonaws.com[.cn]/`; the region becomes part of the host name,
/// so it must pass `is_valid_region`.
pub(crate) fn aws_endpoint(backend: &str, service: &str, region: &str) -> Result<Url, SecretError> {
    if !is_valid_region(region) {
        return Err(malformed(backend, "invalid region"));
    }
    let domain = if region.starts_with("cn-") {
        "amazonaws.com.cn"
    } else {
        "amazonaws.com"
    };
    Url::parse(&format!("https://{service}.{region}.{domain}/"))
        .map_err(|_| malformed(backend, "invalid region"))
}

/// One AWS JSON API operation: SigV4 service name and `X-Amz-Target`.
pub(crate) struct AwsOp {
    pub backend: &'static str,
    pub service: &'static str,
    pub target: &'static str,
}

/// A SigV4-signed `awsJson1.1` POST.
pub(crate) async fn aws_json_request(
    op: &AwsOp,
    auth: &AwsAuth,
    endpoint: &Url,
    region: &str,
    body: &serde_json::Value,
    at: SystemTime,
) -> Result<http::Request<Bytes>, SecretError> {
    let backend = op.backend;
    let body = serde_json::to_vec(body).map_err(|_| malformed(backend, "request body"))?;
    let mut req = http::Request::post(endpoint.as_str())
        .header("content-type", "application/x-amz-json-1.1")
        .header("x-amz-target", op.target)
        .body(Bytes::from(body))
        .map_err(|_| malformed(backend, "request"))?;
    auth.sign(&mut req, op.service, region, at)
        .await
        .map_err(|_| credentials_unavailable(backend))?;
    Ok(req)
}

/// `Authorization: Bearer <token>`, marked sensitive so it is never printed.
pub(crate) fn bearer(backend: &str, token: &SecretValue) -> Result<http::HeaderValue, SecretError> {
    sensitive_header(backend, &format!("Bearer {}", token.expose()))
}

/// A header value carrying a credential, marked sensitive so it is never printed.
pub(crate) fn sensitive_header(
    backend: &str,
    text: &str,
) -> Result<http::HeaderValue, SecretError> {
    let mut value = http::HeaderValue::from_str(text)
        .map_err(|_| malformed(backend, "credential is not a valid header value"))?;
    value.set_sensitive(true);
    Ok(value)
}

/// Bootstrap credentials come from the environment only: a backend cannot depend on another
/// remote read to obtain its own credentials. A missing variable fails at construction.
pub(crate) fn env_credential(r: &SecretRef) -> Result<SecretValue, SecretError> {
    match r {
        SecretRef::Env { var } => env::read(var),
        _ => Err(malformed(
            "credentials",
            "reference must be secret://env/<VAR>",
        )),
    }
}

/// Status of a login call: 2xx is fine; a rejected credential (400 bad request body or
/// role, 401, 403, 404 unknown identity) is a denial, never a missing secret.
pub(crate) fn check_login_status(backend: &str, status: StatusCode) -> Result<(), SecretError> {
    if status.is_success() {
        Ok(())
    } else if matches!(status.as_u16(), 400 | 401 | 403 | 404) {
        Err(SecretError::Denied)
    } else {
        Err(SecretError::Transport(format!(
            "{backend}: unexpected http status {}",
            status.as_u16()
        )))
    }
}

struct Session {
    token: SecretValue,
    issued_at: Timestamp,
    expires_at: Option<Timestamp>,
}

/// One login session shared by all reads of a backend. A read logs in again once the session
/// is inside the refresh window of `cache::needs_refresh`; concurrent readers share one login.
/// A failed login is not cached.
#[derive(Default)]
pub(crate) struct TokenSlot {
    session: tokio::sync::Mutex<Option<Session>>,
}

impl TokenSlot {
    /// The session token while it is fresh, otherwise the token of a new `login`, which
    /// returns it with its lifetime (`None`: it does not expire).
    pub(crate) async fn get_or_login<F, Fut>(&self, login: F) -> Result<SecretValue, SecretError>
    where
        F: FnOnce() -> Fut,
        Fut: Future<Output = Result<(SecretValue, Option<Duration>), SecretError>>,
    {
        let mut guard = self.session.lock().await;
        let now = Timestamp::now();
        if let Some(session) = guard.as_ref()
            && session
                .expires_at
                .is_none_or(|expires| !needs_refresh(expires, session.issued_at, now))
        {
            return Ok(session.token.clone());
        }
        *guard = None;
        let (token, lifetime) = login().await?;
        let issued_at = Timestamp::now();
        // A lifetime beyond the timestamp range is treated as never expiring.
        let expires_at = lifetime.and_then(|l| issued_at.checked_add(l).ok());
        *guard = Some(Session {
            token: token.clone(),
            issued_at,
            expires_at,
        });
        Ok(token)
    }

    /// Drops the session if `stale` is still its token (another reader may have logged in
    /// again since).
    pub(crate) async fn invalidate(&self, stale: &SecretValue) {
        let mut guard = self.session.lock().await;
        if guard
            .as_ref()
            .is_some_and(|s| s.token.expose() == stale.expose())
        {
            *guard = None;
        }
    }
}

/// `base_url` with `segments` appended (each percent-encoded, none interpreted as a path).
pub(crate) fn url_with_segments<'a>(
    backend: &str,
    base_url: &Url,
    segments: impl IntoIterator<Item = &'a str>,
) -> Result<Url, SecretError> {
    let mut url = base_url.clone();
    url.path_segments_mut()
        .map_err(|()| malformed(backend, "endpoint cannot carry a path"))?
        .pop_if_empty()
        .extend(segments);
    Ok(url)
}

/// Verifies a Google `int64` CRC-32C (a decimal string, or a number) against `data`. An
/// unreadable value fails closed: the check could not be done.
pub(crate) fn verify_crc32c(
    backend: &str,
    data: &[u8],
    claimed: &serde_json::Value,
) -> Result<(), SecretError> {
    let claimed = match claimed {
        serde_json::Value::String(s) => s.parse::<u64>().ok(),
        serde_json::Value::Number(n) => n.as_u64(),
        _ => None,
    }
    .ok_or_else(|| integrity(backend, "checksum is unreadable"))?;
    if claimed == u64::from(crc32c::crc32c(data)) {
        Ok(())
    } else {
        Err(integrity(backend, "checksum mismatch"))
    }
}

#[derive(Deserialize)]
struct AwsErrorBody {
    #[serde(rename = "__type")]
    kind: Option<String>,
}

/// The error class of an AWS JSON error body: `__type` without a namespace prefix
/// (`com.amazonaws.secretsmanager#ResourceNotFoundException`) or a `:`-suffix.
pub(crate) fn aws_error_kind(body: &[u8]) -> Option<String> {
    let parsed: AwsErrorBody = serde_json::from_slice(body).ok()?;
    let kind = parsed.kind?;
    let kind = kind.rsplit('#').next().unwrap_or(&kind);
    Some(kind.split(':').next().unwrap_or(kind).to_owned())
}

/// Errors common to both AWS services; `None` leaves the backend-specific mapping to the
/// caller.
pub(crate) fn aws_common_error(kind: &str) -> Option<SecretError> {
    match kind {
        "AccessDeniedException"
        | "UnrecognizedClientException"
        | "InvalidSignatureException"
        | "ExpiredTokenException" => Some(SecretError::Denied),
        _ => None,
    }
}

pub(crate) fn aws_failure(backend: &str, status: StatusCode, body: &[u8]) -> SecretError {
    let kind = aws_error_kind(body);
    if let Some(err) = kind.as_deref().and_then(aws_common_error) {
        return err;
    }
    SecretError::Transport(format!(
        "{backend}: unexpected http status {}",
        status.as_u16()
    ))
}
