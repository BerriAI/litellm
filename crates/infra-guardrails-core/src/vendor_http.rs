//! One place that turns a vendor HTTP exchange into a `DriverFailure` classification (§8.20.4):
//! timeouts, connection errors, 502, 503 and 504 are `Unreachable`, every other failure is
//! `Error`. A failure carries no URL, header or body text, so it can be logged and stored.

use bytes::Bytes;
use http::header::{CONTENT_TYPE, HeaderName, HeaderValue};
use http::{HeaderMap, Method};
use litellm_domain::guardrails::failure::DriverFailure;
use litellm_domain::identity::webhook::{SIGNATURE_HEADER, signature_headers};
use litellm_ports::egress::{Egress, EgressError};
use litellm_util::secret::SecretValue;
use serde_json::Value;
use url::Url;

pub const MAX_RESPONSE_BYTES: usize = 1024 * 1024;

const UNREACHABLE_STATUSES: [u16; 3] = [502, 503, 504];

pub fn classify_status(status: u16) -> Option<DriverFailure> {
    match status {
        200..=299 => None,
        s if UNREACHABLE_STATUSES.contains(&s) => Some(DriverFailure::Unreachable),
        _ => Some(DriverFailure::Error),
    }
}

/// A header value carrying a vendor key, marked sensitive so no `Debug` output prints it.
pub fn secret_header_value(secret: &SecretValue) -> Result<HeaderValue, DriverFailure> {
    let mut value = HeaderValue::from_str(secret.expose()).map_err(|_| DriverFailure::Error)?;
    value.set_sensitive(true);
    Ok(value)
}

/// `base` with `path` appended below its own path: the result always stays on the base
/// origin, whatever `path` contains.
pub fn endpoint(base: &Url, path: &str) -> Result<Url, DriverFailure> {
    if path.contains(['?', '#']) || path.contains("//") || path.split('/').any(|seg| seg == "..") {
        return Err(DriverFailure::Error);
    }
    let mut url = base.clone();
    url.set_query(None);
    url.set_fragment(None);
    let joined = format!(
        "{}/{}",
        base.path().trim_end_matches('/'),
        path.trim_start_matches('/')
    );
    url.set_path(&joined);
    Ok(url)
}

/// The secrets and the clock reading the body of a call is signed with.
pub struct Signing<'a> {
    pub secret: &'a SecretValue,
    pub secret_next: Option<&'a SecretValue>,
    pub now: i64,
}

pub struct VendorCall<'a> {
    egress: &'a dyn Egress,
    base: &'a Url,
    headers: HeaderMap,
    signing: Option<Signing<'a>>,
}

impl<'a> VendorCall<'a> {
    pub fn new(egress: &'a dyn Egress, base: &'a Url) -> VendorCall<'a> {
        VendorCall {
            egress,
            base,
            headers: HeaderMap::new(),
            signing: None,
        }
    }

    /// Signs the exact bytes of every body this call sends, one header value per secret. A
    /// secret that cannot sign fails the call, so a body never goes out unsigned.
    pub fn signed(mut self, signing: Signing<'a>) -> VendorCall<'a> {
        self.signing = Some(signing);
        self
    }

    pub fn header(mut self, name: HeaderName, value: HeaderValue) -> VendorCall<'a> {
        self.headers.insert(name, value);
        self
    }

    /// POSTs `body` as JSON to `base + path` and returns the parsed JSON answer. A non-2xx
    /// status, an oversized body and a body that is not JSON are failures, never an answer.
    pub async fn post_json(&self, path: &str, body: &Value) -> Result<Value, DriverFailure> {
        let url = endpoint(self.base, path)?;
        let payload = serde_json::to_vec(body).map_err(|_| DriverFailure::Error)?;
        let mut request = http::Request::builder()
            .method(Method::POST)
            .uri(url.as_str())
            .header(CONTENT_TYPE, "application/json")
            .body(Bytes::from(payload))
            .map_err(|_| DriverFailure::Error)?;
        request.headers_mut().extend(self.headers.clone());
        if let Some(signing) = &self.signing {
            let values = signature_headers(
                signing.secret,
                signing.secret_next,
                signing.now,
                request.body(),
            )
            .map_err(|_| DriverFailure::Error)?;
            for value in values {
                request.headers_mut().append(
                    HeaderName::from_static(SIGNATURE_HEADER),
                    HeaderValue::from_str(&value).map_err(|_| DriverFailure::Error)?,
                );
            }
        }
        let response = self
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
