//! What the AWS-family sinks share (design §8.19.2): the credentials a destination may sign
//! with, the endpoint rules, SigV4 signing through `AwsAuth` and the reading of an answer. A
//! request is never sent unsigned, and the answer is read by status and the AWS error type
//! header alone, never by its body.

use std::collections::BTreeMap;
use std::time::SystemTime;

use bytes::Bytes;
use http::header::{CONTENT_TYPE, HeaderName};
use http::{Method, Request};
use litellm_domain::integrations::scope::delivers_to;
use litellm_domain::integrations::{DeliveryError, IntegrationEvent, IntegrationScope};
use litellm_infra_cloud_auth::aws::{AwsAuth, AwsAuthConfig, is_valid_region};
use litellm_infra_integrations_core::classify;
use litellm_infra_integrations_core::destination;
use litellm_ports::egress::{EgressError, EgressResponse};
use litellm_ports::integration::{ConfigError, DeliveryCx};
use litellm_util::secret::SecretValue;
use url::Url;

pub(crate) const ACCESS_KEY_ID: &str = "access_key_id";
pub(crate) const SECRET_ACCESS_KEY: &str = "secret_access_key";
const SESSION_TOKEN: &str = "session_token";

const JSON_1_0: &str = "application/x-amz-json-1.0";
const TARGET: HeaderName = HeaderName::from_static("x-amz-target");
const ERROR_TYPE: HeaderName = HeaderName::from_static("x-amzn-errortype");

const THROTTLED: [&str; 6] = [
    "ThrottlingException",
    "ProvisionedThroughputExceededException",
    "RequestLimitExceeded",
    "RequestThrottled",
    "ThrottledException",
    "TooManyRequestsException",
];

const UNAUTHORIZED: [&str; 6] = [
    "ExpiredTokenException",
    "InvalidSignatureException",
    "UnrecognizedClientException",
    "AccessDeniedException",
    "MissingAuthenticationToken",
    "InvalidClientTokenId",
];

pub(crate) fn permanent(reason: &'static str) -> DeliveryError {
    DeliveryError::PermanentBatch { reason }
}

pub(crate) fn invalid(path: &str) -> ConfigError {
    ConfigError::InvalidField {
        path: path.to_owned(),
    }
}

pub(crate) fn region_of(region: &str) -> Result<String, ConfigError> {
    if is_valid_region(region) {
        Ok(region.to_owned())
    } else {
        Err(invalid("region"))
    }
}

/// The destination url with the scheme rule of its scope. A host is required and nothing but
/// scheme, host, port and path may be present, so no credential, query or fragment can ride
/// along to the signer or the egress.
pub(crate) fn endpoint(text: &str, scope: &IntegrationScope) -> Result<Url, ConfigError> {
    let url = destination::endpoint(text, scope)?;
    let clean = url.host_str().is_some()
        && url.username().is_empty()
        && url.password().is_none()
        && url.query().is_none()
        && url.fragment().is_none();
    if clean {
        Ok(url)
    } else {
        Err(ConfigError::UrlRefused)
    }
}

/// An endpoint that names a service host only, no path.
pub(crate) fn service_endpoint(text: &str, scope: &IntegrationScope) -> Result<Url, ConfigError> {
    let url = endpoint(text, scope)?;
    if url.path() == "/" {
        Ok(url)
    } else {
        Err(ConfigError::UrlRefused)
    }
}

/// The scheme, host and port of `url` followed by `/`: where every request of the service goes.
pub(crate) fn root_uri(url: &Url) -> String {
    format!("{}/", url.origin().ascii_serialization())
}

pub(crate) fn missing_credentials(secrets: &BTreeMap<String, SecretValue>) -> Option<String> {
    [ACCESS_KEY_ID, SECRET_ACCESS_KEY]
        .into_iter()
        .find(|name| !secrets.contains_key(*name))
        .map(str::to_owned)
}

/// A signer over the destination's own static keys. Host identity is never consulted: an
/// absent key is a missing secret, an empty one is a signing failure.
pub(crate) fn signer(
    region: &str,
    secrets: &BTreeMap<String, SecretValue>,
) -> Result<AwsAuth, DeliveryError> {
    let key = |name: &str| secrets.get(name).ok_or(permanent("missing_secret"));
    let session = secrets
        .get(SESSION_TOKEN)
        .filter(|token| !token.expose().is_empty())
        .cloned();
    AwsAuth::new(AwsAuthConfig {
        region: region.to_owned(),
        static_keys: Some((
            key(ACCESS_KEY_ID)?.expose().to_owned(),
            key(SECRET_ACCESS_KEY)?.clone(),
            session,
        )),
        role_arn: None,
        external_id: None,
    })
    .map_err(|_| permanent("signing_failed"))
}

/// Refuses a batch holding an event the destination's scope is not entitled to, so one tenant's
/// events can never reach another tenant's bucket, queue or table.
pub(crate) fn ensure_scope(
    scope: &IntegrationScope,
    batch: &[IntegrationEvent],
) -> Result<(), DeliveryError> {
    if batch
        .iter()
        .all(|event| delivers_to(scope, event, &|_| true))
    {
        Ok(())
    } else {
        Err(permanent("scope_mismatch"))
    }
}

pub(crate) struct Signing<'a> {
    pub auth: &'a AwsAuth,
    pub region: &'a str,
    pub service: &'static str,
}

/// A POST of the AWS JSON 1.0 protocol: `target` names the operation.
pub(crate) fn json_call(
    url: &Url,
    target: &'static str,
    body: Vec<u8>,
) -> Result<Request<Bytes>, DeliveryError> {
    Request::builder()
        .method(Method::POST)
        .uri(root_uri(url))
        .header(CONTENT_TYPE, JSON_1_0)
        .header(TARGET, target)
        .body(Bytes::from(body))
        .map_err(|_| permanent("request_invalid"))
}

/// Signs `request` and sends it. A signing failure stops here: nothing unsigned goes out.
pub(crate) async fn signed_send(
    cx: &DeliveryCx<'_>,
    signing: &Signing<'_>,
    mut request: Request<Bytes>,
) -> Result<(), DeliveryError> {
    signing
        .auth
        .sign(
            &mut request,
            signing.service,
            signing.region,
            SystemTime::from(cx.now),
        )
        .await
        .map_err(|_| permanent("signing_failed"))?;
    let answer = cx
        .egress
        .send(request)
        .await
        .map_err(EgressError::delivery_error)?;
    outcome(&answer, cx.now)
}

/// Sends one request per event in order and stops at the first failure, which names the event
/// by its position when the destination rejected it.
pub(crate) async fn send_each<F>(
    cx: &DeliveryCx<'_>,
    signing: &Signing<'_>,
    batch: &[IntegrationEvent],
    build: F,
) -> Result<(), DeliveryError>
where
    F: Fn(&IntegrationEvent) -> Result<Request<Bytes>, DeliveryError>,
{
    for (index, event) in batch.iter().enumerate() {
        let request = build(event).map_err(|error| name_event(error, index))?;
        signed_send(cx, signing, request)
            .await
            .map_err(|error| name_event(error, index))?;
    }
    Ok(())
}

pub(crate) fn name_event(error: DeliveryError, index: usize) -> DeliveryError {
    match error {
        DeliveryError::PermanentEvent { index: None } => {
            DeliveryError::PermanentEvent { index: Some(index) }
        }
        other => other,
    }
}

fn error_type(answer: &EgressResponse) -> Option<&str> {
    let text = answer.headers.get(ERROR_TYPE)?.to_str().ok()?;
    let name = text.split(':').next()?.rsplit('#').next()?.trim();
    Some(name)
}

/// Success is a 2xx status. Otherwise the status and `Retry-After` decide, with the AWS error
/// type header telling throttling (retried) and credential trouble (the destination is
/// misconfigured) from a rejected event. The body takes no part.
pub(crate) fn outcome(answer: &EgressResponse, now: jiff::Timestamp) -> Result<(), DeliveryError> {
    if (200..300).contains(&answer.status) {
        return Ok(());
    }
    let retry_after = classify::retry_after(&answer.headers, now);
    Err(match error_type(answer) {
        Some(kind) if THROTTLED.contains(&kind) => DeliveryError::Retryable { retry_after },
        Some(kind) if UNAUTHORIZED.contains(&kind) => permanent("destination_unauthorized"),
        _ => classify::response(answer.status, retry_after, &[]),
    })
}

fn severity(error: &DeliveryError) -> (u8, usize) {
    match error {
        DeliveryError::PermanentBatch { .. } => (0, 0),
        DeliveryError::Retryable { .. } => (1, 0),
        DeliveryError::PermanentEvent { index } => (2, index.unwrap_or(usize::MAX)),
    }
}

/// The failure that decides a batch of concurrent requests: a misconfigured destination first,
/// then a retry, then the lowest rejected event.
pub(crate) fn decisive(failures: Vec<DeliveryError>) -> Result<(), DeliveryError> {
    match failures.into_iter().min_by_key(severity) {
        Some(error) => Err(error),
        None => Ok(()),
    }
}
