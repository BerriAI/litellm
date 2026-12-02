use std::error::Error as _;
use std::time::Duration;

use bytes::Bytes;
use http::{Method, StatusCode};
use reqwest::header::{AUTHORIZATION, CONTENT_TYPE, HeaderMap, RETRY_AFTER};
use serde::Serialize;
use serde::de::DeserializeOwned;
use serde_json::Value;
use url::Url;

use crate::builder::Client;
use crate::error::{ApiError, ClientError};
use crate::write::{IDEMPOTENCY_KEY, IF_MATCH, WriteOptions};

const MAX_RETRIES: u32 = 3;
const BACKOFF_BASE: Duration = Duration::from_millis(100);
const BACKOFF_JITTER_MS: u64 = 50;
const MAX_RETRY_AFTER: Duration = Duration::from_secs(30);
const MAX_ERROR_BODY: usize = 64 * 1024;
const REQUEST_ID_HEADER: &str = "x-request-id";
const JSON: &str = "application/json";
const FORM: &str = "application/x-www-form-urlencoded";

/// A request body and its media type.
#[derive(Clone)]
pub(crate) struct RequestBody {
    content_type: &'static str,
    bytes: Bytes,
}

/// What a successful call says besides its body.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ResponseMeta {
    pub status: u16,
    /// The version in the `ETag` header, when the resource has one.
    pub version: Option<u64>,
    pub request_id: Option<String>,
}

/// A transport failure in words that carry no URL, query or header: those can hold a credential.
pub(crate) fn describe(error: &reqwest::Error) -> String {
    let mut text = if error.is_timeout() {
        "the request timed out".to_owned()
    } else if error.is_connect() {
        "could not connect".to_owned()
    } else if error.is_redirect() {
        "refused a redirect to another origin".to_owned()
    } else {
        "the request failed".to_owned()
    };
    let mut source = error.source();
    while let Some(cause) = source {
        text.push_str(": ");
        text.push_str(&cause.to_string());
        source = cause.source();
    }
    text
}

/// The path of the failing field; a missing field is named under its parent.
fn decode_path(error: &serde_path_to_error::Error<serde_json::Error>) -> String {
    let parent = error.path().to_string();
    let message = error.inner().to_string();
    let missing = message
        .strip_prefix("missing field `")
        .and_then(|rest| rest.split_once('`'))
        .map(|(name, _)| name.to_owned());
    match missing {
        Some(name) if parent == "." => name,
        Some(name) => format!("{parent}.{name}"),
        None => parent,
    }
}

pub(crate) fn decode<T: DeserializeOwned>(body: &[u8]) -> Result<T, ClientError> {
    let source: &[u8] = if body.is_empty() { b"null" } else { body };
    // The plain serde_json pass first: protocol types hold raw JSON values that only a serde_json
    // deserializer reads. The path of a failure is worked out from the parsed value afterwards.
    serde_json::from_slice(source).map_err(|_| ClientError::Decode {
        path: failing_path::<T>(source),
    })
}

fn failing_path<T: DeserializeOwned>(source: &[u8]) -> String {
    let Ok(value) = serde_json::from_slice::<Value>(source) else {
        return ".".to_owned();
    };
    match serde_path_to_error::deserialize::<_, T>(value) {
        Err(error) => decode_path(&error),
        Ok(_) => ".".to_owned(),
    }
}

fn is_idempotent(method: &Method, opts: &WriteOptions) -> bool {
    matches!(*method, Method::GET | Method::HEAD | Method::PUT | Method::DELETE)
        || (*method == Method::POST && opts.idempotency_key.is_some())
}

fn retry_after(headers: &HeaderMap) -> Option<Duration> {
    headers
        .get(RETRY_AFTER)?
        .to_str()
        .ok()?
        .trim()
        .parse::<u64>()
        .ok()
        .map(Duration::from_secs)
}

fn backoff(retry: u32) -> Duration {
    use rand::Rng as _;
    let jitter = rand::thread_rng().gen_range(0..BACKOFF_JITTER_MS);
    BACKOFF_BASE * 2u32.pow(retry) + Duration::from_millis(jitter)
}

fn etag_version(headers: &HeaderMap) -> Option<u64> {
    headers
        .get(reqwest::header::ETAG)?
        .to_str()
        .ok()?
        .trim()
        .trim_matches('"')
        .parse()
        .ok()
}

fn header_text(headers: &HeaderMap, name: &str) -> Option<String> {
    headers.get(name)?.to_str().ok().map(str::to_owned)
}

/// The error body of a refused call, in the management API shape
/// (`{"error": {"code", "message"}}`), the OpenAI shape (`type` instead of `code`) or the OAuth
/// shape (`{"error": "<code>", "error_description"}`).
fn parse_api_error(status: StatusCode, request_id: Option<String>, body: &[u8]) -> ApiError {
    let value: Value = serde_json::from_slice(body).unwrap_or(Value::Null);
    let error = value.get("error");
    let text = |v: Option<&Value>| v.and_then(Value::as_str).map(str::to_owned);
    let (code, message) = match error {
        Some(Value::String(code)) => (
            Some(code.clone()),
            text(value.get("error_description")),
        ),
        Some(object) => (
            text(object.get("code")).or_else(|| text(object.get("type"))),
            text(object.get("message")),
        ),
        None => (None, None),
    };
    ApiError {
        status: status.as_u16(),
        code: code.unwrap_or_else(|| "unknown".to_owned()),
        message: message.unwrap_or_default(),
        request_id,
    }
}

fn error_for(status: StatusCode, retry: Option<Duration>, api: ApiError) -> ClientError {
    match status.as_u16() {
        401 => ClientError::Unauthenticated(api),
        403 => ClientError::Forbidden(api),
        404 => ClientError::NotFound(api),
        409 if api.code == "version_conflict" => ClientError::VersionConflict(api),
        412 | 428 => ClientError::PreconditionFailed(api),
        429 => ClientError::RateLimited { retry_after: retry },
        500..=599 => ClientError::Server {
            status: status.as_u16(),
        },
        _ => ClientError::Api(api),
    }
}

async fn read_error_body(mut response: reqwest::Response) -> Vec<u8> {
    let mut body = Vec::new();
    while body.len() < MAX_ERROR_BODY {
        match response.chunk().await {
            Ok(Some(chunk)) => body.extend_from_slice(&chunk),
            Ok(None) | Err(_) => break,
        }
    }
    body.truncate(MAX_ERROR_BODY);
    body
}

impl Client {
    /// `path` (with its query) on the base URL. A path that would leave the base origin is refused,
    /// so a credential cannot be steered to another host by a crafted path.
    pub(crate) fn url(&self, path: &str) -> Result<Url, ClientError> {
        if !path.starts_with('/') {
            return Err(ClientError::InvalidPath(
                "a request path starts with `/`".into(),
            ));
        }
        let joined = self
            .base
            .join(path)
            .map_err(|_| ClientError::InvalidPath("the request path is not valid".into()))?;
        if joined.origin() != self.base.origin() {
            return Err(ClientError::InvalidPath(
                "the request path leaves the gateway origin".into(),
            ));
        }
        Ok(joined)
    }

    fn builder_for(
        &self,
        method: &Method,
        url: Url,
        body: Option<&RequestBody>,
        opts: &WriteOptions,
    ) -> Result<reqwest::RequestBuilder, ClientError> {
        let mut request = self.http.request(method.clone(), url);
        if let Some(value) = self.auth.header_value()? {
            request = request.header(AUTHORIZATION, value);
        }
        if let Some(body) = body {
            request = request
                .header(CONTENT_TYPE, body.content_type)
                .body(body.bytes.clone());
        }
        if let Some(version) = opts.if_match {
            request = request.header(IF_MATCH, format!("\"{version}\""));
        }
        if let Some(key) = &opts.idempotency_key {
            request = request.header(IDEMPOTENCY_KEY, key.as_str());
        }
        Ok(request)
    }

    /// Sends the request and returns the response of a 2xx status, retrying what is safe to retry:
    /// idempotent methods, and a POST that carries an `Idempotency-Key`, on connection failures,
    /// 429 (honouring `Retry-After`) and 502, 503, 504, at most three times.
    pub(crate) async fn execute(
        &self,
        method: &Method,
        path: &str,
        body: Option<RequestBody>,
        opts: &WriteOptions,
    ) -> Result<reqwest::Response, ClientError> {
        let url = self.url(path)?;
        let retryable = is_idempotent(method, opts);
        let mut retries = 0;
        loop {
            let request = self.builder_for(method, url.clone(), body.as_ref(), opts)?;
            let response = match request.send().await {
                Ok(response) => response,
                Err(error) => {
                    if retryable && retries < MAX_RETRIES && error.is_connect() {
                        tokio::time::sleep(backoff(retries)).await;
                        retries += 1;
                        continue;
                    }
                    return Err(ClientError::Transport(describe(&error)));
                }
            };
            let status = response.status();
            if status.is_success() {
                return Ok(response);
            }
            if status.is_redirection() {
                return Err(ClientError::Transport(
                    "refused a redirect to another origin".into(),
                ));
            }
            let wait = retry_after(response.headers());
            let request_id = header_text(response.headers(), REQUEST_ID_HEADER);
            let transient = matches!(status.as_u16(), 429 | 502 | 503 | 504);
            let body_bytes = read_error_body(response).await;
            if retryable && transient && retries < MAX_RETRIES {
                let delay = wait.map_or_else(|| backoff(retries), |w| w.min(MAX_RETRY_AFTER));
                tokio::time::sleep(delay).await;
                retries += 1;
                continue;
            }
            let api = parse_api_error(status, request_id, &body_bytes);
            return Err(error_for(status, wait, api));
        }
    }

    /// A JSON call: the body is serialized once, so a retry sends the same bytes.
    pub async fn request_json_with_meta<Req: Serialize, Resp: serde::de::DeserializeOwned>(
        &self,
        method: Method,
        path: &str,
        body: Option<&Req>,
        opts: &WriteOptions,
    ) -> Result<(Resp, ResponseMeta), ClientError> {
        let body = match body {
            Some(value) => Some(RequestBody {
                content_type: JSON,
                bytes: Bytes::from(
                    serde_json::to_vec(value)
                        .map_err(|_| ClientError::Decode { path: ".".into() })?,
                ),
            }),
            None => None,
        };
        let response = self.execute(&method, path, body, opts).await?;
        let meta = ResponseMeta {
            status: response.status().as_u16(),
            version: etag_version(response.headers()),
            request_id: header_text(response.headers(), REQUEST_ID_HEADER),
        };
        let bytes = response
            .bytes()
            .await
            .map_err(|error| ClientError::Transport(describe(&error)))?;
        Ok((decode(&bytes)?, meta))
    }

    pub async fn request_json<Req: Serialize, Resp: serde::de::DeserializeOwned>(
        &self,
        method: Method,
        path: &str,
        body: Option<&Req>,
        opts: &WriteOptions,
    ) -> Result<Resp, ClientError> {
        self.request_json_with_meta(method, path, body, opts)
            .await
            .map(|(value, _)| value)
    }

    /// `POST` of a form (the OAuth endpoints speak forms). The form never retries.
    pub async fn post_form<Resp: serde::de::DeserializeOwned>(
        &self,
        path: &str,
        fields: &[(&str, &str)],
    ) -> Result<Resp, ClientError> {
        let encoded = url::form_urlencoded::Serializer::new(String::new())
            .extend_pairs(fields)
            .finish();
        let body = RequestBody {
            content_type: FORM,
            bytes: Bytes::from(encoded),
        };
        let response = self
            .execute(&Method::POST, path, Some(body), &WriteOptions::default())
            .await?;
        let bytes = response
            .bytes()
            .await
            .map_err(|error| ClientError::Transport(describe(&error)))?;
        decode(&bytes)
    }

    /// `POST` of JSON bytes whose response is read as a stream (server sent events).
    pub(crate) async fn post_stream(
        &self,
        path: &str,
        body: Bytes,
    ) -> Result<reqwest::Response, ClientError> {
        let body = RequestBody {
            content_type: JSON,
            bytes: body,
        };
        self.execute(&Method::POST, path, Some(body), &WriteOptions::default())
            .await
    }
}

/// The path of a request built from raw segments: each segment is percent encoded, so an id with
/// a `/` or `?` stays one segment.
pub fn encode_path(segments: &[&str]) -> String {
    let mut path = String::new();
    for segment in segments {
        path.push('/');
        for byte in segment.bytes() {
            if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'.' | b'_' | b'~') {
                path.push(char::from(byte));
            } else {
                path.push_str(&format!("%{byte:02X}"));
            }
        }
    }
    path
}
