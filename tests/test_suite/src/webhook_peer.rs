//! A real local HTTP server on the other end of the signed webhook protocol (design §8.21.8). It checks the
//! signature of every request it receives, answers as the test script says, and signs its
//! replies over `<request id>.<body>` the way the gateway verifies them. It is the input of
//! the code under test and imitates no third-party service.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use axum::Router;
use axum::body::Bytes;
use axum::http::{HeaderMap, HeaderName, HeaderValue, StatusCode};
use hmac::{Hmac, Mac};
use serde_json::Value;
use sha2::Sha256;
use url::Url;

use crate::SupportError;

const SIGNATURE_HEADER: &str = "x-litellm-signature";
const REQUEST_ID_HEADER: &str = "x-litellm-request-id";
const TOLERANCE_S: u64 = 300;

/// One request the peer received.
#[derive(Debug, Clone)]
pub struct ReceivedCall {
    /// Lowercase header names.
    pub headers: BTreeMap<String, String>,
    pub body: Vec<u8>,
    pub json: Value,
    /// Whether `X-LiteLLM-Signature` is `HMAC-SHA256(secret, t.body)` with `t` within 300 s.
    pub signature_valid: bool,
    pub request_id: String,
}

/// What the peer answers to one call.
#[derive(Debug, Clone)]
pub enum Reply {
    /// 200 with this JSON body, signed correctly for the request.
    Signed(String),
    /// 200 with this body and a signature whose last hex digit is changed.
    Tampered(String),
    /// 200 with this body signed for another request id (a replayed reply).
    ForOtherRequest(String),
    /// 200 with this body and no signature header.
    Unsigned(String),
    /// A bare status without a body.
    Status(u16),
    /// The inner reply after waiting.
    After(Duration, Box<Reply>),
}

type Script = Arc<dyn Fn(&ReceivedCall) -> Reply + Send + Sync>;

pub struct WebhookPeer {
    url: Url,
    received: Arc<Mutex<Vec<ReceivedCall>>>,
    task: tokio::task::JoinHandle<()>,
}

impl WebhookPeer {
    /// Serves on `127.0.0.1:0` until dropped; `secret` is the shared HMAC key.
    pub async fn start(
        secret: &str,
        script: impl Fn(&ReceivedCall) -> Reply + Send + Sync + 'static,
    ) -> Result<WebhookPeer, SupportError> {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await?;
        let url = Url::parse(&format!("http://{}/hook", listener.local_addr()?))?;
        let received = Arc::new(Mutex::new(Vec::new()));
        let state = Arc::new(State {
            secret: secret.to_owned(),
            script: Arc::new(script),
            received: Arc::clone(&received),
        });
        let app = Router::new().fallback(move |headers: HeaderMap, body: Bytes| {
            let state = Arc::clone(&state);
            async move { answer(&state, &headers, &body).await }
        });
        let task = tokio::spawn(async move {
            if let Err(err) = axum::serve(listener, app).await {
                eprintln!("webhook peer stopped: {err}");
            }
        });
        Ok(WebhookPeer {
            url,
            received,
            task,
        })
    }

    pub fn url(&self) -> Url {
        self.url.clone()
    }

    pub fn calls(&self) -> Vec<ReceivedCall> {
        self.received
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone()
    }
}

impl Drop for WebhookPeer {
    fn drop(&mut self) {
        self.task.abort();
    }
}

struct State {
    secret: String,
    script: Script,
    received: Arc<Mutex<Vec<ReceivedCall>>>,
}

fn now_s() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or_default()
}

fn tag(secret: &str, message: &[u8]) -> Option<String> {
    let mut mac = Hmac::<Sha256>::new_from_slice(secret.as_bytes()).ok()?;
    mac.update(message);
    Some(hex::encode(mac.finalize().into_bytes()))
}

/// Constant-time check of a hex HMAC-SHA256 tag.
fn tag_matches(secret: &str, message: &[u8], hex_tag: &str) -> bool {
    let Ok(expected) = hex::decode(hex_tag) else {
        return false;
    };
    let Ok(mut mac) = Hmac::<Sha256>::new_from_slice(secret.as_bytes()) else {
        return false;
    };
    mac.update(message);
    mac.verify_slice(&expected).is_ok()
}

fn request_signature_valid(secret: &str, header: &str, body: &[u8]) -> bool {
    let mut t = None;
    let mut v1 = None;
    for part in header.split(',') {
        match part.trim().split_once('=') {
            Some(("t", value)) => t = value.parse::<u64>().ok(),
            Some(("v1", value)) => v1 = Some(value.to_owned()),
            _ => {}
        }
    }
    let (Some(t), Some(v1)) = (t, v1) else {
        return false;
    };
    let message = [t.to_string().as_bytes(), b".", body].concat();
    now_s().abs_diff(t) <= TOLERANCE_S && tag_matches(secret, &message, &v1)
}

fn signed_header(secret: &str, request_id: &str, body: &str) -> String {
    let t = now_s();
    let message = format!("{t}.{request_id}.{body}");
    format!(
        "t={t}, v1={}",
        tag(secret, message.as_bytes()).unwrap_or_default()
    )
}

async fn answer(
    state: &State,
    headers: &HeaderMap,
    body: &Bytes,
) -> (StatusCode, HeaderMap, String) {
    let named = |name: &str| {
        headers
            .get(name)
            .and_then(|v| v.to_str().ok())
            .unwrap_or_default()
            .to_owned()
    };
    let call = ReceivedCall {
        headers: headers
            .iter()
            .filter_map(|(k, v)| Some((k.as_str().to_owned(), v.to_str().ok()?.to_owned())))
            .collect(),
        body: body.to_vec(),
        json: serde_json::from_slice(body).unwrap_or(Value::Null),
        signature_valid: request_signature_valid(&state.secret, &named(SIGNATURE_HEADER), body),
        request_id: named(REQUEST_ID_HEADER),
    };
    state
        .received
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .push(call.clone());
    if !call.signature_valid {
        return (StatusCode::UNAUTHORIZED, HeaderMap::new(), String::new());
    }
    render(&state.secret, &call.request_id, (state.script)(&call)).await
}

async fn render(secret: &str, request_id: &str, reply: Reply) -> (StatusCode, HeaderMap, String) {
    let signed = |signature: String, body: String| {
        let mut headers = HeaderMap::new();
        if let Ok(value) = HeaderValue::from_str(&signature) {
            headers.insert(HeaderName::from_static(SIGNATURE_HEADER), value);
        }
        (StatusCode::OK, headers, body)
    };
    match reply {
        Reply::Signed(body) => signed(signed_header(secret, request_id, &body), body),
        Reply::Tampered(body) => {
            let mut header = signed_header(secret, request_id, &body);
            let flipped = if header.ends_with('0') { '1' } else { '0' };
            header.pop();
            header.push(flipped);
            signed(header, body)
        }
        Reply::ForOtherRequest(body) => {
            signed(signed_header(secret, "another-request", &body), body)
        }
        Reply::Unsigned(body) => (StatusCode::OK, HeaderMap::new(), body),
        Reply::Status(code) => (
            StatusCode::from_u16(code).unwrap_or(StatusCode::INTERNAL_SERVER_ERROR),
            HeaderMap::new(),
            String::new(),
        ),
        Reply::After(delay, inner) => {
            tokio::time::sleep(delay).await;
            Box::pin(render(secret, request_id, *inner)).await
        }
    }
}
