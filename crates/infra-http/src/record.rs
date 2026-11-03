//! Exchange recording (§11, adr_010 §3): the exact outbound request and the raw upstream
//! response of every attempt, redacted at capture so a secret never reaches a file, a log line
//! or a `Debug` output. Each attempt writes `exchange-<request_id>-<attempt_index>.json` (request
//! and response head) and `.frames` (every received body chunk with its arrival offset).

use std::fmt;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use bytes::Bytes;
use futures_util::{Stream, StreamExt, stream};
use litellm_domain::ids::{DeploymentId, RequestId};
use serde::{Deserialize, Serialize};
use url::Url;

use crate::error::HttpError;

/// The fixed placeholder every sensitive header value and query value is replaced with.
pub const REDACTED: &str = "<redacted>";

const NON_UTF8: &str = "<non-utf8>";

/// Header names whose values are credentials or account identifiers (lowercase).
const SENSITIVE_HEADERS: [&str; 12] = [
    "authorization",
    "proxy-authorization",
    "cookie",
    "set-cookie",
    "x-api-key",
    "api-key",
    "x-goog-api-key",
    "x-amz-security-token",
    "x-auth-token",
    "ocp-apim-subscription-key",
    "openai-organization",
    "openai-project",
];

/// URL query parameter names whose values are credentials (compared case-insensitively).
const SENSITIVE_QUERY: [&str; 9] = [
    "key",
    "api_key",
    "api-key",
    "apikey",
    "access_token",
    "token",
    "sig",
    "x-amz-signature",
    "x-amz-security-token",
];

const FRAME_HEADER_LEN: usize = 12;

/// Where recordings are written.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RecordConfig {
    /// Directory receiving the exchange files (created on first write).
    pub dir: PathBuf,
}

/// Which attempt of which request an exchange belongs to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AttemptTag {
    /// Gateway request id.
    pub request_id: RequestId,
    /// Position of the attempt in the request's attempt sequence.
    pub attempt_index: u32,
    /// The deployment the attempt was sent to.
    pub deployment: DeploymentId,
}

/// Failures of writing or reading recordings.
#[derive(Debug, thiserror::Error)]
pub enum RecordError {
    /// Filesystem failure.
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    /// JSON failure.
    #[error("json error: {0}")]
    Json(#[from] serde_json::Error),
    /// A frames file that is truncated or oversized.
    #[error("invalid frames file: {0}")]
    Frames(&'static str),
}

/// How a request body is stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BodyEncoding {
    /// No body bytes.
    Empty,
    /// A JSON document, stored parsed (object keys sorted).
    Json,
    /// UTF-8 text that is not JSON.
    Text,
    /// Anything else, lowercase hex.
    Hex,
}

/// A request body in canonical form: JSON key order and whitespace do not matter.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecordedBody {
    /// How `content` holds the body.
    pub encoding: BodyEncoding,
    /// The parsed JSON, the text, the hex string, or `null` when empty.
    pub content: serde_json::Value,
}

impl RecordedBody {
    /// The canonical form of `bytes`.
    pub fn canonical(bytes: &[u8]) -> Self {
        if bytes.is_empty() {
            return Self {
                encoding: BodyEncoding::Empty,
                content: serde_json::Value::Null,
            };
        }
        if let Ok(json) = serde_json::from_slice::<serde_json::Value>(bytes) {
            return Self {
                encoding: BodyEncoding::Json,
                content: json,
            };
        }
        match std::str::from_utf8(bytes) {
            Ok(text) => Self {
                encoding: BodyEncoding::Text,
                content: serde_json::Value::String(text.to_owned()),
            },
            Err(_) => Self {
                encoding: BodyEncoding::Hex,
                content: serde_json::Value::String(hex::encode(bytes)),
            },
        }
    }
}

/// The outbound request of an attempt, redacted.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecordedRequest {
    /// HTTP method.
    pub method: String,
    /// URL path.
    pub path: String,
    /// Decoded query parameters in order, sensitive values redacted.
    pub query: Vec<(String, String)>,
    /// Header `(name, value)` pairs sorted by name, sensitive values redacted.
    pub headers: Vec<(String, String)>,
    /// The canonical body.
    pub body: RecordedBody,
}

/// The upstream response head of an attempt, redacted.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RecordedResponse {
    /// Status code.
    pub status: u16,
    /// Header `(name, value)` pairs sorted by name, sensitive values redacted.
    pub headers: Vec<(String, String)>,
}

/// Contents of `exchange-<request_id>-<attempt_index>.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExchangeRecord {
    /// Gateway request id.
    pub request_id: String,
    /// Position of the attempt in the request's attempt sequence.
    pub attempt_index: u32,
    /// The deployment the attempt was sent to.
    pub deployment: String,
    /// The outbound request.
    pub request: RecordedRequest,
    /// The response head; `None` when the attempt failed before one arrived.
    pub response: Option<RecordedResponse>,
}

/// One received body chunk.
#[derive(Clone, PartialEq, Eq)]
pub struct Frame {
    /// Microseconds from the arrival of the response head to this chunk.
    pub offset_us: u64,
    /// The chunk bytes.
    pub bytes: Bytes,
}

// Manual: frame bytes are upstream content and never printed.
impl fmt::Debug for Frame {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Frame")
            .field("offset_us", &self.offset_us)
            .field("len", &self.bytes.len())
            .finish()
    }
}

/// Serializes frames as repeated `offset_us: u64 BE`, `len: u32 BE`, `len` bytes.
pub fn encode_frames(frames: &[Frame]) -> Result<Vec<u8>, RecordError> {
    let mut out = Vec::new();
    for frame in frames {
        let len = u32::try_from(frame.bytes.len())
            .map_err(|_| RecordError::Frames("frame longer than u32::MAX bytes"))?;
        out.extend_from_slice(&frame.offset_us.to_be_bytes());
        out.extend_from_slice(&len.to_be_bytes());
        out.extend_from_slice(&frame.bytes);
    }
    Ok(out)
}

/// Parses the format of `encode_frames`.
pub fn decode_frames(data: &[u8]) -> Result<Vec<Frame>, RecordError> {
    let mut frames = Vec::new();
    let mut rest = data;
    while !rest.is_empty() {
        let (head, tail) = rest
            .split_at_checked(FRAME_HEADER_LEN)
            .ok_or(RecordError::Frames("truncated"))?;
        let (offset, len) = head.split_at(8);
        let offset_us = u64::from_be_bytes(
            offset
                .try_into()
                .map_err(|_| RecordError::Frames("bad offset"))?,
        );
        let len = u32::from_be_bytes(
            len.try_into()
                .map_err(|_| RecordError::Frames("bad length"))?,
        );
        let len = usize::try_from(len).map_err(|_| RecordError::Frames("bad length"))?;
        let (bytes, tail) = tail
            .split_at_checked(len)
            .ok_or(RecordError::Frames("truncated"))?;
        frames.push(Frame {
            offset_us,
            bytes: Bytes::copy_from_slice(bytes),
        });
        rest = tail;
    }
    Ok(frames)
}

fn is_sensitive_header(name: &str) -> bool {
    SENSITIVE_HEADERS.contains(&name)
}

fn is_sensitive_query(name: &str) -> bool {
    SENSITIVE_QUERY
        .iter()
        .any(|sensitive| sensitive.eq_ignore_ascii_case(name))
}

fn redact_headers(headers: &http::HeaderMap) -> Vec<(String, String)> {
    let mut pairs: Vec<(String, String)> = headers
        .iter()
        .map(|(name, value)| {
            let shown = if is_sensitive_header(name.as_str()) {
                REDACTED
            } else {
                value.to_str().unwrap_or(NON_UTF8)
            };
            (name.as_str().to_owned(), shown.to_owned())
        })
        .collect();
    pairs.sort();
    pairs
}

fn redact_query(url: &Url) -> Vec<(String, String)> {
    url.query_pairs()
        .map(|(name, value)| {
            let shown = if is_sensitive_query(&name) {
                REDACTED.to_owned()
            } else {
                value.into_owned()
            };
            (name.into_owned(), shown)
        })
        .collect()
}

/// Records the exchanges of the clients it is attached to; cheap to clone.
#[derive(Debug, Clone)]
pub struct ExchangeRecorder {
    dir: Arc<Path>,
}

impl ExchangeRecorder {
    /// A recorder writing into `cfg.dir`.
    pub fn new(cfg: RecordConfig) -> Self {
        Self {
            dir: Arc::from(cfg.dir),
        }
    }

    /// The recording of one attempt, to be passed to `OutboundClient::send_recorded`.
    pub fn attach(&self, attempt: AttemptTag) -> AttemptRecording {
        AttemptRecording {
            dir: Arc::clone(&self.dir),
            tag: attempt,
        }
    }
}

/// The recording of one attempt; consumed by the send it is passed to.
#[derive(Debug)]
pub struct AttemptRecording {
    dir: Arc<Path>,
    tag: AttemptTag,
}

impl AttemptRecording {
    pub(crate) fn request(
        &self,
        method: &http::Method,
        url: &Url,
        headers: &http::HeaderMap,
        body: &[u8],
    ) -> RecordedRequest {
        RecordedRequest {
            method: method.as_str().to_owned(),
            path: url.path().to_owned(),
            query: redact_query(url),
            headers: redact_headers(headers),
            body: RecordedBody::canonical(body),
        }
    }

    fn stem(&self) -> String {
        format!(
            "exchange-{}-{}",
            self.tag.request_id, self.tag.attempt_index
        )
    }

    fn write_record(
        &self,
        request: RecordedRequest,
        response: Option<RecordedResponse>,
    ) -> Result<(), RecordError> {
        let record = ExchangeRecord {
            request_id: self.tag.request_id.to_string(),
            attempt_index: self.tag.attempt_index,
            deployment: self.tag.deployment.to_string(),
            request,
            response,
        };
        std::fs::create_dir_all(&self.dir)?;
        let path = self.dir.join(format!("{}.json", self.stem()));
        std::fs::write(path, serde_json::to_vec_pretty(&record)?)?;
        Ok(())
    }

    /// The attempt failed before any response head arrived.
    pub(crate) fn no_response(self, request: RecordedRequest) -> Result<(), RecordError> {
        self.write_record(request, None)
    }

    /// Writes the exchange head and returns the recorder of the body frames.
    pub(crate) fn response_head(
        self,
        request: RecordedRequest,
        status: http::StatusCode,
        headers: &http::HeaderMap,
    ) -> Result<FrameRecorder, RecordError> {
        let response = RecordedResponse {
            status: status.as_u16(),
            headers: redact_headers(headers),
        };
        self.write_record(request, Some(response))?;
        Ok(FrameRecorder {
            path: self.dir.join(format!("{}.frames", self.stem())),
            started: Instant::now(),
            frames: Vec::new(),
            written: false,
        })
    }
}

/// Collects the body chunks of one response and writes them once the body ends, or when it is
/// dropped unfinished (a cancelled stream keeps the frames it received).
pub(crate) struct FrameRecorder {
    path: PathBuf,
    started: Instant,
    frames: Vec<Frame>,
    written: bool,
}

// Manual: frame bytes are upstream content and never printed.
impl fmt::Debug for FrameRecorder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FrameRecorder")
            .field("frames", &self.frames.len())
            .field("written", &self.written)
            .finish_non_exhaustive()
    }
}

impl FrameRecorder {
    pub(crate) fn push(&mut self, chunk: &Bytes) {
        let offset_us = u64::try_from(self.started.elapsed().as_micros()).unwrap_or(u64::MAX);
        self.frames.push(Frame {
            offset_us,
            bytes: chunk.clone(),
        });
    }

    pub(crate) fn finish(mut self) -> Result<(), RecordError> {
        self.write()
    }

    fn write(&mut self) -> Result<(), RecordError> {
        self.written = true;
        std::fs::write(&self.path, encode_frames(&self.frames)?)?;
        Ok(())
    }
}

impl Drop for FrameRecorder {
    fn drop(&mut self) {
        if self.written {
            return;
        }
        if let Err(err) = self.write() {
            tracing::error!(error = %err, "exchange frames were not written");
        }
    }
}

pub(crate) fn record_failure(err: &RecordError) -> HttpError {
    HttpError::Request(format!("exchange recording failed: {err}"))
}

/// Passes `inner` through while recording each chunk; the frames are written when the body
/// ends. A write failure is the last item.
pub(crate) fn tee_frames<S>(
    inner: S,
    recorder: Option<FrameRecorder>,
) -> impl Stream<Item = Result<Bytes, HttpError>> + Send
where
    S: Stream<Item = Result<Bytes, HttpError>> + Send,
{
    stream::unfold(
        (Box::pin(inner), recorder, false),
        |(mut inner, mut recorder, ended)| async move {
            if ended {
                return None;
            }
            match inner.next().await {
                Some(Ok(chunk)) => {
                    if let Some(recorder) = recorder.as_mut() {
                        recorder.push(&chunk);
                    }
                    Some((Ok(chunk), (inner, recorder, false)))
                }
                Some(Err(err)) => {
                    if let Some(Err(write_err)) = recorder.take().map(FrameRecorder::finish) {
                        tracing::error!(error = %write_err, "exchange frames were not written");
                    }
                    Some((Err(err), (inner, None, true)))
                }
                None => match recorder.take().map(FrameRecorder::finish) {
                    Some(Err(write_err)) => {
                        Some((Err(record_failure(&write_err)), (inner, None, true)))
                    }
                    Some(Ok(())) | None => None,
                },
            }
        },
    )
}
