//! Exchange recording (§11, adr_010 §3): the exact outbound request and the raw upstream
//! response of every attempt, redacted at capture so a secret never reaches a file, a log line
//! or a `Debug` output. Each send writes `exchange-<request_id>-<attempt_index>-<sequence>.json`
//! (request and response head) and `.frames` (every received body chunk with its arrival offset).
//! `sequence` is the position of the send among those of the same request and attempt (the polls
//! of a job, the sends of a hedge): the first free number is claimed with `create_new`, so an
//! earlier exchange is never overwritten and names sort in send order.

use std::fmt;
use std::fs::OpenOptions;
use std::io::{ErrorKind, Write};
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

/// Header names whose values are credentials or account identifiers (lowercase). A header value
/// an adapter marked sensitive (`HeaderValue::set_sensitive`) is redacted whatever its name, so a
/// credential header a deployment names itself never reaches a recording.
const SENSITIVE_HEADERS: [&str; 13] = [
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
    "anthropic-organization-id",
];

/// Names whose values are credentials in a form or multipart body (compared case-insensitively);
/// a URL query is redacted by allowlist instead (`PLAIN_QUERY`).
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

/// URL query parameter names recorded verbatim (compared case-insensitively). Every other query
/// value is redacted: a credential a deployment sends under a name of its own never reaches a
/// recording, so adding a name here is the only way a query value is kept.
const PLAIN_QUERY: [&str; 12] = [
    "model",
    "api-version",
    "alt",
    "version",
    "uploadType",
    "limit",
    "cursor",
    "pageToken",
    "maxResults",
    "start_time",
    "end_time",
    "bucket_width",
];

/// Form and multipart field names redacted besides the query names (compared case-insensitively).
const SENSITIVE_FORM_EXTRA: [&str; 4] = ["client_secret", "refresh_token", "assertion", "password"];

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
    /// Decoded query parameters in order; every value but those of `PLAIN_QUERY` redacted.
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

/// Contents of `exchange-<request_id>-<attempt_index>-<sequence>.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExchangeRecord {
    /// Gateway request id.
    pub request_id: String,
    /// Position of the attempt in the request's attempt sequence.
    pub attempt_index: u32,
    /// Position of this send among the sends of the same request and attempt; a record written
    /// before sequences existed reads as 0.
    #[serde(default)]
    pub sequence: u32,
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

fn is_plain_query(name: &str) -> bool {
    PLAIN_QUERY
        .iter()
        .any(|plain| plain.eq_ignore_ascii_case(name))
}

fn redact_headers(headers: &http::HeaderMap) -> Vec<(String, String)> {
    let mut pairs: Vec<(String, String)> = headers
        .iter()
        .map(|(name, value)| {
            let shown = if value.is_sensitive() || is_sensitive_header(name.as_str()) {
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
            let shown = if is_plain_query(&name) {
                value.into_owned()
            } else {
                REDACTED.to_owned()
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
        let content_type = headers
            .get(http::header::CONTENT_TYPE)
            .and_then(|value| value.to_str().ok());
        RecordedRequest {
            method: method.as_str().to_owned(),
            path: url.path().to_owned(),
            query: redact_query(url),
            headers: redact_headers(headers),
            body: RecordedBody::canonical(&redact_body(content_type, body)),
        }
    }

    fn stem(&self, sequence: u32) -> String {
        format!(
            "exchange-{}-{}-{sequence:06}",
            self.tag.request_id, self.tag.attempt_index
        )
    }

    /// Claims the first free sequence number of the attempt with `create_new` (so two sends of
    /// one attempt, or a run after a restart, never overwrite each other) and writes the record
    /// into it. Returns the sequence number the exchange got.
    fn write_record(
        &self,
        request: RecordedRequest,
        response: Option<RecordedResponse>,
    ) -> Result<u32, RecordError> {
        std::fs::create_dir_all(&self.dir)?;
        let mut record = ExchangeRecord {
            request_id: self.tag.request_id.to_string(),
            attempt_index: self.tag.attempt_index,
            sequence: 0,
            deployment: self.tag.deployment.to_string(),
            request,
            response,
        };
        for sequence in 0..=u32::MAX {
            let path = self.dir.join(format!("{}.json", self.stem(sequence)));
            let mut file = match OpenOptions::new().write(true).create_new(true).open(path) {
                Ok(file) => file,
                Err(err) if err.kind() == ErrorKind::AlreadyExists => continue,
                Err(err) => return Err(err.into()),
            };
            record.sequence = sequence;
            file.write_all(&serde_json::to_vec_pretty(&record)?)?;
            return Ok(sequence);
        }
        Err(RecordError::Frames("no free exchange sequence number"))
    }

    /// The attempt failed before any response head arrived.
    pub(crate) fn no_response(self, request: RecordedRequest) -> Result<(), RecordError> {
        self.write_record(request, None).map(drop)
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
        let sequence = self.write_record(request, Some(response))?;
        Ok(FrameRecorder {
            path: self.dir.join(format!("{}.frames", self.stem(sequence))),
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

fn is_sensitive_field(name: &str) -> bool {
    is_sensitive_query(name)
        || SENSITIVE_FORM_EXTRA
            .iter()
            .any(|sensitive| sensitive.eq_ignore_ascii_case(name))
}

/// Redacts the credential fields of a form or multipart request body by field name (text parts
/// only; file parts are kept). Any other body is returned unchanged. Capture and replay both
/// apply this before comparing, so a recorded credential never has to match.
pub fn redact_body(content_type: Option<&str>, body: &[u8]) -> Vec<u8> {
    let Some(content_type) = content_type else {
        return body.to_vec();
    };
    let lowered = content_type.to_ascii_lowercase();
    if lowered.starts_with("application/x-www-form-urlencoded") {
        return redact_form(body);
    }
    match multipart_boundary(content_type) {
        Some(boundary) if lowered.starts_with("multipart/form-data") => {
            redact_multipart(body, &boundary)
        }
        _ => body.to_vec(),
    }
}

fn redact_form(body: &[u8]) -> Vec<u8> {
    let mut out = url::form_urlencoded::Serializer::new(String::new());
    for (name, value) in url::form_urlencoded::parse(body) {
        let shown = if is_sensitive_field(&name) {
            REDACTED
        } else {
            &value
        };
        out.append_pair(&name, shown);
    }
    out.finish().into_bytes()
}

fn multipart_boundary(content_type: &str) -> Option<String> {
    content_type.split(';').skip(1).find_map(|param| {
        let (name, value) = param.split_once('=')?;
        name.trim()
            .eq_ignore_ascii_case("boundary")
            .then(|| value.trim().trim_matches('"').to_owned())
    })
}

fn split_on<'a>(bytes: &'a [u8], delimiter: &[u8]) -> Vec<&'a [u8]> {
    let mut parts = Vec::new();
    let mut start = 0;
    let mut at = 0;
    while let Some(window) = bytes.get(at..at + delimiter.len()) {
        if window == delimiter {
            parts.extend(bytes.get(start..at));
            at += delimiter.len();
            start = at;
        } else {
            at += 1;
        }
    }
    parts.extend(bytes.get(start..));
    parts
}

fn redact_multipart(body: &[u8], boundary: &str) -> Vec<u8> {
    let delimiter = format!("--{boundary}").into_bytes();
    let mut out = Vec::with_capacity(body.len());
    for (index, part) in split_on(body, &delimiter).into_iter().enumerate() {
        if index == 0 {
            out.extend_from_slice(part);
        } else {
            out.extend_from_slice(&delimiter);
            out.extend_from_slice(&redact_part(part));
        }
    }
    out
}

/// What a multipart part's `Content-Disposition` header says about the part.
struct Disposition {
    names: Vec<String>,
    extended_name: bool,
    file: bool,
}

/// Header lines of a part with folded continuation lines joined to their header.
fn header_lines(headers: &str) -> Vec<String> {
    let mut lines: Vec<String> = Vec::new();
    for line in headers.split("\r\n") {
        match lines.last_mut() {
            Some(last) if line.starts_with([' ', '\t']) => last.push_str(line),
            _ => lines.push(line.to_owned()),
        }
    }
    lines
}

/// Splits `;`-separated header parameters, keeping `;` inside quoted strings.
fn split_params(value: &str) -> Vec<String> {
    let mut params = vec![String::new()];
    let mut quoted = false;
    let mut escaped = false;
    for c in value.chars() {
        if c == ';' && !quoted {
            params.push(String::new());
            continue;
        }
        if let Some(current) = params.last_mut() {
            current.push(c);
        }
        if escaped {
            escaped = false;
        } else if quoted && c == '\\' {
            escaped = true;
        } else if c == '"' {
            quoted = !quoted;
        }
    }
    params
}

fn unquote(value: &str) -> String {
    let value = value.trim();
    let Some(inner) = value
        .strip_prefix('"')
        .and_then(|rest| rest.strip_suffix('"'))
    else {
        return value.to_owned();
    };
    let mut out = String::with_capacity(inner.len());
    let mut escaped = false;
    for c in inner.chars() {
        if !escaped && c == '\\' {
            escaped = true;
        } else {
            escaped = false;
            out.push(c);
        }
    }
    out
}

fn parse_disposition(headers: &str) -> Disposition {
    let mut parsed = Disposition {
        names: Vec::new(),
        extended_name: false,
        file: false,
    };
    for line in header_lines(headers) {
        let Some((header, value)) = line.split_once(':') else {
            continue;
        };
        if !header.trim().eq_ignore_ascii_case("content-disposition") {
            continue;
        }
        for param in split_params(value).iter().skip(1) {
            let Some((key, val)) = param.split_once('=') else {
                continue;
            };
            match key.trim().to_ascii_lowercase().as_str() {
                "name" => parsed.names.push(unquote(val)),
                "name*" => parsed.extended_name = true,
                "filename" | "filename*" => parsed.file = true,
                _ => {}
            }
        }
    }
    parsed
}

/// One multipart part (`\r\n<headers>\r\n\r\n<content>\r\n`): content is replaced when a name is a
/// credential, even on a file part. Otherwise file parts are kept, and text parts are kept only
/// when the name is resolved (missing or `name*` redacts). A part without a header separator, and
/// an epilogue after the closing `--`, is redacted whole. The failure direction is always redaction.
fn redact_part(part: &[u8]) -> Vec<u8> {
    if part
        .strip_prefix(b"--")
        .is_some_and(|rest| rest.iter().all(u8::is_ascii_whitespace))
    {
        return part.to_vec();
    }
    let Some(split) = part.windows(4).position(|w| w == b"\r\n\r\n") else {
        return redacted_part(&[], part);
    };
    let (Some(headers), Some(content)) = (part.get(..split), part.get(split + 4..)) else {
        return redacted_part(&[], part);
    };
    let disposition = parse_disposition(&String::from_utf8_lossy(headers));
    let sensitive = disposition
        .names
        .iter()
        .any(|name| is_sensitive_field(name));
    let resolved = !disposition.extended_name && !disposition.names.is_empty();
    if !sensitive && (disposition.file || resolved) {
        return part.to_vec();
    }
    redacted_part(&[headers, b"\r\n\r\n"].concat(), content)
}

fn redacted_part(head: &[u8], content: &[u8]) -> Vec<u8> {
    let mut out = head.to_vec();
    out.extend_from_slice(REDACTED.as_bytes());
    if content.ends_with(b"\r\n") {
        out.extend_from_slice(b"\r\n");
    }
    out
}
