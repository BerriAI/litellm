//! A `multipart/form-data` request body built in memory (RFC 7578), the one writer the adapters
//! share. A name, file name or content type from a client never reaches a header unescaped.

use bytes::{BufMut, Bytes, BytesMut};
use futures_util::StreamExt;
use futures_util::stream;
use http::HeaderValue;
use litellm_domain::router::UpstreamErrorClass;
use litellm_infra_http::UploadSource;
use litellm_ports::provider::{UploadPart, UpstreamError};
use serde::Serialize;
use serde_json::Value;

use crate::exchange::{refused, sent_failure};

const OCTET_STREAM: &str = "application/octet-stream";

/// The largest multipart request body an adapter assembles (OpenAI's file size limit).
pub const MAX_UPLOAD_BYTES: usize = 512 * 1024 * 1024;

/// One file part read whole.
#[derive(Debug, Clone)]
pub struct FilePart {
    pub field: String,
    pub filename: Option<String>,
    pub content_type: Option<String>,
    pub data: Bytes,
}

pub struct Form {
    boundary: String,
    body: BytesMut,
}

fn quoted(value: &str) -> String {
    value
        .chars()
        .map(|c| match c {
            '"' => "%22".to_owned(),
            '\r' => "%0D".to_owned(),
            '\n' => "%0A".to_owned(),
            other => other.to_string(),
        })
        .collect()
}

fn scalar(value: &Value) -> Option<String> {
    match value {
        Value::Null => None,
        Value::String(text) => Some(text.clone()),
        other => Some(other.to_string()),
    }
}

fn file_head(
    boundary: &str,
    field: &str,
    filename: Option<&str>,
    content_type: Option<&str>,
) -> String {
    let content_type = content_type
        .filter(|ct| HeaderValue::from_str(ct).is_ok())
        .unwrap_or(OCTET_STREAM);
    format!(
        "--{boundary}\r\nContent-Disposition: form-data; name=\"{}\"; filename=\"{}\"\r\nContent-Type: {content_type}\r\n\r\n",
        quoted(field),
        quoted(filename.unwrap_or("file"))
    )
}

impl Form {
    /// `boundary` must be unique per request; it is made of the characters of an id.
    pub fn new(boundary: &str) -> Form {
        Form {
            boundary: boundary.to_owned(),
            body: BytesMut::new(),
        }
    }

    fn part_head(&mut self, disposition: &str) {
        self.body.put_slice(b"--");
        self.body.put_slice(self.boundary.as_bytes());
        self.body.put_slice(b"\r\nContent-Disposition: form-data; ");
        self.body.put_slice(disposition.as_bytes());
    }

    pub fn text(mut self, name: &str, value: &str) -> Form {
        self.part_head(&format!("name=\"{}\"\r\n\r\n", quoted(name)));
        self.body.put_slice(value.as_bytes());
        self.body.put_slice(b"\r\n");
        self
    }

    pub fn file(mut self, part: &FilePart) -> Form {
        let head = file_head(
            &self.boundary,
            &part.field,
            part.filename.as_deref(),
            part.content_type.as_deref(),
        );
        self.body.put_slice(head.as_bytes());
        self.body.put_slice(&part.data);
        self.body.put_slice(b"\r\n");
        self
    }

    /// The text fields of `fields`, a JSON object: a scalar is one field, an array is one
    /// `name[]` field per element, an object is its JSON text, and `null` is left out.
    pub fn fields<T: Serialize>(mut self, fields: &T) -> Result<Form, serde_json::Error> {
        let Value::Object(map) = serde_json::to_value(fields)? else {
            return Err(serde::ser::Error::custom("the fields are not an object"));
        };
        for (name, value) in &map {
            match value {
                Value::Array(items) => {
                    let array_name = format!("{name}[]");
                    for item in items {
                        if let Some(text) = scalar(item) {
                            self = self.text(&array_name, &text);
                        }
                    }
                }
                other => {
                    if let Some(text) = scalar(other) {
                        self = self.text(name, &text);
                    }
                }
            }
        }
        Ok(self)
    }

    /// The `Content-Type` header value and the body as a stream: the text fields, then each file
    /// part as it arrives. A part whose field is not in `allowed` is refused before anything is sent.
    pub fn finish_streaming(
        self,
        files: Vec<UploadPart>,
        allowed: &[&str],
    ) -> Result<(HeaderValue, UploadSource), UpstreamError> {
        if files
            .iter()
            .any(|part| !allowed.contains(&part.field.as_str()))
        {
            return Err(refused(UpstreamErrorClass::BadRequest));
        }
        let content_type =
            HeaderValue::from_str(&format!("multipart/form-data; boundary={}", self.boundary))
                .map_err(|_| refused(UpstreamErrorClass::Server))?;
        let once = |bytes: Bytes| stream::once(std::future::ready(Ok(bytes))).boxed();
        let mut parts: Vec<UploadSource> = vec![once(self.body.freeze())];
        for part in files {
            let head = file_head(
                &self.boundary,
                &part.field,
                part.filename.as_deref(),
                part.content_type.as_deref(),
            );
            parts.push(once(Bytes::from(head)));
            parts.push(part.body);
            parts.push(once(Bytes::from_static(b"\r\n")));
        }
        parts.push(once(Bytes::from(format!("--{}--\r\n", self.boundary))));
        Ok((content_type, stream::iter(parts).flatten().boxed()))
    }

    /// The `Content-Type` header value and the body.
    pub fn finish(mut self) -> Result<(HeaderValue, Bytes), UpstreamError> {
        self.body.put_slice(b"--");
        self.body.put_slice(self.boundary.as_bytes());
        self.body.put_slice(b"--\r\n");
        let content_type =
            HeaderValue::from_str(&format!("multipart/form-data; boundary={}", self.boundary))
                .map_err(|_| refused(UpstreamErrorClass::Server))?;
        Ok((content_type, self.body.freeze()))
    }
}

/// Reads every file part whole. A part whose field is not in `allowed`, or a request larger than
/// `max_total` bytes, is refused before anything is sent.
pub async fn read_parts(
    parts: Vec<UploadPart>,
    allowed: &[&str],
    max_total: usize,
) -> Result<Vec<FilePart>, UpstreamError> {
    let mut total = 0usize;
    let mut read = Vec::with_capacity(parts.len());
    for part in parts {
        if !allowed.contains(&part.field.as_str()) {
            return Err(refused(UpstreamErrorClass::BadRequest));
        }
        let mut data = BytesMut::new();
        let mut body = part.body;
        while let Some(chunk) = body.next().await {
            let chunk = chunk.map_err(|_| sent_failure(UpstreamErrorClass::Connection))?;
            total = total.saturating_add(chunk.len());
            if total > max_total {
                return Err(refused(UpstreamErrorClass::BadRequest));
            }
            data.put_slice(&chunk);
        }
        read.push(FilePart {
            field: part.field,
            filename: part.filename,
            content_type: part.content_type,
            data: data.freeze(),
        });
    }
    Ok(read)
}

/// The bare ISO 639-1 codes a transcription `language` commonly carries, with the BCP-47 tag speech
/// APIs take for each (reference `BARE_ISO_639_1_TO_BCP47`,
/// `litellm/litellm_core_utils/audio_utils/utils.py`).
const BARE_LANGUAGES: [(&str, &str); 12] = [
    ("en", "en-US"),
    ("es", "es-ES"),
    ("de", "de-DE"),
    ("fr", "fr-FR"),
    ("it", "it-IT"),
    ("pt", "pt-BR"),
    ("ja", "ja-JP"),
    ("ko", "ko-KR"),
    ("zh", "zh-CN"),
    ("ru", "ru-RU"),
    ("hi", "hi-IN"),
    ("ar", "ar-SA"),
];

/// A transcription `language` as a BCP-47 tag: a region-qualified tag is kept, a listed bare code
/// becomes its tag, and anything else is sent as it is for the upstream to judge.
pub fn bcp47_language(language: &str) -> String {
    if language.contains('-') {
        return language.to_owned();
    }
    let lowered = language.to_ascii_lowercase();
    BARE_LANGUAGES
        .iter()
        .find(|(bare, _)| *bare == lowered)
        .map_or_else(|| language.to_owned(), |(_, tag)| (*tag).to_owned())
}
