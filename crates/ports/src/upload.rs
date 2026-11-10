//! Streaming multipart uploads (design §8.18.2). The parser is injected: the application layer
//! only sees these contracts, `infra-http` holds the implementation. A file part is never held
//! whole and never touches the disk, it travels through a bounded channel of
//! [`CHANNEL_CHUNKS`] chunks of at most [`CHUNK_BYTES`] bytes.

use std::pin::Pin;
use std::task::{Context, Poll};
use std::time::Duration;

use bytes::Bytes;
use futures_util::Stream;
use futures_util::future::BoxFuture;
use http::HeaderMap;
use tokio::sync::mpsc;

/// Chunks a file part may have in flight between the parser and its consumer.
pub const CHANNEL_CHUNKS: usize = 8;
/// Largest chunk of a file part.
pub const CHUNK_BYTES: usize = 256 * 1024;
/// All text fields of one request together (design §8.18.2).
pub const TEXT_FIELDS_BYTES: usize = 64 * 1024;

/// Why the request body could not be read any further.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum BodyError {
    #[error("the request body could not be read")]
    Read,
}

pub type BodyStream = Pin<Box<dyn Stream<Item = Result<Bytes, BodyError>> + Send>>;

/// What one upload may carry. Every bound is enforced while the bytes arrive; the first byte past
/// a bound ends the read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UploadLimits {
    /// The whole body, multipart framing included.
    pub max_body_bytes: u64,
    /// One file part.
    pub max_file_bytes: u64,
    /// All text fields together.
    pub max_text_bytes: usize,
    /// Parts of any kind.
    pub max_parts: usize,
    pub max_files: usize,
    /// Longest the body may stay silent.
    pub idle_timeout: Duration,
    /// Longest the whole body may take to arrive.
    pub total_timeout: Duration,
    /// The only names a text part may have.
    pub text_fields: &'static [&'static str],
    /// The only names a file part may have.
    pub file_fields: &'static [&'static str],
}

/// Why an upload was refused. The messages carry nothing the client sent.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum UploadError {
    #[error("the upload exceeds the limit of {limit_bytes} bytes")]
    TooLarge { limit_bytes: u64 },
    #[error("the text fields exceed the limit of {limit_bytes} bytes")]
    TextTooLarge { limit_bytes: usize },
    #[error("the upload has more than {limit} parts")]
    TooManyParts { limit: usize },
    #[error("the upload has more than {limit} files")]
    TooManyFiles { limit: usize },
    #[error("the upload did not arrive in time")]
    Timeout,
    #[error("the body is not a well-formed multipart/form-data upload")]
    Malformed,
    #[error("the upload has a part that is not accepted here")]
    PartNotAllowed,
    #[error("text fields must come before the file")]
    OutOfOrder,
    #[error("the file type is not supported")]
    UnsupportedMedia,
    #[error("the request body could not be read")]
    Read,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TextField {
    pub name: String,
    pub value: String,
}

/// The text fields that precede the file, in the order they arrived.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TextFields(pub Vec<TextField>);

impl TextFields {
    /// The value of the first field called `name`.
    pub fn get(&self, name: &str) -> Option<&str> {
        self.0
            .iter()
            .find(|field| field.name == name)
            .map(|field| field.value.as_str())
    }

    pub fn all<'a>(&'a self, name: &'a str) -> impl Iterator<Item = &'a str> {
        self.0
            .iter()
            .filter(move |field| field.name == name)
            .map(|field| field.value.as_str())
    }
}

/// The body of one file part: the bytes as they arrive, then the end of the part or the error that
/// ended it.
pub struct FileBody {
    rx: mpsc::Receiver<Result<Bytes, UploadError>>,
}

/// The writing end of a [`FileBody`].
#[derive(Clone)]
pub struct FileSink {
    tx: mpsc::Sender<Result<Bytes, UploadError>>,
}

impl FileBody {
    pub fn channel() -> (FileSink, FileBody) {
        let (tx, rx) = mpsc::channel(CHANNEL_CHUNKS);
        (FileSink { tx }, FileBody { rx })
    }
}

impl FileSink {
    /// Waits for room in the channel; `false` when the reading end is gone.
    pub async fn send(&self, item: Result<Bytes, UploadError>) -> bool {
        self.tx.send(item).await.is_ok()
    }
}

impl Stream for FileBody {
    type Item = Result<Bytes, UploadError>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.rx.poll_recv(cx)
    }
}

impl std::fmt::Debug for FileBody {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FileBody").finish_non_exhaustive()
    }
}

/// One file part, its names exactly as the client sent them. Nothing here is trusted: the
/// application validates the names and the type before it uses them.
#[derive(Debug)]
pub struct FilePart {
    pub name: String,
    pub filename: Option<String>,
    pub content_type: Option<String>,
    pub body: FileBody,
}

pub trait UploadSource: Send {
    /// Reads the text parts that precede the first file part, at most `limit` bytes of them.
    fn next_text_fields(&mut self, limit: usize) -> BoxFuture<'_, Result<TextFields, UploadError>>;

    /// The next file part, once its predecessor's body has been read to its end; `None` at the
    /// end of the upload.
    fn next_file_part(&mut self) -> BoxFuture<'_, Result<Option<FilePart>, UploadError>>;
}

pub trait UploadParser: Send + Sync {
    /// Starts reading `body` as the multipart upload `headers` announce. A declared
    /// `Content-Length` over the limit is refused before a byte is read; the limit itself is
    /// enforced on the bytes that arrive.
    fn parse<'a>(
        &'a self,
        headers: &'a HeaderMap,
        body: BodyStream,
        limits: UploadLimits,
    ) -> BoxFuture<'a, Result<Box<dyn UploadSource>, UploadError>>;
}
