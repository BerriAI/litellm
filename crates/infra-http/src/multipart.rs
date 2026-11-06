//! The `multer` implementation of [`UploadParser`] (design §8.18.2). The body is read as it
//! arrives: a guard on the byte stream enforces the total size, the idle and total time and the
//! size of the part headers, the driver enforces the part names, counts and per-part sizes. A
//! file part leaves through a bounded channel and is never held whole or written to disk.

use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::task::{Context, Poll};
use std::time::Duration;

use bytes::Bytes;
use futures_util::future::BoxFuture;
use futures_util::{Stream, StreamExt};
use http::{HeaderMap, header};
use litellm_ports::upload::{
    BodyStream, CHUNK_BYTES, FileBody, FilePart, FileSink, TextField, TextFields, UploadError,
    UploadLimits, UploadParser, UploadSource,
};
use tokio::sync::mpsc;
use tokio::time::{Instant, Sleep};

/// Bytes the framing of one part may take before its header ends.
const HEADER_BUDGET: u64 = 16 * 1024;
/// What multer's own whole-stream limit exceeds the guard's by, so that the guard answers first.
const PARSER_SLACK: u64 = 1024 * 1024;

#[derive(Debug, Clone, Copy, thiserror::Error)]
enum Fault {
    #[error("body over the limit")]
    TooLarge(u64),
    #[error("body too slow")]
    Timeout,
    #[error("body unreadable")]
    Read,
    #[error("part header over the limit")]
    Header,
}

/// What the guard and the driver share: whether the parser is between a part's start and the end
/// of its header, and how many bytes it has pulled since the first chunk of the phase.
#[derive(Default)]
struct Phase {
    in_header: AtomicBool,
    first_pulled: AtomicBool,
    header_bytes: AtomicU64,
}

impl Phase {
    fn header(&self) {
        self.header_bytes.store(0, Ordering::Release);
        self.first_pulled.store(false, Ordering::Release);
        self.in_header.store(true, Ordering::Release);
    }

    fn body(&self) {
        self.in_header.store(false, Ordering::Release);
    }

    fn pulled(&self, bytes: u64) {
        if !self.in_header.load(Ordering::Acquire) {
            return;
        }
        if self.first_pulled.swap(true, Ordering::AcqRel) {
            self.header_bytes.fetch_add(bytes, Ordering::AcqRel);
        }
    }

    fn header_exhausted(&self) -> bool {
        self.in_header.load(Ordering::Acquire)
            && self.header_bytes.load(Ordering::Acquire) >= HEADER_BUDGET
    }
}

/// The request body with its bounds: it ends with a [`Fault`] at the first byte over the limit, at
/// the first silence longer than the idle time and when the total time has run out.
struct Guard {
    inner: BodyStream,
    read: u64,
    max: u64,
    idle: Duration,
    idle_timer: Pin<Box<Sleep>>,
    deadline: Pin<Box<Sleep>>,
    phase: Arc<Phase>,
    finished: bool,
    /// multer pulls until the source is pending, so one chunk per poll round keeps it from reading ahead.
    yielded: bool,
}

impl Guard {
    fn new(inner: BodyStream, limits: &UploadLimits, phase: Arc<Phase>) -> Guard {
        Guard {
            inner,
            read: 0,
            max: limits.max_body_bytes,
            idle: limits.idle_timeout,
            idle_timer: Box::pin(tokio::time::sleep(limits.idle_timeout)),
            deadline: Box::pin(tokio::time::sleep(limits.total_timeout)),
            phase,
            finished: false,
            yielded: false,
        }
    }

    fn fail(&mut self, fault: Fault) -> Poll<Option<Result<Bytes, Fault>>> {
        self.finished = true;
        Poll::Ready(Some(Err(fault)))
    }
}

impl Stream for Guard {
    type Item = Result<Bytes, Fault>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        if self.finished {
            return Poll::Ready(None);
        }
        if self.yielded {
            self.yielded = false;
            cx.waker().wake_by_ref();
            return Poll::Pending;
        }
        if self.phase.header_exhausted() {
            return self.fail(Fault::Header);
        }
        match self.inner.poll_next_unpin(cx) {
            Poll::Ready(Some(Ok(chunk))) => {
                let len = u64::try_from(chunk.len()).unwrap_or(u64::MAX);
                self.read = self.read.saturating_add(len);
                if self.read > self.max {
                    let max = self.max;
                    return self.fail(Fault::TooLarge(max));
                }
                self.phase.pulled(len);
                let next_idle = Instant::now() + self.idle;
                self.idle_timer.as_mut().reset(next_idle);
                self.yielded = true;
                Poll::Ready(Some(Ok(chunk)))
            }
            Poll::Ready(Some(Err(_))) => self.fail(Fault::Read),
            Poll::Ready(None) => {
                self.finished = true;
                Poll::Ready(None)
            }
            Poll::Pending => {
                if self.deadline.as_mut().poll(cx).is_ready()
                    || self.idle_timer.as_mut().poll(cx).is_ready()
                {
                    return self.fail(Fault::Timeout);
                }
                Poll::Pending
            }
        }
    }
}

enum Event {
    Fields(TextFields),
    File(FilePart),
    Failed(UploadError),
}

pub struct MultipartUploadParser;

impl UploadParser for MultipartUploadParser {
    fn parse<'a>(
        &'a self,
        headers: &'a HeaderMap,
        body: BodyStream,
        limits: UploadLimits,
    ) -> BoxFuture<'a, Result<Box<dyn UploadSource>, UploadError>> {
        Box::pin(async move {
            let boundary = boundary_of(headers)?;
            if let Some(declared) = declared_length(headers)?
                && declared > limits.max_body_bytes
            {
                return Err(UploadError::TooLarge {
                    limit_bytes: limits.max_body_bytes,
                });
            }
            let phase = Arc::new(Phase::default());
            phase.header();
            let guard = Guard::new(body, &limits, Arc::clone(&phase));
            let constraints = multer::Constraints::new().size_limit(
                multer::SizeLimit::new()
                    .whole_stream(limits.max_body_bytes.saturating_add(PARSER_SLACK)),
            );
            let multipart = multer::Multipart::with_constraints(guard, boundary, constraints);
            let (events, receiver) = mpsc::channel(1);
            tokio::spawn(drive(multipart, limits, phase, events));
            Ok(Box::new(Source {
                events: receiver,
                fields: None,
            }) as Box<dyn UploadSource>)
        })
    }
}

fn boundary_of(headers: &HeaderMap) -> Result<String, UploadError> {
    let mut values = headers.get_all(header::CONTENT_TYPE).iter();
    let (Some(value), None) = (values.next(), values.next()) else {
        return Err(UploadError::Malformed);
    };
    let text = value.to_str().map_err(|_| UploadError::Malformed)?;
    multer::parse_boundary(text).map_err(|_| UploadError::Malformed)
}

fn declared_length(headers: &HeaderMap) -> Result<Option<u64>, UploadError> {
    let mut values = headers.get_all(header::CONTENT_LENGTH).iter();
    let Some(value) = values.next() else {
        return Ok(None);
    };
    if values.next().is_some() {
        return Err(UploadError::Malformed);
    }
    value
        .to_str()
        .ok()
        .and_then(|text| text.parse::<u64>().ok())
        .map(Some)
        .ok_or(UploadError::Malformed)
}

struct Source {
    events: mpsc::Receiver<Event>,
    fields: Option<TextFields>,
}

impl UploadSource for Source {
    fn next_text_fields(&mut self, limit: usize) -> BoxFuture<'_, Result<TextFields, UploadError>> {
        Box::pin(async move {
            let fields = match self.fields.take() {
                Some(fields) => fields,
                None => match self.events.recv().await {
                    Some(Event::Fields(fields)) => fields,
                    Some(Event::Failed(error)) => return Err(error),
                    Some(Event::File(_)) | None => return Err(UploadError::Read),
                },
            };
            let size: usize = fields
                .0
                .iter()
                .map(|field| field.name.len() + field.value.len())
                .sum();
            if size > limit {
                return Err(UploadError::TextTooLarge { limit_bytes: limit });
            }
            Ok(fields)
        })
    }

    fn next_file_part(&mut self) -> BoxFuture<'_, Result<Option<FilePart>, UploadError>> {
        Box::pin(async move {
            loop {
                match self.events.recv().await {
                    Some(Event::Fields(fields)) => self.fields = Some(fields),
                    Some(Event::File(part)) => return Ok(Some(part)),
                    Some(Event::Failed(error)) => return Err(error),
                    None => return Ok(None),
                }
            }
        })
    }
}

fn mapped(error: &multer::Error) -> UploadError {
    match error {
        multer::Error::StreamReadFailed(source) => match source.downcast_ref::<Fault>() {
            Some(Fault::TooLarge(limit)) => UploadError::TooLarge {
                limit_bytes: *limit,
            },
            Some(Fault::Timeout) => UploadError::Timeout,
            Some(Fault::Read) => UploadError::Read,
            Some(Fault::Header) | None => UploadError::Malformed,
        },
        multer::Error::StreamSizeExceeded { limit } => UploadError::TooLarge {
            limit_bytes: *limit,
        },
        _ => UploadError::Malformed,
    }
}

/// Reads the upload and reports to the consumer; a consumer that has gone ends the read.
async fn drive(
    mut multipart: multer::Multipart<'static>,
    limits: UploadLimits,
    phase: Arc<Phase>,
    events: mpsc::Sender<Event>,
) {
    if let Err(error) = run(&mut multipart, &limits, &phase, &events).await {
        if events.send(Event::Failed(error)).await.is_err() {
            tracing::debug!(event = "upload_consumer_gone", ?error);
        }
    }
}

struct Tally {
    parts: usize,
    files: usize,
    text_bytes: usize,
    fields: Vec<TextField>,
    fields_sent: bool,
}

async fn run(
    multipart: &mut multer::Multipart<'static>,
    limits: &UploadLimits,
    phase: &Phase,
    events: &mpsc::Sender<Event>,
) -> Result<(), UploadError> {
    let mut tally = Tally {
        parts: 0,
        files: 0,
        text_bytes: 0,
        fields: Vec::new(),
        fields_sent: false,
    };
    loop {
        phase.header();
        let Some(field) = multipart.next_field().await.map_err(|e| mapped(&e))? else {
            break;
        };
        phase.body();
        tally.parts += 1;
        if tally.parts > limits.max_parts {
            return Err(UploadError::TooManyParts {
                limit: limits.max_parts,
            });
        }
        let name = field
            .name()
            .map(str::to_owned)
            .ok_or(UploadError::PartNotAllowed)?;
        let keep_going = match field.file_name().map(str::to_owned) {
            Some(filename) => file_part(field, name, filename, limits, &mut tally, events).await?,
            None => {
                text_part(field, name, limits, &mut tally).await?;
                true
            }
        };
        if !keep_going {
            return Ok(());
        }
    }
    send_fields(&mut tally, events).await.map(|_| ())
}

async fn send_fields(tally: &mut Tally, events: &mpsc::Sender<Event>) -> Result<bool, UploadError> {
    if tally.fields_sent {
        return Ok(true);
    }
    tally.fields_sent = true;
    let fields = TextFields(std::mem::take(&mut tally.fields));
    Ok(events.send(Event::Fields(fields)).await.is_ok())
}

async fn text_part(
    mut field: multer::Field<'static>,
    name: String,
    limits: &UploadLimits,
    tally: &mut Tally,
) -> Result<(), UploadError> {
    if !limits.text_fields.contains(&name.as_str()) {
        return Err(UploadError::PartNotAllowed);
    }
    if tally.files > 0 {
        return Err(UploadError::OutOfOrder);
    }
    let mut value: Vec<u8> = Vec::new();
    tally.text_bytes = tally.text_bytes.saturating_add(name.len());
    while let Some(chunk) = field.chunk().await.map_err(|e| mapped(&e))? {
        tally.text_bytes = tally.text_bytes.saturating_add(chunk.len());
        if tally.text_bytes > limits.max_text_bytes {
            return Err(UploadError::TextTooLarge {
                limit_bytes: limits.max_text_bytes,
            });
        }
        value.extend_from_slice(&chunk);
    }
    let value = String::from_utf8(value).map_err(|_| UploadError::Malformed)?;
    tally.fields.push(TextField { name, value });
    Ok(())
}

/// Streams one file part to the consumer; `false` when the consumer has gone and the read must
/// stop.
async fn file_part(
    mut field: multer::Field<'static>,
    name: String,
    filename: String,
    limits: &UploadLimits,
    tally: &mut Tally,
    events: &mpsc::Sender<Event>,
) -> Result<bool, UploadError> {
    if !limits.file_fields.contains(&name.as_str()) {
        return Err(UploadError::PartNotAllowed);
    }
    tally.files += 1;
    if tally.files > limits.max_files {
        return Err(UploadError::TooManyFiles {
            limit: limits.max_files,
        });
    }
    if !send_fields(tally, events).await? {
        return Ok(false);
    }
    let (sink, body) = FileBody::channel();
    let part = FilePart {
        name,
        filename: Some(filename),
        content_type: field.content_type().map(ToString::to_string),
        body,
    };
    if events.send(Event::File(part)).await.is_err() {
        return Ok(false);
    }
    match stream_body(&mut field, limits.max_file_bytes, &sink).await {
        Ok(delivered) => Ok(delivered),
        Err(error) => {
            if !sink.send(Err(error)).await {
                tracing::debug!(event = "upload_consumer_gone", ?error);
            }
            Err(error)
        }
    }
}

async fn stream_body(
    field: &mut multer::Field<'static>,
    max_file_bytes: u64,
    sink: &FileSink,
) -> Result<bool, UploadError> {
    let mut sent: u64 = 0;
    while let Some(mut chunk) = field.chunk().await.map_err(|e| mapped(&e))? {
        let len = u64::try_from(chunk.len()).unwrap_or(u64::MAX);
        sent = sent.saturating_add(len);
        if sent > max_file_bytes {
            return Err(UploadError::TooLarge {
                limit_bytes: max_file_bytes,
            });
        }
        while !chunk.is_empty() {
            let piece = chunk.split_to(chunk.len().min(CHUNK_BYTES));
            if !sink.send(Ok(piece)).await {
                return Ok(false);
            }
        }
    }
    Ok(true)
}
