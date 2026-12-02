//! `POST /v1/rag/ingest` (design §8.23.8): a document becomes a managed file attached to a managed
//! vector store, and the store's provider chunks and embeds it (the provider ports have no chunk
//! write, and the reference OpenAI ingestion does the same).
//!
//! The document is judged while it arrives: PDF or strictly UTF-8 text only, never the EICAR test
//! file, never more than [`MAX_UPLOAD_BYTES`] (a stream over the cap is refused, not cut). A PDF is
//! buffered up to `[rag] pdf_buffer_limit` and read by the PDF extractor, which also proves it is a
//! document; with `ingest_options.ocr` it is read by an OCR model instead and the text is what is
//! stored. The OCR is another part of the request (`SamePart`), billed like any call. Every store
//! the request names, anywhere in it, must be the caller's own before a byte is read or paid for.

use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use bytes::{Bytes, BytesMut};
use futures_util::StreamExt;
use futures_util::stream::{self, BoxStream};
use http::HeaderMap;
use litellm_domain::billing::UsageOrigin;
use litellm_domain::ids::RequestId;
use litellm_domain::rag::upload::{
    self as rules, EICAR_LEN, MAX_UPLOAD_BYTES, Sniffed, UploadError,
};
use litellm_ports::blob::BlobError;
use litellm_ports::documents::{DocError, PdfExtractor, PdfLimits};
use litellm_ports::media::{DocumentFetcher, FetchError, FetchScope};
use litellm_ports::upload::{BodyError, BodyStream, TEXT_FIELDS_BYTES, UploadParser};
use litellm_protocol::vector_stores::CreateFileRequest;
use litellm_protocol::{Extra, ocr};
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;

use crate::auth::Principal;
use crate::error::AppError;
use crate::identity::api_auth::ApiAuthentication;
use crate::inference::PipelineServices;
use crate::inference::ocr::MAX_DOCUMENT_BYTES;
use crate::resources::files::{ByteUpload, FilesService};
use crate::resources::vector_store_api::VectorStoreResources;
use crate::resources::vector_stores::FileCopier;
use crate::subcall::{SubCallError, SubCallOpts, SubCallParent, SubCallRunner, SubCallShape};
use crate::uploads::{BodyLimits, UploadRoute};

/// The part of the request the OCR is booked under; part 0 is the request's own operation.
const OCR_PART: u32 = 1;
/// The bytes read before the kind of a document is judged.
const HEAD_BYTES: usize = 4096;
const FILE_PURPOSE: &str = "assistants";
/// The keys `ingest_options` may carry.
const OPTION_KEYS: [&str; 3] = ["vector_store", "ocr", "chunking_strategy"];

/// The bounds of an ingest. The stream cap is the design's, not a setting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IngestLimits {
    pub max_bytes: u64,
    pub pdf_buffer_limit: u64,
    pub pdf_max_pages: usize,
    pub pdf_max_chars: usize,
    pub pdf_timeout: Duration,
    pub ocr_timeout: Duration,
}

impl IngestLimits {
    pub fn new(
        pdf_buffer_limit: u64,
        (pdf_max_pages, pdf_max_chars): (usize, usize),
        (pdf_timeout, ocr_timeout): (Duration, Duration),
    ) -> IngestLimits {
        IngestLimits {
            max_bytes: MAX_UPLOAD_BYTES,
            pdf_buffer_limit,
            pdf_max_pages,
            pdf_max_chars,
            pdf_timeout,
            ocr_timeout,
        }
    }
}

/// A document that arrives as a stream.
pub struct UploadedBytes {
    pub filename: String,
    pub content_type: Option<String>,
    pub body: BodyStream,
    pub declared_length: Option<u64>,
}

pub enum IngestSource {
    /// A managed file the caller may use.
    FileId(String),
    /// An address the gateway fetches through the outbound URL policy.
    Url(String),
    Bytes(UploadedBytes),
}

pub struct IngestRequest {
    pub options: Value,
    pub source: IngestSource,
}

/// The request an ingest belongs to.
pub struct IngestCall {
    pub request_id: RequestId,
    pub cancel: CancellationToken,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IngestReply {
    pub id: RequestId,
    pub vector_store_id: String,
    pub file_id: String,
}

/// What `ingest_options` asks for, after the checks.
#[derive(Debug, PartialEq, Eq)]
pub struct Options {
    pub store: String,
    /// Every vector store id the options name, the store included.
    pub store_ids: Vec<String>,
    pub ocr_model: Option<String>,
    pub chunking_strategy: Option<Value>,
}

fn invalid(reason: impl Into<String>) -> AppError {
    AppError::InvalidRequest {
        reason: reason.into(),
    }
}

fn limit_of(bytes: u64) -> usize {
    usize::try_from(bytes).unwrap_or(usize::MAX)
}

fn upload_error(error: UploadError) -> AppError {
    match error {
        UploadError::UnsupportedType => AppError::UnsupportedMediaType,
        UploadError::TooLarge => AppError::PayloadTooLarge {
            limit_bytes: limit_of(MAX_UPLOAD_BYTES),
        },
        other => invalid(other.to_string()),
    }
}

fn collect_store_ids(value: &Value, out: &mut Vec<String>) {
    match value {
        Value::Object(fields) => {
            for (key, inner) in fields {
                if let (true, Value::String(id)) = (key == "vector_store_id", inner)
                    && !out.contains(id)
                {
                    out.push(id.clone());
                }
                collect_store_ids(inner, out);
            }
        }
        Value::Array(items) => items.iter().for_each(|item| collect_store_ids(item, out)),
        _ => {}
    }
}

/// Checks `ingest_options`: only the keys of [`OPTION_KEYS`]; a `vector_store` section that names
/// the store and nothing else (a managed store has no connection to configure, and a credential
/// or connection field is refused by name, never by value); an `ocr` section that names a model.
pub fn options_of(options: &Value) -> Result<Options, AppError> {
    let Value::Object(fields) = options else {
        return Err(invalid("`ingest_options` must be an object"));
    };
    if let Some(key) = fields
        .keys()
        .find(|key| !OPTION_KEYS.contains(&key.as_str()))
    {
        return Err(invalid(format!("`ingest_options.{key}` is not accepted")));
    }
    let section = fields
        .get("vector_store")
        .ok_or_else(|| invalid("`ingest_options` must contain `vector_store`"))?;
    rules::validate_vector_store_options(section).map_err(upload_error)?;
    let Value::Object(section) = section else {
        return Err(invalid("`vector_store` must be an object"));
    };
    if let Some(key) = section.keys().find(|key| *key != "vector_store_id") {
        return Err(invalid(format!(
            "`vector_store.{key}` is not used by a managed vector store"
        )));
    }
    let store = section
        .get("vector_store_id")
        .and_then(Value::as_str)
        .filter(|id| !id.is_empty())
        .ok_or_else(|| invalid("`vector_store.vector_store_id` must be a non-empty string"))?
        .to_owned();
    let ocr_model = match fields.get("ocr") {
        None | Some(Value::Null) => None,
        Some(Value::Object(ocr)) => {
            if let Some(key) = ocr.keys().find(|key| *key != "model") {
                return Err(invalid(format!("`ocr.{key}` is not accepted")));
            }
            let model = ocr
                .get("model")
                .and_then(Value::as_str)
                .filter(|model| !model.is_empty())
                .ok_or_else(|| invalid("`ocr.model` must be a non-empty string"))?;
            Some(model.to_owned())
        }
        Some(_) => return Err(invalid("`ocr` must be an object")),
    };
    let mut store_ids = Vec::new();
    collect_store_ids(options, &mut store_ids);
    Ok(Options {
        store,
        store_ids,
        ocr_model,
        chunking_strategy: fields.get("chunking_strategy").cloned(),
    })
}

/// What an inspected stream was refused for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Refusal {
    Eicar,
    TooLarge,
}

impl From<Refusal> for AppError {
    fn from(refusal: Refusal) -> AppError {
        match refusal {
            Refusal::Eicar => upload_error(UploadError::Eicar),
            Refusal::TooLarge => upload_error(UploadError::TooLarge),
        }
    }
}

struct Inspection {
    source: BodyStream,
    seen: u64,
    max: u64,
    tail: Vec<u8>,
    verdict: Arc<Mutex<Option<Refusal>>>,
    failed: bool,
}

impl Inspection {
    fn refuse(&mut self, refusal: Refusal) -> Option<Result<Bytes, BodyError>> {
        *self.verdict.lock().unwrap_or_else(PoisonError::into_inner) = Some(refusal);
        self.failed = true;
        Some(Err(BodyError::Read))
    }

    /// Counts `chunk` and scans it for the EICAR string, also across the join with the chunk
    /// before it. The first byte past the cap ends the stream with a refusal, nothing is cut.
    fn feed(&mut self, chunk: &Bytes) -> Option<Refusal> {
        let added = u64::try_from(chunk.len()).unwrap_or(u64::MAX);
        self.seen = self.seen.saturating_add(added);
        if self.seen > self.max {
            return Some(Refusal::TooLarge);
        }
        let mut window = std::mem::take(&mut self.tail);
        window.extend_from_slice(chunk);
        if rules::eicar(&window) {
            return Some(Refusal::Eicar);
        }
        let keep = EICAR_LEN.saturating_sub(1).min(window.len());
        self.tail = window.split_off(window.len() - keep);
        None
    }
}

/// `source` as a stream that is refused while it is read: over `max` bytes, or holding the EICAR
/// string. The refusal is left in the returned slot, and the stream ends with a read error so that
/// nothing that was read is taken for a whole document.
pub fn inspected(source: BodyStream, max: u64) -> (BodyStream, Arc<Mutex<Option<Refusal>>>) {
    let verdict = Arc::new(Mutex::new(None));
    let state = Inspection {
        source,
        seen: 0,
        max,
        tail: Vec::new(),
        verdict: Arc::clone(&verdict),
        failed: false,
    };
    let stream = stream::unfold(state, |mut state| async move {
        if state.failed {
            return None;
        }
        let item = match state.source.next().await? {
            Ok(chunk) => match state.feed(&chunk) {
                None => Ok(chunk),
                Some(refusal) => state.refuse(refusal)?,
            },
            Err(error) => {
                state.failed = true;
                Err(error)
            }
        };
        Some((item, state))
    });
    (Box::pin(stream), verdict)
}

/// The first `HEAD_BYTES` of `source` (fewer when it ends sooner) and the whole stream again.
async fn peek(mut source: BodyStream) -> Result<(Vec<u8>, BodyStream), AppError> {
    let mut head = Vec::new();
    let mut held = Vec::new();
    while head.len() < HEAD_BYTES {
        match source.next().await {
            Some(Ok(chunk)) => {
                head.extend_from_slice(&chunk);
                held.push(Ok(chunk));
            }
            Some(Err(_)) => return Err(invalid("the document could not be read")),
            None => break,
        }
    }
    let whole: BodyStream = Box::pin(stream::iter(held).chain(source));
    Ok((head, whole))
}

/// The bytes of `source` when they fit in `limit`; `None` as soon as they do not.
async fn collect_within(mut source: BodyStream, limit: u64) -> Result<Option<Bytes>, AppError> {
    let mut data = BytesMut::new();
    while let Some(chunk) = source.next().await {
        let chunk = chunk.map_err(|_| invalid("the document could not be read"))?;
        let total = u64::try_from(data.len().saturating_add(chunk.len())).unwrap_or(u64::MAX);
        if total > limit {
            return Ok(None);
        }
        data.extend_from_slice(&chunk);
    }
    Ok(Some(data.freeze()))
}

fn once_stream(data: Bytes) -> BodyStream {
    Box::pin(stream::once(std::future::ready(Ok::<Bytes, BodyError>(
        data,
    ))))
}

fn doc_error(error: DocError, limits: &IngestLimits) -> AppError {
    match error {
        DocError::TooLargeForInline => AppError::PdfTooLargeForInlineExtraction {
            limit_bytes: limit_of(limits.pdf_buffer_limit),
        },
        DocError::Malformed => invalid("the PDF is not a readable document"),
        DocError::TooManyPages => invalid("the PDF has more pages than an ingest accepts"),
        DocError::TextTooLong => invalid("the PDF holds more text than an ingest accepts"),
        DocError::Busy => AppError::EdgeRateLimited {
            retry_after: Some(Duration::from_secs(1)),
        },
        DocError::Timeout | DocError::Failed | DocError::Source => {
            AppError::Internal("the PDF could not be read")
        }
    }
}

fn subcall_error(error: SubCallError) -> AppError {
    match error {
        SubCallError::BudgetDenied(failure) => AppError::Admission(failure),
        SubCallError::Upstream(failure) => AppError::Upstream(failure),
        SubCallError::Cancelled => AppError::Cancelled,
        SubCallError::Timeout => AppError::Internal("the OCR timed out"),
        SubCallError::Internal(_) => AppError::Internal("the OCR failed"),
    }
}

/// `name` without its last extension, or `document` when nothing is left.
fn stem_of(name: &str) -> &str {
    let stem = name.rsplit_once('.').map_or(name, |(stem, _)| stem);
    if stem.is_empty() { "document" } else { stem }
}

/// The ingest of documents into managed vector stores, over the services of the call pipeline.
pub struct RagIngest<A: ApiAuthentication> {
    stores: VectorStoreResources<A>,
    files: Arc<FilesService>,
    pdf: Arc<dyn PdfExtractor>,
    fetcher: Arc<dyn DocumentFetcher>,
    runner: SubCallRunner<A>,
    parser: Arc<dyn UploadParser>,
    body_limits: BodyLimits,
    limits: IngestLimits,
}

impl<A: ApiAuthentication + 'static> RagIngest<A> {
    pub fn new(
        svc: Arc<PipelineServices<A>>,
        parts: (Arc<FilesService>, Option<Arc<dyn FileCopier>>),
        extraction: (Arc<dyn PdfExtractor>, Arc<dyn DocumentFetcher>),
        uploads: (Arc<dyn UploadParser>, BodyLimits),
        limits: IngestLimits,
    ) -> RagIngest<A> {
        let (files, copier) = parts;
        let (pdf, fetcher) = extraction;
        let (parser, body_limits) = uploads;
        RagIngest {
            stores: VectorStoreResources::over(Arc::clone(&svc), copier),
            files,
            pdf,
            fetcher,
            runner: SubCallRunner::new(svc),
            parser,
            body_limits,
            limits,
        }
    }

    /// This service over vector store use cases made elsewhere than from the pipeline services.
    pub fn with_stores(self, stores: VectorStoreResources<A>) -> RagIngest<A> {
        RagIngest { stores, ..self }
    }

    /// Ingests the request a JSON body carries: `ingest_options` and one of `file_url`, `file_id`
    /// or `file` (`filename`, base64 `content`, `content_type`).
    pub async fn ingest_json(
        &self,
        principal: &Arc<Principal>,
        call: IngestCall,
        raw: &[u8],
    ) -> Result<IngestReply, AppError> {
        let json: Value =
            serde_json::from_slice(raw).map_err(|_| invalid("the body is not valid JSON"))?;
        let file = match json.get("file") {
            None | Some(Value::Null) => None,
            Some(file) => Some(inline_file(file)?),
        };
        self.ingest(principal, call, request_of(&json, file)?).await
    }

    /// Ingests a multipart upload: the `request` field holds the JSON of [`RagIngest::ingest_json`]
    /// without `file`, the `file` part is the document, read as it arrives.
    pub async fn ingest_multipart(
        &self,
        principal: &Arc<Principal>,
        call: IngestCall,
        headers: &HeaderMap,
        body: BodyStream,
    ) -> Result<IngestReply, AppError> {
        let limits = self.body_limits.upload_limits(UploadRoute::RagIngest, None);
        let mut source = self.parser.parse(headers, body, limits).await?;
        let fields = source.next_text_fields(TEXT_FIELDS_BYTES).await?;
        let json: Value = fields
            .get("request")
            .and_then(|text| serde_json::from_str(text).ok())
            .ok_or_else(|| invalid("the `request` field is missing or is not JSON"))?;
        let refused = Arc::new(Mutex::new(None::<litellm_ports::upload::UploadError>));
        let file = source.next_file_part().await?.map(|part| {
            let slot = Arc::clone(&refused);
            let body: BodyStream = Box::pin(part.body.map(move |item| {
                item.map_err(|error| {
                    *slot.lock().unwrap_or_else(PoisonError::into_inner) = Some(error);
                    BodyError::Read
                })
            }));
            UploadedBytes {
                filename: part.filename.unwrap_or_else(|| "document".to_owned()),
                content_type: part.content_type,
                body,
                declared_length: declared_length(headers),
            }
        });
        let outcome = self.ingest(principal, call, request_of(&json, file)?).await;
        let parser_refusal = refused
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        match (outcome, parser_refusal) {
            (Err(_), Some(error)) => Err(error.into()),
            (outcome, _) => outcome,
        }
    }

    /// Stores the document and attaches it to the store. Every store the options name must be the
    /// principal's own, which is judged before the document is read, fetched or paid for.
    pub async fn ingest(
        &self,
        principal: &Arc<Principal>,
        call: IngestCall,
        request: IngestRequest,
    ) -> Result<IngestReply, AppError> {
        let options = options_of(&request.options)?;
        let mut placement = None;
        for id in &options.store_ids {
            let group = self.stores.search_group(principal, id).await?;
            if *id == options.store {
                placement = Some(group);
            }
        }
        let group = placement.ok_or(AppError::NotFound)?;
        let (file_id, created) = match request.source {
            IngestSource::FileId(file) => {
                if options.ocr_model.is_some() {
                    return Err(invalid(
                        "`ocr` reads an uploaded document, not a stored file",
                    ));
                }
                (file, false)
            }
            IngestSource::Url(url) => {
                let fetched = self.fetch(principal, &url).await?;
                let body = UploadedBytes {
                    filename: file_name_of(&url),
                    content_type: fetched.content_type,
                    declared_length: u64::try_from(fetched.data.len()).ok(),
                    body: once_stream(fetched.data),
                };
                (
                    self.stored(principal, &call, &options, group, body).await?,
                    true,
                )
            }
            IngestSource::Bytes(body) => (
                self.stored(principal, &call, &options, group, body).await?,
                true,
            ),
        };
        self.attach(principal, &options, &file_id, created).await?;
        Ok(IngestReply {
            id: call.request_id,
            vector_store_id: options.store,
            file_id,
        })
    }

    async fn fetch(
        &self,
        principal: &Principal,
        url: &str,
    ) -> Result<litellm_ports::media::FetchedDocument, AppError> {
        let url = url::Url::parse(url).map_err(|_| invalid("`file_url` is not a URL"))?;
        self.fetcher
            .fetch(
                FetchScope::Org(principal.org),
                &url,
                self.limits.pdf_buffer_limit,
            )
            .await
            .map_err(|error| match error {
                FetchError::Refused => invalid("`file_url` may not be fetched"),
                FetchError::TooLarge => AppError::PayloadTooLarge {
                    limit_bytes: limit_of(self.limits.pdf_buffer_limit),
                },
                FetchError::Failed => invalid("`file_url` could not be fetched"),
            })
    }

    /// Judges the document by its first bytes and stores it; returns the id of the managed file.
    async fn stored(
        &self,
        principal: &Arc<Principal>,
        call: &IngestCall,
        options: &Options,
        group: litellm_domain::ids::ModelGroupId,
        document: UploadedBytes,
    ) -> Result<String, AppError> {
        if let Some(length) = document.declared_length {
            rules::within_size(length).map_err(upload_error)?;
        }
        let (head, whole) = peek(document.body).await?;
        let kind = rules::accept(document.content_type.as_deref(), &head).map_err(upload_error)?;
        let declared = document.declared_length;
        let (filename, content_type) = (document.filename, document.content_type);
        match kind {
            Sniffed::Pdf => {
                self.pdf_file(
                    principal,
                    call,
                    options,
                    group,
                    (filename, content_type),
                    whole,
                )
                .await
            }
            Sniffed::Utf8Text => {
                if options.ocr_model.is_some() {
                    return Err(invalid("`ocr` applies to PDF documents only"));
                }
                let (body, verdict) = inspected(whole, self.limits.max_bytes);
                let stored = self
                    .files
                    .upload_bytes(ByteUpload {
                        principal: Arc::clone(principal),
                        filename,
                        content_type,
                        body,
                        purpose: FILE_PURPOSE.to_owned(),
                        groups: vec![group],
                        declared_length: declared,
                        team_cap: None,
                    })
                    .await;
                settle_upload(stored, &verdict)
            }
            Sniffed::Other => Err(upload_error(UploadError::UnsupportedType)),
        }
    }

    async fn pdf_file(
        &self,
        principal: &Arc<Principal>,
        call: &IngestCall,
        options: &Options,
        group: litellm_domain::ids::ModelGroupId,
        (filename, content_type): (String, Option<String>),
        whole: BodyStream,
    ) -> Result<String, AppError> {
        let Some(data) = collect_within(whole, self.limits.pdf_buffer_limit).await? else {
            return Err(AppError::PdfTooLargeForInlineExtraction {
                limit_bytes: limit_of(self.limits.pdf_buffer_limit),
            });
        };
        if rules::eicar(&data) {
            return Err(upload_error(UploadError::Eicar));
        }
        let stream: BoxStream<'_, Result<Bytes, BlobError>> =
            stream::once(std::future::ready(Ok::<Bytes, BlobError>(data.clone()))).boxed();
        self.pdf
            .extract_text(
                stream,
                PdfLimits {
                    owner: Some(principal.org),
                    max_bytes: self.limits.pdf_buffer_limit,
                    max_pages: self.limits.pdf_max_pages,
                    max_chars: self.limits.pdf_max_chars,
                    timeout: self.limits.pdf_timeout,
                },
            )
            .await
            .map_err(|error| doc_error(error, &self.limits))?;
        let (filename, content_type, bytes) = match &options.ocr_model {
            None => (filename, content_type, data),
            Some(model) => {
                let text = self.read_by_ocr(principal, call, model, &data).await?;
                (
                    format!("{}.txt", stem_of(&filename)),
                    Some("text/plain".to_owned()),
                    Bytes::from(text),
                )
            }
        };
        let length = u64::try_from(bytes.len()).ok();
        let stored = self
            .files
            .upload_bytes(ByteUpload {
                principal: Arc::clone(principal),
                filename,
                content_type,
                body: once_stream(bytes),
                purpose: FILE_PURPOSE.to_owned(),
                groups: vec![group],
                declared_length: length,
                team_cap: None,
            })
            .await;
        stored.map(|file| file.id)
    }

    /// The text OCR reads from the PDF, booked as another part of the request.
    async fn read_by_ocr(
        &self,
        principal: &Arc<Principal>,
        call: &IngestCall,
        model: &str,
        data: &Bytes,
    ) -> Result<String, AppError> {
        if u64::try_from(data.len()).is_ok_and(|length| length > MAX_DOCUMENT_BYTES) {
            return Err(AppError::PayloadTooLarge {
                limit_bytes: limit_of(MAX_DOCUMENT_BYTES),
            });
        }
        let parent = SubCallParent {
            principal: Arc::clone(principal),
            request_id: Some(call.request_id),
            origin: UsageOrigin::RagSubcall,
            cancel: call.cancel.clone(),
            deadline: Instant::now() + self.limits.ocr_timeout,
        };
        let request = ocr::Request {
            model: model.to_owned(),
            document: json!({
                "type": "document_url",
                "document_url": format!("data:application/pdf;base64,{}", STANDARD.encode(data)),
            }),
            pages: None,
            include_image_base64: None,
            image_limit: None,
            image_min_size: None,
            extra: Extra::new(),
        };
        let opts = SubCallOpts {
            timeout: self.limits.ocr_timeout,
            shape: SubCallShape::SamePart {
                part_index: OCR_PART,
            },
        };
        let read = self
            .runner
            .ocr(&parent, request, opts)
            .await
            .map_err(subcall_error)?;
        if read.text.trim().is_empty() {
            return Err(invalid("the OCR read no text from the document"));
        }
        Ok(read.text)
    }

    /// Attaches the file to the store. A write the store cannot take is a 500 that names nothing
    /// of the provider; the managed write compensates what the provider created, and a file this
    /// request stored is deleted again.
    async fn attach(
        &self,
        principal: &Arc<Principal>,
        options: &Options,
        file_id: &str,
        created: bool,
    ) -> Result<(), AppError> {
        let body = CreateFileRequest {
            file_id: file_id.to_owned(),
            attributes: None,
            chunking_strategy: options.chunking_strategy.clone(),
            extra: Extra::new(),
        };
        let Err(error) = self.stores.attach(principal, &options.store, body).await else {
            return Ok(());
        };
        if created && let Err(failure) = self.files.delete(file_id, principal).await {
            tracing::error!(event = "rag_ingest_file_not_removed", %failure);
        }
        match error {
            AppError::NotFound
            | AppError::InvalidRequest { .. }
            | AppError::Admission(_)
            | AppError::EdgeRateLimited { .. } => Err(error),
            other => {
                tracing::error!(event = "rag_ingest_attach_failed", error = %other);
                Err(AppError::Internal("the vector store write failed"))
            }
        }
    }
}

/// The file an upload stored, or the refusal the inspection recorded in preference to the read
/// error it ended the stream with.
fn settle_upload(
    stored: Result<litellm_protocol::files::File, AppError>,
    verdict: &Mutex<Option<Refusal>>,
) -> Result<String, AppError> {
    let refused = verdict
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .take();
    match (stored, refused) {
        (_, Some(refusal)) => Err(refusal.into()),
        (Ok(file), None) => Ok(file.id),
        (Err(error), None) => Err(error),
    }
}

fn declared_length(headers: &HeaderMap) -> Option<u64> {
    headers
        .get(http::header::CONTENT_LENGTH)?
        .to_str()
        .ok()?
        .parse()
        .ok()
}

/// A file given inline: its name, base64 content and declared type. A decoded size over the cap is
/// refused.
fn inline_file(file: &Value) -> Result<UploadedBytes, AppError> {
    let text = |key: &str| {
        file.get(key)
            .and_then(Value::as_str)
            .filter(|v| !v.is_empty())
    };
    let filename = text("filename").ok_or_else(|| invalid("`file.filename` is required"))?;
    let content = text("content").ok_or_else(|| invalid("`file.content` is required"))?;
    let data = STANDARD
        .decode(content)
        .map_err(|_| invalid("`file.content` is not valid base64"))?;
    let length = u64::try_from(data.len()).unwrap_or(u64::MAX);
    rules::within_size(length).map_err(upload_error)?;
    Ok(UploadedBytes {
        filename: filename.to_owned(),
        content_type: text("content_type").map(str::to_owned),
        body: once_stream(Bytes::from(data)),
        declared_length: Some(length),
    })
}

/// The request a JSON document describes, with the file that came beside it if any: exactly one of
/// a file, `file_url` and `file_id`.
pub fn request_of(json: &Value, file: Option<UploadedBytes>) -> Result<IngestRequest, AppError> {
    let named = |key: &str| json.get(key).and_then(Value::as_str).map(str::to_owned);
    let (url, id) = (named("file_url"), named("file_id"));
    let source = match (file, url, id) {
        (Some(file), None, None) => IngestSource::Bytes(file),
        (None, Some(url), None) => IngestSource::Url(url),
        (None, None, Some(id)) => IngestSource::FileId(id),
        _ => {
            return Err(invalid(
                "provide exactly one of a file, `file_url` and `file_id`",
            ));
        }
    };
    Ok(IngestRequest {
        options: json.get("ingest_options").cloned().unwrap_or(Value::Null),
        source,
    })
}

/// The last path segment of an address, the name the stored file gets.
fn file_name_of(url: &str) -> String {
    url::Url::parse(url)
        .ok()
        .and_then(|url| {
            url.path_segments()?
                .next_back()
                .filter(|name| !name.is_empty())
                .map(str::to_owned)
        })
        .unwrap_or_else(|| "document".to_owned())
}
