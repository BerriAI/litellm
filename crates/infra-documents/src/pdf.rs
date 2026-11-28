//! PDF text extraction with `pdf-extract`, bounded in size, pages, text, time and concurrency.
//!
//! The number of parses that may run at once is capped twice: for the whole gateway and for each
//! organization, so one organization's hostile uploads cannot take every slot. Both permits are
//! taken before a parse starts and released only when it has really ended. In process, a parse
//! cannot be interrupted, so its permits are held until its thread ends; with a worker the
//! child process is killed when the time is up or the call is dropped, and the permits come back
//! once it is reaped.

use std::collections::HashMap;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use bytes::Bytes;
use futures_util::future::BoxFuture;
use futures_util::stream::BoxStream;
use litellm_domain::ids::OrgId;
use litellm_ports::blob::BlobError;
use litellm_ports::documents::{DocError, PdfExtractor, PdfLimits};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

use crate::collect_limited;
use crate::worker::{self, PdfWorker};

/// A parse is not started with less time than this left: it could not finish.
const MIN_PARSE_BUDGET: Duration = Duration::from_millis(250);
const ORG_TABLE_SWEEP: usize = 1024;

#[derive(Clone)]
pub struct PdfTextExtractor {
    global: Arc<Semaphore>,
    per_org: usize,
    orgs: Arc<Mutex<HashMap<Option<OrgId>, Arc<Semaphore>>>>,
    worker: Option<Arc<PdfWorker>>,
}

impl PdfTextExtractor {
    /// Parses in process: at most `max_concurrent` at once, and `per_org` for one organization (at
    /// least one each).
    pub fn new(max_concurrent: usize, per_org: usize) -> PdfTextExtractor {
        PdfTextExtractor::with_permits(Arc::new(Semaphore::new(max_concurrent.max(1))), per_org)
    }

    /// Shares `global` with other users of the same limit.
    pub fn with_permits(global: Arc<Semaphore>, per_org: usize) -> PdfTextExtractor {
        PdfTextExtractor {
            global,
            per_org: per_org.max(1),
            orgs: Arc::new(Mutex::new(HashMap::new())),
            worker: None,
        }
    }

    /// Parses in a child process that is killed when the time is up.
    pub fn with_worker(self, worker: PdfWorker) -> PdfTextExtractor {
        PdfTextExtractor {
            worker: Some(Arc::new(worker)),
            ..self
        }
    }

    fn org_permits(&self, owner: Option<OrgId>) -> Arc<Semaphore> {
        let mut orgs = self.orgs.lock().unwrap_or_else(PoisonError::into_inner);
        if orgs.len() >= ORG_TABLE_SWEEP {
            orgs.retain(|_, permits| Arc::strong_count(permits) > 1);
        }
        Arc::clone(
            orgs.entry(owner)
                .or_insert_with(|| Arc::new(Semaphore::new(self.per_org))),
        )
    }
}

pub(crate) fn extract(
    bytes: &[u8],
    max_pages: usize,
    max_chars: usize,
) -> Result<String, DocError> {
    let document = ::pdf_extract::Document::load_mem(bytes).map_err(|_| DocError::Malformed)?;
    if document.get_pages().len() > max_pages {
        return Err(DocError::TooManyPages);
    }
    let pages =
        ::pdf_extract::extract_text_from_mem_by_pages(bytes).map_err(|_| DocError::Malformed)?;
    let mut text = String::new();
    let mut chars = 0usize;
    for page in pages {
        chars = chars.saturating_add(page.chars().count());
        if chars > max_chars {
            return Err(DocError::TextTooLong);
        }
        text.push_str(&page);
    }
    Ok(text)
}

async fn permit(
    permits: Arc<Semaphore>,
    started: Instant,
    limits: &PdfLimits,
) -> Result<OwnedSemaphorePermit, DocError> {
    let left = limits.timeout.saturating_sub(started.elapsed());
    tokio::time::timeout(left, permits.acquire_owned())
        .await
        .map_err(|_| DocError::Busy)?
        .map_err(|_| DocError::Failed)
}

async fn run(
    extractor: PdfTextExtractor,
    body: BoxStream<'_, Result<Bytes, BlobError>>,
    limits: PdfLimits,
) -> Result<String, DocError> {
    let started = Instant::now();
    let bytes = tokio::time::timeout(limits.timeout, collect_limited(body, limits.max_bytes))
        .await
        .map_err(|_| DocError::Timeout)?
        .map_err(|_| DocError::Source)?
        .ok_or(DocError::TooLargeForInline)?;
    let org_permit = permit(extractor.org_permits(limits.owner), started, &limits).await?;
    let global_permit = permit(Arc::clone(&extractor.global), started, &limits).await?;
    let left = limits.timeout.saturating_sub(started.elapsed());
    if left < MIN_PARSE_BUDGET {
        return Err(DocError::Timeout);
    }
    if let Some(worker) = &extractor.worker {
        let permits = (org_permit, global_permit);
        return worker::parse(
            worker,
            bytes,
            limits.max_pages,
            limits.max_chars,
            left,
            permits,
        )
        .await;
    }
    let work = tokio::task::spawn_blocking(move || {
        let outcome = catch_unwind(AssertUnwindSafe(|| {
            extract(&bytes, limits.max_pages, limits.max_chars)
        }));
        drop((org_permit, global_permit));
        outcome
    });
    match tokio::time::timeout(left, work).await {
        Err(_) => Err(DocError::Timeout),
        Ok(Ok(Ok(result))) => result,
        Ok(Ok(Err(_))) => {
            tracing::error!(event = "pdf_extraction_panicked");
            Err(DocError::Failed)
        }
        Ok(Err(error)) => {
            tracing::error!(event = "pdf_extraction_failed", panic = error.is_panic());
            Err(DocError::Failed)
        }
    }
}

impl PdfExtractor for PdfTextExtractor {
    fn extract_text<'a>(
        &'a self,
        body: BoxStream<'a, Result<Bytes, BlobError>>,
        limits: PdfLimits,
    ) -> BoxFuture<'a, Result<String, DocError>> {
        Box::pin(run(self.clone(), body, limits))
    }
}
