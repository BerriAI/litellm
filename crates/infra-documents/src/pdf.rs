//! PDF text extraction with `pdf-extract`, bounded in size, pages, text, time and concurrency.
//!
//! A timeout cannot stop a thread that is already parsing, so the number of parses that may be
//! running is capped: a permit is taken before the parse is spawned and is released only when the
//! thread has really finished, however long the caller waited.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::time::{Duration, Instant};

use bytes::Bytes;
use futures_util::future::BoxFuture;
use futures_util::stream::BoxStream;
use litellm_ports::blob::BlobError;
use litellm_ports::documents::{DocError, PdfExtractor, PdfLimits};
use tokio::sync::Semaphore;

use crate::collect_limited;

/// A parse is not started with less time than this left: it could not finish, and a parse cannot
/// be interrupted once it runs.
const MIN_PARSE_BUDGET: Duration = Duration::from_millis(250);

#[derive(Debug, Clone)]
pub struct PdfTextExtractor {
    permits: Arc<Semaphore>,
}

impl PdfTextExtractor {
    /// At most `max_concurrent` parses run at once, at least one.
    pub fn new(max_concurrent: usize) -> PdfTextExtractor {
        PdfTextExtractor::with_permits(Arc::new(Semaphore::new(max_concurrent.max(1))))
    }

    /// Shares `permits` with other users of the same limit.
    pub fn with_permits(permits: Arc<Semaphore>) -> PdfTextExtractor {
        PdfTextExtractor { permits }
    }
}

fn extract(bytes: &[u8], limits: PdfLimits) -> Result<String, DocError> {
    let document = ::pdf_extract::Document::load_mem(bytes).map_err(|_| DocError::Malformed)?;
    if document.get_pages().len() > limits.max_pages {
        return Err(DocError::TooManyPages);
    }
    let pages =
        ::pdf_extract::extract_text_from_mem_by_pages(bytes).map_err(|_| DocError::Malformed)?;
    let mut text = String::new();
    let mut chars = 0usize;
    for page in pages {
        chars = chars.saturating_add(page.chars().count());
        if chars > limits.max_chars {
            return Err(DocError::TextTooLong);
        }
        text.push_str(&page);
    }
    Ok(text)
}

async fn run(
    permits: Arc<Semaphore>,
    body: BoxStream<'_, Result<Bytes, BlobError>>,
    limits: PdfLimits,
) -> Result<String, DocError> {
    let started = Instant::now();
    let bytes = tokio::time::timeout(limits.timeout, collect_limited(body, limits.max_bytes))
        .await
        .map_err(|_| DocError::Timeout)?
        .map_err(|_| DocError::Source)?
        .ok_or(DocError::TooLargeForInline)?;
    let left = limits.timeout.saturating_sub(started.elapsed());
    let permit = tokio::time::timeout(left, permits.acquire_owned())
        .await
        .map_err(|_| DocError::Busy)?
        .map_err(|_| DocError::Failed)?;
    if limits.timeout.saturating_sub(started.elapsed()) < MIN_PARSE_BUDGET {
        return Err(DocError::Timeout);
    }
    let work = tokio::task::spawn_blocking(move || {
        let outcome = catch_unwind(AssertUnwindSafe(|| extract(&bytes, limits)));
        drop(permit);
        outcome
    });
    let left = limits.timeout.saturating_sub(started.elapsed());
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
        Box::pin(run(Arc::clone(&self.permits), body, limits))
    }
}
