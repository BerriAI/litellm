//! PDF text extraction with `pdf-extract`, bounded in size, pages, text and time.

use std::panic::{AssertUnwindSafe, catch_unwind};

use bytes::Bytes;
use futures_util::future::BoxFuture;
use futures_util::stream::BoxStream;
use litellm_ports::blob::BlobError;
use litellm_ports::documents::{DocError, PdfExtractor, PdfLimits};

use crate::collect_limited;

#[derive(Debug, Clone, Copy, Default)]
pub struct PdfTextExtractor;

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
    body: BoxStream<'_, Result<Bytes, BlobError>>,
    limits: PdfLimits,
) -> Result<String, DocError> {
    let bytes = collect_limited(body, limits.max_bytes)
        .await
        .map_err(|_| DocError::Source)?
        .ok_or(DocError::TooLargeForInline)?;
    let work = tokio::task::spawn_blocking(move || {
        catch_unwind(AssertUnwindSafe(|| extract(&bytes, limits)))
    });
    match work.await {
        Ok(Ok(result)) => result,
        Ok(Err(_)) => {
            tracing::error!(event = "pdf_extraction_panicked");
            Err(DocError::Failed)
        }
        Err(error) => {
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
        Box::pin(async move {
            tokio::time::timeout(limits.timeout, run(body, limits))
                .await
                .unwrap_or(Err(DocError::Timeout))
        })
    }
}
