#![deny(warnings)]
#![forbid(unsafe_code)]
//! Parsing of untrusted documents (design §8.23.4, §8.23.8): zip central directories and PDF text.
//! The parsers run on the blocking pool, a panic inside one is an error value, and an extraction
//! that overruns its time is abandoned by the caller.

mod pdf;
mod worker;
mod zip;

pub use pdf::PdfTextExtractor;
pub use worker::{
    Enforcement, PdfWorker, SANDBOX_REFUSED_EXIT, SandboxMode, SandboxReport, check_sandbox,
    run_worker,
};
pub use zip::ZipInspector;

use bytes::{Bytes, BytesMut};
use futures_util::StreamExt;
use futures_util::stream::BoxStream;
use litellm_ports::blob::BlobError;

/// The body of `stream`, or `None` as soon as it exceeds `max` bytes.
pub(crate) async fn collect_limited(
    mut stream: BoxStream<'_, Result<Bytes, BlobError>>,
    max: u64,
) -> Result<Option<Bytes>, BlobError> {
    let mut buf = BytesMut::new();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk?;
        let total = u64::try_from(buf.len()).unwrap_or(u64::MAX);
        let added = u64::try_from(chunk.len()).unwrap_or(u64::MAX);
        if total.saturating_add(added) > max {
            return Ok(None);
        }
        buf.extend_from_slice(&chunk);
    }
    Ok(Some(buf.freeze()))
}
