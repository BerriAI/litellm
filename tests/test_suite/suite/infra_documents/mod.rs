//! Parsing of untrusted documents (plan P9 Task 16). The archives and PDFs are built byte by byte
//! here, from the zip and PDF file formats, so the cases check this repository's limits and error
//! mapping against well-formed and hostile inputs.

use bytes::Bytes;
use futures_util::StreamExt;
use futures_util::stream::{self, BoxStream};
use litellm_ports::blob::BlobError;

mod pdf;
mod pdf_worker;
pub(crate) mod zip;

pub(super) fn body(bytes: Vec<u8>) -> BoxStream<'static, Result<Bytes, BlobError>> {
    stream::iter(vec![Ok(Bytes::from(bytes))]).boxed()
}
