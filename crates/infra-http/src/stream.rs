//! A response body read as a stream of chunks, in the order and sizes they arrive.

use bytes::Bytes;
use futures_util::{Stream, stream};

use crate::error::{HttpError, from_reqwest};

/// Yields each chunk as soon as it is read; a transport failure mid-body is the last item.
pub(crate) fn body_chunks(
    body: reqwest::Response,
) -> impl Stream<Item = Result<Bytes, HttpError>> + Send {
    stream::try_unfold(body, |mut body| async move {
        let chunk = body.chunk().await.map_err(from_reqwest)?;
        Ok(chunk.map(|chunk| (chunk, body)))
    })
}
