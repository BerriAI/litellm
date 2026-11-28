//! A request body that streams: the chunks of a source are written to the upstream as they
//! arrive, so a large upload is never held whole. The body is capped while it streams, and it is
//! cut when the caller cancels or the source fails.

use std::future::Future;
use std::io;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};
use std::task::{Context, Poll};

use bytes::Bytes;
use futures_util::StreamExt;
use futures_util::stream::BoxStream;
use http_body::{Body, Frame};
use tokio_util::sync::{CancellationToken, WaitForCancellationFutureOwned};

/// The chunks of an upload.
pub type UploadSource = BoxStream<'static, Result<Bytes, io::Error>>;

#[derive(Debug, Default)]
pub(crate) struct UploadFlags {
    pub(crate) exceeded: AtomicBool,
    pub(crate) cancelled: AtomicBool,
}

pub struct UploadBody {
    source: Mutex<UploadSource>,
    cancelled: Pin<Box<WaitForCancellationFutureOwned>>,
    sent: u64,
    max: u64,
    flags: Arc<UploadFlags>,
}

impl UploadBody {
    /// A body of `source` that fails once it has carried more than `max` bytes.
    pub fn new(source: UploadSource, max: u64, cancel: CancellationToken) -> UploadBody {
        UploadBody {
            source: Mutex::new(source),
            cancelled: Box::pin(cancel.cancelled_owned()),
            sent: 0,
            max,
            flags: Arc::new(UploadFlags::default()),
        }
    }

    pub(crate) fn flags(&self) -> Arc<UploadFlags> {
        Arc::clone(&self.flags)
    }

    pub(crate) fn max(&self) -> u64 {
        self.max
    }
}

impl Body for UploadBody {
    type Data = Bytes;
    type Error = io::Error;

    fn poll_frame(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Bytes>, io::Error>>> {
        let this = self.get_mut();
        if this.cancelled.as_mut().poll(cx).is_ready() {
            this.flags.cancelled.store(true, Ordering::SeqCst);
            return Poll::Ready(Some(Err(io::Error::from(io::ErrorKind::Interrupted))));
        }
        let next = this
            .source
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner)
            .poll_next_unpin(cx);
        match next {
            Poll::Pending => Poll::Pending,
            Poll::Ready(None) => Poll::Ready(None),
            Poll::Ready(Some(Err(err))) => Poll::Ready(Some(Err(err))),
            Poll::Ready(Some(Ok(chunk))) => {
                let len = u64::try_from(chunk.len()).unwrap_or(u64::MAX);
                this.sent = this.sent.saturating_add(len);
                if this.sent > this.max {
                    this.flags.exceeded.store(true, Ordering::SeqCst);
                    return Poll::Ready(Some(Err(io::Error::from(io::ErrorKind::InvalidData))));
                }
                Poll::Ready(Some(Ok(Frame::data(chunk))))
            }
        }
    }
}
