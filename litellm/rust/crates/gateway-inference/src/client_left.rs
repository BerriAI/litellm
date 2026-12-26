//! What becomes of a call whose client leaves before the first byte of its answer. The provider
//! bills it all the same, so the call runs on without its client and is charged, as Python's
//! handler, which no disconnect cancels, does. A complete answer is charged whole. A stream is
//! read no further than its first content and charged what was read of it.
//!
//! Accepted difference: Python gives up a stream that sent its head and nothing else when its
//! client leaves, and charges nothing. The provider has the request by then, so here the stream
//! is read to its first event, for as long as the attempt's timeout allows.

use std::{
    future::Future,
    pin::Pin,
    task::{Context, Poll},
};

use axum::{
    body::{Body, Bytes, HttpBody},
    response::Response,
};
use http_body::{Frame, SizeHint};
use http_body_util::BodyExt;
use tokio::sync::oneshot;
use tracing::Instrument;

use crate::{Ended, Error, error::ErrorFormat, record};

/// The response of `call`, run in a task of its own so that dropping this future, as the server
/// does once the client is gone, leaves the call running. The record's `client_left` is
/// cancelled then.
///
/// A call a shutdown cancels is answered as an internal error in the route's `errors`.
pub(crate) async fn to_its_end(
    errors: ErrorFormat,
    call: impl Future<Output = Response> + Send + 'static,
) -> Response {
    let _leaving = record::read(|entries| entries.client_left.clone().drop_guard());
    let (answer, answered) = oneshot::channel();
    let task = litellm_call_scope::spawn_in_call(
        async move {
            // A response nobody waits for is handed back and dropped here, in its call.
            drop(answer.send(call.await));
        }
        .in_current_span(),
    );
    match answered.await {
        Ok(response) => response,
        Err(_) => match task.await {
            Err(error) if error.is_panic() => std::panic::resume_unwind(error.into_panic()),
            _ => Ended::from(Error::Internal).response(errors, None),
        },
    }
}

/// A streamed `response` that, when it is dropped before anything of it was read, is read to its
/// first frame so the stream ends as one its client left and is charged.
pub(crate) fn read_if_left(response: Response) -> Response {
    response.map(|body| Body::new(ReadIfLeft { unread: true, body }))
}

struct ReadIfLeft {
    unread: bool,
    body: Body,
}

impl HttpBody for ReadIfLeft {
    type Data = Bytes;
    type Error = axum::Error;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        context: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Bytes>, axum::Error>>> {
        let frame = Pin::new(&mut self.body).poll_frame(context);
        if frame.is_ready() {
            self.unread = false;
        }
        frame
    }

    fn is_end_stream(&self) -> bool {
        self.body.is_end_stream()
    }

    fn size_hint(&self) -> SizeHint {
        self.body.size_hint()
    }
}

impl Drop for ReadIfLeft {
    fn drop(&mut self) {
        if !self.unread {
            return;
        }
        let Ok(runtime) = tokio::runtime::Handle::try_current() else {
            return;
        };
        let mut body = std::mem::take(&mut self.body);
        litellm_call_scope::spawn_in_call_on(&runtime, async move {
            let _ = body.frame().await;
        });
    }
}

#[cfg(test)]
mod tests {
    use axum::{http::StatusCode, response::IntoResponse};
    use futures_util::FutureExt;
    use rstest::rstest;

    use super::*;

    #[rstest]
    #[case::messages(ErrorFormat::Anthropic)]
    #[case::ocr(ErrorFormat::OpenAi)]
    fn a_call_cancelled_by_a_shutdown_ends_on_an_internal_error(#[case] errors: ErrorFormat) {
        let stopped = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let handle = stopped.handle().clone();
        drop(stopped);
        let _stopped = handle.enter();

        let answer = async { StatusCode::OK.into_response() };
        let call = record::scope(record::CallRecord::new(), to_its_end(errors, answer));
        let response = call.now_or_never().unwrap();

        assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
    }
}
