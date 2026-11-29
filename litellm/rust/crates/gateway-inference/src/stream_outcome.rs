//! How a served stream went, told to the router as soon as it is known. A streamed attempt is
//! served deferred: the router counted its request and hears the rest here, a success with the
//! tokens the stream counted once it ends, or a failure the moment the stream breaks or carries
//! the provider's error. A stream the client drops before its end is a success with what it
//! counted so far, as Python logs the chunks it read when its client disconnects. One dropped
//! before anything of it was read is abandoned, which the router hears nothing of.
//!
//! A provider's error event is the failure the same error is before a stream opens, with the
//! same status, so the cooldown rules read both alike. The Python proxy differs: it records a
//! stream that goes out with an error event as served, unless another attempt took it over.

use std::{future::Future, marker::PhantomData, sync::Arc};

use bytes::Bytes;
use futures_util::{
    StreamExt, TryStreamExt,
    stream::{self, BoxStream},
};
use litellm_framer::sse::SseBlock;
use litellm_host::{call::CallOutput, interceptors::Cost, protocol::Protocol};
use litellm_inference::Error as InferenceError;
use litellm_router_core::{
    AttemptError, Deployment, FailureKind, FailureReport, Router, RouterCache, SuccessReport,
};

use crate::{
    Gateway, routing,
    stream_event::{Counts, Kind, Read, Reading},
};

/// What a hosted call ran to, a stream of it as the blocks it was read in.
pub(crate) type Streamed<P> = CallOutput<
    <P as Protocol>::Response,
    <P as Protocol>::StreamHead,
    SseBlock,
    litellm_host_http::Error<<P as Protocol>::Error>,
>;

/// `streamed` as [`litellm_host_http::render`] takes it, a stream of it as the bytes of its
/// blocks.
pub(crate) fn bytes<R, H, E: 'static>(
    streamed: CallOutput<R, H, SseBlock, E>,
) -> CallOutput<R, H, Bytes, E> {
    match streamed {
        CallOutput::Complete(response) => CallOutput::Complete(response),
        CallOutput::Stream { head, chunks } => CallOutput::Stream {
            head,
            chunks: chunks.map_ok(|block| block.bytes).boxed(),
        },
    }
}

/// How a stream went. `C` is what the watcher's listener kept of a failure's cause, which the
/// stream's error is only lent to.
pub(crate) enum Outcome<C> {
    /// It ran to its end, with what it counted.
    Ended(Counts),
    /// It broke or carried the provider's error, with what it had counted by then.
    Failed {
        counted: Counts,
        error: AttemptError,
        cause: C,
    },
    /// The client dropped it before its end, after some of it was read, with what it counted.
    Dropped(Counts),
    /// The client dropped it before anything of it was read.
    Abandoned,
}

fn lost_connection() -> AttemptError {
    AttemptError::new(FailureKind::ApiConnection, None)
}

/// A stream that broke under the client, as router-core reads it.
pub(crate) fn broke(error: &litellm_host_http::Error<InferenceError>) -> AttemptError {
    match error {
        litellm_host_http::Error::Call(route) => {
            routing::route_failure(route, lost_connection).unwrap_or_else(lost_connection)
        }
        litellm_host_http::Error::Protocol => lost_connection(),
    }
}

/// What a stream failed on: the provider's error event, or the error it broke with.
pub(crate) enum StreamFailure<'a, E> {
    Event { status: u16, answer: &'a str },
    Broke(&'a E),
}

/// A stream being watched, with whom to tell how it went.
struct Watched<E, C, R, F, S>
where
    E: Send + 'static,
    C: Send + 'static,
    R: Fn(Outcome<C>) -> F + Send + Sync + 'static,
    F: Future<Output = ()> + Send + 'static,
    S: Fn(StreamFailure<'_, E>) -> C + Send + Sync + 'static,
{
    blocks: BoxStream<'static, Result<SseBlock, E>>,
    /// What a stream whose outcome is not known yet counted so far, a later event's count over
    /// an earlier one's.
    counted: Option<Counts>,
    /// A block of the stream arrived.
    read: bool,
    report: R,
    cause: S,
    _kept: PhantomData<fn() -> C>,
}

/// A stream dropped before its outcome was known reports that it was dropped, with what it
/// counted once any of it was read. Whatever it wraps is dropped first, so a meter inside it has
/// settled by the time the report runs.
impl<E, C, R, F, S> Drop for Watched<E, C, R, F, S>
where
    E: Send + 'static,
    C: Send + 'static,
    R: Fn(Outcome<C>) -> F + Send + Sync + 'static,
    F: Future<Output = ()> + Send + 'static,
    S: Fn(StreamFailure<'_, E>) -> C + Send + Sync + 'static,
{
    fn drop(&mut self) {
        let Some(counted) = self.counted.take() else {
            return;
        };
        drop(std::mem::replace(&mut self.blocks, stream::empty().boxed()));
        let Ok(runtime) = tokio::runtime::Handle::try_current() else {
            return;
        };
        let outcome = if self.read {
            Outcome::Dropped(counted)
        } else {
            Outcome::Abandoned
        };
        litellm_call_scope::spawn_in_call_on(&runtime, (self.report)(outcome));
    }
}

/// `blocks` as they are, with `report` told how the stream went, once. `cause` keeps what the
/// report needs of a failure, whose error it is only lent.
pub(crate) fn watched<E, C, R, F, S>(
    blocks: BoxStream<'static, Result<SseBlock, E>>,
    read: Read,
    broke: fn(&E) -> AttemptError,
    cause: S,
    report: R,
) -> BoxStream<'static, Result<SseBlock, E>>
where
    E: Send + 'static,
    C: Send + 'static,
    R: Fn(Outcome<C>) -> F + Send + Sync + 'static,
    F: Future<Output = ()> + Send + 'static,
    S: Fn(StreamFailure<'_, E>) -> C + Send + Sync + 'static,
{
    let watched = Watched {
        blocks,
        counted: Some(Counts::default()),
        read: false,
        report,
        cause,
        _kept: PhantomData,
    };
    stream::unfold(watched, move |mut watched| async move {
        let block = watched.blocks.next().await;
        let outcome = match (&block, watched.counted) {
            (_, None) => None,
            (Some(Ok(block)), Some(counted)) => {
                watched.read = true;
                match block.event.as_ref().map(|event| read(&event.data)) {
                    Some(Reading {
                        kind: Kind::Failed { status, answer },
                        ..
                    }) => Some(Outcome::Failed {
                        counted,
                        error: AttemptError::from_provider(status, &answer, None),
                        cause: (watched.cause)(StreamFailure::Event {
                            status,
                            answer: &answer,
                        }),
                    }),
                    Some(Reading {
                        usage: Some(usage), ..
                    }) => {
                        watched.counted = Some(usage.over(counted));
                        None
                    }
                    Some(Reading { usage: None, .. }) | None => None,
                }
            }
            (Some(Err(error)), Some(counted)) => Some(Outcome::Failed {
                counted,
                error: broke(error),
                cause: (watched.cause)(StreamFailure::Broke(error)),
            }),
            (None, Some(counted)) => Some(Outcome::Ended(counted)),
        };
        if let Some(outcome) = outcome {
            watched.counted = None;
            (watched.report)(outcome).await;
        }
        Some((block?, watched))
    })
    .boxed()
}

/// A stream's failure after its attempt returned it, recorded against `deployment` as Python's
/// `report_stream_failure` records it: counted, and cooled down by the rules for the
/// deployment's own `cooldown_time`.
async fn record_failure<C: RouterCache>(
    router: &Router,
    cache: &C,
    deployment: &Deployment,
    failure: &AttemptError,
) {
    let report = FailureReport {
        deployment_cooldown: true,
        cooldown_time: deployment.cooldown_time(),
        ..FailureReport::default()
    };
    if let Err(error) = router
        .report_failure(cache, &deployment.id, failure, report)
        .await
    {
        tracing::warn!(deployment_id = %deployment.id, %error, "stream failure was not recorded");
    }
}

/// `blocks` of a stream `deployment` serves, the stream's outcome reported to the router. `cost`
/// is what the attempt settled the stream's cost as, whose meter may count the output of a stream
/// that ended before its final usage.
pub(crate) fn reporting_outcome<H: routing::Host>(
    gateway: &Gateway<H>,
    deployment: &Arc<Deployment>,
    blocks: routing::RouteChunks,
    read: Read,
    cost: Option<Cost>,
) -> routing::RouteChunks {
    let router = gateway.router.clone();
    let routing = gateway.routing.clone();
    let deployment = deployment.clone();
    watched(
        blocks,
        read,
        broke,
        |_| {},
        move |outcome: Outcome<()>| {
            let (router, routing, deployment, cost) = (
                router.clone(),
                routing.clone(),
                deployment.clone(),
                cost.clone(),
            );
            async move {
                let total_tokens = match outcome {
                    Outcome::Ended(counted) | Outcome::Dropped(counted) => {
                        counted.recounted(cost.as_ref()).total()
                    }
                    Outcome::Failed { error, .. } => {
                        return record_failure(&router, &*routing, &deployment, &error).await;
                    }
                    Outcome::Abandoned => return,
                };
                let recorded = router
                    .report_success(
                        &*routing,
                        &deployment.id,
                        total_tokens as f64,
                        0.0,
                        SuccessReport::default(),
                    )
                    .await;
                if let Err(error) = recorded {
                    tracing::warn!(deployment_id = %deployment.id, %error, "stream outcome was not recorded");
                }
            }
        },
    )
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use futures_util::stream;
    use litellm_framer::sse;
    use parking_lot::Mutex;
    use rstest::rstest;

    use super::*;
    use crate::messages::read_event;

    const START: &str = "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"usage\":{\"input_tokens\":7,\"output_tokens\":1}}}\n\n";
    const DELTA: &str = "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{},\"usage\":{\"output_tokens\":5}}\n\n";
    const STOP: &str = "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n";
    const OVERLOADED: &str = "event: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"overloaded_error\",\"message\":\"busy\"}}\n\n";

    #[derive(Debug, PartialEq)]
    struct Dropped;

    fn dropped(_: &Dropped) -> AttemptError {
        AttemptError::new(FailureKind::ApiConnection, None)
    }

    /// What `report` heard, with the tokens the stream counted.
    #[derive(Clone, Debug, PartialEq)]
    enum Heard {
        Ended(u64),
        Failed(u64, Option<u16>, FailureKind),
        Dropped(u64),
        Abandoned,
    }

    async fn heard(
        chunks: Vec<Result<&'static str, Dropped>>,
        read: Read,
        take: usize,
    ) -> (usize, Vec<Heard>) {
        let reports = Arc::new(Mutex::new(Vec::new()));
        let sink = reports.clone();
        let chunks =
            stream::iter(chunks).map(|chunk| chunk.map(|text| Bytes::from_static(text.as_bytes())));
        let blocks = sse::blocks(chunks).boxed();
        let delivered = watched(
            blocks,
            read,
            dropped,
            |_| {},
            move |outcome: Outcome<()>| {
                sink.lock().push(match outcome {
                    Outcome::Ended(counted) => Heard::Ended(counted.total()),
                    Outcome::Failed { counted, error, .. } => {
                        Heard::Failed(counted.total(), error.status, error.kind)
                    }
                    Outcome::Dropped(counted) => Heard::Dropped(counted.total()),
                    Outcome::Abandoned => Heard::Abandoned,
                });
                async {}
            },
        )
        .take(take)
        .count()
        .await;
        let reports = reports.lock().clone();
        (delivered, reports)
    }

    #[rstest]
    #[case::messages_counts_input_and_final_output(
        vec![Ok(START), Ok(DELTA), Ok(STOP)],
        read_event as Read,
        vec![Heard::Ended(12)]
    )]
    #[case::a_stream_without_usage_counts_nothing(
        vec![Ok(STOP)],
        read_event as Read,
        vec![Heard::Ended(0)]
    )]
    #[case::an_overloaded_messages_provider_fails_once_as_its_529(
        vec![Ok(START), Ok(OVERLOADED), Ok(STOP)],
        read_event as Read,
        vec![Heard::Failed(8, Some(529), FailureKind::InternalServer)]
    )]
    #[case::a_break_fails_once_and_the_rest_passes_through(
        vec![Ok(START), Err(Dropped), Ok(STOP)],
        read_event as Read,
        vec![Heard::Failed(8, None, FailureKind::ApiConnection)]
    )]
    #[tokio::test]
    async fn a_stream_read_to_its_end_reports_how_it_went_once(
        #[case] chunks: Vec<Result<&'static str, Dropped>>,
        #[case] read: Read,
        #[case] expected: Vec<Heard>,
    ) {
        let sent = chunks.len();

        assert_eq!(heard(chunks, read, usize::MAX).await, (sent, expected));
    }

    #[tokio::test]
    async fn an_event_split_across_chunks_is_read_whole() {
        let (head, tail) = DELTA.split_at(40);

        assert_eq!(
            heard(vec![Ok(START), Ok(head), Ok(tail)], read_event, usize::MAX).await,
            (2, vec![Heard::Ended(12)])
        );
    }

    /// A stream the client drops reports once: as dropped with what it counted, as abandoned
    /// when nothing of it was read, or as it had already reported it went.
    #[rstest]
    #[case::dropped_after_its_final_usage(
        vec![Ok(START), Ok(DELTA), Ok(STOP)],
        2,
        vec![Heard::Dropped(12)]
    )]
    #[case::dropped_before_its_final_usage(
        vec![Ok(START), Ok(DELTA), Ok(STOP)],
        1,
        vec![Heard::Dropped(8)]
    )]
    #[case::dropped_before_anything_was_read(
        vec![Ok(START), Ok(DELTA), Ok(STOP)],
        0,
        vec![Heard::Abandoned]
    )]
    #[case::dropped_after_its_end(vec![Ok(START), Ok(DELTA), Ok(STOP)], 4, vec![Heard::Ended(12)])]
    #[case::dropped_after_the_providers_error(
        vec![Ok(START), Ok(OVERLOADED), Ok(STOP)],
        2,
        vec![Heard::Failed(8, Some(529), FailureKind::InternalServer)]
    )]
    #[case::dropped_after_it_broke(
        vec![Ok(START), Err(Dropped), Ok(STOP)],
        2,
        vec![Heard::Failed(8, None, FailureKind::ApiConnection)]
    )]
    #[tokio::test]
    async fn a_stream_the_client_drops_reports_what_it_counted_once(
        #[case] chunks: Vec<Result<&'static str, Dropped>>,
        #[case] take: usize,
        #[case] expected: Vec<Heard>,
    ) {
        let (_, reports) = heard(chunks, read_event, take).await;

        assert_eq!(reports, expected);
    }
}
