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

use std::{future::Future, sync::Arc};

use bytes::Bytes;
use futures_util::{StreamExt, TryStreamExt};
use litellm_framer::sse::SseBlock;
use litellm_host::{call::CallOutput, interceptors::Cost, protocol::Protocol};
use litellm_inference::Error as InferenceError;
use litellm_router_core::{
    AttemptError, Deployment, FailureKind, FailureReport, Router, RouterCache, SuccessReport,
};

use crate::{
    Gateway,
    observed_stream::{ObservedStream, Report, Stage},
    routing,
    stream_event::{Counts, Kind, Reading},
};

/// What a call ran to: a complete answer, or a stream's head and its blocks with the stages that
/// watch them.
pub(crate) enum RouteOutput<R, H, E: Send + 'static> {
    Complete(R),
    Stream {
        head: H,
        chunks: Box<ObservedStream<E>>,
    },
}

/// What a hosted call ran to, a stream of it as the blocks it was read in.
pub(crate) type Streamed<P> = RouteOutput<
    <P as Protocol>::Response,
    <P as Protocol>::StreamHead,
    litellm_host_http::Error<<P as Protocol>::Error>,
>;

/// `streamed` as [`litellm_host_http::render`] takes it, a stream of it as the bytes of its
/// blocks.
pub(crate) fn bytes<R, H, E: Send + 'static>(
    streamed: RouteOutput<R, H, E>,
) -> CallOutput<R, H, Bytes, E> {
    match streamed {
        RouteOutput::Complete(response) => CallOutput::Complete(response),
        RouteOutput::Stream { head, chunks } => CallOutput::Stream {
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
            routing::route_failure(route, lost_connection()).unwrap_or_else(lost_connection)
        }
        litellm_host_http::Error::Protocol => lost_connection(),
    }
}

/// What a stream failed on: the provider's error event, or the error it broke with.
pub(crate) enum StreamFailure<'a, E> {
    Event { status: u16, data: &'a str },
    Broke(&'a E),
}

/// A stream stage which reports token usage and error information for a stream once it concludes.
pub(crate) struct StreamReporter<E, Cause> {
    /// What a stream whose outcome is not known yet counted so far, a later event's count over
    /// an earlier one's.
    counted: Option<Counts>,
    /// A block of the stream arrived.
    read: bool,
    broke: fn(&E) -> AttemptError,
    report: ReportFn<Cause>,
    cause: CauseFn<E, Cause>,
}

/// Tells how a stream went, as the report a [`StreamReporter`] hands back.
type ReportFn<Cause> = Box<dyn Fn(Outcome<Cause>) -> Report + Send + Sync>;

/// Keeps what a report needs of a failure, whose error it is only lent.
type CauseFn<E, Cause> = Box<dyn Fn(StreamFailure<'_, E>) -> Cause + Send + Sync>;

/// The stage that tells `report` how the stream went, once. `cause` keeps what the report needs
/// of a failure, whose error it is only lent.
pub(crate) fn stream_reporter<E, Cause, R, F, S>(
    broke: fn(&E) -> AttemptError,
    cause: S,
    report: R,
) -> StreamReporter<E, Cause>
where
    R: Fn(Outcome<Cause>) -> F + Send + Sync + 'static,
    F: Future<Output = ()> + Send + 'static,
    S: Fn(StreamFailure<'_, E>) -> Cause + Send + Sync + 'static,
{
    StreamReporter {
        counted: Some(Counts::default()),
        read: false,
        broke,
        report: Box::new(move |outcome| Box::pin(report(outcome))),
        cause: Box::new(cause),
    }
}

impl<E, Cause> StreamReporter<E, Cause> {
    fn report_outcome(
        &mut self,
        outcome: impl FnOnce(&mut Self, Counts) -> Outcome<Cause>,
    ) -> Option<Report> {
        let counted = self.counted.take()?;
        let outcome = outcome(self, counted);
        Some((self.report)(outcome))
    }
}

impl<E, Cause> Stage<E> for StreamReporter<E, Cause>
where
    E: Send + 'static,
    Cause: Send + 'static,
{
    fn reads(&self) -> bool {
        true
    }

    fn block(&mut self, _: &mut SseBlock, reading: Option<&Reading>) -> Option<Report> {
        let counted = self.counted?;
        self.read = true;
        match reading {
            Some(Reading {
                kind: Kind::Failed { status, data },
                ..
            }) => self.report_outcome(|reporter, counted| Outcome::Failed {
                counted,
                error: AttemptError::from_provider(*status, data, None),
                cause: (reporter.cause)(StreamFailure::Event {
                    status: *status,
                    data,
                }),
            }),
            Some(Reading {
                usage: Some(usage), ..
            }) => {
                self.counted = Some(usage.over(counted));
                None
            }
            Some(Reading { usage: None, .. }) | None => None,
        }
    }

    fn broke(&mut self, error: &E) -> Option<Report> {
        self.report_outcome(|reporter, counted| Outcome::Failed {
            counted,
            error: (reporter.broke)(error),
            cause: (reporter.cause)(StreamFailure::Broke(error)),
        })
    }

    fn on_end(&mut self) -> Option<Report> {
        self.report_outcome(|_, counted| Outcome::Ended(counted))
    }

    /// A stream dropped before its outcome was known reports that it was dropped, with what it
    /// counted once any of it was read.
    fn on_drop(&mut self) -> Option<Report> {
        self.report_outcome(|reporter, counted| {
            if reporter.read {
                Outcome::Dropped(counted)
            } else {
                Outcome::Abandoned
            }
        })
    }
}

/// The model `deployment` served, when it is a copy filled from a wildcard pattern: its outcomes
/// count and cool for that model alone.
fn served_model(deployment: &Deployment) -> Option<String> {
    deployment
        .filled_from
        .is_some()
        .then(|| deployment.params.model.clone())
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
        usage_model: served_model(deployment),
        ..FailureReport::default()
    };
    if let Err(error) = router
        .report_failure(cache, &deployment.id, failure, report)
        .await
    {
        tracing::warn!(deployment_id = %deployment.id, %error, "stream failure was not recorded");
    }
}

/// The stage that reports the outcome of a stream `deployment` serves to the router. `cost` is
/// what the attempt settled the stream's cost as, whose meter may count the output of a stream
/// that ended before its final usage.
pub(crate) fn reporting_outcome<H: routing::Host>(
    gateway: &Gateway<H>,
    deployment: &Arc<Deployment>,
    cost: Option<Cost>,
) -> impl Stage<litellm_host_http::Error<InferenceError>> {
    let router = gateway.router.clone();
    let routing = gateway.routing.clone();
    let deployment = deployment.clone();
    stream_reporter(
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
                        counted.with_priced_output(cost.as_ref()).total()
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
                        SuccessReport {
                            usage_model: served_model(&deployment),
                            ..SuccessReport::default()
                        },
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
    use crate::{observed_stream::ObservedStream, stream_event::Read};
    use futures_util::stream::BoxStream;

    /// `blocks` as they are, with `report` told how the stream went, once.
    fn watched<E, C, R, F, S>(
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
        ObservedStream::new(blocks, read)
            .with(stream_reporter(broke, cause, report))
            .boxed()
    }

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
