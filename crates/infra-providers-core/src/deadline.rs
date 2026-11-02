//! Attempt deadlines (§8.3), the one implementation adapters and the pipeline share: `ttft` to
//! the first stream item, `idle` between items, `total_non_stream` for a whole non-streaming
//! attempt, each start-relative limit clamped to the request budget.

use std::future::Future;
use std::time::{Duration, Instant};

use futures_util::{Stream, StreamExt, stream};
use litellm_domain::router::UpstreamErrorClass;
use litellm_ports::provider::UpstreamError;

use crate::error::sent_error;

/// `started + limit`, never later than the request budget.
pub fn attempt_deadline(started: Instant, limit: Duration, request_budget: Instant) -> Instant {
    started
        .checked_add(limit)
        .map_or(request_budget, |end| end.min(request_budget))
}

/// `attempt`'s result, or `Timeout` once `deadline` passes.
pub async fn complete_by<F, T>(attempt: F, deadline: Instant) -> Result<T, UpstreamError>
where
    F: Future<Output = Result<T, UpstreamError>>,
{
    tokio::time::timeout_at(tokio::time::Instant::from_std(deadline), attempt)
        .await
        .unwrap_or_else(|_| Err(sent_error(UpstreamErrorClass::Timeout)))
}

enum Limit {
    By(Instant),
    Within(Duration),
}

/// The first item must arrive by `first_by` (the ttft deadline), every later one within `idle`;
/// a missed limit ends the stream with `Timeout`.
pub fn stream_by<S, T>(
    inner: S,
    first_by: Instant,
    idle: Duration,
) -> impl Stream<Item = Result<T, UpstreamError>> + Send
where
    S: Stream<Item = Result<T, UpstreamError>> + Send,
    T: Send,
{
    let start = (Box::pin(inner), Limit::By(first_by));
    stream::unfold(Some(start), move |state| async move {
        let (mut inner, limit) = state?;
        let next = match limit {
            Limit::By(at) => {
                tokio::time::timeout_at(tokio::time::Instant::from_std(at), inner.next()).await
            }
            Limit::Within(within) => tokio::time::timeout(within, inner.next()).await,
        };
        match next {
            Ok(Some(item)) => Some((item, Some((inner, Limit::Within(idle))))),
            Ok(None) => None,
            Err(_) => Some((Err(sent_error(UpstreamErrorClass::Timeout)), None)),
        }
    })
}
