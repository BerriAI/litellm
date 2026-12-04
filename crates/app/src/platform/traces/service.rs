//! The trace use cases. What a caller sees is decided by [`scope_of`] and applied by the
//! repository inside its query; a trace or span outside the scope is `NotFound`, exactly like one
//! that does not exist. Spans are metadata, never a body.

use std::future::Future;

use jiff::Timestamp;
use litellm_domain::platform::traces::{
    AgentTraceSummary, PageError, SpanSummary, TraceCursor, TraceSummary, WindowError, page_size,
    retention_window, scope_of, window,
};
use litellm_ports::clock::Clock;
use litellm_ports::platform::{TraceReadError, TraceReadRepo};

use crate::auth::Principal;

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum TraceError {
    #[error("traces are not configured")]
    NotConfigured,
    #[error("not found")]
    NotFound,
    #[error("{0}")]
    InvalidWindow(WindowError),
    #[error("the page size must be between 1 and 200")]
    InvalidPage,
    #[error("the trace query timed out")]
    Timeout,
    #[error("the service is unavailable")]
    Unavailable,
}

impl From<WindowError> for TraceError {
    fn from(error: WindowError) -> Self {
        TraceError::InvalidWindow(error)
    }
}

impl From<PageError> for TraceError {
    fn from(_: PageError) -> Self {
        TraceError::InvalidPage
    }
}

impl From<TraceReadError> for TraceError {
    fn from(error: TraceReadError) -> Self {
        match error {
            TraceReadError::NotConfigured => TraceError::NotConfigured,
            TraceReadError::Timeout => TraceError::Timeout,
            TraceReadError::Db(detail) => {
                tracing::error!(%detail, "a trace read failed");
                TraceError::Unavailable
            }
        }
    }
}

/// What the service reads from the configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TraceConfig {
    /// Days the request log details are kept: a read never reaches further back.
    pub retention_days: u32,
    /// Most spans one trace read returns.
    pub max_spans: u32,
}

/// A page of traces and where the next one starts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TracePage {
    pub traces: Vec<TraceSummary>,
    pub next: Option<TraceCursor>,
}

pub trait TraceFlows: Send + Sync + 'static {
    fn list(
        &self,
        principal: &Principal,
        from: Option<Timestamp>,
        to: Option<Timestamp>,
        cursor: Option<TraceCursor>,
        limit: Option<u32>,
    ) -> impl Future<Output = Result<TracePage, TraceError>> + Send;

    fn agents(
        &self,
        principal: &Principal,
        from: Option<Timestamp>,
        to: Option<Timestamp>,
    ) -> impl Future<Output = Result<Vec<AgentTraceSummary>, TraceError>> + Send;

    fn trace(
        &self,
        principal: &Principal,
        trace_id: &str,
    ) -> impl Future<Output = Result<Vec<SpanSummary>, TraceError>> + Send;

    fn span(
        &self,
        principal: &Principal,
        trace_id: &str,
        span_id: &str,
    ) -> impl Future<Output = Result<SpanSummary, TraceError>> + Send;

    /// The error of a span that failed; a span that succeeded has none, so it is `NotFound`.
    fn span_error(
        &self,
        principal: &Principal,
        trace_id: &str,
        span_id: &str,
    ) -> impl Future<Output = Result<SpanSummary, TraceError>> + Send;
}

/// The repository of an instance with no request log behind it: every read is refused.
pub struct NotConfiguredTraceRepo;

impl TraceReadRepo for NotConfiguredTraceRepo {
    fn traces<'a>(
        &'a self,
        _: &'a litellm_domain::platform::traces::TraceScope,
        _: litellm_domain::platform::traces::Window,
        _: Option<&'a TraceCursor>,
        _: u32,
    ) -> futures_util::future::BoxFuture<'a, Result<Vec<TraceSummary>, TraceReadError>> {
        Box::pin(std::future::ready(Err(TraceReadError::NotConfigured)))
    }

    fn agents<'a>(
        &'a self,
        _: &'a litellm_domain::platform::traces::TraceScope,
        _: litellm_domain::platform::traces::Window,
    ) -> futures_util::future::BoxFuture<'a, Result<Vec<AgentTraceSummary>, TraceReadError>> {
        Box::pin(std::future::ready(Err(TraceReadError::NotConfigured)))
    }

    fn spans<'a>(
        &'a self,
        _: &'a litellm_domain::platform::traces::TraceScope,
        _: litellm_domain::platform::traces::Window,
        _: &'a str,
        _: u32,
    ) -> futures_util::future::BoxFuture<'a, Result<Vec<SpanSummary>, TraceReadError>> {
        Box::pin(std::future::ready(Err(TraceReadError::NotConfigured)))
    }

    fn span<'a>(
        &'a self,
        _: &'a litellm_domain::platform::traces::TraceScope,
        _: litellm_domain::platform::traces::Window,
        _: &'a str,
        _: &'a str,
    ) -> futures_util::future::BoxFuture<'a, Result<Option<SpanSummary>, TraceReadError>> {
        Box::pin(std::future::ready(Err(TraceReadError::NotConfigured)))
    }
}

pub struct TraceService<R, C> {
    repo: R,
    clock: C,
    cfg: TraceConfig,
}

impl<R: TraceReadRepo, C: Clock> TraceService<R, C> {
    pub fn new(repo: R, clock: C, cfg: TraceConfig) -> Self {
        TraceService { repo, clock, cfg }
    }
}

impl<R: TraceReadRepo + 'static, C: Clock + 'static> TraceFlows for TraceService<R, C> {
    async fn list(
        &self,
        principal: &Principal,
        from: Option<Timestamp>,
        to: Option<Timestamp>,
        cursor: Option<TraceCursor>,
        limit: Option<u32>,
    ) -> Result<TracePage, TraceError> {
        let window = window(self.clock.now(), from, to, self.cfg.retention_days)?;
        let limit = page_size(limit)?;
        let scope = scope_of(&principal.subject);
        // One row more than asked tells whether a next page exists.
        let mut traces = self
            .repo
            .traces(&scope, window, cursor.as_ref(), limit + 1)
            .await?;
        let more = traces.len() > limit as usize;
        traces.truncate(limit as usize);
        let next = more
            .then(|| traces.last())
            .flatten()
            .map(|last| TraceCursor {
                started_at: last.started_at,
                trace_id: last.trace_id.clone(),
            });
        Ok(TracePage { traces, next })
    }

    async fn agents(
        &self,
        principal: &Principal,
        from: Option<Timestamp>,
        to: Option<Timestamp>,
    ) -> Result<Vec<AgentTraceSummary>, TraceError> {
        let window = window(self.clock.now(), from, to, self.cfg.retention_days)?;
        let scope = scope_of(&principal.subject);
        Ok(self.repo.agents(&scope, window).await?)
    }

    async fn trace(
        &self,
        principal: &Principal,
        trace_id: &str,
    ) -> Result<Vec<SpanSummary>, TraceError> {
        let window = retention_window(self.clock.now(), self.cfg.retention_days);
        let scope = scope_of(&principal.subject);
        let spans = self
            .repo
            .spans(&scope, window, trace_id, self.cfg.max_spans)
            .await?;
        if spans.is_empty() {
            return Err(TraceError::NotFound);
        }
        Ok(spans)
    }

    async fn span(
        &self,
        principal: &Principal,
        trace_id: &str,
        span_id: &str,
    ) -> Result<SpanSummary, TraceError> {
        let window = retention_window(self.clock.now(), self.cfg.retention_days);
        let scope = scope_of(&principal.subject);
        self.repo
            .span(&scope, window, trace_id, span_id)
            .await?
            .ok_or(TraceError::NotFound)
    }

    async fn span_error(
        &self,
        principal: &Principal,
        trace_id: &str,
        span_id: &str,
    ) -> Result<SpanSummary, TraceError> {
        let span = self.span(principal, trace_id, span_id).await?;
        if span.failed() {
            Ok(span)
        } else {
            Err(TraceError::NotFound)
        }
    }
}
