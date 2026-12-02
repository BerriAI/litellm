//! Rules of the built-in trace reads (design §8.23.13, §16.1 #5; plan P9 Task 53b): who sees which
//! traces, which window a read may cover and how big a page is. A trace is the set of request log
//! rows that share a `trace_id`; a span is one such row. Nothing here carries a request or a
//! response body.

use jiff::{SignedDuration, Timestamp};

use crate::admin::{VisibleScope, visible_scope};
use crate::authz::{AdminResource, Caller, Subject};
use crate::ids::ApiKeyId;

/// Hours a read covers when the caller names no window.
pub const DEFAULT_WINDOW_HOURS: i64 = 24;
/// The widest window of one read, in days: the request log reads are pruned by partition.
pub const MAX_WINDOW_DAYS: i64 = 31;
pub const PAGE_DEFAULT: u32 = 50;
pub const PAGE_MAX: u32 = 200;

/// The traces a caller may read.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TraceScope {
    /// Every trace: platform roles that read the request log.
    All,
    /// Exactly the rows the request log shows the caller (`visible_scope` of the request log
    /// resource, own-object access included); never `Platform` or `Nothing`.
    Visible(VisibleScope),
    /// Only the rows of this one key: a key that may not read the request log as an administrator
    /// sees its own traffic and nothing of its owner's other keys.
    Key(ApiKeyId),
    /// Nothing.
    Nothing,
}

/// The scope of `subject`, derived from the request log's visible scope so that a trace is
/// visible exactly where its request log row is. A key (or external caller) without the
/// admin-read scope has no such scope; a key then reads its own rows, no other row of its owner.
pub fn scope_of(subject: &Subject) -> TraceScope {
    let own_key = match &subject.caller {
        Caller::Key { key, .. } => Some(*key),
        _ => None,
    };
    match visible_scope(subject, AdminResource::RequestLogs) {
        VisibleScope::Platform => TraceScope::All,
        VisibleScope::Nothing => own_key.map_or(TraceScope::Nothing, TraceScope::Key),
        visible => TraceScope::Visible(visible),
    }
}

/// A half-open time window `[from, to)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Window {
    pub from: Timestamp,
    pub to: Timestamp,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum WindowError {
    #[error("the window is empty: `to` must be after `from` and after the retention start")]
    Empty,
    #[error("the window is at most 31 days")]
    TooWide,
}

/// The window of a read: `to` defaults to `now`, `from` to a day before `to`; the start never
/// reaches before the retention of the request log details.
pub fn window(
    now: Timestamp,
    from: Option<Timestamp>,
    to: Option<Timestamp>,
    retention_days: u32,
) -> Result<Window, WindowError> {
    let to = to.unwrap_or(now);
    let from = from.unwrap_or_else(|| shifted(to, -DEFAULT_WINDOW_HOURS));
    if to <= from {
        return Err(WindowError::Empty);
    }
    if to.duration_since(from) > SignedDuration::from_hours(24 * MAX_WINDOW_DAYS) {
        return Err(WindowError::TooWide);
    }
    let earliest = shifted(now, -24 * i64::from(retention_days));
    let from = from.max(earliest);
    if to <= from {
        return Err(WindowError::Empty);
    }
    Ok(Window { from, to })
}

/// The window of a lookup by id: everything inside the retention.
pub fn retention_window(now: Timestamp, retention_days: u32) -> Window {
    Window {
        from: shifted(now, -24 * i64::from(retention_days)),
        to: shifted(now, 1),
    }
}

fn shifted(at: Timestamp, hours: i64) -> Timestamp {
    at.checked_add(SignedDuration::from_hours(hours))
        .unwrap_or(at)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("the page size must be between 1 and 200")]
pub struct PageError;

/// The page size asked for, or the default.
pub fn page_size(requested: Option<u32>) -> Result<u32, PageError> {
    match requested {
        None => Ok(PAGE_DEFAULT),
        Some(size) if (1..=PAGE_MAX).contains(&size) => Ok(size),
        Some(_) => Err(PageError),
    }
}

/// Where the next page of traces starts: after the trace that began at `started_at` with this id.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TraceCursor {
    pub started_at: Timestamp,
    pub trace_id: String,
}

/// One trace: its spans folded to counts.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TraceSummary {
    pub trace_id: String,
    pub started_at: Timestamp,
    pub last_started_at: Timestamp,
    pub spans: i64,
    pub errors: i64,
    pub duration_ms: i64,
}

/// The spans of one agent inside a window.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AgentTraceSummary {
    pub agent_id: ulid::Ulid,
    pub spans: i64,
    pub errors: i64,
    pub traces: i64,
    pub first_at: Timestamp,
    pub last_at: Timestamp,
}

/// One span: the metadata of a request log row, never a body.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpanSummary {
    pub span_id: String,
    pub trace_id: String,
    pub started_at: Timestamp,
    pub duration_ms: Option<i32>,
    pub ttft_ms: Option<i32>,
    pub surface: String,
    pub route_family: String,
    pub http_status: Option<i16>,
    pub outcome: String,
    pub error_code: Option<String>,
    pub error_message: Option<String>,
    pub upstream_status: Option<i16>,
    pub org_id: Option<ulid::Ulid>,
    pub team_id: Option<ulid::Ulid>,
    pub user_id: Option<ulid::Ulid>,
    pub key_id: Option<ulid::Ulid>,
    pub agent_id: Option<ulid::Ulid>,
    pub session_id: Option<String>,
    pub served_group_id: Option<ulid::Ulid>,
    pub deployment_id: Option<ulid::Ulid>,
    pub provider: Option<String>,
    pub attempts: Option<i16>,
    pub mcp_server_id: Option<ulid::Ulid>,
    pub tool_name: Option<String>,
}

impl SpanSummary {
    /// Whether the span ended in anything but a success.
    pub fn failed(&self) -> bool {
        self.outcome != "success"
    }
}
