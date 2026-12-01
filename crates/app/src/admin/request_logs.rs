//! The request log resources (design §8.26.5, §8.11.8; plan P10 Task 30): list, one request, its
//! body, a session's requests and erasure requests.
//!
//! The rows a caller sees are decided in SQL by its visible scope. A body is read only by those
//! who hold `request_logs:read_body`; the organization admin does not (the pinned rule `oa_body`,
//! a recorded deviation: the stricter reading of §8.11.8), and every read is audited before the
//! content is opened.

use std::sync::Arc;

use jiff::{SignedDuration, Timestamp};
use litellm_domain::admin::{VisibleScope, visible_scope};
use litellm_domain::authz::{Action, AdminResource, Decision, Target, authorize};
use litellm_domain::ids::{EventId, OrgId, RequestId, TeamId};
use litellm_ports::blob::ChunkSealer;
use litellm_ports::clock::{Clock, IdGen};
use litellm_ports::idempotency::principal_id;
pub use litellm_ports::request_log::{ErasureSubject, LedgerLine, LogCursor, LogFilter, LogRow};
use litellm_ports::request_log::{RequestLogError, RequestLogQuery};
use sha2::{Digest, Sha256};

use super::failure::{AdminFailure, FieldError};
use super::tenancy::audit_entry;
use super::Actor;

/// The longest window of a list.
pub const MAX_WINDOW_DAYS: i64 = 31;
/// Beyond this a list needs a selective filter.
pub const UNFILTERED_WINDOW_DAYS: i64 = 7;
/// The default window of a session's requests.
pub const SESSION_DEFAULT_DAYS: i64 = 7;
pub const MAX_LIMIT: u32 = 200;

/// A list request: the window and filters as the caller stated them.
#[derive(Debug, Clone)]
pub struct ListRequest {
    pub from: Timestamp,
    pub to: Timestamp,
    pub filter: LogFilter,
    /// `user_id=me`: narrow to the calling user.
    pub me: bool,
    pub cursor: Option<LogCursor>,
    pub limit: u32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct LogPage {
    pub rows: Vec<LogRow>,
    pub next: Option<LogCursor>,
}

/// One request: its metadata beside the ledger lines of the same `request_id`.
#[derive(Debug, Clone, PartialEq)]
pub struct LogDetail {
    pub row: LogRow,
    pub ledger: Vec<LedgerLine>,
}

/// The opened body of a request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BodyView {
    pub request: String,
    pub response: String,
    pub upstream_request: Option<String>,
    pub truncated: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ErasureRequest {
    pub org: Option<OrgId>,
    pub subject: ErasureSubject,
}

fn invalid(path: &str, reason: &str) -> AdminFailure {
    AdminFailure::Validation {
        fields: vec![FieldError {
            path: path.to_owned(),
            reason: reason.to_owned(),
        }],
    }
}

fn fail(error: RequestLogError) -> AdminFailure {
    match error {
        RequestLogError::Timeout => AdminFailure::QueryTimeout,
        RequestLogError::IdempotencyMismatch => AdminFailure::IdempotencyMismatch,
        other => {
            tracing::error!(error = %other, "a request log read or write failed");
            AdminFailure::Persistence
        }
    }
}

/// Whether the filter names something selective enough to bound a scan over a wide window.
fn is_selective(f: &LogFilter, me: bool) -> bool {
    me || f.org_id.is_some()
        || f.team_id.is_some()
        || f.key_id.is_some()
        || f.user_id.is_some()
        || f.session_id.is_some()
        || f.trace_id.is_some()
        || f.request_id_prefix.is_some()
        || f.tool.is_some()
        || f.mcp_server_id.is_some()
}

fn check_window(from: Timestamp, to: Timestamp) -> Result<SignedDuration, AdminFailure> {
    if to <= from {
        return Err(invalid("to", "must be after from"));
    }
    let span = to.duration_since(from);
    if span > SignedDuration::from_hours(24 * MAX_WINDOW_DAYS) {
        return Err(invalid("to", "the window is at most 31 days"));
    }
    Ok(span)
}

fn org_of(row: &LogRow) -> Option<OrgId> {
    row.org_id.map(OrgId::new)
}

fn team_of(row: &LogRow) -> Option<TeamId> {
    row.team_id.map(TeamId::new)
}

pub struct RequestLogAdmin<Q, G, C> {
    query: Q,
    sealer: Arc<dyn ChunkSealer>,
    ids: G,
    clock: C,
}

impl<Q: RequestLogQuery, G: IdGen, C: Clock> RequestLogAdmin<Q, G, C> {
    pub fn new(query: Q, sealer: Arc<dyn ChunkSealer>, ids: G, clock: C) -> Self {
        Self {
            query,
            sealer,
            ids,
            clock,
        }
    }

    fn scope(actor: &Actor) -> Result<VisibleScope, AdminFailure> {
        match visible_scope(&actor.subject, AdminResource::RequestLogs) {
            VisibleScope::Nothing => Err(AdminFailure::Forbidden),
            scope => Ok(scope),
        }
    }

    fn me(actor: &Actor) -> Option<ulid::Ulid> {
        use litellm_domain::authz::Caller;
        match actor.subject.caller {
            Caller::Session { user }
            | Caller::Key {
                owner_user: Some(user),
                ..
            }
            | Caller::External {
                user: Some(user), ..
            } => Some(user.ulid()),
            _ => None,
        }
    }

    pub async fn list(&self, actor: &Actor, mut req: ListRequest) -> Result<LogPage, AdminFailure> {
        let scope = Self::scope(actor)?;
        let span = check_window(req.from, req.to)?;
        if req.limit == 0 || req.limit > MAX_LIMIT {
            return Err(invalid("limit", "must be between 1 and 200"));
        }
        if req.me {
            req.filter.user_id = Some(Self::me(actor).ok_or_else(|| {
                invalid("user_id", "`me` needs a caller that is a user")
            })?);
        }
        if span > SignedDuration::from_hours(24 * UNFILTERED_WINDOW_DAYS)
            && !is_selective(&req.filter, req.me)
        {
            return Err(invalid(
                "filter",
                "a window over 7 days needs org_id, team_id, key_id, user_id, session_id, trace_id, request_id_prefix, tool or mcp_server_id",
            ));
        }
        // One row more than asked tells whether a next page exists.
        let mut rows = self
            .query
            .list(
                &scope,
                req.from,
                req.to,
                &req.filter,
                req.cursor.as_ref(),
                req.limit + 1,
            )
            .await
            .map_err(fail)?;
        let more = rows.len() > req.limit as usize;
        rows.truncate(req.limit as usize);
        let next = more
            .then(|| rows.last())
            .flatten()
            .map(|r| LogCursor {
                started_at: r.started_at,
                request_id: r.request_id.clone(),
            });
        Ok(LogPage { rows, next })
    }

    /// The time a request id names, or `NotFound` for an id that is not one.
    fn when(request_id: &str) -> Result<Timestamp, AdminFailure> {
        let id: RequestId = request_id.parse().map_err(|_| AdminFailure::NotFound)?;
        Timestamp::from_millisecond(i64::try_from(id.timestamp_ms()).unwrap_or(i64::MAX))
            .map_err(|_| AdminFailure::NotFound)
    }

    pub async fn get(&self, actor: &Actor, request_id: &str) -> Result<LogDetail, AdminFailure> {
        let scope = Self::scope(actor)?;
        let around = Self::when(request_id)?;
        self.query
            .get(&scope, request_id, around)
            .await
            .map_err(fail)?
            .map(|(row, ledger)| LogDetail { row, ledger })
            .ok_or(AdminFailure::NotFound)
    }

    /// The body of a request. A request the caller cannot see is `NotFound`; one it sees but may
    /// not read the body of is `Forbidden`. The audit row is written first: when it cannot be
    /// written nothing is opened.
    pub async fn body(&self, actor: &Actor, request_id: &str) -> Result<BodyView, AdminFailure> {
        let scope = Self::scope(actor)?;
        let around = Self::when(request_id)?;
        let (row, _) = self
            .query
            .get(&scope, request_id, around)
            .await
            .map_err(fail)?
            .ok_or(AdminFailure::NotFound)?;
        let target = Target {
            org: org_of(&row),
            team: team_of(&row),
            ..Target::default()
        };
        match authorize(&actor.subject, &Action::ReadRequestLogBody, &target) {
            Decision::Allow => {}
            Decision::Deny(_) => return Err(AdminFailure::Forbidden),
        }
        if !row.body_stored {
            return Err(AdminFailure::NotFound);
        }
        let sealed = self
            .query
            .body(&scope, request_id, around)
            .await
            .map_err(fail)?
            .ok_or(AdminFailure::NotFound)?;
        let audit = audit_entry(actor, EventId::new(self.ids.ulid()));
        self.query
            .audit_body_read(&audit, request_id, org_of(&row), team_of(&row))
            .await
            .map_err(fail)?;
        let open = |part: &'static str, bytes: Vec<u8>| {
            let aad = format!("request_log:{request_id}:{part}");
            let sealer = Arc::clone(&self.sealer);
            let team = sealed.team_id;
            async move {
                sealer
                    .open(team, aad.as_bytes(), &bytes)
                    .await
                    .map_err(|_| AdminFailure::Persistence)
                    .map(|plain| String::from_utf8_lossy(&plain).into_owned())
            }
        };
        let request = open("request", sealed.request.clone().unwrap_or_default()).await?;
        let response = open("response", sealed.response.clone().unwrap_or_default()).await?;
        let upstream_request = match sealed.upstream_request.clone() {
            Some(bytes) => Some(open("upstream", bytes).await?),
            None => None,
        };
        Ok(BodyView {
            request,
            response,
            upstream_request,
            truncated: sealed.truncated,
        })
    }

    /// The requests of a session; `from` and `to` default to the last 7 days.
    pub async fn session(
        &self,
        actor: &Actor,
        session_id: &str,
        from: Option<Timestamp>,
        to: Option<Timestamp>,
        cursor: Option<LogCursor>,
        limit: u32,
    ) -> Result<LogPage, AdminFailure> {
        let now = self.clock.now();
        let to = to.unwrap_or(now);
        let from = match from {
            Some(from) => from,
            None => to
                .checked_sub(SignedDuration::from_hours(24 * SESSION_DEFAULT_DAYS))
                .map_err(|_| invalid("from", "is out of range"))?,
        };
        let filter = LogFilter {
            session_id: Some(session_id.to_owned()),
            ..LogFilter::default()
        };
        self.list(
            actor,
            ListRequest {
                from,
                to,
                filter,
                me: false,
                cursor,
                limit,
            },
        )
        .await
    }

    /// Records an erasure of one user's or end user's logs. The subject must belong to the
    /// organization the request names, and an organization administrator can only name its own.
    /// `key` is the caller's idempotency key: the request id is derived from it and the caller,
    /// so a retry answers with the same id and a changed request under it is refused.
    pub async fn erase(
        &self,
        actor: &Actor,
        key: &str,
        req: ErasureRequest,
    ) -> Result<ulid::Ulid, AdminFailure> {
        let target = Target {
            org: req.org,
            ..Target::default()
        };
        match authorize(&actor.subject, &Action::EraseRequestLogs, &target) {
            Decision::Allow => {}
            Decision::Deny(_) => return Err(AdminFailure::Forbidden),
        }
        if let Some(org) = req.org
            && !self
                .query
                .subject_in_org(org, req.subject)
                .await
                .map_err(fail)?
        {
            return Err(AdminFailure::Forbidden);
        }
        let digest = Sha256::digest(
            [principal_id(actor).as_bytes(), b"\0", key.as_bytes()].concat(),
        );
        let mut raw = [0u8; 16];
        raw.copy_from_slice(&digest[..16]);
        let id = ulid::Ulid::from(u128::from_be_bytes(raw));
        let audit = audit_entry(actor, EventId::new(self.ids.ulid()));
        self.query
            .create_erasure(&audit, id, req.org, req.subject)
            .await
            .map_err(fail)?;
        Ok(id)
    }
}

/// What the HTTP layer needs from the request log resources.
pub trait RequestLogFlows: Send + Sync + 'static {
    fn list(
        &self,
        actor: &Actor,
        req: ListRequest,
    ) -> impl std::future::Future<Output = Result<LogPage, AdminFailure>> + Send;

    fn get(
        &self,
        actor: &Actor,
        request_id: &str,
    ) -> impl std::future::Future<Output = Result<LogDetail, AdminFailure>> + Send;

    fn body(
        &self,
        actor: &Actor,
        request_id: &str,
    ) -> impl std::future::Future<Output = Result<BodyView, AdminFailure>> + Send;

    fn session(
        &self,
        actor: &Actor,
        session_id: &str,
        from: Option<Timestamp>,
        to: Option<Timestamp>,
        cursor: Option<LogCursor>,
        limit: u32,
    ) -> impl std::future::Future<Output = Result<LogPage, AdminFailure>> + Send;

    fn erase(
        &self,
        actor: &Actor,
        key: &str,
        req: ErasureRequest,
    ) -> impl std::future::Future<Output = Result<ulid::Ulid, AdminFailure>> + Send;
}

impl<Q: RequestLogQuery + 'static, G: IdGen + 'static, C: Clock + 'static> RequestLogFlows
    for RequestLogAdmin<Q, G, C>
{
    async fn list(&self, actor: &Actor, req: ListRequest) -> Result<LogPage, AdminFailure> {
        RequestLogAdmin::list(self, actor, req).await
    }

    async fn get(&self, actor: &Actor, request_id: &str) -> Result<LogDetail, AdminFailure> {
        RequestLogAdmin::get(self, actor, request_id).await
    }

    async fn body(&self, actor: &Actor, request_id: &str) -> Result<BodyView, AdminFailure> {
        RequestLogAdmin::body(self, actor, request_id).await
    }

    async fn session(
        &self,
        actor: &Actor,
        session_id: &str,
        from: Option<Timestamp>,
        to: Option<Timestamp>,
        cursor: Option<LogCursor>,
        limit: u32,
    ) -> Result<LogPage, AdminFailure> {
        RequestLogAdmin::session(self, actor, session_id, from, to, cursor, limit).await
    }

    async fn erase(
        &self,
        actor: &Actor,
        key: &str,
        req: ErasureRequest,
    ) -> Result<ulid::Ulid, AdminFailure> {
        RequestLogAdmin::erase(self, actor, key, req).await
    }
}
