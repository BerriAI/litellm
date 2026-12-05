//! The analytics resources (design §8.26.5; plan P10 Task 31): counts from the rollups, money from
//! the ledger's rollups, a prompt-cache leak report from the request log. A window is at most 366
//! days (31 for the leak report); the visible scope is the caller's `analytics:read` scope.

use jiff::ToSpan;
use litellm_domain::admin::{VisibleScope, visible_scope};
use litellm_domain::authz::AdminResource;
use litellm_ports::request_log::{
    CacheRate, ClientActivity, ClientUser, DailyCacheTokens, DailyCount, DayWindow,
    DeploymentReport, ErrorReport, GuardrailStat, Insight, KeySpend, LeakyKey, Ranked,
    RequestLogError, Requester, TagActivity, ToolStat, UserSpend,
};

use super::Actor;
use super::failure::{AdminFailure, FieldError};
pub use litellm_ports::request_log::{
    AnalyticsQuery, DeploymentQuery, KeyBreakdown, KeyOwner, Paging, RequestGrouping,
    RequesterKind, UserOwner,
};

pub const MAX_WINDOW_DAYS: i32 = 366;
pub const MAX_LEAKY_WINDOW_DAYS: i32 = 31;
/// The rows one page of a ranked report may hold; a larger `limit` is refused, not cut.
pub const MAX_PAGE_LIMIT: u32 = 200;
pub const DEFAULT_PAGE_LIMIT: u32 = 50;
/// The deepest a ranked report may be paged; a larger `offset` is refused.
pub const MAX_PAGE_OFFSET: u32 = 10_000;
/// The longest `search` text of a ranked report.
pub const MAX_SEARCH_CHARS: usize = 64;
/// The largest slow-request threshold of the deployment report (one hour).
pub const MAX_SLOW_MS: u32 = 3_600_000;

/// A page of a ranked report from the caller's `limit` and `offset`: either beyond its cap is
/// refused.
pub fn paging(limit: Option<u32>, offset: Option<u32>) -> Result<Paging, AdminFailure> {
    let limit = limit.unwrap_or(DEFAULT_PAGE_LIMIT);
    if !(1..=MAX_PAGE_LIMIT).contains(&limit) {
        return Err(invalid("limit", "must be between 1 and 200"));
    }
    let offset = offset.unwrap_or(0);
    if offset > MAX_PAGE_OFFSET {
        return Err(invalid("offset", "must be at most 10000"));
    }
    Ok(Paging { limit, offset })
}

/// A `search` text: trimmed, not empty and at most [`MAX_SEARCH_CHARS`] characters.
pub fn search_text(search: Option<String>) -> Result<Option<String>, AdminFailure> {
    let Some(text) = search else {
        return Ok(None);
    };
    let text = text.trim();
    if text.is_empty() {
        return Err(invalid("search", "must not be empty"));
    }
    if text.chars().count() > MAX_SEARCH_CHARS {
        return Err(invalid("search", "must be at most 64 characters"));
    }
    Ok(Some(text.to_owned()))
}

/// The first and last day of a window, both included.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Days {
    pub from: jiff::civil::Date,
    pub to: jiff::civil::Date,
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
        other => {
            tracing::error!(error = %other, "an analytics read failed");
            AdminFailure::Persistence
        }
    }
}

fn window(d: Days, max_days: i32) -> Result<DayWindow, AdminFailure> {
    if d.to < d.from {
        return Err(invalid("to", "must not be before from"));
    }
    let end =
        d.to.checked_add(1.day())
            .map_err(|_| invalid("to", "is out of range"))?;
    let span = d
        .from
        .until((jiff::Unit::Day, end))
        .map_err(|_| invalid("from", "is out of range"))?
        .get_days();
    if span > max_days {
        return Err(invalid(
            "to",
            if max_days == MAX_LEAKY_WINDOW_DAYS {
                "the window is at most 31 days"
            } else {
                "the window is at most 366 days"
            },
        ));
    }
    Ok(DayWindow {
        from: d.from,
        to: end,
    })
}

pub struct AnalyticsAdmin<A> {
    query: A,
}

impl<A: AnalyticsQuery> AnalyticsAdmin<A> {
    pub fn new(query: A) -> Self {
        Self { query }
    }

    fn scope(actor: &Actor) -> Result<VisibleScope, AdminFailure> {
        match visible_scope(&actor.subject, AdminResource::Analytics) {
            VisibleScope::Nothing => Err(AdminFailure::Forbidden),
            scope => Ok(scope),
        }
    }

    pub async fn requests(
        &self,
        actor: &Actor,
        d: Days,
        grouping: RequestGrouping,
    ) -> Result<Vec<DailyCount>, AdminFailure> {
        let scope = Self::scope(actor)?;
        self.query
            .requests(&scope, window(d, MAX_WINDOW_DAYS)?, grouping)
            .await
            .map_err(fail)
    }

    pub async fn errors(&self, actor: &Actor, d: Days) -> Result<ErrorReport, AdminFailure> {
        let scope = Self::scope(actor)?;
        self.query
            .errors(&scope, window(d, MAX_WINDOW_DAYS)?)
            .await
            .map_err(fail)
    }

    pub async fn cache(&self, actor: &Actor, d: Days) -> Result<Vec<CacheRate>, AdminFailure> {
        let scope = Self::scope(actor)?;
        self.query
            .cache(&scope, window(d, MAX_WINDOW_DAYS)?)
            .await
            .map_err(fail)
    }

    pub async fn model_insights(
        &self,
        actor: &Actor,
        d: Days,
        weekly: bool,
    ) -> Result<Vec<Insight>, AdminFailure> {
        let scope = Self::scope(actor)?;
        self.query
            .model_insights(&scope, window(d, MAX_WINDOW_DAYS)?, weekly)
            .await
            .map_err(fail)
    }

    pub async fn user_agents(
        &self,
        actor: &Actor,
        d: Days,
    ) -> Result<(Vec<ClientActivity>, Vec<ClientUser>), AdminFailure> {
        let scope = Self::scope(actor)?;
        self.query
            .user_agents(&scope, window(d, MAX_WINDOW_DAYS)?)
            .await
            .map_err(fail)
    }

    pub async fn tools(&self, actor: &Actor, d: Days) -> Result<Vec<ToolStat>, AdminFailure> {
        let scope = Self::scope(actor)?;
        self.query
            .tools(&scope, window(d, MAX_WINDOW_DAYS)?)
            .await
            .map_err(fail)
    }

    pub async fn guardrails(
        &self,
        actor: &Actor,
        d: Days,
        guardrail: Option<ulid::Ulid>,
    ) -> Result<Vec<GuardrailStat>, AdminFailure> {
        let scope = Self::scope(actor)?;
        self.query
            .guardrails(&scope, window(d, MAX_WINDOW_DAYS)?, guardrail)
            .await
            .map_err(fail)
    }

    pub async fn leaky_keys(&self, actor: &Actor, d: Days) -> Result<Vec<LeakyKey>, AdminFailure> {
        let scope = Self::scope(actor)?;
        self.query
            .leaky_keys(&scope, window(d, MAX_LEAKY_WINDOW_DAYS)?)
            .await
            .map_err(fail)
    }

    /// Per day and tag, the requests, tokens and spend the ledger rolled up (organization scope).
    pub async fn tag_activity(
        &self,
        actor: &Actor,
        d: Days,
    ) -> Result<Vec<TagActivity>, AdminFailure> {
        let scope = Self::scope(actor)?;
        self.query
            .tag_activity(&scope, window(d, MAX_WINDOW_DAYS)?)
            .await
            .map_err(fail)
    }

    /// The per-day cache read, cache write and uncached input tokens, from the detail rows, so the
    /// window is the one of the leak report.
    pub async fn prompt_caching(
        &self,
        actor: &Actor,
        d: Days,
    ) -> Result<Vec<DailyCacheTokens>, AdminFailure> {
        let scope = Self::scope(actor)?;
        self.query
            .prompt_caching(&scope, window(d, MAX_LEAKY_WINDOW_DAYS)?)
            .await
            .map_err(fail)
    }

    /// The visible keys of an owner ranked by their spend in the window; the money is the
    /// ledger's `key` rollups, or for an end user or an agent its `spend_events`.
    pub async fn key_spend(
        &self,
        actor: &Actor,
        d: Days,
        q: KeyBreakdown,
    ) -> Result<Ranked<KeySpend>, AdminFailure> {
        let scope = Self::scope(actor)?;
        self.query
            .key_spend(&scope, window(d, MAX_WINDOW_DAYS)?, &q)
            .await
            .map_err(fail)
    }

    /// The users of the visible memberships ranked by their spend in the window.
    pub async fn user_spend(
        &self,
        actor: &Actor,
        d: Days,
        owner: UserOwner,
        page: Paging,
    ) -> Result<Ranked<UserSpend>, AdminFailure> {
        let scope = Self::scope(actor)?;
        self.query
            .user_spend(&scope, window(d, MAX_WINDOW_DAYS)?, owner, page)
            .await
            .map_err(fail)
    }

    /// The users or end users that made visible requests in the window.
    pub async fn requesters(
        &self,
        actor: &Actor,
        d: Days,
        kind: RequesterKind,
        search: Option<&str>,
        page: Paging,
    ) -> Result<Ranked<Requester>, AdminFailure> {
        let scope = Self::scope(actor)?;
        self.query
            .requesters(&scope, window(d, MAX_WINDOW_DAYS)?, kind, search, page)
            .await
            .map_err(fail)
    }

    /// The deployments of one model group per day. The slow-request count reads the detail rows,
    /// so a query that asks for it has the 31-day window of the detail reports.
    pub async fn deployments(
        &self,
        actor: &Actor,
        d: Days,
        q: DeploymentQuery,
    ) -> Result<DeploymentReport, AdminFailure> {
        let scope = Self::scope(actor)?;
        let max_days = match q.slow_ms {
            None => MAX_WINDOW_DAYS,
            Some(ms) if (1..=MAX_SLOW_MS).contains(&ms) => MAX_LEAKY_WINDOW_DAYS,
            Some(_) => return Err(invalid("slow_ms", "must be between 1 and 3600000")),
        };
        self.query
            .deployments(&scope, window(d, max_days)?, q)
            .await
            .map_err(fail)
    }
}
