//! The analytics resources (design §8.26.5; plan P10 Task 31): counts from the rollups, money from
//! the ledger's rollups, a prompt-cache leak report from the request log. A window is at most 366
//! days (31 for the leak report); the visible scope is the caller's `analytics:read` scope.

use jiff::ToSpan;
use litellm_domain::admin::{VisibleScope, visible_scope};
use litellm_domain::authz::AdminResource;
use litellm_ports::request_log::{
    CacheRate, ClientActivity, ClientUser, DailyCacheTokens, DailyCount, DayWindow, ErrorReport,
    GuardrailStat, Insight, LeakyKey, RequestLogError, TagActivity, ToolStat,
};

use super::Actor;
use super::failure::{AdminFailure, FieldError};
pub use litellm_ports::request_log::{AnalyticsQuery, RequestGrouping};

pub const MAX_WINDOW_DAYS: i32 = 366;
pub const MAX_LEAKY_WINDOW_DAYS: i32 = 31;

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
}
