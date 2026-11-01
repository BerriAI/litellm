//! Rate-limit response headers and the 429 message text (appendix A.3.3.1 D-H1; plan D1).
//! Pure values: writing them to the HTTP response is P3.

use std::fmt;

use jiff::Timestamp;
use jiff::tz::TimeZone;

use crate::limits::{LimitScope, ScopeKind};

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct RateLimitHeaders {
    /// `x-ratelimit-{limit,remaining,reset}-{requests,tokens}` of the tightest scope.
    pub generic: Vec<(String, String)>,
    /// `x-ratelimit-{scope}-{limit,remaining}-{requests,tokens}` of every scope.
    pub per_scope: Vec<(String, String)>,
}

/// One scope's limits and what is left of them.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScopeUsage {
    pub scope: LimitScope,
    pub limit_requests: Option<u64>,
    pub remaining_requests: Option<u64>,
    pub limit_tokens: Option<u64>,
    pub remaining_tokens: Option<u64>,
    pub reset_ms: Option<u64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LimitKind {
    Requests,
    Tokens,
    Concurrency,
}

impl fmt::Display for LimitKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            LimitKind::Requests => "requests",
            LimitKind::Tokens => "tokens",
            LimitKind::Concurrency => "concurrency",
        })
    }
}

/// The v3 descriptor name of a scope kind, used in per-scope header names.
pub fn v3_scope_name(kind: ScopeKind) -> &'static str {
    match kind {
        ScopeKind::Key => "api_key",
        ScopeKind::Project => "project",
        ScopeKind::Team => "team",
        ScopeKind::Membership => "team_member",
        ScopeKind::Org => "organization",
        ScopeKind::EndUser => "end_user",
        ScopeKind::Tag => "tag",
        ScopeKind::ModelGroup => "model_group",
        ScopeKind::AgentSession => "agent_session",
        ScopeKind::McpServer => "mcp_server",
        ScopeKind::ShadowEvalJob => "shadow_eval_job",
    }
}

/// The tightest scope per dimension (smallest remaining; the earlier scope on a tie) fills the
/// generic headers, including `reset` as whole milliseconds (`1500ms`). With `per_scope`, every
/// scope also gets its own `limit`/`remaining` headers; a model-level scope is named
/// `model_per_<owner>`.
pub fn render(usages: &[ScopeUsage], per_scope: bool) -> RateLimitHeaders {
    let mut out = RateLimitHeaders::default();
    let tightest_requests = usages
        .iter()
        .filter(|u| u.remaining_requests.is_some())
        .min_by_key(|u| u.remaining_requests);
    if let Some(u) = tightest_requests {
        push_generic(
            &mut out.generic,
            "requests",
            u.limit_requests,
            u.remaining_requests,
            u.reset_ms,
        );
    }
    let tightest_tokens = usages
        .iter()
        .filter(|u| u.remaining_tokens.is_some())
        .min_by_key(|u| u.remaining_tokens);
    if let Some(u) = tightest_tokens {
        push_generic(
            &mut out.generic,
            "tokens",
            u.limit_tokens,
            u.remaining_tokens,
            u.reset_ms,
        );
    }
    if per_scope {
        for u in usages {
            let owner = v3_scope_name(u.scope.kind);
            let name = match u.scope.resource {
                Some(_) => format!("model_per_{owner}"),
                None => owner.to_owned(),
            };
            for (kind, limit, remaining) in [
                ("requests", u.limit_requests, u.remaining_requests),
                ("tokens", u.limit_tokens, u.remaining_tokens),
            ] {
                push_value(
                    &mut out.per_scope,
                    format!("x-ratelimit-{name}-limit-{kind}"),
                    limit,
                );
                push_value(
                    &mut out.per_scope,
                    format!("x-ratelimit-{name}-remaining-{kind}"),
                    remaining,
                );
            }
        }
    }
    out
}

fn push_generic(
    headers: &mut Vec<(String, String)>,
    kind: &str,
    limit: Option<u64>,
    remaining: Option<u64>,
    reset_ms: Option<u64>,
) {
    push_value(headers, format!("x-ratelimit-limit-{kind}"), limit);
    push_value(headers, format!("x-ratelimit-remaining-{kind}"), remaining);
    if let Some(ms) = reset_ms {
        headers.push((format!("x-ratelimit-reset-{kind}"), format!("{ms}ms")));
    }
}

fn push_value(headers: &mut Vec<(String, String)>, name: String, value: Option<u64>) {
    if let Some(v) = value {
        headers.push((name, v.to_string()));
    }
}

/// The v3 429 text (design appendix A.3.3.1 "429 响应体"); the scope type is the scope kind and
/// the reference its id (a key id, not a hash).
pub fn rate_limit_message(
    scope: &LimitScope,
    kind: LimitKind,
    limit: u64,
    remaining: u64,
    reset_at: Timestamp,
) -> String {
    let reset = reset_at
        .to_zoned(TimeZone::UTC)
        .strftime("%Y-%m-%d %H:%M:%S");
    format!(
        "Rate limit exceeded for {}: {}. Limit type: {kind}. Current limit: {limit}, Remaining: {remaining}. Limit resets at: {reset} UTC",
        scope.kind, scope.id
    )
}
