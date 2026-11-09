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
        ScopeKind::EnqueuedTokens => "enqueued_tokens",
    }
}

/// The tightest scope per dimension (smallest remaining; the earlier scope on a tie) fills the
/// generic headers, including `reset` as whole milliseconds (`1500ms`). With `per_scope`, every
/// distinct scope name also gets `limit`/`remaining` headers from its tightest scope (several
/// tags share the name `tag`); names are those of `scope_name`.
pub fn render(usages: &[ScopeUsage], per_scope: bool) -> RateLimitHeaders {
    let mut out = RateLimitHeaders::default();
    let requests = tightest(usages.iter(), |u| u.remaining_requests);
    if let Some(u) = requests {
        push_generic(
            &mut out.generic,
            "requests",
            u.limit_requests,
            u.remaining_requests,
            u.reset_ms,
        );
    }
    let tokens = tightest(usages.iter(), |u| u.remaining_tokens);
    if let Some(u) = tokens {
        push_generic(
            &mut out.generic,
            "tokens",
            u.limit_tokens,
            u.remaining_tokens,
            u.reset_ms,
        );
    }
    if per_scope {
        let mut names: Vec<String> = Vec::new();
        for u in usages {
            let name = scope_name(&u.scope);
            if !names.contains(&name) {
                names.push(name);
            }
        }
        for name in names {
            let same = || usages.iter().filter(|u| scope_name(&u.scope) == name);
            if let Some(u) = tightest(same(), |u| u.remaining_requests) {
                push_scope(
                    &mut out.per_scope,
                    &name,
                    "requests",
                    u.limit_requests,
                    u.remaining_requests,
                );
            }
            if let Some(u) = tightest(same(), |u| u.remaining_tokens) {
                push_scope(
                    &mut out.per_scope,
                    &name,
                    "tokens",
                    u.limit_tokens,
                    u.remaining_tokens,
                );
            }
        }
    }
    out
}

/// The scope with the smallest remaining in one dimension; the earlier one on a tie.
fn tightest<'a>(
    usages: impl Iterator<Item = &'a ScopeUsage>,
    remaining: fn(&ScopeUsage) -> Option<u64>,
) -> Option<&'a ScopeUsage> {
    usages
        .filter(|u| remaining(u).is_some())
        .min_by_key(|u| remaining(u))
}

fn push_scope(
    headers: &mut Vec<(String, String)>,
    name: &str,
    kind: &str,
    limit: Option<u64>,
    remaining: Option<u64>,
) {
    push_value(headers, format!("x-ratelimit-{name}-limit-{kind}"), limit);
    push_value(
        headers,
        format!("x-ratelimit-{name}-remaining-{kind}"),
        remaining,
    );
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

/// The v3 name of a scope in headers and 429 messages; a model-level scope is `model_per_<owner>`.
pub fn scope_name(scope: &LimitScope) -> String {
    let owner = v3_scope_name(scope.kind);
    match scope.resource {
        Some(_) => format!("model_per_{owner}"),
        None => owner.to_owned(),
    }
}

/// The v3 429 text (design appendix A.3.3.1 "429 响应体"); the scope type is `scope_name`, the
/// reference its id (a key id, not a hash), and a model-level scope also names its resource.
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
    let resource = scope
        .resource
        .map(|r| format!(" on {r}"))
        .unwrap_or_default();
    format!(
        "Rate limit exceeded for {}: {}{resource}. Limit type: {kind}. Current limit: {limit}, Remaining: {remaining}. Limit resets at: {reset} UTC",
        scope_name(scope),
        scope.id
    )
}
