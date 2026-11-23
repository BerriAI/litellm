use serde_json::{Map, Value};

use super::order::{Matched, order_attachments};

const WILDCARD: &str = "*";
const ID_PREFIX: &str = "id:";

/// Where a policy applies. Empty `teams`, `keys` and `models` mean every value; empty `tags` means
/// no check. A global attachment applies to every request.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Attachment {
    pub policy: String,
    pub global: bool,
    pub teams: Vec<String>,
    pub keys: Vec<String>,
    pub models: Vec<String>,
    pub tags: Vec<String>,
    pub priority: Option<i32>,
    pub is_default: bool,
}

/// What a request is matched by. Team and key are matched by alias, as the old system did, and a
/// pattern written `id:<id>` matches the id exactly, which survives a rename.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct MatchCtx {
    pub team_alias: Option<String>,
    pub team_id: Option<String>,
    pub key_alias: Option<String>,
    pub key_id: Option<String>,
    pub model: Option<String>,
    pub tags: Vec<String>,
    pub org: Option<String>,
    pub route: Option<String>,
    pub metadata: Map<String, Value>,
}

/// Why an attachment matched, as `x-litellm-policy-sources` shows it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MatchedVia(pub String);

/// A pattern is exact, or ends in `*` to match a prefix.
fn pattern_matches(value: &str, pattern: &str) -> bool {
    match pattern.strip_suffix(WILDCARD) {
        Some(prefix) => value.starts_with(prefix),
        None => value == pattern,
    }
}

/// A value matches a list when some pattern matches it; no value matches only a literal `*`.
fn matches_any(value: Option<&str>, patterns: &[String]) -> bool {
    match value {
        None => patterns.iter().any(|pattern| pattern == WILDCARD),
        Some(value) => patterns
            .iter()
            .any(|pattern| pattern_matches(value, pattern)),
    }
}

fn dimension_matches(alias: Option<&str>, id: Option<&str>, patterns: &[String]) -> bool {
    if patterns.is_empty() {
        return true;
    }
    patterns
        .iter()
        .any(|pattern| match pattern.strip_prefix(ID_PREFIX) {
            Some(wanted) => id == Some(wanted),
            None => matches_any(alias, std::slice::from_ref(pattern)),
        })
}

pub struct PolicyMatcher;

impl PolicyMatcher {
    /// Whether `attachment` applies to `ctx`, and why.
    pub fn matches(attachment: &Attachment, ctx: &MatchCtx) -> Option<MatchedVia> {
        if attachment.global {
            return Some(MatchedVia(describe(attachment, "scope:*".to_owned())));
        }
        let teams = dimension_matches(
            ctx.team_alias.as_deref(),
            ctx.team_id.as_deref(),
            &attachment.teams,
        );
        let keys = dimension_matches(
            ctx.key_alias.as_deref(),
            ctx.key_id.as_deref(),
            &attachment.keys,
        );
        let models = matches_any_or_all(ctx.model.as_deref(), &attachment.models);
        let tags = attachment.tags.is_empty()
            || ctx
                .tags
                .iter()
                .any(|tag| matches_any(Some(tag), &attachment.tags));
        if !(teams && keys && models && tags) {
            return None;
        }
        Some(MatchedVia(describe(attachment, reason(attachment, ctx))))
    }

    /// The attachments that apply to `ctx` for policies that `applies` accepts, in application
    /// order (see [`order_attachments`]).
    pub fn select(
        attachments: &[Attachment],
        ctx: &MatchCtx,
        applies: impl Fn(&str) -> bool,
    ) -> Vec<Matched> {
        let matched = attachments
            .iter()
            .filter(|attachment| applies(&attachment.policy))
            .filter_map(|attachment| {
                Self::matches(attachment, ctx).map(|via| Matched {
                    attachment: attachment.clone(),
                    via,
                })
            })
            .collect();
        order_attachments(matched)
    }
}

fn matches_any_or_all(value: Option<&str>, patterns: &[String]) -> bool {
    patterns.is_empty() || matches_any(value, patterns)
}

fn reason(attachment: &Attachment, ctx: &MatchCtx) -> String {
    let mut parts = Vec::new();
    if !attachment.tags.is_empty()
        && let Some(tag) = ctx
            .tags
            .iter()
            .find(|tag| matches_any(Some(tag), &attachment.tags))
    {
        parts.push(format!("tag:{tag}"));
    }
    if !attachment.teams.is_empty()
        && let Some(team) = ctx.team_alias.as_ref().or(ctx.team_id.as_ref())
    {
        parts.push(format!("team:{team}"));
    }
    if !attachment.keys.is_empty()
        && let Some(key) = ctx.key_alias.as_ref().or(ctx.key_id.as_ref())
    {
        parts.push(format!("key:{key}"));
    }
    if !attachment.models.is_empty()
        && let Some(model) = &ctx.model
    {
        parts.push(format!("model:{model}"));
    }
    if parts.is_empty() {
        "scope:default".to_owned()
    } else {
        parts.join("+")
    }
}

fn describe(attachment: &Attachment, reason: String) -> String {
    if attachment.is_default {
        format!("default:{reason}")
    } else {
        reason
    }
}
