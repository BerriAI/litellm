//! The scopes a request falls under and the spend counter each one charges.

use std::collections::BTreeSet;

use chrono::NaiveDate;
use percent_encoding::{NON_ALPHANUMERIC, utf8_percent_encode};
use serde::Serialize;

use crate::{
    scope::ScopePolicy,
    window::{Window, window},
};

/// What a request carries that a scope can match.
#[derive(Clone, Copy, Debug)]
pub struct Request<'a> {
    pub team_id: Option<&'a str>,
    pub org_id: Option<&'a str>,
    pub user_id: Option<&'a str>,
    pub ai_tool: Option<&'a str>,
}

fn names(values: Option<&[String]>, value: Option<&str>) -> bool {
    values.is_none_or(|values| value.is_some_and(|value| values.iter().any(|v| v == value)))
}

fn falls_under(scope: &ScopePolicy, request: &Request<'_>) -> bool {
    let matches = &scope.matches;
    matches
        .team_id
        .as_deref()
        .map_or(request.team_id.is_none(), |teams| {
            request
                .team_id
                .is_some_and(|team| teams.iter().any(|v| v == team))
        })
        && names(matches.ai_tool.as_deref(), request.ai_tool)
        && names(matches.org_id.as_deref(), request.org_id)
        && names(matches.user_id.as_deref(), request.user_id)
        && (!scope.per_member() || request.user_id.is_some_and(|user| !user.is_empty()))
}

type Dimensions<'a> = (BTreeSet<&'a str>, BTreeSet<&'a str>, BTreeSet<&'a str>);

fn set(values: Option<&[String]>) -> BTreeSet<&str> {
    values
        .unwrap_or_default()
        .iter()
        .map(String::as_str)
        .collect()
}

fn dimensions(scope: &ScopePolicy) -> Dimensions<'_> {
    let matches = &scope.matches;
    (
        set(matches.team_id.as_deref()),
        set(matches.org_id.as_deref()),
        set(matches.ai_tool.as_deref()),
    )
}

/// The scopes `request` is charged to, in the order given. A scope naming the member with one
/// shared counter is that member's override: it replaces the per-member scope over the same
/// team, organization and tools.
pub fn matching<'a>(scopes: &'a [ScopePolicy], request: &Request<'_>) -> Vec<&'a ScopePolicy> {
    let under: Vec<&ScopePolicy> = scopes
        .iter()
        .filter(|scope| falls_under(scope, request))
        .collect();
    let overrides: Vec<Dimensions<'_>> = under
        .iter()
        .filter(|scope| scope.matches.user_id.is_some() && !scope.per_member())
        .map(|scope| dimensions(scope))
        .collect();
    under
        .into_iter()
        .filter(|scope| !scope.per_member() || !overrides.contains(&dimensions(scope)))
        .collect()
}

/// The counter one scope charges for one window.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ScopeCounter {
    pub counter_key: String,
    /// `<scope id>:<member>`, the member percent-encoded and empty for a shared counter.
    pub entity_id: String,
    pub max_budget: f64,
    pub window_duration: String,
    #[serde(serialize_with = "utc_midnight")]
    pub window_start: NaiveDate,
    #[serde(serialize_with = "utc_midnight")]
    pub reset_at: NaiveDate,
}

fn utc_midnight<S: serde::Serializer>(day: &NaiveDate, serializer: S) -> Result<S::Ok, S::Error> {
    serializer.collect_str(&format_args!("{day}T00:00:00Z"))
}

/// The counters `request` charges on `today`. A scope whose budget has a duration no window
/// can be cut for charges nothing.
pub fn counters(
    scopes: &[ScopePolicy],
    request: &Request<'_>,
    today: NaiveDate,
) -> Vec<ScopeCounter> {
    matching(scopes, request)
        .into_iter()
        .filter_map(|scope| {
            let Window { start, end } = window(&scope.budget_duration, today)?;
            let member = request
                .user_id
                .filter(|_| scope.per_member())
                .map(|user| utf8_percent_encode(user, NON_ALPHANUMERIC).to_string())
                .unwrap_or_default();
            let entity_id = format!("{}:{member}", scope.scope_id);
            Some(ScopeCounter {
                counter_key: format!("spend:scope:{entity_id}:{}@{start}", scope.budget_duration),
                entity_id,
                max_budget: scope.max_budget,
                window_duration: scope.budget_duration.clone(),
                window_start: start,
                reset_at: end,
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use rstest::{fixture, rstest};

    use super::*;
    use crate::scope::{GroupBy, ScopeMatch};

    fn list(values: &[&str]) -> Vec<String> {
        values.iter().map(|value| (*value).to_owned()).collect()
    }

    fn scope(id: &str, matches: ScopeMatch, group_by: &[GroupBy]) -> ScopePolicy {
        ScopePolicy {
            scope_id: id.to_owned(),
            budget_id: "budget".to_owned(),
            matches,
            group_by: group_by.to_vec(),
            max_budget: 5.0,
            budget_duration: "1d".to_owned(),
        }
    }

    fn tools(tools: &[&str]) -> ScopeMatch {
        ScopeMatch {
            team_id: Some(list(&["team"])),
            ai_tool: Some(list(tools)),
            ..ScopeMatch::default()
        }
    }

    #[fixture]
    fn scopes() -> Vec<ScopePolicy> {
        vec![
            scope(
                "team-wide",
                ScopeMatch {
                    team_id: Some(list(&["team"])),
                    ..ScopeMatch::default()
                },
                &[],
            ),
            scope("pool", tools(&["claude-code", "codex"]), &[]),
            scope(
                "per-member",
                tools(&["claude-code", "codex"]),
                &[GroupBy::UserId],
            ),
            scope(
                "alice",
                ScopeMatch {
                    user_id: Some(list(&["alice"])),
                    ..tools(&["claude-code", "codex"])
                },
                &[],
            ),
            scope(
                "org",
                ScopeMatch {
                    org_id: Some(list(&["org"])),
                    ..tools(&["cursor"])
                },
                &[],
            ),
        ]
    }

    fn keys(scopes: &[ScopePolicy], request: &Request<'_>) -> Vec<String> {
        counters(scopes, request, "2026-12-03".parse().unwrap())
            .into_iter()
            .map(|counter| counter.counter_key)
            .collect()
    }

    const TEAM_WIDE: &str = "spend:scope:team-wide::1d@2026-12-03";
    const POOL: &str = "spend:scope:pool::1d@2026-12-03";

    #[rstest]
    #[case::no_tool(None, Some("bob"), None, &[TEAM_WIDE])]
    #[case::unscoped_tool(Some("opencode"), Some("bob"), None, &[TEAM_WIDE])]
    #[case::member_default(Some("codex"), Some("bob"), None, &[TEAM_WIDE, POOL, "spend:scope:per-member:bob:1d@2026-12-03"])]
    #[case::member_override(Some("claude-code"), Some("alice"), None, &[TEAM_WIDE, POOL, "spend:scope:alice::1d@2026-12-03"])]
    #[case::no_member(Some("codex"), None, None, &[TEAM_WIDE, POOL])]
    #[case::empty_member(Some("codex"), Some(""), None, &[TEAM_WIDE, POOL])]
    #[case::encoded_member(Some("codex"), Some("a:b@c"), None, &[TEAM_WIDE, POOL, "spend:scope:per-member:a%3Ab%40c:1d@2026-12-03"])]
    #[case::org_tool_outside_the_org(Some("cursor"), Some("bob"), Some("other"), &[TEAM_WIDE])]
    #[case::org_tool_without_an_org(Some("cursor"), Some("bob"), None, &[TEAM_WIDE])]
    #[case::org_tool_in_the_org(Some("cursor"), Some("bob"), Some("org"), &[TEAM_WIDE, "spend:scope:org::1d@2026-12-03"])]
    fn a_request_charges_each_scope_it_falls_under(
        scopes: Vec<ScopePolicy>,
        #[case] ai_tool: Option<&str>,
        #[case] user_id: Option<&str>,
        #[case] org_id: Option<&str>,
        #[case] charged: &[&str],
    ) {
        let request = Request {
            team_id: Some("team"),
            org_id,
            user_id,
            ai_tool,
        };
        assert_eq!(keys(&scopes, &request), charged);
    }

    #[rstest]
    fn another_team_charges_nothing(scopes: Vec<ScopePolicy>) {
        let request = Request {
            team_id: Some("other"),
            org_id: Some("org"),
            user_id: Some("alice"),
            ai_tool: Some("codex"),
        };
        assert_eq!(keys(&scopes, &request), Vec::<String>::new());
    }

    fn personal(user: &str, tools: &[&str]) -> ScopePolicy {
        scope(
            user,
            ScopeMatch {
                user_id: Some(list(&[user])),
                ai_tool: Some(list(tools)),
                ..ScopeMatch::default()
            },
            &[],
        )
    }

    #[rstest]
    #[case::own_tool_without_a_team(None, "alice", Some("claude-code"), &["spend:scope:alice::1d@2026-12-03"])]
    #[case::other_tool(None, "alice", Some("codex"), &[])]
    #[case::no_tool(None, "alice", None, &[])]
    #[case::other_user(None, "bob", Some("claude-code"), &[])]
    #[case::team_key(Some("team"), "alice", Some("claude-code"), &[])]
    fn a_scope_without_a_team_charges_only_its_users_requests_without_a_team(
        #[case] team_id: Option<&str>,
        #[case] user_id: &str,
        #[case] ai_tool: Option<&str>,
        #[case] charged: &[&str],
    ) {
        let request = Request {
            team_id,
            org_id: None,
            user_id: Some(user_id),
            ai_tool,
        };
        assert_eq!(
            keys(&[personal("alice", &["claude-code"])], &request),
            charged
        );
    }

    #[rstest]
    fn a_counter_carries_its_scope_limit_and_window() {
        let monthly = ScopePolicy {
            budget_duration: "1mo".to_owned(),
            ..scope("s", tools(&["codex"]), &[])
        };
        let request = Request {
            team_id: Some("team"),
            org_id: None,
            user_id: None,
            ai_tool: Some("codex"),
        };
        assert_eq!(
            counters(&[monthly], &request, "2026-12-03".parse().unwrap()),
            vec![ScopeCounter {
                counter_key: "spend:scope:s::1mo@2026-12-01".to_owned(),
                entity_id: "s:".to_owned(),
                max_budget: 5.0,
                window_duration: "1mo".to_owned(),
                window_start: "2026-12-01".parse().unwrap(),
                reset_at: "2027-01-01".parse().unwrap(),
            }]
        );
    }
}
