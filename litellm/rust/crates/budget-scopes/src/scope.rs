//! A budget scope as stored: what it matches, how it splits its spend, and its budget's limit.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::error::Error;

/// The request attributes a scope can match in this version. A counter is rebuilt from
/// `LiteLLM_DailyTeamSpend`, so only what that table records can be matched.
const DIMENSIONS: [&str; 4] = ["team_id", "ai_tool", "org_id", "user_id"];

/// What a request must carry to fall under a scope. Dimensions are ANDed, the values of one
/// dimension are ORed, and an absent dimension matches every request.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScopeMatch {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub team_id: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ai_tool: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub org_id: Option<Vec<String>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub user_id: Option<Vec<String>>,
}

/// The one entity a scope is stored under, which is how a request finds its scopes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Anchor<'a> {
    Team(&'a str),
    Org(&'a str),
    User(&'a str),
}

impl<'a> Anchor<'a> {
    pub fn kind(self) -> &'static str {
        match self {
            Self::Team(_) => "team",
            Self::Org(_) => "org",
            Self::User(_) => "user",
        }
    }

    pub fn id(self) -> &'a str {
        match self {
            Self::Team(id) | Self::Org(id) | Self::User(id) => id,
        }
    }
}

impl ScopeMatch {
    /// The organization when the scope names one, else its team, else the one user a scope
    /// without a team is for. `None` only for a match [`validate_match`] refuses.
    pub fn anchor(&self) -> Option<Anchor<'_>> {
        fn first(values: Option<&[String]>) -> Option<&str> {
            values.and_then(<[String]>::first).map(String::as_str)
        }
        first(self.org_id.as_deref())
            .map(Anchor::Org)
            .or_else(|| first(self.team_id.as_deref()).map(Anchor::Team))
            .or_else(|| first(self.user_id.as_deref()).map(Anchor::User))
    }
}

/// The scope match `dimensions` describes, each dimension with its values.
pub fn validate_match(mut dimensions: BTreeMap<String, Vec<String>>) -> Result<ScopeMatch, Error> {
    let unsupported: Vec<String> = dimensions
        .keys()
        .filter(|name| !DIMENSIONS.contains(&name.as_str()))
        .cloned()
        .collect();
    if !unsupported.is_empty() {
        return Err(Error::Unsupported(unsupported.join(", ")));
    }
    let team_id = dimensions.remove("team_id");
    if team_id.as_ref().is_some_and(Vec::is_empty)
        || (team_id.is_none()
            && (dimensions.contains_key("org_id") || !dimensions.contains_key("user_id")))
    {
        return Err(Error::NoTeam);
    }
    let blank = |values: &Vec<String>| {
        values.is_empty() || values.iter().any(|value| value.trim().is_empty())
    };
    if team_id.as_ref().is_some_and(blank) || dimensions.values().any(blank) {
        return Err(Error::EmptyValue);
    }
    let org_id = dimensions.remove("org_id");
    let user_id = dimensions.remove("user_id");
    let anchors: BTreeSet<&String> = org_id
        .as_ref()
        .or(team_id.as_ref())
        .or(user_id.as_ref())
        .into_iter()
        .flatten()
        .collect();
    if anchors.len() != 1 {
        return Err(Error::SeveralAnchors);
    }
    Ok(ScopeMatch {
        team_id,
        org_id,
        ai_tool: dimensions.remove("ai_tool"),
        user_id,
    })
}

/// A dimension a scope keeps one counter per value of.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum GroupBy {
    #[serde(rename = "user_id")]
    UserId,
}

/// A scope with the limit of the budget it points at.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ScopePolicy {
    pub scope_id: String,
    pub budget_id: String,
    #[serde(rename = "match")]
    pub matches: ScopeMatch,
    pub group_by: Vec<GroupBy>,
    pub max_budget: f64,
    pub budget_duration: String,
}

impl ScopePolicy {
    /// Whether every member holds a counter of their own.
    pub fn per_member(&self) -> bool {
        !self.group_by.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;

    fn dimensions(pairs: &[(&str, &[&str])]) -> BTreeMap<String, Vec<String>> {
        pairs
            .iter()
            .map(|(name, values)| {
                (
                    (*name).to_owned(),
                    values.iter().map(|v| (*v).to_owned()).collect(),
                )
            })
            .collect()
    }

    #[rstest]
    #[case::tags(&[("tags", &["a"][..])], Error::Unsupported("tags".to_owned()))]
    #[case::end_user(&[("team_id", &["t"][..]), ("end_user", &["a"][..])], Error::Unsupported("end_user".to_owned()))]
    #[case::tool_without_team(&[("ai_tool", &["codex"][..])], Error::NoTeam)]
    #[case::no_team_values(&[("team_id", &[][..])], Error::NoTeam)]
    #[case::blank_team(&[("team_id", &[" "][..])], Error::EmptyValue)]
    #[case::no_tool_values(&[("team_id", &["t"][..]), ("ai_tool", &[][..])], Error::EmptyValue)]
    #[case::two_teams(&[("team_id", &["a", "b"][..])], Error::SeveralAnchors)]
    #[case::two_orgs(&[("team_id", &["a"][..]), ("org_id", &["x", "y"][..])], Error::SeveralAnchors)]
    #[case::org_without_team(&[("user_id", &["u"][..]), ("org_id", &["x"][..])], Error::NoTeam)]
    #[case::two_users_without_team(&[("user_id", &["u", "v"][..]), ("ai_tool", &["codex"][..])], Error::SeveralAnchors)]
    fn a_match_no_counter_could_be_rebuilt_for_is_refused(
        #[case] submitted: &[(&str, &[&str])],
        #[case] error: Error,
    ) {
        assert_eq!(validate_match(dimensions(submitted)), Err(error));
    }

    #[rstest]
    fn a_team_alone_is_a_scope_anchored_on_the_team() {
        let scope = validate_match(dimensions(&[("team_id", &["team"])])).unwrap();
        assert_eq!(scope.anchor(), Some(Anchor::Team("team")));
        assert_eq!(scope.ai_tool, None);
    }

    #[rstest]
    fn an_organization_anchors_a_scope_that_names_one() {
        let scope = validate_match(dimensions(&[
            ("team_id", &["team"]),
            ("org_id", &["org"]),
            ("ai_tool", &["codex", "cursor"]),
        ]))
        .unwrap();
        assert_eq!(scope.anchor(), Some(Anchor::Org("org")));
    }

    #[rstest]
    fn one_user_without_a_team_is_a_scope_anchored_on_the_user() {
        let scope = validate_match(dimensions(&[
            ("user_id", &["alice"]),
            ("ai_tool", &["claude-code"]),
        ]))
        .unwrap();
        assert_eq!(scope.anchor(), Some(Anchor::User("alice")));
        assert_eq!(scope.team_id, None);
    }

    #[rstest]
    fn a_stored_match_keeps_absent_dimensions_absent() {
        let stored = r#"{"team_id":["team"],"ai_tool":["codex"]}"#;
        let scope: ScopeMatch = serde_json::from_str(stored).unwrap();
        assert_eq!(serde_json::to_string(&scope).unwrap(), stored);
    }
}
