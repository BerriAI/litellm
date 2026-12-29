//! `RouteChecks.assert_key_allowed_routes_grant` for the routes the gateway serves.

use litellm_gateway_auth_core::{matches_wildcard, routes::passthrough::matches_prefix};

/// The `LiteLLMRoutes` groups that hold each route the gateway serves for a key.
/// `test_the_groups_granting_a_route_the_gateway_serves_are_the_ones_it_lists` in
/// `tests/unit/proxy/auth/test_route_checks.py` holds Python's groups to it. A group missing here
/// leaves its key to Python.
const GROUPS: &[(&str, &[&str])] = &[(
    "/v1/messages",
    &[
        "anthropic_routes",
        "llm_api_routes",
        "llm_api_routes_without_mcp",
    ],
)];

/// Whether a key's `allowed_routes` grant `route`: an entry is the route or one above it, a prefix
/// ending in `*`, or a group that holds the route.
pub(super) fn grants(route: &str, allowed_routes: &[String]) -> bool {
    allowed_routes.iter().any(|allowed| {
        matches_prefix(route, allowed)
            || matches_wildcard(route, allowed)
            || in_group(route, allowed)
    })
}

fn in_group(route: &str, group: &str) -> bool {
    GROUPS
        .iter()
        .any(|(served, groups)| *served == route && groups.contains(&group))
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;

    #[rstest]
    #[case::the_route(&["/v1/messages"], true)]
    #[case::a_route_above_it(&["/v1"], true)]
    #[case::a_wildcard(&["/v1/*"], true)]
    #[case::a_wildcard_inside_a_name(&["/v1/mess*"], true)]
    #[case::every_route(&["*"], true)]
    #[case::an_empty_entry(&[""], true)]
    #[case::the_anthropic_group(&["anthropic_routes"], true)]
    #[case::the_llm_group(&["llm_api_routes"], true)]
    #[case::the_llm_group_without_mcp(&["llm_api_routes_without_mcp"], true)]
    #[case::one_entry_of_several(&["/key/info", "openai_routes", "anthropic_routes"], true)]
    #[case::no_entry(&[], false)]
    #[case::a_route_under_it(&["/v1/messages/count_tokens"], false)]
    #[case::a_route_with_the_same_start(&["/v1/mess"], false)]
    #[case::a_trailing_slash(&["/v1/"], false)]
    #[case::another_case(&["/V1/messages"], false)]
    #[case::another_group(&["openai_routes", "management_routes"], false)]
    #[case::no_such_group(&["messages"], false)]
    #[case::a_group_as_a_wildcard(&["anthropic_*"], false)]
    fn a_messages_call_is_granted_as_python_grants_it(
        #[case] allowed: &[&str],
        #[case] granted: bool,
    ) {
        let allowed: Vec<String> = allowed.iter().map(|entry| (*entry).to_owned()).collect();

        assert_eq!(grants("/v1/messages", &allowed), granted);
    }

    #[rstest]
    #[case::a_group("anthropic_routes", false)]
    #[case::the_route("/metrics", true)]
    fn a_group_grants_only_the_routes_listed_for_it(#[case] allowed: &str, #[case] granted: bool) {
        assert_eq!(grants("/metrics", &[allowed.to_owned()]), granted);
    }
}
