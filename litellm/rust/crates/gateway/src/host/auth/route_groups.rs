use litellm_gateway_auth_core::{RouteGroup, RouteGroups};
use strum::VariantArray;

/// `LiteLLMRoutes` cut down to the routes the gateway serves: every group that holds one of them,
/// with only those. `test_the_groups_holding_a_gateway_route_are_the_ones_the_gateway_lists` in
/// `tests/unit/proxy/test__types.py` holds Python's groups to it.
const SERVED: &[(&str, &[&str])] = &[
    ("anthropic_routes", &["/v1/messages"]),
    ("openai_routes", &["/ocr", "/v1/ocr"]),
    ("llm_api_routes", &["/v1/messages", "/ocr", "/v1/ocr"]),
    (
        "llm_api_routes_without_mcp",
        &["/v1/messages", "/ocr", "/v1/ocr"],
    ),
];

/// The groups an operator's allowed routes may name, beside the ones the core reads, none of which
/// holds a route the gateway serves.
pub(super) fn route_groups() -> RouteGroups {
    let read = RouteGroup::VARIANTS
        .iter()
        .map(|group| (<&str>::from(*group).to_owned(), Vec::new()));
    let served = SERVED.iter().map(|(group, routes)| {
        (
            (*group).to_owned(),
            routes.iter().map(|route| (*route).to_owned()).collect(),
        )
    });
    RouteGroups::new(read.chain(served)).unwrap_or_default()
}
