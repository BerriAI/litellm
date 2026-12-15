//! Which routing strategy picks for a request, and whose state it reads: a port of
//! `Router._get_routing_context`. A per-request `routing_strategy` override wins, then the
//! routing group the resolved model belongs to (called as the group, or as a member of exactly
//! one non-priority group), then the router's own strategy.

use litellm_router_types::RoutingStrategy;

use crate::registry::{Registry, ResolveKind};

/// Whose selector state a strategy pick reads.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StrategyScope {
    /// The router's own strategy (the implicit `"default"` group).
    Default,
    /// A routing group's own selector.
    Group(String),
    /// A per-request override: the default selector when it names the router's strategy, else
    /// one selector per strategy kept for the router's life.
    Override,
}

impl StrategyScope {
    /// The scope as the host step spells it.
    pub fn wire(&self) -> (&'static str, Option<&str>) {
        match self {
            Self::Default => ("default", None),
            Self::Group(name) => ("group", Some(name)),
            Self::Override => ("override", None),
        }
    }
}

/// Whether router-core picks by `strategy` itself. Every other strategy is a
/// [`crate::RouterHost::select`] step until router-core implements it.
pub fn is_implemented(strategy: &RoutingStrategy) -> bool {
    matches!(
        strategy,
        RoutingStrategy::SimpleShuffle | RoutingStrategy::Unset
    )
}

/// A request's `routing_strategy` override, when it is one `_OVERRIDABLE_ROUTING_STRATEGIES`
/// honours: simple-shuffle and every strategy with a default selector.
pub fn request_override(requested: Option<&RoutingStrategy>) -> Option<RoutingStrategy> {
    match requested? {
        strategy @ (RoutingStrategy::SimpleShuffle
        | RoutingStrategy::LeastBusy
        | RoutingStrategy::UsageBased
        | RoutingStrategy::UsageBasedV2
        | RoutingStrategy::LatencyBased
        | RoutingStrategy::CostBased) => Some(strategy.clone()),
        RoutingStrategy::ProviderBudget
        | RoutingStrategy::Lar1
        | RoutingStrategy::Priority
        | RoutingStrategy::Unset
        | RoutingStrategy::Other(_) => None,
    }
}

/// The strategy and selector scope for a pick of `model_group` (the resolved group, after
/// aliases), reached through a resolution of `kind`.
pub fn routing_context(
    registry: &Registry,
    default: &RoutingStrategy,
    override_strategy: Option<&RoutingStrategy>,
    kind: &ResolveKind,
    model_group: &str,
) -> (RoutingStrategy, StrategyScope) {
    if let Some(strategy) = request_override(override_strategy) {
        return (strategy, StrategyScope::Override);
    }
    let group = match kind {
        ResolveKind::RoutingGroup => registry
            .routing_groups()
            .iter()
            .find(|group| group.group_name == model_group),
        ResolveKind::Alias | ResolveKind::Group => registry.member_routing_group(model_group),
        ResolveKind::SpecificDeployment
        | ResolveKind::Id
        | ResolveKind::Default
        | ResolveKind::Wildcard => None,
    };
    match group {
        None => (default.clone(), StrategyScope::Default),
        Some(group) if crate::routing_groups::is_priority(group) => {
            (RoutingStrategy::SimpleShuffle, StrategyScope::Default)
        }
        Some(group) => (
            group.routing_strategy.clone(),
            StrategyScope::Group(group.group_name.clone()),
        ),
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use litellm_router_types::RoutingGroupSpec;
    use rstest::rstest;
    use serde_json::json;

    use super::*;

    fn registry_with_groups(groups: serde_json::Value) -> Registry {
        let specs = ["m1", "m2"]
            .into_iter()
            .map(|name| {
                serde_json::from_value(json!({
                    "model_name": name,
                    "litellm_params": {"model": format!("openai/{name}")},
                    "model_info": {"id": name},
                }))
                .unwrap()
            })
            .collect();
        let groups: Vec<RoutingGroupSpec> = serde_json::from_value(groups).unwrap();
        Registry::build(specs, BTreeMap::new(), groups).unwrap()
    }

    #[rstest]
    #[case::a_member_of_one_group(
        json!([{"group_name": "g1", "models": ["m1"], "routing_strategy": "least-busy"}]),
        ResolveKind::Group,
        "m1",
        (RoutingStrategy::LeastBusy, StrategyScope::Group("g1".to_owned()))
    )]
    #[case::a_member_of_two_groups_called_by_name(
        json!([
            {"group_name": "g1", "models": ["m1"], "routing_strategy": "least-busy"},
            {"group_name": "g2", "models": ["m1", "m2"], "routing_strategy": "latency-based-routing"},
        ]),
        ResolveKind::Group,
        "m1",
        (RoutingStrategy::SimpleShuffle, StrategyScope::Default)
    )]
    #[case::each_group_called_by_name_keeps_its_strategy(
        json!([
            {"group_name": "g1", "models": ["m1"], "routing_strategy": "least-busy"},
            {"group_name": "g2", "models": ["m1", "m2"], "routing_strategy": "latency-based-routing"},
        ]),
        ResolveKind::RoutingGroup,
        "g2",
        (RoutingStrategy::LatencyBased, StrategyScope::Group("g2".to_owned()))
    )]
    #[case::a_member_of_one_group_beside_an_overlap(
        json!([
            {"group_name": "g1", "models": ["m1"], "routing_strategy": "least-busy"},
            {"group_name": "g2", "models": ["m1", "m2"], "routing_strategy": "latency-based-routing"},
        ]),
        ResolveKind::Group,
        "m2",
        (RoutingStrategy::LatencyBased, StrategyScope::Group("g2".to_owned()))
    )]
    fn a_model_listed_by_several_groups_routes_by_none_of_them_when_called_by_name(
        #[case] groups: serde_json::Value,
        #[case] kind: ResolveKind,
        #[case] requested: &str,
        #[case] expected: (RoutingStrategy, StrategyScope),
    ) {
        let registry = registry_with_groups(groups);
        assert_eq!(
            routing_context(
                &registry,
                &RoutingStrategy::SimpleShuffle,
                None,
                &kind,
                requested
            ),
            expected
        );
    }

    #[rstest]
    #[case::honoured(Some("least-busy"), Some(RoutingStrategy::LeastBusy))]
    #[case::shuffle(Some("simple-shuffle"), Some(RoutingStrategy::SimpleShuffle))]
    #[case::usage_based(Some("usage-based-routing"), Some(RoutingStrategy::UsageBased))]
    #[case::usage_based_v2(Some("usage-based-routing-v2"), Some(RoutingStrategy::UsageBasedV2))]
    #[case::latency_based(Some("latency-based-routing"), Some(RoutingStrategy::LatencyBased))]
    #[case::cost_based(Some("cost-based-routing"), Some(RoutingStrategy::CostBased))]
    #[case::lar1_ignored(Some("lar1"), None)]
    #[case::priority_ignored(Some("priority"), None)]
    #[case::provider_budget_ignored(Some("provider-budget-routing"), None)]
    #[case::none_ignored(Some("None"), None)]
    #[case::unknown_ignored(Some("bogus"), None)]
    #[case::unset(None, None)]
    fn only_overridable_strategies_override(
        #[case] raw: Option<&str>,
        #[case] expected: Option<RoutingStrategy>,
    ) {
        let requested = raw.map(|raw| raw.parse::<RoutingStrategy>().unwrap());
        assert_eq!(request_override(requested.as_ref()), expected);
    }
}
