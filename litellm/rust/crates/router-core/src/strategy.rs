//! Which routing strategy picks for a request, and whose state it reads: a port of
//! `Router._get_routing_context`. A per-request `routing_strategy` override wins, then the
//! non-priority routing group the resolved model belongs to (called as the group, or as a
//! member), then the router's own strategy (including within a priority group's active tier).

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
        Some(group) if !crate::routing_groups::is_priority(group) => (
            group.routing_strategy.clone(),
            StrategyScope::Group(group.group_name.clone()),
        ),
        _ => (default.clone(), StrategyScope::Default),
    }
}

#[cfg(test)]
mod tests {
    use rstest::rstest;

    use super::*;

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

    fn priority_registry() -> Registry {
        let config: crate::RouterConfig = serde_json::from_value(serde_json::json!({
            "model_list": [
                {"model_name": "m-a", "litellm_params": {"model": "openai/gpt-4o"}, "model_info": {"id": "a"}},
                {"model_name": "m-b", "litellm_params": {"model": "openai/gpt-4o"}, "model_info": {"id": "b"}},
                {"model_name": "m-c", "litellm_params": {"model": "openai/gpt-4o"}, "model_info": {"id": "c"}},
            ],
            "routing_groups": [
                {
                    "group_name": "m-group",
                    "models": ["m-a", "m-b", "m-c"],
                    "routing_strategy": "priority",
                    "model_priorities": {"m-a": 1, "m-b": 1, "m-c": 2},
                },
                {
                    "group_name": "member-group",
                    "models": ["m-a"],
                    "routing_strategy": "latency-based-routing",
                },
            ],
        }))
        .unwrap();
        Registry::build(
            config.model_list,
            std::collections::BTreeMap::new(),
            config.routing_groups,
        )
        .unwrap()
    }

    #[rstest]
    #[case::usage_based_v2(RoutingStrategy::UsageBasedV2)]
    #[case::least_busy(RoutingStrategy::LeastBusy)]
    #[case::latency_based(RoutingStrategy::LatencyBased)]
    #[case::simple_shuffle(RoutingStrategy::SimpleShuffle)]
    fn priority_group_uses_router_default_strategy(#[case] default: RoutingStrategy) {
        let registry = priority_registry();
        assert_eq!(
            routing_context(
                &registry,
                &default,
                None,
                &ResolveKind::RoutingGroup,
                "m-group",
            ),
            (default, StrategyScope::Default),
        );
    }

    #[rstest]
    #[case::simple_shuffle(RoutingStrategy::SimpleShuffle)]
    #[case::least_busy(RoutingStrategy::LeastBusy)]
    fn priority_group_honours_request_strategy_override(#[case] requested: RoutingStrategy) {
        let registry = priority_registry();
        assert_eq!(
            routing_context(
                &registry,
                &RoutingStrategy::UsageBasedV2,
                Some(&requested),
                &ResolveKind::RoutingGroup,
                "m-group",
            ),
            (requested, StrategyScope::Override),
        );
    }

    #[rstest]
    #[case::called_as_group(ResolveKind::RoutingGroup, "member-group")]
    #[case::called_as_member(ResolveKind::Group, "m-a")]
    fn non_priority_group_keeps_its_own_strategy_and_scope(
        #[case] kind: ResolveKind,
        #[case] model_group: &str,
    ) {
        let registry = priority_registry();
        assert_eq!(
            routing_context(
                &registry,
                &RoutingStrategy::UsageBasedV2,
                None,
                &kind,
                model_group,
            ),
            (
                RoutingStrategy::LatencyBased,
                StrategyScope::Group("member-group".to_owned()),
            ),
        );
    }
}
