//! A requested name to the deployments that may serve this caller: a port of
//! `_common_checks_available_deployment`. In order: a specific deployment, a deployment id, the
//! alias, a routing group, then for a name no deployment has, a team's public name, every team's
//! public name for a proxy admin, a wildcard; else the group (team-first), kept to the caller's
//! access groups, then deployments whose litellm model is the name, then the first default
//! fallback. Every arm drops strategy markers and deployments that refuse the request's endpoint,
//! and withholds deployments reserved for other teams.

use std::{collections::BTreeSet, sync::Arc};

use jiff::Timestamp;

use serde_json::Value;

use crate::{
    access::{filter_by_access_groups, filter_reserved},
    eligibility::eligible_deployments,
    error::Error,
    host_index::{pattern_to_regex, regex_match},
    registry::{
        Deployment, DeploymentSpec, Registry, Resolution, ResolveKind, filled_deployment,
        routed_deployment,
    },
    select::is_strategy_marker,
};

/// Who is asking, as the request's auth metadata says.
#[derive(Clone, Copy, Debug, Default)]
pub struct Caller<'a> {
    /// `user_api_key_team_id`.
    pub team_id: Option<&'a str>,
    /// The caller's `user_role` is `proxy_admin`.
    pub proxy_admin: bool,
    /// The key's own `models`.
    pub key_models: &'a [String],
    /// The caller's `models` plus `team_models`.
    pub allowed_models: &'a [String],
    /// The other model lists the caller is held to, each narrowing on its own.
    pub scope_models: &'a [Vec<String>],
    /// The endpoint the pick runs under (`endpoint_selection`), which deployments may refuse.
    pub endpoint: Option<&'a str>,
    /// The model `endpoint_selection` was given: the name an endpoint refusal reads.
    pub requested: &'a str,
    /// `f"{provider}/{model}"`, the spelling `PatternMatchRouter.get_pattern` tries when no
    /// pattern matches the name itself.
    pub wildcard_request: Option<&'a str>,
    /// The router's `enable_cross_model_group_collision_check`: a litellm model string whose
    /// eligible deployments span several model groups is refused instead of balanced across them.
    pub refuse_cross_group_litellm_model: bool,
}

/// `_core_should_include_deployment`: the team's own deployment under its public name, or a
/// deployment named `model_name` the team may use.
fn core_should_include_deployment(
    deployment: &Deployment,
    model_name: &str,
    team_id: Option<&str>,
) -> bool {
    let info = &deployment.model_info;
    if team_id.is_some()
        && info.team_id.as_deref() == team_id
        && info.team_public_model_name.as_deref() == Some(model_name)
    {
        return true;
    }
    deployment.model_name == model_name
        && (team_id.is_none() || info.team_id.is_none() || info.team_id.as_deref() == team_id)
}

/// The model group a deployment serves: a team deployment's internal name is unique per
/// deployment, so its team and public name stand for the group.
fn logical_group(deployment: &Deployment) -> (Option<&str>, &str) {
    let info = &deployment.model_info;
    match info.team_public_model_name.as_deref() {
        Some(public) => (info.team_id.as_deref(), public),
        None => (None, deployment.model_name.as_str()),
    }
}

fn refuse_cross_group(
    model: &str,
    deployments: Vec<Arc<Deployment>>,
    caller: Caller<'_>,
) -> Result<Vec<Arc<Deployment>>, Error> {
    if !caller.refuse_cross_group_litellm_model {
        return Ok(deployments);
    }
    let groups: BTreeSet<(Option<&str>, &str)> = deployments
        .iter()
        .filter(|d| d.usable_by_team(caller.team_id))
        .map(|d| logical_group(d))
        .collect();
    if groups.len() > 1 {
        return Err(Error::MultipleModelGroups {
            model: model.to_owned(),
        });
    }
    Ok(deployments)
}

/// `_core_get_all_deployments(model_name, team_id)`: the team's deployments under that public
/// name when it has any, else the deployments named `model_name` the team may use; a name the
/// model-name index does not hold is looked for in every deployment, for a team.
pub fn all_deployments(
    registry: &Registry,
    model_name: &str,
    team_id: Option<&str>,
) -> Result<Vec<Arc<Deployment>>, Error> {
    let keep = |deployments: Vec<Arc<Deployment>>| -> Vec<Arc<Deployment>> {
        deployments
            .into_iter()
            .filter(|d| core_should_include_deployment(d, model_name, team_id))
            .collect()
    };
    // A written index position past the model list raises `IndexError` where it is read.
    let out_of_range = || Error::IndexOutOfRange {
        model: model_name.to_owned(),
    };
    if let Some(team) = team_id {
        if registry.team_index_overflows(team, model_name) {
            return Err(out_of_range());
        }
        if let Some(own) = registry.team_named(team, model_name) {
            let own = keep(own);
            if !own.is_empty() {
                return Ok(own);
            }
        }
    }
    if registry.name_index_overflows(model_name) {
        return Err(out_of_range());
    }
    Ok(match registry.core_deployments_named(model_name) {
        Some(named) => keep(named),
        None if team_id.is_some() => registry
            .all()
            .iter()
            .filter(|d| core_should_include_deployment(d, model_name, team_id))
            .cloned()
            .collect(),
        None => Vec::new(),
    })
}

/// `_team_deployments_across_teams`: every team's deployments under public name `model`, for a
/// proxy admin calling without a team; a name several teams share is refused.
fn across_teams(registry: &Registry, model: &str) -> Result<Vec<Arc<Deployment>>, Error> {
    if registry.across_teams_index_overflows(model) {
        return Err(Error::IndexOutOfRange {
            model: model.to_owned(),
        });
    }
    let deployments = registry.team_named_across_teams(model);
    let teams: BTreeSet<&str> = deployments
        .iter()
        .filter_map(|d| d.model_info.team_id.as_deref())
        .collect();
    if teams.len() > 1 {
        return Err(Error::MultipleTeams {
            model: model.to_owned(),
        });
    }
    Ok(deployments)
}

/// The access groups of the rows `_core_get_model_list(model_name, team_id)` lists: the
/// group's deployments, an alias's target deployments, a routing group's rows (which carry no
/// access groups), and only when there are none of those, the wildcard's deployments the team
/// may use. An alias whose target only another team's deployments serve has none, as the
/// target does.
pub fn model_access_groups(
    registry: &Registry,
    model: &str,
    team_id: Option<&str>,
) -> BTreeSet<String> {
    let mut rows = all_deployments(registry, model, team_id).unwrap_or_default();
    let mut stripped_rows = 0;
    if let Some(target) = registry.alias_of(model) {
        match registry.routing_group_named(target) {
            Some(group) => stripped_rows += routing_group_rows(registry, group, None).len(),
            None => rows.extend(all_deployments(registry, target, team_id).unwrap_or_default()),
        }
    }
    if let Some(group) = registry.routing_group_named(model) {
        stripped_rows += routing_group_rows(registry, group, None).len();
    }
    let alias_serves_another_team = || {
        registry.alias_of(model).is_some_and(|target| {
            all_deployments(registry, target, None).is_ok_and(|served| !served.is_empty())
        })
    };
    if rows.is_empty() && stripped_rows == 0 && !alias_serves_another_team() {
        rows = registry
            .wildcard_for(model)
            .map(|(_, deployments)| deployments)
            .unwrap_or_default()
            .into_iter()
            .filter(|d| d.listed_for_team(team_id))
            .collect();
    }
    rows.iter()
        .flat_map(|d| d.model_info.access_groups.iter().cloned())
        .collect()
}

fn routing_group_rows(
    registry: &Registry,
    group: &litellm_router_types::RoutingGroupSpec,
    team_id: Option<&str>,
) -> Vec<Arc<Deployment>> {
    crate::routing_groups::members(group, |member| {
        all_deployments(registry, member, team_id).unwrap_or_default()
    })
}

/// `_filter_reserved_deployments` for deployments resolved as `model`: markers dropped (only
/// markers is refused), those that refuse the caller's endpoint dropped (`_drop_strategy_markers`),
/// then the deployments an active access window withholds; when that leaves nothing, the window
/// is named in the refusal.
fn filter_reserved_deployments(
    model: &str,
    deployments: Vec<Arc<Deployment>>,
    caller: Caller<'_>,
    now: Timestamp,
) -> Result<Vec<Arc<Deployment>>, Error> {
    let any = !deployments.is_empty();
    let selectable: Vec<Arc<Deployment>> = deployments
        .into_iter()
        .filter(|d| !is_strategy_marker(d))
        .collect();
    if any && selectable.is_empty() {
        return Err(Error::OnlyMarkers {
            model: model.to_owned(),
        });
    }
    let selectable = eligible_deployments(model, caller, selectable)?;
    let (kept, blocking) = filter_reserved(selectable, caller.team_id, now);
    match blocking {
        Some(window) if kept.is_empty() => Err(Error::Reserved {
            model: model.to_owned(),
            until: window.end_hhmm(),
            timezone: window.timezone,
        }),
        _ => Ok(kept),
    }
}

/// `PatternMatchRouter.route`: copies of a pattern's deployments serving `request`.
fn routed_wildcard(
    pattern: &str,
    request: &str,
    deployments: &[Arc<Deployment>],
) -> Vec<Arc<Deployment>> {
    let groups = regex_match(&pattern_to_regex(pattern), request).unwrap_or_default();
    deployments
        .iter()
        .map(|deployment| routed_deployment(deployment, &groups, request))
        .collect()
}

/// `get_pattern` for `model`: the most specific pattern matching it as spelled, else its
/// provider-prefixed spelling, with the pattern's deployments serving that request.
fn wildcard_route(
    registry: &Registry,
    model: &str,
    wildcard_request: Option<&str>,
) -> Option<(String, Vec<Arc<Deployment>>)> {
    let route = |request: &str| {
        registry
            .wildcard_for(request)
            .map(|(pattern, deployments)| {
                let routed = routed_wildcard(&pattern, request, &deployments);
                (pattern, routed)
            })
    };
    route(model).or_else(|| route(wildcard_request?))
}

fn own_patterns(deployment: &Deployment) -> impl Iterator<Item = &str> {
    [
        deployment.model_info.team_public_model_name.as_deref(),
        Some(deployment.model_name.as_str()),
    ]
    .into_iter()
    .flatten()
    .filter(|pattern| pattern.contains('*'))
}

fn filled_from_own_pattern(deployment: &Arc<Deployment>, spellings: &[&str]) -> Arc<Deployment> {
    own_patterns(deployment)
        .find_map(|pattern| {
            let regex = pattern_to_regex(pattern);
            spellings.iter().find_map(|request| {
                regex_match(&regex, request)
                    .map(|groups| filled_deployment(deployment, &groups, request, &[]))
            })
        })
        .unwrap_or_else(|| deployment.clone())
}

fn filled_from_own_patterns(
    deployments: Vec<Arc<Deployment>>,
    name: &str,
    wildcard_request: Option<&str>,
) -> Vec<Arc<Deployment>> {
    if !deployments.iter().any(|d| d.params.model.contains('*')) {
        return deployments;
    }
    let spellings: Vec<&str> = [Some(name), wildcard_request]
        .into_iter()
        .flatten()
        .collect();
    deployments
        .iter()
        .map(|deployment| filled_from_own_pattern(deployment, &spellings))
        .collect()
}

fn misses_first_own_pattern(deployment: &Deployment, name: &str) -> bool {
    deployment.params.model.contains('*')
        && own_patterns(deployment)
            .next()
            .is_some_and(|pattern| regex_match(&pattern_to_regex(pattern), name).is_none())
}

/// The name resolution would look for under its provider (`get_pattern`'s second spelling), which
/// only the host can infer: one that reaches the pattern routers and that no pattern matches as
/// spelled, or one that names (by id, group, routing group, or an alias to either) a wildcard
/// deployment whose first own pattern misses it as spelled.
pub(crate) fn wildcard_name<'a>(
    registry: &'a Registry,
    name: &'a str,
    specific_deployment: bool,
    team_id: Option<&str>,
) -> Option<&'a str> {
    if specific_deployment {
        return None;
    }
    if !registry.has_name(name)
        && let Some(deployment) = registry.deployment(name)
    {
        return misses_first_own_pattern(&deployment, name).then_some(name);
    }
    let lookup = crate::lookup::Lookup::new(registry);
    let team_patterns = team_id.is_some_and(|team| lookup.has_team_wildcards(team));
    if !team_patterns && !registry.has_wildcards() {
        return None;
    }
    let model = registry.alias_of(name).unwrap_or(name);
    let listed = match registry.routing_group_named(model) {
        Some(group) => routing_group_rows(registry, group, team_id),
        None => all_deployments(registry, model, team_id).unwrap_or_default(),
    };
    if !listed.is_empty() {
        return listed
            .iter()
            .any(|deployment| misses_first_own_pattern(deployment, name))
            .then_some(name);
    }
    let team_misses = || team_id.is_none_or(|team| lookup.team_wildcard(model, team).is_empty());
    let global_misses = || registry.has_wildcards() && registry.wildcard_for(model).is_none();
    (!registry.has_name(model)
        && registry.routing_group_named(model).is_none()
        && team_misses()
        && (team_patterns || global_misses()))
    .then_some(model)
}

/// The first default fallback a name no deployment serves is routed to.
pub fn default_target(dynamic: &crate::config::RouterDynamicConfig) -> Option<&str> {
    dynamic
        .fallbacks
        .default_target()
        .or_else(|| dynamic.default_fallbacks.first().map(String::as_str))
}

/// The router's `default_deployment`, as resolution serves it.
#[derive(Clone, Copy, Debug)]
pub enum DefaultDeployment<'a> {
    Spec(&'a DeploymentSpec),
    /// A value Python cannot copy for a name: resolving to it raises.
    Raises,
}

/// The default deployment as served for `model`: a copy whose `litellm_params.model` is the name.
fn default_for(spec: &DeploymentSpec, model: &str) -> Option<Arc<Deployment>> {
    let mut spec = spec.clone();
    spec.litellm_params
        .insert("model".to_owned(), Value::String(model.to_owned()));
    Deployment::from_spec(spec).ok().map(Arc::new)
}

/// `_core_get_routable_deployments`: the deployments resolution would consider for `request`,
/// before any team, cooldown or strategy filter; nothing when it resolves to nothing or refuses.
pub fn routable(
    registry: &Registry,
    dynamic: &crate::config::RouterDynamicConfig,
    request: &crate::host::RouterRequest,
    refuse_cross_group_litellm_model: bool,
) -> Vec<Arc<Deployment>> {
    let caller = Caller {
        team_id: request.team_id.as_deref(),
        proxy_admin: request.proxy_admin,
        key_models: &request.key_models,
        allowed_models: &request.allowed_models,
        scope_models: &request.scope_models,
        endpoint: request.endpoint.as_deref(),
        requested: &request.model,
        wildcard_request: request.wildcard_request.as_deref(),
        refuse_cross_group_litellm_model,
    };
    match resolve_request(
        registry,
        &request.model,
        false,
        caller,
        default_target(dynamic),
        dynamic.default_ref(),
        Timestamp::now(),
    ) {
        Ok(Some(resolution)) => resolution.deployments,
        Ok(None) | Err(_) => Vec::new(),
    }
}

/// Resolve `name` for `caller`. `None` when nothing serves it (`no_healthy_deployments`).
pub fn resolve_request(
    registry: &Registry,
    name: &str,
    specific_deployment: bool,
    caller: Caller<'_>,
    default_target: Option<&str>,
    default_deployment: Option<DefaultDeployment<'_>>,
    now: Timestamp,
) -> Result<Option<Resolution>, Error> {
    let team_id = caller.team_id;
    let resolved = |kind, group: &str, deployments| {
        Ok(Some(Resolution {
            kind,
            group: group.to_owned(),
            deployments,
        }))
    };
    if specific_deployment {
        let matching = registry
            .all()
            .iter()
            .filter(|d| d.params.model == name)
            .cloned()
            .collect();
        let kept = refuse_cross_group(
            name,
            filter_reserved_deployments(name, matching, caller, now)?,
            caller,
        )?;
        return resolved(ResolveKind::SpecificDeployment, name, kept);
    }
    if !registry.has_name(name)
        && let Some(deployment) = registry.deployment(name)
    {
        let group = deployment.model_name.clone();
        let litellm_model = deployment.params.model.clone();
        let (key_models, allowed_models) = if caller.allowed_models.iter().any(|m| m == name) {
            (&[][..], &[][..])
        } else {
            (caller.key_models, caller.allowed_models)
        };
        let accessible = filter_by_access_groups(
            &group,
            name,
            vec![deployment],
            key_models,
            allowed_models,
            caller.scope_models,
            || model_access_groups(registry, &group, team_id),
        )?;
        if accessible.is_empty() {
            return Ok(None);
        }
        let kept = filter_reserved_deployments(&litellm_model, accessible, caller, now)?;
        let served = filled_from_own_patterns(kept, name, caller.wildcard_request);
        return resolved(ResolveKind::Id, &group, served);
    }
    let aliased = registry.alias_of(name);
    let model = aliased.unwrap_or(name);
    let routing_group = registry
        .routing_group_named(model)
        .map(|group| routing_group_rows(registry, group, team_id));
    let narrow = |model: &str, deployments: Vec<Arc<Deployment>>| {
        let allowed = filter_by_access_groups(
            model,
            name,
            deployments,
            caller.key_models,
            caller.allowed_models,
            caller.scope_models,
            || model_access_groups(registry, model, team_id),
        )?;
        filter_reserved_deployments(model, allowed, caller, now)
    };
    let narrow_to_own_groups = |model: &str, deployments: Vec<Arc<Deployment>>, by_caller: bool| {
        let groups: BTreeSet<String> = deployments
            .iter()
            .flat_map(|d| d.model_info.access_groups.iter().cloned())
            .collect();
        let (key_models, allowed_models) = if by_caller {
            (caller.key_models, caller.allowed_models)
        } else {
            (&[][..], &[][..])
        };
        filter_by_access_groups(
            model,
            name,
            deployments,
            key_models,
            allowed_models,
            caller.scope_models,
            || groups,
        )
    };
    if routing_group.is_none() && !registry.has_name(model) {
        let early = match team_id {
            Some(team) => Some(all_deployments(registry, model, Some(team))?),
            None if caller.proxy_admin => Some(across_teams(registry, model)?),
            None => None,
        }
        .filter(|deployments| !deployments.is_empty());
        if let Some(deployments) = early {
            let allowed = narrow_to_own_groups(model, deployments, true)?;
            let kept = filter_reserved_deployments(model, allowed, caller, now)?;
            let served = filled_from_own_patterns(kept, name, caller.wildcard_request);
            return resolved(ResolveKind::Group, model, served);
        }
        // `_core_wildcard_route_deployments`: the team's own pattern, else the proxy-wide one,
        // each tried as spelled and then under the name's provider (`get_pattern`).
        let team_owned = team_id.and_then(|team| {
            let lookup = crate::lookup::Lookup::new(registry);
            [Some(model), caller.wildcard_request]
                .into_iter()
                .flatten()
                .map(|request| (request, lookup.team_wildcard(request, team)))
                .find(|(_, deployments)| !deployments.is_empty())
        });
        if let Some((request, deployments)) = team_owned {
            let routed = deployments.iter().flat_map(|deployment| {
                let public = deployment.model_info.team_public_model_name.as_deref();
                let pattern = public.unwrap_or(request);
                routed_wildcard(pattern, request, std::slice::from_ref(deployment))
            });
            let allowed = narrow_to_own_groups(model, routed.collect(), false)?;
            let kept = filter_reserved_deployments(model, allowed, caller, now)?;
            return resolved(ResolveKind::Wildcard, model, kept);
        }
        if let Some((pattern, deployments)) =
            wildcard_route(registry, model, caller.wildcard_request)
        {
            let allowed = narrow_to_own_groups(model, deployments, false)?;
            let kept = filter_reserved_deployments(model, allowed, caller, now)?;
            return resolved(ResolveKind::Wildcard, &pattern, kept);
        }
        match default_deployment {
            Some(DefaultDeployment::Raises) => {
                return Err(Error::DefaultDeploymentRaises {
                    model: model.to_owned(),
                });
            }
            Some(DefaultDeployment::Spec(spec)) => {
                if let Some(deployment) = default_for(spec, model) {
                    let kept = filter_reserved_deployments(model, vec![deployment], caller, now)?;
                    return resolved(ResolveKind::Default, model, kept);
                }
            }
            None => {}
        }
    }
    let (kind, listed) = match routing_group {
        Some(deployments) => (ResolveKind::RoutingGroup, deployments),
        None if aliased.is_some() => (
            ResolveKind::Alias,
            all_deployments(registry, model, team_id)?,
        ),
        None => (
            ResolveKind::Group,
            all_deployments(registry, model, team_id)?,
        ),
    };
    let listed_any = !listed.is_empty();
    let deployments = narrow(model, listed)?;
    if !deployments.is_empty() {
        let served = filled_from_own_patterns(deployments, name, caller.wildcard_request);
        return resolved(kind, model, served);
    }
    let mut access_emptied = listed_any;
    if !listed_any {
        // The caller may have named a deployment's litellm model instead.
        let by_model: Vec<Arc<Deployment>> = registry
            .all()
            .iter()
            .filter(|d| d.params.model == model)
            .cloned()
            .collect();
        let found = !by_model.is_empty();
        let deployments = refuse_cross_group(model, narrow(model, by_model)?, caller)?;
        if !deployments.is_empty() {
            return resolved(ResolveKind::Group, model, deployments);
        }
        access_emptied = found;
    }
    if let Some(target) = default_target.filter(|target| !access_emptied && !target.is_empty()) {
        let deployments = narrow(target, all_deployments(registry, target, team_id)?)?;
        if !deployments.is_empty() {
            return resolved(ResolveKind::Group, target, deployments);
        }
        // `_common_checks_available_deployment` re-assigned the name: its error names the target.
        return Err(Error::UnknownModel {
            model: target.to_owned(),
        });
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use rstest::{fixture, rstest};
    use serde_json::{Value, json};

    use super::*;
    use crate::registry::DeploymentSpec;

    fn registry(entries: Value) -> Registry {
        let specs: Vec<DeploymentSpec> = serde_json::from_value(entries).unwrap();
        Registry::build(specs, BTreeMap::new(), Vec::new()).unwrap()
    }

    fn ids(resolution: Option<Resolution>) -> Vec<String> {
        resolution
            .map(|r| r.deployments.iter().map(|d| d.id.clone()).collect())
            .unwrap_or_default()
    }

    #[test]
    fn an_access_group_only_caller_is_kept_to_its_groups() {
        let registry = registry(json!([
            {"model_name": "g", "litellm_params": {"model": "openai/a"}, "model_info": {"id": "a", "access_groups": ["A"]}},
            {"model_name": "g", "litellm_params": {"model": "openai/b"}, "model_info": {"id": "b", "access_groups": ["B"]}},
        ]));
        let allowed = vec!["A".to_owned()];
        let caller = Caller {
            allowed_models: &allowed,
            ..Caller::default()
        };
        let resolved = resolve_request(&registry, "g", false, caller, None, None, Timestamp::now());
        assert_eq!(ids(resolved.unwrap()), ["a"]);
        // The litellm model string is not narrowed (python-fixes-to-make.md).
        let by_model = resolve_request(
            &registry,
            "openai/b",
            false,
            caller,
            None,
            None,
            Timestamp::now(),
        );
        assert_eq!(ids(by_model.unwrap()), ["b"]);
    }

    #[fixture]
    fn shared_group() -> Registry {
        registry(json!([
            {"model_name": "shared", "litellm_params": {"model": "openai/pub"}, "model_info": {"id": "pub", "access_groups": ["public"]}},
            {"model_name": "shared", "litellm_params": {"model": "openai/priv"}, "model_info": {"id": "priv", "access_groups": ["private"]}},
        ]))
    }

    #[rstest]
    #[case::a_key_kept_to_one_group_is_not_widened_by_its_team(&["public"], &["private", "public"], "shared", &["pub"])]
    #[case::a_key_kept_to_one_group_cannot_pin_its_teams_other_group(&["public"], &["private", "public"], "priv", &[])]
    #[case::a_key_kept_to_one_group_is_not_widened_by_a_team_naming_the_model(&["public"], &["public", "shared"], "shared", &["pub"])]
    #[case::a_key_inheriting_its_team_keeps_every_team_group(&["all-team-models"], &["all-team-models", "private", "public"], "shared", &["pub", "priv"])]
    #[case::a_key_with_no_list_keeps_every_team_group(&[], &["private", "public"], "shared", &["pub", "priv"])]
    #[case::a_key_naming_the_model_keeps_the_whole_group(&["shared"], &["public", "shared"], "shared", &["pub", "priv"])]
    #[case::a_key_allowing_every_model_keeps_the_whole_group(&["*"], &["*", "public"], "shared", &["pub", "priv"])]
    #[case::a_key_pattern_matching_the_model_stays_kept_to_its_group(&["public", "sha*"], &["private", "public", "sha*"], "shared", &["pub"])]
    #[case::a_key_that_does_not_reach_the_model_stays_kept_to_its_teams_group(&["other"], &["other", "public"], "shared", &["pub"])]
    fn a_keys_own_access_groups_narrow_before_its_teams(
        shared_group: Registry,
        #[case] key: &[&str],
        #[case] allowed: &[&str],
        #[case] name: &str,
        #[case] expected: &[&str],
    ) {
        let key_models: Vec<String> = key.iter().map(|m| (*m).to_owned()).collect();
        let allowed_models: Vec<String> = allowed.iter().map(|m| (*m).to_owned()).collect();
        let caller = Caller {
            key_models: &key_models,
            allowed_models: &allowed_models,
            ..Caller::default()
        };
        let resolved = resolve_request(
            &shared_group,
            name,
            false,
            caller,
            None,
            None,
            Timestamp::now(),
        );
        assert_eq!(ids(resolved.unwrap()), expected);
    }

    #[rstest]
    #[case::access_group_pins_its_own_deployment(&["public"], "pub", &["pub"])]
    #[case::access_group_cannot_pin_another_groups_deployment(&["public"], "priv", &[])]
    #[case::the_other_access_group_pins_its_deployment(&["private"], "priv", &["priv"])]
    #[case::the_owning_group_pins_any_of_its_deployments(&["shared"], "priv", &["priv"])]
    #[case::an_exact_id_grant_beside_another_access_group(&["public", "priv"], "priv", &["priv"])]
    #[case::an_unrestricted_caller_pins_any_deployment(&[], "priv", &["priv"])]
    #[case::every_model_pins_any_deployment(&["*"], "priv", &["priv"])]
    #[case::every_proxy_model_pins_any_deployment(&["all-proxy-models"], "priv", &["priv"])]
    #[case::the_group_name_stays_kept_to_the_callers_access_group(&["public"], "shared", &["pub"])]
    #[case::every_model_beside_an_access_group_keeps_the_whole_group(&["public", "*"], "shared", &["pub", "priv"])]
    #[case::every_proxy_model_beside_an_access_group_keeps_the_whole_group(&["public", "all-proxy-models"], "shared", &["pub", "priv"])]
    fn pinned_deployment_respects_caller_access_groups(
        shared_group: Registry,
        #[case] allowed: &[&str],
        #[case] name: &str,
        #[case] expected: &[&str],
    ) {
        let allowed_models: Vec<String> = allowed.iter().map(|m| (*m).to_owned()).collect();
        let caller = Caller {
            allowed_models: &allowed_models,
            ..Caller::default()
        };
        let resolved = resolve_request(
            &shared_group,
            name,
            false,
            caller,
            None,
            None,
            Timestamp::UNIX_EPOCH,
        );
        assert_eq!(ids(resolved.unwrap()), expected);
    }

    #[test]
    fn a_team_lists_its_public_name_after_deployments_are_added_edited_and_deleted() {
        let team_deployment = |id: &str, team: &str, public: &str| -> DeploymentSpec {
            serde_json::from_value(json!({
                "model_name": format!("m-{id}"),
                "litellm_params": {"model": format!("openai/{id}")},
                "model_info": {"id": id, "team_id": team, "team_public_model_name": public},
            }))
            .unwrap()
        };
        let listed = |registry: &Registry, team: &str| -> Vec<String> {
            all_deployments(registry, "pub", Some(team))
                .unwrap()
                .iter()
                .map(|d| d.id.clone())
                .collect()
        };
        let mut registry = Registry::build(
            vec![
                team_deployment("t1", "T", "pub"),
                team_deployment("o1", "U", "pub"),
                team_deployment("t2", "T", "other"),
            ],
            BTreeMap::new(),
            Vec::new(),
        )
        .unwrap();
        registry
            .push_built(team_deployment("t3", "T", "pub"), true)
            .unwrap();
        assert_eq!(listed(&registry, "T"), ["t1", "t3"]);
        let edited = registry
            .apply(
                &crate::registry::ChangeSet {
                    upserts: vec![
                        team_deployment("t2", "T", "pub"),
                        team_deployment("o1", "T", "pub"),
                    ],
                    deletes: vec!["t1".to_owned()],
                    ..crate::registry::ChangeSet::default()
                },
                None,
            )
            .unwrap();
        assert_eq!(listed(&edited, "T"), ["t3", "t2", "o1"]);
        assert!(listed(&edited, "U").is_empty());
    }

    #[test]
    fn a_proxy_admin_is_refused_a_public_name_several_teams_share() {
        let registry = registry(json!([
            {"model_name": "x", "litellm_params": {"model": "openai/x"}, "model_info": {"id": "x", "team_id": "tx", "team_public_model_name": "pub"}},
            {"model_name": "y", "litellm_params": {"model": "openai/y"}, "model_info": {"id": "y", "team_id": "ty", "team_public_model_name": "pub"}},
        ]));
        let caller = Caller {
            proxy_admin: true,
            ..Caller::default()
        };
        let refused = resolve_request(
            &registry,
            "pub",
            false,
            caller,
            None,
            None,
            Timestamp::now(),
        );
        assert!(matches!(refused, Err(Error::MultipleTeams { model }) if model == "pub"));
    }

    #[rstest]
    #[case::a_team_key_kept_to_one_group(&["grpA"], Some("t"), &["x"])]
    #[case::a_team_key_with_no_list(&[], Some("t"), &["x", "y"])]
    #[case::an_admin_key_kept_to_one_group(&["grpA"], None, &["x"])]
    #[case::an_admin_key_with_no_list(&[], None, &["x", "y"])]
    fn a_teams_public_name_is_narrowed_by_the_keys_own_access_group(
        #[case] key: &[&str],
        #[case] team_id: Option<&str>,
        #[case] expected: &[&str],
    ) {
        let registry = registry(json!([
            {"model_name": "x", "litellm_params": {"model": "openai/x"}, "model_info": {"id": "x", "team_id": "t", "team_public_model_name": "pub", "access_groups": ["grpA"]}},
            {"model_name": "y", "litellm_params": {"model": "openai/y"}, "model_info": {"id": "y", "team_id": "t", "team_public_model_name": "pub", "access_groups": ["grpB"]}},
        ]));
        let key_models: Vec<String> = key.iter().map(|m| (*m).to_owned()).collect();
        let allowed_models: Vec<String> = ["grpA", "grpB"].map(str::to_owned).to_vec();
        let caller = Caller {
            key_models: &key_models,
            allowed_models: &allowed_models,
            team_id,
            proxy_admin: team_id.is_none(),
            ..Caller::default()
        };
        let resolved = resolve_request(
            &registry,
            "pub",
            false,
            caller,
            None,
            None,
            Timestamp::now(),
        );
        assert_eq!(ids(resolved.unwrap()), expected);
    }

    fn owned(list: &[&str]) -> Vec<String> {
        list.iter().map(|m| (*m).to_owned()).collect()
    }

    #[fixture]
    fn scoped_group() -> Registry {
        registry(json!([
            {"model_name": "shared", "litellm_params": {"model": "openai/a"}, "model_info": {"id": "a", "access_groups": ["A"]}},
            {"model_name": "shared", "litellm_params": {"model": "openai/ab"}, "model_info": {"id": "ab", "access_groups": ["A", "B"]}},
            {"model_name": "shared", "litellm_params": {"model": "openai/open"}, "model_info": {"id": "open"}},
        ]))
    }

    #[rstest]
    #[case::a_scope_keeps_a_shared_name_to_its_group(&[], vec![vec!["A"]], "shared", &["a", "ab"])]
    #[case::a_scope_naming_the_model_keeps_every_deployment(&[], vec![vec!["A", "shared"]], "shared", &["a", "ab", "open"])]
    #[case::a_scope_allowing_every_model_keeps_every_deployment(&[], vec![vec!["A", "*"]], "shared", &["a", "ab", "open"])]
    #[case::a_scope_allowing_every_proxy_model_keeps_every_deployment(&[], vec![vec!["A", "all-proxy-models"]], "shared", &["a", "ab", "open"])]
    #[case::an_empty_scope_keeps_every_deployment(&[], vec![vec![]], "shared", &["a", "ab", "open"])]
    #[case::a_scope_granting_none_of_the_models_groups_keeps_every_deployment(&[], vec![vec!["C", "sha*"]], "shared", &["a", "ab", "open"])]
    #[case::two_scopes_keep_what_both_grant(&[], vec![vec!["A"], vec!["B"]], "shared", &["ab"])]
    #[case::a_scope_and_the_keys_group_keep_what_both_grant(&["A"], vec![vec!["B"]], "shared", &["ab"])]
    #[case::a_scope_pins_a_deployment_in_its_group(&[], vec![vec!["B"]], "ab", &["ab"])]
    #[case::a_scope_naming_the_deployment_id_pins_it(&[], vec![vec!["A", "open"]], "open", &["open"])]
    #[case::a_key_that_alone_leaves_nothing_keeps_the_empty_result(&["B"], vec![vec!["A"]], "a", &[])]
    fn a_callers_scopes_each_narrow_to_their_access_groups(
        scoped_group: Registry,
        #[case] key: &[&str],
        #[case] scopes: Vec<Vec<&str>>,
        #[case] name: &str,
        #[case] expected: &[&str],
    ) {
        let key_models = owned(key);
        let scope_models: Vec<Vec<String>> = scopes.iter().map(|scope| owned(scope)).collect();
        let caller = Caller {
            key_models: &key_models,
            allowed_models: &key_models,
            scope_models: &scope_models,
            ..Caller::default()
        };
        let resolved = resolve_request(
            &scoped_group,
            name,
            false,
            caller,
            None,
            None,
            Timestamp::now(),
        );
        assert_eq!(ids(resolved.unwrap()), expected);
    }

    #[rstest]
    #[case::a_key_and_a_scope_sharing_no_deployment(&["H"], vec![vec!["G"]], "inter")]
    #[case::two_scopes_sharing_no_deployment(&[], vec![vec!["G"], vec!["H"]], "inter")]
    #[case::a_scope_pinning_a_deployment_outside_its_group(&[], vec![vec!["H"]], "g-only")]
    #[case::a_key_naming_the_deployment_id_pinning_outside_a_scopes_group(&["g-only"], vec![vec!["H"]], "g-only")]
    fn limits_that_leave_none_of_a_models_deployments_refuse_the_caller(
        #[case] key: &[&str],
        #[case] scopes: Vec<Vec<&str>>,
        #[case] name: &str,
    ) {
        let registry = registry(json!([
            {"model_name": "inter", "litellm_params": {"model": "openai/g"}, "model_info": {"id": "g-only", "access_groups": ["G"]}},
            {"model_name": "inter", "litellm_params": {"model": "openai/h"}, "model_info": {"id": "h-only", "access_groups": ["H"]}},
        ]));
        let key_models = owned(key);
        let scope_models: Vec<Vec<String>> = scopes.iter().map(|scope| owned(scope)).collect();
        let caller = Caller {
            key_models: &key_models,
            allowed_models: &key_models,
            scope_models: &scope_models,
            ..Caller::default()
        };
        let refused = resolve_request(&registry, name, false, caller, None, None, Timestamp::now());
        assert!(
            matches!(&refused, Err(Error::NoPermittedDeployments { model }) if model == "inter"),
            "{refused:?}"
        );
    }

    #[rstest]
    #[case::an_unrestricted_caller(None, &[], vec![], &["open", "grouped"])]
    #[case::a_key_kept_to_a_group_is_not_narrowed_on_a_wildcard_route(None, &["G"], vec![], &["open", "grouped"])]
    #[case::a_key_with_a_group_and_the_pattern_is_not_narrowed(None, &["G", "openai/*"], vec![], &["open", "grouped"])]
    #[case::a_scope_kept_to_a_group(None, &[], vec![vec!["G"]], &["grouped"])]
    #[case::a_teams_own_wildcard_kept_to_a_scopes_group(Some("T"), &[], vec![vec!["G"]], &["team-grouped"])]
    fn a_wildcard_routed_name_is_kept_to_a_scopes_group_and_not_a_keys(
        #[case] team_id: Option<&str>,
        #[case] key: &[&str],
        #[case] scopes: Vec<Vec<&str>>,
        #[case] expected: &[&str],
    ) {
        let registry = registry(json!([
            {"model_name": "openai/*", "litellm_params": {"model": "openai/*"}, "model_info": {"id": "open"}},
            {"model_name": "openai/*", "litellm_params": {"model": "openai/*"}, "model_info": {"id": "grouped", "access_groups": ["G"]}},
            {"model_name": "model_name_t_1", "litellm_params": {"model": "openai/*"},
             "model_info": {"id": "team-open", "team_id": "T", "team_public_model_name": "openai/*"}},
            {"model_name": "model_name_t_2", "litellm_params": {"model": "openai/*"},
             "model_info": {"id": "team-grouped", "team_id": "T", "team_public_model_name": "openai/*", "access_groups": ["G"]}},
        ]));
        let key_models = owned(key);
        let scope_models: Vec<Vec<String>> = scopes.iter().map(|scope| owned(scope)).collect();
        let caller = Caller {
            team_id,
            key_models: &key_models,
            allowed_models: &key_models,
            scope_models: &scope_models,
            ..Caller::default()
        };
        let resolved = resolve_request(
            &registry,
            "openai/gpt-6-luna",
            false,
            caller,
            None,
            None,
            Timestamp::now(),
        );
        assert_eq!(ids(resolved.unwrap()), expected);
    }

    #[rstest]
    #[case::a_scope_naming_the_alias(&[], vec![vec!["fast", "G"]], &["open", "grouped"])]
    #[case::a_key_naming_the_alias_stays_kept_to_its_group(&["fast", "G"], vec![], &["grouped"])]
    #[case::a_scope_naming_only_the_group(&[], vec![vec!["G"]], &["grouped"])]
    fn a_scope_naming_an_alias_reaches_every_deployment_of_its_target_and_a_key_does_not(
        #[case] key: &[&str],
        #[case] scopes: Vec<Vec<&str>>,
        #[case] expected: &[&str],
    ) {
        let specs: Vec<DeploymentSpec> = serde_json::from_value(json!([
            {"model_name": "gpub", "litellm_params": {"model": "openai/open"}, "model_info": {"id": "open"}},
            {"model_name": "gpub", "litellm_params": {"model": "openai/grouped"}, "model_info": {"id": "grouped", "access_groups": ["G"]}},
        ]))
        .unwrap();
        let aliases = BTreeMap::from([("fast".to_owned(), "gpub".to_owned())]);
        let registry = Registry::build(specs, aliases, Vec::new()).unwrap();
        let key_models = owned(key);
        let scope_models: Vec<Vec<String>> = scopes.iter().map(|scope| owned(scope)).collect();
        let caller = Caller {
            key_models: &key_models,
            allowed_models: &key_models,
            scope_models: &scope_models,
            ..Caller::default()
        };
        let resolved = resolve_request(
            &registry,
            "fast",
            false,
            caller,
            None,
            None,
            Timestamp::now(),
        );
        assert_eq!(ids(resolved.unwrap()), expected);
    }

    #[rstest]
    #[case::a_team_caller(Some("t"))]
    #[case::a_proxy_admin(None)]
    fn a_teams_public_name_is_kept_to_a_scopes_group(#[case] team_id: Option<&str>) {
        let registry = registry(json!([
            {"model_name": "x", "litellm_params": {"model": "openai/x"}, "model_info": {"id": "x", "team_id": "t", "team_public_model_name": "pub", "access_groups": ["G"]}},
            {"model_name": "y", "litellm_params": {"model": "openai/y"}, "model_info": {"id": "y", "team_id": "t", "team_public_model_name": "pub"}},
        ]));
        let scope_models = vec![owned(&["G"])];
        let caller = Caller {
            team_id,
            proxy_admin: team_id.is_none(),
            scope_models: &scope_models,
            ..Caller::default()
        };
        let resolved = resolve_request(
            &registry,
            "pub",
            false,
            caller,
            None,
            None,
            Timestamp::now(),
        );
        assert_eq!(ids(resolved.unwrap()), ["x"]);
    }

    fn wildcard_group() -> Value {
        json!([{
            "model_name": "openai/*",
            "litellm_params": {"model": "openai/*"},
            "model_info": {"id": "w", "supports_prompt_cache_breakpoint": true},
        }])
    }

    #[test]
    fn a_wildcard_serves_the_matched_model_without_its_cache_flags() {
        let registry = registry(wildcard_group());
        let resolved = resolve_request(
            &registry,
            "openai/gpt-4o",
            false,
            Caller::default(),
            None,
            None,
            Timestamp::now(),
        );
        let resolution = resolved.unwrap().unwrap();
        assert_eq!(resolution.kind, ResolveKind::Wildcard);
        assert_eq!(resolution.deployments[0].params.model, "openai/gpt-4o");
        assert_eq!(
            resolution.deployments[0].record()["model_info"],
            json!({"id": "w"})
        );
    }

    #[test]
    fn an_alias_to_a_wildcard_fills_the_model_from_its_target() {
        let specs: Vec<DeploymentSpec> = serde_json::from_value(wildcard_group()).unwrap();
        let aliases = BTreeMap::from([("al".to_owned(), "openai/gpt-4o".to_owned())]);
        let registry = Registry::build(specs, aliases, Vec::new()).unwrap();
        let resolved = resolve_request(
            &registry,
            "al",
            false,
            Caller::default(),
            None,
            None,
            Timestamp::now(),
        );
        assert_eq!(
            resolved.unwrap().unwrap().deployments[0].params.model,
            "openai/gpt-4o"
        );
    }

    #[rstest]
    #[case::a_team_whose_own_deployment_lacks_the_tag(Some("team-x"), &["other-tag"])]
    #[case::a_team_whose_own_deployment_has_the_tag(Some("team-y"), &["my-tag"])]
    #[case::no_team(None, &["my-tag", "other-tag"])]
    fn an_alias_has_the_access_groups_its_target_has_for_the_same_team(
        #[case] team_id: Option<&str>,
        #[case] expected: &[&str],
    ) {
        let specs: Vec<DeploymentSpec> = serde_json::from_value(json!([
            {"model_name": "dup-name", "litellm_params": {"model": "openai/x"}, "model_info": {"id": "x", "access_groups": ["other-tag"], "team_id": "team-x"}},
            {"model_name": "dup-name", "litellm_params": {"model": "openai/y"}, "model_info": {"id": "y", "access_groups": ["my-tag"], "team_id": "team-y"}},
        ]))
        .unwrap();
        let aliases = BTreeMap::from([("dup-alias".to_owned(), "dup-name".to_owned())]);
        let registry = Registry::build(specs, aliases, Vec::new()).unwrap();

        let by_alias = model_access_groups(&registry, "dup-alias", team_id);

        assert_eq!(
            by_alias,
            model_access_groups(&registry, "dup-name", team_id)
        );
        assert_eq!(
            by_alias.iter().map(String::as_str).collect::<Vec<_>>(),
            expected
        );
    }

    #[rstest]
    #[case::a_team_owning_one_of_the_wildcards(Some("team-x"), &["open-tag", "x-tag"])]
    #[case::a_team_owning_none(Some("team-z"), &["open-tag"])]
    #[case::no_team(None, &["open-tag", "x-tag", "y-tag"])]
    fn a_wildcards_access_groups_count_only_the_deployments_the_team_may_use(
        #[case] team_id: Option<&str>,
        #[case] expected: &[&str],
    ) {
        let specs: Vec<DeploymentSpec> = serde_json::from_value(json!([
            {"model_name": "vendor/*", "litellm_params": {"model": "openai/*"}, "model_info": {"id": "x", "access_groups": ["x-tag"], "team_id": "team-x"}},
            {"model_name": "vendor/*", "litellm_params": {"model": "openai/*"}, "model_info": {"id": "y", "access_groups": ["y-tag"], "team_id": "team-y"}},
            {"model_name": "vendor/*", "litellm_params": {"model": "openai/*"}, "model_info": {"id": "open", "access_groups": ["open-tag"]}},
        ]))
        .unwrap();
        let registry = Registry::build(specs, BTreeMap::new(), Vec::new()).unwrap();

        assert_eq!(
            model_access_groups(&registry, "vendor/m", team_id)
                .iter()
                .map(String::as_str)
                .collect::<Vec<_>>(),
            expected
        );
    }

    #[rstest]
    #[case::a_team_the_target_does_not_serve(Some("team-t"), &[])]
    #[case::the_team_that_owns_the_target(Some("team-u"), &["u-group"])]
    #[case::no_team(None, &["u-group"])]
    fn an_alias_to_another_teams_model_does_not_take_a_wildcards_access_groups(
        #[case] team_id: Option<&str>,
        #[case] expected: &[&str],
    ) {
        let specs: Vec<DeploymentSpec> = serde_json::from_value(json!([
            {"model_name": "openai/*", "litellm_params": {"model": "openai/*"}, "model_info": {"id": "wild", "access_groups": ["wild-group"]}},
            {"model_name": "tgt", "litellm_params": {"model": "openai/x"}, "model_info": {"id": "x", "access_groups": ["u-group"], "team_id": "team-u"}},
        ]))
        .unwrap();
        let aliases = BTreeMap::from([
            ("openai/my-alias".to_owned(), "tgt".to_owned()),
            ("openai/dangling".to_owned(), "missing".to_owned()),
        ]);
        let registry = Registry::build(specs, aliases, Vec::new()).unwrap();

        let groups = |model: &str| -> Vec<String> {
            model_access_groups(&registry, model, team_id)
                .into_iter()
                .collect()
        };

        assert_eq!(groups("openai/my-alias"), expected);
        assert_eq!(groups("openai/dangling"), ["wild-group"]);
    }

    #[test]
    fn a_name_no_pattern_matches_is_tried_under_its_provider() {
        let registry = registry(wildcard_group());
        assert_eq!(
            wildcard_name(&registry, "gpt-4o", false, None),
            Some("gpt-4o")
        );
        assert_eq!(wildcard_name(&registry, "openai/gpt-4o", false, None), None);
        let caller = Caller {
            wildcard_request: Some("openai/gpt-4o"),
            ..Caller::default()
        };
        let resolved = resolve_request(
            &registry,
            "gpt-4o",
            false,
            caller,
            None,
            None,
            Timestamp::now(),
        );
        let resolution = resolved.unwrap().unwrap();
        assert_eq!(resolution.group, "openai/*");
        assert_eq!(resolution.deployments[0].params.model, "openai/gpt-4o");
    }

    fn ids_of_wildcards() -> Registry {
        registry(json!([
            {"model_name": "openai/*", "litellm_params": {"model": "openai/az-*"},
             "model_info": {"id": "openai/myid"}},
            {"model_name": "openai/*", "litellm_params": {"model": "openai/*"},
             "model_info": {"id": "gpt-4o"}},
            {"model_name": "g", "litellm_params": {"model": "openai/g"}, "model_info": {"id": "plain"}},
        ]))
    }

    #[rstest]
    #[case::matched_as_spelled("openai/myid", None)]
    #[case::missed_as_spelled("gpt-4o", Some("gpt-4o"))]
    #[case::not_a_wildcard("plain", None)]
    fn a_wildcard_deployments_id_is_tried_under_its_provider_when_its_pattern_misses(
        #[case] id: &str,
        #[case] expected: Option<&str>,
    ) {
        assert_eq!(
            wildcard_name(&ids_of_wildcards(), id, false, None),
            expected
        );
    }

    #[rstest]
    #[case::as_spelled("openai/myid", None, "openai/az-myid")]
    #[case::under_its_provider("gpt-4o", Some("openai/gpt-4o"), "openai/gpt-4o")]
    #[case::unmatched("gpt-4o", None, "openai/*")]
    #[case::not_a_wildcard("plain", None, "openai/g")]
    fn a_deployment_named_by_id_is_filled_from_its_own_pattern(
        #[case] id: &str,
        #[case] wildcard_request: Option<&str>,
        #[case] expected_model: &str,
    ) {
        let caller = Caller {
            wildcard_request,
            ..Caller::default()
        };
        let resolution = resolve_request(
            &ids_of_wildcards(),
            id,
            false,
            caller,
            None,
            None,
            Timestamp::now(),
        )
        .unwrap()
        .unwrap();
        assert_eq!(resolution.kind, ResolveKind::Id);
        assert_eq!(resolution.deployments[0].params.model, expected_model);
    }

    #[rstest]
    fn a_team_pattern_matching_under_the_provider_fills_before_the_deployments_own_name() {
        let registry = registry(json!([
            {"model_name": "gpt-*", "litellm_params": {"model": "azure/*"},
             "model_info": {"id": "gpt-4o-mini", "team_id": "T", "team_public_model_name": "openai/*"}},
        ]));
        assert_eq!(
            wildcard_name(&registry, "gpt-4o-mini", false, Some("T")),
            Some("gpt-4o-mini")
        );
        let caller = Caller {
            team_id: Some("T"),
            wildcard_request: Some("openai/gpt-4o-mini"),
            ..Caller::default()
        };
        let resolution = resolve_request(
            &registry,
            "gpt-4o-mini",
            false,
            caller,
            None,
            None,
            Timestamp::now(),
        )
        .unwrap()
        .unwrap();
        assert_eq!(resolution.kind, ResolveKind::Id);
        assert_eq!(resolution.deployments[0].params.model, "azure/gpt-4o-mini");
    }

    fn wildcard_with_its_own_cache_flags(aliases: &[(&str, &str)]) -> Registry {
        let specs: Vec<DeploymentSpec> = serde_json::from_value(json!([
            {"model_name": "openai/*", "litellm_params": {"model": "openai/gpt-5.6-*"},
             "model_info": {"id": "openai/luna", "supports_prompt_caching": false,
                            "supports_openai_prompt_cache_breakpoint": true}},
        ]))
        .unwrap();
        let aliases = aliases
            .iter()
            .map(|(alias, target)| ((*alias).to_owned(), (*target).to_owned()))
            .collect();
        Registry::build(specs, aliases, Vec::new()).unwrap()
    }

    #[rstest]
    #[case::by_id("openai/luna", &[], None, ResolveKind::Id, "openai/gpt-5.6-luna")]
    #[case::by_an_alias_to_its_group(
        "luna",
        &[("luna", "openai/*")],
        Some("openai/luna"),
        ResolveKind::Alias,
        "openai/gpt-5.6-luna"
    )]
    fn a_wildcard_served_under_another_name_is_filled_and_keeps_its_own_cache_flags(
        #[case] name: &str,
        #[case] aliases: &[(&str, &str)],
        #[case] wildcard_request: Option<&str>,
        #[case] kind: ResolveKind,
        #[case] expected_model: &str,
    ) {
        let registry = wildcard_with_its_own_cache_flags(aliases);
        let caller = Caller {
            wildcard_request,
            ..Caller::default()
        };
        let resolution =
            resolve_request(&registry, name, false, caller, None, None, Timestamp::now())
                .unwrap()
                .unwrap();
        let served = &resolution.deployments[0];
        assert_eq!(resolution.kind, kind);
        assert_eq!(served.params.model, expected_model);
        assert_eq!(
            served.model_info.raw.get("supports_prompt_caching"),
            Some(&json!(false))
        );
        assert_eq!(
            served
                .model_info
                .raw
                .get("supports_openai_prompt_cache_breakpoint"),
            Some(&json!(true))
        );
    }

    #[rstest]
    #[case::misses_as_spelled(&[("luna", "openai/*")], "luna", Some("luna"))]
    #[case::matches_as_spelled(&[("openai/luna-2", "openai/*")], "openai/luna-2", None)]
    fn an_alias_to_a_wildcard_group_is_tried_under_its_provider_when_its_pattern_misses(
        #[case] aliases: &[(&str, &str)],
        #[case] name: &str,
        #[case] expected: Option<&str>,
    ) {
        assert_eq!(
            wildcard_name(
                &wildcard_with_its_own_cache_flags(aliases),
                name,
                false,
                None
            ),
            expected
        );
    }

    fn wildcards_behind_groups(aliases: &[(&str, &str)], group_name: &str) -> Registry {
        let specs: Vec<DeploymentSpec> = serde_json::from_value(json!([
            {"model_name": "openai/*", "litellm_params": {"model": "openai/*"}, "model_info": {"id": "w"}},
            {"model_name": "model_name_T_1", "litellm_params": {"model": "azure/*"},
             "model_info": {"id": "tw", "team_id": "T", "team_public_model_name": "team-a/*"}},
        ]))
        .unwrap();
        let group: litellm_router_types::RoutingGroupSpec = serde_json::from_value(json!({
            "group_name": group_name, "models": ["openai/*"], "routing_strategy": "simple-shuffle",
        }))
        .unwrap();
        let aliases = aliases
            .iter()
            .map(|(alias, target)| ((*alias).to_owned(), (*target).to_owned()))
            .collect();
        Registry::build(specs, aliases, vec![group]).unwrap()
    }

    #[rstest]
    #[case::a_routing_group("gpt-4o", &[], "gpt-4o", None, Some("gpt-4o"), "openai/gpt-4o")]
    #[case::an_alias_to_a_routing_group("gpt-4o", &[("gpt-4o", "rg")], "rg", None, Some("gpt-4o"), "openai/gpt-4o")]
    #[case::an_alias_to_a_team_wildcard(
        "team-a/fast-alias",
        &[("team-a/fast-alias", "team-a/*")],
        "rg",
        Some("T"),
        None,
        "azure/fast-alias"
    )]
    fn a_wildcard_reached_through_a_group_is_filled_from_the_requested_name(
        #[case] name: &str,
        #[case] aliases: &[(&str, &str)],
        #[case] group_name: &str,
        #[case] team_id: Option<&str>,
        #[case] expected_wildcard_name: Option<&str>,
        #[case] expected_model: &str,
    ) {
        let registry = wildcards_behind_groups(aliases, group_name);
        let asked = wildcard_name(&registry, name, false, team_id);
        assert_eq!(asked, expected_wildcard_name);
        let provider_spelling = asked.map(|asked| format!("openai/{asked}"));
        let caller = Caller {
            team_id,
            wildcard_request: provider_spelling.as_deref(),
            ..Caller::default()
        };
        let resolution =
            resolve_request(&registry, name, false, caller, None, None, Timestamp::now())
                .unwrap()
                .unwrap();
        assert_eq!(
            resolution
                .deployments
                .iter()
                .map(|d| d.params.model.as_str())
                .collect::<Vec<_>>(),
            [expected_model]
        );
    }

    #[rstest]
    fn a_bare_name_is_tried_under_its_provider_against_the_teams_own_wildcard() {
        let registry = registry(json!([
            {"model_name": "model_name_tw_1", "litellm_params": {"model": "openai/*"},
             "model_info": {"id": "tw", "team_id": "TW", "team_public_model_name": "openai/*"}},
            {"model_name": "g", "litellm_params": {"model": "openai/g"}, "model_info": {"id": "g"}},
        ]));
        // No proxy-wide wildcard: only the team's patterns call for the provider spelling.
        assert_eq!(
            wildcard_name(&registry, "gpt-4o-mini", false, Some("TW")),
            Some("gpt-4o-mini")
        );
        assert_eq!(wildcard_name(&registry, "gpt-4o-mini", false, None), None);
        assert_eq!(
            wildcard_name(&registry, "openai/gpt-4o-mini", false, Some("TW")),
            None
        );
        let resolve = |team_id| {
            let caller = Caller {
                team_id,
                wildcard_request: Some("openai/gpt-4o-mini"),
                ..Caller::default()
            };
            resolve_request(
                &registry,
                "gpt-4o-mini",
                false,
                caller,
                None,
                None,
                Timestamp::now(),
            )
            .unwrap()
        };
        let resolution = resolve(Some("TW")).unwrap();
        assert_eq!(resolution.kind, ResolveKind::Wildcard);
        assert_eq!(resolution.group, "gpt-4o-mini");
        assert_eq!(ids(Some(resolution.clone())), ["tw"]);
        assert_eq!(resolution.deployments[0].params.model, "openai/gpt-4o-mini");
        assert!(resolve(Some("OTHER")).is_none());
    }

    #[test]
    fn a_deployment_named_by_id_refuses_the_endpoint_like_any_other() {
        let registry = registry(json!([
            {"model_name": "g", "litellm_params": {"model": "openai/a"}, "model_info": {
                "id": "a", "enforce_supported_endpoints": true, "supported_endpoints": ["/v1/embeddings"],
            }},
        ]));
        let caller = Caller {
            endpoint: Some("/v1/chat/completions"),
            requested: "a",
            ..Caller::default()
        };
        let refused = resolve_request(&registry, "a", false, caller, None, None, Timestamp::now());
        assert!(matches!(
            refused,
            Err(Error::EndpointNotSupported { model, .. }) if model == "openai/a"
        ));
    }

    #[rstest]
    #[case::stops_before_lf("openai/*", "openai/*", "openai/gpt-4o\nfoo", Some("openai/gpt-4o"))]
    #[case::keeps_cr_before_lf(
        "team-a/*",
        "azure/*",
        "team-a/gpt-4o\r\nX-Inject: 1",
        Some("azure/gpt-4o\r")
    )]
    #[case::cannot_cross_lf("*-mini", "openai/*", "a\nb-mini", None)]
    #[case::multi_wildcard_with_captured_asterisk(
        "p/*/s/*",
        "upstream/*/s/*",
        "p/a*b/s/c",
        Some("upstream/a*b/s/c")
    )]
    fn resolve_request_applies_python_wildcard_substitution_and_newline_rules(
        #[case] pattern: &str,
        #[case] target: &str,
        #[case] request: &str,
        #[case] expected_model: Option<&str>,
    ) {
        let registry = registry(json!([
            {"model_name": pattern, "litellm_params": {"model": target}, "model_info": {"id": "w"}},
        ]));
        let resolved = resolve_request(
            &registry,
            request,
            false,
            Caller::default(),
            None,
            None,
            Timestamp::now(),
        )
        .unwrap();
        let actual = resolved.map(|r| r.deployments[0].params.model.clone());
        assert_eq!(actual.as_deref(), expected_model);
    }

    #[fixture]
    fn colliding() -> Registry {
        let specs: Vec<DeploymentSpec> = serde_json::from_value(json!([
            {"model_name": "chain-a", "litellm_params": {"model": "openai/shared"}, "model_info": {"id": "a"}},
            {"model_name": "chain-b", "litellm_params": {"model": "openai/shared"}, "model_info": {"id": "b"}},
            {"model_name": "solo", "litellm_params": {"model": "openai/solo"}, "model_info": {"id": "s1"}},
            {"model_name": "solo", "litellm_params": {"model": "openai/solo"}, "model_info": {"id": "s2"}},
        ]))
        .unwrap();
        let aliases = BTreeMap::from([("alias-a".to_owned(), "chain-a".to_owned())]);
        Registry::build(specs, aliases, Vec::new()).unwrap()
    }

    fn resolve_checked(
        registry: &Registry,
        name: &str,
        specific_deployment: bool,
        caller: Caller<'_>,
    ) -> Result<Option<Resolution>, Error> {
        resolve_request(
            registry,
            name,
            specific_deployment,
            caller,
            None,
            None,
            Timestamp::now(),
        )
    }

    fn checking<'a>() -> Caller<'a> {
        Caller {
            refuse_cross_group_litellm_model: true,
            ..Caller::default()
        }
    }

    fn refused_as_ambiguous(resolved: &Result<Option<Resolution>, Error>, model: &str) -> bool {
        matches!(resolved, Err(Error::MultipleModelGroups { model: named }) if named == model)
    }

    #[rstest]
    #[case::raw_fallback(false)]
    #[case::specific_deployment(true)]
    fn a_litellm_model_shared_across_groups_spans_them_by_default(
        colliding: Registry,
        #[case] specific_deployment: bool,
    ) {
        let resolved = resolve_checked(
            &colliding,
            "openai/shared",
            specific_deployment,
            Caller::default(),
        );
        assert_eq!(ids(resolved.unwrap()), ["a", "b"]);
    }

    #[rstest]
    #[case::raw_fallback(false)]
    #[case::specific_deployment(true)]
    fn the_collision_check_refuses_a_litellm_model_shared_across_groups(
        colliding: Registry,
        #[case] specific_deployment: bool,
    ) {
        let resolved =
            resolve_checked(&colliding, "openai/shared", specific_deployment, checking());
        assert!(refused_as_ambiguous(&resolved, "openai/shared"));
    }

    #[rstest]
    #[case::one_group_raw_fallback("openai/solo", false, &["s1", "s2"])]
    #[case::one_group_specific_deployment("openai/solo", true, &["s1", "s2"])]
    #[case::named_group("chain-a", false, &["a"])]
    #[case::deployment_id("b", false, &["b"])]
    #[case::alias("alias-a", false, &["a"])]
    #[case::no_match("openai/none", false, &[])]
    fn the_collision_check_keeps_unambiguous_requests(
        colliding: Registry,
        #[case] name: &str,
        #[case] specific_deployment: bool,
        #[case] expected: &[&str],
    ) {
        let resolved = resolve_checked(&colliding, name, specific_deployment, checking());
        assert_eq!(ids(resolved.unwrap()), expected);
    }

    #[fixture]
    fn team_collision() -> Registry {
        registry(json!([
            {"model_name": "chain-a", "litellm_params": {"model": "openai/shared"}, "model_info": {"id": "a"}},
            {"model_name": "model_name_T2_1", "litellm_params": {"model": "openai/shared"}, "model_info": {
                "id": "t2-1", "team_id": "T2", "team_public_model_name": "chain-b",
            }},
            {"model_name": "model_name_T2_2", "litellm_params": {"model": "openai/shared"}, "model_info": {
                "id": "t2-2", "team_id": "T2", "team_public_model_name": "chain-b",
            }},
        ]))
    }

    #[rstest]
    #[case::no_team(None, Some(&["a", "t2-1", "t2-2"][..]))]
    #[case::a_team_that_owns_none_of_them(Some("T9"), Some(&["a", "t2-1", "t2-2"][..]))]
    #[case::the_team_that_may_use_both_groups(Some("T2"), None)]
    fn the_collision_check_counts_only_groups_the_callers_team_may_use(
        team_collision: Registry,
        #[case] team_id: Option<&str>,
        #[case] expected: Option<&[&str]>,
    ) {
        let caller = Caller {
            team_id,
            ..checking()
        };
        let resolved = resolve_checked(&team_collision, "openai/shared", false, caller);
        match expected {
            Some(expected) => assert_eq!(ids(resolved.unwrap()), expected),
            None => assert!(refused_as_ambiguous(&resolved, "openai/shared")),
        }
    }

    #[rstest]
    fn a_teams_internal_names_under_one_public_name_are_one_group() {
        let registry = registry(json!([
            {"model_name": "model_name_T2_1", "litellm_params": {"model": "openai/shared"}, "model_info": {
                "id": "t2-1", "team_id": "T2", "team_public_model_name": "chain-b",
            }},
            {"model_name": "model_name_T2_2", "litellm_params": {"model": "openai/shared"}, "model_info": {
                "id": "t2-2", "team_id": "T2", "team_public_model_name": "chain-b",
            }},
        ]));
        let caller = Caller {
            team_id: Some("T2"),
            ..checking()
        };
        let resolved = resolve_checked(&registry, "openai/shared", true, caller);
        assert_eq!(ids(resolved.unwrap()), ["t2-1", "t2-2"]);
    }

    #[rstest]
    #[case::any_endpoint(None, None)]
    #[case::an_endpoint_one_group_refuses(Some("/v1/chat/completions"), Some(&["a"][..]))]
    fn the_collision_check_counts_only_groups_left_after_endpoint_filtering(
        #[case] endpoint: Option<&str>,
        #[case] expected: Option<&[&str]>,
    ) {
        let registry = registry(json!([
            {"model_name": "chain-a", "litellm_params": {"model": "openai/shared"}, "model_info": {"id": "a"}},
            {"model_name": "chain-b", "litellm_params": {"model": "openai/shared"}, "model_info": {
                "id": "b", "enforce_supported_endpoints": true, "supported_endpoints": ["/v1/embeddings"],
            }},
        ]));
        let caller = Caller {
            endpoint,
            requested: "openai/shared",
            ..checking()
        };
        let resolved = resolve_checked(&registry, "openai/shared", false, caller);
        match expected {
            Some(expected) => assert_eq!(ids(resolved.unwrap()), expected),
            None => assert!(refused_as_ambiguous(&resolved, "openai/shared")),
        }
    }
}
