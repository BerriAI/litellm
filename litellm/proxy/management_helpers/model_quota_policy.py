import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import chain
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Literal, TypeAlias

from pydantic import BaseModel, ConfigDict, Field, field_validator

import litellm
from litellm.exceptions import BadRequestError
from litellm.litellm_core_utils.access_windows import (
    filter_reserved_deployments,
    is_reserved_for_other_teams_at_some_time,
    without_deployments_reserved_around_the_clock,
)
from litellm.litellm_core_utils.get_llm_provider_logic import (
    get_llm_provider,
    inferred_provider,
    is_openai_compatible_endpoint,
)
from litellm.litellm_core_utils.pattern_match_deployments import PatternMatchRouter, PatternUtils
from litellm.litellm_core_utils.routing_common_utils import (
    enforced_endpoint_paths,
    provider_for_generic_call,
    team_may_use_deployment,
    wildcard_rank,
)
from litellm.llms.azure.ptu_capacity import is_str_keyed_mapping
from litellm.llms.openai_like.json_loader import JSONProviderRegistry
from litellm.secret_managers.main import get_secret_str

if TYPE_CHECKING:
    from litellm import Router

QuotaLimit: TypeAlias = Literal["rpm", "tpm"]

ENFORCE_PROJECT_MODEL_QUOTA_SETTING: Final = "enforce_project_model_quota"

_LIMITS: Final[tuple[QuotaLimit, ...]] = ("rpm", "tpm")
_ROUTER_PATTERNS: Final = PatternMatchRouter()


def _is_known_provider(provider: str) -> bool:
    return provider in litellm.provider_list or JSONProviderRegistry.exists(provider)


class ModelQuotaPolicy(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    default: frozenset[QuotaLimit] = frozenset(_LIMITS)
    providers: Mapping[str, frozenset[QuotaLimit]] = Field(default_factory=dict)
    models: Mapping[str, frozenset[QuotaLimit]] = Field(default_factory=dict)

    @field_validator("providers")
    @classmethod
    def _known_providers(cls, providers: Mapping[str, frozenset[QuotaLimit]]) -> Mapping[str, frozenset[QuotaLimit]]:
        unknown: Final = sorted(provider for provider in providers if not _is_known_provider(provider))
        if unknown:
            raise ValueError(f"unknown provider ids {unknown}")
        return providers


REQUIRE_BOTH_LIMITS: Final = ModelQuotaPolicy()
_POLICY_KEYS: Final = frozenset(ModelQuotaPolicy.model_fields)


@dataclass(frozen=True, slots=True)
class TeamDeployment:
    provider: str | None
    called_model: str | None


@dataclass(frozen=True, slots=True)
class ModelRoute:
    providers: frozenset[str] = frozenset()
    team_deployments: frozenset[TeamDeployment] = frozenset()


RouteOf: TypeAlias = Callable[[str], ModelRoute]
NO_ROUTE: Final = ModelRoute()


def parse_model_quota_setting(setting: object) -> ModelQuotaPolicy | None:
    """Any falsy value is off and any other value requires both limits, as the boolean setting always
    behaved, so only a mapping that names a policy key is read as a per-provider and per-model policy."""
    if not setting:
        return None
    if is_str_keyed_mapping(setting) and not _POLICY_KEYS.isdisjoint(setting):
        return ModelQuotaPolicy.model_validate(setting)
    return REQUIRE_BOTH_LIMITS


def _wildcard_matches(pattern: str, model: str) -> bool:
    return re.match(_ROUTER_PATTERNS.pattern_to_regex(pattern), model) is not None


def _router_specificity(pattern: str) -> tuple[int, int]:
    return PatternUtils.calculate_pattern_specificity(_ROUTER_PATTERNS.pattern_to_regex(pattern))


def _most_specific_model_pattern(model: str, entries: Mapping[str, frozenset[QuotaLimit]]) -> str | None:
    matching: Final = tuple(pattern for pattern in entries if "*" in pattern and _wildcard_matches(pattern, model))
    return max(matching, key=_router_specificity, default=None)


def _model_entry(entries: Mapping[str, frozenset[QuotaLimit]], model: str) -> frozenset[QuotaLimit] | None:
    exact: Final = entries.get(model)
    if exact is not None:
        return exact
    pattern: Final = _most_specific_model_pattern(model, entries)
    return None if pattern is None else entries[pattern]


def _provider_limits(policy: ModelQuotaPolicy, provider: str | None) -> frozenset[QuotaLimit]:
    return policy.default if provider is None else policy.providers.get(provider, policy.default)


def _team_deployment_limits(policy: ModelQuotaPolicy, deployment: TeamDeployment) -> frozenset[QuotaLimit]:
    entry: Final = None if deployment.called_model is None else _model_entry(policy.models, deployment.called_model)
    return _provider_limits(policy, deployment.provider) if entry is None else entry


def required_limits(policy: ModelQuotaPolicy, model: str, route: ModelRoute) -> frozenset[QuotaLimit]:
    """A model entry (exact name, then the most specific `*` pattern) wins over the providers of the
    model's deployments, which win over the default. A model served by several providers needs every
    limit any of them requires. A team picks its model's public name, so a team deployment matches
    model entries by the model it calls instead, next to the proxy-wide deployments of the same route."""
    entry: Final = _model_entry(policy.models, model)
    if not route.team_deployments and (entry is not None or not route.providers):
        return policy.default if entry is None else entry
    proxy_wide: Final = (
        (_provider_limits(policy, provider) for provider in route.providers)
        if entry is None
        else ((entry,) if route.providers else ())
    )
    return frozenset[QuotaLimit]().union(
        *(_team_deployment_limits(policy, deployment) for deployment in route.team_deployments), *proxy_wide
    )


def _is_positive(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def unmet_limits(required: frozenset[QuotaLimit], values: Mapping[QuotaLimit, object]) -> tuple[QuotaLimit, ...]:
    return tuple(
        limit
        for limit in _LIMITS
        if (limit in required or values.get(limit) is not None) and not _is_positive(values.get(limit))
    )


def no_route(_model: str) -> ModelRoute:
    return NO_ROUTE


def _resolved_api_base(api_base: object) -> object:
    if isinstance(api_base, str) and api_base.startswith("os.environ/"):
        return get_secret_str(api_base)
    return api_base


def _provider_behind_api_base(litellm_params: Mapping[str, object]) -> str | None:
    model: Final = litellm_params.get("model")
    api_base: Final = _resolved_api_base(litellm_params.get("api_base"))
    if litellm_params.get("custom_llm_provider") or not isinstance(model, str) or not isinstance(api_base, str):
        return None
    if model.split("/", 1)[0] in litellm.provider_list or not is_openai_compatible_endpoint(api_base):
        return None
    try:
        _, provider, _, _ = get_llm_provider(model=model, api_base=api_base)
    except BadRequestError:
        return None
    return provider


def deployment_provider(litellm_params: object) -> str | None:
    if not is_str_keyed_mapping(litellm_params):
        return None
    return _provider_behind_api_base(litellm_params) or provider_for_generic_call(litellm_params)


def _called_model(litellm_params: Mapping[str, object]) -> str | None:
    model: Final = litellm_params.get("model")
    if not isinstance(model, str):
        return None
    prefix, _, rest = model.partition("/")
    return rest if rest and _is_known_provider(prefix) else model


def team_deployment(litellm_params: object) -> TeamDeployment:
    if not is_str_keyed_mapping(litellm_params):
        return TeamDeployment(provider=None, called_model=None)
    return TeamDeployment(provider=deployment_provider(litellm_params), called_model=_called_model(litellm_params))


def deployment_route(litellm_params: Mapping[str, object], team_model: bool) -> ModelRoute:
    if team_model:
        return ModelRoute(team_deployments=frozenset((team_deployment(litellm_params),)))
    provider: Final = deployment_provider(litellm_params)
    return ModelRoute(providers=frozenset() if provider is None else frozenset((provider,)))


def _named_deployments(llm_router: "Router", model: str, team_id: str | None) -> tuple[Mapping[str, object], ...]:
    return (
        *llm_router.registry().deployments(model, source="all", team_id=team_id),
        *llm_router.registry().deployments(model, source="routing_groups"),
    )


def _routed_deployments(llm_router: "Router", model: str, team_id: str | None) -> Sequence[Mapping[str, object]]:
    """The deployments ``model`` reaches. For a team `*` route, also the proxy-wide `*` deployments whose
    ``wildcard_order`` serves the team on some endpoint or once an access window ends, and the team's own
    while a window withholds the proxy-wide ones ahead of it."""
    target: Final = llm_router.registry().resolve(model)
    named: Final = _named_deployments(llm_router, target, team_id)
    if named:
        return named
    served: Final = llm_router.registry().deployments(
        target, source="wildcard", team_id=team_id, allowed_models=(target,)
    )
    team_route: Final = tuple(deployment for deployment in served if _is_team_deployment(deployment))
    if team_id is None:
        return served
    if not team_route:
        return (*_team_route_while_reserved_for_other_teams(llm_router, target, team_id, served), *served)
    proxy_wide: Final = _proxy_wide_route_for_team(llm_router, team_id, (target,))
    listed: Final = frozenset(_deployment_id(deployment) for deployment in served)
    return (
        *served,
        *{
            _deployment_id(deployment): deployment
            for deployment in chain.from_iterable(_proxy_wide_route_by_endpoint(team_id, proxy_wide, team_route))
            if _deployment_id(deployment) not in listed
        }.values(),
    )


def _team_route_while_reserved_for_other_teams(
    llm_router: "Router", target: str, team_id: str, served: Sequence[Mapping[str, object]]
) -> Sequence[Mapping[str, object]]:
    """The team's own `*` route for ``target`` when an access window withholds a proxy-wide deployment ahead of
    it from the team for part of the day, since the team route serves while that window is active."""
    if not any(is_reserved_for_other_teams_at_some_time(deployment, team_id) for deployment in served):
        return ()
    return tuple(
        deployment
        for deployment in llm_router.registry().deployments(target, source="wildcard", team_id=team_id)
        if _is_team_deployment(deployment)
    )


def _deployment_owner(deployment: Mapping[str, object]) -> object:
    model_info: Final = deployment.get("model_info")
    return model_info.get("team_id") if is_str_keyed_mapping(model_info) else None


def _is_team_deployment(deployment: Mapping[str, object]) -> bool:
    return _deployment_owner(deployment) is not None


def router_model_routes(llm_router: "Router | None", team_id: str | None) -> RouteOf:
    if llm_router is None:
        return no_route

    def route_of(model: str) -> ModelRoute:
        deployments: Final = _routed_deployments(llm_router, model, team_id)
        shared: Final = tuple(deployment for deployment in deployments if not _is_team_deployment(deployment))
        return ModelRoute(
            providers=frozenset(
                provider
                for deployment in shared
                if (provider := deployment_provider(deployment.get("litellm_params"))) is not None
            ),
            team_deployments=frozenset(
                team_deployment(deployment.get("litellm_params"))
                for deployment in deployments
                if _is_team_deployment(deployment)
            ),
        )

    return route_of


def _deployment_id(deployment: Mapping[str, object]) -> object:
    model_info: Final = deployment.get("model_info")
    return model_info.get("id") if is_str_keyed_mapping(model_info) else None


def _routable_name(llm_router: "Router | None", model: str) -> str:
    return model if llm_router is None else llm_router.registry().resolve(model)


def _patterns_tried_before(patterns: Sequence[str], regex: str) -> Sequence[str]:
    if regex in patterns:
        return patterns[: patterns.index(regex)]
    specificity: Final = PatternUtils.calculate_pattern_specificity(regex)
    return tuple(rival for rival in patterns if PatternUtils.calculate_pattern_specificity(rival) >= specificity)


def _route_as_spelled(pattern_router: PatternMatchRouter, model: str) -> Sequence[Mapping[str, object]]:
    return pattern_router.route(model) or ()  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # route is annotated with bare dicts


@dataclass(frozen=True, slots=True)
class TeamRouteWrite:
    """What a team model write does to its route: the deployment it replaces or removes, and the ``model_info``
    the written deployment is stored with, ``None`` when the write only removes one."""

    replaced_id: str | None
    model_info: Mapping[str, object] | None


_NO_WRITE: Final = TeamRouteWrite(replaced_id=None, model_info=None)


def _team_route_after(
    llm_router: "Router", team_id: str, pattern: str, write: TeamRouteWrite
) -> Sequence[Mapping[str, object]]:
    written: Final = () if write.model_info is None else ({"model_info": write.model_info},)
    kept: Final = tuple(
        deployment
        for deployment in llm_router.registry().deployments(pattern, source="all", team_id=team_id)
        if _is_team_deployment(deployment) and _deployment_id(deployment) != write.replaced_id
    )
    return (*kept, *written)


def _team_patterns(llm_router: "Router", team_id: str) -> Sequence[str]:
    team_router: Final = llm_router.registry().patterns(team=True).get(team_id)
    return () if team_router is None else tuple(team_router.patterns)


def _proxy_wide_route_for_team(
    llm_router: "Router", team_id: str, requests: Sequence[str]
) -> Sequence[Mapping[str, object]]:
    """The proxy-wide `*` route for the first of ``requests`` a pattern matches, less what the team may not use."""
    proxy_wide: Final = llm_router.registry().patterns()
    routed: Final = next((route for request in requests if (route := _route_as_spelled(proxy_wide, request))), ())
    usable: Final = tuple(
        deployment for deployment in routed if team_may_use_deployment(_deployment_owner(deployment), team_id)
    )
    return without_deployments_reserved_around_the_clock(usable, team_id, datetime.now(timezone.utc))


_Route: TypeAlias = Sequence[Mapping[str, object]]
_UNLISTED_ENDPOINT: Final = ""


def _serving_endpoint(route: _Route, endpoint: str) -> _Route:
    return tuple(
        deployment
        for deployment in route
        if (enforced := enforced_endpoint_paths(deployment.get("model_info"))) is None or endpoint in enforced
    )


def _proxy_wide_route_by_endpoint(team_id: str, proxy_wide: _Route, team_route: _Route) -> Sequence[_Route]:
    """For each endpoint either route is held to, and one for every other endpoint, the proxy-wide deployments
    serving the team's requests on it, none where the team route keeps them."""
    open_to_team: Final = filter_reserved_deployments(team_route, team_id, datetime.now(timezone.utc)).deployments
    endpoints: Final = frozenset((_UNLISTED_ENDPOINT,)).union(
        *(enforced_endpoint_paths(deployment.get("model_info")) or () for deployment in (*proxy_wide, *open_to_team))
    )

    def serving(endpoint: str) -> _Route:
        shared: Final = _serving_endpoint(proxy_wide, endpoint)
        return shared if wildcard_rank(shared) < wildcard_rank(_serving_endpoint(open_to_team, endpoint)) else ()

    return tuple(serving(endpoint) for endpoint in sorted(endpoints))


def _proxy_wide_route_outranks(team_id: str, proxy_wide: _Route, team_route: _Route) -> bool:
    return all(_proxy_wide_route_by_endpoint(team_id, proxy_wide, team_route))


@dataclass(frozen=True, slots=True)
class _TeamPatternRequest:
    """How a team `*` pattern is asked for a model: the spelling the pattern matches, and the spellings the
    proxy-wide patterns are tried with."""

    request: str
    proxy_wide_requests: Sequence[str]


def _has_wildcard_order(route: Sequence[Mapping[str, object]]) -> bool:
    return not wildcard_rank(route)[0]


def _team_pattern_request(
    llm_router: "Router", team_id: str, pattern: str, model: str, write: TeamRouteWrite
) -> _TeamPatternRequest | None:
    """``model`` as spelled where the pattern matches it. Where a ``wildcard_order`` on the team route, the write, or
    the proxy-wide route decides between the scopes, also ``model`` under its provider when the team has no `*`
    route for the spelling, as the router resolves it."""
    regex: Final = _ROUTER_PATTERNS.pattern_to_regex(pattern)
    if re.match(regex, model) is not None:
        return _TeamPatternRequest(model, (model,))
    provider: Final = inferred_provider(model)
    requests: Final = (model, f"{provider}/{model}")
    team_router: Final = llm_router.registry().patterns(team=True).get(team_id)
    if provider is None or re.match(regex, requests[1]) is None:
        return None
    if team_router is not None and _route_as_spelled(team_router, model):
        return None
    ordered: Final = (
        _has_wildcard_order(_team_route_after(llm_router, team_id, pattern, write))
        or _has_wildcard_order(_team_route_after(llm_router, team_id, pattern, _NO_WRITE))
        or _has_wildcard_order(_proxy_wide_route_for_team(llm_router, team_id, requests))
    )
    return _TeamPatternRequest(requests[1], requests) if ordered else None


def _proxy_wide_pattern_serves_instead(
    llm_router: "Router", team_id: str, pattern: str, asked: _TeamPatternRequest, write: TeamRouteWrite
) -> bool:
    team_route: Final = _team_route_after(llm_router, team_id, pattern, write)
    return not team_route or _proxy_wide_route_outranks(
        team_id, _proxy_wide_route_for_team(llm_router, team_id, asked.proxy_wide_requests), team_route
    )


def _team_pattern_serves(llm_router: "Router", team_id: str, pattern: str, model: str, write: TeamRouteWrite) -> bool:
    asked: Final = _team_pattern_request(llm_router, team_id, pattern, model, write)
    if asked is None or _named_deployments(llm_router, model, team_id):
        return False
    if _proxy_wide_pattern_serves_instead(llm_router, team_id, pattern, asked, write):
        return False
    tried_before: Final = _patterns_tried_before(
        _team_patterns(llm_router, team_id), _ROUTER_PATTERNS.pattern_to_regex(pattern)
    )
    return not any(re.match(rival, asked.request) is not None for rival in tried_before)


def team_write_serves(
    llm_router: "Router | None", team_id: str, public_name: str, model: str, write: TeamRouteWrite
) -> bool:
    """Whether a request from the team for ``model`` reaches the team route named ``public_name`` before or once
    ``write`` applies: the name itself or an alias of it, or, for a `*` name, a model no named deployment shadows,
    no team pattern the router tries first takes, and no proxy-wide pattern outranks by ``wildcard_order``. A model
    the team route serves only before the write counts, as the write hands it to another route."""
    target: Final = _routable_name(llm_router, model)
    if "*" not in public_name or llm_router is None:
        return target == public_name
    return _team_pattern_serves(llm_router, team_id, public_name, target, write) or _team_pattern_serves(
        llm_router, team_id, public_name, target, _NO_WRITE
    )


def _served_params(litellm_params: object, public_name: str, model: str) -> object:
    if "*" not in public_name:
        return litellm_params
    return _served_under(litellm_params, _ROUTER_PATTERNS.pattern_to_regex(public_name), model)


def _served_under(litellm_params: object, regex: str, model: str) -> object:
    if not is_str_keyed_mapping(litellm_params):
        return litellm_params
    matched: Final = re.match(regex, model)
    called: Final = litellm_params.get("model")
    if matched is None or not isinstance(called, str):
        return litellm_params
    return MappingProxyType(
        {
            **litellm_params,
            "model": PatternMatchRouter.set_deployment_model_name(
                matched_pattern=matched, litellm_deployment_litellm_model=called
            ),
        }
    )


def _team_wildcard_route_after(
    llm_router: "Router", team_id: str, pattern: str, model: str, write: TeamRouteWrite, team_params: Sequence[object]
) -> ModelRoute:
    """What serves ``model`` once ``write`` leaves ``team_params`` on the team's `*` route: the proxy-wide
    deployments open to the team where their ``wildcard_order`` is ahead of the team's, the team route otherwise."""
    asked: Final = _team_pattern_request(llm_router, team_id, pattern, model, write)
    proxy_wide: Final = (
        () if asked is None else _proxy_wide_route_for_team(llm_router, team_id, asked.proxy_wide_requests)
    )
    by_endpoint: Final = _proxy_wide_route_by_endpoint(
        team_id, proxy_wide, _team_route_after(llm_router, team_id, pattern, write)
    )
    request: Final = model if asked is None else asked.request
    return ModelRoute(
        providers=frozenset(
            provider
            for deployment in chain.from_iterable(by_endpoint)
            if (provider := deployment_provider(deployment.get("litellm_params"))) is not None
        ),
        team_deployments=frozenset()
        if all(by_endpoint)
        else frozenset(
            team_deployment(_served_params(litellm_params, pattern, request)) for litellm_params in team_params
        ),
    )


def team_route_after_write(
    llm_router: "Router | None",
    team_id: str,
    public_name: str,
    replaced_id: str | None,
    written_params: Mapping[str, object] | None,
    model: str,
    write: TeamRouteWrite | None = None,
) -> ModelRoute | None:
    """The route ``model`` has for the team once the write applies. With ``write``, a `*` team route a proxy-wide
    pattern outranks after the write gives way to the proxy-wide deployments open to the team. A write removing
    the last member reads the proxy-wide route as a caller with no team does."""
    deployments: Final = (
        () if llm_router is None else llm_router.registry().deployments(public_name, source="all", team_id=team_id)
    )
    kept: Final = tuple(
        deployment.get("litellm_params")
        for deployment in deployments
        if _is_team_deployment(deployment) and _deployment_id(deployment) != replaced_id
    )
    team_params: Final = kept if written_params is None else (*kept, written_params)
    target: Final = _routable_name(llm_router, model)
    ranked_write: Final = write if "*" in public_name else None
    if team_params and llm_router is not None and ranked_write is not None:
        return _team_wildcard_route_after(llm_router, team_id, public_name, target, ranked_write, team_params)
    if team_params:
        return ModelRoute(
            team_deployments=frozenset(
                team_deployment(_served_params(litellm_params, public_name, target)) for litellm_params in team_params
            )
        )
    if llm_router is None or not _routed_deployments(llm_router, model, None):
        return None
    return router_model_routes(llm_router, None)(model)


def limits_added_by_team_write(
    policy: ModelQuotaPolicy,
    llm_router: "Router | None",
    team_id: str,
    public_name: str,
    replaced_id: str | None,
    written_params: Mapping[str, object] | None,
    model: str,
    write: TeamRouteWrite | None = None,
) -> frozenset[QuotaLimit]:
    after: Final = team_route_after_write(llm_router, team_id, public_name, replaced_id, written_params, model, write)
    if after is None:
        return frozenset()
    now: Final = router_model_routes(llm_router, team_id)(model)
    return required_limits(policy, model, after) - required_limits(policy, model, now)


def exempts_any_route(policy: ModelQuotaPolicy) -> bool:
    return any(
        limits != REQUIRE_BOTH_LIMITS.default
        for limits in (policy.default, *policy.providers.values(), *policy.models.values())
    )
