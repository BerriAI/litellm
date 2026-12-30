import asyncio
import itertools
import json
import re
import time
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import datetime, timezone
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Final,
    Protocol,
    TypeAlias,
    cast,  # noqa: TID251  # untyped callback payload requires explicit narrowing
)

import litellm
from litellm._internal_context import with_service_target
from litellm._logging import verbose_proxy_logger
from litellm.caching.caching import DualCache
from litellm.cost.realtime.calculator import live_delegated_model_costs
from litellm.integrations.custom_logger import Span
from litellm.litellm_core_utils.aws_partition import contains_bedrock_arn
from litellm.litellm_core_utils.batch_utils import (
    ChargeOnceJob,
    defers_batch_cost,
    job_charged_once_marker_key,
    job_to_charge_once,
)
from litellm.litellm_core_utils.core_helpers import as_str_mapping, reconstruct_model_name, require_attributes
from litellm.litellm_core_utils.duration_parser import duration_in_seconds
from litellm.litellm_core_utils.hidden_params import HIDDEN_PARAMS_ATTR
from litellm.litellm_core_utils.litellm_logging import StandardLoggingPayloadSetup
from litellm.litellm_core_utils.routing_common_utils import resolve_model_group_alias
from litellm.llms.bedrock.common_utils import (
    extract_model_name_from_bedrock_arn,
    get_bedrock_base_model,
    get_bedrock_cross_region_inference_regions,
    split_bedrock_region_path,
    strip_bedrock_throughput_suffix,
)
from litellm.llms.fireworks_ai.common_utils import get_fireworks_served_model
from litellm.proxy._types import Litellm_EntityType, UserAPIKeyAuth
from litellm.proxy.common_utils.latest_alias_model_group import latest_alias_counted_models
from litellm.proxy.hooks.model_budget_shared_windows import (
    PROXY_SHARED_WINDOWS,
    LocalTTLCache,
    SharedWindow,
    SharedWindows,
)
from litellm.router_strategy.budget_limiter import (
    RouterBudgetLimiting,
    budget_window_seconds,
    cost_left_after_failed_attempts,
)
from litellm.types.llms.openai import AllMessageValues
from litellm.types.utils import BudgetConfig, LiteLLMRealtimeStreamLoggingObject, LlmProviders, StandardLoggingPayload

if TYPE_CHECKING:
    from litellm.router import Router

VIRTUAL_KEY_SPEND_CACHE_KEY_PREFIX: Final = "virtual_key_spend"
END_USER_SPEND_CACHE_KEY_PREFIX: Final = "end_user_model_spend"
USER_SPEND_CACHE_KEY_PREFIX: Final = "user_model_spend"
TEAM_SPEND_CACHE_KEY_PREFIX: Final = "team_model_spend"
TEAM_MEMBER_SPEND_CACHE_KEY_PREFIX: Final = "team_member_model_spend"
ORGANIZATION_SPEND_CACHE_KEY_PREFIX: Final = "organization_model_spend"
PROJECT_SPEND_CACHE_KEY_PREFIX: Final = "project_model_spend"
TAG_SPEND_CACHE_KEY_PREFIX: Final = "tag_model_spend"

_SPEND_CACHE_KEY_PREFIXES: Final = MappingProxyType(
    {
        Litellm_EntityType.KEY: VIRTUAL_KEY_SPEND_CACHE_KEY_PREFIX,
        Litellm_EntityType.USER: USER_SPEND_CACHE_KEY_PREFIX,
        Litellm_EntityType.END_USER: END_USER_SPEND_CACHE_KEY_PREFIX,
        Litellm_EntityType.TEAM: TEAM_SPEND_CACHE_KEY_PREFIX,
        Litellm_EntityType.TEAM_MEMBER: TEAM_MEMBER_SPEND_CACHE_KEY_PREFIX,
        Litellm_EntityType.ORGANIZATION: ORGANIZATION_SPEND_CACHE_KEY_PREFIX,
        Litellm_EntityType.PROJECT: PROJECT_SPEND_CACHE_KEY_PREFIX,
        Litellm_EntityType.TAG: TAG_SPEND_CACHE_KEY_PREFIX,
    }
)

_ID_KEYED_MODEL_BUDGET_METADATA: Final = (
    (Litellm_EntityType.ORGANIZATION, "user_api_key_organization_model_max_budgets"),
    (Litellm_EntityType.PROJECT, "user_api_key_project_model_max_budgets"),
    (Litellm_EntityType.TAG, "user_api_key_tag_model_max_budgets"),
)

_LEGACY_REQUEST_MODEL_SCOPES: Final = frozenset({Litellm_EntityType.KEY, Litellm_EntityType.END_USER})

_PER_REPLICA_SCOPES: Final = frozenset({Litellm_EntityType.END_USER})

_PROCESS_STARTED_AT: Final = time.monotonic()

_LATEST_RESET_AT: Final = datetime(9999, 12, 31, tzinfo=timezone.utc).timestamp()

_GLOB_WILDCARD: Final = "*"

ModelAccessGroups: TypeAlias = Callable[[str, str | None], Collection[str]]
CountedModels: TypeAlias = Callable[[str, str | None], tuple[str, ...]]

_PROVIDER_PREFIXES: Final = tuple(f"{provider.value}/" for provider in LlmProviders)

_BUDGET_START_TIME_KEY_PREFIXES: Final = MappingProxyType(
    {
        Litellm_EntityType.KEY: "virtual_key_budget_start_time",
        Litellm_EntityType.USER: "user_model_budget_start_time",
        Litellm_EntityType.END_USER: "end_user_budget_start_time",
        Litellm_EntityType.TEAM: "team_model_budget_start_time",
        Litellm_EntityType.TEAM_MEMBER: "team_member_model_budget_start_time",
        Litellm_EntityType.ORGANIZATION: "organization_model_budget_start_time",
        Litellm_EntityType.PROJECT: "project_model_budget_start_time",
        Litellm_EntityType.TAG: "tag_model_budget_start_time",
    }
)


@dataclass(frozen=True, slots=True)
class ResolvedModelBudget:
    """The `model_max_budget` entry a request resolved to.

    ``budget_model`` is the key as the operator configured it, not the model
    name on the request. Every counter is keyed on it so enforcement, the
    post-call increment and the `/key/info` + `/user/info` usage reads cannot
    disagree about which counter a request belongs to.
    """

    budget_model: str
    budget_config: BudgetConfig


@dataclass(frozen=True, slots=True)
class RoutedModels:
    served_names: frozenset[str]
    group_members: Mapping[str, frozenset[str]]

    def members(self, access_group: str) -> frozenset[str]:
        return self.group_members.get(access_group, frozenset())


def team_member_budget_entity_id(user_id: str, team_id: str) -> str:
    return f"{len(user_id)}:{user_id}:{team_id}"


def model_budget_spend_cache_key(
    entity_type: Litellm_EntityType,
    entity_id: str | None,
    budget_model: str,
    budget_duration: str | None,
) -> str:
    """Sole owner of the per-model spend counter key, shared by its writer and all of its readers."""
    return f"{_SPEND_CACHE_KEY_PREFIXES[entity_type]}:{entity_id}:{budget_model}:{budget_duration}"


def _legacy_request_model_spend_cache_key(
    entity_type: Litellm_EntityType,
    entity_id: str | None,
    model: str,
    resolved: ResolvedModelBudget,
) -> str | None:
    """The counter this request was billed to before the budget model owned the key, or None.

    Upgrading proxies carry live counters keyed on the model as REQUESTED
    (`openai/gpt-4`) rather than as configured (`gpt-4`), and those were the
    counters the previous version enforced on. Nothing writes that spelling once
    this version is running, so the pre-upgrade and post-upgrade counters hold
    disjoint halves of one window and adding them is the window's real spend.

    Only the key and end-user scopes ever had one. The user scope is introduced
    by this change, so it has no counter to carry.

    The carry stops one budget window after start-up, because a legacy counter
    belongs to a window that was already open when this process replaced the one
    writing it. Past that point the lookup could only ever miss.
    """
    budget_duration: Final = resolved.budget_config.budget_duration
    if entity_type not in _LEGACY_REQUEST_MODEL_SCOPES or budget_duration is None:
        return None
    if time.monotonic() - _PROCESS_STARTED_AT >= duration_in_seconds(budget_duration):
        return None
    return model_budget_spend_cache_key(
        entity_type=entity_type,
        entity_id=entity_id,
        budget_model=model,
        budget_duration=budget_duration,
    )


def model_budget_start_time_cache_key(
    entity_type: Litellm_EntityType,
    entity_id: str | None,
    budget_model: str,
    budget_duration: str | None,
) -> str:
    """Window start for one (entity, budget model) pair.

    Scoped per budget model because an entity may budget two models over
    different periods, and a shared start time lets the shorter period restart
    the longer one's window.
    """
    return f"{_BUDGET_START_TIME_KEY_PREFIXES[entity_type]}:{entity_id}:{budget_model}:{budget_duration}"


def model_access_groups_of(router: "Router", model: str, team_id: str | None = None) -> frozenset[str]:
    """Access groups serving `model`, or the team's own model of that name, leaving out any named after a model the
    router serves.

    An entry with that name already budgets that model, so reading it as the group too would quietly widen it.
    """
    return frozenset(
        group
        for group in router.registry().access_groups(model_name=model, team_id=team_id)
        if group not in router.registry().names(kind="group_set")
    )


def routed_models_of(router: "Router", team_id: str | None = None) -> RoutedModels:
    serves_every_name: Final = (
        router.settings().default_deployment is not None
        or router.settings().router_general_settings.pass_through_all_models
    )
    model_groups: Final = frozenset(router.registry().names(kind="group_set")) | (
        frozenset({_GLOB_WILDCARD}) if serves_every_name else frozenset()
    )
    team_members: Final = _team_public_names_by_group(router=router, team_id=team_id)
    return RoutedModels(
        served_names=model_groups | frozenset(router.registry().aliases()),
        group_members=MappingProxyType(
            {
                group: frozenset(members) | team_members.get(group, frozenset())
                for group, members in router.registry().access_groups().items()
                if group not in model_groups
            }
        ),
    )


def _team_public_names_by_group(router: "Router", team_id: str | None) -> Mapping[str, frozenset[str]]:
    if team_id is None:
        return MappingProxyType({})
    groups_by_name: Final = MappingProxyType(
        {
            name: model_access_groups_of(router=router, model=name, team_id=team_id)
            for name in router.registry().names(kind="team_public", team_id=team_id)
        }
    )
    return MappingProxyType(
        {
            group: frozenset(name for name, groups in groups_by_name.items() if group in groups)
            for group in frozenset[str]().union(*groups_by_name.values())
        }
    )


def proxy_model_access_groups(model: str, team_id: str | None = None) -> frozenset[str]:
    router: Final = _proxy_router()
    return frozenset() if router is None else model_access_groups_of(router=router, model=model, team_id=team_id)


def proxy_routed_models(team_id: str | None = None) -> RoutedModels:
    router: Final = _proxy_router()
    if router is None:
        return RoutedModels(served_names=frozenset(), group_members=MappingProxyType({}))
    return routed_models_of(router=router, team_id=team_id)


def proxy_latest_alias_counted_models(model: str, team_id: str | None = None) -> tuple[str, ...]:
    return latest_alias_counted_models(model, _proxy_router(), team_id)


def _proxy_router() -> "Router | None":
    try:
        from litellm.proxy.proxy_server import llm_router
    except ImportError:
        return None
    return llm_router


def resolve_model_budget(
    model: str,
    model_max_budget: Mapping[str, object],
    model_access_groups: ModelAccessGroups = proxy_model_access_groups,
    team_id: str | None = None,
) -> ResolvedModelBudget | None:
    """Find the `model_max_budget` entry that governs `model`, or None.

    An entry named after the model wins, then one named after a model access
    group serving it, then the most specific glob (`claude-opus*`). Every model
    an access group or glob entry covers draws from that entry's one counter.
    """
    resolved: Final = (
        _usable_entry(entry=entry, raw_budget_config=model_max_budget[entry])
        for entry in _governing_entry_names(
            model=model, model_max_budget=model_max_budget, model_access_groups=model_access_groups, team_id=team_id
        )
    )
    return next((entry for entry in resolved if entry is not None), None)


def _governing_entry_names(
    model: str,
    model_max_budget: Mapping[str, object],
    model_access_groups: ModelAccessGroups,
    team_id: str | None,
) -> Iterator[str]:
    candidates: Final = _budget_model_candidates(model)
    yield from (candidate for candidate in candidates if candidate in model_max_budget)
    group_entries: Final = tuple(
        sorted(entry for entry in model_max_budget if _GLOB_WILDCARD not in entry and entry not in candidates)
    )
    if group_entries:
        groups: Final = model_access_groups(model, team_id)
        yield from (entry for entry in group_entries if entry in groups)
    yield from sorted(
        (entry for entry in model_max_budget if _GLOB_WILDCARD in entry and _glob_matches(entry, candidates)),
        key=_glob_precedence,
        reverse=True,
    )


def _glob_matches(pattern: str, names: Iterable[str]) -> bool:
    return any(_glob_matches_name(pattern=pattern, name=name) for name in names)


def _glob_matches_name(pattern: str, name: str) -> bool:
    """Whole-name match where `*` is the only wildcard, in linear time whatever the pattern holds.

    Taking each literal piece between two wildcards at its first occurrence is
    always safe, since a later occurrence only leaves less room for the rest, so
    the match never needs to backtrack the way a `.*` regex does.
    """
    first_wildcard: Final = pattern.find(_GLOB_WILDCARD)
    if first_wildcard < 0:
        return pattern == name
    if len(pattern) - pattern.count(_GLOB_WILDCARD) > len(name):
        return False
    last_wildcard: Final = pattern.rfind(_GLOB_WILDCARD)
    head: Final = pattern[:first_wildcard]
    tail: Final = pattern[last_wildcard + 1 :]
    middle_end: Final = len(name) - len(tail)
    if middle_end < len(head) or not name.startswith(head) or not name.endswith(tail):
        return False
    middle: Final = pattern[first_wildcard + 1 : last_wildcard].split(_GLOB_WILDCARD)
    return all(map(_found, itertools.accumulate(middle, _after_piece(name=name, end=middle_end), initial=len(head))))


def _after_piece(name: str, end: int) -> Callable[[int, str], int]:
    def step(position: int, piece: str) -> int:
        found: Final = name.find(piece, position, end) if position >= 0 else -1
        return found + len(piece) if found >= 0 else -1

    return step


def _glob_precedence(pattern: str) -> tuple[int, int, str]:
    """More literal characters first, then fewer wildcards, so padding a pattern with `*` never makes it win."""
    wildcards: Final = pattern.count(_GLOB_WILDCARD)
    return len(pattern) - wildcards, -wildcards, pattern


@dataclass(frozen=True, slots=True)
class _RequestForm:
    """Request names that an entry governs.

    Every such name matches all of ``name_globs`` and also resolves through
    ``candidate_globs``. Its last ``/`` segment is among them unless
    ``last_segment_open``.
    """

    name_globs: tuple[str, ...]
    candidate_globs: tuple[str, ...] = ()
    last_segment_open: bool = False


@dataclass(frozen=True, slots=True)
class _SuffixShape:
    """A context window or throughput suffix of any value, the way request-time stripping removes it."""

    opening: str
    closing: str
    value: re.Pattern[str]


_CONTEXT_WINDOW_SUFFIX: Final = _SuffixShape(opening="[", closing="]", value=re.compile(r"\w*"))
_THROUGHPUT_SUFFIX: Final = _SuffixShape(opening=":", closing="k", value=re.compile(r"\d*"))


@dataclass(frozen=True, slots=True)
class _BedrockRequests:
    """Wildcard-routed request names ``<profile_id><suffix>`` that resolve to ``candidates``.

    The suffix is any value of one of ``suffixes``, or nothing for ``None``. When ``prefixed``, anything ending in
    ``/`` comes before the profile id (a routing prefix, region path or ARN). When ``governing_pattern`` is set, only
    the names it matches whole or by their last ``/`` segment count.
    """

    route: str
    prefixed: bool
    profile_id: str
    suffixes: tuple[_SuffixShape | None, ...]
    candidates: tuple[str, ...]
    governing_pattern: str | None = None


_NameAndSegmentGlobs: TypeAlias = tuple[tuple[str, ...], tuple[str, ...]]


def entries_outranked_by(entry: str, model_max_budget: Collection[str], routed_models: RoutedModels) -> Iterator[str]:
    """Entries that `entry` can take precedence over for some model a request can name.

    A model or group entry is resolved before any pattern, and a pattern before
    every less specific one, so `entry` outranks a pattern that some request it
    governs also resolves to. A group entry with a wildcard route among its
    members outranks every pattern.
    """
    patterns: Final = tuple(other for other in model_max_budget if _GLOB_WILDCARD in other)
    if _GLOB_WILDCARD in entry:
        entry_precedence: Final = _glob_precedence(entry)
        pattern_forms: Final = tuple(_pattern_request_forms(pattern=entry, routed_models=routed_models))
        yield from (
            other
            for other in patterns
            if _glob_precedence(other) < entry_precedence and _resolves_any(pattern=other, forms=pattern_forms)
        )
        return
    entry_members: Final = routed_models.members(entry)
    covers_wildcard_route: Final = any(_GLOB_WILDCARD in member for member in entry_members)
    entry_forms: Final = tuple(
        _entry_request_forms(entry=entry, entry_members=entry_members, routed_models=routed_models)
    )
    yield from (other for other in patterns if covers_wildcard_route or _resolves_any(pattern=other, forms=entry_forms))
    yield from (
        other
        for other in model_max_budget
        if _GLOB_WILDCARD not in other
        and _ranks_ahead_of_group(
            entry=entry, entry_members=entry_members, group=other, group_members=routed_models.members(other)
        )
    )


def model_entries_displaced_by(
    entry: str, model_max_budget: Mapping[str, object], routed_models: RoutedModels
) -> Iterator[str]:
    """Model entries that some request governed by a new `entry` was drawing from, since `entry` is resolved first."""
    if _GLOB_WILDCARD in entry:
        return
    forms: Final = _entry_request_forms(
        entry=entry, entry_members=routed_models.members(entry), routed_models=routed_models
    )
    displaced: Final = (
        _entry_displaced_from(entry=entry, candidates=_candidates_of(form), model_max_budget=model_max_budget)
        for form in forms
    )
    yield from dict.fromkeys(name for name in displaced if name is not None)


def _entry_displaced_from(entry: str, candidates: Sequence[str], model_max_budget: Mapping[str, object]) -> str | None:
    resolvable: Final = tuple(
        name
        for name in dict.fromkeys(candidates)
        if name == entry or (name in model_max_budget and is_enforced_budget_entry(model_max_budget[name]))
    )
    return resolvable[1] if len(resolvable) > 1 and resolvable[0] == entry else None


def _candidates_of(form: _RequestForm | _BedrockRequests) -> tuple[str, ...]:
    match form:
        case _BedrockRequests():
            return form.candidates
        case _RequestForm():
            return form.candidate_globs


def _resolves_any(pattern: str, forms: Iterable[_RequestForm | _BedrockRequests]) -> bool:
    return any(_resolves(pattern=pattern, form=form) for form in forms)


def _resolves(pattern: str, form: _RequestForm | _BedrockRequests) -> bool:
    match form:
        case _BedrockRequests():
            return _bedrock_requests_resolve(pattern=pattern, requests=form)
        case _RequestForm():
            return (
                _globs_share_a_name(pattern, *form.name_globs)
                or any(_globs_share_a_name(pattern, candidate) for candidate in form.candidate_globs)
                or (
                    form.last_segment_open
                    and "/" not in pattern
                    and _globs_share_a_name(f"*/{pattern}", *form.name_globs)
                )
            )


def _globs_share_a_name(*globs: str) -> bool:
    """Whether one name matches every glob.

    Globs that each hold a `*` share a name exactly when their literal heads
    are prefixes of one another and so are their literal tails: the longest
    head, every middle piece and the longest tail, in that order, matches all
    of them.
    """
    literal: Final = next((glob for glob in globs if _GLOB_WILDCARD not in glob), None)
    if literal is not None:
        return all(_glob_matches_name(pattern=glob, name=literal) for glob in globs)
    heads: Final = sorted((glob.partition(_GLOB_WILDCARD)[0] for glob in globs), key=len)
    tails: Final = sorted((glob.rpartition(_GLOB_WILDCARD)[2] for glob in globs), key=len)
    return all(longer.startswith(shorter) for shorter, longer in itertools.pairwise(heads)) and all(
        longer.endswith(shorter) for shorter, longer in itertools.pairwise(tails)
    )


def _served_form(name: str) -> _RequestForm:
    return _RequestForm(name_globs=(name,), candidate_globs=_budget_model_candidates(name))


def _wildcard_routes(routed_models: RoutedModels) -> tuple[str, ...]:
    return tuple(sorted(name for name in routed_models.served_names if _GLOB_WILDCARD in name))


def _entry_request_forms(
    entry: str, entry_members: frozenset[str], routed_models: RoutedModels
) -> Iterator[_RequestForm | _BedrockRequests]:
    yield from (
        _served_form(name)
        for name in _names_governed_by(entry=entry, entry_members=entry_members, routed_models=routed_models)
    )
    routes: Final = _wildcard_routes(routed_models)
    yield from (
        _RequestForm(name_globs=(route, f"*/{entry}"), candidate_globs=_budget_model_candidates(entry))
        for route in routes
    )
    yield from _bedrock_requests_naming(entry=entry, routes=routes)


def _bedrock_requests_naming(entry: str, routes: Sequence[str]) -> Iterator[_BedrockRequests]:
    entry_bedrock_names: Final = _bedrock_candidates(entry)
    requests: Final = _bedrock_requests(
        bedrock_models=tuple(
            model for model in _bedrock_base_models() if entry in _bedrock_names(model) or model in entry_bedrock_names
        ),
        routes=routes,
    )
    yield from (
        named
        for named in requests
        if entry in named.candidates and _bedrock_name_exists(requests=named, on_name=(), on_segment=())
    )


def _pattern_request_forms(pattern: str, routed_models: RoutedModels) -> Iterator[_RequestForm | _BedrockRequests]:
    yield _RequestForm(name_globs=(pattern,))
    yield from (
        _served_form(name)
        for name in routed_models.served_names
        if _GLOB_WILDCARD not in name and _glob_matches(pattern, _budget_model_candidates(name))
    )
    routes: Final = _wildcard_routes(routed_models)
    yield from (_RequestForm(name_globs=(route, pattern), last_segment_open=True) for route in routes)
    if "/" not in pattern:
        yield from (_RequestForm(name_globs=(route, f"*/{pattern}"), candidate_globs=(pattern,)) for route in routes)
    yield from (
        governed
        for requests in _bedrock_requests(bedrock_models=_bedrock_base_models(), routes=routes)
        if (governed := _governed_by(pattern=pattern, requests=requests)) is not None
    )


def _governed_by(pattern: str, requests: _BedrockRequests) -> _BedrockRequests | None:
    """`requests` narrowed to the names `pattern` resolves, or None when it resolves none of them."""
    if _glob_matches(pattern, requests.candidates):
        return requests if _bedrock_name_exists(requests=requests, on_name=(), on_segment=()) else None
    resolved: Final = any(
        _bedrock_name_exists(requests=requests, on_name=on_name, on_segment=on_segment)
        for on_name, on_segment in _name_constraints(glob=pattern, requests=requests)
    )
    return replace(requests, governing_pattern=pattern) if resolved else None


def _bedrock_requests_resolve(pattern: str, requests: _BedrockRequests) -> bool:
    governing: Final = (
        (((), ()),)
        if requests.governing_pattern is None
        else _ways_to_resolve(glob=requests.governing_pattern, requests=requests)
    )
    return any(
        _bedrock_name_exists(requests=requests, on_name=(*name_a, *name_b), on_segment=(*segment_a, *segment_b))
        for (name_a, segment_a), (name_b, segment_b) in itertools.product(
            _ways_to_resolve(glob=pattern, requests=requests), governing
        )
    )


def _ways_to_resolve(glob: str, requests: _BedrockRequests) -> tuple[_NameAndSegmentGlobs, ...]:
    """No constraint when `glob` matches a candidate, else `_name_constraints`."""
    if _glob_matches(glob, requests.candidates):
        return (((), ()),)
    return _name_constraints(glob=glob, requests=requests)


def _name_constraints(glob: str, requests: _BedrockRequests) -> tuple[_NameAndSegmentGlobs, ...]:
    """What a name must let `glob` match: the whole name, or its last ``/`` segment where that can tell them apart."""
    if not _ends_fit(glob=glob, requests=requests):
        return ()
    by_name: Final = ((glob,), ())
    if requests.prefixed and "/" not in glob and not glob.startswith(_GLOB_WILDCARD):
        return (by_name, ((), (glob,)))
    return (by_name,)


def _ends_fit(glob: str, requests: _BedrockRequests) -> bool:
    """A quick bound before the exact check: every name ends in the profile id and its suffix and starts like the
    route, and the last segment is the profile id and its suffix, so `glob`'s text before its first ``*`` and after
    its last has to agree with those ends."""
    head, _, rest = glob.partition(_GLOB_WILDCARD)
    tail: Final = rest.rpartition(_GLOB_WILDCARD)[2]
    profile_id: Final = requests.profile_id
    head_fits: Final = _share_a_start(profile_id, head) or (
        requests.prefixed and _share_a_start(requests.route.partition(_GLOB_WILDCARD)[0], head)
    )
    return head_fits and any(_tail_fits(tail=tail, requests=requests, suffix=suffix) for suffix in requests.suffixes)


def _tail_fits(tail: str, requests: _BedrockRequests, suffix: _SuffixShape | None) -> bool:
    if suffix is None:
        return requests.profile_id.endswith(tail) or (requests.prefixed and tail.endswith(requests.profile_id))
    return not tail or tail.endswith(suffix.closing)


def _share_a_start(text: str, other: str) -> bool:
    return text.startswith(other) or other.startswith(text)


def _bedrock_name_exists(requests: _BedrockRequests, on_name: Sequence[str], on_segment: Sequence[str]) -> bool:
    """Whether some name in `requests` matches its route and every glob in `on_name`, with a last segment matching
    every glob in `on_segment`.

    The text before a prefixed profile id is free, so a name glob either fixes all of it, when the profile id
    starts inside the glob's literal head, or leaves the profile id and suffix only what follows its last `*` or
    the last `/` after that.
    """
    name_globs: Final = (requests.route, *on_name)
    if not requests.prefixed:
        return _a_suffix_fits(_residuals_after(requests.profile_id, (*name_globs, *on_segment)), requests.suffixes)
    splits: Final = tuple(_split_before_segment(glob) for glob in name_globs)
    segment_residuals: Final = _residuals_after(requests.profile_id, on_segment)
    free_prefix: Final = _globs_share_a_name("*/", *(before for before, _ in splits)) and _a_suffix_fits(
        (*_residuals_after(requests.profile_id, tuple(after for _, after in splits)), *segment_residuals),
        requests.suffixes,
    )
    return free_prefix or any(
        _a_suffix_fits(
            (*_residuals_after(f"{prefix}{requests.profile_id}", name_globs), *segment_residuals), requests.suffixes
        )
        for prefix in _literal_prefixes(name_globs)
    )


def _split_before_segment(glob: str) -> tuple[str, str]:
    star: Final = glob.rfind(_GLOB_WILDCARD)
    slash: Final = glob.rfind("/", star + 1)
    if slash >= 0:
        return glob[: slash + 1], glob[slash + 1 :]
    return glob[: star + 1], glob[star:]


def _literal_prefixes(globs: Iterable[str]) -> tuple[str, ...]:
    heads: Final = (glob.partition(_GLOB_WILDCARD)[0] for glob in globs)
    return tuple(dict.fromkeys(itertools.chain.from_iterable(_prefixes_ending_in_slash(head) for head in heads)))


def _prefixes_ending_in_slash(head: str) -> Iterator[str]:
    return (head[: index + 1] for index in range(len(head) - 1) if head[index] == "/")


def _residuals_after(text: str, globs: Iterable[str]) -> tuple[tuple[str, ...], ...]:
    return tuple(_glob_residuals(glob=glob, text=text) for glob in globs)


def _glob_residuals(glob: str, text: str) -> tuple[str, ...]:
    """What `glob` still has to match once a name has started with `text`, one glob per way that start can match.

    A way that stops short of a `*` another way reaches is left out, since it matches only names the other one
    does. Each piece is taken at its first occurrence, as in `_glob_matches_name`.
    """
    head, *pieces = glob.split(_GLOB_WILDCARD)
    if not pieces or not text.startswith(head):
        return (glob[len(text) :],) if glob.startswith(text) else ()
    middles: Final = tuple(filter(None, pieces[:-1]))
    reached: Final = tuple(
        itertools.takewhile(
            _found, itertools.accumulate(middles, _after_piece(name=text, end=len(text)), initial=len(head))
        )
    )
    rest: Final = (*middles[len(reached) - 1 :], pieces[-1])
    after_star: Final = text[reached[-1] :]
    after_next: Final = _GLOB_WILDCARD.join(("", *rest[1:]))
    partial_lengths: Final = range(1, min(len(rest[0]) + (len(rest) == 1), len(after_star) + 1))
    return (
        f"{_GLOB_WILDCARD}{_GLOB_WILDCARD.join(rest)}",
        *(f"{rest[0][length:]}{after_next}" for length in partial_lengths if after_star.endswith(rest[0][:length])),
    )


def _found(position: int) -> bool:
    return position >= 0


def _a_suffix_fits(residual_sets: Sequence[tuple[str, ...]], suffixes: Iterable[_SuffixShape | None]) -> bool:
    return any(_suffix_fits(residual_sets=residual_sets, suffix=suffix) for suffix in suffixes)


def _suffix_fits(residual_sets: Sequence[tuple[str, ...]], suffix: _SuffixShape | None) -> bool:
    """Whether one suffix of this shape lets every glob finish matching through one of its residuals."""
    if suffix is None:
        return all(
            any(_glob_matches_name(pattern=residual, name="") for residual in residuals) for residuals in residual_sets
        )
    value_globs: Final = tuple(_suffix_value_globs(residuals=residuals, suffix=suffix) for residuals in residual_sets)
    return any(_globs_share_a_name(*choice) for choice in itertools.product(*value_globs))


def _suffix_value_globs(residuals: Iterable[str], suffix: _SuffixShape) -> tuple[str, ...]:
    values: Final = (_suffix_value_glob(residual=residual, suffix=suffix) for residual in residuals)
    return tuple(dict.fromkeys(value for value in values if value is not None))


def _suffix_value_glob(residual: str, suffix: _SuffixShape) -> str | None:
    """What `residual` asks of the suffix value, as a glob over the value alone, or None when no value fits.

    The opening only ever matches the suffix's first character and the closing its last, so a piece holding one
    is pinned to that end, and every other character has to be a value character.
    """
    head, *pieces = residual.split(_GLOB_WILDCARD)
    filled: Final = tuple(filter(None, (head, *pieces)))
    if not pieces:
        return _whole_suffix_value(text=residual, suffix=suffix)
    if len(filled) == 1 and filled[0].startswith(suffix.opening) and filled[0].endswith(suffix.closing):
        return _whole_suffix_value(text=filled[0], suffix=suffix)
    head_fits: Final = not head or head.startswith(suffix.opening)
    tail_fits: Final = not pieces[-1] or pieces[-1].endswith(suffix.closing)
    if not (head_fits and tail_fits):
        return None
    first_pinned: Final = bool(filled) and filled[0].startswith(suffix.opening)
    last_pinned: Final = bool(filled) and filled[-1].endswith(suffix.closing)
    value_glob: Final = _GLOB_WILDCARD.join(
        (
            filled[0][len(suffix.opening) :] if first_pinned else "",
            *filled[int(first_pinned) : len(filled) - int(last_pinned)],
            filled[-1][: -len(suffix.closing)] if last_pinned else "",
        )
    )
    return value_glob if suffix.value.fullmatch(value_glob.replace(_GLOB_WILDCARD, "")) else None


def _whole_suffix_value(text: str, suffix: _SuffixShape) -> str | None:
    value: Final = text.removeprefix(suffix.opening).removesuffix(suffix.closing)
    framed: Final = len(value) == len(text) - len(suffix.opening) - len(suffix.closing)
    return value if framed and value and suffix.value.fullmatch(value) else None


def _bedrock_requests(bedrock_models: Iterable[str], routes: Sequence[str]) -> Iterator[_BedrockRequests]:
    """Wildcard-routed request names that resolve to a Bedrock model: its id, under a cross-region prefix or with a
    context or throughput suffix, as the whole name or after any routing prefix, region path or ARN."""
    return itertools.chain.from_iterable(
        _bedrock_model_requests(model=model, routes=routes) for model in bedrock_models
    )


def _bedrock_model_requests(model: str, routes: Sequence[str]) -> Iterator[_BedrockRequests]:
    suffixes: Final = _bedrock_suffixes_taken_by(model)
    return (
        _BedrockRequests(
            route=route, prefixed=prefixed, profile_id=profile_id, suffixes=suffixes, candidates=candidates
        )
        for route, (profile_id, candidates), prefixed in itertools.product(
            routes, _bedrock_profiles(model), (False, True)
        )
    )


def _bedrock_profiles(model: str) -> tuple[tuple[str, tuple[str, ...]], ...]:
    profile_ids: Final = (model, *(f"{region}.{model}" for region in get_bedrock_cross_region_inference_regions()))
    resolved: Final = ((profile_id, _bedrock_candidates(profile_id)) for profile_id in profile_ids)
    return tuple((profile_id, candidates) for profile_id, candidates in resolved if candidates)


def _bedrock_suffixes_taken_by(model: str) -> tuple[_SuffixShape | None, ...]:
    _, version_separator, version = model.rpartition(":")
    takes_throughput: Final = bool(version_separator) and version.isdigit()
    return (None, _CONTEXT_WINDOW_SUFFIX, *((_THROUGHPUT_SUFFIX,) if takes_throughput else ()))


def _model_cost() -> Mapping[str, object]:
    return litellm.model_cost


def _bedrock_base_models() -> tuple[str, ...]:
    return tuple(
        dict.fromkeys(
            base_model
            for model, cost_entry in _model_cost().items()
            if _priced_as_bedrock(cost_entry)
            and (base_model := get_bedrock_base_model(model)) in (model, model.partition(".")[2])
        )
    )


def _names_governed_by(entry: str, entry_members: frozenset[str], routed_models: RoutedModels) -> Iterator[str]:
    yield entry
    yield from (f"{prefix}{entry}" for prefix in _PROVIDER_PREFIXES)
    yield from (
        name
        for name in routed_models.served_names
        if _GLOB_WILDCARD not in name and entry in _budget_model_candidates(name)
    )
    yield from (member for member in entry_members if _GLOB_WILDCARD not in member)


def _ranks_ahead_of_group(entry: str, entry_members: frozenset[str], group: str, group_members: Iterable[str]) -> bool:
    return any(
        _GLOB_WILDCARD in member
        or entry in _budget_model_candidates(member)
        or (member in entry_members and entry < group)
        for member in group_members
    )


def _usable_entry(entry: str, raw_budget_config: object) -> ResolvedModelBudget | None:
    if (budget_config := _usable_budget_config(raw_budget_config)) is None:
        # An entry that will not validate cannot be keyed, so it cannot be
        # enforced or incremented. Skip to the next candidate rather than
        # raising: raising would abort every other scope's increment and turn
        # a config typo into a 500, and stopping here would let one malformed
        # specific entry disable a perfectly good bare-family budget beside
        # it. The candidate chain already falls through an ABSENT entry, and
        # an unparseable one is indistinguishable from absent to enforcement.
        # `validate_model_max_budget` rejects these on the write path, so
        # reaching here means config.yaml or a direct DB edit.
        verbose_proxy_logger.warning(
            "Ignoring unusable model_max_budget entry for %s; it cannot be enforced or tracked",
            entry,
        )
        return None
    return ResolvedModelBudget(budget_model=entry, budget_config=budget_config)


def team_model_budget_entries(
    models: tuple[str, ...],
    team_model_max_budget: Mapping[str, object],
    key_model_max_budget: Mapping[str, object] | None,
) -> Mapping[str, object]:
    """The team's budget entries for a request counted under ``models``, the requested model first."""
    if len(models) == 1:
        return _single_team_model_budget_entries(models[0], team_model_max_budget, key_model_max_budget)
    entries: Final = tuple(
        _single_team_model_budget_entries(candidate, team_model_max_budget, key_model_max_budget)
        for candidate in models
    )
    return MappingProxyType(
        {
            entry: config
            for entry, config in team_model_max_budget.items()
            if all(entry in mapping for mapping in entries)
        }
    )


def _single_team_model_budget_entries(
    model: str, team_model_max_budget: Mapping[str, object], key_model_max_budget: Mapping[str, object] | None
) -> Mapping[str, object]:
    """The team entries that budget `model` for this key.

    A key entry named after `model` that spend-gates it replaces the team entry named after it, so that model is
    gated on and billed to the key's entry. The team's pattern and group entries still apply beside it.
    """
    exact_candidates: Final = _budget_model_candidates(model)
    if not _key_entry_replaces_team_entry(
        model=model, exact_candidates=exact_candidates, key_model_max_budget=key_model_max_budget
    ):
        return team_model_max_budget
    return MappingProxyType(
        {entry: config for entry, config in team_model_max_budget.items() if entry not in exact_candidates}
    )


def _key_entry_replaces_team_entry(
    model: str, exact_candidates: tuple[str, ...], key_model_max_budget: Mapping[str, object] | None
) -> bool:
    if not key_model_max_budget:
        return False
    resolved: Final = resolve_model_budget(
        model=model,
        model_max_budget=MappingProxyType(
            {
                candidate: key_model_max_budget[candidate]
                for candidate in exact_candidates
                if candidate in key_model_max_budget
            }
        ),
        model_access_groups=lambda _model, _team_id: frozenset(),
    )
    return resolved is not None and _spend_gated(resolved.budget_config)


def _spend_gated(budget_config: BudgetConfig) -> bool:
    return budget_config.max_budget is not None and budget_config.max_budget >= 0


def entry_names_model(entry: str, model: str) -> bool:
    """Whether `entry` budgets `model` under the model's own name, rather than as a pattern or an access group."""
    return entry in _budget_model_candidates(model)


def _budget_model_candidates(model: str) -> tuple[str, ...]:
    """Names a budget may be configured under for a request on `model`, most specific first.

    Beyond the model as sent, a budget may be keyed on the model without its
    ``{custom_llm_provider}/`` prefix (``gpt-4o`` governs ``openai/gpt-4o``), on
    the Bedrock base model (``anthropic.claude-opus-4-8`` governs the
    cross-region ``us.anthropic.claude-opus-4-8``), or on the bare family name
    that Bedrock id shares with its direct-provider twin (``claude-opus-4-8``).
    A ``router_settings.model_group_alias`` name is also governed by every name
    that budgets the model group it routes to, after the names of its own.
    """
    names: Final = (model, *_aliased_model_group(model))
    return tuple(dict.fromkeys(itertools.chain.from_iterable(_own_name_candidates(name) for name in names)))


def _own_name_candidates(model: str) -> tuple[str, ...]:
    return (model, model.split("/")[-1], *_bedrock_candidates(model))


def _aliased_model_group(model: str) -> tuple[str, ...]:
    router: Final = _proxy_router()
    if router is None:
        return ()
    target: Final = resolve_model_group_alias(router.registry().aliases(), model)
    return () if target is None else (target,)


def _bedrock_candidates(model: str) -> tuple[str, ...]:
    """Bedrock-only candidates, empty unless litellm prices `model` or its base model as a Bedrock model.

    Gating on the cost map rather than on a vendor allowlist is what makes
    splitting the leading dotted segment safe: most dotted model ids are not
    Bedrock ids at all (``azure/gpt-4.1``, ``gpt-image-1.5``), and splitting one
    of those would produce a garbage candidate.
    """
    profile_id: Final = _bedrock_profile_id(model)
    if profile_id in get_bedrock_cross_region_inference_regions():
        return ()
    base_model: Final = get_bedrock_base_model(model)
    priced_as_bedrock: Final = any(_priced_as_bedrock(_model_cost().get(name)) for name in (base_model, profile_id))
    return (profile_id, *_bedrock_names(base_model)) if priced_as_bedrock else ()


def _bedrock_profile_id(model: str) -> str:
    _, bedrock_model_id = split_bedrock_region_path(model)
    profile_id: Final = (
        extract_model_name_from_bedrock_arn(bedrock_model_id)
        if contains_bedrock_arn(bedrock_model_id)
        else bedrock_model_id
    )
    return strip_bedrock_throughput_suffix(profile_id)


def _bedrock_names(base_model: str) -> tuple[str, ...]:
    _, _, without_vendor = base_model.partition(".")
    return (base_model, without_vendor) if without_vendor else (base_model,)


def _priced_as_bedrock(cost_entry: object) -> bool:
    return str(_metadata_value(cost_entry, "litellm_provider") or "").startswith("bedrock")


class _BudgetEntries(Protocol):
    def items(self) -> Iterable[tuple[str, object]]: ...


@dataclass(frozen=True, slots=True)
class _WindowReading:
    current_spend: float
    started_at: float | None


async def build_model_max_budget_usage(
    entity_type: Litellm_EntityType,
    entity_id: str | None,
    model_max_budget: object,
    cache: DualCache | None,
    now: datetime | None = None,
    shared_windows: SharedWindows = PROXY_SHARED_WINDOWS,
) -> dict[str, dict[str, object]]:
    """Current-window spend per configured budget model, as `/key/info` and `/user/info` report it.

    `cache` must be the DualCache the limiter writes the counters to; callers
    read it off the limiter rather than re-deriving it, so a scope that is being
    blocked can never report zero usage.

    `budget_reset_at` is when the open window ends and its spend counter
    expires, which is the window's start plus its period. It is None when no
    window is open, because nothing has been charged since the last one ended,
    and when the window ends after year 9999, so it never resets.
    """
    if cache is None or entity_id is None or not model_max_budget:
        return {}

    budgets: Final = tuple(
        (budget_model, budget_config)
        for budget_model, raw_budget_config in require_attributes(model_max_budget, _BudgetEntries, "items").items()
        for budget_config in (_usable_budget_config(raw_budget_config),)
        if budget_config is not None
    )
    if not budgets:
        return {}
    spend_keys: Final = tuple(
        model_budget_spend_cache_key(
            entity_type=entity_type,
            entity_id=entity_id,
            budget_model=budget_model,
            budget_duration=budget_config.budget_duration,
        )
        for budget_model, budget_config in budgets
    )
    windows: Final = await _read_windows(
        cache=cache,
        spend_keys=spend_keys,
        start_time_keys=tuple(
            model_budget_start_time_cache_key(
                entity_type=entity_type,
                entity_id=entity_id,
                budget_model=budget_model,
                budget_duration=budget_config.budget_duration,
            )
            for budget_model, budget_config in budgets
        ),
    )
    current_time: Final = (now or datetime.now(timezone.utc)).timestamp()
    shared: Final = tuple(
        [
            (
                await _open_shared_window(
                    shared_windows=shared_windows,
                    spend_key=spend_key,
                    budget_duration=budget_config.budget_duration,
                    now=current_time,
                )
                if cache.redis_cache is None
                else None
            )
            for spend_key, (_, budget_config) in zip(spend_keys, budgets, strict=True)
        ]
    )
    readings: Final = tuple(
        _fuller_reading(local=window, shared=shared_window)
        for window, shared_window in zip(windows, shared, strict=True)
    )
    return {
        budget_model: {
            "current_spend": round(reading.current_spend, 4),
            "budget_limit": budget_config.max_budget,
            "time_period": budget_config.budget_duration,
            "budget_reset_at": _window_reset_at(
                started_at=reading.started_at,
                budget_duration=budget_config.budget_duration,
                now=current_time,
            ),
        }
        for (budget_model, budget_config), reading in zip(budgets, readings, strict=True)
    }


async def _open_shared_window(
    shared_windows: SharedWindows, spend_key: str, budget_duration: str | None, now: float
) -> SharedWindow | None:
    if budget_duration is None:
        return None
    window: Final = await shared_windows.read(spend_key=spend_key, budget_duration=budget_duration)
    if window is None or not window.is_open(budget_duration=budget_duration, now=now):
        return None
    return window


def _fuller_reading(local: _WindowReading, shared: SharedWindow | None) -> _WindowReading:
    if shared is None or shared.spend <= local.current_spend:
        return local
    return _WindowReading(current_spend=shared.spend, started_at=shared.started_at)


@with_service_target("model_budgets")
async def _read_windows(
    cache: DualCache, spend_keys: Sequence[str], start_time_keys: Sequence[str]
) -> tuple[_WindowReading, ...]:
    """Every window's spend and start time in one batched read, however many models are budgeted.

    Redis holds the window total across replicas; the in-memory copy is one replica's share.
    """
    keys: Final = [*spend_keys, *start_time_keys]
    redis_cache: Final = cache.redis_cache
    if redis_cache is not None:
        shared: Final = await redis_cache.async_batch_get_cache(key_list=keys)
        return _readings(tuple(_as_float(shared.get(key)) for key in keys), window_count=len(spend_keys))
    # async_batch_get_cache returns None if it fails internally, and its result is
    # index-aligned with `keys` otherwise. An unusable result reads as a miss,
    # which is what a never-written counter already reads as.
    batched: Final = await cache.async_batch_get_cache(keys=keys)
    if not isinstance(batched, list) or len(batched) != len(keys):
        return tuple(_WindowReading(current_spend=0.0, started_at=None) for _ in spend_keys)
    return _readings(tuple(_as_float(value) for value in batched), window_count=len(spend_keys))


def _readings(values: Sequence[float | None], window_count: int) -> tuple[_WindowReading, ...]:
    """`values` holds every window's spend followed by every window's start, in the same order."""
    return tuple(
        _WindowReading(current_spend=spend or 0.0, started_at=started_at)
        for spend, started_at in zip(values[:window_count], values[window_count:], strict=True)
    )


def _window_reset_at(started_at: float | None, budget_duration: str | None, now: float) -> str | None:
    if started_at is None or budget_duration is None:
        return None
    ends_at: Final = started_at + budget_window_seconds(started_at, budget_duration)
    if ends_at <= now or ends_at > _LATEST_RESET_AT:
        return None
    return datetime.fromtimestamp(ends_at, tz=timezone.utc).isoformat()


def is_enforced_budget_entry(raw_budget_config: object) -> bool:
    return _usable_budget_config(raw_budget_config) is not None


def _usable_budget_config(raw_budget_config: object) -> BudgetConfig | None:
    try:
        budget_config: Final = BudgetConfig.model_validate(raw_budget_config)
        if budget_config.budget_duration is None:
            return None
        duration_in_seconds(budget_config.budget_duration)
    except Exception:  # noqa: BLE001  # a malformed entry must not fail the whole report
        return None
    return budget_config


def _as_spend(current_spend: object) -> float:
    try:
        return float(current_spend or 0.0)  # pyright: ignore[reportArgumentType]  # non-numeric falls to the except
    except (TypeError, ValueError):
        return 0.0


def _as_float(value: object) -> float | None:
    if value is None:
        return None
    try:
        return float(value)  # pyright: ignore[reportArgumentType]  # non-numeric falls to the except
    except (TypeError, ValueError):
        return None


def _entity_model_budget_entries(
    models: tuple[str, ...],
    entity_budget: tuple[Litellm_EntityType, str | None, object],
    model_access_groups: ModelAccessGroups,
    team_id: str | None,
) -> tuple[tuple[Litellm_EntityType, str, ResolvedModelBudget], ...]:
    entity_type, entity_id, model_max_budget = entity_budget
    if entity_id is None or not isinstance(model_max_budget, Mapping) or not model_max_budget:
        return ()
    return tuple(
        (entity_type, entity_id, resolved)
        for candidate in models
        if (
            resolved := resolve_model_budget(
                model=candidate,
                model_max_budget=model_max_budget,
                model_access_groups=model_access_groups,
                team_id=team_id,
            )
        )
        is not None
        and resolved.budget_config.budget_duration is not None
    )


def _resolve_entity_model_budgets(
    models: tuple[str, ...],
    entity_budgets: Iterable[tuple[Litellm_EntityType, str | None, object]],
    model_access_groups: ModelAccessGroups,
    team_id: str | None,
) -> tuple[tuple[Litellm_EntityType, str, ResolvedModelBudget], ...]:
    """Drop the scopes that budget none of `models`, keeping only what can be incremented."""
    entries: Final = itertools.chain.from_iterable(
        _entity_model_budget_entries(models, entity_budget, model_access_groups, team_id)
        for entity_budget in entity_budgets
    )
    return tuple(
        {
            (entity_type, entity_id, resolved.budget_model): (entity_type, entity_id, resolved)
            for entity_type, entity_id, resolved in entries
        }.values()
    )


_EntityBudgets: TypeAlias = tuple[tuple[Litellm_EntityType, str | None, object], ...]


def _entity_budgets_for(
    budget_models: tuple[str, ...],
    request_model: str,
    request_budgets: _EntityBudgets,
    team_model_max_budget: object,
    key_model_max_budget: object,
) -> _EntityBudgets:
    """The request's entity budgets as they apply to the model `budget_models` counts, whose team entries differ
    per model."""
    team_budgets: Final = as_str_mapping(team_model_max_budget)
    if budget_models[0] == request_model or team_budgets is None:
        return request_budgets
    team_budget: Final = team_model_budget_entries(
        models=budget_models,
        team_model_max_budget=team_budgets,
        key_model_max_budget=as_str_mapping(key_model_max_budget),
    )
    return tuple(
        (entity_type, entity_id, team_budget if entity_type is Litellm_EntityType.TEAM else budget)
        for entity_type, entity_id, budget in request_budgets
    )


def _id_keyed_entity_budgets(entity_type: Litellm_EntityType, budgets_by_id: object) -> _EntityBudgets:
    return tuple(
        (entity_type, entity_id, model_max_budget)
        for entity_id, model_max_budget in (as_str_mapping(budgets_by_id) or {}).items()
    )


def _live_delegated_costs(kwargs: Mapping[str, object], response_obj: object) -> tuple[tuple[str, float], ...]:
    """What each model a GPT-Live session delegated to cost, which that model's budget pays, not the session's."""
    if not isinstance(response_obj, LiteLLMRealtimeStreamLoggingObject):
        return ()
    custom_llm_provider: Final = kwargs.get("custom_llm_provider")
    if not isinstance(custom_llm_provider, str):
        return ()
    data_residency: Final = (as_str_mapping(kwargs.get("litellm_params")) or {}).get("data_residency")
    return live_delegated_model_costs(
        tuple(result for result in response_obj.results if isinstance(result, Mapping)),  # pyright: ignore[reportUnknownVariableType, reportUnnecessaryIsInstance]  # realtime results are typed dicts
        custom_llm_provider,
        data_residency if isinstance(data_residency, str) else None,
    )


_DATED_SNAPSHOT: Final = re.compile(r"-\d{4}-\d{2}-\d{2}")


def _names_provider_model(deployment_model: object, provider_model: str) -> bool:
    if not isinstance(deployment_model, str):
        return False
    name: Final = deployment_model.rsplit("/", 1)[-1]
    return provider_model == name or (
        provider_model.startswith(f"{name}-") and _DATED_SNAPSHOT.fullmatch(provider_model[len(name) :]) is not None
    )


def budget_names_of(provider_model: str) -> tuple[str, ...]:
    """Every name a budget can know a provider's model by. The provider reports only its own name for a delegated
    response, so each budgeted name is charged, which can over-count but never lets a delegation skip its budget."""
    router: Final = _proxy_router()
    if router is None:
        return (provider_model,)
    deployments: Final = tuple(
        deployment for raw in router.registry().deployments() or () if (deployment := as_str_mapping(raw)) is not None
    )
    serving: Final = tuple(
        deployment
        for deployment in deployments
        if _names_provider_model((as_str_mapping(deployment.get("litellm_params")) or {}).get("model"), provider_model)
    )
    names: Final = itertools.chain.from_iterable(
        (
            deployment.get("model_name"),
            (as_str_mapping(deployment.get("model_info")) or {}).get("team_public_model_name"),
        )
        for deployment in serving
    )
    serving_groups: Final = sorted({name for name in names if isinstance(name, str)})
    return (*serving_groups, provider_model)


def _requested_model_name(
    metadata: Mapping[str, object],
    standard_logging_payload: StandardLoggingPayload,
    kwargs: Mapping[str, object],
    response_obj: object,
) -> str | None:
    """The model name the request was gated on: a team-scoped deployment's public name, since the router renames
    its model group to a unique internal one, unless the router reached it through a ``model_group_alias``, whose
    name the request asked for, else the model group, else the deployment's model, which for a FireRouter call is
    the model the call asked for, since the logged model is the one FireRouter served."""
    team_public_model_name: Final = _gated_team_public_model_name(metadata)
    if team_public_model_name is not None:
        return team_public_model_name
    called_model: Final = kwargs.get("model")
    response_hidden_params: Final[object] = getattr(response_obj, HIDDEN_PARAMS_ATTR, None)
    return (
        standard_logging_payload.get("model_group")
        or (
            reconstruct_model_name(called_model, "fireworks_ai", metadata)
            if isinstance(called_model, str)
            and kwargs.get("custom_llm_provider") == "fireworks_ai"
            and (
                get_fireworks_served_model(response_hidden_params)
                or get_fireworks_served_model(standard_logging_payload.get("hidden_params"))
            )
            is not None
            else None
        )
        or standard_logging_payload.get("model")
    )


def _gated_team_public_model_name(metadata: Mapping[str, object]) -> str | None:
    if metadata.get("model_group_alias") is not None:
        return None
    return _team_public_model_name(metadata)


def _team_public_model_name(metadata: Mapping[str, object]) -> str | None:
    name: Final = _metadata_value(metadata.get("model_info"), "team_public_model_name")
    return name if isinstance(name, str) and name and _GLOB_WILDCARD not in name else None


def _spend_model_names(requested: str, metadata: Mapping[str, object]) -> tuple[str, ...]:
    """The names a call's spend counts under: the name it was gated on, and for a team model a router alias reached,
    the team model's public name too, so budgets on either name see the call."""
    team_public_model_name: Final = _team_public_model_name(metadata)
    if team_public_model_name is None or team_public_model_name == requested:
        return (requested,)
    return (requested, team_public_model_name)


def _metadata_value(metadata: object, key: str) -> object | None:
    if not isinstance(metadata, Mapping):
        return None
    metadata_mapping: Final[Mapping[str, object]] = cast(  # cast-ok: callback metadata has string keys
        Mapping[str, object], metadata
    )
    return metadata_mapping.get(key)


def _metadata_string_value(metadata: object, key: str) -> str | None:
    value: Final = _metadata_value(metadata, key)
    return value if isinstance(value, str) else None


class _PROXY_VirtualKeyModelMaxBudgetLimiter(RouterBudgetLimiting):
    """
    Handles budgets for model + virtual key

    Example: key=$LITELLM_API_KEY, model=gpt-4o, max_budget=100, time_period=1d
    """

    def __init__(
        self,
        dual_cache: DualCache,
        clock: Callable[[], float] = time.time,
        model_access_groups: ModelAccessGroups = proxy_model_access_groups,
        shared_windows: SharedWindows = PROXY_SHARED_WINDOWS,
        counted_models: CountedModels = proxy_latest_alias_counted_models,
    ):
        self.dual_cache = dual_cache
        self._clock = clock
        self._model_access_groups = model_access_groups
        self._counted_models = counted_models
        self._shared_windows = shared_windows
        self.redis_increment_operation_queue = []
        self._redis_increment_queue_lock = asyncio.Lock()
        self._redis_increment_flush_lock = asyncio.Lock()
        self._detached_increment_operations = None
        self._retired = False
        self._provider_windows_to_reopen = frozenset()
        self._flush_after_retire = None
        self.deployment_budget_config = None

    @with_service_target("model_budgets")
    async def is_key_within_model_budget(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        model: str,
    ) -> bool:
        """
        Check if the user_api_key_dict is within the model budget

        Raises:
            BudgetExceededError: If the user_api_key_dict has exceeded the model budget
        """
        return await self._is_entity_within_model_budget(
            entity_type=Litellm_EntityType.KEY,
            entity_id=user_api_key_dict.token,
            team_id=user_api_key_dict.team_id,
            model_max_budget=user_api_key_dict.model_max_budget,
            model=model,
            exceeded_message=(
                f"LiteLLM Virtual Key: {user_api_key_dict.token}, key_alias: {user_api_key_dict.key_alias}, "
                f"exceeded budget for model={model}"
            ),
        )

    @with_service_target("model_budgets")
    async def get_fallback_model_within_budget(
        self,
        user_api_key_dict: UserAPIKeyAuth,
        model: str,
    ) -> str | None:
        budget_fallbacks: Final[dict[str, list[str]]] = user_api_key_dict.budget_fallbacks or {}
        for fallback_model in budget_fallbacks.get(model, []):
            try:
                await self.is_key_within_model_budget(user_api_key_dict=user_api_key_dict, model=fallback_model)
                return fallback_model
            except litellm.BudgetExceededError:
                continue
        return None

    @with_service_target("model_budgets")
    async def is_user_within_model_budget(
        self,
        user_id: str,
        user_model_max_budget: Mapping[str, object],
        model: str,
        team_id: str | None = None,
    ) -> bool:
        """
        Check if the internal user is within the model budget

        Raises:
            BudgetExceededError: If the user has exceeded the model budget
        """
        return await self._is_entity_within_model_budget(
            entity_type=Litellm_EntityType.USER,
            entity_id=user_id,
            team_id=team_id,
            model_max_budget=user_model_max_budget,
            model=model,
            exceeded_message=f"LiteLLM User: {user_id}, exceeded budget for model={model}",
        )

    @with_service_target("model_budgets")
    async def is_end_user_within_model_budget(
        self,
        end_user_id: str,
        end_user_model_max_budget: Mapping[str, object],
        model: str,
        team_id: str | None = None,
    ) -> bool:
        """
        Check if the end_user is within the model budget

        Raises:
            BudgetExceededError: If the end_user has exceeded the model budget
        """
        return await self._is_entity_within_model_budget(
            entity_type=Litellm_EntityType.END_USER,
            entity_id=end_user_id,
            team_id=team_id,
            model_max_budget=end_user_model_max_budget,
            model=model,
            exceeded_message=f"LiteLLM End User: {end_user_id}, exceeded budget for model={model}",
        )

    @with_service_target("model_budgets")
    async def is_team_within_model_budget(
        self,
        team_id: str,
        team_model_max_budget: Mapping[str, object],
        key_model_max_budget: Mapping[str, object] | None,
        model: str,
    ) -> bool:
        """
        Check if the team is within the model budget, leaving out a team entry named after `model` that the key's
        own `model_max_budget` replaces

        Raises:
            BudgetExceededError: If the team has exceeded the model budget
        """
        return await self._is_entity_within_model_budget(
            entity_type=Litellm_EntityType.TEAM,
            entity_id=team_id,
            team_id=team_id,
            model_max_budget=team_model_budget_entries(
                models=self._counted_models(model, team_id),
                team_model_max_budget=team_model_max_budget,
                key_model_max_budget=key_model_max_budget,
            ),
            model=model,
            exceeded_message=f"LiteLLM Team: {team_id}, exceeded budget for model={model}",
        )

    @with_service_target("model_budgets")
    async def is_team_member_within_model_budget(
        self,
        user_id: str,
        team_id: str,
        team_member_model_max_budget: Mapping[str, object],
        model: str,
    ) -> bool:
        return await self._is_entity_within_model_budget(
            entity_type=Litellm_EntityType.TEAM_MEMBER,
            entity_id=team_member_budget_entity_id(user_id=user_id, team_id=team_id),
            team_id=team_id,
            model_max_budget=team_member_model_max_budget,
            model=model,
            exceeded_message=(
                f"LiteLLM Team Member: user={user_id}, team={team_id}, exceeded budget for model={model}"
            ),
        )

    @with_service_target("model_budgets")
    async def is_organization_within_model_budget(
        self,
        organization_id: str,
        organization_model_max_budget: Mapping[str, object],
        model: str,
        team_id: str | None = None,
    ) -> bool:
        return await self._is_entity_within_model_budget(
            entity_type=Litellm_EntityType.ORGANIZATION,
            entity_id=organization_id,
            team_id=team_id,
            model_max_budget=organization_model_max_budget,
            model=model,
            exceeded_message=f"LiteLLM Organization: {organization_id}, exceeded budget for model={model}",
        )

    @with_service_target("model_budgets")
    async def is_project_within_model_budget(
        self,
        project_id: str,
        project_model_max_budget: Mapping[str, object],
        model: str,
        team_id: str | None = None,
    ) -> bool:
        return await self._is_entity_within_model_budget(
            entity_type=Litellm_EntityType.PROJECT,
            entity_id=project_id,
            team_id=team_id,
            model_max_budget=project_model_max_budget,
            model=model,
            exceeded_message=f"LiteLLM Project: {project_id}, exceeded budget for model={model}",
        )

    @with_service_target("model_budgets")
    async def is_tag_within_model_budget(
        self,
        tag: str,
        tag_model_max_budget: Mapping[str, object],
        model: str,
        team_id: str | None = None,
    ) -> bool:
        return await self._is_entity_within_model_budget(
            entity_type=Litellm_EntityType.TAG,
            entity_id=tag,
            team_id=team_id,
            model_max_budget=tag_model_max_budget,
            model=model,
            exceeded_message=f"LiteLLM Tag: {tag}, exceeded budget for model={model}",
        )

    async def _is_entity_within_model_budget(
        self,
        entity_type: Litellm_EntityType,
        entity_id: str | None,
        team_id: str | None,
        model_max_budget: Mapping[str, object] | None,
        model: str,
        exceeded_message: str,
    ) -> bool:
        for candidate in self._counted_models(model, team_id):
            await self._is_single_entity_within_model_budget(
                entity_type=entity_type,
                entity_id=entity_id,
                team_id=team_id,
                model_max_budget=model_max_budget,
                model=candidate,
                exceeded_message=exceeded_message,
            )
        return True

    async def _is_single_entity_within_model_budget(
        self,
        entity_type: Litellm_EntityType,
        entity_id: str | None,
        team_id: str | None,
        model_max_budget: Mapping[str, object] | None,
        model: str,
        exceeded_message: str,
    ) -> bool:
        if not model_max_budget:
            return True
        resolved: Final = resolve_model_budget(
            model=model,
            model_max_budget=model_max_budget,
            model_access_groups=self._model_access_groups,
            team_id=team_id,
        )
        if resolved is None:
            verbose_proxy_logger.debug("Model %s not found in %s model_max_budget", model, entity_type.value)
            return True

        max_budget: Final = resolved.budget_config.max_budget
        if max_budget is None or max_budget < 0:
            return True

        local_spend: Final = await self._get_spend_for_model_budget(
            entity_type=entity_type,
            entity_id=entity_id,
            model=model,
            resolved=resolved,
        )
        current_spend: Final = (
            local_spend
            if local_spend >= max_budget
            else await self._with_shared_spend(
                entity_type=entity_type, entity_id=entity_id, resolved=resolved, local_spend=local_spend
            )
        )
        if current_spend >= max_budget:
            raise litellm.BudgetExceededError(
                message=(
                    exceeded_message
                    if resolved.budget_model in _budget_model_candidates(model)
                    else f"{exceeded_message}, budget_model={resolved.budget_model}"
                ),
                current_cost=current_spend,
                max_budget=max_budget,
                entity_type=entity_type.value,
                entity_id=entity_id,
            )
        return True

    async def _get_spend_for_model_budget(
        self,
        entity_type: Litellm_EntityType,
        entity_id: str | None,
        model: str,
        resolved: ResolvedModelBudget,
    ) -> float:
        """Spend charged to this budget in the current window, legacy counter included.

        A counter that was never written is zero spend, not unknown spend. The
        distinction only shows up at a zero-dollar cap, where skipping the
        comparison would let the strictest possible limit admit every request.
        """
        spend_key: Final = model_budget_spend_cache_key(
            entity_type=entity_type,
            entity_id=entity_id,
            budget_model=resolved.budget_model,
            budget_duration=resolved.budget_config.budget_duration,
        )
        legacy_spend_key: Final = _legacy_request_model_spend_cache_key(
            entity_type=entity_type,
            entity_id=entity_id,
            model=model,
            resolved=resolved,
        )
        current_spend: Final = _as_spend(await self._cached_spend(spend_key))
        if legacy_spend_key is None or legacy_spend_key == spend_key:
            return current_spend
        return current_spend + _as_spend(await self._cached_spend(legacy_spend_key))

    async def _with_shared_spend(
        self,
        entity_type: Litellm_EntityType,
        entity_id: str | None,
        resolved: ResolvedModelBudget,
        local_spend: float,
    ) -> float:
        """Without Redis each replica's counter holds only its own share, so the window every replica adds to
        in the database is the floor."""
        if not self._shares_windows_in_database(entity_type):
            return local_spend
        shared: Final = await _open_shared_window(
            shared_windows=self._shared_windows,
            spend_key=model_budget_spend_cache_key(
                entity_type=entity_type,
                entity_id=entity_id,
                budget_model=resolved.budget_model,
                budget_duration=resolved.budget_config.budget_duration,
            ),
            budget_duration=resolved.budget_config.budget_duration,
            now=self._clock(),
        )
        return local_spend if shared is None else max(local_spend, shared.spend)

    async def _cached_spend(self, spend_key: str) -> float | None:
        redis_cache: Final = self.dual_cache.redis_cache
        if redis_cache is None:
            return await self.dual_cache.async_get_cache(key=spend_key)
        return await redis_cache.async_get_cache(key=spend_key)

    @with_service_target("model_budgets")
    async def async_filter_deployments(
        self,
        model: str,
        healthy_deployments: list,
        messages: list[AllMessageValues] | None,
        request_kwargs: dict[str, object] | None = None,
        parent_otel_span: Span | None = None,
    ) -> list[dict[str, object]]:
        return healthy_deployments

    @with_service_target("model_budgets")
    async def async_log_success_event(self, kwargs, response_obj: object, start_time: object, end_time: object) -> None:
        """
        Track spend for virtual key + model in DualCache

        Example: key=$LITELLM_API_KEY, model=gpt-4o, max_budget=100, time_period=1d
        """
        verbose_proxy_logger.debug("in RouterBudgetLimiting.async_log_success_event")
        standard_logging_payload: Final[StandardLoggingPayload | None] = kwargs.get("standard_logging_object", None)
        if standard_logging_payload is None:
            verbose_proxy_logger.debug(
                "Skipping _PROXY_VirtualKeyModelMaxBudgetLimiter.async_log_success_event: standard_logging_payload is None"
            )
            return

        _litellm_params: Final[dict] = kwargs.get("litellm_params", {}) or {}
        _metadata: Final[dict] = StandardLoggingPayloadSetup.merge_litellm_metadata(
            _litellm_params  # pyright: ignore[reportUnknownArgumentType]  # callback metadata is partially untyped
        )
        payload_metadata: Final = standard_logging_payload.get("metadata") or _metadata

        model: Final = _requested_model_name(
            metadata=_metadata,  # pyright: ignore[reportUnknownArgumentType]  # callback metadata is partially untyped
            standard_logging_payload=standard_logging_payload,
            kwargs=kwargs,  # pyright: ignore[reportUnknownArgumentType]  # untyped callback kwargs
            response_obj=response_obj,
        )
        if model is None:
            return

        response_cost: Final = cost_left_after_failed_attempts(kwargs, standard_logging_payload.get("response_cost", 0))
        key_model_max_budget: Final = _metadata.get("user_api_key_model_max_budget")
        team_member_user_id: Final = _metadata_string_value(
            payload_metadata,  # pyright: ignore[reportUnknownArgumentType]  # callback metadata is partially untyped
            "user_api_key_user_id",
        )
        team_member_team_id: Final = _metadata_string_value(
            payload_metadata,  # pyright: ignore[reportUnknownArgumentType]  # callback metadata is partially untyped
            "user_api_key_team_id",
        )
        team_model_max_budget: Final = _metadata_value(
            _metadata,  # pyright: ignore[reportUnknownArgumentType]  # callback metadata is partially untyped
            "user_api_key_team_model_max_budget",
        )
        team_member_entity_id: Final = (
            team_member_budget_entity_id(user_id=team_member_user_id, team_id=team_member_team_id)
            if team_member_user_id is not None and team_member_team_id is not None
            else None
        )

        entity_budgets: Final = (
            (
                Litellm_EntityType.KEY,
                payload_metadata.get("user_api_key_hash"),
                key_model_max_budget,
            ),
            (
                Litellm_EntityType.TEAM,
                team_member_team_id,
                (
                    team_model_budget_entries(
                        models=self._counted_models(model, team_member_team_id),
                        team_model_max_budget=team_model_max_budget,
                        key_model_max_budget=(
                            key_model_max_budget if isinstance(key_model_max_budget, Mapping) else None
                        ),
                    )
                    if isinstance(team_model_max_budget, Mapping)
                    else team_model_max_budget
                ),
            ),
            (
                Litellm_EntityType.USER,
                payload_metadata.get("user_api_key_user_id"),
                _metadata.get("user_api_key_user_model_max_budget"),
            ),
            (
                Litellm_EntityType.END_USER,
                standard_logging_payload.get("end_user") or payload_metadata.get("user_api_key_end_user_id"),
                _metadata.get("user_api_key_end_user_model_max_budget"),
            ),
            (
                Litellm_EntityType.TEAM_MEMBER,
                team_member_entity_id,
                _metadata_value(
                    _metadata,  # pyright: ignore[reportUnknownArgumentType]  # callback metadata is partially untyped
                    "user_api_key_team_member_model_max_budget",
                ),
            ),
            *itertools.chain.from_iterable(
                _id_keyed_entity_budgets(
                    entity_type,
                    _metadata_value(
                        _metadata,  # pyright: ignore[reportUnknownArgumentType]  # callback metadata is partially untyped
                        metadata_key,
                    ),
                )
                for entity_type, metadata_key in _ID_KEYED_MODEL_BUDGET_METADATA
            ),
        )

        def _entity_budgets(budget_models: tuple[str, ...]) -> _EntityBudgets:
            return _entity_budgets_for(
                budget_models,
                model,
                entity_budgets,  # pyright: ignore[reportUnknownArgumentType]  # callback metadata is partially untyped
                team_model_max_budget,
                key_model_max_budget,  # pyright: ignore[reportUnknownArgumentType]  # callback metadata is partially untyped
            )

        delegated_costs: Final = _live_delegated_costs(
            kwargs,  # pyright: ignore[reportUnknownArgumentType]  # untyped callback kwargs
            response_obj,  # pyright: ignore[reportUnknownArgumentType]  # untyped callback response
        )
        charges: Final = (
            (
                _spend_model_names(
                    model,
                    _metadata,  # pyright: ignore[reportUnknownArgumentType]  # callback metadata is partially untyped
                ),
                max(response_cost - sum(cost for _, cost in delegated_costs), 0.0),
            ),
            *((budget_names_of(delegated_model), cost) for delegated_model, cost in delegated_costs),
        )

        def _counters(budget_names: tuple[str, ...]) -> tuple[tuple[Litellm_EntityType, str, ResolvedModelBudget], ...]:
            counted_per_name: Final = tuple(self._counted_models(name, team_member_team_id) for name in budget_names)
            resolved_per_name: Final = itertools.chain.from_iterable(
                _resolve_entity_model_budgets(
                    models=budget_models,
                    entity_budgets=_entity_budgets(budget_models),
                    model_access_groups=self._model_access_groups,
                    team_id=team_member_team_id,
                )
                for budget_models in counted_per_name
            )
            return tuple(
                {
                    (entity_type, entity_id, resolved.budget_model): (entity_type, entity_id, resolved)
                    for entity_type, entity_id, resolved in resolved_per_name
                }.values()
            )

        resolved_charges: Final = tuple((_counters(budget_names), cost) for budget_names, cost in charges)
        budgeted_charges: Final = tuple(charge for charge in resolved_charges if charge[0])
        if not budgeted_charges:
            verbose_proxy_logger.debug(
                "Not running _PROXY_VirtualKeyModelMaxBudgetLimiter.async_log_success_event: "
                "no model_max_budget covers model=%s",
                model,
            )
            return

        if defers_batch_cost(kwargs, response_obj):
            return
        job: Final = job_to_charge_once(kwargs=kwargs, response_obj=response_obj, response_cost=response_cost)
        batch_cost_is_already_recorded: Final = (
            job is not None
            and job.kind == "batch"
            and getattr(kwargs.get("litellm_logging_obj"), "recorded_batch_cost", None)  # pyright: ignore[reportUnknownMemberType]  # callback kwargs are untyped
            is not None
        )
        if batch_cost_is_already_recorded:
            verbose_proxy_logger.debug("Batch cost is already recorded, so this retrieve charges no model budget")
            return

        for resolved_budgets, cost in budgeted_charges:
            for entity_type, entity_id, resolved in resolved_budgets:
                await self._charge_entity(
                    entity_type=entity_type,
                    entity_id=entity_id,
                    resolved=resolved,
                    response_cost=cost,
                    job=job,
                )

        if self.dual_cache.redis_cache is not None:
            await self._push_in_memory_increments_to_redis()

        verbose_proxy_logger.debug(
            "current state of in memory cache %s",
            json.dumps(self.dual_cache.in_memory_cache.cache_dict, indent=4, default=str),
        )

    async def _charge_entity(
        self,
        entity_type: Litellm_EntityType,
        entity_id: str | None,
        resolved: ResolvedModelBudget,
        response_cost: float,
        job: ChargeOnceJob | None,
    ) -> None:
        budget_duration: Final = resolved.budget_config.budget_duration
        if budget_duration is None:
            return
        spend_key: Final = model_budget_spend_cache_key(
            entity_type=entity_type,
            entity_id=entity_id,
            budget_model=resolved.budget_model,
            budget_duration=budget_duration,
        )
        if job is not None and not await self._claim_job_charge(
            spend_key=spend_key,
            job=job,
            ttl_seconds=duration_in_seconds(budget_duration),
        ):
            if job.repeat_poll_cost > 0:
                await self._charge_entity(
                    entity_type=entity_type,
                    entity_id=entity_id,
                    resolved=resolved,
                    response_cost=job.repeat_poll_cost,
                    job=None,
                )
            return
        start_time_key: Final = model_budget_start_time_cache_key(
            entity_type=entity_type,
            entity_id=entity_id,
            budget_model=resolved.budget_model,
            budget_duration=budget_duration,
        )
        shares_window: Final = self._shares_windows_in_database(entity_type)
        if shares_window:
            await self._join_shared_window(
                spend_key=spend_key, start_time_key=start_time_key, budget_duration=budget_duration
            )
        await self._increment_spend_for_key(
            budget_config=resolved.budget_config,
            spend_key=spend_key,
            start_time_key=start_time_key,
            response_cost=response_cost,
        )
        if shares_window:
            await self._share_spend(
                spend_key=spend_key,
                start_time_key=start_time_key,
                budget_duration=budget_duration,
                response_cost=response_cost,
            )

    def _shares_windows_in_database(self, entity_type: Litellm_EntityType) -> bool:
        """End-user ids are whatever the client sends, so their windows stay on each replica rather than adding a
        database row per id."""
        return self.dual_cache.redis_cache is None and entity_type not in _PER_REPLICA_SCOPES

    async def _join_shared_window(self, spend_key: str, start_time_key: str, budget_duration: str) -> None:
        """Without Redis, start this replica's window where the database says every replica's window starts.

        Every replica then sends the same window start with its spend, so no flush reads as a newer window that
        replaces the spend the others already added. While the database cannot say, this replica keeps its spend
        unshared and sends it once a later charge joins the shared window.
        """
        now: Final = self._clock()
        local: Final = _local_windows(self.dual_cache)
        unshared_key: Final = _unshared_spend_key(start_time_key)
        if local.get_cache(key=unshared_key) is None and _open_local_window_start(
            local=local, start_time_key=start_time_key, budget_duration=budget_duration, now=now
        ):
            return
        started_at: Final = await self._shared_windows.open(
            spend_key=spend_key, budget_duration=budget_duration, now=now
        )
        unshared_spend: Final = _as_float(local.get_cache(key=unshared_key))
        local_window_open: Final = _open_local_window_start(
            local=local, start_time_key=start_time_key, budget_duration=budget_duration, now=now
        )
        if local_window_open and unshared_spend is None:
            return
        if not local_window_open:
            _start_local_window(
                local=local,
                spend_key=spend_key,
                start_time_key=start_time_key,
                started_at=now if started_at is None else started_at,
                budget_duration=budget_duration,
                now=now,
                spend=0.0,
            )
            if started_at is None:
                local.set_cache(key=unshared_key, value=0.0, ttl=budget_window_seconds(now, budget_duration))
            else:
                local.delete_cache(key=unshared_key)
            return
        if started_at is None or unshared_spend is None:
            return
        _start_local_window(
            local=local,
            spend_key=spend_key,
            start_time_key=start_time_key,
            started_at=started_at,
            budget_duration=budget_duration,
            now=now,
            spend=_as_float(local.get_cache(key=spend_key)) or 0.0,
        )
        local.delete_cache(key=unshared_key)
        await self._shared_windows.add(
            spend_key=spend_key, budget_duration=budget_duration, started_at=started_at, spend=unshared_spend
        )

    async def _share_spend(
        self, spend_key: str, start_time_key: str, budget_duration: str, response_cost: float
    ) -> None:
        now: Final = self._clock()
        local: Final = _local_windows(self.dual_cache)
        unshared_key: Final = _unshared_spend_key(start_time_key)
        unshared_spend: Final = _as_float(local.get_cache(key=unshared_key))
        if unshared_spend is not None:
            local.set_cache(
                key=unshared_key,
                value=unshared_spend + response_cost,
                ttl=budget_window_seconds(now, budget_duration),
            )
            return
        await self._shared_windows.add(
            spend_key=spend_key,
            budget_duration=budget_duration,
            started_at=await self._get_or_set_budget_start_time(
                start_time_key=start_time_key,
                current_time=now,
                ttl_seconds=budget_window_seconds(now, budget_duration),
            ),
            spend=response_cost,
        )

    async def _claim_job_charge(self, spend_key: str, job: ChargeOnceJob, ttl_seconds: int) -> bool:
        marker_key: Final = job_charged_once_marker_key(spend_key=spend_key, job=job)
        polls: Final = await self.dual_cache.async_increment_cache(
            key=marker_key, value=1, ttl=ttl_seconds, refresh_ttl=True
        )
        return polls == 1


def _local_windows(dual_cache: DualCache) -> LocalTTLCache:
    return dual_cache.in_memory_cache


def _open_local_window_start(local: LocalTTLCache, start_time_key: str, budget_duration: str, now: float) -> bool:
    started_at: Final = _as_float(local.get_cache(key=start_time_key))
    return started_at is not None and now - started_at <= budget_window_seconds(started_at, budget_duration)


def _start_local_window(
    local: LocalTTLCache,
    spend_key: str,
    start_time_key: str,
    started_at: float,
    budget_duration: str,
    now: float,
    spend: float,
) -> None:
    ttl: Final = started_at + budget_window_seconds(started_at, budget_duration) - now
    local.delete_cache(key=spend_key)
    local.delete_cache(key=start_time_key)
    local.set_cache(key=spend_key, value=spend, ttl=ttl)
    local.set_cache(key=start_time_key, value=started_at, ttl=ttl)


def _unshared_spend_key(start_time_key: str) -> str:
    return f"{start_time_key}:unshared"


PROXY_VirtualKeyModelMaxBudgetLimiter = _PROXY_VirtualKeyModelMaxBudgetLimiter
