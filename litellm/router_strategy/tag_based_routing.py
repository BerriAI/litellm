"""
Use this to route requests between Teams

- If tags in request is a subset of tags in deployment, return deployment
- if deployments are set with default tags, return all default deployment
- If no default_deployments are set, return all deployments
- A "!tag" excludes deployments carrying that tag; a "&tag" requires it
- With tag_routing_prefix set, only prefixed request tags and key/team/project tags route
"""

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Literal, Protocol, TypedDict, overload

from typing_extensions import ReadOnly

from litellm._logging import verbose_logger
from litellm.constants import (
    BAGGAGE_MAPPED_TAGS_METADATA_KEY,
    CONSUMED_REQUEST_TAGS_METADATA_KEY,
    ROUTING_REQUEST_TAGS_METADATA_KEY,
    SYSTEM_TAG_PREFIXES,
)
from litellm.litellm_core_utils.core_helpers import as_str_mapping, get_metadata_variable_name_from_kwargs
from litellm.router_deprecated import renamed_router_param
from litellm.types.router import BaggageMappedTagsStamp, ConsumedRequestTagsStamp, DeploymentTypedDict, RouterErrors

if TYPE_CHECKING:
    from litellm.router_api import RoutingContext


class _TagLitellmParamsLike(Protocol):
    @overload
    def get(self, key: Literal["tags"], /) -> Sequence[str] | None: ...
    @overload
    def get(self, key: Literal["tags"], default: Sequence[str], /) -> Sequence[str]: ...
    @overload
    def get(self, key: Literal["tag_regex"], /) -> Sequence[str] | None: ...


class _ModelInfoLike(Protocol):
    @overload
    def get(self, key: Literal["allow_fail_open"], /) -> bool | None: ...
    @overload
    def get(self, key: Literal["id"], /) -> object: ...
    @overload
    def get(self, key: Literal["enable_tag_filtering"], /) -> bool | None: ...


class _DeploymentLike(Protocol):
    @overload
    def get(self, key: Literal["litellm_params"], default: Mapping[str, object], /) -> _TagLitellmParamsLike: ...
    @overload
    def get(self, key: Literal["model_info"], /) -> _ModelInfoLike | None: ...
    @overload
    def get(self, key: Literal["model_name"], /) -> object: ...


class _DeploymentWithModelInfo(TypedDict, total=False):
    model_info: ReadOnly[Mapping[str, object]]


class _MetadataLike(Protocol):
    @overload
    def get(self, key: Literal["tags"], /) -> Sequence[str] | None: ...
    @overload
    def get(self, key: Literal["tags"], default: Sequence[str], /) -> Sequence[str] | None: ...
    @overload
    def get(self, key: Literal["user_agent"], default: str, /) -> str: ...
    @overload
    def get(self, key: Literal["inherited_tags"], /) -> object: ...
    def __contains__(self, key: object, /) -> bool: ...
    def __setitem__(self, key: Literal["tag_routing"], value: Mapping[str, object], /) -> None: ...


class _NestedLitellmParamsLike(Protocol):
    def get(
        self, key: Literal["metadata", "litellm_metadata"], default: Mapping[str, object], /
    ) -> _MetadataLike | None: ...


class _RequestKwargsLike(Protocol):
    @overload
    def get(self, key: Literal["enable_tag_filtering"], /) -> bool | None: ...
    @overload
    def get(self, key: Literal["metadata", "litellm_metadata"], /) -> _MetadataLike | None: ...
    def __contains__(self, key: object, /) -> bool: ...
    @overload
    def __getitem__(self, key: Literal["metadata", "litellm_metadata"], /) -> _MetadataLike: ...
    @overload
    def __getitem__(self, key: Literal["litellm_params"], /) -> _NestedLitellmParamsLike: ...


_DeploymentPool = Sequence[_DeploymentLike] | Mapping[_DeploymentLike, object]


def _is_valid_deployment_tag_regex(
    tag_regexes: Sequence[str],
    header_strings: Sequence[str],
) -> str | None:
    """
    Test compiled regex patterns against "Header-Name: value" strings.

    Returns the first matching pattern string, or None if nothing matches.
    Compiles each pattern once (re's LRU cache) and logs invalid patterns once
    per pattern, not once per header string.
    """
    for pattern in tag_regexes:
        try:
            compiled = re.compile(pattern)
        except re.error:
            verbose_logger.warning("tag_regex: invalid pattern %r — skipping", pattern)
            continue
        for header_str in header_strings:
            if compiled.search(header_str):
                return pattern
    return None


def is_valid_deployment_tag(
    deployment_tags: Sequence[str], request_tags: Sequence[str], match_any: bool = True
) -> bool:
    """
    Check if a tag is valid, the matching can be either any or all based on `match_any` flag
    """
    if not request_tags:
        return False

    dep_set: Final = set(deployment_tags)
    req_set: Final = set(request_tags)

    if match_any:
        is_valid_deployment = bool(dep_set & req_set)
    else:
        is_valid_deployment = req_set.issubset(dep_set)

    if is_valid_deployment:
        verbose_logger.debug(
            "adding deployment with tags: %s, request tags: %s for match_any=%s",
            deployment_tags,
            request_tags,
            match_any,
        )
        return True
    return False


def _match_deployment(
    deployment: _DeploymentLike,
    request_tags: list[str] | None,
    header_strings: list[str],
    match_any: bool,
) -> dict[str, str] | None:
    """
    Determine whether *deployment* matches the current request.

    Returns {"matched_via": ..., "matched_value": ...} if the deployment
    should be included, or None if it should be excluded.

    Priority:
      1. Exact tag match (respects match_any semantics).
      2. Regex match — skipped when match_any=False and the tag check already
         ran and failed, so the regex cannot override strict-tag policy.
    """
    litellm_params: Final = deployment.get("litellm_params", {})
    deployment_tags: Final[Sequence[str] | None] = litellm_params.get("tags")
    deployment_tag_regex: Final[Sequence[str] | None] = litellm_params.get("tag_regex")

    # 1. Exact tag match (existing behaviour).
    if deployment_tags and request_tags:
        if is_valid_deployment_tag(deployment_tags, request_tags, match_any):
            matched_value: Final = next(
                (t for t in deployment_tags if t in set(request_tags)),
                deployment_tags[0],
            )
            return {"matched_via": "tags", "matched_value": matched_value}

    # 2. Regex match against request headers.
    # When match_any=False and the deployment has plain tags, the strict tag
    # check either didn't run (no request tags) or failed (step 1 returned
    # None).  Block the regex path so it cannot circumvent the operator's
    # strict-tag policy.
    deployment_has_plain_tags: Final = deployment_tags is not None and len(deployment_tags) > 0
    strict_tag_check_failed: Final = not match_any and deployment_has_plain_tags
    if deployment_tag_regex and header_strings and not strict_tag_check_failed:
        regex_match: Final = _is_valid_deployment_tag_regex(deployment_tag_regex, header_strings)
        if regex_match is not None:
            return {"matched_via": "tag_regex", "matched_value": regex_match}

    return None


def _bare_tag_value(tag: str) -> str | None:
    # Mirrors _split_tags' own stripping rule exactly, so a confirmed value
    # compares equal to whatever required_set/excluded_set/positive_tags end up
    # holding for the same tag: a "&"/"!" marker is stripped only when something
    # follows it; a lone marker with nothing after it parses to nothing in any
    # of the three sets, so it must not become a confirmed value either.
    if tag.startswith(("&", "!")):
        return tag[1:] if len(tag) > 1 else None
    return tag


def _strip_routing_prefix(tags: Sequence[str], prefix: str) -> tuple[tuple[str, ...], frozenset[str]]:
    # Strips the configured routing-prefix marker from any tag carrying it, used
    # exactly as configured with no delimiter auto-appended, and separately
    # tracks the post-strip, post-marker-strip values that arrived prefixed: tags
    # whose routing intent the caller declared explicitly, exempt from the "maybe
    # foreign to this group" heuristics in _unknown_required_tag_hides_an_answer
    # and _tag_known_to_group below. Confirmed values are compared against
    # required_set/excluded_set downstream, which are themselves already stripped
    # of their "&"/"!" marker by _split_tags -- confirmed must match that same
    # bare form, not the raw post-prefix-strip value that still carries the
    # marker character. An empty prefix must return every tag unconfirmed, not
    # run every tag through str.startswith(""), which is trivially True for
    # every string and would mark everything confirmed.
    if not prefix:
        return tuple(tags), frozenset()
    rewritten: Final = tuple(t.removeprefix(prefix) for t in tags)
    confirmed: Final = frozenset(
        bare
        for bare in (_bare_tag_value(t.removeprefix(prefix)) for t in tags if t.startswith(prefix))
        if bare is not None
    )
    return rewritten, confirmed


def _split_tags(tags: Sequence[str]) -> tuple[tuple[str, ...], list[str], tuple[str, ...]]:
    required: Final = tuple(tag[1:] for tag in tags if tag.startswith("&") and len(tag) > 1)
    positive: Final = [t for t in tags if not t.startswith("!") and not t.startswith("&")]
    excluded: Final = tuple(tag[1:] for tag in tags if tag.startswith("!") and len(tag) > 1)
    return required, positive, excluded


def _exclude_deployments(
    deployments: _DeploymentPool,
    excluded_set: frozenset[str],
) -> Sequence[_DeploymentLike]:
    if not excluded_set:
        return list(deployments)
    return [d for d in deployments if not excluded_set.intersection(d.get("litellm_params", {}).get("tags") or [])]


def _require_all_tags(
    deployments: _DeploymentPool,
    required_set: frozenset[str],
) -> tuple[_DeploymentLike, ...]:
    if not required_set:
        return tuple(deployments)
    return tuple(d for d in deployments if required_set.issubset(d.get("litellm_params", {}).get("tags") or []))


def _default_tagged_pool(
    deployments: _DeploymentPool,
) -> tuple[_DeploymentLike, ...]:
    defaults: Final = tuple(d for d in deployments if "default" in (d.get("litellm_params", {}).get("tags") or []))
    return defaults if defaults else tuple(deployments)


def _known_tag_values(deployments: _DeploymentPool) -> frozenset[str]:
    return frozenset(
        tag for d in deployments for tag in (d.get("litellm_params", MappingProxyType({})).get("tags") or ())
    )


def _unknown_required_tag_hides_an_answer(
    healthy_deployments: _DeploymentPool,
    excluded_set: frozenset[str],
    required_set: frozenset[str],
    routing_confirmed: frozenset[str],
) -> bool:
    # A caller-invented "&" tag (one no deployment in this group has ever carried)
    # guarantees an empty required-AND result on its own, regardless of whether the
    # rest of the request's required tags were satisfiable. Dropping the unknown
    # tags and recomputing: if that reveals a specific, non-empty answer, the invented
    # tag was the actual cause of the exhaustion, and fail-open must not paper over
    # it. If every required tag is known, or none are, there's nothing hidden to
    # protect: either the caller made a real, honestly-unsatisfiable ask (fail-open
    # proceeds normally), or the whole required set is unrecognized noise with no
    # narrower answer to hide behind it. routing_confirmed (tag_routing_prefix)
    # counts as known too: the caller explicitly declared it a routing directive,
    # so it is never treated as invented noise regardless of deployment vocabulary.
    known_required: Final = required_set & (_known_tag_values(healthy_deployments) | routing_confirmed)
    if not known_required or known_required == required_set:
        return False
    allowed: Final = _exclude_deployments(healthy_deployments, excluded_set)
    return bool(_require_all_tags(allowed, known_required))


def _chain_allows_fail_open(
    healthy_deployments: _DeploymentPool,
    request_deployments: Iterable[_DeploymentLike | _DeploymentWithModelInfo],
    excluded_set: frozenset[str],
    required_set: frozenset[str],
    routing_confirmed: frozenset[str],
) -> bool:
    if _unknown_required_tag_hides_an_answer(healthy_deployments, excluded_set, required_set, routing_confirmed):
        return False
    return any((d.get("model_info") or {}).get("allow_fail_open") is True for d in request_deployments)


def _trusted_only_pool(
    healthy_deployments: _DeploymentPool,
    excluded_set: frozenset[str],
    required_set: frozenset[str],
    inherited_excluded_set: frozenset[str] | None,
    inherited_required_set: frozenset[str] | None,
) -> tuple[_DeploymentLike, ...]:
    # inherited_*_set is None only when this request carries no origin information
    # at all (e.g. direct SDK Router usage, bypassing the proxy layer that
    # populates metadata.inherited_tags) -- treat every constraint as
    # caller-controlled in that case (protected == empty), reproducing this
    # function's pre-provenance behavior exactly: an unconditional fall-open to the
    # full default-tagged pool, constraints discarded entirely. Otherwise, a tag
    # value is protected the moment it has ANY inherited backing, even when the
    # caller also happens to submit the identical value themselves -- set
    # membership can't distinguish "this value came from policy" from "this value
    # coincidentally matches policy," so presence in the inherited set (not
    # absence from a caller-supplied set) is what must gate discardability. This
    # is deliberately intersection with inherited_*_set, not subtraction of a
    # caller-supplied set: subtraction would let a caller strip an inherited
    # requirement's protection just by resubmitting its exact value alongside a
    # conflicting one (e.g. inherited "&region:eu" plus caller "&region:eu"
    # and "!region:eu" would otherwise cancel the inherited requirement out).
    trusted_excluded: Final = (
        frozenset[str]() if inherited_excluded_set is None else inherited_excluded_set & excluded_set
    )
    trusted_required: Final = (
        frozenset[str]() if inherited_required_set is None else inherited_required_set & required_set
    )
    return _require_all_tags(_exclude_deployments(healthy_deployments, trusted_excluded), trusted_required)


def _pinned_deployment(
    healthy_deployments: _DeploymentPool, pinned_deployment_id: str | None
) -> _DeploymentLike | None:
    if pinned_deployment_id is None:
        return None
    return next(
        (
            d
            for d in healthy_deployments
            if (model_info := d.get("model_info")) is not None and model_info.get("id") == pinned_deployment_id
        ),
        None,
    )


def _pin_meets_inherited_policy(
    pinned: _DeploymentLike,
    inherited_tags: object,
    routing_prefix: str,
    match_any: bool,
) -> bool:
    inherited_required, inherited_excluded, inherited_positive = _inherited_constraint_sets(
        inherited_tags, routing_prefix
    )
    if inherited_required is None or inherited_excluded is None:
        return True
    if not _require_all_tags(_exclude_deployments((pinned,), inherited_excluded), inherited_required):
        return False
    if not inherited_positive:
        return True
    pinned_tags: Final = pinned.get("litellm_params", MappingProxyType({})).get("tags") or ()
    if match_any:
        return any(not tag.startswith(SYSTEM_TAG_PREFIXES) for tag in pinned_tags)
    return is_valid_deployment_tag(pinned_tags, inherited_positive, match_any)


def _resolve_or_fail_open(
    request_deployments: Iterable[_DeploymentLike | _DeploymentWithModelInfo],
    pool: Sequence[_DeploymentLike],
    healthy_deployments: _DeploymentPool,
    excluded_set: frozenset[str],
    required_set: frozenset[str],
    inherited_excluded_set: frozenset[str] | None,
    inherited_required_set: frozenset[str] | None,
    routing_confirmed: frozenset[str],
    model: str,
    request_tags: object,
) -> tuple[_DeploymentLike, ...]:
    if pool:
        return tuple(pool)
    if _chain_allows_fail_open(healthy_deployments, request_deployments, excluded_set, required_set, routing_confirmed):
        # Fall open only within whatever still satisfies whichever constraints
        # trace back to key/team policy. A constraint with no inherited backing at
        # all (or, when inherited_tags is unavailable, any constraint at all) can
        # be discarded; one inherited from key/team policy cannot -- if that alone
        # is unsatisfiable, raise instead of silently routing around it.
        trusted_pool: Final = _trusted_only_pool(
            healthy_deployments, excluded_set, required_set, inherited_excluded_set, inherited_required_set
        )
        if trusted_pool:
            return _default_tagged_pool(trusted_pool)
    raise ValueError(
        f"{RouterErrors.no_deployments_with_tag_routing.value}. Passed model={model} and tags={request_tags}"
    )


def _resolve_constraint_only_pool(
    request_deployments: Iterable[_DeploymentLike | _DeploymentWithModelInfo],
    healthy_deployments: _DeploymentPool,
    excluded_set: frozenset[str],
    required_set: frozenset[str],
    inherited_excluded_set: frozenset[str] | None,
    inherited_required_set: frozenset[str] | None,
    routing_confirmed: frozenset[str],
    model: str,
    request_tags: object,
) -> tuple[_DeploymentLike, ...]:
    pool: Final = (
        _require_all_tags(_exclude_deployments(healthy_deployments, excluded_set), required_set)
        if required_set
        else _exclude_deployments(_default_tagged_pool(healthy_deployments), excluded_set)
    )
    return _resolve_or_fail_open(
        request_deployments,
        pool,
        healthy_deployments,
        excluded_set,
        required_set,
        inherited_excluded_set,
        inherited_required_set,
        routing_confirmed,
        model,
        request_tags,
    )


def _all_deployments_or_fallback(
    ctx: "RoutingContext",
    model: str | None,
    fallback: _DeploymentPool,
) -> Sequence[_DeploymentLike | DeploymentTypedDict] | Mapping[_DeploymentLike, object]:
    if model is None:  # a group of no name has no deployments, it is not a failed lookup
        return ()
    try:
        return ctx.registry().deployments(model, source="all")
    except Exception:  # noqa: BLE001  # fail safe toward today's healthy-only behavior on lookup errors
        return fallback


def _chain_tag_filtering_override(
    ctx: "RoutingContext",
    model: str,
    healthy_deployments: _DeploymentPool,
) -> bool | None:
    # Resolved from every deployment configured for this model group, not just the
    # ones that survived cooldown/health filtering (async_get_healthy_deployments
    # filters cooldowns before calling get_deployments_for_tag) -- otherwise the
    # sole deployment carrying this group's only explicit override loses its effect
    # the moment it's transiently unhealthy, silently falling back to the
    # router-wide default and letting an attacker disable a chain's tag policy by
    # repeatedly failing that one deployment into cooldown. Falls back to
    # healthy_deployments on a lookup error, preserving today's behavior rather
    # than crashing the request.
    all_deployments: Final = _all_deployments_or_fallback(ctx, model, healthy_deployments)
    for d in all_deployments:
        value = (d.get("model_info") or MappingProxyType({})).get("enable_tag_filtering")
        if value is not None:
            return value
    return None


def _inherited_constraint_sets(
    inherited_tags: object, routing_prefix: str
) -> tuple[frozenset[str] | None, frozenset[str] | None, tuple[str, ...]]:
    # None means no origin information is available at all (e.g. this request
    # bypassed the proxy layer that populates metadata.inherited_tags, as direct
    # SDK Router usage does) -- callers of this must treat that as "nothing is
    # protected," not "nothing is inherited," see _trusted_only_pool.
    # metadata.inherited_tags is a snapshot of whatever key/team/project policy
    # merged into "tags" *before* this request's own caller-supplied tags were
    # merged in on top (see litellm_pre_call_utils.py), so a value present here is
    # policy-backed regardless of whether the caller also happens to submit the
    # identical value. inherited_tags is stripped through the same routing_prefix
    # as the main request tags so a policy-inherited prefixed tag still matches
    # correctly against the (already-stripped) required_set/excluded_set computed
    # from request_tags.
    if not isinstance(inherited_tags, (list, tuple)):
        return None, None, ()
    rewritten_inherited_tags: Final = _strip_routing_prefix(inherited_tags, routing_prefix)[0]
    inherited_required, inherited_positive, inherited_excluded = _split_tags(rewritten_inherited_tags)
    return frozenset(inherited_required), frozenset(inherited_excluded), tuple(inherited_positive)


def _tags_that_route(request_tags: Sequence[str], metadata: object, routing_prefix: str) -> tuple[str, ...]:
    if not routing_prefix:
        return tuple(request_tags)
    policy_tags: Final = frozenset(_tags_in_metadata(metadata, key="inherited_tags"))
    return tuple(
        tag.removeprefix(routing_prefix) for tag in request_tags if tag.startswith(routing_prefix) or tag in policy_tags
    )


def _tag_known_to_group(
    ctx: "RoutingContext",
    model: str,
    positive_tags: Sequence[str],
    routing_confirmed: frozenset[str],
) -> bool:
    tag_set: Final = frozenset(positive_tags)
    if tag_set & routing_confirmed:
        return True
    try:
        all_deployments: Final = ctx.registry().deployments(model, source="all")
    except Exception:  # noqa: BLE001  # fail safe toward "unrecognized" so lookup errors preserve the existing silent-fallback behavior
        return False
    return any(
        tag_set.intersection(d.get("litellm_params", MappingProxyType({})).get("tags") or ()) for d in all_deployments
    )


def _request_tags_after_router_consumption(metadata: object, model: str) -> Sequence[str] | None:
    # The pre-routing hook stamps which tags selected the router it rewrote the request
    # to: those tags already did their job and must not also constrain deployment choice
    # inside the routed group. The request's other tags still apply there, on top of the
    # inherited_tags snapshot that keeps key/team policy applying. Every other model
    # group keeps the full list.
    typed_metadata: Final = as_str_mapping(metadata)
    if typed_metadata is None:
        return None
    request_tags: Final = _tags_in_metadata(
        typed_metadata,
        key=ROUTING_REQUEST_TAGS_METADATA_KEY if ROUTING_REQUEST_TAGS_METADATA_KEY in typed_metadata else "tags",
    )
    stamp: Final = typed_metadata.get(CONSUMED_REQUEST_TAGS_METADATA_KEY)
    if not isinstance(stamp, ConsumedRequestTagsStamp) or stamp.model_group != model:
        return request_tags
    leftover: Final = tuple(tag for tag in request_tags if tag not in stamp.tags)
    inherited_tags: Final = typed_metadata.get("inherited_tags")
    if not isinstance(inherited_tags, (list, tuple)):
        return leftover or None
    typed_inherited_tags: Final[Sequence[object]] = inherited_tags
    return tuple(dict.fromkeys((*leftover, *(tag for tag in typed_inherited_tags if isinstance(tag, str)))))


def without_baggage_mapped_tags(
    request_tags: Sequence[str] | None, metadata: object, *, keep_serving_deployment_tags: bool = False
) -> Sequence[str] | None:
    """Drop baggage-mapped tags that neither key, team or project policy nor the caller itself asked for."""
    typed_metadata: Final = as_str_mapping(metadata)
    if request_tags is None or typed_metadata is None:
        return request_tags
    stamp: Final = typed_metadata.get(BAGGAGE_MAPPED_TAGS_METADATA_KEY)
    if not isinstance(stamp, BaggageMappedTagsStamp):
        return request_tags
    asked_for_tags: Final = (
        *_metadata_tags(typed_metadata, "inherited_tags"),
        *_metadata_tags(typed_metadata, "caller_tags"),
        *(stamp.serving_deployment_tags if keep_serving_deployment_tags else ()),
    )
    return tuple(tag for tag in request_tags if tag not in stamp.tags or tag in asked_for_tags) or None


def _without_system_tags(request_tags: Sequence[str] | None) -> Sequence[str] | None:
    if request_tags is None or not any(tag.startswith(SYSTEM_TAG_PREFIXES) for tag in request_tags):
        return request_tags
    return [tag for tag in request_tags if not tag.startswith(SYSTEM_TAG_PREFIXES)] or None


def baggage_stamp_for_serving_deployment(metadata: object, deployment_tags: object) -> BaggageMappedTagsStamp | None:
    typed_metadata: Final = as_str_mapping(metadata)
    if typed_metadata is None:
        return None
    stamp: Final = typed_metadata.get(BAGGAGE_MAPPED_TAGS_METADATA_KEY)
    if not isinstance(stamp, BaggageMappedTagsStamp):
        return None
    return replace(
        stamp, serving_deployment_tags=tuple(tag for tag in _tag_sequence(deployment_tags) if isinstance(tag, str))
    )


def tags_with_serving_deployment_tags(metadata: object, deployment_tags: object) -> tuple[object, ...] | None:
    """Merge the serving deployment's tags ahead of baggage-mapped tags, so baggage never changes tag precedence."""
    serving_tags: Final = _tag_sequence(deployment_tags)
    typed_metadata: Final = as_str_mapping(metadata)
    if typed_metadata is None or not serving_tags:
        return None
    existing_tags: Final = _metadata_tags(typed_metadata, "tags")
    stamp: Final = typed_metadata.get(BAGGAGE_MAPPED_TAGS_METADATA_KEY)
    mapped_tags: Final = stamp.tags if isinstance(stamp, BaggageMappedTagsStamp) else ()
    kept_tags: Final = tuple(tag for tag in existing_tags if tag not in mapped_tags)
    added_serving_tags: Final = tuple(
        tag for index, tag in enumerate(serving_tags) if tag not in kept_tags and tag not in serving_tags[:index]
    )
    readded_mapped_tags: Final = tuple(
        dict.fromkeys(tag for tag in existing_tags if tag in mapped_tags and tag not in added_serving_tags)
    )
    return (*kept_tags, *added_serving_tags, *readded_mapped_tags)


def _metadata_tags(metadata: Mapping[str, object], key: str) -> Sequence[object]:
    return _tag_sequence(metadata.get(key))


def _tag_sequence(tags: object) -> Sequence[object]:
    typed_tags: Final[Sequence[object]] = tags if isinstance(tags, (list, tuple)) else ()
    return typed_tags


@renamed_router_param("llm_router_instance")
async def get_deployments_for_tag(
    ctx: "RoutingContext",
    model: str,  # used to raise the correct error
    healthy_deployments: _DeploymentPool,
    request_kwargs: _RequestKwargsLike | None = None,
    metadata_variable_name: Literal["metadata", "litellm_metadata"] = "metadata",
    *,
    request_deployments: Iterable[_DeploymentLike | _DeploymentWithModelInfo],
    pinned_deployment_id: str | None = None,
) -> _DeploymentPool:
    """
    Returns a list of deployments that match the requested model and tags in the request.

    Executes tag based filtering based on the tags in request metadata and the tags on the deployments

    Runs when the effective enable_tag_filtering is True. Effective value: a
    request-level enable_tag_filtering=True (set from key/team router_settings by
    the proxy) always wins; otherwise model_info.enable_tag_filtering on this model
    group, if set on any of its deployments, overrides the router-wide default.
    A request-level False never disables either of those, so per-request settings
    cannot escape an operator's or a chain owner's tag-routing policy.

    A call on an existing upstream object (a video poll) names the deployment that object lives on
    in pinned_deployment_id. That deployment is kept whenever the key and team tags in
    metadata.inherited_tags allow it, whatever routing tags the caller adds.
    """
    if request_kwargs is None or not healthy_deployments:
        verbose_logger.debug(
            "get_deployments_for_tag: skipping tag filter (request_kwargs=%s, healthy_deployments=%s)",
            request_kwargs,
            healthy_deployments,
        )
        return healthy_deployments

    request_enable_tag_filtering: Final = request_kwargs.get("enable_tag_filtering")
    chain_enable_tag_filtering: Final = _chain_tag_filtering_override(ctx, model, healthy_deployments)
    chain_default: Final = (
        chain_enable_tag_filtering if chain_enable_tag_filtering is not None else ctx.settings().enable_tag_filtering
    )
    if request_enable_tag_filtering is not True and chain_default is not True:
        return healthy_deployments

    pinned: Final = _pinned_deployment(healthy_deployments, pinned_deployment_id)
    if pinned is not None and metadata_variable_name not in request_kwargs:
        return [pinned]

    verbose_logger.debug("request metadata: %s", request_kwargs.get(metadata_variable_name))
    if metadata_variable_name in request_kwargs:
        metadata: Final = request_kwargs[metadata_variable_name]
        request_tags: Final = _without_system_tags(
            without_baggage_mapped_tags(_request_tags_after_router_consumption(metadata, model), metadata)
        )
        match_any: Final = ctx.settings().tag_filtering_match_any
        routing_prefix: Final = ctx.settings().tag_routing_prefix or ""

        # Build header strings for regex matching from what the proxy already stores.
        # Currently we match against User-Agent; format matches "^User-Agent: claude-code/..."
        user_agent: Final = metadata.get("user_agent", "")
        header_strings: Final[list[str]] = [f"User-Agent: {user_agent}"] if user_agent else []

        # A tag_routing_prefix-marked tag is stripped before matching -- everything
        # downstream (_split_tags, deployment matching) works off the unprefixed
        # value -- and its post-strip value is remembered in routing_confirmed as an
        # explicit, caller-declared routing directive, exempt from the "maybe
        # foreign to this group" heuristics below.
        routing_confirmed: Final = _strip_routing_prefix(request_tags or [], routing_prefix)[1]
        required_tags, positive_tags, excluded_patterns = _split_tags(
            _tags_that_route(request_tags or (), metadata, routing_prefix)
        )
        inherited_required_set, inherited_excluded_set, _ = _inherited_constraint_sets(
            metadata.get("inherited_tags"), routing_prefix
        )

        excluded_set: Final = frozenset(excluded_patterns)
        required_set: Final = frozenset(required_tags)
        if pinned is not None and _pin_meets_inherited_policy(
            pinned, metadata.get("inherited_tags"), routing_prefix, match_any
        ):
            return [pinned]
        allowed_deployments: Final = _exclude_deployments(healthy_deployments, excluded_set)
        candidates: Final = _require_all_tags(allowed_deployments, required_set)

        has_regex_deployments: Final = any(d.get("litellm_params", {}).get("tag_regex") for d in candidates)
        has_positive_filter: Final = bool(positive_tags) or (
            bool(header_strings) and has_regex_deployments and not required_set
        )
        constraint_only: Final = (bool(excluded_set) or bool(required_set)) and not has_positive_filter

        if constraint_only:
            return _resolve_constraint_only_pool(
                request_deployments,
                healthy_deployments,
                excluded_set,
                required_set,
                inherited_excluded_set,
                inherited_required_set,
                routing_confirmed,
                model,
                request_tags,
            )

        if has_positive_filter:
            verbose_logger.debug(
                "get_deployments_for_tag routing: request_tags=%s user_agent=%s",
                request_tags,
                user_agent,
            )
            deployment_matches: Final = tuple(
                (
                    deployment,
                    _match_deployment(
                        deployment=deployment,
                        request_tags=positive_tags,
                        header_strings=header_strings,
                        match_any=match_any,
                    ),
                )
                for deployment in candidates
            )
            for deployment, match_result in deployment_matches:
                if match_result is not None:
                    verbose_logger.debug(
                        "tag routing match: deployment=%s matched_via=%s matched_value=%s",
                        deployment.get("model_name"),
                        match_result["matched_via"],
                        match_result["matched_value"],
                    )
                    if "tag_routing" not in metadata:
                        metadata["tag_routing"] = {
                            "matched_deployment": deployment.get("model_name"),
                            "matched_via": match_result["matched_via"],
                            "matched_value": match_result["matched_value"],
                            "request_tags": request_tags or [],
                            "user_agent": user_agent,
                        }
            new_healthy_deployments: Final = [d for d, result in deployment_matches if result is not None]
            default_deployments: Final = [
                d for d, _ in deployment_matches if "default" in (d.get("litellm_params", {}).get("tags") or ())
            ]

            if len(new_healthy_deployments) == 0 and len(default_deployments) == 0:
                return _resolve_or_fail_open(
                    request_deployments,
                    (),
                    healthy_deployments,
                    excluded_set,
                    required_set,
                    inherited_excluded_set,
                    inherited_required_set,
                    routing_confirmed,
                    model,
                    request_tags,
                )

            if (
                len(new_healthy_deployments) == 0
                and positive_tags
                and _tag_known_to_group(ctx, model, positive_tags, routing_confirmed)
            ):
                return _resolve_or_fail_open(
                    request_deployments,
                    (),
                    healthy_deployments,
                    excluded_set,
                    required_set,
                    inherited_excluded_set,
                    inherited_required_set,
                    routing_confirmed,
                    model,
                    request_tags,
                )

            return new_healthy_deployments if len(new_healthy_deployments) > 0 else default_deployments

    # for Untagged requests use default deployments if set
    _default_deployments_with_tags: Final = [
        deployment
        for deployment in healthy_deployments
        if "default" in deployment.get("litellm_params", {}).get("tags", [])
    ]

    if len(_default_deployments_with_tags) > 0:
        return _default_deployments_with_tags

    # if no default deployment is found, return healthy_deployments
    verbose_logger.debug(
        "no tier found in metadata, returning healthy_deployments: %s",
        healthy_deployments,
    )
    return healthy_deployments


def _tags_in_metadata(metadata: object, key: str = "tags") -> list[str]:
    """
    Tags out of a metadata bucket the caller controls the shape of.

    A request can send its metadata (and its ``tags``) as anything the JSON body
    allowed, an unparsed string or null included, so any shape that is not a list
    of string tags carries no tags rather than raising.
    """
    typed_metadata: Final = as_str_mapping(metadata)
    if typed_metadata is None:
        return []
    tags: Final = typed_metadata.get(key)
    if isinstance(tags, str) or not isinstance(tags, Sequence):
        return []
    typed_tags: Final[Sequence[object]] = tags
    return [tag for tag in typed_tags if isinstance(tag, str)]


def get_tags_from_request_kwargs(
    request_kwargs: Mapping[str, object] | None = None,
    metadata_variable_name: str | None = None,
) -> list[str]:
    """
    Helper to get tags from request kwargs

    Args:
        request_kwargs: The request kwargs to get tags from
        metadata_variable_name: Which metadata dict holds proxy metadata; resolved
            from the kwargs when not pinned, so /v1/messages-shaped requests
            (``litellm_metadata``) read the same bucket the proxy wrote tags to

    Returns:
        List[str]: The tags from the request kwargs
    """
    if request_kwargs is None:
        return []
    resolved_variable_name: Final = metadata_variable_name or get_tag_metadata_variable_name_from_kwargs(request_kwargs)
    if resolved_variable_name in request_kwargs:
        return _tags_in_metadata(request_kwargs[resolved_variable_name])
    if "litellm_params" in request_kwargs:
        typed_litellm_params: Final = as_str_mapping(request_kwargs["litellm_params"])
        if typed_litellm_params is None:
            return []
        return _tags_in_metadata(typed_litellm_params.get(resolved_variable_name))
    return []


_get_tags_from_request_kwargs = get_tags_from_request_kwargs


def _carries_caller_tags(metadata: Mapping[str, object]) -> bool:
    if ROUTING_REQUEST_TAGS_METADATA_KEY in metadata:
        return bool(metadata[ROUTING_REQUEST_TAGS_METADATA_KEY])
    return "tags" in metadata


def get_tag_metadata_variable_name_from_kwargs(
    request_kwargs: Mapping[str, object],
) -> Literal["metadata", "litellm_metadata"]:
    metadata_variable_name: Final = get_metadata_variable_name_from_kwargs(request_kwargs)
    metadata: Final = as_str_mapping(request_kwargs.get("litellm_metadata"))
    legacy_metadata: Final = as_str_mapping(request_kwargs.get("metadata"))
    if (
        metadata_variable_name == "litellm_metadata"
        and metadata is not None
        and not _carries_caller_tags(metadata)
        and "inherited_tags" not in metadata
        and legacy_metadata is not None
        and "inherited_tags" in legacy_metadata
    ):
        return "metadata"
    return metadata_variable_name


def _request_metadata(request_kwargs: Mapping[str, object]) -> object:
    metadata_variable_name: Final = get_tag_metadata_variable_name_from_kwargs(request_kwargs)
    if metadata_variable_name in request_kwargs:
        return request_kwargs[metadata_variable_name]
    typed_litellm_params: Final = as_str_mapping(request_kwargs.get("litellm_params"))
    if typed_litellm_params is None:
        return None
    return typed_litellm_params.get(metadata_variable_name)


def get_routing_tags_from_request_kwargs(request_kwargs: Mapping[str, object]) -> Sequence[str]:
    return (
        _without_system_tags(
            without_baggage_mapped_tags(get_tags_from_request_kwargs(request_kwargs), _request_metadata(request_kwargs))
        )
        or ()
    )
