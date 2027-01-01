import json
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import partial, reduce
from itertools import accumulate, chain, groupby
from types import MappingProxyType
from typing import Final, TypeAlias

from pydantic import BaseModel, TypeAdapter, ValidationError

from litellm._logging import verbose_logger
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.llms.base_llm.guardrail_translation.utils import merge_returned_tools_into_request_tools, openai_tool_name
from litellm.responses.litellm_completion_transformation.custom_tools import custom_tool_grammar_suffix
from litellm.responses.litellm_completion_transformation.transformation import (
    NAMESPACE_DESCRIPTION_SEPARATOR,
    NAMESPACE_MEMBER_TYPES_WITH_CHAT_TOOLS,
    LiteLLMCompletionResponsesConfig,
)

Tool: TypeAlias = Mapping[str, object]
IndexedKey: TypeAlias = tuple[str, int]

_TOOL_ADAPTER: Final = TypeAdapter(dict[str, object])
_DEFAULT_FUNCTION_FIELDS: Final = (("strict", False), ("description", ""))
_CHAT_TOOL_TOP_LEVEL_KEYS: Final = frozenset({"type", "function"})
_CUSTOM_TOOL_KEYS: Final = frozenset({"type", "name", "description", "defer_loading", "allowed_callers"})
_MAX_SCORED_PAIRS: Final = 512
_MAX_ORDER_CHECKS: Final = 1 << 18


def _as_tool(value: object) -> Tool | None:
    candidate: Final = value.model_dump(exclude_unset=True) if isinstance(value, BaseModel) else value
    try:
        return _TOOL_ADAPTER.validate_python(candidate)
    except ValidationError:
        return None


def _validated_tools(values: Iterable[object]) -> tuple[Tool, ...]:
    validated: Final = tuple(map(_as_tool, values))
    dropped: Final = sum(tool is None for tool in validated)
    if dropped:
        verbose_logger.warning("Dropping %d guardrail-returned tools that are not objects", dropped)
    return tuple(tool for tool in validated if tool is not None)


def _has_chat_tool(member: Tool) -> bool:
    return member.get("type") in NAMESPACE_MEMBER_TYPES_WITH_CHAT_TOOLS


def _chat_tool_key(tool: Tool) -> str:
    tool_type: Final = str(tool.get("type") or "")
    function: Final = _as_tool(tool.get("function"))
    if function is not None:
        return f"{tool_type}:{function.get('name') or ''}"
    return f"{tool_type}:{tool.get('server_label') or tool.get('name') or ''}"


def _key_positions(keys: Sequence[str]) -> Mapping[str, tuple[int, ...]]:
    ordered: Final = sorted(range(len(keys)), key=keys.__getitem__)
    return MappingProxyType({key: tuple(positions) for key, positions in groupby(ordered, key=keys.__getitem__)})


def _positional_ordinals(positions: Mapping[str, tuple[int, ...]]) -> Mapping[int, int]:
    return {position: ordinal for ordinal, position in chain.from_iterable(map(enumerate, positions.values()))}


def _indexed_keys(keys: Sequence[str], positions: Mapping[str, tuple[int, ...]]) -> tuple[IndexedKey, ...]:
    ordinal_by_position: Final = _positional_ordinals(positions)
    return tuple((key, ordinal_by_position[position]) for position, key in enumerate(keys))


def _comparable(tool: Tool, *, with_description: bool) -> Tool:
    fields: Final = {key: value for key, value in tool.items() if value is not None and key != "function"}
    if "function" not in tool:
        return fields
    function: Final = {
        key: value
        for key, value in _function_fields(tool).items()
        if value is not None
        and (key, value) not in _DEFAULT_FUNCTION_FIELDS
        and (with_description or key != "description")
    }
    return {**fields, "function": function}


def _view(tool: Tool, *, with_description: bool) -> str:
    return json.dumps(_comparable(tool, with_description=with_description), sort_keys=True, default=str)


def _field_leaves(key: str, value: object) -> tuple[tuple[str, object], ...]:
    children: Final = as_str_mapping(value)
    if not children:
        return ((key, value),)
    return tuple((f"{key}.{child_key}", child) for child_key, child in children.items())


def _leaves(tool: Tool) -> Mapping[str, object]:
    return dict(chain.from_iterable(_field_leaves(key, value) for key, value in tool.items()))


def _difference(left: Tool, right: Tool) -> int:
    left_leaves: Final = _leaves(_comparable(left, with_description=True))
    right_leaves: Final = _leaves(_comparable(right, with_description=True))
    return sum(left_leaves.get(key) != right_leaves.get(key) for key in left_leaves.keys() | right_leaves.keys())


Anchor: TypeAlias = tuple[int, int]
OrderBreaks: TypeAlias = Callable[[int, int], int]
Distance: TypeAlias = Callable[[int, int], tuple[int, int, bool]]


def _order_breaks(
    anchors: Sequence[Anchor],
    guardrailed_positions: Sequence[int],
    flattened_positions: Sequence[int],
    kept: int,
    candidate: int,
) -> int:
    guardrailed_position: Final = guardrailed_positions[kept]
    flattened_position: Final = flattened_positions[candidate]
    return sum(
        (anchor_guardrailed < guardrailed_position) != (anchor_flattened < flattened_position)
        for anchor_guardrailed, anchor_flattened in anchors
    )


def _kept_distance(
    guardrailed: Sequence[Tool], originals: Sequence[Tool], order_breaks: OrderBreaks, kept: int, candidate: int
) -> tuple[int, int, bool]:
    return (
        _difference(guardrailed[kept], originals[candidate]),
        order_breaks(kept, candidate),
        candidate < kept,
    )


@dataclass(frozen=True, slots=True)
class _Owner:
    tool_type: str | None
    name: str | None
    namespace_description: str | None
    member_type: str | None


@dataclass(frozen=True, slots=True)
class _Source:
    owner: _Owner
    rebuildable: Tool | None


@dataclass(frozen=True, slots=True)
class _Match:
    ordinal: int
    rebuilt: bool


@dataclass(frozen=True, slots=True)
class _Resolution:
    pairs: tuple[tuple[int, _Match], ...] = ()
    passed: tuple[int, ...] = ()
    remaining: tuple[int, ...] = ()


def _paired(kept: Sequence[int], candidates: Sequence[int], *, rebuilt: bool) -> tuple[tuple[int, _Match], ...]:
    return tuple((index, _Match(ordinal, rebuilt)) for index, ordinal in zip(kept, candidates))


Pairs: TypeAlias = tuple[tuple[int, int], ...]


def _with_nearest(candidates: Sequence[int], distance: Distance, pairs: Pairs, index: int) -> Pairs:
    claimed: Final = frozenset(candidate for _, candidate in pairs)
    nearest: Final = min(
        (candidate for candidate in candidates if candidate not in claimed),
        key=lambda candidate: (distance(index, candidate), candidate),
    )
    return (*pairs, (index, nearest))


def _nearest_pairs(kept: Sequence[int], candidates: Sequence[int], distance: Distance) -> Pairs:
    no_pairs: Final[Pairs] = ()
    return reduce(partial(_with_nearest, candidates, distance), kept, no_pairs)


Claim: TypeAlias = Callable[[Sequence[int], Sequence[int]], tuple[int, ...]]


def _nearest_claim(distance: Distance, kept: Sequence[int], candidates: Sequence[int]) -> tuple[int, ...]:
    return tuple(sorted(candidate for _, candidate in _nearest_pairs(kept, candidates, distance)))


def _ordered_claim(kept: Sequence[int], candidates: Sequence[int]) -> tuple[int, ...]:
    return tuple(candidates[: len(kept)])


def _class_resolution(
    kept: tuple[int, ...], candidates: tuple[int, ...], sources: Sequence[_Source], claim: Claim
) -> _Resolution | None:
    if not kept or len(kept) >= len(candidates):
        return _Resolution(
            pairs=_paired(kept, candidates, rebuilt=False),
            passed=kept[len(candidates) :],
            remaining=candidates[len(kept) :],
        )
    if any(sources[candidate].owner != sources[candidates[0]].owner for candidate in candidates):
        return None
    rebuilt: Final = any(
        sources[candidate].rebuildable != sources[candidates[0]].rebuildable for candidate in candidates
    )
    claimed: Final = claim(kept, candidates)
    taken: Final = frozenset(claimed)
    return _Resolution(
        pairs=_paired(kept, claimed, rebuilt=rebuilt),
        remaining=tuple(candidate for candidate in candidates if candidate not in taken),
    )


def _classes(tools: Sequence[Tool], indexes: Sequence[int], *, with_description: bool) -> Mapping[str, tuple[int, ...]]:
    views: Final = tuple(_view(tools[index], with_description=with_description) for index in indexes)
    return MappingProxyType(
        {view: tuple(map(indexes.__getitem__, positions)) for view, positions in _key_positions(views).items()}
    )


def _round(
    originals: Sequence[Tool],
    guardrailed: Sequence[Tool],
    sources: Sequence[_Source],
    previous: _Resolution,
    claim: Claim,
    *,
    with_description: bool,
) -> _Resolution | None:
    candidate_classes: Final = _classes(originals, previous.remaining, with_description=with_description)
    kept_classes: Final = _classes(guardrailed, previous.passed, with_description=with_description)
    resolved: Final = tuple(
        _class_resolution(kept, candidate_classes.get(view, ()), sources, claim) for view, kept in kept_classes.items()
    )
    if any(resolution is None for resolution in resolved):
        return None
    results: Final = tuple(resolution for resolution in resolved if resolution is not None)
    unclaimed: Final = (candidates for view, candidates in candidate_classes.items() if view not in kept_classes)
    return _Resolution(
        pairs=(*previous.pairs, *chain.from_iterable(result.pairs for result in results)),
        passed=tuple(sorted(chain.from_iterable(result.passed for result in results))),
        remaining=tuple(sorted(chain(chain.from_iterable(result.remaining for result in results), *unclaimed))),
    )


def _content_matches(
    originals: Sequence[Tool],
    guardrailed: Sequence[Tool],
    sources: Sequence[_Source],
    claim: Claim,
) -> tuple[_Match | None, ...] | None:
    start: Final = _Resolution(passed=tuple(range(len(guardrailed))), remaining=tuple(range(len(originals))))
    exact: Final = _round(originals, guardrailed, sources, start, claim, with_description=True)
    if exact is None:
        return None
    loose: Final = _round(originals, guardrailed, sources, exact, claim, with_description=False)
    if loose is None:
        return None
    leftover: Final = _class_resolution(loose.passed, loose.remaining, sources, claim)
    if leftover is None:
        return None
    match_by_index: Final = MappingProxyType(dict(chain(loose.pairs, leftover.pairs)))
    return tuple(map(match_by_index.get, range(len(guardrailed))))


def _positioned_matches(
    flattened: Sequence[Tool],
    guardrailed: Sequence[Tool],
    flattened_positions: Sequence[int],
    guardrailed_positions: Sequence[int],
    sources: Sequence[_Source],
    anchors: Sequence[Anchor],
    *,
    scored: bool,
) -> tuple[tuple[int, _Match], ...] | None:
    originals: Final = tuple(map(flattened.__getitem__, flattened_positions))
    kept_tools: Final = tuple(map(guardrailed.__getitem__, guardrailed_positions))
    order_breaks: Final = partial(_order_breaks, anchors, guardrailed_positions, flattened_positions)
    claim: Final[Claim] = (
        partial(_nearest_claim, partial(_kept_distance, kept_tools, originals, order_breaks))
        if scored
        else _ordered_claim
    )
    matches: Final = _content_matches(
        originals, kept_tools, tuple(map(sources.__getitem__, flattened_positions)), claim
    )
    if matches is None:
        return None
    unmatched: Final = tuple(position for position, match in zip(guardrailed_positions, matches) if match is None)
    added: Final = MappingProxyType(
        {
            position: _Match(len(flattened_positions) + offset, rebuilt=False)
            for offset, position in enumerate(unmatched)
        }
    )
    return tuple(
        (position, added[position] if match is None else match)
        for position, match in zip(guardrailed_positions, matches)
    )


def _keys_within_budget(
    shared: Sequence[tuple[str, tuple[int, ...]]],
    flattened_positions: Mapping[str, tuple[int, ...]],
    anchor_count: int,
) -> frozenset[str]:
    by_cost: Final = tuple(sorted(shared, key=lambda group: len(group[1]) * len(flattened_positions[group[0]])))
    totals: Final = accumulate(len(kept) * len(flattened_positions[key]) for key, kept in by_cost)
    return frozenset(
        key
        for (key, _), total in zip(by_cost, totals, strict=True)
        if total <= _MAX_SCORED_PAIRS and total * anchor_count <= _MAX_ORDER_CHECKS
    )


@dataclass(frozen=True, slots=True)
class _GuardrailedKeys:
    keys: tuple[IndexedKey, ...]
    rebuilt: frozenset[IndexedKey]


def _guardrailed_keys(
    flattened: Sequence[Tool],
    flattened_positions: Mapping[str, tuple[int, ...]],
    guardrailed: Sequence[Tool],
    sources: Sequence[_Source],
) -> _GuardrailedKeys | None:
    keys: Final = tuple(map(_chat_tool_key, guardrailed))
    positions: Final = _key_positions(keys)
    anchors: Final = tuple(
        (kept[0], flattened_positions[key][0])
        for key, kept in positions.items()
        if len(kept) == 1 and len(flattened_positions.get(key, ())) == 1
    )
    shared: Final = tuple((key, kept) for key, kept in positions.items() if len(flattened_positions.get(key, ())) > 1)
    scored_keys: Final = _keys_within_budget(shared, flattened_positions, len(anchors))
    realigned: Final = tuple(
        _positioned_matches(
            flattened,
            guardrailed,
            flattened_positions[key],
            kept,
            sources,
            anchors,
            scored=key in scored_keys,
        )
        for key, kept in shared
    )
    if any(group is None for group in realigned):
        return None
    matches: Final = tuple(chain.from_iterable(group for group in realigned if group))
    ordinal_by_position: Final = {
        **_positional_ordinals(positions),
        **{position: match.ordinal for position, match in matches},
    }
    indexed: Final = tuple((key, ordinal_by_position[position]) for position, key in enumerate(keys))
    return _GuardrailedKeys(
        keys=indexed, rebuilt=frozenset(indexed[position] for position, match in matches if match.rebuilt)
    )


def _namespace_members(namespace: Tool) -> tuple[Tool, ...]:
    members: Final = namespace.get("tools")
    if not isinstance(members, Sequence) or isinstance(members, (str, bytes)):
        return ()
    return tuple(member for member in map(_as_tool, members) if member is not None)


def _namespace_description(namespace: Tool) -> str:
    return str(namespace.get("description") or "")


def _function_fields(tool: Tool) -> Tool:
    function: Final = _as_tool(tool.get("function"))
    return function if function is not None else MappingProxyType({})


def _member_description(key: str, value: object, namespace_description: str, suffix: str) -> object:
    if key != "description" or not isinstance(value, str):
        return value
    if value == namespace_description:
        return ""
    prefix: Final = f"{namespace_description}{NAMESPACE_DESCRIPTION_SEPARATOR}" if namespace_description else ""
    return value.replace(prefix, "", 1).replace(suffix, "", 1)


def _rebuilt_member(member: Tool, flattened: Tool, guardrailed: Tool, namespace_description: str) -> Tool:
    flattened_function: Final = _function_fields(flattened)
    suffix: Final = custom_tool_grammar_suffix(member.get("format")) if member.get("type") == "custom" else ""
    changed_function: Final = MappingProxyType(
        {
            key: _member_description(key, value, namespace_description, suffix)
            for key, value in _function_fields(guardrailed).items()
            if flattened_function.get(key) != value
        }
    )
    changed_extras: Final = MappingProxyType(
        {
            key: value
            for key, value in guardrailed.items()
            if key not in _CHAT_TOOL_TOP_LEVEL_KEYS and flattened.get(key) != value
        }
    )
    return {**member, **changed_extras, **changed_function}


def _rebuilt_flattened_members(
    flattened_members: Sequence[Tool],
    flattened_group: Sequence[Tool],
    group_keys: Sequence[IndexedKey],
    guardrailed_by_key: Mapping[IndexedKey, Tool],
    namespace_description: str,
) -> tuple[Tool | None, ...]:
    return tuple(
        None
        if key not in guardrailed_by_key
        else member
        if guardrailed_by_key[key] == flattened
        else _rebuilt_member(member, flattened, guardrailed_by_key[key], namespace_description)
        for member, flattened, key in zip(flattened_members, flattened_group, group_keys)
    )


def _rebuilt_namespace(
    original: Tool,
    members: Sequence[Tool],
    flattened_group: Sequence[Tool],
    group_keys: Sequence[IndexedKey],
    guardrailed_by_key: Mapping[IndexedKey, Tool],
) -> tuple[Tool, ...]:
    namespace_description: Final = _namespace_description(original)
    rebuilt_flattened: Final = iter(
        _rebuilt_flattened_members(
            tuple(member for member in members if _has_chat_tool(member)),
            flattened_group,
            group_keys,
            guardrailed_by_key,
            namespace_description,
        )
    )
    rebuilt_members: Final = tuple(
        rebuilt
        for rebuilt in (next(rebuilt_flattened) if _has_chat_tool(member) else member for member in members)
        if rebuilt is not None
    )
    if not rebuilt_members:
        return ()
    return ({**original, "tools": list(rebuilt_members)},)


def _rebuilt_custom_tool(original: Tool, flattened: Tool, guardrailed: Tool, converted: Tool) -> Tool | None:
    function: Final = _function_fields(guardrailed)
    edits_schema: Final = bool(function.get("strict")) or (
        function.get("parameters") not in (None, _function_fields(flattened).get("parameters"))
    )
    fits_custom_tool: Final = not edits_schema and converted.keys() <= _CUSTOM_TOOL_KEYS | {"parameters", "strict"}
    suffix: Final = custom_tool_grammar_suffix(original.get("format"))
    description: Final = str(converted.get("description") or "")
    if original.get("type") != "custom" or not fits_custom_tool:
        return None
    replaced_keys: Final = flattened.keys() | (() if suffix in description else ("format",))
    return {
        **{key: value for key, value in original.items() if key not in replaced_keys},
        **{key: value for key, value in converted.items() if key in _CUSTOM_TOOL_KEYS},
        "type": "custom",
        "description": _member_description("description", description, prefix="", suffix=suffix),
    }


def _merged_original(
    original: Tool,
    flattened_group: Sequence[Tool],
    group_keys: Sequence[IndexedKey],
    guardrailed_by_key: Mapping[IndexedKey, Tool],
    rebuilt_keys: frozenset[IndexedKey],
) -> tuple[Tool, ...]:
    if not group_keys:
        return (original,)
    guardrailed_group: Final = tuple(guardrailed_by_key[key] for key in group_keys if key in guardrailed_by_key)
    if guardrailed_group == tuple(flattened_group) and rebuilt_keys.isdisjoint(group_keys):
        return (original,)
    members: Final = _namespace_members(original) if original.get("type") == "namespace" else ()
    if members and sum(map(_has_chat_tool, members)) == len(flattened_group):
        return _rebuilt_namespace(original, members, flattened_group, group_keys, guardrailed_by_key)
    if not guardrailed_group:
        return ()
    converted: Final = tuple(
        LiteLLMCompletionResponsesConfig.transform_chat_completion_tool_params_to_responses_api_tools(guardrailed_group)
    )
    custom_tool: Final = _rebuilt_custom_tool(original, flattened_group[0], guardrailed_group[0], converted[0])
    return converted if custom_tool is None else (custom_tool,)


def _rebuilds_from_chat_tools(original: Tool, group: Sequence[Tool]) -> bool:
    return original.get("type") == "function" or tuple(group) == (original,)


def _text(value: object) -> str | None:
    return value if isinstance(value, str) else None


def _member_types(original: Tool, group_size: int) -> tuple[str | None, ...]:
    member_types: Final = (
        tuple(_text(member.get("type")) for member in _namespace_members(original) if _has_chat_tool(member))
        if original.get("type") == "namespace"
        else ()
    )
    return member_types if len(member_types) == group_size else (None,) * group_size


def _source(original: Tool, group: Sequence[Tool], member_type: str | None) -> _Source:
    rebuildable: Final = original if _rebuilds_from_chat_tools(original, group) else None
    namespace_description: Final = _namespace_description(original) if original.get("type") == "namespace" else None
    owner: Final = _Owner(_text(original.get("type")), _text(original.get("name")), namespace_description, member_type)
    return _Source(owner=owner, rebuildable=rebuildable)


def _sources(original_tools: Sequence[Tool], flattened_groups: Sequence[Sequence[Tool]]) -> tuple[_Source, ...]:
    return tuple(
        chain.from_iterable(
            (_source(original, group, member_type) for member_type in _member_types(original, len(group)))
            for original, group in zip(original_tools, flattened_groups)
        )
    )


def merge_guardrailed_tools(
    original_tools: Sequence[Tool],
    flattened_groups: Sequence[Sequence[Tool]],
    guardrailed_tools: Iterable[object],
) -> tuple[Tool, ...] | None:
    guardrailed: Final = _validated_tools(guardrailed_tools)
    flattened: Final = tuple(chain.from_iterable(flattened_groups))
    flattened_names: Final = tuple(map(_chat_tool_key, flattened))
    flattened_positions: Final = _key_positions(flattened_names)
    flattened_keys: Final = _indexed_keys(flattened_names, flattened_positions)
    realigned: Final = _guardrailed_keys(
        flattened, flattened_positions, guardrailed, _sources(original_tools, flattened_groups)
    )
    if realigned is None:
        return None
    guardrailed_keys: Final = realigned.keys
    guardrailed_by_key: Final = MappingProxyType(dict(zip(guardrailed_keys, guardrailed)))
    group_ends: Final = tuple(accumulate(len(group) for group in flattened_groups))
    group_key_slices: Final = tuple(
        flattened_keys[end - len(group) : end] for group, end in zip(flattened_groups, group_ends)
    )
    merged_originals: Final = chain.from_iterable(
        _merged_original(original, group, group_keys, guardrailed_by_key, realigned.rebuilt)
        for original, group, group_keys in zip(original_tools, flattened_groups, group_key_slices)
    )
    owned_keys: Final = frozenset(flattened_keys)
    appended: Final = LiteLLMCompletionResponsesConfig.transform_chat_completion_tool_params_to_responses_api_tools(
        tuple(tool for key, tool in zip(guardrailed_keys, guardrailed) if key not in owned_keys)
    )
    return tuple(chain(merged_originals, appended))


def append_returned_tools(
    original_tools: Sequence[Tool],
    flattened_groups: Sequence[Sequence[Tool]],
    returned_tools: Iterable[object],
) -> tuple[Tool, ...]:
    request_chat_tools: Final = tuple(chain.from_iterable(flattened_groups))
    additions: Final = merge_returned_tools_into_request_tools(
        request_tools=request_chat_tools, returned_tools=_validated_tools(returned_tools), tool_name=openai_tool_name
    )[len(request_chat_tools) :]
    return (
        *original_tools,
        *LiteLLMCompletionResponsesConfig.transform_chat_completion_tool_params_to_responses_api_tools(additions),
    )
