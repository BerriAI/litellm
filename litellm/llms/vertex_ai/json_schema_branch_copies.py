import json
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import reduce
from itertools import accumulate, chain, groupby, islice, pairwise, repeat, takewhile
from types import MappingProxyType
from typing import Final, TypeVar
from urllib.parse import unquote

from pydantic import JsonValue

from litellm._logging import verbose_logger
from litellm.constants import DEFAULT_MAX_RECURSE_DEPTH

_JSON_SCHEMA_HOIST_BUDGET: Final = 65_536
_JSON_SCHEMA_SEARCH_BUDGET: Final = 4_096
_MAX_JSON_SCHEMA_HOISTS_PER_PATH: Final = 6
_GEMINI_MAX_JSON_SCHEMA_DEPTH: Final = 48
_MAX_JSON_SCHEMA_REWRITE_DEPTH: Final = min(DEFAULT_MAX_RECURSE_DEPTH, _GEMINI_MAX_JSON_SCHEMA_DEPTH)
_DEFINITIONS_KEYWORDS: Final = frozenset({"$defs", "definitions"})
_ALTERNATIVES_KEYWORDS: Final = ("anyOf", "any_of", "oneOf")
_ALTERNATIVES_KEYWORDS_SET: Final = frozenset(_ALTERNATIVES_KEYWORDS)
_BRANCH_KEYWORDS: Final = frozenset({*_ALTERNATIVES_KEYWORDS, "allOf"})
_SUBSCHEMA_MAP_KEYWORDS: Final = frozenset({"properties"}) | _DEFINITIONS_KEYWORDS
_SUBSCHEMA_LIST_KEYWORDS: Final = _BRANCH_KEYWORDS | {"prefixItems", "items"}
_SUBSCHEMA_KEYWORDS: Final = frozenset({"items", "additionalProperties"})
_JSON_SCHEMA_IDENTIFIER_KEYWORDS: Final = frozenset({"$id", "$anchor"})
_ANNOTATION_KEYWORDS: Final = frozenset(
    {"$comment", "$schema", "default", "deprecated", "description", "examples", "readOnly", "title", "writeOnly"}
)
_KEYWORDS_GEMINI_ENFORCES: Final = frozenset(
    {
        "$defs",
        "$ref",
        "additionalProperties",
        "anyOf",
        "any_of",
        "definitions",
        "enum",
        "format",
        "items",
        "maxItems",
        "maximum",
        "minItems",
        "minimum",
        "nullable",
        "oneOf",
        "prefixItems",
        "properties",
        "propertyOrdering",
        "property_ordering",
        "required",
        "type",
    }
)
_COPYABLE_KEYWORDS: Final = _KEYWORDS_GEMINI_ENFORCES | _ANNOTATION_KEYWORDS
_NODE_KEYWORDS: Final = _COPYABLE_KEYWORDS | {"allOf"}
_BRANCH_KEYWORDS_THE_COPY_KEEPS: Final = frozenset(
    {
        "$comment",
        "$defs",
        "$ref",
        "additionalProperties",
        "allOf",
        "anyOf",
        "any_of",
        "default",
        "definitions",
        "deprecated",
        "description",
        "examples",
        "nullable",
        "oneOf",
        "properties",
        "propertyOrdering",
        "property_ordering",
        "readOnly",
        "required",
        "title",
        "type",
        "writeOnly",
    }
)
_EMPTY_SCHEMA: Final[Mapping[str, JsonValue]] = MappingProxyType({})
_NO_NAMES: Final[frozenset[str]] = frozenset()
_ENUM_AND_TYPE: Final = frozenset({"enum", "type"})
_JsonSchemaChild = TypeVar("_JsonSchemaChild")


@dataclass(frozen=True, slots=True)
class _HoistBudget:
    search: int
    copies: int


@dataclass(frozen=True, slots=True)
class _DeclaredJsonSchema:
    schema: JsonValue
    budget_left: _HoistBudget


@dataclass(frozen=True, slots=True)
class _JsonSchemaRewrite:
    root: Mapping[str, JsonValue]
    referenced_definitions: frozenset[int]
    pin_copy: Callable[[JsonValue], JsonValue]
    definitions_holding_ignored_values: frozenset[int]
    declared_by_every_user: Mapping[int, frozenset[str]]


@dataclass(frozen=True, slots=True)
class _DefinitionsReached:
    ids: frozenset[int]
    frontier: tuple[Mapping[str, JsonValue], ...]


@dataclass(frozen=True, slots=True)
class _JsonSchemaBranch:
    schema: Mapping[str, JsonValue]
    parent: int
    group: str
    refs_on_path: frozenset[str]


@dataclass(frozen=True, slots=True)
class _JsonSchemaBranchLevel:
    branches: tuple[_JsonSchemaBranch, ...]
    entries_examined: int
    entries_left: int


@dataclass(frozen=True, slots=True)
class _NamesBelow:
    defined: frozenset[str]
    conjoined: frozenset[str]


@dataclass(frozen=True, slots=True)
class _MergedDefinition:
    definition: JsonValue
    size: int
    wider_than_the_schema: bool
    varies: bool


def _names_defined_in(schema: Mapping[str, JsonValue], names: frozenset[str]) -> frozenset[str]:
    properties: Final = schema.get("properties")
    if not isinstance(properties, dict):
        return frozenset()
    return frozenset(name for name in names if isinstance(properties.get(name), dict))


def _type_excludes_objects(declared_type: JsonValue) -> bool:
    match declared_type:
        case str() as json_type:
            return json_type.lower() != "object"
        case list() as json_types:
            return "object" not in (json_type.lower() for json_type in json_types if isinstance(json_type, str))
        case _:
            return False


def _excludes_objects(schema: Mapping[str, JsonValue]) -> bool:
    all_of: Final = schema.get("allOf")
    arms: Final = all_of if isinstance(all_of, list) else ()
    return _type_excludes_objects(schema.get("type")) or any(
        isinstance(arm, dict) and _type_excludes_objects(arm.get("type")) for arm in arms
    )


def _branch_group_count(schema: Mapping[str, JsonValue]) -> int:
    all_of: Final = schema.get("allOf")
    alternative_lists: Final = sum(isinstance(schema.get(keyword), list) for keyword in _ALTERNATIVES_KEYWORDS)
    return alternative_lists + (len(all_of) if isinstance(all_of, list) else 0) + isinstance(schema.get("$ref"), str)


def _json_schema_branch_entries(schema: Mapping[str, JsonValue]) -> Iterator[tuple[str, JsonValue]]:
    alternatives: Final = (
        zip(repeat(keyword), entries)
        for keyword in _ALTERNATIVES_KEYWORDS
        if isinstance(entries := schema.get(keyword), list)
    )
    all_of: Final = schema.get("allOf")
    each_required: Final = enumerate(all_of if isinstance(all_of, list) else ())
    return chain(chain.from_iterable(alternatives), ((f"allOf/{index}", entry) for index, entry in each_required))


def _local_ref_target(ref: str, root: Mapping[str, JsonValue]) -> JsonValue:
    match unquote(ref).split("/"):
        case ["#", "$defs" | "definitions" as defs_keyword, name]:
            definitions: Final = root.get(defs_keyword)
            unescaped: Final = name.replace("~1", "/").replace("~0", "~")
            target: Final = definitions.get(unescaped) if isinstance(definitions, dict) else None
            return target if isinstance(target, dict) else None
        case _:
            return None


def _json_schema_branch_children(
    branch: _JsonSchemaBranch, root: Mapping[str, JsonValue]
) -> Iterator[tuple[str, JsonValue, frozenset[str]]]:
    if _excludes_objects(branch.schema):
        return iter(())
    entries: Final = (
        (group, entry, branch.refs_on_path) for group, entry in _json_schema_branch_entries(branch.schema)
    )
    ref: Final = branch.schema.get("$ref")
    if not isinstance(ref, str) or ref in branch.refs_on_path:
        return entries
    return chain(entries, (("$ref", _local_ref_target(ref, root), branch.refs_on_path | {ref}),))


def _next_json_schema_branch_level(
    level: _JsonSchemaBranchLevel, root: Mapping[str, JsonValue]
) -> _JsonSchemaBranchLevel:
    children: Final = chain.from_iterable(
        zip(repeat(parent), _json_schema_branch_children(branch, root)) for parent, branch in enumerate(level.branches)
    )
    entries: Final = tuple(islice(children, level.entries_left))
    return _JsonSchemaBranchLevel(
        tuple(
            _JsonSchemaBranch(entry if isinstance(entry, dict) else _EMPTY_SCHEMA, parent, group, refs_on_path)
            for parent, (group, entry, refs_on_path) in entries
        ),
        len(entries),
        level.entries_left - len(entries),
    )


def _json_schema_branch_levels(
    schema: Mapping[str, JsonValue], root: Mapping[str, JsonValue], entry_limit: int
) -> tuple[_JsonSchemaBranchLevel, ...]:
    def next_level(level: _JsonSchemaBranchLevel, _: None) -> _JsonSchemaBranchLevel:
        return _next_json_schema_branch_level(level, root)

    node: Final = _JsonSchemaBranchLevel((_JsonSchemaBranch(schema, -1, "", frozenset()),), 0, entry_limit)
    deeper: Final = takewhile(
        lambda level: level.entries_examined > 0,
        islice(accumulate(repeat(None), next_level, initial=node), 1, DEFAULT_MAX_RECURSE_DEPTH + 1),
    )
    return (node, *deeper)


def _names_covered_by(branch: _JsonSchemaBranch, names: frozenset[str]) -> frozenset[str]:
    ref: Final = branch.schema.get("$ref")
    if _excludes_objects(branch.schema) or (isinstance(ref, str) and ref in branch.refs_on_path):
        return names
    return _names_defined_in(branch.schema, names)


def _group_key(item: tuple[_JsonSchemaBranch, object]) -> tuple[int, str]:
    return item[0].parent, item[0].group


def _names_covered_by_parent(
    level: _JsonSchemaBranchLevel, covered: Sequence[frozenset[str]]
) -> Mapping[int, frozenset[str]]:
    groups: Final = groupby(sorted(zip(level.branches, covered), key=_group_key), key=_group_key)
    covered_by_group: Final = tuple(
        (parent, reduce(lambda left, right: left & right, (names for _, names in members)))
        for (parent, _), members in groups
    )
    return {
        parent: reduce(lambda left, right: left | right, (names for _, names in members))
        for parent, members in groupby(covered_by_group, key=lambda item: item[0])
    }


def _covered_names(levels: Sequence[_JsonSchemaBranchLevel], names: frozenset[str]) -> frozenset[str]:
    def covered_above(
        covered: tuple[frozenset[str], ...], pair: tuple[_JsonSchemaBranchLevel, _JsonSchemaBranchLevel]
    ) -> tuple[frozenset[str], ...]:
        upper, lower = pair
        by_parent: Final = _names_covered_by_parent(lower, covered)
        return tuple(
            _names_covered_by(branch, names) | by_parent.get(index, _NO_NAMES)
            for index, branch in enumerate(upper.branches)
        )

    deepest: Final = tuple(_names_covered_by(branch, names) for branch in levels[-1].branches)
    return reduce(covered_above, reversed(tuple(pairwise(levels))), deepest)[0]


def _union(name_sets: Iterable[frozenset[str]]) -> frozenset[str]:
    return frozenset(chain.from_iterable(name_sets))


def _group_names_below(members: Sequence[_NamesBelow]) -> _NamesBelow:
    return _NamesBelow(_union(member.defined for member in members), _union(member.conjoined for member in members))


def _names_below_each_group(
    level: _JsonSchemaBranchLevel, below: Sequence[_NamesBelow]
) -> Mapping[int, tuple[_NamesBelow, ...]]:
    groups: Final = groupby(sorted(zip(level.branches, below), key=_group_key), key=_group_key)
    by_group: Final = tuple(
        (parent, _group_names_below(tuple(names for _, names in members))) for (parent, _), members in groups
    )
    return {
        parent: tuple(names for _, names in members) for parent, members in groupby(by_group, key=lambda item: item[0])
    }


def _names_below(branch: _JsonSchemaBranch, groups: Sequence[_NamesBelow], names: frozenset[str]) -> _NamesBelow:
    here: Final = _NO_NAMES if _excludes_objects(branch.schema) else _names_defined_in(branch.schema, names)
    below: Final = _union(group.defined for group in groups)
    in_several_groups: Final = frozenset(name for name in below if sum(name in group.defined for group in groups) > 1)
    return _NamesBelow(here | below, _union(group.conjoined for group in groups) | (here & below) | in_several_groups)


def _conjoined_names(levels: Sequence[_JsonSchemaBranchLevel], names: frozenset[str]) -> frozenset[str]:
    def below_upper(
        below: tuple[_NamesBelow, ...], pair: tuple[_JsonSchemaBranchLevel, _JsonSchemaBranchLevel]
    ) -> tuple[_NamesBelow, ...]:
        upper, lower = pair
        by_parent: Final = _names_below_each_group(lower, below)
        return tuple(
            _names_below(branch, by_parent.get(index, ()), names) for index, branch in enumerate(upper.branches)
        )

    deepest: Final = tuple(_names_below(branch, (), names) for branch in levels[-1].branches)
    return reduce(below_upper, reversed(tuple(pairwise(levels))), deepest)[0].conjoined


def _branch_property_definitions(
    branches: Iterable[_JsonSchemaBranch], names: frozenset[str]
) -> Iterator[tuple[str, JsonValue]]:
    for branch in branches:
        if not _excludes_objects(branch.schema) and isinstance(properties := branch.schema.get("properties"), dict):
            yield from ((name, properties[name]) for name in _names_defined_in(branch.schema, names))


def _gemini_enforces_enum_value(value: JsonValue) -> bool:
    return isinstance(value, (str, int, float)) and not isinstance(value, bool)


def _holds_values_gemini_ignores(schema: Mapping[str, JsonValue]) -> bool:
    enum: Final = schema.get("enum")
    ignored_union: Final = (
        "type" in schema
        and not _ALTERNATIVES_KEYWORDS_SET.isdisjoint(schema)
        and not _missing_required_names(schema, _NO_NAMES)
    )
    unenforced_enum: Final = isinstance(enum, list) and not all(map(_gemini_enforces_enum_value, enum))
    return not frozenset(schema) <= _COPYABLE_KEYWORDS or ignored_union or unenforced_enum


def _holds_values_gemini_ignores_inline(schema: Mapping[str, JsonValue]) -> bool:
    return any(map(_holds_values_gemini_ignores, (schema, *_nested_subschemas(schema))))


def _refs_in(schema: Mapping[str, JsonValue]) -> Iterator[str]:
    refs: Final = (subschema.get("$ref") for subschema in (schema, *_nested_subschemas(schema)))
    return (ref for ref in refs if isinstance(ref, str))


def _pins_values_gemini_ignores(definition: JsonValue, rewrite: _JsonSchemaRewrite) -> bool:
    if not isinstance(definition, dict):
        return False
    targets: Final = tuple(_local_ref_target(ref, rewrite.root) for ref in _refs_in(definition))
    return (
        _holds_values_gemini_ignores_inline(definition)
        or None in targets
        or any(id(target) in rewrite.definitions_holding_ignored_values for target in targets)
    )


def _definitions_of(root: Mapping[str, JsonValue]) -> tuple[Mapping[str, JsonValue], ...]:
    holders: Final = (root.get(keyword) for keyword in _DEFINITIONS_KEYWORDS)
    entries: Final = chain.from_iterable(holder.values() for holder in holders if isinstance(holder, dict))
    return tuple(entry for entry in entries if isinstance(entry, dict))


def _definitions_holding_ignored_values(root: Mapping[str, JsonValue]) -> frozenset[int]:
    definitions: Final = _definitions_of(root)
    edges: Final = MappingProxyType(
        {id(definition): tuple(map(id, _ref_targets((definition,), root))) for definition in definitions}
    )
    direct: Final = frozenset(
        id(definition) for definition in definitions if _holds_values_gemini_ignores_inline(definition)
    )

    def spread(holding: frozenset[int], _: None) -> frozenset[int]:
        return holding | frozenset(key for key, targets in edges.items() if not holding.isdisjoint(targets))

    steps: Final = accumulate(repeat(None, len(definitions)), spread, initial=direct)
    return reduce(lambda _, step: step, steps, direct)


def _single_value_enum(definition: JsonValue) -> bool:
    return (
        isinstance(definition, dict)
        and frozenset(definition) <= _ENUM_AND_TYPE
        and isinstance(enum := definition.get("enum"), list)
        and len(enum) == 1
    )


def _enum_value(single: Mapping[str, JsonValue]) -> JsonValue:
    enum: Final = single.get("enum")
    return enum[0] if isinstance(enum, list) and enum else None


def _one_enum(definitions: Sequence[JsonValue]) -> JsonValue:
    singles: Final = tuple(definition for definition in definitions if isinstance(definition, dict))
    declared_types: Final = frozenset(json.dumps(single.get("type"), default=str) for single in singles)
    if len(singles) != len(definitions) or not all(map(_single_value_enum, singles)) or len(declared_types) != 1:
        return {"anyOf": list(definitions)}
    values: Final = [_enum_value(single) for single in singles]
    declared_type: Final = singles[0].get("type")
    return {"enum": values} if declared_type is None else {"enum": values, "type": declared_type}


def _merged_definition(
    definitions: Sequence[JsonValue], rewrite: _JsonSchemaRewrite, *, conjoined: bool
) -> _MergedDefinition:
    distinct: Final = {id(definition): definition for definition in definitions}
    as_enums: Final = map(rewrite.pin_copy, distinct.values())
    by_content: Final = {json.dumps(definition, sort_keys=True, default=str): definition for definition in as_enums}
    unique: Final = tuple(by_content.values())
    return _MergedDefinition(
        unique[0] if len(unique) == 1 else _one_enum(unique),
        sum(map(len, by_content)),
        (len(unique) > 1 and conjoined)
        or any(_pins_values_gemini_ignores(definition, rewrite) for definition in unique),
        len(unique) > 1,
    )


def _names_defined_here(branch: _JsonSchemaBranch, names: frozenset[str]) -> frozenset[str]:
    return _NO_NAMES if _excludes_objects(branch.schema) else _names_defined_in(branch.schema, names)


def _names_each_branch_reaches(
    levels: Sequence[_JsonSchemaBranchLevel], names: frozenset[str]
) -> tuple[frozenset[str], ...]:
    def reached_above(
        below: tuple[frozenset[str], ...], pair: tuple[_JsonSchemaBranchLevel, _JsonSchemaBranchLevel]
    ) -> tuple[frozenset[str], ...]:
        upper, lower = pair
        by_parent: Final = {
            parent: _union(reached for _, reached in members)
            for parent, members in groupby(
                sorted(zip((branch.parent for branch in lower.branches), below), key=lambda item: item[0]),
                key=lambda item: item[0],
            )
        }
        return tuple(
            _names_defined_here(branch, names) | by_parent.get(index, _NO_NAMES)
            for index, branch in enumerate(upper.branches)
        )

    deepest: Final = tuple(_names_defined_here(branch, names) for branch in levels[-1].branches)
    return reduce(reached_above, reversed(tuple(pairwise(levels[1:]))), deepest)


def _narrowed_declared_names(schema: Mapping[str, JsonValue], branches: Iterable[_JsonSchemaBranch]) -> frozenset[str]:
    declared: Final = schema.get("properties")
    if not isinstance(declared, dict):
        return _NO_NAMES
    own: Final = {name: json.dumps(definition, sort_keys=True, default=str) for name, definition in declared.items()}
    return frozenset(
        name
        for name, definition in _branch_property_definitions(branches, frozenset(own))
        if json.dumps(definition, sort_keys=True, default=str) != own[name]
    )


def _names_varying_together(levels: Sequence[_JsonSchemaBranchLevel], varying: frozenset[str]) -> frozenset[str]:
    if len(varying) < 2:
        return _NO_NAMES
    return _union(reached for reached in _names_each_branch_reaches(levels, varying) if len(reached) > 1)


def _allows_any_extra_property(schema: Mapping[str, JsonValue]) -> bool:
    return schema.get("additionalProperties", True) in (True, {})


def _names_declared_by(schema: Mapping[str, JsonValue]) -> frozenset[str]:
    properties: Final = schema.get("properties")
    return frozenset(properties) if isinstance(properties, dict) else _NO_NAMES


def _missing_required_names(schema: Mapping[str, JsonValue], declared_above: frozenset[str]) -> tuple[str, ...]:
    required: Final = schema.get("required")
    declared: Final = schema.get("properties", {})
    if "$ref" in schema or _excludes_objects(schema) or not _allows_any_extra_property(schema):
        return ()
    if not isinstance(required, list) or not isinstance(declared, dict):
        return ()
    declared_names: Final = declared_above | frozenset(declared)
    return tuple(dict.fromkeys(name for name in required if isinstance(name, str) and name not in declared_names))


def _requires_names_beyond(schema: Mapping[str, JsonValue], required: frozenset[str]) -> bool:
    branch_required: Final = schema.get("required")
    return isinstance(branch_required, list) and any(
        isinstance(name, str) and name not in required for name in branch_required
    )


def _keeps_only_what_the_copy_carries(branch: Mapping[str, JsonValue], required: frozenset[str]) -> bool:
    return (
        frozenset(branch) <= _BRANCH_KEYWORDS_THE_COPY_KEEPS
        and _allows_any_extra_property(branch)
        and not _requires_names_beyond(branch, required)
    )


def _single_value(definition: JsonValue) -> tuple[str, str | float] | None:
    if not isinstance(definition, dict):
        return None
    values: Final = (definition["const"],) if "const" in definition else definition.get("enum")
    if not isinstance(values, (list, tuple)) or len(values) != 1:
        return None
    match values[0]:
        case bool():
            return None
        case str() as text:
            return ("string", text)
        case int() | float() as number:
            return ("number", float(number))
        case _:
            return None


def _tag_of(schema: Mapping[str, JsonValue], name: str) -> tuple[str, str | float] | None:
    properties: Final = schema.get("properties")
    return _single_value(properties.get(name)) if isinstance(properties, dict) else None


def _tags_tell_apart(schemas: Sequence[Mapping[str, JsonValue]], name: str) -> bool:
    tags: Final = tuple(_tag_of(schema, name) for schema in schemas)
    return None not in tags and len(frozenset(tags)) == len(tags)


def _alternatives_are_disjoint(group: Sequence[_JsonSchemaBranch], names: frozenset[str]) -> bool:
    objects: Final = tuple(branch.schema for branch in group if not _excludes_objects(branch.schema))
    return len(objects) < 2 or any(_tags_tell_apart(objects, name) for name in names)


def _one_of_groups_in(level: _JsonSchemaBranchLevel) -> Iterator[tuple[_JsonSchemaBranch, ...]]:
    one_of: Final = sorted((branch for branch in level.branches if branch.group == "oneOf"), key=lambda b: b.parent)
    return (tuple(group) for _, group in groupby(one_of, key=lambda b: b.parent))


def _admitted_types(schema: Mapping[str, JsonValue]) -> frozenset[str] | None:
    match schema.get("type"):
        case str() as json_type:
            return frozenset({json_type.lower()})
        case list() as json_types:
            return frozenset(json_type.lower() for json_type in json_types if isinstance(json_type, str))
        case _:
            return None


def _narrows_the_node_type(branch: Mapping[str, JsonValue], node_types: frozenset[str] | None) -> bool:
    branch_types: Final = _admitted_types(branch)
    return branch_types is not None and (node_types is None or not node_types <= branch_types)


def _points_where_the_copy_cannot_follow(branch: Mapping[str, JsonValue], root: Mapping[str, JsonValue]) -> bool:
    ref: Final = branch.get("$ref")
    return isinstance(ref, str) and _local_ref_target(ref, root) is None


def _branches_keep_rules_the_copy_drops(
    levels: Sequence[_JsonSchemaBranchLevel],
    schema: Mapping[str, JsonValue],
    names: frozenset[str],
    root: Mapping[str, JsonValue],
) -> bool:
    node_required: Final = schema.get("required")
    required: Final = (
        frozenset(name for name in node_required if isinstance(name, str))
        if isinstance(node_required, list)
        else _NO_NAMES
    )
    branches: Final = tuple(chain.from_iterable(level.branches for level in levels[1:]))
    objects: Final = tuple(branch.schema for branch in branches if not _excludes_objects(branch.schema))
    one_of_groups: Final = chain.from_iterable(map(_one_of_groups_in, levels[1:]))
    node_types: Final = _admitted_types(schema)
    return (
        not frozenset(schema) <= _NODE_KEYWORDS
        or _alternatives_admit_no_object(levels)
        or not all(_keeps_only_what_the_copy_carries(branch, required) for branch in objects)
        or any(_narrows_the_node_type(branch, node_types) for branch in objects)
        or any(_points_where_the_copy_cannot_follow(branch, root) for branch in objects)
        or bool(_narrowed_declared_names(schema, branches))
        or not all(_alternatives_are_disjoint(group, names) for group in one_of_groups)
    )


def _sets_a_name_to_a_boolean(branches: Sequence[_JsonSchemaBranch], names: frozenset[str]) -> bool:
    objects: Final = (branch.schema for branch in branches if not _excludes_objects(branch.schema))
    properties: Final = (listed for schema in objects if isinstance(listed := schema.get("properties"), dict))
    definitions: Final = chain.from_iterable(
        (listed[name] for name in names if name in listed) for listed in properties
    )
    return any(not isinstance(definition, dict) for definition in definitions)


def _alternatives_admit_no_object(levels: Sequence[_JsonSchemaBranchLevel]) -> bool:
    first_level: Final = levels[1].branches if len(levels) > 1 else ()
    alternatives: Final = sorted(
        (branch for branch in first_level if branch.group in _ALTERNATIVES_KEYWORDS_SET), key=lambda b: b.group
    )
    groups: Final = groupby(alternatives, key=lambda b: b.group)
    return any(all(_excludes_objects(branch.schema) for branch in group) for _, group in groups)


def _optional_branch_names(
    schema: Mapping[str, JsonValue], branches: Sequence[_JsonSchemaBranch], declared_above: frozenset[str]
) -> frozenset[str]:
    objects: Final = (branch.schema for branch in branches if not _excludes_objects(branch.schema))
    defined: Final = chain.from_iterable(_names_declared_by(branch) for branch in objects)
    return frozenset(defined) - _names_declared_by(schema) - declared_above


def _hoisted_properties(
    schema: Mapping[str, JsonValue], rewrite: _JsonSchemaRewrite, budget: _HoistBudget, declared_above: frozenset[str]
) -> tuple[Mapping[str, JsonValue], _HoistBudget]:
    missing: Final = _missing_required_names(schema, declared_above)
    if not missing or budget.search <= 0 or budget.copies <= 0:
        return _EMPTY_SCHEMA, budget
    names: Final = frozenset(missing)
    entry_limit: Final = budget.search // len(missing) + 1
    levels: Final = _json_schema_branch_levels(schema, rewrite.root, entry_limit)
    search_left: Final = budget.search - (entry_limit - levels[-1].entries_left) * len(missing)
    if search_left < 0:
        return _EMPTY_SCHEMA, _HoistBudget(0, budget.copies)
    if _branches_keep_rules_the_copy_drops(levels, schema, names, rewrite.root):
        return _EMPTY_SCHEMA, _HoistBudget(search_left, budget.copies)
    branches: Final = tuple(chain.from_iterable(level.branches for level in levels[1:]))
    optional: Final = _optional_branch_names(schema, branches, declared_above) - names
    found: Final = sorted(
        _branch_property_definitions(branches, _covered_names(levels, names) | optional), key=lambda item: item[0]
    )
    conjoined: Final = _conjoined_names(levels, names | optional)
    merged: Final = {
        name: _merged_definition(tuple(definition for _, definition in group), rewrite, conjoined=name in conjoined)
        for name, group in groupby(found, key=lambda item: item[0])
    }
    copies_left: Final = budget.copies - sum(merge.size for merge in merged.values())
    if copies_left < 0:
        return _EMPTY_SCHEMA, _HoistBudget(search_left, 0)
    copied_varying: Final = frozenset(name for name, merge in merged.items() if merge.varies)
    together: Final = _names_varying_together(levels, copied_varying)
    copyable: Final = frozenset(
        name for name, merge in merged.items() if not merge.wider_than_the_schema and name not in together
    )
    if (
        not frozenset(missing) <= copyable
        or not optional <= copyable
        or _sets_a_name_to_a_boolean(branches, names | optional)
    ):
        return _EMPTY_SCHEMA, _HoistBudget(search_left, copies_left)
    return (
        {name: merged[name].definition for name in (*missing, *sorted(optional))},
        _HoistBudget(search_left, copies_left),
    )


def _declared_in_order(
    children: Iterable[_JsonSchemaChild],
    declare: Callable[[_JsonSchemaChild, _HoistBudget], _DeclaredJsonSchema],
    budget: _HoistBudget,
    rebuild: Callable[[tuple[JsonValue, ...]], JsonValue],
) -> _DeclaredJsonSchema:
    def declare_next(previous: _DeclaredJsonSchema, child: _JsonSchemaChild) -> _DeclaredJsonSchema:
        return declare(child, previous.budget_left)

    steps: Final = tuple(accumulate(children, declare_next, initial=_DeclaredJsonSchema(None, budget)))
    return _DeclaredJsonSchema(rebuild(tuple(step.schema for step in steps[1:])), steps[-1].budget_left)


def _rewritable_subschemas(
    keyword: str, value: JsonValue
) -> tuple[Iterable[JsonValue], Callable[[tuple[JsonValue, ...]], JsonValue]]:
    match value:
        case dict() if keyword in _SUBSCHEMA_MAP_KEYWORDS:
            return value.values(), lambda subschemas: dict(zip(value, subschemas))
        case list() if keyword in _SUBSCHEMA_LIST_KEYWORDS:
            return value, list
        case dict() if keyword in _SUBSCHEMA_KEYWORDS:
            return (value,), lambda subschemas: subschemas[0]
        case _:
            return (), lambda _: value


def _with_subschemas_declared(
    keyword: str,
    value: JsonValue,
    rewrite: _JsonSchemaRewrite,
    budget: _HoistBudget,
    hoists_left: int,
    depth: int,
    declared_above: frozenset[str],
) -> _DeclaredJsonSchema:
    def declared(subschema: JsonValue, budget_left: _HoistBudget) -> _DeclaredJsonSchema:
        if keyword not in _DEFINITIONS_KEYWORDS:
            return _with_branch_required_names_declared(
                subschema, rewrite, budget_left, hoists_left, depth, declared_above
            )
        if id(subschema) not in rewrite.referenced_definitions:
            return _DeclaredJsonSchema(subschema, budget_left)
        users_declare: Final = rewrite.declared_by_every_user.get(id(subschema), _NO_NAMES)
        return _with_branch_required_names_declared(subschema, rewrite, budget_left, hoists_left, depth, users_declare)

    subschemas, rebuild = _rewritable_subschemas(keyword, value)
    return _declared_in_order(subschemas, declared, budget, rebuild)


def _with_branch_required_names_declared(
    schema: JsonValue,
    rewrite: _JsonSchemaRewrite,
    budget: _HoistBudget,
    hoists_left: int,
    depth: int,
    declared_above: frozenset[str],
) -> _DeclaredJsonSchema:
    if not isinstance(schema, dict) or depth > _MAX_JSON_SCHEMA_REWRITE_DEPTH:
        return _DeclaredJsonSchema(schema, budget)
    hoisted, budget_left = (
        _hoisted_properties(schema, rewrite, budget, declared_above) if hoists_left > 0 else (_EMPTY_SCHEMA, budget)
    )
    declared: Final = schema.get("properties")
    with_hoisted: Final = (
        {**schema, "properties": {**(declared if isinstance(declared, dict) else {}), **hoisted}} if hoisted else schema
    )

    subschema_hoists_left: Final = hoists_left - 1 if hoisted else hoists_left
    declared_for_branches: Final = declared_above | _names_declared_by(with_hoisted)

    def declared_keyword(item: tuple[str, JsonValue], budget_left: _HoistBudget) -> _DeclaredJsonSchema:
        keyword, value = item
        declared_here: Final = declared_for_branches if keyword in _BRANCH_KEYWORDS else _NO_NAMES
        return _with_subschemas_declared(
            keyword, value, rewrite, budget_left, subschema_hoists_left, depth + 1, declared_here
        )

    return _declared_in_order(
        with_hoisted.items(), declared_keyword, budget_left, lambda values: dict(zip(with_hoisted, values))
    )


def _child_subschemas(schema: Mapping[str, JsonValue]) -> Iterator[JsonValue]:
    return chain.from_iterable(_rewritable_subschemas(keyword, value)[0] for keyword, value in schema.items())


def _nested_subschemas(schema: Mapping[str, JsonValue]) -> tuple[Mapping[str, JsonValue], ...]:
    def next_level(level: tuple[Mapping[str, JsonValue], ...], _: None) -> tuple[Mapping[str, JsonValue], ...]:
        children: Final = chain.from_iterable(map(_child_subschemas, level))
        return tuple(child for child in children if isinstance(child, dict))

    levels: Final = takewhile(
        bool, islice(accumulate(repeat(None), next_level, initial=(schema,)), 1, _MAX_JSON_SCHEMA_REWRITE_DEPTH + 1)
    )
    return tuple(chain.from_iterable(levels))


def _has_hoist_candidate(schema: Mapping[str, JsonValue]) -> bool:
    nested: Final = _nested_subschemas(schema)
    if not all(_JSON_SCHEMA_IDENTIFIER_KEYWORDS.isdisjoint(subschema) for subschema in nested):
        return False
    return any(
        _branch_group_count(subschema) > 0 and bool(_missing_required_names(subschema, _NO_NAMES))
        for subschema in (schema, *nested)
    )


def _ref_targets(
    schemas: Iterable[Mapping[str, JsonValue]], root: Mapping[str, JsonValue]
) -> Iterator[Mapping[str, JsonValue]]:
    reachable: Final = chain.from_iterable((schema, *_nested_subschemas(schema)) for schema in schemas)
    refs: Final = (subschema.get("$ref") for subschema in reachable)
    targets: Final = (_local_ref_target(ref, root) for ref in refs if isinstance(ref, str))
    return (target for target in targets if isinstance(target, dict))


def _definitions_reached(
    start: tuple[Mapping[str, JsonValue], ...], root: Mapping[str, JsonValue]
) -> Iterator[_DefinitionsReached]:
    def reach_next(reached: _DefinitionsReached, _: None) -> _DefinitionsReached:
        targets: Final = {
            id(target): target for target in _ref_targets(reached.frontier, root) if id(target) not in reached.ids
        }
        return _DefinitionsReached(reached.ids | frozenset(targets), tuple(targets.values()))

    steps: Final = accumulate(repeat(None), reach_next, initial=_DefinitionsReached(frozenset(), start))
    return takewhile(lambda step: bool(step.frontier), steps)


def _referenced_definitions(root: Mapping[str, JsonValue]) -> frozenset[int]:
    outside_definitions: Final = MappingProxyType(
        {keyword: value for keyword, value in root.items() if keyword not in _DEFINITIONS_KEYWORDS}
    )
    return frozenset(chain.from_iterable(step.ids for step in _definitions_reached((outside_definitions,), root)))


@dataclass(frozen=True, slots=True)
class _ReferenceSite:
    target: int
    declared: frozenset[str]


def _branch_reference_sites(schema: Mapping[str, JsonValue], root: Mapping[str, JsonValue]) -> Iterator[_ReferenceSite]:
    entries: Final = (entry for _, entry in _json_schema_branch_entries(schema) if isinstance(entry, dict))
    targets: Final = (_local_ref_target(ref, root) for entry in entries if isinstance(ref := entry.get("$ref"), str))
    declared: Final = _names_declared_by(schema)
    return (_ReferenceSite(id(target), declared) for target in targets if isinstance(target, dict))


def _plain_reference_sites(
    schema: Mapping[str, JsonValue], root: Mapping[str, JsonValue], branch_entries: frozenset[int]
) -> Iterator[_ReferenceSite]:
    ref: Final = schema.get("$ref")
    target: Final = _local_ref_target(ref, root) if isinstance(ref, str) and id(schema) not in branch_entries else None
    return iter((_ReferenceSite(id(target), _NO_NAMES),)) if isinstance(target, dict) else iter(())


def _names_every_user_declares(root: Mapping[str, JsonValue]) -> Mapping[int, frozenset[str]]:
    schemas: Final = (root, *_nested_subschemas(root))
    entries: Final = chain.from_iterable(map(_json_schema_branch_entries, schemas))
    branch_entries: Final = frozenset(id(entry) for _, entry in entries)
    sites: Final = sorted(
        chain(
            chain.from_iterable(_branch_reference_sites(schema, root) for schema in schemas),
            chain.from_iterable(_plain_reference_sites(schema, root, branch_entries) for schema in schemas),
        ),
        key=lambda site: site.target,
    )
    return MappingProxyType(
        {
            target: reduce(lambda left, right: left & right, (site.declared for site in group))
            for target, group in groupby(sites, key=lambda site: site.target)
        }
    )


def declare_branch_required_names(
    parameters: Mapping[str, JsonValue], pin_copy: Callable[[JsonValue], JsonValue]
) -> JsonValue:
    """
    Gemini answers 400 on a node whose `required` names are defined only in its anyOf, oneOf or allOf branches, and
    once the node declares a name it enforces only the node's own `properties` and `required`, ignoring every rule
    inside the branches. So those definitions are copied up to the node, along with every optional name the branches
    define, since Gemini fills only names the node declares, with `const` as a one-value `enum` because Gemini
    ignores `const`, and only when the copy allows exactly what the branches allow: every alternative that can match
    an object must define the name, only those alternatives' definitions are copied, several definitions merge only
    when they are alternatives (into one `enum` when each is a single value of one type, else into their `anyOf`),
    and no alternative defines it beside another declared name whose definition also differs between branches. A
    node gets no copy at all when its alternatives admit no object, when a branch sets a copied name to a boolean
    schema such as `false`, when a branch carries a rule the copy cannot carry (`not`, `maxProperties`, a closed
    `additionalProperties`, a `required` name the node does not require, or anything else outside
    _BRANCH_KEYWORDS_THE_COPY_KEEPS), narrows a name the node declares, takes fewer types than the node (an
    object-only branch under a nullable node), or sits in a `oneOf` whose alternatives no copied name's single value
    tells apart. Gemini enforces only the keywords https://ai.google.dev/gemini-api/docs/structured-output lists,
    here _KEYWORDS_GEMINI_ENFORCES, and ignores a typed node's `anyOf` or `oneOf`, so the node may carry nothing
    else but annotations and `allOf`, and a copy is skipped when anything in it or in a `$defs` entry it reaches
    carries any other keyword (a `const` left after pinning, `pattern`, `not`), a boolean, null, object or array
    `enum`, or a typed union on a node that needs no copy of its own, since Gemini enforces only string and number
    enums. Copies follow the order of `required`. Gemini accepts a name an enclosing anyOf, oneOf or allOf node
    declares, and a `$defs` or `definitions` entry no `$ref` reaches, so both stay as sent. A `$defs` entry some
    `$ref` reaches gets copies unless every node that uses it already declares the name. The google-genai SDK's
    `any_of` counts as `anyOf`, and a branch whose `$ref` points anywhere but a `$defs` or `definitions` entry gets
    the node no copy. A node whose `additionalProperties` is `false` or a non-empty schema, or whose `properties` is
    not a map, stays as sent, and so does a node deeper than _GEMINI_MAX_JSON_SCHEMA_DEPTH, past which Gemini
    answers "Message too deep". A schema with `$id` or `$anchor` below its root stays as sent, since a copy would
    move a reference or an identifier into another resource. A path stops copying after
    _MAX_JSON_SCHEMA_HOISTS_PER_PATH nodes. One schema checks at most _JSON_SCHEMA_SEARCH_BUDGET branch entries per
    missing name, and copies at most _JSON_SCHEMA_HOIST_BUDGET bytes plus its own size, a node it declines still
    spending the bytes it merged.
    """
    schema: Final = dict(parameters)
    if not _has_hoist_candidate(schema):
        return schema
    budget: Final = _HoistBudget(
        _JSON_SCHEMA_SEARCH_BUDGET, _JSON_SCHEMA_HOIST_BUDGET + len(json.dumps(schema, default=str))
    )
    rewrite: Final = _JsonSchemaRewrite(
        schema,
        _referenced_definitions(schema),
        pin_copy,
        _definitions_holding_ignored_values(schema),
        _names_every_user_declares(schema),
    )
    declared: Final = _with_branch_required_names_declared(
        schema, rewrite, budget, _MAX_JSON_SCHEMA_HOISTS_PER_PATH, 0, _NO_NAMES
    ).schema
    if declared == schema:
        verbose_logger.debug(
            "Gemini response schema sent as given: no required name defined only in branches could be declared exactly"
        )
    return declared
