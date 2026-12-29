import re
from collections.abc import Callable, Iterable, Iterator, Mapping
from functools import partial, reduce
from graphlib import CycleError, TopologicalSorter
from itertools import chain, islice
from types import MappingProxyType
from typing import Final, TypeAlias
from urllib.parse import unquote

from pydantic import JsonValue, TypeAdapter, ValidationError

_TOP_LEVEL_SCHEMA_COMBINATORS: Final = ("allOf", "anyOf", "oneOf")
_OPENAI_REJECTED_TOP_LEVEL_SCHEMA_KEYS: Final = ("enum", "const", "not")
_LOCAL_SCHEMA_REF_PREFIXES: Final = (("#/$defs/", "$defs"), ("#/definitions/", "definitions"))
_MAX_SCHEMA_FLATTEN_DEPTH: Final = 32
_EMPTY_SCHEMA: Final[Mapping[str, object]] = MappingProxyType({})
_ROOT_DEFS_POINTER: Final = "#/$defs/"
_DYNAMIC_REF_KEYWORDS: Final = ("$dynamicRef", "$recursiveRef")
_DEFS_CONTAINERS: Final = ("$defs", "definitions")
_DEFINITION_BLOCKS: Final = frozenset({"$defs", "definitions", "components"})
_REFERENCE_KEYWORDS: Final = frozenset({"$ref", *_DYNAMIC_REF_KEYWORDS})
_NOT: Final = frozenset({"not"})


def _schema_properties(schema: Mapping[str, object]) -> Mapping[str, object]:
    properties: Final = _schema_at(schema, "properties")
    return _EMPTY_SCHEMA if properties is None else properties


def _schema_branches(schema: Mapping[str, object], combinator: str) -> tuple[object, ...]:
    branches: Final = schema.get(combinator)
    return tuple(branches) if isinstance(branches, list) else ()


def _schema_required_names(schema: Mapping[str, object]) -> frozenset[str]:
    required: Final = schema.get("required")
    if not isinstance(required, list):
        return frozenset()
    return frozenset(name for name in required if isinstance(name, str))


def _combinator_required_names(combinator: str, branches: tuple[Mapping[str, object], ...]) -> frozenset[str]:
    branch_names: Final = tuple(_schema_required_names(branch) for branch in branches)
    if not branch_names:
        return frozenset()
    if combinator == "allOf":
        return branch_names[0].union(*branch_names[1:])
    return branch_names[0].intersection(*branch_names[1:])


def _resolve_local_schema_ref(root: Mapping[str, object], ref: str) -> Mapping[str, object] | None:
    matched: Final = next(
        ((prefix, container) for prefix, container in _LOCAL_SCHEMA_REF_PREFIXES if ref.startswith(prefix)),
        None,
    )
    if matched is None:
        return None
    prefix, container = matched
    definitions: Final = _schema_at(root, container)
    if definitions is None:
        return None
    return _schema_at(definitions, ref[len(prefix) :])


def _required_names_in_order(schema: Mapping[str, object]) -> tuple[str, ...]:
    return tuple(name for name in _list_at(schema, "required") if isinstance(name, str))


def _local_definitions(schema: Mapping[str, object]) -> Mapping[str, object]:
    return dict(chain.from_iterable((_schema_at(schema, container) or {}).items() for container in _DEFS_CONTAINERS))


def _shadows_a_definition(target: Mapping[str, object], schema: Mapping[str, object]) -> bool:
    outer: Final = _local_definitions(schema)
    return any(name in outer and outer[name] != body for name, body in _local_definitions(target).items())


def _with_root_ref_inlined(schema: Mapping[str, object] | None) -> Mapping[str, object] | None:
    if schema is None:
        return None
    ref: Final = schema.get("$ref")
    target: Final = _resolve_local_schema_ref(schema, ref) if isinstance(ref, str) else None
    if target is None:
        return schema
    if _shadows_a_definition(target, schema):
        return None
    siblings: Final = {key: value for key, value in schema.items() if key != "$ref"}
    required: Final = dict.fromkeys((*_required_names_in_order(target), *_required_names_in_order(schema)))
    defs: Final = {
        container: {**(_schema_at(target, container) or {}), **(_schema_at(schema, container) or {})}
        for container in _DEFS_CONTAINERS
        if container in target or container in schema
    }
    return {
        **target,
        **siblings,
        **defs,
        "properties": {**_schema_properties(target), **_schema_properties(schema)},
        "required": list(required),
    }


def schema_with_root_ref_resolved(schema: Mapping[str, object]) -> Mapping[str, object] | None:
    unresolved: Final[Mapping[str, object] | None] = schema
    resolved: Final = reduce(
        lambda partial, _hop: _with_root_ref_inlined(partial), range(_MAX_SCHEMA_FLATTEN_DEPTH), unresolved
    )
    return None if resolved is None or isinstance(resolved.get("$ref"), str) else resolved


def _referenced_def_names(ref: object) -> frozenset[str] | None:
    if not isinstance(ref, str):
        return frozenset()
    pointer: Final = schema_fragment_ref(ref)
    if pointer == "#" or (pointer.startswith("#/") and not pointer.startswith("#/$defs")):
        return frozenset()
    if not pointer.startswith(_ROOT_DEFS_POINTER):
        return None
    name: Final = pointer[len(_ROOT_DEFS_POINTER) :].split("/")[0]
    return frozenset((name, unquote(name).replace("~1", "/").replace("~0", "~")))


def ref_points_into_defs(ref: str, defs: Mapping[str, object]) -> bool:
    names: Final = _referenced_def_names(ref)
    return ref.startswith("#") and names is not None and any(name in defs for name in names)


def _def_names_a_ref_may_reach(ref: object) -> frozenset[str] | None:
    names: Final = _referenced_def_names(ref)
    if names is None or not isinstance(ref, str):
        return names
    return names | {ref.split("/")[-1]}


def _node_ref_def_names(node: Mapping[object, object]) -> tuple[frozenset[str] | None, ...]:
    if any(keyword in node for keyword in _DYNAMIC_REF_KEYWORDS):
        return (None,)
    return (_def_names_a_ref_may_reach(node["$ref"]),) if "$ref" in node else ()


def _json_object(value: object) -> Mapping[object, object] | None:
    return _JSON_OBJECT.validate_python(value) if isinstance(value, dict) else None


def _json_children(value: object) -> tuple[object, ...]:
    mapping: Final = _json_object(value)
    if mapping is not None:
        return tuple(mapping.values())
    return _SCHEMA_LIST.validate_python(value) if isinstance(value, list) else ()


def _json_levels(value: object) -> Iterator[tuple[object, ...]]:
    frontier: tuple[object, ...] = (value,)  # rebind-ok: level-order cursor, one level a round
    while frontier:
        yield frontier
        frontier = tuple(chain.from_iterable(_json_children(node) for node in frontier))


def _json_objects(value: object) -> Iterator[Mapping[object, object]]:
    values: Final = chain.from_iterable(islice(_json_levels(value), _MAX_SCHEMA_NESTING))
    return (node for item in values if (node := _json_object(item)) is not None)


def _schema_ref_def_names(schema: Mapping[str, object]) -> Iterator[frozenset[str] | None]:
    return chain.from_iterable(_node_ref_def_names(node) for node in _json_objects(schema))


def _legacy_definitions(schema: Mapping[str, object]) -> Mapping[str, object]:
    components: Final = _schema_at(schema, "components") or _EMPTY_SCHEMA
    return {
        **(_schema_at(components, "schemas") or _EMPTY_SCHEMA),
        **(_schema_at(schema, "definitions") or _EMPTY_SCHEMA),
    }


def _definitions_named(blocks: tuple[Mapping[str, object], ...], name: str) -> Iterator[Mapping[str, object]]:
    return (definition for block in blocks if (definition := _schema_at(block, name)) is not None)


def _reached_def_names(
    body: Mapping[str, object], definition_blocks: tuple[Mapping[str, object], ...]
) -> frozenset[str] | None:
    reached: Final[set[str]] = set()  # mutable-ok: copying the visited set every round is quadratic on long ref chains
    frontier: tuple[Mapping[str, object], ...] = (body,)  # rebind-ok: the schemas the last round reached
    while frontier:
        found = tuple(chain.from_iterable(_schema_ref_def_names(node) for node in frontier))
        if None in found:
            return None
        new_names = frozenset(chain.from_iterable(names for names in found if names is not None)) - reached
        reached.update(new_names)
        frontier = tuple(chain.from_iterable(_definitions_named(definition_blocks, name) for name in new_names))
    return frozenset(reached)


def schema_without_unreferenced_defs(schema: Mapping[str, object]) -> Mapping[str, object]:
    defs: Final = _schema_at(schema, "$defs")
    if defs is None:
        return schema
    body: Final = {key: value for key, value in schema.items() if key not in _DEFINITION_BLOCKS}
    reached: Final = _reached_def_names(body, (defs, _legacy_definitions(schema)))
    if reached is None:
        return schema
    kept: Final = {name: definition for name, definition in defs.items() if name in reached}
    rest: Final = {key: value for key, value in schema.items() if key != "$defs"}
    return {**rest, "$defs": kept} if kept else rest


def _mergeable_branch(
    root: Mapping[str, object],
    branch: object,
    seen_refs: frozenset[str],
    depth: int,
    expanded_refs: dict[str, Mapping[str, object] | None],  # mutable-ok: per-call memo bounding repeated $ref work
) -> Mapping[str, object] | None:
    if not isinstance(branch, dict) or depth > _MAX_SCHEMA_FLATTEN_DEPTH:
        return None
    ref: Final = branch.get("$ref")
    if not isinstance(ref, str):
        flattened: Final = _flatten_schema_against_root(branch, root, seen_refs, depth, expanded_refs)
        if any(combinator in flattened for combinator in _TOP_LEVEL_SCHEMA_COMBINATORS):
            return None
        return flattened
    if ref in expanded_refs:
        return expanded_refs[ref]
    if ref in seen_refs:
        return None
    target: Final = _resolve_local_schema_ref(root, ref)
    expanded: Final = (
        None
        if target is None
        else _mergeable_branch(root, target, seen_refs | frozenset((ref,)), depth + 1, expanded_refs)
    )
    expanded_refs[ref] = expanded
    return expanded


def _is_object_schema(schema: Mapping[str, object]) -> bool:
    return schema.get("type") == "object" or ("type" not in schema and "properties" in schema)


def _flatten_schema_against_root(
    schema: Mapping[str, object],
    root: Mapping[str, object],
    seen_refs: frozenset[str],
    depth: int,
    expanded_refs: dict[str, Mapping[str, object] | None],  # mutable-ok: per-call memo bounding repeated $ref work
) -> Mapping[str, object]:
    raw_branch_groups: Final = tuple(
        (
            combinator,
            tuple(
                _mergeable_branch(root, branch, seen_refs, depth + 1, expanded_refs)
                for branch in _schema_branches(schema, combinator)
            ),
        )
        for combinator in _TOP_LEVEL_SCHEMA_COMBINATORS
        if isinstance(schema.get(combinator), list)
    )
    dropped: Final = (
        *(combinator for combinator, _ in raw_branch_groups),
        *(key for key in _OPENAI_REJECTED_TOP_LEVEL_SCHEMA_KEYS if key in schema),
    )
    if not dropped:
        return schema

    if any(branch is None for _, group in raw_branch_groups for branch in group):
        return schema
    branch_groups: Final = tuple(
        (combinator, tuple(branch for branch in group if branch is not None)) for combinator, group in raw_branch_groups
    )
    branches: Final = tuple(branch for _, group in branch_groups for branch in group)
    is_object_schema: Final = _is_object_schema(schema) or (
        "type" not in schema and branches != () and all(_is_object_schema(branch) for branch in branches)
    )
    if not is_object_schema:
        return schema

    merged_properties: Final = {
        name: value for source in (*reversed(branches), schema) for name, value in _schema_properties(source).items()
    }
    required_names: Final = _schema_required_names(schema).union(
        *(_combinator_required_names(combinator, group) for combinator, group in branch_groups)
    )
    kept: Final = MappingProxyType({key: value for key, value in schema.items() if key not in dropped})
    required_update: Final = MappingProxyType({"required": sorted(required_names)}) if required_names else _EMPTY_SCHEMA
    return {
        **kept,
        "type": "object",
        "properties": merged_properties,
        **required_update,
    }


def flatten_top_level_schema_combinators(schema: Mapping[str, object]) -> Mapping[str, object]:
    """Merge top-level ``allOf``/``anyOf``/``oneOf`` branches into an object tool schema.

    OpenAI's function-calling validator rejects tool ``parameters`` carrying
    'oneOf'/'anyOf'/'allOf'/'enum'/'const'/'not' at the top level (nested uses
    are accepted), while lenient backends such as the ChatGPT backend Codex
    talks to natively accept them, so an MCP tool declaring a top-level union
    400s through LiteLLM. Branch properties merge without clobbering (the
    top-level schema wins, then earlier branches); ``required`` becomes the
    top-level list plus the intersection of the branch lists for anyOf/oneOf
    or their union for allOf. Branches that are local ``$ref``s
    (``#/$defs/...`` or ``#/definitions/...``) are resolved first, each ref
    at most once per call, and branches that are themselves combinators are
    flattened recursively up to a fixed depth; a branch that cannot be fully
    merged (a boolean schema, an external or cyclic ``$ref``, a non-object
    union, or nesting past the depth cap) leaves the whole schema untouched so
    OpenAI's own validation still applies. Non-object schemas pass through
    unchanged and the input is never mutated.
    """
    return _flatten_schema_against_root(schema, schema, frozenset(), 0, {})


_SUBSCHEMA_KEYWORDS: Final = frozenset(
    {
        "additionalItems",
        "additionalProperties",
        "contains",
        "else",
        "if",
        "items",
        "not",
        "propertyNames",
        "then",
        "unevaluatedItems",
        "unevaluatedProperties",
    }
)
_SUBSCHEMA_LIST_KEYWORDS: Final = frozenset({"allOf", "anyOf", "items", "oneOf", "prefixItems"})
_SUBSCHEMA_MAP_KEYWORDS: Final = frozenset(
    {"$defs", "definitions", "dependentSchemas", "patternProperties", "properties"}
)
_TagValue: TypeAlias = tuple[bool, str | int | float]
_LOOSER_WHEN_CAPPED: Final = frozenset({"contains", "if", "not"})

_MAX_SCHEMA_NESTING: Final = 1024


def drop_non_python_regex_patterns(schema: Mapping[str, object]) -> Mapping[str, object]:
    """Drop every regex in a schema position that Python's ``re`` cannot compile.

    OpenAI validates tool ``parameters`` against the 2020-12 metaschema with
    ``jsonschema``'s format checker, which hands each ``pattern`` value and each
    ``patternProperties`` key to ``re.compile``, so a regex written for an
    ECMA-262 engine (Unicode property escapes such as ``\\p{Cc}``, as in Claude
    Code's ``Artifact`` tool) is refused with "'...' is not a 'regex'" by every
    model family on both the chat and Responses wires. Only schema positions are
    walked (properties, items, combinators, ``$defs`` and the other applicators),
    so a ``pattern`` key inside ``default``, ``examples``, ``const`` or vendor
    extensions is data and stays. Outside strict mode the keyword is only a
    hint, so dropping it costs the model a constraint and the caller nothing.
    Compilable regexes and everything else pass through, the input is never
    mutated, and the same object comes back when nothing was dropped. The walk
    is level-order rather than recursive, rebuilt deepest level first, and stops
    at more schema levels than a JSON parser admits, so a cyclic schema built in
    code cannot spin it.
    """
    return _schema_without_rejected_regex(schema, _is_not_python_regex)


def drop_lookaround_regex_patterns(schema: Mapping[str, object]) -> Mapping[str, object]:
    """Drop every regex in a schema position that uses a lookaround assertion.

    Some Bedrock Converse families compile tool schema regexes with an engine that
    has no lookahead or lookbehind and refuse the whole request over one. The ``(?=``,
    ``(?!``, ``(?<=`` and ``(?<!`` openers are matched textually, so an escaped literal
    that spells one is dropped too, trading a hint for a request that goes through.
    A ``patternProperties`` key dropped from an object closed by ``additionalProperties:
    false`` leaves its value schema as that object's ``additionalProperties``, so the
    names it allowed stay allowed; :func:`drop_non_python_regex_patterns` shares the walk.
    """
    return _schema_without_rejected_regex(schema, _uses_regex_lookaround)


def drop_schema_keywords(schema: Mapping[str, object], keywords: frozenset[str]) -> Mapping[str, object]:
    """Drop each of ``keywords`` from every schema position, with its value.

    Only schema positions are walked, as in :func:`drop_non_python_regex_patterns`, so a
    property or ``$defs`` entry that is only named like a keyword stays, and so does a key
    inside ``default``, ``examples`` or ``const`` data. The root ``components.schemas`` entries
    are walked too, since a ``#/components/schemas/...`` ref reaches them. A ``not`` subschema is
    kept as sent, since dropping a keyword under it would forbid values the caller allowed. For the
    same reason, once anything is dropped, a ``not`` with a ``$ref``, ``$dynamicRef`` or
    ``$recursiveRef`` key anywhere under it is dropped whole, since the ref may reach a schema that
    lost a keyword. The input is never mutated, and the same object comes back when nothing was dropped.
    """
    keeping_every_not: Final = _schema_without_keywords(schema, keywords, drop_referencing_nots=False)
    if keeping_every_not is schema:
        return schema
    return _schema_without_keywords(schema, keywords, drop_referencing_nots=True)


def cap_schema_keywords(schema: Mapping[str, object], keywords: frozenset[str], maximum: int) -> Mapping[str, object]:
    """Lower each of ``keywords`` above ``maximum`` to ``maximum`` in every schema position.

    The walk is the one :func:`drop_schema_keywords` does, so names and data that only look like a keyword stay. A
    subschema where a lower bound could allow values the caller ruled out is kept as sent, which is anything under
    ``not``, ``if``, or ``contains``, and a ``oneOf`` whose branches may overlap. For the same reason the whole schema
    is kept as sent when one of those holds a reference, since that may reach a schema this would lower. The input is
    never mutated, and the same object comes back when nothing was above ``maximum``.
    """
    if not _may_hold_keyword_above(schema, keywords, maximum) or _any_uncapped_subschema_holds_reference(schema):
        return schema
    rewrite: Final = partial(_node_with_capped_keywords, root=schema, keywords=keywords, maximum=maximum)
    rebuild: Final = partial(_schema_rebuilt, rewrite=rewrite, subschemas=partial(_subschemas_safe_to_cap, root=schema))
    return _with_component_schemas_rebuilt(rebuild(schema), rebuild)


def _may_hold_keyword_above(schema: Mapping[str, object], keywords: frozenset[str], maximum: int) -> bool:
    try:
        pending: Final[list[JsonValue]] = [_JSON_VALUE.validate_python(schema)]  # mutable-ok: per-call scan stack
    except ValidationError:
        return True
    while pending:
        node = pending.pop()
        if isinstance(node, dict):
            if any(isinstance(limit := node.get(key), (int, float)) and limit > maximum for key in keywords):
                return True
            pending.extend(node.values())
        elif isinstance(node, list):
            pending.extend(node)
    return False


def _schema_without_keywords(
    schema: Mapping[str, object], keywords: frozenset[str], drop_referencing_nots: bool
) -> Mapping[str, object]:
    rewrite: Final = partial(_node_without_keywords, keywords=keywords, drop_referencing_nots=drop_referencing_nots)
    rebuild: Final = partial(_schema_rebuilt, rewrite=rewrite, subschemas=_subschemas_outside_not)
    return _with_component_schemas_rebuilt(rebuild(schema), rebuild)


def _with_component_schemas_rebuilt(
    schema: Mapping[str, object],
    rebuild: Callable[[Mapping[str, object]], Mapping[str, object]],
) -> Mapping[str, object]:
    components: Final = _schema_at(schema, "components")
    schemas: Final = None if components is None else _schema_at(components, "schemas")
    if components is None or schemas is None:
        return schema
    rebuilt: Final = {**schemas, **{name: rebuild(sub) for name, sub in _named_schemas(schemas)}}
    if all(rebuilt[name] is schemas[name] for name in schemas):
        return schema
    return {**schema, "components": {**components, "schemas": rebuilt}}


def with_sanitized_schema_at(
    container: Mapping[str, object],
    path: tuple[str, ...],
    sanitize: Callable[[Mapping[str, object]], Mapping[str, object]],
) -> Mapping[str, object]:
    """Run the JSON schema found under the keys in ``path`` through ``sanitize``, such as
    ``("json_schema", "schema")`` on a chat ``response_format``. The same object comes back
    when ``path`` leads to no schema or nothing changed."""
    if not path:
        return sanitize(container)
    value: Final = _schema_at(container, path[0])
    if value is None:
        return container
    sanitized: Final = with_sanitized_schema_at(value, path[1:], sanitize)
    return container if sanitized is value else {**container, path[0]: sanitized}


def _schema_without_rejected_regex(
    schema: Mapping[str, object], rejected: Callable[[str], bool]
) -> Mapping[str, object]:
    return _schema_rebuilt(schema, partial(_node_without_rejected_regex, rejected=rejected), _subschemas)


def _schema_rebuilt(
    schema: Mapping[str, object],
    rewrite: Callable[[Mapping[str, object], Mapping[int, Mapping[str, object]]], Mapping[str, object]],
    subschemas: Callable[[Mapping[str, object]], Iterator[Mapping[str, object]]],
) -> Mapping[str, object]:
    rebuilt: dict[int, Mapping[str, object]] = {}  # mutable-ok: per-call memo of rewritten nodes, deepest level first
    for level in reversed(tuple(islice(_schema_levels_through(schema, subschemas), _MAX_SCHEMA_NESTING))):
        rebuilt.update((id(node), rewritten) for node in level if (rewritten := rewrite(node, rebuilt)) is not node)
    return rebuilt.get(id(schema), schema)


def _schema_levels(schema: Mapping[str, object]) -> Iterator[tuple[Mapping[str, object], ...]]:
    return _schema_levels_through(schema, _subschemas)


def _schema_levels_through(
    schema: Mapping[str, object], subschemas: Callable[[Mapping[str, object]], Iterator[Mapping[str, object]]]
) -> Iterator[tuple[Mapping[str, object], ...]]:
    frontier: tuple[Mapping[str, object], ...] = (schema,)  # rebind-ok: level-order cursor, one level a round
    while frontier:
        yield frontier
        frontier = tuple(child for node in frontier for child in subschemas(node))


def schema_fragment_ref(ref: str) -> str:
    return f"#{ref}" if ref.startswith(("/$defs/", "/definitions/")) else ref


def schema_has_unresolvable_ref(schema: Mapping[str, object]) -> bool:
    definitions: Final = MappingProxyType(dict(_root_definitions(schema)))
    if not _refs_in(schema) <= definitions.keys():
        return True
    try:
        tuple(TopologicalSorter({pointer: _refs_in(body) for pointer, body in definitions.items()}).static_order())
    except CycleError:
        return True
    return False


def schema_union_property_count(schema: Mapping[str, object]) -> int:
    return sum(1 for _, node in _property_schemas(schema) if _is_union(node))


def schema_optional_property_count(schema: Mapping[str, object]) -> int:
    return sum(len(_optional_property_names(node)) for node in _schema_nodes(schema))


def schema_property_count(schema: Mapping[str, object]) -> int:
    return sum(len(properties) for node in _schema_nodes(schema) if (properties := _schema_at(node, "properties")))


def schema_grammar_branch_count(schema: Mapping[str, object]) -> int:
    return sum(_grammar_branches(node) for node in _schema_nodes(schema))


def schema_has_open_object(schema: Mapping[str, object]) -> bool:
    return any(_is_open_object(node) for node in _schema_nodes(schema))


def schema_has_lookaround_pattern(schema: Mapping[str, object]) -> bool:
    return any(
        isinstance(pattern := node.get("pattern"), str) and _uses_regex_lookaround(pattern)
        for node in _schema_nodes(schema)
    )


def schema_string_formats(schema: Mapping[str, object]) -> frozenset[str]:
    return frozenset(
        value for node in _schema_nodes(schema) if _may_be_string(node) and isinstance(value := node.get("format"), str)
    )


def _may_be_string(node: Mapping[str, object]) -> bool:
    node_type: Final = node.get("type")
    return node_type is None or node_type == "string" or "string" in _list_at(node, "type")


def is_object_schema(node: Mapping[str, object]) -> bool:
    node_type: Final = node.get("type")
    return node_type == "object" or (isinstance(node_type, list) and "object" in node_type)


def _schema_nodes(schema: Mapping[str, object]) -> Iterator[Mapping[str, object]]:
    return chain.from_iterable(islice(_schema_levels(schema), _MAX_SCHEMA_NESTING))


def schema_has_node_matching(schema: Mapping[str, object], predicate: Callable[[Mapping[str, object]], bool]) -> bool:
    return any(predicate(node) for node in _schema_nodes(schema))


_SCHEMA_LIST: Final = TypeAdapter(tuple[object, ...])
_JSON_VALUE: Final[TypeAdapter[JsonValue]] = TypeAdapter(JsonValue)
_JSON_OBJECT: Final = TypeAdapter(dict[object, object])


def _list_at(container: Mapping[str, object], key: str) -> tuple[object, ...]:
    value: Final = container.get(key)
    return _SCHEMA_LIST.validate_python(value) if isinstance(value, list) else ()


def _named_schemas(container: Mapping[str, object] | None) -> Iterator[tuple[str, Mapping[str, object]]]:
    if container is None:
        return iter(())
    return ((key, value) for key in container if (value := _schema_at(container, key)) is not None)


def _root_definitions(schema: Mapping[str, object]) -> Iterator[tuple[str, Mapping[str, object]]]:
    for defs_key in ("$defs", "definitions"):
        yield from ((f"#/{defs_key}/{name}", body) for name, body in _named_schemas(_schema_at(schema, defs_key)))


def _refs_in(schema: Mapping[str, object]) -> frozenset[str]:
    return frozenset(
        schema_fragment_ref(ref) for node in _schema_nodes(schema) if isinstance(ref := node.get("$ref"), str)
    )


def _property_schemas(schema: Mapping[str, object]) -> Iterator[tuple[str, Mapping[str, object]]]:
    return chain.from_iterable(_named_schemas(_schema_at(node, "properties")) for node in _schema_nodes(schema))


def _is_union(node: Mapping[str, object]) -> bool:
    return isinstance(node.get("anyOf"), list) or isinstance(node.get("oneOf"), list) or len(_list_at(node, "type")) > 1


def _grammar_branches(node: Mapping[str, object]) -> int:
    properties: Final = _schema_at(node, "properties")
    if properties is None:
        return 0
    optional: Final = len(_optional_property_names(node))
    return (1 << optional) * (len(properties) - optional + 1)


def _optional_property_names(node: Mapping[str, object]) -> frozenset[str]:
    properties: Final = _schema_at(node, "properties")
    if properties is None:
        return frozenset()
    return frozenset(properties) - frozenset(name for name in _list_at(node, "required") if isinstance(name, str))


def _is_open_object(node: Mapping[str, object]) -> bool:
    additional_properties: Final = node.get("additionalProperties")
    if additional_properties is True or isinstance(additional_properties, dict) or "patternProperties" in node:
        return True
    return is_object_schema(node) and "properties" not in node and additional_properties is not False


def _subschemas(node: Mapping[str, object]) -> Iterator[Mapping[str, object]]:
    for key, value in node.items():
        if key in _SUBSCHEMA_MAP_KEYWORDS and isinstance(value, dict):
            yield from (sub for sub in value.values() if isinstance(sub, dict))
        elif key in _SUBSCHEMA_LIST_KEYWORDS and isinstance(value, list):
            yield from (sub for sub in value if isinstance(sub, dict))
        elif key in _SUBSCHEMA_KEYWORDS and isinstance(value, dict):
            yield value


def _subschemas_outside_not(node: Mapping[str, object]) -> Iterator[Mapping[str, object]]:
    return _subschemas({key: value for key, value in node.items() if key != "not"} if "not" in node else node)


def _subschemas_safe_to_cap(node: Mapping[str, object], root: Mapping[str, object]) -> Iterator[Mapping[str, object]]:
    uncapped: Final = _keywords_kept_uncapped(node, root)
    return _subschemas({key: value for key, value in node.items() if key not in uncapped})


def _keywords_kept_uncapped(node: Mapping[str, object], root: Mapping[str, object]) -> frozenset[str]:
    return _LOOSER_WHEN_CAPPED if _one_of_is_exclusive(node, root) else _LOOSER_WHEN_CAPPED | {"oneOf"}


def _one_of_is_exclusive(node: Mapping[str, object], root: Mapping[str, object]) -> bool:
    """Whether the declared types, or a tag every object branch requires, show that no value matches two branches."""
    if "oneOf" not in node:
        return True
    branches: Final = tuple(_branch_with_ref_resolved(branch, root) for branch in _list_at(node, "oneOf"))
    types: Final = tuple(map(_declared_types, branches))
    if not all(types) or not _all_distinct(chain.from_iterable(names - {"object"} for names in types)):
        return False
    tags: Final = tuple(
        _required_tag_values(branch) for branch, names in zip(branches, types, strict=True) if "object" in names
    )
    return len(tags) < 2 or any(
        all(name in values for values in tags) and _all_distinct(chain.from_iterable(values[name] for values in tags))
        for name in tags[0]
    )


def _branch_with_ref_resolved(branch: object, root: Mapping[str, object]) -> Mapping[str, object]:
    held: Final = _schema_at({"branch": branch}, "branch") or _EMPTY_SCHEMA
    ref: Final = held.get("$ref")
    target: Final = _resolve_local_schema_ref(root, ref) if isinstance(ref, str) else None
    if target is None:
        return held
    return {
        **target,
        **held,
        "properties": {**_schema_properties(target), **_schema_properties(held)},
        "required": [*_schema_required_names(target), *_schema_required_names(held)],
    }


def _declared_types(branch: Mapping[str, object]) -> frozenset[str]:
    declared: Final = _list_at(branch, "type") or (branch.get("type"),)
    return frozenset(name for name in declared if isinstance(name, str))


def _required_tag_values(branch: Mapping[str, object]) -> Mapping[str, frozenset[_TagValue]]:
    properties: Final = _schema_properties(branch)
    required: Final = _schema_required_names(branch)
    return {name: values for name in properties if name in required and (values := _literal_values(properties, name))}


def _literal_values(properties: Mapping[str, object], name: str) -> frozenset[_TagValue]:
    held: Final = _schema_at(properties, name) or _EMPTY_SCHEMA
    values: Final = (held["const"],) if "const" in held else _list_at(held, "enum")
    literals: Final = tuple(
        (isinstance(value, bool), value) for value in values if isinstance(value, (str, int, float))
    )
    return frozenset(literals) if len(literals) == len(values) else frozenset()


def _all_distinct(values: Iterable[object]) -> bool:
    listed: Final = tuple(values)
    return len(listed) == len(frozenset(listed))


def _node_without_rejected_regex(
    node: Mapping[str, object],
    rebuilt: Mapping[int, Mapping[str, object]],
    rejected: Callable[[str], bool],
) -> Mapping[str, object]:
    kept: Final = {
        key: _keyword_value_rebuilt(key, value, rebuilt, rejected)
        for key, value in node.items()
        if key != "pattern" or not isinstance(value, str) or not rejected(value)
    }
    if len(kept) == len(node) and all(kept[key] is node[key] for key in kept):
        return node
    dropped_pattern_properties: Final = _dropped_pattern_properties(node, kept, rebuilt)
    if not dropped_pattern_properties or kept.get("additionalProperties") is not False:
        return kept
    return {**kept, "additionalProperties": _any_of(dropped_pattern_properties)}


def _node_without_keywords(
    node: Mapping[str, object],
    rebuilt: Mapping[int, Mapping[str, object]],
    keywords: frozenset[str],
    drop_referencing_nots: bool,
) -> Mapping[str, object]:
    dropped: Final = (keywords | _NOT) if drop_referencing_nots and _not_holds_reference(node) else keywords
    kept: Final = {
        key: value if key == "not" else _keyword_value_rebuilt(key, value, rebuilt, _rejects_no_regex)
        for key, value in node.items()
        if key not in dropped
    }
    return node if len(kept) == len(node) and all(kept[key] is node[key] for key in kept) else kept


def _node_with_capped_keywords(
    node: Mapping[str, object],
    rebuilt: Mapping[int, Mapping[str, object]],
    root: Mapping[str, object],
    keywords: frozenset[str],
    maximum: int,
) -> Mapping[str, object]:
    uncapped: Final = _keywords_kept_uncapped(node, root)
    capped: Final = {
        key: value
        if key in uncapped
        else maximum
        if key in keywords and isinstance(value, (int, float)) and value > maximum
        else _keyword_value_rebuilt(key, value, rebuilt, _rejects_no_regex)
        for key, value in node.items()
    }
    return node if all(capped[key] is node[key] for key in capped) else capped


def _any_uncapped_subschema_holds_reference(schema: Mapping[str, object]) -> bool:
    components: Final = _schema_at(schema, "components")
    named: Final = _named_schemas(None if components is None else _schema_at(components, "schemas"))
    levels: Final = partial(_schema_levels_through, subschemas=partial(_subschemas_safe_to_cap, root=schema))
    bodies: Final = (schema, *(body for _, body in named))
    walked: Final = chain.from_iterable(islice(levels(body), _MAX_SCHEMA_NESTING) for body in bodies)
    return any(_uncapped_subschema_holds_reference(node, schema) for node in chain.from_iterable(walked))


def _uncapped_subschema_holds_reference(node: Mapping[str, object], root: Mapping[str, object]) -> bool:
    uncapped: Final = {key: node[key] for key in _keywords_kept_uncapped(node, root) if key in node}
    return any(not _REFERENCE_KEYWORDS.isdisjoint(sub) for sub in _schema_nodes(uncapped))


def _not_holds_reference(node: Mapping[str, object]) -> bool:
    return any(not _REFERENCE_KEYWORDS.isdisjoint(sub) for sub in _json_objects(node.get("not")))


def _rejects_no_regex(pattern: str) -> bool:
    return False


def _dropped_pattern_properties(
    node: Mapping[str, object],
    kept: Mapping[str, object],
    rebuilt: Mapping[int, Mapping[str, object]],
) -> tuple[object, ...]:
    before: Final = _schema_at(node, "patternProperties")
    after: Final = _schema_at(kept, "patternProperties")
    if before is None or after is None:
        return ()
    return tuple(rebuilt.get(id(sub), sub) for name, sub in before.items() if name not in after)


def _schema_at(container: Mapping[str, object], key: str) -> Mapping[str, object] | None:
    value: Final = container.get(key)
    return value if isinstance(value, dict) else None


def _any_of(schemas: tuple[object, ...]) -> object:
    return schemas[0] if len(schemas) == 1 else {"anyOf": list(schemas)}


def _keyword_value_rebuilt(
    key: str,
    value: object,
    rebuilt: Mapping[int, Mapping[str, object]],
    rejected: Callable[[str], bool],
) -> object:
    if key in _SUBSCHEMA_MAP_KEYWORDS and isinstance(value, dict):
        kept: Final = {
            name: rebuilt.get(id(sub), sub)
            for name, sub in value.items()
            if key != "patternProperties" or not isinstance(name, str) or not rejected(name)
        }
        return value if len(kept) == len(value) and all(kept[name] is value[name] for name in kept) else kept
    if key in _SUBSCHEMA_LIST_KEYWORDS and isinstance(value, list):
        items: Final = [rebuilt.get(id(sub), sub) for sub in value]
        return value if all(new is old for new, old in zip(items, value, strict=True)) else items
    if key in _SUBSCHEMA_KEYWORDS and isinstance(value, dict):
        return rebuilt.get(id(value), value)
    return value


def _is_not_python_regex(pattern: str) -> bool:
    try:
        re.compile(pattern)
    except (re.error, RecursionError):
        return True
    return False


_REGEX_LOOKAROUND_RE: Final = re.compile(r"\(\?<?[=!]")


def _uses_regex_lookaround(pattern: str) -> bool:
    return _REGEX_LOOKAROUND_RE.search(pattern) is not None


def flatten_combinators_and_drop_non_python_regex_patterns(schema: Mapping[str, object]) -> Mapping[str, object]:
    return flatten_top_level_schema_combinators(drop_non_python_regex_patterns(schema))


def tool_with_sanitized_parameters(
    tool: Mapping[str, object],
    sanitize: Callable[[Mapping[str, object]], Mapping[str, object]],
) -> Mapping[str, object]:
    """Run the tool's JSON schema through ``sanitize``: ``function.parameters`` on an
    OpenAI tool, ``input_schema`` on an Anthropic one. The same object comes back when
    nothing changed."""
    function: Final = _schema_at(tool, "function")
    if function is not None:
        parameters: Final = _schema_at(function, "parameters")
        if parameters is None:
            return tool
        sanitized_parameters: Final = sanitize(parameters)
        if sanitized_parameters is parameters:
            return tool
        return {**tool, "function": {**function, "parameters": sanitized_parameters}}
    input_schema: Final = _schema_at(tool, "input_schema")
    if input_schema is None:
        return tool
    sanitized_schema: Final = sanitize(input_schema)
    return tool if sanitized_schema is input_schema else {**tool, "input_schema": sanitized_schema}
