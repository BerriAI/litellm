"""Pure layering and dot-path key-locking merge engine for coding-agent policies."""

import functools
import itertools
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, Literal, TypeAlias

from pydantic import BaseModel, ConfigDict, JsonValue, TypeAdapter

ScopeType: TypeAlias = Literal["global", "org", "team", "user"]

SCOPE_ORDER: Final[tuple[ScopeType, ...]] = ("global", "org", "team", "user")
JSON_MAPPING_ADAPTER: Final[TypeAdapter[Mapping[str, JsonValue]]] = TypeAdapter(Mapping[str, JsonValue])


class KeyProvenance(BaseModel):
    model_config = ConfigDict(frozen=True)

    set_by: str
    locked_by: str | None = None


@dataclass(frozen=True, slots=True)
class PolicyLayer:
    scope_type: ScopeType
    scope_id: str
    config: Mapping[str, JsonValue]
    locked_keys: tuple[str, ...] = ()

    @property
    def label(self) -> str:
        if self.scope_type == "global" and not self.scope_id:
            return "global"
        return f"{self.scope_type}:{self.scope_id}"


@dataclass(frozen=True, slots=True)
class MergedPolicy:
    layers_applied: tuple[str, ...]
    config: Mapping[str, JsonValue]
    provenance: Mapping[str, KeyProvenance]
    locked_keys: tuple[str, ...]


def _is_path_locked(path: str, locked_by: Mapping[str, str]) -> bool:
    if path in locked_by:
        return True
    parts: Final = path.split(".")
    return any(".".join(parts[:idx]) in locked_by for idx in range(1, len(parts)))


def _canonical_json(value: JsonValue) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _concat_dedup(base: Sequence[JsonValue], override: Sequence[JsonValue]) -> Sequence[JsonValue]:
    seen_base: Final = frozenset(_canonical_json(item) for item in base)
    extra_pairs: Final = tuple(
        (_canonical_json(item), item) for item in override if _canonical_json(item) not in seen_base
    )
    deduped_extra: Final = tuple(
        item for idx, (key, item) in enumerate(extra_pairs) if key not in {k for k, _ in extra_pairs[:idx]}
    )
    return [*base, *deduped_extra]


def _iter_leaf_paths(value: JsonValue, root_path: str) -> tuple[str, ...]:
    frontier: tuple[tuple[str, JsonValue], ...] = ((root_path, value),)  # rebind-ok: iterative BFS stack over JSON tree
    leaves: tuple[str, ...] = ()  # rebind-ok: iterative BFS accumulation without recursion
    while frontier:
        next_frontier = tuple(
            (f"{node_path}.{key}" if node_path else key, child)
            for node_path, node_val in frontier
            if isinstance(node_val, dict) and node_val
            for key, child in node_val.items()
        )  # comprehension-ok: flat BFS expansion of one JSON depth level
        new_leaves = tuple(
            node_path for node_path, node_val in frontier if not (isinstance(node_val, dict) and node_val) and node_path
        )
        leaves = (*leaves, *new_leaves)
        frontier = next_frontier
    return leaves


def _record_leaf_provenance(
    value: JsonValue,
    path: str,
    layer_label: str,
) -> Mapping[str, KeyProvenance]:
    return MappingProxyType({leaf: KeyProvenance(set_by=layer_label) for leaf in _iter_leaf_paths(value, path)})


def _merge_value(
    base: JsonValue,
    override: JsonValue,
    path: str,
    layer_label: str,
    locked_by: Mapping[str, str],
) -> tuple[JsonValue, Mapping[str, KeyProvenance]]:
    if _is_path_locked(path, locked_by):
        return base, MappingProxyType({})
    if isinstance(base, dict) and isinstance(override, dict):
        merged_dict, prov = _merge_dicts(base, override, path, layer_label, locked_by)
        return dict(merged_dict), prov
    if isinstance(base, list) and isinstance(override, list):
        combined: Final = _concat_dedup(base, override)
        changed: Final = len(combined) != len(base)
        prov_update: Final[Mapping[str, KeyProvenance]] = (
            MappingProxyType({path: KeyProvenance(set_by=layer_label)}) if changed else MappingProxyType({})
        )
        return list(combined), prov_update
    if isinstance(base, (dict, list)):
        return base, MappingProxyType({})
    if isinstance(override, dict):
        merged_dict, prov = _merge_dicts({}, override, path, layer_label, locked_by)
        if not merged_dict and override:
            return base, MappingProxyType({})
        if not merged_dict:
            return {}, MappingProxyType({path: KeyProvenance(set_by=layer_label)})
        return dict(merged_dict), prov
    return override, MappingProxyType({path: KeyProvenance(set_by=layer_label)})


def _merge_dicts(
    base: Mapping[str, JsonValue],
    override: Mapping[str, JsonValue],
    prefix: str,
    layer_label: str,
    locked_by: Mapping[str, str],
) -> tuple[Mapping[str, JsonValue], Mapping[str, KeyProvenance]]:
    all_keys: Final = tuple(dict.fromkeys((*base.keys(), *override.keys())))
    results: Final = tuple(_merge_single_key(key, base, override, prefix, layer_label, locked_by) for key in all_keys)
    merged: Final = MappingProxyType({key: value for key, value, _ in results if key is not None})
    prov_groups: Final = tuple(prov_map.items() for _, _, prov_map in results)
    return merged, MappingProxyType(dict(itertools.chain.from_iterable(prov_groups)))


def _merge_single_key(
    key: str,
    base: Mapping[str, JsonValue],
    override: Mapping[str, JsonValue],
    prefix: str,
    layer_label: str,
    locked_by: Mapping[str, str],
) -> tuple[str | None, JsonValue, Mapping[str, KeyProvenance]]:
    child_path: Final = f"{prefix}.{key}" if prefix else key
    if key not in override:
        return key, base[key], MappingProxyType({})
    if key not in base:
        if _is_path_locked(child_path, locked_by):
            return None, None, MappingProxyType({})
        override_val: Final = override[key]
        if isinstance(override_val, dict):
            merged_dict, prov = _merge_dicts({}, override_val, child_path, layer_label, locked_by)
            if not merged_dict and override_val:
                return None, None, MappingProxyType({})
            if not merged_dict:
                return key, {}, MappingProxyType({child_path: KeyProvenance(set_by=layer_label)})
            return key, dict(merged_dict), prov
        return key, override_val, _record_leaf_provenance(override_val, child_path, layer_label)
    merged_val, prov = _merge_value(base[key], override[key], child_path, layer_label, locked_by)
    return key, merged_val, prov


def _apply_layer(
    state: tuple[Mapping[str, JsonValue], Mapping[str, KeyProvenance], Mapping[str, str]],
    layer: PolicyLayer,
) -> tuple[Mapping[str, JsonValue], Mapping[str, KeyProvenance], Mapping[str, str]]:
    current_config, current_prov, current_locks = state
    next_config, prov_updates = _merge_dicts(current_config, layer.config, "", layer.label, current_locks)
    replaced_parents: Final = frozenset(
        path for path in current_prov if any(new_path.startswith(f"{path}.") for new_path in prov_updates)
    )
    merged_prov: Final = {
        **{path: prov for path, prov in current_prov.items() if path not in replaced_parents},
        **prov_updates,
    }
    new_locks: Final = {
        key: layer.label for key in layer.locked_keys if key and not _is_path_locked(key, current_locks)
    }
    next_locks: Final = MappingProxyType({**current_locks, **new_locks})
    return next_config, MappingProxyType(merged_prov), next_locks


def _attach_lock_provenance(
    provenance: Mapping[str, KeyProvenance],
    locked_by: Mapping[str, str],
) -> Mapping[str, KeyProvenance]:
    def _effective_locker(path: str) -> str | None:
        if path in locked_by:
            return locked_by[path]
        parts: Final = path.split(".")
        matches: Final = tuple(
            locked_by[".".join(parts[:idx])] for idx in range(1, len(parts)) if ".".join(parts[:idx]) in locked_by
        )
        return matches[0] if matches else None

    updated: Final = {
        path: prov.model_copy(update={"locked_by": _effective_locker(path)}) for path, prov in provenance.items()
    }
    lock_only: Final = {
        path: KeyProvenance(set_by=locker, locked_by=locker)
        for path, locker in locked_by.items()
        if path not in updated
    }
    return MappingProxyType({**updated, **lock_only})


def merge_policy_layers(layers: Sequence[PolicyLayer]) -> MergedPolicy:
    initial: Final[tuple[Mapping[str, JsonValue], Mapping[str, KeyProvenance], Mapping[str, str]]] = (
        MappingProxyType({}),
        MappingProxyType({}),
        MappingProxyType({}),
    )
    config, provenance, locked_by = functools.reduce(_apply_layer, layers, initial)
    final_provenance: Final = _attach_lock_provenance(provenance, locked_by)
    return MergedPolicy(
        layers_applied=tuple(layer.label for layer in layers),
        config=config,
        provenance=final_provenance,
        locked_keys=tuple(locked_by.keys()),
    )


def extract_claude_code_settings(merged: MergedPolicy) -> Mapping[str, JsonValue] | None:
    raw: Final = merged.config.get("claude_code")
    if not isinstance(raw, dict):
        return None
    return JSON_MAPPING_ADAPTER.validate_python(raw)
