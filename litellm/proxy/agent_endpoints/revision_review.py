from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import fields, replace
from types import MappingProxyType
from typing import Final, Literal, TypeAlias

from litellm.constants import REDACTED_BY_LITELM_STRING
from litellm.proxy.agent_endpoints.agent_revision import (
    FrozenJsonValue,
    ManagedAgentSnapshot,
    Refused,
    canonical_json_bytes,
)
from litellm.proxy.agent_endpoints.proposal_config import retained_secrets
from litellm.proxy.agent_endpoints.revision_policy import (
    DestinationValidator,
    Projection,
    check_destinations,
    destination_path,
    destinations,
    is_protected,
    public_text,
)

Audience: TypeAlias = Literal["owner", "reviewer"]
_KEEP: Final = frozenset(("identity", "make_public", "is_public", "client_id", "auth_mode", "username"))


def _redact(value: FrozenJsonValue, private: bool = False) -> FrozenJsonValue:
    if isinstance(value, Mapping):
        return MappingProxyType({key: _redact(item, private or is_protected(key)) for key, item in value.items()})
    if isinstance(value, tuple):
        return tuple(_redact(item, private) for item in value)
    if private and value is not None:
        return REDACTED_BY_LITELM_STRING
    return public_text(value) if isinstance(value, str) else value


def _projection(snapshot: ManagedAgentSnapshot) -> Projection:
    return MappingProxyType({column.name: getattr(snapshot, column.name) for column in fields(snapshot)})


def present_snapshot(snapshot: ManagedAgentSnapshot, audience: Audience) -> Projection:
    params: Final = snapshot.litellm_params
    visible: Final = (
        params if params is None or audience == "reviewer" else {k: v for k, v in params.items() if k != "identity"}
    )
    return MappingProxyType(
        {
            **_projection(snapshot),
            "agent_name": public_text(snapshot.agent_name),
            "agent_card_params": _redact(snapshot.agent_card_params),
            "litellm_params": _redact(visible),
            "static_headers": _redact(snapshot.static_headers, True),
            "kill_switch": _redact(snapshot.kill_switch) if audience == "reviewer" else None,
        }
    )


def _child(path: str, key: str) -> str:
    escaped: Final = key.replace("\\", "\\\\").replace(".", "\\.").replace("[", "\\[")
    return f"{path}.{escaped}" if path else escaped


def _protected_leaves(
    value: FrozenJsonValue, path: str = "", private: bool = False
) -> Iterator[tuple[str, FrozenJsonValue]]:
    if isinstance(value, Mapping):
        for key, item in value.items():
            sensitive = is_protected(key) and not (not path and key == "extra_headers")
            yield from _protected_leaves(item, _child(path, key), private or sensitive)
    elif isinstance(value, tuple):
        for index, child in enumerate(value):
            yield from _protected_leaves(child, f"{path}[{index}]", private)
    elif value is not None:
        redacted = isinstance(value, str) and public_text(value) != value
        if private or redacted:
            yield path, value


def _public_fields(value: Projection, path: str = "") -> Iterator[tuple[str, FrozenJsonValue]]:
    for key, item in value.items():
        if is_protected(key) and (path or key != "extra_headers"):
            continue
        name = _child(path, key)
        if isinstance(item, Mapping) and item:
            yield from _public_fields(item, name)
        else:
            yield name, item


def _changed(old: Projection, new: Projection) -> tuple[str, ...]:
    return tuple(
        sorted(
            key
            for key in old.keys() | new.keys()
            if key not in old or key not in new or canonical_json_bytes(old[key]) != canonical_json_bytes(new[key])
        )
    )


def _public_delta(before: Projection, after: Projection) -> Projection:
    def changed(key: str) -> FrozenJsonValue:
        old, new = before.get(key), after.get(key)
        if isinstance(new, Mapping):
            return _public_delta(old if isinstance(old, Mapping) else {}, new)
        return new

    return MappingProxyType(
        {
            key: changed(key)
            for key in _changed(before, after)
            if not is_protected(key) and key not in ("identity", "make_public", "is_public")
        }
    )


def suggested_change(base: ManagedAgentSnapshot | None, candidate: ManagedAgentSnapshot) -> Projection:
    """Reopen only the author's public edits. Never prefill a patch with inherited values."""
    old: Final[Projection] = present_snapshot(base, "owner") if base else {}
    new: Final = present_snapshot(candidate, "owner")
    card: Final = new.get("agent_card_params")
    if base is None:
        supplied: Final = {
            key: value
            for key, value in (card.items() if isinstance(card, Mapping) else ())
            if key not in ("supportedInterfaces", "securitySchemes", "security")
        }
        return MappingProxyType(
            {
                "agent_name": new["agent_name"],
                **({"agent_card_params": MappingProxyType(supplied)} if supplied else {}),
                **_public_delta({}, {"litellm_params": new["litellm_params"]}),
                **({"extra_headers": new["extra_headers"]} if new["extra_headers"] is not None else {}),
            }
        )
    return MappingProxyType(
        {
            **_public_delta(
                {key: old[key] for key in ("agent_card_params", "litellm_params")},
                {key: new[key] for key in ("agent_card_params", "litellm_params")},
            ),
            **({"extra_headers": new["extra_headers"]} if new["extra_headers"] != old["extra_headers"] else {}),
        }
    )


def _headers(snapshot: ManagedAgentSnapshot | None, key: str) -> Projection:
    if snapshot is None:
        return {}
    if key == "extra_headers":
        return {name: None for name in snapshot.extra_headers or ()}
    if key == "static_headers":
        return snapshot.static_headers or {}
    headers: Final = (snapshot.litellm_params or {}).get("extra_headers")
    return headers if isinstance(headers, Mapping) else {}


def _header_diff(base: ManagedAgentSnapshot | None, proposed: ManagedAgentSnapshot, key: str) -> Projection:
    old, new = _headers(base, key), _headers(proposed, key)
    modified: Final = tuple(sorted(k for k in old.keys() & new.keys() if old[k] != new[k]))
    return MappingProxyType(
        {
            "old": tuple(sorted(old)),
            "proposed": tuple(sorted(new)),
            "added": tuple(sorted(new.keys() - old.keys())),
            "removed": tuple(sorted(old.keys() - new.keys())),
            **({} if key == "extra_headers" else {"changed": modified}),
        }
    )


def _review_pair(before: Projection, after: Projection, key: str) -> Projection:
    # A browser's JSON parser collapses 1.0 into 1 and rounds large integers.
    return MappingProxyType(
        {
            "old": before.get(key),
            "proposed": after.get(key),
            "old_json": canonical_json_bytes(before[key]).decode() if key in before else None,
            "proposed_json": canonical_json_bytes(after[key]).decode() if key in after else None,
        }
    )


def build_review_diff(
    base_snapshot: ManagedAgentSnapshot | None, proposed_snapshot: ManagedAgentSnapshot
) -> Projection:
    old: Final = None if base_snapshot is None else present_snapshot(base_snapshot, "reviewer")
    new: Final = present_snapshot(proposed_snapshot, "reviewer")
    before, after = dict(_public_fields(old or {})), dict(_public_fields(new))
    previous, current = destinations(base_snapshot), destinations(proposed_snapshot)
    secrets: Final = dict(_protected_leaves(_projection(base_snapshot))) if base_snapshot else {}
    updated: Final = dict(_protected_leaves(_projection(proposed_snapshot)))
    return MappingProxyType(
        {
            "public_fields": MappingProxyType({"old": old, "proposed": new}),
            "changed_public_fields": MappingProxyType(
                {key: _review_pair(before, after, key) for key in _changed(before, after)}
            ),
            "destinations": MappingProxyType(
                {
                    key: MappingProxyType(
                        {
                            "old": destination_path(previous.get(key)),
                            "proposed": destination_path(current.get(key)),
                            "changed": previous.get(key) != current.get(key),
                        }
                    )
                    for key in sorted(previous.keys() | current.keys())
                }
            ),
            "header_names": MappingProxyType(
                {
                    key: _header_diff(base_snapshot, proposed_snapshot, key)
                    for key in ("static_headers", "extra_headers", "litellm_extra_headers")
                }
            ),
            "protected_changes": tuple(
                MappingProxyType(
                    {
                        "path": key,
                        "change": "added" if key not in secrets else "removed" if key not in updated else "modified",
                    }
                )
                for key in _changed(secrets, updated)
            ),
        }
    )


def _restore_value(live: FrozenJsonValue, historic: FrozenJsonValue) -> FrozenJsonValue:
    if isinstance(historic, Mapping) or (historic is None and isinstance(live, Mapping)):
        return _restore_map(
            live if isinstance(live, Mapping) else None, historic if isinstance(historic, Mapping) else None
        )
    if isinstance(historic, tuple):
        return tuple(_restore_value(None, item) for item in historic)
    return historic


def _restore_map(live: Projection | None, historic: Projection | None) -> Projection | None:
    current, source = live or {}, historic or {}
    kept: Final = {key: item for key, item in current.items() if key in _KEEP or is_protected(key)}
    keys: Final = tuple(k for k in current.keys() | source.keys() if k not in _KEEP and not is_protected(k))
    restored: Final = {
        key: value
        for key in keys
        if (value := _restore_value(current.get(key), source.get(key))) is not None or key in source
    }
    return MappingProxyType({**restored, **kept}) if historic is not None or restored or kept else None


def prepare_restore(
    live_snapshot: ManagedAgentSnapshot,
    source_snapshot: ManagedAgentSnapshot,
    *,
    destination_validator: DestinationValidator | None = None,
) -> ManagedAgentSnapshot | Refused:
    candidate: Final = replace(
        live_snapshot,
        agent_card_params=_restore_map(live_snapshot.agent_card_params, source_snapshot.agent_card_params),
        litellm_params=_restore_map(live_snapshot.litellm_params, source_snapshot.litellm_params),
    )
    if _changed(dict(_protected_leaves(_projection(candidate))), dict(_protected_leaves(_projection(live_snapshot)))):
        return Refused(409, "review_required", "Restoring this version would change protected values.")
    error: Final = check_destinations(
        live_snapshot,
        candidate,
        carries_secrets=retained_secrets(live_snapshot, candidate),
        validate=destination_validator,
    )
    return candidate if error is None else replace(error, http_status=409, code="review_required")
