from collections.abc import Iterable, Iterator, Mapping
from dataclasses import replace
from itertools import chain, groupby
from types import MappingProxyType
from typing import Final

from litellm.proxy.agent_endpoints.agent_destinations import check_destinations, check_own_key, destinations
from litellm.proxy.agent_endpoints.agent_fields import (
    ADMIN_PARAMS,
    OAUTH_PARAMS,
    PARAMS,
    PROXY_CARD_FIELDS,
    Leaf,
    Path,
    is_public,
    leaves,
    name_of,
    public_url,
)
from litellm.proxy.agent_endpoints.agent_snapshot import (
    AgentSnapshot,
    FrozenJsonObject,
    FrozenJsonValue,
    canonical_json_bytes,
)
from litellm.proxy.agent_endpoints.change_refusal import Refused

_HALF_CREDENTIALS: Final = frozenset(("client_id", "tenant_id", "username", "auth_mode", "aws_role_name"))
_FLAT_OAUTH: Final = frozenset(("litellm_params", name) for name in OAUTH_PARAMS)
_ADMIN_COLUMNS: Final = frozenset(("static_headers", "extra_headers", "kill_switch"))
_UPSTREAM_ADDRESSES: Final = frozenset(
    ("agent_card_params", name) for name in ("url", "additionalInterfaces", "supportedInterfaces")
)
_PROPOSABLE: Final = frozenset(("agent_name", "agent_card_params", "litellm_params", "static_headers", "extra_headers"))
_NOT_PROPOSABLE: Final = MappingProxyType({"litellm_params": ADMIN_PARAMS, "agent_card_params": PROXY_CARD_FIELDS})


def _head(path: Path) -> str:
    return path[0]


def _nested(values: Mapping[Path, FrozenJsonValue]) -> FrozenJsonObject:
    """Rebuild an object from its settings. A setting inside a section wins over a value for the whole section."""

    def section(paths: tuple[Path, ...]) -> FrozenJsonValue:
        inside: Final = {path[1:]: values[path] for path in paths if len(path) > 1}
        return _nested(inside) if inside else values[paths[0]]

    by_head: Final = groupby(sorted(values, key=_head), _head)
    return MappingProxyType({head: section(tuple(paths)) for head, paths in by_head})


def displayed(snapshot: AgentSnapshot) -> FrozenJsonObject:
    """The whole configuration with a marker in place of each value that may not be shown."""
    return _nested({path: leaf.display for path, leaf in leaves(snapshot).items()})


def displayed_to_author(base: AgentSnapshot | None, proposed: AgentSnapshot) -> FrozenJsonObject:
    """``displayed``, without what the agents API keeps from members unless this proposal is where it came from."""
    own: Final = frozenset(path for path, _, _ in _changes(base, proposed))

    def visible(path: Path) -> bool:
        return path in own or not (path[0] in _ADMIN_COLUMNS or path[:2] in _UPSTREAM_ADDRESSES)

    return _nested({path: leaf.display for path, leaf in leaves(proposed).items() if visible(path)})


def _hidden(leaf: Leaf | None) -> bool:
    return leaf is not None and leaf.hides_something


def _same(old: FrozenJsonValue, new: FrozenJsonValue) -> bool:
    return canonical_json_bytes(old) == canonical_json_bytes(new)


def _sections(path: Path) -> Iterator[Path]:
    return (path[:end] for end in range(1, len(path)))


def _has_content(leaf: Leaf | None) -> bool:
    return leaf is not None and leaf.value is not None and leaf.value != {}


def _changes(base: AgentSnapshot | None, proposed: AgentSnapshot) -> tuple[tuple[Path, Leaf | None, Leaf | None], ...]:
    old: Final[Mapping[Path, Leaf]] = {} if base is None else leaves(base)
    new: Final = leaves(proposed)
    paths: Final = old.keys() | new.keys()
    sections: Final = frozenset(chain.from_iterable(map(_sections, paths)))

    def differs(path: Path, before: Leaf | None, after: Leaf | None) -> bool:
        if path in sections:
            # A section that was empty on one side is described by the settings it holds on the other.
            return _has_content(before) or _has_content(after)
        return before is None or after is None or not _same(before.value, after.value)

    pairs: Final = ((path, old.get(path), new.get(path)) for path in sorted(paths))
    return tuple((path, before, after) for path, before, after in pairs if differs(path, before, after))


def _header_names(base: AgentSnapshot | None, proposed: AgentSnapshot) -> FrozenJsonObject:
    def sources(snapshot: AgentSnapshot | None) -> Mapping[str, FrozenJsonObject]:
        if snapshot is None:
            return {}
        sent: Final = (snapshot.litellm_params or {}).get("extra_headers")
        return {
            "static_headers": snapshot.static_headers or {},
            "extra_headers": dict.fromkeys(snapshot.extra_headers or ()),
            "litellm_extra_headers": sent if isinstance(sent, Mapping) else {},
        }

    def compare(old: FrozenJsonObject, new: FrozenJsonObject) -> FrozenJsonObject:
        return {
            "added": tuple(sorted(new.keys() - old.keys())),
            "removed": tuple(sorted(old.keys() - new.keys())),
            "changed": tuple(sorted(name for name in old.keys() & new.keys() if old[name] != new[name])),
        }

    before, after = sources(base), sources(proposed)
    return {kind: compare(before.get(kind, {}), names) for kind, names in after.items()}


def review_diff(base: AgentSnapshot | None, proposed: AgentSnapshot) -> FrozenJsonObject:
    """What a reviewer decides on. Every changed setting appears, by its value or as a change to a hidden one."""

    def text(leaf: Leaf | None) -> str | None:
        # A browser turns 1.0 into 1 and rounds large integers, so it gets the exact text.
        return None if leaf is None else canonical_json_bytes(leaf.display).decode()

    changes: Final = _changes(base, proposed)
    old, new = destinations(base), destinations(proposed)
    return MappingProxyType(
        {
            "changed_public_fields": {
                name_of(path): {"old_json": text(before), "proposed_json": text(after)}
                for path, before, after in changes
                if is_public(path) and text(before) != text(after)
            },
            "protected_changes": tuple(
                {
                    "path": name_of(path),
                    "change": "modified"
                    if _hidden(before) and _hidden(after)
                    else "added"
                    if _hidden(after)
                    else "removed",
                }
                for path, before, after in changes
                if _hidden(before) or _hidden(after)
            ),
            "destinations": {
                field: {
                    "old": public_url(old[field]) if field in old else None,
                    "proposed": public_url(new[field]) if field in new else None,
                    "changed": old.get(field) != new.get(field),
                }
                for field in sorted(old.keys() | new.keys())
            },
            "header_names": _header_names(base, proposed),
        }
    )


def suggested_change(base: AgentSnapshot | None, proposed: AgentSnapshot) -> FrozenJsonObject:
    """The visible part of what an author proposed, ready to edit and submit again. A null removes a setting."""
    new: Final = leaves(proposed)
    kept: Final = frozenset(chain.from_iterable((path, *_sections(path)) for path in new))

    def target(path: Path, leaf: Leaf | None) -> Path:
        # A section that went away as a whole would stay behind empty if only its settings were removed.
        gone: Final = (section for section in _sections(path) if leaf is None and section not in kept)
        return next(gone, path)

    def changed_shape(path: Path, leaf: Leaf | None) -> bool:
        return (leaf is None and path in kept) or any(_has_content(new.get(section)) for section in _sections(path))

    def listed(path: Path) -> bool:
        return path[1] in PARAMS and (len(path) == 2 or PARAMS[path[1]] != "oauth" or path[2] in OAUTH_PARAMS)

    def resubmittable(path: Path, leaf: Leaf | None) -> bool:
        if path[0] not in _PROPOSABLE or (path[0] == "agent_name" and base is not None):
            return False
        if path[1:2] and path[1] in _NOT_PROPOSABLE.get(path[0], ()):
            return False
        if leaf is None:
            # Removing a secret shows nothing of it.
            return is_public(path) or path[0] == "static_headers" or (path[0] == "litellm_params" and listed(path))
        if not is_public(path) or leaf.hides_something:
            return False
        # A new agent has every column, used or not. Inside a card, even an empty object may be required.
        unused: Final = leaf.value is None or (len(path) == 1 and leaf.value == {})
        return base is not None or not unused

    found: Final = _changes(base, proposed)
    changes: Final = ((target(path, after), after) for path, _, after in found if not changed_shape(path, after))
    return _nested(
        {path: None if after is None else after.value for path, after in changes if resubmittable(path, after)}
    )


def _survives_restore(path: Path) -> bool:
    """A credential cannot be shown for review, so a restore keeps the live one and the account it belongs to."""
    if path[0] != "litellm_params" or len(path) == 1:
        return not is_public(path)
    return not is_public(path) or path[1] in ADMIN_PARAMS or path[-1] in _HALF_CREDENTIALS


def _credential_sections(paths: Iterable[Path]) -> frozenset[Path]:
    """Sections that hold a credential. Its other settings are no use without it, so they come from one version."""
    return frozenset(
        path[:2] for path in paths if path[0] == "litellm_params" and len(path) > 2 and _survives_restore(path)
    )


def restored(live: AgentSnapshot, source: AgentSnapshot) -> AgentSnapshot | Refused:
    """The agent with its earlier card and parameters, its current credentials, and everything else as it is now."""

    def restorable(snapshot: AgentSnapshot) -> Mapping[Path, Leaf]:
        return {
            path: leaf for path, leaf in leaves(snapshot).items() if path[0] in ("agent_card_params", "litellm_params")
        }

    current, earlier = restorable(live), restorable(source)
    one_sided: Final = _credential_sections(current) ^ _credential_sections(earlier)

    switched_oauth: Final = ("litellm_params", "databricks_oauth") in one_sided

    def live_only(path: Path) -> bool:
        if switched_oauth and path[:2] in _FLAT_OAUTH:
            return True
        return _survives_restore(path) or path[:2] in one_sided

    chosen: Final = _nested(
        {
            **{path: leaf.value for path, leaf in earlier.items() if not live_only(path)},
            **{path: leaf.value for path, leaf in current.items() if live_only(path)},
        }
    )
    card, params = chosen.get("agent_card_params", {}), chosen.get("litellm_params", {})
    candidate: Final = replace(
        live,
        agent_card_params=card if isinstance(card, Mapping) else None,
        litellm_params=params if isinstance(params, Mapping) else None,
    ).normalized()
    if any(_hidden(before) or _hidden(after) for _, before, after in _changes(live, candidate)):
        return Refused("review_required", "Restoring this version would change protected values.")
    # The earlier version's own key does not come back, so the proxy's key must not take its place there.
    uses_proxy_key: Final = check_own_key(live, candidate) and check_own_key(source, candidate)
    return check_destinations(live, candidate) or uses_proxy_key or candidate
