"""Team-scoped (BYOK) model-name translation for the model listing endpoints.

`/v1/models`, `/models`, and `GET /v1/models/{id}` should surface the public
`team_public_model_name` rather than the internal routing key
`model_name_{team_id}_{uuid}`, consistent with `/v1/model/info`. The internal
key still routes regardless; this is a presentation-layer swap only and does not
touch access-group or auth semantics (see issue #28382). Operators can pin the
legacy internal names with `general_settings.use_team_public_model_name: false`.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Container, Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import reduce
from itertools import chain
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, cast

from pydantic import TypeAdapter, ValidationError

import litellm
from litellm.constants import CLAUDE_CODE_CLIENT, GATEWAY_CLIENT_HEADER
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.litellm_core_utils.routing_common_utils import resolve_model_group_alias
from litellm.rust_bridge import _rust

if TYPE_CHECKING:
    from litellm.router import Router
    from litellm.router_api import RouterRegistry
    from litellm.types.proxy.model_listing import ModelInfoResponse
    from litellm.types.router import DeploymentTypedDict

_ALIAS_ENTRIES: Final = TypeAdapter(Mapping[object, object])
_DESCRIPTION_BATCH: Final = 256
_NO_ALIASES: Final[Mapping[str, str]] = MappingProxyType({})
claude_code_looks_listed: Final = _rust.claude_code_looks_listed
claude_code_picker_accepts: Final = _rust.claude_code_picker_accepts


def configured_display_names(
    entries: Sequence[tuple[str, str]],
    llm_router: Router | None,
) -> Mapping[str, str]:
    """response_id -> configured `model_info.display_name` for the listing entries
    that have one.

    Metadata is looked up by each entry's internal lookup id (so team-scoped rows
    resolve), while the returned map is keyed by the public response id the
    Anthropic-shaped listing is built from. Entries without a configured name are
    omitted so the listing falls back to the id itself.
    """
    if llm_router is None:
        return MappingProxyType({})
    registry: Final = llm_router.registry()
    resolved: Final = (
        (response_id, registry.group(lookup_id, field="display_name")) for response_id, lookup_id in entries
    )
    return MappingProxyType(
        {response_id: display_name for response_id, display_name in resolved if display_name is not None}
    )


def configured_descriptions(
    entries: Sequence[tuple[str, str]],
    llm_router: Router | None,
    *,
    team_id: str | None,
    include_all_teams: bool = False,
) -> Mapping[str, str]:
    """response_id -> the first non-empty `model_info.description` of an active deployment `team_id` may use,
    read the way the router resolves the name, a `model_group_alias` first, then the team's own deployments of the
    name, else the shared ones. The router sends a team's requests to its own deployments of the name whenever it
    has any, paused ones included, so those alone describe it, and the name has no description when none of the
    active ones sets one. A wildcard route keeps its own description, and the names it expands to have none.
    Entries with none are omitted."""
    if llm_router is None:
        return MappingProxyType({})
    registry: Final = llm_router.registry()
    team_positions: Final[Mapping[tuple[str, str], Sequence[int]]] = (
        MappingProxyType({}) if team_id is None else registry.index("team_model")
    )
    aliases: Final = registry.aliases()
    descriptions: Final = (
        (response_id, _description(registry, team_positions, aliases, lookup_id, team_id, include_all_teams))
        for response_id, lookup_id in entries
    )
    return MappingProxyType(
        {response_id: description for response_id, description in descriptions if description is not None}
    )


async def configured_descriptions_in_batches(
    entries: Sequence[tuple[str, str]],
    llm_router: Router | None,
    *,
    team_id: str | None,
    include_all_teams: bool = False,
) -> Mapping[str, str]:
    """`configured_descriptions` read a batch at a time on the event loop with a yield before each batch, so a large
    listing never holds the loop for long and the router's indexes, which reload in place, are only read from its
    thread."""
    parts: Final = tuple(
        [
            await _described_batch(entries[start : start + _DESCRIPTION_BATCH], llm_router, team_id, include_all_teams)
            for start in range(0, len(entries), _DESCRIPTION_BATCH)
        ]
    )
    return MappingProxyType(dict(chain.from_iterable(part.items() for part in parts)))


async def _described_batch(
    batch: Sequence[tuple[str, str]], llm_router: Router | None, team_id: str | None, include_all_teams: bool
) -> Mapping[str, str]:
    await asyncio.sleep(0)
    return configured_descriptions(batch, llm_router, team_id=team_id, include_all_teams=include_all_teams)


def _model_info(deployment: Mapping[str, object]) -> Mapping[str, object]:
    return as_str_mapping(deployment.get("model_info")) or MappingProxyType({})


def _team_rows(
    registry: RouterRegistry,
    team_positions: Mapping[tuple[str, str], Sequence[int]],
    lookup_id: str,
    team_id: str | None,
) -> tuple[DeploymentTypedDict, ...]:
    if team_id is None or (team_id, lookup_id) not in team_positions:
        return ()
    return tuple(
        deployment
        for deployment in registry.deployments(lookup_id, source="group", team_id=team_id) or ()
        if _model_info(deployment).get("team_id") == team_id
    )


def _description(
    registry: RouterRegistry,
    team_positions: Mapping[tuple[str, str], Sequence[int]],
    aliases: Mapping[str, object],
    lookup_id: str,
    team_id: str | None,
    include_all_teams: bool,
) -> str | None:
    target: Final = resolve_model_group_alias(aliases, lookup_id)
    own: Final = _usable(
        registry, _team_rows(registry, team_positions, target or lookup_id, team_id), team_id, include_all_teams
    )
    if own:
        return _first_description(own)
    shared: Final = (
        registry.deployments(lookup_id, source="named")
        if target is None
        else registry.deployments(lookup_id, source="alias", team_id=team_id)
    )
    return _first_description(_usable(registry, tuple(shared or ()), team_id, include_all_teams))


def _usable(
    registry: RouterRegistry,
    deployments: Sequence[DeploymentTypedDict],
    team_id: str | None,
    include_all_teams: bool,
) -> tuple[DeploymentTypedDict, ...]:
    return tuple(
        deployment for deployment in deployments if include_all_teams or registry.includes(deployment, team_id=team_id)
    )


def _first_description(deployments: Iterable[Mapping[str, object]]) -> str | None:
    descriptions: Final = (
        _model_info(deployment).get("description")
        for deployment in deployments
        if _model_info(deployment).get("blocked") is not True
    )
    return next((description for description in descriptions if isinstance(description, str) and description), None)


def is_claude_code_client(headers: Mapping[str, str]) -> bool:
    """Claude Code itself, or a client asking for its view of the listing the way Ramp Router's does"""
    from litellm.llms.anthropic.common_utils import is_claude_code_user_agent

    return (
        is_claude_code_user_agent(headers.get("user-agent", ""))
        or headers.get(GATEWAY_CLIENT_HEADER, "").lower() == CLAUDE_CODE_CLIENT
    )


def claude_code_view_ids(
    rows: Sequence[ModelInfoResponse],
    headers: Mapping[str, str],
    routing_names: Container[str],
) -> Mapping[str, str]:
    """served id -> Claude Code id for the requested listing view"""
    if not is_claude_code_client(headers):
        return MappingProxyType({})
    return MappingProxyType(
        {row["id"]: _rust.claude_code_listed_id(row["id"], row.get("max_input_tokens"), routing_names) for row in rows}
    )


@dataclass(frozen=True, slots=True)
class ClaudeCodeRoutingNames:
    """Existing routes always own their names, including aliases and wildcard routes."""

    llm_router: Router | None
    team_id: str | None = None
    alias_maps: tuple[object, ...] = ()

    def __contains__(self, name: object) -> bool:
        if not isinstance(name, str):
            return False
        if name in litellm.model_alias_map or any(
            isinstance(aliases, Mapping) and name in aliases for aliases in self.alias_maps
        ):
            return True
        if self.llm_router is None:
            return False
        registry: Final = self.llm_router.registry()
        return (
            name in registry.aliases()  # pyright: ignore[reportUnknownMemberType]  # registry().aliases() is the untyped model_group_alias dict
            or registry.has_deployment(name)
            or bool(registry.names(name, kind="route_candidates", team_id=self.team_id))
        )


@dataclass(frozen=True, slots=True)
class CallerAliases:
    """The caller's `team` and `key` alias maps, the names `/v1/models` lists for it, `router`,
    its key's or team's `router_settings.model_group_alias`, and `team_id`, the key's team.
    `rewrite` are the maps `/chat/completions` rewrites its model through after auth's `router`
    rewrite, in the order it applies them: the team's, the key's in `add_litellm_data_to_request`,
    then the global `model_alias_map` and the key's again in `common_processing_pre_call_logic`,
    which ends with `router` again."""

    team: object
    key: object
    router: object = None
    team_id: str | None = None

    @property
    def own(self) -> tuple[object, ...]:
        return (self.team, self.key)

    @property
    def rewrite(self) -> tuple[object, ...]:
        return (self.team, self.key, litellm.model_alias_map, self.key)


@dataclass(frozen=True, slots=True)
class DeployedModelGroups:
    """Names the router serves `team_id` from deployments of their own, directly or as a
    `model_group_alias`, leaving out the `hidden` names, groups `/v1/models` does not list, and,
    when a listing callback runs, every name outside `callback_kept`, since it never judged those."""

    llm_router: Router | None
    hidden: Container[str] = frozenset[str]()
    team_id: str | None = None
    callback_kept: Container[str] | None = None

    def __contains__(self, name: object) -> bool:
        if not isinstance(name, str) or self.llm_router is None or name in self.hidden:
            return False
        if self.callback_kept is not None and name not in self.callback_kept:
            return False
        registry: Final = self.llm_router.registry()
        group: Final = registry.resolve(name)
        return group not in self.hidden and any(
            registry.includes(deployment, team_id=self.team_id)
            for deployment in registry.deployments(group, source="all")
        )


def caller_alias_maps(
    key_aliases: object,
    team_aliases: object,
    key_team_id: str | None,
    listed_team_id: str | None,
    router_aliases: object = None,
) -> CallerAliases:
    """Team aliases count only when listing the team the key authenticated as."""
    if listed_team_id is not None and listed_team_id != key_team_id:
        return CallerAliases(None, key_aliases, router_aliases)
    return CallerAliases(team_aliases, key_aliases, router_aliases, key_team_id)


def alias_map(aliases: object) -> Mapping[str, str]:
    try:
        entries: Final = _ALIAS_ENTRIES.validate_python(aliases)
    except ValidationError:
        return _NO_ALIASES
    return MappingProxyType(
        {alias: target for alias, target in entries.items() if isinstance(alias, str) and isinstance(target, str)}
    )


def _router_alias_map(aliases: object) -> Mapping[str, str]:
    try:
        entries: Final = _ALIAS_ENTRIES.validate_python(aliases, strict=True)
    except ValidationError:
        return _NO_ALIASES
    targets: Final = ((alias, resolve_model_group_alias(entries, alias)) for alias in entries if isinstance(alias, str))
    return MappingProxyType({alias: target for alias, target in targets if target is not None})


def _hidden_aliases(aliases: object) -> frozenset[str]:
    try:
        entries: Final = _ALIAS_ENTRIES.validate_python(aliases, strict=True)
    except ValidationError:
        return frozenset()
    return frozenset(
        alias
        for alias, entry in entries.items()
        if isinstance(alias, str)
        and isinstance(entry, Mapping)
        and cast(Mapping[str, object], entry).get("hidden") is True  # cast-ok: isinstance-checked alias entry
    )


def _alias_names(alias_maps: Sequence[Mapping[str, str]]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(chain.from_iterable(alias_maps)))


@dataclass(frozen=True, slots=True)
class _AliasLayer:
    aliases: Mapping[str, str]
    checks_target: bool


def _alias_layers(aliases: CallerAliases) -> tuple[_AliasLayer, ...]:
    """The maps `/chat/completions` rewrites its model through, in order, each marked when auth
    checks the caller's access to the model it rewrites to instead of the requested one."""
    router: Final = _AliasLayer(_router_alias_map(aliases.router), checks_target=True)
    key: Final = _AliasLayer(alias_map(aliases.key), checks_target=True)
    return (
        router,
        _AliasLayer(alias_map(aliases.team), checks_target=False),
        key,
        _AliasLayer(alias_map(litellm.model_alias_map), checks_target=False),
        key,
        router,
    )


def _through_layer(state: tuple[str, bool], layer: _AliasLayer) -> tuple[str, bool]:
    name, checks_target = state
    target: Final = layer.aliases.get(name, name)
    return target, checks_target or (layer.checks_target and target != name)


def _dispatch(model_id: str, layers: Sequence[_AliasLayer]) -> tuple[str, bool]:
    """The model `/chat/completions` sends `model_id` to, and whether auth checks the caller's
    access to that model instead of `model_id`."""
    return reduce(_through_layer, layers, (model_id, False))


def dispatch(model_id: str, aliases: CallerAliases) -> tuple[str, bool]:
    return _dispatch(model_id, _alias_layers(aliases))


def dispatcher(aliases: CallerAliases) -> Callable[[str], tuple[str, bool]]:
    """`dispatch` for one caller, reading its alias maps once however many names it resolves."""
    layers: Final = _alias_layers(aliases)
    return lambda model_id: _dispatch(model_id, layers)


def dispatched_model(model_id: str, aliases: CallerAliases) -> str:
    target, _ = dispatch(model_id, aliases)
    return target


def team_alias_lookup_id(alias: str, aliases: CallerAliases, entries: Sequence[tuple[str, str]]) -> str:
    served: Final = dispatched_model(alias, aliases)
    return MappingProxyType(dict(entries)).get(served, served)


def team_alias_lookup(aliases: CallerAliases, entries: Sequence[tuple[str, str]]) -> Callable[[str], str]:
    """`team_alias_lookup_id` for one listing, reading its alias maps and `entries` once."""
    layers: Final = _alias_layers(aliases)
    lookup_by_response: Final = MappingProxyType(dict(entries))

    def lookup_id(alias: str) -> str:
        served, _ = _dispatch(alias, layers)
        return lookup_by_response.get(served, served)

    return lookup_id


def requestable_alias_names(aliases: CallerAliases) -> frozenset[str]:
    return frozenset(chain.from_iterable(layer.aliases for layer in _alias_layers(aliases)))


def _lookup_id(name: str, lookup_by_response: Mapping[str, str], lookup_ids: Container[str]) -> str | None:
    if name in lookup_by_response:
        return lookup_by_response[name]
    return name if name in lookup_ids else None


def _listed_lookup_id(
    response_id: str,
    lookup_id: str,
    layers: Sequence[_AliasLayer],
    lookup_by_response: Mapping[str, str],
    lookup_ids: Container[str],
    deployed: Container[str],
) -> str:
    target, checks_target = _dispatch(response_id, layers)
    if target == response_id or lookup_id in deployed:
        return lookup_id
    listed: Final = _lookup_id(target, lookup_by_response, lookup_ids)
    if listed is not None:
        return listed
    return target if not checks_target and target in deployed else lookup_id


def _added_lookup_id(
    alias: str, layers: Sequence[_AliasLayer], lookup_by_response: Mapping[str, str], lookup_ids: Container[str]
) -> str | None:
    target, _ = _dispatch(alias, layers)
    return None if target == alias else _lookup_id(target, lookup_by_response, lookup_ids)


def alias_listing_entries(
    entries: Sequence[tuple[str, str]],
    aliases: CallerAliases,
    deployed: Container[str],
    routable: Container[str] = (),
) -> tuple[tuple[str, str], ...]:
    """`entries` plus one row per key or team alias whose target is listed. A listed name
    with no `deployed` group of its own is looked up under the model `/chat/completions`
    sends it to when the caller may call that model through it, so the row describes the
    model that answers. `routable` are the names the router serves without such a group,
    like the ones a wildcard route matches."""
    layers: Final = _alias_layers(aliases)
    lookup_by_response: Final = MappingProxyType(dict(entries))
    lookup_ids: Final = frozenset(lookup_by_response.values())
    retargeted: Final = tuple(
        (response_id, _listed_lookup_id(response_id, lookup_id, layers, lookup_by_response, lookup_ids, deployed))
        for response_id, lookup_id in without_aliases_chat_cannot_finish(entries, aliases, deployed, routable)
    )
    return (*retargeted, *_added_alias_entries(entries, aliases, layers, deployed, routable))


def without_aliases_chat_cannot_finish(
    entries: Sequence[tuple[str, str]],
    aliases: CallerAliases,
    deployed: Container[str],
    routable: Container[str] = (),
) -> tuple[tuple[str, str], ...]:
    """`entries` without the names `/chat/completions` leaves at a team alias the router cannot
    serve: one with no `deployed` group of its own that is not `routable` either. It reads the
    team map once, so such a request has no model to reach, whether or not the key holds the name."""
    layers: Final = _alias_layers(aliases)
    team_aliases: Final = alias_map(aliases.team)
    return tuple(
        entry
        for entry in entries
        if not _stops_at_an_unserved_team_alias(entry[0], layers, team_aliases, deployed, routable)
    )


def _stops_at_an_unserved_team_alias(
    alias: str,
    layers: Sequence[_AliasLayer],
    team_aliases: Container[str],
    deployed: Container[str],
    routable: Container[str],
) -> bool:
    target, _ = _dispatch(alias, layers)
    return target != alias and target in team_aliases and target not in deployed and target not in routable


def _added_alias_entries(
    entries: Sequence[tuple[str, str]],
    aliases: CallerAliases,
    layers: Sequence[_AliasLayer],
    deployed: Container[str] | None = None,
    routable: Container[str] = (),
) -> tuple[tuple[str, str], ...]:
    """One row per key or team alias whose target is listed. `/chat/completions` reads the team
    map once, so with `deployed` given, an alias it leaves at another team alias that has no
    `deployed` group of its own and is not `routable` gets no row."""
    lookup_by_response: Final = MappingProxyType(dict(entries))
    lookup_ids: Final = frozenset(lookup_by_response.values())
    team_aliases: Final = alias_map(aliases.team)
    return tuple(
        (alias, lookup_id)
        for alias in _alias_names(tuple(alias_map(raw) for raw in aliases.own))
        if alias not in lookup_by_response
        and (lookup_id := _added_lookup_id(alias, layers, lookup_by_response, lookup_ids)) is not None
        and not (
            deployed is not None and _stops_at_an_unserved_team_alias(alias, layers, team_aliases, deployed, routable)
        )
    )


def added_alias_names(entries: Sequence[tuple[str, str]], aliases: CallerAliases) -> tuple[str, ...]:
    return tuple(alias for alias, _ in _added_alias_entries(entries, aliases, _alias_layers(aliases)))


def unlisted_alias_targets(entries: Sequence[tuple[str, str]], aliases: CallerAliases) -> tuple[str, ...]:
    layers: Final = _alias_layers(aliases)
    listed: Final = frozenset(chain.from_iterable(entries))
    return tuple(
        dict.fromkeys(
            target
            for target, checks_target in (_dispatch(response_id, layers) for response_id, _ in entries)
            if not checks_target and target not in listed
        )
    )


def label_entries(listed: Sequence[tuple[str, str]], entries: Sequence[tuple[str, str]]) -> tuple[tuple[str, str], ...]:
    """`entries` with every `listed` name read under its own lookup id again, so an alias
    `alias_listing_entries` describes by its target keeps its own display name, the way a
    `model_group_alias` does."""
    own: Final = MappingProxyType(dict(listed))
    return tuple((response_id, own.get(response_id, lookup_id)) for response_id, lookup_id in entries)


CLAUDE_MODEL_ROUTES: Final = frozenset(
    f"/{prefix}{endpoint}" for prefix in ("", "v1/") for endpoint in ("messages", "chat/completions", "responses")
)
CLAUDE_MODEL_NORMALIZED: Final = "litellm.claude_model_normalized"


def alias_target(
    model_id: str,
    aliases: CallerAliases,
    entries: Sequence[tuple[str, str]],
    deployed: Container[str],
) -> str | None:
    """The id `GET /v1/models/{model_id}` looks `model_id` up under when one of the caller's
    aliases rewrites it, else None. A listed `model_id` resolves to the row
    `alias_listing_entries` lists for it."""
    layers: Final = _alias_layers(aliases)
    lookup_by_response: Final = MappingProxyType(dict(entries))
    listed_lookup_id: Final = lookup_by_response.get(model_id)
    if listed_lookup_id is None:
        target, _ = _dispatch(model_id, layers)
        return None if target == model_id or model_id in _hidden_aliases(aliases.router) else target
    lookup_id: Final = _listed_lookup_id(
        model_id, listed_lookup_id, layers, lookup_by_response, frozenset(lookup_by_response.values()), deployed
    )
    return None if lookup_id == listed_lookup_id else lookup_id


def claude_code_requested_group(
    requested: str,
    llm_router: Router,
    team_id: str | None,
    alias_maps: tuple[object, ...] = (),
) -> str | None:
    return _rust.claude_code_read_back(requested, ClaudeCodeRoutingNames(llm_router, team_id, alias_maps))


def resolve_claude_picker_model(
    requested: str,
    *,
    route: str,
    team_id: str | None,
    llm_router: Router | None,
    alias_maps: tuple[object, ...] = (),
) -> str:
    """Resolve a Claude Code compatibility picker ID against the caller's model namespace."""
    if route not in CLAUDE_MODEL_ROUTES or llm_router is None:
        return requested
    if not claude_code_looks_listed(requested):
        return requested
    resolved: Final = claude_code_requested_group(requested, llm_router, team_id, alias_maps)
    return resolved if resolved is not None else requested


class TeamModelNameTranslator:
    """Translates internal team routing keys to their public names for the model
    listing/retrieve responses. Stateless; the live router and general_settings
    are injected per call so the unit tests can drive it without globals.
    """

    @staticmethod
    def _internal_public_pair(model: object) -> tuple[str, str] | None:
        """`(internal_routing_key, public_name)` for a team-scoped row, else None."""
        if not isinstance(model, dict):
            return None
        model_dict: Final = cast(dict[str, object], model)  # any-ok: checked
        model_info_raw: Final[object] = model_dict.get("model_info")
        if not isinstance(model_info_raw, Mapping):
            return None
        model_info: Final = cast(Mapping[str, object], model_info_raw)  # any-ok: checked
        team_id: Final = model_info.get("team_id")
        team_public: Final = model_info.get("team_public_model_name")
        name: Final = model_dict.get("model_name")
        if (
            isinstance(team_id, str)
            and isinstance(team_public, str)
            and isinstance(name, str)
            and team_id
            and team_public
            and name.startswith(f"model_name_{team_id}_")
        ):
            return name, team_public
        return None

    @staticmethod
    def _is_enabled(general_settings: Mapping[str, object]) -> bool:
        return general_settings.get("use_team_public_model_name", True) is not False

    @staticmethod
    def build_internal_to_public_map(
        llm_router: Router | None,
        general_settings: Mapping[str, object],
    ) -> dict[str, str]:
        """Internal team routing key -> public `team_public_model_name`.

        Empty when disabled via the legacy flag, the router is absent, or the
        router model list is malformed.
        """
        if llm_router is None or not TeamModelNameTranslator._is_enabled(general_settings):
            return {}
        router_model_list: Final = llm_router.registry().deployments()
        if not isinstance(router_model_list, list):
            return {}
        return dict(
            pair
            for pair in (TeamModelNameTranslator._internal_public_pair(model) for model in router_model_list)
            if pair is not None
        )

    @staticmethod
    def _response_to_lookup_map(
        model_names: Sequence[str],
        internal_to_public: Mapping[str, str],
    ) -> dict[str, str]:
        """Map each public response id to the first internal lookup id seen in
        `model_names`, preserving first-occurrence order. First-wins keeps list
        and retrieve in agreement on which accessible deployment a shared public
        id resolves to: a global iterated before a colliding team alias stays
        the listed entry, and sibling team rows collapse to their first
        occurrence.
        """
        result: Final[dict[str, str]] = {}
        for name in model_names:
            result.setdefault(internal_to_public.get(name, name), name)
        return result

    @staticmethod
    def listing_entries(
        model_names: Sequence[str],
        llm_router: Router | None,
        general_settings: Mapping[str, object],
    ) -> list[tuple[str, str]]:
        """`(response_id, metadata_lookup_id)` for each listed model, de-duplicated
        by response_id while preserving order.

        For team-scoped rows `response_id` is the public name shown to the client,
        while `metadata_lookup_id` stays the internal routing key so downstream
        metadata/fallback lookups (keyed by the routing name) still resolve. The
        lookup id is always one of `model_names` (the caller's accessible set), so
        a public name shared across teams never resolves to another team's
        internal key. Both ids are identical for unmapped names (globals,
        access-group keys).
        """
        internal_to_public: Final = TeamModelNameTranslator.build_internal_to_public_map(llm_router, general_settings)
        if not internal_to_public:
            return [(name, name) for name in model_names]
        return list(TeamModelNameTranslator._response_to_lookup_map(model_names, internal_to_public).items())

    @staticmethod
    def public_name_entries(
        model_names: Sequence[str], internal_to_public: Mapping[str, str]
    ) -> tuple[tuple[str, str], ...]:
        return tuple(TeamModelNameTranslator._response_to_lookup_map(model_names, internal_to_public).items())

    @staticmethod
    def resolve_public_name(
        model_id: str,
        available_models: list[str],
        llm_router: Router | None,
        general_settings: Mapping[str, object],
    ) -> str:
        """Resolve a public team name back to the internal routing key the router
        indexes by, so `GET /v1/models/{id}` accepts the name the listing returns.

        Resolution is restricted to `available_models` (the caller's accessible
        set) so colliding public names across teams never resolve across an access
        boundary. Uses the same first-occurrence dedup as `listing_entries` so a
        public id advertised by `/v1/models` resolves to the same internal
        deployment that the listing's metadata was built from. Returns `model_id`
        unchanged when it is not an accessible public team name (already-internal
        names and globals pass through).
        """
        internal_to_public: Final = TeamModelNameTranslator.build_internal_to_public_map(llm_router, general_settings)
        if not internal_to_public:
            return model_id
        return TeamModelNameTranslator._response_to_lookup_map(available_models, internal_to_public).get(
            model_id, model_id
        )
