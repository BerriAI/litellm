"""The rows the public Model Hub lists: published model groups and opted-in pass-through endpoints."""

import asyncio
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final, TypeAlias
from weakref import ref

from cachetools import TTLCache
from pydantic import TypeAdapter, ValidationError

import litellm
from litellm.constants import MODEL_HUB_CACHE_TTL_SECONDS
from litellm.proxy._types import PassThroughGenericEndpoint
from litellm.proxy.common_utils.discoverable_model_filter import is_undiscoverable_deployment
from litellm.types.proxy.management_endpoints.model_management_endpoints import ModelGroupInfoProxy

if TYPE_CHECKING:
    from litellm.router import Router

PASS_THROUGH_MODE: Final = "passthrough"
EVERY_MODEL_GROUP: Final = "*"
_SERVING_ENTRY: Final = TypeAdapter(dict[str, object])


@dataclass(frozen=True, slots=True)
class ModelGroupRow:
    info: ModelGroupInfoProxy


@dataclass(frozen=True, slots=True)
class PassThroughRow:
    info: ModelGroupInfoProxy


HubRow: TypeAlias = ModelGroupRow | PassThroughRow


@dataclass(frozen=True, slots=True)
class NoModelsConfigured:
    """Neither a router nor a published pass-through, so the hub has nothing to list."""


def pass_through_row(endpoint: PassThroughGenericEndpoint) -> PassThroughRow:
    return PassThroughRow(
        info=ModelGroupInfoProxy(
            model_group=endpoint.display_name or endpoint.path,
            providers=[],
            mode=PASS_THROUGH_MODE,
            is_public_model_group=True,
            pass_through_path=endpoint.path,
            pass_through_methods=tuple(endpoint.methods) if endpoint.methods is not None else None,
        )
    )


def _serving_pass_through_endpoints() -> Iterator[PassThroughGenericEndpoint]:
    """The endpoints this worker serves, from the in-memory general settings the config sync keeps current."""
    from litellm.proxy.proxy_server import proxy_config

    configured: Final = proxy_config.settings.get("pass_through_endpoints")
    for entry in configured if isinstance(configured, list) else ():
        try:
            yield PassThroughGenericEndpoint.model_validate(_SERVING_ENTRY.validate_python(entry))
        except ValidationError:
            continue


def _publicly_served(deployment: Mapping[str, object]) -> bool:
    match deployment.get("model_info"):
        case {"team_id": str()} | {"blocked": True}:
            return False
        case _:
            return not is_undiscoverable_deployment(deployment)


def publishes_every_model_group() -> bool:
    match litellm.public_model_groups:
        case [*names]:
            return EVERY_MODEL_GROUP in names
        case _:
            return False


def _routed_deployments(model_group: str, router: "Router") -> Sequence[Mapping[str, object]]:
    registry: Final = router.registry()
    alias_target: Final = registry.resolve(model_group, kind="alias")
    if alias_target is None:
        return registry.deployments(model_group) or ()
    return (
        registry.deployments(alias_target, source="named")
        or registry.deployments(alias_target, source="routing_groups")
        or ()
    )


def _names_listed_one_by_one(configured: Sequence[object]) -> Iterator[str]:
    return (name for name in configured if isinstance(name, str) and EVERY_MODEL_GROUP not in name)


@dataclass(frozen=True, slots=True, eq=False)
class _RouterIdentity:
    router: "ref[Router]"
    address: int

    def __eq__(self, other: object) -> bool:
        router: Final = self.router()
        return isinstance(other, _RouterIdentity) and router is not None and router is other.router()

    def __hash__(self) -> int:
        return self.address


@dataclass(frozen=True, slots=True)
class _ServedState:
    router: _RouterIdentity
    version: int
    aliases: str
    names: str


def _served_state(router: "Router", names: Sequence[object]) -> _ServedState:
    registry: Final = router.registry()
    return _ServedState(
        router=_RouterIdentity(router=ref(router), address=id(router)),
        version=registry.version,
        aliases=repr(registry.aliases()),
        names=repr(names),
    )


_NamingAnswer: TypeAlias = tuple[_ServedState, tuple[str, ...]]
_EVERY_NAME: Final = TTLCache[_ServedState, asyncio.Task[_NamingAnswer]](maxsize=1, ttl=MODEL_HUB_CACHE_TTL_SECONDS)
_ROWS: Final = TTLCache[_ServedState, tuple[ModelGroupRow, ...]](maxsize=1, ttl=MODEL_HUB_CACHE_TTL_SECONDS)


async def published_model_group_names(router: "Router") -> Sequence[str]:
    public_names: Final = litellm.public_model_groups or ()
    if not publishes_every_model_group():
        return public_names
    state: Final = _served_state(router, public_names)
    existing: Final = _EVERY_NAME.get(state)
    naming: Final = (
        existing
        if existing is not None and _answers_for(existing, state)
        else _start_naming_every_group(state, router, public_names)
    )
    _, names = await asyncio.shield(naming)
    return names


def _answers_for(naming: asyncio.Task[_NamingAnswer], state: _ServedState) -> bool:
    """A pending build may still answer. A finished one only answers for the state it read."""
    if not naming.done():
        return True
    return not naming.cancelled() and naming.exception() is None and naming.result()[0] == state


def _start_naming_every_group(
    state: _ServedState, router: "Router", public_names: Sequence[object]
) -> asyncio.Task[_NamingAnswer]:
    naming: Final = asyncio.create_task(_name_every_group(router, public_names))

    def keep_only_a_current_answer(done: asyncio.Task[_NamingAnswer]) -> None:
        if _EVERY_NAME.get(state) is done and not _answers_for(done, state):
            del _EVERY_NAME[state]

    naming.add_done_callback(keep_only_a_current_answer)
    _EVERY_NAME[state] = naming
    return naming


async def _name_every_group(router: "Router", public_names: Sequence[object]) -> _NamingAnswer:
    from litellm.proxy.proxy_server import every_model_group_name

    every_name: Final = await every_model_group_name(router)
    names: Final = tuple(
        dict.fromkeys(
            (
                *(name for name in every_name if any(map(_publicly_served, _routed_deployments(name, router)))),
                *_names_listed_one_by_one(public_names),
            )
        )
    )
    # Read the state in the same synchronous step as the names, so the answer records what it was built from.
    return _served_state(router, litellm.public_model_groups or ()), names


async def _published_model_group_rows() -> tuple[ModelGroupRow, ...] | None:
    """None when there is no router, which differs from a router that publishes nothing."""
    from litellm.proxy.proxy_server import llm_router

    if llm_router is None:
        return None
    if litellm.public_model_groups is None:
        return ()
    public_names: Final = await published_model_group_names(llm_router)
    state: Final = _served_state(llm_router, public_names)
    cached: Final = _ROWS.get(state)
    if cached is not None:
        return cached
    built: Final = _build_model_group_rows(llm_router, public_names)
    _ROWS[state] = built
    return built


def _build_model_group_rows(router: "Router", public_names: Sequence[str]) -> tuple[ModelGroupRow, ...]:
    from litellm.proxy.proxy_server import get_model_group_info

    return tuple(
        ModelGroupRow(info=info)
        for info in get_model_group_info(
            llm_router=router,
            all_models_str=public_names,
            model_group=None,
            public_names=public_names,
        )
    )


async def published_hub_rows() -> tuple[HubRow, ...] | NoModelsConfigured:
    pass_through_rows: Final = tuple(
        pass_through_row(endpoint) for endpoint in _serving_pass_through_endpoints() if endpoint.show_in_model_hub
    )
    model_group_rows: Final = await _published_model_group_rows()
    if model_group_rows is None and not pass_through_rows:
        return NoModelsConfigured()
    return (*(model_group_rows or ()), *pass_through_rows)
