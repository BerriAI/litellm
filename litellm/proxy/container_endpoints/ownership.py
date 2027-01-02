import json
from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from itertools import chain
from typing import TYPE_CHECKING, Final, Protocol, TypeAlias

from fastapi import HTTPException
from pydantic import BaseModel

from litellm._logging import verbose_proxy_logger
from litellm.caching.in_memory_cache import InMemoryCache
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping, has_attributes
from litellm.litellm_core_utils.get_llm_provider_logic import declared_provider
from litellm.litellm_core_utils.prompt_templates.file_id_utils import configuration_update_tool_definitions
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.auth.auth_utils import fallback_target_model_name, iter_request_fallback_targets
from litellm.proxy.common_utils.resource_ownership import (
    get_primary_resource_owner_scope,
    get_resource_owner_scopes,
    is_proxy_admin,
    user_can_access_resource_owner,
)
from litellm.repositories.table_repositories import ManagedObjectRepository
from litellm.responses.utils import ResponsesAPIRequestUtils

if TYPE_CHECKING:
    from prisma import models as prisma_models

    from litellm.proxy.utils import PrismaClient
    from litellm.router import Router


CONTAINER_OBJECT_PURPOSE: Final = "container"
_DEFAULT_CONTAINER_PROVIDER: Final = "openai"

# 60s LRU/TTL cache absorbs every container access check before it reaches
# Prisma. ``_NEGATIVE_OWNER_SENTINEL`` lets us cache a true "untracked"
# answer so repeated misses also avoid the DB — ``InMemoryCache`` returns
# ``None`` indistinguishably for "miss" and "cached as None".
_NEGATIVE_OWNER_SENTINEL: Final = "__litellm_container_no_owner__"
_CONTAINER_OWNER_CACHE: Final = InMemoryCache(max_size_in_memory=10000, default_ttl=60)

# Caches the stored ``unified_object_id`` (the encoded container ID
# captured at create time) so ``get_container_forwarding_params`` can
# recover the deployment ``model_id`` for native upstream IDs without
# re-hitting Prisma on every retrieve/delete.
_NEGATIVE_STORED_ID_SENTINEL: Final = "__litellm_container_no_stored_id__"
_CONTAINER_STORED_ID_CACHE: Final = InMemoryCache(max_size_in_memory=10000, default_ttl=60)

# Per-caller-scope cache for ``GET /v1/containers`` list filtering. Without
# this, every list call issues a fresh ``find_many`` against
# ``litellm_managedobjecttable``. The cache key is the sorted owner-scope
# tuple — different keys for the same user share the same allow-set, but
# different users with different scopes get disjoint cache entries.
_ALLOWED_CONTAINER_IDS_CACHE: Final = InMemoryCache(max_size_in_memory=2048, default_ttl=60)

DEFAULT_CONTAINER_LIST_LIMIT: Final = 20
OWNED_CONTAINER_LIST_PAGE_SIZE: Final = 100
OWNED_CONTAINER_LIST_MAX_PAGES: Final = 5

FetchContainerListPage: TypeAlias = Callable[[str | None, int | None], Awaitable[object]]


def _allowed_container_ids_cache_key(owner_scopes: Sequence[str]) -> str:
    """JSON-encode the sorted scope list — using a separator like ``|``
    would collide for any tenant whose user_id / team_id / org_id /
    api_key happens to contain the separator. JSON quoting escapes
    every separator that matters."""
    return json.dumps(sorted(owner_scopes))


def _container_model_object_id(original_container_id: str, custom_llm_provider: str) -> str:
    return f"{CONTAINER_OBJECT_PURPOSE}:{custom_llm_provider}:{original_container_id}"


def decode_container_id_for_ownership(container_id: str, custom_llm_provider: str) -> tuple[str, str]:
    decoded: Final = ResponsesAPIRequestUtils.decode_container_id(container_id)
    original_container_id: Final = decoded.get("response_id", container_id)
    decoded_provider: Final = decoded.get("custom_llm_provider")
    if decoded_provider and custom_llm_provider == "openai":
        custom_llm_provider = decoded_provider
    return original_container_id, custom_llm_provider


async def get_container_forwarding_params(
    container_id: str, original_container_id: str, custom_llm_provider: str
) -> dict[str, str]:
    params: Final = {
        "container_id": original_container_id,
        "custom_llm_provider": custom_llm_provider,
    }
    decoded: Final = ResponsesAPIRequestUtils.decode_container_id(container_id)
    model_id = decoded.get("model_id")
    if not (isinstance(model_id, str) and model_id):
        # Native upstream IDs (e.g. Azure ``cntr_<hex>``) carry no LiteLLM
        # routing payload, so decoding the user-supplied id yields no
        # ``model_id``. Recover it from the encoded ``unified_object_id``
        # captured on the ownership row at create time — when the router
        # selected a specific deployment that ID embeds the model_id.
        stored_id: Final = await _get_stored_container_id(original_container_id, custom_llm_provider)
        if stored_id and stored_id != container_id:
            stored_decoded: Final = ResponsesAPIRequestUtils.decode_container_id(stored_id)
            stored_model_id: Final = stored_decoded.get("model_id")
            if isinstance(stored_model_id, str) and stored_model_id:
                model_id = stored_model_id
    if isinstance(model_id, str) and model_id:
        params["model_id"] = model_id
    return params


def _get_response_id(response: object) -> str | None:
    if response is None:
        return None
    if isinstance(response, dict):
        value = response.get("id")
    else:
        value = getattr(response, "id", None)
    return value if isinstance(value, str) else None


class _SupportsModelDump(Protocol):
    def model_dump(self) -> Mapping[str, object]: ...


class _SupportsPydanticDict(Protocol):
    def dict(self) -> Mapping[str, object]: ...


def _dump_response(response: object) -> Mapping[str, object]:
    if isinstance(response, dict):
        return dict(response)
    if has_attributes(response, _SupportsModelDump, "model_dump"):
        return response.model_dump()
    if has_attributes(response, _SupportsPydanticDict, "dict"):
        return response.dict()
    return {"id": _get_response_id(response)}


async def _get_prisma_client() -> "PrismaClient | None":
    from litellm.proxy.proxy_server import prisma_client

    return prisma_client


def _custom_llm_provider_from_responses_response(
    response: object,
    default: str = "openai",
) -> str:
    hidden_params: Mapping[str, object] = {}
    if isinstance(response, dict):
        hidden_params = response.get("_hidden_params") or {}
    else:
        hidden_params = getattr(response, "_hidden_params", None) or {}

    provider: Final = hidden_params.get("custom_llm_provider")
    if isinstance(provider, str) and provider:
        return provider
    return default


async def record_container_owners_from_responses_response(
    response: object,
    user_api_key_dict: UserAPIKeyAuth,
    custom_llm_provider: str | None = None,
) -> None:
    """Track containers created implicitly by code interpreter in /v1/responses."""
    container_ids: Final = ResponsesAPIRequestUtils.collect_container_ids_from_responses_response(response)
    if not container_ids:
        return

    resolved_provider: Final = custom_llm_provider or _custom_llm_provider_from_responses_response(response)

    for container_id in container_ids:
        try:
            await record_container_owner(
                response={"id": container_id, "object": "container"},
                user_api_key_dict=user_api_key_dict,
                custom_llm_provider=resolved_provider,
            )
        except Exception as e:
            # Per-container errors (including ``HTTPException`` from
            # conflicting/forbidden ownership rows) must not abort the
            # batch — other containers in the same response should still
            # get recorded so their follow-up file API calls don't 403.
            verbose_proxy_logger.exception(
                "Failed to record container ownership from responses output for container_id=%s: %s",
                container_id,
                e,
            )


def require_container_owner_scope(user_api_key_dict: UserAPIKeyAuth | None) -> str:
    owner: Final = get_primary_resource_owner_scope(user_api_key_dict)
    if owner is None:
        # Admins with identity (the common path: master-key auth populates
        # ``user_id`` + ``api_key``) pass, so admin-created containers are
        # still tracked. Truly identity-less admins (no user_id / team_id /
        # org_id / api_key / token) can't be uniquely stamped on the row —
        # stamping a placeholder would collapse every such caller into a
        # shared owner, the cross-tenant primitive we explicitly avoid.
        raise HTTPException(
            status_code=403,
            detail="Unable to record container ownership: caller has no identity scope.",
        )
    return owner


async def record_container_owner(
    response: object,
    user_api_key_dict: UserAPIKeyAuth,
    custom_llm_provider: str,
) -> object:
    container_id: Final = _get_response_id(response)
    if container_id is None:
        verbose_proxy_logger.warning("Skipping container ownership tracking because provider response has no id")
        return response
    owner: Final = require_container_owner_scope(user_api_key_dict)

    original_container_id, resolved_provider = decode_container_id_for_ownership(container_id, custom_llm_provider)
    model_object_id: Final = _container_model_object_id(original_container_id, resolved_provider)
    file_object: Final = {
        **_dump_response(response),
        "custom_llm_provider": resolved_provider,
        "provider_container_id": original_container_id,
    }
    # Prisma Python requires Json fields to be serialized as a JSON string.
    file_object_json: Final[str] = json.dumps(file_object)

    prisma_client: Final = await _get_prisma_client()
    if prisma_client is None:
        verbose_proxy_logger.warning("Skipping container ownership tracking because prisma_client is None")
        return response

    table: Final = ManagedObjectRepository(prisma_client).table
    existing: Final = await table.find_unique(where={"model_object_id": model_object_id})
    if existing is not None:
        if getattr(existing, "file_purpose", None) != CONTAINER_OBJECT_PURPOSE:
            raise HTTPException(status_code=500, detail="Unable to track container")
        if not user_can_access_resource_owner(getattr(existing, "created_by", None), user_api_key_dict):
            raise HTTPException(status_code=403, detail="Forbidden")
        await table.update(
            where={"model_object_id": model_object_id},
            data={
                "unified_object_id": container_id,
                "file_object": file_object_json,
                "updated_by": owner,
            },
        )
    else:
        await table.create(
            data={
                "unified_object_id": container_id,
                "model_object_id": model_object_id,
                "file_object": file_object_json,
                "file_purpose": CONTAINER_OBJECT_PURPOSE,
                "created_by": owner,
                "updated_by": owner,
            }
        )

    recorded_owner: Final = getattr(existing, "created_by", None) if existing is not None else owner
    _CONTAINER_OWNER_CACHE.set_cache(
        model_object_id, recorded_owner if recorded_owner is not None else _NEGATIVE_OWNER_SENTINEL
    )
    _CONTAINER_STORED_ID_CACHE.set_cache(model_object_id, container_id)
    # Drop the caller's own list-cache entry so the just-created container
    # shows up on their next ``GET /v1/containers``. Other callers with
    # disjoint scope tuples have their own entries; intersecting-scope
    # tuples self-correct on the 60s TTL.
    caller_scopes: Final = get_resource_owner_scopes(user_api_key_dict)
    if caller_scopes:
        _ALLOWED_CONTAINER_IDS_CACHE.delete_cache(_allowed_container_ids_cache_key(caller_scopes))
    return response


async def _get_container_owner(original_container_id: str, custom_llm_provider: str) -> str | None:
    model_object_id: Final = _container_model_object_id(original_container_id, custom_llm_provider)

    cached: Final = _CONTAINER_OWNER_CACHE.get_cache(model_object_id)
    if cached == _NEGATIVE_OWNER_SENTINEL:
        return None
    if cached is not None:
        return cached

    prisma_client: Final = await _get_prisma_client()
    if prisma_client is None:
        return None

    table: Final = ManagedObjectRepository(prisma_client).table
    row: Final[prisma_models.LiteLLM_ManagedObjectTable | None] = await table.find_first(
        where={
            "model_object_id": model_object_id,
            "file_purpose": CONTAINER_OBJECT_PURPOSE,
        }
    )
    owner: Final[str | None] = getattr(row, "created_by", None) if row is not None else None
    _CONTAINER_OWNER_CACHE.set_cache(model_object_id, owner if owner is not None else _NEGATIVE_OWNER_SENTINEL)
    stored_id: Final[str | None] = getattr(row, "unified_object_id", None) if row is not None else None
    _CONTAINER_STORED_ID_CACHE.set_cache(
        model_object_id,
        (stored_id if isinstance(stored_id, str) and stored_id else _NEGATIVE_STORED_ID_SENTINEL),
    )
    return owner


async def _get_stored_container_id(original_container_id: str, custom_llm_provider: str) -> str | None:
    """Return the ``unified_object_id`` stored at create time, if any.

    Used by :func:`get_container_forwarding_params` to recover the
    deployment ``model_id`` for native upstream container IDs: the stored
    value is the encoded form produced by ``encode_container_id_in_response``
    when the router selected a specific deployment.
    """
    model_object_id: Final = _container_model_object_id(original_container_id, custom_llm_provider)

    cached: Final = _CONTAINER_STORED_ID_CACHE.get_cache(model_object_id)
    if cached == _NEGATIVE_STORED_ID_SENTINEL:
        return None
    if isinstance(cached, str) and cached:
        return cached

    prisma_client: Final = await _get_prisma_client()
    if prisma_client is None:
        return None

    table: Final = ManagedObjectRepository(prisma_client).table
    row: Final[prisma_models.LiteLLM_ManagedObjectTable | None] = await table.find_first(
        where={
            "model_object_id": model_object_id,
            "file_purpose": CONTAINER_OBJECT_PURPOSE,
        }
    )
    stored_id: Final[str | None] = getattr(row, "unified_object_id", None) if row is not None else None
    _CONTAINER_STORED_ID_CACHE.set_cache(
        model_object_id,
        (stored_id if isinstance(stored_id, str) and stored_id else _NEGATIVE_STORED_ID_SENTINEL),
    )
    return stored_id if isinstance(stored_id, str) and stored_id else None


async def assert_user_can_access_container(
    container_id: str,
    user_api_key_dict: UserAPIKeyAuth,
    custom_llm_provider: str,
) -> tuple[str, str]:
    original_container_id, resolved_provider = decode_container_id_for_ownership(container_id, custom_llm_provider)

    if is_proxy_admin(user_api_key_dict):
        return original_container_id, resolved_provider

    # Untracked rows (no ownership) are admin-only. Pre-isolation rows
    # that pre-date this enforcement need an admin to either re-create
    # via the now-tracked flow or assign ``created_by`` on the row.
    if not await _owner_admits(original_container_id, resolved_provider, user_api_key_dict):
        raise HTTPException(status_code=403, detail="Forbidden")

    return original_container_id, resolved_provider


async def _owner_admits(
    original_container_id: str, custom_llm_provider: str, user_api_key_dict: UserAPIKeyAuth
) -> bool:
    owner: Final = await _get_container_owner(original_container_id, custom_llm_provider)
    return user_can_access_resource_owner(owner, user_api_key_dict)


def _code_interpreter_container_id(tool: object) -> str | None:
    fields: Final = as_str_mapping(tool)
    if fields is None or fields.get("type") != "code_interpreter":
        return None
    container: Final = fields.get("container")
    return container if isinstance(container, str) else None


def _referenced_container_id(environment: object) -> str | None:
    fields: Final = as_str_mapping(environment)
    if fields is None or fields.get("type") != "container_reference":
        return None
    container_id: Final = fields.get("container_id")
    return container_id if isinstance(container_id, str) else None


def _shell_container_id(tool: object) -> str | None:
    fields: Final = as_str_mapping(tool)
    return _referenced_container_id(fields.get("environment")) if fields and fields.get("type") == "shell" else None


def _tool_container_id(tool: object) -> str | None:
    return _code_interpreter_container_id(tool) or _shell_container_id(tool)


def _present(container_ids: Iterable[str | None]) -> frozenset[str]:
    return frozenset(container_id for container_id in container_ids if container_id is not None)


def _tools_no_sandbox_replaces(data: Mapping[str, object]) -> tuple[object, ...]:
    extra_body: Final = as_str_mapping(data.get("extra_body")) or {}
    return (
        *configuration_update_tool_definitions(data.get("input")),
        *(as_object_list(extra_body.get("tools")) or ()),
        *configuration_update_tool_definitions(extra_body.get("input")),
    )


def _replayed_container_id(item: object) -> str | None:
    fields: Final = as_str_mapping(item) or {}
    match fields.get("type"):
        case "code_interpreter_call":
            container_id: Final = fields.get("container_id")
            return container_id if isinstance(container_id, str) else None
        case "shell_call":
            return _referenced_container_id(fields.get("environment"))
        case _:
            return None


def _replayed_container_ids(data: Mapping[str, object]) -> frozenset[str]:
    extra_body: Final = as_str_mapping(data.get("extra_body")) or {}
    items: Final = (*(as_object_list(data.get("input")) or ()), *(as_object_list(extra_body.get("input")) or ()))
    return _present(map(_replayed_container_id, items))


def _deployment_provider(deployment: Mapping[str, object]) -> str | None:
    params: Final = as_str_mapping(deployment.get("litellm_params")) or {}
    model: Final = params.get("model")
    provider: Final = params.get("custom_llm_provider")
    return declared_provider(model if isinstance(model, str) else None, provider if isinstance(provider, str) else None)


def _routed_providers(model: str, team_id: str | None, llm_router: "Router") -> tuple[str, ...]:
    registry: Final = llm_router.registry()
    upstreams: Final = registry.resolve(model, kind="upstreams", team_id=team_id)
    if upstreams:
        return tuple(provider for _, provider in upstreams if provider)
    wildcard_providers: Final = map(
        _deployment_provider, registry.deployments(model, source="wildcard", team_id=team_id)
    )
    return tuple(provider for provider in wildcard_providers if provider)


def _model_providers(model: object, team_id: str | None, llm_router: "Router | None") -> tuple[str, ...]:
    if not isinstance(model, str):
        return ()
    routed: Final = _routed_providers(model, team_id, llm_router) if llm_router is not None else ()
    declared: Final = declared_provider(model)
    return routed or ((declared,) if declared else ())


def _container_provider_candidates(
    models: Iterable[object], team_id: str | None, llm_router: "Router | None"
) -> tuple[str, ...]:
    routed: Final = chain.from_iterable(_model_providers(model, team_id, llm_router) for model in models)
    return tuple(dict.fromkeys((*routed, _DEFAULT_CONTAINER_PROVIDER)))


async def _key_may_use_container(
    container_id: str, providers: Sequence[str], user_api_key_dict: UserAPIKeyAuth
) -> bool:
    for provider in providers:
        original_container_id, resolved_provider = decode_container_id_for_ownership(container_id, provider)
        if await _owner_admits(original_container_id, resolved_provider, user_api_key_dict):
            return True
    return False


async def refuse_code_interpreter_containers_the_key_may_not_use(
    data: Mapping[str, object],
    user_api_key_dict: UserAPIKeyAuth,
    llm_router: "Router | None",
    top_level_tools_sandboxed: bool = False,
) -> None:
    fallback_targets: Final = tuple(iter_request_fallback_targets(data))
    bodies: Final = (data, *(target for target in fallback_targets if isinstance(target, Mapping)))
    top_level_tools: Final = tuple(chain.from_iterable(as_object_list(body.get("tools")) or () for body in bodies))
    sandboxable_ids: Final = (
        frozenset[str]()
        if top_level_tools_sandboxed
        else _present(map(_code_interpreter_container_id, top_level_tools))
    )
    checked_ids: Final = (
        sandboxable_ids
        | _present(map(_shell_container_id, top_level_tools))
        | _present(map(_tool_container_id, chain.from_iterable(map(_tools_no_sandbox_replaces, bodies))))
    ).union(*map(_replayed_container_ids, bodies))
    if not checked_ids or is_proxy_admin(user_api_key_dict) or await _get_prisma_client() is None:
        return
    providers: Final = _container_provider_candidates(
        (data.get("model"), *map(fallback_target_model_name, fallback_targets)), user_api_key_dict.team_id, llm_router
    )
    for container_id in sorted(checked_ids):
        if not await _key_may_use_container(container_id, providers, user_api_key_dict):
            raise HTTPException(status_code=403, detail=_container_refusal_message(container_id))


def _container_refusal_message(container_id: str) -> str:
    return (
        f"This key cannot use container '{container_id}'. Only its owner (the user, or the team when the container "
        "is shared, that created it through this proxy) or a proxy admin can use it."
    )


def _get_container_list_data(response: object) -> Sequence[object] | None:
    if response is None:
        return None
    if isinstance(response, dict):
        data = response.get("data")
    else:
        data = getattr(response, "data", None)
    return data if isinstance(data, list) else None


def _get_has_more(response: object) -> bool:
    if isinstance(response, dict):
        return response.get("has_more") is True
    return getattr(response, "has_more", None) is True


def _with_container_list_page(response: object, data: Sequence[object], has_more: bool) -> object:
    page: Final = {
        "data": list(data),
        "first_id": _get_response_id(data[0]) if data else None,
        "last_id": _get_response_id(data[-1]) if data else None,
        "has_more": has_more,
    }
    if isinstance(response, dict):
        return {**response, **page}
    if isinstance(response, BaseModel):
        return response.model_copy(update=page)
    return response


async def _get_allowed_container_ids(
    user_api_key_dict: UserAPIKeyAuth,
) -> AbstractSet[str]:
    owner_scopes: Final = get_resource_owner_scopes(user_api_key_dict)
    if not owner_scopes:
        return frozenset()

    cache_key: Final = _allowed_container_ids_cache_key(owner_scopes)
    cached: Final = _ALLOWED_CONTAINER_IDS_CACHE.get_cache(cache_key)
    if cached is not None:
        return frozenset(cached)

    prisma_client: Final = await _get_prisma_client()
    if prisma_client is None:
        return frozenset()

    table: Final = ManagedObjectRepository(prisma_client).table
    rows: Final[Sequence[prisma_models.LiteLLM_ManagedObjectTable]] = await table.find_many(
        where={
            "file_purpose": CONTAINER_OBJECT_PURPOSE,
            "created_by": {"in": owner_scopes},
        }
    )
    allowed_ids: Final = frozenset(
        row.model_object_id for row in rows if getattr(row, "model_object_id", None) is not None
    )
    _ALLOWED_CONTAINER_IDS_CACHE.set_cache(cache_key, tuple(allowed_ids))
    return allowed_ids


def _is_owned_container(item: object, allowed_container_ids: AbstractSet[str], custom_llm_provider: str) -> bool:
    container_id: Final = _get_response_id(item)
    if container_id is None:
        return False
    original_container_id, resolved_provider = decode_container_id_for_ownership(container_id, custom_llm_provider)
    return _container_model_object_id(original_container_id, resolved_provider) in allowed_container_ids


async def _collect_owned_containers(
    fetch_page: FetchContainerListPage,
    after: str | None,
    needed: int,
    allowed_container_ids: AbstractSet[str],
    custom_llm_provider: str,
    pages_left: int,
    collected: tuple[object, ...],
) -> tuple[object, tuple[object, ...]]:
    page: Final = await fetch_page(after, OWNED_CONTAINER_LIST_PAGE_SIZE)
    page_data: Final = _get_container_list_data(page) or ()
    owned: Final = collected + tuple(
        item for item in page_data if _is_owned_container(item, allowed_container_ids, custom_llm_provider)
    )
    upstream_last_id: Final = _get_response_id(page_data[-1]) if page_data else None
    if len(owned) >= needed or upstream_last_id is None or pages_left <= 1 or not _get_has_more(page):
        return page, owned
    return await _collect_owned_containers(
        fetch_page=fetch_page,
        after=upstream_last_id,
        needed=needed,
        allowed_container_ids=allowed_container_ids,
        custom_llm_provider=custom_llm_provider,
        pages_left=pages_left - 1,
        collected=owned,
    )


async def list_owned_containers(
    fetch_page: FetchContainerListPage,
    after: str | None,
    limit: int | None,
    user_api_key_dict: UserAPIKeyAuth,
    custom_llm_provider: str,
) -> object:
    allowed_container_ids: Final = await _get_allowed_container_ids(user_api_key_dict)
    page_limit: Final = limit if limit is not None else DEFAULT_CONTAINER_LIST_LIMIT
    last_page, owned = await _collect_owned_containers(
        fetch_page=fetch_page,
        after=after,
        needed=page_limit + 1,
        allowed_container_ids=allowed_container_ids,
        custom_llm_provider=custom_llm_provider,
        pages_left=OWNED_CONTAINER_LIST_MAX_PAGES,
        collected=(),
    )
    return _with_container_list_page(
        last_page,
        owned[:page_limit],
        has_more=len(owned) > page_limit or _get_has_more(last_page),
    )
