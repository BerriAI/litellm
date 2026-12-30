import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from itertools import chain
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Literal, Protocol

from fastapi import HTTPException, Request
from pydantic import ConfigDict, TypeAdapter
from typing_extensions import TypedDict

import litellm
from litellm._logging import verbose_proxy_logger
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping
from litellm.proxy._types import (
    LiteLLM_ObjectPermissionTable,
    LiteLLM_TeamTable,
    LitellmUserRoles,
    UserAPIKeyAuth,
)
from litellm.proxy.mcp_server.ui_session_utils import (
    is_ui_session_credential,
    resolve_ui_session_team_ids,
)
from litellm.proxy.openai_files_endpoints.common_utils import (
    managed_file_ids_for_provider_file_ids,
    model_less_provider_credentials,
)
from litellm.types.utils import LlmProviders
from litellm.types.vector_stores import LiteLLM_ManagedVectorStore
from litellm.utils import ProviderConfigManager
from litellm.vector_stores.fallbacks import (
    VectorStoreFallbackPlan,
    fallback_ids,
    targets_for_store,
)

if TYPE_CHECKING:
    from litellm import Router

_JSON_OBJECT: Final = TypeAdapter(dict[str, object], config=ConfigDict(hide_input_in_errors=True))


class _ManagedVectorStoreFields(TypedDict, total=False, extra_items=object):
    pass


class _DumpableRow(Protocol):
    def model_dump(self) -> Mapping[str, object]: ...


def _managed_vector_store_from_row(row: _DumpableRow) -> LiteLLM_ManagedVectorStore:
    return LiteLLM_ManagedVectorStore(**_ManagedVectorStoreFields(**row.model_dump()))


def normalize_litellm_params(
    vector_store: LiteLLM_ManagedVectorStore,
) -> LiteLLM_ManagedVectorStore:
    litellm_params: Final = vector_store.get("litellm_params")
    if isinstance(litellm_params, str):
        normalized: Final = LiteLLM_ManagedVectorStore(**dict(vector_store))
        try:
            normalized["litellm_params"] = _JSON_OBJECT.validate_python(json.loads(litellm_params))
        except (TypeError, ValueError):
            normalized["litellm_params"] = {}
        return normalized
    return vector_store


def _is_proxy_admin(user_api_key_dict: UserAPIKeyAuth) -> bool:
    return (
        user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN
        or user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN.value
    )


def _key_metadata(user_api_key_dict: UserAPIKeyAuth) -> Mapping[str, object]:
    return user_api_key_dict.metadata


def assert_proxy_admin_for_vector_store_index_management(
    user_api_key_dict: UserAPIKeyAuth,
    *,
    operation: Literal["create", "delete", "update", "list"] = "create",
) -> None:
    """Raise 403 unless the caller is a proxy admin."""
    if _is_proxy_admin(user_api_key_dict):
        return
    raise HTTPException(
        status_code=403,
        detail=(f"Only proxy admins can {operation} vector store indexes. Contact your LiteLLM administrator."),
    )


def _suffix_after_index_name(request_path: str, index_name: str) -> str | None:
    """Return the path suffix after ``/indexes/{index_name}``, or None if absent."""
    match: Final = re.search(rf"/indexes/{re.escape(index_name)}(?=$|[/?])", request_path)
    if match is None:
        return None
    return request_path[match.end() :]


def _is_vector_store_index_lifecycle_request(
    request_method: str,
    request_path: str,
    index_name: str,
) -> bool:
    """
    True when the request creates or deletes a search index itself (not documents).

    Examples (admin-only):
    - DELETE /azure_ai/indexes/my-index
    - PUT /azure_ai/indexes/my-index
    - POST /azure_ai/indexes
    """
    if request_method not in ("POST", "PUT", "DELETE", "PATCH"):
        return False

    suffix: Final = _suffix_after_index_name(request_path, index_name)
    if suffix is not None:
        # Document operations live under /indexes/{name}/docs/...
        if suffix.startswith("/docs"):
            return False
        # DELETE/PUT/PATCH on /indexes/{name} itself is index lifecycle.
        if suffix == "" or suffix.startswith("?"):
            return True

    # POST /indexes (create index at service level; no index name in path).
    normalized: Final = request_path.split("?", 1)[0].rstrip("/")
    if request_method == "POST" and normalized.endswith("/indexes"):
        return True

    return False


def _object_permission_allows_vector_store(
    object_permission: LiteLLM_ObjectPermissionTable | None,
    vector_store_id: str,
) -> bool:
    """Returns True if an object permission explicitly allowlists the vector store."""
    if object_permission is None:
        return False
    allowed: Final = object_permission.vector_stores
    if not allowed:
        return False
    return vector_store_id in allowed


async def _get_object_permission_for_id(
    object_permission_id: str | None,
) -> LiteLLM_ObjectPermissionTable | None:
    """Load an object permission record by id, using the shared cache/DB helper."""
    if not object_permission_id:
        return None

    from litellm.proxy.auth.auth_checks import get_object_permission
    from litellm.proxy.proxy_server import (
        prisma_client,
        proxy_logging_obj,
        user_api_key_cache,
    )

    if prisma_client is None:
        return None

    try:
        return await get_object_permission(
            object_permission_id=object_permission_id,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            proxy_logging_obj=proxy_logging_obj,
        )
    except Exception as e:
        verbose_proxy_logger.debug(
            "Failed to load object_permission id=%s: %s",
            object_permission_id,
            e,
        )
        return None


async def can_user_access_vector_store(
    vector_store: LiteLLM_ManagedVectorStore,
    user_api_key_dict: UserAPIKeyAuth,
) -> bool:
    """
    Returns True if the caller is allowed to access this managed vector store.

    Access is granted (first match wins) when any of the following is true:
    1. The caller's role is PROXY_ADMIN.
    2. The vector store has no team_id (legacy behavior - accessible to all).
    3. The caller's key-level object_permission.vector_stores explicitly lists
       this vector store id.
    4. The caller's team-level object_permission.vector_stores explicitly lists
       this vector store id.
    5. The caller's team_id matches the vector store's team_id.
    6. An access group of the caller's key or team lists this vector store id,
       which counts exactly like rules 3 and 4.

    A dashboard session credential is evaluated against the same effective
    contexts as listing (its own grants plus each real team of the user).
    Otherwise access is denied.
    """
    if _is_proxy_admin(user_api_key_dict):
        return True

    if vector_store.get("team_id") is None:
        return True

    auth_contexts: Final = await _vector_store_auth_contexts(user_api_key_dict)
    return await _is_vector_store_granted_to_any(vector_store, auth_contexts) or (
        vector_store.get("vector_store_id") in await _access_group_vector_store_ids(auth_contexts)
    )


async def _is_vector_store_granted(
    vector_store: LiteLLM_ManagedVectorStore,
    user_api_key_dict: UserAPIKeyAuth,
) -> bool:
    vector_store_id: Final = vector_store.get("vector_store_id") or ""

    key_object_permission = user_api_key_dict.object_permission
    if key_object_permission is None:
        key_object_permission = await _get_object_permission_for_id(user_api_key_dict.object_permission_id)
    if _object_permission_allows_vector_store(key_object_permission, vector_store_id):
        return True

    team_object_permission: LiteLLM_ObjectPermissionTable | None = user_api_key_dict.team_object_permission
    if team_object_permission is None:
        team_object_permission = await _get_object_permission_for_id(user_api_key_dict.team_object_permission_id)
    if _object_permission_allows_vector_store(team_object_permission, vector_store_id):
        return True

    return user_api_key_dict.team_id is not None and user_api_key_dict.team_id == vector_store.get("team_id")


async def _team_auth_context(team_id: str, user_api_key_dict: UserAPIKeyAuth) -> UserAPIKeyAuth:
    from litellm.proxy.auth.auth_checks import get_team_object
    from litellm.proxy.proxy_server import (
        prisma_client,
        proxy_logging_obj,
        user_api_key_cache,
    )

    team: Final = await get_team_object(
        team_id=team_id,
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
        parent_otel_span=user_api_key_dict.parent_otel_span,
        proxy_logging_obj=proxy_logging_obj,
    )
    return user_api_key_dict.model_copy(
        update=MappingProxyType(
            {
                "team_id": team_id,
                "team_object_permission": team.object_permission,
                "team_object_permission_id": team.object_permission_id,
            }
        )
    )


async def _vector_store_auth_contexts(
    user_api_key_dict: UserAPIKeyAuth,
) -> tuple[UserAPIKeyAuth, ...]:
    if not is_ui_session_credential(user_api_key_dict):
        return (user_api_key_dict,)
    session_key_context: Final = user_api_key_dict.model_copy(
        update=MappingProxyType({"team_id": None, "team_object_permission": None, "team_object_permission_id": None})
    )
    team_ids: Final = await resolve_ui_session_team_ids(user_api_key_dict)
    team_contexts: Final = tuple([await _team_auth_context(team_id, user_api_key_dict) for team_id in team_ids])
    return (session_key_context, *team_contexts)


async def _is_vector_store_granted_to_any(
    vector_store: LiteLLM_ManagedVectorStore,
    auth_contexts: tuple[UserAPIKeyAuth, ...],
) -> bool:
    for auth_context in auth_contexts:
        if await _is_vector_store_granted(vector_store, auth_context):
            return True
    return False


async def _team_or_none(auth_context: UserAPIKeyAuth) -> LiteLLM_TeamTable | None:
    """A team that cannot be read has no access groups here, as it has no own list."""
    from litellm.proxy.auth.auth_checks import get_team_object
    from litellm.proxy.proxy_server import prisma_client, proxy_logging_obj, user_api_key_cache

    if auth_context.team_id is None:
        return None
    try:
        return await get_team_object(
            team_id=auth_context.team_id,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            parent_otel_span=auth_context.parent_otel_span,
            proxy_logging_obj=proxy_logging_obj,
        )
    except Exception as e:  # noqa: BLE001  # no groups, per the docstring
        verbose_proxy_logger.debug("Could not read team id=%s for its access groups: %s", auth_context.team_id, e)
        return None


async def _access_group_vector_store_ids(auth_contexts: tuple[UserAPIKeyAuth, ...]) -> frozenset[str]:
    """Groups only add access here, so a group that cannot be read lists nothing."""
    from litellm.proxy.auth.auth_checks import access_group_vector_stores

    listed: Final = [
        await access_group_vector_stores(auth_context, await _team_or_none(auth_context))
        for auth_context in auth_contexts
    ]
    return frozenset(chain.from_iterable(chain.from_iterable(stores.values()) for stores in listed))


async def filter_listable_vector_stores(
    vector_stores: Iterable[LiteLLM_ManagedVectorStore],
    user_api_key_dict: UserAPIKeyAuth,
) -> tuple[LiteLLM_ManagedVectorStore, ...]:
    """Non-admins only see stores their key, a team's object_permission, team ownership or access groups grant."""
    if _is_proxy_admin(user_api_key_dict):
        return tuple(vector_stores)

    auth_contexts: Final = await _vector_store_auth_contexts(user_api_key_dict)
    group_store_ids: Final = await _access_group_vector_store_ids(auth_contexts)
    return tuple(
        [
            vs
            for vs in vector_stores
            if vs.get("vector_store_id") in group_store_ids or await _is_vector_store_granted_to_any(vs, auth_contexts)
        ]
    )


def _registry_vector_store(vector_store_id: str) -> LiteLLM_ManagedVectorStore | None:
    if litellm.vector_store_registry is None:
        return None
    try:
        vector_store: Final = litellm.vector_store_registry.get_litellm_managed_vector_store_from_registry(
            vector_store_id=vector_store_id
        )
    except Exception as e:
        verbose_proxy_logger.warning(
            "Failed to resolve vector store id=%s from registry: %s",
            vector_store_id,
            e,
        )
        raise HTTPException(
            status_code=500,
            detail="Unable to validate vector store access",
        ) from e
    return None if vector_store is None else normalize_litellm_params(vector_store)


async def get_litellm_managed_vector_stores(
    vector_store_ids: Iterable[str],
) -> tuple[LiteLLM_ManagedVectorStore, ...]:
    """
    Resolve the LiteLLM-managed vector stores among these ids from the registry or shared cache.

    Provider-native vector store IDs will not be present in either location and
    are left out, preserving direct provider behavior while still protecting
    LiteLLM-managed multi-tenant stores. Ids the registry does not hold are read
    from the shared cache in one lookup.
    """
    ids: Final = tuple(dict.fromkeys(filter(None, vector_store_ids)))
    registered: Final = {vector_store_id: _registry_vector_store(vector_store_id) for vector_store_id in ids}
    unregistered: Final = [vector_store_id for vector_store_id, store in registered.items() if store is None]
    stores: Final = tuple(store for store in registered.values() if store is not None)
    if not unregistered:
        return stores

    try:
        from litellm.proxy.auth.auth_checks import (
            get_managed_vector_store_rows_by_uuids,
        )
        from litellm.proxy.proxy_server import (
            prisma_client,
            proxy_logging_obj,
            user_api_key_cache,
        )

        if prisma_client is None:
            return stores
        rows: Final = await get_managed_vector_store_rows_by_uuids(
            uuids=unregistered,
            prisma_client=prisma_client,
            user_api_key_cache=user_api_key_cache,
            proxy_logging_obj=proxy_logging_obj,
        )
        return (*stores, *(normalize_litellm_params(_managed_vector_store_from_row(row)) for row in rows))
    except Exception as e:
        verbose_proxy_logger.warning(
            "Failed to resolve vector store ids=%s from shared cache: %s",
            unregistered,
            e,
        )
        raise HTTPException(
            status_code=500,
            detail="Unable to validate vector store access",
        ) from e


async def get_litellm_managed_vector_store(
    vector_store_id: str,
) -> LiteLLM_ManagedVectorStore | None:
    """
    Resolve a LiteLLM-managed vector store from the registry or shared cache.

    Provider-native vector store IDs will not be present in either location and
    return None, preserving direct provider behavior while still protecting
    LiteLLM-managed multi-tenant stores.
    """
    stores: Final = await get_litellm_managed_vector_stores((vector_store_id,))
    return stores[0] if stores else None


@dataclass(frozen=True, slots=True)
class ProxyProviderCredentials:
    pass


@dataclass(frozen=True, slots=True)
class GrantedDeploymentCredentials:
    credentials: Mapping[str, object]


@dataclass(frozen=True, slots=True)
class NoGrantedDeployment:
    custom_llm_provider: str


async def model_less_vector_store_credentials(
    llm_router: "Router | None",
    user_api_key_dict: UserAPIKeyAuth,
    custom_llm_provider: str,
) -> ProxyProviderCredentials | GrantedDeploymentCredentials | NoGrantedDeployment:
    """
    The credentials a vector store call that names no model and no registered store runs on.

    A caller whose key and team allow every model keeps the proxy's own provider credentials. A caller
    limited to some models gets the credentials of a deployment of that provider it may use, and none when
    it may use no deployment of that provider, so it never reaches the proxy's own account through them.
    """
    from litellm.proxy.auth.auth_checks import caller_has_model_allowlist

    if not caller_has_model_allowlist(user_api_key_dict):
        return ProxyProviderCredentials()
    credentials: Final = await model_less_provider_credentials(llm_router, user_api_key_dict, custom_llm_provider)
    if credentials is None:
        return NoGrantedDeployment(custom_llm_provider)
    return GrantedDeploymentCredentials(credentials)


async def assert_user_can_access_vector_store(
    vector_store: LiteLLM_ManagedVectorStore,
    user_api_key_dict: UserAPIKeyAuth,
    detail: str = "Access denied: You do not have permission to access this vector store",
) -> None:
    """Raise 403 unless the caller can access the resolved vector store."""
    if not await can_user_access_vector_store(vector_store, user_api_key_dict):
        raise HTTPException(status_code=403, detail=detail)


async def assert_user_can_access_vector_store_id(
    vector_store_id: str,
    user_api_key_dict: UserAPIKeyAuth,
    detail: str = "Access denied: You do not have permission to access this vector store",
) -> LiteLLM_ManagedVectorStore | None:
    """
    Resolve a managed vector store id and enforce ownership if it exists.

    Unknown ids are treated as provider-native ids and are not rejected here.
    """
    vector_store: Final = await get_litellm_managed_vector_store(vector_store_id=vector_store_id)
    if vector_store is not None:
        await assert_user_can_access_vector_store(
            vector_store=vector_store,
            user_api_key_dict=user_api_key_dict,
            detail=detail,
        )
    return vector_store


def _does_endpoint_match(endpoint_path: str, request_path: str) -> bool:
    if endpoint_path in request_path:
        return True
    if "{" in endpoint_path:
        prefix: Final = endpoint_path.split("{", 1)[0]
        if prefix and prefix in request_path:
            return True
    return False


def check_vector_store_permission(
    index_name: str,
    permission: str,
    key_metadata: Mapping[str, object] | None,
    team_metadata: Mapping[str, object] | None,
) -> bool:
    """
    Check if a specific permission is allowed for a given vector store index.

    Args:
        index_name: The name of the vector store index
        permission: The permission to check (e.g., "read", "write")
        key_metadata: Metadata from the API key
        team_metadata: Metadata from the team

    Returns:
        True if the permission is allowed, False otherwise

    Example metadata format:
        "metadata": {
            "allowed_vector_store_indexes": [
                {
                    "index_name": "dall-e-3",
                    "index_permissions": ["write"]
                }
            ]
        }
    """
    # Check both key_metadata and team_metadata
    for metadata in [key_metadata, team_metadata]:
        if metadata is None:
            continue

        allowed_indexes = as_object_list(metadata.get("allowed_vector_store_indexes"))
        if not allowed_indexes:
            continue

        # Look for matching index
        for entry in allowed_indexes:
            index_config = as_str_mapping(entry)
            if index_config is None or not isinstance(entry, dict):
                continue

            if index_config.get("index_name") == index_name:
                index_permissions = index_config.get("index_permissions", [])
                if isinstance(index_permissions, list) and permission in index_permissions:
                    return True

    return False


def vector_store_endpoint_forbidden(index_name: str) -> HTTPException:
    return HTTPException(
        status_code=403,
        detail=(
            f"User does not have permission to call vector store endpoint {index_name}. "
            "Ask your administrator to add the necessary permissions to your API key/Team."
        ),
    )


def has_vector_store_index_access(
    user_api_key_dict: UserAPIKeyAuth, index_name: str, permission: Literal["read", "write"] | None
) -> bool:
    return _is_proxy_admin(user_api_key_dict) or (
        permission is not None
        and check_vector_store_permission(
            index_name, permission, _key_metadata(user_api_key_dict), user_api_key_dict.team_metadata
        )
    )


def assert_vector_store_index_access(
    user_api_key_dict: UserAPIKeyAuth, index_name: str, permission: Literal["read", "write"] | None
) -> None:
    if not has_vector_store_index_access(user_api_key_dict, index_name, permission):
        raise vector_store_endpoint_forbidden(index_name)


def is_allowed_to_call_vector_store_endpoint(
    provider: LlmProviders,
    index_name: str,
    request: Request,
    user_api_key_dict: UserAPIKeyAuth,
) -> Literal[True] | None:
    """
    Check if the user is allowed to call the vector store endpoint.

    Cover:
    1. Creating a vector store index
    2. Reading a vector store index (Search / List / Get)
    """
    if (
        user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN
        or user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN.value
    ):
        return True
    # check what allowed permissions are for the key
    key_metadata: Final = _key_metadata(user_api_key_dict)
    team_metadata: Final = user_api_key_dict.team_metadata

    provider_config: Final = ProviderConfigManager.get_provider_vector_stores_config(provider=provider)
    if provider_config is None:
        return None

    provider_vector_store_endpoints: Final = provider_config.get_vector_store_endpoints_by_type()

    # Inline import — auth_utils participates in a proxy import cycle.
    from litellm.proxy.auth.auth_utils import get_request_route  # noqa: PLC0415

    request_route: Final = get_request_route(request)

    if _is_vector_store_index_lifecycle_request(
        request_method=request.method,
        request_path=request_route,
        index_name=index_name,
    ):
        operation_label: Literal["create", "delete", "update"] = "create"
        if request.method == "DELETE":
            operation_label = "delete"
        elif request.method in ("PUT", "PATCH"):
            operation_label = "update"
        assert_proxy_admin_for_vector_store_index_management(
            user_api_key_dict,
            operation=operation_label,
        )
        return True

    # Writes are classified before reads so a path matching both patterns
    # requires the stronger grant (e.g. the azure batch write on an index
    # named "analyze*" also contains the "/analyze" read fragment)
    permission_type = None
    for endpoint in provider_vector_store_endpoints["write"]:
        if request.method == endpoint[0] and _does_endpoint_match(endpoint[1], request_route):
            permission_type = "write"
            break

    if permission_type is None:
        for endpoint in provider_vector_store_endpoints["read"]:
            if request.method == endpoint[0] and _does_endpoint_match(endpoint[1], request_route):
                permission_type = "read"
                break

    if permission_type is None:
        raise vector_store_endpoint_forbidden(index_name)

    # Check if key has specific permission for allowed_vector_store_indexes
    has_permission: Final = check_vector_store_permission(
        index_name=index_name,
        permission=permission_type,
        key_metadata=key_metadata,
        team_metadata=team_metadata,
    )

    if not has_permission:
        raise vector_store_endpoint_forbidden(index_name)

    return has_permission


def is_allowed_to_call_vector_store_files_endpoint(
    provider: LlmProviders,
    vector_store_id: str,
    request: Request,
    user_api_key_dict: UserAPIKeyAuth,
) -> Literal[True] | None:
    if (
        user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN
        or user_api_key_dict.user_role == LitellmUserRoles.PROXY_ADMIN.value
    ):
        return True

    key_metadata: Final = _key_metadata(user_api_key_dict)
    team_metadata: Final = user_api_key_dict.team_metadata

    provider_config: Final = ProviderConfigManager.get_provider_vector_store_files_config(provider=provider)
    if provider_config is None:
        return None

    provider_vector_store_endpoints: Final = provider_config.get_vector_store_file_endpoints_by_type()

    # Inline import — auth_utils participates in a proxy import cycle.
    from litellm.proxy.auth.auth_utils import get_request_route  # noqa: PLC0415

    request_route: Final = get_request_route(request)

    permission_type: str | None = None
    for endpoint in provider_vector_store_endpoints.get("write", ()):
        if request.method == endpoint[0] and _does_endpoint_match(endpoint[1], request_route):
            permission_type = "write"
            break

    if permission_type is None:
        for endpoint in provider_vector_store_endpoints.get("read", ()):
            if request.method == endpoint[0] and _does_endpoint_match(endpoint[1], request_route):
                permission_type = "read"
                break

    if permission_type is None:
        return None

    has_permission: Final = check_vector_store_permission(
        index_name=vector_store_id,
        permission=permission_type,
        key_metadata=key_metadata,
        team_metadata=team_metadata,
    )

    if not has_permission:
        raise HTTPException(
            status_code=403,
            detail=f"User does not have permission to call vector store file endpoint {vector_store_id}. Ask your administrator to add the necessary permissions to your API key/Team.",
        )

    return has_permission


def _search_hit_file_id(hit: object) -> str | None:
    fields: Final = as_str_mapping(hit)
    file_id: Final = None if fields is None else fields.get("file_id")
    return file_id if isinstance(file_id, str) else None


def _with_managed_search_file_id(hit: object, id_map: Mapping[str, str]) -> object:
    fields: Final = as_str_mapping(hit)
    file_id: Final = _search_hit_file_id(hit)
    if fields is None or file_id is None or file_id not in id_map:
        return hit
    return {**fields, "file_id": id_map[file_id]}


async def with_managed_search_file_ids(
    search_page: Mapping[str, object],
    managed_files_obj: object | None,
    user_api_key_dict: UserAPIKeyAuth,
) -> Mapping[str, object]:
    hits: Final = as_object_list(search_page.get("data"))
    if hits is None:
        return search_page
    id_map: Final = await managed_file_ids_for_provider_file_ids(
        tuple(file_id for hit in hits if (file_id := _search_hit_file_id(hit)) is not None),
        managed_files_obj,
        user_api_key_dict,
    )
    if not id_map:
        return search_page
    return {**search_page, "data": [_with_managed_search_file_id(hit, id_map) for hit in hits]}


async def resolve_vector_store_fallback_plan(
    vector_store: LiteLLM_ManagedVectorStore,
    user_api_key_dict: UserAPIKeyAuth,
) -> VectorStoreFallbackPlan | None:
    from litellm.constants import DEFAULT_COOLDOWN_TIME_SECONDS
    from litellm.proxy.proxy_server import llm_router

    primary: Final = normalize_litellm_params(vector_store)
    await assert_user_can_access_vector_store(primary, user_api_key_dict)
    if not primary.get("is_config"):
        return None
    try:
        ids: Final = fallback_ids(primary.get("litellm_params") or {})
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    if not ids:
        return None
    registry: Final = litellm.vector_store_registry
    resolved: Final = tuple(
        registry.get_litellm_managed_vector_store_from_registry(store_id) if registry is not None else None
        for store_id in ids
    )
    if any(store is None for store in resolved):
        raise HTTPException(status_code=400, detail="A configured vector store fallback does not exist")
    stores: Final = (primary, *(store for store in resolved if store is not None))
    if any(not store.get("is_config") for store in stores):
        raise HTTPException(status_code=400, detail="Vector store fallback targets must be configured in YAML")
    try:
        candidates: Final = targets_for_store(primary, stores)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    for store in stores[1:]:
        await assert_user_can_access_vector_store(store, user_api_key_dict)
    from litellm.proxy.auth.auth_checks import vector_store_access_check_for_caller

    await vector_store_access_check_for_caller(tuple(target.store_id for target in candidates), user_api_key_dict)
    configured_ttl: Final = llm_router.settings().cooldown_time if llm_router is not None else None
    return VectorStoreFallbackPlan(
        targets=candidates,
        cooldown_time=DEFAULT_COOLDOWN_TIME_SECONDS if configured_ttl is None else configured_ttl,
    )
