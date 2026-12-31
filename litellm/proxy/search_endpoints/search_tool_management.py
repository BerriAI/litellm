"""
CRUD ENDPOINTS FOR SEARCH TOOLS
"""

from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from functools import reduce
from typing import Any, Final, TypeAlias

from fastapi import APIRouter, Depends, HTTPException
from pydantic import TypeAdapter
from typing_extensions import ReadOnly, Required, TypedDict

from litellm._logging import verbose_proxy_logger
from litellm.constants import DEFAULT_MAX_RECURSE_DEPTH, UI_SESSION_TOKEN_TEAM_ID
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping
from litellm.proxy._types import (
    LiteLLM_TeamTable,
    LitellmUserRoles,
    UserAPIKeyAuth,
)
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.route_metadata import RouteCategory, route_category
from litellm.proxy.search_endpoints.search_tool_registry import (
    SearchToolRegistry,
    keep_loaded_search_tools_that_do_not_decrypt,
)
from litellm.types.llms.base import LiteLLMBaseModel
from litellm.types.search import (
    ListSearchToolsResponse,
    SearchTool,
    SearchToolInfoResponse,
    SearchToolLiteLLMParams,
)
from litellm.types.utils import SearchProviders, SearchProvidersSet

#### SEARCH TOOLS ENDPOINTS ####

router: Final = APIRouter()
SEARCH_TOOL_REGISTRY: Final = SearchToolRegistry()


def _convert_datetime_to_str(value: datetime | str | None) -> str | None:
    """
    Convert datetime object to ISO format string.

    Args:
        value: datetime object, string, or None

    Returns:
        ISO format string or original value if already string or None
    """
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.isoformat()
    return value


SecretPath: TypeAlias = tuple[str | int, ...]


def _with_secrets_replaced(
    params: Mapping[str, object],
    replace: Callable[[SecretPath, object], object],
    path: SecretPath = (),
    inside_secret: bool = False,
) -> Mapping[str, object]:
    from litellm.litellm_core_utils.litellm_logging import holds_a_secret

    return {
        key: _with_secret_replaced((*path, key), value, replace, inside_secret or holds_a_secret(key, value))
        for key, value in params.items()
    }


def _with_secret_replaced(
    path: SecretPath, value: object, replace: Callable[[SecretPath, object], object], is_secret: bool
) -> object:
    nested: Final = as_str_mapping(value)
    items: Final = as_object_list(value)
    if len(path) >= DEFAULT_MAX_RECURSE_DEPTH or (nested is None and items is None):
        return replace(path, value) if is_secret else value
    if nested is not None:
        return _with_secrets_replaced(nested, replace, path, is_secret)
    return [_with_secret_replaced((*path, index), item, replace, is_secret) for index, item in enumerate(items or ())]


def _masked_secret(_path: SecretPath, value: object) -> object:
    from litellm.litellm_core_utils.litellm_logging import get_masked_values

    return get_masked_values({"secret": value}, unmasked_length=4, number_of_asterisks=4)["secret"]


def _shown_litellm_params(litellm_params: Mapping[str, object]) -> Mapping[str, object]:
    return _with_secrets_replaced(litellm_params, _masked_secret)


_SET_BY_THE_CONNECTION_TEST: Final = frozenset(("query", "search_provider", "max_results", "timeout"))


def _refused_params_detail(litellm_params: Mapping[str, object]) -> str | None:
    from litellm.search.main import params_the_provider_rejects

    provider: Final = litellm_params.get("search_provider")
    if not isinstance(provider, str) or provider not in SearchProvidersSet:
        return None
    refused: Final = sorted(params_the_provider_rejects(provider, litellm_params))
    if not refused:
        return None
    return f"{provider} does not accept these params: {', '.join(refused)}. Remove them, or set drop_params to true."


def _child(value: object, key: str | int) -> object:
    if isinstance(key, str):
        fields: Final = as_str_mapping(value)
        return None if fields is None else fields.get(key)
    items: Final = as_object_list(value)
    return items[key] if items is not None and key < len(items) else None


def _value_at(params: Mapping[str, object], path: SecretPath) -> object:
    return reduce(_child, path, params)


TeamObjectLookup: TypeAlias = Callable[[str, UserAPIKeyAuth], Awaitable[LiteLLM_TeamTable]]


async def _refresh_router_search_tools() -> None:
    """Push the search tools table into this worker's router.

    Best-effort: the row is already committed, so a refresh failure must not surface as a 500 and
    push the caller into a retry that creates duplicates.
    """
    from litellm.proxy.proxy_server import proxy_config

    try:
        await proxy_config.reload_search_tools_from_db()
    except Exception as e:  # noqa: BLE001  # the row is committed; no refresh failure may reach the caller
        verbose_proxy_logger.exception("Search tool router refresh failed after a management write: %s", e)


class _ListedSearchTool(TypedDict, total=False):
    search_tool_id: ReadOnly[str | None]
    search_tool_name: ReadOnly[Required[str]]
    litellm_params: ReadOnly[Required[Mapping[str, object]]]
    search_tool_info: ReadOnly[dict[object, object] | None]
    created_at: ReadOnly[str | None]
    updated_at: ReadOnly[str | None]


def _with_loaded_tools_where_undecryptable(
    db_search_tools: Sequence[_ListedSearchTool],
) -> Sequence[_ListedSearchTool]:
    from litellm.proxy.proxy_server import llm_router

    kept_search_tools: Final = keep_loaded_search_tools_that_do_not_decrypt(
        db_search_tools, loaded_search_tools=llm_router.settings().search_tools if llm_router is not None else ()
    )
    return [
        {**db_tool, "litellm_params": kept_tool.get("litellm_params")}
        for db_tool, kept_tool in zip(db_search_tools, kept_search_tools, strict=True)
    ]


async def _team_object_from_db(team_id: str, user_api_key_dict: UserAPIKeyAuth) -> LiteLLM_TeamTable:
    from litellm.proxy.auth.auth_checks import get_team_object
    from litellm.proxy.proxy_server import (
        prisma_client,
        proxy_logging_obj,
        user_api_key_cache,
    )

    return await get_team_object(
        team_id=team_id,
        prisma_client=prisma_client,
        user_api_key_cache=user_api_key_cache,
        parent_otel_span=user_api_key_dict.parent_otel_span,
        proxy_logging_obj=proxy_logging_obj,
    )


def _allowlist_team_id(user_api_key_dict: UserAPIKeyAuth) -> str | None:
    """
    The team whose object_permission allowlist scopes this caller, or None when there is none.

    Every Admin UI session key is stamped with UI_SESSION_TOKEN_TEAM_ID, a reserved sentinel that
    never has a row in LiteLLM_TeamTable (`/team/new` rejects it as a real team id), so looking it
    up would raise 404 instead of resolving a team. It carries no allowlist of its own, so the
    caller is scoped by its key-level allowlist alone. Any other team id is looked up for real and
    a failed lookup still surfaces.
    """
    team_id: Final = user_api_key_dict.team_id
    if not team_id or team_id == UI_SESSION_TOKEN_TEAM_ID:
        return None
    return team_id


async def _filter_visible_search_tools(
    search_tools: list[SearchToolInfoResponse],
    user_api_key_dict: UserAPIKeyAuth,
    lookup_team_object: TeamObjectLookup = _team_object_from_db,
    general_settings: Mapping[str, object] | None = None,
) -> list[SearchToolInfoResponse]:
    """
    Drop search tools the caller is not authorized to invoke, applying the same
    key/team/user grants enforced on /search. Admins see all tools unless
    search_tool_deny_by_default applies to their credential.
    """
    from litellm.proxy.auth.auth_checks import (
        can_grants_view_search_tool,
        is_search_tool_deny_by_default_applied,
        resolve_search_tool_grants,
        typed_general_settings,
    )
    from litellm.proxy.proxy_server import general_settings as proxy_general_settings

    settings: Final = typed_general_settings(proxy_general_settings) if general_settings is None else general_settings
    if user_api_key_dict.user_role in (
        LitellmUserRoles.PROXY_ADMIN,
        LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY,
    ) and not is_search_tool_deny_by_default_applied(user_api_key_dict, settings):
        return search_tools

    allowlist_team_id: Final = _allowlist_team_id(user_api_key_dict)

    async def _load_team_object() -> LiteLLM_TeamTable | None:
        return await lookup_team_object(allowlist_team_id, user_api_key_dict) if allowlist_team_id else None

    grants: Final = await resolve_search_tool_grants(user_api_key_dict, settings, _load_team_object)
    return [
        tool
        for tool in search_tools
        if (tool_name := tool.get("search_tool_name")) and can_grants_view_search_tool(tool_name, grants)
    ]


@router.get(
    "/search_tools/list",
    tags=["Search Tools"],
    dependencies=[Depends(user_api_key_auth)],
    response_model=ListSearchToolsResponse,
)
async def list_search_tools(
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    List all search tools that are available in the database and config file.

    Example Request:
    ```bash
    curl -X GET "http://localhost:4000/search_tools/list" -H "Authorization: Bearer <your_api_key>"
    ```

    Example Response:
    ```json
    {
        "search_tools": [
            {
                "search_tool_id": "123e4567-e89b-12d3-a456-426614174000",
                "search_tool_name": "litellm-search",
                "litellm_params": {
                    "search_provider": "perplexity",
                    "api_key": "sk-***",
                    "api_base": "https://api.perplexity.ai"
                },
                "search_tool_info": {
                    "description": "Perplexity search tool"
                },
                "created_at": "2023-11-09T12:34:56.789Z",
                "updated_at": "2023-11-09T12:34:56.789Z",
                "is_from_config": false
            },
            {
                "search_tool_name": "config-search-tool",
                "litellm_params": {
                    "search_provider": "tavily",
                    "api_key": "tvly-***"
                },
                "is_from_config": true
            }
        ]
    }
    ```
    """
    from litellm.proxy.proxy_server import prisma_client, proxy_config

    if prisma_client is None:
        raise HTTPException(status_code=500, detail="Prisma client not initialized")

    try:
        search_tools_from_db = _with_loaded_tools_where_undecryptable(
            await SEARCH_TOOL_REGISTRY.get_all_search_tools_from_db(prisma_client=prisma_client)
        )

        db_tool_names: Final = {tool.get("search_tool_name") for tool in search_tools_from_db}

        search_tool_configs: list[SearchToolInfoResponse] = []

        config_search_tools = []

        try:
            config: Final = await proxy_config.get_config()
            parsed_tools: Final = proxy_config.parse_search_tools(config)
            if parsed_tools:
                config_search_tools = parsed_tools
        except Exception as e:
            verbose_proxy_logger.debug("Could not get config-defined search tools: %s", e)

        for config_search_tool in config_search_tools:
            tool_name = config_search_tool.get("search_tool_name")
            if tool_name:
                litellm_params_dict = dict(config_search_tool.get("litellm_params", {}))
                masked_litellm_params_dict = dict(_shown_litellm_params(litellm_params_dict))
                config_tool_info = config_search_tool.get("search_tool_info")

                search_tool_configs.append(
                    SearchToolInfoResponse(
                        search_tool_id=None,
                        search_tool_name=tool_name,
                        litellm_params=masked_litellm_params_dict,
                        search_tool_info=(dict(config_tool_info) if config_tool_info else None),
                        created_at=None,
                        updated_at=None,
                        is_from_config=True,
                    )
                )

        search_tool_configs = [
            tool for tool in search_tool_configs if tool.get("search_tool_name") not in db_tool_names
        ]

        for db_search_tool in search_tools_from_db:
            litellm_params_dict = dict(db_search_tool.get("litellm_params", {}))
            masked_litellm_params_dict = dict(_shown_litellm_params(litellm_params_dict))

            search_tool_configs.append(
                SearchToolInfoResponse(
                    search_tool_id=db_search_tool.get("search_tool_id"),
                    search_tool_name=db_search_tool.get("search_tool_name", ""),
                    litellm_params=masked_litellm_params_dict,
                    search_tool_info=db_search_tool.get("search_tool_info"),
                    created_at=_convert_datetime_to_str(db_search_tool.get("created_at")),
                    updated_at=_convert_datetime_to_str(db_search_tool.get("updated_at")),
                    is_from_config=False,
                )
            )

        visible_search_tools: Final = await _filter_visible_search_tools(search_tool_configs, user_api_key_dict)

        return ListSearchToolsResponse(search_tools=visible_search_tools)
    except HTTPException:
        raise
    except Exception as e:
        verbose_proxy_logger.exception("Error getting search tools: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


class CreateSearchToolRequest(LiteLLMBaseModel):
    search_tool: SearchTool


@router.post(
    "/search_tools",
    tags=["Search Tools"],
    dependencies=[Depends(user_api_key_auth)],
)
async def create_search_tool(request: CreateSearchToolRequest):
    """
    Create a new search tool.

    Example Request:
    ```bash
    curl -X POST "http://localhost:4000/search_tools" \\
        -H "Authorization: Bearer <your_api_key>" \\
        -H "Content-Type: application/json" \\
        -d '{
            "search_tool": {
                "search_tool_name": "litellm-search",
                "litellm_params": {
                    "search_provider": "perplexity",
                    "api_key": "sk-..."
                },
                "search_tool_info": {
                    "description": "Perplexity search tool"
                }
            }
        }'
    ```

    Example Response:
    ```json
    {
        "search_tool_id": "123e4567-e89b-12d3-a456-426614174000",
        "search_tool_name": "litellm-search",
        "litellm_params": {
            "search_provider": "perplexity",
            "api_key": "sk-..."
        },
        "search_tool_info": {
            "description": "Perplexity search tool"
        },
        "created_at": "2023-11-09T12:34:56.789Z",
        "updated_at": "2023-11-09T12:34:56.789Z"
    }
    ```
    """
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise HTTPException(status_code=500, detail="Prisma client not initialized")

    refused: Final = _refused_params_detail(request.search_tool["litellm_params"])
    if refused is not None:
        raise HTTPException(status_code=400, detail=refused)

    try:
        result: Final = await SEARCH_TOOL_REGISTRY.add_search_tool_to_db(
            search_tool=request.search_tool, prisma_client=prisma_client
        )

        await _refresh_router_search_tools()

        verbose_proxy_logger.debug(
            "Successfully added search tool '%s' to database.",
            result.get("search_tool_name"),
        )

        return result
    except Exception as e:
        verbose_proxy_logger.exception("Error adding search tool to db: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


class UpdateSearchToolRequest(LiteLLMBaseModel):
    search_tool: SearchTool


_SEARCH_TOOL_LITELLM_PARAMS: Final = TypeAdapter(SearchToolLiteLLMParams)
_SETTINGS_THAT_DO_NOT_MOVE_SECRETS: Final = frozenset(
    {"input_cost_per_query", "timeout", "max_retries", "search_tool_name"}
)


@dataclass(frozen=True, slots=True)
class _MaskedSecretsRefused:
    detail: str


def _carries_masked_secret(params: Mapping[str, object]) -> bool:
    from litellm.litellm_core_utils.litellm_logging import is_masked_value

    return _with_secrets_replaced(params, lambda _path, value: None if is_masked_value(value) else value) != params


def _settings_besides_secrets(params: Mapping[str, object]) -> Mapping[str, object]:
    return {
        key: value
        for key, value in _with_secrets_replaced(params, lambda _path, _value: None).items()
        if key not in _SETTINGS_THAT_DO_NOT_MOVE_SECRETS and value is not None
    }


def _keep_stored_secrets_sent_back_masked(sent: SearchTool, stored: SearchTool) -> SearchTool | _MaskedSecretsRefused:
    sent_params: Final = sent["litellm_params"]
    stored_params: Final = stored["litellm_params"]
    shown_params: Final = _shown_litellm_params(stored_params)

    def stored_if_sent_back_masked(path: SecretPath, value: object) -> object:
        stored_value: Final = _value_at(stored_params, path)
        return stored_value if value == _value_at(shown_params, path) != stored_value else value

    restored_params: Final = _with_secrets_replaced(sent_params, stored_if_sent_back_masked)
    if restored_params == sent_params and not _carries_masked_secret(sent_params):
        return sent
    if _carries_masked_secret(restored_params) or _settings_besides_secrets(sent_params) != _settings_besides_secrets(
        stored_params
    ):
        return _MaskedSecretsRefused(
            detail="Send the secret values again: this edit sends a masked value that matches no stored secret, "
            "or changes a setting that can decide where the secrets are sent"
        )
    return {**sent, "litellm_params": _SEARCH_TOOL_LITELLM_PARAMS.validate_python(restored_params)}


@router.put(
    "/search_tools/{search_tool_id}",
    tags=["Search Tools"],
    dependencies=[Depends(user_api_key_auth)],
)
async def update_search_tool(search_tool_id: str, request: UpdateSearchToolRequest):
    """
    Update an existing search tool.

    Example Request:
    ```bash
    curl -X PUT "http://localhost:4000/search_tools/123e4567-e89b-12d3-a456-426614174000" \\
        -H "Authorization: Bearer <your_api_key>" \\
        -H "Content-Type: application/json" \\
        -d '{
            "search_tool": {
                "search_tool_name": "updated-search",
                "litellm_params": {
                    "search_provider": "perplexity",
                    "api_key": "sk-new-key"
                },
                "search_tool_info": {
                    "description": "Updated search tool"
                }
            }
        }'
    ```

    Example Response:
    ```json
    {
        "search_tool_id": "123e4567-e89b-12d3-a456-426614174000",
        "search_tool_name": "updated-search",
        "litellm_params": {
            "search_provider": "perplexity",
            "api_key": "sk-new-key"
        },
        "search_tool_info": {
            "description": "Updated search tool"
        },
        "created_at": "2023-11-09T12:34:56.789Z",
        "updated_at": "2023-11-09T13:45:12.345Z"
    }
    ```
    """
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise HTTPException(status_code=500, detail="Prisma client not initialized")

    refused: Final = _refused_params_detail(request.search_tool["litellm_params"])
    if refused is not None:
        raise HTTPException(status_code=400, detail=refused)

    try:
        # Check if search tool exists
        existing_tool: Final = await SEARCH_TOOL_REGISTRY.get_search_tool_by_id_from_db(
            search_tool_id=search_tool_id, prisma_client=prisma_client
        )

        if existing_tool is None:
            raise HTTPException(
                status_code=404,
                detail=f"Search tool with ID {search_tool_id} not found",
            )

        search_tool: Final = _keep_stored_secrets_sent_back_masked(request.search_tool, existing_tool)
        if isinstance(search_tool, _MaskedSecretsRefused):
            raise HTTPException(status_code=400, detail=search_tool.detail)

        result: Final = await SEARCH_TOOL_REGISTRY.update_search_tool_in_db(
            search_tool_id=search_tool_id,
            search_tool=search_tool,
            prisma_client=prisma_client,
        )

        await _refresh_router_search_tools()

        verbose_proxy_logger.debug(
            "Successfully updated search tool '%s' in database.",
            result.get("search_tool_name"),
        )

        return {**result, "litellm_params": request.search_tool["litellm_params"]}
    except HTTPException as e:
        raise e
    except Exception as e:
        verbose_proxy_logger.exception("Error updating search tool: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


@router.delete(
    "/search_tools/{search_tool_id}",
    tags=["Search Tools"],
    dependencies=[Depends(user_api_key_auth)],
)
async def delete_search_tool(search_tool_id: str):
    """
    Delete a search tool.

    Example Request:
    ```bash
    curl -X DELETE "http://localhost:4000/search_tools/123e4567-e89b-12d3-a456-426614174000" \\
        -H "Authorization: Bearer <your_api_key>"
    ```

    Example Response:
    ```json
    {
        "message": "Search tool 123e4567-e89b-12d3-a456-426614174000 deleted successfully",
        "search_tool_name": "litellm-search"
    }
    ```
    """
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise HTTPException(status_code=500, detail="Prisma client not initialized")

    try:
        # Check if search tool exists
        existing_tool: Final = await SEARCH_TOOL_REGISTRY.get_search_tool_by_id_from_db(
            search_tool_id=search_tool_id, prisma_client=prisma_client
        )

        if existing_tool is None:
            raise HTTPException(
                status_code=404,
                detail=f"Search tool with ID {search_tool_id} not found",
            )

        result: Final = await SEARCH_TOOL_REGISTRY.delete_search_tool_from_db(
            search_tool_id=search_tool_id, prisma_client=prisma_client
        )

        await _refresh_router_search_tools()

        verbose_proxy_logger.debug("Successfully deleted search tool from database.")

        return result
    except HTTPException as e:
        raise e
    except Exception as e:
        verbose_proxy_logger.exception("Error deleting search tool: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


@router.get(
    "/search_tools/{search_tool_id}",
    tags=["Search Tools"],
    dependencies=[Depends(user_api_key_auth)],
)
async def get_search_tool_info(search_tool_id: str):
    """
    Get detailed information about a specific search tool by ID.

    Example Request:
    ```bash
    curl -X GET "http://localhost:4000/search_tools/123e4567-e89b-12d3-a456-426614174000" \\
        -H "Authorization: Bearer <your_api_key>"
    ```

    Example Response:
    ```json
    {
        "search_tool_id": "123e4567-e89b-12d3-a456-426614174000",
        "search_tool_name": "litellm-search",
        "litellm_params": {
            "search_provider": "perplexity",
            "api_key": "sk-***"
        },
        "search_tool_info": {
            "description": "Perplexity search tool"
        },
        "created_at": "2023-11-09T12:34:56.789Z",
        "updated_at": "2023-11-09T12:34:56.789Z"
    }
    ```
    """
    from litellm.proxy.proxy_server import prisma_client

    if prisma_client is None:
        raise HTTPException(status_code=500, detail="Prisma client not initialized")

    try:
        db_result: Final = await SEARCH_TOOL_REGISTRY.get_search_tool_by_id_from_db(
            search_tool_id=search_tool_id, prisma_client=prisma_client
        )

        if db_result is None:
            raise HTTPException(
                status_code=404,
                detail=f"Search tool with ID {search_tool_id} not found",
            )
        result: Final = _with_loaded_tools_where_undecryptable((db_result,))[0]

        # Mask sensitive data
        litellm_params_dict: Final = dict(result.get("litellm_params", {}))
        masked_litellm_params_dict: Final = dict(_shown_litellm_params(litellm_params_dict))

        return SearchToolInfoResponse(
            search_tool_id=result.get("search_tool_id"),
            search_tool_name=result.get("search_tool_name", ""),
            litellm_params=masked_litellm_params_dict,
            search_tool_info=result.get("search_tool_info"),
            created_at=_convert_datetime_to_str(result.get("created_at")),
            updated_at=_convert_datetime_to_str(result.get("updated_at")),
            is_from_config=False,  # This endpoint only returns DB tools
        )
    except HTTPException as e:
        raise e
    except Exception as e:
        verbose_proxy_logger.exception("Error getting search tool info: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


class TestSearchToolConnectionRequest(LiteLLMBaseModel):
    litellm_params: dict[str, Any]


@router.post(
    "/search_tools/test_connection",
    openapi_extra=route_category(RouteCategory.CONNECTION_TEST),
    tags=["Search Tools"],
    dependencies=[Depends(user_api_key_auth)],
)
async def test_search_tool_connection(request: TestSearchToolConnectionRequest):
    """
    Test connection to a search provider with the given configuration.
    
    Makes a simple test search query to verify the API key and configuration are valid.

    Example Request:
    ```bash
    curl -X POST "http://localhost:4000/search_tools/test_connection" \\
        -H "Authorization: Bearer <your_api_key>" \\
        -H "Content-Type: application/json" \\
        -d '{
            "litellm_params": {
                "search_provider": "perplexity",
                "api_key": "sk-..."
            }
        }'
    ```

    Example Response (Success):
    ```json
    {
        "status": "success",
        "message": "Successfully connected to perplexity search provider",
        "test_query": "test",
        "results_count": 5
    }
    ```

    Example Response (Failure):
    ```json
    {
        "status": "error",
        "message": "Authentication failed: Invalid API key",
        "error_type": "AuthenticationError"
    }
    ```
    """
    try:
        from litellm.search import asearch

        # Extract params from request
        litellm_params: Final = request.litellm_params
        search_provider: Final = litellm_params.get("search_provider")

        if not search_provider:
            raise HTTPException(status_code=400, detail="search_provider is required in litellm_params")

        verbose_proxy_logger.debug("Testing connection to search provider: %s", search_provider)

        # Make a simple test search query with max_results=1 to minimize cost
        test_query: Final = "test"
        response: Final = await asearch(
            query=test_query,
            search_provider=search_provider,
            max_results=1,  # Minimize results to reduce cost
            timeout=10.0,  # 10 second timeout for test
            **{key: value for key, value in litellm_params.items() if key not in _SET_BY_THE_CONNECTION_TEST},
        )

        verbose_proxy_logger.debug("Successfully tested connection to %s search provider", search_provider)

        return {
            "status": "success",
            "message": f"Successfully connected to {search_provider} search provider",
            "test_query": test_query,
            "results_count": (len(response.results) if response and response.results else 0),
        }

    except Exception as e:
        error_message: Final = str(e)
        error_type: Final = type(e).__name__

        verbose_proxy_logger.exception("Failed to connect to search provider: %s", error_message)

        # Return error details in a structured format
        return {
            "status": "error",
            "message": error_message,
            "error_type": error_type,
        }


@router.get(
    "/search_tools/ui/available_providers",
    tags=["Search Tools"],
    dependencies=[Depends(user_api_key_auth)],
)
async def get_available_search_providers():
    """
    Get the list of available search providers with their configuration fields.
    
    Auto-discovers search providers and their UI-friendly names from transformation configs.

    Example Request:
    ```bash
    curl -X GET "http://localhost:4000/search_tools/ui/available_providers" \\
        -H "Authorization: Bearer <your_api_key>"
    ```

    Example Response:
    ```json
    {
        "providers": [
            {
                "provider_name": "perplexity",
                "ui_friendly_name": "Perplexity"
            },
            {
                "provider_name": "tavily",
                "ui_friendly_name": "Tavily"
            }
        ]
    }
    ```
    """
    try:
        from litellm.utils import ProviderConfigManager

        available_providers: Final[list[dict[str, str]]] = []

        # Auto-discover providers from SearchProviders enum
        for provider in SearchProviders:
            try:
                # Get the config class for this provider
                config = ProviderConfigManager.get_provider_search_config(provider=provider)

                if config is not None and config.dashboard_configurable():
                    # Get the UI-friendly name from the config class
                    ui_name = config.ui_friendly_name()

                    available_providers.append(
                        {
                            "provider_name": provider.value,
                            "ui_friendly_name": ui_name,
                        }
                    )
            except Exception as e:
                verbose_proxy_logger.debug("Could not get config for search provider %s: %s", provider.value, e)
                continue

        return {"providers": available_providers}
    except Exception as e:
        verbose_proxy_logger.exception("Error getting available search providers: %s", e)
        raise HTTPException(status_code=500, detail=str(e))
