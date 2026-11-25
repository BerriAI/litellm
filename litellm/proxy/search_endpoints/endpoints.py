#### Search Endpoints #####

from collections.abc import Mapping
from typing import Annotated, Final

import orjson
from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.responses import ORJSONResponse
from pydantic import ValidationError

from litellm._logging import verbose_proxy_logger
from litellm.llms.openai.passthrough.transformation import OpenAIPassthroughConfig
from litellm.proxy._types import *
from litellm.proxy.auth.user_api_key_auth import UserAPIKeyAuth, user_api_key_auth
from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
from litellm.proxy.common_utils.custom_openapi_spec import inline_request_body
from litellm.proxy.route_llm_request import ProxyMissingRequiredParamError
from litellm.types.llms.openai import OpenAIAlphaSearchRequest, OpenAIAlphaSearchResponse

router: Final = APIRouter()

_ALPHA_SEARCH_REQUEST_BODY: Final = inline_request_body(
    OpenAIAlphaSearchRequest,
    {"id": "search-1", "model": "gpt-6.2-sol", "commands": {"search_query": [{"q": "LiteLLM documentation"}]}},
)


@router.post(
    "/v1/search/{search_tool_name}",
    dependencies=[Depends(user_api_key_auth)],
    response_class=ORJSONResponse,
    tags=["search"],
)
@router.post(
    "/search/{search_tool_name}",
    dependencies=[Depends(user_api_key_auth)],
    response_class=ORJSONResponse,
    tags=["search"],
)
@router.post(
    "/v1/search",
    dependencies=[Depends(user_api_key_auth)],
    response_class=ORJSONResponse,
    tags=["search"],
)
@router.post(
    "/search",
    dependencies=[Depends(user_api_key_auth)],
    response_class=ORJSONResponse,
    tags=["search"],
)
async def search(
    request: Request,
    fastapi_response: Response,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
    search_tool_name: str | None = None,
):
    """
    Search endpoint for performing web searches.
    
    Follows the Perplexity Search API spec:
    https://docs.perplexity.ai/api-reference/search-post
    
    The search_tool_name can be passed either:
    1. In the URL path: /v1/search/{search_tool_name}
    2. In the request body: {"search_tool_name": "..."}
    
    Example with search_tool_name in URL (recommended - keeps body Perplexity-compatible):
    ```bash
    curl -X POST "http://localhost:4000/v1/search/litellm-search" \
        -H "Authorization: Bearer $LITELLM_MASTER_KEY" \
        -H "Content-Type: application/json" \
        -d '{
            "query": "latest AI developments 2024",
            "max_results": 5,
            "search_domain_filter": ["arxiv.org", "nature.com"],
            "country": "US"
        }'
    ```
    
    Example with search_tool_name in body:
    ```bash
    curl -X POST "http://localhost:4000/v1/search" \
        -H "Authorization: Bearer $LITELLM_MASTER_KEY" \
        -H "Content-Type: application/json" \
        -d '{
            "search_tool_name": "litellm-search",
            "query": "latest AI developments 2024",
            "max_results": 5,
            "search_domain_filter": ["arxiv.org", "nature.com"],
            "country": "US"
        }'
    ```
    
    Request Body Parameters (when search_tool_name not in URL):
    - search_tool_name (str, required if not in URL): Name of the search tool configured in router
    - query (str or list[str], required): Search query
    - max_results (int, optional): Maximum number of results (1-20), default 10
    - search_domain_filter (list[str], optional): List of domains to filter (max 20)
    - max_tokens_per_page (int, optional): Max tokens per page, default 1024
    - country (str, optional): Country code filter (e.g., 'US', 'GB', 'DE')
    
    When using URL path parameter, only Perplexity-compatible parameters are needed in body:
    - query (str or list[str], required): Search query
    - max_results (int, optional): Maximum number of results (1-20), default 10
    - search_domain_filter (list[str], optional): List of domains to filter (max 20)
    - max_tokens_per_page (int, optional): Max tokens per page, default 1024
    - country (str, optional): Country code filter (e.g., 'US', 'GB', 'DE')
    
    Response follows Perplexity Search API format:
    ```json
    {
        "object": "search",
        "results": [
            {
                "title": "Result title",
                "url": "https://example.com",
                "snippet": "Result snippet...",
                "date": "2024-01-01",
                "last_updated": "2024-01-01"
            }
        ]
    }
    ```
    """
    from litellm.proxy.proxy_server import (
        general_settings,
        llm_router,
        proxy_config,
        proxy_logging_obj,
        select_data_generator,
        user_api_base,
        user_max_tokens,
        user_model,
        user_request_timeout,
        user_temperature,
        version,
    )

    # Read request body
    body: Final = await request.body()
    data: Final = orjson.loads(body)

    # If search_tool_name is provided in URL path, use it (takes precedence over body)
    if search_tool_name is not None:
        data["search_tool_name"] = search_tool_name

    from litellm.proxy.auth.auth_checks import can_token_call_search_tool
    from litellm.proxy.common_utils.http_parsing_utils import resolve_inference_model

    routed_search_tool_name: Final = data.get("search_tool_name") or resolve_inference_model(
        data.get("model"), general_settings, user_model
    )
    if not isinstance(routed_search_tool_name, str) or not routed_search_tool_name:
        raise ProxyMissingRequiredParamError(route="/search", param="search_tool_name")
    try:
        await can_token_call_search_tool(search_tool_name=routed_search_tool_name, valid_token=user_api_key_dict)
    except ProxyException as e:
        verbose_proxy_logger.debug("Search tool authorization denied: %s", e.type)
        raise

    if "search_tool_name" in data and data["search_tool_name"]:
        data["model"] = data["search_tool_name"]
        search_tool_name_value: Final = data["search_tool_name"]

        if llm_router is not None and llm_router.settings().is_set("search_tools"):
            router_search_tools: Final = llm_router.settings().search_tools
            verbose_proxy_logger.debug(
                "Search endpoint - Looking for search_tool_name: %s. Available search tools in router: %s. Total search tools: %s",
                search_tool_name_value,
                [tool.get("search_tool_name") for tool in router_search_tools],
                len(router_search_tools),
            )

            matching_tools: Final = [
                tool for tool in router_search_tools if tool.get("search_tool_name") == search_tool_name_value
            ]

            if matching_tools:
                search_tool: Final = matching_tools[0]
                search_provider: Final = search_tool.get("litellm_params", {}).get("search_provider")

                if search_provider:
                    data["custom_llm_provider"] = search_provider

                if "metadata" not in data:
                    data["metadata"] = {}
                data["metadata"]["model_group"] = search_tool_name_value

    # Ensure team context is available to search router credential resolution.
    # add_litellm_data_to_request() also injects these values, but this keeps
    # search endpoint behavior explicit and resilient for direct router paths.
    if "metadata" not in data or not isinstance(data.get("metadata"), dict):
        data["metadata"] = {}
    if getattr(user_api_key_dict, "team_metadata", None) is not None:
        data["metadata"]["user_api_key_team_metadata"] = user_api_key_dict.team_metadata
    if getattr(user_api_key_dict, "team_id", None) is not None:
        data["metadata"]["user_api_key_team_id"] = user_api_key_dict.team_id

    # Process request using ProxyBaseLLMRequestProcessing
    processor: Final = ProxyBaseLLMRequestProcessing(data=data)
    try:
        return await processor.base_process_llm_request(
            request=request,
            fastapi_response=fastapi_response,
            user_api_key_dict=user_api_key_dict,
            route_type="asearch",
            proxy_logging_obj=proxy_logging_obj,
            llm_router=llm_router,
            general_settings=general_settings,
            proxy_config=proxy_config,
            select_data_generator=select_data_generator,
            model=None,
            user_model=user_model,
            user_temperature=user_temperature,
            user_request_timeout=user_request_timeout,
            user_max_tokens=user_max_tokens,
            user_api_base=user_api_base,
            version=version,
        )
    except Exception as e:
        raise await processor.handle_llm_api_exception(
            e=e,
            user_api_key_dict=user_api_key_dict,
            proxy_logging_obj=proxy_logging_obj,
            version=version,
        )


@router.get(
    "/v1/search/tools",
    dependencies=[Depends(user_api_key_auth)],
    response_class=ORJSONResponse,
    tags=["search"],
)
@router.get(
    "/search/tools",
    dependencies=[Depends(user_api_key_auth)],
    response_class=ORJSONResponse,
    tags=["search"],
)
async def list_search_tools(
    request: Request,
    fastapi_response: Response,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    List all available search tools configured in the router.
    
    This endpoint returns the search tools that are currently loaded and available
    for use with the /v1/search endpoint.
    
    Example:
    ```bash
    curl -X GET "http://localhost:4000/v1/search/tools" \
        -H "Authorization: Bearer $LITELLM_MASTER_KEY"
    ```
    
    Response:
    ```json
    {
        "object": "list",
        "data": [
            {
                "search_tool_name": "litellm-search",
                "search_provider": "perplexity",
                "description": "Perplexity search tool"
            }
        ]
    }
    ```
    """
    from litellm.proxy.proxy_server import llm_router

    try:
        search_tools_list: Final[list[Mapping[str, object]]] = []

        if llm_router is not None and llm_router.settings().is_set("search_tools"):
            for tool in llm_router.settings().search_tools:
                tool_info = {
                    "search_tool_name": tool.get("search_tool_name"),
                    "search_provider": tool.get("litellm_params", {}).get("search_provider"),
                }

                # Add description if available
                if "search_tool_info" in tool and tool["search_tool_info"]:
                    description = tool["search_tool_info"].get("description")
                    if description:
                        tool_info["description"] = description

                search_tools_list.append(tool_info)

        return {"object": "list", "data": search_tools_list}
    except Exception as e:
        from litellm._logging import verbose_proxy_logger

        verbose_proxy_logger.exception("Error listing search tools: %s", e)
        raise HTTPException(status_code=500, detail=str(e))


@router.post(
    "/v1/alpha/search",
    dependencies=[Depends(user_api_key_auth)],
    tags=["search"],
    openapi_extra={"requestBody": _ALPHA_SEARCH_REQUEST_BODY},
    responses={200: {"model": OpenAIAlphaSearchResponse}},
)
@router.post(
    "/alpha/search",
    dependencies=[Depends(user_api_key_auth)],
    tags=["search"],
    openapi_extra={"requestBody": _ALPHA_SEARCH_REQUEST_BODY},
    responses={200: {"model": OpenAIAlphaSearchResponse}},
)
async def alpha_search(
    request: Request,
    fastapi_response: Response,
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> Response:
    """
    OpenAI's standalone web search, which Codex CLI calls for its built-in web search tool.

    The body's `model` picks the deployment, which has to be an OpenAI one. The proxy sends the body to that
    deployment's `{api_base}/alpha/search` with the deployment's key and returns OpenAI's response as is.
    """
    from litellm.proxy.proxy_server import (
        general_settings,
        llm_router,
        proxy_config,
        proxy_logging_obj,
        user_api_base,
        user_max_tokens,
        user_model,
        user_request_timeout,
        user_temperature,
        version,
    )

    try:
        search_request: Final = OpenAIAlphaSearchRequest.model_validate_json(await request.body())
    except ValidationError as e:
        raise ProxyException(
            message=f"Invalid /alpha/search request: {e}", type="invalid_request_error", param=None, code=400
        ) from e

    processor: Final = ProxyBaseLLMRequestProcessing(
        data={
            "model": search_request.model,
            "method": "POST",
            "endpoint": "alpha/search",
            "json": search_request.model_dump(exclude_unset=True),
            "provider_config": OpenAIPassthroughConfig(),
        }
    )
    try:
        return await processor.base_passthrough_process_llm_request(
            request=request,
            fastapi_response=fastapi_response,
            user_api_key_dict=user_api_key_dict,
            proxy_logging_obj=proxy_logging_obj,
            llm_router=llm_router,
            general_settings=general_settings,
            proxy_config=proxy_config,
            model=search_request.model,
            user_model=user_model,
            user_temperature=user_temperature,
            user_request_timeout=user_request_timeout,
            user_max_tokens=user_max_tokens,
            user_api_base=user_api_base,
            version=version,
        )
    except Exception as e:  # noqa: BLE001  # every failure is mapped to the proxy's OpenAI-shaped error
        raise await processor.handle_llm_api_exception(
            e=e,
            user_api_key_dict=user_api_key_dict,
            proxy_logging_obj=proxy_logging_obj,
            version=version,
        )
