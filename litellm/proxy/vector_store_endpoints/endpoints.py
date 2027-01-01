from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Annotated,
    Final,
    Protocol,
    cast,  # noqa: TID251  # jsonify_object in proxy/utils.py is annotated with a bare dict
)

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from pydantic import TypeAdapter

from litellm.constants import VECTOR_STORE_CALLER_METADATA_KWARG
from litellm.integrations.vector_store_integrations.vector_store_pre_call_hook import (
    LiteLLM_ManagedVectorStore,
)
from litellm.litellm_core_utils.core_helpers import (
    as_object_list,
    as_str_mapping,
    decoded_json_object,
    require_attributes,
)
from litellm.llms.base_llm.managed_resources.utils import is_base64_encoded_unified_id
from litellm.proxy._types import CommonProxyErrors, ProxyErrorTypes, ProxyException, UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
from litellm.proxy.common_utils.http_parsing_utils import read_raw_json_body
from litellm.proxy.common_utils.registry_read_through import register_created_vector_store_index
from litellm.proxy.litellm_pre_call_utils import (
    drop_client_set_user_api_key_fields,
    drop_client_set_user_api_key_metadata_fields,
)
from litellm.proxy.route_llm_request import JSON_OBJECT_ADAPTER
from litellm.proxy.utils import jsonify_object
from litellm.proxy.vector_store_endpoints.utils import (
    GrantedDeploymentCredentials,
    NoGrantedDeployment,
    ProxyProviderCredentials,
    assert_proxy_admin_for_vector_store_index_management,
    assert_user_can_access_vector_store,
    get_litellm_managed_vector_store,
    model_less_vector_store_credentials,
    resolve_vector_store_fallback_plan,
    with_managed_search_file_ids,
)
from litellm.repositories.table_repositories import ManagedVectorStoreIndexRepository
from litellm.types.utils import LlmProviders
from litellm.types.vector_stores import IndexCreateRequest, IndexListResponse
from litellm.vector_stores.fallbacks import vector_store_fallback_context
from litellm.vector_stores.search_query import store_search_params, with_caller_query_params
from litellm.vector_stores.utils import VectorStoreWriteBody, callers_metadata_snapshot
from litellm.vector_stores.vector_store_registry import VectorStoreIndexRegistry

if TYPE_CHECKING:
    from litellm import Router

router: Final = APIRouter()

_DECODED_JSON: Final = TypeAdapter(object)


class _CreatesManagedVectorStores(Protocol):
    async def acreate_vector_store(
        self,
        create_request: Mapping[str, object],
        llm_router: "Router",
        target_model_names_list: Sequence[object],
        litellm_parent_otel_span: object,
        user_api_key_dict: UserAPIKeyAuth,
    ) -> object: ...


BLOCKED_QUERY_EMBEDDING_SELECTION_PARAMS: Final = frozenset(
    {
        "embedding_model",
        "litellm_embedding_model",
        "litellm_embedding_config",
        "litellm_credential_name",
    }
)


def reject_caller_embedding_selection_params(payload: Mapping[str, object], source: str) -> None:
    blocked: Final = sorted(BLOCKED_QUERY_EMBEDDING_SELECTION_PARAMS & payload.keys())
    if blocked:
        raise HTTPException(
            status_code=400,
            detail={
                "error": f"'{blocked[0]}' cannot be set in {source}. "
                "Embedding configuration comes from the vector store's server-side registration."
            },
        )


_REGISTRATION_ONLY_OPENSEARCH_PARAMS: Final = frozenset(
    ("opensearch_index_name", "opensearch_search_pipeline", "opensearch_hybrid_search")
)


def reject_caller_opensearch_store_params(
    caller_body: Mapping[str, object], request_fields: Mapping[str, object], source: str
) -> None:
    provider: Final = request_fields.get("custom_llm_provider")
    if not isinstance(provider, str) or provider.split("/", 1)[0] != LlmProviders.OPENSEARCH.value:
        return
    blocked: Final = next((key for key in caller_body if key in _REGISTRATION_ONLY_OPENSEARCH_PARAMS), None)
    if blocked is not None:
        raise HTTPException(
            status_code=400,
            detail={
                "error": f"'{blocked}' cannot be set in {source}. "
                "It comes from the vector store's server-side registration."
            },
        )


def reject_caller_fallback_selection(payload: Mapping[str, object], *, enabled: bool) -> None:
    from litellm.litellm_core_utils.clientside_credential_handler import UPSTREAM_BOUND_PARAMS

    always: Final = frozenset({"fallbacks", "_vector_store_fallback_plan"})
    owned: Final = UPSTREAM_BOUND_PARAMS | frozenset(
        {"model", "custom_llm_provider", "client", "extra_query", "timeout", "request_timeout"}
    )
    blocked: Final = always | owned if enabled else always
    found: Final = next((key for key in payload if key in blocked), None)
    if found is not None:
        raise HTTPException(status_code=400, detail=f"'{found}' is owned by the vector store registration")


########################################################
# OpenAI Compatible Endpoints
########################################################


def build_request_data_from_managed_vector_store(
    vector_store: LiteLLM_ManagedVectorStore,
) -> Mapping[str, object]:
    top_level: Final = MappingProxyType(
        {
            key: vector_store.get(key)
            for key in ("custom_llm_provider", "litellm_credential_name")
            if key in vector_store
        }
    )
    litellm_params: Final[Mapping[str, object]] = vector_store.get("litellm_params") or MappingProxyType({})
    return MappingProxyType({**top_level, **store_search_params(litellm_params)})


def _requested_provider(data: Mapping[str, object]) -> str:
    provider: Final = data.get("custom_llm_provider")
    return provider if isinstance(provider, str) and provider else LlmProviders.OPENAI.value


def _carries_own_provider_key(data: Mapping[str, object]) -> bool:
    api_key: Final = data.get("api_key")
    return isinstance(api_key, str) and bool(api_key.strip())


async def _with_model_less_caller_credentials(
    data: Mapping[str, object], user_api_key_dict: UserAPIKeyAuth
) -> Mapping[str, object]:
    from litellm.proxy.proxy_server import llm_router

    if data.get("model"):
        return data
    match await model_less_vector_store_credentials(llm_router, user_api_key_dict, _requested_provider(data)):
        case ProxyProviderCredentials():
            return data
        case GrantedDeploymentCredentials() if _carries_own_provider_key(data):
            return data
        case GrantedDeploymentCredentials(credentials=credentials):
            return {
                **{key: value for key, value in data.items() if key not in ("api_base", "litellm_credential_name")},
                **credentials,
            }
        case NoGrantedDeployment(custom_llm_provider=provider):
            raise ProxyException(
                message=f"Access denied: this key cannot use any {provider} deployment, "
                f"so it cannot call the {provider} vector store API",
                type=ProxyErrorTypes.key_model_access_denied,
                param="custom_llm_provider" if "custom_llm_provider" in data else None,
                code=403,
            )


async def _update_request_data_with_litellm_managed_vector_store_registry(
    data: dict[str, object] | dict[str, str],
    vector_store_id: str,
    user_api_key_dict: UserAPIKeyAuth | None = None,
    *,
    include_search_defaults: bool = True,
    leaves_managed_ids_to_hook: bool = False,
) -> dict[str, object] | dict[str, str]:
    """
    Update the request data with the litellm managed vector store registry.

    Args:
        data: Request data to update
        vector_store_id: ID of the vector store
        user_api_key_dict: User API key authentication info for access control
        include_search_defaults: Merge search defaults before hooks when no fallback plan applies
        leaves_managed_ids_to_hook: Leave a managed id unchecked here, since the managed vector store hook routes it

    Raises:
        HTTPException: If user doesn't have access to the vector store
    """
    vector_store_to_run: Final[LiteLLM_ManagedVectorStore | None] = await get_litellm_managed_vector_store(
        vector_store_id=vector_store_id
    )
    if vector_store_to_run is None:
        if user_api_key_dict is None or (leaves_managed_ids_to_hook and is_base64_encoded_unified_id(vector_store_id)):
            return data
        return dict(await _with_model_less_caller_credentials(data, user_api_key_dict))
    if user_api_key_dict is not None:
        await assert_user_can_access_vector_store(
            vector_store=vector_store_to_run,
            user_api_key_dict=user_api_key_dict,
        )
    return {
        **data,
        **{
            key: value
            for key, value in build_request_data_from_managed_vector_store(vector_store_to_run).items()
            if include_search_defaults or key not in ("filters", "max_num_results", "ranking_options", "rewrite_query")
        },
    }


@router.post(
    "/v1/vector_stores/{vector_store_id:path}/search",
    dependencies=[Depends(user_api_key_auth)],
)
@router.post(
    "/vector_stores/{vector_store_id:path}/search",
    dependencies=[Depends(user_api_key_auth)],
)
async def vector_store_search(
    request: Request,
    vector_store_id: str,
    fastapi_response: Response,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Search a vector store.

    API Reference:
    https://platform.openai.com/docs/api-reference/vector-stores/search
    """
    from litellm.proxy.proxy_server import (
        general_settings,
        llm_router,
        proxy_config,
        proxy_logging_obj,
        read_request_body,
        select_data_generator,
        user_api_base,
        user_max_tokens,
        user_model,
        user_request_timeout,
        user_temperature,
        version,
    )

    data = await read_request_body(request=request)  # rebind-ok: pre-existing rebinding on a rename-only line
    reject_caller_embedding_selection_params(payload=data, source="the search request body")
    data["vector_store_id"] = vector_store_id
    caller_body: Final = JSON_OBJECT_ADAPTER.validate_python(data)
    registered_store: Final = await get_litellm_managed_vector_store(vector_store_id)
    fallback_plan: Final = (
        await resolve_vector_store_fallback_plan(registered_store, user_api_key_dict)
        if registered_store is not None
        else None
    )
    reject_caller_fallback_selection(caller_body, enabled=fallback_plan is not None)

    # Check for legacy vector store registry (non-managed vector stores)
    data = dict(  # rebind-ok: pre-existing rebinding of the request body
        with_caller_query_params(
            await _update_request_data_with_litellm_managed_vector_store_registry(
                data=data,
                vector_store_id=vector_store_id,
                user_api_key_dict=user_api_key_dict,
                include_search_defaults=fallback_plan is None,
                leaves_managed_ids_to_hook=True,
            ),
            caller_body.get("extra_body"),
        )
    )
    reject_caller_opensearch_store_params(
        caller_body=caller_body,
        request_fields=JSON_OBJECT_ADAPTER.validate_python(data),
        source="the search request body",
    )

    # The managed_vector_stores pre-call hook will handle:
    # 1. Decoding managed vector store IDs
    # 2. Extracting model and provider resource ID
    # 3. Setting up proper routing
    # 4. Authentication checks

    processor: Final = ProxyBaseLLMRequestProcessing(data=data)
    try:
        with vector_store_fallback_context(fallback_plan):
            search_response: Final = await processor.base_process_llm_request(
                request=request,
                fastapi_response=fastapi_response,
                user_api_key_dict=user_api_key_dict,
                route_type="avector_store_search",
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
        search_page: Final = as_str_mapping(search_response)
        if search_page is None:
            return search_response
        return await with_managed_search_file_ids(
            search_page, proxy_logging_obj.get_proxy_hook("managed_files"), user_api_key_dict
        )
    except Exception as e:
        raise await processor.handle_llm_api_exception(
            e=e,
            user_api_key_dict=user_api_key_dict,
            proxy_logging_obj=proxy_logging_obj,
            version=version,
        )


@router.post("/v1/vector_stores", dependencies=[Depends(user_api_key_auth)])
@router.post("/vector_stores", dependencies=[Depends(user_api_key_auth)])
async def vector_store_create(
    request: Request,
    fastapi_response: Response,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Create a vector store.

    API Reference:
    https://platform.openai.com/docs/api-reference/vector-stores/create

    Supports target_model_names parameter for creating vector stores across multiple models:
    ```json
    {
        "name": "my-vector-store",
        "target_model_names": "gpt-4,gemini-2.0"
    }
    ```
    """
    from litellm.proxy.proxy_server import (
        general_settings,
        llm_router,
        proxy_config,
        proxy_logging_obj,
        read_request_body,
        select_data_generator,
        user_api_base,
        user_max_tokens,
        user_model,
        user_request_timeout,
        user_temperature,
        version,
    )

    data: Final = cast(  # cast-ok: a JSON request body has string keys
        "dict[str, object]", await read_request_body(request=request)
    )
    data[VECTOR_STORE_CALLER_METADATA_KWARG] = callers_metadata_snapshot(
        await read_raw_json_body(request), VectorStoreWriteBody.model_validate(data)
    )

    # Check for target_model_names parameter
    target_model_names: Final = _DECODED_JSON.validate_python(data.pop("target_model_names", None))

    if target_model_names:
        # Use managed vector stores for multi-model support
        target_model_names_list: Final = (
            [m.strip() for m in target_model_names.split(",")]
            if isinstance(target_model_names, str)
            else as_object_list(target_model_names)
        )
        if target_model_names_list is None:
            raise HTTPException(
                status_code=400,
                detail="target_model_names must be a comma-separated string or list of model names",
            )

        # Get managed vector stores hook
        managed_vector_stores: Final = proxy_logging_obj.get_proxy_hook("managed_vector_stores")
        if managed_vector_stores is None:
            raise HTTPException(
                status_code=500,
                detail="Managed vector stores not configured. Please ensure the proxy is initialized with database support.",
            )

        if llm_router is None:
            raise HTTPException(
                status_code=500,
                detail="LLM Router not initialized. Ensure models are added to proxy.",
            )

        drop_client_set_user_api_key_fields(data)
        drop_client_set_user_api_key_metadata_fields(data)
        # Create vector store across multiple models
        response: Final = await require_attributes(
            managed_vector_stores, _CreatesManagedVectorStores, "acreate_vector_store"
        ).acreate_vector_store(
            create_request=decoded_json_object(_DECODED_JSON.validate_python(data)),
            llm_router=llm_router,
            target_model_names_list=target_model_names_list,
            litellm_parent_otel_span=user_api_key_dict.parent_otel_span,
            user_api_key_dict=user_api_key_dict,
        )

        return response

    processor: Final = ProxyBaseLLMRequestProcessing(
        data=dict(await _with_model_less_caller_credentials(data, user_api_key_dict))
    )
    try:
        return await processor.base_process_llm_request(
            request=request,
            fastapi_response=fastapi_response,
            user_api_key_dict=user_api_key_dict,
            route_type="avector_store_create",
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


@router.get("/v1/vector_stores/{vector_store_id}", dependencies=[Depends(user_api_key_auth)])
@router.get("/vector_stores/{vector_store_id}", dependencies=[Depends(user_api_key_auth)])
async def vector_store_retrieve(
    request: Request,
    vector_store_id: str,
    fastapi_response: Response,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Retrieve a vector store.

    API Reference:
    https://platform.openai.com/docs/api-reference/vector-stores/retrieve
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

    data = {"vector_store_id": vector_store_id}

    data = await _update_request_data_with_litellm_managed_vector_store_registry(
        data=data, vector_store_id=vector_store_id, user_api_key_dict=user_api_key_dict
    )

    processor: Final = ProxyBaseLLMRequestProcessing(data=data)
    try:
        return await processor.base_process_llm_request(
            request=request,
            fastapi_response=fastapi_response,
            user_api_key_dict=user_api_key_dict,
            route_type="avector_store_retrieve",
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


@router.get("/v1/vector_stores", dependencies=[Depends(user_api_key_auth)])
@router.get("/vector_stores", dependencies=[Depends(user_api_key_auth)])
async def vector_store_list(
    request: Request,
    fastapi_response: Response,
    after: str | None = None,
    before: str | None = None,
    limit: int | None = 20,
    order: str | None = "desc",
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    List vector stores.

    API Reference:
    https://platform.openai.com/docs/api-reference/vector-stores/list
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

    data: Final[dict[str, object]] = {}
    if after is not None:
        data["after"] = after
    if before is not None:
        data["before"] = before
    if limit is not None:
        data["limit"] = limit
    if order is not None:
        data["order"] = order

    processor: Final = ProxyBaseLLMRequestProcessing(
        data=dict(await _with_model_less_caller_credentials(data, user_api_key_dict))
    )
    try:
        return await processor.base_process_llm_request(
            request=request,
            fastapi_response=fastapi_response,
            user_api_key_dict=user_api_key_dict,
            route_type="avector_store_list",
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


@router.post("/v1/vector_stores/{vector_store_id}", dependencies=[Depends(user_api_key_auth)])
@router.post("/vector_stores/{vector_store_id}", dependencies=[Depends(user_api_key_auth)])
async def vector_store_update(
    request: Request,
    vector_store_id: str,
    fastapi_response: Response,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Update a vector store.

    API Reference:
    https://platform.openai.com/docs/api-reference/vector-stores/modify
    """
    from litellm.proxy.proxy_server import (
        general_settings,
        llm_router,
        proxy_config,
        proxy_logging_obj,
        read_request_body,
        select_data_generator,
        user_api_base,
        user_max_tokens,
        user_model,
        user_request_timeout,
        user_temperature,
        version,
    )

    data = await read_request_body(request=request)  # rebind-ok: pre-existing rebinding on a rename-only line
    data["vector_store_id"] = vector_store_id
    data[VECTOR_STORE_CALLER_METADATA_KWARG] = callers_metadata_snapshot(
        await read_raw_json_body(request), VectorStoreWriteBody.model_validate(data)
    )

    data = await _update_request_data_with_litellm_managed_vector_store_registry(
        data=data, vector_store_id=vector_store_id, user_api_key_dict=user_api_key_dict
    )

    processor: Final = ProxyBaseLLMRequestProcessing(data=data)
    try:
        return await processor.base_process_llm_request(
            request=request,
            fastapi_response=fastapi_response,
            user_api_key_dict=user_api_key_dict,
            route_type="avector_store_update",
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


@router.delete("/v1/vector_stores/{vector_store_id}", dependencies=[Depends(user_api_key_auth)])
@router.delete("/vector_stores/{vector_store_id}", dependencies=[Depends(user_api_key_auth)])
async def vector_store_delete(
    request: Request,
    vector_store_id: str,
    fastapi_response: Response,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Delete a vector store.

    API Reference:
    https://platform.openai.com/docs/api-reference/vector-stores/delete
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

    data = {"vector_store_id": vector_store_id}

    data = await _update_request_data_with_litellm_managed_vector_store_registry(
        data=data, vector_store_id=vector_store_id, user_api_key_dict=user_api_key_dict
    )

    processor: Final = ProxyBaseLLMRequestProcessing(data=data)
    try:
        return await processor.base_process_llm_request(
            request=request,
            fastapi_response=fastapi_response,
            user_api_key_dict=user_api_key_dict,
            route_type="avector_store_delete",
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


@router.post(
    "/v1/indexes",
    dependencies=[Depends(user_api_key_auth)],
)
async def index_create(
    request: Request,
    index_create_request: IndexCreateRequest,
    fastapi_response: Response,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),
):
    """
    Create an index. Just writes the index to the database.

    ```bash
    curl -L -X POST 'http://0.0.0.0:4000/v1/indexes' \
        -H 'Content-Type: application/json' \
        -H "Authorization: Bearer $LITELLM_MASTER_KEY" \
        -d '{
            "index_name": "dall-e-3",
            "litellm_params": {
                "vector_store_index": "real-index-name",
                "vector_store_name": "azure-ai-search"
            }
        }'
    ```
    """
    from litellm.proxy.proxy_server import prisma_client

    assert_proxy_admin_for_vector_store_index_management(
        user_api_key_dict,
        operation="create",
    )

    if prisma_client is None:
        raise HTTPException(
            status_code=500,
            detail=CommonProxyErrors.db_not_connected_error.value,
        )
    ## 1. check if index already exists
    existing_index: Final = await ManagedVectorStoreIndexRepository(prisma_client).table.find_unique(
        where={"index_name": index_create_request.index_name}
    )

    ## 2. set created_by and updated_by

    if existing_index is not None:
        raise HTTPException(
            status_code=400,
            detail=f"Index {index_create_request.index_name} already exists",
        )

    ## 2. create index
    index_data: Final = index_create_request.model_dump(exclude_none=True)
    index_data["created_by"] = user_api_key_dict.user_id
    index_data["updated_by"] = user_api_key_dict.user_id
    new_index = await ManagedVectorStoreIndexRepository(prisma_client).table.create(
        data=cast(  # cast-ok: jsonify_object deep-copies a model_dump, so keys are str and values plain objects
            "dict[str, object]", jsonify_object(index_data)
        )
    )
    register_created_vector_store_index(new_index)

    return new_index.model_dump()


@router.get(
    "/v1/indexes",
    dependencies=[Depends(user_api_key_auth)],
    response_model=IndexListResponse,
)
async def index_list(
    user_api_key_dict: Annotated[UserAPIKeyAuth, Depends(user_api_key_auth)],
) -> IndexListResponse:
    """
    List all vector store indexes. Proxy admin only.

    ```bash
    curl -L -X GET 'http://0.0.0.0:4000/v1/indexes' \
        -H "Authorization: Bearer $LITELLM_MASTER_KEY"
    ```
    """
    from litellm.proxy.proxy_server import prisma_client

    assert_proxy_admin_for_vector_store_index_management(
        user_api_key_dict,
        operation="list",
    )

    if prisma_client is None:
        raise HTTPException(
            status_code=500,
            detail=CommonProxyErrors.db_not_connected_error.value,
        )

    indexes: Final = await VectorStoreIndexRegistry.get_vector_store_indexes_from_db(prisma_client)
    return IndexListResponse(data=indexes)
