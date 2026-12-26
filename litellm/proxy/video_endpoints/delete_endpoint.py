"""DELETE /v1/videos/{video_id}: cancel a queued video task or delete a finished one."""

from typing import Final

from fastapi import APIRouter, Depends, Request, Response, status
from pydantic import TypeAdapter

from litellm.proxy._types import ProxyException, UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing
from litellm.proxy.common_utils.meteorjson_response import MeteorJSONResponse
from litellm.proxy.common_utils.openai_endpoint_utils import (
    get_custom_llm_provider_from_request_body,
    get_custom_llm_provider_from_request_headers,
    get_custom_llm_provider_from_request_query,
)
from litellm.proxy.video_endpoints.ownership import verify_video_ownership, video_belongs_to_caller
from litellm.proxy.video_endpoints.utils import (
    authorized_video_model,
    encode_video_id_in_response,
)
from litellm.types.videos.utils import decode_video_id_with_provider

_SETTINGS_ADAPTER: Final = TypeAdapter(dict[str, object])


async def video_delete(
    video_id: str,
    request: Request,
    fastapi_response: Response,
    user_api_key_dict: UserAPIKeyAuth = Depends(user_api_key_auth),  # noqa: B008  # FastAPI dependency
) -> object:
    """
    Cancel a queued video generation task or delete a finished task.

    Follows the OpenAI Videos API spec:
    https://platform.openai.com/docs/api-reference/videos

    Providers that cancel queued work upstream mark the task cancelled. Providers that only
    delete finished tasks remove the task record. A running task cannot be cancelled by
    providers such as Volcengine, and their error status is returned to the caller. A video id
    without an ownership signature is deleted only when its spend log row names the caller's
    key.

    Example:
    ```bash
    curl -X DELETE "http://localhost:4000/v1/videos/video_123" \
        -H "Authorization: Bearer $LITELLM_MASTER_KEY"
    ```
    """
    from litellm.proxy.proxy_server import (
        general_settings,  # pyright: ignore[reportUnknownVariableType]  # untyped proxy global
        llm_router,
        prisma_client,
        proxy_config,
        proxy_logging_obj,
        select_data_generator,
        user_api_base,
        user_max_tokens,
        user_model,  # pyright: ignore[reportUnknownVariableType]  # untyped proxy global
        user_request_timeout,
        user_temperature,
        version,
    )

    data: Final[dict[str, object]] = {"video_id": video_id}  # mutable-ok: request payload for the proxy processor

    decoded: Final = decode_video_id_with_provider(video_id)
    provider_from_id: Final = decoded.get("custom_llm_provider")
    model_id_from_decoded: Final = decoded.get("model_id")

    requested_provider: Final = (
        get_custom_llm_provider_from_request_headers(request=request)
        or get_custom_llm_provider_from_request_query(request=request)
        or await get_custom_llm_provider_from_request_body(request=request)
    )
    if provider_from_id is not None and requested_provider is not None and requested_provider != provider_from_id:
        raise ProxyException(
            message="custom_llm_provider does not match the provider encoded in the video id",
            type="invalid_request_error",
            param="custom_llm_provider",
            code=status.HTTP_400_BAD_REQUEST,
        )
    custom_llm_provider: Final = provider_from_id or requested_provider or "openai"
    if custom_llm_provider:
        data["custom_llm_provider"] = custom_llm_provider

    resolved_model: Final = await authorized_video_model(decoded, llm_router, user_api_key_dict)
    if resolved_model:
        data["model"] = resolved_model

    signed_owned: Final = verify_video_ownership(video_id, user_api_key_dict)
    if signed_owned is False:
        raise ProxyException(
            message="This video belongs to a different key",
            type="invalid_request_error",
            param=None,
            code=status.HTTP_403_FORBIDDEN,
        )
    if signed_owned is None:
        owned: Final = await video_belongs_to_caller(
            video_id=video_id,
            user_api_key_dict=user_api_key_dict,
            prisma_client=prisma_client,
            custom_llm_provider=custom_llm_provider,
        )
        if owned is not True:
            raise ProxyException(
                message="This video has no ownership record for this key",
                type="invalid_request_error",
                param=None,
                code=status.HTTP_403_FORBIDDEN,
            )

    settings: Final = _SETTINGS_ADAPTER.validate_python(general_settings)
    model_name: Final = user_model if isinstance(user_model, str) else None
    processor: Final = ProxyBaseLLMRequestProcessing(data=data, served_model=decoded.get("served_model"))
    try:
        deleted: Final[object] = await processor.base_process_llm_request(
            request=request,
            fastapi_response=fastapi_response,
            user_api_key_dict=user_api_key_dict,
            route_type="avideo_delete",
            proxy_logging_obj=proxy_logging_obj,
            llm_router=llm_router,
            general_settings=settings,
            proxy_config=proxy_config,
            select_data_generator=select_data_generator,
            model=None,
            user_model=model_name,
            user_temperature=user_temperature,
            user_request_timeout=user_request_timeout,
            user_max_tokens=user_max_tokens,
            user_api_base=user_api_base,
            version=version,
        )
    except Exception as e:  # noqa: BLE001  # re-raised by the proxy handler
        raise await processor.handle_llm_api_exception(
            e=e,
            user_api_key_dict=user_api_key_dict,
            proxy_logging_obj=proxy_logging_obj,
            version=version,
        )
    else:
        return encode_video_id_in_response(
            response=deleted,
            fallback_provider=custom_llm_provider,
            fallback_model_id=model_id_from_decoded,
            polled_video=decoded,
            source_video_id=video_id,
        )


def register_video_delete_route(router: APIRouter) -> None:
    for path in ("/v1/videos/{video_id}", "/videos/{video_id}"):
        router.add_api_route(
            path,
            video_delete,
            methods=["DELETE"],
            dependencies=[Depends(user_api_key_auth)],
            response_class=MeteorJSONResponse,
            tags=["videos"],
        )
