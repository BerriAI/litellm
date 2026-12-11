"""Cancel a queued video task or delete a finished one."""

from collections.abc import Mapping
from typing import Final

import litellm
from litellm.constants import request_timeout as DEFAULT_REQUEST_TIMEOUT
from litellm.litellm_core_utils.call_kwargs import http_client_of, logging_obj_of, optional_str
from litellm.llms.base_llm.videos.transformation import BaseVideoConfig
from litellm.main import base_llm_http_handler
from litellm.types.router import GenericLiteLLMParams
from litellm.types.utils import CallTypes
from litellm.types.videos.main import VideoObject
from litellm.types.videos.utils import decode_video_id_with_provider
from litellm.utils import (
    ProviderConfigManager,
    client,  # pyright: ignore[reportUnknownVariableType]  # untyped decorator
)


@client
async def avideo_delete(
    video_id: str,
    timeout: float = 600,
    custom_llm_provider: str | None = None,
    extra_headers: dict[str, object] | None = None,
    **kwargs: object,
) -> VideoObject:
    """
    Asynchronously cancel a queued video generation task or delete a finished task.

    Parameters:
    - `video_id` (str): The identifier of the video task to cancel or delete
    - `timeout` (float): Request timeout in seconds
    - `custom_llm_provider` (Optional[str]): The LLM provider to use. Decoded from the id when omitted
    - `extra_headers` (Optional[Dict[str, Any]]): Additional headers
    - `kwargs` (dict): Additional keyword arguments

    Returns:
    - `response` (VideoObject): The task the provider cancelled or deleted
    """
    local_vars: Final = locals()
    try:
        litellm_logging_obj: Final = kwargs.get("litellm_logging_obj")
        litellm_call_id: Final = kwargs.get("litellm_call_id", None)

        if custom_llm_provider is None:
            decoded: Final = decode_video_id_with_provider(video_id)
            custom_llm_provider = decoded.get("custom_llm_provider") or "openai"

        litellm_params: Final = GenericLiteLLMParams(**kwargs)

        video_delete_provider_config: Final[BaseVideoConfig | None] = ProviderConfigManager.get_provider_video_config(
            model=None,
            provider=custom_llm_provider,
        )
        if video_delete_provider_config is None:
            raise litellm.BadRequestError(
                message=f"video delete is not supported for {custom_llm_provider}",
                model="",
                llm_provider=custom_llm_provider,
            )

        delete_request_params: Final[Mapping[str, object]] = {"video_id": video_id}

        logging_obj_of(litellm_logging_obj).update_from_kwargs(
            kwargs=kwargs,
            model="",
            user=optional_str(kwargs.get("user")),
            optional_params=dict(delete_request_params),
            litellm_params={
                "litellm_call_id": litellm_call_id,
                **delete_request_params,
            },
            custom_llm_provider=custom_llm_provider,
        )

        logging_obj_of(litellm_logging_obj).call_type = CallTypes.video_delete.value

        return await base_llm_http_handler.async_video_delete_handler(
            video_id=video_id,
            video_delete_provider_config=video_delete_provider_config,
            custom_llm_provider=custom_llm_provider,
            litellm_params=litellm_params,
            logging_obj=logging_obj_of(litellm_logging_obj),
            extra_headers=extra_headers,
            timeout=timeout or DEFAULT_REQUEST_TIMEOUT,
            client=http_client_of(kwargs.get("client")),
        )

    except Exception as e:
        raise litellm.exception_type(
            model="",
            custom_llm_provider=custom_llm_provider,
            original_exception=e,
            completion_kwargs=local_vars,
            extra_kwargs=kwargs,
        )
