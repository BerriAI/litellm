from collections.abc import Mapping, Sequence
from types import MappingProxyType
from typing import Final
from urllib.parse import urlparse

import httpx2 as httpx

import litellm
from litellm._logging import verbose_proxy_logger
from litellm.cost.image.providers.fal_ai import (
    fal_ai_passthrough_cost,
    fal_ai_passthrough_result_cost,
    fal_ai_queue_base,
)
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.proxy._types import PassThroughEndpointLoggingTypedDict
from litellm.types.utils import ImageObject, ImageResponse

FAL_AI_PROVIDER: Final[str] = litellm.LlmProviders.FAL_AI.value


def _url_parts(value: object) -> tuple[Mapping[str, object], ...]:
    if isinstance(value, Mapping):
        return (value,) if isinstance(value.get("url"), str) else ()
    if isinstance(value, Sequence) and not isinstance(value, str):
        return tuple(item for item in value if isinstance(item, Mapping) and isinstance(item.get("url"), str))
    return ()


def _upstream_path(url_route: str) -> str:
    base_path: Final = httpx.URL(fal_ai_queue_base()).path.strip("/")
    raw_path: Final = urlparse(url_route).path.strip("/")
    return raw_path.removeprefix(f"{base_path}/") if base_path else raw_path


def _is_result_path(upstream_path: str) -> bool:
    request_path: Final = upstream_path.partition("/requests/")[2]
    return bool(request_path) and "/" not in request_path


class FalAIPassthroughLoggingHandler:
    @staticmethod
    def is_fal_ai_route(url_route: str, custom_llm_provider: str | None) -> bool:
        return custom_llm_provider == FAL_AI_PROVIDER

    def fal_ai_passthrough_handler(
        self,
        response_body: Mapping[str, object],
        request_body: Mapping[str, object],
        logging_obj: LiteLLMLoggingObj,
        url_route: str,
        kwargs: Mapping[str, object],
        response_headers: Mapping[str, str] = MappingProxyType({}),
        settles_job: bool = False,
    ) -> PassThroughEndpointLoggingTypedDict:
        upstream_path: Final = _upstream_path(url_route)
        app: Final = upstream_path.partition("/requests/")[0]
        submitted_model: Final = request_body.get("model")
        model: Final = submitted_model if settles_job and isinstance(submitted_model, str) else app
        is_submit: Final = "/requests/" not in upstream_path
        is_result: Final = settles_job and _is_result_path(upstream_path)
        response: Final = ImageResponse(
            data=tuple(
                ImageObject(url=url)
                for value in response_body.values()
                for part in _url_parts(value)
                if isinstance((url := part.get("url")), str)
            )
        )
        response_cost: Final = (
            fal_ai_passthrough_cost(model, request_body)
            if is_submit
            else fal_ai_passthrough_result_cost(app, response_headers)
            if is_result
            else None
        )
        response._hidden_params["response_cost"] = response_cost  # pyright: ignore[reportPrivateUsage]  # the logger reads a precomputed cost off the response's hidden params
        logging_obj.model = model  # rebind-ok: the spend logger reads model and cost off the shared logging object
        logging_obj.model_call_details["model"] = model  # rebind-ok: same shared logging object
        logging_obj.model_call_details["custom_llm_provider"] = FAL_AI_PROVIDER  # rebind-ok: same shared logging object
        logging_obj.model_call_details["response_cost"] = response_cost  # rebind-ok: same shared logging object
        verbose_proxy_logger.debug(
            "Fal AI passthrough cost tracking: model %s, cost %s",
            model,
            response_cost,
        )
        logging_result: Final[PassThroughEndpointLoggingTypedDict] = {
            "result": response,
            "kwargs": {
                **kwargs,
                "model": model,
                "custom_llm_provider": FAL_AI_PROVIDER,
                "response_cost": response_cost,
            },
        }
        return logging_result
