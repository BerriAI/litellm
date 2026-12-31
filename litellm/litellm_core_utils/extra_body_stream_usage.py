from collections.abc import Mapping
from typing import Final

from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.litellm_core_utils.get_supported_openai_params import supports_openai_param


def extra_body_for_deployment_stream_usage(
    params: Mapping[str, object], *, bills_stream_usage: bool, model: str, custom_llm_provider: str | None
) -> Mapping[str, object]:
    extra_body: Final = as_str_mapping(params.get("extra_body"))
    if not bills_stream_usage or extra_body is None or "stream_options" not in extra_body:
        return params
    sent: Final = as_str_mapping(extra_body["stream_options"]) or {}
    kept: Final = {key: value for key, value in sent.items() if key != "include_usage"}
    stream_options: Final = (
        {**kept, "include_usage": True}
        if supports_openai_param(model, "stream_options", custom_llm_provider=custom_llm_provider)
        else kept
    )
    without_stream_options: Final = {key: value for key, value in extra_body.items() if key != "stream_options"}
    return {
        **params,
        "extra_body": {**without_stream_options, "stream_options": stream_options}
        if stream_options
        else without_stream_options,
    }
