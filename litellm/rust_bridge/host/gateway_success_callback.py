from collections.abc import Callable, Mapping
from datetime import datetime
from functools import partial
from inspect import getattr_static, iscoroutinefunction
from typing import Final

from pydantic import ConfigDict, TypeAdapter, with_config
from typing_extensions import ReadOnly, TypedDict

from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.litellm_logging import log_custom_success
from litellm.litellm_core_utils.redact_messages import redact_message_input_output_from_logging
from litellm.proxy.types_utils.utils import get_instance_fn
from litellm.types.utils import ModelResponse


@with_config(ConfigDict(extra="allow", strict=True))
class _SuccessPayload(TypedDict, extra_items=object):
    model: ReadOnly[str]
    startTime: ReadOnly[float]
    endTime: ReadOnly[float]
    completionStartTime: ReadOnly[float]
    model_parameters: ReadOnly[Mapping[str, object]]


_PAYLOAD: Final = TypeAdapter(_SuccessPayload)
_OBJECT: Final = TypeAdapter(object)


def load(entry: str, config_file_path: str | None) -> Callable[[str], None]:
    if "." not in entry or not all(part.isidentifier() for part in entry.split(".")):
        raise ValueError("Expected a dotted path to a local Python callback instance")
    logger: Final = _OBJECT.validate_python(get_instance_fn(value=entry, config_file_path=config_file_path))
    if not isinstance(logger, CustomLogger):
        raise ValueError(f"{entry} must resolve to a CustomLogger instance")
    handler: Final = _OBJECT.validate_python(getattr(logger, "log_success_event"))
    if (
        not callable(handler)
        or iscoroutinefunction(handler)
        or getattr_static(logger, "log_success_event") is getattr_static(CustomLogger, "log_success_event")
    ):
        raise ValueError(f"{entry} must implement a synchronous log_success_event")
    for name in (
        "async_log_success_event",
        "logging_hook",
        "async_logging_hook",
        "async_setup_proxy",
        "async_close_proxy",
    ):
        if getattr_static(logger, name) is not getattr_static(CustomLogger, name):
            raise ValueError(f"{entry} implements {name}, which the embedded gateway does not run")
    return partial(_deliver, logger)


def _deliver(logger: CustomLogger, document: str) -> None:
    payload: Final = _PAYLOAD.validate_json(document)
    start: Final = datetime.fromtimestamp(payload["startTime"])
    end: Final = datetime.fromtimestamp(payload["endTime"])
    provider: Final = payload["custom_llm_provider"]
    details: Final = {
        "model": payload["model"].removeprefix(f"{provider}/"),
        "messages": payload["messages"],
        "optional_params": {**payload["model_parameters"], "stream": False},
        "litellm_params": {"custom_llm_provider": provider},
        "custom_llm_provider": provider,
        "call_type": payload["call_type"],
        "stream": False,
        "litellm_call_id": payload["litellm_call_id"],
        "log_event_type": "successful_api_call",
        "start_time": start,
        "end_time": end,
        "completion_start_time": datetime.fromtimestamp(payload["completionStartTime"]),
        "cache_hit": payload["cache_hit"] or None,
        "response_cost": payload["response_cost"],
        "standard_logging_object": payload,
    }
    response: Final = redact_message_input_output_from_logging(
        details, ModelResponse.model_validate(payload["response"])
    )
    log_custom_success(logger, details, response, start, end)
