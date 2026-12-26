"""What a declared provider's reply cost: its entry's reader says so, and every logging path records it the same way."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Final
from urllib.parse import urlparse

from litellm._logging import verbose_proxy_logger
from litellm.litellm_core_utils.hidden_params import set_hidden_param
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.litellm_core_utils.litellm_logging import get_standard_logging_object_payload
from litellm.proxy._types import PassThroughEndpointLoggingTypedDict
from litellm.types.utils import EmbeddingResponse, ImageResponse, LlmProviders, ModelResponse


@dataclass(frozen=True, slots=True)
class Reply:
    url: str
    request_body: Mapping[str, object]
    body: Mapping[str, object]
    """Empty when the reply is not one JSON object."""
    lines: Sequence[str]
    """What a streamed reply sent, line by line."""
    headers: Mapping[str, str]
    logging_obj: LiteLLMLoggingObj


@dataclass(frozen=True, slots=True)
class Bill:
    response: ModelResponse | EmbeddingResponse | ImageResponse
    """The reply in LiteLLM's shape, which carries its usage."""
    model: str
    cost: float | None


@dataclass(frozen=True, slots=True)
class Reads:
    bill: Callable[[Reply], Bill | None]
    """None when the reply says nothing about its price."""
    on: tuple[str, ...] = ("",)
    """How the paths it reads end."""

    def reads(self, url: str) -> bool:
        return urlparse(url).path.rstrip("/").endswith(self.on)


def record_bill(
    provider: LlmProviders,
    reads: Reads,
    reply: Reply,
    kwargs: Mapping[str, object],
    start_time: datetime,
    end_time: datetime,
) -> PassThroughEndpointLoggingTypedDict:
    try:
        bill: Final = reads.bill(reply)
    except Exception as e:  # noqa: BLE001  # a reply that cannot be priced must still be logged
        verbose_proxy_logger.warning(
            "Could not price the %s pass-through reply, logging it without a cost: %s", provider.value, e
        )
        return {"result": None, "kwargs": dict(kwargs)}
    if bill is None:
        return {"result": None, "kwargs": dict(kwargs)}
    call: Final = {"model": bill.model, "custom_llm_provider": provider.value, "response_cost": bill.cost}
    set_hidden_param(bill.response, "response_cost", bill.cost)
    reply.logging_obj.model = bill.model  # rebind-ok: the spend logger reads the model off the shared logging object
    reply.logging_obj.model_call_details.update(call)
    recorded: Final = {**kwargs, **call}
    if isinstance(bill.response, ImageResponse):
        return {"result": bill.response, "kwargs": recorded}
    payload: Final = get_standard_logging_object_payload(
        kwargs=recorded,
        init_response_obj=bill.response,
        start_time=start_time,
        end_time=end_time,
        logging_obj=reply.logging_obj,
        status="success",
    )
    return {"result": bill.response, "kwargs": {**recorded, "standard_logging_object": payload}}
