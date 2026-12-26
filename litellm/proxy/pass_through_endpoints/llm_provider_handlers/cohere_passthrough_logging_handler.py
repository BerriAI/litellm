from collections.abc import Sequence
from typing import Final

import httpx

import litellm
from litellm._logging import verbose_proxy_logger
from litellm.litellm_core_utils.core_helpers import as_object_list
from litellm.llms.cohere.chat.v2_stream_reply import cohere_v2_reply_from_stream
from litellm.llms.cohere.chat.v2_transformation import CohereV2ChatConfig
from litellm.llms.cohere.embed.transformation import CohereEmbeddingConfig, CohereEmbeddingRowShape
from litellm.proxy.pass_through_endpoints.provider_bills import Bill, Reply
from litellm.types.utils import ModelResponse


def _model(reply: Reply) -> str:
    return str(reply.request_body.get("model") or reply.body.get("model") or "")


def _chat_cost(response: ModelResponse, model: str) -> float | None:
    try:
        return litellm.completion_cost(completion_response=response, model=model)
    except Exception as e:  # noqa: BLE001  # a model without a price still logs its tokens
        verbose_proxy_logger.warning("No price for the Cohere pass-through model %s: %s", model, e)
        return None


def cohere_chat_bill(reply: Reply) -> Bill | None:
    body: Final = reply.body or cohere_v2_reply_from_stream(reply.lines)
    if not body:
        return None
    model: Final = _model(reply)
    response: Final = CohereV2ChatConfig().transform_response(
        raw_response=httpx.Response(200, json=body),
        model_response=ModelResponse(id=reply.logging_obj.litellm_call_id),
        model=model,
        messages=[],
        logging_obj=reply.logging_obj,
        optional_params={},
        request_data={},
        encoding=litellm.encoding,
        litellm_params={},
    )
    return Bill(response=response, model=model, cost=_chat_cost(response, model))


def _embed_input(reply: Reply) -> Sequence[str]:
    sent: Final = reply.request_body.get("texts") or reply.request_body.get("input")
    return tuple(str(text) for text in as_object_list(sent) or ())


def cohere_embed_bill(reply: Reply) -> Bill | None:
    if not reply.body:
        return None
    model: Final = _model(reply)
    response: Final = CohereEmbeddingConfig().transform_native_embed_response(
        response=httpx.Response(200, json=reply.body),
        api_key="",
        logging_obj=reply.logging_obj,
        data=reply.request_body,
        model=model,
        encoding=litellm.encoding,
        input=_embed_input(reply),
        row_shape=CohereEmbeddingRowShape.TYPED,
    )
    cost: Final = litellm.completion_cost(
        completion_response=response, model=model, custom_llm_provider="cohere", call_type="aembedding"
    )
    return Bill(response=response, model=model, cost=cost)
