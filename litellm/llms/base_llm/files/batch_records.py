from collections.abc import Iterable, Mapping
from functools import cache
from types import MappingProxyType
from typing import Final, cast, get_type_hints

from litellm.litellm_core_utils.core_helpers import drops_unsupported_params
from litellm.types.llms.openai import ResponseInputParam, ResponsesAPIOptionalRequestParams


def _frozen_mapping(items: Iterable[tuple[str, object]]) -> Mapping[str, object]:
    return MappingProxyType(dict(items))


def row_or_deployment_drop_params(openai_request_body: Mapping[str, object], deployment_drop_params: object) -> bool:
    row_drop_params: Final = openai_request_body.get("drop_params")
    return drops_unsupported_params(deployment_drop_params if row_drop_params is None else row_drop_params)


_BRIDGE_ARGUMENTS: Final = frozenset(
    {
        "model",
        "input",
        "responses_api_request",
        "custom_llm_provider",
        "stream",
        "extra_headers",
        "drop_params",
        "caller_input",
        "names_non_string_fields",
        "metadata",
        "base_model",
    }
)


@cache
def responses_request_keys() -> frozenset[str]:
    return frozenset(get_type_hints(ResponsesAPIOptionalRequestParams))


def responses_batch_body_to_chat_body(
    openai_request_body: Mapping[str, object],
    custom_llm_provider: str | None = None,
    drop_params: bool | None = None,
    *,
    caller_input: str | ResponseInputParam | None = None,
    base_model: str | None = None,
    deployment_params: Mapping[str, object] = MappingProxyType({}),
) -> dict[str, object]:  # mutable-ok: provider transforms take the bridged chat body as a plain dict
    """
    Rewrite the body of an OpenAI `/v1/responses` batch record as a Chat Completions body.

    Batch providers translate chat bodies into their own request shape, so a Responses
    record goes through the same Responses-to-Chat bridge the real-time path uses for
    providers without a native Responses API: `input`, `instructions`, `max_output_tokens`
    and the tool params translate identically in batch and real time. Like real time, the
    record's fields are forwarded as sent instead of validated against the SDK TypedDicts,
    whose required keys (a function tool's `strict`, an image part's `detail`) clients omit.
    """
    from litellm.responses.litellm_completion_transformation.missing_role import missing_message_role
    from litellm.responses.litellm_completion_transformation.transformation import (
        LiteLLMCompletionResponsesConfig,
    )

    responses_input: Final = openai_request_body.get("input")
    if responses_input is None:
        raise ValueError(
            "Batch record for /v1/responses is missing required `input` field: "
            f"model={openai_request_body.get('model', '')}"
        )
    model: Final = openai_request_body.get("model")
    model_name: Final = model if isinstance(model, str) else ""
    chat_input: Final = cast(str | ResponseInputParam, responses_input)  # cast-ok: forwarded as sent
    missing_role: Final = missing_message_role(chat_input, model_name, custom_llm_provider)
    if missing_role is not None:
        raise missing_role
    row_drop_params: Final = openai_request_body.get("drop_params")
    effective_drop_params: Final = row_drop_params if drop_params is None else drop_params
    responses_request: Final = cast(  # cast-ok: client-supplied fields forwarded verbatim, as real time does
        ResponsesAPIOptionalRequestParams,
        _frozen_mapping((key, value) for key, value in openai_request_body.items() if key in responses_request_keys()),
    )
    chat_body: Final = cast(  # cast-ok: the transformer declares a bare dict return
        dict[str, object],
        LiteLLMCompletionResponsesConfig.transform_responses_api_request_to_chat_completion_request(  # pyright: ignore[reportUnknownMemberType]  # transformer declares a bare dict return
            model=model_name,
            input=chat_input,
            responses_api_request=responses_request,
            custom_llm_provider=custom_llm_provider,
            stream=None,
            extra_headers=None,
            drop_params=effective_drop_params,
            caller_input=caller_input,
            names_non_string_fields=False,
            metadata=openai_request_body.get("metadata"),
            base_model=base_model,
            **{key: value for key, value in deployment_params.items() if key not in _BRIDGE_ARGUMENTS},
        ),
    )
    return chat_body if row_drop_params is None else {**chat_body, "drop_params": row_drop_params}
