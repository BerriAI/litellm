"""Amazon Bedrock Runtime - native OpenAI Responses API.

AWS serves the OpenAI models on ``bedrock-runtime`` through an OpenAI-compatible
surface at ``https://bedrock-runtime.{region}.{dns_suffix}/openai/v1/responses``,
alongside Converse. Without this config the ``bedrock`` provider has no Responses
config at all, so ``/v1/responses`` falls back to the Chat Completions bridge and
the request is translated into Converse, which rejects Responses-only parameters
such as ``prompt_cache_key`` with a 400 and never sees reasoning items.

Payloads and SSE follow the OpenAI Responses spec, so this inherits
OpenAIResponsesAPIConfig and overrides only the endpoint URL, authentication, the
Codex history-item normalization the endpoint requires, and the tool filter below.

Tools: bedrock-runtime hosts Web Search on the Responses API, so ``web_search``
is forwarded. Only some source Regions run it and every other Region rejects the
whole request with "The 'web_search' tool is not supported.", so with
``drop_params`` on the tool is dropped there. Other unsupported server-side tool types (such as ``file_search``
and ``image_generation``) are still dropped the same way the Converse bridge
dropped them. The supported set matches what bedrock-runtime accepts.

Parity with the Converse bridge on what it used to accept: ``background`` never
reached Converse (the bridge answered synchronously), while bedrock-runtime rejects
it with "The background parameter is not supported.", so it is dropped here. The
bridge also downloaded ``input_image`` http(s) URLs for Converse, while
bedrock-runtime only accepts ``data:`` and ``s3://`` image URLs, so remote image
URLs are fetched and inlined as data URIs before the request is signed.

Auth: Bearer token (litellm_params.api_key or the standard AWS_BEARER_TOKEN_BEDROCK)
when present; otherwise AWS SigV4 (service "bedrock") over the standard credential
chain, signed via BaseAWSLLM._sign_request once the body is final.

Model IDs: bedrock-runtime serves these models only through a cross-Region
inference profile, so the model is named ``us.openai.gpt-5.6-sol`` or
``global.openai.gpt-5.6-sol``; there is no in-Region form.
"""

import asyncio
import hashlib
import json
import re
import threading
from collections import OrderedDict
from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence
from itertools import accumulate
from types import MappingProxyType
from typing import Final

import httpx

import litellm
from litellm._logging import verbose_logger
from litellm.litellm_core_utils.aws_partition import get_bedrock_host_region
from litellm.litellm_core_utils.core_helpers import as_str_mapping, drops_unsupported_params
from litellm.litellm_core_utils.prompt_templates.image_handling import (
    async_convert_url_to_base64,
    convert_url_to_base64,
)
from litellm.litellm_core_utils.url_utils import join_api_base
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.base_llm.responses.codex_compat import drop_unsupported_tools, normalize_codex_input_items
from litellm.llms.bedrock.base_aws_llm import BaseAWSLLM, run_aws_signing, sign_aws_request
from litellm.llms.bedrock.chat.converse_transformation import AmazonConverseConfig
from litellm.llms.bedrock.common_utils import (
    BEDROCK_CHAT_COMPLETIONS_ROUTE_PREFIX,
    BEDROCK_RUNTIME_OPENAI_CHAT_ROUTE_SUFFIXES,
    BEDROCK_RUNTIME_OPENAI_RESPONSES_ROUTE_SUFFIXES,
    DROP_DISABLED_REASONING_EFFORT_WARNING,
    BedrockError,
    bedrock_model_encrypts_agent_messages,
    bedrock_model_is_openai_daybreak,
    bedrock_model_is_openai_gpt,
    bedrock_openai_gpt_base_model,
    bedrock_price_map_declares,
    bedrock_reasoning_effort_disabled,
    bedrock_supports_openai_responses,
    strip_bedrock_runtime_route_suffix,
)
from litellm.llms.openai.responses.transformation import OpenAIResponsesAPIConfig
from litellm.responses.additional_tools import additional_tools_in_input
from litellm.secret_managers.main import get_secret_str
from litellm.types.llms.bedrock import AwsAuthParams
from litellm.types.llms.openai import ResponseInputParam, ResponsesAPIOptionalRequestParams
from litellm.types.router import GenericLiteLLMParams
from litellm.types.utils import LlmProviders

BEDROCK_RUNTIME_OPENAI_RESPONSES_PATH: Final = "/openai/v1/responses"
BEDROCK_RUNTIME_OPENAI_BASE_SUFFIXES: Final = (
    *BEDROCK_RUNTIME_OPENAI_CHAT_ROUTE_SUFFIXES,
    *BEDROCK_RUNTIME_OPENAI_RESPONSES_ROUTE_SUFFIXES,
    "/openai/v1",
    "/v1",
)
BEDROCK_RUNTIME_SUPPORTED_RESPONSE_TOOL_TYPES: Final = frozenset(
    {"function", "mcp", "custom", "apply_patch", "namespace", "tool_search", "computer", "web_search"}
)
# https://docs.aws.amazon.com/bedrock/latest/userguide/web-search.html#web-search-regions (2026-12-23)
BEDROCK_RUNTIME_WEB_SEARCH_REGIONS: Final = frozenset({"us-east-1", "us-east-2", "us-west-2", "us-gov-west-1"})
BEDROCK_RUNTIME_UNSUPPORTED_RESPONSE_PARAMS: Final = frozenset({"background"})
REMOTE_IMAGE_URL_SCHEMES: Final = ("http://", "https://")
IMAGE_BLOCK_KEYS: Final = ("content", "output")
IMAGE_BLOCK_TYPES: Final = frozenset({"input_image", "computer_screenshot"})
KIMI_K3_TOP_P: Final = 0.95


def _without_chat_completions_route(model: str) -> str:
    return model.removeprefix(BEDROCK_CHAT_COMPLETIONS_ROUTE_PREFIX)


def resolve_bedrock_bearer_token(api_key: str | None) -> str | None:
    return api_key or get_secret_str("AWS_BEARER_TOKEN_BEDROCK")


def _remote_image_url(block: object) -> str | None:
    if not isinstance(block, dict) or block.get("type") not in IMAGE_BLOCK_TYPES:
        return None
    image_url: Final = block.get("image_url")
    if not isinstance(image_url, str) or not image_url.startswith(REMOTE_IMAGE_URL_SCHEMES):
        return None
    return image_url


def _blocks_under(value: object) -> "tuple[object, ...]":
    if isinstance(value, list):
        return tuple(value)
    if isinstance(value, dict):
        return (value,)
    return ()


def _image_blocks(item: object) -> "tuple[object, ...]":
    """The blocks of ``item`` that can carry an image: its content and tool output lists, or a screenshot output dict."""
    if not isinstance(item, dict):
        return ()
    return tuple(block for key in IMAGE_BLOCK_KEYS for block in _blocks_under(item.get(key)))


def collect_remote_image_urls(input: "str | ResponseInputParam") -> "tuple[str, ...]":
    """The distinct http(s) image URLs in message content, tool output lists, and computer screenshots, in first-seen order."""
    if not isinstance(input, list):
        return ()
    return tuple(
        dict.fromkeys(
            url for item in input for block in _image_blocks(item) if (url := _remote_image_url(block)) is not None
        )
    )


def _inline_block(block: object, inlined: "Mapping[str, str]") -> object:
    url: Final = _remote_image_url(block)
    if url is None or not isinstance(block, dict):
        return block
    return {**block, "image_url": inlined[url]}


def _inline_value(value: object, inlined: "Mapping[str, str]") -> object:
    if isinstance(value, list):
        return [_inline_block(block, inlined) for block in value]
    return _inline_block(value, inlined)


def _inline_item(item: object, inlined: "Mapping[str, str]") -> object:
    if not isinstance(item, dict):
        return item
    inlined_fields: Final = {
        key: _inline_value(item[key], inlined) for key in IMAGE_BLOCK_KEYS if isinstance(item.get(key), (list, dict))
    }
    if not inlined_fields:
        return item
    return {**item, **inlined_fields}


def inline_remote_image_urls(
    input: "str | ResponseInputParam", inlined: "Mapping[str, str]"
) -> "str | ResponseInputParam":
    """``input`` with every http(s) image URL replaced by its entry in ``inlined``."""
    if not isinstance(input, list) or not inlined:
        return input
    items: Final = [_inline_item(item, inlined) for item in input]
    return items  # pyright: ignore[reportReturnType]  # items keep the caller's input union


def _without_disabled_reasoning_effort(
    params: Mapping[str, object], model: str, drop_params: bool
) -> dict[str, object]:  # mutable-ok: becomes the map_openai_params return value
    reasoning: Final = params.get("reasoning")
    effort: Final = reasoning.get("effort") if isinstance(reasoning, Mapping) else None
    if not isinstance(reasoning, Mapping) or not isinstance(effort, str):
        return dict(params)
    if not bedrock_reasoning_effort_disabled(model=model, effort=effort):
        return dict(params)
    if not (drop_params or litellm.drop_params):
        raise litellm.UnsupportedParamsError(
            message=(
                f"{model} does not support reasoning.effort={effort}. "
                "To drop unsupported params, set `litellm.drop_params = True`."
            ),
            status_code=400,
        )
    verbose_logger.warning(DROP_DISABLED_REASONING_EFFORT_WARNING, "reasoning.effort", effort, model)
    rest: Final = {key: value for key, value in reasoning.items() if key != "effort"}
    without_reasoning: Final = {key: value for key, value in params.items() if key != "reasoning"}
    return {**without_reasoning, "reasoning": rest} if rest else without_reasoning


def is_kimi_k3(model: str) -> bool:
    return re.search(r"moonshotai\.kimi-k3", model) is not None


def _without_top_p_kimi_k3_rejects(
    params: Mapping[str, object], model: str, drop_params: bool
) -> dict[str, object]:  # mutable-ok: becomes the map_openai_params return value
    top_p: Final = params.get("top_p")
    if top_p is None or top_p == KIMI_K3_TOP_P or not is_kimi_k3(model):
        return dict(params)
    if not (drop_params or litellm.drop_params):
        raise litellm.UnsupportedParamsError(
            message=(
                f"{model} takes top_p only as {KIMI_K3_TOP_P} on the Bedrock Responses API, got top_p={top_p}. "
                "To drop unsupported params, set `litellm.drop_params = True`."
            ),
            status_code=400,
        )
    verbose_logger.warning(
        "Dropping top_p=%r for Bedrock model=%r (drop_params=True) because it takes top_p only as %s.",
        top_p,
        model,
        KIMI_K3_TOP_P,
    )
    return {key: value for key, value in params.items() if key != "top_p"}


def _with_tools_dropped(
    params: Mapping[str, object], kept: Sequence[object], dropped_types: Sequence[str], supported_types: Collection[str]
) -> dict[str, object]:  # mutable-ok: becomes the request params handed to the OpenAI transform
    verbose_logger.warning(
        "Bedrock Runtime Responses API: dropping unsupported tool type(s) %s (supported: %s).",
        list(dropped_types),
        sorted(supported_types),
    )
    without_tools: Final = {key: value for key, value in params.items() if key != "tools"}
    return {**without_tools, "tools": list(kept)} if kept else without_tools


def _tool_choice_without_dropped_tools(tool_choice: object, dropped_types: Sequence[str]) -> object | None:
    choice: Final = _json_object(tool_choice)
    if choice is None:
        return tool_choice
    if choice.get("type") in dropped_types:
        return None
    allowed: Final = _as_object_sequence(choice.get("tools"))
    if choice.get("type") != "allowed_tools" or allowed is None:
        return tool_choice
    kept: Final = [tool for tool in allowed if _web_search_type(tool) not in dropped_types]
    if len(kept) == len(allowed):
        return tool_choice
    return {**choice, "tools": kept} if kept else None


def _without_tool_choice_the_dropped_tools_leave_unusable(
    params: Mapping[str, object], dropped_types: Sequence[str], input: object
) -> dict[str, object]:  # mutable-ok: becomes the request params handed to the OpenAI transform
    tool_choice: Final = _tool_choice_without_dropped_tools(params.get("tool_choice"), dropped_types)
    has_usable_tool: Final = "tools" in params or any(
        _web_search_type(tool) is None for tool in additional_tools_in_input(input)
    )
    without_tool_choice: Final = {key: value for key, value in params.items() if key != "tool_choice"}
    if has_usable_tool and tool_choice is not None:
        return {**without_tool_choice, "tool_choice": tool_choice}
    return without_tool_choice


def _as_object_sequence(value: object) -> Sequence[object] | None:
    return value if isinstance(value, (list, tuple)) else None  # pyright: ignore[reportUnknownVariableType]  # narrowed from object


def _without_unsupported_tools(
    params: Mapping[str, object], supported_types: frozenset[str]
) -> dict[str, object]:  # mutable-ok: becomes the map_openai_params return value
    tools: Final = params.get("tools")
    if not isinstance(tools, (list, tuple)):
        return dict(params)
    kept, dropped_types = drop_unsupported_tools(tools, supported_types)
    if not dropped_types:
        return dict(params)
    return _with_tools_dropped(params, kept, dropped_types, supported_types)


def _json_object(value: object) -> Mapping[str, object] | None:
    return value if isinstance(value, dict) else None  # pyright: ignore[reportUnknownVariableType]  # narrowed from object


def _web_search_type(tool: object) -> str | None:
    tool_object: Final = _json_object(tool)
    tool_type: Final = None if tool_object is None else tool_object.get("type")
    return tool_type if isinstance(tool_type, str) and tool_type.startswith("web_search") else None


def _web_search_types_drop_params_may_drop(params: Mapping[str, object], drop_params: object) -> tuple[str, ...]:
    tools: Final = _as_object_sequence(params.get("tools"))
    if tools is None or not drops_unsupported_params(drop_params):
        return ()
    return tuple(sorted({dropped for tool in tools if (dropped := _web_search_type(tool)) is not None}))


def _without_web_search_the_region_rejects(
    params: Mapping[str, object], region: str | None, dropped_types: Sequence[str], input: object
) -> dict[str, object]:  # mutable-ok: becomes the request params handed to the OpenAI transform
    tools: Final = _as_object_sequence(params.get("tools")) if dropped_types else None
    if tools is None or region is None or region in BEDROCK_RUNTIME_WEB_SEARCH_REGIONS:
        return dict(params)
    return _without_tool_choice_the_dropped_tools_leave_unusable(
        _with_tools_dropped(
            params,
            [tool for tool in tools if _web_search_type(tool) is None],
            dropped_types,
            BEDROCK_RUNTIME_SUPPORTED_RESPONSE_TOOL_TYPES - {"web_search"},
        ),
        dropped_types,
        input,
    )


_TRACKED_REQUESTS: Final = 20_000
_TRACKED_PROMPTS_PER_REQUEST: Final = 8

# For the conversation up to some message, each system prompt it was sent with and whether that prompt had changed.
_seen_requests: Final[OrderedDict[bytes, Mapping[bytes, bool]]] = OrderedDict()  # mutable-ok: lock-guarded
_seen_requests_lock: Final = threading.Lock()


def _digest(value: object) -> bytes:
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str).encode()).digest()


def _system_prompt_changed_since_last_turn(messages: Sequence[Mapping[str, object]]) -> bool:
    """Whether the earlier request this one continues was sent with a different leading system prompt.

    Bedrock Runtime caches ``input`` as a prefix and never caches ``instructions``, so a stable system prompt
    is cached only at the start of ``input``, where one that changes every call stops the history after it
    from being read. The earlier request is the longest one this process has seen whose conversation is the
    start of this one. Chats with different stable prompts can share such a start, so every prompt a start was
    sent with is remembered and only a prompt it never had counts as a change. Many chats open with the same
    first message, so a start with no assistant reply counts only while it has had a single prompt, and a
    second prompt marks it as shared. The same request transformed again gets the same answer.
    """
    leading_system_count: Final = next(
        (index for index, message in enumerate(messages) if message.get("role") != "system"),
        len(messages),
    )
    turns: Final = messages[leading_system_count:]
    if leading_system_count == 0 or not turns:
        return False
    first_reply: Final = next(
        (index for index, turn in enumerate(turns) if turn.get("role") == "assistant"), len(turns)
    )
    system_prompt: Final = _digest(
        [_content_without_cache_marks(message.get("content")) for message in messages[:leading_system_count]]
    )
    prefixes: Final = tuple(
        accumulate(
            (_digest(_turn_without_cache_marks(turn)) for turn in turns),
            lambda so_far, turn: _digest_pair(so_far, turn),
        )
    )
    request: Final = prefixes[-1]
    with _seen_requests_lock:
        seen: Final = _seen_requests.pop(request, None) or {}
        earlier: Final = next(
            (index for index in reversed(range(len(prefixes) - 1)) if prefixes[index] in _seen_requests), None
        )
        changed: Final = seen.get(
            system_prompt,
            earlier is not None and _is_new_to(prefixes[earlier], system_prompt, has_reply=earlier >= first_reply),
        )
        _seen_requests[request] = _with_prompt(seen, system_prompt, changed)
        if len(_seen_requests) > _TRACKED_REQUESTS:
            _seen_requests.popitem(last=False)
    return changed


def _content_without_cache_marks(content: object) -> object:
    """``content`` without ``cache_control``, which callers move between turns and Bedrock Runtime never receives."""
    if (blocks := _as_object_sequence(content)) is None:
        return _without_key(mapping, "cache_control") if (mapping := as_str_mapping(content)) is not None else content
    return [
        block if (fields := as_str_mapping(block)) is None else _without_key(fields, "cache_control")
        for block in blocks
    ]


def _turn_without_cache_marks(turn: Mapping[str, object]) -> Mapping[str, object]:
    """The turn without the marks on it, its content blocks, its tool calls and its thinking blocks."""
    return {key: _content_without_cache_marks(value) for key, value in _without_key(turn, "cache_control").items()}


def _without_key(mapping: Mapping[str, object], dropped: str) -> Mapping[str, object]:
    return {key: value for key, value in mapping.items() if key != dropped}


def _is_new_to(earlier: bytes, prompt: bytes, *, has_reply: bool) -> bool:
    """Whether ``prompt`` counts as a change from the prompts ``earlier`` was sent with. Holds the lock."""
    prompts: Final = _seen_requests[earlier]
    if prompt in prompts:
        return False
    if has_reply:
        return True
    _seen_requests[earlier] = _with_prompt(prompts, prompt, False)
    return len(prompts) == 1


def _with_prompt(prompts: Mapping[bytes, bool], prompt: bytes, changed: bool) -> Mapping[bytes, bool]:
    return dict(tuple({**prompts, prompt: changed}.items())[-_TRACKED_PROMPTS_PER_REQUEST:])


def _digest_pair(left: bytes, right: bytes) -> bytes:
    return hashlib.sha256(left + right).digest()


class BedrockOpenAIResponsesConfig(BaseAWSLLM, OpenAIResponsesAPIConfig):
    """Responses API config for the OpenAI models on the bedrock-runtime endpoint."""

    def __init__(
        self,
        fetch_image: "Callable[[str], str]" = convert_url_to_base64,
        async_fetch_image: "Callable[[str], Awaitable[str]]" = async_convert_url_to_base64,
        encrypted_agent_messages: bool = False,
    ) -> None:
        super().__init__()
        self.fetch_image = fetch_image
        self.async_fetch_image = async_fetch_image
        self.encrypted_agent_messages = encrypted_agent_messages

    @staticmethod
    def supports_model(model: str) -> bool:
        return bedrock_supports_openai_responses(_without_chat_completions_route(model), litellm.model_cost)

    @staticmethod
    def system_prompt_changed_since_last_turn(messages: Sequence[Mapping[str, object]]) -> bool:
        return _system_prompt_changed_since_last_turn(messages)

    @classmethod
    def for_model(cls, model: str | None) -> "BedrockOpenAIResponsesConfig | None":
        """This config when ``model`` is served on the OpenAI Responses surface, else ``None``.

        The capability decision lives here rather than in the shared dispatch so that
        onboarding a model, or changing how the signal is read, stays inside the
        Bedrock adapter. ``None`` leaves the caller's existing behaviour untouched --
        chat-only Bedrock models keep the Chat Completions bridge. The ``chat_completions/``
        opt-in only moves Chat Completions calls off Converse, so a Responses call on such a
        deployment still takes this surface instead of being bridged.
        """
        if not model or not cls.supports_model(model):
            return None
        return cls(encrypted_agent_messages=bedrock_model_encrypts_agent_messages(model))

    @property
    def custom_llm_provider(self) -> LlmProviders:
        return LlmProviders.BEDROCK

    def get_error_class(
        self, error_message: str, status_code: int, headers: dict[str, object] | httpx.Headers
    ) -> BaseLLMException:
        # The OpenAI base builds a blank response, dropping x-amzn-RequestId.
        return BedrockError(status_code=status_code, message=error_message, headers=headers)

    def _region_name(self, params: Mapping[str, object]) -> str:
        return self._get_aws_region_name(optional_params=dict(params), model=None)

    def _source_region(self, litellm_params: GenericLiteLLMParams) -> str:
        params: Final = dict(litellm_params)
        return get_bedrock_host_region(self.get_complete_url(litellm_params.api_base, params)) or self._region_name(
            params
        )

    def get_complete_url(
        self,
        api_base: str | None,
        litellm_params: dict[str, object],  # mutable-ok: signature fixed by the base override contract
    ) -> str:
        region: Final = self._region_name(litellm_params)
        configured_endpoint: Final = litellm_params.get("aws_bedrock_runtime_endpoint")
        host: Final = (
            (configured_endpoint if isinstance(configured_endpoint, str) else None)
            or api_base
            or get_secret_str("AWS_BEDROCK_RUNTIME_ENDPOINT")
            or self._select_default_endpoint_url(endpoint_type="runtime", aws_region_name=region)
        )
        base: Final = strip_bedrock_runtime_route_suffix(host, BEDROCK_RUNTIME_OPENAI_BASE_SUFFIXES)
        return join_api_base(base, BEDROCK_RUNTIME_OPENAI_RESPONSES_PATH)

    def _declares_no_sampling(self, model: str) -> bool:
        return not AmazonConverseConfig.supports_sampling_params(model)

    @staticmethod
    def _model_map_lookup_name(model: str) -> str:
        return _without_chat_completions_route(model)

    def _is_undeclared_daybreak(self, model: str) -> bool:
        return bedrock_model_is_openai_daybreak(model) and not bedrock_price_map_declares(
            model, "supports_sampling_params"
        )

    def _follows_gpt_5_sampling_rule(self, model: str) -> bool:
        return (
            super()._follows_gpt_5_sampling_rule(model)
            or bedrock_model_is_openai_gpt(model)
            or self._is_undeclared_daybreak(model)
        )

    def _allows_effort_none(self, model: str, follows_gpt_5_rule: bool) -> bool:
        return not bedrock_reasoning_effort_disabled(model=model, effort="none") and (
            self._is_undeclared_daybreak(model)
            or super()._allows_effort_none(model, follows_gpt_5_rule)
            or self._openai_base_model_allows_effort_none(model)
        )

    def _openai_base_model_allows_effort_none(self, model: str) -> bool:
        base_model: Final = bedrock_openai_gpt_base_model(model)
        return (
            base_model is not None
            and not bedrock_price_map_declares(model, "supports_none_reasoning_effort")
            and self._supports_reasoning_effort_none(model=base_model)
        )

    def supports_native_file_search(self) -> bool:
        return False

    def supports_encrypted_agent_messages(self) -> bool:
        return self.encrypted_agent_messages

    def validate_environment(
        self,
        headers: dict[str, object],  # mutable-ok: signature fixed by the BaseResponsesAPIConfig override contract
        model: str,
        litellm_params: GenericLiteLLMParams | None,
    ) -> dict[str, object]:  # mutable-ok: signature fixed by the BaseResponsesAPIConfig override contract
        api_key: Final = litellm_params.api_key if litellm_params is not None else None
        bearer: Final = resolve_bedrock_bearer_token(api_key)
        if not bearer:
            return headers
        return {**headers, "Authorization": f"Bearer {bearer}"}

    def sign_request(
        self,
        headers: dict[str, object],  # mutable-ok: signature fixed by the BaseResponsesAPIConfig override contract
        optional_params: dict,  # mutable-ok: same
        request_data: dict,  # mutable-ok: same
        api_base: str,
        api_key: str | None = None,
        model: str | None = None,
        stream: bool | None = None,
        fake_stream: bool | None = None,
    ) -> "tuple[dict[str, object], bytes | None]":  # mutable-ok: signature fixed by the override contract
        if resolve_bedrock_bearer_token(api_key):
            # Bedrock API keys are Bearer credentials; SigV4 on top would be wrong.
            return headers, None
        return self._sign_request(
            service_name="bedrock",
            headers=headers,
            optional_params=optional_params,
            request_data=request_data,
            api_base=api_base,
            model=model,
            stream=stream,
            fake_stream=fake_stream,
        )

    def sign_stored_response_request(
        self,
        method: str,
        url: str,
        headers: dict[str, object],  # mutable-ok: signature fixed by the BaseResponsesAPIConfig override contract
        litellm_params: GenericLiteLLMParams,
        body: bytes = b"",
    ) -> dict[str, object]:  # mutable-ok: signature fixed by the BaseResponsesAPIConfig override contract
        if resolve_bedrock_bearer_token(litellm_params.api_key):
            return headers
        aws_params: Final = dict(litellm_params)
        aws_region_name: Final = self._region_name(aws_params)
        signed: Final = sign_aws_request(
            method,
            lambda: self.resolve_credentials(AwsAuthParams.model_validate(aws_params), aws_region_name, aws_params),
            "bedrock",
            get_bedrock_host_region(url) or aws_region_name,
            url,
            body,
            {name: str(value) for name, value in self._filter_headers_for_aws_signature(headers).items()},
        )
        return {**headers, **signed.headers}

    def map_openai_params(
        self,
        response_api_optional_params: ResponsesAPIOptionalRequestParams,
        model: str,
        drop_params: bool,
    ) -> dict[str, object]:  # mutable-ok: signature fixed by the override contract
        mapped: Final = super().map_openai_params(
            response_api_optional_params=response_api_optional_params, model=model, drop_params=drop_params
        )
        unsupported: Final = tuple(sorted(BEDROCK_RUNTIME_UNSUPPORTED_RESPONSE_PARAMS & mapped.keys()))
        if unsupported:
            verbose_logger.warning(
                "Bedrock Runtime Responses API: dropping unsupported parameter(s) %s that the endpoint rejects.",
                unsupported,
            )
        supported: Final[dict[str, object]] = {key: value for key, value in mapped.items() if key not in unsupported}
        params: Final = _without_top_p_kimi_k3_rejects(
            _without_disabled_reasoning_effort(supported, model, drop_params), model, drop_params
        )
        return _without_unsupported_tools(params, BEDROCK_RUNTIME_SUPPORTED_RESPONSE_TOOL_TYPES)

    def transform_responses_api_request(
        self,
        model: str,
        input: "str | ResponseInputParam",
        response_api_optional_request_params: dict[str, object],  # mutable-ok: signature fixed by the override contract
        litellm_params: GenericLiteLLMParams,
        headers: dict,  # mutable-ok: same
    ) -> dict[str, object]:  # mutable-ok: same
        inlined: Final = MappingProxyType({url: self.fetch_image(url) for url in collect_remote_image_urls(input)})
        droppable_web_search: Final = _web_search_types_drop_params_may_drop(
            response_api_optional_request_params, litellm_params.drop_params
        )
        return self._transform_inlined_request(
            model=model,
            input=inline_remote_image_urls(input, inlined),
            response_api_optional_request_params=response_api_optional_request_params,
            litellm_params=litellm_params,
            headers=headers,
            source_region=self._source_region(litellm_params) if droppable_web_search else None,
            droppable_web_search=droppable_web_search,
        )

    async def async_transform_responses_api_request(
        self,
        model: str,
        input: "str | ResponseInputParam",
        response_api_optional_request_params: dict[str, object],  # mutable-ok: signature fixed by the override contract
        litellm_params: GenericLiteLLMParams,
        headers: dict[str, object],  # mutable-ok: same
    ) -> dict[str, object]:  # mutable-ok: same
        remote_urls: Final = collect_remote_image_urls(input)
        data_uris: Final = await asyncio.gather(*(self.async_fetch_image(url) for url in remote_urls))
        droppable_web_search: Final = _web_search_types_drop_params_may_drop(
            response_api_optional_request_params, litellm_params.drop_params
        )
        return self._transform_inlined_request(
            model=model,
            input=inline_remote_image_urls(input, MappingProxyType(dict(zip(remote_urls, data_uris, strict=True)))),
            response_api_optional_request_params=response_api_optional_request_params,
            litellm_params=litellm_params,
            headers=headers,
            source_region=await run_aws_signing(self._source_region, litellm_params) if droppable_web_search else None,
            droppable_web_search=droppable_web_search,
        )

    def _transform_inlined_request(
        self,
        model: str,
        input: "str | ResponseInputParam",
        response_api_optional_request_params: dict[str, object],  # mutable-ok: signature fixed by the override contract
        litellm_params: GenericLiteLLMParams,
        headers: dict,  # mutable-ok: same
        source_region: str | None,
        droppable_web_search: Sequence[str],
    ) -> dict[str, object]:  # mutable-ok: same
        normalized_input, rewritten_types = normalize_codex_input_items(
            input, keep_encrypted_agent_messages=self.supports_encrypted_agent_messages()
        )
        if rewritten_types:
            verbose_logger.warning(
                "Bedrock Runtime Responses API: rewrote Codex input item type(s) %s that the endpoint rejects.",
                rewritten_types,
            )
        return super().transform_responses_api_request(
            model=_without_chat_completions_route(model),
            input=normalized_input,
            response_api_optional_request_params=_without_web_search_the_region_rejects(
                response_api_optional_request_params, source_region, droppable_web_search, normalized_input
            ),
            litellm_params=litellm_params,
            headers=headers,
        )
