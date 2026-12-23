"""
Native OpenAI Chat Completions on Amazon Bedrock Runtime.

AWS serves this surface at
``https://bedrock-runtime.{region}.amazonaws.com/openai/v1/chat/completions``
for Grok, gpt-oss and GPT 5.6 and newer. Grok and GPT 5.6 and newer take it by default
(``bedrock_runtime_chat_completions_is_default`` in ``common_utils``), so their chat
completions stay chat completions instead of being rewritten to Converse; the
``chat_completions/`` route prefix opts any other model in, and ``converse/`` pins a
model to Converse.

Usage: model="bedrock/global.openai.gpt-6-sol" or
model="bedrock/chat_completions/openai.gpt-oss-20b-1:0". A request that needs a
Converse-only feature (``bedrock_request_needs_converse`` in ``common_utils``) is
still served by Converse.
"""

import re
import uuid
from collections.abc import AsyncIterator, Iterator, Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Literal

import httpx
from pydantic import TypeAdapter
from typing_extensions import assert_never

import litellm
from litellm.litellm_core_utils.core_helpers import set_provider_response_headers_in_hidden_params
from litellm.litellm_core_utils.prompt_templates.image_handling import (
    async_inline_remote_media,
    inline_remote_image_urls,
    inline_remote_media,
)
from litellm.llms.base_llm.chat.transformation import BaseLLMException
from litellm.llms.bedrock.base_aws_llm import BaseAWSLLM, bedrock_bearer_token
from litellm.llms.bedrock.common_utils import (
    BEDROCK_RUNTIME_OPENAI_RESPONSES_ROUTE_SUFFIXES,
    BedrockError,
    bedrock_chat_completions_takes_reasoning_effort,
    bedrock_model_is_openai_daybreak,
    bedrock_model_is_openai_gpt,
    bedrock_reasoning_effort_disabled,
    bedrock_refuses_logit_bias,
    bedrock_rejects_stop_sequences,
    bedrock_row_rejects_sampling_params,
    bedrock_row_rejects_stop_sequences,
    bedrock_runtime_chat_completions_serves_reasoning_inline,
    bedrock_unknown_reasoning_effort_message,
    split_bedrock_region_path,
    strip_bedrock_runtime_route_suffix,
)
from litellm.llms.openai.chat.gpt_transformation import OpenAIChatCompletionStreamingHandler
from litellm.llms.openai_like.chat.transformation import OpenAILikeChatConfig
from litellm.types.llms.openai import AllMessageValues
from litellm.types.utils import Choices, ModelResponse, ModelResponseStream

if TYPE_CHECKING:
    from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
    from litellm.litellm_core_utils.tokenizer import Encoding as Tokenizer

REASONING_OPEN_TAG: Final = "<reasoning>"
REASONING_CLOSE_TAG: Final = "</reasoning>"
POSITIONAL_TOOL_CALL_ID: Final = re.compile(r"call_\d+")

_PARAMS_DICT_ADAPTER: Final = TypeAdapter(dict[str, object])


_BEDROCK_CATALOG_PROVIDERS: Final = frozenset({"bedrock", "bedrock_converse"})


def _openai_breakpoint_flag(entry: Mapping[str, object]) -> bool | None:
    flags: Final = (
        entry.get("supports_openai_prompt_cache_breakpoint"),
        entry.get("supports_prompt_cache_breakpoint"),
    )
    if any(flag is False for flag in flags):
        return False
    return next((flag for flag in flags if isinstance(flag, bool)), None)


def _bedrock_catalog_breakpoint_flag(key: str) -> bool | None:
    raw: Final[object] = litellm.model_cost.get(key)
    if not isinstance(raw, Mapping):
        return None
    entry: Final = _PARAMS_DICT_ADAPTER.validate_python(raw)
    if entry.get("litellm_provider") not in _BEDROCK_CATALOG_PROVIDERS:
        return None
    return _openai_breakpoint_flag(entry)


def _bedrock_catalog_keys(name: str) -> tuple[str, str]:
    bare: Final = name.removeprefix("bedrock/")
    return (f"bedrock/{bare}", bare)


def _bedrock_catalog_breakpoint_flag_for_model(name: str) -> bool | None:
    return next(
        (flag for key in _bedrock_catalog_keys(name) if (flag := _bedrock_catalog_breakpoint_flag(key)) is not None),
        None,
    )


def _bedrock_deployment_prompt_cache_breakpoint_support(model: str, litellm_params: Mapping[str, object]) -> bool:
    raw_model_info: Final = litellm_params.get("model_info")
    model_info: Final = (
        _PARAMS_DICT_ADAPTER.validate_python(raw_model_info) if isinstance(raw_model_info, Mapping) else None
    )
    if model_info is not None:
        declared: Final = _openai_breakpoint_flag(model_info)
        if declared is not None:
            return declared
    base_candidates: Final = (
        litellm_params.get("base_model"),
        None if model_info is None else model_info.get("base_model"),
        model,
    )
    model_names: Final = tuple(dict.fromkeys(name for name in base_candidates if isinstance(name, str) and name))
    return next(
        (flag for name in model_names if (flag := _bedrock_catalog_breakpoint_flag_for_model(name)) is not None),
        False,
    )


_PARAMS_LIST_ADAPTER: Final = TypeAdapter(list[str])

CHAT_COMPLETIONS_REFUSED_PARAMS_BY_FAMILY: Final = MappingProxyType(
    {
        "openai.gpt-oss": frozenset(("logit_bias",)),
        "xai.": frozenset(("frequency_penalty", "presence_penalty")),
    }
)
FIXED_SAMPLING_VALUES: Final = MappingProxyType({"temperature": 1, "top_p": 0.99})
GPT_CHAT_COMPLETIONS_PARAMS_REFUSED_WHILE_REASONING: Final = frozenset(
    ("temperature", "top_p", "frequency_penalty", "presence_penalty", "logprobs", "top_logprobs")
)


def chat_completions_params_refused_for(model: str) -> frozenset[str]:
    """The OpenAI params AWS's Chat Completions endpoint rejects for this model whatever else the request says.

    GPT-OSS and the models whose cost-map row sets ``supports_logit_bias: false`` (the Qwen3 and Mistral models AWS
    serves with speculative decoding) answer ``logit_bias`` with a 400, and Grok answers the penalties with a 503, so
    the native config leaves them out of its supported params and litellm refuses them, or drops them under
    ``drop_params``, before sending.
    """
    model_id: Final = split_bedrock_region_path(model)[1]
    by_family: Final = frozenset[str]().union(
        *(refused for family, refused in CHAT_COMPLETIONS_REFUSED_PARAMS_BY_FAMILY.items() if family in model_id)
    )
    return by_family | {"logit_bias"} if bedrock_refuses_logit_bias(model) else by_family


def chat_completions_fixed_sampling_refused(model: str, params: Mapping[str, object]) -> frozenset[str]:
    """The sampling params of this request that leave the fixed values, when the price-map row refuses sampling params.

    AWS's native endpoint takes Amazon Ergo's ``temperature`` only at 1 and its ``top_p`` only at 0.99, the value its
    model card recommends (checked live on 2026-12-04), so those values go through and every other is refused. A row
    that also sets ``supports_none_reasoning_effort`` takes every value under ``reasoning_effort: "none"``, as GPT does.
    """
    moved: Final = frozenset(
        param for param, fixed in FIXED_SAMPLING_VALUES.items() if param in params and params[param] != fixed
    )
    if not moved or not bedrock_row_rejects_sampling_params(model):
        return frozenset()
    if params.get("reasoning_effort") == "none" and litellm.utils.supports_none_reasoning_effort(
        model=split_bedrock_region_path(model)[1], custom_llm_provider=None
    ):
        return frozenset()
    return moved


def chat_completions_disabled_reasoning_effort(model: str, params: Mapping[str, object]) -> frozenset[str]:
    """``reasoning_effort`` when the price-map row sets that level's ``supports_<level>_reasoning_effort`` to false.

    AWS's native endpoint answers those levels with a 400 (Amazon Ergo and GPT 6.1 Sol on none and minimal, GPT 6 Sol
    on minimal, checked live on 2026-12-04), so the native config refuses them, or drops them under ``drop_params``
    so AWS applies its default effort. A row's ``supports_bedrock_chat_completions_<level>_reasoning_effort`` flag
    lets a level through that the endpoint takes though Converse refuses it.
    """
    effort: Final = params.get("reasoning_effort")
    if not isinstance(effort, str) or effort in chat_completions_reasoning_efforts_refused_for(model):
        return frozenset()
    model_id: Final = split_bedrock_region_path(model)[1]
    if bedrock_chat_completions_takes_reasoning_effort(model_id, effort):
        return frozenset()
    return frozenset(("reasoning_effort",)) if bedrock_reasoning_effort_disabled(model_id, effort) else frozenset()


def chat_completions_unknown_reasoning_effort(model: str, params: Mapping[str, object]) -> str | None:
    effort: Final = params.get("reasoning_effort")
    if not isinstance(effort, str):
        return None
    return bedrock_unknown_reasoning_effort_message(split_bedrock_region_path(model)[1], effort)


def chat_completions_params_refused_while_reasoning(model: str, params: Mapping[str, object]) -> frozenset[str]:
    """The params of this request that AWS ties to ``reasoning_effort: "none"``.

    On the GPT-5.x and GPT-6.x families, and the Daybreak Blue models built on them, AWS answers a ``temperature``
    other than 1, ``top_p``, the penalties, and logprobs with a 400 while the model reasons, which is every effort but
    ``"none"`` and the default when none is set, and accepts all of them under ``"none"``. Any other model whose row
    sets ``supports_sampling_params: false`` goes through ``chat_completions_fixed_sampling_refused`` instead.
    """
    if not (bedrock_model_is_openai_gpt(model) or bedrock_model_is_openai_daybreak(model)):
        return frozenset()
    return frozenset() if params.get("reasoning_effort") == "none" else _gpt_params_refused_while_reasoning(params)


def _gpt_params_refused_while_reasoning(params: Mapping[str, object]) -> frozenset[str]:
    return frozenset(
        param
        for param in GPT_CHAT_COMPLETIONS_PARAMS_REFUSED_WHILE_REASONING & frozenset(params)
        if not (param == "temperature" and params[param] == 1)
    )


def _without_params(params: Mapping[str, object], dropped: frozenset[str]) -> Mapping[str, object]:
    return MappingProxyType({key: value for key, value in params.items() if key not in dropped})


CHAT_COMPLETIONS_REFUSED_REASONING_EFFORTS_BY_FAMILY: Final = MappingProxyType({"xai.": frozenset(("none",))})


def chat_completions_reasoning_efforts_refused_for(model: str) -> frozenset[str]:
    """The ``reasoning_effort`` values AWS's Chat Completions endpoint rejects for this model.

    Grok answers ``"none"`` with a 400 (it takes low, medium, high, and xhigh) where Converse dropped every
    ``reasoning_effort`` for it, so the native config drops the value and AWS applies its default effort as before.
    """
    model_id: Final = split_bedrock_region_path(model)[1]
    return frozenset().union(
        *(
            refused
            for family, refused in CHAT_COMPLETIONS_REFUSED_REASONING_EFFORTS_BY_FAMILY.items()
            if family in model_id
        )
    )


def without_refused_reasoning_effort(model: str, params: Mapping[str, object]) -> Mapping[str, object]:
    effort: Final = params.get("reasoning_effort")
    if not isinstance(effort, str) or effort not in chat_completions_reasoning_efforts_refused_for(model):
        return params
    return _without_params(params, frozenset(("reasoning_effort",)))


def non_string_reasoning_effort(params: Mapping[str, object]) -> frozenset[str]:
    """``reasoning_effort`` when the request sends it as anything but a string (an int, a list, an object).

    AWS's Chat Completions endpoint answers such a value with a 400 where Converse silently dropped it, so the
    native config refuses it before the call, or drops it under ``drop_params`` so AWS applies its default effort.
    """
    effort: Final = params.get("reasoning_effort")
    if effort is None or isinstance(effort, str):
        return frozenset()
    return frozenset(("reasoning_effort",))


def _held_close_tag_prefix(text: str) -> int:
    return next(
        (
            size
            for size in range(min(len(text), len(REASONING_CLOSE_TAG) - 1), 0, -1)
            if REASONING_CLOSE_TAG.startswith(text[-size:])
        ),
        0,
    )


@dataclass(frozen=True, slots=True)
class ReasoningTagSplitter:
    """
    The same split for a stream of content deltas, where a tag can arrive across chunks and
    Bedrock can wrap each reasoning delta in its own tag pair.

    ``feed`` returns the next state plus the reasoning and content text the delta contributes;
    ``flush`` releases what the stream ended on before a tag resolved.
    """

    phase: Literal["start", "reasoning", "after_close", "content"] = "start"
    pending: str = ""

    def feed(self, text: str) -> tuple["ReasoningTagSplitter", str, str]:
        match self.phase:
            case "content":
                return self, "", text
            case "after_close":
                resumed: Final = (self.pending + text).lstrip()
                return self._feed_start(resumed) if resumed else (replace(self, pending=""), "", "")
            case "start":
                return self._feed_start(self.pending + text)
            case "reasoning":
                return self._feed_reasoning(self.pending + text)
            case _:
                assert_never(self.phase)

    def _feed_start(self, buffered: str) -> tuple["ReasoningTagSplitter", str, str]:
        if buffered.startswith(REASONING_OPEN_TAG):
            return replace(self, phase="reasoning", pending="")._feed_reasoning(buffered[len(REASONING_OPEN_TAG) :])
        if REASONING_OPEN_TAG.startswith(buffered):
            return replace(self, pending=buffered), "", ""
        return replace(self, phase="content", pending=""), "", buffered

    def _feed_reasoning(self, buffered: str) -> tuple["ReasoningTagSplitter", str, str]:
        close_at: Final = buffered.find(REASONING_CLOSE_TAG)
        if close_at >= 0:
            after_close: Final = replace(self, phase="after_close", pending="")
            next_state, more_reasoning, content = after_close.feed(buffered[close_at + len(REASONING_CLOSE_TAG) :])
            return next_state, buffered[:close_at] + more_reasoning, content
        held: Final = _held_close_tag_prefix(buffered)
        return replace(self, pending=buffered[len(buffered) - held :]), buffered[: len(buffered) - held], ""

    def flush(self) -> tuple["ReasoningTagSplitter", str, str]:
        drained: Final = replace(self, phase="content", pending="")
        if self.phase == "reasoning":
            return drained, self.pending, ""
        return drained, "", self.pending


def is_positional_tool_call_id(tool_call_id: str | None) -> bool:
    return tool_call_id is not None and POSITIONAL_TOOL_CALL_ID.fullmatch(tool_call_id) is not None


def mint_tool_call_id() -> str:
    return f"call_{uuid.uuid4().hex}"


def _mint_unique_tool_call_ids(response: ModelResponse) -> None:
    """Replace AWS's positional tool call ids with unique ones.

    bedrock-runtime's native Chat Completions numbers the tool calls of a response from zero (``call_0``,
    ``call_1``), seen live on Grok 4.6, Grok 4.7 and GPT 5.6 (2026-10-09; GPT 5.6 returned unique ids
    earlier the same day, so the format is not fixed per model). A multi-turn history then holds the same
    id for different calls, and clients that match ``tool_result`` ids against it, Claude Code among them,
    pair results with the wrong call. Ids that are already unique (``call_<32 hex>``, ``chatcmpl-tool-...``)
    do not match ``POSITIONAL_TOOL_CALL_ID`` and pass through.
    """
    for choice in response.choices:
        for tool_call in choice.message.tool_calls or ():
            if is_positional_tool_call_id(tool_call.id):
                tool_call.id = mint_tool_call_id()


def _split_streamed_content(
    splitter: ReasoningTagSplitter, content: str | None, finished: bool
) -> tuple[ReasoningTagSplitter, str, str]:
    fed_state, fed_reasoning, fed_content = splitter.feed(content or "")
    if not finished:
        return fed_state, fed_reasoning, fed_content
    drained, flushed_reasoning, flushed_content = fed_state.flush()
    return drained, fed_reasoning + flushed_reasoning, fed_content + flushed_content


def split_reasoning_tag(content: str) -> tuple[str | None, str]:
    """
    Split gpt-oss's inline ``<reasoning>...</reasoning>`` prefix out of a complete message.

    Runs the streaming splitter over the whole message, so a streamed and a non-streamed
    response to the same completion split identically. Returns ``(None, content)`` when the
    message does not start with the tag.
    """
    _, reasoning, body = _split_streamed_content(ReasoningTagSplitter(), content, finished=True)
    return reasoning or None, body


class BedrockRuntimeChatCompletionsStreamingHandler(OpenAIChatCompletionStreamingHandler):
    """OpenAI chunk parsing plus the inline ``<reasoning>`` split, tracked per choice index.

    Every chunk echoes the model id litellm sent, so the split engages only when that id's price-map
    row carries ``supports_bedrock_runtime_chat_completions_inline_reasoning`` (gpt-oss); a GPT 5.6 or Grok
    answer that starts with a literal ``<reasoning>`` tag streams as content.
    """

    def __init__(
        self,
        streaming_response: Iterator[str] | AsyncIterator[str] | ModelResponse | None,
        sync_stream: bool,
        json_mode: bool | None = False,
    ) -> None:
        super().__init__(streaming_response=streaming_response, sync_stream=sync_stream, json_mode=json_mode)
        self._splitters: Mapping[int, ReasoningTagSplitter] = MappingProxyType({})
        self._minted_tool_call_ids: Mapping[tuple[int, int], str] = MappingProxyType({})

    def _minted_tool_call_id(self, choice_index: int, tool_call_index: int) -> str:
        key: Final = (choice_index, tool_call_index)
        minted: Final = self._minted_tool_call_ids.get(key) or mint_tool_call_id()
        self._minted_tool_call_ids = MappingProxyType({**self._minted_tool_call_ids, key: minted})
        return minted

    def _mint_streamed_tool_call_ids(self, parsed: ModelResponseStream) -> None:
        for choice in parsed.choices:
            for tool_call in choice.delta.tool_calls or ():
                if is_positional_tool_call_id(tool_call.id):
                    tool_call.id = self._minted_tool_call_id(choice.index, tool_call.index)

    def chunk_parser(self, chunk: dict) -> ModelResponseStream:  # mutable-ok: BaseModelResponseIterator signature
        parsed: Final = super().chunk_parser(chunk)
        self._mint_streamed_tool_call_ids(parsed)
        if not bedrock_runtime_chat_completions_serves_reasoning_inline(parsed.model or ""):
            return parsed
        for choice in parsed.choices:
            next_state, reasoning, content = _split_streamed_content(
                self._splitters.get(choice.index, ReasoningTagSplitter()),
                choice.delta.content,
                choice.finish_reason is not None,
            )
            self._splitters = MappingProxyType({**self._splitters, choice.index: next_state})
            if reasoning:
                choice.delta.reasoning_content = f"{getattr(choice.delta, 'reasoning_content', None) or ''}{reasoning}"
            if content or choice.delta.content is not None:
                choice.delta.content = content
        return parsed


def with_max_completion_tokens(params: Mapping[str, object]) -> Mapping[str, object]:
    """
    Send the caller's ``max_tokens`` as ``max_completion_tokens``.

    Every model on this surface accepts ``max_completion_tokens`` and the GPT-5.6 family
    rejects ``max_tokens``; an explicit ``max_completion_tokens`` wins when both are set.
    """
    if "max_tokens" not in params:
        return params
    return MappingProxyType(
        {
            key: value
            for key, value in (("max_completion_tokens", params["max_tokens"]), *params.items())
            if key != "max_tokens"
        }
    )


class AmazonBedrockRuntimeChatCompletionsConfig(OpenAILikeChatConfig):
    def __init__(self, aws_signer: BaseAWSLLM | None = None) -> None:
        super().__init__()
        self._aws_signer: Final = aws_signer or BaseAWSLLM()

    @property
    def custom_llm_provider(self) -> str | None:
        return "bedrock"

    @property
    def uses_async_transform_request(self) -> bool:
        return True

    def get_error_class(
        self,
        error_message: str,
        status_code: int,
        headers: dict[str, object] | httpx.Headers,  # mutable-ok: BaseConfig signature
    ) -> BaseLLMException:
        return BedrockError(status_code=status_code, message=error_message, headers=headers)

    def validate_environment(
        self,
        headers: dict,  # mutable-ok: BaseConfig signature
        model: str,
        messages: list[AllMessageValues],
        optional_params: dict,  # mutable-ok: BaseConfig signature
        litellm_params: dict,  # mutable-ok: BaseConfig signature
        api_key: str | None = None,
        api_base: str | None = None,
    ) -> dict:  # mutable-ok: BaseConfig signature
        return super().validate_environment(
            headers=headers,
            model=model,
            messages=messages,
            optional_params=optional_params,
            litellm_params=litellm_params,
            api_key=bedrock_bearer_token(api_key),
            api_base=api_base,
        )

    def get_complete_url(
        self,
        api_base: str | None,
        api_key: str | None,
        model: str,
        optional_params: dict,  # mutable-ok: BaseConfig signature
        litellm_params: dict,  # mutable-ok: BaseConfig signature
        stream: bool | None = None,
    ) -> str:
        configured_runtime_endpoint: Final = optional_params.get("aws_bedrock_runtime_endpoint")
        runtime_endpoint: Final = (
            configured_runtime_endpoint
            if isinstance(configured_runtime_endpoint, str) and configured_runtime_endpoint
            else None
        )
        if runtime_endpoint is None and api_base is not None and "chat/completions" in api_base:
            return api_base.rstrip("/")
        default_endpoint_region: Final = (
            ""
            if api_base
            else self._aws_signer._get_aws_region_name(  # pyright: ignore[reportPrivateUsage]  # BaseAWSLLM has no public region resolver
                optional_params=self._params_with_region_from_path(optional_params, model), model=model
            )
        )
        _, proxy_endpoint_url = self._aws_signer.get_runtime_endpoint(
            api_base=api_base,
            aws_bedrock_runtime_endpoint=runtime_endpoint,
            aws_region_name=default_endpoint_region,
        )
        if "chat/completions" in proxy_endpoint_url:
            return proxy_endpoint_url.rstrip("/")
        openai_base: Final = strip_bedrock_runtime_route_suffix(
            proxy_endpoint_url, BEDROCK_RUNTIME_OPENAI_RESPONSES_ROUTE_SUFFIXES
        )
        if openai_base.endswith("/openai/v1"):
            return f"{openai_base}/chat/completions"
        return f"{openai_base}/openai/v1/chat/completions"

    def _params_with_region_from_path(
        self, optional_params: dict, model: str | None
    ) -> dict:  # mutable-ok: BaseAWSLLM's region resolver and signer take a plain dict
        region_from_path, _ = split_bedrock_region_path(model or "")
        if region_from_path is None or optional_params.get("aws_region_name") is not None:
            return optional_params
        return {**optional_params, "aws_region_name": region_from_path}

    def sign_request(
        self,
        headers: dict,  # mutable-ok: BaseConfig signature
        optional_params: dict,  # mutable-ok: BaseConfig signature
        request_data: dict,  # mutable-ok: BaseConfig signature
        api_base: str,
        api_key: str | None = None,
        model: str | None = None,
        stream: bool | None = None,
        fake_stream: bool | None = None,
    ) -> tuple[dict, bytes | None]:  # mutable-ok: BaseConfig signature
        return self._aws_signer._sign_request(  # pyright: ignore[reportPrivateUsage]  # BaseAWSLLM has no public signer
            service_name="bedrock",
            headers=headers,
            optional_params=self._params_with_region_from_path(optional_params, model),
            request_data=request_data,
            api_base=api_base,
            api_key=api_key,
            model=model,
            stream=stream,
            fake_stream=fake_stream,
        )

    def map_openai_params(
        self,
        non_default_params: dict[str, object],  # mutable-ok: BaseConfig signature
        optional_params: dict[str, object],  # mutable-ok: BaseConfig signature
        model: str,
        drop_params: bool,
        replace_max_completion_tokens_with_max_tokens: bool = False,
    ) -> dict[str, object]:  # mutable-ok: BaseConfig signature
        mapped: Final = _PARAMS_DICT_ADAPTER.validate_python(
            super().map_openai_params(
                non_default_params=non_default_params,
                optional_params=optional_params,
                model=model,
                drop_params=drop_params,
                replace_max_completion_tokens_with_max_tokens=replace_max_completion_tokens_with_max_tokens,
            )
        )
        raw_params: Final = _PARAMS_DICT_ADAPTER.validate_python(non_default_params)
        unknown_effort: Final = chat_completions_unknown_reasoning_effort(model, raw_params)
        if unknown_effort:
            raise litellm.utils.UnsupportedParamsError(message=unknown_effort, status_code=400)
        malformed_effort: Final = non_string_reasoning_effort(raw_params)
        disabled_effort: Final = chat_completions_disabled_reasoning_effort(model, raw_params)
        refused_while_reasoning: Final = chat_completions_params_refused_while_reasoning(
            model, _without_params(raw_params, disabled_effort)
        )
        refused_sampling: Final = chat_completions_fixed_sampling_refused(model, raw_params)
        if malformed_effort and not (litellm.drop_params or drop_params):
            raise litellm.utils.UnsupportedParamsError(
                message=(
                    f"{model} takes reasoning_effort as a string on Bedrock's Chat Completions endpoint, not "
                    f"{type(raw_params['reasoning_effort']).__name__}. Send one of its named efforts, or "
                    "set `litellm.drop_params = True` to drop it"
                ),
                status_code=400,
            )
        if disabled_effort and not (litellm.drop_params or drop_params):
            raise litellm.utils.UnsupportedParamsError(
                message=(
                    f"{model} does not support reasoning_effort={raw_params['reasoning_effort']} on Bedrock's Chat "
                    "Completions endpoint. Send one of its supported efforts, or set `litellm.drop_params = True` "
                    "to drop it"
                ),
                status_code=400,
            )
        if refused_while_reasoning and not (litellm.drop_params or drop_params):
            raise litellm.utils.UnsupportedParamsError(
                message=(
                    f"{model} doesn't support {sorted(refused_while_reasoning)} while reasoning is active on "
                    "Bedrock's Chat Completions endpoint. Set reasoning_effort to 'none' to send them, or set "
                    "`litellm.drop_params = True` to drop them"
                ),
                status_code=400,
            )
        if refused_sampling and not (litellm.drop_params or drop_params):
            fixed: Final = " and ".join(f"{param} only at {value}" for param, value in FIXED_SAMPLING_VALUES.items())
            effort_none_hint: Final = (
                ""
                if chat_completions_fixed_sampling_refused(model, {**raw_params, "reasoning_effort": "none"})
                else "set reasoning_effort to 'none' to send them, "
            )
            raise litellm.utils.UnsupportedParamsError(
                message=(
                    f"{model} takes {fixed} on Bedrock's Chat Completions endpoint, so it can't take "
                    f"{sorted(refused_sampling)} as sent. Send those values or leave them out, {effort_none_hint}or "
                    "set `litellm.drop_params = True` to drop them"
                ),
                status_code=400,
            )
        rejected_stop: Final = frozenset(("stop",)) if bedrock_rejects_stop_sequences(model) else frozenset[str]()
        return dict(
            without_refused_reasoning_effort(
                model,
                with_max_completion_tokens(
                    _without_params(
                        mapped,
                        refused_while_reasoning | refused_sampling | malformed_effort | disabled_effort | rejected_stop,
                    )
                ),
            )
        )

    def _keeps_content_part_prompt_cache_breakpoints(self, model: str, litellm_params: Mapping[str, object]) -> bool:
        """Keep native content-part breakpoints when the deployment or catalog declares support."""
        return _bedrock_deployment_prompt_cache_breakpoint_support(model, litellm_params)

    def _inference_params(
        self, optional_params: Mapping[str, object]
    ) -> dict[str, object]:  # mutable-ok: BaseConfig signature of transform_request
        return {
            key: value
            for key, value in optional_params.items()
            if key not in self._aws_signer.aws_authentication_params
        }

    def transform_request(
        self,
        model: str,
        messages: list[AllMessageValues],  # mutable-ok: BaseConfig signature
        optional_params: dict[str, object],  # mutable-ok: BaseConfig signature
        litellm_params: dict[str, object],  # mutable-ok: BaseConfig signature
        headers: dict[str, object],  # mutable-ok: BaseConfig signature
    ) -> dict[str, object]:  # mutable-ok: BaseConfig signature
        optional_params_view: Final = _PARAMS_DICT_ADAPTER.validate_python(optional_params)
        return super().transform_request(
            model=split_bedrock_region_path(model)[1],
            messages=inline_remote_media(messages, should_inline=inline_remote_image_urls),
            optional_params=self._inference_params(optional_params_view),
            litellm_params=litellm_params,
            headers=headers,
        )

    async def async_transform_request(
        self,
        model: str,
        messages: list[AllMessageValues],  # mutable-ok: BaseConfig signature
        optional_params: dict[str, object],  # mutable-ok: BaseConfig signature
        litellm_params: dict[str, object],  # mutable-ok: BaseConfig signature
        headers: dict[str, object],  # mutable-ok: BaseConfig signature
    ) -> dict[str, object]:  # mutable-ok: BaseConfig signature
        optional_params_view: Final = _PARAMS_DICT_ADAPTER.validate_python(optional_params)
        return await super().async_transform_request(
            model=split_bedrock_region_path(model)[1],
            messages=await async_inline_remote_media(messages, should_inline=inline_remote_image_urls),
            optional_params=self._inference_params(optional_params_view),
            litellm_params=litellm_params,
            headers=headers,
        )

    def transform_response(
        self,
        model: str,
        raw_response: httpx.Response,
        model_response: ModelResponse,
        logging_obj: "LiteLLMLoggingObj",
        request_data: dict[str, object],  # mutable-ok: BaseConfig signature
        messages: list[AllMessageValues],  # mutable-ok: BaseConfig signature
        optional_params: dict[str, object],  # mutable-ok: BaseConfig signature
        litellm_params: dict[str, object],  # mutable-ok: BaseConfig signature
        encoding: "Tokenizer | None",
        api_key: str | None = None,
        json_mode: bool | None = None,
    ) -> ModelResponse:
        response: Final = super().transform_response(
            model=model,
            raw_response=raw_response,
            model_response=model_response,
            logging_obj=logging_obj,
            request_data=request_data,
            messages=messages,
            optional_params=optional_params,
            litellm_params=litellm_params,
            encoding=encoding,
            api_key=api_key,
            json_mode=json_mode,
        )
        set_provider_response_headers_in_hidden_params(response, raw_response.headers)
        _mint_unique_tool_call_ids(response)
        if not bedrock_runtime_chat_completions_serves_reasoning_inline(model):
            return response
        for choice in response.choices:
            if not isinstance(choice, Choices) or not isinstance(choice.message.content, str):
                continue
            reasoning, content = split_reasoning_tag(choice.message.content)
            if reasoning is not None:
                choice.message.reasoning_content = (
                    f"{getattr(choice.message, 'reasoning_content', None) or ''}{reasoning}"
                )
            choice.message.content = content
        return response

    def get_supported_openai_params(self, model: str) -> list[str]:  # mutable-ok: BaseConfig signature
        refused: Final = frozenset(
            (
                "n",
                *chat_completions_params_refused_for(model),
                *(("stop",) if bedrock_row_rejects_stop_sequences(model) else ()),
            )
        )
        base_params: Final = tuple(
            param
            for param in _PARAMS_LIST_ADAPTER.validate_python(super().get_supported_openai_params(model))
            if param not in refused
        )
        reasoning_param: Final = (
            ("reasoning_effort",)
            if "reasoning_effort" not in base_params
            and litellm.supports_reasoning(model=model, custom_llm_provider=self.custom_llm_provider)
            else ()
        )
        return [*base_params, *reasoning_param]

    def get_model_response_iterator(
        self,
        streaming_response: Iterator[str] | AsyncIterator[str] | ModelResponse,
        sync_stream: bool,
        json_mode: bool | None = False,
    ) -> BedrockRuntimeChatCompletionsStreamingHandler:
        return BedrockRuntimeChatCompletionsStreamingHandler(
            streaming_response=streaming_response,
            sync_stream=sync_stream,
            json_mode=json_mode,
        )
