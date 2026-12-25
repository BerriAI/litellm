"""Input-token counting for the budget reservation path.

Tokenizing is the reservation path's dominant CPU cost and is O(prompt), so
counting a large prompt inline stalls every other request on the worker.
Models whose tokenizer the Rust bridge ports (Anthropic, tiktoken cl100k_base
and o200k_base) are counted from the raw body by the bridge, once per distinct
tokenizer, which parses and tokenizes with the GIL released. Everything it
declines, and every model with no Rust tokenizer, is counted in Python, large
prompts in a worker thread.
"""

from __future__ import annotations

import asyncio
import base64
import binascii
import json
import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from itertools import chain
from types import MappingProxyType
from typing import TYPE_CHECKING, Final

from pydantic import TypeAdapter

import litellm
from litellm._logging import verbose_proxy_logger
from litellm.constants import OPENAI_CHAT_PDF_FILE_TOKENS, PDF_DATA_URL_PREFIX
from litellm.google_genai.adapters.transformation import (
    GOOGLE_GENAI_CONFIG_FIELDS,
    genai_media_part,
    generate_content_body_to_completion,
)
from litellm.litellm_core_utils.audio_utils.utils import audio_duration_tokens, audio_token_rate
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping
from litellm.litellm_core_utils.deployment_pricing import (
    deployment_backend_models,
    deployment_pricing_models,
    str_keyed,
)
from litellm.litellm_core_utils.prompt_templates.tpm_media_utils import split_media_for_tpm
from litellm.litellm_core_utils.token_counter import (
    deployment_openai_model,
    inline_pdf_page_stream_bytes,
    messages_contain_input_audio_content_blocks,
    pdf_page_pricing,
    reads_pdf_pages,
    unresolved_tokenizer_model,
)
from litellm.litellm_core_utils.video_utils import mp4_playback_seconds
from litellm.llms.vertex_ai.common_utils import gemini_supports_part_media_resolution
from litellm.responses.litellm_completion_transformation.compaction_items import (
    billable_input_since_newest_compaction,
    holds_compaction_summary,
)
from litellm.rust_bridge import runtime
from litellm.rust_bridge.catalog import Route, RouteContext
from litellm.rust_bridge.token_counter import (
    TOKEN_COUNTER,
    RustTokenCounterFactory,
    RustTokenizer,
    native_count,
    rust_tokenizer,
)
from litellm.types.utils import LlmProviders
from litellm.utils import ModelInfoLookupMiss, ProviderConfigManager, lookup_catalog_model_info

if TYPE_CHECKING:
    from litellm.router import Router

TOKENIZE_OFF_EVENT_LOOP_MIN_CHARS: Final = 30_000

_OPENAI_PREFIX: Final = "openai/"

_PDF_MIME_TYPE: Final = "application/pdf"

REQUEST_BODY_FIELDS: Final = TypeAdapter(Mapping[str, object])

_INPUT_SIZE_FIELDS: Final = (
    "messages",
    "prompt",
    "input",
    "query",
    "documents",
    "tools",
    "tool_choice",
    "contents",
    "systemInstruction",
    "system_instruction",
    "toolConfig",
    "tool_config",
    *GOOGLE_GENAI_CONFIG_FIELDS,
)


def _approximate_input_size(request_body: Mapping[str, object]) -> int:
    """Length of the request's input text, a cheap stand-in for tokenizing cost.

    Every field count_input_tokens_for_model hands the tokenizer is sized here,
    and rendering rather than walking keeps mapping keys in the total, which a
    tool schema's property names are."""
    return sum(len(str(request_body.get(field, ""))) for field in _INPUT_SIZE_FIELDS)


def _counts_on_event_loop(request_body: Mapping[str, object]) -> bool:
    """Whether counting is cheap enough for the event loop: short input and no PDF, whose page parsing time its
    compressed size does not bound."""
    return _approximate_input_size(request_body) < TOKENIZE_OFF_EVENT_LOOP_MIN_CHARS and not any(
        _PDF_MIME_TYPE in str(request_body.get(field, "")).lower() for field in _INPUT_SIZE_FIELDS
    )


async def count_input_tokens(
    request_body: dict[str, object],
    raw_body: bytes | None,
    models: Sequence[str],
    served_models: Sequence[str] = (),
) -> Mapping[str, int]:
    """Input-token count per model, sharing one native count across models that
    select the same tokenizer. Inline Gemini audio counts at the highest audio rate of
    `served_models`, the models routing can send it to, else of the counted model."""
    tokenizers: Final[tuple[tuple[str, RustTokenizer | None], ...]] = tuple(
        (model, rust_tokenizer(model)) for model in models
    )
    groups: Final[tuple[RustTokenizer | None, ...]] = tuple(dict.fromkeys(tokenizer for _, tokenizer in tokenizers))
    counted_raw_body: Final = None if holds_compaction_summary(request_body.get("input")) else raw_body
    group_counts: Final = [
        await _count_group(
            request_body=request_body,
            raw_body=counted_raw_body,
            tokenizer=tokenizer,
            models=tuple(model for model, selected in tokenizers if selected == tokenizer),
            served_models=served_models,
        )
        for tokenizer in groups
    ]
    counts: Final = MappingProxyType({model: tokens for group in group_counts for model, tokens in group.items()})
    verbose_proxy_logger.debug("input token counts: %s", dict(counts))
    return counts


async def _count_group(
    request_body: dict[str, object],
    raw_body: bytes | None,
    tokenizer: RustTokenizer | None,
    models: tuple[str, ...],
    served_models: Sequence[str],
) -> Mapping[str, int]:
    async def python() -> Mapping[str, int]:
        if _counts_on_event_loop(request_body):
            return _count_input_tokens_for_models(request_body=request_body, models=models, served_models=served_models)
        return await asyncio.to_thread(
            _count_input_tokens_for_models,
            request_body=request_body,
            models=models,
            served_models=served_models,
        )

    if tokenizer is None or raw_body is None:
        return await python()
    try:
        return await runtime.arun(
            RouteContext(Route.TOKEN_COUNTER, provider=tokenizer),
            binding=TOKEN_COUNTER,
            native=lambda factory: _native_counts(factory, tokenizer, raw_body, models),
            python=python,
        )
    except (RuntimeError, ValueError) as error:
        from litellm.rust_bridge.fork_guard import ForkedAfterRustRuntimeStarted, ProcessReservedForForking

        if isinstance(error, (ForkedAfterRustRuntimeStarted, ProcessReservedForForking)):
            raise
        verbose_proxy_logger.debug("Rust token counter (%s) failed, counting in Python: %s", tokenizer, error)
        return await python()


async def _native_counts(
    factory: RustTokenCounterFactory,
    tokenizer: RustTokenizer,
    raw_body: bytes,
    models: tuple[str, ...],
) -> Mapping[str, int]:
    count: Final = await native_count(factory, tokenizer, raw_body)
    verbose_proxy_logger.debug("Rust token counter (%s) counted %d input tokens", tokenizer, count.input_tokens)
    return MappingProxyType({model: count.input_tokens for model in models})


def _count_input_tokens_for_models(
    request_body: dict[str, object],
    models: Sequence[str],
    served_models: Sequence[str] = (),
) -> Mapping[str, int]:
    return MappingProxyType(
        {
            model: tokens
            for model in models
            if (
                tokens := count_input_tokens_for_model(
                    request_body=request_body, model=model, served_models=served_models
                )
            )
            is not None
        }
    )


def models_counted_for(model: str, llm_router: Router | None, team_id: str | None) -> tuple[str, ...]:
    """The names to count a request for `model` from `team_id` with, keeping the largest count, one per deployment
    routing would serve it from: the team's or else the shared ones named `model`, its alias target, or its routing
    group's members, else those of the one wildcard route that serves it.

    An OpenAI deployment counts as its OpenAI model, so it gets that model's tokenizer and PDF page pricing, prefixed
    `openai/` when OpenAI itself serves it, so `openai_chat_pdf_file_tokens` can add what its chat completions bills. A
    deployment that reads PDF pages and prices them unlike `model` counts as its model minus the provider prefix, the
    name `/v1/messages/count_tokens` counts with. Any other deployment counts as the requested name with the encoding
    tiktoken gives that name as written, without loading its vendor's tokenizer. A name no deployment serves counts as
    written."""
    deployments: Final = _routed_deployments(model, llm_router, team_id) if llm_router else ()
    return tuple(dict.fromkeys(_counted_name(model, deployment) for deployment in deployments)) or (model,)


def models_served_for(model: str, llm_router: Router | None, team_id: str | None) -> tuple[str, ...]:
    """The backend models routing can send a request for `model` from `team_id` to, else `model` itself."""
    deployments: Final = _routed_deployments(model, llm_router, team_id) if llm_router else ()
    return tuple(dict.fromkeys(filter(None, deployment_backend_models(deployments)))) or (model,)


def _routed_deployments(model: str, llm_router: Router, team_id: str | None) -> Sequence[object]:
    registry: Final = llm_router.registry()
    resolved: Final = registry.resolve(model, kind="alias") or model
    routing_group: Final = registry.routing_group(resolved)
    members: Final = routing_group.models if routing_group is not None else (resolved,)
    named: Final = tuple(
        chain.from_iterable(registry.deployments(member, source="all", team_id=team_id) for member in members)
    )
    return named or registry.deployments(resolved, source="wildcard", team_id=team_id)


def openai_chat_pdf_file_tokens(counted_model: str, pdf_files: int) -> int:
    """What OpenAI chat completions bills on top of the counted pages of `pdf_files` inline PDF files, when
    `counted_model`, a name from `models_counted_for`, is served by OpenAI itself."""
    return OPENAI_CHAT_PDF_FILE_TOKENS * pdf_files if counted_model.startswith(_OPENAI_PREFIX) else 0


def inline_pdf_file_count(messages: object) -> int:
    return sum(1 for part in _content_parts(messages) if _is_inline_pdf_file(part))


def _content_parts(messages: object) -> Iterator[Mapping[str, object]]:
    contents: Final = (_as_list(str_keyed(message).get("content")) for message in _as_list(messages))
    return (str_keyed(part) for part in chain.from_iterable(contents))


def _as_list(value: object) -> Sequence[object]:
    return value if isinstance(value, list) else ()


def _is_inline_pdf_file(part: Mapping[str, object]) -> bool:
    file_data: Final = str_keyed(part.get("file")).get("file_data")
    return part.get("type") == "file" and isinstance(file_data, str) and file_data.startswith(PDF_DATA_URL_PREFIX)


def _counted_name(model: str, deployment: object) -> str:
    openai_model: Final = deployment_openai_model(deployment)
    if openai_model is not None and _served_by_openai(deployment):
        return _OPENAI_PREFIX + openai_model.removeprefix(_OPENAI_PREFIX)
    if openai_model is not None:
        return openai_model
    served: Final = next(iter(deployment_pricing_models(deployment)), model)
    if pdf_page_pricing(served) != pdf_page_pricing(model) and reads_pdf_pages(served):
        return served.partition("/")[2] or served
    return unresolved_tokenizer_model(model)


def _served_by_openai(deployment: object) -> bool:
    params: Final = str_keyed(str_keyed(deployment).get("litellm_params"))
    model: Final = params.get("model")
    provider: Final = params.get("custom_llm_provider")
    if not isinstance(model, str):
        return False
    try:
        _, served_provider, _, _ = litellm.get_llm_provider(
            model=model, custom_llm_provider=provider if isinstance(provider, str) else None
        )
    except litellm.exceptions.BadRequestError:
        return False
    return served_provider == "openai"


def _as_object(value: object) -> object:
    return value


def count_input_tokens_for_model(request_body: dict, model: str, served_models: Sequence[str] = ()) -> int | None:
    try:
        if "messages" in request_body:
            messages: Final = _as_object(request_body.get("messages"))
            try:
                counted: Final = litellm.token_counter(
                    model=model,
                    messages=request_body.get("messages") or (),
                    tools=request_body.get("tools"),
                    tool_choice=request_body.get("tool_choice"),
                )
            except ValueError:
                return _count_text_tokens(model=model, text=messages)
            # this reservation prices audio tokens at the text rate, so audio keeps the larger serialized reservation
            if messages_contain_input_audio_content_blocks(messages):
                return max(counted, _count_text_tokens(model=model, text=messages))
            return counted
        if "prompt" in request_body:
            return _count_text_tokens(model=model, text=request_body.get("prompt"))
        if "input" in request_body:
            return _count_text_tokens(
                model=model, text=billable_input_since_newest_compaction(request_body.get("input"))
            )
        if "query" in request_body or "documents" in request_body:
            query_tokens: Final = _count_text_tokens(model=model, text=request_body.get("query"))
            document_tokens: Final = _count_text_tokens(
                model=model,
                text=request_body.get("documents"),
            )
            return query_tokens + document_tokens
        if "contents" in request_body:
            return _count_contents_tokens(
                request_body=REQUEST_BODY_FIELDS.validate_python(request_body), model=model, served_models=served_models
            )
    except Exception:
        verbose_proxy_logger.debug("Unable to count input tokens for budget reservation", exc_info=True)
    return None


def _count_contents_tokens(request_body: Mapping[str, object], model: str, served_models: Sequence[str]) -> int | None:
    adapter_served: Final = frozenset(map(_completion_adapter_serves, served_models or (model,)))
    if adapter_served == frozenset({True}):
        return _count_adapted_gemini_tokens(request_body=request_body, model=model)
    counter: Final = _GeminiCounter(
        model=model,
        served_models=tuple(served_models) or (model,),
        media_resolutions=_gemini_config_media_resolutions(request_body),
    )
    counted: Final = _count_gemini_tokens(request_body=request_body, counter=counter)
    gemini_tokens: Final = (
        _within_a_served_window(counted, counter.served_models)
        if any(map(_holds_media, _gemini_body_parts(request_body)))
        else counted
    )
    if True not in adapter_served:
        return gemini_tokens
    adapted_tokens: Final = _count_adapted_gemini_tokens(request_body=request_body, model=model)
    return max(gemini_tokens, adapted_tokens) if gemini_tokens is not None and adapted_tokens is not None else None


def _within_a_served_window(tokens: int | None, served_models: Sequence[str]) -> int | None:
    """`tokens`, or None once they reach the largest context window among `served_models`, since a media count is a
    ceiling and Google refuses a prompt past the window, so that body holds like one that could not be counted."""
    windows: Final = tuple(map(_served_window, served_models))
    if tokens is None or None in windows:
        return tokens
    return tokens if tokens < max(window for window in windows if window is not None) else None


def _served_window(model: str) -> int | None:
    try:
        name, provider, _, _ = litellm.get_llm_provider(model=model)
    except (litellm.exceptions.BadRequestError, ValueError):
        return None
    info: Final = lookup_catalog_model_info(name, provider)
    window: Final = None if isinstance(info, ModelInfoLookupMiss) else info.get("max_input_tokens")
    return window if isinstance(window, int) else None


def _completion_adapter_serves(model: str) -> bool | None:
    try:
        _, provider, _, _ = litellm.get_llm_provider(model=model)
        served_provider: Final = LlmProviders(provider)
    except (litellm.exceptions.BadRequestError, ValueError):
        return None
    native_config: Final = ProviderConfigManager.get_provider_google_genai_generate_content_config(
        model=model, provider=served_provider
    )
    return native_config is None


def _count_adapted_gemini_tokens(request_body: Mapping[str, object], model: str) -> int | None:
    completion: Final = generate_content_body_to_completion(body=request_body, model=model)
    if completion is None:
        return None
    messages: Final = completion.get("messages")
    if not all(map(_sized_by_chat_counter, _content_parts(messages))):
        return None
    return _sum_if_all_sized(
        (
            count_input_tokens_for_model(request_body=dict(completion), model=model),
            _count_text_tokens(model=model, text=completion.get("response_format")),
            openai_chat_pdf_file_tokens(model, inline_pdf_file_count(messages)),
        )
    )


def _sized_by_chat_counter(part: Mapping[str, object]) -> bool:
    if part.get("type") == "image_url":
        url: Final = str_keyed(part.get("image_url")).get("url")
        return isinstance(url, str) and url.startswith("data:image/")
    return part.get("type") == "text" or _is_inline_pdf_file(part)


def _count_text_tokens(model: str, text: object) -> int:
    if text is None:
        return 0

    token_count = 0
    stack: Final = [text]
    while stack:
        item = stack.pop()
        if item is None:
            continue
        if isinstance(item, list):
            stack.extend(item)
            continue
        if isinstance(item, dict):
            token_count += litellm.token_counter(model=model, text=json.dumps(item))
            continue
        token_count += litellm.token_counter(model=model, text=str(item))
    return token_count


_GEMINI_SYSTEM_INSTRUCTION_FIELDS: Final = ("systemInstruction", "system_instruction")
_GEMINI_FUNCTION_DECLARATION_FIELDS: Final = frozenset({"functionDeclarations", "function_declarations"})
_GEMINI_INLINE_DATA_FIELDS: Final = ("inlineData", "inline_data")
_GEMINI_FILE_DATA_FIELDS: Final = ("fileData", "file_data")
_GEMINI_FUNCTION_RESPONSE_FIELDS: Final = ("functionResponse", "function_response")
_GEMINI_THOUGHT_SIGNATURE_FIELDS: Final = ("thoughtSignature", "thought_signature")
_GEMINI_MIME_TYPE_FIELDS: Final = ("mimeType", "mime_type")
_GEMINI_MEDIA_RESOLUTION_FIELDS: Final = ("mediaResolution", "media_resolution")
_GEMINI_VIDEO_METADATA_FIELDS: Final = ("videoMetadata", "video_metadata")
_GEMINI_SEPARATELY_COUNTED_PART_FIELDS: Final = frozenset(
    (
        *_GEMINI_THOUGHT_SIGNATURE_FIELDS,
        *_GEMINI_INLINE_DATA_FIELDS,
        *_GEMINI_FILE_DATA_FIELDS,
        *_GEMINI_MEDIA_RESOLUTION_FIELDS,
        *_GEMINI_VIDEO_METADATA_FIELDS,
    )
)
_GEMINI_RESPONSE_SCHEMA_FIELDS: Final = (
    "responseSchema",
    "response_schema",
    "responseJsonSchema",
    "response_json_schema",
)


@dataclass(frozen=True, slots=True)
class _GeminiCounter:
    model: str
    served_models: tuple[str, ...]
    media_resolutions: tuple[str | None, ...]


@dataclass(frozen=True, slots=True)
class _ResolutionTokens:
    """The most tokens Gemini 3 and newer bill for one image, PDF page or video frame at each media resolution
    level, per https://aistudio.google.com/docs/media-resolution. A level Google does not list for the media holds
    the media's largest count."""

    levels: Mapping[str, int]
    default: str

    def at(self, level: str | None) -> int:
        return self.levels[self.default] if level is None else self.levels.get(level, max(self.levels.values()))


_GEMINI_IMAGE_TOKENS: Final = _ResolutionTokens(
    MappingProxyType({"LOW": 280, "MEDIUM": 560, "HIGH": 1120, "ULTRA_HIGH": 2240}), default="HIGH"
)
_GEMINI_PDF_PAGE_TOKENS: Final = _ResolutionTokens(
    MappingProxyType({"LOW": 280, "MEDIUM": 560, "HIGH": 1120}), default="MEDIUM"
)
_GEMINI_VIDEO_FRAME_TOKENS: Final = _ResolutionTokens(
    MappingProxyType({"LOW": 70, "MEDIUM": 70, "HIGH": 280}), default="LOW"
)
_GEMINI_MEDIA_PART_MARGIN_TOKENS: Final = 64
_GEMINI_VIDEO_FRAME_MARGIN_TOKENS: Final = 32
_GEMINI_PDF_PAGE_MARGIN_TOKENS: Final = 64
_GEMINI_DEFAULT_VIDEO_FPS: Final = 1.0
_GEMINI_PDF_MAX_COUNTED_PAGES: Final = 1000
_GEMINI_IMAGE_MIME_TYPES: Final = frozenset(
    {"image/png", "image/jpeg", "image/jpg", "image/webp", "image/heic", "image/heif"}
)


def _count_gemini_tokens(request_body: Mapping[str, object], counter: _GeminiCounter) -> int | None:
    return _sum_if_all_sized(
        (
            _gemini_function_declaration_tokens(request_body.get("tools"), counter.model),
            _gemini_response_schema_tokens(request_body, counter.model),
            *(_gemini_part_tokens(part, counter) for part in _gemini_body_parts(request_body)),
        )
    )


def _gemini_body_parts(request_body: Mapping[str, object]) -> Iterator[object]:
    system_parts: Final = (_gemini_parts(request_body.get(field)) for field in _GEMINI_SYSTEM_INSTRUCTION_FIELDS)
    return chain(_gemini_parts(request_body.get("contents")), *system_parts)


def gemini_body_has_inline_audio(request_body: Mapping[str, object]) -> bool:
    """Whether a Gemini `generateContent` body carries inline audio anywhere, nested function responses included,
    read from each part's MIME type without decoding the audio."""
    return "contents" in request_body and any(map(_holds_inline_audio, _gemini_body_parts(request_body)))


def _holds_inline_audio(part: object) -> bool:
    fields: Final = as_str_mapping(part)
    if fields is None:
        return False
    inline: Final = _first_mapping(fields, _GEMINI_INLINE_DATA_FIELDS)
    mime: Final = inline.get("mimeType") or inline.get("mime_type")
    nested_parts: Final = _gemini_items(_first_mapping(fields, _GEMINI_FUNCTION_RESPONSE_FIELDS).get("parts"))
    return (isinstance(mime, str) and mime.lower().startswith("audio/")) or any(map(_holds_inline_audio, nested_parts))


def _holds_media(part: object) -> bool:
    fields: Final = as_str_mapping(part)
    if fields is None:
        return False
    nested_parts: Final = _gemini_items(_first_mapping(fields, _GEMINI_FUNCTION_RESPONSE_FIELDS).get("parts"))
    media_fields: Final = (*_GEMINI_INLINE_DATA_FIELDS, *_GEMINI_FILE_DATA_FIELDS)
    return any(field in fields for field in media_fields) or any(map(_holds_media, nested_parts))


def _first_mapping(part: Mapping[str, object], fields: Sequence[str]) -> Mapping[str, object]:
    field: Final = next((field for field in fields if field in part), None)
    value: Final = as_str_mapping(part.get(field)) if field is not None else None
    return MappingProxyType({}) if value is None else value


def _gemini_response_schema_tokens(request_body: Mapping[str, object], model: str) -> int:
    configs: Final = (as_str_mapping(request_body.get(field)) for field in GOOGLE_GENAI_CONFIG_FIELDS)
    return max((_gemini_config_response_schema_tokens(config, model) for config in configs if config), default=0)


def _gemini_config_response_schema_tokens(config: Mapping[str, object], model: str) -> int:
    return sum(_count_text_tokens(model=model, text=config.get(field)) for field in _GEMINI_RESPONSE_SCHEMA_FIELDS)


def _sum_if_all_sized(counts: Sequence[int | None]) -> int | None:
    sized: Final = tuple(count for count in counts if count is not None)
    return sum(sized) if len(sized) == len(counts) else None


def _gemini_items(value: object) -> Sequence[object]:
    if value is None:
        return ()
    items: Final = as_object_list(value)
    return (value,) if items is None else items


def _gemini_parts(contents: object) -> Iterator[object]:
    return chain.from_iterable(map(_gemini_content_parts, _gemini_items(contents)))


def _gemini_content_parts(content: object) -> Sequence[object]:
    fields: Final = as_str_mapping(content)
    if fields is None or "parts" not in fields:
        return (content,)
    return _gemini_items(fields.get("parts"))


def _gemini_function_declaration_tokens(tools: object, model: str) -> int | None:
    entries: Final = tuple(map(as_str_mapping, _gemini_items(tools)))
    if any(entry is None or not entry.keys() <= _GEMINI_FUNCTION_DECLARATION_FIELDS for entry in entries):
        return None
    return _count_text_tokens(model=model, text=tools)


def _gemini_part_tokens(part: object, counter: _GeminiCounter) -> int | None:
    fields: Final = as_str_mapping(part)
    if fields is None:
        return _count_text_tokens(model=counter.model, text=part)
    has_media: Final = any(field in fields for field in (*_GEMINI_INLINE_DATA_FIELDS, *_GEMINI_FILE_DATA_FIELDS))
    text: Final = fields.get("text")
    billed: Final = {
        key: value
        for key, value in fields.items()
        if key not in _GEMINI_SEPARATELY_COUNTED_PART_FIELDS and not (key == "text" and isinstance(text, str))
    }
    return _sum_if_all_sized(
        (
            _gemini_media_tokens(fields, counter) if has_media else 0,
            _count_text_tokens(model=counter.model, text=text) if isinstance(text, str) else 0,
            _gemini_structured_part_tokens(billed, counter) if billed else 0,
            _thought_signature_tokens(fields),
        )
    )


def _thought_signature_tokens(part: Mapping[str, object]) -> int:
    """Gemini bills a returned thought signature as the earlier turn's thinking tokens, held at its decoded byte
    length as an upper bound."""
    signatures: Final = (part.get(field) for field in _GEMINI_THOUGHT_SIGNATURE_FIELDS)
    return sum(len(signature) * 3 // 4 for signature in signatures if isinstance(signature, str))


def _gemini_media_tokens(part: Mapping[str, object], counter: _GeminiCounter) -> int | None:
    """The input tokens of a part's inline or file media. Audio counts by its duration. An image, an inline PDF and
    an inline MP4 or MOV video count at the most Gemini bills them for the part's media resolution, on models that
    take a per-part media resolution, since those bill each image, page and frame up to a fixed count whatever its
    pixels. Anything else stays unsized."""
    inline: Final = _first_mapping(part, _GEMINI_INLINE_DATA_FIELDS)
    media: Final = inline or _first_mapping(part, _GEMINI_FILE_DATA_FIELDS)
    mime: Final = _first_str(media, _GEMINI_MIME_TYPE_FIELDS).lower()
    if mime.startswith("audio/"):
        return _gemini_inline_audio_tokens(part, counter.served_models) if inline else None
    if not all(map(_bills_media_by_resolution, counter.served_models)):
        return None
    level: Final = _part_media_resolution(part, counter)
    data: Final = inline.get("data")
    if mime in _GEMINI_IMAGE_MIME_TYPES:
        return _GEMINI_MEDIA_PART_MARGIN_TOKENS + max(map(_GEMINI_IMAGE_TOKENS.at, level))
    if not isinstance(data, str):
        return None
    if mime == _PDF_MIME_TYPE:
        return _gemini_pdf_tokens(data, max(map(_GEMINI_PDF_PAGE_TOKENS.at, level)))
    if mime.startswith("video/"):
        return _gemini_video_tokens(data, part, max(map(_GEMINI_VIDEO_FRAME_TOKENS.at, level)), counter)
    return None


def _bills_media_by_resolution(model: str) -> bool:
    try:
        name, provider, _, _ = litellm.get_llm_provider(model=model)
    except (litellm.exceptions.BadRequestError, ValueError):
        return False
    return gemini_supports_part_media_resolution(name, provider)


def _gemini_config_media_resolutions(request_body: Mapping[str, object]) -> tuple[str | None, ...]:
    """The media resolution each config name of the body sets for every part, read like a part's own setting."""
    configs: Final = (as_str_mapping(request_body.get(field)) for field in GOOGLE_GENAI_CONFIG_FIELDS)
    values: Final = (_first_value(config, _GEMINI_MEDIA_RESOLUTION_FIELDS) for config in configs if config)
    return tuple(_media_resolution_level(value) for value in values if value is not None)


def _part_media_resolution(part: Mapping[str, object], counter: _GeminiCounter) -> tuple[str | None, ...]:
    """The levels a part may be read at: its own, else those of the body's configs, else Google's default."""
    own: Final = _media_resolution_level(_first_value(part, _GEMINI_MEDIA_RESOLUTION_FIELDS))
    if own is not None:
        return (own,)
    return counter.media_resolutions or (None,)


def _media_resolution_level(value: object) -> str | None:
    fields: Final = as_str_mapping(value)
    level: Final = fields.get("level") if fields is not None else value
    name: Final = str(level).upper().removeprefix("MEDIA_RESOLUTION_")
    return None if level is None or name == "UNSPECIFIED" else name


def _gemini_pdf_tokens(data: str, page_tokens: int) -> int | None:
    """Every page's image at `page_tokens` plus a token per decoded byte of the streams it draws and a page margin,
    since Gemini 4 models bill each page's text with a tokenizer that splits digits and add text of their own per
    page, and reading the streams costs a fraction of extracting the text."""
    pages: Final = inline_pdf_page_stream_bytes(f"{PDF_DATA_URL_PREFIX}{data}", _GEMINI_PDF_MAX_COUNTED_PAGES)
    if pages is None:
        return None
    page_margin: Final = page_tokens + _GEMINI_PDF_PAGE_MARGIN_TOKENS
    return _GEMINI_MEDIA_PART_MARGIN_TOKENS + sum(page_margin + stream_bytes for stream_bytes in pages)


def _gemini_video_tokens(
    data: str, part: Mapping[str, object], frame_tokens: int, counter: _GeminiCounter
) -> int | None:
    """Each frame sampled at the part's frame rate plus the soundtrack for the whole video, since a clip's offsets
    only ever bill less. The soundtrack counts as the text tokens its audio price buys, since the hold prices the
    count at the text rate and Gemini bills a soundtrack at the audio rate."""
    seconds: Final = _mp4_seconds(data)
    fps: Final = _video_fps(_first_value(part, _GEMINI_VIDEO_METADATA_FIELDS))
    if seconds is None or fps is None:
        return None
    frames: Final = max(1, math.ceil(seconds * fps))
    soundtrack: Final = math.ceil(
        seconds * audio_token_rate(counter.served_models, counter.model) * _audio_price_ratio(counter.served_models)
    )
    return _GEMINI_MEDIA_PART_MARGIN_TOKENS + frames * (frame_tokens + _GEMINI_VIDEO_FRAME_MARGIN_TOKENS) + soundtrack


def _audio_price_ratio(served_models: Sequence[str]) -> float:
    """How many times the text input price the audio input price is, the highest among `served_models`, at least 1."""
    return max((_model_audio_price_ratio(model) for model in served_models), default=1.0)


def _model_audio_price_ratio(model: str) -> float:
    try:
        name, provider, _, _ = litellm.get_llm_provider(model=model)
    except (litellm.exceptions.BadRequestError, ValueError):
        return 1.0
    info: Final = lookup_catalog_model_info(name, provider)
    if isinstance(info, ModelInfoLookupMiss):
        return 1.0
    text: Final = info.get("input_cost_per_token")
    audio: Final = info.get("input_cost_per_audio_token")
    if not isinstance(text, float) or not isinstance(audio, float) or text <= 0:
        return 1.0
    return max(1.0, audio / text)


def _mp4_seconds(data: str) -> float | None:
    try:
        content: Final = base64.b64decode(data, validate=True)
    except (ValueError, binascii.Error):
        return None
    return mp4_playback_seconds(content)


def _video_fps(metadata: object) -> float | None:
    fields: Final = as_str_mapping(metadata)
    fps: Final = fields.get("fps") if fields is not None else None
    if fps is None:
        return _GEMINI_DEFAULT_VIDEO_FPS
    if isinstance(fps, bool) or not isinstance(fps, int | float | str):
        return None
    try:
        rate: Final = float(fps)
    except ValueError:
        return None
    return rate if math.isfinite(rate) and rate > 0 else None


def _first_value(fields: Mapping[str, object], names: Sequence[str]) -> object:
    return next((fields[name] for name in names if name in fields), None)


def _first_str(fields: Mapping[str, object], names: Sequence[str]) -> str:
    value: Final = _first_value(fields, names)
    return value if isinstance(value, str) else ""


def _gemini_inline_audio_tokens(part: Mapping[str, object], audio_models: Sequence[str]) -> int | None:
    block: Final = genai_media_part(part)
    if block is None:
        return None
    _, media = split_media_for_tpm((block,))
    audio: Final = tuple(map(_input_audio_data, media))
    if not audio:
        return None
    return _sum_if_all_sized(tuple(audio_duration_tokens(data, audio_models, None) if data else None for data in audio))


def _input_audio_data(block: Mapping[str, object]) -> str | None:
    audio: Final = as_str_mapping(block.get("input_audio")) if block.get("type") == "input_audio" else None
    data: Final = audio.get("data") if audio is not None else None
    return data if isinstance(data, str) else None


def _gemini_structured_part_tokens(part: Mapping[str, object], counter: _GeminiCounter) -> int | None:
    response_field: Final = next((field for field in _GEMINI_FUNCTION_RESPONSE_FIELDS if field in part), None)
    response: Final = as_str_mapping(part.get(response_field)) if response_field is not None else None
    if response_field is None or response is None:
        return _count_text_tokens(model=counter.model, text=dict(part))
    response_without_parts: Final = {key: value for key, value in response.items() if key != "parts"}
    return _sum_if_all_sized(
        (
            _count_text_tokens(model=counter.model, text={**part, response_field: response_without_parts}),
            *(_gemini_part_tokens(nested, counter) for nested in _gemini_items(response.get("parts"))),
        )
    )
