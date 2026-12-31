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
import json
import re
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import partial
from itertools import chain
from types import MappingProxyType
from typing import TYPE_CHECKING, Final

import tiktoken
from pydantic import TypeAdapter

import litellm
from litellm._logging import verbose_proxy_logger
from litellm.constants import (
    BUDGET_HOLD_MAX_PDF_WORK,
    DEFAULT_IMAGE_TOKEN_COUNT,
    OPENAI_CHAT_PDF_FILE_TOKENS,
    PDF_DATA_URL_PREFIX,
)
from litellm.google_genai.adapters.transformation import (
    GOOGLE_GENAI_CONFIG_FIELDS,
    genai_media_part,
    generate_content_body_to_completion,
)
from litellm.litellm_core_utils.audio_utils.utils import audio_duration_tokens
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping
from litellm.litellm_core_utils.deployment_pricing import (
    deployment_backend_models,
    deployment_pricing_models,
    str_keyed,
)
from litellm.litellm_core_utils.prompt_templates.tpm_media_utils import split_media_for_tpm
from litellm.litellm_core_utils.token_counter import (
    UTF8_BYTE_ENCODING,
    PdfCountBudgetExceeded,
    calculate_img_tokens,
    count_pdf_file_tokens,
    deployment_openai_model,
    estimate_image_tokens,
    is_openai_model,
    max_input_tokens,
    messages_contain_input_audio_content_blocks,
    pdf_count_budget,
    pdf_page_pricing,
    reads_pdf_pages,
    unresolved_tokenizer_model,
)
from litellm.responses.litellm_completion_transformation.compaction_items import (
    billable_input_since_newest_compaction,
    holds_compaction_summary,
)
from litellm.responses.litellm_completion_transformation.transformation import (
    TOOL_CALL_OUTPUT_ITEM_TYPES,
    decode_responses_media,
    tool_output_to_chat_content,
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
from litellm.types.utils import LlmProviders, SelectTokenizerResponse
from litellm.utils import ProviderConfigManager, huggingface_tokenizer_kind, huggingface_tokenizer_loaded

if TYPE_CHECKING:
    from litellm.router import Router

TOKENIZE_OFF_EVENT_LOOP_MIN_CHARS: Final = 30_000

_PDF_MIME_TYPE: Final = "application/pdf"

_OPENAI_PREFIX: Final = "openai/"

REQUEST_BODY_FIELDS: Final = TypeAdapter(Mapping[str, object])

_OWN_HUGGINGFACE_TOKENIZERS: Final = frozenset({"cohere", "deepseek", "llama2", "llama3"})


@dataclass(frozen=True, slots=True)
class _Counting:
    custom_tokenizer: SelectTokenizerResponse | None = None
    use_default_image_token_count: bool = False
    max_pdf_work: int = BUDGET_HOLD_MAX_PDF_WORK


_ESTIMATE: Final = _Counting()

_UTF8_BYTE_BOUND: Final = _Counting(
    custom_tokenizer={"type": "openai_tokenizer", "tokenizer": UTF8_BYTE_ENCODING},
    use_default_image_token_count=True,
)

_UNREAD_INPUT_FIELDS: Final = MappingProxyType(
    {
        "messages": ("system", "response_format", "output_format", "output_config"),
        "input": ("instructions", "tools", "text"),
    }
)

_INPUT_SIZE_FIELDS: Final = tuple(
    dict.fromkeys(
        (
            "messages",
            "prompt",
            "input",
            "query",
            "documents",
            "tools",
            "tool_choice",
            "contents",
            "system",
            "instructions",
            "systemInstruction",
            "system_instruction",
            "toolConfig",
            "tool_config",
            *GOOGLE_GENAI_CONFIG_FIELDS,
            *chain.from_iterable(_UNREAD_INPUT_FIELDS.values()),
        )
    )
)


def _approximate_input_size(request_body: Mapping[str, object]) -> int:
    """Length of the request's input text, a cheap stand-in for tokenizing cost.

    Every field count_input_tokens_for_model hands the tokenizer is sized here,
    and rendering rather than walking keeps mapping keys in the total, which a
    tool schema's property names are."""
    return sum(len(str(request_body.get(field, ""))) for field in _INPUT_SIZE_FIELDS)


def _carries_a_pdf(request_body: Mapping[str, object]) -> bool:
    return any(_PDF_MIME_TYPE in str(request_body.get(field, "")).lower() for field in _INPUT_SIZE_FIELDS)


def _counts_on_event_loop(request_body: Mapping[str, object]) -> bool:
    """Whether counting is cheap enough for the event loop: short input text and no PDF, whose page parsing time
    no input size bounds."""
    return _approximate_input_size(request_body) < TOKENIZE_OFF_EVENT_LOOP_MIN_CHARS and not _carries_a_pdf(
        request_body
    )


async def reads_a_pdf_past_its_work_limit(
    request_body: Mapping[str, object], models: Sequence[str], served_models: Sequence[str] = ()
) -> bool:
    """Whether counting `request_body` for any of `models` stops at an inline PDF whose text takes more work to read
    than `BUDGET_HOLD_MAX_PDF_WORK`."""
    if not models or not _carries_a_pdf(request_body):
        return False
    return await asyncio.to_thread(_reads_a_pdf_past_its_work_limit, request_body, models, served_models)


def _reads_a_pdf_past_its_work_limit(
    request_body: Mapping[str, object], models: Sequence[str], served_models: Sequence[str]
) -> bool:
    counts: Final = (
        _input_tokens_or_past_pdf_work_limit(request_body, model, served_models, _ESTIMATE) for model in models
    )
    return any(isinstance(counted, PdfCountBudgetExceeded) for counted in counts)


async def count_input_tokens(
    request_body: Mapping[str, object],
    raw_body: bytes | None,
    models: Sequence[str],
    served_models: Sequence[str] = (),
) -> Mapping[str, int]:
    """Input-token count per model, sharing one native count across models that
    select the same tokenizer. Inline Gemini audio and Responses images count at the highest rate of
    `served_models`, the models routing can send them to, and the counted model."""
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
    request_body: Mapping[str, object],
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
    request_body: Mapping[str, object],
    models: Sequence[str],
    served_models: Sequence[str] = (),
    counting: _Counting = _ESTIMATE,
) -> Mapping[str, int]:
    return MappingProxyType(
        {
            model: tokens
            for model in models
            if (
                tokens := count_input_tokens_for_model(
                    request_body=request_body, model=model, served_models=served_models, counting=counting
                )
            )
            is not None
        }
    )


async def count_input_token_bounds(
    request_body: Mapping[str, object],
    models: Sequence[str],
    served_models: Sequence[str] = (),
) -> Mapping[str, int]:
    """Input tokens per model at one token per UTF-8 byte of text, the most any byte-level tokenizer splits the text
    into, with images at their default count and the fields `count_unread_input_tokens` reads included, or no model at
    all when those fields cannot be counted."""
    if not models:
        return MappingProxyType({})
    count: Final = partial(_count_input_token_bounds, request_body=request_body, models=models)
    if _counts_on_event_loop(request_body):
        return count(served_models=served_models)
    return await asyncio.to_thread(count, served_models=served_models)


def _count_input_token_bounds(
    request_body: Mapping[str, object], models: Sequence[str], served_models: Sequence[str]
) -> Mapping[str, int]:
    unread: Final = _count_unread_input_tokens(
        request_body=request_body, models=models[:1], served_models=served_models, counting=_UTF8_BYTE_BOUND
    )
    if None in unread.values():
        return MappingProxyType({})
    unread_tokens: Final = sum(filter(None, unread.values()))
    bounds: Final = _count_input_tokens_for_models(
        request_body=dict(request_body), models=models, served_models=served_models, counting=_UTF8_BYTE_BOUND
    )
    return MappingProxyType({model: tokens + unread_tokens for model, tokens in bounds.items()})


async def count_prompts_as_text(request_body: Mapping[str, object], models: Sequence[str]) -> Mapping[str, int]:
    """Each model's count of the request's prompt fields as plain text, a PDF as its base64 text the way a Responses
    count read every PDF before it read their pages, with no PDF opened."""
    count: Final = partial(_count_prompts_as_text, request_body=request_body, models=models)
    if _counts_on_event_loop(request_body):
        return count()
    return await asyncio.to_thread(count)


def _count_prompts_as_text(request_body: Mapping[str, object], models: Sequence[str]) -> Mapping[str, int]:
    prompt: Final = tuple(request_body[field] for field in chain.from_iterable(_PROMPT_FIELDS) if field in request_body)
    return MappingProxyType({model: _count_text_tokens(model=model, text=prompt) for model in models})


async def count_unread_input_tokens(
    request_body: Mapping[str, object], models: Sequence[str], served_models: Sequence[str] = ()
) -> Mapping[str, int | None]:
    """Input tokens per model in the billed fields `count_input_tokens_for_model` skips: an Anthropic Messages `system`,
    a response schema, a Responses `instructions` and `tools`, and every prompt field after the first it reads, such as
    a Responses `input` beside a `prompt` template, which counts its images and PDFs as Responses input does. A model
    is None when those fields cannot be counted for it, as with a PDF past its work limit."""
    count: Final = partial(
        _count_unread_input_tokens,
        request_body=request_body,
        models=models,
        served_models=served_models,
        counting=_ESTIMATE,
    )
    if _counts_on_event_loop(request_body):
        return count()
    return await asyncio.to_thread(count)


def _count_unread_input_tokens(
    request_body: Mapping[str, object], models: Sequence[str], served_models: Sequence[str], counting: _Counting
) -> Mapping[str, int | None]:
    unread: Final = _unread_fields(request_body)
    if not unread:
        return MappingProxyType({})
    return MappingProxyType(
        {model: _unread_tokens_for_model(unread, model, served_models, counting) for model in models}
    )


def _unread_tokens_for_model(
    unread: Mapping[str, object], model: str, served_models: Sequence[str], counting: _Counting
) -> int | None:
    text: Final = tuple(value for field, value in unread.items() if field != "input")
    text_tokens: Final = (
        count_input_tokens_for_model(request_body={"prompt": text}, model=model, counting=counting) if text else 0
    )
    input_tokens: Final = (
        count_input_tokens_for_model(
            request_body={"input": unread["input"]}, model=model, served_models=served_models, counting=counting
        )
        if "input" in unread
        else 0
    )
    return None if text_tokens is None or input_tokens is None else text_tokens + input_tokens


_PROMPT_FIELDS: Final = (("messages",), ("prompt",), ("input",), ("query", "documents"), ("contents",))


def _unread_fields(request_body: Mapping[str, object]) -> Mapping[str, object]:
    present: Final = tuple(fields for fields in _PROMPT_FIELDS if not request_body.keys().isdisjoint(fields))
    beside: Final = chain.from_iterable(_UNREAD_INPUT_FIELDS.get(fields[0], ()) for fields in present)
    unread: Final = (*beside, *chain.from_iterable(present[1:]))
    return MappingProxyType({field: request_body[field] for field in unread if field in request_body})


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


def models_held_for(model: str, llm_router: Router | None, team_id: str | None) -> tuple[str, ...]:
    """The names to bound a request for `model` from `team_id` at one token per UTF-8 byte with, one per deployment
    whose name in `models_counted_for` counts with a tokenizer that only stands in for the serving model's own, so a
    long prompt can bill several times that count. That is any deployment serving a model tiktoken does not encode,
    bar a Cohere, DeepSeek or Llama name served by a model whose name selects the same tokenizer, once it has loaded,
    since offline mode or a failed load counts those names with tiktoken. An Azure OpenAI deployment serves its `base_model`, since `azure/<name>` names the deployment, so
    one without a `base_model` keeps its count. A deployment counted under an OpenAI name is bounded under the name of
    the model it serves, since `token_counter` keeps an OpenAI name's own encoding."""
    deployments: Final = _routed_deployments(model, llm_router, team_id) if llm_router else ()
    names: Final = tuple(map(partial(_held_name, model), deployments)) if deployments else (_unrouted_held_name(model),)
    return tuple(dict.fromkeys(filter(None, names)))


def deployment_count_names(model: str, deployment: object) -> tuple[str, str | None]:
    """The name `models_counted_for` counts a request for `model` on `deployment` with, and the name
    `models_held_for` bounds it with, if any."""
    return _counted_name(model, deployment), _held_name(model, deployment)


def _held_name(model: str, deployment: object) -> str | None:
    counted: Final = _counted_name(model, deployment)
    if _served_provider(deployment) in _OPENAI_TOKENIZED_PROVIDERS:
        base_model: Final = next(iter(deployment_pricing_models(deployment)[:-1]), None)
        return None if base_model is None else _held_served_name(base_model, counted)
    served: Final = next(iter(deployment_pricing_models(deployment)), None)
    return _unrouted_held_name(counted) if served is None else _held_served_name(served, counted)


def _held_served_name(served: str, counted: str) -> str | None:
    if _encoded_by_tiktoken(served) or _counted_with_own_tokenizer(counted, served):
        return None
    return served if is_openai_model(counted) else counted


def _unrouted_held_name(model: str) -> str | None:
    return None if _encoded_by_tiktoken(model) or _counted_with_own_tokenizer(model, model) else model


def _encoded_by_tiktoken(model: str) -> bool:
    name: Final = _tiktoken_model_name(model)
    return is_openai_model(model) or is_openai_model(name) or _tiktoken_model_encoding(name) is not None


_OPENAI_VENDOR_PREFIX: Final = re.compile(r"^(?:(?:[\w-]+\.)+(?=gpt-|o\d)|databricks-|openai-)")


def _tiktoken_model_name(model: str) -> str:
    name: Final = model.rsplit("/", 1)[-1]
    fine_tuned_base: Final = name.split(":")[1] if name.startswith("ft:") else name.replace(":", "-")
    return _OPENAI_VENDOR_PREFIX.sub("", fine_tuned_base, count=1)


def _tiktoken_model_encoding(model: str) -> str | None:
    try:
        return tiktoken.encoding_name_for_model(model)
    except KeyError:
        return None


def _counted_with_own_tokenizer(counted: str, served: str) -> bool:
    kind: Final = huggingface_tokenizer_kind(counted)
    return (
        litellm.disable_hf_tokenizer_download is not True
        and kind in _OWN_HUGGINGFACE_TOKENIZERS
        and kind == huggingface_tokenizer_kind(served)
        and huggingface_tokenizer_loaded(counted)
    )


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
    return _served_provider(deployment) == "openai"


_OPENAI_TOKENIZED_PROVIDERS: Final = frozenset({"azure", "azure_text"})


def _served_provider(deployment: object) -> str | None:
    params: Final = str_keyed(str_keyed(deployment).get("litellm_params"))
    model: Final = params.get("model")
    provider: Final = params.get("custom_llm_provider")
    if not isinstance(model, str):
        return None
    try:
        _, served_provider, _, _ = litellm.get_llm_provider(
            model=model, custom_llm_provider=provider if isinstance(provider, str) else None
        )
    except litellm.exceptions.BadRequestError:
        return None
    return served_provider


def _as_object(value: object) -> object:
    return value


def count_input_tokens_for_model(
    request_body: Mapping[str, object],
    model: str,
    served_models: Sequence[str] = (),
    counting: _Counting = _ESTIMATE,
) -> int | None:
    counted: Final = _input_tokens_or_past_pdf_work_limit(request_body, model, served_models, counting)
    return None if isinstance(counted, PdfCountBudgetExceeded) else counted


def _input_tokens_or_past_pdf_work_limit(
    request_body: Mapping[str, object], model: str, served_models: Sequence[str], counting: _Counting
) -> int | PdfCountBudgetExceeded | None:
    try:
        return _input_tokens_for_model(dict(request_body), model, served_models, counting)
    except PdfCountBudgetExceeded as past_work_limit:
        return past_work_limit
    except Exception:
        verbose_proxy_logger.debug("Unable to count input tokens for budget reservation", exc_info=True)
    return None


def _input_tokens_for_model(
    request_body: dict,
    model: str,
    served_models: Sequence[str],
    counting: _Counting,
) -> int | None:
    tokenizer: Final = counting.custom_tokenizer
    with pdf_count_budget(counting.max_pdf_work):
        if "messages" in request_body:
            messages: Final = _as_object(request_body.get("messages"))
            try:
                counted: Final = litellm.token_counter(
                    model=model,
                    custom_tokenizer=tokenizer,
                    messages=request_body.get("messages") or (),
                    tools=request_body.get("tools"),
                    tool_choice=request_body.get("tool_choice"),
                    use_default_image_token_count=counting.use_default_image_token_count,
                )
            except ValueError:
                return _count_text_tokens(model=model, text=messages, custom_tokenizer=tokenizer)
            # this reservation prices audio tokens at the text rate, so audio keeps the larger serialized reservation
            if messages_contain_input_audio_content_blocks(messages):
                return max(counted, _count_text_tokens(model=model, text=messages, custom_tokenizer=tokenizer))
            return counted
        if "prompt" in request_body:
            return _count_text_tokens(model=model, text=request_body.get("prompt"), custom_tokenizer=tokenizer)
        if "input" in request_body:
            value: Final = billable_input_since_newest_compaction(request_body.get("input"))
            try:
                return _count_responses_input_tokens(
                    model=model, value=value, served_models=served_models, counting=counting
                )
            except PdfCountBudgetExceeded:
                as_text: Final = _count_text_tokens(model=model, text=value, custom_tokenizer=tokenizer)
                window: Final = max_input_tokens(model)
                if window is not None and as_text > window:
                    return as_text
                raise
        if "query" in request_body or "documents" in request_body:
            query_tokens: Final = _count_text_tokens(
                model=model, text=request_body.get("query"), custom_tokenizer=tokenizer
            )
            document_tokens: Final = _count_text_tokens(
                model=model, text=request_body.get("documents"), custom_tokenizer=tokenizer
            )
            return query_tokens + document_tokens
        if "contents" in request_body:
            return _count_contents_tokens(
                request_body=REQUEST_BODY_FIELDS.validate_python(request_body),
                model=model,
                served_models=served_models,
                counting=counting,
            )
    return None


def _count_responses_input_tokens(model: str, value: object, served_models: Sequence[str], counting: _Counting) -> int:
    text_tokens: Final = _count_text_tokens(
        model=model, text=_without_media(value), custom_tokenizer=counting.custom_tokenizer
    )
    parts: Final = tuple(_responses_parts(value))
    image_tokens: Final = sum(
        _input_image_tokens(part, (model, *served_models), counting)
        for part in parts
        if _is_input_image(part) and not _inline_pdf(part)
    )
    pdf_tokens: Final = sum(
        _inline_pdf_tokens(model, pdf, served_models, counting) for pdf in map(_inline_pdf, parts) if pdf
    )
    return text_tokens + image_tokens + pdf_tokens


def _inline_pdf_tokens(model: str, pdf: Mapping[str, object], served_models: Sequence[str], counting: _Counting) -> int:
    """The inline PDF's count, or the PDF counted as text where its pages cannot be read, as a Responses hold counted
    every PDF before it read them, so an unreadable one never holds less than that."""
    counted: Final = count_pdf_file_tokens(
        model=model, file_value=pdf, custom_tokenizer=counting.custom_tokenizer, media_models=(model, *served_models)
    )
    return (
        counted
        if counted is not None
        else _count_text_tokens(model=model, text=pdf, custom_tokenizer=counting.custom_tokenizer)
    )


def _input_image_tokens(part: Mapping[str, object], models: Sequence[str], counting: _Counting) -> int:
    if counting.use_default_image_token_count:
        return DEFAULT_IMAGE_TOKEN_COUNT
    image: Final = _forwarded_image(part)
    url: Final = image.get("url")
    data: Final = url if isinstance(url, str) else ""
    detail: Final = image.get("detail")
    generic_tokens: Final = calculate_img_tokens(data=data, mode="low" if detail == "low" else "auto")
    model_tokens: Final = estimate_image_tokens(models, data, detail if isinstance(detail, str) else "auto")
    return max(generic_tokens or DEFAULT_IMAGE_TOKEN_COUNT, model_tokens, _gemini_image_tokens(models, detail))


_GEMINI_MAJOR_VERSION: Final = re.compile(r"(?<![a-z0-9])gemini-(\d+)")

_GEMINI_IMAGE_TOKENS: Final = 1120

_GEMINI_ULTRA_HIGH_IMAGE_TOKENS: Final = 2240


def _gemini_image_tokens(models: Sequence[str], detail: object) -> int:
    """What Gemini 3 and later bill for one image at the media resolution `detail` asks for, the default high one
    whatever its size, or 0 when no model in `models` is one of them."""
    if not any(map(_bills_gemini_image_tokens, models)):
        return 0
    return _GEMINI_ULTRA_HIGH_IMAGE_TOKENS if detail == "ultra_high" else _GEMINI_IMAGE_TOKENS


def _bills_gemini_image_tokens(model: str) -> bool:
    version: Final = _GEMINI_MAJOR_VERSION.search(model.lower())
    return version is not None and int(version.group(1)) >= 3


_RESPONSES_PART_FIELDS: Final = ("content", "output")

_RESPONSES_IMAGE_TYPES: Final = frozenset({"input_image", "image_url", "computer_screenshot"})


def _responses_parts(items: object) -> Iterator[Mapping[str, object]]:
    values: Final = chain.from_iterable(map(_part_fields, _as_list(items)))
    return (str_keyed(part) for part in chain.from_iterable(map(_parts, values)))


def _part_fields(item: object) -> tuple[object, ...]:
    fields: Final = str_keyed(item)
    return tuple(fields.get(field) for field in _RESPONSES_PART_FIELDS)


def _parts(value: object) -> Sequence[object]:
    return (value,) if str_keyed(value) else _as_list(value)


def _without_media(value: object) -> object:
    items: Final = _as_list(value)
    return tuple(map(_item_without_media, items)) if isinstance(value, list) else value


def _item_without_media(item: object) -> object:
    forwarded: Final = _as_forwarded(item)
    fields: Final = str_keyed(forwarded)
    stripped: Final = {
        field: _without_media_parts(fields[field]) for field in _RESPONSES_PART_FIELDS if field in fields
    }
    return {**fields, **stripped} if stripped else forwarded


def _as_forwarded(item: object) -> object:
    fields: Final = str_keyed(item)
    item_type: Final = fields.get("type")
    output: Final = fields.get("output")
    is_tool_output: Final = isinstance(item_type, str) and item_type in TOOL_CALL_OUTPUT_ITEM_TYPES
    if not is_tool_output or output is None or isinstance(output, str):
        return item
    try:
        sent: Final = tool_output_to_chat_content(output)
    except litellm.BadRequestError:
        return item
    return {**fields, "output": sent} if isinstance(sent, str) else item


def _without_media_parts(value: object) -> object:
    parts: Final = _as_list(value)
    if not isinstance(value, list):
        return None if _is_media(str_keyed(value)) else value
    return tuple(part for part in parts if not _is_media(str_keyed(part)))


def _is_media(part: Mapping[str, object]) -> bool:
    if _forwarded_pdf_file(part) is not None:
        return True
    url: Final = _forwarded_image_url(part) if _is_input_image(part) else None
    return url is not None and (not url.startswith("data:") or url.startswith(("data:image/", PDF_DATA_URL_PREFIX)))


def _inline_pdf(part: Mapping[str, object]) -> Mapping[str, object] | None:
    pdf_file: Final = _forwarded_pdf_file(part)
    if pdf_file is not None:
        return pdf_file
    url: Final = _forwarded_image_url(part) if _is_input_image(part) else None
    return {"file_data": url} if url is not None and url.startswith(PDF_DATA_URL_PREFIX) else None


def _forwarded_pdf_file(part: Mapping[str, object]) -> Mapping[str, object] | None:
    forwarded: Final = str_keyed(_forwarded_media(part))
    if forwarded.get("type") != "file":
        return None
    file: Final = str_keyed(forwarded.get("file"))
    file_data: Final = file.get("file_data")
    return file if isinstance(file_data, str) and file_data.startswith(PDF_DATA_URL_PREFIX) else None


def _forwarded_image(part: Mapping[str, object]) -> Mapping[str, object]:
    source: Final = str_keyed(_forwarded_media(part)).get("image_url")
    return {"url": source} if isinstance(source, str) else str_keyed(source)


def _forwarded_image_url(part: Mapping[str, object]) -> str | None:
    url: Final = _forwarded_image(part).get("url")
    return url if isinstance(url, str) else None


def _forwarded_media(part: Mapping[str, object]) -> object:
    try:
        return decode_responses_media(part)
    except litellm.BadRequestError:
        return None


def _is_input_image(part: Mapping[str, object]) -> bool:
    part_type: Final = part.get("type")
    return isinstance(part_type, str) and part_type in _RESPONSES_IMAGE_TYPES


def _count_contents_tokens(
    request_body: Mapping[str, object], model: str, served_models: Sequence[str], counting: _Counting
) -> int | None:
    adapter_served: Final = frozenset(map(_completion_adapter_serves, served_models or (model,)))
    if adapter_served == frozenset({True}):
        return _count_adapted_gemini_tokens(request_body=request_body, model=model, counting=counting)
    gemini_tokens: Final = _count_gemini_tokens(
        request_body=request_body,
        counter=_GeminiCounter(
            model=model, audio_models=tuple(served_models) or (model,), custom_tokenizer=counting.custom_tokenizer
        ),
    )
    if True not in adapter_served:
        return gemini_tokens
    adapted_tokens: Final = _count_adapted_gemini_tokens(request_body=request_body, model=model, counting=counting)
    return max(gemini_tokens, adapted_tokens) if gemini_tokens is not None and adapted_tokens is not None else None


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


def _count_adapted_gemini_tokens(request_body: Mapping[str, object], model: str, counting: _Counting) -> int | None:
    completion: Final = generate_content_body_to_completion(body=request_body, model=model)
    if completion is None:
        return None
    messages: Final = completion.get("messages")
    if not all(map(_sized_by_chat_counter, _content_parts(messages))):
        return None
    return _sum_if_all_sized(
        (
            _input_tokens_for_model(dict(completion), model, (), counting),
            _count_text_tokens(
                model=model, text=completion.get("response_format"), custom_tokenizer=counting.custom_tokenizer
            ),
            openai_chat_pdf_file_tokens(model, inline_pdf_file_count(messages)),
        )
    )


def _sized_by_chat_counter(part: Mapping[str, object]) -> bool:
    if part.get("type") == "image_url":
        url: Final = str_keyed(part.get("image_url")).get("url")
        return isinstance(url, str) and url.startswith("data:image/")
    return part.get("type") == "text" or _is_inline_pdf_file(part)


def _count_text_tokens(model: str, text: object, custom_tokenizer: SelectTokenizerResponse | None = None) -> int:
    if text is None:
        return 0

    token_count = 0
    stack: Final = [text]
    while stack:
        item = stack.pop()
        if item is None:
            continue
        if isinstance(item, (list, tuple)):
            stack.extend(item)
            continue
        if isinstance(item, dict):
            token_count += litellm.token_counter(
                model=model, custom_tokenizer=custom_tokenizer, text=json.dumps(item, ensure_ascii=False)
            )
            continue
        token_count += litellm.token_counter(model=model, custom_tokenizer=custom_tokenizer, text=str(item))
    return token_count


_GEMINI_SYSTEM_INSTRUCTION_FIELDS: Final = ("systemInstruction", "system_instruction")
_GEMINI_FUNCTION_DECLARATION_FIELDS: Final = frozenset({"functionDeclarations", "function_declarations"})
_GEMINI_INLINE_DATA_FIELDS: Final = ("inlineData", "inline_data")
_GEMINI_FILE_DATA_FIELDS: Final = ("fileData", "file_data")
_GEMINI_FUNCTION_RESPONSE_FIELDS: Final = ("functionResponse", "function_response")
_GEMINI_THOUGHT_SIGNATURE_FIELDS: Final = ("thoughtSignature", "thought_signature")
_GEMINI_SEPARATELY_COUNTED_PART_FIELDS: Final = frozenset(
    (*_GEMINI_THOUGHT_SIGNATURE_FIELDS, *_GEMINI_INLINE_DATA_FIELDS)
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
    audio_models: tuple[str, ...]
    custom_tokenizer: SelectTokenizerResponse | None = None


def _count_gemini_tokens(request_body: Mapping[str, object], counter: _GeminiCounter) -> int | None:
    return _sum_if_all_sized(
        (
            _gemini_function_declaration_tokens(request_body.get("tools"), counter),
            _gemini_response_schema_tokens(request_body, counter),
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


def _first_mapping(part: Mapping[str, object], fields: Sequence[str]) -> Mapping[str, object]:
    field: Final = next((field for field in fields if field in part), None)
    value: Final = as_str_mapping(part.get(field)) if field is not None else None
    return MappingProxyType({}) if value is None else value


def _gemini_response_schema_tokens(request_body: Mapping[str, object], counter: _GeminiCounter) -> int:
    configs: Final = (as_str_mapping(request_body.get(field)) for field in GOOGLE_GENAI_CONFIG_FIELDS)
    return max((_gemini_config_response_schema_tokens(config, counter) for config in configs if config), default=0)


def _gemini_config_response_schema_tokens(config: Mapping[str, object], counter: _GeminiCounter) -> int:
    return sum(_gemini_text_tokens(config.get(field), counter) for field in _GEMINI_RESPONSE_SCHEMA_FIELDS)


def _gemini_text_tokens(text: object, counter: _GeminiCounter) -> int:
    return _count_text_tokens(model=counter.model, text=text, custom_tokenizer=counter.custom_tokenizer)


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


def _gemini_function_declaration_tokens(tools: object, counter: _GeminiCounter) -> int | None:
    entries: Final = tuple(map(as_str_mapping, _gemini_items(tools)))
    if any(entry is None or not entry.keys() <= _GEMINI_FUNCTION_DECLARATION_FIELDS for entry in entries):
        return None
    return _gemini_text_tokens(tools, counter)


def _gemini_part_tokens(part: object, counter: _GeminiCounter) -> int | None:
    fields: Final = as_str_mapping(part)
    if fields is None:
        return _gemini_text_tokens(part, counter)
    if any(field in fields for field in _GEMINI_FILE_DATA_FIELDS):
        return None
    has_inline_data: Final = any(field in fields for field in _GEMINI_INLINE_DATA_FIELDS)
    text: Final = fields.get("text")
    billed: Final = {
        key: value
        for key, value in fields.items()
        if key not in _GEMINI_SEPARATELY_COUNTED_PART_FIELDS and not (key == "text" and isinstance(text, str))
    }
    return _sum_if_all_sized(
        (
            _gemini_inline_audio_tokens(fields, counter.audio_models) if has_inline_data else 0,
            _gemini_text_tokens(text, counter) if isinstance(text, str) else 0,
            _gemini_structured_part_tokens(billed, counter) if billed else 0,
            _thought_signature_tokens(fields),
        )
    )


def _thought_signature_tokens(part: Mapping[str, object]) -> int:
    """Gemini bills a returned thought signature as the earlier turn's thinking tokens, held at its decoded byte
    length as an upper bound."""
    signatures: Final = (part.get(field) for field in _GEMINI_THOUGHT_SIGNATURE_FIELDS)
    return sum(len(signature) * 3 // 4 for signature in signatures if isinstance(signature, str))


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
        return _gemini_text_tokens(dict(part), counter)
    response_without_parts: Final = {key: value for key, value in response.items() if key != "parts"}
    return _sum_if_all_sized(
        (
            _gemini_text_tokens({**part, response_field: response_without_parts}, counter),
            *(_gemini_part_tokens(nested, counter) for nested in _gemini_items(response.get("parts"))),
        )
    )
