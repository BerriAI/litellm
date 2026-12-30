import asyncio
import contextvars
import functools
import io
import json
import tempfile
import threading
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Literal, TypeAlias, TypeVar

from pydantic import TypeAdapter
from typing_extensions import TypeVarTuple, Unpack

import litellm
from litellm._logging import verbose_proxy_logger
from litellm.batches.batch_utils import (
    batch_row_counter,
    estimate_batch_entry_tokens,
    estimate_batch_size_tokens,
    iter_batch_input_lines,
)
from litellm.constants import DEFAULT_IMAGE_TOKEN_COUNT
from litellm.litellm_core_utils.batch_utils import replace_model_in_jsonl, should_replace_model_in_jsonl
from litellm.litellm_core_utils.core_helpers import decoded_json_object
from litellm.litellm_core_utils.prompt_templates.file_id_utils import extract_file_data
from litellm.litellm_core_utils.token_counter import batch_entry_contains_input_audio_content_blocks
from litellm.models.managed_files import BatchInputFileSummary, BatchInputRowGroup
from litellm.proxy.hooks.parallel_request_limiter_v3 import get_output_candidate_count
from litellm.types.llms.openai import BatchInputFormat, CreateFileRequest, FileTypes
from litellm.types.utils import LlmProviders, LlmProvidersSet
from litellm.utils import ProviderConfigManager

if TYPE_CHECKING:
    from litellm.router import Router

_DECODED_JSON: Final = TypeAdapter(object)
_BATCH_BODY_ADAPTER: Final = TypeAdapter(dict[str, object])
_JSON_LIST: Final = TypeAdapter(list[object])
_OUTPUT_CAP_FIELDS: Final = ("max_tokens", "max_completion_tokens", "max_output_tokens")
MAX_BATCH_ROW_MODELS: Final = 1000
MAX_BATCH_ROW_MODEL_CHARS: Final = 512
_UPLOAD_COUNT_THREADS: Final = 2
_UPLOAD_COUNTER: Final = ThreadPoolExecutor(
    max_workers=_UPLOAD_COUNT_THREADS, thread_name_prefix="litellm-batch-upload-count"
)
_UPLOAD_COUNT_SLOTS: Final = threading.BoundedSemaphore(_UPLOAD_COUNT_THREADS)
_UPLOAD_ESTIMATOR: Final = ThreadPoolExecutor(
    max_workers=_UPLOAD_COUNT_THREADS, thread_name_prefix="litellm-batch-upload-estimate"
)
_BATCH_CREATE_COUNTER: Final = ThreadPoolExecutor(max_workers=2, thread_name_prefix="litellm-batch-create-count")

_Args = TypeVarTuple("_Args")
_R = TypeVar("_R")


async def _run_on(pool: ThreadPoolExecutor, count: Callable[[Unpack[_Args]], _R], *args: Unpack[_Args]) -> _R:
    return await asyncio.get_running_loop().run_in_executor(
        pool, functools.partial(contextvars.copy_context().run, count, *args)
    )


async def run_upload_count(
    count: Callable[[Unpack[_Args]], _R | None],
    estimate: Callable[[Unpack[_Args]], _R | None],
    *args: Unpack[_Args],
) -> _R | None:
    """Count an uploaded batch file off the default executor, whose threads every completion call waits for, and off
    the batch-create threads, so a batch create never queues behind a large upload.

    The file has already reached the provider, so a count that fails leaves it uncounted, held to the size estimate or
    a read at batch create, instead of failing an upload the provider kept. An upload that arrives while every count
    thread is busy is estimated from its rows on threads of its own instead, so no upload waits behind another one's
    count.
    """
    exact: Final = _UPLOAD_COUNT_SLOTS.acquire(blocking=False)
    if not exact:
        verbose_proxy_logger.info("Every batch upload count thread is busy, so this upload is estimated from its rows")
    try:
        return await (_run_on(_UPLOAD_COUNTER, count, *args) if exact else _run_on(_UPLOAD_ESTIMATOR, estimate, *args))
    except Exception as e:  # noqa: BLE001  # a failed count must not fail an upload the provider already stored
        verbose_proxy_logger.warning("Could not count the uploaded batch file, so it is left uncounted: %s", e)
        return None
    finally:
        if exact:
            _UPLOAD_COUNT_SLOTS.release()


async def run_batch_create_count(count: Callable[[Unpack[_Args]], _R], *args: Unpack[_Args]) -> _R:
    return await _run_on(_BATCH_CREATE_COUNTER, count, *args)


@dataclass(frozen=True, slots=True)
class _CountedRow:
    row_model: str | None
    input_tokens: int
    capped_output_tokens: int
    uncapped_outputs: int


@dataclass(frozen=True, slots=True)
class _Tally:
    request_count: int = 0
    input_tokens: int = 0
    capped_output_tokens: int = 0
    uncapped_outputs: int = 0

    def plus(self, row: _CountedRow) -> "_Tally":
        return _Tally(
            request_count=self.request_count + 1,
            input_tokens=self.input_tokens + row.input_tokens,
            capped_output_tokens=self.capped_output_tokens + row.capped_output_tokens,
            uncapped_outputs=self.uncapped_outputs + row.uncapped_outputs,
        )


def _floor_audio_row_tokens(counted: int, entry: Mapping[str, object], raw_line: bytes) -> int:
    """
    Keep the size-based estimate an ``input_audio`` row reserved before token_counter could count the block
    (#38459), since the counter prices audio at a default rate the row's model may exceed.
    """
    if batch_entry_contains_input_audio_content_blocks(entry):
        return max(counted, estimate_batch_entry_tokens(raw_line))
    return counted


def _input_tokens(
    entry: object, raw_line: bytes, count_row: Callable[[Mapping[str, object]], int | None] | None
) -> int:
    try:
        row: Final = decoded_json_object(entry)
        counted: Final = count_row(row) if count_row is not None else None
        return (
            estimate_batch_entry_tokens(raw_line)
            if counted is None
            else _floor_audio_row_tokens(counted, row, raw_line)
        )
    except Exception:  # noqa: BLE001  # a row the token counter cannot measure is estimated by its size
        return estimate_batch_entry_tokens(raw_line)


def _row_body(entry: Mapping[str, object]) -> Mapping[str, object]:
    body: Final = entry.get("body")
    return (
        MappingProxyType(_BATCH_BODY_ADAPTER.validate_python(body))
        if isinstance(body, Mapping)
        else MappingProxyType({})
    )


def _row_model(entry: object) -> str | None:
    model: Final = _row_body(entry).get("model") if isinstance(entry, Mapping) else None
    return model if isinstance(model, str) and model else None


def _output_reservation(entry: object) -> tuple[int, int]:
    """(output tokens the row caps itself to, outputs with no cap) for the project OTPM reservation.

    Embeddings rows are identified by the row's own ``url``, never by body shape: a `/v1/responses` row also carries
    `body.input` with no `messages`/`prompt`, so guessing from body shape alone would misclassify a token-generating
    Responses row as a zero-output embeddings row and let it skip the OTPM reservation entirely.
    """
    if not isinstance(entry, Mapping):
        return 0, 1
    url: Final = entry.get("url")
    if isinstance(url, str) and "embeddings" in url:
        return 0, 0
    body: Final = _row_body(entry)
    explicit_cap: Final = next((cap for cap in map(body.get, _OUTPUT_CAP_FIELDS) if cap is not None), None)
    candidate_count: Final = get_output_candidate_count(body)
    try:
        return (0, candidate_count) if explicit_cap is None else (max(0, int(explicit_cap)) * candidate_count, 0)
    except (TypeError, ValueError, OverflowError):
        return 0, candidate_count


def _json_object(value: object) -> Mapping[str, object]:
    return _BATCH_BODY_ADAPTER.validate_python(value) if isinstance(value, dict) else MappingProxyType({})


def _json_list(value: object) -> tuple[object, ...]:
    return tuple(_JSON_LIST.validate_python(value)) if isinstance(value, list) else ()


def _is_image_part(part: object) -> bool:
    return _json_object(part).get("type") == "image_url"


def _message_image_parts(message: object) -> int:
    return sum(map(_is_image_part, _json_list(_json_object(message).get("content"))))


def _estimated_input_tokens(entry: object, raw_line: bytes) -> int:
    """A row's size estimate plus the default image token count for each image it links, as an exact count gives it."""
    messages: Final = _json_list(_json_object(_json_object(entry).get("body")).get("messages"))
    return estimate_batch_entry_tokens(raw_line) + sum(map(_message_image_parts, messages)) * DEFAULT_IMAGE_TOKEN_COUNT


def _counted_row(raw_line: bytes, input_tokens: Callable[[object, bytes], int]) -> _CountedRow:
    try:
        entry: Final = _DECODED_JSON.validate_python(json.loads(raw_line))
    except (ValueError, RecursionError):
        return _CountedRow(
            row_model=None,
            input_tokens=estimate_batch_entry_tokens(raw_line),
            capped_output_tokens=0,
            uncapped_outputs=1,
        )
    capped_output_tokens, uncapped_outputs = _output_reservation(entry)
    return _CountedRow(
        row_model=_row_model(entry),
        input_tokens=input_tokens(entry, raw_line),
        capped_output_tokens=capped_output_tokens,
        uncapped_outputs=uncapped_outputs,
    )


def _tallies_by_model(rows: Iterable[_CountedRow]) -> Mapping[str | None, _Tally] | None:
    tallies: Final[dict[str | None, _Tally]] = {}  # mutable-ok: one accumulator keeps the count linear in rows
    for row in rows:
        if row.row_model is not None and len(row.row_model) > MAX_BATCH_ROW_MODEL_CHARS:
            return None
        tallies[row.row_model] = tallies.get(row.row_model, _Tally()).plus(row)
        if len(tallies) - (None in tallies) > MAX_BATCH_ROW_MODELS:
            return None
    return MappingProxyType(tallies)


def summarize_batch_input(
    content: bytes, input_format: BatchInputFormat, measure_images: bool = True
) -> BatchInputFileSummary:
    return _summarize_lines(iter_batch_input_lines(content), _exact_input_tokens(input_format, measure_images))


def _exact_input_tokens(input_format: BatchInputFormat, measure_images: bool) -> Callable[[object, bytes], int]:
    return functools.partial(_input_tokens, count_row=batch_row_counter(input_format, measure_images=measure_images))


def _summarize_lines(lines: Iterable[bytes], input_tokens: Callable[[object, bytes], int]) -> BatchInputFileSummary:
    """Count every row of a batch input file in one streaming pass, grouped by the model the row names.

    One bad row never aborts the pass: a malformed line is still a request, counted by its size, and a row the
    token counter cannot measure is estimated by its size. So a caller cannot zero the count, or hide a later row's
    model from the allowlist check, by crafting a row that raises.
    """
    tallies: Final = _tallies_by_model(_counted_row(raw_line, input_tokens) for raw_line in lines)
    if tallies is None:
        return BatchInputFileSummary(row_groups=(), too_many_row_models=True)
    return BatchInputFileSummary(
        row_groups=tuple(
            BatchInputRowGroup(
                row_model=row_model,
                request_count=tally.request_count,
                input_tokens=tally.input_tokens,
                capped_output_tokens=tally.capped_output_tokens,
                uncapped_outputs=tally.uncapped_outputs,
            )
            for row_model, tally in tallies.items()
        )
    )


UploadReadability: TypeAlias = Literal["served", "never_served", "maybe_served"]

_COUNT_AT_UPLOAD_MAX_BYTES: Final = 20 * 1024 * 1024
_ESTIMATE_AT_UPLOAD_MAX_BYTES: Final = 200 * 1024 * 1024
_MIN_BATCH_ROW_BYTES: Final = 100


def uploaded_file_readability(custom_llm_provider: str | None) -> UploadReadability:
    """Whether the batch limiter can read an uploaded batch file back from this provider.

    Another LiteLLM proxy may or may not, depending on the provider that holds the file behind it.
    """
    if custom_llm_provider == LlmProviders.LITELLM_PROXY.value:
        return "maybe_served"
    provider: Final = LlmProviders(custom_llm_provider) if custom_llm_provider in LlmProvidersSet else None
    files_config: Final = (
        ProviderConfigManager.get_provider_files_config(model="", provider=provider) if provider is not None else None
    )
    return "never_served" if files_config is not None and not files_config.serves_uploaded_file_content else "served"


def counted_at_upload(custom_llm_provider: str | None) -> bool:
    return uploaded_file_readability(custom_llm_provider) != "served"


def deployment_model_and_provider(llm_router: "Router", model_id: str) -> tuple[str, str] | None:
    deployment: Final = llm_router.registry().deployment(model_id)
    if deployment is None:
        return None
    model, provider, _, _ = litellm.get_llm_provider(
        model=deployment.litellm_params.model, custom_llm_provider=deployment.litellm_params.custom_llm_provider
    )
    return model, provider


def deployment_model_counted_at_upload(llm_router: "Router", purpose: str, model_ids: Sequence[str]) -> str | None:
    """The deployment model a batch upload is counted under, when no deployment holding a copy surely serves it back."""
    if purpose != "batch":
        return None
    targets: Final = tuple(deployment_model_and_provider(llm_router, model_id) for model_id in model_ids)
    if not targets or any(target is None or not counted_at_upload(target[1]) for target in targets):
        return None
    return targets[0][0] if targets[0] is not None else None


def _copy_provider(llm_router: "Router", model_id: str) -> str | None:
    from litellm.proxy.openai_files_endpoints.common_utils import provider_of_upload_model_id

    raw_upload_provider: Final = provider_of_upload_model_id(model_id)
    if raw_upload_provider is not None:
        return raw_upload_provider
    credentials: Final = llm_router.registry().credentials(model_id, form="with_provider")
    provider: Final[object] = credentials.get("custom_llm_provider") if credentials else None
    return provider if isinstance(provider, str) else None


def copy_readabilities(llm_router: "Router", model_ids: Sequence[str]) -> tuple[UploadReadability, ...]:
    """How readable each provider copy of a recorded upload is, an unknown provider counting as one that serves it."""
    return tuple(uploaded_file_readability(_copy_provider(llm_router, model_id)) for model_id in model_ids)


def size_estimate_summary(size_bytes: int, row_model: str | None) -> BatchInputFileSummary:
    """A file LiteLLM never counted and cannot read, estimated from its size.

    Tokens take the per-row size estimate over the whole file, which runs high for English rows and low for rows heavy
    in non-Latin text, emoji, or image links. Requests assume rows of 100 bytes, smaller than nearly any real batch row.
    """
    rows: Final = max(1, size_bytes // _MIN_BATCH_ROW_BYTES)
    return BatchInputFileSummary(
        row_groups=(
            BatchInputRowGroup(
                row_model=row_model,
                request_count=rows,
                input_tokens=estimate_batch_size_tokens(size_bytes),
                capped_output_tokens=0,
                uncapped_outputs=rows,
            ),
        )
    )


def _upload_size(file: FileTypes) -> int:
    content: Final = file[1] if isinstance(file, tuple) else file
    if isinstance(content, (bytes, bytearray)):
        return len(content)
    if not isinstance(content, (io.IOBase, tempfile.SpooledTemporaryFile)):
        return 0
    size: Final = content.seek(0, io.SEEK_END)
    content.seek(0)
    return size


def summarize_upload_to_deployment(
    create_file_request: CreateFileRequest, deployment_model: str
) -> BatchInputFileSummary | None:
    """Count the copy of a managed upload a deployment holds, whose rows the router renamed to the deployment model."""
    return _summarize_deployment_copy(create_file_request, deployment_model, exact=True)


def estimate_upload_to_deployment(
    create_file_request: CreateFileRequest, deployment_model: str
) -> BatchInputFileSummary | None:
    """Estimate the copy of a managed upload a deployment holds from its rows, without running the tokenizer."""
    return _summarize_deployment_copy(create_file_request, deployment_model, exact=False)


def summarize_uploaded_batch_input(file: FileTypes) -> BatchInputFileSummary | None:
    """Count a batch input file from the bytes sent to the provider, which /v1/files has checked are OpenAI rows.

    A file over the counting cap is estimated from its rows instead, since counting one takes seconds per megabyte,
    more for many short rows, and would outlast the caller's upload timeout. Images count as the default image token
    count, since an upload must not wait on a fetch of every image URL its rows link.
    """
    return _summarize_upload(file, exact=True)


def estimate_uploaded_batch_input(file: FileTypes) -> BatchInputFileSummary | None:
    """Estimate a batch input file from its rows without running the tokenizer: requests, models, and output caps as a
    count gives them, each image at the default image token count, and the rest of each row by its size."""
    return _summarize_upload(file, exact=False)


def _summarize_deployment_copy(
    create_file_request: CreateFileRequest, deployment_model: str, exact: bool
) -> BatchInputFileSummary | None:
    file: Final = create_file_request["file"]
    if _upload_size(file) > _ESTIMATE_AT_UPLOAD_MAX_BYTES:
        return None
    rewrites_rows: Final = should_replace_model_in_jsonl(
        purpose=create_file_request["purpose"], passthrough=create_file_request.get("passthrough") is True
    )
    return _summarize_upload(
        replace_model_in_jsonl(file, new_model_name=deployment_model) if rewrites_rows else file, exact
    )


_UPLOAD_EXACT_INPUT_TOKENS: Final = _exact_input_tokens(BatchInputFormat.OPENAI, measure_images=False)


def _summarize_upload(file: FileTypes, exact: bool) -> BatchInputFileSummary | None:
    size: Final = _upload_size(file)
    if size > _ESTIMATE_AT_UPLOAD_MAX_BYTES:
        return None
    input_tokens: Final = (
        _UPLOAD_EXACT_INPUT_TOKENS if exact and size <= _COUNT_AT_UPLOAD_MAX_BYTES else _estimated_input_tokens
    )
    content: Final = file[1] if isinstance(file, tuple) else file
    if not isinstance(content, (io.IOBase, tempfile.SpooledTemporaryFile)):
        return _summarize_lines(iter_batch_input_lines(extract_file_data(file)["content"]), input_tokens)
    content.seek(0)
    try:
        return _summarize_lines(_handle_lines(content), input_tokens)
    finally:
        content.seek(0)


def _handle_lines(handle: "io.IOBase | tempfile.SpooledTemporaryFile[bytes]") -> Iterator[bytes]:
    for line in handle:
        raw: bytes = line.encode() if isinstance(line, str) else line
        stripped: bytes = raw.strip()
        if stripped:
            yield stripped
