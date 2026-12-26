import functools
import io
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, Final

from pydantic import TypeAdapter

import litellm
from litellm.batches.batch_utils import (
    batch_row_counter,
    estimate_batch_entry_tokens,
    estimate_batch_size_tokens,
    iter_batch_input_lines,
)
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
_OUTPUT_CAP_FIELDS: Final = ("max_tokens", "max_completion_tokens", "max_output_tokens")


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


def _counted_row(raw_line: bytes, count_row: Callable[[Mapping[str, object]], int | None] | None) -> _CountedRow:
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
        input_tokens=_input_tokens(entry, raw_line, count_row),
        capped_output_tokens=capped_output_tokens,
        uncapped_outputs=uncapped_outputs,
    )


def _tally_row(tallies: Mapping[str | None, _Tally], row: _CountedRow) -> Mapping[str | None, _Tally]:
    return MappingProxyType({**tallies, row.row_model: tallies.get(row.row_model, _Tally()).plus(row)})


def summarize_batch_input(content: bytes, input_format: BatchInputFormat) -> BatchInputFileSummary:
    """Count every row of a batch input file in one streaming pass, grouped by the model the row names.

    One bad row never aborts the pass: a malformed line is still a request, counted by its size, and a row the
    token counter cannot measure is estimated by its size. So a caller cannot zero the count, or hide a later row's
    model from the allowlist check, by crafting a row that raises.
    """
    count_row: Final = batch_row_counter(input_format)
    tallies: Final[Mapping[str | None, _Tally]] = functools.reduce(
        _tally_row,
        (_counted_row(raw_line, count_row) for raw_line in iter_batch_input_lines(content)),
        MappingProxyType({}),
    )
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


def provider_serves_uploaded_file_content(custom_llm_provider: str | None) -> bool:
    """Whether the batch limiter can read an uploaded file back from this provider.

    Another LiteLLM proxy may hold the file with a provider that never serves it back, so its files are counted at
    upload like that provider's.
    """
    if custom_llm_provider == LlmProviders.LITELLM_PROXY.value:
        return False
    provider: Final = LlmProviders(custom_llm_provider) if custom_llm_provider in LlmProvidersSet else None
    files_config: Final = (
        ProviderConfigManager.get_provider_files_config(model="", provider=provider) if provider is not None else None
    )
    return files_config is None or files_config.serves_uploaded_file_content


def deployment_model_and_provider(llm_router: "Router", model_id: str) -> tuple[str, str] | None:
    deployment: Final = llm_router.registry().deployment(model_id)
    if deployment is None:
        return None
    model, provider, _, _ = litellm.get_llm_provider(
        model=deployment.litellm_params.model, custom_llm_provider=deployment.litellm_params.custom_llm_provider
    )
    return model, provider


def deployment_model_counted_at_upload(llm_router: "Router", purpose: str, model_ids: Sequence[str]) -> str | None:
    """The deployment model a batch upload is counted under, when no deployment holding a copy serves it back."""
    if purpose != "batch":
        return None
    targets: Final = tuple(deployment_model_and_provider(llm_router, model_id) for model_id in model_ids)
    if not targets or any(target is None or provider_serves_uploaded_file_content(target[1]) for target in targets):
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


def no_copy_is_served_back(llm_router: "Router", model_ids: Sequence[str]) -> bool:
    """Whether every provider copy of a recorded upload sits with a provider that never serves an upload back."""
    providers: Final = tuple(_copy_provider(llm_router, model_id) for model_id in model_ids)
    return bool(providers) and all(
        provider is not None and not provider_serves_uploaded_file_content(provider) for provider in providers
    )


def size_estimate_summary(size_bytes: int, row_model: str | None) -> BatchInputFileSummary:
    """A file LiteLLM never counted and cannot read, estimated from its size as one request with no output cap."""
    return BatchInputFileSummary(
        row_groups=(
            BatchInputRowGroup(
                row_model=row_model,
                request_count=1,
                input_tokens=estimate_batch_size_tokens(size_bytes),
                capped_output_tokens=0,
                uncapped_outputs=1,
            ),
        )
    )


def summarize_upload_to_deployment(
    create_file_request: CreateFileRequest, deployment_model: str
) -> BatchInputFileSummary:
    """Count the copy of a managed upload a deployment holds, whose rows the router renamed to the deployment model."""
    file: Final = create_file_request["file"]
    rewrites_rows: Final = should_replace_model_in_jsonl(
        purpose=create_file_request["purpose"], passthrough=create_file_request.get("passthrough") is True
    )
    return summarize_uploaded_batch_input(
        replace_model_in_jsonl(file, new_model_name=deployment_model) if rewrites_rows else file
    )


def summarize_uploaded_batch_input(file: FileTypes) -> BatchInputFileSummary:
    """Count a batch input file from the bytes sent to the provider, which /v1/files has checked are OpenAI rows."""
    content: Final = file[1] if isinstance(file, tuple) else file
    if isinstance(content, io.IOBase):
        content.seek(0)
    return summarize_batch_input(extract_file_data(file)["content"], BatchInputFormat.OPENAI)
