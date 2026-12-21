import json
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from dataclasses import replace as dataclasses_replace
from enum import Enum
from itertools import groupby
from typing import Any, Final, Literal, cast

from pydantic import BaseModel, ConfigDict, JsonValue, TypeAdapter, model_validator

import litellm
from litellm._logging import verbose_logger
from litellm.batches.native_batch_input import bedrock_batch_input, vertex_batch_input
from litellm.cost.chat.providers.anthropic import advisor_iterations, get_cost_for_anthropic_web_search, is_priced
from litellm.cost.shared.token_details import parse_prompt_tokens_details
from litellm.cost.shared.web_search_requests import get_web_search_requests_from_usage
from litellm.litellm_core_utils import batch_utils as core_batch_utils
from litellm.litellm_core_utils.cloud_storage_security import stored_s3_bucket_kwargs
from litellm.litellm_core_utils.core_helpers import as_str_mapping, decoded_json_object
from litellm.litellm_core_utils.file_id_codec import get_original_file_id, is_base64_encoded_unified_file_id
from litellm.litellm_core_utils.get_litellm_params import AWS_CREDENTIAL_KWARGS_KEYS
from litellm.llms.base_llm.ocr.transformation import OCRUsageInfo
from litellm.llms.bedrock.batches.transformation import titan_embedding_usage_from_batch_output
from litellm.llms.vertex_ai.batches.transformation import (
    is_native_vertex_batch_output_row,
    native_vertex_batch_row_model,
    native_vertex_batch_row_stats,
)
from litellm.types.llms.openai import Batch, BatchInputFormat
from litellm.types.utils import ModelInfo, ServerToolUse, Usage
from litellm.types.workload_identity import ANTHROPIC_WIF_KWARGS_KEYS, OPENAI_WIF_KWARGS_KEYS
from litellm.utils import token_counter


@dataclass(frozen=True, slots=True)
class BatchCostUsageResult:
    """Aggregate cost, usage, and per-line pass/fail counts for a completed batch."""

    cost: float
    usage: Usage
    models: list[str]
    successful_requests: int
    failed_requests: int
    prompt_cost: float = 0.0
    completion_cost: float = 0.0
    tool_cost: float = 0.0


class RecordedBatchCost(BaseModel):
    """The charge an unmanaged batch's cost row already holds."""

    model_config = ConfigDict(frozen=True)

    cost: float
    model: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    usage_object: Mapping[str, object] | None = None
    successful_requests: int | None = None
    failed_requests: int | None = None
    prompt_cost: float | None = None
    completion_cost: float | None = None

    @model_validator(mode="after")
    def _usage_is_readable(self) -> "RecordedBatchCost":
        _ = self.usage
        return self

    @property
    def models(self) -> Sequence[str]:
        return (self.model,) if self.model else ()

    @property
    def usage(self) -> Usage:
        if self.usage_object:
            return Usage.model_validate(self.usage_object)
        return Usage(
            prompt_tokens=self.prompt_tokens,
            completion_tokens=self.completion_tokens,
            total_tokens=self.total_tokens,
        )


_DECODED_BATCH_LINE: Final = TypeAdapter(object)
batch_cost_is_final: Final = core_batch_utils.batch_cost_is_final


def _uses_native_vertex_output(
    custom_llm_provider: str,
    model_name: str | None,
    first_row: Mapping[str, object] | None,
) -> bool:
    if custom_llm_provider == "gemini":
        from litellm.llms.gemini.batches.transformation import is_native_gemini_batch_output_row

        return first_row is not None and is_native_gemini_batch_output_row(first_row)
    if custom_llm_provider != "vertex_ai":
        return False
    if model_name and litellm.disable_vertex_batch_output_transformation:
        return True
    return first_row is not None and is_native_vertex_batch_output_row(first_row)


async def calculate_batch_cost_and_usage(
    file_content_dictionary: Sequence[dict[str, object]],
    custom_llm_provider: Literal["openai", "azure", "vertex_ai", "hosted_vllm", "anthropic", "mistral"],
    model_name: str | None = None,
    model_info: ModelInfo | None = None,
    vertex_location: str | None = None,
) -> BatchCostUsageResult:
    """Calculate the cost and usage of a batch, see batch_cost_and_usage."""
    return batch_cost_and_usage(file_content_dictionary, custom_llm_provider, model_name, model_info, vertex_location)


def batch_cost_and_usage(
    file_content_dictionary: Sequence[dict[str, object]],  # mutable-ok: the rows calculate_batch_cost_and_usage takes
    custom_llm_provider: Literal["openai", "azure", "vertex_ai", "hosted_vllm", "anthropic", "mistral"],
    model_name: str | None = None,
    model_info: ModelInfo | None = None,
    vertex_location: str | None = None,
) -> BatchCostUsageResult:
    """
    Calculate the cost and usage of a batch.

    Args:
        model_info: Optional deployment-level model info with custom batch
            pricing. Threaded through to batch_cost_calculator so that
            deployment-specific pricing (e.g. input_cost_per_token_batches)
            is used instead of the global cost map.
        vertex_location: The Vertex AI location the batch ran on; non-global
            locations apply the model's regional-endpoint uplift multiplier.
    """
    first_row: Final = file_content_dictionary[0] if file_content_dictionary else None
    if _uses_native_vertex_output(custom_llm_provider, model_name, first_row):
        return calculate_vertex_ai_batch_cost_and_usage(
            file_content_dictionary, model_name, model_info=model_info, vertex_location=vertex_location
        )

    return _aggregate_batch_cost_usage_models(
        entries=file_content_dictionary,
        custom_llm_provider=custom_llm_provider,
        model_name=model_name,
        model_info=model_info,
        vertex_location=vertex_location,
    )


async def handle_completed_batch(
    batch: Batch,
    custom_llm_provider: Literal["openai", "azure", "vertex_ai", "hosted_vllm", "anthropic", "mistral"],
    model_name: str | None = None,
    litellm_params: dict[str, object] | None = None,
    model_info: ModelInfo | None = None,
    vertex_location: str | None = None,
) -> BatchCostUsageResult:
    """Fetch a completed batch's output file and aggregate its cost, usage, and
    models in a single pass over the JSONL lines, so the parsed file content is
    never materialized in memory.

    Args:
        batch: The batch object
        custom_llm_provider: The LLM provider
        model_name: Optional model name
        litellm_params: Optional litellm parameters containing credentials (api_key, api_base, etc.)
        model_info: Optional deployment-level model info with custom pricing,
            threaded through so a deployment's configured rates win over the
            global cost map.
        vertex_location: The Vertex AI location the batch ran on; non-global
            locations apply the model's regional-endpoint uplift multiplier.
    """
    # A completed batch whose request lines all failed has no output file - the
    # results are written to a separate error_file_id and output_file_id is None.
    # There is nothing to price or measure, so report an empty result set instead
    # of calling _fetch_batch_output_file_content, which raises on a missing
    # output file. Without this guard the logging worker crashes on every
    # aretrieve_batch poll and the completed batch's zero-cost accounting is lost.
    # The generic retrieval helper keeps raising for callers that explicitly ask
    # for a missing output file.
    if batch.output_file_id is None:
        return BatchCostUsageResult(
            cost=0.0,
            usage=Usage(prompt_tokens=0, completion_tokens=0, total_tokens=0),
            models=[],
            successful_requests=0,
            failed_requests=await count_error_file_failed_requests(
                batch, custom_llm_provider=custom_llm_provider, litellm_params=litellm_params
            ),
        )

    file_content = await _fetch_batch_output_file_content(batch, custom_llm_provider, litellm_params=litellm_params)
    error_file_failed_requests: Final = await count_error_file_failed_requests(
        batch, custom_llm_provider=custom_llm_provider, litellm_params=litellm_params
    )

    output_file_result: Final = (
        calculate_vertex_ai_batch_cost_and_usage(
            _iter_batch_output_entries(file_content),
            model_name,
            model_info=model_info,
            vertex_location=vertex_location,
        )
        if _uses_native_vertex_output(
            custom_llm_provider, model_name, next(_iter_batch_output_entries(file_content), None)
        )
        else _aggregate_batch_cost_usage_models(
            entries=_iter_batch_output_entries(file_content),
            custom_llm_provider=custom_llm_provider,
            model_name=model_name,
            model_info=model_info,
            vertex_location=vertex_location,
        )
    )

    if not error_file_failed_requests:
        return output_file_result
    return dataclasses_replace(
        output_file_result, failed_requests=output_file_result.failed_requests + error_file_failed_requests
    )


_handle_completed_batch = handle_completed_batch


class _LineOutcome(Enum):
    """A batch output line that yielded no billable stats."""

    PROVIDER_FAILED = "provider_failed"
    UNCOSTABLE = "uncostable"


@dataclass(frozen=True, slots=True)
class _BatchOutputLineStats:
    prompt_cost: float
    completion_cost: float
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    cache_read_tokens: int
    cache_creation_tokens: int
    reasoning_tokens: int
    model: str | None
    usage: Usage | None
    provider_failed: bool = False
    tool_cost: float = 0.0
    web_search_requests: int = 0


def _classify_output_line_stats(
    entries: Iterable[dict[str, object]],
    custom_llm_provider: Literal["openai", "azure", "vertex_ai", "hosted_vllm", "anthropic", "bedrock", "mistral"],
    model_name: str | None,
    model_info: ModelInfo | None,
    vertex_location: str | None = None,
) -> Iterator[_BatchOutputLineStats | _LineOutcome]:
    """Classify every output line in a single pass, so counting failures never needs
    a second read of a potentially huge output file. A line the provider reported as
    failed yields ``PROVIDER_FAILED``; a successful line litellm could not price
    yields ``UNCOSTABLE`` and still counts as a successful request billed at $0, so
    the counts stay reconcilable with the provider's own ``request_counts``. A failed
    line that still reports usage was billed by the provider, so it is priced and
    counted as failed."""
    return (
        _classify_output_line(entry, custom_llm_provider, model_name, model_info, vertex_location) for entry in entries
    )


def _classify_output_line(
    entry: Mapping[str, object],
    custom_llm_provider: Literal["openai", "azure", "vertex_ai", "hosted_vllm", "anthropic", "bedrock", "mistral"],
    model_name: str | None,
    model_info: ModelInfo | None,
    vertex_location: str | None,
) -> _BatchOutputLineStats | _LineOutcome:
    if _batch_response_was_successful(entry, custom_llm_provider):
        stats: Final = _safe_output_line_stats(entry, custom_llm_provider, model_name, model_info, vertex_location)
        return stats if stats is not None else _LineOutcome.UNCOSTABLE
    billed: Final = (
        _safe_output_line_stats(entry, custom_llm_provider, model_name, model_info, vertex_location)
        if _failed_line_reports_usage(entry, custom_llm_provider)
        else None
    )
    return _LineOutcome.PROVIDER_FAILED if billed is None else dataclasses_replace(billed, provider_failed=True)


def _failed_line_reports_usage(entry: Mapping[str, object], custom_llm_provider: str) -> bool:
    if custom_llm_provider in ("anthropic", "bedrock"):
        return False
    envelope: Final = as_str_mapping(entry.get("response"))
    body: Final = None if envelope is None else as_str_mapping(envelope.get("body"))
    return body is not None and as_str_mapping(body.get("usage")) is not None


def _safe_output_line_stats(
    entry: Mapping[str, object],
    custom_llm_provider: Literal["openai", "azure", "vertex_ai", "hosted_vllm", "anthropic", "bedrock", "mistral"],
    model_name: str | None,
    model_info: ModelInfo | None,
    vertex_location: str | None = None,
) -> _BatchOutputLineStats | None:
    """Return the stats for one provider-successful batch output line, or None when
    it cannot be costed, so a single bad line never aborts the whole batch's cost
    accounting."""
    custom_id: Final = entry.get("custom_id") if isinstance(entry, dict) else None
    try:
        return _compute_output_line_stats(entry, custom_llm_provider, model_name, model_info, vertex_location)
    except Exception as e:  # noqa: BLE001  # any single line's costing failure must not abort the whole batch
        verbose_logger.warning(
            "batch output line could not be costed, so it is billed at $0 and the rest of the batch "
            "is still billed. custom_id=%s error=%s",
            custom_id,
            str(e),
        )
        return None


def _compute_output_line_stats(
    entry: Mapping[str, object],
    custom_llm_provider: Literal["openai", "azure", "vertex_ai", "hosted_vllm", "anthropic", "bedrock", "mistral"],
    model_name: str | None,
    model_info: ModelInfo | None,
    vertex_location: str | None = None,
) -> _BatchOutputLineStats:
    response_body: Final = _get_response_from_batch_job_output_file(entry, custom_llm_provider)
    usage: Final = _get_batch_job_usage_from_response_body(response_body, custom_llm_provider)
    prompt_details: Final = parse_prompt_tokens_details(usage)
    raw_model: Final = response_body.get("model")
    response_model: Final = raw_model if isinstance(raw_model, str) and raw_model else None
    completion_details: Final = usage.completion_tokens_details
    line_prompt_cost, line_completion_cost = _output_line_cost_or_pending(
        response_body=response_body,
        usage=usage,
        custom_llm_provider=custom_llm_provider,
        model_name=model_name,
        response_model=response_model,
        model_info=model_info,
        vertex_location=vertex_location,
    )
    return _BatchOutputLineStats(
        prompt_cost=line_prompt_cost,
        completion_cost=line_completion_cost,
        prompt_tokens=usage.prompt_tokens,
        completion_tokens=usage.completion_tokens,
        total_tokens=usage.total_tokens,
        cache_read_tokens=prompt_details["cache_hit_tokens"],
        cache_creation_tokens=prompt_details["cache_creation_tokens"],
        reasoning_tokens=(completion_details.reasoning_tokens if completion_details else None) or 0,
        model=response_model or model_name,
        usage=(
            usage.model_copy(update=ocr_usage.model_dump(exclude_none=True))
            if (ocr_usage := _ocr_usage_info_from_response_body(response_body)) is not None
            and ocr_usage.model_dump(exclude_none=True)
            else usage
            if response_body.get("usage") is not None or usage.total_tokens > 0
            else None
        ),
        tool_cost=_batch_web_search_cost(usage, custom_llm_provider, response_model or model_name or "", model_info),
        web_search_requests=get_web_search_requests_from_usage(usage) or 0,
    )


def _batch_web_search_cost(
    usage: Usage,
    custom_llm_provider: str,
    model: str,
    model_info: ModelInfo | None,
) -> float:
    """Anthropic bills batch web searches at the regular per-search price, on top of the batch token cost."""
    if custom_llm_provider != "anthropic" or not get_web_search_requests_from_usage(usage):
        return 0.0
    try:
        shared_info: Final = litellm.get_model_info(model=model, custom_llm_provider=custom_llm_provider)
    except Exception:  # noqa: BLE001  # unmapped custom deployments can still supply their own rates
        return get_cost_for_anthropic_web_search(model_info=model_info, usage=usage)
    resolved_info: Final = (
        model_info
        if model_info is not None and model_info.get("search_context_cost_per_query") is not None
        else shared_info
    )
    return get_cost_for_anthropic_web_search(model_info=resolved_info, usage=usage)


def _ocr_usage_info_from_response_body(response_body: Mapping[str, object]) -> OCRUsageInfo | None:
    """OCR results report ``usage_info`` (pages) instead of ``usage`` (tokens); None for non-OCR lines."""
    raw_usage_info: Final = response_body.get("usage_info")
    if not isinstance(raw_usage_info, Mapping):
        return None
    return OCRUsageInfo.model_validate(raw_usage_info)


def _output_line_cost_or_pending(
    response_body: Mapping[str, object],
    usage: Usage,
    custom_llm_provider: Literal["openai", "azure", "vertex_ai", "hosted_vllm", "anthropic", "bedrock", "mistral"],
    model_name: str | None,
    response_model: str | None,
    model_info: ModelInfo | None,
    vertex_location: str | None,
) -> tuple[float, float]:
    try:
        return _output_line_cost(
            response_body, usage, custom_llm_provider, model_name, response_model, model_info, vertex_location
        )
    except Exception:  # noqa: BLE001  # retain measured usage when existing batch pricing fails
        verbose_logger.warning("Batch line pricing unavailable; retaining usage with the existing zero-cost fallback")
        return 0.0, 0.0


def _combined_reported_batch_usage(usages: tuple[Usage | None, ...]) -> Mapping[str, object] | None:
    from litellm.cost.realtime.calculator import BaseTokenUsageProcessor

    reported: Final = [usage for usage in usages if usage is not None]
    if not reported:
        return None
    fields: Final = tuple(TypeAdapter(dict[str, JsonValue]).validate_python(usage.model_dump()) for usage in reported)
    quantities: Final = {
        key: sum(value for usage in fields if isinstance(value := usage.get(key), (int, float)))
        for key in OCRUsageInfo.model_fields
        if any(isinstance(usage.get(key), (int, float)) for usage in fields)
    }
    return {**BaseTokenUsageProcessor.combine_usage_objects(usage_objects=reported).model_dump(), **quantities}


def _batch_usage_by_request(usages: tuple[tuple[str | None, Usage | None], ...]) -> tuple[Mapping[str, object], ...]:
    rows: Final = tuple(
        {"model": model, "usage": usage.model_dump() if usage is not None else None} for model, usage in usages
    )
    return tuple(sorted(rows, key=lambda row: json.dumps(row, sort_keys=True)))


def _batch_usage_by_model(usages: tuple[tuple[str | None, Usage | None], ...]) -> Mapping[str, object]:
    ordered: Final = sorted(usages, key=lambda item: item[0] or "")
    return {
        model: _combined_reported_batch_usage(tuple(item[1] for item in group))
        for model, group in groupby(ordered, key=lambda item: item[0] or "")
    }


def _output_line_cost(
    response_body: Mapping[str, object],
    usage: Usage,
    custom_llm_provider: Literal["openai", "azure", "vertex_ai", "hosted_vllm", "anthropic", "bedrock", "mistral"],
    model_name: str | None,
    response_model: str | None,
    model_info: ModelInfo | None,
    vertex_location: str | None = None,
) -> tuple[float, float]:
    """(prompt_cost, completion_cost) for one output line, priced at batch rates."""
    from litellm.cost.batch.calculator import batch_cost_calculator
    from litellm.cost.ocr.calculator import ocr_batch_cost

    cost_model: Final = (
        model_name if custom_llm_provider == "bedrock" and model_name else response_model or model_name or ""
    )
    ocr_usage: Final = _ocr_usage_info_from_response_body(response_body)
    if ocr_usage is not None:
        return ocr_batch_cost(
            model=cost_model,
            custom_llm_provider=custom_llm_provider,
            usage_info=ocr_usage,
            model_info=model_info,
        )
    line_costs: Final = (
        batch_cost_calculator(
            usage=usage,
            model=cost_model,
            custom_llm_provider=custom_llm_provider,
            model_info=model_info,
            vertex_location=vertex_location,
        ),
        *(
            batch_cost_calculator(usage=advisor_usage, model=advisor, custom_llm_provider=custom_llm_provider)
            if (model_info is None or model_info.get("batch_pricing_from_base_model"))
            and is_priced(advisor, custom_llm_provider)
            else batch_cost_calculator(
                usage=advisor_usage, model=cost_model, custom_llm_provider=custom_llm_provider, model_info=model_info
            )
            for advisor, advisor_usage in advisor_iterations(usage)
        ),
    )
    return sum(prompt for prompt, _ in line_costs), sum(completion for _, completion in line_costs)


def _aggregate_batch_cost_usage_models(
    entries: Iterable[dict[str, object]],
    custom_llm_provider: Literal["openai", "azure", "vertex_ai", "hosted_vllm", "anthropic", "bedrock", "mistral"],
    model_name: str | None = None,
    model_info: ModelInfo | None = None,
    vertex_location: str | None = None,
) -> BatchCostUsageResult:
    """Aggregate cost, usage, models, and pass/fail counts from batch output
    entries in a single pass, holding one small stats record per line instead
    of the parsed file."""
    all_results: Final = tuple(
        _classify_output_line_stats(entries, custom_llm_provider, model_name, model_info, vertex_location)
    )
    line_stats: Final = tuple(result for result in all_results if isinstance(result, _BatchOutputLineStats))
    failed_requests: Final = sum(
        1
        for result in all_results
        if result is _LineOutcome.PROVIDER_FAILED
        or (isinstance(result, _BatchOutputLineStats) and result.provider_failed)
    )
    successful_requests: Final = len(all_results) - failed_requests

    cache_token_params: Final = {
        key: tokens
        for key, tokens in (
            ("cache_read_input_tokens", sum(stats.cache_read_tokens for stats in line_stats)),
            ("cache_creation_input_tokens", sum(stats.cache_creation_tokens for stats in line_stats)),
        )
        if tokens > 0
    }
    web_search_requests: Final = sum(stats.web_search_requests for stats in line_stats)
    server_tool_params: Final = (
        {"server_tool_use": ServerToolUse(web_search_requests=web_search_requests)} if web_search_requests else {}
    )
    batch_usage: Final = Usage(
        total_tokens=sum(stats.total_tokens for stats in line_stats),
        prompt_tokens=sum(stats.prompt_tokens for stats in line_stats),
        completion_tokens=sum(stats.completion_tokens for stats in line_stats),
        reasoning_tokens=sum(stats.reasoning_tokens for stats in line_stats),
        **cache_token_params,
        **server_tool_params,
        batch_usage_by_model=_batch_usage_by_model(tuple((stats.model, stats.usage) for stats in line_stats)),
        batch_usage_by_request=_batch_usage_by_request(tuple((stats.model, stats.usage) for stats in line_stats)),
        batch_unknown_usage_requests=sum(stats.usage is None for stats in line_stats),
    )
    batch_models: Final = [model_name] if model_name else [stats.model for stats in line_stats if stats.model]
    total_prompt_cost: Final = sum((stats.prompt_cost for stats in line_stats), 0.0)
    total_completion_cost: Final = sum((stats.completion_cost for stats in line_stats), 0.0)
    total_tool_cost: Final = sum((stats.tool_cost for stats in line_stats), 0.0)
    total_cost: Final = total_prompt_cost + total_completion_cost + total_tool_cost
    verbose_logger.debug(
        "batch output aggregate: cost=%s usage=%s models=%s successful=%d failed=%d",
        total_cost,
        batch_usage,
        batch_models,
        successful_requests,
        failed_requests,
    )
    return BatchCostUsageResult(
        cost=total_cost,
        usage=batch_usage,
        models=batch_models,
        successful_requests=successful_requests,
        failed_requests=failed_requests,
        prompt_cost=total_prompt_cost,
        completion_cost=total_completion_cost,
        tool_cost=total_tool_cost,
    )


def calculate_vertex_ai_batch_cost_and_usage(
    vertex_ai_batch_responses: Iterable[dict[str, object]],
    model_name: str | None = None,
    model_info: ModelInfo | None = None,
    vertex_location: str | None = None,
) -> BatchCostUsageResult:
    """
    Cost and usage of a native Vertex predictions.jsonl, one
    `{"request": ..., "response": {"candidates": [...], "usageMetadata": {...}, "modelVersion": ...}}`
    generateContent row or `{"request": ..., "response": {"embedding": {...}, "usageMetadata": {...}}}`
    embedding row per line. `model_name` (the deployment model) prices every row, else each row's own
    `modelVersion` does; a row without a usable response counts as failed.
    """
    from litellm.cost.batch.calculator import batch_cost_calculator
    from litellm.llms.vertex_ai.gemini.vertex_and_google_ai_studio_gemini import VertexGeminiConfig

    observations: Final = tuple(
        (
            native_vertex_batch_row_model(row, model_name),
            native_vertex_batch_row_stats(
                row,
                model_name,
                model_info=model_info,
                calculate_usage=VertexGeminiConfig.calculate_usage,
                cost_calculator=batch_cost_calculator,
                vertex_location=vertex_location,
            ),
        )
        for row in vertex_ai_batch_responses
    )
    row_stats: Final = tuple(stats for _, stats in observations)
    priced: Final = tuple(stats for stats in row_stats if stats is not None)
    total_prompt_cost: Final = sum(stats.prompt_cost for stats in priced)
    total_completion_cost: Final = sum(stats.completion_cost for stats in priced)
    prompt_tokens: Final = sum(stats.usage.prompt_tokens for stats in priced)
    completion_tokens: Final = sum(stats.usage.completion_tokens for stats in priced)
    total_tokens: Final = sum(stats.total_tokens for stats in priced)
    total_cost: Final = total_prompt_cost + total_completion_cost
    verbose_logger.info(
        "vertex_ai batch cost: cost=%s, prompt=%d, completion=%d, total=%d, successful=%d, failed=%d",
        total_cost,
        prompt_tokens,
        completion_tokens,
        total_tokens,
        len(priced),
        len(row_stats) - len(priced),
    )

    return BatchCostUsageResult(
        cost=total_cost,
        usage=Usage(
            total_tokens=total_tokens,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            batch_usage_by_model=_batch_usage_by_model(
                tuple((model, stats.usage if stats is not None else None) for model, stats in observations)
            ),
            batch_usage_by_request=_batch_usage_by_request(
                tuple((model, stats.usage if stats is not None else None) for model, stats in observations)
            ),
            batch_unknown_usage_requests=sum(stats is None for stats in row_stats),
        ),
        models=(
            [model_name]
            if model_name
            else list(dict.fromkeys(stats.model for stats in priced if stats.model is not None))
        ),
        successful_requests=len(priced),
        failed_requests=len(row_stats) - len(priced),
        prompt_cost=total_prompt_cost,
        completion_cost=total_completion_cost,
    )


def _provider_output_file_id(output_file_id: str) -> str:
    """
    Resolve the file id the provider actually knows: unified ids yield their embedded
    llm_output_file_id, model-encoded ids decode to the raw provider id, raw ids pass through.
    """
    unified_file_id: Final = is_base64_encoded_unified_file_id(output_file_id)
    if not unified_file_id:
        return get_original_file_id(output_file_id)
    try:
        extracted: Final = unified_file_id.split("llm_output_file_id,")[1].split(";")[0]
    except (IndexError, AttributeError) as e:
        verbose_logger.error(
            "Failed to extract LLM output file ID from unified file ID: %s, error: %s",
            output_file_id,
            e,
        )
        return output_file_id
    verbose_logger.debug("Extracted LLM output file ID from unified file ID: %s", extracted)
    return extracted


async def fetch_batch_managed_file_content(
    file_id: str,
    custom_llm_provider: Literal["openai", "azure", "vertex_ai", "hosted_vllm", "anthropic", "mistral"] = "openai",
    litellm_params: Mapping[str, object] | None = None,
) -> bytes:
    """
    Fetch a batch's output or error file and return its raw JSONL bytes.

    Args:
        file_id: The provider or unified (litellm-managed) file id to fetch
        custom_llm_provider: The LLM provider
        litellm_params: Optional litellm parameters containing credentials (api_key, api_base, etc.)
                       Required for Azure and other providers that need authentication
    """
    from litellm.files.main import afile_content
    from litellm.files.types import FileContentCallOptions, FileContentRequestKwargs

    provider_output_file_id: Final = _provider_output_file_id(file_id)
    credentials: Final = extract_file_access_credentials(litellm_params)
    file_content_kwargs: Final[FileContentRequestKwargs] = {
        "file_id": provider_output_file_id,
        "custom_llm_provider": custom_llm_provider,
        **cast(  # cast-ok: preserve dynamic provider credentials without validation
            FileContentCallOptions, {**credentials, **stored_s3_bucket_kwargs(provider_output_file_id)}
        ),
    }

    _file_content: Final = await afile_content(**file_content_kwargs)
    return _file_content.content


_fetch_batch_managed_file_content: Final = fetch_batch_managed_file_content


async def _fetch_batch_output_file_content(
    batch: Batch,
    custom_llm_provider: Literal["openai", "azure", "vertex_ai", "hosted_vllm", "anthropic", "mistral"] = "openai",
    litellm_params: Mapping[str, object] | None = None,
) -> bytes:
    """
    Fetch the batch output file and return its raw JSONL bytes

    Args:
        batch: The batch object
        custom_llm_provider: The LLM provider
        litellm_params: Optional litellm parameters containing credentials (api_key, api_base, etc.)
                       Required for Azure and other providers that need authentication
    """
    if batch.output_file_id is None:
        raise ValueError("Output file id is None cannot retrieve file content")

    return await _fetch_batch_managed_file_content(
        batch.output_file_id, custom_llm_provider=custom_llm_provider, litellm_params=litellm_params
    )


async def count_error_file_failed_requests(
    batch: Batch,
    custom_llm_provider: Literal["openai", "azure", "vertex_ai", "hosted_vllm", "anthropic", "mistral"],
    litellm_params: Mapping[str, object] | None,
) -> int:
    """Count failed requests reported only in the batch's separate error file.

    OpenAI-shaped batch providers write successful lines to ``output_file_id``
    and per-request failures (e.g. a rejected param) to a distinct
    ``error_file_id`` - they never appear in the output file at all, so
    counting failures from the output file alone silently undercounts them.
    """
    if batch.error_file_id is None:
        return 0
    try:
        error_file_content = await _fetch_batch_managed_file_content(
            batch.error_file_id, custom_llm_provider=custom_llm_provider, litellm_params=litellm_params
        )
    except Exception as e:  # noqa: BLE001  # a failed/missing error file must not abort cost tracking for the batch
        verbose_logger.debug("Failed to fetch batch error file %s: %s", batch.error_file_id, e)
        return 0
    return sum(1 for _ in iter_batch_input_lines(error_file_content))


def extract_file_access_credentials(
    litellm_params: Mapping[str, object] | None,
) -> dict[str, object]:
    """
    Extract credentials from litellm_params for file access operations.

    This method extracts relevant authentication and configuration parameters
    needed for accessing files across different providers (Azure, Vertex AI, etc.).

    Args:
        litellm_params: Dictionary containing litellm parameters with credentials

    Returns:
        Dictionary containing only the credentials needed for file access
    """
    credentials: Final[dict[str, object]] = {}

    if litellm_params:
        # List of credential keys that should be passed to file operations
        credential_keys: Final = (
            "api_key",
            "api_base",
            "api_version",
            "organization",
            "azure_ad_token",
            "azure_ad_token_provider",
            "vertex_project",
            "vertex_location",
            "vertex_credentials",
            "gcs_bucket_name",
            "bucket_name",
            "s3_endpoint_url",
            "s3_region_name",
            "s3_bucket_name",
            "s3_output_bucket_name",
            "allow_legacy_cloud_file_ids",
            "timeout",
            "max_retries",
            *AWS_CREDENTIAL_KWARGS_KEYS,
            # A federated deployment holds no api_key, so without these the fetch that reads a
            # finished batch's output has nothing to authenticate with and its cost is never billed.
            *sorted(ANTHROPIC_WIF_KWARGS_KEYS),
            *sorted(OPENAI_WIF_KWARGS_KEYS),
        )
        for key in credential_keys:
            if key in litellm_params:
                credentials[key] = litellm_params[key]

    return credentials


_extract_file_access_credentials = extract_file_access_credentials


def get_file_content_as_dictionary(file_content: bytes) -> list[dict[str, object]]:
    """
    Get the file content as a list of dictionaries from JSON Lines format,
    skipping malformed lines
    """
    return list(_iter_batch_output_entries(file_content))


_get_file_content_as_dictionary = get_file_content_as_dictionary


def iter_batch_input_lines(file_content: bytes) -> Iterator[bytes]:
    """
    Yield non-empty JSONL lines (unparsed) one at a time, so a caller can parse
    each row in its own try/except and a single malformed line cannot abort the
    whole pass. Peak memory stays bounded for large batch files.
    """
    start, length, newline = 0, len(file_content), ord("\n")
    while start < length:
        idx = file_content.find(newline, start)
        if idx == -1:
            chunk, start = file_content[start:], length
        else:
            chunk, start = file_content[start:idx], idx + 1
        line = chunk.strip()
        if line:
            yield line


_iter_batch_input_lines = iter_batch_input_lines


def _iter_batch_output_entries(file_content: bytes) -> Iterator[dict[str, object]]:
    """
    Yield parsed batch output JSONL entries one at a time without materializing
    the whole file as a list, so peak memory stays bounded. A malformed or
    non-object line is skipped with a warning so one bad line never aborts the
    whole batch's cost accounting.
    """
    for line in iter_batch_input_lines(file_content):
        entry = parse_batch_output_line(line)
        if entry is not None:
            yield entry


def parse_batch_output_line(line: bytes) -> dict[str, object] | None:
    try:
        parsed: Final = _DECODED_BATCH_LINE.validate_python(json.loads(line))
    except ValueError as e:
        verbose_logger.warning("skipping malformed batch output line: %s", str(e))
        return None
    if isinstance(parsed, dict):
        return cast("dict[str, object]", parsed)  # cast-ok: JSON object keys are strings by definition
    verbose_logger.warning("skipping non-object batch output line of type %s", type(parsed).__name__)
    return None


# A batch request's input tokens scale roughly with its serialized size, so this
# is a conservative per-row fallback when the token counter cannot measure a row.
_BATCH_TOKEN_ESTIMATE_BYTES_PER_TOKEN: Final = 4


def estimate_batch_entry_tokens(raw_line: bytes) -> int:
    """Conservative token estimate for a batch row the token counter cannot measure
    (or that cannot be parsed). Keeps the batch token total non-zero so a crafted
    row cannot evade the TPM limit, without hard-rejecting a legitimate batch."""
    return max(1, len(raw_line) // _BATCH_TOKEN_ESTIMATE_BYTES_PER_TOKEN)


_estimate_batch_entry_tokens = estimate_batch_entry_tokens


def _count_vertex_row(entry: Mapping[str, object]) -> int | None:
    request: Final = as_str_mapping(entry.get("request"))
    body: Final = vertex_batch_input(request) if request is not None else None
    return _count_batch_body(body) if body is not None else None


def _count_bedrock_row(entry: Mapping[str, object]) -> int | None:
    request: Final = as_str_mapping(entry.get("modelInput"))
    body: Final = bedrock_batch_input(request) if request is not None else None
    return _count_batch_body(body) if body is not None else None


def _count_openai_row(entry: Mapping[str, object]) -> int | None:
    body: Final = as_str_mapping(entry.get("body"))
    return _count_batch_body(body) if body is not None else None


def batch_row_counter(input_format: BatchInputFormat) -> Callable[[Mapping[str, object]], int | None] | None:
    match input_format:
        case BatchInputFormat.VERTEX:
            return _count_vertex_row
        case BatchInputFormat.BEDROCK:
            return _count_bedrock_row
        case BatchInputFormat.OPENAI:
            return _count_openai_row
        case BatchInputFormat.UNKNOWN:
            return None


def count_entry_tokens(entry: Mapping[str, object], model_name: str | None = None) -> int:
    body: Final = cast(Mapping[str, object], entry.get("body") or {})  # cast-ok: OpenAI batch bodies are JSON objects
    return _count_batch_body(body, model_name)


def _count_batch_body(body: Mapping[str, object], model_name: str | None = None) -> int:
    model: Final = cast(str, body.get("model", model_name or ""))  # cast-ok: provider batch model names are strings

    messages: Final = body.get("messages")
    if messages:
        return token_counter(model=model, messages=cast(list[dict[str, object]], messages))

    prompt: Final = body.get("prompt")
    if prompt:
        return _count_prompt_or_input_tokens(model=model, value=prompt)

    input_data: Final = body.get("input")
    if input_data:
        return _count_prompt_or_input_tokens(model=model, value=input_data)

    return 0


_count_entry_tokens = count_entry_tokens


def _count_prompt_or_input_tokens(model: str, value: object) -> int:
    """Token-count a ``prompt`` / ``input`` field that the OpenAI batch
    schema allows in four shapes:

    - ``str``: a single text prompt.
    - ``list[str]``: multiple text prompts.
    - ``list[int]``: a pre-tokenized prompt (each int counts as 1 token).
    - ``list[list[int]]``: multiple pre-tokenized prompts.

    Pre-fix only the string shapes were counted, so a caller could send
    a large ``list[list[int]]`` payload and slip past TPM rate limits
    with a recorded cost of zero tokens.
    """
    if isinstance(value, str):
        return token_counter(model=model, text=value)
    if isinstance(value, list):
        total = 0
        for chunk in value:
            if isinstance(chunk, str):
                total += token_counter(model=model, text=chunk)
            elif isinstance(chunk, int):
                # Single pre-tokenized prompt at the top level: each
                # int counts as one token.
                total += 1
            elif isinstance(chunk, list):
                # Nested pre-tokenized prompt: every int contributes a
                # token. Mixed string/int items still count.
                total += sum(1 if isinstance(t, int) else 0 for t in chunk)
                total += sum(token_counter(model=model, text=t) for t in chunk if isinstance(t, str))
        return total
    return 0


def _get_batch_job_usage_from_response_body(
    response_body: Mapping[str, Any], custom_llm_provider: str = "openai"
) -> Usage:
    """
    Get the tokens of a batch job from the response body
    """
    if custom_llm_provider in ("anthropic", "bedrock"):
        from litellm.llms.anthropic.chat.transformation import AnthropicConfig
        from litellm.llms.bedrock.chat.converse_transformation import AmazonConverseConfig

        titan_usage: Final = (
            titan_embedding_usage_from_batch_output(response_body) if custom_llm_provider == "bedrock" else None
        )
        if titan_usage is not None:
            return titan_usage
        usage_object: Final = response_body.get("usage", None) or dict[str, object]()
        if custom_llm_provider == "bedrock" and AmazonConverseConfig.is_converse_usage_shape(usage_object):
            return AmazonConverseConfig().usage_from_batch_output(usage_object)
        anthropic_usage: Final = AnthropicConfig().calculate_usage(
            usage_object=usage_object,
            reasoning_content=None,
        )
        if usage_object and anthropic_usage.total_tokens == 0:
            verbose_logger.warning(
                "batch output line reported usage this parser does not understand, so it will be billed at $0. "
                "provider=%s usage_keys=%s",
                custom_llm_provider,
                sorted(usage_object.keys()),
            )
        return anthropic_usage
    from litellm.responses.utils import ResponseAPILoggingUtils

    _usage_dict: Final = response_body.get("usage", None) or {}
    if ResponseAPILoggingUtils.is_response_api_usage(_usage_dict):
        return ResponseAPILoggingUtils.transform_response_api_usage_to_chat_usage(_usage_dict)
    if custom_llm_provider == "gemini":
        from litellm.llms.gemini.batches.transformation import is_gemini_batch_usage_shape, usage_from_batch_output

        gemini_usage: Final = cast(Mapping[str, object], _usage_dict)  # cast-ok: usage block comes from provider JSON
        if is_gemini_batch_usage_shape(gemini_usage):
            return usage_from_batch_output(gemini_usage)
    usage: Final[Usage] = Usage(**_usage_dict)
    if custom_llm_provider == "xai":
        from litellm.llms.xai.chat.transformation import XAIChatConfig

        XAIChatConfig.fold_reasoning_tokens_into_completion(usage)
    return usage


def _get_anthropic_result_from_batch_results_line(batch_results_line: Mapping[str, object]) -> Mapping[str, object]:
    """
    Get the ``result`` object from a line of an Anthropic message batch results JSONL file.

    Anthropic batch results lines look like:
    ``{"custom_id": ..., "result": {"type": "succeeded", "message": {..., "usage": {...}}}}``
    """
    return decoded_json_object(batch_results_line.get("result", None) or {})


def _get_response_from_batch_job_output_file(
    batch_job_output_file: Mapping[str, object], custom_llm_provider: str = "openai"
) -> Mapping[str, object]:
    """
    Get the response from the batch job output file
    """
    if custom_llm_provider == "anthropic":
        return decoded_json_object(
            _get_anthropic_result_from_batch_results_line(batch_job_output_file).get("message", None) or {}
        )
    if custom_llm_provider == "bedrock":
        model_output: Final = batch_job_output_file.get("modelOutput", None) or dict[str, object]()
        return model_output  # pyright: ignore[reportReturnType]  # main returns it unchecked, consumers fail as before
    _response: Final = cast(  # cast-ok: batch output response comes from provider JSON
        Mapping[str, object], batch_job_output_file.get("response", None) or {}
    )
    _response_body: Final = _response.get("body", None) or dict[str, object]()
    return cast(Mapping[str, object], _response_body)  # cast-ok: batch response body comes from provider JSON


def _batch_response_was_successful(
    batch_job_output_file: Mapping[str, object], custom_llm_provider: str = "openai"
) -> bool:
    """
    Check if the batch job response was successful

    OpenAI-shaped output rows report ``response.status_code == 200``; Anthropic
    message batch results lines report ``result.type == "succeeded"``; Bedrock
    batch output lines report ``modelOutput`` (and no ``error``).
    """
    if custom_llm_provider == "bedrock":
        return batch_job_output_file.get("modelOutput") is not None and batch_job_output_file.get("error") is None
    envelope_key: Final = "result" if custom_llm_provider == "anthropic" else "response"
    envelope: Final = batch_job_output_file.get(envelope_key)
    if not isinstance(envelope, Mapping):
        if envelope is not None:
            verbose_logger.warning("batch output %s must be an object, treating the line as unsuccessful", envelope_key)
        return False
    response: Final = cast(Mapping[object, object], envelope)  # cast-ok: mapping shape validated above
    return (
        response.get("type") == "succeeded"
        if custom_llm_provider == "anthropic"
        else response.get("status_code") == 200
    )
