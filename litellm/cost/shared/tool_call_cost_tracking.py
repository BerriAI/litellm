"""
Helper utilities for tracking the cost of built-in tools.
"""

import itertools
from collections.abc import Iterable, Mapping, Sequence
from functools import partial
from typing import Final, Literal, cast

from pydantic import ValidationError

import litellm
from litellm._logging import verbose_logger
from litellm.constants import OPENAI_FILE_SEARCH_COST_PER_1K_CALLS
from litellm.cost.shared.image_pricing import default_image_cost_calculator
from litellm.cost.shared.rust_routes import (
    rust_azure_assistant_tools_cost,
    rust_file_search_cost,
    rust_image_tool_token_cost,
    rust_web_search_per_call_cost,
)
from litellm.cost.shared.token_cost import generic_cost_per_token
from litellm.cost.shared.web_search_requests import (
    get_anthropic_web_search_requests_from_response,
    get_web_search_requests_from_usage,
    google_maps_grounding_requests,
)
from litellm.types.llms.openai import (
    FileSearchTool,
    ResponsesAPIResponse,
    ResponsesToolUsage,
    WebSearchOptions,
)
from litellm.types.utils import (
    ChatCompletionAnnotation,
    ImageSVGUsage,
    LlmProviders,
    Message,
    ModelInfo,
    ModelResponse,
    SearchContextCostPerQuery,
    ServerToolUse,
    StandardBuiltInToolsParams,
    Usage,
)

_IMAGE_TOOL_RATE_FIELDS: Final = (
    "input_cost_per_token",
    "input_cost_per_image_token",
    "output_cost_per_image_token",
    "output_cost_per_token",
)
_IMAGE_TOOL_RATE_SECTIONS: Final = ("litellm_params", "model_info")
_REPORTS_ZERO_WEB_SEARCHES: Final = frozenset(
    {LlmProviders.BEDROCK.value, "bedrock_converse", LlmProviders.BEDROCK_MANTLE.value}
)


def _first_set(values: Iterable[object]) -> object:
    return next((value for value in values if value is not None), None)


def _output_item_field(output_item: object, field: str) -> object:
    if isinstance(output_item, dict):
        fields: Final[Mapping[str, object]] = cast(Mapping[str, object], output_item)  # cast-ok: narrowed by isinstance
        return fields.get(field)
    return getattr(output_item, field, None)


def _output_item_type(output_item: object) -> str | None:
    item_type: Final = _output_item_field(output_item, "type")
    return item_type if isinstance(item_type, str) else None


def _response_output_items(response_object: ResponsesAPIResponse) -> Sequence[object]:
    return response_object.output


def _responses_tool_usage(response_object: ResponsesAPIResponse) -> ResponsesToolUsage | None:
    top_level: Final = getattr(response_object, "tool_usage", None)
    raw: Final = (
        top_level if top_level is not None else getattr(getattr(response_object, "usage", None), "tool_usage", None)
    )
    if raw is None:
        return None
    try:
        return ResponsesToolUsage.model_validate(raw)
    except ValidationError:
        return None


def _reported_web_search_requests(response_object: ResponsesAPIResponse) -> int | None:
    tool_usage: Final = _responses_tool_usage(response_object)
    if tool_usage is None:
        return None
    return None if tool_usage.web_search is None else tool_usage.web_search.num_requests


def _usage_reports_server_side_web_search_calls(usage: Usage) -> bool:
    details: Final = getattr(usage, "server_side_tool_usage_details", None)
    if not isinstance(details, Mapping):
        return False
    calls: Final = details.get("web_search_calls")
    return isinstance(calls, int) and calls > 0


_NOT_PLAIN_NUMBERS: Final = (float("nan"), float("nan"))


def _stored_gigabyte_days(vector_store_usage: object) -> tuple[float, float] | None:
    """``storage_gb`` and ``days`` of a vector store usage, each 0 when unset. None for a usage that is not a dict,
    which bills nothing, and ``_NOT_PLAIN_NUMBERS`` for a count that is not a number."""
    if not isinstance(vector_store_usage, dict):
        return None
    gigabytes: Final[object] = vector_store_usage.get("storage_gb", 0.0)  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # the usage is an untyped dict
    days: Final[object] = vector_store_usage.get("days", 0.0)  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]  # the usage is an untyped dict
    if isinstance(gigabytes, bool) or isinstance(days, bool):
        return _NOT_PLAIN_NUMBERS
    if not isinstance(gigabytes, (int, float)) or not isinstance(days, (int, float)):
        return _NOT_PLAIN_NUMBERS
    return float(gigabytes), float(days)


class StandardBuiltInToolCostTracking:
    """
    Helper class for tracking the cost of built-in tools

    Example: Web Search
    """

    @staticmethod
    def get_cost_for_built_in_tools(
        model: str,
        response_object: object,
        usage: Usage | None = None,
        custom_llm_provider: str | None = None,
        standard_built_in_tools_params: StandardBuiltInToolsParams | None = None,
        deployment_row: ModelInfo | None = None,
    ) -> float:
        """
        Get the cost of using built-in tools.

        Supported tools:
        - Web Search
        - File Search
        - Vector Store (Azure)
        - Computer Use (Azure)
        - Code Interpreter (Azure)
        """
        tool_params: Final = standard_built_in_tools_params or StandardBuiltInToolsParams()

        google_maps_grounding_cost: Final = StandardBuiltInToolCostTracking._handle_google_maps_grounding_cost(
            model=model,
            custom_llm_provider=custom_llm_provider,
            usage=usage,
            deployment_row=deployment_row,
        )

        image_generation_cost: Final = StandardBuiltInToolCostTracking._handle_image_generation_cost(
            response_object=response_object,
            custom_llm_provider=custom_llm_provider,
        )

        has_web_search: Final = StandardBuiltInToolCostTracking.response_object_includes_web_search_call(
            response_object=response_object, usage=usage, custom_llm_provider=custom_llm_provider
        )
        has_file_search: Final = StandardBuiltInToolCostTracking.response_object_includes_file_search_call(
            response_object=response_object
        )
        base_cost: Final = google_maps_grounding_cost + image_generation_cost
        if not has_web_search and not has_file_search:
            return base_cost + StandardBuiltInToolCostTracking._handle_azure_assistant_costs(
                model=model,
                custom_llm_provider=custom_llm_provider,
                standard_built_in_tools_params=tool_params,
                deployment_row=deployment_row,
            )
        web_search_cost: Final = (
            StandardBuiltInToolCostTracking._handle_web_search_cost(
                model=model,
                custom_llm_provider=custom_llm_provider,
                usage=usage,
                standard_built_in_tools_params=tool_params,
                response_object=response_object,
                deployment_row=deployment_row,
            )
            if has_web_search
            else 0.0
        )
        file_search_cost: Final = (
            StandardBuiltInToolCostTracking._handle_file_search_cost(
                model=model,
                custom_llm_provider=custom_llm_provider,
                standard_built_in_tools_params=tool_params,
                deployment_row=deployment_row,
                calls=StandardBuiltInToolCostTracking._count_file_search_calls(response_object, custom_llm_provider),
            )
            if has_file_search
            else 0.0
        )
        return base_cost + web_search_cost + file_search_cost

    @staticmethod
    def _resolve_model_info(
        model: str, custom_llm_provider: str | None, deployment_row: ModelInfo | None = None
    ) -> tuple[ModelInfo | None, str | None]:
        if deployment_row is not None:
            return deployment_row, custom_llm_provider or deployment_row["litellm_provider"]
        direct: Final = StandardBuiltInToolCostTracking._safe_get_model_info(
            model=model, custom_llm_provider=custom_llm_provider
        )
        if direct is not None:
            return direct, custom_llm_provider or direct["litellm_provider"]
        if "/" not in model:
            return None, custom_llm_provider
        by_prefix: Final = StandardBuiltInToolCostTracking._safe_get_model_info(model=model)
        if by_prefix is None:
            return None, custom_llm_provider
        return by_prefix, by_prefix["litellm_provider"]

    @staticmethod
    def _handle_google_maps_grounding_cost(
        model: str,
        custom_llm_provider: str | None,
        usage: Usage | None,
        deployment_row: ModelInfo | None = None,
    ) -> float:
        from litellm.llms import get_cost_for_google_maps_grounding_request

        if usage is None or google_maps_grounding_requests(usage) is None:
            return 0.0
        model_info, resolved_provider = StandardBuiltInToolCostTracking._resolve_model_info(
            model=model, custom_llm_provider=custom_llm_provider, deployment_row=deployment_row
        )
        if model_info is None or resolved_provider is None:
            return 0.0
        return (
            get_cost_for_google_maps_grounding_request(
                custom_llm_provider=resolved_provider, usage=usage, model_info=model_info
            )
            or 0.0
        )

    @staticmethod
    def _handle_web_search_cost(
        model: str,
        custom_llm_provider: str | None,
        usage: Usage | None,
        standard_built_in_tools_params: StandardBuiltInToolsParams,
        response_object: object = None,
        deployment_row: ModelInfo | None = None,
    ) -> float:
        """Handle web search cost calculation."""
        from litellm.llms import get_cost_for_web_search_request

        # A provider-prefixed model (e.g. gemini/gemini-3.1-flash-lite) may not map under the
        # request's custom_llm_provider. _resolve_model_info re-resolves from the prefix and adopts
        # that provider so the cost is routed and priced with the model_info that was actually
        # resolved, instead of feeding a re-resolved model into the original provider's calculator.
        model_info, resolved_provider = StandardBuiltInToolCostTracking._resolve_model_info(
            model=model, custom_llm_provider=custom_llm_provider, deployment_row=deployment_row
        )

        resolved_usage: Final = StandardBuiltInToolCostTracking._usage_with_anthropic_web_search(
            usage=usage, response_object=response_object
        )

        response_model: Final = _output_item_field(response_object, "model")
        if model_info is not None and resolved_usage is not None and resolved_provider is not None:
            result: Final = get_cost_for_web_search_request(
                custom_llm_provider=resolved_provider,
                usage=resolved_usage,
                model_info=model_info,
                response_model=response_model if isinstance(response_model, str) else None,
                lookup_model_info=StandardBuiltInToolCostTracking._safe_get_model_info,
            )
            if result is not None:
                return result

        calls: Final = StandardBuiltInToolCostTracking._billable_web_search_calls(
            resolved_usage, response_object, zero_is_reported=resolved_provider in _REPORTS_ZERO_WEB_SEARCHES
        )
        web_search_options: Final = standard_built_in_tools_params.get("web_search_options", None)
        rust_cost: Final = (
            None
            if model_info is None
            else rust_web_search_per_call_cost(
                model,
                resolved_provider,
                calls,
                (web_search_options or {}).get("search_context_size", None),
                model_info,
            )
        )
        if rust_cost is not None:
            return rust_cost
        per_call_cost = StandardBuiltInToolCostTracking.get_cost_for_web_search(
            web_search_options=web_search_options,
            model_info=model_info,
        )
        return per_call_cost * calls

    @staticmethod
    def _billable_web_search_calls(usage: Usage | None, response_object: object, *, zero_is_reported: bool) -> int:
        """
        Providers without their own calculator but whose usage carries server_tool_use.web_search_requests
        (OpenAI-compatible providers that report a per-tool count) are billed that many calls on the per-call path.
        """
        reported: Final = None if usage is None else get_web_search_requests_from_usage(usage)
        if isinstance(reported, int) and not isinstance(reported, bool) and reported >= (0 if zero_is_reported else 1):
            return reported
        return StandardBuiltInToolCostTracking._count_web_search_calls(response_object)

    @staticmethod
    def _count_web_search_calls(response_object: object) -> int:
        """
        Number of web searches to bill for on the per-call pricing path.

        Providers that report a request count in usage (gemini, anthropic, xai, vertex) are handled by
        get_cost_for_web_search_request and never reach here. This path prices per call, so it must count
        the web_search_call items, unless the response reports the billable count itself
        (Bedrock's tool_usage.web_search.num_requests, which excludes open_page fetches). Chat-completions
        responses only expose url_citation annotations with no count, so they floor to a single billable search.
        """
        if not isinstance(response_object, ResponsesAPIResponse):
            return 1
        reported: Final = _reported_web_search_requests(response_object)
        if reported is not None:
            return reported
        count: Final = sum(
            1
            for output_item in _response_output_items(response_object)
            if _output_item_type(output_item) == "web_search_call"
        )
        return max(count, 1)

    @staticmethod
    def _image_generation_tool_model(response_object: ResponsesAPIResponse) -> str | None:
        tools: Final[Sequence[object]] = cast(Sequence[object], response_object.tools or ())  # cast-ok: dict tool union
        for tool in tools:
            if _output_item_field(tool, "type") != "image_generation":
                continue
            if isinstance(model := _output_item_field(tool, "model"), str) and model:
                return model
        return None

    @staticmethod
    def _image_generation_svg_tool_model(response_object: ResponsesAPIResponse) -> str | None:
        tools: Final[Sequence[object]] = cast(Sequence[object], response_object.tools or ())  # cast-ok: dict tool union
        for tool in tools:
            if _output_item_field(tool, "type") != "image_generation":
                continue
            if (svg_config := _output_item_field(tool, "svg")) is None:
                continue
            if isinstance(model := _output_item_field(svg_config, "model"), str) and model:
                return model
        return None

    @staticmethod
    def _parse_image_generation_svg_usage(
        raw_svg_usage: object, fallback_svg_model: str | None
    ) -> ImageSVGUsage | None:
        if raw_svg_usage is None:
            return None
        if isinstance(raw_svg_usage, ImageSVGUsage):
            return raw_svg_usage if raw_svg_usage.model else None
        raw_payload: Final[Mapping[str, object]] = (
            cast(Mapping[str, object], raw_svg_usage)  # cast-ok: narrowed by isinstance
            if isinstance(raw_svg_usage, Mapping)
            else {
                field: value
                for field in ("model", "input_tokens", "output_tokens", "reasoning_tokens", "total_tokens")
                if (value := getattr(raw_svg_usage, field, None)) is not None
            }
        )
        model_val: Final = raw_payload.get("model")
        payload: Final[Mapping[str, object]] = (
            {**raw_payload, "model": fallback_svg_model}
            if (not isinstance(model_val, str) or not model_val) and fallback_svg_model
            else raw_payload
        )
        try:
            parsed: Final = ImageSVGUsage.model_validate(payload)
        except ValidationError:
            verbose_logger.debug("Ignoring invalid SVG authoring usage in Responses API image_generation_call")
            return None
        return parsed if parsed.model else None

    @staticmethod
    def _image_generation_svg_usage_cost(
        output_item: object,
        fallback_svg_model: str | None,
        custom_llm_provider: str | None,
    ) -> float:
        raw_svg_usage: Final = _output_item_field(output_item, "svg_usage")
        svg_usage: Final = StandardBuiltInToolCostTracking._parse_image_generation_svg_usage(
            raw_svg_usage, fallback_svg_model
        )
        if svg_usage is None:
            return 0.0
        try:
            prompt_cost, completion_cost = generic_cost_per_token(
                model=svg_usage.model,
                usage=Usage(
                    prompt_tokens=svg_usage.input_tokens,
                    completion_tokens=svg_usage.output_tokens,
                    total_tokens=svg_usage.total_tokens or (svg_usage.input_tokens + svg_usage.output_tokens),
                ),
                custom_llm_provider=custom_llm_provider or "openai",
            )
        except Exception as exc:  # noqa: BLE001  # get_model_info can raise a bare Exception for missing pricing
            verbose_logger.debug(
                "Unable to price Responses API SVG authoring usage for model=%s: %s", svg_usage.model, exc
            )
            return 0.0
        return prompt_cost + completion_cost

    @staticmethod
    def _image_generation_call_cost(output_item: object, tool_model: str, custom_llm_provider: str | None) -> float:
        quality: Final = _output_item_field(output_item, "quality")
        size: Final = _output_item_field(output_item, "size")
        try:
            return default_image_cost_calculator(
                model=tool_model,
                custom_llm_provider=custom_llm_provider,
                quality=quality if isinstance(quality, str) and quality != "auto" else None,
                n=1,
                size=size if isinstance(size, str) and size != "auto" else None,
            )
        except Exception as e:  # noqa: BLE001  # pricing helpers raise bare Exception for unmapped models; bill 0.0
            verbose_logger.debug("Could not price Responses API image_generation_call item: %s", e)
            return 0.0

    @staticmethod
    def _image_generation_token_cost(
        response_object: ResponsesAPIResponse, tool_model: str, custom_llm_provider: str | None
    ) -> float | None:
        tool_usage: Final = _responses_tool_usage(response_object)
        if tool_usage is None or tool_usage.image_gen is None or tool_usage.image_gen.total_tokens <= 0:
            return None
        try:
            model_info: Final = litellm.get_model_info(model=tool_model, custom_llm_provider=custom_llm_provider)
        except Exception as e:  # noqa: BLE001  # get_model_info raises bare Exception for unmapped models; fall back
            verbose_logger.debug("Could not resolve pricing for image tool model %s: %s", tool_model, e)
            return None
        deployment_rates: Final = StandardBuiltInToolCostTracking._image_tool_deployment_rates(tool_model)
        image_gen: Final = tool_usage.image_gen
        input_details: Final = image_gen.input_tokens_details
        output_details: Final = image_gen.output_tokens_details
        counts: Final = (
            ("input_cost_per_token", input_details.text_tokens if input_details else 0),
            ("input_cost_per_image_token", input_details.image_tokens if input_details else 0),
            ("output_cost_per_token", output_details.text_tokens if output_details else 0),
            ("output_cost_per_image_token", output_details.image_tokens if output_details else 0),
        )

        def rate(field: str) -> float:
            configured: Final = deployment_rates.get(field)
            return configured if configured is not None else cast(float, model_info.get(field) or 0)  # cast-ok: price

        input_text, input_image, output_text, output_image = (count if rate(field) else 0 for field, count in counts)
        bill: Final = partial(
            rust_image_tool_token_cost,
            tool_model,
            custom_llm_provider or "",
            row={"litellm_provider": custom_llm_provider or "", **{field: rate(field) for field, _ in counts}},
        )
        # Two queries keep the order Python added the four token types in, so the last bit of the total is the same
        token_cost: Final = (bill(input_text, input_image, 0, output_image) or 0.0) + (
            bill(0, 0, output_text, 0) or 0.0
        )
        priced_at_zero: Final = bool(deployment_rates) and (input_details is not None or output_details is not None)
        return token_cost if token_cost > 0 or priced_at_zero else None

    @staticmethod
    def _image_tool_deployment_rates(tool_model: str) -> Mapping[str, float]:
        """The provider runs the tool model itself, so no deployment is picked for it: the rates of the
        deployments named after the tool model apply only when every one of them configures the same ones."""
        from litellm.router_rust.surface.replay import operator_registries

        deployments: Final = itertools.chain.from_iterable(
            registry._core_model_list  # pyright: ignore[reportPrivateUsage]  # the live list
            for registry in operator_registries()
        )
        configured: Final = frozenset(
            tuple(
                _first_set(_output_item_field(deployment.get(section), field) for section in _IMAGE_TOOL_RATE_SECTIONS)
                for field in _IMAGE_TOOL_RATE_FIELDS
            )
            for deployment in deployments
            if deployment.get("model_name") == tool_model
        )
        if len(configured) != 1:
            return {}
        return {
            field: float(value)
            for field, value in zip(_IMAGE_TOOL_RATE_FIELDS, next(iter(configured)), strict=True)
            if isinstance(value, int | float)
        }

    @staticmethod
    def _handle_image_generation_cost(response_object: object, custom_llm_provider: str | None) -> float:
        if not isinstance(response_object, ResponsesAPIResponse):
            return 0.0
        output: Final[Sequence[object]] = cast(Sequence[object], response_object.output)  # cast-ok: isinstance-narrowed
        completed_items: Final = tuple(
            output_item
            for output_item in output
            if _output_item_type(output_item) == "image_generation_call"
            and _output_item_field(output_item, "status") == "completed"
        )
        if not completed_items:
            return 0.0
        svg_tool_model: Final = StandardBuiltInToolCostTracking._image_generation_svg_tool_model(response_object)
        svg_authoring_cost: Final = sum(
            StandardBuiltInToolCostTracking._image_generation_svg_usage_cost(
                output_item, svg_tool_model, custom_llm_provider
            )
            for output_item in completed_items
        )
        tool_model: Final = StandardBuiltInToolCostTracking._image_generation_tool_model(response_object)
        if tool_model is None:
            verbose_logger.debug("Responses API image_generation_call has no tools[].model to price, billing 0.0")
            return svg_authoring_cost
        token_cost: Final = StandardBuiltInToolCostTracking._image_generation_token_cost(
            response_object, tool_model, custom_llm_provider
        )
        if token_cost is not None:
            return token_cost + svg_authoring_cost
        return svg_authoring_cost + sum(
            StandardBuiltInToolCostTracking._image_generation_call_cost(output_item, tool_model, custom_llm_provider)
            for output_item in completed_items
        )

    @staticmethod
    def _handle_file_search_cost(
        model: str,
        custom_llm_provider: str | None,
        standard_built_in_tools_params: StandardBuiltInToolsParams,
        deployment_row: ModelInfo | None = None,
        calls: int = 1,
    ) -> float:
        """Handle file search cost calculation."""
        model_info: Final = deployment_row or StandardBuiltInToolCostTracking._safe_get_model_info(
            model=model, custom_llm_provider=custom_llm_provider
        )
        file_search_usage: Final[FileSearchTool | None] = standard_built_in_tools_params.get("file_search") or None

        # Convert model_info to dict and extract usage parameters
        model_info_dict: Final = dict(model_info) if model_info is not None else None
        storage_gb, days = StandardBuiltInToolCostTracking._extract_file_search_params(file_search_usage)
        rust_cost: Final = rust_file_search_cost(
            model,
            custom_llm_provider,
            None if storage_gb is None or days is None else (storage_gb, days),
            model_info_dict,
            requested=file_search_usage is not None,
        )
        if rust_cost is not None:
            return rust_cost

        return StandardBuiltInToolCostTracking.get_cost_for_file_search(
            file_search=file_search_usage,
            provider=custom_llm_provider,
            model_info=model_info_dict,
            storage_gb=storage_gb,
            days=days,
            calls=calls,
        )

    @staticmethod
    def _count_file_search_calls(response_object: object, custom_llm_provider: str | None) -> int:
        if not isinstance(response_object, ResponsesAPIResponse) or custom_llm_provider != LlmProviders.OPENAI.value:
            return 1
        return sum(
            _output_item_type(output_item) == "file_search_call"
            and _output_item_field(output_item, "status") != "searching"
            for output_item in _response_output_items(response_object)
        )

    @staticmethod
    def _handle_azure_assistant_costs(
        model: str,
        custom_llm_provider: str | None,
        standard_built_in_tools_params: StandardBuiltInToolsParams,
        deployment_row: ModelInfo | None = None,
    ) -> float:
        """Handle Azure assistant features cost calculation."""
        if custom_llm_provider != "azure":
            return 0.0

        rust_cost: Final = StandardBuiltInToolCostTracking._rust_azure_assistant_costs(
            model, standard_built_in_tools_params, deployment_row
        )
        if rust_cost is not None:
            return rust_cost

        model_info: Final = deployment_row or StandardBuiltInToolCostTracking._safe_get_model_info(
            model=model, custom_llm_provider=custom_llm_provider
        )

        total_cost = 0.0
        total_cost += StandardBuiltInToolCostTracking._get_vector_store_cost(
            model_info, custom_llm_provider, standard_built_in_tools_params
        )
        total_cost += StandardBuiltInToolCostTracking._get_computer_use_cost(
            model_info, custom_llm_provider, standard_built_in_tools_params
        )
        total_cost += StandardBuiltInToolCostTracking._get_code_interpreter_cost(
            model_info, custom_llm_provider, standard_built_in_tools_params
        )

        return total_cost

    @staticmethod
    def _rust_azure_assistant_costs(
        model: str, standard_built_in_tools_params: StandardBuiltInToolsParams, deployment_row: ModelInfo | None = None
    ) -> float | None:
        """The Rust cost core's price for the add-ons. None when a count is not a plain number, which Python reads
        its own way."""
        vector_store_usage: Final[object] = standard_built_in_tools_params.get("vector_store_usage", None)
        storage: Final = _stored_gigabyte_days(vector_store_usage) if vector_store_usage else None
        if storage is _NOT_PLAIN_NUMBERS:
            return None
        input_tokens, output_tokens = StandardBuiltInToolCostTracking._extract_token_counts(
            standard_built_in_tools_params.get("computer_use_usage", {})
        )
        sessions: Final = StandardBuiltInToolCostTracking._safe_convert_to_int(
            standard_built_in_tools_params.get("code_interpreter_sessions", None)
        )
        return rust_azure_assistant_tools_cost(
            model,
            storage,
            (input_tokens or 0, output_tokens or 0),
            sessions or 0,
            row=None if deployment_row is None else dict(deployment_row),
        )

    @staticmethod
    def _extract_file_search_params(
        file_search_usage: object,
    ) -> tuple[float | None, float | None]:
        """Extract and convert file search parameters safely."""
        storage_gb = None
        days = None

        if isinstance(file_search_usage, dict):
            storage_gb_val: Final = file_search_usage.get("storage_gb")
            days_val: Final = file_search_usage.get("days")

            if storage_gb_val is not None:
                try:
                    storage_gb = float(storage_gb_val)
                except (TypeError, ValueError):
                    storage_gb = None

            if days_val is not None:
                try:
                    days = float(days_val)
                except (TypeError, ValueError):
                    days = None

        return storage_gb, days

    @staticmethod
    def _get_vector_store_cost(
        model_info: ModelInfo | None,
        custom_llm_provider: str | None,
        standard_built_in_tools_params: StandardBuiltInToolsParams,
    ) -> float:
        """Calculate vector store cost."""
        vector_store_usage: Final = standard_built_in_tools_params.get("vector_store_usage", None)
        if not vector_store_usage:
            return 0.0

        model_info_dict: Final = dict(model_info) if model_info is not None else None
        vector_store_dict: Final = vector_store_usage if isinstance(vector_store_usage, dict) else {}

        return StandardBuiltInToolCostTracking.get_cost_for_vector_store(
            vector_store_usage=vector_store_dict,
            provider=custom_llm_provider,
            model_info=model_info_dict,
        )

    @staticmethod
    def _get_computer_use_cost(
        model_info: ModelInfo | None,
        custom_llm_provider: str | None,
        standard_built_in_tools_params: StandardBuiltInToolsParams,
    ) -> float:
        """Calculate computer use cost."""
        computer_use_usage: Final = standard_built_in_tools_params.get("computer_use_usage", {})
        if not computer_use_usage:
            return 0.0

        model_info_dict: Final = dict(model_info) if model_info is not None else None
        (
            input_tokens,
            output_tokens,
        ) = StandardBuiltInToolCostTracking._extract_token_counts(computer_use_usage)

        return StandardBuiltInToolCostTracking.get_cost_for_computer_use(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            provider=custom_llm_provider,
            model_info=model_info_dict,
        )

    @staticmethod
    def _get_code_interpreter_cost(
        model_info: ModelInfo | None,
        custom_llm_provider: str | None,
        standard_built_in_tools_params: Mapping[str, object],
    ) -> float:
        """Calculate code interpreter cost."""
        code_interpreter_sessions: Final = standard_built_in_tools_params.get("code_interpreter_sessions", None)
        if not code_interpreter_sessions:
            return 0.0

        model_info_dict: Final = dict(model_info) if model_info is not None else None
        sessions: Final = StandardBuiltInToolCostTracking._safe_convert_to_int(code_interpreter_sessions)

        return StandardBuiltInToolCostTracking.get_cost_for_code_interpreter(
            sessions=sessions,
            provider=custom_llm_provider,
            model_info=model_info_dict,
        )

    @staticmethod
    def _extract_token_counts(
        computer_use_usage: object,
    ) -> tuple[int | None, int | None]:
        """Extract and convert token counts safely."""
        input_tokens = None
        output_tokens = None

        if isinstance(computer_use_usage, dict):
            input_tokens_val: Final = computer_use_usage.get("input_tokens")
            output_tokens_val: Final = computer_use_usage.get("output_tokens")

            input_tokens = StandardBuiltInToolCostTracking._safe_convert_to_int(input_tokens_val)
            output_tokens = StandardBuiltInToolCostTracking._safe_convert_to_int(output_tokens_val)

        return input_tokens, output_tokens

    @staticmethod
    def _safe_convert_to_int(value: object) -> int | None:
        """Safely convert a value to int."""
        if isinstance(value, (int, float, str)):
            try:
                return int(value)
            except (TypeError, ValueError):
                return None
        return None

    @staticmethod
    def _usage_with_anthropic_web_search(usage: Usage | None, response_object: object) -> Usage | None:
        """Return a Usage carrying server_tool_use.web_search_requests sourced from a
        raw Anthropic /v1/messages response dict when the reconstructed Usage dropped
        it (or was never supplied). The original Usage is returned unchanged when it
        already exposes the field or the response is not an Anthropic dict."""
        if usage is not None and (get_web_search_requests_from_usage(usage) is not None):
            return usage
        web_search_requests: Final = get_anthropic_web_search_requests_from_response(response_object)
        if web_search_requests is None:
            return usage
        server_tool_use: Final = ServerToolUse(web_search_requests=web_search_requests)
        if usage is None:
            return Usage(server_tool_use=server_tool_use)
        return usage.model_copy(update={"server_tool_use": server_tool_use})

    @staticmethod
    def response_object_includes_web_search_call(
        response_object: object, usage: Usage | None = None, custom_llm_provider: str | None = None
    ) -> bool:
        """
        Check if the response object includes a web search call.

        This covers:
        - Chat Completion Response (ModelResponse)
        - ResponsesAPIResponse (streaming + non-streaming)
        - Anthropic /v1/messages raw response dict
        """
        from litellm.types.utils import PromptTokensDetailsWrapper

        if get_anthropic_web_search_requests_from_response(response_object) is not None:
            return True

        if isinstance(response_object, ModelResponse):
            if StandardBuiltInToolCostTracking.response_reports_web_search_through_annotations(
                response_object=response_object, custom_llm_provider=custom_llm_provider
            ):
                return True
            if usage is not None:
                # Vertex AI Gemini uses usage.prompt_tokens_details.web_search_requests
                if (
                    hasattr(usage, "prompt_tokens_details")
                    and usage.prompt_tokens_details is not None
                    and isinstance(usage.prompt_tokens_details, PromptTokensDetailsWrapper)
                    and hasattr(usage.prompt_tokens_details, "web_search_requests")
                    and usage.prompt_tokens_details.web_search_requests is not None
                ):
                    return True
                # Anthropic Claude (direct API and Vertex AI) uses server_tool_use.web_search_requests.
                # Without this check, Claude ModelResponse always falls through to return False
                # and _handle_web_search_cost() is never called.
                if get_web_search_requests_from_usage(usage) is not None:
                    return True
                # xAI reports usage.server_side_tool_usage_details.web_search_calls; a searched
                # answer with no url_citation annotations has no other chat-path signal
                if _usage_reports_server_side_web_search_calls(usage):
                    return True
            return False
        elif isinstance(response_object, ResponsesAPIResponse):
            # response api explicitly includes web_search_call in the output
            if StandardBuiltInToolCostTracking.response_includes_output_type(
                response_object=response_object, output_type="web_search_call"
            ):
                return True
            reported: Final = _reported_web_search_requests(response_object)
            return reported is not None and reported > 0
        elif usage is not None:
            if get_web_search_requests_from_usage(usage) is not None or (
                hasattr(usage, "prompt_tokens_details")
                and usage.prompt_tokens_details is not None
                and isinstance(usage.prompt_tokens_details, PromptTokensDetailsWrapper)
                and hasattr(usage.prompt_tokens_details, "web_search_requests")
                and usage.prompt_tokens_details.web_search_requests is not None
            ):
                return True
            if _usage_reports_server_side_web_search_calls(usage):
                return True

        return False

    @staticmethod
    def response_object_includes_file_search_call(
        response_object: object,
    ) -> bool:
        """
        Check if the response object includes a file search call.

        This covers:
            - Chat Completion Response (ModelResponse)
            - ResponsesAPIResponse (streaming + non-streaming)
        """
        if isinstance(response_object, ModelResponse):
            # chat completions only include file_citation annotations when a file search call is made
            return StandardBuiltInToolCostTracking.response_includes_annotation_type(
                response_object=response_object, annotation_type="file_citation"
            )
        elif isinstance(response_object, ResponsesAPIResponse):
            # response api explicitly includes file_search_call in the output
            return StandardBuiltInToolCostTracking.response_includes_output_type(
                response_object=response_object, output_type="file_search_call"
            )
        return False

    @staticmethod
    def response_reports_web_search_through_annotations(
        response_object: ModelResponse, custom_llm_provider: object
    ) -> bool:
        """``url_citation`` annotations mean a web search ran, except on Bedrock, where Converse also cites the
        caller's own search results with them."""
        return custom_llm_provider != LlmProviders.BEDROCK.value and (
            StandardBuiltInToolCostTracking.response_includes_annotation_type(
                response_object=response_object, annotation_type="url_citation"
            )
        )

    @staticmethod
    def response_includes_annotation_type(
        response_object: ModelResponse,
        annotation_type: Literal["url_citation", "file_citation"],
    ) -> bool:
        if isinstance(response_object, ModelResponse):
            for choice in response_object.choices:
                message: Message | None = getattr(choice, "message", None)
                if message is None:
                    continue
                annotations: list[ChatCompletionAnnotation] | None = getattr(message, "annotations", None)
                if annotations:
                    for annotation in annotations:
                        if annotation.get("type", None) == annotation_type:
                            return True
        return False

    @staticmethod
    def response_includes_output_type(
        response_object: ResponsesAPIResponse,
        output_type: Literal["web_search_call", "file_search_call"],
    ) -> bool:
        """
        Check if the ResponsesAPIResponse includes one of the specified output types.

        This is used for cost tracking of built-in tools.

        Args:
            response_object: The ResponsesAPIResponse object to check.
            output_type: The type of output to check for.

        Returns:
            True if the ResponsesAPIResponse includes one of the specified output types, False otherwise.
        """
        return any(
            _output_item_type(output_item) == output_type for output_item in _response_output_items(response_object)
        )

    @staticmethod
    def _safe_get_model_info(model: str, custom_llm_provider: str | None = None) -> ModelInfo | None:
        try:
            return litellm.get_model_info(model=model, custom_llm_provider=custom_llm_provider)
        except Exception:
            return None

    @staticmethod
    def get_cost_for_web_search(
        web_search_options: WebSearchOptions | None = None,
        model_info: ModelInfo | None = None,
    ) -> float:
        """
        If request includes `web_search_options`, calculate the cost of the web search.
        """
        web_search_options = web_search_options or {}
        if model_info is None:
            return 0.0

        search_context_raw: Final = model_info.get("search_context_cost_per_query")
        search_context_pricing: Final[SearchContextCostPerQuery] = search_context_raw or SearchContextCostPerQuery()
        if web_search_options.get("search_context_size", None) == "low":
            return search_context_pricing.get("search_context_size_low", 0.0)
        elif web_search_options.get("search_context_size", None) == "medium":
            return search_context_pricing.get("search_context_size_medium", 0.0)
        elif web_search_options.get("search_context_size", None) == "high":
            return search_context_pricing.get("search_context_size_high", 0.0)
        return StandardBuiltInToolCostTracking.get_default_cost_for_web_search(model_info)

    @staticmethod
    def get_default_cost_for_web_search(
        model_info: ModelInfo | None = None,
    ) -> float:
        """
        If no web search options are provided, use the `search_context_size_medium` pricing.

        https://platform.openai.com/docs/pricing#web-search
        """
        if model_info is None:
            return 0.0
        search_context_raw: Final = model_info.get("search_context_cost_per_query")
        search_context_pricing: Final[SearchContextCostPerQuery] = search_context_raw or SearchContextCostPerQuery()
        return search_context_pricing.get("search_context_size_medium", 0.0)

    @staticmethod
    def get_cost_for_file_search(
        file_search: FileSearchTool | None = None,
        provider: str | None = None,
        model_info: dict | None = None,
        storage_gb: float | None = None,
        days: float | None = None,
        calls: int = 1,
    ) -> float:
        """ "
        OpenAI: $2.50/1k calls
        Azure: $0.1 USD per 1 GB/Day (storage-based pricing)

        Doc: https://platform.openai.com/docs/pricing#built-in-tools
        """
        if file_search is None:
            return 0.0

        # Check if model-specific pricing is available
        if model_info and "file_search_cost_per_gb_per_day" in model_info and provider == "azure":
            if storage_gb and days:
                return storage_gb * days * model_info["file_search_cost_per_gb_per_day"]
        elif model_info and "file_search_cost_per_1k_calls" in model_info:
            return calls * model_info["file_search_cost_per_1k_calls"]

        # Azure has storage-based pricing for file search
        if provider == "azure":
            from litellm.constants import AZURE_FILE_SEARCH_COST_PER_GB_PER_DAY

            if storage_gb and days:
                return storage_gb * days * AZURE_FILE_SEARCH_COST_PER_GB_PER_DAY
            # Default to 0 if no storage info provided
            return 0.0

        # Default to OpenAI pricing (per-call based)
        return calls * OPENAI_FILE_SEARCH_COST_PER_1K_CALLS

    @staticmethod
    def get_cost_for_vector_store(
        vector_store_usage: dict | None = None,
        provider: str | None = None,
        model_info: dict[str, object] | None = None,
    ) -> float:
        """
        Calculate cost for vector store usage.

        Azure charges based on storage size and duration.
        """
        if vector_store_usage is None:
            return 0.0

        storage_gb: Final = vector_store_usage.get("storage_gb", 0.0)
        days: Final = vector_store_usage.get("days", 0.0)

        # Check if model-specific pricing is available
        if model_info and "vector_store_cost_per_gb_per_day" in model_info:
            return storage_gb * days * model_info["vector_store_cost_per_gb_per_day"]

        # Azure has different pricing structure for vector store
        if provider == "azure":
            from litellm.constants import AZURE_VECTOR_STORE_COST_PER_GB_PER_DAY

            return storage_gb * days * AZURE_VECTOR_STORE_COST_PER_GB_PER_DAY

        # OpenAI doesn't charge separately for vector store (included in embeddings)
        return 0.0

    @staticmethod
    def get_cost_for_computer_use(
        input_tokens: int | None = None,
        output_tokens: int | None = None,
        provider: str | None = None,
        model_info: dict | None = None,
    ) -> float:
        """
        Calculate cost for computer use feature.

        Azure: $0.003 USD per 1K input tokens, $0.012 USD per 1K output tokens
        """
        if provider == "azure" and (input_tokens or output_tokens):
            # Check if model-specific pricing is available
            if model_info:
                input_cost: Final = model_info.get("computer_use_input_cost_per_1k_tokens", 0.0)
                output_cost: Final = model_info.get("computer_use_output_cost_per_1k_tokens", 0.0)
                if input_cost or output_cost:
                    total_cost = 0.0
                    if input_tokens:
                        total_cost += (input_tokens / 1000.0) * input_cost
                    if output_tokens:
                        total_cost += (output_tokens / 1000.0) * output_cost
                    return total_cost

            # Azure default pricing
            from litellm.constants import (
                AZURE_COMPUTER_USE_INPUT_COST_PER_1K_TOKENS,
                AZURE_COMPUTER_USE_OUTPUT_COST_PER_1K_TOKENS,
            )

            total_cost = 0.0
            if input_tokens:
                total_cost += (input_tokens / 1000.0) * AZURE_COMPUTER_USE_INPUT_COST_PER_1K_TOKENS
            if output_tokens:
                total_cost += (output_tokens / 1000.0) * AZURE_COMPUTER_USE_OUTPUT_COST_PER_1K_TOKENS
            return total_cost

        # OpenAI doesn't charge separately for computer use yet
        return 0.0

    @staticmethod
    def _get_code_interpreter_cost_from_model_map(
        provider: str,
    ) -> float | None:
        """
        Get code interpreter cost per session from model cost map.
        """
        import litellm

        try:
            container_model: Final = f"{provider}/container"
            model_info: Final = litellm.get_model_info(model=container_model, custom_llm_provider=provider)
            model_key = model_info.get("key") if isinstance(model_info, dict) else getattr(model_info, "key", None)

            if model_key and model_key in litellm.model_cost:
                return litellm.model_cost[model_key].get("code_interpreter_cost_per_session")

        except Exception:
            pass

        return None

    @staticmethod
    def get_cost_for_code_interpreter(
        sessions: int | None = None,
        provider: str | None = None,
        model_info: dict | None = None,
    ) -> float:
        """
        Calculate cost for code interpreter feature.

        Azure: $0.03 USD per session (from model cost map)
        OpenAI: $0.03 USD per session (from model cost map)
        """
        if sessions is None or sessions == 0:
            return 0.0

        # Check if model-specific pricing is available
        if model_info and "code_interpreter_cost_per_session" in model_info:
            return sessions * model_info["code_interpreter_cost_per_session"]

        # Try to get cost from model cost map for any provider
        if provider:
            cost_per_session: Final = StandardBuiltInToolCostTracking._get_code_interpreter_cost_from_model_map(
                provider=provider
            )
            if cost_per_session is not None:
                return sessions * cost_per_session

        return 0.0

    @staticmethod
    def get_web_search_options(kwargs: Mapping[str, object]) -> WebSearchOptions | None:
        web_search_options: Final = kwargs.get("web_search_options")
        if isinstance(web_search_options, dict):
            return WebSearchOptions(**cast(WebSearchOptions, web_search_options))

        tools: Final = StandardBuiltInToolCostTracking._get_tools_from_kwargs(
            kwargs=kwargs, tool_type="web_search_preview"
        ) or StandardBuiltInToolCostTracking._get_tools_from_kwargs(kwargs=kwargs, tool_type="web_search")
        if tools:
            # Look for web search tool in the tools array
            for tool in tools:
                if isinstance(tool, dict):
                    if StandardBuiltInToolCostTracking._is_web_search_tool_call(tool):
                        return WebSearchOptions(**cast(WebSearchOptions, tool))
        return None

    _get_web_search_options = get_web_search_options

    @staticmethod
    def _get_tools_from_kwargs(kwargs: Mapping[str, object], tool_type: str) -> Sequence[object] | None:
        tools: Final = kwargs.get("tools")
        return cast(Sequence[object], tools) if isinstance(tools, (list, tuple)) else None

    @staticmethod
    def get_file_search_tool_call(kwargs: Mapping[str, object]) -> FileSearchTool | None:
        tools: Final = StandardBuiltInToolCostTracking._get_tools_from_kwargs(kwargs, "file_search")
        if tools:
            for tool in tools:
                if isinstance(tool, dict):
                    if StandardBuiltInToolCostTracking._is_file_search_tool_call(tool):
                        return FileSearchTool(**cast(FileSearchTool, tool))
        return None

    _get_file_search_tool_call = get_file_search_tool_call

    @staticmethod
    def _is_web_search_tool_call(tool: Mapping[str, object]) -> bool:
        if tool.get("type", None) == "web_search_preview":
            return True
        if tool.get("type", None) == "web_search":
            return True
        if "search_context_size" in tool:
            return True
        return False

    @staticmethod
    def _is_file_search_tool_call(tool: Mapping[str, object]) -> bool:
        if tool.get("type", None) == "file_search":
            return True
        return False
