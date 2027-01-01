"""
Emulated file_search for providers that don't support the tool natively.

Flow:
  1. Convert file_search tools to a single function tool definition.
  2. Call the provider with the function tool.
  3. If the provider issues a file_search function_call, execute vector search
     via litellm.vector_stores.main.asearch().
  4. Feed results back and get the final answer.
  5. Wrap everything in OpenAI Responses-API format:
       [file_search_call output item] + [message output item with file_citation annotations]
"""

import json
import time
import uuid
from asyncio import CancelledError
from collections.abc import Generator, Iterable, Mapping, Sequence
from contextlib import contextmanager
from itertools import chain
from typing import Final, Literal, TypeAlias, cast  # noqa: TID251  # see cast-ok markers

from pydantic import TypeAdapter

from litellm._internal_context import is_internal_call
from litellm._logging import verbose_logger
from litellm.litellm_core_utils.core_helpers import require_attributes
from litellm.litellm_core_utils.hidden_params import served_from_cache
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.litellm_core_utils.prompt_templates.mid_conversation_system import parts_of
from litellm.responses.mcp.round_billing import billed_for_every_round, summed_cost_breakdown
from litellm.responses.streaming_iterator import AssembledResponsesAPIStreamingIterator
from litellm.types.llms.openai import ResponseOutputItem, ResponsesAPIResponse
from litellm.types.utils import CostBreakdown
from litellm.types.vector_stores import VectorStoreSearchResult

# Keep ToolParam broad so we stay compatible with both dict and Pydantic forms
ToolParam: TypeAlias = object

FILE_SEARCH_FUNCTION_NAME: Final = "litellm_file_search"

_DECODED_JSON: Final = TypeAdapter(object)


# ---------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# Tool conversion
# ---------------------------------------------------------------------------


def _build_function_tool(vector_store_ids: list[str]) -> dict[str, object]:
    """
    Create a Responses API function-tool definition that describes file search.
    The function accepts one or more natural-language queries (like OpenAI's native
    file_search); LiteLLM runs the actual vector search against the configured
    vector stores.

    Note: Uses Responses API format (name/description/parameters at top level),
    NOT Chat Completion format (nested under "function"), so that the
    LiteLLMCompletionResponsesConfig transformation picks up name and description.
    """
    return {
        "type": "function",
        "name": FILE_SEARCH_FUNCTION_NAME,
        "description": (
            "Search the knowledge base for information relevant to the query. "
            "Use this whenever you need to look up specific facts, documents, "
            "or content from the vector store. You can provide multiple queries "
            "to search for different aspects of the information."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "queries": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": (
                        "One or more search queries to look up in the vector store. "
                        "Multiple queries help find comprehensive information from "
                        "different angles."
                    ),
                },
                "vector_store_id": {
                    "type": "string",
                    "description": "ID of the vector store to search.",
                    "enum": vector_store_ids,
                },
            },
            "required": ["queries"],
        },
    }


def replace_file_search_tools(
    tools: Iterable[ToolParam] | None,
) -> tuple[list[object], list[str]]:
    """
    Replace all file_search tools with a single function tool.

    Returns:
        (new_tools_list, all_vector_store_ids)
    """
    non_file_search: Final[list[object]] = []
    vector_store_ids: Final[list[str]] = []

    for tool in tools or []:
        if isinstance(tool, dict) and tool.get("type") == "file_search":
            ids = tool.get("vector_store_ids") or []
            vector_store_ids.extend(ids)
        else:
            non_file_search.append(tool)

    # Deduplicate while preserving order
    unique_ids: Final[list[str]] = list(dict.fromkeys(vector_store_ids))
    if unique_ids:
        non_file_search.append(_build_function_tool(unique_ids))

    return non_file_search, unique_ids


# ---------------------------------------------------------------------------
# Search execution
# ---------------------------------------------------------------------------


async def _run_vector_searches(
    queries: list[str],
    vector_store_ids: list[str],
) -> tuple[list[str], list[VectorStoreSearchResult]]:
    """
    Run `asearch` against all vector stores for all queries and collect results.

    Args:
        queries: List of search queries to execute (like OpenAI's multi-query approach)
        vector_store_ids: Vector store IDs to search

    Returns:
        (queries_list, combined_results)
    """
    import litellm.vector_stores.main as vs_main

    all_results: Final[list[VectorStoreSearchResult]] = []
    ids_to_search: Final = vector_store_ids

    # Execute each query against all vector stores
    for query in queries:
        for vs_id in ids_to_search:
            try:
                response = await vs_main.asearch(
                    vector_store_id=vs_id,
                    query=query,
                )
                results_data = response.get("data") if isinstance(response, dict) else getattr(response, "data", None)
                if results_data:
                    all_results.extend(results_data)
            except Exception as exc:
                verbose_logger.warning(
                    "file_search emulated: search failed for query='%s', vector_store_id='%s': %s",
                    query,
                    vs_id,
                    exc,
                )

    return queries, all_results


# ---------------------------------------------------------------------------
# Result formatting
# ---------------------------------------------------------------------------


def _get_field(result: object, key: str, default: object = None) -> object:
    """Read a field from either a dict/TypedDict or an attribute-based object."""
    if isinstance(result, dict):
        return result.get(key, default)
    return getattr(result, key, default)


def _joined_content_text(result: object) -> str:
    """Concatenate the text of every content chunk on a search result."""
    content_items: Final = cast(Iterable[object], _get_field(result, "content") or [])  # cast-ok: iterated as today
    text_chunks: Final = [c.get("text", "") if isinstance(c, dict) else getattr(c, "text", "") for c in content_items]
    return " ".join(t for t in text_chunks if t)


def _format_search_results_as_tool_output(
    results: list[VectorStoreSearchResult],
) -> str:
    """Serialize search results into a string to pass back as the tool's output."""
    if not results:
        return "No results found in the vector store."

    parts: Final[list[str]] = []
    for i, result in enumerate(results, 1):
        score = _get_field(result, "score")
        file_id = _get_field(result, "file_id")
        filename = _get_field(result, "filename")
        text = _joined_content_text(result)

        header = f"[Result {i}"
        if filename:
            header += f" | {filename}"
        if file_id:
            header += f" | file_id={file_id}"
        if score is not None:
            header += f" | score={score:.3f}"
        header += "]"

        parts.append(f"{header}\n{text}")

    return "\n\n".join(parts)


def _build_search_results_for_include(
    results: list[VectorStoreSearchResult],
) -> list[dict[str, object]]:
    """
    Convert VectorStoreSearchResult objects to the format expected in
    file_search_call.search_results (mirrors OpenAI's include= format).

    All chunks are returned — no deduplication by file_id — matching the
    behaviour of OpenAI's native file_search which surfaces every relevant
    chunk even when multiple chunks originate from the same document.
    """
    formatted: Final[list[dict[str, object]]] = []
    for result in results:
        file_id = _get_field(result, "file_id") or ""
        text = _joined_content_text(result)
        formatted.append(
            {
                "file_id": file_id,
                "filename": _get_field(result, "filename") or "",
                "score": _get_field(result, "score"),
                "text": text,
                "attributes": _get_field(result, "attributes") or {},
            }
        )
    return formatted


def _build_file_search_call_output(
    call_id: str,
    queries: list[str],
    results: list[VectorStoreSearchResult] | None = None,
    include_search_results: bool = False,
) -> dict[str, object]:
    """Build the file_search_call output item (mirrors OpenAI's format).

    Args:
        call_id: Unique ID for this file_search call.
        queries: List of search queries used.
        results: The raw search results (used when include_search_results=True).
        include_search_results: Populate search_results when the caller passed
            ``include=["file_search_call.results"]``.
    """
    search_results = None
    if include_search_results and results:
        search_results = _build_search_results_for_include(results)
    return {
        "type": "file_search_call",
        "id": call_id,
        "status": "completed",
        "queries": queries,
        "search_results": search_results,
    }


def _build_file_citation_annotations(
    results: list[VectorStoreSearchResult],
    text: str,
) -> list[dict[str, object]]:
    """
    Build file_citation annotations for the text.
    Each result with a file_id gets a citation at the end of the text.
    """
    annotations: Final[list[dict[str, object]]] = []
    index: Final = len(text)  # cite at end of text block
    seen_file_ids: Final[set[object]] = set()

    for result in results:
        file_id = _get_field(result, "file_id")
        filename = _get_field(result, "filename")
        if not file_id or file_id in seen_file_ids:
            continue
        seen_file_ids.add(file_id)
        annotations.append(
            {
                "type": "file_citation",
                "index": index,
                "file_id": file_id,
                "filename": filename or "",
            }
        )

    return annotations


def _answer_status(response: ResponsesAPIResponse) -> Literal["completed", "incomplete"]:
    return "incomplete" if getattr(response, "status", None) == "incomplete" else "completed"


def _build_message_output(
    response_text: str,
    results: list[VectorStoreSearchResult],
    status: Literal["completed", "incomplete"] = "completed",
) -> dict[str, object]:
    """Build the message output item with optional file_citation annotations."""
    annotations: Final = _build_file_citation_annotations(results, response_text)
    return {
        "id": f"msg_{uuid.uuid4().hex[:24]}",
        "type": "message",
        "role": "assistant",
        "status": status,
        "content": [
            {
                "type": "output_text",
                "text": response_text,
                "annotations": annotations,
            }
        ],
    }


def _output_texts(item: object) -> Iterable[str]:
    if _get_field(item, "type") != "message":
        return
    for block in parts_of(_get_field(item, "content")):
        if _get_field(block, "type") == "output_text":
            raw = _get_field(block, "text")
            yield "" if raw is None else str(raw)


def _extract_text_from_responses_output(response: ResponsesAPIResponse) -> str:
    """
    Pull the assistant's text from the provider's response. A model that thinks
    between sentences gets one message item per stretch of text, so the answer
    is every message item's text in order.
    """
    return "".join(chain.from_iterable(map(_output_texts, parts_of(response.output))))


def _synthesize_responses_api_response(
    original_response: ResponsesAPIResponse,
    file_search_call_output: dict[str, object],
    message_output: dict[str, object],
    first_response: ResponsesAPIResponse | None = None,
    first_breakdown: CostBreakdown | None = None,
    final_breakdown: CostBreakdown | None = None,
) -> ResponsesAPIResponse:
    """
    Return a new ResponsesAPIResponse with:
      output[0] = file_search_call item
      output[1] = message item (with citations)

    When first_response is provided, the response carries the usage and cost of
    both provider calls, so billing sees the whole emulated request.
    """
    synthesized_output: Final[list[dict[str, object]]] = [file_search_call_output, message_output]
    status: Final = _answer_status(original_response)
    synthesized: Final = ResponsesAPIResponse(
        id=getattr(original_response, "id", f"resp_{uuid.uuid4().hex}"),
        object="response",
        created_at=getattr(original_response, "created_at", int(time.time())),
        status=status,
        incomplete_details=getattr(original_response, "incomplete_details", None) if status == "incomplete" else None,
        model=getattr(original_response, "model", ""),
        output=cast(list[ResponseOutputItem | dict[str, object]], synthesized_output),  # cast-ok: list is invariant
        usage=getattr(original_response, "usage", None),
        error=None,
    )
    if hasattr(original_response, "_hidden_params"):
        synthesized.hidden_params = dict(getattr(original_response, "_hidden_params") or {})
    if first_response is None:
        return synthesized
    return billed_for_every_round(
        first=first_response, first_breakdown=first_breakdown, final=synthesized, final_breakdown=final_breakdown
    )


def _round_breakdown(kwargs: Mapping[str, object]) -> CostBreakdown | None:
    logging_obj: Final = kwargs.get("litellm_logging_obj")
    return logging_obj.cost_breakdown if isinstance(logging_obj, LiteLLMLoggingObj) else None


def _as_requested(
    response: ResponsesAPIResponse, kwargs: Mapping[str, object]
) -> ResponsesAPIResponse | AssembledResponsesAPIStreamingIterator:
    if kwargs.get("stream") is not True:
        return response
    return AssembledResponsesAPIStreamingIterator(
        response=response,
        logging_obj=cast(LiteLLMLoggingObj, kwargs["litellm_logging_obj"]),  # cast-ok: responses() always sets it
        litellm_metadata=cast(Mapping[str, object] | None, kwargs.get("litellm_metadata")),  # cast-ok: router metadata
        custom_llm_provider=cast(str | None, kwargs.get("custom_llm_provider")),  # cast-ok: responses() resolved it
    )


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


@contextmanager
def _first_round_billed_on_failure(logging_obj: object, first_response: ResponsesAPIResponse) -> Generator[None]:
    try:
        yield
    except (Exception, CancelledError):
        if isinstance(logging_obj, LiteLLMLoggingObj) and not served_from_cache(first_response):
            rounds: Final = (logging_obj.served_round(first_response), logging_obj.round_recorded_for_failure())
            logging_obj.record_served_rounds_for_failure(tuple(served for served in rounds if served is not None))
        raise


async def _call_aresponses(input, model: str, tools, **kwargs):  # pragma: no cover – thin wrapper for patching in tests
    from litellm.responses.main import aresponses  # noqa: TID251  # inner call must not re-enter file-search emulation

    return await aresponses(input=input, model=model, tools=tools, **kwargs)


def _prepare_emulated_file_search_call(
    kwargs: dict[str, object],
) -> tuple[bool, dict[str, object]]:
    raw_include: Final = kwargs.get("include") or []
    include_items: Final[list[object]] = list(cast(Iterable[object], raw_include))  # cast-ok: iterated as today
    include_search_results: Final = "file_search_call.results" in include_items

    original_stream: Final = kwargs.get("stream")
    updated_kwargs: dict[str, object] = kwargs
    if original_stream:
        verbose_logger.debug(
            "emulated file_search runs its provider calls unstreamed and streams the assembled response back"
        )
        updated_kwargs = {**kwargs, "stream": False}

    return include_search_results, updated_kwargs


def _extract_tool_call_fields(tool_call: object, fallback_call_id: str) -> tuple[str, str]:
    """Extract (call_id, raw_arguments_string) from a dict or Pydantic tool_call item."""
    if isinstance(tool_call, dict):
        call_id = str(tool_call.get("call_id") or tool_call.get("id") or fallback_call_id)
        raw_args = tool_call.get("arguments") or "{}"
    else:
        raw_call_id: Final = getattr(tool_call, "call_id", None) or getattr(tool_call, "id", None) or fallback_call_id
        call_id = str(raw_call_id)
        raw_args = getattr(tool_call, "arguments", "{}") or "{}"
    return call_id, raw_args


def _resolve_queries_from_args(args: Mapping[str, object], input: object) -> list[str]:
    """Pull the queries list out of parsed tool-call arguments, with backward-compat fallbacks."""
    queries_from_call: Final = args.get("queries")
    if not queries_from_call:
        # Fallback: check for single "query" field (backward compat)
        single_query: Final = args.get("query")
        return [cast(str, single_query)] if single_query else [str(input)]  # cast-ok: model-supplied, as today
    if not isinstance(queries_from_call, list):
        return [str(queries_from_call)]
    return cast(list[str], queries_from_call)  # cast-ok: model-supplied elements, forwarded unchecked as today


async def _execute_file_search_tool_calls(
    file_search_calls: Sequence[object],
    all_vs_ids: list[str],
    input: object,
    file_search_call_id: str,
) -> tuple[list[object], list[str], list[VectorStoreSearchResult]]:
    """Run the vector search for each file_search tool_call and collect results."""
    tool_results: Final[list[object]] = []
    all_queries: Final[list[str]] = []
    all_results: Final[list[VectorStoreSearchResult]] = []

    for tool_call in file_search_calls:
        call_id, raw_args = _extract_tool_call_fields(tool_call, fallback_call_id=file_search_call_id)

        try:
            args: Mapping[str, object] = (
                require_attributes(_DECODED_JSON.validate_python(json.loads(raw_args)), dict[str, object], "get")
                if isinstance(raw_args, str)
                else raw_args
            )
        except json.JSONDecodeError:
            args = {}

        queries_from_call = _resolve_queries_from_args(args, input)

        vs_id_arg = args.get("vector_store_id")
        if vs_id_arg is not None and vs_id_arg not in all_vs_ids:
            verbose_logger.warning(
                "file_search emulated: model picked vector_store_id=%r outside the request's vector_store_ids %s; "
                "searching the request's stores instead",
                vs_id_arg,
                all_vs_ids,
            )
        vs_ids_for_call = [cast(str, vs_id_arg)] if vs_id_arg in all_vs_ids else all_vs_ids  # cast-ok: request id

        queries, results = await _run_vector_searches(
            queries=queries_from_call,
            vector_store_ids=vs_ids_for_call,
        )
        all_queries.extend(queries)
        all_results.extend(results)

        tool_results.append(
            {
                "type": "function_call_output",
                "call_id": call_id,
                "output": _format_search_results_as_tool_output(results),
            }
        )

    return tool_results, all_queries, all_results


def _build_follow_up_input(
    input: object,
    first_response: ResponsesAPIResponse,
    tool_results: list[object],
) -> list[object]:
    """Assemble the follow-up call input: original messages + first-response output + tool results.

    Including all output items (text blocks, reasoning, non-file-search calls) ensures providers
    like Anthropic that emit text before the tool call have complete conversation context.
    Serializes Pydantic model instances to plain dicts so the transformation layer can call .get().
    """
    original_input_items: Final[list[object]] = (
        list(input) if isinstance(input, (list, tuple)) else [{"role": "user", "content": str(input)}]
    )
    first_response_output_items: Final[list[object]] = []
    for _item in first_response.output:
        if isinstance(_item, dict):
            first_response_output_items.append(_item)
        elif hasattr(_item, "model_dump"):
            first_response_output_items.append(_item.model_dump(exclude_none=True))
        else:
            first_response_output_items.append(_item)

    return original_input_items + first_response_output_items + tool_results


async def aresponses_with_emulated_file_search(
    input: object,
    model: str,
    tools: Iterable[ToolParam] | None = None,
    # Pass-through params — forwarded as-is to the underlying aresponses call
    **kwargs: object,  # kwargs-ok: pass-through params forwarded as-is to the underlying aresponses call
) -> ResponsesAPIResponse | AssembledResponsesAPIStreamingIterator:
    """
    Emulated file_search for providers that don't support it natively.

    Replaces file_search tools with a function tool, intercepts the tool call,
    runs vector search, and synthesizes an OpenAI-format response.
    """
    # Determine whether caller wants search_results populated in the output.
    _include_search_results, call_kwargs = _prepare_emulated_file_search_call(kwargs=kwargs)

    # 1. Replace file_search tools with function tool
    transformed_tools, all_vs_ids = replace_file_search_tools(tools)

    # 2. First provider call — provider will call the file_search function.
    # Mark as an internal sub-call so wrapper_async skips billing callbacks;
    # the parent litellm_logging_obj (propagated via kwargs) fires once at the end.
    _prev_internal: Final = is_internal_call.get()
    is_internal_call.set(True)
    try:
        first_response: Final[ResponsesAPIResponse] = cast(
            ResponsesAPIResponse,
            await _call_aresponses(
                input=input,
                model=model,
                tools=transformed_tools or None,
                **call_kwargs,
            ),
        )
    finally:
        is_internal_call.set(_prev_internal)
    first_breakdown: Final = _round_breakdown(call_kwargs)

    # 3. Look for a file_search function_call in the output
    file_search_calls: Final = [
        item
        for item in first_response.output
        if (
            isinstance(item, dict)
            and item.get("type") == "function_call"
            and item.get("name") == FILE_SEARCH_FUNCTION_NAME
        )
        or (
            hasattr(item, "type")
            and getattr(item, "type") == "function_call"
            and getattr(item, "name", None) == FILE_SEARCH_FUNCTION_NAME
        )
    ]

    if not file_search_calls:
        # Provider answered without calling the tool (e.g. it had enough context).
        # Return as-is wrapped in OpenAI format.
        call_id: Final = f"fs_{uuid.uuid4().hex[:24]}"
        response_text = _extract_text_from_responses_output(first_response)
        direct_answer: Final = _synthesize_responses_api_response(
            original_response=first_response,
            file_search_call_output=_build_file_search_call_output(
                call_id=call_id,
                queries=[str(input)],
                results=None,
                include_search_results=False,
            ),
            message_output=_build_message_output(response_text, [], _answer_status(first_response)),
        )
        return _as_requested(direct_answer, kwargs)

    with _first_round_billed_on_failure(kwargs.get("litellm_logging_obj"), first_response):
        # 4. Execute each file_search tool call
        file_search_call_id: Final = f"fs_{uuid.uuid4().hex[:24]}"
        tool_results, all_queries, all_results = await _execute_file_search_tool_calls(
            file_search_calls=file_search_calls,
            all_vs_ids=all_vs_ids,
            input=input,
            file_search_call_id=file_search_call_id,
        )

        # 5. Build follow-up input: original messages + ALL first-response output items + tool results
        follow_up_input: Final = _build_follow_up_input(
            input=input,
            first_response=first_response,
            tool_results=tool_results,
        )

        # 6. Follow-up call — provider writes the final answer given search results.
        # Also an internal sub-call; billing is suppressed so the outer call fires once.
        is_internal_call.set(True)
        try:
            final_response: Final[ResponsesAPIResponse] = cast(
                ResponsesAPIResponse,
                await _call_aresponses(
                    input=follow_up_input,
                    model=model,
                    tools=None,  # no tools needed for the answer step
                    **call_kwargs,
                ),
            )
        finally:
            is_internal_call.set(_prev_internal)
        final_breakdown: Final = _round_breakdown(call_kwargs)
        logging_obj: Final = call_kwargs.get("litellm_logging_obj")
        if isinstance(logging_obj, LiteLLMLoggingObj):
            logging_obj.cost_breakdown = summed_cost_breakdown(
                first=first_response,
                first_breakdown=first_breakdown,
                final=final_response,
                final_breakdown=final_breakdown,
            )

        # 7. Synthesize OpenAI-format output
        response_text = _extract_text_from_responses_output(final_response)

        answer: Final = _synthesize_responses_api_response(
            original_response=final_response,
            file_search_call_output=_build_file_search_call_output(
                call_id=file_search_call_id,
                queries=all_queries or [str(input)],
                results=all_results,
                include_search_results=_include_search_results,
            ),
            message_output=_build_message_output(response_text, all_results, _answer_status(final_response)),
            first_response=first_response,
            first_breakdown=first_breakdown,
            final_breakdown=final_breakdown,
        )
        return _as_requested(answer, kwargs)
