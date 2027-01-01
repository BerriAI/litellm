"""
Microsoft Purview DLP Guardrail for LiteLLM.

Supports three modes:
- pre_call:      Block sensitive data in prompts before they reach the LLM.
- post_call:     Block sensitive data in LLM responses.
- logging_only:  Log interactions to Purview for audit/compliance without blocking.
"""

import asyncio
import json
import threading
import uuid
from collections.abc import AsyncGenerator, AsyncIterable, Iterator, Mapping, Sequence
from datetime import datetime
from itertools import chain
from typing import TYPE_CHECKING, Any, Final, cast

import httpx
from fastapi import HTTPException
from pydantic import JsonValue, TypeAdapter

from litellm._logging import verbose_proxy_logger
from litellm.constants import DEFAULT_MAX_RECURSE_DEPTH
from litellm.integrations.custom_guardrail import (
    CustomGuardrail,
    log_guardrail_information,
)
from litellm.litellm_core_utils.core_helpers import as_str_mapping
from litellm.llms.base_llm.guardrail_translation.utils import hosted_web_tool_arguments
from litellm.llms.base_llm.ocr.transformation import OCRResponse
from litellm.llms.gemini.google_genai.guardrail_translation.handler import (
    generate_content_response_texts,
    is_generate_content_response,
)
from litellm.responses.litellm_completion_transformation.compaction_items import output_compaction_summary
from litellm.types.guardrails import GuardrailEventHooks
from litellm.types.llms.openai import HttpxBinaryResponseContent
from litellm.types.utils import (
    Choices,
    GuardrailStatus,
    ImageResponse,
    ModelResponse,
    ModelResponseStream,
    ResponsesAPIResponse,
    TextChoices,
    TextCompletionResponse,
)
from litellm.types.videos.main import VideoObject

from .base import PurviewGuardrailBase

if TYPE_CHECKING:
    from pydantic import BaseModel

    from litellm.caching.dual_cache import DualCache
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.types.llms.openai import AllMessageValues
    from litellm.types.proxy.guardrails.guardrail_hooks.base import (
        GuardrailConfigModel,
    )
    from litellm.types.utils import (
        CallTypes,
        CallTypesLiteral,
        LLMResponseTypes,
    )


def _header_value(headers: httpx.Headers, name: str) -> str | None:
    try:
        return headers[name]
    except KeyError:
        return None


_JSON_ADAPTER: Final[TypeAdapter[JsonValue]] = TypeAdapter(JsonValue)
_OCR_NON_TEXT_KEYS: Final = frozenset(("image_base64", "dimensions", "usage_info", "id", "model", "object", "bbox"))
_TEXTLESS_REPLY_TYPES: Final = (ImageResponse, VideoObject, HttpxBinaryResponseContent, bytes)
_CHECKED_REPLY_TYPES: Final = (TextCompletionResponse, ResponsesAPIResponse, ModelResponse, OCRResponse)


def _json_texts(value: JsonValue, depth: int = 0) -> Iterator[str]:
    if depth > DEFAULT_MAX_RECURSE_DEPTH:
        yield json.dumps(value)
    elif isinstance(value, str):
        if value.strip():
            yield value
    elif isinstance(value, dict):
        for key, item in value.items():
            if key not in _OCR_NON_TEXT_KEYS:
                yield from _json_texts(item, depth + 1)
    elif isinstance(value, list):
        for item in value:
            yield from _json_texts(item, depth + 1)


def _ocr_reply_texts(result: OCRResponse) -> tuple[str, ...]:
    payloads: Final = (result.model_dump(mode="json"), result.get_provider_native_response() or {})
    texts: Final = chain.from_iterable(_json_texts(_JSON_ADAPTER.validate_python(payload)) for payload in payloads)
    return tuple(dict.fromkeys(texts))


def _reads_reply(result: object) -> bool:
    return isinstance(result, (*_CHECKED_REPLY_TYPES, *_TEXTLESS_REPLY_TYPES)) or is_generate_content_response(result)


def _reply_label(request_data: Mapping[str, object], response: object) -> str:
    route: Final = (as_str_mapping(request_data.get("metadata")) or {}).get("user_api_key_request_route")
    return route if isinstance(route, str) and route else type(response).__name__


def _caller_identity_only_in_proxy_metadata(request_data: Mapping[str, object]) -> bool:
    router_metadata: Final = as_str_mapping(request_data.get("litellm_metadata"))
    proxy_metadata: Final = as_str_mapping(request_data.get("metadata")) or {}
    return (
        router_metadata is not None
        and not isinstance(router_metadata.get("user_api_key_user_id"), str)
        and isinstance(proxy_metadata.get("user_api_key_user_id"), str)
    )


class MicrosoftPurviewDLPGuardrail(PurviewGuardrailBase, CustomGuardrail):
    """
    Microsoft Purview DLP guardrail.

    Evaluates prompts and responses against Microsoft Purview DLP policies
    via the Microsoft Graph ``processContent`` API.
    """

    def __init__(
        self,
        guardrail_name: str,
        tenant_id: str,
        client_id: str,
        client_secret: str,
        purview_app_name: str = "LiteLLM",
        user_id_field: str = "user_id",
        **kwargs: object,
    ):
        super().__init__(
            tenant_id=tenant_id,
            client_id=client_id,
            client_secret=client_secret,
            purview_app_name=purview_app_name,
            user_id_field=user_id_field,
            guardrail_name=guardrail_name,
            supported_event_hooks=list(self.get_supported_event_hooks()),
            **kwargs,
        )
        self.guardrail_provider = "microsoft_purview"
        verbose_proxy_logger.info(
            "Initialized Microsoft Purview DLP Guardrail: %s",
            guardrail_name,
        )

    @staticmethod
    def get_config_model() -> type["GuardrailConfigModel[BaseModel]"] | None:
        return None  # Config model can be added later for UI support

    @classmethod
    def get_supported_event_hooks(cls) -> list[GuardrailEventHooks]:
        return [
            GuardrailEventHooks.pre_call,
            GuardrailEventHooks.post_call,
            GuardrailEventHooks.logging_only,
        ]

    # ------------------------------------------------------------------
    # Core DLP check
    # ------------------------------------------------------------------

    async def _check_content(
        self,
        user_id: str,
        text: str,
        activity: str,
        request_data: dict[str, object],
        block_on_violation: bool = True,
    ) -> Mapping[str, object]:
        """Evaluate content against Purview DLP policies.

        Args:
            user_id: Entra object ID.
            text: Content to evaluate.
            activity: ``"uploadText"`` or ``"downloadText"``.
            request_data: Original request dict (used for logging metadata).
            block_on_violation: If False, log only — do not raise.

        Returns:
            The processContent response dict.
        """
        start_time: Final = datetime.now()
        status: GuardrailStatus = "success"
        response: Mapping[str, object] = {}

        try:
            etag, _ = await self._compute_protection_scopes(user_id)
            correlation_id: Final = request_data.get("litellm_call_id") or str(uuid.uuid4())
            response = await self._process_content(
                user_id=user_id,
                text=text,
                activity=activity,
                etag=etag,
                correlation_id=correlation_id,
            )

            if self._should_block(response):
                status = "guardrail_intervened"
        except HTTPException:
            status = "guardrail_failed_to_respond"
            raise
        except httpx.HTTPStatusError as exc:
            # Preserve the upstream Graph API status code (e.g. 429, 503) so
            # callers can distinguish a transient infrastructure error from a
            # DLP policy block (signaled separately as HTTP 400 below) and can
            # implement retry-after handling on rate limits.  401/403 upstream
            # responses indicate a proxy-side credential / consent problem the
            # caller can do nothing about, so they are mapped to 502.
            status = "guardrail_failed_to_respond"
            if block_on_violation:
                upstream_status: Final = exc.response.status_code
                client_status: Final = 502 if upstream_status in (401, 403) else upstream_status
                headers: dict[str, str] | None = None
                retry_after: Final = _header_value(exc.response.headers, "retry-after")
                if retry_after:
                    headers = {"Retry-After": retry_after}
                raise HTTPException(
                    status_code=client_status,
                    detail={
                        "error": "Microsoft Purview DLP: upstream policy evaluation failed",
                        "activity": activity,
                        "upstream_status": upstream_status,
                        "exception": str(exc),
                    },
                    headers=headers,
                ) from exc
            verbose_proxy_logger.warning(
                "Purview DLP: API/network error in logging-only mode (not re-raised): %s",
                exc,
            )
        except Exception as exc:
            status = "guardrail_failed_to_respond"
            if block_on_violation:
                raise HTTPException(
                    status_code=400,
                    detail={
                        "error": "Microsoft Purview DLP: upstream policy evaluation failed",
                        "activity": activity,
                        "exception": str(exc),
                    },
                ) from exc
            verbose_proxy_logger.warning(
                "Purview DLP: API/network error in logging-only mode (not re-raised): %s",
                exc,
            )
        finally:
            end_time: Final = datetime.now()
            self.add_standard_logging_guardrail_information_to_request_data(
                guardrail_provider=self.guardrail_provider,
                guardrail_json_response=response,
                request_data=request_data,
                guardrail_status=status,
                start_time=start_time.timestamp(),
                end_time=end_time.timestamp(),
                duration=(end_time - start_time).total_seconds(),
            )

        if block_on_violation and status == "guardrail_intervened":
            raise HTTPException(
                status_code=400,
                detail={
                    "error": "Microsoft Purview DLP: Content blocked by policy",
                    "activity": activity,
                },
            )

        return response

    @staticmethod
    def _extract_responses_api_function_call_args(result: object) -> list[str]:
        """Return tool-call argument strings from a ``ResponsesAPIResponse.output``.

        ``ResponsesAPIResponse.output_text`` only aggregates ``output_text``
        content blocks and ignores ``function_call`` items.  Model-generated
        tool-call arguments can themselves contain sensitive data, so we
        extract them explicitly to keep DLP coverage consistent with the
        chat (``ModelResponse``) path.
        """
        args: Final[list[str]] = []
        output: Final[Sequence[object] | None] = getattr(result, "output", None)
        if not output:
            return args
        for item in output:
            hosted_arguments = hosted_web_tool_arguments(item)
            if hosted_arguments:
                args.append(hosted_arguments)
            if isinstance(item, dict):
                item_type = item.get("type")
                arguments = item.get("input" if item_type == "custom_tool_call" else "arguments")
            else:
                item_type = getattr(item, "type", None)
                arguments = getattr(item, "input" if item_type == "custom_tool_call" else "arguments", None)
            if item_type in ("function_call", "custom_tool_call") and isinstance(arguments, str):
                if arguments.strip():
                    args.append(arguments)
        return args

    @staticmethod
    def _responses_api_compaction_summaries(result: object) -> tuple[str, ...]:
        output: Final[Sequence[object]] = getattr(result, "output", None) or ()
        return tuple(summary for item in output if (summary := output_compaction_summary(item)) is not None)

    def _completion_response_text_parts(self, result: object) -> list[str]:
        """Collect non-empty text segments from chat, text completions, responses API, generateContent, or OCR pages.

        Includes assistant message content *and* model-generated tool-call
        arguments so that sensitive data returned inside function calls is not
        missed by the DLP scan.
        """
        parts: Final[list[str]] = []
        if isinstance(result, TextCompletionResponse) and result.choices:
            for text_choice in result.choices:
                if not isinstance(text_choice, TextChoices):
                    continue
                raw = text_choice.get("text")
                if isinstance(raw, str) and raw.strip():
                    parts.append(raw)
        elif isinstance(result, ResponsesAPIResponse):
            text: Final = result.output_text
            if text and text.strip():
                parts.append(text)
            # Include tool-call arguments from ``function_call`` output items
            # (``output_text`` ignores them).
            parts.extend(self._extract_responses_api_function_call_args(result))
            parts.extend(self._responses_api_compaction_summaries(result))
        elif isinstance(result, ModelResponse) and result.choices:
            for chat_choice in result.choices:
                if not isinstance(chat_choice, Choices):
                    continue
                msg = chat_choice.message
                if msg is None:
                    continue
                raw = msg.get("content") if isinstance(msg, dict) else getattr(msg, "content", None)
                if isinstance(raw, str) and raw.strip():
                    parts.append(raw)
                # Include tool-call arguments returned by the model
                parts.extend(self._extract_tool_call_args_from_message(msg))
        elif isinstance(result, OCRResponse):
            parts.extend(_ocr_reply_texts(result))
        elif is_generate_content_response(result):
            parts.extend(text for text in generate_content_response_texts(result) if text.strip())
        return parts

    def _assemble_responses_api_from_chunks(self, chunks: Sequence[object]) -> tuple[bool, ResponsesAPIResponse | None]:
        """Extract the final ``ResponsesAPIResponse`` from a buffered Responses API stream.

        Returns a ``(is_responses_api_stream, assembled)`` tuple so the caller
        can distinguish "not a Responses API stream" (fall through to
        ``stream_chunk_builder``) from "Responses API stream but no final
        response event was received" (fail closed with an accurate error).
        When the stream is a Responses API stream the latest event carrying a
        ``ResponsesAPIResponse`` body is returned (``response.completed``, or
        ``response.failed`` / ``response.incomplete`` as fallbacks).
        """
        looks_like_responses_api = False
        final: ResponsesAPIResponse | None = None
        for chunk in chunks:
            event_type = getattr(chunk, "type", None)
            if isinstance(event_type, str) and event_type.startswith("response."):
                looks_like_responses_api = True
            candidate = getattr(chunk, "response", None)
            if isinstance(candidate, ResponsesAPIResponse):
                final = candidate
        return looks_like_responses_api, final

    def _responses_api_input_to_str(self, data: dict[str, Any], raise_on_failure: bool = False) -> str | None:
        """Extract DLP-scannable text from a Responses API request ``input`` field.

        ``input`` may be a plain string or a list of input items (messages).  In
        the latter case the items are converted to chat messages via the standard
        LiteLLM transformation and then concatenated by ``get_prompt_text_for_dlp``.

        When ``raise_on_failure`` is True (blocking mode), a transformation error
        raises ``HTTPException`` so the request is fail-closed.  In logging-only
        mode the error is swallowed and ``None`` is returned so audit attempts on
        the response side can still run.
        """
        from litellm.responses.litellm_completion_transformation.transformation import (
            LiteLLMCompletionResponsesConfig,
        )

        input_data: Final = data.get("input")
        if input_data is None and not data.get("instructions"):
            return None
        try:
            # Always transform via messages so ``instructions`` become a system message
            # (string ``input`` alone would skip instructions and bypass DLP).
            messages: Final = LiteLLMCompletionResponsesConfig.transform_responses_api_input_to_messages(
                input=input_data if input_data is not None else "",
                responses_api_request=data,
                replay_tool_search=True,
            )
            return self.get_prompt_text_for_dlp(cast(list["AllMessageValues"], messages))
        except Exception:
            verbose_proxy_logger.warning(
                "Purview DLP: failed to transform responses API input",
                exc_info=True,
            )
            if raise_on_failure:
                raise HTTPException(
                    status_code=400,
                    detail={
                        "error": (
                            "Microsoft Purview DLP: Responses API input could "
                            "not be transformed for DLP scanning in blocking mode"
                        ),
                    },
                )
            return None

    # ------------------------------------------------------------------
    # Identity resolution for blocking modes
    # ------------------------------------------------------------------

    def _resolve_user_id_for_blocking(
        self,
        data: Mapping[str, object],
        user_api_key_dict: "UserAPIKeyAuth",
    ) -> str:
        """Resolve user ID for blocking (pre_call / post_call) DLP hooks.

        Uses only trusted proxy-authenticated sources (``_resolve_trusted_user_id``).
        Caller-supplied ``UserAPIKeyAuth.end_user_id`` (from request ``user``,
        ``metadata.user_id``, ``safety_identifier``, etc.) and
        ``metadata[user_id_field]`` are rejected (fail closed) because they can
        impersonate another Entra user's Purview policy.

        Raises ``HTTPException`` when no API-key-bound ``user_id`` exists or when
        only caller-influenceable identity fields are available (fail closed).
        """
        trusted_id: Final = self._resolve_trusted_user_id(data, user_api_key_dict)
        if trusted_id:
            return trusted_id

        if self._resolve_user_id(data, user_api_key_dict):
            raise HTTPException(
                status_code=400,
                detail={
                    "error": (
                        "Microsoft Purview DLP: No proxy-authenticated user identity; "
                        "bind user_id to the API key (caller-supplied metadata cannot "
                        "be used for blocking DLP)"
                    ),
                },
            )

        raise HTTPException(
            status_code=400,
            detail={
                "error": (
                    "Microsoft Purview DLP: No proxy-authenticated user identity; "
                    "bind user_id to the API key for blocking DLP"
                ),
            },
        )

    # ------------------------------------------------------------------
    # Pre-call hook — DLP on prompts
    # ------------------------------------------------------------------

    @log_guardrail_information
    async def async_pre_call_hook(
        self,
        user_api_key_dict: "UserAPIKeyAuth",
        cache: "DualCache",
        data: dict[str, object],
        call_type: "CallTypesLiteral",
    ) -> dict[str, object] | None:
        """Check user prompt against Purview DLP policies before LLM call."""
        user_id: Final = self._resolve_user_id_for_blocking(data, user_api_key_dict)

        prompt_text: str | None = None
        if call_type in ("responses", "aresponses"):
            # Route Responses API calls to the responses-specific extractor
            # before the generic ``messages`` branch.  This mirrors
            # ``async_logging_hook`` and ensures ``instructions`` (system
            # prompt) content is included in the DLP scan, and prevents a
            # crafted ``messages`` key in the request from being scanned in
            # place of the actual ``input``.
            prompt_text = self._responses_api_input_to_str(data, raise_on_failure=True)
        elif call_type in ("text_completion", "atext_completion"):
            raw_prompt: Final = data.get("prompt")
            # Reject every token-id prompt shape Purview cannot evaluate —
            # flat ``list[int]`` (single prompt), ``list[list[int]]`` (multi-prompt
            # batches), and mixed lists that include any token-id sub-array.
            # Empty/whitespace-only strings also yield ``prompt_text is None`` but
            # contain no sensitive data and pass through harmlessly below.
            if self.is_token_id_prompt(raw_prompt):
                raise HTTPException(
                    status_code=400,
                    detail={
                        "error": (
                            "Microsoft Purview DLP: Token-id completion prompts "
                            "cannot be scanned for DLP in blocking mode"
                        ),
                    },
                )
            prompt_text = self.completion_prompt_to_str(raw_prompt)
        else:
            messages: Final = data.get("messages")
            if messages:
                prompt_text = self.get_prompt_text_for_dlp(cast(list["AllMessageValues"], messages))

        if not prompt_text:
            return data

        await self._check_content(
            user_id=user_id,
            text=prompt_text,
            activity="uploadText",
            request_data=data,
            block_on_violation=True,
        )
        return data

    # ------------------------------------------------------------------
    # Post-call hook — DLP on responses
    # ------------------------------------------------------------------

    @log_guardrail_information
    async def async_post_call_success_hook(
        self,
        data: dict[str, object],
        user_api_key_dict: "UserAPIKeyAuth",
        response: "LLMResponseTypes",
    ) -> "LLMResponseTypes":
        """Check LLM response against Purview DLP policies (non-streaming only).

        Streaming responses are handled by ``async_post_call_streaming_iterator_hook``
        which buffers all chunks before scanning.  The proxy automatically skips
        this hook for requests that have a streaming iterator hook defined.
        """
        user_id: Final = self._resolve_user_id_for_blocking(data, user_api_key_dict)

        parts: Final = self._completion_response_text_parts(response)

        if parts:
            combined: Final = "\n\n---\n\n".join(parts)
            await self._check_content(
                user_id=user_id,
                text=combined,
                activity="downloadText",
                request_data=data,
                block_on_violation=True,
            )
        return response

    async def async_post_call_success_deployment_hook(
        self,
        request_data: dict[str, object],  # mutable-ok: overrides CustomGuardrail's hook, which writes into this dict
        response: "LLMResponseTypes",
        call_type: "CallTypes | None",
    ) -> object:
        # These requests failed the identity check on every call before the caller identity was read from
        # the proxy's metadata, so a reply Purview cannot read is still rejected rather than passed unchecked.
        if (
            self.runs_post_call_deployment_hook(request_data)
            and _caller_identity_only_in_proxy_metadata(request_data)
            and not _reads_reply(response)
        ):
            raise HTTPException(
                status_code=400,
                detail={
                    "error": (
                        f"Microsoft Purview DLP: cannot check {_reply_label(request_data, response)} replies, "
                        "so a guardrail set on this model blocks them"
                    ),
                },
            )
        return await super().async_post_call_success_deployment_hook(request_data, response, call_type)

    async def async_post_call_streaming_iterator_hook(
        self,
        user_api_key_dict: "UserAPIKeyAuth",
        response: AsyncIterable[ModelResponseStream],
        request_data: dict[str, object],
    ) -> AsyncGenerator[ModelResponseStream, None]:
        """Check streaming LLM responses against Purview DLP policies.

        All chunks are buffered before the DLP scan so that no content is
        delivered to the client if a policy violation is detected.  After a
        clean scan the assembled response is re-yielded chunk-by-chunk via a
        ``MockResponseIterator`` so the caller receives normal streaming output.

        The proxy automatically skips ``async_post_call_success_hook`` for
        guardrails that define this method, preventing duplicate scans.
        """
        from litellm.llms.base_llm.base_model_iterator import MockResponseIterator
        from litellm.main import stream_chunk_builder

        # Resolve user ID up-front so identity failures don't waste work
        # buffering and assembling the stream.
        user_id: Final = self._resolve_user_id_for_blocking(request_data, user_api_key_dict)

        # Buffer the entire stream before any DLP scan.
        all_chunks: Final[list[ModelResponseStream]] = []
        async for chunk in response:
            all_chunks.append(chunk)

        # Responses API streams emit typed events (e.g. ``response.completed``)
        # whose final event carries the full ``ResponsesAPIResponse`` — these
        # are not understood by ``stream_chunk_builder`` (which is built for
        # chat/text-completion deltas). Detect and scan them via the same
        # ``_completion_response_text_parts`` path used by non-streaming.
        (
            is_responses_api_stream,
            responses_api_assembled,
        ) = self._assemble_responses_api_from_chunks(all_chunks)
        if is_responses_api_stream:
            if responses_api_assembled is None:
                # Fail closed: Responses API events were seen but no final
                # ``response.completed`` / ``response.failed`` /
                # ``response.incomplete`` event carrying a ``ResponsesAPIResponse``
                # body was received, so we cannot scan the content.
                raise HTTPException(
                    status_code=400,
                    detail={
                        "error": (
                            "Microsoft Purview DLP: Incomplete Responses API "
                            "stream — no final response event received for "
                            "DLP scanning; blocking response."
                        ),
                    },
                )
            parts = self._completion_response_text_parts(responses_api_assembled)
            if parts:
                combined = "\n\n---\n\n".join(parts)
                await self._check_content(
                    user_id=user_id,
                    text=combined,
                    activity="downloadText",
                    request_data=request_data,
                    block_on_violation=True,
                )
            for chunk in all_chunks:
                yield chunk
            return

        assembled_response: Final = stream_chunk_builder(chunks=all_chunks)

        if assembled_response is None and all_chunks:
            # Fail closed: stream_chunk_builder dropped all chunks, so we cannot
            # scan the content. Refuse to release the buffered chunks.
            raise HTTPException(
                status_code=400,
                detail={
                    "error": (
                        "Microsoft Purview DLP: Unable to assemble streamed response for scanning; blocking response."
                    ),
                },
            )

        if isinstance(assembled_response, (TextCompletionResponse, ResponsesAPIResponse)):
            parts = self._completion_response_text_parts(assembled_response)
            if parts:
                combined = "\n\n---\n\n".join(parts)
                await self._check_content(
                    user_id=user_id,
                    text=combined,
                    activity="downloadText",
                    request_data=request_data,
                    block_on_violation=True,
                )
            for chunk in all_chunks:
                yield chunk
            return

        if not isinstance(assembled_response, ModelResponse):
            # Non-content response (e.g. embeddings) — pass through unchanged.
            for chunk in all_chunks:
                yield chunk
            return

        parts = self._completion_response_text_parts(assembled_response)
        if parts:
            combined = "\n\n---\n\n".join(parts)
            # Raises HTTPException(400) on violation — no chunks are yielded.
            await self._check_content(
                user_id=user_id,
                text=combined,
                activity="downloadText",
                request_data=request_data,
                block_on_violation=True,
            )

        # DLP passed — re-yield chunks from the assembled chat response.
        mock_response: Final = MockResponseIterator(model_response=assembled_response)
        async for chunk in mock_response:
            yield chunk

    # ------------------------------------------------------------------
    # Logging-only hook — audit without blocking
    # ------------------------------------------------------------------

    def logging_hook(
        self, kwargs: dict[str, object], result: object, call_type: str
    ) -> tuple[dict[str, object], object]:
        """Fire-and-forget async audit logging; returns original (kwargs, result) immediately.

        In the proxy's async success path, litellm independently calls both
        ``logging_hook`` (sync) and ``async_logging_hook`` (async) for every
        ``CustomGuardrail`` callback.  To avoid making two complete sets of
        Purview API calls per request, this sync hook is a no-op whenever an
        event loop is running — the framework's async path will invoke
        ``async_logging_hook`` directly.

        For genuine sync-only call paths (no running event loop, so the async
        success handler will not fire either), schedule ``async_logging_hook``
        on a short-lived background daemon thread so audit logging still runs
        without blocking the caller on two Graph API round-trips.
        """

        try:
            asyncio.get_running_loop()
            # Async context — let the framework's async success handler invoke
            # async_logging_hook to avoid duplicate Purview API calls.  Log so
            # the deferral is observable if the framework ever stops dispatching
            # async_logging_hook on a given code path (otherwise audit silently
            # drops).
            verbose_proxy_logger.debug("Purview audit: deferring to async_logging_hook (running event loop detected)")
            return kwargs, result
        except RuntimeError:
            pass

        async def _log_safe() -> None:
            try:
                await self.async_logging_hook(kwargs=kwargs, result=result, call_type=call_type)
            except Exception as exc:
                verbose_proxy_logger.error("Purview audit background logging error: %s", exc)

        def _run_in_new_loop() -> None:
            new_loop: Final = asyncio.new_event_loop()
            try:
                asyncio.set_event_loop(new_loop)
                new_loop.run_until_complete(_log_safe())
            finally:
                new_loop.close()
                asyncio.set_event_loop(None)

        thread: Final = threading.Thread(target=_run_in_new_loop, daemon=True)
        thread.start()

        return kwargs, result

    async def async_logging_hook(
        self, kwargs: dict[str, object], result: object, call_type: str
    ) -> tuple[dict[str, object], object]:
        """Send both prompt and response to Purview for audit logging.

        Errors are logged but never raised — this mode is non-blocking.
        Each audit call (prompt and response) is wrapped in its own try/except
        so a failure on the first does not prevent the second from running.
        """
        user_id: Final = self._resolve_user_id_from_logging_kwargs(kwargs)
        if not user_id:
            verbose_proxy_logger.debug("Purview audit: no user_id, skipping")
            return kwargs, result

        # Log prompt (uploadText)
        try:
            prompt_text: str | None = None
            if call_type in ("responses", "aresponses"):
                # Responses API: route to the responses-specific extractor
                # before the generic ``messages`` branch.  litellm's logging
                # pipeline stores the raw responses ``input`` (a string or a
                # list of input items) under ``model_call_details["messages"]``
                # via ``function_setup``, which is NOT the chat message format
                # ``get_prompt_text_for_dlp`` expects.  Use the original
                # ``input`` / ``instructions`` keys that ``pre_call`` and
                # ``update_environment_variables`` persist on the call details.
                prompt_text = self._responses_api_input_to_str(kwargs)
            elif call_type in ("text_completion", "atext_completion"):
                prompt_text = self.completion_prompt_to_str(kwargs.get("prompt"))
            else:
                messages: Final = kwargs.get("messages")
                if messages:
                    prompt_text = self.get_prompt_text_for_dlp(cast(list["AllMessageValues"], messages))

            if prompt_text:
                await self._check_content(
                    user_id=user_id,
                    text=prompt_text,
                    activity="uploadText",
                    request_data=kwargs,
                    block_on_violation=False,
                )
        except Exception as e:
            verbose_proxy_logger.error("Purview audit logging error (prompt): %s", e)

        # Log response (downloadText) — runs regardless of prompt audit outcome
        try:
            parts: Final = self._completion_response_text_parts(result)
            if parts:
                combined: Final = "\n\n---\n\n".join(parts)
                await self._check_content(
                    user_id=user_id,
                    text=combined,
                    activity="downloadText",
                    request_data=kwargs,
                    block_on_violation=False,
                )
        except Exception as e:
            verbose_proxy_logger.error("Purview audit logging error (response): %s", e)

        return kwargs, result
