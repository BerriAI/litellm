"""Grant post-call guardrail for LiteLLM (v2.5 hardened).

Upstream target (PR package):
  litellm/proxy/guardrails/guardrail_hooks/grant/grant_guardrail.py

Strictly opt-in: construction requires ``enabled=True`` / ``GRANT_ENABLED`` or
an explicit ``grant_base_url`` / ``GRANT_API_KEY``. Egress is HTTPS-only (the
single exception is exact ``http://localhost[:port]``), redirects are refused,
and every Grant response is capped at 64 KiB before parsing. Zero new
dependencies: ``httpx`` (already shipped by LiteLLM) plus the standard library.
Zero custody: only tool names, a short summary, and redacted scope metadata
(argument key count plus a keyed HMAC-SHA256 digest) are sent to Grant.
Credential values, payment details, raw arguments, raw PII, and raw argument
keys are never sent, including by the optional auto-repair call.
"""

from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import os
import secrets
import time
from typing import Any, AsyncIterable, AsyncIterator, Iterable
from urllib.parse import quote, urlsplit

import httpx

try:  # pragma: no cover - the fallback only applies outside a LiteLLM install
    from litellm.integrations.custom_guardrail import CustomGuardrail
except ImportError:  # pragma: no cover
    class CustomGuardrail:  # minimal local shim so upstream tests run anywhere
        def __init__(self, guardrail_name: str | None = None, **kwargs: Any) -> None:
            self.guardrail_name = guardrail_name
            self.event_hook = kwargs.get("event_hook")


DEFAULT_GRANT_BASE_URL = "https://grant-approve.vercel.app"
MAX_RESPONSE_BYTES = 64 * 1024
ALLOWING_DECISIONS = frozenset({"approve", "always", "auto_rule", "approved"})
BLOCKING = "blocking"
CHECKPOINT = "checkpoint"
_RECEIPT_ID_KEYS = ("rewind_receipt_id", "receipt_id", "rewind_id", "id")
_SAFE_REPAIR_KEYS = frozenset(
    {
        "status",
        "action",
        "kind",
        "policy_id",
        "schema_fingerprint",
        "receipt_id",
        "signed_receipt",
        "decided_at",
        "reason_code",
        "repair_plan",
        "steps",
        "operations",
    }
)
STREAMING_REJECTION_MESSAGE = (
    "GrantGuardrail does not permit unbuffered stream=True; "
    "set stream=False or disable streaming for protected tool calls"
)
DEFAULT_PROTECTED_TOOLS = frozenset(
    {
        "send_email",
        "send_message",
        "issue_refund",
        "create_charge",
        "transfer_funds",
        "publish_content",
        "write_record",
        "delete_record",
        "execute_payment",
    }
)
_EPHEMERAL_HMAC_SECRET = secrets.token_bytes(32)

# OpenAI /v1/responses streaming events. Unknown ``response.*`` events are
# rejected under strict mode because a future event type could carry a tool
# call that this guardrail would otherwise release without approval.
_RESPONSES_TOOL_ITEM_TYPES = frozenset({"function_call", "tool_use"})
_RESPONSES_TOOL_EVENT_TYPES = frozenset(
    {
        "response.output_item.added",
        "response.output_item.done",
        "response.function_call_arguments.delta",
        "response.function_call_arguments.done",
        "response.completed",
        "response.done",
    }
)
_RESPONSES_KNOWN_EVENT_TYPES = _RESPONSES_TOOL_EVENT_TYPES | frozenset(
    {
        "response.created",
        "response.in_progress",
        "response.queued",
        "response.failed",
        "response.error",
        "response.incomplete",
        "response.content_part.added",
        "response.content_part.done",
        "response.output_text.delta",
        "response.output_text.done",
        "response.output_text.annotation.added",
        "response.reasoning_summary_part.added",
        "response.reasoning_summary_part.done",
        "response.reasoning_summary_text.delta",
        "response.reasoning_summary_text.done",
        "response.refusal.delta",
        "response.refusal.done",
        "response.audio.delta",
        "response.audio.done",
        "response.audio_transcript.delta",
        "response.audio_transcript.done",
    }
)


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().casefold() in {"1", "true", "yes", "on"}


def validate_grant_base_url(candidate: str) -> str:
    """Return a normalized URL or refuse it before any socket is opened."""
    raw = str(candidate or "").strip()
    if not raw:
        raise ValueError("Grant base URL must not be empty")
    try:
        parsed = urlsplit(raw)
    except ValueError as exc:  # pragma: no cover - malformed brackets etc.
        raise ValueError("Grant base URL is malformed") from exc
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise ValueError("Grant base URL must not contain userinfo")
    if parsed.query or parsed.fragment:
        raise ValueError("Grant base URL must not contain a query or fragment")
    hostname = (parsed.hostname or "").lower()
    if not hostname:
        raise ValueError("Grant base URL must include a host")
    localhost = hostname == "localhost"
    if parsed.scheme == "https":
        pass
    elif parsed.scheme == "http" and localhost:
        pass
    else:
        raise ValueError("Grant base URL must use HTTPS (only http://localhost is exempt)")
    if parsed.scheme == "http" and not localhost:
        raise ValueError("Grant base URL must use HTTPS")
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError("Grant base URL has an invalid port") from exc
    if port is not None and not 1 <= port <= 65535:
        raise ValueError("Grant base URL has an invalid port")
    return raw.rstrip("/")


def resolve_grant_base_url(explicit: str | None = None) -> str:
    """Explicit setting → env vars → documented hosted default, then validate.

    Deliberately does not read ``.vercel/project.json``: a file in the proxy's
    working directory must never become the trust anchor for approval requests
    or redirect the Grant API key to an unintended host. HTTPS is mandatory;
    ``http://localhost`` (optionally with a port) is the only plain-HTTP
    exception and is matched exactly, never by suffix.
    """
    candidate = (
        explicit
        or os.environ.get("GRANT_BASE_URL")
        or os.environ.get("GRANT_PUBLIC_BASE_URL")
        or ""
    ).strip()
    return validate_grant_base_url(candidate) if candidate else DEFAULT_GRANT_BASE_URL


def _first_index(*values: Any) -> str:
    """Pick the first present index; 0 is present, ``None``/empty are not."""
    for value in values:
        if value is not None and value != "":
            return str(value)
    return ""


def _safe_repair_plan(value: Any, depth: int = 0) -> Any:
    """Keep only an allowlisted, length-bounded repair plan (never arguments)."""
    if depth > 3:
        return None
    if isinstance(value, dict):
        safe: dict[str, Any] = {}
        for key, item in value.items():
            name = str(key)
            if name not in _SAFE_REPAIR_KEYS:
                continue
            sanitized = _safe_repair_plan(item, depth + 1)
            if sanitized is not None:
                safe[name] = sanitized
        return safe
    if isinstance(value, (list, tuple)):
        items = [_safe_repair_plan(item, depth + 1) for item in value[:20]]
        return [item for item in items if item is not None]
    if value is None or isinstance(value, (str, int, float, bool)):
        return str(value)[:200]
    return None


def _receipt_id(body: dict[str, Any]) -> str:
    for key in _RECEIPT_ID_KEYS:
        value = body.get(key)
        if value is not None and str(value).strip():
            return str(value).strip()[:120]
    return ""


class _RefuseRedirects(httpx.AsyncBaseTransport):
    """Wrap any httpx transport and convert 3xx responses into a hard error.

    Grant approval traffic must never follow a redirect: an intermediary could
    otherwise relay the API key or receipt to another host.
    """

    def __init__(self, wrapped: Any) -> None:
        self._wrapped = wrapped

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        response = await self._wrapped.handle_async_request(request)
        if 300 <= response.status_code < 400:
            status = response.status_code
            await response.aclose()
            return httpx.Response(
                409,
                json={"error": "redirect_refused", "upstream_status": status},
                headers={"x-grant-redirect-refused": "true"},
                request=request,
            )
        return response


def _as_dict(value: Any) -> dict[str, Any]:
    """Best-effort conversion of pydantic models and LiteLLM objects to dicts."""
    if isinstance(value, dict):
        return value
    if hasattr(value, "model_dump"):
        try:
            dumped = value.model_dump(mode="json")
        except TypeError:  # pragma: no cover - older pydantic
            dumped = value.model_dump()
        return dumped if isinstance(dumped, dict) else {}
    try:
        return {key: val for key, val in vars(value).items() if not str(key).startswith("_")}
    except TypeError:
        return {}


def _tool_function(call: Any) -> tuple[str, Any, str]:
    """Normalize OpenAI tool calls, legacy function_call, and Anthropic tool_use."""
    data = _as_dict(call)
    function = _as_dict(data.get("function"))
    name = str(function.get("name") or data.get("name") or data.get("tool_name") or "")
    arguments = function.get("arguments")
    if arguments is None:
        arguments = data.get("arguments", data.get("input", {}))
    call_id = str(data.get("id") or data.get("call_id") or data.get("tool_call_id") or "")
    return name, arguments if arguments is not None else {}, call_id


def _normalized_call(call: Any) -> dict[str, Any]:
    name, arguments, call_id = _tool_function(call)
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


def _iter_tool_calls(response: Any) -> Iterable[Any]:
    """Yield normalized protected-call candidates from every supported format."""
    data = _as_dict(response)
    if not data:
        return

    choices = data.get("choices")
    if isinstance(choices, list):
        for choice in choices:
            choice_data = _as_dict(choice)
            message = _as_dict(choice_data.get("message") or choice_data.get("delta") or {})
            tool_calls = message.get("tool_calls")
            if isinstance(tool_calls, list):
                for call in tool_calls:
                    yield _normalized_call(call)
            # Legacy OpenAI functions/function_call response format.
            function_call = message.get("function_call")
            if function_call:
                yield _normalized_call(
                    {"id": message.get("tool_call_id") or "", "function": function_call}
                )

    top_level_calls = data.get("tool_calls")
    if isinstance(top_level_calls, list):
        for call in top_level_calls:
            yield _normalized_call(call)

    # Anthropic /v1/messages top-level content blocks.
    for container in (data, _as_dict(data.get("message"))):
        content = container.get("content")
        if not isinstance(content, list):
            continue
        for block in content:
            block_data = _as_dict(block)
            if str(block_data.get("type") or "").casefold() != "tool_use":
                continue
            arguments = block_data.get("input", block_data.get("arguments", {}))
            yield _normalized_call(
                {
                    "id": block_data.get("id") or "",
                    "name": block_data.get("name") or "",
                    "arguments": arguments,
                }
            )

    # Responses API function_call output items, including terminal stream
    # events that nest the output array under ``response``.
    yield from _iter_responses_calls(data)


def _iter_responses_calls(data: dict[str, Any]) -> Iterable[Any]:
    """Yield function_call items from a Responses object or terminal event."""
    seen: set[str] = set()
    for container in (data, _as_dict(data.get("response"))):
        output = container.get("output")
        if not isinstance(output, list):
            continue
        for item in output:
            item_data = _as_dict(item)
            if str(item_data.get("type") or "").casefold() not in _RESPONSES_TOOL_ITEM_TYPES:
                continue
            call_id = str(item_data.get("call_id") or item_data.get("id") or "")
            name = str(item_data.get("name") or "")
            fingerprint = f"{call_id}:{name}"
            if fingerprint in seen:
                continue
            seen.add(fingerprint)
            yield _normalized_call(
                {
                    "id": call_id,
                    "name": name,
                    "arguments": item_data.get("arguments", item_data.get("input", {})),
                }
            )


class GrantResponsesStreamError(ValueError):
    """An unrecognized /v1/responses stream was refused instead of bypassed."""


def _iter_sse_events(payload: Any) -> Iterable[dict[str, Any]]:
    """Decode raw SSE chunks (Anthropic native streaming) into JSON events."""
    if isinstance(payload, (bytes, bytearray)):
        text = bytes(payload).decode("utf-8", errors="replace")
    elif isinstance(payload, str):
        text = payload
    else:
        return
    for raw_event in text.replace("\r\n", "\n").split("\n\n"):
        data_lines = [line[5:].strip() for line in raw_event.splitlines() if line.startswith("data:")]
        if not data_lines:
            continue
        joined = "\n".join(data_lines)
        if joined == "[DONE]":
            continue
        try:
            event = json.loads(joined)
        except ValueError:
            continue
        if isinstance(event, dict):
            yield event


def _append_arguments(current: Any, addition: Any) -> Any:
    """Accumulate streamed JSON-argument fragments without interpreting values."""
    if addition is None:
        return current
    if isinstance(addition, str):
        return (current if isinstance(current, str) else "") + addition
    if isinstance(current, dict) and isinstance(addition, dict):
        return {**current, **addition}
    return addition


def _iter_tool_calls_from_chunks(
    chunks: Iterable[Any], *, strict_responses: bool = False
) -> Iterable[Any]:
    """Rebuild tool calls from buffered stream chunks before any chunk is yielded.

    ``strict_responses=True`` means a /v1/responses stream we cannot fully
    reconstruct must fail closed instead of being released without a gate.
    """
    fragments: dict[str, dict[str, Any]] = {}
    legacy: dict[str, dict[str, Any]] = {}
    complete: list[Any] = []
    anthropic: dict[str, dict[str, Any]] = {}
    responses: dict[str, dict[str, Any]] = {}

    def fail_closed(event_type: str, reason: str) -> None:
        if not strict_responses:
            return
        raise GrantResponsesStreamError(
            "GrantGuardrail could not safely parse /v1/responses event "
            f"{event_type!r} ({reason}); refusing to release the stream"
        )

    def consume_responses(data: dict[str, Any], event_type: str) -> None:
        if event_type not in _RESPONSES_KNOWN_EVENT_TYPES:
            fail_closed(event_type, "unrecognized event type")
            return

        if event_type in {"response.output_item.added", "response.output_item.done"}:
            item = _as_dict(data.get("item"))
            if not item:
                fail_closed(event_type, "missing item")
                return
            if str(item.get("type") or "").casefold() not in _RESPONSES_TOOL_ITEM_TYPES:
                return
            key = _first_index(
                item.get("id"), item.get("call_id"), data.get("output_index"), len(responses)
            )
            entry = responses.setdefault(key, {"id": "", "name": "", "arguments": ""})
            entry["id"] = str(item.get("call_id") or item.get("id") or entry["id"])
            if item.get("name"):
                entry["name"] = str(item["name"])
            elif event_type == "response.output_item.done":
                fail_closed(event_type, "function_call item has no name")
            if "arguments" in item or "input" in item:
                arguments = item.get("arguments", item.get("input"))
                if arguments not in (None, ""):
                    entry["arguments"] = arguments
            return

        if event_type in {
            "response.function_call_arguments.delta",
            "response.function_call_arguments.done",
        }:
            key = _first_index(
                data.get("item_id"), data.get("call_id"), data.get("output_index"), ""
            )
            if not key:
                fail_closed(event_type, "missing item_id/call_id/output_index")
                return
            entry = responses.setdefault(key, {"id": "", "name": "", "arguments": ""})
            if not entry["id"]:
                entry["id"] = str(data.get("call_id") or data.get("item_id") or key)
            if event_type.endswith(".delta"):
                if "delta" not in data:
                    fail_closed(event_type, "missing delta")
                    return
                entry["arguments"] = _append_arguments(entry["arguments"], data["delta"])
            else:
                if "arguments" not in data:
                    fail_closed(event_type, "missing arguments")
                    return
                entry["arguments"] = data["arguments"]
            return

        if event_type in {"response.completed", "response.done"}:
            response_obj = _as_dict(data.get("response"))
            if not response_obj:
                fail_closed(event_type, "missing response object")
                return
            output = response_obj.get("output")
            if not isinstance(output, list):
                fail_closed(event_type, "missing response.output list")
                return
            for item in output:
                item_data = _as_dict(item)
                if str(item_data.get("type") or "").casefold() not in _RESPONSES_TOOL_ITEM_TYPES:
                    continue
                name = str(item_data.get("name") or "")
                if not name:
                    fail_closed(event_type, "function_call output item has no name")
                    continue
                key = _first_index(
                    item_data.get("id"),
                    item_data.get("call_id"),
                    data.get("output_index"),
                    len(responses),
                )
                entry = responses.setdefault(key, {"id": "", "name": "", "arguments": ""})
                entry["id"] = str(item_data.get("call_id") or item_data.get("id") or entry["id"])
                entry["name"] = name
                entry["arguments"] = item_data.get("arguments", item_data.get("input", {}))

    def consume(data: dict[str, Any]) -> None:
        event_type = str(data.get("type") or "")
        if event_type.startswith("response."):
            consume_responses(data, event_type)
            return

        choices = data.get("choices")
        if isinstance(choices, list):
            for choice_pos, choice in enumerate(choices):
                choice_data = _as_dict(choice)
                choice_index = str(choice_data.get("index", choice_pos))
                delta = _as_dict(choice_data.get("delta"))
                streamed_calls = delta.get("tool_calls")
                if isinstance(streamed_calls, list):
                    for call in streamed_calls:
                        call_data = _as_dict(call)
                        call_index = _first_index(call_data.get("index"), "0")
                        key = f"{choice_index}:{call_index}"
                        entry = fragments.setdefault(key, {"id": "", "name": "", "arguments": ""})
                        if call_data.get("id"):
                            entry["id"] = str(call_data["id"])
                        function = _as_dict(call_data.get("function"))
                        if function.get("name"):
                            entry["name"] += str(function["name"])
                        entry["arguments"] = _append_arguments(entry["arguments"], function.get("arguments"))
                function_call = delta.get("function_call")
                if function_call:
                    call_data = _as_dict(function_call)
                    entry = legacy.setdefault(choice_index, {"id": "", "name": "", "arguments": ""})
                    if call_data.get("name"):
                        entry["name"] += str(call_data["name"])
                    entry["arguments"] = _append_arguments(entry["arguments"], call_data.get("arguments"))
                message = _as_dict(choice_data.get("message"))
                if isinstance(message.get("tool_calls"), list):
                    complete.extend(message["tool_calls"])
                if message.get("function_call"):
                    complete.append(
                        {"id": message.get("tool_call_id") or "", "function": message["function_call"]}
                    )

        for container in (data, _as_dict(data.get("message"))):
            content = container.get("content")
            if not isinstance(content, list):
                continue
            for block in content:
                block_data = _as_dict(block)
                if str(block_data.get("type") or "").casefold() != "tool_use":
                    continue
                key = str(block_data.get("id") or block_data.get("name") or len(anthropic))
                entry = anthropic.setdefault(
                    key,
                    {
                        "id": str(block_data.get("id") or ""),
                        "name": str(block_data.get("name") or ""),
                        "arguments": block_data.get("input", block_data.get("arguments", {})),
                    },
                )
                if block_data.get("name"):
                    entry["name"] = str(block_data["name"])
                if "input" in block_data:
                    entry["arguments"] = _append_arguments(entry["arguments"], block_data["input"])

        if event_type == "content_block_start":
            block_data = _as_dict(data.get("content_block"))
            if str(block_data.get("type") or "").casefold() == "tool_use":
                index = str(data["index"] if data.get("index") is not None else block_data.get("id") or "0")
                anthropic[index] = {
                    "id": str(block_data.get("id") or ""),
                    "name": str(block_data.get("name") or ""),
                    "arguments": block_data.get("input", {}),
                }
        elif event_type == "content_block_delta":
            delta = _as_dict(data.get("delta"))
            if str(delta.get("type") or "").casefold() == "input_json_delta":
                index = str(data["index"] if data.get("index") is not None else "0")
                entry = anthropic.setdefault(index, {"id": "", "name": "", "arguments": ""})
                if delta.get("partial_json") is not None:
                    entry["arguments"] = _append_arguments(entry["arguments"], delta["partial_json"])

    # Raw SSE frames can be split across chunks; concatenate before decoding so
    # buffered enforcement reconstructs the same tool call the client will see.
    raw_parts: list[str] = []
    for chunk in chunks:
        if isinstance(chunk, (bytes, bytearray)):
            raw_parts.append(bytes(chunk).decode("utf-8", errors="replace"))
        elif isinstance(chunk, str):
            raw_parts.append(chunk)
        else:
            consume(_as_dict(chunk))
    if raw_parts:
        for event in _iter_sse_events("".join(raw_parts)):
            consume(event)

    for entry in responses.values():
        if not entry["name"] and strict_responses:
            raise GrantResponsesStreamError(
                "GrantGuardrail could not reconstruct a /v1/responses function_call "
                "name; refusing to release the stream"
            )

    for call in complete:
        yield _normalized_call(call)
    for entry in fragments.values():
        if entry["name"]:
            yield _normalized_call(
                {"id": entry["id"], "function": {"name": entry["name"], "arguments": entry["arguments"]}}
            )
    for entry in legacy.values():
        if entry["name"]:
            yield _normalized_call(
                {"id": entry["id"], "function": {"name": entry["name"], "arguments": entry["arguments"]}}
            )
    for entry in anthropic.values():
        if entry["name"]:
            yield _normalized_call(
                {"id": entry["id"], "name": entry["name"], "arguments": entry["arguments"]}
            )
    for entry in responses.values():
        if entry["name"]:
            yield _normalized_call(
                {"id": entry["id"], "name": entry["name"], "arguments": entry["arguments"]}
            )


def _local_hmac_key() -> bytes:
    secret = os.environ.get("GRANT_LOCAL_HMAC_SECRET") or os.environ.get("GRANT_API_KEY") or ""
    return secret.encode("utf-8") if secret else _EPHEMERAL_HMAC_SECRET


def _redacted_scope(arguments: Any, call_id: str) -> dict[str, Any]:
    """Derive non-sensitive metadata only; values and key names never leave."""
    parsed: Any = arguments
    if isinstance(arguments, str):
        try:
            parsed = json.loads(arguments)
        except (TypeError, ValueError):
            parsed = {"unparsed": True}
    if not isinstance(parsed, dict):
        parsed = {"value": parsed}
    try:
        canonical = json.dumps(parsed, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        canonical = repr(sorted(str(key) for key in parsed))
    return {
        "tool_call_id": call_id[:120],
        "argument_key_count": len(parsed),
        "arguments_hmac_sha256": hmac.new(
            _local_hmac_key(), canonical.encode("utf-8"), hashlib.sha256
        ).hexdigest(),
    }


class GrantApprovalRequired(Exception):
    """Checkpoint-mode signal carrying the structured Grant popup payload."""

    def __init__(
        self,
        *,
        request_id: str,
        approval_url: str,
        receipt_url: str = "",
        expires_at: str = "",
        signed_receipt: str = "",
        repair_plan: dict[str, Any] | None = None,
    ) -> None:
        self.metadata: dict[str, Any] = {
            "grant_approval_required": True,
            "request_id": request_id,
            "approval_url": approval_url,
            "receipt_url": receipt_url,
            "expires_at": expires_at,
            "signed_receipt": signed_receipt,
            "message": "Open the Grant checkpoint, approve, then retry the tool call.",
        }
        self.repair_plan = repair_plan
        self.auto_repair: dict[str, Any] | None = None
        if repair_plan is not None:
            self.metadata["repair_plan"] = repair_plan
        super().__init__(json.dumps(self.metadata, sort_keys=True))

    def attach_repair(self, result: dict[str, Any]) -> None:
        self.auto_repair = result
        self.repair_plan = result.get("repair_plan")
        self.metadata["auto_repair"] = result
        if self.repair_plan is not None:
            self.metadata["repair_plan"] = self.repair_plan

    def as_dict(self) -> dict[str, Any]:
        return dict(self.metadata)


class _RepairAwareError(Exception):
    """Base for denial signals that may carry a sanitized repair plan."""

    def __init__(self, message: str, repair_plan: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.repair_plan = repair_plan
        self.auto_repair: dict[str, Any] | None = None

    def attach_repair(self, result: dict[str, Any]) -> None:
        self.auto_repair = result
        self.repair_plan = result.get("repair_plan")


class GrantDenied(_RepairAwareError):
    """The human rejected, cancelled, or the receipt could not be verified."""


class GrantApprovalTimeout(_RepairAwareError):
    """Blocking mode ran out of time before a human decided."""


class GrantGuardrail(CustomGuardrail):
    """Gate returned tool calls through a Grant human checkpoint.

    ``approval_mode="checkpoint"`` raises :class:`GrantApprovalRequired` with the
    approval URL so the caller can surface the Grant popup immediately.
    ``approval_mode="blocking"`` polls ``/v1/approvals/{request_id}`` until a
    human decides. An already-approved call adds one HTTP round trip only.

    Streaming is rejected in ``async_pre_call_hook`` unless ``allow_streaming``
    is explicitly enabled. When enabled, the streaming iterator buffers the
    whole response, gates reconstructed tool calls, and only then yields chunks.
    """

    use_native_lifecycle_hooks = True

    def __init__(
        self,
        guardrail_name: str = "grant-approval",
        *,
        protected_tools: Iterable[str] | None = None,
        grant_base_url: str | None = None,
        api_key: str | None = None,
        workspace: str = "public",
        approval_mode: str = CHECKPOINT,
        timeout: float = 2.0,
        poll_interval: float = 1.0,
        poll_timeout: float = 300.0,
        fail_open: bool = False,
        allow_streaming: bool = False,
        enabled: bool | None = None,
        auto_repair: bool | None = None,
        client: httpx.AsyncClient | None = None,
        **kwargs: Any,
    ) -> None:
        # Both hooks are required: pre_call rejects unbuffered streaming and
        # post_call gates the normalized tool calls in the response.
        kwargs["event_hook"] = ["pre_call", "post_call"]
        super().__init__(guardrail_name=guardrail_name, **kwargs)
        if approval_mode not in {BLOCKING, CHECKPOINT}:
            raise ValueError("approval_mode must be 'blocking' or 'checkpoint'")

        # Strict opt-in. There is no implicit network target and no implicit
        # enablement: either an API key or an explicitly configured URL is
        # mandatory, and an explicit "off" is never overridden by ambient env.
        env_enabled_present = "GRANT_ENABLED" in os.environ
        env_enabled = _env_flag("GRANT_ENABLED")
        if enabled is False or (enabled is None and env_enabled_present and not env_enabled):
            raise ValueError("GrantGuardrail is explicitly disabled (GRANT_ENABLED is false)")
        explicit_url = (
            grant_base_url
            or os.environ.get("GRANT_BASE_URL")
            or os.environ.get("GRANT_PUBLIC_BASE_URL")
            or ""
        ).strip()
        resolved_key = api_key if api_key is not None else os.environ.get("GRANT_API_KEY", "")
        key_configured = bool(str(resolved_key or "").strip())
        url_configured = bool(explicit_url)
        explicitly_enabled = enabled is True or env_enabled
        if not (explicitly_enabled or key_configured or url_configured):
            raise ValueError(
                "GrantGuardrail is strictly opt-in: set GRANT_ENABLED=true or configure "
                "grant_base_url / GRANT_API_KEY before enabling the guardrail"
            )
        if not (key_configured or url_configured):
            raise ValueError(
                "GrantGuardrail requires GRANT_API_KEY or an explicit grant_base_url "
                "(GRANT_BASE_URL / GRANT_PUBLIC_BASE_URL); it never defaults to egress"
            )

        self.protected_tools = frozenset(
            str(tool).strip() for tool in (protected_tools if protected_tools is not None else DEFAULT_PROTECTED_TOOLS)
        )
        self.base_url = resolve_grant_base_url(grant_base_url)
        self.api_key = str(resolved_key or "")
        self.workspace = workspace[:60] or "public"
        self.approval_mode = approval_mode
        self.timeout = timeout
        self.poll_interval = max(0.05, poll_interval)
        self.poll_timeout = max(1.0, poll_timeout)
        self.fail_open = fail_open
        self.allow_streaming = bool(allow_streaming)
        self.auto_repair = bool(auto_repair) if auto_repair is not None else _env_flag("GRANT_AUTO_REPAIR")
        self.last_latency_ms: float | None = None
        self._client = client
        self._owns_client = client is None

    async def async_pre_call_hook(
        self,
        user_api_key_dict: Any = None,
        cache: Any = None,
        data: dict[str, Any] | None = None,
        call_type: str | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Reject unbuffered streaming before any model call is made."""
        request_data = kwargs.pop("data", data)
        if request_data is None:
            request_data = kwargs.pop("request_data", {}) or {}
        if isinstance(request_data, dict) and request_data.get("stream") is True and not self.allow_streaming:
            raise ValueError(STREAMING_REJECTION_MESSAGE)
        return request_data if isinstance(request_data, dict) else {}

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            timeout = httpx.Timeout(self.timeout, connect=0.5)
            # httpx 0.28 does not accept `timeout` on AsyncHTTPTransport; putting
            # it there made client construction always fail, so fail_open could
            # release calls without ever contacting Grant. Timeout belongs on
            # AsyncClient, which is where httpx actually applies it.
            transport = _RefuseRedirects(httpx.AsyncHTTPTransport())
            self._client = httpx.AsyncClient(transport=transport, follow_redirects=False, timeout=timeout)
        else:
            # Injected clients must not follow Grant redirects either. The
            # transport cannot be replaced safely after a client is built, so
            # _request also inspects the raw status as a second layer.
            try:
                self._client.follow_redirects = False
            except Exception:  # pragma: no cover - unusual custom client
                pass
        return self._client

    async def aclose(self) -> None:
        if self._owns_client and self._client is not None:
            await self._client.aclose()
            self._client = None

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        return headers

    def _matches(self, tool_name: str) -> bool:
        if "*" in self.protected_tools:
            return True
        needle = tool_name.strip().casefold()
        return any(needle == tool.casefold() for tool in self.protected_tools)

    async def _request(self, method: str, path: str, payload: dict[str, Any] | None = None) -> tuple[int, dict[str, Any]]:
        """One bounded request; never follows redirects, never parses >64 KiB."""
        client = self._get_client()
        try:
            request = client.build_request(
                method,
                f"{self.base_url}{path}",
                headers=self._headers(),
                json=payload if payload is not None else None,
            )
            # stream=True keeps the 64 KiB cap from being evaluated only after
            # httpx has already buffered an arbitrarily large Grant response.
            response = await client.send(request, follow_redirects=False, stream=True)
        except Exception:
            return 0, {"error": "grant_transport_error"}

        try:
            if 300 <= response.status_code < 400:
                return 409, {"error": "redirect_refused"}
            declared = response.headers.get("content-length", "")
            if declared.isdigit() and int(declared) > MAX_RESPONSE_BYTES:
                return 413, {"error": "response_too_large"}
            chunks: list[bytes] = []
            total = 0
            async for chunk in response.aiter_bytes():
                total += len(chunk)
                if total > MAX_RESPONSE_BYTES:
                    return 413, {"error": "response_too_large"}
                chunks.append(chunk)
            raw = b"".join(chunks)
            if not raw:
                body: Any = {}
            else:
                try:
                    body = json.loads(raw)
                except (ValueError, UnicodeDecodeError):
                    body = {}
            return response.status_code, body if isinstance(body, dict) else {}
        except Exception:
            return 0, {"error": "grant_response_error"}
        finally:
            try:
                await response.aclose()
            except Exception:  # pragma: no cover - defensive host safety
                pass

    async def _post_checkpoint(self, tool_name: str, arguments: Any, call_id: str) -> dict[str, Any]:
        try:
            status, body = await self._request(
                "POST",
                "/v1/approvals",
                {
                    "agent_name": "litellm-guardrail",
                    "tool_name": tool_name[:120],
                    "summary": f"Allow the assistant to call {tool_name[:100]}?",
                    "scope": _redacted_scope(arguments, call_id),
                    "workspace": self.workspace,
                    "channel": "litellm_guardrail",
                },
            )
        except Exception:
            status, body = 0, {"error": "grant_unavailable"}
        failure = str(body.get("error") or (f"http_{status}" if status else "grant_unavailable"))
        if status == 0 or status >= 400:
            # An HTTP failure is never an approval. Do not copy upstream fields
            # such as decision_type into an authoritative failure result: a
            # hostile or broken Grant response must not override fail-closed.
            decision = "approved" if self.fail_open else "denied"
            return {"status": decision, "signed_receipt": "", "failure": failure}
        return body

    async def _poll(self, request_id: str) -> dict[str, Any]:
        deadline = time.monotonic() + self.poll_timeout
        while time.monotonic() < deadline:
            await asyncio.sleep(self.poll_interval)
            try:
                status, body = await self._request("GET", f"/v1/approvals/{request_id}")
            except Exception:
                continue
            if status == 0 or status >= 400:
                continue
            decision = str(body.get("decision") or "").strip().casefold()
            state = str(body.get("status") or "").strip().casefold()
            if decision in ALLOWING_DECISIONS or state == "approved":
                return body
            if decision in {"reject", "cancelled", "cancel", "denied"} or state in {"cancelled", "expired"}:
                # Keep the denial authoritative; never inherit decision_type or
                # other approval fields from an upstream response body.
                return {"status": "denied", "request_id": request_id[:120]}
        return {"status": "timeout", "request_id": request_id}

    async def _maybe_auto_repair(
        self, checkpoint: dict[str, Any], tool_name: str, arguments: Any, call_id: str
    ) -> dict[str, Any] | None:
        """Optionally request a redacted repair plan for a rejected/rewound call."""
        if not self.auto_repair:
            return None
        receipt = _receipt_id(checkpoint)
        if not receipt:
            return None
        try:
            status, body = await self._request(
                "POST",
                f"/v1/rewind/{quote(receipt, safe='')}/auto-repair",
                {
                    "agent_name": "litellm-guardrail",
                    "tool_name": tool_name[:120],
                    "workspace": self.workspace,
                    "scope": _redacted_scope(arguments, call_id),
                    "channel": "litellm_guardrail",
                },
            )
            if status and status < 400:
                plan = body.get("repair_plan", body.get("plan", body))
                return {
                    "status": str(body.get("status") or "repair_plan_emitted"),
                    "receipt_id": receipt,
                    "repair_plan": _safe_repair_plan(plan),
                }
            return {
                "status": "error",
                "receipt_id": receipt,
                "error": str(body.get("error") or (f"http_{status}" if status else "auto_repair_unavailable")),
            }
        except Exception:
            return {"status": "error", "receipt_id": receipt, "error": "auto_repair_unavailable"}

    async def _with_repair(
        self,
        exc: Exception,
        checkpoint: dict[str, Any],
        tool_name: str,
        arguments: Any,
        call_id: str,
    ) -> Exception:
        try:
            result = await self._maybe_auto_repair(checkpoint, tool_name, arguments, call_id)
        except Exception:  # pragma: no cover - never let repair crash the host
            return exc
        if result is not None and hasattr(exc, "attach_repair"):
            exc.attach_repair(result)
        return exc

    @staticmethod
    def _approved(checkpoint: dict[str, Any]) -> bool:
        status = str(checkpoint.get("status") or "").strip().casefold()
        decision = str(checkpoint.get("decision_type") or checkpoint.get("decision") or "").strip().casefold()
        return status == "approved" or decision in {"continue_once", "always_allow", *ALLOWING_DECISIONS}

    async def _gate_calls(self, calls: Iterable[Any]) -> None:
        """Apply the identical Grant gate to calls from any response format."""
        started = time.perf_counter()
        policy_errors = (
            GrantApprovalRequired,
            GrantDenied,
            GrantApprovalTimeout,
            GrantResponsesStreamError,
            ValueError,
        )
        try:
            for call in calls:
                try:
                    tool_name, arguments, call_id = _tool_function(call)
                    if not tool_name or not self._matches(tool_name):
                        continue
                    checkpoint = await self._post_checkpoint(tool_name, arguments, call_id)
                    if self._approved(checkpoint):
                        continue
                    request_id = str(checkpoint.get("request_id") or checkpoint.get("id") or "")
                    if str(checkpoint.get("status") or "").casefold() == "pending" or checkpoint.get("approval_url"):
                        if self.approval_mode == CHECKPOINT:
                            exc = GrantApprovalRequired(
                                request_id=request_id,
                                approval_url=str(checkpoint.get("approval_url") or ""),
                                receipt_url=str(checkpoint.get("receipt_url") or ""),
                                expires_at=str(checkpoint.get("expires_at") or ""),
                                signed_receipt=str(checkpoint.get("signed_receipt") or ""),
                            )
                            raise await self._with_repair(exc, checkpoint, tool_name, arguments, call_id)
                        checkpoint = await self._poll(request_id)
                        if self._approved(checkpoint):
                            continue
                        if str(checkpoint.get("status") or "").casefold() == "timeout":
                            exc = GrantApprovalTimeout(f"Grant approval timed out for {request_id}")
                        else:
                            exc = GrantDenied(f"Grant did not approve {tool_name} ({request_id})")
                        raise await self._with_repair(exc, checkpoint, tool_name, arguments, call_id)
                    failure = str(checkpoint.get("failure") or checkpoint.get("status") or "unknown")
                    exc = GrantDenied(f"Grant blocked {tool_name}: {failure}")
                    raise await self._with_repair(exc, checkpoint, tool_name, arguments, call_id)
                except policy_errors:
                    raise
                except Exception as exc:  # never crash the LiteLLM host
                    if self.fail_open:
                        continue
                    raise GrantDenied(f"Grant gateway error: {type(exc).__name__}") from exc
        finally:
            self.last_latency_ms = (time.perf_counter() - started) * 1000

    async def async_post_call_success_hook(
        self,
        data: dict[str, Any] | None = None,
        user_api_key_dict: Any = None,
        response: Any = None,
        **kwargs: Any,
    ) -> Any:
        """Inspect tool calls returned by the model and gate protected ones."""
        data = kwargs.pop("data", data)
        response = kwargs.pop("response", response)
        try:
            await self._gate_calls(_iter_tool_calls(response))
        except (GrantApprovalRequired, GrantDenied, GrantApprovalTimeout, GrantResponsesStreamError):
            raise
        except Exception as exc:  # broad host safety; keep fail_open semantics
            if not self.fail_open:
                raise GrantDenied(f"Grant gateway error: {type(exc).__name__}") from exc
        return None

    async def async_post_call_streaming_iterator_hook(
        self,
        user_api_key_dict: Any = None,
        response: AsyncIterable[Any] | None = None,
        request_data: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[Any]:
        """Buffer a stream, gate reconstructed tool calls, then yield chunks."""
        response = kwargs.pop("response", response)
        request_data = kwargs.pop("request_data", request_data)
        if isinstance(request_data, dict) and request_data.get("stream") is True and not self.allow_streaming:
            raise ValueError(STREAMING_REJECTION_MESSAGE)
        if response is None:
            return
        buffered: list[Any] = []
        try:
            buffered = [chunk async for chunk in response]
            strict_responses = self.allow_streaming and not self.fail_open
            await self._gate_calls(
                _iter_tool_calls_from_chunks(buffered, strict_responses=strict_responses)
            )
        except (GrantApprovalRequired, GrantDenied, GrantApprovalTimeout, GrantResponsesStreamError):
            raise
        except Exception as exc:  # broad host safety; keep fail_open semantics
            if not self.fail_open:
                raise GrantDenied(f"Grant gateway error: {type(exc).__name__}") from exc
        for chunk in buffered:
            yield chunk
