"""Shared scripted upstream, custom logger probe, and proxy config helpers for recovered 4xx retry integration tests."""

from __future__ import annotations

import json
import os
import threading
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Final

import httpx2 as httpx
import yaml
from integration._support.client import eventually
from integration._support.wire import Reply, Request, Wire

from litellm.integrations.custom_logger import CustomLogger

OPENAI_DROP_MODEL: Final = "openai-recovered-drop"
OPENAI_STRICT_MODEL: Final = "openai-recovered-strict"
AZURE_AI_DROP_MODEL: Final = "azure-ai-recovered-drop"
AZURE_AI_STRICT_MODEL: Final = "azure-ai-recovered-strict"

SYNTHETIC_PROVIDER_KEY: Final = "<API_KEY>"


def _extract_payload(event: str, kwargs: Mapping[str, object], response_obj: object = None) -> bytes:
    standard: Final = kwargs.get("standard_logging_object")
    standard_recovered: Final = standard.get("recovered_provider_errors") if isinstance(standard, Mapping) else None
    additional_args: Final = kwargs.get("additional_args")
    complete_input: Final = (
        additional_args.get("complete_input_dict") if isinstance(additional_args, Mapping) else None
    )
    response_id: Final = getattr(response_obj, "id", None) if response_obj is not None else None
    record: Final[dict[str, object]] = {
        "event": event,
        "litellm_call_id": kwargs.get("litellm_call_id"),
        "response_id": response_id,
        "standard_recovered": standard_recovered,
        "details_recovered": kwargs.get("recovered_provider_errors"),
        "retried_request_body": kwargs.get("retried_request_body"),
        "complete_input_dict": complete_input,
        "optional_params": kwargs.get("optional_params"),
        "messages": kwargs.get("messages"),
    }
    return json.dumps(record, default=str).encode()


class RecoveredErrorProbe(CustomLogger):
    """Forwards pre-call, success, and failure hook payloads to the test's wire sink."""

    def log_pre_api_call(
        self, model: str, messages: object, kwargs: Mapping[str, object]
    ) -> None:
        url: Final = os.environ.get("RECOVERED_4XX_PROBE_URL")
        if not url:
            return
        additional_args: Final = kwargs.get("additional_args")
        complete_input: Final = (
            additional_args.get("complete_input_dict") if isinstance(additional_args, Mapping) else None
        )
        payload: Final = json.dumps(
            {
                "event": "pre_call",
                "litellm_call_id": kwargs.get("litellm_call_id"),
                "model": model,
                "messages": messages,
                "complete_input_dict": complete_input,
            },
            default=str,
        ).encode()
        with httpx.Client(trust_env=False) as client:
            client.post(url, content=payload).raise_for_status()

    async def async_log_success_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        url: Final = os.environ.get("RECOVERED_4XX_PROBE_URL")
        if not url:
            return
        async with httpx.AsyncClient(trust_env=False) as client:
            response: Final = await client.post(url, content=_extract_payload("async_success", kwargs, response_obj))
            response.raise_for_status()

    async def async_log_failure_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        url: Final = os.environ.get("RECOVERED_4XX_PROBE_URL")
        if not url:
            return
        async with httpx.AsyncClient(trust_env=False) as client:
            response: Final = await client.post(url, content=_extract_payload("async_failure", kwargs, response_obj))
            response.raise_for_status()


probe: Final = RecoveredErrorProbe()


def _marker_from_body(body: Mapping[str, object]) -> str:
    messages: Final = body.get("messages")
    if isinstance(messages, list):
        for message in reversed(messages):
            if not isinstance(message, Mapping):
                continue
            content = message.get("content")
            if isinstance(content, str) and content:
                return content
            if isinstance(content, list):
                for part in content:
                    if isinstance(part, Mapping) and isinstance(part.get("text"), str) and part["text"]:
                        return str(part["text"])
    return "unknown-marker"


def _has_tool_call_index(messages: object) -> bool:
    if not isinstance(messages, list):
        return False
    for message in messages:
        if not isinstance(message, Mapping):
            continue
        tool_calls = message.get("tool_calls")
        if isinstance(tool_calls, list):
            for call in tool_calls:
                if isinstance(call, Mapping) and "index" in call:
                    return True
    return False


def _has_consecutive_same_role(messages: object) -> bool:
    if not isinstance(messages, list) or len(messages) < 2:
        return False
    for index in range(len(messages) - 1):
        current = messages[index]
        following = messages[index + 1]
        if (
            isinstance(current, Mapping)
            and isinstance(following, Mapping)
            and current.get("role") == following.get("role")
            and current.get("role") in ("user", "assistant")
        ):
            return True
    return False


def _has_tool_extra_field(tools: object, field: str = "cache_control") -> bool:
    if not isinstance(tools, list):
        return False
    return any(isinstance(tool, Mapping) and field in tool for tool in tools)


def _success_reply(body: Mapping[str, object], marker: str) -> Reply:
    model_val: Final = body.get("model")
    model: Final = model_val if isinstance(model_val, str) else "gpt-4o-mini"
    response_id: Final = f"chatcmpl-{marker}"
    if body.get("stream") is True:
        chunk_one: Final = json.dumps(
            {
                "id": response_id,
                "object": "chat.completion.chunk",
                "created": 1700000000,
                "model": model,
                "choices": [{"index": 0, "delta": {"role": "assistant", "content": f"ok:{marker}"}, "finish_reason": None}],
            }
        )
        chunk_two: Final = json.dumps(
            {
                "id": response_id,
                "object": "chat.completion.chunk",
                "created": 1700000000,
                "model": model,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 12, "completion_tokens": 5, "total_tokens": 17},
            }
        )
        sse_body: Final = f"data: {chunk_one}\n\ndata: {chunk_two}\n\ndata: [DONE]\n\n".encode()
        return Reply(status=200, content_type="text/event-stream", body=sse_body)

    payload: Final = {
        "id": response_id,
        "object": "chat.completion",
        "created": 1700000000,
        "model": model,
        "choices": [
            {"index": 0, "message": {"role": "assistant", "content": f"ok:{marker}"}, "finish_reason": "stop"}
        ],
        "usage": {"prompt_tokens": 12, "completion_tokens": 5, "total_tokens": 17},
    }
    return Reply(status=200, body=json.dumps(payload).encode())


def _param_drop_422_body(param: str, *, extra_padding: str = "") -> bytes:
    detail: Final = {
        "detail": [
            {
                "loc": ["body", param],
                "msg": f"Extra inputs are not permitted{extra_padding}",
                "type": "extra_forbidden",
            }
        ]
    }
    return json.dumps(
        {
            "error": {
                "type": "invalid_request_error",
                "message": json.dumps(detail),
            }
        }
    ).encode()


class Recovered4xxUpstream:
    """Thread-safe scripted OpenAI + Azure AI upstream that triggers deterministic 4xx retry paths."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._requests: list[tuple[str, dict[str, object]]] = []
        self._hold_prefix: str | None = None
        self._hold_release = threading.Event()
        self._hold_release.set()
        self._held_count = 0

    def hold_requests(self, prefix: str) -> None:
        with self._lock:
            self._hold_prefix = prefix
            self._held_count = 0
            self._hold_release.clear()

    def release_held(self) -> None:
        with self._lock:
            self._hold_prefix = None
        self._hold_release.set()

    def held_count(self) -> int:
        with self._lock:
            return self._held_count

    def requests_for(self, marker: str) -> list[dict[str, object]]:
        with self._lock:
            return [body for seen_marker, body in self._requests if seen_marker == marker]

    def __call__(self, request: Request) -> Reply:
        raw_body: Final = json.loads(request.body)
        assert isinstance(raw_body, dict), raw_body
        body: Final[dict[str, object]] = raw_body
        marker: Final = _marker_from_body(body)
        with self._lock:
            self._requests.append((marker, body))
            should_hold: Final = self._hold_prefix is not None and self._hold_prefix in marker
            if should_hold:
                self._held_count += 1
        if should_hold:
            self._hold_release.wait(timeout=15.0)

        if "fail-401" in marker:
            return Reply(
                status=401,
                body=json.dumps(
                    {"error": {"type": "authentication_error", "message": "Invalid API key provided"}}
                ).encode(),
            )
        if "fail-500" in marker:
            return Reply(
                status=500,
                body=json.dumps({"error": {"type": "server_error", "message": "Internal provider error"}}).encode(),
            )
        if "fail-400" in marker:
            return Reply(
                status=400,
                body=json.dumps(
                    {"error": {"type": "invalid_request_error", "message": "Unrecoverable bad request"}}
                ).encode(),
            )

        if "double-422" in marker:
            return Reply(status=422, body=_param_drop_422_body("seed"))

        if "raw-non-json-422" in marker and "seed" in body:
            return Reply(
                status=422,
                content_type="text/plain",
                body=b"plain-text non-json 422 error body without json envelope",
            )

        if "malformed-422" in marker and "seed" in body:
            return Reply(
                status=422,
                body=json.dumps(
                    {
                        "error": {
                            "message": (
                                "not-json-detail; Extra parameters ['seed'] are not allowed. "
                                "Set extra-parameters to 'pass-through'"
                            )
                        }
                    }
                ).encode(),
            )

        if "azure-extra-params" in marker and "frequency_penalty" in body:
            return Reply(
                status=422,
                body=json.dumps(
                    {
                        "error": {
                            "type": "invalid_request_error",
                            "message": (
                                "Extra parameters ['frequency_penalty'] are not allowed. "
                                "Set extra-parameters to 'pass-through'"
                            ),
                        }
                    }
                ).encode(),
            )

        has_index: Final = _has_tool_call_index(body.get("messages"))
        has_tool_extra: Final = _has_tool_extra_field(body.get("tools"))
        if has_index and has_tool_extra:
            return Reply(
                status=422,
                body=json.dumps(
                    {
                        "error": {
                            "type": "invalid_request_error",
                            "message": (
                                "unknown field: parameter index is not a valid field; "
                                "Extra inputs are not permitted: tools[0].cache_control"
                            ),
                        }
                    }
                ).encode(),
            )
        if has_index:
            status: Final = 400 if "openai-sync" in marker else 422
            return Reply(
                status=status,
                body=json.dumps(
                    {
                        "error": {
                            "type": "invalid_request_error",
                            "message": "unknown field: parameter index is not a valid field",
                        }
                    }
                ).encode(),
            )
        if has_tool_extra:
            return Reply(
                status=422,
                body=json.dumps(
                    {
                        "error": {
                            "type": "invalid_request_error",
                            "message": "Extra inputs are not permitted: tools[0].cache_control",
                        }
                    }
                ).encode(),
            )

        if "alternating-roles" in marker and _has_consecutive_same_role(body.get("messages")):
            return Reply(
                status=400,
                body=json.dumps(
                    {
                        "error": {
                            "type": "invalid_request_error",
                            "message": "Conversation roles must alternate user/assistant/user/assistant/...",
                        }
                    }
                ).encode(),
            )

        messages_val: Final = body.get("messages")
        if (
            "last-msg-user" in marker
            and isinstance(messages_val, list)
            and messages_val
            and isinstance(messages_val[-1], Mapping)
            and messages_val[-1].get("role") != "user"
        ):
            return Reply(
                status=400,
                body=json.dumps(
                    {
                        "error": {
                            "type": "invalid_request_error",
                            "message": "Last message must have role `user`",
                        }
                    }
                ).encode(),
            )

        if "seed" in body:
            padding: Final = (" " + ("x" * 1500)) if "oversized-422" in marker else ""
            return Reply(status=422, body=_param_drop_422_body("seed", extra_padding=padding))

        return _success_reply(body, marker)


class ProbeCollector:
    """Thread-safe collector for events posted to the custom logger probe wire server."""

    def __init__(self, sink: Wire) -> None:
        self._sink = sink
        self._events: list[dict[str, object]] = []

    def all_events(self) -> list[dict[str, object]]:
        for req in self._sink.drain():
            parsed = json.loads(req.body)
            if isinstance(parsed, dict):
                self._events.append(parsed)
        return list(self._events)

    def for_call(self, call_id: str) -> list[dict[str, object]]:
        return [event for event in self.all_events() if event.get("litellm_call_id") == call_id]

    def wait_for_event(self, call_id: str, event_name: str, *, seconds: float = 30.0) -> dict[str, object]:
        matches: Final = eventually(
            lambda: [event for event in self.for_call(call_id) if event.get("event") == event_name],
            bool,
            seconds=seconds,
        )
        return matches[0]


class GenericApiCollector:
    """Thread-safe collector for batched StandardLoggingPayload events posted to the generic_api sink."""

    def __init__(self, sink: Wire) -> None:
        self._sink = sink
        self._events: list[dict[str, object]] = []

    def all_events(self) -> list[dict[str, object]]:
        for req in self._sink.drain():
            parsed = json.loads(req.body)
            if isinstance(parsed, list):
                for item in parsed:
                    if isinstance(item, dict):
                        self._events.append(item)
            elif isinstance(parsed, dict):
                self._events.append(parsed)
        return list(self._events)

    def wait_for_call(self, call_id: str, *, seconds: float = 30.0) -> dict[str, object]:
        matches: Final = eventually(
            lambda: [
                event
                for event in self.all_events()
                if event.get("litellm_call_id") == call_id or event.get("id") == call_id
            ],
            bool,
            seconds=seconds,
        )
        return matches[0]


def write_recovered_4xx_config(
    path: Path,
    upstream_url: str,
    *,
    include_generic_api: bool = True,
    drop_params: bool = True,
) -> Path:
    callbacks: Final[list[str]] = ["integration.observability._recovered_4xx_support.probe"]
    if include_generic_api:
        callbacks.append("generic_api")
    config: Final[dict[str, object]] = {
        "model_list": [
            {
                "model_name": OPENAI_DROP_MODEL,
                "litellm_params": {
                    "model": "openai/gpt-4o-mini",
                    "api_base": f"{upstream_url}/v1",
                    "api_key": SYNTHETIC_PROVIDER_KEY,
                    "drop_params": drop_params,
                },
            },
            {
                "model_name": OPENAI_STRICT_MODEL,
                "litellm_params": {
                    "model": "openai/gpt-4o-mini",
                    "api_base": f"{upstream_url}/v1",
                    "api_key": SYNTHETIC_PROVIDER_KEY,
                    "drop_params": False,
                },
            },
            {
                "model_name": AZURE_AI_DROP_MODEL,
                "litellm_params": {
                    "model": "azure_ai/mistral-large",
                    "api_base": upstream_url,
                    "api_key": SYNTHETIC_PROVIDER_KEY,
                    "drop_params": drop_params,
                },
            },
            {
                "model_name": AZURE_AI_STRICT_MODEL,
                "litellm_params": {
                    "model": "azure_ai/mistral-large",
                    "api_base": upstream_url,
                    "api_key": SYNTHETIC_PROVIDER_KEY,
                    "drop_params": False,
                },
            },
        ],
        "router_settings": {
            "disable_cooldowns": True,
        },
        "litellm_settings": {
            "drop_params": drop_params,
            "callbacks": callbacks,
            "DEFAULT_FLUSH_INTERVAL_SECONDS": 1,
        },
        "general_settings": {
            "master_key": "os.environ/LITELLM_MASTER_KEY",
            "database_url": "os.environ/DATABASE_URL",
            "disable_model_info_refresh": True,
        },
    }
    path.write_text(yaml.safe_dump(config))
    return path
