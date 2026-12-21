from __future__ import annotations

import json
import re
import threading
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal, TypeAlias

import yaml
from integration._support.client import Gateway, gateway_from_environment
from integration._support.process import OwnedProxy, owned_proxy_process
from integration._support.wire import Reply, Request, Wire, wire_server
from pydantic import JsonValue, TypeAdapter

Endpoint: TypeAlias = Literal["chat", "responses", "messages"]
ENDPOINTS: Final[tuple[Endpoint, ...]] = ("chat", "responses", "messages")
OPENAI_MODEL: Final = "cf-exceptions-openai"
ANTHROPIC_MODEL: Final = "cf-exceptions-anthropic"
PRE_BLOCK: Final = "cf-exceptions-pre-block"
PRE_MASK: Final = "cf-exceptions-pre-mask"
POST_BLOCK: Final = "cf-exceptions-post-block"
POST_MASK: Final = "cf-exceptions-post-mask"
ORDER_AB: Final = "cf-exceptions-order-ab"
ORDER_BA: Final = "cf-exceptions-order-ba"
MALFORMED: Final = "cf-exceptions-malformed"
WEAPONS: Final = "harmful_illegal_weapons"
SELF_HARM: Final = "harmful_self_harm"
REDACTED: Final = "[KEYWORD_REDACTED]"
OUTAGE_MARK: Final = "synthetic-provider-outage"
HOLD_MARK: Final = "synthetic-provider-hold"
REFUSAL: Final = re.compile(r"Content blocked: (\w+) ")
SENTENCE_END: Final = re.compile(r"(?<=[.?!] )")
JSON_OBJECT: Final = TypeAdapter(dict[str, JsonValue])

CATEGORY_FILES: Final[Mapping[str, Mapping[str, JsonValue]]] = {
    "audit_overlap": {
        "category_name": "audit_overlap",
        "description": "plain keywords whose exceptions overlap them or each other",
        "default_action": "BLOCK",
        "keywords": [
            {"keyword": "gamma", "severity": "high"},
            {"keyword": "delta one", "severity": "high"},
            {"keyword": "ab*cd", "severity": "high"},
            {"keyword": "la la", "severity": "high"},
        ],
        "exceptions": ["alpha beta", "beta gamma", "zeta", "bqc", "sing la"],
    },
    "audit_rules": {
        "category_name": "audit_rules",
        "description": "an always-block keyword, a sentence pair and a phrase pattern sharing one exception",
        "default_action": "BLOCK",
        "keywords": [],
        "always_block_keywords": [{"keyword": "omega", "severity": "high"}],
        "identifier_words": ["kappa"],
        "additional_block_words": ["lambda"],
        "phrase_patterns": [r"\bsigma\b.{0,20}\btau\b"],
        "exceptions": ["rho clause"],
    },
    "audit_below_threshold": {
        "category_name": "audit_below_threshold",
        "description": "lists chi below the configured threshold, so its exception must not excuse chi",
        "default_action": "BLOCK",
        "keywords": [{"keyword": "chi", "severity": "low"}],
        "exceptions": ["chi ray"],
    },
    "audit_above_threshold": {
        "category_name": "audit_above_threshold",
        "description": "enforces chi with no exception of its own",
        "default_action": "BLOCK",
        "keywords": [{"keyword": "chi", "severity": "high"}],
        "exceptions": [],
    },
    "audit_malformed": {
        "category_name": "audit_malformed",
        "description": "one keyword entry is a number, so it cannot be enforced, the others can",
        "default_action": "BLOCK",
        "keywords": [
            {"keyword": "tangerine", "severity": "high"},
            {"keyword": 1488, "severity": "high"},
        ],
        "always_block_keywords": [{"keyword": "quince", "severity": "high"}],
        "exceptions": [],
    },
    "audit_share_a": {
        "category_name": "audit_share_a",
        "description": "enforces psi and excuses it inside psi factor",
        "default_action": "BLOCK",
        "keywords": [{"keyword": "psi", "severity": "high"}],
        "exceptions": ["psi factor"],
    },
    "audit_share_b": {
        "category_name": "audit_share_b",
        "description": "enforces psi with no exception of its own",
        "default_action": "BLOCK",
        "keywords": [{"keyword": "psi", "severity": "high"}],
        "exceptions": [],
    },
}


def _category(name: str, action: str, files: Mapping[str, Path]) -> dict[str, JsonValue]:
    shipped: Final[dict[str, JsonValue]] = {
        "category": name,
        "enabled": True,
        "action": action,
        "severity_threshold": "medium",
    }
    return {**shipped, "category_file": str(files[name])} if name in files else shipped


def _content_filter(
    name: str, mode: str, action: str, categories: Sequence[str], files: Mapping[str, Path]
) -> dict[str, JsonValue]:
    return {
        "guardrail_name": name,
        "litellm_params": {
            "guardrail": "litellm_content_filter",
            "mode": mode,
            "default_on": False,
            "categories": [_category(category, action, files) for category in categories],
        },
    }


ENFORCED: Final = (
    WEAPONS,
    SELF_HARM,
    "audit_overlap",
    "audit_rules",
    "audit_below_threshold",
    "audit_above_threshold",
)


def write_config(directory: Path, provider_url: str) -> Path:
    files: Final = {name: directory / f"{name}.yaml" for name in CATEGORY_FILES}
    for name, path in files.items():
        path.write_text(yaml.safe_dump(dict(CATEGORY_FILES[name])))
    base: Final = yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
    config: Final = {
        **base,
        "litellm_settings": {**base["litellm_settings"], "cache": False},
        "model_list": [
            {
                "model_name": OPENAI_MODEL,
                "litellm_params": {
                    "model": "openai/gpt-4o-mini",
                    "api_base": f"{provider_url}/v1",
                    "api_key": "synthetic-openai-key",
                    "num_retries": 0,
                },
            },
            {
                "model_name": ANTHROPIC_MODEL,
                "litellm_params": {
                    "model": "anthropic/claude-sonnet-4-5-20250929",
                    "api_base": provider_url,
                    "api_key": "synthetic-anthropic-key",
                    "num_retries": 0,
                },
            },
        ],
        "guardrails": [
            _content_filter(PRE_BLOCK, "pre_call", "BLOCK", ENFORCED, files),
            _content_filter(POST_BLOCK, "post_call", "BLOCK", ENFORCED, files),
            _content_filter(PRE_MASK, "pre_call", "MASK", (WEAPONS, SELF_HARM, "audit_overlap"), files),
            _content_filter(POST_MASK, "post_call", "MASK", (WEAPONS, SELF_HARM, "audit_overlap"), files),
            _content_filter(ORDER_AB, "pre_call", "BLOCK", ("audit_share_a", "audit_share_b"), files),
            _content_filter(ORDER_BA, "pre_call", "BLOCK", ("audit_share_b", "audit_share_a"), files),
            _content_filter(MALFORMED, "pre_call", "BLOCK", ("audit_malformed",), files),
        ],
    }
    path: Final = directory / "content_filter_exceptions.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


def _content_text(content: JsonValue) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            str(part.get("text", ""))
            for part in content
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        )
    return ""


def prompt_of(request: Request) -> str:
    body: Final = JSON_OBJECT.validate_json(request.body)
    if request.target.endswith("/responses"):
        given: Final = body["input"]
        if isinstance(given, list) and given and isinstance(given[-1], dict):
            return _content_text(given[-1].get("content"))
        return _content_text(given)
    messages: Final = body["messages"]
    assert isinstance(messages, list) and messages and isinstance(messages[-1], dict), request.body
    return _content_text(messages[-1].get("content"))


def _sse(events: Sequence[Mapping[str, JsonValue]], named: bool) -> tuple[bytes, ...]:
    return tuple(
        (f"event: {event['type']}\n" if named else "").encode() + f"data: {json.dumps(event)}\n\n".encode()
        for event in events
    )


def _pieces(text: str) -> tuple[str, ...]:
    return tuple(SENTENCE_END.split(text))


def _chat_reply(text: str, streamed: bool) -> Reply:
    identity: Final = "chatcmpl-" + uuid.uuid4().hex
    if not streamed:
        return Reply(
            body=json.dumps(
                {
                    "id": identity,
                    "object": "chat.completion",
                    "created": 1,
                    "model": "gpt-4o-mini",
                    "choices": [
                        {"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}
                    ],
                    "usage": {"prompt_tokens": 3, "completion_tokens": 3, "total_tokens": 6},
                }
            ).encode()
        )
    pieces: Final = _pieces(text)
    events: Final = tuple(
        {
            "id": identity,
            "object": "chat.completion.chunk",
            "created": 1,
            "model": "gpt-4o-mini",
            "choices": [
                {
                    "index": 0,
                    "delta": {"role": "assistant", "content": piece} if index == 0 else {"content": piece},
                    "finish_reason": "stop" if index == len(pieces) - 1 else None,
                }
            ],
        }
        for index, piece in enumerate(pieces)
    )
    return Reply(chunks=(*_sse(events, named=False), b"data: [DONE]\n\n"), content_type="text/event-stream")


def _messages_reply(text: str, streamed: bool) -> Reply:
    message: Final = {
        "id": "msg_" + uuid.uuid4().hex,
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-4-5-20250929",
        "content": [{"type": "text", "text": text}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 3, "output_tokens": 3},
    }
    if not streamed:
        return Reply(body=json.dumps(message).encode())
    events: Final = (
        {
            "type": "message_start",
            "message": {
                **message,
                "content": [],
                "stop_reason": None,
                "usage": {"input_tokens": 3, "output_tokens": 0},
            },
        },
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        *(
            {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": piece}}
            for piece in _pieces(text)
        ),
        {"type": "content_block_stop", "index": 0},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn", "stop_sequence": None},
            "usage": {"output_tokens": 3},
        },
        {"type": "message_stop"},
    )
    return Reply(chunks=_sse(events, named=True), content_type="text/event-stream")


def _responses_reply(text: str, streamed: bool) -> Reply:
    item_id: Final = "msg_" + uuid.uuid4().hex
    output: Final = {
        "type": "message",
        "id": item_id,
        "status": "completed",
        "role": "assistant",
        "content": [{"type": "output_text", "text": text, "annotations": []}],
    }
    response: Final = {
        "id": "resp_" + uuid.uuid4().hex,
        "object": "response",
        "created_at": 1,
        "status": "completed",
        "model": "gpt-4o-mini",
        "output": [output],
        "usage": {"input_tokens": 3, "output_tokens": 3, "total_tokens": 6},
    }
    if not streamed:
        return Reply(body=json.dumps(response).encode())
    part: Final = {"item_id": item_id, "output_index": 0, "content_index": 0}
    events: Final = (
        {"type": "response.created", "response": {**response, "status": "in_progress", "output": []}},
        {"type": "response.in_progress", "response": {**response, "status": "in_progress", "output": []}},
        {"type": "response.output_item.added", "output_index": 0, "item": {**output, "content": []}},
        {"type": "response.content_part.added", **part, "part": {"type": "output_text", "text": "", "annotations": []}},
        *({"type": "response.output_text.delta", **part, "delta": piece} for piece in _pieces(text)),
        {"type": "response.output_text.done", **part, "text": text},
        {"type": "response.content_part.done", **part, "part": output["content"][0]},
        {"type": "response.output_item.done", "output_index": 0, "item": output},
        {"type": "response.completed", "response": response},
    )
    return Reply(
        chunks=_sse(tuple({**event, "sequence_number": index} for index, event in enumerate(events)), named=True),
        content_type="text/event-stream",
    )


def echo_provider(release: threading.Event | None = None) -> Callable[[Request], Reply]:
    """The scripted provider answers every call with the caller's last prompt, so a post_call guardrail scans exactly
    the reply the test wrote"""

    def respond(request: Request) -> Reply:
        text: Final = prompt_of(request)
        if OUTAGE_MARK in text:
            return Reply(
                status=503, body=b'{"error": {"message": "synthetic provider outage", "type": "server_error"}}'
            )
        if HOLD_MARK in text and release is not None:
            assert release.wait(timeout=120), "the held provider call was never released"
        streamed: Final = bool(JSON_OBJECT.validate_json(request.body).get("stream"))
        if request.target.endswith("/v1/messages"):
            return _messages_reply(text, streamed)
        if request.target.endswith("/v1/responses"):
            return _responses_reply(text, streamed)
        assert request.target.endswith("/v1/chat/completions"), request.target
        return _chat_reply(text, streamed)

    return respond


@dataclass(frozen=True, slots=True)
class Rig:
    proxy: OwnedProxy
    provider: Wire

    @property
    def gateway(self) -> Gateway:
        return self.proxy.gateway

    def prompts_received(self) -> tuple[str, ...]:
        return tuple(prompt_of(request) for request in self.provider.drain())


@contextmanager
def content_filter_rig(directory: Path, release: threading.Event | None = None) -> Iterator[Rig]:
    with (
        gateway_from_environment() as gateway,
        wire_server(echo_provider(release)) as provider,
        owned_proxy_process(
            gateway,
            directory,
            {"LITELLM_CONTENT_FILTER_ALLOW_EXTERNAL_PATHS": "true"},
            config=write_config(directory, provider.url),
            workers=2,
        ) as proxy,
    ):
        yield Rig(proxy, provider)


def marker() -> str:
    return "mark-" + uuid.uuid4().hex


@dataclass(frozen=True, slots=True)
class Outcome:
    status: int
    text: str
    error: str

    @property
    def refused_by(self) -> str:
        """The category named in the refusal, or an empty string when nothing was refused"""
        named: Final = REFUSAL.search(self.error)
        return named.group(1) if named else ""


def _request_body(endpoint: Endpoint, prompt: str, streamed: bool, guardrail: str) -> dict[str, JsonValue]:
    common: Final[dict[str, JsonValue]] = {"stream": streamed, "guardrails": [guardrail]}
    if endpoint == "responses":
        return {"model": OPENAI_MODEL, "input": prompt, **common}
    if endpoint == "messages":
        return {"model": ANTHROPIC_MODEL, "max_tokens": 64, "messages": [{"role": "user", "content": prompt}], **common}
    return {"model": OPENAI_MODEL, "messages": [{"role": "user", "content": prompt}], **common}


PATHS: Final[Mapping[Endpoint, str]] = {
    "chat": "/v1/chat/completions",
    "responses": "/v1/responses",
    "messages": "/v1/messages",
}


def _reply_text(endpoint: Endpoint, body: Mapping[str, JsonValue]) -> str:
    if endpoint == "chat":
        choices: Final = body["choices"]
        assert isinstance(choices, list) and isinstance(choices[0], dict), body
        message: Final = choices[0]["message"]
        assert isinstance(message, dict), body
        return _content_text(message.get("content"))
    if endpoint == "messages":
        return _content_text(body["content"])
    output: Final = body["output"]
    assert isinstance(output, list), body
    return "".join(_content_text(item.get("content")) for item in output if isinstance(item, dict))


def _streamed_piece(payload: Mapping[str, JsonValue]) -> str:
    kind: Final = payload.get("type")
    if kind == "response.output_text.delta":
        return str(payload.get("delta", ""))
    delta: Final = payload.get("delta")
    if kind == "content_block_delta" and isinstance(delta, dict):
        return str(delta.get("text", ""))
    choices: Final = payload.get("choices")
    if isinstance(choices, list):
        return "".join(
            str(choice["delta"].get("content") or "")
            for choice in choices
            if isinstance(choice, dict) and isinstance(choice.get("delta"), dict)
        )
    return ""


def _streamed_error(payload: Mapping[str, JsonValue]) -> str:
    if "error" in payload or payload.get("type") in ("error", "response.failed"):
        return json.dumps(payload)
    return ""


def _payloads(lines: Iterator[str]) -> tuple[dict[str, JsonValue], ...]:
    data: Final = tuple(line[len("data:") :].strip() for line in lines if line.startswith("data:"))
    return tuple(JSON_OBJECT.validate_json(item) for item in data if item and item != "[DONE]")


def call(
    gateway: Gateway, endpoint: Endpoint, prompt: str, guardrail: str, *, streamed: bool = False, key: str | None = None
) -> Outcome:
    headers: Final = {"Authorization": f"Bearer {key or gateway.key}"}
    body: Final = _request_body(endpoint, prompt, streamed, guardrail)
    if not streamed:
        response: Final = gateway.client.post(PATHS[endpoint], json=body, headers=headers)
        if response.status_code != 200:
            return Outcome(response.status_code, "", response.text)
        return Outcome(200, _reply_text(endpoint, JSON_OBJECT.validate_json(response.content)), "")
    with gateway.client.stream("POST", PATHS[endpoint], json=body, headers=headers) as streaming:
        if streaming.status_code != 200:
            return Outcome(streaming.status_code, "", streaming.read().decode())
        payloads: Final = _payloads(streaming.iter_lines())
    return Outcome(
        200,
        "".join(_streamed_piece(payload) for payload in payloads),
        "".join(_streamed_error(payload) for payload in payloads),
    )


def send(rig: Rig, endpoint: Endpoint, prompt: str, guardrail: str, *, streamed: bool = False) -> Outcome:
    return call(rig.gateway, endpoint, prompt, guardrail, streamed=streamed)


def reached_provider(rig: Rig, sent_markers: Sequence[str]) -> tuple[bool, ...]:
    """Which markers the provider received, read together with a control call that must have reached it, so an
    absence never passes on an empty observation log"""
    control: Final = marker()
    answered: Final = call(rig.gateway, "chat", f"{control} control call", PRE_BLOCK)
    assert (answered.status, answered.text) == (200, f"{control} control call"), answered
    received: Final = "\n".join(rig.prompts_received())
    assert control in received, received
    return tuple(sent in received for sent in sent_markers)
