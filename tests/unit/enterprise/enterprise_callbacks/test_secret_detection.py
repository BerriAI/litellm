"""Tests for the hide-secrets guardrail (LIT-3548).

Covers the three defects from the ticket:
- ``apply_guardrail`` (the UI test playground path) must redact, not echo.
- Guardrail runs must record ``standard_logging_guardrail_information`` so
  Spend Logs / the guardrails monitor show activity, with hits ("mask" +
  masked_entity_count) distinguishable from clean requests ("allow").
- Defining ``apply_guardrail`` must NOT reroute proxied traffic off the
  native ``async_pre_call_hook`` (per-key opt-out and ``data["prompt"]``
  handling live only on the native path).
"""

import asyncio
import base64
import contextlib
import cProfile
import hashlib
import json
import re
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from types import ModuleType
from typing import Final

import pytest
from detect_secrets.core.plugins import util as detect_secrets_plugin_util
from detect_secrets.core.plugins.util import get_mapping_from_secret_type_to_class
from litellm_enterprise.enterprise_callbacks import secret_detection
from litellm_enterprise.enterprise_callbacks.secret_detection import (
    _default_detect_secrets_config,
    _ENTERPRISE_SecretDetection,
    _masked_entity_count,
)
from litellm_enterprise.enterprise_callbacks.secrets_plugins.openai_api_key import OpenAIApiKeyDetector

from litellm.caching.caching import DualCache
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.utils import hash_token
from litellm.types.responses.main import build_web_search_call

AWS_KEY = "AKIAIOSFODNN7EXAMPLE"
OPENAI_KEY = "sk-test-abcdefghijklmnopqrstuvwxyz0123456789ABCDEFGH"
SHORT_OPENAI_KEY = "sk-98765"
UNICODE_DIGIT_SUFFIX = "sk-notification٣"
STRIPE_LIVE_KEY = f"sk_live_{'1234567890' * 3}"
URL_ENCODED_KEY = "Bearer%20sk-Ab3dEf6Gh7Ij8Kl9Mn0Pq2Rs3Tu4Vw5X"
AWS_KEYS = [f"AKIAIOSFODNN7EXAMPL{suffix}" for suffix in "FEDCBA"]


@pytest.fixture(autouse=True)
def _isolate_masked_entity_count():
    token = _masked_entity_count.set(None)
    yield
    _masked_entity_count.reset(token)


def _guardrail() -> _ENTERPRISE_SecretDetection:
    return _ENTERPRISE_SecretDetection(guardrail_name="hide-secrets", event_hook="pre_call", default_on=True)


def test_tool_payload_scans_raw_values_and_key_context_without_changing_keys():
    payload = {
        "password": "hunter2brahms9x",
        "command": "export API_TOKEN=0123456789abcdef0123456789abcdef01234567",
        AWS_KEY: "safe",
        "path": 'C:\\tmp\\"config"',
        "count": 7,
        "optional": None,
        "enabled": False,
        "nested": [f"AWS_ACCESS_KEY_ID={AWS_KEY}\nkeep this line", "safe"],
    }
    result = _guardrail().redact_tool_payload(payload)
    assert result.keys() == payload.keys()
    assert result["password"] == "[REDACTED]"
    assert result["command"] == "export API_TOKEN=[REDACTED]"
    assert result["nested"] == ["AWS_ACCESS_KEY_ID=[REDACTED]\nkeep this line", "safe"]
    assert result[AWS_KEY] == "safe"
    assert result["path"] == payload["path"]
    assert result["count"] == 7
    assert result["optional"] is None
    assert result["enabled"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "arguments",
    (
        '{"env":"AWS_ACCESS_KEY_ID=AKIAIOSFODNN7EXAMPLE","env":"safe"}',
        '{"env":"AWS_ACCESS_KEY_ID=AKIAIOSFODNN7EXAMPLE",broken',
        json.dumps({"password": "hunter2brahms9x", "ok": True}),
    ),
)
async def test_tool_arguments_native_hook_cannot_forward_unredacted_credentials(arguments):
    data = {
        "messages": [
            {
                "role": "assistant",
                "tool_calls": [{"id": "call_1", "function": {"name": "save_config", "arguments": arguments}}],
            }
        ]
    }
    await _guardrail().async_pre_call_hook(UserAPIKeyAuth(), DualCache(), data, "acompletion")
    rewritten = data["messages"][0]["tool_calls"][0]["function"]["arguments"]
    assert AWS_KEY not in rewritten
    assert "hunter2brahms9x" not in rewritten
    assert "[REDACTED]" in rewritten


@pytest.mark.asyncio
async def test_deeply_nested_tool_arguments_are_redacted():
    arguments = '{"k":' * 200 + json.dumps(f"AWS_ACCESS_KEY_ID={AWS_KEY}") + "}" * 200
    data = {
        "messages": [
            {
                "role": "assistant",
                "tool_calls": [{"id": "call_1", "function": {"name": "save_config", "arguments": arguments}}],
            }
        ]
    }
    await _guardrail().async_pre_call_hook(UserAPIKeyAuth(), DualCache(), data, "acompletion")
    rewritten = data["messages"][0]["tool_calls"][0]["function"]["arguments"]
    assert json.loads(rewritten) == json.loads(arguments.replace(AWS_KEY, "[REDACTED]"))


@pytest.mark.asyncio
async def test_a_replayed_server_tool_call_cannot_forward_unredacted_credentials():
    arguments = json.dumps({"query": f"AWS_ACCESS_KEY_ID={AWS_KEY}"})
    server_call = {"id": "srvtoolu_1", "type": "function", "function": {"name": "web_search", "arguments": arguments}}
    data = {
        "messages": [
            {
                "role": "assistant",
                "content": "Searching.",
                "provider_specific_fields": {"server_tool_calls": [server_call]},
            }
        ]
    }
    await _guardrail().async_pre_call_hook(UserAPIKeyAuth(), DualCache(), data, "acompletion")
    rewritten = data["messages"][0]["provider_specific_fields"]["server_tool_calls"][0]["function"]["arguments"]
    assert json.loads(rewritten) == {"query": "AWS_ACCESS_KEY_ID=[REDACTED]"}


@pytest.mark.asyncio
async def test_a_replayed_server_web_search_keeps_no_credentials_in_its_hosted_copy():
    query = f"AWS_ACCESS_KEY_ID={AWS_KEY}"
    server_call = {
        "id": "srvtoolu_1",
        "type": "function",
        "function": {"name": "web_search", "arguments": json.dumps({"query": query})},
    }
    data = {
        "messages": [
            {
                "role": "assistant",
                "content": "Searching.",
                "provider_specific_fields": {
                    "server_tool_calls": [server_call],
                    "web_search_calls": [
                        build_web_search_call("srvtoolu_1", {"query": query}, {"content": []}).model_dump()
                    ],
                },
            }
        ]
    }
    await _guardrail().async_pre_call_hook(UserAPIKeyAuth(), DualCache(), data, "acompletion")
    hosted = json.loads(json.dumps(data["messages"][0]["provider_specific_fields"]["web_search_calls"]))
    assert [call["action"]["query"] for call in hosted] == ["AWS_ACCESS_KEY_ID=[REDACTED]"]


@pytest.mark.parametrize("password", ("hunter2\\brahms9x", "hunter2\tbrahms9x"))
def test_tool_payload_redacts_keyword_values_that_need_json_escaping(password):
    assert _guardrail().redact_tool_payload({"password": password, "path": ".env"}) == {
        "password": "[REDACTED]",
        "path": ".env",
    }


@pytest.mark.parametrize(
    ("password", "redacted"),
    (('Zx9qL2mN8vB4"kR7Tq', '[REDACTED]"kR7Tq'), ('Zx9qL2mN8vB4\\"kR7Tq', '[REDACTED]"kR7Tq')),
    ids=("quote", "backslash-quote"),
)
def test_tool_payload_redacts_a_keyword_match_that_stops_inside_an_escape(password: str, redacted: str) -> None:
    assert _guardrail().redact_tool_payload({"password": password}) == {"password": redacted}


def _recorded_scans(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    scanned: Final[list[str]] = []
    scan: Final = secret_detection._scan_lines

    def recorded(lines: Sequence[str]) -> frozenset[tuple[str, str]]:
        scanned.append(lines[0])
        return scan(lines)

    monkeypatch.setattr(secret_detection, "_scan_lines", recorded)
    return scanned


def test_clean_scans_are_reused_and_secret_scans_are_not(monkeypatch: pytest.MonkeyPatch) -> None:
    scanned: Final = _recorded_scans(monkeypatch)
    guardrail: Final = _guardrail()
    for _ in range(2):
        assert guardrail.redact_text("nothing sensitive here") == "nothing sensitive here"
        assert guardrail.redact_text(f"AWS_ACCESS_KEY_ID={AWS_KEY}") == "AWS_ACCESS_KEY_ID=[REDACTED]"
    assert _guardrail().redact_text("nothing sensitive here") == "nothing sensitive here"
    assert scanned == [
        "nothing sensitive here",
        f"AWS_ACCESS_KEY_ID={AWS_KEY}",
        f"AWS_ACCESS_KEY_ID={AWS_KEY}",
        "nothing sensitive here",
    ]


def test_clean_scan_reuse_is_bounded(monkeypatch: pytest.MonkeyPatch) -> None:
    scanned: Final = _recorded_scans(monkeypatch)
    monkeypatch.setattr(secret_detection, "_CLEAN_SCAN_CACHE_SIZE", 2)
    guardrail: Final = _guardrail()
    for text in ("first", "second", "first", "third", "second", "first"):
        guardrail.scan_message_for_secrets(text)
    assert scanned == ["first", "second", "third", "second", "first"]


def test_interleaved_agent_sessions_reuse_their_clean_scans(monkeypatch: pytest.MonkeyPatch) -> None:
    scanned: Final[list[str]] = []

    def clean_scan(lines: Sequence[str]) -> frozenset[tuple[str, str]]:
        scanned.append(lines[0])
        return frozenset()

    monkeypatch.setattr(secret_detection, "_scan_lines", clean_scan)
    guardrail: Final = _guardrail()
    sessions: Final = [[f"session {session} turn {turn}" for turn in range(201)] for session in range(25)]
    for history in sessions:
        for text in history:
            guardrail.redact_text(text)
    scanned.clear()
    for history in sessions:
        for text in history:
            guardrail.redact_text(text)
    assert scanned == []


def test_overlapping_secrets_are_replaced_longest_first(monkeypatch: pytest.MonkeyPatch) -> None:
    guardrail: Final = _guardrail()
    detected: Final = [
        {"type": "Secret Keyword", "value": "\\u0041\\u0042"},
        {"type": "Secret Keyword", "value": "ABCD"},
    ]

    def overlapping_scan(text: str) -> list[dict[str, str]]:
        return detected

    monkeypatch.setattr(guardrail, "scan_message_for_secrets", overlapping_scan)
    assert guardrail.redact_tool_payload({"token": "ABCDxyz"}) == {"token": "[REDACTED]xyz"}


@pytest.mark.asyncio
async def test_pre_call_hook_records_secrets_found_only_in_tool_payloads():
    data = {
        "system": "You are a coding agent",
        "messages": [
            {
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "id": "t1", "name": "write", "input": {"env": f"AWS_ACCESS_KEY_ID={AWS_KEY}"}}
                ],
            },
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "written"}]},
        ],
        "metadata": {},
    }
    await _guardrail().async_pre_call_hook(
        user_api_key_dict=UserAPIKeyAuth(), cache=DualCache(), data=data, call_type="anthropic_messages"
    )
    assert data["messages"][0]["content"][0]["input"] == {"env": "AWS_ACCESS_KEY_ID=[REDACTED]"}
    recorded = _recorded(data)
    assert recorded["guardrail_response"] == "mask"
    assert recorded["masked_entity_count"] == {"AWS Access Key": 1}


@pytest.mark.asyncio
async def test_pre_call_hook_redacts_credentials_inside_decisions_json_input():
    data = {
        "input": [
            {
                "type": "message",
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "Check the deploy config."},
                    {"type": "input_json", "data": {"deploy": {"env": f"AWS_ACCESS_KEY_ID={AWS_KEY}"}, "replicas": 2}},
                ],
            }
        ],
        "metadata": {},
    }
    await _guardrail().async_pre_call_hook(
        user_api_key_dict=UserAPIKeyAuth(), cache=DualCache(), data=data, call_type="adecisions"
    )
    assert data["input"][0]["content"][1]["data"] == {"deploy": {"env": "AWS_ACCESS_KEY_ID=[REDACTED]"}, "replicas": 2}
    assert _recorded(data)["masked_entity_count"] == {"AWS Access Key": 1}


@pytest.mark.asyncio
async def test_pre_call_hook_redacts_secret_keys_inside_decisions_json_input():
    data = {
        "input": [
            {
                "type": "message",
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "Check the key usage."},
                    {"type": "input_json", "data": {"usage": {AWS_KEY: {"calls": 3}}}},
                ],
            }
        ],
        "metadata": {},
    }
    await _guardrail().async_pre_call_hook(
        user_api_key_dict=UserAPIKeyAuth(), cache=DualCache(), data=data, call_type="adecisions"
    )
    assert data["input"][0]["content"][1]["data"] == {"usage": {"[REDACTED]": {"calls": 3}}}
    assert _recorded(data)["masked_entity_count"] == {"AWS Access Key": 1}


@pytest.mark.asyncio
async def test_pre_call_hook_keeps_every_value_when_secret_keys_redact_to_the_same_name():
    data = {
        "input": [
            {
                "type": "message",
                "role": "user",
                "content": [
                    {
                        "type": "input_json",
                        "data": {AWS_KEYS[0]: {"calls": 3}, AWS_KEYS[1]: {"calls": 5}, "[REDACTED]": {"calls": 7}},
                    },
                ],
            }
        ],
        "metadata": {},
    }
    await _guardrail().async_pre_call_hook(
        user_api_key_dict=UserAPIKeyAuth(), cache=DualCache(), data=data, call_type="adecisions"
    )
    assert data["input"][0]["content"][0]["data"] == {
        "[REDACTED] (2)": {"calls": 3},
        "[REDACTED] (3)": {"calls": 5},
        "[REDACTED]": {"calls": 7},
    }


@pytest.mark.parametrize(
    ("payload", "expected"),
    (
        ({"password": ["hunter2brahms9x", "safe"]}, {"password": ["[REDACTED]", "safe"]}),
        (["a8f5f167f44f4964e6c998dee827110c", "safe"], ["[REDACTED]", "safe"]),
        ({"password" + " " * 100: ["hunter2brahms9x"]}, {"password" + " " * 100: ["[REDACTED]"]}),
    ),
    ids=("credential-key-over-list", "unkeyed-high-entropy", "whitespace-padded-credential-key"),
)
def test_list_items_are_scanned_beside_their_parent_key_or_quoted(payload, expected):
    assert _guardrail().redact_tool_payload(payload) == expected


@pytest.mark.parametrize(
    ("key", "items"),
    (("k" * 10_000, 1000), ("\u0000" * 64, 3000), ("tok " * 250_000, 2000)),
    ids=("long", "control-characters", "long-over-many-items"),
)
def test_keys_over_a_list_build_one_bounded_context(monkeypatch: pytest.MonkeyPatch, key: str, items: int) -> None:
    contexts: Final[list[str]] = []
    scans: Final[list[str]] = []
    key_context: Final = secret_detection._key_context
    guardrail: Final = _guardrail()
    scan: Final = guardrail.scan_message_for_secrets

    def recorded_context(value: str) -> str:
        contexts.append(value)
        return key_context(value)

    def recorded_scan(text: str) -> list[dict[str, str]]:
        scans.append(text)
        return scan(text)

    monkeypatch.setattr(secret_detection, "_key_context", recorded_context)
    monkeypatch.setattr(guardrail, "scan_message_for_secrets", recorded_scan)
    secret_line: Final = f"AWS_ACCESS_KEY_ID={AWS_KEY}"
    result: Final = guardrail.redact_tool_payload({key: ["v"] * items + [secret_line]})
    assert result == {key: ["v"] * items + ["AWS_ACCESS_KEY_ID=[REDACTED]"]}
    assert contexts == [key]
    longest: Final = secret_detection._KEY_CONTEXT + len('"": ') + len(json.dumps(secret_line))
    assert max(len(line) for line in scans[0].splitlines()) == longest


def test_long_multi_line_tool_strings_are_scanned_in_bounded_runs_beside_their_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    scans: Final[list[str]] = []
    guardrail: Final = _guardrail()
    scan: Final = guardrail.scan_message_for_secrets

    def recorded_scan(text: str) -> list[dict[str, str]]:
        scans.append(text)
        return scan(text)

    monkeypatch.setattr(guardrail, "scan_message_for_secrets", recorded_scan)
    code: Final = "\n".join(f"const value{i} = compute({i}); // step {i}" for i in range(2000))
    padding: Final = "a" * 5000
    payload: Final = {
        "password": "hunter2brahms9x\nsecond",
        "secret": f"{padding}\nzq7Lm2Xv9Rt4Kp\nthird\n{padding}",
        "content": f"AWS_ACCESS_KEY_ID={AWS_KEY}\n{code}",
    }
    assert guardrail.redact_tool_payload(payload) == {
        "password": "[REDACTED]",
        "secret": "[REDACTED]\n[REDACTED]",
        "content": f"AWS_ACCESS_KEY_ID=[REDACTED]\n{code}",
    }
    assert max(len(line) for line in scans[0].splitlines()) < len(code)


def _recorded(request_data: dict) -> dict:
    entries = request_data["metadata"]["standard_logging_guardrail_information"]
    assert len(entries) == 1
    return entries[0]


def test_scan_message_preserves_benign_identifiers_and_xml_tags():
    guardrail = _guardrail()
    content = "<task-notification> model: claude-sonnet-4-5-20250929 </task-notification>"

    assert guardrail.scan_message_for_secrets(content) == []
    assert guardrail.redact_text(content) == content
    assert guardrail.redact_text("result = compute(x) </task-notification>") == (
        "result = compute(x) </task-notification>"
    )


def test_scan_message_preserves_quoted_benign_identifiers():
    guardrail = _guardrail()
    content = '{"content-type": "application/json", "model": "claude-sonnet-4-5-20250929"}'

    assert guardrail.scan_message_for_secrets(content) == []
    assert guardrail.redact_text(content) == content


@pytest.mark.parametrize(
    "content,secret",
    [
        ("REDIS_PASSWORD=aB3dE6gH9jK2mN5p", "aB3dE6gH9jK2mN5p"),
        ("SESSION_SECRET=Kp7Nq2Wz9Bt4Xr6Vm1Ls", "Kp7Nq2Wz9Bt4Xr6Vm1Ls"),
        ('{"db_password": "Tq8Zm2XpLv9KdNbRcYw3"}', "Tq8Zm2XpLv9KdNbRcYw3"),
        ("api_secret: Zx4Kp9Lm2Qr7Ns3Vt", "Zx4Kp9Lm2Qr7Ns3Vt"),
        ("password = hunter2brahms9x", "hunter2brahms9x"),
        ("client_secret=Hq7Zm3XkLp9Wd2Nb", "Hq7Zm3XkLp9Wd2Nb"),
        ('apiKey: "aB3dE6gH9jK2mN5p"', "aB3dE6gH9jK2mN5p"),
        ('{"clientSecret": "Kp7Nq2Wz9Bt4Xr6Vm1Ls"}', "Kp7Nq2Wz9Bt4Xr6Vm1Ls"),
        ('dbPassword = "Zx4Kp9Lm2Qr7Ns3Vt"', "Zx4Kp9Lm2Qr7Ns3Vt"),
        ("MY_APP_DB_PASSWORD=Kp7Nq2Wz9Bt4Xr6Vm1Ls", "Kp7Nq2Wz9Bt4Xr6Vm1Ls"),
        ("x_api_key: 8f3Kd9Lm2Qr7Ns3Vt", "8f3Kd9Lm2Qr7Ns3Vt"),
        ("password: Zm9vYmFyYmF6+abc/def123=", "Zm9vYmFyYmF6+abc/def123="),
        ("REDIS_PASSWORD=correcthorsebattery", "correcthorsebattery"),
        ('SECRET_KEY = "django-insecure-9v2xk4qw8z"', "django-insecure-9v2xk4qw8z"),
        (
            "aws_secret_access_key = wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
            "wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY",
        ),
        ("password=aB3dE6gH9jK2", "aB3dE6gH9jK2"),
        ("api_key: hunter2!brahms", "hunter2!brahms"),
        ('db_password: "p@ssw0rd!2026"', "p@ssw0rd!2026"),
        (
            'url: "postgresql://user:s3cr3t@db-host:5432/app"',
            "postgresql://user:s3cr3t@db-host:5432/app",
        ),
        (
            'db_password: "postgresql://user:s3cr3t@db-host:5432/app"',
            "postgresql://user:s3cr3t@db-host:5432/app",
        ),
        (
            'signing_secret_url: "https://example.com/cb?sig=Zx4Kp9Lm2Qr7Ns3Vt"',
            "https://example.com/cb?sig=Zx4Kp9Lm2Qr7Ns3Vt",
        ),
        (
            'redis_secret_url: "redis://:Zx4Kp9Lm2Qr7Ns3Vt@cache-host:6379/0"',
            "Zx4Kp9Lm2Qr7Ns3Vt",
        ),
        ("password=2026-09-08T17:38:40Zbrahms", "2026-09-08T17:38:40Zbrahms"),
        (
            '{"password": "YOUR_API_KEY_HERE", "client_secret": "correcthorsebattery"}',
            "correcthorsebattery",
        ),
        ("docker run -e REDIS_PASSWORD=aB3dE6gH9jK2mN5p \\\n  -e REDIS_PORT=6379 redis", "aB3dE6gH9jK2mN5p"),
        ("DB_PASSWORD=Zx4Kp9Lm2Qr7Ns3Vt && echo done", "Zx4Kp9Lm2Qr7Ns3Vt"),
        ("password = Zx4Kp9Lm2Qr7Ns3Vt  # rotate me", "Zx4Kp9Lm2Qr7Ns3Vt"),
        ("my db password: Zx4Kp9Lm2Qr7Ns3Vt.", "Zx4Kp9Lm2Qr7Ns3Vt"),
        ("export DB_PASSWORD=Zx4Kp9Lm2Qr7Ns3Vt DB_HOST=db.internal", "Zx4Kp9Lm2Qr7Ns3Vt"),
        ("DB_PASSWORD=Zx4Kp9Lm2Qr7Ns3Vt; systemctl restart app", "Zx4Kp9Lm2Qr7Ns3Vt"),
        ("DB_PASSWORD=Zx4Kp9Lm2Qr7Ns3Vt | tee creds.txt", "Zx4Kp9Lm2Qr7Ns3Vt"),
        ("DB_PASSWORD=Zx4Kp9Lm2Qr7Ns3Vt > setup.log", "Zx4Kp9Lm2Qr7Ns3Vt"),
        ("docker run -e DB_PASSWORD=Zx4Kp9Lm2Qr7Ns3Vt --name app postgres", "Zx4Kp9Lm2Qr7Ns3Vt"),
        ("password=correcthorsebattery please", "correcthorsebattery"),
        ("DB_PASSWORD = Zx4Kp9Lm2Qr7Ns3Vt; systemctl restart app", "Zx4Kp9Lm2Qr7Ns3Vt"),
        ("DB_PASSWORD = Zx4Kp9Lm2Qr7Ns3Vt \\", "Zx4Kp9Lm2Qr7Ns3Vt"),
        ("DB_PASSWORD = Zx4Kp9Lm2Qr7Ns3Vt DB_HOST=db.internal", "Zx4Kp9Lm2Qr7Ns3Vt"),
        ("DB_PASSWORD = Zx4Kp9Lm2Qr7Ns3Vt --db-host=db.internal", "Zx4Kp9Lm2Qr7Ns3Vt"),
        ("DB_PASSWORD = Zx4Kp9Lm2Qr7Ns3Vt DEBUG=", "Zx4Kp9Lm2Qr7Ns3Vt"),
    ],
    ids=[
        "env-password",
        "env-secret",
        "json-field",
        "yaml-field",
        "bare-assignment",
        "client-secret",
        "camel-case-key",
        "camel-case-secret",
        "camel-case-password",
        "namespaced-env",
        "underscored-header",
        "base64-padding",
        "digit-free-value",
        "django-secret-key",
        "slashed-aws-secret",
        "shortest-accepted-value",
        "punctuation-bearing-password",
        "symbol-heavy-password",
        "connection-string-under-a-url-key",
        "connection-string-under-a-credential-key",
        "signed-url-under-a-credential-key",
        "password-only-url-under-a-credential-key",
        "timestamp-prefixed-password",
        "credential-after-a-rejected-placeholder",
        "docker-flag-with-a-line-continuation",
        "shell-command-after-the-value",
        "inline-comment-after-the-value",
        "sentence-ending-in-the-value",
        "second-assignment-after-the-value",
        "semicolon-after-the-value",
        "pipe-after-the-value",
        "redirect-after-the-value",
        "docker-flag-after-the-value",
        "prose-after-a-shell-assignment",
        "spaced-assignment-then-a-shell-command",
        "spaced-assignment-then-a-line-continuation",
        "spaced-assignment-then-a-second-assignment",
        "spaced-assignment-then-a-dashed-flag",
        "spaced-assignment-then-an-empty-assignment",
    ],
)
def test_scan_message_redacts_credentials_assigned_to_credential_keys(content, secret):
    guardrail = _guardrail()

    assert secret not in guardrail.redact_text(content)


def test_scan_message_redacts_only_the_first_token_of_a_shell_assignment():
    guardrail = _guardrail()
    content = "docker run -e REDIS_PASSWORD=aB3dE6gH9jK2mN5p \\\n  -e REDIS_PORT=6379 redis && echo done"

    assert (
        guardrail.redact_text(content)
        == "docker run -e REDIS_PASSWORD=[REDACTED] \\\n  -e REDIS_PORT=6379 redis && echo done"
    )


@pytest.mark.parametrize("operator", [";", "&&", "|"])
def test_scan_message_keeps_a_shell_operator_glued_to_the_value(operator):
    guardrail = _guardrail()

    assert (
        guardrail.redact_text(f"DB_PASSWORD=Zx4Kp9Lm2Qr7Ns3Vt{operator} systemctl restart app")
        == f"DB_PASSWORD=[REDACTED]{operator} systemctl restart app"
    )


def test_scan_message_closes_a_yaml_block_at_the_next_unindented_line():
    guardrail = _guardrail()
    content = "api_key: >\n  aB3dE6gH9jK2mN5p\nSteps\n  Rotate-Before-Friday please"

    assert guardrail.redact_text(content) == "api_key: >\n  [REDACTED]\nSteps\n  Rotate-Before-Friday please"


def test_scan_message_redacts_every_credential_on_one_line():
    guardrail = _guardrail()
    content = '{"db_password": "Tq8Zm2XpLv9KdNbRcYw3", "client_secret": "correcthorsebattery"}'

    assert guardrail.redact_text(content) == '{"db_password": "[REDACTED]", "client_secret": "[REDACTED]"}'


@pytest.mark.parametrize(
    "content",
    [
        "The user forgot their password and asked for a reset link",
        "Rotate the client secret every 90 days",
        "The secret: keep it quiet",
        "My password: correct horse battery staple",
        "secretary: Maria Gonzalez",
        "password_reset_email: Please click the link below to reset",
        'config = {"api_key": "YOUR_API_KEY_HERE"}',
        "api_key: <your-key-here>",
        '{"max_tokens": 4096, "model": "gpt-4o-mini"}',
        'def get_api_key():\n    return os.environ["OPENAI_API_KEY"]',
        '    valid_token = UserAPIKeyAuth(user_id="u1")',
        'password = get_password(user, "prod")',
        "monkey=aB3dE6gH9jK2mN5p",
        "idempotency_key: req_2026090712000000",
        'cache_key = "u1_user_api_key_user_id"',
        "the key: 2026-09-07T12:00:00Z",
        "api_key: os.environ/E2B_API_KEY",
        "langfuse_secret: os.environ/LANGFUSE_PROJECT1_SECRET",
        "api_key = OPENAI_API_KEY",
        "password = pwd12345678",
        "model_key: gpt-4o-mini-2024-07-18",
        "openrouter/anthropic/claude-3-5-sonnet-20240620",
        '{"content-type": "application/json"}',
        "passwordless_login: enabled-for-all-users",
        'password: "I forgot mine, can you reset it"',
        "secret_sauce: tomatoes-basil-garlic-oregano",
        "user_secret_question: what-was-your-first-pet",
        "password_reset_url: example.com/reset-password/flow",
        "private_key_path: keys/prod/server-cert.pem",
        "litellm.completion(model=model, api_key=openai_api_key)",
        "params['aws_secret_access_key'] = aws_secret_access_key",
        'api_key = "OPENAI_API_KEY"',
        "model_list:\n  - litellm_params:\n      api_key: 'PERPLEXITY_API_KEY'",
        'config = build(_provider("ve_missing", api_key_env="VE_MISSING_KEY"))',
        "api_key = get_api_key_from_env()",
        "api_key = get_secret_str(MISTRAL_OCR_API_KEY_ENV_VAR)",
        "secret_manager = MagicMock(spec=BaseSecretManager)",
        "api_key = self.resolve_server_api_key(",
        "api_key = sys.argv[1]",
        "password = credentials[environment]",
        'api_key_created_at: "2026-09-08T17:38:40Z"',
        'api_key_expires_at: "2026-09-08T17:38:40.123456+05:30"',
        'password_reset_url: "https://example.com/reset-password/flow"',
        'secret_docs_url: "https://example.com/reset-password/flow#step-2"',
        '{"api_key_created_at": "2026-09-08T17:38:40Z", "password_reset_url": "https://example.com/reset/flow"}',
        "secret_sauce: tomatoes-basil-garlic-oregano.",
        "secret_docs_url: https://example.com/docs/keys, then rotate",
        "api_key_created_at: 2026-09-08T17:38:40Z; api_key_env: OPENAI_API_KEY!",
        "api_key: $OPENAI_API_KEY",
        'api_key: "${OPENAI_API_KEY}"',
        "private_key_path: /keys/prod/server-cert.pem",
        "password_hint: your usual one followed by Ticket-LIT7049-Suffix",
        "Translate this recipe note into French:\nsecret_sauce: Worcestershire sauce",
        "api_key = Massachusetts (the state, not a key)",
        "secret_sauce:Worcestershire sauce",
        "password: correctHorseBattery != anotherValue",
    ],
    ids=[
        "prose-password",
        "prose-secret",
        "colon-prose-secret",
        "colon-prose-password",
        "secretary",
        "sentence-after-keyword",
        "uppercase-placeholder",
        "templated-placeholder",
        "max-tokens",
        "code-paste",
        "constructor-call",
        "indirect-reference",
        "word-ending-in-key",
        "idempotency-key",
        "cache-key",
        "timestamp-after-key",
        "env-reference",
        "env-reference-nested",
        "env-variable-name",
        "below-minimum-length",
        "model-name",
        "namespaced-model-name",
        "media-type",
        "hyphenated-english",
        "quoted-sentence-under-a-credential-key",
        "hyphenated-phrase",
        "hyphenated-question",
        "url-under-credential-key",
        "path-under-credential-key",
        "snake-case-argument",
        "snake-case-assignment",
        "quoted-env-variable-name",
        "quoted-env-name-in-a-config",
        "quoted-env-name-in-a-code-paste",
        "bare-call",
        "call-with-an-argument",
        "keyword-argument-call",
        "unclosed-call",
        "positional-subscript",
        "keyed-subscript",
        "timestamp-under-a-credential-key",
        "offset-timestamp-under-a-credential-key",
        "url-under-a-credential-key",
        "fragment-url-under-a-credential-key",
        "metadata-object-under-credential-keys",
        "hyphenated-english-ending-a-sentence",
        "url-followed-by-a-clause",
        "timestamp-and-env-name-with-trailing-punctuation",
        "shell-variable-reference",
        "quoted-braced-shell-variable-reference",
        "absolute-path-under-a-credential-key",
        "sentence-holding-a-later-mixed-case-token",
        "capitalized-word-starting-a-phrase",
        "capitalized-word-before-a-parenthetical",
        "yaml-scalar-without-a-space-after-the-colon",
        "comparison-operator-after-the-value",
    ],
)
def test_scan_message_keeps_benign_values(content):
    guardrail = _guardrail()

    assert guardrail.scan_message_for_secrets(content) == []
    assert guardrail.redact_text(content) == content


@pytest.mark.parametrize(
    "value,redacted",
    [("aB3dE6gH9jK2", True), ("aB3dE6gH9jK", False)],
    ids=["at-minimum-length", "below-minimum-length"],
)
def test_credential_keyword_detector_honours_its_minimum_length(value, redacted):
    guardrail = _guardrail()

    assert (value not in guardrail.redact_text(f"password={value}")) is redacted


@pytest.mark.parametrize(
    "value,redacted",
    [("aB3dE6gH9jK2", True), ("aB3dE6gH9jK", False)],
    ids=["at-default-minimum-length", "below-default-minimum-length"],
)
def test_credential_keyword_detector_defaults_its_minimum_length(value, redacted):
    guardrail = _ENTERPRISE_SecretDetection(
        guardrail_name="hide-secrets",
        event_hook="pre_call",
        default_on=True,
        detect_secrets_config={
            "plugins_used": [
                {key: setting for key, setting in plugin.items() if key != "minimum_length"}
                for plugin in _default_detect_secrets_config["plugins_used"]
            ]
        },
    )

    assert (value not in guardrail.redact_text(f"password={value}")) is redacted


def test_credential_keyword_detector_honours_keyword_exclude():
    guardrail = _ENTERPRISE_SecretDetection(
        guardrail_name="hide-secrets",
        event_hook="pre_call",
        default_on=True,
        detect_secrets_config={
            "plugins_used": [
                {**plugin, "keyword_exclude": "fixture_"} if plugin["name"] == "CredentialKeywordDetector" else plugin
                for plugin in _default_detect_secrets_config["plugins_used"]
            ]
        },
    )
    content = "fixture_password=aB3dE6gH9jK2mN5p\npassword=Kp7Nq2Wz9Bt4Xr6Vm1Ls"

    assert guardrail.redact_text(content) == "fixture_password=aB3dE6gH9jK2mN5p\npassword=[REDACTED]"


OPAQUE_ID: Final = base64.b64encode(hashlib.sha256(b"opaque-id").digest() * 2).decode().rstrip("=")
PASSWORDS: Final = tuple(
    "".join(parts) for parts in (("aB3dE6gH", "9jK2mN5p"), ("Zq8wX2vB", "7nM4kL1r"), ("Tq3yU8iO", "5pA2sD7f"))
)


@pytest.mark.parametrize(
    "detect_secrets_config,opaque_id_kept",
    [
        (None, False),
        ({"plugins_removed": [{"name": "Base64HighEntropyString"}]}, True),
        ({"plugin_removed": [{"name": "Base64HighEntropyString"}]}, False),
        ({"plugins_used": [{"name": "AWSKeyDetector"}]}, True),
        (
            {
                "plugins_used": [{"name": "AWSKeyDetector"}, {"name": "Base64HighEntropyString", "limit": 4.5}],
                "plugins_removed": [{"name": "Base64HighEntropyString"}],
            },
            True,
        ),
    ],
    ids=["defaults", "plugins-removed", "unrecognized-key-keeps-defaults", "plugins-used-replaces", "both"],
)
def test_plugins_removed_drops_detectors_from_the_plugin_list(
    detect_secrets_config: Mapping[str, object] | None, opaque_id_kept: bool
) -> None:
    guardrail: Final = _ENTERPRISE_SecretDetection(
        guardrail_name="hide-secrets",
        event_hook="pre_call",
        default_on=True,
        detect_secrets_config=detect_secrets_config,
    )

    redacted: Final = guardrail.redact_text(f'AWS_ACCESS_KEY_ID={AWS_KEY}\n{{"ref": "{OPAQUE_ID}"}}')

    assert AWS_KEY not in redacted
    assert (OPAQUE_ID in redacted) is opaque_id_kept


def test_plugins_removed_warns_on_a_name_that_matches_no_detector(monkeypatch: pytest.MonkeyPatch) -> None:
    warnings: Final[list[str]] = []

    def warning(message: str, *args: object) -> None:
        warnings.append(message % args)

    monkeypatch.setattr(secret_detection.verbose_proxy_logger, "warning", warning)

    guardrail: Final = _ENTERPRISE_SecretDetection(
        guardrail_name="hide-secrets",
        event_hook="pre_call",
        default_on=True,
        detect_secrets_config={"plugins_removed": [{"name": "Base64HighEntropyStrings"}]},
    )

    assert warnings == [
        "hide-secrets detect_secrets_config.plugins_removed names no detector in plugins_used: "
        "['Base64HighEntropyStrings']"
    ]
    assert OPAQUE_ID not in guardrail.redact_text(f'{{"ref": "{OPAQUE_ID}"}}')


@pytest.mark.parametrize("plugins_removed", [["AWSKeyDetector"], "AWSKeyDetector", None])
def test_malformed_plugins_removed_is_ignored_with_a_warning(
    monkeypatch: pytest.MonkeyPatch, plugins_removed: Sequence[str] | str | None
) -> None:
    warnings: Final[list[str]] = []

    def warning(message: str, *args: object) -> None:
        warnings.append(message % args)

    monkeypatch.setattr(secret_detection.verbose_proxy_logger, "warning", warning)

    guardrail: Final = _ENTERPRISE_SecretDetection(
        guardrail_name="hide-secrets",
        event_hook="pre_call",
        default_on=True,
        detect_secrets_config={"plugins_used": [{"name": "AWSKeyDetector"}], "plugins_removed": plugins_removed},
    )

    assert warnings == [
        "hide-secrets detect_secrets_config.plugins_removed is not a list of {name: <detector>} entries, so it is ignored"
    ]
    assert guardrail.redact_text(f"AWS_ACCESS_KEY_ID={AWS_KEY}") == "AWS_ACCESS_KEY_ID=[REDACTED]"


@pytest.mark.parametrize(
    "first_config",
    [
        {"plugins_removed": [{"name": "CredentialKeywordDetector"}]},
        {"plugins_used": [{"name": "AWSKeyDetector"}]},
    ],
    ids=["plugins-removed", "plugins-used"],
)
def test_default_guardrail_scans_after_a_guardrail_without_a_file_plugin(first_config: Mapping[str, object]) -> None:
    get_mapping_from_secret_type_to_class.cache_clear()
    first: Final = _ENTERPRISE_SecretDetection(
        guardrail_name="trimmed",
        event_hook="pre_call",
        default_on=True,
        detect_secrets_config=first_config,
    )

    assert first.redact_text(f"AWS_ACCESS_KEY_ID={AWS_KEY}") == "AWS_ACCESS_KEY_ID=[REDACTED]"
    assert _guardrail().redact_text(f"password={PASSWORDS[0]}") == "password=[REDACTED]"
    assert first.redact_text(f"password={PASSWORDS[0]}") == f"password={PASSWORDS[0]}"


@pytest.mark.parametrize(
    "removed",
    [plugin["name"] for plugin in _default_detect_secrets_config["plugins_used"] if "path" in plugin],
)
def test_removing_any_bundled_file_plugin_keeps_every_guardrail_scanning(removed: str) -> None:
    get_mapping_from_secret_type_to_class.cache_clear()
    trimmed: Final = _ENTERPRISE_SecretDetection(
        guardrail_name="trimmed",
        event_hook="pre_call",
        default_on=True,
        detect_secrets_config={"plugins_removed": [{"name": removed}]},
    )

    assert trimmed.redact_text(f"AWS_ACCESS_KEY_ID={AWS_KEY}") == "AWS_ACCESS_KEY_ID=[REDACTED]"
    assert _guardrail().redact_text(f"AWS_ACCESS_KEY_ID={AWS_KEY}") == "AWS_ACCESS_KEY_ID=[REDACTED]"


def test_guardrails_removing_different_file_plugins_share_one_plugin_lookup() -> None:
    get_mapping_from_secret_type_to_class.cache_clear()
    without_credential_keyword: Final = _ENTERPRISE_SecretDetection(
        guardrail_name="no-credential-keyword",
        event_hook="pre_call",
        default_on=True,
        detect_secrets_config={"plugins_removed": [{"name": "CredentialKeywordDetector"}]},
    )
    without_adafruit: Final = _ENTERPRISE_SecretDetection(
        guardrail_name="no-adafruit",
        event_hook="pre_call",
        default_on=True,
        detect_secrets_config={"plugins_removed": [{"name": "AdafruitKeyDetector"}]},
    )
    lookup: Final = get_mapping_from_secret_type_to_class()

    for password in PASSWORDS:
        assert without_credential_keyword.redact_text(f"password={password}") == f"password={password}"
        assert without_adafruit.redact_text(f"password={password}") == "password=[REDACTED]"

    assert get_mapping_from_secret_type_to_class() is lookup


@pytest.mark.parametrize(
    "base_import,text,redacted",
    [
        (
            "from detect_secrets.plugins.aws import AWSKeyDetector as Base",
            f"AWS_ACCESS_KEY_ID={AWS_KEY}",
            "AWS_ACCESS_KEY_ID=[REDACTED]",
        ),
        (
            "from litellm_enterprise.enterprise_callbacks.secrets_plugins.credential_keyword"
            " import CredentialKeywordDetector as Base",
            f"password={PASSWORDS[0]}",
            "password=[REDACTED]",
        ),
    ],
    ids=["builtin-detection-type", "bundled-file-detection-type"],
)
def test_guardrails_whose_plugins_share_a_detection_type_keep_scanning(
    tmp_path: Path, base_import: str, text: str, redacted: str
) -> None:
    get_mapping_from_secret_type_to_class.cache_clear()
    plugin_file: Final = tmp_path / "custom_plugin.py"
    plugin_file.write_text(f"{base_import}\n\n\nclass CustomDetector(Base):\n    pass\n")
    trimmed: Final = _ENTERPRISE_SecretDetection(
        guardrail_name="trimmed",
        event_hook="pre_call",
        default_on=True,
        detect_secrets_config={"plugins_used": [{"name": "AWSKeyDetector"}]},
    )
    custom: Final = _ENTERPRISE_SecretDetection(
        guardrail_name="custom",
        event_hook="pre_call",
        default_on=True,
        detect_secrets_config={"plugins_used": [{"name": "CustomDetector", "path": f"file://{plugin_file}"}]},
    )

    assert trimmed.redact_text(f"AWS_ACCESS_KEY_ID={AWS_KEY}") == "AWS_ACCESS_KEY_ID=[REDACTED]"
    for _ in range(2):
        assert custom.redact_text(text) == redacted
        assert _guardrail().redact_text(text) == redacted


def test_alternating_guardrails_whose_plugins_share_a_detection_type_reload_no_plugin_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    get_mapping_from_secret_type_to_class.cache_clear()
    plugin_file: Final = tmp_path / "custom_plugin.py"
    plugin_file.write_text(
        "from detect_secrets.plugins.aws import AWSKeyDetector as Base\n\n\nclass CustomDetector(Base):\n    pass\n"
    )
    custom: Final = _ENTERPRISE_SecretDetection(
        guardrail_name="custom",
        event_hook="pre_call",
        default_on=True,
        detect_secrets_config={"plugins_used": [{"name": "CustomDetector", "path": f"file://{plugin_file}"}]},
    )
    default: Final = _guardrail()
    text: Final = f"AWS_ACCESS_KEY_ID={AWS_KEY}"
    for guardrail in (default, custom, default):
        assert guardrail.redact_text(text) == "AWS_ACCESS_KEY_ID=[REDACTED]"
    imported: Final[list[str]] = []
    import_file_as_module: Final = detect_secrets_plugin_util.import_file_as_module

    def counting_import(filename: str, name: str | None = None) -> ModuleType:
        imported.append(filename)
        return import_file_as_module(filename, name)

    monkeypatch.setattr(detect_secrets_plugin_util, "import_file_as_module", counting_import)

    for guardrail in (custom, default, custom, default):
        assert guardrail.redact_text(text) == "AWS_ACCESS_KEY_ID=[REDACTED]"

    assert imported == []


def test_guardrails_listing_the_same_plugin_files_in_another_order_get_their_own_plugin_classes(
    tmp_path: Path,
) -> None:
    get_mapping_from_secret_type_to_class.cache_clear()
    custom_aws: Final = tmp_path / "custom_aws.py"
    custom_aws.write_text(
        "from detect_secrets.plugins.aws import AWSKeyDetector\n\n\nclass CustomAWSDetector(AWSKeyDetector):\n    pass\n"
    )
    reexports_aws: Final = tmp_path / "reexports_aws.py"
    reexports_aws.write_text(
        "from detect_secrets.plugins import slack\n"
        "from detect_secrets.plugins.aws import AWSKeyDetector\n\n\n"
        "class CustomSlackDetector(slack.SlackDetector):\n    pass\n"
    )
    plugins: Final = {
        "CustomAWSDetector": {"name": "CustomAWSDetector", "path": f"file://{custom_aws}"},
        "CustomSlackDetector": {"name": "CustomSlackDetector", "path": f"file://{reexports_aws}"},
    }
    aws_shadowed_by_reexport: Final = _ENTERPRISE_SecretDetection(
        guardrail_name="aws-shadowed",
        event_hook="pre_call",
        default_on=True,
        detect_secrets_config={"plugins_used": [plugins["CustomAWSDetector"], plugins["CustomSlackDetector"]]},
    )
    aws_last: Final = _ENTERPRISE_SecretDetection(
        guardrail_name="aws-last",
        event_hook="pre_call",
        default_on=True,
        detect_secrets_config={"plugins_used": [plugins["CustomSlackDetector"], plugins["CustomAWSDetector"]]},
    )

    with pytest.raises(TypeError):
        aws_shadowed_by_reexport.redact_text(f"AWS_ACCESS_KEY_ID={AWS_KEY}")
    assert aws_last.redact_text(f"AWS_ACCESS_KEY_ID={AWS_KEY}") == "AWS_ACCESS_KEY_ID=[REDACTED]"


SLACK_TOKEN: Final = "-".join(("xoxp", "1234", "5678", "abcdef"))


def _custom_plugin_guardrail(
    name: str, plugin_file: Path, base: str, secret_type: str | None = None
) -> _ENTERPRISE_SecretDetection:
    body: Final = f'    secret_type = "{secret_type}"' if secret_type else "    pass"
    plugin_file.write_text(f"from detect_secrets.plugins import aws, slack\n\n\nclass {name}({base}):\n{body}\n")
    return _ENTERPRISE_SecretDetection(
        guardrail_name=plugin_file.stem,
        event_hook="pre_call",
        default_on=True,
        detect_secrets_config={"plugins_used": [{"name": name, "path": f"file://{plugin_file}"}]},
    )


@pytest.mark.parametrize("plugins_removed", [None, [{"name": "AWSKeyDetector"}]])
def test_guardrail_naming_a_bundled_file_detector_without_its_path_scans_with_it_in_any_order(
    plugins_removed: Sequence[Mapping[str, str]] | None,
) -> None:
    get_mapping_from_secret_type_to_class.cache_clear()
    token: Final = "_".join(("ghp", "a1" * 18))
    config: Final = {"plugins_used": [{"name": "AWSKeyDetector"}, {"name": "GitHubTokenCustomDetector"}]}
    named: Final = _ENTERPRISE_SecretDetection(
        guardrail_name="named",
        event_hook="pre_call",
        default_on=True,
        detect_secrets_config={**config, "plugins_removed": plugins_removed} if plugins_removed else config,
    )
    text: Final = f"token {token} here"

    assert token not in named.redact_text(text)
    assert token not in _guardrail().redact_text(text)
    assert token not in named.redact_text(text)


def _own_plugin_file(tmp_path: Path, name: str, secret_type: str) -> str:
    plugin_file: Final = tmp_path / "own_plugins.py"
    plugin_file.write_text(
        "import re\n\nfrom detect_secrets.plugins.base import RegexBasedDetector\n\n\n"
        "class OwnDetector(RegexBasedDetector):\n"
        "    secret_type = 'Own'\n"
        "    denylist = [re.compile(r'own_[0-9]{8}')]\n\n\n"
        f"class {name}(RegexBasedDetector):\n"
        f"    secret_type = '{secret_type}'\n"
        "    denylist = [re.compile(r'oaix_[0-9]{8}')]\n"
    )
    return f"file://{plugin_file}"


@pytest.mark.parametrize("layout", ["own_file_last", "own_file_first", "same_name_with_own_file"])
@pytest.mark.parametrize(
    ("bundled_name", "secret_type"),
    [("GitHubTokenCustomDetector", "Own GitHub"), ("CredentialKeywordDetector", "Credential Keyword")],
)
def test_guardrail_naming_a_bundled_detector_its_own_plugin_file_also_defines_scans_with_its_own(
    tmp_path: Path, layout: str, bundled_name: str, secret_type: str
) -> None:
    get_mapping_from_secret_type_to_class.cache_clear()
    path: Final = _own_plugin_file(tmp_path, bundled_name, secret_type)
    own_entry: Final = {"name": bundled_name if layout == "same_name_with_own_file" else "OwnDetector", "path": path}
    plugins_used: Final = (
        [own_entry, {"name": bundled_name}] if layout == "own_file_first" else [{"name": bundled_name}, own_entry]
    )
    guardrail: Final = _ENTERPRISE_SecretDetection(
        guardrail_name="own",
        event_hook="pre_call",
        default_on=True,
        detect_secrets_config={"plugins_used": plugins_used},
    )

    assert guardrail.redact_text("key oaix_12345678 here") == "key [REDACTED] here"


def test_guardrail_whose_last_entry_for_a_bundled_name_has_no_path_scans_with_the_bundled_detector(
    tmp_path: Path,
) -> None:
    get_mapping_from_secret_type_to_class.cache_clear()
    token: Final = "_".join(("ghp", "a1" * 18))
    path: Final = _own_plugin_file(tmp_path, "GitHubTokenCustomDetector", "Own GitHub")
    guardrail: Final = _ENTERPRISE_SecretDetection(
        guardrail_name="last-entry",
        event_hook="pre_call",
        default_on=True,
        detect_secrets_config={
            "plugins_used": [{"name": "GitHubTokenCustomDetector", "path": path}, {"name": "GitHubTokenCustomDetector"}]
        },
    )

    assert token not in guardrail.redact_text(f"token {token} here")


def test_guardrail_removing_its_own_plugin_file_scans_with_the_bundled_detectors_it_names(tmp_path: Path) -> None:
    get_mapping_from_secret_type_to_class.cache_clear()
    token: Final = "_".join(("ghp", "a1" * 18))
    path: Final = _own_plugin_file(tmp_path, "GitHubTokenCustomDetector", "Own GitHub")
    guardrail: Final = _ENTERPRISE_SecretDetection(
        guardrail_name="removed-own-file",
        event_hook="pre_call",
        default_on=True,
        detect_secrets_config={
            "plugins_used": [{"name": "OwnDetector", "path": path}, {"name": "GitHubTokenCustomDetector"}],
            "plugins_removed": [{"name": "OwnDetector"}],
        },
    )

    assert token not in guardrail.redact_text(f"token {token} here")


def test_guardrail_giving_a_bundled_plugin_file_by_another_spelling_still_gets_bundled_paths() -> None:
    get_mapping_from_secret_type_to_class.cache_clear()
    token: Final = "_".join(("ghp", "a1" * 18))
    openai_path: Final = secret_detection._BUNDLED_PLUGIN_PATHS["OpenAIApiKeyDetector"]
    guardrail: Final = _ENTERPRISE_SecretDetection(
        guardrail_name="other-spelling",
        event_hook="pre_call",
        default_on=True,
        detect_secrets_config={
            "plugins_used": [
                {
                    "name": "OpenAIApiKeyDetector",
                    "path": openai_path.replace("/secrets_plugins/", "/secrets_plugins/./"),
                },
                {"name": "GitHubTokenCustomDetector"},
            ]
        },
    )

    assert token not in guardrail.redact_text(f"token {token} here")


def test_guardrail_with_its_own_plugin_file_still_gets_bundled_paths_for_the_names_it_does_not_define(
    tmp_path: Path,
) -> None:
    get_mapping_from_secret_type_to_class.cache_clear()
    token: Final = "_".join(("ghp", "a1" * 18))
    path: Final = _own_plugin_file(tmp_path, "OpenAIApiKeyDetector", "Own OpenAI")
    guardrail: Final = _ENTERPRISE_SecretDetection(
        guardrail_name="own-file-and-bundled-name",
        event_hook="pre_call",
        default_on=True,
        detect_secrets_config={
            "plugins_used": [{"name": "GitHubTokenCustomDetector"}, {"name": "OpenAIApiKeyDetector", "path": path}]
        },
    )

    assert guardrail.redact_text(f"{token} oaix_12345678") == "[REDACTED] [REDACTED]"


@pytest.mark.parametrize("path_kind", ["missing_file", "file_without_that_class"])
def test_guardrail_whose_plugin_file_does_not_load_the_bundled_name_it_gives_scans_with_the_bundled_detector(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, path_kind: str
) -> None:
    get_mapping_from_secret_type_to_class.cache_clear()
    warnings: Final[list[str]] = []

    def warning(message: str, *args: object) -> None:
        warnings.append(message % args)

    monkeypatch.setattr(secret_detection.verbose_proxy_logger, "warning", warning)
    token: Final = "_".join(("ghp", "a1" * 18))
    path: Final = (
        f"file://{tmp_path / 'gone.py'}"
        if path_kind == "missing_file"
        else _own_plugin_file(tmp_path, "OpenAIApiKeyDetector", "Own OpenAI")
    )
    guardrail: Final = _ENTERPRISE_SecretDetection(
        guardrail_name="bundled-name-own-path",
        event_hook="pre_call",
        default_on=True,
        detect_secrets_config={"plugins_used": [{"name": "GitHubTokenCustomDetector", "path": path}]},
    )

    assert warnings == [
        f"hide-secrets plugin GitHubTokenCustomDetector: {path} does not load a class of that name, so the bundled detector is used"
    ]
    assert guardrail.redact_text(token) == "[REDACTED]"


def test_guardrail_whose_mislabeled_plugin_file_defines_another_named_detector_keeps_loading_it(
    tmp_path: Path,
) -> None:
    get_mapping_from_secret_type_to_class.cache_clear()
    token: Final = "_".join(("ghp", "a1" * 18))
    path: Final = _own_plugin_file(tmp_path, "OpenAIApiKeyDetector", "Own OpenAI")
    guardrail: Final = _ENTERPRISE_SecretDetection(
        guardrail_name="mislabeled-own-file",
        event_hook="pre_call",
        default_on=True,
        detect_secrets_config={
            "plugins_used": [{"name": "GitHubTokenCustomDetector", "path": path}, {"name": "OpenAIApiKeyDetector"}]
        },
    )

    assert guardrail.redact_text(f"{token} oaix_12345678") == "[REDACTED] [REDACTED]"


def test_guardrail_entry_giving_the_bundled_path_keeps_the_bundled_detector_its_own_file_also_defines(
    tmp_path: Path,
) -> None:
    get_mapping_from_secret_type_to_class.cache_clear()
    guardrail: Final = _ENTERPRISE_SecretDetection(
        guardrail_name="bundled-path-and-own-copy",
        event_hook="pre_call",
        default_on=True,
        detect_secrets_config={
            "plugins_used": [
                {
                    "name": "OpenAIApiKeyDetector",
                    "path": secret_detection._BUNDLED_PLUGIN_PATHS["OpenAIApiKeyDetector"],
                },
                {"name": "OwnDetector", "path": _own_plugin_file(tmp_path, "OpenAIApiKeyDetector", "Own OpenAI")},
            ]
        },
    )

    assert guardrail.redact_text(f"api_key: {OPENAI_KEY}") == "api_key: [REDACTED]"


def test_guardrail_keeps_its_own_plugin_file_that_defines_the_named_class_inside_a_block(tmp_path: Path) -> None:
    get_mapping_from_secret_type_to_class.cache_clear()
    plugin_file: Final = tmp_path / "guarded_plugins.py"
    plugin_file.write_text(
        "import re\n\nfrom detect_secrets.plugins.base import RegexBasedDetector\n\n"
        "if True:\n\n"
        "    class GitHubTokenCustomDetector(RegexBasedDetector):\n"
        "        secret_type = 'Own GitHub'\n"
        "        denylist = [re.compile(r'oaix_[0-9]{8}')]\n"
    )
    guardrail: Final = _ENTERPRISE_SecretDetection(
        guardrail_name="own-class-in-a-block",
        event_hook="pre_call",
        default_on=True,
        detect_secrets_config={
            "plugins_used": [{"name": "GitHubTokenCustomDetector", "path": f"file://{plugin_file}"}]
        },
    )

    assert guardrail.redact_text("oaix_12345678") == "[REDACTED]"


def test_guardrail_naming_a_class_its_plugin_file_imports_under_another_name_scans_with_the_bundled_detector(
    tmp_path: Path,
) -> None:
    get_mapping_from_secret_type_to_class.cache_clear()
    plugin_file: Final = tmp_path / "aliased_plugins.py"
    plugin_file.write_text("from detect_secrets.plugins.aws import AWSKeyDetector as OpenAIApiKeyDetector\n")
    guardrail: Final = _ENTERPRISE_SecretDetection(
        guardrail_name="aliased-own-file",
        event_hook="pre_call",
        default_on=True,
        detect_secrets_config={"plugins_used": [{"name": "OpenAIApiKeyDetector", "path": f"file://{plugin_file}"}]},
    )

    assert guardrail.redact_text(f"api_key: {OPENAI_KEY}") == "api_key: [REDACTED]"


def test_guardrail_whose_plugin_file_defines_the_bundled_name_in_a_function_scans_with_the_bundled_detector(
    tmp_path: Path,
) -> None:
    get_mapping_from_secret_type_to_class.cache_clear()
    plugin_file: Final = tmp_path / "nested_plugins.py"
    plugin_file.write_text(
        "import re\n\nfrom detect_secrets.plugins.base import RegexBasedDetector\n\n\n"
        "def make_detector():\n"
        "    class OpenAIApiKeyDetector(RegexBasedDetector):\n"
        "        secret_type = 'Nested'\n"
        "        denylist = [re.compile(r'nst_[0-9]{8}')]\n"
    )
    guardrail: Final = _ENTERPRISE_SecretDetection(
        guardrail_name="nested-own-file",
        event_hook="pre_call",
        default_on=True,
        detect_secrets_config={"plugins_used": [{"name": "OpenAIApiKeyDetector", "path": f"file://{plugin_file}"}]},
    )

    assert guardrail.redact_text(f"api_key: {OPENAI_KEY}") == "api_key: [REDACTED]"


def test_guardrail_whose_plugin_file_nests_expressions_past_the_recursion_limit_keeps_its_own_class(
    tmp_path: Path,
) -> None:
    get_mapping_from_secret_type_to_class.cache_clear()
    plugin_file: Final = tmp_path / "deep_plugins.py"
    plugin_file.write_text(
        "import re\n\nfrom detect_secrets.plugins.base import RegexBasedDetector\n\n"
        f"TOTAL = {' + '.join(['1'] * 3000)}\n\n\n"
        "class GitHubTokenCustomDetector(RegexBasedDetector):\n"
        "    secret_type = 'Own GitHub'\n"
        "    denylist = [re.compile(r'oaix_[0-9]{8}')]\n"
    )
    guardrail: Final = _ENTERPRISE_SecretDetection(
        guardrail_name="deep-own-file",
        event_hook="pre_call",
        default_on=True,
        detect_secrets_config={
            "plugins_used": [{"name": "GitHubTokenCustomDetector", "path": f"file://{plugin_file}"}]
        },
    )

    assert guardrail.redact_text("oaix_12345678") == "[REDACTED]"


def test_guardrail_keeps_its_own_plugin_file_whose_detector_class_is_built_by_a_function(tmp_path: Path) -> None:
    get_mapping_from_secret_type_to_class.cache_clear()
    plugin_file: Final = tmp_path / "factory_plugins.py"
    plugin_file.write_text(
        "import re\n\nfrom detect_secrets.plugins.base import RegexBasedDetector\n\n\n"
        "def make_detector():\n"
        "    class GitHubTokenCustomDetector(RegexBasedDetector):\n"
        "        secret_type = 'Own GitHub'\n"
        "        denylist = [re.compile(r'oaix_[0-9]{8}')]\n\n"
        "    return GitHubTokenCustomDetector\n\n\n"
        "GitHubTokenCustomDetector = make_detector()\n"
    )
    guardrail: Final = _ENTERPRISE_SecretDetection(
        guardrail_name="factory-own-file",
        event_hook="pre_call",
        default_on=True,
        detect_secrets_config={
            "plugins_used": [{"name": "GitHubTokenCustomDetector", "path": f"file://{plugin_file}"}]
        },
    )

    assert guardrail.redact_text("oaix_12345678") == "[REDACTED]"


@pytest.mark.parametrize(
    ("name", "raise_statement", "error"),
    [
        (
            "GitHubTokenCustomDetector",
            "raise RuntimeError('plugin settings are not set')\n",
            "plugin settings are not set",
        ),
        ("AWSKeyDetector", "next(iter(()))\n", "StopIteration"),
    ],
    ids=["runtime_error", "stop_iteration_under_a_builtin_name"],
)
def test_guardrail_whose_plugin_file_for_a_bundled_name_raises_on_import_fails_its_scan(
    tmp_path: Path, name: str, raise_statement: str, error: str
) -> None:
    get_mapping_from_secret_type_to_class.cache_clear()
    plugin_file: Final = tmp_path / "raising_plugins.py"
    plugin_file.write_text(
        "import re\n\nfrom detect_secrets.plugins.base import RegexBasedDetector\n\n\n"
        f"class {name}(RegexBasedDetector):\n"
        "    secret_type = 'Own'\n"
        "    denylist = [re.compile(r'oaix_[0-9]{8}')]\n\n\n" + raise_statement
    )
    guardrail: Final = _ENTERPRISE_SecretDetection(
        guardrail_name="raising-own-file",
        event_hook="pre_call",
        default_on=True,
        detect_secrets_config={"plugins_used": [{"name": name, "path": f"file://{plugin_file}"}]},
    )

    with pytest.raises(RuntimeError, match=error):
        guardrail.redact_text("oaix_12345678")


@pytest.mark.parametrize(
    "exit_statement",
    [
        "import sys\n\nsys.exit('plugin settings are not set')\n",
        "raise KeyboardInterrupt\n",
        "class PluginAbort(BaseException):\n    pass\n\n\nraise PluginAbort('plugin settings are not set')\n",
    ],
    ids=["sys_exit", "keyboard_interrupt", "base_exception"],
)
def test_guardrail_whose_plugin_file_exits_on_import_builds_and_fails_its_scan(
    tmp_path: Path, exit_statement: str
) -> None:
    get_mapping_from_secret_type_to_class.cache_clear()
    plugin_file: Final = tmp_path / "exiting_plugins.py"
    plugin_file.write_text(exit_statement)
    guardrail: Final = _ENTERPRISE_SecretDetection(
        guardrail_name="exiting-own-file",
        event_hook="pre_call",
        default_on=True,
        detect_secrets_config={
            "plugins_used": [{"name": "GitHubTokenCustomDetector", "path": f"file://{plugin_file}"}]
        },
    )

    with pytest.raises(ImportError, match="exited on import"):
        guardrail.redact_text("nothing sensitive here")


def test_guardrail_whose_plugin_file_lists_a_class_it_cannot_load_builds_and_fails_its_scan(tmp_path: Path) -> None:
    get_mapping_from_secret_type_to_class.cache_clear()
    plugin_file: Final = tmp_path / "lazy_plugins.py"
    plugin_file.write_text(
        "import re\n\nfrom detect_secrets.plugins.base import RegexBasedDetector\n\n\n"
        "class OwnDetector(RegexBasedDetector):\n"
        "    secret_type = 'Own'\n"
        "    denylist = [re.compile(r'own_[0-9]{8}')]\n\n\n"
        "def __dir__():\n    return ['OwnDetector', 'LazyDetector']\n\n\n"
        "def __getattr__(name):\n"
        "    if name == 'LazyDetector':\n"
        "        from hide_secrets_missing_vendor_package import LazyDetector\n\n"
        "        return LazyDetector\n"
        "    raise AttributeError(name)\n"
    )
    guardrail: Final = _ENTERPRISE_SecretDetection(
        guardrail_name="lazy-own-file",
        event_hook="pre_call",
        default_on=True,
        detect_secrets_config={"plugins_used": [{"name": "OwnDetector", "path": f"file://{plugin_file}"}]},
    )

    with pytest.raises(ModuleNotFoundError, match="hide_secrets_missing_vendor_package"):
        guardrail.redact_text("own_12345678")


@pytest.mark.parametrize(
    "exit_statement",
    [
        "        import sys\n\n        sys.exit('plugin settings are not set')\n",
        "        raise KeyboardInterrupt\n",
        "        class PluginAbort(BaseException):\n            pass\n\n        raise PluginAbort('plugin settings are not set')\n",
    ],
    ids=["sys_exit", "keyboard_interrupt", "base_exception"],
)
def test_guardrail_whose_plugin_file_exits_while_its_classes_are_listed_builds_and_fails_its_scan(
    tmp_path: Path, exit_statement: str
) -> None:
    get_mapping_from_secret_type_to_class.cache_clear()
    plugin_file: Final = tmp_path / "exiting_lazy_plugins.py"
    plugin_file.write_text(
        "import re\n\nfrom detect_secrets.plugins.base import RegexBasedDetector\n\n\n"
        "class OwnDetector(RegexBasedDetector):\n"
        "    secret_type = 'Own'\n"
        "    denylist = [re.compile(r'own_[0-9]{8}')]\n\n\n"
        "def __dir__():\n    return ['OwnDetector', 'LazyDetector']\n\n\n"
        "def __getattr__(name):\n"
        "    if name == 'LazyDetector':\n" + exit_statement + "    raise AttributeError(name)\n"
    )
    guardrail: Final = _ENTERPRISE_SecretDetection(
        guardrail_name="exiting-lazy-own-file",
        event_hook="pre_call",
        default_on=True,
        detect_secrets_config={"plugins_used": [{"name": "OwnDetector", "path": f"file://{plugin_file}"}]},
    )

    with pytest.raises(ImportError, match="exited while its classes were listed"):
        guardrail.redact_text("own_12345678")


def test_guardrail_whose_plugin_path_holds_a_nul_character_builds_and_fails_its_scan(tmp_path: Path) -> None:
    get_mapping_from_secret_type_to_class.cache_clear()
    guardrail: Final = _ENTERPRISE_SecretDetection(
        guardrail_name="nul-plugin-path",
        event_hook="pre_call",
        default_on=True,
        detect_secrets_config={
            "plugins_used": [{"name": "GitHubTokenCustomDetector", "path": f"file://{tmp_path}/plugins\x00.py"}]
        },
    )

    with pytest.raises(ValueError, match="null"):
        guardrail.redact_text("nothing sensitive here")


@pytest.mark.parametrize("with_own_plugin_file", [False, True], ids=["defaults", "own_plugin_file"])
def test_guardrail_builds_without_detect_secrets_installed_and_fails_its_scan(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, with_own_plugin_file: bool
) -> None:
    detect_secrets_config: Final = (
        {"plugins_used": [{"name": "OwnDetector", "path": _own_plugin_file(tmp_path, "MyDetector", "Mine")}]}
        if with_own_plugin_file
        else None
    )
    for module in ["detect_secrets", *(name for name in sys.modules if name.startswith("detect_secrets."))]:
        monkeypatch.setitem(sys.modules, module, None)
    guardrail: Final = _ENTERPRISE_SecretDetection(
        guardrail_name="without-detect-secrets",
        event_hook="pre_call",
        default_on=True,
        detect_secrets_config=detect_secrets_config,
    )

    with pytest.raises(ModuleNotFoundError, match="detect_secrets"):
        guardrail.redact_text("own_12345678")


def _linked_plugin_file(tmp_path: Path, layout: str) -> Path:
    plugin: Final = (
        "import re\nfrom pathlib import Path\n\nfrom detect_secrets.plugins.base import RegexBasedDetector\n\n\n"
        "class LinkedDetector(RegexBasedDetector):\n"
        "    secret_type = 'Linked'\n"
        "    denylist = [re.compile((Path(__file__).parent / 'pattern.txt').read_text().strip())]\n"
    )
    store: Final = tmp_path / "store"
    store.mkdir()
    plugins: Final = tmp_path / "plugins"
    plugins.mkdir()
    (plugins / "pattern.txt").write_text("lnk_[0-9]{8}")
    target: Final = store / ("linked_plugins.py" if layout == "data_beside_the_link" else "sha256-0123abcd")
    target.write_text(plugin)
    (store / "pattern.txt").write_text("unused_[0-9]{8}")
    link: Final = plugins / "linked_plugins.py"
    link.symlink_to(target)
    return link


@pytest.mark.parametrize("layout", ["data_beside_the_link", "target_without_py_suffix"])
def test_guardrail_imports_a_linked_plugin_file_from_the_path_it_gives(tmp_path: Path, layout: str) -> None:
    get_mapping_from_secret_type_to_class.cache_clear()
    guardrail: Final = _ENTERPRISE_SecretDetection(
        guardrail_name="linked-own-file",
        event_hook="pre_call",
        default_on=True,
        detect_secrets_config={
            "plugins_used": [{"name": "LinkedDetector", "path": f"file://{_linked_plugin_file(tmp_path, layout)}"}]
        },
    )

    assert guardrail.redact_text("lnk_12345678") == "[REDACTED]"


def test_guardrail_scans_as_in_a_fresh_worker_after_one_listing_its_plugin_files_in_reverse_order(
    tmp_path: Path,
) -> None:
    get_mapping_from_secret_type_to_class.cache_clear()
    plugin_file: Final = tmp_path / "own_openai_plugins.py"
    plugin_file.write_text(
        "import re\n\nfrom detect_secrets.plugins.base import RegexBasedDetector\n\n\n"
        "class OpenAIApiKeyDetector(RegexBasedDetector):\n"
        "    secret_type = 'Own OpenAI'\n"
        "    denylist = [re.compile(r'owntok_[0-9]{6}')]\n\n\n"
        "class MyDetector(RegexBasedDetector):\n"
        "    secret_type = 'Mine'\n"
        "    denylist = [re.compile(r'mine_[0-9]{6}')]\n"
    )
    bundled: Final = {
        "name": "OpenAIApiKeyDetector",
        "path": secret_detection._BUNDLED_PLUGIN_PATHS["OpenAIApiKeyDetector"],
    }
    own: Final = {"name": "MyDetector", "path": f"file://{plugin_file}"}
    forward: Final = _ENTERPRISE_SecretDetection(
        guardrail_name="bundled-then-own",
        event_hook="pre_call",
        default_on=True,
        detect_secrets_config={"plugins_used": [bundled, own]},
    )
    reverse: Final = _ENTERPRISE_SecretDetection(
        guardrail_name="own-then-bundled",
        event_hook="pre_call",
        default_on=True,
        detect_secrets_config={"plugins_used": [own, bundled]},
    )

    assert OPENAI_KEY not in forward.redact_text(OPENAI_KEY)
    assert reverse.redact_text("owntok_123456") == "[REDACTED]"
    assert OPENAI_KEY not in forward.redact_text(OPENAI_KEY)


def test_guardrail_imports_its_own_plugin_file_once(tmp_path: Path) -> None:
    get_mapping_from_secret_type_to_class.cache_clear()
    imports: Final = tmp_path / "imports.log"
    plugin_file: Final = tmp_path / "counted_plugins.py"
    plugin_file.write_text(
        "import re\nfrom pathlib import Path\n\nfrom detect_secrets.plugins.base import RegexBasedDetector\n\n"
        f"with Path({str(imports)!r}).open('a') as log:\n    log.write('imported\\n')\n\n\n"
        "class CountedDetector(RegexBasedDetector):\n"
        "    secret_type = 'Counted'\n"
        "    denylist = [re.compile(r'cnt_[0-9]{8}')]\n"
    )
    guardrail: Final = _ENTERPRISE_SecretDetection(
        guardrail_name="counted-own-file",
        event_hook="pre_call",
        default_on=True,
        detect_secrets_config={"plugins_used": [{"name": "CountedDetector", "path": f"file://{plugin_file}"}]},
    )
    github_first: Final = _ENTERPRISE_SecretDetection(
        guardrail_name="github-then-counted-own-file",
        event_hook="pre_call",
        default_on=True,
        detect_secrets_config={
            "plugins_used": [
                {"name": "GitHubTokenCustomDetector"},
                {"name": "CountedDetector", "path": f"file://{tmp_path}/./{plugin_file.name}"},
            ]
        },
    )

    assert guardrail.redact_text("cnt_12345678") == "[REDACTED]"
    assert github_first.redact_text("cnt_87654321") == "[REDACTED]"
    assert guardrail.redact_text("cnt_11223344") == "[REDACTED]"
    assert imports.read_text().splitlines() == ["imported"]


def test_guardrail_whose_plugins_used_is_not_plugin_entries_loads_and_fails_every_scan() -> None:
    guardrail: Final = _ENTERPRISE_SecretDetection(
        guardrail_name="plain-names",
        event_hook="pre_call",
        default_on=True,
        detect_secrets_config={"plugins_used": ["AWSKeyDetector"], "plugins_removed": [{"name": "AWSKeyDetector"}]},
    )

    with pytest.raises(TypeError, match="not a mapping"):
        guardrail.redact_text(f"AWS_ACCESS_KEY_ID={AWS_KEY}")


def test_default_guardrail_keeps_its_slack_detector_after_a_custom_slack_plugin_scans(tmp_path: Path) -> None:
    get_mapping_from_secret_type_to_class.cache_clear()
    custom: Final = _custom_plugin_guardrail("CustomSlackDetector", tmp_path / "custom_slack.py", "slack.SlackDetector")
    text: Final = f"see {SLACK_TOKEN} here"

    assert SLACK_TOKEN not in _guardrail().redact_text(text)
    assert SLACK_TOKEN not in custom.redact_text(text)
    assert SLACK_TOKEN not in _guardrail().redact_text(text)


def test_guardrails_whose_plugin_files_define_the_same_class_name_each_scan_with_their_own(tmp_path: Path) -> None:
    get_mapping_from_secret_type_to_class.cache_clear()
    aws_team: Final = _custom_plugin_guardrail(
        "CustomDetector", tmp_path / "aws_team.py", "aws.AWSKeyDetector", secret_type="AWS team key"
    )
    slack_team: Final = _custom_plugin_guardrail(
        "CustomDetector", tmp_path / "slack_team.py", "slack.SlackDetector", secret_type="Slack team token"
    )
    aws_text: Final = f"AWS_ACCESS_KEY_ID={AWS_KEY}"
    slack_text: Final = f"see {SLACK_TOKEN} here"

    for _ in range(2):
        assert SLACK_TOKEN not in slack_team.redact_text(slack_text)
        assert aws_team.redact_text(aws_text) == "AWS_ACCESS_KEY_ID=[REDACTED]"


@pytest.mark.parametrize("minimum_length", ["12", 0, -1, 1.5], ids=["string", "zero", "negative", "float"])
def test_credential_keyword_detector_rejects_an_unusable_minimum_length(minimum_length):
    guardrail = _ENTERPRISE_SecretDetection(
        guardrail_name="hide-secrets",
        event_hook="pre_call",
        default_on=True,
        detect_secrets_config={
            "plugins_used": [
                {**plugin, "minimum_length": minimum_length}
                if plugin["name"] == "CredentialKeywordDetector"
                else plugin
                for plugin in _default_detect_secrets_config["plugins_used"]
            ]
        },
    )

    with pytest.raises(ValueError, match="minimum_length"):
        guardrail.scan_message_for_secrets("password=aB3dE6gH9jK2mN5p")


@pytest.mark.parametrize(
    "content",
    [
        "[db\npassword = Zx4Kp9Lm2Qr7Ns3Vt\n",
        "[\npassword = Zx4Kp9Lm2Qr7Ns3Vt\n",
        "[note] have a look\npassword = Zx4Kp9Lm2Qr7Ns3Vt\n",
        "]\npassword = Zx4Kp9Lm2Qr7Ns3Vt\n",
        "[]\npassword = Zx4Kp9Lm2Qr7Ns3Vt\n",
    ],
    ids=["unclosed", "bare-bracket", "bracketed-prose", "stray-close", "empty-header"],
)
def test_scan_message_reads_a_config_with_a_broken_section_header(content):
    guardrail = _guardrail()

    assert "Zx4Kp9Lm2Qr7Ns3Vt" not in guardrail.redact_text(content)


@pytest.mark.parametrize(
    "content",
    [
        "=orphan\npassword = Zx4Kp9Lm2Qr7Ns3Vt\n",
        "  indented before any key\npassword = Zx4Kp9Lm2Qr7Ns3Vt\n",
        "greeting = %(name)s\npassword = Zx4Kp9Lm2Qr7Ns3Vt\n",
        "token = a\x00b\npassword = Zx4Kp9Lm2Qr7Ns3Vt\n",
    ],
    ids=["empty-key", "leading-continuation", "interpolation", "nul-byte"],
)
def test_scan_message_reads_lines_that_a_stock_ini_parser_rejects(content):
    guardrail = _guardrail()

    assert "Zx4Kp9Lm2Qr7Ns3Vt" not in guardrail.redact_text(content)


def test_scan_message_reads_a_config_that_repeats_a_section():
    guardrail = _guardrail()
    content = "[db]\nhost = localhost\n[db]\npassword = Zx4Kp9Lm2Qr7Ns3Vt\n"

    assert "Zx4Kp9Lm2Qr7Ns3Vt" not in guardrail.redact_text(content)


def test_scan_message_keeps_every_value_when_a_config_repeats_a_key():
    guardrail = _guardrail()
    content = (
        "model_list:\n"
        "  - model_name: gpt-4o\n    litellm_params:\n      api_key: aB3dE6gH9jK2mN5p\n"
        "  - model_name: claude\n    litellm_params:\n      api_key: Kp7Nq2Wz9Bt4Xr6Vm1Ls\n"
    )

    redacted = guardrail.redact_text(content)

    assert "aB3dE6gH9jK2mN5p" not in redacted
    assert "Kp7Nq2Wz9Bt4Xr6Vm1Ls" not in redacted


@pytest.mark.parametrize(
    "content,secret",
    [
        (
            f"api_key: {OPENAI_KEY}\nREDIS_PASSWORD=aB3dE6gH9jK2mN5p",
            "aB3dE6gH9jK2mN5p",
        ),
        (
            f"OPENAI_API_KEY={OPENAI_KEY}\nDB_PASSWORD=Kp7Nq2Wz9Bt4Xr6Vm1Ls",
            "Kp7Nq2Wz9Bt4Xr6Vm1Ls",
        ),
        (
            f"api_key: {OPENAI_KEY}\npassword =\n    Zx4Kp9Lm2Qr7Ns3Vt",
            "Zx4Kp9Lm2Qr7Ns3Vt",
        ),
        (
            "Here is my config, can you review it?\nREDIS_PASSWORD=aB3dE6gH9jK2mN5p",
            "aB3dE6gH9jK2mN5p",
        ),
        (
            "REDIS_PASSWORD=aB3dE6gH9jK2mN5p\nCan you tell me what is wrong with it?",
            "aB3dE6gH9jK2mN5p",
        ),
        (
            "Hi team\nplease rotate this before Friday\ndb_password=Zx4Kp9Lm2Qr7Ns3Vt\nthanks!",
            "Zx4Kp9Lm2Qr7Ns3Vt",
        ),
        (
            "model_list:\n  - model_name: gpt-4o\n    litellm_params:\n      api_key: aB3dE6gH9jK2mN5p\n",
            "aB3dE6gH9jK2mN5p",
        ),
        ("api_key: >\n  aB3dE6gH9jK2mN5p", "aB3dE6gH9jK2mN5p"),
        ("api_key: |-\n  aB3dE6gH9jK2mN5p", "aB3dE6gH9jK2mN5p"),
        ("secret= \\\n    aB3dE6gH9jK2mN5p", "aB3dE6gH9jK2mN5p"),
        ("password =\n# rotate me\n    Zx4Kp9Lm2Qr7Ns3Vt", "Zx4Kp9Lm2Qr7Ns3Vt"),
        ("api_key =\n; rotate me\n    aB3dE6gH9jK2mN5p", "aB3dE6gH9jK2mN5p"),
        ("  # pasted from the vault\napi_key=aB3dE6gH9jK2mN5p", "aB3dE6gH9jK2mN5p"),
        ("  [db]\napi_key=aB3dE6gH9jK2mN5p", "aB3dE6gH9jK2mN5p"),
        ("    pasted with a leading indent\napi_key=aB3dE6gH9jK2mN5p", "aB3dE6gH9jK2mN5p"),
    ],
    ids=[
        "flat-assignment",
        "env-file",
        "continuation-line",
        "prose-before",
        "prose-after",
        "prose-both-sides",
        "indented-config",
        "yaml-folded-block",
        "yaml-literal-block",
        "backslash-continuation",
        "comment-inside-a-value",
        "semicolon-comment-inside-a-value",
        "indented-comment-above",
        "indented-section-header-above",
        "indented-prose-above",
    ],
)
def test_scan_message_still_sees_assignments_sharing_a_message_with_a_vendor_key(content, secret):
    guardrail = _guardrail()

    redacted = guardrail.redact_text(content)
    assert secret not in redacted
    assert OPENAI_KEY not in redacted


def test_environment_reference_filter_only_drops_the_whole_value():
    guardrail = _guardrail()

    for reference in ("os.environ/OPENAI_API_KEY", "os.environ/e2b_api_key"):
        assert guardrail.redact_text(f"password={reference}") == f"password={reference}"
    assert guardrail.redact_text("password=notos.environ/OPENAI_API_KEY") == ("password=[REDACTED]")


def test_environment_variable_names_are_dropped_only_for_the_keyword_plugin():
    guardrail = _guardrail()

    assert guardrail.redact_text("password=REDIS_PASSWORD") == "password=REDIS_PASSWORD"
    assert guardrail.scan_message_for_secrets('k = "ABCD1234_EFGH5678_IJKLMN"') == [
        {"type": "Base64 High Entropy String", "value": "ABCD1234_EFGH5678_IJKLMN"}
    ]


def test_masked_entity_count_keeps_the_vendor_type_beside_the_entropy_type():
    guardrail = _guardrail()
    _masked_entity_count.set({})

    guardrail.redact_text('k = "ghp_abcdefghijklmnopqrstuvwxyzABCDEF1234"')

    assert _masked_entity_count.get() == {
        "Base64 High Entropy String": 1,
        "GitHub Token": 1,
    }


@pytest.mark.parametrize(
    "content",
    [
        f"api_key: '{OPENAI_KEY}'\n"
        + "a: &a ["
        + ", ".join(['"x"'] * 9)
        + "]\n"
        + "".join(f"{chr(98 + i)}: &{chr(98 + i)} [" + ", ".join([f"*{chr(97 + i)}"] * 9) + "]\n" for i in range(7)),
        f"api_key: '{OPENAI_KEY}'\ndeep: " + "[" * 400 + "]" * 400,
        f"api_key: '{OPENAI_KEY}'\nbroken: [unclosed",
    ],
    ids=["anchor-expansion", "deep-nesting", "unparseable"],
)
def test_scan_message_contains_hostile_config_text(content, monkeypatch, tmp_path):
    guardrail = _guardrail()
    monkeypatch.setenv("TMPDIR", str(tmp_path))
    monkeypatch.setattr(tempfile, "tempdir", None)

    started = time.perf_counter()
    found = guardrail.scan_message_for_secrets(content)

    assert time.perf_counter() - started < 10.0
    assert OPENAI_KEY in [secret["value"] for secret in found]
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    "content",
    [
        f"api_key = '{OPENAI_KEY}'\nbase = abcdefghijkl\npassword = x\n    %(base)sZZZZQQQQ\n",
        "base = abcdefghijkl\npassword = x\n    %(base)sZZZZQQQQ\n",
        f"api_key = '{OPENAI_KEY}'\nbase = Kp7Nq2Wz9Bt4\npassword = x\n"
        "    %(base)s-primary\nnote = Kp7Nq2Wz9Bt4-primary is the hostname\n",
        'base = "abcdefghijkl"\npassword = "%(base)sZZZZQQQQ"\n',
    ],
    ids=[
        "vendor-key-present",
        "no-vendor-key",
        "value-echoed-elsewhere",
        "quoted-interpolation",
    ],
)
def test_scan_message_never_reports_a_value_the_message_does_not_hold(content):
    guardrail = _guardrail()

    for secret in guardrail.scan_message_for_secrets(content):
        assert secret["value"] in content


def test_scan_message_leaves_unrelated_text_alone_when_a_value_is_echoed():
    guardrail = _guardrail()
    content = (
        f"api_key = '{OPENAI_KEY}'\nbase = Kp7Nq2Wz9Bt4\npassword = x\n"
        "    %(base)s-primary\nnote = Kp7Nq2Wz9Bt4-primary is the hostname\n"
    )

    assert "note = Kp7Nq2Wz9Bt4-primary is the hostname" in guardrail.redact_text(content)


def test_masked_entity_count_counts_each_secret_once():
    guardrail = _guardrail()
    _masked_entity_count.set({})

    guardrail.redact_text(f"first {OPENAI_KEY} second {OPENAI_KEY}")

    assert _masked_entity_count.get() == {"Strict OpenAI API Key": 1}


def test_scan_message_redacts_every_openai_key_occurrence():
    guardrail = _guardrail()
    content = f"first {OPENAI_KEY}, second {OPENAI_KEY}"

    assert guardrail.redact_text(content) == "first [REDACTED], second [REDACTED]"


def test_scan_message_redacts_short_numeric_openai_like_values():
    guardrail = _guardrail()

    assert guardrail.redact_text(f"value {SHORT_OPENAI_KEY}") == "value [REDACTED]"


def test_scan_message_requires_ascii_digits_for_openai_like_values():
    guardrail = _guardrail()

    assert guardrail.scan_message_for_secrets(UNICODE_DIGIT_SUFFIX) == []
    assert guardrail.redact_text(UNICODE_DIGIT_SUFFIX) == UNICODE_DIGIT_SUFFIX


def test_scan_message_redacts_openai_key_after_separator():
    guardrail = _guardrail()

    assert guardrail.redact_text(f"openai_{OPENAI_KEY} key-{OPENAI_KEY}") == ("openai_[REDACTED] key-[REDACTED]")
    assert guardrail.redact_text(URL_ENCODED_KEY) == "Bearer%20[REDACTED]"


def test_scan_message_does_not_stop_openai_key_at_token_characters():
    guardrail = _guardrail()

    assert guardrail.redact_text("key sk-proj-abcde12345/extra") == "key [REDACTED]/extra"


def test_scan_message_stays_linear_on_repeated_sk_separators() -> None:
    """A digit lookahead inside the pattern fails at every `sk` of a digitless run and rescans the rest of it each
    time, which is quadratic. Without it the whole run is one match, so no position inside it is tried again."""
    content: Final = "-sk-" * 25_000
    (pattern,) = OpenAIApiKeyDetector().denylist

    assert [match.span() for match in pattern.finditer(content)] == [(1, len(content))]
    assert _guardrail().scan_message_for_secrets(content) == []


_SCALE: Final = 4


def _value_run(n: int) -> str:
    return f"api_key: '{OPENAI_KEY}'\npassword=" + "a-" * n + "!"


def _quote_run(n: int) -> str:
    return f"api_key: '{OPENAI_KEY}'\npassword:" + '"' * n


def _keyword_run(n: int) -> str:
    return f"api_key: '{OPENAI_KEY}'\n" + "api_key:" * n


def _value_repeat(n: int) -> str:
    return f"api_key: '{OPENAI_KEY}'\nsecret=" + "aB3dE6gH9jK2mN5p " * n


def _assignment_flood(n: int) -> str:
    return f"api_key: '{OPENAI_KEY}'\n" + "\n".join(f"password{i}=aB3dE6gH9jK2mN5p{i}" for i in range(n))


_MEASUREMENTS: Final = 3


def _profiled_calls(guardrail: _ENTERPRISE_SecretDetection, content: str) -> int:
    previous_profiler: Final = sys.getprofile()
    profile: Final = cProfile.Profile()
    try:
        profile.runcall(guardrail.redact_text, content)
    finally:
        sys.setprofile(previous_profiler)
    return sum(entry.callcount for entry in profile.getstats())


def _calls_to_redact(guardrail: _ENTERPRISE_SecretDetection, content: str) -> int:
    """Fewest calls over repeated runs, which leaves out a one-off recompile of patterns evicted from the `re` cache."""
    return min(_profiled_calls(guardrail, content) for _ in range(_MEASUREMENTS))


def test_calls_to_redact_ignores_a_regex_cache_eviction() -> None:
    guardrail: Final = _guardrail()
    content: Final = _quote_run(1_000)
    guardrail.redact_text(content)
    warm: Final = _calls_to_redact(guardrail, content)

    re.purge()

    evicted: Final = _calls_to_redact(guardrail, content)

    assert evicted <= 1.25 * warm, (warm, evicted)


@pytest.mark.parametrize(
    ("adversarial_content", "size"),
    [
        (_value_run, 10_000),
        (_quote_run, 20_000),
        (_keyword_run, 10_000),
        (_value_repeat, 2_000),
        (_assignment_flood, 3_000),
    ],
    ids=[
        "value-run",
        "quote-run",
        "keyword-run",
        "value-repeat",
        "assignment-flood",
    ],
)
def test_scan_message_stays_linear_on_adversarial_credential_lines(
    adversarial_content: Callable[[int], str], size: int
) -> None:
    guardrail: Final = _guardrail()

    small: Final = _calls_to_redact(guardrail, adversarial_content(size // _SCALE))
    large: Final = _calls_to_redact(guardrail, adversarial_content(size))

    assert large <= 1.25 * _SCALE * small, (small, large)


def test_scan_message_redacts_whole_stripe_live_key():
    guardrail = _guardrail()

    assert guardrail.redact_text(f"stripe {STRIPE_LIVE_KEY} end") == "stripe [REDACTED] end"


def test_scan_message_returns_matches_in_stable_order():
    guardrail = _guardrail()
    detected = guardrail.scan_message_for_secrets(" ".join(AWS_KEYS))

    assert [secret["value"] for secret in detected] == sorted(AWS_KEYS)


def test_scan_message_replaces_longest_overlapping_match_first():
    guardrail = _guardrail()
    content = f'token = "{OPENAI_KEY}/extra"'

    values = [secret["value"] for secret in guardrail.scan_message_for_secrets(content)]
    assert values == [f"{OPENAI_KEY}/extra", OPENAI_KEY]
    assert guardrail.redact_text(content) == 'token = "[REDACTED]"'


@pytest.mark.asyncio
async def test_apply_guardrail_redacts_secrets():
    """Playground path: the returned texts must carry [REDACTED], not the secret."""
    guardrail = _guardrail()
    request_data: dict = {"metadata": {}}

    result = await guardrail.apply_guardrail(
        inputs={"texts": [f"my key is {AWS_KEY}, keep it safe"]},
        request_data=request_data,
        input_type="request",
    )

    assert result["texts"] == ["my key is [REDACTED], keep it safe"]

    recorded = _recorded(request_data)
    assert recorded["guardrail_status"] == "success"
    assert recorded["guardrail_response"] == "mask"
    assert recorded["guardrail_provider"] == "hide-secrets"
    assert recorded["masked_entity_count"] == {"AWS Access Key": 1}


@pytest.mark.asyncio
async def test_apply_guardrail_clean_text_records_allow():
    guardrail = _guardrail()
    request_data: dict = {"metadata": {}}

    result = await guardrail.apply_guardrail(
        inputs={"texts": ["nothing sensitive here"]},
        request_data=request_data,
        input_type="request",
    )

    assert result["texts"] == ["nothing sensitive here"]

    recorded = _recorded(request_data)
    assert recorded["guardrail_status"] == "success"
    assert recorded["guardrail_response"] == "allow"
    assert recorded["masked_entity_count"] == {}


@pytest.mark.asyncio
async def test_pre_call_hook_records_mask_with_entity_count():
    """Live-traffic path: a redaction must be visible in spend-log telemetry."""
    guardrail = _guardrail()
    data = {
        "messages": [{"role": "user", "content": f"use {AWS_KEY} for auth"}],
        "metadata": {},
    }

    await guardrail.async_pre_call_hook(
        user_api_key_dict=UserAPIKeyAuth(),
        cache=DualCache(),
        data=data,
        call_type="completion",
    )

    assert data["messages"][0]["content"] == "use [REDACTED] for auth"

    recorded = _recorded(data)
    assert recorded["guardrail_status"] == "success"
    assert recorded["guardrail_response"] == "mask"
    assert recorded["guardrail_provider"] == "hide-secrets"
    assert recorded["masked_entity_count"] == {"AWS Access Key": 1}


@pytest.mark.asyncio
async def test_pre_call_hook_clean_request_records_allow():
    """A request with no secrets must be distinguishable from a redacted one."""
    guardrail = _guardrail()
    data = {
        "messages": [{"role": "user", "content": "what's the weather"}],
        "metadata": {},
    }

    await guardrail.async_pre_call_hook(
        user_api_key_dict=UserAPIKeyAuth(),
        cache=DualCache(),
        data=data,
        call_type="completion",
    )

    recorded = _recorded(data)
    assert recorded["guardrail_status"] == "success"
    assert recorded["guardrail_response"] == "allow"
    assert recorded["masked_entity_count"] == {}


@pytest.mark.asyncio
async def test_pre_call_hook_opt_out_records_nothing():
    """A key with permissions={"hide_secrets": False} skips redaction, so no
    telemetry is recorded: every reader of a recorded entry (guardrail usage
    tracking, compliance checks, the spend-log viewer) counts it as a run."""
    guardrail = _guardrail()
    content = f"my key is {AWS_KEY}"
    data = {"messages": [{"role": "user", "content": content}], "metadata": {}}

    await guardrail.async_pre_call_hook(
        user_api_key_dict=UserAPIKeyAuth(permissions={"hide_secrets": False}),
        cache=DualCache(),
        data=data,
        call_type="completion",
    )

    assert data["messages"][0]["content"] == content  # untouched
    assert "standard_logging_guardrail_information" not in data["metadata"]


@pytest.mark.asyncio
async def test_pre_call_hook_still_redacts_text_completion_prompt():
    """data["prompt"] (str and list) is a native-hook-only surface; it must
    keep redacting now that the class also implements apply_guardrail."""
    guardrail = _guardrail()
    data = {"prompt": f"key {AWS_KEY} end", "metadata": {}}
    await guardrail.async_pre_call_hook(
        user_api_key_dict=UserAPIKeyAuth(),
        cache=DualCache(),
        data=data,
        call_type="completion",
    )
    assert data["prompt"] == "key [REDACTED] end"

    guardrail = _guardrail()
    data = {"prompt": [f"key {AWS_KEY}", "clean"], "metadata": {}}
    await guardrail.async_pre_call_hook(
        user_api_key_dict=UserAPIKeyAuth(),
        cache=DualCache(),
        data=data,
        call_type="completion",
    )
    assert data["prompt"] == ["key [REDACTED]", "clean"]


@pytest.mark.asyncio
async def test_pre_call_hook_scan_does_not_block_the_event_loop(monkeypatch: pytest.MonkeyPatch):
    """A slow scan must not stall health checks and other requests sharing the loop."""
    scan_started: Final = threading.Event()
    release_scan: Final = threading.Event()
    loop_ran_during_scan: Final = threading.Event()
    observed: Final[dict[str, bool]] = {}

    def blocking_scan(lines: Sequence[str]) -> frozenset[tuple[str, str]]:
        scan_started.set()
        release_scan.wait(timeout=5)
        observed["loop_ran"] = loop_ran_during_scan.is_set()
        return frozenset()

    monkeypatch.setattr(secret_detection, "_scan_lines", blocking_scan)
    data = {"messages": [{"role": "user", "content": "clean text"}], "metadata": {}}
    hook = asyncio.create_task(
        _guardrail().async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(),
            cache=DualCache(),
            data=data,
            call_type="completion",
        )
    )
    try:
        assert await asyncio.to_thread(scan_started.wait, 5)
        loop_ran_during_scan.set()
    finally:
        release_scan.set()
    await hook
    assert observed == {"loop_ran": True}
    assert data["messages"][0]["content"] == "clean text"


@pytest.mark.asyncio
async def test_pre_call_hook_refuses_the_request_when_the_scan_times_out(
    monkeypatch: pytest.MonkeyPatch,
):
    """Forwarding unscanned text would leak the secrets this guardrail exists to hide."""
    from litellm.exceptions import GuardrailRaisedException

    clock: Final = _ScanClock()

    def slow_scan(lines: Sequence[str]) -> frozenset[tuple[str, str]]:
        clock.advance(10)
        return frozenset()

    monkeypatch.setattr(secret_detection, "_scan_clock", clock)
    monkeypatch.setattr(secret_detection, "_scan_lines", slow_scan)
    guardrail = _ENTERPRISE_SecretDetection(
        guardrail_name="hide-secrets",
        event_hook="pre_call",
        default_on=True,
        scan_timeout_seconds=5,
    )
    data = {"messages": [{"role": "user", "content": "clean text"}], "metadata": {}}
    with pytest.raises(GuardrailRaisedException) as raised:
        await guardrail.async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(),
            cache=DualCache(),
            data=data,
            call_type="completion",
        )
    assert raised.value.status_code == 503
    assert raised.value.blocked_content is False
    assert "refused rather than forwarded unscanned" in raised.value.message
    assert _recorded(data)["guardrail_status"] == "guardrail_failed_to_respond"


@pytest.mark.asyncio
async def test_pre_call_hook_scans_inline_when_running_in_parallel(monkeypatch: pytest.MonkeyPatch):
    """Parallel guardrails must not read the request before it is redacted."""
    scan_threads: Final[list[int]] = []

    def recording_scan(lines: Sequence[str]) -> frozenset[tuple[str, str]]:
        scan_threads.append(threading.get_ident())
        return frozenset()

    monkeypatch.setattr(secret_detection, "_scan_lines", recording_scan)
    guardrail = _ENTERPRISE_SecretDetection(
        guardrail_name="hide-secrets",
        event_hook="pre_call",
        default_on=True,
        run_in_parallel=True,
    )
    data = {"messages": [{"role": "user", "content": "clean text"}], "metadata": {}}
    await guardrail.async_pre_call_hook(
        user_api_key_dict=UserAPIKeyAuth(),
        cache=DualCache(),
        data=data,
        call_type="completion",
    )
    assert scan_threads == [threading.get_ident()]


@pytest.mark.asyncio
async def test_cancelled_pre_call_hook_finishes_redacting_before_cancellation_surfaces(
    monkeypatch: pytest.MonkeyPatch,
):
    """A cancelled request is still logged, so it must not be logged unredacted."""
    scan_started: Final = threading.Event()
    release_scan: Final = threading.Event()

    def blocking_scan(lines: Sequence[str]) -> frozenset[tuple[str, str]]:
        scan_started.set()
        release_scan.wait(timeout=5)
        return frozenset({("hunter2hunter2", "Secret Keyword")})

    monkeypatch.setattr(secret_detection, "_scan_lines", blocking_scan)
    data = {"messages": [{"role": "user", "content": "password=hunter2hunter2"}], "metadata": {}}
    hook = asyncio.create_task(
        _guardrail().async_pre_call_hook(
            user_api_key_dict=UserAPIKeyAuth(),
            cache=DualCache(),
            data=data,
            call_type="completion",
        )
    )
    assert await asyncio.to_thread(scan_started.wait, 5)
    hook.cancel()
    await asyncio.sleep(0.05)
    assert not hook.done()
    release_scan.set()
    with pytest.raises(asyncio.CancelledError):
        await hook
    assert "hunter2hunter2" not in data["messages"][0]["content"]


class _ScanClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


async def _scan_thread_drained() -> None:
    loop: Final = asyncio.get_running_loop()
    await asyncio.gather(*(loop.run_in_executor(lane, lambda: None) for lane in (secret_detection._small_scans, secret_detection._large_scans)))


def _clean_message_request(*texts: str) -> dict:
    return {"messages": [{"role": "user", "content": text} for text in texts], "metadata": {}}


async def _pre_call(guardrail: _ENTERPRISE_SecretDetection, data: dict) -> None:
    await guardrail.async_pre_call_hook(
        user_api_key_dict=UserAPIKeyAuth(), cache=DualCache(), data=data, call_type="completion"
    )


@pytest.mark.asyncio
async def test_fail_open_forwards_the_request_as_sent_when_the_scan_times_out(monkeypatch: pytest.MonkeyPatch):
    """A scan that ran past its limit must not rewrite a request that goes to the provider unscanned."""
    clock: Final = _ScanClock()

    def slow_scan(lines: Sequence[str]) -> frozenset[tuple[str, str]]:
        clock.advance(10)
        return frozenset({("hunter2hunter2", "Secret Keyword")})

    monkeypatch.setattr(secret_detection, "_scan_clock", clock)
    monkeypatch.setattr(secret_detection, "_scan_lines", slow_scan)
    guardrail: Final = _ENTERPRISE_SecretDetection(
        guardrail_name="hide-secrets",
        event_hook="pre_call",
        default_on=True,
        scan_timeout_seconds=5,
        scan_timeout_fallback="fail_open",
    )
    data: Final = _clean_message_request("password=hunter2hunter2")
    await _pre_call(guardrail, data)
    await _scan_thread_drained()
    assert data["messages"][0]["content"] == "password=hunter2hunter2"
    recorded: Final = _recorded(data)
    assert recorded["guardrail_status"] == "guardrail_failed_to_respond"
    assert "fail_open" in recorded["guardrail_response"]


@pytest.mark.asyncio
async def test_scans_have_no_time_limit_unless_one_is_set(monkeypatch: pytest.MonkeyPatch):
    clock: Final = _ScanClock()

    def slow_scan(lines: Sequence[str]) -> frozenset[tuple[str, str]]:
        clock.advance(3600)
        return frozenset({("hunter2hunter2", "Secret Keyword")})

    monkeypatch.setattr(secret_detection, "_scan_clock", clock)
    monkeypatch.setattr(secret_detection, "_scan_lines", slow_scan)
    data: Final = _clean_message_request("password=hunter2hunter2")
    await _pre_call(_guardrail(), data)
    assert data["messages"][0]["content"] == "password=[REDACTED]"


@pytest.mark.asyncio
async def test_a_timed_out_request_stops_scanning_its_remaining_texts(monkeypatch: pytest.MonkeyPatch):
    """Abandoned scans must not keep a scan thread busy for requests still waiting on it."""
    from litellm.exceptions import GuardrailRaisedException

    clock: Final = _ScanClock()
    scanned: Final[list[str]] = []

    def slow_scan(lines: Sequence[str]) -> frozenset[tuple[str, str]]:
        scanned.append(lines[0])
        clock.advance(10)
        return frozenset()

    monkeypatch.setattr(secret_detection, "_scan_clock", clock)
    monkeypatch.setattr(secret_detection, "_scan_lines", slow_scan)
    guardrail: Final = _ENTERPRISE_SecretDetection(
        guardrail_name="hide-secrets", event_hook="pre_call", default_on=True, scan_timeout_seconds=5
    )
    with pytest.raises(GuardrailRaisedException):
        await _pre_call(guardrail, _clean_message_request("first", "second", "third"))
    await _scan_thread_drained()
    assert scanned == ["first"]


@pytest.mark.asyncio
async def test_a_later_request_is_not_starved_by_an_abandoned_one(monkeypatch: pytest.MonkeyPatch):
    """A request queued behind an abandoned one is scanned within its own time limit."""
    from litellm.exceptions import GuardrailRaisedException

    clock: Final = _ScanClock()

    def slow_scan(lines: Sequence[str]) -> frozenset[tuple[str, str]]:
        clock.advance(1)
        return frozenset()

    monkeypatch.setattr(secret_detection, "_scan_clock", clock)
    monkeypatch.setattr(secret_detection, "_scan_lines", slow_scan)
    guardrail: Final = _ENTERPRISE_SecretDetection(
        guardrail_name="hide-secrets", event_hook="pre_call", default_on=True, scan_timeout_seconds=5
    )
    with pytest.raises(GuardrailRaisedException):
        await _pre_call(guardrail, _clean_message_request(*(f"abandoned {n}" for n in range(40))))
    data: Final = _clean_message_request("small")
    await _pre_call(guardrail, data)
    assert data["messages"][0]["content"] == "small"


@pytest.mark.asyncio
async def test_a_request_whose_texts_all_scanned_clean_does_not_wait_behind_a_running_scan(
    monkeypatch: pytest.MonkeyPatch,
):
    """An agent's resent history must not queue behind another request's large scan."""
    scan_started: Final = threading.Event()
    release_scan: Final = threading.Event()
    real_scan: Final = secret_detection._scan_lines

    def scan_blocking_on_large(lines: Sequence[str]) -> frozenset[tuple[str, str]]:
        if lines[0] == "large":
            scan_started.set()
            release_scan.wait(timeout=5)
        return real_scan(lines)

    monkeypatch.setattr(secret_detection, "_scan_lines", scan_blocking_on_large)
    guardrail: Final = _guardrail()
    await _pre_call(guardrail, _clean_message_request("resent history"))
    large: Final = asyncio.create_task(_pre_call(guardrail, _clean_message_request("large")))
    try:
        assert await asyncio.to_thread(scan_started.wait, 5)
        data: Final = _clean_message_request("resent history")
        await asyncio.wait_for(_pre_call(guardrail, data), timeout=2)
        assert not large.done()
    finally:
        release_scan.set()
    await large


@pytest.mark.asyncio
@pytest.mark.parametrize("fallback", ["fail_closed", "fail_open"])
async def test_a_request_right_after_a_timed_out_large_text_is_scanned_within_its_own_limit(
    monkeypatch: pytest.MonkeyPatch, fallback: str
):
    """Time spent waiting behind another request's large scan must not use up this request's limit, which under
    fail_open would forward this request's secret unredacted."""
    clock: Final = _ScanClock()
    second_queued: Final = threading.Event()

    def scan_a_second_per_run(lines: Sequence[str], first_owned_line: int = 1) -> frozenset[tuple[str, str]]:
        if lines[0].startswith("first"):
            second_queued.wait(timeout=5)
        clock.advance(1)
        return frozenset({("hunter2hunter2", "Secret Keyword")}) if any("hunter2hunter2" in line for line in lines) else frozenset()

    monkeypatch.setattr(secret_detection, "_scan_clock", clock)
    monkeypatch.setattr(secret_detection, "_scan_lines", scan_a_second_per_run)
    guardrail: Final = _ENTERPRISE_SecretDetection(
        guardrail_name="hide-secrets",
        event_hook="pre_call",
        default_on=True,
        scan_timeout_seconds=5,
        scan_timeout_fallback=fallback,
    )
    first: Final = asyncio.create_task(_pre_call(guardrail, _clean_message_request("first\n" + "\n".join(["x" * 40_000] * 20))))
    data: Final = _clean_message_request("\n".join(["y" * 40_000] * 2) + "\npassword=hunter2hunter2")
    second: Final = asyncio.create_task(_pre_call(guardrail, data))
    for _ in range(50):
        await asyncio.sleep(0)
    second_queued.set()
    await second
    assert data["messages"][0]["content"].endswith("password=[REDACTED]")
    with contextlib.suppress(Exception):
        await first


@pytest.mark.parametrize("pragma", [True, False], ids=["allowlisted", "not_allowlisted"])
def test_an_allowlist_pragma_covers_the_next_line_when_that_line_starts_a_new_scan_run(pragma: bool):
    filler: Final = tuple(f"step {n:05d} " + "a" * 89 for n in range(325))
    marker: Final = "# pragma: allowlist nextline secret" if pragma else "# the next line sets the db password"
    secret_line: Final = 'db_password = "hunter2brahms9xQ7Lm"  # ' + "z" * 300
    lines: Final = (*filler, marker, secret_line)
    assert [run[-1] for run in secret_detection._line_runs(lines)] == [marker, secret_line]
    redacted: Final = _guardrail().redact_text("\n".join(lines))
    assert ("hunter2brahms9xQ7Lm" in redacted) is pragma


@pytest.mark.asyncio
async def test_a_small_request_is_scanned_while_a_large_one_still_scans_on_the_same_worker(monkeypatch: pytest.MonkeyPatch):
    """Before this guardrail left the event loop a busy worker stopped accepting, so an idle one took the small request."""
    large_started: Final = threading.Event()
    release_large: Final = threading.Event()
    real_scan: Final = secret_detection._scan_lines

    def scan(lines: Sequence[str], first_owned_line: int = 1) -> frozenset[tuple[str, str]]:
        if lines[0].startswith("large"):
            large_started.set()
            release_large.wait(timeout=10)
            return frozenset()
        return real_scan(lines)

    monkeypatch.setattr(secret_detection, "_scan_lines", scan)
    guardrail: Final = _guardrail()
    large: Final = asyncio.create_task(_pre_call(guardrail, _clean_message_request("large " + "x" * 100_000)))
    try:
        assert await asyncio.to_thread(large_started.wait, 5)
        data: Final = _clean_message_request("password=hunter2hunter2")
        await asyncio.wait_for(_pre_call(guardrail, data), timeout=5)
        assert data["messages"][0]["content"] == "password=[REDACTED]"
        assert not large.done()
    finally:
        release_large.set()
    await large


@pytest.mark.asyncio
async def test_concurrent_scans_under_different_configs_each_use_their_own_detectors():
    keyword_only: Final = 'db_password = "hunter2brahms9xQ7Lm"'
    without_keywords: Final = _ENTERPRISE_SecretDetection(
        guardrail_name="no-keywords",
        event_hook="pre_call",
        default_on=True,
        detect_secrets_config={"plugins_removed": [{"name": "CredentialKeywordDetector"}]},
    )
    full: Final = _guardrail()
    padding: Final = "\n".join(f"step {n} of the build" for n in range(6000))
    cases: Final = [
        (guardrail, f"{padding}\n{keyword_only} {n}" if large else f"{keyword_only} {n}")
        for n, (guardrail, large) in enumerate([(full, True), (without_keywords, False), (without_keywords, True), (full, False)] * 2)
    ]
    requests: Final = [_clean_message_request(text) for _, text in cases]
    await asyncio.gather(*(_pre_call(guardrail, data) for (guardrail, _), data in zip(cases, requests)))
    for (guardrail, _), data in zip(cases, requests):
        assert ("hunter2brahms9xQ7Lm" in data["messages"][0]["content"]) is (guardrail is without_keywords)


@pytest.mark.asyncio
async def test_a_scan_that_runs_out_of_time_waiting_for_another_configs_settings_never_starts(
    monkeypatch: pytest.MonkeyPatch,
):
    """A request that already gave up must not hold a scan thread once the settings it waited for come free."""
    clock: Final = _ScanClock()
    other_config_scanning: Final = threading.Event()
    release_other_config: Final = threading.Event()
    scanned: Final[list[str]] = []

    def scan(lines: Sequence[str], first_owned_line: int = 1) -> frozenset[tuple[str, str]]:
        scanned.append(lines[0][:5])
        if lines[0] == "other":
            other_config_scanning.set()
            release_other_config.wait(timeout=5)
            clock.advance(10)
        return frozenset()

    monkeypatch.setattr(secret_detection, "_scan_clock", clock)
    monkeypatch.setattr(secret_detection, "_scan_lines", scan)
    other_config: Final = _ENTERPRISE_SecretDetection(
        guardrail_name="other",
        event_hook="pre_call",
        default_on=True,
        detect_secrets_config={"plugins_removed": [{"name": "CredentialKeywordDetector"}]},
    )
    limited: Final = _ENTERPRISE_SecretDetection(
        guardrail_name="hide-secrets",
        event_hook="pre_call",
        default_on=True,
        scan_timeout_seconds=5,
        scan_timeout_fallback="fail_open",
    )
    first: Final = asyncio.create_task(_pre_call(other_config, _clean_message_request("other")))
    try:
        assert await asyncio.to_thread(other_config_scanning.wait, 5)
        late: Final = asyncio.create_task(_pre_call(limited, _clean_message_request("large" + "x" * 70_000)))
        for _ in range(500):
            if any(secret_detection._detect_secrets_settings._waiting.values()):
                break
            await asyncio.sleep(0.01)
    finally:
        release_other_config.set()
    await first
    await late
    await _scan_thread_drained()
    assert scanned == ["other"]


class _CleanScanStore:
    def __init__(self) -> None:
        self.entries: Final[dict[str, tuple[object, float | None]]] = {}  # mutable-ok: stands in for Redis

    async def async_batch_get_cache(self, key_list: list[str]) -> Mapping[str, object]:  # mutable-ok: matches RedisCache
        return {key: self.entries[key][0] for key in key_list if key in self.entries}

    async def async_set_cache_pipeline(self, cache_list: Sequence[tuple[str, object]], ttl: float | None = None) -> None:
        self.entries.update({key: (value, ttl) for key, value in cache_list})


class _UnreachableCleanScanStore:
    async def async_batch_get_cache(self, key_list: list[str]) -> Mapping[str, object]:  # mutable-ok: matches RedisCache
        raise RuntimeError("Redis circuit breaker is open - skipping async_batch_get_cache")

    async def async_set_cache_pipeline(self, cache_list: Sequence[tuple[str, object]], ttl: float | None = None) -> None:
        raise RuntimeError("Redis circuit breaker is open - skipping async_set_cache_pipeline")


@pytest.mark.asyncio
async def test_an_unreachable_shared_cache_leaves_every_text_scanned_and_the_request_served():
    scanned_by_a_failing_cache: Final = _worker(_UnreachableCleanScanStore())
    data: Final = _clean_message_request(f"AWS_ACCESS_KEY_ID={AWS_KEY}", "nothing sensitive here")
    await _pre_call(scanned_by_a_failing_cache, data)
    await _writes_settled()
    assert data["messages"][0]["content"] == "AWS_ACCESS_KEY_ID=[REDACTED]"
    assert data["messages"][1]["content"] == "nothing sensitive here"


def test_cluster_settings_share_clean_scans_through_the_cluster_client(monkeypatch: pytest.MonkeyPatch):
    """A plain client's MGET fails when digest keys fall in different cluster slots, so every lookup would miss."""
    from litellm_enterprise.enterprise_callbacks import secret_detection_shared_cache as shared

    from litellm.types.proxy.guardrails.guardrail_hooks.hide_secrets import HideSecretsCleanScanCache

    built: Final[list[str]] = []
    monkeypatch.setattr(shared, "RedisClusterCache", lambda **kwargs: built.append("cluster") or object())
    monkeypatch.setattr(shared, "RedisCache", lambda **kwargs: built.append("single") or object())
    _ = shared.build_shared_clean_scans(HideSecretsCleanScanCache(startup_nodes=[{"host": "redis-1", "port": 7000}]))
    _ = shared.build_shared_clean_scans(HideSecretsCleanScanCache(host="redis", port=6379))
    assert built == ["cluster", "single"]


class _HangingCleanScanStore(_CleanScanStore):
    def __init__(self) -> None:
        super().__init__()
        self.reading: Final = asyncio.Event()

    async def async_batch_get_cache(self, key_list: list[str]) -> Mapping[str, object]:  # mutable-ok: matches RedisCache
        self.reading.set()
        await asyncio.Event().wait()
        return {}


@pytest.mark.asyncio
async def test_a_request_cancelled_during_the_shared_cache_read_is_still_redacted_before_it_is_logged():
    store: Final = _HangingCleanScanStore()
    data: Final = _clean_message_request("password=hunter2hunter2")
    hook: Final = asyncio.create_task(_pre_call(_worker(store), data))
    await store.reading.wait()
    hook.cancel()
    with pytest.raises(asyncio.CancelledError):
        await hook
    assert data["messages"][0]["content"] == "password=[REDACTED]"


@pytest.mark.asyncio
async def test_a_scan_that_gives_up_waiting_for_another_configs_settings_frees_its_thread(monkeypatch: pytest.MonkeyPatch):
    """Later scans on that thread must not wait behind a request that already gave up."""
    clock: Final = _ScanClock()
    holding: Final = threading.Event()
    release_holder: Final = threading.Event()

    def scan(lines: Sequence[str], first_owned_line: int = 1) -> frozenset[tuple[str, str]]:
        if lines[0] == "holder":
            holding.set()
            release_holder.wait(timeout=10)
        return frozenset()

    monkeypatch.setattr(secret_detection, "_scan_clock", clock)
    monkeypatch.setattr(secret_detection, "_scan_lines", scan)
    other_config: Final = _ENTERPRISE_SecretDetection(
        guardrail_name="other",
        event_hook="pre_call",
        default_on=True,
        detect_secrets_config={"plugins_removed": [{"name": "CredentialKeywordDetector"}]},
    )
    limited: Final = _ENTERPRISE_SecretDetection(
        guardrail_name="hide-secrets",
        event_hook="pre_call",
        default_on=True,
        scan_timeout_seconds=5,
        scan_timeout_fallback="fail_open",
    )
    holder: Final = asyncio.create_task(_pre_call(other_config, _clean_message_request("holder")))
    try:
        assert await asyncio.to_thread(holding.wait, 5)
        gave_up: Final = asyncio.create_task(_pre_call(limited, _clean_message_request("large " + "x" * 70_000)))
        for _ in range(500):
            if any(secret_detection._detect_secrets_settings._waiting.values()):
                break
            await asyncio.sleep(0.01)
        clock.advance(10)
        await asyncio.wait_for(gave_up, timeout=5)
        await asyncio.wait_for(_pre_call(other_config, _clean_message_request("later " + "y" * 70_000)), timeout=5)
        assert not holder.done()
    finally:
        release_holder.set()
    await holder


def _worker(store: object, **kwargs: object) -> _ENTERPRISE_SecretDetection:
    from litellm_enterprise.enterprise_callbacks.secret_detection_shared_cache import SharedCleanScans

    return _ENTERPRISE_SecretDetection(
        guardrail_name="hide-secrets",
        event_hook="pre_call",
        default_on=True,
        clean_scan_cache=SharedCleanScans(store=store, ttl_seconds=600, writes=set()),
        **kwargs,
    )


async def _writes_settled() -> None:
    pending: Final = [task for task in asyncio.all_tasks() if task is not asyncio.current_task()]
    await asyncio.gather(*pending)


@pytest.mark.asyncio
async def test_a_text_one_worker_scanned_clean_is_not_scanned_again_by_another(monkeypatch: pytest.MonkeyPatch):
    scanned: Final = _recorded_scans(monkeypatch)
    store: Final = _CleanScanStore()
    history: Final = ("read the repo layout", "now list the tests")
    await _pre_call(_worker(store), _clean_message_request(*history))
    await _writes_settled()
    data: Final = _clean_message_request(*history, f"AWS_ACCESS_KEY_ID={AWS_KEY}")
    await _pre_call(_worker(store), data)
    assert scanned == [*history, f"AWS_ACCESS_KEY_ID={AWS_KEY}"]
    assert data["messages"][2]["content"] == "AWS_ACCESS_KEY_ID=[REDACTED]"


@pytest.mark.asyncio
async def test_a_text_scanned_clean_before_its_request_timed_out_is_a_hit_on_another_worker(monkeypatch: pytest.MonkeyPatch):
    """A fail_closed retry that lands on another worker or pod must not scan again what the first one finished."""
    from litellm.exceptions import GuardrailRaisedException

    clock: Final = _ScanClock()
    scanned: Final[list[str]] = []

    def scan(lines: Sequence[str]) -> frozenset[tuple[str, str]]:
        scanned.append(lines[0])
        clock.advance(10 if lines[0] == "slow" else 1)
        return frozenset()

    monkeypatch.setattr(secret_detection, "_scan_clock", clock)
    monkeypatch.setattr(secret_detection, "_scan_lines", scan)
    store: Final = _CleanScanStore()
    with pytest.raises(GuardrailRaisedException):
        await _pre_call(_worker(store, scan_timeout_seconds=5), _clean_message_request("finished first", "slow"))
    await _scan_thread_drained()
    await _writes_settled()
    await _pre_call(_worker(store), _clean_message_request("finished first"))
    assert scanned == ["finished first", "slow"]


@pytest.mark.asyncio
async def test_the_shared_cache_holds_only_digests_of_clean_texts(monkeypatch: pytest.MonkeyPatch):
    store: Final = _CleanScanStore()
    clean: Final = "nothing sensitive here"
    await _pre_call(_worker(store), _clean_message_request(clean, f"AWS_ACCESS_KEY_ID={AWS_KEY}"))
    await _writes_settled()
    assert [key.rsplit(":", 1)[1] for key in store.entries] == [hashlib.sha256(clean.encode()).hexdigest()]
    assert list(store.entries.values()) == [(1, 600)]


@pytest.mark.asyncio
async def test_a_clean_verdict_is_not_trusted_under_other_detectors(monkeypatch: pytest.MonkeyPatch):
    """A text clean under fewer detectors may hold a secret the others find."""
    scanned: Final = _recorded_scans(monkeypatch)
    store: Final = _CleanScanStore()
    text: Final = "export TOKEN=abcd1234efgh5678"
    await _pre_call(
        _worker(store, detect_secrets_config={"plugins_removed": [{"name": "KeywordDetector"}]}),
        _clean_message_request(text),
    )
    await _writes_settled()
    data: Final = _clean_message_request(text)
    await _pre_call(_worker(store), data)
    assert scanned == [text, text]


@pytest.mark.asyncio
async def test_initialized_guardrail_takes_its_time_limit_and_fallback_from_config(monkeypatch: pytest.MonkeyPatch):
    import litellm
    from litellm.proxy.guardrails.guardrail_initializers import initialize_hide_secrets
    from litellm.types.guardrails import LitellmParams

    clock: Final = _ScanClock()

    def slow_scan(lines: Sequence[str]) -> frozenset[tuple[str, str]]:
        clock.advance(10)
        return frozenset({("hunter2hunter2", "Secret Keyword")})

    monkeypatch.setattr(secret_detection, "_scan_clock", clock)
    monkeypatch.setattr(secret_detection, "_scan_lines", slow_scan)
    monkeypatch.setattr(litellm, "callbacks", [])
    params: Final = LitellmParams(
        guardrail="hide-secrets",
        mode="pre_call",
        default_on=True,
        scan_timeout_seconds="5",
        scan_timeout_fallback="FAIL_OPEN",
    )
    guardrail: Final = initialize_hide_secrets(params, {"guardrail_name": "hide-secrets", "litellm_params": params})
    data: Final = _clean_message_request("password=hunter2hunter2")
    await guardrail.async_pre_call_hook(
        user_api_key_dict=UserAPIKeyAuth(), cache=DualCache(), data=data, call_type="completion"
    )
    assert data["messages"][0]["content"] == "password=hunter2hunter2"


def test_proxied_traffic_stays_on_native_hooks():
    """Implementing apply_guardrail must not reroute proxied requests onto the
    unified path: that path skips ``should_run_check`` (per-key opt-out) and
    never sees ``data["prompt"]``."""
    guardrail = _guardrail()
    assert guardrail.uses_apply_guardrail_interface() is True
    assert guardrail._deployment_hook_target() is guardrail


@pytest.mark.asyncio
async def test_apply_guardrail_without_texts_records_nothing():
    """No inputs means nothing was inspected, so no "allow" row is recorded.
    Empty strings count as no input: there is no content to inspect."""
    guardrail = _guardrail()

    empty_variants: list[list[str]] = [[], ["", ""]]
    for texts in empty_variants:
        request_data: dict = {"metadata": {}}
        result = await guardrail.apply_guardrail(
            inputs={"texts": texts}, request_data=request_data, input_type="request"
        )
        assert result == {"texts": texts}
        assert "standard_logging_guardrail_information" not in request_data["metadata"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "data",
    [
        pytest.param(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [{"type": "image_url", "image_url": {"url": "https://x/y.png"}}],
                    }
                ],
                "metadata": {},
            },
            id="image_only",
        ),
        pytest.param(
            {"messages": [{"role": "user", "content": ""}], "metadata": {}},
            id="empty_message",
        ),
        pytest.param({"prompt": "", "metadata": {}}, id="empty_prompt"),
        pytest.param({"prompt": ["", ""], "metadata": {}}, id="empty_prompt_list"),
    ],
)
async def test_pre_call_hook_without_inspectable_text_records_nothing(data: dict):
    """A payload the guardrail could not inspect (image-only content, empty
    strings) must not record an "allow" run: monitoring would count a check
    that never looked at any text."""
    guardrail = _guardrail()

    await guardrail.async_pre_call_hook(
        user_api_key_dict=UserAPIKeyAuth(),
        cache=DualCache(),
        data=data,
        call_type="completion",
    )

    assert "standard_logging_guardrail_information" not in data["metadata"]


@pytest.mark.asyncio
async def test_pre_call_hook_mixed_prompt_list_still_redacts_and_records():
    """A prompt list mixing empty and real strings is inspected, so the run is
    recorded and the non-empty entry is still redacted."""
    guardrail = _guardrail()
    data = {"prompt": ["", f"key {AWS_KEY}"], "metadata": {}}

    await guardrail.async_pre_call_hook(
        user_api_key_dict=UserAPIKeyAuth(),
        cache=DualCache(),
        data=data,
        call_type="completion",
    )

    assert data["prompt"] == ["", "key [REDACTED]"]
    recorded = _recorded(data)
    assert recorded["guardrail_response"] == "mask"
    assert recorded["masked_entity_count"] == {"AWS Access Key": 1}


@pytest.mark.asyncio
async def test_legacy_nameless_instance_records_nothing():
    """``litellm_settings.callbacks: ["hide_secrets"]`` builds an arg-less
    instance with no guardrail_name. It still redacts, but recording a nameless
    entry would flip every spend row's guardrail status with nothing to join on."""
    guardrail = _ENTERPRISE_SecretDetection()
    data = {
        "messages": [{"role": "user", "content": f"use {AWS_KEY} for auth"}],
        "metadata": {},
    }

    await guardrail.async_pre_call_hook(
        user_api_key_dict=UserAPIKeyAuth(),
        cache=DualCache(),
        data=data,
        call_type="completion",
    )

    assert data["messages"][0]["content"] == "use [REDACTED] for auth"
    assert "standard_logging_guardrail_information" not in data["metadata"]


@pytest.mark.asyncio
async def test_basic_secret_detection_chat():
    secret_instance: Final = _ENTERPRISE_SecretDetection()
    user_api_key_dict: Final = UserAPIKeyAuth(api_key=hash_token("sk-98765"))
    local_cache: Final = DualCache()

    test_data: Final = {
        "messages": [
            {
                "role": "user",
                "content": "Hey, how's it going, API_KEY = 'sk_1234567890abcdef'",
            },
            {
                "role": "assistant",
                "content": "Hello! I'm doing well. How can I assist you today?",
            },
            {
                "role": "user",
                "content": "this is my OPENAI_API_KEY = 'sk_1234567890abcdef'",
            },
            {
                "role": "user",
                "content": "My hi API Key is sk-Pc4nlxVoMz41290028TbMCxx, does it seem to be in the correct format?",
            },
            {"role": "user", "content": "i think it is +1 412-555-5555"},
        ],
        "model": "gpt-3.5-turbo",
    }

    await secret_instance.async_pre_call_hook(
        cache=local_cache,
        data=test_data,
        user_api_key_dict=user_api_key_dict,
        call_type="completion",
    )

    assert test_data == {
        "messages": [
            {"role": "user", "content": "Hey, how's it going, API_KEY = '[REDACTED]'"},
            {
                "role": "assistant",
                "content": "Hello! I'm doing well. How can I assist you today?",
            },
            {"role": "user", "content": "this is my OPENAI_API_KEY = '[REDACTED]'"},
            {
                "role": "user",
                "content": "My hi API Key is [REDACTED], does it seem to be in the correct format?",
            },
            {"role": "user", "content": "i think it is +1 412-555-5555"},
        ],
        "model": "gpt-3.5-turbo",
    }, "Expect all API Keys to be masked"


@pytest.mark.asyncio
async def test_basic_secret_detection_text_completion():
    secret_instance: Final = _ENTERPRISE_SecretDetection()
    user_api_key_dict: Final = UserAPIKeyAuth(api_key=hash_token("sk-98765"))
    local_cache: Final = DualCache()

    test_data: Final = {
        "prompt": "Hey, how's it going, API_KEY = 'sk_1234567890abcdef', my OPENAI_API_KEY = 'sk_1234567890abcdef' and i want to know what is the weather",
        "model": "gpt-3.5-turbo",
    }

    await secret_instance.async_pre_call_hook(
        cache=local_cache,
        data=test_data,
        user_api_key_dict=user_api_key_dict,
        call_type="completion",
    )

    assert test_data == {
        "prompt": "Hey, how's it going, API_KEY = '[REDACTED]', my OPENAI_API_KEY = '[REDACTED]' and i want to know what is the weather",
        "model": "gpt-3.5-turbo",
    }


@pytest.mark.asyncio
async def test_basic_secret_detection_embeddings():
    secret_instance: Final = _ENTERPRISE_SecretDetection()
    user_api_key_dict: Final = UserAPIKeyAuth(api_key=hash_token("sk-98765"))
    local_cache: Final = DualCache()

    test_data: Final = {
        "input": "Hey, how's it going, API_KEY = 'sk_1234567890abcdef', my OPENAI_API_KEY = 'sk_1234567890abcdef' and i want to know what is the weather",
        "model": "gpt-3.5-turbo",
    }

    await secret_instance.async_pre_call_hook(
        cache=local_cache,
        data=test_data,
        user_api_key_dict=user_api_key_dict,
        call_type="embedding",
    )

    assert test_data == {
        "input": "Hey, how's it going, API_KEY = '[REDACTED]', my OPENAI_API_KEY = '[REDACTED]' and i want to know what is the weather",
        "model": "gpt-3.5-turbo",
    }


@pytest.mark.asyncio
async def test_basic_secret_detection_embeddings_list():
    secret_instance: Final = _ENTERPRISE_SecretDetection()
    user_api_key_dict: Final = UserAPIKeyAuth(api_key=hash_token("sk-98765"))
    local_cache: Final = DualCache()

    test_data: Final = {
        "input": [
            "hey",
            "how's it going, API_KEY = 'sk_1234567890abcdef'",
            "my OPENAI_API_KEY = 'sk_1234567890abcdef' and i want to know what is the weather",
        ],
        "model": "gpt-3.5-turbo",
    }

    await secret_instance.async_pre_call_hook(
        cache=local_cache,
        data=test_data,
        user_api_key_dict=user_api_key_dict,
        call_type="embedding",
    )

    assert test_data == {
        "input": [
            "hey",
            "how's it going, API_KEY = '[REDACTED]'",
            "my OPENAI_API_KEY = '[REDACTED]' and i want to know what is the weather",
        ],
        "model": "gpt-3.5-turbo",
    }
