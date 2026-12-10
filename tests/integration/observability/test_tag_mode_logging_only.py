"""Guardrails whose `mode` is a tag map, scanned at logging time through a real proxy.

The provider is the only double, an owned wire peer. The proxy, its guardrail registry, Postgres and Redis run
for real with two workers. Every check reads the spend row, which is written after the logging-only scans finish
"""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Final

import openai
import pytest
import yaml
from integration._support.anthropic_sse import message_json
from integration._support.client import Gateway, eventually, gateway_from_environment, list_value, object_value
from integration._support.database import read_rows
from integration._support.openai_wire import chat_reply
from integration._support.process import owned_proxy_process
from integration._support.wire import Reply, Request, wire_server
from pydantic import JsonValue

pytestmark: Final = pytest.mark.shares_worker_state

FORBIDDEN_WORD: Final = "synthetic-forbidden-word"
OBSERVE_TAG: Final = "observe-tag"
ENFORCE_TAG: Final = "enforce-tag"
ANOTHER_TAG: Final = "another-tag"
MCP_TAG: Final = "mcp-tag"
BAGGAGE_MAPPED_TO_OBSERVE_TAG: Final = "scan=observe"
BAGGAGE_MAPPED_TO_ENFORCE_TAG: Final = "scan=enforce"
ALWAYS_OBSERVES: Final = "always-observes"
OBSERVES_ITS_TAG: Final = "observes-its-tag"
ENFORCES_ITS_TAG_ELSE_OBSERVES: Final = "enforces-its-tag-else-observes"
ENFORCES_MCP_TAG_ELSE_OBSERVES: Final = "enforces-mcp-tag-else-observes"
ENFORCES_ANOTHER_TAG: Final = "enforces-another-tag"
FLAGGED_REQUEST_CLEAN_RESPONSE: Final = ("guardrail_flagged", "success")
CLEAN_REQUEST_CLEAN_RESPONSE: Final = ("success", "success")
NOT_SCANNED: Final = ()
NO_HEADERS: Final[Mapping[str, str]] = MappingProxyType({})


def _provider(request: Request) -> Reply:
    if request.target.endswith("/v1/messages"):
        return Reply(body=message_json("msg_" + uuid.uuid4().hex, "claude-haiku-5-5", "synthetic answer"))
    assert request.target.endswith("/v1/chat/completions"), request.target
    return chat_reply(
        "chatcmpl-" + uuid.uuid4().hex,
        "gpt-5.4-mini",
        "synthetic answer",
        stream=bool(json.loads(request.body).get("stream")),
    )


def _word_filter(name: str, mode: JsonValue, *, default_on: bool = True) -> dict[str, JsonValue]:
    return {
        "guardrail_name": name,
        "litellm_params": {
            "guardrail": "litellm_content_filter",
            "mode": mode,
            "default_on": default_on,
            "blocked_words": [{"keyword": FORBIDDEN_WORD, "action": "BLOCK"}],
        },
    }


def _rig_config(root: Path) -> Path:
    base: Final = yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
    config: Final = {
        **base,
        "litellm_settings": {**base["litellm_settings"], "cache": False},
        "general_settings": {
            **base["general_settings"],
            "request_tag_mappings": [
                {"key": "scan", "value": "observe", "tag": OBSERVE_TAG},
                {"key": "scan", "value": "enforce", "tag": ENFORCE_TAG},
            ],
        },
        "guardrails": [
            _word_filter(ALWAYS_OBSERVES, "logging_only"),
            _word_filter(OBSERVES_ITS_TAG, {"tags": {OBSERVE_TAG: "logging_only"}}, default_on=False),
            _word_filter(
                ENFORCES_ITS_TAG_ELSE_OBSERVES, {"tags": {ENFORCE_TAG: "pre_call"}, "default": "logging_only"}
            ),
            _word_filter(
                ENFORCES_MCP_TAG_ELSE_OBSERVES, {"tags": {MCP_TAG: "pre_mcp_call"}, "default": "logging_only"}
            ),
            _word_filter(ENFORCES_ANOTHER_TAG, {"tags": {ANOTHER_TAG: "pre_call"}}),
        ],
    }
    path: Final = root / "tag-mode-logging-only.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


@dataclass(frozen=True, slots=True)
class Rig:
    proxy: Gateway
    chat_model: str
    claude_model: str


@pytest.fixture(scope="module")
def rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Rig]:
    assert os.environ.get("LITELLM_LICENSE"), (
        "LITELLM_LICENSE must be set: tag-based guardrail modes are an enterprise feature"
    )
    root: Final = tmp_path_factory.mktemp("tag-mode-logging-only")
    with (
        gateway_from_environment() as gateway,
        wire_server(_provider) as provider,
        owned_proxy_process(gateway, root, {}, config=_rig_config(root), workers=2) as owned,
        owned.gateway.scenario() as scenario,
    ):
        chat: Final = scenario.model(
            model="openai/gpt-5.4-mini", api_base=provider.url + "/v1", api_key="synthetic-openai-key"
        )
        claude: Final = scenario.model(
            model="anthropic/claude-haiku-5-5", api_base=provider.url, api_key="synthetic-anthropic-key"
        )
        yield Rig(owned.gateway, chat, claude)


def _prompt(text: str) -> str:
    return f"{uuid.uuid4().hex} {text}"


def _chat(rig: Rig, prompt: str, headers: Mapping[str, str] = NO_HEADERS, **fields: JsonValue) -> str:
    response: Final = rig.proxy.request(
        "POST",
        "/v1/chat/completions",
        {"model": rig.chat_model, "messages": [{"role": "user", "content": prompt}], **fields},
        headers=headers,
    )
    assert response.status_code == 200, response.text
    return str(object_value(response.json())["id"])


def _chat_tagged_by_header(rig: Rig, prompt: str) -> str:
    return _chat(rig, prompt, {"x-litellm-tags": OBSERVE_TAG})


def _chat_tagged_by_body_metadata(rig: Rig, prompt: str) -> str:
    return _chat(rig, prompt, metadata={"tags": [OBSERVE_TAG]})


def _chat_tagged_by_body_tags(rig: Rig, prompt: str) -> str:
    return _chat(rig, prompt, tags=[OBSERVE_TAG])


def _streamed_chat_tagged_by_header(rig: Rig, prompt: str) -> str:
    client: Final = openai.OpenAI(
        base_url=str(rig.proxy.client.base_url).rstrip("/") + "/v1", api_key=rig.proxy.key, max_retries=0
    )
    chunks: Final = tuple(
        client.chat.completions.create(
            model=rig.chat_model,
            messages=[{"role": "user", "content": prompt}],
            stream=True,
            extra_headers={"x-litellm-tags": OBSERVE_TAG},
        )
    )
    return chunks[0].id


def _messages_tagged_by_header(rig: Rig, prompt: str) -> str:
    response: Final = rig.proxy.request(
        "POST",
        "/v1/messages",
        {"model": rig.claude_model, "max_tokens": 64, "messages": [{"role": "user", "content": prompt}]},
        headers={"x-litellm-tags": OBSERVE_TAG},
    )
    assert response.status_code == 200, response.text
    return str(object_value(response.json())["id"])


TAGGED_CALLS: Final[Mapping[str, Callable[[Rig, str], str]]] = MappingProxyType(
    {
        "chat_header": _chat_tagged_by_header,
        "chat_body_metadata": _chat_tagged_by_body_metadata,
        "chat_body_tags": _chat_tagged_by_body_tags,
        "chat_stream_header": _streamed_chat_tagged_by_header,
        "messages_header": _messages_tagged_by_header,
    }
)


def _spend_row(response_id: str) -> dict[str, JsonValue]:
    rows: Final = eventually(
        lambda: read_rows(
            'SELECT request_tags, metadata FROM "LiteLLM_SpendLogs" WHERE request_id = %s', (response_id,)
        ),
        lambda values: len(values) >= 1,
        seconds=70,
    )
    assert len(rows) == 1, rows
    return rows[0]


def _scan_fields(row: dict[str, JsonValue], field: str) -> dict[str, tuple[JsonValue, ...]]:
    recorded: Final = tuple(
        object_value(entry) for entry in list_value(object_value(row["metadata"])["guardrail_information"])
    )
    return {
        name: tuple(entry[field] for entry in recorded if entry["guardrail_name"] == name)
        for name in (
            ALWAYS_OBSERVES,
            OBSERVES_ITS_TAG,
            ENFORCES_ITS_TAG_ELSE_OBSERVES,
            ENFORCES_MCP_TAG_ELSE_OBSERVES,
            ENFORCES_ANOTHER_TAG,
        )
    }


def _scan_statuses(row: dict[str, JsonValue]) -> dict[str, tuple[JsonValue, ...]]:
    return _scan_fields(row, "guardrail_status")


def _scan_modes(row: dict[str, JsonValue]) -> dict[str, tuple[JsonValue, ...]]:
    return _scan_fields(row, "guardrail_mode")


@pytest.mark.parametrize("tagged_call", list(TAGGED_CALLS))
def test_tag_mapped_to_logging_only_gets_its_request_scanned(rig: Rig, tagged_call: str) -> None:
    response_id: Final = TAGGED_CALLS[tagged_call](rig, _prompt(FORBIDDEN_WORD))

    assert _scan_statuses(_spend_row(response_id)) == {
        ALWAYS_OBSERVES: FLAGGED_REQUEST_CLEAN_RESPONSE,
        OBSERVES_ITS_TAG: FLAGGED_REQUEST_CLEAN_RESPONSE,
        ENFORCES_ITS_TAG_ELSE_OBSERVES: FLAGGED_REQUEST_CLEAN_RESPONSE,
        ENFORCES_MCP_TAG_ELSE_OBSERVES: FLAGGED_REQUEST_CLEAN_RESPONSE,
        ENFORCES_ANOTHER_TAG: NOT_SCANNED,
    }


def test_untagged_request_gets_the_default_mode_and_skips_a_guardrail_with_no_default(rig: Rig) -> None:
    response_id: Final = _chat(rig, _prompt(FORBIDDEN_WORD))

    assert _scan_statuses(_spend_row(response_id)) == {
        ALWAYS_OBSERVES: FLAGGED_REQUEST_CLEAN_RESPONSE,
        OBSERVES_ITS_TAG: NOT_SCANNED,
        ENFORCES_ITS_TAG_ELSE_OBSERVES: FLAGGED_REQUEST_CLEAN_RESPONSE,
        ENFORCES_MCP_TAG_ELSE_OBSERVES: FLAGGED_REQUEST_CLEAN_RESPONSE,
        ENFORCES_ANOTHER_TAG: NOT_SCANNED,
    }


def test_tag_mapped_to_pre_call_does_not_remove_the_default_logging_scan(rig: Rig) -> None:
    response_id: Final = _chat(rig, _prompt("nothing forbidden"), {"x-litellm-tags": ENFORCE_TAG})

    assert _scan_statuses(_spend_row(response_id)) == {
        ALWAYS_OBSERVES: CLEAN_REQUEST_CLEAN_RESPONSE,
        OBSERVES_ITS_TAG: NOT_SCANNED,
        ENFORCES_ITS_TAG_ELSE_OBSERVES: ("success", "success", "success"),
        ENFORCES_MCP_TAG_ELSE_OBSERVES: CLEAN_REQUEST_CLEAN_RESPONSE,
        ENFORCES_ANOTHER_TAG: NOT_SCANNED,
    }, f"{ENFORCES_ITS_TAG_ELSE_OBSERVES} should record its pre_call check and the default's two logging scans"


def test_tag_map_guardrail_logs_logging_only_as_the_mode_of_each_logging_scan(rig: Rig) -> None:
    response_id: Final = _chat(rig, _prompt("nothing forbidden"), metadata={"tags": [OBSERVE_TAG, ENFORCE_TAG]})

    assert _scan_modes(_spend_row(response_id)) == {
        ALWAYS_OBSERVES: ("logging_only", "logging_only"),
        OBSERVES_ITS_TAG: ("logging_only", "logging_only"),
        ENFORCES_ITS_TAG_ELSE_OBSERVES: (
            {"tags": {ENFORCE_TAG: "pre_call"}, "default": "logging_only"},
            "logging_only",
            "logging_only",
        ),
        ENFORCES_MCP_TAG_ELSE_OBSERVES: ("logging_only", "logging_only"),
        ENFORCES_ANOTHER_TAG: NOT_SCANNED,
    }, f"{ENFORCES_ITS_TAG_ELSE_OBSERVES} should log its tag map for the pre_call check and logging_only for each scan"


def test_tag_that_is_not_a_string_does_not_remove_the_default_logging_scan(rig: Rig) -> None:
    response_id: Final = _chat(rig, _prompt("nothing forbidden"), metadata={"tags": [ENFORCE_TAG, ANOTHER_TAG, ["x"]]})

    assert _scan_statuses(_spend_row(response_id)) == {
        ALWAYS_OBSERVES: CLEAN_REQUEST_CLEAN_RESPONSE,
        OBSERVES_ITS_TAG: NOT_SCANNED,
        ENFORCES_ITS_TAG_ELSE_OBSERVES: ("success", "success", "success"),
        ENFORCES_MCP_TAG_ELSE_OBSERVES: CLEAN_REQUEST_CLEAN_RESPONSE,
        ENFORCES_ANOTHER_TAG: ("success",),
    }, (
        f"{ENFORCES_MCP_TAG_ELSE_OBSERVES} matches none of the string tags, so its logging-time lookup reaches "
        "the list tag and its default should still scan"
    )


def test_baggage_mapped_tag_the_caller_did_not_send_selects_no_logging_mode(rig: Rig) -> None:
    response_id: Final = _chat(rig, _prompt(FORBIDDEN_WORD), {"baggage": BAGGAGE_MAPPED_TO_OBSERVE_TAG})

    row: Final = _spend_row(response_id)
    assert OBSERVE_TAG in list_value(row["request_tags"]), row
    assert _scan_statuses(row) == {
        ALWAYS_OBSERVES: FLAGGED_REQUEST_CLEAN_RESPONSE,
        OBSERVES_ITS_TAG: NOT_SCANNED,
        ENFORCES_ITS_TAG_ELSE_OBSERVES: FLAGGED_REQUEST_CLEAN_RESPONSE,
        ENFORCES_MCP_TAG_ELSE_OBSERVES: FLAGGED_REQUEST_CLEAN_RESPONSE,
        ENFORCES_ANOTHER_TAG: NOT_SCANNED,
    }


@pytest.mark.parametrize(
    ("baggage", "mapped_tag"),
    ((BAGGAGE_MAPPED_TO_OBSERVE_TAG, OBSERVE_TAG), (BAGGAGE_MAPPED_TO_ENFORCE_TAG, ENFORCE_TAG)),
)
def test_baggage_mapped_tag_selects_no_logging_mode_after_a_pre_call_guardrail_scanned_the_request(
    rig: Rig, baggage: str, mapped_tag: str
) -> None:
    response_id: Final = _chat(rig, _prompt("nothing forbidden"), {"x-litellm-tags": ANOTHER_TAG, "baggage": baggage})

    row: Final = _spend_row(response_id)
    assert mapped_tag in list_value(row["request_tags"]), row
    assert _scan_statuses(row) == {
        ALWAYS_OBSERVES: CLEAN_REQUEST_CLEAN_RESPONSE,
        OBSERVES_ITS_TAG: NOT_SCANNED,
        ENFORCES_ITS_TAG_ELSE_OBSERVES: CLEAN_REQUEST_CLEAN_RESPONSE,
        ENFORCES_MCP_TAG_ELSE_OBSERVES: CLEAN_REQUEST_CLEAN_RESPONSE,
        ENFORCES_ANOTHER_TAG: ("success",),
    }
