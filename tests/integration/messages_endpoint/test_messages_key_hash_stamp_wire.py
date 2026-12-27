from __future__ import annotations

import asyncio
import hashlib
import json
import uuid
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import anthropic
import httpx2 as httpx
import openai
import pytest
from integration._support.anthropic_sse import ANTHROPIC_ERROR_TYPES, message_json, message_stream
from integration._support.client import (
    Gateway,
    eventually,
    gateway_from_environment,
    object_value,
    string_value,
)
from integration._support.openai_wire import answering_model_discovery, chat_reply, responses_reply
from integration._support.process import owned_proxy
from integration._support.upstream import _aws_event_frame
from integration._support.wire import Reply, Request, Wire, wire_server
from pydantic import JsonValue, TypeAdapter

_JSON: Final = TypeAdapter(dict[str, JsonValue])
_ANTHROPIC_MODEL: Final = "claude-sonnet-4-5-20250929"
_BEDROCK_MODEL: Final = "us.anthropic.claude-sonnet-4-5-20250929-v1:0"
_OPENAI_MODEL: Final = "gpt-5.4-mini"
_OPENAI_CHAT_MODEL: Final = "gpt-4o-mini"

_ANTHROPIC_NATIVE: Final = "stamp-anthropic-native"
_ANTHROPIC_DROP: Final = "stamp-anthropic-drop-metadata"
_ANTHROPIC_ERR_401: Final = "stamp-anthropic-err-401"
_ANTHROPIC_ERR_500: Final = "stamp-anthropic-err-500"
_OPENAI_BRIDGE: Final = "stamp-openai-bridge"
_OPENAI_DROP_USER: Final = "stamp-openai-drop-user"
_OPENAI_CHAT_BRIDGE: Final = "stamp-openai-chat-bridge"
_OPENAI_CHAT_DROP_USER: Final = "stamp-openai-chat-drop-user"
_BEDROCK_CONVERSE: Final = "stamp-bedrock-converse"
_BEDROCK_CONVERSE_DROP: Final = "stamp-bedrock-converse-drop"

_MASTER_KEY_ALIAS: Final = "litellm_proxy_master_key"
_CLAUDE_CODE_SESSION: Final = "session-claude-code-42"
_CLAUDE_CODE_USER_ID: Final = json.dumps({"session_id": _CLAUDE_CODE_SESSION})


def _key_hash(raw_key: str) -> str:
    return hashlib.sha256(raw_key.encode()).hexdigest()


def _converse_frame(event_type: str, payload: dict[str, JsonValue]) -> bytes:
    return _aws_event_frame(event_type, payload, "sc", "u")


def _converse_stream(text: str) -> tuple[bytes, ...]:
    return (
        _converse_frame("messageStart", {"role": "assistant"}),
        _converse_frame("contentBlockDelta", {"delta": {"text": text}, "contentBlockIndex": 0}),
        _converse_frame("contentBlockStop", {"contentBlockIndex": 0}),
        _converse_frame("messageStop", {"stopReason": "end_turn"}),
        _converse_frame(
            "metadata", {"usage": {"inputTokens": 5, "outputTokens": 3, "totalTokens": 8}, "metrics": {"latencyMs": 1}}
        ),
    )


def _anthropic_error(status: int) -> Reply:
    error_type: Final = ANTHROPIC_ERROR_TYPES.get(status, "api_error")
    return Reply(
        status=status,
        body=json.dumps({"type": "error", "error": {"type": error_type, "message": f"scripted {status}"}}).encode(),
    )


def _wire_respond(request: Request) -> Reply:
    if request.target.startswith("/anthropic-err-401"):
        return _anthropic_error(401)
    if request.target.startswith("/anthropic-err-500"):
        return _anthropic_error(500)

    payload: Final = _JSON.validate_json(request.body) if request.body else {}
    stream: Final = bool(payload.get("stream", False))
    identity: Final = f"msg_{uuid.uuid4().hex[:16]}"
    answer: Final = f"ok-{identity}"

    if request.target.endswith("/converse-stream"):
        return Reply(chunks=_converse_stream(answer), content_type="application/vnd.amazon.eventstream")
    if request.target.endswith("/converse"):
        return Reply(
            body=json.dumps(
                {
                    "output": {"message": {"role": "assistant", "content": [{"text": answer}]}},
                    "stopReason": "end_turn",
                    "usage": {"inputTokens": 5, "outputTokens": 3, "totalTokens": 8},
                    "metrics": {"latencyMs": 1},
                }
            ).encode()
        )
    if request.target.endswith("/responses"):
        return responses_reply(f"resp_{uuid.uuid4().hex[:16]}", _OPENAI_MODEL, answer, stream=stream)
    if request.target.endswith("/chat/completions"):
        return chat_reply(f"chatcmpl_{uuid.uuid4().hex[:16]}", _OPENAI_CHAT_MODEL, answer, stream=stream)
    if stream:
        return Reply(
            content_type="text/event-stream",
            chunks=message_stream(identity, _ANTHROPIC_MODEL, answer),
        )
    return Reply(body=message_json(identity, _ANTHROPIC_MODEL, answer))


def _deployment(
    name: str,
    model: str,
    api_base: str,
    api_key: str,
    **extra: JsonValue,
) -> dict[str, JsonValue]:
    return {
        "model_name": name,
        "litellm_params": {"model": model, "api_base": api_base, "api_key": api_key, **extra},
    }


def _write_config(directory: Path, wire_url: str, *, overwrite: bool) -> Path:
    path: Final = directory / f"key-hash-stamp-{overwrite}-{uuid.uuid4().hex}.json"
    path.write_text(
        json.dumps(
            {
                "model_list": [
                    _deployment(
                        _ANTHROPIC_NATIVE,
                        f"anthropic/{_ANTHROPIC_MODEL}",
                        f"{wire_url}/anthropic",
                        "synthetic-anthropic-key",
                    ),
                    _deployment(
                        _ANTHROPIC_DROP,
                        f"anthropic/{_ANTHROPIC_MODEL}",
                        f"{wire_url}/anthropic",
                        "synthetic-anthropic-key",
                        additional_drop_params=["metadata", "metadata.user_id", ".metadata.user_id."],
                    ),
                    _deployment(
                        _ANTHROPIC_ERR_401,
                        f"anthropic/{_ANTHROPIC_MODEL}",
                        f"{wire_url}/anthropic-err-401",
                        "synthetic-anthropic-key",
                    ),
                    _deployment(
                        _ANTHROPIC_ERR_500,
                        f"anthropic/{_ANTHROPIC_MODEL}",
                        f"{wire_url}/anthropic-err-500",
                        "synthetic-anthropic-key",
                    ),
                    _deployment(
                        _OPENAI_BRIDGE,
                        f"openai/{_OPENAI_MODEL}",
                        f"{wire_url}/openai/v1",
                        "synthetic-openai-key",
                    ),
                    _deployment(
                        _OPENAI_DROP_USER,
                        f"openai/{_OPENAI_MODEL}",
                        f"{wire_url}/openai/v1",
                        "synthetic-openai-key",
                        additional_drop_params=["user"],
                    ),
                    _deployment(
                        _OPENAI_CHAT_BRIDGE,
                        f"openai/{_OPENAI_CHAT_MODEL}",
                        f"{wire_url}/openai/v1",
                        "synthetic-openai-key",
                    ),
                    _deployment(
                        _OPENAI_CHAT_DROP_USER,
                        f"openai/{_OPENAI_CHAT_MODEL}",
                        f"{wire_url}/openai/v1",
                        "synthetic-openai-key",
                        additional_drop_params=["user"],
                    ),
                    _deployment(
                        _BEDROCK_CONVERSE,
                        f"bedrock/converse/{_BEDROCK_MODEL}",
                        f"{wire_url}/bedrock",
                        "synthetic-bedrock-bearer",
                        aws_region_name="us-east-1",
                    ),
                    _deployment(
                        _BEDROCK_CONVERSE_DROP,
                        f"bedrock/converse/{_BEDROCK_MODEL}",
                        f"{wire_url}/bedrock",
                        "synthetic-bedrock-bearer",
                        aws_region_name="us-east-1",
                        additional_drop_params=["metadata", "extra_body.metadata.user_id"],
                    ),
                ],
                "litellm_settings": {
                    "overwrite_user_with_key_hash": overwrite,
                },
                "general_settings": {
                    "master_key": "os.environ/LITELLM_MASTER_KEY",
                    "database_url": "os.environ/DATABASE_URL",
                    "enable_claude_code_gateway": True,
                    "store_prompts_in_spend_logs": True,
                    "proxy_batch_write_at": 1,
                    "proxy_batch_polling_interval": 1,
                },
            }
        )
    )
    return path


@dataclass(frozen=True, slots=True)
class Rig:
    gateway: Gateway
    wire: Wire

    def upstream_for(self, nonce: str) -> tuple[Request, ...]:
        return tuple(
            request for request in self.wire.drain() if request.method == "POST" and nonce.encode() in request.body
        )

    def post_raw(
        self,
        path: str,
        body: Mapping[str, JsonValue],
        *,
        key: str | None = None,
        streaming: bool = False,
    ) -> tuple[int, str]:
        headers: Final = {"Authorization": f"Bearer {key}"} if key is not None else {}
        if streaming:
            with self.gateway.client.stream("POST", path, json=body, headers=headers, timeout=60) as response:
                return response.status_code, response.read().decode()
        response: Final = self.gateway.client.post(path, json=body, headers=headers, timeout=60)
        return response.status_code, response.text


@pytest.fixture(scope="module")
def stamped_rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Rig]:
    directory: Final = tmp_path_factory.mktemp("key-hash-stamped")
    with (
        gateway_from_environment() as shared,
        wire_server(answering_model_discovery(_wire_respond)) as wire,
        owned_proxy(
            shared, directory, {}, config=_write_config(directory, wire.url, overwrite=True), workers=2
        ) as gateway,
    ):
        yield Rig(gateway, wire)


@pytest.fixture(scope="module")
def unstamped_rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Rig]:
    directory: Final = tmp_path_factory.mktemp("key-hash-unstamped")
    with (
        gateway_from_environment() as shared,
        wire_server(answering_model_discovery(_wire_respond)) as wire,
        owned_proxy(
            shared, directory, {}, config=_write_config(directory, wire.url, overwrite=False), workers=2
        ) as gateway,
    ):
        yield Rig(gateway, wire)


def _spend_rows(gateway: Gateway, request_id: str) -> list[dict[str, JsonValue]]:
    return eventually(
        lambda: gateway.rows(
            'SELECT request_id, end_user, proxy_server_request FROM "LiteLLM_SpendLogs" WHERE request_id = %s',
            (request_id,),
        ),
        lambda rows: len(rows) == 1,
        seconds=30,
    )


def test_native_anthropic_messages_stamps_virtual_key_hash_sync_sdk_and_logs_spend(stamped_rig: Rig) -> None:
    nonce: Final = f"native-sync-{uuid.uuid4().hex}"
    with stamped_rig.gateway.scenario() as scenario, httpx.Client(timeout=60, trust_env=False) as transport:
        vkey: Final = scenario.key()
        expected_hash: Final = _key_hash(vkey)
        client: Final = anthropic.Anthropic(
            api_key=vkey,
            base_url=str(stamped_rig.gateway.client.base_url),
            max_retries=0,
            http_client=transport,
        )
        message: Final = client.messages.create(
            model=_ANTHROPIC_NATIVE,
            max_tokens=32,
            messages=[{"role": "user", "content": f"hello {nonce}"}],
            metadata={"user_id": "spoofed-caller-sync"},
        )
        (sent,) = stamped_rig.upstream_for(nonce)
        outbound: Final = _JSON.validate_json(sent.body)
        assert object_value(outbound["metadata"])["user_id"] == expected_hash, outbound
        assert message.id.startswith("msg_"), message

        rows: Final = _spend_rows(stamped_rig.gateway, message.id)
        assert rows[0]["request_id"] == message.id
        proxy_req: Final = object_value(rows[0]["proxy_server_request"])
        assert object_value(proxy_req["metadata"])["user_id"] == expected_hash, proxy_req


async def test_native_anthropic_messages_stamps_virtual_key_hash_async_stream_sdk(stamped_rig: Rig) -> None:
    nonce: Final = f"native-stream-{uuid.uuid4().hex}"
    with stamped_rig.gateway.scenario() as scenario:
        vkey: Final = scenario.key()
        expected_hash: Final = _key_hash(vkey)
        async with httpx.AsyncClient(timeout=60, trust_env=False) as transport:
            client: Final = anthropic.AsyncAnthropic(
                api_key=vkey,
                base_url=str(stamped_rig.gateway.client.base_url),
                max_retries=0,
                http_client=transport,
            )
            async with client.messages.stream(
                model=_ANTHROPIC_NATIVE,
                max_tokens=32,
                messages=[{"role": "user", "content": f"stream {nonce}"}],
                metadata={"user_id": "spoofed-caller-stream"},
            ) as stream:
                chunks: Final = [chunk async for chunk in stream.text_stream]
                final: Final = await stream.get_final_message()

        assert "".join(chunks).startswith("ok-msg_"), chunks
        (sent,) = stamped_rig.upstream_for(nonce)
        outbound: Final = _JSON.validate_json(sent.body)
        assert outbound.get("stream") is True, outbound
        assert object_value(outbound["metadata"])["user_id"] == expected_hash, outbound

        rows: Final = _spend_rows(stamped_rig.gateway, final.id)
        assert rows[0]["request_id"] == final.id


@pytest.mark.parametrize("streaming", [False, True], ids=["non_stream", "stream"])
def test_claude_code_gateway_messages_stamps_virtual_key_hash(stamped_rig: Rig, streaming: bool) -> None:
    nonce: Final = f"ccg-{streaming}-{uuid.uuid4().hex}"
    with stamped_rig.gateway.scenario() as scenario:
        vkey: Final = scenario.key()
        expected_hash: Final = _key_hash(vkey)
        status, text = stamped_rig.post_raw(
            "/claude_code_gateway/v1/messages",
            {
                "model": _ANTHROPIC_NATIVE,
                "max_tokens": 32,
                "stream": streaming,
                "messages": [{"role": "user", "content": f"ccg {nonce}"}],
                "metadata": {"user_id": "spoofed-ccg-caller"},
            },
            key=vkey,
            streaming=streaming,
        )
        assert status == 200, text
        assert "ok-msg_" in text, text
        (sent,) = stamped_rig.upstream_for(nonce)
        outbound: Final = _JSON.validate_json(sent.body)
        assert object_value(outbound["metadata"])["user_id"] == expected_hash, outbound


@pytest.mark.parametrize("streaming", [False, True], ids=["non_stream", "stream"])
def test_openai_responses_bridge_stamps_user_and_preserves_claude_code_cache_key(
    stamped_rig: Rig, streaming: bool
) -> None:
    nonce: Final = f"resp-bridge-{streaming}-{uuid.uuid4().hex}"
    with stamped_rig.gateway.scenario() as scenario:
        vkey: Final = scenario.key()
        expected_hash: Final = _key_hash(vkey)
        status, text = stamped_rig.post_raw(
            "/v1/messages",
            {
                "model": _OPENAI_BRIDGE,
                "max_tokens": 32,
                "stream": streaming,
                "messages": [{"role": "user", "content": f"resp bridge {nonce}"}],
                "metadata": {"user_id": _CLAUDE_CODE_USER_ID},
            },
            key=vkey,
            streaming=streaming,
        )
        assert status == 200, text
        assert "ok-msg_" in text, text
        (sent,) = stamped_rig.upstream_for(nonce)
        assert sent.target.endswith("/responses"), sent.target
        outbound: Final = _JSON.validate_json(sent.body)
        assert outbound.get("user") == expected_hash, outbound
        assert outbound.get("prompt_cache_key") == _CLAUDE_CODE_SESSION, outbound


@pytest.mark.parametrize("streaming", [False, True], ids=["non_stream", "stream"])
def test_openai_chat_bridge_stamps_user_overwrites_extra_body_and_preserves_cache_key(
    stamped_rig: Rig, streaming: bool
) -> None:
    nonce: Final = f"chat-bridge-{streaming}-{uuid.uuid4().hex}"
    with stamped_rig.gateway.scenario() as scenario:
        vkey: Final = scenario.key()
        expected_hash: Final = _key_hash(vkey)
        status, text = stamped_rig.post_raw(
            "/v1/messages",
            {
                "model": _OPENAI_CHAT_BRIDGE,
                "max_tokens": 32,
                "stream": streaming,
                "stop_sequences": ["DONE"],
                "messages": [{"role": "user", "content": f"chat bridge {nonce}"}],
                "metadata": {"user_id": _CLAUDE_CODE_USER_ID},
                "extra_body": {"user": "spoofed-extra-body-user"},
            },
            key=vkey,
            streaming=streaming,
        )
        assert status == 200, text
        assert "ok-msg_" in text, text
        (sent,) = stamped_rig.upstream_for(nonce)
        assert sent.target.endswith("/chat/completions"), sent.target
        outbound: Final = _JSON.validate_json(sent.body)
        assert outbound.get("user") == expected_hash, outbound
        assert outbound.get("prompt_cache_key") == _CLAUDE_CODE_SESSION, outbound


@pytest.mark.parametrize("streaming", [False, True], ids=["non_stream", "stream"])
def test_bedrock_converse_claude_stamps_additional_model_request_fields_and_preserves_siblings(
    stamped_rig: Rig, streaming: bool
) -> None:
    nonce: Final = f"bedrock-{streaming}-{uuid.uuid4().hex}"
    with stamped_rig.gateway.scenario() as scenario:
        vkey: Final = scenario.key()
        expected_hash: Final = _key_hash(vkey)
        status, text = stamped_rig.post_raw(
            "/v1/messages",
            {
                "model": _BEDROCK_CONVERSE,
                "max_tokens": 32,
                "stream": streaming,
                "messages": [{"role": "user", "content": f"bedrock {nonce}"}],
                "metadata": {"user_id": "spoofed-bedrock-caller"},
                "extra_body": {"metadata": {"user_id": "spoofed-extra-metadata"}, "top_k": 7},
            },
            key=vkey,
            streaming=streaming,
        )
        assert status == 200, text
        assert "ok-msg_" in text, text
        (sent,) = stamped_rig.upstream_for(nonce)
        expected_suffix: Final = "/converse-stream" if streaming else "/converse"
        assert sent.target.endswith(expected_suffix), sent.target
        outbound: Final = _JSON.validate_json(sent.body)
        extra_fields: Final = object_value(outbound["additionalModelRequestFields"])
        assert object_value(extra_fields["metadata"])["user_id"] == expected_hash, extra_fields
        assert extra_fields.get("top_k") == 7, extra_fields


def test_master_key_stamps_master_key_alias_on_messages(stamped_rig: Rig) -> None:
    nonce: Final = f"master-{uuid.uuid4().hex}"
    status, text = stamped_rig.post_raw(
        "/v1/messages",
        {
            "model": _ANTHROPIC_NATIVE,
            "max_tokens": 32,
            "messages": [{"role": "user", "content": f"master {nonce}"}],
            "metadata": {"user_id": "spoofed-master-caller"},
        },
        key=stamped_rig.gateway.key,
    )
    assert status == 200, text
    (sent,) = stamped_rig.upstream_for(nonce)
    outbound: Final = _JSON.validate_json(sent.body)
    assert object_value(outbound["metadata"])["user_id"] == _MASTER_KEY_ALIAS, outbound


def test_control_chat_completions_and_responses_continue_stamping_user(stamped_rig: Rig) -> None:
    chat_nonce: Final = f"ctrl-chat-{uuid.uuid4().hex}"
    resp_nonce: Final = f"ctrl-resp-{uuid.uuid4().hex}"
    with stamped_rig.gateway.scenario() as scenario, httpx.Client(timeout=60, trust_env=False) as transport:
        vkey: Final = scenario.key()
        expected_hash: Final = _key_hash(vkey)
        client: Final = openai.OpenAI(
            api_key=vkey,
            base_url=f"{stamped_rig.gateway.client.base_url}/v1",
            max_retries=0,
            http_client=transport,
        )
        completion: Final = client.chat.completions.create(
            model=_OPENAI_BRIDGE,
            messages=[{"role": "user", "content": f"chat control {chat_nonce}"}],
            user="spoofed-chat-user",
        )
        assert completion.choices[0].message.content is not None
        (chat_sent,) = stamped_rig.upstream_for(chat_nonce)
        assert _JSON.validate_json(chat_sent.body).get("user") == expected_hash

        response: Final = client.responses.create(
            model=_OPENAI_BRIDGE,
            input=f"resp control {resp_nonce}",
            user="spoofed-resp-user",
        )
        assert response.id.startswith("resp_")
        (resp_sent,) = stamped_rig.upstream_for(resp_nonce)
        assert _JSON.validate_json(resp_sent.body).get("user") == expected_hash


def test_control_unstamped_setting_preserves_caller_user_id_across_backends(unstamped_rig: Rig) -> None:
    with unstamped_rig.gateway.scenario() as scenario:
        vkey: Final = scenario.key()
        caller_id: Final = "legit-caller-id-when-off"

        anthropic_nonce: Final = f"off-anth-{uuid.uuid4().hex}"
        status, text = unstamped_rig.post_raw(
            "/v1/messages",
            {
                "model": _ANTHROPIC_NATIVE,
                "max_tokens": 32,
                "messages": [{"role": "user", "content": f"off {anthropic_nonce}"}],
                "metadata": {"user_id": caller_id},
            },
            key=vkey,
        )
        assert status == 200, text
        (anth_sent,) = unstamped_rig.upstream_for(anthropic_nonce)
        assert object_value(_JSON.validate_json(anth_sent.body)["metadata"])["user_id"] == caller_id

        openai_nonce: Final = f"off-oai-{uuid.uuid4().hex}"
        status, text = unstamped_rig.post_raw(
            "/v1/messages",
            {
                "model": _OPENAI_BRIDGE,
                "max_tokens": 32,
                "messages": [{"role": "user", "content": f"off {openai_nonce}"}],
                "metadata": {"user_id": caller_id},
            },
            key=vkey,
        )
        assert status == 200, text
        (oai_sent,) = unstamped_rig.upstream_for(openai_nonce)
        assert _JSON.validate_json(oai_sent.body).get("user") == caller_id


@pytest.mark.parametrize(
    "bad_user_id",
    [12345, ["a", "b"], "", "x" * 5120, None],
    ids=["int", "list", "empty", "5kb", "none"],
)
def test_sad_malformed_metadata_user_id_is_replaced_with_key_hash_without_500(
    stamped_rig: Rig, bad_user_id: JsonValue
) -> None:
    nonce: Final = f"malformed-{uuid.uuid4().hex}"
    with stamped_rig.gateway.scenario() as scenario:
        vkey: Final = scenario.key()
        expected_hash: Final = _key_hash(vkey)
        status, text = stamped_rig.post_raw(
            "/v1/messages",
            {
                "model": _ANTHROPIC_NATIVE,
                "max_tokens": 32,
                "messages": [{"role": "user", "content": f"bad uid {nonce}"}],
                "metadata": {"user_id": bad_user_id},
            },
            key=vkey,
        )
        assert status == 200, text
        (sent,) = stamped_rig.upstream_for(nonce)
        assert object_value(_JSON.validate_json(sent.body)["metadata"])["user_id"] == expected_hash


def test_sad_unauthenticated_request_is_rejected_and_never_reaches_upstream(stamped_rig: Rig) -> None:
    rejected_nonce: Final = f"unauth-{uuid.uuid4().hex}"
    control_nonce: Final = f"after-unauth-{uuid.uuid4().hex}"
    status, text = stamped_rig.post_raw(
        "/v1/messages",
        {
            "model": _ANTHROPIC_NATIVE,
            "max_tokens": 32,
            "messages": [{"role": "user", "content": f"unauth {rejected_nonce}"}],
            "metadata": {"user_id": "attacker-id"},
            "_litellm_messages_key_hash_stamp": "forged-stamp",
        },
        key="invalid-bearer-token-audit",
    )
    assert status == 401, text

    with stamped_rig.gateway.scenario() as scenario:
        vkey: Final = scenario.key()
        ctrl_status, ctrl_text = stamped_rig.post_raw(
            "/v1/messages",
            {
                "model": _ANTHROPIC_NATIVE,
                "max_tokens": 32,
                "messages": [{"role": "user", "content": f"ctrl {control_nonce}"}],
            },
            key=vkey,
        )
        assert ctrl_status == 200, ctrl_text
        drained: Final = stamped_rig.wire.drain()
        assert not any(rejected_nonce.encode() in req.body for req in drained)
        assert any(control_nonce.encode() in req.body for req in drained)


def test_sad_forged_internal_stamp_fields_are_stripped_and_real_hash_is_sent(stamped_rig: Rig) -> None:
    nonce: Final = f"forged-{uuid.uuid4().hex}"
    with stamped_rig.gateway.scenario() as scenario:
        vkey: Final = scenario.key()
        expected_hash: Final = _key_hash(vkey)
        status, text = stamped_rig.post_raw(
            "/v1/messages",
            {
                "model": _ANTHROPIC_NATIVE,
                "max_tokens": 32,
                "messages": [{"role": "user", "content": f"forged {nonce}"}],
                "metadata": {"user_id": "attacker-id"},
                "_litellm_messages_key_hash_stamp": "forged-stamp",
                "_litellm_messages_prompt_cache_key_hint": "forged-hint",
            },
            key=vkey,
        )
        assert status == 200, text
        (sent,) = stamped_rig.upstream_for(nonce)
        outbound: Final = _JSON.validate_json(sent.body)
        assert object_value(outbound["metadata"])["user_id"] == expected_hash
        assert "_litellm_messages_key_hash_stamp" not in outbound
        assert "_litellm_messages_prompt_cache_key_hint" not in outbound


@pytest.mark.parametrize(
    ("model", "extra_body", "check_path"),
    [
        (_ANTHROPIC_DROP, {}, "anthropic"),
        (_OPENAI_DROP_USER, {}, "openai_responses"),
        (_OPENAI_CHAT_DROP_USER, {"stop_sequences": ["DONE"]}, "openai_chat"),
        (_BEDROCK_CONVERSE_DROP, {"extra_body": {"metadata": {"user_id": "spoofed"}}}, "bedrock_converse"),
    ],
    ids=["anthropic_drop_metadata", "openai_responses_drop_user", "openai_chat_drop_user", "bedrock_converse_drop"],
)
def test_sad_additional_drop_params_cannot_strip_stamped_key_hash(
    stamped_rig: Rig, model: str, extra_body: Mapping[str, JsonValue], check_path: str
) -> None:
    nonce: Final = f"drop-{check_path}-{uuid.uuid4().hex}"
    with stamped_rig.gateway.scenario() as scenario:
        vkey: Final = scenario.key()
        expected_hash: Final = _key_hash(vkey)
        status, text = stamped_rig.post_raw(
            "/v1/messages",
            {
                "model": model,
                "max_tokens": 32,
                "messages": [{"role": "user", "content": f"drop {nonce}"}],
                "metadata": {"user_id": "spoofed-drop-caller"},
                **extra_body,
            },
            key=vkey,
        )
        assert status == 200, text
        (sent,) = stamped_rig.upstream_for(nonce)
        outbound: Final = _JSON.validate_json(sent.body)
        if check_path == "anthropic":
            assert object_value(outbound["metadata"])["user_id"] == expected_hash, outbound
        elif check_path in ("openai_responses", "openai_chat"):
            assert outbound.get("user") == expected_hash, outbound
        else:
            extra_fields: Final = object_value(outbound["additionalModelRequestFields"])
            assert object_value(extra_fields["metadata"])["user_id"] == expected_hash, extra_fields


def test_sad_upstream_errors_and_unknown_model_reach_caller_and_leave_other_keys_healthy(stamped_rig: Rig) -> None:
    with stamped_rig.gateway.scenario() as scenario:
        vkey_a: Final = scenario.key()
        vkey_b: Final = scenario.key()
        hash_a: Final = _key_hash(vkey_a)
        hash_b: Final = _key_hash(vkey_b)

        nonce_401: Final = f"err401-{uuid.uuid4().hex}"
        status_401, text_401 = stamped_rig.post_raw(
            "/v1/messages",
            {
                "model": _ANTHROPIC_ERR_401,
                "max_tokens": 32,
                "messages": [{"role": "user", "content": f"err401 {nonce_401}"}],
                "metadata": {"user_id": "spoofed-on-error"},
            },
            key=vkey_a,
        )
        assert status_401 == 401, text_401
        assert "scripted 401" in text_401, text_401
        (sent_401,) = stamped_rig.upstream_for(nonce_401)
        assert object_value(_JSON.validate_json(sent_401.body)["metadata"])["user_id"] == hash_a

        nonce_500: Final = f"err500-{uuid.uuid4().hex}"
        status_500, text_500 = stamped_rig.post_raw(
            "/v1/messages",
            {
                "model": _ANTHROPIC_ERR_500,
                "max_tokens": 32,
                "messages": [{"role": "user", "content": f"err500 {nonce_500}"}],
                "metadata": {"user_id": "spoofed-on-500"},
            },
            key=vkey_a,
        )
        assert status_500 >= 500, text_500
        assert "scripted 500" in text_500, text_500
        (sent_500,) = stamped_rig.upstream_for(nonce_500)
        assert object_value(_JSON.validate_json(sent_500.body)["metadata"])["user_id"] == hash_a

        status_unknown, text_unknown = stamped_rig.post_raw(
            "/v1/messages",
            {
                "model": "nonexistent-audit-model",
                "max_tokens": 32,
                "messages": [{"role": "user", "content": "unknown model"}],
            },
            key=vkey_a,
        )
        assert status_unknown == 400, text_unknown

        nonce_ok: Final = f"healthy-b-{uuid.uuid4().hex}"
        status_ok, text_ok = stamped_rig.post_raw(
            "/v1/messages",
            {
                "model": _ANTHROPIC_NATIVE,
                "max_tokens": 32,
                "messages": [{"role": "user", "content": f"healthy {nonce_ok}"}],
                "metadata": {"user_id": "spoofed-b"},
            },
            key=vkey_b,
        )
        assert status_ok == 200, text_ok
        (sent_ok,) = stamped_rig.upstream_for(nonce_ok)
        assert object_value(_JSON.validate_json(sent_ok.body)["metadata"])["user_id"] == hash_b


_MISSING_METADATA: Final = object()


@pytest.mark.parametrize(
    "metadata_field",
    [_MISSING_METADATA, None, {}, {"user_id": ""}, {"user_id": None}],
    ids=["missing", "null_metadata", "empty_dict", "empty_user_id", "null_user_id"],
)
def test_edge_missing_empty_or_null_metadata_still_stamps_key_hash(
    stamped_rig: Rig, metadata_field: Mapping[str, JsonValue] | object | None
) -> None:
    nonce: Final = f"meta-edge-{uuid.uuid4().hex}"
    with stamped_rig.gateway.scenario() as scenario:
        vkey: Final = scenario.key()
        expected_hash: Final = _key_hash(vkey)
        body: dict[str, JsonValue] = {
            "model": _ANTHROPIC_NATIVE,
            "max_tokens": 32,
            "messages": [{"role": "user", "content": f"edge {nonce}"}],
        }
        if metadata_field is None:
            body["metadata"] = None
        elif isinstance(metadata_field, Mapping):
            body["metadata"] = dict(metadata_field)
        status, text = stamped_rig.post_raw("/v1/messages", body, key=vkey)
        assert status == 200, text
        (sent,) = stamped_rig.upstream_for(nonce)
        assert object_value(_JSON.validate_json(sent.body)["metadata"])["user_id"] == expected_hash


def test_edge_explicit_prompt_cache_key_wins_over_claude_code_hint_while_user_is_stamped(stamped_rig: Rig) -> None:
    nonce: Final = f"explicit-cache-{uuid.uuid4().hex}"
    explicit_cache_key: Final = "explicit-caller-cache-key-99"
    with stamped_rig.gateway.scenario() as scenario:
        vkey: Final = scenario.key()
        expected_hash: Final = _key_hash(vkey)
        status, text = stamped_rig.post_raw(
            "/v1/messages",
            {
                "model": _OPENAI_BRIDGE,
                "max_tokens": 32,
                "messages": [{"role": "user", "content": f"cache {nonce}"}],
                "metadata": {"user_id": _CLAUDE_CODE_USER_ID},
                "prompt_cache_key": explicit_cache_key,
            },
            key=vkey,
        )
        assert status == 200, text
        (sent,) = stamped_rig.upstream_for(nonce)
        outbound: Final = _JSON.validate_json(sent.body)
        assert outbound.get("user") == expected_hash, outbound
        assert outbound.get("prompt_cache_key") == explicit_cache_key, outbound


async def test_edge_concurrent_distinct_keys_have_no_contextvar_bleed_and_idempotent_spend(stamped_rig: Rig) -> None:
    with stamped_rig.gateway.scenario() as scenario:
        vkey_a: Final = scenario.key()
        vkey_b: Final = scenario.key()
        expected: Final = {vkey_a: _key_hash(vkey_a), vkey_b: _key_hash(vkey_b)}
        pairs: Final = [(vkey_a, f"conc-a-{i}-{uuid.uuid4().hex}") for i in range(4)] + [
            (vkey_b, f"conc-b-{i}-{uuid.uuid4().hex}") for i in range(4)
        ]

        async with httpx.AsyncClient(
            base_url=str(stamped_rig.gateway.client.base_url), timeout=60, trust_env=False
        ) as client:

            async def send_one(key: str, nonce: str) -> tuple[str, str, str]:
                response: Final = await client.post(
                    "/v1/messages",
                    json={
                        "model": _ANTHROPIC_NATIVE,
                        "max_tokens": 32,
                        "messages": [{"role": "user", "content": f"concurrent {nonce}"}],
                        "metadata": {"user_id": "identical-spoofed-id"},
                    },
                    headers={"Authorization": f"Bearer {key}"},
                )
                assert response.status_code == 200, response.text
                body: Final = _JSON.validate_json(response.text)
                return key, nonce, string_value(body["id"])

            results: Final = await asyncio.gather(*(send_one(key, nonce) for key, nonce in pairs))

        drained: Final = tuple(req for req in stamped_rig.wire.drain() if req.method == "POST")
        for key, nonce, msg_id in results:
            matched: Final = [req for req in drained if nonce.encode() in req.body]
            assert len(matched) == 1, nonce
            outbound: Final = _JSON.validate_json(matched[0].body)
            assert object_value(outbound["metadata"])["user_id"] == expected[key], (nonce, outbound)
            rows: Final = _spend_rows(stamped_rig.gateway, msg_id)
            assert len(rows) == 1, msg_id
