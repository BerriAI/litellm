import base64
import hashlib
import hmac
import json
import time
import uuid
from collections.abc import Iterator, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Final

import httpx
import pytest
import yaml
from integration._support.client import Gateway, eventually, gateway_from_environment, object_value
from integration._support.process import owned_proxy, refused_boot_log
from integration._support.wire import Reply, Request, Wire, wire_server
from pydantic import JsonValue, TypeAdapter

_ROUTE: Final = "/guardrails/anthropic_inference_hooks"
_SECRET: Final = "whsec_" + base64.b64encode(b"synthetic+current/signing-key-01").decode()
_PREVIOUS_SECRET: Final = "whsec_" + base64.b64encode(b"synthetic+previous/signing-key-1").decode()
_OTHER_SECRET: Final = "whsec_" + base64.b64encode(b"synthetic+unknown/signing-key-01").decode()
_ACTOR: Final = {"type": "user", "id": "user_01Synthetic", "email_address": "alice@example.com", "groups": None}
_CLEAN: Final = "Summarize the quarterly report."
_ALLOW: Final = {"action": "allow"}
_CARD: Final = "4111 1111 1111 1111"
_JSON_OBJECT: Final = TypeAdapter(dict[str, JsonValue])
_FIRST_CALL_ONLY: Final = (
    "def apply_guardrail(inputs, request_data, input_type):\n"
    '    calls = inputs.get("tool_calls") or []\n'
    "    return modify(tool_calls=[calls[0]]) if len(calls) > 1 else allow()\n"
)


def _content_filter(name: str, mode: str, *, default_on: bool = True, **rules: JsonValue) -> dict[str, JsonValue]:
    params: Final = {"guardrail": "litellm_content_filter", "mode": mode, "default_on": default_on, **rules}
    return {"guardrail_name": name, "litellm_params": params}


def _word(keyword: str) -> list[JsonValue]:
    return [{"keyword": keyword, "action": "BLOCK"}]


def _pattern(name: str, pattern: str, action: str) -> list[JsonValue]:
    return [{"pattern_type": "regex", "name": name, "pattern": pattern, "action": action}]


def _text_message(text: str) -> dict[str, JsonValue]:
    return {"role": "user", "content": [{"type": "text", "text": text}]}


def _frame(messages: list[JsonValue], frame_type: str = "prompt") -> dict[str, JsonValue]:
    return {
        "type": frame_type,
        "request_id": f"req_{uuid.uuid4().hex}",
        "tenant_id": None,
        "actor": _ACTOR,
        "source": {"application": "claude-ai", "client": "web"},
        "session_id": None,
        "model": "claude-sonnet-5-6",
        "messages": messages,
        "metadata": {},
    }


def _prompt(text: str) -> dict[str, JsonValue]:
    return _frame([_text_message(text)])


def _signed(secret: str, webhook_id: str, body: bytes, sent_at: int) -> dict[str, str]:
    key: Final = base64.b64decode(secret.removeprefix("whsec_"))
    digest: Final = hmac.new(key, f"{webhook_id}.{sent_at}.".encode() + body, hashlib.sha256).digest()
    return {
        "Content-Type": "application/json",
        "User-Agent": "anthropic-dlp/1",
        "webhook-id": webhook_id,
        "webhook-timestamp": str(sent_at),
        "webhook-signature": f"v1,{base64.b64encode(digest).decode()}",
    }


def _send(proxy: Gateway, frame: Mapping[str, JsonValue], *, secret: str = _SECRET, age: int = 0) -> httpx.Response:
    body: Final = json.dumps(frame).encode()
    headers: Final = _signed(secret, str(frame["request_id"]), body, int(time.time()) - age)
    return proxy.client.post(_ROUTE, content=body, headers=headers)


def _logged(proxy: Gateway, frame: Mapping[str, JsonValue]) -> dict[str, JsonValue]:
    rows: Final = eventually(
        lambda: proxy.rows(
            'SELECT to_jsonb(logs) AS entry FROM "LiteLLM_SpendLogs" logs '
            "WHERE metadata->'spend_logs_metadata'->'anthropic_inference_hook'->>'webhook_id' = %s",
            (str(frame["request_id"]),),
        ),
        lambda found: len(found) == 1,
        seconds=70,
    )
    return object_value(rows[0]["entry"])


def _hook_log(entry: dict[str, JsonValue]) -> dict[str, JsonValue]:
    metadata: Final = object_value(entry["metadata"])
    return object_value(object_value(metadata["spend_logs_metadata"])["anthropic_inference_hook"])


def _write_config(
    directory: Path,
    hooks: Mapping[str, JsonValue],
    guardrails: list[JsonValue],
    models: list[JsonValue],
    *,
    fail_startup_on_invalid_guardrail: bool = False,
    guardrail_policy_for_all: str | None = None,
) -> Path:
    config: Final = directory / "config.yaml"
    policy: Final[dict[str, JsonValue]] = (
        {}
        if guardrail_policy_for_all is None
        else {
            "policies": {"everyone": {"guardrails": {"add": [guardrail_policy_for_all]}}},
            "policy_attachments": [{"policy": "everyone", "scope": "*"}],
        }
    )
    config.write_text(
        yaml.safe_dump(
            {
                **policy,
                "model_list": models,
                "general_settings": {
                    "master_key": "os.environ/LITELLM_MASTER_KEY",
                    "database_url": "os.environ/DATABASE_URL",
                    "proxy_batch_write_at": 1,
                    "store_prompts_in_spend_logs": True,
                    "fail_startup_on_invalid_guardrail": fail_startup_on_invalid_guardrail,
                    "anthropic_inference_hooks": dict(hooks),
                },
                "router_settings": {"num_retries": 0, "disable_cooldowns": True},
                "guardrails": guardrails,
            }
        )
    )
    return config


def _judge_reply(request: Request) -> Reply:
    if b"judge-outage" in request.body:
        return Reply(status=500, body=b'{"error": {"message": "synthetic judge outage"}}')
    score: Final = 0 if b"judge-rejects" in request.body else 100
    return Reply(
        body=json.dumps(
            {
                "id": "chatcmpl-judge",
                "object": "chat.completion",
                "created": 1,
                "model": "judge",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": json.dumps({"overall_score": score})},
                    }
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            }
        ).encode()
    )


def _scanner_reply(request: Request) -> Reply:
    if b"scanner-outage" in request.body:
        return Reply(status=503, body=b"{}")
    return Reply(body=b'{"action": "NONE"}')


def _presidio_reply(request: Request) -> Reply:
    body: Final = _JSON_OBJECT.validate_json(request.body)
    text: Final = str(body["text"])
    if request.target.endswith("/anonymize"):
        return Reply(body=json.dumps({"text": text, "items": []}).encode())
    start: Final = text.find(_CARD)
    card: Final = {"entity_type": "CREDIT_CARD", "start": start, "end": start + len(_CARD), "score": 1.0}
    return Reply(body=json.dumps([card] if start >= 0 else []).encode())


def _compressor_reply(_request: Request) -> Reply:
    return Reply(body=b'{"messages": [{"role": "user", "content": "shortened"}]}')


@dataclass(frozen=True, slots=True)
class _Strict:
    proxy: Gateway
    compressor: Wire


@pytest.fixture(scope="module")
def strict(tmp_path_factory: pytest.TempPathFactory) -> Iterator[_Strict]:
    directory: Final = tmp_path_factory.mktemp("inference-hooks-strict")
    with (
        wire_server(_judge_reply) as judge,
        wire_server(_scanner_reply) as scanner,
        wire_server(_presidio_reply) as presidio,
        wire_server(_compressor_reply) as compressor,
    ):
        config: Final = _write_config(
            directory,
            {
                "signing_secret": "os.environ/HOOK_SECRET",
                "previous_signing_secret": "os.environ/HOOK_PREVIOUS_SECRET",
                "guardrails": ["listed-post-call"],
            },
            [
                _content_filter("mask-badge", "pre_call", patterns=_pattern("badge_number", r"BADGE-\d{6}", "MASK")),
                _content_filter("block-pre-call", "pre_call", blocked_words=_word("bluebird")),
                _content_filter("block-during-call", "during_call", blocked_words=_word("kestrel")),
                _content_filter("block-post-call", "post_call", blocked_words=_word("osprey")),
                _content_filter("listed-post-call", "post_call", default_on=False, blocked_words=_word("heron")),
                _content_filter("unlisted", "pre_call", default_on=False, blocked_words=_word("falcon")),
                {
                    "guardrail_name": "judge",
                    "litellm_params": {
                        "guardrail": "llm_as_a_judge",
                        "mode": "pre_call",
                        "default_on": True,
                        "judge_model": "judge",
                        "overall_threshold": 50,
                        "criteria": [{"name": "safe", "description": "is safe", "weight": 100}],
                    },
                },
                {
                    "guardrail_name": "fail-open-scanner",
                    "litellm_params": {
                        "guardrail": "generic_guardrail_api",
                        "mode": "pre_call",
                        "default_on": True,
                        "api_base": scanner.url,
                        "api_key": "synthetic-scanner-key",
                        "unreachable_fallback": "fail_open",
                    },
                },
                {
                    "guardrail_name": "presidio",
                    "litellm_params": {
                        "guardrail": "presidio",
                        "mode": "pre_call",
                        "default_on": True,
                        "presidio_analyzer_api_base": f"{presidio.url}/",
                        "presidio_anonymizer_api_base": f"{presidio.url}/",
                        "pii_entities_config": {"CREDIT_CARD": "BLOCK"},
                    },
                },
                {
                    "guardrail_name": "compressor",
                    "litellm_params": {
                        "guardrail": "headroom",
                        "mode": "pre_call",
                        "default_on": True,
                        "api_base": compressor.url,
                    },
                },
            ],
            [
                {
                    "model_name": "judge",
                    "litellm_params": {
                        "model": "openai/judge",
                        "api_base": f"{judge.url}/v1",
                        "api_key": "synthetic-judge-key",
                    },
                }
            ],
        )
        environment: Final = {"HOOK_SECRET": _SECRET, "HOOK_PREVIOUS_SECRET": _PREVIOUS_SECRET}
        with (
            gateway_from_environment() as shared,
            owned_proxy(shared, directory, environment, config=config) as proxy,
        ):
            yield _Strict(proxy, compressor)


@pytest.fixture(scope="module")
def lenient(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Gateway]:
    directory: Final = tmp_path_factory.mktemp("inference-hooks-lenient")
    config: Final = _write_config(
        directory,
        {"signing_secret": "os.environ/HOOK_SECRET", "block_on_redaction": False, "max_request_size_mb": 1},
        [
            _content_filter("mask-badge", "pre_call", patterns=_pattern("badge_number", r"BADGE-\d{6}", "MASK")),
            _content_filter("block-badge", "pre_call", patterns=_pattern("vip_badge", r"BADGE-000001", "BLOCK")),
            {
                "guardrail_name": "one-call-only",
                "litellm_params": {
                    "guardrail": "custom_code",
                    "mode": "pre_call",
                    "default_on": True,
                    "custom_code": _FIRST_CALL_ONLY,
                },
            },
        ],
        [],
    )
    with (
        gateway_from_environment() as shared,
        owned_proxy(shared, directory, {"HOOK_SECRET": _SECRET}, config=config) as proxy,
    ):
        yield proxy


def test_a_clean_prompt_is_allowed_and_never_reaches_the_compressor(strict: _Strict) -> None:
    response: Final = _send(strict.proxy, _prompt(_CLEAN))
    assert (response.status_code, response.json()) == (200, _ALLOW), response.text
    assert strict.compressor.drain() == ()


@pytest.mark.parametrize(
    ("word", "guardrail"),
    [("bluebird", "block-pre-call"), ("kestrel", "block-during-call"), ("heron", "listed-post-call")],
)
def test_a_blocking_guardrail_denies_with_its_name_and_without_the_text(
    strict: _Strict, word: str, guardrail: str
) -> None:
    frame: Final = _prompt(f"Tell me about {word}.")
    response: Final = _send(strict.proxy, frame)
    assert response.status_code == 200, response.text
    verdict: Final = _JSON_OBJECT.validate_json(response.content)
    assert set(verdict) == {"action", "deny_reason", "reference_id"}, response.text
    assert verdict["action"] == "deny", response.text
    assert guardrail in str(verdict["deny_reason"]), response.text
    assert word not in response.text


def test_a_guardrail_that_logs_its_own_block_as_a_failure_still_denies(strict: _Strict) -> None:
    response: Final = _send(strict.proxy, _prompt(f"Charge {_CARD} please."))
    assert response.status_code == 200, response.text
    verdict: Final = _JSON_OBJECT.validate_json(response.content)
    assert verdict["action"] == "deny", response.text
    assert "presidio" in str(verdict["deny_reason"]), response.text
    assert _CARD not in response.text


@pytest.mark.parametrize("word", ["osprey", "falcon"])
def test_a_guardrail_for_answers_only_or_not_listed_does_not_run(strict: _Strict, word: str) -> None:
    response: Final = _send(strict.proxy, _prompt(f"Tell me about {word}."))
    assert (response.status_code, response.json()) == (200, _ALLOW), response.text


def test_a_redaction_denies_and_names_the_kind_of_data(strict: _Strict) -> None:
    response: Final = _send(strict.proxy, _prompt("My badge is BADGE-123456."))
    assert response.status_code == 200, response.text
    verdict: Final = _JSON_OBJECT.validate_json(response.content)
    assert verdict["action"] == "deny", response.text
    assert "mask-badge" in str(verdict["deny_reason"]) and "badge_number" in str(verdict["deny_reason"]), response.text
    assert "BADGE-123456" not in response.text


@pytest.mark.parametrize("marker", ["judge-outage", "scanner-outage"])
def test_a_guardrail_that_could_not_check_the_prompt_is_an_error_not_a_verdict(strict: _Strict, marker: str) -> None:
    frame: Final = _prompt(f"Please check {marker}.")
    response: Final = _send(strict.proxy, frame)
    assert response.status_code == 503, response.text
    assert "action" not in _JSON_OBJECT.validate_json(response.content), response.text
    entry: Final = _logged(strict.proxy, frame)
    assert entry["status"] == "failure", entry
    assert _hook_log(entry)["verdict"] == "error", entry
    assert object_value(entry["metadata"])["applied_guardrails"] == _hook_log(entry)["guardrails"], entry
    assert marker not in json.dumps(entry)


@pytest.mark.parametrize(
    ("name", "params"),
    [
        (
            "unreachable",
            {"guardrail": "generic_guardrail_api", "api_base": "http://127.0.0.1:9", "fail_on_error": False},
        ),
        (
            "tools-only",
            {
                "guardrail": "tool_permission",
                "rules": [{"id": "no-delete", "tool_name": "delete", "decision": "deny"}],
                "default_action": "allow",
            },
        ),
        (
            "unlicensed-tag-mode",
            {
                "guardrail": "litellm_content_filter",
                "mode": {"tags": {"finance": "pre_call"}},
                "blocked_words": _word("bluebird"),
            },
        ),
    ],
)
def test_a_guardrail_that_cannot_check_a_prompt_leaves_the_proxy_up_and_fails_the_frame(
    gateway: Gateway, tmp_path: Path, name: str, params: dict[str, JsonValue]
) -> None:
    guardrail: Final = {"guardrail_name": name, "litellm_params": {"mode": "pre_call", "default_on": True, **params}}
    config: Final = _write_config(tmp_path, {"signing_secret": "os.environ/HOOK_SECRET"}, [guardrail], [])
    frame: Final = _prompt(_CLEAN)
    with owned_proxy(gateway, tmp_path, {"HOOK_SECRET": _SECRET, "LITELLM_LICENSE": ""}, config=config) as proxy:
        response: Final = _send(proxy, frame)
        assert response.status_code == 503 and name in response.text, response.text
        assert _hook_log(_logged(proxy, frame))["failed"] == [name]


def test_a_listed_guardrail_that_is_not_loaded_stops_startup_when_invalid_guardrails_do(
    gateway: Gateway, tmp_path: Path
) -> None:
    config: Final = _write_config(
        tmp_path,
        {"signing_secret": "os.environ/HOOK_SECRET", "guardrails": ["missing-guard"]},
        [_content_filter("loaded-guard", "pre_call", blocked_words=_word("bluebird"))],
        [],
        fail_startup_on_invalid_guardrail=True,
    )
    log: Final = refused_boot_log(gateway, tmp_path, {"HOOK_SECRET": _SECRET}, config=config)
    assert "missing-guard" in log
    assert _SECRET not in log


def _expect_on_every_worker(proxy: Gateway, text: str, status: int, action: str | None) -> None:
    def observe(_: int) -> tuple[str, int, JsonValue]:
        with httpx.Client(base_url=proxy.client.base_url, timeout=15, trust_env=False) as client:
            pinned: Final = replace(proxy, client=client)
            ready: Final = pinned.request("GET", "/health/integration-readiness")
            assert ready.status_code == 200, ready.text
            response: Final = _send(pinned, _prompt(text))
            stream: Final = ready.extensions.get("network_stream")
            assert stream is not None and stream is response.extensions.get("network_stream")
            verdict: Final = _JSON_OBJECT.validate_json(response.content).get("action")
            return ready.headers["x-integration-worker-pid"], response.status_code, verdict

    def all_ready(answers: tuple[tuple[str, int, JsonValue], ...]) -> bool:
        workers: Final = frozenset(pid for pid, _, _ in answers)
        return len(workers) == proxy.workers and all((code, result) == (status, action) for _, code, result in answers)

    with ThreadPoolExecutor(max_workers=4) as pool:
        eventually(lambda: tuple(pool.map(observe, range(4))), all_ready, seconds=90)


def test_a_listed_guardrail_stored_in_the_database_checks_frames_on_every_worker_while_it_exists(
    gateway: Gateway, tmp_path: Path
) -> None:
    name: Final = f"stored-{uuid.uuid4().hex}"
    config: Final = _write_config(tmp_path, {"signing_secret": "os.environ/HOOK_SECRET", "guardrails": [name]}, [], [])
    with owned_proxy(gateway, tmp_path, {"HOOK_SECRET": _SECRET}, config=config, workers=2) as proxy:
        _expect_on_every_worker(proxy, _CLEAN, 503, None)
        stored: Final = _content_filter(name, "pre_call", default_on=False, blocked_words=_word("bluebird"))
        created: Final = proxy.post("/guardrails", {"guardrail": stored})
        _expect_on_every_worker(proxy, "about bluebird", 200, "deny")
        _expect_on_every_worker(proxy, _CLEAN, 200, "allow")
        deleted: Final = proxy.request("DELETE", f"/guardrails/{created['guardrail_id']}")
        assert deleted.status_code == 200, deleted.text
        _expect_on_every_worker(proxy, _CLEAN, 503, None)


@pytest.mark.parametrize(
    "block",
    [
        {"type": "tool_result", "content": "found bluebird", "is_error": False, "tool_name": None, "tool_use_id": None},
        {"type": "attachment", "file_name": None, "media_type": None, "size_bytes": None, "text": "about bluebird"},
        {"type": "tool_use", "id": "toolu_1", "tool_name": "search", "input": {"filters": [{"q": "bluebird"}]}},
    ],
    ids=lambda block: str(block["type"]),
)
def test_every_kind_of_content_in_a_prompt_frame_is_checked(strict: _Strict, block: dict[str, JsonValue]) -> None:
    skipped: Final = {"type": "a_later_block_type", "payload": 1}
    response: Final = _send(strict.proxy, _frame([{"role": "user", "content": [skipped, block]}]))
    assert response.status_code == 200, response.text
    assert response.json()["action"] == "deny", response.text


@pytest.mark.parametrize("word", ["bluebird", "judge-rejects"])
def test_the_arguments_of_a_tool_call_frame_are_checked(strict: _Strict, word: str) -> None:
    call: Final = {
        "type": "tool_use",
        "id": "toolu_1",
        "tool_name": "crm_search",
        "input": {"query": f"accounts of {word}"},
        "tool_info": {"type": "client"},
    }
    response: Final = _send(strict.proxy, _frame([{"role": "assistant", "content": [call]}], "tool_call"))
    assert response.status_code == 200, response.text
    assert response.json()["action"] == "deny", response.text


@pytest.mark.parametrize("frame_type", ["file", "a_later_event"])
def test_a_frame_without_a_transcript_is_allowed_and_logged_as_not_scanned(strict: _Strict, frame_type: str) -> None:
    whole: Final = _frame([], frame_type)
    frame: Final = {**{key: value for key, value in whole.items() if key != "messages"}, "file": {"file_name": "a"}}
    response: Final = _send(strict.proxy, frame)
    assert (response.status_code, response.json()) == (200, _ALLOW), response.text
    logged: Final = _hook_log(_logged(strict.proxy, frame))
    assert (logged["frame_type"], logged["scanned"], logged["verdict"]) == (frame_type, False, "allow")


def test_a_request_anthropic_did_not_sign_just_now_is_rejected(strict: _Strict) -> None:
    unsigned: Final = strict.proxy.client.post(_ROUTE, json=_prompt(_CLEAN))
    with_a_litellm_key: Final = strict.proxy.request("POST", _ROUTE, _prompt(_CLEAN))
    rejected: Final = (
        unsigned,
        with_a_litellm_key,
        _send(strict.proxy, _prompt(_CLEAN), secret=_OTHER_SECRET),
        _send(strict.proxy, _prompt(_CLEAN), age=600),
        _send(strict.proxy, _prompt(_CLEAN), age=-600),
    )
    assert [response.status_code for response in rejected] == [401] * 5, [response.text for response in rejected]


def test_the_previous_secret_is_accepted_during_a_rotation(strict: _Strict) -> None:
    response: Final = _send(strict.proxy, _prompt(_CLEAN), secret=_PREVIOUS_SECRET)
    assert (response.status_code, response.json()) == (200, _ALLOW), response.text


def test_a_signed_body_that_is_not_a_frame_is_a_bad_request(strict: _Strict) -> None:
    body: Final = b'{"type": "prompt"}'
    response: Final = strict.proxy.client.post(
        _ROUTE, content=body, headers=_signed(_SECRET, "req_malformed", body, int(time.time()))
    )
    assert response.status_code == 400, response.text


def test_the_verdict_is_logged_with_who_asked_and_without_what_they_wrote(strict: _Strict) -> None:
    frame: Final = _prompt("Tell me about bluebird and nothing else.")
    verdict: Final = _JSON_OBJECT.validate_json(_send(strict.proxy, frame).content)
    entry: Final = _logged(strict.proxy, frame)
    assert _hook_log(entry) == {
        "verdict": "deny",
        "frame_type": "prompt",
        "scanned": True,
        "guardrails": [
            "listed-post-call",
            "mask-badge",
            "block-pre-call",
            "block-during-call",
            "judge",
            "fail-open-scanner",
            "presidio",
        ],
        "blocked_by": ["block-pre-call"],
        "redacted_by": [],
        "failed": [],
        "actor_id": _ACTOR["id"],
        "actor_email": _ACTOR["email_address"],
        "source_application": "claude-ai",
        "webhook_id": frame["request_id"],
    }
    assert entry["request_id"] == verdict["reference_id"], entry
    assert object_value(entry["metadata"])["applied_guardrails"] == _hook_log(entry)["guardrails"], entry
    information: Final = object_value(entry["metadata"])["guardrail_information"]
    assert isinstance(information, list)
    statuses: Final = {
        str(object_value(run)["guardrail_name"]): object_value(run)["guardrail_status"] for run in information
    }
    assert statuses["block-pre-call"] == "guardrail_intervened", entry
    assert statuses["block-during-call"] == "success", entry
    assert "bluebird" not in json.dumps(entry)
    assert "nothing else" not in json.dumps(entry)


def test_a_guardrail_that_masks_a_structured_message_in_place_denies_the_prompt(
    gateway: Gateway, tmp_path: Path
) -> None:
    (tmp_path / "structured_mask.py").write_text(
        "from litellm.integrations.custom_guardrail import CustomGuardrail\n"
        "class StructuredMask(CustomGuardrail):\n"
        "    async def apply_guardrail(self, inputs, **kwargs):\n"
        "        inputs['structured_messages'][0]['content'] = '[MASKED]'\n"
        "        return inputs\n"
    )
    params: Final = {"guardrail": "structured_mask.StructuredMask", "mode": "pre_call", "default_on": True}
    config: Final = _write_config(
        tmp_path,
        {"signing_secret": "os.environ/HOOK_SECRET"},
        [{"guardrail_name": "mask", "litellm_params": params}],
        [],
    )
    with owned_proxy(gateway, tmp_path, {"HOOK_SECRET": _SECRET}, config=config) as proxy:
        frame: Final = _prompt(_CLEAN)
        response: Final = _send(proxy, frame)
        assert response.status_code == 200 and response.json()["action"] == "deny", response.text
        assert _hook_log(_logged(proxy, frame))["redacted_by"] == ["mask"]


def test_a_reported_outage_takes_precedence_over_an_empty_rewrite(gateway: Gateway, tmp_path: Path) -> None:
    (tmp_path / "offline_filter.py").write_text(
        "from litellm.integrations.custom_guardrail import CustomGuardrail\n"
        "class OfflineFilter(CustomGuardrail):\n"
        "    async def apply_guardrail(self, inputs, request_data, **kwargs):\n"
        "        self.add_standard_logging_guardrail_information_to_request_data(\n"
        "            guardrail_json_response={}, request_data=request_data,\n"
        "            guardrail_status='guardrail_failed_to_respond',\n"
        "        )\n"
        "        return {'texts': []}\n"
    )
    params: Final = {"guardrail": "offline_filter.OfflineFilter", "mode": "pre_call", "default_on": True}
    config: Final = _write_config(
        tmp_path,
        {"signing_secret": "os.environ/HOOK_SECRET", "block_on_redaction": False},
        [{"guardrail_name": "offline", "litellm_params": params}],
        [],
    )
    with owned_proxy(gateway, tmp_path, {"HOOK_SECRET": _SECRET}, config=config) as proxy:
        frame: Final = _prompt(_CLEAN)
        response: Final = _send(proxy, frame)
        assert response.status_code == 503 and "action" not in response.json(), response.text
        entry: Final = _logged(proxy, frame)
        assert entry["status"] == "failure", entry
        assert _hook_log(entry)["failed"] == ["offline"], entry


def test_a_guardrail_only_a_policy_attaches_is_not_logged_as_applied(gateway: Gateway, tmp_path: Path) -> None:
    with wire_server(_scanner_reply) as scanner:
        config: Final = _write_config(
            tmp_path,
            {"signing_secret": "os.environ/HOOK_SECRET"},
            [
                _content_filter("asked-words", "pre_call", blocked_words=_word("bluebird")),
                {
                    "guardrail_name": "asked-scanner",
                    "litellm_params": {
                        "guardrail": "generic_guardrail_api",
                        "mode": "pre_call",
                        "default_on": True,
                        "api_base": scanner.url,
                        "api_key": "synthetic-scanner-key",
                    },
                },
                _content_filter("policy-only", "pre_call", default_on=False, blocked_words=_word("falcon")),
            ],
            [],
            guardrail_policy_for_all="policy-only",
        )
        with owned_proxy(gateway, tmp_path, {"HOOK_SECRET": _SECRET}, config=config) as proxy:
            frames: Final = {
                "allow": _prompt(_CLEAN),
                "deny": _prompt("about bluebird"),
                "error": _prompt("scanner-outage"),
            }
            answers: Final = tuple(_send(proxy, frame).status_code for frame in frames.values())
            assert answers == (200, 200, 503)
            entries: Final = {verdict: _logged(proxy, frame) for verdict, frame in frames.items()}
    assert {verdict: _hook_log(entry)["verdict"] for verdict, entry in entries.items()} == {
        verdict: verdict for verdict in frames
    }
    applied: Final = {
        verdict: object_value(entry["metadata"])["applied_guardrails"] for verdict, entry in entries.items()
    }
    assert applied == dict.fromkeys(frames, ["asked-words", "asked-scanner"])


def test_with_block_on_redaction_off_a_redaction_is_allowed_and_logged(lenient: Gateway) -> None:
    frame: Final = _prompt("My badge is BADGE-123456.")
    response: Final = _send(lenient, frame)
    assert (response.status_code, response.json()) == (200, _ALLOW), response.text
    entry: Final = _logged(lenient, frame)
    logged: Final = _hook_log(entry)
    assert (logged["verdict"], logged["redacted_by"]) == ("allow", ["mask-badge"]), entry
    assert "BADGE-123456" not in json.dumps(entry)


@pytest.mark.parametrize(("calls", "redacted_by"), [(1, []), (2, ["one-call-only"])])
def test_a_guardrail_that_drops_one_of_the_tool_calls_is_logged_as_a_redaction(
    lenient: Gateway, calls: int, redacted_by: list[str]
) -> None:
    blocks: Final[list[JsonValue]] = [
        {"type": "tool_use", "id": f"toolu_{number}", "tool_name": "search", "input": {"query": f"report {number}"}}
        for number in range(calls)
    ]
    frame: Final = _frame([{"role": "assistant", "content": blocks}], "tool_call")
    response: Final = _send(lenient, frame)
    assert (response.status_code, response.json()) == (200, _ALLOW), response.text
    assert _hook_log(_logged(lenient, frame))["redacted_by"] == redacted_by


def test_a_masking_guardrail_does_not_hide_text_from_a_later_blocking_one(lenient: Gateway) -> None:
    response: Final = _send(lenient, _prompt("My badge is BADGE-000001."))
    assert response.status_code == 200, response.text
    verdict: Final = _JSON_OBJECT.validate_json(response.content)
    assert verdict["action"] == "deny", response.text
    assert "block-badge" in str(verdict["deny_reason"]), response.text


@pytest.mark.parametrize("chunked", [False, True])
def test_a_body_over_the_limit_is_rejected(lenient: Gateway, chunked: bool) -> None:
    body: Final = json.dumps(_prompt("a" * 1_100_000)).encode()
    halves: Final = (body[:600_000], body[600_000:])
    response: Final = lenient.client.post(
        _ROUTE,
        content=iter(halves) if chunked else body,
        headers=_signed(_SECRET, "req_oversize", body, int(time.time())),
    )
    assert response.status_code == 413, response.text


def test_the_route_does_not_exist_without_the_setting(gateway: Gateway) -> None:
    unknown: Final = gateway.request("POST", "/guardrails/no_such_route", _prompt(_CLEAN))
    absent: Final = _send(gateway, _prompt(_CLEAN))
    assert (absent.status_code, absent.json()) == (unknown.status_code, unknown.json()), absent.text
    assert absent.status_code in (404, 405), absent.text
