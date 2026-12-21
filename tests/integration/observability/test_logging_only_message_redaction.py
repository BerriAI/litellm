from __future__ import annotations

import json
import re
import uuid
from pathlib import Path
from typing import Final

import pytest
import yaml
from _logging_only_scope_support import (
    JSON_OBJECT,
    ClientKind,
    Endpoint,
    _call_client,
    _content_filter_configuration,
    _guardrail_entries,
    _model_armor_configuration,
    _provider_response,
    wire_server,
)
from integration._support.client import Gateway, eventually, object_value
from integration._support.database import read_rows
from integration._support.openai_wire import answering_model_discovery, chat_reply
from integration._support.otlp_sink import AuditConfigWriter, Span, SpanSinks, recorded_spans
from integration._support.process import owned_proxy, owned_proxy_process
from integration._support.upstream import delete_scenario, register_scenario
from integration._support.wire import Reply, Request

pytestmark: Final = pytest.mark.shares_worker_state

REDACTED: Final = "redacted-by-litellm"
CALL_TEXT: Final = re.compile(r"(?:prompt|reply)-[0-9a-f]{32}")
MATCH_FOUND: Final = (
    b'{"sanitizationResult":{"filterMatchState":"MATCH_FOUND",'
    b'"filterResults":{"rai":{"raiFilterResult":{"matchState":"MATCH_FOUND"}}}}}'
)


def _token(_: Request) -> Reply:
    return Reply(body=b'{"access_token":"synthetic-model-armor-token","expires_in":3600,"token_type":"Bearer"}')


def _logging_only_configuration(path: Path, *, turn_off_message_logging: bool) -> Path:
    config: Final = yaml.safe_load(path.read_text())
    config["litellm_settings"]["turn_off_message_logging"] = turn_off_message_logging
    config["general_settings"]["store_prompts_in_spend_logs"] = True
    del config["guardrails"][0]["litellm_params"]["logging_only_scope"]
    path.write_text(yaml.safe_dump(config))
    return path


def _model_armor_logging_only_configuration(
    tmp_path: Path, identity: str, armor_url: str, token_url: str, *, turn_off_message_logging: bool
) -> Path:
    return _logging_only_configuration(
        _model_armor_configuration(tmp_path, identity, armor_url, token_url, "input"),
        turn_off_message_logging=turn_off_message_logging,
    )


@pytest.mark.parametrize(
    ("endpoint", "stream", "client_kind"),
    (
        pytest.param("chat", False, "openai_sync", id="complete"),
        pytest.param("chat", True, "openai_sync", id="stream"),
        pytest.param("messages", False, "anthropic_sync", id="messages-complete"),
        pytest.param("messages", True, "anthropic_sync", id="messages-stream"),
        pytest.param("responses", False, "openai_sync", id="responses-complete"),
        pytest.param("responses", True, "openai_sync", id="responses-stream"),
    ),
)
def test_logging_only_model_armor_scans_real_call_when_message_logging_is_off(
    gateway: Gateway, tmp_path: Path, endpoint: Endpoint, stream: bool, client_kind: ClientKind
) -> None:
    identity: Final = f"logging-only-redacted-{uuid.uuid4().hex}"
    prompt: Final = f"synthetic redacted scan prompt {identity}"
    reply: Final = f"synthetic redacted scan reply {identity}"
    upstream_handle: Final = register_scenario(identity, _provider_response(endpoint, identity, reply, stream))
    try:
        with gateway.scenario() as scenario:
            model: Final = scenario.model(
                model={
                    "chat": "openai/gpt-4o-mini",
                    "messages": "anthropic/claude-haiku-5-5",
                    "responses": "openai/gpt-5.4-mini",
                }[endpoint],
                api_base=upstream_handle.api_base() if endpoint == "messages" else f"{upstream_handle.api_base()}/v1",
                api_key="synthetic-provider-key",
            )
            with (
                wire_server(_token, policy_edge=False) as token_edge,
                wire_server(lambda _: Reply(body=MATCH_FOUND)) as armor_edge,
            ):
                config: Final = _model_armor_logging_only_configuration(
                    tmp_path, identity, armor_edge.url, token_edge.url + "/token", turn_off_message_logging=True
                )
                with owned_proxy(gateway, tmp_path, {}, config=config, workers=1) as candidate:
                    result: Final = _call_client(client_kind, endpoint, candidate, model, prompt, stream, identity)
                    assert (result.status, result.text) == (200, reply), result
                    eventually(lambda: armor_edge.received.qsize(), lambda count: count >= 2, seconds=30)
                    scanned: Final = tuple(JSON_OBJECT.validate_json(call.body) for call in armor_edge.drain())
                    assert sorted(scanned, key=json.dumps) == sorted(
                        ({"userPromptData": {"text": prompt}}, {"modelResponseData": {"text": reply}}), key=json.dumps
                    ), scanned
                    rows: Final = eventually(
                        lambda: read_rows(
                            'SELECT metadata, messages, response FROM "LiteLLM_SpendLogs" WHERE model_group=%s',
                            (model,),
                        ),
                        lambda values: len(values) == 1,
                        seconds=70,
                    )
                    row: Final = object_value(rows[0])
                    verdicts: Final = tuple(
                        (entry["guardrail_name"], entry["guardrail_mode"], entry["guardrail_status"])
                        for entry in _guardrail_entries(row)
                    )
                    assert verdicts == ((identity, "logging_only", "guardrail_flagged"),) * 2, row
                    stored: Final = json.dumps(row)
                    assert REDACTED in json.dumps(row["response"]), row
                    assert prompt not in stored and reply not in stored, row
    finally:
        delete_scenario(upstream_handle)


def _with_post_call_twin(path: Path) -> Path:
    config: Final = yaml.safe_load(path.read_text())
    logging_only: Final = config["guardrails"][0]
    config["guardrails"].append(
        {
            "guardrail_name": f"{logging_only['guardrail_name']}-post-call",
            "litellm_params": {**logging_only["litellm_params"], "mode": "post_call"},
        }
    )
    path.write_text(yaml.safe_dump(config))
    return path


def test_a_passing_logging_only_content_filter_verdict_is_redacted_like_its_post_call_twin(
    gateway: Gateway, tmp_path: Path
) -> None:
    identity: Final = f"logging-only-redacted-pass-{uuid.uuid4().hex}"
    prompt: Final = f"synthetic passing prompt {identity}"
    reply: Final = f"synthetic passing reply {identity}"
    upstream_handle: Final = register_scenario(identity, _provider_response("chat", identity, reply, False))
    try:
        with gateway.scenario() as scenario:
            model: Final = scenario.model(
                model="openai/gpt-4o-mini",
                api_base=f"{upstream_handle.api_base()}/v1",
                api_key="synthetic-provider-key",
            )
            config: Final = _with_post_call_twin(
                _logging_only_configuration(
                    _content_filter_configuration(tmp_path, identity, "input", f"absent-{identity}"),
                    turn_off_message_logging=True,
                )
            )
            with owned_proxy(gateway, tmp_path, {}, config=config, workers=1) as candidate:
                result: Final = _call_client("openai_sync", "chat", candidate, model, prompt, False, identity)
                assert (result.status, result.text) == (200, reply), result
                rows: Final = eventually(
                    lambda: read_rows(
                        'SELECT metadata, messages, response FROM "LiteLLM_SpendLogs" WHERE model_group=%s', (model,)
                    ),
                    lambda values: len(values) == 1,
                    seconds=70,
                )
                row: Final = object_value(rows[0])
                entries: Final = _guardrail_entries(row)
                post_call: Final = tuple(e["guardrail_response"] for e in entries if e["guardrail_mode"] == "post_call")
                logging_only: Final = tuple(
                    e["guardrail_response"] for e in entries if e["guardrail_mode"] == "logging_only"
                )
                assert len(post_call) == 1 and logging_only == post_call * 2, entries
                assert {entry["guardrail_status"] for entry in entries} == {"success"}, entries
                stored: Final = json.dumps(row)
                assert prompt not in stored and reply not in stored, row
    finally:
        delete_scenario(upstream_handle)


def test_the_message_redaction_header_also_sends_logging_only_model_armor_the_real_call(
    gateway: Gateway, tmp_path: Path
) -> None:
    identity: Final = f"logging-only-header-redacted-{uuid.uuid4().hex}"
    prompt: Final = f"synthetic header redacted prompt {identity}"
    reply: Final = f"synthetic header redacted reply {identity}"
    upstream_handle: Final = register_scenario(identity, _provider_response("chat", identity, reply, False))
    try:
        with gateway.scenario() as scenario:
            model: Final = scenario.model(
                model="openai/gpt-4o-mini",
                api_base=f"{upstream_handle.api_base()}/v1",
                api_key="synthetic-provider-key",
            )
            with (
                wire_server(_token, policy_edge=False) as token_edge,
                wire_server(lambda _: Reply(body=MATCH_FOUND)) as armor_edge,
            ):
                config: Final = _model_armor_logging_only_configuration(
                    tmp_path, identity, armor_edge.url, token_edge.url + "/token", turn_off_message_logging=False
                )
                with owned_proxy(gateway, tmp_path, {}, config=config, workers=1) as candidate:
                    response: Final = candidate.request(
                        "POST",
                        "/v1/chat/completions",
                        {"model": model, "messages": [{"role": "user", "content": prompt}]},
                        headers={"x-litellm-enable-message-redaction": "true"},
                    )
                    assert response.status_code == 200, response.text
                    eventually(lambda: armor_edge.received.qsize(), lambda count: count >= 2, seconds=30)
                    scanned: Final = tuple(JSON_OBJECT.validate_json(call.body) for call in armor_edge.drain())
                    assert sorted(scanned, key=json.dumps) == sorted(
                        ({"userPromptData": {"text": prompt}}, {"modelResponseData": {"text": reply}}), key=json.dumps
                    ), scanned
                    rows: Final = eventually(
                        lambda: read_rows(
                            'SELECT metadata, messages, response FROM "LiteLLM_SpendLogs" WHERE model_group=%s',
                            (model,),
                        ),
                        lambda values: len(values) == 1,
                        seconds=70,
                    )
                    verdicts: Final = _guardrail_entries(object_value(rows[0]))
                    assert tuple(entry["guardrail_status"] for entry in verdicts) == ("guardrail_flagged",) * 2, rows
                    stored_verdicts: Final = json.dumps(verdicts)
                    assert prompt not in stored_verdicts and reply not in stored_verdicts, stored_verdicts
    finally:
        delete_scenario(upstream_handle)


def _judged_provider(request: Request) -> Reply:
    body: Final = JSON_OBJECT.validate_json(request.body)
    model: Final = str(body["model"])
    quoted: Final = sorted(set(CALL_TEXT.findall(request.body.decode())))
    if body.get("response_format") == {"type": "json_object"}:
        verdict: Final = {
            "verdicts": [
                {"criterion_name": "useful", "score": 90, "passed": True, "weight": 100, "reasoning": " ".join(quoted)}
            ],
            "overall_score": 90,
        }
        return chat_reply("chatcmpl-judge", model, json.dumps(verdict), stream=False)
    reply: Final = next(text for text in quoted if text.startswith("prompt-")).replace("prompt-", "reply-", 1)
    return chat_reply("chatcmpl-chat", model, f"synthetic {reply}", stream=bool(body.get("stream")))


def _judge_spans(spans: tuple[Span, ...], judge_upstream_model: str) -> tuple[Span, ...]:
    return tuple(span for span in spans if judge_upstream_model in json.dumps(span["attributes"]))


def _is_raw_span_quoting(span: Span, text: str) -> bool:
    return span["name"] == "raw_gen_ai_request" and text in json.dumps(span["attributes"])


def _chat(gateway: Gateway, model: str, call_id: str, stream: bool, headers: dict[str, str]) -> None:
    response: Final = gateway.request(
        "POST",
        "/v1/chat/completions",
        {"model": model, "messages": [{"role": "user", "content": f"hello prompt-{call_id}"}], "stream": stream},
        headers=headers,
    )
    assert response.status_code == 200 and f"reply-{call_id}" in response.text, response.text


@pytest.mark.parametrize("stream", (False, True), ids=("complete", "stream"))
def test_a_logging_only_judge_exports_no_call_text_to_otel_under_header_redaction(
    gateway: Gateway, audit_sinks: SpanSinks, otel_audit_config: AuditConfigWriter, tmp_path: Path, stream: bool
) -> None:
    identity: Final = uuid.uuid4().hex
    judge_upstream_model: Final = f"judge-model-{identity}"
    judge_route: Final = f"{judge_upstream_model}-route"
    with wire_server(answering_model_discovery(_judged_provider), policy_edge=False) as provider:
        config_path: Final = otel_audit_config(tmp_path, {"cache": False})
        config: Final = yaml.safe_load(config_path.read_text())
        config["model_list"] = [
            *config["model_list"],
            *(
                {
                    "model_name": name,
                    "litellm_params": {
                        "model": f"openai/{upstream}",
                        "api_base": provider.url + "/v1",
                        "api_key": "synthetic-provider-key",
                    },
                }
                for name, upstream in ((f"chat-{identity}", "chat-model"), (judge_route, judge_upstream_model))
            ),
        ]
        config["guardrails"] = [
            {
                "guardrail_name": f"judge-{identity}",
                "litellm_params": {
                    "guardrail": "llm_as_a_judge",
                    "mode": "logging_only",
                    "default_on": True,
                    "judge_model": judge_route,
                    "on_failure": "log",
                    "criteria": [{"name": "useful", "description": "The reply answers the user", "weight": 100}],
                },
            }
        ]
        config_path.write_text(yaml.safe_dump(config))
        overrides: Final = {"OTEL_EXPORTER": "http/json", "OTEL_ENDPOINT": audit_sinks.operator}
        with owned_proxy_process(gateway, tmp_path, overrides, config=config_path, workers=1) as owned:
            start, _ = recorded_spans(audit_sinks.operator)
            _chat(owned.gateway, f"chat-{identity}", identity, stream, {"litellm-enable-message-redaction": "true"})
            eventually(
                lambda: _judge_spans(recorded_spans(audit_sinks.operator, start)[1], judge_upstream_model),
                lambda spans: sum(span["name"] == "litellm_request" for span in spans) >= 2,
                seconds=60,
            )
            control: Final = uuid.uuid4().hex
            _chat(owned.gateway, f"chat-{identity}", control, False, {})
            spans: Final = eventually(
                lambda: recorded_spans(audit_sinks.operator, start)[1],
                lambda spans: any(_is_raw_span_quoting(span, f"prompt-{control}") for span in spans),
                seconds=60,
            )
            call_text: Final = re.compile(rf"(?:prompt|reply)-{identity}")
            judged: Final = _judge_spans(spans, judge_upstream_model)
            assert [call_text.findall(json.dumps(span["attributes"])) for span in judged] == [[]] * len(judged), judged
