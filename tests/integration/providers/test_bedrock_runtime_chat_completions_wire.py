import json
import uuid
from collections.abc import Callable, Mapping, Sequence
from types import MappingProxyType
from typing import Final
from urllib.parse import quote

import httpx2 as httpx
import openai
import pytest
from integration._support import responses_vendor as rv
from integration._support.bedrock_runtime_peer import NATIVE_RESPONSES, answer, respond, target_of
from integration._support.client import Gateway, Scenario, eventually, list_value, object_value
from integration._support.database import read_rows
from integration._support.sigv4 import signature
from integration._support.wire import Reply, Request, Wire, wire_server
from openai.types.chat import ChatCompletionChunk, ChatCompletionFunctionToolParam, ChatCompletionMessageParam
from openai.types.chat.chat_completion_chunk import ChoiceDelta
from pydantic import JsonValue, TypeAdapter

GPT: Final = "us.openai.gpt-5.6-sol"
GLOBAL_GPT: Final = "global.openai.gpt-5.6-sol"
GPT_OSS: Final = "openai.gpt-oss-120b-1:0"
OTHER_GPT: Final = "global.openai.gpt-6.1-sol"
OPENAI_CODEX: Final = "gpt-5.3-codex"
TOKEN: Final = "synthetic-bedrock-bearer"
ACCESS_KEY: Final = "AKIASYNTHETICKEY0001"
SECRET_KEY: Final = "synthetic-secret-key-for-testing"
PROFILE_ARN: Final = "arn:aws:bedrock:us-east-1:123456789012:application-inference-profile/a1b2c3d4e5f6"
NATIVE_TARGET: Final = "/openai/v1/chat/completions"
CONVERSE_TARGET: Final = f"/model/{GPT}/converse"
GPT_DEPLOYMENT: Final[Mapping[str, JsonValue]] = MappingProxyType(
    {"model": f"bedrock/{GPT}", "api_key": TOKEN, "aws_region_name": "us-east-1"}
)
GUARDRAIL: Final[Mapping[str, JsonValue]] = MappingProxyType(
    {"guardrailIdentifier": "gr-synthetic", "guardrailVersion": "1"}
)
TOOL_PARAMETERS: Final[Mapping[str, JsonValue]] = MappingProxyType(
    {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]}
)
TOOL: Final[Mapping[str, JsonValue]] = MappingProxyType(
    {
        "type": "function",
        "function": {
            "name": "lookup_invoice",
            "description": "Look up an invoice",
            "parameters": dict(TOOL_PARAMETERS),
        },
    }
)
SDK_TOOL: Final[ChatCompletionFunctionToolParam] = {
    "type": "function",
    "function": {
        "name": "lookup_invoice",
        "description": "Look up an invoice",
        "parameters": {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]},
    },
}
ENCRYPTED_REASONING: Final = "reasoning.encrypted_content"
PROJECT_DENIAL: Final = (
    "User: arn:aws:sts::123456789012:assumed-role/scoped/session is not authorized to perform: bedrock:InvokeModel"
    " on resource: arn:aws:bedrock:us-east-1:123456789012:project/default"
    " because no session policy allows the bedrock:InvokeModel action"
)
CONVERSE_TOOL: Final[Mapping[str, JsonValue]] = MappingProxyType(
    {
        "toolSpec": {
            "inputSchema": {"json": dict(TOOL_PARAMETERS)},
            "name": "lookup_invoice",
            "description": "Look up an invoice",
        }
    }
)
JSON_SCHEMA: Final[Mapping[str, JsonValue]] = MappingProxyType(
    {
        "type": "json_schema",
        "json_schema": {
            "name": "verdict",
            "strict": True,
            "schema": {
                "type": "object",
                "properties": {"ok": {"type": "boolean"}},
                "required": ["ok"],
                "additionalProperties": False,
            },
        },
    }
)
_JSON_OBJECT: Final = TypeAdapter(dict[str, JsonValue])
_OBSERVATIONS: Final = TypeAdapter(list[dict[str, JsonValue]])


def _prompt(marker: str) -> str:
    return f"synthetic native request marker-{marker}"


def _messages(marker: str) -> list[JsonValue]:
    return [{"role": "user", "content": _prompt(marker)}]


def _sdk_messages(marker: str) -> list[ChatCompletionMessageParam]:
    return [{"role": "user", "content": _prompt(marker)}]


def _converse_messages(marker: str) -> list[JsonValue]:
    return [{"role": "user", "content": [{"text": _prompt(marker)}]}]


def _native_body(model: str, marker: str, **params: JsonValue) -> dict[str, JsonValue]:
    return {"model": model, "messages": _messages(marker), "stream": False, **params}


def _streamed_native_body(model: str, marker: str) -> dict[str, JsonValue]:
    return _native_body(model, marker, stream=True, stream_options={"include_usage": True})


def _deployment(scenario: Scenario, wire: Wire, **overrides: JsonValue) -> str:
    return scenario.model(model_info=None, **{**GPT_DEPLOYMENT, "aws_bedrock_runtime_endpoint": wire.url, **overrides})


def _openai_client(gateway: Gateway) -> openai.OpenAI:
    return openai.OpenAI(base_url=str(gateway.client.base_url) + "/v1", api_key=gateway.key, max_retries=0)


def _async_openai_client(gateway: Gateway) -> openai.AsyncOpenAI:
    return openai.AsyncOpenAI(base_url=str(gateway.client.base_url) + "/v1", api_key=gateway.key, max_retries=0)


def _chat(gateway: Gateway, model: str, marker: str, **params: JsonValue) -> httpx.Response:
    return gateway.request(
        "POST",
        "/v1/chat/completions",
        {"model": model, "messages": _messages(marker), "cache": {"no-cache": True}, **params},
    )


def _payload(response: httpx.Response) -> dict[str, JsonValue]:
    assert response.status_code == 200, response.text
    return _JSON_OBJECT.validate_json(response.content)


def _only_request(wire: Wire) -> Request:
    received: Final = wire.drain()
    assert len(received) == 1, [(request.method, target_of(request)) for request in received]
    return received[0]


def _body(request: Request) -> dict[str, JsonValue]:
    return _JSON_OBJECT.validate_json(request.body)


def _native_request(wire: Wire) -> Request:
    request: Final = _only_request(wire)
    assert (request.method, target_of(request)) == ("POST", NATIVE_TARGET), request.target
    assert request.headers["authorization"] == f"Bearer {TOKEN}", dict(request.headers)
    return request


def _converse_request(wire: Wire, target: str = CONVERSE_TARGET) -> Request:
    request: Final = _only_request(wire)
    assert (request.method, target_of(request)) == ("POST", target), request.target
    assert request.headers["authorization"] == f"Bearer {TOKEN}", dict(request.headers)
    return request


def _spend_row(identity: str) -> dict[str, JsonValue]:
    rows: Final = eventually(
        lambda: read_rows(
            'SELECT model_group, status, prompt_tokens, completion_tokens, api_base FROM "LiteLLM_SpendLogs"'
            " WHERE request_id=%s",
            (identity,),
        ),
        lambda found: len(found) == 1,
        seconds=70,
    )
    return rows[0]


def _only_spend_row_of(model: str) -> dict[str, JsonValue]:
    rows: Final = eventually(
        lambda: read_rows(
            'SELECT model_group, status, prompt_tokens, completion_tokens, api_base FROM "LiteLLM_SpendLogs"'
            " WHERE model_group=%s",
            (model,),
        ),
        lambda found: len(found) == 1,
        seconds=70,
    )
    return rows[0]


def _success_row(model: str, api_base: str) -> dict[str, JsonValue]:
    return {"model_group": model, "status": "success", "prompt_tokens": 9, "completion_tokens": 5, "api_base": api_base}


def _bridged_success_row(model: str, wire_url: str) -> dict[str, JsonValue]:
    return {**_success_row(model, f"{wire_url}{NATIVE_RESPONSES}"), "prompt_tokens": 30}


def _delta_text(delta: ChoiceDelta, field: str) -> str:
    value: Final = delta.model_dump().get(field)
    return value if isinstance(value, str) else ""


def _chunk_text(chunk: ChatCompletionChunk, field: str) -> str:
    return "".join(_delta_text(choice.delta, field) for choice in chunk.choices)


def _joined(chunks: Sequence[ChatCompletionChunk], field: str) -> str:
    return "".join(_chunk_text(chunk, field) for chunk in chunks)


def _upstream_requests_mentioning(gateway: Gateway, marker: str) -> list[dict[str, JsonValue]]:
    observed: Final = httpx.get(f"{gateway.upstream_url}/__observations", trust_env=False, timeout=15)
    observed.raise_for_status()
    requests: Final = _OBSERVATIONS.validate_python(_JSON_OBJECT.validate_json(observed.content)["requests"])
    return [request for request in requests if marker in json.dumps(request["body"])]


def _authorization_field(part: str) -> tuple[str, str]:
    name, _, value = part.partition("=")
    return name, value


def _assert_sigv4_signed(request: Request, path: str) -> None:
    authorization: Final = request.headers["authorization"]
    assert authorization.startswith("AWS4-HMAC-SHA256 "), dict(request.headers)
    fields: Final = dict(
        _authorization_field(part) for part in authorization.removeprefix("AWS4-HMAC-SHA256 ").split(", ")
    )
    access_key, scope = fields["Credential"].split("/", 1)
    assert access_key == ACCESS_KEY, authorization
    assert scope == f"{request.headers['x-amz-date'][:8]}/us-east-1/bedrock/aws4_request", authorization
    assert {"host", "x-amz-date"}.issubset(fields["SignedHeaders"].split(";")), authorization
    expected: Final = signature("POST", path, request.headers, fields["SignedHeaders"], request.body, SECRET_KEY, scope)
    assert fields["Signature"] == expected[1], authorization


def test_openai_sdk_reasoning_request_is_served_by_native_chat_completions(gateway: Gateway) -> None:
    marker: Final = uuid.uuid4().hex
    with wire_server(respond) as wire, gateway.scenario() as scenario:
        model: Final = _deployment(scenario, wire)
        raw: Final = _openai_client(gateway).chat.completions.with_raw_response.create(
            model=model,
            messages=_sdk_messages(marker),
            reasoning_effort="high",
            max_tokens=16,
            extra_body={"cache": {"no-cache": True}},
        )
        completion: Final = raw.parse()
        assert completion.id == f"chatcmpl-{marker}", raw.text
        assert completion.choices[0].message.content == answer(marker), raw.text
        assert completion.usage is not None and completion.usage.model_dump(exclude_none=True) == {
            "prompt_tokens": 9,
            "completion_tokens": 5,
            "total_tokens": 14,
            "completion_tokens_details": {"reasoning_tokens": 3},
        }, raw.text
        assert raw.headers["llm_provider-x-amzn-requestid"] == marker, dict(raw.headers)
        request: Final = _native_request(wire)
        assert _body(request) == _native_body(GPT, marker, max_completion_tokens=16, reasoning_effort="high")
        assert _spend_row(completion.id) == _success_row(model, f"{wire.url}{NATIVE_TARGET}")


@pytest.mark.parametrize("endpoint", ("/v1/chat/completions", "/v1/messages", "/v1/responses"))
def test_deployment_reasoning_flag_controls_tool_routing_across_endpoints(gateway: Gateway, endpoint: str) -> None:
    marker: Final = uuid.uuid4().hex
    upstream_model: Final = "vendor.synthetic-native-v1:0"
    requests: Final[Mapping[str, Mapping[str, JsonValue]]] = {
        "/v1/chat/completions": {"messages": _messages(marker), "tools": [dict(TOOL)]},
        "/v1/messages": {
            "messages": _messages(marker),
            "max_tokens": 64,
            "tools": [{"name": "lookup_invoice", "input_schema": dict(TOOL_PARAMETERS)}],
        },
        "/v1/responses": {
            "input": _prompt(marker),
            "tools": [{"type": "function", "name": "lookup_invoice", "parameters": dict(TOOL_PARAMETERS)}],
        },
    }
    with wire_server(respond) as wire, gateway.scenario() as scenario:
        for declared in (True, None):
            model: Final = scenario.model(
                model=f"bedrock/chat_completions/{upstream_model}",
                api_key=TOKEN,
                aws_region_name="us-east-1",
                aws_bedrock_runtime_endpoint=wire.url,
                allowed_openai_params=["tools"],
                model_info={"supports_bedrock_runtime_chat_completions_tools_with_reasoning": True}
                if declared
                else None,
            )
            response: Final = gateway.request("POST", endpoint, {"model": model, **requests[endpoint]})
            assert response.status_code == 200, response.text
            request: Final = _only_request(wire)
            body: Final = _body(request)
            assert "model_info" not in body
            if declared:
                assert target_of(request) == NATIVE_TARGET
                tool: Final = object_value(list_value(body["tools"])[0])
                assert object_value(tool["function"])["parameters"] == dict(TOOL_PARAMETERS)
            else:
                assert target_of(request) == f"/model/{upstream_model}/converse"
                converse_tool: Final = object_value(list_value(object_value(body["toolConfig"])["tools"])[0])
                tool_spec: Final = object_value(converse_tool["toolSpec"])
                assert object_value(tool_spec["inputSchema"])["json"] == dict(TOOL_PARAMETERS)


async def test_async_openai_sdk_stream_keeps_the_upstream_id_and_usage(gateway: Gateway) -> None:
    marker: Final = uuid.uuid4().hex
    identity: Final = f"chatcmpl-{marker}"
    with wire_server(respond) as wire, gateway.scenario() as scenario:
        model: Final = _deployment(scenario, wire)
        stream: Final = await _async_openai_client(gateway).chat.completions.create(
            model=model,
            messages=_sdk_messages(marker),
            stream=True,
            stream_options={"include_usage": True},
            extra_body={"cache": {"no-cache": True}},
        )
        chunks: Final = [chunk async for chunk in stream]
        assert {chunk.id for chunk in chunks} == {identity}, chunks
        assert _joined(chunks, "content") == answer(marker), chunks
        usage: Final = chunks[-1].usage
        assert usage is not None and (usage.prompt_tokens, usage.completion_tokens) == (9, 5), chunks[-1]
        assert usage.completion_tokens_details is not None and usage.completion_tokens_details.reasoning_tokens == 3
        assert all(chunk.usage is None for chunk in chunks[:-1]), chunks
        assert _body(_native_request(wire)) == _streamed_native_body(GPT, marker)
        assert _spend_row(identity) == _success_row(model, f"{wire.url}{NATIVE_TARGET}")


def test_temperature_is_forwarded_natively_when_reasoning_is_off(gateway: Gateway) -> None:
    marker: Final = uuid.uuid4().hex
    with wire_server(respond) as wire, gateway.scenario() as scenario:
        model: Final = _deployment(scenario, wire)
        response: Final = _chat(gateway, model, marker, temperature=0.2, reasoning_effort="none")
        payload: Final = _payload(response)
        assert payload["id"] == f"chatcmpl-{marker}", response.text
        assert _body(_native_request(wire)) == _native_body(GPT, marker, temperature=0.2, reasoning_effort="none")
        assert _spend_row(f"chatcmpl-{marker}") == _success_row(model, f"{wire.url}{NATIVE_TARGET}")


def test_temperature_while_reasoning_is_refused_before_any_wire_request(gateway: Gateway) -> None:
    marker: Final = uuid.uuid4().hex
    with wire_server(respond) as wire, gateway.scenario() as scenario:
        model: Final = _deployment(scenario, wire)
        response: Final = _chat(gateway, model, marker, temperature=0.2, reasoning_effort="high")
        assert response.status_code == 400, response.text
        assert "UnsupportedParamsError" in response.text and "'temperature'" in response.text, response.text
        assert wire.drain() == (), response.text
        row: Final = _spend_row(response.headers["x-litellm-call-id"])
        assert (row["status"], row["model_group"], row["prompt_tokens"]) == ("failure", model, 0), row
        assert "while reasoning is active" in response.text, response.text


def test_drop_params_deployment_drops_temperature_while_reasoning(gateway: Gateway) -> None:
    marker: Final = uuid.uuid4().hex
    with wire_server(respond) as wire, gateway.scenario() as scenario:
        model: Final = _deployment(scenario, wire, drop_params=True)
        response: Final = _chat(gateway, model, marker, temperature=0.2, reasoning_effort="high")
        assert _payload(response)["id"] == f"chatcmpl-{marker}", response.text
        assert _body(_native_request(wire)) == _native_body(GPT, marker, reasoning_effort="high")
        assert _spend_row(f"chatcmpl-{marker}") == _success_row(model, f"{wire.url}{NATIVE_TARGET}")


def test_guardrail_config_keeps_converse(gateway: Gateway) -> None:
    marker: Final = uuid.uuid4().hex
    with wire_server(respond) as wire, gateway.scenario() as scenario:
        model: Final = _deployment(scenario, wire)
        response: Final = _chat(gateway, model, marker, guardrailConfig=dict(GUARDRAIL))
        payload: Final = _payload(response)
        assert payload["choices"] == [
            {"finish_reason": "stop", "index": 0, "message": {"content": answer(marker), "role": "assistant"}}
        ], response.text
        assert response.headers["llm_provider-x-amzn-requestid"] == marker, dict(response.headers)
        body: Final = _body(_converse_request(wire))
        assert body["guardrailConfig"] == GUARDRAIL, body
        assert body["messages"] == [
            {"role": "user", "content": [{"guardContent": {"text": {"text": _prompt(marker)}}}]}
        ], body
        assert _spend_row(str(payload["id"])) == _success_row(model, f"{wire.url}{CONVERSE_TARGET}")


def test_converse_prefix_pins_the_model_to_converse(gateway: Gateway) -> None:
    marker: Final = uuid.uuid4().hex
    with wire_server(respond) as wire, gateway.scenario() as scenario:
        model: Final = _deployment(scenario, wire, model=f"bedrock/converse/{GPT}")
        response: Final = _chat(gateway, model, marker, reasoning_effort="high")
        payload: Final = _payload(response)
        assert payload["choices"] == [
            {"finish_reason": "stop", "index": 0, "message": {"content": answer(marker), "role": "assistant"}}
        ], response.text
        body: Final = _body(_converse_request(wire))
        assert body["messages"] == _converse_messages(marker), body
        assert body["additionalModelRequestFields"] == {"reasoning": {"effort": "high"}}, body
        assert _spend_row(str(payload["id"])) == _success_row(model, f"{wire.url}{CONVERSE_TARGET}")


def test_application_inference_profile_arn_keeps_converse(gateway: Gateway) -> None:
    marker: Final = uuid.uuid4().hex
    with wire_server(respond) as wire, gateway.scenario() as scenario:
        model: Final = _deployment(scenario, wire, model=f"bedrock/{PROFILE_ARN}")
        response: Final = _chat(gateway, model, marker)
        payload: Final = _payload(response)
        assert payload["choices"] == [
            {"finish_reason": "stop", "index": 0, "message": {"content": answer(marker), "role": "assistant"}}
        ], response.text
        request: Final = _converse_request(wire, f"/model/{PROFILE_ARN}/converse")
        assert request.target == f"/model/{quote(PROFILE_ARN, safe='')}/converse", request.target
        assert _body(request)["messages"] == _converse_messages(marker), request.body
        assert _spend_row(str(payload["id"])) == _success_row(
            model, f"{wire.url}/model/{quote(PROFILE_ARN, safe='')}/converse"
        )


def test_model_id_application_inference_profile_keeps_converse_at_the_profile_url(gateway: Gateway) -> None:
    marker: Final = uuid.uuid4().hex
    with wire_server(respond) as wire, gateway.scenario() as scenario:
        model: Final = _deployment(scenario, wire, model_id=PROFILE_ARN)
        response: Final = _chat(gateway, model, marker)
        payload: Final = _payload(response)
        assert payload["choices"] == [
            {"finish_reason": "stop", "index": 0, "message": {"content": answer(marker), "role": "assistant"}}
        ], response.text
        request: Final = _converse_request(wire, f"/model/{PROFILE_ARN}/converse")
        assert request.target == f"/model/{quote(PROFILE_ARN, safe='')}/converse", request.target
        body: Final = _body(request)
        assert body["messages"] == _converse_messages(marker), request.body
        assert "model_id" not in body and "model" not in body, request.body
        assert _spend_row(str(payload["id"])) == _success_row(
            model, f"{wire.url}/model/{quote(PROFILE_ARN, safe='')}/converse"
        )


def test_stop_sequences_are_dropped_and_the_request_stays_native(gateway: Gateway) -> None:
    marker: Final = uuid.uuid4().hex
    with wire_server(respond) as wire, gateway.scenario() as scenario:
        model: Final = _deployment(scenario, wire)
        response: Final = _chat(gateway, model, marker, stop=["END"])
        assert _payload(response)["id"] == f"chatcmpl-{marker}", response.text
        assert _body(_native_request(wire)) == _native_body(GPT, marker)
        assert _spend_row(f"chatcmpl-{marker}") == _success_row(model, f"{wire.url}{NATIVE_TARGET}")


def test_json_object_response_format_keeps_converse(gateway: Gateway) -> None:
    marker: Final = uuid.uuid4().hex
    with wire_server(respond) as wire, gateway.scenario() as scenario:
        model: Final = _deployment(scenario, wire)
        response: Final = _chat(gateway, model, marker, response_format={"type": "json_object"})
        payload: Final = _payload(response)
        assert payload["choices"] == [
            {"finish_reason": "stop", "index": 0, "message": {"content": answer(marker), "role": "assistant"}}
        ], response.text
        assert _body(_converse_request(wire))["messages"] == _converse_messages(marker), response.text
        assert _spend_row(str(payload["id"])) == _success_row(model, f"{wire.url}{CONVERSE_TARGET}")


def test_json_schema_response_format_is_forwarded_natively(gateway: Gateway) -> None:
    marker: Final = uuid.uuid4().hex
    with wire_server(respond) as wire, gateway.scenario() as scenario:
        model: Final = _deployment(scenario, wire)
        response: Final = _chat(gateway, model, marker, response_format=dict(JSON_SCHEMA))
        assert _payload(response)["id"] == f"chatcmpl-{marker}", response.text
        assert _body(_native_request(wire)) == _native_body(GPT, marker, response_format=dict(JSON_SCHEMA))
        assert _spend_row(f"chatcmpl-{marker}") == _success_row(model, f"{wire.url}{NATIVE_TARGET}")


def test_tools_while_reasoning_are_bridged_to_native_responses(gateway: Gateway) -> None:
    marker: Final = uuid.uuid4().hex
    with wire_server(respond) as wire, gateway.scenario() as scenario:
        model: Final = _deployment(scenario, wire)
        response: Final = _chat(gateway, model, marker, tools=[dict(TOOL)], reasoning_effort="high")
        payload: Final = _payload(response)
        assert payload["id"] == f"resp_upstream_{marker}", response.text
        choices: Final = payload["choices"]
        assert isinstance(choices, list) and len(choices) == 1, response.text
        assert choices[0]["finish_reason"] == "stop", response.text
        assert choices[0]["message"]["content"] == answer(marker), response.text
        body: Final = _body(_converse_request(wire, NATIVE_RESPONSES))
        assert body["model"] == GPT, body
        assert body["reasoning"] == {"effort": "high"}, body
        assert (body["store"], body["include"]) == (False, [ENCRYPTED_REASONING]), body
        assert [(tool["type"], tool["name"], tool["parameters"]) for tool in body["tools"]] == [
            ("function", "lookup_invoice", dict(TOOL_PARAMETERS))
        ], body
        assert _upstream_requests_mentioning(gateway, marker) == [], response.text
        assert _only_spend_row_of(model) == _bridged_success_row(model, wire.url)


def test_streamed_tools_while_reasoning_are_bridged_to_native_responses(gateway: Gateway) -> None:
    marker: Final = uuid.uuid4().hex
    with wire_server(respond) as wire, gateway.scenario() as scenario:
        model: Final = _deployment(scenario, wire)
        stream: Final = _openai_client(gateway).chat.completions.create(
            model=model,
            messages=_sdk_messages(marker),
            tools=[SDK_TOOL],
            reasoning_effort="high",
            stream=True,
            stream_options={"include_usage": True},
            extra_body={"cache": {"no-cache": True}},
        )
        chunks: Final = list(stream)
        assert _joined(chunks, "content") == answer(marker), chunks
        usage: Final = chunks[-1].usage
        assert usage is not None and (usage.prompt_tokens, usage.completion_tokens) == (30, 5), chunks[-1]
        body: Final = _body(_converse_request(wire, NATIVE_RESPONSES))
        assert (body["model"], body["stream"], body["reasoning"]) == (GPT, True, {"effort": "high"}), body
        assert (body["store"], body["include"]) == (False, [ENCRYPTED_REASONING]), body
        assert [tool["name"] for tool in body["tools"]] == ["lookup_invoice"], body
        assert _only_spend_row_of(model) == _bridged_success_row(model, wire.url)


def _responses_refusing(message: str) -> Callable[[Request], Reply]:
    def refuse_responses(request: Request) -> Reply:
        if target_of(request) != NATIVE_RESPONSES:
            return respond(request)
        error: Final = {"message": message, "type": "permission_denied_error", "param": None, "code": "access_denied"}
        return Reply(status=401, body=json.dumps({"error": error}).encode())

    return refuse_responses


def test_tools_while_reasoning_fall_back_to_converse_when_the_principal_lacks_the_responses_project(
    gateway: Gateway,
) -> None:
    marker: Final = uuid.uuid4().hex
    with wire_server(_responses_refusing(PROJECT_DENIAL)) as wire, gateway.scenario() as scenario:
        model: Final = _deployment(scenario, wire)
        response: Final = _chat(gateway, model, marker, tools=[dict(TOOL)], reasoning_effort="high")
        payload: Final = _payload(response)
        assert payload["choices"][0]["message"]["content"] == answer(marker), response.text
        received: Final = wire.drain()
        assert [target_of(request) for request in received] == [NATIVE_RESPONSES, CONVERSE_TARGET], received
        assert _body(received[1])["toolConfig"]["tools"] == [dict(CONVERSE_TOOL)], received[1].body
        assert _only_spend_row_of(model) == _success_row(model, f"{wire.url}{CONVERSE_TARGET}")


def test_tools_while_reasoning_surface_any_other_responses_denial_without_a_converse_retry(gateway: Gateway) -> None:
    marker: Final = uuid.uuid4().hex
    with wire_server(_responses_refusing("The security token included in the request is invalid")) as wire:
        with gateway.scenario() as scenario:
            model: Final = _deployment(scenario, wire)
            response: Final = _chat(gateway, model, marker, tools=[dict(TOOL)], reasoning_effort="high")
            assert response.status_code == 401, response.text
            assert [target_of(request) for request in wire.drain()] == [NATIVE_RESPONSES], response.text


def test_tools_while_reasoning_are_bridged_with_the_deployments_rounded_effort(gateway: Gateway) -> None:
    marker: Final = uuid.uuid4().hex
    with wire_server(respond) as wire, gateway.scenario() as scenario:
        model: Final = scenario.model(
            model_info={"reasoning_effort_levels": ["low", "high"]},
            **{**GPT_DEPLOYMENT, "aws_bedrock_runtime_endpoint": wire.url},
        )
        response: Final = _chat(gateway, model, marker, tools=[dict(TOOL)], reasoning_effort="medium")
        assert _payload(response)["id"] == f"resp_upstream_{marker}", response.text
        body: Final = _body(_converse_request(wire, NATIVE_RESPONSES))
        assert (body["model"], body["reasoning"]) == (GPT, {"effort": "high"}), body


def _reasoning_deployment(scenario: Scenario, wire: Wire, target: str) -> str:
    if target == OPENAI_CODEX:
        return scenario.model(model=f"openai/{OPENAI_CODEX}", api_base=wire.url, api_key="synthetic-openai-key")
    return _deployment(scenario, wire, model=f"bedrock/{target}")


def _message(payload: Mapping[str, JsonValue]) -> dict[str, JsonValue]:
    return object_value(object_value(list_value(payload["choices"])[0])["message"])


def _reasoning_turn(gateway: Gateway, model: str, marker: str) -> list[dict[str, JsonValue]]:
    response: Final = _chat(gateway, model, marker, tools=[dict(TOOL)], reasoning_effort="high")
    return rv.ITEMS.validate_python(_message(_payload(response))["reasoning_items"])


def _replay(
    gateway: Gateway, model: str, marker: str, reasoning_items: Sequence[Mapping[str, JsonValue]]
) -> dict[str, JsonValue]:
    history: Final[list[JsonValue]] = [
        {"role": "user", "content": "Pick an invoice."},
        {"role": "assistant", "content": "Invoice 7", "reasoning_items": [dict(item) for item in reasoning_items]},
        {"role": "user", "content": _prompt(marker)},
    ]
    return _payload(
        gateway.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": model,
                "messages": history,
                "tools": [dict(TOOL)],
                "reasoning_effort": "high",
                "cache": {"no-cache": True},
            },
        )
    )


def _vendor_reasoning_item(item_id: str) -> dict[str, JsonValue]:
    return {
        "type": "reasoning",
        "id": item_id,
        "summary": [],
        "encrypted_content": f"gAAAAA-vendor-{item_id.removeprefix('rs_')}",
    }


@pytest.mark.parametrize("replay_to", [GLOBAL_GPT, GPT], ids=["to-another-inference-profile", "to-the-same-profile"])
def test_bridged_reasoning_replays_unchanged_to_the_bedrock_model_that_minted_it(
    gateway: Gateway, replay_to: str
) -> None:
    marker: Final = uuid.uuid4().hex
    follow_up: Final = uuid.uuid4().hex
    vendor: Final = rv.ResponsesVendor()
    with wire_server(vendor.respond) as wire, gateway.scenario() as scenario:
        minter: Final = _deployment(scenario, wire)
        replayer: Final = minter if replay_to == GPT else _reasoning_deployment(scenario, wire, replay_to)
        (item,) = _reasoning_turn(gateway, minter, marker)
        (minted,) = vendor.minted
        assert item["id"] == minted, item
        assert target_of(_only_request(wire)) == NATIVE_RESPONSES
        message: Final = _message(_replay(gateway, replayer, follow_up, [item]))
        assert message["content"] == rv.answer(follow_up), message
        body: Final = _body(_converse_request(wire, NATIVE_RESPONSES))
        assert body["model"] == replay_to, body
        assert rv.reasoning_items(body) == [_vendor_reasoning_item(minted)], body["input"]


@pytest.mark.parametrize(
    ("minted_on", "replayed_to"),
    [(GPT, OTHER_GPT), (GPT, OPENAI_CODEX), (OPENAI_CODEX, GPT)],
    ids=["bedrock-to-another-bedrock-model", "bedrock-to-openai", "openai-to-bedrock"],
)
def test_reasoning_is_not_replayed_to_a_model_that_did_not_mint_it(
    gateway: Gateway, minted_on: str, replayed_to: str
) -> None:
    marker: Final = uuid.uuid4().hex
    follow_up: Final = uuid.uuid4().hex
    vendor: Final = rv.ResponsesVendor()
    with wire_server(vendor.respond) as wire, gateway.scenario() as scenario:
        minter: Final = _reasoning_deployment(scenario, wire, minted_on)
        replayer: Final = _reasoning_deployment(scenario, wire, replayed_to)
        (item,) = _reasoning_turn(gateway, minter, marker)
        assert item["id"] == vendor.minted[0], item
        wire.drain()
        message: Final = _message(_replay(gateway, replayer, follow_up, [item]))
        assert message["content"] == rv.answer(follow_up), message
        body: Final = _body(_only_request(wire))
        assert body["model"] == replayed_to, body
        assert rv.reasoning_items(body) == [], body["input"]
        assert [entry.get("role") for entry in rv.ITEMS.validate_python(body["input"])] == [
            "user",
            "assistant",
            "user",
        ], body["input"]


def test_tools_while_reasoning_with_a_provider_specific_field_keep_converse_and_reach_the_model(
    gateway: Gateway,
) -> None:
    marker: Final = uuid.uuid4().hex
    with wire_server(respond) as wire, gateway.scenario() as scenario:
        model: Final = _deployment(scenario, wire)
        response: Final = _chat(gateway, model, marker, tools=[dict(TOOL)], reasoning_effort="high", foo_bar=1)
        assert _message(_payload(response))["content"] == answer(marker), response.text
        body: Final = _body(_converse_request(wire))
        assert object_value(body["additionalModelRequestFields"])["foo_bar"] == 1, body
        assert body["toolConfig"] == {"tools": [dict(CONVERSE_TOOL)]}, body


def test_tools_while_reasoning_with_a_non_boolean_store_are_refused_like_converse(gateway: Gateway) -> None:
    marker: Final = uuid.uuid4().hex
    with wire_server(respond) as wire, gateway.scenario() as scenario:
        model: Final = _deployment(scenario, wire)
        response: Final = _chat(gateway, model, marker, tools=[dict(TOOL)], reasoning_effort="high", store="false")
        assert response.status_code == 400, response.text
        assert "store" in response.text, response.text
        assert wire.drain() == (), response.text


def test_tools_while_reasoning_on_a_sigv4_deployment_are_bridged_signed_with_its_keys(gateway: Gateway) -> None:
    marker: Final = uuid.uuid4().hex
    with wire_server(respond) as wire, gateway.scenario() as scenario:
        model: Final = scenario.model(
            model=f"bedrock/{GPT}",
            api_key=None,
            aws_access_key_id=ACCESS_KEY,
            aws_secret_access_key=SECRET_KEY,
            aws_region_name="us-east-1",
            aws_bedrock_runtime_endpoint=wire.url,
        )
        response: Final = _chat(gateway, model, marker, tools=[dict(TOOL)], reasoning_effort="high")
        assert _payload(response)["id"] == f"resp_upstream_{marker}", response.text
        request: Final = _only_request(wire)
        assert (request.method, target_of(request)) == ("POST", NATIVE_RESPONSES), request.target
        _assert_sigv4_signed(request, NATIVE_RESPONSES)
        assert _body(request)["reasoning"] == {"effort": "high"}, request.body
        assert _only_spend_row_of(model) == _bridged_success_row(model, wire.url)


@pytest.mark.parametrize("suffix", ["", "/openai/v1"])
def test_tools_while_reasoning_are_bridged_to_the_api_base_without_a_runtime_endpoint(
    gateway: Gateway, suffix: str
) -> None:
    marker: Final = uuid.uuid4().hex
    with wire_server(respond) as wire, gateway.scenario() as scenario:
        model: Final = scenario.model(model_info=None, **{**GPT_DEPLOYMENT, "api_base": f"{wire.url}{suffix}"})
        response: Final = _chat(gateway, model, marker, tools=[dict(TOOL)], reasoning_effort="high")
        request: Final = _only_request(wire)
        assert (request.method, request.target) == ("POST", NATIVE_RESPONSES), response.text
        assert _payload(response)["id"] == f"resp_upstream_{marker}", response.text
        assert _body(request)["reasoning"] == {"effort": "high"}, request.body
        assert _only_spend_row_of(model) == _bridged_success_row(model, wire.url)


def test_tools_while_reasoning_effort_is_an_object_keep_converse(gateway: Gateway) -> None:
    marker: Final = uuid.uuid4().hex
    with wire_server(respond) as wire, gateway.scenario() as scenario:
        model: Final = _deployment(scenario, wire)
        response: Final = _chat(
            gateway, model, marker, tools=[dict(TOOL)], reasoning_effort={"effort": "high", "summary": "auto"}
        )
        payload: Final = _payload(response)
        assert payload["choices"][0]["message"]["content"] == answer(marker), response.text
        assert _body(_converse_request(wire))["toolConfig"] == {"tools": [dict(CONVERSE_TOOL)]}
        assert _spend_row(str(payload["id"])) == _success_row(model, f"{wire.url}{CONVERSE_TARGET}")


def test_tools_while_reasoning_with_a_name_openai_rejects_keep_converse(gateway: Gateway) -> None:
    marker: Final = uuid.uuid4().hex
    tool: Final = {**TOOL, "function": {**TOOL["function"], "name": "lookup invoice!"}}
    with wire_server(respond) as wire, gateway.scenario() as scenario:
        model: Final = _deployment(scenario, wire)
        response: Final = _chat(gateway, model, marker, tools=[tool], reasoning_effort="high")
        payload: Final = _payload(response)
        assert payload["choices"] == [
            {"finish_reason": "stop", "index": 0, "message": {"content": answer(marker), "role": "assistant"}}
        ], response.text
        body: Final = _body(_converse_request(wire))
        assert body["toolConfig"] == {
            "tools": [{"toolSpec": {**CONVERSE_TOOL["toolSpec"], "name": "lookup_invoice_"}}]
        }, body
        assert body["additionalModelRequestFields"] == {"reasoning": {"effort": "high"}}, body
        assert _spend_row(str(payload["id"])) == _success_row(model, f"{wire.url}{CONVERSE_TARGET}")


def test_tools_with_reasoning_off_are_forwarded_natively(gateway: Gateway) -> None:
    marker: Final = uuid.uuid4().hex
    with wire_server(respond) as wire, gateway.scenario() as scenario:
        model: Final = _deployment(scenario, wire)
        response: Final = _chat(gateway, model, marker, tools=[dict(TOOL)], reasoning_effort="none")
        assert _payload(response)["id"] == f"chatcmpl-{marker}", response.text
        assert _body(_native_request(wire)) == _native_body(GPT, marker, tools=[dict(TOOL)], reasoning_effort="none")
        assert _spend_row(f"chatcmpl-{marker}") == _success_row(model, f"{wire.url}{NATIVE_TARGET}")


def test_empty_tools_list_while_reasoning_stays_native(gateway: Gateway) -> None:
    marker: Final = uuid.uuid4().hex
    with wire_server(respond) as wire, gateway.scenario() as scenario:
        model: Final = _deployment(scenario, wire)
        response: Final = _chat(gateway, model, marker, tools=[], reasoning_effort="high")
        assert _payload(response)["id"] == f"chatcmpl-{marker}", response.text
        assert _body(_native_request(wire)) == _native_body(GPT, marker, tools=[], reasoning_effort="high")
        assert _spend_row(f"chatcmpl-{marker}") == _success_row(model, f"{wire.url}{NATIVE_TARGET}")


def test_chat_completions_prefix_splits_gpt_oss_reasoning_tag(gateway: Gateway) -> None:
    marker: Final = uuid.uuid4().hex
    with wire_server(respond) as wire, gateway.scenario() as scenario:
        model: Final = _deployment(scenario, wire, model=f"bedrock/chat_completions/{GPT_OSS}")
        raw: Final = _openai_client(gateway).chat.completions.with_raw_response.create(
            model=model, messages=_sdk_messages(marker), extra_body={"cache": {"no-cache": True}}
        )
        completion: Final = raw.parse()
        assert completion.id == f"chatcmpl-{marker}", raw.text
        message: Final = completion.choices[0].message
        assert message.content == answer(marker), raw.text
        assert (message.model_extra or {}).get("reasoning_content") == f"why marker-{marker}", raw.text
        assert _body(_native_request(wire)) == _native_body(GPT_OSS, marker)
        assert _spend_row(completion.id) == _success_row(model, f"{wire.url}{NATIVE_TARGET}")


def test_chat_completions_prefix_splits_gpt_oss_reasoning_tag_across_stream_deltas(gateway: Gateway) -> None:
    marker: Final = uuid.uuid4().hex
    identity: Final = f"chatcmpl-{marker}"
    with wire_server(respond) as wire, gateway.scenario() as scenario:
        model: Final = _deployment(scenario, wire, model=f"bedrock/chat_completions/{GPT_OSS}")
        stream: Final = _openai_client(gateway).chat.completions.create(
            model=model,
            messages=_sdk_messages(marker),
            stream=True,
            stream_options={"include_usage": True},
            extra_body={"cache": {"no-cache": True}},
        )
        chunks: Final = list(stream)
        assert {chunk.id for chunk in chunks} == {identity}, chunks
        assert _joined(chunks, "reasoning_content") == f"why marker-{marker}", chunks
        assert _joined(chunks, "content") == answer(marker), chunks
        assert _body(_native_request(wire)) == _streamed_native_body(GPT_OSS, marker)
        assert _spend_row(identity) == _success_row(model, f"{wire.url}{NATIVE_TARGET}")


def test_region_path_model_is_served_natively_without_the_region(gateway: Gateway) -> None:
    marker: Final = uuid.uuid4().hex
    with wire_server(respond) as wire, gateway.scenario() as scenario:
        model: Final = scenario.model(
            model=f"bedrock/us-west-2/{GLOBAL_GPT}", api_key=TOKEN, aws_bedrock_runtime_endpoint=wire.url
        )
        response: Final = _chat(gateway, model, marker)
        assert _payload(response)["id"] == f"chatcmpl-{marker}", response.text
        assert _body(_native_request(wire)) == _native_body(GLOBAL_GPT, marker)
        assert _spend_row(f"chatcmpl-{marker}") == _success_row(model, f"{wire.url}{NATIVE_TARGET}")


def test_sigv4_deployment_signs_the_native_request(gateway: Gateway) -> None:
    marker: Final = uuid.uuid4().hex
    with wire_server(respond) as wire, gateway.scenario() as scenario:
        model: Final = scenario.model(
            model=f"bedrock/{GPT}",
            api_key=None,
            aws_access_key_id=ACCESS_KEY,
            aws_secret_access_key=SECRET_KEY,
            aws_region_name="us-east-1",
            aws_bedrock_runtime_endpoint=wire.url,
        )
        response: Final = _chat(gateway, model, marker)
        assert _payload(response)["id"] == f"chatcmpl-{marker}", response.text
        request: Final = _only_request(wire)
        assert (request.method, target_of(request)) == ("POST", NATIVE_TARGET), request.target
        _assert_sigv4_signed(request, NATIVE_TARGET)
        assert _body(request) == _native_body(GPT, marker)
        assert _spend_row(f"chatcmpl-{marker}") == _success_row(model, f"{wire.url}{NATIVE_TARGET}")


def test_blank_api_key_on_a_sigv4_deployment_is_signed_not_sent_as_an_empty_bearer(gateway: Gateway) -> None:
    marker: Final = uuid.uuid4().hex
    with wire_server(respond) as wire, gateway.scenario() as scenario:
        model: Final = scenario.model(
            model=f"bedrock/{GPT}",
            api_key="",
            aws_access_key_id=ACCESS_KEY,
            aws_secret_access_key=SECRET_KEY,
            aws_region_name="us-east-1",
            aws_bedrock_runtime_endpoint=wire.url,
        )
        response: Final = _chat(gateway, model, marker)
        assert _payload(response)["id"] == f"chatcmpl-{marker}", response.text
        request: Final = _only_request(wire)
        assert (request.method, target_of(request)) == ("POST", NATIVE_TARGET), request.target
        _assert_sigv4_signed(request, NATIVE_TARGET)
        assert _body(request) == _native_body(GPT, marker)
        assert _spend_row(f"chatcmpl-{marker}") == _success_row(model, f"{wire.url}{NATIVE_TARGET}")


def test_runtime_endpoint_without_api_base_is_used_natively(gateway: Gateway) -> None:
    marker: Final = uuid.uuid4().hex
    with wire_server(respond) as wire, gateway.scenario() as scenario:
        model: Final = _deployment(scenario, wire, api_base=None)
        response: Final = _chat(gateway, model, marker)
        assert _payload(response)["id"] == f"chatcmpl-{marker}", response.text
        assert _body(_native_request(wire)) == _native_body(GPT, marker)
        assert _spend_row(f"chatcmpl-{marker}") == _success_row(model, f"{wire.url}{NATIVE_TARGET}")


def test_runtime_endpoint_wins_over_an_unrelated_api_base(gateway: Gateway) -> None:
    marker: Final = uuid.uuid4().hex
    with wire_server(respond) as wire, gateway.scenario() as scenario:
        model: Final = _deployment(scenario, wire)
        response: Final = _chat(gateway, model, marker)
        assert _payload(response)["id"] == f"chatcmpl-{marker}", response.text
        assert _body(_native_request(wire)) == _native_body(GPT, marker)
        assert _upstream_requests_mentioning(gateway, marker) == [], response.text
        assert _spend_row(f"chatcmpl-{marker}") == _success_row(model, f"{wire.url}{NATIVE_TARGET}")


@pytest.mark.parametrize("suffix", ["/openai/v1", "/openai/v1/chat/completions"])
def test_api_base_already_naming_the_native_path_is_not_doubled(gateway: Gateway, suffix: str) -> None:
    marker: Final = uuid.uuid4().hex
    with wire_server(respond) as wire, gateway.scenario() as scenario:
        model: Final = scenario.model(model_info=None, **{**GPT_DEPLOYMENT, "api_base": f"{wire.url}{suffix}"})
        response: Final = _chat(gateway, model, marker)
        request: Final = _only_request(wire)
        assert (request.method, request.target) == ("POST", NATIVE_TARGET), response.text
        assert _payload(response)["id"] == f"chatcmpl-{marker}", response.text
        assert _body(request) == _native_body(GPT, marker)
        assert _spend_row(f"chatcmpl-{marker}") == _success_row(model, f"{wire.url}{NATIVE_TARGET}")
