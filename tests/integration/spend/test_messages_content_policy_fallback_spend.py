import json
import time
import uuid
from collections.abc import Callable, Iterator, Mapping
from itertools import count
from typing import Final

import pytest
from integration._support.client import Gateway, eventually, gateway_from_environment, object_value
from integration._support.database import read_rows
from integration._support.mcp import mcp_peer, register_mcp
from integration._support.process import graceful_stop_seconds, owned_proxy_process
from integration._support.wire import Reply, Request, wire_server
from integration.providers._cache_control_marks_support import owned_config
from pydantic import JsonValue

_STATED_COST: Final = 0.03
_FIXED_MARGIN: Final = 0.5
_PERCENTAGE_MARGIN: Final = 0.1
_DISCOUNT: Final = 0.2
_REPLY_SECONDS: Final = 0.4
_TOKENS_A_DAY: Final = 120
_REFUSED_REPLY: Final = 11 * 0.001 + 2 * 0.002
_ANSWER: Final = 12 * 0.01 + 7 * 0.02
_BLOCKED: Final[dict[str, JsonValue]] = {
    "candidates": [{"finishReason": "SAFETY", "index": 0}],
    "usageMetadata": {"promptTokenCount": 9, "totalTokenCount": 9},
}
_ANSWERED: Final[dict[str, JsonValue]] = {
    "type": "message",
    "role": "assistant",
    "model": "claude-haiku-5-5",
    "content": [{"type": "text", "text": "Waves fold light."}],
    "stop_reason": "end_turn",
    "stop_sequence": None,
    "usage": {"input_tokens": 12, "output_tokens": 7},
}


def _respond(request: Request) -> Reply:
    answered: Final = {**_ANSWERED, "id": f"msg_{uuid.uuid4().hex}"}
    return Reply(body=json.dumps(_BLOCKED if "generateContent" in request.target else answered).encode())


@pytest.mark.parametrize("route", ("/v1/messages", "/v1/chat/completions"))
def test_a_blocked_reply_rescued_by_claude_logs_claudes_tokens_on_top_of_the_blocked_attempt(
    gateway: Gateway, route: str
) -> None:
    with wire_server(_respond) as wire, gateway.scenario() as scenario:
        blocked: Final = scenario.model(
            model="gemini/gemini-2.5-flash",
            api_base=wire.url,
            api_key="synthetic-gemini-key",
            input_cost_per_token=0.001,
            output_cost_per_token=0.002,
        )
        rescuer: Final = scenario.model(
            model="anthropic/claude-haiku-5-5",
            api_base=wire.url,
            api_key="synthetic-anthropic-key",
            input_cost_per_token=0.01,
            output_cost_per_token=0.02,
        )
        response: Final = gateway.request(
            "POST",
            route,
            {
                "model": blocked,
                "max_tokens": 64,
                "messages": [{"role": "user", "content": "describe a lighthouse"}],
                "content_policy_fallbacks": [{blocked: [rescuer]}],
            },
        )
        assert response.status_code == 200, response.text
        assert "Waves fold light." in response.text
        rows: Final = eventually(
            lambda: read_rows(
                "SELECT model_group, custom_llm_provider, prompt_tokens, completion_tokens, spend "
                'FROM "LiteLLM_SpendLogs" WHERE model_group IN (%s, %s)',
                (blocked, rescuer),
            ),
            lambda values: len(values) >= 1,
            seconds=70,
        )

        assert [(row["model_group"], row["custom_llm_provider"]) for row in rows] == [(rescuer, "anthropic")]
        assert (rows[0]["prompt_tokens"], rows[0]["completion_tokens"]) == (9 + 12, 7)
        assert float(str(rows[0]["spend"])) == pytest.approx(9 * 0.001 + 12 * 0.01 + 7 * 0.02)
        assert float(response.headers["x-litellm-response-cost"]) == pytest.approx(float(str(rows[0]["spend"])))


def _row_of(group: str) -> dict[str, JsonValue]:
    return eventually(
        lambda: read_rows(
            'SELECT prompt_tokens, completion_tokens, spend FROM "LiteLLM_SpendLogs" WHERE model_group = %s', (group,)
        ),
        lambda values: len(values) >= 1,
        seconds=70,
    )[0]


def test_a_rescue_with_a_gateway_mcp_tool_still_bills_the_blocked_attempt_at_the_models_built_in_price(
    gateway: Gateway,
) -> None:
    with wire_server(_respond) as wire, gateway.scenario() as scenario:
        blocked: Final = scenario.model(
            model="gemini/gemini-2.5-flash",
            api_base=wire.url,
            api_key="synthetic-gemini-key",
            input_cost_per_token=0.001,
            output_cost_per_token=0.002,
        )
        rescuer, direct = (
            scenario.model(model="anthropic/claude-haiku-5-5", api_base=wire.url, api_key="synthetic-anthropic-key")
            for _ in range(2)
        )
        body: Final[dict[str, JsonValue]] = {
            "max_tokens": 64,
            "messages": [{"role": "user", "content": "describe a lighthouse"}],
            "tools": [
                {
                    "type": "mcp",
                    "server_label": "litellm",
                    "server_url": "litellm_proxy",
                    "require_approval": "never",
                }
            ],
        }
        rescued: Final = gateway.request(
            "POST", "/v1/messages", {**body, "model": blocked, "content_policy_fallbacks": [{blocked: [rescuer]}]}
        )
        unblocked: Final = gateway.request("POST", "/v1/messages", {**body, "model": direct})
        assert (rescued.status_code, unblocked.status_code) == (200, 200), rescued.text + unblocked.text

        row: Final = _row_of(rescuer)
        own: Final = _row_of(direct)
        assert float(str(own["spend"])) > 0
        assert (row["prompt_tokens"], row["completion_tokens"]) == (9 + 12, 7)
        assert float(str(row["spend"])) == pytest.approx(9 * 0.001 + float(str(own["spend"])))


def _refuses_or_answers(request: Request) -> Reply:
    if "/refusing/" not in request.target:
        return _respond(request)
    body: Final = json.loads(request.body)
    asks_for_tool: Final = "tools" in body and f"/after-{len(body['messages']) // 2}-tools/" not in request.target
    ending: Final[dict[str, JsonValue]] = (
        {
            "content": [
                {
                    "type": "tool_use",
                    "id": f"toolu_{uuid.uuid4().hex}",
                    "name": body["tools"][0]["name"],
                    "input": {"a": 2, "b": 3},
                }
            ],
            "stop_reason": "tool_use",
        }
        if asks_for_tool
        else {
            "content": [],
            "stop_reason": "refusal",
            "stop_details": {"type": "refusal", "category": None, "explanation": "declined"},
        }
    )
    refused: Final[dict[str, JsonValue]] = {
        "id": f"msg_{uuid.uuid4().hex}",
        **ending,
        "usage": {"input_tokens": 11, "output_tokens": 2},
        **({"cost": 0.03} if "/refusing/edenai" in request.target else {}),
    }
    return Reply(body=json.dumps({**_ANSWERED, **refused}).encode())


@pytest.mark.parametrize(
    ("refusing_model", "refusals"),
    (
        ("anthropic/claude-haiku-5-5", 1),
        ("anthropic/claude-haiku-5-5", 2),
        ("edenai/anthropic/claude-haiku-5-5", 1),
        ("edenai/anthropic/claude-haiku-5-5", 2),
    ),
)
def test_a_refusal_rescued_by_deepseek_bills_each_refusal_once_plus_the_answer(
    gateway: Gateway, refusing_model: str, refusals: int
) -> None:
    with wire_server(_refuses_or_answers) as wire, gateway.scenario() as scenario:
        refused_directly, *refusing = (
            scenario.model(
                model=refusing_model,
                api_base=f"{wire.url}/refusing/{refusing_model.split('/')[0]}",
                api_key="synthetic-refusing-key",
            )
            for _ in range(refusals + 1)
        )
        rescuer, answered_directly = (
            scenario.model(model="deepseek/deepseek-chat", api_base=wire.url, api_key="synthetic-deepseek-key")
            for _ in range(2)
        )
        body: Final[dict[str, JsonValue]] = {
            "max_tokens": 64,
            "messages": [{"role": "user", "content": "describe a lighthouse"}],
        }
        fallbacks: Final[JsonValue] = [{refusing[0]: [*refusing[1:], rescuer]}]
        rescued: Final = gateway.request(
            "POST", "/v1/messages", {**body, "model": refusing[0], "content_policy_fallbacks": fallbacks}
        )
        direct: Final = tuple(
            gateway.request("POST", "/v1/messages", {**body, "model": model})
            for model in (refused_directly, answered_directly)
        )
        assert [reply.status_code for reply in (rescued, *direct)] == [200, 200, 200], rescued.text
        assert "Waves fold light." in rescued.text

        row: Final = _row_of(rescuer)
        refusal, answer = (float(str(_row_of(model)["spend"])) for model in (refused_directly, answered_directly))
        assert refusal > 0
        assert answer > 0
        assert (row["prompt_tokens"], row["completion_tokens"]) == (11 * refusals + 12, 2 * refusals + 7)
        assert float(str(row["spend"])) == pytest.approx(refusal * refusals + answer)


def _calls_the_tool_then_fails_once(turns: Iterator[int]) -> Callable[[Request], Reply]:
    def respond(request: Request) -> Reply:
        turn: Final = next(turns) if "/failing/" in request.target else 2
        if turn == 1:
            return Reply(status=500, body=b'{"type":"error","error":{"type":"api_error","message":"down"}}')
        if turn > 1:
            return Reply(body=json.dumps({**_ANSWERED, "id": f"msg_{uuid.uuid4().hex}"}).encode())
        tool: Final = json.loads(request.body)["tools"][0]["name"]
        call: Final = {"type": "tool_use", "id": f"toolu_{uuid.uuid4().hex}", "name": tool, "input": {"a": 2, "b": 3}}
        reply: Final = {"id": f"msg_{uuid.uuid4().hex}", "content": [call], "stop_reason": "tool_use"}
        return Reply(body=json.dumps({**_ANSWERED, **reply}).encode())

    return respond


@pytest.mark.parametrize("recovery", ("fallback", "retry"))
def test_an_ordinary_error_after_an_mcp_tool_round_leaves_the_answers_row_like_a_direct_request(
    gateway: Gateway, recovery: str
) -> None:
    respond: Final = _calls_the_tool_then_fails_once(count())
    with wire_server(respond) as wire, mcp_peer() as peer, gateway.scenario() as scenario:
        alias: Final = "math" + uuid.uuid4().hex[:8]
        register_mcp(scenario, peer, alias)
        failing: Final = scenario.model(
            model="anthropic/claude-haiku-5-5", api_base=f"{wire.url}/failing", api_key="synthetic-anthropic-key"
        )
        answering, direct = (
            scenario.model(model="anthropic/claude-haiku-5-5", api_base=wire.url, api_key="synthetic-anthropic-key")
            for _ in range(2)
        )
        body: Final[dict[str, JsonValue]] = {
            "max_tokens": 64,
            "messages": [{"role": "user", "content": "add 2 and 3"}],
            "tools": [
                {
                    "type": "mcp",
                    "server_label": "litellm",
                    "server_url": f"litellm_proxy/mcp/{alias}",
                    "require_approval": "never",
                }
            ],
        }
        settings: Final[dict[str, JsonValue]] = (
            {"num_retries": 1} if recovery == "retry" else {"num_retries": 0, "fallbacks": [{failing: [answering]}]}
        )
        recovered: Final = gateway.request("POST", "/v1/messages", {**body, **settings, "model": failing})
        unfailed: Final = gateway.request("POST", "/v1/messages", {**body, "num_retries": 0, "model": direct})
        assert (recovered.status_code, unfailed.status_code) == (200, 200), recovered.text + unfailed.text
        assert "tools/call" in str(peer.drain())

        assert _row_of(failing if recovery == "retry" else answering) == _row_of(direct)


@pytest.mark.parametrize("tool_rounds", (1, 2))
@pytest.mark.parametrize("refusing_model", ("anthropic/claude-haiku-5-5", "edenai/anthropic/claude-haiku-5-5"))
def test_a_refusal_after_mcp_tool_rounds_bills_every_round_plus_the_answer(
    gateway: Gateway, refusing_model: str, tool_rounds: int
) -> None:
    with wire_server(_refuses_or_answers) as wire, mcp_peer() as peer, gateway.scenario() as scenario:
        alias: Final = "math" + uuid.uuid4().hex[:8]
        register_mcp(scenario, peer, alias)
        refusing, refused_directly = (
            scenario.model(
                model=refusing_model,
                api_base=f"{wire.url}/after-{tool_rounds}-tools/refusing/{refusing_model.split('/')[0]}",
                api_key="synthetic-refusing-key",
            )
            for _ in range(2)
        )
        rescuer, answered_directly = (
            scenario.model(model="deepseek/deepseek-chat", api_base=wire.url, api_key="synthetic-deepseek-key")
            for _ in range(2)
        )
        body: Final[dict[str, JsonValue]] = {
            "max_tokens": 64,
            "messages": [{"role": "user", "content": "add 2 and 3"}],
        }
        tool: Final[dict[str, JsonValue]] = {
            "type": "mcp",
            "server_label": "litellm",
            "server_url": f"litellm_proxy/mcp/{alias}",
            "require_approval": "never",
        }
        rescued: Final = gateway.request(
            "POST",
            "/v1/messages",
            {**body, "model": refusing, "tools": [tool], "content_policy_fallbacks": [{refusing: [rescuer]}]},
        )
        direct: Final = tuple(
            gateway.request("POST", "/v1/messages", {**body, "model": model})
            for model in (refused_directly, answered_directly)
        )
        assert [reply.status_code for reply in (rescued, *direct)] == [200, 200, 200], rescued.text
        assert "Waves fold light." in rescued.text
        assert str(peer.drain()).count("tools/call") == tool_rounds

        row: Final = _row_of(rescuer)
        round_cost, answer = (float(str(_row_of(model)["spend"])) for model in (refused_directly, answered_directly))
        rounds: Final = tool_rounds + 1
        assert round_cost > 0
        assert (row["prompt_tokens"], row["completion_tokens"]) == (11 * rounds + 12, 2 * rounds + 7)
        assert float(str(row["spend"])) == pytest.approx(round_cost * rounds + answer)


@pytest.fixture(scope="module")
def configured_gateway(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Gateway]:
    directory: Final = tmp_path_factory.mktemp("refused-replies")
    margin: Final[dict[str, JsonValue]] = {"fixed_amount": _FIXED_MARGIN}
    config: Final = owned_config(
        directory,
        (),
        litellm_settings={
            "cost_margin_config": {"anthropic": margin, "edenai": {**margin, "percentage": _PERCENTAGE_MARGIN}},
            "cost_discount_config": {"edenai": _DISCOUNT},
        },
        router_settings={"optional_pre_call_checks": ["enforce_model_rate_limits"]},
    )
    with (
        gateway_from_environment() as gateway,
        owned_proxy_process(gateway, directory, {}, config=config) as owned,
    ):
        yield owned.gateway


@pytest.mark.timeout(2 * graceful_stop_seconds() + 120)
@pytest.mark.parametrize("tool_rounds", (0, 1))
def test_a_rescued_refusal_with_a_stated_cost_pays_the_providers_fixed_margin_once(
    configured_gateway: Gateway, tool_rounds: int
) -> None:
    with wire_server(_refuses_or_answers) as wire, mcp_peer() as peer, configured_gateway.scenario() as scenario:
        alias: Final = "math" + uuid.uuid4().hex[:8]
        register_mcp(scenario, peer, alias)
        refusing: Final = scenario.model(
            model="edenai/anthropic/claude-haiku-5-5",
            api_base=f"{wire.url}/after-{tool_rounds}-tools/refusing/edenai",
            api_key="synthetic-refusing-key",
        )
        rescuer: Final = scenario.model(
            model="deepseek/deepseek-chat",
            api_base=wire.url,
            api_key="synthetic-deepseek-key",
            input_cost_per_token=0,
            output_cost_per_token=0,
        )
        tool: Final[dict[str, JsonValue]] = {
            "type": "mcp",
            "server_label": "litellm",
            "server_url": f"litellm_proxy/mcp/{alias}",
            "require_approval": "never",
        }
        rescued: Final = configured_gateway.request(
            "POST",
            "/v1/messages",
            {
                "model": refusing,
                "max_tokens": 64,
                "messages": [{"role": "user", "content": "add 2 and 3"}],
                "content_policy_fallbacks": [{refusing: [rescuer]}],
                **({"tools": [tool]} if tool_rounds else {}),
            },
        )
        assert rescued.status_code == 200, rescued.text
        assert "Waves fold light." in rescued.text
        assert str(peer.drain()).count("tools/call") == tool_rounds

        rows: Final = eventually(
            lambda: configured_gateway.rows('SELECT spend FROM "LiteLLM_SpendLogs" WHERE model_group = %s', (rescuer,)),
            lambda values: len(values) >= 1,
            seconds=70,
        )
        stated_costs: Final = 0.03 * (tool_rounds + 1)
        assert float(str(rows[0]["spend"])) == pytest.approx(stated_costs + _FIXED_MARGIN)


def _bridged_refuses_or_answers(request: Request) -> Reply:
    if "/chat/completions" not in request.target:
        return _refuses_or_answers(request)
    body: Final = json.loads(request.body)
    asks_for_tool: Final = f"/after-{len(body['messages']) // 2}-tools/" not in request.target
    message: Final[dict[str, JsonValue]] = (
        {
            "tool_calls": [
                {
                    "id": f"call_{uuid.uuid4().hex}",
                    "type": "function",
                    "function": {"name": body["tools"][0]["function"]["name"], "arguments": '{"a": 2, "b": 3}'},
                }
            ]
        }
        if asks_for_tool
        else {"refusal": "declined"}
    )
    completion: Final = {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": 1,
        "model": "scripted",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": None, **message},
                "finish_reason": "tool_calls" if asks_for_tool else "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 11,
            "completion_tokens": 2,
            "total_tokens": 13,
            "completion_tokens_details": {"reasoning_tokens": 1},
        },
    }
    return Reply(body=json.dumps(completion).encode())


def _slowly_refuses_or_answers(request: Request) -> Reply:
    if "/refusing/" in request.target:
        time.sleep(_REPLY_SECONDS)
    return _bridged_refuses_or_answers(request)


def _refuses_with_a_cached_count_as_text(request: Request) -> Reply:
    reply: Final = _refuses_or_answers(request)
    body: Final = object_value(json.loads(reply.body))
    usage: Final = {**object_value(body["usage"]), "cache_read_input_tokens": "7"}
    return Reply(body=json.dumps({**body, "usage": usage}).encode()) if "/refusing/" in request.target else reply


def _refuses_or_rejects(request: Request) -> Reply:
    if "/refusing/" in request.target:
        return _refuses_or_answers(request)
    return Reply(status=401, body=b'{"type":"error","error":{"type":"authentication_error","message":"no"}}')


def _tool_request(alias: str, refusing: str, rescuer: str) -> dict[str, JsonValue]:
    return {
        "model": refusing,
        "max_tokens": 64,
        "messages": [{"role": "user", "content": f"add 2 and 3 {uuid.uuid4().hex}"}],
        "content_policy_fallbacks": [{refusing: [rescuer]}],
        "tools": [
            {
                "type": "mcp",
                "server_label": "litellm",
                "server_url": f"litellm_proxy/mcp/{alias}",
                "require_approval": "never",
            }
        ],
    }


def _await_key_spend(gateway: Gateway, key: str, expected: float) -> None:
    eventually(
        lambda: float(str(object_value(gateway.get("/key/info", {"key": key})["info"])["spend"])),
        lambda spend: spend == pytest.approx(expected),
        seconds=70,
    )


def _rows_of(gateway: Gateway, group: str, count: int) -> list[dict[str, JsonValue]]:
    return eventually(
        lambda: gateway.rows(
            'SELECT total_tokens, spend, metadata FROM "LiteLLM_SpendLogs" WHERE model_group = %s', (group,)
        ),
        lambda rows: len(rows) >= count,
        seconds=70,
    )


def test_a_refused_tool_loop_over_the_chat_bridge_charges_every_reply_with_its_reasoning_tokens(
    gateway: Gateway,
) -> None:
    with wire_server(_bridged_refuses_or_answers) as wire, mcp_peer() as peer, gateway.scenario() as scenario:
        alias: Final = "math" + uuid.uuid4().hex[:8]
        register_mcp(scenario, peer, alias, allow_all_keys=True)
        refusing: Final = scenario.model(
            model="hosted_vllm/scripted",
            api_base=f"{wire.url}/after-2-tools/refusing/v1",
            api_key="synthetic-refusing-key",
            input_cost_per_token=0.001,
            output_cost_per_token=0.002,
        )
        rescuer: Final = scenario.model(
            model="anthropic/claude-haiku-5-5",
            api_base=wire.url,
            api_key="synthetic-anthropic-key",
            input_cost_per_token=0.01,
            output_cost_per_token=0.02,
        )
        key: Final = scenario.key()
        rescued: Final = gateway.request("POST", "/v1/messages", _tool_request(alias, refusing, rescuer), key=key)
        assert rescued.status_code == 200, rescued.text
        assert "Waves fold light." in rescued.text

        row: Final = _rows_of(gateway, rescuer, 1)[0]
        metadata: Final = row["metadata"]
        usage: Final = object_value(
            object_value(json.loads(metadata) if isinstance(metadata, str) else metadata)["usage_object"]
        )
        assert row["total_tokens"] == 3 * 13 + 19
        assert object_value(usage["completion_tokens_details"])["reasoning_tokens"] == 3
        assert float(str(row["spend"])) == pytest.approx(3 * _REFUSED_REPLY + _ANSWER)
        _await_key_spend(gateway, key, 3 * _REFUSED_REPLY + _ANSWER)


@pytest.mark.parametrize("refusing_model", ("anthropic/claude-haiku-5-5", "hosted_vllm/scripted"))
def test_a_refused_tool_loop_priced_per_second_pays_for_the_time_of_every_reply(
    gateway: Gateway, refusing_model: str
) -> None:
    with wire_server(_slowly_refuses_or_answers) as wire, mcp_peer() as peer, gateway.scenario() as scenario:
        alias: Final = "math" + uuid.uuid4().hex[:8]
        register_mcp(scenario, peer, alias, allow_all_keys=True)
        refusing: Final = scenario.model(
            model=refusing_model,
            api_base=f"{wire.url}/after-2-tools/refusing/{'v1' if 'vllm' in refusing_model else 'anthropic'}",
            api_key="synthetic-refusing-key",
            input_cost_per_second=1.0,
        )
        rescuer: Final = scenario.model(
            model="anthropic/claude-haiku-5-5",
            api_base=wire.url,
            api_key="synthetic-anthropic-key",
            input_cost_per_token=0,
            output_cost_per_token=0,
        )
        started: Final = time.monotonic()
        rescued: Final = gateway.request("POST", "/v1/messages", _tool_request(alias, refusing, rescuer))
        waited: Final = time.monotonic() - started
        assert rescued.status_code == 200, rescued.text

        assert 3 * _REPLY_SECONDS <= float(str(_row_of(rescuer)["spend"])) <= waited


def test_a_refused_tool_loop_whose_fallback_fails_still_charges_the_key_for_every_reply(gateway: Gateway) -> None:
    with wire_server(_refuses_or_rejects) as wire, mcp_peer() as peer, gateway.scenario() as scenario:
        alias: Final = "math" + uuid.uuid4().hex[:8]
        register_mcp(scenario, peer, alias, allow_all_keys=True)
        refusing, failing = (
            scenario.model(
                model="anthropic/claude-haiku-5-5",
                api_base=f"{wire.url}{path}",
                api_key="synthetic-anthropic-key",
                input_cost_per_token=0.001,
                output_cost_per_token=0.002,
            )
            for path in ("/after-1-tools/refusing/anthropic", "")
        )
        key: Final = scenario.key()
        failed: Final = gateway.request("POST", "/v1/messages", _tool_request(alias, refusing, failing), key=key)
        assert failed.status_code >= 400, failed.text
        assert str(peer.drain()).count("tools/call") == 1
        _await_key_spend(gateway, key, 2 * _REFUSED_REPLY)


def test_a_refusal_with_a_cached_token_count_sent_as_text_does_not_fail_the_rescued_request(gateway: Gateway) -> None:
    with wire_server(_refuses_with_a_cached_count_as_text) as wire, mcp_peer() as peer, gateway.scenario() as scenario:
        alias: Final = "math" + uuid.uuid4().hex[:8]
        register_mcp(scenario, peer, alias, allow_all_keys=True)
        refusing, rescuer = (
            scenario.model(
                model="anthropic/claude-haiku-5-5",
                api_base=f"{wire.url}{path}",
                api_key="synthetic-anthropic-key",
                input_cost_per_token=0.01,
                output_cost_per_token=0.02,
            )
            for path in ("/after-1-tools/refusing/anthropic", "")
        )
        rescued: Final = gateway.request("POST", "/v1/messages", _tool_request(alias, refusing, rescuer))
        assert rescued.status_code == 200, rescued.text
        assert "Waves fold light." in rescued.text
        assert float(str(_row_of(rescuer)["spend"])) >= _ANSWER - 1e-9


def test_a_refused_tool_loop_does_not_charge_again_for_the_replies_the_cache_served(gateway: Gateway) -> None:
    with wire_server(_refuses_or_answers) as wire, mcp_peer() as peer, gateway.scenario() as scenario:
        alias: Final = "math" + uuid.uuid4().hex[:8]
        register_mcp(scenario, peer, alias, allow_all_keys=True)
        refusing: Final = scenario.model(
            model="anthropic/claude-haiku-5-5",
            api_base=f"{wire.url}/after-1-tools/refusing/anthropic",
            api_key="synthetic-anthropic-key",
            input_cost_per_token=0.001,
            output_cost_per_token=0.002,
        )
        rescuer: Final = scenario.model(
            model="anthropic/claude-haiku-5-5",
            api_base=wire.url,
            api_key="synthetic-anthropic-key",
            input_cost_per_token=0.01,
            output_cost_per_token=0.02,
        )
        key: Final = scenario.key()
        body: Final = _tool_request(alias, refusing, rescuer)
        first: Final = gateway.request("POST", "/v1/messages", body, key=key)
        assert first.status_code == 200, first.text
        _await_key_spend(gateway, key, 2 * _REFUSED_REPLY + _ANSWER)

        wire.drain()
        second: Final = gateway.request("POST", "/v1/messages", body, key=key)
        assert second.status_code == 200, second.text
        assert [("/refusing/" in request.target) for request in wire.drain()] == [True]
        _await_key_spend(gateway, key, 3 * _REFUSED_REPLY + _ANSWER)


@pytest.mark.timeout(2 * graceful_stop_seconds() + 120)
def test_a_refused_tool_loop_with_its_own_price_pays_that_price_and_one_fixed_margin(
    configured_gateway: Gateway,
) -> None:
    with wire_server(_refuses_or_answers) as wire, mcp_peer() as peer, configured_gateway.scenario() as scenario:
        alias: Final = "math" + uuid.uuid4().hex[:8]
        register_mcp(scenario, peer, alias, allow_all_keys=True)
        refusing: Final = scenario.model(
            model="anthropic/claude-haiku-5-5",
            api_base=f"{wire.url}/after-2-tools/refusing/anthropic",
            api_key="synthetic-refusing-key",
            input_cost_per_token=0.001,
            output_cost_per_token=0.002,
        )
        rescuer: Final = scenario.model(
            model="deepseek/deepseek-chat",
            api_base=wire.url,
            api_key="synthetic-deepseek-key",
            input_cost_per_token=0.01,
            output_cost_per_token=0.02,
        )
        rescued: Final = configured_gateway.request("POST", "/v1/messages", _tool_request(alias, refusing, rescuer))
        assert rescued.status_code == 200, rescued.text

        spend: Final = float(str(_rows_of(configured_gateway, rescuer, 1)[0]["spend"]))
        assert spend == pytest.approx(3 * _REFUSED_REPLY + _FIXED_MARGIN + _ANSWER)


def _edenai_refuses_or_answers(request: Request) -> Reply:
    reply: Final = _refuses_or_answers(request)
    return Reply(body=json.dumps({**object_value(json.loads(reply.body)), "cost": _STATED_COST}).encode())


@pytest.mark.timeout(2 * graceful_stop_seconds() + 120)
@pytest.mark.parametrize("tool_rounds", (0, 1))
@pytest.mark.parametrize("refusals", (1, 2))
def test_an_edenai_refusal_on_a_deployment_with_its_own_price_pays_that_price_with_its_margin_and_discount(
    configured_gateway: Gateway, refusals: int, tool_rounds: int
) -> None:
    with wire_server(_edenai_refuses_or_answers) as wire, mcp_peer() as peer, configured_gateway.scenario() as scenario:
        alias: Final = "math" + uuid.uuid4().hex[:8]
        register_mcp(scenario, peer, alias, allow_all_keys=True)
        *refusing, rescuer = (
            scenario.model(
                model="edenai/anthropic/claude-haiku-5-5",
                api_base=f"{wire.url}{path}",
                api_key="synthetic-edenai-key",
                input_cost_per_token=0.001,
                output_cost_per_token=0.002,
            )
            for path in (*(f"/after-{tool_rounds}-tools/refusing/edenai" for _ in range(refusals)), "")
        )
        request: Final = {
            **_tool_request(alias, refusing[0], rescuer),
            "content_policy_fallbacks": [{refusing[0]: [*refusing[1:], rescuer]}],
        }
        body: Final = {key: value for key, value in request.items() if tool_rounds or key != "tools"}
        rescued: Final = configured_gateway.request("POST", "/v1/messages", body)
        assert rescued.status_code == 200, rescued.text
        assert "Waves fold light." in rescued.text
        assert str(peer.drain()).count("tools/call") == tool_rounds * refusals

        adjusted_reply: Final = _REFUSED_REPLY * (1 - _DISCOUNT) * (1 + _PERCENTAGE_MARGIN)
        spend: Final = float(str(_rows_of(configured_gateway, rescuer, 1)[0]["spend"]))
        assert spend == pytest.approx(refusals * ((tool_rounds + 1) * adjusted_reply + _FIXED_MARGIN) + _STATED_COST)


def _served_before_the_limit(
    gateway: Gateway, group: str, body: Mapping[str, JsonValue], route: str = "/v1/messages"
) -> int:
    for served in range(8):
        reply = gateway.request("POST", route, {**body, "cache": {"no-cache": True}})
        if reply.status_code != 200:
            assert "tpd" in reply.text.lower(), reply.text
            return served
        _rows_of(gateway, group, served + 1)
    return 8


@pytest.mark.timeout(2 * graceful_stop_seconds() + 300)
def test_refused_tool_rounds_do_not_use_up_the_answering_deployments_token_limit(configured_gateway: Gateway) -> None:
    with wire_server(_refuses_or_answers) as wire, mcp_peer() as peer, configured_gateway.scenario() as scenario:
        alias: Final = "math" + uuid.uuid4().hex[:8]
        register_mcp(scenario, peer, alias, allow_all_keys=True)

        def served_after(tool_rounds: int) -> int:
            refusing: Final = scenario.model(
                model="anthropic/claude-haiku-5-5",
                api_base=f"{wire.url}/after-{tool_rounds}-tools/refusing/anthropic",
                api_key="synthetic-anthropic-key",
            )
            rescuer: Final = scenario.model(
                model="deepseek/deepseek-chat",
                api_base=wire.url,
                api_key="synthetic-deepseek-key",
                tpd=_TOKENS_A_DAY,
            )
            return _served_before_the_limit(configured_gateway, rescuer, _tool_request(alias, refusing, rescuer))

        served_without_rounds: Final = served_after(0)
        assert served_without_rounds > 2
        assert (served_after(1), served_after(4)) == (served_without_rounds, served_without_rounds)


@pytest.mark.timeout(2 * graceful_stop_seconds() + 120)
@pytest.mark.parametrize("route", ("/v1/messages", "/v1/chat/completions"))
def test_a_client_cannot_hide_its_tokens_from_a_deployment_limit_by_naming_them_refused(
    configured_gateway: Gateway, route: str
) -> None:
    with wire_server(_respond) as wire, configured_gateway.scenario() as scenario:
        limited: Final = scenario.model(
            model="anthropic/claude-haiku-5-5",
            api_base=wire.url,
            api_key="synthetic-anthropic-key",
            tpd=_TOKENS_A_DAY,
        )
        forged: Final[JsonValue] = [{"prompt_tokens": 12, "completion_tokens": 7, "total_tokens": 19}]
        body: Final[dict[str, JsonValue]] = {
            "model": limited,
            "max_tokens": 64,
            "messages": [{"role": "user", "content": "describe a lighthouse"}],
            "refused_tool_rounds": forged,
            "litellm_metadata": {"refused_tool_rounds": forged},
        }
        assert _served_before_the_limit(configured_gateway, limited, body, route) == _TOKENS_A_DAY // 19 + 1
