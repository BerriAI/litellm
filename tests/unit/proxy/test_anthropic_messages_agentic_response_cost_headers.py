from __future__ import annotations

import asyncio
import contextvars
import gc
import json
import math
import threading
import uuid
import weakref
from collections.abc import Mapping
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Final
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from fastapi import Request, Response

import litellm
from litellm._internal_context import (
    in_post_response_phase,
    internal_sub_call,
    mirrored_call,
    outside_mirrored_call,
    post_response_phase,
)
from litellm.cost.shared.finalization import FinalizedCost
from litellm.integrations.custom_logger import CustomLogger
from litellm.integrations.websearch_interception.handler import WebSearchInterceptionLogger
from litellm.litellm_core_utils.litellm_logging import Logging as LiteLLMLoggingObj
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.llms.custom_httpx.llm_http_handler import BaseLLMHTTPHandler
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.common_request_processing import ProxyBaseLLMRequestProcessing, cost_headers
from litellm.responses.streaming_iterator import drain_logging_tasks
from litellm.rust_bridge.host import callbacks_legacy_python
from litellm.types.integrations.custom_logger import AgenticLoopPlan
from litellm.types.router import SearchToolLiteLLMParams, SearchToolTypedDict
from litellm.types.utils import CachingDetails, CallTypes, CostBreakdown, ModelResponse, SearchProviders, Usage

_INPUT_PRICE: Final = 0.000003
_OUTPUT_PRICE: Final = 0.000015


def _make_user_key(spend: float = 0.0) -> UserAPIKeyAuth:
    return UserAPIKeyAuth(api_key="sk-test-key", spend=spend)


def _start_mock_bedrock_and_searxng_server(
    rounds: tuple[tuple[int, int, str], ...],
) -> tuple[ThreadingHTTPServer, str, list[str]]:
    """Spin up a local HTTP server mimicking Bedrock Invoke (/model/.../invoke) and SearXNG (/search)."""
    served_ids: Final[list[str]] = []
    model_call_index: Final[list[int]] = [0]

    class _Handler(BaseHTTPRequestHandler):
        def _send_json(self, obj: Mapping[str, object]) -> None:
            body: Final = json.dumps(obj).encode("utf-8")
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            self._send_json(
                {
                    "results": [
                        {
                            "title": "Test Result",
                            "url": "https://example.test/doc",
                            "content": "Synthetic search snippet",
                        }
                    ]
                }
            )

        def do_POST(self) -> None:
            length: Final = int(self.headers.get("content-length", "0"))
            _ = self.rfile.read(length)
            idx: Final = min(model_call_index[0], len(rounds) - 1)
            model_call_index[0] += 1
            in_tok, out_tok, mode = rounds[idx]
            msg_id: Final = f"msg_round{idx + 1}_{uuid.uuid4().hex[:8]}"
            served_ids.append(msg_id)
            if mode == "tool_use":
                content: list[dict[str, object]] = [
                    {
                        "type": "tool_use",
                        "id": f"toolu_{idx + 1}",
                        "name": "litellm_web_search",
                        "input": {"query": f"query round {idx + 1}"},
                    }
                ]
                stop_reason = "tool_use"
            else:
                content = [{"type": "text", "text": "Final grounded answer"}]
                stop_reason = "end_turn"
            self._send_json(
                {
                    "id": msg_id,
                    "type": "message",
                    "role": "assistant",
                    "model": "claude-sonnet-4-5-20250929",
                    "content": content,
                    "stop_reason": stop_reason,
                    "stop_sequence": None,
                    "usage": {"input_tokens": in_tok, "output_tokens": out_tok},
                }
            )

        def log_message(self, format: str, *args: object) -> None:
            return None

    server: Final = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port: Final = server.server_address[1]
    thread: Final = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, f"http://127.0.0.1:{port}", served_ids


class _RecordingSuccessLogger(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.logged_rows: list[tuple[str, str, float]] = []

    async def async_log_success_event(
        self, kwargs: dict[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        sl_obj = kwargs.get("standard_logging_object")
        if isinstance(sl_obj, Mapping):
            self.logged_rows.append(
                (
                    str(sl_obj.get("call_type", "")),
                    str(sl_obj.get("id", "")),
                    float(sl_obj.get("response_cost") or 0.0),
                )
            )


def _make_request() -> Request:
    return Request(
        {
            "type": "http",
            "method": "POST",
            "path": "/v1/messages",
            "headers": [(b"content-type", b"application/json")],
            "query_string": b"",
            "client": ("127.0.0.1", 12345),
            "server": ("127.0.0.1", 4000),
            "scheme": "http",
        }
    )


def _make_proxy_logging_obj() -> MagicMock:
    proxy_logging_obj: Final = MagicMock()
    proxy_logging_obj.pre_call_hook = AsyncMock(side_effect=lambda user_api_key_dict, data, call_type, **_kwargs: data)
    proxy_logging_obj.during_call_hook = AsyncMock(return_value=None)
    proxy_logging_obj.post_call_success_hook = AsyncMock(
        side_effect=lambda data, user_api_key_dict, response, **_kwargs: response
    )
    proxy_logging_obj.post_call_response_headers_hook = AsyncMock(return_value={})
    proxy_logging_obj.update_request_status = AsyncMock(return_value=None)
    proxy_logging_obj.internal_usage_cache = MagicMock()
    proxy_logging_obj.internal_usage_cache.dual_cache = MagicMock()
    proxy_logging_obj.internal_usage_cache.dual_cache.redis_cache = None
    return proxy_logging_obj


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("rounds", "search_cost", "expected_total", "expected_input", "expected_output"),
    [
        (
            ((100, 10, "end_turn"),),
            0.0,
            0.00045,
            0.0003,
            0.00015,
        ),
        (
            ((100, 10, "tool_use"), (300, 30, "end_turn")),
            0.0,
            0.0018,
            0.0012,
            0.0006,
        ),
        (
            ((100, 10, "tool_use"), (200, 20, "tool_use"), (300, 30, "end_turn")),
            0.0,
            0.0027,
            0.0018,
            0.0009,
        ),
        (
            ((100, 10, "tool_use"), (300, 30, "end_turn")),
            0.005,
            0.0068,
            0.0062,
            0.0006,
        ),
    ],
    ids=[
        "single_round_control",
        "two_rounds_free_search",
        "three_rounds_free_search",
        "two_rounds_paid_search",
    ],
)
async def test_non_streaming_anthropic_messages_websearch_reports_full_request_cost_headers_without_double_billing(
    monkeypatch: pytest.MonkeyPatch,
    rounds: tuple[tuple[int, int, str], ...],
    search_cost: float,
    expected_total: float,
    expected_input: float,
    expected_output: float,
) -> None:
    server, base_url, served_ids = _start_mock_bedrock_and_searxng_server(rounds)
    try:
        ws_logger: Final = WebSearchInterceptionLogger(
            enabled_providers=["bedrock"],
            search_tool_name="mock-search",
        )
        recorder: Final = _RecordingSuccessLogger()
        monkeypatch.setattr(litellm, "callbacks", [ws_logger, recorder])
        monkeypatch.setattr(litellm, "_async_success_callback", [recorder])

        search_tool_params: SearchToolLiteLLMParams
        if search_cost > 0:
            search_tool_params = {
                "search_provider": SearchProviders.SEARXNG,
                "api_base": base_url,
                "input_cost_per_query": search_cost,
            }
        else:
            search_tool_params = {
                "search_provider": SearchProviders.SEARXNG,
                "api_base": base_url,
            }
        mock_search_tools: Final[list[SearchToolTypedDict]] = [
            {
                "search_tool_name": "mock-search",
                "litellm_params": search_tool_params,
            }
        ]

        router: Final = litellm.Router(
            model_list=[
                {
                    "model_name": "claude-mock",
                    "litellm_params": {
                        "model": "bedrock/invoke/anthropic.claude-sonnet-4-5-20250929-v1:0",
                        "aws_access_key_id": "AKIAFAKE",
                        "aws_secret_access_key": "fakefake",
                        "aws_region_name": "us-east-1",
                        "api_base": base_url,
                        "input_cost_per_token": _INPUT_PRICE,
                        "output_cost_per_token": _OUTPUT_PRICE,
                    },
                }
            ],
            search_tools=mock_search_tools,
        )

        request_data: dict[str, object] = {
            "model": "claude-mock",
            "max_tokens": 200,
            "stream": False,
            "messages": [{"role": "user", "content": "search the web"}],
            "tools": [{"type": "web_search_20250305", "name": "web_search", "max_uses": 3}],
        }
        processor: Final = ProxyBaseLLMRequestProcessing(data=request_data, route_type="anthropic_messages")
        fastapi_response: Final = Response()
        initial_spend: Final = 1.25
        user_key: Final = _make_user_key(spend=initial_spend)
        proxy_logging_obj: Final = _make_proxy_logging_obj()

        import litellm.proxy.proxy_server as proxy_server_mod

        monkeypatch.setattr(proxy_server_mod, "proxy_logging_obj", proxy_logging_obj)
        monkeypatch.setattr(proxy_server_mod, "llm_router", router)

        from litellm.proxy.proxy_server import ProxyConfig

        proxy_config: Final = ProxyConfig()

        result: Final = await processor.base_process_llm_request(
            request=_make_request(),
            fastapi_response=fastapi_response,
            user_api_key_dict=user_key,
            route_type="anthropic_messages",
            proxy_logging_obj=proxy_logging_obj,
            llm_router=router,
            general_settings={},
            proxy_config=proxy_config,
            select_data_generator=None,
            model=None,
            user_model=None,
            user_temperature=None,
            user_request_timeout=None,
            user_max_tokens=None,
            user_api_base=None,
            version="test",
        )

        assert isinstance(result, dict)
        assert result["id"] == served_ids[-1]
        assert len(served_ids) == len(rounds)

        headers: Final = fastapi_response.headers
        assert float(headers["x-litellm-response-cost"]) == pytest.approx(expected_total)
        assert float(headers["x-litellm-response-cost-input"]) == pytest.approx(expected_input)
        assert float(headers["x-litellm-response-cost-output"]) == pytest.approx(expected_output)
        assert float(headers["x-litellm-response-cost-original"]) == pytest.approx(expected_total)
        assert float(headers["x-litellm-key-spend"]) == pytest.approx(initial_spend + expected_total)
        component_sum: Final = (
            float(headers["x-litellm-response-cost-input"])
            + float(headers["x-litellm-response-cost-output"])
            + float(headers.get("x-litellm-response-cost-tool-usage", "0.0"))
        )
        assert component_sum == pytest.approx(float(headers["x-litellm-response-cost"]))

        # Round 1's own finalized_cost MUST stay Round 1's single-call cost ($0.00045)
        # so LiteLLM_SpendLogs and spend counters never double-bill follow-up rounds.
        outer_logging_obj = processor.data["litellm_logging_obj"]
        assert isinstance(outer_logging_obj, LiteLLMLoggingObj)
        assert outer_logging_obj.finalized_cost is not None
        assert outer_logging_obj.finalized_cost.amount == pytest.approx(0.00045)
        assert outer_logging_obj.served_agentic_follow_up is (len(rounds) > 1)
        if len(rounds) == 1:
            assert outer_logging_obj.agentic_subcall_costs == ()

        # Flush background logging tasks and verify each model round + search call logged its own
        # spend row whose sum equals x-litellm-response-cost with zero double-billing.
        await drain_logging_tasks(timeout=math.inf)
        await GLOBAL_LOGGING_WORKER.flush()
        expected_rows: Final = len(rounds) + (len(rounds) - 1)
        assert len(recorder.logged_rows) == expected_rows
        assert sum(cost for _, _, cost in recorder.logged_rows) == pytest.approx(expected_total)
        model_rows: Final = [row for row in recorder.logged_rows if row[0] == CallTypes.anthropic_messages.value]
        assert len(model_rows) == len(rounds)
        assert {row[1] for row in model_rows} == set(served_ids)
    finally:
        await drain_logging_tasks(timeout=math.inf)
        await GLOBAL_LOGGING_WORKER.flush()
        server.shutdown()
        server.server_close()


def test_get_custom_headers_preserves_breakdown_with_cached_subcall_and_applies_customer_margin() -> None:
    from litellm.litellm_core_utils.litellm_logging import AgenticSubCallCost

    logging_obj: Final = LiteLLMLoggingObj(
        model="bedrock/invoke/eu.anthropic.claude-sonnet-4-5-20250929-v1:0",
        messages=[],
        stream=False,
        call_type=CallTypes.anthropic_messages.value,
        start_time=datetime.now(timezone.utc),
        litellm_call_id="call-margin-test",
        function_id="fn-margin-test",
    )
    logging_obj.record_finalized_cost(
        FinalizedCost(
            amount=0.000495,
            breakdown={
                "input_cost": 0.0003,
                "output_cost": 0.00015,
                "original_cost": 0.00045,
                "customer_margin_percent": 0.1,
                "customer_margin_amount": 0.000045,
                "total_cost": 0.000495,
            },
            allowance_discount=0.0,
        )
    )
    logging_obj.agentic_subcall_costs = (
        AgenticSubCallCost(
            cost=0.00135,
            cost_breakdown=CostBreakdown(
                input_cost=0.0009,
                output_cost=0.00045,
                original_cost=0.00135,
                total_cost=0.00135,
            ),
        ),
        AgenticSubCallCost(cost=0.0, cost_breakdown=None),
    )

    headers: Final = ProxyBaseLLMRequestProcessing.get_custom_headers(
        user_api_key_dict=_make_user_key(spend=0.5),
        call_id="call-margin-test",
        response_cost=logging_obj.finalized_cost.amount if logging_obj.finalized_cost else 0.0,
        litellm_logging_obj=logging_obj,
    )

    assert float(headers["x-litellm-response-cost"]) == pytest.approx(0.00198)
    assert float(headers["x-litellm-response-cost-input"]) == pytest.approx(0.0012)
    assert float(headers["x-litellm-response-cost-output"]) == pytest.approx(0.0006)
    assert float(headers["x-litellm-response-cost-original"]) == pytest.approx(0.0018)
    assert float(headers["x-litellm-key-spend"]) == pytest.approx(0.5 + 0.00198)


def test_get_custom_headers_omits_partial_breakdown_when_nonzero_model_subcall_lacks_breakdown() -> None:
    from litellm.litellm_core_utils.litellm_logging import AgenticSubCallCost

    logging_obj: Final = LiteLLMLoggingObj(
        model="anthropic/claude-sonnet-4-5",
        messages=[],
        stream=False,
        call_type=CallTypes.anthropic_messages.value,
        start_time=datetime.now(timezone.utc),
        litellm_call_id="call-partial-breakdown",
        function_id="fn-partial-breakdown",
    )
    logging_obj.cost_breakdown = CostBreakdown(
        input_cost=0.0003,
        output_cost=0.00015,
        original_cost=0.00045,
        total_cost=0.00045,
    )
    logging_obj.agentic_subcall_costs = (AgenticSubCallCost(cost=0.00135, cost_breakdown=None, is_search=False),)

    headers: Final = ProxyBaseLLMRequestProcessing.get_custom_headers(
        user_api_key_dict=_make_user_key(),
        call_id="call-partial-breakdown",
        response_cost=0.00045,
        litellm_logging_obj=logging_obj,
    )

    assert float(headers["x-litellm-response-cost"]) == pytest.approx(0.0018)
    assert "x-litellm-response-cost-input" not in headers
    assert "x-litellm-response-cost-output" not in headers


def test_get_custom_headers_does_not_emit_partial_cost_on_streaming_empty_response_cost() -> None:
    from litellm.litellm_core_utils.litellm_logging import AgenticSubCallCost

    logging_obj: Final = LiteLLMLoggingObj(
        model="anthropic/claude-sonnet-4-5",
        messages=[],
        stream=True,
        call_type=CallTypes.anthropic_messages.value,
        start_time=datetime.now(timezone.utc),
        litellm_call_id="call-stream-empty",
        function_id="fn-stream-empty",
    )
    logging_obj.agentic_subcall_costs = (AgenticSubCallCost(cost=0.00135, cost_breakdown=None),)

    headers: Final = ProxyBaseLLMRequestProcessing.get_custom_headers(
        user_api_key_dict=_make_user_key(),
        call_id="call-stream-empty",
        response_cost="",
        litellm_logging_obj=logging_obj,
    )

    assert "x-litellm-response-cost" not in headers


@pytest.mark.asyncio
async def test_legacy_async_run_agentic_loop_collects_subcall_costs(monkeypatch: pytest.MonkeyPatch) -> None:
    server, base_url, _ = _start_mock_bedrock_and_searxng_server(((300, 30, "end_turn"),))
    try:

        class _LegacyLoopLogger(CustomLogger):
            async def async_should_run_agentic_loop(
                self,
                response: object,
                model: str,
                messages: list[dict],
                tools: object,
                stream: bool,
                custom_llm_provider: str,
                kwargs: dict[str, object],
            ) -> tuple[bool, object]:
                if kwargs.get("_agentic_loop_depth", 0):
                    return False, {}
                return True, {"tool_calls": [{"id": "toolu_1", "name": "custom_tool", "input": {}}]}

            async def async_run_agentic_loop(
                self,
                tools: dict,
                model: str,
                messages: list[dict],
                response: object,
                anthropic_messages_provider_config: object,
                anthropic_messages_optional_request_params: Mapping[str, object],
                logging_obj: object,
                stream: bool,
                kwargs: Mapping[str, object],
            ) -> object:
                from litellm.anthropic_interface import messages as anthropic_messages

                return await anthropic_messages.acreate(
                    model="bedrock/invoke/anthropic.claude-sonnet-4-5-20250929-v1:0",
                    max_tokens=200,
                    messages=[{"role": "user", "content": "follow up"}],
                    aws_access_key_id="AKIAFAKE",
                    aws_secret_access_key="fakefake",
                    aws_region_name="us-east-1",
                    api_base=base_url,
                    input_cost_per_token=_INPUT_PRICE,
                    output_cost_per_token=_OUTPUT_PRICE,
                    _agentic_loop_depth=1,
                )

        monkeypatch.setattr(litellm, "callbacks", [_LegacyLoopLogger()])
        outer_logging_obj: Final = LiteLLMLoggingObj(
            model="eu.anthropic.claude-sonnet-4-5-20250929-v1:0",
            messages=[{"role": "user", "content": "hi"}],
            stream=False,
            call_type=CallTypes.anthropic_messages.value,
            start_time=datetime.now(timezone.utc),
            litellm_call_id="call-legacy-loop",
            function_id="fn-legacy-loop",
        )
        initial_response: Final = {
            "id": "msg_initial",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-4-5-20250929",
            "content": [{"type": "tool_use", "id": "toolu_1", "name": "custom_tool", "input": {}}],
            "stop_reason": "tool_use",
            "stop_sequence": None,
            "usage": {"input_tokens": 100, "output_tokens": 10},
        }
        provider_config: Final = MagicMock()

        result: Final = await BaseLLMHTTPHandler()._call_agentic_completion_hooks(
            response=initial_response,
            model="eu.anthropic.claude-sonnet-4-5-20250929-v1:0",
            messages=[{"role": "user", "content": "hi"}],
            anthropic_messages_provider_config=provider_config,
            anthropic_messages_optional_request_params={"max_tokens": 200},
            logging_obj=outer_logging_obj,
            stream=False,
            custom_llm_provider="bedrock",
            kwargs={},
        )

        assert isinstance(result, dict)
        assert len(outer_logging_obj.agentic_subcall_costs) == 1
        assert outer_logging_obj.agentic_subcall_costs[0].cost == pytest.approx(0.00135)
    finally:
        server.shutdown()
        server.server_close()


def test_rust_bridge_async_success_handler_records_subcall_cost_once() -> None:
    from litellm._internal_context import collect_agentic_subcall_costs

    root_logging_obj: Final = LiteLLMLoggingObj(
        model="eu.anthropic.claude-sonnet-4-5-20250929-v1:0",
        messages=[],
        stream=False,
        call_type=CallTypes.anthropic_messages.value,
        start_time=datetime.now(timezone.utc),
        litellm_call_id="call-root-rust",
        function_id="fn-root-rust",
    )
    sub_logging_obj: Final = LiteLLMLoggingObj(
        model="anthropic.claude-sonnet-4-5-20250929-v1:0",
        messages=[],
        stream=False,
        call_type=CallTypes.anthropic_messages.value,
        start_time=datetime.now(timezone.utc),
        litellm_call_id="call-sub-rust",
        function_id="fn-sub-rust",
    )
    sub_logging_obj.update_from_kwargs(
        kwargs={},
        model="anthropic.claude-sonnet-4-5-20250929-v1:0",
        optional_params={},
        litellm_params={
            "custom_llm_provider": "bedrock",
            "input_cost_per_token": _INPUT_PRICE,
            "output_cost_per_token": _OUTPUT_PRICE,
        },
        custom_llm_provider="bedrock",
    )
    sub_body: Final = {
        "id": "msg_sub_rust",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-4-5-20250929",
        "content": [{"type": "text", "text": "done"}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": 300, "output_tokens": 30},
    }
    sub_logging_obj.model_call_details["httpx_response"] = httpx.Response(status_code=200, json=sub_body)
    now: Final = datetime.now(timezone.utc)

    with collect_agentic_subcall_costs(root_logging_obj, root_logging_obj.record_agentic_subcall):
        coro1 = callbacks_legacy_python.async_success_handler(sub_logging_obj, sub_body, now, now)
        coro1.close()
        # Repeated call for the same logger must be deduplicated
        coro2 = callbacks_legacy_python.async_success_handler(sub_logging_obj, sub_body, now, now)
        coro2.close()

    assert len(root_logging_obj.agentic_subcall_costs) == 1
    assert root_logging_obj.agentic_subcall_costs[0].cost == pytest.approx(0.00135)


def _make_priced_anthropic_subcall(
    call_id: str, input_tokens: int, output_tokens: int
) -> tuple[LiteLLMLoggingObj, dict[str, object]]:
    sub_logging_obj: Final = LiteLLMLoggingObj(
        model="anthropic.claude-sonnet-4-5-20250929-v1:0",
        messages=[],
        stream=False,
        call_type=CallTypes.anthropic_messages.value,
        start_time=datetime.now(timezone.utc),
        litellm_call_id=call_id,
        function_id=f"fn-{call_id}",
    )
    sub_logging_obj.update_from_kwargs(
        kwargs={},
        model="anthropic.claude-sonnet-4-5-20250929-v1:0",
        optional_params={},
        litellm_params={
            "custom_llm_provider": "bedrock",
            "input_cost_per_token": _INPUT_PRICE,
            "output_cost_per_token": _OUTPUT_PRICE,
        },
        custom_llm_provider="bedrock",
    )
    sub_body: dict[str, object] = {
        "id": f"msg_{call_id}",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-4-5-20250929",
        "content": [{"type": "text", "text": "done"}],
        "stop_reason": "end_turn",
        "stop_sequence": None,
        "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens},
    }
    sub_logging_obj.model_call_details["httpx_response"] = httpx.Response(status_code=200, json=sub_body)
    return sub_logging_obj, sub_body


def test_record_agentic_subcall_deduplicates_per_call_instance_and_survives_gc_reuse() -> None:
    from litellm._internal_context import collect_agentic_subcall_costs, record_agentic_subcall_cost

    root_logging_obj: Final = LiteLLMLoggingObj(
        model="eu.anthropic.claude-sonnet-4-5-20250929-v1:0",
        messages=[],
        stream=False,
        call_type=CallTypes.anthropic_messages.value,
        start_time=datetime.now(timezone.utc),
        litellm_call_id="call-root-dedup",
        function_id="fn-root-dedup",
    )

    first_sub, first_body = _make_priced_anthropic_subcall("call-shared-proxy-id", 200, 20)
    with collect_agentic_subcall_costs(root_logging_obj, root_logging_obj.record_agentic_subcall):
        record_agentic_subcall_cost(first_sub, first_body)
        # Repeated callback for the same sub-call Logging object must be deduplicated.
        record_agentic_subcall_cost(first_sub, first_body)
        del first_sub
        gc.collect()
        # A later round created after the earlier Logging instance is GCed must still be recorded,
        # even when proxy follow-up rounds inherit the same litellm_call_id.
        second_sub, second_body = _make_priced_anthropic_subcall("call-shared-proxy-id", 300, 30)
        record_agentic_subcall_cost(second_sub, second_body)

    assert len(root_logging_obj.agentic_subcall_costs) == 2
    assert root_logging_obj.agentic_subcall_costs[0].cost == pytest.approx(0.0009)
    assert root_logging_obj.agentic_subcall_costs[1].cost == pytest.approx(0.00135)


def test_record_agentic_subcall_excludes_internal_sub_calls_and_mirrored_traffic() -> None:
    from litellm._internal_context import collect_agentic_subcall_costs, record_agentic_subcall_cost

    root_logging_obj: Final = LiteLLMLoggingObj(
        model="eu.anthropic.claude-sonnet-4-5-20250929-v1:0",
        messages=[],
        stream=False,
        call_type=CallTypes.anthropic_messages.value,
        start_time=datetime.now(timezone.utc),
        litellm_call_id="call-root-guards",
        function_id="fn-root-guards",
    )
    internal_sub, internal_body = _make_priced_anthropic_subcall("call-internal", 300, 30)
    mirrored_active_sub, mirrored_active_body = _make_priced_anthropic_subcall("call-mirrored-active", 300, 30)
    with mirrored_call():
        silent_sub, silent_body = _make_priced_anthropic_subcall("call-silent-experiment", 300, 30)
    assert silent_sub.is_silent_experiment is True
    now: Final = datetime.now(timezone.utc)

    with collect_agentic_subcall_costs(root_logging_obj, root_logging_obj.record_agentic_subcall):
        with internal_sub_call(root_logging_obj.litellm_call_id):
            record_agentic_subcall_cost(internal_sub, internal_body)
            coro = callbacks_legacy_python.async_success_handler(internal_sub, internal_body, now, now)
            coro.close()
        with mirrored_call():
            record_agentic_subcall_cost(mirrored_active_sub, mirrored_active_body)
        with outside_mirrored_call():
            record_agentic_subcall_cost(silent_sub, silent_body)

    assert root_logging_obj.agentic_subcall_costs == ()


def test_cost_headers_directly_aggregates_agentic_subcalls_and_matches_get_custom_headers() -> None:
    from litellm.litellm_core_utils.litellm_logging import AgenticSubCallCost

    logging_obj: Final = LiteLLMLoggingObj(
        model="bedrock/invoke/eu.anthropic.claude-sonnet-4-5-20250929-v1:0",
        messages=[],
        stream=False,
        call_type=CallTypes.anthropic_messages.value,
        start_time=datetime.now(timezone.utc),
        litellm_call_id="call-direct-cost-headers",
        function_id="fn-direct-cost-headers",
    )
    logging_obj.record_finalized_cost(
        FinalizedCost(
            amount=0.000495,
            breakdown={
                "input_cost": 0.0003,
                "output_cost": 0.00015,
                "original_cost": 0.00045,
                "customer_margin_percent": 0.1,
                "customer_margin_amount": 0.000045,
                "total_cost": 0.000495,
            },
            allowance_discount=0.0,
        )
    )
    logging_obj.agentic_subcall_costs = (
        AgenticSubCallCost(
            cost=0.00135,
            cost_breakdown=CostBreakdown(
                input_cost=0.0009,
                output_cost=0.00045,
                original_cost=0.00135,
                total_cost=0.00135,
            ),
        ),
    )

    direct: Final = cost_headers(0.000495, logging_obj)
    assert direct["x-litellm-response-cost"] is not None
    assert direct["x-litellm-response-cost-input"] is not None
    assert direct["x-litellm-response-cost-output"] is not None
    assert direct["x-litellm-response-cost-original"] is not None
    assert float(direct["x-litellm-response-cost"]) == pytest.approx(0.00198)
    assert float(direct["x-litellm-response-cost-input"]) == pytest.approx(0.0012)
    assert float(direct["x-litellm-response-cost-output"]) == pytest.approx(0.0006)
    assert float(direct["x-litellm-response-cost-original"]) == pytest.approx(0.0018)

    custom: Final = ProxyBaseLLMRequestProcessing.get_custom_headers(
        user_api_key_dict=_make_user_key(spend=0.5),
        call_id="call-direct-cost-headers",
        response_cost=0.000495,
        litellm_logging_obj=logging_obj,
    )
    assert float(custom["x-litellm-response-cost"]) == pytest.approx(0.00198)
    assert float(custom["x-litellm-key-spend"]) == pytest.approx(0.5 + 0.00198)


def test_subcall_price_detects_cache_hits_from_caching_details_and_served_from_cache() -> None:
    from litellm.litellm_core_utils.litellm_logging import AgenticSubCallCost

    sub_via_details, body_via_details = _make_priced_anthropic_subcall("call-cache-details", 300, 30)
    sub_via_details.caching_details = CachingDetails(cache_hit=True, cache_duration_ms=None)
    priced_details: Final = sub_via_details.subcall_price(body_via_details, cache_hit=None)
    assert priced_details == AgenticSubCallCost(cost=0.0, cost_breakdown=None, is_search=False)

    sub_via_response, _ = _make_priced_anthropic_subcall("call-cache-response", 300, 30)
    cached_response: Final = ModelResponse(
        id="msg_cached_sub",
        model="claude-sonnet-4-5-20250929",
        usage=Usage(prompt_tokens=300, completion_tokens=30, total_tokens=330),
    )
    cached_response._hidden_params = {"cache_hit": True, "response_cost": 0.0}
    priced_response: Final = sub_via_response.subcall_price(cached_response, cache_hit=None)
    assert priced_response == AgenticSubCallCost(cost=0.0, cost_breakdown=None, is_search=False)


@pytest.mark.asyncio
async def test_multiple_agentic_callbacks_reenter_cost_collection_after_declined_plan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    server, base_url, _ = _start_mock_bedrock_and_searxng_server(((300, 30, "end_turn"),))
    try:

        class _DecliningPlanLogger(CustomLogger):
            def __init__(self) -> None:
                super().__init__()
                self.plan_calls: int = 0

            async def async_should_run_agentic_loop(
                self,
                response: object,
                model: str,
                messages: list[dict],
                tools: object,
                stream: bool,
                custom_llm_provider: str,
                kwargs: dict[str, object],
            ) -> tuple[bool, object]:
                if kwargs.get("_agentic_loop_depth", 0):
                    return False, {}
                return True, {"tool_calls": [{"id": "toolu_1", "name": "custom_tool", "input": {}}]}

            async def async_build_agentic_loop_plan(
                self,
                tools: object,
                model: str,
                messages: list[dict],
                response: object,
                anthropic_messages_provider_config: object,
                anthropic_messages_optional_request_params: Mapping[str, object],
                logging_obj: object,
                stream: bool,
                kwargs: Mapping[str, object],
            ) -> AgenticLoopPlan:
                self.plan_calls += 1
                return AgenticLoopPlan(run_agentic_loop=False)

        class _ExecutingSecondLogger(CustomLogger):
            def __init__(self) -> None:
                super().__init__()
                self.run_calls: int = 0

            async def async_should_run_agentic_loop(
                self,
                response: object,
                model: str,
                messages: list[dict],
                tools: object,
                stream: bool,
                custom_llm_provider: str,
                kwargs: dict[str, object],
            ) -> tuple[bool, object]:
                if kwargs.get("_agentic_loop_depth", 0):
                    return False, {}
                return True, {"tool_calls": [{"id": "toolu_1", "name": "custom_tool", "input": {}}]}

            async def async_run_agentic_loop(
                self,
                tools: dict,
                model: str,
                messages: list[dict],
                response: object,
                anthropic_messages_provider_config: object,
                anthropic_messages_optional_request_params: Mapping[str, object],
                logging_obj: object,
                stream: bool,
                kwargs: Mapping[str, object],
            ) -> object:
                self.run_calls += 1
                from litellm.anthropic_interface import messages as anthropic_messages

                return await anthropic_messages.acreate(
                    model="bedrock/invoke/anthropic.claude-sonnet-4-5-20250929-v1:0",
                    max_tokens=200,
                    messages=[{"role": "user", "content": "follow up from second callback"}],
                    aws_access_key_id="AKIAFAKE",
                    aws_secret_access_key="fakefake",
                    aws_region_name="us-east-1",
                    api_base=base_url,
                    input_cost_per_token=_INPUT_PRICE,
                    output_cost_per_token=_OUTPUT_PRICE,
                    _agentic_loop_depth=1,
                )

        declining_logger: Final = _DecliningPlanLogger()
        executing_logger: Final = _ExecutingSecondLogger()
        monkeypatch.setattr(litellm, "callbacks", [declining_logger, executing_logger])

        outer_logging_obj: Final = LiteLLMLoggingObj(
            model="eu.anthropic.claude-sonnet-4-5-20250929-v1:0",
            messages=[{"role": "user", "content": "hi"}],
            stream=False,
            call_type=CallTypes.anthropic_messages.value,
            start_time=datetime.now(timezone.utc),
            litellm_call_id="call-multi-callback",
            function_id="fn-multi-callback",
        )
        initial_response: Final = {
            "id": "msg_initial_multi",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-4-5-20250929",
            "content": [{"type": "tool_use", "id": "toolu_1", "name": "custom_tool", "input": {}}],
            "stop_reason": "tool_use",
            "stop_sequence": None,
            "usage": {"input_tokens": 100, "output_tokens": 10},
        }
        provider_config: Final = MagicMock()

        result: Final = await BaseLLMHTTPHandler()._call_agentic_completion_hooks(
            response=initial_response,
            model="eu.anthropic.claude-sonnet-4-5-20250929-v1:0",
            messages=[{"role": "user", "content": "hi"}],
            anthropic_messages_provider_config=provider_config,
            anthropic_messages_optional_request_params={"max_tokens": 200},
            logging_obj=outer_logging_obj,
            stream=False,
            custom_llm_provider="bedrock",
            kwargs={},
        )

        assert declining_logger.plan_calls == 1
        assert executing_logger.run_calls == 1
        assert isinstance(result, dict)
        assert len(outer_logging_obj.agentic_subcall_costs) == 1
        assert outer_logging_obj.agentic_subcall_costs[0].cost == pytest.approx(0.00135)
    finally:
        await drain_logging_tasks(timeout=math.inf)
        await GLOBAL_LOGGING_WORKER.flush()
        server.shutdown()
        server.server_close()


@pytest.mark.asyncio
async def test_record_agentic_subcall_excludes_post_response_phase_and_spawned_tasks() -> None:
    from litellm._internal_context import collect_agentic_subcall_costs, record_agentic_subcall_cost

    root_logging_obj: Final = LiteLLMLoggingObj(
        model="eu.anthropic.claude-sonnet-4-5-20250929-v1:0",
        messages=[],
        stream=False,
        call_type=CallTypes.anthropic_messages.value,
        start_time=datetime.now(timezone.utc),
        litellm_call_id="call-root-post-response",
        function_id="fn-root-post-response",
    )
    direct_post_sub, direct_post_body = _make_priced_anthropic_subcall("call-post-direct", 300, 30)
    spawned_post_sub, spawned_post_body = _make_priced_anthropic_subcall("call-post-spawned", 300, 30)
    real_sub, real_body = _make_priced_anthropic_subcall("call-real-sub", 200, 20)
    now: Final = datetime.now(timezone.utc)
    allow_spawned_to_run: Final = asyncio.Event()

    async def _background_post_response_work() -> bool:
        await allow_spawned_to_run.wait()
        record_agentic_subcall_cost(spawned_post_sub, spawned_post_body)
        coro = callbacks_legacy_python.async_success_handler(spawned_post_sub, spawned_post_body, now, now)
        coro.close()
        return in_post_response_phase()

    with collect_agentic_subcall_costs(root_logging_obj, root_logging_obj.record_agentic_subcall):
        with post_response_phase():
            assert in_post_response_phase() is True
            record_agentic_subcall_cost(direct_post_sub, direct_post_body)
            coro_direct = callbacks_legacy_python.async_success_handler(direct_post_sub, direct_post_body, now, now)
            coro_direct.close()
            spawned_task: Final = asyncio.create_task(_background_post_response_work())

        assert in_post_response_phase() is False
        allow_spawned_to_run.set()
        assert await spawned_task is True

        # Collector must still be restored for subsequent legitimate sub-calls in the parent task.
        record_agentic_subcall_cost(real_sub, real_body)

    assert len(root_logging_obj.agentic_subcall_costs) == 1
    assert root_logging_obj.agentic_subcall_costs[0].cost == pytest.approx(0.0009)

    # Context copied inside post_response_phase() must not retain a strong reference to root_logging_obj.
    ephemeral_root = LiteLLMLoggingObj(
        model="eu.anthropic.claude-sonnet-4-5-20250929-v1:0",
        messages=[],
        stream=False,
        call_type=CallTypes.anthropic_messages.value,
        start_time=datetime.now(timezone.utc),
        litellm_call_id="call-root-weakref",
        function_id="fn-root-weakref",
    )
    with collect_agentic_subcall_costs(ephemeral_root, ephemeral_root.record_agentic_subcall):
        with post_response_phase():
            copied_post_ctx: Final = contextvars.copy_context()
    root_ref: Final = weakref.ref(ephemeral_root)
    del ephemeral_root
    gc.collect()
    assert root_ref() is None
    assert copied_post_ctx is not None
