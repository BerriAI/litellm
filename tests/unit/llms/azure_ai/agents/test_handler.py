import asyncio
import datetime
import json
import queue
from collections.abc import Mapping
from typing import Final

import httpx
import openai
import pytest
import respx

import litellm
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.litellm_core_utils.streaming_handler import CustomStreamWrapper
from litellm.llms.azure_ai.agents.handler import AzureAIAgentsHandler
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.types.utils import ModelResponse, Usage

API_BASE: Final = "https://agents-test.services.ai.azure.com/api/projects/litellm-test"
API_VERSION: Final = "2025-05-01"
AGENT_ID: Final = "asst_hbnoK9BOCcHhC3lC4MDroVGG"


@pytest.fixture(autouse=True)
def _httpx_only_transport(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DISABLE_AIOHTTP_TRANSPORT", "True")


def _assistants_api(
    thread_id: str,
    answer: str,
    project_path: str = "/api/projects/litellm-test",
    run: Mapping[str, object] | None = None,
) -> respx.MockRouter:
    thread_path: Final = f"{project_path}/threads/{thread_id}"
    router: Final = respx.mock(assert_all_called=False)
    router.post(path=f"{project_path}/threads").respond(
        200, json={"id": thread_id, "object": "thread", "created_at": 1767225600, "metadata": {}}
    )
    router.post(path=f"{thread_path}/messages").respond(
        200, json={"id": "msg_user", "object": "thread.message", "thread_id": thread_id, "role": "user", "content": []}
    )
    router.post(path=f"{thread_path}/runs").respond(
        200,
        json={
            "id": "run_1",
            "object": "thread.run",
            "thread_id": thread_id,
            "assistant_id": AGENT_ID,
            "status": "queued",
        },
    )
    router.get(path=f"{thread_path}/runs/run_1").respond(
        200,
        json={"id": "run_1", "object": "thread.run", "thread_id": thread_id, "status": "completed"}
        if run is None
        else run,
    )
    router.get(path=f"{thread_path}/messages").respond(
        200,
        json={
            "object": "list",
            "data": [
                {
                    "id": "msg_assistant",
                    "object": "thread.message",
                    "thread_id": thread_id,
                    "role": "assistant",
                    "content": [{"type": "text", "text": {"value": answer, "annotations": []}}],
                },
                {
                    "id": "msg_user",
                    "object": "thread.message",
                    "thread_id": thread_id,
                    "role": "user",
                    "content": [{"type": "text", "text": {"value": "earlier", "annotations": []}}],
                },
            ],
            "first_id": "msg_assistant",
            "last_id": "msg_user",
            "has_more": False,
        },
    )
    return router


def _recorded(router: respx.MockRouter) -> list[tuple[str, str, str, object]]:
    return [
        (
            call.request.method,
            f"{call.request.url.path}?{call.request.url.query.decode()}",
            call.request.headers["authorization"],
            json.loads(call.request.content) if call.request.content else None,
        )
        for call in router.calls
    ]


@pytest.mark.asyncio
async def test_acompletion_creates_thread_posts_message_runs_and_returns_the_reply() -> None:
    router: Final = _assistants_api("thread_new", "25 * 4 = 100")

    with router:
        response: Final = await litellm.acompletion(
            model=f"azure_ai/agents/{AGENT_ID}",
            messages=[{"role": "user", "content": "Hi Agent, what is 25 * 4?"}],
            api_base=API_BASE,
            api_key="azure-ad-token",
            stream=False,
        )
        recorded: Final = _recorded(router)

    query: Final = f"api-version={API_VERSION}"
    auth: Final = "Bearer azure-ad-token"
    assert recorded == [
        ("POST", f"/api/projects/litellm-test/threads?{query}", auth, None),
        (
            "POST",
            f"/api/projects/litellm-test/threads/thread_new/messages?{query}",
            auth,
            {"role": "user", "content": "Hi Agent, what is 25 * 4?"},
        ),
        ("POST", f"/api/projects/litellm-test/threads/thread_new/runs?{query}", auth, {"assistant_id": AGENT_ID}),
        ("GET", f"/api/projects/litellm-test/threads/thread_new/runs/run_1?{query}", auth, None),
        ("GET", f"/api/projects/litellm-test/threads/thread_new/messages?{query}", auth, None),
    ]
    assert response.choices[0].message.content == "25 * 4 = 100"
    assert response._hidden_params["thread_id"] == "thread_new"


@pytest.mark.asyncio
async def test_acompletion_creates_the_thread_under_a_project_named_threads() -> None:
    router: Final = _assistants_api("thread_new", "hello", project_path="/api/projects/threads")

    with router:
        await litellm.acompletion(
            model=f"azure_ai/agents/{AGENT_ID}",
            messages=[{"role": "user", "content": "hi"}],
            api_base="https://agents-test.services.ai.azure.com/api/projects/threads",
            api_key="azure-ad-token",
            stream=False,
        )
        recorded: Final = _recorded(router)

    assert recorded[0][:2] == ("POST", f"/api/projects/threads/threads?api-version={API_VERSION}")


@pytest.mark.asyncio
async def test_handler_acompletion_with_thread_id_reuses_that_thread() -> None:
    router: Final = _assistants_api("thread_existing", "Your name is Alice.")
    messages: Final[list[dict[str, object]]] = [{"role": "user", "content": "What is my name?"}]
    logging_obj: Final = Logging(
        model=f"azure_ai/agents/{AGENT_ID}",
        messages=messages,
        stream=False,
        call_type="acompletion",
        start_time=datetime.datetime(2026, 1, 1),
        litellm_call_id="azure-agents-thread-reuse",
        function_id="azure-agents-thread-reuse",
    )

    with router:
        response: Final = await AzureAIAgentsHandler().acompletion(
            model=f"agents/{AGENT_ID}",
            messages=messages,
            api_base=API_BASE,
            api_key="azure-ad-token",
            model_response=ModelResponse(),
            logging_obj=logging_obj,
            optional_params={"thread_id": "thread_existing"},
            litellm_params={},
            timeout=30.0,
            client=AsyncHTTPHandler(),
        )
        recorded: Final = _recorded(router)

    assert [(method, url.split("?")[0], body) for method, url, _, body in recorded] == [
        ("POST", "/api/projects/litellm-test/threads/thread_existing/messages", messages[0]),
        ("POST", "/api/projects/litellm-test/threads/thread_existing/runs", {"assistant_id": AGENT_ID}),
        ("GET", "/api/projects/litellm-test/threads/thread_existing/runs/run_1", None),
        ("GET", "/api/projects/litellm-test/threads/thread_existing/messages", None),
    ]
    assert response.choices[0].message.content == "Your name is Alice."
    assert response._hidden_params["thread_id"] == "thread_existing"


async def _complete(sync_mode: bool, request: Mapping[str, object]) -> object:
    if sync_mode:
        return litellm.completion(**request)
    return await litellm.acompletion(**request)


@pytest.mark.parametrize("status", ["failed", "cancelled", "expired"])
@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_a_run_that_ends_without_completing_raises_its_last_error_and_reads_no_messages(
    sync_mode: bool, status: str
) -> None:
    router: Final = _assistants_api(
        "thread_new",
        "never read",
        run={
            "id": "run_1",
            "object": "thread.run",
            "thread_id": "thread_new",
            "status": status,
            "last_error": {"code": "server_error", "message": "Sorry, something went wrong."},
        },
    )
    request: Final = {
        "model": f"azure_ai/agents/{AGENT_ID}",
        "messages": [{"role": "user", "content": "hi"}],
        "api_base": API_BASE,
        "api_key": "azure-ad-token",
        "stream": False,
    }

    with router:
        with pytest.raises(openai.APIError) as raised:
            await _complete(sync_mode, request)
        recorded: Final = _recorded(router)

    assert raised.value.status_code == 500
    assert f"Run {status}: Sorry, something went wrong." in raised.value.message
    assert [(method, url.split("?")[0]) for method, url, _, _ in recorded][-1] == (
        "GET",
        "/api/projects/litellm-test/threads/thread_new/runs/run_1",
    )


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_a_run_waiting_for_tool_outputs_fails_at_once_with_a_bad_request(sync_mode: bool) -> None:
    router: Final = _assistants_api(
        "thread_tools",
        "never read",
        run={"id": "run_1", "object": "thread.run", "thread_id": "thread_tools", "status": "requires_action"},
    )

    with router:
        with pytest.raises(openai.BadRequestError) as raised:
            await _complete(sync_mode, {**_billing_request(), "num_retries": 0})
        polls: Final = [call for call in router.calls if call.request.url.path.endswith("/runs/run_1")]

    assert "Run requires_action: the agent asked for tool outputs" in raised.value.message
    assert len(polls) == 1


@pytest.mark.parametrize("status", ["cancelled", "expired"])
@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_a_run_that_ends_with_no_last_error_raises_an_unknown_error(sync_mode: bool, status: str) -> None:
    router: Final = _assistants_api(
        "thread_new",
        "never read",
        run={"id": "run_1", "object": "thread.run", "thread_id": "thread_new", "status": status, "last_error": None},
    )

    with router:
        with pytest.raises(openai.APIError) as raised:
            await _complete(sync_mode, _billing_request())

    assert raised.value.status_code == 500
    assert f"Run {status}: Unknown error" in raised.value.message


def _sse(event: str, data: dict[str, object] | str) -> str:
    return f"event: {event}\ndata: {data if isinstance(data, str) else json.dumps(data, ensure_ascii=False)}\n\n"


def _message_delta(text: str) -> dict[str, object]:
    return {
        "id": "msg_stream",
        "object": "thread.message.delta",
        "delta": {"content": [{"index": 0, "type": "text", "text": {"value": text}}]},
    }


@pytest.mark.asyncio
async def test_acompletion_stream_yields_agent_message_deltas_then_stop(respx_mock: respx.MockRouter) -> None:
    thread: Final = {"id": "thread_stream", "object": "thread", "created_at": 1767225600, "metadata": {}}
    run: Final = {"id": "run_stream", "object": "thread.run", "thread_id": "thread_stream", "assistant_id": AGENT_ID}
    message: Final = {"id": "msg_stream", "object": "thread.message", "thread_id": "thread_stream", "role": "assistant"}
    completed_content: Final = [{"type": "text", "text": {"value": "10 + 5 = 15", "annotations": []}}]
    stream_body: Final = "".join(
        (
            _sse("thread.created", thread),
            _sse("thread.run.created", {**run, "status": "queued"}),
            _sse("thread.message.created", {**message, "status": "in_progress", "content": []}),
            _sse("thread.message.delta", _message_delta("10 + 5")),
            _sse("thread.message.delta", _message_delta(" = 15")),
            _sse("thread.message.completed", {**message, "status": "completed", "content": completed_content}),
            _sse("thread.run.completed", {**run, "status": "completed"}),
            _sse("done", "[DONE]"),
        )
    )
    route: Final = respx_mock.post(f"{API_BASE}/threads/runs").respond(
        200, text=stream_body, headers={"content-type": "text/event-stream"}
    )

    response: Final = await litellm.acompletion(
        model=f"azure_ai/agents/{AGENT_ID}",
        messages=[{"role": "user", "content": "Hi Agent, what is 10 + 5?"}],
        api_base=API_BASE,
        api_key="azure-ad-token",
        stream=True,
    )
    chunks: Final = [(chunk.choices[0].delta.content, chunk.choices[0].finish_reason) async for chunk in response]

    assert route.calls.last.request.url.params["api-version"] == API_VERSION
    assert json.loads(route.calls.last.request.content) == {
        "assistant_id": AGENT_ID,
        "stream": True,
        "thread": {"messages": [{"role": "user", "content": "Hi Agent, what is 10 + 5?"}]},
    }
    assert chunks == [("10 + 5", None), (" = 15", None), (None, "stop")]


@pytest.mark.asyncio
async def test_acompletion_stream_keeps_unicode_line_separators_inside_a_delta(respx_mock: respx.MockRouter) -> None:
    separated_text: Final = "before\u2028between\u2029after"
    _ = respx_mock.post(f"{API_BASE}/threads/runs").respond(
        200,
        text=_sse("thread.message.delta", _message_delta(separated_text)) + _sse("done", "[DONE]"),
        headers={"content-type": "text/event-stream"},
    )

    response: Final = await litellm.acompletion(
        model=f"azure_ai/agents/{AGENT_ID}",
        messages=[{"role": "user", "content": "Say it with separators"}],
        api_base=API_BASE,
        api_key="azure-ad-token",
        stream=True,
    )
    chunks: Final = [(chunk.choices[0].delta.content, chunk.choices[0].finish_reason) async for chunk in response]

    assert chunks == [(separated_text, None), (None, "stop")]


def _run_usage(cached_tokens: int) -> dict[str, object]:
    return {
        "prompt_tokens": 56,
        "completion_tokens": 10,
        "total_tokens": 66,
        "prompt_token_details": {"cached_tokens": cached_tokens},
    }


def _gpt_41_deployment_cost(cached_tokens: int) -> float:
    return litellm.completion_cost(
        completion_response=ModelResponse(
            model="gpt-4.1",
            usage=Usage(
                prompt_tokens=56,
                completion_tokens=10,
                total_tokens=66,
                prompt_tokens_details={"cached_tokens": cached_tokens},
            ),
        ),
        custom_llm_provider="azure_ai",
    )


def _completed_run(thread_id: str, cached_tokens: int) -> Mapping[str, object]:
    return {
        "id": "run_1",
        "object": "thread.run",
        "thread_id": thread_id,
        "status": "completed",
        "model": "gpt-4.1",
        "usage": _run_usage(cached_tokens),
    }


def _billing_request() -> dict[str, object]:
    return {
        "model": f"azure_ai/agents/{AGENT_ID}",
        "messages": [{"role": "user", "content": "What is 2+2?"}],
        "api_base": API_BASE,
        "api_key": "azure-ad-token",
    }


def _assert_billed_as_gpt_41_run(response: ModelResponse, cached_tokens: int) -> None:
    assert response.model == f"agents/{AGENT_ID}"
    assert response.usage.model_dump(include={"prompt_tokens", "completion_tokens", "total_tokens"}) == {
        "prompt_tokens": 56,
        "completion_tokens": 10,
        "total_tokens": 66,
    }
    assert response.usage.prompt_tokens_details.cached_tokens == cached_tokens
    assert _gpt_41_deployment_cost(cached_tokens) > 0
    assert response._hidden_params["response_cost"] == pytest.approx(_gpt_41_deployment_cost(cached_tokens))


@pytest.mark.parametrize("cached_tokens", [0, 40])
@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_a_completed_run_is_billed_for_its_model_and_usage(sync_mode: bool, cached_tokens: int) -> None:
    router: Final = _assistants_api("thread_billed", "4", run=_completed_run("thread_billed", cached_tokens))

    with router:
        response: Final = await _complete(sync_mode, _billing_request())

    _assert_billed_as_gpt_41_run(response, cached_tokens)


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_an_agent_with_its_own_registered_price_is_billed_at_that_price(
    sync_mode: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    priced_agent: Final = "asst_registeredPriceAgent"
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(litellm, "model_cost", litellm.get_model_cost_map(url=""))
    litellm.register_model(
        model_cost={
            f"azure_ai/agents/{priced_agent}": {
                "litellm_provider": "azure_ai",
                "mode": "chat",
                "input_cost_per_token": 0.001,
                "output_cost_per_token": 0.002,
            }
        }
    )
    router: Final = _assistants_api("thread_priced", "4", run=_completed_run("thread_priced", 0))

    with router:
        response: Final = await _complete(sync_mode, {**_billing_request(), "model": f"azure_ai/agents/{priced_agent}"})

    assert response._hidden_params["response_cost"] == pytest.approx(56 * 0.001 + 10 * 0.002)


@pytest.mark.parametrize("sync_mode", [True, False])
@pytest.mark.asyncio
async def test_a_run_polled_while_in_progress_is_billed_for_the_completed_run(sync_mode: bool) -> None:
    router: Final = _assistants_api("thread_polled", "4")
    in_progress: Final = {**_completed_run("thread_polled", 0), "status": "in_progress", "usage": None}
    _ = router.get(path="/api/projects/litellm-test/threads/thread_polled/runs/run_1").mock(
        side_effect=[
            httpx.Response(200, json=in_progress),
            httpx.Response(200, json=_completed_run("thread_polled", 0)),
        ]
    )

    with router:
        response: Final = await _complete(sync_mode, _billing_request())

    _assert_billed_as_gpt_41_run(response, 0)


@pytest.mark.asyncio
async def test_a_run_with_an_unreadable_usage_block_is_billed_for_its_model_at_estimated_usage() -> None:
    unreadable: Final = {**_completed_run("thread_odd", 0), "usage": {"prompt_tokens": "many"}}
    router: Final = _assistants_api("thread_odd", "4", run=unreadable)

    with router:
        response: Final = await _complete(False, _billing_request())

    assert response.choices[0].message.content == "4"
    assert response.model == f"agents/{AGENT_ID}"
    assert response.usage.prompt_tokens > 0
    assert response._hidden_params["response_cost"] > 0
    assert response._hidden_params["response_cost"] == pytest.approx(
        litellm.completion_cost(
            completion_response=ModelResponse(model="gpt-4.1", usage=response.usage), custom_llm_provider="azure_ai"
        )
    )


@pytest.mark.asyncio
async def test_a_run_reporting_null_cached_tokens_is_billed_for_its_usage() -> None:
    run: Final = {
        **_completed_run("thread_nullcache", 0),
        "usage": {**_run_usage(0), "prompt_token_details": {"cached_tokens": None}},
    }
    router: Final = _assistants_api("thread_nullcache", "4", run=run)

    with router:
        response: Final = await _complete(False, _billing_request())

    assert (response.usage.prompt_tokens, response.usage.completion_tokens) == (56, 10)
    assert response._hidden_params["response_cost"] == pytest.approx(_gpt_41_deployment_cost(0))


class _LoggedOutcomes(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.outcomes: queue.Queue[tuple[object, ...]] = queue.Queue()

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time) -> None:
        logged: Final = kwargs["standard_logging_object"]
        self.outcomes.put(("success", logged["prompt_tokens"], logged["completion_tokens"], logged["response_cost"]))

    async def async_log_failure_event(self, kwargs, response_obj, start_time, end_time) -> None:
        self.outcomes.put(("failure",))


def _stream_of_run(final_event: str, final_run: Mapping[str, object]) -> str:
    run: Final = {"id": "run_stream", "object": "thread.run", "thread_id": "thread_stream", "assistant_id": AGENT_ID}
    return "".join(
        (
            _sse("thread.created", {"id": "thread_stream", "object": "thread", "created_at": 1767225600}),
            _sse("thread.run.created", {**run, "status": "queued", "model": "gpt-4.1", "usage": None}),
            _sse("thread.message.delta", _message_delta("2 + 2 = 4")),
            _sse(final_event, {**run, "model": "gpt-4.1", **final_run}),
            _sse("done", "[DONE]"),
        )
    )


async def _stream_classic_agent(respx_mock: respx.MockRouter, stream_body: str) -> CustomStreamWrapper:
    _ = respx_mock.post(f"{API_BASE}/threads/runs").respond(
        200, text=stream_body, headers={"content-type": "text/event-stream"}
    )
    return await litellm.acompletion(
        model=f"azure_ai/agents/{AGENT_ID}",
        messages=[{"role": "user", "content": "What is 2+2?"}],
        api_base=API_BASE,
        api_key="azure-ad-token",
        stream=True,
        stream_options={"include_usage": True},
    )


@pytest.mark.parametrize("final_event", ["thread.run.completed", "thread.run.incomplete"])
@pytest.mark.asyncio
async def test_a_streamed_run_logs_its_usage_and_cost(
    final_event: str, monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> None:
    logged: Final = _LoggedOutcomes()
    monkeypatch.setattr(litellm, "callbacks", [logged])
    status: Final = final_event.removeprefix("thread.run.")

    response: Final = await _stream_classic_agent(
        respx_mock, _stream_of_run(final_event, {"status": status, "usage": _run_usage(0)})
    )
    chunks: Final = [chunk async for chunk in response]

    assert "".join(chunk.choices[0].delta.content or "" for chunk in chunks if chunk.choices) == "2 + 2 = 4"
    assert (chunks[-1].usage.prompt_tokens, chunks[-1].usage.completion_tokens) == (56, 10)
    assert await asyncio.to_thread(logged.outcomes.get, timeout=10) == pytest.approx(
        ("success", 56, 10, _gpt_41_deployment_cost(0))
    )


@pytest.mark.asyncio
async def test_a_stream_the_client_stops_early_is_priced_at_the_runs_model(respx_mock: respx.MockRouter) -> None:
    response: Final = await _stream_classic_agent(
        respx_mock, _stream_of_run("thread.run.completed", {"status": "completed", "usage": _run_usage(0)})
    )
    received: Final = []  # mutable-ok: collects the chunks a client read before hanging up
    async for chunk in response:
        received.append(chunk)
        if chunk.choices and chunk.choices[0].delta.content:
            break
    partial: Final = litellm.stream_chunk_builder(received)

    cost: Final = litellm.completion_cost(completion_response=partial, custom_llm_provider="azure_ai")

    assert cost > 0
    assert cost == pytest.approx(
        litellm.completion_cost(
            completion_response=ModelResponse(model="gpt-4.1", usage=partial.usage), custom_llm_provider="azure_ai"
        )
    )


_SERVER_ERROR: Final = {"code": "server_error", "message": "Sorry, something went wrong."}


@pytest.mark.parametrize(
    ("status", "last_error", "reason"),
    [
        ("failed", _SERVER_ERROR, "Sorry, something went wrong."),
        ("cancelled", None, "Unknown error"),
        ("expired", None, "Unknown error"),
        ("requires_action", None, "the agent asked for tool outputs"),
    ],
)
@pytest.mark.asyncio
async def test_a_streamed_run_that_ends_without_completing_raises_and_logs_a_failure(
    status: str,
    last_error: Mapping[str, object] | None,
    reason: str,
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    logged: Final = _LoggedOutcomes()
    monkeypatch.setattr(litellm, "callbacks", [logged])
    ended: Final = {
        "status": status,
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        "last_error": last_error,
    }

    response: Final = await _stream_classic_agent(respx_mock, _stream_of_run(f"thread.run.{status}", ended))
    with pytest.raises(openai.APIError) as raised:
        _ = [chunk async for chunk in response]

    assert f"Run {status}: {reason}" in raised.value.message
    assert await asyncio.to_thread(logged.outcomes.get, timeout=10) == ("failure",)
