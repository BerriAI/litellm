import datetime
import json
from collections.abc import Mapping
from typing import Final
from unittest.mock import patch

import httpx
import openai
import pytest
import respx

import litellm
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.llms.azure_ai.agents.handler import AzureAIAgentsHandler
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.types.utils import ModelResponse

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


SERVICE_PRINCIPAL: Final = {"tenant_id": "tenant", "client_id": "client", "client_secret": "secret"}


@pytest.fixture
def _no_ambient_azure_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    for env_var in ("AZURE_AI_API_KEY", "AZURE_TENANT_ID", "AZURE_CLIENT_ID", "AZURE_CLIENT_SECRET", "AZURE_AD_TOKEN"):
        monkeypatch.delenv(env_var, raising=False)
    monkeypatch.setattr(litellm, "api_key", None)


@pytest.mark.asyncio
@pytest.mark.usefixtures("_no_ambient_azure_credentials")
@pytest.mark.parametrize(
    ("credentials", "token_fetch"),
    [
        pytest.param(SERVICE_PRINCIPAL, "get_azure_ad_token_from_entra_id", id="service-principal"),
        pytest.param(
            {"client_id": "client", "azure_username": "user", "azure_password": "password"},
            "get_azure_ad_token_from_username_password",
            id="username-password",
        ),
    ],
)
async def test_the_agents_own_entra_credentials_win_over_an_ambient_azure_ai_api_key(
    monkeypatch: pytest.MonkeyPatch, credentials: Mapping[str, str], token_fetch: str
) -> None:
    monkeypatch.setenv("AZURE_AI_API_KEY", "ambient-foundry-key")
    router: Final = _assistants_api("thread_new", "42")

    with (
        patch(f"litellm.llms.azure.common_utils.{token_fetch}") as mint,
        router,
    ):  # test-quality-ok: azure-identity fetches the token over its own transport, so the stub stands in for Entra
        mint.return_value = lambda: "entra-token"
        response: Final = await litellm.acompletion(
            model=f"azure_ai/agents/{AGENT_ID}",
            messages=[{"role": "user", "content": "What is 6 times 7?"}],
            api_base=API_BASE,
            stream=False,
            **credentials,
        )
        recorded: Final = _recorded(router)

    assert {auth for _, _, auth, _ in recorded} == {"Bearer entra-token"}
    mint.assert_called_once_with(**credentials, scope="https://ai.azure.com/.default")
    assert response.choices[0].message.content == "42"


@pytest.mark.asyncio
@pytest.mark.usefixtures("_no_ambient_azure_credentials")
async def test_an_agent_with_no_credentials_fails_as_an_auth_error_before_calling_foundry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AZURE_AI_API_KEY", "")
    router: Final = _assistants_api("thread_new", "42")

    with router, pytest.raises(litellm.AuthenticationError) as raised:
        await litellm.acompletion(
            model=f"azure_ai/agents/{AGENT_ID}",
            messages=[{"role": "user", "content": "What is 6 times 7?"}],
            api_base=API_BASE,
            stream=False,
        )

    assert raised.value.status_code == 401
    assert "client_secret" in str(raised.value)
    assert router.calls.call_count == 0


@pytest.mark.asyncio
@pytest.mark.usefixtures("_no_ambient_azure_credentials")
async def test_an_empty_azure_ai_api_key_still_mints_the_agent_token(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AZURE_AI_API_KEY", "")
    monkeypatch.setenv("AZURE_TENANT_ID", "tenant")
    monkeypatch.setenv("AZURE_CLIENT_ID", "client")
    monkeypatch.setenv("AZURE_CLIENT_SECRET", "secret")
    router: Final = _assistants_api("thread_new", "42")

    with (
        patch("litellm.llms.azure.common_utils.get_azure_ad_token_from_entra_id") as mint,
        router,
    ):  # test-quality-ok: azure-identity fetches the token over its own transport, so the stub stands in for Entra
        mint.return_value = lambda: "env-sp-token"
        await litellm.acompletion(
            model=f"azure_ai/agents/{AGENT_ID}",
            messages=[{"role": "user", "content": "What is 6 times 7?"}],
            api_base=API_BASE,
            stream=False,
        )
        recorded: Final = _recorded(router)

    assert {auth for _, _, auth, _ in recorded} == {"Bearer env-sp-token"}
