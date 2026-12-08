"""
Tests for the Boat, Tensorlake, Blaxel and Modal sandbox providers and for sandbox cost.

A fake async HTTP client stands in for the provider, so no network is used.
Real-network tests live in tests/integration/sandbox/test_sandbox_providers.py.
"""

import asyncio
import inspect
import json
import sys
import time
import types
from collections.abc import Callable
from typing import Final

import httpx
import pytest

import litellm
import litellm.sandbox.main as sandbox_main
from litellm.llms.base_llm.sandbox.transformation import (
    SANDBOX_MAX_OUTPUT_BYTES,
    SANDBOX_MAX_RESPONSE_BYTES,
    ContainerHandle,
    estimate_sandbox_cost,
    get_sandbox_prices,
)
from litellm.llms.blaxel.sandbox.transformation import MIN_TTL_SECONDS

STREAM_CHUNK_BYTES: Final = 1024 * 1024


class FakeResponse:
    def __init__(self, json_data: object = None, status_code: int = 200) -> None:
        self._json = json_data
        self.status_code = status_code
        self.chunks_read = 0
        self.closed = False

    def json(self) -> object:
        return self._json

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise httpx.HTTPStatusError(
                f"status {self.status_code}",
                request=httpx.Request("GET", "https://sandbox.test"),
                response=httpx.Response(self.status_code),
            )

    async def aiter_bytes(self):
        body = json.dumps(self._json).encode()
        for start in range(0, len(body), STREAM_CHUNK_BYTES):
            self.chunks_read += 1
            yield body[start : start + STREAM_CHUNK_BYTES]

    async def aclose(self) -> None:
        self.closed = True


class FakeHTTPClient:
    """Answers each request from `route(method, url, json)` and records what was sent."""

    def __init__(self, route: Callable[[str, str, object], object]) -> None:
        self.route = route
        self.calls: list[tuple[str, str, dict, object]] = []
        self.responses: list[FakeResponse] = []

    async def _send(self, method: str, url: str, headers: dict | None, json: object) -> FakeResponse:
        self.calls.append((method, url, headers or {}, json))
        routed = self.route(method, url, json)
        answer = await routed if inspect.isawaitable(routed) else routed
        if isinstance(answer, int) and method == "GET":
            return FakeResponse(None, status_code=answer)
        if isinstance(answer, int):
            raise httpx.HTTPStatusError(
                f"status {answer}", request=httpx.Request(method, url), response=httpx.Response(answer)
            )
        response = FakeResponse(answer)
        self.responses.append(response)
        return response

    async def post(self, url, headers=None, json=None, **kwargs):
        return await self._send("POST", url, headers, json)

    async def get(self, url, headers=None, **kwargs):
        return await self._send("GET", url, headers, None)

    async def delete(self, url, headers=None, **kwargs):
        return await self._send("DELETE", url, headers, None)


def _boat(method: str, url: str, json: object) -> object:
    if method == "POST" and url.endswith("/sandboxes"):
        return {"sandbox": {"id": "bx_1", "vcpu": 2, "memoryGB": 4}}
    if url.endswith("/commands"):
        return {"stdout": "out\n", "stderr": "err\n", "exitCode": 3}
    if url.endswith("/usage"):
        return {"dollars": 0.5, "seconds": 20}
    return {}


def _tensorlake_route() -> Callable[[str, str, object], object]:
    polls = iter(("running", "exited"))

    def route(method: str, url: str, json: object) -> object:
        if method == "POST" and url.endswith("/sandboxes"):
            return {"sandbox_id": "tl_1", "sandbox_url": "https://tl_1.sandbox.example"}
        if method == "POST":
            return {"pid": 7, "status": "running"}
        if url.endswith("/stdout"):
            return {"lines": ["a", "b"]}
        if url.endswith("/stderr"):
            return {"lines": ["err"]}
        if url.endswith("/processes/7"):
            return {"pid": 7, "status": next(polls), "exit_code": 3}
        return {}

    return route


def _blaxel(method: str, url: str, json: object) -> object:
    if method == "POST" and url.endswith("/sandboxes"):
        return {"metadata": {"name": json["metadata"]["name"], "url": "https://sbx.example"}}
    if url.endswith("/process"):
        return {"stdout": "out\n", "stderr": "err\n", "exitCode": 3}
    return {}


ROUTES: Final = {"boat": lambda: _boat, "tensorlake": _tensorlake_route, "blaxel": lambda: _blaxel}


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", sorted(ROUTES))
async def test_lifecycle_runs_the_command_and_reports_a_failing_exit_code(provider):
    client = FakeHTTPClient(ROUTES[provider]())
    handle = await litellm.acreate_sandbox(provider=provider, api_key="k", client=client)
    result = await litellm.arun_code(
        provider=provider, container=handle, code="echo out; exit 3", language="bash", client=client
    )
    deleted = await litellm.adelete_sandbox(provider=provider, container=handle, client=client)

    assert result.stderr == "err\n"
    assert result.exit_code == 3
    assert result.error["name"] == "ExitCode"
    assert deleted is True
    sent_commands = [str(json) for method, _, _, json in client.calls if method == "POST"]
    assert any("echo out; exit 3" in sent for sent in sent_commands)
    delete_call = next(call for call in client.calls if call[0] == "DELETE")
    assert delete_call[1].endswith(f"/sandboxes/{handle.id}")
    assert all(headers["Authorization"] == "Bearer k" for _, _, headers, _ in client.calls)


@pytest.mark.asyncio
async def test_tensorlake_waits_for_the_process_and_joins_output_lines():
    client = FakeHTTPClient(_tensorlake_route())
    handle = await litellm.acreate_sandbox(provider="tensorlake", api_key="k", client=client)
    result = await litellm.arun_code(provider="tensorlake", container=handle, code="print(1)", client=client)

    assert result.stdout == "a\nb\n"
    polls = [url for method, url, _, _ in client.calls if method == "GET" and url.endswith("/processes/7")]
    assert len(polls) == 2
    assert all(url.startswith("https://tl_1.sandbox.example/") for url in polls)


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["stdout", "stderr"])
async def test_output_past_the_cap_is_refused_instead_of_returned(field):
    oversized = "x" * (SANDBOX_MAX_OUTPUT_BYTES + 1)

    def route(method: str, url: str, json: object) -> object:
        return {"stdout": "", "stderr": "", "exitCode": 0, field: oversized} if url.endswith("/commands") else {}

    with pytest.raises(ValueError, match="exceeded"):
        await litellm.arun_code(provider="boat", container="bx_1", code="1", api_key="k", client=FakeHTTPClient(route))


@pytest.mark.asyncio
async def test_unknown_language_is_rejected_before_any_request():
    client = FakeHTTPClient(_boat)
    with pytest.raises(ValueError, match="Unsupported sandbox language"):
        await litellm.arun_code(
            provider="boat", container="bx_1", code="1", language="ruby", api_key="k", client=client
        )
    assert client.calls == []


@pytest.mark.asyncio
async def test_boat_delete_confirms_the_sandbox_id_and_a_missing_sandbox_is_not_deleted():
    client = FakeHTTPClient(lambda method, url, json: 404)
    deleted = await litellm.adelete_sandbox(provider="boat", container="bx_gone", api_key="k", client=client)

    assert deleted is False
    assert client.calls[0][2]["X-Ascii-Confirm-Delete"] == "bx_gone"


@pytest.mark.asyncio
async def test_boat_create_sends_a_fresh_idempotency_key_each_time():
    client = FakeHTTPClient(_boat)
    await litellm.acreate_sandbox(provider="boat", api_key="k", client=client)
    await litellm.acreate_sandbox(provider="boat", api_key="k", client=client)

    first, second = (headers["Idempotency-Key"] for _, _, headers, _ in client.calls)
    assert first and second and first != second


@pytest.mark.asyncio
async def test_blaxel_raises_a_short_timeout_to_the_provider_minimum():
    client = FakeHTTPClient(_blaxel)
    await litellm.acreate_sandbox(provider="blaxel", api_key="k", timeout=1, client=client)
    await litellm.acreate_sandbox(provider="blaxel", api_key="k", timeout=MIN_TTL_SECONDS + 60, client=client)

    ttls = [json["spec"]["runtime"]["ttl"] for _, _, _, json in client.calls]
    assert ttls == [f"{MIN_TTL_SECONDS}s", f"{MIN_TTL_SECONDS + 60}s"]


@pytest.mark.asyncio
async def test_blaxel_cannot_run_code_from_a_bare_name():
    with pytest.raises(ValueError, match="ContainerHandle"):
        await litellm.arun_code(provider="blaxel", container="name", code="1", api_key="k")


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["boat", "tensorlake", "blaxel", "modal"])
async def test_missing_credentials_fail_with_a_clear_error(provider, monkeypatch):
    for name in ("BOAT_API_KEY", "TENSORLAKE_API_KEY", "BL_API_KEY", "MODAL_TOKEN_ID", "MODAL_TOKEN_SECRET"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(ValueError, match="not set"):
        await litellm.acreate_sandbox(provider=provider)


# ---------- cost ----------


@pytest.mark.asyncio
async def test_boat_cost_is_the_dollars_the_provider_reports_and_survives_delete():
    client = FakeHTTPClient(_boat)
    handle = await litellm.acreate_sandbox(provider="boat", api_key="k", client=client)

    running = await litellm.asandbox_cost(provider="boat", container=handle, client=client)
    await litellm.adelete_sandbox(provider="boat", container=handle, client=client)
    requests_before: Final = len(client.calls)
    final = await litellm.asandbox_cost(provider="boat", container=handle, client=client)

    assert (running.cost_usd, running.source, running.seconds) == (0.5, "provider", 20)
    assert final == running
    assert len(client.calls) == requests_before


@pytest.mark.asyncio
async def test_cost_without_provider_dollars_is_an_estimate_that_stops_growing_after_delete():
    client = FakeHTTPClient(_blaxel)
    handle = await litellm.acreate_sandbox(provider="blaxel", api_key="k", client=client)
    handle.created_at -= 100

    running = await litellm.asandbox_cost(provider="blaxel", container=handle)
    await litellm.adelete_sandbox(provider="blaxel", container=handle, client=client)
    final = await litellm.asandbox_cost(provider="blaxel", container=handle)
    handle.created_at -= 1000

    assert running.source == final.source == "estimate"
    assert 0 < running.cost_usd <= final.cost_usd
    assert final.seconds == pytest.approx(100, abs=5)
    assert await litellm.asandbox_cost(provider="blaxel", container=handle) == final


def test_estimate_scales_with_time_and_with_each_priced_resource():
    price = get_sandbox_prices()["tensorlake"]
    base = ContainerHandle(id="s", provider="tensorlake", created_at=0, vcpus=1, memory_gib=1, disk_gib=1)
    more = base.model_copy(update={"vcpus": 2, "memory_gib": 3, "disk_gib": 5})

    assert estimate_sandbox_cost(base, now=10).cost_usd == pytest.approx(
        10 * (price.cost_per_vcpu_second + price.cost_per_gib_second + price.cost_per_disk_gib_second)
    )
    assert estimate_sandbox_cost(base, now=20).cost_usd == pytest.approx(
        2 * estimate_sandbox_cost(base, now=10).cost_usd
    )
    assert estimate_sandbox_cost(more, now=10).cost_usd == pytest.approx(
        10 * (2 * price.cost_per_vcpu_second + 3 * price.cost_per_gib_second + 5 * price.cost_per_disk_gib_second)
    )


@pytest.mark.parametrize(
    "container",
    [
        "bare-id",
        ContainerHandle(id="s", provider="opensandbox", created_at=0, vcpus=1, memory_gib=1),
        ContainerHandle(id="s", provider="e2b", created_at=0),
        ContainerHandle(id="s", provider="e2b", vcpus=1, memory_gib=1),
    ],
)
def test_cost_that_cannot_be_priced_is_unknown_not_zero(container):
    cost = estimate_sandbox_cost(container, now=10)

    assert cost.cost_usd is None
    assert cost.source == "unknown"


@pytest.mark.asyncio
async def test_ephemeral_run_reports_the_sandbox_cost_as_response_cost():
    client = FakeHTTPClient(_boat)
    result = await litellm.acode_interpreter_tool(provider="boat", code="print(1)", api_key="k", client=client)

    assert result._hidden_params["response_cost"] == 0.5
    assert client.calls[-1][0] == "DELETE"


@pytest.mark.asyncio
async def test_ephemeral_run_still_deletes_the_sandbox_when_the_command_request_fails():
    def route(method: str, url: str, json: object) -> object:
        return 500 if url.endswith("/commands") else _boat(method, url, json)

    client = FakeHTTPClient(route)
    with pytest.raises(httpx.HTTPStatusError):
        await litellm.acode_interpreter_tool(provider="boat", code="print(1)", api_key="k", client=client)

    assert client.calls[-1][0] == "DELETE"


# ---------- modal ----------


class _FakeAio:
    def __init__(self, fn: Callable[..., object]) -> None:
        self.fn = fn

    async def aio(self, *args, **kwargs):
        return self.fn(*args, **kwargs)


async def _chunks(chunks):
    for chunk in chunks:
        yield chunk


class _FakeModalSandbox:
    object_id = "sb-1"

    def __init__(self, record: dict) -> None:
        self.record = record
        self.exec = _FakeAio(self._exec)
        self.terminate = _FakeAio(lambda: record.__setitem__("terminated", True))

    def _exec(self, *args: str, text: bool = True):
        self.record["exec"] = args
        stdout = self.record.get("stdout", [b"out", b"\xff\n"])
        return types.SimpleNamespace(stdout=_chunks(stdout), stderr=_chunks([b"err\n"]), wait=_FakeAio(lambda: 3))


def _fake_modal(monkeypatch, record: dict) -> None:
    def create(**kwargs):
        record["create"] = kwargs
        return _FakeModalSandbox(record)

    def connect(token_id, secret):
        record["open_clients"] = record.get("open_clients", 0) + 1
        close = lambda: record.__setitem__("open_clients", record["open_clients"] - 1)  # noqa: E731  # tiny local factory
        return types.SimpleNamespace(credentials=(token_id, secret), close=_FakeAio(close))

    fake_modal = types.SimpleNamespace(
        Client=types.SimpleNamespace(from_credentials=_FakeAio(connect)),
        App=types.SimpleNamespace(lookup=_FakeAio(lambda name, **kwargs: name)),
        Image=types.SimpleNamespace(debian_slim=lambda: "slim", from_registry=lambda tag: tag),
        Sandbox=types.SimpleNamespace(
            create=_FakeAio(create), from_id=_FakeAio(lambda sandbox_id, client: _FakeModalSandbox(record))
        ),
    )
    monkeypatch.setitem(sys.modules, "modal", fake_modal)


@pytest.mark.asyncio
async def test_modal_lifecycle_goes_through_the_sdk(monkeypatch):
    record: dict = {}
    _fake_modal(monkeypatch, record)

    handle = await litellm.acreate_sandbox(
        provider="modal", api_key="id:secret", timeout=60, allow_internet_access=False, app_name="my-app"
    )
    result = await litellm.arun_code(provider="modal", container=handle, code="exit 3", language="bash")
    deleted = await litellm.adelete_sandbox(provider="modal", container=handle)

    assert handle.id == "sb-1"
    assert record["create"]["client"].credentials == ("id", "secret")
    assert record["create"]["app"] == "my-app"
    assert record["create"]["timeout"] == 60
    assert record["create"]["block_network"] is True
    cpu_request, cpu_limit = record["create"]["cpu"]
    memory_request, memory_limit = record["create"]["memory"]
    assert cpu_request == cpu_limit and memory_request == memory_limit
    assert "exit 3" in record["exec"][-1]
    assert (result.stdout, result.stderr, result.exit_code) == ("out\ufffd\n", "err\n", 3)
    assert deleted is True and record["terminated"] is True
    assert record["open_clients"] == 0


@pytest.mark.asyncio
async def test_modal_stops_reading_output_past_the_cap_and_closes_its_client(monkeypatch):
    read: list[int] = []

    def endless():
        while True:
            read.append(1)
            yield b"x" * (1024 * 1024)

    record: dict = {"stdout": endless()}
    _fake_modal(monkeypatch, record)

    with pytest.raises(ValueError, match="exceeded"):
        await litellm.arun_code(provider="modal", container="sb-1", code="1", api_key="id:secret")
    assert len(read) == SANDBOX_MAX_OUTPUT_BYTES // (1024 * 1024) + 1
    assert record["open_clients"] == 0


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["signaled", "oom_killed"])
async def test_tensorlake_reports_a_killed_process_by_its_status(status):
    def route(method: str, url: str, json: object) -> object:
        if method == "POST":
            return {"pid": 7, "status": status, "exit_code": None}
        return {"lines": []}

    result = await litellm.arun_code(
        provider="tensorlake", container="tl_1", code="1", api_key="k", client=FakeHTTPClient(route)
    )

    assert (result.exit_code, result.error["name"], result.error["value"]) == (None, status, status)


@pytest.mark.asyncio
async def test_tensorlake_stops_polling_when_the_sandbox_goes_away(monkeypatch):
    monkeypatch.setattr("litellm.llms.tensorlake.sandbox.transformation.PROCESS_POLL_SECONDS", 0)
    polls = []

    def route(method: str, url: str, json: object) -> object:
        if method == "POST":
            return {"pid": 7, "status": "running"}
        polls.append(url)
        return {"pid": 7, "status": "running"} if len(polls) < 3 else {"error": "sandbox terminated"}

    with pytest.raises(RuntimeError, match="stopped before process 7 finished"):
        await litellm.arun_code(
            provider="tensorlake", container="tl_1", code="1", api_key="k", client=FakeHTTPClient(route)
        )
    assert len(polls) == 3


@pytest.mark.asyncio
async def test_tensorlake_command_outliving_the_idle_timeout_returns_and_extends_the_cost_window(monkeypatch):
    monkeypatch.setattr("litellm.llms.tensorlake.sandbox.transformation.PROCESS_POLL_SECONDS", 0)
    polls = []

    def route(method: str, url: str, json: object) -> object:
        if method == "POST" and url.endswith("/sandboxes"):
            return {"sandbox_id": "tl_1", "sandbox_url": "https://tl_1.sandbox.example"}
        if method == "POST":
            return {"pid": 7, "status": "running"}
        if url.endswith("/7"):
            polls.append(url)
            return {"pid": 7, "status": "exited", "exit_code": 0}
        return {"lines": ["done"]}

    client = FakeHTTPClient(route)
    handle = await litellm.acreate_sandbox(provider="tensorlake", api_key="k", timeout=60, client=client)
    handle.expires_at = 0.0

    result = await litellm.arun_code(provider="tensorlake", container=handle, code="1", client=client)

    assert (result.stdout, result.exit_code, len(polls)) == ("done\n", 0, 1)
    assert handle.expires_at == pytest.approx(time.time() + 60, abs=5)


@pytest.mark.asyncio
async def test_boat_sandboxes_never_receive_the_account_secrets():
    client = FakeHTTPClient(_boat)
    await litellm.acreate_sandbox(provider="boat", api_key="k", client=client)
    assert client.calls[0][3]["noEnv"] is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "provider, route, blocked",
    [
        ("boat", _boat, {"mode": "deny"}),
        ("tensorlake", _tensorlake_route(), {"allow_internet_access": False}),
    ],
)
async def test_blocking_internet_access_reaches_the_provider(provider, route, blocked):
    client = FakeHTTPClient(route)
    await litellm.acreate_sandbox(provider=provider, api_key="k", allow_internet_access=False, client=client)
    await litellm.acreate_sandbox(provider=provider, api_key="k", client=client)
    assert client.calls[0][3]["network"] == blocked
    assert "network" not in client.calls[1][3]


@pytest.mark.asyncio
async def test_blaxel_refuses_to_create_a_sandbox_it_cannot_cut_off_from_the_internet():
    client = FakeHTTPClient(_blaxel)
    with pytest.raises(ValueError, match="internet"):
        await litellm.acreate_sandbox(provider="blaxel", api_key="k", allow_internet_access=False, client=client)
    assert client.calls == []


@pytest.mark.asyncio
async def test_an_estimate_stops_at_the_sandbox_timeout():
    client = FakeHTTPClient(_blaxel)
    handle = await litellm.acreate_sandbox(provider="blaxel", api_key="k", timeout=600, client=client)
    handle.created_at -= 3600
    handle.expires_at -= 3600

    cost = await litellm.asandbox_cost(provider="blaxel", container=handle)

    assert cost.seconds == pytest.approx(600)


@pytest.mark.asyncio
async def test_deleting_twice_keeps_the_first_final_cost():
    client = FakeHTTPClient(_blaxel)
    handle = await litellm.acreate_sandbox(provider="blaxel", api_key="k", client=client)
    await litellm.adelete_sandbox(provider="blaxel", container=handle, client=client)
    first = handle.final_cost
    handle.created_at -= 100

    await litellm.adelete_sandbox(provider="blaxel", container=handle, client=client)

    assert handle.final_cost == first


@pytest.mark.asyncio
async def test_a_stalled_usage_read_does_not_hold_up_delete(monkeypatch):
    monkeypatch.setattr(sandbox_main, "COST_BEFORE_DELETE_TIMEOUT_SECONDS", 0.01)

    def route(method: str, url: str, json: object) -> object:
        return asyncio.sleep(30) if url.endswith("/usage") else _boat(method, url, json)

    client = FakeHTTPClient(route)
    handle = await litellm.acreate_sandbox(provider="boat", api_key="k", client=client)

    assert await litellm.adelete_sandbox(provider="boat", container=handle, client=client) is True
    assert handle.final_cost.source == "unknown"


@pytest.mark.asyncio
@pytest.mark.parametrize("sandbox_id", ["evil.example/x", "a.b", "a@evil.example", ""])
async def test_tensorlake_refuses_a_bare_id_that_could_change_the_host(sandbox_id):
    client = FakeHTTPClient(_tensorlake_route())

    with pytest.raises(ValueError, match="Invalid Tensorlake sandbox id"):
        await litellm.arun_code(provider="tensorlake", container=sandbox_id, code="1", api_key="k", client=client)
    with pytest.raises(ValueError, match="Invalid Tensorlake sandbox id"):
        await litellm.arun_code(
            provider="tensorlake",
            container=ContainerHandle(id=sandbox_id, provider="tensorlake"),
            code="1",
            api_key="k",
            client=client,
        )
    assert client.calls == []


@pytest.mark.asyncio
async def test_a_sandbox_deleted_after_its_timeout_is_only_charged_up_to_the_timeout():
    client = FakeHTTPClient(_blaxel)
    handle = await litellm.acreate_sandbox(provider="blaxel", api_key="k", timeout=600, client=client)
    handle.created_at -= 3600
    handle.expires_at -= 3600

    await litellm.adelete_sandbox(provider="blaxel", container=handle, client=client)

    assert handle.final_cost.seconds == pytest.approx(600)


@pytest.mark.asyncio
@pytest.mark.parametrize("stream", ["stdout", "stderr"])
async def test_tensorlake_fails_the_run_when_reading_the_output_fails(stream):
    route = _tensorlake_route()

    def failing(method: str, url: str, json: object) -> object:
        return 500 if url.endswith(f"/{stream}") else route(method, url, json)

    client = FakeHTTPClient(failing)
    handle = await litellm.acreate_sandbox(provider="tensorlake", api_key="k", client=client)
    with pytest.raises(httpx.HTTPStatusError):
        await litellm.arun_code(provider="tensorlake", container=handle, code="print(1)", client=client)


@pytest.mark.asyncio
async def test_boat_cost_read_that_fails_is_an_error_not_a_zero_cost():
    client = FakeHTTPClient(lambda method, url, json: 500 if url.endswith("/usage") else _boat(method, url, json))
    with pytest.raises(httpx.HTTPStatusError):
        await litellm.asandbox_cost(provider="boat", container="bx_1", api_key="k", client=client)


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["boat", "blaxel"])
async def test_a_command_reply_past_the_response_cap_stops_being_read(provider):
    oversized = "x" * (SANDBOX_MAX_RESPONSE_BYTES + 8 * STREAM_CHUNK_BYTES)
    routes = {"boat": _boat, "blaxel": _blaxel}

    def route(method: str, url: str, json: object) -> object:
        if url.endswith(("/commands", "/process")):
            return {"stdout": oversized, "stderr": "", "exitCode": 0}
        return routes[provider](method, url, json)

    client = FakeHTTPClient(route)
    handle = await litellm.acreate_sandbox(provider=provider, api_key="k", client=client)
    with pytest.raises(ValueError, match="exceeded"):
        await litellm.arun_code(provider=provider, container=handle, code="1", client=client)

    reply = client.responses[-1]
    assert (reply.chunks_read, reply.closed) == (SANDBOX_MAX_RESPONSE_BYTES // STREAM_CHUNK_BYTES + 1, True)
