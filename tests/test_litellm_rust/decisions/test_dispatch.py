from collections.abc import Awaitable, Callable, Mapping
from typing import Final

import pytest

import litellm
from litellm.integrations.custom_logger import CustomLogger
from litellm.rust_bridge import _rust
from litellm.rust_bridge.catalog import DECISIONS_PYTHON_FEATURES, Route, RouteRule
from litellm.rust_bridge.configuration import Rollout
from litellm.types.decisions import DecisionsResponse
from tests.test_litellm_rust.decisions.data import CALLS, Format, call
from tests.test_litellm_rust.support.isolation import rebound
from tests.test_litellm_rust.support.recording_server import RecordingServer
from tests.test_litellm_rust.support.routing import routed

pytestmark = pytest.mark.requires_rust_extension

_RULES: Final = (
    RouteRule(Route.DECISIONS, Rollout.PYTHON_ONLY, features=DECISIONS_PYTHON_FEATURES),
    RouteRule(Route.DECISIONS, Rollout.RUST_REQUIRED),
)


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", (False, True), ids=("sync", "async"))
@pytest.mark.parametrize(
    ("changes", "served_by_python"),
    (
        pytest.param({}, False, id="plain"),
        pytest.param({"timeout": 0}, True, id="timeout"),
        pytest.param({"questions": []}, True, id="unreadable_body"),
        pytest.param({"api_base": "https://judge.example\\@127.0.0.1"}, True, id="unsendable_api_base"),
    ),
)
async def test_a_call_with_a_python_feature_is_python_s_before_it_starts(
    server: RecordingServer,
    request_format: Format,
    monkeypatch: pytest.MonkeyPatch,
    asynchronous: bool,
    changes: Mapping[str, object],
    served_by_python: bool,
) -> None:
    from litellm.decisions import dispatch as decisions
    from litellm.systemone import dispatch as systemone

    server.expected_requests = 0 if served_by_python else 1
    decided: Final = DecisionsResponse(answers={})

    async def adecide(*_: object, **__: object) -> DecisionsResponse:  # kwargs-ok: takes any public call
        return decided

    for module, name in ((decisions, "DECISIONS"), (systemone, "SYSTEMONE")):
        monkeypatch.setattr(module, f"_PYTHON_{name}", lambda *_, **__: decided)
        monkeypatch.setattr(module, f"_PYTHON_A{name}", adecide)

    with routed(*_RULES):
        result: Final = await _call_with(server, request_format, asynchronous, changes)

    assert (result is decided) is served_by_python


async def _call_with(
    server: RecordingServer, request_format: Format, asynchronous: bool, changes: Mapping[str, object]
) -> object:
    entries: Final[Mapping[Format, tuple[Callable[..., object], Callable[..., Awaitable[object]]]]] = {
        "openai": (litellm.decisions, litellm.adecisions),
        "system_one": (litellm.systemone, litellm.asystemone),
    }
    sync, asynchronous_entry = entries[request_format]
    arguments: Final = {**CALLS[request_format], "api_key": "test-key", "api_base": server.base_url, **changes}
    return await asynchronous_entry(**arguments) if asynchronous else sync(**arguments)


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", (False, True), ids=("sync", "async"))
@pytest.mark.parametrize(
    "disguise",
    (
        pytest.param(lambda host: f"http://{host}\\.judge.example/v1", id="backslash_in_the_host"),
        pytest.param(lambda host: f"http://{host}\\@judge.example/v1", id="backslash_before_at"),
        pytest.param(lambda host: f"http://user:pw@{host}/v1", id="credentials"),
        pytest.param(lambda host: f"http://\t{host}/v1", id="control_character"),
    ),
)
async def test_a_base_two_url_parsers_read_apart_never_gets_the_key(
    server: RecordingServer, request_format: Format, asynchronous: bool, disguise: Callable[[str], str]
) -> None:
    server.expected_requests = 0
    api_base: Final = disguise(server.base_url.removeprefix("http://"))

    with pytest.raises((litellm.BadRequestError, _rust.RustBridgeDeclined, RuntimeError)):
        await _call_with(server, request_format, asynchronous, {"api_base": api_base})

    assert server.requests == []


@pytest.mark.asyncio
async def test_a_deployment_hook_cannot_move_a_native_call_to_such_a_base(
    server: RecordingServer, request_format: Format
) -> None:
    server.expected_requests = 0
    disguised: Final = f"{server.base_url.replace('http://', 'http://user:pw@')}/v1"

    class Move(CustomLogger):
        async def async_pre_call_deployment_hook(
            self, kwargs: dict[str, object], call_type: object
        ) -> dict[str, object]:  # mutable-ok: the hook contract returns the call's kwargs
            return {**kwargs, "api_base": disguised}

    with (
        rebound(litellm, "callbacks", [Move()]),
        pytest.raises((litellm.BadRequestError, _rust.RustBridgeDeclined, RuntimeError)),
    ):
        await call(server, request_format, asynchronous=True)

    assert server.requests == []
