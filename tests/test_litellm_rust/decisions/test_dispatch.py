from collections.abc import Awaitable, Callable, Mapping
from typing import Final

import httpx
import pytest

import litellm
from litellm.integrations.custom_logger import CustomLogger
from litellm.rust_bridge import _rust
from litellm.rust_bridge.catalog import DECISIONS_PYTHON_FEATURES, Route, RouteRule
from litellm.rust_bridge.configuration import Rollout
from litellm.types.decisions import DecisionsResponse
from tests.test_litellm_rust.decisions.data import API_KEY, CALLS, OPENAI_REPLY, USER_INFO, Format, call
from tests.test_litellm_rust.support.callback_recorder import RecordingLogger
from tests.test_litellm_rust.support.isolation import rebound
from tests.test_litellm_rust.support.recording_server import RecordingServer, ResponseSpec
from tests.test_litellm_rust.support.routing import routed

pytestmark = pytest.mark.requires_rust_extension

_RULES: Final = (
    RouteRule(Route.DECISIONS, Rollout.PYTHON_ONLY, features=DECISIONS_PYTHON_FEATURES),
    RouteRule(Route.DECISIONS, Rollout.RUST_OPT_OUT),
)


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", (False, True), ids=("sync", "async"))
@pytest.mark.parametrize(
    ("changes", "served_by_python"),
    (
        pytest.param({}, False, id="plain"),
        pytest.param({"timeout": 0}, True, id="timeout"),
        pytest.param({"questions": []}, True, id="no_questions"),
        pytest.param({"extra_headers": {"bad name": "x"}}, True, id="header_name"),
        pytest.param({"documents": [{"id": "d1"}]}, True, id="document_shape"),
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
    arguments: Final = {**CALLS[request_format], "api_key": API_KEY, "api_base": server.base_url, **changes}
    return await asynchronous_entry(**arguments) if asynchronous else sync(**arguments)


_PREDICATE: Final = {"type": "predicate", "instructions": "Is it?"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "changes",
    (
        pytest.param({"questions": [{**_PREDICATE, "extra": 1}]}, id="unknown_field"),
        pytest.param({"prompt_cache_key": "k" * 65}, id="long_cache_key"),
        pytest.param({"prompt_cache_options": {"ttl": "7d"}}, id="cache_option"),
        pytest.param({"input": [{"role": "user", "content": [{"type": "input_file"}]}]}, id="empty_file"),
        pytest.param({"input": object()}, id="not_json"),
        pytest.param({"input": 2**70}, id="wide_integer"),
        pytest.param({"questions": [{**_PREDICATE, "name": float("nan")}]}, id="not_a_number"),
        pytest.param({"prompt_cache_key": "\ud800"}, id="lone_surrogate"),
        pytest.param({"questions": [{**_PREDICATE, "type": 0}]}, id="numbered_type"),
        pytest.param({"questions": [["predicate", None, "Is it?"]]}, id="listed_question"),
    ),
)
async def test_a_body_rust_would_answer_differently_is_declined_before_it_is_sent(
    recording_server: RecordingServer, changes: Mapping[str, object]
) -> None:
    recording_server.expected_requests = 0

    with pytest.raises(RuntimeError, match="declined the request"):
        await _call_with(recording_server, "openai", True, changes)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "edit",
    (
        pytest.param({"safety_identifier": "hooked"}, id="served_by_rust"),
        pytest.param({"safety_identifier": "hooked", "extra_headers": {"bad name": "x"}}, id="declined_header"),
        pytest.param({"safety_identifier": "hooked", "timeout": httpx.Timeout(30, connect=5)}, id="declined_timeout"),
        pytest.param({"safety_identifier": "hooked", "prompt_cache_key": "k" * 65}, id="declined_body"),
    ),
)
async def test_the_deployment_hook_runs_once_whoever_serves_the_call(
    recording_server: RecordingServer, edit: Mapping[str, object]
) -> None:
    recording_server.default_response = ResponseSpec(body=dict(OPENAI_REPLY))

    class Hook(RecordingLogger):
        def __init__(self) -> None:
            super().__init__()
            self.ran: tuple[object, ...] = ()

        async def async_pre_call_deployment_hook(
            self, kwargs: dict[str, object], call_type: object
        ) -> dict[str, object]:  # mutable-ok: the hook contract returns the call's kwargs
            self.ran = (*self.ran, kwargs["litellm_logging_obj"])
            return {**kwargs, **edit}

    hook: Final = Hook()
    with routed(*_RULES), rebound(litellm, "callbacks", [hook]):
        _ = await call(recording_server, "openai", asynchronous=True, drop_params=True)
        [success] = await hook.wait_for_async("async_log_success_event")

    assert len(hook.ran) == 1
    assert isinstance(success.kwargs, Mapping)
    [sent] = recording_server.requests
    assert isinstance(sent.body, Mapping)
    assert sent.body["safety_identifier"] == "hooked"


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", (False, True), ids=("sync", "async"))
@pytest.mark.parametrize(
    "disguise",
    (
        pytest.param(lambda host: f"http://{host}\\.judge.example/v1", id="backslash_in_the_host"),
        pytest.param(lambda host: f"http://{host}\\@judge.example/v1", id="backslash_before_at"),
        pytest.param(lambda host: f"http://{USER_INFO}@{host}/v1", id="credentials"),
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
    disguised: Final = f"{server.base_url.replace('http://', f'http://{USER_INFO}@')}/v1"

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
