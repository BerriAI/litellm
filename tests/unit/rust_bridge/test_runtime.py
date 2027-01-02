from __future__ import annotations

import traceback
from collections.abc import Callable, Generator
from typing import Final, Protocol

import pytest

from litellm.exceptions import APIError
from litellm.litellm_core_utils.add_retry_fallback_headers import get_hidden_params_dict
from litellm.llms.base_llm.ocr.transformation import OCRResponse
from litellm.llms.custom_httpx.upstream_proxy import upstream_proxy_scope
from litellm.rust_bridge import bindings, configuration, runtime
from litellm.rust_bridge._rust import RustBridgeDeclined, RustUpstreamError
from litellm.rust_bridge.catalog import Route, RouteContext, RouteRule
from litellm.rust_bridge.configuration import Rollout
from litellm.rust_bridge.execution import AsyncStream, Complete, StreamChunk, SyncStream


@pytest.fixture(autouse=True)
def rust_configuration(monkeypatch: pytest.MonkeyPatch) -> Generator[None]:
    monkeypatch.delenv("LITELLM_RUST", raising=False)
    configuration.reset_rust_configuration()
    yield
    configuration.reset_rust_configuration()


class NativeFn(Protocol):
    def __call__(self) -> str: ...


CONTEXT: Final = RouteContext(Route.MESSAGES, provider="anthropic", model="model")
RUST: Final = "rust"
PYTHON: Final = "python"


def binding(native: NativeFn | None) -> bindings.NativeBinding[NativeFn]:
    bound: Final[bindings.NativeBinding[NativeFn]] = bindings.NativeBinding("_messages", validate=lambda _: None)
    bound.override(native)
    return bound


def rules(rollout: Rollout) -> tuple[RouteRule, ...]:
    return (RouteRule(Route.MESSAGES, rollout, providers=frozenset({"anthropic"})),)


class Recorder:
    def __init__(self, native_effect: BaseException | None = None) -> None:
        self._native_effect: Final = native_effect
        self.calls: tuple[str, ...] = ()

    def rust(self) -> str:
        self.calls = (*self.calls, RUST)
        if self._native_effect is not None:
            raise self._native_effect
        return RUST

    def python(self) -> str:
        self.calls = (*self.calls, PYTHON)
        return PYTHON


def recorder(native_effect: BaseException | None = None) -> Recorder:
    return Recorder(native_effect)


def run(rollout: Rollout, calls: Recorder, *, native_missing: bool = False, context: RouteContext = CONTEXT) -> str:
    return runtime.run(
        context,
        binding=binding(None if native_missing else calls.rust),
        native=lambda fn: fn(),
        python=calls.python,
        rules=rules(rollout),
    )


@pytest.mark.parametrize(
    ("rollout", "switch", "expected"),
    (
        (Rollout.PYTHON_ONLY, None, (PYTHON,)),
        (Rollout.PYTHON_ONLY, True, (PYTHON,)),
        (Rollout.RUST_OPT_IN, None, (PYTHON,)),
        (Rollout.RUST_OPT_IN, True, (RUST,)),
        (Rollout.RUST_OPT_OUT, None, (RUST,)),
        (Rollout.RUST_OPT_OUT, False, (PYTHON,)),
        (Rollout.RUST_REQUIRED, None, (RUST,)),
        (Rollout.RUST_REQUIRED, False, (RUST,)),
    ),
)
def test_rollout_and_switch_select_native_or_python(
    rollout: Rollout, switch: bool | None, expected: tuple[str, ...]
) -> None:
    calls: Final = recorder()
    if switch is not None:
        configuration.rust(switch)

    assert run(rollout, calls) == expected[-1]
    assert calls.calls == expected


def test_environment_switch_enables_opt_in_route(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: Final = recorder()
    monkeypatch.setenv("LITELLM_RUST", "1")

    assert run(Rollout.RUST_OPT_IN, calls) == "rust"
    assert calls.calls == (RUST,)


@pytest.mark.parametrize(
    ("rollout", "environment", "switch", "expected"),
    (
        (Rollout.RUST_OPT_IN, "0", True, (PYTHON,)),
        (Rollout.RUST_OPT_OUT, "0", True, (PYTHON,)),
        (Rollout.RUST_OPT_IN, "1", False, (RUST,)),
        (Rollout.RUST_OPT_OUT, "1", False, (RUST,)),
        (Rollout.RUST_REQUIRED, "0", False, (RUST,)),
        (Rollout.PYTHON_ONLY, "1", True, (PYTHON,)),
    ),
)
def test_environment_switch_wins_over_process_switch(
    monkeypatch: pytest.MonkeyPatch,
    rollout: Rollout,
    environment: str,
    switch: bool,
    expected: tuple[str, ...],
) -> None:
    calls: Final = recorder()
    monkeypatch.setenv("LITELLM_RUST", environment)
    configuration.rust(switch)

    assert run(rollout, calls) == expected[-1]
    assert calls.calls == expected


def test_context_outside_rule_stays_on_python() -> None:
    calls: Final = recorder()
    configuration.rust(True)

    assert run(Rollout.RUST_REQUIRED, calls, context=RouteContext(Route.MESSAGES, provider="openai")) == "python"
    assert run(Rollout.RUST_REQUIRED, calls, context=RouteContext(Route.RESPONSES, provider="anthropic")) == "python"
    assert calls.calls == (PYTHON, PYTHON)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "context",
    (
        RouteContext(Route.CHAT_COMPLETIONS, provider="anthropic"),
        RouteContext(Route.CHAT_COMPLETIONS, provider="bedrock"),
        RouteContext(Route.RESPONSES, provider="openai"),
        RouteContext(Route.TRANSCRIPTION, provider="openai"),
    ),
)
async def test_shipped_python_routes_never_load_native(monkeypatch: pytest.MonkeyPatch, context: RouteContext) -> None:
    monkeypatch.setenv("LITELLM_RUST", "1")
    configuration.rust(True)
    calls: Final = recorder()

    def reject_load(value: object) -> NativeFn | None:
        pytest.fail("Python-only dispatch must not load a native binding")

    bound: Final = bindings.NativeBinding("_messages", validate=reject_load)

    async def native(fn: NativeFn) -> str:
        return fn()

    async def python() -> str:
        return calls.python()

    assert runtime.run(context, binding=bound, native=lambda fn: fn(), python=calls.python) == PYTHON
    assert await runtime.arun(context, binding=bound, native=native, python=python) == PYTHON
    assert calls.calls == (PYTHON, PYTHON)


def test_native_decline_falls_back_to_python_once() -> None:
    calls: Final = recorder(RustBridgeDeclined("unsupported"))

    assert run(Rollout.RUST_OPT_OUT, calls) == "python"
    assert calls.calls == (RUST, PYTHON)


def test_unavailable_native_falls_back_to_python() -> None:
    calls: Final = recorder()

    assert run(Rollout.RUST_OPT_OUT, calls, native_missing=True) == "python"
    assert calls.calls == (PYTHON,)


@pytest.mark.asyncio
@pytest.mark.parametrize("missing", (False, True))
async def test_python_fallback_does_not_claim_rust_execution(missing: bool) -> None:
    calls: Final = recorder(RustBridgeDeclined("unsupported"))
    bound: Final = binding(None if missing else calls.rust)
    expected: Final = OCRResponse(pages=[], model="python")

    def native(fn: NativeFn) -> OCRResponse:
        fn()
        pytest.fail("native must decline before constructing a response")

    async def anative(fn: NativeFn) -> OCRResponse:
        return native(fn)

    async def python() -> OCRResponse:
        return expected

    assert (
        runtime.run(CONTEXT, binding=bound, native=native, python=lambda: expected, rules=rules(Rollout.RUST_OPT_OUT))
        is expected
    )
    assert (
        await runtime.arun(CONTEXT, binding=bound, native=anative, python=python, rules=rules(Rollout.RUST_OPT_OUT))
        is expected
    )
    assert get_hidden_params_dict(expected) == {}


@pytest.mark.asyncio
@pytest.mark.parametrize("shape", ("model", "dict"))
@pytest.mark.parametrize("asynchronous", (False, True))
@pytest.mark.parametrize("cache_key", (None, "test-cache-key"))
@pytest.mark.parametrize("route", (Route.MESSAGES, Route.OCR))
async def test_native_response_marker_reaches_caller_with_existing_metadata(
    shape: str, asynchronous: bool, cache_key: str | None, route: Route
) -> None:
    context: Final = RouteContext(route, provider="anthropic", model="model")
    required: Final = (RouteRule(route, Rollout.RUST_REQUIRED, providers=frozenset({"anthropic"})),)
    hidden: Final = {
        "additional_headers": {"x-request-id": "upstream"},
        "response_cost": 0.01,
        **({"cache_key": cache_key} if cache_key is not None else {}),
    }
    response: Final[OCRResponse | dict[str, object]] = (
        OCRResponse(pages=[], model="native") if shape == "model" else {"content": "native", "_hidden_params": hidden}
    )
    if isinstance(response, OCRResponse):
        response._hidden_params = hidden  # pyright: ignore[reportPrivateUsage]  # seed SDK metadata to verify it survives native marking
    bound: Final[bindings.NativeBinding[Callable[[], object]]] = bindings.NativeBinding("ocr", validate=lambda _: None)
    bound.override(lambda: response)

    def python() -> object:
        pytest.fail("native success must not fall back")

    async def anative(fn: Callable[[], object]) -> object:
        return fn()

    async def apython() -> object:
        return python()

    result: Final = (
        await runtime.arun(context, binding=bound, native=anative, python=apython, rules=required)
        if asynchronous
        else runtime.run(context, binding=bound, native=lambda fn: fn(), python=python, rules=required)
    )
    assert result is response
    assert get_hidden_params_dict(result) == (
        {
            "response_cost": 0.01,
            "additional_headers": {"x-request-id": "upstream"},
            **({"cache_key": cache_key} if cache_key is not None else {}),
        }
        if shape == "dict"
        else {
            "response_cost": 0.01,
            "additional_headers": {
                "x-request-id": "upstream",
                "x-litellm-rust": "true",
                **({"x-litellm-cache-key": cache_key} if cache_key is not None and route is not Route.MESSAGES else {}),
            },
            **({"cache_key": cache_key} if cache_key is not None else {}),
        }
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", (False, True))
async def test_native_dict_response_reaches_caller_without_hidden_params_key(asynchronous: bool) -> None:
    response: Final[dict[str, object]] = {"content": "native"}
    bound: Final[bindings.NativeBinding[Callable[[], object]]] = bindings.NativeBinding("ocr", validate=lambda _: None)
    bound.override(lambda: response)

    def python() -> object:
        pytest.fail("native success must not fall back")

    async def anative(fn: Callable[[], object]) -> object:
        return fn()

    async def apython() -> object:
        return python()

    result: Final = (
        await runtime.arun(CONTEXT, binding=bound, native=anative, python=apython, rules=rules(Rollout.RUST_REQUIRED))
        if asynchronous
        else runtime.run(
            CONTEXT, binding=bound, native=lambda fn: fn(), python=python, rules=rules(Rollout.RUST_REQUIRED)
        )
    )
    assert result is response
    assert result == {"content": "native"}


class ScriptedStreamExecution:
    def __init__(self, chunks: tuple[bytes, ...]) -> None:
        self._steps: Final = iter((*(StreamChunk(chunk) for chunk in chunks), Complete(None)))
        self.closed = False

    def send(self, value: object) -> StreamChunk | Complete:
        return next(self._steps)

    def throw(self, error: BaseException) -> Complete:
        return Complete(None)

    def close(self) -> None:
        self.closed = True


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", (False, True))
async def test_native_stream_marker_reaches_caller_without_wrapping_or_consuming_the_stream(
    asynchronous: bool,
) -> None:
    chunks: Final = (b"event: message_start\n\n", b"event: message_stop\n\n")
    execution: Final = ScriptedStreamExecution(chunks)
    stream: Final[AsyncStream | SyncStream] = AsyncStream(execution, {}) if asynchronous else SyncStream(execution, {})
    bound: Final[bindings.NativeBinding[Callable[[], object]]] = bindings.NativeBinding(
        "messages", validate=lambda _: None
    )
    bound.override(lambda: stream)

    def python() -> object:
        pytest.fail("native success must not fall back")

    async def anative(fn: Callable[[], object]) -> object:
        return fn()

    async def apython() -> object:
        return python()

    result: Final = (
        await runtime.arun(CONTEXT, binding=bound, native=anative, python=apython, rules=rules(Rollout.RUST_REQUIRED))
        if asynchronous
        else runtime.run(
            CONTEXT, binding=bound, native=lambda fn: fn(), python=python, rules=rules(Rollout.RUST_REQUIRED)
        )
    )
    assert result is stream
    assert get_hidden_params_dict(result) == {"additional_headers": {"x-litellm-rust": "true"}}
    assert not execution.closed
    delivered: Final = tuple([chunk async for chunk in result]) if isinstance(result, AsyncStream) else tuple(result)
    assert delivered == chunks
    assert execution.closed


def test_upstream_error_maps_to_api_error_without_fallback() -> None:
    calls: Final = recorder(RustUpstreamError(429, "rate limited"))

    with pytest.raises(APIError, match="rate limited") as caught:
        run(Rollout.RUST_OPT_OUT, calls)

    assert caught.value.status_code == 429
    assert calls.calls == (RUST,)
    native_error: Final = caught.value.__cause__
    assert isinstance(native_error, RustUpstreamError)
    assert native_error.args == (429, "rate limited")


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", (False, True))
async def test_an_upstream_aws_signing_error_reaches_the_caller_without_its_signing_details(asynchronous: bool) -> None:
    session_token: Final = "".join(("Fwo", "GZXIvYXdzEXAMPLE/session+token=="))
    canonical_request: Final = (
        "'POST\\n/model/m/invoke\\n\\nhost:bedrock-runtime.us-west-2.amazonaws.com\\nx-amz-date:20261225T000000Z"
        f"\\nx-amz-security-token:{session_token}\\n\\nhost;x-amz-date;x-amz-security-token\\n{'a' * 64}'"
    )
    echoed: Final = (
        '{"message":"The request signature we calculated does not match the signature you provided.'
        f'\\n\\nThe Canonical String for this request should have been\\n{canonical_request}\\n"}}'
    )
    calls: Final = recorder(RustUpstreamError(403, echoed))

    async def native(fn: NativeFn) -> str:
        return fn()

    async def python() -> str:
        return calls.python()

    async def call() -> str:
        if asynchronous:
            return await runtime.arun(
                CONTEXT, binding=binding(calls.rust), native=native, python=python, rules=rules(Rollout.RUST_OPT_OUT)
            )
        return run(Rollout.RUST_OPT_OUT, calls)

    with pytest.raises(APIError) as caught:
        await call()

    logged_traceback: Final = "".join(traceback.format_exception(caught.value))
    assert caught.value.status_code == 403
    assert "The request signature we calculated does not match" in caught.value.message
    assert session_token not in str(caught.value)
    assert canonical_request not in str(caught.value)
    assert session_token not in logged_traceback
    assert "x-amz-security-token" not in logged_traceback
    native_error: Final = caught.value.__cause__
    assert isinstance(native_error, RustUpstreamError)
    assert native_error.args[0] == 403
    assert "The request signature we calculated does not match" in str(native_error.args[1])
    assert session_token not in str(native_error)


def test_a_failure_linked_after_an_upstream_error_still_shows_in_its_traceback() -> None:
    calls: Final = recorder(RustUpstreamError(503, "upstream unavailable"))
    first_attempt: Final = RuntimeError("the first attempt failed")

    with pytest.raises(APIError) as caught:
        run(Rollout.RUST_OPT_OUT, calls)

    _context_chain(caught.value)[-1].__context__ = first_attempt

    assert "the first attempt failed" in "".join(traceback.format_exception(caught.value))


def _context_chain(error: BaseException) -> tuple[BaseException, ...]:
    context: Final = error.__context__
    return (error,) if context is None else (error, *_context_chain(context))


def test_other_native_errors_propagate_without_fallback() -> None:
    failure: Final = ValueError("admitted")
    calls: Final = recorder(failure)

    with pytest.raises(ValueError, match="admitted") as caught:
        run(Rollout.RUST_OPT_OUT, calls)

    assert caught.value is failure
    assert calls.calls == (RUST,)


def test_required_route_rejects_unavailable_bridge() -> None:
    calls: Final = recorder()

    with pytest.raises(RuntimeError, match="Rust messages bridge is unavailable"):
        run(Rollout.RUST_REQUIRED, calls, native_missing=True)

    assert PYTHON not in calls.calls


def test_required_route_rejects_native_decline() -> None:
    calls: Final = recorder(RustBridgeDeclined("unsupported"))

    with pytest.raises(RuntimeError, match="declined the request: unsupported"):
        run(Rollout.RUST_REQUIRED, calls)

    assert PYTHON not in calls.calls


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("native_effect", "native_missing", "expected"),
    (
        (None, False, (RUST,)),
        (RustBridgeDeclined("unsupported"), False, (RUST, PYTHON)),
        (None, True, (PYTHON,)),
    ),
)
async def test_arun_mirrors_sync_fallback(
    native_effect: BaseException | None, native_missing: bool, expected: tuple[str, ...]
) -> None:
    calls: Final = recorder(native_effect)

    async def native(fn: NativeFn) -> str:
        return fn()

    async def python() -> str:
        return calls.python()

    result: Final = await runtime.arun(
        CONTEXT,
        binding=binding(None if native_missing else calls.rust),
        native=native,
        python=python,
        rules=rules(Rollout.RUST_OPT_OUT),
    )

    assert result == expected[-1]
    assert calls.calls == expected


@pytest.mark.asyncio
async def test_arun_required_route_rejects_unavailable_bridge() -> None:
    async def python() -> str:
        pytest.fail("fallback must not run")

    with pytest.raises(RuntimeError, match="is unavailable"):
        await runtime.arun(
            CONTEXT,
            binding=binding(None),
            native=lambda fn: python(),
            python=python,
            rules=rules(Rollout.RUST_REQUIRED),
        )


@pytest.mark.asyncio
async def test_arun_upstream_error_maps_to_api_error_without_fallback() -> None:
    calls: Final = recorder(RustUpstreamError(503, "upstream unavailable"))

    async def native(fn: NativeFn) -> str:
        return fn()

    async def python() -> str:
        return calls.python()

    with pytest.raises(APIError, match="upstream unavailable") as caught:
        await runtime.arun(
            CONTEXT,
            binding=binding(calls.rust),
            native=native,
            python=python,
            rules=rules(Rollout.RUST_OPT_OUT),
        )

    assert caught.value.status_code == 503
    assert calls.calls == (RUST,)


async def run_without_python(
    rollout: Rollout,
    calls: Recorder,
    *,
    asynchronous: bool,
    native_missing: bool = False,
    context: RouteContext = CONTEXT,
) -> str:
    bound: Final = binding(None if native_missing else calls.rust)
    if not asynchronous:
        return runtime.run(
            context, binding=bound, native=lambda fn: fn(), python=runtime.NO_PYTHON, rules=rules(rollout)
        )

    async def native(fn: NativeFn) -> str:
        return fn()

    return await runtime.arun(context, binding=bound, native=native, python=runtime.NO_PYTHON, rules=rules(rollout))


@pytest.mark.parametrize("asynchronous", (False, True))
@pytest.mark.parametrize("switch", (None, False, True))
async def test_route_without_python_runs_native_whatever_the_rust_switch(
    asynchronous: bool, switch: bool | None
) -> None:
    calls: Final = recorder()
    if switch is not None:
        configuration.rust(switch)

    assert await run_without_python(Rollout.RUST_REQUIRED, calls, asynchronous=asynchronous) == RUST
    assert calls.calls == (RUST,)


@pytest.mark.parametrize("asynchronous", (False, True))
@pytest.mark.parametrize(
    ("native_missing", "effect", "message"),
    (
        (True, None, "Rust messages bridge is unavailable"),
        (False, RustBridgeDeclined("unsupported"), "Rust messages bridge declined the request: unsupported"),
    ),
)
async def test_route_without_python_raises_when_native_cannot_serve_the_call(
    asynchronous: bool, native_missing: bool, effect: BaseException | None, message: str
) -> None:
    calls: Final = recorder(effect)

    with pytest.raises(RuntimeError, match=message) as raised:
        await run_without_python(Rollout.RUST_REQUIRED, calls, asynchronous=asynchronous, native_missing=native_missing)

    assert not isinstance(raised.value, runtime.NoPythonImplementationError)


@pytest.mark.parametrize("asynchronous", (False, True))
@pytest.mark.parametrize("switch", (None, False, True))
@pytest.mark.parametrize(
    ("rollout", "context"),
    (
        (Rollout.PYTHON_ONLY, CONTEXT),
        (Rollout.RUST_OPT_IN, CONTEXT),
        (Rollout.RUST_OPT_OUT, CONTEXT),
        (Rollout.RUST_REQUIRED, RouteContext(Route.MESSAGES, provider="unmatched", model="model")),
    ),
    ids=("python-only", "opt-in", "opt-out", "no-matching-rule"),
)
async def test_route_without_python_rejects_rules_that_could_select_python(
    asynchronous: bool, switch: bool | None, rollout: Rollout, context: RouteContext
) -> None:
    calls: Final = recorder()
    if switch is not None:
        configuration.rust(switch)

    with pytest.raises(runtime.NoPythonImplementationError, match="messages has no Python implementation"):
        await run_without_python(rollout, calls, asynchronous=asynchronous, context=context)

    assert calls.calls == ()


_PROXY: Final = "http://jp.invalid:3128"


def test_upstream_proxy_refuses_an_egress_route_dispatched_to_rust() -> None:
    calls: Final = recorder()

    with upstream_proxy_scope(_PROXY, lambda: True):
        with pytest.raises(
            ValueError, match="upstream_proxy cannot be used with messages when the Rust bridge handles it"
        ):
            run(Rollout.RUST_OPT_OUT, calls)

    assert calls.calls == ()


def test_upstream_proxy_refusal_names_the_context_and_the_way_out_before_any_dispatch() -> None:
    calls: Final = recorder()

    with upstream_proxy_scope(_PROXY, lambda: True):
        with pytest.raises(ValueError, match="remove upstream_proxy from this deployment") as caught:
            run(Rollout.RUST_REQUIRED, calls, native_missing=True)

    assert "LITELLM_RUST=false" not in str(caught.value), "a required route ignores the switch, so it is no way out"
    assert "provider='anthropic'" in str(caught.value)
    assert "model='model'" in str(caught.value)
    assert calls.calls == (), "the refusal must precede native admission and the Python fallback"


def test_upstream_proxy_refusal_on_an_opt_in_route_points_at_the_switch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LITELLM_RUST", "1")

    with upstream_proxy_scope(_PROXY, lambda: True):
        with pytest.raises(ValueError, match="Set LITELLM_RUST=false"):
            run(Rollout.RUST_OPT_IN, recorder())


def test_upstream_proxy_refusal_applies_when_the_environment_switches_an_opt_in_route(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LITELLM_RUST", "1")
    calls: Final = recorder()

    with upstream_proxy_scope(_PROXY, lambda: True):
        with pytest.raises(ValueError, match="when the Rust bridge handles it"):
            run(Rollout.RUST_OPT_IN, calls)

    assert calls.calls == ()


def test_opt_in_route_that_stays_on_python_still_honours_the_proxy() -> None:
    calls: Final = recorder()

    with upstream_proxy_scope(_PROXY, lambda: True):
        assert run(Rollout.RUST_OPT_IN, calls) == PYTHON

    assert calls.calls == (PYTHON,)


def test_upstream_proxy_does_not_block_local_routes_with_no_egress() -> None:
    calls: Final = recorder()
    context: Final = RouteContext(Route.TOKEN_COUNTER)
    local: Final = (RouteRule(Route.TOKEN_COUNTER, Rollout.RUST_REQUIRED),)

    with upstream_proxy_scope(_PROXY, lambda: True):
        result: Final = runtime.run(
            context, binding=binding(calls.rust), native=lambda fn: fn(), python=calls.python, rules=local
        )

    assert result == RUST
    assert calls.calls == (RUST,)


@pytest.mark.asyncio
async def test_arun_refuses_an_egress_route_dispatched_to_rust() -> None:
    calls: Final = recorder()

    async def native(fn: NativeFn) -> str:
        return fn()

    async def python() -> str:
        return calls.python()

    with upstream_proxy_scope(_PROXY, lambda: True):
        with pytest.raises(ValueError, match="upstream_proxy cannot be used with messages"):
            await runtime.arun(
                CONTEXT,
                binding=binding(calls.rust),
                native=native,
                python=python,
                rules=rules(Rollout.RUST_OPT_OUT),
            )

    assert calls.calls == ()
