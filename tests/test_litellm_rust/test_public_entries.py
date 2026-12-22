import asyncio
import inspect
from collections.abc import Awaitable, Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Final, TypeAlias, cast  # noqa: TID251  # public entries return union results

import pytest

import litellm
from litellm.decisions import dispatch as decisions
from litellm.messages import dispatch as messages
from litellm.rust_bridge.bindings import NativeBinding
from litellm.rust_bridge.catalog import Route, RouteRule
from litellm.rust_bridge.chat_completions.entrypoints import NATIVE_ACOMPLETION, NATIVE_COMPLETION
from litellm.rust_bridge.configuration import Rollout
from litellm.rust_bridge.decisions.entrypoints import (
    NATIVE_ADECISIONS,
    NATIVE_ASYSTEMONE,
    NATIVE_DECISIONS,
    NATIVE_SYSTEMONE,
)
from litellm.rust_bridge.embeddings.entrypoints import NATIVE_AEMBEDDING, NATIVE_EMBEDDING
from litellm.rust_bridge.messages.entrypoints import NATIVE_AMESSAGES, NATIVE_MESSAGES
from litellm.rust_bridge.ocr.entrypoints import NATIVE_AOCR, NATIVE_OCR
from litellm.rust_bridge.public_call import NativeCall
from litellm.rust_bridge.responses.entrypoints import NATIVE_ARESPONSES, NATIVE_RESPONSES
from litellm.rust_bridge.runtime import NoPythonImplementationError
from litellm.systemone import dispatch as systemone
from litellm.types.decisions import DecisionsResponse
from litellm.types.utils import ModelResponse
from tests.test_litellm_rust.support.routing import routed

MESSAGES: Final = [{"role": "user", "content": "hi"}]

Served: TypeAlias = Callable[[object], bool]


@dataclass(frozen=True, slots=True)
class Entry:
    """``python`` is ``None`` for a route with no Python implementation, which only RUST_REQUIRED rules serve.

    ``executor_hop`` is whether the route's Python async entry left the loop through run_in_executor before it built the request.
    """

    route: Route
    sync: Callable[..., object]
    asynchronous: Callable[..., Awaitable[object]]
    flag: str
    sync_binding: NativeBinding[object]
    async_binding: NativeBinding[object]
    arguments: Mapping[str, object]
    positional: int
    python: Served | None
    executor_hop: bool
    name: str | None = None

    def args(self) -> tuple[object, ...]:
        return tuple(self.arguments.values())[: self.positional]

    def kwargs(self, **extra: object) -> Mapping[str, object]:  # kwargs-ok: forwards the async flag
        return {**dict(tuple(self.arguments.items())[self.positional :]), **extra}


def _binding(value: object) -> NativeBinding[object]:
    return cast("NativeBinding[object]", value)  # cast-ok: the table only overrides and resets bindings


def _chat(result: object) -> bool:
    return isinstance(result, ModelResponse) and result.choices[0].message.content == "python"  # pyright: ignore[reportAttributeAccessIssue]  # non-streaming choice


def _embedding(result: object) -> bool:
    return getattr(result, "data")[0]["embedding"] == [0.5]  # noqa: B009  # union result has no common attribute


def _responses(result: object) -> bool:
    return getattr(result, "output_text") == "python"  # noqa: B009  # union result has no common attribute


def _messages(result: object) -> bool:
    return isinstance(result, Mapping) and result["content"][0]["text"] == "python"


DECIDED_BY_PYTHON: Final = DecisionsResponse(answers={})


def _decided(result: object) -> bool:
    return result is DECIDED_BY_PYTHON


@pytest.fixture(autouse=True)
def python_decides_without_a_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    """Decisions has no ``mock_response``, so its Python side is replaced where dispatch calls it."""

    async def adecide(*_: object, **__: object) -> DecisionsResponse:  # kwargs-ok: takes any public call
        return DECIDED_BY_PYTHON

    for module, name in ((decisions, "DECISIONS"), (systemone, "SYSTEMONE")):
        monkeypatch.setattr(module, f"_PYTHON_{name}", lambda *_, **__: DECIDED_BY_PYTHON)
        monkeypatch.setattr(module, f"_PYTHON_A{name}", adecide)


ENTRIES: Final = (
    Entry(
        route=Route.CHAT_COMPLETIONS,
        sync=litellm.completion,
        asynchronous=litellm.acompletion,
        flag="acompletion",
        sync_binding=_binding(NATIVE_COMPLETION),
        async_binding=_binding(NATIVE_ACOMPLETION),
        arguments={"model": "openai/gpt-4o", "messages": MESSAGES, "mock_response": "python"},
        positional=2,
        python=_chat,
        executor_hop=True,
    ),
    Entry(
        route=Route.EMBEDDINGS,
        sync=litellm.embedding,
        asynchronous=litellm.aembedding,
        flag="aembedding",
        sync_binding=_binding(NATIVE_EMBEDDING),
        async_binding=_binding(NATIVE_AEMBEDDING),
        arguments={"model": "openai/text-embedding-3-small", "input": ["hi"], "mock_response": [0.5]},
        positional=2,
        python=_embedding,
        executor_hop=True,
    ),
    Entry(
        route=Route.RESPONSES,
        sync=litellm.responses,
        asynchronous=litellm.aresponses,
        flag="aresponses",
        sync_binding=_binding(NATIVE_RESPONSES),
        async_binding=_binding(NATIVE_ARESPONSES),
        arguments={"input": "hi", "model": "openai/gpt-4o", "mock_response": "python"},
        positional=2,
        python=_responses,
        executor_hop=True,
    ),
    Entry(
        route=Route.MESSAGES,
        sync=messages.anthropic_messages_handler,
        asynchronous=messages.anthropic_messages,
        flag="is_async",
        sync_binding=_binding(NATIVE_MESSAGES),
        async_binding=_binding(NATIVE_AMESSAGES),
        arguments={
            "max_tokens": 16,
            "messages": MESSAGES,
            "model": "anthropic/claude-sonnet-4-5",
            "mock_response": "python",
        },
        positional=0,
        python=_messages,
        executor_hop=True,
    ),
    Entry(
        route=Route.OCR,
        sync=litellm.ocr,
        asynchronous=litellm.aocr,
        flag="aocr",
        sync_binding=_binding(NATIVE_OCR),
        async_binding=_binding(NATIVE_AOCR),
        arguments={"model": "mistral/mistral-ocr-latest", "document": {"type": "file", "file": b"pdf"}},
        positional=2,
        python=None,
        executor_hop=False,
    ),
    Entry(
        route=Route.DECISIONS,
        sync=litellm.decisions,
        asynchronous=litellm.adecisions,
        flag="adecisions",
        sync_binding=_binding(NATIVE_DECISIONS),
        async_binding=_binding(NATIVE_ADECISIONS),
        arguments={
            "model": "openai/judge",
            "input": "hi",
            "questions": [{"type": "predicate", "instructions": "Is it?"}],
        },
        positional=1,
        python=_decided,
        executor_hop=True,
    ),
    Entry(
        route=Route.DECISIONS,
        sync=litellm.systemone,
        asynchronous=litellm.asystemone,
        flag="asystemone",
        sync_binding=_binding(NATIVE_SYSTEMONE),
        async_binding=_binding(NATIVE_ASYSTEMONE),
        arguments={
            "model": "typesafe/jev",
            "state": "hi",
            "questions": {"is_it": {"type": "noul", "instructions": "Is it?"}},
        },
        positional=1,
        python=_decided,
        executor_hop=True,
        name="systemone",
    ),
)


class Form(Enum):
    SYNC = auto()
    SYNC_FLAG_FALSE = auto()
    ASYNC = auto()
    SYNC_FLAG_TRUE = auto()
    ASYNC_FLAG_TRUE = auto()


async def call(entry: Entry, form: Form) -> object:
    match form:
        case Form.SYNC:
            return entry.sync(*entry.args(), **entry.kwargs())
        case Form.SYNC_FLAG_FALSE:
            return entry.sync(*entry.args(), **entry.kwargs(**{entry.flag: False}))
        case Form.ASYNC:
            return await entry.asynchronous(*entry.args(), **entry.kwargs())
        case Form.SYNC_FLAG_TRUE:
            return await cast(
                "Awaitable[object]", entry.sync(*entry.args(), **entry.kwargs(**{entry.flag: True}))
            )  # cast-ok: a sync entry with its flag set returns a coroutine
        case Form.ASYNC_FLAG_TRUE:
            return await entry.asynchronous(*entry.args(), **entry.kwargs(**{entry.flag: True}))


@dataclass(slots=True)
class Native:
    result: ModelResponse = field(default_factory=ModelResponse)
    calls: list[tuple[str, NativeCall]] = field(default_factory=list)  # mutable-ok: records native calls

    def install(self, entry: Entry) -> None:
        def sync(native_call: NativeCall) -> ModelResponse:
            self.calls.append(("sync", native_call))
            return self.result

        async def asynchronous(native_call: NativeCall) -> ModelResponse:
            self.calls.append(("async", native_call))
            return self.result

        entry.sync_binding.override(sync)
        entry.async_binding.override(asynchronous)


@pytest.fixture
def native(entry: Entry) -> Iterator[Native]:
    recorder: Final = Native()
    recorder.install(entry)
    yield recorder
    entry.sync_binding.reset()
    entry.async_binding.reset()


class Outcome(Enum):
    PYTHON = auto()
    NATIVE = auto()
    UNAVAILABLE = auto()
    NO_PYTHON = auto()


@dataclass(frozen=True, slots=True)
class Scenario:
    rollout: Rollout | None
    binding: bool
    outcome: Outcome


SCENARIOS: Final = {
    "no-rule": Scenario(None, binding=True, outcome=Outcome.PYTHON),
    "python-only": Scenario(Rollout.PYTHON_ONLY, binding=True, outcome=Outcome.PYTHON),
    "required": Scenario(Rollout.RUST_REQUIRED, binding=True, outcome=Outcome.NATIVE),
    "required-without-extension": Scenario(Rollout.RUST_REQUIRED, binding=False, outcome=Outcome.UNAVAILABLE),
}


def expected(entry: Entry, scenario: Scenario) -> Outcome:
    if entry.python is None and scenario.rollout is not Rollout.RUST_REQUIRED:
        return Outcome.NO_PYTHON
    return scenario.outcome


@contextmanager
def scenario_rules(entry: Entry, scenario: Scenario) -> Iterator[None]:
    if not scenario.binding:
        entry.sync_binding.override(None)
        entry.async_binding.override(None)
    with routed(*(() if scenario.rollout is None else (RouteRule(entry.route, scenario.rollout),))):
        yield


def entry_id(entry: Entry) -> str:
    return entry.name or entry.route.value


@pytest.mark.parametrize("form", tuple(Form), ids=lambda form: form.name.lower())
@pytest.mark.parametrize("scenario", tuple(SCENARIOS.values()), ids=tuple(SCENARIOS))
@pytest.mark.parametrize("entry", ENTRIES, ids=entry_id)
async def test_every_public_form_takes_the_path_the_rules_pick(
    entry: Entry, scenario: Scenario, form: Form, native: Native
) -> None:
    outcome: Final = expected(entry, scenario)
    with scenario_rules(entry, scenario):
        if outcome is Outcome.UNAVAILABLE:
            with pytest.raises(RuntimeError, match=f"Rust {entry.route.value} bridge is unavailable"):
                await call(entry, form)
            return
        if outcome is Outcome.NO_PYTHON:
            with pytest.raises(NoPythonImplementationError, match=f"{entry.route.value} has no Python implementation"):
                await call(entry, form)
            assert native.calls == []
            return
        result: Final = await call(entry, form)

    if outcome is Outcome.PYTHON:
        assert entry.python is not None
        assert entry.python(result)
        assert native.calls == []
        return
    assert result is native.result
    [(binding, native_call)] = native.calls
    assert binding == ("sync" if form in (Form.SYNC, Form.SYNC_FLAG_FALSE) else "async")
    assert {name: native_call.resolved[name] for name in entry.arguments} == entry.arguments
    assert entry.flag not in native_call.resolved


@pytest.mark.parametrize("entry", ENTRIES, ids=entry_id)
async def test_async_forms_hand_native_the_same_call(entry: Entry, native: Native) -> None:
    with scenario_rules(entry, SCENARIOS["required"]):
        for form in (Form.ASYNC, Form.SYNC_FLAG_TRUE, Form.ASYNC_FLAG_TRUE):
            _ = await call(entry, form)

    assert [binding for binding, _ in native.calls] == ["async", "async", "async"]
    resolved: Final = [dict(native_call.resolved) for _, native_call in native.calls]
    assert resolved[1:] == [resolved[0], resolved[0]]


@pytest.mark.parametrize("entry", ENTRIES, ids=entry_id)
async def test_sync_entry_with_flag_true_does_nothing_until_awaited(entry: Entry, native: Native) -> None:
    with scenario_rules(entry, SCENARIOS["required"]):
        pending: Final = entry.sync(*entry.args(), **entry.kwargs(**{entry.flag: True}))

        assert inspect.iscoroutine(pending)
        assert native.calls == []
        assert await pending is native.result
    assert len(native.calls) == 1


@pytest.mark.parametrize("entry", ENTRIES, ids=entry_id)
async def test_sync_entry_with_flag_true_raises_setup_errors_at_await(entry: Entry, native: Native) -> None:
    with scenario_rules(entry, SCENARIOS["required-without-extension"]):
        pending: Final = entry.sync(*entry.args(), **entry.kwargs(**{entry.flag: True}))

        assert inspect.iscoroutine(pending)
        with pytest.raises(RuntimeError, match="is unavailable"):
            await pending


@pytest.mark.parametrize("entry", ENTRIES, ids=entry_id)
async def test_async_entry_runs_native_through_the_client_wrapper_steps(entry: Entry) -> None:
    scheduled: Final[list[str]] = []

    async def failing(native_call: NativeCall) -> ModelResponse:
        scheduled.append("native")
        raise litellm.Timeout(message="timed out", model="model", llm_provider="openai")

    async def started_before() -> None:
        scheduled.append("task")

    entry.async_binding.override(failing)
    task: Final = asyncio.create_task(started_before())
    try:
        with scenario_rules(entry, SCENARIOS["required"]), pytest.raises(litellm.Timeout) as raised:
            await entry.asynchronous(*entry.args(), **entry.kwargs(timeout=30.0, num_retries=0))
    finally:
        entry.async_binding.reset()
        await task

    assert (getattr(raised.value, "timeout", None), getattr(raised.value, "num_retries", None)) == (30.0, 0)
    assert scheduled == (["task", "native"] if entry.executor_hop else ["native", "task"])
