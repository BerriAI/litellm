import asyncio
from collections.abc import Awaitable, Callable, Mapping, Sequence
from typing import Final

import pytest
from fastapi import HTTPException
from litellm_enterprise.enterprise_callbacks.llama_guard import _MAX_GUARD_CHARS, _ENTERPRISE_LlamaGuard

import litellm
from litellm.llms.custom_llm import CustomLLM
from litellm.proxy._types import UserAPIKeyAuth
from litellm.types.utils import Choices, Message, ModelResponse

_UNSAFE_MARKER: Final = "UNSAFE"
_PROVIDER: Final = "fake-llamaguard"
_VIOLATION_DETAIL: Final = {"error": "Violated content safety policy"}
_GUARD_CONTEXT_TOKENS: Final = 4096
_PROMPT_TEMPLATE_TOKENS: Final = 1000  # the fake counts one token per UTF-8 byte, the worst case
_BENIGN_LAST_TURN: Final = {"role": "user", "content": "Thanks, that is all."}


class _FakeGuard(CustomLLM):
    """Stands in for the guard model: flags any text holding the marker and records what it was sent."""

    def __init__(self) -> None:
        super().__init__()
        self.calls: list[Sequence[Mapping[str, object]]] = []
        self.in_flight = 0
        self.peak_in_flight = 0
        self.before_reply: Callable[[Sequence[Mapping[str, object]]], Awaitable[None]] = _yield_once
        self.rejects: Callable[[Sequence[Mapping[str, object]]], bool] = _accepts_everything

    async def acompletion(self, *args: object, **kwargs: object) -> ModelResponse:
        messages: Final = kwargs["messages"]
        assert isinstance(messages, list)
        self.calls.append(messages)
        if self.rejects(messages):
            raise litellm.BadRequestError(message="guard rejected the input", model="guard", llm_provider=_PROVIDER)
        self.in_flight += 1
        self.peak_in_flight = max(self.peak_in_flight, self.in_flight)
        try:
            await self.before_reply(messages)
        finally:
            self.in_flight -= 1
        flagged: Final = any(_UNSAFE_MARKER in str(message.get("content")) for message in messages)
        return ModelResponse(
            choices=[Choices(message=Message(role="assistant", content="unsafe\nS1" if flagged else "safe"))]
        )


async def _yield_once(_messages: Sequence[Mapping[str, object]]) -> None:
    await asyncio.sleep(0)


def _accepts_everything(_messages: Sequence[Mapping[str, object]]) -> bool:
    return False


@pytest.fixture
def guard_model(monkeypatch: pytest.MonkeyPatch) -> _FakeGuard:
    fake: Final = _FakeGuard()
    monkeypatch.setattr(litellm, "provider_list", list(litellm.provider_list))
    monkeypatch.setattr(litellm, "_custom_providers", list(litellm._custom_providers))
    monkeypatch.setattr(litellm, "custom_provider_map", [{"provider": _PROVIDER, "custom_handler": fake}])
    return fake


async def _moderate(data: dict[str, object]) -> dict[str, object]:
    hook: Final = _ENTERPRISE_LlamaGuard(model_name=f"{_PROVIDER}/guard")
    return await hook.async_moderation_hook(
        data=data, user_api_key_dict=UserAPIKeyAuth(api_key="test-api-key"), call_type="acompletion"
    )


_TOOL_CALL_TURN: Final = {
    "role": "assistant",
    "content": None,
    "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "lookup", "arguments": "{}"}}],
}
_LONG: Final = "a" * (2 * _MAX_GUARD_CHARS) + "b" * _MAX_GUARD_CHARS


def _user(content: object) -> dict[str, object]:
    return {"role": "user", "content": content}


@pytest.mark.parametrize("every_message", [None, True, False])
@pytest.mark.parametrize(
    ("messages", "earlier_guard_inputs"),
    [
        *[
            pytest.param(
                [{"role": role, "content": f"{_UNSAFE_MARKER} text"}, _BENIGN_LAST_TURN],
                [_user(f"{_UNSAFE_MARKER} text")],
                id=f"unsafe-earlier-{role}",
            )
            for role in ("user", "assistant", "system")
        ],
        pytest.param(
            [
                {"role": "system", "content": "Be brief."},
                _user("Hello"),
                {"role": "assistant", "content": "Hi"},
                _BENIGN_LAST_TURN,
            ],
            [_user("Be brief."), _user("Hello"), _user("Hi")],
            id="every-earlier-message-as-a-user-turn",
        ),
        pytest.param([_user(f"{_UNSAFE_MARKER} text")], [], id="unsafe-single-message"),
        pytest.param([_user("What is the capital of France?")], [], id="single-message"),
        pytest.param(
            [_user("Look it up"), _TOOL_CALL_TURN, _BENIGN_LAST_TURN], [_user("Look it up")], id="tool-call-turn"
        ),
        pytest.param([_user("Look it up"), _TOOL_CALL_TURN], [_user("Look it up")], id="tool-call-turn-last"),
        pytest.param(
            [{"role": "system", "content": _LONG}, _user("hi")],
            [_user("a" * _MAX_GUARD_CHARS), _user("a" * _MAX_GUARD_CHARS), _user("b" * _MAX_GUARD_CHARS)],
            id="long-earlier-message-in-windows",
        ),
        pytest.param(
            [{"role": "system", "content": "a" * (2 * _MAX_GUARD_CHARS) + _UNSAFE_MARKER}, _user("hi")],
            [_user("a" * _MAX_GUARD_CHARS), _user("a" * _MAX_GUARD_CHARS), _user(_UNSAFE_MARKER)],
            id="unsafe-in-the-third-window",
        ),
        pytest.param(
            [
                _user(
                    [
                        {"type": "text", "text": "look"},
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                    ]
                ),
                _BENIGN_LAST_TURN,
            ],
            [_user("look")],
            id="multimodal-earlier-message-sends-only-its-text",
        ),
    ],
)
@pytest.mark.asyncio
async def test_guard_inputs_and_verdict(
    guard_model: _FakeGuard,
    monkeypatch: pytest.MonkeyPatch,
    messages: list[dict[str, object]],
    earlier_guard_inputs: list[dict[str, object]],
    every_message: bool | None,
) -> None:
    if every_message is not None:
        monkeypatch.setattr(litellm, "llamaguard_check_every_message", every_message)
    expected: Final = [*(earlier_guard_inputs if every_message is not False else []), messages[-1]]
    data: Final = {"messages": messages}

    if any(_UNSAFE_MARKER in str(m["content"]) for m in expected):
        with pytest.raises(HTTPException) as refused:
            await _moderate(data)
        assert refused.value.status_code == 400
        assert refused.value.detail == _VIOLATION_DETAIL
    else:
        assert await _moderate(data) is data
        sent: Final = [[{k: v for k, v in m.items() if v is not None} for m in call] for call in guard_model.calls]
        wanted: Final = [[{k: v for k, v in m.items() if v is not None}] for m in expected]
        assert sorted(sent, key=repr) == sorted(wanted, key=repr)


@pytest.mark.asyncio
async def test_a_request_without_messages_is_returned_unchanged_with_no_guard_call(
    guard_model: _FakeGuard,
) -> None:
    data: Final = {"input": f"{_UNSAFE_MARKER} text", "model": "gpt-5.6"}

    returned: Final = await _moderate(data)

    assert returned is data
    assert guard_model.calls == []


@pytest.mark.asyncio
async def test_an_earlier_dense_script_message_is_windowed_to_fit_the_guard_context(guard_model: _FakeGuard) -> None:
    guard_model.rejects = lambda messages: any(
        len(str(m["content"]).encode()) > _GUARD_CONTEXT_TOKENS - _PROMPT_TEMPLATE_TOKENS for m in messages
    )
    chinese_turn: Final = {"role": "user", "content": "\u4f60\u597d\u4e16\u754c" * 2000}
    data: Final = {"messages": [chinese_turn, _BENIGN_LAST_TURN]}

    assert await _moderate(data) is data


async def _let_ready_tasks_run() -> None:
    for _ in range(100):
        await asyncio.sleep(0)


@pytest.mark.asyncio
async def test_guard_calls_run_together_but_never_more_than_four_at_once_and_pending_work_is_not_a_task_each(
    guard_model: _FakeGuard,
) -> None:
    four_in_flight: Final = asyncio.Event()
    release: Final = asyncio.Event()

    async def hold_in_flight(_messages: Sequence[Mapping[str, object]]) -> None:
        if guard_model.in_flight == 4:
            four_in_flight.set()
        await release.wait()

    guard_model.before_reply = hold_in_flight
    data: Final = {"messages": [{"role": "user", "content": f"turn {i}"} for i in range(40)]}
    tasks_before: Final = len(asyncio.all_tasks())

    moderation: Final = asyncio.create_task(_moderate(data))
    await asyncio.wait_for(four_in_flight.wait(), 1)
    await _let_ready_tasks_run()
    calls_while_held: Final = len(guard_model.calls)
    in_flight_while_held: Final = guard_model.in_flight
    tasks_while_held: Final = len(asyncio.all_tasks()) - tasks_before
    release.set()
    await moderation

    assert (calls_while_held, in_flight_while_held) == (4, 4)
    assert tasks_while_held <= 5
    assert len(guard_model.calls) == 40
    assert guard_model.peak_in_flight == 4


@pytest.mark.asyncio
async def test_an_unsafe_message_cancels_the_pending_guard_calls(guard_model: _FakeGuard) -> None:
    release: Final = asyncio.Event()
    three_are_held: Final = asyncio.Event()
    held: Final[list[str]] = []
    cancelled: Final[list[str]] = []

    async def hold_the_safe_calls(messages: Sequence[Mapping[str, object]]) -> None:
        if _UNSAFE_MARKER in str(messages[0]["content"]):
            await asyncio.wait_for(three_are_held.wait(), 1)
            return
        held.append(str(messages[0]["content"]))
        if len(held) == 3:
            three_are_held.set()
        try:
            await release.wait()
        except asyncio.CancelledError:
            cancelled.append(str(messages[0]["content"]))
            raise

    guard_model.before_reply = hold_the_safe_calls
    contents: Final = [f"{_UNSAFE_MARKER} text"] + [f"turn {i}" for i in range(1, 8)]
    data: Final = {"messages": [{"role": "user", "content": content} for content in contents]}

    with pytest.raises(HTTPException) as refused:
        await asyncio.wait_for(_moderate(data), 5)

    assert refused.value.status_code == 400
    assert sorted(cancelled) == ["turn 1", "turn 2", "turn 3"]


@pytest.mark.asyncio
async def test_earlier_anthropic_tool_result_content_is_moderated(guard_model: _FakeGuard) -> None:
    with pytest.raises(HTTPException) as exc:
        await _moderate(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "tool_result", "tool_use_id": "t1", "content": f"result {_UNSAFE_MARKER}"},
                        ],
                    },
                    _user("benign follow-up"),
                ]
            }
        )
    assert exc.value.status_code == 400


@pytest.mark.asyncio
async def test_earlier_anthropic_tool_result_nested_blocks_are_moderated(guard_model: _FakeGuard) -> None:
    with pytest.raises(HTTPException) as exc:
        await _moderate(
            {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": "t2",
                                "content": [{"type": "text", "text": f"nested {_UNSAFE_MARKER}"}],
                            },
                        ],
                    },
                    _user("benign follow-up"),
                ]
            }
        )
    assert exc.value.status_code == 400


@pytest.mark.asyncio
async def test_earlier_bare_string_content_parts_are_moderated(guard_model: _FakeGuard) -> None:
    with pytest.raises(HTTPException) as exc:
        await _moderate(
            {
                "messages": [
                    {"role": "user", "content": ["hello", f"part {_UNSAFE_MARKER}"]},
                    _BENIGN_LAST_TURN,
                ]
            }
        )
    assert exc.value.status_code == 400


@pytest.mark.asyncio
async def test_cancelling_the_hook_drains_in_flight_guard_workers(guard_model: _FakeGuard) -> None:
    started: Final = asyncio.Event()
    finished: Final[list[str]] = []

    async def slow_cleanup(messages: Sequence[Mapping[str, object]]) -> None:
        started.set()
        try:
            await asyncio.Future()
        except asyncio.CancelledError:
            await asyncio.sleep(0)
            finished.append(str(messages[0]["content"]))
            raise

    guard_model.before_reply = slow_cleanup
    task: Final = asyncio.create_task(_moderate({"messages": [_user("turn 0"), _BENIGN_LAST_TURN]}))
    await asyncio.wait_for(started.wait(), 1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert len(finished) >= 1


@pytest.mark.asyncio
async def test_request_exceeding_max_moderation_windows_is_rejected_without_guard_calls(
    guard_model: _FakeGuard,
) -> None:
    from litellm_enterprise.enterprise_callbacks.llama_guard import _MAX_MODERATION_WINDOWS_PER_REQUEST

    data: Final = {
        "messages": [{"role": "user", "content": f"turn {i}"} for i in range(_MAX_MODERATION_WINDOWS_PER_REQUEST + 1)]
    }

    with pytest.raises(HTTPException) as refused:
        await _moderate(data)

    assert refused.value.status_code == 400
    assert guard_model.calls == []
