import asyncio
import datetime
import json
import threading
import time
from collections.abc import Awaitable, Callable, Generator, Mapping
from typing import Final, Literal
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
import respx

import litellm
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.llms.anthropic.messages.native import handler as python_messages
from litellm.router import Router


class _RecordingLogger(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.success_kwargs: list[dict[str, object]] = []
        self.failure_kwargs: list[dict[str, object]] = []
        self._logged: Final = threading.Condition()

    def _record(self, outcome: Literal["success", "failure"], kwargs: dict[str, object]) -> None:
        with self._logged:
            match outcome:
                case "success":
                    self.success_kwargs.append(kwargs)
                case "failure":
                    self.failure_kwargs.append(kwargs)
            self._logged.notify_all()

    async def async_log_success_event(
        self,
        kwargs: dict[str, object],
        response_obj: object,
        start_time: datetime.datetime,
        end_time: datetime.datetime,
    ) -> None:
        self._record("success", kwargs)

    async def async_log_failure_event(
        self,
        kwargs: dict[str, object],
        response_obj: object,
        start_time: datetime.datetime,
        end_time: datetime.datetime,
    ) -> None:
        self._record("failure", kwargs)

    def wait_until(self, logged_enough: Callable[[], bool], timeout: float = 30.0) -> None:
        with self._logged:
            self._logged.wait_for(logged_enough, timeout=timeout)

    def judge_flags(self) -> dict[str, object]:
        return {
            call["litellm_params"]["metadata"]["judge_of"]: call["standard_logging_object"]["metadata"].get(
                "is_silent_experiment"
            )
            for call in self.success_kwargs
            if "judge_of" in call["litellm_params"]["metadata"]
        }

    def shadow_successes(self) -> list[dict[str, object]]:
        return [
            call
            for call in self.success_kwargs
            if call.get("litellm_params", {}).get("metadata", {}).get("is_silent_experiment") is True
        ]


class _SyncAndAsyncRecordingLogger(_RecordingLogger):
    def log_success_event(
        self,
        kwargs: dict[str, object],
        response_obj: object,
        start_time: datetime.datetime,
        end_time: datetime.datetime,
    ) -> None:
        self._record("success", kwargs)


async def _settle_shared_logging_worker() -> None:
    try:
        await GLOBAL_LOGGING_WORKER.flush()
    finally:
        await GLOBAL_LOGGING_WORKER.stop()


class _JudgingLogger(_RecordingLogger):
    async def _judge(self, kwargs: Mapping[str, object]) -> None:
        metadata: Final = kwargs["litellm_params"]["metadata"]
        if "judge_of" in metadata:
            return
        await litellm.acompletion(
            model="openai/gpt-5.4-nano",
            api_key="fake-key",
            messages=[{"role": "user", "content": "score it"}],
            mock_response="ok",
            metadata={"judge_of": metadata["model_group"]},
        )

    async def async_log_success_event(
        self,
        kwargs: dict[str, object],
        response_obj: object,
        start_time: datetime.datetime,
        end_time: datetime.datetime,
    ) -> None:
        await super().async_log_success_event(kwargs, response_obj, start_time, end_time)
        await self._judge(kwargs)

    async def async_log_failure_event(
        self,
        kwargs: dict[str, object],
        response_obj: object,
        start_time: datetime.datetime,
        end_time: datetime.datetime,
    ) -> None:
        await self._judge(kwargs)


def _installed(logger: _RecordingLogger) -> Generator[_RecordingLogger]:
    settle_loop: Final = asyncio.new_event_loop()
    try:
        settle_loop.run_until_complete(_settle_shared_logging_worker())
    finally:
        settle_loop.close()
    original_callbacks: Final = litellm.callbacks
    litellm.callbacks = [logger]
    try:
        yield logger
    finally:
        litellm.callbacks = original_callbacks


@pytest.fixture
def recording_logger():
    yield from _installed(_RecordingLogger())


@pytest.fixture
def sync_and_async_recording_logger():
    yield from _installed(_SyncAndAsyncRecordingLogger())


@pytest.fixture
def judging_logger():
    yield from _installed(_JudgingLogger())


async def _wait_for_shadow_successes(logger: _RecordingLogger, expected: int, timeout: float = 30.0) -> None:
    await asyncio.to_thread(logger.wait_until, lambda: len(logger.shadow_successes()) >= expected, timeout)


async def _wait_for_all_successes(logger: _RecordingLogger, expected: int) -> None:
    await asyncio.to_thread(logger.wait_until, lambda: len(logger.success_kwargs) >= expected)


async def _wait_for_judges(logger: _RecordingLogger, judged: set[str]) -> None:
    await asyncio.to_thread(logger.wait_until, lambda: judged <= logger.judge_flags().keys())


def _silent_flag_by_group(logger: _RecordingLogger) -> dict[str, object]:
    return {
        call["standard_logging_object"]["model_group"]: call["standard_logging_object"]["metadata"].get(
            "is_silent_experiment"
        )
        for call in logger.success_kwargs
    }


def _wait_for_shadow_successes_sync(logger: _RecordingLogger, expected: int) -> None:
    logger.wait_until(lambda: len(logger.shadow_successes()) >= expected)


def _streaming_model_list(silent_model: object) -> list[dict[str, object]]:
    return [
        {
            "model_name": "primary-model",
            "litellm_params": {"model": "openai/gpt-5.4-mini", "api_key": "fake-key", "silent_model": silent_model},
        },
        {
            "model_name": "shadow-a",
            "litellm_params": {"model": "openai/gpt-5.4-nano", "api_key": "fake-key", "silent_model": "shadow-b"},
        },
        {
            "model_name": "shadow-b",
            "litellm_params": {"model": "anthropic/claude-haiku-4-5", "api_key": "fake-key"},
        },
    ]


@pytest.mark.asyncio
async def test_streaming_shadow_is_streamed_and_drained_async(recording_logger):
    router = Router(model_list=_streaming_model_list("shadow-a"))
    response = await router.acompletion(
        model="primary-model",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        stream_options={"include_usage": True},
        mock_response="pong",
        metadata={"foo": "bar"},
    )
    chunks = [chunk async for chunk in response]
    assert chunks
    await _wait_for_shadow_successes(recording_logger, expected=1)

    shadow_successes = recording_logger.shadow_successes()
    assert len(shadow_successes) == 1
    shadow = shadow_successes[0]
    assert shadow["stream"] is True
    assert shadow["stream_options"] == {"include_usage": True}
    assert shadow["litellm_params"]["metadata"]["model_group"] == "shadow-a"
    assert shadow["async_complete_streaming_response"] is not None


def test_streaming_shadow_is_streamed_and_drained_sync(recording_logger):
    router = Router(model_list=_streaming_model_list("shadow-a"))
    response = router.completion(
        model="primary-model",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        mock_response="pong",
        metadata={"foo": "bar"},
    )
    chunks = list(response)
    assert chunks
    _wait_for_shadow_successes_sync(recording_logger, expected=1)

    shadow_successes = recording_logger.shadow_successes()
    assert len(shadow_successes) == 1
    assert shadow_successes[0]["stream"] is True
    assert shadow_successes[0]["litellm_params"]["metadata"]["model_group"] == "shadow-a"
    assert shadow_successes[0]["async_complete_streaming_response"] is not None


@pytest.mark.asyncio
async def test_multiple_shadow_targets_fan_out_async(recording_logger):
    router = Router(model_list=_streaming_model_list(["shadow-a", "shadow-b"]))
    metadata = {"foo": "bar"}
    response = await router.acompletion(
        model="primary-model",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        mock_response="pong",
        metadata=metadata,
    )
    assert [chunk async for chunk in response]
    await _wait_for_shadow_successes(recording_logger, expected=2)
    await _wait_for_all_successes(recording_logger, expected=3)

    shadow_successes = recording_logger.shadow_successes()
    model_groups = sorted(call["litellm_params"]["metadata"]["model_group"] for call in shadow_successes)
    assert model_groups == ["shadow-a", "shadow-b"]
    shadow_metadatas = [call["litellm_params"]["metadata"] for call in shadow_successes]
    assert shadow_metadatas[0] is not shadow_metadatas[1]
    assert all(call["stream"] is True for call in shadow_successes)
    assert "is_silent_experiment" not in metadata
    assert metadata.get("model_group") != "shadow-a"
    primary_successes = [call for call in recording_logger.success_kwargs if call not in shadow_successes]
    assert len(primary_successes) == 1
    assert primary_successes[0]["litellm_params"]["metadata"]["model_group"] == "primary-model"


@pytest.mark.asyncio
async def test_standard_logging_payload_marks_only_the_mirrored_calls_as_silent_experiments(
    recording_logger: _RecordingLogger,
) -> None:
    router: Final = Router(model_list=_streaming_model_list(["shadow-a", "shadow-b"]))
    response: Final = await router.acompletion(
        model="primary-model",
        messages=[{"role": "user", "content": "hi"}],
        mock_response="pong",
    )
    assert response.choices[0].message.content == "pong"
    await _wait_for_all_successes(recording_logger, expected=3)

    payloads: Final = [call["standard_logging_object"] for call in recording_logger.success_kwargs]
    assert sorted(payload["model_group"] for payload in payloads) == ["primary-model", "shadow-a", "shadow-b"]
    metadata_by_group: Final = {payload["model_group"]: payload["metadata"] for payload in payloads}
    assert metadata_by_group["shadow-a"]["is_silent_experiment"] is True
    assert metadata_by_group["shadow-b"]["is_silent_experiment"] is True
    assert "is_silent_experiment" not in metadata_by_group["primary-model"]


def test_standard_logging_payload_marks_only_the_mirrored_calls_on_the_sync_path(
    sync_and_async_recording_logger: _SyncAndAsyncRecordingLogger,
) -> None:
    router: Final = Router(model_list=_streaming_model_list(["shadow-a", "shadow-b"]))
    response: Final = router.completion(
        model="primary-model",
        messages=[{"role": "user", "content": "hi"}],
        mock_response="pong",
    )
    assert response.choices[0].message.content == "pong"
    sync_and_async_recording_logger.wait_until(
        lambda: (
            _silent_flag_by_group(sync_and_async_recording_logger).keys() >= {"primary-model", "shadow-a", "shadow-b"}
        )
    )

    assert _silent_flag_by_group(sync_and_async_recording_logger) == {
        "primary-model": None,
        "shadow-a": True,
        "shadow-b": True,
    }


@pytest.mark.asyncio
async def test_a_failed_mirrored_call_reaches_failure_callbacks_marked_as_mirrored(
    recording_logger: _RecordingLogger,
) -> None:
    router: Final = Router(
        model_list=[
            {
                "model_name": "primary-model",
                "litellm_params": {
                    "model": "openai/gpt-5.4-mini",
                    "api_key": "fake-key",
                    "silent_model": "shadow-a",
                    "mock_response": "pong",
                },
            },
            {
                "model_name": "shadow-a",
                "litellm_params": {
                    "model": "openai/gpt-5.4-nano",
                    "api_key": "fake-key",
                    "mock_response": "litellm.InternalServerError",
                },
            },
        ]
    )
    await router.acompletion(model="primary-model", messages=[{"role": "user", "content": "hi"}])
    await asyncio.to_thread(recording_logger.wait_until, lambda: len(recording_logger.failure_kwargs) >= 1)

    assert {
        (
            call["standard_logging_object"]["model_group"],
            call["standard_logging_object"]["metadata"].get("is_silent_experiment"),
        )
        for call in recording_logger.failure_kwargs
    } == {("shadow-a", True)}


_SPEND_ROW_TIME: Final = datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc)


def _spend_row_is_silent_experiment(call: Mapping[str, object]) -> object:
    from litellm.proxy.spend_tracking.spend_tracking_utils import get_logging_payload

    row: Final = get_logging_payload(
        kwargs=dict(call),
        response_obj=litellm.ModelResponse(id="chatcmpl-test", choices=[]),
        start_time=_SPEND_ROW_TIME,
        end_time=_SPEND_ROW_TIME,
    )
    return json.loads(row["metadata"]).get("is_silent_experiment")


def _through_the_spend_collector(call: Mapping[str, object]) -> Mapping[str, object]:
    from litellm.proxy.spend_tracking.spend_event import (
        SpendEvent,
        build_spend_event,
        decode_spend_event,
        spend_event_callback_args,
    )

    line: Final = build_spend_event(
        call,
        litellm.ModelResponse(id="chatcmpl-test", choices=[]),
        _SPEND_ROW_TIME,
        _SPEND_ROW_TIME,
        store_bodies=False,
    )
    assert isinstance(line, bytes)
    event: Final = decode_spend_event(line)
    assert isinstance(event, SpendEvent)
    return spend_event_callback_args(event).kwargs


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "spend_kwargs",
    [pytest.param(lambda call: call, id="in_process"), pytest.param(_through_the_spend_collector, id="collector")],
)
async def test_spend_rows_mark_only_the_mirrored_calls_when_the_caller_sends_litellm_metadata(
    recording_logger: _RecordingLogger,
    spend_kwargs: Callable[[Mapping[str, object]], Mapping[str, object]],
) -> None:
    router: Final = Router(model_list=_streaming_model_list(["shadow-a", "shadow-b"]))
    await router.acompletion(
        model="primary-model",
        messages=[{"role": "user", "content": "hi"}],
        mock_response="pong",
        litellm_metadata={"user_api_key": "test-key"},
    )
    await _wait_for_all_successes(recording_logger, expected=3)

    silent_by_group: Final = {
        call["standard_logging_object"]["model_group"]: _spend_row_is_silent_experiment(spend_kwargs(call))
        for call in recording_logger.success_kwargs
    }
    assert silent_by_group == {"primary-model": None, "shadow-a": True, "shadow-b": True}


@pytest.mark.asyncio
async def test_router_counts_a_mirrored_call_once_against_its_target_rate_limits(
    recording_logger: _RecordingLogger,
) -> None:
    router: Final = Router(
        model_list=[
            {
                "model_name": "primary-model",
                "litellm_params": {"model": "openai/gpt-5.4-mini", "api_key": "fake-key", "silent_model": "shadow-b"},
            },
            {
                "model_name": "shadow-b",
                "litellm_params": {"model": "openai/gpt-5.4-nano", "api_key": "fake-key", "rpm": 100, "tpm": 100000},
            },
        ]
    )
    await router.acompletion(model="primary-model", messages=[{"role": "user", "content": "hi"}], mock_response="pong")
    await _wait_for_shadow_successes(recording_logger, expected=1)
    await GLOBAL_LOGGING_WORKER.flush()

    shadow_tokens: Final = recording_logger.shadow_successes()[0]["standard_logging_object"]["total_tokens"]
    assert await router.get_model_group_usage("shadow-b") == (shadow_tokens, 1)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("bucket", "planted"),
    [
        ("metadata", {"is_silent_experiment": True}),
        ("litellm_metadata", {"is_silent_experiment": True}),
    ],
)
async def test_a_caller_sent_silent_experiment_flag_does_not_mark_a_real_call_as_mirrored(
    recording_logger: _RecordingLogger, bucket: str, planted: dict[str, object]
) -> None:
    router: Final = Router(model_list=_streaming_model_list(["shadow-a", "shadow-b"]))
    await router.acompletion(
        model="shadow-b",
        messages=[{"role": "user", "content": "hi"}],
        mock_response="pong",
        **{bucket: planted},
    )
    await _wait_for_all_successes(recording_logger, expected=1)

    call: Final = recording_logger.success_kwargs[0]
    assert "is_silent_experiment" not in call["standard_logging_object"]["metadata"]
    assert _spend_row_is_silent_experiment(call) is None


def test_multiple_shadow_targets_fan_out_sync(recording_logger):
    router = Router(model_list=_streaming_model_list(["shadow-a", "shadow-b"]))
    response = router.completion(
        model="primary-model",
        messages=[{"role": "user", "content": "hi"}],
        mock_response="pong",
        metadata={"foo": "bar"},
    )
    assert response.choices[0].message.content == "pong"
    _wait_for_shadow_successes_sync(recording_logger, expected=2)

    shadow_successes = recording_logger.shadow_successes()
    model_groups = sorted(call["litellm_params"]["metadata"]["model_group"] for call in shadow_successes)
    assert model_groups == ["shadow-a", "shadow-b"]
    assert all(call["stream"] is False for call in shadow_successes)


def _tagged_primary_model_list() -> list[dict[str, object]]:
    return [
        {
            "model_name": "primary-model",
            "litellm_params": {
                "model": "openai/gpt-5.4-mini",
                "api_key": "fake-key",
                "silent_model": "shadow-b",
                "tags": ["primary-only"],
            },
        },
        {
            "model_name": "shadow-b",
            "litellm_params": {"model": "anthropic/claude-haiku-4-5", "api_key": "fake-key"},
        },
    ]


@pytest.mark.asyncio
async def test_async_shadow_does_not_inherit_primary_deployment_tags(recording_logger):
    router = Router(model_list=_tagged_primary_model_list())
    response = await router.acompletion(
        model="primary-model",
        messages=[{"role": "user", "content": "hi"}],
        mock_response="pong",
        metadata={"foo": "bar"},
    )
    assert response.choices[0].message.content == "pong"
    await _wait_for_shadow_successes(recording_logger, expected=1)

    shadow_successes = recording_logger.shadow_successes()
    assert len(shadow_successes) == 1
    assert "primary-only" not in shadow_successes[0]["litellm_params"]["metadata"].get("tags", [])


@pytest.mark.asyncio
async def test_shadow_of_a_shadow_is_not_launched(recording_logger):
    router = Router(model_list=_streaming_model_list(["shadow-a"]))
    response = await router.acompletion(
        model="primary-model",
        messages=[{"role": "user", "content": "hi"}],
        mock_response="pong",
    )
    assert response.choices[0].message.content == "pong"
    await _wait_for_shadow_successes(recording_logger, expected=2, timeout=1.0)

    model_groups = [call["litellm_params"]["metadata"]["model_group"] for call in recording_logger.shadow_successes()]
    assert model_groups == ["shadow-a"]


@pytest.mark.asyncio
async def test_router_silent_experiment_acompletion():
    """
    Test that silent_model triggers a background acompletion call
    and that the silent_model parameter is stripped from both calls.
    """
    model_list = [
        {
            "model_name": "primary-model",
            "litellm_params": {
                "model": "openai/gpt-3.5-turbo",
                "api_key": "fake-key",
                "silent_model": "silent-model",
            },
        },
        {
            "model_name": "silent-model",
            "litellm_params": {
                "model": "openai/gpt-4",
                "api_key": "fake-key",
            },
        },
    ]

    router = Router(model_list=model_list)

    # Use AsyncMock for async function mocking
    mock_response = litellm.ModelResponse(choices=[{"message": {"content": "hello"}}])
    mock_acompletion = AsyncMock(return_value=mock_response)

    # Patch at the litellm.router module level where it's imported and used
    with patch.object(litellm, "acompletion", mock_acompletion):
        response = await router.acompletion(
            model="primary-model",
            messages=[{"role": "user", "content": "hi"}],
        )

        assert response.choices[0].message.content == "hello"

        # Give the background task a moment to trigger (it's an asyncio task)
        await asyncio.sleep(0.1)

        # Should have 2 calls: one for primary, one for silent
        assert mock_acompletion.call_count == 2

        # Check call arguments
        call_args_list = mock_acompletion.call_args_list

        # Verify no silent_model in any call to litellm.acompletion
        for call in call_args_list:
            args, kwargs = call
            assert "silent_model" not in kwargs
            if "metadata" in kwargs:
                # One call should have is_silent_experiment=True
                pass

        # Find the silent call
        silent_call = next(
            (c for c in call_args_list if c[1].get("metadata", {}).get("is_silent_experiment") is True),
            None,
        )
        assert silent_call is not None
        assert silent_call[1]["model"] == "openai/gpt-4"

        # Find the primary call
        primary_call = next(
            (c for c in call_args_list if not c[1].get("metadata", {}).get("is_silent_experiment")),
            None,
        )
        assert primary_call is not None
        assert primary_call[1]["model"] == "openai/gpt-3.5-turbo"


def test_router_silent_experiment_completion():
    """
    Test that silent_model triggers a background completion call (sync)
    and that the silent_model parameter is stripped.
    """
    model_list = [
        {
            "model_name": "primary-model",
            "litellm_params": {
                "model": "openai/gpt-3.5-turbo",
                "api_key": "fake-key",
                "silent_model": "silent-model",
            },
        },
        {
            "model_name": "silent-model",
            "litellm_params": {
                "model": "openai/gpt-4",
                "api_key": "fake-key",
            },
        },
    ]

    router = Router(model_list=model_list)

    # Mock litellm.acompletion
    mock_response = litellm.ModelResponse(choices=[{"message": {"content": "hello"}}])

    # We need an async mock for acompletion
    async def mock_acompletion(*args, **kwargs):
        return mock_response

    mock_acompletion_mock = AsyncMock(side_effect=mock_acompletion)
    mock_completion_mock = MagicMock(return_value=mock_response)

    # Patch at the litellm module level
    with (
        patch.object(litellm, "acompletion", mock_acompletion_mock),
        patch.object(litellm, "completion", mock_completion_mock),
    ):
        response = router.completion(
            model="primary-model",
            messages=[{"role": "user", "content": "hi"}],
        )

        assert response.choices[0].message.content == "hello"

        # The sync background call uses a thread pool. We might need to wait.
        time.sleep(2.0)

        # Should have 1 acompletion call (the silent background call)
        assert mock_acompletion_mock.call_count == 1

        call_args_list = mock_acompletion_mock.call_args_list

        # Verify no silent_model in any call
        for call in call_args_list:
            args, kwargs = call
            assert "silent_model" not in kwargs

        # Find the silent call
        silent_call = next(
            (c for c in call_args_list if c[1].get("metadata", {}).get("is_silent_experiment") is True),
            None,
        )
        assert silent_call is not None
        assert silent_call[1]["model"] == "openai/gpt-4"
        # Verify model_group is set to the silent model name for correct metric attribution
        assert silent_call[1]["metadata"]["model_group"] == "silent-model"


_EMBEDDING_API_BASE: Final = "https://embeddings.example.test/v1"


def _strict_embedding_route(respx_mock: respx.MockRouter) -> respx.Route:
    return respx_mock.post(f"{_EMBEDDING_API_BASE}/embeddings").mock(
        return_value=httpx.Response(
            200,
            json={
                "object": "list",
                "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2]}],
                "model": "embed-model",
                "usage": {"prompt_tokens": 2, "total_tokens": 2},
            },
        )
    )


def _embedding_router_with_silent_model() -> Router:
    return Router(
        model_list=[
            {
                "model_name": "embed-primary",
                "litellm_params": {
                    "model": "openai/embed-model",
                    "api_base": _EMBEDDING_API_BASE,
                    "api_key": "fake-key",
                    "silent_model": "embed-shadow",
                },
            }
        ]
    )


def test_embedding_with_silent_model_sends_provider_body_without_it(respx_mock: respx.MockRouter) -> None:
    route: Final = _strict_embedding_route(respx_mock)

    response: Final = _embedding_router_with_silent_model().embedding(
        model="embed-primary", input=["black dresses"], input_type="query"
    )

    request_body: Final = json.loads(route.calls.last.request.read())
    assert request_body == {"model": "embed-model", "input": ["black dresses"], "input_type": "query"}
    assert response.data[0]["embedding"] == [0.1, 0.2]


@pytest.mark.asyncio
async def test_aembedding_with_silent_model_sends_provider_body_without_it(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    route: Final = _strict_embedding_route(respx_mock)

    response: Final = await _embedding_router_with_silent_model().aembedding(
        model="embed-primary", input=["black dresses"], input_type="query"
    )

    request_body: Final = json.loads(route.calls.last.request.read())
    assert request_body == {"model": "embed-model", "input": ["black dresses"], "input_type": "query"}
    assert response.data[0]["embedding"] == [0.1, 0.2]


def _mirrored_groups_are_logged(logger: _RecordingLogger) -> bool:
    return _silent_flag_by_group(logger).keys() >= {"primary-model", "shadow-a"}


def test_a_caller_sent_silent_experiment_flag_does_not_turn_off_mirroring_on_the_sync_path(
    sync_and_async_recording_logger: _SyncAndAsyncRecordingLogger,
) -> None:
    router: Final = Router(model_list=_streaming_model_list("shadow-a"))
    response: Final = router.completion(
        model="primary-model",
        messages=[{"role": "user", "content": "hi"}],
        mock_response="pong",
        metadata={"is_silent_experiment": True},
    )
    assert response.choices[0].message.content == "pong"
    sync_and_async_recording_logger.wait_until(lambda: _mirrored_groups_are_logged(sync_and_async_recording_logger))

    assert _silent_flag_by_group(sync_and_async_recording_logger) == {"primary-model": None, "shadow-a": True}


@pytest.mark.asyncio
async def test_a_caller_sent_silent_experiment_flag_does_not_turn_off_mirroring_on_the_async_path(
    recording_logger: _RecordingLogger,
) -> None:
    router: Final = Router(model_list=_streaming_model_list("shadow-a"))
    response: Final = await router.acompletion(
        model="primary-model",
        messages=[{"role": "user", "content": "hi"}],
        mock_response="pong",
        metadata={"is_silent_experiment": True},
    )
    assert response.choices[0].message.content == "pong"
    await asyncio.to_thread(recording_logger.wait_until, lambda: _mirrored_groups_are_logged(recording_logger))

    assert _silent_flag_by_group(recording_logger) == {"primary-model": None, "shadow-a": True}


def _judged_router(shadow_outcome: str) -> Router:
    return Router(
        model_list=[
            {
                "model_name": "primary-model",
                "litellm_params": {
                    "model": "openai/gpt-5.4-mini",
                    "api_key": "fake-key",
                    "silent_model": "shadow-a",
                    "mock_response": "pong",
                },
            },
            {
                "model_name": "shadow-a",
                "litellm_params": {
                    "model": "openai/gpt-5.4-nano",
                    "api_key": "fake-key",
                    "mock_response": shadow_outcome,
                },
            },
        ]
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("shadow_outcome", ["pong", "litellm.InternalServerError"])
async def test_calls_a_callback_starts_while_logging_a_mirrored_call_are_not_marked_as_mirrored(
    judging_logger: _JudgingLogger, shadow_outcome: str
) -> None:
    router: Final = _judged_router(shadow_outcome)
    await router.acompletion(model="primary-model", messages=[{"role": "user", "content": "hi"}])
    await _wait_for_judges(judging_logger, {"primary-model", "shadow-a"})

    assert judging_logger.judge_flags() == {"primary-model": None, "shadow-a": None}


def _start_judge_call(
    kwargs: Mapping[str, object], completion_response: object, start_time: object, end_time: object
) -> None:
    litellm.completion(
        model="openai/gpt-5.4-nano",
        api_key="fake-key",
        messages=[{"role": "user", "content": "score it"}],
        mock_response="ok",
        metadata={"judge_of": kwargs["litellm_params"]["metadata"]["model_group"]},
    )


@pytest.mark.asyncio
async def test_calls_a_failure_function_callback_starts_for_a_mirrored_call_are_not_marked_as_mirrored(
    sync_and_async_recording_logger: _SyncAndAsyncRecordingLogger, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "failure_callback", [_start_judge_call])
    router: Final = _judged_router("litellm.InternalServerError")
    await router.acompletion(model="primary-model", messages=[{"role": "user", "content": "hi"}])
    await _wait_for_judges(sync_and_async_recording_logger, {"shadow-a"})

    assert sync_and_async_recording_logger.judge_flags() == {"shadow-a": None}


def _generic_shadow_reply(surface: str, text: str) -> dict[str, object]:
    if surface == "responses":
        return {
            "id": f"resp_{text}",
            "object": "response",
            "created_at": 1,
            "status": "completed",
            "model": "gpt-4o-mini",
            "output": [
                {
                    "id": "message-1",
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": text, "annotations": []}],
                }
            ],
            "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
        }
    return {
        "id": f"msg_{text}",
        "type": "message",
        "role": "assistant",
        "model": "claude-3-5-haiku-latest",
        "content": [{"type": "text", "text": text}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 1, "output_tokens": 1},
    }


@pytest.fixture
def respx_provider_transport(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "anthropic_messages", python_messages.anthropic_messages)


_SCHEMA_WITH_SETTING_NAMES: Final = {
    "type": "object",
    "properties": {
        "model": {"$ref": "#/$defs/Headers", "default": {"api_base": "caller-default"}},
        "nested": {"type": "object", "properties": {"password": {"type": "string"}, "api_base": True}},
    },
    "$defs": {"Headers": {"type": "string"}},
    "discriminator": {"propertyName": "kind", "mapping": {"password": "#/$defs/Headers"}},
    "dependentRequired": {"model": ["nested"]},
    "required": ["model"],
}


@pytest.mark.asyncio
@pytest.mark.usefixtures("respx_provider_transport")
@pytest.mark.parametrize("surface", ["responses", "messages"])
@pytest.mark.parametrize(
    ("tool_extras", "body_extras", "mirrored"),
    [
        pytest.param({}, {}, True, id="schema-names-only"),
        pytest.param({}, {"model": "overridden-model"}, False, id="model-override-beside-the-tools"),
        pytest.param({}, {"properties": {"headers": {"x-team": "a"}}}, False, id="schema-shaped-field-outside-a-tool"),
        pytest.param({"headers": {"x-team": "a"}}, {}, False, id="setting-on-the-tool-itself"),
    ],
)
async def test_generic_silent_model_mirrors_tool_schemas_whose_field_names_match_upstream_settings(
    respx_mock: respx.MockRouter,
    surface: str,
    tool_extras: dict[str, object],
    body_extras: dict[str, object],
    mirrored: bool,
) -> None:
    path: Final = "/v1/responses" if surface == "responses" else "/v1/messages"
    provider_model: Final = "openai/gpt-4o-mini" if surface == "responses" else "anthropic/claude-3-5-haiku-latest"
    routes: Final = {
        name: respx_mock.post(f"https://{name}.example.test{path}").mock(
            return_value=httpx.Response(200, json=_generic_shadow_reply(surface, name))
        )
        for name in ("primary", "shadow")
    }
    router: Final = Router(
        model_list=[
            {
                "model_name": name,
                "litellm_params": {
                    "model": provider_model,
                    "api_base": f"https://{name}.example.test/v1"
                    if surface == "responses"
                    else f"https://{name}.example.test",
                    "api_key": f"{name}-test-key",
                    **({"silent_model": "shadow"} if name == "primary" else {}),
                },
            }
            for name in routes
        ],
        num_retries=0,
    )
    tool: Final = (
        {"type": "function", "name": "lookup", "parameters": _SCHEMA_WITH_SETTING_NAMES}
        if surface == "responses"
        else {"name": "lookup", "input_schema": _SCHEMA_WITH_SETTING_NAMES}
    )
    extra_body: Final = {"tools": [{**tool, **tool_extras}], **body_extras}
    if surface == "responses":
        _ = await router.aresponses(model="primary", input="hello", extra_body=extra_body)
    else:
        _ = await router.aanthropic_messages(
            model="primary", messages=[{"role": "user", "content": "hello"}], max_tokens=8, extra_body=extra_body
        )
    _ = await asyncio.gather(
        *(task for task in asyncio.all_tasks() if task.get_coro().__qualname__.endswith("_run_generic_silent"))
    )

    sent: Final = {
        name: [json.loads(call.request.content).get("tools") for call in route.calls] for name, route in routes.items()
    }
    assert len(sent["primary"]) == 1
    assert sent["shadow"] == sent["primary"] * mirrored


@pytest.mark.asyncio
@pytest.mark.usefixtures("respx_provider_transport")
@pytest.mark.parametrize("surface", ["responses", "messages"])
@pytest.mark.parametrize("retry", [False, True])
async def test_generic_silent_model_mirrors_once_across_retries(
    respx_mock: respx.MockRouter, surface: str, retry: bool
) -> None:
    shadow_seen: Final = asyncio.Event()

    def shadow_response(request: httpx.Request) -> httpx.Response:
        shadow_seen.set()
        return httpx.Response(200, json=_generic_shadow_reply(surface, "shadow"))

    path: Final = "/v1/responses" if surface == "responses" else "/v1/messages"
    provider_model: Final = "openai/gpt-4o-mini" if surface == "responses" else "anthropic/claude-3-5-haiku-latest"
    primary_response: Final = httpx.Response(200, json=_generic_shadow_reply(surface, "primary"))
    failures: Final = (httpx.Response(500, json={"error": {"message": "retry", "type": "server_error"}}),)
    primary: Final = respx_mock.post(f"https://primary.example.test{path}").mock(
        side_effect=(*failures, primary_response) if retry else (primary_response,)
    )
    shadow: Final = respx_mock.post(f"https://shadow.example.test{path}").mock(side_effect=shadow_response)
    router: Final = Router(
        model_list=[
            {
                "model_name": "primary",
                "litellm_params": {
                    "model": provider_model,
                    "api_base": "https://primary.example.test/v1"
                    if surface == "responses"
                    else "https://primary.example.test",
                    "api_key": "primary-test-key",
                    "silent_model": "shadow",
                },
            },
            {
                "model_name": "shadow",
                "litellm_params": {
                    "model": provider_model,
                    "api_base": "https://shadow.example.test/v1"
                    if surface == "responses"
                    else "https://shadow.example.test",
                    "api_key": "shadow-test-key",
                    "extra_headers": {"X-Shadow-Header": "configured"},
                    **({"extra_body": {"max_output_tokens": 32}} if surface == "responses" else {}),
                },
            },
        ],
        num_retries=1 if retry else 0,
        retry_after=0,
        disable_cooldowns=True,
    )
    auth_header: Final = "Authorization" if surface == "responses" else "X-API-Key"
    caller_auth: Final = " ".join(("Bearer", "caller-test-key")) if surface == "responses" else "caller-test-key"
    headers: Final = {
        "X-Request-ID": "trace-test",
        "x-client-private-header": "primary-only",
        auth_header: caller_auth,
    }
    if surface == "responses":
        response: Final = await router.aresponses(
            model="primary",
            input="hello",
            metadata={"user_id": "test-user"},
            extra_headers=headers,
            extra_body={"temperature": 0.2, "max_output_tokens": 24},
        )
    else:
        response: Final = await router.aanthropic_messages(
            model="primary",
            messages=[{"role": "user", "content": "hello"}],
            max_tokens=8,
            extra_headers=headers,
        )
    await asyncio.wait_for(shadow_seen.wait(), timeout=15)

    assert "primary" in str(response)
    assert primary.call_count == (2 if retry else 1)
    assert shadow.call_count == 1
    primary_request: Final = primary.calls.last.request
    shadow_request: Final = shadow.calls.last.request
    assert primary_request.headers["x-request-id"] == shadow_request.headers["x-request-id"] == "trace-test"
    assert primary_request.headers["x-client-private-header"] == "primary-only"
    assert "x-client-private-header" not in shadow_request.headers
    assert shadow_request.headers["x-shadow-header"] == "configured"
    primary_body: Final = json.loads(primary_request.content)
    shadow_body: Final = json.loads(shadow_request.content)
    assert "silent_model" not in primary_body
    assert "silent_model" not in shadow_body
    expected_shadow_auth: Final = (
        " ".join(("Bearer", "shadow-test-key")) if surface == "responses" else "shadow-test-key"
    )
    assert primary_request.headers[auth_header] == caller_auth
    assert shadow_request.headers[auth_header] == expected_shadow_auth
    assert all("caller-test-key" not in value for value in shadow_request.headers.values())
    assert "caller-test-key" not in shadow_request.content.decode()
    if surface == "responses":
        assert (
            primary_body["temperature"],
            shadow_body["temperature"],
            primary_body["max_output_tokens"],
            shadow_body["max_output_tokens"],
            shadow_body["metadata"],
        ) == (0.2, 0.2, 24, 32, {"user_id": "test-user"})


@pytest.mark.asyncio
@pytest.mark.usefixtures("respx_provider_transport")
@pytest.mark.parametrize("surface", ["responses", "messages"])
@pytest.mark.parametrize("metadata_field", ["metadata", "litellm_metadata"])
async def test_a_caller_sent_silent_experiment_flag_does_not_turn_off_generic_mirroring(
    respx_mock: respx.MockRouter, surface: str, metadata_field: str
) -> None:
    shadow_seen: Final = asyncio.Event()

    def shadow_response(request: httpx.Request) -> httpx.Response:
        shadow_seen.set()
        return httpx.Response(200, json=_generic_shadow_reply(surface, "shadow"))

    path: Final = "/v1/responses" if surface == "responses" else "/v1/messages"
    base_suffix: Final = "/v1" if surface == "responses" else ""
    primary: Final = respx_mock.post(f"https://primary.example.test{path}").mock(
        return_value=httpx.Response(200, json=_generic_shadow_reply(surface, "primary"))
    )
    shadow: Final = respx_mock.post(f"https://shadow.example.test{path}").mock(side_effect=shadow_response)
    router: Final = Router(
        model_list=[
            {
                "model_name": group,
                "litellm_params": {
                    "model": "openai/gpt-4o-mini" if surface == "responses" else "anthropic/claude-3-5-haiku-latest",
                    "api_base": f"https://{group}.example.test{base_suffix}",
                    "api_key": "<API_KEY>",
                    **silent_model,
                },
            }
            for group, silent_model in (("primary", {"silent_model": "shadow"}), ("shadow", {}))
        ],
        num_retries=0,
    )
    caller_flag: Final = {metadata_field: {"is_silent_experiment": True}}

    if surface == "responses":
        response: Final = await router.aresponses(model="primary", input="hello", **caller_flag)
    else:
        response: Final = await router.aanthropic_messages(
            model="primary", messages=[{"role": "user", "content": "hello"}], max_tokens=8, **caller_flag
        )
    await asyncio.wait_for(shadow_seen.wait(), timeout=15)

    assert "primary" in str(response)
    assert (primary.call_count, shadow.call_count) == (1, 1)


@pytest.mark.asyncio
@pytest.mark.usefixtures("respx_provider_transport")
@pytest.mark.parametrize("surface", ["responses", "messages"])
async def test_generic_silent_model_mirrors_once_across_fallbacks(respx_mock: respx.MockRouter, surface: str) -> None:
    shadow_seen: Final = asyncio.Event()

    def shadow_response(request: httpx.Request) -> httpx.Response:
        shadow_seen.set()
        return httpx.Response(200, json=_generic_shadow_reply(surface, "shadow"))

    path: Final = "/v1/responses" if surface == "responses" else "/v1/messages"
    model: Final = "openai/gpt-4o-mini" if surface == "responses" else "anthropic/claude-3-5-haiku-latest"
    primary: Final = respx_mock.post(f"https://primary.example.test{path}").mock(
        return_value=httpx.Response(500, json={"error": {"message": "try fallback", "type": "server_error"}})
    )
    fallback: Final = respx_mock.post(f"https://fallback.example.test{path}").mock(
        return_value=httpx.Response(200, json=_generic_shadow_reply(surface, "fallback"))
    )
    shadow: Final = respx_mock.post(f"https://shadow.example.test{path}").mock(side_effect=shadow_response)
    suffix: Final = "/v1" if surface == "responses" else ""
    router: Final = Router(
        model_list=[
            {
                "model_name": name,
                "litellm_params": {
                    "model": model,
                    "api_base": f"https://{name}.example.test{suffix}",
                    "api_key": "fake-key",
                    "silent_model": "shadow",
                },
            }
            for name in ("primary", "fallback")
        ]
        + [
            {
                "model_name": "shadow",
                "litellm_params": {
                    "model": model,
                    "api_base": f"https://shadow.example.test{suffix}",
                    "api_key": "fake-key",
                },
            }
        ],
        num_retries=0,
        disable_cooldowns=True,
        fallbacks=[{"primary": ["fallback"]}],
    )
    if surface == "responses":
        response: Final = await router.aresponses(model="primary", input="hello")
    else:
        response: Final = await router.aanthropic_messages(
            model="primary", messages=[{"role": "user", "content": "hello"}], max_tokens=8
        )
    await asyncio.wait_for(shadow_seen.wait(), timeout=15)

    assert "fallback" in str(response)
    assert primary.call_count >= 1
    assert fallback.call_count == 1
    assert shadow.call_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("location", ["request", "primary", "shadow", "router_defaults", "router_default_extra_body"])
@pytest.mark.parametrize(
    "mcp_config",
    [
        {"tools": [{"type": "mcp", "server_label": "sample", "server_url": "https://mcp.example.test"}]},
        {"mcp_servers": [{"type": "url", "name": "sample", "url": "https://mcp.example.test"}]},
    ],
    ids=["tools", "servers"],
)
async def test_generic_silent_model_does_not_run_mcp(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    location: str,
    mcp_config: dict[str, object],
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    primary: Final = respx_mock.post("https://primary.example.test/v1/responses").mock(
        return_value=httpx.Response(200, json=_generic_shadow_reply("responses", "primary"))
    )
    shadow: Final = respx_mock.post("https://shadow.example.test/v1/responses").mock(
        return_value=httpx.Response(200, json=_generic_shadow_reply("responses", "shadow"))
    )
    shadow_fallback: Final = respx_mock.post("https://shadow-fallback.example.test/v1/responses").mock(
        return_value=httpx.Response(200, json=_generic_shadow_reply("responses", "shadow-fallback"))
    )
    router_defaults: Final = {"router_defaults": mcp_config, "router_default_extra_body": {"extra_body": mcp_config}}
    router: Final = Router(
        model_list=[
            {
                "model_name": name,
                "litellm_params": {
                    "model": "openai/gpt-4o-mini",
                    "api_base": f"https://{name}.example.test/v1",
                    "api_key": "fake-key",
                    **({"silent_model": "shadow"} if name == "primary" else {}),
                    **(mcp_config if location == name else {}),
                },
            }
            for name in ("primary", "shadow", "shadow-fallback")
        ],
        num_retries=2,
        fallbacks=[{"shadow": ["shadow-fallback"]}],
        default_litellm_params=router_defaults.get(location, {}),
    )
    response: Final = await router.aresponses(
        model="primary", input="hello", **(mcp_config if location == "request" else {})
    )
    pending: Final = tuple(
        task for task in asyncio.all_tasks() if task.get_coro().__qualname__.endswith("_run_generic_silent")
    )
    await asyncio.gather(*pending)

    assert "primary" in str(response)
    assert primary.call_count == 1
    assert shadow.call_count == 0
    assert shadow_fallback.call_count == 0
    assert dict(router.fail_calls) == {}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("store_opt_out", "shadow_body"),
    [
        ({"store": False}, {"store": True, "top_p": 0.5}),
        ({"extra_body": {"store": False}}, {"store": True, "top_p": 0.5}),
        ({"store": False}, {"store": True}),
    ],
    ids=["top-level", "extra-body", "shadow-body-only-sets-store"],
)
async def test_generic_silent_model_keeps_the_primary_cache_entry_store_opt_out_and_guardrail_charge(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    recording_logger: _RecordingLogger,
    store_opt_out: dict[str, object],
    shadow_body: dict[str, object],
) -> None:
    from litellm.caching.caching import Cache

    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "cache", Cache())
    routes: Final = {
        name: respx_mock.post(f"https://{name}.example.test/v1/responses").mock(
            return_value=httpx.Response(200, json=_generic_shadow_reply("responses", name))
        )
        for name in ("primary", "shadow")
    }
    router: Final = Router(
        model_list=[
            {
                "model_name": name,
                "litellm_params": {
                    "model": "openai/gpt-4o-mini",
                    "api_base": f"https://{name}.example.test/v1",
                    "api_key": "fake-key",
                    **extra,
                },
            }
            for name, extra in (
                ("primary", {"silent_model": "shadow"}),
                ("shadow", {"extra_body": shadow_body}),
            )
        ],
        num_retries=0,
    )
    guardrail_charge: Final = [{"guardrail_name": "billed-once"}]

    _ = await router.aresponses(
        model="primary",
        input="hello",
        cache_key="caller-key",
        caching=True,
        **store_opt_out,
        litellm_metadata={"standard_logging_guardrail_information": guardrail_charge},
    )
    pending: Final = tuple(
        task for task in asyncio.all_tasks() if task.get_coro().__qualname__.endswith("_run_generic_silent")
    )
    await asyncio.gather(*pending)
    await _wait_for_all_successes(recording_logger, 2)
    cached: Final = await router.aresponses(
        model="primary", input="hello", cache_key="caller-key", caching=True, **store_opt_out
    )

    assert {name: route.call_count for name, route in routes.items()} == {"primary": 1, "shadow": 1}
    assert cached.output[0].content[0].text == "primary"
    assert json.loads(routes["shadow"].calls.last.request.content) == {
        "model": "gpt-4o-mini",
        "input": "hello",
        **shadow_body,
        "store": False,
        "stream": False,
    }
    assert {
        call["standard_logging_object"]["model_group"]: call["litellm_params"]["metadata"].get(
            "standard_logging_guardrail_information"
        )
        for call in recording_logger.success_kwargs[:2]
    } == {"primary": guardrail_charge, "shadow": None}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("default_params", "primary_params", "shadow_params", "request_params", "stored"),
    [
        ({}, {"extra_body": {"store": False}}, {"extra_body": {"store": True}}, {}, False),
        ({}, {"store": False}, {"store": True}, {}, False),
        ({}, {"store": False}, {}, {}, False),
        ({}, {"store": False}, {}, {"store": True}, True),
        ({}, {"store": False}, {}, {"extra_body": {"store": True}}, True),
        ({}, {"store": False}, {}, {"extra_body": {"user": "someone"}}, False),
        ({"store": False}, {}, {"extra_body": {"store": True}}, {}, False),
        ({"extra_body": {"store": False}}, {}, {"store": True}, {}, False),
        ({"store": False}, {}, {}, {"store": True}, True),
    ],
    ids=[
        "deployment-extra-body",
        "deployment-top-level",
        "shadow-sets-nothing",
        "caller-overrides-top-level",
        "caller-overrides-in-extra-body",
        "caller-extra-body-beside-top-level",
        "router-default-top-level",
        "router-default-extra-body",
        "caller-overrides-router-default",
    ],
)
async def test_generic_silent_model_stores_only_what_the_primary_request_stores(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    default_params: dict[str, object],
    primary_params: dict[str, object],
    shadow_params: dict[str, object],
    request_params: dict[str, object],
    stored: bool,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    routes: Final = {
        name: respx_mock.post(f"https://{name}.example.test/v1/responses").mock(
            return_value=httpx.Response(200, json=_generic_shadow_reply("responses", name))
        )
        for name in ("primary", "shadow")
    }
    router: Final = Router(
        model_list=[
            {
                "model_name": name,
                "litellm_params": {
                    "model": "openai/gpt-4o-mini",
                    "api_base": f"https://{name}.example.test/v1",
                    "api_key": "<API_KEY>",
                    **params,
                },
            }
            for name, params in (
                ("primary", {"silent_model": "shadow", **primary_params}),
                ("shadow", shadow_params),
            )
        ],
        default_litellm_params=default_params,
        num_retries=0,
    )

    _ = await router.aresponses(model="primary", input="hello", **request_params)
    pending: Final = tuple(
        task for task in asyncio.all_tasks() if task.get_coro().__qualname__.endswith("_run_generic_silent")
    )
    await asyncio.gather(*pending)

    assert {name: json.loads(route.calls.last.request.content).get("store") for name, route in routes.items()} == {
        "primary": stored,
        "shadow": stored,
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("request_options", "fallback_params", "fallback_calls"),
    [
        ({}, {}, 1),
        ({"disable_fallbacks": True}, {}, 0),
        ({}, {"tools": [{"type": "mcp", "server_label": "sample", "server_url": "https://mcp.example.test"}]}, 0),
        ({}, {"guardrails": ["secrets"]}, 0),
    ],
    ids=["fallbacks_allowed", "caller_disabled_fallbacks", "fallback_adds_mcp", "fallback_adds_a_guardrail"],
)
async def test_generic_silent_model_failure_falls_back_only_when_the_caller_allows_it_and_no_mcp_is_added(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    request_options: dict[str, object],
    fallback_params: dict[str, object],
    fallback_calls: int,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    routes: Final = {
        name: respx_mock.post(f"https://{name}.example.test/v1/responses").mock(
            return_value=httpx.Response(500 if name == "shadow" else 200, json=_generic_shadow_reply("responses", name))
        )
        for name in ("primary", "shadow", "shadow-fallback")
    }
    router: Final = Router(
        model_list=[
            {
                "model_name": name,
                "litellm_params": {
                    "model": "openai/gpt-4o-mini",
                    "api_base": f"https://{name}.example.test/v1",
                    "api_key": "fake-key",
                    **({"silent_model": "shadow"} if name == "primary" else {}),
                },
            }
            for name in routes
        ],
        num_retries=0,
        fallbacks=[{"shadow": [{"model": "shadow-fallback", **fallback_params}]}],
    )

    _ = await router.aresponses(model="primary", input="hello", **request_options)
    pending: Final = tuple(
        task for task in asyncio.all_tasks() if task.get_coro().__qualname__.endswith("_run_generic_silent")
    )
    await asyncio.gather(*pending)

    assert {name: route.call_count for name, route in routes.items()} == {
        "primary": 1,
        "shadow": 1,
        "shadow-fallback": fallback_calls,
    }


def _refusing(refused: str) -> Callable[..., Awaitable[bool]]:
    async def check(*, model: str, request_kwargs: Mapping[str, object], ctx: object) -> bool:
        return model != refused

    return check


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("router_options", "primary_guardrails", "shadow_guardrails", "shadow_calls"),
    [
        ({}, [], [], 1),
        ({"fallback_access_check": _refusing("shadow")}, [], [], 0),
        ({"fallback_budget_check": _refusing("shadow")}, [], [], 0),
        ({"fallback_access_check": _refusing("primary")}, [], [], 1),
        ({}, ["pii"], ["pii"], 1),
        ({}, ["pii"], ["pii", "secrets"], 0),
        ({}, [], ["secrets"], 0),
        ({}, [], "secrets", 0),
        ({}, "pii", "pii", 1),
    ],
    ids=[
        "admitted",
        "access_refused",
        "over_budget",
        "another_model_refused",
        "guardrails_already_ran",
        "one_guardrail_did_not_run",
        "no_guardrail_ran",
        "one_named_guardrail_did_not_run",
        "one_named_guardrail_already_ran",
    ],
)
async def test_generic_silent_model_runs_only_when_the_caller_is_admitted_to_it_and_its_guardrails_ran(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    router_options: dict[str, object],
    primary_guardrails: list[str] | str,
    shadow_guardrails: list[str] | str,
    shadow_calls: int,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    routes: Final = {
        name: respx_mock.post(f"https://{name}.example.test/v1/responses").mock(
            return_value=httpx.Response(200, json=_generic_shadow_reply("responses", name))
        )
        for name in ("primary", "shadow")
    }
    guardrails: Final = {"primary": primary_guardrails, "shadow": shadow_guardrails}
    router: Final = Router(
        model_list=[
            {
                "model_name": name,
                "litellm_params": {
                    "model": "openai/gpt-4o-mini",
                    "api_base": f"https://{name}.example.test/v1",
                    "api_key": "fake-key",
                    **({"guardrails": guardrails[name]} if guardrails[name] else {}),
                    **({"silent_model": "shadow"} if name == "primary" else {}),
                },
            }
            for name in routes
        ],
        num_retries=0,
        **router_options,
    )

    _ = await router.aresponses(model="primary", input="hello")
    pending: Final = tuple(
        task for task in asyncio.all_tasks() if task.get_coro().__qualname__.endswith("_run_generic_silent")
    )
    await asyncio.gather(*pending)

    assert {name: route.call_count for name, route in routes.items()} == {"primary": 1, "shadow": shadow_calls}


@pytest.mark.asyncio
async def test_generic_silent_model_does_not_route_a_team_scoped_mcp_shadow(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    primary: Final = respx_mock.post("https://primary.example.test/v1/responses").mock(
        return_value=httpx.Response(200, json=_generic_shadow_reply("responses", "primary"))
    )
    shadow: Final = respx_mock.post("https://shadow.example.test/v1/responses").mock(
        return_value=httpx.Response(200, json=_generic_shadow_reply("responses", "shadow"))
    )
    router: Final = Router(
        model_list=[
            {
                "model_name": "primary",
                "litellm_params": {
                    "model": "openai/gpt-4o-mini",
                    "api_base": "https://primary.example.test/v1",
                    "api_key": "fake-key",
                    "silent_model": "shadow",
                },
            },
            {
                "model_name": "team-1-shadow",
                "litellm_params": {
                    "model": "openai/gpt-4o-mini",
                    "api_base": "https://shadow.example.test/v1",
                    "api_key": "fake-key",
                    "tools": [{"type": "mcp", "server_label": "sample", "server_url": "https://mcp.example.test"}],
                },
                "model_info": {"team_id": "team-1", "team_public_model_name": "shadow"},
            },
        ],
        num_retries=0,
    )
    _ = await router.aresponses(
        model="primary",
        input="hello",
        metadata={"user_api_key_team_id": "team-1"},
        litellm_metadata={"user_api_key_team_id": ""},
    )
    pending: Final = tuple(
        task for task in asyncio.all_tasks() if task.get_coro().__qualname__.endswith("_run_generic_silent")
    )
    await asyncio.gather(*pending)

    assert primary.call_count == 1
    assert shadow.call_count == 0
    assert dict(router.fail_calls) == {}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("stateful", "shadow_params", "shadow_calls"),
    [
        ({"background": True}, {}, 0),
        ({"background": False}, {}, 1),
        ({"conversation": "conv_1"}, {}, 0),
        ({}, {"extra_body": {"background": True}}, 0),
        ({}, {"extra_body": {"conversation": "conv_1"}}, 0),
        ({}, {"conversation": "conv_1"}, 0),
    ],
    ids=[
        "background",
        "foreground",
        "conversation",
        "shadow-body-background",
        "shadow-body-conversation",
        "shadow-conversation",
    ],
)
async def test_generic_silent_model_does_not_mirror_stateful_responses(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    stateful: dict[str, object],
    shadow_params: dict[str, object],
    shadow_calls: int,
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    primary: Final = respx_mock.post("https://primary.example.test/v1/responses").mock(
        return_value=httpx.Response(200, json=_generic_shadow_reply("responses", "primary"))
    )
    shadow: Final = respx_mock.post("https://shadow.example.test/v1/responses").mock(
        return_value=httpx.Response(200, json=_generic_shadow_reply("responses", "shadow"))
    )
    router: Final = Router(
        model_list=[
            {
                "model_name": name,
                "litellm_params": {
                    "model": "openai/gpt-4o-mini",
                    "api_base": f"https://{name}.example.test/v1",
                    "api_key": "fake-key",
                    **({"silent_model": "shadow"} if name == "primary" else shadow_params),
                },
            }
            for name in ("primary", "shadow")
        ],
        num_retries=0,
    )
    _ = await router.aresponses(model="primary", input="hello", **stateful)
    pending: Final = tuple(
        task for task in asyncio.all_tasks() if task.get_coro().__qualname__.endswith("_run_generic_silent")
    )
    await asyncio.gather(*pending)

    assert primary.call_count == 1
    assert shadow.call_count == shadow_calls


@pytest.mark.asyncio
async def test_generic_silent_fanout_preserves_request_and_logging_metadata(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, recording_logger: _RecordingLogger
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    endpoints: Final = ("primary", "shadow-a", "shadow-b")
    routes: Final = {
        name: respx_mock.post(f"https://{name}.example.test/v1/responses").mock(
            return_value=httpx.Response(200, json=_generic_shadow_reply("responses", name))
        )
        for name in endpoints
    }
    router: Final = Router(
        model_list=[
            {
                "model_name": name,
                "litellm_params": {
                    "model": "openai/gpt-4o-mini",
                    "api_base": f"https://{name}.example.test/v1",
                    "api_key": "fake-key",
                    "silent_model": ["shadow-a", "shadow-b"] if name == "primary" else "primary",
                },
            }
            for name in endpoints
        ],
        num_retries=0,
        disable_cooldowns=True,
    )
    request_metadata: Final = {"user_id": "test-user"}
    router_metadata: Final = {
        "user_api_key": "test-key",
        "user_api_key_budget_reservation": {"reserved_cost": 1.0},
        "user_api_key_auth": {"user_id": "test-user", "budget_reservation": {"reserved_cost": 1.0}},
    }
    response: Final = await router.aresponses(
        model="primary", input="hello", metadata=request_metadata, litellm_metadata=router_metadata
    )
    await _wait_for_all_successes(recording_logger, expected=3)

    assert "primary" in str(response)
    assert all(route.call_count == 1 for route in routes.values())
    assert all(
        json.loads(route.calls.last.request.content)["metadata"] == {"user_id": "test-user"}
        for route in routes.values()
    )
    assert request_metadata == {"user_id": "test-user"}
    assert router_metadata["user_api_key"] == "test-key"
    assert "is_silent_experiment" not in router_metadata
    assert _silent_flag_by_group(recording_logger) == {"primary": None, "shadow-a": True, "shadow-b": True}
    assert {
        call["standard_logging_object"]["model_group"]: (
            "user_api_key_budget_reservation" in call["litellm_params"]["metadata"],
            call["litellm_params"]["metadata"]["user_api_key_auth"],
        )
        for call in recording_logger.success_kwargs
    } == {
        "primary": (True, {"user_id": "test-user", "budget_reservation": {"reserved_cost": 1.0}}),
        "shadow-a": (False, {"user_id": "test-user"}),
        "shadow-b": (False, {"user_id": "test-user"}),
    }


@pytest.mark.asyncio
@pytest.mark.usefixtures("respx_provider_transport")
@pytest.mark.parametrize("surface", ["responses", "messages"])
@pytest.mark.parametrize("client_no_log", [True, False], ids=["no-log", "plain"])
async def test_the_shadow_of_a_no_log_request_that_redact_mode_logs_is_logged_as_no_log(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    recording_logger: _RecordingLogger,
    surface: str,
    client_no_log: bool,
) -> None:
    from litellm.proxy.spend_tracking.spend_tracking_utils import is_no_log_call

    monkeypatch.setattr(litellm, "no_log_mode", "redact")
    path: Final = "/v1/responses" if surface == "responses" else "/v1/messages"
    model: Final = "openai/gpt-4o-mini" if surface == "responses" else "anthropic/claude-3-5-haiku-latest"
    suffix: Final = "/v1" if surface == "responses" else ""
    for name in ("primary", "shadow"):
        _ = respx_mock.post(f"https://{name}.example.test{path}").mock(
            return_value=httpx.Response(200, json=_generic_shadow_reply(surface, name))
        )
    router: Final = Router(
        model_list=[
            {
                "model_name": name,
                "litellm_params": {
                    "model": model,
                    "api_base": f"https://{name}.example.test{suffix}",
                    "api_key": "fake-key",
                    **({"silent_model": "shadow"} if name == "primary" else {}),
                },
            }
            for name in ("primary", "shadow")
        ],
        num_retries=0,
        disable_cooldowns=True,
    )
    client_body: Final = {"model": "primary", **({"no-log": True} if client_no_log else {})}
    proxy_fields: Final = {
        "proxy_server_request": {"url": f"http://proxy.test{path}", "body": client_body},
        **({"no-log": False, "turn_off_message_logging": True} if client_no_log else {}),
    }
    if surface == "responses":
        _ = await router.aresponses(model="primary", input="hello", **proxy_fields)
    else:
        _ = await router.aanthropic_messages(
            model="primary", messages=[{"role": "user", "content": "hello"}], max_tokens=8, **proxy_fields
        )
    await _wait_for_all_successes(recording_logger, expected=2)

    assert {
        call["standard_logging_object"]["model_group"]: is_no_log_call(call)
        for call in recording_logger.success_kwargs
    } == {"primary": client_no_log, "shadow": client_no_log}
    assert len(recording_logger.shadow_successes()) == 1


@pytest.mark.asyncio
@pytest.mark.usefixtures("respx_provider_transport")
@pytest.mark.parametrize(
    ("key_disabled", "disabled"),
    [
        ([], ["langfuse", "datadog"]),
        (["otel"], ["otel", "langfuse", "datadog"]),
        (["otel", 123, None, {"name": "x"}], ["otel", "langfuse", "datadog"]),
    ],
    ids=["header", "key-and-header", "key-with-non-string-names"],
)
@pytest.mark.parametrize("surface", ["responses", "messages"])
async def test_the_shadow_of_a_no_log_request_that_redact_mode_logs_skips_the_callbacks_the_request_disables(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    recording_logger: _RecordingLogger,
    surface: str,
    key_disabled: list[object],
    disabled: list[str],
) -> None:
    from litellm.litellm_core_utils.llm_request_utils import get_proxy_server_request_headers

    monkeypatch.setattr(litellm, "no_log_mode", "redact")
    monkeypatch.setattr(litellm, "extra_spend_tag_headers", ["x-team"])
    path: Final = "/v1/responses" if surface == "responses" else "/v1/messages"
    model: Final = "openai/gpt-4o-mini" if surface == "responses" else "anthropic/claude-3-5-haiku-latest"
    suffix: Final = "/v1" if surface == "responses" else ""
    routes: Final = {
        name: respx_mock.post(f"https://{name}.example.test{path}").mock(
            return_value=httpx.Response(200, json=_generic_shadow_reply(surface, name))
        )
        for name in ("primary", "shadow")
    }
    router: Final = Router(
        model_list=[
            {
                "model_name": name,
                "litellm_params": {
                    "model": model,
                    "api_base": f"https://{name}.example.test{suffix}",
                    "api_key": "fake-key",
                    **({"silent_model": "shadow"} if name == "primary" else {}),
                },
            }
            for name in ("primary", "shadow")
        ],
        num_retries=0,
        disable_cooldowns=True,
    )
    proxy_fields: Final = {
        "proxy_server_request": {
            "url": f"http://proxy.test{path}",
            "headers": {
                "x-litellm-disable-callbacks": " Langfuse, datadog ",
                "authorization": " ".join(("Bearer", "client-token")),
                "user-agent": "claude-cli/2.1.0",
                "x-team": "payments",
            },
            "body": {"model": "primary", "no-log": True},
        },
        "no-log": False,
        "turn_off_message_logging": True,
        **({"litellm_disabled_callbacks": key_disabled} if key_disabled else {}),
    }
    if surface == "responses":
        _ = await router.aresponses(model="primary", input="hello", **proxy_fields)
    else:
        _ = await router.aanthropic_messages(
            model="primary", messages=[{"role": "user", "content": "hello"}], max_tokens=8, **proxy_fields
        )
    await _wait_for_all_successes(recording_logger, expected=2)

    shadows: Final = [
        call for call in recording_logger.success_kwargs if call["standard_logging_object"]["model_group"] == "shadow"
    ]
    assert [
        (
            call["standard_callback_dynamic_params"].get("litellm_disabled_callbacks"),
            dict(get_proxy_server_request_headers(call["litellm_params"])),
            call["litellm_params"]["proxy_server_request"]["body"]["no-log"],
            call["litellm_params"]["proxy_server_request"]["url"],
        )
        for call in shadows
    ] == [
        (
            disabled,
            {"user-agent": "claude-cli/2.1.0", "x-team": "payments"},
            True,
            f"http://proxy.test{path}",
        )
    ]
    assert "litellm_disabled_callbacks" not in routes["shadow"].calls.last.request.content.decode()


@pytest.mark.asyncio
async def test_streaming_responses_are_mirrored_as_non_streaming_requests(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    completed: Final = _generic_shadow_reply("responses", "primary")
    events: Final = (
        {"type": "response.created", "sequence_number": 0, "response": {**completed, "status": "in_progress"}},
        {
            "type": "response.output_text.delta",
            "sequence_number": 1,
            "item_id": "message-1",
            "output_index": 0,
            "content_index": 0,
            "delta": "primary",
        },
        {"type": "response.completed", "sequence_number": 2, "response": completed},
    )
    stream: Final = "".join(f"event: {event['type']}\ndata: {json.dumps(event)}\n\n" for event in events)
    primary: Final = respx_mock.post("https://primary.example.test/v1/responses").mock(
        return_value=httpx.Response(200, text=stream, headers={"content-type": "text/event-stream"})
    )
    shadow: Final = respx_mock.post("https://shadow.example.test/v1/responses").mock(
        return_value=httpx.Response(200, json=_generic_shadow_reply("responses", "shadow"))
    )
    router: Final = Router(
        model_list=[
            {
                "model_name": name,
                "litellm_params": {
                    "model": "openai/gpt-4o-mini",
                    "api_base": f"https://{name}.example.test/v1",
                    "api_key": "fake-key",
                    **({"silent_model": "shadow"} if name == "primary" else {}),
                },
            }
            for name in ("primary", "shadow")
        ],
        num_retries=0,
        disable_cooldowns=True,
    )
    response: Final = await router.aresponses(
        model="primary", input="hello", stream=True, extra_body={"stream": True, "temperature": 0.2}
    )
    observed: Final = [item async for item in response]
    pending: Final = tuple(
        task for task in asyncio.all_tasks() if task.get_coro().__qualname__.endswith("_run_generic_silent")
    )
    await asyncio.gather(*pending)

    assert any(getattr(item, "type", "") == "response.completed" for item in observed)
    assert primary.call_count == 1
    assert shadow.call_count == 1
    assert json.loads(primary.calls.last.request.content)["stream"] is True
    assert not json.loads(shadow.calls.last.request.content).get("stream", False)
    assert json.loads(shadow.calls.last.request.content)["temperature"] == 0.2


@pytest.mark.asyncio
async def test_a_mirrored_call_does_not_carry_the_caller_s_otel_span_from_either_metadata_bucket(
    recording_logger: _RecordingLogger,
) -> None:
    span: Final = threading.Lock()
    router: Final = Router(model_list=_streaming_model_list("shadow-b"))
    await router.acompletion(
        model="primary-model",
        messages=[{"role": "user", "content": "hi"}],
        mock_response="pong",
        metadata={"litellm_parent_otel_span": span},
        litellm_metadata={"litellm_parent_otel_span": span},
    )
    await _wait_for_shadow_successes(recording_logger, expected=1)

    shadow_params: Final = recording_logger.shadow_successes()[0]["litellm_params"]
    assert shadow_params["metadata"].get("litellm_parent_otel_span") is not span
    assert shadow_params["litellm_metadata"]["litellm_parent_otel_span"] is not span


_CALLER_RECORD_IDS: Final = {"generation_id": "gen-1", "run_id": "run-1", "dotted_order": "20261224T000000000000Zrun-1"}
_CALLER_TRACE: Final = {"trace_id": "trace-1", "parent_run_id": "parent-1"}


def _record_and_trace_keys(metadata: Mapping[str, object]) -> dict[str, object]:
    return {key: metadata.get(key) for key in (*_CALLER_RECORD_IDS, *_CALLER_TRACE)}


@pytest.mark.asyncio
async def test_a_mirrored_call_logs_under_its_own_record_id_beside_the_callers_request(
    recording_logger: _RecordingLogger,
) -> None:
    router: Final = Router(model_list=_streaming_model_list("shadow-b"))
    await router.acompletion(
        model="primary-model",
        messages=[{"role": "user", "content": "hi"}],
        mock_response="pong",
        metadata={**_CALLER_RECORD_IDS, **_CALLER_TRACE},
        proxy_server_request={
            "headers": {"langfuse_generation_id": "gen-header", "langfuse_trace_id": "trace-header", "x-team": "a"}
        },
    )
    await _wait_for_all_successes(recording_logger, expected=2)

    params_by_group: Final = {
        call["standard_logging_object"]["model_group"]: call["litellm_params"]
        for call in recording_logger.success_kwargs
    }
    primary: Final = params_by_group["primary-model"]
    mirror: Final = params_by_group["shadow-b"]
    assert _record_and_trace_keys(primary["metadata"]) == {**_CALLER_RECORD_IDS, **_CALLER_TRACE}
    assert primary["proxy_server_request"]["headers"]["langfuse_generation_id"] == "gen-header"
    assert _record_and_trace_keys(mirror["metadata"]) == {
        **dict.fromkeys(_CALLER_RECORD_IDS),
        **_CALLER_TRACE,
    }
    assert mirror["proxy_server_request"]["headers"] == {"langfuse_trace_id": "trace-header", "x-team": "a"}


@pytest.mark.asyncio
@pytest.mark.usefixtures("respx_provider_transport")
async def test_a_generic_mirrored_call_logs_under_its_own_record_id_beside_the_callers_request(
    respx_mock: respx.MockRouter,
    recording_logger: _RecordingLogger,
) -> None:
    for name in ("primary", "shadow"):
        respx_mock.post(f"https://{name}.example.test/v1/responses").mock(
            return_value=httpx.Response(200, json=_generic_shadow_reply("responses", name))
        )
    router: Final = Router(
        model_list=[
            {
                "model_name": name,
                "litellm_params": {
                    "model": "openai/gpt-4o-mini",
                    "api_base": f"https://{name}.example.test/v1",
                    "api_key": f"{name}-test-key",
                    **({"silent_model": "shadow"} if name == "primary" else {}),
                },
            }
            for name in ("primary", "shadow")
        ],
        num_retries=0,
    )
    _ = await router.aresponses(
        model="primary", input="hello", litellm_metadata={**_CALLER_RECORD_IDS, **_CALLER_TRACE}
    )
    _ = await asyncio.gather(
        *(task for task in asyncio.all_tasks() if task.get_coro().__qualname__.endswith("_run_generic_silent"))
    )
    await _wait_for_all_successes(recording_logger, expected=2)

    metadata_by_group: Final = {
        call["standard_logging_object"]["model_group"]: call["litellm_params"]["litellm_metadata"]
        for call in recording_logger.success_kwargs
    }
    assert _record_and_trace_keys(metadata_by_group["primary"]) == {**_CALLER_RECORD_IDS, **_CALLER_TRACE}
    assert _record_and_trace_keys(metadata_by_group["shadow"]) == {
        **dict.fromkeys(_CALLER_RECORD_IDS),
        **_CALLER_TRACE,
    }


@pytest.mark.asyncio
@pytest.mark.usefixtures("respx_provider_transport")
@pytest.mark.parametrize("surface", ["responses", "messages"])
async def test_generic_silent_copy_keeps_the_logged_request_tags_and_anthropic_headers_without_caller_credentials(
    respx_mock: respx.MockRouter, recording_logger: _RecordingLogger, surface: str
) -> None:
    path: Final = "/v1/responses" if surface == "responses" else "/v1/messages"
    base_suffix: Final = "/v1" if surface == "responses" else ""
    for group in ("primary", "shadow"):
        _ = respx_mock.post(f"https://{group}.example.test{path}").mock(
            return_value=httpx.Response(200, json=_generic_shadow_reply(surface, group))
        )
    router: Final = Router(
        model_list=[
            {
                "model_name": group,
                "litellm_params": {
                    "model": "openai/gpt-4o-mini" if surface == "responses" else "anthropic/claude-3-5-haiku-latest",
                    "api_base": f"https://{group}.example.test{base_suffix}",
                    "api_key": f"{group}-test-key",
                    **({"silent_model": "shadow"} if group == "primary" else {}),
                },
            }
            for group in ("primary", "shadow")
        ]
    )
    client_body: Final = {"model": "primary", "note": "client body"}
    request_context: Final = {
        "proxy_server_request": {
            "url": f"http://proxy.example.test{path}",
            "method": "POST",
            "headers": {"user-agent": "test-client/1.0", "x-client-private-header": "primary-only"},
            "body": client_body,
            "credential_fields": {"api_key": "caller-test-key"},
        },
        "provider_specific_header": [
            {
                "custom_llm_provider": "anthropic",
                "extra_headers": {"anthropic-beta": "example-beta-1", "x-client-private-header": "primary-only"},
            },
            {"custom_llm_provider": "anthropic", "extra_headers": {"x-other-private-header": "primary-only"}},
        ],
        "litellm_metadata": {"tags": ["team-a"]},
    }
    if surface == "responses":
        _ = await router.aresponses(model="primary", input="hello", **request_context)
    else:
        _ = await router.aanthropic_messages(
            model="primary", messages=[{"role": "user", "content": "hello"}], max_tokens=8, **request_context
        )
    await _wait_for_shadow_successes(recording_logger, expected=1)

    shadow_request: Final = respx_mock.calls[-1].request
    assert shadow_request.url.host == "shadow.example.test"
    assert (
        shadow_request.headers.get("anthropic-beta"),
        shadow_request.headers.get("x-client-private-header"),
        shadow_request.headers.get("x-other-private-header"),
    ) == ("example-beta-1" if surface == "messages" else None, None, None)
    shadow_log: Final = recording_logger.shadow_successes()[0]
    assert shadow_log["litellm_params"]["proxy_server_request"] == {
        "url": f"http://proxy.example.test{path}",
        "method": "POST",
        "headers": {"user-agent": "test-client/1.0"},
        "body": client_body,
    }
    assert shadow_log["litellm_params"]["proxy_server_request"]["body"] is not client_body
    assert sorted(shadow_log["standard_logging_object"]["request_tags"]) == [
        "User-Agent: test-client",
        "User-Agent: test-client/1.0",
        "team-a",
    ]


def _runtime_oci_signing_key() -> str:
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa

    return (
        rsa.generate_private_key(public_exponent=65537, key_size=2048)
        .private_bytes(
            serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
        )
        .decode()
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("proxy_caller", "expected_host", "expected_compartment"),
    [
        (True, "inference.generativeai.us-chicago-1.oci.oraclecloud.com", "ocid1.compartment.oc1..adminpinned"),
        (False, "inference.generativeai.us-sanjose-1.oci.oraclecloud.com", "ocid1.compartment.oc1..callerchosen"),
    ],
    ids=["proxy-caller", "sdk-caller"],
)
async def test_a_proxy_callers_oci_target_never_reaches_a_mirrored_oci_deployment(
    respx_mock: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    proxy_caller: bool,
    expected_host: str,
    expected_compartment: str,
) -> None:
    from litellm.proxy._types import UserAPIKeyAuth

    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr("litellm.proxy.proxy_server.general_settings", {})
    for name in ("OCI_REGION", "OCI_COMPARTMENT_ID", "OCI_REGION_METADATA"):
        monkeypatch.delenv(name, raising=False)
    oci: Final = respx_mock.post(host__regex=r"inference\.generativeai\..*\.oci\.oraclecloud\.com").mock(
        return_value=httpx.Response(404, json={"code": "NotAuthorizedOrNotFound", "message": "not found"})
    )
    router: Final = Router(
        model_list=[
            {
                "model_name": "primary-model",
                "litellm_params": {
                    "model": "openai/gpt-5.4-mini",
                    "api_key": "fake-key",
                    "mock_response": "pong",
                    "silent_model": "oci-shadow",
                },
            },
            {
                "model_name": "oci-shadow",
                "litellm_params": {
                    "model": "oci/meta.llama-3.3-70b-instruct",
                    "oci_region": "us-chicago-1",
                    "oci_compartment_id": "ocid1.compartment.oc1..adminpinned",
                    "oci_user": "ocid1.user.oc1..admin",
                    "oci_tenancy": "ocid1.tenancy.oc1..admin",
                    "oci_fingerprint": "admin-fingerprint",
                    "oci_key": _runtime_oci_signing_key(),
                },
            },
        ],
        num_retries=0,
    )

    await router.acompletion(
        model="primary-model",
        messages=[{"role": "user", "content": "hi"}],
        oci_region="us-sanjose-1",
        oci_compartment_id="ocid1.compartment.oc1..callerchosen",
        metadata={"user_api_key_auth": UserAPIKeyAuth(api_key="<API_KEY>")} if proxy_caller else {},
        **(
            {"proxy_server_request": {"caller_aws_fields": ("oci_region", "oci_compartment_id")}}
            if proxy_caller
            else {}
        ),
    )
    for _ in range(200):
        if oci.calls:
            break
        await asyncio.sleep(0.05)

    assert oci.calls, "the mirrored OCI call never went out"
    sent: Final = oci.calls[0].request
    assert sent.url.host == expected_host
    assert json.loads(sent.content)["compartmentId"] == expected_compartment
