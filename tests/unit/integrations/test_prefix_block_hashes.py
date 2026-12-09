import asyncio
import copy
import hmac
import math
import queue
import threading
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from typing import Final

import pytest
from pydantic import TypeAdapter

import litellm
from litellm.constants import (
    PREFIX_BLOCK_HASHES_BLOCK_SIZE,
    PREFIX_BLOCK_HASHES_MAX_CHARS,
    REDACTED_BY_LITELLM,
)
from litellm.integrations import prefix_block_hashes
from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.integrations.custom_logger import CustomLogger
from litellm.integrations.prefix_block_hashes import PrefixBlockHashes
from litellm.litellm_core_utils.core_helpers import as_object_list, as_str_mapping
from litellm.litellm_core_utils.initialize_dynamic_callback_params import initialize_standard_callback_dynamic_params
from litellm.litellm_core_utils.litellm_logging import (
    Logging,
    build_custom_logger_compatible_class,
    get_custom_logger_compatible_class,
)
from litellm.proxy.spend_tracking.spend_tracking_utils import get_logging_payload
from litellm.types.guardrails import GuardrailEventHooks
from litellm.types.utils import ModelResponse, ModelResponseStream, Usage
from litellm.utils import (
    encode,  # pyright: ignore[reportUnknownVariableType]  # tokenizer SDKs have partial return types
)


def _hashes(litellm_params: dict[str, object], bucket: str = "metadata") -> list[str]:
    metadata: Final = TypeAdapter(dict[str, object]).validate_python(litellm_params[bucket])
    spend: Final = TypeAdapter(dict[str, object]).validate_python(metadata["spend_logs_metadata"])
    value: Final = TypeAdapter(dict[str, object]).validate_python(spend["prefix_block_hashes"])
    assert value["block_size"] == PREFIX_BLOCK_HASHES_BLOCK_SIZE
    return TypeAdapter(list[str]).validate_python(value["hash_ids"])


def _logging_kwargs(data: Mapping[str, object], call_type: str = "acompletion") -> dict[str, object]:
    litellm_params: Final = {
        bucket: dict(value)
        for bucket in ("metadata", "litellm_metadata")
        if (value := as_str_mapping(data.get(bucket))) is not None
    }
    dynamic_params: Final = initialize_standard_callback_dynamic_params({**dict(data), **litellm_params})
    return {
        "model": data.get("model", ""),
        "messages": data.get("messages"),
        "tools": data.get("tools"),
        "stream": data.get("stream"),
        "call_type": call_type,
        "litellm_params": litellm_params,
        "standard_callback_dynamic_params": dynamic_params,
    }


async def _call(data: Mapping[str, object], call_type: str = "acompletion") -> dict[str, object]:
    kwargs: Final = _logging_kwargs(data, call_type=call_type)
    updated, _ = await PrefixBlockHashes().async_logging_hook(kwargs, {}, call_type)
    params: Final = updated.get("litellm_params")
    return TypeAdapter(dict[str, object]).validate_python(params) if isinstance(params, dict) else {}


@pytest.fixture(autouse=True)
def secret(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LITELLM_PREFIX_BLOCK_HASHES_SECRET", "prefix-test-secret")
    monkeypatch.setattr(litellm, "turn_off_message_logging", False)


@pytest.mark.asyncio
@pytest.mark.parametrize("honor_no_log", (False, True))
async def test_success_logging_respects_no_log_in_spend_metadata(
    monkeypatch: pytest.MonkeyPatch, honor_no_log: bool
) -> None:
    callback: Final = PrefixBlockHashes(tokenizer=lambda model, prompt: (1,))
    monkeypatch.setattr(litellm, "_async_success_callback", [callback])
    monkeypatch.setattr(litellm, "global_disable_no_log_param", not honor_no_log)
    timestamp: Final = datetime(2026, 1, 1, tzinfo=timezone.utc)
    logging: Final = Logging(
        model="gpt-4o",
        messages=[{"role": "user", "content": "synthetic prompt"}],
        stream=False,
        call_type="acompletion",
        start_time=timestamp,
        litellm_call_id="no-log",
        function_id="unit",
    )
    logging.update_environment_variables(  # pyright: ignore[reportUnknownMemberType]  # legacy method accepts untyped dictionaries
        litellm_params={"acompletion": True, "no-log": True}, optional_params={}
    )
    response: Final = ModelResponse(id="served", model="gpt-4o", usage=Usage(prompt_tokens=1, completion_tokens=1))
    await logging.async_success_handler(result=response, start_time=timestamp, end_time=timestamp)
    payload: Final = get_logging_payload(logging.model_call_details, response, timestamp, timestamp)
    metadata: Final = TypeAdapter(dict[str, object]).validate_json(payload["metadata"])
    spend: Final = TypeAdapter(dict[str, object]).validate_python(metadata.get("spend_logs_metadata") or {})
    assert ("prefix_block_hashes" in spend) is not honor_no_log


_EMAIL: Final = "jane.doe@example.com"
_MASKED_EMAIL: Final = "<EMAIL_ADDRESS>"


class _EmailMaskingGuardrail(CustomGuardrail):
    async def async_logging_hook(
        self,
        kwargs: dict[str, object],  # mutable-ok: CustomLogger passes a dictionary to this hook
        result: object,
        call_type: str,
    ) -> tuple[dict[str, object], object]:  # mutable-ok: CustomLogger requires a dictionary return value
        for message in as_object_list(kwargs.get("messages")) or ():
            if isinstance(message, dict) and isinstance(content := message.get("content"), str):
                message["content"] = content.replace(_EMAIL, _MASKED_EMAIL)
        return kwargs, result


class _SuccessRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()  # pyright: ignore[reportUnknownMemberType]  # legacy base accepts untyped optional kwargs
        self.received: Final[asyncio.Queue[Mapping[str, object]]] = asyncio.Queue()

    async def async_log_success_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        self.received.put_nowait(kwargs)


class _SyncSuccessRecorder(CustomLogger):
    def __init__(self) -> None:
        super().__init__()  # pyright: ignore[reportUnknownMemberType]  # legacy base accepts untyped optional kwargs
        self.received: Final[queue.Queue[Mapping[str, object]]] = queue.Queue()

    def log_success_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: object, end_time: object
    ) -> None:
        self.received.put_nowait(kwargs)


def _prompt_tokens(model: str, prompt: str) -> tuple[int, ...]:
    return tuple(prompt.encode())


@pytest.mark.asyncio
@pytest.mark.parametrize("guardrail_first", (True, False), ids=("guardrail-first", "hasher-first"))
async def test_callbacks_and_spend_row_get_hashes_of_the_unmasked_prompt(
    monkeypatch: pytest.MonkeyPatch, guardrail_first: bool
) -> None:
    prompt: Final = f"reach me at {_EMAIL}"
    expected, _ = await PrefixBlockHashes(tokenizer=_prompt_tokens).async_logging_hook(
        _logging_kwargs({"model": "gpt-4o", "messages": [{"role": "user", "content": prompt}]}), {}, "acompletion"
    )
    guardrail: Final = _EmailMaskingGuardrail(
        guardrail_name="mask-email", event_hook=GuardrailEventHooks.logging_only, default_on=True
    )
    hasher: Final = PrefixBlockHashes(tokenizer=_prompt_tokens)
    recorder: Final = _SuccessRecorder()
    sync_recorder: Final = _SyncSuccessRecorder()
    configured: Final = (guardrail, hasher) if guardrail_first else (hasher, guardrail)
    monkeypatch.setattr(litellm, "_async_success_callback", [*configured, recorder])
    monkeypatch.setattr(litellm, "success_callback", [sync_recorder])
    timestamp: Final = datetime(2026, 1, 1, tzinfo=timezone.utc)
    logging: Final = Logging(
        model="gpt-4o",
        messages=[{"role": "user", "content": prompt}],
        stream=False,
        call_type="acompletion",
        start_time=timestamp,
        litellm_call_id="masked-prompt",
        function_id="unit",
    )
    logging.update_environment_variables(  # pyright: ignore[reportUnknownMemberType]  # legacy method accepts untyped dictionaries
        litellm_params={"acompletion": True}, optional_params={}
    )
    response: Final = ModelResponse(id="served", model="gpt-4o", usage=Usage(prompt_tokens=1, completion_tokens=1))
    logging.handle_sync_success_callbacks_for_async_calls(result=response, start_time=timestamp, end_time=timestamp)
    await logging.async_success_handler(result=response, start_time=timestamp, end_time=timestamp)
    expected_ids: Final = _hashes(TypeAdapter(dict[str, object]).validate_python(expected["litellm_params"]))
    payload: Final = get_logging_payload(logging.model_call_details, response, timestamp, timestamp)
    stored: Final = TypeAdapter(dict[str, object]).validate_json(payload["metadata"])
    assert _hashes({"metadata": stored}) == expected_ids
    received: Final = recorder.received.get_nowait()
    assert _hashes(TypeAdapter(dict[str, object]).validate_python(received["standard_logging_object"])) == expected_ids
    assert received["messages"] == [{"role": "user", "content": f"reach me at {_MASKED_EMAIL}"}]
    sync_received: Final = await asyncio.to_thread(sync_recorder.received.get, timeout=10)
    sync_payload: Final = TypeAdapter(dict[str, object]).validate_python(sync_received["standard_logging_object"])
    assert _hashes(sync_payload) == expected_ids


def _async_chat_logging(call_type: str, prompt: str, call_id: str) -> Logging:
    logging: Final = Logging(
        model="gpt-4o",
        messages=[{"role": "user", "content": prompt}],
        stream=False,
        call_type=call_type,
        start_time=datetime(2026, 1, 1, tzinfo=timezone.utc),
        litellm_call_id=call_id,
        function_id="unit",
    )
    logging.update_environment_variables(  # pyright: ignore[reportUnknownMemberType]  # legacy method accepts untyped dictionaries
        litellm_params={"acompletion": True}, optional_params={}
    )
    return logging


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("call_type", "has_secret"), (("aembedding", True), ("acompletion", False)), ids=("embedding", "no-secret")
)
async def test_sync_callbacks_are_not_held_for_calls_the_hasher_skips(
    monkeypatch: pytest.MonkeyPatch, call_type: str, has_secret: bool
) -> None:
    if not has_secret:
        monkeypatch.delenv("LITELLM_PREFIX_BLOCK_HASHES_SECRET")
    sync_recorder: Final = _SyncSuccessRecorder()
    monkeypatch.setattr(litellm, "_async_success_callback", [PrefixBlockHashes(tokenizer=_prompt_tokens)])
    monkeypatch.setattr(litellm, "success_callback", [sync_recorder])
    timestamp: Final = datetime(2026, 1, 1, tzinfo=timezone.utc)
    logging: Final = _async_chat_logging(call_type, "hello", f"not-held-{call_type}")
    response: Final = ModelResponse(id="served", model="gpt-4o", usage=Usage(prompt_tokens=1, completion_tokens=1))

    logging.handle_sync_success_callbacks_for_async_calls(result=response, start_time=timestamp, end_time=timestamp)

    received: Final = await asyncio.to_thread(sync_recorder.received.get, timeout=10)
    assert received["litellm_call_id"] == f"not-held-{call_type}"


@pytest.mark.asyncio
async def test_logging_payload_gets_the_hashes_written_to_the_spend_row() -> None:
    kwargs: Final = {
        **_logging_kwargs({"model": "gpt-4o", "messages": [{"role": "user", "content": "hello"}]}),
        "standard_logging_object": {
            "id": "logged",
            "metadata": {
                "user_api_key_alias": "alias",
                "spend_logs_metadata": {"existing": "retained", "prefix_block_hashes_status": "queue_full"},
            },
        },
    }
    before: Final = copy.deepcopy(kwargs)
    updated, _ = await PrefixBlockHashes(tokenizer=lambda model, prompt: (1,)).async_logging_hook(
        kwargs, {}, "acompletion"
    )
    assert kwargs == before
    params: Final = TypeAdapter(dict[str, object]).validate_python(updated["litellm_params"])
    params_metadata: Final = TypeAdapter(dict[str, object]).validate_python(params["metadata"])
    params_spend: Final = TypeAdapter(dict[str, object]).validate_python(params_metadata["spend_logs_metadata"])
    logged: Final = TypeAdapter(dict[str, object]).validate_python(updated["standard_logging_object"])
    logged_metadata: Final = TypeAdapter(dict[str, object]).validate_python(logged["metadata"])
    assert logged["id"] == "logged"
    assert logged_metadata["user_api_key_alias"] == "alias"
    assert logged_metadata["spend_logs_metadata"] == {
        "existing": "retained",
        "prefix_block_hashes": params_spend["prefix_block_hashes"],
    }


@pytest.mark.asyncio
async def test_streaming_partial_chunk_is_not_hashed() -> None:
    kwargs: Final = _logging_kwargs(
        {"model": "gpt-4o", "messages": [{"role": "user", "content": "hello"}], "stream": True}
    )
    chunk: Final = ModelResponseStream(id="chunk", created=0, model="gpt-4o")
    updated, _ = await PrefixBlockHashes().async_logging_hook(kwargs, chunk, "acompletion")
    assert updated["litellm_params"] == kwargs["litellm_params"]


@pytest.mark.asyncio
async def test_a_redacted_message_anywhere_skips_prefix_hashing() -> None:
    data: Final = {
        "model": "gpt-4o",
        "messages": [
            {"role": "system", "content": "synthetic instruction"},
            {"role": "user", "content": REDACTED_BY_LITELLM},
        ],
    }
    assert await _call(data) == {}


@pytest.mark.asyncio
async def test_streaming_final_assembled_response_is_hashed() -> None:
    kwargs: Final = _logging_kwargs(
        {"model": "gpt-4o", "messages": [{"role": "user", "content": "hello"}], "stream": True}
    )
    kwargs["async_complete_streaming_response"] = {"id": "final"}
    updated, _ = await PrefixBlockHashes().async_logging_hook(kwargs, {"id": "final"}, "acompletion")
    params: Final = TypeAdapter(dict[str, object]).validate_python(updated["litellm_params"])
    assert len(_hashes(params)) == 1


@pytest.mark.asyncio
async def test_shared_prefix_blocks_match_and_later_blocks_diverge() -> None:
    prefix: Final = " common" * (PREFIX_BLOCK_HASHES_BLOCK_SIZE * 3)
    first: Final = await _call({"model": "gpt-4o", "messages": [{"role": "user", "content": prefix + " first"}]})
    second: Final = await _call({"model": "gpt-4o", "messages": [{"role": "user", "content": prefix + " second"}]})
    assert _hashes(first)[:2] == _hashes(second)[:2]
    assert _hashes(first)[-1] != _hashes(second)[-1]


@pytest.mark.asyncio
async def test_tokenizer_runs_off_the_event_loop_thread() -> None:
    event_loop_thread: Final = threading.get_ident()

    def tokenizer(model: str, prompt: str) -> tuple[int, ...]:
        assert threading.get_ident() != event_loop_thread
        return (1, 2, 3)

    callback: Final = PrefixBlockHashes(tokenizer=tokenizer)
    kwargs: Final = _logging_kwargs({"model": "gpt-4o", "messages": [{"role": "user", "content": "hello"}]})
    updated, _ = await callback.async_logging_hook(kwargs, {}, "acompletion")
    params: Final = TypeAdapter(dict[str, object]).validate_python(updated["litellm_params"])
    assert len(_hashes(params)) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ("tool_call_id", "name"))
async def test_tool_result_identity_changes_hash(field: str) -> None:
    first: Final = await _call({"messages": [{"role": "tool", "content": "result", field: "first"}]})
    second: Final = await _call({"messages": [{"role": "tool", "content": "result", field: "second"}]})
    assert _hashes(first) != _hashes(second)
    assert all(len(value) == 16 and int(value, 16) >= 0 for value in _hashes(first))


@pytest.mark.asyncio
async def test_secret_changes_ids(monkeypatch: pytest.MonkeyPatch) -> None:
    data: Final = {"model": "gpt-4o", "messages": [{"role": "user", "content": "hello"}]}
    first: Final = await _call(data)
    monkeypatch.setenv("LITELLM_PREFIX_BLOCK_HASHES_SECRET", "another-test-secret")
    second: Final = await _call(data)
    assert _hashes(first) != _hashes(second)


@pytest.mark.asyncio
@pytest.mark.parametrize("repetitions", (0, 10, 1500))
async def test_includes_final_partial_block(repetitions: int) -> None:
    content: Final = " hello" * repetitions
    litellm_params: Final = await _call({"model": "gpt-4o", "messages": [{"role": "user", "content": content}]})
    tokens: Final = TypeAdapter(list[int]).validate_python(encode(model="gpt-4o", text="\nuser\n" + content))
    assert len(_hashes(litellm_params)) == math.ceil(len(tokens) / PREFIX_BLOCK_HASHES_BLOCK_SIZE)


@pytest.mark.asyncio
@pytest.mark.parametrize("bucket", ("metadata", "litellm_metadata"))
@pytest.mark.parametrize("stream", (False, True))
async def test_preserves_metadata_and_reaches_spend_row(bucket: str, stream: bool) -> None:
    data: Final[dict[str, object]] = {
        "model": "gpt-4o",
        "messages": [{"role": "user", "content": "hello"}],
        "stream": stream,
        bucket: {"spend_logs_metadata": {"existing": "retained"}, "tags": ["original"]},
    }
    kwargs: Final = _logging_kwargs(data)
    before: Final = copy.deepcopy(kwargs)
    callback: Final = PrefixBlockHashes()
    updated, _ = await callback.async_logging_hook(kwargs, {}, "acompletion")
    assert kwargs == before
    assert "standard_logging_object" not in updated
    result: Final = TypeAdapter(dict[str, object]).validate_python(updated["litellm_params"])
    timestamp: Final = datetime(2026, 1, 1, tzinfo=timezone.utc)
    hash_ids: Final = _hashes(result, bucket)
    prompt_tokens: Final = (len(hash_ids) - 1) * PREFIX_BLOCK_HASHES_BLOCK_SIZE + 1
    payload: Final = get_logging_payload(
        kwargs={"model": "gpt-4o", "call_type": "acompletion", "litellm_params": {bucket: result[bucket]}},
        response_obj={"usage": {"prompt_tokens": prompt_tokens, "completion_tokens": 0, "total_tokens": prompt_tokens}},
        start_time=timestamp,
        end_time=timestamp,
    )
    stored: Final = TypeAdapter(dict[str, object]).validate_json(payload["metadata"])
    assert payload["prompt_tokens"] == prompt_tokens
    assert stored["spend_logs_metadata"] == {
        "existing": "retained",
        "prefix_block_hashes": {"block_size": PREFIX_BLOCK_HASHES_BLOCK_SIZE, "hash_ids": hash_ids},
    }


@pytest.mark.asyncio
@pytest.mark.parametrize("call_type", ("embedding", "aresponses"))
async def test_non_chat_requests_are_untouched(call_type: str) -> None:
    kwargs: Final = _logging_kwargs({"messages": [{"role": "user", "content": "hello"}]}, call_type=call_type)
    updated, _ = await PrefixBlockHashes().async_logging_hook(kwargs, {}, call_type)
    assert updated["litellm_params"] == kwargs["litellm_params"]


@pytest.mark.asyncio
@pytest.mark.parametrize("data", ({}, {"messages": []}))
async def test_missing_messages_are_untouched(data: dict[str, object]) -> None:
    kwargs: Final = _logging_kwargs(data)
    updated, _ = await PrefixBlockHashes().async_logging_hook(kwargs, {}, "acompletion")
    assert updated["litellm_params"] == kwargs["litellm_params"]


@pytest.mark.asyncio
async def test_missing_secret_leaves_logging_kwargs_untouched(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LITELLM_PREFIX_BLOCK_HASHES_SECRET")
    monkeypatch.setenv("LITELLM_SALT_KEY", "not-a-hashing-secret")
    monkeypatch.setenv("LITELLM_MASTER_KEY", "not-a-hashing-secret")
    kwargs: Final = _logging_kwargs({"messages": [{"role": "user", "content": "hello"}]})
    updated, _ = await PrefixBlockHashes().async_logging_hook(kwargs, {}, "acompletion")
    assert updated["litellm_params"] == kwargs["litellm_params"]


@pytest.mark.asyncio
@pytest.mark.parametrize("parts", (False, True), ids=("plain-text", "multipart-text"))
@pytest.mark.parametrize("size", (PREFIX_BLOCK_HASHES_MAX_CHARS, 20 * 1024 * 1024))
async def test_oversize_prompt_skips_hash_admission(
    size: int, parts: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(prefix_block_hashes, "_ADMISSION_WAITERS", threading.BoundedSemaphore(0))
    callback: Final = PrefixBlockHashes(tokenizer=lambda model, prompt: (1,), hash_jobs=threading.BoundedSemaphore(0))
    text: Final = "x" * size
    content: Final = [{"type": "text", "text": text}] if parts else text
    kwargs: Final = _logging_kwargs({"model": "gpt-4o", "messages": [{"role": "user", "content": content}]})
    updated, _ = await callback.async_logging_hook(kwargs, {}, "acompletion")
    assert updated["litellm_params"] == kwargs["litellm_params"]


@pytest.mark.asyncio
async def test_prompt_at_size_budget_still_hashes() -> None:
    callback: Final = PrefixBlockHashes(tokenizer=lambda model, prompt: (1,))
    kwargs: Final = _logging_kwargs(
        {
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": "x" * (PREFIX_BLOCK_HASHES_MAX_CHARS - len("\nuser\n"))}],
        }
    )
    updated, _ = await callback.async_logging_hook(kwargs, {}, "acompletion")
    params: Final = TypeAdapter(dict[str, object]).validate_python(updated["litellm_params"])
    assert len(_hashes(params)) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", (False, True))
@pytest.mark.parametrize("control", ("global", "request", "metadata", "litellm_metadata", "header"))
async def test_message_redaction_controls_hashing(monkeypatch: pytest.MonkeyPatch, enabled: bool, control: str) -> None:
    monkeypatch.setattr(litellm, "turn_off_message_logging", enabled if control == "global" else False)
    settings: Final = {"turn_off_message_logging": enabled}
    controls: Final = (
        settings
        if control == "request"
        else {control: settings}
        if control in ("metadata", "litellm_metadata")
        else {"metadata": {"headers": {"litellm-enable-message-redaction": enabled}}}
        if control == "header"
        else {}
    )
    data: Final = {"model": "gpt-4o", "messages": [{"role": "user", "content": "hello"}], **controls}
    litellm_params: Final = await _call(data)
    if enabled:
        spend: Final = (
            TypeAdapter(dict[str, object])
            .validate_python(litellm_params.get("litellm_metadata") or litellm_params.get("metadata") or {})
            .get("spend_logs_metadata", {})
        )
        assert "prefix_block_hashes" not in (spend if isinstance(spend, Mapping) else {})
    else:
        assert len(_hashes(litellm_params, "litellm_metadata" if control == "litellm_metadata" else "metadata")) == 1


@pytest.mark.asyncio
async def test_cancelled_logging_hook_wait_keeps_admission_until_tokenizer_finishes() -> None:
    admission: Final = threading.BoundedSemaphore(1)
    tokenizer_started: Final = threading.Event()
    release_tokenizer: Final = threading.Event()

    def tokenizer(model: str, prompt: str) -> tuple[int, ...]:
        tokenizer_started.set()
        release_tokenizer.wait()
        return (1, 2, 3)

    callback: Final = PrefixBlockHashes(tokenizer=tokenizer, hash_jobs=admission)
    kwargs: Final = _logging_kwargs({"model": "gpt-4o", "messages": [{"role": "user", "content": "hello"}]})
    task: Final = asyncio.create_task(callback.async_logging_hook(kwargs, {}, "acompletion"))
    try:
        assert await asyncio.to_thread(tokenizer_started.wait, 5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert admission.acquire(blocking=False) is False
    finally:
        release_tokenizer.set()
    assert await asyncio.to_thread(admission.acquire, True, 5)
    admission.release()


@pytest.mark.asyncio
async def test_busy_hash_workers_wait_in_success_logging_and_preserve_every_hash() -> None:
    loop: Final = asyncio.get_running_loop()
    started: Final[asyncio.Queue[None]] = asyncio.Queue()
    release: Final = threading.Event()

    def tokenizer(model: str, prompt: str) -> tuple[int, ...]:
        loop.call_soon_threadsafe(started.put_nowait, None)
        release.wait()
        return (1,)

    callback: Final = PrefixBlockHashes(tokenizer=tokenizer, hash_jobs=threading.BoundedSemaphore(2))
    kwargs: Final = _logging_kwargs({"model": "gpt-4o", "messages": [{"role": "user", "content": "hello"}]})
    running: Final = tuple(
        asyncio.create_task(callback.async_logging_hook(copy.deepcopy(kwargs), {}, "acompletion")) for _ in range(2)
    )
    try:
        for _ in running:
            await asyncio.wait_for(started.get(), 5)
        queued: Final = asyncio.create_task(callback.async_logging_hook(copy.deepcopy(kwargs), {}, "acompletion"))
        await asyncio.sleep(0)
        assert not queued.done()
    finally:
        release.set()
    captured: Final = await asyncio.wait_for(asyncio.gather(*running, queued), 5)
    params: Final = tuple(
        TypeAdapter(dict[str, object]).validate_python(logged["litellm_params"]) for logged, _ in captured
    )
    assert all(len(_hashes(entry)) == 1 for entry in params)


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ("queue_full", "deadline_exceeded"))
async def test_hash_admission_pressure_is_visible_in_spend_metadata_but_not_sent_to_integrations(
    status: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    admission: Final = threading.BoundedSemaphore(1)
    monkeypatch.setattr(prefix_block_hashes, "_MAX_HASH_CALLBACK_SECONDS", 0.05)
    if status == "queue_full":
        monkeypatch.setattr(prefix_block_hashes, "_ADMISSION_WAITERS", threading.BoundedSemaphore(0))
    recorder: Final = _SuccessRecorder()
    sync_recorder: Final = _SyncSuccessRecorder()
    monkeypatch.setattr(
        litellm,
        "_async_success_callback",
        [PrefixBlockHashes(tokenizer=lambda model, prompt: (1,), hash_jobs=admission), recorder],
    )
    monkeypatch.setattr(litellm, "success_callback", [sync_recorder])
    timestamp: Final = datetime(2026, 1, 1, tzinfo=timezone.utc)
    logging: Final = _async_chat_logging("acompletion", "hello", f"pressure-{status}")
    response: Final = ModelResponse(id="served", model="gpt-4o", usage=Usage(prompt_tokens=1, completion_tokens=1))

    with admission:
        logging.handle_sync_success_callbacks_for_async_calls(result=response, start_time=timestamp, end_time=timestamp)
        await logging.async_success_handler(result=response, start_time=timestamp, end_time=timestamp)

    payload: Final = get_logging_payload(logging.model_call_details, response, timestamp, timestamp)
    stored: Final = TypeAdapter(dict[str, object]).validate_json(payload["metadata"])
    assert stored["spend_logs_metadata"] == {"prefix_block_hashes_status": status}
    delivered: Final = (
        recorder.received.get_nowait(),
        await asyncio.to_thread(sync_recorder.received.get, timeout=10),
    )
    logged_metadata: Final = tuple(
        TypeAdapter(dict[str, object]).validate_python(
            TypeAdapter(dict[str, object]).validate_python(kwargs["standard_logging_object"])["metadata"]
        )
        for kwargs in delivered
    )
    assert [metadata["spend_logs_metadata"] for metadata in logged_metadata] == [None, None]


@pytest.mark.asyncio
async def test_hash_work_deadline_allows_spend_logging_while_worker_finishes(monkeypatch: pytest.MonkeyPatch) -> None:
    admission: Final = threading.BoundedSemaphore(1)
    tokenizer_started: Final = threading.Event()
    release: Final = threading.Event()
    monkeypatch.setattr(prefix_block_hashes, "_MAX_HASH_CALLBACK_SECONDS", 0.05)

    def tokenizer(model: str, prompt: str) -> tuple[int, ...]:
        tokenizer_started.set()
        release.wait()
        return (1,)

    callback: Final = PrefixBlockHashes(tokenizer=tokenizer, hash_jobs=admission)
    kwargs: Final = _logging_kwargs({"model": "gpt-4o", "messages": [{"role": "user", "content": "hello"}]})
    response: Final = {"usage": {"prompt_tokens": 1, "completion_tokens": 0, "total_tokens": 1}}
    task: Final = asyncio.create_task(callback.async_logging_hook(kwargs, response, "acompletion"))
    try:
        assert await asyncio.to_thread(tokenizer_started.wait, 5)
        updated, result = await asyncio.wait_for(task, 5)
        assert result is response
        assert admission.acquire(blocking=False) is False
        timestamp: Final = datetime(2026, 1, 1, tzinfo=timezone.utc)
        payload: Final = get_logging_payload(
            kwargs=updated,
            response_obj=response,
            start_time=timestamp,
            end_time=timestamp,
        )
        stored: Final = TypeAdapter(dict[str, object]).validate_json(payload["metadata"])
        assert stored["spend_logs_metadata"] == {"prefix_block_hashes_status": "deadline_exceeded"}
    finally:
        release.set()
    assert await asyncio.to_thread(admission.acquire, True, 5)
    admission.release()


@pytest.mark.asyncio
async def test_registered_callback_is_built_reused_and_hashes_via_logging_hook() -> None:
    callback: Final = build_custom_logger_compatible_class("prefix_block_hashes", None, None)
    assert isinstance(callback, PrefixBlockHashes)
    assert build_custom_logger_compatible_class("prefix_block_hashes", None, None) is callback
    assert get_custom_logger_compatible_class("prefix_block_hashes") is callback
    kwargs: Final = _logging_kwargs({"model": "gpt-4o", "messages": [{"role": "user", "content": "hello"}]})
    updated, _ = await callback.async_logging_hook(kwargs, {}, "acompletion")
    params: Final = TypeAdapter(dict[str, object]).validate_python(updated["litellm_params"])
    assert len(_hashes(params)) == 1


@pytest.mark.asyncio
async def test_serialization_uses_sorted_tools_roles_and_only_text_parts() -> None:
    first: Final = await _call(
        {
            "model": "gpt-4o",
            "tools": [{"type": "function", "function": {"name": "lookup"}}],
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "hello"},
                        {"type": "image_url", "image_url": {"url": "ignored"}},
                    ],
                }
            ],
        }
    )
    second: Final = await _call(
        {
            "model": "gpt-4o",
            "tools": [{"function": {"name": "lookup"}, "type": "function"}],
            "messages": [{"role": "user", "content": "hello"}],
        }
    )
    changed: Final = await _call({"model": "gpt-4o", "messages": [{"role": "system", "content": "hello"}]})
    assert _hashes(first) == _hashes(second)
    assert _hashes(first) != _hashes(changed)


@pytest.mark.asyncio
async def test_tokenizer_failure_does_not_fail_request() -> None:
    def unavailable_tokenizer(model: str, prompt: str) -> tuple[int, ...]:
        raise RuntimeError("tokenizer unavailable")

    callback: Final = PrefixBlockHashes(tokenizer=unavailable_tokenizer)
    kwargs: Final = _logging_kwargs({"model": "gpt-4o", "messages": [{"role": "user", "content": "hello"}]})
    updated, _ = await callback.async_logging_hook(kwargs, {}, "acompletion")
    assert updated["litellm_params"] == kwargs["litellm_params"]


@pytest.mark.asyncio
async def test_tool_call_arguments_change_final_block_id() -> None:
    def request(arguments: str) -> dict[str, object]:
        return {
            "model": "gpt-4o",
            "messages": [
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call-1",
                            "type": "function",
                            "function": {
                                "name": "lookup",
                                "arguments": arguments,
                            },
                        }
                    ],
                }
            ],
        }

    first: Final = await _call(request('{"city":"Paris"}'))
    second: Final = await _call(request('{"city":"London"}'))
    assert _hashes(first)[-1] != _hashes(second)[-1]


@pytest.mark.asyncio
@pytest.mark.parametrize("case", ("matched", "request_override", "rendering_error"))
async def test_chat_tokenizer_is_used_only_when_it_can_render_the_chat(case: str) -> None:
    def model_tokenizer(model: str, messages: Sequence[Mapping[str, object]], tools: object) -> tuple[int, ...]:
        assert model == "selected-model"
        assert messages == ({"role": "user", "content": "hello"},)
        assert tools is None
        if case == "rendering_error":
            raise ValueError("unsupported message")
        return (1, 2, 3)

    def fallback_tokenizer(model: str, prompt: str) -> tuple[int, ...]:
        assert model == "requested-alias"
        return (4, 5, 6)

    callback: Final = PrefixBlockHashes(tokenizer=fallback_tokenizer, chat_tokenizer=model_tokenizer)
    kwargs: Final = _logging_kwargs({"model": "selected-model", "messages": [{"role": "user", "content": "hello"}]})
    request_body: Final = {
        "model": "requested-alias",
        **({"truncate_prompt_tokens": 1} if case == "request_override" else {}),
    }
    details: Final = {**kwargs, "litellm_params": {"proxy_server_request": {"body": request_body}}}
    updated, _ = await callback.async_logging_hook(details, {}, "acompletion")
    params: Final = TypeAdapter(dict[str, object]).validate_python(updated["litellm_params"])
    block: Final = b"[1,2,3]" if case == "matched" else b"[4,5,6]"
    expected: Final = hmac.digest(b"prefix-test-secret", block, "sha256").hex()[:16]
    assert _hashes(params) == [expected]
    metadata: Final = as_str_mapping(params.get("metadata")) or {}
    spend: Final = as_str_mapping(metadata.get("spend_logs_metadata")) or {}
    trace: Final = as_str_mapping(spend.get("prefix_block_hashes")) or {}
    assert trace["tokenizer_source"] == ("model" if case == "matched" else "proxy")
