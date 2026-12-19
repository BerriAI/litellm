import asyncio
import datetime
import os
import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Final, Literal

import pytest
from prometheus_client import REGISTRY, CollectorRegistry, generate_latest, multiprocess

import litellm
from litellm.caching.caching import DualCache
from litellm.integrations.custom_logger import CustomLogger
from litellm.integrations.prometheus import PrometheusLogger
from litellm.litellm_core_utils import callback_timing, litellm_logging
from litellm.litellm_core_utils.litellm_logging import Logging
from litellm.litellm_core_utils.logging_worker import LoggingWorker
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.utils import ProxyLogging
from litellm.types.utils import ModelResponse

_REPO_ROOT: Final = Path(__file__).resolve().parents[3]
_TIMESTAMP: Final = datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc)


@pytest.fixture(autouse=True)
def _clean_prometheus_state(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    for collector in list(REGISTRY._collector_to_names):  # pyright: ignore[reportPrivateUsage]  # client exposes no public list
        REGISTRY.unregister(collector)
    monkeypatch.setattr(litellm_logging, "_in_memory_loggers", [])
    yield
    for collector in list(REGISTRY._collector_to_names):  # pyright: ignore[reportPrivateUsage]  # client exposes no public list
        REGISTRY.unregister(collector)


class _DualHookLogger(CustomLogger):
    def __init__(self, sink: str = "default") -> None:
        super().__init__()
        self.sink = sink

    async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
        return {**data, f"pre_{self.sink}": True}

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        return None


class _PreCallOnlyLogger(CustomLogger):
    async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
        return data


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ("success", "failure", "cancelled"))
async def test_callback_timing_observes_once_on_real_prometheus_logger(
    monkeypatch: pytest.MonkeyPatch,
    outcome: Literal["success", "failure", "cancelled"],
) -> None:
    monkeypatch.setattr(litellm, "prometheus_callback_execution_metrics", True)
    monkeypatch.setattr(litellm, "prometheus_latency_buckets", [0.05, 0.25, 1.0])
    logger: Final = PrometheusLogger()
    monkeypatch.setattr(litellm, "callbacks", [logger])

    labels: Final = {
        "callback_name": "callbacks.sink",
        "hook": "async_log_success_event",
        "execution_path": "background",
    }
    inside: Final = asyncio.Event()
    release: Final = asyncio.Event()
    failure: Final = RuntimeError("callback failed")

    async def run_hook() -> str:
        with callback_timing.measure_callback_execution("callbacks.sink", "async_log_success_event", "background"):
            inside.set()
            await release.wait()
            if outcome == "failure":
                raise failure
            return "callback result"

    task: Final = asyncio.create_task(run_hook())
    try:
        await asyncio.wait_for(inside.wait(), timeout=5)
        assert REGISTRY.get_sample_value("litellm_callback_execution_seconds_count", labels) is None
        if outcome == "cancelled":
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        elif outcome == "failure":
            release.set()
            with pytest.raises(RuntimeError) as caught:
                await task
            assert caught.value is failure
        else:
            release.set()
            assert await task == "callback result"
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    assert REGISTRY.get_sample_value("litellm_callback_execution_seconds_count", labels) == 1
    assert (
        REGISTRY.get_sample_value(
            "litellm_callback_execution_seconds_bucket",
            {**labels, "le": "0.25"},
        )
        == 1
    )
    assert (
        REGISTRY.get_sample_value(
            "litellm_callback_execution_seconds_bucket",
            {**labels, "le": "0.1"},
        )
        is None
    )


def test_callback_timing_disabled_by_default_and_honors_env_opt_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("LITELLM_CALLBACK_TIMING_METRICS", raising=False)
    monkeypatch.setattr(litellm, "prometheus_callback_execution_metrics", False)
    default_logger: Final = PrometheusLogger()
    monkeypatch.setattr(litellm, "callbacks", [default_logger])

    assert "litellm_callback_execution_seconds" not in {family.name for family in REGISTRY.collect()}

    for collector in list(REGISTRY._collector_to_names):  # pyright: ignore[reportPrivateUsage]  # reset before env-enabled logger
        REGISTRY.unregister(collector)

    monkeypatch.setenv("LITELLM_CALLBACK_TIMING_METRICS", "true")
    env_logger: Final = PrometheusLogger()
    hook: Final = _DualHookLogger()
    callback_timing.register_callback_name("callbacks.env_hook", hook)
    monkeypatch.setattr(litellm, "callbacks", [env_logger, hook])

    name: Final = callback_timing.timed_callback_name(hook, "async_pre_call_hook")
    with callback_timing.measure_callback_execution(name, "async_pre_call_hook", "request_path"):
        pass

    assert (
        REGISTRY.get_sample_value(
            "litellm_callback_execution_seconds_count",
            {"callback_name": "callbacks.env_hook", "hook": "async_pre_call_hook", "execution_path": "request_path"},
        )
        == 1
    )


@pytest.mark.parametrize(
    ("entry", "expected"),
    (
        ("hide_secrets", None),
        ("openai_moderations", None),
        ("prometheus", None),
        ("s3://bucket/path/callbacks.sink", None),
        ("gcs://bucket/path/callbacks.sink", None),
        ("callbacks..sink", None),
        ("callbacks.sink", "callbacks.sink"),
        ("my-local-callbacks.sink", "my-local-callbacks.sink"),
    ),
)
def test_register_callback_name_accepts_only_local_dotted_entries(
    entry: str,
    expected: str | None,
) -> None:
    logger: Final = _DualHookLogger()
    callback_timing.register_callback_name(entry, logger)
    assert callback_timing.registered_callback_name(logger) == expected


@pytest.mark.asyncio
async def test_string_prometheus_callback_records_first_pre_call_and_worker_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(litellm, "prometheus_callback_execution_metrics", True)
    dual: Final = _DualHookLogger("audit")
    pre_only: Final = _PreCallOnlyLogger()
    callback_timing.register_callback_name("callbacks.audit", dual)
    callback_timing.register_callback_name("callbacks.pre_only", pre_only)
    monkeypatch.setattr(litellm, "callbacks", ["prometheus", dual, pre_only])
    monkeypatch.setattr(litellm, "_async_success_callback", [dual, pre_only])
    monkeypatch.setattr(ProxyLogging, "_callback_capabilities_cache", {})

    await ProxyLogging(user_api_key_cache=DualCache()).pre_call_hook(
        user_api_key_dict=UserAPIKeyAuth(api_key="sk-probe"),
        data={"model": "chat", "stream": False},
        call_type="acompletion",
    )

    assert (
        REGISTRY.get_sample_value(
            "litellm_callback_execution_seconds_count",
            {"callback_name": "callbacks.audit", "hook": "async_pre_call_hook", "execution_path": "request_path"},
        )
        == 1
    )
    assert (
        REGISTRY.get_sample_value(
            "litellm_callback_execution_seconds_count",
            {"callback_name": "callbacks.pre_only", "hook": "async_pre_call_hook", "execution_path": "request_path"},
        )
        == 1
    )

    inline_logging: Final = Logging(
        model="chat",
        messages=[{"role": "user", "content": "hi"}],
        stream=False,
        call_type="acompletion",
        start_time=_TIMESTAMP,
        litellm_call_id="call-inline",
        function_id="fn",
    )
    await inline_logging.async_success_handler(result=ModelResponse(model="chat"), end_time=_TIMESTAMP)

    worker_logging: Final = Logging(
        model="chat",
        messages=[{"role": "user", "content": "hi"}],
        stream=False,
        call_type="acompletion",
        start_time=_TIMESTAMP,
        litellm_call_id="call-worker",
        function_id="fn",
    )
    worker: Final = LoggingWorker()
    try:
        worker.ensure_initialized_and_enqueue(
            worker_logging.async_success_handler(result=ModelResponse(model="chat"), end_time=_TIMESTAMP)
        )
        await asyncio.wait_for(worker.flush(), timeout=5)
    finally:
        await worker.stop(discard_pending=True)

    assert (
        REGISTRY.get_sample_value(
            "litellm_callback_execution_seconds_count",
            {"callback_name": "callbacks.audit", "hook": "async_log_success_event", "execution_path": "request_path"},
        )
        == 1
    )
    assert (
        REGISTRY.get_sample_value(
            "litellm_callback_execution_seconds_count",
            {"callback_name": "callbacks.audit", "hook": "async_log_success_event", "execution_path": "background"},
        )
        == 1
    )
    assert (
        REGISTRY.get_sample_value(
            "litellm_callback_execution_seconds_count",
            {
                "callback_name": "callbacks.pre_only",
                "hook": "async_log_success_event",
                "execution_path": "background",
            },
        )
        is None
    )


@pytest.mark.asyncio
async def test_final_stream_success_hook_runs_without_timing(monkeypatch: pytest.MonkeyPatch) -> None:
    class StreamCallback(CustomLogger):
        async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
            delivered.append(response_obj)

    delivered: Final[list[object]] = []  # mutable-ok: capture actual hook deliveries
    monkeypatch.setattr(litellm, "prometheus_callback_execution_metrics", True)
    callback: Final = StreamCallback()
    callback_timing.register_callback_name("callbacks.stream", callback)
    monkeypatch.setattr(litellm, "callbacks", [PrometheusLogger(), callback])
    monkeypatch.setattr(litellm, "_async_success_callback", [callback])
    logging: Final = Logging(
        model="chat",
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        call_type="acompletion",
        start_time=_TIMESTAMP,
        litellm_call_id="call-stream",
        function_id="fn",
    )
    response: Final = ModelResponse(model="chat")

    await logging.async_success_handler(result=response, end_time=_TIMESTAMP)

    assert len(delivered) == 1
    assert (
        REGISTRY.get_sample_value(
            "litellm_callback_execution_seconds_count",
            {"callback_name": "callbacks.stream", "hook": "async_log_success_event", "execution_path": "request_path"},
        )
        is None
    )


def test_multiprocess_scrape_aggregates_callback_execution_across_workers(tmp_path: Path) -> None:
    worker_script: Final = """
import os
import litellm
from litellm.integrations.custom_logger import CustomLogger
from litellm.integrations.prometheus import PrometheusLogger
from litellm.litellm_core_utils import callback_timing

class WorkerHook(CustomLogger):
    async def async_pre_call_hook(self, user_api_key_dict, cache, data, call_type):
        return data

    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        return None

litellm.prometheus_callback_execution_metrics = True
logger = PrometheusLogger()
hook = WorkerHook()
callback_timing.register_callback_name("callbacks.shared", hook)
litellm.callbacks = [logger, hook]

pre_name = callback_timing.timed_callback_name(hook, "async_pre_call_hook")
with callback_timing.measure_callback_execution(pre_name, "async_pre_call_hook", "request_path"):
    pass

post_name = callback_timing.timed_callback_name(hook, "async_log_success_event")
with callback_timing.measure_callback_execution(post_name, "async_log_success_event", "background"):
    pass
"""
    existing_pythonpath: Final = os.environ.get("PYTHONPATH", "")
    pythonpath: Final = (
        f"{_REPO_ROOT}{os.pathsep}{existing_pythonpath}" if existing_pythonpath else str(_REPO_ROOT)
    )
    child_env: Final = {
        **os.environ,
        "PROMETHEUS_MULTIPROC_DIR": str(tmp_path),
        "PYTHONPATH": pythonpath,
    }
    for _ in range(2):
        completed = subprocess.run(
            [sys.executable, "-P", "-c", worker_script],
            capture_output=True,
            text=True,
            timeout=30,
            env=child_env,
        )
        assert completed.returncode == 0, completed.stderr

    mp_registry: Final = CollectorRegistry()
    multiprocess.MultiProcessCollector(mp_registry, path=str(tmp_path))
    assert (
        mp_registry.get_sample_value(
            "litellm_callback_execution_seconds_count",
            {"callback_name": "callbacks.shared", "hook": "async_pre_call_hook", "execution_path": "request_path"},
        )
        == 2.0
    )
    assert (
        mp_registry.get_sample_value(
            "litellm_callback_execution_seconds_count",
            {
                "callback_name": "callbacks.shared",
                "hook": "async_log_success_event",
                "execution_path": "background",
            },
        )
        == 2.0
    )
    rendered: Final = generate_latest(mp_registry).decode()
    assert 'litellm_callback_execution_seconds_count{callback_name="callbacks.shared"' in rendered
