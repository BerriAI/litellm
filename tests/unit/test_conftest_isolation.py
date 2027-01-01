import asyncio
import concurrent.futures
import json
import os
import sys
import time
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from threading import Event, Thread
from typing import Final, Literal

import pytest

import litellm
from litellm import Router
from litellm.caching.caching import DualCache
from litellm.litellm_core_utils.get_model_cost_map import (
    GetModelCostMap,
    ModelCostMapReloaded,
    install_model_cost_map,
    model_cost_inputs,
)
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER
from litellm.litellm_core_utils.thread_pool_executor import executor as sync_logging_executor
from litellm.llms.bedrock.base_aws_llm import BaseAWSLLM
from litellm.router_utils.pre_call_checks.prompt_caching_deployment_check import PromptCachingDeploymentCheck
from tests.unit import conftest as unit_harness

CANARY_MODEL = "conftest-isolation-canary-model"
KNOWN_LOGGERS: Final = litellm._known_custom_logger_compatible_callbacks
KNOWN_LOGGER_ENTRIES: Final = tuple(KNOWN_LOGGERS)


@dataclass(slots=True)
class _LoggingOwner:
    current: str = "original-test"
    delivered: tuple[str, ...] = ()

    async def deliver(self) -> None:
        self.delivered = (*self.delivered, self.current)


class _SyncLoggingHeldUntilAwaited:
    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.delivered: Final = Event()
        self._awaited: Final = Event()
        self._submitted: Final = Event()
        self._held: tuple[concurrent.futures.Future[None], ...] = ()
        wait: Final = concurrent.futures.wait

        def awaited_wait(fs: Iterable[concurrent.futures.Future[object]], timeout: float | None = None) -> object:
            awaited: Final = tuple(fs)
            if any(held in awaited for held in self._held):
                self._awaited.set()
            return wait(awaited, timeout=timeout)

        monkeypatch.setattr(concurrent.futures, "wait", awaited_wait)

    def submit(self) -> None:
        self._held = (*self._held, sync_logging_executor.submit(self._deliver))
        self._submitted.set()

    def _deliver(self) -> None:
        _ = self._submitted.wait()
        _ = self._awaited.wait()
        self.delivered.set()

    def release(self) -> None:
        self._awaited.set()


def test_sync_logging_still_running_when_a_test_ends_finishes_before_the_next_test_starts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    logging: Final = _SyncLoggingHeldUntilAwaited(monkeypatch)
    logging.submit()
    try:
        unit_harness._flush_completed_test_logging()

        assert logging.delivered.is_set(), "the test ended with its sync success logging still queued"
    finally:
        logging.release()


def test_sync_logging_submitted_by_queued_async_logging_finishes_before_the_next_test_starts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    logging: Final = _SyncLoggingHeldUntilAwaited(monkeypatch)
    loop: Final = asyncio.new_event_loop()

    async def submit_sync_logging() -> None:
        logging.submit()

    async def enqueue() -> None:
        GLOBAL_LOGGING_WORKER._ensure_queue()
        GLOBAL_LOGGING_WORKER.enqueue(submit_sync_logging())

    loop.run_until_complete(enqueue())
    try:
        unit_harness._flush_completed_test_logging()

        assert logging.delivered.is_set(), "the test ended with sync logging its queued async logging submitted"
    finally:
        logging.release()
        loop.run_until_complete(GLOBAL_LOGGING_WORKER.stop())
        loop.close()


@pytest.mark.parametrize("loop_state", ("stopped", "running", "closed"))
def test_queued_logging_finishes_under_its_original_owner(loop_state: Literal["stopped", "running", "closed"]) -> None:
    owner: Final = _LoggingOwner()
    loop: Final = asyncio.new_event_loop()

    async def enqueue() -> None:
        GLOBAL_LOGGING_WORKER._ensure_queue()
        GLOBAL_LOGGING_WORKER.enqueue(owner.deliver())

    thread: Final = Thread(target=loop.run_forever) if loop_state == "running" else None
    if thread is not None:
        thread.start()
        asyncio.run_coroutine_threadsafe(enqueue(), loop).result()
    else:
        loop.run_until_complete(enqueue())
    if loop_state == "closed":
        loop.close()
    try:
        unit_harness._flush_completed_test_logging()
        owner.current = "next-test"
        assert owner.delivered == ("original-test",)
    finally:
        if thread is not None:
            asyncio.run_coroutine_threadsafe(GLOBAL_LOGGING_WORKER.stop(), loop).result()
            loop.call_soon_threadsafe(loop.stop)
            thread.join()
        elif not loop.is_closed():
            loop.run_until_complete(GLOBAL_LOGGING_WORKER.stop())
        if not loop.is_closed():
            loop.close()


def test_dequeued_logging_finishes_under_its_original_owner() -> None:
    owner: Final = _LoggingOwner()

    async def enqueue() -> None:
        GLOBAL_LOGGING_WORKER.ensure_initialized_and_enqueue(owner.deliver())

    asyncio.run(enqueue())
    assert GLOBAL_LOGGING_WORKER._queue is not None
    assert GLOBAL_LOGGING_WORKER._queue.empty()
    assert owner.delivered == ()
    unit_harness._flush_completed_test_logging()
    owner.current = "next-test"
    assert owner.delivered == ("original-test",)


class _CanaryRouterHolder:
    router: Router | None = None


def test_register_model_ledger_entry_is_scoped_to_this_test():
    litellm.register_model({CANARY_MODEL: {"litellm_provider": "openai", "input_cost_per_token": 0.001}})
    assert CANARY_MODEL in model_cost_inputs.registered_keys()


def test_register_model_ledger_entry_was_rolled_back():
    assert CANARY_MODEL not in model_cost_inputs.registered_keys()


def test_register_model_catalog_writes_are_scoped_to_this_test():
    litellm.register_model(
        {
            CANARY_MODEL: {"litellm_provider": "openai", "mode": "chat", "input_cost_per_token": 0.001},
            "collection-isolation-ledger": {"input_cost_per_token": 0.5},
        }
    )
    assert CANARY_MODEL in litellm.model_cost
    assert CANARY_MODEL in litellm.open_ai_chat_completion_models
    assert CANARY_MODEL in litellm.models_by_provider["openai"]
    assert litellm.model_cost["collection-isolation-ledger"]["input_cost_per_token"] == 0.5


def test_register_model_catalog_writes_were_rolled_back():
    assert CANARY_MODEL not in litellm.model_cost
    assert CANARY_MODEL not in litellm.open_ai_chat_completion_models
    assert CANARY_MODEL not in litellm.models_by_provider["openai"]
    assert litellm.model_cost["collection-isolation-ledger"]["input_cost_per_token"] == 0.001


def test_live_router_membership_is_scoped_to_this_test():
    _CanaryRouterHolder.router = Router(
        model_list=[
            {
                "model_name": "conftest-isolation-canary-router",
                "litellm_params": {"model": "openai/conftest-isolation-canary-backend", "api_key": "sk-canary"},
            }
        ]
    )
    assert _CanaryRouterHolder.router._core._hosted in unit_harness.live_router_registries


def test_live_router_membership_was_rolled_back():
    assert _CanaryRouterHolder.router is not None
    assert _CanaryRouterHolder.router._core._hosted not in unit_harness.live_router_registries


def _prompt_caching_router() -> Router:
    return Router(model_list=[], optional_pre_call_checks=["prompt_caching"])


def _prompt_caching_check_is_listed() -> bool:
    return any(isinstance(callback, PromptCachingDeploymentCheck) for callback in litellm.callbacks)


@pytest.fixture(scope="module")
def router_outliving_its_test() -> Iterator[Router]:
    router: Final = _prompt_caching_router()
    yield router
    router.retire()


@pytest.mark.usefixtures("router_outliving_its_test")
def test_a_router_kept_alive_by_an_earlier_test_does_not_keep_a_pre_call_check_listed() -> None:
    router: Final = _prompt_caching_router()
    assert _prompt_caching_check_is_listed()

    router.set_optional_pre_call_checks([])

    assert not _prompt_caching_check_is_listed()


def test_known_logger_wipe_is_scoped_to_this_test():
    litellm._known_custom_logger_compatible_callbacks.clear()
    litellm._known_custom_logger_compatible_callbacks = []
    assert not KNOWN_LOGGERS


def test_known_logger_wipe_was_rolled_back():
    assert litellm._known_custom_logger_compatible_callbacks is KNOWN_LOGGERS
    assert tuple(KNOWN_LOGGERS) == KNOWN_LOGGER_ENTRIES


def test_aws_cache_reset_sees_new_handlers_and_replaced_caches(monkeypatch: pytest.MonkeyPatch) -> None:
    module: Final = unit_harness.importlib.import_module("litellm.files.main")
    handler: Final = BaseAWSLLM()
    first_cache: Final = DualCache()
    handler.iam_cache = first_cache
    monkeypatch.setattr(module, "unit_reset_canary", handler, raising=False)
    first_cache.set_cache("unit-reset-key", "first-secret")
    unit_harness._reset_aws_auth_caches()
    assert first_cache.get_cache("unit-reset-key") is None
    second_cache: Final = DualCache()
    handler.iam_cache = second_cache
    second_cache.set_cache("unit-reset-key", "second-secret")
    unit_harness._reset_aws_auth_caches()
    assert second_cache.get_cache("unit-reset-key") is None


def test_aws_cache_reset_sees_a_replaced_module(monkeypatch: pytest.MonkeyPatch) -> None:
    name: Final = "litellm.files.main"
    original_module: Final = unit_harness.importlib.import_module(name)
    package: Final = unit_harness.importlib.import_module("litellm.files")
    monkeypatch.delitem(sys.modules, name)
    monkeypatch.setattr(package, "main", original_module)
    module: Final = unit_harness.importlib.import_module(name)
    handler: Final = BaseAWSLLM()
    cache: Final = DualCache()
    handler.iam_cache = cache
    monkeypatch.setattr(module, "unit_reset_canary", handler, raising=False)
    cache.set_cache("unit-reset-key", "module-secret")
    unit_harness._reset_aws_auth_caches()
    assert cache.get_cache("unit-reset-key") is None


@pytest.fixture(scope="module", autouse=True)
def registered_collection_models() -> Iterator[None]:
    original_inputs: Final = model_cost_inputs.snapshot()
    original_routers: Final = frozenset(unit_harness.live_router_registries)
    litellm.register_model(
        {"collection-isolation-ledger": {"litellm_provider": "openai", "input_cost_per_token": 0.001}}
    )
    collection_router: Final = Router(
        model_list=[
            {
                "model_name": "collection-isolation-router",
                "litellm_params": {"model": "openai/collection-isolation-backend", "api_key": "sk-canary"},
            }
        ]
    )
    yield
    model_cost_inputs.restore(original_inputs)
    unit_harness.live_router_registries.discard(collection_router._core._hosted)
    unit_harness.live_router_registries.update(original_routers)


@pytest.fixture
def los_angeles_host(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("TZ", "America/Los_Angeles")
    time.tzset()
    yield
    monkeypatch.undo()
    time.tzset()


@pytest.mark.skipif(not hasattr(time, "tzset"), reason="switching the process timezone needs time.tzset()")
def test_the_session_clock_reads_utc() -> None:
    assert (os.environ.get("TZ"), time.timezone, time.localtime(0).tm_gmtoff) == ("UTC", 0, 0)


@pytest.mark.skipif(not hasattr(time, "tzset"), reason="switching the process timezone needs time.tzset()")
def test_a_host_in_another_time_zone_still_runs_unit_tests_in_utc(los_angeles_host: None) -> None:
    unit_harness.run_in_utc()
    assert (time.timezone, time.localtime(0).tm_gmtoff) == (0, 0)


def test_the_utc_pin_still_sets_tz_on_a_host_without_tzset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delattr(time, "tzset", raising=False)
    monkeypatch.delenv("TZ")
    unit_harness.run_in_utc()
    assert os.environ.get("TZ") == "UTC"


def test_collection_model_metadata_is_not_replayed_into_a_test_catalog(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "model_cost", litellm.model_cost)
    catalog: Final = {
        **GetModelCostMap.load_local_model_cost_map(),
        "unit-test-catalog-model": {"litellm_provider": "openai", "input_cost_per_token": 0.001},
    }
    assert isinstance(install_model_cost_map(json.dumps(catalog).encode()), ModelCostMapReloaded)
    assert "collection-isolation-ledger" not in litellm.model_cost
    assert "collection-isolation-router" not in litellm.model_cost
    assert "unit-test-catalog-model" in litellm.model_cost
