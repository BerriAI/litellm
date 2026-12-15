import os
from pathlib import Path
from typing import Final

from tests.test_litellm_rust.support.child_interpreter import run_child_interpreter

_EXITS_RIGHT_AFTER_ACOMPLETION: Final = """
import asyncio

import litellm
from litellm.integrations.custom_logger import CustomLogger


def record(line):
    with open(LOG, "a") as out:
        out.write(line + " ")


class ReadsBeforeMasking(CustomLogger):
    def reads_messages_before_masking(self, call_type):
        return True


class SyncRecorder(CustomLogger):
    def log_success_event(self, kwargs, response_obj, start_time, end_time):
        record("sync")


class AsyncRecorder(CustomLogger):
    async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
        record("async")


litellm.success_callback = [SyncRecorder()]
litellm.callbacks = [ReadsBeforeMasking(), AsyncRecorder()]
asyncio.run(
    litellm.acompletion(model="gpt-4o-mini", messages=[{"role": "user", "content": "hi"}], mock_response="hello")
)
"""


def test_a_script_that_exits_right_after_an_async_call_still_logs_it_to_sync_and_async_callbacks(
    tmp_path: Path,
) -> None:
    log: Final = tmp_path / "logged.txt"
    log.touch()
    completed: Final = run_child_interpreter(f"LOG = {str(log)!r}\n" + _EXITS_RIGHT_AFTER_ACOMPLETION, timeout=120)

    assert completed.returncode == 0, completed.stderr
    assert sorted(log.read_text().split()) == ["async", "sync"], completed.stderr


_EXITS_RIGHT_AFTER_CONCURRENT_ACOMPLETIONS: Final = """
import asyncio

import litellm
from litellm.integrations.custom_logger import CustomLogger


def record(line):
    with open(LOG, "a") as out:
        out.write(line + " ")


class ReadsBeforeMasking(CustomLogger):
    def reads_messages_before_masking(self, call_type):
        return True


class SyncRecorder(CustomLogger):
    def log_success_event(self, kwargs, response_obj, start_time, end_time):
        record("sync")


async def main():
    litellm.success_callback = [SyncRecorder()]
    litellm.callbacks = [ReadsBeforeMasking()]
    await asyncio.gather(
        *(
            litellm.acompletion(model="gpt-4o-mini", messages=[{"role": "user", "content": "hi"}], mock_response="hello")
            for _ in range(8)
        )
    )


asyncio.run(main())
"""


def test_a_script_that_exits_right_after_concurrent_async_calls_logs_each_to_sync_callbacks(tmp_path: Path) -> None:
    log: Final = tmp_path / "logged.txt"
    log.touch()
    completed: Final = run_child_interpreter(
        f"LOG = {str(log)!r}\n" + _EXITS_RIGHT_AFTER_CONCURRENT_ACOMPLETIONS, timeout=120
    )

    assert completed.returncode == 0, completed.stderr
    assert log.read_text().split() == ["sync"] * 8, completed.stderr


_SHUTS_DOWN_WITH_ASYNC_LOGS_QUEUED: Final = """
import asyncio

import litellm
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.logging_worker import GLOBAL_LOGGING_WORKER


def record(line):
    with open(LOG, "a") as out:
        out.write(line + " ")


class ReadsBeforeMasking(CustomLogger):
    def reads_messages_before_masking(self, call_type):
        return True


class SyncRecorder(CustomLogger):
    def log_success_event(self, kwargs, response_obj, start_time, end_time):
        record("sync")


async def main():
    stuck = asyncio.Event()

    class StuckAsyncLogger(CustomLogger):
        async def async_log_success_event(self, kwargs, response_obj, start_time, end_time):
            stuck.set()
            await asyncio.Event().wait()

    litellm.success_callback = [SyncRecorder()]
    litellm.callbacks = [ReadsBeforeMasking(), StuckAsyncLogger()]
    for _ in range(2):
        await litellm.acompletion(
            model="gpt-4o-mini", messages=[{"role": "user", "content": "hi"}], mock_response="hello"
        )
    await asyncio.wait_for(stuck.wait(), timeout=60)
    await asyncio.sleep(0)
    await GLOBAL_LOGGING_WORKER.stop(discard_pending=True)


asyncio.run(main())
"""


def test_sync_callbacks_still_log_calls_whose_queued_async_logging_is_discarded_at_shutdown(tmp_path: Path) -> None:
    log: Final = tmp_path / "logged.txt"
    log.touch()
    completed: Final = run_child_interpreter(
        f"LOG = {str(log)!r}\n" + _SHUTS_DOWN_WITH_ASYNC_LOGS_QUEUED,
        env={**os.environ, "LOGGING_WORKER_CONCURRENCY": "1"},
        timeout=120,
    )

    assert completed.returncode == 0, completed.stderr
    assert log.read_text().split() == ["sync", "sync"], completed.stderr
