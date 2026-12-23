import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Final

from integration._support.client import eventually

_EVENTS: Final = 2000

_FILL_STUCK_STDOUT_THEN_EXIT: Final = f"""
import asyncio, json, sys
from datetime import datetime, timezone
import litellm
from litellm.proxy._types import LiteLLM_AuditLogs, LitellmTableNames
from litellm.proxy.management_helpers.audit_logs import _dispatch_audit_log_to_callbacks, drain_audit_tasks

litellm.audit_log_callbacks = ["stdout"]


async def main():
    for i in range({_EVENTS}):
        await _dispatch_audit_log_to_callbacks(
            LiteLLM_AuditLogs(
                id=f"audit-{{i}}",
                updated_at=datetime(2026, 3, 9, tzinfo=timezone.utc),
                changed_by="user-123",
                changed_by_api_key="hashed-token-1",
                action="updated",
                table_name=LitellmTableNames.KEY_TABLE_NAME,
                object_id="key-789",
                updated_values=json.dumps({{"note": "x" * 2000}}),
                before_value=None,
            )
        )
    await drain_audit_tasks()


asyncio.run(main())
print("event loop finished", file=sys.stderr, flush=True)
"""


def test_stdout_audit_callback_lets_the_process_exit_while_stdout_is_not_read(tmp_path: Path):
    stderr_path: Final = tmp_path / "stderr.txt"
    unread, stdout = os.pipe()
    try:
        with stderr_path.open("w") as stderr:
            child: Final = subprocess.run(
                [sys.executable, "-I", "-c", _FILL_STUCK_STDOUT_THEN_EXIT],
                stdout=stdout,
                stderr=stderr,
                env={**os.environ, "LITELLM_LOCAL_MODEL_COST_MAP": "True"},
                timeout=60,
            )
        os.close(stdout)
        with os.fdopen(unread) as reader:
            printed: Final = reader.read().splitlines()
    except subprocess.TimeoutExpired as error:
        raise AssertionError(
            f"process did not exit with {_EVENTS} audit lines stuck on stdout: {stderr_path.read_text()}"
        ) from error

    assert child.returncode == 0, f"exit code {child.returncode}: {stderr_path.read_text()}"
    assert "event loop finished" in stderr_path.read_text(), stderr_path.read_text()
    assert 0 < len(printed) < _EVENTS, f"{len(printed)} lines printed before exit"
    assert json.loads(printed[0])["id"] == "audit-0"


_OVERFLOW_A_STUCK_SHARED_PIPE_THEN_EXIT: Final = """
import sys
from pathlib import Path
from litellm.proxy.management_helpers.audit_logs import _STDOUT_AUDIT_LOG_QUEUE_SIZE, _STDOUT_AUDIT_LOG_WRITER

for i in range(_STDOUT_AUDIT_LOG_QUEUE_SIZE + 2000):
    _STDOUT_AUDIT_LOG_WRITER.submit("x" * 2000 + "\\n", f"audit-{i}")
Path(sys.argv[1]).write_text("submitted")
"""


def test_stdout_audit_callback_lets_the_process_exit_when_stderr_shares_the_stuck_stdout_pipe(tmp_path: Path):
    marker: Final = tmp_path / "marker.txt"
    unread, shared = os.pipe()
    try:
        child: Final = subprocess.run(
            [sys.executable, "-I", "-c", _OVERFLOW_A_STUCK_SHARED_PIPE_THEN_EXIT, str(marker)],
            stdout=shared,
            stderr=shared,
            env={**os.environ, "LITELLM_LOCAL_MODEL_COST_MAP": "True", "LITELLM_LOG": "WARNING"},
            timeout=60,
        )
    except subprocess.TimeoutExpired as error:
        raise AssertionError(
            f"process did not exit with stdout and stderr on one stuck pipe, marker: {marker.exists()}"
        ) from error
    finally:
        os.close(shared)
        os.close(unread)

    assert (child.returncode, marker.read_text()) == (0, "submitted")


_LINE_FILLING_ONE_PIPE_PAGE: Final = 3987

_LOG_DROPS_TO_A_REFILLED_SHARED_PIPE_THEN_EXIT: Final = f"""
import sys, time
from pathlib import Path
from litellm.proxy.management_helpers.audit_logs import _STDOUT_AUDIT_LOG_QUEUE_SIZE, _STDOUT_AUDIT_LOG_WRITER

for i in range(_STDOUT_AUDIT_LOG_QUEUE_SIZE + 2000):
    _STDOUT_AUDIT_LOG_WRITER.submit("x" * {_LINE_FILLING_ONE_PIPE_PAGE - 1} + "\\n", f"audit-{{i}}")
Path(sys.argv[1]).write_text("submitted")
sys.stdin.read()
deadline = time.monotonic() + 30
while _STDOUT_AUDIT_LOG_WRITER._dropped and time.monotonic() < deadline:
    time.sleep(0.01)
Path(sys.argv[1]).write_text("drops claimed" if not _STDOUT_AUDIT_LOG_WRITER._dropped else "drops pending")
"""


def test_stdout_audit_callback_lets_the_process_exit_when_the_drop_warning_hits_a_refilled_shared_pipe(
    tmp_path: Path,
):
    marker: Final = tmp_path / "marker.txt"
    unread, shared = os.pipe()
    child: Final = subprocess.Popen(
        [sys.executable, "-I", "-c", _LOG_DROPS_TO_A_REFILLED_SHARED_PIPE_THEN_EXIT, str(marker)],
        stdin=subprocess.PIPE,
        stdout=shared,
        stderr=shared,
        env={**os.environ, "LITELLM_LOCAL_MODEL_COST_MAP": "True", "LITELLM_LOG": "WARNING"},
    )
    os.close(shared)
    try:
        submitted: Final = eventually(
            lambda: marker.read_text() if marker.exists() else "",
            lambda text: text == "submitted",
            seconds=60,
            return_last_on_timeout=True,
        )
        assert submitted == "submitted", f"child did not finish submitting, marker: {submitted!r}"
        freed = 0
        while freed < _LINE_FILLING_ONE_PIPE_PAGE:
            freed += len(os.read(unread, _LINE_FILLING_ONE_PIPE_PAGE - freed))
        assert child.stdin is not None
        child.stdin.close()
        try:
            returncode: Final = child.wait(timeout=60)
        except subprocess.TimeoutExpired as error:
            raise AssertionError(
                f"process did not exit after its drop warning met a refilled shared pipe, marker: {marker.read_text()}"
            ) from error
    finally:
        child.kill()  # test-quality-ok: a plain child interpreter, not a proxy worker, killed only so a hang cannot leak it
        os.close(unread)

    assert (returncode, marker.read_text()) == (0, "drops claimed")


_PRINT_EVERY_EVENT_THEN_EXIT: Final = f"""
import asyncio, json
from datetime import datetime, timezone
from litellm.proxy._types import LiteLLM_AuditLogs, LitellmTableNames
from litellm.proxy.management_helpers.audit_logs import _build_audit_log_payload, _StdoutAuditLogger


async def main():
    logger = _StdoutAuditLogger()
    for i in range({_EVENTS}):
        await logger.async_log_audit_log_event(
            _build_audit_log_payload(
                LiteLLM_AuditLogs(
                    id=f"audit-{{i}}",
                    updated_at=datetime(2026, 3, 9, tzinfo=timezone.utc),
                    changed_by="user-123",
                    changed_by_api_key="hashed-token-1",
                    action="updated",
                    table_name=LitellmTableNames.KEY_TABLE_NAME,
                    object_id="key-789",
                    updated_values=json.dumps({{"note": "x" * 2000}}),
                    before_value=None,
                )
            )
        )


asyncio.run(main())
"""


def test_stdout_audit_callback_prints_every_queued_event_before_a_normal_exit():
    child: Final = subprocess.run(
        [sys.executable, "-I", "-c", _PRINT_EVERY_EVENT_THEN_EXIT],
        capture_output=True,
        env={**os.environ, "LITELLM_LOCAL_MODEL_COST_MAP": "True"},
        timeout=60,
    )

    printed: Final = [json.loads(line)["id"] for line in child.stdout.decode().splitlines() if line.startswith("{")]
    assert (child.returncode, printed) == (0, [f"audit-{i}" for i in range(_EVENTS)]), child.stderr.decode()[-2000:]
