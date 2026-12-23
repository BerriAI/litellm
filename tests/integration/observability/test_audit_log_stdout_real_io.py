import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Final

_EVENTS: Final = 200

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
    """Python may abort at shutdown when the stuck writer holds the stdout lock, so only the exit itself is asserted."""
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
        raise AssertionError(f"process did not exit with {_EVENTS} audit lines stuck on stdout: {stderr_path.read_text()}") from error

    assert "event loop finished" in stderr_path.read_text(), f"exit code {child.returncode}: {stderr_path.read_text()}"
    assert 0 < len(printed) < _EVENTS, f"{len(printed)} lines printed before exit"
    assert json.loads(printed[0])["id"] == "audit-0"
