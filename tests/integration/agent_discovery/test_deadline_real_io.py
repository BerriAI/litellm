import os
import subprocess
import sys
import time
from unittest.mock import patch

import pytest

from litellm.proxy.agent_discovery import deadline
from litellm.proxy.agent_discovery.cloud import Retryable, Throttled


@pytest.mark.skipif(os.name != "posix", reason="The discovery reader uses POSIX process groups")
@pytest.mark.parametrize(("code", "failure"), [(4, Throttled), (5, Retryable)])
def test_retry_delay_survives_exit_timeout_after_stdout_eof(code: int, failure: type[Retryable]) -> None:
    class LateExit(subprocess.Popen[bytes]):
        def wait(self, timeout: float | None = None) -> int:
            if self.returncode is None:
                assert timeout is not None
                assert self.stdout is not None and self.stdout.closed
                super().wait(timeout=5)
                raise subprocess.TimeoutExpired(self.args, timeout)
            return self.returncode

    with (
        LateExit(
            [sys.executable, "-c", f"import sys; sys.stdin.buffer.read(); sys.stdout.write('10'); sys.exit({code})"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            start_new_session=True,
        ) as child,
        patch("os.killpg", side_effect=ProcessLookupError),
        pytest.raises(failure) as result,
    ):
        deadline._receive(child, b"request", time.monotonic() + 5)
    assert result.value.retry_after == 10
