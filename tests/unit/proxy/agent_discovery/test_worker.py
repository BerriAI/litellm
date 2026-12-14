import subprocess
from typing import Final
from unittest.mock import Mock, patch

import pytest

from litellm.proxy.agent_discovery import deadline
from litellm.proxy.agent_discovery.cloud import Retryable, Throttled
from litellm.proxy.agent_discovery.worker import Batch


def test_claim_finishing_outside_budget_does_not_start_provider_call() -> None:
    store: Final = Mock()
    provider: Final = Mock(side_effect=AssertionError("provider started after the deadline"))

    with patch("litellm.proxy.agent_discovery.worker.time") as clock:
        clock.monotonic.side_effect = [0, 11.5, 13]
        assert Batch(store, provider)._run_once() == "SUCCEEDED"
    store.defer.assert_called_once_with(store.claim.return_value)
    store.fail.assert_not_called()


@pytest.mark.parametrize(
    ("error", "kind", "seconds", "shared"),
    [
        (OSError(), "unavailable", 6, False),
        (TimeoutError(), "unavailable", 6, False),
        (Retryable("30"), "unavailable", 30, True),
        (Throttled("90"), "throttled", 90, True),
    ],
)
def test_only_provider_responses_share_retry_deadlines(error: OSError, kind: str, seconds: int, shared: bool) -> None:
    store: Final = Mock()
    claim: Final = Mock(failures=0)
    store.claim.side_effect = [claim, None]
    with patch("litellm.proxy.agent_discovery.worker.random.randint", return_value=6):
        assert Batch(store, Mock(side_effect=error))._run_once() == "SUCCEEDED"
    store.fail.assert_called_once_with(claim, kind, seconds, shared=shared)


@pytest.mark.parametrize(("code", "kind"), [(4, "throttled"), (5, "unavailable")])
@pytest.mark.parametrize("resumed", [7.999, 8.0, 8.001])
def test_completed_provider_delay_survives_late_wakeup(code: int, kind: str, resumed: float) -> None:
    store: Final = Mock()
    claim: Final = Mock(failures=0, cursor=None)
    claim.source.model_dump.return_value = {}
    store.claim.side_effect = [claim, None]
    child: Final = Mock(returncode=code)
    child.communicate.return_value = (b"90", None)
    with (
        patch.object(deadline, "time") as clock,
        patch.object(deadline, "subprocess") as process,
        patch("litellm.proxy.agent_discovery.worker.random.randint", return_value=6),
    ):
        process.Popen.return_value = child
        clock.monotonic.side_effect = [0, 0, resumed]
        assert Batch(store, deadline._Reader().fetch)._run_once() == "SUCCEEDED"
    child.communicate.assert_called_once_with(b"[{}, null]", timeout=8)
    store.fail.assert_called_once_with(claim, kind, 90, shared=True)
    store.commit.assert_not_called()


def test_completed_late_page_is_still_rejected() -> None:
    child: Final = Mock(returncode=0)
    child.communicate.return_value = (b'{"agents": []}', None)
    with patch.object(deadline, "time") as clock:
        clock.monotonic.side_effect = [0, 8]
        with pytest.raises(TimeoutError, match="page deadline"):
            deadline._receive(child, b"request", 8)
    child.communicate.assert_called_once_with(b"request", timeout=8)


@pytest.mark.parametrize(("code", "failure"), [(4, Throttled), (5, Retryable)])
@pytest.mark.parametrize(("copied", "pending"), [(None, b"90"), (b"90", b""), (b"9", b"0")])
def test_deadline_during_pipe_delivery_preserves_completed_retry(
    code: int, failure: type[Retryable], copied: bytes | None, pending: bytes
) -> None:
    child: Final = Mock(returncode=code)
    child.stdout.closed = False
    child.stdout.read.return_value = pending
    child.communicate.side_effect = subprocess.TimeoutExpired("reader", 8, output=copied)
    with patch.object(deadline, "os") as system, patch.object(deadline, "time") as clock:
        system.name = "posix"
        clock.monotonic.return_value = 0
        with pytest.raises(failure) as result:
            deadline._receive(child, b"request", 8)
    assert result.value.retry_after == 90
    child.stdout.close.assert_called_once()
    child.stdin.close.assert_called_once()


def test_reader_killed_at_the_deadline_does_not_publish_partial_output() -> None:
    child: Final = Mock(returncode=-9)
    child.communicate.side_effect = subprocess.TimeoutExpired("reader", 8, output=b"90")
    with patch.object(deadline, "os") as system, patch.object(deadline, "time") as clock:
        system.name = "posix"
        clock.monotonic.return_value = 0
        with pytest.raises(TimeoutError, match="page deadline"):
            deadline._receive(child, b"request", 8)
    child.stdout.read.assert_not_called()
    child.stdout.close.assert_called_once()
    child.stdin.close.assert_called_once()


@pytest.mark.parametrize("code", [4, 5])
def test_missing_retry_delay_cannot_publish_a_shared_cooldown(code: int) -> None:
    store: Final = Mock()
    claim: Final = Mock(failures=0, cursor=None)
    claim.source.model_dump.return_value = {}
    store.claim.side_effect = [claim, None]
    child: Final = Mock(returncode=code)
    child.communicate.return_value = (b"", None)
    with (
        patch.object(deadline.subprocess, "Popen", return_value=child),
        patch("litellm.proxy.agent_discovery.worker.random.randint", return_value=6),
    ):
        assert Batch(store, deadline._Reader().fetch)._run_once() == "SUCCEEDED"
    store.fail.assert_called_once_with(claim, "unavailable", 6, shared=False)
    store.commit.assert_not_called()
