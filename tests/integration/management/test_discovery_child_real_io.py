"""Real child pipes and OS limits, without a network or cloud identity."""

import asyncio
import signal
import sys
from asyncio.subprocess import PIPE
from collections.abc import Callable
from pathlib import Path
from typing import Final

import pytest

from litellm.proxy.agent_discovery.contracts import Source
from litellm.proxy.agent_discovery.supervisor import Dispatch, Outcome, run, supervise
from tests.integration._support.process import kill_stray_process

pytestmark: Final = pytest.mark.asyncio
SOURCE: Final = Source(
    name="Finance", identity_ref="qa", provider="aws_agentcore", account="123456789012", region="us-east-1"
)


async def child(program: str):
    return await asyncio.create_subprocess_exec(
        sys.executable,
        "-I",
        "-c",
        "import sys, signal, time, resource\nsys.stdin.readline()\nsys.stdin.readline()\n" + program,
        stdin=PIPE,
        stdout=PIPE,
        env={},
        limit=2 * 1024 * 1024,
        close_fds=True,
    )


@pytest.mark.parametrize(
    "program,expected",
    [
        ("print('throttled 90')", Outcome("throttled", wait=90)),
        ("print('throttled 999999999999')", Outcome("throttled", wait=999_999_999_999)),
        ("print('transient 1000000000000')", Outcome("invalid", receipt=False)),
        ("print('throttled')", Outcome("invalid", receipt=False)),
        ("print('throttled ')", Outcome("invalid", receipt=False)),
        ("print('throttled\\t90')", Outcome("invalid", receipt=False)),
        ("print('not-json')", Outcome("invalid", receipt=False)),
        ("print('throttled -1')", Outcome("invalid", receipt=False)),
        ("print('throttled 3 stray')", Outcome("invalid", receipt=False)),
        ("print('transient  3')", Outcome("invalid", receipt=False)),
        (
            "print('continue', flush=True)\nassert input() == 'go'\nprint('throttled ')",
            Outcome("invalid", receipt=False),
        ),
        (
            "print('continue', flush=True)\nassert input() == 'go'\nprint('throttled\\t90')",
            Outcome("invalid", receipt=False),
        ),
        (
            "print('continue', flush=True)\nassert input() == 'go'\nprint('not-json')",
            Outcome("invalid", receipt=False),
        ),
        (
            "print('continue', flush=True)\nassert input() == 'go'\nprint('throttled 3 stray')",
            Outcome("invalid", receipt=False),
        ),
        ("print('scope')", Outcome("scope")),
        ("print('timeout')", Outcome("timeout", receipt=False)),
        ("print('transient')", Outcome("transient", receipt=False)),
        ("print('denied')", Outcome("denied")),
        ("print('transient 45')", Outcome("transient", wait=45)),
        ("print('x' * (6*1024*1024))", Outcome("limit", receipt=False)),
        ("sys.exit(1)", Outcome("crash", receipt=False)),
        ("sys.stdout.write('{}')", Outcome("crash", receipt=False)),
        ("print('{\\\"agents\\\":[]}')", Outcome(None, ())),
        ("data=bytearray(260*1024*1024)\ntime.sleep(60)", Outcome("limit", receipt=False)),
        ("resource.setrlimit(resource.RLIMIT_CPU,(1,2))\nwhile True: pass", Outcome("limit", receipt=False)),
    ],
)
async def test_terminal_outcome_requires_a_reaped_child(program: str, expected: Outcome):
    process: Final = await child(program)
    outcome: Final = await asyncio.wait_for(supervise(process, SOURCE), 12)
    assert outcome == expected
    assert process.returncode is not None


@pytest.mark.parametrize(
    "reply,expected",
    [("throttled 900", Outcome("throttled", wait=900)), ('{"agents":[]}', Outcome(None, ()))],
)
@pytest.mark.parametrize("commit", ["success", "cancel", "error"])
async def test_child_reply_before_dispatch_commit(reply: str, expected: Outcome, commit: str) -> None:
    process: Final = await child(f"""
print("continue", flush=True)
assert sys.stdin.readline().strip() == "go"
print({reply!r})
""")
    configured: Final = asyncio.Event()
    exited: Final = asyncio.Event()

    async def slow_commit(send: Callable[[], None]) -> bool:
        send()
        if not configured.is_set():
            configured.set()
            return True
        assert await asyncio.wait_for(process.wait(), 5) == 0
        exited.set()
        if commit == "error":
            raise OSError("commit acknowledgement lost")
        if commit == "cancel":
            await asyncio.Future()
        return True

    dispatch: Final = Dispatch(slow_commit)
    task: Final = asyncio.create_task(supervise(process, SOURCE, dispatch))
    await asyncio.wait_for(exited.wait(), 6)
    if commit == "success":
        assert await task == expected
        return
    if commit == "cancel":
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    else:
        with pytest.raises(OSError, match="acknowledgement lost"):
            await task
    assert dispatch.interrupted == (expected if expected.failure else Outcome("internal"))


async def test_stop_between_pages_prevents_continuation_and_releases_reservation() -> None:
    process: Final = await child("""
print('{"agents":[],"cursor":"another"}', flush=True)
if sys.stdin.readline():
    print("throttled 900")
""")
    sent: Final = asyncio.Event()

    async def stop_after_first_page(send: Callable[[], None]) -> bool:
        if sent.is_set():
            return False
        send()
        sent.set()
        return True

    dispatch: Final = Dispatch(stop_after_first_page)
    assert await supervise(process, SOURCE, dispatch) == Outcome("internal")
    assert dispatch.interrupted == Outcome("internal")
    assert process.returncode is not None


@pytest.mark.parametrize("token", ["x" * 2048, "x" * 2049, " fake", "a b", "a\t", "a\n"])
async def test_agentcore_only_sends_valid_continuations(token: str) -> None:
    process: Final = await child(f"""
import json
print(json.dumps({{"agents": [], "cursor": {token!r}}}), flush=True)
if json.loads(sys.stdin.readline()) == {token!r}:
    print(json.dumps({{"agents": []}}))
""")
    expected: Final = Outcome(None, ()) if len(token) == 2048 else Outcome("invalid")
    assert await supervise(process, SOURCE) == expected
    assert process.returncode is not None


async def test_repeated_cursor_after_empty_pages_aborts_scan() -> None:
    process: Final = await child("""
import json
for token in ["first", "second", "first"]:
    print(json.dumps({"agents": [], "cursor": token}), flush=True)
    sys.stdin.readline()
print(json.dumps({"agents": []}))
""")
    assert await supervise(process, SOURCE) == Outcome("invalid")
    assert process.returncode is not None


@pytest.mark.parametrize(
    "program,code,expected",
    [
        ("pass", 0, Outcome("internal")),
        ("sys.exit(42)", 42, Outcome("crash")),
        ("signal.raise_signal(signal.SIGXCPU)", -signal.SIGXCPU, Outcome("limit")),
    ],
)
async def test_exit_before_dispatch_releases_unused_reservation(program: str, code: int, expected: Outcome) -> None:
    process: Final = await asyncio.create_subprocess_exec(
        sys.executable, "-I", "-c", "import signal, sys\n" + program, stdin=PIPE, stdout=PIPE, env={}
    )
    assert await process.wait() == code
    assert await supervise(process, SOURCE) == expected


async def test_silent_child_ignores_graceful_stop():
    process: Final = await child("signal.signal(signal.SIGTERM, signal.SIG_IGN)\ntime.sleep(60)")
    outcome: Final = await asyncio.wait_for(supervise(process, SOURCE), 12)
    assert outcome == Outcome("timeout", receipt=False)
    assert process.returncode == -signal.SIGKILL


async def test_cancellation_during_grace_period_waits_for_reaping(tmp_path: Path):
    stopping: Final = tmp_path / "stopping"
    process: Final = await child(f"""
from pathlib import Path
signal.signal(signal.SIGTERM, lambda *_: Path({str(stopping)!r}).touch())
print('denied', flush=True)
time.sleep(60)
""")
    task: Final = asyncio.create_task(supervise(process, SOURCE))
    try:
        while not stopping.exists() and not task.done():
            await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert process.returncode == -signal.SIGKILL
    finally:
        if process.returncode is None:
            await asyncio.to_thread(kill_stray_process, process.pid)
        await process.wait()


@pytest.mark.parametrize("last_page,expected", [(1000, Outcome(None, ())), (1001, Outcome("limit"))])
async def test_terminal_page_at_the_limit(last_page: int, expected: Outcome):
    program: Final = f"""
import json
for page in range(1,{last_page}+1):
    if page>1 and not sys.stdin.readline():
        break
    print(json.dumps(dict(agents=[],cursor=None if page=={last_page} else str(page))),flush=True)
"""
    process: Final = await child(program)
    assert await supervise(process, SOURCE) == expected
    assert process.returncode is not None


async def test_duplicate_identity_across_pages_rejects_whole_result():
    process: Final = await child("""
import json
agent=dict(name="Billing",external_id="same")
print(json.dumps(dict(agents=[agent],cursor="more")),flush=True)
sys.stdin.readline()
print(json.dumps(dict(agents=[agent])))
""")
    assert await supervise(process, SOURCE) == Outcome("invalid")


async def test_repeated_cancellation_at_launch_waits_for_reaping(monkeypatch: pytest.MonkeyPatch):
    process: Final = await child("time.sleep(60)")
    launched: Final = asyncio.Event()
    release: Final = asyncio.Event()

    async def delayed_handle(
        *args: str, env: object, stdin: int, stdout: int, stderr: int, limit: int, close_fds: bool
    ):
        launched.set()
        await release.wait()
        return process

    monkeypatch.setattr(asyncio, "create_subprocess_exec", delayed_handle)
    task: Final = asyncio.create_task(run(SOURCE, {}))
    try:
        await asyncio.wait_for(launched.wait(), 5)
        task.cancel()
        await asyncio.sleep(0)
        task.cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert process.returncode is not None
    finally:
        release.set()
        if process.returncode is None:
            await asyncio.to_thread(kill_stray_process, process.pid)
        await process.wait()


async def test_failed_exec_releases_unused_provider_reservation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(sys, "executable", str(tmp_path / "missing-python"))
    assert await run(SOURCE, {}) == Outcome("internal", receipt=True)
