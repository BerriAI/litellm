"""Real child pipes and OS limits, without a network or cloud identity."""

import asyncio
import os
import signal
import sys
from asyncio.subprocess import PIPE
from collections.abc import Callable
from pathlib import Path
from typing import Final

import pytest
import uvloop

from litellm.proxy.agent_discovery.contracts import DiscoverySource
from litellm.proxy.agent_discovery.scans import Failure
from litellm.proxy.agent_discovery.supervisor import Dispatch, Outcome, controls_available, run, supervise
from tests.integration._support.process import kill_stray_process

SOURCE: Final = DiscoverySource(
    name="Finance", identity_ref="qa", provider="aws_agentcore", account="123456789012", region="us-east-1"
)


# The real child refuses crash dumps. A dump handler can otherwise delay an exit by seconds.
NO_DUMP: Final = "import ctypes\nctypes.CDLL(None).prctl(4, 0, 0, 0, 0)\n"


async def child(program: str):
    return await asyncio.create_subprocess_exec(
        sys.executable,
        "-I",
        "-c",
        NO_DUMP + "import sys, signal, time, resource\nsys.stdin.readline()\nsys.stdin.readline()\n" + program,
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


@pytest.mark.parametrize("frame", ["not-json", "{}", '{"agents":[{}]}', "throttled", "throttled\t90"])
async def test_invalid_page_is_classified_at_the_pipe_boundary(frame: str) -> None:
    process: Final = await child(f"print({frame!r})")
    try:
        result: Final = await Dispatch().read_page(process, b"source\nnull\n", asyncio.get_running_loop().time() + 300)
        assert result == Outcome("invalid", receipt=False)
    finally:
        await asyncio.wait_for(process.wait(), 2)


async def test_largest_normalized_page_fits_the_production_pipe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from litellm.proxy.agent_discovery import supervisor
    from litellm.proxy.agent_discovery.contracts import Agent, Page

    agents: Final = tuple(
        Agent(external_id=f"{index:03}" + "\x01" * 509, name="a" + "\x01" * 511, version="\x01" * 256)
        for index in range(100)
    )
    payload: Final = Page(agents=agents).model_dump_json()
    assert len(payload.encode()) > 65536
    (tmp_path / "child.py").write_text(f"input()\ninput()\nprint({payload!r})")
    monkeypatch.setattr(supervisor, "__file__", str(tmp_path / "supervisor.py"))
    assert await run(SOURCE, {}) == Outcome(None, agents)


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        ("Throttled('90')", Outcome("throttled", wait=90)),
        ("Retryable('5')", Outcome("transient", wait=5)),
        ("PermissionError()", Outcome("denied")),
        ("ScopeMismatch()", Outcome("scope")),
        ("ValueError()", Outcome("invalid")),
        ("KeyError()", Outcome("invalid")),
        ("TimeoutError()", Outcome("timeout", receipt=False)),
        ("OSError()", Outcome("transient", receipt=False)),
    ],
)
async def test_real_child_reports_each_provider_failure(
    error: str, expected: Outcome, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.proxy.agent_discovery import supervisor

    package: Final = tmp_path / "agent_discovery"
    package.mkdir()
    for name in ("__init__", "child", "cloud", "contracts"):
        source_file: Final = Path(supervisor.__file__).with_name(name + ".py")
        (package / source_file.name).write_text(source_file.read_text() if source_file.exists() else "")
    with (package / "cloud.py").open("a") as cloud:
        cloud.write(f"\n\nclass Reader(Reader):\n    def read_page(self, cursor):\n        raise {error}\n")
    monkeypatch.setattr(supervisor, "__file__", str(package / "supervisor.py"))
    assert await run(SOURCE, {}) == expected


async def test_real_child_refuses_an_invalid_identity_without_calling_the_provider() -> None:
    foundry: Final = DiscoverySource(
        name="Finance", identity_ref="qa", provider="azure_foundry", account="finance", project="billing"
    )
    identity: Final = {"AZURE_TENANT_ID": "../tenant", "AZURE_CLIENT_ID": "stub", "AZURE_CLIENT_SECRET": "stub"}
    assert await run(foundry, identity) == Outcome("denied")


async def test_hidden_memory_counters_end_the_scan() -> None:
    from litellm.proxy.agent_discovery import supervisor
    from litellm.proxy.agent_discovery.supervisor import _terminate

    process: Final = await child("time.sleep(60)")
    try:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(supervisor, "Path", lambda _: Path("/proc/hidden/statm"))
            assert await asyncio.wait_for(supervisor._memory(process), 3) == "internal"
    finally:
        await _terminate(process)


async def test_partial_page_and_continuations_share_one_deadline() -> None:
    process: Final = await child("""
for _ in range(3):
    print("continue", flush=True)
    assert input() == "go"
    time.sleep(3)
print('{"agents":[]}')
""")
    assert await asyncio.wait_for(supervise(process, SOURCE), 12) == Outcome("timeout", receipt=False)
    assert process.returncode is not None


async def test_stalled_lease_check_cannot_grant_permission_after_page_deadline() -> None:
    process: Final = await child("""
print("continue", flush=True)
assert input() == "go"
print('{"agents":[]}')
""")
    sent: Final = asyncio.Event()
    requests: Final = iter(("source", "permission"))

    async def delayed(send: Callable[[], None]) -> bool:
        if next(requests) == "source":
            send()
            return True
        # Finish the lease check while the timeout is unwinding.
        try:
            await asyncio.Future()
        finally:
            send()
            sent.set()
        return True

    dispatch: Final = Dispatch(delayed)
    result: Final = await asyncio.wait_for(supervise(process, SOURCE, dispatch), 12)
    assert not sent.is_set()
    assert result.failure == "timeout"
    assert dispatch.interrupted == Outcome("timeout")
    assert process.returncode is not None


@pytest.mark.parametrize("reply", ['{"agents":[]}', "continue", "throttled 90"])
async def test_late_reply_can_release_quota_but_never_publish_after_page_timeout(reply: str) -> None:
    process: Final = await child(f"""
print("continue", flush=True)
assert input() == "go"
assert input() == "expired"
print({reply!r})
""")
    sent: Final = iter((False, True))

    async def held_until_timeout(send: Callable[[], None]) -> bool:
        send()
        if next(sent):
            try:
                await asyncio.Future()
            finally:
                assert process.stdin
                process.stdin.write(b"expired\n")
        return True

    dispatch: Final = Dispatch(held_until_timeout)
    result: Final = await asyncio.wait_for(supervise(process, SOURCE, dispatch), 12)
    assert result.failure == "timeout"
    assert dispatch.interrupted == (
        Outcome("throttled", wait=90) if reply.startswith("throttled") else Outcome("timeout")
    )
    assert process.returncode is not None


@pytest.mark.parametrize("failure", [ProcessLookupError(), FileNotFoundError()])
async def test_exit_during_memory_sampling_cannot_replace_a_completed_page(
    monkeypatch: pytest.MonkeyPatch, failure: OSError
) -> None:
    from litellm.proxy.agent_discovery import supervisor

    process: Final = await child("print('{\"agents\":[]}')")

    class Vanished:
        def read_text(self) -> str:
            raise failure

    def vanished_stat(path: str) -> Vanished:
        assert path == f"/proc/{process.pid}/statm"
        return Vanished()

    monkeypatch.setattr(supervisor, "Path", vanished_stat)
    assert await supervise(process, SOURCE) == Outcome(None, ())
    assert process.returncode is not None


@pytest.mark.parametrize(
    "reply,expected",
    [("throttled 900", Outcome("throttled", wait=900)), ('{"agents":[]}', Outcome(None, ()))],
)
@pytest.mark.parametrize("commit", ["success", "cancel", "error"])
async def test_child_reply_before_dispatch_unlock(reply: str, expected: Outcome, commit: str) -> None:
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
    assert dispatch.interrupted == expected


@pytest.mark.parametrize("last_id", ["second", "first"])
async def test_final_page_during_cancellation_keeps_earlier_rows_and_checks_duplicates(last_id: str) -> None:
    from litellm.proxy.agent_discovery.contracts import Agent

    process: Final = await child(f"""
print('{{"agents":[{{"external_id":"first","name":"Sales"}}],"cursor":"after"}}', flush=True)
assert input() == '"after"'
print("continue", flush=True)
assert input() == "go"
print('{{"agents":[{{"external_id":"{last_id}","name":"Support"}}]}}')
""")
    exited: Final = asyncio.Event()
    sent: Final = iter((False, False, True))

    async def interrupt_last_request(send: Callable[[], None]) -> bool:
        send()
        if next(sent):
            assert await asyncio.wait_for(process.wait(), 2) == 0
            exited.set()
            await asyncio.Future()
        return True

    dispatch: Final = Dispatch(interrupt_last_request)
    task: Final = asyncio.create_task(supervise(process, SOURCE, dispatch))
    await asyncio.wait_for(exited.wait(), 4)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    rows: Final = (Agent(external_id="first", name="Sales"), Agent(external_id="second", name="Support"))
    assert dispatch.interrupted == (Outcome(None, rows) if last_id == "second" else Outcome("invalid"))


async def test_reply_within_a_second_of_stop_still_saves_the_provider_wait() -> None:
    process: Final = await child("""
print("continue", flush=True)
sys.stdin.readline()
time.sleep(0.5)
print("throttled 900", flush=True)
time.sleep(60)
""")
    dispatch: Final = Dispatch()
    task: Final = asyncio.create_task(supervise(process, SOURCE, dispatch))
    while dispatch.interrupted is not None:
        await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert dispatch.interrupted == Outcome("throttled", wait=900)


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


@pytest.mark.parametrize(
    "exit_code,failure", [("sys.exit(42)", "crash"), ("signal.raise_signal(signal.SIGXCPU)", "limit")]
)
async def test_closed_pipe_before_exit_still_counts_towards_pause(exit_code: str, failure: str) -> None:
    process: Final = await asyncio.create_subprocess_exec(
        sys.executable,
        "-I",
        "-c",
        f"{NO_DUMP}import os, signal, sys, time\nos.close(0)\nprint('closed', flush=True)\ntime.sleep(0.3)\n{exit_code}",
        stdin=PIPE,
        stdout=PIPE,
        env={},
    )
    assert process.stdout and await process.stdout.readline() == b"closed\n"
    assert process.stdin
    await asyncio.wait_for(process.stdin.wait_closed(), 2)
    assert process.returncode is None
    result: Final = await asyncio.wait_for(supervise(process, SOURCE), 3)
    assert (result.failure, result.receipt) == (failure, True)
    assert process.returncode is not None


async def test_child_memory_and_credentials_stay_private_to_the_kernel() -> None:
    from litellm.proxy.agent_discovery.supervisor import _launch, _terminate

    process: Final = await _launch({"AWS_SECRET_ACCESS_KEY": "stub"})

    async def private() -> None:
        # The kernel gives root the /proc entries of a process that refuses crash dumps.
        while os.stat(f"/proc/{process.pid}/environ").st_uid != 0:
            await asyncio.sleep(0.01)

    try:
        await asyncio.wait_for(private(), 5)
        assert os.access(f"/proc/{process.pid}/statm", os.R_OK)
    finally:
        await _terminate(process)


async def test_ownership_check_finishing_as_the_scan_stops_cannot_permit_a_provider_call() -> None:
    started: Final = asyncio.Event()
    checked: Final = asyncio.Event()
    permitted: Final = asyncio.Event()

    class Stopping(Dispatch):
        def abort(self, failure: Failure) -> Outcome:
            checked.set()
            return super().abort(failure)

    async def authorize(send: Callable[[], None]) -> bool:
        if not started.is_set():
            started.set()
            send()
            return True
        await checked.wait()
        send()
        permitted.set()
        return True

    process: Final = await child("data=bytearray(260*1024*1024)\nprint('continue', flush=True)\ntime.sleep(60)")
    dispatch: Final = Stopping(authorize)
    assert await asyncio.wait_for(supervise(process, SOURCE, dispatch), 12) == Outcome("limit", receipt=False)
    assert not permitted.is_set()
    assert dispatch.interrupted == Outcome("limit")


def test_scan_ends_when_the_proxy_reaper_collects_the_child_first() -> None:
    async def scan() -> Outcome | None:
        process: Final = await child("time.sleep(60)")

        async def reap(_send: Callable[[], None]) -> bool:
            kill_stray_process(process.pid)
            os.waitpid(process.pid, 0)
            return False

        task: Final = asyncio.create_task(supervise(process, SOURCE, Dispatch(reap)))
        # A scan that never ends also ignores cancellation, so wait_for() would hang here.
        await asyncio.wait((task,), timeout=5)
        return task.result() if task.done() else None

    loop: Final = uvloop.new_event_loop()
    try:
        assert loop.run_until_complete(scan()) == Outcome("internal")
    finally:
        loop.close()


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


@pytest.mark.parametrize("probe", [False, True], ids=["scan", "startup"])
async def test_repeated_cancellation_at_launch_waits_for_reaping(monkeypatch: pytest.MonkeyPatch, probe: bool):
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
    task: Final = asyncio.create_task(controls_available()) if probe else asyncio.create_task(run(SOURCE, {}))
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


async def test_startup_requires_a_python_executable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "executable", None)
    assert not await controls_available()


async def test_startup_rejects_unavailable_child_controls(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from litellm.proxy.agent_discovery import supervisor

    (tmp_path / "child.py").write_text("raise SystemExit(1)")
    monkeypatch.setattr(supervisor, "__file__", str(tmp_path / "supervisor.py"))
    assert not await controls_available()
