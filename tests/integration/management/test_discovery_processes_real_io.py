import asyncio
import json
import os
import sys
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from typing import Final

import pytest
import uvloop

from litellm.proxy.agent_discovery.processes import controls_available
from tests.integration._support.process import kill_stray_process
from tests.integration.management._discovery_child import child


@pytest.mark.parametrize("counters", ["/proc/hidden/statm", "/proc/self/comm"], ids=["hidden", "unreadable"])
async def test_missing_memory_counters_end_the_scan(counters: str) -> None:
    from litellm.proxy.agent_discovery import processes
    from litellm.proxy.agent_discovery.processes import terminate, watch_memory

    process: Final = await child("time.sleep(60)")
    try:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(processes, "Path", lambda _: Path(counters))  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]  # setattr is untyped
            assert await asyncio.wait_for(watch_memory(process), 3) == "internal"
    finally:
        await terminate(process)


async def test_startup_requires_a_python_executable(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "executable", None)
    assert not await controls_available()


async def test_startup_rejects_unavailable_child_controls(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from litellm.proxy.agent_discovery import processes

    (tmp_path / "child.py").write_text("raise SystemExit(1)")
    monkeypatch.setattr(processes, "__file__", str(tmp_path / "processes.py"))
    assert not await controls_available()


@pytest.mark.parametrize("new_loop", [asyncio.new_event_loop, uvloop.new_event_loop], ids=["asyncio", "uvloop"])
def test_reaped_child_is_not_signalled(new_loop: Callable[[], asyncio.AbstractEventLoop]) -> None:
    from litellm.proxy.agent_discovery.processes import terminate

    async def stop_a_reaped_child() -> list[str]:
        process: Final = await child("pass")
        assert process.stdin
        process.stdin.write(b"\n")
        # Taken as the proxy's collector does, before the loop has seen the exit.
        with suppress(ChildProcessError):
            os.waitpid(process.pid, 0)
        sent: Final[list[str]] = []
        with pytest.MonkeyPatch.context() as patch:
            # Both loops signal through these, and uvloop's own kill(2) is out of Python's reach.
            patch.setattr(process, "terminate", lambda: sent.append("SIGTERM"))
            patch.setattr(process, "kill", lambda: sent.append("SIGKILL"))
            await asyncio.wait_for(terminate(process), 5)
        return sent

    loop: Final = new_loop()
    try:
        assert loop.run_until_complete(stop_a_reaped_child()) == []
    finally:
        loop.close()


def stub_child(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, program: str) -> None:
    """Make launch() run this program in place of the scan child."""
    from litellm.proxy.agent_discovery import processes

    (tmp_path / "child.py").write_text(program)
    monkeypatch.setattr(processes, "__file__", str(tmp_path / "processes.py"))


async def test_child_gets_only_what_it_is_handed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy.agent_discovery.processes import launch, terminate

    stub_child(
        tmp_path,
        monkeypatch,
        "import json, os, sys\n"
        "links = [os.readlink(f'/proc/self/fd/{fd}') for fd in range(256) if os.path.exists(f'/proc/self/fd/{fd}')]\n"
        "print(json.dumps([sys.flags.isolated, sorted(os.environ), os.readlink('/proc/self/fd/2'), links]))\n",
    )
    monkeypatch.setenv("PROXY_ONLY_SETTING", "stub")
    reading, writing = os.pipe()
    try:
        os.set_inheritable(writing, True)
        process: Final = await launch({"HANDED": "stub"})
        assert process.stdout
        try:
            isolated, names, stderr, links = json.loads(await asyncio.wait_for(process.stdout.readline(), 10))
        finally:
            await terminate(process)
        assert isolated == 1
        assert "HANDED" in names and "PROXY_ONLY_SETTING" not in names
        assert stderr == "/dev/null"
        assert os.readlink(f"/proc/self/fd/{writing}") not in links
    finally:
        os.close(reading)
        os.close(writing)


@pytest.mark.parametrize("fault", ["platform", "counters"])
async def test_startup_needs_linux_and_readable_memory_counters(
    fault: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    stub_child(tmp_path, monkeypatch, "")
    assert await controls_available()
    if fault == "platform":
        monkeypatch.setattr(sys, "platform", "darwin")
    else:
        monkeypatch.setattr(os, "access", lambda path, mode: False)  # pyright: ignore[reportUnknownLambdaType, reportUnknownArgumentType]  # setattr is untyped
    assert not await controls_available()


async def test_startup_gives_up_on_a_child_that_never_exits(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    stub_child(tmp_path, monkeypatch, "import time\ntime.sleep(60)")
    assert not await asyncio.wait_for(controls_available(), 10)


async def test_startup_reports_a_python_that_cannot_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "executable", str(tmp_path / "missing-python"))
    assert not await controls_available()


async def test_failed_cleanup_is_not_swallowed() -> None:
    from litellm.proxy.agent_discovery.processes import complete_cleanup

    failed: Final = asyncio.get_running_loop().create_future()
    failed.set_exception(OSError("signal refused"))
    with pytest.raises(OSError, match="signal refused"):
        await complete_cleanup(failed)


async def test_terminate_reads_the_child_output_to_its_end() -> None:
    from litellm.proxy.agent_discovery.processes import terminate

    process: Final = await child("sys.stdout.write('x' * (8 * 1024 * 1024))\ntime.sleep(60)")
    assert process.stdin and process.stdout
    process.stdin.write(b"go\n")
    await asyncio.sleep(0.5)
    await asyncio.wait_for(terminate(process), 5)
    assert process.stdout.at_eof()


async def test_terminate_waits_for_the_exit_even_when_the_pipe_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy.agent_discovery.processes import terminate

    process: Final = await child("time.sleep(60)")

    async def broken(n: int = -1) -> bytes:
        raise OSError("pipe")

    monkeypatch.setattr(process.stdout, "read", broken)
    with pytest.raises(OSError, match="pipe"):
        await asyncio.wait_for(terminate(process), 5)
    assert process.returncode is not None


@pytest.mark.parametrize("new_loop", [asyncio.new_event_loop, uvloop.new_event_loop], ids=["asyncio", "uvloop"])
def test_child_reaped_during_the_grace_period_is_not_killed(new_loop: Callable[[], asyncio.AbstractEventLoop]) -> None:
    from litellm.proxy.agent_discovery.processes import terminate

    async def stop_a_child_reaped_midway() -> list[str]:
        # Its own child keeps stdout open past the one second grace.
        process: Final = await child(
            "import subprocess\nsubprocess.Popen([sys.executable, '-I', '-c', 'import time; time.sleep(3)'])\n"
            "print('ready', flush=True)\ntime.sleep(60)"
        )
        assert process.stdin and process.stdout
        process.stdin.write(b"go\n")
        assert await process.stdout.readline() == b"ready\n"
        sent: Final[list[str]] = []

        def reaped_at_once() -> None:
            kill_stray_process(process.pid)
            with suppress(ChildProcessError):
                os.waitpid(process.pid, 0)

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(process, "terminate", reaped_at_once)
            patch.setattr(process, "kill", lambda: sent.append("SIGKILL"))
            await asyncio.wait_for(terminate(process), 10)
        return sent

    loop: Final = new_loop()
    try:
        assert loop.run_until_complete(stop_a_child_reaped_midway()) == []
    finally:
        loop.close()
