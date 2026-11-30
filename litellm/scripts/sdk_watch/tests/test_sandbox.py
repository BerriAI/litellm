import os
import pwd
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from sdk_watch.sandbox import Finished, TimedOut, run_captured, run_isolated

TEST_USER = os.environ.get("SDK_WATCH_TEST_USER")


def test_a_run_reports_its_exit_code_and_output(tmp_path: Path) -> None:
    assert run_captured(("sh", "-c", "echo hi; exit 3"), tmp_path, None, 30) == Finished(exit_code=3, output="hi\n")


def test_a_run_past_its_time_is_stopped_and_keeps_what_it_printed(tmp_path: Path) -> None:
    started = time.monotonic()

    run = run_captured(("sh", "-c", "echo started; sleep 30"), tmp_path, None, 1)

    assert run == TimedOut(output="started\n")
    assert time.monotonic() - started < 10


def test_a_background_process_a_test_leaves_behind_is_killed_when_the_run_ends(tmp_path: Path) -> None:
    beats = tmp_path / "beats"
    leave_a_loop_running = "(while true; do echo beat >> beats; sleep 0.05; done) & sleep 0.3"

    assert run_isolated(("sh", "-c", leave_a_loop_running), tmp_path, None, 30) == 0
    after_run = beats.read_text()
    time.sleep(0.5)

    assert beats.read_text() == after_run


def test_a_run_never_sees_the_callers_secrets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LITELLM_PROXY_KEY", "sk-secret")

    run = run_captured(("sh", "-c", "echo ${LITELLM_PROXY_KEY:-absent}"), tmp_path, None, 30)

    assert run == Finished(exit_code=0, output="absent\n")


@pytest.mark.skipif(TEST_USER is None, reason="set SDK_WATCH_TEST_USER to a user this process may sudo to")
def test_a_run_as_the_test_user_starts_in_its_home_and_cannot_read_the_callers_environment() -> None:
    assert TEST_USER is not None
    home = pwd.getpwnam(TEST_USER).pw_dir
    read_caller = f"cat /proc/{os.getpid()}/environ > /dev/null 2>&1 && echo leaked || echo sealed"

    run = run_captured(("sh", "-c", f"pwd; id -un; {read_caller}"), Path(home), TEST_USER, 30)

    assert run == Finished(exit_code=0, output=f"{home}\n{TEST_USER}\nsealed\n")


def still_running(pid: str) -> bool:
    try:
        return Path(f"/proc/{pid}/stat").read_text().split()[2] != "Z"
    except FileNotFoundError:
        return False


@pytest.mark.skipif(TEST_USER is None, reason="set SDK_WATCH_TEST_USER to a user this process may sudo to")
def test_a_background_process_the_test_user_leaves_behind_is_killed_when_the_run_ends() -> None:
    assert TEST_USER is not None
    home = Path(pwd.getpwnam(TEST_USER).pw_dir)
    leave_a_sleeper = "setsid sleep 300 < /dev/null > /dev/null 2>&1 & echo $!"

    run = run_captured(("sh", "-c", leave_a_sleeper), home, TEST_USER, 30)

    assert isinstance(run, Finished)
    assert not still_running(run.output.strip())


@pytest.mark.skipif(TEST_USER is None, reason="set SDK_WATCH_TEST_USER to a user this process may sudo to")
def test_two_runs_as_the_test_user_at_once_both_finish() -> None:
    assert TEST_USER is not None
    home = Path(pwd.getpwnam(TEST_USER).pw_dir)

    with ThreadPoolExecutor(max_workers=2) as pool:
        slow = pool.submit(run_captured, ("sh", "-c", "sleep 1; echo slow"), home, TEST_USER, 30)
        time.sleep(0.2)
        fast = pool.submit(run_captured, ("sh", "-c", "echo fast"), home, TEST_USER, 30)

    assert (slow.result(), fast.result()) == (
        Finished(exit_code=0, output="slow\n"),
        Finished(exit_code=0, output="fast\n"),
    )
