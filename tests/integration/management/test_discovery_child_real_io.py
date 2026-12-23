import asyncio
import json
import os
import signal
import sys
from asyncio.subprocess import PIPE
from pathlib import Path
from typing import Final

import pytest
import uvloop
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.hazmat.primitives.serialization import Encoding, NoEncryption, PrivateFormat

from litellm.proxy.agent_discovery.contracts import Agent, DiscoverySource, Failed, Page
from litellm.proxy.agent_discovery.processes import controls_available
from litellm.proxy.agent_discovery.supervisor import scan, supervise
from tests.integration._support.process import kill_stray_process
from tests.integration.management._discovery_child import NO_DUMP, child
from tests.integration.management._discovery_cloud import STS, Reply, Respond, aws_reply, fake_cloud

SOURCE: Final = DiscoverySource(
    name="Finance", identity_ref="qa", provider="aws_agentcore", account="123456789012", region="us-east-1"
)


def real_child(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, read_page: str) -> None:
    """Launch the real child beside a copy of the package whose Reader has this read_page."""
    from litellm.proxy.agent_discovery import processes

    package: Final = tmp_path / "agent_discovery"
    package.mkdir()
    for name in ("__init__", "agentcore", "child", "cloud", "contracts", "pages", "replies"):
        source_file = Path(processes.__file__).with_name(name + ".py")  # rebind-ok: one per file
        (package / source_file.name).write_text(source_file.read_text() if source_file.exists() else "")
    with (package / "cloud.py").open("a") as cloud:
        cloud.write("\n\nfrom .contracts import ScopeMismatch\nfrom .replies import Retryable, Throttled\n")
        cloud.write(f"\n\nclass Reader(Reader):\n    def read_page(self, cursor):\n        {read_page}\n")
    monkeypatch.setattr(processes, "__file__", str(package / "processes.py"))


@pytest.mark.parametrize(
    "program,expected",
    [
        ("print('{\\\"agents\\\":[]}')", ()),
        ('print(\'{"failure":"throttled","wait":90}\')', Failed(failure="throttled", wait=90)),
        ('print(\'{"failure":"denied","wait":0}\')', Failed(failure="denied", wait=0)),
        ('print(\'{"failure":"timeout"}\')', Failed(failure="timeout")),
        ('print(\'{"failure":"throttled","wait":86401}\')', Failed(failure="invalid")),
        ('print(\'{"failure":"throttled","wait":-1}\')', Failed(failure="invalid")),
        ('print(\'{"failure":"other"}\')', Failed(failure="invalid")),
        ("print('not-json')", Failed(failure="invalid")),
        ("print('{}')", Failed(failure="invalid")),
        ("print('{\"agents\":[{}]}')", Failed(failure="invalid")),
        ("print('denied')", Failed(failure="invalid")),
        ("print('x' * (6*1024*1024))", Failed(failure="limit")),
        ("sys.exit(1)", Failed(failure="crash")),
        ("sys.stdout.write('{}')", Failed(failure="crash")),
        ("data=bytearray(260*1024*1024)\ntime.sleep(60)", Failed(failure="limit")),
        ("resource.setrlimit(resource.RLIMIT_CPU,(1,2))\nwhile True: pass", Failed(failure="limit")),
    ],
)
async def test_each_frame_has_one_result(program: str, expected: tuple[Agent, ...] | Failed):
    process: Final = await child(program)
    assert await asyncio.wait_for(supervise(process, SOURCE), 12) == expected
    assert process.returncode is not None


async def test_largest_normalized_page_fits_the_production_pipe(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from litellm.proxy.agent_discovery import processes

    agents: Final = tuple(
        Agent(external_id=f"{index:03}" + "\x01" * 509, name="a" + "\x01" * 511, version="\x01" * 256)
        for index in range(100)
    )
    payload: Final = Page(agents=agents).model_dump_json()
    assert len(payload.encode()) > 65536
    (tmp_path / "child.py").write_text(f"input()\nprint({payload!r})")
    monkeypatch.setattr(processes, "__file__", str(tmp_path / "processes.py"))
    assert await scan(SOURCE, {}) == agents


async def test_real_child_follows_every_page_from_the_first(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    real_child(
        tmp_path,
        monkeypatch,
        "return Page(agents=({'external_id': str(cursor), 'name': 'Billing'},),"
        " cursor={None: 'second', 'second': 'third'}.get(cursor))",
    )
    assert await scan(SOURCE, {}) == tuple(
        Agent(external_id=identity, name="Billing") for identity in ("None", "second", "third")
    )


@pytest.mark.parametrize(
    ("error", "expected"),
    [
        ("Throttled(90)", Failed(failure="throttled", wait=90)),
        ("Retryable(5)", Failed(failure="transient", wait=5)),
        ("Retryable(0)", Failed(failure="transient", wait=0)),
        ("PermissionError()", Failed(failure="denied", wait=0)),
        ("ScopeMismatch()", Failed(failure="scope", wait=0)),
        ("ValueError()", Failed(failure="invalid", wait=0)),
        ("KeyError()", Failed(failure="invalid", wait=0)),
        ("TypeError()", Failed(failure="invalid", wait=0)),
        ("TimeoutError()", Failed(failure="timeout", wait=60)),
        ("OSError()", Failed(failure="transient", wait=60)),
        ("RuntimeError()", Failed(failure="crash", wait=60)),
    ],
)
async def test_real_child_reports_each_provider_failure(
    error: str, expected: Failed, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_child(tmp_path, monkeypatch, f"raise {error}")
    assert await scan(SOURCE, {}) == expected


async def test_real_child_refuses_an_invalid_identity_without_calling_the_provider() -> None:
    foundry: Final = DiscoverySource(
        name="Finance", identity_ref="qa", provider="azure_foundry", account="finance", project="billing"
    )
    identity: Final = {"AZURE_TENANT_ID": "../tenant", "AZURE_CLIENT_ID": "stub", "AZURE_CLIENT_SECRET": "stub"}
    assert await scan(foundry, identity) == Failed(failure="denied", wait=0)


async def test_real_child_denies_a_missing_google_credentials_file(tmp_path: Path) -> None:
    identity: Final = {"GOOGLE_APPLICATION_CREDENTIALS": str(tmp_path / "missing.json")}
    assert await scan(VERTEX, identity) == Failed(failure="denied", wait=0)


async def test_every_frame_gets_its_own_eight_seconds() -> None:
    process: Final = await child("""
time.sleep(5)
print('{"agents":[],"cursor":"more"}', flush=True)
time.sleep(5)
print('{"agents":[]}', flush=True)
""")
    assert await asyncio.wait_for(supervise(process, SOURCE), 14) == ()


async def test_silence_after_a_page_is_a_timeout() -> None:
    process: Final = await child("""print('{"agents":[],"cursor":"more"}', flush=True)\ntime.sleep(60)""")
    assert await asyncio.wait_for(supervise(process, SOURCE), 12) == Failed(failure="timeout")
    assert process.returncode is not None


@pytest.mark.parametrize("failure", [ProcessLookupError(), FileNotFoundError()])
async def test_exit_during_memory_sampling_cannot_replace_a_completed_page(
    monkeypatch: pytest.MonkeyPatch, failure: OSError
) -> None:
    from litellm.proxy.agent_discovery import processes

    process: Final = await child("print('{\"agents\":[]}')")

    class Vanished:
        def read_text(self) -> str:
            raise failure

    def vanished_stat(path: str) -> Vanished:
        assert path == f"/proc/{process.pid}/statm"
        return Vanished()

    monkeypatch.setattr(processes, "Path", vanished_stat)
    assert await supervise(process, SOURCE) == ()
    assert process.returncode is not None


async def test_repeated_cursor_after_empty_pages_aborts_scan() -> None:
    process: Final = await child("""
import json
for token in ["first", "second", "first"]:
    print(json.dumps({"agents": [], "cursor": token}), flush=True)
print(json.dumps({"agents": []}))
""")
    assert await supervise(process, SOURCE) == Failed(failure="invalid", wait=0)
    assert process.returncode is not None


@pytest.mark.parametrize(
    "exit_code,failure",
    [("pass", "crash"), ("sys.exit(42)", "crash"), ("signal.raise_signal(signal.SIGXCPU)", "limit")],
)
async def test_child_that_exited_before_its_source_is_classified_by_its_exit(exit_code: str, failure: str) -> None:
    process: Final = await asyncio.create_subprocess_exec(
        sys.executable, "-I", "-c", NO_DUMP + "import signal, sys\n" + exit_code, stdin=PIPE, stdout=PIPE, env={}
    )
    await process.wait()
    assert await supervise(process, SOURCE) == Failed.model_validate({"failure": failure})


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
    assert result == Failed.model_validate({"failure": failure})
    assert process.returncode is not None


def test_scan_ends_when_the_proxy_reaper_collects_the_child_first() -> None:
    async def reaped_scan() -> tuple[Agent, ...] | Failed | None:
        process: Final = await child("time.sleep(60)")
        task: Final = asyncio.create_task(supervise(process, SOURCE))
        await asyncio.sleep(0)
        kill_stray_process(process.pid)
        os.waitpid(process.pid, 0)
        # A scan that never ends also ignores cancellation, so wait_for() would hang here.
        await asyncio.wait((task,), timeout=5)
        return task.result() if task.done() else None

    loop: Final = uvloop.new_event_loop()
    try:
        assert loop.run_until_complete(reaped_scan()) == Failed(failure="crash")
    finally:
        loop.close()


async def test_silent_child_ignores_graceful_stop():
    process: Final = await child("signal.signal(signal.SIGTERM, signal.SIG_IGN)\ntime.sleep(60)")
    assert await asyncio.wait_for(supervise(process, SOURCE), 12) == Failed(failure="timeout")
    assert process.returncode == -signal.SIGKILL


async def test_cancellation_during_grace_period_waits_for_reaping(tmp_path: Path):
    stopping: Final = tmp_path / "stopping"
    process: Final = await child(f"""
from pathlib import Path
signal.signal(signal.SIGTERM, lambda *_: Path({str(stopping)!r}).touch())
print('{{"failure":"denied"}}', flush=True)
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


async def test_cancellation_reaps_a_child_blocked_on_a_full_pipe(tmp_path: Path) -> None:
    full: Final = tmp_path / "full"
    process: Final = await child(f"""
import os, select
from pathlib import Path
page = b'{{"agents":[],"cursor":"' + b"x" * 8000 + b'"}}\\n'
os.set_blocking(1, False)
while select.select([], [1], [], 0.5)[1]:
    try:
        os.write(1, page)
    except BlockingIOError:
        pass
os.set_blocking(1, True)
Path({str(full)!r}).touch()
while True:
    os.write(1, page)
""")
    assert process.stdin
    process.stdin.write(b"go\n")

    # Nobody reads yet, so the child fills the pipe and the parent's buffer pauses it.
    async def filled() -> None:
        while not full.exists():
            await asyncio.sleep(0.05)

    await asyncio.wait_for(filled(), 10)
    task: Final = asyncio.create_task(supervise(process, SOURCE))
    await asyncio.sleep(0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, 5)
    assert process.returncode is not None


@pytest.mark.parametrize("stop", ["SIG_DFL", "SIG_IGN"])
async def test_early_rejection_ends_a_child_that_keeps_writing(stop: str) -> None:
    process: Final = await child(f"""
signal.signal(signal.SIGTERM, signal.{stop})
print("not-json", flush=True)
while True:
    sys.stdout.write("x" * 65536)
""")
    assert await asyncio.wait_for(supervise(process, SOURCE), 8) == Failed(failure="invalid")
    assert process.returncode == (-signal.SIGKILL if stop == "SIG_IGN" else -signal.SIGTERM)


@pytest.mark.parametrize("pages,expected_rows", [(60, 6000), (80, None)])
async def test_inventory_over_32_mib_is_a_limit(pages: int, expected_rows: int | None) -> None:
    process: Final = await child(f"""
import json
for page in range(1, {pages} + 1):
    rows = [dict(external_id=f"{{page}}-{{row}}", name="a" + chr(1) * 511, version=chr(1) * 256) for row in range(100)]
    print(json.dumps(dict(agents=rows, cursor=None if page == {pages} else str(page))), flush=True)
""")
    result: Final = await asyncio.wait_for(supervise(process, SOURCE), 30)
    if expected_rows is None:
        assert result == Failed(failure="limit")
    else:
        assert isinstance(result, tuple) and len(result) == expected_rows
    assert process.returncode is not None


@pytest.mark.parametrize("last_page,expected", [(1000, ()), (1001, Failed(failure="limit"))])
async def test_terminal_page_at_the_limit(last_page: int, expected: tuple[Agent, ...] | Failed):
    program: Final = f"""
import json
for page in range(1,{last_page}+1):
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
print(json.dumps(dict(agents=[agent])))
""")
    assert await supervise(process, SOURCE) == Failed(failure="invalid", wait=0)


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
    task: Final = asyncio.create_task(controls_available()) if probe else asyncio.create_task(scan(SOURCE, {}))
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


async def test_failed_exec_needs_no_wait(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(sys, "executable", str(tmp_path / "missing-python"))
    assert await scan(SOURCE, {}) == Failed(failure="internal", wait=0)


FOUNDRY: Final = DiscoverySource(
    name="Finance", identity_ref="qa", provider="azure_foundry", account="finance", project="billing"
)


VERTEX: Final = DiscoverySource(
    name="Finance",
    identity_ref="qa",
    provider="vertex_ai",
    project="my-project",
    project_number="123",
    region="us-central1",
)


_SOURCES: Final = {"aws": SOURCE, "azure": FOUNDRY, "vertex": VERTEX}


_AZURE: Final = {"AZURE_TENANT_ID": "tenant", "AZURE_CLIENT_ID": "stub", "AZURE_CLIENT_SECRET": "stub"}


_AGENTS: Final = ("first", "second")


def vertex_identity(directory: Path) -> dict[str, str]:
    key: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    account: Final = directory / "identity.json"
    account.write_text(
        json.dumps(
            {
                "client_email": "scan@my-project.iam.gserviceaccount.com",
                "private_key": key.private_bytes(Encoding.PEM, PrivateFormat.PKCS8, NoEncryption()).decode(),
                "token_uri": "https://oauth2.googleapis.com/token",
            }
        )
    )
    return {"GOOGLE_APPLICATION_CREDENTIALS": str(account)}


def answering(listing: Respond) -> Respond:
    """A cloud that grants identity and leaves only the listing to `listing`."""

    def respond(method: str, url: str) -> Reply:
        if url.endswith("/token"):
            return 200, {}, b'{"access_token": "stub", "token_type": "Bearer", "expires_in": 3600}'
        if "cloudresourcemanager" in url:
            return 200, {}, b'{"name": "projects/123", "projectId": "my-project"}'
        if url == "/":
            return aws_reply(url, _AGENTS)
        return listing(method, url)

    return respond


async def listed(provider: str, tmp_path: Path, respond: Respond) -> tuple[Agent, ...] | Failed:
    tls: Final = None if provider == "aws" else tmp_path
    identity: Final = {"aws": {}, "azure": _AZURE}.get(provider)
    with fake_cloud(respond, tls) as environment:
        credentials: Final = vertex_identity(tmp_path) if identity is None else identity
        return await asyncio.wait_for(scan(_SOURCES[provider], {**environment, **credentials}), 30)


@pytest.mark.parametrize(("reply", "failure"), [("stall", "timeout"), ("drop", "transient")])
@pytest.mark.parametrize("provider", ["aws", "azure", "vertex"])
async def test_lost_listing_reply_waits_a_minute(provider: str, reply: Reply, failure: str, tmp_path: Path) -> None:
    result: Final = await listed(provider, tmp_path, answering(lambda method, url: reply))
    assert result == Failed.model_validate({"failure": failure, "wait": 60})


async def test_unreached_aws_waits_nothing() -> None:
    # Nothing listens on the reserved port 1, so the connection is refused.
    environment: Final = {
        "AWS_ENDPOINT_URL": "http://127.0.0.1:1",
        "AWS_ACCESS_KEY_ID": "stub",
        "AWS_SECRET_ACCESS_KEY": "stub",
    }
    assert await scan(SOURCE, environment) == Failed(failure="transient", wait=0)


@pytest.mark.parametrize(
    ("operation", "body"),
    [
        ("sts", b"<not xml"),
        ("list", b"<not json"),
        ("list", b"[]"),
        ("list", b'{"agentRuntimes":["a"]}'),
        ("detail", b"[]"),
    ],
)
async def test_malformed_aws_reply_is_invalid(operation: str, body: bytes, tmp_path: Path) -> None:
    def cloud(method: str, url: str) -> Reply:
        asked: Final = "sts" if url == "/" else "list" if "/runtimes/?" in url else "detail"
        if asked == operation:
            return 200, {}, body
        return (200, {"Content-Type": "text/xml"}, STS) if asked == "sts" else aws_reply(url, _AGENTS)

    with fake_cloud(cloud) as environment:
        assert await scan(SOURCE, environment) == Failed(failure="invalid", wait=0)


def one_agent(provider: str) -> bytes:
    if provider == "azure":
        return b'{"data": [{"id": "opaque", "name": "Billing"}], "has_more": false, "last_id": "opaque"}'
    name: Final = "projects/123/locations/us-central1/reasoningEngines/7"
    return json.dumps({"reasoningEngines": [{"name": name, "displayName": "Billing"}]}).encode()


@pytest.mark.parametrize("provider", ["azure", "vertex"])
async def test_oversized_page_is_read_again_one_agent_at_a_time(provider: str, tmp_path: Path) -> None:
    sizes: Final[list[str]] = []

    def listing(method: str, url: str) -> Reply:
        sizes.append("1" if url.endswith(("limit=1", "pageSize=1")) else "100")
        return 200, {}, one_agent(provider) if sizes[-1] == "1" else b" " * (8 * 1024 * 1024 + 1)

    result: Final = await listed(provider, tmp_path, answering(listing))
    assert isinstance(result, tuple) and [agent.name for agent in result] == ["Billing"]
    assert sizes == ["100", "1"]


@pytest.mark.parametrize("provider", ["azure", "vertex"])
async def test_redirected_listing_is_refused(provider: str, tmp_path: Path) -> None:
    requests: Final[list[str]] = []

    def listing(method: str, url: str) -> Reply:
        requests.append(url)
        return (302, {"Location": url + "&moved=1"}, b"") if "moved" not in url else (200, {}, one_agent(provider))

    assert await listed(provider, tmp_path, answering(listing)) == Failed(failure="invalid", wait=0)
    assert len(requests) == 1


async def test_scan_that_outlasts_its_limit_is_a_timeout() -> None:
    process: Final = await child("""
import itertools, json
for page in itertools.count():
    print(json.dumps(dict(agents=[], cursor=str(page))), flush=True)
    time.sleep(0.2)
""")
    assert await asyncio.wait_for(supervise(process, SOURCE, limit=1), 5) == Failed(failure="timeout")
    assert process.returncode is not None


async def test_real_child_stops_at_its_own_cpu_limit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    real_child(
        tmp_path,
        monkeypatch,
        "import time; end = time.process_time() + 6\n"
        "        while time.process_time() < end: pass\n"
        "        return Page(agents=(), cursor=str(int(cursor or 0) + 1))",
    )
    assert await asyncio.wait_for(scan(SOURCE, {}), 90) == Failed(failure="limit")


async def test_real_child_dies_with_its_proxy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    started: Final = tmp_path / "started"
    real_child(
        tmp_path,
        monkeypatch,
        f"import os, pathlib, time; pathlib.Path({str(started)!r}).write_text(str(os.getpid())); time.sleep(60)",
    )
    from litellm.proxy.agent_discovery import processes

    program: Final = (
        "import asyncio\n"
        "from litellm.proxy.agent_discovery import processes, supervisor\n"
        "from litellm.proxy.agent_discovery.contracts import DiscoverySource\n"
        f"processes.__file__ = {processes.__file__!r}\n"
        f"asyncio.run(supervisor.scan(DiscoverySource.model_validate_json({SOURCE.model_dump_json()!r}), {{}}))\n"
    )
    proxy: Final = await asyncio.create_subprocess_exec(sys.executable, "-c", program)

    def alive(pid: int) -> bool:
        try:
            return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
        except FileNotFoundError:
            return False

    async def running() -> int:
        while not (started.exists() and started.read_text()):
            await asyncio.sleep(0.05)
        return int(started.read_text())

    async def gone(pid: int) -> None:
        while alive(pid):
            await asyncio.sleep(0.05)

    try:
        scanning: Final = await asyncio.wait_for(running(), 30)
        await asyncio.to_thread(kill_stray_process, proxy.pid)
        await proxy.wait()
        await asyncio.wait_for(gone(scanning), 5)
        assert not alive(scanning)
    finally:
        if proxy.returncode is None:
            await asyncio.to_thread(kill_stray_process, proxy.pid)
            await proxy.wait()


async def test_child_memory_and_credentials_stay_private_to_the_kernel() -> None:
    from litellm.proxy.agent_discovery.processes import launch, terminate

    process: Final = await launch({"AWS_SECRET_ACCESS_KEY": "stub"})

    async def private() -> None:
        # The kernel gives root the /proc entries of a process that refuses crash dumps.
        while os.stat(f"/proc/{process.pid}/environ").st_uid != 0:
            await asyncio.sleep(0.01)

    try:
        await asyncio.wait_for(private(), 5)
        assert os.access(f"/proc/{process.pid}/statm", os.R_OK)
    finally:
        await terminate(process)


def child_path() -> str:
    from litellm.proxy.agent_discovery import processes

    return str(Path(processes.__file__).with_name("child.py"))


@pytest.mark.parametrize(
    "start,expected",
    [("parent", 0), ("other parent", 1), ("other platform", 1)],
    ids=["parent", "other-parent", "other-platform"],
)
async def test_real_child_runs_only_on_linux_for_the_process_that_started_it(start: str, expected: int) -> None:
    path: Final = child_path()
    parent: Final = "1" if start == "other parent" else str(os.getpid())
    elsewhere: Final = (
        "import runpy, sys\nsys.platform = 'darwin'\nsys.argv = sys.argv[1:]\n"
        "runpy.run_path(sys.argv[0], run_name='__main__')"
    )
    command: Final = ("-c", elsewhere, path, parent) if start == "other platform" else (path, parent)
    process: Final = await asyncio.create_subprocess_exec(
        sys.executable, "-I", *command, stdin=PIPE, stdout=PIPE, env={}
    )
    output, _ = await asyncio.wait_for(process.communicate(), 10)
    # Closing stdin without a source ends a child that accepted its start, with nothing to report.
    assert (output, process.returncode) == (b"", expected)


async def test_real_child_refuses_a_source_longer_than_it_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.proxy.agent_discovery.processes import launch

    real_child(tmp_path, monkeypatch, "return Page(agents=())")
    process: Final = await launch({})
    output, _ = await asyncio.wait_for(process.communicate(SOURCE.model_dump_json().encode() + b" " * 9000 + b"\n"), 10)
    assert Failed.model_validate_json(output) == Failed(failure="invalid", wait=0)


async def test_scan_of_a_child_without_pipes_is_an_error() -> None:
    process: Final = await asyncio.create_subprocess_exec(sys.executable, "-I", "-c", NO_DUMP, env={})
    with pytest.raises(RuntimeError, match="Missing child pipes"):
        await asyncio.wait_for(supervise(process, SOURCE), 5)


def test_exit_is_reported_even_when_the_source_cannot_be_written() -> None:
    async def scan_an_exited_child() -> tuple[Agent, ...] | Failed:
        process: Final = await child("sys.exit(42)")
        assert process.stdin
        process.stdin.write(b"go\n")
        await process.wait()
        process.stdin.close()
        return await asyncio.wait_for(supervise(process, SOURCE), 5)

    # uvloop raises on a write to a closed pipe, where asyncio only drops it.
    loop: Final = uvloop.new_event_loop()
    try:
        assert loop.run_until_complete(scan_an_exited_child()) == Failed(failure="crash")
    finally:
        loop.close()
