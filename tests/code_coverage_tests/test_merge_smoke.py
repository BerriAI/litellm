import json
import os
import shlex
import stat
import subprocess
import sys
import textwrap
from collections.abc import Sequence
from pathlib import Path
from typing import Final, cast

import pytest

HARNESS: Final = Path(__file__).parents[2] / ".github" / "scripts" / "run_merge_smoke.py"


def _run(root: Path, *argv: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-I", str(HARNESS), *argv],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=120,
    )


def _fake_litellm(tmp_path: Path, script: str) -> Path:
    path: Final = tmp_path / "fake-litellm"
    quoted_python: Final = shlex.quote(sys.executable).replace("\\", "'\\\\'")
    path.write_text(
        f"#!/bin/sh\n'''exec' {quoted_python} \"$0\" \"$@\"\n' '''\n" + textwrap.dedent(script)
    )
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def test_proxy_startup_exits_early_fails(tmp_path: Path) -> None:
    fake: Final = _fake_litellm(tmp_path, "import sys\nsys.exit(1)\n")
    diagnostics: Final = tmp_path / "diag"

    proc: Final = _run(
        tmp_path,
        "proxy-startup",
        "--diagnostics-dir",
        str(diagnostics),
        "--litellm-bin",
        str(fake),
    )

    assert proc.returncode != 0
    assert "exited early" in proc.stderr
    assert (diagnostics / "proxy.log").exists()


def test_proxy_startup_readiness_timeout_fails(tmp_path: Path) -> None:
    fake: Final = _fake_litellm(
        tmp_path,
        "import os, pathlib, sys, time\npathlib.Path(sys.argv[0]).with_name('fake.pid').write_text(str(os.getpid()))\ntime.sleep(3600)\n",
    )
    diagnostics: Final = tmp_path / "diag"

    proc: Final = _run(
        tmp_path,
        "proxy-startup",
        "--diagnostics-dir",
        str(diagnostics),
        "--litellm-bin",
        str(fake),
        "--ready-deadline",
        "3",
        "--shutdown-deadline",
        "2",
    )

    assert proc.returncode != 0
    assert "readiness" in proc.stderr
    assert (diagnostics / "proxy.log").exists()
    with pytest.raises(ProcessLookupError):
        os.kill(int((tmp_path / "fake.pid").read_text()), 0)


def test_proxy_startup_healthy_succeeds(tmp_path: Path) -> None:
    fake: Final = _fake_litellm(
        tmp_path,
        """
        import http.server, json, sys
        port = int(sys.argv[sys.argv.index("--port") + 1])
        class H(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                body = json.dumps({"status": "healthy", "db": "Not connected"}).encode()
                self.send_response(200)
                self.send_header("content-type", "application/json")
                self.end_headers()
                self.wfile.write(body)
            def log_message(self, *a):
                pass
        http.server.HTTPServer(("127.0.0.1", port), H).serve_forever()
        """,
    )
    diagnostics: Final = tmp_path / "diag"

    proc: Final = _run(
        tmp_path,
        "proxy-startup",
        "--diagnostics-dir",
        str(diagnostics),
        "--litellm-bin",
        str(fake),
        "--ready-deadline",
        "15",
    )

    assert proc.returncode == 0, proc.stderr
    result: Final = cast(dict[str, object], json.loads((diagnostics / "result.json").read_text()))
    assert result["outcome"] == "ok"
    assert result["readiness"] == '{"status": "healthy", "db": "Not connected"}'


def test_proxy_startup_sigterm_ignored_forces_kill(tmp_path: Path) -> None:
    fake: Final = _fake_litellm(
        tmp_path,
        """
        import http.server, json, os, pathlib, signal, sys
        port = int(sys.argv[sys.argv.index("--port") + 1])
        pathlib.Path(sys.argv[0]).with_name("fake.pid").write_text(str(os.getpid()))
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        class H(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                body = json.dumps({"status": "healthy", "db": "Not connected"}).encode()
                self.send_response(200)
                self.send_header("content-type", "application/json")
                self.end_headers()
                self.wfile.write(body)
            def log_message(self, *a):
                pass
        http.server.HTTPServer(("127.0.0.1", port), H).serve_forever()
        """,
    )
    diagnostics: Final = tmp_path / "diag"

    proc: Final = _run(
        tmp_path,
        "proxy-startup",
        "--diagnostics-dir",
        str(diagnostics),
        "--litellm-bin",
        str(fake),
        "--ready-deadline",
        "15",
        "--shutdown-deadline",
        "2",
    )

    assert proc.returncode != 0
    assert "forced kill" in proc.stderr
    result: Final = cast(dict[str, object], json.loads((diagnostics / "result.json").read_text()))
    assert result["outcome"] == "failed"
    with pytest.raises(ProcessLookupError):
        os.kill(int((tmp_path / "fake.pid").read_text()), 0)


def test_proxy_startup_waits_through_not_ready_status(tmp_path: Path) -> None:
    fake: Final = _fake_litellm(
        tmp_path,
        """
        import http.server, json, sys
        port = int(sys.argv[sys.argv.index("--port") + 1])
        hits = [0]
        class H(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                hits[0] += 1
                if hits[0] <= 2:
                    self.send_response(503)
                    self.end_headers()
                    return
                body = json.dumps({"status": "healthy", "db": "Not connected"}).encode()
                self.send_response(200)
                self.send_header("content-type", "application/json")
                self.end_headers()
                self.wfile.write(body)
            def log_message(self, *a):
                pass
        http.server.HTTPServer(("127.0.0.1", port), H).serve_forever()
        """,
    )
    diagnostics: Final = tmp_path / "diag"

    proc: Final = _run(
        tmp_path,
        "proxy-startup",
        "--diagnostics-dir",
        str(diagnostics),
        "--litellm-bin",
        str(fake),
        "--ready-deadline",
        "15",
    )

    assert proc.returncode == 0, proc.stderr


def test_proxy_startup_wrong_body_fails(tmp_path: Path) -> None:
    fake: Final = _fake_litellm(
        tmp_path,
        """
        import http.server, json, sys
        port = int(sys.argv[sys.argv.index("--port") + 1])
        class H(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                body = json.dumps({"status": "healthy", "db": "connected"}).encode()
                self.send_response(200)
                self.send_header("content-type", "application/json")
                self.end_headers()
                self.wfile.write(body)
            def log_message(self, *a):
                pass
        http.server.HTTPServer(("127.0.0.1", port), H).serve_forever()
        """,
    )
    diagnostics: Final = tmp_path / "diag"

    proc: Final = _run(
        tmp_path,
        "proxy-startup",
        "--diagnostics-dir",
        str(diagnostics),
        "--litellm-bin",
        str(fake),
        "--ready-deadline",
        "15",
    )

    assert proc.returncode != 0
    assert "connected" in proc.stderr


DATABASE_URL: Final = "postgresql://smoke@127.0.0.1:5432/smoke"
WORKERS_STARTED: Final = ("INFO:     Started server process [101]", "INFO:     Started server process [102]")


def _fake_database_proxy(
    tmp_path: Path,
    readiness: Sequence[tuple[int, str]],
    log_lines: Sequence[str] = WORKERS_STARTED,
    log_after_ready: Sequence[str] = (),
) -> Path:
    return _fake_litellm(
        tmp_path,
        f"""
        import http.server, json, os, pathlib, sys, threading
        port = int(sys.argv[sys.argv.index("--port") + 1])
        observed_env = {{name: os.environ.get(name) for name in ("DATABASE_URL", "TIMEOUT_WORKER_HEALTHCHECK", "LITELLM_LOG")}}
        pathlib.Path(sys.argv[0]).with_name("observed.json").write_text(json.dumps({{"argv": sys.argv[1:], "env": observed_env}}))
        for line in {list(log_lines)!r}:
            print(line, file=sys.stderr, flush=True)
        readiness = {list(readiness)!r}
        hits = [0]
        def log_after_ready():
            for line in {list(log_after_ready)!r}:
                print(line, file=sys.stderr, flush=True)
        class H(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                status, db = readiness[min(hits[0], len(readiness) - 1)]
                hits[0] += 1
                if hits[0] == 1:
                    threading.Timer(0.2, log_after_ready).start()
                body = json.dumps({{"status": "healthy", "db": db}}).encode()
                self.send_response(status)
                self.send_header("content-type", "application/json")
                self.end_headers()
                self.wfile.write(body)
            def log_message(self, *a):
                pass
        http.server.HTTPServer(("127.0.0.1", port), H).serve_forever()
        """,
    )


def _run_database_startup(tmp_path: Path, fake: Path) -> subprocess.CompletedProcess[str]:
    return _run(
        tmp_path,
        "proxy-startup",
        "--diagnostics-dir",
        str(tmp_path / "diag"),
        "--litellm-bin",
        str(fake),
        "--ready-deadline",
        "15",
        "--database-url",
        DATABASE_URL,
        "--num-workers",
        "2",
        "--settle-window",
        "3",
    )


def test_database_startup_boots_workers_against_the_database_with_uvicorn_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("TIMEOUT_WORKER_HEALTHCHECK", "1")
    monkeypatch.setenv("LITELLM_LOG", "ERROR")
    fake: Final = _fake_database_proxy(tmp_path, [(200, "connected")])

    proc: Final = _run_database_startup(tmp_path, fake)

    assert proc.returncode == 0, proc.stderr
    observed: Final = cast(dict[str, object], json.loads((tmp_path / "observed.json").read_text()))
    argv: Final = cast(list[str], observed["argv"])
    assert argv[argv.index("--num_workers") + 1] == "2"
    assert observed["env"] == {"DATABASE_URL": DATABASE_URL, "TIMEOUT_WORKER_HEALTHCHECK": None, "LITELLM_LOG": "INFO"}


def test_database_startup_rejects_a_proxy_without_a_connected_database(tmp_path: Path) -> None:
    fake: Final = _fake_database_proxy(tmp_path, [(200, "Not connected")])

    proc: Final = _run_database_startup(tmp_path, fake)

    assert proc.returncode != 0
    assert "unexpected readiness body" in proc.stderr


def test_database_startup_fails_when_uvicorn_restarts_a_worker_after_readiness(tmp_path: Path) -> None:
    fake: Final = _fake_database_proxy(
        tmp_path, [(200, "connected")], log_after_ready=["INFO:     Child process [102] died"]
    )

    proc: Final = _run_database_startup(tmp_path, fake)

    assert proc.returncode != 0
    assert "restarted worker(s) 102" in proc.stderr


def test_database_startup_fails_when_readiness_drops_during_the_settle_window(tmp_path: Path) -> None:
    fake: Final = _fake_database_proxy(tmp_path, [(200, "connected"), (503, "disconnected")])

    proc: Final = _run_database_startup(tmp_path, fake)

    assert proc.returncode != 0
    assert "readiness changed during the settle window" in proc.stderr


def test_database_startup_fails_when_readiness_stops_answering_during_the_settle_window(tmp_path: Path) -> None:
    fake: Final = _fake_litellm(
        tmp_path,
        f"""
        import http.server, json, sys, threading, time
        port = int(sys.argv[sys.argv.index("--port") + 1])
        for line in {list(WORKERS_STARTED)!r}:
            print(line, file=sys.stderr, flush=True)
        answered = threading.Event()
        class H(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                body = json.dumps({{"status": "healthy", "db": "connected"}}).encode()
                self.send_response(200)
                self.send_header("content-type", "application/json")
                self.end_headers()
                self.wfile.write(body)
                answered.set()
            def log_message(self, *a):
                pass
        server = http.server.HTTPServer(("127.0.0.1", port), H)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        answered.wait()
        server.shutdown()
        server.server_close()
        time.sleep(60)
        """,
    )

    proc: Final = _run_database_startup(tmp_path, fake)

    assert proc.returncode != 0
    assert "readiness stopped answering during the settle window" in proc.stderr


def test_database_startup_fails_when_uvicorn_worker_logs_are_hidden(tmp_path: Path) -> None:
    fake: Final = _fake_database_proxy(tmp_path, [(200, "connected")], log_lines=WORKERS_STARTED[:1])

    proc: Final = _run_database_startup(tmp_path, fake)

    assert proc.returncode != 0
    assert "Started server process" in proc.stderr


def test_interpreter_expect_mismatch_fails() -> None:
    proc: Final = _run(Path.cwd(), "interpreter", "--expect", "9.99")

    assert proc.returncode != 0
    assert "9.99" in proc.stderr


def test_interpreter_expect_match_passes() -> None:
    expect: Final = f"{sys.version_info.major}.{sys.version_info.minor}"

    proc: Final = _run(Path.cwd(), "interpreter", "--expect", expect)

    assert proc.returncode == 0
    assert f"OK interpreter {expect}" in proc.stdout
