import os
import sys
import time

import psutil
import pytest

from tests.integration._support.timing import assert_enforced_within

from litellm.proxy.agent_discovery.contracts import Source


def test_stalled_refresh_is_reaped_and_next_source_progresses(tmp_path, monkeypatch):
    from litellm.proxy.agent_discovery import deadline

    pid = tmp_path / "pid"
    fake = tmp_path / "google/auth/transport"
    fake.mkdir(parents=True)
    (tmp_path / "google/__init__.py").touch()
    (fake / "requests.py").write_text("class Request: pass")
    (fake.parent / "__init__.py").write_text(
        f"""import os, sys, time
assert "litellm" not in sys.modules
from pathlib import Path
class Credentials:
    def refresh(self, request):
        Path({str(pid)!r}).write_text(str(os.getpid()))
        time.sleep(120)
def default(scopes):
    return Credentials(), None
"""
    )
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(tmp_path), *sys.path]))
    monkeypatch.setattr(deadline, "PAGE_SECONDS", 2)
    source = Source(provider="vertex_ai", project="demo-project", region="us-east1")
    for _ in range(2):
        start = time.monotonic()
        with pytest.raises(TimeoutError):
            deadline.fetch(source, None)
        assert_enforced_within(time.monotonic() - start, configured=deadline.PAGE_SECONDS, slack=1.5)
        assert not psutil.pid_exists(int(pid.read_text()))
        pid.unlink()
        healthy = tmp_path / "boto3.py"
        healthy.write_text("""
class Client:
    def list_agent_runtimes(self, **kwargs):
        return {"agentRuntimes": []}
    def close(self): pass
def client(*args, **kwargs): return Client()
""")
        page = deadline.fetch(Source(provider="aws_agentcore", region="us-east-1"), None)
        assert page.agents == () and page.cursor is None


def test_non_ascii_provider_output_survives_ascii_worker_locale(tmp_path, monkeypatch):
    from litellm.proxy.agent_discovery.deadline import fetch

    (tmp_path / "boto3.py").write_text("""
class Client:
    def list_agent_runtimes(self, **kwargs):
        return {"agentRuntimes": [{"agentRuntimeId": "demo-abcdefghij", "agentRuntimeVersion": "1", "agentRuntimeName": "Café"}]}
    def get_agent_runtime(self, **kwargs):
        return {**kwargs, "protocolConfiguration": {"serverProtocol": "HTTP"}}
    def close(self): pass
def client(*args, **kwargs): return Client()
""")
    monkeypatch.setenv("PYTHONIOENCODING", "ascii")
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join([str(tmp_path), *sys.path]))
    page = fetch(Source(provider="aws_agentcore", region="us-east-1"), None)
    assert [a.name for a in page.agents] == ["Café"]
