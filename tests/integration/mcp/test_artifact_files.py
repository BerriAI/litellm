"""Publish from a remote MCP client using only a file transfer between the two tool calls."""

import json
from base64 import b64encode
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from secrets import token_urlsafe
from typing import Final

import httpx
import pytest
import yaml
from integration._support.client import Gateway
from integration._support.mcp import McpCaller
from integration._support.process import OwnedState, owned_proxy

_TARGET: Final = {"litellm_tool_target": "litellm_artifacts"}
_TOOL: Final = "litellm_publish_files"


@pytest.fixture(scope="module")
def artifact_gateway(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Gateway]:
    tmp_path: Final = tmp_path_factory.mktemp("artifacts")
    config: Final = tmp_path / "artifacts.yaml"
    config.write_text(
        yaml.safe_dump(
            {
                "model_list": [],
                "general_settings": {
                    "master_key": "os.environ/LITELLM_MASTER_KEY",
                    "artifacts_enabled": True,
                    "coordination_redis": {"host": "os.environ/REDIS_HOST", "port": "os.environ/REDIS_PORT"},
                },
            }
        )
    )
    with (
        httpx.Client() as client,
        owned_proxy(
            Gateway(client, token_urlsafe(32), "https://upstream.example"),
            tmp_path,
            {},
            config=config,
            state=OwnedState.PRIVATE,
            workers=2,
        ) as gateway,
    ):
        yield gateway


def test_only_the_reserving_key_can_publish_the_uploaded_report_once(artifact_gateway: Gateway) -> None:
    gateway: Final = artifact_gateway
    with gateway.scenario() as scenario:
        owner = scenario.user()
        key = scenario.key(user_id=owner)
        caller = McpCaller(gateway, key, "mcp")
        other = McpCaller(gateway, scenario.key(user_id=owner), "mcp")
        assert _TOOL in caller.list_tools().tools
        page = b'<h1>Report</h1><img src="images/chart.png">'
        png = (Path(__file__).resolve().parents[2] / "white_100x100.png").read_bytes()
        files = [("report.html", page), ("images/chart.png", png)]
        manifest = [{"name": name, "size": len(data), "sha256": sha256(data).hexdigest()} for name, data in files]
        unreserved = gateway.client.post(
            "/public/artifact/upload", params={"upload_id": "0" * 32}, files={"files": files[0]}
        )
        assert unreserved.status_code == 404
        reserved = caller.call(_TOOL, {**_TARGET, "files": manifest})
        assert reserved.ok and reserved.text
        upload = json.loads(reserved.text)
        finish = {**_TARGET, "upload_id": upload["upload_id"]}
        path = upload["upload_path"]
        assert not caller.call(_TOOL, finish).ok
        assert gateway.client.post(path, content=page).status_code == 415
        assert gateway.client.post(path, files={"files": files[0]}).status_code == 400
        assert gateway.client.post(path, files={"files": ("too-big.html", b"x" * 100_000)}).status_code == 400
        assert (
            gateway.client.post(
                path, files=[("files", files[0]), ("files", ("chart.png", bytes([png[0] ^ 1]) + png[1:]))]
            ).status_code
            == 400
        )
        parts = [("files", part) for part in files]
        staged = gateway.client.post(path, files=parts)
        assert staged.status_code == 200 and staged.json() == {"upload_id": upload["upload_id"]}
        assert gateway.client.post(path, files=parts).status_code == 404
        assert not other.call(_TOOL, finish).ok
        with ThreadPoolExecutor(max_workers=2) as pool:
            outcomes = tuple(pool.map(lambda _: caller.call(_TOOL, finish), range(2)))
        (published,) = (outcome for outcome in outcomes if outcome.ok)
        assert published.text and all(outcome.status == 200 for outcome in outcomes)
        artifact = json.loads(published.text)
        assert artifact["visibility"] == "private" and artifact["owner_user_id"] == owner
        opened = gateway.request("GET", f"/artifact/{artifact['artifact_id']}", key=key)
        assert opened.status_code == 200
        expected = page.replace(b"images/chart.png", b"data:image/png;base64," + b64encode(png))
        assert opened.json()["source"] == {"format": "html", "content": expected.decode()}
        assert not caller.call(_TOOL, finish).ok


def test_rate_limited_publish_can_retry_the_same_large_utf8_upload(artifact_gateway: Gateway) -> None:
    gateway: Final = artifact_gateway
    with gateway.scenario() as scenario:
        key = scenario.key(user_id=scenario.user(), mcp_rpm_limit={"artifacts": 1})
        caller = McpCaller(gateway, key, "mcp")
        page = "<p>café</p>".encode() + b" " * (1024 * 1024)
        report = {"name": "report.html", "size": len(page), "sha256": sha256(page).hexdigest()}
        reserved = caller.call(_TOOL, {**_TARGET, "files": [report]})
        assert reserved.ok and reserved.text
        upload = json.loads(reserved.text)
        staged = gateway.client.post(upload["upload_path"], files={"files": ("report.html", page)})
        assert staged.status_code == 200
        finish = {**_TARGET, "upload_id": upload["upload_id"]}
        limited = caller.call(_TOOL, finish)
        assert not limited.ok and "mcp_per_key" in limited.raw
        gateway.post("/key/update", {"key": key, "mcp_rpm_limit": {"artifacts": 20}})
        published = caller.call(_TOOL, finish)
        assert published.ok and published.text
        opened = gateway.request("GET", f"/artifact/{json.loads(published.text)['artifact_id']}", key=key)
        assert opened.status_code == 200 and opened.json()["source"]["content"].encode() == page
        assert not caller.call(_TOOL, finish).ok
