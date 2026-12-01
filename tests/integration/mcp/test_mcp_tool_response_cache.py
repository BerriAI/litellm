import uuid
from pathlib import Path
from typing import Final

import httpx
import yaml
from integration._support.client import Gateway
from integration._support.mcp import Outcome, _outcome_from_rpc, mcp_peer, tool_calls
from integration._support.process import OwnedState, WorkerHealthcheck, owned_proxy_process


def _call(proxy_url: str, key: str) -> Outcome:
    return _outcome_from_rpc(
        httpx.post(
            f"{proxy_url.rstrip('/')}/mcp",
            headers={"Authorization": f"Bearer {key}", "Accept": "application/json, text/event-stream"},
            json={
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {"name": "math-add", "arguments": {"a": 20, "b": 22}},
            },
            trust_env=False,
        )
    )


def test_cached_response_is_shared_across_workers_but_never_bypasses_tool_permissions(tmp_path: Path) -> None:
    server_id: Final = str(uuid.uuid4())
    config: Final = tmp_path / "cache.yaml"
    master_key: Final = f"sk-{uuid.uuid4().hex}"
    with mcp_peer() as peer, httpx.Client() as client:
        gateway: Final = Gateway(client, master_key, peer.url)
        config.write_text(
            yaml.safe_dump(
                {
                    "model_list": [],
                    "general_settings": {
                        "master_key": master_key,
                        "coordination_redis": {"host": "os.environ/REDIS_HOST", "port": "os.environ/REDIS_PORT"},
                    },
                    "router_settings": {"redis_host": "os.environ/REDIS_HOST", "redis_port": "os.environ/REDIS_PORT"},
                    "mcp_servers": {
                        "math": {
                            "url": peer.url,
                            "transport": "http",
                            "server_id": server_id,
                            "mcp_info": {"tool_response_cache": {"ttl": 300, "tools": ["add"]}},
                        }
                    },
                }
            )
        )
        with (
            owned_proxy_process(
                gateway,
                tmp_path / "proxy",
                {},
                config=config,
                workers=2,
                state=OwnedState.PRIVATE,
                healthcheck=WorkerHealthcheck.LENIENT,
            ) as proxy,
            proxy.gateway.scenario() as scenario,
        ):
            first: Final = scenario.key(object_permission={"mcp_servers": [server_id]})
            second: Final = scenario.key(object_permission={"mcp_servers": [server_id]})
            denied: Final = scenario.key(object_permission={"mcp_servers": []})
            url: Final = str(proxy.gateway.client.base_url)
            worker_a, worker_b = sorted(proxy.worker_pids())
            with proxy.suspended(worker_b):
                miss: Final = _call(url, first)
            with proxy.suspended(worker_a):
                hit: Final = _call(url, second)
                refused: Final = _call(url, denied)
            assert miss.ok and hit.ok and miss.text == hit.text == "42", (miss.raw, hit.raw)
            assert not refused.ok, refused.raw
            calls: Final = tool_calls(peer.drain())
            assert len(calls) == 1, calls
