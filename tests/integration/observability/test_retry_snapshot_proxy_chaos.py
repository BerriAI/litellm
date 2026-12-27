from __future__ import annotations

import json
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Final

import httpx2 as httpx
import yaml
from integration._support.client import Gateway, eventually
from integration._support.database import read_rows
from integration._support.process import owned_proxy_process
from integration._support.wire import Reply, Request, wire_server
from test_retry_snapshot_proxy import _thinking_messages, _UpstreamTracker


class _ChaosSink:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.status_code = 200
        self.gate = threading.Event()
        self.gate.set()
        self.entered = threading.Event()
        self.delivered_ids: list[str] = []  # mutable-ok: chaos sink capture
        self.failed_attempts = 0

    def handle(self, request: Request) -> Reply:
        self.entered.set()
        self.gate.wait(timeout=15)
        with self._lock:
            code = self.status_code
        if code >= 400:
            with self._lock:
                self.failed_attempts += 1
            return Reply(status=code, body=b'{"error":"sink_down"}')
        try:
            payload = json.loads(request.body)
        except json.JSONDecodeError:
            payload = []
        items = payload if isinstance(payload, list) else [payload]
        with self._lock:
            for item in items:
                if isinstance(item, dict) and isinstance(item.get("id"), str):
                    self.delivered_ids.append(item["id"])
        return Reply(status=200, body=b'{"ok":true}')

    def counts_by_id(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        with self._lock:
            for rid in self.delivered_ids:
                counts[rid] = counts.get(rid, 0) + 1
        return counts


def _send_endpoint(
    base_url: str, key: str, anthropic_model: str, openai_model: str, kind: str, marker: str
) -> tuple[int, str | None]:
    if kind == "messages":
        resp = httpx.post(
            f"{base_url}/v1/messages",
            headers={"x-api-key": key, "anthropic-version": "2023-06-01"},
            json={"model": anthropic_model, "max_tokens": 64, "messages": _thinking_messages(marker)},
            timeout=30,
        )
        return resp.status_code, resp.json().get("id") if resp.status_code == 200 else None
    if kind == "messages-stream":
        msg_id: str | None = None
        with httpx.stream(
            "POST",
            f"{base_url}/v1/messages",
            headers={"x-api-key": key, "anthropic-version": "2023-06-01"},
            json={"model": anthropic_model, "max_tokens": 64, "stream": True, "messages": _thinking_messages(marker)},
            timeout=30,
        ) as resp:
            status = resp.status_code
            for line in resp.iter_lines():
                if line.startswith("data: ") and '"message_start"' in line:
                    data = json.loads(line[6:])
                    msg_id = data.get("message", {}).get("id")
        return status, msg_id
    if kind == "chat":
        resp = httpx.post(
            f"{base_url}/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={"model": openai_model, "messages": [{"role": "user", "content": f"chat {marker}"}]},
            timeout=30,
        )
        return resp.status_code, resp.json().get("id") if resp.status_code == 200 else None
    if kind == "chat-stream":
        chat_id: str | None = None
        with httpx.stream(
            "POST",
            f"{base_url}/v1/chat/completions",
            headers={"Authorization": f"Bearer {key}"},
            json={"model": openai_model, "stream": True, "messages": [{"role": "user", "content": f"stream {marker}"}]},
            timeout=30,
        ) as resp:
            status = resp.status_code
            for line in resp.iter_lines():
                if line.startswith("data: ") and line != "data: [DONE]":
                    chunk = json.loads(line[6:])
                    if isinstance(chunk.get("id"), str):
                        chat_id = chunk["id"]
        return status, chat_id
    resp = httpx.post(
        f"{base_url}/v1/responses",
        headers={"Authorization": f"Bearer {key}"},
        json={"model": openai_model, "input": f"responses {marker}"},
        timeout=30,
    )
    return resp.status_code, resp.json().get("id") if resp.status_code == 200 else None


def _build_chaos_config(tmp_path: Path, upstream_url: str, anthropic_model: str, openai_model: str) -> Path:
    config: Final = yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
    config["model_list"] = [
        {
            "model_name": anthropic_model,
            "litellm_params": {
                "model": "anthropic/claude-sonnet-4-6",
                "api_base": upstream_url,
                "api_key": "synthetic-anthropic-key",
            },
        },
        {
            "model_name": openai_model,
            "litellm_params": {
                "model": "openai/gpt-4o-mini",
                "api_base": upstream_url + "/v1",
                "api_key": "synthetic-openai-key",
            },
        },
    ]
    config["litellm_settings"] = {
        **config.get("litellm_settings", {}),
        "callbacks": ["generic_api"],
        "DEFAULT_FLUSH_INTERVAL_SECONDS": 1,
    }
    path: Final = tmp_path / "chaos_proxy.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


def test_chaos_sink_outage_slow_sink_and_worker_kill_preserve_serving_and_spend_rows(
    gateway: Gateway, tmp_path: Path
) -> None:
    upstream_tracker: Final = _UpstreamTracker()
    sink_state: Final = _ChaosSink()
    anthropic_model: Final = "chaos-claude-retry"
    openai_model: Final = "chaos-openai-retry"
    endpoints: Final = ("messages", "messages-stream", "chat", "chat-stream", "responses")

    with wire_server(upstream_tracker.handle) as upstream, wire_server(sink_state.handle) as sink:
        cfg_path: Final = _build_chaos_config(tmp_path, upstream.url, anthropic_model, openai_model)
        with owned_proxy_process(
            gateway,
            tmp_path,
            {"GENERIC_LOGGER_ENDPOINT": sink.url},
            config=cfg_path,
            workers=2,
        ) as owned:
            workers: Final = eventually(owned.worker_pids, lambda pids: len(pids) == 2, seconds=20)
            base_url: Final = str(owned.gateway.client.base_url).rstrip("/")
            database_url: Final = owned.gateway.database_url
            with owned.gateway.scenario() as scenario:
                key: Final = scenario.key(models=[anthropic_model, openai_model])

                sink_state.status_code = 503
                outage_work: Final = tuple(
                    (endpoints[i % len(endpoints)], f"outage-{i}-{uuid.uuid4().hex}") for i in range(20)
                )
                with ThreadPoolExecutor(max_workers=8) as pool:
                    outage_results: Final = list(
                        pool.map(
                            lambda item: _send_endpoint(base_url, key, anthropic_model, openai_model, item[0], item[1]),
                            outage_work,
                        )
                    )
                assert all(status == 200 and rid is not None for status, rid in outage_results), outage_results
                outage_ids: Final = frozenset(rid for _, rid in outage_results if rid is not None)
                assert len(outage_ids) == 20
                eventually(
                    lambda: {
                        str(row["request_id"])
                        for row in read_rows(
                            'SELECT request_id FROM "LiteLLM_SpendLogs" WHERE request_id = ANY(%s)',
                            (list(outage_ids),),
                            database_url=database_url,
                        )
                    },
                    lambda found: found == outage_ids,
                    seconds=40,
                )
                eventually(lambda: sink_state.failed_attempts, lambda count: count > 0, seconds=15)

                sink_state.status_code = 200
                sink_state.gate.clear()
                sink_state.entered.clear()
                slow_work: Final = tuple(
                    (endpoints[i % len(endpoints)], f"slow-{i}-{uuid.uuid4().hex}") for i in range(6)
                )
                try:
                    with ThreadPoolExecutor(max_workers=6) as pool:
                        futures: Final = [
                            pool.submit(_send_endpoint, base_url, key, anthropic_model, openai_model, kind, marker)
                            for kind, marker in slow_work
                        ]
                        slow_results: Final = [fut.result(timeout=30) for fut in futures]
                    assert all(status == 200 and rid is not None for status, rid in slow_results), slow_results
                    eventually(sink_state.entered.is_set, bool, seconds=15)
                finally:
                    sink_state.gate.set()
                slow_ids: Final = frozenset(rid for _, rid in slow_results if rid is not None)
                eventually(
                    lambda: sink_state.counts_by_id(),
                    lambda counts: all(counts.get(rid, 0) == 1 for rid in slow_ids),
                    seconds=25,
                )

                victim_pid: Final = sorted(workers)[0]
                replacement_pid: Final = owned.kill_worker(victim_pid)
                assert replacement_pid != victim_pid

                survivor_work: Final = tuple(
                    (endpoints[i % len(endpoints)], f"survivor-{i}-{uuid.uuid4().hex}") for i in range(10)
                )
                with ThreadPoolExecutor(max_workers=5) as pool:
                    survivor_results: Final = list(
                        pool.map(
                            lambda item: _send_endpoint(base_url, key, anthropic_model, openai_model, item[0], item[1]),
                            survivor_work,
                        )
                    )
                assert all(status == 200 and rid is not None for status, rid in survivor_results), survivor_results
                survivor_ids: Final = frozenset(rid for _, rid in survivor_results if rid is not None)
                eventually(
                    lambda: {
                        str(row["request_id"])
                        for row in read_rows(
                            'SELECT request_id FROM "LiteLLM_SpendLogs" WHERE request_id = ANY(%s)',
                            (list(survivor_ids),),
                            database_url=database_url,
                        )
                    },
                    lambda found: found == survivor_ids,
                    seconds=40,
                )
