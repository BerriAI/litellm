"""Run by test_slack_alerting_delivery.py in an interpreter that has no FastAPI. Prints what arrived, as JSON."""

from __future__ import annotations

import asyncio
import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import ModuleType
from typing import Final
from uuid import UUID

from pydantic import TypeAdapter, ValidationError

from litellm import Router
from litellm.integrations.SlackAlerting.slack_alerting import SlackAlerting
from litellm.types.integrations.slack_alerting import AgentChangeAlertType, AgentChangeEvent, ConfigurableAlertType
from litellm.types.router import AlertingConfig

_COMPLETION: Final = {
    "id": "c",
    "object": "chat.completion",
    "created": 1,
    "model": "m",
    "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "hi"}}],
}
_received: Final[list[tuple[str, str]]] = []


class _Receiver(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        body: Final = self.rfile.read(int(self.headers["content-length"])).decode()
        if self.path.startswith("/v1/"):
            time.sleep(0.5)
            answer = json.dumps(_COMPLETION).encode()
        else:
            _received.append((self.path, body))
            answer = b"ok"
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(answer)))
        self.end_headers()
        self.wfile.write(answer)

    def log_message(self, format: str, *args: object) -> None:
        pass


def _proxy_setting(on: bool) -> None:
    """Stands in for a proxy's general settings: the real module needs FastAPI, which this process lacks."""
    proxy: Final = ModuleType("litellm.proxy.proxy_server")
    proxy.__dict__["general_settings"] = {"enable_change_requests": on}
    sys.modules[proxy.__name__] = proxy  # test-quality-ok: this script has a process of its own


async def _wait_for(sender: SlackAlerting, count: int) -> None:
    deadline: Final = time.monotonic() + 10
    while len(_received) < count and time.monotonic() < deadline:
        await sender.flush_queue()
        await asyncio.sleep(0.05)


async def _router(base: str) -> None:
    router: Final = Router(
        model_list=[
            {"model_name": "m", "litellm_params": {"model": "openai/m", "api_key": "k", "api_base": base + "/v1"}}
        ],
        alerting_config=AlertingConfig(webhook_url=base + "/slack", alerting_threshold=0.1),
    )
    await router.acompletion(model="m", messages=[{"role": "user", "content": "hi"}])
    assert router.slack_alerting_logger is not None
    await _wait_for(router.slack_alerting_logger, 1)


async def _change_alert(base: str) -> None:
    _proxy_setting(True)
    os.environ["WEBHOOK_URL"] = base + "/webhook"  # test-quality-ok: this script has a process of its own
    sender: Final = SlackAlerting(
        alerting=["slack", "webhook"],
        default_webhook_url=base + "/slack",
        alert_to_webhook_url={AgentChangeAlertType.agent_change_proposed: ""},
        batch_size=1,
    )
    sender.change_alerts.enqueue(
        AgentChangeEvent(
            event=AgentChangeAlertType.agent_change_proposed,
            proposal_id=UUID(int=7),
            agent_name="support",
            actor="ana",
            status="proposed",
            version=None,
        )
    )
    await _wait_for(sender, 2)


def _setting() -> None:
    adapter: Final = TypeAdapter(ConfigurableAlertType)
    for value in ("true", "false"):
        _proxy_setting(value == "true")
        try:
            _received.append((value, str(adapter.validate_python("agent_change_decided"))))
        except ValidationError:
            _received.append((value, "refused"))


async def _main(path: str) -> None:
    server: Final = ThreadingHTTPServer(("127.0.0.1", 0), _Receiver)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base: Final = f"http://127.0.0.1:{server.server_port}"
    if path == "router":
        await _router(base)
    elif path == "change_alert":
        await _change_alert(base)
    else:
        _setting()
    server.shutdown()
    print(json.dumps(sorted(_received)))


if __name__ == "__main__":
    asyncio.run(_main(sys.argv[1]))
