import json
from collections.abc import Iterator
from pathlib import Path
from typing import Final

import pytest
import yaml
from pydantic import JsonValue

from tests.integration._support.client import Gateway, eventually, object_value
from tests.integration._support.database import read_rows
from tests.integration._support.process import OwnedState, owned_proxy
from tests.integration._support.wire import Reply, Request, Wire, wire_server

_FIRST: Final = "order-proof-first-upstream-error"
_LATER: Final = "order-proof-later-upstream-error"
_UNAVAILABLE: Final = "No deployments available for the first upstream"
_FIRST_BY_LEG: Final = {"first": _FIRST, "unavailable": _UNAVAILABLE}


def _upstream(request: Request) -> Reply:
    marker: Final = _FIRST_BY_LEG.get(request.target.split("/", 2)[1], _LATER)
    return Reply(status=400, body=json.dumps({"error": {"message": marker, "type": "invalid_request_error"}}).encode())


def _deployment(upstream: str, group: str, leg: str, order: int | None = None) -> dict[str, JsonValue]:
    return {
        "model_name": group,
        "model_info": {"id": f"{group}-{leg}"},
        "litellm_params": {
            "model": "openai/gpt-4o-mini",
            "api_base": f"{upstream}/{leg}",
            "api_key": "<API_KEY>",
            **({"order": order} if order is not None else {}),
        },
    }


@pytest.fixture(scope="module")
def order_proxy(session_gateway: Gateway, tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[Gateway, Wire]]:
    directory: Final = tmp_path_factory.mktemp("order-failover")
    config: Final = directory / "order-failover.yaml"
    with wire_server(_upstream) as wire:
        config.write_text(
            yaml.safe_dump(
                {
                    "model_list": [
                        _deployment(wire.url, "ordered", "first", 1),
                        _deployment(wire.url, "ordered", "later", 2),
                        _deployment(wire.url, "report-status", "unavailable", 1),
                        _deployment(wire.url, "report-status", "later", 2),
                        _deployment(wire.url, "cross-group", "first"),
                        _deployment(wire.url, "backup", "later"),
                    ],
                    "litellm_settings": {"expose_router_debug_in_errors": True},
                    "general_settings": {
                        "coordination_redis": {"host": "os.environ/REDIS_HOST", "port": "os.environ/REDIS_PORT"}
                    },
                    "router_settings": {
                        "redis_host": "os.environ/REDIS_HOST",
                        "redis_port": "os.environ/REDIS_PORT",
                        "num_retries": 0,
                        "disable_cooldowns": True,
                        "fallbacks": [{"cross-group": ["backup"]}],
                    },
                }
            )
        )
        with owned_proxy(session_gateway, directory, {}, config=config, workers=2, state=OwnedState.PRIVATE) as proxy:
            yield proxy, wire


@pytest.mark.parametrize(
    ("group", "endpoint", "payload", "upstream_route", "model_id", "first_leg", "first_marker"),
    [
        (
            "ordered",
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "hi"}]},
            "chat/completions",
            "ordered-later",
            "first",
            _FIRST,
        ),
        ("ordered", "/v1/responses", {"input": "hi", "stream": True}, "responses", "ordered-later", "first", _FIRST),
        (
            "cross-group",
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "hi"}]},
            "chat/completions",
            "backup-later",
            "first",
            _FIRST,
        ),
        (
            "report-status",
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "hi"}]},
            "chat/completions",
            "report-status-later",
            "unavailable",
            _UNAVAILABLE,
        ),
        (
            "report-status",
            "/v1/responses",
            {"input": "hi", "stream": True},
            "responses",
            "report-status-later",
            "unavailable",
            _UNAVAILABLE,
        ),
    ],
    ids=[
        "ordered-chat",
        "ordered-streamed-responses",
        "cross-group-chat",
        "ordered-chat-with-unavailable-diagnostic",
        "ordered-streamed-responses-with-unavailable-diagnostic",
    ],
)
def test_failed_failover_reports_both_upstream_errors_on_wire_and_in_spend_logs(
    order_proxy: tuple[Gateway, Wire],
    group: str,
    endpoint: str,
    payload: dict[str, JsonValue],
    upstream_route: str,
    model_id: str,
    first_leg: str,
    first_marker: str,
) -> None:
    proxy, wire = order_proxy
    response: Final = proxy.request("POST", endpoint, {"model": group, **payload})

    assert tuple(
        request.target
        for request in wire.drain()
        if request.method == "POST" and request.target.endswith(f"/{upstream_route}")
    ) == (
        f"/{first_leg}/{upstream_route}",
        f"/later/{upstream_route}",
    )
    assert response.status_code == 400, response.text
    assert response.headers["x-litellm-model-id"] == model_id
    message: Final = str(object_value(object_value(response.json())["error"])["message"])
    assert first_marker in message and _LATER in message and message.index(first_marker) < message.index(_LATER), (
        message
    )

    assert proxy.database_url is not None
    rows: Final = eventually(
        lambda: read_rows(
            """SELECT metadata->'error_information'->>'error_message' AS message
               FROM "LiteLLM_SpendLogs" WHERE request_id=%s""",
            (response.headers["x-litellm-call-id"],),
            database_url=proxy.database_url,
        ),
        lambda values: len(values) == 1,
        seconds=70,
    )
    stored: Final = str(rows[0]["message"])
    assert first_marker in stored and _LATER in stored and stored.index(first_marker) < stored.index(_LATER), stored
