"""Accounts and their assignments stay out of Slack management alerts and OTEL v1 spans."""

import json
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Final

import pytest
from integration._support.auth_accounts import Cluster, account_cluster, tickets_server, use_cluster_database
from integration._support.client import JSON_OBJECT, eventually
from integration._support.otlp_sink import SpanSinks, owned_sinks, recorded_spans
from integration._support.wire import Reply, Wire, wire_server
from pydantic import JsonValue

_ACCOUNT: Final = "canaryaccount"
_EVENTS: Final = ("New Virtual Key Created", "Virtual Key Updated", "New Team Created", "Team Updated")
_ROUTES: Final = ("/key/generate", "/key/update", "/team/new", "/team/update", "/key/info")


@dataclass(frozen=True, slots=True)
class Watched:
    cluster: Cluster
    alerts: Wire
    sinks: SpanSinks


@pytest.fixture(scope="module")
def watched(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Watched]:
    with (
        owned_sinks(tmp_path_factory.mktemp("assignment-spans")) as sinks,
        wire_server(lambda request: Reply(body=b"ok", content_type="text/plain")) as alerts,
        account_cluster(
            tmp_path_factory.mktemp("assignment-exposure"),
            {
                "SLACK_WEBHOOK_URL": alerts.url,
                "DEFAULT_FLUSH_INTERVAL_SECONDS": "1",
                "OTEL_EXPORTER": "http/json",
                "OTEL_ENDPOINT": sinks.operator,
                "OTEL_BSP_SCHEDULE_DELAY": "300",
            },
            sections={
                "litellm_settings": {"callbacks": ["otel"]},
                "general_settings": {
                    "alerting": ["slack"],
                    "alert_types": [
                        "new_virtual_key_created",
                        "virtual_key_updated",
                        "new_team_created",
                        "team_updated",
                    ],
                },
            },
        ) as cluster,
    ):
        yield Watched(cluster, alerts, sinks)


def test_alerts_and_spans(watched: Watched, monkeypatch: pytest.MonkeyPatch) -> None:
    use_cluster_database(watched.cluster, monkeypatch)
    pod: Final = watched.cluster.pod
    alerted: tuple[str, ...] = ()  # rebind-ok: the alert sink hands each request out once

    def texts() -> tuple[str, ...]:
        nonlocal alerted
        alerted = (*alerted, *(str(JSON_OBJECT.validate_json(r.body).get("text")) for r in watched.alerts.drain()))
        return alerted

    def attributes() -> str:
        return json.dumps([span["attributes"] for span in recorded_spans(watched.sinks.operator)[1]])

    def span_names() -> str:
        return json.dumps([(span["name"], span["attributes"]) for span in recorded_spans(watched.sinks.operator)[1]])

    with pod.scenario() as scenario, tickets_server(scenario, _ACCOUNT) as tickets:
        server: Final = tickets.server
        permission: Final[dict[str, JsonValue]] = {
            "mcp_servers": [server],
            "mcp_auth_profiles": {server: _ACCOUNT},
        }
        key: Final = scenario.key(object_permission=permission, key_alias=f"exposure-{uuid.uuid4().hex}")
        team: Final = scenario.team(object_permission=permission)
        for path, body in (
            ("/key/update", {"key": key, "object_permission": permission}),
            ("/team/update", {"team_id": team, "object_permission": permission}),
        ):
            response = pod.request("POST", path, body)
            assert response.status_code == 200, response.text
        info: Final = pod.request("GET", f"/key/info?key={key}")
        assert info.status_code == 200 and _ACCOUNT in info.text, info.text

        eventually(texts, lambda seen: all(any(event in text for text in seen) for event in _EVENTS), seconds=30)
        eventually(span_names, lambda seen: all(route in seen for route in _ROUTES), seconds=30)

    for exposed in (*texts(), attributes()):
        assert _ACCOUNT not in exposed, exposed
        assert "mcp_auth_profiles" not in exposed, exposed


