"""Server accounts stay out of OTEL v1 spans."""

import json
import uuid
from collections.abc import Iterator
from typing import Final

import pytest
from integration._support.auth_accounts import Cluster, account_cluster, use_cluster_database
from integration._support.auth_profiles import bearer_profile
from integration._support.client import eventually
from integration._support.otlp_sink import SpanSinks, owned_sinks, recorded_spans
from pydantic import JsonValue


@pytest.fixture(scope="module")
def watched(tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[Cluster, SpanSinks]]:
    with (
        owned_sinks(tmp_path_factory.mktemp("account-spans")) as sinks,
        account_cluster(
            tmp_path_factory.mktemp("account-exposure"),
            {"OTEL_EXPORTER": "http/json", "OTEL_ENDPOINT": sinks.operator, "OTEL_BSP_SCHEDULE_DELAY": "300"},
            sections={"litellm_settings": {"callbacks": ["otel"]}},
        ) as cluster,
    ):
        yield cluster, sinks


def test_server_write_spans(watched: tuple[Cluster, SpanSinks], monkeypatch: pytest.MonkeyPatch) -> None:
    """POST and PUT /v1/mcp/server, accepted and refused, send no part of additional_auth to a span."""
    cluster, sinks = watched
    use_cluster_database(cluster, monkeypatch)
    pod: Final = cluster.pod
    server: Final = str(uuid.uuid4())
    accounts: Final[list[JsonValue]] = [bearer_profile("spanaccount", "span-canary-token")]
    body: Final[dict[str, JsonValue]] = {
        "server_id": server,
        "server_name": f"span{uuid.uuid4().hex[:8]}",
        "url": "https://upstream.invalid/mcp",
        "transport": "http",
        "additional_auth": accounts,
    }
    writes: Final = (
        ("POST", {**body, "description": "span-created"}, 201),
        ("POST", {**body, "description": "span-taken"}, 400),
        ("PUT", {"server_id": server, "description": "span-edited", "additional_auth": accounts}, 202),
        ("PUT", {"server_id": str(uuid.uuid4()), "description": "span-missing", "additional_auth": accounts}, 404),
    )

    def spans() -> tuple[tuple[str, str], ...]:
        return tuple((str(span["name"]), json.dumps(span["attributes"])) for span in recorded_spans(sinks.operator)[1])

    def written(seen: tuple[tuple[str, str], ...]) -> bool:
        names: Final = tuple(name for name, _ in seen)
        return names.count("add_mcp_server") >= 2 and names.count("edit_mcp_server") >= 2

    with pod.scenario() as scenario:
        scenario.cleanups.callback(pod.request, "DELETE", f"/v1/mcp/server/{server}")
        for method, sent, expected in writes:
            response: Final = pod.request(method, "/v1/mcp/server", sent)
            assert response.status_code == expected, response.text
        eventually(spans, written, seconds=30)

    attributes: Final = "".join(dumped for _, dumped in spans())
    for exposed in ("additional_auth", "spanaccount", "span-canary-token"):
        assert exposed not in attributes, exposed
