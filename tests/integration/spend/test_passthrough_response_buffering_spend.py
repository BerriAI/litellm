import json
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Final

import pytest
import yaml
from integration._support.client import Gateway, JsonValue, eventually, gateway_from_environment
from integration._support.database import read_rows
from integration._support.forward_proxy import tunnelling_forward_proxy
from integration._support.process import owned_proxy
from integration._support.tls import server_context, write_self_signed_cert
from integration._support.wire import Reply, Request, wire_server

_CHATGPT_HOST: Final = "chatgpt.com"
_IMAGE_MODEL: Final = "gpt-image-2.6-sunburst"
_MANAGEMENT_ROUTE: Final = "/config/pass_through_endpoint"
_MAX_LOGGED_BYTES: Final = 512


@dataclass(frozen=True, slots=True)
class _PassthroughRig:
    proxy: Gateway
    upstream_url: str


def _make_sse_stream(first_marker: str, middle_marker: str, last_marker: str) -> tuple[bytes, ...]:
    first: Final = f'event: start\ndata: {{"marker": "{first_marker}", "pad": "{"h" * 240}"}}\n\n'.encode()
    middle: Final = tuple(
        f'event: delta\ndata: {{"marker": "{middle_marker}", "i": {index}, "pad": "{"x" * 160}"}}\n\n'.encode()
        for index in range(20)
    )
    last: Final = f'event: done\ndata: {{"pad": "{"t" * 240}", "marker": "{last_marker}"}}\n\n'.encode()
    return (first, *middle, last)


def _upstream_handler(request: Request) -> Reply:
    payload: Final[dict[str, object]] = json.loads(request.body) if request.body else {}
    if request.target.startswith("/stream"):
        first_marker = str(payload.get("first_marker", "first"))
        middle_marker = str(payload.get("middle_marker", "middle"))
        last_marker = str(payload.get("last_marker", "last"))
        return Reply(
            content_type="text/event-stream",
            chunks=_make_sse_stream(first_marker, middle_marker, last_marker),
        )
    if request.target.startswith("/json-large"):
        marker = str(payload.get("marker", "large"))
        body = json.dumps({"marker": marker, "b64_json": "A" * 4096}).encode()
        return Reply(content_type="application/json", body=body)
    if request.target.startswith("/json-small"):
        marker = str(payload.get("marker", "small"))
        body = json.dumps({"marker": marker, "ok": True}).encode()
        return Reply(content_type="application/json", body=body)
    return Reply(status=404, body=b'{"error": "not found"}')


def _codex_handler(request: Request) -> Reply:
    if request.target.startswith("/backend-api/codex/images/generations"):
        body = json.dumps(
            {
                "created": 1700000000,
                "data": [
                    {
                        "b64_json": "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
                    }
                ],
                "usage": {
                    "input_tokens": 100,
                    "output_tokens": 500,
                    "total_tokens": 600,
                    "input_tokens_details": {"text_tokens": 100, "image_tokens": 0},
                },
            }
        ).encode()
        return Reply(content_type="application/json", body=body)
    return Reply(status=404, body=b'{"error": "not found"}')


@pytest.fixture(scope="module")
def passthrough_rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[_PassthroughRig]:
    directory: Final = tmp_path_factory.mktemp("passthrough-buffering")
    certificate, key = write_self_signed_cert(directory, (_CHATGPT_HOST,))
    with (
        wire_server(_upstream_handler) as upstream,
        wire_server(_codex_handler, tls=server_context(certificate, key)) as codex_wire,
        tunnelling_forward_proxy(int(codex_wire.url.rsplit(":", 1)[1])) as tunnel,
        gateway_from_environment() as base,
    ):
        shared: Final = yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
        config_path: Final = directory / "passthrough-buffering.yaml"
        config_path.write_text(
            yaml.safe_dump(
                {
                    **shared,
                    "litellm_settings": {
                        **shared["litellm_settings"],
                        "pass_through_max_logged_response_bytes": _MAX_LOGGED_BYTES,
                    },
                    "general_settings": {
                        **shared["general_settings"],
                        "store_prompts_in_spend_logs": True,
                        "pass_through_endpoints": [
                            {
                                "path": "/stream-bounded",
                                "target": upstream.url + "/stream",
                                "auth": True,
                                "cost_per_request": 0.03,
                            },
                            {
                                "path": "/json-bounded",
                                "target": upstream.url + "/json-large",
                                "auth": True,
                                "cost_per_request": 0.05,
                            },
                            {
                                "path": "/no-log-body-json",
                                "target": upstream.url + "/json-small",
                                "auth": True,
                                "cost_per_request": 0.02,
                                "log_body": False,
                            },
                            {
                                "path": "/no-log-body-stream",
                                "target": upstream.url + "/stream",
                                "auth": True,
                                "cost_per_request": 0.02,
                                "log_body": False,
                            },
                            {
                                "path": "/codex",
                                "target": f"https://{_CHATGPT_HOST}/backend-api/codex",
                                "auth": True,
                                "include_subpath": True,
                            },
                        ],
                    },
                }
            )
        )
        tunnel_env: Final = {
            "HTTPS_PROXY": tunnel.url,
            "https_proxy": tunnel.url,
            "NO_PROXY": "127.0.0.1,localhost",
            "no_proxy": "127.0.0.1,localhost",
            "SSL_CERT_FILE": str(certificate),
        }
        with owned_proxy(base, directory, tunnel_env, config=config_path, workers=2) as proxy:
            yield _PassthroughRig(proxy=proxy, upstream_url=upstream.url)


def _spend_row_for_key(proxy: Gateway, key: str) -> dict[str, JsonValue]:
    rows: Final = eventually(
        lambda: read_rows(
            'SELECT spend, call_type, status, response, messages FROM "LiteLLM_SpendLogs" WHERE api_key=%s',
            (sha256(key.encode()).hexdigest(),),
            database_url=proxy.database_url,
        ),
        lambda values: len(values) == 1,
        seconds=70,
    )
    return rows[0]


def test_streamed_passthrough_response_is_bounded_for_logging_while_relaying_every_byte(
    passthrough_rig: _PassthroughRig,
) -> None:
    first_marker: Final = f"first-{uuid.uuid4().hex}"
    middle_marker: Final = f"middle-{uuid.uuid4().hex}"
    last_marker: Final = f"last-{uuid.uuid4().hex}"
    expected_bytes: Final = b"".join(_make_sse_stream(first_marker, middle_marker, last_marker))
    with passthrough_rig.proxy.scenario() as scenario:
        key: Final = scenario.key(allowed_passthrough_routes=["/stream-bounded"])
        with passthrough_rig.proxy.client.stream(
            "POST",
            "/stream-bounded",
            json={
                "stream": True,
                "first_marker": first_marker,
                "middle_marker": middle_marker,
                "last_marker": last_marker,
            },
            headers={"Authorization": f"Bearer {key}"},
        ) as response:
            assert response.status_code == 200
            received = b"".join(response.iter_raw())

        assert received == expected_bytes
        row: Final = _spend_row_for_key(passthrough_rig.proxy, key)
        assert row["status"] == "success", row
        serialized_response: Final = json.dumps(row["response"])
        assert first_marker in serialized_response, serialized_response[:400]
        assert last_marker in serialized_response, serialized_response[-400:]
        assert middle_marker not in serialized_response, serialized_response[:400]


def test_non_streamed_oversized_json_passthrough_response_is_not_retained_in_spend_logs(
    passthrough_rig: _PassthroughRig,
) -> None:
    marker: Final = f"large-json-{uuid.uuid4().hex}"
    with passthrough_rig.proxy.scenario() as scenario:
        key: Final = scenario.key(allowed_passthrough_routes=["/json-bounded"])
        response: Final = passthrough_rig.proxy.request("POST", "/json-bounded", {"marker": marker}, key=key)
        assert response.status_code == 200, response.text
        assert response.json() == {"marker": marker, "b64_json": "A" * 4096}

        row: Final = _spend_row_for_key(passthrough_rig.proxy, key)
        assert row["status"] == "success", row
        assert float(row["spend"]) == pytest.approx(0.05), row
        serialized_response: Final = json.dumps(row["response"])
        assert marker not in serialized_response, serialized_response[:400]


def test_passthrough_log_body_false_skips_body_logging_and_still_records_spend(
    passthrough_rig: _PassthroughRig,
) -> None:
    json_marker: Final = f"nolog-json-{uuid.uuid4().hex}"
    stream_marker: Final = f"nolog-stream-{uuid.uuid4().hex}"
    with passthrough_rig.proxy.scenario() as scenario:
        json_key: Final = scenario.key(allowed_passthrough_routes=["/no-log-body-json"])
        json_resp: Final = passthrough_rig.proxy.request(
            "POST", "/no-log-body-json", {"marker": json_marker}, key=json_key
        )
        assert json_resp.status_code == 200, json_resp.text
        assert json_resp.json() == {"marker": json_marker, "ok": True}

        json_row: Final = _spend_row_for_key(passthrough_rig.proxy, json_key)
        assert json_row["status"] == "success", json_row
        assert float(json_row["spend"]) == pytest.approx(0.02), json_row
        assert json_marker not in json.dumps(json_row["response"]), json_row
        assert json_marker not in json.dumps(json_row["messages"]), json_row

        stream_key: Final = scenario.key(allowed_passthrough_routes=["/no-log-body-stream"])
        with passthrough_rig.proxy.client.stream(
            "POST",
            "/no-log-body-stream",
            json={
                "stream": True,
                "first_marker": stream_marker,
                "middle_marker": stream_marker,
                "last_marker": stream_marker,
            },
            headers={"Authorization": f"Bearer {stream_key}"},
        ) as stream_resp:
            assert stream_resp.status_code == 200
            relayed = b"".join(stream_resp.iter_raw())
        assert stream_marker.encode() in relayed

        stream_row: Final = _spend_row_for_key(passthrough_rig.proxy, stream_key)
        assert stream_row["status"] == "success", stream_row
        assert float(stream_row["spend"]) == pytest.approx(0.02), stream_row
        assert stream_marker not in json.dumps(stream_row["response"]), stream_row

        route: Final = f"/api-nolog-{uuid.uuid4().hex[:8]}"
        created: Final = passthrough_rig.proxy.request(
            "POST",
            _MANAGEMENT_ROUTE,
            {"path": route, "target": passthrough_rig.upstream_url + "/json-small", "log_body": False},
        )
        assert created.status_code == 200, created.text
        endpoint_id: Final = created.json()["endpoints"][0]["id"]
        scenario.cleanups.callback(
            lambda: passthrough_rig.proxy.request("DELETE", _MANAGEMENT_ROUTE, params={"endpoint_id": str(endpoint_id)})
        )
        stored: Final = passthrough_rig.proxy.request("GET", _MANAGEMENT_ROUTE, params={"endpoint_id": endpoint_id})
        assert stored.status_code == 200, stored.text
        assert stored.json()["endpoints"][0].get("log_body") is False


def test_codex_passthrough_image_generation_tracks_spend(
    passthrough_rig: _PassthroughRig,
) -> None:
    with passthrough_rig.proxy.scenario() as scenario:
        key: Final = scenario.key(allowed_passthrough_routes=["/codex"])
        response: Final = passthrough_rig.proxy.request(
            "POST",
            "/codex/images/generations",
            {"model": _IMAGE_MODEL, "prompt": "a tiny square"},
            key=key,
        )
        assert response.status_code == 200, response.text
        assert len(response.json()["data"]) == 1

        row: Final = _spend_row_for_key(passthrough_rig.proxy, key)
        assert row["status"] == "success", row
        assert row["call_type"] == "passthrough-image-generation", row
        import litellm

        model_info: Final = litellm.model_cost[_IMAGE_MODEL]
        expected_spend: Final = 100 * float(model_info["input_cost_per_token"]) + 500 * float(
            model_info["output_cost_per_image_token"]
        )
        assert float(row["spend"]) == pytest.approx(expected_spend), row
