import hashlib
import json
import threading
from collections.abc import Iterator
from dataclasses import dataclass
from queue import SimpleQueue
from typing import Final

import pytest
from integration._support.client import JSON_OBJECT, Gateway, eventually
from pydantic import JsonValue
from websockets.exceptions import ConnectionClosed, InvalidStatus
from websockets.sync.client import ClientConnection, connect
from websockets.sync.server import ServerConnection, serve

RATE: Final = 0.001
TEXT: Final = "Hello"
COST: Final = len(TEXT) * RATE
SPEND: Final = 'SELECT request_id, spend, metadata FROM "LiteLLM_SpendLogs" WHERE api_key = %s AND spend > 0'


@dataclass(frozen=True, slots=True)
class Peer:
    url: str
    requests: SimpleQueue[tuple[str | None, str | None, str]]
    release: threading.Event


@pytest.fixture
def gnani_peer() -> Iterator[Peer]:
    requests: Final[SimpleQueue[tuple[str | None, str | None, str]]] = SimpleQueue()
    release: Final = threading.Event()

    def answer(connection: ServerConnection) -> None:
        handshake: Final = connection.request
        assert handshake is not None
        assert handshake.path == "/api/v1/tts"
        raw: Final = connection.recv()
        assert isinstance(raw, str)
        requests.put((handshake.headers.get("X-API-Key-ID"), handshake.headers.get("Authorization"), raw))
        body: Final = JSON_OBJECT.validate_json(raw)
        assert body["model"] in ("timbre-v2.5", "timbre-v3.0")
        assert "api_key" not in body
        if body["text"] == "refuse":
            connection.send(json.dumps({"type": "error", "message": "Invalid voice"}))
            return
        connection.send(json.dumps({"type": "start", "request_id": "reused-provider-id"}))
        connection.send(
            json.dumps({"type": "audio", "data": {"chunk_index": 1, "audio": "YXVkaW8=", "is_final": False}})
        )
        if body["text"] == "hold":
            assert release.wait(30), "Client never released the held synthesis"
        if body["text"] == "disconnect":
            return
        final: Final = json.dumps({"type": "complete", "data": {"chunk_index": 2, "audio": "", "is_final": True}})
        complete: Final = json.dumps(
            {"type": "complete", "request_id": "reused-provider-id", "message": "Streaming completed"}
        )
        try:
            for frame in (final, final, complete, complete):
                connection.send(frame)
        except ConnectionClosed:
            return

    with serve(answer, "127.0.0.1", 0) as server:
        worker: Final = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            yield Peer(f"http://127.0.0.1:{server.socket.getsockname()[1]}", requests, release)
        finally:
            release.set()
            server.shutdown()
            worker.join(timeout=5)


def socket(gateway: Gateway, model: str, key: str) -> ClientConnection:
    url: Final = str(gateway.client.base_url).rstrip("/").replace("http://", "ws://")
    return connect(
        f"{url}/gnani/api/v1/tts?model={model}",
        additional_headers={"Authorization": f"Bearer {key}"},
        open_timeout=30,
        close_timeout=5,
    )


def receive_turn(connection: ClientConnection) -> tuple[dict[str, JsonValue], ...]:
    frames: Final[SimpleQueue[dict[str, JsonValue]]] = SimpleQueue()
    while True:
        frame: Final = JSON_OBJECT.validate_json(connection.recv(timeout=30))
        frames.put(frame)
        if frame["type"] == "error" or (frame["type"] == "complete" and "data" not in frame):
            return tuple(frames.get_nowait() for _ in range(frames.qsize()))


def send_turn(connection: ClientConnection, text: str = TEXT) -> tuple[dict[str, JsonValue], ...]:
    connection.send(
        json.dumps(
            {
                "text": text,
                "voice": "Shivani",
                "language": "auto",
                "audio_config": {"container": "raw", "sample_rate": 16000},
            }
        )
    )
    return receive_turn(connection)


@pytest.mark.parametrize("backend", ("timbre-v2.5", "timbre-v3.0"))
def test_sequential_turns_have_independent_connections_and_exact_spend(
    gateway: Gateway, gnani_peer: Peer, backend: str
) -> None:
    with gateway.scenario() as scenario:
        model: Final = scenario.model(
            model=f"gnani/{backend}", api_key="<API_KEY>", api_base=gnani_peer.url, input_cost_per_character=RATE
        )
        key: Final = scenario.key(models=[model])
        with socket(gateway, model, key) as connection:
            for _ in range(3):
                frames: Final = send_turn(connection)
                assert [frame["type"] for frame in frames] == ["start", "audio", "complete", "complete"], frames
        rows: Final = eventually(
            lambda: gateway.rows(SPEND, (hashlib.sha256(key.encode()).hexdigest(),)),
            lambda rows: len(rows) == 3,
            seconds=70,
        )
        assert len({row["request_id"] for row in rows}) == 3
        assert [float(row["spend"]) for row in rows] == pytest.approx([COST] * 3)
        assert all("YXVkaW8=" not in json.dumps(row) for row in rows)
        observed: Final = tuple(gnani_peer.requests.get(timeout=5) for _ in range(3))
        assert all(provider_key == "<API_KEY>" and authorization is None for provider_key, authorization, _ in observed)
        assert all(JSON_OBJECT.validate_json(body)["text"] == TEXT for _, _, body in observed)


def test_a_provider_refusal_refunds_the_turn_and_keeps_the_client_connected(gateway: Gateway, gnani_peer: Peer) -> None:
    with gateway.scenario() as scenario:
        model: Final = scenario.model(
            model="gnani/timbre-v3.0", api_key="<API_KEY>", api_base=gnani_peer.url, input_cost_per_character=RATE
        )
        key: Final = scenario.key(models=[model], max_budget=2 * COST)
        with socket(gateway, model, key) as connection:
            refused: Final = send_turn(connection, "refuse")
            assert [frame["type"] for frame in refused] == ["error"], refused
            completed: Final = send_turn(connection)
            assert completed[-1]["type"] == "complete", completed
        rows: Final = eventually(
            lambda: gateway.rows(SPEND, (hashlib.sha256(key.encode()).hexdigest(),)),
            lambda rows: len(rows) == 1,
            seconds=70,
        )
        assert float(rows[0]["spend"]) == pytest.approx(COST)


def test_each_turn_reserves_its_full_character_cost_before_forwarding(gateway: Gateway, gnani_peer: Peer) -> None:
    with gateway.scenario() as scenario:
        model: Final = scenario.model(
            model="gnani/timbre-v3.0", api_key="<API_KEY>", api_base=gnani_peer.url, input_cost_per_character=RATE
        )
        key: Final = scenario.key(models=[model], max_budget=1.5 * COST)
        with socket(gateway, model, key) as connection:
            first: Final = send_turn(connection)
            assert first[-1]["type"] == "complete", first
            second: Final = send_turn(connection)
            assert [frame["type"] for frame in second] == ["error"], second
            assert second[0]["status"] == 422, second
            assert gnani_peer.requests.qsize() == 1
        rows: Final = eventually(
            lambda: gateway.rows(SPEND, (hashlib.sha256(key.encode()).hexdigest(),)),
            lambda rows: len(rows) == 1,
            seconds=70,
        )
        assert float(rows[0]["spend"]) == pytest.approx(COST)


def test_request_limits_apply_to_later_turns_on_the_same_socket(gateway: Gateway, gnani_peer: Peer) -> None:
    with gateway.scenario() as scenario:
        model: Final = scenario.model(
            model="gnani/timbre-v3.0", api_key="<API_KEY>", api_base=gnani_peer.url, input_cost_per_character=RATE
        )
        key: Final = scenario.key(models=[model], rpm_limit=1)
        with socket(gateway, model, key) as connection:
            first: Final = send_turn(connection)
            assert first[-1]["type"] == "complete", first
            second: Final = send_turn(connection)
            assert [frame["type"] for frame in second] == ["error"], second
            assert second[0]["status"] == 429, second


def test_model_restricted_keys_are_denied_before_upstream_contact(gateway: Gateway, gnani_peer: Peer) -> None:
    with gateway.scenario() as scenario:
        model: Final = scenario.model(
            model="gnani/timbre-v3.0", api_key="<API_KEY>", api_base=gnani_peer.url, input_cost_per_character=RATE
        )
        key: Final = scenario.key(models=["a-different-model"])
        with pytest.raises(InvalidStatus) as refused, socket(gateway, model, key):
            pytest.fail("The restricted key opened the WebSocket")
        assert refused.value.response.status_code == 403


@pytest.mark.parametrize("limit", ("budget", "parallel"))
def test_inflight_turns_share_limits_across_connections_and_release_resources(
    gateway: Gateway, gnani_peer: Peer, limit: str
) -> None:
    gnani_peer.release.clear()
    with gateway.scenario() as scenario:
        model: Final = scenario.model(
            model="gnani/timbre-v3.0", api_key="<API_KEY>", api_base=gnani_peer.url, input_cost_per_character=RATE
        )
        fields: Final[dict[str, JsonValue]] = (
            {"max_budget": 1.5 * COST} if limit == "budget" else {"max_parallel_requests": 1}
        )
        key: Final = scenario.key(models=[model], **fields)
        try:
            with socket(gateway, model, key) as first:
                first.send(json.dumps({"text": "hold", "voice": "Shivani"}))
                assert JSON_OBJECT.validate_json(first.recv(timeout=30))["type"] == "start"
                assert JSON_OBJECT.validate_json(first.recv(timeout=30))["type"] == "audio"
                with socket(gateway, model, key) as second:
                    refused: Final = send_turn(second)
                    assert refused[0]["type"] == "error", refused
                    assert refused[0]["status"] == (422 if limit == "budget" else 429), refused
                gnani_peer.release.set()
                assert receive_turn(first)[-1]["type"] == "complete"
                if limit == "parallel":
                    assert send_turn(first)[-1]["type"] == "complete"
        finally:
            gnani_peer.release.set()
        expected: Final = [4 * RATE] if limit == "budget" else [4 * RATE, COST]
        rows: Final = eventually(
            lambda: gateway.rows(SPEND, (hashlib.sha256(key.encode()).hexdigest(),)),
            lambda rows: len(rows) == len(expected),
            seconds=70,
        )
        assert sorted(float(row["spend"]) for row in rows) == pytest.approx(expected)


@pytest.mark.parametrize("cancelled_by", ("client", "provider"))
def test_dispatched_turns_keep_the_character_estimate_on_disconnect(
    gateway: Gateway, gnani_peer: Peer, cancelled_by: str
) -> None:
    gnani_peer.release.clear()
    text: Final = "hold" if cancelled_by == "client" else "disconnect"
    with gateway.scenario() as scenario:
        model: Final = scenario.model(
            model="gnani/timbre-v3.0", api_key="<API_KEY>", api_base=gnani_peer.url, input_cost_per_character=RATE
        )
        key: Final = scenario.key(models=[model], max_parallel_requests=1)
        try:
            with socket(gateway, model, key) as connection:
                connection.send(json.dumps({"text": text, "voice": "Shivani"}))
                assert JSON_OBJECT.validate_json(connection.recv(timeout=30))["type"] == "start"
                assert JSON_OBJECT.validate_json(connection.recv(timeout=30))["type"] == "audio"
                if cancelled_by == "provider":
                    failed: Final = receive_turn(connection)
                    assert failed[-1]["type"] == "error", failed
                    assert failed[-1]["status"] == 502
        finally:
            gnani_peer.release.set()
        rows: Final = eventually(
            lambda: gateway.rows(SPEND, (hashlib.sha256(key.encode()).hexdigest(),)),
            lambda rows: len(rows) == 1,
            seconds=70,
        )
        assert float(rows[0]["spend"]) == pytest.approx(len(text) * RATE)
        with socket(gateway, model, key) as recovered:
            assert send_turn(recovered)[-1]["type"] == "complete"


def test_invalid_frames_never_contact_the_provider_and_can_be_corrected(gateway: Gateway, gnani_peer: Peer) -> None:
    with gateway.scenario() as scenario:
        model: Final = scenario.model(
            model="gnani/timbre-v3.0", api_key="<API_KEY>", api_base=gnani_peer.url, input_cost_per_character=RATE
        )
        key: Final = scenario.key(models=[model])
        before: Final = gnani_peer.requests.qsize()
        with socket(gateway, model, key) as connection:
            for frame in ("{", b"binary", '{"text":"Hello","voice":"Shivani","api_key":"untrusted"}'):
                connection.send(frame)
                assert receive_turn(connection)[-1]["status"] == 400
            assert gnani_peer.requests.qsize() == before
            assert send_turn(connection)[-1]["type"] == "complete"


def test_timeout_finishes_the_turn_and_releases_concurrency(gateway: Gateway, gnani_peer: Peer) -> None:
    gnani_peer.release.clear()
    with gateway.scenario() as scenario:
        model: Final = scenario.model(
            model="gnani/timbre-v3.0",
            api_key="<API_KEY>",
            api_base=gnani_peer.url,
            input_cost_per_character=RATE,
            timeout=5,
        )
        key: Final = scenario.key(models=[model], max_parallel_requests=1)
        try:
            with socket(gateway, model, key) as connection:
                failed: Final = send_turn(connection, "hold")
                assert [event["type"] for event in failed] == ["start", "audio", "error"], failed
                assert failed[-1]["status"] == 504
        finally:
            gnani_peer.release.set()
        rows: Final = eventually(
            lambda: gateway.rows(SPEND, (hashlib.sha256(key.encode()).hexdigest(),)),
            lambda rows: len(rows) == 1,
            seconds=70,
        )
        assert float(rows[0]["spend"]) == pytest.approx(4 * RATE)
        with socket(gateway, model, key) as recovered:
            completed: Final = send_turn(recovered)
            assert completed[-1]["type"] == "complete", completed


def test_an_unrecognized_key_cannot_open_a_synthesis_connection(gateway: Gateway) -> None:
    with pytest.raises(InvalidStatus) as refused, socket(gateway, "speech", "<API_KEY>"):
        pytest.fail("An unrecognized key opened a WebSocket")
    assert refused.value.response.status_code == 403
