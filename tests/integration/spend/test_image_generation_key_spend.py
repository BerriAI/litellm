import json
from hashlib import sha256
from typing import Final

import pytest
from integration._support.client import Gateway, eventually
from integration._support.database import read_rows
from integration._support.wire import Reply, Request, wire_server
from pydantic import JsonValue, TypeAdapter

PROMPT: Final = "a scripted sea otter"
PRICE_PER_IMAGE: Final = 0.25
AZURE_API_VERSION: Final = "2025-04-01-preview"
AZURE_IMAGE_USAGE: Final[dict[str, JsonValue]] = {
    "total_tokens": 220,
    "input_tokens": 20,
    "output_tokens": 200,
    "input_tokens_details": {"text_tokens": 20, "image_tokens": 0},
}
_REQUEST_BODY: Final = TypeAdapter(dict[str, JsonValue])


def _image(request: Request) -> Reply:
    assert (request.method, request.target) == ("POST", "/images/generations")
    return Reply(body=json.dumps({"created": 1700000000, "data": [{"b64_json": "aW1n"}]}).encode())


def test_identical_image_generations_each_charge_the_key(gateway: Gateway) -> None:
    with wire_server(_image) as wire, gateway.scenario() as scenario:
        model: Final = scenario.model(
            model="openai/dall-e-3",
            api_base=wire.url,
            api_key="synthetic-image-key",
            output_cost_per_image=PRICE_PER_IMAGE,
        )
        key: Final = scenario.key(models=[model])
        digest: Final = sha256(key.encode()).hexdigest()
        body: Final = {"model": model, "prompt": PROMPT, "size": "1024x1024", "n": 1}
        first: Final = gateway.request("POST", "/v1/images/generations", body, key=key)
        assert first.status_code == 200, first.text
        logged: Final = eventually(
            lambda: read_rows('SELECT spend FROM "LiteLLM_SpendLogs" WHERE api_key=%s', (digest,)),
            lambda rows: len(rows) == 1,
            seconds=70,
        )
        charge: Final = float(str(logged[0]["spend"]))
        assert charge == pytest.approx(PRICE_PER_IMAGE)
        eventually(
            lambda: read_rows('SELECT spend FROM "LiteLLM_VerificationToken" WHERE token=%s', (digest,)),
            lambda rows: float(str(rows[0]["spend"])) == pytest.approx(charge),
            seconds=70,
        )
        repeat: Final = gateway.request("POST", "/v1/images/generations", body, key=key)
        assert repeat.status_code == 200, repeat.text
        rows: Final = eventually(
            lambda: read_rows('SELECT spend FROM "LiteLLM_SpendLogs" WHERE api_key=%s', (digest,)),
            lambda values: len(values) == 2,
            seconds=70,
        )
        assert [float(str(row["spend"])) for row in rows] == pytest.approx([charge, charge])
        eventually(
            lambda: read_rows('SELECT spend FROM "LiteLLM_VerificationToken" WHERE token=%s', (digest,)),
            lambda values: float(str(values[0]["spend"])) == pytest.approx(2 * charge),
            seconds=70,
        )
        assert len(wire.drain()) == 2


def _sse(event: dict[str, JsonValue]) -> bytes:
    return f"event: {event['type']}\ndata: {json.dumps(event)}\n\n".encode()


def _azure_image(request: Request) -> Reply:
    assert (request.method, request.target) == (
        "POST",
        f"/openai/deployments/gpt-image-1-mini/images/generations?api-version={AZURE_API_VERSION}",
    )
    if _REQUEST_BODY.validate_json(request.body).get("stream") is not True:
        return Reply(
            body=json.dumps(
                {"created": 1700000000, "data": [{"b64_json": "aW1n"}], "usage": AZURE_IMAGE_USAGE}
            ).encode()
        )
    shared: Final[dict[str, JsonValue]] = {"created_at": 1700000000, "size": "1024x1024", "quality": "low"}
    return Reply(
        content_type="text/event-stream",
        chunks=(
            _sse({"type": "image_generation.partial_image", "b64_json": "cA==", "partial_image_index": 0, **shared}),
            _sse({"type": "image_generation.completed", "b64_json": "aW1n", "usage": AZURE_IMAGE_USAGE, **shared}),
        ),
    )


def test_a_streamed_azure_image_generation_charges_the_key_like_the_unstreamed_one(gateway: Gateway) -> None:
    with wire_server(_azure_image) as wire, gateway.scenario() as scenario:
        model: Final = scenario.model(
            model="azure/gpt-image-1-mini",
            api_base=wire.url,
            api_key="synthetic-azure-key",
            api_version=AZURE_API_VERSION,
        )
        key: Final = scenario.key(models=[model])
        digest: Final = sha256(key.encode()).hexdigest()
        body: Final[dict[str, JsonValue]] = {"model": model, "prompt": PROMPT, "quality": "low"}
        unstreamed: Final = gateway.request("POST", "/v1/images/generations", body, key=key)
        assert unstreamed.status_code == 200, unstreamed.text
        streamed: Final = gateway.request(
            "POST", "/v1/images/generations", {**body, "stream": True, "partial_images": 1}, key=key
        )
        assert streamed.status_code == 200, streamed.text
        assert streamed.headers["content-type"].startswith("text/event-stream"), streamed.headers
        assert [line for line in streamed.text.splitlines() if line.startswith("event: ")] == [
            "event: image_generation.partial_image",
            "event: image_generation.completed",
        ], streamed.text
        rows: Final = eventually(
            lambda: read_rows('SELECT spend FROM "LiteLLM_SpendLogs" WHERE api_key=%s', (digest,)),
            lambda values: len(values) == 2,
            seconds=70,
        )
        charges: Final = [float(str(row["spend"])) for row in rows]
        assert charges[0] > 0, charges
        assert charges == pytest.approx([charges[0], charges[0]])
        assert len(wire.drain()) == 2
