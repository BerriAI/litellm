import json
import uuid
from pathlib import Path
from typing import Final

import httpx2 as httpx
import pytest
from integration._support.anthropic_sse import message_json
from integration._support.client import eventually, list_value, object_value
from integration._support.rust_forward import MASTER_KEY, EntryPoint, forwarded_proxy
from integration._support.wire import Reply, Request, Wire, wire_server
from pydantic import JsonValue

_SETTING: Final = "strip_base64_files_from_logs"
_BUCKET: Final = "strip-files-bucket"
_MODEL: Final = "strip-files-claude"


def _provider(_request: Request) -> Reply:
    return Reply(body=message_json("msg_" + uuid.uuid4().hex, "claude-sonnet-4-5", "ok"))


def _bucket(_request: Request) -> Reply:
    return Reply()


def _config(provider: str, bucket: str, settings: dict[str, JsonValue]) -> dict[str, JsonValue]:
    return {
        "model_list": [
            {
                "model_name": _MODEL,
                "litellm_params": {"model": "anthropic/claude-sonnet-4-5", "api_base": provider, "api_key": "local"},
            }
        ],
        "litellm_settings": {
            "callbacks": ["s3_v2"],
            "s3_callback_params": {
                "s3_bucket_name": _BUCKET,
                "s3_region_name": "us-east-1",
                "s3_endpoint_url": bucket,
                "s3_path": "logs",
                "s3_aws_access_key_id": "synthetic-access-key-id",
                "s3_aws_secret_access_key": "synthetic-secret-access-key",
            },
            **settings,
        },
        "general_settings": {"master_key": "os.environ/LITELLM_MASTER_KEY"},
    }


def _logged_payloads(
    bucket: Wire, uploads: list[Request], marker: str
) -> tuple[dict[str, JsonValue], ...]:  # mutable-ok: drain() consumes the queue
    uploads.extend(bucket.drain())
    return tuple(
        object_value(json.loads(line))
        for upload in uploads
        for line in upload.body.splitlines()  # comprehension-ok: reads each upload's lines
        if marker.encode() in line
    )


@pytest.mark.parametrize(
    ("settings", "served_by", "logged_types"),
    [
        ({_SETTING: True}, "python;", ["text"]),
        ({_SETTING: False}, "rust", ["text", "image", "document"]),
        ({}, "rust", ["text", "image", "document"]),
    ],
    ids=["setting-on", "setting-false", "setting-absent"],
)
def test_rust_first_hands_messages_to_python_only_when_the_log_drops_attachments(
    tmp_path: Path, settings: dict[str, JsonValue], served_by: str, logged_types: list[str]
) -> None:
    marker: Final = "mark" + uuid.uuid4().hex
    blob: Final = (marker * 100)[:4000]
    messages: Final[list[JsonValue]] = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": f"Describe {marker}"},
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": blob}},
                {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": blob}},
            ],
        }
    ]
    uploads: Final[list[Request]] = []  # mutable-ok: drain() consumes the queue, later polls must keep earlier uploads
    with (
        wire_server(_provider) as provider,
        wire_server(_bucket) as bucket,
        forwarded_proxy(
            EntryPoint.LITELLM,
            _config(provider.url, bucket.url, settings),
            tmp_path,
            environment={"DEFAULT_S3_FLUSH_INTERVAL_SECONDS": "1"},
        ) as proxy,
        httpx.Client(base_url=proxy.url, timeout=30, trust_env=False) as client,
    ):
        response: Final = client.post(
            "/v1/messages",
            json={"model": _MODEL, "max_tokens": 16, "messages": messages},
            headers={"Authorization": f"Bearer {MASTER_KEY}"},
        )

        assert response.status_code == 200, response.text
        assert response.headers["x-litellm-gateway"].startswith(served_by), response.headers
        assert [json.loads(request.body)["messages"] for request in provider.drain()] == [messages]
        (logged,) = eventually(
            lambda: _logged_payloads(bucket, uploads, marker), lambda found: len(found) == 1, seconds=45
        )
        parts: Final = list_value(object_value(list_value(logged["messages"])[0])["content"])
        assert [object_value(part)["type"] for part in parts] == logged_types, logged
        details: Final = client.get("/health/readiness/details", headers={"Authorization": f"Bearer {MASTER_KEY}"})
        assert logged.get("litellm_version") == object_value(details.json())["litellm_version"], logged
