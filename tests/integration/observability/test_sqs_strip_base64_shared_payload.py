"""`sqs_strip_base64_files` strips attachments from what SQS queues and from nothing else.

A second callback registered beside `aws_sqs` must keep the attachment parts of the request, both in the
payload it is handed and in a payload it still holds after SQS has run."""

import json
import uuid
from collections.abc import Iterator
from dataclasses import dataclass, field
from itertools import chain
from typing import Final
from urllib.parse import parse_qs

import pytest
import yaml
from integration._support.client import Gateway, eventually, gateway_from_environment
from integration._support.process import owned_proxy
from integration._support.wire import Reply, Request, Wire, wire_server

IMAGE: Final = "data:image/png;base64,iVBORw0KGgo" + "B" * 4000
PROBE: Final = "integration._support.shared_payload_probe.probe"
FAILING: Final = "sqs-strip-upstream-rejects"
pytestmark: Final = pytest.mark.timeout(300)


def _content(marker: str) -> list[dict[str, object]]:
    return [
        {"type": "text", "text": f"Describe this {marker}"},
        {"type": "image_url", "image_url": {"url": IMAGE}},
    ]


def _provider(request: Request) -> Reply:
    if request.method == "GET":
        return Reply(body=b'{"object":"list","data":[]}')
    body: Final = json.loads(request.body)
    sent: Final = body["messages"][0]["content"]
    assert [part["type"] for part in sent] == ["text", "image_url"], body
    assert sent[1]["image_url"]["url"] == IMAGE, body
    if FAILING in sent[0]["text"]:
        return Reply(
            status=400,
            body=json.dumps(
                {"error": {"message": "synthetic rejection", "type": "invalid_request_error", "code": "rejected"}}
            ).encode(),
        )
    return Reply(
        body=json.dumps(
            {
                "id": f"chatcmpl-{uuid.uuid4().hex}",
                "object": "chat.completion",
                "created": 1,
                "model": "gpt-4o-mini",
                "choices": [
                    {"index": 0, "message": {"role": "assistant", "content": "a picture"}, "finish_reason": "stop"}
                ],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
            }
        ).encode()
    )


@dataclass(slots=True)
class Seen:
    """Every request a wire has received so far, kept across reads."""

    wire: Wire
    requests: list[Request] = field(default_factory=list)

    def read(self) -> list[Request]:
        self.requests.extend(self.wire.drain())
        return self.requests


@dataclass(frozen=True, slots=True)
class Rig:
    proxy: Gateway
    relayed: Seen
    queued: Seen

    def send(self, marker: str) -> int:
        return self.proxy.request(
            "POST",
            "/v1/chat/completions",
            {"model": "sqs-strip-probe", "messages": [{"role": "user", "content": _content(marker)}]},
        ).status_code

    def relays(self) -> list[dict[str, object]]:
        return [json.loads(request.body) for request in self.relayed.read()]

    def queue_messages(self) -> list[dict[str, object]]:
        return [
            json.loads(parse_qs(request.body.decode())["MessageBody"][0])
            for request in self.queued.read()
            if request.method == "POST"
        ]


def _part_types(messages: object) -> list[list[str]]:
    assert isinstance(messages, list), messages
    return [[part["type"] for part in message["content"]] for message in messages]


@pytest.fixture(scope="module", params=["sqs_first", "probe_first"])
def rig(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> Iterator[Rig]:
    tmp_path: Final = tmp_path_factory.mktemp(f"sqs-strip-{request.param}")
    callbacks: Final = ["aws_sqs", PROBE] if request.param == "sqs_first" else [PROBE, "aws_sqs"]
    with (
        wire_server(_provider) as provider,
        wire_server(lambda _: Reply()) as sink,
        wire_server(lambda _: Reply(body=b"<SendMessageResponse/>", content_type="text/xml")) as queue,
        gateway_from_environment() as gateway,
    ):
        config: Final = tmp_path / "sqs-strip.yaml"
        config.write_text(
            yaml.safe_dump(
                {
                    "model_list": [
                        {
                            "model_name": "sqs-strip-probe",
                            "litellm_params": {
                                "model": "openai/gpt-4o-mini",
                                "api_base": provider.url + "/v1",
                                "api_key": "synthetic-provider-key",
                            },
                        }
                    ],
                    "litellm_settings": {
                        "callbacks": callbacks,
                        "num_retries": 0,
                        "aws_sqs_callback_params": {
                            "sqs_queue_url": queue.url + "/000000000000/sqs-strip",
                            "sqs_region_name": "us-east-1",
                            "sqs_aws_access_key_id": "synthetic-access-key",
                            "sqs_aws_secret_access_key": "synthetic-secret-key",
                            "sqs_strip_base64_files": True,
                        },
                    },
                    "general_settings": {
                        "master_key": "os.environ/LITELLM_MASTER_KEY",
                        "database_url": "os.environ/DATABASE_URL",
                        "disable_model_info_refresh": True,
                    },
                    "router_settings": {"num_retries": 0},
                }
            )
        )
        with owned_proxy(
            gateway,
            tmp_path,
            {
                "SHARED_PAYLOAD_PROBE_URL": sink.url,
                "STORE_MODEL_IN_DB": "False",
                "DEFAULT_SQS_FLUSH_INTERVAL_SECONDS": "1",
            },
            config=config,
            workers=2,
        ) as proxy:
            yield Rig(proxy, Seen(sink), Seen(queue))


@pytest.mark.parametrize(("outcome", "status"), [("success", 200), ("failure", 400)])
def test_sqs_strip_leaves_the_other_callbacks_attachments(rig: Rig, outcome: str, status: int) -> None:
    marker: Final = f"{FAILING if outcome == 'failure' else 'sqs-strip-accepted'}-{uuid.uuid4().hex}"
    assert rig.send(marker) == status

    queued: Final = eventually(
        lambda: [message for message in rig.queue_messages() if marker in json.dumps(message)],
        lambda messages: len(messages) == 1,
        seconds=60,
    )
    assert _part_types(queued[0]["messages"]) == [["text"]], queued[0]["messages"]
    assert "base64" not in json.dumps(queued[0]["messages"]), queued[0]["messages"]

    handed: Final = eventually(
        lambda: [relay for relay in rig.relays() if marker in json.dumps(relay["current"])],
        lambda relays: len(relays) == 1,
        seconds=60,
    )
    assert handed[0]["hook"] == outcome, handed[0]
    assert _part_types(handed[0]["current"]["messages"]) == [["text", "image_url"]], handed[0]["current"]

    def held_after_sqs_ran() -> list[dict[str, object]]:
        assert rig.send(f"sqs-strip-accepted-{uuid.uuid4().hex}") == 200
        later: Final = [relay for relay in rig.relays() if marker not in json.dumps(relay["current"])]
        return [
            payload
            for payload in chain.from_iterable(relay["held"] for relay in later)
            if marker in json.dumps(payload)
        ]

    held: Final = eventually(held_after_sqs_ran, bool, seconds=120)
    assert _part_types(held[0]["messages"]) == [["text", "image_url"]], held[0]
