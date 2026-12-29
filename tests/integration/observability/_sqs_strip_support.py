"""A two-worker proxy logging to an owned SQS endpoint and to the shared payload probe.

`aws_sqs` and the probe are registered in a chosen order. The provider, the queue and the probe's relay
target are owned wire peers, so a cell reads what the provider received, what SQS was sent and what the
probe was handed for one request, found by a marker the request carries in its text and its `user`."""

import json
import threading
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from itertools import chain
from pathlib import Path
from typing import Final
from urllib.parse import parse_qs

import httpx2 as httpx
import yaml
from integration._support.anthropic_sse import error_body, message_json, message_stream, stream_reply
from integration._support.client import Gateway, JsonValue, eventually, gateway_from_environment
from integration._support.openai_wire import chat_reply, openai_error, responses_reply
from integration._support.process import owned_proxy
from integration._support.wire import Reply, Request, Wire, wire_server

BLOB: Final = "iVBORw0KGgo" + "B" * 4000
SMALL_BLOB: Final = "iVBORw0KGgo" + "S" * 40
TRUNCATED: Final = "[base64_data truncated: 2.9KB]"
IMAGE_URI: Final = f"data:image/png;base64,{BLOB}"
PDF_URI: Final = f"data:application/pdf;base64,{BLOB}"
SMALL_URI: Final = f"data:image/png;base64,{SMALL_BLOB}"
PROBE: Final = "integration._support.shared_payload_probe.probe"
REJECTED: Final = "sqs-strip-upstream-rejects"
ACCEPTED: Final = "sqs-strip-accepted"
OPENAI_MODEL: Final = "sqs-strip-openai"
ANTHROPIC_MODEL: Final = "sqs-strip-anthropic"
ORDERS: Final = ("sqs_first", "probe_first")
SURFACES: Final = ("chat", "messages", "responses")
PATHS: Final[Mapping[str, str]] = {
    "chat": "/v1/chat/completions",
    "messages": "/v1/messages",
    "responses": "/v1/responses",
    "embeddings": "/v1/embeddings",
}
_EMBEDDING: Final = {
    "object": "list",
    "model": "text-embedding-3-small",
    "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2]}],
    "usage": {"prompt_tokens": 3, "total_tokens": 3},
}


def _provider(request: Request) -> Reply:
    if request.method == "GET":
        return Reply(body=b'{"object":"list","data":[]}')
    body: Final = json.loads(request.body)
    anthropic: Final = request.target.startswith("/v1/messages")
    if REJECTED.encode() in request.body:
        return Reply(status=400, body=error_body(400, "scripted 400")) if anthropic else openai_error(400)
    stream: Final = bool(body.get("stream"))
    if anthropic:
        if stream:
            return stream_reply(message_stream("msg_sqs_strip", "claude-sonnet-4-6", "a picture"))
        return Reply(body=message_json("msg_sqs_strip", "claude-sonnet-4-6", "a picture"))
    if request.target.endswith("/responses"):
        return responses_reply("resp_sqs_strip", "gpt-4o-mini", "a picture", stream=stream)
    if request.target.endswith("/embeddings"):
        return Reply(body=json.dumps(_EMBEDDING).encode())
    return chat_reply("chatcmpl-sqs-strip", "gpt-4o-mini", "a picture", stream=stream)


@dataclass(slots=True)
class Seen:
    """Every request a wire has received so far, kept across reads from any thread."""

    wire: Wire
    requests: list[Request] = field(default_factory=list)  # mutable-ok: extended under lock on every read
    lock: threading.Lock = field(default_factory=threading.Lock)

    def read(self) -> tuple[Request, ...]:
        with self.lock:
            self.requests.extend(self.wire.drain())
            return tuple(self.requests)


@dataclass(slots=True)
class Outage:
    """The queue endpoint answers 503 while `down` is set, and keeps the body of every send it accepted."""

    down: threading.Event = field(default_factory=threading.Event)
    accepted: list[str] = field(default_factory=list)  # mutable-ok: appended by the queue's server thread

    def respond(self, request: Request) -> Reply:
        if self.down.is_set():
            return Reply(
                status=503,
                body=b"<ErrorResponse><Error><Code>ServiceUnavailable</Code></Error></ErrorResponse>",
                content_type="text/xml",
            )
        if request.method == "POST":
            self.accepted.append(parse_qs(request.body.decode())["MessageBody"][0])
        return Reply(body=b"<SendMessageResponse/>", content_type="text/xml")


def image_request(surface: str, marker: str, *, stream: bool = False) -> dict[str, JsonValue]:
    """One user turn with the marker as text and one base64 image, in the surface's own request shape."""
    if surface == "messages":
        return {
            "model": ANTHROPIC_MODEL,
            "max_tokens": 16,
            "stream": stream,
            "metadata": {"user_id": marker},
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": marker},
                        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": BLOB}},
                    ],
                }
            ],
        }
    if surface == "responses":
        return {
            "model": OPENAI_MODEL,
            "stream": stream,
            "user": marker,
            "input": [
                {
                    "role": "user",
                    "content": [
                        {"type": "input_text", "text": marker},
                        {"type": "input_image", "image_url": IMAGE_URI},
                    ],
                }
            ],
        }
    return chat_request(
        marker,
        [{"role": "user", "content": [{"type": "text", "text": marker}, image_part()]}],
        stream=stream,
    )


def image_part(url: str = IMAGE_URI) -> dict[str, JsonValue]:
    return {"type": "image_url", "image_url": {"url": url}}


def chat_request(marker: str, messages: Sequence[JsonValue], *, stream: bool = False) -> dict[str, JsonValue]:
    return {"model": OPENAI_MODEL, "stream": stream, "user": marker, "messages": [*messages]}


def attachments(value: object) -> int:
    """How many attachments a logged value carries: whole, or shortened to the size placeholder logs use
    for a base64 payload longer than 64 characters."""
    text: Final = json.dumps(value)
    return text.count(BLOB) + text.count(SMALL_BLOB) + text.count(TRUNCATED)


def part_types(messages: object) -> list[object]:
    """Per message, the type of every content part, or the Python type name of a content that is not a list."""
    assert isinstance(messages, list), messages
    return [
        [part["type"] for part in message["content"]]
        if isinstance(message["content"], list)
        else type(message["content"]).__name__
        for message in messages
    ]


def _mentions(marker: str) -> Callable[[dict[str, JsonValue]], bool]:
    return lambda payload: marker in json.dumps(payload)


@dataclass(frozen=True, slots=True)
class Rig:
    proxy: Gateway
    provided: Seen
    relayed: Seen
    queued: Seen
    outage: Outage
    decode: Callable[[str], dict[str, JsonValue]]

    def send(self, surface: str, body: Mapping[str, JsonValue]) -> httpx.Response:
        return self.proxy.request("POST", PATHS[surface], body)

    def provider_attachments(self, marker: str) -> list[int]:
        """The whole-attachment count of every provider request that carried the marker."""
        return [
            request.body.count(BLOB.encode()) + request.body.count(SMALL_BLOB.encode())
            for request in self.provided.read()
            if request.method == "POST" and marker.encode() in request.body
        ]

    def relays(self) -> list[dict[str, JsonValue]]:
        return [json.loads(request.body) for request in self.relayed.read()]

    def queue_bodies(self) -> list[str]:
        return [
            parse_qs(request.body.decode())["MessageBody"][0]
            for request in self.queued.read()
            if request.method == "POST"
        ]

    def queue_messages(self, marker: str) -> list[dict[str, JsonValue]]:
        """Every payload SQS was sent for the marker's request, delivered or refused."""
        return list(filter(_mentions(marker), map(self.decode, self.queue_bodies())))

    def accepted_messages(self, marker: str) -> list[dict[str, JsonValue]]:
        """Every payload the queue took for the marker's request, leaving out the sends it refused."""
        return list(filter(_mentions(marker), map(self.decode, tuple(self.outage.accepted))))

    def handed(self, marker: str) -> list[dict[str, JsonValue]]:
        """Every relay the probe made for the marker's own request."""
        return [relay for relay in self.relays() if marker in json.dumps(relay["current"])]

    def held(self, marker: str) -> list[dict[str, JsonValue]]:
        """The marker's payload as the probe's worker still holds it, read at every later relay."""
        later: Final = [relay for relay in self.relays() if marker not in json.dumps(relay["current"])]
        return list(filter(_mentions(marker), chain.from_iterable(relay["held"] for relay in later)))

    def held_after_sqs_ran(self, marker: str) -> list[dict[str, JsonValue]]:
        """Send image requests until a later relay from the marker's worker shows the payload it still holds."""

        def read() -> list[dict[str, JsonValue]]:
            assert self.send("chat", image_request("chat", ACCEPTED)).status_code == 200
            return self.held(marker)

        return eventually(read, bool, seconds=120)

    def delivered_once(self, marker: str) -> dict[str, JsonValue]:
        return eventually(lambda: self.queue_messages(marker), lambda found: len(found) == 1, seconds=60)[0]

    def handed_once(self, marker: str) -> dict[str, JsonValue]:
        return eventually(lambda: self.handed(marker), lambda found: len(found) == 1, seconds=60)[0]


def _config(provider: Wire, queue: Wire, order: str, sqs_params: Mapping[str, JsonValue]) -> dict[str, JsonValue]:
    return {
        "model_list": [
            {
                "model_name": OPENAI_MODEL,
                "litellm_params": {
                    "model": "openai/gpt-4o-mini",
                    "api_base": provider.url + "/v1",
                    "api_key": "synthetic-provider-key",
                },
            },
            {
                "model_name": ANTHROPIC_MODEL,
                "litellm_params": {
                    "model": "anthropic/claude-sonnet-4-6",
                    "api_base": provider.url,
                    "api_key": "synthetic-anthropic-key",
                },
            },
        ],
        "litellm_settings": {
            "callbacks": ["aws_sqs", PROBE] if order == "sqs_first" else [PROBE, "aws_sqs"],
            "num_retries": 0,
            "aws_sqs_callback_params": {
                "sqs_queue_url": queue.url + "/000000000000/sqs-strip",
                "sqs_region_name": "us-east-1",
                "sqs_aws_access_key_id": "synthetic-access-key",
                "sqs_aws_secret_access_key": "synthetic-secret-key",
                **sqs_params,
            },
        },
        "general_settings": {
            "master_key": "os.environ/LITELLM_MASTER_KEY",
            "database_url": "os.environ/DATABASE_URL",
            "disable_model_info_refresh": True,
        },
        "router_settings": {"num_retries": 0},
    }


@contextmanager
def sqs_rig(
    directory: Path,
    order: str,
    sqs_params: Mapping[str, JsonValue],
    decode: Callable[[str], dict[str, JsonValue]] = json.loads,
) -> Iterator[Rig]:
    outage: Final = Outage()
    with (
        wire_server(_provider) as provider,
        wire_server(lambda _: Reply()) as sink,
        wire_server(outage.respond) as queue,
        gateway_from_environment() as gateway,
    ):
        config: Final = directory / "sqs-strip.yaml"
        config.write_text(yaml.safe_dump(_config(provider, queue, order, sqs_params)))
        with owned_proxy(
            gateway,
            directory,
            {
                "SHARED_PAYLOAD_PROBE_URL": sink.url,
                "STORE_MODEL_IN_DB": "False",
                "DEFAULT_SQS_FLUSH_INTERVAL_SECONDS": "1",
            },
            config=config,
            workers=2,
        ) as proxy:
            yield Rig(proxy, Seen(provider), Seen(sink), Seen(queue), outage, decode)
