import re
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from typing import Final

import pytest
import yaml
from integration._support.client import (
    JSON_OBJECT,
    Gateway,
    eventually,
    gateway_from_environment,
    object_value,
    string_value,
)
from integration._support.database import scratch_database
from integration._support.database_relay import DroppedConnectionRelay, dropped_connection_relay
from integration._support.process import graceful_stop_seconds, owned_proxy
from integration._support.wire import Reply, Request, Wire, wire_server

from litellm.rust_bridge._rust import RustDatabaseFailure

pytestmark: Final = [pytest.mark.timeout(2 * graceful_stop_seconds() + 120)]

ALERT_PREFIX: Final = "DB read/write call failed: "
ALERT_SECONDS: Final = 40
TRACEBACK_FRAME: Final = '  File "'


def accept_alert(request: Request) -> Reply:
    return Reply(body=b"ok", content_type="text/plain")


def db_exceptions_config(directory: Path) -> Path:
    base: Final = JSON_OBJECT.validate_python(yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text()))
    config: Final = {
        **base,
        "general_settings": {
            **object_value(base["general_settings"]),
            "alerting": ["slack"],
            "alert_types": ["db_exceptions"],
        },
    }
    path: Final = directory / "db-exceptions.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


@contextmanager
def proxy_dropping(directory: Path, trigger: bytes) -> Iterator[tuple[Gateway, DroppedConnectionRelay, Wire]]:
    with (
        gateway_from_environment() as shared,
        scratch_database() as database_url,
        dropped_connection_relay(database_url, trigger) as (relay, relayed_url),
        wire_server(accept_alert) as alerts,
        owned_proxy(
            shared,
            directory,
            {
                "DATABASE_URL": relayed_url,
                "SLACK_WEBHOOK_URL": alerts.url,
                "DEFAULT_FLUSH_INTERVAL_SECONDS": "1",
                "PRISMA_HEALTH_WATCHDOG_ENABLED": "false",
            },
            config=db_exceptions_config(directory),
            remove_environment=("DATABASE_URL_READ_REPLICA",),
        ) as gateway,
    ):
        yield gateway, relay, alerts


def db_alert_messages(alerts: Wire) -> tuple[str, ...]:
    texts: Final = (string_value(JSON_OBJECT.validate_json(request.body)["text"]) for request in alerts.drain())
    return tuple(text.split(ALERT_PREFIX, 1)[1] for text in texts if ALERT_PREFIX in text)


def leading_name(message: str) -> str:
    return message.split(":", 1)[0]


def test_key_lookup_alert_names_the_exception_class(tmp_path: Path) -> None:
    key: Final = f"sk-{uuid.uuid4().hex}"
    with proxy_dropping(tmp_path, sha256(key.encode()).hexdigest().encode()) as (gateway, relay, alerts):
        assert db_alert_messages(alerts) == ()
        relay.arm()
        response: Final = gateway.request("GET", "/v1/models", key=key)
        assert relay.dropped.is_set(), response.text
        message: Final = eventually(lambda: db_alert_messages(alerts), lambda found: len(found) > 0, ALERT_SECONDS)[0]

    assert leading_name(message) == RustDatabaseFailure.__name__, message
    assert message.split(":", 1)[1].strip(), message


def test_prisma_read_alert_keeps_the_raised_exception_line(tmp_path: Path) -> None:
    user_id: Final = f"db-alert-{uuid.uuid4().hex}"
    with proxy_dropping(tmp_path, user_id.encode()) as (gateway, relay, alerts):
        assert db_alert_messages(alerts) == ()
        relay.arm()
        response: Final = gateway.request("GET", "/user/info", params={"user_id": user_id})
        assert relay.dropped.is_set(), response.text
        traced: Final = eventually(
            lambda: tuple(message for message in db_alert_messages(alerts) if TRACEBACK_FRAME in message),
            lambda found: len(found) > 0,
            ALERT_SECONDS,
        )[0]

    name: Final = leading_name(traced)
    assert name.isidentifier(), traced
    raised_line: Final = re.compile(rf"^(?:\w+\.)*{re.escape(name)}(?::|$)")
    assert any(raised_line.match(line) for line in traced.splitlines()[1:]), traced
