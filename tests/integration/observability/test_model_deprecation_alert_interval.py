import os
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import pytest
import yaml
from pydantic import JsonValue, TypeAdapter
from integration._support.client import (
    JSON_OBJECT,
    Gateway,
    eventually,
    gateway_from_environment,
    object_value,
    string_value,
)
from integration._support.process import graceful_stop_seconds, owned_proxy, private_state
from integration._support.wire import Reply, Request, Wire, wire_server

from litellm.types.proxy.model_deprecation import (
    DEFAULT_DEPRECATION_CHECK_INTERVAL_SECONDS,
    DEPRECATION_IDLE_POLL_SECONDS,
)

ALERT_TTL_SECONDS: Final = 5
ALERT_SECONDS: Final = 3 * DEPRECATION_IDLE_POLL_SECONDS
RETIRED_MODEL: Final = "retired-model-for-interval-alert"
TTL_FIELD: Final = "model_deprecation_alert_ttl"
SETTINGS: Final = TypeAdapter(list[dict[str, JsonValue]])

pytestmark: Final = [pytest.mark.timeout(2 * graceful_stop_seconds() + 2 * ALERT_SECONDS + 120)]


@dataclass(frozen=True, slots=True)
class Alerting:
    gateway: Gateway
    sink: Wire


def accept_alert(request: Request) -> Reply:
    return Reply(body=b"ok", content_type="text/plain")


def deprecation_config(directory: Path, ttl: int | None) -> Path:
    base: Final = JSON_OBJECT.validate_python(yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text()))
    config: Final = {
        **base,
        "model_list": [
            {
                "model_name": RETIRED_MODEL,
                "litellm_params": {"model": "openai/gpt-4o-mini", "api_key": "synthetic-key"},
                "model_info": {"deprecation_date": "2020-01-01"},
            }
        ],
        "general_settings": {
            **object_value(base["general_settings"]),
            "alerting": ["slack"],
            "alert_types": ["model_deprecation_warnings"],
            **({} if ttl is None else {"alerting_args": {TTL_FIELD: ttl}}),
        },
    }
    path: Final = directory / "deprecation-alerts.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


@pytest.fixture(scope="module")
def alerts(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Alerting]:
    directory: Final = tmp_path_factory.mktemp("deprecation-alert-interval")
    config: Final = deprecation_config(directory, ALERT_TTL_SECONDS)
    with gateway_from_environment() as shared, wire_server(accept_alert) as sink:
        with owned_proxy(shared, directory, {"SLACK_WEBHOOK_URL": sink.url}, config=config) as gateway:
            yield Alerting(gateway, sink)


@pytest.fixture(scope="module")
def pods(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Alerting]:
    directory: Final = tmp_path_factory.mktemp("deprecation-alert-pods")
    config: Final = deprecation_config(directory, None)
    with gateway_from_environment() as shared, wire_server(accept_alert) as sink:
        with private_state(directory, os.environ) as state:
            shared_state: Final = {**state.environment, "SLACK_WEBHOOK_URL": sink.url}
            with (
                owned_proxy(shared, tmp_path_factory.mktemp("first-pod"), shared_state, config=config) as gateway,
                owned_proxy(shared, tmp_path_factory.mktemp("second-pod"), shared_state, config=config),
            ):
                yield Alerting(gateway, sink)


def deprecation_alerts(sink: Wire) -> tuple[str, ...]:
    texts: Final = (string_value(JSON_OBJECT.validate_json(request.body)["text"]) for request in sink.drain())
    return tuple(text for text in texts if RETIRED_MODEL in text)


def next_deprecation_alert(sink: Wire) -> str:
    return eventually(lambda: deprecation_alerts(sink), lambda found: len(found) > 0, seconds=ALERT_SECONDS)[0]


def ttl_setting(gateway: Gateway) -> tuple[JsonValue, JsonValue]:
    response: Final = gateway.request("GET", "/alerting/settings")
    assert response.status_code == 200, response.text
    listed: Final = {
        string_value(setting["field_name"]): setting for setting in SETTINGS.validate_json(response.content)
    }
    assert TTL_FIELD in listed
    return listed[TTL_FIELD]["field_value"], listed[TTL_FIELD]["field_default_value"]


def test_deprecation_alert_repeats_after_the_configured_ttl(alerts: Alerting) -> None:
    assert "Model Deprecation Warning" in next_deprecation_alert(alerts.sink)
    assert "Model Deprecation Warning" in next_deprecation_alert(alerts.sink)


def test_alerting_settings_list_the_configured_ttl_and_its_default(alerts: Alerting) -> None:
    assert ttl_setting(alerts.gateway) == (ALERT_TTL_SECONDS, DEFAULT_DEPRECATION_CHECK_INTERVAL_SECONDS)


def test_two_pods_on_the_default_ttl_send_one_alert(pods: Alerting) -> None:
    first: Final = eventually(
        lambda: deprecation_alerts(pods.sink), lambda found: len(found) > 0, seconds=ALERT_SECONDS
    )
    repeats: Final = eventually(
        lambda: deprecation_alerts(pods.sink),
        lambda found: len(found) > 0,
        seconds=2 * DEPRECATION_IDLE_POLL_SECONDS,
        return_last_on_timeout=True,
    )
    assert (len(first), repeats) == (1, ())


@pytest.mark.parametrize("ttl", [0, -1])
def test_dashboard_update_rejects_a_ttl_that_is_not_positive(pods: Alerting, ttl: int) -> None:
    response: Final = pods.gateway.request(
        "POST",
        "/config/field/update",
        {"field_name": "alerting_args", "field_value": {TTL_FIELD: ttl}, "config_type": "general_settings"},
    )
    assert (response.status_code, TTL_FIELD in response.text) == (400, True)
    assert ttl_setting(pods.gateway) == (
        DEFAULT_DEPRECATION_CHECK_INTERVAL_SECONDS,
        DEFAULT_DEPRECATION_CHECK_INTERVAL_SECONDS,
    )
