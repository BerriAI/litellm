from collections.abc import Iterator
from pathlib import Path
from typing import Final

import pytest
import yaml
from integration._support.client import JSON_OBJECT, eventually, gateway_from_environment, object_value, string_value
from integration._support.process import graceful_stop_seconds, owned_proxy
from integration._support.wire import Reply, Request, Wire, wire_server

from litellm.types.proxy.model_deprecation import DEPRECATION_IDLE_POLL_SECONDS

ALERT_TTL_SECONDS: Final = 5
ALERT_SECONDS: Final = 3 * DEPRECATION_IDLE_POLL_SECONDS
RETIRED_MODEL: Final = "retired-model-for-interval-alert"

pytestmark: Final = [pytest.mark.timeout(2 * graceful_stop_seconds() + 2 * ALERT_SECONDS + 120)]


def accept_alert(request: Request) -> Reply:
    return Reply(body=b"ok", content_type="text/plain")


def deprecation_config(directory: Path) -> Path:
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
            "alerting_args": {"model_deprecation_alert_ttl": ALERT_TTL_SECONDS},
        },
    }
    path: Final = directory / "deprecation-alerts.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


@pytest.fixture(scope="module")
def alerts(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Wire]:
    directory: Final = tmp_path_factory.mktemp("deprecation-alert-interval")
    with gateway_from_environment() as shared, wire_server(accept_alert) as sink:
        with owned_proxy(shared, directory, {"SLACK_WEBHOOK_URL": sink.url}, config=deprecation_config(directory)):
            yield sink


def next_deprecation_alert(sink: Wire) -> str:
    def matching() -> tuple[str, ...]:
        texts: Final = (string_value(JSON_OBJECT.validate_json(request.body)["text"]) for request in sink.drain())
        return tuple(text for text in texts if RETIRED_MODEL in text)

    return eventually(matching, lambda found: len(found) > 0, seconds=ALERT_SECONDS)[0]


def test_deprecation_alert_repeats_after_the_configured_ttl(alerts: Wire) -> None:
    assert "Model Deprecation Warning" in next_deprecation_alert(alerts)
    assert "Model Deprecation Warning" in next_deprecation_alert(alerts)
