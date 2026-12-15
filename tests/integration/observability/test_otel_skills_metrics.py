from __future__ import annotations

import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import pytest
import yaml
from integration._support.client import JSON_OBJECT, Gateway, gateway_from_environment, held, string_value
from integration._support.process import owned_proxy_process
from integration.observability.test_otel_metric_metadata_keys import DURATION, Datapoint, MetricsSink, metrics_sink

SKILLS: Final = "/v1/skills?beta=true&custom_llm_provider=litellm_proxy"
SKILL_MD: Final = b"---\nname: metrics-skill\ndescription: synthetic\n---\n# Metrics skill\n"


@dataclass(frozen=True, slots=True)
class Rig:
    proxy: Gateway
    sink: MetricsSink


@pytest.fixture(scope="module")
def rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Rig]:
    directory: Final = tmp_path_factory.mktemp("otel-skills-metrics")
    with metrics_sink() as sink, gateway_from_environment() as gateway:
        base: Final = yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
        config: Final = directory / "config.yaml"
        config.write_text(
            yaml.safe_dump(
                {
                    **base,
                    "litellm_settings": {**base.get("litellm_settings", {}), "callbacks": ["otel"]},
                    "callback_settings": {"otel": {"exporter": "http/protobuf", "endpoint": sink.url}},
                }
            )
        )
        with owned_proxy_process(
            gateway,
            directory,
            {
                "LITELLM_OTEL_V2": "1",
                "LITELLM_OTEL_INTEGRATION_ENABLE_METRICS": "true",
                "OTEL_METRIC_EXPORT_INTERVAL": "1000",
                "NO_PROXY": "127.0.0.1,localhost",
            },
            config=config,
            remove_environment=(
                "OTEL_ENDPOINT",
                "OTEL_EXPORTER",
                "OTEL_EXPORTER_OTLP_ENDPOINT",
                "OTEL_EXPORTER_OTLP_METRICS_ENDPOINT",
            ),
            workers=2,
        ) as owned:
            yield Rig(owned.gateway, sink)


def _skills_durations(points: tuple[Datapoint, ...]) -> tuple[Datapoint, ...]:
    return tuple(
        point
        for point in points
        if point.metric == DURATION and point.attributes.get("gen_ai.system") == "litellm_proxy"
    )


def _skills_management_without_a_model(points: tuple[Datapoint, ...]) -> bool:
    return bool(points) and all(
        point.attributes.get("gen_ai.operation.name") == "litellm.skills_management"
        and "gen_ai.request.model" not in point.attributes
        for point in points
    )


def test_skills_calls_record_skills_management_without_a_model(rig: Rig) -> None:
    created: Final = rig.proxy.request_multipart(
        SKILLS,
        {"display_title": f"metrics-{uuid.uuid4().hex}"},
        {"files[]": ("metrics-skill/SKILL.md", SKILL_MD, "text/markdown")},
    )
    assert created.status_code == 200, created.text
    skill_id: Final = string_value(JSON_OBJECT.validate_json(created.content)["id"])
    path: Final = SKILLS.replace("/v1/skills", f"/v1/skills/{skill_id}")
    statuses: Final = (
        rig.proxy.request("GET", SKILLS).status_code,
        rig.proxy.request("GET", path).status_code,
        rig.proxy.request("DELETE", path).status_code,
    )
    assert statuses == (200, 200, 200)

    held(
        lambda: _skills_durations(rig.sink.datapoints()),
        _skills_management_without_a_model,
        holding=3,
        seconds=40,
    )
