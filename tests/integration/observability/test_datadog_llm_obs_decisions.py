"""Decision answers and their confidence on Datadog LLM Observability spans, through a real proxy."""

import json
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import pytest
import yaml
from integration._support.client import Gateway, eventually
from integration._support.process import owned_proxy_process
from integration._support.wire import Reply, Request, Wire, wire_server
from pydantic import JsonValue, TypeAdapter

pytestmark: Final = pytest.mark.shares_worker_state

_MODEL: Final = "llm-obs-decider"
_ANSWERS: Final[Mapping[str, JsonValue]] = {
    "defect": {"type": "noul", "noul": 0.93},
    "severity": {"type": "choice", "choice": "high", "confidence": 0.8, "probabilities": {"low": 0.2, "high": 0.8}},
}
_REQUESTS: Final[Mapping[str, Mapping[str, JsonValue]]] = {
    "/v1/systemone": {
        "model": _MODEL,
        "state": "The export job hangs",
        "questions": {
            "defect": {"type": "noul", "instructions": "Is this a defect?"},
            "severity": {"type": "choice", "criteria": {"low": "cosmetic", "high": "blocks users"}},
        },
    },
    "/v1/decisions": {
        "model": _MODEL,
        "input": "The export job hangs",
        "questions": [
            {"type": "predicate", "name": "defect", "instructions": "Is this a defect?"},
            {
                "type": "choice",
                "name": "severity",
                "instructions": "How severe is it?",
                "choices": [{"value": "low"}, {"value": "high"}],
            },
        ],
    },
}
_META: Final = TypeAdapter(dict[str, JsonValue])
_MESSAGES: Final = TypeAdapter(list[dict[str, JsonValue]])


def _provider(request: Request) -> Reply:
    asked: Final = json.loads(request.body)["questions"]
    answers: Final = dict(zip(asked, _ANSWERS.values(), strict=True))
    usage: Final = {"input_tokens": 367, "output_tokens": 3}
    return Reply(body=json.dumps({"model": "jev-latest", "answers": answers, "usage": usage}).encode())


def _config(directory: Path, provider: Wire, settings: Mapping[str, JsonValue]) -> Path:
    base: Final = _META.validate_python(yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text()))
    path: Final = directory / "llm-obs.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                **base,
                "litellm_settings": {
                    **_META.validate_python(base["litellm_settings"]),
                    "callbacks": ["datadog_llm_observability"],
                    **settings,
                },
                "model_list": [
                    {
                        "model_name": _MODEL,
                        "litellm_params": {
                            "model": "typesafe/jev-latest",
                            "api_base": provider.url,
                            "api_key": "synthetic-typesafe-key",
                        },
                    }
                ],
            }
        )
    )
    return path


@dataclass(frozen=True, slots=True)
class _Rig:
    gateway: Gateway
    datadog: Wire

    def decide(self, route: str) -> tuple[Mapping[str, JsonValue], Mapping[str, JsonValue]]:
        """The caller's response and the `meta` of the one span Datadog received for it."""
        response: Final = self.gateway.request("POST", route, dict(_REQUESTS[route]))
        assert response.status_code == 200, response.text
        batches: Final = eventually(self.datadog.drain, lambda received: len(received) > 0, seconds=60)
        (span,) = tuple(span for batch in batches for span in json.loads(batch.body)["data"]["attributes"]["spans"])
        return _META.validate_python(response.json()), _META.validate_python(span["meta"])


@contextmanager
def _rig(gateway: Gateway, directory: Path, settings: Mapping[str, JsonValue]) -> Iterator[_Rig]:
    with wire_server(_provider) as provider, wire_server(lambda _: Reply(status=202)) as datadog:
        environment: Final = {
            "DD_API_KEY": "synthetic-dd-key",
            "DD_SITE": "us5.datadoghq.com",
            "DD_BASE_URL": datadog.url,
        }
        config: Final = _config(directory, provider, settings)
        with owned_proxy_process(gateway, directory, environment, config=config, workers=2) as owned:
            yield _Rig(gateway=owned.gateway, datadog=datadog)


def test_the_span_carries_the_answers_the_caller_got_and_their_confidence(gateway: Gateway, tmp_path: Path) -> None:
    with _rig(gateway, tmp_path, {}) as rig:
        for route in _REQUESTS:
            response, meta = rig.decide(route)

            (message,) = _MESSAGES.validate_python(_META.validate_python(meta["output"])["messages"])
            assert json.loads(str(message["content"])) == response["answers"], route
            assert _META.validate_python(meta["metadata"])["decision_confidence"] == {"severity": 0.8}, route


@pytest.mark.parametrize(
    "settings",
    ({"turn_off_message_logging": True}, {"datadog_llm_observability_params": {"turn_off_message_logging": True}}),
    ids=("every-callback", "this-callback"),
)
def test_a_redacted_span_carries_no_answer_and_no_confidence(
    gateway: Gateway, tmp_path: Path, settings: Mapping[str, JsonValue]
) -> None:
    with _rig(gateway, tmp_path, settings) as rig:
        response, meta = rig.decide("/v1/systemone")

    assert response["answers"] == _ANSWERS
    assert "decision_confidence" not in _META.validate_python(meta["metadata"])
    assert "severity" not in json.dumps(meta)
    assert "high" not in json.dumps(meta["output"])
