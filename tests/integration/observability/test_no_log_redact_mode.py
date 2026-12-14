import json
import uuid
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from itertools import chain
from pathlib import Path
from types import MappingProxyType
from typing import Final

import httpx
import pytest
import yaml
from integration._support.client import Gateway, Scenario, eventually, gateway_from_environment
from integration._support.process import owned_proxy
from integration._support.wire import Reply, Request, Wire, wire_server
from prometheus_client.parser import text_string_to_metric_families
from pydantic import JsonValue

pytestmark: Final = pytest.mark.shares_worker_state

_INPUT_COST: Final = 0.001
_OUTPUT_COST: Final = 0.002
_PROMPT_TOKENS: Final = 11
_COMPLETION_TOKENS: Final = 4
_COST: Final = _PROMPT_TOKENS * _INPUT_COST + _COMPLETION_TOKENS * _OUTPUT_COST
_REQUESTS_METRIC: Final = "litellm_requests_metric_total"
_REJECTED_PREFIX: Final = "rejected-"
_OPT_OUT_HEADER: Final = {"litellm-disable-message-redaction": "true"}
_STORED: Final = (
    "SELECT s.spend AS spend, s.messages::text AS messages, s.proxy_server_request::text AS request, "
    's.response::text AS response FROM "LiteLLM_SpendLogs" s '
    'JOIN "LiteLLM_VerificationToken" k ON k.token = s.api_key WHERE k.key_alias=%s'
)


def _upstream(request: Request) -> Reply:
    prompt: Final = json.loads(request.body)["messages"][0]["content"]
    if prompt.startswith(_REJECTED_PREFIX):
        return Reply(
            status=400,
            body=json.dumps(
                {"error": {"message": "scripted rejection", "type": "invalid_request_error", "code": "rejected"}}
            ).encode(),
        )
    return Reply(
        body=json.dumps(
            {
                "id": "chatcmpl-" + uuid.uuid4().hex,
                "object": "chat.completion",
                "created": 1,
                "model": "gpt-4o-mini",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": f"answer to {prompt}"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": _PROMPT_TOKENS,
                    "completion_tokens": _COMPLETION_TOKENS,
                    "total_tokens": _PROMPT_TOKENS + _COMPLETION_TOKENS,
                },
            }
        ).encode()
    )


@dataclass(frozen=True, slots=True)
class _Rig:
    proxy: Gateway
    scenario: Scenario
    sink: Wire
    model: str
    batches: list[Request]  # mutable-ok: drain() consumes the sink queue, later polls must keep earlier batches

    def call(
        self,
        *,
        no_log: bool,
        rejected: bool = False,
        headers: Mapping[str, str] = MappingProxyType({}),
        **key_fields: JsonValue,
    ) -> "_Call":
        alias: Final = f"integration-no-log-mode-{uuid.uuid4().hex}"
        marker: Final = (_REJECTED_PREFIX if rejected else "") + f"prompt-marker-{uuid.uuid4().hex}"
        key: Final = self.scenario.key(key_alias=alias, models=[self.model], **key_fields)
        response: Final = self.proxy.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": self.model,
                "messages": [{"role": "user", "content": marker}],
                "cache": {"no-cache": True},
                **({"no-log": True} if no_log else {}),
            },
            key=key,
            headers=headers,
        )
        assert response.status_code == (400 if rejected else 200), response.text
        return _Call(alias=alias, marker=marker, response=response)

    def events(self, call: "_Call") -> tuple[Mapping[str, object], ...]:
        self.batches.extend(self.sink.drain())
        logged: Final = chain.from_iterable(json.loads(batch.body) for batch in self.batches)
        return tuple(
            event for event in logged if event.get("litellm_call_id") == call.response.headers["x-litellm-call-id"]
        )

    def counted_requests(self, call: "_Call") -> float:
        scrape: Final = self.proxy.request("GET", "/metrics/")
        assert scrape.status_code == 200, scrape.text
        samples: Final = chain.from_iterable(family.samples for family in text_string_to_metric_families(scrape.text))
        return sum(
            sample.value
            for sample in samples
            if sample.name == _REQUESTS_METRIC and sample.labels.get("api_key_alias") == call.alias
        )

    def spend_row(self, call: "_Call") -> Mapping[str, object]:
        return eventually(lambda: self.proxy.rows(_STORED, (call.alias,)), lambda rows: len(rows) == 1, seconds=70)[0]


@dataclass(frozen=True, slots=True)
class _Call:
    alias: str
    marker: str
    response: httpx.Response


@contextmanager
def _rig(directory: Path, litellm_settings: Mapping[str, object]) -> Iterator[_Rig]:
    with (
        wire_server(_upstream) as provider,
        wire_server(lambda _: Reply()) as sink,
        gateway_from_environment() as gateway,
    ):
        config: Final = yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
        config["litellm_settings"].update(
            {"callbacks": ["generic_api", "prometheus"], "DEFAULT_FLUSH_INTERVAL_SECONDS": 1, **litellm_settings}
        )
        config["general_settings"]["store_prompts_in_spend_logs"] = True
        path: Final = directory / "no-log-mode.yaml"
        path.write_text(yaml.safe_dump(config))
        with (
            owned_proxy(gateway, directory, {"GENERIC_LOGGER_ENDPOINT": sink.url}, config=path) as proxy,
            proxy.scenario() as scenario,
        ):
            model: Final = scenario.model(
                api_base=provider.url + "/v1", input_cost_per_token=_INPUT_COST, output_cost_per_token=_OUTPUT_COST
            )
            yield _Rig(proxy=proxy, scenario=scenario, sink=sink, model=model, batches=[])


@pytest.fixture(scope="module")
def redact_rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[_Rig]:
    with _rig(tmp_path_factory.mktemp("no-log-mode-redact"), {"no_log_mode": "redact"}) as rig:
        yield rig


@pytest.fixture(scope="module")
def default_rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[_Rig]:
    with _rig(tmp_path_factory.mktemp("no-log-mode-default"), {}) as rig:
        yield rig


@pytest.mark.timeout(300)
def test_redact_mode_reports_a_no_log_request_everywhere_without_its_prompt_or_answer(redact_rig: _Rig) -> None:
    rig: Final = redact_rig
    plain: Final = rig.call(no_log=False)
    no_log: Final = rig.call(no_log=True)

    plain_events: Final = eventually(lambda: rig.events(plain), lambda events: len(events) == 1, seconds=30)
    assert plain.marker in json.dumps(plain_events[0]), "the sink must carry content for an ordinary request"
    no_log_events: Final = eventually(lambda: rig.events(no_log), lambda events: len(events) == 1, seconds=30)
    event: Final = no_log_events[0]
    assert event["status"] == "success"
    assert (event["prompt_tokens"], event["completion_tokens"]) == (_PROMPT_TOKENS, _COMPLETION_TOKENS)
    assert event["response_cost"] == pytest.approx(_COST)
    assert no_log.marker not in json.dumps(event), event

    assert eventually(lambda: rig.counted_requests(no_log), lambda count: count == 1, seconds=30) == 1

    plain_row: Final = rig.spend_row(plain)
    assert plain.marker in str(plain_row["request"]) + str(plain_row["messages"]), plain_row
    row: Final = rig.spend_row(no_log)
    assert float(str(row["spend"])) == pytest.approx(_COST), row
    assert no_log.marker not in json.dumps(row), row


@pytest.mark.timeout(300)
def test_redact_mode_reports_a_failed_no_log_request_without_its_prompt(redact_rig: _Rig) -> None:
    rig: Final = redact_rig
    plain: Final = rig.call(no_log=False, rejected=True)
    no_log: Final = rig.call(no_log=True, rejected=True)

    assert plain.marker in str(rig.spend_row(plain)["request"]), "an ordinary failed request must keep its prompt"
    events: Final = eventually(lambda: rig.events(no_log), lambda found: len(found) == 1, seconds=30)
    assert events[0]["status"] == "failure"
    assert no_log.marker not in json.dumps(events[0]), events[0]
    row: Final = rig.spend_row(no_log)
    assert no_log.marker not in json.dumps(row), row


@pytest.mark.timeout(300)
def test_redact_mode_redacts_a_no_log_request_from_a_key_allowed_to_opt_out_of_redaction(redact_rig: _Rig) -> None:
    rig: Final = redact_rig
    opt_out: Final = {"allow_client_message_redaction_opt_out": True}
    plain: Final = rig.call(no_log=False, headers=_OPT_OUT_HEADER, metadata=opt_out)
    no_log: Final = rig.call(no_log=True, headers=_OPT_OUT_HEADER, metadata=opt_out)

    plain_events: Final = eventually(lambda: rig.events(plain), lambda events: len(events) == 1, seconds=30)
    assert plain.marker in json.dumps(plain_events[0]), plain_events[0]
    events: Final = eventually(lambda: rig.events(no_log), lambda found: len(found) == 1, seconds=30)
    assert no_log.marker not in json.dumps(events[0]), events[0]
    assert no_log.marker not in json.dumps(rig.spend_row(no_log))


@pytest.mark.timeout(300)
def test_no_log_request_stays_out_of_callbacks_and_metrics_by_default(default_rig: _Rig) -> None:
    rig: Final = default_rig
    no_log: Final = rig.call(no_log=True)
    plain: Final = rig.call(no_log=False)

    assert len(eventually(lambda: rig.events(plain), lambda events: len(events) == 1, seconds=30)) == 1
    assert eventually(lambda: rig.counted_requests(plain), lambda count: count == 1, seconds=30) == 1
    assert rig.events(no_log) == ()
    assert rig.counted_requests(no_log) == 0
