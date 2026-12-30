import json
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from itertools import chain
from pathlib import Path
from typing import Final

import pytest
import yaml
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from integration._support.client import Gateway, Scenario, eventually, gateway_from_environment, object_value
from integration._support.process import owned_proxy_process
from integration._support.upstream import delete_scenario, register_scenario
from integration._support.wire import Reply, Request, Wire, wire_server
from pydantic import JsonValue

from tests.integration.cost_calculation.cost_tracking_case import JsonResponse

pytestmark: Final = pytest.mark.shares_worker_state

TOKEN_PATH: Final = "/token"
OBSERVE: Final = "model-armor-observe"
ENFORCE: Final = "model-armor-enforce"
OBSERVE_SKIPPING_TOOLS: Final = "model-armor-observe-skipping-tools"
FLAGGED: Final = {"sdp": {"sdpFilterResult": {"inspectResult": {"matchState": "MATCH_FOUND"}}}}
CLEAN: Final = {"sdp": {"sdpFilterResult": {"inspectResult": {"matchState": "NO_MATCH_FOUND"}}}}

Scan = tuple[str, str]


def _model_armor(filter_results: Mapping[str, object]) -> Callable[[Request], Reply]:
    def respond(request: Request) -> Reply:
        if request.target.startswith(TOKEN_PATH):
            return Reply(
                body=json.dumps(
                    {"access_token": "synthetic-google-token", "expires_in": 3600, "token_type": "Bearer"}
                ).encode()
            )
        return Reply(body=json.dumps({"sanitizationResult": {"filterResults": filter_results}}).encode())

    return respond


def _guardrail(
    name: str, mode: str | Sequence[str], armor_url: str, private_key: str, **params: object
) -> dict[str, object]:
    return {
        "guardrail_name": name,
        "litellm_params": {
            "guardrail": "model_armor",
            "mode": mode,
            "default_on": True,
            **params,
            "project_id": "synthetic-project",
            "location": "us",
            "template_id": name,
            "api_endpoint": armor_url,
            "credentials": json.dumps(
                {
                    "type": "service_account",
                    "client_email": "synthetic@synthetic-project.iam.gserviceaccount.com",
                    "private_key": private_key,
                    "token_uri": armor_url + TOKEN_PATH,
                }
            ),
        },
    }


def _config(observe_url: str, enforce_url: str, skip_tool_url: str, root: Path) -> Path:
    private_key: Final = (
        rsa.generate_private_key(public_exponent=65537, key_size=2048)
        .private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
        .decode()
    )
    config: Final = yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
    config["litellm_settings"]["cache"] = False
    config["guardrails"] = [
        _guardrail(OBSERVE, "logging_only", observe_url, private_key),
        _guardrail(ENFORCE, ["pre_call", "post_call"], enforce_url, private_key),
        _guardrail(
            OBSERVE_SKIPPING_TOOLS,
            "logging_only",
            skip_tool_url,
            private_key,
            default_on=False,
            skip_tool_message_in_guardrail=True,
        ),
    ]
    path: Final = root / "model-armor-logging-only-content.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


def _scans(wire: Wire) -> tuple[Scan, ...]:
    payloads: Final = (
        json.loads(request.body) for request in wire.drain() if not request.target.startswith(TOKEN_PATH)
    )
    return tuple(sorted((field, body["text"]) for field, body in chain.from_iterable(map(dict.items, payloads))))


@dataclass(frozen=True, slots=True)
class Exchange:
    status: int
    message: dict[str, JsonValue]
    observed: tuple[Scan, ...]
    enforced: tuple[Scan, ...]
    skip_tool_observed: tuple[Scan, ...]
    observe_statuses: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Rig:
    gateway: Gateway
    observe: Wire
    enforce: Wire
    skip_tool: Wire
    scenario: Scenario

    def chat(
        self, messages: Sequence[JsonValue], reply: Mapping[str, JsonValue], guardrails: Sequence[str] = ()
    ) -> Exchange:
        scenario_id: Final = f"model-armor-content-{uuid.uuid4().hex}"
        upstream: Final = register_scenario(
            scenario_id,
            JsonResponse(
                content_type="application/json",
                body={
                    "id": "chatcmpl-$UNIQUE_ID",
                    "object": "chat.completion",
                    "created": 1,
                    "model": "gpt-4o-mini",
                    "choices": [{"index": 0, "message": dict(reply), "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 9, "completion_tokens": 5, "total_tokens": 14},
                },
            ),
        )
        try:
            model: Final = self.scenario.model(
                model="openai/gpt-4o-mini", api_base=f"{upstream.api_base()}/v1", api_key="synthetic-provider-key"
            )
            self.observe.drain()
            self.enforce.drain()
            self.skip_tool.drain()
            response: Final = self.gateway.request(
                "POST",
                "/v1/chat/completions",
                {
                    "model": model,
                    "messages": list(messages),
                    **({"guardrails": list(guardrails)} if guardrails else {}),
                },
            )
            assert response.status_code == 200, response.text
            body: Final = object_value(response.json())
            rows: Final = eventually(
                lambda: self.gateway.rows(
                    'SELECT metadata FROM "LiteLLM_SpendLogs" WHERE request_id=%s', (str(body["id"]),)
                ),
                lambda values: len(values) == 1,
                seconds=70,
            )
        finally:
            delete_scenario(upstream)
        entries: Final = object_value(rows[0]["metadata"]).get("guardrail_information")
        choices: Final = body["choices"]
        assert isinstance(entries, list) and isinstance(choices, list), (rows, body)
        return Exchange(
            status=response.status_code,
            message=object_value(object_value(choices[0])["message"]),
            observed=_scans(self.observe),
            enforced=_scans(self.enforce),
            skip_tool_observed=_scans(self.skip_tool),
            observe_statuses=tuple(
                str(entry["guardrail_status"])
                for entry in map(object_value, entries)
                if entry["guardrail_name"] == OBSERVE
            ),
        )


@pytest.fixture(scope="module")
def rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Rig]:
    root: Final = tmp_path_factory.mktemp("model-armor-logging-only-content")
    with (
        gateway_from_environment() as gateway,
        wire_server(_model_armor(FLAGGED)) as observe,
        wire_server(_model_armor(CLEAN)) as enforce,
        wire_server(_model_armor(FLAGGED)) as skip_tool,
        owned_proxy_process(gateway, root, {}, config=_config(observe.url, enforce.url, skip_tool.url, root)) as owned,
        owned.gateway.scenario() as scenario,
    ):
        yield Rig(owned.gateway, observe, enforce, skip_tool, scenario)


def test_logging_only_scans_only_the_latest_user_turn_that_pre_call_scans(rig: Rig) -> None:
    marker: Final = uuid.uuid4().hex
    latest: Final = f"latest question {marker}"
    reply: Final = f"final answer {marker}"

    exchange: Final = rig.chat(
        [
            {"role": "system", "content": f"system rules {marker}"},
            {"role": "user", "content": f"first question {marker}"},
            {"role": "assistant", "content": f"earlier answer {marker}"},
            {"role": "user", "content": latest},
        ],
        {"role": "assistant", "content": reply},
    )

    assert exchange.enforced == (("modelResponseData", reply), ("userPromptData", latest))
    assert exchange.observed == exchange.enforced
    assert exchange.message["content"] == reply
    assert exchange.observe_statuses == ("guardrail_flagged", "guardrail_flagged")


def test_logging_only_scans_a_reply_that_is_only_a_tool_call_like_post_call(rig: Rig) -> None:
    marker: Final = uuid.uuid4().hex
    prompt: Final = f"email the report {marker}"
    arguments: Final = json.dumps({"body": f"secret {marker}"})
    tool_calls: Final[list[JsonValue]] = [
        {"id": "call_1", "type": "function", "function": {"name": "send_email", "arguments": arguments}}
    ]

    exchange: Final = rig.chat(
        [{"role": "user", "content": prompt}],
        {"role": "assistant", "content": None, "tool_calls": tool_calls},
    )

    (response_field, response_text), prompt_scan = exchange.enforced
    assert (response_field, prompt_scan) == ("modelResponseData", ("userPromptData", prompt))
    assert json.loads(response_text)["function"] == {"name": "send_email", "arguments": arguments}
    assert exchange.observed == exchange.enforced
    assert exchange.message["tool_calls"] == tool_calls
    assert exchange.observe_statuses == ("guardrail_flagged", "guardrail_flagged")


def test_logging_only_scans_text_and_tool_calls_together_like_post_call(rig: Rig) -> None:
    marker: Final = uuid.uuid4().hex
    text: Final = f"sending it now {marker}"
    arguments: Final = json.dumps({"body": f"secret {marker}"})

    exchange: Final = rig.chat(
        [{"role": "user", "content": f"email the report {marker}"}],
        {
            "role": "assistant",
            "content": text,
            "tool_calls": [
                {"id": "call_1", "type": "function", "function": {"name": "send_email", "arguments": arguments}},
                {"id": "call_2", "type": "function", "function": {"name": "archive", "arguments": "{}"}},
            ],
        },
    )

    response_scans: Final = tuple(scanned for field, scanned in exchange.enforced if field == "modelResponseData")
    assert len(response_scans) == 1
    assert all(part in response_scans[0] for part in (text, json.dumps(arguments)[1:-1], "archive"))
    assert exchange.observed == exchange.enforced
    assert exchange.observe_statuses == ("guardrail_flagged", "guardrail_flagged")


@pytest.mark.parametrize("trailing_role", ["system", "developer", "assistant"])
def test_logging_only_scans_the_latest_user_turn_and_what_follows_it_when_another_role_ends_the_prompt(
    rig: Rig, trailing_role: str
) -> None:
    marker: Final = uuid.uuid4().hex
    latest: Final = f"latest question {marker}"
    trailing: Final = f"trailing {trailing_role} text {marker}"

    exchange: Final = rig.chat(
        [
            {"role": "user", "content": f"first question {marker}"},
            {"role": "assistant", "content": f"earlier answer {marker}"},
            {"role": "user", "content": latest},
            {"role": trailing_role, "content": trailing},
        ],
        {"role": "assistant", "content": f"final answer {marker}"},
    )

    assert ("userPromptData", f"{latest}\n{trailing}") in exchange.observed
    assert exchange.observe_statuses == ("guardrail_flagged", "guardrail_flagged")


def test_logging_only_scans_the_user_turn_before_a_tool_result_the_guardrail_skips(rig: Rig) -> None:
    marker: Final = uuid.uuid4().hex
    prompt: Final = f"look up the order {marker}"

    exchange: Final = rig.chat(
        [
            {"role": "user", "content": prompt},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": "call_1", "type": "function", "function": {"name": "find_order", "arguments": "{}"}}
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": f"order record {marker}"},
        ],
        {"role": "assistant", "content": f"final answer {marker}"},
        guardrails=(OBSERVE_SKIPPING_TOOLS,),
    )

    assert ("userPromptData", prompt) in exchange.skip_tool_observed
    assert exchange.status == 200
