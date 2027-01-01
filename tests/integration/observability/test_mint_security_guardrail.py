import json
import uuid
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import httpx
import pytest
import yaml
from integration._support.client import Gateway, eventually, gateway_from_environment, object_value
from integration._support.database import read_rows
from integration._support.process import owned_proxy_process
from integration._support.wire import Reply, Request, Wire, wire_server

pytestmark: Final = pytest.mark.shares_worker_state

ACCESS_KEY: Final = "synthetic-mint-access-key"
SECRET: Final = "synthetic-mint-secret"
DENIED: Final = "synthetic mint denied marker"
DENIAL: Final = "synthetic mint denial"
PRE_CALL: Final = "mint-pre"
POST_CALL: Final = "mint-post"


def _verdict(request: Request) -> Reply:
    texts: Final = json.loads(request.body)["texts"]
    if any(DENIED in text for text in texts):
        return _json({"action": "BLOCKED", "blocked_reason": DENIAL})
    if any(SECRET in text for text in texts):
        return _json({"action": "GUARDRAIL_INTERVENED", "texts": [text.replace(SECRET, "edited") for text in texts]})
    return _json({"action": "NONE"})


def _json(body: Mapping[str, object]) -> Reply:
    return Reply(body=json.dumps(body).encode())


def _echo_provider(request: Request) -> Reply:
    body: Final = json.loads(request.body)
    reply: Final = f"echo {body['messages'][-1]['content']}"
    envelope: Final = {"id": "chatcmpl-" + uuid.uuid4().hex, "created": 1, "model": "gpt-4o-mini"}
    if not body.get("stream"):
        choice: Final = {"index": 0, "message": {"role": "assistant", "content": reply}, "finish_reason": "stop"}
        usage: Final = {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
        return _json({**envelope, "object": "chat.completion", "choices": [choice], "usage": usage})
    deltas: Final = (
        *({"index": 0, "delta": {"content": f"{word} "}, "finish_reason": None} for word in reply.split(" ")),
        {"index": 0, "delta": {}, "finish_reason": "stop"},
    )
    chunks: Final = ({**envelope, "object": "chat.completion.chunk", "choices": [delta]} for delta in deltas)
    events: Final = "".join(f"data: {json.dumps(chunk)}\n\n" for chunk in chunks) + "data: [DONE]\n\n"
    return Reply(body=events.encode(), content_type="text/event-stream")


def _mint(name: str, mode: str, policy: str) -> dict[str, object]:
    return {
        "guardrail_name": name,
        "litellm_params": {
            "guardrail": "mint-security",
            "mode": mode,
            "default_on": False,
            "api_base": policy,
            "api_key": ACCESS_KEY,
        },
    }


@dataclass(frozen=True, slots=True)
class Rig:
    proxy: Gateway
    policy: Wire
    provider: Wire
    model: str


@pytest.fixture(scope="module")
def rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Rig]:
    root: Final = tmp_path_factory.mktemp("mint")
    with (
        gateway_from_environment() as gateway,
        wire_server(_verdict) as policy,
        wire_server(_echo_provider) as provider,
    ):
        config: Final = yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
        config["litellm_settings"]["cache"] = False
        config["guardrails"] = [
            _mint(PRE_CALL, "pre_call", policy.url),
            _mint(POST_CALL, "post_call", policy.url),
        ]
        path: Final = root / "mint.yaml"
        path.write_text(yaml.safe_dump(config))
        with (
            owned_proxy_process(gateway, root, {}, config=path, workers=2) as owned,
            owned.gateway.scenario() as scenario,
        ):
            model: Final = scenario.model(
                model="openai/gpt-4o-mini", api_base=provider.url + "/v1", api_key="synthetic-openai-key"
            )
            yield Rig(owned.gateway, policy, provider, model)


def _chat(rig: Rig, guardrail: str, text: str, *, stream: bool = False) -> httpx.Response:
    rig.policy.drain()
    rig.provider.drain()
    return rig.proxy.request(
        "POST",
        "/v1/chat/completions",
        {
            "model": rig.model,
            "messages": [{"role": "user", "content": text}],
            "guardrails": [guardrail],
            "stream": stream,
        },
    )


def _only_check(rig: Rig) -> Mapping[str, object]:
    checks: Final = rig.policy.drain()
    assert len(checks) == 1, checks
    assert checks[0].target == "/beta/litellm_basic_guardrail_api", checks[0].target
    assert checks[0].headers.get("x-api-key") == ACCESS_KEY
    return json.loads(checks[0].body)


REFUSED: Final = pytest.mark.parametrize(
    ("prompt", "reason"),
    [
        pytest.param(f"{DENIED} please", DENIAL, id="block"),
        pytest.param(f"deploy with {SECRET}", "edited", id="edited-answer"),
    ],
)


@REFUSED
@pytest.mark.parametrize("stream", [False, True])
def test_refused_prompt_never_reaches_the_provider(rig: Rig, prompt: str, reason: str, stream: bool) -> None:
    response: Final = _chat(rig, PRE_CALL, prompt, stream=stream)

    assert response.status_code == 400 and reason in response.text, response.text
    assert rig.provider.drain() == ()
    assert _only_check(rig)["input_type"] == "request"


@REFUSED
@pytest.mark.parametrize("stream", [False, True])
def test_refused_reply_never_reaches_the_caller(rig: Rig, prompt: str, reason: str, stream: bool) -> None:
    response: Final = _chat(rig, POST_CALL, prompt, stream=stream)

    assert reason in response.text, response.text
    assert "echo" not in response.text, response.text
    assert len(rig.provider.drain()) == 1
    assert _only_check(rig)["input_type"] == "response"


@pytest.mark.parametrize("stream", [False, True])
def test_allowed_reply_is_checked_once_and_logged_once(rig: Rig, stream: bool) -> None:
    prompt: Final = "synthetic mint allowed prompt " + uuid.uuid4().hex
    response: Final = _chat(rig, POST_CALL, prompt, stream=stream)

    assert response.status_code == 200, response.text
    assert prompt.rsplit(" ", 1)[-1] in response.text
    assert _only_check(rig)["input_type"] == "response"
    rows: Final = eventually(
        lambda: read_rows(
            'SELECT metadata FROM "LiteLLM_SpendLogs" WHERE request_id=%s OR metadata::text LIKE %s',
            (response.headers["x-litellm-call-id"], f"%{response.headers['x-litellm-call-id']}%"),
        ),
        lambda values: len(values) == 1,
        seconds=70,
    )
    entries: Final = object_value(rows[0]["metadata"])["guardrail_information"]
    assert isinstance(entries, list) and len(entries) == 1, entries
    entry: Final = object_value(entries[0])
    assert (entry["guardrail_name"], entry["guardrail_status"]) == (POST_CALL, "success"), entry
