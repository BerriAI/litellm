import json
import uuid
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Final

import pytest
from integration._support.client import gateway_from_environment
from integration._support.process import OwnedProxy, graceful_stop_seconds, owned_proxy_process
from integration._support.wire import Reply, Request, Wire, wire_server
from integration.providers._cache_control_marks_support import marker_of, owned_config

# The shipped cost map declares gemini-4-carbon without minimal or xhigh, and gemini-4-hydrogen with xhigh
# and without minimal (supports_minimal_reasoning_effort / supports_xhigh_reasoning_effort)
_NO_XHIGH: Final = "gemini-4-carbon"
_XHIGH: Final = "gemini-4-hydrogen"
_BACKENDS: Final = (_NO_XHIGH, _XHIGH)
# The model group names leave out the backend name, so only the error text itself can name the model
_GROUPS: Final = {_NO_XHIGH: "levels-without-xhigh", _XHIGH: "levels-with-xhigh"}
_TIMEOUT: Final = 2 * graceful_stop_seconds() + 120
_REPLY: Final = json.dumps(
    {
        "candidates": [{"content": {"role": "model", "parts": [{"text": "done"}]}, "finishReason": "STOP"}],
        "usageMetadata": {"promptTokenCount": 8, "candidatesTokenCount": 1, "totalTokenCount": 9},
    }
).encode()


@dataclass(frozen=True, slots=True)
class _Rig:
    owned: OwnedProxy
    wire: Wire


def _gemini_peer(request: Request) -> Reply:
    return Reply(body=_REPLY)


@pytest.fixture(scope="module")
def rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[_Rig]:
    directory: Final = tmp_path_factory.mktemp("gemini-reasoning-effort-message")
    with gateway_from_environment() as gateway, wire_server(_gemini_peer) as wire:
        config: Final = owned_config(
            directory,
            [
                {
                    "model_name": _GROUPS[backend],
                    "litellm_params": {
                        "model": f"gemini/{backend}",
                        "api_base": wire.url,
                        "api_key": "synthetic-gemini-key",
                    },
                    "model_info": {"id": f"{_GROUPS[backend]}-{uuid.uuid4().hex}"},
                }
                for backend in _BACKENDS
            ],
            litellm_settings={"cache": False},
        )
        with owned_proxy_process(gateway, directory, {}, config=config, client_timeout=120) as owned:
            yield _Rig(owned, wire)


def _send(rig: _Rig, backend: str, reasoning_effort: str) -> tuple[int, str, str]:
    marker: Final = uuid.uuid4().hex
    response: Final = rig.owned.gateway.request(
        "POST",
        "/v1/chat/completions",
        {
            "model": _GROUPS[backend],
            "max_tokens": 16,
            "reasoning_effort": reasoning_effort,
            "messages": [{"role": "user", "content": f"Say done. marker-{marker}"}],
        },
    )
    return response.status_code, response.text, marker


def _reached(rig: _Rig) -> tuple[tuple[str, str], ...]:
    return tuple((request.target, marker_of(request)) for request in rig.wire.drain())


@pytest.mark.timeout(_TIMEOUT)
@pytest.mark.parametrize("backend", _BACKENDS)
def test_an_accepted_reasoning_effort_reaches_gemini(rig: _Rig, backend: str) -> None:
    status, text, marker = _send(rig, backend, "high")
    assert status == 200, text
    assert _reached(rig) == ((f"/models/{backend}:generateContent", marker),)


@pytest.mark.timeout(_TIMEOUT)
@pytest.mark.parametrize(("backend", "reasoning_effort"), [(_NO_XHIGH, "xhigh"), (_XHIGH, "max")])
def test_an_unaccepted_reasoning_effort_is_rejected_before_gemini(
    rig: _Rig, backend: str, reasoning_effort: str
) -> None:
    status, text, _ = _send(rig, backend, reasoning_effort)
    control_status, control_text, control_marker = _send(rig, backend, "high")
    assert status == 400, text
    assert "reasoning_effort" in text, text
    assert control_status == 200, control_text
    assert _reached(rig) == ((f"/models/{backend}:generateContent", control_marker),)


@pytest.mark.timeout(_TIMEOUT)
@pytest.mark.xfail(strict=True, raises=AssertionError, reason=(
        "BUG: a Gemini reasoning_effort 400 lists one global set of values for every model, never names the model "
    "and suggests drop_params, which does not suppress it https://github.com/BerriAI/litellm/issues/59630"
    ))
@pytest.mark.parametrize(
    ("backend", "reasoning_effort", "offered", "not_offered"),
    [(_NO_XHIGH, "xhigh", "'high'", "'minimal'"), (_XHIGH, "max", "'xhigh'", "'minimal'")],
)
def test_an_unaccepted_reasoning_effort_error_names_the_model_and_the_values_it_accepts(
    rig: _Rig, backend: str, reasoning_effort: str, offered: str, not_offered: str
) -> None:
    status, text, _ = _send(rig, backend, reasoning_effort)
    if status != 400:
        pytest.fail(f"expected the unaccepted reasoning_effort to be rejected: {status} {text}")
    message: Final = json.loads(text)["error"]["message"]
    assert backend in message, message
    assert offered in message, message
    assert not_offered not in message, message
    assert "drop_params" not in message, message
