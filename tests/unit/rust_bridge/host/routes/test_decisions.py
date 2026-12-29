from collections.abc import Callable, Mapping
from typing import Final

import httpx
import pytest

import litellm
from litellm.constants import HTTP_HANDLER_CONNECT_TIMEOUT_SECONDS
from litellm.rust_bridge import _rust
from litellm.rust_bridge.host.routes import decisions as decisions_host

_OPENAI_CALL: Final = {
    "model": "hosted_vllm/judge",
    "api_base": "https://judge.example/v1",
    "input": "the ticket",
    "questions": [{"type": "predicate", "instructions": "Is it?"}],
}
_SYSTEMONE_CALL: Final = {
    "model": "hosted_vllm/judge",
    "api_base": "https://judge.example/v1",
    "state": "the ticket",
    "questions": {"is_it": {"type": "noul", "instructions": "Is it?"}},
}


def test_a_call_is_projected_into_the_values_rust_reads(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "drop_params", True)
    monkeypatch.setattr(litellm, "vertex_project", "global-project")

    native: Final = decisions_host.native_call(
        "openai",
        {
            **_OPENAI_CALL,
            "api_key": "<API_KEY>",
            "timeout": 7,
            "extra_headers": {"x-trace": "7"},
            "model_info": {"id": "deployment", "supports_audio_input": True},
            "vertex_location": "eu",
        },
    )

    assert native == {
        "format": "openai",
        "body": {name: _OPENAI_CALL[name] for name in ("model", "input", "questions")},
        "model": "hosted_vllm/judge",
        "custom_llm_provider": None,
        "api_base": "https://judge.example/v1",
        "api_key": "<API_KEY>",
        "extra_headers": (("x-trace", "7"),),
        "timeout_seconds": 7.0,
        "connect_timeout_seconds": 7,
        "caller_drop_params": False,
        "drop_params": True,
        "model_info": {
            "mode": "decisions",
            "supports_box_questions": None,
            "supports_audio_input": True,
            "supports_video_input": None,
            "supports_pdf_input": None,
        },
        "vertex": {
            "vertex_location": "eu",
            "vertex_ai_project": "global-project",
            "vertex_ai_location": litellm.vertex_location,
        },
    }


@pytest.mark.parametrize(
    ("timeout", "connect", "read"), ((30, 30, 30.0), (None, HTTP_HANDLER_CONNECT_TIMEOUT_SECONDS, 90.0))
)
def test_connecting_may_take_as_long_as_python_lets_it(
    monkeypatch: pytest.MonkeyPatch, timeout: int | None, connect: float, read: float
) -> None:
    monkeypatch.setattr(litellm, "request_timeout", 90)

    native: Final = decisions_host.native_call("system_one", {**_SYSTEMONE_CALL, "timeout": timeout})

    assert (native["connect_timeout_seconds"], native["timeout_seconds"]) == (connect, read)


def test_a_state_sent_to_decisions_is_read_in_the_system_one_format() -> None:
    assert decisions_host.native_call("openai", _SYSTEMONE_CALL)["format"] == "system_one"


@pytest.mark.parametrize(("mode", "sent"), (("decisions", True), ("evaluation", True), ("chat", None), (None, True)))
def test_a_media_flag_of_a_deployment_in_another_mode_is_left_out(mode: str | None, sent: bool | None) -> None:
    native: Final = decisions_host.native_call(
        "system_one", {**_SYSTEMONE_CALL, "model_info": {"mode": mode, "supports_audio_input": True}}
    )

    model_info: Final = native["model_info"]
    assert isinstance(model_info, Mapping)
    assert model_info["supports_audio_input"] is sent


@pytest.mark.parametrize(
    "changes",
    (
        pytest.param({"model": "ollama_chat/d3:4b"}, id="unported_provider"),
        pytest.param({"api_base": "https://judge.example\\@127.0.0.1/v1"}, id="base_parsers_read_apart"),
        pytest.param({"extra_headers": {"bad name": "x"}}, id="refused_header"),
        pytest.param({"model": "laya/unknown"}, id="refused_model"),
        pytest.param({"timeout": httpx.Timeout(5, connect=1)}, id="phase_timeout"),
    ),
)
def test_a_call_a_deployment_hook_made_python_only_is_declined_before_it_starts(changes: Mapping[str, object]) -> None:
    with pytest.raises(_rust.RustBridgeDeclined):
        decisions_host.native_call("system_one", {**_SYSTEMONE_CALL, **changes})


@pytest.mark.parametrize(
    ("model", "expected"),
    (
        pytest.param("openai/judge", ("https://global.example", "global-openai"), id="openai"),
        pytest.param("azure/judge", ("https://global.example", None), id="azure"),
        pytest.param("typesafe/jev", (None, None), id="other"),
    ),
)
def test_only_the_openai_family_takes_the_sdk_wide_connection(
    monkeypatch: pytest.MonkeyPatch, model: str, expected: tuple[str | None, str | None]
) -> None:
    monkeypatch.setattr(litellm, "api_base", "https://global.example")
    monkeypatch.setattr(litellm, "api_key", None)
    monkeypatch.setattr(litellm, "openai_key", "global-openai")

    target: Final = decisions_host.decisions_target({"model": model})

    assert decisions_host.connection_defaults(target) == expected


def _native_error(failure: str | None, build: Callable[[], Exception]) -> Exception:
    error: Final = build()
    if failure is not None:
        setattr(error, "decisions_failure", failure)  # noqa: B010  # rust sets the marker on the exception it raises
    return error


@pytest.mark.parametrize(
    ("failure", "public", "status"),
    (
        ("unsupported_params", litellm.UnsupportedParamsError, 400),
        ("bad_request", litellm.BadRequestError, 400),
        ("image_fetch", litellm.ImageFetchError, 400),
        ("missing_credential", litellm.AuthenticationError, 401),
        ("invalid_response", litellm.InternalServerError, 500),
        ("connect_timeout", litellm.Timeout, 408),
        ("read_timeout", litellm.Timeout, 408),
        (None, litellm.APIConnectionError, 500),
    ),
)
def test_a_native_failure_raises_the_exception_python_raises_for_it(
    failure: str | None, public: type[Exception], status: int
) -> None:
    raised: Final = decisions_host.map_failure(
        _native_error(failure, lambda: ValueError("the reason")), {**_OPENAI_CALL, "model": "openai/judge"}
    )

    assert type(raised) is public
    assert getattr(raised, "status_code", None) == status


@pytest.mark.parametrize(
    ("status", "public"),
    ((400, litellm.BadRequestError), (401, litellm.AuthenticationError), (429, litellm.RateLimitError)),
)
def test_an_upstream_failure_keeps_its_status_body_and_headers(status: int, public: type[Exception]) -> None:
    error: Final = _rust.RustUpstreamError(status, '{"error": "why"}')
    setattr(error, "headers", [("retry-after", "3")])  # noqa: B010  # rust sets the headers on the exception it raises

    raised: Final = decisions_host.map_failure(error, _OPENAI_CALL)

    assert isinstance(raised, public)
    assert "why" in str(raised)
    response: Final = getattr(raised, "response", None)
    assert isinstance(response, httpx.Response)
    assert response.status_code == status


def test_minting_returns_only_the_auth_headers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("AZURE_AI_API_KEY", raising=False)

    minted: Final = decisions_host.mint_auth_headers(
        "azure_ai", {**_OPENAI_CALL, "model": "azure_ai/judge", "azure_ad_token_provider": lambda: "<TOKEN>"}
    )

    assert minted == (("Authorization", "Bearer <TOKEN>"),)


def test_a_reply_becomes_the_public_response_with_its_cost_facts() -> None:
    reply: Final = decisions_host.response(
        {
            "systemone": {"model": "judge", "answers": {"is_it": {"type": "noul", "noul": 0.5}}},
            "openai": None,
            "custom_llm_provider": "openrouter",
            "model": "typesafe/jev",
            "response_model": "judge",
            "provider_cost": 0.25,
        }
    )

    assert reply.answers["is_it"].noul == 0.5
    assert reply._hidden_params["custom_llm_provider"] == "openrouter"
    assert reply._hidden_params["additional_headers"]["llm_provider-x-litellm-response-cost"] == 0.25
