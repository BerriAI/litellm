from functools import partial
from typing import Final

import pytest

import litellm
from litellm.types.decisions import DecisionsResponse, OpenAIDecisionResponse
from tests.test_litellm_rust.decisions.data import API_KEY, CALLS, Format, call
from tests.test_litellm_rust.support.recording_server import RecordingServer, ResponseSpec
from tests.test_litellm_rust.support.routing import assert_served_natively, call_public

pytestmark = pytest.mark.requires_rust_extension

_MINTING_PROVIDERS: Final = {"openai": "azure", "system_one": "azure_ai"}
_MINTED: Final = "minted-by-python"
_PATHS: Final = {"openai": "/v1/decisions", "system_one": "/v1/systemone"}


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", (False, True), ids=("sync", "async"))
async def test_a_call_reaches_the_provider_and_comes_back_in_the_callers_format(
    server: RecordingServer, request_format: Format, asynchronous: bool
) -> None:
    reply: Final = await call(
        server,
        request_format,
        asynchronous=asynchronous,
        api_key=API_KEY,
        extra_headers={"x-trace": "7"},
        metadata={"team": "t"},
    )

    [sent] = server.requests
    assert sent.path == _PATHS[request_format]
    assert sent.headers["authorization"] == f"Bearer {API_KEY}"
    assert sent.headers["x-trace"] == "7"
    assert sent.body == {**CALLS[request_format], "model": "judge"}
    match reply:
        case OpenAIDecisionResponse():
            assert request_format == "openai"
            assert reply.answers[0].probability == 0.75
        case DecisionsResponse():
            assert request_format == "system_one"
            assert reply.answers["is_it"].noul == 0.75
        case _:
            pytest.fail(f"unexpected reply {reply!r}")
    assert_served_natively(server, reply)


@pytest.mark.asyncio
async def test_a_call_with_no_key_reads_it_where_python_does(
    server: RecordingServer, request_format: Format, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", API_KEY)
    monkeypatch.setenv("TYPESAFE_API_KEY", API_KEY)

    _ = await call(server, request_format, asynchronous=True, api_key=None)

    assert server.requests[0].headers["authorization"] == f"Bearer {API_KEY}"


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", (False, True), ids=("sync", "async"))
async def test_a_key_python_mints_is_the_one_that_is_sent(
    server: RecordingServer, request_format: Format, asynchronous: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("AZURE_AI_API_KEY", raising=False)
    monkeypatch.delenv("AZURE_API_KEY", raising=False)

    reply: Final = await call(
        server,
        request_format,
        asynchronous=asynchronous,
        model=f"{_MINTING_PROVIDERS[request_format]}/judge",
        api_key=None,
        azure_ad_token_provider=lambda: _MINTED,
    )

    assert server.requests[0].headers["authorization"] == f"Bearer {_MINTED}"
    assert_served_natively(server, reply)


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", (False, True), ids=("sync", "async"))
async def test_a_key_is_minted_for_a_model_passed_by_position(
    server: RecordingServer, request_format: Format, asynchronous: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("AZURE_AI_API_KEY", raising=False)
    monkeypatch.delenv("AZURE_API_KEY", raising=False)
    sync, asynchronous_entry = (
        (litellm.decisions, litellm.adecisions)
        if request_format == "openai"
        else (litellm.systemone, litellm.asystemone)
    )
    model: Final = f"{_MINTING_PROVIDERS[request_format]}/judge"
    request: Final = {name: value for name, value in CALLS[request_format].items() if name != "model"}

    reply: Final = await call_public(
        partial(sync, model),
        partial(asynchronous_entry, model),
        request,
        server,
        asynchronous=asynchronous,
        api_key=None,
        azure_ad_token_provider=lambda: _MINTED,
    )

    assert server.requests[0].headers["authorization"] == f"Bearer {_MINTED}"
    assert_served_natively(server, reply)


@pytest.mark.asyncio
async def test_eevo_answers_with_an_empty_box_and_several_choices(recording_server: RecordingServer) -> None:
    answers: Final = {
        "label": {"type": "box", "box": None, "found": 0.03},
        "actions": {
            "type": "choice",
            "multiple": True,
            "choices": ["refund", "escalate"],
            "probabilities": {"refund": 0.81, "escalate": 0.64},
        },
    }
    recording_server.enqueue(ResponseSpec(body={"model": "eevo-1.3", "answers": answers}))

    reply: Final = await call(
        recording_server,
        "system_one",
        asynchronous=True,
        model="eevo/eevo-1",
        questions={
            "label": {"type": "box", "instructions": "the label in litellm_image_1"},
            "actions": {"type": "choice", "criteria": {"refund": None, "escalate": None}, "multiple": True},
        },
        images=["data:image/png;base64,iVBORw"],
    )

    [sent] = recording_server.requests
    assert sent.body["state"] == "the ticket\n\nlitellm_image_1"
    assert sent.body["assets"] == {"litellm_image_1": {"type": "image", "format": "png", "data_base64": "iVBORw=="}}
    assert isinstance(reply, DecisionsResponse)
    assert reply.model_dump(mode="json")["answers"] == answers
    assert_served_natively(recording_server, reply)


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", (False, True), ids=("sync", "async"))
async def test_gemini_is_sent_the_pdfs_beside_the_input(
    server: RecordingServer, request_format: Format, asynchronous: bool
) -> None:
    server.enqueue(
        ResponseSpec(
            body={
                "answers": {"0": {"type": "noul", "noul": 0.75}, "is_it": {"type": "noul", "noul": 0.75}},
                "usage": {"total_input_tokens": 12},
            }
        )
    )

    reply: Final = await call(
        server,
        request_format,
        asynchronous=asynchronous,
        model="gemini/gemini-decision-2",
        documents=["data:application/pdf;base64,JVBERi0=", "https://example.com/a.pdf"],
    )

    assert server.requests[0].body["input"] == [
        {"type": "text", "text": "the ticket"},
        {"type": "document", "data": "JVBERi0=", "mime_type": "application/pdf"},
        {"type": "document", "uri": "https://example.com/a.pdf", "mime_type": "application/pdf"},
    ]
    assert_served_natively(server, reply)
