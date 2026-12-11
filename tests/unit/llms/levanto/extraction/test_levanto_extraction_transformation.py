import json
from collections.abc import Mapping
from types import MappingProxyType
from typing import Final

import pytest
import respx

import litellm

_URL: Final = "https://api.levanto.ai/api/alpha/extractions"
_STATE: Final = "Invoice INV-2291 issued 2026-09-02, net 30. Total $1080."
_FIELDS: Final[Mapping[str, Mapping[str, object]]] = MappingProxyType(
    {
        "invoice_number": {"type": "text"},
        "due_date": {"type": "date", "instructions": "Issue date plus the net payment days"},
        "total": {"type": "number", "decimals": 2, "unit": "USD"},
    }
)
_INPUT_TOKENS: Final = 180
_OUTPUT_TOKENS: Final = 134
_RESULT: Final[Mapping[str, object]] = {
    "model": "levanto-sage-2",
    "answers": {
        "invoice_number": {
            "type": "text",
            "value": "INV-2291",
            "guess": "INV-2291",
            "p_null": 0.01,
            "confidence": 0.99,
            "span": [8, 16],
            "text": "INV-2291",
        },
        "due_date": {"type": "date", "value": "2026-10-02", "p_null": 0.02, "confidence": 0.98},
        "total": {
            "type": "number",
            "value": 1080,
            "p_null": 0.01,
            "confidence": 0.99,
            "span": [50, 55],
            "text": "$1080",
            "currency": "USD",
        },
    },
    "truncated": False,
    "state_text": _STATE,
    "usage": {"input_tokens": _INPUT_TOKENS, "output_tokens": _OUTPUT_TOKENS, "passes": 1},
}


@pytest.fixture(autouse=True)
def _levanto_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    monkeypatch.setenv("LEVANTO_API_KEY", "environment-key")
    monkeypatch.delenv("LEVANTO_BASE_URL", raising=False)


@pytest.mark.parametrize(
    ("api_base", "environment_api_base", "url"),
    (
        (None, None, _URL),
        (None, "https://api.levanto.ai/v1", _URL),
        ("https://gateway.example/v1/", "https://api.levanto.ai/v1", "https://gateway.example/api/alpha/extractions"),
    ),
    ids=("default_base", "llm_base_url_from_environment", "explicit_base_over_environment"),
)
def test_extraction_posts_to_the_alpha_extractions_route(
    api_base: str | None,
    environment_api_base: str | None,
    url: str,
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
) -> None:
    if environment_api_base is not None:
        monkeypatch.setenv("LEVANTO_BASE_URL", environment_api_base)
    route: Final = respx_mock.post(url).respond(json=_RESULT)

    litellm.extraction(model="levanto/levanto-sage-2", state=_STATE, fields=_FIELDS, api_base=api_base)

    assert route.call_count == 1
    assert route.calls[0].request.headers["authorization"] == "Bearer environment-key"


@pytest.mark.asyncio
async def test_options_move_to_the_top_level_and_quantiles_are_dropped(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(_URL).respond(json=_RESULT)

    response: Final = await litellm.aextraction(
        model="levanto/levanto-sage-2",
        state=_STATE,
        fields=_FIELDS,
        reference_date="2026-09-01",
        options={"return_state_text": True, "include_quantiles": True},
    )

    assert json.loads(route.calls[0].request.content) == {
        "model": "levanto-sage-2",
        "state": _STATE,
        "fields": _FIELDS,
        "reference_date": "2026-09-01",
        "return_state_text": True,
    }
    assert response.model == "levanto/levanto-sage-2"
    assert response.state_text == _STATE
    assert response.answers["total"].value == 1080
    assert response.answers["total"].model_extra == {"text": "$1080", "currency": "USD"}
    assert response.answers["invoice_number"].span == (8, 16)


def test_candidates_option_is_sent_at_the_top_level(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(_URL).respond(json=_RESULT)

    litellm.extraction(model="levanto/levanto-sage-2", state=_STATE, fields=_FIELDS, options={"candidates": True})

    assert json.loads(route.calls[0].request.content) == {
        "model": "levanto-sage-2",
        "state": _STATE,
        "fields": _FIELDS,
        "candidates": True,
    }


@pytest.mark.parametrize(
    "options",
    (
        {"state": "blocked content"},
        {"fields": {"secret": {"type": "text", "instructions": "blocked instructions"}}},
        {"model": "another-model"},
        {"reference_date": "1999-01-01"},
        {"return_state_text": True, "unknown_option": 1},
    ),
    ids=("state", "fields", "model", "reference_date", "unknown_option"),
)
def test_options_that_are_not_levanto_options_are_refused_before_http(
    options: Mapping[str, object], respx_mock: respx.MockRouter
) -> None:
    with pytest.raises(litellm.BadRequestError, match="Levanto extraction does not support options"):
        litellm.extraction(model="levanto/levanto-sage-2", state="safe", fields=_FIELDS, options=options)

    assert len(respx_mock.calls) == 0


def test_cost_bills_input_and_output_tokens_at_the_sage_row(respx_mock: respx.MockRouter) -> None:
    respx_mock.post(_URL).respond(json=_RESULT)

    response: Final = litellm.extraction(model="levanto/sage-latest", state=_STATE, fields=_FIELDS)

    row: Final = litellm.model_cost["levanto/levanto-sage-2"]
    expected_cost: Final = _INPUT_TOKENS * row["input_cost_per_token"] + _OUTPUT_TOKENS * row["output_cost_per_token"]
    assert row["output_cost_per_token"] > 0
    assert response.hidden_params["response_cost"] == pytest.approx(expected_cost)


@pytest.mark.parametrize(
    "image",
    ("data:image/png;base64,AA==", {"content_type": "image/png", "base64": "AA=="}),
    ids=("data_url", "base64"),
)
def test_images_are_refused_before_http(image: str | Mapping[str, str], respx_mock: respx.MockRouter) -> None:
    with pytest.raises(litellm.BadRequestError, match="Levanto extraction reads text only"):
        litellm.extraction(model="levanto/levanto-sage-2", state=_STATE, fields=_FIELDS, images=[image])

    assert len(respx_mock.calls) == 0


def test_upstream_errors_keep_their_status_and_message(respx_mock: respx.MockRouter) -> None:
    respx_mock.post(_URL).respond(
        400, json={"error": {"code": 400, "message": "estimate and forecast fields are not supported"}}
    )

    with pytest.raises(litellm.BadRequestError, match="estimate and forecast fields are not supported"):
        litellm.extraction(
            model="levanto/levanto-sage-2",
            state=_STATE,
            fields={"days_to_pay": {"type": "estimate", "min": 0, "max": 90}},
        )
