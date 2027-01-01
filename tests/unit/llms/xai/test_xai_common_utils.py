import re
from typing import Final

import httpx
import pytest
import respx
from pydantic import ValidationError

import litellm
from litellm.llms.xai.common_utils import XAIModelInfo, xai_takes_reasoning_effort_none

MODELS_URL = "https://api.x.ai/v1/models"
MANY_MODELS = [{"id": f"grok-{index}"} for index in range(500)]


@pytest.fixture(autouse=True)
def _default_xai_api_base(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("XAI_API_BASE", raising=False)


def _get_models(payload: object) -> list[str]:
    with respx.mock:
        respx.get(MODELS_URL).mock(return_value=httpx.Response(200, json=payload))
        return XAIModelInfo().get_models(api_key="xai-test-key")


def test_get_models_prefixes_every_listed_model_id_in_provider_order():
    names = _get_models(
        {
            "object": "list",
            "data": [
                {"id": "grok-4", "object": "model", "created": 1752019200, "owned_by": "xai"},
                {"id": "grok-3-mini", "object": "model", "created": 1743724800, "owned_by": "xai"},
                {"id": ""},
            ],
        }
    )

    assert names == ["xai/grok-4", "xai/grok-3-mini", "xai/"]
    assert [type(name) for name in names] == [str, str, str]


@pytest.mark.parametrize("data", [[], "", {}])
def test_get_models_returns_no_names_for_an_empty_data_container(data: object):
    assert _get_models({"data": data}) == []


def test_get_models_sends_the_api_key_as_bearer_token():
    with respx.mock:
        route = respx.get(MODELS_URL).mock(return_value=httpx.Response(200, json={"data": [{"id": "grok-4"}]}))
        XAIModelInfo().get_models(api_key="xai-test-key")

    assert route.calls[0].request.headers["authorization"] == "Bearer xai-test-key"


@pytest.mark.parametrize("api_base", ["https://api.x.ai", "https://api.x.ai/v1", "https://api.x.ai/v1/"])
def test_get_models_lists_from_the_bare_host_or_the_versioned_base_chat_calls(api_base: str):
    with respx.mock:
        route: Final = respx.get(MODELS_URL).mock(return_value=httpx.Response(200, json={"data": [{"id": "grok-4"}]}))
        names: Final = XAIModelInfo().get_models(api_key="xai-test-key", api_base=api_base)

    assert names == ["xai/grok-4"]
    assert route.call_count == 1


@pytest.mark.parametrize(
    ("payload", "missing_key"),
    [
        ({"object": "list"}, "data"),
        ({"data": [{"object": "model"}]}, "id"),
        ({"data": [*MANY_MODELS[:403], {"object": "model"}, *MANY_MODELS[404:]]}, "id"),
    ],
)
def test_get_models_raises_key_error_naming_the_field_the_provider_left_out(payload: object, missing_key: str):
    with pytest.raises(KeyError) as exc_info:
        _get_models(payload)

    assert exc_info.value.args == (missing_key,)


@pytest.mark.parametrize(
    ("payload", "error_type"),
    [
        ([{"id": "grok-4"}], "dict_type"),
        ("data", "dict_type"),
        ({"data": None}, "iterable_type"),
        ({"data": 5}, "iterable_type"),
        ({"data": "grok-4"}, "dict_type"),
        ({"data": {"grok-4": {"id": "grok-4"}}}, "dict_type"),
        ({"data": ["grok-4"]}, "dict_type"),
        ({"data": [None]}, "dict_type"),
        ({"data": [{"id": None}]}, "string_type"),
        ({"data": [{"id": 12}]}, "string_type"),
        ({"data": [{"id": ["grok-4"]}]}, "string_type"),
        ({"data": [*MANY_MODELS[:403], "grok-403", *MANY_MODELS[404:]]}, "dict_type"),
        ({"data": [*MANY_MODELS[:429], {"id": 429}, *MANY_MODELS[430:]]}, "string_type"),
    ],
)
def test_get_models_rejects_a_malformed_listing_without_echoing_position_or_input(payload: object, error_type: str):
    with pytest.raises(ValidationError) as exc_info:
        _get_models(payload)

    assert [(error["type"], error["loc"]) for error in exc_info.value.errors()] == [(error_type, ())]
    assert "403" not in str(exc_info.value)
    assert "429" not in str(exc_info.value)
    assert "grok" not in str(exc_info.value)


def test_get_models_reports_the_upstream_status_and_body_on_an_http_error():
    with respx.mock:
        respx.get(MODELS_URL).mock(return_value=httpx.Response(401, text="bad key"))
        with pytest.raises(
            Exception, match=re.escape("Failed to fetch models from XAI. Status code: 401, Response: bad key")
        ):
            XAIModelInfo().get_models(api_key="xai-test-key")


@pytest.mark.parametrize(
    ("api_key", "payload", "expected"),
    [
        ("xai-listing-key", {"data": [{"id": "grok-4"}, {"id": "grok-3"}]}, ["xai/grok-4", "xai/grok-3"]),
        ("xai-bad-id-key", {"data": [{"id": "grok-4"}, {"id": 7}]}, []),
        ("xai-null-data-key", {"data": None}, []),
        ("xai-missing-data-key", {"object": "list"}, []),
        ("xai-list-body-key", [{"id": "grok-4"}], []),
    ],
)
def test_get_valid_models_lists_xai_models_and_falls_back_to_empty_on_a_malformed_listing(
    api_key: str, payload: object, expected: list[str]
):
    with respx.mock:
        respx.get(MODELS_URL).mock(return_value=httpx.Response(200, json=payload))
        models = litellm.get_valid_models(check_provider_endpoint=True, custom_llm_provider="xai", api_key=api_key)

    assert models == expected


# api.x.ai answered 400 to reasoning_effort none on grok-4.5, 4.6, 4.7 and grok-build-latest, and 200 on grok-4.3,
# grok-4-latest, and grok-4.20-multi-agent, checked 2026-12-26 and 2026-12-30
@pytest.mark.parametrize(
    "model, takes_none",
    [
        ("grok-4.3", True),
        ("xai/grok-4.3-latest", True),
        ("grok-4-latest", True),
        ("grok-3-mini", True),
        ("grok-4.5", False),
        ("xai/grok-4.7", False),
        ("grok-4.20-multi-agent", True),
        ("grok-5", False),
        ("grok-latest", False),
        ("grok-build-latest", False),
        ("grok-" + "9" * 5000, False),
    ],
    ids=lambda value: value[:24] if isinstance(value, str) else None,
)
def test_grok_4_5_and_later_and_unversioned_names_refuse_reasoning_effort_none(model: str, takes_none: bool) -> None:
    assert xai_takes_reasoning_effort_none(model) is takes_none


@pytest.mark.parametrize(
    "model, deployment_model_info, takes_none",
    [
        ("grok-4.7", {"supports_none_reasoning_effort": True}, True),
        ("grok-4.7", {"reasoning_effort_levels": ["none", "low"]}, True),
        ("grok-4.3", {"supports_none_reasoning_effort": False}, False),
        ("grok-4.3", {"reasoning_effort_levels": ["low", "high"]}, False),
        ("my-grok", {"base_model": "xai/grok-4.3"}, True),
        ("grok-4-latest", {"base_model": "xai/grok-4.7"}, False),
        ("grok-4.3", {"base_model": "XAI/grok-4.3"}, True),
        ("grok-4.3", {"base_model": "azure_ai/grok-4.3"}, True),
        ("grok-4.7", {"base_model": "azure_ai/grok-4.3"}, True),
        ("grok-4.7", {"base_model": "xai/Grok-4.3"}, True),
        ("grok-4.3", {"base_model": "xai/grok-latest"}, True),
    ],
)
def test_a_deployments_own_declaration_beats_the_version(
    model: str, deployment_model_info: dict[str, object], takes_none: bool
) -> None:
    assert xai_takes_reasoning_effort_none(model, deployment_model_info) is takes_none
