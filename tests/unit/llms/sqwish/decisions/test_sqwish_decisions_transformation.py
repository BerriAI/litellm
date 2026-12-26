import json
from collections.abc import Mapping
from types import MappingProxyType
from typing import Final

import pytest
import respx

import litellm
from litellm.llms.sqwish.decisions.transformation import SqwishDecisionsConfig
from litellm.types.decisions import DecisionsResponse

_SQWISH_URL: Final = "https://api.sqwish.ai/v1/systemone"
_STATE: Final = "A customer was charged twice for one order and asks for the duplicate back."
_QUESTIONS: Final[Mapping[str, object]] = MappingProxyType(
    {
        "team": {
            "type": "choice",
            "instructions": "Which team should answer?",
            "criteria": {"billing": "Payments and refunds", "technical": "Bugs and outages"},
        },
        "urgency": {
            "type": "score",
            "instructions": "How urgent is the ticket?",
            "criteria": ["Not urgent", "Urgent", "Critical"],
        },
        "refund": {
            "type": "noul",
            "instructions": "Is a refund requested?",
            "criteria": {"true": "The customer wants money back", "false": "The customer does not"},
        },
    }
)
_RESPONSE: Final[Mapping[str, object]] = MappingProxyType(
    {
        "model": "kettei-fat",
        "answers": {
            "team": {
                "type": "choice",
                "choice": "billing",
                "confidence": 0.9,
                "probabilities": {"billing": 0.95, "technical": 0.05},
            },
            "urgency": {
                "type": "score",
                "score": 0.8,
                "confidence": 0.6,
                "legend": {"0": "Not urgent", "1": "Urgent", "2": "Critical"},
                "probabilities": {"0": 0.3, "1": 0.6, "2": 0.1},
            },
            "refund": {"type": "noul", "noul": 0.99},
        },
        "usage": {"input_tokens": 412, "output_tokens": 0},
    }
)
_PNG_NODE: Final[Mapping[str, str]] = MappingProxyType({"type": "image", "data": "iVBO", "mime": "image/png"})
_WEBP_NODE: Final[Mapping[str, str]] = MappingProxyType({"type": "image", "data": "UklGRg==", "mime": "image/webp"})
_PNG_URL: Final = "data:image/png;base64,iVBO"
_ASSET: Final[Mapping[str, str]] = MappingProxyType({"type": "image", "format": "png", "data_base64": "iVBO"})


@pytest.fixture(autouse=True)
def _connection(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    for name in ("SQWISH_API_BASE", "SQWISH_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("SQWISH_API_KEY", "environment-key")
    litellm.in_memory_llm_clients_cache.flush_cache()


def _sent(route: respx.Route) -> Mapping[str, object]:
    return json.loads(route.calls.last.request.content)


@pytest.mark.parametrize(
    ("environment", "api_base"),
    (
        ({}, "https://api.sqwish.ai"),
        ({"SQWISH_BASE_URL": "https://sdk.example"}, "https://sdk.example"),
        (
            {"SQWISH_API_BASE": "https://litellm.example", "SQWISH_BASE_URL": "https://sdk.example"},
            "https://litellm.example",
        ),
    ),
    ids=("default", "sdk_variable", "litellm_variable_wins"),
)
def test_connection_comes_from_the_environment_before_the_hosted_api(
    environment: Mapping[str, str], api_base: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name, value in environment.items():
        monkeypatch.setenv(name, value)

    assert SqwishDecisionsConfig().resolve_connection(None, None) == (api_base, "environment-key")


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", (True, False), ids=("asystemone", "systemone"))
async def test_systemone_sends_the_request_unchanged_and_returns_every_answer(
    use_async: bool, respx_mock: respx.MockRouter
) -> None:
    route: Final = respx_mock.post(_SQWISH_URL).respond(json=dict(_RESPONSE))
    kwargs: Final[Mapping[str, object]] = MappingProxyType(
        {"model": "sqwish/kettei-fat", "state": {"ticket": _STATE}, "questions": _QUESTIONS}
    )

    response: Final = await litellm.asystemone(**kwargs) if use_async else litellm.systemone(**kwargs)

    assert route.calls.last.request.headers["Authorization"] == "Bearer environment-key"
    assert _sent(route) == {"model": "kettei-fat", "state": {"ticket": _STATE}, "questions": _QUESTIONS}
    assert isinstance(response, DecisionsResponse)
    answers: Final = {name: answer.model_dump(mode="json") for name, answer in response.answers.items()}
    assert answers == _RESPONSE["answers"]


@pytest.mark.asyncio
@pytest.mark.parametrize("model", ("sqwish/kettei-fat", "sqwish/kettei-chub", "sqwish/kettei-core"))
async def test_spend_is_the_input_tokens_at_the_mapped_price(model: str, respx_mock: respx.MockRouter) -> None:
    respx_mock.post(_SQWISH_URL).respond(json={**_RESPONSE, "model": model.removeprefix("sqwish/")})

    response: Final = await litellm.asystemone(model=model, state=_STATE, questions=_QUESTIONS)

    cost: Final = response._hidden_params["response_cost"]
    assert cost > 0
    assert cost == pytest.approx(412 * float(litellm.model_cost[model]["input_cost_per_token"]))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("state", "sent_state"),
    (
        (_STATE, [{"type": "text", "text": _STATE}, dict(_PNG_NODE), dict(_WEBP_NODE)]),
        ({"ticket": _STATE}, {"ticket": _STATE, "images": [dict(_PNG_NODE), dict(_WEBP_NODE)]}),
        (
            {"images": "two photos", "images_1": "same"},
            {"images": "two photos", "images_1": "same", "images_2": [dict(_PNG_NODE), dict(_WEBP_NODE)]},
        ),
        (["ticket", _STATE], ["ticket", _STATE, dict(_PNG_NODE), dict(_WEBP_NODE)]),
    ),
    ids=("text", "object", "object_that_already_uses_the_key", "array"),
)
async def test_systemone_images_move_into_the_state_in_order(
    state: object, sent_state: object, respx_mock: respx.MockRouter
) -> None:
    route: Final = respx_mock.post(_SQWISH_URL).respond(json=dict(_RESPONSE))

    await litellm.asystemone(
        model="sqwish/kettei-fat",
        state=state,
        questions=_QUESTIONS,
        images=(_PNG_URL, {"content_type": "image/webp", "base64": "UklGRg"}),
    )

    assert _sent(route)["state"] == sent_state
    assert "images" not in _sent(route)


@pytest.mark.asyncio
async def test_url_safe_base64_reaches_sqwish_in_the_standard_alphabet(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(_SQWISH_URL).respond(json=dict(_RESPONSE))

    await litellm.asystemone(
        model="sqwish/kettei-chub",
        state=[],
        questions=_QUESTIONS,
        images=("data:image/jpeg;base64,_9j-AA",),
    )

    assert _sent(route)["state"] == [{"type": "image", "data": "/9j+AA==", "mime": "image/jpeg"}]


@pytest.mark.asyncio
async def test_decisions_message_images_stay_between_the_texts_around_them(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(_SQWISH_URL).respond(json=dict(_RESPONSE))

    await litellm.adecisions(
        model="sqwish/kettei-fat",
        input=[
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "Before:"},
                    {"type": "input_image", "image_url": _PNG_URL},
                    {"type": "input_text", "text": "After:"},
                ],
            },
            {"role": "user", "content": "Refund it."},
        ],
        questions=[{"type": "predicate", "name": "refund", "instructions": "Is a refund requested?"}],
    )

    assert _sent(route)["state"] == [
        {"type": "text", "text": "Before:"},
        dict(_PNG_NODE),
        {"type": "text", "text": "After:"},
        {"type": "text", "text": "Refund it."},
    ]


@pytest.mark.asyncio
async def test_assets_pass_through_and_can_sit_next_to_images_in_an_object_state(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(_SQWISH_URL).respond(json=dict(_RESPONSE))

    await litellm.asystemone(
        model="sqwish/kettei-fat",
        state={"photo": "photo_1"},
        questions=_QUESTIONS,
        assets={"photo_1": dict(_ASSET)},
        images=(_PNG_URL,),
    )

    assert _sent(route)["assets"] == {"photo_1": _ASSET}
    assert _sent(route)["state"] == {"photo": "photo_1", "images": [_PNG_NODE]}


@pytest.mark.asyncio
async def test_images_next_to_assets_in_a_text_state_are_refused_before_the_call(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(_SQWISH_URL).respond(json=dict(_RESPONSE))

    with pytest.raises(litellm.BadRequestError, match="Send every image in `assets`"):
        await litellm.asystemone(
            model="sqwish/kettei-fat",
            state="The parcel: photo_1",
            questions=_QUESTIONS,
            assets={"photo_1": dict(_ASSET)},
            images=(_PNG_URL,),
        )

    assert not route.called


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "media",
    ({"images": (_PNG_URL,)}, {"assets": {"photo_1": dict(_ASSET)}}),
    ids=("images", "assets"),
)
async def test_the_text_only_model_refuses_pictures_before_the_call(
    media: Mapping[str, object], respx_mock: respx.MockRouter
) -> None:
    route: Final = respx_mock.post(_SQWISH_URL).respond(json=dict(_RESPONSE))

    with pytest.raises(litellm.BadRequestError):
        await litellm.asystemone(
            model="sqwish/kettei-core", state="The parcel: photo_1", questions=_QUESTIONS, **media
        )

    assert not route.called


@pytest.mark.asyncio
@pytest.mark.parametrize(("image_count", "accepted"), ((8, True), (9, False)))
async def test_a_request_takes_at_most_eight_images(
    image_count: int, accepted: bool, respx_mock: respx.MockRouter
) -> None:
    route: Final = respx_mock.post(_SQWISH_URL).respond(json=dict(_RESPONSE))
    call: Final = litellm.asystemone(
        model="sqwish/kettei-fat", state=_STATE, questions=_QUESTIONS, images=(_PNG_URL,) * image_count
    )

    if accepted:
        await call
    else:
        with pytest.raises(litellm.BadRequestError, match="at most 8 images"):
            await call

    assert route.called is accepted


@pytest.mark.asyncio
async def test_an_error_from_sqwish_keeps_its_status_and_message(respx_mock: respx.MockRouter) -> None:
    respx_mock.post(_SQWISH_URL).respond(
        status_code=404, json={"error": {"code": "not_found", "message": "There is no model kettei-nope"}}
    )

    with pytest.raises(litellm.NotFoundError, match="There is no model kettei-nope"):
        await litellm.asystemone(model="sqwish/kettei-nope", state=_STATE, questions=_QUESTIONS)
