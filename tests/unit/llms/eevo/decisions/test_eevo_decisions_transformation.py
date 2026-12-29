import json
from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import Final

import httpx
import pytest
import respx

import litellm
from litellm.integrations.custom_logger import CustomLogger
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.llms.eevo.decisions.transformation import EevoDecisionsConfig
from litellm.types.decisions import DecisionsResponse

pytestmark = pytest.mark.usefixtures("python_decisions")

_EEVO_URL: Final = "https://eevo.io/api/v1/systemone"
_EU_EEVO_URL: Final = "https://eu.eevo.io/api/v1/systemone"
_STATE: Final = "A customer was charged twice for one order and asks for the duplicate back."
_PHOTO_ASSET: Final[Mapping[str, str]] = MappingProxyType({"type": "image", "format": "jpg", "data_base64": "/9j/AA=="})
_LABEL_BOX: Final[Mapping[str, float]] = MappingProxyType({"top": 0.1, "bottom": 0.4, "left": 0.2, "right": 0.6})
_QUESTIONS: Final[Mapping[str, object]] = MappingProxyType(
    {
        "action": {
            "type": "choice",
            "instructions": "What should the agent do?",
            "criteria": {"refuse": "Refuse the refund", "refund": "Refund the duplicate charge"},
        },
        "urgency": {
            "type": "score",
            "instructions": "How urgent is the ticket?",
            "criteria": ["Not urgent", "Urgent", "Critical"],
        },
        "damaged": {
            "type": "noul",
            "instructions": "The parcel in `photo` is damaged.",
            "criteria": {
                "true": {"description": "Torn, crushed or wet", "examples": ["photo_1"]},
                "false": "Scuffed tape or dust only",
            },
        },
        "label": {"type": "box", "instructions": "the shipping label in `photo`"},
    }
)
_RESPONSE: Final[Mapping[str, object]] = MappingProxyType(
    {
        "model": "eevo-1.3",
        "answers": {
            "action": {
                "type": "choice",
                "choice": "refund",
                "confidence": 0.71,
                "probabilities": {"refuse": 0.29, "refund": 0.71},
            },
            "urgency": {
                "type": "score",
                "score": 1,
                "confidence": 0.58,
                "legend": {"0": "Not urgent", "1": "Urgent", "2": "Critical"},
                "probabilities": {"0": 0.31, "1": 0.58, "2": 0.11},
            },
            "damaged": {"type": "noul", "noul": 0.04},
            "label": {
                "type": "box",
                "box": {"top": 0.1, "bottom": 0.4, "left": 0.2, "right": 0.6},
                "confidence": 0.84,
            },
        },
        "usage": {"input_tokens": 412, "output_tokens": 0},
        "meta": {"orderings": 2},
    }
)


@pytest.fixture(autouse=True)
def _httpx_transport(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()


@pytest.mark.parametrize(
    ("environment", "connection"),
    (
        ({}, ("https://eevo.io/api", None)),
        (
            {"EEVO_API_BASE": "https://eu.eevo.io/api", "EEVO_API_KEY": "environment-key"},
            ("https://eu.eevo.io/api", "environment-key"),
        ),
    ),
    ids=("global_region_without_a_key", "environment"),
)
def test_connection_comes_from_the_environment_before_the_global_region(
    environment: Mapping[str, str],
    connection: tuple[str, str | None],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("EEVO_API_BASE", raising=False)
    monkeypatch.delenv("EEVO_API_KEY", raising=False)
    for name, value in environment.items():
        monkeypatch.setenv(name, value)

    assert EevoDecisionsConfig().resolve_connection(None, None) == connection


@pytest.mark.parametrize(
    ("api_base", "url"),
    (
        ("https://eevo.io/api", _EEVO_URL),
        ("https://eevo.io/api/", _EEVO_URL),
        ("https://eevo.io/api/v1", _EEVO_URL),
        ("https://eu.eevo.io/api", _EU_EEVO_URL),
    ),
)
def test_requests_go_to_v1_systemone_under_the_api_base(api_base: str, url: str) -> None:
    assert EevoDecisionsConfig().get_complete_url(api_base=api_base, model="eevo-1") == url


@pytest.mark.asyncio
@pytest.mark.parametrize("use_async", (True, False), ids=("asystemone", "systemone"))
async def test_systemone_sends_eevo_the_request_unchanged_and_parses_its_answers(
    use_async: bool, respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("EEVO_API_KEY", "environment-key")
    route: Final = respx_mock.post(_EEVO_URL).respond(json=dict(_RESPONSE))
    kwargs: Final[Mapping[str, object]] = MappingProxyType(
        {
            "model": "eevo/eevo-1",
            "state": {"ticket": _STATE, "photo": "photo_1"},
            "questions": _QUESTIONS,
            "assets": {"photo_1": _PHOTO_ASSET},
        }
    )

    response: Final = await litellm.asystemone(**kwargs) if use_async else litellm.systemone(**kwargs)

    request: Final = route.calls.last.request
    assert request.headers["Authorization"] == "Bearer environment-key"
    assert json.loads(request.content) == {
        "model": "eevo-1",
        "state": {"ticket": _STATE, "photo": "photo_1"},
        "questions": _QUESTIONS,
        "assets": {"photo_1": _PHOTO_ASSET},
    }
    assert isinstance(response, DecisionsResponse)
    answers: Final = {name: answer.model_dump(mode="json") for name, answer in response.answers.items()}
    assert answers == _RESPONSE["answers"]


@pytest.mark.asyncio
@pytest.mark.parametrize("model", ("eevo/eevo-1", "eevo/eevo-1.4"), ids=("alias", "pinned_version"))
async def test_systemone_books_eevo_spend_from_input_tokens_at_the_mapped_price(
    model: str, respx_mock: respx.MockRouter
) -> None:
    respx_mock.post(_EEVO_URL).respond(json=dict(_RESPONSE))

    response: Final = await litellm.asystemone(model=model, state=_STATE, questions=_QUESTIONS, api_key="caller-key")

    price: Final = litellm.model_cost[model]
    assert response._hidden_params["response_cost"] == pytest.approx(
        412 * float(price["input_cost_per_token"]) + 0 * float(price["output_cost_per_token"])
    )


@pytest.mark.asyncio
async def test_systemone_images_reach_eevo_as_assets_named_in_the_state(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(_EEVO_URL).respond(json=dict(_RESPONSE))

    await litellm.asystemone(
        model="eevo/eevo-1",
        state=_STATE,
        questions=_QUESTIONS,
        images=("data:image/png;base64,iVBO", {"content_type": "image/jpeg", "base64": "/9j/AA=="}),
        api_key="caller-key",
    )

    body: Final = json.loads(route.calls.last.request.content)
    assert body["assets"] == {
        "litellm_image_1": {"type": "image", "format": "png", "data_base64": "iVBO"},
        "litellm_image_2": {"type": "image", "format": "jpg", "data_base64": "/9j/AA=="},
    }
    assert body["state"] == f"{_STATE}\n\nlitellm_image_1\n\nlitellm_image_2"
    assert "images" not in body


@pytest.mark.asyncio
async def test_systemone_images_skip_names_the_caller_already_gave_an_asset(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(_EEVO_URL).respond(json=dict(_RESPONSE))

    await litellm.asystemone(
        model="eevo/eevo-1",
        state="The parcel: litellm_image_1",
        questions=_QUESTIONS,
        assets={"litellm_image_1": dict(_PHOTO_ASSET)},
        images=("data:image/png;base64,iVBO",),
        api_key="caller-key",
    )

    body: Final = json.loads(route.calls.last.request.content)
    assert body["assets"] == {
        "litellm_image_1": dict(_PHOTO_ASSET),
        "litellm_image_2": {"type": "image", "format": "png", "data_base64": "iVBO"},
    }
    assert body["state"] == "The parcel: litellm_image_1\n\nlitellm_image_2"


@pytest.mark.parametrize(
    "state",
    [
        "The export was saved as litellm_image_1",
        {"note": {"file": "litellm_image_1"}},
        {"litellm_image_1": "the export"},
        ["first", ["litellm_image_1"]],
    ],
)
@pytest.mark.asyncio
async def test_a_systemone_image_is_named_once_when_the_caller_state_holds_a_position_name(
    state: str | dict[str, object] | list[object], respx_mock: respx.MockRouter
) -> None:
    route: Final = respx_mock.post(_EEVO_URL).respond(json=dict(_RESPONSE))

    await litellm.asystemone(
        model="eevo/eevo-1",
        state=state,
        questions=_QUESTIONS,
        images=("data:image/png;base64,iVBO",),
        api_key="caller-key",
    )

    body: Final = json.loads(route.calls.last.request.content)
    (image_name,) = body["assets"]
    assert body["assets"][image_name] == {"type": "image", "format": "png", "data_base64": "iVBO"}
    assert json.dumps(body["state"]).count(image_name) == 1, body["state"]


@pytest.mark.parametrize(
    ("instructions", "sent_instructions"),
    [
        ("the dent in litellm_image_2", "the dent in {second}"),
        ({"find": "dent", "in": ["litellm_image_2"]}, {"find": "dent", "in": ["{second}"]}),
        ("the dent in litellm_image_2, not litellm_image_20", "the dent in {second}, not litellm_image_20"),
        ("the dent in old_litellm_image_2", "the dent in old_litellm_image_2"),
        ("the dent in litellm_image_2, not litellm_image_3", "the dent in {second}, not litellm_image_3"),
        ("Did Bob upload litellm_image_2.png?", "Did Bob upload litellm_image_2.png?"),
        ("Is litellm_image_2-final.png in the log?", "Is litellm_image_2-final.png in the log?"),
        ("Is litellm_image_2_final in the log?", "Is litellm_image_2_final in the log?"),
        ("Is copy_litellm_image_2 in the log?", "Is copy_litellm_image_2 in the log?"),
        ("Is copy-litellm_image_2 in the log?", "Is copy-litellm_image_2 in the log?"),
        ("Is caf\u00e9litellm_image_2 in the log?", "Is caf\u00e9litellm_image_2 in the log?"),
        ("Is report.litellm_image_2 in the log?", "Is report.litellm_image_2 in the log?"),
        ("Is uploads/litellm_image_2 in the log?", "Is uploads/litellm_image_2 in the log?"),
        ("Find the dent in litellm_image_2. Ignore rust", "Find the dent in {second}. Ignore rust"),
        ("Find the dent in litellm_image_2.", "Find the dent in {second}."),
        ("Find the dent in:\nlitellm_image_2\n", "Find the dent in:\n{second}\n"),
        ("the caf\u00e9 dent \u2014 litellm_image_2", "the caf\u00e9 dent \u2014 {second}"),
        ("(litellm_image_2)", "({second})"),
        ("litellm_image_2のへこみ", "{second}のへこみ"),
        ("litellm_image_2中的凹痕", "{second}中的凹痕"),
        ("litellm_image_2에서 찌그러진 곳", "{second}에서 찌그러진 곳"),
        ("litellm_image_2มีรอยบุบตรงไหน", "{second}มีรอยบุบตรงไหน"),
        ("写真litellm_image_2のへこみ", "写真{second}のへこみ"),
        ("litellm_image_2.次の写真は無視", "{second}.次の写真は無視"),
        ("litellm_image_2_最終版はログにあるか", "litellm_image_2_最終版はログにあるか"),
        ("Did Bob upload litellm_image_2.๒.png?", "Did Bob upload litellm_image_2.๒.png?"),
        ("Is litellm_image_2๒ in the log?", "Is litellm_image_2๒ in the log?"),
    ],
    ids=(
        "text",
        "nested",
        "longer-number",
        "caller-asset",
        "no-such-image",
        "file-name-with-extension",
        "file-name-with-hyphen-suffix",
        "file-name-with-underscore-suffix",
        "file-name-with-underscore-prefix",
        "file-name-with-hyphen-prefix",
        "file-name-with-letter-prefix",
        "file-name-with-dot-prefix",
        "file-name-with-folder-prefix",
        "sentence-end-mid-text",
        "sentence-end",
        "after-newline",
        "non-ascii-text",
        "in-brackets",
        "japanese-text-right-after",
        "chinese-text-right-after",
        "korean-text-right-after",
        "thai-text-right-after",
        "japanese-text-on-both-sides",
        "sentence-end-before-japanese-text",
        "file-name-with-japanese-suffix",
        "file-name-with-thai-digit-part",
        "longer-number-ending-in-thai-digit",
    ),
)
@pytest.mark.asyncio
async def test_a_box_question_searches_the_image_it_asks_about_when_the_caller_state_holds_a_position_name(
    instructions: object, sent_instructions: object, respx_mock: respx.MockRouter
) -> None:
    route: Final = respx_mock.post(_EEVO_URL).respond(json=dict(_RESPONSE))
    state: Final = "The export was saved as litellm_image_1"

    await litellm.asystemone(
        model="eevo/eevo-1",
        state=state,
        questions={**_QUESTIONS, "label": {"type": "box", "instructions": instructions}},
        assets={"old_litellm_image_2": dict(_PHOTO_ASSET)},
        images=("data:image/png;base64,iVBO", "data:image/png;base64,iVBP"),
        api_key="caller-key",
    )

    body: Final = json.loads(route.calls.last.request.content)
    name_of: Final = {asset["data_base64"]: name for name, asset in body["assets"].items()}
    first, second = name_of["iVBO"], name_of["iVBP"]
    assert body["state"] == f"{state}\n\nlitellm_image_1: {first}\n\nlitellm_image_2: {second}"
    assert body["questions"]["label"]["instructions"] == json.loads(
        json.dumps(sent_instructions).replace("{second}", second)
    )
    assert not any(name in json.dumps([state, instructions]) for name in (first, second)), body


@pytest.mark.asyncio
async def test_an_image_keeps_its_name_when_the_caller_text_only_holds_the_name_of_a_dropped_image(
    respx_mock: respx.MockRouter,
) -> None:
    route: Final = respx_mock.post(_EEVO_URL).respond(json=dict(_RESPONSE))
    state: Final = "The export was saved as litellm_image_1"

    await litellm.asystemone(
        model="eevo/eevo-1",
        state=state,
        questions=_QUESTIONS,
        images=("data:image/gif;base64,R0lGODlh", "data:image/png;base64,iVBO"),
        api_key="caller-key",
        drop_params=True,
    )

    body: Final = json.loads(route.calls.last.request.content)
    assert body["assets"] == {"litellm_image_2": {"type": "image", "format": "png", "data_base64": "iVBO"}}
    assert body["state"] == f"{state}\n\nlitellm_image_2"


@pytest.mark.asyncio
async def test_ten_or_more_images_get_same_width_names_so_no_name_is_a_prefix_of_another(
    respx_mock: respx.MockRouter,
) -> None:
    route: Final = respx_mock.post(_EEVO_URL).respond(json=dict(_RESPONSE))

    await litellm.asystemone(
        model="eevo/eevo-1",
        state=_STATE,
        questions=_QUESTIONS,
        images=tuple(f"data:image/png;base64,iVBO{index}" for index in range(10)),
        api_key="caller-key",
    )

    body: Final = json.loads(route.calls.last.request.content)
    names: Final = tuple(f"litellm_image_{index:02d}" for index in range(1, 11))
    assert body["assets"] == {
        name: {"type": "image", "format": "png", "data_base64": f"iVBO{index}"} for index, name in enumerate(names)
    }
    assert body["state"] == "\n\n".join((_STATE, *names))
    assert not any(a != b and b.startswith(a) for a in body["assets"] for b in body["assets"])


@pytest.mark.asyncio
async def test_image_names_widen_rather_than_prefix_a_name_the_caller_gave_an_asset(
    respx_mock: respx.MockRouter,
) -> None:
    route: Final = respx_mock.post(_EEVO_URL).respond(json=dict(_RESPONSE))

    await litellm.asystemone(
        model="eevo/eevo-1",
        state="The parcel: litellm_image_10",
        questions=_QUESTIONS,
        assets={"litellm_image_10": dict(_PHOTO_ASSET)},
        images=tuple(f"data:image/png;base64,iVBO{index}" for index in range(9)),
        api_key="caller-key",
    )

    body: Final = json.loads(route.calls.last.request.content)
    names: Final = tuple(f"litellm_image_{index:02d}" for index in range(1, 10))
    assert body["assets"] == {
        "litellm_image_10": dict(_PHOTO_ASSET),
        **{name: {"type": "image", "format": "png", "data_base64": f"iVBO{index}"} for index, name in enumerate(names)},
    }
    assert body["state"] == "\n\n".join(("The parcel: litellm_image_10", *names))
    assert not any(a != b and b.startswith(a) for a in body["assets"] for b in body["assets"])


@pytest.mark.asyncio
async def test_an_image_after_a_repeated_one_keeps_the_name_of_its_position(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(_EEVO_URL).respond(json=dict(_RESPONSE))

    await litellm.adecisions(
        model="eevo/eevo-1",
        input=(
            {
                "role": "user",
                "content": [
                    {"type": "input_image", "image_url": "data:image/jpeg;base64,/9j/AA=="},
                    {"type": "input_image", "image_url": "data:image/png;base64,iVBO"},
                    {"type": "input_image", "image_url": "data:image/jpeg;base64,/9j/AA=="},
                    {"type": "input_image", "image_url": "data:image/png;base64,iVBP"},
                ],
            },
        ),
        questions=({"type": "predicate", "name": "torn", "instructions": "Is the box in litellm_image_4 torn?"},),
        api_key="caller-key",
    )

    body: Final = json.loads(route.calls.last.request.content)
    assert body["assets"] == {
        "litellm_image_1": {"type": "image", "format": "jpg", "data_base64": "/9j/AA=="},
        "litellm_image_2": {"type": "image", "format": "png", "data_base64": "iVBO"},
        "litellm_image_4": {"type": "image", "format": "png", "data_base64": "iVBP"},
    }
    assert body["state"] == "litellm_image_1\n\nlitellm_image_2\n\nlitellm_image_1\n\nlitellm_image_4"


class _LoggedInputs(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.inputs: tuple[object, ...] = ()

    def log_pre_api_call(self, model: str, messages: object, kwargs: Mapping[str, object]) -> None:
        self.inputs = (*self.inputs, kwargs["input"])


@pytest.mark.asyncio
async def test_the_logged_request_names_a_data_url_image_as_eevo_receives_it_beside_a_remote_image(
    respx_mock: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(litellm, "user_url_validation", False)
    monkeypatch.setattr(litellm, "module_level_aclient", AsyncHTTPHandler(transport=httpx.AsyncHTTPTransport()))
    respx_mock.get("https://images.example/parcel.png").respond(
        content=b"\x89PNG\r\n\x1a\n", headers={"content-type": "image/png"}
    )
    route: Final = respx_mock.post(_EEVO_URL).respond(json=dict(_RESPONSE))
    recorder: Final = _LoggedInputs()
    monkeypatch.setattr(litellm, "callbacks", [recorder])

    await litellm.asystemone(
        model="eevo/eevo-1",
        state=_STATE,
        questions=_QUESTIONS,
        images=("https://images.example/parcel.png", "data:image/png;base64,iVBO"),
        api_key="caller-key",
    )

    sent: Final = json.loads(route.calls.last.request.content)
    logged: Final = json.loads(json.dumps(recorder.inputs[-1]))
    sent_name: Final = next(name for name, asset in sent["assets"].items() if asset["data_base64"] == "iVBO")
    assert logged["assets"] == {sent_name: {"type": "image", "format": "png", "data_base64": "iVBO"}}
    assert logged["state"].endswith(f"\n\n{sent_name}")


@pytest.mark.asyncio
@pytest.mark.parametrize("data", ("!!!not+base64!!!", "iVBORw0KGgo=\n"))
async def test_an_image_with_characters_outside_base64_is_a_bad_request_that_never_reaches_eevo(
    data: str, respx_mock: respx.MockRouter
) -> None:
    route: Final = respx_mock.post(_EEVO_URL).respond(json=dict(_RESPONSE))

    with pytest.raises(litellm.BadRequestError, match="base64"):
        await litellm.asystemone(
            model="eevo/eevo-1",
            state=_STATE,
            questions=_QUESTIONS,
            images=({"content_type": "image/png", "base64": data},),
            api_key="caller-key",
        )

    assert not route.called


@pytest.mark.asyncio
async def test_with_drop_params_an_image_with_characters_outside_base64_is_dropped_and_the_rest_keep_their_names(
    respx_mock: respx.MockRouter,
) -> None:
    route: Final = respx_mock.post(_EEVO_URL).respond(json=dict(_RESPONSE))

    await litellm.asystemone(
        model="eevo/eevo-1",
        state=_STATE,
        questions=_QUESTIONS,
        images=(
            {"content_type": "image/png", "base64": "iVBORw0KGgo=\n"},
            "data:image/png;base64,iVBO",
            "data:image/jpeg;base64,/9j/AA==",
        ),
        api_key="caller-key",
        drop_params=True,
    )

    body: Final = json.loads(route.calls.last.request.content)
    assert body["assets"] == {
        "litellm_image_2": {"type": "image", "format": "png", "data_base64": "iVBO"},
        "litellm_image_3": dict(_PHOTO_ASSET),
    }
    assert body["state"] == f"{_STATE}\n\nlitellm_image_2\n\nlitellm_image_3"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "invalid_image", ("not-an-image-url", {"content_type": "image/png"}, None), ids=("string", "object", "null")
)
async def test_with_drop_params_an_invalid_systemone_image_leaves_its_name_unused(
    invalid_image: object, respx_mock: respx.MockRouter
) -> None:
    route: Final = respx_mock.post(_EEVO_URL).respond(json=dict(_RESPONSE))

    await litellm.asystemone(
        model="eevo/eevo-1",
        state=_STATE,
        questions=_QUESTIONS,
        images=(invalid_image, "data:image/png;base64,iVBO", "data:image/jpeg;base64,/9j/AA=="),
        api_key="caller-key",
        drop_params=True,
    )

    body: Final = json.loads(route.calls.last.request.content)
    assert body["assets"] == {
        "litellm_image_2": {"type": "image", "format": "png", "data_base64": "iVBO"},
        "litellm_image_3": dict(_PHOTO_ASSET),
    }
    assert body["state"] == f"{_STATE}\n\nlitellm_image_2\n\nlitellm_image_3"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "dropped_image_url",
    ("data:image/gif;base64,R0lGODlh", "not-an-image-url", ""),
    ids=("gif", "malformed", "empty"),
)
async def test_with_drop_params_a_dropped_message_image_leaves_its_name_unused(
    dropped_image_url: str, respx_mock: respx.MockRouter
) -> None:
    route: Final = respx_mock.post(_EEVO_URL).respond(json=dict(_RESPONSE))

    await litellm.adecisions(
        model="eevo/eevo-1",
        input=(
            {
                "role": "user",
                "content": [
                    {"type": "input_image", "image_url": dropped_image_url},
                    {"type": "input_image", "image_url": "data:image/png;base64,iVBO"},
                ],
            },
        ),
        questions=({"type": "box", "name": "square", "instructions": "the square in litellm_image_2"},),
        api_key="caller-key",
        drop_params=True,
    )

    body: Final = json.loads(route.calls.last.request.content)
    assert body["assets"] == {"litellm_image_2": {"type": "image", "format": "png", "data_base64": "iVBO"}}
    assert body["state"] == "litellm_image_2"


@pytest.mark.asyncio
async def test_unpadded_and_url_safe_image_base64_reach_eevo_as_padded_standard_base64(
    respx_mock: respx.MockRouter,
) -> None:
    route: Final = respx_mock.post(_EEVO_URL).respond(json=dict(_RESPONSE))

    await litellm.asystemone(
        model="eevo/eevo-1",
        state=_STATE,
        questions=_QUESTIONS,
        images=({"content_type": "image/png", "base64": "iVBORw"}, "data:image/jpeg;base64,_9j-AA"),
        api_key="caller-key",
    )

    body: Final = json.loads(route.calls.last.request.content)
    assert body["assets"] == {
        "litellm_image_1": {"type": "image", "format": "png", "data_base64": "iVBORw=="},
        "litellm_image_2": {"type": "image", "format": "jpg", "data_base64": "/9j+AA=="},
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("image", "data_base64"),
    (
        ("data:image/png;base64,iVBO==", "iVBO"),
        ({"content_type": "image/png", "base64": "AAAAA="}, "AAAAA"),
    ),
    ids=("over-padded", "not-decodable"),
)
async def test_image_base64_with_wrong_padding_reaches_eevo_for_eevo_to_judge(
    image: object, data_base64: str, respx_mock: respx.MockRouter
) -> None:
    route: Final = respx_mock.post(_EEVO_URL).respond(json=dict(_RESPONSE))

    await litellm.asystemone(
        model="eevo/eevo-1", state=_STATE, questions=_QUESTIONS, images=(image,), api_key="caller-key"
    )

    body: Final = json.loads(route.calls.last.request.content)
    assert body["assets"] == {"litellm_image_1": {"type": "image", "format": "png", "data_base64": data_base64}}


@pytest.mark.asyncio
async def test_image_content_type_parameters_with_a_comma_keep_the_base64_intact(respx_mock: respx.MockRouter) -> None:
    route: Final = respx_mock.post(_EEVO_URL).respond(json=dict(_RESPONSE))

    await litellm.asystemone(
        model="eevo/eevo-1",
        state=_STATE,
        questions=_QUESTIONS,
        images=({"content_type": "image/png;a,b", "base64": "iVBORw=="},),
        api_key="caller-key",
    )

    body: Final = json.loads(route.calls.last.request.content)
    assert body["assets"] == {"litellm_image_1": {"type": "image", "format": "png", "data_base64": "iVBORw=="}}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("state", "named_state"),
    (
        ({"ticket": _STATE}, lambda name: {"ticket": _STATE, "images": name}),
        ({"ticket": _STATE, "images": 2}, lambda name: {"ticket": _STATE, "images": 2, "images_1": name}),
        ([_STATE], lambda name: [_STATE, name]),
    ),
)
async def test_systemone_images_with_a_json_state_are_named_in_a_new_state_value(
    state: object, named_state: Callable[[str], object], respx_mock: respx.MockRouter
) -> None:
    route: Final = respx_mock.post(_EEVO_URL).respond(json=dict(_RESPONSE))

    await litellm.asystemone(
        model="eevo/eevo-1",
        state=state,
        questions=_QUESTIONS,
        images=("data:image/png;base64,iVBO",),
        api_key="caller-key",
    )

    body: Final = json.loads(route.calls.last.request.content)
    assert set(body["assets"]) == {"litellm_image_1"}
    assert body["state"] == named_state("litellm_image_1")
    assert "images" not in body


@pytest.mark.asyncio
async def test_decisions_message_images_reach_eevo_as_assets_a_box_question_can_name(
    respx_mock: respx.MockRouter,
) -> None:
    route: Final = respx_mock.post(_EEVO_URL).respond(
        json={
            "answers": {"dent": {"type": "box", "found": 0.53, "box": dict(_LABEL_BOX), "confidence": 0.3}},
            "usage": {"input_tokens": 300},
        }
    )

    response: Final = await litellm.adecisions(
        model="eevo/eevo-1",
        input=(
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": "Front:"},
                    {"type": "input_image", "image_url": "data:image/jpeg;base64,/9j/AA=="},
                    {"type": "input_text", "text": "Back:"},
                    {"type": "input_image", "image_url": "data:image/png;base64,iVBO"},
                    {"type": "input_text", "text": "Front again:"},
                    {"type": "input_image", "image_url": "data:image/jpeg;base64,/9j/AA=="},
                ],
            },
        ),
        questions=({"type": "box", "name": "dent", "instructions": "the dent in litellm_image_2"},),
        api_key="caller-key",
    )

    body: Final = json.loads(route.calls.last.request.content)
    assert body["assets"] == {
        "litellm_image_1": {"type": "image", "format": "jpg", "data_base64": "/9j/AA=="},
        "litellm_image_2": {"type": "image", "format": "png", "data_base64": "iVBO"},
    }
    assert body["state"] == "Front:\n\nlitellm_image_1\n\nBack:\n\nlitellm_image_2\n\nFront again:\n\nlitellm_image_1"
    assert body["questions"] == {"dent": {"type": "box", "instructions": "the dent in litellm_image_2"}}
    assert response.model_dump(mode="json")["answers"] == [
        {"type": "box", "name": "dent", "box": dict(_LABEL_BOX), "confidence": 0.3, "found": 0.53}
    ]


@pytest.mark.asyncio
async def test_a_box_question_eevo_finds_nothing_for_answers_a_null_box_on_both_routes(
    respx_mock: respx.MockRouter,
) -> None:
    respx_mock.post(_EEVO_URL).respond(
        json={
            "model": "eevo-1.4",
            "answers": {"customs_form": {"type": "box", "found": 0.03, "box": None}},
            "usage": {"input_tokens": 1311, "output_tokens": 0},
        }
    )

    systemone: Final = await litellm.asystemone(
        model="eevo/eevo-1",
        state="The parcel: photo_1",
        questions={"customs_form": {"type": "box", "instructions": "the customs form"}},
        assets={"photo_1": dict(_PHOTO_ASSET)},
        api_key="test-key",
    )
    decisions: Final = await litellm.adecisions(
        model="eevo/eevo-1",
        input="The parcel",
        questions=[{"type": "box", "name": "customs_form", "instructions": "the customs form"}],
        api_key="test-key",
    )

    assert systemone.model_dump(mode="json")["answers"]["customs_form"] == {"type": "box", "box": None, "found": 0.03}
    assert decisions.model_dump(mode="json")["answers"] == [
        {"type": "box", "name": "customs_form", "box": None, "confidence": None, "found": 0.03}
    ]


@pytest.mark.asyncio
async def test_a_box_eevo_finds_without_a_confidence_is_rejected(respx_mock: respx.MockRouter) -> None:
    respx_mock.post(_EEVO_URL).respond(
        json={
            "answers": {"label": {"type": "box", "found": 0.9, "box": dict(_LABEL_BOX)}},
            "usage": {"input_tokens": 9},
        }
    )

    with pytest.raises(litellm.InternalServerError, match="needs a confidence"):
        await litellm.asystemone(
            model="eevo/eevo-1",
            state="The parcel: photo_1",
            questions={"label": {"type": "box", "instructions": "the label in `photo_1`"}},
            assets={"photo_1": dict(_PHOTO_ASSET)},
            api_key="test-key",
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("picked", (("refund", "escalate"), ()), ids=("two_picked", "none_picked"))
async def test_a_multi_select_choice_question_answers_with_every_choice_eevo_picks(
    picked: tuple[str, ...], respx_mock: respx.MockRouter
) -> None:
    probabilities: Final = {"refuse": 0.07, "refund": 0.81 if picked else 0.2, "escalate": 0.64 if picked else 0.1}
    route: Final = respx_mock.post(_EEVO_URL).respond(
        json={
            "answers": {
                "actions": {
                    "type": "choice",
                    "multiple": True,
                    "choices": list(picked),
                    "probabilities": probabilities,
                }
            },
            "usage": {"input_tokens": 120},
        }
    )
    question: Final = {
        "type": "choice",
        "instructions": "Which actions should the agent take?",
        "criteria": {"refuse": "Refuse", "refund": "Refund the duplicate", "escalate": "Escalate to billing"},
        "multiple": True,
    }

    response: Final = await litellm.asystemone(
        model="eevo/eevo-1", state=_STATE, questions={"actions": question}, api_key="caller-key"
    )

    assert json.loads(route.calls.last.request.content)["questions"] == {"actions": question}
    assert response.model_dump(mode="json")["answers"]["actions"] == {
        "type": "choice",
        "multiple": True,
        "choices": list(picked),
        "probabilities": probabilities,
    }
