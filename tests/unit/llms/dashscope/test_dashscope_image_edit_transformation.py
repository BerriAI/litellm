import asyncio
import base64
import io
import json
from collections.abc import Callable, Mapping
from datetime import datetime
from pathlib import Path
from typing import Final

import httpx
import pytest
from typing_extensions import override

import litellm
from litellm.cost.image.dispatch import CostCalculatorUtils
from litellm.cost.shared.image_pricing import default_image_cost_calculator
from litellm.integrations.custom_logger import CustomLogger
from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler, HTTPHandler
from litellm.llms.dashscope.image_edit.transformation import DashScopeImageEditConfig
from litellm.llms.dashscope.text_to_speech.transformation import DashScopeTextToSpeechConfig
from litellm.types.utils import ModelInfo

PNG: Final = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg=="
)
PNG_DATA_URI: Final = f"data:image/png;base64,{base64.b64encode(PNG).decode()}"
INTL_ENDPOINT: Final = "https://dashscope-intl.aliyuncs.com/api/v1/services/aigc/multimodal-generation/generation"
US_ENDPOINT: Final = "https://dashscope-us.aliyuncs.com/api/v1/services/aigc/multimodal-generation/generation"
EDITED_URL: Final = "https://dashscope-result.example.com/edited.png"
EDITED: Final = {
    "output": {"choices": [{"message": {"role": "assistant", "content": [{"image": EDITED_URL}]}}]},
    "usage": {"width": 1024, "height": 1024, "image_count": 1},
}


def _recording(
    seen: list[httpx.Request], reply: Callable[[httpx.Request], httpx.Response]
) -> httpx.MockTransport:  # mutable-ok: test records the requests the transport receives
    def respond(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return reply(request)

    return httpx.MockTransport(respond)


def _edited(_: httpx.Request) -> httpx.Response:
    return httpx.Response(200, json=EDITED)


def _sync_client(
    seen: list[httpx.Request], reply: Callable[[httpx.Request], httpx.Response] = _edited
) -> HTTPHandler:  # mutable-ok: shared request log
    return HTTPHandler(client=httpx.Client(transport=_recording(seen, reply)))


@pytest.fixture(autouse=True)
def _no_ambient_dashscope_base(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DASHSCOPE_API_BASE_IMAGE", raising=False)
    monkeypatch.delenv("DASHSCOPE_API_BASE", raising=False)


@pytest.mark.parametrize("asynchronous", (False, True))
async def test_an_edit_posts_every_image_inline_with_provider_params_at_the_top_of_parameters(
    asynchronous: bool,
) -> None:
    seen: Final[list[httpx.Request]] = []  # mutable-ok: request log
    arguments: Final = {
        "model": "dashscope/qwen-image-2.0",
        "image": [PNG, PNG],
        "prompt": "Turn the circle into a square",
        "size": "1024x1024",
        "n": 1,
        "negative_prompt": "blurry",
        "prompt_extend": False,
        "watermark": False,
        "seed": 42,
        "api_key": "sk-dashscope-test",
    }
    response: Final = (
        await litellm.aimage_edit(**arguments, client=AsyncHTTPHandler(transport=_recording(seen, _edited)))
        if asynchronous
        else litellm.image_edit(**arguments, client=_sync_client(seen))
    )

    assert [image.url for image in response.data or []] == [EDITED_URL]
    (request,) = seen
    assert str(request.url) == INTL_ENDPOINT
    assert request.headers["authorization"] == "Bearer sk-dashscope-test"
    assert json.loads(request.content) == {
        "model": "qwen-image-2.0",
        "input": {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"image": PNG_DATA_URI},
                        {"image": PNG_DATA_URI},
                        {"text": "Turn the circle into a square"},
                    ],
                }
            ]
        },
        "parameters": {
            "n": 1,
            "size": "1024*1024",
            "negative_prompt": "blurry",
            "prompt_extend": False,
            "watermark": False,
            "seed": 42,
        },
    }


@pytest.mark.parametrize(("size", "dashscope_size"), (("1792x1024", "1792*1024"), ("1328x1328", "1328*1328")))
def test_an_openai_size_reaches_dashscope_in_its_star_format(size: str, dashscope_size: str) -> None:
    seen: Final[list[httpx.Request]] = []  # mutable-ok: request log

    litellm.image_edit(
        model="dashscope/qwen-image-2.0", image=PNG, prompt="p", size=size, api_key="k", client=_sync_client(seen)
    )

    assert json.loads(seen[0].content)["parameters"] == {"size": dashscope_size}


CHINA_ENDPOINT: Final = "https://dashscope.aliyuncs.com/api/v1/services/aigc/multimodal-generation/generation"


@pytest.mark.parametrize(
    ("api_base", "env_base", "image_base", "endpoint"),
    (
        ("https://dashscope.aliyuncs.com/compatible-mode/v1", None, None, CHINA_ENDPOINT),
        ("https://dashscope-intl.aliyuncs.com/compatible-mode/v1/", None, None, INTL_ENDPOINT),
        ("https://dashscope.aliyuncs.com", None, None, CHINA_ENDPOINT),
        ("https://dashscope-intl.aliyuncs.com/apps/anthropic", None, None, INTL_ENDPOINT),
        (None, "https://dashscope.aliyuncs.com/apps/anthropic", None, CHINA_ENDPOINT),
        (
            "https://gw.example.com/compatible-mode/v1",
            None,
            None,
            "https://gw.example.com/api/v1/services/aigc/multimodal-generation/generation",
        ),
        (None, "https://dashscope.aliyuncs.com/compatible-mode/v1", None, CHINA_ENDPOINT),
        (None, "https://dashscope.aliyuncs.com/api/v1", None, CHINA_ENDPOINT),
        (None, None, None, INTL_ENDPOINT),
        (
            "https://images.example.com/edit",
            "https://dashscope.aliyuncs.com/compatible-mode/v1",
            None,
            "https://images.example.com/edit",
        ),
        ("https://dashscope.aliyuncs.com/compatible-mode/v1", None, "https://images.example.com/edit", CHINA_ENDPOINT),
        (
            None,
            "https://dashscope.aliyuncs.com/compatible-mode/v1",
            "https://images.example.com/edit",
            "https://images.example.com/edit",
        ),
    ),
)
def test_an_edit_goes_to_the_image_endpoint_on_the_host_its_dashscope_base_names(
    monkeypatch: pytest.MonkeyPatch, api_base: str | None, env_base: str | None, image_base: str | None, endpoint: str
) -> None:
    if env_base is not None:
        monkeypatch.setenv("DASHSCOPE_API_BASE", env_base)
    if image_base is not None:
        monkeypatch.setenv("DASHSCOPE_API_BASE_IMAGE", image_base)
    seen: Final[list[httpx.Request]] = []  # mutable-ok: request log

    litellm.image_edit(
        model="dashscope/qwen-image-2.0",
        image=PNG,
        prompt="p",
        api_key="k",
        api_base=api_base,
        client=_sync_client(seen),
    )

    assert str(seen[0].url) == endpoint


@pytest.mark.parametrize(
    ("provider", "env_prefix", "default_endpoint"),
    (("qwencloud", "QWENCLOUD", INTL_ENDPOINT), ("qwen_ai_platform", "QWEN_AI_PLATFORM", CHINA_ENDPOINT)),
)
@pytest.mark.parametrize(
    ("chat_base", "image_base", "endpoint"),
    (
        (None, None, None),
        ("https://dashscope-us.aliyuncs.com/compatible-mode/v1", None, US_ENDPOINT),
        ("https://dashscope-us.aliyuncs.com/compatible-mode/v1", "https://images.example.com/edit", None),
    ),
)
def test_a_qwen_alias_edit_uses_its_own_provider_key_and_image_endpoint(
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
    env_prefix: str,
    default_endpoint: str,
    chat_base: str | None,
    image_base: str | None,
    endpoint: str | None,
) -> None:
    for name in ("API_BASE", "API_BASE_IMAGE"):
        monkeypatch.delenv(f"{env_prefix}_{name}", raising=False)
    monkeypatch.setenv("DASHSCOPE_API_KEY", "dashscope-key")
    monkeypatch.setenv("DASHSCOPE_API_BASE", "https://ignored.example.com/compatible-mode/v1")
    monkeypatch.setenv("DASHSCOPE_API_BASE_IMAGE", "https://ignored.example.com/edit")
    monkeypatch.setenv(f"{env_prefix}_API_KEY", "alias-key")
    if chat_base is not None:
        monkeypatch.setenv(f"{env_prefix}_API_BASE", chat_base)
    if image_base is not None:
        monkeypatch.setenv(f"{env_prefix}_API_BASE_IMAGE", image_base)
    seen: Final[list[httpx.Request]] = []  # mutable-ok: request log

    response: Final = litellm.image_edit(
        model=f"{provider}/qwen-image-2.0", image=PNG, prompt="p", client=_sync_client(seen)
    )

    assert [image.url for image in response.data or []] == [EDITED_URL]
    (request,) = seen
    assert str(request.url) == (image_base or endpoint or default_endpoint)
    assert request.headers["authorization"] == "Bearer alias-key"
    assert json.loads(request.content)["input"]["messages"][0]["content"] == [{"image": PNG_DATA_URI}, {"text": "p"}]


@pytest.mark.parametrize("api_base", ("https://dashscope.aliyuncs.com/compatible-mode/v1", None))
def test_an_edit_and_a_speech_call_with_the_same_dashscope_base_reach_the_same_host(
    monkeypatch: pytest.MonkeyPatch, api_base: str | None
) -> None:
    monkeypatch.setenv("DASHSCOPE_API_BASE", "https://gw.example.com/compatible-mode/v1")
    edit_url: Final = DashScopeImageEditConfig().get_complete_url(
        model="qwen-image-2.0", api_base=api_base, litellm_params={}
    )
    speech_url: Final = DashScopeTextToSpeechConfig().get_complete_url(
        model="qwen3-tts-flash", api_base=api_base, litellm_params={}
    )

    assert httpx.URL(edit_url).host == httpx.URL(speech_url).host


def test_a_fourth_image_is_refused_with_a_400_before_any_request_even_under_drop_params() -> None:
    seen: Final[list[httpx.Request]] = []  # mutable-ok: request log

    with pytest.raises(litellm.BadRequestError) as refused:
        litellm.image_edit(
            model="dashscope/qwen-image-2.0",
            image=[PNG, PNG, PNG, PNG],
            prompt="p",
            api_key="k",
            drop_params=True,
            client=_sync_client(seen),
        )

    assert refused.value.status_code == 400
    assert "at most 3 input images, got 4" in str(refused.value)
    assert seen == []


def test_three_images_are_accepted() -> None:
    seen: Final[list[httpx.Request]] = []  # mutable-ok: request log

    litellm.image_edit(
        model="dashscope/qwen-image-2.0", image=[PNG, PNG, PNG], prompt="p", api_key="k", client=_sync_client(seen)
    )

    content: Final = json.loads(seen[0].content)["input"]["messages"][0]["content"]
    assert content == [{"image": PNG_DATA_URI}] * 3 + [{"text": "p"}]


@pytest.mark.parametrize("provider", ("dashscope", "qwencloud", "qwen_ai_platform"))
def test_json_image_references_reach_dashscope_as_input_images_and_stay_out_of_parameters(provider: str) -> None:
    seen: Final[list[httpx.Request]] = []  # mutable-ok: request log
    hosted: Final = "https://images.example.com/circle.png"

    litellm.image_edit(
        model=f"{provider}/qwen-image-2.0",
        image=None,
        images=[{"image_url": PNG_DATA_URI}, {"image_url": hosted}],
        prompt="p",
        seed=7,
        api_key="k",
        client=_sync_client(seen),
    )

    (request,) = seen
    body: Final = json.loads(request.content)
    assert body["input"]["messages"][0]["content"] == [{"image": PNG_DATA_URI}, {"image": hosted}, {"text": "p"}]
    assert body["parameters"] == {"seed": 7}


def test_uploaded_images_come_before_json_image_references_and_share_the_three_image_limit() -> None:
    seen: Final[list[httpx.Request]] = []  # mutable-ok: request log
    client: Final = _sync_client(seen)
    reference: Final = {"image_url": "https://images.example.com/circle.png"}

    litellm.image_edit(
        model="dashscope/qwen-image-2.0", image=PNG, images=[reference], prompt="p", api_key="k", client=client
    )
    with pytest.raises(litellm.BadRequestError) as refused:
        litellm.image_edit(
            model="dashscope/qwen-image-2.0",
            image=[PNG, PNG],
            images=[reference, reference],
            prompt="p",
            api_key="k",
            client=client,
        )

    (request,) = seen
    assert json.loads(request.content)["input"]["messages"][0]["content"] == [
        {"image": PNG_DATA_URI},
        {"image": reference["image_url"]},
        {"text": "p"},
    ]
    assert "at most 3 input images, got 4" in str(refused.value)


UNLOADABLE_IMAGES: Final = (
    [{"file_id": "file-abc"}],
    [{"image_url": ""}],
    [{"image_url": 7}],
    [{"image_url": "file-abc"}],
    [{"image_url": base64.b64encode(PNG).decode()}],
    [{"image_url": "https://"}],
    [{"image_url": "https:///circle.png"}],
    ["https://images.example.com/circle.png"],
    {"image_url": "https://images.example.com/circle.png"},
    "not a json list",
)


@pytest.mark.parametrize("images", UNLOADABLE_IMAGES)
def test_a_json_image_reference_dashscope_cannot_load_is_refused_with_a_400(images: object) -> None:
    seen: Final[list[httpx.Request]] = []  # mutable-ok: request log

    with pytest.raises(litellm.UnsupportedParamsError) as refused:
        litellm.image_edit(
            model="dashscope/qwen-image-2.0",
            image=None,
            images=images,
            prompt="p",
            api_key="k",
            client=_sync_client(seen),
        )

    assert refused.value.status_code == 400
    assert "image_url" in str(refused.value)
    assert seen == []


@pytest.mark.parametrize("images", UNLOADABLE_IMAGES)
def test_drop_params_drops_the_image_references_dashscope_cannot_load_and_edits_the_upload(images: object) -> None:
    seen: Final[list[httpx.Request]] = []  # mutable-ok: request log

    litellm.image_edit(
        model="dashscope/qwen-image-2.0",
        image=PNG,
        images=images,
        prompt="p",
        api_key="k",
        drop_params=True,
        client=_sync_client(seen),
    )

    (request,) = seen
    body: Final = json.loads(request.content)
    assert body["input"]["messages"][0]["content"] == [{"image": PNG_DATA_URI}, {"text": "p"}]
    assert body["parameters"] == {}


@pytest.mark.parametrize("provider", ("dashscope", "qwencloud", "qwen_ai_platform"))
def test_drop_params_keeps_each_loadable_image_reference_beside_the_ones_it_drops(provider: str) -> None:
    seen: Final[list[httpx.Request]] = []  # mutable-ok: request log
    hosted: Final = "https://images.example.com/circle.png"

    litellm.image_edit(
        model=f"{provider}/qwen-image-2.0",
        image=None,
        images=[{"file_id": "file-abc"}, {"image_url": hosted}, {"image_url": ""}, {"image_url": PNG_DATA_URI}],
        prompt="p",
        api_key="k",
        drop_params=True,
        client=_sync_client(seen),
    )

    (request,) = seen
    assert json.loads(request.content)["input"]["messages"][0]["content"] == [
        {"image": hosted},
        {"image": PNG_DATA_URI},
        {"text": "p"},
    ]


@pytest.mark.parametrize("drop_params", (False, True))
def test_images_sent_as_a_json_text_form_field_reach_dashscope_like_a_list(drop_params: bool) -> None:
    seen: Final[list[httpx.Request]] = []  # mutable-ok: request log
    hosted: Final = "https://images.example.com/circle.png"

    litellm.image_edit(
        model="dashscope/qwen-image-2.0",
        image=PNG,
        images=json.dumps([{"image_url": hosted}]),
        prompt="p",
        api_key="k",
        drop_params=drop_params,
        client=_sync_client(seen),
    )

    (request,) = seen
    assert json.loads(request.content)["input"]["messages"][0]["content"] == [
        {"image": PNG_DATA_URI},
        {"image": hosted},
        {"text": "p"},
    ]


@pytest.mark.parametrize("drop_params", (False, True))
@pytest.mark.parametrize(
    "reference",
    (
        f"data:application/octet-stream;base64,{base64.b64encode(PNG).decode()}",
        "oss://dashscope-instant/uploads/circle.png",
    ),
)
def test_every_reference_form_dashscope_loads_is_sent_as_given(reference: str, drop_params: bool) -> None:
    seen: Final[list[httpx.Request]] = []  # mutable-ok: request log

    litellm.image_edit(
        model="dashscope/qwen-image-2.0",
        image=None,
        images=[{"image_url": reference}],
        prompt="p",
        api_key="k",
        drop_params=drop_params,
        client=_sync_client(seen),
    )

    (request,) = seen
    assert json.loads(request.content)["input"]["messages"][0]["content"] == [{"image": reference}, {"text": "p"}]


@pytest.mark.parametrize(
    ("reference", "sent"),
    (
        ("HTTPS://images.example.com/Circle.png", "https://images.example.com/Circle.png"),
        ("OSS://dashscope-instant/uploads/Circle.png", "oss://dashscope-instant/uploads/Circle.png"),
        (f"DATA:IMAGE/PNG;BASE64,{base64.b64encode(PNG).decode()}", PNG_DATA_URI),
    ),
    ids=("https", "oss", "data-url"),
)
def test_an_uppercase_scheme_reaches_dashscope_in_the_lowercase_form_it_loads(reference: str, sent: str) -> None:
    seen: Final[list[httpx.Request]] = []  # mutable-ok: request log

    litellm.image_edit(
        model="dashscope/qwen-image-2.0",
        image=None,
        images=[{"image_url": reference}],
        prompt="p",
        api_key="k",
        client=_sync_client(seen),
    )

    (request,) = seen
    assert json.loads(request.content)["input"]["messages"][0]["content"] == [{"image": sent}, {"text": "p"}]


@pytest.mark.parametrize(
    ("uploads", "kept_references"),
    ((0, 3), (1, 2), (3, 0)),
    ids=("four-references", "one-upload-three-references", "three-uploads-one-reference"),
)
def test_drop_params_drops_the_references_past_the_three_image_limit(
    uploads: int, kept_references: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: Final[list[httpx.Request]] = []  # mutable-ok: request log
    references: Final = [{"image_url": f"https://images.example.com/{index}.png"} for index in range(4 - uploads)]
    monkeypatch.setattr(litellm, "drop_params", True)

    litellm.image_edit(
        model="dashscope/qwen-image-2.0",
        image=[PNG] * uploads or None,
        images=references,
        prompt="p",
        api_key="k",
        client=_sync_client(seen),
    )

    (request,) = seen
    assert json.loads(request.content)["input"]["messages"][0]["content"] == [
        *([{"image": PNG_DATA_URI}] * uploads),
        *({"image": reference["image_url"]} for reference in references[:kept_references]),
        {"text": "p"},
    ]


def test_a_file_sent_as_images_drops_under_drop_params_and_answers_400_without_it() -> None:
    seen: Final[list[httpx.Request]] = []  # mutable-ok: request log
    client: Final = _sync_client(seen)

    with pytest.raises(litellm.UnsupportedParamsError):
        litellm.image_edit(
            model="dashscope/qwen-image-2.0", image=PNG, images=io.BytesIO(PNG), prompt="p", api_key="k", client=client
        )
    litellm.image_edit(
        model="dashscope/qwen-image-2.0",
        image=PNG,
        images=io.BytesIO(PNG),
        prompt="p",
        api_key="k",
        drop_params=True,
        client=client,
    )

    (request,) = seen
    assert json.loads(request.content)["input"]["messages"][0]["content"] == [{"image": PNG_DATA_URI}, {"text": "p"}]


class _FailureLogger(CustomLogger):
    def __init__(self) -> None:
        super().__init__()
        self.payload: object = None
        self.logged: Final = asyncio.Event()

    @override
    async def async_log_failure_event(
        self, kwargs: Mapping[str, object], response_obj: object, start_time: datetime, end_time: datetime
    ) -> None:
        self.payload = kwargs.get("standard_logging_object")
        self.logged.set()


@pytest.mark.asyncio
async def test_a_refused_image_reference_is_logged_against_the_dashscope_deployment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    failures: Final = _FailureLogger()
    monkeypatch.setattr(litellm, "callbacks", [failures])

    with pytest.raises(litellm.UnsupportedParamsError):
        await litellm.aimage_edit(
            model="dashscope/qwen-image-2.0", image=None, images=[{"file_id": "file-abc"}], prompt="p", api_key="k"
        )
    await asyncio.wait_for(failures.logged.wait(), timeout=5)

    assert isinstance(failures.payload, dict)
    assert (failures.payload["custom_llm_provider"], failures.payload["model"]) == ("dashscope", "qwen-image-2.0")


def test_an_unsupported_openai_param_answers_400_and_is_dropped_under_drop_params() -> None:
    seen: Final[list[httpx.Request]] = []  # mutable-ok: request log
    client: Final = _sync_client(seen)

    with pytest.raises(litellm.UnsupportedParamsError) as refused:
        litellm.image_edit(
            model="dashscope/qwen-image-2.0", image=PNG, prompt="p", quality="high", api_key="k", client=client
        )
    litellm.image_edit(
        model="dashscope/qwen-image-2.0",
        image=PNG,
        prompt="p",
        quality="high",
        api_key="k",
        drop_params=True,
        client=client,
    )

    assert refused.value.status_code == 400
    assert "quality" in str(refused.value)
    (request,) = seen
    assert json.loads(request.content)["parameters"] == {}


@pytest.mark.parametrize(
    ("reply", "error", "message"),
    (
        (
            httpx.Response(200, json={"code": "InvalidParameter", "message": "Image is too small"}),
            litellm.APIError,
            "Image is too small",
        ),
        (
            httpx.Response(400, json={"code": "InvalidParameter", "message": "Model not exist."}),
            litellm.BadRequestError,
            "Model not exist.",
        ),
    ),
)
def test_a_dashscope_rejection_reaches_the_caller_with_its_message(
    reply: httpx.Response, error: type[Exception], message: str
) -> None:
    with pytest.raises(error, match=message):
        litellm.image_edit(
            model="dashscope/qwen-image-2.0",
            image=PNG,
            prompt="p",
            api_key="k",
            client=_sync_client([], lambda _: reply),
        )


@pytest.mark.parametrize("model", ("qwen-image-2.0", "qwen-image-2.0-pro", "qwen-image-3.0"))
@pytest.mark.usefixtures("local_model_cost_map")
def test_each_edited_image_is_billed_at_the_model_output_image_price(model: str) -> None:
    response: Final = litellm.ImageResponse(data=[{"url": EDITED_URL}, {"url": EDITED_URL}])

    cost: Final = litellm.completion_cost(
        completion_response=response,
        model=f"dashscope/{model}",
        call_type="aimage_edit",
        custom_llm_provider="dashscope",
    )

    assert cost == pytest.approx(2 * litellm.model_cost[f"dashscope/{model}"]["output_cost_per_image"])
    assert cost > 0


@pytest.mark.usefixtures("local_model_cost_map")
def test_the_input_images_dashscope_reports_are_billed_on_top_of_the_edited_images() -> None:
    def reply(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={**EDITED, "usage": {"input_image_count": 2, "output_image_count": 1}})

    response: Final = litellm.image_edit(
        model="dashscope/qwen-image-3.0", image=[PNG, PNG], prompt="p", api_key="k", client=_sync_client([], reply)
    )

    assert isinstance(response, litellm.ImageResponse)
    assert CostCalculatorUtils.route_image_generation_cost_calculator(
        model="qwen-image-3.0",
        completion_response=response,
        custom_llm_provider="dashscope",
        call_type="aimage_edit",
        model_info=ModelInfo(input_cost_per_image=0.004, output_cost_per_image=0.04),
    ) == pytest.approx(2 * 0.004 + 0.04)


def _edited_images(count: int, input_images: int) -> litellm.ImageResponse:
    response: Final = litellm.ImageResponse(data=[{"url": EDITED_URL}] * count)
    response.hidden_params = {"billable_input_image_count": input_images}
    return response


@pytest.mark.parametrize(
    ("model", "deployment_price", "size", "expected_cost"),
    (
        ("qwen-image-2.0", ModelInfo(input_cost_per_image=0.02), None, 2 * 0.02),
        ("qwen-image-3.0-pro", ModelInfo(input_cost_per_pixel=1e-08), "1024x1024", 2 * 1024 * 1024 * 1e-08),
    ),
)
@pytest.mark.usefixtures("local_model_cost_map")
def test_a_deployment_image_price_bills_the_edit_the_way_it_bills_any_image_call(
    model: str, deployment_price: ModelInfo, size: str | None, expected_cost: float
) -> None:
    cost: Final = CostCalculatorUtils.route_image_generation_cost_calculator(
        model=model,
        completion_response=_edited_images(count=2, input_images=3),
        custom_llm_provider="dashscope",
        size=size,
        call_type="aimage_edit",
        model_info=deployment_price,
    )

    assert cost == pytest.approx(expected_cost)


@pytest.mark.parametrize("provider", ("dashscope", "qwencloud", "qwen_ai_platform"))
@pytest.mark.usefixtures("local_model_cost_map")
def test_a_deployment_that_copies_both_image_prices_bills_edited_and_input_images_at_its_own_prices(
    provider: str,
) -> None:
    cost: Final = CostCalculatorUtils.route_image_generation_cost_calculator(
        model="qwen-image-3.0",
        completion_response=_edited_images(count=2, input_images=3),
        custom_llm_provider=provider,
        call_type="aimage_edit",
        model_info=ModelInfo(input_cost_per_image=0.004, output_cost_per_image=0.04),
    )

    assert cost == pytest.approx(2 * 0.04 + 3 * 0.004)


@pytest.mark.parametrize("provider", ("qwencloud", "qwen_ai_platform"))
@pytest.mark.usefixtures("local_model_cost_map")
def test_routing_alias_edits_leaves_alias_image_generation_billing_on_the_default_calculator(provider: str) -> None:
    prices: Final = ModelInfo(input_cost_per_image=0.004, output_cost_per_image=0.04)

    cost: Final = CostCalculatorUtils.route_image_generation_cost_calculator(
        model="qwen-image-3.0",
        completion_response=litellm.ImageResponse(data=[{"url": "https://a.example/1.png"}] * 2),
        custom_llm_provider=provider,
        call_type="aimage_generation",
        model_info=prices,
    )

    assert cost == pytest.approx(
        default_image_cost_calculator(
            model="qwen-image-3.0", custom_llm_provider=provider, n=2, size="1024-x-1024", model_info=prices
        )
    )


@pytest.mark.usefixtures("local_model_cost_map")
def test_a_deployment_token_price_keeps_the_shared_per_image_billing() -> None:
    prices: Final = litellm.model_cost["dashscope/qwen-image-3.0"]

    cost: Final = CostCalculatorUtils.route_image_generation_cost_calculator(
        model="qwen-image-3.0",
        completion_response=_edited_images(count=1, input_images=2),
        custom_llm_provider="dashscope",
        call_type="aimage_edit",
        model_info=ModelInfo(input_cost_per_token=1e-06),
    )

    assert cost == pytest.approx(2 * prices.get("input_cost_per_image", 0.0) + prices["output_cost_per_image"])


@pytest.mark.parametrize(
    ("model", "output_cost_per_image"),
    (
        ("qwencloud/qwen-image-2.0", 0.035),
        ("qwencloud/qwen-image-2.0-pro", 0.075),
        ("qwencloud/qwen-image-3.0", 0.03),
        ("qwen_ai_platform/qwen-image-2.0", 0.028671),
        ("qwen_ai_platform/qwen-image-2.0-pro", 0.071676),
        ("qwen_ai_platform/qwen-image-3.0", 0.024754),
    ),
)
@pytest.mark.usefixtures("local_model_cost_map")
def test_an_alias_edit_with_no_deployment_price_is_billed_at_the_alias_row_image_price(
    model: str, output_cost_per_image: float
) -> None:
    response: Final = litellm.ImageResponse(data=[{"url": EDITED_URL}, {"url": EDITED_URL}])

    cost: Final = litellm.completion_cost(
        completion_response=response,
        model=model,
        call_type="aimage_edit",
        custom_llm_provider=model.split("/")[0],
    )

    assert cost == pytest.approx(2 * output_cost_per_image)


@pytest.mark.parametrize("provider", ("dashscope", "qwencloud", "qwen_ai_platform"))
@pytest.mark.parametrize("model", ("qwen-image-2.0", "qwen-image-2.0-pro", "qwen-image-3.0", "qwen-image-3.0-pro"))
@pytest.mark.usefixtures("local_model_cost_map")
def test_every_image_model_row_lists_the_image_edits_endpoint(provider: str, model: str) -> None:
    assert litellm.model_cost[f"{provider}/{model}"]["supported_endpoints"] == [
        "/v1/images/generations",
        "/v1/images/edits",
    ]


@pytest.mark.parametrize("provider", ("dashscope", "qwencloud", "qwen_ai_platform"))
@pytest.mark.parametrize(
    "matrix", ("provider_endpoints_support.json", "litellm/provider_endpoints_support_backup.json")
)
def test_the_provider_support_matrix_says_image_edits_are_supported(provider: str, matrix: str) -> None:
    repo_root: Final = Path(litellm.__file__).parent.parent
    endpoints: Final = json.loads((repo_root / matrix).read_text())["providers"][provider]["endpoints"]

    assert endpoints["image_edits"] is True
