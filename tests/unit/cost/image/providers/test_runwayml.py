from typing import Final

import pytest

import litellm
from litellm.cost.image.dispatch import CostCalculatorUtils
from litellm.llms.runwayml.image_generation.transformation import RunwayMLImageGenerationConfig
from litellm.types.utils import ImageObject, ImageResponse, ModelInfo
from tests.test_litellm_rust.support.child_interpreter import run_child_interpreter

_PRICE_PER_720P_IMAGE: Final = 0.25
_PRICE_PER_1080P_IMAGE: Final = 0.75


@pytest.fixture
def tiered_model() -> str:
    model: Final = "test-tiered-image"
    litellm.register_model(
        {
            f"runwayml/{model}": {
                "litellm_provider": "runwayml",
                "mode": "image_generation",
                "output_cost_per_image": _PRICE_PER_720P_IMAGE,
                "provider_specific_entry": {"runwayml_image": {"output_cost_per_image_1080p": _PRICE_PER_1080P_IMAGE}},
            }
        },
        persist_across_reloads=False,
    )
    return model


def _cost(
    model: str, request_params: dict[str, object], *, images: int = 1, model_info: ModelInfo | None = None
) -> float:
    provider_params: Final = {key: value for key, value in request_params.items() if key != "size"}
    optional_params: Final = RunwayMLImageGenerationConfig().map_openai_params(
        non_default_params={key: value for key, value in request_params.items() if key == "size"},
        optional_params=provider_params,
        model=model,
        drop_params=False,
    )
    return CostCalculatorUtils.route_image_generation_cost_calculator(
        model=model,
        custom_llm_provider="runwayml",
        completion_response=ImageResponse(
            created=1, data=[ImageObject(url=f"https://runway.example/{index}.png") for index in range(images)]
        ),
        optional_params=optional_params,
        model_info=model_info,
    )


@pytest.mark.parametrize(
    "request_params",
    [
        {},
        {"size": "1792x1024"},
        {"size": "1024x1792"},
        {"size": "1024x1024"},
        {"size": "1920x1080"},
        {"size": "512x512"},
        {"ratio": "1360:768"},
    ],
)
def test_a_request_runway_generates_at_1080p_bills_the_1080p_price(
    tiered_model: str, request_params: dict[str, object]
) -> None:
    assert _cost(tiered_model, request_params) == _PRICE_PER_1080P_IMAGE


@pytest.mark.parametrize("ratio", ["1280:720", "720:1280", "720:720", "1680:720"])
def test_a_720p_ratio_bills_the_720p_price(tiered_model: str, ratio: str) -> None:
    assert _cost(tiered_model, {"ratio": ratio}) == _PRICE_PER_720P_IMAGE


def test_every_returned_image_is_billed(tiered_model: str) -> None:
    assert _cost(tiered_model, {}, images=3) == 3 * _PRICE_PER_1080P_IMAGE


def test_a_deployment_price_applies_at_every_resolution(tiered_model: str) -> None:
    deployment_price: Final = 0.5
    deployment_pricing: Final[ModelInfo] = {"output_cost_per_image": deployment_price}  # pyright: ignore[reportAssignmentType]  # only the price a deployment sets
    assert _cost(tiered_model, {}, model_info=deployment_pricing) == deployment_price
    assert _cost(tiered_model, {"ratio": "1280:720"}, model_info=deployment_pricing) == deployment_price


def test_a_model_with_one_price_bills_it_at_every_resolution() -> None:
    model: Final = "test-flat-image"
    litellm.register_model(
        {f"runwayml/{model}": {"litellm_provider": "runwayml", "mode": "image_generation", "output_cost_per_image": 0.5}},
        persist_across_reloads=False,
    )
    assert _cost(model, {}) == 0.5
    assert _cost(model, {"ratio": "1280:720"}) == 0.5


def test_the_cost_calculator_loads_before_any_other_runway_module() -> None:
    loaded: Final = run_child_interpreter("import litellm.cost.image.providers.runwayml", timeout=120)
    assert loaded.returncode == 0, loaded.stderr
