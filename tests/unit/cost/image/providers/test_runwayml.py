from collections.abc import Mapping
from typing import Final

import pytest
import respx

import litellm
from litellm.cost.image.dispatch import CostCalculatorUtils
from litellm.litellm_core_utils.get_model_cost_map import GetModelCostMap
from litellm.llms.runwayml import cost_calculator as runwayml_cost_calculator
from litellm.types.utils import ImageObject, ImageResponse
from tests.test_litellm_rust.support.child_interpreter import run_child_interpreter

RUNWAY_API_BASE: Final = "https://api.dev.runwayml.com"
TASK: Final[Mapping[str, object]] = {
    "id": "task_1",
    "status": "SUCCEEDED",
    "output": ["https://cdn.example/image.png"],
}


def _resolution_rate(model: str, resolution: str) -> float:
    entry: Final = GetModelCostMap.load_local_model_cost_map()[f"runwayml/{model}"]
    return entry["provider_specific_entry"]["runwayml_image"][f"output_cost_per_image_{resolution}"]


def _flat_rate(model: str) -> float:
    return GetModelCostMap.load_local_model_cost_map()[f"runwayml/{model}"]["output_cost_per_image"]


def _billed_cost(respx_mock: respx.MockRouter, model: str, request: Mapping[str, object]) -> float:
    respx_mock.post(f"{RUNWAY_API_BASE}/v1/text_to_image").respond(json=dict(TASK))
    respx_mock.get(f"{RUNWAY_API_BASE}/v1/tasks/task_1").respond(json=dict(TASK))
    response: Final = litellm.image_generation(
        model=f"runwayml/{model}", prompt="a lighthouse", api_key="runway-test-key", **request
    )
    return response._hidden_params["response_cost"]


@pytest.mark.respx()
@pytest.mark.parametrize(
    ("request_params", "resolution"),
    [
        ({}, "1080p"),
        ({"size": "1920x1080"}, "1080p"),
        ({"size": "1080x1920"}, "1080p"),
        ({"size": "1024x1024"}, "1080p"),
        ({"size": "1792x1024"}, "1080p"),
        ({"size": "1024x1792"}, "1080p"),
        ({"size": "512x512"}, "1080p"),
        ({"ratio": "1360:768"}, "1080p"),
        ({"ratio": "2112:912"}, "1080p"),
        ({"ratio": "1280:720"}, "720p"),
        ({"ratio": "720:1280"}, "720p"),
        ({"ratio": "720:720"}, "720p"),
        ({"ratio": "1680:720"}, "720p"),
    ],
)
def test_gen4_image_bills_the_rate_of_the_resolution_runway_renders(
    respx_mock: respx.MockRouter, request_params: Mapping[str, object], resolution: str
) -> None:
    assert _resolution_rate("gen4_image", "720p") < _resolution_rate("gen4_image", "1080p")

    cost: Final = _billed_cost(respx_mock, "gen4_image", request_params)

    assert cost == _resolution_rate("gen4_image", resolution), request_params


@pytest.mark.respx()
@pytest.mark.parametrize("request_params", [{}, {"ratio": "1280:720"}])
def test_a_model_runway_prices_at_one_rate_bills_it_at_every_resolution(
    respx_mock: respx.MockRouter, request_params: Mapping[str, object]
) -> None:
    cost: Final = _billed_cost(respx_mock, "gen4_image_turbo", request_params)

    assert cost == _flat_rate("gen4_image_turbo") > 0, request_params


@pytest.mark.parametrize("optional_params", [{}, {"ratio": "1280:720"}])
def test_a_deployment_price_per_image_replaces_the_resolution_rates(optional_params: Mapping[str, object]) -> None:
    cost: Final = CostCalculatorUtils.route_image_generation_cost_calculator(
        model="gen4_image",
        completion_response=ImageResponse(created=1, data=[ImageObject(url="https://cdn.example/image.png")]),
        custom_llm_provider="runwayml",
        optional_params=optional_params,
        model_info={"output_cost_per_image": 0.5},
    )

    assert cost == 0.5, optional_params


@pytest.mark.parametrize("optional_params", [{}, {"ratio": "1280:720"}])
def test_a_registered_price_per_image_replaces_the_resolution_rates(optional_params: Mapping[str, object]) -> None:
    litellm.register_model({"runwayml/gen4_image": {"output_cost_per_image": 0.5}}, persist_across_reloads=False)

    cost: Final = CostCalculatorUtils.route_image_generation_cost_calculator(
        model="gen4_image",
        completion_response=ImageResponse(created=1, data=[ImageObject(url="https://cdn.example/image.png")]),
        custom_llm_provider="runwayml",
        optional_params=optional_params,
    )

    assert cost == 0.5, optional_params


def test_a_price_registered_for_another_provider_leaves_the_resolution_rates() -> None:
    litellm.register_model(
        {"gen4_image": {"output_cost_per_image": 0.5, "litellm_provider": "openai", "mode": "image_generation"}},
        persist_across_reloads=False,
    )

    cost: Final = CostCalculatorUtils.route_image_generation_cost_calculator(
        model="gen4_image",
        completion_response=ImageResponse(created=1, data=[ImageObject(url="https://cdn.example/image.png")]),
        custom_llm_provider="runwayml",
        optional_params={"ratio": "1920:1080"},
    )

    assert cost == _resolution_rate("gen4_image", "1080p")


@pytest.mark.parametrize(("ratio", "resolution"), [("1920:1080", "1080p"), ("1280:720", "720p")])
def test_registering_the_listed_gen4_image_row_keeps_its_resolution_rates(ratio: str, resolution: str) -> None:
    listed_row: Final = GetModelCostMap.load_local_model_cost_map()["runwayml/gen4_image"]
    litellm.register_model({"runwayml/gen4_image": dict(listed_row)}, persist_across_reloads=False)

    cost: Final = CostCalculatorUtils.route_image_generation_cost_calculator(
        model="gen4_image",
        completion_response=ImageResponse(created=1, data=[ImageObject(url="https://cdn.example/image.png")]),
        custom_llm_provider="runwayml",
        optional_params={"ratio": ratio},
    )

    assert cost == _resolution_rate("gen4_image", resolution)


def test_a_response_with_no_known_ratio_bills_the_listed_price_per_image() -> None:
    cost: Final = litellm.completion_cost(
        completion_response=ImageResponse(created=1, data=[ImageObject(url="https://cdn.example/image.png")]),
        model="runwayml/gen4_image",
        call_type="image_generation",
    )

    assert cost == _flat_rate("gen4_image")


@pytest.mark.parametrize("size", ["1920x1080", "1024x1024", "512x512"])
def test_a_saved_response_costed_with_the_requested_size_bills_the_resolution_that_size_renders_at(size: str) -> None:
    cost: Final = litellm.completion_cost(
        completion_response=ImageResponse(created=1, data=[ImageObject(url="https://cdn.example/image.png")]),
        model="runwayml/gen4_image",
        call_type="image_generation",
        size=size,
    )

    assert cost == _resolution_rate("gen4_image", "1080p")


@pytest.mark.respx()
@pytest.mark.parametrize(("request_params", "resolution"), [({}, "1080p"), ({"ratio": "1280:720"}, "720p")])
def test_recomputing_the_cost_from_the_response_alone_bills_the_resolution_it_was_rendered_at(
    respx_mock: respx.MockRouter, request_params: Mapping[str, object], resolution: str
) -> None:
    respx_mock.post(f"{RUNWAY_API_BASE}/v1/text_to_image").respond(json=dict(TASK))
    respx_mock.get(f"{RUNWAY_API_BASE}/v1/tasks/task_1").respond(json=dict(TASK))
    response: Final = litellm.image_generation(
        model="runwayml/gen4_image", prompt="a lighthouse", api_key="runway-test-key", **request_params
    )

    cost: Final = litellm.completion_cost(
        completion_response=response, model="runwayml/gen4_image", call_type="image_generation"
    )

    assert cost == _resolution_rate("gen4_image", resolution), request_params


def test_a_price_passed_as_the_third_positional_argument_is_still_the_price_billed() -> None:
    response: Final = ImageResponse(created=1, data=[ImageObject(url="https://cdn.example/image.png")])

    assert runwayml_cost_calculator("gen4_image", response, {"output_cost_per_image": 0.5}) == 0.5


def test_a_response_that_is_not_an_image_response_is_rejected() -> None:
    with pytest.raises(ValueError, match="image_response must be of type ImageResponse"):
        runwayml_cost_calculator("gen4_image", {"data": []})


def test_a_fresh_process_costs_a_saved_response_before_any_runway_call() -> None:
    script: Final = (
        "import litellm\n"
        "from litellm.types.utils import ImageObject, ImageResponse\n"
        "response = ImageResponse(created=1, data=[ImageObject(url='https://cdn.example/image.png')])\n"
        "cost = litellm.completion_cost(\n"
        "    completion_response=response,\n"
        "    model='runwayml/gen4_image',\n"
        "    call_type='image_generation',\n"
        "    size='1920x1080',\n"
        ")\n"
        "assert cost > 0, cost\n"
    )

    result: Final = run_child_interpreter(script, timeout=120)

    assert result.returncode == 0, result.stderr
