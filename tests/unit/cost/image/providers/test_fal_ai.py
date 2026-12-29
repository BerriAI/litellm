from types import MappingProxyType
from typing import Final

import pytest

import litellm
from litellm.cost.video.calculator import default_video_cost_calculator
from litellm.litellm_core_utils.core_helpers import set_provider_response_headers_in_hidden_params
from litellm.cost.image.dispatch import CostCalculatorUtils
from litellm.cost.image.providers.fal_ai import (
    FAL_BILLABLE_UNITS_HEADER,
    cost_calculator,
    fal_ai_passthrough_bills_from_result,
    fal_ai_passthrough_cost,
    fal_ai_passthrough_result_cost,
)
from litellm.cost.video.pricing import video_generation_cost
from litellm.types.utils import ImageObject, ImageResponse, ModelInfo


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ({"duration": "8", "resolution": "720p"}, 0.6),
        ({"duration": 5, "resolution": "540p"}, 0.1),
        ({"resolution": "720p"}, None),
        ({"duration": 8}, None),
        ({"duration": 8, "resolution": "1080p"}, None),
        ({"duration": "invalid", "resolution": "720p"}, None),
    ],
)
def test_passthrough_video_clip_pricing(body: dict[str, object], expected: float | None) -> None:
    litellm.register_model(
        {
            "fal_ai/test-clip": {
                "output_cost_per_video_clip": {
                    "8s": {"720p": 0.6},
                    "5s": {"720p": 0.3, "540p": 0.1},
                }
            }
        },
        persist_across_reloads=False,
    )
    assert fal_ai_passthrough_cost("test-clip", body) == expected


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        ({"duration": "5", "resolution": "360p"}, 0.17),
        ({"resolution": "360p"}, None),
        ({"duration": "8", "resolution": "360p"}, None),
    ],
)
def test_router_preserves_passthrough_clip_pricing_without_a_billable_unit_rate(
    body: dict[str, object], expected: float | None
) -> None:
    prices: Final = {"5s": {"360p": 0.17}}
    litellm.register_model(
        {
            "fal_ai/fal-ai/router-clip": {
                "litellm_provider": "fal_ai",
                "mode": "video_generation",
                "output_cost_per_video_clip": prices,
            }
        },
        persist_across_reloads=False,
    )
    _router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "configured-clip",
                "litellm_params": {"model": "fal_ai/fal-ai/router-clip", "api_key": "test-key"},
                "model_info": {"mode": "video_generation", "output_cost_per_video_clip": prices},
            }
        ],
        num_retries=0,
    )
    assert fal_ai_passthrough_cost("fal-ai/router-clip", body) == expected


@pytest.mark.parametrize(
    ("fallback", "expected"),
    [
        ({}, None),
        ({"output_cost_per_video": 0.0}, 0.0),
        ({"output_cost_per_video": 0.37}, 0.37),
        ({"output_cost_per_image": 0.11}, 0.11),
    ],
)
def test_passthrough_missing_duration_uses_existing_fallback(
    fallback: dict[str, float], expected: float | None
) -> None:
    litellm.register_model(
        {"fal_ai/test-clip-fallback": {"output_cost_per_video_clip": {"5s": {"720p": 0.3}}, **fallback}},
        persist_across_reloads=False,
    )
    assert fal_ai_passthrough_cost("test-clip-fallback", {"resolution": "720p"}) == expected


@pytest.fixture(autouse=True)
def _use_local_model_cost_map(monkeypatch):
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(litellm, "model_cost", litellm.get_model_cost_map(url=""))
    litellm.get_model_info.cache_clear()
    yield
    litellm.get_model_info.cache_clear()


def _image_response(num_images: int = 1) -> ImageResponse:
    return ImageResponse(data=[ImageObject(url="https://example.com/img.png") for _ in range(num_images)])


def _image_response_with_dimensions(dimensions: tuple[tuple[int, int], ...]) -> ImageResponse:
    return ImageResponse(
        data=[
            ImageObject(
                url=f"https://example.com/img-{index}.png",
                provider_specific_fields={"width": width, "height": height},
            )
            for index, (width, height) in enumerate(dimensions)
        ]
    )


@pytest.mark.parametrize("duration", [0.0, 8.0])
@pytest.mark.parametrize("clip_prices", [None, {"5s": {"720p": 0.19}}])
def test_catalog_flat_video_price_reaches_both_video_calculators(
    monkeypatch: pytest.MonkeyPatch, duration: float, clip_prices: dict[str, dict[str, float]] | None
) -> None:
    monkeypatch.setitem(
        litellm.model_cost,
        "fal_ai/fal-ai/test-flat-video",
        {
            "litellm_provider": "fal_ai",
            "mode": "video_generation",
            "output_cost_per_video": 0.37,
            "output_cost_per_video_clip": clip_prices,
        },
    )
    assert video_generation_cost("fal-ai/test-flat-video", duration, "fal_ai") == pytest.approx(0.37)
    assert default_video_cost_calculator("fal-ai/test-flat-video", duration, "fal_ai") == pytest.approx(0.37)
    assert fal_ai_passthrough_cost("fal-ai/test-flat-video", {}) == pytest.approx(0.37)


GPT_IMAGE_25_MODELS = (
    "openai/gpt-image-2.5/flare/text-to-image",
    "openai/gpt-image-2.5/flare/edit",
    "openai/gpt-image-2.5/sunburst/text-to-image",
    "openai/gpt-image-2.5/sunburst/edit",
)


@pytest.mark.parametrize("model", GPT_IMAGE_25_MODELS)
def test_gpt_image_25_default_request_matches_high_1024x768_keyed_row(model):
    default_cost = cost_calculator(model=f"fal_ai/{model}", image_response=_image_response(), optional_params={})
    keyed_cost = litellm.model_cost[f"fal_ai/high/1024-x-768/{model}"]["output_cost_per_image"]
    assert default_cost == keyed_cost > 0


@pytest.mark.parametrize("model", GPT_IMAGE_25_MODELS)
def test_gpt_image_25_quality_and_size_pick_keyed_row(model):
    cost = cost_calculator(
        model=f"fal_ai/{model}",
        image_response=_image_response(num_images=2),
        optional_params={"quality": "max", "image_size": {"width": 3840, "height": 2160}},
    )
    assert cost == 2 * litellm.model_cost[f"fal_ai/max/3840-x-2160/{model}"]["output_cost_per_image"] > 0


def test_gpt_image_25_edit_auto_size_still_honors_quality():
    model = "fal_ai/openai/gpt-image-2.5/flare/edit"
    low = cost_calculator(
        model=model, image_response=_image_response(), optional_params={"quality": "low", "image_size": "auto"}
    )
    high = cost_calculator(
        model=model, image_response=_image_response(), optional_params={"quality": "high", "image_size": "auto"}
    )
    assert 0 < low < high


def test_gpt_image_response_dimensions_override_request_size():
    model = "fal_ai/openai/gpt-image-2.5/flare/text-to-image"
    cost = cost_calculator(
        model=model,
        image_response=_image_response_with_dimensions(((1024, 1536),)),
        optional_params={"quality": "low", "image_size": {"width": 1024, "height": 768}},
    )
    expected = litellm.model_cost[f"fal_ai/low/1024-x-1536/{model.removeprefix('fal_ai/')}"]["output_cost_per_image"]
    assert cost == expected


def test_gpt_image_response_dimensions_use_nearest_keyed_row_when_unpriced():
    model = "fal_ai/openai/gpt-image-2.5/flare/text-to-image"
    cost = cost_calculator(
        model=model,
        image_response=_image_response_with_dimensions(((777, 888),)),
        optional_params={"quality": "low", "image_size": {"width": 1024, "height": 1536}},
    )
    expected = litellm.model_cost[f"fal_ai/low/1024-x-768/{model.removeprefix('fal_ai/')}"]["output_cost_per_image"]
    assert cost == expected


def test_gpt_image_25_noncanonical_response_uses_nearest_keyed_row():
    model: Final = "fal_ai/openai/gpt-image-2.5/flare/text-to-image"
    cost: Final = cost_calculator(
        model=model,
        image_response=_image_response_with_dimensions(((1536, 1024),)),
        optional_params={"quality": "low", "image_size": {"width": 1536, "height": 1024}},
    )
    expected: Final = litellm.model_cost["fal_ai/low/1024-x-1536/openai/gpt-image-2.5/flare/text-to-image"][
        "output_cost_per_image"
    ]
    assert cost == expected


def test_gpt_image_25_quality_tiers_are_monotonic():
    costs = tuple(
        cost_calculator(
            model="fal_ai/openai/gpt-image-2.5/sunburst/text-to-image",
            image_response=_image_response(),
            optional_params={"quality": quality, "image_size": "square_hd"},
        )
        for quality in ("low", "medium", "high", "xhigh", "max")
    )
    assert costs == tuple(sorted(costs)) and len(set(costs)) == len(costs)


def test_flux_dev_cost_is_nonzero_and_distinct_from_schnell():
    dev = cost_calculator(
        model="fal_ai/fal-ai/flux/dev", image_response=_image_response(num_images=3), optional_params={}
    )
    schnell = cost_calculator(
        model="fal_ai/fal-ai/flux/schnell", image_response=_image_response(num_images=3), optional_params={}
    )
    assert dev > schnell > 0
    assert dev == 3 * litellm.model_cost["fal_ai/fal-ai/flux/dev"]["output_cost_per_image"]


def test_flux_dev_cost_uses_response_megapixels_per_image():
    model = "fal_ai/fal-ai/flux/dev"
    cost = cost_calculator(
        model=model,
        image_response=_image_response_with_dimensions(((1024, 1024), (1920, 1080), (512, 512))),
        optional_params={},
    )
    output_cost_per_pixel = litellm.model_cost[model]["output_cost_per_pixel"]
    assert cost == pytest.approx(output_cost_per_pixel * 1_048_576 * (1 + 2 + 1))


@pytest.mark.parametrize(
    "dimensions",
    (
        ((True, 1024),),
        ((1024, 0),),
        ((-1, 1024),),
    ),
)
def test_flux_dev_invalid_response_dimensions_use_flat_price(dimensions):
    model = "fal_ai/fal-ai/flux/dev"
    cost = cost_calculator(
        model=model,
        image_response=_image_response_with_dimensions(dimensions),
        optional_params={},
    )
    assert cost == litellm.model_cost[model]["output_cost_per_image"] * len(dimensions)


def test_unknown_fal_model_raises_when_flat_pricing_is_needed():
    with pytest.raises(Exception, match="isn't mapped yet"):
        cost_calculator(
            model="fal_ai/fal-ai/unknown-model",
            image_response=_image_response(),
            optional_params={},
        )


def test_image_edit_call_type_routes_to_fal_keyed_pricing():
    model = "openai/gpt-image-2.5/flare/edit"
    cost = CostCalculatorUtils.route_image_generation_cost_calculator(
        model=model,
        completion_response=_image_response(),
        custom_llm_provider="fal_ai",
        optional_params={"quality": "medium", "image_size": {"width": 1024, "height": 1024}},
        call_type="aimage_edit",
    )
    assert cost == litellm.model_cost[f"fal_ai/medium/1024-x-1024/{model}"]["output_cost_per_image"] > 0


def test_passthrough_trellis_charges_flat_rate():
    assert (
        fal_ai_passthrough_cost("fal-ai/trellis", {})
        == litellm.model_cost["fal_ai/fal-ai/trellis"]["output_cost_per_image"]
        > 0
    )


@pytest.mark.parametrize("resolution", [512, 1024, 1536])
def test_passthrough_trellis_2_resolution_picks_keyed_tier(resolution):
    assert (
        fal_ai_passthrough_cost("fal-ai/trellis-2", {"resolution": resolution})
        == litellm.model_cost["fal_ai/fal-ai/trellis-2"][f"output_cost_per_image_{resolution}"]
        > 0
    )


@pytest.mark.parametrize(
    "model",
    ["blackforestlabs/flux-3.1/text-to-image", "blackforestlabs/flux-3.1/fast/edit-image"],
)
@pytest.mark.parametrize("resolution", ["1k", "2k", "4k"])
def test_passthrough_lowercase_resolution_picks_uppercase_keyed_tier(model, resolution):
    entry = litellm.model_cost[f"fal_ai/{model}"]
    assert entry["output_cost_per_image_4K"] > entry["output_cost_per_image_2K"] > entry["output_cost_per_image_1K"]
    assert (
        fal_ai_passthrough_cost(model, {"resolution": resolution})
        == entry[f"output_cost_per_image_{resolution.upper()}"]
    )


def test_passthrough_trellis_2_without_resolution_falls_back_to_default_rate():
    assert (
        fal_ai_passthrough_cost("fal-ai/trellis-2", {"image_url": "https://a"})
        == litellm.model_cost["fal_ai/fal-ai/trellis-2"]["output_cost_per_image"]
        > 0
    )


def test_passthrough_unknown_model_returns_none():
    assert fal_ai_passthrough_cost("fal-ai/no-such-model", {"resolution": 512}) is None


def test_passthrough_string_resolution_is_priced_like_the_integer(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setitem(
        litellm.model_cost,
        "fal_ai/fal-ai/keyed-model",
        {
            "litellm_provider": "fal_ai",
            "mode": "image_generation",
            "output_cost_per_image": 0.3,
            "output_cost_per_image_512": 0.25,
            "output_cost_per_image_1536": 0.35,
        },
    )
    assert fal_ai_passthrough_cost("fal-ai/keyed-model", {"resolution": "512"}) == 0.25
    assert fal_ai_passthrough_cost("fal-ai/keyed-model", {"resolution": 512}) == 0.25
    assert fal_ai_passthrough_cost("fal-ai/keyed-model", {"resolution": "1536"}) == 0.35
    assert fal_ai_passthrough_cost("fal-ai/keyed-model", {"resolution": True}) == 0.3
    assert fal_ai_passthrough_cost("fal-ai/keyed-model", {"resolution": 512.0}) == 0.3


@pytest.mark.parametrize(
    ("resolution", "expected"),
    (("768sq", 0.02), ("1k", 0.03), ("1.5k", 0.04), ("2k", 0.05), (None, 0.03)),
)
def test_square_and_fractional_resolutions_charge_their_own_tier_on_every_route(
    monkeypatch: pytest.MonkeyPatch, resolution: str | None, expected: float
) -> None:
    monkeypatch.setitem(
        litellm.model_cost,
        "fal_ai/acme/sized-model",
        {
            "litellm_provider": "fal_ai",
            "mode": "image_generation",
            "output_cost_per_image": 0.03,
            "output_cost_per_image_768": 0.02,
            "output_cost_per_image_1K": 0.03,
            "output_cost_per_image_1.5K": 0.04,
            "output_cost_per_image_2K": 0.05,
        },
    )
    params: Final = {} if resolution is None else {"resolution": resolution}
    images_generations_cost: Final = cost_calculator(
        model="fal_ai/acme/sized-model", image_response=_image_response(), optional_params=params
    )
    assert images_generations_cost == expected
    assert fal_ai_passthrough_cost("acme/sized-model", params) == expected


PIXEL_AREA_MODEL: Final = "synthetic/pixel-area-priced"


PIXEL_AREA_RATES: Final[MappingProxyType[str, float]] = MappingProxyType(
    {"768": 0.01, "1K": 0.02, "1.5K": 0.03, "2K": 0.04, "4K": 0.05}
)
PIXEL_AREA_DEFAULT_RATE: Final[float] = 0.025


@pytest.fixture
def pixel_area_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(litellm, "model_cost", dict(litellm.model_cost))
    litellm.model_cost[f"fal_ai/{PIXEL_AREA_MODEL}"] = {
        "litellm_provider": "fal_ai",
        "mode": "image_generation",
        "output_cost_per_image": PIXEL_AREA_DEFAULT_RATE,
        "provider_specific_entry": {"fal_ai_uses_pixel_area_image_tiers": True},
        **{f"output_cost_per_image_{tier}": rate for tier, rate in PIXEL_AREA_RATES.items()},
    }


@pytest.mark.usefixtures("pixel_area_rows")
@pytest.mark.parametrize(
    ("width", "height", "tier"),
    (
        (512, 512, "768"),
        (768, 768, "768"),
        (784, 784, "1K"),
        (1024, 1024, "1K"),
        (1040, 1040, "1.5K"),
        (2048, 1024, "1.5K"),
        (1536, 1536, "1.5K"),
        (1552, 1552, "2K"),
        (4096, 1024, "2K"),
        (2048, 2048, "2K"),
        (2064, 2064, "4K"),
        (4096, 4096, "4K"),
    ),
)
def test_pixel_area_priced_models_charge_the_tier_covering_the_image_on_every_route(
    width: int, height: int, tier: str
) -> None:
    rate: Final = PIXEL_AREA_RATES[tier]
    image_size: Final = {"width": width, "height": height}
    response: Final = _image_response_with_dimensions(((width, height),))
    assert cost_calculator(model=PIXEL_AREA_MODEL, image_response=response) == rate
    assert (
        cost_calculator(
            model=PIXEL_AREA_MODEL, image_response=_image_response(), optional_params={"image_size": image_size}
        )
        == rate
    )
    assert fal_ai_passthrough_cost(PIXEL_AREA_MODEL, {"image_size": image_size, "num_images": 2}) == 2 * rate


@pytest.mark.usefixtures("pixel_area_rows")
def test_each_image_in_a_pixel_area_priced_response_is_priced_by_its_own_size() -> None:
    sizes: Final = ((768, 768), (1024, 1024), (1536, 1536), (2048, 2048), (4096, 4096))
    assert cost_calculator(model=PIXEL_AREA_MODEL, image_response=_image_response_with_dimensions(sizes)) == pytest.approx(
        sum(PIXEL_AREA_RATES.values())
    )


@pytest.mark.usefixtures("pixel_area_rows")
@pytest.mark.parametrize("body", ({}, {"image_size": "square_hd"}, {"image_size": "auto"}))
def test_pixel_area_priced_passthrough_without_explicit_dimensions_charges_the_1k_tier(body: dict[str, str]) -> None:
    assert fal_ai_passthrough_cost(PIXEL_AREA_MODEL, body) == PIXEL_AREA_RATES["1K"]


@pytest.mark.usefixtures("pixel_area_rows")
def test_pixel_area_priced_passthrough_with_an_unknown_size_charges_the_default_rate() -> None:
    assert fal_ai_passthrough_cost(PIXEL_AREA_MODEL, {"image_size": "unknown"}) == PIXEL_AREA_DEFAULT_RATE


@pytest.mark.usefixtures("pixel_area_rows")
@pytest.mark.parametrize("flags", (None, {}, {"fal_ai_uses_pixel_area_image_tiers": False}))
def test_a_row_that_does_not_opt_in_to_pixel_area_tiers_charges_its_default_rate(
    flags: dict[str, bool] | None,
) -> None:
    litellm.model_cost[f"fal_ai/{PIXEL_AREA_MODEL}"]["provider_specific_entry"] = flags
    large: Final = _image_response_with_dimensions(((4096, 4096),))
    assert cost_calculator(model=PIXEL_AREA_MODEL, image_response=large) == PIXEL_AREA_DEFAULT_RATE
    assert (
        fal_ai_passthrough_cost(PIXEL_AREA_MODEL, {"image_size": {"width": 4096, "height": 4096}})
        == PIXEL_AREA_DEFAULT_RATE
    )


@pytest.mark.usefixtures("pixel_area_rows")
def test_operator_price_replaces_the_pixel_area_tiers() -> None:
    large: Final = _image_response_with_dimensions(((4096, 4096),))
    assert (
        cost_calculator(model=PIXEL_AREA_MODEL, image_response=large, model_info={"output_cost_per_image": 0.5}) == 0.5
    )
    litellm.register_model({f"fal_ai/{PIXEL_AREA_MODEL}": {"litellm_provider": "fal_ai", "output_cost_per_image": 0.7}})
    assert cost_calculator(model=PIXEL_AREA_MODEL, image_response=large) == 0.7
    assert fal_ai_passthrough_cost(PIXEL_AREA_MODEL, {"image_size": {"width": 4096, "height": 4096}}) == 0.7


@pytest.mark.usefixtures("pixel_area_rows")
def test_operator_per_pixel_price_replaces_the_pixel_area_tiers() -> None:
    per_pixel: Final = 1e-7
    litellm.register_model(
        {f"fal_ai/{PIXEL_AREA_MODEL}": {"litellm_provider": "fal_ai", "output_cost_per_pixel": per_pixel}}
    )
    assert cost_calculator(
        model=PIXEL_AREA_MODEL, image_response=_image_response_with_dimensions(((2048, 2048),))
    ) == pytest.approx(per_pixel * 2048 * 2048)
    assert fal_ai_passthrough_cost(
        PIXEL_AREA_MODEL, {"image_size": {"width": 2048, "height": 2048}, "num_images": 2}
    ) == pytest.approx(2 * per_pixel * 2048 * 2048)


@pytest.mark.usefixtures("pixel_area_rows")
def test_deployment_per_pixel_price_replaces_the_pixel_area_tiers() -> None:
    per_pixel: Final = 1e-7
    assert cost_calculator(
        model=PIXEL_AREA_MODEL,
        image_response=_image_response_with_dimensions(((2048, 2048),)),
        model_info={"output_cost_per_pixel": per_pixel},
    ) == pytest.approx(per_pixel * 2048 * 2048)


@pytest.mark.usefixtures("pixel_area_rows")
@pytest.mark.parametrize(
    ("deployment_prices", "expected_2k"),
    [({"input_cost_per_pixel": 1e-9}, PIXEL_AREA_RATES["2K"]), ({"output_cost_per_image_2K": 0.5}, 0.5)],
)
def test_deployment_price_for_another_field_keeps_the_pixel_area_tiers(
    deployment_prices: ModelInfo, expected_2k: float
) -> None:
    sizes: Final = ((2048, 2048), (4096, 4096))
    assert cost_calculator(
        model=PIXEL_AREA_MODEL, image_response=_image_response_with_dimensions(sizes), model_info=deployment_prices
    ) == pytest.approx(expected_2k + PIXEL_AREA_RATES["4K"])


def test_passthrough_cost_is_none_only_when_no_price_applies_to_the_request(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setitem(
        litellm.model_cost,
        "fal_ai/fal-ai/priceless-model",
        {"litellm_provider": "fal_ai", "mode": "image_generation"},
    )
    monkeypatch.setitem(
        litellm.model_cost,
        "fal_ai/fal-ai/keyed-only-model",
        {"litellm_provider": "fal_ai", "mode": "image_generation", "output_cost_per_image_512": 0.02},
    )
    assert fal_ai_passthrough_cost("fal-ai/priceless-model", {}) is None
    assert fal_ai_passthrough_cost("fal-ai/priceless-model", {"resolution": 512}) is None
    assert fal_ai_passthrough_cost("fal-ai/no-such-model", {}) is None
    assert fal_ai_passthrough_cost("fal-ai/keyed-only-model", {}) is None
    assert fal_ai_passthrough_cost("fal-ai/keyed-only-model", {"resolution": 1024}) is None
    assert fal_ai_passthrough_cost("fal-ai/keyed-only-model", {"resolution": "512"}) == 0.02


NANO_BANANA_RESOLUTION_MODELS: Final = ("fal-ai/nano-banana-2", "fal-ai/nano-banana-pro")


@pytest.mark.parametrize("model", NANO_BANANA_RESOLUTION_MODELS)
def test_nano_banana_default_request_charges_the_1k_rate_per_image(model):
    entry: Final = litellm.model_cost[f"fal_ai/{model}"]
    cost: Final = cost_calculator(
        model=f"fal_ai/{model}",
        image_response=_image_response(num_images=2),
        optional_params={"num_images": 2, "aspect_ratio": "1:1"},
    )
    assert cost == 2 * entry["output_cost_per_image"] == 2 * entry["output_cost_per_image_1K"] > 0


@pytest.mark.parametrize("model", NANO_BANANA_RESOLUTION_MODELS)
def test_nano_banana_4k_request_charges_the_4k_rate_above_1k(model):
    one_k: Final = cost_calculator(
        model=f"fal_ai/{model}", image_response=_image_response(), optional_params={"resolution": "1K"}
    )
    four_k: Final = cost_calculator(
        model=f"fal_ai/{model}", image_response=_image_response(), optional_params={"resolution": "4K"}
    )
    assert four_k == litellm.model_cost[f"fal_ai/{model}"]["output_cost_per_image_4K"]
    assert four_k > one_k > 0


@pytest.mark.parametrize("model", NANO_BANANA_RESOLUTION_MODELS)
@pytest.mark.parametrize("resolution", ("1K", "2K", "4K"))
def test_nano_banana_images_generations_and_passthrough_charge_the_same_tier(model, resolution):
    images_generations_cost: Final = cost_calculator(
        model=f"fal_ai/{model}", image_response=_image_response(), optional_params={"resolution": resolution}
    )
    assert images_generations_cost == fal_ai_passthrough_cost(model, {"resolution": resolution}) > 0


def test_nano_banana_2_resolution_tiers_are_monotonic():
    costs: Final = tuple(
        cost_calculator(
            model="fal_ai/fal-ai/nano-banana-2",
            image_response=_image_response(),
            optional_params={"resolution": resolution},
        )
        for resolution in ("0.5K", "1K", "2K", "4K")
    )
    assert costs == tuple(sorted(costs)) and len(set(costs)) == len(costs)


@pytest.mark.parametrize("model", NANO_BANANA_RESOLUTION_MODELS)
def test_nano_banana_unpriced_resolution_falls_back_to_the_default_rate(model):
    cost: Final = cost_calculator(
        model=f"fal_ai/{model}", image_response=_image_response(), optional_params={"resolution": "8K"}
    )
    assert cost == litellm.model_cost[f"fal_ai/{model}"]["output_cost_per_image"] > 0


@pytest.mark.parametrize("model", NANO_BANANA_RESOLUTION_MODELS)
def test_passthrough_num_images_multiplies_the_per_image_rate(model):
    entry: Final = litellm.model_cost[f"fal_ai/{model}"]
    assert fal_ai_passthrough_cost(model, {"num_images": 3}) == 3 * entry["output_cost_per_image"] > 0
    assert (
        fal_ai_passthrough_cost(model, {"resolution": "4K", "num_images": 2})
        == 2 * entry["output_cost_per_image_4K"]
        > 0
    )


@pytest.mark.parametrize("num_images", (None, 0, -2, True, 2.0, "2"))
def test_passthrough_without_a_positive_integer_num_images_charges_one_image(num_images):
    body: Final = {} if num_images is None else {"num_images": num_images}
    assert (
        fal_ai_passthrough_cost("fal-ai/nano-banana-2", body)
        == litellm.model_cost["fal_ai/fal-ai/nano-banana-2"]["output_cost_per_image"]
        > 0
    )


BILLABLE_UNIT_MODELS: Final = ("google/nano-banana-2.1", "google/nano-banana-2.1/edit")


def _image_response_with_headers(headers: dict[str, str], num_images: int = 1) -> ImageResponse:
    response: Final = _image_response(num_images=num_images)
    set_provider_response_headers_in_hidden_params(response, headers)
    return response


@pytest.mark.parametrize("model", BILLABLE_UNIT_MODELS)
def test_reported_billable_units_set_the_cost_over_the_per_image_price(model: str) -> None:
    unit_price: Final = litellm.model_cost[f"fal_ai/{model}"]["output_cost_per_billable_unit"]
    cost: Final = CostCalculatorUtils.route_image_generation_cost_calculator(
        model=model,
        custom_llm_provider="fal_ai",
        completion_response=_image_response_with_headers({FAL_BILLABLE_UNITS_HEADER: "0.062173746"}, num_images=2),
        optional_params={"resolution": "4K", "num_images": 2},
    )
    assert cost == pytest.approx(0.062173746 * unit_price)


@pytest.mark.parametrize("headers", [{}, {FAL_BILLABLE_UNITS_HEADER: "nan"}, {FAL_BILLABLE_UNITS_HEADER: "-1"}])
@pytest.mark.parametrize("model", BILLABLE_UNIT_MODELS)
def test_unusable_billable_units_fall_back_to_the_resolution_price(model: str, headers: dict[str, str]) -> None:
    entry: Final = litellm.model_cost[f"fal_ai/{model}"]
    cost: Final = cost_calculator(
        model=f"fal_ai/{model}",
        image_response=_image_response_with_headers(headers, num_images=2),
        optional_params={"resolution": "2K", "num_images": 2},
    )
    assert cost == 2 * entry["output_cost_per_image_2K"] > 0


def test_billable_units_are_ignored_without_a_unit_price() -> None:
    entry: Final = litellm.model_cost["fal_ai/fal-ai/nano-banana-2"]
    assert "output_cost_per_billable_unit" not in entry
    cost: Final = cost_calculator(
        model="fal_ai/fal-ai/nano-banana-2",
        image_response=_image_response_with_headers({FAL_BILLABLE_UNITS_HEADER: "7"}),
        optional_params={},
    )
    assert cost == entry["output_cost_per_image"]


def test_billable_unit_price_scales_the_reported_units(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(
        litellm.model_cost,
        "fal_ai/fal-ai/megapixel-billed-model",
        {"litellm_provider": "fal_ai", "mode": "image_generation", "output_cost_per_billable_unit": 0.003},
    )
    cost: Final = cost_calculator(
        model="fal_ai/fal-ai/megapixel-billed-model",
        image_response=_image_response_with_headers({FAL_BILLABLE_UNITS_HEADER: "2"}, num_images=2),
    )
    assert cost == pytest.approx(0.006)


def test_deployment_price_overrides_reported_billable_units() -> None:
    cost: Final = cost_calculator(
        model="fal_ai/google/nano-banana-2.1",
        image_response=_image_response_with_headers({FAL_BILLABLE_UNITS_HEADER: "0.5"}, num_images=2),
        model_info={"output_cost_per_image": 0.01},
    )
    assert cost == pytest.approx(0.02)


@pytest.mark.parametrize(
    ("deployment_prices", "headers", "expected"),
    [
        ({"output_cost_per_billable_unit": 2.0}, {FAL_BILLABLE_UNITS_HEADER: "0.5"}, 1.0),
        (
            {"output_cost_per_billable_unit": 2.0, "output_cost_per_image": 0.01},
            {FAL_BILLABLE_UNITS_HEADER: "0.5"},
            1.0,
        ),
        ({"output_cost_per_billable_unit": 2.0, "output_cost_per_image": 0.01}, {}, 0.02),
    ],
)
def test_deployment_unit_price_replaces_the_catalog_unit_price(
    deployment_prices: dict[str, float], headers: dict[str, str], expected: float
) -> None:
    cost: Final = cost_calculator(
        model="fal_ai/google/nano-banana-2.1",
        image_response=_image_response_with_headers(headers, num_images=2),
        model_info=deployment_prices,
    )
    assert cost == pytest.approx(expected)


@pytest.mark.parametrize("model", BILLABLE_UNIT_MODELS)
@pytest.mark.parametrize("body", ({}, {"resolution": "4K", "num_images": 2}))
def test_passthrough_does_not_price_a_submission_billed_by_reported_units(model: str, body: dict[str, object]) -> None:
    assert litellm.model_cost[f"fal_ai/{model}"]["output_cost_per_image"] > 0
    assert fal_ai_passthrough_cost(model, body) is None


_UNIT_ROW: Final = MappingProxyType(
    {"litellm_provider": "fal_ai", "mode": "image_generation", "output_cost_per_billable_unit": 0.03}
)
_FLAT_ROW: Final = MappingProxyType(
    {"litellm_provider": "fal_ai", "mode": "image_generation", "output_cost_per_image": 0.4}
)


@pytest.mark.parametrize(
    ("headers", "expected"),
    [
        ({FAL_BILLABLE_UNITS_HEADER: "20"}, 20 * 0.03),
        ({FAL_BILLABLE_UNITS_HEADER: "1.5"}, 1.5 * 0.03),
        ({FAL_BILLABLE_UNITS_HEADER: "0"}, 0.0),
        ({}, None),
        ({FAL_BILLABLE_UNITS_HEADER: "many"}, None),
        ({FAL_BILLABLE_UNITS_HEADER: "-2"}, None),
        ({FAL_BILLABLE_UNITS_HEADER: "nan"}, None),
    ],
)
@pytest.mark.parametrize("result_path", ["synthetic/unit-app", "synthetic/unit-app/text-to-3d"])
def test_passthrough_result_cost_is_reported_units_times_the_unit_rate(
    monkeypatch: pytest.MonkeyPatch, result_path: str, headers: dict[str, str], expected: float | None
) -> None:
    monkeypatch.setitem(litellm.model_cost, "fal_ai/synthetic/unit-app/text-to-3d", dict(_UNIT_ROW))
    monkeypatch.setitem(litellm.model_cost, "fal_ai/synthetic/unit-app/image-to-3d", dict(_UNIT_ROW))
    assert fal_ai_passthrough_bills_from_result("synthetic/unit-app/text-to-3d") is True
    assert fal_ai_passthrough_result_cost(result_path, headers) == (
        None if expected is None else pytest.approx(expected)
    )


@pytest.mark.parametrize(
    "sibling",
    [dict(_FLAT_ROW), {**_UNIT_ROW, "output_cost_per_billable_unit": 0.05}],
    ids=["sibling-priced-at-submit", "sibling-with-another-unit-rate"],
)
def test_passthrough_does_not_bill_from_the_result_when_the_app_has_no_single_unit_rate(
    monkeypatch: pytest.MonkeyPatch, sibling: dict[str, object]
) -> None:
    monkeypatch.setitem(litellm.model_cost, "fal_ai/synthetic/mixed-app/text-to-3d", dict(_UNIT_ROW))
    monkeypatch.setitem(litellm.model_cost, "fal_ai/synthetic/mixed-app/other", sibling)
    assert fal_ai_passthrough_bills_from_result("synthetic/mixed-app/text-to-3d") is False
    assert fal_ai_passthrough_result_cost("synthetic/mixed-app", {FAL_BILLABLE_UNITS_HEADER: "20"}) is None


def test_passthrough_bills_a_job_at_the_unit_rate_an_operator_registered_when_a_catalog_sibling_differs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(litellm.model_cost, "fal_ai/synthetic/operator-rate-app/v3", dict(_UNIT_ROW))
    monkeypatch.setitem(litellm.model_cost, "fal_ai/synthetic/operator-rate-app/v3/texture", dict(_UNIT_ROW))
    litellm.register_model(
        {
            "fal_ai/synthetic/operator-rate-app/v3": {
                "litellm_provider": "fal_ai",
                "output_cost_per_billable_unit": 0.01,
            }
        },
        persist_across_reloads=False,
    )
    assert fal_ai_passthrough_bills_from_result("synthetic/operator-rate-app/v3") is True
    assert fal_ai_passthrough_result_cost(
        "synthetic/operator-rate-app", {FAL_BILLABLE_UNITS_HEADER: "20"}
    ) == pytest.approx(20 * 0.01)
    assert fal_ai_passthrough_bills_from_result("synthetic/operator-rate-app/v3/texture") is False


def test_passthrough_does_not_bill_from_the_result_when_an_operator_registered_two_unit_rates_for_the_app(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(litellm.model_cost, "fal_ai/synthetic/two-operator-rates/text-to-3d", dict(_UNIT_ROW))
    monkeypatch.setitem(litellm.model_cost, "fal_ai/synthetic/two-operator-rates/image-to-3d", dict(_UNIT_ROW))
    litellm.register_model(
        {
            "fal_ai/synthetic/two-operator-rates/text-to-3d": {"output_cost_per_billable_unit": 0.01},
            "fal_ai/synthetic/two-operator-rates/image-to-3d": {"output_cost_per_billable_unit": 0.02},
        },
        persist_across_reloads=False,
    )
    assert fal_ai_passthrough_bills_from_result("synthetic/two-operator-rates/text-to-3d") is False
    assert fal_ai_passthrough_result_cost("synthetic/two-operator-rates", {FAL_BILLABLE_UNITS_HEADER: "20"}) is None


def test_passthrough_bills_the_flat_price_an_operator_registered_over_a_catalog_unit_rate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(litellm.model_cost, "fal_ai/synthetic/operator-flat-app/text-to-3d", dict(_UNIT_ROW))
    litellm.register_model(
        {"fal_ai/synthetic/operator-flat-app/text-to-3d": {"litellm_provider": "fal_ai", "output_cost_per_image": 0.5}},
        persist_across_reloads=False,
    )
    assert fal_ai_passthrough_cost("synthetic/operator-flat-app/text-to-3d", {}) == 0.5
    assert fal_ai_passthrough_bills_from_result("synthetic/operator-flat-app/text-to-3d") is False
    assert fal_ai_passthrough_result_cost("synthetic/operator-flat-app", {FAL_BILLABLE_UNITS_HEADER: "20"}) is None


def test_passthrough_keeps_the_catalog_unit_rate_when_an_operator_registers_no_price(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(litellm.model_cost, "fal_ai/synthetic/operator-mode-app/text-to-3d", dict(_UNIT_ROW))
    litellm.register_model(
        {"fal_ai/synthetic/operator-mode-app/text-to-3d": {"litellm_provider": "fal_ai", "mode": "image_generation"}},
        persist_across_reloads=False,
    )
    assert fal_ai_passthrough_bills_from_result("synthetic/operator-mode-app/text-to-3d") is True
    assert fal_ai_passthrough_result_cost(
        "synthetic/operator-mode-app", {FAL_BILLABLE_UNITS_HEADER: "20"}
    ) == pytest.approx(20 * 0.03)


def test_passthrough_result_cost_ignores_units_for_a_model_without_a_unit_rate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(litellm.model_cost, "fal_ai/synthetic/flat-priced-3d", dict(_FLAT_ROW))
    assert fal_ai_passthrough_bills_from_result("synthetic/flat-priced-3d") is False
    assert fal_ai_passthrough_bills_from_result("synthetic/not-in-the-cost-map") is False
    assert fal_ai_passthrough_result_cost("synthetic/flat-priced-3d", {FAL_BILLABLE_UNITS_HEADER: "20"}) is None
    assert fal_ai_passthrough_result_cost("synthetic/not-in-the-cost-map", {FAL_BILLABLE_UNITS_HEADER: "20"}) is None


def test_passthrough_keeps_the_catalog_unit_rate_when_an_operator_reprices_one_estimate_of_a_unit_billed_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(
        litellm.model_cost,
        "fal_ai/synthetic/operator-estimate-app/text-to-image",
        {**_UNIT_ROW, "output_cost_per_image_2K": 0.059, "output_cost_per_image_4K": 0.134},
    )
    litellm.register_model(
        {
            "fal_ai/synthetic/operator-estimate-app/text-to-image": {
                "litellm_provider": "fal_ai",
                "output_cost_per_image_4K": 0.2,
            }
        },
        persist_across_reloads=False,
    )
    assert fal_ai_passthrough_bills_from_result("synthetic/operator-estimate-app/text-to-image") is True
    assert fal_ai_passthrough_result_cost(
        "synthetic/operator-estimate-app", {FAL_BILLABLE_UNITS_HEADER: "20"}
    ) == pytest.approx(20 * 0.03)


@pytest.mark.parametrize(
    "partial_price",
    [{"output_cost_per_image_4K": 0.3}, {"output_cost_per_pixel": 1e-8}],
    ids=["one-resolution", "per-pixel"],
)
def test_a_registered_price_that_covers_only_some_requests_keeps_the_catalog_unit_rate(
    monkeypatch: pytest.MonkeyPatch, partial_price: dict[str, float]
) -> None:
    monkeypatch.setitem(litellm.model_cost, "fal_ai/synthetic/operator-partial-app", dict(_UNIT_ROW))
    litellm.register_model(
        {"fal_ai/synthetic/operator-partial-app": {"litellm_provider": "fal_ai", **partial_price}},
        persist_across_reloads=False,
    )
    cost: Final = cost_calculator(
        model="fal_ai/synthetic/operator-partial-app",
        image_response=_image_response_with_headers({FAL_BILLABLE_UNITS_HEADER: "2"}),
        optional_params={},
    )
    assert cost == pytest.approx(2 * 0.03)
    assert fal_ai_passthrough_bills_from_result("synthetic/operator-partial-app") is True
    assert fal_ai_passthrough_result_cost(
        "synthetic/operator-partial-app", {FAL_BILLABLE_UNITS_HEADER: "20"}
    ) == pytest.approx(20 * 0.03)


def test_a_flat_price_registered_for_one_id_leaves_its_unit_billed_siblings_billed_from_the_result(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(
        litellm.model_cost, "fal_ai/synthetic/operator-sibling-app", {**_UNIT_ROW, "output_cost_per_image": 0.06}
    )
    monkeypatch.setitem(litellm.model_cost, "fal_ai/synthetic/operator-sibling-app/edit", dict(_UNIT_ROW))
    litellm.register_model(
        {"fal_ai/synthetic/operator-sibling-app": {"litellm_provider": "fal_ai", "output_cost_per_image": 0.1}},
        persist_across_reloads=False,
    )
    assert fal_ai_passthrough_cost("synthetic/operator-sibling-app", {}) == 0.1
    assert fal_ai_passthrough_bills_from_result("synthetic/operator-sibling-app") is False
    assert fal_ai_passthrough_bills_from_result("synthetic/operator-sibling-app/edit") is True
    assert fal_ai_passthrough_result_cost(
        "synthetic/operator-sibling-app", {FAL_BILLABLE_UNITS_HEADER: "20"}
    ) == pytest.approx(20 * 0.03)
