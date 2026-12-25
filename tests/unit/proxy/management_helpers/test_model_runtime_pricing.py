import copy
from collections.abc import Mapping
from typing import Final

import pytest

import litellm
from litellm.cost.batch.calculator import batch_cost_calculator
from litellm.litellm_core_utils.litellm_logging import deployment_pricing_model_info
from litellm.litellm_core_utils.model_cost_table import publish
from litellm.proxy import proxy_server
from litellm.proxy.management_helpers.model_runtime_pricing import runtime_pricing, with_billed_prices
from litellm.types.utils import PromptTokensDetailsWrapper, Usage

CATALOG_INPUT: Final = 3e-06
CATALOG_OUTPUT: Final = 9e-06
CATALOG_CACHE_READ: Final = 1e-06
OTHER_INPUT: Final = 5e-06
OTHER_OUTPUT: Final = 7e-06


@pytest.fixture
def catalog(monkeypatch: pytest.MonkeyPatch):
    rows: Final = {
        "acme-chat": {
            "litellm_provider": "openai",
            "mode": "chat",
            "input_cost_per_token": CATALOG_INPUT,
            "output_cost_per_token": CATALOG_OUTPUT,
            "cache_read_input_token_cost": CATALOG_CACHE_READ,
        },
        "acme-image": {"litellm_provider": "openai", "mode": "image_generation", "output_cost_per_image": 0.01},
        "acme-batch": {
            "litellm_provider": "openai",
            "mode": "chat",
            "input_cost_per_token": CATALOG_INPUT,
            "output_cost_per_token": CATALOG_OUTPUT,
            "input_cost_per_token_batches": CATALOG_INPUT * 0.8,
            "output_cost_per_token_batches": CATALOG_OUTPUT * 0.7,
        },
        "chatgpt/acme-sub": {"litellm_provider": "chatgpt", "mode": "chat"},
        "acme-sub": {
            "litellm_provider": "openai",
            "mode": "chat",
            "input_cost_per_token": OTHER_INPUT,
            "output_cost_per_token": OTHER_OUTPUT,
        },
        "us.acme-profile": {
            "litellm_provider": "bedrock",
            "mode": "chat",
            "input_cost_per_token": OTHER_INPUT,
            "output_cost_per_token": OTHER_OUTPUT,
        },
        "acme-video": {
            "litellm_provider": "openai",
            "mode": "video_generation",
            "output_cost_per_second": 0.1,
            "input_cost_per_image": 0.04,
        },
        "acme-other": {
            "litellm_provider": "openai",
            "mode": "chat",
            "input_cost_per_token": OTHER_INPUT,
            "output_cost_per_token": OTHER_OUTPUT,
        },
        "acme-ttl": {
            "litellm_provider": "openai",
            "mode": "chat",
            "input_cost_per_token": CATALOG_INPUT,
            "output_cost_per_token": CATALOG_OUTPUT,
            "cache_creation_input_token_cost": CATALOG_INPUT,
            "cache_creation_input_token_cost_batches": CATALOG_INPUT / 2,
            "cache_creation_input_token_cost_above_272k_tokens": CATALOG_INPUT * 2,
            "cache_creation_input_token_cost_above_272k_tokens_batches": CATALOG_INPUT,
            "cache_creation_input_token_cost_above_12hr": CATALOG_INPUT * 2,
            "cache_creation_input_token_cost_above_12hr_batches": CATALOG_INPUT,
            "cache_creation_input_token_cost_above_12hr_above_272k_tokens": CATALOG_INPUT * 4,
            "cache_creation_input_token_cost_above_12hr_above_272k_tokens_batches": CATALOG_INPUT * 2,
        },
    }
    previous: Final = litellm.model_cost
    monkeypatch.setattr(litellm, "model_cost", {**copy.deepcopy(litellm.model_cost), **rows})
    publish(litellm.model_cost)
    yield
    publish(previous)


def _listed(
    litellm_params: Mapping[str, object], model_info: Mapping[str, object], model: str = "openai/acme-chat"
) -> Mapping[str, object]:
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "listed",
                "litellm_params": {"model": model, "api_key": "x", **litellm_params},
                "model_info": dict(model_info),
            }
        ]
    )
    deployment: Final = router.get_model_list(model_name="listed")[0]
    return proxy_server._enrich_model_info_with_litellm_data(
        {**deployment, "model_info": dict(deployment["model_info"])}, llm_router=router
    )


def _sources(row: Mapping[str, object]) -> dict[str, tuple[object, str]]:
    return {
        price["field"]: (price["value"], price["source"])
        for price in row["runtime_pricing"]["prices"]
        if not price["field"].endswith("_batches")
    }


def _batch_sources(row: Mapping[str, object]) -> dict[str, tuple[object, str]]:
    return {
        price["field"]: (price["value"], price["source"])
        for price in row["runtime_pricing"]["prices"]
        if price["field"].endswith("_batches")
    }


def test_a_cost_map_priced_row_lists_the_cost_map_rates_with_their_key(catalog: None) -> None:
    row: Final = _listed({}, {"id": "rp-cost-map"})

    assert _sources(row) == {
        "input_cost_per_token": (CATALOG_INPUT, "cost_map"),
        "output_cost_per_token": (CATALOG_OUTPUT, "cost_map"),
        "cache_read_input_token_cost": (CATALOG_CACHE_READ, "cost_map"),
    }
    pricing: Final = row["runtime_pricing"]
    assert (pricing["billed_from"], pricing["cost_map_key"]) == ("cost_map", "acme-chat")
    assert pricing["request_dependent"] is True
    assert pricing["provider_cost_beats_custom_price"] is True
    assert row["model_info"]["input_cost_per_token"] == CATALOG_INPUT
    assert row["model_info"]["output_cost_per_token"] == CATALOG_OUTPUT


def test_each_price_names_the_place_it_was_set_and_litellm_params_wins_a_conflict(catalog: None) -> None:
    row: Final = _listed(
        {"input_cost_per_token": 0.001},
        {"id": "rp-mixed", "input_cost_per_token": 0.5, "output_cost_per_token": 0.002},
    )

    sources: Final = _sources(row)
    assert sources["input_cost_per_token"] == (0.001, "litellm_params")
    assert sources["output_cost_per_token"] == (0.002, "model_info")
    assert row["runtime_pricing"]["billed_from"] == "deployment"
    assert row["runtime_pricing"]["request_dependent"] is False
    assert row["model_info"]["input_cost_per_token"] == 0.001
    assert row["model_info"]["output_cost_per_token"] == 0.002


def test_model_info_lists_the_registered_deployment_entry_for_a_custom_priced_row(catalog: None) -> None:
    row: Final = _listed({"input_cost_per_token": 0.001}, {"id": "rp-input-only"})

    registered: Final = litellm.model_cost["rp-input-only"]
    sources: Final = _sources(row)
    assert sources["input_cost_per_token"] == (0.001, "litellm_params")
    assert {field: value for field, (value, _) in sources.items()} == {field: registered[field] for field in sources}, (
        "every listed price must be the one in the entry billing reads"
    )
    assert {source for field, (_, source) in sources.items() if field != "input_cost_per_token"} <= {"cost_map"}
    assert row["model_info"]["input_cost_per_token"] == 0.001
    assert row["model_info"].get("output_cost_per_token") == registered.get("output_cost_per_token")


@pytest.mark.parametrize("field", ["cache_read_input_token_cost", "cache_creation_input_token_cost"])
def test_a_deployment_that_sets_only_a_cache_price_lists_the_cost_map_rates_its_calls_bill(
    catalog: None, field: str
) -> None:
    row: Final = _listed({field: 0.005}, {"id": "rp-cache-only"})

    sources: Final = _sources(row)
    assert sources["input_cost_per_token"] == (CATALOG_INPUT, "cost_map")
    assert sources["output_cost_per_token"] == (CATALOG_OUTPUT, "cost_map")
    assert row["model_info"]["input_cost_per_token"] == CATALOG_INPUT
    assert row["model_info"]["output_cost_per_token"] == CATALOG_OUTPUT


def test_a_cache_only_deployment_with_a_base_model_lists_the_input_rate_its_calls_bill(catalog: None) -> None:
    row: Final = _listed({"cache_read_input_token_cost": 0.005}, {"id": "rp-cache-base", "base_model": "acme-other"})
    prompt_tokens: Final = 1000
    billed: Final = litellm.completion_cost(
        completion_response=litellm.ModelResponse(
            model="acme-chat",
            usage=litellm.Usage(prompt_tokens=prompt_tokens, completion_tokens=0, total_tokens=prompt_tokens),
        ),
        model="openai/acme-chat",
        custom_llm_provider="openai",
        custom_pricing=True,
        base_model="acme-other",
        router_model_id="rp-cache-base",
    )

    rate, source = _sources(row)["input_cost_per_token"]
    assert source == "cost_map"
    assert billed == pytest.approx(rate * prompt_tokens)


def test_a_video_deployment_that_sets_only_a_resolution_rate_lists_the_rate_its_videos_bill(catalog: None) -> None:
    from litellm.cost.shared.model_resolution import deployment_model_info
    from litellm.cost.video.calculator import default_video_cost_calculator

    row: Final = _listed({"output_cost_per_second_1080p": 0.25}, {"id": "rp-video-own", "mode": "video_generation"})
    seconds: Final = 4.0
    billed: Final = default_video_cost_calculator(
        model="acme-chat",
        duration_seconds=seconds,
        custom_llm_provider="openai",
        model_info=deployment_model_info(None, True, "rp-video-own"),
        video_resolution="1080p",
    )

    rate, source = _sources(row)["output_cost_per_second_1080p"]
    assert source == "litellm_params"
    assert billed == pytest.approx(rate * seconds)
    assert "input_cost_per_token" not in _sources(row)


def test_a_video_deployment_lists_the_input_image_rate_its_videos_bill_from_the_cost_map(catalog: None) -> None:
    from litellm.cost.shared.model_resolution import deployment_model_info
    from litellm.cost.video.calculator import ProviderVideoGenerationCostCalculator, VideoGenerationCostRequest

    row: Final = _listed({"output_cost_per_second_1080p": 0.25}, {"id": "rp-video-images"}, model="openai/acme-video")
    seconds: Final = 4.0
    images: Final = 3
    billed: Final = ProviderVideoGenerationCostCalculator().calculate(
        VideoGenerationCostRequest(
            model="acme-video",
            custom_llm_provider="openai",
            usage={"duration_seconds": seconds, "video_resolution": "1080p", "billable_input_image_count": images},
            model_info=deployment_model_info(None, True, "rp-video-images"),
        )
    )

    sources: Final = _sources(row)
    video_rate, video_source = sources["output_cost_per_second_1080p"]
    image_rate, image_source = sources["input_cost_per_image"]
    assert (video_source, image_source) == ("litellm_params", "cost_map")
    assert billed == pytest.approx(video_rate * seconds + image_rate * images)


def test_a_price_the_row_listed_as_zero_stays_zero_when_no_rate_bills_it(catalog: None) -> None:
    pricing: Final = runtime_pricing(
        model_id=None, litellm_params={"model": "openai/acme-image"}, model_info={}, find_deployment=None
    )

    listed: Final = with_billed_prices(
        {"output_cost_per_token": 0, "input_cost_per_token": 0.5, "output_cost_per_image": 0.5}, pricing
    )

    assert listed == {"output_cost_per_token": 0, "input_cost_per_token": None, "output_cost_per_image": 0.01}


def test_an_explicit_zero_is_a_custom_price_and_keeps_its_source(catalog: None) -> None:
    row: Final = _listed({"input_cost_per_token": 0}, {"id": "rp-zero", "output_cost_per_token": 0})

    sources: Final = _sources(row)
    assert sources["input_cost_per_token"] == (0, "litellm_params")
    assert sources["output_cost_per_token"] == (0, "model_info")


def test_base_model_picks_the_cost_map_row_and_makes_the_price_request_independent(catalog: None) -> None:
    row: Final = _listed({}, {"id": "rp-base-model", "base_model": "acme-other"})

    assert _sources(row) == {
        "input_cost_per_token": (OTHER_INPUT, "cost_map"),
        "output_cost_per_token": (OTHER_OUTPUT, "cost_map"),
    }
    assert row["runtime_pricing"]["base_model"] == "acme-other"
    assert row["runtime_pricing"]["request_dependent"] is False
    assert row["model_info"]["input_cost_per_token"] == OTHER_INPUT


@pytest.mark.parametrize(("custom_price_overrides", "provider_total_wins"), [(False, True), (True, False)])
def test_provider_total_flag_follows_the_setting_billing_reads(
    catalog: None, monkeypatch: pytest.MonkeyPatch, custom_price_overrides: bool, provider_total_wins: bool
) -> None:
    monkeypatch.setattr(litellm, "custom_pricing_overrides_provider_returned_cost", custom_price_overrides)

    row: Final = _listed({"input_cost_per_token": 0.001, "output_cost_per_token": 0.002}, {"id": "rp-provider-total"})

    assert row["runtime_pricing"]["provider_cost_beats_custom_price"] is provider_total_wins


@pytest.mark.parametrize("custom_price_overrides", [False, True])
def test_provider_total_beats_the_rates_of_a_base_model_under_either_setting(
    catalog: None, monkeypatch: pytest.MonkeyPatch, custom_price_overrides: bool
) -> None:
    monkeypatch.setattr(litellm, "custom_pricing_overrides_provider_returned_cost", custom_price_overrides)

    row: Final = _listed({}, {"id": "rp-base-only", "base_model": "acme-other"})

    assert row["runtime_pricing"]["provider_cost_beats_custom_price"] is True


@pytest.mark.parametrize(
    "litellm_params",
    [{}, {"input_cost_per_token": 0.001}, {"input_cost_per_token": 0.001, "output_cost_per_token": 0.002}],
)
def test_a_row_with_no_batch_rate_lists_the_half_rates_a_batch_bills(
    catalog: None, litellm_params: Mapping[str, object]
) -> None:
    row: Final = _listed(litellm_params, {"id": "rp-batch"})
    usage: Final = Usage(
        prompt_tokens=1000,
        completion_tokens=100,
        total_tokens=1100,
        prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=400),
    )
    billed: Final = sum(
        batch_cost_calculator(
            usage=usage,
            model="acme-chat",
            custom_llm_provider="openai",
            model_info=deployment_pricing_model_info(model_id="rp-batch", deployment_model="openai/acme-chat"),
        )
    )

    batch: Final = _batch_sources(row)
    standard: Final = _sources(row)
    listed: Final = (
        600 * batch["input_cost_per_token_batches"][0]
        + 400 * batch["cache_read_input_token_cost_batches"][0]
        + 100 * batch["output_cost_per_token_batches"][0]
    )

    assert listed == pytest.approx(billed)
    assert billed > 0
    assert {field: source for field, (_, source) in batch.items()} == {
        f"{field}_batches": source for field, (_, source) in standard.items()
    }
    assert row["model_info"]["input_cost_per_token_batches"] == batch["input_cost_per_token_batches"][0]


@pytest.mark.parametrize(
    ("litellm_params", "input_source", "output_source"),
    [
        ({"input_cost_per_token": 0.001}, "litellm_params", "cost_map"),
        ({"output_cost_per_token": 0.002}, "cost_map", "litellm_params"),
        ({"input_cost_per_token_priority": 0.003}, "cost_map", "cost_map"),
    ],
)
def test_a_side_the_row_leaves_unset_lists_the_cost_map_batch_rate_a_batch_bills(
    catalog: None, litellm_params: Mapping[str, object], input_source: str, output_source: str
) -> None:
    row: Final = _listed(litellm_params, {"id": "rp-published-batch"}, model="openai/acme-batch")
    billed: Final = sum(
        batch_cost_calculator(
            usage=Usage(prompt_tokens=1000, completion_tokens=100, total_tokens=1100),
            model="acme-batch",
            custom_llm_provider="openai",
            model_info=deployment_pricing_model_info(
                model_id="rp-published-batch", deployment_model="openai/acme-batch"
            ),
        )
    )

    batch: Final = _batch_sources(row)
    listed: Final = 1000 * batch["input_cost_per_token_batches"][0] + 100 * batch["output_cost_per_token_batches"][0]

    assert listed == pytest.approx(billed)
    assert billed > 0
    assert batch["input_cost_per_token_batches"][1] == input_source
    assert batch["output_cost_per_token_batches"][1] == output_source


def test_a_batch_rate_the_row_sets_is_listed_as_set(catalog: None) -> None:
    row: Final = _listed(
        {"input_cost_per_token": 0.001, "input_cost_per_token_batches": 0.0009, "output_cost_per_token": 0.002},
        {"id": "rp-own-batch"},
    )

    batch: Final = _batch_sources(row)
    assert batch["input_cost_per_token_batches"] == (0.0009, "litellm_params")
    assert "cache_read_input_token_cost_batches" not in batch
    assert batch["output_cost_per_token_batches"] == (0.001, "litellm_params")


@pytest.mark.parametrize(
    ("field", "price", "location"),
    [
        pytest.param("cache_read_input_token_cost", 0.0001, "litellm_params", id="cache-read-price"),
        pytest.param("cache_creation_input_token_cost_above_1hr", 0.002, "litellm_params", id="1-hour-write-price"),
        pytest.param("cache_read_input_token_cost", 0.0001, "model_info", id="cache-read-price-under-model-info"),
    ],
)
def test_the_batch_rate_of_a_cache_price_the_row_sets_is_listed_as_coming_from_that_price(
    catalog: None, field: str, price: float, location: str
) -> None:
    own_price: Final = {field: price}
    row: Final = _listed(
        {"input_cost_per_token": 0.001, **(own_price if location == "litellm_params" else {})},
        {"id": f"rp-own-{field}-{location}", **(own_price if location == "model_info" else {})},
    )

    assert _batch_sources(row)[f"{field}_batches"] == (pytest.approx(price / 2), location)


@pytest.mark.parametrize(
    ("family_batch_field", "listed_field"),
    [
        pytest.param(
            "cache_creation_input_token_cost_batches",
            "cache_creation_input_token_cost_above_12hr_batches",
            id="12-hour-writes-under-a-write-batch-rate",
        ),
        pytest.param(
            "cache_creation_input_token_cost_above_272k_tokens_batches",
            "cache_creation_input_token_cost_above_12hr_above_272k_tokens_batches",
            id="long-context-12-hour-writes-under-a-long-context-write-batch-rate",
        ),
    ],
)
def test_a_cache_price_variant_lists_the_family_batch_rate_the_row_sets_as_coming_from_it(
    catalog: None, family_batch_field: str, listed_field: str
) -> None:
    row: Final = _listed(
        {"input_cost_per_token": 0.001, family_batch_field: 0.0003},
        {"id": f"rp-family-{family_batch_field}"},
        model="openai/acme-ttl",
    )

    assert _batch_sources(row)[listed_field] == (pytest.approx(0.0003), "litellm_params")


def test_a_deployment_with_its_own_price_is_custom_priced_even_when_that_price_resolves_no_billing_row(
    catalog: None,
) -> None:
    unknown: Final = "openai/acme-not-in-the-map"
    cache_only: Final = _listed({"cache_read_input_token_cost": 0.0005}, {"id": "rp-cache-flag"}, model=unknown)
    plain: Final = _listed({}, {"id": "rp-plain-flag"}, model=unknown)

    assert cache_only["runtime_pricing"]["billed_from"] == plain["runtime_pricing"]["billed_from"] == "unresolved"
    assert cache_only["runtime_pricing"]["custom_priced"] is True
    assert plain["runtime_pricing"]["custom_priced"] is False


def test_provider_total_still_beats_a_custom_price_on_a_deployment_with_a_base_model(catalog: None) -> None:
    row: Final = _listed(
        {"input_cost_per_token": 0.001, "output_cost_per_token": 0.002}, {"id": "rp-base", "base_model": "acme-other"}
    )

    assert row["runtime_pricing"]["provider_cost_beats_custom_price"] is True


@pytest.mark.parametrize(
    ("model", "model_info"),
    [
        ("openai/acme-image", {"id": "rp-image"}),
        ("openai/acme-chat", {"id": "rp-video", "mode": "video_generation"}),
    ],
)
def test_provider_total_never_beats_a_custom_price_billing_keeps(
    catalog: None, model: str, model_info: Mapping[str, object]
) -> None:
    row: Final = _listed({"input_cost_per_token": 0.001, "output_cost_per_token": 0.002}, model_info, model=model)

    assert row["runtime_pricing"]["provider_cost_beats_custom_price"] is False


def test_a_row_with_no_cost_map_entry_is_unresolved_and_lists_no_prices(catalog: None) -> None:
    row: Final = _listed({}, {"id": "rp-unknown"}, model="openai/acme-not-in-the-map")

    pricing: Final = row["runtime_pricing"]
    assert (pricing["billed_from"], pricing["cost_map_key"], pricing["prices"]) == ("unresolved", None, ())
    assert row["model_info"].get("input_cost_per_token") is None


def test_declared_ptu_terms_ride_with_the_per_token_prices(catalog: None) -> None:
    row: Final = _listed({}, {"id": "rp-ptu", "ptu_count": 10, "cost_per_ptu_per_hour": 1.5})

    ptu: Final = row["runtime_pricing"]["ptu"]
    assert (ptu["ptu_count"], ptu["cost_per_ptu_per_hour"]) == (10, 1.5)
    assert _sources(row)["input_cost_per_token"] == (CATALOG_INPUT, "cost_map")


def test_a_row_without_ptu_terms_reports_no_ptu(catalog: None) -> None:
    assert _listed({}, {"id": "rp-no-ptu"})["runtime_pricing"]["ptu"] is None


def _token_rates(litellm_params: Mapping[str, object]) -> tuple[str, str | None, dict[str, object]]:
    pricing: Final = runtime_pricing(model_id=None, litellm_params=litellm_params, model_info={}, find_deployment=None)
    return (
        pricing.billed_from,
        pricing.cost_map_key,
        {price.field: price.value for price in pricing.prices if price.field.endswith("_cost_per_token")},
    )


def test_a_subscription_model_lists_the_api_rates_only_when_subscriptions_bill_at_api_rates(
    catalog: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert _token_rates({"model": "chatgpt/acme-sub"}) == ("unresolved", None, {})

    monkeypatch.setattr(litellm, "price_subscriptions_at_api_rates", True)

    assert _token_rates({"model": "chatgpt/acme-sub"}) == (
        "cost_map",
        "acme-sub",
        {"input_cost_per_token": OTHER_INPUT, "output_cost_per_token": OTHER_OUTPUT},
    )


def test_a_bedrock_deployment_lists_the_rates_of_the_inference_profile_it_invokes(catalog: None) -> None:
    arn: Final = "bedrock/arn:aws:bedrock:us-east-1:000000000000:application-inference-profile/acme"

    assert _token_rates({"model": arn}) == ("unresolved", None, {})
    assert _token_rates({"model": arn, "model_id": "us.acme-profile"}) == (
        "cost_map",
        "us.acme-profile",
        {"input_cost_per_token": OTHER_INPUT, "output_cost_per_token": OTHER_OUTPUT},
    )


@pytest.mark.parametrize("mode", [["chat"], {"mode": "chat"}, 5])
@pytest.mark.parametrize(
    ("model", "litellm_params"),
    [("openai/acme-chat", {}), ("openai/acme-video", {"output_cost_per_second": 0.25})],
    ids=["cost-map-chat", "custom-priced-video"],
)
def test_a_model_info_mode_that_is_not_a_string_lists_the_row_like_one_without_a_mode(
    catalog: None, mode: object, model: str, litellm_params: Mapping[str, object]
) -> None:
    odd: Final = _listed(litellm_params, {"id": "rp-odd-mode", "mode": mode}, model)
    plain: Final = _listed(litellm_params, {"id": "rp-odd-mode"}, model)

    assert odd["runtime_pricing"] == plain["runtime_pricing"]


def test_a_cost_map_row_whose_mode_is_not_a_string_lists_like_a_row_without_a_mode(
    catalog: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    plain: Final = _listed({}, {"id": "rp-plain"})["runtime_pricing"]
    monkeypatch.setitem(litellm.model_cost, "acme-chat", {**litellm.model_cost["acme-chat"], "mode": ["chat"]})
    publish(litellm.model_cost)

    assert _listed({}, {"id": "rp-plain"})["runtime_pricing"] == plain
