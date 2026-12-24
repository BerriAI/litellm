from typing import Final

import pytest

import litellm
from litellm.cost.shared.rust_routes import (
    rust_azure_assistant_tools_cost,
    rust_guardrail_cost_by_unit,
    rust_image_cost,
    rust_image_tool_token_cost,
    rust_ocr_batch_cost,
    rust_ocr_cost,
    rust_rerank_cost,
    rust_returned_image_cost,
    rust_search_cost,
    rust_session_meter_cost,
    rust_speech_cost,
    rust_token_kind_cost,
    rust_transcription_cost,
    rust_vector_store_search_cost,
    rust_video_cost,
)
from litellm.llms.base_llm.ocr.transformation import OCRResponse, OCRUsageInfo
from litellm.types.utils import Usage


@pytest.fixture(autouse=True)
def _local_cost_map(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LITELLM_LOCAL_MODEL_COST_MAP", "True")
    monkeypatch.setattr(litellm, "model_cost", litellm.get_model_cost_map(url=""))


def test_rerank_bills_search_units_at_the_rows_query_price() -> None:
    query_price: Final = litellm.model_cost["rerank-v3.5"]["input_cost_per_query"]

    assert rust_rerank_cost("rerank-v3.5", "cohere", {"search_units": 3}) == (pytest.approx(3 * query_price), 0.0)


@pytest.mark.parametrize(
    ("model", "search_units"),
    [
        pytest.param("a-reranker-no-row-names", 3, id="unmapped-model"),
        pytest.param("rerank-v3.5", -1, id="negative-count"),
    ],
)
def test_rerank_rust_cannot_price_is_left_to_python(model: str, search_units: int) -> None:
    assert rust_rerank_cost(model, "cohere", {"search_units": search_units}) is None


def test_provider_token_rule_bills_prompt_and_completion_tokens_at_the_rows_prices() -> None:
    row: Final = litellm.model_cost["deepseek/deepseek-chat"]
    usage: Final = Usage(prompt_tokens=1000, completion_tokens=500, total_tokens=1500)

    assert rust_token_kind_cost("tokens", "deepseek/deepseek-chat", "deepseek", usage) == (
        pytest.approx(1000 * row["input_cost_per_token"]),
        pytest.approx(500 * row["output_cost_per_token"]),
    )


def test_speech_bills_prompt_characters_at_the_rows_character_price() -> None:
    character_price: Final = litellm.model_cost["tts-1"]["input_cost_per_character"]

    assert rust_speech_cost("tts-1", "openai", Usage(), 1234, None, None) == (
        pytest.approx(1234 * character_price),
        0.0,
    )


def test_speech_without_a_character_count_is_left_to_python() -> None:
    assert rust_speech_cost("tts-1", "openai", Usage(), None, None, None) is None


def test_transcription_bills_the_billed_seconds_at_the_rows_second_price() -> None:
    second_price: Final = litellm.model_cost["gpt-transcribe"]["input_cost_per_second"]

    assert rust_transcription_cost("gpt-transcribe", "openai", Usage(), False, 60.5, None, None) == (
        pytest.approx(60.5 * second_price),
        0.0,
    )


def test_search_bills_each_query_at_the_rows_query_price() -> None:
    query_price: Final = litellm.model_cost["tavily/search"]["input_cost_per_query"]

    assert rust_search_cost("tavily/search", "tavily", 2, 10) == (pytest.approx(2 * query_price), 0.0)


@pytest.mark.parametrize(("max_results", "tier"), [(10, 0), (25, 0), (26, 1), (500, 1)])
def test_search_bills_the_result_tier_max_results_falls_in(max_results: int, tier: int) -> None:
    tier_price: Final = litellm.model_cost["exa_ai/search"]["tiered_pricing"][tier]["input_cost_per_query"]

    assert rust_search_cost("exa_ai/search", "exa_ai", 2, max_results) == (2 * tier_price, 0.0)


def test_search_below_one_result_is_left_to_python() -> None:
    assert rust_search_cost("firecrawl/search", "firecrawl", 1, 0) is None


@pytest.mark.parametrize("provider", ["parallel_ai", "litellm_proxy"])
def test_search_on_a_provider_priced_from_its_own_usage_is_left_to_python(provider: str) -> None:
    assert rust_search_cost(f"{provider}/search", provider, 1, 10) is None


def test_video_bills_generated_seconds_at_the_rows_second_price() -> None:
    second_price: Final = litellm.model_cost["openai/sora-2"]["output_cost_per_video_per_second"]

    assert rust_video_cost("openai/sora-2", "openai", 8.0, None, 1, 0) == pytest.approx(8 * second_price)


def test_video_count_multiplies_one_videos_cost_on_a_deployment_row() -> None:
    row: Final = {"output_cost_per_second": 0.0825}

    assert rust_video_cost("openai/sora-2", "openai", 7.3, None, 5, 0, row) == 0.0825 * 7.3 * 5


def test_ocr_reads_each_price_from_the_deployment_row_before_the_cost_map() -> None:
    usage_info: Final = OCRUsageInfo(pages_processed=7, pages_processed_annotation=2)
    response: Final = OCRResponse(pages=[], model="mistral-ocr-latest", usage_info=usage_info)
    annotation_price: Final = litellm.model_cost["mistral/mistral-ocr-latest"]["annotation_cost_per_page"]

    assert rust_ocr_cost("mistral-ocr-latest", "mistral", response, {"ocr_cost_per_page": 0.003}) == (
        0.003 * 7 + annotation_price * 2,
        0.0,
    )


def test_ocr_batch_line_reads_the_deployment_rows_batch_price_first() -> None:
    usage_info: Final = OCRUsageInfo(pages_processed=7, pages_processed_annotation=0)
    row: Final = {"ocr_cost_per_page_batches": 0.001, "ocr_cost_per_page": 0.003}

    assert rust_ocr_batch_cost("an-ocr-model-no-row-names", "mistral", usage_info, row) == (0.001 * 7, 0.0)


def test_ocr_on_a_deployment_row_with_a_negative_price_bills_nothing() -> None:
    usage_info: Final = OCRUsageInfo(pages_processed=7)
    response: Final = OCRResponse(pages=[], model="mistral-ocr-latest", usage_info=usage_info)

    assert rust_ocr_cost("mistral-ocr-latest", "mistral", response, {"ocr_cost_per_page": -1.0}) == (0.0, 0.0)


def test_ocr_bills_the_fraction_of_a_credit_and_nothing_for_a_negative_count() -> None:
    row: Final = {"ocr_cost_per_credit": 0.002}
    half: Final = OCRResponse(pages=[], model="an-ocr-model", usage_info=OCRUsageInfo(credits=0.5))
    negative: Final = OCRResponse(pages=[], model="an-ocr-model", usage_info=OCRUsageInfo(credits=-3))

    assert rust_ocr_cost("an-ocr-model-no-row-names", "reducto", half, row) == (0.001, 0.0)
    assert rust_ocr_cost("an-ocr-model-no-row-names", "reducto", negative, row) == (0.0, 0.0)


def test_an_override_row_bills_the_data_residency_uplift_on_a_provider_with_its_own_rule() -> None:
    row: Final = {
        "input_cost_per_token": 1e-6,
        "output_cost_per_token": 2e-6,
        "regional_processing_uplift_multiplier_eu": 1.5,
    }
    usage: Final = Usage(prompt_tokens=100, completion_tokens=50, total_tokens=150)

    assert rust_token_kind_cost("generic_tokens", "qwen-plus", "dashscope", usage, None, "eu", row=row) == (
        pytest.approx(100 * 1e-6 * 1.5),
        pytest.approx(50 * 2e-6 * 1.5),
    )


def test_vector_store_search_bills_one_query_at_the_rows_query_price() -> None:
    query_price: Final = litellm.model_cost["vertex_ai/search_api"]["input_cost_per_query"]

    assert rust_vector_store_search_cost("vertex_ai/search_api", "vertex_ai") == (query_price, 0.0)


def test_azure_assistant_add_ons_bill_storage_computer_use_and_sessions() -> None:
    session_price: Final = litellm.model_cost["azure/container"]["code_interpreter_cost_per_session"]

    cost: Final = rust_azure_assistant_tools_cost("gpt-4o", (1.5, 3.0), (1000, 2000), 2)

    # 0.1 per GB day and 3.0 and 12.0 per 1K computer use tokens are the defaults in litellm.constants
    assert cost == pytest.approx(1.5 * 3.0 * 0.1 + 3.0 + 2 * 12.0 + 2 * session_price)


def test_guardrail_bills_each_priced_counter_and_leaves_an_unpriced_one_unknown() -> None:
    unit_prices: Final = litellm.model_cost["bedrock/guardrails"]["guardrail_cost_per_unit"]

    cost_by_unit: Final = rust_guardrail_cost_by_unit(
        "bedrock/guardrails", {"contentPolicyUnits": 3, "wordPolicyUnits": 5, "unknownUnits": 2}
    )

    assert cost_by_unit == {
        "contentPolicyUnits": 3 * unit_prices["contentPolicyUnits"],
        "wordPolicyUnits": 0.0,
        "unknownUnits": None,
    }


def test_returned_image_is_billed_at_the_deployments_own_image_price() -> None:
    cost: Final = rust_returned_image_cost(
        "a-model-only-the-deployment-prices", "aiml", 3, 0, {"output_cost_per_image": 0.5}
    )

    assert cost == 1.5


def test_dashscope_deployment_bills_billable_input_images_too() -> None:
    cost: Final = rust_returned_image_cost(
        "a-model-only-the-deployment-prices",
        "dashscope",
        3,
        2,
        {"output_cost_per_image": 0.5, "input_cost_per_image": 0.1},
    )

    assert cost == pytest.approx(3 * 0.5 + 2 * 0.1)


@pytest.mark.parametrize(("ratio", "tier"), [("1280:720", "720p"), ("1920:1080", "1080p")])
def test_runwayml_bills_each_returned_image_at_its_resolution_tier(ratio: str, tier: str) -> None:
    tier_prices: Final = litellm.model_cost["runwayml/gen4_image"]["provider_specific_entry"]["runwayml_image"]

    cost: Final = rust_image_cost("gen4_image", "runwayml", {"returned_images": 2, "ratio": ratio})

    assert cost == 2 * tier_prices[f"output_cost_per_image_{tier}"]


def test_session_voice_seconds_bill_at_the_first_named_row_that_lists_a_second_price() -> None:
    second_price: Final = litellm.model_cost["xai/grok-voice-3.0"]["input_cost_per_second"]

    cost: Final = rust_session_meter_cost(
        (None, "a-voice-model-no-row-names", "xai/grok-voice-3.0"), "xai", {"voice": {"secs": 2, "nanos": 500_000_000}}
    )

    assert cost == pytest.approx(2.5 * second_price)


def test_session_on_a_model_no_row_names_is_left_to_python() -> None:
    assert rust_session_meter_cost(("a-voice-model-no-row-names",), "xai", {"voice": {"secs": 2, "nanos": 0}}) is None


def test_image_tool_tokens_bill_each_type_at_its_own_price_on_the_tool_models_row() -> None:
    row: Final = litellm.model_cost["gpt-image-1"]

    assert rust_image_tool_token_cost("gpt-image-1", "openai", 10, 20, 0, 30) == pytest.approx(
        10 * row["input_cost_per_token"]
        + 20 * row["input_cost_per_image_token"]
        + 30 * row["output_cost_per_image_token"]
    )


def test_image_tool_that_reports_no_tokens_is_left_to_python() -> None:
    assert rust_image_tool_token_cost("gpt-image-1", "openai", 0, 0, 0, 0) is None
