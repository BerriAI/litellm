import litellm
from litellm import ModelResponse, Usage


def test_legacy_cost_calculator_import_path_prices_like_the_top_level_functions() -> None:
    from litellm.cost_calculator import completion_cost, cost_per_token, response_cost_calculator

    model = "gpt-4o"
    usage = Usage(prompt_tokens=1000, completion_tokens=500, total_tokens=1500)
    response = ModelResponse(model=model, usage=usage)

    prompt_cost, completion_cost_usd = cost_per_token(model=model, prompt_tokens=1000, completion_tokens=500)
    assert (prompt_cost, completion_cost_usd) == litellm.cost_per_token(
        model=model, prompt_tokens=1000, completion_tokens=500
    )
    assert prompt_cost > 0
    assert completion_cost_usd > 0

    total = completion_cost(completion_response=response, model=model)
    assert total == litellm.completion_cost(completion_response=response, model=model)
    assert total == prompt_cost + completion_cost_usd
    assert (
        response_cost_calculator(
            response_object=response,
            model=model,
            custom_llm_provider="openai",
            call_type="completion",
            optional_params={},
        )
        == total
    )
