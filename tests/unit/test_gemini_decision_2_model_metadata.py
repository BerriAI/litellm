from typing import Final, Literal

import pytest

import litellm
from litellm.cost.entry import completion_cost
from litellm.types.decisions import DecisionsResponse, DecisionsUsage

MODEL: Final = "gemini/gemini-decision-2"


@pytest.mark.usefixtures("local_model_cost_map")
@pytest.mark.parametrize("call_type", ("adecisions", "asystemone"))
def test_gemini_decision_2_call_is_billed_from_its_own_cost_map_row(
    call_type: Literal["adecisions", "asystemone"],
) -> None:
    usage: Final = DecisionsUsage(input_tokens=1200, output_tokens=1)
    response: Final = DecisionsResponse(model="gemini-decision-2", answers={}, usage=usage)
    response.set_hidden_params({"custom_llm_provider": "gemini", "provider_response_model": MODEL})
    row: Final = litellm.model_cost[MODEL]

    cost: Final = completion_cost(
        completion_response=response, model=MODEL, custom_llm_provider="gemini", call_type=call_type
    )

    assert row["mode"] == "decisions"
    assert cost > 0
    assert cost == pytest.approx(
        usage.input_tokens * row["input_cost_per_token"] + usage.output_tokens * row["output_cost_per_token"]
    )
