from __future__ import annotations

from typing import Final, cast

import pytest
from _pytest.mark.structures import ParameterSet
from model_launch.launch_models import LAUNCH_MODELS, LaunchModels
from model_launch.legs import CHAT, MESSAGES, RESPONSES_PREVIOUS_ID, KnownBug, anthropic_models, launches


def _params(mark: pytest.MarkDecorator) -> tuple[ParameterSet, ...]:
    values: Final = cast(object, mark.args[1])
    assert isinstance(values, list)
    return tuple(param for param in cast(list[object], values) if isinstance(param, ParameterSet))


def test_every_leg_keeps_the_model_route_id_the_release_line_builds_select() -> None:
    ids: Final = tuple(param.id for param in _params(launches(CHAT)))
    assert ids == tuple(f"{model}-{route}" for model, route in LAUNCH_MODELS.launches())


def test_the_previous_response_id_leg_runs_only_where_responses_are_stored() -> None:
    assert {param.id for param in _params(launches(RESPONSES_PREVIOUS_ID))} == {
        f"{model}-openai" for model, route in LAUNCH_MODELS.launches() if route == "openai"
    }


def test_a_fixed_route_runs_each_selected_model_once_on_that_route() -> None:
    ids: Final = tuple(
        param.id for param in _params(launches(MESSAGES, where=anthropic_models, route="bedrock_converse"))
    )
    claude: Final = dict.fromkeys(model for model, route in LAUNCH_MODELS.launches() if anthropic_models(model, route))
    assert ids == tuple(f"{model}-bedrock_converse" for model in claude)


def test_a_known_bug_explains_only_a_rejection_that_carries_every_phrase_of_its_400() -> None:
    bug: Final = KnownBug(anthropic_models, "the bug", ("bound to a different conversation", "`tools` list"))
    assert bug.explains("Invalid `signature`. The block is bound to a different conversation. The `tools` list differs")
    assert not bug.explains(
        "The block is bound to a different conversation. Content that preceded this block is missing"
    )
    assert not bug.explains("Your credit balance is too low")


def test_a_model_family_comes_from_its_first_party_route() -> None:
    launch_list: Final = LaunchModels.model_validate(
        {
            "models": {
                "a": ["vertex_ai", "bedrock"],
                "g": ["vertex_ai", "gemini"],
                "o": ["openai"],
                "v": ["vertex_ai"],
            },
            "not_launched_here": {},
        }
    )
    assert (launch_list.family("a"), launch_list.family("g"), launch_list.family("o")) == (
        "anthropic",
        "gemini",
        "openai",
    )
    with pytest.raises(ValueError, match="no first-party route"):
        launch_list.family("v")
