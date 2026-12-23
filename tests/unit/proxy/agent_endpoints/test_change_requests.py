from typing import Final, cast

import pytest
from pydantic import ValidationError

from litellm.proxy.agent_endpoints.change_refusal import Refused
from litellm.proxy.agent_endpoints.change_requests import Actor, Decision, Submit, decide, invalid_field
from litellm.proxy.utils import PrismaClient

_EDIT: Final = {
    "resource_type": "agent",
    "team_id": "team",
    "resource_id": "agent",
    "made_from": 0,
    "change": {"agent_name": "hidden-name"},
}
_GENERIC: Final = "Check this field and try again."


def _refused(**body: object) -> Refused:
    with pytest.raises(ValidationError) as error:
        Submit.model_validate({name: value for name, value in {**_EDIT, **body}.items() if value != "omit"})
    return invalid_field(error.value)


@pytest.mark.parametrize(
    ("body", "field", "message"),
    [
        ({"team_id": " "}, "team_id", "Select a team."),
        ({"team_id": "a\x00"}, "team_id", "Remove the NUL character."),
        ({"team_id": 1}, "team_id", _GENERIC),
        ({"team_id": "omit"}, "team_id", _GENERIC),
        ({"resource_id": ""}, "resource_id", "Select an agent."),
        ({"resource_id": "a\x00"}, "resource_id", "Remove the NUL character."),
        ({"resource_id": "omit"}, "made_from", "Creates have no base version."),
        ({"made_from": "omit"}, "made_from", "Specify the version you reviewed."),
        ({"made_from": None}, "made_from", "Specify the version you reviewed."),
        ({"made_from": -1}, "made_from", _GENERIC),
        ({"made_from": 2_147_483_648}, "made_from", _GENERIC),
        ({"made_from": "1"}, "made_from", _GENERIC),
        ({"resource_type": "mcp_server"}, "resource_type", _GENERIC),
        ({"change": "hidden-change"}, "change", _GENERIC),
        ({"change": "omit"}, "change", _GENERIC),
        ({"hidden-extra": 1}, "hidden-extra", _GENERIC),
    ],
)
def test_a_wrong_request_names_its_field_without_repeating_it(
    body: dict[str, object], field: str, message: str
) -> None:
    assert _refused(**body) == Refused("invalid_field", message, field)


def test_a_body_that_is_not_an_object_names_the_body() -> None:
    with pytest.raises(ValidationError) as error:
        Submit.model_validate_json("[]")
    assert invalid_field(error.value) == Refused("invalid_field", _GENERIC, "body")


@pytest.mark.parametrize("version", [0, 2_147_483_647])
def test_the_base_version_reaches_the_edge_of_what_is_stored(version: int) -> None:
    assert Submit.model_validate({**_EDIT, "made_from": version}).made_from == version


def test_a_request_never_prints_its_change() -> None:
    assert "hidden-name" not in repr(Submit.model_validate(_EDIT))


@pytest.mark.parametrize(
    ("body", "code", "field", "message"),
    [
        ({"deploy": False}, "invalid_note", "note", "Enter a reason for rejection."),
        ({"deploy": False, "note": "  "}, "invalid_note", "note", "Enter a reason for rejection."),
        ({"deploy": True, "note": "n" * 2001}, "invalid_note", "note", "Enter a note of at most 2,000 characters."),
        ({"deploy": True, "note": "a\x00"}, "invalid_note", "note", "Remove the NUL character."),
        ({"deploy": True, "note": 1}, "invalid_note", "note", "Enter a note of at most 2,000 characters."),
        ({"deploy": "yes"}, "invalid_field", "deploy", _GENERIC),
        ({}, "invalid_field", "deploy", _GENERIC),
        ({"deploy": True, "hidden-extra": 1}, "invalid_field", "hidden-extra", _GENERIC),
    ],
)
def test_a_wrong_decision_names_its_field(body: dict[str, object], code: str, field: str, message: str) -> None:
    with pytest.raises(ValidationError) as error:
        Decision.model_validate(body)
    assert invalid_field(error.value) == Refused(code, message, field)


@pytest.mark.parametrize(
    "body", [{"deploy": True}, {"deploy": True, "note": ""}, {"deploy": False, "note": "n" * 2000}]
)
def test_an_approval_needs_no_note_and_a_rejection_takes_a_long_one(body: dict[str, object]) -> None:
    assert Decision.model_validate(body).deploy is body["deploy"]


def test_a_proposal_has_no_note_of_its_own_to_get_wrong() -> None:
    assert _refused(note="x").code == "invalid_field"


@pytest.mark.asyncio
async def test_an_approval_is_refused_before_anything_is_read() -> None:
    answer: Final = await decide(cast(PrismaClient, None), Actor("reviewer", admin=True), "any", Decision(deploy=True))

    assert isinstance(answer, Refused) and answer.code == "approval_unavailable"
