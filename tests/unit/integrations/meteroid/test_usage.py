import json
from dataclasses import replace
from typing import Final

import pytest

from litellm.integrations.meteroid.client import ingest_body
from litellm.integrations.meteroid.usage import (
    CustomerIdentities,
    customer_of,
    decimal_text,
    identities_before_call,
    usage_of,
)
from litellm.types.integrations.meteroid import DEFAULT_CUSTOMER_SOURCES
from litellm.types.proxy.auth.customer_hierarchy import CustomerHierarchyAuth
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth
from litellm.types.utils import PromptTokensDetailsWrapper, Usage

LOGGED: Final = {
    "litellm_call_id": "call-1",
    "id": "chatcmpl-1",
    "call_type": "acompletion",
    "model": "test-model-2026-01-01",
    "model_group": "test-model",
    "custom_llm_provider": "openai",
    "status": "success",
    "prompt_tokens": 1200,
    "completion_tokens": 350,
    "response_cost": 0.00001,
    "startTime": 1794999999.123456,
    "endTime": 1795000000.25,
    "end_user": "",
    "messages": [{"role": "user", "content": "SECRET PROMPT"}],
    "response": {"choices": [{"message": {"content": "SECRET ANSWER"}}]},
    "model_parameters": {"user": "acme", "temperature": 0.2},
    "cost_breakdown": {"service_tier": "priority", "input_cost": 0.1},
    "standard_built_in_tools_params": {
        "web_search_options": {"search_context_size": "high", "user_location": "SECRET PLACE"}
    },
    "metadata": {
        "user_api_key_customer_org_alias": "acme",
        "user_api_key_team_id": "team-acme",
        "user_api_key_team_alias": "Acme team",
        "user_api_key_user_id": "jane@acme.example",
        "user_api_key_alias": "acme-prod-key",
        "user_api_key_end_user_id": "end-user-1",
        "user_api_key_hash": "sk-hash",
        "requester_metadata": {"payer": "acme-eu", "note": "SECRET NOTE"},
        "usage_object": {
            "prompt_tokens": 1200,
            "completion_tokens": 350,
            "prompt_tokens_details": {"cached_tokens": 200, "audio_tokens": 100},
            "completion_tokens_details": {"reasoning_tokens": 50},
        },
    },
}


def test_only_the_usage_of_a_call_leaves_the_proxy():
    sent: Final = json.loads(ingest_body([usage_of(LOGGED, "call-1", DEFAULT_CUSTOMER_SOURCES)]))[0]

    assert sent == {
        "litellm_call_id": "call-1",
        "id": "chatcmpl-1",
        "call_type": "acompletion",
        "model": "test-model-2026-01-01",
        "model_group": "test-model",
        "custom_llm_provider": "openai",
        "status": "success",
        "prompt_tokens": 1200,
        "completion_tokens": 350,
        "response_cost": "0.00001",
        "startTime": 1794999999.123456,
        "endTime": 1795000000.25,
        "cost_breakdown": {"service_tier": "priority"},
        "standard_built_in_tools_params": {"web_search_options": {"search_context_size": "high"}},
        "metadata": {
            "user_api_key_customer_org_alias": "acme",
            "user_api_key_team_id": "team-acme",
            "requester_metadata": {"payer": "acme-eu"},
            "usage_object": LOGGED["metadata"]["usage_object"],
        },
    }
    assert "SECRET" not in json.dumps(sent)
    assert "sk-hash" not in json.dumps(sent)


def test_only_the_identities_meteroid_names_the_customer_from_are_sent():
    sent: Final = json.loads(ingest_body([usage_of(LOGGED, "call-1", ("team_alias",))]))[0]

    assert sent["metadata"]["user_api_key_team_alias"] == "Acme team"
    for unused in ("jane@acme.example", "acme-prod-key", "team-acme", "end-user-1"):
        assert unused not in json.dumps(sent)
    assert "end_user" not in sent and "model_parameters" not in sent


def test_by_end_user_every_field_meteroid_reads_it_from_is_sent():
    sent: Final = usage_of(LOGGED, "call-1", ("end_user",))

    assert sent["end_user"] == ""
    assert sent["model_parameters"] == {"user": "acme"}
    assert sent["metadata"]["user_api_key_end_user_id"] == "end-user-1"


def test_the_call_is_sent_under_the_id_it_is_billed_by():
    assert usage_of(LOGGED, "call-1:background", DEFAULT_CUSTOMER_SOURCES)["litellm_call_id"] == "call-1:background"


def test_usage_logged_as_an_object_is_sent_as_json():
    usage: Final = Usage(
        prompt_tokens=8417,
        completion_tokens=11,
        total_tokens=8428,
        prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=0, cache_write_tokens=8414),
    )
    logged: Final = {**LOGGED, "metadata": {"usage_object": usage}}

    sent: Final = json.loads(ingest_body([usage_of(logged, "call-1", DEFAULT_CUSTOMER_SOURCES)]))[0]

    assert sent["metadata"]["usage_object"]["prompt_tokens_details"]["cache_write_tokens"] == 8414


def test_a_malformed_requester_metadata_still_sends_the_call():
    logged: Final = {**LOGGED, "metadata": {**LOGGED["metadata"], "requester_metadata": "not a mapping"}}

    sent: Final = usage_of(logged, "call-1", DEFAULT_CUSTOMER_SOURCES)

    assert "requester_metadata" not in sent["metadata"]
    assert sent["prompt_tokens"] == 1200


@pytest.mark.parametrize(
    ("value", "text"),
    [(0.00001, "0.00001"), (1e-7, "0.0000001"), (2.50, "2.5"), (3.0, "3"), (100.0, "100"), (0.0, "0"), (None, None)],
)
def test_the_reported_cost_is_plain_decimal_text(value: float | None, text: str | None):
    assert decimal_text(value) == text


def test_a_non_finite_cost_is_not_reported():
    assert decimal_text(float("nan")) is None


_NO_ONE: Final = CustomerIdentities(
    customer_org_alias=None,
    customer_member_id=None,
    end_user=None,
    team_id=None,
    team_alias=None,
    user_id=None,
    key_alias=None,
)


@pytest.mark.parametrize(
    ("identities", "expected"),
    [
        (replace(_NO_ONE, customer_org_alias="org", end_user="eu", team_alias="team"), "org"),
        (replace(_NO_ONE, customer_org_alias="  ", end_user="eu", team_alias="team"), "eu"),
        (replace(_NO_ONE, team_alias="team", user_id="user", key_alias="key"), "team"),
        (_NO_ONE, None),
    ],
)
def test_the_customer_is_the_first_configured_identity_the_call_carries(
    identities: CustomerIdentities, expected: str | None
):
    assert customer_of(identities, ("customer_org_alias", "end_user", "team_alias")) == expected


@pytest.mark.parametrize("padded", ["acme ", " acme", "acme\t"])
def test_an_identity_with_surrounding_spaces_names_no_customer(padded: str):
    team: Final = replace(_NO_ONE, team_id=padded, team_alias="acme")

    assert customer_of(team, ("team_id", "team_alias")) is None


def test_by_default_a_team_is_checked_by_its_id_not_its_name():
    team: Final = replace(_NO_ONE, team_id="team-7f3a", team_alias="acme")

    assert customer_of(team, DEFAULT_CUSTOMER_SOURCES) == "team-7f3a"


@pytest.mark.parametrize(
    ("auth", "body_user", "expected"),
    [
        (UserAPIKeyAuth(end_user_id="eu-1"), "bob", "eu-1"),
        (UserAPIKeyAuth(), "bob", "bob"),
        (UserAPIKeyAuth(team_alias="team-a"), None, "team-a"),
        (
            UserAPIKeyAuth(customer_hierarchy=CustomerHierarchyAuth(customer_org_alias="from-key", scopes=())),
            "bob",
            "from-key",
        ),
        (UserAPIKeyAuth(), None, None),
    ],
)
def test_the_check_names_the_customer_from_the_key_and_the_request_s_user(
    auth: UserAPIKeyAuth, body_user: str | None, expected: str | None
):
    sources: Final = ("customer_org_alias", "end_user", "team_alias")

    assert customer_of(identities_before_call(auth, body_user), sources) == expected
