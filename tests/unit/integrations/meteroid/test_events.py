from dataclasses import replace

import pytest

from litellm.integrations.meteroid.events import (
    CustomerIdentities,
    LoggedCall,
    customer_of,
    decimal_text,
    events_for,
    identities_before_call,
    identities_of_call,
    token_counts,
)
from litellm.types.integrations.meteroid import DEFAULT_CUSTOMER_SOURCES, MeteroidSettings
from litellm.types.proxy.auth.customer_hierarchy import CustomerHierarchyAuth
from litellm.types.proxy.auth.user_api_key_auth import UserAPIKeyAuth
from litellm.types.utils import PromptTokensDetailsWrapper, Usage

SETTINGS = MeteroidSettings(api_key="k")


def _call(**metadata: object) -> LoggedCall:
    return LoggedCall.model_validate(
        {
            "litellm_call_id": "call-1",
            "model": "test-model-2026-01-01",
            "model_group": "test-model",
            "custom_llm_provider": "openai",
            "prompt_tokens": 1200,
            "completion_tokens": 350,
            "response_cost": 0.00001,
            "startTime": 1794999999.123456,
            "endTime": 1795000000.25,
            "metadata": {
                "user_api_key_customer_org_alias": "acme",
                "usage_object": {
                    "prompt_tokens_details": {"cached_tokens": 200},
                    "completion_tokens_details": {"reasoning_tokens": 50},
                },
                **metadata,
            },
        }
    )


def test_a_call_becomes_one_event_per_token_class_with_tokens():
    events = events_for(_call(), "call-1", SETTINGS)

    assert events == (
        {
            "event_id": "call-1:1794999999123456:input",
            "code": "llm_tokens",
            "customer": "acme",
            "timestamp": "2026-11-18T11:06:40.250000Z",
            "properties": {
                "model": "test-model",
                "provider": "openai",
                "token_class": "input",
                "request_id": "call-1",
                "tokens": "1000",
                "cost_reported": "0.00001",
                "cost_currency": "USD",
            },
        },
        {
            "event_id": "call-1:1794999999123456:output",
            "code": "llm_tokens",
            "customer": "acme",
            "timestamp": "2026-11-18T11:06:40.250000Z",
            "properties": {
                "model": "test-model",
                "provider": "openai",
                "token_class": "output",
                "request_id": "call-1",
                "tokens": "300",
            },
        },
        {
            "event_id": "call-1:1794999999123456:cache_read",
            "code": "llm_tokens",
            "customer": "acme",
            "timestamp": "2026-11-18T11:06:40.250000Z",
            "properties": {
                "model": "test-model",
                "provider": "openai",
                "token_class": "cache_read",
                "request_id": "call-1",
                "tokens": "200",
            },
        },
        {
            "event_id": "call-1:1794999999123456:reasoning",
            "code": "llm_tokens",
            "customer": "acme",
            "timestamp": "2026-11-18T11:06:40.250000Z",
            "properties": {
                "model": "test-model",
                "provider": "openai",
                "token_class": "reasoning",
                "request_id": "call-1",
                "tokens": "50",
            },
        },
    )


def test_two_calls_sharing_a_call_id_get_different_event_ids():
    earlier = events_for(_call(), "call-1", SETTINGS)
    later = events_for(_call().model_copy(update={"startTime": 1795000001.5}), "call-1", SETTINGS)

    assert later[0]["event_id"] == "call-1:1795000001500000:input"
    assert {event["event_id"] for event in earlier}.isdisjoint(event["event_id"] for event in later)


def test_a_call_without_a_start_time_is_keyed_by_its_call_id_alone():
    events = events_for(_call().model_copy(update={"startTime": None}), "call-1", SETTINGS)

    assert events[0]["event_id"] == "call-1:input"


def test_cache_reads_and_writes_are_taken_out_of_input_so_no_token_is_counted_twice():
    call = LoggedCall.model_validate(
        {
            "prompt_tokens": 600,
            "completion_tokens": 50,
            "metadata": {"usage_object": {"cache_read_input_tokens": 300, "cache_creation_input_tokens": 200}},
        }
    )

    counts = token_counts(call)

    assert counts == {"input": 100, "output": 50, "cache_read": 300, "cache_write": 200, "reasoning": 0}
    assert sum(counts.values()) == 650


def test_openai_cache_writes_are_billed_as_cache_write_not_input():
    usage = Usage(
        prompt_tokens=8417,
        completion_tokens=11,
        total_tokens=8428,
        prompt_tokens_details=PromptTokensDetailsWrapper(cached_tokens=0, cache_write_tokens=8414),
    )
    call = LoggedCall.model_validate(
        {"prompt_tokens": 8417, "completion_tokens": 11, "metadata": {"usage_object": usage.model_dump()}}
    )

    assert token_counts(call) == {"input": 3, "output": 11, "cache_read": 0, "cache_write": 8414, "reasoning": 0}


def test_usage_details_larger_than_the_totals_never_bill_negative_tokens():
    call = LoggedCall.model_validate(
        {
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "metadata": {
                "usage_object": {
                    "cache_read_input_tokens": 8,
                    "cache_creation_input_tokens": 8,
                    "completion_tokens_details": {"reasoning_tokens": 9},
                }
            },
        }
    )

    assert token_counts(call) == {"input": 0, "output": 0, "cache_read": 8, "cache_write": 2, "reasoning": 5}


def test_the_requester_payer_is_carried_on_every_event():
    events = events_for(_call(requester_metadata={"payer": "acme-eu"}), "call-1", SETTINGS)

    assert {event["properties"].get("payer") for event in events} == {"acme-eu"}


def test_a_call_naming_no_customer_is_not_billed():
    assert events_for(_call(user_api_key_customer_org_alias=None), "call-1", SETTINGS) == ()


@pytest.mark.parametrize(
    ("value", "text"),
    [(0.00001, "0.00001"), (1e-7, "0.0000001"), (2.50, "2.5"), (3.0, "3"), (100.0, "100"), (0.0, "0"), (None, None)],
)
def test_the_reported_cost_is_plain_decimal_text(value: float | None, text: str | None):
    assert decimal_text(value) == text


def test_a_non_finite_cost_is_not_reported():
    assert decimal_text(float("nan")) is None


_NO_ONE = CustomerIdentities(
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


def test_an_sdk_call_names_its_customer_by_the_request_s_user():
    sdk_call = LoggedCall.model_validate({"end_user": None, "model_parameters": {"user": "acme", "max_tokens": 5}})
    proxied_call = LoggedCall.model_validate({"end_user": "acme", "model_parameters": {"user": "upstream-id"}})

    assert identities_of_call(sdk_call).end_user == identities_of_call(proxied_call).end_user == "acme"


@pytest.mark.parametrize("padded", ["acme ", " acme", "acme\t"])
def test_an_identity_with_surrounding_spaces_names_no_customer(padded: str):
    team = replace(_NO_ONE, team_id=padded, team_alias="acme")

    assert customer_of(team, ("team_id", "team_alias")) is None


def test_by_default_a_team_is_billed_by_its_id_not_its_name():
    team = replace(_NO_ONE, team_id="team-7f3a", team_alias="acme")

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
def test_the_gate_names_the_customer_the_call_s_events_will(
    auth: UserAPIKeyAuth, body_user: str | None, expected: str | None
):
    sources = ("customer_org_alias", "end_user", "team_alias")
    hierarchy = auth.customer_hierarchy
    logged_after = LoggedCall.model_validate(
        {
            "end_user": auth.end_user_id or body_user,
            "metadata": {
                "user_api_key_customer_org_alias": hierarchy.customer_org_alias if hierarchy else None,
                "user_api_key_team_alias": auth.team_alias,
            },
        }
    )

    before = customer_of(identities_before_call(auth, body_user), sources)

    assert before == customer_of(identities_of_call(logged_after), sources) == expected


def test_a_malformed_requester_metadata_still_bills_the_call():
    events = events_for(_call(requester_metadata="not a mapping"), "call-1", SETTINGS)

    assert [event["properties"]["token_class"] for event in events] == ["input", "output", "cache_read", "reasoning"]
    assert all("payer" not in event["properties"] for event in events)
