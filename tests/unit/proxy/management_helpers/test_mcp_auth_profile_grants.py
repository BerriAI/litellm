from types import MappingProxyType
from typing import Final

import pytest
from hypothesis import given
from hypothesis import strategies as st

from litellm.proxy.management_helpers.mcp_auth_profile_grants import (
    AmbiguousProfile,
    GrantError,
    MalformedGrants,
    TooManyGrants,
    UnknownProfile,
    UnknownServer,
    UnreachableServer,
    canonicalize_grants,
    describe_grant_error,
    parse_grants,
)
from litellm.types.mcp_server.auth_profile import StaticAuthProfile


@pytest.mark.parametrize("raw", [None, [], [("server", "Build")], {1: "Build"}, {"server": None}, {"server": b"Build"}])
def test_grants_must_be_a_mapping_of_strings(raw: object) -> None:
    assert parse_grants(raw) == MalformedGrants()


def test_no_grants_parse_to_empty() -> None:
    assert parse_grants({}) == {}


def test_grants_are_limited_in_count() -> None:
    allowed: Final = {str(i): "default" for i in range(256)}

    assert parse_grants(MappingProxyType(allowed)) == allowed
    assert parse_grants({**allowed, "extra": "default"}) == TooManyGrants(257)


def test_grants_preserve_server_specific_profile_spelling_and_explicit_default() -> None:
    first: Final = StaticAuthProfile.model_validate({"id": "Build", "auth_type": "basic"})
    second: Final = StaticAuthProfile.model_validate({"id": "BUILD", "auth_type": "basic"})

    assert canonicalize_grants(
        {"s1": "build", "s2": "build", "s3": "DeFaUlT"},
        {"s1": [first], "s2": [second], "s3": []},
        reachable={"s1", "s2", "s3"},
    ) == {"s1": "Build", "s2": "BUILD", "s3": "default"}


def test_parsing_preserves_the_named_grant_before_catalog_resolution() -> None:
    assert parse_grants({"tickets": "bUiLd"}) == {"tickets": "bUiLd"}


@given(
    requested=st.dictionaries(
        st.sampled_from(("tickets", "wiki", "docs")),
        st.sampled_from(("reader", "ReAdEr", "READER", "Default", "DEFAULT")),
        min_size=1,
    )
)
def test_canonical_grants_are_idempotent_and_require_every_server_in_reach(requested: dict[str, str]) -> None:
    names: Final = {"tickets": "Reader", "wiki": "READER", "docs": "reader"}
    catalog: Final = {
        server: [StaticAuthProfile.model_validate({"id": name, "auth_type": "basic"})] for server, name in names.items()
    }
    expected: Final = {
        server: "default" if profile in {"Default", "DEFAULT"} else names[server]
        for server, profile in requested.items()
    }
    assert canonicalize_grants(requested, catalog, reachable=requested.keys()) == expected
    assert canonicalize_grants(expected, catalog, reachable=requested.keys()) == expected
    for missing in requested:
        assert canonicalize_grants(requested, catalog, reachable=requested.keys() - {missing}) == UnreachableServer(
            missing
        )


def test_one_unknown_profile_refuses_the_entire_grant_edit() -> None:
    assert canonicalize_grants(
        {"tickets": "default", "wiki": "Build"}, {"tickets": (), "wiki": ()}, reachable={"tickets", "wiki"}
    ) == UnknownProfile("wiki", "Build")


def test_the_largest_allowed_grant_set_resolves_completely() -> None:
    grants: Final = {str(i): "default" for i in range(256)}
    assert canonicalize_grants(grants, dict.fromkeys(grants, ()), reachable=grants.keys()) == grants


@pytest.mark.parametrize("names", [("Build", "BUILD"), ("BUILD", "Build"), ("Build", "Build")])
def test_a_grant_requires_one_matching_profile_on_its_server(names: tuple[str, str]) -> None:
    profiles: Final = tuple(StaticAuthProfile.model_validate({"id": name, "auth_type": "basic"}) for name in names)

    assert canonicalize_grants({"s1": "BUILD"}, {"s1": profiles}, reachable={"s1"}) == AmbiguousProfile("s1", "BUILD")


def test_default_grant_requires_a_registered_server() -> None:
    assert canonicalize_grants({"unknown": "DEFAULT"}, {}, reachable={"unknown"}) == UnknownServer("unknown")


@pytest.mark.parametrize("requested", ["absent", "\u212aey"])
def test_grants_refuse_an_unknown_or_non_ascii_profile_id(requested: str) -> None:
    profile: Final = StaticAuthProfile.model_validate({"id": "Key", "auth_type": "basic"})

    assert canonicalize_grants({"s1": requested}, {"s1": [profile]}, reachable={"s1"}) == UnknownProfile(
        "s1", requested
    )


def test_reach_is_checked_before_catalog_membership_for_every_server() -> None:
    assert canonicalize_grants({"unknown": "default", "outside": "Build"}, {}, reachable={"unknown"}) == (
        UnreachableServer("outside")
    )


def test_preparsed_grants_still_observe_the_size_limit() -> None:
    grants: Final = {str(i): "default" for i in range(257)}
    assert canonicalize_grants(grants, {}, reachable=frozenset()) == TooManyGrants(257)


def test_the_size_limit_is_checked_before_entry_types() -> None:
    grants: Final = {**{str(i): "default" for i in range(256)}, "extra": None}
    assert parse_grants(grants) == TooManyGrants(257)


def test_profile_refusals_follow_request_order() -> None:
    profile: Final = StaticAuthProfile.model_validate({"id": "Build", "auth_type": "basic"})

    assert canonicalize_grants(
        {"wiki": "Deploy", "tickets": "default"}, {"wiki": [profile]}, reachable={"wiki", "tickets"}
    ) == UnknownProfile("wiki", "Deploy")


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (MalformedGrants(), "mcp_auth_profiles must map each MCP server id to an auth profile id."),
        (TooManyGrants(300), "mcp_auth_profiles can name at most 256 MCP servers."),
        (UnreachableServer("srv-1"), "This key, team or agent cannot reach MCP server 'srv-1'."),
        (UnknownServer("srv-1"), "MCP server 'srv-1' does not exist or defines no auth profiles."),
        (UnknownProfile("srv-1", "Deploy"), "MCP server 'srv-1' does not define auth profile 'Deploy'."),
        (AmbiguousProfile("srv-1", "deploy"), "MCP server 'srv-1' has more than one auth profile matching 'deploy'."),
    ],
)
def test_each_refused_grant_map_has_its_own_message(error: GrantError | MalformedGrants, message: str) -> None:
    assert describe_grant_error(error) == message


def test_a_refused_id_is_quoted_escaped_and_cut_to_64_characters() -> None:
    message: Final = describe_grant_error(UnknownProfile("s" * 500, "p'\n"))

    assert message == "MCP server '" + "s" * 64 + "'... does not define auth profile \"p'\\n\"."
    assert "\n" not in message
