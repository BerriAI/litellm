import uuid
from collections.abc import Iterator, Mapping
from typing import Final

import pytest
from integration._support.client import Gateway, Scenario
from integration._support.mcp_profile_matrix import (
    ALPHA,
    DEFAULT_CREDENTIAL,
    DEFAULT_SECRET,
    DEFAULT_TENANT,
    KINDS,
    RUNTIME_ENTRIES,
    SECRET_MARK,
    CallerKind,
    Carriers,
    Entry,
    Grant,
    Kind,
    ProfileFixture,
    ProfilePeer,
    Rig,
    Seen,
    assert_refused,
    assert_served,
    assert_upstream_saw,
    build_callers,
    observe_rpc,
    profile_fixture,
    profile_peer,
    register_profiled_server,
    run_entry,
    scan_proxy_logs,
    seeded,
    sweep_responses,
    token_refusal,
)
from integration._support.oauth_server import AuthorizationServer, oauth_server
from pydantic import JsonValue

ACCEPT: Final = {"Accept": "application/json, text/event-stream"}


@pytest.fixture(scope="module")
def issuer() -> Iterator[AuthorizationServer]:
    with oauth_server(mint=lambda grant: f"{SECRET_MARK}-token-{uuid.uuid4().hex}") as server:
        yield server


@pytest.fixture(scope="module", autouse=True)
def proxy_logs_stay_clean() -> Iterator[None]:
    yield
    scan_proxy_logs()


def _tags(seen: tuple[Seen, ...]) -> set[str]:
    return {request.credential.tag for request in seen}


def _granted_rig(
    gateway: Gateway,
    scenario: Scenario,
    peer: ProfilePeer,
    selected: ProfileFixture,
    *,
    fields: Mapping[str, JsonValue] | None = None,
) -> Rig:
    alias: Final = "r2" + uuid.uuid4().hex[:8]
    server_id: Final = register_profiled_server(scenario, peer.url, alias, (selected,), fields=fields)
    key, headers = build_callers(scenario, server_id, CallerKind.KEY, Carriers(key=Grant.VALID))
    return Rig(gateway, server_id, alias, peer, key, {**headers})


@pytest.mark.parametrize("kind", KINDS, ids=lambda kind: kind.value)
@pytest.mark.parametrize(
    "entry",
    (Entry.MCP_LIST, Entry.MCP_CALL, Entry.MCP_CATALOG, Entry.REST_LIST, Entry.REST_CALL),
    ids=lambda entry: entry.value,
)
def test_every_profile_kind_reaches_the_upstream_in_its_own_shape_with_nothing_from_the_default(
    gateway: Gateway, issuer: AuthorizationServer, kind: Kind, entry: Entry
) -> None:
    with sweep_responses(gateway), profile_peer() as peer, gateway.scenario() as scenario:
        selected: Final = profile_fixture(kind, ALPHA, issuer)
        rig: Final = _granted_rig(gateway, scenario, peer, selected)
        peer.drain()

        observed: Final = run_entry(rig, entry)
        seen: Final = peer.drain()

        assert_served(observed, seen, selected.accepts, tenant=DEFAULT_TENANT)
        assert all(request.credential != DEFAULT_CREDENTIAL for request in seen)


@pytest.mark.parametrize("kind", KINDS, ids=lambda kind: kind.value)
def test_the_connect_challenge_is_not_raised_for_a_caller_whose_grant_supplies_the_credential(
    gateway: Gateway, issuer: AuthorizationServer, kind: Kind
) -> None:
    with sweep_responses(gateway), profile_peer() as peer, gateway.scenario() as scenario:
        selected: Final = profile_fixture(kind, ALPHA, issuer)
        per_user: Final = {
            "auth_type": "oauth2",
            "oauth2_flow": "authorization_code",
            "issuer": issuer.issuer,
            "authorization_url": issuer.issuer + "/authorize",
            "token_url": issuer.issuer + "/token",
            "registration_url": issuer.issuer + "/register",
            "credentials": {"client_id": seeded("pkce-client"), "client_secret": seeded("pkce-secret")},
        }
        rig: Final = _granted_rig(gateway, scenario, peer, selected, fields=per_user)
        ungranted, _ = build_callers(scenario, rig.server_id, CallerKind.KEY, Carriers())
        peer.drain()
        path: Final = f"/{rig.alias}/mcp"
        listing: Final = {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}

        granted: Final = gateway.client.post(path, headers={**ACCEPT, "x-litellm-api-key": str(rig.key)}, json=listing)
        seen_for_grant: Final = peer.drain()
        control: Final = gateway.client.post(path, headers={**ACCEPT, "x-litellm-api-key": ungranted}, json=listing)
        seen_for_control: Final = peer.drain()

        assert granted.status_code == 200 and not observe_rpc(granted).is_error, granted.text
        assert "www-authenticate" not in granted.headers
        assert_upstream_saw(seen_for_grant, selected.accepts, tenant=DEFAULT_TENANT)
        assert control.status_code == 401 and "www-authenticate" in control.headers, control.text
        assert seen_for_control == ()


@pytest.mark.parametrize("kind", KINDS, ids=lambda kind: kind.value)
def test_a_cached_catalog_is_never_served_across_profiles_or_to_the_default(
    gateway: Gateway, issuer: AuthorizationServer, kind: Kind
) -> None:
    with sweep_responses(gateway), profile_peer() as peer, gateway.scenario() as scenario:
        selected: Final = profile_fixture(kind, ALPHA, issuer)
        granted: Final = _granted_rig(gateway, scenario, peer, selected)
        ungranted_key, _ = build_callers(scenario, granted.server_id, CallerKind.KEY, Carriers())
        ungranted: Final = Rig(gateway, granted.server_id, granted.alias, peer, ungranted_key, {})
        peer.drain()

        def listed_by(rig: Rig) -> tuple[set[str], tuple[Seen, ...]]:
            observed: Final = run_entry(rig, Entry.MCP_LIST) + run_entry(rig, Entry.REST_LIST)
            assert all(not outcome.is_error for outcome in observed), observed
            return {tag for outcome in observed for tag in outcome.tags}, peer.drain()

        first, first_seen = listed_by(granted)
        second, second_seen = listed_by(ungranted)
        refreshed: Final = gateway.request(
            "PUT", "/v1/mcp/server", {"server_id": granted.server_id, "description": "refreshed " + uuid.uuid4().hex}
        )
        assert refreshed.status_code == 202, refreshed.text
        third, third_seen = listed_by(granted)
        fourth, fourth_seen = listed_by(ungranted)

        assert_upstream_saw(first_seen, selected.accepts, tenant=DEFAULT_TENANT)
        assert_upstream_saw(third_seen, selected.accepts, tenant=DEFAULT_TENANT)
        assert_upstream_saw(second_seen, lambda credential: credential == DEFAULT_CREDENTIAL, tenant=DEFAULT_TENANT)
        assert_upstream_saw(fourth_seen, lambda credential: credential == DEFAULT_CREDENTIAL, tenant=DEFAULT_TENANT)
        assert first <= _tags(first_seen) and third <= _tags(third_seen)
        assert second <= {DEFAULT_CREDENTIAL.tag} and fourth <= {DEFAULT_CREDENTIAL.tag}
        assert first.isdisjoint(second) and third.isdisjoint(fourth)


@pytest.mark.parametrize("kind", KINDS, ids=lambda kind: kind.value)
def test_a_rejected_profile_credential_is_retried_only_as_a_refreshed_profile_token_never_the_default(
    gateway: Gateway, issuer: AuthorizationServer, kind: Kind
) -> None:
    with sweep_responses(gateway), profile_peer() as peer, gateway.scenario() as scenario:
        selected: Final = profile_fixture(kind, ALPHA, issuer)
        rig: Final = _granted_rig(gateway, scenario, peer, selected)
        peer.drain()
        issuer.drain()
        first_call: Final = run_entry(rig, Entry.MCP_CALL)
        first_seen: Final = peer.drain()
        assert_served(first_call, first_seen, selected.accepts, tenant=DEFAULT_TENANT)
        peer.rejected |= _tags(first_seen)
        issuer.drain()

        second_call: Final = run_entry(rig, Entry.MCP_CALL)
        seen: Final = peer.drain()
        minted: Final = issuer.token_requests()

        assert seen and all(selected.accepts(request.credential) for request in seen), seen
        assert all(request.credential != DEFAULT_CREDENTIAL for request in seen)
        assert all(request.tenant == DEFAULT_TENANT for request in seen)
        if kind is Kind.OAUTH2_CLIENT_CREDENTIALS:
            assert all(not outcome.is_error for outcome in second_call), second_call
            assert [request["grant_type"] for request in minted] == ["client_credentials"]
            assert len(_tags(seen)) == 2
        else:
            assert all(outcome.is_error for outcome in second_call), second_call
            assert len(_tags(seen)) == 1 and minted == ()
        assert DEFAULT_SECRET not in "".join(outcome.text for outcome in second_call)


@pytest.mark.parametrize("entry", RUNTIME_ENTRIES, ids=lambda entry: entry.value)
def test_a_failed_token_fetch_is_refused_as_an_unavailable_profile(
    gateway: Gateway, issuer: AuthorizationServer, entry: Entry
) -> None:
    with sweep_responses(gateway), profile_peer() as peer, gateway.scenario() as scenario:
        selected: Final = profile_fixture(Kind.OAUTH2_CLIENT_CREDENTIALS, ALPHA, issuer, marked_client_id=False)
        with issuer.lock:
            issuer.clients[str(selected.submitted["client_id"])] = seeded("rotated-at-the-issuer")
        rig: Final = _granted_rig(gateway, scenario, peer, selected)
        peer.drain()

        observed: Final = run_entry(rig, entry)

        assert peer.drain() == ()
        assert_refused(entry, observed, token_refusal(rig.server_id))
