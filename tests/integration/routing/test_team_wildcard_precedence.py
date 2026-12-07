"""A team's own wildcard deployment serves that team's keys even when a proxy-wide wildcard of the
same pattern exists, and the proxy-wide one serves every other key (#48490)."""

import uuid
from typing import Final

import pytest
from integration._support.client import Gateway, Scenario

pytestmark: Final = pytest.mark.timeout(120)


def _wildcard(
    scenario: Scenario,
    pattern: str,
    *,
    team_id: str | None,
    order: int | None = None,
    reserved_for: str | None = None,
    only_endpoint: str | None = None,
) -> str:
    identity: Final = f"wildcard-{uuid.uuid4().hex}"
    scenario.gateway.post(
        "/model/new",
        {
            "model_name": pattern,
            "litellm_params": {
                "model": "openai/*",
                "api_key": f"provider-key-{identity}",
                "api_base": f"{scenario.gateway.upstream_url}/v1",
            },
            "model_info": {
                "id": identity,
                **({"team_id": team_id} if team_id is not None else {}),
                **({"wildcard_order": order} if order is not None else {}),
                **(
                    {"enforce_supported_endpoints": True, "supported_endpoints": [only_endpoint]}
                    if only_endpoint is not None
                    else {}
                ),
                **(
                    {
                        "access_windows": [
                            {"start": "00:00", "end": "12:00", "timezone": "UTC", "team_ids": [reserved_for]},
                            {"start": "12:00", "end": "00:00", "timezone": "UTC", "team_ids": [reserved_for]},
                        ]
                    }
                    if reserved_for is not None
                    else {}
                ),
            },
        },
    )
    scenario.cleanups.callback(scenario.delete_model, identity)
    return identity


def _served_by(gateway: Gateway, key: str, model: str) -> str:
    response: Final = gateway.request(
        "POST",
        "/v1/chat/completions",
        {"model": model, "messages": [{"role": "user", "content": "wildcard precedence control"}]},
        key=key,
    )
    assert response.status_code == 200, response.text
    return response.headers["x-litellm-model-id"]


def test_a_teams_wildcard_serves_its_keys_before_a_proxy_wide_wildcard_of_the_same_pattern(gateway: Gateway) -> None:
    with gateway.scenario() as scenario:
        byok_team: Final = scenario.team(models=[])
        other_team: Final = scenario.team(models=[])
        pattern: Final = f"byok-{uuid.uuid4().hex}/*"
        team_wildcard: Final = _wildcard(scenario, pattern, team_id=byok_team)
        shared_wildcard: Final = _wildcard(scenario, pattern, team_id=None)
        model: Final = pattern.replace("*", "gpt-4o-mini")

        served: Final = {
            "byok team key": _served_by(gateway, scenario.key(team_id=byok_team), model),
            "other team key": _served_by(gateway, scenario.key(team_id=other_team), model),
            "key without a team": _served_by(gateway, scenario.key(), model),
        }

        assert served == {
            "byok team key": team_wildcard,
            "other team key": shared_wildcard,
            "key without a team": shared_wildcard,
        }


@pytest.mark.parametrize(
    ("team_order", "shared_order", "shared_serves_the_team"),
    [
        pytest.param(None, None, False, id="no-orders"),
        pytest.param(None, 1, True, id="proxy-wide-order-alone"),
        pytest.param(1, None, False, id="team-order-alone"),
        pytest.param(2, 1, True, id="lower-proxy-wide-order"),
        pytest.param(1, 1, False, id="equal-orders"),
    ],
)
def test_a_proxy_wide_wildcard_serves_a_teams_keys_only_with_a_lower_wildcard_order_than_the_teams(
    gateway: Gateway, team_order: int | None, shared_order: int | None, shared_serves_the_team: bool
) -> None:
    with gateway.scenario() as scenario:
        byok_team: Final = scenario.team(models=[])
        provider: Final = f"byok-{uuid.uuid4().hex}"
        team_wildcard: Final = _wildcard(scenario, f"{provider}/*", team_id=byok_team, order=team_order)
        shared_wildcard: Final = _wildcard(scenario, f"{provider}/google/*", team_id=None, order=shared_order)
        byok_key: Final = scenario.key(team_id=byok_team)

        served: Final = {
            "byok team key, both patterns": _served_by(gateway, byok_key, f"{provider}/google/gpt-4o-mini"),
            "byok team key, team pattern only": _served_by(gateway, byok_key, f"{provider}/openai/gpt-4o-mini"),
            "key without a team": _served_by(gateway, scenario.key(), f"{provider}/google/gpt-4o-mini"),
        }

        assert served == {
            "byok team key, both patterns": shared_wildcard if shared_serves_the_team else team_wildcard,
            "byok team key, team pattern only": team_wildcard,
            "key without a team": shared_wildcard,
        }


@pytest.mark.parametrize("reserved_for_the_team", [False, True])
def test_a_proxy_wide_wildcard_order_serves_a_teams_keys_only_when_its_access_window_admits_the_team(
    gateway: Gateway, reserved_for_the_team: bool
) -> None:
    with gateway.scenario() as scenario:
        byok_team: Final = scenario.team(models=[])
        provider: Final = f"byok-{uuid.uuid4().hex}"
        team_wildcard: Final = _wildcard(scenario, f"{provider}/*", team_id=byok_team)
        shared_wildcard: Final = _wildcard(
            scenario,
            f"{provider}/google/*",
            team_id=None,
            order=1,
            reserved_for=byok_team if reserved_for_the_team else scenario.team(models=[]),
        )

        served: Final = _served_by(gateway, scenario.key(team_id=byok_team), f"{provider}/google/gpt-4o-mini")

        assert served == (shared_wildcard if reserved_for_the_team else team_wildcard)


@pytest.mark.parametrize(
    ("shared_order", "shared_endpoint", "paused_route_serves_the_team"),
    [
        pytest.param(1, "/v1/chat/completions", True, id="lower-order-serving-chat"),
        pytest.param(1, "/v1/embeddings", False, id="lower-order-refusing-chat"),
        pytest.param(None, "/v1/chat/completions", False, id="no-orders"),
    ],
)
def test_a_paused_proxy_wide_wildcard_refuses_a_teams_chat_call_only_when_its_order_and_endpoint_serve_the_call(
    gateway: Gateway, shared_order: int | None, shared_endpoint: str, paused_route_serves_the_team: bool
) -> None:
    with gateway.scenario() as scenario:
        byok_team: Final = scenario.team(models=[])
        provider: Final = f"byok-{uuid.uuid4().hex}"
        team_wildcard: Final = _wildcard(scenario, f"{provider}/*", team_id=byok_team)
        shared_wildcard: Final = _wildcard(
            scenario, f"{provider}/google/*", team_id=None, order=shared_order, only_endpoint=shared_endpoint
        )
        gateway.post("/model/block", {"model_id": shared_wildcard})

        response: Final = gateway.request(
            "POST",
            "/v1/chat/completions",
            {
                "model": f"{provider}/google/gpt-4o-mini",
                "messages": [{"role": "user", "content": "paused wildcard precedence"}],
                "fallbacks": [f"{provider}/openai/gpt-4o-mini"],
            },
            key=scenario.key(team_id=byok_team),
        )

        served: Final = (response.status_code, response.headers.get("x-litellm-model-id"))
        assert served == ((403, None) if paused_route_serves_the_team else (200, team_wildcard)), response.text
