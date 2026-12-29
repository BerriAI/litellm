import json
import os
import time
import uuid
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Final

import jwt
import pytest
import yaml
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.hazmat.primitives.asymmetric.rsa import RSAPrivateKey
from redis import Redis

from tests.integration._support.client import Gateway, Scenario, eventually, gateway_from_environment
from tests.integration._support.process import OwnedState, owned_proxy
from tests.integration._support.wire import Reply, Request, wire_server

pytestmark: Final = pytest.mark.timeout(300)

KEY_ID: Final = "multi-team-listing-signing-key"
TEAM_HEADER: Final = "x-litellm-team-id"
INVALIDATION_CHANNEL: Final = "litellm_proxy.auth_cache_invalidation"


@dataclass(frozen=True, slots=True)
class _Team:
    team_id: str
    alias: str


@dataclass(frozen=True, slots=True)
class _JwtProxy:
    proxy: Gateway
    signing_key: RSAPrivateKey

    def token(self, subject: str, groups: Sequence[str] | None) -> str:
        now: Final = int(time.time())
        return jwt.encode(
            {"sub": subject, "iat": now, "exp": now + 600, **({} if groups is None else {"groups": list(groups)})},
            self.signing_key,
            algorithm="RS256",
            headers={"kid": KEY_ID},
        )

    def listed(
        self,
        token: str,
        *,
        headers: Mapping[str, str] | None = None,
        params: Mapping[str, str] | None = None,
    ) -> frozenset[str]:
        response: Final = self.proxy.request("GET", "/v1/models", key=token, headers=headers, params=params)
        assert response.status_code == 200, response.text
        return frozenset(entry["id"] for entry in response.json()["data"])


@dataclass(frozen=True, slots=True)
class _Rig(_JwtProxy):
    model: str
    first: _Team
    second: _Team
    blocked: _Team
    unknown_team_id: str
    member_of_both: str
    member_of_first: str


def _team_with_alias(scenario: Scenario, team_id: str, model: str) -> _Team:
    alias: Final = f"{team_id}/{model}"
    scenario.team(team_id=team_id, models=[model], model_aliases={alias: model})
    return _Team(team_id, alias)


@contextmanager
def _jwt_proxy(
    base: Gateway, directory: Path, overrides: Mapping[str, str], state: OwnedState | None = None
) -> Iterator[_JwtProxy]:
    signing_key: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    public_jwk: Final = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(signing_key.public_key()))

    def jwks(request: Request) -> Reply:
        assert request.method == "GET", request
        return Reply(body=json.dumps({"keys": [{**public_jwk, "kid": KEY_ID}]}).encode())

    config: Final = yaml.safe_load(Path("tests/integration/proxy_config.yaml").read_text())
    config["general_settings"] = {
        **config["general_settings"],
        "enable_jwt_auth": True,
        "litellm_jwtauth": {
            "user_id_jwt_field": "sub",
            "user_id_upsert": True,
            "team_ids_jwt_field": "groups",
            "fallback_to_db_teams": True,
        },
    }
    path: Final = directory / "jwt_multi_team_listing.yaml"
    path.write_text(yaml.safe_dump(config))
    with (
        wire_server(jwks) as identity_provider,
        owned_proxy(
            base, directory, {"JWT_PUBLIC_KEY_URL": identity_provider.url, **overrides}, config=path, state=state
        ) as proxy,
    ):
        yield _JwtProxy(proxy, signing_key)


@pytest.fixture(scope="module")
def rig(tmp_path_factory: pytest.TempPathFactory) -> Iterator[_Rig]:
    """Team ids sort first, second, blocked, unknown, so a token naming all of them authenticates as `first`."""
    directory: Final = tmp_path_factory.mktemp("jwt-multi-team-listing")
    with (
        gateway_from_environment() as base,
        _jwt_proxy(base, directory, {}) as caller,
        caller.proxy.scenario() as scenario,
    ):
        proxy: Final = caller.proxy
        model: Final = scenario.model()
        prefix: Final = f"listing-{uuid.uuid4().hex[:8]}"
        first: Final = _team_with_alias(scenario, f"{prefix}-1-first", model)
        second: Final = _team_with_alias(scenario, f"{prefix}-2-second", model)
        blocked: Final = _team_with_alias(scenario, f"{prefix}-3-blocked", model)
        proxy.post("/team/block", {"team_id": blocked.team_id})
        member_of_both: Final = scenario.member(first.team_id)
        proxy.post(
            "/team/member_add", {"team_id": second.team_id, "member": {"role": "user", "user_id": member_of_both}}
        )
        yield _Rig(
            proxy=proxy,
            signing_key=caller.signing_key,
            model=model,
            first=first,
            second=second,
            blocked=blocked,
            unknown_team_id=f"{prefix}-4-unknown",
            member_of_both=member_of_both,
            member_of_first=scenario.member(first.team_id),
        )


def test_a_token_naming_two_teams_is_listed_the_aliases_of_both(rig: _Rig) -> None:
    listed: Final = rig.listed(rig.token(rig.member_of_both, [rig.first.team_id, rig.second.team_id]))

    assert {rig.first.alias, rig.second.alias} <= listed, sorted(listed)


def test_a_database_member_of_two_teams_is_listed_the_aliases_of_both_without_a_team_claim(rig: _Rig) -> None:
    listed: Final = rig.listed(rig.token(rig.member_of_both, None))

    assert {rig.first.alias, rig.second.alias} <= listed, sorted(listed)


@pytest.mark.parametrize("names_second", [False, True])
def test_the_team_header_lists_only_the_team_it_names(rig: _Rig, names_second: bool) -> None:
    team, other = (rig.second, rig.first) if names_second else (rig.first, rig.second)

    listed: Final = rig.listed(
        rig.token(rig.member_of_both, [rig.first.team_id, rig.second.team_id]), headers={TEAM_HEADER: team.team_id}
    )

    assert team.alias in listed and other.alias not in listed, sorted(listed)


@pytest.mark.parametrize("names_second", [False, True])
@pytest.mark.parametrize("claims_teams", [True, False])
def test_the_team_id_parameter_never_lists_another_teams_alias(
    rig: _Rig, names_second: bool, claims_teams: bool
) -> None:
    team, other = (rig.second, rig.first) if names_second else (rig.first, rig.second)
    groups: Final = [rig.first.team_id, rig.second.team_id] if claims_teams else None

    listed: Final = rig.listed(rig.token(rig.member_of_both, groups), params={"team_id": team.team_id})

    assert other.alias not in listed, sorted(listed)


def test_a_caller_in_one_team_is_never_listed_another_teams_alias(rig: _Rig) -> None:
    by_claim: Final = rig.listed(rig.token(rig.member_of_first, [rig.first.team_id]))
    by_membership: Final = rig.listed(rig.token(rig.member_of_first, None))

    assert rig.first.alias in by_claim and rig.second.alias not in by_claim, sorted(by_claim)
    assert rig.first.alias in by_membership and rig.second.alias not in by_membership, sorted(by_membership)


def test_a_blocked_or_unknown_team_in_the_token_adds_no_names(rig: _Rig) -> None:
    listed: Final = rig.listed(
        rig.token(
            rig.member_of_both,
            [rig.first.team_id, rig.second.team_id, rig.blocked.team_id, rig.unknown_team_id],
        )
    )

    assert {rig.first.alias, rig.second.alias} <= listed, sorted(listed)
    assert rig.blocked.alias not in listed, sorted(listed)


def test_a_team_created_after_a_token_already_named_it_is_listed_at_once(rig: _Rig) -> None:
    team_id: Final = f"{rig.unknown_team_id}-created-later"
    token: Final = rig.token(rig.member_of_both, [rig.first.team_id, team_id])
    before: Final = rig.listed(token)

    with rig.proxy.scenario() as scenario:
        created: Final = _team_with_alias(scenario, team_id, rig.model)
        after: Final = rig.listed(token)

    assert rig.first.alias in before and created.alias not in before, sorted(before)
    assert {rig.first.alias, created.alias} <= after, sorted(after)


def test_a_team_created_on_another_proxy_is_listed_before_the_remembered_miss_expires(
    gateway: Gateway, tmp_path: Path
) -> None:
    with (
        _jwt_proxy(gateway, tmp_path, {"DEFAULT_IN_MEMORY_TTL": "120"}, OwnedState.SHARED_WITH_WORKER) as caller,
        Redis(host=os.environ["REDIS_HOST"], port=int(os.environ["REDIS_PORT"])) as cache,
        caller.proxy.scenario() as local,
        gateway.scenario() as elsewhere,
    ):
        eventually(lambda: cache.pubsub_numsub(INVALIDATION_CHANNEL)[0][1], lambda count: count >= 2)
        model: Final = local.model()
        prefix: Final = f"listing-{uuid.uuid4().hex[:8]}"
        first: Final = _team_with_alias(local, f"{prefix}-1-first", model)
        later: Final = f"{prefix}-2-later"
        token: Final = caller.token(local.member(first.team_id), [first.team_id, later])
        before: Final = caller.listed(token)

        created: Final = _team_with_alias(elsewhere, later, model)
        after: Final = eventually(lambda: caller.listed(token), lambda listed: created.alias in listed)

    assert first.alias in before and created.alias not in before, sorted(before)
    assert {first.alias, created.alias} <= after, sorted(after)
