#### What this tests ####
#    Unit tests for JWT-Auth

import base64
import os
import time

from dotenv import load_dotenv

from litellm._uuid import uuid

load_dotenv()

from collections.abc import Callable
from datetime import datetime, timedelta
from typing import Final

import httpx
import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

from litellm.caching.caching import DualCache
from litellm.models.end_user import LiteLLM_EndUserTable
from litellm.models.team_membership import LiteLLM_TeamMembership
from litellm.proxy._types import (
    JWTIssuerConfig,
    JWTLiteLLMRoleMap,
    LiteLLM_JWTAuth,
    LiteLLM_OrganizationTable,
    LiteLLM_TeamTable,
    LiteLLM_UserTable,
)
from litellm.proxy.auth import core
from litellm.proxy.auth import jwt as proxy_jwt
from litellm.proxy.auth.host.facts import EndUserRow
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.rust_bridge._rust import RustAuthSettings, RustIdentity
from litellm.types.proxy.agent_identity import ManagedAgentContext
from litellm.types.proxy.auth.user_roles import LitellmUserRoles

public_key = {
    "kty": "RSA",
    "e": "AQAB",
    "n": "qIgOQfEVrrErJC0E7gsHXi6rs_V0nyFY5qPFui2-tv0o4CwpwDzgfBtLO7o_wLiguq0lnu54sMT2eLNoRiiPuLvv6bg7Iy1H9yc5_4Jf5oYEOrqN5o9ZBOoYp1q68Pv0oNJYyZdGu5ZJfd7V4y953vB2XfEKgXCsAkhVhlvIUMiDNKWoMDWsyb2xela5tRURZ2mJAXcHfSC_sYdZxIA2YYrIHfoevq_vTlaz0qVSe_uOKjEpgOAS08UUrgda4CQL11nzICiIQzc6qmjIQt2cjzB2D_9zb4BYndzEtfl0kwAT0z_I85S3mkwTqHU-1BvKe_4MG4VG3dAAeffLPXJyXQ",
    "alg": "RS256",
}


def test_load_config_with_custom_role_names():
    config = {"general_settings": {"litellm_proxy_roles": {"admin_jwt_scope": "litellm-proxy-admin"}}}
    proxy_roles = LiteLLM_JWTAuth(**config.get("general_settings", {}).get("litellm_proxy_roles", {}))

    print(f"proxy_roles: {proxy_roles}")

    assert proxy_roles.admin_jwt_scope == "litellm-proxy-admin"


# test_load_config_with_custom_role_names()


@pytest.fixture
def prisma_client():
    from litellm.proxy.proxy_cli import append_query_params
    from litellm.proxy.utils import PrismaClient, ProxyLogging

    proxy_logging_obj = ProxyLogging(user_api_key_cache=UserApiKeyCache())

    ### add connection pool + pool timeout args
    params = {"connection_limit": 100, "pool_timeout": 60}
    database_url = os.getenv("DATABASE_URL")
    modified_url = append_query_params(database_url, params)
    os.environ["DATABASE_URL"] = modified_url

    # Assuming PrismaClient is a class that needs to be instantiated
    prisma_client = PrismaClient(database_url=os.environ["DATABASE_URL"], proxy_logging_obj=proxy_logging_obj)

    return prisma_client


@pytest.fixture
def team_token_tuple():
    import json

    import jwt
    from cryptography.hazmat.backends import default_backend
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa

    # Generate a private / public key pair using RSA algorithm
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048, backend=default_backend())
    # Get private key in PEM format
    private_key = key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )

    # Get public key in PEM format
    public_key = key.public_key().public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )

    public_key_obj = serialization.load_pem_public_key(public_key, backend=default_backend())

    # Convert RSA public key object to JWK (JSON Web Key)
    public_jwk = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(public_key_obj))

    # VALID TOKEN
    ## GENERATE A TOKEN
    # Assuming the current time is in UTC
    expiration_time = int((datetime.now() + timedelta(minutes=10)).timestamp())

    team_id = f"team123_{uuid.uuid4()}"
    payload = {
        "sub": "user123",
        "exp": expiration_time,  # set the token to expire in 10 minutes
        "scope": "litellm_team",
        "client_id": team_id,
        "aud": None,
    }

    # Generate the JWT token
    # But before, you should convert bytes to string
    private_key_str = private_key.decode("utf-8")

    ## team token
    token = jwt.encode(payload, private_key_str, algorithm="RS256")

    return team_id, token, public_jwk


import pytest


@pytest.fixture
def public_jwt_key():
    import json

    import jwt
    from cryptography.hazmat.backends import default_backend
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa

    # Generate a private / public key pair using RSA algorithm
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048, backend=default_backend())
    # Get private key in PEM format
    private_key = key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )

    # Get public key in PEM format
    public_key = key.public_key().public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )

    public_key_obj = serialization.load_pem_public_key(public_key, backend=default_backend())

    # Convert RSA public key object to JWK (JSON Web Key)
    public_jwk = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(public_key_obj))

    return {"private_key": private_key, "public_jwk": public_jwk}


async def mock_user_object(*args, **kwargs):
    print(f"Args: {args}")
    print(f"kwargs: {kwargs}")
    assert kwargs["user_id_upsert"] is True
    # Return a mock user object
    user_id = kwargs.get("user_id")
    user_email = kwargs.get("user_email")
    return LiteLLM_UserTable(spend=0, user_id=user_id, max_budget=None, user_email=user_email)


def _base64url_encode_bytes(value: bytes) -> str:
    return base64.urlsafe_b64encode(value).rstrip(b"=").decode()


def _base64url_encode_int(value: int) -> str:
    value_bytes = value.to_bytes((value.bit_length() + 7) // 8, "big")
    return _base64url_encode_bytes(value=value_bytes)


def _get_rsa_key_and_jwk(kid: str):
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    public_numbers = private_key.public_key().public_numbers()
    jwk = {
        "kty": "RSA",
        "n": _base64url_encode_int(value=public_numbers.n),
        "e": _base64url_encode_int(value=public_numbers.e),
        "kid": kid,
        "alg": "RS256",
        "use": "sig",
    }
    return private_key, jwk


def _encode_rsa_jwt(
    private_key,
    issuer: str,
    audience: str,
    kid: str,
    extra_claims: dict | None = None,
) -> str:
    private_key_pem = private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    current_time = int(time.time())
    claims = {
        "sub": "test-subject",
        "iss": issuer,
        "aud": audience,
        "iat": current_time,
        "exp": current_time + 300,
    }
    if extra_claims:
        claims.update(extra_claims)

    return jwt.encode(
        claims,
        private_key_pem,
        algorithm="RS256",
        headers={"kid": kid},
    )


def test_multi_issuer_jwt_requires_audience_unless_explicitly_disabled(
    monkeypatch,
):
    monkeypatch.delenv("JWT_AUDIENCE", raising=False)
    monkeypatch.delenv("JWT_PUBLIC_KEY_URL", raising=False)

    issuer = "https://issuer.example.com"
    jwks_url = f"{issuer}/keys"

    with pytest.raises(Exception, match="must configure audience or set") as exc:
        LiteLLM_JWTAuth(
            issuers=[
                {
                    "issuer": issuer,
                    "jwks_url": jwks_url,
                }
            ]
        )

    assert "must configure audience" in str(exc.value)


def test_jwt_user_takes_its_role_and_limits_from_its_user_row(
    jwt_identity: Callable[..., RustIdentity.Jwt],
) -> None:
    user: Final = LiteLLM_UserTable(user_id="u", user_role="internal_user", tpm_limit=5)

    token: Final = proxy_jwt.auth_from_result(proxy_jwt.jwt_result(jwt_identity(user=user), "jwt"))

    assert (token.user_role, token.user_tpm_limit, token.user_email) == (
        LitellmUserRoles.INTERNAL_USER,
        5,
        "u@example.com",
    )


@pytest.mark.parametrize(("is_proxy_admin", "expected"), [(False, 2), (True, None)])
def test_jwt_user_carries_its_parallel_request_cap_unless_it_is_a_proxy_admin(
    jwt_identity: Callable[..., RustIdentity.Jwt], is_proxy_admin: bool, expected: int | None
) -> None:
    user: Final = LiteLLM_UserTable(user_id="u", user_role="internal_user", max_parallel_requests=2)

    token: Final = proxy_jwt.auth_from_result(
        proxy_jwt.jwt_result(jwt_identity(user=user, is_proxy_admin=is_proxy_admin), "jwt")
    )

    assert token.user_max_parallel_requests == expected


def test_jwt_result_carries_every_row_the_identity_names(
    jwt_identity: Callable[..., RustIdentity.Jwt],
) -> None:
    team: Final = LiteLLM_TeamTable(team_id="t2", models=["gpt-b"], tpm_limit=9)
    membership: Final = LiteLLM_TeamMembership(user_id="u", team_id="t2")
    org: Final = LiteLLM_OrganizationTable(
        organization_id="o1", budget_id="b", models=[], created_by="x", updated_by="x"
    )
    end_user: Final = LiteLLM_EndUserTable(user_id="eu", blocked=False)

    result: Final = proxy_jwt.jwt_result(
        jwt_identity(
            team_id="t2",
            org_id="o1",
            end_user_id="eu",
            team=team,
            membership=membership,
            org=org,
            end_user=EndUserRow(end_user_id="eu", end_user=end_user, params={}),
        ),
        "jwt",
    )

    assert (
        result["token"],
        result["team_object"],
        result.get("team_membership"),
        result["org_object"],
        result["end_user_object"],
    ) == ("jwt", team, membership, org, end_user)
    assert proxy_jwt.auth_from_result(result).team_tpm_limit == 9


def test_only_direct_jwt_admission_proves_the_calling_agent(jwt_identity: Callable[..., RustIdentity.Jwt]) -> None:
    from litellm.proxy.memory.scoped import has_identity

    token: Final = proxy_jwt.auth_from_result(proxy_jwt.jwt_result(jwt_identity(agent_id="a"), "jwt"))
    assert has_identity(token)
    assert not has_identity(type(token).model_validate({**token.model_dump(), "jwt_agent_id": "a"}))
    assert not has_identity(token.model_copy(update={"agent_id": "b"}))


def test_delegated_managed_agent_carries_its_one_shot_proof(
    jwt_identity: Callable[..., RustIdentity.Jwt],
) -> None:
    managed: Final = ManagedAgentContext(agent_id="a", mode="delegated", user_id="u")

    token: Final = proxy_jwt.auth_from_result(
        proxy_jwt.jwt_result(jwt_identity(agent_id="a", managed_agent=managed), "jwt")
    )

    assert token.managed_agent_context == managed
    assert token._managed_delegation_verified is True  # pyright: ignore[reportPrivateUsage]  # the proof is private
    assert token.user_role == LitellmUserRoles.INTERNAL_USER


def test_claim_reading_maps_each_configured_claim() -> None:
    reading: Final = proxy_jwt.ClaimReading(
        LiteLLM_JWTAuth(
            user_id_jwt_field="sub",
            user_email_jwt_field="email",
            team_ids_jwt_field="groups",
            roles_jwt_field="roles",
            jwt_litellm_role_map=[JWTLiteLLMRoleMap(jwt_role="admin-*", litellm_role=LitellmUserRoles.PROXY_ADMIN)],
            user_allowed_email_domain="example.com",
        )
    )
    token: Final[dict[str, object]] = {
        "sub": "user-1",
        "email": "dev@example.com",
        "groups": ["g1", "g2"],
        "roles": ["reader", "admin-eu"],
    }

    assert reading.get_user_id(token, default_value=None) == "user-1"
    assert reading.get_user_email(token, default_value=None) == "dev@example.com"
    assert reading.get_team_ids_from_jwt(token) == ["g1", "g2"]
    assert reading.get_all_jwt_team_ids(token) == ["g1", "g2"]
    assert reading.map_jwt_role_to_litellm_role(token) == LitellmUserRoles.PROXY_ADMIN
    assert reading.map_jwt_role_to_litellm_role({**token, "roles": ["reader"]}) is None
    assert reading.get_user_id({}, default_value="fallback") == "fallback"
    assert reading.get_user_email({}, default_value="fallback@example.com") == "fallback@example.com"
    assert reading.is_allowed_domain("dev@example.com") is True
    assert reading.is_allowed_domain("dev@elsewhere.com") is False


def test_a_token_presents_the_claims_it_carries_and_no_others() -> None:
    signing_key: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    claims: Final[dict[str, object]] = {"sub": "user-1", "exp": 4102444800}
    token: Final = jwt.encode(claims, signing_key, algorithm="RS256")

    assert proxy_jwt.is_jwt(token) is True
    assert proxy_jwt.unverified_claims(token) == claims
    assert proxy_jwt.presents_claims(token, claims) is True
    assert proxy_jwt.presents_claims(token, {**claims, "sub": "user-2"}) is False


_JWKS_URL: Final = "https://idp.example/jwks"
_ISSUER: Final = "https://idp.example"
_SIGNING_KEY: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)


class _Jwks:
    async def get(self, url: str, params: object = None, headers: object = None) -> httpx.Response:
        key: Final = jwt.algorithms.RSAAlgorithm.to_jwk(_SIGNING_KEY.public_key(), as_dict=True)
        return httpx.Response(200, json={"keys": [{**key, "kid": "k1"}]}, request=httpx.Request("GET", url))


def _signed(claims: dict[str, object], key: rsa.RSAPrivateKey = _SIGNING_KEY) -> str:
    return jwt.encode(
        {"exp": int(time.time()) + 600, "iss": _ISSUER, **claims}, key, algorithm="RS256", headers={"kid": "k1"}
    )


@pytest.fixture
def jwt_settings(monkeypatch: pytest.MonkeyPatch) -> RustAuthSettings:
    import litellm.proxy.proxy_server as proxy_server

    monkeypatch.setenv("JWT_PUBLIC_KEY_URL", _JWKS_URL)
    monkeypatch.setenv("JWT_ISSUER", _ISSUER)
    monkeypatch.setattr(proxy_server, "jwt_http_handler", _Jwks())
    monkeypatch.setattr(proxy_server, "user_api_key_cache", UserApiKeyCache())
    return RustAuthSettings(
        {"enable_jwt_auth": True}, LiteLLM_JWTAuth(), core.HostFacts(master_key=None, premium=True, has_db=False)
    )


@pytest.mark.asyncio
async def test_verify_returns_the_claims_of_a_token_the_jwks_signed(jwt_settings: RustAuthSettings) -> None:
    verified: Final = await proxy_jwt.verify(jwt_settings, _signed({"sub": "user-1"}))

    assert verified["sub"] == "user-1"


@pytest.mark.asyncio
async def test_verify_refuses_a_token_another_key_signed(jwt_settings: RustAuthSettings) -> None:
    forged: Final = _signed({"sub": "user-1"}, rsa.generate_private_key(public_exponent=65537, key_size=2048))

    with pytest.raises(Exception, match="Validation fails"):
        _ = await proxy_jwt.verify(jwt_settings, forged)


@pytest.mark.asyncio
async def test_an_assertion_for_another_audience_is_rejected_not_raised(jwt_settings: RustAuthSettings) -> None:
    rejected: Final = await proxy_jwt.verify_assertion(
        jwt_settings, _signed({"sub": "user-1", "aud": "other-app"}), ["litellm"], ["sub"]
    )
    accepted: Final = await proxy_jwt.verify_assertion(
        jwt_settings, _signed({"sub": "user-1", "aud": "litellm"}), ["litellm"], ["sub"]
    )

    assert isinstance(rejected, proxy_jwt.AssertionRejection)
    assert not isinstance(accepted, proxy_jwt.AssertionRejection)
    assert accepted["sub"] == "user-1"


def _spiffe_settings(spiffe_trust_domain: str | None) -> RustAuthSettings:
    trust_domain: Final = {} if spiffe_trust_domain is None else {"spiffe_trust_domain": spiffe_trust_domain}
    issuer: Final = JWTIssuerConfig(issuer=_ISSUER, jwks_url=_JWKS_URL, audience="litellm", **trust_domain)
    return RustAuthSettings(
        {"enable_jwt_auth": True},
        LiteLLM_JWTAuth(issuers=[issuer]),
        core.HostFacts(master_key=None, premium=True, has_db=False),
    )


@pytest.mark.asyncio
async def test_a_spiffe_issuer_verifies_a_jwt_svid_for_a_workload_in_its_trust_domain(
    jwt_settings: RustAuthSettings,
) -> None:
    svid: Final = _signed({"sub": "spiffe://poc.example/agents/research-bot", "aud": "litellm"})

    verified: Final = await proxy_jwt.verify(_spiffe_settings("poc.example"), svid)

    assert verified["sub"] == "spiffe://poc.example/agents/research-bot"


@pytest.mark.asyncio
async def test_a_spiffe_issuer_refuses_a_workload_from_another_trust_domain(jwt_settings: RustAuthSettings) -> None:
    svid: Final = _signed({"sub": "spiffe://partner.example/agents/research-bot", "aud": "litellm"})

    accepted_without_trust_domain: Final = await proxy_jwt.verify(_spiffe_settings(None), svid)
    with pytest.raises(Exception, match="not in the issuer's SPIFFE trust domain"):
        _ = await proxy_jwt.verify(_spiffe_settings("poc.example"), svid)

    assert accepted_without_trust_domain["sub"] == "spiffe://partner.example/agents/research-bot"


_ENV_JWKS_URL: Final = "https://env.example/jwks"
_ENV_SIGNING_KEY: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048)
_ENVIRONMENT_JWT_SETTINGS: Final = {"JWT_PUBLIC_KEY_URL": _ENV_JWKS_URL, "JWT_AUDIENCE": "env-app"}


class _JwksByUrl:
    async def get(self, url: str, params: object = None, headers: object = None) -> httpx.Response:
        signer: Final = {_JWKS_URL: _SIGNING_KEY, _ENV_JWKS_URL: _ENV_SIGNING_KEY}[url]
        key: Final = jwt.algorithms.RSAAlgorithm.to_jwk(signer.public_key(), as_dict=True)
        return httpx.Response(200, json={"keys": [{**key, "kid": "k1"}]}, request=httpx.Request("GET", url))


@pytest.fixture(params=[{}, _ENVIRONMENT_JWT_SETTINGS], ids=["without_environment", "with_environment"])
def config_jwt_settings(monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest) -> RustAuthSettings:
    import litellm.proxy.proxy_server as proxy_server

    for name in ("JWT_PUBLIC_KEY_URL", "JWT_AUDIENCE", "JWT_ISSUER"):
        monkeypatch.delenv(name, raising=False)
    for name, value in request.param.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(proxy_server, "jwt_http_handler", _JwksByUrl())
    monkeypatch.setattr(proxy_server, "user_api_key_cache", UserApiKeyCache())
    return RustAuthSettings(
        {"enable_jwt_auth": True},
        LiteLLM_JWTAuth(public_key_url=_JWKS_URL, audience="litellm-app"),
        core.HostFacts(master_key=None, premium=True, has_db=False),
    )


@pytest.mark.asyncio
async def test_litellm_jwtauth_public_key_url_and_audience_verify_a_matching_token(
    config_jwt_settings: RustAuthSettings,
) -> None:
    verified: Final = await proxy_jwt.verify(config_jwt_settings, _signed({"sub": "user-1", "aud": "litellm-app"}))

    assert verified["sub"] == "user-1"


@pytest.mark.parametrize(
    ("audience", "signing_key"),
    [
        pytest.param("other-app", _SIGNING_KEY, id="another_audience"),
        pytest.param("env-app", _SIGNING_KEY, id="environment_audience"),
        pytest.param("litellm-app", _ENV_SIGNING_KEY, id="environment_key"),
    ],
)
@pytest.mark.asyncio
async def test_litellm_jwtauth_public_key_url_and_audience_refuse_any_other_token(
    config_jwt_settings: RustAuthSettings, audience: str, signing_key: rsa.RSAPrivateKey
) -> None:
    token: Final = _signed({"sub": "user-1", "aud": audience}, signing_key)

    with pytest.raises(Exception, match="Validation fails"):
        _ = await proxy_jwt.verify(config_jwt_settings, token)


@pytest.mark.parametrize(
    ("teams", "headers", "query_team_id", "expected_models"),
    [
        pytest.param(["department", "model-access-b"], None, None, ["model-b"], id="empty_team_first"),
        pytest.param(["model-access-b", "department"], None, None, ["model-b"], id="permission_team_first"),
        pytest.param(["team-a", "model-access-b"], None, None, ["model-a", "model-b"], id="multiple_permission_teams"),
        pytest.param(["department", "blocked-team"], None, None, [], id="blocked_team_excluded"),
        pytest.param(
            ["department", "model-access-b"],
            {"x-litellm-team-id": "department"},
            None,
            [],
            id="explicit_team_header_stays_scoped",
        ),
        pytest.param(
            ["department", "model-access-b"],
            None,
            "department",
            [],
            id="explicit_team_query_stays_scoped",
        ),
    ],
)
@pytest.mark.asyncio
async def test_jwt_model_discovery_ignores_team_membership_order(
    monkeypatch: pytest.MonkeyPatch,
    rust_auth_stores,
    teams: list[str],
    headers: dict[str, str] | None,
    query_team_id: str | None,
    expected_models: list[str],
) -> None:
    import litellm
    from litellm.proxy import proxy_server
    from litellm.proxy._types import LiteLLM_AccessGroupTable, Member
    from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
    from litellm.proxy.utils import ProxyLogging, get_available_models_for_user
    from tests.unit.proxy._prisma import prisma_with_empty_config

    monkeypatch.setenv("JWT_PUBLIC_KEY_URL", _JWKS_URL)
    monkeypatch.setenv("JWT_ISSUER", _ISSUER)
    cache: Final = UserApiKeyCache()
    proxy_logging: Final = ProxyLogging(user_api_key_cache=cache)
    monkeypatch.setattr(proxy_server, "jwt_http_handler", _Jwks())
    monkeypatch.setattr(proxy_server, "user_api_key_cache", cache)
    monkeypatch.setattr(proxy_server, "proxy_logging_obj", proxy_logging)

    prisma: Final = prisma_with_empty_config()
    monkeypatch.setattr(proxy_server, "prisma_client", prisma)

    user: Final = LiteLLM_UserTable(
        user_id="user-1",
        models=["no-default-models"],
        teams=teams,
    )
    dept_team: Final = LiteLLM_TeamTable(
        team_id="department",
        models=["no-default-models"],
        members_with_roles=[Member(user_id="user-1", role="user")],
    )
    perm_team: Final = LiteLLM_TeamTable(
        team_id="model-access-b",
        models=["no-default-models"],
        access_group_ids=["ag-b"],
        members_with_roles=[Member(user_id="user-1", role="user")],
    )
    team_a: Final = LiteLLM_TeamTable(
        team_id="team-a",
        models=["model-a"],
        members_with_roles=[Member(user_id="user-1", role="user")],
    )
    blocked_team: Final = LiteLLM_TeamTable(
        team_id="blocked-team",
        models=["model-c"],
        blocked=True,
        members_with_roles=[Member(user_id="user-1", role="user")],
    )
    access_group: Final = LiteLLM_AccessGroupTable(
        access_group_id="ag-b",
        access_group_name="ag-b",
        access_model_names=["model-b"],
    )

    rust_auth_stores.user.rows["user-1"] = user.model_dump()
    rust_auth_stores.team.rows["department"] = dept_team.model_dump()
    rust_auth_stores.team.rows["model-access-b"] = perm_team.model_dump()
    rust_auth_stores.team.rows["team-a"] = team_a.model_dump()
    rust_auth_stores.team.rows["blocked-team"] = blocked_team.model_dump()
    rust_auth_stores.access_group.reader["ag-b"] = access_group

    settings: Final = RustAuthSettings(
        {"enable_jwt_auth": True},
        LiteLLM_JWTAuth(
            user_id_jwt_field="oid",
            fallback_to_db_teams=True,
            enforce_team_based_model_access=True,
        ),
        core.HostFacts(master_key=None, premium=True, has_db=True),
    )

    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": name,
                "litellm_params": {"model": "openai/gpt-4o-mini", "api_key": "sk-fake"},
            }
            for name in ("model-a", "model-b", "model-c")
        ]
    )

    result: Final = await proxy_jwt.authorize(
        settings,
        _signed({"oid": "user-1"}),
        route="/v1/models",
        request_method="GET",
        headers=headers,
        provisioning=False,
    )
    auth: Final = proxy_jwt.auth_from_result(result)

    available: Final = await get_available_models_for_user(
        user_api_key_dict=auth,
        llm_router=router,
        general_settings={},
        user_model=None,
        prisma_client=prisma,
        proxy_logging_obj=proxy_logging,
        team_id=query_team_id,
        user_api_key_cache=cache,
    )

    assert available == expected_models
