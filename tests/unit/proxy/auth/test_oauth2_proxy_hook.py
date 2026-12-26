"""
Regression tests for the OAuth2-proxy header-forgery fix
(GHSA-5c3m-qffq-4r9m).

The hook reads HTTP request headers per ``oauth2_config_mappings`` and
constructs a ``UserAPIKeyAuth`` from them. The fix has two parts:

1. Only requests from configured trusted proxy CIDR ranges may provide
   identity headers.
2. Only identity fields may be mapped from those headers. Without the
   identity-only allowlist any field could be mapped — including
   ``user_role``, which Pydantic coerces from the string
   ``"proxy_admin"`` into ``LitellmUserRoles.PROXY_ADMIN``.
"""

from collections.abc import Callable
from typing import Final

import pytest
from fastapi import Request
from starlette.datastructures import Headers


from litellm.proxy._types import LitellmUserRoles
from litellm.proxy.auth.oauth2_proxy_hook import (
    ALLOWED_OAUTH2_PROXY_FIELDS,
    handle_oauth2_proxy_request,
)
from litellm.proxy.litellm_pre_call_utils import LiteLLMProxyRequestSetup


def _request_with_headers(headers: dict, *, client_host: str = "127.0.0.1") -> Request:
    scope = {
        "type": "http",
        "client": (client_host, 12345),
        "headers": [(k.lower().encode(), v.encode()) for k, v in headers.items()],
    }
    request = Request(scope=scope)
    request._headers = Headers(headers)
    return request


@pytest.fixture
def configure_proxy(monkeypatch):
    """
    Yields a callable that sets ``oauth2_config_mappings`` and
    ``trusted_proxy_ranges`` on the proxy_server module for the duration
    of one test. Defaults to a single identity mapping and localhost as
    a trusted proxy.
    """
    import litellm.proxy.proxy_server as proxy_server

    def _configure(*, mappings=None, trusted_proxy_ranges=("127.0.0.1/32",), strip_user_id_affixes=None):
        if mappings is None:
            mappings = {"user_id": "x-user-id"}
        settings = {
            "oauth2_config_mappings": mappings,
            "trusted_proxy_ranges": trusted_proxy_ranges,
        }
        monkeypatch.setattr(
            proxy_server,
            "general_settings",
            settings,
            raising=False,
        )
        loaded = proxy_server.ProxyConfig()
        loaded._load_yaml_settings_stores(
            {"general_settings": {"strip_user_id_affixes": strip_user_id_affixes} if strip_user_id_affixes else {}}
        )
        monkeypatch.setattr(proxy_server, "proxy_config", loaded)

    return _configure


@pytest.mark.asyncio
async def test_returns_auth_for_simple_user_id_mapping(configure_proxy):
    configure_proxy()
    request = _request_with_headers({"x-user-id": "alice"})

    auth = await handle_oauth2_proxy_request(request)

    assert auth.user_id == "alice"
    assert auth.user_role is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("strip_user_id_affixes", "user_id", "original_user_id"),
    [([{"suffix": "_example"}], "a1", "a1_example"), (None, "a1_example", None)],
    ids=["rule_set", "rule_unset"],
)
async def test_a_user_id_header_loses_its_configured_suffix_and_other_headers_keep_theirs(
    configure_proxy, strip_user_id_affixes, user_id, original_user_id
):
    configure_proxy(
        mappings={"user_id": "x-user-id", "team_id": "x-team-id"},
        strip_user_id_affixes=strip_user_id_affixes,
    )
    request = _request_with_headers({"x-user-id": "a1_example", "x-team-id": "t1_example"})

    auth = await handle_oauth2_proxy_request(request)

    assert (auth.user_id, auth.original_user_id, auth.team_id) == (user_id, original_user_id, "t1_example")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("identity_headers", "attribution_headers", "logged_key"),
    [
        ({"x-user-id": "alice"}, {}, "jwt-session-alice"),
        ({"x-user-id": "alice"}, {"x-attribution": "bob"}, "jwt-session-bob"),
        ({"x-team-id": "team-corp"}, {}, None),
        ({"x-team-id": "team-corp"}, {"x-attribution": "bob"}, "jwt-session-bob"),
        ({}, {"x-attribution": "bob"}, None),
        ({"x-models": "gpt-5"}, {"x-attribution": "bob"}, None),
    ],
)
async def test_a_header_login_is_logged_under_the_session_key_of_its_rows_user(
    configure_proxy: Callable[..., None],
    identity_headers: dict[str, str],
    attribution_headers: dict[str, str],
    logged_key: str | None,
) -> None:
    configure_proxy(mappings={"user_id": "x-user-id", "team_id": "x-team-id", "models": "x-models"})
    signed_in: Final = await handle_oauth2_proxy_request(_request_with_headers(identity_headers))

    caller: Final = LiteLLMProxyRequestSetup.add_internal_user_from_user_mapping(
        {"user_header_mappings": [{"header_name": "x-attribution", "litellm_user_role": "internal_user"}]},
        signed_in,
        attribution_headers,
    )

    assert LiteLLMProxyRequestSetup.get_logged_api_key(caller) == logged_key


@pytest.mark.asyncio
async def test_rejects_identity_headers_without_trusted_proxy_ranges(configure_proxy):
    configure_proxy(trusted_proxy_ranges=None)
    request = _request_with_headers({"x-user-id": "alice"})

    with pytest.raises(ValueError, match="trusted_proxy_ranges"):
        await handle_oauth2_proxy_request(request)


@pytest.mark.asyncio
async def test_rejects_identity_headers_from_untrusted_direct_client(configure_proxy):
    configure_proxy(trusted_proxy_ranges=["10.0.0.0/24"])
    request = _request_with_headers({"x-user-id": "alice"}, client_host="203.0.113.10")

    with pytest.raises(ValueError, match="not trusted"):
        await handle_oauth2_proxy_request(request)


@pytest.mark.parametrize(
    "privileged_field",
    [
        # The GHSA-5c3m-qffq-4r9m primary privesc field.
        "user_role",
        # Key-level enforcement bypass shapes.
        "api_key",
        "token",
        "permissions",
        "allowed_routes",
        "max_budget",
        "spend",
        "tpm_limit",
        "rpm_limit",
        "model_max_budget",
        "metadata",
        # User-level enforcement bypass — flagged by Greptile as a denylist gap.
        "user_max_budget",
        "user_tpm_limit",
        "user_rpm_limit",
        "user_spend",
        # Team / org / end-user / region — same class, all denied by the
        # identity-only allowlist.
        "team_max_budget",
        "team_spend",
        "team_member_tpm_limit",
        "organization_max_budget",
        "organization_tpm_limit",
        "end_user_max_budget",
        "allowed_model_region",
        # Anything not on ALLOWED_OAUTH2_PROXY_FIELDS is blocked, even
        # fabricated field names admins might try.
        "definitely_not_a_real_field",
    ],
)
@pytest.mark.asyncio
async def test_refuses_to_map_non_identity_fields(configure_proxy, privileged_field):
    # GHSA-5c3m-qffq-4r9m attack shape: admin maps a privileged field
    # to a header and a caller forges the value. The allowlist rejects
    # any non-identity mapping at request time, regardless of whether
    # the field ever appeared on a denylist — which is the whole reason
    # we use an allowlist instead.
    configure_proxy(mappings={privileged_field: f"x-{privileged_field}"})
    request = _request_with_headers({f"x-{privileged_field}": "proxy_admin"})

    with pytest.raises(ValueError, match='proxy auth refuses to map non-identity UserAPIKeyAuth') as exc:
        await handle_oauth2_proxy_request(request)
    assert privileged_field in str(exc.value)


@pytest.mark.parametrize("identity_field", sorted(ALLOWED_OAUTH2_PROXY_FIELDS))
def test_allowlist_is_identity_only(identity_field):
    # Lock in the allowlist's intent: only identity-assertion fields are
    # safe to populate from a header. If anyone proposes adding budget /
    # spend / role / permission to ``ALLOWED_OAUTH2_PROXY_FIELDS``, this
    # assertion forces them to update the test deliberately.
    assert identity_field in {
        "user_id",
        "user_email",
        "team_id",
        "team_alias",
        "org_id",
        "models",
    }


@pytest.mark.asyncio
async def test_user_role_header_forgery_attack_is_blocked(configure_proxy):
    # End-to-end form of the privesc: with ``user_role`` mapped, the
    # forged ``X-User-Role: proxy_admin`` header would have produced
    # a ``UserAPIKeyAuth(user_role=PROXY_ADMIN)``. Now rejected before
    # any auth object is constructed.
    configure_proxy(
        mappings={"user_id": "x-user-id", "user_role": "x-user-role"},
    )
    request = _request_with_headers(
        {
            "x-user-id": "attacker",
            "x-user-role": LitellmUserRoles.PROXY_ADMIN.value,
        }
    )

    with pytest.raises(ValueError, match="user_role"):
        await handle_oauth2_proxy_request(request)


@pytest.mark.asyncio
async def test_safe_fields_still_pass_through(configure_proxy):
    # The documented use case for OAuth2 proxy auth: identity assertion
    # from a trusted upstream. Must remain unaffected by the denylist.
    configure_proxy(
        mappings={
            "user_id": "x-user-id",
            "user_email": "x-user-email",
            "team_id": "x-team-id",
            "models": "x-models",
        },
    )
    request = _request_with_headers(
        {
            "x-user-id": "alice",
            "x-user-email": "alice@example.com",
            "x-team-id": "team-corp",
            "x-models": "gpt-4, gpt-3.5-turbo",
        }
    )

    auth = await handle_oauth2_proxy_request(request)

    assert auth.user_id == "alice"
    assert auth.user_email == "alice@example.com"
    assert auth.team_id == "team-corp"
    assert auth.models == ["gpt-4", "gpt-3.5-turbo"]
