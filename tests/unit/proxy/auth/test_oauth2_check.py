from collections.abc import Iterator
from typing import Final

import httpx
import pytest
import respx

import litellm
from litellm.proxy.auth.oauth2_check import Oauth2Handler

_TOKEN_INFO_URL: Final = "https://idp.invalid/tokeninfo"


@pytest.fixture
def token_info_endpoint(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("OAUTH_TOKEN_INFO_ENDPOINT", _TOKEN_INFO_URL)
    monkeypatch.delenv("OAUTH_CLIENT_ID", raising=False)
    monkeypatch.delenv("OAUTH_CLIENT_SECRET", raising=False)
    monkeypatch.delenv("OAUTH_USER_ID_FIELD_NAME", raising=False)
    monkeypatch.delenv("OAUTH_USER_TEAM_ID_FIELD_NAME", raising=False)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    litellm.in_memory_llm_clients_cache.flush_cache()
    with respx.mock(assert_all_called=True) as idp:
        idp.get(_TOKEN_INFO_URL).mock(
            return_value=httpx.Response(200, json={"sub": "a1_example", "team_id": "t1_example"})
        )
        yield
    litellm.in_memory_llm_clients_cache.flush_cache()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("general_settings", "user_id", "original_user_id"),
    [
        ({"strip_user_id_affixes": [{"suffix": "_example"}]}, "a1", "a1_example"),
        ({}, "a1_example", None),
    ],
    ids=["rule_set", "rule_unset"],
)
async def test_an_introspected_user_id_loses_its_configured_suffix_and_the_team_keeps_its_own(
    token_info_endpoint: None,
    monkeypatch: pytest.MonkeyPatch,
    general_settings: dict[str, object],
    user_id: str,
    original_user_id: str | None,
) -> None:
    from litellm.proxy import proxy_server

    loaded: Final = proxy_server.ProxyConfig()
    loaded._load_yaml_settings_stores({"general_settings": general_settings})
    monkeypatch.setattr(proxy_server, "premium_user", True)
    monkeypatch.setattr(proxy_server, "proxy_config", loaded)

    auth: Final = await Oauth2Handler.check_oauth2_token(token="opaque-token")

    assert (auth.user_id, auth.original_user_id, auth.team_id) == (user_id, original_user_id, "t1_example")
