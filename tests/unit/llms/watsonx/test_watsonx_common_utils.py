import asyncio
from typing import Final
from unittest.mock import MagicMock, call, patch
from urllib.parse import parse_qs

import httpx
import pytest
import respx

import litellm
from litellm.llms.watsonx.common_utils import generate_iam_token, iam_token_cache
from litellm.types.router import RouterRateLimitError
from litellm.types.utils import CredentialItem


class TestGenerateIAMToken:
    """Tests for the generate_iam_token function, specifically testing API key fallback logic."""

    @patch("litellm.llms.watsonx.common_utils.iam_token_cache")
    @patch("litellm.llms.watsonx.common_utils.litellm.module_level_client")
    @patch("litellm.llms.watsonx.common_utils.get_secret_str")
    def test_generate_iam_token_with_watsonx_zenapikey(
        self, mock_get_secret_str, mock_client, mock_cache
    ):
        """Test that WATSONX_ZENAPIKEY is used when it's the only key available."""
        # Setup mocks
        mock_cache.get_cache.return_value = None  # Cache miss
        mock_get_secret_str.side_effect = lambda key: (
            "zen-api-key-12345" if key == "WATSONX_ZENAPIKEY" else None
        )

        mock_response = MagicMock()
        mock_response.json.return_value = {
            "access_token": "test-token-12345",
            "expires_in": 3600,
        }
        mock_response.raise_for_status = MagicMock()
        mock_client.post.return_value = mock_response

        # Call function without api_key parameter
        result = generate_iam_token()

        # Verify get_secret_str was called with correct keys in order
        # Note: get_watsonx_iam_url() also calls get_secret_str("WATSONX_IAM_URL")
        calls = [
            recorded[0][0]
            for recorded in mock_get_secret_str.call_args_list
            if recorded[0][0] != "WATSONX_IAM_URL"
        ]
        assert "WX_API_KEY" in calls
        assert "WATSONX_API_KEY" in calls
        assert "WATSONX_APIKEY" in calls
        assert "WATSONX_ZENAPIKEY" in calls

        # Verify the token was generated using WATSONX_ZENAPIKEY
        assert result == "test-token-12345"
        mock_client.post.assert_called_once()
        call_kwargs = mock_client.post.call_args
        assert call_kwargs.kwargs["data"]["apikey"] == "zen-api-key-12345"

    @patch("litellm.llms.watsonx.common_utils.iam_token_cache")
    @patch("litellm.llms.watsonx.common_utils.litellm.module_level_client")
    @patch("litellm.llms.watsonx.common_utils.get_secret_str")
    def test_generate_iam_token_api_key_priority_order(
        self, mock_get_secret_str, mock_client, mock_cache
    ):
        """Test that API keys are checked in the correct priority order."""
        # Setup mocks
        mock_cache.get_cache.return_value = None  # Cache miss

        # Test priority: WX_API_KEY > WATSONX_API_KEY > WATSONX_APIKEY > WATSONX_ZENAPIKEY
        test_cases = [
            # (env_keys_set, expected_key_used, expected_calls)
            (
                {"WX_API_KEY": "wx-key"},
                "wx-key",
                ["WX_API_KEY"],  # Should stop after first call
            ),
            (
                {"WATSONX_API_KEY": "watsonx-api-key"},
                "watsonx-api-key",
                [
                    "WX_API_KEY",
                    "WATSONX_API_KEY",
                ],  # Should check WX_API_KEY first, then WATSONX_API_KEY
            ),
            (
                {"WATSONX_APIKEY": "watsonx-apikey"},
                "watsonx-apikey",
                ["WX_API_KEY", "WATSONX_API_KEY", "WATSONX_APIKEY"],
            ),
            (
                {"WATSONX_ZENAPIKEY": "watsonx-zenapikey"},
                "watsonx-zenapikey",
                [
                    "WX_API_KEY",
                    "WATSONX_API_KEY",
                    "WATSONX_APIKEY",
                    "WATSONX_ZENAPIKEY",
                ],
            ),
            # Test that higher priority keys take precedence
            (
                {
                    "WX_API_KEY": "wx-key",
                    "WATSONX_ZENAPIKEY": "zen-key",
                },
                "wx-key",
                ["WX_API_KEY"],  # Should stop after first call
            ),
            (
                {
                    "WATSONX_API_KEY": "watsonx-api-key",
                    "WATSONX_ZENAPIKEY": "zen-key",
                },
                "watsonx-api-key",
                ["WX_API_KEY", "WATSONX_API_KEY"],  # Should stop after WATSONX_API_KEY
            ),
            (
                {
                    "WATSONX_APIKEY": "watsonx-apikey",
                    "WATSONX_ZENAPIKEY": "zen-key",
                },
                "watsonx-apikey",
                ["WX_API_KEY", "WATSONX_API_KEY", "WATSONX_APIKEY"],
            ),
        ]

        for env_keys, expected_key, expected_calls in test_cases:
            mock_get_secret_str.reset_mock()
            mock_client.reset_mock()
            mock_cache.reset_mock()

            mock_get_secret_str.side_effect = env_keys.get

            mock_response = MagicMock()
            mock_response.json.return_value = {
                "access_token": "test-token",
                "expires_in": 3600,
            }
            mock_response.raise_for_status = MagicMock()
            mock_client.post.return_value = mock_response

            # Call function
            result = generate_iam_token()

            # Verify the correct key was used
            call_kwargs = mock_client.post.call_args
            assert (
                call_kwargs.kwargs["data"]["apikey"] == expected_key
            ), f"Expected {expected_key} but got {call_kwargs.kwargs['data']['apikey']} for env_keys: {env_keys}"

            # Verify get_secret_str was called with expected keys (checking short-circuit behavior)
            # Note: get_watsonx_iam_url() also calls get_secret_str("WATSONX_IAM_URL"), so we filter that out
            actual_calls = [
                recorded[0][0]
                for recorded in mock_get_secret_str.call_args_list
                if recorded[0][0] != "WATSONX_IAM_URL"
            ]
            assert (
                actual_calls == expected_calls
            ), f"Expected calls {expected_calls} but got {actual_calls} for env_keys: {env_keys}"

    @patch("litellm.llms.watsonx.common_utils.iam_token_cache")
    @patch("litellm.llms.watsonx.common_utils.litellm.module_level_client")
    @patch("litellm.llms.watsonx.common_utils.get_secret_str")
    def test_generate_iam_token_with_direct_api_key(
        self, mock_get_secret_str, mock_client, mock_cache
    ):
        """Test that when api_key is passed directly, it's used instead of environment variables."""
        # Setup mocks
        mock_cache.get_cache.return_value = None  # Cache miss
        mock_get_secret_str.return_value = "env-key-should-not-be-used"

        mock_response = MagicMock()
        mock_response.json.return_value = {
            "access_token": "test-token-12345",
            "expires_in": 3600,
        }
        mock_response.raise_for_status = MagicMock()
        mock_client.post.return_value = mock_response

        # Call function with direct api_key
        direct_key = "direct-api-key-12345"
        result = generate_iam_token(api_key=direct_key)

        # Verify get_secret_str was NOT called for API keys (since api_key was provided)
        # Note: get_watsonx_iam_url() calls get_secret_str("WATSONX_IAM_URL"), which is expected
        api_key_calls = [
            recorded[0][0]
            for recorded in mock_get_secret_str.call_args_list
            if recorded[0][0] not in ["WATSONX_IAM_URL"]
        ]
        assert (
            len(api_key_calls) == 0
        ), f"Expected no API key calls but got {api_key_calls}"

        # Verify the direct key was used
        assert result == "test-token-12345"
        call_kwargs = mock_client.post.call_args
        assert call_kwargs.kwargs["data"]["apikey"] == direct_key

    @patch("litellm.llms.watsonx.common_utils.iam_token_cache")
    @patch("litellm.llms.watsonx.common_utils.get_secret_str")
    def test_generate_iam_token_no_api_key_raises_error(
        self, mock_get_secret_str, mock_cache
    ):
        """Test that ValueError is raised when no API key is available."""
        # Setup mocks
        mock_cache.get_cache.return_value = None  # Cache miss
        mock_get_secret_str.return_value = None  # No keys available

        # Call function without api_key and expect ValueError
        with pytest.raises(ValueError, match="API key is required"):
            generate_iam_token()

        # Verify get_secret_str was called for all possible API keys
        # Note: get_watsonx_iam_url() also calls get_secret_str("WATSONX_IAM_URL")
        calls = [
            recorded[0][0]
            for recorded in mock_get_secret_str.call_args_list
            if recorded[0][0] != "WATSONX_IAM_URL"
        ]
        assert "WX_API_KEY" in calls
        assert "WATSONX_API_KEY" in calls
        assert "WATSONX_APIKEY" in calls
        assert "WATSONX_ZENAPIKEY" in calls

    @patch("litellm.llms.watsonx.common_utils.iam_token_cache")
    @patch("litellm.llms.watsonx.common_utils.litellm.module_level_client")
    @patch("litellm.llms.watsonx.common_utils.get_secret_str")
    def test_generate_iam_token_uses_cache(
        self, mock_get_secret_str, mock_client, mock_cache
    ):
        """Test that cached token is returned when available."""
        # Setup mocks
        cached_token = "cached-token-12345"
        mock_cache.get_cache.return_value = cached_token

        # Call function
        result = generate_iam_token()

        # Verify cached token was returned
        assert result == cached_token

        # Verify get_secret_str and client.post were NOT called (cache hit)
        mock_get_secret_str.assert_not_called()
        mock_client.post.assert_not_called()

_WATSONX_ENV: Final = (
    "WATSONX_TOKEN",
    "WATSONX_ZENAPIKEY",
    "WATSONX_APIKEY",
    "WATSONX_API_KEY",
    "WX_API_KEY",
    "WATSONX_IAM_URL",
    "WATSONX_API_BASE",
    "WATSONX_URL",
    "WX_URL",
    "WML_URL",
)


def _use_watsonx_env(monkeypatch: pytest.MonkeyPatch, env: dict[str, str]) -> None:
    for name in _WATSONX_ENV:
        monkeypatch.delenv(name, raising=False)
    for name, value in {"WATSONX_PROJECT_ID": "test-project", **env}.items():
        monkeypatch.setenv(name, value)
    iam_token_cache.flush_cache()


def _iam_token_for_apikey(request: httpx.Request) -> httpx.Response:
    apikey: Final = parse_qs(request.content.decode())["apikey"][0]
    return httpx.Response(200, json={"access_token": f"iam-for-{apikey}", "expires_in": 3600})


_CHAT_RESPONSE: Final = {
    "id": "chat-1",
    "model_id": "ibm/granite-3-8b-instruct",
    "created": 1,
    "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"}}],
    "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
}


@pytest.mark.respx(assert_all_called=False)
@pytest.mark.parametrize(
    ("env", "call_params", "expected_authorization"),
    (
        ({"WATSONX_TOKEN": "env-token"}, {"api_key": "caller-apikey"}, "Bearer iam-for-caller-apikey"),
        ({"WATSONX_ZENAPIKEY": "env-zen"}, {"api_key": "caller-apikey"}, "Bearer iam-for-caller-apikey"),
        ({"WATSONX_TOKEN": "env-token"}, {"zen_api_key": "caller-zen"}, "ZenApiKey caller-zen"),
        ({"WATSONX_TOKEN": "env-token"}, {"token": "caller-token"}, "Bearer caller-token"),
        ({"WATSONX_TOKEN": "env-token", "WATSONX_APIKEY": "host-apikey"}, {"api_key": "host-apikey"}, "Bearer env-token"),
        ({"WATSONX_TOKEN": "env-token"}, {"api_key": ""}, "Bearer env-token"),
        ({"WATSONX_TOKEN": "env-token"}, {}, "Bearer env-token"),
        ({"WATSONX_ZENAPIKEY": "env-zen"}, {}, "ZenApiKey env-zen"),
    ),
    ids=(
        "own api key over env token",
        "own api key over env zen key",
        "own zen key over env token",
        "own token over env token",
        "host api key keeps env token",
        "blank api key keeps env token",
        "env token fallback",
        "env zen key fallback",
    ),
)
def test_watsonx_chat_reads_env_credentials_only_when_the_call_brings_none(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    env: dict[str, str],
    call_params: dict[str, str],
    expected_authorization: str,
):
    _use_watsonx_env(monkeypatch, env)
    respx_mock.post("https://iam.cloud.ibm.com/identity/token").mock(side_effect=_iam_token_for_apikey)
    chat_route: Final = respx_mock.post(url__startswith="https://wx.example/ml/v1/text/chat").mock(
        return_value=httpx.Response(200, json=_CHAT_RESPONSE)
    )

    litellm.completion(
        model="watsonx/ibm/granite-3-8b-instruct",
        messages=[{"role": "user", "content": "hi"}],
        api_base="https://wx.example",
        **call_params,
    )

    assert chat_route.calls.last.request.headers["authorization"] == expected_authorization


@pytest.mark.respx(assert_all_called=False)
@pytest.mark.parametrize(
    "send",
    (
        lambda: litellm.embedding(model="watsonx/ibm/slate-30m-english-rtrvr", input="hi", url="https://caller.example"),
        lambda: litellm.rerank(model="watsonx/ibm/slate-rr", query="q", documents=["a"], url="https://caller.example"),
        lambda: litellm.completion(
            model="watsonx_text/ibm/granite-3-8b-instruct",
            messages=[{"role": "user", "content": "hi"}],
            url="https://caller.example",
        ),
    ),
    ids=("embedding", "rerank", "text completion"),
)
def test_a_url_param_never_redirects_the_host_credentials(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter, send
):
    _use_watsonx_env(monkeypatch, {"WATSONX_APIKEY": "host-apikey", "WATSONX_URL": "https://wx.example"})
    respx_mock.post("https://iam.cloud.ibm.com/identity/token").mock(side_effect=_iam_token_for_apikey)
    caller_route: Final = respx_mock.post(url__startswith="https://caller.example").mock(
        return_value=httpx.Response(200, json={})
    )

    with pytest.raises(litellm.BadRequestError, match="api_base"):
        send()

    assert caller_route.call_count == 0


_TEXT_RESPONSE: Final = {
    "model_id": "ibm/granite-3-8b-instruct",
    "created_at": "2026-01-01T00:00:00.000Z",
    "results": [{"generated_text": "ok", "generated_token_count": 1, "input_token_count": 1, "stop_reason": "eos_token"}],
}
_EMBEDDING_RESPONSE: Final = {"results": [{"embedding": [0.0, 1.0]}], "input_token_count": 1}
_RERANK_RESPONSE: Final = {"results": [{"index": 0, "score": 0.5}], "input_token_count": 1}


def _watsonx_routes(respx_mock: respx.MockRouter, host: str) -> respx.Route:
    return respx_mock.route(host=host).mock(
        side_effect=lambda request: httpx.Response(
            200,
            json=_CHAT_RESPONSE
            if request.url.path.endswith("/chat")
            else _TEXT_RESPONSE
            if request.url.path.endswith("/generation")
            else _EMBEDDING_RESPONSE
            if request.url.path.endswith("/embeddings")
            else _RERANK_RESPONSE,
        )
    )


_ROUTES: Final = {
    "chat": lambda **params: litellm.completion(
        model="watsonx/ibm/granite-3-8b-instruct", messages=[{"role": "user", "content": "hi"}], **params
    ),
    "text completion": lambda **params: litellm.completion(
        model="watsonx_text/ibm/granite-3-8b-instruct", messages=[{"role": "user", "content": "hi"}], **params
    ),
    "embedding": lambda **params: litellm.embedding(model="watsonx/ibm/slate-30m-english-rtrvr", input="hi", **params),
    "rerank": lambda **params: litellm.rerank(model="watsonx/ibm/slate-rr", query="q", documents=["a"], **params),
}


@pytest.mark.respx(assert_all_called=False)
@pytest.mark.parametrize("route", tuple(_ROUTES), ids=tuple(_ROUTES))
@pytest.mark.parametrize(
    ("credentials", "expected_authorization"),
    (
        ({"apikey": "caller-apikey"}, "Bearer iam-for-caller-apikey"),
        ({"zen_api_key": "caller-zen"}, "ZenApiKey caller-zen"),
        ({"token": "caller-token"}, "Bearer caller-token"),
    ),
    ids=("api key", "zen key", "token"),
)
def test_watsonx_credentials_are_the_calls_whole_credential(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    route: str,
    credentials: dict[str, str],
    expected_authorization: str,
):
    _use_watsonx_env(
        monkeypatch, {"WATSONX_TOKEN": "env-token", "WATSONX_APIKEY": "host-apikey", "WATSONX_URL": "https://wx.example"}
    )
    respx_mock.post("https://iam.cloud.ibm.com/identity/token").mock(side_effect=_iam_token_for_apikey)
    caller_route: Final = _watsonx_routes(respx_mock, "caller.example")

    _ROUTES[route](token="call-token", watsonx_credentials={"url": "https://caller.example", **credentials})

    sent: Final = caller_route.calls.last.request
    assert sent.headers["authorization"] == expected_authorization
    assert "caller-" not in sent.content.decode()


@pytest.mark.respx(assert_all_called=False)
@pytest.mark.parametrize("route", ("embedding", "rerank", "text completion"))
@pytest.mark.parametrize(
    "call_params",
    ({"url": ""}, {"url": "https://caller.example", "api_base": "https://wx.example"}),
    ids=("empty url", "url beside an api_base"),
)
def test_a_url_param_that_names_no_endpoint_is_ignored(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter, route: str, call_params: dict[str, str]
):
    _use_watsonx_env(monkeypatch, {"WATSONX_APIKEY": "host-apikey", "WATSONX_URL": "https://wx.example"})
    respx_mock.post("https://iam.cloud.ibm.com/identity/token").mock(side_effect=_iam_token_for_apikey)
    host_route: Final = _watsonx_routes(respx_mock, "wx.example")
    caller_route: Final = _watsonx_routes(respx_mock, "caller.example")

    _ROUTES[route](**call_params)

    assert host_route.calls.last.request.headers["authorization"] == "Bearer iam-for-host-apikey"
    assert '"url"' not in host_route.calls.last.request.content.decode()
    assert caller_route.call_count == 0


_HOST_BASE: Final = {"api_base": "https://wx.example"}
_CALLER_KEY: Final = {"api_key": "caller-apikey"}
_CALLER_KEY_AND_BASE: Final = {"api_key": "caller-apikey", "api_base": "https://caller.example"}
_STORED_TOKEN: Final = {"litellm_credential_name": "wx-stored-token"}
_STORED_CREDENTIALS: Final = (
    CredentialItem(
        credential_name="wx-stored-token", credential_values={"token": "deploy-stored-token"}, credential_info={}
    ),
    CredentialItem(
        credential_name="wx-stored-credentials",
        credential_values={"watsonx_credentials": {"url": "https://wx.example", "token": "deploy-stored-token"}},
        credential_info={},
    ),
    CredentialItem(
        credential_name="wx-stored-zen-credentials",
        credential_values={"watsonx_credentials": {"zen_api_key": "deploy-stored-zen"}},
        credential_info={},
    ),
    CredentialItem(
        credential_name="wx-stored-endpoint-token",
        credential_values={"api_base": "https://wx.example", "token": "deploy-stored-token"},
        credential_info={},
    ),
)


def _router_with_stored_credentials(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
) -> dict[str, respx.Route]:
    _use_watsonx_env(monkeypatch, {})
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "credential_list", list(_STORED_CREDENTIALS))
    respx_mock.post("https://iam.cloud.ibm.com/identity/token").mock(side_effect=_iam_token_for_apikey)
    return {host: _watsonx_routes(respx_mock, host) for host in ("wx.example", "caller.example")}


def _call_through_router(route: str, deployment_params: dict[str, object], caller_params: dict[str, object]) -> None:
    model: Final = {
        "chat": "watsonx/ibm/granite-3-8b-instruct",
        "embedding": "watsonx/ibm/slate-30m-english-rtrvr",
        "rerank": "watsonx/ibm/slate-rr",
    }[route]
    router: Final = litellm.Router(
        model_list=[{"model_name": "wx", "litellm_params": {"model": model, **deployment_params}}]
    )
    if route == "chat":
        router.completion(model="wx", messages=[{"role": "user", "content": "hi"}], **caller_params)
    elif route == "embedding":
        router.embedding(model="wx", input="hi", **caller_params)
    else:
        asyncio.run(router.arerank(model="wx", query="q", documents=["a"], **caller_params))


@pytest.mark.respx(assert_all_called=False)
@pytest.mark.parametrize("route", ("chat", "embedding", "rerank"))
@pytest.mark.parametrize(
    ("deployment_params", "caller_params", "expected_host", "expected_authorization"),
    (
        ({**_HOST_BASE, "token": "deploy-token"}, _CALLER_KEY, "wx.example", "Bearer iam-for-caller-apikey"),
        ({**_HOST_BASE, "zen_api_key": "deploy-zen"}, _CALLER_KEY, "wx.example", "Bearer iam-for-caller-apikey"),
        (
            {**_HOST_BASE, "token": "deploy-token"},
            _CALLER_KEY_AND_BASE,
            "caller.example",
            "Bearer iam-for-caller-apikey",
        ),
        (
            {**_HOST_BASE, "zen_api_key": "deploy-zen"},
            _CALLER_KEY_AND_BASE,
            "caller.example",
            "Bearer iam-for-caller-apikey",
        ),
        (
            {"watsonx_credentials": {"url": "https://wx.example", "apikey": "deploy-apikey"}},
            _CALLER_KEY,
            "wx.example",
            "Bearer iam-for-caller-apikey",
        ),
        (
            {"wx_credentials": {"url": "https://wx.example", "token": "deploy-token"}},
            {"token": "caller-token"},
            "wx.example",
            "Bearer caller-token",
        ),
        (
            {**_HOST_BASE, "token": "deploy-token"},
            {"watsonx_credentials": {"url": "https://caller.example", "apikey": "caller-apikey"}},
            "caller.example",
            "Bearer iam-for-caller-apikey",
        ),
        ({**_HOST_BASE, "token": "deploy-token"}, {}, "wx.example", "Bearer deploy-token"),
        ({**_HOST_BASE, "zen_api_key": "deploy-zen"}, {}, "wx.example", "ZenApiKey deploy-zen"),
        (
            {"watsonx_credentials": {"url": "https://wx.example", "apikey": "deploy-apikey"}},
            {},
            "wx.example",
            "Bearer iam-for-deploy-apikey",
        ),
        ({**_HOST_BASE, **_STORED_TOKEN}, _CALLER_KEY, "wx.example", "Bearer iam-for-caller-apikey"),
        ({**_HOST_BASE, **_STORED_TOKEN}, _CALLER_KEY_AND_BASE, "caller.example", "Bearer iam-for-caller-apikey"),
        (
            {**_HOST_BASE, **_STORED_TOKEN},
            {"watsonx_credentials": {"url": "https://caller.example", "apikey": "caller-apikey"}},
            "caller.example",
            "Bearer iam-for-caller-apikey",
        ),
        (
            {"litellm_credential_name": "wx-stored-credentials"},
            _CALLER_KEY,
            "wx.example",
            "Bearer iam-for-caller-apikey",
        ),
        ({**_HOST_BASE, **_STORED_TOKEN}, {}, "wx.example", "Bearer deploy-stored-token"),
        (
            {**_HOST_BASE, "token": "deploy-token"},
            {"api_base": "https://wx.example"},
            "wx.example",
            "Bearer deploy-token",
        ),
        (
            {"watsonx_credentials": {"url": "https://wx.example", "zen_api_key": "deploy-zen"}},
            {"api_base": "https://caller.example"},
            "wx.example",
            "ZenApiKey deploy-zen",
        ),
        (
            {**_HOST_BASE, "token": "deploy-token"},
            {"api_base": "https://wx.example/"},
            "wx.example",
            "Bearer deploy-token",
        ),
        (
            {"litellm_credential_name": "wx-stored-endpoint-token"},
            {"api_base": "https://wx.example"},
            "wx.example",
            "Bearer deploy-stored-token",
        ),
        (
            {"wx_credentials": {"url": "https://wx.example", "token": "deploy-token"}},
            {"watsonx_credentials": {"apikey": "caller-apikey"}},
            "wx.example",
            "Bearer iam-for-caller-apikey",
        ),
        (
            {"watsonx_credentials": {"url": "https://wx.example", "apikey": "deploy-apikey"}},
            _CALLER_KEY_AND_BASE,
            "caller.example",
            "Bearer iam-for-caller-apikey",
        ),
    ),
    ids=(
        "caller key over deployment token",
        "caller key over deployment zen key",
        "caller endpoint never gets the deployment token",
        "caller endpoint never gets the deployment zen key",
        "caller key over deployment watsonx_credentials, deployment endpoint kept",
        "caller token over deployment wx_credentials",
        "caller watsonx_credentials endpoint never gets the deployment token",
        "deployment token without caller credentials",
        "deployment zen key without caller credentials",
        "deployment watsonx_credentials without caller credentials",
        "caller key over stored credential token",
        "caller endpoint never gets the stored credential token",
        "caller watsonx_credentials endpoint never gets the stored credential token",
        "caller key over stored watsonx_credentials, stored endpoint kept",
        "stored credential token without caller credentials",
        "caller api_base that matches the deployment's keeps its token",
        "caller api_base beside deployment watsonx_credentials with their own url stays on that url",
        "caller api_base that matches the deployment's but for a trailing slash keeps its token",
        "caller api_base that matches the stored credential's keeps its token",
        "caller watsonx_credentials over deployment wx_credentials, deployment endpoint kept",
        "caller key and api_base over deployment watsonx_credentials go to the caller's endpoint",
    ),
)
def test_a_callers_credential_replaces_the_deployments_through_the_router(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    route: str,
    deployment_params: dict[str, object],
    caller_params: dict[str, object],
    expected_host: str,
    expected_authorization: str,
):
    routes: Final = _router_with_stored_credentials(monkeypatch, respx_mock)

    _call_through_router(route, deployment_params, caller_params)

    assert routes[expected_host].calls.last.request.headers["authorization"] == expected_authorization
    assert all(
        "deploy-" not in sent.request.headers["authorization"] and "deploy-" not in sent.request.content.decode()
        for sent in routes["caller.example"].calls
    )



@pytest.mark.respx(assert_all_called=False)
@pytest.mark.parametrize("route", ("chat", "embedding", "rerank"))
@pytest.mark.parametrize(
    ("deployment_params", "caller_params"),
    (
        ({**_HOST_BASE, "token": "deploy-token"}, {"api_base": "https://caller.example"}),
        ({**_HOST_BASE, "zen_api_key": "deploy-zen"}, {"base_url": "https://caller.example"}),
        ({**_HOST_BASE, **_STORED_TOKEN}, {"api_base": "https://caller.example"}),
        ({**_HOST_BASE, "token": "deploy-token"}, {"watsonx_credentials": {"url": "https://caller.example"}}),
        ({"watsonx_credentials": {"zen_api_key": "deploy-zen"}}, {"api_base": "https://caller.example"}),
        ({"wx_credentials": {"token": "deploy-token"}}, {"base_url": "https://caller.example"}),
        (
            {**_HOST_BASE, "litellm_credential_name": "wx-stored-zen-credentials"},
            {"api_base": "https://caller.example"},
        ),
        ({"litellm_credential_name": "wx-stored-endpoint-token"}, {"api_base": "https://caller.example"}),
    ),
    ids=(
        "caller api_base on a deployment token",
        "caller base_url on a deployment zen key",
        "caller api_base on a stored credential token",
        "caller watsonx_credentials url on a deployment token",
        "caller api_base on a zen key in the deployment's watsonx_credentials",
        "caller base_url on a token in the deployment's wx_credentials",
        "caller api_base on a zen key in a stored credential's watsonx_credentials",
        "caller api_base other than the stored credential's own on its token",
    ),
)
def test_a_caller_endpoint_on_a_token_deployment_needs_the_callers_own_credential(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    route: str,
    deployment_params: dict[str, object],
    caller_params: dict[str, object],
):
    routes: Final = _router_with_stored_credentials(monkeypatch, respx_mock)

    with pytest.raises(litellm.BadRequestError, match="must bring its own api_key, token, or zen_api_key"):
        _call_through_router(route, deployment_params, caller_params)

    assert routes["caller.example"].call_count == 0
    assert routes["wx.example"].call_count == 0


def _served_unless_the_caller_credential_is_bad(request: httpx.Request) -> httpx.Response:
    if "bad-caller" in request.headers["authorization"]:
        return httpx.Response(401, json={"errors": [{"code": "authentication_token_not_valid", "message": "bad"}]})
    return httpx.Response(200, json=_EMBEDDING_RESPONSE if request.url.path.endswith("/embeddings") else _RERANK_RESPONSE)


def _send(router: litellm.Router, route: str, caller_params: dict[str, object]) -> None:
    if route == "embedding":
        router.embedding(model="wx", input="hi", **caller_params)
    else:
        asyncio.run(router.arerank(model="wx", query="q", documents=["a"], **caller_params))


@pytest.mark.respx(assert_all_called=False)
@pytest.mark.parametrize(
    ("route", "caller_params"),
    (
        ("embedding", {"token": "bad-caller-token"}),
        ("rerank", {"zen_api_key": "bad-caller-zen"}),
        ("embedding", {"watsonx_credentials": {"token": "bad-caller-token"}}),
        ("rerank", {"wx_credentials": {"zen_api_key": "bad-caller-zen"}}),
    ),
    ids=("caller token", "caller zen key", "caller watsonx_credentials token", "caller wx_credentials zen key"),
)
def test_a_callers_rejected_credential_leaves_the_deployments_serving_other_callers(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter, route: str, caller_params: dict[str, object]
):
    _use_watsonx_env(monkeypatch, {})
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    respx_mock.post("https://iam.cloud.ibm.com/identity/token").mock(side_effect=_iam_token_for_apikey)
    served: Final = respx_mock.route(host="wx.example").mock(side_effect=_served_unless_the_caller_credential_is_bad)
    model: Final = "watsonx/ibm/slate-30m-english-rtrvr" if route == "embedding" else "watsonx/ibm/slate-rr"
    router: Final = litellm.Router(
        model_list=[
            {"model_name": "wx", "litellm_params": {"model": model, **_HOST_BASE, "api_key": f"deploy-apikey-{n}"}}
            for n in (1, 2)
        ],
        allowed_fails=1,
        cooldown_time=300,
        num_retries=0,
    )

    for _ in range(4):
        with pytest.raises(litellm.AuthenticationError):
            _send(router, route, caller_params)
    _send(router, route, {})

    assert served.calls.last.request.headers["authorization"].startswith("Bearer iam-for-deploy-apikey-")


@pytest.mark.respx(assert_all_called=False)
@pytest.mark.parametrize("route", ("chat", "embedding", "rerank"))
def test_a_caller_api_base_that_repeats_the_hosts_watsonx_url_keeps_the_deployments_token(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter, route: str
):
    routes: Final = _router_with_stored_credentials(monkeypatch, respx_mock)
    monkeypatch.setenv("WATSONX_URL", "https://wx.example/")

    _call_through_router(route, {"token": "deploy-token"}, {"api_base": "https://wx.example"})

    assert routes["wx.example"].calls.last.request.headers["authorization"] == "Bearer deploy-token"

    with pytest.raises(litellm.BadRequestError, match="must bring its own api_key, token, or zen_api_key"):
        _call_through_router(route, {"token": "deploy-token"}, {"api_base": "https://caller.example"})
    assert routes["caller.example"].call_count == 0


@pytest.mark.respx(assert_all_called=False)
@pytest.mark.parametrize("route", ("chat", "embedding", "rerank"))
@pytest.mark.parametrize(
    ("deployment_params", "caller_params", "expected_authorization"),
    (
        ({**_HOST_BASE, "token": "deploy-token"}, {"token": ""}, "Bearer deploy-token"),
        ({**_HOST_BASE, "zen_api_key": "deploy-zen"}, {"zen_api_key": ""}, "ZenApiKey deploy-zen"),
        (
            {"watsonx_credentials": {"url": "https://wx.example", "token": "deploy-token"}},
            {"watsonx_credentials": {"url": "https://wx.example"}},
            "Bearer deploy-token",
        ),
        (
            {"litellm_credential_name": "wx-stored-credentials"},
            {"watsonx_credentials": {"url": "https://wx.example"}},
            "Bearer deploy-stored-token",
        ),
        (
            {"watsonx_credentials": {"url": "https://wx.example", "token": "deploy-token"}},
            {"watsonx_credentials": {}},
            "Bearer deploy-token",
        ),
        (
            {"wx_credentials": {"url": "https://wx.example", "zen_api_key": "deploy-zen"}},
            {"wx_credentials": {"token": ""}},
            "ZenApiKey deploy-zen",
        ),
    ),
    ids=(
        "empty caller token",
        "empty caller zen key",
        "url-only caller block beside a deployment block",
        "url-only caller block beside a stored block",
        "empty caller block beside a deployment block",
        "caller block with an empty token beside a deployment block",
    ),
)
def test_a_caller_field_without_a_credential_keeps_the_deployments_over_the_hosts(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    route: str,
    deployment_params: dict[str, object],
    caller_params: dict[str, object],
    expected_authorization: str,
):
    routes: Final = _router_with_stored_credentials(monkeypatch, respx_mock)
    monkeypatch.setenv("WATSONX_TOKEN", "host-token")

    _call_through_router(route, deployment_params, caller_params)

    assert routes["wx.example"].calls.last.request.headers["authorization"] == expected_authorization


@pytest.mark.respx(assert_all_called=False)
@pytest.mark.parametrize("route", ("chat", "embedding", "rerank"))
@pytest.mark.parametrize(
    "caller_params",
    ({"token": 1}, {"zen_api_key": True}, {"watsonx_credentials": {"token": {"a": 1}}}),
    ids=("number token", "boolean zen key", "object token in watsonx_credentials"),
)
def test_a_caller_credential_that_is_not_a_string_is_refused(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter, route: str, caller_params: dict[str, object]
):
    routes: Final = _router_with_stored_credentials(monkeypatch, respx_mock)
    monkeypatch.setenv("WATSONX_TOKEN", "host-token")

    with pytest.raises(litellm.BadRequestError, match="must be a string"):
        _call_through_router(route, {**_HOST_BASE, "token": "deploy-token"}, caller_params)

    assert routes["wx.example"].call_count == 0


@pytest.mark.respx(assert_all_called=False)
@pytest.mark.parametrize("route", ("chat", "embedding", "rerank"))
@pytest.mark.parametrize(
    "deployment_params",
    (
        {"watsonx_credentials": {"url": "https://wx.example", "token": "deploy-token"}},
        {"wx_credentials": {"url": "https://wx.example", "zen_api_key": "deploy-zen"}},
        {"litellm_credential_name": "wx-stored-credentials"},
    ),
    ids=("deployment watsonx_credentials token", "deployment wx_credentials zen key", "stored watsonx_credentials"),
)
def test_a_url_only_caller_block_naming_another_endpoint_needs_the_callers_own_credential(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter, route: str, deployment_params: dict[str, object]
):
    routes: Final = _router_with_stored_credentials(monkeypatch, respx_mock)
    monkeypatch.setenv("WATSONX_TOKEN", "host-token")

    with pytest.raises(litellm.BadRequestError, match="must come with the call's own api_key, token, or zen_api_key"):
        _call_through_router(route, deployment_params, {"watsonx_credentials": {"url": "https://caller.example"}})

    assert routes["caller.example"].call_count == 0


@pytest.mark.respx(assert_all_called=False)
@pytest.mark.parametrize("route", ("chat", "embedding", "rerank"))
@pytest.mark.parametrize(
    ("deployment_params", "env"),
    (({**_HOST_BASE, "api_key": "deploy-apikey"}, {}), (_HOST_BASE, {"WATSONX_APIKEY": "host-apikey"})),
    ids=("deployment api key", "host key"),
)
def test_a_url_only_caller_block_naming_another_endpoint_is_refused_on_any_deployment(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    route: str,
    deployment_params: dict[str, object],
    env: dict[str, str],
):
    routes: Final = _router_with_stored_credentials(monkeypatch, respx_mock)
    for name, value in env.items():
        monkeypatch.setenv(name, value)

    with pytest.raises(litellm.BadRequestError, match="must come with the call's own api_key, token, or zen_api_key"):
        _call_through_router(route, deployment_params, {"watsonx_credentials": {"url": "https://caller.example"}})
    _call_through_router(route, deployment_params, {"watsonx_credentials": {"url": "https://wx.example"}})

    assert routes["caller.example"].call_count == 0
    assert routes["wx.example"].calls.last.request.headers["authorization"].startswith("Bearer iam-for-")


def _rejects_the_deployments_token(request: httpx.Request) -> httpx.Response:
    if "bad-deploy" in request.headers["authorization"]:
        return httpx.Response(401, json={"errors": [{"code": "authentication_token_not_valid", "message": "bad"}]})
    return httpx.Response(200, json=_EMBEDDING_RESPONSE)


@pytest.mark.respx(assert_all_called=False)
def test_a_url_only_caller_block_still_cools_down_a_deployment_whose_own_token_is_rejected(
    monkeypatch: pytest.MonkeyPatch, respx_mock: respx.MockRouter
):
    _use_watsonx_env(monkeypatch, {})
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    served: Final = respx_mock.route(host="wx.example").mock(side_effect=_rejects_the_deployments_token)
    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "wx",
                "litellm_params": {
                    "model": "watsonx/ibm/slate-30m-english-rtrvr",
                    "watsonx_credentials": {"url": "https://wx.example", "token": f"bad-deploy-token-{n}"},
                },
            }
            for n in (1, 2)
        ],
        allowed_fails=1,
        cooldown_time=300,
        num_retries=0,
    )

    for _ in range(4):
        with pytest.raises(litellm.AuthenticationError):
            router.embedding(model="wx", input="hi", watsonx_credentials={"url": "https://wx.example"})
    calls_before: Final = served.call_count
    with pytest.raises(RouterRateLimitError):
        router.embedding(model="wx", input="hi", watsonx_credentials={"url": "https://wx.example"})

    assert served.call_count == calls_before


@pytest.mark.respx(assert_all_called=False)
@pytest.mark.parametrize("route", ("chat", "embedding", "rerank"))
@pytest.mark.parametrize(
    ("deployment_params", "caller_params"),
    (
        (
            {"watsonx_credentials": {"url": "https://wx.example", "token": "deploy-token"}},
            {"api_base": "https://caller.example", "watsonx_credentials": {}},
        ),
        (
            {"wx_credentials": {"url": "https://wx.example", "zen_api_key": "deploy-zen"}},
            {"api_base": "https://caller.example", "wx_credentials": {"token": ""}},
        ),
        (
            {"watsonx_credentials": {"url": "https://wx.example", "apikey": "deploy-apikey"}},
            {"base_url": "https://caller.example", "watsonx_credentials": {}},
        ),
        (
            {"litellm_credential_name": "wx-stored-credentials"},
            {"api_base": "https://caller.example", "watsonx_credentials": {}},
        ),
    ),
    ids=(
        "empty caller block and api_base beside a deployment token block",
        "caller block with an empty token and api_base beside a deployment zen key block",
        "empty caller block and base_url beside a deployment api key block",
        "empty caller block and api_base beside a stored token block",
    ),
)
def test_a_caller_block_without_a_key_cannot_take_the_deployments_block_credential_to_another_endpoint(
    monkeypatch: pytest.MonkeyPatch,
    respx_mock: respx.MockRouter,
    route: str,
    deployment_params: dict[str, object],
    caller_params: dict[str, object],
):
    routes: Final = _router_with_stored_credentials(monkeypatch, respx_mock)
    monkeypatch.setenv("WATSONX_TOKEN", "host-token")

    with pytest.raises(litellm.BadRequestError, match="must come with the call's own api_key, token, or zen_api_key"):
        _call_through_router(route, deployment_params, caller_params)

    assert routes["caller.example"].call_count == 0
