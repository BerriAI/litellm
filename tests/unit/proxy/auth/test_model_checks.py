import itertools
import json
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from typing import Final
from unittest.mock import patch

import httpx
import pytest
import respx

import litellm
from litellm import Router
from litellm.litellm_core_utils.model_retirement import is_hidden_as_retired
from litellm.proxy.auth.model_checks import _under_wildcard_prefix, get_known_models_from_wildcard
from litellm.types.utils import is_decisions_model_mode
from litellm.utils import AZURE_MODEL_PLACEHOLDER


def test_get_team_models_for_all_models_and_team_only_models():
    from litellm.proxy.auth.model_checks import get_team_models

    team_models = ["all-proxy-models", "team-only-model", "team-only-model-2"]
    proxy_model_list = ["model1", "model2", "model3"]
    model_access_groups = {}
    include_model_access_groups = False

    result: Final = get_team_models(team_models, proxy_model_list, model_access_groups, include_model_access_groups)
    combined_models = team_models + proxy_model_list
    assert set(result) == set(combined_models)


def test_get_team_models_lists_models_in_the_order_the_team_set_them() -> None:
    from litellm.proxy.auth.model_checks import get_team_models

    team_models: Final = ["zeta", "alpha", "mu", "beta", "omega", "kappa", "delta", "all-proxy-models"]
    result: Final = get_team_models(team_models, ["proxy-b", "proxy-a"], {"grp": ["g1"]}, True)

    assert result == [*team_models, "proxy-b", "proxy-a", "grp", "g1"]


def test_get_team_models_all_proxy_models_includes_access_groups():
    """
    When a team has 'all-proxy-models' and include_model_access_groups=True,
    the result should include model access group names (e.g. 'claude-model-group')
    in addition to individual model names.
    """
    from litellm.proxy.auth.model_checks import get_team_models

    team_models = ["all-proxy-models"]
    proxy_model_list = ["model1", "model2"]
    model_access_groups = {
        "group-a": ["model1"],
        "group-b": ["model2"],
    }

    result = get_team_models(
        team_models,
        proxy_model_list,
        model_access_groups,
        include_model_access_groups=True,
    )
    assert "group-a" in result
    assert "group-b" in result
    assert "model1" in result
    assert "model2" in result
    assert len(result) == len(set(result)), "result should have no duplicates"


def test_get_team_models_all_proxy_models_without_include_flag():
    """
    When include_model_access_groups=False, access group names should NOT
    appear in the result even with 'all-proxy-models'.
    """
    from litellm.proxy.auth.model_checks import get_team_models

    team_models = ["all-proxy-models"]
    proxy_model_list = ["model1", "model2"]
    model_access_groups = {
        "group-a": ["model1"],
        "group-b": ["model2"],
    }

    result = get_team_models(
        team_models,
        proxy_model_list,
        model_access_groups,
        include_model_access_groups=False,
    )
    assert "group-a" not in result
    assert "group-b" not in result
    assert "model1" in result
    assert "model2" in result


def test_get_key_models_all_proxy_models_includes_access_groups():
    """
    When a key has 'all-proxy-models' and include_model_access_groups=True,
    the result should include model access group names.
    """
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.auth.model_checks import get_key_models

    user_api_key_dict = UserAPIKeyAuth(
        models=["all-proxy-models"],
        api_key="test-key",
    )
    proxy_model_list = ["model1", "model2"]
    model_access_groups = {
        "group-a": ["model1"],
    }

    result = get_key_models(
        user_api_key_dict=user_api_key_dict,
        proxy_model_list=proxy_model_list,
        model_access_groups=model_access_groups,
        include_model_access_groups=True,
    )
    assert "group-a" in result
    assert "model1" in result
    assert "model2" in result
    assert len(result) == len(set(result)), "result should have no duplicates"


def test_get_key_models_passes_include_model_access_groups():
    """
    When a key explicitly has an access group name in its models list and
    include_model_access_groups=True, the group name should be retained
    (not stripped by _get_models_from_access_groups).
    """
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.auth.model_checks import get_key_models

    user_api_key_dict = UserAPIKeyAuth(
        models=["group-a"],
        api_key="test-key",
    )
    proxy_model_list = ["model1", "model2"]
    model_access_groups = {
        "group-a": ["model1", "model2"],
    }

    result = get_key_models(
        user_api_key_dict=user_api_key_dict,
        proxy_model_list=proxy_model_list,
        model_access_groups=model_access_groups,
        include_model_access_groups=True,
    )
    assert "group-a" in result
    assert "model1" in result
    assert "model2" in result


def test_get_key_models_keeps_literal_model_colliding_with_group_name():
    """A name that is BOTH a deployed model and an access group grants both at
    runtime (_check_model_access_helper unions them), so the listing must keep
    the literal model alongside the group members instead of dropping it."""
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.auth.model_checks import get_key_models

    user_api_key_dict = UserAPIKeyAuth(models=["beta-models"], api_key="test-key")

    result = get_key_models(
        user_api_key_dict=user_api_key_dict,
        proxy_model_list=["beta-models", "member-a", "unrelated"],
        model_access_groups={"beta-models": ["member-a"]},
        include_model_access_groups=False,
    )
    assert sorted(result) == ["beta-models", "member-a"]


def test_get_team_models_keeps_literal_model_colliding_with_group_name():
    """Team flavor of the collision case: literal deployment survives group expansion."""
    from litellm.proxy.auth.model_checks import get_team_models

    result = get_team_models(
        team_models=["beta-models"],
        proxy_model_list=["beta-models", "member-a", "unrelated"],
        model_access_groups={"beta-models": ["member-a"]},
        include_model_access_groups=False,
    )
    assert sorted(result) == ["beta-models", "member-a"]


def test_get_team_models_drops_group_name_that_is_not_a_deployed_model():
    """No collision: a pure access-group name is still replaced by its members."""
    from litellm.proxy.auth.model_checks import get_team_models

    result = get_team_models(
        team_models=["beta-models"],
        proxy_model_list=["member-a", "unrelated"],
        model_access_groups={"beta-models": ["member-a"]},
        include_model_access_groups=False,
    )
    assert result == ["member-a"]


@pytest.mark.parametrize(
    ("proxy_model_list", "resolved"),
    [(["beta-models", "member-a", "unrelated"], ["beta-models", "member-a"]), (["member-a", "unrelated"], ["member-a"])],
    ids=["group-name-is-also-deployed", "group-name-is-not-deployed"],
)
def test_get_team_models_resolves_the_same_names_from_a_prebuilt_deployed_name_set(
    proxy_model_list: list[str], resolved: list[str]
) -> None:
    from litellm.proxy.auth.model_checks import get_team_models

    result = get_team_models(
        team_models=["beta-models"],
        proxy_model_list=proxy_model_list,
        model_access_groups={"beta-models": ["member-a"]},
        deployed_model_names=frozenset(proxy_model_list),
    )
    assert result == resolved


def test_get_key_models_does_not_mutate_input():
    """
    get_key_models must not mutate user_api_key_dict.models in-place.
    _get_models_from_access_groups uses .pop()/.extend() which would corrupt
    cached UserAPIKeyAuth objects if all_models were an alias instead of a copy.
    """
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.auth.model_checks import get_key_models

    original_models = ["group-a", "extra-model"]
    user_api_key_dict = UserAPIKeyAuth(
        models=list(original_models),  # give it a list
        api_key="test-key",
    )
    model_access_groups = {
        "group-a": ["model1", "model2"],
    }

    _ = get_key_models(
        user_api_key_dict=user_api_key_dict,
        proxy_model_list=["model1", "model2"],
        model_access_groups=model_access_groups,
        include_model_access_groups=False,
    )
    # The original models list on the auth object must be unchanged
    assert user_api_key_dict.models == original_models


@pytest.mark.parametrize(
    "key_models,team_models,proxy_model_list,model_list,expected",
    [
        (
            [
                "anthropic/claude-3-haiku-20240307",
                "anthropic/claude-3-5-haiku-20241022",
            ],
            [],
            [],
            [{"model_name": "anthropic/*", "litellm_params": {"model": "anthropic/*"}}],
            [
                "anthropic/claude-3-haiku-20240307",
                "anthropic/claude-3-5-haiku-20241022",
            ],
        ),
        (
            [],
            [
                "anthropic/claude-3-haiku-20240307",
                "anthropic/claude-3-5-haiku-20241022",
            ],
            [],
            [{"model_name": "anthropic/*", "litellm_params": {"model": "anthropic/*"}}],
            [
                "anthropic/claude-3-haiku-20240307",
                "anthropic/claude-3-5-haiku-20241022",
            ],
        ),
        (
            [],
            [],
            [
                "anthropic/claude-3-haiku-20240307",
                "anthropic/claude-3-5-haiku-20241022",
            ],
            [{"model_name": "anthropic/*", "litellm_params": {"model": "anthropic/*"}}],
            [
                "anthropic/claude-3-haiku-20240307",
                "anthropic/claude-3-5-haiku-20241022",
            ],
        ),
    ],
)
def test_get_complete_model_list_order(key_models, team_models, proxy_model_list, model_list, expected):
    """
    Test that get_complete_model_list preserves order
    """
    from litellm.proxy.auth.model_checks import get_complete_model_list
    from litellm import Router

    assert (
        get_complete_model_list(
            proxy_model_list=proxy_model_list,
            key_models=key_models,
            team_models=team_models,
            user_model=None,
            infer_model_from_keys=False,
            llm_router=Router(model_list=model_list),
        )
        == expected
    )


def test_get_complete_model_list_byok_wildcard_expansion():
    """
    Test that wildcard models (e.g., openai/*) are expanded when the router has
    no deployment for them - BYOK case where team has openai/* but proxy has
    no openai config.
    """
    from litellm.proxy.auth.model_checks import get_complete_model_list
    from litellm import Router

    # Router with empty model_list - no openai/* deployment (BYOK scenario)
    result = get_complete_model_list(
        key_models=[],
        team_models=["openai/*"],
        proxy_model_list=[],
        user_model=None,
        infer_model_from_keys=False,
        llm_router=Router(model_list=[]),
    )
    # Should expand openai/* to actual OpenAI models
    assert len(result) > 0
    assert all(m.startswith("openai/") for m in result)
    assert "openai/*" not in result


def test_get_complete_model_list_expands_team_scoped_wildcard_with_stored_credential(
    monkeypatch,
):
    """
    Team-scoped BYOK wildcard deployments are stored under an internal model_name,
    with the public wildcard name in model_info.team_public_model_name.
    """
    import litellm
    from litellm import Router
    from litellm.proxy.auth import model_checks
    from litellm.proxy.auth.model_checks import get_complete_model_list
    from litellm.types.utils import CredentialItem

    monkeypatch.setattr(
        litellm,
        "credential_list",
        [
            CredentialItem(
                credential_name="openai-credential",
                credential_info={"provider": "openai"},
                credential_values={
                    "api_key": "stored-openai-key",
                    "api_base": "https://example.openai.test/v1",
                },
            )
        ],
    )

    captured_params = {}

    def fake_get_provider_models(provider, litellm_params=None):
        captured_params["provider"] = provider
        captured_params["api_key"] = litellm_params.api_key
        captured_params["api_base"] = litellm_params.api_base
        captured_params["credential_name"] = litellm_params.litellm_credential_name
        return ["gpt-4o"]

    monkeypatch.setattr(model_checks, "get_provider_models", fake_get_provider_models)

    router = Router(
        model_list=[
            {
                "model_name": "model_name_team-1_generated",
                "litellm_params": {
                    "model": "openai/*",
                    "custom_llm_provider": "openai",
                    "litellm_credential_name": "openai-credential",
                },
                "model_info": {
                    "team_id": "team-1",
                    "team_public_model_name": "openai/*",
                },
            }
        ]
    )

    result = get_complete_model_list(
        key_models=[],
        team_models=["openai/*"],
        proxy_model_list=[],
        user_model=None,
        infer_model_from_keys=False,
        llm_router=router,
        team_id="team-1",
    )

    assert "openai/gpt-4o" in result
    assert captured_params == {
        "provider": "openai",
        "api_key": "stored-openai-key",
        "api_base": "https://example.openai.test/v1",
        "credential_name": None,
    }


def test_wildcard_credential_hydration_preserves_deployment_params(
    monkeypatch,
):
    import litellm
    from litellm.proxy.auth import model_checks
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard
    from litellm.types.router import LiteLLM_Params
    from litellm.types.utils import CredentialItem

    monkeypatch.setattr(
        litellm,
        "credential_list",
        [
            CredentialItem(
                credential_name="openai-credential",
                credential_info={"provider": "openai"},
                credential_values={
                    "api_key": "stored-openai-key",
                    "api_version": "credential-version",
                    "model": "openai/wrong-model",
                    "unexpected_field": "unexpected-value",
                },
            )
        ],
    )

    captured_params = {}

    def fake_get_provider_models(provider, litellm_params=None):
        captured_params["provider"] = provider
        captured_params["model"] = litellm_params.model
        captured_params["api_key"] = litellm_params.api_key
        captured_params["api_version"] = litellm_params.api_version
        captured_params["credential_name"] = litellm_params.litellm_credential_name
        captured_params["has_unexpected_field"] = hasattr(litellm_params, "unexpected_field")
        return ["gpt-4o"]

    monkeypatch.setattr(model_checks, "get_provider_models", fake_get_provider_models)

    result = get_known_models_from_wildcard(
        wildcard_model="openai/*",
        litellm_params=LiteLLM_Params(
            model="openai/*",
            custom_llm_provider="openai",
            api_version="deployment-version",
            litellm_credential_name="openai-credential",
        ),
    )

    assert result == ["openai/gpt-4o"]
    assert captured_params == {
        "provider": "openai",
        "model": "openai/*",
        "api_key": "stored-openai-key",
        "api_version": "deployment-version",
        "credential_name": None,
        "has_unexpected_field": False,
    }


@respx.mock
def test_hosted_vllm_wildcard_lists_the_server_models_without_an_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    import litellm
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard
    from litellm.types.router import LiteLLM_Params

    monkeypatch.setattr(litellm, "check_provider_endpoint", True)
    models_route: Final = respx.get("http://vllm-without-key.test:8000/v1/models").mock(
        return_value=httpx.Response(
            200,
            json={
                "data": [
                    {"id": "meta-llama/Llama-3.1-8B-Instruct"},
                    {"id": "qwen2.5"},
                    {"id": "openai/gpt-oss-20b"},
                ]
            },
        )
    )

    listed: Final = get_known_models_from_wildcard(
        "hosted_vllm/*",
        LiteLLM_Params(model="hosted_vllm/*", api_base="http://vllm-without-key.test:8000/v1"),
    )

    assert listed == [
        "hosted_vllm/meta-llama/Llama-3.1-8B-Instruct",
        "hosted_vllm/qwen2.5",
        "hosted_vllm/openai/gpt-oss-20b",
    ]
    assert "authorization" not in models_route.calls.last.request.headers


@respx.mock
def test_hosted_vllm_wildcard_sends_the_configured_api_key_as_a_bearer_token(monkeypatch: pytest.MonkeyPatch) -> None:
    import litellm
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard
    from litellm.types.router import LiteLLM_Params

    monkeypatch.setattr(litellm, "check_provider_endpoint", True)
    models_route: Final = respx.get(
        "http://vllm-with-key.test:8000/v1/models", headers={"Authorization": "Bearer vllm-test-key"}
    ).mock(return_value=httpx.Response(200, json={"data": [{"id": "qwen2.5"}]}))

    listed: Final = get_known_models_from_wildcard(
        "hosted_vllm/*",
        LiteLLM_Params(model="hosted_vllm/*", api_base="http://vllm-with-key.test:8000/v1", api_key="vllm-test-key"),
    )

    assert listed == ["hosted_vllm/qwen2.5"]
    assert models_route.call_count == 1


@respx.mock
def test_hosted_vllm_wildcard_without_api_base_lists_the_server_chat_would_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import litellm
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard
    from litellm.types.router import LiteLLM_Params

    monkeypatch.setattr(litellm, "check_provider_endpoint", True)
    monkeypatch.setenv("HOSTED_VLLM_API_BASE", "http://hosted-vllm-env.test:8000/v1")
    monkeypatch.setenv("HOSTED_VLLM_API_KEY", "hosted-vllm-env-key")
    monkeypatch.setenv("VLLM_API_BASE", "http://vllm-passthrough-env.test:8000")
    passthrough_server_route: Final = respx.get("http://vllm-passthrough-env.test:8000/v1/models").mock(
        return_value=httpx.Response(200, json={"data": [{"id": "model-on-the-passthrough-server"}]})
    )
    respx.get(
        "http://hosted-vllm-env.test:8000/v1/models", headers={"Authorization": "Bearer hosted-vllm-env-key"}
    ).mock(return_value=httpx.Response(200, json={"data": [{"id": "qwen2.5"}]}))

    listed: Final = get_known_models_from_wildcard(
        "hosted_vllm/*", LiteLLM_Params(model="hosted_vllm/*", custom_llm_provider="hosted_vllm")
    )

    assert listed == ["hosted_vllm/qwen2.5"]
    assert not passthrough_server_route.called


@respx.mock
def test_hosted_vllm_wildcard_listing_does_not_wait_the_completion_timeout_on_a_hung_server(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import litellm
    from litellm.constants import NON_LLM_CONNECTION_TIMEOUT
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard
    from litellm.types.router import LiteLLM_Params

    monkeypatch.setattr(litellm, "check_provider_endpoint", True)
    models_route: Final = respx.get("http://vllm-timeout.test:8000/v1/models").mock(
        return_value=httpx.Response(200, json={"data": [{"id": "qwen2.5"}]})
    )

    get_known_models_from_wildcard(
        "hosted_vllm/*", LiteLLM_Params(model="hosted_vllm/*", api_base="http://vllm-timeout.test:8000/v1")
    )

    read_timeout: Final = models_route.calls.last.request.extensions["timeout"]["read"]
    assert read_timeout is not None
    assert read_timeout <= NON_LLM_CONNECTION_TIMEOUT


@respx.mock
def test_hosted_vllm_wildcard_listing_sends_the_deployment_extra_headers(monkeypatch: pytest.MonkeyPatch) -> None:
    import litellm
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard
    from litellm.types.router import LiteLLM_Params

    monkeypatch.setattr(litellm, "check_provider_endpoint", True)
    respx.get(
        "http://vllm-behind-gateway.test:8000/v1/models",
        headers={"X-Tenant": "team-a", "Authorization": "Bearer vllm-test-key"},
    ).mock(return_value=httpx.Response(200, json={"data": [{"id": "qwen2.5"}]}))

    listed: Final = get_known_models_from_wildcard(
        "hosted_vllm/*",
        LiteLLM_Params(
            model="hosted_vllm/*",
            api_base="http://vllm-behind-gateway.test:8000/v1",
            api_key="vllm-test-key",
            extra_headers={"X-Tenant": "team-a"},
        ),
    )

    assert listed == ["hosted_vllm/qwen2.5"]


@respx.mock
def test_vllm_wildcard_never_lists_the_ids_of_a_configured_vllm_server(monkeypatch: pytest.MonkeyPatch) -> None:
    import litellm
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard
    from litellm.types.router import LiteLLM_Params

    monkeypatch.setattr(litellm, "check_provider_endpoint", True)
    monkeypatch.setenv("VLLM_API_BASE", "http://vllm-library-env.test:8000")
    monkeypatch.setenv("VLLM_API_KEY", "vllm-library-env-key")
    server_route: Final = respx.get(url__regex=r"http://vllm-library(-env)?\.test:8000/.*").mock(
        return_value=httpx.Response(200, json={"data": [{"id": "model-only-a-server-serves"}]})
    )

    listed: Final = get_known_models_from_wildcard(
        "vllm/*",
        LiteLLM_Params(model="vllm/*", api_base="http://vllm-library.test:8000", api_key="vllm-library-key"),
    )

    assert "vllm/model-only-a-server-serves" not in listed
    assert not server_route.called


@respx.mock
def test_custom_prefix_over_a_litellm_proxy_wildcard_lists_upstream_models_under_the_prefix_alone(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import litellm
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard
    from litellm.types.router import LiteLLM_Params

    monkeypatch.setattr(litellm, "check_provider_endpoint", True)
    respx.get("http://upstream-proxy.test:4000/v1/models").mock(
        return_value=httpx.Response(200, json={"data": [{"id": "gpt-4o"}, {"id": "claude-sonnet"}]})
    )

    listed: Final = get_known_models_from_wildcard(
        "team-proxy/*",
        LiteLLM_Params(model="litellm_proxy/*", api_base="http://upstream-proxy.test:4000", api_key="sk-upstream"),
    )

    assert listed == ["team-proxy/gpt-4o", "team-proxy/claude-sonnet"]


def test_wildcard_custom_prefix_does_not_stack_provider_prefix(monkeypatch):
    """Regression test for #30358.

    A wildcard with a custom prefix (e.g. ``ollama_server1/*`` to distinguish multiple Ollama
    instances) must not stack the provider's own prefix onto the expanded model ids. The expanded
    ids should be ``ollama_server1/gemma3:1b`` rather than ``ollama_server1/ollama/gemma3:1b``.
    """
    from litellm.proxy.auth import model_checks
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard
    from litellm.types.router import LiteLLM_Params

    monkeypatch.setattr(
        model_checks,
        "get_provider_models",
        lambda provider, litellm_params=None: ["ollama/gemma3:1b", "ollama/llama3:8b"],
    )

    result = get_known_models_from_wildcard(
        wildcard_model="ollama_server1/*",
        litellm_params=LiteLLM_Params(model="ollama_chat/*", custom_llm_provider="ollama_chat"),
    )

    assert result == ["ollama_server1/gemma3:1b", "ollama_server1/llama3:8b"]


def test_wildcard_custom_prefix_keeps_org_segment_for_non_provider_first_segment(
    monkeypatch,
):
    """Only a known provider prefix should be stripped before re-prefixing.

    If ``get_provider_models`` returns ids whose first segment is an org rather than a litellm
    provider (e.g. ``meta-llama/Llama-3-8B``), stripping the first slash segment would drop the
    org and produce an uncallable id. The org segment must be preserved.
    """
    from litellm.proxy.auth import model_checks
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard
    from litellm.types.router import LiteLLM_Params

    monkeypatch.setattr(
        model_checks,
        "get_provider_models",
        lambda provider, litellm_params=None: ["meta-llama/Llama-3-8B"],
    )

    result = get_known_models_from_wildcard(
        wildcard_model="my_hf/*",
        litellm_params=LiteLLM_Params(model="huggingface/*", custom_llm_provider="huggingface"),
    )

    assert result == ["my_hf/meta-llama/Llama-3-8B"]


def test_wildcard_credential_hydration_preserves_missing_credential_name(
    monkeypatch,
):
    import litellm
    from litellm.proxy.auth import model_checks
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard
    from litellm.types.router import LiteLLM_Params

    monkeypatch.setattr(litellm, "credential_list", [])

    captured_params = {}

    def fake_get_provider_models(provider, litellm_params=None):
        captured_params["provider"] = provider
        captured_params["api_key"] = litellm_params.api_key
        captured_params["credential_name"] = litellm_params.litellm_credential_name
        return ["gpt-4o"]

    monkeypatch.setattr(model_checks, "get_provider_models", fake_get_provider_models)

    result = get_known_models_from_wildcard(
        wildcard_model="openai/*",
        litellm_params=LiteLLM_Params(
            model="openai/*",
            custom_llm_provider="openai",
            api_key=None,
            litellm_credential_name="missing-credential",
        ),
    )

    assert result == ["openai/gpt-4o"]
    assert captured_params == {
        "provider": "openai",
        "api_key": None,
        "credential_name": "missing-credential",
    }


def test_hydrate_credential_name_none_leaves_params_untouched(monkeypatch):
    import litellm
    from litellm.proxy.auth.model_checks import _hydrate_litellm_credential_name
    from litellm.types.router import LiteLLM_Params
    from litellm.types.utils import CredentialItem

    monkeypatch.setattr(
        litellm,
        "credential_list",
        [
            CredentialItem(
                credential_name="shared-credential",
                credential_info={},
                credential_values={"api_key": "sk-shared"},
            )
        ],
    )
    params = LiteLLM_Params(model="openai/gpt-4o", litellm_credential_name=None)

    result = _hydrate_litellm_credential_name(params)

    assert result is not None
    assert result.api_key is None
    assert result.litellm_credential_name is None


def test_hydrate_replaced_credential_uses_new_credential_values(monkeypatch):
    import litellm
    from litellm.proxy.auth.model_checks import _hydrate_litellm_credential_name
    from litellm.types.router import LiteLLM_Params
    from litellm.types.utils import CredentialItem

    monkeypatch.setattr(
        litellm,
        "credential_list",
        [
            CredentialItem(
                credential_name="shared-credential",
                credential_info={},
                credential_values={"api_key": "sk-shared"},
            ),
            CredentialItem(
                credential_name="other-credential",
                credential_info={},
                credential_values={"api_key": "sk-other"},
            ),
        ],
    )
    params = LiteLLM_Params(model="openai/gpt-4o", litellm_credential_name="other-credential")

    result = _hydrate_litellm_credential_name(params)

    assert result is not None
    assert result.api_key == "sk-other"
    assert result.litellm_credential_name is None


def test_hydrate_inline_api_key_wins_over_stored_credential(monkeypatch):
    import litellm
    from litellm.proxy.auth.model_checks import _hydrate_litellm_credential_name
    from litellm.types.router import LiteLLM_Params
    from litellm.types.utils import CredentialItem

    monkeypatch.setattr(
        litellm,
        "credential_list",
        [
            CredentialItem(
                credential_name="shared-credential",
                credential_info={},
                credential_values={"api_key": "sk-shared"},
            )
        ],
    )
    params = LiteLLM_Params(
        model="openai/gpt-4o",
        api_key="sk-inline",
        litellm_credential_name="shared-credential",
    )

    result = _hydrate_litellm_credential_name(params)

    assert result is not None
    assert result.api_key == "sk-inline"


@pytest.mark.asyncio
async def test_get_available_models_for_user_expands_query_team_wildcard(
    monkeypatch,
):
    import litellm
    from litellm import Router
    from litellm.proxy.auth import model_checks
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.utils import get_available_models_for_user
    from litellm.types.utils import CredentialItem

    monkeypatch.setattr(
        litellm,
        "credential_list",
        [
            CredentialItem(
                credential_name="openai-credential",
                credential_info={"provider": "openai"},
                credential_values={"api_key": "stored-openai-key"},
            )
        ],
    )

    def fake_get_provider_models(provider, litellm_params=None):
        assert litellm_params.api_key == "stored-openai-key"
        assert litellm_params.litellm_credential_name is None
        return ["gpt-4o-mini"]

    monkeypatch.setattr(model_checks, "get_provider_models", fake_get_provider_models)

    router = Router(
        model_list=[
            {
                "model_name": "model_name_team-1_generated",
                "litellm_params": {
                    "model": "openai/*",
                    "custom_llm_provider": "openai",
                    "litellm_credential_name": "openai-credential",
                },
                "model_info": {
                    "team_id": "team-1",
                    "team_public_model_name": "openai/*",
                },
            }
        ]
    )

    result = await get_available_models_for_user(
        user_api_key_dict=UserAPIKeyAuth(
            api_key="sk-test",
            models=[],
            team_id="team-1",
            team_models=["openai/*"],
        ),
        llm_router=router,
        general_settings={},
        user_model=None,
        team_id="team-1",
    )

    assert "openai/gpt-4o-mini" in result


def test_get_key_models_all_team_models_recursive_team():
    """GH#30619: when key and team both have all-team-models,
    the sentinel should expand to proxy_model_list."""
    from litellm.proxy.auth.model_checks import get_key_models
    from litellm.proxy._types import SpecialModelNames

    user_api_key_dict = type(
        "obj",
        (object,),
        {
            "models": [SpecialModelNames.all_team_models.value],
            "team_id": "team-1",
            "team_models": [SpecialModelNames.all_team_models.value],
        },
    )()
    proxy_model_list = ["model-a", "model-b"]
    result = get_key_models(user_api_key_dict, proxy_model_list, {})
    assert SpecialModelNames.all_team_models.value not in result
    assert set(result) == {"model-a", "model-b"}


def test_get_key_models_all_team_models_keeps_mixed_team_entries():
    from litellm.proxy.auth.model_checks import get_key_models
    from litellm.proxy._types import SpecialModelNames

    user_api_key_dict = type(
        "obj",
        (object,),
        {
            "models": [SpecialModelNames.all_team_models.value],
            "team_id": "team-1",
            "team_models": [
                SpecialModelNames.all_team_models.value,
                "restricted-model",
            ],
        },
    )()
    result = get_key_models(user_api_key_dict, ["model-a", "model-b"], {})
    assert SpecialModelNames.all_team_models.value not in result
    assert set(result) == {"model-a", "model-b", "restricted-model"}


def test_get_team_models_all_team_models_expands():
    """GH#30619: all-team-models in team_models should expand."""
    from litellm.proxy.auth.model_checks import get_team_models
    from litellm.proxy._types import SpecialModelNames

    result = get_team_models(
        [SpecialModelNames.all_team_models.value],
        ["model-a", "model-b"],
        {},
    )
    assert SpecialModelNames.all_team_models.value not in result
    assert set(result) == {"model-a", "model-b"}


def test_get_team_models_all_team_models_expands_with_access_groups():
    """GH#30619: all-team-models with include_model_access_groups
    should include access group keys."""
    from litellm.proxy.auth.model_checks import get_team_models
    from litellm.proxy._types import SpecialModelNames

    result = get_team_models(
        [SpecialModelNames.all_team_models.value],
        ["model-a", "model-b"],
        {"group-1": ["g1-model"], "group-2": ["g2-model"]},
        include_model_access_groups=True,
    )
    assert SpecialModelNames.all_team_models.value not in result
    assert "model-a" in result
    assert "model-b" in result
    assert "group-1" in result
    assert "group-2" in result


def test_get_key_models_teamless_all_team_models_returns_unrestricted():
    """Teamless key with all-team-models must resolve the same as leaving the
    models field empty ([] = unrestricted). The sentinel must not leak into
    the returned list. Fails if someone adds a team_id guard to the sentinel
    expansion in get_key_models."""
    from litellm.proxy._types import SpecialModelNames
    from litellm.proxy.auth.model_checks import get_key_models

    user_api_key_dict = type(
        "obj",
        (object,),
        {
            "models": [SpecialModelNames.all_team_models.value],
            "team_id": None,
            "team_models": [],
        },
    )()
    proxy_model_list = ["gpt-4o", "claude-sonnet-4-20250514"]
    result = get_key_models(user_api_key_dict, proxy_model_list, {})
    assert SpecialModelNames.all_team_models.value not in result
    assert result == [], "should return [] (unrestricted), same as an unscoped key"


def test_expand_wildcard_deployments_non_wildcard_passthrough():
    """Non-wildcard deployments must be returned unchanged."""
    from litellm.proxy.auth.model_checks import (
        expand_wildcard_deployments_for_model_info,
    )

    deployment = {"model_name": "gpt-4o", "litellm_params": {"model": "gpt-4o"}}
    result = expand_wildcard_deployments_for_model_info([deployment])
    assert result == [deployment]


def test_expand_wildcard_deployments_openai_wildcard():
    """openai/* should expand into ≥1 known openai model entries."""

    from litellm.proxy.auth.model_checks import (
        expand_wildcard_deployments_for_model_info,
    )

    fake_models = ["openai/gpt-4o", "openai/gpt-4o-mini"]
    deployment = {
        "model_name": "openai/*",
        "litellm_params": {"model": "openai/*"},
    }
    with patch(
        "litellm.proxy.auth.model_checks.get_known_models_from_wildcard",
        return_value=fake_models,
    ):
        result = expand_wildcard_deployments_for_model_info([deployment])

    assert len(result) == 2
    assert all(r["model_name"] in fake_models for r in result)
    assert all(r["litellm_params"]["model"] in fake_models for r in result)


def test_expand_wildcard_concrete_model_name_with_wildcard_litellm_params():
    """Concrete model_name must not be overwritten when only litellm_params.model is wildcard."""
    from litellm.proxy.auth.model_checks import (
        expand_wildcard_deployments_for_model_info,
    )

    deployment = {
        "model_name": "my-custom-alias",
        "litellm_params": {"model": "openai/*"},
    }
    result = expand_wildcard_deployments_for_model_info([deployment])
    # model_name is not a wildcard, so the deployment passes through unchanged
    assert result == [deployment]


def test_expand_wildcard_invalid_litellm_params_passthrough():
    """Deployments with invalid litellm_params must pass through unchanged (no 500)."""
    from litellm.proxy.auth.model_checks import (
        expand_wildcard_deployments_for_model_info,
    )

    deployment = {
        "model_name": "openai/*",
        "litellm_params": {
            "model": "openai/*",
            "max_retries": "not-an-int-field-that-breaks",
        },
    }
    # Even if LiteLLM_Params construction fails the deployment should survive
    result = expand_wildcard_deployments_for_model_info([deployment])
    assert result == [deployment]


@pytest.mark.parametrize(
    ("allowed_model_names", "expected_names", "expected_listings"),
    [
        pytest.param(None, ["qwen-qwen2.5"], 1, id="unscoped"),
        pytest.param(["qwen-qwen2.5"], ["qwen-qwen2.5"], 1, id="granted-a-listed-name"),
        pytest.param(["hosted_vllm/qwen2.5"], [], 0, id="granted-only-the-provider-id"),
    ],
)
@respx.mock
def test_expand_wildcard_alias_without_a_slash_lists_and_filters_by_its_own_pattern(
    monkeypatch: pytest.MonkeyPatch,
    request: pytest.FixtureRequest,
    allowed_model_names: list[str] | None,
    expected_names: list[str],
    expected_listings: int,
) -> None:
    import litellm
    from litellm.proxy.auth.model_checks import expand_wildcard_deployments_for_model_info

    monkeypatch.setattr(litellm, "check_provider_endpoint", True)
    api_base: Final = f"http://vllm-alias-{request.node.callspec.id}.test:8000/v1"
    listing: Final = respx.get(f"{api_base}/models").mock(
        return_value=httpx.Response(200, json={"data": [{"id": "qwen2.5"}]})
    )
    deployment: Final = {"model_name": "qwen-*", "litellm_params": {"model": "hosted_vllm/*", "api_base": api_base}}

    rows: Final = expand_wildcard_deployments_for_model_info([deployment], allowed_model_names=allowed_model_names)

    assert ([row["model_name"] for row in rows], listing.call_count) == (expected_names, expected_listings)


@pytest.mark.parametrize(
    ("allowed_model_names", "keeps_the_alias"),
    [
        pytest.param(["gpt-4o-mini"], True, id="granted-a-name-the-alias-matches"),
        pytest.param(["claude-sonnet"], False, id="granted-only-other-names"),
    ],
)
def test_expand_wildcard_alias_over_one_model_is_kept_only_for_keys_with_a_name_it_matches(
    allowed_model_names: list[str], keeps_the_alias: bool
) -> None:
    from litellm.proxy.auth.model_checks import expand_wildcard_deployments_for_model_info

    deployment: Final = {"model_name": "gpt-4o*", "litellm_params": {"model": "openai/gpt-4o"}}

    rows: Final = expand_wildcard_deployments_for_model_info([deployment], allowed_model_names=allowed_model_names)

    assert rows == ([deployment] if keeps_the_alias else [])


def test_get_complete_model_list_excludes_wildcard_routes_by_default():
    """Regression (LIT-4108): a wildcard with a matching router deployment leaked into /v1/models."""
    from litellm import Router
    from litellm.proxy.auth.model_checks import get_complete_model_list

    router = Router(
        model_list=[
            {
                "model_name": "bedrock/*",
                "litellm_params": {"model": "bedrock/*"},
            },
            {
                "model_name": "gpt-4",
                "litellm_params": {"model": "openai/gpt-4"},
            },
        ]
    )

    result = get_complete_model_list(
        key_models=[],
        team_models=[],
        proxy_model_list=["bedrock/*", "gpt-4"],
        user_model=None,
        infer_model_from_keys=False,
        return_wildcard_routes=False,
        llm_router=router,
    )

    assert "bedrock/*" not in result
    assert "gpt-4" in result
    assert any(m.startswith("bedrock/") for m in result)


def test_get_complete_model_list_excludes_wildcard_routes_without_router():
    from litellm.proxy.auth.model_checks import get_complete_model_list

    result = get_complete_model_list(
        key_models=[],
        team_models=[],
        proxy_model_list=["bedrock/*", "gpt-4"],
        user_model=None,
        infer_model_from_keys=False,
        return_wildcard_routes=False,
        llm_router=None,
    )

    assert "bedrock/*" not in result
    assert "gpt-4" in result
    assert any(m.startswith("bedrock/") for m in result)


def test_get_complete_model_list_lists_named_models_before_any_wildcard_route():
    from litellm import Router
    from litellm.proxy.auth.model_checks import get_complete_model_list

    router: Final = Router(
        model_list=[
            {"model_name": "openai/*", "litellm_params": {"model": "openai/*"}},
            {"model_name": "named-chat-model", "litellm_params": {"model": "openai/named-chat-model"}},
        ]
    )

    result: Final = get_complete_model_list(
        key_models=[],
        team_models=[],
        proxy_model_list=["openai/*", "named-chat-model"],
        user_model=None,
        infer_model_from_keys=False,
        return_wildcard_routes=True,
        llm_router=router,
    )

    assert list(itertools.takewhile(lambda model: "*" not in model, result)) == ["named-chat-model"]
    assert "openai/*" in result


def test_get_complete_model_list_includes_wildcard_routes_when_requested():
    from litellm import Router
    from litellm.proxy.auth.model_checks import get_complete_model_list

    router = Router(
        model_list=[
            {
                "model_name": "bedrock/*",
                "litellm_params": {"model": "bedrock/*"},
            },
        ]
    )

    result = get_complete_model_list(
        key_models=[],
        team_models=[],
        proxy_model_list=["bedrock/*"],
        user_model=None,
        infer_model_from_keys=False,
        return_wildcard_routes=True,
        llm_router=router,
    )

    assert result.count("bedrock/*") == 1
    assert any(m.startswith("bedrock/") and m != "bedrock/*" for m in result)


def test_add_known_models_refreshes_models_by_provider_for_wildcard_expansion():
    """models_by_provider was a frozen import-time snapshot of set unions, so cost map
    reloads (which call add_known_models) never reached wildcard expansion until a
    process restart (LIT-4947)."""
    import litellm
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard

    fake_model = "vertex_ai/gemini-lit4947-regression"
    captured_reference = litellm.models_by_provider
    assert fake_model not in litellm.models_by_provider["vertex_ai"]
    try:
        litellm.add_known_models(
            model_cost_map={fake_model: {"litellm_provider": "vertex_ai-language-models", "mode": "chat"}}
        )
        assert fake_model in litellm.models_by_provider["vertex_ai"]
        assert litellm.models_by_provider is captured_reference
        assert fake_model in captured_reference["vertex_ai"]
        assert fake_model in get_known_models_from_wildcard("vertex_ai/*")
    finally:
        litellm.vertex_language_models.discard(fake_model)
        litellm.add_known_models(model_cost_map={})
    assert fake_model not in litellm.models_by_provider["vertex_ai"]


@pytest.mark.parametrize("provider", ("bedrock", "bedrock_converse"))
def test_regional_pricing_rows_do_not_narrow_bedrock_wildcard_discovery(provider: str) -> None:
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard
    from litellm.types.router import LiteLLM_Params

    canonical: Final = "bedrock/anthropic.regional-pricing-test-v1:0"
    regional: Final = "bedrock/us-east-1/anthropic.regional-pricing-test-v1:0"
    with _registered_chat_models({canonical: provider, regional: provider}):
        bare: Final = get_known_models_from_wildcard("bedrock/*", LiteLLM_Params(model="bedrock/*"))
        routed: Final = get_known_models_from_wildcard("bedrock/*", LiteLLM_Params(model="bedrock/us-east-1/*"))

    assert canonical in bare
    assert regional not in bare
    assert sorted(routed) == sorted(bare)


def test_wildcard_lists_a_model_once_when_registered_both_bare_and_provider_prefixed():
    import litellm
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard

    bare: Final = "gpt-dedupe-regression"
    entry: Final = {"litellm_provider": "openai", "mode": "chat"}
    try:
        litellm.register_model({bare: entry, f"openai/{bare}": entry}, persist_across_reloads=False)

        listed: Final = get_known_models_from_wildcard("openai/*")

        assert listed.count(f"openai/{bare}") == 1
    finally:
        litellm.model_cost.pop(bare, None)
        litellm.model_cost.pop(f"openai/{bare}", None)
        litellm.open_ai_chat_completion_models.discard(bare)
        litellm.open_ai_chat_completion_models.discard(f"openai/{bare}")
        litellm.add_known_models(model_cost_map={})


def _is_vertex_ai_label(label: object) -> bool:
    return label == "vertex_ai" or (isinstance(label, str) and label.startswith("vertex_ai-"))


def test_vertex_wildcard_lists_every_vertex_cost_map_row_under_its_callable_id():
    import litellm
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard

    vertex_rows: Final = {
        f"vertex_ai/{name.removeprefix('vertex_ai/')}"
        for name, info in litellm.model_cost.items()
        if _is_vertex_ai_label(info.get("litellm_provider"))
    }
    assert vertex_rows

    listed: Final = set(get_known_models_from_wildcard("vertex_ai/*"))

    assert sorted(vertex_rows - listed) == []


VERTEX_COST_MAP_LABELS: Final = (
    "vertex_ai",
    "vertex_ai-language-models",
    "vertex_ai-vision-models",
    "vertex_ai-chat-models",
    "vertex_ai-code-chat-models",
    "vertex_ai-text-models",
    "vertex_ai-code-text-models",
    "vertex_ai-embedding-models",
    "vertex_ai-anthropic_models",
    "vertex_ai-llama_models",
    "vertex_ai-deepseek_models",
    "vertex_ai-mistral_models",
    "vertex_ai-ai21_models",
    "vertex_ai-image-models",
    "vertex_ai-video-models",
    "vertex_ai-openai_models",
    "vertex_ai-minimax_models",
    "vertex_ai-moonshot_models",
    "vertex_ai-zai_models",
    "vertex_ai-qwen_models",
)


@contextmanager
def _registered_rows(label_per_key: Mapping[str, str]) -> Generator[None, None, None]:
    import litellm

    try:
        litellm.register_model(
            {key: {"litellm_provider": label, "mode": "chat"} for key, label in label_per_key.items()},
            persist_across_reloads=False,
        )
        yield
    finally:
        provider_model_sets: Final = tuple(value for value in vars(litellm).values() if isinstance(value, set))
        for key in label_per_key:
            for provider_models in provider_model_sets:
                provider_models.discard(key)
                provider_models.discard(key.removeprefix("vertex_ai/"))
        litellm.add_known_models(model_cost_map={})


@pytest.mark.parametrize("label", VERTEX_COST_MAP_LABELS)
def test_vertex_wildcard_lists_a_row_registered_under_any_vertex_label(label: str):
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard

    key: Final = f"vertex_ai/fake-{label}-row"
    with _registered_rows({key: label}):
        listed: Final = get_known_models_from_wildcard("vertex_ai/*")

    assert key in listed


@pytest.mark.parametrize(
    ("wildcard_model", "listed_prefix"),
    [("vertex_ai/*", "vertex_ai"), ("my_vertex/*", "my_vertex")],
)
def test_wildcard_keeps_a_publisher_segment_that_names_another_provider(wildcard_model: str, listed_prefix: str):
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard
    from litellm.types.router import LiteLLM_Params

    with _registered_rows(
        {
            "vertex_ai/openai/fake-publisher-maas": "vertex_ai-openai_models",
            "vertex_ai/meta/fake-publisher-maas": "vertex_ai-llama_models",
        }
    ):
        listed: Final = get_known_models_from_wildcard(
            wildcard_model=wildcard_model,
            litellm_params=LiteLLM_Params(model="vertex_ai/*"),
        )

    assert f"{listed_prefix}/openai/fake-publisher-maas" in listed
    assert f"{listed_prefix}/meta/fake-publisher-maas" in listed
    assert f"{listed_prefix}/fake-publisher-maas" not in listed


@pytest.mark.parametrize("provider", ["replicate", "wandb"])
def test_wildcard_lists_each_model_once_under_its_full_owner_id(provider: str):
    import litellm
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard

    full_ids: Final = {
        f"{provider}/{model.removeprefix(f'{provider}/')}" for model in litellm.models_by_provider[provider]
    }
    assert any(model.count("/") > 1 for model in full_ids)

    assert sorted(get_known_models_from_wildcard(f"{provider}/*")) == sorted(full_ids)


def test_get_complete_model_list_drops_no_default_models_sentinel():
    from litellm.proxy.auth.model_checks import get_complete_model_list

    result = get_complete_model_list(
        key_models=["no-default-models", "model-a"],
        team_models=[],
        proxy_model_list=["model-a", "model-b"],
        user_model=None,
        infer_model_from_keys=False,
    )
    assert result == ["model-a"]


def test_get_complete_model_list_sentinel_only_grants_nothing():
    from litellm.proxy.auth.model_checks import get_complete_model_list

    result = get_complete_model_list(
        key_models=["no-default-models"],
        team_models=["no-default-models"],
        proxy_model_list=["model-a", "model-b"],
        user_model=None,
        infer_model_from_keys=False,
    )
    assert result == []


@pytest.fixture
def fresh_available_models_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    import litellm.utils as litellm_utils

    monkeypatch.setattr(litellm_utils, "_model_cache", litellm_utils.AvailableModelsCache())


def test_get_provider_models_admits_providers_without_a_static_catalog():
    from litellm.proxy.auth.model_checks import get_provider_models
    from litellm.types.router import LiteLLM_Params

    result = get_provider_models(
        "hosted_vllm",
        litellm_params=LiteLLM_Params(
            model="hosted_vllm/*",
            api_base="http://upstream:4000",
            api_key="sk-upstream",
        ),
    )

    assert result == []


@pytest.mark.parametrize("wildcard", ["litellm_proxy/*", "team-proxy/*"])
@pytest.mark.usefixtures("fresh_available_models_cache")
@respx.mock
def test_get_complete_model_list_discovers_litellm_proxy_wildcard_models_by_default(
    monkeypatch: pytest.MonkeyPatch, wildcard: str
) -> None:
    import litellm
    from litellm.proxy.auth.model_checks import get_complete_model_list

    monkeypatch.setattr(litellm, "check_provider_endpoint", False)
    catalog: Final = respx.get(
        "http://upstream-discovery.test:4000/gateway/v1/models",
        headers={"Authorization": "Bearer test-upstream-key"},
    ).mock(return_value=httpx.Response(200, json={"data": [{"id": "chat-model"}, {"id": "vendor/chat-model"}]}))
    router: Final = Router(
        model_list=[
            {
                "model_name": wildcard,
                "litellm_params": {
                    "model": "litellm_proxy/*",
                    "api_base": "http://upstream-discovery.test:4000/gateway/v1",
                    "api_key": "test-upstream-key",
                },
            }
        ]
    )
    result: Final = get_complete_model_list(
        key_models=[],
        team_models=[],
        proxy_model_list=list(router.registry().names(kind="group_set")),
        user_model=None,
        infer_model_from_keys=False,
        llm_router=router,
    )

    assert result == [wildcard.replace("*", "chat-model"), wildcard.replace("*", "vendor/chat-model")]
    assert catalog.call_count == 1


@pytest.mark.usefixtures("fresh_available_models_cache")
@respx.mock
def test_litellm_proxy_discovery_cache_is_scoped_to_the_upstream_key_and_gateway(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import litellm
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard
    from litellm.types.router import LiteLLM_Params

    monkeypatch.setattr(litellm, "check_provider_endpoint", False)
    first: Final = respx.get(
        "http://first-proxy.test:4000/v1/models", headers={"Authorization": "Bearer test-first-key"}
    ).mock(return_value=httpx.Response(200, json={"data": [{"id": "first-key-model"}]}))
    second: Final = respx.get(
        "http://first-proxy.test:4000/v1/models", headers={"Authorization": "Bearer test-second-key"}
    ).mock(return_value=httpx.Response(200, json={"data": [{"id": "second-key-model"}]}))
    other_gateway: Final = respx.get(
        "http://other-proxy.test:4000/v1/models", headers={"Authorization": "Bearer test-first-key"}
    ).mock(return_value=httpx.Response(200, json={"data": [{"id": "other-gateway-model"}]}))
    deployment: Final = LiteLLM_Params(
        model="litellm_proxy/*", api_base="http://first-proxy.test:4000/v1", api_key="test-first-key"
    )

    assert get_known_models_from_wildcard("litellm_proxy/*", deployment) == ["litellm_proxy/first-key-model"]
    assert get_known_models_from_wildcard(
        "litellm_proxy/*", deployment.model_copy(update={"api_key": "test-second-key"})
    ) == ["litellm_proxy/second-key-model"]
    assert get_known_models_from_wildcard(
        "litellm_proxy/*", deployment.model_copy(update={"api_base": "http://other-proxy.test:4000/v1"})
    ) == ["litellm_proxy/other-gateway-model"]
    assert get_known_models_from_wildcard("litellm_proxy/*", deployment) == ["litellm_proxy/first-key-model"]
    assert (first.call_count, second.call_count, other_gateway.call_count) == (1, 1, 1)


@pytest.mark.parametrize(
    "endpoint_fields",
    [
        {"base_url": "http://header-relay.test"},
        {"api_base": "", "base_url": "http://header-relay.test"},
    ],
)
@pytest.mark.usefixtures("fresh_available_models_cache")
@respx.mock
def test_provider_endpoint_wildcard_behind_a_relay_that_needs_a_header_keeps_listing_models(
    monkeypatch: pytest.MonkeyPatch, endpoint_fields: Mapping[str, str]
) -> None:
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard
    from litellm.types.router import LiteLLM_Params

    monkeypatch.setattr(litellm, "check_provider_endpoint", True)
    for env_var in ("ANTHROPIC_API_BASE", "ANTHROPIC_BASE_URL"):
        monkeypatch.delenv(env_var, raising=False)
    catalog: Final = {"data": [{"id": "relay-reachable-model-r"}], "has_more": False}
    respx.get("http://header-relay.test/v1/models").mock(
        side_effect=lambda request: (
            httpx.Response(200, json=catalog)
            if request.headers.get("x-relay-auth") == "relay-secret"
            else httpx.Response(401)
        )
    )
    respx.get("https://api.anthropic.com/v1/models").mock(return_value=httpx.Response(200, json=catalog))

    listed: Final = get_known_models_from_wildcard(
        "anthropic/*",
        LiteLLM_Params(
            model="anthropic/*",
            api_key="provider-key",
            extra_headers={"X-Relay-Auth": "relay-secret"},
            **endpoint_fields,
        ),
    )

    assert listed == ["anthropic/relay-reachable-model-r"]


@pytest.mark.parametrize(
    ("provider", "versioned_base", "models_url", "listing"),
    [
        ("xai", "https://api.x.ai/v1", "https://api.x.ai/v1/models", {"data": [{"id": "provider-model-v"}]}),
        (
            "gemini",
            "https://generativelanguage.googleapis.com/v1beta",
            "https://generativelanguage.googleapis.com/v1beta/models",
            {"models": [{"name": "models/provider-model-v"}]},
        ),
    ],
)
@pytest.mark.usefixtures("fresh_available_models_cache")
@respx.mock
def test_wildcard_at_the_versioned_api_base_chat_calls_discovers_the_provider_models(
    monkeypatch: pytest.MonkeyPatch,
    provider: str,
    versioned_base: str,
    models_url: str,
    listing: Mapping[str, object],
) -> None:
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard
    from litellm.types.router import LiteLLM_Params

    monkeypatch.setattr(litellm, "check_provider_endpoint", True)
    for env_var in ("XAI_API_BASE", "GEMINI_API_BASE"):
        monkeypatch.delenv(env_var, raising=False)
    catalog: Final = respx.get(models_url).mock(return_value=httpx.Response(200, json=listing))

    listed: Final = get_known_models_from_wildcard(
        f"{provider}/*", LiteLLM_Params(model=f"{provider}/*", api_key="provider-key", api_base=versioned_base)
    )

    assert listed == [f"{provider}/provider-model-v"]
    assert catalog.call_count == 1


@pytest.mark.usefixtures("fresh_available_models_cache")
@respx.mock
def test_undeployed_litellm_proxy_wildcard_does_not_list_the_environment_gateway(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import litellm
    from litellm.proxy.auth.model_checks import get_complete_model_list

    monkeypatch.setattr(litellm, "check_provider_endpoint", False)
    monkeypatch.setenv("LITELLM_PROXY_API_BASE", "http://environment-proxy.test:4000")
    monkeypatch.setenv("LITELLM_PROXY_API_KEY", "test-environment-key")
    catalog: Final = respx.get("http://environment-proxy.test:4000/v1/models").mock(
        return_value=httpx.Response(200, json={"data": [{"id": "environment-only-model"}]})
    )
    listed: Final = get_complete_model_list(
        key_models=["litellm_proxy/*"],
        team_models=[],
        proxy_model_list=[],
        user_model=None,
        infer_model_from_keys=False,
        llm_router=Router(model_list=[]),
    )

    assert (listed, catalog.call_count) == ([], 0)


def test_get_provider_models_returns_none_for_an_unknown_provider():
    from litellm.proxy.auth.model_checks import get_provider_models

    assert get_provider_models("not-a-real-provider") is None


def test_transcribe_is_a_known_provider_for_wildcard_expansion():
    import litellm
    from litellm.proxy.auth.model_checks import (
        get_known_models_from_wildcard,
        get_provider_models,
    )

    assert "transcribe" in litellm.models_by_provider
    assert "transcribe/StartTranscriptionJob" in litellm.models_by_provider["transcribe"]
    assert get_provider_models("transcribe") == ["transcribe/StartTranscriptionJob"]
    assert get_known_models_from_wildcard("transcribe/*") == ["transcribe/StartTranscriptionJob"]


@respx.mock
def test_partial_bedrock_wildcard_filters_the_discovered_ids(monkeypatch: pytest.MonkeyPatch) -> None:
    import litellm
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard
    from litellm.types.router import LiteLLM_Params

    monkeypatch.setattr(litellm, "check_provider_endpoint", True)
    monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
    region: Final = "ap-south-1"
    respx.get(
        f"https://bedrock.{region}.amazonaws.com/foundation-models", params={"byInferenceType": "ON_DEMAND"}
    ).mock(
        return_value=httpx.Response(
            200,
            json={
                "modelSummaries": [
                    {"modelId": "anthropic.claude-haiku-4-5-20251001-v1:0"},
                    {"modelId": "amazon.nova-micro-v1:0"},
                ]
            },
        )
    )
    respx.get(
        f"https://bedrock.{region}.amazonaws.com/inference-profiles", params={"typeEquals": "SYSTEM_DEFINED"}
    ).mock(
        return_value=httpx.Response(
            200,
            json={
                "inferenceProfileSummaries": [
                    {"inferenceProfileId": "us.anthropic.claude-haiku-4-5-20251001-v1:0", "status": "ACTIVE"}
                ]
            },
        )
    )
    deployment: Final = LiteLLM_Params(
        model="bedrock/anthropic.*",
        aws_access_key_id="AKIAPARTIALWILDCARD",
        aws_secret_access_key="partial-wildcard-secret",
        aws_region_name=region,
    )

    assert get_known_models_from_wildcard("bedrock/anthropic.*", deployment) == [
        "bedrock/anthropic.claude-haiku-4-5-20251001-v1:0"
    ]


@respx.mock
def test_partial_bedrock_wildcard_lists_nothing_when_no_discovered_id_carries_its_prefix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import litellm
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard
    from litellm.types.router import LiteLLM_Params

    monkeypatch.setattr(litellm, "check_provider_endpoint", True)
    monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
    region: Final = "ap-southeast-2"
    respx.get(
        f"https://bedrock.{region}.amazonaws.com/foundation-models", params={"byInferenceType": "ON_DEMAND"}
    ).mock(return_value=httpx.Response(200, json={"modelSummaries": [{"modelId": "amazon.nova-micro-v1:0"}]}))
    respx.get(
        f"https://bedrock.{region}.amazonaws.com/inference-profiles", params={"typeEquals": "SYSTEM_DEFINED"}
    ).mock(
        return_value=httpx.Response(
            200,
            json={
                "inferenceProfileSummaries": [
                    {"inferenceProfileId": "us.anthropic.claude-haiku-4-5-20251001-v1:0", "status": "ACTIVE"}
                ]
            },
        )
    )
    deployment: Final = LiteLLM_Params(
        model="bedrock/anthropic.*",
        aws_access_key_id="AKIAPROFILEONLYACCOUNT",
        aws_secret_access_key="profile-only-secret",
        aws_region_name=region,
    )

    assert get_known_models_from_wildcard("bedrock/anthropic.*", deployment) == []


@pytest.mark.parametrize(
    ("wildcard", "deployment_model", "listed_ids"),
    [
        (
            "openrouter/*",
            "openrouter/*",
            ["openrouter/openai/gpt-5.4-mini", "openrouter/anthropic/claude-haiku-5-5"],
        ),
        ("or-team/*", "openrouter/*", ["or-team/openai/gpt-5.4-mini", "or-team/anthropic/claude-haiku-5-5"]),
        ("openrouter/openai/*", "openrouter/openai/*", ["openrouter/openai/gpt-5.4-mini"]),
        ("*", "openrouter/*", ["openai/gpt-5.4-mini", "anthropic/claude-haiku-5-5"]),
    ],
)
@respx.mock
def test_openrouter_wildcard_lists_the_live_catalog_with_each_vendor_namespace(
    monkeypatch: pytest.MonkeyPatch, wildcard: str, deployment_model: str, listed_ids: list[str]
) -> None:
    import litellm
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard
    from litellm.types.router import LiteLLM_Params

    monkeypatch.setattr(litellm, "check_provider_endpoint", True)
    monkeypatch.delenv("OPENROUTER_API_BASE", raising=False)
    respx.get("https://openrouter.ai/api/v1/models/user").mock(
        return_value=httpx.Response(
            200, json={"data": [{"id": "openai/gpt-5.4-mini"}, {"id": "anthropic/claude-haiku-5-5"}]}
        )
    )

    assert (
        get_known_models_from_wildcard(wildcard, LiteLLM_Params(model=deployment_model, api_key=f"sk-or-{wildcard}"))
        == listed_ids
    )


@respx.mock
def test_key_granted_openrouter_wildcard_without_an_openrouter_deployment_lists_no_environment_catalog(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import litellm
    from litellm import Router
    from litellm.proxy.auth.model_checks import get_complete_model_list

    monkeypatch.setattr(litellm, "check_provider_endpoint", True)
    monkeypatch.setenv("OPENROUTER_API_KEY", "sk-or-environment-only")
    catalog: Final = respx.get("https://openrouter.ai/api/v1/models/user").mock(
        return_value=httpx.Response(200, json={"data": [{"id": "anthropic/claude-haiku-5-5"}]})
    )
    router: Final = Router(
        model_list=[{"model_name": "or-team/*", "litellm_params": {"model": "openrouter/*", "api_key": "sk-or-team"}}]
    )

    listed: Final = get_complete_model_list(
        key_models=["openrouter/*"],
        team_models=[],
        proxy_model_list=router.model_names,
        user_model=None,
        infer_model_from_keys=False,
        llm_router=router,
    )

    assert (listed, catalog.call_count) == ([], 0)


@respx.mock
def test_key_granted_hosted_vllm_wildcard_without_a_hosted_vllm_deployment_lists_no_environment_server(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import litellm
    from litellm import Router
    from litellm.proxy.auth.model_checks import get_complete_model_list

    monkeypatch.setattr(litellm, "check_provider_endpoint", True)
    monkeypatch.setenv("HOSTED_VLLM_API_BASE", "http://hosted-vllm-environment-only.test:8000/v1")
    environment_server: Final = respx.get("http://hosted-vllm-environment-only.test:8000/v1/models").mock(
        return_value=httpx.Response(200, json={"data": [{"id": "qwen2.5"}]})
    )
    router: Final = Router(
        model_list=[
            {
                "model_name": "vllm-team/*",
                "litellm_params": {"model": "hosted_vllm/*", "api_base": "http://vllm-team.test:8000/v1"},
            }
        ]
    )

    listed: Final = get_complete_model_list(
        key_models=["hosted_vllm/*"],
        team_models=[],
        proxy_model_list=router.model_names,
        user_model=None,
        infer_model_from_keys=False,
        llm_router=router,
    )

    assert (listed, environment_server.call_count) == ([], 0)


@contextmanager
def _openai_catalog_behind_a_catch_all(
    monkeypatch: pytest.MonkeyPatch, concrete_name: str, concrete_model_info: Mapping[str, str]
) -> Generator[Router, None, None]:
    import litellm

    monkeypatch.setattr(litellm, "check_provider_endpoint", True)
    monkeypatch.delenv("OPENAI_API_BASE", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    with respx.mock(assert_all_called=False) as respx_mock:
        respx_mock.get("https://api.openai.com/v1/models").mock(
            return_value=httpx.Response(200, json={"data": [{"id": "gpt-4o"}, {"id": "gpt-4o-mini"}]})
        )
        yield Router(
            model_list=[
                {"model_name": "*", "litellm_params": {"model": "openai/*", "api_key": "sk-openai-catch-all"}},
                {
                    "model_name": concrete_name,
                    "litellm_params": {"model": "openrouter/openai/gpt-4o", "api_key": "sk-or-gpt-4o"},
                    "model_info": dict(concrete_model_info),
                },
            ]
        )


@pytest.mark.parametrize(
    ("concrete_name", "concrete_model_info", "team_id"),
    [
        ("gpt-4o", {}, None),
        ("model_name_team-x_gpt-4o", {"team_id": "team-x", "team_public_model_name": "gpt-4o"}, "team-x"),
    ],
)
def test_catch_all_wildcard_lists_a_name_a_concrete_deployment_serves_once(
    monkeypatch: pytest.MonkeyPatch, concrete_name: str, concrete_model_info: Mapping[str, str], team_id: str | None
) -> None:
    from litellm.proxy.auth.model_checks import get_complete_model_list

    with _openai_catalog_behind_a_catch_all(monkeypatch, concrete_name, concrete_model_info) as router:
        listed: Final = get_complete_model_list(
            key_models=[],
            team_models=[],
            proxy_model_list=router.get_model_names(team_id=team_id),
            user_model=None,
            infer_model_from_keys=False,
            llm_router=router,
            team_id=team_id,
        )

    assert sorted(listed) == ["gpt-4o", "gpt-4o-mini"]


def test_catch_all_wildcard_model_info_keeps_only_the_concrete_row_for_a_deployed_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.auth.model_checks import expand_wildcard_deployments_for_model_info

    with _openai_catalog_behind_a_catch_all(monkeypatch, "gpt-4o", {}) as router:
        rows: Final = expand_wildcard_deployments_for_model_info(
            [dict(deployment) for deployment in router.get_model_list() or ()], llm_router=router
        )

    assert sorted((row["model_name"], row["litellm_params"]["model"]) for row in rows) == [
        ("gpt-4o", "openrouter/openai/gpt-4o"),
        ("gpt-4o-mini", "openai/gpt-4o-mini"),
    ]


@contextmanager
def _openrouter_catalog_beside_a_named_deployment(
    monkeypatch: pytest.MonkeyPatch,
    wildcard_name: str,
    named: str,
    catalog: tuple[str, ...] = ("openai/gpt-5.4-mini", "anthropic/claude-haiku-5-5"),
    wildcard_key: str | None = None,
) -> Generator[Router, None, None]:
    import litellm

    monkeypatch.setattr(litellm, "check_provider_endpoint", True)
    monkeypatch.delenv("OPENROUTER_API_BASE", raising=False)
    with respx.mock(assert_all_called=False) as respx_mock:
        respx_mock.get("https://openrouter.ai/api/v1/models/user").mock(
            return_value=httpx.Response(200, json={"data": [{"id": catalog_id} for catalog_id in catalog]})
        )
        yield Router(
            model_list=[
                {
                    "model_name": wildcard_name,
                    "litellm_params": {
                        "model": "openrouter/*",
                        "api_key": wildcard_key or f"sk-or-wildcard-{wildcard_name}",
                    },
                },
                {
                    "model_name": named,
                    "litellm_params": {"model": "openrouter/openai/gpt-5.4-mini", "api_key": "sk-or-named"},
                },
            ]
        )


@pytest.mark.parametrize(
    ("wildcard_name", "named"),
    [("openrouter/*", "openrouter/openai/gpt-5.4-mini"), ("or-team/*", "or-team/openai/gpt-5.4-mini")],
)
def test_provider_wildcard_lists_a_name_a_named_deployment_serves_once(
    monkeypatch: pytest.MonkeyPatch, wildcard_name: str, named: str
) -> None:
    from litellm.proxy.auth.model_checks import expand_wildcard_deployments_for_model_info, get_complete_model_list

    with _openrouter_catalog_beside_a_named_deployment(monkeypatch, wildcard_name, named) as router:
        listed: Final = get_complete_model_list(
            key_models=[],
            team_models=[],
            proxy_model_list=list(router.model_names),
            user_model=None,
            infer_model_from_keys=False,
            llm_router=router,
        )
        rows: Final = expand_wildcard_deployments_for_model_info(
            [dict(deployment) for deployment in router.get_model_list() or ()], llm_router=router
        )

    vendor_prefix: Final = wildcard_name.removesuffix("*")
    assert sorted(listed) == [f"{vendor_prefix}anthropic/claude-haiku-5-5", named]
    assert sorted((row["model_name"], row["litellm_params"]["api_key"]) for row in rows) == [
        (f"{vendor_prefix}anthropic/claude-haiku-5-5", f"sk-or-wildcard-{wildcard_name}"),
        (named, "sk-or-named"),
    ]


@pytest.mark.parametrize(
    ("wildcard_name", "named"),
    [("openrouter/*", "openrouter/openai/gpt-5.4-mini"), ("or-team/*", "or-team/openai/gpt-5.4-mini")],
)
def test_provider_wildcard_whose_whole_catalog_is_deployed_by_name_shows_only_the_named_row(
    monkeypatch: pytest.MonkeyPatch, wildcard_name: str, named: str
) -> None:
    from litellm.proxy.auth.model_checks import expand_wildcard_deployments_for_model_info

    with _openrouter_catalog_beside_a_named_deployment(
        monkeypatch,
        wildcard_name,
        named,
        catalog=("openai/gpt-5.4-mini",),
        wildcard_key=f"sk-or-one-model-{wildcard_name}",
    ) as router:
        rows: Final = expand_wildcard_deployments_for_model_info(
            [dict(deployment) for deployment in router.get_model_list() or ()], llm_router=router
        )

    assert [(row["model_name"], row["litellm_params"]["api_key"]) for row in rows] == [(named, "sk-or-named")]


@respx.mock
def test_custom_prefix_that_starts_a_discovered_id_still_prefixes_every_listed_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import litellm
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard
    from litellm.types.router import LiteLLM_Params

    monkeypatch.setattr(litellm, "check_provider_endpoint", True)
    monkeypatch.delenv("AWS_BEARER_TOKEN_BEDROCK", raising=False)
    region: Final = "ca-central-1"
    respx.get(
        f"https://bedrock.{region}.amazonaws.com/foundation-models", params={"byInferenceType": "ON_DEMAND"}
    ).mock(
        return_value=httpx.Response(
            200,
            json={
                "modelSummaries": [
                    {"modelId": "anthropic.claude-haiku-4-5-20251001-v1:0"},
                    {"modelId": "amazon.nova-micro-v1:0"},
                ]
            },
        )
    )
    respx.get(
        f"https://bedrock.{region}.amazonaws.com/inference-profiles", params={"typeEquals": "SYSTEM_DEFINED"}
    ).mock(
        return_value=httpx.Response(
            200,
            json={
                "inferenceProfileSummaries": [
                    {"inferenceProfileId": "us.anthropic.claude-haiku-4-5-20251001-v1:0", "status": "ACTIVE"}
                ]
            },
        )
    )
    deployment: Final = LiteLLM_Params(
        model="bedrock/*",
        aws_access_key_id="AKIACUSTOMPREFIXACCOUNT",
        aws_secret_access_key="custom-prefix-secret",
        aws_region_name=region,
    )

    assert get_known_models_from_wildcard("anthropic/*", deployment) == [
        "anthropic/amazon.nova-micro-v1:0",
        "anthropic/anthropic.claude-haiku-4-5-20251001-v1:0",
        "anthropic/us.anthropic.claude-haiku-4-5-20251001-v1:0",
    ]


@contextmanager
def _registered_chat_models(provider_by_model: Mapping[str, str]) -> Generator[None, None, None]:
    import litellm

    litellm.register_model(
        {model: {"litellm_provider": provider, "mode": "chat"} for model, provider in provider_by_model.items()},
        persist_across_reloads=False,
    )
    try:
        yield
    finally:
        provider_model_sets: Final = tuple(known for known in vars(litellm).values() if isinstance(known, set))
        for model in provider_by_model:
            litellm.model_cost.pop(model, None)
            for provider_models in provider_model_sets:
                provider_models.discard(model)
        litellm.add_known_models(model_cost_map={})


@pytest.mark.parametrize(
    ("wildcard", "deployment_model", "catalog", "expected"),
    [
        pytest.param(
            "cloudflare/@cf/partial-wildcard-org/*",
            "cloudflare/@cf/partial-wildcard-org/*",
            ("cloudflare/@cf/partial-wildcard-org/model-a", "cloudflare/@hf/partial-wildcard-org/model-b"),
            ["cloudflare/@cf/partial-wildcard-org/model-a"],
            id="prefixed-catalog-with-deployment",
        ),
        pytest.param(
            "cloudflare/@cf/partial-wildcard-org/*",
            None,
            ("cloudflare/@cf/partial-wildcard-org/model-a", "cloudflare/@hf/partial-wildcard-org/model-b"),
            ["cloudflare/@cf/partial-wildcard-org/model-a"],
            id="prefixed-catalog-without-deployment",
        ),
        pytest.param(
            "gemini/gemini-partial-wildcard-9*",
            "gemini/gemini-partial-wildcard-9*",
            (
                "gemini-partial-wildcard-9-flash",
                "gemini/gemini-partial-wildcard-9-pro",
                "gemini/gemini-other-partial-wildcard-9",
            ),
            ["gemini/gemini-partial-wildcard-9-flash", "gemini/gemini-partial-wildcard-9-pro"],
            id="mixed-bare-and-prefixed-catalog",
        ),
    ],
)
def test_partial_wildcard_lists_catalog_ids_stored_with_the_provider_prefix(
    wildcard: str, deployment_model: str | None, catalog: tuple[str, ...], expected: list[str]
) -> None:
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard
    from litellm.types.router import LiteLLM_Params

    provider: Final = wildcard.split("/", 1)[0]
    deployment: Final = None if deployment_model is None else LiteLLM_Params(model=deployment_model)
    with _registered_chat_models(dict.fromkeys(catalog, provider)):
        listed: Final = get_known_models_from_wildcard(wildcard, deployment)

    assert sorted(listed) == expected


@pytest.mark.parametrize(
    ("provider", "routing_segment"),
    [
        ("bedrock", "converse"),
        ("bedrock", "us-east-1"),
        ("bedrock", "deepseek_r1"),
        ("openai", "responses"),
        ("openai", "chat_completions"),
        ("azure", "o_series"),
        ("vertex_ai", "gemini"),
        ("cohere", "v1"),
        ("cohere", "v2"),
        ("cohere_chat", "v1"),
        ("cohere_chat", "v2"),
        ("black_forest_labs", "unread-segment"),
        ("aws_polly", "unread-segment"),
        ("scaledown", "unread-segment"),
        ("stability", "unread-segment"),
        ("microsoft_365_copilot", "unread-segment"),
        ("reducto", "unread-segment"),
        ("transcribe", "unread-segment"),
        ("azure_ai", "model_router"),
        ("azure_ai", "model-router"),
        ("azure_ai", "speech"),
    ],
)
def test_routing_segment_lists_the_same_catalog_ids_as_the_bare_provider_wildcard(
    provider: str, routing_segment: str
) -> None:
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard
    from litellm.types.router import LiteLLM_Params

    bare_listing: Final = get_known_models_from_wildcard(f"{provider}/*", LiteLLM_Params(model=f"{provider}/*"))
    routed_listing: Final = get_known_models_from_wildcard(
        f"{provider}/*", LiteLLM_Params(model=f"{provider}/{routing_segment}/*")
    )

    assert bare_listing
    assert sorted(routed_listing) == sorted(bare_listing)


@pytest.mark.parametrize(
    "provider",
    [
        "deepinfra",
        "novita",
        "fireworks_ai",
        "hyperbolic",
        "nscale",
        "baseten",
        "groq",
        "sambanova",
        "nvidia_nim",
        "featherless_ai",
        "anthropic",
        "watsonx",
        "openai",
        "cohere",
        "cohere_chat",
    ],
)
def test_wildcard_over_an_org_the_catalog_lacks_lists_no_catalog_id(provider: str) -> None:
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard
    from litellm.types.router import LiteLLM_Params

    with _registered_chat_models({f"{provider}/unknown-org-route-org/model-u": provider}):
        listed_under_known_org: Final = get_known_models_from_wildcard(
            f"{provider}/*", LiteLLM_Params(model=f"{provider}/unknown-org-route-org/*")
        )
        listed_under_unknown_org: Final = get_known_models_from_wildcard(
            f"{provider}/*", LiteLLM_Params(model=f"{provider}/unknown-org-route-missing-org/*")
        )

    assert listed_under_known_org == [f"{provider}/model-u"]
    assert listed_under_unknown_org == []


@pytest.mark.parametrize(
    "endpoint_fields",
    [
        {"api_base": "https://gateway.example.test/v1"},
        {"base_url": "https://gateway.example.test/v1"},
        {"api_base": "", "base_url": "https://gateway.example.test/v1"},
    ],
)
@pytest.mark.parametrize("provider", ["openai", "anthropic", "gemini", "fireworks_ai", "deepseek"])
def test_wildcard_over_a_namespace_behind_a_custom_api_base_lists_the_bare_wildcard_ids(
    provider: str, endpoint_fields: Mapping[str, str]
) -> None:
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard
    from litellm.types.router import LiteLLM_Params

    with _registered_chat_models({f"{provider}/gateway-namespace-model-g": provider}):
        bare_listing: Final = get_known_models_from_wildcard(f"{provider}/*", LiteLLM_Params(model=f"{provider}/*"))
        behind_a_gateway: Final = get_known_models_from_wildcard(
            f"{provider}/*", LiteLLM_Params(model=f"{provider}/gateway-namespace/*", **endpoint_fields)
        )
        straight_to_the_provider: Final = get_known_models_from_wildcard(
            f"{provider}/*", LiteLLM_Params(model=f"{provider}/gateway-namespace/*")
        )

    assert f"{provider}/gateway-namespace-model-g" in bare_listing
    assert sorted(behind_a_gateway) == sorted(bare_listing)
    assert straight_to_the_provider == []


@pytest.mark.parametrize(
    ("provider", "env_var"),
    [
        ("openai", "OPENAI_BASE_URL"),
        ("openai", "OPENAI_API_BASE"),
        ("anthropic", "ANTHROPIC_BASE_URL"),
        ("fireworks_ai", "FIREWORKS_API_BASE"),
        ("deepseek", "DEEPSEEK_API_BASE"),
        ("nvidia_nim", "NVIDIA_NIM_API_BASE"),
        ("text-completion-openai", "OPENAI_BASE_URL"),
        ("cohere_chat", "COHERE_API_BASE"),
        ("ollama_chat", "OLLAMA_API_BASE"),
        ("friendliai", "FRIENDLI_API_BASE"),
        ("volcengine", "ARK_API_BASE"),
        ("databricks", "DATABRICKS_HOST"),
        ("deepseek", "DEEPSEEK_ANTHROPIC_API_BASE"),
        ("tencent", "TENCENT_ANTHROPIC_API_BASE"),
        ("mistral", "MISTRAL_AZURE_API_BASE"),
        ("chatgpt", "OPENAI_CHATGPT_API_BASE"),
        ("xai", "XAI_OAUTH_API_BASE"),
        ("gradient_ai", "GRADIENT_AI_AGENT_ENDPOINT"),
        ("datarobot", "DATAROBOT_ENDPOINT"),
    ],
)
def test_wildcard_over_a_namespace_behind_a_gateway_set_in_the_env_lists_the_bare_wildcard_ids(
    provider: str, env_var: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard
    from litellm.types.router import LiteLLM_Params

    with _registered_chat_models({f"{provider}/env-gateway-namespace-model-g": provider}):
        bare_listing: Final = get_known_models_from_wildcard(f"{provider}/*", LiteLLM_Params(model=f"{provider}/*"))
        straight_to_the_provider: Final = get_known_models_from_wildcard(
            f"{provider}/*", LiteLLM_Params(model=f"{provider}/env-gateway-namespace/*")
        )
        monkeypatch.setenv(env_var, "https://gateway.example.test/v1")
        behind_a_gateway: Final = get_known_models_from_wildcard(
            f"{provider}/*", LiteLLM_Params(model=f"{provider}/env-gateway-namespace/*")
        )

    assert straight_to_the_provider == []
    assert bare_listing
    assert sorted(behind_a_gateway) == sorted(bare_listing)


def test_wildcard_over_a_namespace_behind_the_global_api_base_lists_the_bare_wildcard_ids(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import litellm
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard
    from litellm.types.router import LiteLLM_Params

    with _registered_chat_models({"openai/global-gateway-namespace-model-g": "openai"}):
        bare_listing: Final = get_known_models_from_wildcard("openai/*", LiteLLM_Params(model="openai/*"))
        monkeypatch.setattr(litellm, "api_base", "https://gateway.example.test/v1")
        behind_a_gateway: Final = get_known_models_from_wildcard(
            "openai/*", LiteLLM_Params(model="openai/global-gateway-namespace/*")
        )

    assert "openai/global-gateway-namespace-model-g" in bare_listing
    assert sorted(behind_a_gateway) == sorted(bare_listing)


@pytest.mark.parametrize("provider", ["together_ai", "azure_ai", "watsonx"])
def test_wildcard_over_an_unknown_org_behind_the_providers_own_api_base_lists_no_catalog_id(
    provider: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard
    from litellm.types.router import LiteLLM_Params

    api_base: Final = "https://tenant-resource.example.test"
    monkeypatch.setenv(f"{provider.upper()}_API_BASE", api_base)
    with _registered_chat_models({f"{provider}/tenant-org/model-t": provider}):
        listed_under_known_org: Final = get_known_models_from_wildcard(
            f"{provider}/*", LiteLLM_Params(model=f"{provider}/tenant-org/*", api_base=api_base)
        )
        listed_under_unknown_org: Final = get_known_models_from_wildcard(
            f"{provider}/*", LiteLLM_Params(model=f"{provider}/tenant-missing-org/*", api_base=api_base)
        )

    assert listed_under_known_org == [f"{provider}/model-t"]
    assert listed_under_unknown_org == []


@pytest.mark.parametrize(
    ("provider", "route"),
    [
        ("fireworks_ai", "routers"),
        ("azure_ai", "model_router"),
        ("azure_ai", "model-router"),
        ("openai", "chat_completions"),
        ("cohere", "v2"),
        ("cohere_chat", "v2"),
    ],
)
def test_wildcard_over_an_unknown_org_beneath_an_exempt_route_lists_no_catalog_id(provider: str, route: str) -> None:
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard
    from litellm.types.router import LiteLLM_Params

    listed: Final = get_known_models_from_wildcard(
        f"{provider}/*", LiteLLM_Params(model=f"{provider}/{route}/unknown-org-route-missing-org/*")
    )

    assert listed == []


@pytest.mark.parametrize(
    "route", ["routers", "firerouter", "firerouter/kimi-k3", "routers/firerouter", "routers/firerouter/kimi-k3"]
)
def test_fireworks_router_wildcard_lists_the_bare_wildcard_ids_except_full_resource_paths(route: str) -> None:
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard
    from litellm.types.router import LiteLLM_Params

    resource_path_id: Final = "fireworks_ai/accounts/fireworks/models/router-route-model-r"
    short_id: Final = "fireworks_ai/router-route-model-s"
    with _registered_chat_models({resource_path_id: "fireworks_ai", short_id: "fireworks_ai"}):
        bare_listing: Final = get_known_models_from_wildcard("fireworks_ai/*", LiteLLM_Params(model="fireworks_ai/*"))
        router_listing: Final = get_known_models_from_wildcard(
            "fireworks_ai/*", LiteLLM_Params(model=f"fireworks_ai/{route}/*")
        )

    assert {resource_path_id, short_id} <= set(bare_listing)
    assert sorted(router_listing) == sorted(
        listed_id for listed_id in bare_listing if not listed_id.startswith("fireworks_ai/accounts/")
    )


def test_provider_wildcard_lists_cost_map_models_but_not_pricing_tiers() -> None:
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard

    model_id: Final = "together_ai/partial-wildcard-org/model-t"
    pricing_tier: Final = "together-ai-partial-wildcard-tier"
    with _registered_chat_models({model_id: "together_ai", pricing_tier: "together_ai"}):
        listed: Final = get_known_models_from_wildcard("together_ai/*")

    assert model_id in listed
    assert [listed_id for listed_id in listed if pricing_tier in listed_id] == []


def test_provider_wildcard_stops_listing_a_cost_map_model_once_it_is_retired() -> None:
    import litellm
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard

    model_id: Final = "together_ai/partial-wildcard-org/model-retired"
    with _registered_chat_models({model_id: "together_ai"}):
        listed_while_served: Final = get_known_models_from_wildcard("together_ai/*")
        litellm.add_known_models({model_id: {"litellm_provider": "together_ai", "deprecation_date": "2000-01-01"}})
        listed_once_retired: Final = get_known_models_from_wildcard("together_ai/*")

    assert model_id in listed_while_served
    assert model_id not in listed_once_retired


_ROUTE_CF_ID: Final = "cloudflare/@cf/partial-route-org/model-a-instruct"
_ROUTE_CF_SUFFIXED_ID: Final = "cloudflare/@cf/partial-route-org/model-b-instruct-v2"
_ROUTE_HF_ID: Final = "cloudflare/@hf/partial-route-org/model-c"
_ROUTE_GEMINI_ID: Final = "gemini-partial-route-9-flash"
_ROUTE_OPENAI_ID: Final = "gpt-partial-route-9-mini"
_ROUTE_BEDROCK_ID: Final = "anthropic.partial-route-9-v1:0"
_ROUTE_TOGETHER_ID: Final = "together_ai/partial-route-org/model-t"
_ROUTE_CF_IDS: Final = {_ROUTE_CF_ID, _ROUTE_CF_SUFFIXED_ID}


@pytest.mark.parametrize(
    ("model_name", "deployment_model", "key_model", "reachable"),
    [
        pytest.param("cloudflare/@cf/*", "cloudflare/@cf/*", None, _ROUTE_CF_IDS, id="filter"),
        pytest.param(
            "cloudflare/@cf/*-instruct", "cloudflare/@cf/*-instruct", None, {_ROUTE_CF_ID}, id="filter-with-suffix"
        ),
        pytest.param(
            "cloudflare/@cf/*",
            "cloudflare/*",
            None,
            {*_ROUTE_CF_IDS, _ROUTE_HF_ID},
            id="alias-whose-prefix-matches-catalog-ids",
        ),
        pytest.param("cloudflare/team-*", "cloudflare/*", None, {*_ROUTE_CF_IDS, _ROUTE_HF_ID}, id="alias"),
        pytest.param("cloudflare/cf-*", "cloudflare/@cf/*", None, _ROUTE_CF_IDS, id="alias-over-partial-deployment"),
        pytest.param("my-cf/*", "cloudflare/@cf/*", None, _ROUTE_CF_IDS, id="bare-alias-over-partial-deployment"),
        pytest.param(
            "cloudflare/team-*", "cloudflare/@cf/*/*", None, set(), id="alias-with-fewer-wildcards-than-its-deployment"
        ),
        pytest.param("partial-route-v/*/*", "cloudflare/@cf/*/*", None, _ROUTE_CF_IDS, id="multi-wildcard-alias"),
        pytest.param(
            "partial-route-v/*-*", "cloudflare/@cf/*/*", None, set(), id="multi-wildcard-alias-routing-splits-elsewhere"
        ),
        pytest.param(
            "partial-route-team/*", "openai/gpt-partial-route-9*", None, set(), id="alias-over-mid-word-deployment"
        ),
        pytest.param(
            "team/gpt-partial-route-9*",
            "openai/gpt-partial-route-9*",
            None,
            {f"openai/{_ROUTE_OPENAI_ID}"},
            id="alias-repeating-the-deployment-partial-word",
        ),
        pytest.param(
            "team/gpt-partial-route-9-prod*",
            "openai/gpt-partial-route-9*",
            None,
            {f"openai/{_ROUTE_OPENAI_ID}"},
            id="alias-extending-the-deployment-partial-word",
        ),
        pytest.param(
            "partial-route-g/*",
            "gemini/gemini-partial-route-*",
            None,
            {_ROUTE_GEMINI_ID},
            id="alias-over-deployment-cut-at-a-word-boundary",
        ),
        pytest.param(
            "cloudflare/*", "cloudflare/*", "cloudflare/@cf/*", _ROUTE_CF_IDS, id="key-filter-over-provider-wildcard"
        ),
        pytest.param("gemini/gemini-*", "gemini/*", None, {_ROUTE_GEMINI_ID}, id="alias-over-bare-id"),
        pytest.param(
            "gemini/*", "gemini/*", "gemini/gemini-partial-route-9*", {_ROUTE_GEMINI_ID}, id="key-filter-over-bare-id"
        ),
        pytest.param(
            "openai/*", "openai/responses/*", None, {f"openai/responses/{_ROUTE_OPENAI_ID}"}, id="responses-route"
        ),
        pytest.param(
            "openai/*",
            "openai/responses/*",
            "openai/gpt-partial-route-9*",
            {f"openai/responses/{_ROUTE_OPENAI_ID}"},
            id="key-filter-over-responses-route",
        ),
        pytest.param(
            "bedrock/*", "bedrock/converse/*", None, {f"bedrock/converse/{_ROUTE_BEDROCK_ID}"}, id="converse-route"
        ),
        pytest.param(
            "openai/partial-route-org/*",
            "openai/partial-route-org/*",
            None,
            set(),
            id="same-name-namespace-the-catalog-lacks",
        ),
        pytest.param(
            "together/*", "together_ai/partial-route-missing-org/*", None, set(), id="alias-over-org-the-catalog-lacks"
        ),
        pytest.param(
            "openai/*",
            "openai/chat_completions/*",
            None,
            {f"openai/chat_completions/{_ROUTE_OPENAI_ID}"},
            id="chat-completions-bridge-route",
        ),
        pytest.param(
            "bedrock/*", "bedrock/llama/*", None, {f"bedrock/llama/{_ROUTE_BEDROCK_ID}"}, id="invoke-format-route"
        ),
        pytest.param(
            "together/*",
            "together_ai/partial-route-org/*",
            None,
            {_ROUTE_TOGETHER_ID},
            id="alias-over-org-a-cost-map-catalog-carries",
        ),
        pytest.param(
            "bedrock/*", "bedrock/us-east-1/*", None, {f"bedrock/us-east-1/{_ROUTE_BEDROCK_ID}"}, id="region-route"
        ),
        pytest.param(
            "*", "openai/*", "openai/gpt-partial-route-9*", set(), id="provider-prefixed-key-filter-over-catch-all"
        ),
        pytest.param(
            "gpt-partial-route-*",
            "openai/gpt-partial-route-*",
            None,
            {f"openai/{_ROUTE_OPENAI_ID}"},
            id="slashless-name-repeating-the-deployment-partial-word",
        ),
        pytest.param("team-*", "cloudflare/@cf/*", None, _ROUTE_CF_IDS, id="slashless-alias-over-partial-deployment"),
        pytest.param(
            "team-*", "openai/*", None, {f"openai/{_ROUTE_OPENAI_ID}"}, id="slashless-alias-over-provider-catch-all"
        ),
        pytest.param(
            "team-*", "cloudflare/@cf/*/*", None, set(), id="slashless-alias-with-fewer-wildcards-than-its-deployment"
        ),
        pytest.param(
            "*partial-route-9*",
            "openai/gpt-partial-route-9*",
            None,
            {f"openai/{_ROUTE_OPENAI_ID}"},
            id="slashless-name-with-more-wildcards-than-its-deployment",
        ),
        pytest.param(
            "gemini/*partial-route-9*",
            "gemini/gemini-*",
            None,
            {_ROUTE_GEMINI_ID},
            id="slashed-name-with-more-wildcards-than-its-deployment",
        ),
        pytest.param("*", "cloudflare/@cf/*", None, _ROUTE_CF_IDS, id="catch-all-over-partial-deployment"),
        pytest.param("*", "gemini/gemini-partial-route-9*", None, set(), id="catch-all-over-mid-word-deployment"),
        pytest.param("*", "openai/responses/gpt-partial-route-9*", None, set(), id="catch-all-over-mid-word-route"),
        pytest.param(
            "*", "gemini/gemini-partial-route-9-flash*", None, set(), id="catch-all-whose-only-match-is-its-fixed-text"
        ),
    ],
)
def test_every_listed_partial_wildcard_id_routes_to_the_catalog_model_it_names(
    model_name: str, deployment_model: str, key_model: str | None, reachable: set[str]
) -> None:
    from pydantic import TypeAdapter

    from litellm import Router
    from litellm.proxy.auth.model_checks import expand_wildcard_deployments_for_model_info, get_complete_model_list
    from litellm.types.router import LiteLLM_Params

    routed_params: Final = TypeAdapter(tuple[LiteLLM_Params, ...])
    router: Final = Router(model_list=[{"model_name": model_name, "litellm_params": {"model": deployment_model}}])

    def routed_model(listed_id: str) -> str:
        routed: Final = routed_params.validate_python(
            tuple(deployment["litellm_params"] for deployment in router.wildcard_route_deployments(listed_id, None))
        )
        return routed[0].model if routed else listed_id

    def routed_catalog_ids(listed: list[str]) -> list[str]:
        routed_models: Final = [routed_model(listed_id) for listed_id in listed]
        return sorted(
            routed.removeprefix("gemini/") if routed.startswith("gemini/gemini-") else routed
            for routed in routed_models
            if "partial-route" in routed
        )

    with _registered_chat_models(
        {
            _ROUTE_CF_ID: "cloudflare",
            _ROUTE_CF_SUFFIXED_ID: "cloudflare",
            _ROUTE_HF_ID: "cloudflare",
            _ROUTE_GEMINI_ID: "gemini",
            _ROUTE_OPENAI_ID: "openai",
            _ROUTE_BEDROCK_ID: "bedrock",
            _ROUTE_TOGETHER_ID: "together_ai",
        }
    ):
        v1_models: Final = get_complete_model_list(
            key_models=[key_model or model_name],
            team_models=[],
            proxy_model_list=[model_name],
            user_model=None,
            infer_model_from_keys=False,
            llm_router=router,
        )
        model_info_names: Final = [
            str(row["model_name"])
            for row in expand_wildcard_deployments_for_model_info(
                [dict(deployment) for deployment in router.get_model_list() or []], router
            )
            if row["model_name"] != model_name
        ]
        listed_v1_models: Final = routed_catalog_ids(v1_models)
        listed_model_info_names: Final = routed_catalog_ids(model_info_names)

    unrouted_ids: Final = [
        listed_id
        for listed_id in [*v1_models, *model_info_names]
        if not router.wildcard_route_deployments(listed_id, None)
    ]
    assert unrouted_ids == []
    assert all(v1_models) and all(model_info_names)
    if model_name == "*":
        assert [listed_id for listed_id in v1_models if not routed_model(listed_id).endswith(f"/{listed_id}")] == []
    assert listed_v1_models == sorted(reachable)
    if key_model is None:
        assert listed_model_info_names == sorted(reachable)


@pytest.mark.parametrize(
    ("model_name", "expected_v1_models"),
    [
        pytest.param("azure/*", [f"azure/{AZURE_MODEL_PLACEHOLDER}"], id="provider-wildcard-lists-as-before"),
        pytest.param("*", [AZURE_MODEL_PLACEHOLDER], id="catch-all-lists-as-before"),
        pytest.param("my-*", [], id="slashless-alias-skips-the-placeholder"),
    ],
)
def test_only_slashless_azure_wildcards_skip_the_catalog_placeholder(
    model_name: str, expected_v1_models: list[str]
) -> None:
    from litellm import Router
    from litellm.proxy.auth.model_checks import expand_wildcard_deployments_for_model_info, get_complete_model_list

    router: Final = Router(model_list=[{"model_name": model_name, "litellm_params": {"model": "azure/*"}}])

    v1_models: Final = get_complete_model_list(
        key_models=[],
        team_models=[],
        proxy_model_list=[model_name],
        user_model=None,
        infer_model_from_keys=False,
        llm_router=router,
    )
    model_info_names: Final = [
        str(row["model_name"])
        for row in expand_wildcard_deployments_for_model_info(
            [dict(deployment) for deployment in router.get_model_list() or []], router
        )
    ]

    assert v1_models == expected_v1_models
    assert model_info_names == (expected_v1_models or [model_name])


@pytest.mark.parametrize(
    ("model_name", "deployment_model"),
    [
        pytest.param("gpt-*", "gpt-*", id="same-wildcards-as-its-deployment"),
        pytest.param("*gpt-5*", "gpt-5*", id="more-wildcards-than-its-deployment"),
    ],
)
def test_slashless_wildcard_over_a_bare_deployment_lists_its_custom_llm_provider_catalog(
    model_name: str, deployment_model: str
) -> None:
    from fnmatch import fnmatchcase

    from litellm import Router
    from litellm.proxy.auth.model_checks import expand_wildcard_deployments_for_model_info, get_complete_model_list
    from litellm.utils import get_valid_models

    router: Final = Router(
        model_list=[
            {
                "model_name": model_name,
                "litellm_params": {"model": deployment_model, "custom_llm_provider": "openai", "api_key": "sk-test"},
            }
        ]
    )

    v1_models: Final = get_complete_model_list(
        key_models=[],
        team_models=[],
        proxy_model_list=[model_name],
        user_model=None,
        infer_model_from_keys=False,
        llm_router=router,
    )
    model_info_rows: Final = expand_wildcard_deployments_for_model_info(
        [dict(deployment) for deployment in router.get_model_list() or []], router
    )
    openai_ids: Final = frozenset(
        model.removeprefix("openai/") for model in get_valid_models(custom_llm_provider="openai")
    )
    routed_models: Final = {
        listed_id: [
            deployment["litellm_params"]["model"] for deployment in router.wildcard_route_deployments(listed_id, None)
        ]
        for listed_id in v1_models
    }

    assert v1_models
    assert [
        listed_id for listed_id in v1_models if listed_id not in openai_ids or not fnmatchcase(listed_id, model_name)
    ] == []
    assert {listed_id: models for listed_id, models in routed_models.items() if models != [listed_id]} == {}
    assert sorted(str(row["model_name"]) for row in model_info_rows) == sorted(v1_models)
    assert [row for row in model_info_rows if row["litellm_params"]["model"] != row["model_name"]] == []


@pytest.mark.parametrize(
    ("model_name", "deployment_model"),
    [
        pytest.param("*", "*", id="catch-all-over-a-bare-catch-all"),
        pytest.param("foo/gpt-*", "gpt-*", id="slashed-name-over-a-bare-deployment"),
        pytest.param("gpt-*", "openai/gpt-*", id="slashless-name-over-a-provider-prefixed-deployment"),
    ],
)
def test_custom_llm_provider_changes_no_listing_outside_slashless_names_over_bare_deployments(
    model_name: str, deployment_model: str
) -> None:
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard
    from litellm.types.router import LiteLLM_Params

    with_provider: Final = get_known_models_from_wildcard(
        model_name, LiteLLM_Params(model=deployment_model, custom_llm_provider="openai")
    )
    without_provider: Final = get_known_models_from_wildcard(model_name, LiteLLM_Params(model=deployment_model))

    assert with_provider == without_provider


def test_inference_provider_route_lists_every_id_the_plain_provider_wildcard_lists() -> None:
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard
    from litellm.types.router import LiteLLM_Params

    plain: Final = get_known_models_from_wildcard("huggingface/*", LiteLLM_Params(model="huggingface/*"))
    routed: Final = get_known_models_from_wildcard(
        "huggingface/*", LiteLLM_Params(model="huggingface/featherless-ai/*")
    )

    assert plain
    assert [model for model in plain if "/" not in model.removeprefix("huggingface/")] == []
    assert sorted(routed) == sorted(plain)


def test_catch_all_lists_no_id_a_more_specific_sibling_wildcard_routes_elsewhere() -> None:
    from litellm import Router
    from litellm.proxy.auth.model_checks import expand_wildcard_deployments_for_model_info, get_complete_model_list

    unshadowed_id: Final = "cloudflare/@cf/unshadowed-route-org/model-d"
    router: Final = Router(
        model_list=[
            {"model_name": "*", "litellm_params": {"model": "cloudflare/@cf/*"}},
            {"model_name": "partial-route-org/*", "litellm_params": {"model": "openai/*"}},
        ]
    )

    def routed_models(listed: list[str]) -> dict[str, object]:
        return {
            listed_id: router.wildcard_route_deployments(listed_id, None)[0]["litellm_params"]["model"]
            for listed_id in listed
            if "route-org/model-" in listed_id
        }

    with _registered_chat_models(
        {_ROUTE_CF_ID: "cloudflare", _ROUTE_CF_SUFFIXED_ID: "cloudflare", unshadowed_id: "cloudflare"}
    ):
        v1_models: Final = get_complete_model_list(
            key_models=[],
            team_models=[],
            proxy_model_list=["*", "partial-route-org/*"],
            user_model=None,
            infer_model_from_keys=False,
            llm_router=router,
        )
        model_info_names: Final = [
            str(row["model_name"])
            for row in expand_wildcard_deployments_for_model_info(
                [dict(deployment) for deployment in router.get_model_list() or []], router
            )
        ]

    assert routed_models(v1_models) == {"unshadowed-route-org/model-d": unshadowed_id}
    assert routed_models(model_info_names) == {"unshadowed-route-org/model-d": unshadowed_id}


def test_wildcard_lists_an_id_a_more_specific_sibling_serves_with_the_same_model() -> None:
    from litellm import Router
    from litellm.proxy.auth.model_checks import expand_wildcard_deployments_for_model_info, get_complete_model_list

    router: Final = Router(
        model_list=[
            {"model_name": "openai/gpt-partial-route-9*", "litellm_params": {"model": "openai/gpt-partial-route-9*"}},
            {
                "model_name": "openai/gpt-partial-route-9-mini*",
                "litellm_params": {"model": "openai/gpt-partial-route-9-mini*"},
            },
        ]
    )
    with _registered_chat_models({_ROUTE_OPENAI_ID: "openai"}):
        v1_models: Final = get_complete_model_list(
            key_models=["openai/gpt-partial-route-9*"],
            team_models=[],
            proxy_model_list=["openai/gpt-partial-route-9*", "openai/gpt-partial-route-9-mini*"],
            user_model=None,
            infer_model_from_keys=False,
            llm_router=router,
        )
        model_info_names: Final = [
            str(row["model_name"])
            for row in expand_wildcard_deployments_for_model_info(
                [dict(deployment) for deployment in router.get_model_list() or []], router
            )
        ]

    assert v1_models == [f"openai/{_ROUTE_OPENAI_ID}"]
    assert "openai/gpt-partial-route-9*" not in model_info_names


@pytest.mark.parametrize(
    ("model_name", "expected_id"),
    [
        pytest.param("team-partial-route/*", f"team-partial-route/{_ROUTE_OPENAI_ID}", id="whole-name"),
        pytest.param("team-partial-route/gpt-*", f"team-partial-route/gpt-{_ROUTE_OPENAI_ID}", id="partial-name"),
        pytest.param("team-partial-route/*-*", None, id="more-wildcards-than-the-deployment"),
    ],
)
def test_prefixed_alias_over_a_bare_catch_all_lists_ids_that_route_to_catalog_models(
    monkeypatch: pytest.MonkeyPatch, model_name: str, expected_id: str | None
) -> None:
    from litellm import Router
    from litellm.proxy.auth.model_checks import expand_wildcard_deployments_for_model_info, get_complete_model_list
    from litellm.utils import get_valid_models

    monkeypatch.setenv("OPENAI_API_KEY", "sk-partial-route-test")
    monkeypatch.setenv("AZURE_API_KEY", "azure-partial-route-test")
    router: Final = Router(model_list=[{"model_name": model_name, "litellm_params": {"model": "*"}}])

    def routed_model(listed_id: str) -> object:
        routed: Final = router.registry().deployments(listed_id, source="wildcard")
        return routed[0]["litellm_params"]["model"] if routed else None

    with _registered_chat_models({_ROUTE_OPENAI_ID: "openai"}):
        catalog_ids: Final = frozenset(get_valid_models()) - {AZURE_MODEL_PLACEHOLDER}
        v1_models: Final = get_complete_model_list(
            key_models=[],
            team_models=[],
            proxy_model_list=[model_name],
            user_model=None,
            infer_model_from_keys=False,
            llm_router=router,
        )
        model_info_names: Final = [
            str(row["model_name"])
            for row in expand_wildcard_deployments_for_model_info(
                [dict(deployment) for deployment in router.registry().deployments() or []], router
            )
            if row["model_name"] != model_name
        ]

    listed_ids: Final = [*v1_models, *model_info_names]
    assert [listed_id for listed_id in listed_ids if routed_model(listed_id) not in catalog_ids] == []
    if expected_id is None:
        assert listed_ids == []
    else:
        assert expected_id in v1_models
        assert expected_id in model_info_names
        assert routed_model(expected_id) == _ROUTE_OPENAI_ID


_ROUTE_OPENAI_CHAT_ID: Final = "partial-route-9-chat"


@pytest.mark.parametrize(
    ("alias_names", "stolen_id", "kept_ids"),
    [
        pytest.param(
            ("team-partial-route/gpt-*", "team-partial-route/gpt-gpt-partial-route-*"),
            f"team-partial-route/gpt-{_ROUTE_OPENAI_ID}",
            (
                f"team-partial-route/gpt-gpt-partial-route-{_ROUTE_OPENAI_ID}",
                f"team-partial-route/gpt-{_ROUTE_OPENAI_CHAT_ID}",
            ),
            id="partial-name-next-to-a-longer-partial-name",
        ),
        pytest.param(
            ("team-partial-route/*", "team-partial-route/gpt-*"),
            f"team-partial-route/{_ROUTE_OPENAI_ID}",
            (f"team-partial-route/gpt-{_ROUTE_OPENAI_ID}", f"team-partial-route/{_ROUTE_OPENAI_CHAT_ID}"),
            id="whole-name-next-to-a-partial-name",
        ),
    ],
)
def test_alias_over_a_bare_catch_all_skips_ids_a_more_specific_sibling_routes_elsewhere(
    monkeypatch: pytest.MonkeyPatch, alias_names: tuple[str, ...], stolen_id: str, kept_ids: tuple[str, ...]
) -> None:
    from litellm import Router
    from litellm.proxy.auth.model_checks import expand_wildcard_deployments_for_model_info, get_complete_model_list
    from litellm.utils import get_valid_models

    monkeypatch.setenv("OPENAI_API_KEY", "sk-partial-route-test")
    router: Final = Router(model_list=[{"model_name": name, "litellm_params": {"model": "*"}} for name in alias_names])

    def routed_model(listed_id: str) -> object:
        routed: Final = router.registry().deployments(listed_id, source="wildcard")
        return routed[0]["litellm_params"]["model"] if routed else None

    with _registered_chat_models({_ROUTE_OPENAI_ID: "openai", _ROUTE_OPENAI_CHAT_ID: "openai"}):
        catalog_ids: Final = frozenset(get_valid_models())
        v1_models: Final = get_complete_model_list(
            key_models=[],
            team_models=[],
            proxy_model_list=list(alias_names),
            user_model=None,
            infer_model_from_keys=False,
            llm_router=router,
        )
        model_info_names: Final = [
            str(row["model_name"])
            for row in expand_wildcard_deployments_for_model_info(
                [dict(deployment) for deployment in router.registry().deployments() or []], router
            )
            if row["model_name"] not in alias_names
        ]

    listed_ids: Final = [*v1_models, *model_info_names]
    assert routed_model(stolen_id) not in catalog_ids
    assert [listed_id for listed_id in listed_ids if routed_model(listed_id) not in catalog_ids] == []
    assert [kept_id for kept_id in kept_ids if kept_id not in v1_models or kept_id not in model_info_names] == []


def test_suffix_alias_over_a_bare_catch_all_lists_no_id_that_names_another_catalog_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm import Router
    from litellm.proxy.auth.model_checks import expand_wildcard_deployments_for_model_info, get_complete_model_list
    from litellm.utils import get_valid_models

    monkeypatch.setenv("OPENAI_API_KEY", "sk-partial-route-test")
    alias: Final = "team-partial-route/*-mini"
    full_size_id: Final = _ROUTE_OPENAI_ID.removesuffix("-mini")
    router: Final = Router(model_list=[{"model_name": alias, "litellm_params": {"model": "*"}}])

    def routed_model(listed_id: str) -> object:
        routed: Final = router.registry().deployments(listed_id, source="wildcard")
        return routed[0]["litellm_params"]["model"] if routed else None

    with _registered_chat_models({_ROUTE_OPENAI_ID: "openai", full_size_id: "openai"}):
        catalog_ids: Final = frozenset(get_valid_models())
        v1_models: Final = get_complete_model_list(
            key_models=[],
            team_models=[],
            proxy_model_list=[alias],
            user_model=None,
            infer_model_from_keys=False,
            llm_router=router,
        )
        model_info_names: Final = [
            str(row["model_name"])
            for row in expand_wildcard_deployments_for_model_info(
                [dict(deployment) for deployment in router.registry().deployments() or []], router
            )
            if row["model_name"] != alias
        ]

    listed_ids: Final = [*v1_models, *model_info_names]
    named_ids: Final = {listed_id: listed_id.removeprefix("team-partial-route/") for listed_id in listed_ids}
    assert routed_model(f"team-partial-route/{_ROUTE_OPENAI_ID}") == full_size_id
    assert {
        listed_id: routed_model(listed_id)
        for listed_id, named_id in named_ids.items()
        if named_id in catalog_ids and routed_model(listed_id) != named_id
    } == {}
    assert f"team-partial-route/{_ROUTE_OPENAI_ID}-mini" in v1_models
    assert f"team-partial-route/{_ROUTE_OPENAI_ID}-mini" in model_info_names


@pytest.mark.parametrize(
    ("global_alias", "team_alias", "team_alias_model", "stolen_id", "named_model", "kept_ids"),
    [
        pytest.param(
            "team-partial-route/*",
            "team-partial-route/gpt-*",
            "*",
            f"team-partial-route/{_ROUTE_OPENAI_ID}",
            _ROUTE_OPENAI_ID,
            (f"team-partial-route/{_ROUTE_OPENAI_CHAT_ID}",),
            id="team-alias-matching-the-id",
        ),
        pytest.param(
            "team-partial-route/*",
            "openai/*",
            "openai/*",
            f"team-partial-route/{_ROUTE_OPENAI_CHAT_ID}",
            _ROUTE_OPENAI_CHAT_ID,
            (f"team-partial-route/{_ROUTE_OPENAI_ID}",),
            id="team-alias-matching-the-id-under-its-provider",
        ),
        pytest.param(
            "team-partial-route/gpt-*",
            "team-partial-route/*",
            "*",
            f"team-partial-route/gpt-{_ROUTE_OPENAI_ID}",
            _ROUTE_OPENAI_ID,
            (),
            id="team-alias-broader-than-the-global-alias",
        ),
        pytest.param(
            "team-partial-route/*",
            "o*",
            "*",
            f"team-partial-route/{_ROUTE_OPENAI_ID}",
            _ROUTE_OPENAI_ID,
            (),
            id="provider-less-team-alias-matching-the-id-under-its-provider",
        ),
    ],
)
def test_team_key_listing_skips_ids_the_team_wildcard_routes_elsewhere(
    monkeypatch: pytest.MonkeyPatch,
    global_alias: str,
    team_alias: str,
    team_alias_model: str,
    stolen_id: str,
    named_model: str,
    kept_ids: tuple[str, ...],
) -> None:
    from litellm import Router
    from litellm.proxy.auth.model_checks import get_complete_model_list

    monkeypatch.setenv("OPENAI_API_KEY", "sk-partial-route-test")
    router: Final = Router(
        model_list=[
            {"model_name": global_alias, "litellm_params": {"model": "*"}},
            {
                "model_name": "model_name_team-1_partial-route",
                "litellm_params": {"model": team_alias_model},
                "model_info": {"id": "team-partial-route", "team_id": "team-1", "team_public_model_name": team_alias},
            },
        ]
    )

    def listed_for(team_id: str | None) -> list[str]:
        return get_complete_model_list(
            key_models=[],
            team_models=[],
            proxy_model_list=[global_alias],
            user_model=None,
            infer_model_from_keys=False,
            llm_router=router,
            team_id=team_id,
        )

    with _registered_chat_models({_ROUTE_OPENAI_ID: "openai", _ROUTE_OPENAI_CHAT_ID: "openai", stolen_id: "openai"}):
        listed_without_team: Final = listed_for(None)
        listed_for_team: Final = listed_for("team-1")
        stolen_route: Final = router.registry().names(stolen_id, kind="wildcard", team_id="team-1")

    assert named_model not in stolen_route
    assert stolen_id in listed_without_team
    assert stolen_id not in listed_for_team
    assert set(kept_ids) <= set(listed_for_team)


def test_wildcard_model_group_alias_skips_ids_its_target_sends_to_another_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm import Router
    from litellm.proxy.auth.model_checks import get_complete_model_list

    monkeypatch.setenv("OPENAI_API_KEY", "sk-partial-route-test")
    router: Final = Router(
        model_list=[{"model_name": "team-partial-route/*", "litellm_params": {"model": "*"}}],
        model_group_alias={"team-partial-route/gpt-*": "team-partial-route/*"},
    )
    misnamed_id: Final = f"team-partial-route/gpt-{_ROUTE_OPENAI_ID}"

    with _registered_chat_models({_ROUTE_OPENAI_ID: "openai"}):
        listed: Final = get_complete_model_list(
            key_models=["team-partial-route/gpt-*"],
            team_models=[],
            proxy_model_list=["team-partial-route/*"],
            user_model=None,
            infer_model_from_keys=False,
            llm_router=router,
        )
        misnamed_route: Final = router.registry().names(misnamed_id, kind="wildcard")

    assert _ROUTE_OPENAI_ID not in misnamed_route
    assert misnamed_id not in listed


def test_team_copy_of_a_partial_alias_lists_ids_a_global_sibling_would_take(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm import Router
    from litellm.proxy.auth.model_checks import get_complete_model_list

    monkeypatch.setenv("OPENAI_API_KEY", "sk-partial-route-test")
    alias: Final = "team-partial-route/gpt-*"
    sibling_taken_id: Final = f"team-partial-route/gpt-{_ROUTE_OPENAI_CHAT_ID}"
    router: Final = Router(
        model_list=[
            {"model_name": alias, "litellm_params": {"model": "*"}},
            {"model_name": "team-partial-route/gpt-partial-*", "litellm_params": {"model": "openai/*"}},
            {
                "model_name": "model_name_team-1_partial-route",
                "litellm_params": {"model": "*"},
                "model_info": {"id": "team-partial-route", "team_id": "team-1", "team_public_model_name": alias},
            },
        ]
    )

    def listed_for(team_id: str | None) -> list[str]:
        return get_complete_model_list(
            key_models=[],
            team_models=[],
            proxy_model_list=[alias],
            user_model=None,
            infer_model_from_keys=False,
            llm_router=router,
            team_id=team_id,
        )

    with _registered_chat_models({_ROUTE_OPENAI_ID: "openai", _ROUTE_OPENAI_CHAT_ID: "openai"}):
        listed_without_team: Final = listed_for(None)
        listed_for_team: Final = listed_for("team-1")
        team_route: Final = router.registry().names(sibling_taken_id, kind="wildcard", team_id="team-1")

    assert team_route == {_ROUTE_OPENAI_CHAT_ID}
    assert sibling_taken_id not in listed_without_team
    assert sibling_taken_id in listed_for_team
    assert f"team-partial-route/gpt-{_ROUTE_OPENAI_ID}" in listed_for_team


def test_partial_alias_over_a_catch_all_pinned_to_a_provider_lists_only_that_providers_models(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm import Router
    from litellm.proxy.auth.model_checks import expand_wildcard_deployments_for_model_info, get_complete_model_list

    monkeypatch.setenv("OPENAI_API_KEY", "sk-partial-route-test")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-partial-route-test")
    alias: Final = "team-partial-route/gpt-*"
    anthropic_id: Final = "claude-partial-route-9"
    router: Final = Router(
        model_list=[{"model_name": alias, "litellm_params": {"model": "*", "custom_llm_provider": "openai"}}]
    )

    with _registered_chat_models({_ROUTE_OPENAI_ID: "openai", anthropic_id: "anthropic"}):
        v1_models: Final = get_complete_model_list(
            key_models=[],
            team_models=[],
            proxy_model_list=[alias],
            user_model=None,
            infer_model_from_keys=False,
            llm_router=router,
        )
        model_info_names: Final = [
            str(row["model_name"])
            for row in expand_wildcard_deployments_for_model_info(
                [dict(deployment) for deployment in router.registry().deployments() or []], router
            )
        ]

    assert f"team-partial-route/gpt-{_ROUTE_OPENAI_ID}" in v1_models
    assert f"team-partial-route/gpt-{_ROUTE_OPENAI_ID}" in model_info_names
    assert f"team-partial-route/gpt-{anthropic_id}" not in v1_models
    assert f"team-partial-route/gpt-{anthropic_id}" not in model_info_names


@respx.mock
def test_partial_alias_over_a_pinned_catch_all_asks_the_provider_for_its_models_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import litellm
    from litellm.proxy.auth.model_checks import get_known_models_from_wildcard
    from litellm.types.router import LiteLLM_Params

    monkeypatch.setattr(litellm, "check_provider_endpoint", True)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-pinned")
    models_route: Final = respx.get("http://pinned-catch-all.test/v1/models").mock(
        return_value=httpx.Response(200, json={"data": [{"id": "pinned-route-model"}]})
    )

    listed: Final = get_known_models_from_wildcard(
        "team-pinned-route/gpt-*",
        LiteLLM_Params(
            model="*", custom_llm_provider="openai", api_base="http://pinned-catch-all.test/v1", api_key="sk-pinned"
        ),
    )

    assert "team-pinned-route/gpt-pinned-route-model" in listed
    assert models_route.call_count == 1


_ENV_OPENAI_KEY: Final = "env-openai-key"
_ENV_ANTHROPIC_KEY: Final = "env-anthropic-key"
_DEPLOYMENT_KEY: Final = "deployment-own-key"
_PINNED_KEY: Final = "pinned-own-key"
_HEADER_KEY: Final = "header-own-key"
_AZURE_KEY: Final = "azure-own-key"
_AWS_ACCESS_KEY_ID: Final = "aws-access-own"
_AWS_SECRET: Final = "aws-secret-own"
_VERTEX_CREDENTIALS: Final = "vertex-credentials-own"


def _hosts_sent(secret: str) -> frozenset[str]:
    return frozenset(
        call.request.url.host
        for call in respx.calls
        if secret in str(call.request.url) or any(secret in value for value in call.request.headers.values())
    )


def _env_provider_listing_routes() -> tuple[respx.Route, respx.Route]:
    openai_route: Final = respx.get("https://api.openai.com/v1/models").mock(
        return_value=httpx.Response(200, json={"data": [{"id": "gpt-listed"}]})
    )
    anthropic_route: Final = respx.get("https://api.anthropic.com/v1/models").mock(
        return_value=httpx.Response(200, json={"data": [{"id": "claude-listed"}], "has_more": False})
    )
    respx.route().mock(return_value=httpx.Response(401))
    return openai_route, anthropic_route


@respx.mock
@pytest.mark.usefixtures("fresh_available_models_cache")
@pytest.mark.parametrize(
    "settings",
    [
        {},
        {"aws_region_name": "us-west-2"},
        {"api_version": "2024-10-21"},
        {"api_base": ""},
        {"aws_access_key_id": _AWS_ACCESS_KEY_ID, "aws_secret_access_key": _AWS_SECRET},
        {"vertex_credentials": _VERTEX_CREDENTIALS},
        {"litellm_credential_name": "region-only-credential"},
    ],
    ids=["nothing", "region", "api-version", "empty-api-base", "cloud-keys", "vertex-credentials", "region-credential"],
)
def test_bare_catch_all_without_its_own_key_lists_each_env_provider_with_its_env_key(
    monkeypatch: pytest.MonkeyPatch, settings: Mapping[str, object]
) -> None:
    from litellm.types.router import LiteLLM_Params
    from litellm.types.utils import CredentialItem

    monkeypatch.setattr(
        litellm,
        "credential_list",
        [
            CredentialItem(
                credential_name="region-only-credential",
                credential_info={},
                credential_values={"aws_region_name": "us-west-2"},
            )
        ],
    )
    monkeypatch.setenv("OPENAI_API_KEY", _ENV_OPENAI_KEY)
    monkeypatch.setenv("ANTHROPIC_API_KEY", _ENV_ANTHROPIC_KEY)
    openai_route, anthropic_route = _env_provider_listing_routes()

    listed: Final = get_known_models_from_wildcard(
        "openai/*", LiteLLM_Params(model="*", check_provider_endpoint=True, **settings)
    )

    assert _hosts_sent(_AWS_SECRET) | _hosts_sent(_VERTEX_CREDENTIALS) == frozenset()
    assert openai_route.calls.last.request.headers["authorization"] == f"Bearer {_ENV_OPENAI_KEY}"
    assert anthropic_route.calls.last.request.headers["x-api-key"] == _ENV_ANTHROPIC_KEY
    assert "openai/gpt-listed" in listed


@respx.mock
@pytest.mark.usefixtures("fresh_available_models_cache")
def test_bare_catch_all_without_its_own_key_keeps_its_other_headers_when_listing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.types.router import LiteLLM_Params

    monkeypatch.setenv("OPENAI_API_KEY", _ENV_OPENAI_KEY)
    monkeypatch.setenv("ANTHROPIC_API_KEY", _ENV_ANTHROPIC_KEY)
    openai_route, anthropic_route = _env_provider_listing_routes()

    get_known_models_from_wildcard(
        "openai/*",
        LiteLLM_Params(model="*", extra_headers={"OpenAI-Project": "proj-own"}, check_provider_endpoint=True),
    )

    assert openai_route.calls.last.request.headers["openai-project"] == "proj-own"
    assert openai_route.calls.last.request.headers["authorization"] == f"Bearer {_ENV_OPENAI_KEY}"
    assert anthropic_route.calls.last.request.headers["x-api-key"] == _ENV_ANTHROPIC_KEY


@respx.mock
@pytest.mark.usefixtures("fresh_available_models_cache")
def test_bare_catch_all_with_only_an_auth_header_keeps_listing_every_env_provider(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.types.router import LiteLLM_Params

    monkeypatch.setenv("OPENAI_API_KEY", _ENV_OPENAI_KEY)
    monkeypatch.setenv("ANTHROPIC_API_KEY", _ENV_ANTHROPIC_KEY)
    _, anthropic_route = _env_provider_listing_routes()

    listed: Final = get_known_models_from_wildcard(
        "openai/*",
        LiteLLM_Params(
            model="*", extra_headers={"Authorization": f"Bearer {_HEADER_KEY}"}, check_provider_endpoint=True
        ),
    )

    assert anthropic_route.calls.last.request.headers["x-api-key"] == _ENV_ANTHROPIC_KEY
    assert _hosts_sent(_HEADER_KEY) <= {"api.openai.com"}
    assert "openai/anthropic/claude-listed" in listed


@respx.mock
@pytest.mark.usefixtures("fresh_available_models_cache")
@pytest.mark.parametrize(
    ("name_pattern", "listed_id"), [("openai/*", "openai/gpt-listed"), ("openai/gpt-*", "openai/gpt-gpt-listed")]
)
@pytest.mark.parametrize(
    "own_credentials",
    [{"api_key": _DEPLOYMENT_KEY}, {"litellm_credential_name": "own-credential"}],
    ids=["api_key", "credential_name"],
)
def test_bare_catch_all_with_its_own_key_lists_only_the_provider_its_name_names_with_that_key(
    monkeypatch: pytest.MonkeyPatch, name_pattern: str, listed_id: str, own_credentials: Mapping[str, object]
) -> None:
    from litellm.types.router import LiteLLM_Params
    from litellm.types.utils import CredentialItem

    monkeypatch.setenv("OPENAI_API_KEY", _ENV_OPENAI_KEY)
    monkeypatch.setenv("ANTHROPIC_API_KEY", _ENV_ANTHROPIC_KEY)
    monkeypatch.setattr(
        litellm,
        "credential_list",
        [
            CredentialItem(
                credential_name="own-credential",
                credential_info={},
                credential_values={"api_key": _DEPLOYMENT_KEY},
            )
        ],
    )
    openai_route, _ = _env_provider_listing_routes()

    listed: Final = get_known_models_from_wildcard(
        name_pattern, LiteLLM_Params(model="*", check_provider_endpoint=True, **own_credentials)
    )

    assert {call.request.url.host for call in respx.calls} == {"api.openai.com"}
    assert openai_route.calls.last.request.headers["authorization"] == f"Bearer {_DEPLOYMENT_KEY}"
    assert _hosts_sent(_ENV_OPENAI_KEY) | _hosts_sent(_ENV_ANTHROPIC_KEY) == frozenset()
    assert listed_id in listed
    assert not any("claude-listed" in listed_name for listed_name in listed)


@respx.mock
@pytest.mark.usefixtures("fresh_available_models_cache")
@pytest.mark.parametrize(
    ("own_key", "sent_key"),
    [(_DEPLOYMENT_KEY, _DEPLOYMENT_KEY), (None, _ENV_OPENAI_KEY)],
    ids=["own-key", "env-key"],
)
def test_bare_catch_all_with_its_own_api_base_lists_only_that_server(
    monkeypatch: pytest.MonkeyPatch, own_key: str | None, sent_key: str
) -> None:
    from litellm.types.router import LiteLLM_Params

    monkeypatch.setenv("OPENAI_API_KEY", _ENV_OPENAI_KEY)
    monkeypatch.setenv("ANTHROPIC_API_KEY", _ENV_ANTHROPIC_KEY)
    server_route: Final = respx.get("http://deployment-own.test/v1/models").mock(
        return_value=httpx.Response(200, json={"data": [{"id": "openai/served-by-own-base"}]})
    )
    respx.route().mock(return_value=httpx.Response(401))

    listed: Final = get_known_models_from_wildcard(
        "openai/*",
        LiteLLM_Params(
            model="*", api_key=own_key, api_base="http://deployment-own.test/v1", check_provider_endpoint=True
        ),
    )

    assert [str(call.request.url) for call in respx.calls] == ["http://deployment-own.test/v1/models"]
    assert server_route.calls.last.request.headers["authorization"] == f"Bearer {sent_key}"
    assert listed == ["openai/served-by-own-base"]


@respx.mock
@pytest.mark.usefixtures("fresh_available_models_cache")
def test_bare_catch_all_with_its_own_key_under_a_name_naming_no_provider_lists_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.types.router import LiteLLM_Params

    monkeypatch.setenv("OPENAI_API_KEY", _ENV_OPENAI_KEY)
    monkeypatch.setenv("ANTHROPIC_API_KEY", _ENV_ANTHROPIC_KEY)
    _env_provider_listing_routes()

    listed: Final = get_known_models_from_wildcard(
        "team-gateway/*", LiteLLM_Params(model="*", api_key=_DEPLOYMENT_KEY, check_provider_endpoint=True)
    )

    assert listed == []
    assert respx.calls.call_count == 0


@respx.mock
@pytest.mark.usefixtures("fresh_available_models_cache")
@pytest.mark.parametrize(
    ("name_pattern", "models_url", "served_id", "listed_id"),
    [
        ("openai/team-a/*", "https://api.openai.com/v1/models", "gpt-4o-mini", "openai/team-a/gpt-4o-mini"),
        ("xai/team-a/*", "https://api.x.ai/v1/models", "grok-own-key-model", "xai/team-a/xai/grok-own-key-model"),
    ],
    ids=["id-routes-by-name", "id-needs-its-provider"],
)
def test_bare_catch_all_with_its_own_key_under_a_team_scoped_provider_name_lists_ids_that_route_to_that_provider(
    monkeypatch: pytest.MonkeyPatch, name_pattern: str, models_url: str, served_id: str, listed_id: str
) -> None:
    from litellm.types.router import LiteLLM_Params

    monkeypatch.setenv("OPENAI_API_KEY", _ENV_OPENAI_KEY)
    models_route: Final = respx.get(models_url).mock(
        return_value=httpx.Response(200, json={"data": [{"id": served_id}]})
    )
    respx.route().mock(return_value=httpx.Response(401))

    listed: Final = get_known_models_from_wildcard(
        name_pattern, LiteLLM_Params(model="*", api_key=_DEPLOYMENT_KEY, check_provider_endpoint=True)
    )

    assert listed == [listed_id]
    assert [str(call.request.url) for call in respx.calls] == [models_url]
    assert models_route.calls.last.request.headers["authorization"] == f"Bearer {_DEPLOYMENT_KEY}"
    provider: Final = name_pattern.partition("/")[0]
    routed_model: Final = listed_id.removeprefix(name_pattern.removesuffix("*"))
    assert litellm.get_llm_provider(routed_model)[1] == provider, f"{listed_id} routes to {routed_model}"


@respx.mock
@pytest.mark.usefixtures("fresh_available_models_cache")
def test_bare_catch_all_without_its_own_key_under_a_team_scoped_provider_name_lists_the_env_providers_ids_as_served(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.types.router import LiteLLM_Params

    monkeypatch.setenv("OPENAI_API_KEY", _ENV_OPENAI_KEY)
    respx.get("https://api.openai.com/v1/models").mock(
        return_value=httpx.Response(200, json={"data": [{"id": "gpt-4o-mini"}]})
    )
    respx.route().mock(return_value=httpx.Response(401))

    listed: Final = get_known_models_from_wildcard(
        "openai/team-a/*", LiteLLM_Params(model="*", check_provider_endpoint=True)
    )

    assert listed == ["openai/team-a/gpt-4o-mini"]


@respx.mock
@pytest.mark.usefixtures("fresh_available_models_cache")
def test_catch_all_pinned_to_an_openai_compatible_server_lists_the_ids_that_server_serves(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.types.router import LiteLLM_Params

    monkeypatch.setenv("OPENAI_API_KEY", _ENV_OPENAI_KEY)
    server_route: Final = respx.get("http://deployment-own.test/v1/models").mock(
        return_value=httpx.Response(200, json={"data": [{"id": "served-by-own-base"}]})
    )
    respx.route().mock(return_value=httpx.Response(401))

    listed: Final = get_known_models_from_wildcard(
        "team-c/*",
        LiteLLM_Params(
            model="*",
            custom_llm_provider="custom_openai",
            api_key=_DEPLOYMENT_KEY,
            api_base="http://deployment-own.test/v1",
            check_provider_endpoint=True,
        ),
    )

    assert listed == ["team-c/served-by-own-base"]
    assert [str(call.request.url) for call in respx.calls] == ["http://deployment-own.test/v1/models"]
    assert server_route.calls.last.request.headers["authorization"] == f"Bearer {_DEPLOYMENT_KEY}"
    assert _hosts_sent(_ENV_OPENAI_KEY) == frozenset()


@pytest.mark.usefixtures("fresh_available_models_cache")
def test_bare_catch_all_without_a_deployment_lists_the_env_providers(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy.auth.model_checks import get_provider_models
    from litellm.utils import get_valid_models

    monkeypatch.setenv("OPENAI_API_KEY", _ENV_OPENAI_KEY)

    assert get_provider_models("*") == get_valid_models()
    assert get_valid_models(custom_llm_provider="openai")[0] in get_provider_models("*")


@pytest.mark.usefixtures("fresh_available_models_cache")
@pytest.mark.parametrize("pin", [{"custom_llm_provider": "azure"}, {}], ids=["pinned", "unpinned"])
def test_bare_catch_all_with_its_own_key_keeps_the_env_listing_when_live_listing_is_off(
    monkeypatch: pytest.MonkeyPatch, pin: Mapping[str, str]
) -> None:
    from litellm.types.router import LiteLLM_Params

    monkeypatch.setenv("OPENAI_API_KEY", _ENV_OPENAI_KEY)

    with_own_key: Final = get_known_models_from_wildcard(
        "azure-route/*",
        LiteLLM_Params(model="*", api_base="https://pinned.openai.azure.test", api_key=_AZURE_KEY, **pin),
    )

    assert with_own_key
    assert with_own_key == get_known_models_from_wildcard("azure-route/*", LiteLLM_Params(model="*"))


@respx.mock
@pytest.mark.usefixtures("fresh_available_models_cache")
def test_whole_name_alias_over_a_pinned_catch_all_asks_only_the_pinned_provider_with_its_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.types.router import LiteLLM_Params

    monkeypatch.setenv("OPENAI_API_KEY", _ENV_OPENAI_KEY)
    monkeypatch.setenv("ANTHROPIC_API_KEY", _ENV_ANTHROPIC_KEY)
    pinned_route: Final = respx.get("http://pinned-whole-name.test/v1/models").mock(
        return_value=httpx.Response(200, json={"data": [{"id": "claude-pinned-whole-name"}], "has_more": False})
    )
    respx.route().mock(return_value=httpx.Response(401))

    listed: Final = get_known_models_from_wildcard(
        "team-pinned-route/*",
        LiteLLM_Params(
            model="*",
            custom_llm_provider="anthropic",
            api_base="http://pinned-whole-name.test",
            api_key=_PINNED_KEY,
            check_provider_endpoint=True,
        ),
    )

    assert "team-pinned-route/anthropic/claude-pinned-whole-name" in listed
    assert [str(call.request.url) for call in respx.calls] == ["http://pinned-whole-name.test/v1/models"]
    assert pinned_route.calls.last.request.headers["x-api-key"] == _PINNED_KEY


_SERVER_API_BASE: Final = "https://openai-compatible-listing.example/v1"
_SERVED_ORG_ID: Final = "openai/gpt-oss-20b"
_SERVED_HUB_ID: Final = "Qwen/Qwen3-8B"


def _chat_completion_echoing_the_model(request: httpx.Request) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "id": "chatcmpl-listing",
            "object": "chat.completion",
            "created": 1,
            "model": json.loads(request.content)["model"],
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        },
    )


@pytest.fixture
def openai_compatible_server() -> Generator[respx.MockRouter, None, None]:
    from litellm.utils import _model_cache

    _model_cache.flush_cache()
    with respx.mock(base_url=_SERVER_API_BASE, assert_all_called=False) as server:
        server.get("/models").mock(
            return_value=httpx.Response(200, json={"data": [{"id": _SERVED_ORG_ID}, {"id": _SERVED_HUB_ID}]})
        )
        server.post("/chat/completions", name="chat").mock(side_effect=_chat_completion_echoing_the_model)
        yield server
    _model_cache.flush_cache()


def _wildcard_router(
    model_name: str,
    deployment_model: str,
    custom_llm_provider: str | None = None,
    check_provider_endpoint: bool | None = None,
) -> "Router":
    from litellm import Router

    optional_params: Final = {
        "custom_llm_provider": custom_llm_provider,
        "check_provider_endpoint": check_provider_endpoint,
    }
    litellm_params: Final = {"model": deployment_model, "api_base": _SERVER_API_BASE, "api_key": "<API_KEY>"} | {
        key: value for key, value in optional_params.items() if value is not None
    }
    return Router(model_list=[{"model_name": model_name, "litellm_params": litellm_params}])


def _v1_models(router: "Router", model_name: str) -> list[str]:
    from litellm.proxy.auth.model_checks import get_complete_model_list

    return get_complete_model_list(
        key_models=[],
        team_models=[],
        proxy_model_list=[model_name],
        user_model=None,
        infer_model_from_keys=False,
        llm_router=router,
    )


def _model_the_server_received(router: "Router", server: respx.MockRouter, listed_id: str) -> str:
    router.completion(model=listed_id, messages=[{"role": "user", "content": "hi"}])
    return json.loads(server["chat"].calls.last.request.content)["model"]


@pytest.mark.parametrize(
    ("model_name", "deployment_model", "served_id_by_listed_id"),
    [
        pytest.param(
            "openai/*",
            "openai/*",
            {"openai/openai/gpt-oss-20b": _SERVED_ORG_ID, "openai/Qwen/Qwen3-8B": _SERVED_HUB_ID},
            id="provider-wildcard",
        ),
        pytest.param(
            "vllm-box/*",
            "openai/*",
            {"vllm-box/openai/gpt-oss-20b": _SERVED_ORG_ID, "vllm-box/Qwen/Qwen3-8B": _SERVED_HUB_ID},
            id="custom-prefix-wildcard",
        ),
        pytest.param(
            "openai/openai/gpt-oss-*",
            "openai/openai/gpt-oss-*",
            {"openai/openai/gpt-oss-20b": _SERVED_ORG_ID},
            id="partial-wildcard-over-an-org-id",
        ),
        pytest.param(
            "baseten/*",
            "baseten/*",
            {"baseten/openai/gpt-oss-20b": _SERVED_ORG_ID, "baseten/Qwen/Qwen3-8B": _SERVED_HUB_ID},
            id="provider-whose-listing-adds-its-own-prefix",
        ),
        pytest.param(
            "hosted_vllm/*",
            "hosted_vllm/*",
            {"hosted_vllm/openai/gpt-oss-20b": _SERVED_ORG_ID, "hosted_vllm/Qwen/Qwen3-8B": _SERVED_HUB_ID},
            id="hosted-vllm-wildcard",
        ),
        pytest.param(
            "openai/*",
            "hosted_vllm/*",
            {"openai/openai/gpt-oss-20b": _SERVED_ORG_ID, "openai/Qwen/Qwen3-8B": _SERVED_HUB_ID},
            id="alias-over-hosted-vllm-named-like-a-served-org",
        ),
        pytest.param(
            "Qwen/*",
            "hosted_vllm/*",
            {"Qwen/openai/gpt-oss-20b": _SERVED_ORG_ID, "Qwen/Qwen/Qwen3-8B": _SERVED_HUB_ID},
            id="alias-over-hosted-vllm-named-like-a-served-hub-org",
        ),
    ],
)
def test_every_id_a_live_listing_lists_reaches_the_id_the_server_serves(
    openai_compatible_server: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    model_name: str,
    deployment_model: str,
    served_id_by_listed_id: dict[str, str],
) -> None:
    import litellm
    from litellm.proxy.auth.model_checks import expand_wildcard_deployments_for_model_info

    monkeypatch.setattr(litellm, "check_provider_endpoint", True)
    router: Final = _wildcard_router(model_name, deployment_model)
    v1_models: Final = _v1_models(router, model_name)
    model_info_names: Final = [
        str(row["model_name"])
        for row in expand_wildcard_deployments_for_model_info(
            [dict(deployment) for deployment in router.registry().deployments() or []], router
        )
    ]

    assert {
        listed_id: _model_the_server_received(router, openai_compatible_server, listed_id) for listed_id in v1_models
    } == served_id_by_listed_id
    assert sorted(model_info_names) == sorted(v1_models)


@pytest.mark.parametrize(
    ("model_name", "served_id_by_listed_id"),
    [
        pytest.param(
            "openai/*",
            {"openai/openai/openai/gpt-oss-20b": _SERVED_ORG_ID, "openai/Qwen/Qwen3-8B": _SERVED_HUB_ID},
            id="provider-name",
        ),
        pytest.param(
            "vllm-box/*",
            {"vllm-box/openai/openai/gpt-oss-20b": _SERVED_ORG_ID, "vllm-box/Qwen/Qwen3-8B": _SERVED_HUB_ID},
            id="custom-prefix-name",
        ),
        pytest.param(
            "my-*",
            {"my-openai/openai/gpt-oss-20b": _SERVED_ORG_ID, "my-Qwen/Qwen3-8B": _SERVED_HUB_ID},
            id="slashless-name",
        ),
        pytest.param(
            "team/gpt-*",
            {"team/gpt-openai/openai/gpt-oss-20b": _SERVED_ORG_ID, "team/gpt-Qwen/Qwen3-8B": _SERVED_HUB_ID},
            id="partial-name",
        ),
    ],
)
def test_every_id_a_catch_all_pinned_to_a_live_listing_lists_reaches_the_id_the_server_serves(
    openai_compatible_server: respx.MockRouter,
    monkeypatch: pytest.MonkeyPatch,
    model_name: str,
    served_id_by_listed_id: dict[str, str],
) -> None:
    import litellm
    from litellm.proxy.auth.model_checks import expand_wildcard_deployments_for_model_info

    monkeypatch.setattr(litellm, "check_provider_endpoint", True)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "<API_KEY>")
    router: Final = _wildcard_router(model_name, "*", custom_llm_provider="openai")
    v1_models: Final = _v1_models(router, model_name)
    model_info_names: Final = [
        str(row["model_name"])
        for row in expand_wildcard_deployments_for_model_info(
            [dict(deployment) for deployment in router.registry().deployments() or []], router
        )
    ]

    assert {
        listed_id: _model_the_server_received(router, openai_compatible_server, listed_id) for listed_id in v1_models
    } == served_id_by_listed_id
    assert sorted(model_info_names) == sorted(v1_models)


@pytest.mark.parametrize(
    ("model_name", "pinned_provider", "catalog_id", "listed_id"),
    [
        pytest.param(
            "my-*",
            "gemini",
            "gemini/gemini-pinned-static-9",
            "my-gemini-pinned-static-9",
            id="slashless-name",
        ),
        pytest.param(
            "gemini/*",
            "gemini",
            "gemini/gemini-pinned-static-9",
            "gemini/gemini-pinned-static-9",
            id="provider-name",
        ),
        pytest.param(
            "my-*",
            "groq",
            "groq/openai/pinned-static-oss-9",
            "my-openai/pinned-static-oss-9",
            id="catalog-id-with-an-org",
        ),
    ],
)
def test_a_catch_all_pinned_to_a_static_catalog_keeps_listing_catalog_ids_without_the_provider_prefix(
    monkeypatch: pytest.MonkeyPatch, model_name: str, pinned_provider: str, catalog_id: str, listed_id: str
) -> None:
    import litellm
    from litellm import Router
    from litellm.proxy.auth.model_checks import expand_wildcard_deployments_for_model_info

    monkeypatch.setattr(litellm, "check_provider_endpoint", False)
    monkeypatch.setenv("GEMINI_API_KEY", "gemini-pinned-static-catalog")
    router: Final = Router(
        model_list=[
            {"model_name": model_name, "litellm_params": {"model": "*", "custom_llm_provider": pinned_provider}}
        ]
    )
    catalog_model: Final = catalog_id.rsplit("/", 1)[-1]
    with _registered_chat_models({catalog_id: pinned_provider}):
        v1_models: Final = _v1_models(router, model_name)
        model_info_names: Final = [
            str(row["model_name"])
            for row in expand_wildcard_deployments_for_model_info(
                [dict(deployment) for deployment in router.registry().deployments() or []], router
            )
        ]

    assert [listed for listed in v1_models if listed.endswith(catalog_model)] == [listed_id]
    assert [listed for listed in model_info_names if listed.endswith(catalog_model)] == [listed_id]


@pytest.mark.parametrize(("model_name", "listed_org_id"), [("vllm/*", "vllm/gpt-oss-20b"), ("*", "gpt-oss-20b")])
def test_a_custom_llm_provider_that_keeps_the_deployment_prefix_lists_only_ids_that_reach_a_served_model(
    openai_compatible_server: respx.MockRouter, monkeypatch: pytest.MonkeyPatch, model_name: str, listed_org_id: str
) -> None:
    import litellm

    monkeypatch.setattr(litellm, "check_provider_endpoint", True)
    router: Final = _wildcard_router(model_name, "openai/*", custom_llm_provider="hosted_vllm")

    assert {
        listed_id: _model_the_server_received(router, openai_compatible_server, listed_id)
        for listed_id in _v1_models(router, model_name)
    } == {listed_org_id: _SERVED_ORG_ID}


def test_a_blank_custom_llm_provider_lists_the_same_reachable_ids_as_an_unset_one(
    openai_compatible_server: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    import litellm

    monkeypatch.setattr(litellm, "check_provider_endpoint", True)
    router: Final = _wildcard_router("openai/*", "openai/*", custom_llm_provider="")

    assert {
        listed_id: _model_the_server_received(router, openai_compatible_server, listed_id)
        for listed_id in _v1_models(router, "openai/*")
    } == {"openai/openai/gpt-oss-20b": _SERVED_ORG_ID, "openai/Qwen/Qwen3-8B": _SERVED_HUB_ID}


def test_a_static_catalog_id_stored_with_the_provider_prefix_still_lists_and_reaches_its_model(
    openai_compatible_server: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    import litellm

    monkeypatch.setattr(litellm, "check_provider_endpoint", False)
    catalog_id: Final = "openai/static-catalog-listing-model"
    router: Final = _wildcard_router("openai/*", "openai/*")
    with _registered_chat_models({catalog_id: "openai"}):
        v1_models: Final = _v1_models(router, "openai/*")

    assert catalog_id in v1_models
    assert _model_the_server_received(router, openai_compatible_server, catalog_id) == catalog_id.removeprefix(
        "openai/"
    )


def test_a_catch_all_over_a_live_listing_keeps_listing_an_org_id_that_reaches_the_served_model(
    openai_compatible_server: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    import litellm
    from litellm.proxy.auth.model_checks import expand_wildcard_deployments_for_model_info

    monkeypatch.setattr(litellm, "check_provider_endpoint", True)
    router: Final = _wildcard_router("*", "openai/*")
    v1_models: Final = _v1_models(router, "*")
    model_info_names: Final = [
        str(row["model_name"])
        for row in expand_wildcard_deployments_for_model_info(
            [dict(deployment) for deployment in router.get_model_list() or []], router
        )
    ]

    assert _SERVED_ORG_ID in v1_models
    assert _SERVED_ORG_ID in model_info_names
    assert _model_the_server_received(router, openai_compatible_server, _SERVED_ORG_ID) == _SERVED_ORG_ID


def test_a_deployment_that_turns_on_its_own_live_listing_lists_ids_that_reach_the_served_models(
    openai_compatible_server: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    import litellm

    monkeypatch.setattr(litellm, "check_provider_endpoint", False)
    router: Final = _wildcard_router("openai/*", "openai/*", check_provider_endpoint=True)

    assert {
        listed_id: _model_the_server_received(router, openai_compatible_server, listed_id)
        for listed_id in _v1_models(router, "openai/*")
    } == {"openai/openai/gpt-oss-20b": _SERVED_ORG_ID, "openai/Qwen/Qwen3-8B": _SERVED_HUB_ID}


def test_a_deployment_that_turns_off_the_global_live_listing_keeps_its_static_catalog_ids(
    openai_compatible_server: respx.MockRouter, monkeypatch: pytest.MonkeyPatch
) -> None:
    import litellm

    monkeypatch.setattr(litellm, "check_provider_endpoint", True)
    catalog_id: Final = "openai/static-catalog-listing-model"
    router: Final = _wildcard_router("openai/*", "openai/*", check_provider_endpoint=False)
    with _registered_chat_models({catalog_id: "openai"}):
        v1_models: Final = _v1_models(router, "openai/*")

    assert catalog_id in v1_models
    assert _model_the_server_received(router, openai_compatible_server, catalog_id) == catalog_id.removeprefix(
        "openai/"
    )


@pytest.mark.usefixtures("openai_compatible_server")
@pytest.mark.parametrize("key_model", ["openai/gpt-*", "openai/zz-*"])
def test_a_keys_wildcard_no_deployment_serves_lists_no_name_the_live_listing_lacks(
    monkeypatch: pytest.MonkeyPatch, key_model: str
) -> None:
    import litellm
    from litellm.proxy.auth.model_checks import get_complete_model_list

    monkeypatch.setattr(litellm, "check_provider_endpoint", True)
    monkeypatch.setenv("OPENAI_API_BASE", _SERVER_API_BASE)
    monkeypatch.setenv("OPENAI_API_KEY", "<API_KEY>")
    key_listing: Final = get_complete_model_list(
        key_models=[key_model],
        team_models=[],
        proxy_model_list=["bt/*"],
        user_model=None,
        infer_model_from_keys=False,
        llm_router=_wildcard_router("bt/*", "openai/*"),
    )

    assert key_listing == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "requested_model, token_aliases",
    [
        ("free-key", {"aliases": {"free-key": "free-model"}}),
        ("free-team", {"team_model_aliases": {"free-team": "free-model"}}),
        ("free-team", {"team_model_aliases": {"free-team": "free-model"}, "aliases": {"free-model": "paid-model"}}),
        ("free-model", {"aliases": {"paid-model": "free-model"}}),
        ("free-team", {"team_model_aliases": {"free-team": ""}}),
        (
            "free-team",
            {"team_id": "t1", "team_model_aliases": {"free-team": "model_name_t1_deleted"}},
        ),
    ],
)
async def test_caller_alias_target_matches_the_model_add_litellm_data_to_request_dispatches(
    requested_model: str, token_aliases: Mapping[str, object]
) -> None:
    from unittest.mock import MagicMock

    from fastapi import Request

    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.litellm_pre_call_utils import caller_alias_target
    from litellm.proxy.litellm_pre_call_utils import add_litellm_data_to_request

    router: Final = Router(
        model_list=[
            {"model_name": "free-model", "litellm_params": {"model": "openai/free-backend", "api_key": "sk-fixture"}},
            {"model_name": "paid-model", "litellm_params": {"model": "openai/paid-backend", "api_key": "sk-fixture"}},
        ]
    )
    valid_token: Final = UserAPIKeyAuth(api_key="hashed-key", **token_aliases)
    request: Final = MagicMock(spec=Request)
    request.url = MagicMock()
    request.url.path = "/v1/chat/completions"
    request.method = "POST"
    request.query_params = {}
    request.headers = {"Content-Type": "application/json"}
    request.client = MagicMock()
    request.client.host = "127.0.0.1"

    with patch("litellm.proxy.proxy_server.llm_router", router):
        dispatched: Final = await add_litellm_data_to_request(
            data={"model": requested_model},
            request=request,
            user_api_key_dict=valid_token,
            proxy_config=MagicMock(),
            general_settings={},
            version="test-version",
        )
        served: Final = caller_alias_target(requested_model, valid_token, router)
        assert served == dispatched["model"]


@pytest.mark.usefixtures("fresh_available_models_cache")
@respx.mock
def test_unprefixed_partial_wildcard_expands_from_subpath_endpoint_when_deployment_opts_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.auth.model_checks import expand_wildcard_deployments_for_model_info, get_complete_model_list

    monkeypatch.setattr(litellm, "check_provider_endpoint", False)
    models_route: Final = respx.get("http://gateway.example/subpath/v1/models").mock(
        return_value=httpx.Response(
            200,
            json={
                "data": [
                    {"id": "gemini-4-example"},
                    {"id": "gemini-2.5-flash"},
                    {"id": "gpt-4o"},
                ]
            },
        )
    )
    deployment: Final = {
        "model_name": "gemini-*",
        "litellm_params": {
            "model": "openai/gemini-*",
            "api_base": "http://gateway.example/subpath/v1",
            "api_key": "gw-key",
            "check_provider_endpoint": True,
        },
        "model_info": {"id": "dep-gemini"},
    }
    router: Final = Router(model_list=[deployment])

    listed: Final = get_complete_model_list(
        key_models=[],
        team_models=[],
        proxy_model_list=["gemini-*"],
        user_model=None,
        infer_model_from_keys=False,
        return_wildcard_routes=False,
        llm_router=router,
    )
    info_rows: Final = expand_wildcard_deployments_for_model_info([deployment])
    info_names: Final = {row["model_name"] for row in info_rows}

    assert listed == ["gemini-4-example", "gemini-2.5-flash"]
    assert info_names == {"gemini-4-example", "gemini-2.5-flash"}
    assert models_route.called
    assert models_route.calls.last.request.headers["authorization"] == "Bearer gw-key"


@pytest.mark.usefixtures("fresh_available_models_cache")
@respx.mock
def test_deployment_check_provider_endpoint_false_overrides_global_flag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.auth.model_checks import get_complete_model_list

    monkeypatch.setattr(litellm, "check_provider_endpoint", True)
    models_route: Final = respx.get("http://gateway.example/v1/models").mock(
        return_value=httpx.Response(200, json={"data": [{"id": "gemini-4-example"}]})
    )
    deployment: Final = {
        "model_name": "gemini-*",
        "litellm_params": {
            "model": "openai/gemini-*",
            "api_base": "http://gateway.example/v1",
            "api_key": "gw-key",
            "check_provider_endpoint": False,
        },
    }
    router: Final = Router(model_list=[deployment])

    listed: Final = get_complete_model_list(
        key_models=[],
        team_models=[],
        proxy_model_list=["gemini-*"],
        user_model=None,
        infer_model_from_keys=False,
        return_wildcard_routes=False,
        llm_router=router,
    )

    assert listed == []
    assert not models_route.called


@pytest.mark.parametrize(
    ("key_models", "team_models", "expected"),
    [
        (["model-A"], ["model-B"], []),
        (["model-A", "model-B"], ["model-B"], ["model-B"]),
        (["model-A"], ["no-default-models"], []),
        (["no-default-models"], ["model-B"], []),
        (["openai/gpt-4o"], ["openai/*"], ["openai/gpt-4o"]),
        (["openai/*"], ["openai/gpt-4o"], ["openai/gpt-4o"]),
        (["*"], ["model-B"], ["model-B"]),
        (["model-A"], ["*"], ["model-A"]),
        (["model-A"], ["all-proxy-models"], ["model-A"]),
        (["all-proxy-models"], ["model-B"], ["model-B"]),
        (["all-team-models"], ["model-B"], ["model-B"]),
        (["model-A"], [], ["model-A"]),
        ([], ["model-B"], ["model-B"]),
    ],
)
def test_get_complete_model_list_intersects_key_and_team_models(
    key_models: list[str],
    team_models: list[str],
    expected: list[str],
) -> None:
    from litellm.proxy.auth.model_checks import get_complete_model_list

    result: Final = get_complete_model_list(
        key_models=key_models,
        team_models=team_models,
        proxy_model_list=["model-A", "model-B", "openai/gpt-4o"],
        user_model=None,
        infer_model_from_keys=False,
        return_wildcard_routes=False,
        llm_router=None,
        expand_wildcard_routes=False,
    )

    assert result == expected


def test_get_complete_model_list_intersects_wildcard_key_and_team_against_wildcard_deployment() -> None:
    from litellm import Router
    from litellm.proxy.auth.model_checks import get_complete_model_list

    router: Final = Router(
        model_list=[
            {
                "model_name": "openai/*",
                "litellm_params": {"model": "openai/*"},
            }
        ]
    )

    result: Final = get_complete_model_list(
        key_models=["openai/gpt-*"],
        team_models=["openai/*"],
        proxy_model_list=["openai/*"],
        user_model=None,
        infer_model_from_keys=False,
        return_wildcard_routes=False,
        llm_router=router,
    )

    assert len(result) > 0
    assert all(model.startswith("openai/gpt-") for model in result)


@pytest.mark.parametrize(
    ("key_models", "team_models"),
    [
        (["openai/*"], ["openai/*"]),
        (["openai/*"], ["hosted_vllm/*", "openai/gpt-4o-mini"]),
        (["hosted_vllm/*"], ["hosted_vllm/*"]),
        (["hosted_vllm/qwen-*"], ["hosted_vllm/*"]),
        (["hosted_vllm/*"], ["hosted_vllm/qwen-*"]),
        (["*"], ["hosted_vllm/*"]),
    ],
)
@pytest.mark.parametrize("return_wildcard_routes", [False, True])
@respx.mock
def test_team_scoped_listing_asks_a_provider_catalog_only_as_often_as_the_keys_own_listing(
    key_models: list[str], team_models: list[str], return_wildcard_routes: bool
) -> None:
    from litellm.proxy.auth.model_checks import get_complete_model_list

    catalog_route: Final = respx.get("http://vllm-catalog-down.test:8000/v1/models").mock(
        return_value=httpx.Response(401, json={"error": "invalid api key"})
    )
    router: Final = Router(
        model_list=[
            {"model_name": "openai/*", "litellm_params": {"model": "openai/*"}},
            {
                "model_name": "hosted_vllm/*",
                "litellm_params": {
                    "model": "hosted_vllm/*",
                    "api_base": "http://vllm-catalog-down.test:8000/v1",
                    "check_provider_endpoint": True,
                },
            },
        ]
    )
    proxy_model_list: Final = router.registry().names()

    def catalog_calls_for(team_models_to_intersect: list[str]) -> int:
        calls_before: Final = catalog_route.call_count
        get_complete_model_list(
            key_models=key_models,
            team_models=team_models_to_intersect,
            proxy_model_list=proxy_model_list,
            user_model=None,
            infer_model_from_keys=False,
            llm_router=router,
            return_wildcard_routes=return_wildcard_routes,
        )
        return catalog_route.call_count - calls_before

    assert catalog_calls_for(team_models) == catalog_calls_for([])


@pytest.mark.parametrize("key_pattern", ["openai/gpt-4.*", "openai/gpt-4?o*", "openai/gpt-(4o|5)*"])
def test_team_scoped_listing_keeps_team_models_a_regex_key_pattern_can_call(key_pattern: str) -> None:
    from litellm.proxy.auth.auth_checks import model_matches_any_wildcard_pattern_in_list
    from litellm.proxy.auth.model_checks import get_complete_model_list

    router: Final = Router(model_list=[{"model_name": "openai/gpt-4o*", "litellm_params": {"model": "openai/gpt-4o*"}}])

    def listing(key_models: list[str]) -> list[str]:
        return get_complete_model_list(
            key_models=key_models,
            team_models=["openai/gpt-4o*"],
            proxy_model_list=router.registry().names(),
            user_model=None,
            infer_model_from_keys=False,
            llm_router=router,
        )

    callable_team_models: Final = [
        model for model in listing([]) if model_matches_any_wildcard_pattern_in_list(model, [key_pattern])
    ]

    assert callable_team_models
    assert set(callable_team_models) <= set(listing([key_pattern]))


def _openai_wildcard_and_finetune_listing() -> Callable[[list[str], list[str]], list[str]]:
    from litellm.proxy.auth.model_checks import get_complete_model_list

    router: Final = Router(
        model_list=[
            {"model_name": "openai/*", "litellm_params": {"model": "openai/*"}},
            {"model_name": "openai/my-finetune", "litellm_params": {"model": "openai/ft:gpt-4o-mini:org::abc"}},
        ]
    )

    def listing(key_models: list[str], team_models: list[str]) -> list[str]:
        return sorted(
            get_complete_model_list(
                key_models=key_models,
                team_models=team_models,
                proxy_model_list=router.registry().names(),
                user_model=None,
                infer_model_from_keys=False,
                llm_router=router,
                team_id="team-1",
            )
        )

    return listing


@pytest.mark.parametrize(
    ("key_models", "team_models", "same_listing_as"),
    [
        (["openai/*"], ["*"], (["openai/*"], ["all-proxy-models"])),
        (["*"], ["*"], (["*"], ["all-proxy-models"])),
    ],
)
def test_team_scoped_listing_treats_a_bare_star_team_like_every_model(
    key_models: list[str], team_models: list[str], same_listing_as: tuple[list[str], list[str]]
) -> None:
    listing: Final = _openai_wildcard_and_finetune_listing()

    assert listing(key_models, team_models) == listing(*same_listing_as)


@pytest.mark.parametrize("team_models", [["openai/*"], ["openai/gpt-*"]])
def test_team_scoped_listing_of_a_star_key_is_its_own_listing_minus_what_the_team_refuses(
    team_models: list[str],
) -> None:
    from litellm.proxy.auth.auth_checks import model_matches_any_wildcard_pattern_in_list

    listing: Final = _openai_wildcard_and_finetune_listing()
    own_listing_the_team_allows: Final = [
        model
        for model in listing(["*"], [])
        if model_matches_any_wildcard_pattern_in_list(model=model, allowed_model_list=team_models)
    ]

    assert own_listing_the_team_allows
    assert listing(["*"], team_models) == own_listing_the_team_allows


def test_team_scoped_listing_adds_no_name_beyond_the_key_or_team_listing() -> None:
    listing: Final = _openai_wildcard_and_finetune_listing()

    assert set(listing(["openai/*"], ["openai/*"])) <= set(listing(["openai/*"], [])) | set(listing([], ["openai/*"]))
    assert "openai/my-finetune" in listing(["openai/*"], ["openai/*", "openai/my-finetune"])


def test_get_complete_model_list_preserves_router_model_group_alias_across_key_team_intersection() -> None:
    from litellm import Router
    from litellm.proxy.auth.model_checks import get_complete_model_list

    router: Final = Router(
        model_list=[
            {
                "model_name": "gpt-4.1",
                "litellm_params": {"model": "openai/gpt-4.1"},
            },
            {
                "model_name": "other-model",
                "litellm_params": {"model": "openai/gpt-4o"},
            },
        ],
        model_group_alias={"legacy": "gpt-4.1"},
    )

    key_has_alias: Final = get_complete_model_list(
        key_models=["legacy"],
        team_models=["gpt-4.1"],
        proxy_model_list=["gpt-4.1", "other-model"],
        user_model=None,
        infer_model_from_keys=False,
        return_wildcard_routes=False,
        llm_router=router,
    )
    assert key_has_alias == ["legacy"]

    team_has_alias: Final = get_complete_model_list(
        key_models=["gpt-4.1"],
        team_models=["legacy"],
        proxy_model_list=["gpt-4.1", "other-model"],
        user_model=None,
        infer_model_from_keys=False,
        return_wildcard_routes=False,
        llm_router=router,
    )
    assert team_has_alias == ["legacy"]

    team_alias_target_not_on_key: Final = get_complete_model_list(
        key_models=["other-model"],
        team_models=["legacy"],
        proxy_model_list=["gpt-4.1", "other-model"],
        user_model=None,
        infer_model_from_keys=False,
        return_wildcard_routes=False,
        llm_router=router,
    )
    assert team_alias_target_not_on_key == []

    disjoint: Final = get_complete_model_list(
        key_models=["legacy"],
        team_models=["other-model"],
        proxy_model_list=["gpt-4.1", "other-model"],
        user_model=None,
        infer_model_from_keys=False,
        return_wildcard_routes=False,
        llm_router=router,
    )
    assert disjoint == []


@pytest.mark.parametrize(
    ("team_models", "only_model_access_groups", "expected"),
    [
        (["probe-l4"], False, ["l4grp", "probe-l4"]),
        (["probe-l4"], True, ["l4grp"]),
        (["model-B"], False, []),
        (["model-B"], True, []),
    ],
)
def test_get_complete_model_list_keeps_a_key_access_group_name_while_the_team_allows_a_member(
    team_models: list[str],
    only_model_access_groups: bool,
    expected: list[str],
) -> None:
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.auth.model_checks import get_complete_model_list, get_key_models

    access_groups: Final = {"l4grp": ["probe-l4"]}
    proxy_models: Final = ["probe-l4", "model-B"]
    key_models: Final = get_key_models(
        user_api_key_dict=UserAPIKeyAuth(models=["l4grp"]),
        proxy_model_list=proxy_models,
        model_access_groups=access_groups,
        include_model_access_groups=True,
    )

    listed: Final = get_complete_model_list(
        key_models=key_models,
        team_models=team_models,
        proxy_model_list=proxy_models,
        user_model=None,
        infer_model_from_keys=False,
        model_access_groups=access_groups,
        include_model_access_groups=True,
        only_model_access_groups=only_model_access_groups,
        expand_wildcard_routes=False,
    )

    assert listed == expected


def test_accessible_provider_credentials_and_nested_access_groups_expand_once() -> None:
    from litellm import Router
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.auth.model_checks import get_complete_model_list, get_key_models, get_team_models
    from litellm.proxy.openai_files_endpoints.common_utils import _accessible_provider_credentials

    router: Final = Router(
        model_list=[
            {
                "model_name": "model-a",
                "litellm_params": {"model": "openai/gpt-4o", "api_key": "<API_KEY>"},
                "model_info": {"access_groups": ["team-group"]},
            }
        ]
    )
    allowed_auth: Final = UserAPIKeyAuth(models=["model-a"], team_models=["team-group"], team_id="team-1")
    creds: Final = _accessible_provider_credentials(router, allowed_auth, "openai")
    assert creds is not None and creds.get("custom_llm_provider") == "openai"

    denied_auth: Final = UserAPIKeyAuth(models=["model-b"], team_models=["team-group"], team_id="team-1")
    assert _accessible_provider_credentials(router, denied_auth, "openai") is None

    nested_groups: Final = {"outer": ["model-a"], "model-a": ["model-b"]}
    proxy_models: Final = ["model-a", "model-b"]
    key_expanded: Final = get_key_models(
        user_api_key_dict=UserAPIKeyAuth(models=["outer"], team_models=["model-b"]),
        proxy_model_list=proxy_models,
        model_access_groups=nested_groups,
    )
    team_expanded: Final = get_team_models(
        team_models=["model-b"],
        proxy_model_list=proxy_models,
        model_access_groups=nested_groups,
    )
    assert (
        get_complete_model_list(
            key_models=key_expanded,
            team_models=team_expanded,
            proxy_model_list=proxy_models,
            user_model=None,
            infer_model_from_keys=False,
            return_wildcard_routes=False,
            llm_router=None,
            model_access_groups=nested_groups,
            expand_wildcard_routes=False,
        )
        == []
    )


def test_get_complete_model_list_matches_key_wildcard_against_team_alias_and_public_name() -> None:
    from litellm import Router
    from litellm.proxy.auth.model_checks import get_complete_model_list

    internal_name: Final = "model_name_team-1_internal-gpt"
    router: Final = Router(
        model_list=[
            {
                "model_name": internal_name,
                "litellm_params": {"model": "openai/gpt-4o"},
                "model_info": {"team_id": "team-1", "team_public_model_name": "openai/custom-gpt"},
            }
        ]
    )

    result: Final = get_complete_model_list(
        key_models=["openai/*"],
        team_models=[internal_name],
        proxy_model_list=[internal_name],
        user_model=None,
        infer_model_from_keys=False,
        return_wildcard_routes=False,
        llm_router=router,
        team_id="team-1",
        expand_wildcard_routes=False,
        team_model_aliases={"openai/fast": internal_name},
    )
    assert result == ["openai/custom-gpt", "openai/fast"]


def test_get_complete_model_list_respects_use_team_public_model_name_false(monkeypatch: pytest.MonkeyPatch) -> None:
    import litellm.proxy.proxy_server as proxy_server
    from litellm import Router
    from litellm.proxy.auth.model_checks import get_complete_model_list

    internal_name: Final = "model_name_team-1_internal-gpt"
    router: Final = Router(
        model_list=[
            {
                "model_name": internal_name,
                "litellm_params": {"model": "openai/gpt-4o"},
                "model_info": {"team_id": "team-1", "team_public_model_name": "openai/custom-gpt"},
            }
        ]
    )

    monkeypatch.setattr(proxy_server, "general_settings", {"use_team_public_model_name": False})

    public_wildcard_result: Final = get_complete_model_list(
        key_models=["openai/*"],
        team_models=[internal_name],
        proxy_model_list=[internal_name],
        user_model=None,
        infer_model_from_keys=False,
        return_wildcard_routes=False,
        llm_router=router,
        team_id="team-1",
        expand_wildcard_routes=False,
    )
    assert public_wildcard_result == []

    internal_wildcard_result: Final = get_complete_model_list(
        key_models=["model_name_team-1_*"],
        team_models=[internal_name],
        proxy_model_list=[internal_name],
        user_model=None,
        infer_model_from_keys=False,
        return_wildcard_routes=False,
        llm_router=router,
        team_id="team-1",
        expand_wildcard_routes=False,
    )
    assert internal_wildcard_result == [internal_name]


def test_get_complete_model_list_keeps_internal_team_model_granted_by_public_name() -> None:
    from litellm import Router
    from litellm.proxy.auth.model_checks import get_complete_model_list

    internal_name: Final = "model_name_team-1_abc"
    router: Final = Router(
        model_list=[
            {
                "model_name": internal_name,
                "litellm_params": {"model": "openai/gpt-4o"},
                "model_info": {"team_id": "team-1", "team_public_model_name": "team-chat"},
            }
        ]
    )

    owner_result: Final = get_complete_model_list(
        key_models=[internal_name],
        team_models=["team-chat"],
        proxy_model_list=[internal_name],
        user_model=None,
        infer_model_from_keys=False,
        return_wildcard_routes=False,
        llm_router=router,
        team_id="team-1",
        expand_wildcard_routes=False,
    )
    assert owner_result == [internal_name]

    other_team_result: Final = get_complete_model_list(
        key_models=[internal_name],
        team_models=["team-chat"],
        proxy_model_list=[internal_name],
        user_model=None,
        infer_model_from_keys=False,
        return_wildcard_routes=False,
        llm_router=router,
        team_id="team-2",
        expand_wildcard_routes=False,
    )
    assert other_team_result == []

    dropped_with_stale_alias_result: Final = get_complete_model_list(
        key_models=[internal_name],
        team_models=["other-model"],
        proxy_model_list=[internal_name, "other-model"],
        user_model=None,
        infer_model_from_keys=False,
        return_wildcard_routes=False,
        llm_router=router,
        team_id="team-1",
        expand_wildcard_routes=False,
        team_model_aliases={"stale-alias": internal_name},
    )
    assert dropped_with_stale_alias_result == ["stale-alias"]

    callable_team_alias_result: Final = get_complete_model_list(
        key_models=["fast"],
        team_models=["other-model"],
        proxy_model_list=["gpt-4.1", "other-model"],
        user_model=None,
        infer_model_from_keys=False,
        return_wildcard_routes=False,
        team_id="team-1",
        expand_wildcard_routes=False,
        team_model_aliases={"fast": "gpt-4.1"},
    )
    assert callable_team_alias_result == ["fast"]


@pytest.mark.parametrize(
    ("key_models", "alias_target"),
    [(["model-A"], "model-A"), (["openai/*"], "openai/gpt-4o")],
)
def test_team_scoped_listing_keeps_a_team_alias_whose_target_the_key_can_call(
    key_models: list[str], alias_target: str
) -> None:
    from litellm.proxy.auth.model_checks import get_complete_model_list

    listed: Final = get_complete_model_list(
        key_models=key_models,
        team_models=["model-B"],
        proxy_model_list=["model-A", "model-B"],
        user_model=None,
        infer_model_from_keys=False,
        team_id="team-1",
        expand_wildcard_routes=False,
        team_model_aliases={"team-alias": alias_target},
    )
    assert listed == ["team-alias"]


def test_get_complete_model_list_keeps_global_model_alias_granted_by_target(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy.auth.model_checks import get_complete_model_list

    monkeypatch.setattr(litellm, "model_alias_map", {"friendly": "gpt-4.1"})

    result: Final = get_complete_model_list(
        key_models=["friendly"],
        team_models=["gpt-4.1"],
        proxy_model_list=["gpt-4.1"],
        user_model=None,
        infer_model_from_keys=False,
        return_wildcard_routes=False,
        expand_wildcard_routes=False,
    )
    assert result == ["friendly"]


def test_provider_wildcard_lists_every_decision_model_the_cost_map_prices(local_model_cost_map: None) -> None:
    decision_models: Final = {
        (str(row["litellm_provider"]), model)
        for model, row in litellm.model_cost.items()
        if (is_decisions_model_mode(row.get("mode")) or "/v1/decisions" in row.get("supported_endpoints", ()))
        and not is_hidden_as_retired(row)
        and str(row["litellm_provider"]) != "azure"
    }
    assert decision_models, "the bundled cost map prices no decision model"
    listed_by_wildcard: Final = {
        provider: frozenset(get_known_models_from_wildcard(f"{provider}/*"))
        for provider in {provider for provider, _model in decision_models}
    }

    unlisted: Final = sorted(
        (provider, model)
        for provider, model in decision_models
        if _under_wildcard_prefix(model, provider, provider) not in listed_by_wildcard[provider]
    )

    assert unlisted == [], f"`<provider>/*` does not list these decision models: {unlisted}"


@pytest.mark.parametrize(
    ("model_name", "expected_ids"),
    [
        ("*", ["gpt-4.1", "acme-corp/my-byok/claude-sonnet-4"]),
        (
            "github_copilot/*",
            ["github_copilot/gpt-4.1", "github_copilot/acme-corp/my-byok/claude-sonnet-4"],
        ),
        (
            "my-copilot/*",
            ["my-copilot/gpt-4.1", "my-copilot/acme-corp/my-byok/claude-sonnet-4"],
        ),
    ],
)
def test_github_copilot_wildcard_expansion_preserves_byok_ids_and_filters_utility_models(
    monkeypatch: pytest.MonkeyPatch, model_name: str, expected_ids: list[str]
) -> None:
    from litellm import utils as litellm_utils
    from litellm.llms.custom_httpx.http_handler import HTTPHandler
    from litellm.llms.github_copilot.model_info import (
        GithubCopilotListingCaller,
        github_copilot_listing_caller,
    )
    from litellm.llms.github_copilot.per_user_auth import _SESSION_CACHE
    from litellm.proxy.auth.model_checks import get_complete_model_list
    from litellm.types.utils import CredentialItem

    litellm_utils._model_cache.flush_cache()
    _SESSION_CACHE.flush_cache()

    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == "https://api.github.com/copilot_internal/user":
            return httpx.Response(200, json={"endpoints": {"api": "https://api.githubcopilot.com"}}, request=request)
        if str(request.url) == "https://api.githubcopilot.com/models":
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"id": "gpt-4.1", "model_picker_enabled": True, "capabilities": {"type": "chat"}},
                        {
                            "id": "acme-corp/my-byok/claude-sonnet-4",
                            "model_picker_enabled": True,
                            "capabilities": {"type": "chat"},
                        },
                        {
                            "id": "gpt-4o-mini-utility",
                            "model_picker_enabled": False,
                            "capabilities": {"type": "chat"},
                        },
                        {
                            "id": "text-embedding-3-small",
                            "model_picker_enabled": False,
                            "capabilities": {"type": "embeddings"},
                        },
                    ]
                },
                request=request,
            )
        pytest.fail(f"unexpected request to {request.url}")

    sync_client: Final = HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(handler)))
    credential: Final = CredentialItem(
        credential_name="copilot-per-user",
        credential_values={"github_copilot_auth_type": "per_user_oauth"},
        credential_info={},
    )
    router: Final = Router(
        model_list=[
            {
                "model_name": model_name,
                "litellm_params": {
                    "model": "github_copilot/*",
                    "litellm_credential_name": "copilot-per-user",
                    "check_provider_endpoint": True,
                },
            }
        ]
    )

    monkeypatch.setattr(litellm, "check_provider_endpoint", False)
    monkeypatch.setattr(litellm, "credential_list", [credential])
    monkeypatch.setattr(litellm, "module_level_client", sync_client)

    caller: Final = GithubCopilotListingCaller(
        user_id="user-a",
        connections={"copilot-per-user": {"access_token": "user-a-token", "github_host": "github.com"}},
    )
    with github_copilot_listing_caller(caller):
        listed: Final = get_complete_model_list(
            key_models=[],
            team_models=[],
            proxy_model_list=[model_name],
            user_model=None,
            infer_model_from_keys=False,
            return_wildcard_routes=False,
            llm_router=router,
        )

    assert listed == expected_ids

    utility_request_name: Final = (
        "gpt-4o-mini-utility" if model_name == "*" else f"{model_name.removesuffix('*')}gpt-4o-mini-utility"
    )
    routed: Final = router.get_available_deployment(model=utility_request_name)
    assert routed is not None
    assert routed["litellm_params"]["model"] == "github_copilot/gpt-4o-mini-utility"


def test_key_limited_to_the_github_copilot_wildcard_without_a_copilot_deployment_lists_the_bundled_copilot_models(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm.proxy.auth.model_checks import get_complete_model_list

    monkeypatch.setattr(litellm, "check_provider_endpoint", False)
    router: Final = Router(
        model_list=[{"model_name": "gpt-x", "litellm_params": {"model": "openai/gpt-4o-mini", "api_key": "test-key"}}]
    )

    listed: Final = get_complete_model_list(
        key_models=["github_copilot/*"],
        team_models=[],
        proxy_model_list=["gpt-x"],
        user_model=None,
        infer_model_from_keys=False,
        llm_router=router,
    )

    copilot_ids: Final = [name for name in listed if name.startswith("github_copilot/")]
    assert copilot_ids
    assert all(litellm.model_cost[name]["litellm_provider"] == "github_copilot" for name in copilot_ids)


def test_github_copilot_wildcard_follows_check_provider_endpoint_opt_in_and_opt_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm import utils as litellm_utils
    from litellm.llms.custom_httpx.http_handler import HTTPHandler
    from litellm.llms.github_copilot.model_info import (
        GithubCopilotListingCaller,
        github_copilot_listing_caller,
    )
    from litellm.llms.github_copilot.per_user_auth import _SESSION_CACHE
    from litellm.proxy.auth.model_checks import get_complete_model_list
    from litellm.types.utils import CredentialItem

    litellm_utils._model_cache.flush_cache()
    _SESSION_CACHE.flush_cache()
    calls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(str(request.url))
        if str(request.url) == "https://api.github.com/copilot_internal/user":
            return httpx.Response(200, json={"endpoints": {"api": "https://api.githubcopilot.com"}}, request=request)
        return httpx.Response(200, json={"data": [{"id": "live-byok-model"}]}, request=request)

    sync_client: Final = HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(handler)))
    credential: Final = CredentialItem(
        credential_name="copilot-per-user",
        credential_values={"github_copilot_auth_type": "per_user_oauth"},
        credential_info={},
    )
    monkeypatch.setattr(litellm, "credential_list", [credential])
    monkeypatch.setattr(litellm, "module_level_client", sync_client)
    monkeypatch.setattr(litellm, "check_provider_endpoint", False)

    caller: Final = GithubCopilotListingCaller(
        user_id="user-a",
        connections={"copilot-per-user": {"access_token": "user-a-token", "github_host": "github.com"}},
    )
    default_router: Final = Router(
        model_list=[
            {
                "model_name": "github_copilot/*",
                "litellm_params": {"model": "github_copilot/*", "litellm_credential_name": "copilot-per-user"},
            }
        ]
    )
    with github_copilot_listing_caller(caller):
        default_listed: Final = get_complete_model_list(
            key_models=[],
            team_models=[],
            proxy_model_list=["github_copilot/*"],
            user_model=None,
            infer_model_from_keys=False,
            return_wildcard_routes=False,
            llm_router=default_router,
        )
    assert "github_copilot/live-byok-model" not in default_listed
    assert calls == []

    monkeypatch.setattr(litellm, "check_provider_endpoint", True)
    opt_out_router: Final = Router(
        model_list=[
            {
                "model_name": "github_copilot/*",
                "litellm_params": {
                    "model": "github_copilot/*",
                    "litellm_credential_name": "copilot-per-user",
                    "check_provider_endpoint": False,
                },
            }
        ]
    )
    with github_copilot_listing_caller(caller):
        opt_out_listed: Final = get_complete_model_list(
            key_models=[],
            team_models=[],
            proxy_model_list=["github_copilot/*"],
            user_model=None,
            infer_model_from_keys=False,
            return_wildcard_routes=False,
            llm_router=opt_out_router,
        )
    assert "github_copilot/live-byok-model" not in opt_out_listed
    assert calls == []

    with github_copilot_listing_caller(caller):
        global_opt_in: Final = get_complete_model_list(
            key_models=[],
            team_models=[],
            proxy_model_list=["github_copilot/*"],
            user_model=None,
            infer_model_from_keys=False,
            return_wildcard_routes=False,
            llm_router=default_router,
        )
    assert global_opt_in == ["github_copilot/live-byok-model"]


def test_hydrate_preserves_github_copilot_per_user_credential_name(monkeypatch: pytest.MonkeyPatch) -> None:
    from litellm.proxy.auth.model_checks import _hydrate_litellm_credential_name
    from litellm.types.router import LiteLLM_Params
    from litellm.types.utils import CredentialItem

    monkeypatch.setattr(
        litellm,
        "credential_list",
        [
            CredentialItem(
                credential_name="copilot-per-user",
                credential_values={"github_copilot_auth_type": "per_user_oauth"},
                credential_info={},
            )
        ],
    )
    params: Final = LiteLLM_Params(model="github_copilot/*", litellm_credential_name="copilot-per-user")

    hydrated: Final = _hydrate_litellm_credential_name(params)

    assert hydrated is not None
    assert hydrated.litellm_credential_name == "copilot-per-user"


@pytest.mark.asyncio
async def test_proxy_v1_models_per_user_github_copilot_isolation_and_graceful_degradation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from unittest.mock import AsyncMock

    from litellm import utils as litellm_utils
    from litellm.llms.custom_httpx.http_handler import HTTPHandler
    from litellm.llms.github_copilot.per_user_auth import _SESSION_CACHE
    from litellm.proxy import proxy_server
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.credential_endpoints import user_provider_credentials
    from litellm.proxy.utils import ProxyLogging
    from litellm.types.utils import CredentialItem

    litellm_utils._model_cache.flush_cache()
    _SESSION_CACHE.flush_cache()

    user_connections: Final = {
        "user-a": {"copilot-per-user": {"access_token": "token-a", "github_host": "github.com"}},
        "user-b": {"copilot-per-user": {"access_token": "token-b", "github_host": "github.com"}},
        "user-unconnected": {},
        "user-outage": {"copilot-per-user": {"access_token": "token-outage", "github_host": "github.com"}},
    }

    async def fake_aget_user_provider_credentials(
        *, prisma_client: object, cache: object, user_id: str, credential_names: object
    ) -> dict[str, dict[str, str]]:
        return dict(user_connections.get(user_id, {}))

    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == "https://api.github.com/copilot_internal/user":
            return httpx.Response(200, json={"endpoints": {"api": "https://api.githubcopilot.com"}}, request=request)
        if str(request.url) == "https://api.githubcopilot.com/models":
            token: Final = request.headers.get("authorization", "").removeprefix("Bearer ")
            if token == "token-a":
                return httpx.Response(
                    200,
                    json={
                        "data": [
                            {"id": "claude-opus-4", "model_picker_enabled": True, "capabilities": {"type": "chat"}},
                            {
                                "id": "huggingface/enterprise-org/byok-a",
                                "model_picker_enabled": True,
                                "capabilities": {"type": "chat"},
                            },
                            {
                                "id": "gpt-4o-mini-utility",
                                "model_picker_enabled": False,
                                "capabilities": {"type": "chat"},
                            },
                        ]
                    },
                    request=request,
                )
            if token == "token-b":
                return httpx.Response(
                    200,
                    json={"data": [{"id": "gpt-4o", "model_picker_enabled": True, "capabilities": {"type": "chat"}}]},
                    request=request,
                )
            if token == "token-outage":
                return httpx.Response(503, json={"error": "capi unavailable"}, request=request)
        pytest.fail(f"unexpected request to {request.url}")

    sync_client: Final = HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(handler)))
    credential: Final = CredentialItem(
        credential_name="copilot-per-user",
        credential_values={"github_copilot_auth_type": "per_user_oauth"},
        credential_info={},
    )
    router: Final = Router(
        model_list=[
            {"model_name": "openai-gpt", "litellm_params": {"model": "openai/gpt-4o", "api_key": "test-key"}},
            {
                "model_name": "*",
                "litellm_params": {
                    "model": "github_copilot/*",
                    "litellm_credential_name": "copilot-per-user",
                    "check_provider_endpoint": True,
                },
            },
        ]
    )

    monkeypatch.setattr(litellm, "check_provider_endpoint", False)
    monkeypatch.setattr(litellm, "credential_list", [credential])
    monkeypatch.setattr(litellm, "module_level_client", sync_client)
    monkeypatch.setattr(litellm.utils, "_get_max_position_embeddings", lambda **_kw: None)
    monkeypatch.setattr(proxy_server, "llm_router", router)
    monkeypatch.setattr(proxy_server, "general_settings", {})
    monkeypatch.setattr(proxy_server, "user_model", None)
    monkeypatch.setattr(proxy_server, "prisma_client", object())
    monkeypatch.setattr(proxy_server, "user_api_key_cache", object())
    monkeypatch.setattr(
        proxy_server,
        "proxy_logging_obj",
        ProxyLogging(user_api_key_cache=proxy_server.user_api_key_cache),
    )
    cred_loader: Final = AsyncMock(side_effect=fake_aget_user_provider_credentials)
    monkeypatch.setattr(user_provider_credentials, "aget_user_provider_credentials", cred_loader)

    resp_a: Final = await proxy_server.model_list(
        user_api_key_dict=UserAPIKeyAuth(api_key="key-a", user_id="user-a")
    )
    resp_b: Final = await proxy_server.model_list(
        user_api_key_dict=UserAPIKeyAuth(api_key="key-b", user_id="user-b")
    )
    resp_unconnected: Final = await proxy_server.model_list(
        user_api_key_dict=UserAPIKeyAuth(api_key="key-c", user_id="user-unconnected")
    )
    resp_outage: Final = await proxy_server.model_list(
        user_api_key_dict=UserAPIKeyAuth(api_key="key-d", user_id="user-outage")
    )

    assert resp_a["object"] == "list"
    assert [row["id"] for row in resp_a["data"]] == [
        "openai-gpt",
        "claude-opus-4",
        "huggingface/enterprise-org/byok-a",
    ]
    assert [row["id"] for row in resp_b["data"]] == ["openai-gpt", "gpt-4o"]
    assert [row["id"] for row in resp_unconnected["data"]] == ["openai-gpt"]
    assert [row["id"] for row in resp_outage["data"]] == ["openai-gpt"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("deployment", "team_id", "team_models", "expected"),
    [
        pytest.param(
            {
                "model_name": "model_name_team-a_0001",
                "litellm_params": {
                    "model": "github_copilot/*",
                    "litellm_credential_name": "copilot-per-user",
                    "check_provider_endpoint": True,
                },
                "model_info": {"id": "team-copilot", "team_id": "team-a", "team_public_model_name": "copilot-user/*"},
            },
            "team-a",
            ["copilot-user/*"],
            "copilot-user/claude-opus-4",
            id="team model",
        ),
        pytest.param(
            {
                "model_name": "copilot/*",
                "litellm_params": {
                    "model": "github_copilot/gpt-4.1",
                    "litellm_credential_name": "copilot-per-user",
                    "check_provider_endpoint": True,
                },
            },
            None,
            [],
            "copilot/claude-opus-4",
            id="public wildcard on a fixed backend",
        ),
    ],
)
async def test_per_user_github_copilot_wildcard_lists_the_callers_copilot_models(
    monkeypatch: pytest.MonkeyPatch,
    deployment: dict[str, object],
    team_id: str | None,
    team_models: list[str],
    expected: str,
) -> None:
    from functools import partial
    from unittest.mock import AsyncMock

    from litellm import utils as litellm_utils
    from litellm.llms.custom_httpx.http_handler import HTTPHandler
    from litellm.llms.github_copilot.per_user_auth import _SESSION_CACHE
    from litellm.proxy.auth.model_checks import get_complete_model_list, run_model_listing
    from litellm.proxy.credential_endpoints import user_provider_credentials
    from litellm.types.utils import CredentialItem

    litellm_utils._model_cache.flush_cache()
    _SESSION_CACHE.flush_cache()

    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == "https://api.github.com/copilot_internal/user":
            return httpx.Response(200, json={"endpoints": {"api": "https://api.githubcopilot.com"}}, request=request)
        if str(request.url) == "https://api.githubcopilot.com/models":
            return httpx.Response(
                200,
                json={"data": [{"id": "claude-opus-4", "model_picker_enabled": True, "capabilities": {"type": "chat"}}]},
                request=request,
            )
        pytest.fail(f"unexpected request to {request.url}")

    monkeypatch.setattr(litellm, "check_provider_endpoint", False)
    monkeypatch.setattr(
        litellm,
        "credential_list",
        [
            CredentialItem(
                credential_name="copilot-per-user",
                credential_values={"github_copilot_auth_type": "per_user_oauth"},
                credential_info={},
            )
        ],
    )
    monkeypatch.setattr(
        litellm, "module_level_client", HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(handler)))
    )
    monkeypatch.setattr(
        user_provider_credentials,
        "aget_user_provider_credentials",
        AsyncMock(return_value={"copilot-per-user": {"access_token": "token-a", "github_host": "github.com"}}),
    )
    router: Final = Router(model_list=[deployment])

    listed: Final = await run_model_listing(
        partial(
            get_complete_model_list,
            key_models=[],
            team_models=team_models,
            proxy_model_list=router.registry().names(team_id=team_id),
            user_model=None,
            infer_model_from_keys=False,
            llm_router=router,
            team_id=team_id,
        ),
        user_id="user-a",
        llm_router=router,
        prisma_client=object(),
        user_api_key_cache=object(),
    )

    assert expected in listed


@pytest.mark.asyncio
async def test_agent_access_group_ceiling_preserves_per_user_copilot_models_and_skips_db_when_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from unittest.mock import AsyncMock

    from litellm import utils as litellm_utils
    from litellm.llms.custom_httpx.http_handler import HTTPHandler
    from litellm.llms.github_copilot.per_user_auth import _SESSION_CACHE
    from litellm.proxy._types import UserAPIKeyAuth
    from litellm.proxy.agent_endpoints.auth.agent_access_groups import AgentAccessGroupCeiling
    from litellm.proxy.credential_endpoints import user_provider_credentials
    from litellm.proxy.utils import get_available_models_for_user
    from litellm.types.utils import CredentialItem

    litellm_utils._model_cache.flush_cache()
    _SESSION_CACHE.flush_cache()

    def handler(request: httpx.Request) -> httpx.Response:
        if str(request.url) == "https://api.github.com/copilot_internal/user":
            return httpx.Response(200, json={"endpoints": {"api": "https://api.githubcopilot.com"}}, request=request)
        if str(request.url) == "https://api.githubcopilot.com/models":
            return httpx.Response(
                200,
                json={"data": [{"id": "claude-opus-4", "model_picker_enabled": True}]},
                request=request,
            )
        pytest.fail(f"unexpected request to {request.url}")

    sync_client: Final = HTTPHandler(client=httpx.Client(transport=httpx.MockTransport(handler)))
    credential: Final = CredentialItem(
        credential_name="copilot-per-user",
        credential_values={"github_copilot_auth_type": "per_user_oauth"},
        credential_info={},
    )
    cred_loader: Final = AsyncMock(
        return_value={"copilot-per-user": {"access_token": "token-agent", "github_host": "github.com"}}
    )
    monkeypatch.setattr(litellm, "check_provider_endpoint", False)
    monkeypatch.setattr(litellm, "credential_list", [credential])
    monkeypatch.setattr(litellm, "module_level_client", sync_client)
    monkeypatch.setattr(user_provider_credentials, "aget_user_provider_credentials", cred_loader)

    # Without check_provider_endpoint enabled, no DB/Redis lookup runs
    disabled_router: Final = Router(
        model_list=[
            {
                "model_name": "github_copilot/*",
                "litellm_params": {"model": "github_copilot/*", "litellm_credential_name": "copilot-per-user"},
            }
        ]
    )
    await get_available_models_for_user(
        user_api_key_dict=UserAPIKeyAuth(api_key="k1", user_id="user-a"),
        llm_router=disabled_router,
        general_settings={},
        user_model=None,
        prisma_client=object(),
        user_api_key_cache=object(),
    )
    assert cred_loader.call_count == 0

    # With check_provider_endpoint enabled and an agent ceiling covering github_copilot/*,
    # both complete_models and _agent_access_group_visible_models share one credential load.
    enabled_router: Final = Router(
        model_list=[
            {
                "model_name": "github_copilot/*",
                "litellm_params": {
                    "model": "github_copilot/*",
                    "litellm_credential_name": "copilot-per-user",
                    "check_provider_endpoint": True,
                },
            }
        ]
    )

    async def fake_ceiling(_agent_id: str) -> AgentAccessGroupCeiling:
        return AgentAccessGroupCeiling(
            access_group_ids=frozenset(),
            models=frozenset({"github_copilot/*"}),
            mcp_server_ids=frozenset(),
            agent_ids=frozenset(),
        )

    models: Final = await get_available_models_for_user(
        user_api_key_dict=UserAPIKeyAuth(api_key="k2", user_id="user-a", agent_id="agent-1"),
        llm_router=enabled_router,
        general_settings={},
        user_model=None,
        prisma_client=object(),
        user_api_key_cache=object(),
        resolve_agent_ceiling=fake_ceiling,
    )
    assert models == ["github_copilot/claude-opus-4"]
    assert cred_loader.call_count == 1
