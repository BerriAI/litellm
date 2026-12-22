"""`model_group_settings.llm_api_header_mappings`: a header for the LLM API derived from a client request header."""

from collections.abc import Mapping
from typing import Final

import pytest
from pydantic import ValidationError

import litellm
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.litellm_pre_call_utils import (
    LiteLLMProxyRequestSetup,
    _caller_credential_fields,
    forwarded_client_headers_stamp,
)
from litellm.router_rust.invoke.shaping import attempt_inherited_request
from litellm.types.router import LlmApiHeaderMapping, ModelGroupSettings

_USER: Final = UserAPIKeyAuth(api_key="test-key", user_id="test-user")

# The user agents of the tools a gateway sees: Claude Code, Codex (`exec`), opencode and pi.
_TOOL_USER_AGENTS: Final = {
    "claude": "claude-cli/2.1.345 (external, sdk-cli)",
    "codex": "codex_exec/0.179.0 (Mac OS 26.7.3; arm64) xterm-256color (codex_exec; 0.179.0)",
    "opencode": "opencode/latest/2.5.1/cli",
    "pi": "pi/1.10.0 (darwin; node/v26.15.0; arm64)",
}


def _settings(**overrides: object) -> ModelGroupSettings:
    mapping: Final = LlmApiHeaderMapping.model_validate(
        {
            "header": "X-Client-Tool",
            "source_header": "User-Agent",
            "mappings": [
                {"match": "claude-cli/*", "value": "claude"},
                {"match": "codex_exec/*", "value": "codex"},
                {"match": "codex_cli_rs/*", "value": "codex"},
                {"match": "opencode/*", "value": "opencode"},
                {"match": "pi/*", "value": "pi"},
            ],
            **overrides,
        }
    )
    return ModelGroupSettings(forward_client_headers_to_llm_api=["gateway/*"], llm_api_header_mappings=(mapping,))


@pytest.fixture
def use_settings(monkeypatch: pytest.MonkeyPatch):
    def _use(settings: ModelGroupSettings | None) -> None:
        monkeypatch.setattr(litellm, "model_group_settings", settings)

    return _use


def _forwarded(model: str, headers: Mapping[str, str]) -> Mapping[str, object]:
    data: Final[dict[str, object]] = {"model": model, "messages": []}
    result: Final = LiteLLMProxyRequestSetup.add_headers_to_llm_call_by_model_group(
        data=data, headers=headers, user_api_key_dict=_USER
    )
    forwarded: Final = result.get("headers")
    assert forwarded is None or isinstance(forwarded, dict)
    return forwarded or {}


@pytest.mark.parametrize(("tool", "user_agent"), _TOOL_USER_AGENTS.items())
def test_a_tool_is_named_from_the_user_agent_it_already_sends(use_settings, tool, user_agent):
    use_settings(_settings())

    assert _forwarded("gateway/auto", {"User-Agent": user_agent})["X-Client-Tool"] == tool


@pytest.mark.parametrize("user_agent", ["curl/8.7.1", "", "Mozilla/5.0", "Claude-CLI/2.1.345"])
def test_a_user_agent_no_entry_matches_sets_nothing(use_settings, user_agent):
    use_settings(_settings())

    assert "X-Client-Tool" not in _forwarded("gateway/auto", {"User-Agent": user_agent})


def test_the_first_matching_entry_wins(use_settings):
    use_settings(
        _settings(mappings=[{"match": "claude*", "value": "first"}, {"match": "claude-cli/*", "value": "second"}])
    )

    assert _forwarded("gateway/auto", {"User-Agent": _TOOL_USER_AGENTS["claude"]})["X-Client-Tool"] == "first"


def test_two_mappings_for_one_header_are_rejected():
    mapping: Final = {"header": "X-Tool", "source_header": "User-Agent", "mappings": [{"match": "a*", "value": "a"}]}

    with pytest.raises(ValidationError, match="more than one mapping for x-tool"):
        ModelGroupSettings.model_validate({"llm_api_header_mappings": [mapping, {**mapping, "header": "x-TOOL"}]})


def test_no_source_header_sets_nothing(use_settings):
    use_settings(_settings())

    assert "X-Client-Tool" not in _forwarded("gateway/auto", {"X-Other": "1"})


def test_the_source_header_is_found_whatever_its_case(use_settings):
    use_settings(_settings(source_header="user-agent"))

    assert _forwarded("gateway/auto", {"USER-AGENT": _TOOL_USER_AGENTS["pi"]})["X-Client-Tool"] == "pi"


def test_a_header_the_client_sent_is_kept(use_settings):
    use_settings(_settings())

    forwarded: Final = _forwarded(
        "gateway/auto", {"User-Agent": _TOOL_USER_AGENTS["claude"], "x-client-tool": "cursor"}
    )

    assert forwarded == {"x-client-tool": "cursor"}


def test_an_empty_header_the_client_sent_is_kept_too(use_settings):
    use_settings(_settings())

    forwarded: Final = _forwarded("gateway/auto", {"User-Agent": _TOOL_USER_AGENTS["claude"], "x-client-tool": ""})

    assert forwarded == {"x-client-tool": ""}


def test_a_header_the_proxy_would_not_forward_is_not_kept_so_the_mapping_sets_it(use_settings):
    use_settings(_settings(header="Client-Name"))

    forwarded: Final = _forwarded("gateway/auto", {"User-Agent": _TOOL_USER_AGENTS["claude"], "Client-Name": "cursor"})

    assert forwarded == {"Client-Name": "claude"}, "only x-* headers are forwarded, so the client's was not going on"


def test_override_replaces_a_header_the_client_sent_whatever_its_case(use_settings):
    use_settings(_settings(override=True))

    forwarded: Final = _forwarded(
        "gateway/auto", {"User-Agent": _TOOL_USER_AGENTS["claude"], "x-client-tool": "cursor"}
    )

    assert forwarded == {"X-Client-Tool": "claude"}


@pytest.mark.parametrize("headers", [{"User-Agent": "curl/8.7.1"}, {}], ids=["no-entry-matches", "no-source-header"])
def test_override_never_forwards_the_clients_own_value(use_settings, headers):
    use_settings(_settings(override=True))

    forwarded: Final = _forwarded("gateway/auto", {**headers, "x-client-tool": "anything", "X-App": "cli"})

    assert forwarded == {"X-App": "cli"}


def test_a_group_the_forwarding_scope_covers_gets_the_mapping_whatever_the_header(use_settings):
    use_settings(_settings())

    assert _forwarded("gateway/auto", {"User-Agent": _TOOL_USER_AGENTS["claude"]}) == {"X-Client-Tool": "claude"}


def test_a_group_that_does_not_forward_client_headers_gets_no_mapping(use_settings):
    use_settings(_settings())

    assert _forwarded("anthropic/claude", {"User-Agent": _TOOL_USER_AGENTS["claude"]}) == {}


def test_without_a_mapping_the_forwarded_headers_are_as_before(use_settings):
    use_settings(ModelGroupSettings(forward_client_headers_to_llm_api=["gateway/*"]))

    assert _forwarded("gateway/auto", {"User-Agent": _TOOL_USER_AGENTS["claude"], "X-App": "cli"}) == {"X-App": "cli"}


@pytest.mark.parametrize("user_agent", ["claude-cli/1\r\nX-Injected: 1", "claude-cli/" + "A" * 5000])
def test_only_the_value_the_admin_wrote_reaches_the_backend(use_settings, user_agent):
    use_settings(_settings())

    forwarded: Final = _forwarded("gateway/auto", {"User-Agent": user_agent})

    assert forwarded == {"X-Client-Tool": "claude"}


def test_an_entry_only_sees_the_start_of_the_source_header(use_settings):
    use_settings(_settings(mappings=[{"match": "*claude-cli*", "value": "claude"}]))

    assert "X-Client-Tool" not in _forwarded("gateway/auto", {"User-Agent": "x" * 2000 + "claude-cli/2"})


def test_a_pathological_wildcard_just_does_not_match(use_settings):
    use_settings(_settings(mappings=[{"match": "*a" * 30 + "b", "value": "never"}]))

    assert "X-Client-Tool" not in _forwarded("gateway/auto", {"User-Agent": "a" * 5000})


def test_the_forwarded_stamp_covers_the_derived_header(use_settings):
    use_settings(_settings())
    forwarded: Final = _forwarded("gateway/auto", {"User-Agent": _TOOL_USER_AGENTS["claude"]})

    stamp: Final = forwarded_client_headers_stamp(forwarded, forwarded_globally=False, forwarded_for_model_group=True)

    assert stamp is not None
    assert set(stamp["digests"]) == {"x-client-tool"}


def test_a_fallback_to_a_group_that_does_not_forward_drops_the_derived_header(use_settings):
    use_settings(_settings())
    forwarded: Final = _forwarded("gateway/auto", {"User-Agent": _TOOL_USER_AGENTS["claude"]})
    request: Final = {
        "model": "gateway/auto",
        "headers": forwarded,
        "proxy_server_request": {
            "forwarded_client_headers": forwarded_client_headers_stamp(
                forwarded, forwarded_globally=False, forwarded_for_model_group=True
            )
        },
    }

    def inherited(*, admits: bool) -> Mapping[str, object]:
        return attempt_inherited_request(
            request,
            target_params={},
            owner_provider=lambda: None,
            deployment_params={},
            router_defaults={},
            rechecks_header_scope=True,
            header_forwarding_admits=lambda: admits,
        )

    assert inherited(admits=True)["headers"] == {"X-Client-Tool": "claude"}
    assert "headers" not in inherited(admits=False)


def test_override_applies_only_where_the_mapping_applies(use_settings):
    use_settings(
        ModelGroupSettings(
            forward_client_headers_to_llm_api=["gateway/*", "openai/*"],
            llm_api_header_mappings=(
                LlmApiHeaderMapping.model_validate(
                    {
                        "header": "X-Client-Tool",
                        "source_header": "User-Agent",
                        "override": True,
                        "mappings": [{"match": "claude-cli/*", "value": "claude"}],
                    }
                ),
            ),
        )
    )
    client: Final = {"User-Agent": "curl/8.7.1", "X-Client-Tool": "anything", "X-App": "cli"}

    assert _forwarded("gateway/auto", client) == {"X-App": "cli"}
    assert LiteLLMProxyRequestSetup.add_headers_to_llm_call(client, _USER) == {
        "X-Client-Tool": "anything",
        "X-App": "cli",
    }, "the global forwarding path knows no model group, so it keeps what the client sent"


def test_a_derived_header_is_not_a_caller_header_that_changes_the_providers_auth(use_settings):
    use_settings(_settings())

    assert _caller_credential_fields({"headers": {"X-Client-Tool": "claude"}}) == ()
    assert _caller_credential_fields({"headers": {"X-Client-Tool": "claude", "X-App": "cli"}}) == ("headers",)


def test_only_a_value_the_admin_wrote_is_exempt_and_only_in_headers(use_settings):
    use_settings(_settings())

    assert _caller_credential_fields({"headers": {"X-Client-Tool": "anything"}}) == ("headers",)
    assert _caller_credential_fields({"extra_headers": {"X-Client-Tool": "claude"}}) == ("extra_headers",)
    assert _caller_credential_fields(
        {"provider_specific_header": [{"extra_headers": {"X-Client-Tool": "claude"}}]}
    ) == ("provider_specific_header",)


def test_without_a_mapping_that_header_is_a_caller_header(use_settings):
    use_settings(ModelGroupSettings(forward_client_headers_to_llm_api=["gateway/*"]))

    assert _caller_credential_fields({"headers": {"X-Client-Tool": "claude"}}) == ("headers",)


def test_the_config_file_shape_loads():
    settings: Final = ModelGroupSettings.model_validate(
        {
            "forward_client_headers_to_llm_api": ["gateway/*"],
            "llm_api_header_mappings": [
                {
                    "header": "X-Client-Tool",
                    "source_header": "User-Agent",
                    "override": False,
                    "mappings": [{"match": "claude-cli/*", "value": "claude"}],
                }
            ],
        }
    )

    assert settings.llm_api_header_mappings is not None
    assert settings.llm_api_header_mappings[0].mappings[0].value == "claude"


_VALID: Final = {
    "header": "X-Client-Tool",
    "source_header": "User-Agent",
    "mappings": [{"match": "a*", "value": "a"}],
}


@pytest.mark.parametrize(
    "changes",
    [
        pytest.param({"mappings": []}, id="no-mappings"),
        pytest.param({"mappings": [{"match": "", "value": "a"}]}, id="empty-match"),
        pytest.param({"mappings": [{"match": "a*", "value": ""}]}, id="empty-value"),
        pytest.param({"mappings": [{"match": "a*", "value": " a"}]}, id="value-with-an-edge-space"),
        pytest.param({"mappings": [{"match": "a*", "value": "a\r\nX-Injected: 1"}]}, id="value-with-a-line-break"),
        pytest.param({"mappings": [{"match": "a*", "value": "é"}]}, id="value-not-ascii"),
        pytest.param({"mappings": [{"match": "a*", "value": "a", "extra": 1}]}, id="unknown-entry-key"),
        pytest.param({"mappings": [{"pattern": "^a", "value": "a"}]}, id="regular-expression-key"),
        pytest.param({"header": "Authorization"}, id="header-is-authorization"),
        pytest.param({"header": "content-length"}, id="header-is-content-length"),
        pytest.param({"header": "X-Api-Key"}, id="header-is-a-provider-credential"),
        pytest.param({"header": "api-key"}, id="header-is-azure-credential"),
        pytest.param({"header": "x-goog-api-key"}, id="header-is-google-credential"),
        pytest.param({"header": "Ocp-Apim-Subscription-Key"}, id="header-is-apim-credential"),
        pytest.param({"header": "Upgrade"}, id="header-is-hop-by-hop"),
        pytest.param({"header": "x-litellm-user_api_key_user_id"}, id="header-is-a-proxy-identity-header"),
        pytest.param({"header": "X-Amz-Security-Token"}, id="header-is-an-aws-credential"),
        pytest.param({"header": "x-mcp-auth"}, id="header-is-an-mcp-credential"),
        pytest.param({"header": "x-pass-authorization"}, id="header-is-a-pass-through-credential"),
        pytest.param({"header": "typesafe-danger-zone-anything"}, id="header-is-a-typesafe-passthrough"),
        pytest.param({"header": "Anthropic-Beta"}, id="header-is-forwarded-by-the-provider-path"),
        pytest.param({"header": "anthropic-version"}, id="header-is-an-anthropic-version"),
        pytest.param({"header": "OpenAI-Organization"}, id="header-is-an-openai-organization"),
        pytest.param({"header": "Content-Encoding"}, id="header-is-an-encoding"),
        pytest.param({"header": "Not A Header"}, id="header-has-spaces"),
        pytest.param({"header": ""}, id="header-is-empty"),
        pytest.param({"source_header": "User Agent"}, id="source-header-has-spaces"),
        pytest.param({"models": ["gateway/*"]}, id="models-is-not-a-key"),
        pytest.param({"override": "maybe"}, id="override-is-not-a-flag"),
    ],
)
def test_a_mapping_the_proxy_cannot_apply_is_rejected_when_the_config_loads(changes):
    with pytest.raises(ValidationError):
        ModelGroupSettings.model_validate({"llm_api_header_mappings": [{**_VALID, **changes}]})
