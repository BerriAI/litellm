from collections.abc import Mapping
from typing import Final

import pytest

import litellm
from litellm.exceptions import BadRequestError
from litellm.models.credentials import CredentialItem
from litellm.router_python_host import Endpoint
from litellm.utils import with_named_credential
from tests.unit.test_router.core.fallbacks_helpers import complete, metadata_of
from tests.unit.test_router.core.scripted_host import ScriptedHost, rust_core

_CONFIGURED: Final = "configured-value"


def _deployment(**litellm_params: object) -> Mapping[str, object]:  # kwargs-ok: litellm_params
    return {
        "model_name": "a",
        "litellm_params": {"model": "openai/a", **litellm_params},
        "model_info": {"id": "a"},
    }


@pytest.mark.parametrize("blank", [None, ""])
@pytest.mark.parametrize("key", ["api_key", "api_base", "base_url", "organization"])
@pytest.mark.asyncio
async def test_a_blank_request_credential_keeps_the_deployments_own(key: str, blank: str | None) -> None:
    host: Final = ScriptedHost()
    core: Final = rust_core(host, model_list=[_deployment(**{key: _CONFIGURED})], num_retries=0)

    await complete(core, **{key: blank})

    (call,) = host.calls_to("acompletion")
    assert call.kwargs[key] == _CONFIGURED
    assert metadata_of(call.kwargs)["model_info"]["id"] == "a"


_BEDROCK_MODEL: Final = "bedrock/us.anthropic.claude-haiku-5-5"
_AWS_FIELDS: Final = (
    "aws_access_key_id",
    "aws_secret_access_key",
    "aws_session_token",
    "aws_region_name",
    "aws_role_name",
    "aws_profile_name",
    "aws_web_identity_token",
    "aws_bedrock_runtime_endpoint",
    "s3_access_key_id",
    "s3_secret_access_key",
    "s3_endpoint_url",
)


@pytest.mark.parametrize("blank", [None, ""])
@pytest.mark.parametrize("key", _AWS_FIELDS)
@pytest.mark.asyncio
async def test_a_blank_request_aws_field_keeps_the_deployments_own(key: str, blank: str | None) -> None:
    host: Final = ScriptedHost()
    core: Final = rust_core(
        host, model_list=[_deployment(model=_BEDROCK_MODEL, **{key: _CONFIGURED})], num_retries=0
    )

    await complete(core, **{key: blank})

    (call,) = host.calls_to("acompletion")
    assert call.kwargs[key] == _CONFIGURED
    assert metadata_of(call.kwargs)["model_info"]["id"] == "a"


@pytest.mark.asyncio
async def test_a_real_request_aws_key_still_replaces_the_deployments_own() -> None:
    host: Final = ScriptedHost()
    core: Final = rust_core(
        host, model_list=[_deployment(model=_BEDROCK_MODEL, aws_access_key_id=_CONFIGURED)], num_retries=0
    )

    await complete(core, aws_access_key_id="caller-key")

    (call,) = host.calls_to("acompletion")
    assert call.kwargs["aws_access_key_id"] == "caller-key"


_PINNED_AWS_IDENTITY: Final = {
    "aws_access_key_id": "pinned-key",
    "aws_secret_access_key": "pinned-secret",
    "aws_session_token": "pinned-token",
    "aws_role_name": "pinned-role",
    "aws_profile_name": "pinned-profile",
    "aws_web_identity_token": "pinned-web-identity",
}


@pytest.mark.parametrize("blank", [None, ""])
@pytest.mark.parametrize("key", ["aws_session_token", "aws_role_name", "aws_profile_name", "aws_web_identity_token"])
@pytest.mark.asyncio
async def test_a_blank_aws_identity_field_beside_a_callers_own_key_pair_stays_as_sent(
    key: str, blank: str | None
) -> None:
    host: Final = ScriptedHost()
    core: Final = rust_core(host, model_list=[_deployment(model=_BEDROCK_MODEL, **_PINNED_AWS_IDENTITY)], num_retries=0)

    await complete(core, aws_access_key_id="caller-key", aws_secret_access_key="caller-secret", **{key: blank})

    (call,) = host.calls_to("acompletion")
    assert (call.kwargs["aws_access_key_id"], call.kwargs["aws_secret_access_key"]) == ("caller-key", "caller-secret")
    assert call.kwargs[key] == blank


@pytest.mark.parametrize("blank", [None, ""])
@pytest.mark.parametrize(
    ("sent", "blanked"),
    [("aws_access_key_id", "aws_secret_access_key"), ("aws_secret_access_key", "aws_access_key_id")],
)
@pytest.mark.asyncio
async def test_half_of_a_caller_key_pair_never_blanks_the_deployments_other_half(
    sent: str, blanked: str, blank: str | None
) -> None:
    host: Final = ScriptedHost()
    core: Final = rust_core(host, model_list=[_deployment(model=_BEDROCK_MODEL, **_PINNED_AWS_IDENTITY)], num_retries=0)

    await complete(core, **{sent: "caller-value", blanked: blank, "aws_session_token": blank})

    (call,) = host.calls_to("acompletion")
    assert call.kwargs[blanked] == _PINNED_AWS_IDENTITY[blanked]
    assert call.kwargs["aws_session_token"] == "pinned-token"


@pytest.mark.asyncio
async def test_a_blank_region_beside_a_callers_own_key_pair_keeps_the_deployments_region() -> None:
    host: Final = ScriptedHost()
    core: Final = rust_core(
        host, model_list=[_deployment(model=_BEDROCK_MODEL, aws_region_name="us-east-1")], num_retries=0
    )

    await complete(core, aws_access_key_id="caller-key", aws_secret_access_key="caller-secret", aws_region_name=None)

    (call,) = host.calls_to("acompletion")
    assert call.kwargs["aws_region_name"] == "us-east-1"


@pytest.mark.asyncio
async def test_a_null_request_aws_key_keeps_the_deployments_own_when_listing_batches() -> None:
    host: Final = _BatchListHost()
    core: Final = rust_core(
        host, model_list=[_deployment(model=_BEDROCK_MODEL, aws_access_key_id=_CONFIGURED)], num_retries=0
    )

    await core.alist_batches(model="a", aws_access_key_id=None)  # pyright: ignore[reportAttributeAccessIssue]  # endpoint method

    (listed,) = host.listed
    assert listed["aws_access_key_id"] == _CONFIGURED


@pytest.mark.parametrize("blank", [None, ""])
@pytest.mark.parametrize(("configured", "sent"), [("api_base", "base_url"), ("base_url", "api_base")])
@pytest.mark.asyncio
async def test_a_blank_request_endpoint_keeps_the_deployments_endpoint_under_its_other_name(
    configured: str, sent: str, blank: str | None
) -> None:
    host: Final = ScriptedHost()
    core: Final = rust_core(host, model_list=[_deployment(**{configured: _CONFIGURED})], num_retries=0)

    await complete(core, **{sent: blank})

    (call,) = host.calls_to("acompletion")
    assert call.kwargs[configured] == _CONFIGURED
    assert call.kwargs.get(sent) in (None, _CONFIGURED)
    assert metadata_of(call.kwargs)["model_info"]["id"] == "a"


@pytest.mark.asyncio
async def test_a_null_request_api_key_keeps_the_deployments_own_on_embeddings() -> None:
    host: Final = ScriptedHost()
    core: Final = rust_core(host, model_list=[_deployment(api_key=_CONFIGURED)], num_retries=0)

    await core.aembedding(model="a", input=["hi"], api_key=None)  # pyright: ignore[reportAttributeAccessIssue]  # endpoint method

    (call,) = host.calls_to("aembedding")
    assert call.kwargs["api_key"] == _CONFIGURED


@pytest.mark.parametrize("blank", [None, ""])
@pytest.mark.asyncio
async def test_a_blank_request_api_key_keeps_the_named_credentials_key(
    monkeypatch: pytest.MonkeyPatch, blank: str | None
) -> None:
    stored: Final = CredentialItem(
        credential_name="stored", credential_values={"api_key": _CONFIGURED}, credential_info={}
    )
    monkeypatch.setattr(litellm, "credential_list", [stored])
    host: Final = ScriptedHost()
    core: Final = rust_core(host, model_list=[_deployment(litellm_credential_name="stored")], num_retries=0)

    await complete(core, api_key=blank)

    (call,) = host.calls_to("acompletion")
    assert with_named_credential(call.kwargs)["api_key"] == _CONFIGURED


@pytest.mark.parametrize("blank", [None, ""])
@pytest.mark.asyncio
async def test_a_blank_request_credential_name_keeps_the_deployments_credential(
    monkeypatch: pytest.MonkeyPatch, blank: str | None
) -> None:
    stored: Final = CredentialItem(
        credential_name="stored", credential_values={"api_key": _CONFIGURED}, credential_info={}
    )
    monkeypatch.setattr(litellm, "credential_list", [stored])
    host: Final = ScriptedHost()
    core: Final = rust_core(host, model_list=[_deployment(litellm_credential_name="stored")], num_retries=0)

    await complete(core, litellm_credential_name=blank)

    (call,) = host.calls_to("acompletion")
    assert with_named_credential(call.kwargs)["api_key"] == _CONFIGURED


@pytest.mark.asyncio
async def test_a_null_request_api_key_keeps_the_router_default() -> None:
    host: Final = ScriptedHost()
    core: Final = rust_core(
        host, model_list=[_deployment()], default_litellm_params={"api_key": _CONFIGURED}, num_retries=0
    )

    await complete(core, api_key=None)

    (call,) = host.calls_to("acompletion")
    assert call.kwargs["api_key"] == _CONFIGURED


@pytest.mark.parametrize(
    ("configured", "sent"),
    [
        pytest.param({"api_key": _CONFIGURED}, "caller-key", id="a real caller key replaces the deployment's"),
        pytest.param({}, "", id="a blank key reaches a deployment that sets none"),
    ],
)
@pytest.mark.asyncio
async def test_the_request_api_key_goes_through_when_it_overrides_nothing_blank(
    configured: dict[str, object], sent: str
) -> None:
    host: Final = ScriptedHost()
    core: Final = rust_core(host, model_list=[_deployment(**configured)], num_retries=0)

    await complete(core, api_key=sent)

    (call,) = host.calls_to("acompletion")
    assert call.kwargs["api_key"] == sent


@pytest.mark.parametrize("blank", [None, ""])
@pytest.mark.parametrize("key", ["api_key", "api_base", "base_url"])
@pytest.mark.asyncio
async def test_a_blank_request_credential_on_a_deployment_without_one_runs_as_that_deployment(
    key: str, blank: str | None
) -> None:
    host: Final = ScriptedHost()
    core: Final = rust_core(host, model_list=[_deployment()], num_retries=0)

    await complete(core, **{key: blank})

    (call,) = host.calls_to("acompletion")
    assert metadata_of(call.kwargs)["model_info"]["id"] == "a"


@pytest.mark.parametrize("whitespace", [" ", "   ", "\t"])
@pytest.mark.asyncio
async def test_a_whitespace_api_key_is_refused_where_it_would_replace_a_configured_key(whitespace: str) -> None:
    host: Final = ScriptedHost()
    core: Final = rust_core(host, model_list=[_deployment(api_key=_CONFIGURED)], num_retries=0)

    with pytest.raises(BadRequestError, match="api_key is only whitespace"):
        await complete(core, api_key=whitespace)

    assert host.calls_to("acompletion") == []


@pytest.mark.asyncio
async def test_a_whitespace_api_key_reaches_a_deployment_that_sets_no_key() -> None:
    host: Final = ScriptedHost()
    core: Final = rust_core(host, model_list=[_deployment()], num_retries=0)

    await complete(core, api_key="   ")

    (call,) = host.calls_to("acompletion")
    assert call.kwargs["api_key"] == "   "


class _BatchListHost(ScriptedHost):
    def __init__(self) -> None:
        super().__init__()
        self.listed: Final[list[Mapping[str, object]]] = []  # mutable-ok: records each list call

    def invoke(self, op: str) -> Endpoint:
        if op != "alist_batches":
            return super().invoke(op)

        async def list_batches(**kwargs: object) -> None:  # kwargs-ok: the endpoint's request
            self.listed.append(kwargs)

        return list_batches


@pytest.mark.asyncio
async def test_a_null_request_api_key_keeps_the_deployments_own_when_listing_batches() -> None:
    host: Final = _BatchListHost()
    core: Final = rust_core(host, model_list=[_deployment(api_key=_CONFIGURED)], num_retries=0)

    await core.alist_batches(model="a", api_key=None)  # pyright: ignore[reportAttributeAccessIssue]  # endpoint method

    (listed,) = host.listed
    assert listed["api_key"] == _CONFIGURED


_STRICT: Final = {"extra_body": {"block_words": ["mango"]}}
_LOOSE: Final = {"extra_body": {"block_words": []}}


@pytest.mark.parametrize(
    ("deployment_guardrails", "default_guardrails", "request_guardrails", "sent"),
    [
        pytest.param(["M"], None, [], ["M"], id="an-empty-request-list-keeps-the-deployments"),
        pytest.param(["M"], None, [{"M": _LOOSE}], ["M"], id="request-settings-never-replace-the-deployments-entry"),
        pytest.param(["M"], None, {}, ["M"], id="a-request-value-that-is-not-a-list-keeps-the-deployments"),
        pytest.param(["M"], None, ["X"], ["X", "M"], id="a-request-guardrail-is-added-beside-the-deployments"),
        pytest.param(None, [{"D": _STRICT}], [{"D": _LOOSE}], [{"D": _STRICT}], id="the-router-defaults-settings-win"),
        pytest.param(["M"], [{"D": _STRICT}], [], [{"D": _STRICT}, "M"], id="both-admin-lists-survive-an-empty-one"),
        pytest.param(None, None, [{"X": _LOOSE}], [{"X": _LOOSE}], id="no-admin-list-leaves-the-request-as-sent"),
    ],
)
@pytest.mark.asyncio
async def test_a_requests_guardrails_join_the_admin_lists_with_the_admin_settings_kept(
    deployment_guardrails: list[object] | None,
    default_guardrails: list[object] | None,
    request_guardrails: object,
    sent: list[object],
) -> None:
    host: Final = ScriptedHost()
    deployment_params: Final = {} if deployment_guardrails is None else {"guardrails": deployment_guardrails}
    defaults: Final = {} if default_guardrails is None else {"default_litellm_params": {"guardrails": default_guardrails}}
    core: Final = rust_core(host, model_list=[_deployment(**deployment_params)], num_retries=0, **defaults)

    await complete(core, guardrails=request_guardrails)

    (call,) = host.calls_to("acompletion")
    assert call.kwargs["guardrails"] == sent


@pytest.mark.asyncio
async def test_a_request_without_guardrails_sends_the_deployments_and_the_router_defaults() -> None:
    host: Final = ScriptedHost()
    core: Final = rust_core(
        host,
        model_list=[_deployment(guardrails=["M"])],
        num_retries=0,
        default_litellm_params={"guardrails": [{"D": _STRICT}]},
    )

    await complete(core)

    (call,) = host.calls_to("acompletion")
    assert call.kwargs["guardrails"] == [{"D": _STRICT}, "M"]
