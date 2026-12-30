import io
from collections.abc import Awaitable, Callable, Mapping
from types import MappingProxyType, SimpleNamespace
from typing import Final

import pytest

import litellm
from litellm.models.credentials import CredentialItem
from litellm.router_core import RouterCore
from litellm.types.utils import LiteLLMBatch
from tests.unit.test_router.core.endpoints_helpers import EndpointHost
from tests.unit.test_router.core.fallbacks_helpers import complete
from tests.unit.test_router.core.scripted_host import rate_limit, rust_core

_DEPLOYMENT_ENDPOINT: Final = "https://admin.example/v1"
_PINNED_ENDPOINT: Final = "https://pinned.example/v1"
_CALLER_ENDPOINT: Final = "https://caller.example/v1"
_CREDENTIALS: Final = MappingProxyType(
    {
        "api_key": "-".join(("deployment", "key")),
        "azure_ad_token": "-".join(("deployment", "ad", "token")),
        "client_secret": "-".join(("deployment", "client", "secret")),
        "organization": "deployment-org",
        "extra_headers": {"x-gateway-key": "-".join(("deployment", "header"))},
    }
)
_CALLER_KEY: Final = "caller-key"
_STRIPPED: Final = MappingProxyType({**dict.fromkeys(_CREDENTIALS), "api_key": _CALLER_KEY})
_OPT_IN: Final = ("api_base", {"api_base": r"^https://pinned\.example/v1$"})
_REQUEST_SHAPE: Final = MappingProxyType(
    {"api_version": "2025-04-01-preview", "vertex_project": "admin-project", "aws_region_name": "us-east-1"}
)


def _model_list(
    **litellm_params: object,
) -> list[dict[str, object]]:  # kwargs-ok: litellm_params  # mutable-ok: a model_list
    return [
        {
            "model_name": "g",
            "litellm_params": {
                "model": "openai/d1",
                "configurable_clientside_auth_params": list(_OPT_IN),
                **_CREDENTIALS,
                **litellm_params,
            },
            "model_info": {"id": "d1"},
        }
    ]


def _batch() -> LiteLLMBatch:
    return LiteLLMBatch(
        id="b1",
        completion_window="24h",
        created_at=1,
        endpoint="/v1/chat/completions",
        input_file_id="f",
        object="batch",
        status="completed",
    )


def _sent(call_kwargs: Mapping[str, object]) -> Mapping[str, object]:
    return {key: call_kwargs.get(key) for key in _CREDENTIALS}


async def _chat(core: RouterCore, request: Mapping[str, object]) -> object:
    return await complete(core, model="g", **request)


async def _embed(core: RouterCore, request: Mapping[str, object]) -> object:
    return await core.aembedding(model="g", input="hi", **request)  # pyright: ignore[reportAttributeAccessIssue]  # endpoint method


async def _create_file(core: RouterCore, request: Mapping[str, object]) -> object:
    return await core.acreate_file(  # pyright: ignore[reportAttributeAccessIssue]  # endpoint method
        model="g", file=io.BytesIO(b"x"), purpose="assistants", litellm_metadata={"model_group": "g"}, **request
    )


async def _retrieve_batch(core: RouterCore, request: Mapping[str, object]) -> object:
    return await core.aretrieve_batch(  # pyright: ignore[reportAttributeAccessIssue]  # endpoint method
        model="g", batch_id="b1", litellm_metadata={"model_group": "g"}, **request
    )


async def _cancel_batch(core: RouterCore, request: Mapping[str, object]) -> object:
    return await core.acancel_batch(model="g", batch_id="b1", **request)  # pyright: ignore[reportAttributeAccessIssue]  # endpoint method


async def _list_batches(core: RouterCore, request: Mapping[str, object]) -> object:
    return await core.alist_batches(model="g", limit=1, **request)  # pyright: ignore[reportAttributeAccessIssue]  # endpoint method


_ENDPOINTS: Final[tuple[tuple[str, Callable[[RouterCore, Mapping[str, object]], Awaitable[object]], object], ...]] = (
    ("acompletion", _chat, None),
    ("aembedding", _embed, None),
    ("acreate_file", _create_file, None),
    ("aretrieve_batch", _retrieve_batch, _batch()),
    ("acancel_batch", _cancel_batch, _batch()),
    ("alist_batches", _list_batches, SimpleNamespace(first_id=None, last_id=None, data=[], has_more=False)),
)


async def _outcome(pending: Awaitable[object]) -> object:
    try:
        return await pending
    except litellm.BadRequestError as error:
        return error


async def _call_kwargs(
    op: str,
    send: Callable[[RouterCore, Mapping[str, object]], Awaitable[object]],
    answer: object,
    request: Mapping[str, object],
    model_list: list[dict[str, object]],  # mutable-ok: a model_list
) -> Mapping[str, object]:
    host: Final = EndpointHost()
    if answer is not None:
        host.answer("openai/d1", answer)
    await send(rust_core(host, model_list=model_list, num_retries=0), request)
    (call,) = host.calls_to(op)
    return call.kwargs


@pytest.mark.parametrize(("op", "send", "answer"), _ENDPOINTS, ids=[op for op, _, _ in _ENDPOINTS])
@pytest.mark.parametrize("endpoint_key", ["api_base", "base_url"])
@pytest.mark.asyncio
async def test_an_endpoint_the_request_chose_gets_none_of_the_deployments_credentials(
    op: str,
    send: Callable[[RouterCore, Mapping[str, object]], Awaitable[object]],
    answer: object,
    endpoint_key: str,
) -> None:
    sent: Final = await _call_kwargs(
        op,
        send,
        answer,
        {endpoint_key: _CALLER_ENDPOINT, "api_key": _CALLER_KEY},
        _model_list(api_base=_DEPLOYMENT_ENDPOINT, **_REQUEST_SHAPE),
    )

    assert _sent(sent) == _STRIPPED
    assert sent[endpoint_key] == _CALLER_ENDPOINT
    assert {key: sent.get(key) for key in _REQUEST_SHAPE} == _REQUEST_SHAPE


@pytest.mark.parametrize(("op", "send", "answer"), _ENDPOINTS, ids=[op for op, _, _ in _ENDPOINTS])
@pytest.mark.parametrize("endpoint_key", ["api_base", "base_url"])
@pytest.mark.asyncio
async def test_an_endpoint_the_request_chose_without_a_credential_of_its_own_is_refused_before_any_call(
    op: str,
    send: Callable[[RouterCore, Mapping[str, object]], Awaitable[object]],
    answer: object,
    endpoint_key: str,
) -> None:
    host: Final = EndpointHost()
    if answer is not None:
        host.answer("openai/d1", answer)
    core: Final = rust_core(host, model_list=_model_list(api_base=_DEPLOYMENT_ENDPOINT), num_retries=0)

    outcome: Final = await _outcome(send(core, {endpoint_key: _CALLER_ENDPOINT, "api_key": ""}))

    assert host.calls_to(op) == []
    assert isinstance(outcome, litellm.BadRequestError) == (op != "alist_batches")


@pytest.mark.parametrize(
    ("model_list", "request_credentials", "sent_credentials"),
    [
        (
            [
                {
                    "model_name": "g",
                    "litellm_params": {"model": "openai/d1", "configurable_clientside_auth_params": ["api_base"]},
                    "model_info": {"id": "d1"},
                }
            ],
            {},
            {"api_key": None, "azure_ad_token": None},
        ),
        (_model_list(), {"azure_ad_token": "caller-token"}, {"api_key": None, "azure_ad_token": "caller-token"}),
    ],
    ids=["model-without-credentials", "caller-sends-another-credential"],
)
@pytest.mark.asyncio
async def test_an_endpoint_the_request_chose_without_an_api_key_is_called_when_nothing_of_the_models_is_held_back(
    model_list: list[dict[str, object]],  # mutable-ok: a model_list
    request_credentials: Mapping[str, str],
    sent_credentials: Mapping[str, str | None],
) -> None:
    sent: Final = await _call_kwargs(
        "acompletion", _chat, None, {"api_base": _CALLER_ENDPOINT, **request_credentials}, model_list
    )

    assert {key: sent.get(key) for key in sent_credentials} == sent_credentials


@pytest.mark.asyncio
async def test_an_endpoint_the_request_chose_keeps_the_credentials_the_request_sent() -> None:
    sent: Final = await _call_kwargs(
        "acompletion",
        _chat,
        None,
        {"api_base": _CALLER_ENDPOINT, "api_key": _CALLER_KEY, "organization": "caller-org"},
        _model_list(api_base=_DEPLOYMENT_ENDPOINT),
    )

    assert _sent(sent) == {**_STRIPPED, "organization": "caller-org"}


@pytest.mark.parametrize(("op", "send", "answer"), _ENDPOINTS, ids=[op for op, _, _ in _ENDPOINTS])
@pytest.mark.parametrize(
    "endpoint",
    [_PINNED_ENDPOINT, "HTTPS://Admin.example/v1/", _DEPLOYMENT_ENDPOINT],
    ids=["pinned", "own-endpoint-restated", "own-endpoint"],
)
@pytest.mark.asyncio
async def test_an_endpoint_the_admin_chose_keeps_the_deployments_credentials(
    op: str,
    send: Callable[[RouterCore, Mapping[str, object]], Awaitable[object]],
    answer: object,
    endpoint: str,
) -> None:
    sent: Final = await _call_kwargs(
        op, send, answer, {"api_base": endpoint}, _model_list(api_base=_DEPLOYMENT_ENDPOINT)
    )

    assert _sent(sent) == _CREDENTIALS


@pytest.mark.parametrize(
    ("endpoint", "request_key", "sent_credentials", "sent_name"),
    [
        (_DEPLOYMENT_ENDPOINT, {}, _CREDENTIALS, "stored"),
        (_CALLER_ENDPOINT, {"api_key": _CALLER_KEY}, _STRIPPED, None),
    ],
    ids=["its-own-endpoint-restated", "an-endpoint-the-request-chose"],
)
@pytest.mark.asyncio
async def test_a_named_credentials_endpoint_counts_as_the_deployments_own(
    monkeypatch: pytest.MonkeyPatch,
    endpoint: str,
    request_key: Mapping[str, str],
    sent_credentials: Mapping[str, object],
    sent_name: str | None,
) -> None:
    stored: Final = CredentialItem(
        credential_name="stored", credential_values={"api_base": _DEPLOYMENT_ENDPOINT}, credential_info={}
    )
    monkeypatch.setattr(litellm, "credential_list", [stored])

    sent: Final = await _call_kwargs(
        "acompletion",
        _chat,
        None,
        {"api_base": endpoint, **request_key},
        _model_list(litellm_credential_name="stored"),
    )

    assert (_sent(sent), sent.get("litellm_credential_name")) == (sent_credentials, sent_name)


@pytest.mark.parametrize(
    ("model", "keeps_credentials"),
    [("bedrock/us.anthropic.claude-haiku-5-5", True), ("openai/d1", False)],
    ids=["bedrock-runtime-pin", "runtime-endpoint-on-another-provider"],
)
@pytest.mark.asyncio
async def test_a_bedrock_deployment_pinned_to_its_runtime_endpoint_keeps_its_credentials(
    model: str, keeps_credentials: bool
) -> None:
    host: Final = EndpointHost()
    core: Final = rust_core(
        host,
        model_list=_model_list(model=model, aws_bedrock_runtime_endpoint="https://runtime.example"),
        num_retries=0,
    )

    outcome: Final = await _outcome(_chat(core, {"api_base": _CALLER_ENDPOINT}))

    sent: Final = [_sent(call.kwargs) for call in host.calls_to("acompletion")]
    assert (sent, isinstance(outcome, litellm.BadRequestError)) == (
        ([_CREDENTIALS], False) if keeps_credentials else ([], True)
    )


@pytest.mark.parametrize(
    ("router_fallbacks", "request_fallbacks", "sent_credentials"),
    [
        ([{"g": [{"model": "b", "api_base": "https://backup.example/v1"}]}], None, _CREDENTIALS),
        (None, [{"model": "b", "api_base": _CALLER_ENDPOINT, "api_key": _CALLER_KEY}], _STRIPPED),
    ],
    ids=["admin-fallback-target", "caller-fallback-target"],
)
@pytest.mark.asyncio
async def test_a_fallback_target_endpoint_gets_the_deployments_credentials_only_when_the_admin_set_it(
    router_fallbacks: list[dict[str, list[dict[str, str]]]] | None,  # mutable-ok: a fallbacks config
    request_fallbacks: list[dict[str, str]] | None,  # mutable-ok: a request's fallbacks
    sent_credentials: Mapping[str, object],
) -> None:
    host: Final = EndpointHost()
    host.answer("openai/d1", rate_limit())
    backup: Final = _model_list(model="openai/d2")[0] | {"model_name": "b", "model_info": {"id": "d2"}}
    core: Final = rust_core(host, model_list=[*_model_list(), backup], num_retries=0, fallbacks=router_fallbacks)

    await complete(core, model="g", **({"fallbacks": request_fallbacks} if request_fallbacks else {}))

    _, fallback = host.calls_to("acompletion")
    assert _sent(fallback.kwargs) == sent_credentials


@pytest.mark.parametrize(
    ("allow_client_side_credentials", "keeps_credentials"),
    [(False, True), (True, False)],
    ids=["no-opt-in-anywhere", "proxy-allows-client-side-credentials"],
)
@pytest.mark.asyncio
async def test_a_deployment_without_an_endpoint_opt_in_follows_the_proxy_wide_setting(
    monkeypatch: pytest.MonkeyPatch, allow_client_side_credentials: bool, keeps_credentials: bool
) -> None:
    from litellm.proxy import proxy_server

    monkeypatch.setitem(proxy_server.general_settings, "allow_client_side_credentials", allow_client_side_credentials)
    host: Final = EndpointHost()
    core: Final = rust_core(host, model_list=_model_list(configurable_clientside_auth_params=[]), num_retries=0)

    outcome: Final = await _outcome(_chat(core, {"api_base": _CALLER_ENDPOINT}))

    sent: Final = [_sent(call.kwargs) for call in host.calls_to("acompletion")]
    assert (sent, isinstance(outcome, litellm.BadRequestError)) == (
        ([_CREDENTIALS], False) if keeps_credentials else ([], True)
    )
