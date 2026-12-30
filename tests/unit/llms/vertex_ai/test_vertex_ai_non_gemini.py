import asyncio
import json
import logging
from collections.abc import Mapping
from typing import Final

import pytest
import vertexai
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from google.cloud import aiplatform
from google.cloud.aiplatform import initializer

import litellm

FILE_FAILURE = "Unable to load the vertex credentials file. LiteLLM's log names the path and the reason."
CALLER_ACCOUNT: Final = "caller@p.iam.gserviceaccount.com"
HOST_ACCOUNT: Final = "host@p.iam.gserviceaccount.com"


class _InitReached(Exception):
    pass


def _service_account(client_email: str) -> Mapping[str, object]:
    private_key: Final = rsa.generate_private_key(public_exponent=65537, key_size=2048).private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption()
    )
    return {
        "type": "service_account",
        "project_id": "p",
        "private_key_id": f"{client_email}-key-id",
        "private_key": private_key.decode(),
        "client_email": client_email,
        "token_uri": "https://oauth2.googleapis.com/token",
    }


def _complete_on_the_legacy_route(
    vertex_credentials: str | Mapping[str, object] | None, model: str = "vertex_ai/chat-bison"
) -> None:
    litellm.completion(
        model=model,
        messages=[{"role": "user", "content": "hi"}],
        vertex_credentials=vertex_credentials,
        vertex_project="p",
        vertex_location="us-central1",
    )


def test_a_missing_key_file_is_reported_as_a_file_failure(tmp_path, caplog):
    missing = tmp_path / "vertexai.json"

    with caplog.at_level(logging.ERROR, logger="LiteLLM"):
        with pytest.raises(litellm.APIConnectionError, match=FILE_FAILURE):
            _complete_on_the_legacy_route(str(missing))

    assert repr(str(missing)) in caplog.text
    assert "No such file or directory" in caplog.text


def test_a_key_file_is_read_and_handed_to_google_auth(tmp_path, caplog):
    not_a_key = tmp_path / "settings.json"
    not_a_key.write_text('{"hello": "world"}')

    with caplog.at_level(logging.ERROR, logger="LiteLLM"):
        with pytest.raises(litellm.APIConnectionError, match=FILE_FAILURE):
            _complete_on_the_legacy_route(str(not_a_key))

    assert f"the credentials file at {str(not_a_key)!r} holds credentials that cannot be used" in caplog.text


@pytest.mark.parametrize(
    ("call_credentials", "expected_account"),
    [
        (_service_account(CALLER_ACCOUNT), CALLER_ACCOUNT),
        (json.dumps(_service_account(CALLER_ACCOUNT)), CALLER_ACCOUNT),
        (None, HOST_ACCOUNT),
    ],
    ids=["call_carries_mapping", "call_carries_json_string", "call_carries_none"],
)
def test_vertex_init_runs_on_the_call_s_credentials_before_the_host_default(
    tmp_path,
    monkeypatch: pytest.MonkeyPatch,
    call_credentials: Mapping[str, object] | str | None,
    expected_account: str,
) -> None:
    host_key_file: Final = tmp_path / "host-adc.json"
    host_key_file.write_text(json.dumps(_service_account(HOST_ACCOUNT)))
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", str(host_key_file))
    monkeypatch.delenv("VERTEXAI_CREDENTIALS", raising=False)
    init_accounts: Final[list[str]] = []

    def stop_at_init(*, credentials: object, **_: object) -> None:
        init_accounts.append(getattr(credentials, "service_account_email", ""))
        raise _InitReached

    monkeypatch.setattr(vertexai, "init", stop_at_init)
    monkeypatch.setattr(litellm, "vertex_text_models", {"qa-publisher-model"})

    with pytest.raises(litellm.APIConnectionError):
        _complete_on_the_legacy_route(call_credentials, model="vertex_ai/qa-publisher-model")

    assert init_accounts == [expected_account]


AUTHORIZED_USER: Final = {
    "type": "authorized_user",
    "client_id": "<client id>",
    "client_secret": "<client secret>",
    "refresh_token": "<caller refresh token>",
}
WORKLOAD_IDENTITY: Final = {
    "type": "external_account",
    "audience": "//iam.googleapis.com/projects/1/locations/global/workloadIdentityPools/pool/providers/caller",
    "subject_token_type": "urn:ietf:params:oauth:token-type:jwt",
    "token_url": "https://sts.googleapis.com/v1/token",
    "credential_source": {"file": "/var/run/caller-oidc-token"},
}


def _use_a_host_service_account(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    host_key_file: Final = tmp_path / "host-adc.json"
    host_key_file.write_text(json.dumps(_service_account(HOST_ACCOUNT)))
    monkeypatch.setenv("GOOGLE_APPLICATION_CREDENTIALS", str(host_key_file))
    monkeypatch.delenv("VERTEXAI_CREDENTIALS", raising=False)


@pytest.mark.parametrize("as_json_string", [False, True], ids=["mapping", "json_string"])
@pytest.mark.parametrize("login", [AUTHORIZED_USER, WORKLOAD_IDENTITY], ids=["authorized_user", "workload_identity"])
def test_a_login_that_is_not_a_service_account_is_refused_before_vertex_is_called(
    tmp_path, monkeypatch: pytest.MonkeyPatch, login: Mapping[str, object], as_json_string: bool
) -> None:
    _use_a_host_service_account(tmp_path, monkeypatch)
    init_credentials: Final[list[object]] = []
    monkeypatch.setattr(vertexai, "init", lambda *, credentials, **_: init_credentials.append(credentials))

    with pytest.raises(litellm.APIConnectionError, match="not in the expected format"):
        _complete_on_the_legacy_route(json.dumps(login) if as_json_string else login)

    assert init_credentials == []


def test_a_blank_vertexai_credentials_is_reported_instead_of_running_as_the_host(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _use_a_host_service_account(tmp_path, monkeypatch)
    monkeypatch.setenv("VERTEXAI_CREDENTIALS", "")
    init_credentials: Final[list[object]] = []
    monkeypatch.setattr(vertexai, "init", lambda *, credentials, **_: init_credentials.append(credentials))

    with pytest.raises(litellm.APIConnectionError, match="value is empty"):
        _complete_on_the_legacy_route(None)

    assert init_credentials == []


def test_a_private_endpoint_is_built_with_the_call_s_own_credentials(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    _use_a_host_service_account(tmp_path, monkeypatch)
    monkeypatch.setattr(vertexai, "init", lambda **_: None)
    endpoint_accounts: Final[list[str]] = []

    def stop_at_endpoint(*, credentials: object = None, **_: object) -> None:
        endpoint_accounts.append(getattr(credentials, "service_account_email", ""))
        raise _InitReached

    monkeypatch.setattr(aiplatform, "PrivateEndpoint", stop_at_endpoint)

    with pytest.raises(litellm.APIConnectionError):
        litellm.completion(
            model="vertex_ai/private",
            model_id="1234567890",
            messages=[{"role": "user", "content": "hi"}],
            vertex_credentials=_service_account(CALLER_ACCOUNT),
            vertex_project="p",
            vertex_location="us-central1",
        )

    assert endpoint_accounts == [CALLER_ACCOUNT]


async def _acomplete_on_a_deployed_endpoint(arguments: Mapping[str, object], stream: bool) -> None:
    response: Final = await litellm.acompletion(stream=stream, **arguments)
    if stream:
        async for _ in response:
            pass


def _call_a_deployed_endpoint(call: str, arguments: Mapping[str, object]) -> None:
    if call == "completion":
        litellm.completion(**arguments)
        return
    asyncio.run(_acomplete_on_a_deployed_endpoint(arguments, stream=call == "acompletion_stream"))


@pytest.mark.parametrize("call", ["completion", "acompletion", "acompletion_stream"])
def test_a_deployed_endpoint_client_is_built_with_the_call_s_own_credentials(
    tmp_path, monkeypatch: pytest.MonkeyPatch, call: str
) -> None:
    _use_a_host_service_account(tmp_path, monkeypatch)
    monkeypatch.setattr(vertexai, "init", lambda **_: None)
    client_accounts: Final[list[str]] = []

    def stop_at_client(*, credentials: object = None, **_: object) -> None:
        client_accounts.append(getattr(credentials, "service_account_email", ""))
        raise _InitReached

    monkeypatch.setattr(aiplatform.gapic, "PredictionServiceClient", stop_at_client)
    monkeypatch.setattr(aiplatform.gapic, "PredictionServiceAsyncClient", stop_at_client)
    arguments: Final = {
        "model": "vertex_ai/1234567890",
        "messages": [{"role": "user", "content": "hi"}],
        "vertex_credentials": _service_account(CALLER_ACCOUNT),
        "vertex_project": "p",
        "vertex_location": "us-central1",
    }

    with pytest.raises((litellm.APIConnectionError, litellm.InternalServerError)):
        _call_a_deployed_endpoint(call, arguments)

    assert client_accounts == [CALLER_ACCOUNT]


@pytest.mark.parametrize(
    "endpoint_arguments",
    [{"model": "vertex_ai/1234567890"}, {"model": "vertex_ai/private", "model_id": "1234567890"}],
    ids=["deployed_endpoint", "private_endpoint"],
)
def test_an_endpoint_call_leaves_the_vertex_sdk_default_login_on_the_host(
    tmp_path, monkeypatch: pytest.MonkeyPatch, endpoint_arguments: Mapping[str, object]
) -> None:
    _use_a_host_service_account(tmp_path, monkeypatch)
    monkeypatch.setattr(initializer.global_config, "_credentials", None)
    monkeypatch.setattr(initializer.global_config, "_project", None)
    monkeypatch.setattr(initializer.global_config, "_location", None)

    def stop_at_client(**_: object) -> None:
        raise _InitReached

    monkeypatch.setattr(aiplatform.gapic, "PredictionServiceClient", stop_at_client)
    monkeypatch.setattr(aiplatform, "PrivateEndpoint", stop_at_client)

    with pytest.raises((litellm.APIConnectionError, litellm.InternalServerError)):
        litellm.completion(
            messages=[{"role": "user", "content": "hi"}],
            vertex_credentials=_service_account(CALLER_ACCOUNT),
            vertex_project="p",
            vertex_location="us-central1",
            **endpoint_arguments,
        )

    assert getattr(initializer.global_config.credentials, "service_account_email", "") == HOST_ACCOUNT


@pytest.mark.parametrize(
    "endpoint_arguments",
    [{"model": "vertex_ai/1234567890"}, {"model": "vertex_ai/private", "model_id": "1234567890"}],
    ids=["deployed_endpoint", "private_endpoint"],
)
def test_an_endpoint_call_refuses_a_location_vertex_does_not_serve_before_any_client_is_built(
    tmp_path, monkeypatch: pytest.MonkeyPatch, endpoint_arguments: Mapping[str, object]
) -> None:
    _use_a_host_service_account(tmp_path, monkeypatch)
    built_clients: Final[list[object]] = []
    monkeypatch.setattr(aiplatform.gapic, "PredictionServiceClient", lambda **kwargs: built_clients.append(kwargs))
    monkeypatch.setattr(aiplatform, "PrivateEndpoint", lambda **kwargs: built_clients.append(kwargs))

    with pytest.raises(litellm.APIConnectionError):
        litellm.completion(
            messages=[{"role": "user", "content": "hi"}],
            vertex_credentials=_service_account(CALLER_ACCOUNT),
            vertex_project="p",
            vertex_location="us-centrall1",
            **endpoint_arguments,
        )

    assert built_clients == []
