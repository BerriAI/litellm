import json
import logging
from collections.abc import Mapping
from typing import Final

import pytest
import vertexai
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa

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


def _complete_on_the_legacy_route(vertex_credentials: str | Mapping[str, object] | None) -> None:
    litellm.completion(
        model="vertex_ai/chat-bison",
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
    tmp_path, monkeypatch: pytest.MonkeyPatch, call_credentials: Mapping[str, object] | str | None, expected_account: str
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

    with pytest.raises(litellm.APIConnectionError):
        _complete_on_the_legacy_route(call_credentials)

    assert init_accounts == [expected_account]
