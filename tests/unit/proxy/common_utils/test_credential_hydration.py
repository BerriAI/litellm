from typing import Final
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

import litellm
from litellm.models.credentials import ResolvedCredentialItem
from litellm.proxy.common_utils.credential_hydration import (
    effective_server_owned_wif_fields,
    hydrate_named_credential_authoritative,
    named_credential_wif_fields,
    resolved_credential,
)
from litellm.proxy.common_utils.encrypt_decrypt_utils import encrypt_value_helper
from litellm.types.utils import CredentialItem


@pytest.mark.asyncio
async def test_authoritative_hydrate_returns_an_encrypted_empty_value_as_empty(monkeypatch):
    monkeypatch.setenv("LITELLM_SALT_KEY", "sk-hydration-test-salt")
    row = {
        "credential_name": "openai-wif",
        "credential_values": {
            "api_base": encrypt_value_helper(""),
            "openai_service_account_id": encrypt_value_helper("user-1"),
        },
        "credential_info": {"custom_llm_provider": "openai"},
    }
    prisma = MagicMock()
    prisma.db.litellm_credentialstable.find_unique = AsyncMock(return_value=row)

    with patch.object(litellm, "credential_list", []):  # test-quality-ok: the row under test must win over memory
        resolved = await hydrate_named_credential_authoritative("openai-wif", prisma)

    assert resolved is not None
    assert resolved.credential_values == {"api_base": "", "openai_service_account_id": "user-1"}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "credential_api_key, expected",
    [
        ("oidc/file//var/run/secrets/kubernetes.io/serviceaccount/token", ("api_key",)),
        ("sk-static", ()),
    ],
    ids=["oidc_reference", "static_key"],
)
async def test_attaching_a_credential_is_server_owned_only_when_its_api_key_is_an_oidc_reference(
    credential_api_key: str, expected: tuple[str, ...]
):
    credential: Final = CredentialItem(
        credential_name="admin-oidc", credential_values={"api_key": credential_api_key}, credential_info={}
    )

    with patch.object(litellm, "credential_list", [credential]):  # test-quality-ok: the in-memory list is the input
        fields = await effective_server_owned_wif_fields(
            {"model": "mistral/devstral-latest"}, {"litellm_credential_name": "admin-oidc"}, None
        )

    assert fields == expected


@pytest.mark.asyncio
async def test_a_stored_credential_whose_encrypted_api_key_is_an_oidc_reference_is_server_owned(monkeypatch):
    monkeypatch.setenv("LITELLM_SALT_KEY", "sk-hydration-test-salt")
    row = {
        "credential_name": "admin-oidc",
        "credential_values": {
            "api_key": encrypt_value_helper("oidc/file//var/run/secrets/kubernetes.io/serviceaccount/token")
        },
        "credential_info": {"custom_llm_provider": "mistral"},
    }
    prisma = MagicMock()
    prisma.db.litellm_credentialstable.find_unique = AsyncMock(return_value=row)

    with patch.object(litellm, "credential_list", []):  # test-quality-ok: a pod that has not loaded the row yet
        fields = await named_credential_wif_fields("admin-oidc", prisma)

    assert fields == ("api_key",)


_REFERENCE_ENV: Final = "HYDRATION_TEST_PROVIDER_KEY"
_REFERENCE: Final = f"os.environ/{_REFERENCE_ENV}"
_SECRET_POINTER: Final = "anthropic_keycloak_client_secret_ref"


def _stored(values: dict[str, object]) -> CredentialItem:
    return CredentialItem(credential_name="vault-cred", credential_values=values, credential_info={})


def test_a_reference_is_read_while_a_secret_pointer_and_plain_values_stay_as_written(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(_REFERENCE_ENV, "secret-from-the-reference")
    written: Final = {"api_key": _REFERENCE, "api_base": "https://provider.example", _SECRET_POINTER: "os.environ/KC"}

    resolved: Final = resolved_credential(_stored(dict(written)))

    assert (resolved.credential_values, dict(resolved.written_values)) == (
        {**written, "api_key": "secret-from-the-reference"},
        written,
    )


@pytest.mark.parametrize(
    "last_reference, expected",
    [(None, _REFERENCE), (_REFERENCE, "secret-last-read"), ("os.environ/ANOTHER_KEY", _REFERENCE)],
    ids=["never-read", "read-before", "another-reference-read-before"],
)
def test_an_unreadable_reference_keeps_the_secret_last_read_for_it_else_the_reference(
    monkeypatch: pytest.MonkeyPatch, last_reference: str | None, expected: str
) -> None:
    monkeypatch.delenv(_REFERENCE_ENV, raising=False)
    loaded: Final = (
        []
        if last_reference is None
        else [
            ResolvedCredentialItem(
                credential_name="vault-cred",
                credential_values={"api_key": "secret-last-read"},
                credential_info={},
                references={"api_key": last_reference},
            )
        ]
    )
    monkeypatch.setattr(litellm, "credential_list", loaded)

    assert resolved_credential(_stored({"api_key": _REFERENCE})).credential_values == {"api_key": expected}


@pytest.mark.asyncio
async def test_a_credential_read_from_the_db_has_its_reference_read(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LITELLM_SALT_KEY", "hydration-test-salt")
    monkeypatch.setenv(_REFERENCE_ENV, "secret-from-the-reference")
    row = {
        "credential_name": "vault-cred",
        "credential_values": {"api_key": encrypt_value_helper(_REFERENCE)},
        "credential_info": {},
    }
    prisma = MagicMock()
    prisma.db.litellm_credentialstable.find_unique = AsyncMock(return_value=row)
    monkeypatch.setattr(litellm, "credential_list", [])

    resolved: Final = await hydrate_named_credential_authoritative("vault-cred", prisma)

    assert resolved is not None
    assert (resolved.credential_values, dict(resolved.written_values)) == (
        {"api_key": "secret-from-the-reference"},
        {"api_key": _REFERENCE},
    )
