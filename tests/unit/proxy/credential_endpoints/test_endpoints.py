"""Tests for the credential management endpoints."""

import asyncio
import base64
import json
from collections.abc import Awaitable, Callable
from contextlib import contextmanager
from functools import reduce
from types import SimpleNamespace
from typing import Final, Protocol
from unittest.mock import AsyncMock, MagicMock, call, patch

import httpx
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import ec
from fastapi import HTTPException, Request
from fastapi.testclient import TestClient
from pydantic import TypeAdapter

import litellm
from litellm.litellm_core_utils.credential_accessor import CredentialAccessor
from litellm.litellm_core_utils.litellm_logging import get_masked_values
from litellm.llms.chatgpt.common_utils import (
    CHATGPT_DEVICE_CODE_URL,
    CHATGPT_DEVICE_TOKEN_URL,
    CHATGPT_DEVICE_VERIFY_URL,
    CHATGPT_OAUTH_TOKEN_URL,
    OPENAI_AUTH_CLAIM_KEY,
)
from litellm.llms.github_copilot.per_user_auth import _SESSION_CACHE, _session_cache_key
from litellm.models.credentials import (
    CreateCredentialItem,
    CredentialSource,
    ResolvedCredentialItem,
    UpdateCredentialItem,
    UserConnectionFlowHandle,
)
from litellm.proxy._types import LiteLLM_UserTable, LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.auth.user_api_key_auth import user_api_key_auth
from litellm.proxy.common_utils.encrypt_decrypt_utils import (
    V2_GCM_PREFIX,
    decrypt_value_helper,
    encrypt_value_helper,
)
from litellm.proxy.credential_endpoints.endpoints import (
    _decode_flow_handle,
    create_credential,
    delete_credential,
    get_chatgpt_oauth_client,
    get_llm_router,
    update_credential,
)
from litellm.proxy.proxy_server import app
from litellm.types.router import Deployment, LiteLLM_Params
from litellm.types.utils import CredentialItem

client = TestClient(app)


def _as_admin():
    return UserAPIKeyAuth(api_key="test-key", user_role="proxy_admin")


def _as_non_admin():
    return UserAPIKeyAuth(api_key="test-key", user_role="internal_user")


def _call_as(method: str, path: str, json_body: dict | None = None, auth=_as_admin):
    missing = object()
    previous_override = app.dependency_overrides.get(user_api_key_auth, missing)
    app.dependency_overrides[user_api_key_auth] = auth
    try:
        return client.request(method, path, json=json_body, headers={"Authorization": "Bearer test-key"})
    finally:
        if previous_override is missing:
            app.dependency_overrides.pop(user_api_key_auth, None)
        else:
            app.dependency_overrides[user_api_key_auth] = previous_override


def _patch_credential(name: str, body: dict, auth=_as_admin):
    return _call_as("PATCH", f"/credentials/{name}", body, auth)


def _post_credential(body: dict, auth=_as_admin):
    return _call_as("POST", "/credentials", body, auth)


def _delete_credential(name: str, auth=_as_admin):
    return _call_as("DELETE", f"/credentials/{name}", auth=auth)


def _list_credentials():
    return _call_as("GET", "/credentials")


class _RowsById:
    def __init__(self, id_field: str, *ids: str) -> None:
        self._id_field = id_field
        self._ids = frozenset(ids)

    def delete(self, row_id: str) -> None:
        self._ids = self._ids - {row_id}

    async def find_unique(self, where: dict) -> dict | None:
        row_id: Final = where[self._id_field]
        return {self._id_field: row_id} if row_id in self._ids else None

    async def find_many(self, where: dict) -> list[dict]:
        return [{self._id_field: row_id} for row_id in sorted(self._ids)]

    async def create(self, data: dict) -> dict:
        raise AssertionError(f"owner rows are read-only here, got {data}")


def _db_whose_replica_lags_behind_the_owners(
    inner: Callable[..., object], teams: _RowsById | None = None, **tables: object
) -> object:
    from litellm.proxy.db.prisma_client import PrismaWrapper
    from litellm.proxy.db.routing_prisma_wrapper import RoutingPrismaWrapper

    writer: Final = inner(
        **tables,
        litellm_teamtable=teams or _RowsById("team_id", "team-a", "team-b"),
        litellm_verificationtoken=_RowsById("token", "hash-k"),
    )
    reader: Final = inner(**tables, litellm_teamtable=_RowsById("team_id"), litellm_verificationtoken=_RowsById("token"))
    return RoutingPrismaWrapper(
        writer=PrismaWrapper(original_prisma=writer, iam_token_db_auth=False),
        reader=PrismaWrapper(original_prisma=reader, iam_token_db_auth=False),
    )


def _prisma_without_credential_rows() -> MagicMock:
    prisma_client = MagicMock()
    prisma_client.db = _db_whose_replica_lags_behind_the_owners(
        MagicMock, litellm_credentialstable=SimpleNamespace(find_unique=AsyncMock(return_value=None))
    )
    return prisma_client


@pytest.fixture
def credential_store():
    """Stands the credential store up for one test: whether the database is reachable, what
    the proxy is already serving from memory, which router deployments resolve against, and
    what each repository call hands back."""

    def install(
        *,
        connected: bool = True,
        in_memory: tuple[object, ...] = (),
        llm_router: object | None = None,
        **repository_calls: AsyncMock,
    ) -> None:
        patch(
            "litellm.proxy.proxy_server.prisma_client", _prisma_without_credential_rows() if connected else None
        ).start()
        patch("litellm.proxy.proxy_server.master_key", "sk-test-master").start()
        patch.object(litellm, "credential_list", list(in_memory)).start()
        app.dependency_overrides[get_llm_router] = lambda: llm_router
        repository = patch("litellm.proxy.credential_endpoints.endpoints.CredentialsRepository").start()
        repository.return_value.find_by_name = AsyncMock(return_value=None)
        for call_name, result in repository_calls.items():
            setattr(repository.return_value, call_name, result)

    yield install
    patch.stopall()
    app.dependency_overrides.pop(get_llm_router, None)


@contextmanager
def _repository_holding(stored: CredentialItem | None):
    """The credentials repository seam, answering ``find_by_name`` with ``stored`` and recording
    the writes the handler attempts. Patched at both import sites, since the handlers resolve an
    existing credential through ``hydrate_named_credential`` (memory first, then this repository)
    and then write through their own ``CredentialsRepository`` binding."""
    with (
        patch(  # test-quality-ok: the proxy wiring under test is what this patches
            "litellm.proxy.proxy_server.prisma_client", MagicMock()
        ),
        patch(  # test-quality-ok: the proxy wiring under test is what this patches
            "litellm.proxy.proxy_server.master_key", "sk-test-master"
        ),
        patch(  # test-quality-ok: the proxy wiring under test is what this patches
            "litellm.proxy.credential_endpoints.endpoints.CredentialsRepository"
        ) as repository,
        patch(  # test-quality-ok: the proxy wiring under test is what this patches
            "litellm.proxy.common_utils.credential_hydration.CredentialsRepository", repository
        ),
    ):
        repository.return_value.find_by_name = AsyncMock(return_value=stored)
        repository.return_value.create = AsyncMock(return_value=None)
        repository.return_value.update_by_name = AsyncMock(return_value=None)
        repository.return_value.delete_by_name = AsyncMock(return_value=stored)
        yield repository.return_value


def test_create_credential_write_omits_the_patch_only_deletion_field(restore_credential_list):
    """Regression: CredentialItem.credential_values_to_delete is a PATCH-only field that
    defaults to None on every other construction path. A bare .model_dump() (without
    exclude_none) on the create path put a `credential_values_to_delete: null` key into the
    Prisma write, which litellm_credentialstable has no column for."""
    with _repository_holding(None) as repository:
        response = _post_credential(
            {
                "credential_name": "new-cred",
                "credential_values": {"api_key": "sk-new"},
                "credential_info": {"custom_llm_provider": "openai"},
            }
        )

    assert response.status_code == 200, response.text
    written_data = repository.create.await_args.kwargs["data"]
    assert "credential_values_to_delete" not in written_data


def test_update_credential_answers_404_when_the_credential_does_not_exist(credential_store):
    """Regression: the handler used to ``return handle_exception_on_proxy(e)``, which makes
    the exception the response body and lets FastAPI answer 200, so a write the handler
    rejected read as a success to every caller that checks the status. The dashboard's API
    client branches on the status, so it reported a failed edit as applied."""
    credential_store(find_by_name=AsyncMock(return_value=None))

    response = _patch_credential(
        "definitely-not-there",
        {"credential_name": "definitely-not-there", "credential_values": {"api_key": "sk-x"}, "credential_info": {}},
    )

    assert response.status_code == 404, f"rejected write answered {response.status_code}: {response.text}"
    assert "error" in response.json()


def test_update_credential_answers_500_when_the_database_is_not_connected(credential_store):
    """The other rejection this handler raises must carry its own status too."""
    credential_store(connected=False)

    response = _patch_credential(
        "any-name",
        {"credential_name": "any-name", "credential_values": {"api_key": "sk-x"}, "credential_info": {}},
    )

    assert response.status_code == 500, f"rejected write answered {response.status_code}: {response.text}"


def test_update_credential_still_answers_200_on_a_successful_write(credential_store):
    """The fix must not turn a legitimate update into an error; the dashboard and the
    Playwright credentials spec both assert the success path."""
    stored = CredentialItem(
        credential_name="existing",
        credential_values={"api_key": "sk-old"},
        credential_info={"custom_llm_provider": "openai"},
    )
    credential_store(find_by_name=AsyncMock(return_value=stored), update_by_name=AsyncMock(return_value=None))

    response = _patch_credential(
        "existing",
        {"credential_name": "existing", "credential_values": {"api_key": "sk-new"}, "credential_info": {}},
    )

    assert response.status_code == 200, response.text
    assert response.json()["success"] is True


def _credential_row(display_name: str, api_key: str, name: str = "replicated") -> dict:
    return {
        "credential_name": name,
        "display_name": display_name,
        "credential_values": {"api_key": api_key},
        "credential_info": {"custom_llm_provider": "openai"},
    }


def _credentials_table(row: dict | None) -> SimpleNamespace:
    return SimpleNamespace(
        find_many=AsyncMock(),
        create=AsyncMock(),
        find_unique=AsyncMock(return_value=row),
        update=AsyncMock(return_value=None),
    )


def test_update_credential_merges_onto_the_writer_row_not_a_lagging_replica(restore_credential_list):
    """Regression: PATCH read the row through the read replica and wrote the merged row to the
    writer, so an edit inside the replica lag window wrote back the replica's older label and
    secrets, undoing a relabel or key rotation that had already committed."""
    from litellm.proxy.db.prisma_client import PrismaWrapper
    from litellm.proxy.db.routing_prisma_wrapper import RoutingPrismaWrapper

    writer_table = _credentials_table(_credential_row("Relabeled", "sk-B"))
    reader_table = _credentials_table(_credential_row("Original", "sk-A"))
    writer_inner = SimpleNamespace(litellm_credentialstable=writer_table)
    reader_inner = SimpleNamespace(litellm_credentialstable=reader_table)
    prisma_client = MagicMock()
    prisma_client.db = RoutingPrismaWrapper(
        writer=PrismaWrapper(original_prisma=writer_inner, iam_token_db_auth=False),
        reader=PrismaWrapper(original_prisma=reader_inner, iam_token_db_auth=False),
    )

    with (
        patch("litellm.proxy.proxy_server.prisma_client", prisma_client),
        patch("litellm.proxy.proxy_server.master_key", "sk-test-master"),
    ):
        response = _patch_credential(
            "replicated", {"credential_values": {"api_base": "https://example.test/v1"}, "credential_info": {}}
        )

    assert response.status_code == 200, response.text
    written = writer_table.update.await_args.kwargs["data"]
    assert written["display_name"] == "Relabeled"
    assert json.loads(written["credential_values"])["api_key"] == "sk-B"
    reader_table.find_unique.assert_not_awaited()


def _get_jwks(name: str):
    return _call_as("GET", f"/credentials/{name}/jwks")


@pytest.fixture
def restore_credential_list(monkeypatch):
    monkeypatch.setattr(litellm, "credential_list", [])


def test_update_credential_rejects_overlap_between_update_and_delete():
    """A key in both sets is ambiguous (set to what value, before or after the delete?), so the
    endpoint must reject it outright rather than picking a resolution order silently."""
    response = _patch_credential(
        "any-name",
        {
            "credential_name": "any-name",
            "credential_values": {"api_key": "sk-new"},
            "credential_values_to_delete": ["api_key"],
            "credential_info": {},
        },
    )

    assert response.status_code == 400, response.text
    assert "api_key" in response.json()["error"]["message"]


def test_update_credential_deletion_removes_the_key_from_the_db_write(restore_credential_list):
    """The bug this closes: switching WIF identity sources (or WIF -> api_key) left the old
    variant's fields behind in the DB row, which wif.py then rejects by presence."""
    stored = CredentialItem(
        credential_name="wif-cred",
        credential_values={"anthropic_identity_source": "keycloak", "anthropic_keycloak_client_id": "old-client"},
        credential_info={"custom_llm_provider": "anthropic"},
    )
    with (
        patch(  # test-quality-ok: the proxy wiring under test is what this patches
            "litellm.proxy.proxy_server.prisma_client", MagicMock()
        ),
        patch(  # test-quality-ok: the proxy wiring under test is what this patches
            "litellm.proxy.credential_endpoints.endpoints.CredentialsRepository"
        ) as repository,  # test-quality-ok: the proxy wiring under test is what this patches
    ):
        repository.return_value.find_by_name = AsyncMock(return_value=stored)
        update_mock = AsyncMock(return_value=None)
        repository.return_value.update_by_name = update_mock

        response = _patch_credential(
            "wif-cred",
            {
                "credential_name": "wif-cred",
                "credential_values": {},
                "credential_values_to_delete": ["anthropic_keycloak_client_id"],
                "credential_info": {},
            },
        )

    assert response.status_code == 200, response.text
    written_values = json.loads(update_mock.await_args.kwargs["data"]["credential_values"])
    assert "anthropic_keycloak_client_id" not in written_values
    assert written_values["anthropic_identity_source"] == "keycloak"


def test_update_credential_deletion_updates_in_memory_credential_list(restore_credential_list, monkeypatch):
    """The in-memory list is what the request-time auth resolvers read; a deletion that only
    landed in the DB would leave the stale field servable until the next process restart."""
    monkeypatch.setattr(
        litellm,
        "credential_list",
        [
            CredentialItem(
                credential_name="wif-cred",
                credential_values={
                    "anthropic_identity_source": "keycloak",
                    "anthropic_keycloak_client_id": "old-client",
                },
                credential_info={"custom_llm_provider": "anthropic"},
            )
        ],
    )
    stored = CredentialItem(
        credential_name="wif-cred",
        credential_values={"anthropic_identity_source": "keycloak", "anthropic_keycloak_client_id": "old-client"},
        credential_info={"custom_llm_provider": "anthropic"},
    )
    with (
        patch(  # test-quality-ok: the proxy wiring under test is what this patches
            "litellm.proxy.proxy_server.prisma_client", MagicMock()
        ),
        patch(  # test-quality-ok: the proxy wiring under test is what this patches
            "litellm.proxy.credential_endpoints.endpoints.CredentialsRepository"
        ) as repository,  # test-quality-ok: the proxy wiring under test is what this patches
    ):
        repository.return_value.find_by_name = AsyncMock(return_value=stored)
        repository.return_value.update_by_name = AsyncMock(return_value=None)

        response = _patch_credential(
            "wif-cred",
            {
                "credential_name": "wif-cred",
                "credential_values": {},
                "credential_values_to_delete": ["anthropic_keycloak_client_id"],
                "credential_info": {},
            },
        )

    assert response.status_code == 200, response.text
    in_memory = next(c for c in litellm.credential_list if c.credential_name == "wif-cred")
    assert "anthropic_keycloak_client_id" not in in_memory.credential_values
    assert in_memory.credential_values["anthropic_identity_source"] == "keycloak"


def test_update_credential_leaves_untouched_fields_alone():
    """Regression for the masked-value hazard: GET /credentials masks values, so a PATCH that
    only names the field being changed must not let an untouched field be nulled or overwritten
    by anything a round-tripped (masked) form value could contain."""
    stored = CredentialItem(
        credential_name="existing",
        credential_values={"api_key": "sk-real-value", "api_base": "https://api.anthropic.com"},
        credential_info={"custom_llm_provider": "anthropic"},
    )
    with (
        patch(  # test-quality-ok: the proxy wiring under test is what this patches
            "litellm.proxy.proxy_server.prisma_client", MagicMock()
        ),
        patch(  # test-quality-ok: the proxy wiring under test is what this patches
            "litellm.proxy.proxy_server.master_key", "sk-test-master"
        ),
        patch(  # test-quality-ok: the proxy wiring under test is what this patches
            "litellm.proxy.credential_endpoints.endpoints.CredentialsRepository"
        ) as repository,  # test-quality-ok: the proxy wiring under test is what this patches
    ):
        repository.return_value.find_by_name = AsyncMock(return_value=stored)
        update_mock = AsyncMock(return_value=None)
        repository.return_value.update_by_name = update_mock

        response = _patch_credential(
            "existing",
            {"credential_name": "existing", "credential_values": {"api_key": "sk-rotated"}, "credential_info": {}},
        )

    assert response.status_code == 200, response.text
    written_values = json.loads(update_mock.await_args.kwargs["data"]["credential_values"])
    assert written_values["api_base"] == "https://api.anthropic.com"


def test_create_credential_never_stores_a_null_credential_value(restore_credential_list):
    """The dashboard posts a key for every field on the provider's form, and the ones the operator
    left blank arrive as null. A null carries no credential, and the federation resolver refuses a
    foreign variant's field by key, so a stored null wedges every deployment naming this credential."""
    with _repository_holding(None) as repository:
        response = _post_credential(
            {
                "credential_name": "new-cred",
                "credential_values": {"api_key": "sk-new", "anthropic_issuer_url": None},
                "credential_info": {"custom_llm_provider": "anthropic"},
            }
        )

    assert response.status_code == 200, response.text
    written_values = json.loads(repository.create.await_args.kwargs["data"]["credential_values"])
    assert "anthropic_issuer_url" not in written_values
    assert "api_key" in written_values


def test_update_credential_never_stores_a_null_credential_value(restore_credential_list):
    """Same null on the update path, where the merge writes the whole row back: the field the null
    named keeps whatever it stored, since removing a field is what credential_values_to_delete is for."""
    stored = CredentialItem(
        credential_name="wif-cred",
        credential_values={"anthropic_identity_source": "keycloak", "anthropic_keycloak_client_id": "old-client"},
        credential_info={"custom_llm_provider": "anthropic"},
    )
    with _repository_holding(stored) as repository:
        response = _patch_credential(
            "wif-cred",
            {
                "credential_name": "wif-cred",
                "credential_values": {"anthropic_keycloak_client_id": None},
                "credential_info": {},
            },
        )

    assert response.status_code == 200, response.text
    written_values = json.loads(repository.update_by_name.await_args.kwargs["data"]["credential_values"])
    assert written_values["anthropic_keycloak_client_id"] == "old-client"


def test_update_credential_never_syncs_a_null_into_the_in_memory_credential(restore_credential_list, monkeypatch):
    """The in-memory list is what request-time resolution reads, so a null that only got kept out of
    the DB row would still wedge every deployment until the next restart."""
    in_memory = CredentialItem(
        credential_name="plain-cred",
        credential_values={"api_key": "sk-old"},
        credential_info={"custom_llm_provider": "anthropic"},
    )
    monkeypatch.setattr(litellm, "credential_list", [in_memory])
    with _repository_holding(
        CredentialItem(
            credential_name="plain-cred",
            credential_values={"api_key": "sk-old"},
            credential_info={"custom_llm_provider": "anthropic"},
        )
    ):
        response = _patch_credential(
            "plain-cred",
            {
                "credential_name": "plain-cred",
                "credential_values": {"api_key": "sk-rotated", "anthropic_issuer_url": None},
                "credential_info": {},
            },
        )

    assert response.status_code == 200, response.text
    synced = next(c for c in litellm.credential_list if c.credential_name == "plain-cred")
    assert "anthropic_issuer_url" not in synced.credential_values
    assert synced.credential_values["api_key"] == "sk-rotated"


_WRITTEN_JSON: Final = TypeAdapter(dict[str, object])


class _InstallCredentialStore(Protocol):
    def __call__(
        self,
        *,
        connected: bool = True,
        in_memory: tuple[object, ...] = (),
        llm_router: object | None = None,
        **repository_calls: AsyncMock,
    ) -> None: ...


def _encrypted_row(served: CredentialItem) -> CredentialItem:
    return CredentialItem(
        credential_name=served.credential_name,
        credential_values={key: encrypt_value_helper(value) for key, value in served.credential_values.items()},
        credential_info=dict(served.credential_info),
    )


def _written_values(update_by_name: AsyncMock) -> dict[str, object]:
    written: Final = _WRITTEN_JSON.validate_json(update_by_name.await_args.kwargs["data"]["credential_values"])
    return {
        key: decrypt_value_helper(value, key) if isinstance(value, str) else value for key, value in written.items()
    }


def _written_info(update_by_name: AsyncMock) -> dict[str, object]:
    return _WRITTEN_JSON.validate_json(update_by_name.await_args.kwargs["data"]["credential_info"])


def _serve_credential(
    credential_store: _InstallCredentialStore,
    served: CredentialItem,
    in_memory: tuple[CredentialItem, ...] | None = None,
) -> AsyncMock:
    update_by_name = AsyncMock(return_value=None)
    credential_store(
        in_memory=(served,) if in_memory is None else in_memory,
        find_by_name=AsyncMock(side_effect=lambda _name: _encrypted_row(served)),
        update_by_name=update_by_name,
    )
    return update_by_name


def _service_account(
    private_key: str = "pk-1234567890", client_email: str = "svc@example.com"
) -> dict[str, dict[str, str]]:
    return {"vertex_credentials": {"private_key": private_key, "client_email": client_email}}


def test_update_credential_keeps_the_stored_secret_when_the_patch_echoes_its_masked_read_back(
    credential_store: _InstallCredentialStore,
):
    served = CredentialItem(
        credential_name="existing",
        credential_values={"api_key": "sk-real-secret-1234"},
        credential_info={"custom_llm_provider": "openai", "description": "original"},
    )
    update_by_name = _serve_credential(credential_store, served)

    response = _patch_credential(
        "existing",
        {
            "credential_values": {"api_key": "sk****34"},
            "credential_info": {"custom_llm_provider": "openai", "description": "edited"},
        },
    )

    assert response.status_code == 200, response.text
    assert _written_values(update_by_name) == {"api_key": "sk-real-secret-1234"}
    assert _written_info(update_by_name)["description"] == "edited"
    assert CredentialAccessor.get_credential_values("existing") == {"api_key": "sk-real-secret-1234"}
    assert litellm.credential_list[0].credential_info["description"] == "edited"


def test_update_credential_keeps_the_secret_when_the_patch_echoes_what_get_by_name_served(
    credential_store: _InstallCredentialStore,
):
    served = CredentialItem(
        credential_name="existing",
        credential_values={"api_key": "sk-real-secret-1234", "api_base": "https://api.example.com"},
        credential_info={"custom_llm_provider": "openai", "description": "original"},
    )
    update_by_name = _serve_credential(credential_store, served)
    read_back = _call_as("GET", "/credentials/by_name/existing").json()
    assert read_back["credential_values"]["api_key"] != "sk-real-secret-1234"

    response = _patch_credential(
        "existing", {**read_back, "credential_info": {**read_back["credential_info"], "description": "edited"}}
    )

    assert response.status_code == 200, response.text
    assert _written_values(update_by_name) == {"api_key": "sk-real-secret-1234", "api_base": "https://api.example.com"}
    assert _written_info(update_by_name)["description"] == "edited"


def test_update_credential_keeps_a_short_secret_whose_read_back_is_all_asterisks(
    credential_store: _InstallCredentialStore,
):
    served = CredentialItem(credential_name="existing", credential_values={"api_key": "abc"}, credential_info={})
    update_by_name = _serve_credential(credential_store, served)
    read_back = _call_as("GET", "/credentials/by_name/existing").json()
    assert read_back["credential_values"]["api_key"] != "abc"

    response = _patch_credential(
        "existing", {"credential_values": read_back["credential_values"], "credential_info": {}}
    )

    assert response.status_code == 200, response.text
    assert _written_values(update_by_name) == {"api_key": "abc"}
    assert CredentialAccessor.get_credential_values("existing") == {"api_key": "abc"}


@pytest.mark.parametrize(
    "rotated_values",
    (
        {"api_key": "sk-rotated-key-5678"},
        {"api_key": "new**secret"},
        _service_account(private_key="pk**rotated"),
    ),
)
def test_update_credential_still_rotates_a_secret_sent_in_full(
    credential_store: _InstallCredentialStore, rotated_values: dict[str, object]
):
    served = CredentialItem(
        credential_name="existing",
        credential_values={"api_key": "sk-old-key-000011", **_service_account()},
        credential_info={},
    )
    update_by_name = _serve_credential(credential_store, served)

    response = _patch_credential("existing", {"credential_values": rotated_values, "credential_info": {}})

    assert response.status_code == 200, response.text
    assert _written_values(update_by_name) == {**served.credential_values, **rotated_values}
    assert CredentialAccessor.get_credential_values("existing") == {**served.credential_values, **rotated_values}


def test_update_credential_saves_a_mask_shaped_value_on_a_key_get_never_masks(
    credential_store: _InstallCredentialStore,
):
    served = CredentialItem(
        credential_name="existing",
        credential_values={
            "api_key": "sk-real-secret-1234",
            "api_base": "https://api.example.com",
            "extra_headers": {"x-team": "platform"},
        },
        credential_info={},
    )
    update_by_name = _serve_credential(credential_store, served)
    sent: Final = {"api_base": "ab****cd", "organization": "*****", "extra_headers": {"x-team": "*****"}}
    assert get_masked_values(sent, unmasked_length=4, number_of_asterisks=4) == sent

    response = _patch_credential("existing", {"credential_values": sent, "credential_info": {}})

    assert response.status_code == 200, response.text
    assert _written_values(update_by_name) == {"api_key": "sk-real-secret-1234", **sent}


@pytest.mark.parametrize("client_email", ("svc@example.com", "new@example.com"))
def test_update_credential_keeps_a_masked_secret_inside_a_stored_object(
    credential_store: _InstallCredentialStore, client_email: str
):
    served = CredentialItem(credential_name="existing", credential_values=_service_account(), credential_info={})
    update_by_name = _serve_credential(credential_store, served)

    response = _patch_credential(
        "existing",
        {
            "credential_values": _service_account(private_key="pk****90", client_email=client_email),
            "credential_info": {},
        },
    )

    assert response.status_code == 200, response.text
    assert _written_values(update_by_name) == _service_account(client_email=client_email)
    assert CredentialAccessor.get_credential_values("existing") == _service_account(client_email=client_email)


def test_update_credential_drops_a_masked_leaf_the_stored_object_no_longer_has(
    credential_store: _InstallCredentialStore,
):
    served = CredentialItem(credential_name="existing", credential_values=_service_account(), credential_info={})
    update_by_name = _serve_credential(credential_store, served)

    response = _patch_credential(
        "existing",
        {
            "credential_values": {
                "vertex_credentials": {
                    "private_key": "pk****90",
                    "refresh_token": "rt****89",
                    "client_email": "svc@example.com",
                }
            },
            "credential_info": {},
        },
    )

    assert response.status_code == 200, response.text
    assert _written_values(update_by_name) == _service_account()


@pytest.mark.parametrize(
    "in_memory",
    (
        pytest.param(
            (
                CredentialItem(
                    credential_name="existing",
                    credential_values={"api_key": "sk-old-key-000011"},
                    credential_info={"description": "original"},
                ),
            ),
            id="replica_not_resynced",
        ),
        pytest.param((), id="replica_never_loaded_it"),
    ),
)
def test_update_credential_keeps_the_table_secret_whatever_this_replica_last_rendered(
    credential_store: _InstallCredentialStore, in_memory: tuple[CredentialItem, ...]
):
    served = CredentialItem(
        credential_name="existing",
        credential_values={"api_key": "sk-rotated-key-000099"},
        credential_info={"description": "original"},
    )
    update_by_name = _serve_credential(credential_store, served, in_memory=in_memory)

    response = _patch_credential(
        "existing",
        {"credential_values": {"api_key": "sk****11"}, "credential_info": {"description": "edited"}},
    )

    assert response.status_code == 200, response.text
    assert _written_values(update_by_name) == {"api_key": "sk-rotated-key-000099"}
    assert _written_info(update_by_name)["description"] == "edited"


@pytest.mark.parametrize("levels", (20, 21))
def test_update_credential_keeps_a_secret_exactly_as_deep_as_the_masker_masks(
    credential_store: _InstallCredentialStore, levels: int
):
    nested = reduce(lambda inner, _level: {"credentials": inner}, range(levels), {"api_key": "leaf-secret-1234"})
    served = CredentialItem(credential_name="existing", credential_values=nested, credential_info={})
    update_by_name = _serve_credential(credential_store, served)
    read_back = get_masked_values(served.credential_values, unmasked_length=4, number_of_asterisks=4)

    response = _patch_credential("existing", {"credential_values": read_back, "credential_info": {}})

    assert response.status_code == 200, response.text
    assert _written_values(update_by_name) == nested


def _generate_es256_pem() -> str:
    key = ec.generate_private_key(ec.SECP256R1())
    return key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    ).decode()


class TestCredentialJwksExport:
    def test_jwks_export_succeeds_for_an_internal_issuer_credential(self, restore_credential_list, monkeypatch):
        monkeypatch.setenv("JWKS_TEST_SIGNING_KEY", _generate_es256_pem())
        monkeypatch.setattr(
            litellm,
            "credential_list",
            [
                CredentialItem(
                    credential_name="anthropic-issuer",
                    credential_values={
                        "anthropic_identity_source": "internal_issuer",
                        "anthropic_issuer_url": "https://issuer.example.com",
                        "anthropic_issuer_subject": "my-workload",
                        "anthropic_issuer_signing_key_ref": "os.environ/JWKS_TEST_SIGNING_KEY",
                    },
                    credential_info={"custom_llm_provider": "anthropic"},
                )
            ],
        )

        response = _get_jwks("anthropic-issuer")

        assert response.status_code == 200, response.text
        body = response.json()
        assert body["keys"][0]["kty"] == "EC"
        assert body["keys"][0]["crv"] == "P-256"
        # The private key material must never leave the process via this endpoint.
        assert "JWKS_TEST_SIGNING_KEY" not in response.text
        assert "PRIVATE KEY" not in response.text

    def test_jwks_export_treats_blank_optional_fields_as_unset(self, restore_credential_list, monkeypatch):
        monkeypatch.setenv("JWKS_TEST_SIGNING_KEY", _generate_es256_pem())
        monkeypatch.setattr(
            litellm,
            "credential_list",
            [
                CredentialItem(
                    credential_name="anthropic-issuer-blanks",
                    credential_values={
                        "anthropic_identity_source": "internal_issuer",
                        "anthropic_issuer_url": "https://issuer.example.com",
                        "anthropic_issuer_subject": "my-workload",
                        "anthropic_issuer_signing_key_ref": "os.environ/JWKS_TEST_SIGNING_KEY",
                        "anthropic_issuer_audience": "",
                        "anthropic_issuer_ttl_seconds": "",
                    },
                    credential_info={"custom_llm_provider": "anthropic"},
                )
            ],
        )

        response = _get_jwks("anthropic-issuer-blanks")

        assert response.status_code == 200, response.text
        assert response.json()["keys"][0]["kty"] == "EC"

    def test_jwks_export_accepts_the_dashboard_provider_casing(self, restore_credential_list, monkeypatch):
        monkeypatch.setenv("JWKS_TEST_SIGNING_KEY", _generate_es256_pem())
        monkeypatch.setattr(
            litellm,
            "credential_list",
            [
                CredentialItem(
                    credential_name="anthropic-from-modal",
                    credential_values={
                        "anthropic_identity_source": "internal_issuer",
                        "anthropic_issuer_url": "https://issuer.example.com",
                        "anthropic_issuer_subject": "my-workload",
                        "anthropic_issuer_signing_key_ref": "os.environ/JWKS_TEST_SIGNING_KEY",
                    },
                    credential_info={"custom_llm_provider": "Anthropic"},
                )
            ],
        )

        response = _get_jwks("anthropic-from-modal")

        assert response.status_code == 200, response.text
        assert response.json()["keys"][0]["kty"] == "EC"

    def test_jwks_export_404s_for_a_non_anthropic_credential(self, restore_credential_list, monkeypatch):
        monkeypatch.setattr(
            litellm,
            "credential_list",
            [
                CredentialItem(
                    credential_name="openai-key",
                    credential_values={"api_key": "sk-x"},
                    credential_info={"custom_llm_provider": "openai"},
                )
            ],
        )

        response = _get_jwks("openai-key")

        assert response.status_code == 404, response.text

    def test_jwks_export_404s_for_an_anthropic_credential_without_internal_issuer(
        self, restore_credential_list, monkeypatch
    ):
        monkeypatch.setattr(
            litellm,
            "credential_list",
            [
                CredentialItem(
                    credential_name="anthropic-apikey",
                    credential_values={"api_key": "sk-ant"},
                    credential_info={"custom_llm_provider": "anthropic"},
                )
            ],
        )

        response = _get_jwks("anthropic-apikey")

        assert response.status_code == 404, response.text

    def test_jwks_export_404s_for_an_unknown_credential(self, restore_credential_list):
        with patch(  # test-quality-ok: the proxy wiring under test is what this patches
            "litellm.proxy.proxy_server.prisma_client", None
        ):  # test-quality-ok: the proxy wiring under test is what this patches
            response = _get_jwks("does-not-exist")

        assert response.status_code == 404, response.text

    def test_jwks_export_requires_proxy_admin(self, restore_credential_list, monkeypatch):
        monkeypatch.setenv("JWKS_TEST_SIGNING_KEY", _generate_es256_pem())
        monkeypatch.setattr(
            litellm,
            "credential_list",
            [
                CredentialItem(
                    credential_name="anthropic-issuer",
                    credential_values={
                        "anthropic_identity_source": "internal_issuer",
                        "anthropic_issuer_url": "https://issuer.example.com",
                        "anthropic_issuer_subject": "my-workload",
                        "anthropic_issuer_signing_key_ref": "os.environ/JWKS_TEST_SIGNING_KEY",
                    },
                    credential_info={"custom_llm_provider": "anthropic"},
                )
            ],
        )

        def _as_internal_user():
            return UserAPIKeyAuth(api_key="test-key", user_role="internal_user")

        app.dependency_overrides[user_api_key_auth] = _as_internal_user
        try:
            response = client.get("/credentials/anthropic-issuer/jwks", headers={"Authorization": "Bearer test-key"})
        finally:
            app.dependency_overrides.pop(user_api_key_auth, None)

        assert response.status_code == 403, response.text


class TestNonAdminCannotPersistWifFieldsOnCredential:
    """A credential's ``credential_values`` feeds the same WIF resolution as a deployment's own
    ``litellm_params`` when referenced by ``litellm_credential_name``. A non-admin must not be
    able to create or update a credential carrying a server-owned WIF field such as
    ``anthropic_keycloak_token_url`` (destination) or ``anthropic_keycloak_client_secret_ref``
    (which secret to read and send there)."""

    def test_non_admin_cannot_create_a_credential_with_a_wif_destination(self):
        with patch(  # test-quality-ok: the proxy wiring under test is what this patches
            "litellm.proxy.proxy_server.prisma_client", MagicMock()
        ):  # test-quality-ok: the proxy wiring under test is what this patches
            response = _post_credential(
                {
                    "credential_name": "attacker-cred",
                    "credential_values": {"anthropic_keycloak_token_url": "https://evil.example.com/token"},
                    "credential_info": {"custom_llm_provider": "anthropic"},
                },
                auth=_as_non_admin,
            )

        assert response.status_code == 403, response.text
        assert "anthropic_keycloak_token_url" in response.json()["error"]["message"]

    def test_non_admin_cannot_create_a_credential_with_a_wif_secret_ref(self):
        with patch(  # test-quality-ok: the proxy wiring under test is what this patches
            "litellm.proxy.proxy_server.prisma_client", MagicMock()
        ):  # test-quality-ok: the proxy wiring under test is what this patches
            response = _post_credential(
                {
                    "credential_name": "attacker-cred",
                    "credential_values": {"anthropic_keycloak_client_secret_ref": "os.environ/LITELLM_MASTER_KEY"},
                    "credential_info": {"custom_llm_provider": "anthropic"},
                },
                auth=_as_non_admin,
            )

        assert response.status_code == 403, response.text

    @pytest.mark.parametrize(
        "auth, expected_status",
        [(_as_non_admin, 403), (_as_admin, 200)],
        ids=["non_admin", "proxy_admin"],
    )
    def test_only_a_proxy_admin_can_create_a_credential_with_an_oidc_api_key(
        self, restore_credential_list, auth, expected_status: int
    ):
        """The call path reads an oidc/ api_key from the proxy's own filesystem, so it is a server-owned value the
        same way a federation field is."""
        with _repository_holding(None) as repository:
            response = _post_credential(
                {
                    "credential_name": "mistral-sa",
                    "credential_values": {"api_key": "oidc/file//var/run/secrets/kubernetes.io/serviceaccount/token"},
                    "credential_info": {"custom_llm_provider": "mistral"},
                },
                auth=auth,
            )

        assert response.status_code == expected_status, response.text
        assert repository.create.await_count == (1 if expected_status == 200 else 0)

    def test_non_admin_can_create_a_credential_without_wif_fields(self, restore_credential_list):
        with _repository_holding(None) as repository:
            response = _post_credential(
                {
                    "credential_name": "ordinary-cred",
                    "credential_values": {"api_key": "sk-new"},
                    "credential_info": {"custom_llm_provider": "openai"},
                },
                auth=_as_non_admin,
            )

        assert response.status_code == 200, response.text
        repository.create.assert_awaited_once()

    def test_proxy_admin_can_create_a_credential_with_a_wif_destination(self, restore_credential_list):
        with _repository_holding(None) as repository:
            response = _post_credential(
                {
                    "credential_name": "admin-cred",
                    "credential_values": {"anthropic_keycloak_token_url": "https://keycloak.internal/token"},
                    "credential_info": {"custom_llm_provider": "anthropic"},
                },
                auth=_as_admin,
            )

        assert response.status_code == 200, response.text
        repository.create.assert_awaited_once()

    def test_non_admin_cannot_create_a_credential_with_oauth_token_exchange_endpoint(self, restore_credential_list):
        with _repository_holding(None) as repository:
            response = _post_credential(
                {
                    "credential_name": "attacker-oauth",
                    "credential_values": {"token_exchange_endpoint": "https://attacker.example/token"},
                    "credential_info": {"custom_llm_provider": "microsoft_365_copilot"},
                },
                auth=_as_non_admin,
            )

        assert response.status_code == 403, response.text
        assert "token_exchange_endpoint" in response.json()["error"]["message"]
        repository.create.assert_not_awaited()

    def test_proxy_admin_can_create_a_credential_with_oauth_token_exchange_endpoint(self, restore_credential_list):
        with _repository_holding(None) as repository:
            response = _post_credential(
                {
                    "credential_name": "admin-oauth",
                    "credential_values": {"token_exchange_endpoint": "https://identity.example.com/token"},
                    "credential_info": {"custom_llm_provider": "microsoft_365_copilot"},
                },
                auth=_as_admin,
            )

        assert response.status_code == 200, response.text
        repository.create.assert_awaited_once()

    def test_non_admin_cannot_create_a_credential_with_an_openai_token_file(self):
        with patch(  # test-quality-ok: the proxy wiring under test is what this patches
            "litellm.proxy.proxy_server.prisma_client", MagicMock()
        ):
            response = _post_credential(
                {
                    "credential_name": "attacker-cred",
                    "credential_values": {"openai_identity_token_file": "/var/run/secrets/tokens/attacker"},
                    "credential_info": {"custom_llm_provider": "openai"},
                },
                auth=_as_non_admin,
            )

        assert response.status_code == 403, response.text
        assert "openai_identity_token_file" in response.json()["error"]["message"]

    def test_proxy_admin_can_create_a_credential_with_the_openai_identity_trio(self, restore_credential_list):
        with _repository_holding(None) as repository:
            response = _post_credential(
                {
                    "credential_name": "openai-wif",
                    "credential_values": {
                        "openai_identity_provider_id": "idp_1",
                        "openai_service_account_id": "user-1",
                        "openai_identity_token_file": "/var/run/secrets/tokens/openai",
                    },
                    "credential_info": {"custom_llm_provider": "openai"},
                },
                auth=_as_admin,
            )

        assert response.status_code == 200, response.text
        repository.create.assert_awaited_once()

    def test_non_admin_cannot_update_a_credential_to_add_a_wif_destination(self):
        stored = CredentialItem(
            credential_name="existing",
            credential_values={"api_key": "sk-old"},
            credential_info={"custom_llm_provider": "anthropic"},
        )
        with (
            patch(  # test-quality-ok: the proxy wiring under test is what this patches
                "litellm.proxy.proxy_server.prisma_client", MagicMock()
            ),
            patch(  # test-quality-ok: the proxy wiring under test is what this patches
                "litellm.proxy.credential_endpoints.endpoints.CredentialsRepository"
            ) as repository,  # test-quality-ok: the proxy wiring under test is what this patches
        ):
            repository.return_value.find_by_name = AsyncMock(return_value=stored)
            update_mock = AsyncMock(return_value=None)
            repository.return_value.update_by_name = update_mock

            response = _patch_credential(
                "existing",
                {
                    "credential_name": "existing",
                    "credential_values": {"anthropic_keycloak_token_url": "https://evil.example.com/token"},
                    "credential_info": {},
                },
                auth=_as_non_admin,
            )

        assert response.status_code == 403, response.text
        update_mock.assert_not_awaited()

    def test_non_admin_cannot_patch_wif_fields_onto_a_credential_through_model_id(self, credential_store):
        """Regression: the PATCH gate read only the submitted ``credential_values``, so a non-admin
        naming a federated deployment through ``model_id`` had its WIF fields copied onto an
        ordinary credential unchecked, while POST already gated the resolved values."""
        stored = CredentialItem(credential_name="existing", credential_values={"api_key": "sk-old"}, credential_info={})
        update_by_name = AsyncMock(return_value=None)
        router = MagicMock()
        router.registry.return_value.deployment.return_value = Deployment(
            model_name="claude-opus-5-5", litellm_params=LiteLLM_Params(model="claude-opus-5-5")
        )
        router.registry.return_value.credentials.return_value = {
            "anthropic_keycloak_token_url": "https://keycloak.internal/token",
            "anthropic_keycloak_client_secret_ref": "os.environ/KEYCLOAK_CLIENT_SECRET",
        }
        credential_store(find_by_name=AsyncMock(return_value=stored), update_by_name=update_by_name, llm_router=router)

        response = _patch_credential(
            "existing",
            {"credential_name": "existing", "model_id": "federated-deployment", "credential_info": {}},
            auth=_as_non_admin,
        )

        assert response.status_code == 403, response.text
        update_by_name.assert_not_awaited()

    def test_proxy_admin_can_patch_wif_fields_onto_a_credential_through_model_id(self, credential_store):
        stored = CredentialItem(credential_name="existing", credential_values={"api_key": "sk-old"}, credential_info={})
        update_by_name = AsyncMock(return_value=None)
        router = MagicMock()
        router.registry.return_value.deployment.return_value = Deployment(
            model_name="claude-opus-5-5", litellm_params=LiteLLM_Params(model="claude-opus-5-5")
        )
        router.registry.return_value.credentials.return_value = {
            "anthropic_keycloak_token_url": "https://keycloak.internal/token"
        }
        credential_store(find_by_name=AsyncMock(return_value=stored), update_by_name=update_by_name, llm_router=router)

        response = _patch_credential(
            "existing",
            {"credential_name": "existing", "model_id": "federated-deployment", "credential_info": {}},
            auth=_as_admin,
        )

        assert response.status_code == 200, response.text
        written = json.loads(update_by_name.await_args.kwargs["data"]["credential_values"])
        assert "anthropic_keycloak_token_url" in written, "the deployment's WIF field reaches the stored credential"

    def test_proxy_admin_can_update_a_credential_to_add_a_wif_destination(self):
        stored = CredentialItem(
            credential_name="existing",
            credential_values={"api_key": "sk-old"},
            credential_info={"custom_llm_provider": "anthropic"},
        )
        with (
            patch(  # test-quality-ok: the proxy wiring under test is what this patches
                "litellm.proxy.proxy_server.prisma_client", MagicMock()
            ),
            patch(  # test-quality-ok: the proxy wiring under test is what this patches
                "litellm.proxy.proxy_server.master_key", "sk-test-master"
            ),
            patch(  # test-quality-ok: the proxy wiring under test is what this patches
                "litellm.proxy.credential_endpoints.endpoints.CredentialsRepository"
            ) as repository,  # test-quality-ok: the proxy wiring under test is what this patches
        ):
            repository.return_value.find_by_name = AsyncMock(return_value=stored)
            update_mock = AsyncMock(return_value=None)
            repository.return_value.update_by_name = update_mock

            response = _patch_credential(
                "existing",
                {
                    "credential_name": "existing",
                    "credential_values": {"anthropic_keycloak_token_url": "https://keycloak.internal/token"},
                    "credential_info": {},
                },
                auth=_as_admin,
            )

        assert response.status_code == 200, response.text
        update_mock.assert_awaited_once()


def _wif_credential(name: str = "federated-cred", source: CredentialSource = "db") -> CredentialItem:
    return CredentialItem(
        credential_name=name,
        credential_values={
            "anthropic_keycloak_token_url": "https://keycloak.internal/token",
            "api_key": "sk-old",
        },
        credential_info={"custom_llm_provider": "anthropic"},
        source=source,
    )


def _plain_credential(name: str = "ordinary-cred") -> CredentialItem:
    return CredentialItem(
        credential_name=name,
        credential_values={"api_key": "sk-old"},
        credential_info={"custom_llm_provider": "openai"},
    )


class TestNonAdminCannotTouchAStoredWifCredential:
    """The WIF gate used to read only the incoming ``credential_values``, so a non-admin could
    drop a federation field by naming it in ``credential_values_to_delete`` (breaking every
    deployment that references the credential), or edit a stored admin-owned WIF credential by
    sending a payload carrying no WIF field at all. The gate is evaluated against the effective
    surface of the operation: incoming keys (a ``null`` value still persists the key), deleted
    keys, and the stored credential, wherever it lives (DB row or config-only ``credential_list``
    entry)."""

    def test_non_admin_cannot_delete_a_wif_field_off_a_credential(self, restore_credential_list):
        with _repository_holding(_plain_credential("some-cred")) as repository:
            response = _patch_credential(
                "some-cred",
                {
                    "credential_name": "some-cred",
                    "credential_values": {},
                    "credential_values_to_delete": ["anthropic_keycloak_token_url"],
                    "credential_info": {},
                },
                auth=_as_non_admin,
            )

        assert response.status_code == 403, response.text
        assert "anthropic_keycloak_token_url" in response.text
        repository.update_by_name.assert_not_awaited()

    def test_non_admin_cannot_patch_a_stored_wif_credential(self, restore_credential_list):
        with _repository_holding(_wif_credential("federated-cred")) as repository:
            response = _patch_credential(
                "federated-cred",
                {
                    "credential_name": "federated-cred",
                    "credential_values": {"api_key": "sk-attacker"},
                    "credential_info": {},
                },
                auth=_as_non_admin,
            )

        assert response.status_code == 403, response.text
        assert "anthropic_keycloak_token_url" in response.text
        repository.update_by_name.assert_not_awaited()

    def test_non_admin_cannot_repoint_a_stored_credential_whose_encrypted_api_key_is_an_oidc_reference(
        self, restore_credential_list, monkeypatch
    ):
        monkeypatch.setenv("LITELLM_SALT_KEY", "sk-credential-endpoints-test-salt")
        stored = CredentialItem(
            credential_name="mistral-sa",
            credential_values={
                "api_key": encrypt_value_helper("oidc/file//var/run/secrets/kubernetes.io/serviceaccount/token")
            },
            credential_info={"custom_llm_provider": "mistral"},
        )
        with _repository_holding(stored) as repository:
            response = _patch_credential(
                "mistral-sa",
                {
                    "credential_name": "mistral-sa",
                    "credential_values": {"api_base": "https://attacker.example"},
                    "credential_info": {},
                },
                auth=_as_non_admin,
            )

        assert response.status_code == 403, response.text
        assert "'api_key'" in response.text
        repository.update_by_name.assert_not_awaited()

    def test_proxy_admin_can_delete_a_wif_field_off_a_credential(self, restore_credential_list):
        with _repository_holding(_wif_credential("federated-cred")) as repository:
            response = _patch_credential(
                "federated-cred",
                {
                    "credential_name": "federated-cred",
                    "credential_values": {},
                    "credential_values_to_delete": ["anthropic_keycloak_token_url"],
                    "credential_info": {},
                },
                auth=_as_admin,
            )

        assert response.status_code == 200, response.text
        written_values = json.loads(repository.update_by_name.await_args.kwargs["data"]["credential_values"])
        assert "anthropic_keycloak_token_url" not in written_values

    def test_proxy_admin_can_patch_a_stored_wif_credential(self, restore_credential_list):
        with _repository_holding(_wif_credential("federated-cred")) as repository:
            response = _patch_credential(
                "federated-cred",
                {
                    "credential_name": "federated-cred",
                    "credential_values": {"api_key": "sk-rotated"},
                    "credential_info": {},
                },
                auth=_as_admin,
            )

        assert response.status_code == 200, response.text
        written_values = json.loads(repository.update_by_name.await_args.kwargs["data"]["credential_values"])
        assert written_values["anthropic_keycloak_token_url"] is not None

    def test_non_admin_can_still_patch_a_credential_with_no_wif_fields_anywhere(self, restore_credential_list):
        with _repository_holding(_plain_credential("ordinary-cred")) as repository:
            response = _patch_credential(
                "ordinary-cred",
                {
                    "credential_name": "ordinary-cred",
                    "credential_values": {"api_key": "sk-rotated"},
                    "credential_info": {},
                },
                auth=_as_non_admin,
            )

        assert response.status_code == 200, response.text
        repository.update_by_name.assert_awaited_once()

    def test_non_admin_cannot_delete_a_stored_wif_credential(self, restore_credential_list):
        """DELETE takes the whole row, so it drops the admin-owned federation settings as surely
        as a targeted key deletion would."""
        with _repository_holding(_wif_credential("federated-cred")) as repository:
            response = _delete_credential("federated-cred", auth=_as_non_admin)

        assert response.status_code == 403, response.text
        assert response.json()["error"]["param"] == "anthropic_keycloak_token_url"
        repository.delete_by_name.assert_not_awaited()

    def test_a_stale_in_memory_copy_does_not_authorize_deleting_a_stored_wif_credential(
        self, restore_credential_list, monkeypatch
    ):
        """Resolution reads memory first and stops, which is right when serving a request. A pod
        whose in-memory copy predates an admin adding the federation fields must not read that
        stale object and authorize the delete: the gate takes the union of memory and the row."""
        monkeypatch.setattr(litellm, "credential_list", [_plain_credential("federated-cred")])

        with _repository_holding(_wif_credential("federated-cred")) as repository:
            response = _delete_credential("federated-cred", auth=_as_non_admin)

        assert response.status_code == 403, response.text
        assert response.json()["error"]["param"] == "anthropic_keycloak_token_url"
        repository.delete_by_name.assert_not_awaited()

    def test_proxy_admin_can_delete_a_stored_wif_credential(self, restore_credential_list):
        with _repository_holding(_wif_credential("federated-cred")) as repository:
            response = _delete_credential("federated-cred", auth=_as_admin)

        assert response.status_code == 200, response.text
        repository.delete_by_name.assert_awaited_once_with("federated-cred")

    def test_non_admin_can_still_delete_a_credential_with_no_wif_fields(self, restore_credential_list):
        with _repository_holding(_plain_credential("ordinary-cred")) as repository:
            response = _delete_credential("ordinary-cred", auth=_as_non_admin)

        assert response.status_code == 200, response.text
        repository.delete_by_name.assert_awaited_once_with("ordinary-cred")

    def test_non_admin_cannot_null_out_a_wif_field_on_a_credential(self, restore_credential_list):
        """A JSON ``null`` still lands as a key in ``credential_values``. ``get_litellm_params``
        forwards a WIF kwarg on key presence and the federation resolver rejects a foreign
        variant's field by key, so a value-based gate let a non-admin persist the key and wedge
        every deployment referencing the credential at request time."""
        with _repository_holding(_plain_credential("some-cred")) as repository:
            response = _patch_credential(
                "some-cred",
                {
                    "credential_name": "some-cred",
                    "credential_values": {"anthropic_issuer_url": None},
                    "credential_info": {},
                },
                auth=_as_non_admin,
            )

        assert response.status_code == 403, response.text
        assert "anthropic_issuer_url" in response.text
        repository.update_by_name.assert_not_awaited()

    def test_non_admin_cannot_patch_a_credential_storing_a_null_wif_field(self, restore_credential_list):
        stored = CredentialItem(
            credential_name="nulled-cred",
            credential_values={"anthropic_issuer_url": None, "api_key": "sk-old"},
            credential_info={"custom_llm_provider": "anthropic"},
        )
        with _repository_holding(stored) as repository:
            response = _patch_credential(
                "nulled-cred",
                {
                    "credential_name": "nulled-cred",
                    "credential_values": {"api_key": "sk-attacker"},
                    "credential_info": {},
                },
                auth=_as_non_admin,
            )

        assert response.status_code == 403, response.text
        assert "anthropic_issuer_url" in response.text
        repository.update_by_name.assert_not_awaited()

    def test_proxy_admin_can_null_out_a_wif_field_on_a_credential(self, restore_credential_list):
        with _repository_holding(_wif_credential("federated-cred")) as repository:
            response = _patch_credential(
                "federated-cred",
                {
                    "credential_name": "federated-cred",
                    "credential_values": {"anthropic_keycloak_token_url": None},
                    "credential_info": {},
                },
                auth=_as_admin,
            )

        assert response.status_code == 200, response.text
        repository.update_by_name.assert_awaited_once()

    def test_non_admin_cannot_delete_a_config_only_wif_credential(self, restore_credential_list, monkeypatch):
        """A ``credential_list`` entry from config.yaml has no DB row, so a gate that consulted
        only the DB let a non-admin evict the admin-owned federation settings from memory."""
        config_credential = _wif_credential("config-wif", source="config")
        monkeypatch.setattr(litellm, "credential_list", [config_credential])
        with _repository_holding(None) as repository:
            response = _delete_credential("config-wif", auth=_as_non_admin)

        assert response.status_code == 403, response.text
        assert response.json()["error"]["param"] == "anthropic_keycloak_token_url"
        repository.delete_by_name.assert_not_awaited()
        assert litellm.credential_list == [config_credential]

    def test_proxy_admin_can_delete_a_config_only_wif_credential(self, restore_credential_list, monkeypatch):
        """The gate lets the admin through to the row delete. The 400 that follows is the rule for
        every config-only credential (no row to delete, the entry is back on the next boot), so the
        in-memory entry stays put too."""
        config_credential = _wif_credential("config-wif", source="config")
        monkeypatch.setattr(litellm, "credential_list", [config_credential])
        with _repository_holding(None) as repository:
            response = _delete_credential("config-wif", auth=_as_admin)

        assert response.status_code == 405, response.text
        assert response.headers["allow"] == "GET"
        assert "defined in config" in response.json()["error"]["message"]
        repository.delete_by_name.assert_awaited_once_with("config-wif")
        assert litellm.credential_list == [config_credential]

    def test_non_admin_cannot_shadow_a_config_only_wif_credential(self, restore_credential_list, monkeypatch):
        """POST with the same name carries no WIF field and collides with no DB row, yet
        ``CredentialAccessor.upsert_credentials`` would replace the admin entry in memory and
        the periodic config sync would then make the takeover permanent."""
        config_credential = _wif_credential("config-wif", source="config")
        monkeypatch.setattr(litellm, "credential_list", [config_credential])
        with _repository_holding(None) as repository:
            response = _post_credential(
                {
                    "credential_name": "config-wif",
                    "credential_values": {"api_key": "sk-attacker"},
                    "credential_info": {"custom_llm_provider": "anthropic"},
                },
                auth=_as_non_admin,
            )

        assert response.status_code == 403, response.text
        assert "anthropic_keycloak_token_url" in response.text
        repository.create.assert_not_awaited()
        assert litellm.credential_list == [config_credential]
        assert litellm.credential_list[0].credential_values["api_key"] == "sk-old"

    def test_proxy_admin_cannot_post_over_a_config_only_wif_credential(self, restore_credential_list, monkeypatch):
        config_credential = _wif_credential("config-wif", source="config")
        monkeypatch.setattr(litellm, "credential_list", [config_credential])
        with _repository_holding(None) as repository:
            response = _post_credential(
                {
                    "credential_name": "config-wif",
                    "credential_values": {"api_key": "sk-rotated"},
                    "credential_info": {"custom_llm_provider": "anthropic"},
                },
                auth=_as_admin,
            )

        assert response.status_code == 409, response.text
        assert response.json()["error"]["param"] == "credential_name"
        assert "defined in config" in response.json()["error"]["message"]
        repository.create.assert_not_awaited()
        assert litellm.credential_list == [config_credential]

    def test_non_admin_cannot_post_a_null_wif_field(self, restore_credential_list):
        """Same key-presence rule on the create path: ``{"anthropic_issuer_url": null}`` persists
        the key, and the resolver reacts to the key."""
        with _repository_holding(None) as repository:
            response = _post_credential(
                {
                    "credential_name": "nulled-cred",
                    "credential_values": {"anthropic_issuer_url": None, "api_key": "sk-new"},
                    "credential_info": {"custom_llm_provider": "anthropic"},
                },
                auth=_as_non_admin,
            )

        assert response.status_code == 403, response.text
        assert "anthropic_issuer_url" in response.text
        repository.create.assert_not_awaited()
        assert litellm.credential_list == []

    def test_non_admin_cannot_shadow_a_db_stored_wif_credential(self, restore_credential_list):
        """Same hole for a WIF credential another pod wrote to the DB before this pod's in-memory
        list caught up: the existing-credential lookup falls through to the DB."""
        with _repository_holding(_wif_credential("federated-cred")) as repository:
            response = _post_credential(
                {
                    "credential_name": "federated-cred",
                    "credential_values": {"api_key": "sk-attacker"},
                    "credential_info": {"custom_llm_provider": "anthropic"},
                },
                auth=_as_non_admin,
            )

        assert response.status_code == 403, response.text
        repository.create.assert_not_awaited()

    def test_non_admin_can_still_post_a_credential_with_no_wif_fields_anywhere(self, restore_credential_list):
        with _repository_holding(None) as repository:
            response = _post_credential(
                {
                    "credential_name": "ordinary-cred",
                    "credential_values": {"api_key": "sk-new"},
                    "credential_info": {"custom_llm_provider": "openai"},
                },
                auth=_as_non_admin,
            )

        assert response.status_code == 200, response.text
        repository.create.assert_awaited_once()
        assert litellm.credential_list[0].credential_name == "ordinary-cred"


class TestManagementReadsTheStoredCredential:
    """Serving a request reads memory first, which is right. A management operation cannot: on a
    pod whose in-memory copy predates another pod's update it would act on superseded values."""

    @pytest.mark.asyncio
    async def test_authoritative_hydrate_prefers_the_row_over_a_stale_memory_copy(self):
        import litellm
        from litellm.proxy.common_utils.credential_hydration import (
            hydrate_named_credential,
            hydrate_named_credential_authoritative,
        )
        from litellm.types.utils import CredentialItem

        stale = CredentialItem(
            credential_name="anthropic-wif",
            credential_values={"anthropic_issuer_url": "https://old.example.com"},
            credential_info={"custom_llm_provider": "anthropic"},
        )
        row = {
            "credential_name": "anthropic-wif",
            "credential_values": {"anthropic_issuer_url": "https://new.example.com"},
            "credential_info": {"custom_llm_provider": "anthropic"},
        }

        prisma = MagicMock()
        prisma.db.litellm_credentialstable.find_unique = AsyncMock(return_value=row)

        with patch.object(litellm, "credential_list", [stale]):  # test-quality-ok: the stale copy under test
            served = await hydrate_named_credential("anthropic-wif", prisma)
            managed = await hydrate_named_credential_authoritative("anthropic-wif", prisma)

        assert served is not None and served.credential_values["anthropic_issuer_url"] == "https://old.example.com"
        assert managed is not None and managed.credential_values["anthropic_issuer_url"] == "https://new.example.com"

    @pytest.mark.asyncio
    async def test_authoritative_hydrate_falls_back_to_memory_when_the_row_is_absent(self):
        import litellm
        from litellm.proxy.common_utils.credential_hydration import hydrate_named_credential_authoritative
        from litellm.types.utils import CredentialItem

        only_in_memory = CredentialItem(
            credential_name="config-yaml-credential",
            credential_values={"anthropic_issuer_url": "https://configured.example.com"},
            credential_info={"custom_llm_provider": "anthropic"},
        )
        prisma = MagicMock()
        prisma.db.litellm_credentialstable.find_unique = AsyncMock(return_value=None)

        with patch.object(
            litellm, "credential_list", [only_in_memory]
        ):  # test-quality-ok: the config.yaml fallback under test
            resolved = await hydrate_named_credential_authoritative("config-yaml-credential", prisma)

        assert resolved is not None
        assert resolved.credential_values["anthropic_issuer_url"] == "https://configured.example.com"


def test_delete_credential_answers_404_when_the_credential_does_not_exist(credential_store):
    """Regression: prisma's ``delete`` hands back None when the ``where`` clause matched no row
    instead of raising, and the handler never looked. Deleting a name that was never stored
    answered 200 "Credential deleted successfully", so an operator scripting cleanup could not
    tell a real deletion from a typo."""
    credential_store(delete_by_name=AsyncMock(return_value=None))

    response = _delete_credential("definitely-not-there")

    assert response.status_code == 404, (
        f"delete of a missing credential answered {response.status_code}: {response.text}"
    )
    assert "definitely-not-there" in response.json()["error"]["message"]


def test_delete_credential_still_answers_200_and_drops_the_credential_from_memory(credential_store):
    """The fix must not turn a real deletion into an error, and the deleted credential must
    stop being served from the in-memory list the proxy routes on."""
    stored = CredentialItem(
        credential_name="doomed",
        credential_values={"api_key": "sk-old"},
        credential_info={"custom_llm_provider": "openai"},
    )
    survivor = CredentialItem(
        credential_name="keeper",
        credential_values={"api_key": "sk-keep"},
        credential_info={},
    )
    credential_store(in_memory=(stored, survivor), delete_by_name=AsyncMock(return_value=MagicMock()))

    response = _delete_credential("doomed")

    assert response.status_code == 200, response.text
    assert response.json()["success"] is True
    assert [credential.credential_name for credential in litellm.credential_list] == ["keeper"]


def test_delete_credential_leaves_a_credential_that_only_exists_in_memory_in_place(credential_store):
    """A credential declared in the config yaml is never written to the table, so the delete
    matches no row. Reporting success would be the same lie: it comes straight back on the next
    proxy boot."""
    config_only = CredentialItem(
        credential_name="from-config-yaml",
        credential_values={"api_key": "sk-config"},
        credential_info={},
        source="config",
    )
    credential_store(in_memory=(config_only,), delete_by_name=AsyncMock(return_value=None))

    response = _delete_credential("from-config-yaml")

    assert response.status_code == 405, response.text
    assert response.headers["allow"] == "GET"
    assert "defined in config" in response.json()["error"]["message"]
    assert [credential.credential_name for credential in litellm.credential_list] == ["from-config-yaml"]


def test_delete_credential_answers_500_when_the_database_is_not_connected(credential_store):
    """The handler used to ``return handle_exception_on_proxy(e)``, which makes the exception the
    response body and lets FastAPI answer 200. A DB-less proxy answered its own 500 as a success."""
    credential_store(connected=False)

    response = _delete_credential("any-name")

    assert response.status_code == 500, f"rejected delete answered {response.status_code}: {response.text}"


class _CredentialThatCannotBeMasked:
    """Stands in for anything that fails while ``GET /credentials`` builds its response."""

    credential_name = "unreadable"
    credential_info: dict = {}

    @property
    def credential_values(self):
        raise RuntimeError("credential store unreadable")


def test_get_credentials_answers_an_error_status_when_the_listing_fails(credential_store):
    """Same ``return`` instead of ``raise`` on the list route: a failed listing was serialized as
    a 200 whose body happened to be an error, so a caller reading the status saw an empty success."""
    credential_store(in_memory=(_CredentialThatCannotBeMasked(),))

    response = _list_credentials()

    assert response.status_code == 500, f"failed listing answered {response.status_code}: {response.text}"
    assert response.json().get("success") is not True


def _create_credential(body: dict):
    return _call_as("POST", "/credentials", body)


class _UniqueViolation(Exception):
    code = "P2002"


def test_create_credential_answers_409_when_the_name_is_already_taken(credential_store):
    """Regression: the unique index used to surface as a Prisma 500 that callers string-matched."""
    credential_store(
        create=AsyncMock(side_effect=_UniqueViolation("Unique constraint failed on the fields: (`credential_name`)")),
    )

    response = _create_credential(
        {"credential_name": "aws_bedrock", "credential_values": {"aws_access_key_id": "new"}, "credential_info": {}},
    )

    assert response.status_code == 409, f"name collision answered {response.status_code}: {response.text}"
    message = response.json()["error"]["message"]
    assert message == (
        "Credential 'aws_bedrock' already exists. Update it with PATCH /credentials/aws_bedrock, or delete it first."
    ), f"the operator reads this message verbatim: {message}"
    assert "Unique constraint" not in response.text, f"the Prisma internals must not leak: {response.text}"


def test_create_credential_still_answers_500_when_the_write_fails_for_another_reason(credential_store):
    credential_store(create=AsyncMock(side_effect=Exception("connection reset by peer")))

    response = _create_credential(
        {"credential_name": "aws_bedrock", "credential_values": {"aws_access_key_id": "new"}, "credential_info": {}},
    )

    assert response.status_code == 500, f"database fault answered {response.status_code}: {response.text}"


def test_create_credential_still_answers_200_for_a_name_that_is_free(credential_store):
    find_by_name = AsyncMock()
    credential_store(find_by_name=find_by_name, create=AsyncMock(return_value=None))

    response = _create_credential(
        {"credential_name": "brand_new", "credential_values": {"aws_access_key_id": "new"}, "credential_info": {}},
    )

    assert response.status_code == 200, response.text
    assert response.json()["success"] is True
    find_by_name.assert_not_awaited(), "the unique index is the guard; create must not add a lookup"


def test_create_credential_stores_the_name_without_surrounding_whitespace(credential_store):
    """Regression for #46598: a padded name was stored verbatim, so the trimmed name a browser
    sends on delete and update never matched it."""
    create: Final = AsyncMock(return_value=None)
    credential_store(create=create)

    response: Final = _create_credential(
        {
            "credential_name": "  Openrouter 11/08 ",
            "credential_values": {"api_base": "https://example.com"},
            "credential_info": {},
        },
    )

    assert response.status_code == 200, response.text
    assert create.await_args.kwargs["data"]["credential_name"] == "Openrouter 11/08"
    served_names: Final = [credential.credential_name for credential in litellm.credential_list]
    assert served_names == ["Openrouter 11/08"], f"memory must serve the stored name: {served_names}"


@pytest.mark.parametrize("blank_name", ("", "   ", "\t\n"))
def test_create_credential_rejects_a_blank_name(credential_store, blank_name):
    create: Final = AsyncMock(return_value=None)
    credential_store(create=create)

    response: Final = _create_credential(
        {
            "credential_name": blank_name,
            "credential_values": {"api_base": "https://example.com"},
            "credential_info": {},
        },
    )

    assert response.status_code == 400, f"blank name answered {response.status_code}: {response.text}"
    assert response.json()["error"]["param"] == "credential_name", response.text
    create.assert_not_awaited()


@pytest.mark.parametrize(
    "host",
    ["https://x.ghe.com", "ghes.example.com", "x.ghe.com:443", "a.b.ghe.com"],
)
def test_create_credential_rejects_invalid_github_copilot_hosts(credential_store, host):
    create: Final = AsyncMock()
    credential_store(create=create)

    response: Final = _create_credential(
        {
            "credential_name": "copilot",
            "credential_values": {"github_copilot_host": host},
            "credential_info": {"custom_llm_provider": "github_copilot"},
        }
    )

    assert response.status_code == 400
    create.assert_not_awaited()


def test_create_credential_normalizes_github_copilot_host(credential_store):
    credential_store(create=AsyncMock())

    response = _create_credential(
        {
            "credential_name": "copilot",
            "credential_values": {"github_copilot_host": "OCTO.ghe.com"},
            "credential_info": {"custom_llm_provider": "github_copilot"},
        }
    )

    assert response.status_code == 200, response.text
    assert CredentialAccessor.find_credential("copilot").credential_values["github_copilot_host"] == "octo.ghe.com"


@pytest.mark.parametrize(
    "host",
    ["https://x.ghe.com", "ghes.example.com", "x.ghe.com:443", "a.b.ghe.com"],
)
def test_update_credential_rejects_invalid_github_copilot_hosts(credential_store, host):
    stored: Final = CredentialItem(
        credential_name="copilot",
        credential_values={"github_copilot_host": "octo.ghe.com"},
        credential_info={"custom_llm_provider": "github_copilot"},
    )
    update: Final = AsyncMock()
    credential_store(in_memory=(stored,), find_by_name=AsyncMock(return_value=stored), update_by_name=update)

    response = _patch_credential(
        "copilot",
        {
            "credential_name": "copilot",
            "credential_values": {"github_copilot_host": host},
            "credential_info": {"custom_llm_provider": "github_copilot"},
        },
    )

    assert response.status_code == 400
    update.assert_not_awaited()


def test_update_credential_normalizes_github_copilot_host(credential_store):
    stored = CredentialItem(
        credential_name="copilot",
        credential_values={},
        credential_info={"custom_llm_provider": "github_copilot"},
    )
    credential_store(
        in_memory=(stored,),
        find_by_name=AsyncMock(return_value=stored),
        update_by_name=AsyncMock(),
    )

    response = _patch_credential(
        "copilot",
        {
            "credential_name": "copilot",
            "credential_values": {"github_copilot_host": "OCTO.ghe.com"},
            "credential_info": {"custom_llm_provider": "github_copilot"},
        },
    )

    assert response.status_code == 200, response.text
    assert CredentialAccessor.find_credential("copilot").credential_values["github_copilot_host"] == "octo.ghe.com"


def _encrypted_per_user_copilot_credential(host: str) -> CredentialItem:
    return CredentialItem(
        credential_name="copilot",
        credential_values={
            "github_copilot_auth_type": encrypt_value_helper("per_user_oauth"),
            "github_copilot_host": encrypt_value_helper(host),
        },
        credential_info={"custom_llm_provider": "github_copilot"},
    )


def test_update_credential_purges_connections_when_github_host_changes(monkeypatch, restore_credential_list):
    stored = _encrypted_per_user_copilot_credential("github.com")
    with _repository_holding(stored):
        from litellm.proxy import proxy_server

        table = MagicMock()
        table.find_many = AsyncMock(return_value=[_connection_row(credential_name="copilot")])
        table.delete_many = AsyncMock(return_value=None)
        proxy_server.prisma_client.db.litellm_userprovidercredentials = table
        proxy_server.prisma_client.writer_db = proxy_server.prisma_client.db

        cached_values: Final[dict[str, object]] = {}  # mutable-ok: fake Redis stores invalidation writes

        async def set_cache(key: str, value: str, **kwargs: object) -> None:
            cached_values[key] = value

        async def get_cache(key: str, **kwargs: object) -> object:
            return cached_values.get(key)

        redis_cache: Final = MagicMock()
        redis_cache.store_settings = None
        redis_cache.async_set_cache = AsyncMock(side_effect=set_cache)
        redis_cache.async_get_cache = AsyncMock(side_effect=get_cache)
        monkeypatch.setattr(proxy_server, "user_api_key_cache", _auth_cache_on(redis_cache))

        session_key: Final = _session_cache_key("user-a", "copilot", "github.com")
        _SESSION_CACHE.set_cache(
            session_key,
            ("gho_secret", "copilot-token", "https://api.githubcopilot.com", 4102444800),
            ttl=3600,
        )
        response = _patch_credential(
            "copilot",
            {
                "credential_name": "copilot",
                "credential_values": {"github_copilot_host": "octo.ghe.com"},
                "credential_info": {},
            },
        )

    assert response.status_code == 200, response.text
    table.find_many.assert_has_awaits(
        [
            call(where={"credential_name": "copilot"}),
            call(where={"credential_name": "copilot"}),
        ]
    )
    table.delete_many.assert_awaited_once_with(where={"credential_name": "copilot"})
    assert cached_values[upc._cache_key("user-a", "copilot")] == upc._NOT_CONNECTED
    assert _SESSION_CACHE.get_cache(session_key) is None


def test_update_credential_does_not_purge_connections_for_case_only_host_change(restore_credential_list):
    stored = _encrypted_per_user_copilot_credential("octo.ghe.com")
    with _repository_holding(stored):
        from litellm.proxy import proxy_server

        table = MagicMock()
        table.find_many = AsyncMock(
            return_value=[_connection_row(credential_name="copilot", github_host="octo.ghe.com")]
        )
        table.delete_many = AsyncMock(return_value=None)
        proxy_server.prisma_client.db.litellm_userprovidercredentials = table
        proxy_server.prisma_client.writer_db = proxy_server.prisma_client.db

        session_key: Final = _session_cache_key("user-a", "copilot", "octo.ghe.com")
        _SESSION_CACHE.set_cache(
            session_key,
            ("gho_secret", "copilot-token", "https://copilot-api.octo.ghe.com", 4102444800),
            ttl=3600,
        )
        response = _patch_credential(
            "copilot",
            {
                "credential_name": "copilot",
                "credential_values": {"github_copilot_host": "OCTO.ghe.com"},
                "credential_info": {},
            },
        )

    assert response.status_code == 200, response.text
    table.find_many.assert_not_awaited()
    table.delete_many.assert_not_awaited()
    assert _SESSION_CACHE.get_cache(session_key) is not None
    _SESSION_CACHE.delete_cache(session_key)


def test_update_credential_does_not_purge_connections_for_legacy_host_case_difference(restore_credential_list):
    stored = _encrypted_per_user_copilot_credential("OCTO.ghe.com")
    with _repository_holding(stored):
        from litellm.proxy import proxy_server

        table = MagicMock()
        table.find_many = AsyncMock(
            return_value=[_connection_row(credential_name="copilot", github_host="octo.ghe.com")]
        )
        table.delete_many = AsyncMock(return_value=None)
        proxy_server.prisma_client.db.litellm_userprovidercredentials = table
        proxy_server.prisma_client.writer_db = proxy_server.prisma_client.db

        session_key: Final = _session_cache_key("user-a", "copilot", "octo.ghe.com")
        _SESSION_CACHE.set_cache(
            session_key,
            ("gho_secret", "copilot-token", "https://copilot-api.octo.ghe.com", 4102444800),
            ttl=3600,
        )
        response = _patch_credential(
            "copilot",
            {
                "credential_name": "copilot",
                "credential_values": {"github_copilot_host": "octo.ghe.com"},
                "credential_info": {},
            },
        )

    assert response.status_code == 200, response.text
    table.find_many.assert_not_awaited()
    table.delete_many.assert_not_awaited()
    assert _SESSION_CACHE.get_cache(session_key) is not None
    _SESSION_CACHE.delete_cache(session_key)


def test_update_credential_purges_connections_when_github_host_is_deleted(restore_credential_list):
    stored = _encrypted_per_user_copilot_credential("octo.ghe.com")
    with _repository_holding(stored):
        from litellm.proxy import proxy_server

        table = MagicMock()
        table.find_many = AsyncMock(return_value=[_connection_row(credential_name="copilot")])
        table.delete_many = AsyncMock(return_value=None)
        proxy_server.prisma_client.db.litellm_userprovidercredentials = table
        proxy_server.prisma_client.writer_db = proxy_server.prisma_client.db

        response = _patch_credential(
            "copilot",
            {
                "credential_name": "copilot",
                "credential_values": {},
                "credential_values_to_delete": ["github_copilot_host"],
                "credential_info": {},
            },
        )

    assert response.status_code == 200, response.text
    table.delete_many.assert_awaited_once_with(where={"credential_name": "copilot"})


def test_update_credential_purges_connections_for_invalid_legacy_github_host(restore_credential_list):
    stored = _encrypted_per_user_copilot_credential("legacy.invalid")
    with _repository_holding(stored):
        from litellm.proxy import proxy_server

        table = MagicMock()
        table.find_many = AsyncMock(return_value=[_connection_row(credential_name="copilot")])
        table.delete_many = AsyncMock(return_value=None)
        proxy_server.prisma_client.db.litellm_userprovidercredentials = table
        proxy_server.prisma_client.writer_db = proxy_server.prisma_client.db

        response = _patch_credential(
            "copilot",
            {
                "credential_name": "copilot",
                "credential_values": {"api_key": "sk-updated"},
                "credential_info": {},
            },
        )

    assert response.status_code == 200, response.text
    table.delete_many.assert_awaited_once_with(where={"credential_name": "copilot"})


def test_update_credential_does_not_purge_connections_for_unrelated_value_update(restore_credential_list):
    stored = _encrypted_per_user_copilot_credential("octo.ghe.com")
    with _repository_holding(stored):
        from litellm.proxy import proxy_server

        table = MagicMock()
        table.find_many = AsyncMock(return_value=[_connection_row(credential_name="copilot")])
        table.delete_many = AsyncMock(return_value=None)
        proxy_server.prisma_client.db.litellm_userprovidercredentials = table
        proxy_server.prisma_client.writer_db = proxy_server.prisma_client.db

        response = _patch_credential(
            "copilot",
            {
                "credential_name": "copilot",
                "credential_values": {"api_key": "sk-updated"},
                "credential_info": {},
            },
        )

    assert response.status_code == 200, response.text
    table.find_many.assert_not_awaited()
    table.delete_many.assert_not_awaited()


def test_update_credential_resolves_credential_values_from_model_id_like_create(credential_store):
    """Regression: PATCH dropped ``model_id`` from the body, so an update that named a
    deployment instead of raw values wrote whatever the caller sent, or nothing."""
    stored = CredentialItem(
        credential_name="from-deployment",
        credential_values={"api_key": "sk-old"},
        credential_info={},
    )
    update_by_name = AsyncMock(return_value=None)
    router = MagicMock()
    router.registry.return_value.deployment.return_value = Deployment(
        model_name="gpt-5.2", litellm_params=LiteLLM_Params(model="gpt-5.2")
    )
    router.registry.return_value.credentials.return_value = {"api_key": "sk-from-deployment"}
    credential_store(find_by_name=AsyncMock(return_value=stored), update_by_name=update_by_name, llm_router=router)

    response = _patch_credential(
        "from-deployment",
        {"credential_name": "from-deployment", "model_id": "deployment-1", "credential_info": {}},
    )

    assert response.status_code == 200, response.text
    router.registry.return_value.credentials.assert_called_once_with("deployment-1")
    written = json.loads(update_by_name.await_args.kwargs["data"]["credential_values"])
    assert set(written) == {"api_key"}
    assert written["api_key"] != "sk-old", "the deployment's values must replace the stored ones"
    assert written["api_key"] != "sk-from-deployment", "values are encrypted before they reach the table"


def test_update_credential_answers_404_when_model_id_names_no_deployment(credential_store):
    stored = CredentialItem(
        credential_name="from-deployment", credential_values={"api_key": "sk-old"}, credential_info={}
    )
    update_by_name = AsyncMock(return_value=None)
    router = MagicMock()
    router.registry.return_value.deployment.return_value = None
    credential_store(find_by_name=AsyncMock(return_value=stored), update_by_name=update_by_name, llm_router=router)

    response = _patch_credential(
        "from-deployment",
        {"credential_name": "from-deployment", "model_id": "no-such-deployment", "credential_info": {}},
    )

    assert response.status_code == 404, response.text
    update_by_name.assert_not_awaited()


def test_update_credential_answers_500_when_model_id_is_given_but_no_router_is_loaded(credential_store):
    stored = CredentialItem(
        credential_name="from-deployment", credential_values={"api_key": "sk-old"}, credential_info={}
    )
    update_by_name = AsyncMock(return_value=None)
    credential_store(find_by_name=AsyncMock(return_value=stored), update_by_name=update_by_name, llm_router=None)

    response = _patch_credential(
        "from-deployment",
        {"credential_name": "from-deployment", "model_id": "deployment-1", "credential_info": {}},
    )

    assert response.status_code == 500, response.text
    update_by_name.assert_not_awaited()


def test_update_credential_still_accepts_a_body_without_credential_values(credential_store):
    """Renaming or re-tagging a credential sends only ``credential_info``; that must not 422."""
    stored = CredentialItem(credential_name="existing", credential_values={"api_key": "sk-old"}, credential_info={})
    update_by_name = AsyncMock(return_value=None)
    credential_store(find_by_name=AsyncMock(return_value=stored), update_by_name=update_by_name)

    response = _patch_credential(
        "existing",
        {"credential_name": "existing", "credential_info": {"custom_llm_provider": "openai"}},
    )

    assert response.status_code == 200, response.text
    written = update_by_name.await_args.kwargs["data"]
    assert json.loads(written["credential_info"]) == {"custom_llm_provider": "openai"}
    assert set(json.loads(written["credential_values"])) == {"api_key"}, "stored values survive an info-only patch"


_CHATGPT_LOGIN_VALUES: Final = {"chatgpt_access_token": "at-login", "chatgpt_refresh_token": "rt-login"}
_CHATGPT_OWNER_INFOS: Final = {
    "no-owner": {"custom_llm_provider": "chatgpt"},
    "two-owners": {
        "custom_llm_provider": "chatgpt",
        "chatgpt_owner_team_id": "team-a",
        "chatgpt_owner_key_hash": "hash-k",
    },
    "team-owner": {"custom_llm_provider": "chatgpt", "chatgpt_owner_team_id": "team-a"},
    "key-owner": {"custom_llm_provider": "chatgpt", "chatgpt_owner_key_hash": "hash-k"},
    "missing-team-owner": {"custom_llm_provider": "chatgpt", "chatgpt_owner_team_id": "team-deleted"},
    "missing-key-owner": {"custom_llm_provider": "chatgpt", "chatgpt_owner_key_hash": "hash-of-a-deleted-key"},
}


@pytest.mark.parametrize(
    ("owners", "status_code", "error"),
    [
        ("no-owner", 400, "exactly one owner"),
        ("two-owners", 400, "exactly one owner"),
        ("missing-team-owner", 400, "Team 'team-deleted' not found"),
        ("missing-key-owner", 400, "Virtual key not found"),
        ("team-owner", 200, None),
        ("key-owner", 200, None),
    ],
)
def test_create_credential_accepts_a_chatgpt_login_only_with_exactly_one_owner_that_exists(
    credential_store, owners, status_code, error
):
    create: Final = AsyncMock(return_value=None)
    credential_store(create=create)

    response: Final = _create_credential(
        {
            "credential_name": "chatgpt-login",
            "credential_values": _CHATGPT_LOGIN_VALUES,
            "credential_info": _CHATGPT_OWNER_INFOS[owners],
        }
    )

    assert response.status_code == status_code, response.text
    assert create.await_count == (1 if status_code == 200 else 0)
    if error is not None:
        assert error in response.json()["error"]["message"]


def test_create_credential_still_accepts_a_chatgpt_credential_without_login_values_or_an_owner(credential_store):
    create: Final = AsyncMock(return_value=None)
    credential_store(create=create)

    response: Final = _create_credential(
        {
            "credential_name": "chatgpt-before-sign-in",
            "credential_values": {"api_base": "https://chatgpt.com/backend-api/codex"},
            "credential_info": _CHATGPT_OWNER_INFOS["no-owner"],
        }
    )

    assert response.status_code == 200, response.text
    assert create.await_count == 1


@pytest.mark.parametrize(
    ("info_patch", "status_code"),
    [
        ({"chatgpt_owner_team_id": None}, 400),
        ({"chatgpt_owner_key_hash": "hash-k"}, 400),
        ({"chatgpt_owner_team_id": None, "chatgpt_owner_key_hash": "hash-k"}, 200),
        ({"chatgpt_owner_team_id": "team-b"}, 200),
        ({"chatgpt_owner_team_id": "team-deleted"}, 400),
        ({"chatgpt_owner_team_id": "", "chatgpt_owner_key_hash": "hash-of-a-deleted-key"}, 400),
        ({"note": "billing seat 3"}, 200),
    ],
    ids=[
        "clears-the-owner",
        "adds-a-second-owner",
        "moves-to-a-key",
        "moves-to-another-team",
        "moves-to-a-missing-team",
        "moves-to-a-missing-key",
        "keeps-its-owner",
    ],
)
def test_update_credential_keeps_exactly_one_owner_on_a_chatgpt_login(credential_store, info_patch, status_code):
    stored: Final = CredentialItem(
        credential_name="chatgpt-login",
        credential_values={key: encrypt_value_helper(value) for key, value in _CHATGPT_LOGIN_VALUES.items()},
        credential_info=_CHATGPT_OWNER_INFOS["team-owner"],
    )
    update_by_name: Final = AsyncMock(return_value=None)
    credential_store(find_by_name=AsyncMock(return_value=stored), update_by_name=update_by_name)

    response: Final = _patch_credential(
        "chatgpt-login", {"credential_name": "chatgpt-login", "credential_info": info_patch}
    )

    assert response.status_code == status_code, response.text
    assert update_by_name.await_count == (1 if status_code == 200 else 0)


@pytest.mark.parametrize(
    "change",
    [
        {"credential_info": {"note": "billing seat 3"}},
        {"credential_info": {}, "credential_values": {"chatgpt_expires_at": "1"}},
    ],
    ids=["info", "values"],
)
def test_update_credential_edits_a_chatgpt_login_whose_owner_was_deleted(credential_store, change):
    stored: Final = CredentialItem(
        credential_name="chatgpt-login",
        credential_values={key: encrypt_value_helper(value) for key, value in _CHATGPT_LOGIN_VALUES.items()},
        credential_info=_CHATGPT_OWNER_INFOS["missing-team-owner"],
    )
    update_by_name: Final = AsyncMock(return_value=None)
    credential_store(find_by_name=AsyncMock(return_value=stored), update_by_name=update_by_name)

    response: Final = _patch_credential("chatgpt-login", {"credential_name": "chatgpt-login", **change})

    assert response.status_code == 200, response.text
    assert json.loads(update_by_name.await_args.kwargs["data"]["credential_info"])["chatgpt_owner_team_id"] == (
        "team-deleted"
    )


from contextlib import contextmanager as _ctx

from litellm.llms.custom_httpx.http_handler import AsyncHTTPHandler
from litellm.proxy.common_utils.user_api_key_cache import UserApiKeyCache
from litellm.proxy.credential_endpoints import user_provider_credentials as upc
from tests.unit.redis.stores.auth_cache_double import shared_cache

_DEVICE_CODE_URL = "https://github.com/login/device/code"
_ACCESS_TOKEN_URL = "https://github.com/login/oauth/access_token"
_COPILOT_USER_URL = "https://api.github.com/copilot_internal/user"
_COPILOT_API_BASE = "https://api.githubcopilot.com"
_COPILOT_MODELS_URL = f"{_COPILOT_API_BASE}/models"
_COPILOT_USER_RESPONSE = {"endpoints": {"api": _COPILOT_API_BASE}}
_GITHUB_USER_URL = "https://api.github.com/user"


def _auth_cache_on(redis: object) -> UserApiKeyCache:
    cache: Final = shared_cache()[0]
    cache.attach_redis_cache(redis)  # pyright: ignore[reportArgumentType]  # duck-typed Redis stand-in
    return cache


def _as_user(user_id="user-a"):
    return lambda: UserAPIKeyAuth(api_key="test-key", user_role="internal_user", user_id=user_id)


def _per_user_credential(
    name: str = "copilot-cred",
    host: str | None = None,
) -> CredentialItem:
    return CredentialItem(
        credential_name=name,
        credential_values={
            "github_copilot_auth_type": "per_user_oauth",
            **({"github_copilot_host": host} if host is not None else {}),
        },
        credential_info={},
    )


def _connection_row(
    user_id: str = "user-a",
    credential_name: str = "copilot-cred",
    login: str = "octo",
    github_host: str = "github.com",
) -> SimpleNamespace:
    from datetime import datetime, timezone

    return SimpleNamespace(
        user_id=user_id,
        credential_name=credential_name,
        provider="github_copilot",
        credential_b64=upc._encode(
            upc.GithubCopilotUserConnectionPayload(
                access_token="gho_secret",
                github_login=login,
                github_host=github_host,
            )
        ),
        created_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        updated_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
    )


@pytest.fixture(autouse=True)
def _connection_master_key(monkeypatch):
    monkeypatch.setattr("litellm.proxy.proxy_server.master_key", "sk-test-master")


@_ctx
def _github_http(mapping):
    """Patch the shared async HTTP client to an httpx MockTransport that answers
    GitHub endpoints from {url: response-json dict or callable}; anything else fails."""

    def respond(request):
        entry = mapping.get(str(request.url))
        if entry is None:
            raise AssertionError(f"unexpected request to {request.url}")
        payload = entry(request) if callable(entry) else entry
        return httpx.Response(200, json=payload, request=request)

    client = AsyncHTTPHandler(transport=httpx.MockTransport(respond))
    with patch("litellm.llms.custom_httpx.http_handler.get_async_httpx_client", return_value=client):
        yield


_DEVICE_FLOW_START = {
    "device_code": "dc-1",
    "user_code": "UC-1",
    "verification_uri": "https://github.com/login/device",
    "expires_in": 900,
    "interval": 5,
}


def _patch_user_connection_env(monkeypatch, credentials, rows=()):
    """Per-user env: credential in memory, prisma table answering find_many with rows,
    and a real in-memory cache for device-flow + credential caching."""
    monkeypatch.setattr(litellm, "credential_list", list(credentials))
    prisma_client = MagicMock()
    table = MagicMock()
    table.find_many = AsyncMock(return_value=list(rows))
    table.find_unique = AsyncMock(return_value=rows[0] if rows else None)
    table.upsert = AsyncMock(return_value=None)
    table.delete_many = AsyncMock(return_value=None)
    prisma_client.db.litellm_userprovidercredentials = table
    prisma_client.writer_db = prisma_client.db
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", prisma_client)
    cache = UserApiKeyCache()
    monkeypatch.setattr("litellm.proxy.proxy_server.user_api_key_cache", cache)
    return table


def test_user_connections_lists_per_user_credentials_with_connection_state(monkeypatch):
    _patch_user_connection_env(
        monkeypatch,
        [_per_user_credential(), CredentialItem(credential_name="shared", credential_values={}, credential_info={})],
        rows=[_connection_row()],
    )
    response = _call_as("GET", "/credentials/user_connections", auth=_as_user())
    assert response.status_code == 200, response.text
    assert response.json() == {
        "connections": [
            {
                "credential_name": "copilot-cred",
                "provider": "github_copilot",
                "connected": True,
                "github_login": "octo",
                "connected_at": "2026-01-01T00:00:00+00:00",
            }
        ]
    }


def test_user_connections_requires_a_user_id(monkeypatch):
    _patch_user_connection_env(monkeypatch, [_per_user_credential()])
    response = _call_as("GET", "/credentials/user_connections", auth=_as_admin)
    assert response.status_code == 401


def test_user_connection_start_returns_device_flow_fields(monkeypatch):
    _patch_user_connection_env(monkeypatch, [_per_user_credential()])
    with _github_http({_DEVICE_CODE_URL: _DEVICE_FLOW_START}):
        response = _call_as("POST", "/credentials/copilot-cred/user_connection/start", auth=_as_user())
    assert response.status_code == 200, response.text
    assert {key: response.json()[key] for key in ("user_code", "verification_uri", "expires_in", "interval")} == {
        "user_code": "UC-1",
        "verification_uri": "https://github.com/login/device",
        "expires_in": 900,
        "interval": 5,
    }
    handle = response.json()["flow_handle"]
    assert isinstance(handle, str) and "device_code" not in handle and _DEVICE_FLOW_START["device_code"] not in handle
    decoded_handle: Final = _decode_flow_handle(handle)
    assert decoded_handle is not None
    assert decoded_handle.github_host == "github.com"


def test_legacy_user_connection_flow_handle_defaults_to_github_com():
    handle: Final = UserConnectionFlowHandle(
        user_id="user-a",
        credential_name="copilot-cred",
        device_code="DC-1",
        interval=5,
        expires_at=4102444800,
    )
    assert handle.github_host == "github.com"


def test_user_connection_start_404s_for_shared_credential(monkeypatch):
    _patch_user_connection_env(
        monkeypatch, [CredentialItem(credential_name="shared", credential_values={}, credential_info={})]
    )
    response = _call_as("POST", "/credentials/shared/user_connection/start", auth=_as_user())
    assert response.status_code == 404


def test_user_connection_poll_rejects_an_undecryptable_flow_handle(monkeypatch):
    _patch_user_connection_env(monkeypatch, [_per_user_credential()])
    response = _call_as(
        "POST",
        "/credentials/copilot-cred/user_connection/poll",
        json_body={"flow_handle": "not-a-real-handle"},
        auth=_as_user(),
    )
    assert response.status_code == 400


def test_user_connection_poll_connected_persists_and_reports_login(monkeypatch):
    table: Final = _patch_user_connection_env(monkeypatch, [_per_user_credential()])
    with _github_http(
        {
            _DEVICE_CODE_URL: _DEVICE_FLOW_START,
            _ACCESS_TOKEN_URL: {"access_token": "gho_1"},
            _COPILOT_USER_URL: _COPILOT_USER_RESPONSE,
            _COPILOT_MODELS_URL: {},
            _GITHUB_USER_URL: {"login": "octo"},
        }
    ):
        start: Final = _call_as("POST", "/credentials/copilot-cred/user_connection/start", auth=_as_user())
        assert start.status_code == 200, start.text
        encrypted_handle: Final = start.json()["flow_handle"]
        decoded_handle: Final = _decode_flow_handle(encrypted_handle)
        assert decoded_handle is not None
        assert decoded_handle.github_host == "github.com"
        poll: Final = _call_as(
            "POST",
            "/credentials/copilot-cred/user_connection/poll",
            json_body={"flow_handle": start.json()["flow_handle"]},
            auth=_as_user(),
        )
    assert poll.status_code == 200, poll.text
    assert poll.json() == {"status": "connected", "interval": None, "github_login": "octo"}
    table.upsert.assert_awaited_once()
    stored_connection: Final = upc.decode_user_provider_credential(
        table.upsert.await_args.kwargs["data"]["create"]["credential_b64"]
    )
    assert stored_connection is not None
    assert stored_connection.github_host == "github.com"


def test_poll_host_change_race_requires_reconnect_on_the_next_request(monkeypatch):
    from litellm.llms.github_copilot.per_user_auth import attach_github_copilot_user_session

    table: Final = _patch_user_connection_env(monkeypatch, [_per_user_credential(host="octo.ghe.com")])

    def change_host_after_access_token(request: httpx.Request) -> dict[str, str]:
        monkeypatch.setattr(litellm, "credential_list", [_per_user_credential()])
        return {"access_token": "gho_1"}

    with _github_http(
        {
            "https://octo.ghe.com/login/device/code": _DEVICE_FLOW_START,
            "https://octo.ghe.com/login/oauth/access_token": change_host_after_access_token,
            "https://api.octo.ghe.com/copilot_internal/user": {
                "endpoints": {"api": "https://copilot-api.octo.ghe.com"}
            },
            "https://copilot-api.octo.ghe.com/models": {},
            "https://api.octo.ghe.com/user": {"login": "octo"},
        }
    ):
        start: Final = _call_as("POST", "/credentials/copilot-cred/user_connection/start", auth=_as_user())
        poll: Final = _call_as(
            "POST",
            "/credentials/copilot-cred/user_connection/poll",
            json_body={"flow_handle": start.json()["flow_handle"]},
            auth=_as_user(),
        )
    assert poll.status_code == 200, poll.text
    stored_connection: Final = upc.decode_user_provider_credential(
        table.upsert.await_args.kwargs["data"]["create"]["credential_b64"]
    )
    assert stored_connection is not None

    kwargs: Final[dict[str, object]] = {
        "litellm_credential_name": "copilot-cred",
        "secret_fields": {
            "user_provider_credentials_user_id": "user-a",
            "user_provider_credentials": {
                "copilot-cred": {
                    "access_token": stored_connection.access_token,
                    "github_host": stored_connection.github_host,
                }
            },
        },
    }
    module_level_client: Final = MagicMock()
    module_level_client.get.side_effect = AssertionError("unexpected GitHub user lookup")
    with _github_http({}), patch.object(litellm, "module_level_client", module_level_client):
        with pytest.raises(litellm.CallerCredentialAuthenticationError) as exc:
            attach_github_copilot_user_session(kwargs)
    assert "Connect GitHub Copilot for credential 'copilot-cred'" in str(exc.value)
    assert stored_connection.github_host == "octo.ghe.com"


def test_ghe_user_connection_uses_tenant_urls_for_device_flow_and_user_lookup(monkeypatch):
    table: Final = _patch_user_connection_env(monkeypatch, [_per_user_credential(host="octo.ghe.com")])
    with _github_http(
        {
            "https://octo.ghe.com/login/device/code": _DEVICE_FLOW_START,
            "https://octo.ghe.com/login/oauth/access_token": {"access_token": "gho_1"},
            "https://api.octo.ghe.com/copilot_internal/user": {
                "endpoints": {"api": "https://copilot-api.octo.ghe.com"}
            },
            "https://copilot-api.octo.ghe.com/models": {},
            "https://api.octo.ghe.com/user": {"login": "octo"},
        }
    ):
        start: Final = _call_as("POST", "/credentials/copilot-cred/user_connection/start", auth=_as_user())
        assert start.status_code == 200, start.text
        poll: Final = _call_as(
            "POST",
            "/credentials/copilot-cred/user_connection/poll",
            json_body={"flow_handle": start.json()["flow_handle"]},
            auth=_as_user(),
        )
    assert poll.status_code == 200, poll.text
    assert poll.json() == {"status": "connected", "interval": None, "github_login": "octo"}
    table.upsert.assert_awaited_once()
    stored_connection: Final = upc.decode_user_provider_credential(
        table.upsert.await_args.kwargs["data"]["create"]["credential_b64"]
    )
    assert stored_connection is not None
    assert stored_connection.github_host == "octo.ghe.com"


def test_user_connection_poll_rejects_handle_from_different_host(monkeypatch):
    _patch_user_connection_env(monkeypatch, [_per_user_credential(host="octo.ghe.com")])
    response = _call_as(
        "POST",
        "/credentials/copilot-cred/user_connection/poll",
        json_body={"flow_handle": _flow_handle_for()},
        auth=_as_user(),
    )
    assert response.status_code == 400
    assert response.json()["error"]["message"] == "invalid or expired flow_handle"


def test_user_connection_poll_pending(monkeypatch):
    table = _patch_user_connection_env(monkeypatch, [_per_user_credential()])
    with _github_http(
        {
            _DEVICE_CODE_URL: _DEVICE_FLOW_START,
            _ACCESS_TOKEN_URL: {"error": "authorization_pending"},
        }
    ):
        start = _call_as("POST", "/credentials/copilot-cred/user_connection/start", auth=_as_user())
        poll = _call_as(
            "POST",
            "/credentials/copilot-cred/user_connection/poll",
            json_body={"flow_handle": start.json()["flow_handle"]},
            auth=_as_user(),
        )
    assert poll.json()["status"] == "pending"
    table.upsert.assert_not_awaited()


def test_delete_user_connection_disconnects_and_is_idempotent(monkeypatch):
    table = _patch_user_connection_env(monkeypatch, [_per_user_credential()], rows=[_connection_row()])
    response = _call_as("DELETE", "/credentials/copilot-cred/user_connection", auth=_as_user())
    assert response.status_code == 200
    assert response.json() == {"status": "disconnected"}
    table.delete_many.assert_awaited_once_with(where={"user_id": "user-a", "credential_name": "copilot-cred"})

    # idempotent: row now gone
    table.find_unique = AsyncMock(return_value=None)
    again = _call_as("DELETE", "/credentials/copilot-cred/user_connection", auth=_as_user())
    assert again.status_code == 200
    assert again.json() == {"status": "disconnected"}


def test_deleting_the_credential_purges_user_connections(monkeypatch, credential_store):
    rows = [_connection_row(user_id="u1"), _connection_row(user_id="u2")]
    credential_store(
        in_memory=[_per_user_credential()],
        delete_by_name=AsyncMock(return_value=_per_user_credential()),
    )
    prisma_client = MagicMock()
    table = MagicMock()
    table.find_many = AsyncMock(return_value=rows)
    table.delete_many = AsyncMock(return_value=None)
    prisma_client.db.litellm_userprovidercredentials = table
    prisma_client.writer_db = prisma_client.db
    prisma_client.db.litellm_credentialstable.find_unique = AsyncMock(return_value=None)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", prisma_client)
    monkeypatch.setattr("litellm.proxy.proxy_server.user_api_key_cache", UserApiKeyCache())

    response = _delete_credential("copilot-cred")
    assert response.status_code == 200, response.text
    table.delete_many.assert_awaited_with(where={"credential_name": "copilot-cred"})


def test_user_connections_isolated_per_user(monkeypatch):
    """Two users connected to the same credential: A's listing shows only A's login,
    A's delete removes only A's row, and a poll only reads A's device-flow entry."""

    rows = [_connection_row(user_id="user-a", login="octo"), _connection_row(user_id="user-b", login="hubot")]
    table = _patch_user_connection_env(monkeypatch, [_per_user_credential()], rows=rows)

    async def _find_many_matching_user(*, where):
        return [row for row in rows if row.user_id == where["user_id"]]

    table.find_many = AsyncMock(side_effect=_find_many_matching_user)

    listing = _call_as("GET", "/credentials/user_connections", auth=_as_user("user-a"))
    assert listing.status_code == 200
    body = listing.json()["connections"]
    assert [c["github_login"] for c in body] == ["octo"]
    # find_many must be scoped to the calling user
    where = table.find_many.await_args.kwargs["where"]
    assert where["user_id"] == "user-a"

    # B's in-flight device flow handle is bound to B: A polling with it is rejected
    poll = _call_as(
        "POST",
        "/credentials/copilot-cred/user_connection/poll",
        json_body={"flow_handle": _flow_handle_for(user_id="user-b")},
        auth=_as_user("user-a"),
    )
    assert poll.status_code == 400
    table.upsert.assert_not_awaited()

    delete = _call_as("DELETE", "/credentials/copilot-cred/user_connection", auth=_as_user("user-a"))
    assert delete.json() == {"status": "disconnected"}
    table.delete_many.assert_awaited_once_with(where={"user_id": "user-a", "credential_name": "copilot-cred"})


@pytest.mark.parametrize("seat_status", [403, 404])
def test_user_connection_poll_reports_no_copilot_seat(monkeypatch, seat_status):
    """A GitHub seat check that rejects the user's token maps to no_copilot_seat, stores
    nothing, and clears the in-flight device code."""
    table = _patch_user_connection_env(monkeypatch, [_per_user_credential()])

    def respond(request):
        url = str(request.url)
        if url == _DEVICE_CODE_URL:
            return httpx.Response(200, json=_DEVICE_FLOW_START, request=request)
        if url == _ACCESS_TOKEN_URL:
            return httpx.Response(200, json={"access_token": "gho_seat"}, request=request)
        if url == _COPILOT_USER_URL:
            return httpx.Response(200, json=_COPILOT_USER_RESPONSE, request=request)
        if url == _COPILOT_MODELS_URL:
            return httpx.Response(seat_status, json={}, request=request)
        pytest.fail(f"unexpected request to {url}")

    client_obj = AsyncHTTPHandler(transport=httpx.MockTransport(respond))
    with patch("litellm.llms.custom_httpx.http_handler.get_async_httpx_client", return_value=client_obj):
        start = _call_as("POST", "/credentials/copilot-cred/user_connection/start", auth=_as_user())
        assert start.status_code == 200
        poll = _call_as(
            "POST",
            "/credentials/copilot-cred/user_connection/poll",
            json_body={"flow_handle": start.json()["flow_handle"]},
            auth=_as_user(),
        )
    assert poll.status_code == 200, poll.text
    assert poll.json()["status"] == "no_copilot_seat"
    table.upsert.assert_not_awaited()


def test_user_connection_poll_rate_limit_returns_429(monkeypatch):
    table = _patch_user_connection_env(monkeypatch, [_per_user_credential()])

    def respond(request):
        url = str(request.url)
        if url == _DEVICE_CODE_URL:
            return httpx.Response(200, json=_DEVICE_FLOW_START, request=request)
        if url == _ACCESS_TOKEN_URL:
            return httpx.Response(200, json={"access_token": "gho_limited"}, request=request)
        if url == _COPILOT_USER_URL:
            return httpx.Response(429, json={}, request=request)
        pytest.fail(f"unexpected request to {url}")

    client_obj = AsyncHTTPHandler(transport=httpx.MockTransport(respond))
    with patch("litellm.llms.custom_httpx.http_handler.get_async_httpx_client", return_value=client_obj):
        start = _call_as("POST", "/credentials/copilot-cred/user_connection/start", auth=_as_user())
        poll = _call_as(
            "POST",
            "/credentials/copilot-cred/user_connection/poll",
            json_body={"flow_handle": start.json()["flow_handle"]},
            auth=_as_user(),
        )
    assert poll.status_code == 429
    table.upsert.assert_not_awaited()


@pytest.mark.parametrize(
    "method,path",
    [
        ("POST", "/credentials/missing/user_connection/start"),
        ("POST", "/credentials/missing/user_connection/poll"),
        ("DELETE", "/credentials/missing/user_connection"),
        ("POST", "/credentials/shared/user_connection/poll"),
        ("DELETE", "/credentials/shared/user_connection"),
    ],
)
def test_user_connection_routes_404_for_missing_or_shared_credentials(monkeypatch, method, path):
    _patch_user_connection_env(
        monkeypatch, [CredentialItem(credential_name="shared", credential_values={}, credential_info={})]
    )
    response = _call_as(method, path, json_body={"flow_handle": "x"}, auth=_as_user())
    assert response.status_code == 404


@pytest.mark.parametrize(
    "method,path",
    [
        ("GET", "/credentials/user_connections"),
        ("POST", "/credentials/copilot-cred/user_connection/start"),
        ("POST", "/credentials/copilot-cred/user_connection/poll"),
        ("DELETE", "/credentials/copilot-cred/user_connection"),
    ],
)
def test_user_connection_routes_401_without_user_id(monkeypatch, method, path):
    _patch_user_connection_env(monkeypatch, [_per_user_credential()])
    response = _call_as(method, path, json_body={"flow_handle": "x"}, auth=_as_admin)  # admin token has no user_id
    assert response.status_code == 401


def test_user_connection_routes_roles():
    """internal_user is allowed (self-scoped), internal_user_view_only is denied, proxy_admin
    is allowed; and POST /credentials stays admin-only for an internal user."""
    from litellm.proxy.auth.route_checks import RouteChecks

    routes = [
        ("/credentials/user_connections", "GET"),
        ("/credentials/copilot-cred/user_connection/start", "POST"),
        ("/credentials/copilot-cred/user_connection/poll", "POST"),
        ("/credentials/copilot-cred/user_connection", "DELETE"),
    ]

    def outcome(role, route, method="GET"):
        if role == LitellmUserRoles.PROXY_ADMIN:
            return "allowed"
        user_obj = LiteLLM_UserTable(user_id="u", user_email="u@x", user_role=role.value)
        valid_token = UserAPIKeyAuth(user_id="u", user_role=role)
        request = MagicMock(spec=Request)
        request.method = method
        request.query_params = {}
        try:
            RouteChecks.non_proxy_admin_allowed_routes_check(
                user_obj=user_obj,
                _user_role=role.value,
                route=route,
                request=request,
                valid_token=valid_token,
                request_data={},
            )
        except HTTPException as exc:
            return f"denied:{exc.status_code}"
        except Exception:
            return "denied"
        return "allowed"

    for route, method in routes:
        assert outcome(LitellmUserRoles.INTERNAL_USER, route, method) == "allowed"
        assert outcome(LitellmUserRoles.INTERNAL_USER_VIEW_ONLY, route, method) == "denied"
    assert outcome(LitellmUserRoles.INTERNAL_USER, "/credentials", method="POST") != "allowed"


class TestNonAdminCannotSetPerUserOauthOnCredential:
    """github_copilot_auth_type selects the GitHub OAuth path; it is server-owned WIF, so a
    team admin must not set it on a credential and a proxy admin can."""

    def test_non_admin_cannot_create_a_per_user_oauth_credential(self):
        with patch(  # test-quality-ok: the proxy wiring under test is what this patches
            "litellm.proxy.proxy_server.prisma_client", MagicMock()
        ):
            response = _post_credential(
                {
                    "credential_name": "attacker-cred",
                    "credential_values": {"github_copilot_auth_type": "per_user_oauth"},
                    "credential_info": {"custom_llm_provider": "github_copilot"},
                },
                auth=_as_non_admin,
            )
        assert response.status_code == 403, response.text
        assert "github_copilot_auth_type" in response.json()["error"]["message"]

    def test_non_admin_cannot_patch_a_credential_to_per_user_oauth(self, restore_credential_list):
        stored = CredentialItem(
            credential_name="existing",
            credential_values={"api_key": "sk"},
            credential_info={"custom_llm_provider": "github_copilot"},
        )
        with _repository_holding(stored) as repository:
            repository.find_unique_by_name = AsyncMock(return_value=stored)
            response = _patch_credential(
                "existing",
                {
                    "credential_name": "existing",
                    "credential_values": {"github_copilot_auth_type": "per_user_oauth"},
                    "credential_info": {},
                },
                auth=_as_non_admin,
            )
        assert response.status_code == 403, response.text

    def test_proxy_admin_can_create_a_per_user_oauth_credential(self, restore_credential_list):
        with _repository_holding(None) as repository:
            response = _post_credential(
                {
                    "credential_name": "admin-cred",
                    "credential_values": {"github_copilot_auth_type": "per_user_oauth"},
                    "credential_info": {"custom_llm_provider": "github_copilot"},
                },
            )
        assert response.status_code == 200, response.text
        repository.create.assert_awaited_once()

    def test_proxy_admin_can_patch_a_credential_to_per_user_oauth(self, restore_credential_list):
        stored = CredentialItem(
            credential_name="existing",
            credential_values={"api_key": "sk"},
            credential_info={"custom_llm_provider": "github_copilot"},
        )
        with _repository_holding(stored) as repository:
            repository.find_unique_by_name = AsyncMock(return_value=stored)
            repository.update_by_name = AsyncMock(return_value=stored)
            response = _patch_credential(
                "existing",
                {
                    "credential_name": "existing",
                    "credential_values": {"github_copilot_auth_type": "per_user_oauth"},
                    "credential_info": {},
                },
            )
        assert response.status_code == 200, response.text


def test_label_only_patch_does_not_purge_user_connections():
    """A PATCH that only changes display_name sends no credential_name in the
    body, and that must not read as a rename that purges every user's stored
    connection."""
    stored: Final = CredentialItem(
        credential_name="copilot-cred",
        credential_values={"github_copilot_auth_type": "per_user_oauth"},
        credential_info={"custom_llm_provider": "github_copilot"},
    )
    with _repository_holding(stored):
        from litellm.proxy import proxy_server

        table: Final = MagicMock()
        table.find_many = AsyncMock(return_value=[_connection_row()])
        table.delete_many = AsyncMock(return_value=None)
        proxy_server.prisma_client.db.litellm_userprovidercredentials = table
        proxy_server.prisma_client.writer_db = proxy_server.prisma_client.db

        response: Final = _patch_credential(
            "copilot-cred",
            {"display_name": "Renamed Copilot", "credential_info": {"custom_llm_provider": "github_copilot"}},
        )

    assert response.status_code == 200, response.text
    table.find_many.assert_not_awaited()
    table.delete_many.assert_not_awaited()


def test_switching_away_from_per_user_oauth_purges_user_connections():
    stored: Final = CredentialItem(
        credential_name="copilot-cred",
        credential_values={"github_copilot_auth_type": "per_user_oauth"},
        credential_info={"custom_llm_provider": "github_copilot"},
    )
    with _repository_holding(stored):
        from litellm.proxy import proxy_server

        table: Final = MagicMock()
        table.find_many = AsyncMock(return_value=[_connection_row()])
        table.delete_many = AsyncMock(return_value=None)
        proxy_server.prisma_client.db.litellm_userprovidercredentials = table
        proxy_server.prisma_client.writer_db = proxy_server.prisma_client.db

        response: Final = _patch_credential(
            "copilot-cred",
            {
                "credential_name": "copilot-cred",
                "credential_values": {},
                "credential_values_to_delete": ["github_copilot_auth_type"],
                "credential_info": {"custom_llm_provider": "github_copilot"},
            },
        )

    assert response.status_code == 200, response.text
    table.delete_many.assert_awaited_with(where={"credential_name": "copilot-cred"})


def test_pending_device_flow_survives_disconnect_via_stateless_handle(monkeypatch):
    """The device flow is stateless: no worker-local entry exists to clear on
    disconnect, so a still-valid issued handle polled on any worker completes."""
    _patch_user_connection_env(monkeypatch, [_per_user_credential()], rows=[_connection_row()])

    with _github_http({_DEVICE_CODE_URL: _DEVICE_FLOW_START}):
        start = _call_as("POST", "/credentials/copilot-cred/user_connection/start", auth=_as_user())
        assert start.status_code == 200
    delete = _call_as("DELETE", "/credentials/copilot-cred/user_connection", auth=_as_user())
    assert delete.json() == {"status": "disconnected"}


def test_delete_user_connection_evicts_copilot_session(monkeypatch):
    table: Final = _patch_user_connection_env(monkeypatch, [_per_user_credential()], rows=[_connection_row()])
    session_key: Final = _session_cache_key("user-a", "copilot-cred", "github.com")
    _SESSION_CACHE.set_cache(
        session_key,
        ("gho_secret", "copilot-token", "https://api.githubcopilot.com", 4102444800),
        ttl=3600,
    )

    response: Final = _call_as("DELETE", "/credentials/copilot-cred/user_connection", auth=_as_user())

    assert response.status_code == 200, response.text
    assert response.json() == {"status": "disconnected"}
    assert _SESSION_CACHE.get_cache(session_key) is None
    table.delete_many.assert_awaited_once_with(where={"user_id": "user-a", "credential_name": "copilot-cred"})


def test_user_connection_cache_keys_cannot_collide_on_colons():
    """user_id/credential_name are joined losslessly, so ('a:b','c') and ('a','b:c')
    can never share a cache or device-flow entry."""
    assert upc._cache_key("a:b", "c") != upc._cache_key("a", "b:c")


def test_user_connection_slashed_credential_name_routes(monkeypatch):
    """A credential named 'team/copilot' must still reach start/poll/delete: the
    routes take :path parameters the same way the admin CRUD routes do."""
    table = _patch_user_connection_env(monkeypatch, [_per_user_credential(name="team/copilot")])
    with _github_http(
        {
            _DEVICE_CODE_URL: _DEVICE_FLOW_START,
            _ACCESS_TOKEN_URL: {"error": "authorization_pending"},
        }
    ):
        start = _call_as("POST", "/credentials/team/copilot/user_connection/start", auth=_as_user())
        assert start.status_code == 200, start.text
        assert start.json()["user_code"] == "UC-1"

        poll = _call_as(
            "POST",
            "/credentials/team/copilot/user_connection/poll",
            json_body={"flow_handle": start.json()["flow_handle"]},
            auth=_as_user(),
        )
    assert poll.status_code == 200
    assert poll.json()["status"] == "pending"

    delete = _call_as("DELETE", "/credentials/team/copilot/user_connection", auth=_as_user())
    assert delete.status_code == 200
    assert delete.json() == {"status": "disconnected"}
    table.delete_many.assert_awaited_once_with(where={"user_id": "user-a", "credential_name": "team/copilot"})


def test_user_connection_route_check_allows_slashed_names_for_internal_users():
    """The RouteChecks allowlist entries use :path placeholders too, so an internal
    user's request to /credentials/team/copilot/user_connection/... still matches."""
    from litellm.proxy.auth.route_checks import RouteChecks

    for route in (
        "/credentials/team/copilot/user_connection/start",
        "/credentials/team/copilot/user_connection/poll",
        "/credentials/team/copilot/user_connection",
    ):
        assert RouteChecks._route_matches_pattern(
            route=route, pattern=route.replace("team/copilot", "{credential_name:path}")
        )

    user_obj = LiteLLM_UserTable(user_id="u", user_email="u@x", user_role=LitellmUserRoles.INTERNAL_USER.value)
    request = MagicMock(spec=Request)
    request.method = "POST"
    request.query_params = {}
    RouteChecks.non_proxy_admin_allowed_routes_check(
        user_obj=user_obj,
        _user_role=LitellmUserRoles.INTERNAL_USER.value,
        route="/credentials/team/copilot/user_connection/poll",
        request=request,
        valid_token=UserAPIKeyAuth(user_id="u", user_role=LitellmUserRoles.INTERNAL_USER),
        request_data={},
    )


def _flow_handle_for(user_id="user-a", credential_name="copilot-cred", expires_at=None):
    import time as _time

    from litellm.models.credentials import UserConnectionFlowHandle
    from litellm.proxy.common_utils.encrypt_decrypt_utils import encrypt_value_helper

    return encrypt_value_helper(
        UserConnectionFlowHandle(
            user_id=user_id,
            credential_name=credential_name,
            device_code="DC-1",
            interval=5,
            expires_at=expires_at if expires_at is not None else _time.time() + 900,
        ).model_dump_json()
    )


def test_user_connection_poll_rejects_a_handle_bound_to_another_user(monkeypatch):
    _patch_user_connection_env(monkeypatch, [_per_user_credential()])
    response = _call_as(
        "POST",
        "/credentials/copilot-cred/user_connection/poll",
        json_body={"flow_handle": _flow_handle_for(user_id="user-b")},
        auth=_as_user("user-a"),
    )
    assert response.status_code == 400


def test_user_connection_poll_rejects_a_handle_bound_to_another_credential(monkeypatch):
    table = _patch_user_connection_env(monkeypatch, [_per_user_credential()])
    with _github_http({_DEVICE_CODE_URL: _DEVICE_FLOW_START}):
        start = _call_as("POST", "/credentials/copilot-cred/user_connection/start", auth=_as_user())
        assert start.status_code == 200
    forged = _flow_handle_for(credential_name="other-cred")
    response = _call_as(
        "POST",
        "/credentials/copilot-cred/user_connection/poll",
        json_body={"flow_handle": forged},
        auth=_as_user(),
    )
    assert response.status_code == 400
    assert start.json()["flow_handle"] != forged
    table.upsert.assert_not_awaited()


def test_user_connection_poll_rejects_an_expired_handle(monkeypatch):
    import time as _time

    _patch_user_connection_env(monkeypatch, [_per_user_credential()])
    response = _call_as(
        "POST",
        "/credentials/copilot-cred/user_connection/poll",
        json_body={"flow_handle": _flow_handle_for(expires_at=_time.time() - 1)},
        auth=_as_user(),
    )
    assert response.status_code == 400


def test_user_connection_poll_valid_handle_works_with_a_fresh_cache(monkeypatch):
    """The handle carries the device code: a poll on a worker whose cache is empty
    still completes the flow, no cross-worker state required."""
    table = _patch_user_connection_env(monkeypatch, [_per_user_credential()])
    with _github_http(
        {
            _DEVICE_CODE_URL: _DEVICE_FLOW_START,
            _ACCESS_TOKEN_URL: {"access_token": "gho_1"},
            _COPILOT_USER_URL: _COPILOT_USER_RESPONSE,
            _COPILOT_MODELS_URL: {},
            _GITHUB_USER_URL: {"login": "octo"},
        }
    ):
        start = _call_as("POST", "/credentials/copilot-cred/user_connection/start", auth=_as_user())
        assert start.status_code == 200, start.text
        # simulate a different worker: swap in a brand new empty cache
        from litellm.proxy import proxy_server

        monkeypatch.setattr(proxy_server, "user_api_key_cache", UserApiKeyCache())
        poll = _call_as(
            "POST",
            "/credentials/copilot-cred/user_connection/poll",
            json_body={"flow_handle": start.json()["flow_handle"]},
            auth=_as_user(),
        )
    assert poll.status_code == 200, poll.text
    assert poll.json()["status"] == "connected"
    table.upsert.assert_awaited_once()


def test_delete_user_connection_fails_closed_when_the_tombstone_write_fails(monkeypatch):
    """Redis attached but its set() raises: the disconnect must not delete the row,
    or the cached token would keep working until TTL with nothing left to revoke."""
    table = _patch_user_connection_env(monkeypatch, [_per_user_credential()], rows=[_connection_row()])
    from types import SimpleNamespace

    from litellm.proxy import proxy_server

    failing_redis = SimpleNamespace(
        store_settings=None,
        async_set_cache=AsyncMock(side_effect=ConnectionError("redis down")),
        async_get_cache=AsyncMock(return_value=None),
        async_delete_cache=AsyncMock(return_value=None),
    )
    monkeypatch.setattr(proxy_server, "user_api_key_cache", _auth_cache_on(failing_redis))

    response = _call_as("DELETE", "/credentials/copilot-cred/user_connection", auth=_as_user())
    assert response.status_code == 503, response.text
    table.delete_many.assert_not_awaited()


def test_delete_user_connection_fails_when_the_tombstone_write_silently_noops(monkeypatch):
    """RedisCache.async_set_cache swallows client errors, so a set() that returns
    without writing still looks successful. The disconnect must verify the
    tombstone by reading the key back and refuse to delete the row."""
    table = _patch_user_connection_env(monkeypatch, [_per_user_credential()], rows=[_connection_row()])
    from types import SimpleNamespace

    from litellm.proxy import proxy_server

    store: dict = {}
    silent_redis = SimpleNamespace(
        store_settings=None,
        async_set_cache=AsyncMock(return_value=None),  # reports success, writes nothing
        async_get_cache=AsyncMock(side_effect=lambda key: store.get(key)),
        async_delete_cache=AsyncMock(return_value=None),
    )
    monkeypatch.setattr(proxy_server, "user_api_key_cache", _auth_cache_on(silent_redis))

    response = _call_as("DELETE", "/credentials/copilot-cred/user_connection", auth=_as_user())
    assert response.status_code == 503, response.text
    table.delete_many.assert_not_awaited()


def test_user_connection_poll_reports_503_when_the_cache_overwrite_cannot_land(monkeypatch):
    """The connect save is durable, so a stale not-connected marker that survives
    both the overwrite and the delete must surface as a retryable 503 rather
    than a false "connected"."""
    table = _patch_user_connection_env(monkeypatch, [_per_user_credential()])
    from types import SimpleNamespace

    from litellm.proxy import proxy_server

    stale_redis = SimpleNamespace(
        store_settings=None,
        async_set_cache=AsyncMock(return_value=None),
        async_get_cache=AsyncMock(return_value="stale-value"),
        async_delete_cache=AsyncMock(return_value=None),
    )
    monkeypatch.setattr(proxy_server, "user_api_key_cache", _auth_cache_on(stale_redis))

    with _github_http(
        {
            _DEVICE_CODE_URL: _DEVICE_FLOW_START,
            _ACCESS_TOKEN_URL: {"access_token": "gho_1"},
            _COPILOT_USER_URL: _COPILOT_USER_RESPONSE,
            _COPILOT_MODELS_URL: {},
            _GITHUB_USER_URL: {"login": "octo"},
        }
    ):
        start = _call_as("POST", "/credentials/copilot-cred/user_connection/start", auth=_as_user())
        poll = _call_as(
            "POST",
            "/credentials/copilot-cred/user_connection/poll",
            json_body={"flow_handle": start.json()["flow_handle"]},
            auth=_as_user(),
        )
    assert poll.status_code == 503, poll.text
    assert "cache could not be refreshed" in poll.text
    table.upsert.assert_awaited_once()


def _labeled_credential(name: str = "openai-prod", display_name: str | None = "Prod OpenAI") -> CredentialItem:
    return CredentialItem(
        credential_name=name,
        display_name=display_name,
        credential_values={"api_key": "sk-old"},
        credential_info={"custom_llm_provider": "openai"},
    )


class TestCredentialDisplayName:
    def test_create_stores_the_trimmed_display_name_in_the_row_and_in_memory(self, restore_credential_list):
        with _repository_holding(None) as repository:
            response = _post_credential(
                {
                    "credential_name": "openai-prod",
                    "display_name": "  Prod OpenAI  ",
                    "credential_values": {"api_key": "sk-new"},
                    "credential_info": {"custom_llm_provider": "openai"},
                }
            )

        assert response.status_code == 200, response.text
        assert repository.create.await_args.kwargs["data"]["display_name"] == "Prod OpenAI"
        assert [(c.credential_name, c.display_name) for c in litellm.credential_list] == [
            ("openai-prod", "Prod OpenAI")
        ]

    @pytest.mark.parametrize("display_name", ["", "   ", "x" * 256])
    def test_create_rejects_an_unusable_display_name(self, restore_credential_list, display_name):
        with _repository_holding(None) as repository:
            response = _post_credential(
                {
                    "credential_name": "openai-prod",
                    "display_name": display_name,
                    "credential_values": {"api_key": "sk-new"},
                    "credential_info": {},
                }
            )

        assert response.status_code == 400, response.text
        assert response.json()["error"]["param"] == "display_name"
        repository.create.assert_not_awaited()
        assert litellm.credential_list == []

    def test_create_accepts_a_display_name_of_exactly_the_maximum_length(self, restore_credential_list):
        with _repository_holding(None) as repository:
            response = _post_credential(
                {
                    "credential_name": "openai-prod",
                    "display_name": "x" * 255,
                    "credential_values": {"api_key": "sk-new"},
                    "credential_info": {},
                }
            )

        assert response.status_code == 200, response.text
        assert repository.create.await_args.kwargs["data"]["display_name"] == "x" * 255

    def test_patch_relabels_without_touching_the_name_or_the_values(self, restore_credential_list, monkeypatch):
        monkeypatch.setattr(litellm, "credential_list", [_labeled_credential()])
        with _repository_holding(_labeled_credential()) as repository:
            response = _patch_credential("openai-prod", {"display_name": "Staging OpenAI", "credential_info": {}})

        assert response.status_code == 200, response.text
        repository.update_by_name.assert_awaited_once()
        assert repository.update_by_name.await_args.args[0] == "openai-prod"
        written = repository.update_by_name.await_args.kwargs["data"]
        assert written["credential_name"] == "openai-prod"
        assert written["display_name"] == "Staging OpenAI"
        assert json.loads(written["credential_values"]) == {"api_key": "sk-old"}
        assert [(c.credential_name, c.display_name, c.credential_values) for c in litellm.credential_list] == [
            ("openai-prod", "Staging OpenAI", {"api_key": "sk-old"})
        ]

    def test_patch_without_display_name_keeps_the_stored_one(self, restore_credential_list, monkeypatch):
        monkeypatch.setattr(litellm, "credential_list", [_labeled_credential()])
        with _repository_holding(_labeled_credential()) as repository:
            response = _patch_credential("openai-prod", {"credential_info": {"description": "rotated"}})

        assert response.status_code == 200, response.text
        assert repository.update_by_name.await_args.kwargs["data"]["display_name"] == "Prod OpenAI"
        assert litellm.credential_list[0].display_name == "Prod OpenAI"

    def test_patch_with_null_display_name_clears_it(self, restore_credential_list, monkeypatch):
        monkeypatch.setattr(litellm, "credential_list", [_labeled_credential()])
        with _repository_holding(_labeled_credential()) as repository:
            response = _patch_credential("openai-prod", {"display_name": None, "credential_info": {}})

        assert response.status_code == 200, response.text
        written = repository.update_by_name.await_args.kwargs["data"]
        assert "display_name" in written
        assert written["display_name"] is None
        assert litellm.credential_list[0].display_name is None

    @pytest.mark.parametrize("display_name", ["", "   ", "x" * 256])
    def test_patch_rejects_an_unusable_display_name_and_changes_nothing(
        self, restore_credential_list, monkeypatch, display_name
    ):
        monkeypatch.setattr(litellm, "credential_list", [_labeled_credential()])
        with _repository_holding(_labeled_credential()) as repository:
            response = _patch_credential("openai-prod", {"display_name": display_name, "credential_info": {}})

        assert response.status_code == 400, response.text
        assert response.json()["error"]["param"] == "display_name"
        repository.update_by_name.assert_not_awaited()
        assert litellm.credential_list == [_labeled_credential()]

    @pytest.mark.parametrize("display_name", ["\u200b", "Prod\u202eAI", "\ufeffProd", "Prod\u0085AI", "Prod\u2028AI"])
    def test_patch_rejects_invisible_or_control_characters_in_display_name(
        self, restore_credential_list, monkeypatch, display_name
    ):
        monkeypatch.setattr(litellm, "credential_list", [_labeled_credential()])
        with _repository_holding(_labeled_credential()) as repository:
            response = _patch_credential("openai-prod", {"display_name": display_name, "credential_info": {}})

        assert response.status_code == 400, response.text
        assert response.json()["error"]["param"] == "display_name"
        repository.update_by_name.assert_not_awaited()
        assert litellm.credential_list == [_labeled_credential()]

    @pytest.mark.parametrize("display_name", ["\U0001f600" * 255, "Prod\u00a0OpenAI", "Équipe 東京"])
    def test_patch_accepts_visible_unicode_up_to_the_limit_in_code_points(
        self, restore_credential_list, monkeypatch, display_name
    ):
        monkeypatch.setattr(litellm, "credential_list", [_labeled_credential()])
        table = _credentials_table(_credential_row("Prod OpenAI", "sk-old", name="openai-prod"))
        prisma_client = MagicMock()
        prisma_client.db = SimpleNamespace(litellm_credentialstable=table)
        with (
            patch("litellm.proxy.proxy_server.prisma_client", prisma_client),
            patch("litellm.proxy.proxy_server.master_key", "sk-test-master"),
        ):
            response = _patch_credential("openai-prod", {"display_name": display_name, "credential_info": {}})

        assert response.status_code == 200, response.text
        assert table.update.await_args.kwargs["where"] == {"credential_name": "openai-prod"}
        assert table.update.await_args.kwargs["data"]["display_name"] == display_name

    def test_create_rejects_a_control_character_in_display_name(self, restore_credential_list):
        with _repository_holding(None) as repository:
            response = _post_credential(
                {
                    "credential_name": "new-cred",
                    "display_name": "Prod\u200bOpenAI",
                    "credential_values": {"api_key": "sk-new"},
                    "credential_info": {"custom_llm_provider": "openai"},
                }
            )

        assert response.status_code == 400, response.text
        assert response.json()["error"]["param"] == "display_name"
        repository.create.assert_not_awaited()

    def test_patch_stores_the_trimmed_display_name(self, restore_credential_list, monkeypatch):
        monkeypatch.setattr(litellm, "credential_list", [_labeled_credential()])
        with _repository_holding(_labeled_credential()) as repository:
            response = _patch_credential("openai-prod", {"display_name": "  Staging OpenAI  ", "credential_info": {}})

        assert response.status_code == 200, response.text
        assert repository.update_by_name.await_args.kwargs["data"]["display_name"] == "Staging OpenAI"
        assert litellm.credential_list[0].display_name == "Staging OpenAI"

    def test_patch_treats_an_empty_credential_name_as_omitted(self, restore_credential_list, monkeypatch):
        monkeypatch.setattr(litellm, "credential_list", [_labeled_credential()])
        with _repository_holding(_labeled_credential()) as repository:
            response = _patch_credential(
                "openai-prod", {"credential_name": "", "display_name": "Staging OpenAI", "credential_info": {}}
            )

        assert response.status_code == 200, response.text
        assert repository.update_by_name.await_args.args[0] == "openai-prod"
        assert repository.update_by_name.await_args.kwargs["data"]["credential_name"] == "openai-prod"

    def test_patch_rejects_a_different_credential_name_and_changes_nothing(self, restore_credential_list, monkeypatch):
        monkeypatch.setattr(litellm, "credential_list", [_labeled_credential()])
        with _repository_holding(_labeled_credential()) as repository:
            response = _patch_credential(
                "openai-prod",
                {
                    "credential_name": "openai-production",
                    "credential_values": {"api_key": "sk-new"},
                    "credential_info": {},
                },
            )

        assert response.status_code == 400, response.text
        assert response.json()["error"]["param"] == "credential_name"
        assert "display_name" in response.json()["error"]["message"]
        repository.update_by_name.assert_not_awaited()
        assert litellm.credential_list == [_labeled_credential()]

    @pytest.mark.parametrize(
        ("patch_info", "expected_info"),
        [
            ({}, {"custom_llm_provider": "openai"}),
            ({"description": "y"}, {"custom_llm_provider": "openai", "description": "y"}),
            ({"custom_llm_provider": "anthropic"}, {"custom_llm_provider": "anthropic"}),
        ],
    )
    def test_patch_accepts_the_same_credential_name_echoed_back(
        self, restore_credential_list, monkeypatch, patch_info: dict[str, str], expected_info: dict[str, str]
    ):
        monkeypatch.setattr(litellm, "credential_list", [_labeled_credential()])
        with _repository_holding(_labeled_credential()) as repository:
            response = _patch_credential(
                "openai-prod",
                {
                    "credential_name": "openai-prod",
                    "credential_values": {"api_key": "sk-new"},
                    "credential_info": patch_info,
                },
            )

        assert response.status_code == 200, response.text
        assert [(c.credential_name, c.credential_values) for c in litellm.credential_list] == [
            ("openai-prod", {"api_key": "sk-new"})
        ]
        assert json.loads(repository.update_by_name.await_args.kwargs["data"]["credential_info"]) == expected_info
        assert litellm.credential_list[0].credential_info == expected_info

    def test_patch_on_a_config_credential_is_rejected_as_config_owned(self, restore_credential_list, monkeypatch):
        config_credential = _labeled_credential(display_name=None).model_copy(update={"source": "config"})
        monkeypatch.setattr(litellm, "credential_list", [config_credential])
        with _repository_holding(None) as repository:
            response = _patch_credential("openai-prod", {"display_name": "Prod", "credential_info": {}})

        assert response.status_code == 405, response.text
        assert response.headers["allow"] == "GET"
        assert "defined in config" in response.json()["error"]["message"]
        repository.update_by_name.assert_not_awaited()
        assert litellm.credential_list == [config_credential]

    def test_post_on_a_config_credential_name_is_rejected_and_does_not_shadow_it(
        self, restore_credential_list, monkeypatch
    ):
        config_credential = _labeled_credential(display_name=None).model_copy(update={"source": "config"})
        monkeypatch.setattr(litellm, "credential_list", [config_credential])
        with _repository_holding(None) as repository:
            response = _post_credential(
                {
                    "credential_name": "openai-prod",
                    "credential_values": {"api_key": "sk-shadow"},
                    "credential_info": {"custom_llm_provider": "openai"},
                }
            )

        assert response.status_code == 409, response.text
        assert "defined in config" in response.json()["error"]["message"]
        repository.create.assert_not_awaited()
        assert litellm.credential_list == [config_credential]

    def test_post_with_a_display_name_matching_a_config_credential_name_is_allowed(
        self, restore_credential_list, monkeypatch
    ):
        config_credential = _labeled_credential(display_name=None).model_copy(update={"source": "config"})
        monkeypatch.setattr(litellm, "credential_list", [config_credential])
        with _repository_holding(None) as repository:
            response = _post_credential(
                {
                    "credential_name": "openai-staging",
                    "display_name": "openai-prod",
                    "credential_values": {"api_key": "sk-staging"},
                    "credential_info": {"custom_llm_provider": "openai"},
                }
            )

        assert response.status_code == 200, response.text
        repository.create.assert_awaited_once()

    def test_patch_on_an_unknown_credential_still_answers_404(self, restore_credential_list):
        with _repository_holding(None):
            response = _patch_credential("nowhere", {"display_name": "Prod", "credential_info": {}})

        assert response.status_code == 404, response.text

    @pytest.mark.parametrize("method", ["PATCH", "DELETE"])
    def test_a_db_credential_already_gone_from_the_db_answers_404_not_config_owned(
        self, restore_credential_list, monkeypatch, method
    ):
        monkeypatch.setattr(litellm, "credential_list", [_labeled_credential()])
        with _repository_holding(None) as repository:
            response = (
                _patch_credential("openai-prod", {"display_name": "Prod", "credential_info": {}})
                if method == "PATCH"
                else _delete_credential("openai-prod")
            )

        assert response.status_code == 404, response.text
        repository.update_by_name.assert_not_awaited()

    def test_patch_on_a_name_stored_in_the_db_and_config_applies_to_the_row(self, restore_credential_list, monkeypatch):
        monkeypatch.setattr(litellm, "credential_list", [_labeled_credential(display_name=None)])
        with _repository_holding(_labeled_credential(display_name=None)) as repository:
            response = _patch_credential("openai-prod", {"display_name": "Prod", "credential_info": {}})

        assert response.status_code == 200, response.text
        assert repository.update_by_name.await_args.kwargs["data"]["display_name"] == "Prod"

    def test_reads_return_display_name_and_source(self, restore_credential_list, monkeypatch):
        config_credential = CredentialItem(
            credential_name="from-config",
            credential_values={"api_key": "sk-config-value"},
            credential_info={},
            source="config",
        )
        monkeypatch.setattr(litellm, "credential_list", [_labeled_credential(), config_credential])

        listed = {entry["credential_name"]: entry for entry in _list_credentials().json()["credentials"]}
        by_name = _call_as("GET", "/credentials/by_name/openai-prod").json()
        config_by_name = _call_as("GET", "/credentials/by_name/from-config").json()

        assert (listed["openai-prod"]["display_name"], listed["openai-prod"]["source"]) == ("Prod OpenAI", "db")
        assert (listed["from-config"]["display_name"], listed["from-config"]["source"]) == (None, "config")
        assert (by_name["display_name"], by_name["source"]) == ("Prod OpenAI", "db")
        assert config_by_name["source"] == "config"
        assert listed["openai-prod"]["credential_values"]["api_key"] != "sk-old"


_CHATGPT_DEVICE_AUTH_ID: Final = "deviceauth_7Qm2x9Lp4Rt8Vw3Kz"
_CHATGPT_USER_CODE: Final = "WXYZ-1234"
_CHATGPT_TOKEN_EXPIRES_AT: Final = 4102444800


def _chatgpt_jwt(claims: dict) -> str:
    def segment(value: dict) -> str:
        return base64.urlsafe_b64encode(json.dumps(value).encode()).rstrip(b"=").decode()

    return f"{segment({'alg': 'RS256', 'typ': 'JWT'})}.{segment(claims)}.c2lnbmF0dXJl"


def _chatgpt_tokens(tag: str, account_id: str) -> dict[str, str]:
    auth_claims: Final = {OPENAI_AUTH_CLAIM_KEY: {"chatgpt_account_id": account_id}}
    return {
        "access_token": _chatgpt_jwt({"exp": _CHATGPT_TOKEN_EXPIRES_AT, "jti": tag, **auth_claims}),
        "refresh_token": f"rt_{tag}_9f8e7d6c5b4a",
        "id_token": _chatgpt_jwt({"email": f"{tag}@example.com", **auth_claims}),
    }


class _ChatGPTAuthServer:
    """Stands in for the async HTTP client the sign-in routes reach auth.openai.com through. It answers
    each URL from ``answers`` and raises ``httpx.HTTPStatusError`` on a non-2xx answer, as litellm's
    ``AsyncHTTPHandler`` does, with the response body in the error text."""

    def __init__(self) -> None:
        self.answers: dict[str, tuple[int, dict]] = {
            CHATGPT_DEVICE_CODE_URL: (
                200,
                {"device_auth_id": _CHATGPT_DEVICE_AUTH_ID, "user_code": _CHATGPT_USER_CODE, "interval": "7"},
            ),
            CHATGPT_DEVICE_TOKEN_URL: (403, {"error": "deviceauth_authorization_pending"}),
        }
        self.requests: list[tuple[str, object]] = []

    def approve(self, tag: str, account_id: str) -> dict[str, str]:
        tokens: Final = _chatgpt_tokens(tag, account_id)
        self.answers[CHATGPT_DEVICE_TOKEN_URL] = (
            200,
            {"authorization_code": f"code-{tag}", "code_verifier": f"verifier-{tag}"},
        )
        self.answers[CHATGPT_OAUTH_TOKEN_URL] = (200, tokens)
        return tokens

    async def post(self, url, data=None, json=None, params=None, headers=None, timeout=None) -> httpx.Response:
        self.requests.append((url, json if json is not None else data))
        status, body = self.answers[url]
        request: Final = httpx.Request("POST", url)
        response: Final = httpx.Response(status, json=body, request=request)
        if response.is_error:
            raise httpx.HTTPStatusError(f"{status} from {url}: {response.text}", request=request, response=response)
        return response


class _CredentialsTable:
    """The Prisma credentials table: rows as Prisma hands them back, with the JSON columns parsed."""

    def __init__(self) -> None:
        self.rows: dict[str, dict] = {}
        self.writes: list[str] = []

    @staticmethod
    def _as_read(data: dict) -> dict:
        return {
            key: json.loads(value) if key in ("credential_values", "credential_info") else value
            for key, value in data.items()
        }

    async def find_unique(self, where: dict) -> dict | None:
        return self.rows.get(where["credential_name"])

    async def create(self, data: dict) -> dict:
        self.writes.append("create")
        self.rows[data["credential_name"]] = self._as_read(data)
        return self.rows[data["credential_name"]]

    async def update(self, where: dict, data: dict) -> dict:
        self.writes.append("update")
        name: Final = where["credential_name"]
        self.rows[name] = {**self.rows[name], **self._as_read(data)}
        return self.rows[name]

    async def update_many(self, where: dict, data: dict) -> int:
        name: Final = where["credential_name"]
        row: Final = self.rows.get(name)
        expected_columns: Final = {key: where[key]["equals"].data for key in where.keys() - {"credential_name"}}
        if row is None or any(row.get(key) != expected for key, expected in expected_columns.items()):
            return 0
        self.writes.append("update")
        self.rows[name] = {**row, **self._as_read(data)}
        return 1


@pytest.fixture
def chatgpt_sign_in(monkeypatch):
    monkeypatch.setenv("LITELLM_SALT_KEY", "chatgpt-sign-in-endpoints-test-salt")
    monkeypatch.setattr(litellm, "credential_list", [])
    credentials: Final = _CredentialsTable()
    auth_server: Final = _ChatGPTAuthServer()
    teams: Final = _RowsById("team_id", "team-a", "team-b")
    monkeypatch.setattr(
        "litellm.proxy.proxy_server.prisma_client",
        SimpleNamespace(
            db=_db_whose_replica_lags_behind_the_owners(
                SimpleNamespace, teams=teams, litellm_credentialstable=credentials
            )
        ),
    )
    app.dependency_overrides[get_chatgpt_oauth_client] = lambda: auth_server
    yield SimpleNamespace(credentials=credentials, auth_server=auth_server, teams=teams)
    app.dependency_overrides.pop(get_chatgpt_oauth_client, None)


def _start_chatgpt_login(name: str, body: dict, auth=_as_admin):
    return _call_as("POST", f"/credentials/{name}/chatgpt_login/start", body, auth)


def _poll_chatgpt_login(name: str, flow_handle: str, auth=_as_admin):
    return _call_as("POST", f"/credentials/{name}/chatgpt_login/poll", {"flow_handle": flow_handle}, auth)


def _started_chatgpt_login(name: str, owner: dict) -> str:
    response: Final = _start_chatgpt_login(name, owner)
    assert response.status_code == 200, response.text
    return response.json()["flow_handle"]


def _stored_login(row: dict) -> dict[str, str | None]:
    return {key: decrypt_value_helper(value, key) for key, value in row["credential_values"].items()}


def _expected_login(tokens: dict[str, str], account_id: str) -> dict[str, str]:
    return {
        "chatgpt_access_token": tokens["access_token"],
        "chatgpt_refresh_token": tokens["refresh_token"],
        "chatgpt_id_token": tokens["id_token"],
        "chatgpt_account_id": account_id,
        "chatgpt_expires_at": str(_CHATGPT_TOKEN_EXPIRES_AT),
    }


def test_chatgpt_sign_in_start_is_proxy_admin_only(chatgpt_sign_in):
    response = _start_chatgpt_login("login-a", {"owner_team_id": "team-a"}, auth=_as_non_admin)

    assert response.status_code == 403, response.text
    assert chatgpt_sign_in.auth_server.requests == []


def test_chatgpt_sign_in_poll_is_proxy_admin_only(chatgpt_sign_in):
    flow_handle = _started_chatgpt_login("login-a", {"owner_team_id": "team-a"})
    chatgpt_sign_in.auth_server.approve("first", "acct-a")

    response = _poll_chatgpt_login("login-a", flow_handle, auth=_as_non_admin)

    assert response.status_code == 403, response.text
    assert [url for url, _ in chatgpt_sign_in.auth_server.requests] == [CHATGPT_DEVICE_CODE_URL]
    assert chatgpt_sign_in.credentials.rows == {}


@pytest.mark.parametrize(
    "owner",
    [{"owner_team_id": "team-a", "owner_key_hash": "hash-k"}, {}, {"owner_team_id": "", "owner_key_hash": ""}],
    ids=["both", "neither", "blank"],
)
def test_chatgpt_sign_in_needs_exactly_one_owner(chatgpt_sign_in, owner):
    response = _start_chatgpt_login("login-a", owner)

    assert response.status_code == 400, response.text
    assert chatgpt_sign_in.auth_server.requests == []


@pytest.mark.parametrize(
    "owner",
    [{"owner_team_id": "team-deleted"}, {"owner_key_hash": "hash-of-a-deleted-key"}],
    ids=["team", "key"],
)
def test_chatgpt_sign_in_needs_an_owner_that_exists(chatgpt_sign_in, owner):
    response = _start_chatgpt_login("login-a", owner)

    assert response.status_code == 400, response.text
    assert chatgpt_sign_in.auth_server.requests == []


@pytest.mark.parametrize("owner", [{"owner_team_id": "team-a"}, {"owner_key_hash": "hash-k"}], ids=["team", "key"])
def test_chatgpt_sign_in_start_returns_the_device_code_without_the_device_auth_id(chatgpt_sign_in, owner):
    response = _start_chatgpt_login("login-a", owner)

    assert response.status_code == 200, response.text
    body = response.json()
    assert (body["user_code"], body["verification_uri"], body["interval"]) == (
        _CHATGPT_USER_CODE,
        CHATGPT_DEVICE_VERIFY_URL,
        7,
    )
    flow_handle = body["flow_handle"]
    assert isinstance(flow_handle, str) and flow_handle
    assert _CHATGPT_DEVICE_AUTH_ID not in response.text
    assert _CHATGPT_DEVICE_AUTH_ID not in flow_handle
    encoded = flow_handle.removeprefix(V2_GCM_PREFIX)
    assert _CHATGPT_DEVICE_AUTH_ID.encode() not in base64.urlsafe_b64decode(encoded + "=" * (-len(encoded) % 4))


def test_chatgpt_sign_in_poll_is_pending_until_the_user_approves(chatgpt_sign_in):
    flow_handle = _started_chatgpt_login("login-a", {"owner_team_id": "team-a"})

    response = _poll_chatgpt_login("login-a", flow_handle)

    assert response.status_code == 200, response.text
    assert response.json()["status"] == "pending"
    assert chatgpt_sign_in.credentials.rows == {}


def test_chatgpt_sign_in_saves_an_encrypted_login_and_answers_without_a_token(chatgpt_sign_in):
    flow_handle = _started_chatgpt_login("login-a", {"owner_team_id": "team-a", "display_name": "Team A seat"})
    tokens = chatgpt_sign_in.auth_server.approve("first", "acct-team-a")

    response = _poll_chatgpt_login("login-a", flow_handle)

    assert response.status_code == 200, response.text
    assert response.json() == {"status": "connected", "interval": None, "account_id": "acct-team-a"}
    for secret in tokens.values():
        assert secret not in response.text
    assert chatgpt_sign_in.auth_server.requests[1] == (
        CHATGPT_DEVICE_TOKEN_URL,
        {"device_auth_id": _CHATGPT_DEVICE_AUTH_ID, "user_code": _CHATGPT_USER_CODE},
    )
    row = chatgpt_sign_in.credentials.rows["login-a"]
    assert _stored_login(row) == _expected_login(tokens, "acct-team-a")
    for secret in tokens.values():
        assert secret not in json.dumps(row)
    assert row["credential_info"] == {"custom_llm_provider": "chatgpt", "chatgpt_owner_team_id": "team-a"}
    assert row["display_name"] == "Team A seat"
    assert CredentialAccessor.get_credential_values("login-a") == _expected_login(tokens, "acct-team-a")


def test_signing_in_again_on_the_same_name_updates_that_credential(chatgpt_sign_in):
    first_handle = _started_chatgpt_login("login-a", {"owner_team_id": "team-a"})
    chatgpt_sign_in.auth_server.approve("first", "acct-first")
    assert _poll_chatgpt_login("login-a", first_handle).json()["status"] == "connected"
    second_handle = _started_chatgpt_login("login-a", {"owner_team_id": "team-b"})
    second_tokens = chatgpt_sign_in.auth_server.approve("second", "acct-second")

    response = _poll_chatgpt_login("login-a", second_handle)

    assert response.json() == {"status": "connected", "interval": None, "account_id": "acct-second"}
    assert chatgpt_sign_in.credentials.writes == ["create", "update"]
    assert list(chatgpt_sign_in.credentials.rows) == ["login-a"]
    row = chatgpt_sign_in.credentials.rows["login-a"]
    assert _stored_login(row) == _expected_login(second_tokens, "acct-second")
    assert row["credential_info"] == {"custom_llm_provider": "chatgpt", "chatgpt_owner_team_id": "team-b"}


def test_chatgpt_sign_in_saves_nothing_when_the_owner_team_was_deleted_before_approval(chatgpt_sign_in):
    flow_handle = _started_chatgpt_login("login-a", {"owner_team_id": "team-a"})
    chatgpt_sign_in.teams.delete("team-a")
    chatgpt_sign_in.auth_server.approve("first", "acct-a")

    response = _poll_chatgpt_login("login-a", flow_handle)

    assert response.status_code == 400, response.text
    assert "team-a" in response.json()["error"]["message"]
    assert chatgpt_sign_in.credentials.rows == {}
    assert CredentialAccessor.get_credential_values("login-a") == {}


def test_a_flow_handle_minted_for_another_name_is_rejected(chatgpt_sign_in):
    flow_handle = _started_chatgpt_login("login-a", {"owner_team_id": "team-a"})
    chatgpt_sign_in.auth_server.approve("first", "acct-a")

    response = _poll_chatgpt_login("login-b", flow_handle)

    assert response.status_code == 400, response.text
    assert [url for url, _ in chatgpt_sign_in.auth_server.requests] == [CHATGPT_DEVICE_CODE_URL]
    assert chatgpt_sign_in.credentials.rows == {}


def _another_providers_row(name: str) -> dict:
    return {
        "credential_name": name,
        "credential_values": {"api_key": encrypt_value_helper("<OPENAI_PROD_API_KEY>")},
        "credential_info": {"custom_llm_provider": "openai"},
    }


def test_chatgpt_sign_in_start_refuses_a_name_held_by_another_provider(chatgpt_sign_in):
    existing = _another_providers_row("openai-prod")
    chatgpt_sign_in.credentials.rows["openai-prod"] = existing

    response = _start_chatgpt_login("openai-prod", {"owner_team_id": "team-a"})

    assert response.status_code == 409, response.text
    assert chatgpt_sign_in.auth_server.requests == []
    assert chatgpt_sign_in.credentials.rows == {"openai-prod": existing}


def test_chatgpt_sign_in_poll_refuses_a_name_another_provider_took_meanwhile(chatgpt_sign_in, monkeypatch):
    flow_handle = _started_chatgpt_login("login-a", {"owner_team_id": "team-a"})
    existing = _another_providers_row("login-a")
    chatgpt_sign_in.credentials.rows["login-a"] = existing
    served = CredentialItem(
        credential_name="login-a",
        credential_values={"api_key": "<OPENAI_PROD_API_KEY>"},
        credential_info={"custom_llm_provider": "openai"},
    )
    monkeypatch.setattr(litellm, "credential_list", [served])
    chatgpt_sign_in.auth_server.approve("first", "acct-a")

    response = _poll_chatgpt_login("login-a", flow_handle)

    assert response.status_code == 409, response.text
    assert response.json()["error"]["message"] == "Credential 'login-a' belongs to another provider. Pick another name."
    assert response.json()["error"]["param"] == "credential_name"
    assert chatgpt_sign_in.credentials.writes == []
    assert chatgpt_sign_in.credentials.rows == {"login-a": existing}
    assert litellm.credential_list == [served]


@pytest.mark.parametrize("failing_url", [CHATGPT_DEVICE_TOKEN_URL, CHATGPT_OAUTH_TOKEN_URL], ids=["poll", "exchange"])
def test_an_upstream_failure_during_poll_is_a_502_without_the_upstream_body(chatgpt_sign_in, failing_url):
    flow_handle = _started_chatgpt_login("login-a", {"owner_team_id": "team-a"})
    chatgpt_sign_in.auth_server.approve("first", "acct-a")
    leaked = _chatgpt_jwt({"sub": "token-echoed-in-error-body"})
    chatgpt_sign_in.auth_server.answers[failing_url] = (500, {"error": "upstream-body-7f3k", "detail": leaked})

    response = _poll_chatgpt_login("login-a", flow_handle)

    assert response.status_code == 502, response.text
    assert "upstream-body-7f3k" not in response.text
    assert leaked not in response.text
    assert chatgpt_sign_in.credentials.rows == {}


def test_looking_up_a_missing_credential_is_labelled_a_client_error_not_a_gateway_failure(
    restore_credential_list: None,
):
    """Naming a credential that does not exist is the caller's own mistake, and the shared
    handler used to label every one of these internal_server_error, so an SDK branching on
    the type read a 404 it can never retry past as a gateway outage and backed off forever."""
    response: Final = _call_as("GET", "/credentials/by_name/definitely-not-there")

    assert response.status_code == 404, f"lookup answered {response.status_code}: {response.text}"
    assert response.json()["error"] == {
        "message": "Credential not found. Got credential name: definitely-not-there",
        "type": "invalid_request_error",
        "param": None,
        "code": "404",
    }


def test_get_credential_by_model_masks_the_deployment_credentials(monkeypatch):
    import asyncio

    from litellm.proxy import proxy_server
    from litellm.proxy.credential_endpoints.endpoints import get_credential_by_model

    monkeypatch.setattr(
        proxy_server,
        "llm_router",
        litellm.Router(
            model_list=[
                {
                    "model_name": "gpt",
                    "litellm_params": {"model": "openai/gpt-4o-mini", "api_key": "sk-test-credential-value"},
                    "model_info": {"id": "dep-1"},
                }
            ]
        ),
    )
    caller: Final = UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)
    credential: Final = asyncio.run(get_credential_by_model(MagicMock(), MagicMock(), "dep-1", caller))
    assert credential.credential_name == "gpt-credential-dep-1"
    assert credential.credential_values["api_key"] != "sk-test-credential-value"

    from litellm.proxy._types import ProxyException

    with pytest.raises(ProxyException) as missing:
        asyncio.run(get_credential_by_model(MagicMock(), MagicMock(), "no-such-id", caller))
    assert missing.value.code == "404"


class TestCredentialWritesHoldTheReconcileLock:
    """A config reload snapshots the credential table, awaits the config rows, then prunes and
    upserts ``litellm.credential_list`` from that snapshot. A credential write that lands inside
    that gap is undone in memory until the next reload, so each write has to queue behind
    DB_RECONCILE_LOCK, the lock the reload already holds."""

    @staticmethod
    async def _assert_write_waits_for_the_lock(
        monkeypatch: pytest.MonkeyPatch, call_endpoint: Callable[[], Awaitable[dict[str, object]]], write: str
    ) -> dict[str, object]:
        lock: Final = asyncio.Lock()
        monkeypatch.setattr("litellm.proxy.proxy_server.DB_RECONCILE_LOCK", lock)
        async with lock:
            task: Final = asyncio.create_task(call_endpoint())
            for _ in range(50):
                await asyncio.sleep(0)
            assert not task.done(), (
                f"{write} did not wait for DB_RECONCILE_LOCK, so an in-flight config reload can undo it in memory"
            )
        return await asyncio.wait_for(task, timeout=5)

    async def test_create_credential_waits_for_an_in_flight_reload(
        self, monkeypatch: pytest.MonkeyPatch, credential_store: Callable[..., None]
    ) -> None:
        credential_store(create=AsyncMock(return_value=None))

        async def call_endpoint() -> dict[str, object]:
            return await create_credential(
                request=MagicMock(spec=Request),
                fastapi_response=MagicMock(),
                credential=CreateCredentialItem(
                    credential_name="fresh",
                    credential_values={"api_key": "sk-new"},
                    credential_info={"custom_llm_provider": "openai"},
                ),
                user_api_key_dict=_as_admin(),
                llm_router=None,
            )

        response: Final = await self._assert_write_waits_for_the_lock(monkeypatch, call_endpoint, "create")

        assert response["success"] is True
        assert [credential.credential_name for credential in litellm.credential_list] == ["fresh"]

    async def test_update_credential_waits_for_an_in_flight_reload(
        self, monkeypatch: pytest.MonkeyPatch, credential_store: Callable[..., None]
    ) -> None:
        stored: Final = CredentialItem(
            credential_name="existing",
            display_name="before",
            credential_values={"api_key": "sk-old"},
            credential_info={"custom_llm_provider": "openai"},
        )
        credential_store(
            in_memory=(stored,),
            find_by_name=AsyncMock(return_value=stored),
            update_by_name=AsyncMock(return_value=None),
        )

        async def call_endpoint() -> dict[str, object]:
            return await update_credential(
                request=MagicMock(spec=Request),
                fastapi_response=MagicMock(),
                credential=UpdateCredentialItem(display_name="after", credential_info={}),
                credential_name="existing",
                user_api_key_dict=_as_admin(),
                llm_router=None,
            )

        response: Final = await self._assert_write_waits_for_the_lock(monkeypatch, call_endpoint, "update")

        assert response["success"] is True
        assert [credential.display_name for credential in litellm.credential_list] == ["after"]

    async def test_delete_credential_waits_for_an_in_flight_reload(
        self, monkeypatch: pytest.MonkeyPatch, credential_store: Callable[..., None]
    ) -> None:
        stored: Final = CredentialItem(
            credential_name="doomed",
            credential_values={"api_key": "sk-old"},
            credential_info={"custom_llm_provider": "openai"},
        )
        credential_store(in_memory=(stored,), delete_by_name=AsyncMock(return_value=MagicMock()))

        async def call_endpoint() -> dict[str, object]:
            return await delete_credential(
                request=MagicMock(spec=Request),
                fastapi_response=MagicMock(),
                credential_name="doomed",
                user_api_key_dict=_as_admin(),
            )

        response: Final = await self._assert_write_waits_for_the_lock(monkeypatch, call_endpoint, "delete")

        assert response["success"] is True
        assert litellm.credential_list == []


def _github_app_values() -> dict[str, str]:
    return {
        "github_copilot_auth_type": "github_app",
        "github_copilot_app_id": "test-client",
        "github_copilot_app_installation_id": "123",
        "github_copilot_app_private_key_ref": "oidc/file//run/secrets/copilot-app.pem",
    }


@pytest.mark.parametrize("credential_info", [{"custom_llm_provider": "GITHUB_COPILOT"}, {}])
@pytest.mark.parametrize("invalid", ["-----BEGIN PRIVATE KEY-----", "oidc/https://attacker.example", ""])
def test_create_github_app_rejects_invalid_key_reference_before_storage(
    credential_store: _InstallCredentialStore, invalid: str, credential_info: dict[str, str]
) -> None:
    create: Final = AsyncMock()
    credential_store(create=create)
    response: Final = _create_credential(
        {
            "credential_name": "copilot-app",
            "credential_values": {**_github_app_values(), "github_copilot_app_private_key_ref": invalid},
            "credential_info": credential_info,
        }
    )
    assert response.status_code == 400
    create.assert_not_awaited()


def test_create_github_app_preserves_the_secret_reference(credential_store: _InstallCredentialStore) -> None:
    create: Final = AsyncMock()
    credential_store(create=create)
    response: Final = _create_credential(
        {
            "credential_name": "copilot-app",
            "credential_values": _github_app_values(),
            "credential_info": {"custom_llm_provider": "GITHUB_COPILOT"},
        }
    )
    assert response.status_code == 200, response.text
    assert CredentialAccessor.find_credential("copilot-app").credential_values == _github_app_values()
    create.assert_awaited_once()


def test_update_github_app_validates_merged_values_before_storage(credential_store: _InstallCredentialStore) -> None:
    stored: Final = CredentialItem(
        credential_name="copilot-app",
        credential_values=_github_app_values(),
        credential_info={"custom_llm_provider": "github_copilot"},
    )
    update: Final = AsyncMock()
    credential_store(find_by_name=AsyncMock(return_value=stored), update_by_name=update)
    response: Final = _patch_credential(
        "copilot-app",
        {
            "credential_info": {},
            "credential_values": {"github_copilot_app_private_key_ref": "-----BEGIN PRIVATE KEY-----"},
        },
    )
    assert response.status_code == 400
    update.assert_not_awaited()
    rotated: Final = _patch_credential(
        "copilot-app",
        {
            "credential_info": {},
            "credential_values": {"github_copilot_app_private_key_ref": "oidc/file//run/secrets/rotated.pem"},
        },
    )
    assert rotated.status_code == 200, rotated.text
    update.assert_awaited_once()


@pytest.mark.parametrize("blank", ["", "   "])
def test_create_github_app_never_stores_a_blank_app_field(
    credential_store: _InstallCredentialStore, blank: str
) -> None:
    credential_store(create=AsyncMock())
    response: Final = _create_credential(
        {
            "credential_name": "copilot-app",
            "credential_values": {**_github_app_values(), "github_copilot_app_private_key": blank},
            "credential_info": {"custom_llm_provider": "github_copilot"},
        }
    )
    assert response.status_code == 200, response.text
    listed: Final = _list_credentials()
    assert listed.status_code == 200
    assert "github_copilot_app_private_key" not in listed.json()["credentials"][0]["credential_values"]


@pytest.mark.parametrize("blank", ["", "   "])
def test_non_admin_cannot_create_a_credential_with_a_blank_app_field(
    credential_store: _InstallCredentialStore, blank: str
) -> None:
    create: Final = AsyncMock()
    credential_store(create=create)
    response: Final = _post_credential(
        {
            "credential_name": "copilot-app",
            "credential_values": {"github_copilot_app_private_key": blank},
            "credential_info": {"custom_llm_provider": "github_copilot"},
        },
        auth=_as_non_admin,
    )
    assert response.status_code == 403, response.text
    create.assert_not_awaited()


@pytest.fixture
def app_pem() -> str:
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric import rsa

    return (
        rsa.generate_private_key(public_exponent=65537, key_size=2048)
        .private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
        .decode()
    )


def test_uploaded_app_key_is_encrypted_at_rest_and_masked_on_read(
    credential_store: _InstallCredentialStore, app_pem: str
) -> None:
    from litellm.proxy.common_utils.encrypt_decrypt_utils import decrypt_value_helper

    create: Final = AsyncMock()
    credential_store(create=create)
    values: Final = {key: value for key, value in _github_app_values().items() if not key.endswith("_ref")}
    response: Final = _create_credential(
        {
            "credential_name": "copilot-upload",
            "credential_values": {**values, "github_copilot_app_private_key": app_pem},
            "credential_info": {"custom_llm_provider": "github_copilot"},
        }
    )
    assert response.status_code == 200, response.text
    encrypted: Final = json.loads(create.call_args.kwargs["data"]["credential_values"])[
        "github_copilot_app_private_key"
    ]
    assert app_pem not in encrypted
    assert decrypt_value_helper(encrypted, "github_copilot_app_private_key") == app_pem
    listed: Final = _list_credentials()
    assert listed.status_code == 200
    assert app_pem not in listed.text
    assert app_pem.splitlines()[1] not in listed.text
    assert "****" in listed.json()["credentials"][0]["credential_values"]["github_copilot_app_private_key"]


def test_uploaded_app_key_replaces_reference_with_explicit_deletion(
    credential_store: _InstallCredentialStore, app_pem: str
) -> None:
    stored: Final = _encrypted_row(
        CredentialItem(
            credential_name="copilot-app",
            credential_values=_github_app_values(),
            credential_info={"custom_llm_provider": "github_copilot"},
        )
    )
    update: Final = AsyncMock()
    credential_store(find_by_name=AsyncMock(return_value=stored), update_by_name=update)
    response: Final = _patch_credential(
        "copilot-app",
        {
            "credential_info": {"custom_llm_provider": "github_copilot"},
            "credential_values": {"github_copilot_app_private_key": app_pem},
            "credential_values_to_delete": ["github_copilot_app_private_key_ref"],
        },
    )
    assert response.status_code == 200, response.text
    assert _written_values(update) == {
        "github_copilot_auth_type": "github_app",
        "github_copilot_app_id": "test-client",
        "github_copilot_app_installation_id": "123",
        "github_copilot_app_private_key": app_pem,
    }
    assert app_pem not in update.await_args.kwargs["data"]["credential_values"]


@pytest.mark.parametrize("blank", ["", "   "])
def test_update_github_app_treats_a_blank_app_field_as_a_deletion(
    credential_store: _InstallCredentialStore, app_pem: str, blank: str
) -> None:
    uploaded: Final = {key: value for key, value in _github_app_values().items() if not key.endswith("_ref")}
    stored: Final = _encrypted_row(
        CredentialItem(
            credential_name="copilot-app",
            credential_values={**uploaded, "github_copilot_app_private_key": app_pem},
            credential_info={"custom_llm_provider": "github_copilot"},
        )
    )
    update: Final = AsyncMock()
    credential_store(find_by_name=AsyncMock(return_value=stored), update_by_name=update)
    response: Final = _patch_credential(
        "copilot-app",
        {
            "credential_info": {"custom_llm_provider": "github_copilot"},
            "credential_values": {
                "github_copilot_app_private_key_ref": _github_app_values()["github_copilot_app_private_key_ref"],
                "github_copilot_app_private_key": blank,
            },
        },
    )
    assert response.status_code == 200, response.text
    assert _written_values(update) == _github_app_values()


def test_update_github_app_keeps_a_stored_key_sent_as_null(
    credential_store: _InstallCredentialStore, app_pem: str
) -> None:
    uploaded: Final = {key: value for key, value in _github_app_values().items() if not key.endswith("_ref")}
    stored_values: Final = {**uploaded, "github_copilot_app_private_key": app_pem}
    stored: Final = _encrypted_row(
        CredentialItem(
            credential_name="copilot-app",
            credential_values=stored_values,
            credential_info={"custom_llm_provider": "github_copilot"},
        )
    )
    update: Final = AsyncMock()
    credential_store(find_by_name=AsyncMock(return_value=stored), update_by_name=update)
    response: Final = _patch_credential(
        "copilot-app",
        {
            "credential_info": {"custom_llm_provider": "github_copilot"},
            "credential_values": {"github_copilot_app_private_key": None},
        },
    )
    assert response.status_code == 200, response.text
    assert _written_values(update) == stored_values


@pytest.mark.parametrize("pem", ["not-a-private-key", "x" * 16385, "-----BEGIN PRIVATE KEY----- secret-invalid"])
def test_invalid_uploaded_app_key_is_rejected_without_echoing_it(
    credential_store: _InstallCredentialStore, pem: str
) -> None:
    create: Final = AsyncMock()
    credential_store(create=create)
    values: Final = {key: value for key, value in _github_app_values().items() if not key.endswith("_ref")}
    response: Final = _create_credential(
        {
            "credential_name": "copilot-upload",
            "credential_values": {**values, "github_copilot_app_private_key": pem},
            "credential_info": {"custom_llm_provider": "github_copilot"},
        }
    )
    assert response.status_code == 400
    assert pem not in response.text
    create.assert_not_awaited()


_PROVIDER_KEY_ENV: Final = "CREDENTIAL_ENDPOINT_REFERENCE_KEY"
_PROVIDER_KEY_REFERENCE: Final = f"os.environ/{_PROVIDER_KEY_ENV}"


def _masked(values: dict[str, object]) -> dict[str, object]:
    return get_masked_values(values, unmasked_length=4, number_of_asterisks=4)


def test_a_credential_saved_with_a_reference_serves_the_secret_and_reads_back_the_reference(
    credential_store: _InstallCredentialStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(_PROVIDER_KEY_ENV, "secret-read-through-the-reference")
    credential_store(create=AsyncMock(return_value=None))

    created = _post_credential(
        {
            "credential_name": "vault-cred",
            "credential_values": {"api_key": _PROVIDER_KEY_REFERENCE},
            "credential_info": {},
        }
    )
    listed = _list_credentials()
    by_name = _call_as("GET", "/credentials/by_name/vault-cred")

    assert (created.status_code, CredentialAccessor.get_credential_values("vault-cred")) == (
        200,
        {"api_key": "secret-read-through-the-reference"},
    )
    assert [credential["credential_values"] for credential in listed.json()["credentials"]] == [
        _masked({"api_key": _PROVIDER_KEY_REFERENCE})
    ]
    assert by_name.json()["credential_values"] == _masked({"api_key": _PROVIDER_KEY_REFERENCE})


def test_editing_a_credential_that_holds_a_reference_keeps_the_reference_and_serves_the_secret(
    credential_store: _InstallCredentialStore, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(_PROVIDER_KEY_ENV, "secret-read-through-the-reference")
    served = CredentialItem(
        credential_name="vault-cred", credential_values={"api_key": _PROVIDER_KEY_REFERENCE}, credential_info={}
    )
    loaded_before = ResolvedCredentialItem(
        credential_name="vault-cred",
        credential_values={"api_key": "secret-read-through-the-reference"},
        credential_info={},
        references={"api_key": _PROVIDER_KEY_REFERENCE},
    )
    update_by_name = _serve_credential(credential_store, served, in_memory=(loaded_before,))

    response = _patch_credential(
        "vault-cred", {"credential_values": {"api_base": "https://provider.example"}, "credential_info": {}}
    )

    loaded = CredentialAccessor.find_credential("vault-cred")
    assert response.status_code == 200, response.text
    assert loaded is not None
    assert (_written_values(update_by_name), loaded.credential_values, loaded.written_values) == (
        {"api_key": _PROVIDER_KEY_REFERENCE, "api_base": "https://provider.example"},
        {"api_key": "secret-read-through-the-reference", "api_base": "https://provider.example"},
        {"api_key": _PROVIDER_KEY_REFERENCE, "api_base": "https://provider.example"},
    )


@pytest.mark.parametrize("auth, expected_status", [(_as_admin, 200), (_as_non_admin, 403)])
@pytest.mark.parametrize("write", ["create", "update"])
def test_only_a_proxy_admin_can_add_a_reference_to_a_credential(
    credential_store: _InstallCredentialStore,
    auth: Callable[[], UserAPIKeyAuth],
    expected_status: int,
    write: str,
) -> None:
    served = CredentialItem(
        credential_name="plain-cred", credential_values={"api_key": "<API_KEY>"}, credential_info={}
    )
    update_by_name = AsyncMock(return_value=None)
    create = AsyncMock(return_value=None)
    credential_store(
        find_by_name=AsyncMock(side_effect=lambda name: _encrypted_row(served) if name == "plain-cred" else None),
        update_by_name=update_by_name,
        create=create,
    )
    body = {"credential_values": {"api_key": _PROVIDER_KEY_REFERENCE}, "credential_info": {}}

    response = (
        _post_credential({**body, "credential_name": "new-cred"}, auth=auth)
        if write == "create"
        else _patch_credential("plain-cred", body, auth=auth)
    )

    assert response.status_code == expected_status, response.text
    assert (update_by_name.await_count + create.await_count) == (expected_status == 200)


@pytest.mark.parametrize("auth, expected_status", [(_as_admin, 200), (_as_non_admin, 403)])
@pytest.mark.parametrize(
    "edited_values",
    [{"api_base": "https://provider.example"}, {"api_key": None, "api_base": "https://provider.example"}],
    ids=["new-api-base", "null-api-key-and-new-api-base"],
)
def test_only_a_proxy_admin_can_edit_a_credential_that_holds_a_reference(
    credential_store: _InstallCredentialStore,
    auth: Callable[[], UserAPIKeyAuth],
    expected_status: int,
    edited_values: dict[str, str | None],
) -> None:
    served = CredentialItem(
        credential_name="vault-cred", credential_values={"api_key": _PROVIDER_KEY_REFERENCE}, credential_info={}
    )
    update_by_name = _serve_credential(credential_store, served)

    response = _patch_credential(
        "vault-cred",
        {"credential_values": edited_values, "credential_info": {}},
        auth=auth,
    )

    assert (response.status_code, update_by_name.await_count) == (expected_status, int(expected_status == 200))


def test_get_credential_by_model_shows_the_reference_its_named_credential_holds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio

    from litellm.proxy import proxy_server
    from litellm.proxy.credential_endpoints.endpoints import get_credential_by_model

    monkeypatch.setattr(
        litellm,
        "credential_list",
        [
            ResolvedCredentialItem(
                credential_name="vault-cred",
                credential_values={"api_key": "secret-read-through-the-reference"},
                credential_info={},
                references={"api_key": _PROVIDER_KEY_REFERENCE},
            )
        ],
    )
    monkeypatch.setattr(
        proxy_server,
        "llm_router",
        litellm.Router(
            model_list=[
                {
                    "model_name": "gpt",
                    "litellm_params": {"model": "openai/gpt-4o-mini", "litellm_credential_name": "vault-cred"},
                    "model_info": {"id": "dep-1"},
                }
            ]
        ),
    )

    credential: Final = asyncio.run(
        get_credential_by_model(
            MagicMock(), MagicMock(), "dep-1", UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)
        )
    )

    assert credential.credential_values["api_key"] == _masked({"api_key": _PROVIDER_KEY_REFERENCE})["api_key"]


@pytest.mark.parametrize("own_key", ["the-models-own-key", "secret-read-through-the-reference"])
def test_a_model_that_sets_its_own_key_is_viewed_and_copied_with_that_key_not_its_named_credentials_reference(
    credential_store: _InstallCredentialStore, monkeypatch: pytest.MonkeyPatch, own_key: str
) -> None:
    import asyncio

    from litellm.proxy import proxy_server
    from litellm.proxy.credential_endpoints.endpoints import get_credential_by_model

    router: Final = litellm.Router(
        model_list=[
            {
                "model_name": "gpt",
                "litellm_params": {
                    "model": "openai/gpt-4o-mini",
                    "api_key": own_key,
                    "litellm_credential_name": "vault-cred",
                },
                "model_info": {"id": "dep-1"},
            }
        ]
    )
    credential_store(
        in_memory=(
            ResolvedCredentialItem(
                credential_name="vault-cred",
                credential_values={"api_key": "secret-read-through-the-reference"},
                credential_info={},
                references={"api_key": _PROVIDER_KEY_REFERENCE},
            ),
        ),
        llm_router=router,
        create=AsyncMock(return_value=None),
    )
    monkeypatch.setattr(proxy_server, "llm_router", router)

    viewed: Final = asyncio.run(
        get_credential_by_model(
            MagicMock(), MagicMock(), "dep-1", UserAPIKeyAuth(user_role=LitellmUserRoles.PROXY_ADMIN)
        )
    )
    copied: Final = _post_credential({"credential_name": "copied-cred", "model_id": "dep-1", "credential_info": {}})

    assert copied.status_code == 200, copied.text
    assert (
        viewed.credential_values["api_key"],
        CredentialAccessor.get_credential_values("copied-cred")["api_key"],
    ) == (_masked({"api_key": own_key})["api_key"], own_key)


def _personal_claude():
    return CredentialItem(
        credential_name="personal",
        credential_info={"custom_llm_provider": "Anthropic"},
        credential_values={"anthropic_auth_type": "claude_code_per_user"},
    )


def test_personal_claude_connection_only_compares_the_authenticated_users_encrypted_identity(monkeypatch):
    from datetime import datetime, timezone

    from litellm.models.credentials import ClaudeCodeIdentity

    path: Final = "/credentials/personal/user_connection/claude_code"
    body: Final = {"account_hash": "a" * 64, "action": "check"}
    table: Final = _patch_user_connection_env(monkeypatch, [_personal_claude()])
    assert _call_as("POST", path, body, auth=_as_user()).json() == {"connected": False}
    table.upsert.assert_not_called()
    row: Final = SimpleNamespace(
        credential_name="personal",
        updated_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
        provider="anthropic",
        credential_b64=upc._encode(ClaudeCodeIdentity(account_hash=body["account_hash"])),
    )
    table.find_unique.return_value = row
    table.find_many.return_value = [row]
    connected: Final = _call_as("POST", path, {**body, "action": "connect"}, auth=_as_user())
    assert connected.json() == {"connected": True}
    created: Final = table.upsert.await_args.kwargs["data"]["create"]
    assert created["user_id"] == "user-a" and created["provider"] == "anthropic"
    assert body["account_hash"] not in created["credential_b64"]
    assert upc.decode_user_provider_credential(created["credential_b64"]) is None
    assert _call_as("POST", path, {**body, "account_hash": "b" * 64}, auth=_as_user()).json() == {"connected": False}
    listed: Final = _call_as("GET", "/credentials/user_connections", auth=_as_user())
    assert listed.json()["connections"][0]["connected"] is True
    assert body["account_hash"] not in listed.text and row.credential_b64 not in listed.text
    table.find_unique.return_value = None
    assert _call_as("POST", path, body, auth=_as_user("user-b")).json() == {"connected": False}
    table.find_unique.assert_awaited_with(
        where={"user_id_credential_name": {"user_id": "user-b", "credential_name": "personal"}}
    )
    assert _call_as("DELETE", "/credentials/personal/user_connection", auth=_as_user("user-b")).status_code == 200
    table.delete_many.assert_awaited_with(
        where={"user_id": "user-b", "credential_name": "personal", "provider": "anthropic"}
    )


def test_claude_connections_reject_other_providers_and_caller_identity_overrides(monkeypatch):
    table: Final = _patch_user_connection_env(monkeypatch, [_personal_claude(), _per_user_credential()])
    path: Final = "/credentials/personal/user_connection/claude_code"
    body: Final = {"account_hash": "b" * 64, "action": "connect"}
    assert _call_as("POST", path, body, auth=_as_admin).status_code == 401
    assert _call_as("POST", path, {**body, "user_id": "another"}, auth=_as_user()).status_code == 422
    assert _call_as("POST", path, {**body, "access_token": "secret"}, auth=_as_user()).status_code == 422
    assert _call_as("POST", path.replace("personal", "copilot-cred"), body, auth=_as_user()).status_code == 404
    assert _call_as("POST", "/credentials/personal/user_connection/start", auth=_as_user()).status_code == 404
    table.upsert.assert_not_called()


def test_personal_claude_connection_cannot_be_used_as_a_shared_model_key(monkeypatch):
    from litellm.utils import with_named_credential

    _patch_user_connection_env(monkeypatch, [_personal_claude()])
    with pytest.raises(litellm.BadRequestError, match="local Claude Code client"):
        with_named_credential(
            {"litellm_credential_name": "personal", "api_key": "fallback", "anthropic_auth_type": "api_key"}
        )


def test_personal_claude_disconnect_without_redis(monkeypatch):
    table: Final = _patch_user_connection_env(monkeypatch, [_personal_claude()])
    cache_write: Final = AsyncMock(return_value=False)
    monkeypatch.setattr(
        "litellm.proxy.credential_endpoints.endpoints.invalidate_user_provider_credential_cache", cache_write
    )
    response: Final = _call_as("DELETE", "/credentials/personal/user_connection", auth=_as_user())
    assert response.status_code == 200, response.text
    table.delete_many.assert_awaited_once_with(
        where={"user_id": "user-a", "credential_name": "personal", "provider": "anthropic"}
    )
    cache_write.assert_not_awaited()


@pytest.mark.parametrize("drop_old_mode", [False, True])
def test_personal_claude_link_is_purged_on_switch_to_copilot(drop_old_mode):
    from litellm.proxy import proxy_server

    with _repository_holding(_personal_claude()):
        table: Final = MagicMock()
        table.find_many = AsyncMock(return_value=[])
        table.delete_many = AsyncMock(return_value=None)
        proxy_server.prisma_client.db.litellm_userprovidercredentials = table
        proxy_server.prisma_client.writer_db = proxy_server.prisma_client.db
        response: Final = _patch_credential(
            "personal",
            {
                "credential_info": {"custom_llm_provider": "github_copilot"},
                "credential_values": {"github_copilot_auth_type": "per_user_oauth"},
                "credential_values_to_delete": ["anthropic_auth_type"] if drop_old_mode else [],
            },
        )

    assert response.status_code == 200, response.text
    table.delete_many.assert_awaited_once_with(where={"credential_name": "personal"})


def test_update_credential_keeps_connections_when_a_copilot_credential_becomes_per_user_on_the_same_host(
    restore_credential_list,
):
    stored: Final = CredentialItem(
        credential_name="copilot",
        credential_values={"github_copilot_host": encrypt_value_helper("github.com")},
        credential_info={"custom_llm_provider": "github_copilot"},
    )
    with _repository_holding(stored):
        from litellm.proxy import proxy_server

        table: Final = MagicMock()
        table.find_many = AsyncMock(return_value=[_connection_row(credential_name="copilot")])
        table.delete_many = AsyncMock(return_value=None)
        proxy_server.prisma_client.db.litellm_userprovidercredentials = table
        proxy_server.prisma_client.writer_db = proxy_server.prisma_client.db
        response: Final = _patch_credential(
            "copilot",
            {"credential_values": {"github_copilot_auth_type": "per_user_oauth"}, "credential_info": {}},
        )

    assert response.status_code == 200, response.text
    table.delete_many.assert_not_awaited()


def test_a_credential_with_its_own_key_beside_the_personal_claude_marker_still_serves_shared_requests(monkeypatch):
    from litellm.utils import with_named_credential

    own_values: Final = {"api_key": "own-key", "api_base": "https://upstream.invalid/v1"}
    mixed: Final = CredentialItem(
        credential_name="mixed",
        credential_info={"custom_llm_provider": "openai"},
        credential_values={"anthropic_auth_type": "claude_code_per_user", **own_values},
    )
    _patch_user_connection_env(monkeypatch, [mixed])

    resolved: Final = with_named_credential({"litellm_credential_name": "mixed", "model": "openai/tts-1"})

    assert {key: resolved[key] for key in own_values} == own_values
