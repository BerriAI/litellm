"""
Tests for KeyManagementEventHooks.

Validates that email and secret manager operations are independent and non-blocking.
"""

import asyncio
import json
from collections.abc import Sequence
from types import SimpleNamespace
from typing import Final
from unittest.mock import AsyncMock, MagicMock, call, patch

import google.auth
import pytest
import respx
from google.auth.credentials import Credentials

import litellm
from litellm.proxy._types import (
    GenerateKeyRequest,
    GenerateKeyResponse,
    KeyRequest,
    LiteLLM_UserTable,
    LiteLLM_VerificationToken,
    UpdateKeyRequest,
    UserAPIKeyAuth,
)
from litellm.proxy.hooks.key_management_event_hooks import KeyManagementEventHooks
from litellm.proxy.management_helpers.audit_logs import drain_audit_tasks
from litellm.proxy.utils import hash_token
from litellm.secret_managers.google_secret_manager import GoogleSecretManager
from litellm.types.secret_managers.main import KeyManagementSettings

pytestmark = pytest.mark.usefixtures("row_stores")


class _GoogleTestCredentials(Credentials):
    def refresh(self, request: object) -> None:
        self.token = "test-token"


@pytest.mark.asyncio
@respx.mock
async def test_key_lifecycle_hooks_store_rotate_and_delete_in_google_secret_manager(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    project: Final = "test-google-project"
    alias: Final = "app.prod"
    secrets_url: Final = f"https://secretmanager.googleapis.com/v1/projects/{project}/secrets"
    secret_id: Final = "litellm-app-prod-61eafa8f5c9f2c5d"
    secret_url: Final = f"{secrets_url}/{secret_id}"
    aliasless_id: Final = "litellm-virtual-key-no-alias-51af9e577757425f"
    aliasless_url: Final = f"{secrets_url}/{aliasless_id}"
    auth: Final = UserAPIKeyAuth()
    row: Final = LiteLLM_VerificationToken(token="first-hash", key_alias=alias)
    initial_row: Final = LiteLLM_VerificationToken(token="no-alias", key_id="stable-key-id")
    prisma_client: Final = MagicMock()
    find_initial: Final = AsyncMock(return_value=initial_row)
    prisma_client.writer_db.litellm_deletedverificationtoken.find_first = find_initial
    monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", True)
    monkeypatch.setattr("litellm.proxy.proxy_server.prisma_client", prisma_client)
    monkeypatch.setattr(litellm, "disable_aiohttp_transport", True)
    monkeypatch.setattr(litellm, "in_memory_llm_clients_cache", None)
    monkeypatch.setattr(litellm, "store_audit_logs", False)
    monkeypatch.setattr(litellm, "secret_manager_client", None)
    monkeypatch.setattr(litellm, "_key_management_system", None)
    monkeypatch.setattr(litellm, "_key_management_settings", KeyManagementSettings(store_virtual_keys=True))
    monkeypatch.setenv("GOOGLE_SECRET_MANAGER_PROJECT_ID", project)
    monkeypatch.delenv("GCS_PATH_SERVICE_ACCOUNT", raising=False)
    monkeypatch.delenv("GCS_MOCK", raising=False)
    monkeypatch.setattr(google.auth, "default", lambda scopes=None: (_GoogleTestCredentials(), project))
    GoogleSecretManager()
    create: Final = respx.post(f"{secrets_url}?secretId={secret_id}").respond(200, json={})
    append: Final = respx.post(f"{secret_url}:addVersion").respond(200, json={})
    delete: Final = respx.delete(secret_url).respond(200, json={})
    create_aliasless: Final = respx.post(f"{secrets_url}?secretId={aliasless_id}").respond(200, json={})
    append_aliasless: Final = respx.post(f"{aliasless_url}:addVersion").respond(200, json={})
    delete_aliasless: Final = respx.delete(aliasless_url).respond(200, json={})

    await KeyManagementEventHooks.async_key_generated_hook(
        GenerateKeyRequest(key_alias=alias), GenerateKeyResponse(key="first-value", token_id="first-hash"), auth
    )
    await KeyManagementEventHooks.async_key_rotated_hook(
        None, row, GenerateKeyResponse(key="second-value", token_id="second-hash", key_alias=alias), auth
    )
    await KeyManagementEventHooks.async_key_generated_hook(
        GenerateKeyRequest(), GenerateKeyResponse(key="aliasless-value", token_id="no-alias"), auth
    )
    await KeyManagementEventHooks.async_key_rotated_hook(
        None,
        initial_row,
        GenerateKeyResponse(key="rotated-value", token_id="rotated-token"),
        auth,
    )
    await KeyManagementEventHooks.async_key_rotated_hook(
        None,
        LiteLLM_VerificationToken(token="rotated-token", key_id="stable-key-id"),
        GenerateKeyResponse(key="final-value", token_id="final-token"),
        auth,
    )
    await KeyManagementEventHooks.async_key_deleted_hook(
        KeyRequest(keys=["final-value"]),
        [LiteLLM_VerificationToken(token="final-token", key_id="stable-key-id")],
        {},
        auth,
    )
    await KeyManagementEventHooks.async_key_deleted_hook(KeyRequest(key_aliases=[alias]), [row], {}, auth)

    assert [call.request for call in respx.calls] == [
        create.calls.last.request,
        append.calls[0].request,
        append.calls[1].request,
        create_aliasless.calls.last.request,
        append_aliasless.calls[0].request,
        append_aliasless.calls[1].request,
        append_aliasless.calls[2].request,
        delete_aliasless.calls.last.request,
        delete.calls.last.request,
    ]
    assert find_initial.await_args_list == [call(where={"key_id": "stable-key-id"}, order={"deleted_at": "asc"})] * 3


@pytest.mark.asyncio
@pytest.mark.parametrize("action", ["created", "updated", "rotated", "deleted"])
async def test_impersonated_key_writes_preserve_actor_attribution(action: str) -> None:
    actor_hash: Final = hash_token("sk-original-audit-actor")
    auth: Final = UserAPIKeyAuth(api_key=None, token=actor_hash, user_id="subject").model_copy(
        update={"impersonated_by": "service-key"}
    )
    database: Final = MagicMock()
    database.db.litellm_auditlog.create = AsyncMock()
    database.db.litellm_auditlog.create_many = AsyncMock()
    existing: Final = LiteLLM_VerificationToken(token="target-hash")
    response: Final = GenerateKeyResponse(key="sk-new", token_id="new-hash")
    with (
        patch("litellm.store_audit_logs", True),
        patch("litellm.proxy.proxy_server.premium_user", True),
        patch("litellm.proxy.proxy_server.prisma_client", database),
        patch("litellm.audit_log_callbacks", []),
    ):
        if action == "created":
            await KeyManagementEventHooks.async_key_generated_hook(GenerateKeyRequest(), response, auth)
        elif action == "updated":
            await KeyManagementEventHooks.async_key_updated_hook(
                UpdateKeyRequest(key="target-hash", max_budget=42), existing, None, auth
            )
        elif action == "rotated":
            await KeyManagementEventHooks.async_key_rotated_hook(None, existing, response, auth)
        else:
            KeyManagementEventHooks.create_key_deleted_audit_logs((existing,), auth)
        await asyncio.sleep(0)
        await drain_audit_tasks()
    row: Final = (
        database.db.litellm_auditlog.create_many.call_args.kwargs["data"][0]
        if action == "deleted"
        else database.db.litellm_auditlog.create.call_args.kwargs["data"]
    )
    assert row["action"] == action
    assert row["changed_by_api_key"] == actor_hash
    assert row["changed_by"] == "subject"
    assert json.loads(row["updated_values"])["_litellm_impersonation"] == {
        "impersonated_by": "service-key",
        "subject": "subject",
    }
    assert auth.api_key is None


class TestKeyManagementEventHooksIndependentOperations:
    """Tests that email and secret manager operations are independent."""

    @pytest.mark.asyncio
    async def test_email_failure_does_not_block_secret_manager(self):
        """
        Test that if email sending fails, secret manager operation still runs.

        This validates the independent operation design where one failure
        does not block the other operation.
        """
        secret_manager_called = {"called": False}

        # Mock the email method to raise an exception
        async def mock_send_email_raises(*args, **kwargs):
            raise Exception("Email service unavailable")

        # Mock the secret manager method to track if it was called
        async def mock_store_secret(*args, **kwargs):
            secret_manager_called["called"] = True

        # Create mock objects for the hook parameters
        mock_data = MagicMock()
        mock_data.key_alias = "test-key-alias"
        mock_data.team_id = None
        mock_data.send_invite_email = True

        mock_response = MagicMock()
        mock_response.model_dump.return_value = {
            "key": "sk-test",
            "token": "test-token",
        }
        mock_response.model_dump_json.return_value = '{"key": "sk-test"}'
        mock_response.token_id = "token-123"
        mock_response.key = "sk-test-key"

        mock_user_api_key_dict = MagicMock()
        mock_user_api_key_dict.user_id = "user-123"
        mock_user_api_key_dict.api_key = "api-key-123"

        with (
            patch.object(
                KeyManagementEventHooks,
                "_send_key_created_email",
                side_effect=mock_send_email_raises,
            ),
            patch.object(
                KeyManagementEventHooks,
                "_store_virtual_key_in_secret_manager",
                side_effect=mock_store_secret,
            ),
            patch.object(
                KeyManagementEventHooks,
                "_is_email_sending_enabled",
                return_value=True,
            ),
            patch("litellm.store_audit_logs", False),
            patch(
                "litellm.proxy.hooks.key_management_event_hooks.verbose_proxy_logger"
            ),
        ):
            # Should not raise even though email fails
            await KeyManagementEventHooks.async_key_generated_hook(
                data=mock_data,
                response=mock_response,
                user_api_key_dict=mock_user_api_key_dict,
            )

        # Secret manager should have been called despite email failure
        assert secret_manager_called["called"] is True

    @pytest.mark.asyncio
    async def test_secret_manager_failure_does_not_block_email(self):
        """
        Test that if secret manager fails, email operation still runs.

        This validates the independent operation design where one failure
        does not block the other operation.
        """
        email_called = {"called": False}

        # Mock the email method to track if it was called
        async def mock_send_email(*args, **kwargs):
            email_called["called"] = True

        # Mock the secret manager method to raise an exception
        async def mock_store_secret_raises(*args, **kwargs):
            raise Exception("Secret manager unavailable")

        # Create mock objects for the hook parameters
        mock_data = MagicMock()
        mock_data.key_alias = "test-key-alias"
        mock_data.team_id = None
        mock_data.send_invite_email = True

        mock_response = MagicMock()
        mock_response.model_dump.return_value = {
            "key": "sk-test",
            "token": "test-token",
        }
        mock_response.model_dump_json.return_value = '{"key": "sk-test"}'
        mock_response.token_id = "token-123"
        mock_response.key = "sk-test-key"

        mock_user_api_key_dict = MagicMock()
        mock_user_api_key_dict.user_id = "user-123"
        mock_user_api_key_dict.api_key = "api-key-123"

        with (
            patch.object(
                KeyManagementEventHooks,
                "_send_key_created_email",
                side_effect=mock_send_email,
            ),
            patch.object(
                KeyManagementEventHooks,
                "_store_virtual_key_in_secret_manager",
                side_effect=mock_store_secret_raises,
            ),
            patch.object(
                KeyManagementEventHooks,
                "_is_email_sending_enabled",
                return_value=True,
            ),
            patch("litellm.store_audit_logs", False),
            patch(
                "litellm.proxy.hooks.key_management_event_hooks.verbose_proxy_logger"
            ),
        ):
            # Should not raise even though secret manager fails
            await KeyManagementEventHooks.async_key_generated_hook(
                data=mock_data,
                response=mock_response,
                user_api_key_dict=mock_user_api_key_dict,
            )

        # Email should have been called despite secret manager failure
        assert email_called["called"] is True


@pytest.mark.parametrize(
    ("premium_user", "expected_audit_log_calls"),
    ((True, 1), (False, 0)),
)
@pytest.mark.asyncio
async def test_key_generated_audit_log_uses_license_default(
    monkeypatch: pytest.MonkeyPatch,
    premium_user: bool,
    expected_audit_log_calls: int,
):
    from litellm.proxy._types import GenerateKeyRequest, GenerateKeyResponse, UserAPIKeyAuth

    monkeypatch.setattr("litellm.store_audit_logs", None)
    monkeypatch.setattr("litellm.proxy.proxy_server.premium_user", premium_user)
    monkeypatch.delenv("LITELLM_STORE_AUDIT_LOGS", raising=False)

    response = GenerateKeyResponse(key="sk-test-key", token_id="token-123")
    with (
        patch(
            "litellm.proxy.management_helpers.audit_logs.create_audit_log_for_update",
            new_callable=AsyncMock,
        ) as mock_create_audit_log,
        patch.object(
            KeyManagementEventHooks,
            "_store_virtual_key_in_secret_manager",
            new_callable=AsyncMock,
        ),
    ):
        await KeyManagementEventHooks.async_key_generated_hook(
            data=GenerateKeyRequest(),
            response=response,
            user_api_key_dict=UserAPIKeyAuth(api_key="sk-admin-key", user_id="admin"),
        )
        await asyncio.sleep(0.01)

    assert mock_create_audit_log.await_count == expected_audit_log_calls


class TestRotateVirtualKeyInSecretManager:
    """Tests for _rotate_virtual_key_in_secret_manager with team_id support."""

    @pytest.mark.asyncio
    async def test_rotate_virtual_key_with_team_id(self):
        """Test that team_id is passed to async_rotate_secret."""
        import litellm
        from litellm.secret_managers.base_secret_manager import BaseSecretManager
        from litellm.types.secret_managers.main import (
            KeyManagementSettings,
            KeyManagementSystem,
        )

        # Setup - Create a mock that inherits from BaseSecretManager
        mock_secret_manager = MagicMock(spec=BaseSecretManager)
        mock_secret_manager.async_rotate_secret = AsyncMock(
            return_value={"status": "success"}
        )

        litellm.secret_manager_client = mock_secret_manager
        litellm._key_management_system = KeyManagementSystem.HASHICORP_VAULT
        litellm._key_management_settings = KeyManagementSettings(
            store_virtual_keys=True,
            prefix_for_stored_virtual_keys="litellm/",
        )

        current_secret_name = "virtual-key-old"
        new_secret_name = "virtual-key-new"
        new_secret_value = "sk-new-key-value"
        team_id = "team-123"

        # Mock _get_secret_manager_optional_params to return team settings
        team_settings = {
            "namespace": "team-namespace",
            "mount": "kv-team",
            "path_prefix": "teams/custom",
        }

        # Patch isinstance in the key_management_event_hooks module to return True for BaseSecretManager check
        import builtins

        original_isinstance = builtins.isinstance

        def mock_isinstance(obj, cls):
            if cls == BaseSecretManager and obj == mock_secret_manager:
                return True
            return original_isinstance(obj, cls)

        with (
            patch.object(
                KeyManagementEventHooks,
                "_get_secret_manager_optional_params",
                return_value=team_settings,
            ) as mock_get_params,
            patch(
                "litellm.proxy.hooks.key_management_event_hooks.isinstance",
                side_effect=mock_isinstance,
            ),
        ):
            await KeyManagementEventHooks._rotate_virtual_key_in_secret_manager(
                current_secret_name=current_secret_name,
                new_secret_name=new_secret_name,
                new_secret_value=new_secret_value,
                team_id=team_id,
            )

            # Verify _get_secret_manager_optional_params was called with team_id
            mock_get_params.assert_called_once_with(team_id)

            # Verify async_rotate_secret was called with correct parameters
            mock_secret_manager.async_rotate_secret.assert_called_once()
            call_kwargs = mock_secret_manager.async_rotate_secret.call_args[1]

            # Verify secret names have prefix
            assert call_kwargs["current_secret_name"] == "litellm/virtual-key-old"
            assert call_kwargs["new_secret_name"] == "litellm/virtual-key-new"
            assert call_kwargs["new_secret_value"] == new_secret_value
            assert call_kwargs["optional_params"] == team_settings

    @pytest.mark.asyncio
    async def test_rotate_virtual_key_without_team_id(self):
        """Test that None team_id is handled correctly."""
        import litellm
        from litellm.secret_managers.base_secret_manager import BaseSecretManager
        from litellm.types.secret_managers.main import (
            KeyManagementSettings,
            KeyManagementSystem,
        )

        # Setup - Create a mock that inherits from BaseSecretManager
        mock_secret_manager = MagicMock(spec=BaseSecretManager)
        mock_secret_manager.async_rotate_secret = AsyncMock(
            return_value={"status": "success"}
        )

        litellm.secret_manager_client = mock_secret_manager
        litellm._key_management_system = KeyManagementSystem.HASHICORP_VAULT
        litellm._key_management_settings = KeyManagementSettings(
            store_virtual_keys=True,
            prefix_for_stored_virtual_keys="litellm/",
        )

        current_secret_name = "virtual-key-old"
        new_secret_name = "virtual-key-new"
        new_secret_value = "sk-new-key-value"

        # Patch isinstance in the key_management_event_hooks module to return True for BaseSecretManager check
        import builtins

        original_isinstance = builtins.isinstance

        def mock_isinstance(obj, cls):
            if cls == BaseSecretManager and obj == mock_secret_manager:
                return True
            return original_isinstance(obj, cls)

        # Mock _get_secret_manager_optional_params to return None (no team settings)
        with (
            patch.object(
                KeyManagementEventHooks,
                "_get_secret_manager_optional_params",
                return_value=None,
            ) as mock_get_params,
            patch(
                "litellm.proxy.hooks.key_management_event_hooks.isinstance",
                side_effect=mock_isinstance,
            ),
        ):
            await KeyManagementEventHooks._rotate_virtual_key_in_secret_manager(
                current_secret_name=current_secret_name,
                new_secret_name=new_secret_name,
                new_secret_value=new_secret_value,
                team_id=None,
            )

            # Verify _get_secret_manager_optional_params was called with None
            mock_get_params.assert_called_once_with(None)

            # Verify async_rotate_secret was called with None optional_params
            mock_secret_manager.async_rotate_secret.assert_called_once()
            call_kwargs = mock_secret_manager.async_rotate_secret.call_args[1]
            assert call_kwargs["optional_params"] is None

    @pytest.mark.asyncio
    async def test_rotate_virtual_key_in_key_rotated_hook(self):
        """Test that async_key_rotated_hook passes team_id to _rotate_virtual_key_in_secret_manager."""
        import litellm
        from litellm.proxy._types import (
            GenerateKeyResponse,
            LiteLLM_VerificationToken,
            RegenerateKeyRequest,
        )
        from litellm.types.secret_managers.main import (
            KeyManagementSettings,
            KeyManagementSystem,
        )

        # Setup
        mock_secret_manager = MagicMock()
        mock_secret_manager.async_rotate_secret = AsyncMock(
            return_value={"status": "success"}
        )

        litellm.secret_manager_client = mock_secret_manager
        litellm._key_management_system = KeyManagementSystem.HASHICORP_VAULT
        litellm._key_management_settings = KeyManagementSettings(
            store_virtual_keys=True,
            prefix_for_stored_virtual_keys="litellm/",
        )

        # Create mock existing key row with team_id
        existing_key_row = LiteLLM_VerificationToken(
            token="sk-old-key",
            key_alias="test-key-alias",
            team_id="team-456",
        )

        # Create mock response
        response = GenerateKeyResponse(
            token_id="token-new-123",
            key="sk-new-key",
            key_alias="test-key-alias-new",
        )

        # Create mock request
        data = RegenerateKeyRequest(
            key="sk-old-key",
            key_alias="test-key-alias-new",
        )

        mock_user_api_key_dict = MagicMock()

        # Mock _rotate_virtual_key_in_secret_manager to track calls
        with (
            patch.object(
                KeyManagementEventHooks,
                "_rotate_virtual_key_in_secret_manager",
                new_callable=AsyncMock,
            ) as mock_rotate,
            patch("litellm.store_audit_logs", False),
            patch.object(
                KeyManagementEventHooks,
                "_send_key_rotated_email",
                new_callable=AsyncMock,
            ),
        ):
            await KeyManagementEventHooks.async_key_rotated_hook(
                data=data,
                existing_key_row=existing_key_row,
                response=response,
                user_api_key_dict=mock_user_api_key_dict,
            )

            # Verify _rotate_virtual_key_in_secret_manager was called
            mock_rotate.assert_called_once()
            call_kwargs = mock_rotate.call_args[1]

            # Verify team_id was passed
            assert call_kwargs["team_id"] == "team-456"
            assert call_kwargs["current_secret_name"] == "test-key-alias"
            assert call_kwargs["new_secret_name"] == "test-key-alias-new"
            assert call_kwargs["new_secret_value"] == "sk-new-key"

    @pytest.mark.parametrize("key_alias", ["test-key-alias", None])
    @pytest.mark.asyncio
    async def test_rotated_hook_without_request_body_syncs_secret_manager(
        self, monkeypatch: pytest.MonkeyPatch, key_alias: str | None
    ):
        import litellm
        from litellm.proxy._types import GenerateKeyResponse, LiteLLM_VerificationToken
        from litellm.secret_managers.base_secret_manager import BaseSecretManager
        from litellm.types.secret_managers.main import KeyManagementSettings, KeyManagementSystem

        mock_secret_manager: Final = MagicMock(spec=BaseSecretManager)
        mock_secret_manager.async_rotate_secret = AsyncMock(return_value={"status": "success"})
        monkeypatch.setattr(litellm, "secret_manager_client", mock_secret_manager)
        monkeypatch.setattr(litellm, "_key_management_system", KeyManagementSystem.AWS_SECRET_MANAGER)
        monkeypatch.setattr(
            litellm,
            "_key_management_settings",
            KeyManagementSettings(store_virtual_keys=True, prefix_for_stored_virtual_keys="litellm/"),
        )
        monkeypatch.setattr(litellm, "store_audit_logs", False)

        existing_key_row: Final = LiteLLM_VerificationToken(token="hashed-old-token", key_alias=key_alias)
        response: Final = GenerateKeyResponse(token_id="hashed-new-token", key="sk-new-key", key_alias=key_alias)

        await KeyManagementEventHooks.async_key_rotated_hook(
            data=None,
            existing_key_row=existing_key_row,
            response=response,
            user_api_key_dict=MagicMock(),
        )

        expected_secret_name: Final = f"litellm/{key_alias or 'virtual-key-hashed-old-token'}"
        mock_secret_manager.async_rotate_secret.assert_awaited_once_with(
            current_secret_name=expected_secret_name,
            new_secret_name=expected_secret_name,
            new_secret_value="sk-new-key",
            optional_params=None,
        )

    @pytest.mark.asyncio
    async def test_rotate_virtual_key_when_store_virtual_keys_disabled(self):
        """Test that rotation is skipped when store_virtual_keys is False."""
        import litellm
        from litellm.types.secret_managers.main import (
            KeyManagementSettings,
            KeyManagementSystem,
        )

        # Setup
        mock_secret_manager = MagicMock()
        mock_secret_manager.async_rotate_secret = AsyncMock()

        litellm.secret_manager_client = mock_secret_manager
        litellm._key_management_system = KeyManagementSystem.HASHICORP_VAULT
        litellm._key_management_settings = KeyManagementSettings(
            store_virtual_keys=False,  # Disabled
            prefix_for_stored_virtual_keys="litellm/",
        )

        await KeyManagementEventHooks._rotate_virtual_key_in_secret_manager(
            current_secret_name="old-key",
            new_secret_name="new-key",
            new_secret_value="sk-new-value",
            team_id="team-123",
        )

        # Verify async_rotate_secret was NOT called
        mock_secret_manager.async_rotate_secret.assert_not_called()

    @pytest.mark.asyncio
    async def test_rotate_virtual_key_when_secret_manager_not_set(self):
        """Test that rotation is skipped when secret_manager_client is None."""
        import litellm
        from litellm.types.secret_managers.main import KeyManagementSettings

        # Setup
        litellm.secret_manager_client = None
        litellm._key_management_settings = KeyManagementSettings(
            store_virtual_keys=True,
            prefix_for_stored_virtual_keys="litellm/",
        )

        mock_secret_manager = MagicMock()
        mock_secret_manager.async_rotate_secret = AsyncMock()

        # Should not raise an error, just skip
        await KeyManagementEventHooks._rotate_virtual_key_in_secret_manager(
            current_secret_name="old-key",
            new_secret_name="new-key",
            new_secret_value="sk-new-value",
            team_id="team-123",
        )

        # Verify async_rotate_secret was NOT called
        mock_secret_manager.async_rotate_secret.assert_not_called()


class TestKeyUpdatedSecretManagerSync:

    @staticmethod
    def _configure_secret_manager(
        monkeypatch: pytest.MonkeyPatch, stored_value: str | None, store_virtual_keys: bool = True
    ) -> MagicMock:
        import litellm
        from litellm.secret_managers.base_secret_manager import BaseSecretManager
        from litellm.types.secret_managers.main import KeyManagementSettings, KeyManagementSystem

        mock_secret_manager: Final = MagicMock(spec=BaseSecretManager)
        mock_secret_manager.async_read_secret = AsyncMock(return_value=stored_value)
        mock_secret_manager.async_rotate_secret = AsyncMock(return_value={"status": "success"})
        monkeypatch.setattr(litellm, "secret_manager_client", mock_secret_manager)
        monkeypatch.setattr(litellm, "_key_management_system", KeyManagementSystem.AWS_SECRET_MANAGER)
        monkeypatch.setattr(
            litellm,
            "_key_management_settings",
            KeyManagementSettings(store_virtual_keys=store_virtual_keys, prefix_for_stored_virtual_keys="litellm/"),
        )
        monkeypatch.setattr(litellm, "store_audit_logs", False)
        return mock_secret_manager

    @pytest.mark.parametrize("existing_alias", ["old-alias", None])
    @pytest.mark.asyncio
    async def test_updated_hook_renames_secret_when_alias_changes(
        self, monkeypatch: pytest.MonkeyPatch, existing_alias: str | None
    ):
        from litellm.proxy._types import LiteLLM_VerificationToken, UpdateKeyRequest

        mock_secret_manager: Final = self._configure_secret_manager(monkeypatch, stored_value="sk-stored-key")
        existing_key_row: Final = LiteLLM_VerificationToken(token="hashed-token", key_alias=existing_alias)

        await KeyManagementEventHooks.async_key_updated_hook(
            data=UpdateKeyRequest(key="hashed-token", key_alias="new-alias"),
            existing_key_row=existing_key_row,
            response=MagicMock(),
            user_api_key_dict=MagicMock(),
        )

        current_secret_name: Final = f"litellm/{existing_alias or 'virtual-key-hashed-token'}"
        mock_secret_manager.async_read_secret.assert_awaited_once_with(
            secret_name=current_secret_name, optional_params=None
        )
        mock_secret_manager.async_rotate_secret.assert_awaited_once_with(
            current_secret_name=current_secret_name,
            new_secret_name="litellm/new-alias",
            new_secret_value="sk-stored-key",
            optional_params=None,
        )

    @pytest.mark.parametrize("requested_alias", ["same-alias", None])
    @pytest.mark.asyncio
    async def test_updated_hook_leaves_secret_alone_when_alias_unchanged(
        self, monkeypatch: pytest.MonkeyPatch, requested_alias: str | None
    ):
        from litellm.proxy._types import LiteLLM_VerificationToken, UpdateKeyRequest

        mock_secret_manager: Final = self._configure_secret_manager(monkeypatch, stored_value="sk-stored-key")

        await KeyManagementEventHooks.async_key_updated_hook(
            data=UpdateKeyRequest(key="hashed-token", key_alias=requested_alias, max_budget=10.0),
            existing_key_row=LiteLLM_VerificationToken(token="hashed-token", key_alias="same-alias"),
            response=MagicMock(),
            user_api_key_dict=MagicMock(),
        )

        mock_secret_manager.async_read_secret.assert_not_awaited()
        mock_secret_manager.async_rotate_secret.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_updated_hook_skips_rename_when_secret_missing(self, monkeypatch: pytest.MonkeyPatch):
        from litellm.proxy._types import LiteLLM_VerificationToken, UpdateKeyRequest

        mock_secret_manager: Final = self._configure_secret_manager(monkeypatch, stored_value=None)

        await KeyManagementEventHooks.async_key_updated_hook(
            data=UpdateKeyRequest(key="hashed-token", key_alias="new-alias"),
            existing_key_row=LiteLLM_VerificationToken(token="hashed-token", key_alias="old-alias"),
            response=MagicMock(),
            user_api_key_dict=MagicMock(),
        )

        mock_secret_manager.async_rotate_secret.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_updated_hook_ignores_alias_change_when_store_virtual_keys_disabled(
        self, monkeypatch: pytest.MonkeyPatch
    ):
        from litellm.proxy._types import LiteLLM_VerificationToken, UpdateKeyRequest

        mock_secret_manager: Final = self._configure_secret_manager(
            monkeypatch, stored_value="sk-stored-key", store_virtual_keys=False
        )

        await KeyManagementEventHooks.async_key_updated_hook(
            data=UpdateKeyRequest(key="hashed-token", key_alias="new-alias"),
            existing_key_row=LiteLLM_VerificationToken(token="hashed-token", key_alias="old-alias"),
            response=MagicMock(),
            user_api_key_dict=MagicMock(),
        )

        mock_secret_manager.async_read_secret.assert_not_awaited()
        mock_secret_manager.async_rotate_secret.assert_not_awaited()


class TestKeyUpdatedAuditLogObjectId:
    """Tests that /key/update audit logs never store the raw virtual key (issue #31620)."""

    async def _run_updated_hook_and_capture_audit_log(self, request_key: str, detach_project: bool = False):
        import asyncio

        from litellm.proxy._types import (
            LiteLLM_VerificationToken,
            UpdateKeyRequest,
            UserAPIKeyAuth,
        )
        from litellm.proxy.utils import hash_token

        captured = []

        async def capture_audit_log(request_data):
            captured.append(request_data)

        existing_key_row = LiteLLM_VerificationToken(
            token=hash_token("sk-raw-test-key-31620"),
            key_name="sk-...1620",
            project_id="project-orbit",
        )

        data: Final = UpdateKeyRequest(
            key=request_key, max_budget=2000.0, **({"project_id": None} if detach_project else {})
        )

        with (
            patch("litellm.store_audit_logs", True),
            patch(
                "litellm.proxy.management_helpers.audit_logs.create_audit_log_for_update",
                new=capture_audit_log,
            ),
        ):
            await KeyManagementEventHooks.async_key_updated_hook(
                data=data,
                existing_key_row=existing_key_row,
                response=MagicMock(),
                user_api_key_dict=UserAPIKeyAuth(api_key="sk-admin-key", user_id="admin"),
            )
            for _ in range(100):
                if captured:
                    break
                await asyncio.sleep(0.01)

        assert len(captured) == 1
        return captured[0]

    @pytest.mark.asyncio
    async def test_update_audit_log_hashes_raw_key_in_object_id(self):
        """A raw sk- key sent to /key/update must be stored hashed in object_id."""
        from litellm.proxy.utils import hash_token

        raw_key = "sk-raw-test-key-31620"

        audit_row = await self._run_updated_hook_and_capture_audit_log(request_key=raw_key)

        assert audit_row.object_id == hash_token(raw_key)
        assert raw_key not in audit_row.object_id
        assert raw_key not in str(audit_row.updated_values)
        assert raw_key not in str(audit_row.before_value)

    @pytest.mark.parametrize("detach_project", [False, True])
    @pytest.mark.asyncio
    async def test_update_audit_log_passes_through_hashed_key(self, detach_project: bool):
        """An already-hashed token sent to /key/update is stored unchanged."""
        from litellm.proxy.utils import hash_token

        hashed_key = hash_token("sk-raw-test-key-31620")

        audit_row: Final = await self._run_updated_hook_and_capture_audit_log(
            request_key=hashed_key, detach_project=detach_project,
        )

        assert audit_row.object_id == hashed_key
        updated_values: Final = json.loads(audit_row.updated_values)
        assert ("project_id" in updated_values) is detach_project
        if detach_project:
            assert updated_values["project_id"] is None
            assert json.loads(audit_row.before_value)["project_id"] == "project-orbit"
        assert updated_values["max_budget"] == 2000.0


@pytest.mark.asyncio
async def test_key_deleted_hook_writes_audit_log_for_alias_deletion():
    from litellm.proxy._types import (
        KeyRequest,
        LiteLLM_AuditLogs,
        LiteLLM_VerificationToken,
        LitellmTableNames,
        UserAPIKeyAuth,
    )

    captured: Final[list[LiteLLM_AuditLogs]] = []

    async def capture_audit_logs(rows: Sequence[LiteLLM_AuditLogs]) -> None:
        captured.extend(rows)

    with (
        patch("litellm.store_audit_logs", True),
        patch(
            "litellm.proxy.management_helpers.audit_logs.create_audit_logs_for_updates",
            new=capture_audit_logs,
        ),
        patch.object(
            KeyManagementEventHooks,
            "_delete_virtual_keys_from_secret_manager",
            new_callable=AsyncMock,
        ),
    ):
        await KeyManagementEventHooks.async_key_deleted_hook(
            data=KeyRequest(key_aliases=["a"]),
            keys_being_deleted=[LiteLLM_VerificationToken(token="hashed", key_alias="a")],
            response={},
            user_api_key_dict=UserAPIKeyAuth(user_id="admin", token="callertok"),
        )
        for _ in range(100):
            if captured:
                break
            await asyncio.sleep(0.01)

    assert len(captured) == 1
    audit_row = captured[0]
    assert audit_row.action == "deleted"
    assert audit_row.object_id == "hashed"
    assert audit_row.table_name == LitellmTableNames.KEY_TABLE_NAME
    assert audit_row.changed_by == "admin"


@pytest.mark.asyncio
async def test_deleting_many_keys_writes_every_audit_row_in_one_insert():
    from litellm.proxy._types import LiteLLM_VerificationToken, LitellmTableNames, UserAPIKeyAuth
    from litellm.proxy.management_helpers.audit_logs import drain_audit_tasks

    tokens: Final = tuple(f"hashed-{index}" for index in range(50))
    prisma_client: Final = MagicMock()
    prisma_client.db.litellm_auditlog.create = AsyncMock()
    prisma_client.db.litellm_auditlog.create_many = AsyncMock(return_value=len(tokens))

    with (
        patch("litellm.store_audit_logs", True),
        patch("litellm.proxy.proxy_server.premium_user", True),
        patch("litellm.proxy.proxy_server.prisma_client", prisma_client),
    ):
        KeyManagementEventHooks.create_key_deleted_audit_logs(
            keys_being_deleted=[LiteLLM_VerificationToken(token=token) for token in tokens],
            user_api_key_dict=UserAPIKeyAuth(user_id="admin", token="callertok"),
        )
        await drain_audit_tasks()

    prisma_client.db.litellm_auditlog.create.assert_not_called()
    prisma_client.db.litellm_auditlog.create_many.assert_awaited_once()
    rows: Final = prisma_client.db.litellm_auditlog.create_many.await_args.kwargs["data"]
    assert [row["object_id"] for row in rows] == list(tokens)
    assert [json.loads(row["before_value"])["token"] for row in rows] == list(tokens)
    assert {(row["table_name"], row["action"], row["changed_by"]) for row in rows} == {
        (LitellmTableNames.KEY_TABLE_NAME, "deleted", "admin")
    }


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("team_metadata", "expected"),
    [
        ({"secret_manager_settings": {"prefix": "team-a/"}}, {"prefix": "team-a/"}),
        ({"secret_manager_settings": {}}, None),
        ({"owner": "platform"}, None),
        (None, None),
    ],
    ids=["team_settings", "empty_settings", "no_settings_key", "no_metadata"],
)
async def test_secret_manager_optional_params_come_from_the_team_metadata(
    monkeypatch: pytest.MonkeyPatch,
    team_metadata: dict[str, object] | None,
    expected: dict[str, object] | None,
) -> None:
    from litellm.models.team import LiteLLM_TeamTable
    from litellm.proxy import proxy_server

    async def fake_get_team_object(
        team_id: str, prisma_client: object, user_api_key_cache: object
    ) -> LiteLLM_TeamTable:
        return LiteLLM_TeamTable(team_id=team_id, metadata=team_metadata)

    monkeypatch.setattr(proxy_server, "prisma_client", MagicMock())
    monkeypatch.setattr(proxy_server, "user_api_key_cache", MagicMock())
    monkeypatch.setattr("litellm.proxy.auth.auth_checks.get_team_object", fake_get_team_object)

    assert await KeyManagementEventHooks._get_secret_manager_optional_params("team-a") == expected


class _LegacyEmailAlerting:
    def __init__(self, *, delivered: bool) -> None:
        self._delivered: Final = delivered
        self.emailed_keys: Final[list[str | None]] = []

    async def send_key_created_or_user_invited_email(
        self, webhook_event: object, virtual_key: str | None = None
    ) -> bool:
        self.emailed_keys.append(virtual_key)
        return self._delivered


@pytest.mark.asyncio
@pytest.mark.parametrize("delivered", [True, False])
async def test_awaited_legacy_key_created_email_reports_whether_it_was_delivered(
    delivered: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm.proxy import proxy_server

    monkeypatch.setattr(proxy_server, "general_settings", {"alerting": ["email"]})
    alerting: Final = _LegacyEmailAlerting(delivered=delivered)
    monkeypatch.setattr(proxy_server.proxy_logging_obj, "slack_alerting_instance", alerting)
    monkeypatch.setattr(litellm.logging_callback_manager, "get_custom_loggers_for_type", lambda callback_type: [])
    response: Final = GenerateKeyResponse(key="sk-legacy-email", token="hashed", user_id="alice")

    if delivered:
        assert await KeyManagementEventHooks.send_key_created_email(response, await_delivery=True) is True
    else:
        with pytest.raises(ValueError, match="could not deliver"):
            await KeyManagementEventHooks.send_key_created_email(response, await_delivery=True)
    assert alerting.emailed_keys == [response.key]


@pytest.mark.asyncio
@pytest.mark.parametrize("await_delivery", [True, False])
async def test_key_created_email_reports_a_refusing_mail_server_only_when_delivery_is_awaited(
    await_delivery: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    from litellm_enterprise.enterprise_callbacks.send_emails.base_email import BaseEmailLogger

    class _RefusingEmailLogger(BaseEmailLogger):
        async def send_email(self, from_email: str, to_email: list[str], subject: str, html_body: str) -> None:
            return None

        async def send_email_and_confirm(
            self, from_email: str, to_email: list[str], subject: str, html_body: str
        ) -> None:
            raise ValueError("The SMTP server did not accept the email, see the proxy logs")

    class _UserTable:
        async def find_unique(self, where: dict[str, str]) -> LiteLLM_UserTable:
            return LiteLLM_UserTable(user_id=where["user_id"], user_email="alice@example.com")

    monkeypatch.setattr(
        "litellm.proxy.proxy_server.prisma_client", SimpleNamespace(db=SimpleNamespace(litellm_usertable=_UserTable()))
    )
    monkeypatch.setattr(
        litellm.logging_callback_manager, "get_custom_loggers_for_type", lambda callback_type: [_RefusingEmailLogger()]
    )
    response: Final = GenerateKeyResponse(key="sk-smtp-email", token="hashed", user_id="alice")

    if await_delivery:
        with pytest.raises(ValueError, match="did not accept the email"):
            await KeyManagementEventHooks.send_key_created_email(response, await_delivery=True)
    else:
        assert await KeyManagementEventHooks.send_key_created_email(response) is True


@pytest.mark.asyncio
async def test_awaited_key_created_email_counts_as_sent_when_another_provider_accepts_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from litellm_enterprise.enterprise_callbacks.send_emails.base_email import BaseEmailLogger

    class _RefusingEmailLogger(BaseEmailLogger):
        async def send_email_and_confirm(
            self, from_email: str, to_email: list[str], subject: str, html_body: str
        ) -> None:
            raise ValueError("The SMTP server did not accept the email, see the proxy logs")

    class _AcceptingEmailLogger(BaseEmailLogger):
        recipients: tuple[str, ...] = ()

        async def send_email(self, from_email: str, to_email: list[str], subject: str, html_body: str) -> None:
            self.recipients = (*self.recipients, *to_email)

    class _UserTable:
        async def find_unique(self, where: dict[str, str]) -> LiteLLM_UserTable:
            return LiteLLM_UserTable(user_id=where["user_id"], user_email="alice@example.com")

    accepting: Final = _AcceptingEmailLogger()
    monkeypatch.setattr(
        "litellm.proxy.proxy_server.prisma_client", SimpleNamespace(db=SimpleNamespace(litellm_usertable=_UserTable()))
    )

    def _email_loggers(callback_type: type[BaseEmailLogger]) -> list[BaseEmailLogger]:
        return [_RefusingEmailLogger(), accepting]

    monkeypatch.setattr(litellm.logging_callback_manager, "get_custom_loggers_for_type", _email_loggers)
    response: Final = GenerateKeyResponse(key="sk-smtp-email", token="hashed", user_id="alice")

    assert await KeyManagementEventHooks.send_key_created_email(response, await_delivery=True) is True
    assert accepting.recipients == ("alice@example.com",)
