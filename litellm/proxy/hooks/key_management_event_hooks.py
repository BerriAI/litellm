import asyncio
import json
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Final, Protocol

from pydantic import TypeAdapter

import litellm
from litellm._logging import verbose_proxy_logger
from litellm._uuid import uuid
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.core_helpers import attribute_or_none, has_attributes
from litellm.proxy._types import (
    GenerateKeyRequest,
    GenerateKeyResponse,
    KeyRequest,
    LiteLLM_AuditLogs,
    Litellm_EntityType,
    LiteLLM_VerificationToken,
    LitellmTableNames,
    RegenerateKeyRequest,
    UpdateKeyRequest,
    UserAPIKeyAuth,
)
from litellm.proxy.management_helpers.audit_logs import with_audit_actor
from litellm.proxy.utils import (  # noqa: F401  # legacy module exports
    _hash_token_if_needed,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
    hash_token_if_needed,
)
from litellm.repositories.table_repositories import DeletedVerificationTokenRepository
from litellm.secret_managers.base_secret_manager import BaseSecretManager
from litellm.types.proxy.management_endpoints.request_base import PermissionWithAccounts

if TYPE_CHECKING:
    from prisma import models as prisma_models

# NOTE: This is the prefix for all virtual keys stored in AWS Secrets Manager
LITELLM_PREFIX_STORED_VIRTUAL_KEYS: Final = "litellm/"


class _ModelDumpable(Protocol):
    def model_dump(self) -> object: ...


def _audited_accounts(
    data: GenerateKeyRequest | UpdateKeyRequest | RegenerateKeyRequest | None,
) -> Mapping[str, object]:
    """The new map or the clear an audit row records; the request's dump leaves it out."""
    sent: Final = data.object_permission if data is not None else None
    if not isinstance(sent, PermissionWithAccounts):
        return {}
    if "mcp_auth_profiles" not in sent.model_fields_set:
        return {}
    return {"object_permission": {**sent.model_dump(exclude_unset=True), "mcp_auth_profiles": sent.mcp_auth_profiles}}


def _with_audited_accounts(updated_values: str, data: GenerateKeyRequest | RegenerateKeyRequest | None) -> str:
    accounts: Final = _audited_accounts(data)
    return json.dumps({**json.loads(updated_values), **accounts}) if accounts else updated_values


class KeyManagementEventHooks:
    @staticmethod
    async def async_key_generated_hook(
        data: GenerateKeyRequest,
        response: GenerateKeyResponse,
        user_api_key_dict: UserAPIKeyAuth,
        litellm_changed_by: str | None = None,
    ):
        """
        Hook that runs after a successful /key/generate request

        Handles the following:
        - Sending Email with Key Details
        - Storing Audit Logs for key generation
        - Storing Generated Key in DB
        """
        from litellm.proxy.management_helpers.audit_logs import (
            create_audit_log_for_update,
            get_audit_log_changed_by,
            is_audit_logging_enabled,
        )
        from litellm.proxy.proxy_server import litellm_proxy_admin_name

        if is_audit_logging_enabled():
            _updated_values: Final = _with_audited_accounts(response.model_dump_json(exclude_none=True), data)
            asyncio.create_task(
                create_audit_log_for_update(
                    request_data=with_audit_actor(
                        LiteLLM_AuditLogs(
                            id=str(uuid.uuid4()),
                            updated_at=datetime.now(timezone.utc),
                            changed_by=get_audit_log_changed_by(
                                litellm_changed_by=litellm_changed_by,
                                user_api_key_dict=user_api_key_dict,
                                litellm_proxy_admin_name=litellm_proxy_admin_name,
                            ),
                            changed_by_api_key=user_api_key_dict.api_key,
                            table_name=LitellmTableNames.KEY_TABLE_NAME,
                            object_id=response.token_id or "",
                            action="created",
                            updated_values=_updated_values,
                            before_value=None,
                        ),
                        user_api_key_dict,
                    )
                )
            )

        # Send email notification - non-blocking, independent operation
        if data.send_invite_email is True:
            try:
                await KeyManagementEventHooks.send_key_created_email(response)
            except Exception as e:
                verbose_proxy_logger.warning("Failed to send key created email: %s", e)

        # Store the generated key in the secret manager - non-blocking, independent operation
        try:
            await KeyManagementEventHooks._store_virtual_key_in_secret_manager(
                secret_name=data.key_alias or f"virtual-key-{response.token_id}",
                secret_token=response.key,
                team_id=data.team_id,
            )
        except Exception as e:
            verbose_proxy_logger.warning("Failed to store virtual key in secret manager: %s", e)

    @staticmethod
    async def async_key_updated_hook(
        data: UpdateKeyRequest,
        existing_key_row: LiteLLM_VerificationToken,
        response: object,
        user_api_key_dict: UserAPIKeyAuth,
        litellm_changed_by: str | None = None,
    ):
        """
        Post /key/update processing hook

        Handles the following:
        - Renaming the key's secret in the secret manager when the alias changes
        - Storing Audit Logs for key update
        """
        from litellm.proxy.management_helpers.audit_logs import (
            create_audit_log_for_update,
            get_audit_log_changed_by,
            is_audit_logging_enabled,
        )
        from litellm.proxy.proxy_server import litellm_proxy_admin_name

        if is_audit_logging_enabled():
            updated_fields: Final = {
                **data.model_dump(exclude_none=True),
                **({"project_id": data.project_id} if "project_id" in data.model_fields_set else {}),
                **_audited_accounts(data),
            }
            audit_log: Final = with_audit_actor(
                LiteLLM_AuditLogs(
                    id=str(uuid.uuid4()),
                    updated_at=datetime.now(timezone.utc),
                    changed_by=get_audit_log_changed_by(
                        litellm_changed_by=litellm_changed_by,
                        user_api_key_dict=user_api_key_dict,
                        litellm_proxy_admin_name=litellm_proxy_admin_name,
                    ),
                    changed_by_api_key=user_api_key_dict.api_key,
                    table_name=LitellmTableNames.KEY_TABLE_NAME,
                    object_id=hash_token_if_needed(data.key),
                    action="updated",
                    updated_values=json.dumps(updated_fields, default=str),
                    before_value=json.dumps(existing_key_row.json(exclude_none=True), default=str),
                ),
                user_api_key_dict,
            )
            masked_values: Final = TypeAdapter(dict[str, object]).validate_json(str(audit_log.updated_values))
            request_data: Final = (
                audit_log.model_copy(update={"updated_values": json.dumps({**masked_values, "project_id": None})})
                if "project_id" in data.model_fields_set and data.project_id is None
                else audit_log
            )
            asyncio.create_task(create_audit_log_for_update(request_data=request_data))

        if data.key_alias is not None and data.key_alias != existing_key_row.key_alias:
            try:
                await KeyManagementEventHooks._rename_virtual_key_in_secret_manager(
                    current_secret_name=await KeyManagementEventHooks._existing_secret_name(existing_key_row),
                    new_secret_name=data.key_alias,
                    team_id=existing_key_row.team_id,
                )
            except Exception as e:
                verbose_proxy_logger.warning("Failed to rename virtual key in secret manager: %s", e)

    @staticmethod
    async def async_key_rotated_hook(
        data: RegenerateKeyRequest | None,
        existing_key_row: LiteLLM_VerificationToken,
        response: GenerateKeyResponse,
        user_api_key_dict: UserAPIKeyAuth,
        litellm_changed_by: str | None = None,
    ):
        from litellm.proxy.management_helpers.audit_logs import (
            create_audit_log_for_update,
            get_audit_log_changed_by,
            is_audit_logging_enabled,
        )
        from litellm.proxy.proxy_server import litellm_proxy_admin_name

        # store the audit log
        if is_audit_logging_enabled() and existing_key_row.token is not None:
            asyncio.create_task(
                create_audit_log_for_update(
                    request_data=with_audit_actor(
                        LiteLLM_AuditLogs(
                            id=str(uuid.uuid4()),
                            updated_at=datetime.now(timezone.utc),
                            changed_by=get_audit_log_changed_by(
                                litellm_changed_by=litellm_changed_by,
                                user_api_key_dict=user_api_key_dict,
                                litellm_proxy_admin_name=litellm_proxy_admin_name,
                            ),
                            changed_by_api_key=user_api_key_dict.token,
                            table_name=LitellmTableNames.KEY_TABLE_NAME,
                            object_id=existing_key_row.token,
                            action="rotated",
                            updated_values=_with_audited_accounts(response.model_dump_json(exclude_none=True), data),
                            before_value=existing_key_row.model_dump_json(exclude_none=True),
                        ),
                        user_api_key_dict,
                    )
                )
            )

        # Store the generated key in the secret manager - non-blocking, independent operation
        if response.token_id is not None:
            try:
                initial_secret_name: Final = await KeyManagementEventHooks._existing_secret_name(existing_key_row)
                requested_alias: Final = data.key_alias if data is not None else None
                new_secret_name: Final = response.key_alias or requested_alias or initial_secret_name
                verbose_proxy_logger.info(
                    "Updating secret in secret manager: secret_name=%s",
                    new_secret_name,
                )
                team_id: Final = getattr(existing_key_row, "team_id", None)
                await KeyManagementEventHooks._rotate_virtual_key_in_secret_manager(
                    current_secret_name=initial_secret_name,
                    new_secret_name=new_secret_name,
                    new_secret_value=response.key,
                    team_id=team_id,
                )
                verbose_proxy_logger.info(
                    "Secret updated in secret manager: secret_name=%s",
                    new_secret_name,
                )
            except Exception as e:
                verbose_proxy_logger.warning("Failed to rotate virtual key in secret manager: %s", e)

        # Send key rotated email if configured - non-blocking, independent operation
        try:
            await KeyManagementEventHooks._send_key_rotated_email(
                response=response.model_dump(exclude_none=True),
                existing_key_alias=existing_key_row.key_alias,
            )
        except Exception as e:
            verbose_proxy_logger.warning("Failed to send key rotated email: %s", e)

    @staticmethod
    async def async_key_deleted_hook(
        data: KeyRequest,
        keys_being_deleted: list[LiteLLM_VerificationToken],
        response: Mapping[str, object],
        user_api_key_dict: UserAPIKeyAuth,
        litellm_changed_by: str | None = None,
    ):
        """
        Post /key/delete processing hook

        Handles the following:
        - Storing Audit Logs for key deletion
        """
        KeyManagementEventHooks.create_key_deleted_audit_logs(
            keys_being_deleted=keys_being_deleted,
            user_api_key_dict=user_api_key_dict,
            litellm_changed_by=litellm_changed_by,
        )
        await KeyManagementEventHooks._delete_virtual_keys_from_secret_manager(keys_being_deleted=keys_being_deleted)

    @staticmethod
    def create_key_deleted_audit_logs(
        keys_being_deleted: Sequence["LiteLLM_VerificationToken | prisma_models.LiteLLM_VerificationToken"],
        user_api_key_dict: UserAPIKeyAuth,
        litellm_changed_by: str | None = None,
    ) -> None:
        from litellm.proxy.management_helpers.audit_logs import (
            create_audit_logs_for_updates,
            get_audit_log_changed_by,
            is_audit_logging_enabled,
            track_audit_task,
        )
        from litellm.proxy.proxy_server import litellm_proxy_admin_name

        if not is_audit_logging_enabled():
            return
        changed_by: Final = get_audit_log_changed_by(
            litellm_changed_by=litellm_changed_by,
            user_api_key_dict=user_api_key_dict,
            litellm_proxy_admin_name=litellm_proxy_admin_name,
        )
        key_rows: Final = (
            LiteLLM_VerificationToken.model_validate(key, from_attributes=True) for key in keys_being_deleted
        )
        audit_rows: Final = tuple(
            with_audit_actor(
                LiteLLM_AuditLogs(
                    id=str(uuid.uuid4()),
                    updated_at=datetime.now(timezone.utc),
                    changed_by=changed_by,
                    changed_by_api_key=user_api_key_dict.token,
                    table_name=LitellmTableNames.KEY_TABLE_NAME,
                    object_id=key_row.token,
                    action="deleted",
                    updated_values="{}",
                    before_value=key_row.model_dump_json(exclude_none=True),
                ),
                user_api_key_dict,
            )
            for key_row in key_rows
            if key_row.token is not None
        )
        if not audit_rows:
            return
        track_audit_task(
            asyncio.create_task(
                create_audit_logs_for_updates(audit_rows), name=f"{len(audit_rows)} deleted key audit logs"
            )
        )

    @staticmethod
    async def _store_virtual_key_in_secret_manager(secret_name: str, secret_token: str, team_id: str | None = None):
        """
        Store a virtual key in the secret manager

        Args:
            secret_name: Name of the virtual key
            secret_token: Value of the virtual key (example: $LITELLM_API_KEY)
        """
        if litellm._key_management_settings is not None:
            if litellm._key_management_settings.store_virtual_keys is True:
                from litellm.secret_managers.base_secret_manager import (
                    BaseSecretManager,
                )

                # store the key in the secret manager
                if isinstance(litellm.secret_manager_client, BaseSecretManager):
                    tags: Final = getattr(litellm._key_management_settings, "tags", None)
                    description: Final = getattr(litellm._key_management_settings, "description", None)
                    optional_params: Final = await KeyManagementEventHooks._get_secret_manager_optional_params(team_id)
                    verbose_proxy_logger.debug(
                        "Creating secret with %s and tags=%s and description=%s", secret_name, tags, description
                    )

                    await litellm.secret_manager_client.async_write_secret(
                        secret_name=KeyManagementEventHooks._get_secret_name(secret_name),
                        description=description,
                        secret_value=secret_token,
                        tags=tags,
                        optional_params=optional_params,
                    )

    @staticmethod
    async def _rotate_virtual_key_in_secret_manager(
        current_secret_name: str,
        new_secret_name: str,
        new_secret_value: str,
        team_id: str | None = None,
    ):
        """
        Update a virtual key in the secret manager

        Args:
            current_secret_name: Current name of the virtual key
            new_secret_name: New name of the virtual key
            new_secret_value: New value of the virtual key (example: $LITELLM_API_KEY)
            team_id: Optional team ID to get team-specific secret manager settings
        """
        secret_manager: Final = KeyManagementEventHooks.stored_virtual_key_secret_manager()
        if secret_manager is None:
            return
        optional_params: Final = await KeyManagementEventHooks._get_secret_manager_optional_params(team_id)
        await secret_manager.async_rotate_secret(
            current_secret_name=KeyManagementEventHooks._get_secret_name(current_secret_name),
            new_secret_name=KeyManagementEventHooks._get_secret_name(new_secret_name),
            new_secret_value=new_secret_value,
            optional_params=optional_params,
        )

    @staticmethod
    def stored_virtual_key_secret_manager() -> BaseSecretManager | None:
        """
        The secret manager client that stores virtual keys, or None when virtual keys are not stored in one
        """
        if litellm._key_management_settings is None or litellm._key_management_settings.store_virtual_keys is not True:
            return None
        if not isinstance(litellm.secret_manager_client, BaseSecretManager):
            return None
        return litellm.secret_manager_client

    @staticmethod
    async def _rename_virtual_key_in_secret_manager(
        current_secret_name: str,
        new_secret_name: str,
        team_id: str | None = None,
    ) -> None:
        """
        Move a virtual key to a new secret name, keeping its current value

        Args:
            current_secret_name: Current name of the virtual key
            new_secret_name: New name of the virtual key
            team_id: Optional team ID to get team-specific secret manager settings
        """
        secret_manager: Final = KeyManagementEventHooks.stored_virtual_key_secret_manager()
        if secret_manager is None:
            return
        optional_params: Final = await KeyManagementEventHooks._get_secret_manager_optional_params(team_id)
        current_secret_value: Final = await secret_manager.async_read_secret(
            secret_name=KeyManagementEventHooks._get_secret_name(current_secret_name),
            optional_params=optional_params,
        )
        if current_secret_value is None:
            verbose_proxy_logger.warning(
                "Secret %s not found in secret manager, skipping rename to %s", current_secret_name, new_secret_name
            )
            return
        verbose_proxy_logger.info(
            "Renaming secret in secret manager: current_secret_name=%s new_secret_name=%s",
            current_secret_name,
            new_secret_name,
        )
        await secret_manager.async_rotate_secret(
            current_secret_name=KeyManagementEventHooks._get_secret_name(current_secret_name),
            new_secret_name=KeyManagementEventHooks._get_secret_name(new_secret_name),
            new_secret_value=current_secret_value,
            optional_params=optional_params,
        )

    @staticmethod
    def _get_secret_name(secret_name: str) -> str:
        if litellm._key_management_settings.prefix_for_stored_virtual_keys.endswith("/"):
            return f"{litellm._key_management_settings.prefix_for_stored_virtual_keys}{secret_name}"
        else:
            return f"{litellm._key_management_settings.prefix_for_stored_virtual_keys}/{secret_name}"

    @staticmethod
    async def _existing_secret_name(key: LiteLLM_VerificationToken) -> str:
        if key.key_alias:
            return key.key_alias
        key_id: Final = attribute_or_none(key, "key_id")
        if isinstance(key_id, str) and KeyManagementEventHooks.stored_virtual_key_secret_manager() is not None:
            from litellm.proxy.proxy_server import prisma_client

            if prisma_client is not None:
                initial: Final = await DeletedVerificationTokenRepository(
                    prisma_client, use_writer=True
                ).table.find_first(where={"key_id": key_id}, order={"deleted_at": "asc"})
                if initial is not None:
                    return f"virtual-key-{initial.token}"
        return f"virtual-key-{key.token}"

    @staticmethod
    async def _delete_virtual_keys_from_secret_manager(
        keys_being_deleted: list[LiteLLM_VerificationToken],
    ):
        """
        Deletes virtual keys from the secret manager

        Args:
            keys_being_deleted: List of keys being deleted, this is passed down from the /key/delete operation
        """
        if litellm._key_management_settings is not None:
            if litellm._key_management_settings.store_virtual_keys is True:
                from litellm.secret_managers.base_secret_manager import (
                    BaseSecretManager,
                )

                if isinstance(litellm.secret_manager_client, BaseSecretManager):
                    team_settings_cache: Final[dict[str | None, dict[object, object] | None]] = {}
                    for key in keys_being_deleted:
                        if not key.key_alias and not key.token:
                            verbose_proxy_logger.warning(
                                "Skipping deletion from secret manager because the key has no alias or token ID."
                            )
                            continue
                        team_id = getattr(key, "team_id", None)
                        if team_id not in team_settings_cache:
                            team_settings_cache[
                                team_id
                            ] = await KeyManagementEventHooks._get_secret_manager_optional_params(team_id)
                        optional_params = team_settings_cache[team_id]
                        await litellm.secret_manager_client.async_delete_secret(
                            secret_name=KeyManagementEventHooks._get_secret_name(
                                await KeyManagementEventHooks._existing_secret_name(key)
                            ),
                            optional_params=optional_params,
                        )

    @staticmethod
    async def _get_secret_manager_optional_params(
        team_id: str | None,
    ) -> dict[object, object] | None:
        if team_id is None:
            return None

        try:
            from litellm.proxy import proxy_server as proxy_server_module
            from litellm.proxy.proxy_server import prisma_client
        except ImportError:
            return None

        user_api_key_cache: Final = (
            proxy_server_module.user_api_key_cache if hasattr(proxy_server_module, "user_api_key_cache") else None
        )

        if prisma_client is None or user_api_key_cache is None:
            return None

        try:
            from litellm.proxy.auth.auth_checks import get_team_object

            team_obj: Final = await get_team_object(
                team_id=team_id,
                prisma_client=prisma_client,
                user_api_key_cache=user_api_key_cache,
            )
        except Exception as exc:  # pragma: no cover - defensive logging
            verbose_proxy_logger.debug("Unable to load team metadata for team_id=%s: %s", team_id, exc)
            return None

        raw_metadata: Final = attribute_or_none(team_obj, "metadata")
        if raw_metadata is None:
            return None

        metadata: Final = (
            raw_metadata.model_dump() if has_attributes(raw_metadata, _ModelDumpable, "model_dump") else raw_metadata
        )

        if not isinstance(metadata, dict):
            return None

        team_settings: Final = metadata.get("secret_manager_settings")
        if isinstance(team_settings, dict) and team_settings:
            return dict(team_settings)

        return None

    @staticmethod
    def _is_email_sending_enabled() -> bool:
        """
        Check if email sending is enabled via v2 enterprise loggers or v0 alerting config.

        Returns True only if email is actually configured, preventing any email
        processing when the user has not opted in.
        """
        # Check v2 enterprise email loggers
        try:
            from litellm_enterprise.enterprise_callbacks.send_emails.base_email import (
                BaseEmailLogger,
            )

            initialized_email_loggers: Final = litellm.logging_callback_manager.get_custom_loggers_for_type(
                callback_type=BaseEmailLogger
            )
            if len(initialized_email_loggers) > 0:
                return True
        except ImportError:
            pass

        # Check v0 alerting config
        from litellm.proxy.proxy_server import general_settings

        if "email" in general_settings.get("alerting", []):
            return True

        return False

    @staticmethod
    async def send_key_created_email(response: GenerateKeyResponse, *, await_delivery: bool = False) -> bool:
        return await KeyManagementEventHooks._send_key_created_email(
            response.model_dump(exclude_none=True), await_delivery=await_delivery, virtual_key=response.key
        )

    @staticmethod
    async def _send_key_created_email(
        response: dict, *, await_delivery: bool = False, virtual_key: str | None = None
    ) -> bool:
        """
        Send key created email if email sending is enabled.

        Returns whether an email integration took the email. Raises when that integration fails to send it.
        """
        # Early exit if email is not enabled
        if not KeyManagementEventHooks._is_email_sending_enabled():
            verbose_proxy_logger.debug("Email sending not enabled, skipping key created email")
            return False

        from litellm.proxy.proxy_server import general_settings, proxy_logging_obj

        ##########################
        # v2 integration for emails (enterprise)
        ##########################
        try:
            from litellm_enterprise.enterprise_callbacks.send_emails.base_email import (
                BaseEmailLogger,
            )
            from litellm_enterprise.types.enterprise_callbacks.send_emails import (
                SendKeyCreatedEmailEvent,
            )

            initialized_email_loggers: Final = litellm.logging_callback_manager.get_custom_loggers_for_type(
                callback_type=BaseEmailLogger
            )
            if len(initialized_email_loggers) > 0:
                event = SendKeyCreatedEmailEvent(
                    virtual_key=response.get("key", ""),
                    event="key_created",
                    event_group=Litellm_EntityType.KEY,
                    event_message="API Key Created",
                    token=response.get("token", ""),
                    spend=response.get("spend", 0.0),
                    max_budget=response.get("max_budget", 0.0),
                    user_id=response.get("user_id", None),
                    team_id=response.get("team_id", "Default Team"),
                    key_alias=response.get("key_alias", None),
                )

                async def _failure(email_logger: CustomLogger) -> Exception | None:
                    if not isinstance(email_logger, BaseEmailLogger):
                        return None
                    try:
                        await email_logger.send_key_created_email(
                            send_key_created_email_event=event,
                            await_delivery=await_delivery,
                        )
                    except Exception as e:  # noqa: BLE001  # one provider failing must not stop the others
                        return e
                    return None

                failures: Final = tuple([await _failure(email_logger) for email_logger in initialized_email_loggers])
                undelivered: Final = tuple(failure for failure in failures if failure is not None)
                if undelivered and len(undelivered) == len(failures):
                    raise undelivered[0]
                return True
        except ImportError:
            pass

        ##########################
        # v0 integration for emails
        ##########################
        if "email" in general_settings.get("alerting", []):
            from litellm.proxy._types import WebhookEvent

            event = WebhookEvent(
                event="key_created",
                event_group=Litellm_EntityType.KEY,
                event_message="API Key Created",
                token=response.get("token", ""),
                spend=response.get("spend", 0.0),
                max_budget=response.get("max_budget", 0.0),
                user_id=response.get("user_id", None),
                team_id=response.get("team_id", "Default Team"),
                key_alias=response.get("key_alias", None),
            )
            # If user configured email alerting - send an Email letting their end-user know the key was created
            delivery: Final = proxy_logging_obj.slack_alerting_instance.send_key_created_or_user_invited_email(
                webhook_event=event,
                virtual_key=virtual_key,
            )
            if not await_delivery:
                asyncio.create_task(delivery)
            elif not await delivery:
                raise ValueError("The email alerting integration could not deliver the email, see the proxy logs")
            return True
        return False

    @staticmethod
    async def _send_key_rotated_email(response: dict[str, object], existing_key_alias: str | None):
        """
        Send key rotated email if email sending is enabled.

        This method is non-blocking - it will return silently if email is not
        configured, and will log warnings instead of raising exceptions on failure.
        """
        # Early exit if email is not enabled
        if not KeyManagementEventHooks._is_email_sending_enabled():
            verbose_proxy_logger.debug("Email sending not enabled, skipping key rotated email")
            return

        try:
            from litellm_enterprise.enterprise_callbacks.send_emails.base_email import (
                BaseEmailLogger,
            )
        except ImportError:
            # Enterprise package not installed - v0 doesn't support key rotated email
            verbose_proxy_logger.debug("Enterprise package not installed, skipping key rotated email")
            return

        try:
            from litellm_enterprise.types.enterprise_callbacks.send_emails import (
                SendKeyRotatedEmailEvent,
            )
        except ImportError:
            verbose_proxy_logger.debug("Enterprise types not available, skipping key rotated email")
            return

        event: Final = SendKeyRotatedEmailEvent(
            virtual_key=response.get("key", ""),
            event="key_rotated",
            event_group=Litellm_EntityType.KEY,
            event_message="API Key Rotated",
            token=response.get("token", ""),
            spend=response.get("spend", 0.0),
            max_budget=response.get("max_budget", 0.0),
            user_id=response.get("user_id", None),
            team_id=response.get("team_id", "Default Team"),
            key_alias=response.get("key_alias", existing_key_alias),
        )

        ##########################
        # v2 integration for emails
        ##########################
        initialized_email_loggers: Final = litellm.logging_callback_manager.get_custom_loggers_for_type(
            callback_type=BaseEmailLogger
        )
        if len(initialized_email_loggers) > 0:
            for email_logger in initialized_email_loggers:
                if isinstance(email_logger, BaseEmailLogger):
                    await email_logger.send_key_rotated_email(
                        send_key_rotated_email_event=event,
                    )
