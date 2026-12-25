# litellm/proxy/guardrails/guardrail_registry.py

import asyncio
import importlib
import inspect
import os
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from itertools import chain, count
from types import MappingProxyType
from typing import TYPE_CHECKING, Final, Literal, Optional, Protocol, TypeAlias, TypeVar, cast

from pydantic import BaseModel, TypeAdapter, ValidationError
from typing_extensions import TypedDict

import litellm
from litellm import Router
from litellm._logging import verbose_proxy_logger
from litellm._uuid import uuid
from litellm.constants import DEFAULT_MAX_RECURSE_DEPTH, GUARDRAIL_ROTATION_ATTEMPTS
from litellm.integrations.custom_guardrail import CustomGuardrail
from litellm.integrations.custom_logger import CustomLogger
from litellm.litellm_core_utils.core_helpers import as_str_mapping, attribute_or_none, keyword_arguments, subscript
from litellm.litellm_core_utils.safe_json_dumps import safe_dumps
from litellm.llms.base_llm.guardrail_translation.utils import (
    effective_scan_only_tool_results_for_guardrail,
    effective_skip_tool_message_for_guardrail,
)
from litellm.proxy.auth.master_key_boot_check import SALT_KEY_ENV_VAR
from litellm.proxy.common_utils.callback_utils import CALLBACK_VAR_ENCRYPTED_PREFIX, is_sensitive_callback_key
from litellm.proxy.common_utils.encrypt_decrypt_utils import decrypt_value_helper, encrypt_value_helper
from litellm.proxy.common_utils.fips import fips_mode_active
from litellm.proxy.guardrails.guardrail_hooks.bedrock_guardrails import (
    BedrockGuardrail,
)
from litellm.proxy.guardrails.guardrail_hooks.grayswan import (
    GraySwanGuardrail,
)
from litellm.proxy.guardrails.guardrail_hooks.grayswan import (
    initialize_guardrail as initialize_grayswan,
)
from litellm.proxy.guardrails.guardrail_hooks.lakera_ai import lakeraAI_Moderation
from litellm.proxy.guardrails.guardrail_hooks.lakera_ai_v2 import LakeraAIGuardrail
from litellm.proxy.guardrails.guardrail_hooks.presidio import (  # noqa: F401  # legacy module exports
    OPTIONAL_PresidioPIIMasking,
    _OPTIONAL_PresidioPIIMasking,  # pyright: ignore[reportPrivateUsage,reportUnusedImport]  # backwards-compatible package export
)
from litellm.proxy.guardrails.guardrail_hooks.tool_permission import (
    ToolPermissionGuardrail,
)
from litellm.proxy.types_utils.utils import get_instance_fn, load_local_module
from litellm.proxy.utils import PrismaClient, load_balanced_callbacks
from litellm.repositories.prisma_protocols import TableActions
from litellm.repositories.table_repositories import GuardrailsRepository
from litellm.secret_managers.main import get_secret
from litellm.types.guardrails import (
    Guardrail,
    GuardrailEventHooks,
    LakeraCategoryThresholds,
    LitellmParams,
    SupportedGuardrailIntegrations,
    with_tolerated_stream_scope,
)

from .guardrail_hooks.llm_as_a_judge import (
    initialize_guardrail as initialize_llm_as_a_judge,
)
from .guardrail_initializers import (
    configured_event_hooks,
    initialize_bedrock,
    initialize_hide_secrets,
    initialize_lakera,
    initialize_lakera_v2,
    initialize_presidio,
    initialize_tool_permission,
)

if TYPE_CHECKING:
    from prisma import models as prisma_models


class CustomGuardrailPathError(Exception):
    """Deliberately not a ValueError or TypeError: a config-file guardrail path that names an instance instead of a
    class must stop startup instead of being skipped by init_guardrails_v2."""


def _class_path(instance_path: str, cls: type) -> str:
    entry_module: Final = instance_path.rsplit(".", 1)[0]
    module: Final = entry_module if entry_module.endswith(f"/{cls.__module__}") else cls.__module__
    return f"{module}.{cls.__name__}"


def _constructor_note(cls: type) -> str:
    try:
        inspect.signature(cls).bind_partial(guardrail_name="", event_hook=None, default_on=False)
    except TypeError:
        return (
            f" {cls.__name__}.__init__ does not accept them, so give it **kwargs and pass those to "
            "super().__init__, or the proxy will skip the guardrail."
        )
    return ""


def _guardrail_path_error(
    guardrail_name: str, guardrail_path: str, resolved: object
) -> CustomGuardrailPathError | None:
    if callable(resolved):
        return None
    if isinstance(resolved, CustomGuardrail):
        return CustomGuardrailPathError(
            f"Guardrail '{guardrail_name}' sets guardrail: {guardrail_path}, which is a {type(resolved).__name__} "
            "instance, but the proxy builds each guardrail itself and needs the class. Point it at the class, e.g. "
            f"`guardrail: {_class_path(guardrail_path, type(resolved))}`. The proxy calls it with guardrail_name, "
            "event_hook, default_on, and this guardrail's other litellm_params as keyword arguments, so set any "
            f"constructor arguments under litellm_params.{_constructor_note(type(resolved))}"
        )
    if isinstance(resolved, CustomLogger):
        return CustomGuardrailPathError(
            f"Guardrail '{guardrail_name}' sets guardrail: {guardrail_path}, which is a {type(resolved).__name__} "
            "instance. It is a CustomLogger but not a CustomGuardrail, so it does not work as a guardrail. "
            f"To run it on every request, list `{guardrail_path}` under litellm_settings.callbacks instead. "
            "To run it as a guardrail, subclass CustomGuardrail and point guardrail: at that class."
        )
    return CustomGuardrailPathError(
        f"Guardrail '{guardrail_name}' sets guardrail: {guardrail_path}, which is a {type(resolved).__name__} "
        "value, but the proxy builds each guardrail itself and needs a CustomGuardrail class."
    )


class _GuardrailRowLike(Protocol):
    @property
    def guardrail_id(self) -> str: ...
    def __iter__(self) -> Iterator[tuple[str, object]]: ...


def _guardrail_table(
    prisma_client: PrismaClient, *, use_writer: bool = False
) -> "TableActions[prisma_models.LiteLLM_GuardrailsTable]":
    """Typed view of the guardrails table actions exposed by the Prisma repository."""
    return GuardrailsRepository(prisma_client, use_writer=use_writer).table


class GuardrailChangedMeanwhileError(Exception):
    """Someone else saved this guardrail after it was read, so writing the whole row would undo their change."""


class GuardrailNotFoundError(Exception):
    """The guardrail a save was conditioned on was deleted after it was read."""


_VERSION_STEP: Final = timedelta(milliseconds=1)
_SAME_MILLISECOND_ATTEMPTS: Final = 5


def _version_now() -> datetime:
    """Now, cut to the millisecond the ``updated_at`` column keeps."""
    now: Final = datetime.now(timezone.utc)
    return now.replace(microsecond=now.microsecond // 1000 * 1000)


def _version_after(stored: object) -> datetime:
    """A version later than ``stored``, so a save never leaves the row at the version someone else read."""
    now: Final = _version_now()
    if not isinstance(stored, datetime):
        return now
    earliest: Final = (stored if stored.tzinfo else stored.replace(tzinfo=timezone.utc)) + _VERSION_STEP
    return max(now, earliest)


_JSON_OBJECT: Final = TypeAdapter(dict[str, object])
_JSON_ARRAY: Final = TypeAdapter(list[object])


def _as_json_object(value: object) -> dict[str, object] | None:
    if not isinstance(value, Mapping):
        return None
    try:
        return _JSON_OBJECT.validate_python(value)
    except ValidationError:
        return None


def _as_json_array(value: object) -> list[object] | None:
    return _JSON_ARRAY.validate_python(value) if isinstance(value, list) else None


class _CategoryThresholdFields(TypedDict, total=False, extra_items=object):
    pass


def _extra_param_items(litellm_params: LitellmParams) -> Iterable[tuple[str, object]]:
    return (
        litellm_params.model_dump(exclude_none=True).items()
        if hasattr(litellm_params, "model_dump")
        else iter(litellm_params)
        if litellm_params
        else ()
    )


def contains_encrypted_marker(value: object, depth: int = 0) -> bool:
    """True if any string in value, at any JSON depth, starts with the encrypted-value prefix."""
    if depth > DEFAULT_MAX_RECURSE_DEPTH:
        return False
    if isinstance(value, str):
        return value.startswith(CALLBACK_VAR_ENCRYPTED_PREFIX)
    json_object: Final = _as_json_object(value)
    if json_object is not None:
        return any(contains_encrypted_marker(v, depth + 1) for v in json_object.values())
    json_array: Final = _as_json_array(value)
    return json_array is not None and any(contains_encrypted_marker(item, depth + 1) for item in json_array)


def _encrypted_param(key: str, value: object, new_encryption_key: str | None, depth: int = 0) -> object:
    if depth > DEFAULT_MAX_RECURSE_DEPTH:
        return value
    json_object: Final = _as_json_object(value)
    if json_object is not None:
        return {k: _encrypted_param(k, v, new_encryption_key, depth + 1) for k, v in json_object.items()}
    json_array: Final = _as_json_array(value)
    if json_array is not None:
        return [_encrypted_param(key, item, new_encryption_key, depth + 1) for item in json_array]
    if not (
        isinstance(value, str)
        and value
        and is_sensitive_callback_key(key)
        and not value.startswith(CALLBACK_VAR_ENCRYPTED_PREFIX)
    ):
        return value
    try:
        return CALLBACK_VAR_ENCRYPTED_PREFIX + encrypt_value_helper(value, new_encryption_key=new_encryption_key)
    except Exception:  # no salt key or master key configured: store the value as written
        if fips_mode_active():
            raise
        return value


def _decrypted_param(key: str, value: object, depth: int = 0) -> object:
    if depth > DEFAULT_MAX_RECURSE_DEPTH:
        return value
    json_object: Final = _as_json_object(value)
    if json_object is not None:
        return {k: _decrypted_param(k, v, depth + 1) for k, v in json_object.items()}
    json_array: Final = _as_json_array(value)
    if json_array is not None:
        return [_decrypted_param(key, item, depth + 1) for item in json_array]
    if not (isinstance(value, str) and value.startswith(CALLBACK_VAR_ENCRYPTED_PREFIX)):
        return value
    decrypted: Final = decrypt_value_helper(
        value.removeprefix(CALLBACK_VAR_ENCRYPTED_PREFIX),
        key=key,
        exception_type="debug",
        return_original_value=False,
    )
    return value if decrypted is None else decrypted


def encrypt_guardrail_litellm_params(
    litellm_params: Mapping[str, object], new_encryption_key: str | None = None
) -> dict[str, object]:
    """Encrypt every string stored under a sensitive key (at any dict depth) for the guardrails table."""
    return {key: _encrypted_param(key, value, new_encryption_key) for key, value in litellm_params.items()}


def decrypt_guardrail_litellm_params(litellm_params: Mapping[str, object]) -> dict[str, object]:
    """Decrypt values written by encrypt_guardrail_litellm_params; plaintext values pass through unchanged."""
    return {key: _decrypted_param(key, value) for key, value in litellm_params.items()}


class MountedGuardrailError(ValueError):
    pass


class _StoredGuardrail(dict[str, object]):
    def __init__(self, fields: Mapping[str, object], activation: object) -> None:
        super().__init__(fields)
        self.activated_mounted_class: Final = activation if isinstance(activation, str) else None


def _activation(guardrail: object) -> str | None:
    return guardrail.activated_mounted_class if isinstance(guardrail, _StoredGuardrail) else None


def mounted_guardrail_class(guardrail: Guardrail) -> str | None:
    params: Final = guardrail["litellm_params"]
    mapping: Final = as_str_mapping(params)
    provider: Final = mapping.get("guardrail") if mapping is not None else params.guardrail
    return (
        provider
        if isinstance(provider, str) and "." in provider and provider not in guardrail_initializer_registry
        else None
    )


@dataclass(frozen=True, slots=True)
class _PreparedMountedGuardrail:
    class_name: str
    params: LitellmParams
    callback: CustomGuardrail


def guardrail_from_db_row(row: Iterable[tuple[str, object]]) -> Guardrail:
    fields: Final = dict(row)
    stored_params: Final = _as_json_object(fields.get("litellm_params"))
    public_fields: Final = {key: value for key, value in fields.items() if key != "activated_mounted_class"}
    decrypted: Final = (
        {**public_fields, "litellm_params": decrypt_guardrail_litellm_params(stored_params)}
        if stored_params is not None
        else public_fields
    )
    stored: Final = _StoredGuardrail(decrypted, fields.get("activated_mounted_class"))
    return cast(Guardrail, stored)  # cast-ok: Prisma rows carry the Guardrail fields plus server-owned state


def _team_guardrails_resolve_env_references() -> bool:
    from litellm.proxy.proxy_server import general_settings_view

    return general_settings_view().get("team_guardrails_resolve_os_environ") is True


def _team_scope(team_id: object) -> str | None:
    if not team_id:
        return None
    from litellm.proxy.proxy_server import general_settings_view

    applies_to_all_teams: Final = general_settings_view().get("team_guardrails_apply_to_all_teams") is True
    return None if applies_to_all_teams else str(team_id)


def _apply_team_origin(callback: CustomGuardrail, team_id: object) -> None:
    callback.team_id = _team_scope(team_id)  # rebind-ok: records the team on the guardrail being loaded
    callback.team_submitted = bool(team_id)  # rebind-ok: records the team on the guardrail being loaded


async def _rotate_guardrail_row(
    prisma_client: PrismaClient,
    row: "prisma_models.LiteLLM_GuardrailsTable | None",
    encryption_key: str,
    attempts_left: int = GUARDRAIL_ROTATION_ATTEMPTS,
) -> int:
    """Re-encrypt one row's params under encryption_key with a compare-and-set on updated_at.
    A row edited since it was read is re-read and retried, up to attempts_left writes. Returns 1 when rewritten."""
    if row is None or not isinstance(row.litellm_params, Mapping):
        return 0
    rotated_params: Final = encrypt_guardrail_litellm_params(
        decrypt_guardrail_litellm_params(row.litellm_params), new_encryption_key=encryption_key
    )
    if rotated_params == row.litellm_params:
        return 0
    if await _guardrail_table(prisma_client).update_many(
        where={"guardrail_id": row.guardrail_id, "updated_at": row.updated_at},
        data={"litellm_params": safe_dumps(rotated_params)},
    ):
        return 1
    if attempts_left <= 1:
        verbose_proxy_logger.warning(
            "Guardrail %s kept changing during master key rotation; its secrets were not re-encrypted",
            row.guardrail_id,
        )
        return 0
    latest_row: Final = await _guardrail_table(prisma_client).find_unique(where={"guardrail_id": row.guardrail_id})
    return await _rotate_guardrail_row(prisma_client, latest_row, encryption_key, attempts_left - 1)


guardrail_initializer_registry: Final[
    dict[str, Callable[..., CustomGuardrail | Sequence[CustomGuardrail] | None] | None]
] = {
    SupportedGuardrailIntegrations.BEDROCK.value: initialize_bedrock,
    SupportedGuardrailIntegrations.LAKERA.value: initialize_lakera,
    SupportedGuardrailIntegrations.LAKERA_V2.value: initialize_lakera_v2,
    SupportedGuardrailIntegrations.PRESIDIO.value: initialize_presidio,
    SupportedGuardrailIntegrations.HIDE_SECRETS.value: initialize_hide_secrets,
    SupportedGuardrailIntegrations.TOOL_PERMISSION.value: initialize_tool_permission,
    SupportedGuardrailIntegrations.GRAYSWAN.value: initialize_grayswan,
    SupportedGuardrailIntegrations.LLM_AS_A_JUDGE.value: initialize_llm_as_a_judge,
}

CONFIG_GUARDRAIL_ID_NAMESPACE: Final = uuid.UUID("625f63f4-935a-50e5-98b5-fbe77babc74a")

GuardrailCallbacks: TypeAlias = tuple[CustomGuardrail, ...]

guardrail_class_registry: Final[dict[str, type[CustomGuardrail]]] = {
    SupportedGuardrailIntegrations.BEDROCK.value: BedrockGuardrail,
    SupportedGuardrailIntegrations.GRAYSWAN.value: GraySwanGuardrail,
    SupportedGuardrailIntegrations.LAKERA.value: lakeraAI_Moderation,
    SupportedGuardrailIntegrations.LAKERA_V2.value: LakeraAIGuardrail,
    SupportedGuardrailIntegrations.PRESIDIO.value: OPTIONAL_PresidioPIIMasking,
    SupportedGuardrailIntegrations.TOOL_PERMISSION.value: ToolPermissionGuardrail,
}


def get_guardrail_initializer_from_hooks() -> dict[str, Callable[..., CustomGuardrail] | None]:
    """
    Get guardrail initializers by discovering them from the guardrail_hooks directory structure.

    Scans the guardrail_hooks directory for subdirectories containing __init__.py files
    with either guardrail_initializer_registry or initialize_guardrail functions.

    Returns:
        Dict[str, Callable]: A dictionary mapping guardrail types to their initializer functions
    """
    discovered_initializers: Final[dict[str, Callable[..., CustomGuardrail] | None]] = {}

    try:
        # Get the path to the guardrail_hooks directory
        current_dir: Final = os.path.dirname(__file__)
        hooks_dir: Final = os.path.join(current_dir, "guardrail_hooks")

        if not os.path.exists(hooks_dir):
            verbose_proxy_logger.debug("guardrail_hooks directory not found")
            return discovered_initializers

        # Scan each subdirectory in guardrail_hooks
        for item in os.listdir(hooks_dir):
            item_path = os.path.join(hooks_dir, item)

            # Skip files and __pycache__ directories
            if not os.path.isdir(item_path) or item.startswith("__"):
                continue

            # Check if the directory has an __init__.py file
            init_file = os.path.join(item_path, "__init__.py")
            if not os.path.exists(init_file):
                continue

            module_path = f"litellm.proxy.guardrails.guardrail_hooks.{item}"
            try:
                # Import the module
                verbose_proxy_logger.debug("Discovering guardrails in: %s", module_path)

                module = importlib.import_module(module_path)

                # Check for guardrail_initializer_registry dictionary
                if hasattr(module, "guardrail_initializer_registry"):
                    registry: Mapping[str, Callable[..., CustomGuardrail]] | None = getattr(
                        module, "guardrail_initializer_registry", None
                    )
                    if isinstance(registry, dict):
                        discovered_initializers.update(registry)
                        verbose_proxy_logger.debug(
                            "Found guardrail_initializer_registry in %s: %s", module_path, list(registry.keys())
                        )

                # Check for standalone initialize_guardrail function (fallback for directory-based guardrails)
                elif hasattr(module, "initialize_guardrail"):
                    # For directories with just initialize_guardrail, use the directory name as the key
                    initialize_fn: Callable[..., CustomGuardrail] | None = getattr(module, "initialize_guardrail", None)
                    discovered_initializers[item] = initialize_fn
                    verbose_proxy_logger.debug("Found initialize_guardrail function in %s", module_path)

            except ImportError as e:
                verbose_proxy_logger.error("Could not import %s: %s", module_path, e)
                continue
            except Exception as e:
                verbose_proxy_logger.error("Error processing %s: %s", module_path, e)
                continue

        verbose_proxy_logger.debug(
            "Discovered %s guardrail initializers: %s",
            len(discovered_initializers),
            list(discovered_initializers.keys()),
        )

    except Exception as e:
        verbose_proxy_logger.error("Error discovering guardrail initializers: %s", e)

    return discovered_initializers


def get_guardrail_class_from_hooks() -> dict[str, type[CustomGuardrail]]:
    """
    Get guardrail classes by discovering them from the guardrail_hooks directory structure.
    """
    """
    Get guardrail initializers by discovering them from the guardrail_hooks directory structure.

    Scans the guardrail_hooks directory for subdirectories containing __init__.py files
    with either guardrail_initializer_registry or initialize_guardrail functions.

    Returns:
        Dict[str, Callable]: A dictionary mapping guardrail types to their initializer functions
    """
    discovered_classes: Final[dict[str, type[CustomGuardrail]]] = {}

    try:
        # Get the path to the guardrail_hooks directory
        current_dir: Final = os.path.dirname(__file__)
        hooks_dir: Final = os.path.join(current_dir, "guardrail_hooks")

        if not os.path.exists(hooks_dir):
            verbose_proxy_logger.debug("guardrail_hooks directory not found")
            return discovered_classes

        # Scan each subdirectory in guardrail_hooks
        for item in os.listdir(hooks_dir):
            item_path = os.path.join(hooks_dir, item)

            # Skip files and __pycache__ directories
            if not os.path.isdir(item_path) or item.startswith("__"):
                continue

            # Check if the directory has an __init__.py file
            init_file = os.path.join(item_path, "__init__.py")

            if not os.path.exists(init_file):
                continue

            module_path = f"litellm.proxy.guardrails.guardrail_hooks.{item}"

            try:
                # Import the module
                verbose_proxy_logger.debug("Discovering guardrails in: %s", module_path)

                module = importlib.import_module(module_path)

                # Check for guardrail_initializer_registry dictionary
                if hasattr(module, "guardrail_class_registry"):
                    registry: Mapping[str, type[CustomGuardrail]] | None = getattr(
                        module, "guardrail_class_registry", None
                    )
                    if isinstance(registry, dict):
                        discovered_classes.update(registry)

            except ImportError as e:
                verbose_proxy_logger.debug("Could not import %s: %s", module_path, e)
                continue
            except Exception as e:
                verbose_proxy_logger.exception("Error processing %s: %s", module_path, e)
                continue

    except Exception as e:
        verbose_proxy_logger.error("Error discovering guardrail initializers: %s", e)

    return discovered_classes


guardrail_class_registry.update(get_guardrail_class_from_hooks())


# Merge with dynamically discovered guardrail initializers
_discovered_initializers: Final = get_guardrail_initializer_from_hooks()

guardrail_initializer_registry.update(_discovered_initializers)


class GuardrailRegistry:
    """
    Registry for guardrails

    Handles adding, removing, and getting guardrails in DB + in memory
    """

    def __init__(self):
        pass

    ###########################################################
    ########### In memory management helpers for guardrails ###########
    ############################################################
    def get_initialized_guardrail_callback(self, guardrail_name: str) -> CustomGuardrail | None:
        """
        Returns the initialized guardrail callback for a given guardrail name
        """
        active_guardrails: Final = litellm.logging_callback_manager.get_custom_loggers_for_type(
            callback_type=CustomGuardrail
        )
        named: Final = tuple(
            active_guardrail
            for active_guardrail in active_guardrails
            if isinstance(active_guardrail, CustomGuardrail) and active_guardrail.guardrail_name == guardrail_name
        )
        return next(
            (
                picked
                for picked in load_balanced_callbacks(named, lambda _copy: True)
                if isinstance(picked, CustomGuardrail) and picked.guardrail_name == guardrail_name
            ),
            None,
        )

    ###########################################################
    ########### DB management helpers for guardrails ###########
    ############################################################
    async def add_guardrail_to_db(
        self, guardrail: Guardrail, prisma_client: PrismaClient, *, activated_mounted_class: str | None = None
    ):
        """
        Add a guardrail to the database
        """
        try:
            guardrail_name: Final = guardrail.get("guardrail_name")
            # Properly serialize LitellmParams Pydantic model to dict
            litellm_params_obj: Final = guardrail.get("litellm_params", {})
            if hasattr(litellm_params_obj, "model_dump"):
                litellm_params_dict = litellm_params_obj.model_dump()
            else:
                litellm_params_dict = dict(litellm_params_obj) if litellm_params_obj else {}
            litellm_params: Final[str] = safe_dumps(encrypt_guardrail_litellm_params(litellm_params_dict))
            guardrail_info: Final[str] = safe_dumps(guardrail.get("guardrail_info", {}))

            # Create guardrail in DB
            created_guardrail: Final[_GuardrailRowLike] = await _guardrail_table(prisma_client).create(
                data={
                    "guardrail_name": guardrail_name,
                    **(
                        {"activated_mounted_class": activated_mounted_class}
                        if activated_mounted_class is not None
                        else {}
                    ),
                    "litellm_params": litellm_params,
                    "guardrail_info": guardrail_info,
                    "created_at": datetime.now(timezone.utc),
                    "updated_at": datetime.now(timezone.utc),
                }
            )

            # Add guardrail_id to the returned guardrail object
            saved: Final[Guardrail] = {**guardrail, "guardrail_id": created_guardrail.guardrail_id}
            return saved
        except Exception as e:
            raise Exception(f"Error adding guardrail to DB: {e}")

    async def delete_guardrail_from_db(self, guardrail_id: str, prisma_client: PrismaClient):
        """
        Delete a guardrail from the database
        """
        try:
            # Delete from DB
            await _guardrail_table(prisma_client).delete(where={"guardrail_id": guardrail_id})

            return {"message": f"Guardrail {guardrail_id} deleted successfully"}
        except Exception as e:
            raise Exception(f"Error deleting guardrail from DB: {e}")

    async def update_guardrail_in_db(
        self,
        guardrail_id: str,
        guardrail: Guardrail,
        prisma_client: PrismaClient,
        *,
        activated_mounted_class: str | None = None,
        preserve_activation: bool = False,
        expected_updated_at: object = None,
    ):
        """
        Update a guardrail in the database

        With ``expected_updated_at``, only while the stored row is still the one that was read then. The answer
        carries the ``updated_at`` saved here, so undoing this save never matches a later one.
        """
        activation: Final = activated_mounted_class or _activation(guardrail)
        try:
            guardrail_name: Final = guardrail.get("guardrail_name")
            # Properly serialize LitellmParams Pydantic model to dict
            litellm_params_obj: Final = guardrail.get("litellm_params", {})
            if hasattr(litellm_params_obj, "model_dump"):
                litellm_params_dict = litellm_params_obj.model_dump()
            else:
                litellm_params_dict = dict(litellm_params_obj) if litellm_params_obj else {}
            litellm_params: Final[str] = safe_dumps(encrypt_guardrail_litellm_params(litellm_params_dict))
            guardrail_info: Final[str] = safe_dumps(guardrail.get("guardrail_info", {}))

            fields: Final[Mapping[str, object]] = {
                "guardrail_name": guardrail_name,
                **({} if preserve_activation else {"activated_mounted_class": activation}),
                "litellm_params": litellm_params,
                "guardrail_info": guardrail_info,
            }
            updated_guardrail: Final = await (
                self._save_over_version_read(guardrail_id, fields, prisma_client, expected_updated_at)
                if expected_updated_at is not None
                else self._save_over_any_version(guardrail_id, fields, prisma_client)
            )
            if updated_guardrail is None:
                raise ValueError(f"Guardrail not found, passed guardrail_id={guardrail_id}")
            return guardrail_from_db_row(updated_guardrail)
        except (GuardrailChangedMeanwhileError, GuardrailNotFoundError):
            raise
        except Exception as e:
            raise Exception(f"Error updating guardrail in DB: {e}")

    @staticmethod
    async def _save_over_version_read(
        guardrail_id: str, fields: Mapping[str, object], prisma_client: PrismaClient, read_at: object
    ) -> "prisma_models.LiteLLM_GuardrailsTable":
        table: Final = _guardrail_table(prisma_client, use_writer=True)
        saved: Final = await table.update(
            where={"guardrail_id": guardrail_id, "updated_at": read_at},
            data={**fields, "updated_at": _version_after(read_at)},
        )
        if saved is not None:
            return saved
        if await table.find_unique(where={"guardrail_id": guardrail_id}) is None:
            raise GuardrailNotFoundError(
                f"Error updating guardrail in DB: Guardrail not found, passed guardrail_id={guardrail_id}"
            )
        raise GuardrailChangedMeanwhileError

    @staticmethod
    async def _save_over_any_version(
        guardrail_id: str, fields: Mapping[str, object], prisma_client: PrismaClient
    ) -> "prisma_models.LiteLLM_GuardrailsTable | None":
        """Saves whatever is stored at a version later than it, so a version read before this save stops matching."""
        saved_at: Final = _version_now()
        saved: Final = await _guardrail_table(prisma_client).update(
            where={"guardrail_id": guardrail_id, "updated_at": {"lt": saved_at}},
            data={**fields, "updated_at": saved_at},
        )
        if saved is not None:
            return saved
        table: Final = _guardrail_table(prisma_client, use_writer=True)
        for _ in range(_SAME_MILLISECOND_ATTEMPTS):
            stored = await table.find_unique(where={"guardrail_id": guardrail_id})
            if stored is None:
                return None
            moved_on = await table.update(
                where={"guardrail_id": guardrail_id, "updated_at": stored.updated_at},
                data={**fields, "updated_at": _version_after(stored.updated_at)},
            )
            if moved_on is not None:
                return moved_on
        return await table.update(where={"guardrail_id": guardrail_id}, data={**fields, "updated_at": _version_now()})

    @staticmethod
    async def get_all_guardrails_from_db(
        prisma_client: PrismaClient,
    ) -> list[Guardrail]:
        """
        Get all active guardrails from the database.
        Only rows with status == "active" are returned (pending_review and rejected are excluded).
        """
        try:
            guardrails_from_db: Final = await _guardrail_table(prisma_client).find_many(
                where={"status": "active"},
                order={"created_at": "desc"},
            )

            guardrails: Final[list[Guardrail]] = []
            for guardrail in guardrails_from_db:
                guardrails.append(guardrail_from_db_row(guardrail))

            return guardrails
        except Exception as e:
            raise Exception(f"Error getting guardrails from DB: {e}")

    async def get_guardrail_by_id_from_db(
        self, guardrail_id: str, prisma_client: PrismaClient, *, use_writer: bool = False
    ) -> Guardrail | None:
        """
        Get a guardrail by its ID from the database
        """
        try:
            guardrail: Final = await _guardrail_table(prisma_client, use_writer=use_writer).find_unique(
                where={"guardrail_id": guardrail_id}
            )

            if not guardrail:
                return None

            return guardrail_from_db_row(guardrail)
        except Exception as e:
            raise Exception(f"Error getting guardrail from DB: {e}")

    async def get_guardrail_by_name_from_db(self, guardrail_name: str, prisma_client: PrismaClient) -> Guardrail | None:
        """
        Get a guardrail by its name from the database
        """
        try:
            guardrail: Final = await _guardrail_table(prisma_client).find_unique(
                where={"guardrail_name": guardrail_name}
            )

            if not guardrail:
                return None

            return guardrail_from_db_row(guardrail)
        except Exception as e:
            raise Exception(f"Error getting guardrail from DB: {e}")

    @staticmethod
    async def rotate_guardrail_params_master_key(prisma_client: PrismaClient, new_master_key: str) -> int:
        """Re-encrypt every guardrail row's sensitive litellm_params under the key the proxy decrypts with after the
        rotation (LITELLM_SALT_KEY when set, otherwise new_master_key). Returns the number of rows rewritten."""
        salt_key: Final = os.environ.get(SALT_KEY_ENV_VAR)
        encryption_key: Final = new_master_key if salt_key is None else salt_key
        rows: Final = await _guardrail_table(prisma_client).find_many()
        rotated = [await _rotate_guardrail_row(prisma_client, row, encryption_key) for row in rows]
        return sum(rotated)


def _apply_configured_bool_overrides(instance: CustomGuardrail, litellm_params: LitellmParams) -> None:
    """Override the parallel/raw-scan flags only when ``litellm_params`` explicitly
    sets them, preserving whatever default the guardrail's own constructor chose
    otherwise (its constructor default may be True, so blindly copying an
    absent/None config value would silently clobber it back to False)."""
    if litellm_params.run_in_parallel is not None:
        instance.run_in_parallel = bool(litellm_params.run_in_parallel)
    if litellm_params.scan_raw_request is not None:
        instance.scan_raw_request = bool(litellm_params.scan_raw_request)


def _as_callback_tuple(
    initialized: CustomGuardrail | Sequence[CustomGuardrail] | None,
) -> GuardrailCallbacks:
    if initialized is None:
        return ()
    if isinstance(initialized, (list, tuple)):
        return tuple(initialized)
    return (initialized,)


def _logging_only_scope_error(
    custom_guardrail_callback: CustomGuardrail, guardrail_name: str, litellm_params: LitellmParams
) -> str | None:
    logging_only_scope: Final = litellm_params.logging_only_scope
    if logging_only_scope is not None and GuardrailEventHooks.logging_only.value not in configured_event_hooks(
        litellm_params.mode
    ):
        return (
            f"Guardrail {guardrail_name}: logging_only_scope is set, but mode does not include logging_only, "
            "so it would never apply. Add logging_only to mode or remove logging_only_scope."
        )
    if logging_only_scope is not None and not custom_guardrail_callback.supports_logging_only_scope():
        return (
            f"Guardrail {guardrail_name}: logging_only_scope={logging_only_scope!r} is not supported by this "
            "guardrail, whose logging_only hook scans on its own. Remove logging_only_scope."
        )
    return None


def _tool_descriptions_scope_error(
    custom_guardrail_callback: CustomGuardrail, guardrail_name: str, litellm_params: LitellmParams
) -> str | None:
    if litellm_params.scan_tool_descriptions_as_text is not True:
        return None
    hooks: Final = configured_event_hooks(litellm_params.mode)
    scans_logged_request: Final = (
        GuardrailEventHooks.logging_only.value in hooks
        and litellm_params.logging_only_scope != "output"
        and custom_guardrail_callback.supports_logging_only_scope()
    )
    if GuardrailEventHooks.pre_call.value in hooks or scans_logged_request:
        return None
    return (
        f"Guardrail {guardrail_name}: scan_tool_descriptions_as_text is set, but mode has neither pre_call nor a "
        "logging_only hook that scans the request, so tool descriptions would never be scanned. Add pre_call to "
        "mode or remove scan_tool_descriptions_as_text."
    )


def _logging_only_continue_error(guardrail_name: str, litellm_params: LitellmParams) -> str | None:
    if litellm_params.logging_only_continue_on_input_failure is True and (
        GuardrailEventHooks.logging_only.value not in configured_event_hooks(litellm_params.mode)
    ):
        return (
            f"Guardrail {guardrail_name}: logging_only_continue_on_input_failure is set, but mode does not "
            "include logging_only, so it would never apply. Add logging_only to mode or remove "
            "logging_only_continue_on_input_failure."
        )
    return None


def _configure_callback_scoping(
    custom_guardrail_callback: CustomGuardrail,
    guardrail_name: str,
    litellm_params: LitellmParams,
    *,
    reject_invalid_logging_only_scope: bool = False,
) -> None:
    logging_only_scope_error: Final = _logging_only_scope_error(
        custom_guardrail_callback, guardrail_name, litellm_params
    )
    logging_only_continue_error: Final = _logging_only_continue_error(guardrail_name, litellm_params)
    tool_descriptions_scope_error: Final = _tool_descriptions_scope_error(
        custom_guardrail_callback, guardrail_name, litellm_params
    )
    if reject_invalid_logging_only_scope:
        for error in (logging_only_scope_error, logging_only_continue_error, tool_descriptions_scope_error):
            if error is not None:
                raise ValueError(error)
    if logging_only_scope_error is not None:
        verbose_proxy_logger.error(
            "%s Ignoring logging_only_scope; the guardrail keeps its configured mode.",
            logging_only_scope_error.replace("\r", "").replace("\n", ""),
        )
    if logging_only_continue_error is not None:
        verbose_proxy_logger.error(
            "%s Ignoring logging_only_continue_on_input_failure; the guardrail keeps its configured mode.",
            logging_only_continue_error.replace("\r", "").replace("\n", ""),
        )
    if tool_descriptions_scope_error is not None:
        verbose_proxy_logger.error(
            "%s Ignoring scan_tool_descriptions_as_text; the guardrail keeps its configured mode.",
            tool_descriptions_scope_error.replace("\r", "").replace("\n", ""),
        )
    logging_only_scope: Final = None if logging_only_scope_error is not None else litellm_params.logging_only_scope
    custom_guardrail_callback.logging_only_scope = logging_only_scope
    custom_guardrail_callback.mcp_block_behavior = (  # rebind-ok: initialize provider-independent callback configuration
        litellm_params.mcp_block_behavior
    )
    custom_guardrail_callback.logging_only_continue_on_input_failure = (
        logging_only_continue_error is None
        and logging_only_scope is None
        and litellm_params.logging_only_continue_on_input_failure is True
    )
    for scoping_param in (
        "skip_system_message_in_guardrail",
        "skip_tool_message_in_guardrail",
        "scan_only_tool_results",
        "scan_tool_calls_as_text",
    ):
        setattr(custom_guardrail_callback, scoping_param, getattr(litellm_params, scoping_param, None))
    custom_guardrail_callback.scan_tool_descriptions_as_text = (  # rebind-ok: callback configuration set at init
        None if tool_descriptions_scope_error is not None else litellm_params.scan_tool_descriptions_as_text
    )
    if (
        litellm_params.scan_tool_descriptions_as_text is True
        and not custom_guardrail_callback.supports_scan_tool_descriptions_as_text()
    ):
        raise ValueError(
            f"Guardrail {guardrail_name}: scan_tool_descriptions_as_text is only supported by the "
            "panw_prisma_airs, presidio and bedrock guardrails, and on bedrock not with mode during_call or "
            "experimental_use_latest_role_message_only. Remove it from this guardrail."
        )
    if (
        litellm_params.scan_tool_calls_as_text is True
        and not custom_guardrail_callback.supports_scan_tool_calls_as_text()
    ):
        raise ValueError(
            f"Guardrail {guardrail_name}: scan_tool_calls_as_text is only supported by the bedrock "
            "guardrail, and not with mode during_call or experimental_use_latest_role_message_only. "
            "Remove it from this guardrail."
        )
    scan_only_tool_results_enabled: Final = effective_scan_only_tool_results_for_guardrail(custom_guardrail_callback)
    if scan_only_tool_results_enabled and not custom_guardrail_callback.supports_scan_only_tool_results():
        raise ValueError(
            f"Guardrail {guardrail_name}: scan_only_tool_results is enabled, but this "
            "guardrail's role filtering never scans tool results, so no request content would ever "
            "be scanned. Remove scan_only_tool_results or the guardrail's role-filtering option."
        )
    if scan_only_tool_results_enabled and effective_skip_tool_message_for_guardrail(custom_guardrail_callback):
        raise ValueError(
            f"Guardrail {guardrail_name}: scan_only_tool_results and "
            "skip_tool_message_in_guardrail are enabled together, which excludes every message from "
            "scanning, so no request content would ever be scanned. Remove one of the two."
        )
    if isinstance(custom_guardrail_callback, CustomGuardrail):  # pyright: ignore[reportUnnecessaryIsInstance]  # module-path classes may only subclass CustomLogger
        custom_guardrail_callback.apply_stream_scope(litellm_params.stream_scope)
    _apply_configured_bool_overrides(custom_guardrail_callback, litellm_params)


_ParamsT = TypeVar("_ParamsT", bound=BaseModel)


SECRET_REFERENCE_PARAMS: Final = ("api_key", "api_base")


def resolve_secret_reference(value: str | None) -> str | None:
    return str(get_secret(value)) if value and value.startswith("os.environ/") else value


def _with_resolved_secret_references(params: Mapping[str, object]) -> Mapping[str, object]:
    return {
        **params,
        **{
            key: resolve_secret_reference(value)
            for key in SECRET_REFERENCE_PARAMS
            if isinstance(value := params.get(key), str)
        },
    }


def parse_tolerant_litellm_params(
    litellm_params_data: Mapping[str, object],
    guardrail_name: str,
    params_model: type[_ParamsT] = LitellmParams,
) -> _ParamsT:
    try:
        return params_model(**litellm_params_data)
    except ValidationError as validation_error:
        tolerated_fields: Final = ("logging_only_scope", "logging_only_continue_on_input_failure")
        error_locs: Final = {tuple(error["loc"]) for error in validation_error.errors()}
        tolerated_locs: Final = frozenset((field,) for field in tolerated_fields)
        if any(loc not in tolerated_locs for loc in error_locs):
            raise
        sanitized: Final = MappingProxyType(
            {**litellm_params_data, **{field: None for field in tolerated_fields if (field,) in error_locs}}
        )
        for field in tolerated_fields:
            if (field,) in error_locs:
                verbose_proxy_logger.error(
                    "Guardrail %s: %s=%r is not a valid value. Ignoring %s; the guardrail keeps its configured mode.",
                    guardrail_name.replace("\r", "").replace("\n", ""),
                    field,
                    str(litellm_params_data.get(field)).replace("\r", "").replace("\n", "")[:100],
                    field,
                )
        return params_model(**sanitized)


class InMemoryGuardrailHandler:
    """
    Class that handles initializing guardrails and adding them to the CallbackManager
    """

    def __init__(self):
        self._mounted_classes: Mapping[str, str] = MappingProxyType({})
        self.IN_MEMORY_GUARDRAILS: dict[str, Guardrail] = {}
        """
        Guardrail id to Guardrail object mapping
        """

        self.guardrail_id_to_custom_guardrail: dict[str, CustomGuardrail | None] = {}
        """
        Guardrail id to CustomGuardrail object mapping
        """

        self.guardrail_id_to_sibling_callbacks: dict[str, GuardrailCallbacks] = {}  # mutable-ok: per-id registry

        self._sources: dict[str, Literal["db", "config"]] = {}
        """
        Guardrail id to provenance marker. "db" entries are reconciled against
        the DB on each polling tick; "config" entries are owned by proxy_config.yaml
        and never deleted by reconciliation.
        """

    def register_mounted_classes(self, classes: tuple[str, ...], config_file_path: str) -> None:
        for name in classes:
            if "." not in name or not all(part.isidentifier() for part in name.split(".")):
                raise ValueError(
                    f"Invalid custom_guardrail_classes entry {name!r}, expected a dotted Python class name"
                )
        directory: Final = os.path.dirname(os.path.abspath(config_file_path)) if classes else ""
        self._mounted_classes = MappingProxyType(
            {name: os.path.join(directory, *name.split(".")[:-1]) + ".py" for name in classes}
        )

    def _stable_guardrail_id(self, guardrail_name: str) -> str:
        seeds: Final = chain((guardrail_name,), (f"{guardrail_name}:{occurrence}" for occurrence in count(1)))
        candidate_ids: Final = (str(uuid.uuid5(CONFIG_GUARDRAIL_ID_NAMESPACE, seed.encode("utf-8"))) for seed in seeds)
        return next(candidate_id for candidate_id in candidate_ids if candidate_id not in self.IN_MEMORY_GUARDRAILS)

    def initialize_guardrail(
        self,
        guardrail: Guardrail,
        config_file_path: str | None = None,
        llm_router: Optional["Router"] = None,
        source: Literal["db", "config"] = "config",
        *,
        reject_invalid_logging_only_scope: bool = False,
    ) -> Guardrail | None:
        """
        Initialize a guardrail from a dictionary and add it to the litellm callback manager

        Returns a Guardrail object if the guardrail is initialized successfully
        """
        guardrail_id: Final = guardrail.get("guardrail_id") or self._stable_guardrail_id(guardrail["guardrail_name"])
        guardrail["guardrail_id"] = guardrail_id
        if guardrail_id in self.IN_MEMORY_GUARDRAILS:
            verbose_proxy_logger.debug("guardrail_id already exists in IN_MEMORY_GUARDRAILS")
            # Honor the caller's source even on the early-return path so a
            # racing polling tick or a hot-reload of config can correct an
            # entry's provenance.
            self._sources[guardrail_id] = source
            return self.IN_MEMORY_GUARDRAILS[guardrail_id]

        team_id: Final = guardrail.get("team_id") if source == "db" else None
        litellm_params: Final = self._runtime_params(guardrail, reject_invalid_logging_only_scope, team_id=team_id)
        guardrail_type: Final = litellm_params.guardrail

        if guardrail_type is None:
            raise ValueError("guardrail_type is required")

        created_callbacks: Final = self._create_callbacks(
            source=source,
            guardrail=guardrail,
            guardrail_type=guardrail_type,
            litellm_params=litellm_params,
            config_file_path=config_file_path,
            llm_router=llm_router,
        )
        try:
            for custom_guardrail_callback in created_callbacks:
                _apply_team_origin(custom_guardrail_callback, team_id)
                _configure_callback_scoping(
                    custom_guardrail_callback,
                    guardrail["guardrail_name"],
                    litellm_params,
                    reject_invalid_logging_only_scope=reject_invalid_logging_only_scope,
                )
        except Exception:
            for custom_guardrail_callback in created_callbacks:
                litellm.logging_callback_manager.remove_callback_from_all_lists(custom_guardrail_callback)
            raise

        return self._store_guardrail(guardrail_id, guardrail, litellm_params, created_callbacks, source)

    @staticmethod
    def _runtime_params(
        guardrail: Guardrail, reject_invalid_logging_only_scope: bool, *, team_id: object
    ) -> LitellmParams:
        litellm_params_data: Final = guardrail["litellm_params"]
        verbose_proxy_logger.debug("litellm_params= %s", litellm_params_data)

        if isinstance(litellm_params_data, dict):
            if reject_invalid_logging_only_scope:
                litellm_params = LitellmParams(**with_tolerated_stream_scope(litellm_params_data))
            else:
                litellm_params = parse_tolerant_litellm_params(
                    with_tolerated_stream_scope(litellm_params_data), guardrail["guardrail_name"]
                )
        else:
            litellm_params = litellm_params_data

        if "category_thresholds" in litellm_params_data and litellm_params_data["category_thresholds"]:
            lakera_category_thresholds: Final = LakeraCategoryThresholds(
                **_CategoryThresholdFields(
                    **keyword_arguments(subscript(litellm_params_data, "category_thresholds"), LakeraCategoryThresholds)
                )
            )
            litellm_params.category_thresholds = lakera_category_thresholds

        if not team_id or _team_guardrails_resolve_env_references():
            litellm_params.api_key = resolve_secret_reference(litellm_params.api_key)
            litellm_params.api_base = resolve_secret_reference(litellm_params.api_base)

        return litellm_params

    def _store_guardrail(
        self,
        guardrail_id: str,
        guardrail: Guardrail,
        litellm_params: LitellmParams,
        created_callbacks: GuardrailCallbacks,
        source: Literal["db", "config"],
    ) -> Guardrail:
        parsed_guardrail: Final = Guardrail(
            guardrail_id=guardrail_id,
            guardrail_name=guardrail["guardrail_name"],
            litellm_params=litellm_params,
            guardrail_info=guardrail.get("guardrail_info"),
            team_id=guardrail.get("team_id") if source == "db" else None,
        )

        # store references to the guardrail in memory
        self.IN_MEMORY_GUARDRAILS[guardrail_id] = parsed_guardrail
        self.guardrail_id_to_custom_guardrail[guardrail_id] = created_callbacks[0] if created_callbacks else None
        self.guardrail_id_to_sibling_callbacks[guardrail_id] = created_callbacks[1:]
        self._sources[guardrail_id] = source

        return parsed_guardrail

    def _create_callbacks(
        self,
        guardrail: Guardrail,
        guardrail_type: str,
        litellm_params: LitellmParams,
        config_file_path: str | None,
        llm_router: Optional["Router"],
        source: Literal["db", "config"],
    ) -> GuardrailCallbacks:
        initializer: Final[Callable[..., CustomGuardrail | Sequence[CustomGuardrail] | None] | None] = (
            guardrail_initializer_registry.get(guardrail_type)
        )
        if initializer:
            import inspect

            sig: Final = inspect.signature(initializer)
            if "llm_router" in sig.parameters:
                return _as_callback_tuple(initializer(litellm_params, guardrail, llm_router))
            if "loaded_from" in sig.parameters:
                return _as_callback_tuple(initializer(litellm_params, guardrail, loaded_from=source))
            return _as_callback_tuple(initializer(litellm_params, guardrail))
        if isinstance(guardrail_type, str) and "." in guardrail_type:
            if source == "db":
                callback: Final = self._make_mounted_callback(guardrail, guardrail_type, litellm_params)
                litellm.logging_callback_manager.add_litellm_callback(callback)
                return (callback,)
            return _as_callback_tuple(
                self.initialize_custom_guardrail(
                    guardrail=guardrail,
                    guardrail_type=guardrail_type,
                    litellm_params=litellm_params,
                    config_file_path=config_file_path,
                )
            )
        raise ValueError(f"Unsupported guardrail: {guardrail_type}")

    def _make_mounted_callback(self, guardrail: Guardrail, class_name: str, params: LitellmParams) -> CustomGuardrail:
        module_path: Final = self._mounted_classes.get(class_name)
        if module_path is None:
            raise MountedGuardrailError(f"Register {class_name!r} in config.yaml under custom_guardrail_classes")
        module_name, _, attribute = class_name.rpartition(".")
        try:
            cls: Final = attribute_or_none(load_local_module(module_name, module_path), attribute)
            if not isinstance(cls, type) or not issubclass(cls, CustomGuardrail):
                raise TypeError("Expected a CustomGuardrail subclass")
            return self._instantiate_custom_guardrail(guardrail, cls, params)
        except Exception as exc:
            raise MountedGuardrailError(f"Unable to initialize registered guardrail class {class_name!r}") from exc

    def prepare_mounted_guardrail(
        self, guardrail: Guardrail, *, guardrail_id: str | None = None
    ) -> _PreparedMountedGuardrail | None:
        class_name: Final = mounted_guardrail_class(guardrail)
        if class_name is None:
            return None
        try:
            params: Final = self._runtime_params(deepcopy(guardrail), True, team_id=guardrail.get("team_id"))
            previous: Final = (
                self.guardrail_id_to_custom_guardrail.get(guardrail_id) if guardrail_id is not None else None
            )
            reusable: Final = (
                previous is not None
                and guardrail_id is not None
                and class_name in self._mounted_classes
                and self.get_source(guardrail_id) == "db"
                and not self._has_guardrail_params_changed(guardrail_id, guardrail)
            )
            callback: Final = (
                previous
                if reusable and previous is not None
                else self._make_mounted_callback(guardrail, class_name, params)
            )
            _configure_callback_scoping(
                callback, guardrail["guardrail_name"], params, reject_invalid_logging_only_scope=True
            )
            return _PreparedMountedGuardrail(class_name, params, callback)
        except ValueError as exc:
            raise MountedGuardrailError(str(exc)) from exc

    def install_mounted_guardrail(
        self, guardrail_id: str, guardrail: Guardrail, prepared: _PreparedMountedGuardrail
    ) -> None:
        if self.guardrail_id_to_custom_guardrail.get(guardrail_id) is not prepared.callback:
            self.delete_in_memory_guardrail(guardrail_id)
            litellm.logging_callback_manager.add_litellm_callback(prepared.callback)
        self._store_guardrail(guardrail_id, guardrail, prepared.params, (prepared.callback,), "db")

    def _tracked_callbacks(self, guardrail_id: str) -> GuardrailCallbacks:
        primary: Final = self.guardrail_id_to_custom_guardrail.get(guardrail_id)
        siblings: Final = self.guardrail_id_to_sibling_callbacks.get(guardrail_id, ())
        return (() if primary is None else (primary,)) + siblings

    def _reject_invalid_logging_only_scope(self, guardrail_id: str, guardrail: Guardrail) -> None:
        """
        Strictly validate logging_only_scope on a row whose params are otherwise
        unchanged, without rebuilding the live callback.

        API write paths send the whole object, so an invalid scope must still be
        rejected even when the write changed nothing else. But an unchanged row
        must not force a teardown + re-append: initialize_guardrail appends the
        rebuilt callback at the END of litellm.callbacks, so a no-op PUT would
        reorder guardrails and change which one wins between a BLOCK and a MASK
        guardrail over the same content.
        """
        params: Final = guardrail.get("litellm_params")
        if not isinstance(params, (dict, LitellmParams)):
            return
        params_mapping: Final = as_str_mapping(params)
        litellm_params: Final = LitellmParams(**params_mapping) if params_mapping is not None else params
        guardrail_name: Final = guardrail.get("guardrail_name", "Unknown")
        for custom_guardrail_callback in self._tracked_callbacks(guardrail_id):
            for error in (
                _logging_only_scope_error(custom_guardrail_callback, guardrail_name, litellm_params),
                _logging_only_continue_error(guardrail_name, litellm_params),
                _tool_descriptions_scope_error(custom_guardrail_callback, guardrail_name, litellm_params),
            ):
                if error is not None:
                    raise ValueError(error)

    def initialize_custom_guardrail(
        self,
        guardrail: Guardrail,
        guardrail_type: str,
        litellm_params: LitellmParams,
        config_file_path: str | None = None,
    ) -> CustomGuardrail | None:
        """
        Initialize a Custom Guardrail from a python file or module path

        This initializes it by adding it to the litellm callback manager
        """
        if not config_file_path:
            raise Exception("GuardrailsAIException - Please pass the config_file_path to initialize_guardrails_v2")

        verbose_proxy_logger.debug(
            "Initializing custom guardrail: %s",
            guardrail_type,
        )

        _guardrail_class: Final[Callable[..., CustomGuardrail]] = get_instance_fn(
            guardrail_type, config_file_path=config_file_path
        )
        path_error: Final = _guardrail_path_error(guardrail["guardrail_name"], guardrail_type, _guardrail_class)
        if path_error is not None:
            raise path_error

        callback: Final = self._instantiate_custom_guardrail(guardrail, _guardrail_class, litellm_params)
        litellm.logging_callback_manager.add_litellm_callback(callback)
        return callback

    @staticmethod
    def _instantiate_custom_guardrail(
        guardrail: Guardrail, guardrail_class: Callable[..., CustomGuardrail], litellm_params: LitellmParams
    ) -> CustomGuardrail:
        mode: Final = litellm_params.mode
        if mode is None:
            raise ValueError(
                f"mode is required for guardrail {litellm_params.guardrail} please set mode to one of the following: {', '.join(GuardrailEventHooks)}"
            )

        default_on: Final = litellm_params.default_on

        # Extract additional params from litellm_params to pass to custom guardrail
        # This matches the behavior of other guardrail initializers (e.g., initialize_lakera)
        # and aligns with the documented behavior for custom guardrails
        excluded_extra_param_keys: Final = frozenset(("guardrail", "mode", "default_on", "stream_scope"))
        extra_params_items: Final = _extra_param_items(litellm_params)
        extra_params: Final = MappingProxyType(
            {key: value for key, value in extra_params_items if key not in excluded_extra_param_keys}
        )

        _guardrail_callback: Final = guardrail_class(
            guardrail_name=guardrail["guardrail_name"],
            event_hook=mode,
            default_on=default_on,
            **extra_params,
        )

        return _guardrail_callback

    def update_in_memory_guardrail(
        self,
        guardrail_id: str,
        guardrail: Guardrail,
        source: Literal["db", "config"] = "db",
        *,
        reject_invalid_logging_only_scope: bool = False,
    ) -> None:
        """
        Update a guardrail in memory: a changed name or litellm_params rebuilds the
        live callback from the new row (fail-closed: an invalid row keeps the
        previous instance and raises), anything else only refreshes the stored row
        """
        updated_guardrail: Final = cast(Guardrail, {**guardrail, "guardrail_id": guardrail_id})
        if self._has_guardrail_params_changed(guardrail_id, updated_guardrail):
            self.reinitialize_guardrail(
                guardrail=updated_guardrail,
                source=source,
                reject_invalid_logging_only_scope=reject_invalid_logging_only_scope,
            )
            return
        if reject_invalid_logging_only_scope:
            self._reject_invalid_logging_only_scope(guardrail_id, updated_guardrail)
        self.IN_MEMORY_GUARDRAILS[guardrail_id] = updated_guardrail
        self._sources[guardrail_id] = source

    def delete_in_memory_guardrail(self, guardrail_id: str) -> None:
        """
        Delete a guardrail in memory and remove from litellm callbacks.

        The callback is purged from every callback list, not just
        litellm.callbacks: request handling promotes guardrail callbacks into the
        success/failure/async lists, so removing it from only litellm.callbacks
        leaves the old instance stranded in those lists on every re-initialization.
        """
        # Remove from in-memory storage
        self.IN_MEMORY_GUARDRAILS.pop(guardrail_id, None)
        self._sources.pop(guardrail_id, None)

        tracked_callbacks: Final = self._tracked_callbacks(guardrail_id)
        self.guardrail_id_to_custom_guardrail.pop(guardrail_id, None)
        self.guardrail_id_to_sibling_callbacks.pop(guardrail_id, None)
        for custom_guardrail_callback in tracked_callbacks:
            litellm.logging_callback_manager.remove_callback_from_all_lists(custom_guardrail_callback)

    def list_in_memory_guardrails(self) -> list[Guardrail]:
        """
        List all guardrails in memory
        """
        return list(self.IN_MEMORY_GUARDRAILS.values())

    def get_guardrail_by_id(self, guardrail_id: str) -> Guardrail | None:
        """
        Get a guardrail by its ID from memory
        """
        return self.IN_MEMORY_GUARDRAILS.get(guardrail_id)

    def get_source(self, guardrail_id: str) -> Literal["db", "config"] | None:
        """
        Return the provenance of an in-memory guardrail.
        """
        return self._sources.get(guardrail_id)

    def list_config_guardrails(self) -> list[Guardrail]:
        """
        List in-memory guardrails owned by config.yaml.

        DB-sourced entries are excluded: a read surface that also queries the DB
        would double-count live ones, and a DB-sourced entry that's missing from
        the DB is stale (deleted on another pod, awaiting reconciliation here).
        """
        return [g for gid, g in self.IN_MEMORY_GUARDRAILS.items() if self._sources.get(gid) == "config"]

    def get_config_guardrail_by_id(self, guardrail_id: str) -> Guardrail | None:
        """
        Get a config-owned in-memory guardrail by its ID, or None.

        Mirrors the fallback in get_guardrail_info: a DB-sourced in-memory entry
        that missed the DB lookup is stale and must not be surfaced.
        """
        if self._sources.get(guardrail_id) != "config":
            return None
        return self.IN_MEMORY_GUARDRAILS.get(guardrail_id)

    def reconcile_db_guardrails(self, db_guardrail_ids: set[str]) -> list[str]:
        """
        Drop in-memory entries that originated from the DB but are no longer
        present in db_guardrail_ids. Config-loaded guardrails are never touched.

        Called by the periodic DB polling tick so that a guardrail deleted
        on another pod is eventually purged from this pod's memory + callbacks.
        """
        stale_ids: Final = [
            guardrail_id
            for guardrail_id, source in self._sources.items()
            if source == "db" and guardrail_id not in db_guardrail_ids
        ]
        for guardrail_id in stale_ids:
            verbose_proxy_logger.info(
                "Reconcile: removing stale DB-backed guardrail '%s' from memory (deleted in DB by another pod)",
                guardrail_id,
            )
            self.delete_in_memory_guardrail(guardrail_id)
        return stale_ids

    @staticmethod
    def _normalize_litellm_params_for_comparison(
        params: LitellmParams | Mapping[str, object] | None,
        guardrail_name: str,
        *,
        resolve_references: bool = True,
    ) -> Mapping[str, object] | None:
        """
        Render litellm_params to a canonical dict so an in-memory LitellmParams and
        the raw dict loaded from the DB compare equal when they describe the same
        config. The in-memory side is a LitellmParams whose model_dump() carries
        every field default and coerces enums, while the DB side is the raw stored
        dict holding only the keys originally provided. Comparing those two shapes
        directly never matches, so each DB poll would re-initialize the guardrail
        forever; normalizing both through LitellmParams keeps the diff meaningful.
        """
        if params is None:
            return None
        if isinstance(params, LitellmParams):
            return params.model_dump()
        if isinstance(params, dict):
            try:
                parsed: Final = parse_tolerant_litellm_params(
                    with_tolerated_stream_scope(params), guardrail_name
                ).model_dump()
                return _with_resolved_secret_references(parsed) if resolve_references else parsed
            except ValidationError as e:
                verbose_proxy_logger.warning(
                    "Could not normalize guardrail litellm_params for comparison; treating the guardrail as changed. Error: %s",
                    e,
                )
                return params
        return params

    def _has_guardrail_params_changed(self, guardrail_id: str, new_guardrail: Guardrail) -> bool:
        """
        Check if guardrail params or name have changed compared to in-memory version.
        Returns True if params/name changed or guardrail doesn't exist in memory.
        """
        existing: Final = self.IN_MEMORY_GUARDRAILS.get(guardrail_id)
        if existing is None:
            return True

        # Compare guardrail_name
        if existing.get("guardrail_name") != new_guardrail.get("guardrail_name"):
            return True

        # Compare litellm_params
        existing_dict: Final = self._normalize_litellm_params_for_comparison(
            existing.get("litellm_params"), existing.get("guardrail_name", "Unknown")
        )
        new_dict: Final = self._normalize_litellm_params_for_comparison(
            new_guardrail.get("litellm_params"),
            new_guardrail.get("guardrail_name", "Unknown"),
            resolve_references=not new_guardrail.get("team_id") or _team_guardrails_resolve_env_references(),
        )

        # Compare and identify specific differences
        changed_fields = {}
        if existing_dict is not None and new_dict is not None:
            all_keys: Final = set(existing_dict.keys()) | set(new_dict.keys())
            for key in all_keys:
                old_val = existing_dict.get(key)
                new_val = new_dict.get(key)
                if old_val != new_val:
                    changed_fields[key] = {"old": old_val, "new": new_val}
        elif existing_dict != new_dict:
            changed_fields = {"litellm_params": {"old": existing_dict, "new": new_dict}}

        # Log differences if any found
        if changed_fields:
            verbose_proxy_logger.debug("Guardrail params changed. Differences: %s", changed_fields)

        # Return True if any fields changed
        return len(changed_fields) > 0

    def reinitialize_guardrail(
        self,
        guardrail: Guardrail,
        config_file_path: str | None = None,
        source: Literal["db", "config"] = "config",
        *,
        reject_invalid_logging_only_scope: bool = False,
    ) -> Guardrail | None:
        """
        Force re-initialization of a guardrail even if it exists in memory.
        Removes old callback from litellm.callbacks and creates fresh instance.

        If the new config fails to initialize (e.g. an invalid on_flagged
        combination or an invalid regex), the previous instance is restored
        rather than left deleted, and the failure is re-raised as ValueError so
        every init failure reaches callers as one exception type: a caller
        reaching this point after already deleting the old instance would
        otherwise leave the guardrail providing no protection at all, not
        merely "still enforcing the old config."
        """
        guardrail_id: Final = guardrail.get("guardrail_id")
        if not guardrail_id:
            verbose_proxy_logger.error("Cannot reinitialize guardrail without guardrail_id")
            return None

        previous_guardrail: Final = self.IN_MEMORY_GUARDRAILS.get(guardrail_id)
        previous_source: Final = self._sources.get(guardrail_id, source)

        if guardrail_id in self.IN_MEMORY_GUARDRAILS:
            self.delete_in_memory_guardrail(guardrail_id)

        # Initialize fresh (will add new callback to litellm.callbacks). If the new
        # params are invalid (a raising guardrail __init__), restore the previous
        # instance instead of leaving the guardrail silently removed: a guardrail
        # that was enforcing must never fail open because an update was bad.
        try:
            return self.initialize_guardrail(
                guardrail=guardrail,
                config_file_path=config_file_path,
                source=source,
                reject_invalid_logging_only_scope=reject_invalid_logging_only_scope,
            )
        except Exception as init_error:
            if previous_guardrail is not None:
                verbose_proxy_logger.exception(
                    "Reinitializing guardrail %s with updated params failed; restoring the previous configuration",
                    guardrail_id,
                )
                try:
                    self.initialize_guardrail(
                        guardrail=previous_guardrail, config_file_path=config_file_path, source=previous_source
                    )
                except Exception:  # noqa: BLE001  # the original failure must propagate even if the restore breaks
                    verbose_proxy_logger.exception("Restoring previous guardrail %s also failed", guardrail_id)
            raise ValueError(f"Guardrail initialization failed: {init_error}") from init_error

    def _with_loaded_values_where_undecryptable(self, guardrail_id: str, guardrail: Guardrail) -> Guardrail:
        """Swap each DB litellm_params value that did not decrypt with the current key for the loaded guardrail's value,
        or keep the loaded guardrail whole when it has no value for one of them."""
        existing: Final = self.IN_MEMORY_GUARDRAILS.get(guardrail_id)
        stored_params: Final = guardrail.get("litellm_params")
        db_params: Final = _as_json_object(
            stored_params.model_dump() if isinstance(stored_params, BaseModel) else stored_params
        )
        if existing is None or db_params is None or not contains_encrypted_marker(db_params):
            return guardrail
        loaded_params: Final = self._normalize_litellm_params_for_comparison(
            existing.get("litellm_params"), guardrail.get("guardrail_name", "Unknown")
        )
        verbose_proxy_logger.warning(
            "Guardrail %s has litellm_params that do not decrypt with the current key; keeping the loaded values for "
            "them. Restart the proxy if the master key was rotated.",
            guardrail_id,
        )
        if loaded_params is None or any(
            contains_encrypted_marker(value) and loaded_params.get(key) is None for key, value in db_params.items()
        ):
            return existing
        return Guardrail(
            **{  # pyright: ignore[reportArgumentType]  # row values arrive untyped from the database
                **guardrail,
                "litellm_params": {
                    key: loaded_params.get(key) if contains_encrypted_marker(value) else value
                    for key, value in db_params.items()
                },
            }
        )

    def sync_guardrail_from_db(
        self,
        guardrail: Guardrail,
        config_file_path: str | None = None,
        *,
        reject_invalid_logging_only_scope: bool = False,
    ) -> Guardrail | None:
        """
        Sync a guardrail from DB - initializes if new, re-initializes if changed.
        DB values that do not decrypt with the current key keep the loaded guardrail's values.
        This is the method to call during DB polling.
        """
        guardrail_id: Final = guardrail.get("guardrail_id")
        if not guardrail_id:
            verbose_proxy_logger.error("Cannot sync guardrail without guardrail_id")
            return None

        mounted: Final = mounted_guardrail_class(guardrail)
        if mounted is not None and _activation(guardrail) != mounted:
            if self.get_source(guardrail_id) == "db":
                self.delete_in_memory_guardrail(guardrail_id)
            return None

        synced: Final = self._with_loaded_values_where_undecryptable(guardrail_id, guardrail)
        if self._has_guardrail_params_changed(guardrail_id, synced):
            guardrail_name: Final = synced.get("guardrail_name", "Unknown")
            verbose_proxy_logger.info(
                "Guardrail '%s' (ID: %s) params changed, re-initializing...", guardrail_name, guardrail_id
            )
            return self.reinitialize_guardrail(
                guardrail=synced,
                config_file_path=config_file_path,
                source="db",
                reject_invalid_logging_only_scope=reject_invalid_logging_only_scope,
            )

        if reject_invalid_logging_only_scope:
            self._reject_invalid_logging_only_scope(guardrail_id, synced)

        # Params unchanged but the entry is still DB-backed; make sure the
        # source marker reflects that even if it was previously set differently
        # (e.g. a config entry whose UUID later collided with a DB row).
        self._sources[guardrail_id] = "db"
        for tracked_callback in self._tracked_callbacks(guardrail_id):
            _apply_team_origin(tracked_callback, synced.get("team_id"))
        return self.IN_MEMORY_GUARDRAILS.get(guardrail_id)


########################################################
# In Memory Guardrail Handler for LiteLLM Proxy
########################################################
IN_MEMORY_GUARDRAIL_HANDLER: Final = InMemoryGuardrailHandler()

GUARDRAIL_RECONCILE_LOCK: Final = asyncio.Lock()
########################################################
