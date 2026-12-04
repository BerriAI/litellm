from collections.abc import Mapping
from dataclasses import dataclass, field
from hashlib import sha256
from json import dumps
from typing import TYPE_CHECKING, Final

from litellm.proxy.db.connected_apps import ConnectedAppPolicyUnavailable

if TYPE_CHECKING:
    from collections.abc import Sequence

    from prisma.models import LiteLLM_ProxyModelTable

    from litellm.proxy.db.prisma_client import PrismaTransaction


@dataclass(frozen=True, slots=True)
class RegistryConfigRow:
    param_value: object
    reload_revision: int | None


@dataclass(frozen=True, slots=True)
class ConnectedRegistryRows:
    database_generation: str
    models: "Sequence[LiteLLM_ProxyModelTable]" = field(repr=False)
    credentials: "Sequence[Mapping[str, object]]" = field(repr=False)
    router_settings: object = field(repr=False)
    config: "Mapping[str, RegistryConfigRow]" = field(default_factory=dict, repr=False)
    overrides: "Sequence[Mapping[str, object]]" = field(default=(), repr=False)


def registry_input_digest(value: object) -> str:
    return sha256(dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def registry_generation(database_generation: str, startup_config_digest: str) -> str:
    return registry_input_digest((database_generation, startup_config_digest))


async def read_registry_generation(tx: "PrismaTransaction") -> str:
    row: Final = await tx.query_first(
        """SELECT reload_revision::text AS generation FROM "LiteLLM_Config"
           WHERE param_name = 'connected_app_registry'"""
    )
    generation: Final = row.get("generation") if row else None
    if not isinstance(generation, str):
        raise ConnectedAppPolicyUnavailable("No authoritative model registry generation")
    return generation


async def read_registry_rows(tx: "PrismaTransaction") -> ConnectedRegistryRows:
    generation: Final = await read_registry_generation(tx)
    models: Final = await tx.litellm_proxymodeltable.find_many()
    credentials: Final = await tx.query_raw(
        """SELECT credential_name, display_name, credential_values, COALESCE(credential_info, '{}'::jsonb)
                  AS credential_info FROM "LiteLLM_CredentialsTable" ORDER BY credential_name"""
    )
    config_rows: Final = await tx.query_raw(
        """SELECT param_name, param_value, (to_jsonb(c)->>'reload_revision')::bigint AS reload_revision
           FROM "LiteLLM_Config" c
           WHERE param_name IN ('router_settings', 'environment_variables', 'general_settings', 'litellm_settings')"""
    )
    overrides: Final = await tx.query_raw(
        """SELECT config_type, config_value FROM "LiteLLM_ConfigOverrides" ORDER BY config_type"""
    )
    config: Final[dict[str, RegistryConfigRow]] = {}  # mutable-ok: one pass indexes the validated snapshot rows
    for row in config_rows:
        name = row["param_name"]
        revision = row["reload_revision"]
        if isinstance(name, str):
            config[name] = RegistryConfigRow(row["param_value"], revision if isinstance(revision, int) else None)
    settings: Final = config.get("router_settings")
    return ConnectedRegistryRows(
        generation,
        tuple(models),
        tuple(credentials),
        settings.param_value if settings else None,
        config,
        tuple(overrides),
    )
