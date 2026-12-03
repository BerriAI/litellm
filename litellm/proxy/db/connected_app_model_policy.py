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
class ConnectedRegistryRows:
    database_generation: str
    models: "Sequence[LiteLLM_ProxyModelTable]" = field(repr=False)
    credentials: "Sequence[Mapping[str, object]]" = field(repr=False)
    router_settings: object = field(repr=False)
    environment: "Mapping[str, object] | None" = field(default=None, repr=False)
    overrides: "Sequence[Mapping[str, object]]" = field(default=(), repr=False)


def registry_input_digest(value: object) -> str:
    return sha256(dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def registry_generation(database_generation: str, startup_config_digest: str) -> str:
    return registry_input_digest((database_generation, startup_config_digest))


_REGISTRY_GENERATION: Final = """
    SELECT encode(sha256(convert_to(jsonb_build_array(
        (SELECT jsonb_agg(to_jsonb(m) ORDER BY m.model_id) FROM "LiteLLM_ProxyModelTable" m),
        (SELECT jsonb_agg(to_jsonb(c) ORDER BY c.credential_name) FROM "LiteLLM_CredentialsTable" c),
        (SELECT jsonb_agg(jsonb_build_array(param_name, param_value) ORDER BY param_name)
         FROM "LiteLLM_Config" WHERE param_name IN ('router_settings', 'model_list', 'environment_variables')),
        (SELECT jsonb_agg(jsonb_build_array(config_type, config_value) ORDER BY config_type)
         FROM "LiteLLM_ConfigOverrides")
    )::text, 'UTF8')), 'hex') AS generation
"""


async def read_registry_generation(tx: "PrismaTransaction") -> str:
    row: Final = await tx.query_first(_REGISTRY_GENERATION)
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
    settings: Final = await tx.query_first(
        """SELECT param_value FROM "LiteLLM_Config" WHERE param_name = 'router_settings'"""
    )
    environment: Final = await tx.query_first(
        """SELECT param_value, to_jsonb(c)->'reload_revision' AS reload_revision
           FROM "LiteLLM_Config" c WHERE param_name = 'environment_variables'"""
    )
    overrides: Final = await tx.query_raw(
        """SELECT config_type, config_value FROM "LiteLLM_ConfigOverrides" ORDER BY config_type"""
    )
    return ConnectedRegistryRows(
        generation,
        tuple(models),
        tuple(credentials),
        settings["param_value"] if settings else None,
        environment,
        tuple(overrides),
    )
