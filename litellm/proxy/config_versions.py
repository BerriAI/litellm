from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Final, Literal, Protocol, TypeAlias

from fastapi import HTTPException
from pydantic import BaseModel, TypeAdapter
from typing_extensions import LiteralString

from litellm.constants import LITELLM_PROXY_ADMIN_NAME
from litellm.litellm_core_utils.safe_json_dumps import safe_dumps
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.common_utils.encrypt_decrypt_utils import decrypt_value_helper, encrypt_value_helper, get_salt_key

EntityType: TypeAlias = Literal["mcp_server", "guardrail"]
ChangeType: TypeAlias = Literal["baseline", "create", "update", "delete", "rollback"]


class VersionDatabase(Protocol):
    async def execute_raw(self, query: LiteralString, *args: object) -> int: ...

    async def query_raw(self, query: LiteralString, *args: object) -> Sequence[Mapping[str, object]]: ...


class ConfigVersion(BaseModel, frozen=True):
    version: int
    change_type: ChangeType
    created_by: str
    created_at: datetime


class ConfigVersionDetail(ConfigVersion, frozen=True):
    snapshot: Mapping[str, object]


class _StoredVersion(ConfigVersion, frozen=True):
    snapshot: str


class ConfigRollbackRequest(BaseModel, frozen=True, extra="forbid"):
    """Optional empty body. The route identifies the entity and version."""


class ConfigRollbackResponse(BaseModel, frozen=True):
    restored_version: int


_VERSIONS: Final = TypeAdapter(tuple[ConfigVersion, ...])
_SNAPSHOT: Final = TypeAdapter(dict[str, object])


@dataclass(frozen=True, slots=True)
class ConfigChange:
    entity_type: EntityType
    change_type: ChangeType
    actor: str

    @classmethod
    def by_user(cls, entity_type: EntityType, change_type: ChangeType, user: UserAPIKeyAuth) -> "ConfigChange":
        return cls(entity_type, change_type, user.user_id or LITELLM_PROXY_ADMIN_NAME)

    async def record(
        self, db: VersionDatabase, entity_id: str, snapshot: Mapping[str, object], *, baseline: bool = False
    ) -> None:
        key: Final = get_salt_key()
        if not key:
            raise HTTPException(status_code=503, detail="Config versioning requires a master key or LITELLM_SALT_KEY")
        encrypted: Final = encrypt_value_helper(safe_dumps(dict(snapshot)), new_encryption_key=key)
        await db.execute_raw(
            """
            INSERT INTO "LiteLLM_ConfigVersion" (entity_type, entity_id, version, snapshot, change_type, created_by)
            SELECT $1, $2, COALESCE(MAX(version), 0) + 1, to_jsonb($3::text), $4, $5
            FROM "LiteLLM_ConfigVersion"
            WHERE entity_type = $1 AND entity_id = $2
            HAVING NOT $6::boolean OR COUNT(*) = 0
            """,
            self.entity_type,
            entity_id,
            encrypted,
            "baseline" if baseline else self.change_type,
            self.actor,
            baseline,
        )


def require_config_version_admin(user: UserAPIKeyAuth) -> None:
    if user.user_role != LitellmUserRoles.PROXY_ADMIN:
        raise HTTPException(status_code=403, detail="Proxy admin access required for config history")


async def list_config_versions(
    db: VersionDatabase, entity_type: EntityType, entity_id: str, before_version: int | None = None
) -> tuple[ConfigVersion, ...]:
    rows: Final = await db.query_raw(
        """
        SELECT version, change_type, created_by, created_at
        FROM "LiteLLM_ConfigVersion"
        WHERE entity_type = $1 AND entity_id = $2 AND ($3::integer IS NULL OR version < $3)
        ORDER BY version DESC LIMIT 100
        """,
        entity_type,
        entity_id,
        before_version,
    )
    return _VERSIONS.validate_python(tuple(rows))


async def get_config_version(
    db: VersionDatabase, entity_type: EntityType, entity_id: str, version: int
) -> ConfigVersionDetail:
    if not 1 <= version <= 2147483647:
        raise HTTPException(status_code=404, detail="Config version not found")
    rows: Final = await db.query_raw(
        """
        SELECT version, change_type, created_by, created_at, snapshot #>> '{}' AS snapshot
        FROM "LiteLLM_ConfigVersion"
        WHERE entity_type = $1 AND entity_id = $2 AND version = $3
        """,
        entity_type,
        entity_id,
        version,
    )
    if not rows:
        raise HTTPException(status_code=404, detail="Config version not found")
    stored: Final = _StoredVersion.model_validate(rows[0])
    decrypted: Final = decrypt_value_helper(stored.snapshot, key="config version")
    if decrypted is None:
        raise HTTPException(status_code=409, detail="Config version cannot be decrypted with the current salt key")
    return ConfigVersionDetail(
        version=stored.version,
        change_type=stored.change_type,
        created_by=stored.created_by,
        created_at=stored.created_at,
        snapshot=_SNAPSHOT.validate_json(decrypted),
    )


def version_response(version: ConfigVersionDetail, visible_fields: frozenset[str]) -> ConfigVersionDetail:
    return version.model_copy(update={"snapshot": {k: v for k, v in version.snapshot.items() if k in visible_fields}})


def rollback_snapshot(version: ConfigVersionDetail) -> Mapping[str, object]:
    if version.change_type == "delete":
        raise HTTPException(status_code=409, detail="Cannot roll back to a deleted configuration")
    return version.snapshot
