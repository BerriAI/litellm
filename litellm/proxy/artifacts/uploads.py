"""One short-lived Redis hash per upload. Only an authenticated MCP call can reserve or consume one."""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256
from typing import Final

from pydantic import ConfigDict, Field, TypeAdapter, ValidationError

from litellm._internal_context import with_service_target
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.artifacts.files import Manifest
from litellm.proxy.artifacts.service import PublishRequest, Refused
from litellm.types.llms.base_model import LiteLLMBaseModel

TTL: Final = 300
UNAVAILABLE: Final = Refused("File publishing needs shared Redis. Check the gateway's Redis configuration.")
NOT_FOUND: Final = Refused("Upload missing, expired, or already used. Start a new upload.")
_LIMITED: Final = Refused("Too many uploads. Try again in five minutes.")
_RESERVE: Final = """
if redis.call('EXISTS', KEYS[1]) == 1 then return 0 end
redis.call('HSET', KEYS[1], 'owner', ARGV[1], 'manifest', ARGV[2])
return redis.call('EXPIRE', KEYS[1], ARGV[3])
"""
_PENDING: Final = """
if redis.call('HEXISTS', KEYS[1], 'content') == 1 then return nil end
return redis.call('HGET', KEYS[1], 'manifest')
"""
_STAGE: Final = """
if redis.call('HGET', KEYS[1], 'manifest') ~= ARGV[1] then return 0 end
return redis.call('HSETNX', KEYS[1], 'content', ARGV[2])
"""
_READ: Final = """
if redis.call('HGET', KEYS[1], 'owner') ~= ARGV[1] then return nil end
local page = redis.call('HMGET', KEYS[1], 'manifest', 'content')
if not page[2] then return nil end
return page
"""
_CLAIM: Final = """
if redis.call('HGET', KEYS[1], 'owner') ~= ARGV[1] then return 0 end
if redis.call('HEXISTS', KEYS[1], 'content') == 0 then return 0 end
return redis.call('DEL', KEYS[1])
"""
_PAGE: Final = TypeAdapter(tuple[str, str])


class Reservation(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True)

    manifest: Manifest
    revision: datetime | None


UPLOAD_ID: Final = "^[0-9a-f]{32}$"


class Completion(LiteLLMBaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    upload_id: str = Field(pattern=UPLOAD_ID)


def _owner(key: UserAPIKeyAuth) -> str:
    principal: Final = (
        key.user_id,
        key.team_id,
        key.api_key,
        key.end_user_id,
        key.mcp_toolset_id,
        key.mcp_session_resource_server_ids,
    )
    return sha256(repr(principal).encode()).hexdigest()


@with_service_target("artifact_uploads")
async def _execute(script: str, upload_id: str, *args: str | int) -> object:
    from litellm.proxy.proxy_server import redis_usage_cache

    if redis_usage_cache is None:
        return UNAVAILABLE
    try:
        return await redis_usage_cache.async_register_script(script)([f"artifact:upload:{upload_id}"], args)
    except Exception:  # noqa: BLE001  # Never fall back to a per-worker cache or expose Redis diagnostics.
        return UNAVAILABLE


@with_service_target("artifact_uploads")
async def reserve(upload_id: str, key: UserAPIKeyAuth, reservation: Reservation) -> Refused | None:
    from litellm.proxy.proxy_server import redis_usage_cache

    if redis_usage_cache is None:
        return UNAVAILABLE
    try:
        count: Final = await redis_usage_cache.async_increment(f"artifact:uploads:{key.user_id}", 1, ttl=TTL)
    except Exception:  # noqa: BLE001  # Fail closed if we cannot bound pending bytes per user.
        return UNAVAILABLE
    if count > 12:
        return _LIMITED
    saved: Final = await _execute(_RESERVE, upload_id, _owner(key), reservation.model_dump_json(), TTL)
    return None if saved == 1 else UNAVAILABLE


async def pending(upload_id: str) -> Reservation | Refused:
    raw: Final = await _execute(_PENDING, upload_id)
    if isinstance(raw, Refused):
        return raw
    try:
        return Reservation.model_validate_json(raw) if isinstance(raw, (bytes, str)) else NOT_FOUND
    except ValidationError:
        return UNAVAILABLE


async def stage(upload_id: str, reservation: Reservation, page: str) -> Refused | None:
    saved: Final = await _execute(_STAGE, upload_id, reservation.model_dump_json(), page)
    if isinstance(saved, Refused):
        return saved
    return None if saved == 1 else NOT_FOUND


@dataclass(frozen=True, slots=True)
class StagedUpload:
    upload_id: str
    document: PublishRequest
    revision: datetime | None

    async def claim(self, key: UserAPIKeyAuth) -> Refused | None:
        claimed: Final = await _execute(_CLAIM, self.upload_id, _owner(key))
        if isinstance(claimed, Refused):
            return claimed
        return None if claimed == 1 else NOT_FOUND


async def read_staged(upload_id: str, key: UserAPIKeyAuth) -> StagedUpload | Refused:
    raw: Final = await _execute(_READ, upload_id, _owner(key))
    if isinstance(raw, Refused):
        return raw
    if not isinstance(raw, Sequence):
        return NOT_FOUND
    try:
        metadata, content = _PAGE.validate_python(raw)
        reservation: Final = Reservation.model_validate_json(metadata)
        manifest: Final = reservation.manifest
        document: Final = PublishRequest(
            title=manifest.page_title,
            artifact_id=manifest.artifact_id,
            content=content,
            format="markdown" if manifest.files[0].extension == ".md" else "html",
        )
        return StagedUpload(upload_id, document, reservation.revision)
    except ValidationError:
        return UNAVAILABLE
