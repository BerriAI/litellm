"""Who a video task belongs to."""

import base64
import hashlib
import hmac
import os
from collections.abc import Mapping
from typing import Final, Protocol, cast  # noqa: TID251  # untyped Prisma table

from pydantic import TypeAdapter

from litellm.proxy._types import UserAPIKeyAuth, hash_token
from litellm.repositories.spend_logs_repository import SpendLogsRepository
from litellm.types.proxy.auth.user_roles import LitellmUserRoles
from litellm.types.utils import CallTypes
from litellm.types.videos.main import VideoObject
from litellm.types.videos.utils import canonical_video_id

_OWNER_PREFIX: Final = "owner:"
_SIGNATURE_PREFIX: Final = "sig:"
_ADMIN_ROLES: Final = frozenset({LitellmUserRoles.PROXY_ADMIN})
_OWNERSHIP_KEY_LABEL: Final = b"litellm-video-ownership"
_OWNER_CLAIM_LABEL: Final = "litellm-video-owner:"
_SETTINGS_ADAPTER: Final = TypeAdapter(dict[str, object])
_VIDEO_CREATE_CALL_TYPES: Final = frozenset({CallTypes.video_generation.value, CallTypes.avideo_generation.value})


class _SpendLogRow(Protocol):
    api_key: str
    call_type: str
    custom_llm_provider: str | None
    team_id: str | None


class _SpendLogsTable(Protocol):
    async def find_unique(self, *, where: Mapping[str, object]) -> _SpendLogRow | None: ...


def _base_secret() -> str | None:
    explicit: Final = os.getenv("LITELLM_VIDEO_OWNERSHIP_SECRET")
    if explicit:
        return explicit
    salt: Final = os.getenv("LITELLM_SALT_KEY")
    if salt:
        return salt
    from litellm.proxy.proxy_server import (
        general_settings,  # pyright: ignore[reportUnknownVariableType]  # untyped proxy global
        master_key,
    )

    settings: Final = _SETTINGS_ADAPTER.validate_python(general_settings)
    secret: Final = master_key or settings.get("master_key")
    return secret if isinstance(secret, str) and secret else None


def _signing_secret() -> str | None:
    base: Final = _base_secret()
    if base is None:
        return None
    return hmac.new(base.encode(), _OWNERSHIP_KEY_LABEL, hashlib.sha256).hexdigest()


def _payload(video_id: str) -> str | None:
    if not video_id.startswith("video_"):
        return None
    try:
        raw: Final = video_id.removeprefix("video_")
        encoded: Final = raw + "=" * (-len(raw) % 4)
        decoded: Final = base64.b64decode(encoded.encode()).decode()
    except (ValueError, UnicodeDecodeError):
        return None
    return decoded if ";" in decoded else None


def _part(parts: tuple[str, ...], prefix: str) -> str | None:
    return next((part.removeprefix(prefix) or None for part in parts if part.startswith(prefix)), None)


def _ownership(payload: str) -> tuple[str | None, str | None]:
    parts: Final = tuple(payload.split(";"))
    return _part(parts, _OWNER_PREFIX), _part(parts, _SIGNATURE_PREFIX)


def _without_signature(payload: str) -> str:
    return ";".join(part for part in payload.split(";") if not part.startswith(_SIGNATURE_PREFIX))


def _without_ownership(payload: str) -> str:
    return ";".join(part for part in payload.split(";") if not part.startswith((_OWNER_PREFIX, _SIGNATURE_PREFIX)))


def _sign(secret: str, payload: str) -> str:
    return hmac.new(secret.encode(), payload.encode(), hashlib.sha256).hexdigest()


def _owner_claim(secret: str, owner: str) -> str:
    return hmac.new(secret.encode(), f"{_OWNER_CLAIM_LABEL}{owner}".encode(), hashlib.sha256).hexdigest()


def _signed_payload(payload: str, claim: str) -> str:
    return f"{_without_ownership(payload)};{_OWNER_PREFIX}{claim}"


def _signed_video_id(payload: str, claim: str, secret: str) -> str:
    signed: Final = _signed_payload(payload, claim)
    encoded: Final = base64.b64encode(f"{signed};{_SIGNATURE_PREFIX}{_sign(secret, signed)}".encode()).decode()
    return f"video_{encoded}"


def _caller_token(user_api_key_dict: UserAPIKeyAuth) -> str | None:
    if user_api_key_dict.token:
        return user_api_key_dict.token
    return hash_token(user_api_key_dict.api_key) if user_api_key_dict.api_key else None


def bind_video_id_to_caller(
    response: object,
    user_api_key_dict: UserAPIKeyAuth,
    secret: str | None = None,
) -> object:
    """Sign the returned video id with the key that created it."""
    if not isinstance(response, VideoObject) or not response.id:
        return response
    payload: Final = _payload(response.id)
    owner: Final = _caller_token(user_api_key_dict)
    signing_secret: Final = secret or _signing_secret()
    if payload is None or owner is None or signing_secret is None:
        return response
    updated: Final = response.model_copy(  # pyright: ignore[reportUnknownMemberType]  # untyped stub
        update={"id": _signed_video_id(payload, _owner_claim(signing_secret, owner), signing_secret)}
    )
    return updated


def verify_video_ownership(
    video_id: str,
    user_api_key_dict: UserAPIKeyAuth,
    secret: str | None = None,
) -> bool | None:
    """Whether a signed video id names the caller, or None when the id carries no signature."""
    payload: Final = _payload(video_id)
    if payload is None:
        return None
    claim, signature = _ownership(payload)
    if claim is None and signature is None:
        return None
    signing_secret: Final = secret or _signing_secret()
    if claim is None or signature is None or signing_secret is None:
        return False
    if not hmac.compare_digest(signature, _sign(signing_secret, _without_signature(payload))):
        return False
    if user_api_key_dict.user_role in _ADMIN_ROLES:
        return True
    owner: Final = _caller_token(user_api_key_dict)
    if owner is None:
        return False
    return hmac.compare_digest(claim, _owner_claim(signing_secret, owner))


def carry_video_ownership(source_video_id: str | None, response: object, secret: str | None = None) -> object:
    """Re-sign a re-encoded response id with the verified owner of the id the caller sent."""
    if source_video_id is None or not isinstance(response, VideoObject) or not response.id:
        return response
    source_payload: Final = _payload(source_video_id)
    if source_payload is None:
        return response
    claim, signature = _ownership(source_payload)
    signing_secret: Final = secret or _signing_secret()
    if claim is None or signature is None or signing_secret is None:
        return response
    if not hmac.compare_digest(signature, _sign(signing_secret, _without_signature(source_payload))):
        return response
    response_payload: Final = _payload(response.id)
    if response_payload is None:
        return response
    updated: Final = response.model_copy(  # pyright: ignore[reportUnknownMemberType]  # untyped stub
        update={"id": _signed_video_id(response_payload, claim, signing_secret)}
    )
    return updated


async def video_belongs_to_caller(
    video_id: str,
    user_api_key_dict: UserAPIKeyAuth,
    prisma_client: object,
    custom_llm_provider: str,
) -> bool | None:
    """Whether the spend log row for an unsigned video names the caller's key and provider.

    Returns None when no spend log row records the video, so callers can fall back to the
    model access check that older and unlogged videos rely on.
    """
    if prisma_client is None:
        return None

    table: Final = cast(  # cast-ok: Prisma table is untyped
        _SpendLogsTable, SpendLogsRepository(prisma_client).table
    )
    candidates: Final = dict.fromkeys((video_id, canonical_video_id(video_id)))
    rows: Final = tuple([await table.find_unique(where={"request_id": candidate}) for candidate in candidates])
    row: Final = next((found for found in rows if found is not None), None)
    if row is None:
        return None
    if row.call_type not in _VIDEO_CREATE_CALL_TYPES:
        return False
    if row.custom_llm_provider != custom_llm_provider:
        return False
    if user_api_key_dict.user_role in _ADMIN_ROLES:
        return True
    owner: Final = _caller_token(user_api_key_dict)
    return owner is not None and row.api_key == owner
