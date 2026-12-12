"""Who a video task belongs to, as recorded by its spend log row."""

import base64
from types import SimpleNamespace
from typing import Final

import pytest

from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.video_endpoints.ownership import (
    bind_video_id_to_caller,
    carry_video_ownership,
    verify_video_ownership,
    video_belongs_to_caller,
)
from litellm.types.proxy.auth.user_roles import LitellmUserRoles
from litellm.types.videos.main import VideoObject
from litellm.types.videos.utils import canonical_video_id, encode_video_id_with_provider

_SECRET: Final = "test-secret"


class _SpendLogsTable:
    def __init__(self, rows: dict[str, object]):
        self.rows: Final = rows
        self.lookups: Final[list[str]] = []

    async def find_unique(self, *, where: dict[str, object]) -> object:
        request_id: Final = str(where["request_id"])
        self.lookups.append(request_id)
        return self.rows.get(request_id)


class _PrismaClient:
    def __init__(self, rows: dict[str, object]):
        self.table: Final = _SpendLogsTable(rows)
        self.db: Final = SimpleNamespace(litellm_spendlogs=self.table)


def _row(
    *,
    api_key: str = "hashed-key",
    team_id: str | None = "team-a",
    call_type: str = "avideo_generation",
    custom_llm_provider: str = "volcengine",
) -> object:
    return SimpleNamespace(
        api_key=api_key,
        call_type=call_type,
        custom_llm_provider=custom_llm_provider,
        team_id=team_id,
    )


def _auth(
    *,
    token: str | None = "hashed-key",
    team_id: str | None = "team-a",
    role: LitellmUserRoles | None = None,
) -> UserAPIKeyAuth:
    return UserAPIKeyAuth(token=token, team_id=team_id, user_role=role)


@pytest.mark.asyncio
async def test_the_creating_key_owns_the_video():
    assert await video_belongs_to_caller("video_1", _auth(), _PrismaClient({"video_1": _row()}), "volcengine") is True


@pytest.mark.asyncio
async def test_a_teammate_does_not_own_the_video():
    row: Final = _row(api_key="another-key", team_id="team-a")

    assert await video_belongs_to_caller("video_1", _auth(), _PrismaClient({"video_1": row}), "volcengine") is False


@pytest.mark.asyncio
async def test_another_team_does_not_own_the_video():
    row: Final = _row(api_key="another-key", team_id="team-b")

    assert await video_belongs_to_caller("video_1", _auth(), _PrismaClient({"video_1": row}), "volcengine") is False


@pytest.mark.asyncio
async def test_another_key_in_a_team_less_video_does_not_own_it():
    row: Final = _row(api_key="another-key", team_id=None)

    assert (
        await video_belongs_to_caller(
            "video_1", _auth(token="hashed-key", team_id=None), _PrismaClient({"video_1": row}), "volcengine"
        )
        is False
    )


@pytest.mark.asyncio
async def test_a_non_video_spend_row_does_not_own_the_video():
    row: Final = _row(call_type="acompletion")

    assert await video_belongs_to_caller("video_1", _auth(), _PrismaClient({"video_1": row}), "volcengine") is False


@pytest.mark.asyncio
async def test_a_spend_row_for_another_provider_does_not_own_the_video():
    row: Final = _row(custom_llm_provider="openai")

    assert await video_belongs_to_caller("video_1", _auth(), _PrismaClient({"video_1": row}), "volcengine") is False


@pytest.mark.asyncio
async def test_a_proxy_admin_owns_every_video():
    row: Final = _row(api_key="another-key", team_id="team-b")

    assert (
        await video_belongs_to_caller(
            "video_1",
            _auth(role=LitellmUserRoles.PROXY_ADMIN),
            _PrismaClient({"video_1": row}),
            "volcengine",
        )
        is True
    )


@pytest.mark.asyncio
async def test_a_video_without_a_spend_row_is_unknown():
    assert await video_belongs_to_caller("video_1", _auth(), _PrismaClient({}), "volcengine") is None


@pytest.mark.asyncio
async def test_no_database_is_unknown():
    assert await video_belongs_to_caller("video_1", _auth(), None, "volcengine") is None


@pytest.mark.asyncio
async def test_the_lookup_tries_the_canonical_id_when_the_padding_is_missing():
    encoded: Final = encode_video_id_with_provider("task", "volcengine", "seedance")
    unpadded: Final = encoded.rstrip("=")
    prisma: Final = _PrismaClient({canonical_video_id(unpadded): _row()})

    assert await video_belongs_to_caller(unpadded, _auth(), prisma, "volcengine") is True
    assert prisma.table.lookups == [unpadded, canonical_video_id(unpadded)]


def _video(video_id: str) -> VideoObject:
    return VideoObject(id=video_id, object="video", status="queued")


def _bound_id(auth: UserAPIKeyAuth | None = None) -> str:
    video: Final = _video(encode_video_id_with_provider("task_1", "volcengine", "seedance"))
    bound: Final = bind_video_id_to_caller(video, auth or _auth(), secret=_SECRET)
    assert isinstance(bound, VideoObject)
    return bound.id


def _tampered_signature(bound: str) -> str:
    payload: Final = base64.b64decode(bound.removeprefix("video_")).decode()
    parts: Final = payload.split(";")
    tampered: Final = [
        f"sig:{'0' if part[4] != '0' else '1'}{part[5:]}" if part.startswith("sig:") else part for part in parts
    ]
    return "video_" + base64.b64encode(";".join(tampered).encode()).decode()


def test_a_bound_id_verifies_for_the_creating_key():
    assert verify_video_ownership(_bound_id(), _auth(), secret=_SECRET) is True


def test_a_bound_id_does_not_expose_the_owner_token():
    payload: Final = base64.b64decode(_bound_id().removeprefix("video_")).decode()

    assert "hashed-key" not in payload
    assert "team-a" not in payload


def test_a_bound_id_does_not_verify_for_a_teammate():
    assert verify_video_ownership(_bound_id(), _auth(token="another-key", team_id="team-a"), secret=_SECRET) is False


def test_a_bound_id_rejects_another_team_and_key():
    assert verify_video_ownership(_bound_id(), _auth(token="another-key", team_id="team-b"), secret=_SECRET) is False


def test_a_bound_id_verifies_for_a_proxy_admin():
    admin: Final = _auth(token="another-key", team_id="team-b", role=LitellmUserRoles.PROXY_ADMIN)

    assert verify_video_ownership(_bound_id(), admin, secret=_SECRET) is True


def test_a_view_only_admin_does_not_own_another_keys_video():
    viewer: Final = _auth(token="another-key", team_id="team-b", role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY)

    assert verify_video_ownership(_bound_id(), viewer, secret=_SECRET) is False


@pytest.mark.asyncio
async def test_a_view_only_admin_does_not_own_another_keys_spend_row():
    row: Final = _row(api_key="another-key", team_id="team-a")
    viewer: Final = _auth(role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY)

    assert await video_belongs_to_caller("video_1", viewer, _PrismaClient({"video_1": row}), "volcengine") is False


def test_a_tampered_signature_is_rejected():
    assert verify_video_ownership(_tampered_signature(_bound_id()), _auth(), secret=_SECRET) is False


def test_an_unsigned_id_is_unknown():
    assert verify_video_ownership(encode_video_id_with_provider("task_1", "volcengine", "seedance"), _auth()) is None


def test_binding_without_a_secret_leaves_the_id_unsigned(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr("litellm.proxy.video_endpoints.ownership._signing_secret", lambda: None)
    video: Final = _video(encode_video_id_with_provider("task_1", "volcengine", "seedance"))

    assert bind_video_id_to_caller(video, _auth()) is video


def test_carrying_ownership_re_signs_a_re_encoded_id():
    source: Final = _video(_bound_id())
    re_encoded: Final = _video(encode_video_id_with_provider("task_1", "volcengine", "seedance", deployment_id="dep-1"))

    carried: Final = carry_video_ownership(source.id, re_encoded, secret=_SECRET)

    assert isinstance(carried, VideoObject)
    assert verify_video_ownership(carried.id, _auth(), secret=_SECRET) is True
    assert verify_video_ownership(carried.id, _auth(token="another-key", team_id="team-b"), secret=_SECRET) is False


def test_carrying_a_tampered_source_does_not_re_sign():
    re_encoded: Final = _video(encode_video_id_with_provider("task_1", "volcengine", "seedance", deployment_id="dep-1"))

    carried: Final = carry_video_ownership(_tampered_signature(_bound_id()), re_encoded, secret=_SECRET)

    assert isinstance(carried, VideoObject)
    assert verify_video_ownership(carried.id, _auth(), secret=_SECRET) is None
