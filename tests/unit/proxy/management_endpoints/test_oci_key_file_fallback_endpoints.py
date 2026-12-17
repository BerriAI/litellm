import json
from collections.abc import Mapping
from contextlib import AbstractContextManager
from types import TracebackType
from typing import Final
from unittest.mock import MagicMock, patch

import pytest
from fastapi import HTTPException

from litellm.constants import ADMIN_AUTHORIZED_OCI_KEY_FILE_FALLBACKS_KEY
from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.auth.auth_utils import oci_fallback_target_digest, unverified_oci_key_file_fallback_policy
from litellm.proxy.management_endpoints.oci_key_file_fallback_endpoints import (
    AuthorizeOciKeyFileFallbacksRequest,
    authorize_unverified_oci_key_file_fallbacks,
    list_unverified_oci_key_file_fallbacks,
)

_ADMIN: Final = UserAPIKeyAuth(user_id="admin-1", user_role=LitellmUserRoles.PROXY_ADMIN)
_MEMBER: Final = UserAPIKeyAuth(user_id="member-1", user_role=LitellmUserRoles.INTERNAL_USER)
_TARGET_A: Final = {"model": "oci-a", "oci_key_file": "/keys/a.pem"}
_TARGET_B: Final = {"model": "oci-b", "oci_key_file": "/keys/b.pem"}
_LEGACY_SETTINGS: Final = {"num_retries": 2, "fallbacks": [{"oci-model": [_TARGET_A, _TARGET_B]}]}


class _RouterSettingsTable:
    """The two Postgres tables these endpoints read, keyed by table name then row id."""

    def __init__(self, rows: Mapping[str, Mapping[str, tuple[str | None, object]]]) -> None:
        self.rows: Final = {table: dict(table_rows) for table, table_rows in rows.items()}

    def _table(self, sql: str) -> str:
        return next(table for table in self.rows if f'"{table}"' in sql)

    async def query_raw(self, sql: str, *args: object) -> tuple[Mapping[str, object], ...]:
        table_rows: Final = self.rows[self._table(sql)]
        selected: Final = (
            self._locked(table_rows, str(args[0]))
            if "FOR UPDATE" in sql
            else self._page(table_rows, args[0] if "WHERE" in sql else None, args[-1])
        )
        return tuple(
            {"row_id": selected_id, "alias": alias, "router_settings": settings}
            for selected_id, (alias, settings) in selected
        )

    @staticmethod
    def _page(
        table_rows: Mapping[str, tuple[str | None, object]], after: object, limit: object
    ) -> tuple[tuple[str, tuple[str | None, object]], ...]:
        ordered: Final = sorted(item for item in table_rows.items() if after is None or item[0] > str(after))
        return tuple(ordered[: int(str(limit))])

    @staticmethod
    def _locked(
        table_rows: Mapping[str, tuple[str | None, object]], row_id: str
    ) -> tuple[tuple[str, tuple[str | None, object]], ...]:
        return ((row_id, table_rows[row_id]),) if row_id in table_rows else ()

    async def execute_raw(self, sql: str, settings: str, row_id: str) -> int:
        table_rows: Final = self.rows[self._table(sql)]
        table_rows[row_id] = (table_rows[row_id][0], json.loads(settings))
        return 1

    def tx(self) -> "_RouterSettingsTable":
        return self

    async def __aenter__(self) -> "_RouterSettingsTable":
        return self

    async def __aexit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: TracebackType | None
    ) -> None:
        return None


def _db() -> _RouterSettingsTable:
    return _RouterSettingsTable(
        {
            "LiteLLM_VerificationToken": {
                "hashed-legacy-key": ("legacy-key", _LEGACY_SETTINGS),
                "hashed-plain-key": ("plain-key", {"num_retries": 1}),
            },
            "LiteLLM_TeamTable": {
                "team-admin-saved": (
                    "admin-saved",
                    {
                        "fallbacks": [{"oci-model": [_TARGET_A]}],
                        ADMIN_AUTHORIZED_OCI_KEY_FILE_FALLBACKS_KEY: [oci_fallback_target_digest(_TARGET_A)],
                    },
                ),
            },
        }
    )


class _EvictedKeys:
    """Records the cache keys the endpoint evicts."""

    def __init__(self) -> None:
        self.keys: Final[list[str]] = []  # mutable-ok: records evictions in call order

    def delete_cache(self, key: str) -> None:
        self.keys.append(key)


def _proxy(db: _RouterSettingsTable) -> AbstractContextManager[object]:
    return patch("litellm.proxy.proxy_server.prisma_client", MagicMock(db=db))


def _cache(evicted: _EvictedKeys) -> AbstractContextManager[object]:
    return patch("litellm.proxy.proxy_server.user_api_key_cache", evicted)


@pytest.mark.asyncio
async def test_listing_names_only_rows_with_unauthorized_oci_key_file_targets() -> None:
    db: Final = _db()
    with _proxy(db):
        listing: Final = await list_unverified_oci_key_file_fallbacks(user_api_key_dict=_ADMIN)

    assert listing.model_dump(mode="json") == {
        "rows": [
            {
                "scope": "key",
                "id": "hashed-legacy-key",
                "alias": "legacy-key",
                "targets": sorted(
                    ({"digest": oci_fallback_target_digest(target), **target} for target in (_TARGET_A, _TARGET_B)),
                    key=lambda target: target["digest"],
                ),
            }
        ],
        "next_after": None,
    }


@pytest.mark.asyncio
async def test_listing_teams_skips_a_team_whose_targets_an_admin_already_authorized() -> None:
    db: Final = _db()
    db.rows["LiteLLM_TeamTable"]["team-legacy"] = ("legacy-team", {"fallbacks": [{"oci-model": [_TARGET_B]}]})
    with _proxy(db):
        listing: Final = await list_unverified_oci_key_file_fallbacks(user_api_key_dict=_ADMIN, scope="team")

    assert [(row.scope, row.id, row.alias) for row in listing.rows] == [("team", "team-legacy", "legacy-team")]
    assert listing.next_after is None


@pytest.mark.asyncio
async def test_listing_pages_through_every_row_in_primary_key_order() -> None:
    db: Final = _db()
    with _proxy(db):
        first: Final = await list_unverified_oci_key_file_fallbacks(user_api_key_dict=_ADMIN, limit=1)
        second: Final = await list_unverified_oci_key_file_fallbacks(
            user_api_key_dict=_ADMIN, after=first.next_after, limit=1
        )
        third: Final = await list_unverified_oci_key_file_fallbacks(
            user_api_key_dict=_ADMIN, after=second.next_after, limit=1
        )

    assert [(tuple(row.id for row in page.rows), page.next_after) for page in (first, second, third)] == [
        (("hashed-legacy-key",), "hashed-legacy-key"),
        ((), "hashed-plain-key"),
        ((), None),
    ]


@pytest.mark.asyncio
async def test_authorizing_one_target_serves_it_and_keeps_the_rest_of_the_row() -> None:
    db: Final = _db()
    digest_a: Final = oci_fallback_target_digest(_TARGET_A)
    with (
        _proxy(db),
        _cache(evicted := _EvictedKeys()),
        patch("litellm.proxy.proxy_server.proxy_logging_obj", None),
    ):
        remaining: Final = await authorize_unverified_oci_key_file_fallbacks(
            AuthorizeOciKeyFileFallbacksRequest(scope="key", id="hashed-legacy-key", digests=(digest_a,)),
            user_api_key_dict=_ADMIN,
        )

    stored: Final = db.rows["LiteLLM_VerificationToken"]["hashed-legacy-key"][1]
    assert stored == {**_LEGACY_SETTINGS, ADMIN_AUTHORIZED_OCI_KEY_FILE_FALLBACKS_KEY: [digest_a]}
    policy: Final = unverified_oci_key_file_fallback_policy(stored)
    assert policy is not None
    assert policy.authorized_digests == frozenset({digest_a})
    assert [(row.id, tuple(target.digest for target in row.targets)) for row in remaining.rows] == [
        ("hashed-legacy-key", (oci_fallback_target_digest(_TARGET_B),))
    ]
    assert evicted.keys == ["hashed-legacy-key"]


@pytest.mark.asyncio
async def test_authorizing_a_team_target_evicts_the_cached_team() -> None:
    db: Final = _db()
    db.rows["LiteLLM_TeamTable"]["team-legacy"] = ("legacy-team", {"fallbacks": [{"oci-model": [_TARGET_B]}]})
    with (
        _proxy(db),
        _cache(evicted := _EvictedKeys()),
        patch("litellm.proxy.proxy_server.proxy_logging_obj", None),
    ):
        remaining: Final = await authorize_unverified_oci_key_file_fallbacks(
            AuthorizeOciKeyFileFallbacksRequest(
                scope="team", id="team-legacy", digests=(oci_fallback_target_digest(_TARGET_B),)
            ),
            user_api_key_dict=_ADMIN,
        )

    assert remaining.rows == ()
    assert unverified_oci_key_file_fallback_policy(db.rows["LiteLLM_TeamTable"]["team-legacy"][1]) is None
    assert {"team_id:team-legacy", "team_alias:legacy-team"} <= set(evicted.keys)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("row_id", "digest", "status_code"),
    [
        pytest.param("hashed-missing-key", oci_fallback_target_digest(_TARGET_A), 404, id="missing_row"),
        pytest.param(
            "hashed-legacy-key",
            oci_fallback_target_digest({"model": "oci-a", "oci_key_file": "/keys/moved.pem"}),
            400,
            id="target_changed_since_listing",
        ),
        pytest.param("hashed-plain-key", oci_fallback_target_digest(_TARGET_A), 400, id="row_without_oci_targets"),
    ],
)
async def test_authorizing_a_target_the_row_does_not_hold_changes_nothing(
    row_id: str, digest: str, status_code: int
) -> None:
    db: Final = _db()
    before: Final = {table: dict(rows) for table, rows in db.rows.items()}
    with _proxy(db), pytest.raises(HTTPException) as refused:
        await authorize_unverified_oci_key_file_fallbacks(
            AuthorizeOciKeyFileFallbacksRequest(scope="key", id=row_id, digests=(digest,)),
            user_api_key_dict=_ADMIN,
        )

    assert refused.value.status_code == status_code
    assert db.rows == before


@pytest.mark.asyncio
async def test_non_admin_callers_can_neither_list_nor_authorize() -> None:
    db: Final = _db()
    before: Final = {table: dict(rows) for table, rows in db.rows.items()}
    with _proxy(db):
        with pytest.raises(HTTPException) as list_refused:
            await list_unverified_oci_key_file_fallbacks(user_api_key_dict=_MEMBER)
        with pytest.raises(HTTPException) as authorize_refused:
            await authorize_unverified_oci_key_file_fallbacks(
                AuthorizeOciKeyFileFallbacksRequest(
                    scope="key", id="hashed-legacy-key", digests=(oci_fallback_target_digest(_TARGET_A),)
                ),
                user_api_key_dict=_MEMBER,
            )

    assert (list_refused.value.status_code, authorize_refused.value.status_code) == (403, 403)
    assert db.rows == before


def test_authorize_request_needs_at_least_one_digest() -> None:
    with pytest.raises(ValueError, match="digests"):
        AuthorizeOciKeyFileFallbacksRequest(scope="key", id="hashed-legacy-key", digests=())
