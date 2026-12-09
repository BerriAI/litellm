"""
Unit tests for /v1/memory CRUD endpoints.

Uses FastAPI TestClient with an in-memory fake of the Prisma memory table.
Auth is overridden so we can simulate different callers (admin vs. scoped).
We patch the endpoint module's `_require_prisma` helper so we never need the
real proxy_server import chain (which pulls heavy optional deps).
"""

import json
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient


from litellm.proxy._types import LitellmUserRoles, UserAPIKeyAuth
from litellm.proxy.memory.memory_endpoints import _visibility_filter, router


def _make_row(
    memory_id: str = "mem-1",
    key: str = "notes",
    value: str = "hello",
    user_id: Optional[str] = "user-a",
    team_id: Optional[str] = "team-a",
    metadata: Optional[Any] = None,
) -> MagicMock:
    """Build a Prisma-like row object."""
    now = datetime.now(timezone.utc)
    row = MagicMock()
    row.memory_id = memory_id
    row.key = key
    row.value = value
    row.metadata = metadata
    row.user_id = user_id
    row.team_id = team_id
    row.created_at = now
    row.created_by = user_id
    row.updated_at = now
    row.updated_by = user_id
    return row


class _InMemoryMemoryTable:
    """Tiny fake of prisma_client.db.litellm_memorytable used by the endpoints."""

    def __init__(self):
        self.rows: List[MagicMock] = []
        self._counter = 0

    def _matches(self, row: MagicMock, where: Dict[str, Any]) -> bool:
        for k, v in where.items():
            if k == "AND":
                if not all(self._matches(row, clause) for clause in v):
                    return False
                continue
            if k == "OR":
                if not any(self._matches(row, clause) for clause in v):
                    return False
                continue
            # Support Prisma-style filter dicts: {"startsWith": "..."}, etc.
            if isinstance(v, dict):
                actual = getattr(row, k, None)
                if "startsWith" in v:
                    if not isinstance(actual, str) or not actual.startswith(v["startsWith"]):
                        return False
                    continue
                if "equals" in v:
                    if actual != v["equals"]:
                        return False
                    continue
                # Unknown filter — fall back to inequality (treat as no match).
                return False
            if getattr(row, k, None) != v:
                return False
        return True

    def _filter(self, where: Optional[Dict[str, Any]]) -> List[MagicMock]:
        if not where:
            return list(self.rows)
        return [r for r in self.rows if self._matches(r, where)]

    async def create(self, data: Dict[str, Any]) -> MagicMock:
        import json as _json

        # Key is unique per owner scope (matching the partial unique indexes).
        new_user_id = data.get("user_id")
        new_team_id = data.get("team_id")
        for r in self.rows:
            if r.key != data["key"]:
                continue
            same_user = new_user_id is not None and r.user_id == new_user_id
            same_team = new_team_id is not None and r.team_id == new_team_id
            both_global = new_user_id is None and new_team_id is None and r.user_id is None and r.team_id is None
            if same_user or same_team or both_global:
                raise Exception("UniqueViolation: duplicate key")
        self._counter += 1
        # Mirror real Prisma read-side behavior for `Json?` columns: writes
        # come in as JSON strings (the endpoint pre-processes via
        # `_serialize_metadata_for_prisma`), and Prisma deserializes them
        # back to Python values on read.
        metadata = data.get("metadata")
        if isinstance(metadata, str):
            try:
                metadata = _json.loads(metadata)
            except ValueError:
                pass
        row = _make_row(
            memory_id=f"mem-{self._counter}",
            key=data["key"],
            value=data["value"],
            user_id=data.get("user_id"),
            team_id=data.get("team_id"),
            metadata=metadata,
        )
        row.created_by = data.get("created_by")
        row.updated_by = data.get("updated_by")
        self.rows.append(row)
        return row

    async def count(self, where: Optional[Dict[str, Any]] = None) -> int:
        return len(self._filter(where))

    async def find_many(
        self,
        where: Optional[Dict[str, Any]] = None,
        order: Optional[Dict[str, str]] = None,
        skip: int = 0,
        take: Optional[int] = None,
    ) -> List[MagicMock]:
        _ = order
        out = self._filter(where)
        if skip:
            out = out[skip:]
        if take is not None:
            out = out[:take]
        return out

    async def update(self, where: Dict[str, Any], data: Dict[str, Any]) -> MagicMock:
        import json as _json

        for r in self.rows:
            if r.memory_id == where["memory_id"]:
                for k, v in data.items():
                    # Mirror real Prisma's read behavior for `Json?` columns:
                    # the endpoint sends JSON strings via
                    # `_serialize_metadata_for_prisma`, and Prisma
                    # round-trips them back to Python values.
                    if k == "metadata" and isinstance(v, str):
                        try:
                            v = _json.loads(v)
                        except ValueError:
                            pass
                    setattr(r, k, v)
                return r
        raise Exception("Not found")

    async def delete(self, where: Dict[str, Any]) -> MagicMock:
        for i, r in enumerate(self.rows):
            if r.memory_id == where["memory_id"]:
                return self.rows.pop(i)
        raise Exception("Not found")


class _InMemoryTeamTable:
    """
    Tiny fake of `prisma_client.db.litellm_teamtable` — only `find_unique`
    is exercised by the memory router (for team-admin checks).
    """

    def __init__(self):
        self.teams: List[Any] = []

    async def find_unique(self, where: Dict[str, Any]) -> Optional[Any]:
        team_id = where["team_id"]
        for t in self.teams:
            if getattr(t, "team_id", None) == team_id:
                return t
        return None


def _make_team(team_id: str, *, admin_user_ids: List[str]) -> Any:
    """Build a real Prisma team row.

    `members_with_roles` is a JSON column, so Prisma deserializes it into plain
    dicts, not `Member` objects. A stub that hands back attribute-style members
    would let the router read `member.role` off something Prisma never returns.
    """
    from prisma import models as prisma_models

    now = datetime.now(timezone.utc)
    return prisma_models.LiteLLM_TeamTable(
        team_id=team_id,
        organization_id=None,
        members_with_roles=json.dumps([{"user_id": uid, "role": "admin"} for uid in admin_user_ids]),
        metadata="{}",
        models=[],
        blocked=False,
        created_at=now,
        updated_at=now,
        spend=0.0,
        model_spend="{}",
        model_max_budget="{}",
        admins=[],
        members=[],
        team_member_permissions=[],
        access_group_ids=[],
        policies=[],
        default_team_member_models=[],
        allow_team_guardrail_config=False,
    )


def _make_prisma() -> MagicMock:
    client = MagicMock()
    client.db = MagicMock()
    client.db.litellm_memorytable = _InMemoryMemoryTable()
    client.db.litellm_teamtable = _InMemoryTeamTable()
    return client


def _make_client(auth: UserAPIKeyAuth) -> TestClient:
    from litellm.proxy.auth.user_api_key_auth import user_api_key_auth

    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[user_api_key_auth] = lambda: auth
    return TestClient(app, raise_server_exceptions=True)


def _user_auth(user_id: str = "user-a", team_id: str = "team-a") -> UserAPIKeyAuth:
    return UserAPIKeyAuth(api_key="sk-test", user_id=user_id, team_id=team_id)


def _admin_auth() -> UserAPIKeyAuth:
    return UserAPIKeyAuth(
        api_key="sk-admin",
        user_id="admin",
        user_role=LitellmUserRoles.PROXY_ADMIN,
    )


def _admin_viewer_auth() -> UserAPIKeyAuth:
    return UserAPIKeyAuth(
        api_key="sk-viewer",
        user_id="viewer",
        user_role=LitellmUserRoles.PROXY_ADMIN_VIEW_ONLY,
    )


def _patch_prisma(prisma: Any):
    """Patch the endpoint module's _require_prisma to return our fake."""
    return patch(
        "litellm.proxy.memory.memory_endpoints._require_prisma",
        return_value=prisma,
    )


class TestMemoryEndpoints:
    def setup_method(self):
        self.prisma = _make_prisma()

    def test_create_memory_defaults_scope_to_caller(self):
        client = _make_client(_user_auth("user-a", "team-a"))
        with _patch_prisma(self.prisma):
            resp = client.post("/v1/memory", json={"key": "notes", "value": "hello"})
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["key"] == "notes"
        assert body["value"] == "hello"
        assert body["user_id"] == "user-a"
        assert body["team_id"] == "team-a"

    def test_create_memory_with_metadata_jsonifies_for_prisma(self):
        """
        Regression: prisma-client-python rejects bare dicts / None on `Json?`
        columns with `DataError: metadata should be of any of the following
        types: NullableJsonNullValueInput, Json`. The endpoint follows the
        rest of the proxy's pattern (`jsonify_object`) and JSON-encodes dict
        metadata to a string before handing it to Prisma.
        """
        import json as _json

        table = self.prisma.db.litellm_memorytable
        original_create = table.create
        captured: Dict[str, Any] = {}

        async def spy_create(data: Dict[str, Any]):
            captured["data"] = dict(data)
            return await original_create(data)

        table.create = spy_create  # type: ignore[assignment]

        client = _make_client(_user_auth("user-a", "team-a"))
        with _patch_prisma(self.prisma):
            resp = client.post(
                "/v1/memory",
                json={
                    "key": "agent_memory_id",
                    "value": "hello world",
                    "metadata": {"key": "value"},
                },
            )
        assert resp.status_code == 200, resp.text
        sent_metadata = captured["data"]["metadata"]
        assert isinstance(sent_metadata, str)
        assert _json.loads(sent_metadata) == {"key": "value"}
        assert resp.json()["metadata"] == {"key": "value"}

    def test_create_memory_with_list_metadata_jsonifies_for_prisma(self):
        """
        `metadata` is typed `Optional[Any]` — callers may legitimately send
        a JSON array (e.g. a list of tag objects). Lists must also be
        JSON-stringified before reaching Prisma; otherwise prisma-client-
        python raises the same `DataError` this PR is meant to fix.
        """
        import json as _json

        table = self.prisma.db.litellm_memorytable
        original_create = table.create
        captured: Dict[str, Any] = {}

        async def spy_create(data: Dict[str, Any]):
            captured["data"] = dict(data)
            return await original_create(data)

        table.create = spy_create  # type: ignore[assignment]

        client = _make_client(_user_auth("user-a", "team-a"))
        with _patch_prisma(self.prisma):
            resp = client.post(
                "/v1/memory",
                json={
                    "key": "agent_memory_id",
                    "value": "hello world",
                    "metadata": [{"tag": "work"}, {"tag": "shared"}],
                },
            )
        assert resp.status_code == 200, resp.text
        sent_metadata = captured["data"]["metadata"]
        assert isinstance(sent_metadata, str)
        assert _json.loads(sent_metadata) == [{"tag": "work"}, {"tag": "shared"}]
        assert resp.json()["metadata"] == [{"tag": "work"}, {"tag": "shared"}]

    def test_put_memory_with_list_metadata_jsonifies_for_prisma(self):
        """Same regression as the POST list-metadata test, but for PUT-create."""
        import json as _json

        table = self.prisma.db.litellm_memorytable
        original_create = table.create
        captured: Dict[str, Any] = {}

        async def spy_create(data: Dict[str, Any]):
            captured["data"] = dict(data)
            return await original_create(data)

        table.create = spy_create  # type: ignore[assignment]

        client = _make_client(_user_auth("user-a", "team-a"))
        with _patch_prisma(self.prisma):
            resp = client.put(
                "/v1/memory/notes",
                json={"value": "v", "metadata": [1, 2, 3]},
            )
        assert resp.status_code == 200, resp.text
        sent_metadata = captured["data"]["metadata"]
        assert isinstance(sent_metadata, str)
        assert _json.loads(sent_metadata) == [1, 2, 3]
        assert resp.json()["metadata"] == [1, 2, 3]

    def test_put_memory_update_with_list_metadata_jsonifies_for_prisma(self):
        """Same regression as the POST list-metadata test, but for PUT-update."""
        import json as _json

        table = self.prisma.db.litellm_memorytable
        table.rows.append(
            _make_row(
                memory_id="m1",
                key="notes",
                value="old",
                user_id="user-a",
                team_id="team-a",
                metadata={"tag": "old"},
            )
        )

        original_update = table.update
        captured: Dict[str, Any] = {}

        async def spy_update(where, data):
            captured["data"] = dict(data)
            return await original_update(where, data)

        table.update = spy_update  # type: ignore[assignment]

        client = _make_client(_user_auth("user-a", "team-a"))
        with _patch_prisma(self.prisma):
            resp = client.put(
                "/v1/memory/notes",
                json={"metadata": [{"a": 1}]},
            )
        assert resp.status_code == 200, resp.text
        sent_metadata = captured["data"]["metadata"]
        assert isinstance(sent_metadata, str)
        assert _json.loads(sent_metadata) == [{"a": 1}]
        assert resp.json()["metadata"] == [{"a": 1}]

    def test_create_memory_with_string_metadata_jsonifies_for_prisma(self):
        """
        `metadata: Optional[Any]` permits JSON scalars too (string, number,
        bool). A bare Python string like `"hello"` is NOT valid JSON for
        Postgres `jsonb` — it must be JSON-encoded as `"\"hello\""`.
        Without that encoding Prisma still raises `DataError`.
        """
        import json as _json

        table = self.prisma.db.litellm_memorytable
        original_create = table.create
        captured: Dict[str, Any] = {}

        async def spy_create(data: Dict[str, Any]):
            captured["data"] = dict(data)
            return await original_create(data)

        table.create = spy_create  # type: ignore[assignment]

        client = _make_client(_user_auth("user-a", "team-a"))
        with _patch_prisma(self.prisma):
            resp = client.post(
                "/v1/memory",
                json={"key": "k", "value": "v", "metadata": "hello"},
            )
        assert resp.status_code == 200, resp.text
        sent_metadata = captured["data"]["metadata"]
        assert isinstance(sent_metadata, str)
        # Encoded as JSON string literal — `_json.loads` round-trips back.
        assert _json.loads(sent_metadata) == "hello"
        assert resp.json()["metadata"] == "hello"

    def test_create_memory_duplicate_key_returns_409(self):
        client = _make_client(_user_auth("user-a", "team-a"))
        with _patch_prisma(self.prisma):
            r1 = client.post("/v1/memory", json={"key": "k", "value": "v1"})
            assert r1.status_code == 200
            r2 = client.post("/v1/memory", json={"key": "k", "value": "v2"})
        assert r2.status_code == 409

    def test_non_admin_cannot_set_foreign_user_id(self):
        client = _make_client(_user_auth("user-a", "team-a"))
        with _patch_prisma(self.prisma):
            resp = client.post(
                "/v1/memory",
                json={"key": "notes", "value": "x", "user_id": "user-b"},
            )
        assert resp.status_code == 403

    def test_create_memory_identity_less_caller_returns_400(self):
        """
        A non-admin caller with neither user_id nor team_id would produce an
        orphan row unreachable by the visibility filter. Reject up front.
        """
        client = _make_client(UserAPIKeyAuth(api_key="sk-anon"))
        with _patch_prisma(self.prisma):
            resp = client.post("/v1/memory", json={"key": "notes", "value": "x"})
        assert resp.status_code == 400

    def test_put_memory_admin_can_bootstrap_foreign_scope(self):
        """PUT-create should mirror POST's admin scope override."""
        client = _make_client(_admin_auth())
        with _patch_prisma(self.prisma):
            resp = client.put(
                "/v1/memory/notes",
                json={"value": "x", "user_id": "some-user", "team_id": "some-team"},
            )
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["user_id"] == "some-user"
        assert body["team_id"] == "some-team"

    def test_put_memory_race_returns_update_on_unique_violation(self):
        """
        Simulate the check-then-create race: _find_memory_for_caller says the
        row doesn't exist, then the create call gets a unique-constraint
        violation (a concurrent writer beat us). The handler should re-read
        and fall through to an update instead of surfacing a 500.
        """
        table = self.prisma.db.litellm_memorytable

        original_create = table.create
        original_find_many = table.find_many
        pre_create_calls = {"n": 0}

        async def racing_create(data):
            # On the very first create call we issue during the upsert, pretend
            # another writer inserted the row just before us.
            pre_create_calls["n"] += 1
            if pre_create_calls["n"] == 1:
                table.rows.append(
                    _make_row(
                        memory_id="m-race",
                        key=data["key"],
                        value="from-other-writer",
                        user_id="user-a",
                        team_id="team-a",
                    )
                )
                raise Exception("UniqueViolation: duplicate key (raced)")
            return await original_create(data)

        table.create = racing_create  # type: ignore[assignment]

        client = _make_client(_user_auth("user-a", "team-a"))
        with _patch_prisma(self.prisma):
            resp = client.put("/v1/memory/notes", json={"value": "mine"})

        assert resp.status_code == 200, resp.text
        body = resp.json()
        # Update path kicked in: our value replaced the racer's.
        assert body["value"] == "mine"
        # Only one row exists (the one the racer inserted, now updated).
        assert len(table.rows) == 1

        # Restore the fake's methods.
        table.create = original_create  # type: ignore[assignment]
        table.find_many = original_find_many  # type: ignore[assignment]

    def test_admin_can_set_any_scope(self):
        client = _make_client(_admin_auth())
        with _patch_prisma(self.prisma):
            resp = client.post(
                "/v1/memory",
                json={
                    "key": "notes",
                    "value": "x",
                    "user_id": "some-user",
                    "team_id": "some-team",
                },
            )
        assert resp.status_code == 200
        body = resp.json()
        assert body["user_id"] == "some-user"
        assert body["team_id"] == "some-team"

    def test_list_memory_scoped_to_caller(self):
        table = self.prisma.db.litellm_memorytable
        table.rows.extend(
            [
                _make_row(memory_id="m1", key="a", user_id="user-a", team_id=None),
                _make_row(memory_id="m2", key="b", user_id="user-b", team_id=None),
                _make_row(memory_id="m3", key="c", user_id=None, team_id="team-a"),
            ]
        )
        client = _make_client(_user_auth("user-a", "team-a"))
        with _patch_prisma(self.prisma):
            resp = client.get("/v1/memory")
        assert resp.status_code == 200
        body = resp.json()
        keys = {m["key"] for m in body["memories"]}
        assert keys == {"a", "c"}
        assert body["total"] == 2

    def test_list_memory_key_prefix_filter(self):
        """key_prefix should do a prefix match (Redis-style namespace scan)."""
        table = self.prisma.db.litellm_memorytable
        table.rows.extend(
            [
                _make_row(memory_id="m1", key="user:profile", user_id="user-a", team_id=None),
                _make_row(memory_id="m2", key="user:prefs", user_id="user-a", team_id=None),
                _make_row(
                    memory_id="m3",
                    key="project:context",
                    user_id="user-a",
                    team_id=None,
                ),
            ]
        )
        client = _make_client(_user_auth("user-a", "team-a"))
        with _patch_prisma(self.prisma):
            resp = client.get("/v1/memory?key_prefix=user:")
        assert resp.status_code == 200
        body = resp.json()
        keys = {m["key"] for m in body["memories"]}
        assert keys == {"user:profile", "user:prefs"}
        assert body["total"] == 2

    def test_list_memory_key_prefix_does_not_leak_across_scopes(self):
        """
        Even if a prefix would match another user's keys, the visibility
        filter must still scope results to the caller.
        """
        table = self.prisma.db.litellm_memorytable
        table.rows.extend(
            [
                # Caller's own "user:*" rows — should be visible.
                _make_row(memory_id="m1", key="user:profile", user_id="user-a", team_id=None),
                # Another user's "user:*" rows — must NOT leak.
                _make_row(memory_id="m2", key="user:secret", user_id="user-b", team_id=None),
                _make_row(memory_id="m3", key="user:token", user_id="user-b", team_id=None),
            ]
        )
        client = _make_client(_user_auth("user-a", "team-a"))
        with _patch_prisma(self.prisma):
            resp = client.get("/v1/memory?key_prefix=user:")
        assert resp.status_code == 200
        body = resp.json()
        keys = {m["key"] for m in body["memories"]}
        assert keys == {"user:profile"}
        assert body["total"] == 1

    def test_list_memory_search_matches_key_prefix_or_memory_id_within_scope(self):
        """
        `search` matches a key prefix OR an exact memory_id, and stays ANDed
        with the visibility filter so a pasted foreign id cannot leak a row.
        """
        table = self.prisma.db.litellm_memorytable
        table.rows.extend(
            [
                _make_row(memory_id="mem-own", key="user:profile", user_id="user-a", team_id=None),
                _make_row(memory_id="mem-target", key="project:context", user_id="user-a", team_id=None),
                _make_row(memory_id="mem-foreign", key="user:secret", user_id="user-b", team_id=None),
            ]
        )
        client = _make_client(_user_auth("user-a", "team-a"))
        with _patch_prisma(self.prisma):
            by_id = client.get("/v1/memory?search=mem-target")
            by_prefix = client.get("/v1/memory?search=user:")
            foreign_id = client.get("/v1/memory?search=mem-foreign")

        assert by_id.status_code == 200, by_id.text
        assert [m["memory_id"] for m in by_id.json()["memories"]] == ["mem-target"]
        assert by_id.json()["total"] == 1

        assert by_prefix.status_code == 200, by_prefix.text
        assert {m["key"] for m in by_prefix.json()["memories"]} == {"user:profile"}
        assert by_prefix.json()["total"] == 1

        assert foreign_id.status_code == 200, foreign_id.text
        assert foreign_id.json()["memories"] == []
        assert foreign_id.json()["total"] == 0

    def test_list_memory_search_by_memory_id_for_admin_sees_any_scope(self):
        """Admins have no visibility filter, so an id search returns the row whoever owns it."""
        table = self.prisma.db.litellm_memorytable
        table.rows.extend(
            [
                _make_row(memory_id="mem-a", key="a", user_id="user-a", team_id=None),
                _make_row(memory_id="mem-b", key="b", user_id="user-b", team_id=None),
            ]
        )
        client = _make_client(_admin_auth())
        with _patch_prisma(self.prisma):
            resp = client.get("/v1/memory?search=mem-b")
        assert resp.status_code == 200, resp.text
        assert [m["memory_id"] for m in resp.json()["memories"]] == ["mem-b"]
        assert resp.json()["total"] == 1

    def test_list_memory_search_wins_over_key_prefix(self):
        """When both are sent, `search` decides the match and `key_prefix` is ignored."""
        table = self.prisma.db.litellm_memorytable
        table.rows.extend(
            [
                _make_row(memory_id="mem-own", key="user:profile", user_id="user-a", team_id=None),
                _make_row(memory_id="mem-target", key="project:context", user_id="user-a", team_id=None),
            ]
        )
        client = _make_client(_user_auth("user-a", "team-a"))
        with _patch_prisma(self.prisma):
            resp = client.get("/v1/memory?search=mem-target&key_prefix=user:")
        assert resp.status_code == 200, resp.text
        assert [m["memory_id"] for m in resp.json()["memories"]] == ["mem-target"]
        assert resp.json()["total"] == 1

    def test_list_memory_key_prefix_never_matches_memory_id(self):
        """`key_prefix` stays a pure key-prefix match; only `search` consults memory_id."""
        table = self.prisma.db.litellm_memorytable
        table.rows.append(_make_row(memory_id="mem-target", key="project:context", user_id="user-a", team_id=None))
        client = _make_client(_user_auth("user-a", "team-a"))
        with _patch_prisma(self.prisma):
            resp = client.get("/v1/memory?key_prefix=mem-target")
        assert resp.status_code == 200, resp.text
        assert resp.json()["memories"] == []
        assert resp.json()["total"] == 0

    def test_list_memory_key_exact_filter(self):
        """`key` is an exact match, never a prefix."""
        table = self.prisma.db.litellm_memorytable
        table.rows.extend(
            [
                _make_row(memory_id="m1", key="user:profile", user_id="user-a", team_id=None),
                _make_row(memory_id="m2", key="user:profile:archived", user_id="user-a", team_id=None),
            ]
        )
        client = _make_client(_user_auth("user-a", "team-a"))
        with _patch_prisma(self.prisma):
            resp = client.get("/v1/memory?key=user:profile")
        assert resp.status_code == 200, resp.text
        assert [m["memory_id"] for m in resp.json()["memories"]] == ["m1"]
        assert resp.json()["total"] == 1

    def test_list_memory_admin_sees_all(self):
        table = self.prisma.db.litellm_memorytable
        table.rows.extend(
            [
                _make_row(memory_id="m1", key="a", user_id="user-a", team_id=None),
                _make_row(memory_id="m2", key="b", user_id="user-b", team_id=None),
            ]
        )
        client = _make_client(_admin_auth())
        with _patch_prisma(self.prisma):
            resp = client.get("/v1/memory")
        assert resp.status_code == 200
        assert resp.json()["total"] == 2

    def test_get_memory_by_key(self):
        table = self.prisma.db.litellm_memorytable
        table.rows.append(_make_row(memory_id="m1", key="notes", value="hi", user_id="user-a"))
        client = _make_client(_user_auth("user-a", "team-a"))
        with _patch_prisma(self.prisma):
            resp = client.get("/v1/memory/notes")
        assert resp.status_code == 200
        assert resp.json()["value"] == "hi"

    def test_get_memory_not_visible_returns_404(self):
        table = self.prisma.db.litellm_memorytable
        table.rows.append(_make_row(memory_id="m1", key="notes", user_id="user-b", team_id=None))
        client = _make_client(_user_auth("user-a", "team-a"))
        with _patch_prisma(self.prisma):
            resp = client.get("/v1/memory/notes")
        assert resp.status_code == 404

    def test_put_memory_creates_when_missing(self):
        client = _make_client(_user_auth("user-a", "team-a"))
        with _patch_prisma(self.prisma):
            resp = client.put("/v1/memory/notes", json={"value": "new"})
        assert resp.status_code == 200
        assert resp.json()["value"] == "new"
        assert len(self.prisma.db.litellm_memorytable.rows) == 1

    def test_put_memory_updates_existing(self):
        table = self.prisma.db.litellm_memorytable
        table.rows.append(
            _make_row(
                memory_id="m1",
                key="notes",
                value="old",
                user_id="user-a",
                team_id="team-a",
            )
        )
        client = _make_client(_user_auth("user-a", "team-a"))
        with _patch_prisma(self.prisma):
            resp = client.put("/v1/memory/notes", json={"value": "new"})
        assert resp.status_code == 200
        assert resp.json()["value"] == "new"
        assert len(table.rows) == 1

    def test_put_memory_row_deleted_mid_update_returns_404(self):
        """
        A concurrent DELETE landing between the visibility read and the write
        makes Prisma's `update` return None. That must surface the same 404 the
        read path uses, not an AttributeError bubbling out as an unhandled 500.
        """
        table = self.prisma.db.litellm_memorytable
        table.rows.append(
            _make_row(
                memory_id="m1",
                key="notes",
                value="old",
                user_id="user-a",
                team_id="team-a",
            )
        )

        async def vanished(*_args, **_kwargs):
            return None

        original_update = table.update
        table.update = vanished

        client = _make_client(_user_auth("user-a", "team-a"))
        try:
            with _patch_prisma(self.prisma):
                resp = client.put("/v1/memory/notes", json={"value": "new"})
        finally:
            table.update = original_update

        assert resp.status_code == 404, resp.text
        assert resp.json()["detail"] == "Memory with key 'notes' not found"

    def test_put_memory_explicit_null_metadata_clears_field(self):
        """
        prisma-client-python can't write a true SQL NULL to a `Json?` column
        (no `JsonNull`/`DbNull` sentinel — see
        RobertCraigie/prisma-client-py#714). We instead encode an explicit
        `metadata: null` as the JSON literal `null` (Postgres `jsonb 'null'`).
        prisma deserializes that back to Python `None` on read, so from a
        caller's perspective the field is cleared — matching the natural
        expectation of `PUT {"metadata": null}`.
        """
        table = self.prisma.db.litellm_memorytable
        table.rows.append(
            _make_row(
                memory_id="m1",
                key="notes",
                value="v",
                user_id="user-a",
                team_id="team-a",
                metadata={"tag": "old"},
            )
        )
        client = _make_client(_user_auth("user-a", "team-a"))
        with _patch_prisma(self.prisma):
            resp = client.put("/v1/memory/notes", json={"value": "new", "metadata": None})
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["value"] == "new"
        assert body["metadata"] is None
        assert table.rows[0].metadata is None

    def test_put_memory_null_metadata_alone_clears_field(self):
        """
        A payload that ONLY carries `metadata: null` should clear the
        column — the field is effective, not skipped. (Earlier iterations
        of this PR treated explicit-null as a no-op and surfaced 400; we
        now write JSON `null` so the column reads back as None.)
        """
        table = self.prisma.db.litellm_memorytable
        table.rows.append(
            _make_row(
                memory_id="m1",
                key="notes",
                value="v",
                user_id="user-a",
                team_id="team-a",
                metadata={"tag": "old"},
            )
        )
        client = _make_client(_user_auth("user-a", "team-a"))
        with _patch_prisma(self.prisma):
            resp = client.put("/v1/memory/notes", json={"metadata": None})
        assert resp.status_code == 200, resp.text
        assert resp.json()["metadata"] is None
        assert table.rows[0].metadata is None

    def test_put_memory_omitted_metadata_preserves_field(self):
        """PUT without a metadata field should NOT touch the stored metadata."""
        table = self.prisma.db.litellm_memorytable
        table.rows.append(
            _make_row(
                memory_id="m1",
                key="notes",
                value="old",
                user_id="user-a",
                team_id="team-a",
                metadata={"tag": "keep"},
            )
        )
        client = _make_client(_user_auth("user-a", "team-a"))
        with _patch_prisma(self.prisma):
            resp = client.put("/v1/memory/notes", json={"value": "new"})
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert body["value"] == "new"
        assert body["metadata"] == {"tag": "keep"}

    def test_put_memory_empty_body_returns_400(self):
        client = _make_client(_user_auth("user-a", "team-a"))
        with _patch_prisma(self.prisma):
            resp = client.put("/v1/memory/notes", json={})
        assert resp.status_code == 400

    def test_put_memory_teammate_cannot_overwrite_personal_row(self):
        """
        Visibility OR-filter lets a team member SEE a teammate's row, but the
        write-authorization check must prevent them from overwriting it.
        Teammate B should get 403, not silently take over user A's entry.
        """
        table = self.prisma.db.litellm_memorytable
        table.rows.append(
            _make_row(
                memory_id="m1",
                key="user_role",
                value="A's notes",
                user_id="user-a",
                team_id="team-shared",
            )
        )
        # User B is on the same team but a different user_id.
        client = _make_client(_user_auth("user-b", "team-shared"))
        with _patch_prisma(self.prisma):
            resp = client.put("/v1/memory/user_role", json={"value": "B overwrite"})
        assert resp.status_code == 403, resp.text
        # Row is unchanged.
        assert table.rows[0].value == "A's notes"

    def test_delete_memory_teammate_cannot_delete_personal_row(self):
        """Same as above, but for DELETE."""
        table = self.prisma.db.litellm_memorytable
        table.rows.append(
            _make_row(
                memory_id="m1",
                key="user_role",
                value="A's notes",
                user_id="user-a",
                team_id="team-shared",
            )
        )
        client = _make_client(_user_auth("user-b", "team-shared"))
        with _patch_prisma(self.prisma):
            resp = client.delete("/v1/memory/user_role")
        assert resp.status_code == 403, resp.text
        assert len(table.rows) == 1

    def test_put_memory_team_admin_can_modify_pure_team_row(self):
        """
        Pure team row (no user_id stamped) — only team admins (or org admins)
        may modify it, matching the auth pattern in team_endpoints.py.
        """
        table = self.prisma.db.litellm_memorytable
        table.rows.append(
            _make_row(
                memory_id="m1",
                key="team_playbook",
                value="v1",
                user_id=None,
                team_id="team-shared",
            )
        )
        # user-admin is registered as a team admin of team-shared.
        self.prisma.db.litellm_teamtable.teams.append(_make_team("team-shared", admin_user_ids=["user-admin"]))
        client = _make_client(_user_auth("user-admin", "team-shared"))
        with _patch_prisma(self.prisma):
            resp = client.put("/v1/memory/team_playbook", json={"value": "v2"})
        assert resp.status_code == 200, resp.text
        assert table.rows[0].value == "v2"

    def test_put_memory_team_member_cannot_modify_pure_team_row(self):
        """
        Plain team members can READ team rows (visibility OR-filter), but they
        cannot WRITE — only team admins can.
        """
        table = self.prisma.db.litellm_memorytable
        table.rows.append(
            _make_row(
                memory_id="m1",
                key="team_playbook",
                value="v1",
                user_id=None,
                team_id="team-shared",
            )
        )
        # team-shared exists, but user-b is NOT in members_with_roles as admin.
        self.prisma.db.litellm_teamtable.teams.append(_make_team("team-shared", admin_user_ids=["someone-else"]))
        client = _make_client(_user_auth("user-b", "team-shared"))
        with _patch_prisma(self.prisma):
            resp = client.put("/v1/memory/team_playbook", json={"value": "v2"})
        assert resp.status_code == 403, resp.text
        assert table.rows[0].value == "v1"

    def test_delete_memory_team_member_cannot_delete_pure_team_row(self):
        """Same as above, for DELETE."""
        table = self.prisma.db.litellm_memorytable
        table.rows.append(
            _make_row(
                memory_id="m1",
                key="team_playbook",
                user_id=None,
                team_id="team-shared",
            )
        )
        self.prisma.db.litellm_teamtable.teams.append(_make_team("team-shared", admin_user_ids=["user-admin"]))
        client = _make_client(_user_auth("user-b", "team-shared"))
        with _patch_prisma(self.prisma):
            resp = client.delete("/v1/memory/team_playbook")
        assert resp.status_code == 403
        assert len(table.rows) == 1

    def test_admin_can_modify_any_row(self):
        """Admin bypasses write-authorization."""
        table = self.prisma.db.litellm_memorytable
        table.rows.append(
            _make_row(
                memory_id="m1",
                key="user_role",
                value="A's notes",
                user_id="user-a",
                team_id="team-shared",
            )
        )
        client = _make_client(_admin_auth())
        with _patch_prisma(self.prisma):
            resp = client.put("/v1/memory/user_role", json={"value": "admin override"})
        assert resp.status_code == 200, resp.text
        assert table.rows[0].value == "admin override"

    def test_internal_error_does_not_leak_db_details(self):
        """
        500 responses must not echo Prisma internals (table names, columns,
        connection strings) back to the caller.
        """
        table = self.prisma.db.litellm_memorytable

        async def boom(*_args, **_kwargs):
            raise Exception(
                "PrismaClientKnownRequestError: column "
                '"LiteLLM_MemoryTable.value" does not exist '
                "on host db.internal:5432"
            )

        original_create = table.create
        table.create = boom  # type: ignore[assignment]

        client = _make_client(_user_auth("user-a", "team-a"))
        with _patch_prisma(self.prisma):
            resp = client.post("/v1/memory", json={"key": "x", "value": "y"})

        table.create = original_create  # type: ignore[assignment]

        assert resp.status_code == 500
        body_text = resp.text
        for leak in ("LiteLLM_MemoryTable", "db.internal", "PrismaClient"):
            assert leak not in body_text, f"Leaked '{leak}' in 500 response: {body_text}"

    def test_delete_memory(self):
        table = self.prisma.db.litellm_memorytable
        table.rows.append(_make_row(memory_id="m1", key="notes", user_id="user-a", team_id="team-a"))
        client = _make_client(_user_auth("user-a", "team-a"))
        with _patch_prisma(self.prisma):
            resp = client.delete("/v1/memory/notes")
        assert resp.status_code == 200
        assert resp.json() == {"key": "notes", "deleted": True}
        assert table.rows == []

    def test_delete_memory_not_visible_returns_404(self):
        table = self.prisma.db.litellm_memorytable
        table.rows.append(_make_row(memory_id="m1", key="notes", user_id="user-b", team_id=None))
        client = _make_client(_user_auth("user-a", "team-a"))
        with _patch_prisma(self.prisma):
            resp = client.delete("/v1/memory/notes")
        assert resp.status_code == 404

    def test_delete_memory_row_deleted_mid_delete_returns_404(self):
        table = self.prisma.db.litellm_memorytable
        table.rows.append(_make_row(memory_id="m1", key="notes", user_id="user-a", team_id="team-a"))

        async def vanished(*_args, **_kwargs):
            return None

        original_delete = table.delete
        table.delete = vanished

        client = _make_client(_user_auth("user-a", "team-a"))
        try:
            with _patch_prisma(self.prisma):
                resp = client.delete("/v1/memory/notes")
        finally:
            table.delete = original_delete

        assert resp.status_code == 404, resp.text
        assert resp.json()["detail"] == "Memory with key 'notes' not found"

    def test_visibility_filter_unscoped_for_admin_viewer(self):
        """
        proxy_admin_viewer reads with the same unscoped filter as proxy_admin;
        every other role stays row-restricted.
        """
        assert _visibility_filter(_admin_viewer_auth()) is None
        assert _visibility_filter(_user_auth("user-a", "team-a")) is not None

    def test_list_memory_admin_viewer_sees_all(self):
        """Read parity end-to-end: the viewer's own user_id/team_id must not filter the list."""
        table = self.prisma.db.litellm_memorytable
        table.rows.extend(
            [
                _make_row(memory_id="m1", key="a", user_id="user-a", team_id=None),
                _make_row(memory_id="m2", key="b", user_id="user-b", team_id="team-b"),
            ]
        )
        client = _make_client(_admin_viewer_auth())
        with _patch_prisma(self.prisma):
            resp = client.get("/v1/memory")
        assert resp.status_code == 200, resp.text
        body = resp.json()
        assert {m["key"] for m in body["memories"]} == {"a", "b"}
        assert body["total"] == 2

    def test_put_memory_admin_viewer_cannot_overwrite_foreign_row(self):
        """
        Read parity must not become write parity: the viewer now SEES this row
        (403, not 404) but `_assert_write_access` still refuses the write.
        """
        table = self.prisma.db.litellm_memorytable
        table.rows.append(
            _make_row(
                memory_id="m1",
                key="user_role",
                value="A's notes",
                user_id="user-a",
                team_id="team-a",
            )
        )
        client = _make_client(_admin_viewer_auth())
        with _patch_prisma(self.prisma):
            resp = client.put("/v1/memory/user_role", json={"value": "viewer overwrite"})
        assert resp.status_code == 403, resp.text
        assert table.rows[0].value == "A's notes"

    def test_delete_memory_admin_viewer_cannot_delete_foreign_row(self):
        """Same write gate as the PUT case, for DELETE."""
        table = self.prisma.db.litellm_memorytable
        table.rows.append(
            _make_row(
                memory_id="m1",
                key="user_role",
                value="A's notes",
                user_id="user-a",
                team_id="team-a",
            )
        )
        client = _make_client(_admin_viewer_auth())
        with _patch_prisma(self.prisma):
            resp = client.delete("/v1/memory/user_role")
        assert resp.status_code == 403, resp.text
        assert len(table.rows) == 1

    def test_unrelated_owners_can_reuse_key_while_same_owner_gets_409(self):
        client_a = _make_client(_user_auth(user_id="user-a", team_id="team-a"))
        client_b = _make_client(_user_auth(user_id="user-b", team_id="team-b"))
        with _patch_prisma(self.prisma):
            first = client_a.post("/v1/memory", json={"key": "shared_key", "value": "val-a"})
            second = client_b.post("/v1/memory", json={"key": "shared_key", "value": "val-b"})
            dup = client_a.post("/v1/memory", json={"key": "shared_key", "value": "val-a-dup"})
            read_a = client_a.get("/v1/memory/shared_key")
            read_b = client_b.get("/v1/memory/shared_key")
        assert first.status_code == 200, first.text
        assert second.status_code == 200, second.text
        assert dup.status_code == 409, dup.text
        assert read_a.json()["value"] == "val-a"
        assert read_b.json()["value"] == "val-b"

    def test_admin_lookup_returns_409_when_multiple_tenants_share_key(self):
        table = self.prisma.db.litellm_memorytable
        table.rows.append(_make_row(memory_id="m1", key="shared_key", value="A", user_id="user-a", team_id="team-a"))
        table.rows.append(_make_row(memory_id="m2", key="shared_key", value="B", user_id="user-b", team_id="team-b"))
        admin_client = _make_client(_admin_auth())
        with _patch_prisma(self.prisma):
            get_resp = admin_client.get("/v1/memory/shared_key")
            put_resp = admin_client.put("/v1/memory/shared_key", json={"value": "C"})
            del_resp = admin_client.delete("/v1/memory/shared_key")
        assert get_resp.status_code == 409, get_resp.text
        assert put_resp.status_code == 409, put_resp.text
        assert del_resp.status_code == 409, del_resp.text
        assert [r.value for r in table.rows] == ["A", "B"]

    def test_caller_owned_memory_wins_over_teammate_row_with_same_key(self):
        table = self.prisma.db.litellm_memorytable
        table.rows.append(
            _make_row(memory_id="m1", key="pref", value="teammate", user_id="user-b", team_id="team-shared")
        )
        table.rows.append(_make_row(memory_id="m2", key="pref", value="mine", user_id="user-a", team_id="team-other"))
        client_a = _make_client(_user_auth(user_id="user-a", team_id="team-shared"))
        with _patch_prisma(self.prisma):
            resp = client_a.get("/v1/memory/pref")
        assert resp.status_code == 200, resp.text
        assert resp.json()["value"] == "mine"
