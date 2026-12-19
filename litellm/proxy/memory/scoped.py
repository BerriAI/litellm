import asyncio
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Annotated, Final, Literal, Protocol, TypeAlias

from fastapi import HTTPException
from openai import OpenAIError
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, TypeAdapter

import litellm
from litellm._uuid import uuid
from litellm.exceptions import BudgetExceededError
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.common_utils.semantic_text_index import Embedder, Vector, router_embedder
from litellm.proxy.memory.s3_vectors import S3Index, space_tag

Scope: TypeAlias = Literal["personal", "team", "org"]
Content: TypeAlias = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]
Identifier: TypeAlias = Annotated[str, StringConstraints(min_length=1, max_length=256)]


class Database(Protocol):
    async def query_raw(self, query: str, *args: object) -> Sequence[Mapping[str, object]]: ...


class Request(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Remember(Request):
    content: Content
    scope: Scope = "personal"
    scope_id: Identifier | None = Field(
        default=None, description="Required for multiple teams or organizations. Use search to list destinations."
    )


class Search(Request):
    query: str = Field(default="", max_length=300)
    scope: Literal["all", "personal", "team", "org"] = Field(
        default="all", description="Use all unless the user explicitly limits the search."
    )
    semantic: bool = Field(default=True, description="Include related meanings when embeddings are configured.")
    scope_id: Identifier | None = None
    offset: int = Field(default=0, ge=0, le=2147483647)
    limit: int = Field(default=20, ge=1, le=500)


class Forget(Request):
    id: Identifier


class Update(Request):
    id: Identifier
    content: Content


class Space(BaseModel, frozen=True):
    scope: Scope
    scope_id: str
    name: str


class Fact(Space, frozen=True):
    id: str
    content: str
    updated_at: datetime
    can_edit: bool


class Page(BaseModel, frozen=True):
    spaces: tuple[Space, ...]
    entries: tuple[Fact, ...]
    next_offset: int | None
    total: int


class Refused(BaseModel, frozen=True):
    error: str


# Legacy rows have no scope. Keep legacy user_id/team_id empty on scoped writes so
# older workers cannot apply their user OR team visibility rule during rollout.
_SPACES: Final = """
WITH caller AS (
    SELECT user_id, teams FROM "LiteLLM_UserTable" WHERE user_id = $1
), spaces(scope, scope_id, name, admin) AS (
    SELECT 'personal', user_id, 'Personal', true FROM caller
    UNION ALL
    SELECT 'team', t.team_id, COALESCE(t.team_alias,t.team_id),
           t.members_with_roles @> jsonb_build_array(jsonb_build_object('user_id',c.user_id,'role','admin'))
    FROM caller c JOIN "LiteLLM_TeamTable" t ON t.team_id = ANY(c.teams)
    WHERE NOT t.blocked AND t.members_with_roles @> jsonb_build_array(jsonb_build_object('user_id',c.user_id))
    UNION ALL
    SELECT 'org', m.organization_id, o.organization_alias, COALESCE(m.user_role='org_admin',false)
    FROM caller c JOIN "LiteLLM_OrganizationMembership" m USING(user_id)
    JOIN "LiteLLM_OrganizationTable" o USING(organization_id)
)
"""

_SEARCH: Final = (
    _SPACES
    + """
, visible AS NOT MATERIALIZED (
    SELECT m.memory_id AS id, m.value AS content, s.scope, s.scope_id, s.name,
           m.updated_at AT TIME ZONE 'UTC' AS updated_at, s.admin OR m.created_by=$1 AS can_edit,
           m.embedding, m.embedding_model, m.vector_key
    FROM spaces s JOIN "LiteLLM_MemoryTable" m USING(scope, scope_id)
    WHERE m.scope IS NOT NULL AND ($2='all' OR s.scope=$2) AND ($3::text IS NULL OR s.scope_id=$3)
), keywords AS (
    SELECT id, ts_rank_cd(to_tsvector('english', content), q) AS score
    FROM visible, plainto_tsquery('english', $4) q
    WHERE $4 <> '' AND to_tsvector('english', content) @@ q
    ORDER BY score DESC, updated_at DESC, id LIMIT 20
), vectors AS (
    SELECT id, (SELECT sum(x*y) FROM unnest(embedding, $8::text::float8[]) AS pair(x,y)) AS score
    FROM visible
    WHERE $7::text IS NOT NULL AND embedding_model=$7 AND cardinality(embedding)=cardinality($8::text::float8[])
    UNION ALL
    SELECT v.id, hit.value::float8 FROM jsonb_each_text($9::text::jsonb) hit
    JOIN visible v ON v.vector_key=hit.key
    ORDER BY score DESC, id LIMIT 20
), ranks AS (
    SELECT id, rank() OVER (ORDER BY score DESC) AS position FROM keywords
    UNION ALL
    SELECT id, rank() OVER (ORDER BY score DESC) FROM vectors
    UNION ALL
    SELECT id, 1 FROM visible WHERE $4 = ''
), ranked AS (
    SELECT id, sum(1.0 / (60 + position)) AS score FROM ranks GROUP BY id
), page AS (
    SELECT id, content, scope, scope_id, name, updated_at, can_edit, score
    FROM ranked JOIN visible USING(id)
    ORDER BY score DESC, updated_at DESC, id LIMIT $5 OFFSET $6
)
SELECT page.*, totals.total FROM (SELECT count(*) AS total FROM ranked) totals
LEFT JOIN page ON true ORDER BY score DESC, updated_at DESC, id
"""
)

_INSERT: Final = (
    _SPACES
    + """
INSERT INTO "LiteLLM_MemoryTable" (memory_id, key, value, scope, scope_id, created_by, updated_by, updated_at, embedding_model, embedding, vector_key)
SELECT $2, 'fact/' || $2, $3, scope, scope_id, $1, $1, NOW() AT TIME ZONE 'UTC', $6, $7::text::float8[], $8
FROM spaces WHERE scope=$4 AND scope_id=$5 RETURNING memory_id
"""
)
_EDITABLE: Final = """
 WHERE m.memory_id=$2 AND m.scope=s.scope AND m.scope_id=s.scope_id AND (m.created_by=$1 OR s.admin)
"""
_FOR_EDIT: Final = (
    _SPACES
    + """
SELECT s.scope, s.scope_id, s.name FROM "LiteLLM_MemoryTable" m, spaces s
"""
    + _EDITABLE
)
_UPDATE: Final = (
    _SPACES
    + """
, prior AS (
    SELECT m.memory_id, m.vector_key FROM "LiteLLM_MemoryTable" m, spaces s
"""
    + _EDITABLE
    + """
    FOR UPDATE OF m
)
UPDATE "LiteLLM_MemoryTable" m SET value=$3, updated_by=$1, updated_at=NOW() AT TIME ZONE 'UTC',
       embedding_model=$4, embedding=$5::text::float8[], vector_key=$6
FROM prior WHERE m.memory_id=prior.memory_id RETURNING prior.vector_key
"""
)
_DELETE: Final = _SPACES + 'DELETE FROM "LiteLLM_MemoryTable" m USING spaces s' + _EDITABLE + " RETURNING m.vector_key"


def destination(request: Remember, spaces: tuple[Space, ...]) -> Space | Refused:
    options: Final = tuple(
        s for s in spaces if s.scope == request.scope and (request.scope_id is None or s.scope_id == request.scope_id)
    )
    if len(options) == 1:
        return options[0]
    if not options:
        return Refused(error="No matching membership. Search memory for available scopes.")
    return Refused(error="Multiple memberships. Search memory for spaces and ask the user which one to use.")


@dataclass(frozen=True, slots=True)
class SemanticSearch:
    model: str
    embed: Embedder

    async def vector(self, text: str) -> Vector:
        try:
            (values,) = await asyncio.wait_for(self.embed((text,)), timeout=4)
            norm: Final = math.hypot(*values)
            if norm and math.isfinite(norm):
                return tuple(x / norm for x in values)
        except (TimeoutError, HTTPException, OpenAIError, BudgetExceededError, ValueError, OSError):
            # A failed optional embedding must neither lose a save nor retain a stale vector on edit.
            return ()
        return ()


def _local(vector: Vector) -> str:
    return "{" + ",".join(map(str, vector)) + "}"


class Memories:
    def __init__(
        self, db: Database, user_id: str, semantic: SemanticSearch | None = None, index: S3Index | None = None
    ) -> None:
        self.index = index
        self.semantic = semantic
        self.db = db
        self.user_id = user_id

    async def spaces(self) -> tuple[Space, ...]:
        rows: Final = await self.db.query_raw(
            _SPACES + "SELECT * FROM spaces ORDER BY scope, name, scope_id", self.user_id
        )
        return tuple(Space.model_validate(row) for row in rows)

    async def search(self, request: Search) -> Page:
        query: Final = " ".join(request.query.split())
        vector: Final = await self.semantic.vector(query) if self.semantic and query and request.semantic else ()
        model: Final = self.semantic.model if vector and self.semantic else None
        spaces: Final = await self.spaces()
        tags: Final = (
            tuple(
                space_tag(s.scope, s.scope_id, model)
                for s in spaces
                if request.scope in ("all", s.scope) and (not request.scope_id or request.scope_id == s.scope_id)
            )
            if model and self.index
            else ()
        )
        scores: Final = await self.index.query(vector, tags) if self.index and tags else "{}"
        rows: Final = await self.db.query_raw(
            _SEARCH,
            self.user_id,
            request.scope,
            request.scope_id,
            query,
            request.limit,
            request.offset,
            model if not self.index else None,
            _local(vector) if not self.index else "{}",
            scores,
        )
        total: Final = TypeAdapter(int).validate_python(rows[0]["total"]) if rows else 0
        return Page(
            spaces=spaces,
            entries=tuple(Fact.model_validate(row) for row in rows if row["id"] is not None),
            next_offset=request.offset + request.limit if total > request.offset + request.limit else None,
            total=total,
        )

    async def get(self, memory_id: str) -> Fact | None:
        rows: Final = await self.db.query_raw(
            _SPACES
            + """
SELECT m.memory_id AS id, m.value AS content, s.scope, s.scope_id, s.name,
       m.updated_at AT TIME ZONE 'UTC' AS updated_at, s.admin OR m.created_by=$1 AS can_edit
FROM spaces s JOIN "LiteLLM_MemoryTable" m USING(scope, scope_id)
WHERE m.memory_id=$2
""",
            self.user_id,
            memory_id,
        )
        return Fact.model_validate(rows[0]) if rows else None

    async def prepare(self, request: Remember | Update | Forget) -> "Change | Refused":
        if isinstance(request, Remember):
            space: Final = destination(request, await self.spaces())
            if isinstance(space, Refused):
                return space
            return Change(id=str(uuid.uuid4()), action="remembered", space=space)
        rows: Final = await self.db.query_raw(_FOR_EDIT, self.user_id, request.id)
        if not rows:
            return Refused(error="Memory not found or not editable.")
        return Change(
            id=request.id,
            action="updated" if isinstance(request, Update) else "forgotten",
            space=Space.model_validate(rows[0]),
        )

    async def _embedding(self, content: str, space: Space) -> tuple[str | None, str, str | None]:
        if self.semantic is None:
            return None, "{}", None
        vector: Final = await self.semantic.vector(content)
        if not vector:
            return None, "{}", None
        if not self.index:
            return self.semantic.model, _local(vector), None
        key: Final = str(uuid.uuid4())
        tag: Final = space_tag(space.scope, space.scope_id, self.semantic.model)
        if await self.index.put(key, vector, tag):
            return self.semantic.model, "{}", key
        return None, "{}", None

    async def commit(self, request: Remember | Update | Forget, change: "Change") -> bool:
        if not isinstance(request, (Remember, Update)):
            rows: Final = await self.db.query_raw(_DELETE, self.user_id, request.id)
            await self._cleanup(rows)
            return bool(rows)
        embedding: Final = await self._embedding(request.content, change.space)
        try:
            written: Final = (
                await self.db.query_raw(
                    _INSERT,
                    self.user_id,
                    change.id,
                    request.content,
                    change.space.scope,
                    change.space.scope_id,
                    *embedding,
                )
                if isinstance(request, Remember)
                else await self.db.query_raw(_UPDATE, self.user_id, request.id, request.content, *embedding)
            )
        except Exception:
            if self.index and embedding[2]:
                await self.index.delete(embedding[2])
            raise
        if not written and self.index and embedding[2]:
            await self.index.delete(embedding[2])
        await self._cleanup(written)
        return bool(written)

    async def _cleanup(self, rows: Sequence[Mapping[str, object]]) -> None:
        old: Final = rows[0].get("vector_key") if rows else None
        if self.index and isinstance(old, str):
            await self.index.delete(old)


class Change(BaseModel, frozen=True):
    id: str
    action: Literal["remembered", "updated", "forgotten"]
    space: Space


def for_caller(db: Database, key: UserAPIKeyAuth) -> Memories:
    from litellm.proxy import proxy_server

    if not key.user_id:
        raise HTTPException(403, "Scoped knowledge requires a gateway user.")
    model: Final = litellm.memory_embedding_model
    router: Final = proxy_server.llm_router
    semantic: Final = (
        SemanticSearch(model, router_embedder(router, model, key, proxy_server.proxy_logging_obj))
        if model and router is not None
        else None
    )
    index: Final = S3Index(litellm.memory_s3_vector_index) if litellm.memory_s3_vector_index else None
    return Memories(db, key.user_id, semantic, index)
