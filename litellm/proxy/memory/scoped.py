"""/v1/memory content operations shared by REST and the native MCP tools."""

import json
from typing import TYPE_CHECKING, Annotated, Final, Literal, TypeAlias

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

import litellm
from litellm._uuid import uuid
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.db.db_span import db_span
from litellm.proxy.memory.search import embed, pg_vector, s3, space_tag
from litellm.types.memory_management import LiteLLM_MemoryRow, MemoryDeleteResponse

if TYPE_CHECKING:
    from litellm.proxy.db.prisma_client import PrismaWrapper

Scope: TypeAlias = Literal["personal", "team", "org"]


class EditMemory(BaseModel, frozen=True, extra="forbid"):
    content: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]


class SaveMemory(EditMemory, frozen=True):
    scope: Scope = "personal"
    scope_id: str | None = Field(None, min_length=1, max_length=256)


class SearchMemory(BaseModel, frozen=True, extra="forbid"):
    query: str = Field("", max_length=300)
    scope: Scope | None = None
    scope_id: str | None = Field(None, min_length=1, max_length=256)
    page: int = Field(1, ge=1)
    page_size: int = Field(20, ge=1, le=500)


class MemorySpace(BaseModel, frozen=True):
    scope: Scope
    scope_id: str
    name: str


class MemoryFact(LiteLLM_MemoryRow):
    model_config = ConfigDict(frozen=True)
    scope: Scope
    scope_id: str
    can_edit: bool


class MemorySearchResponse(BaseModel, frozen=True):
    memories: tuple[MemoryFact, ...]
    total: int
    spaces: tuple[MemorySpace, ...]


def database(auth: UserAPIKeyAuth) -> "PrismaWrapper":
    from litellm.proxy import proxy_server

    if not litellm.memory_content_search_enabled or not auth.user_id:
        raise HTTPException(403, "Content search requires memory_content_search_enabled and a gateway user.")
    if proxy_server.prisma_client is None:
        raise HTTPException(503, "Memory requires a database.")
    return proxy_server.prisma_client.writer_db


# Check current memberships in the statement that reads or modifies the row, even for cached keys and JWTs.
_SPACES: Final = """
WITH spaces(scope, scope_id, name, admin) AS (
    SELECT 'personal', user_id, 'Personal', true FROM "LiteLLM_UserTable" WHERE user_id=$1
    UNION ALL
    SELECT 'team', t.team_id, coalesce(t.team_alias,t.team_id),
           t.members_with_roles @> jsonb_build_array(jsonb_build_object('user_id',u.user_id,'role','admin'))
    FROM "LiteLLM_UserTable" u JOIN "LiteLLM_TeamTable" t ON t.team_id=ANY(u.teams)
    WHERE u.user_id=$1 AND NOT t.blocked
      AND t.members_with_roles @> jsonb_build_array(jsonb_build_object('user_id',u.user_id))
    UNION ALL
    SELECT 'org', m.organization_id, o.organization_alias, coalesce(m.user_role='org_admin',false)
    FROM "LiteLLM_OrganizationMembership" m JOIN "LiteLLM_OrganizationTable" o USING(organization_id)
    WHERE m.user_id=$1
)
"""
_VISIBLE: Final = (
    _SPACES
    + """
, visible AS NOT MATERIALIZED (
    SELECT m.*, s.admin OR coalesce(m.created_by=$1,false) AS can_edit
    FROM "LiteLLM_MemoryTable" m JOIN spaces s USING(scope,scope_id) WHERE m.scope IS NOT NULL
)
"""
)
_FIELDS: Final = "memory_id, key, value, scope, scope_id, updated_at, can_edit"


async def spaces(auth: UserAPIKeyAuth) -> tuple[MemorySpace, ...]:
    rows: Final = await database(auth).query_raw(_SPACES + "SELECT * FROM spaces ORDER BY scope,name", auth.user_id)
    return tuple(MemorySpace.model_validate(row) for row in rows)


async def get(auth: UserAPIKeyAuth, key: str) -> MemoryFact | None:
    if not litellm.memory_content_search_enabled or not auth.user_id or not key.startswith("fact/"):
        return None
    async with db_span("find_unique", "LiteLLM_MemoryTable"):
        row: Final = await database(auth).query_first(
            _VISIBLE + "SELECT " + _FIELDS + " FROM visible WHERE key=$2", auth.user_id, key
        )
    return MemoryFact.model_validate(row) if row else None


# Reciprocal rank fusion gives keyword and cosine rankings equal weight without comparing their raw scores.
_SEARCH: Final = (
    _VISIBLE
    + """
, candidates AS NOT MATERIALIZED (
    SELECT * FROM visible WHERE ($2::text IS NULL OR scope=$2) AND ($3::text IS NULL OR scope_id=$3)
), words AS (
    SELECT memory_id, ts_rank_cd(to_tsvector('english',value),q) AS score
    FROM candidates, plainto_tsquery('english',$4) q
    WHERE $4<>'' AND to_tsvector('english',value) @@ q
    ORDER BY score DESC, memory_id LIMIT 20
), nearest AS (
    SELECT memory_id, (SELECT sum(x*y) FROM unnest(embedding,$5::text::float8[]) AS pair(x,y)) AS score
    FROM candidates WHERE embedding_model=$6 AND cardinality(embedding)=cardinality($5::text::float8[])
    UNION ALL
    SELECT c.memory_id, -hit.value::float8 FROM jsonb_each_text($7::text::jsonb) hit JOIN candidates c ON c.vector_key=hit.key
    ORDER BY score DESC, memory_id LIMIT 20
), ranks AS (
    SELECT memory_id, rank() OVER (ORDER BY score DESC) AS position FROM words
    UNION ALL SELECT memory_id, rank() OVER (ORDER BY score DESC) FROM nearest
    UNION ALL SELECT memory_id, 1 FROM candidates WHERE $4=''
), scores AS (
    SELECT memory_id, sum(1.0/(60+position)) AS score FROM ranks GROUP BY memory_id
), page AS (
    SELECT """
    + _FIELDS
    + """, score FROM candidates JOIN scores USING(memory_id)
    ORDER BY score DESC, updated_at DESC, memory_id LIMIT $8 OFFSET $9
)
SELECT page.*, totals.total FROM (SELECT count(*) AS total FROM scores) totals
LEFT JOIN page ON true ORDER BY score DESC, updated_at DESC, memory_id
"""
)


async def search(auth: UserAPIKeyAuth, request: SearchMemory) -> MemorySearchResponse:
    allowed: Final = await spaces(auth)
    query: Final = request.query.strip()
    vector: Final = await embed(query, auth)
    remote: Final = bool(vector and litellm.memory_s3_vector_index)
    tags: Final = [
        space_tag(s.scope, s.scope_id)
        for s in allowed
        if request.scope in (None, s.scope) and request.scope_id in (None, s.scope_id)
    ]
    hits: Final = (
        await s3(
            "QueryVectors",
            {
                "queryVector": {"float32": vector},
                "filter": {"space": {"$in": tags}},
                "topK": 20,
                "returnDistance": True,
            },
        )
        if remote and tags
        else None
    )
    async with db_span("find_many", "LiteLLM_MemoryTable"):
        rows: Final = await database(auth).query_raw(
            _SEARCH,
            auth.user_id,
            request.scope,
            request.scope_id,
            query,
            pg_vector(vector if not remote else ()),
            litellm.memory_embedding_model if vector and not remote else None,
            json.dumps({h.key: h.distance for h in hits.vectors} if hits else {}),
            request.page_size,
            (request.page - 1) * request.page_size,
        )
    return MemorySearchResponse(
        memories=tuple(MemoryFact.model_validate(r) for r in rows if r["memory_id"]),
        total=int(str(rows[0]["total"])),
        spaces=allowed,
    )


_INSERT: Final = (
    _SPACES
    + """
INSERT INTO "LiteLLM_MemoryTable" (memory_id, key, value, scope, scope_id, created_by, updated_by, updated_at, embedding_model, embedding, vector_key)
SELECT $2, 'fact/' || $2, $3, scope, scope_id, $1, $1, NOW() AT TIME ZONE 'UTC', $6, $7::text::float8[], $8
FROM spaces WHERE scope=$4 AND scope_id=$5 RETURNING NULL::text AS old_vector
"""
)
_UPDATE: Final = (
    _VISIBLE
    + """
UPDATE "LiteLLM_MemoryTable" m SET value=$3, updated_by=$1, updated_at=NOW() AT TIME ZONE 'UTC',
    embedding_model=$6, embedding=$7::text::float8[], vector_key=$8
FROM visible v WHERE m.memory_id=v.memory_id AND v.memory_id=$2 AND v.scope=$4 AND v.scope_id=$5 AND v.can_edit
  AND m.vector_key IS NOT DISTINCT FROM v.vector_key
RETURNING v.vector_key AS old_vector
"""
)
_DELETE: Final = (
    _VISIBLE
    + """
DELETE FROM "LiteLLM_MemoryTable" m USING visible v
WHERE m.memory_id=v.memory_id AND v.key=$2 AND v.can_edit RETURNING m.vector_key
"""
)


async def _destination(auth: UserAPIKeyAuth, request: EditMemory, memory_id: str) -> MemorySpace | MemoryFact:
    if isinstance(request, SaveMemory):
        options: Final = [
            s for s in await spaces(auth) if s.scope == request.scope and request.scope_id in (None, s.scope_id)
        ]
        if len(options) != 1:
            raise HTTPException(403, "Choose one scope_id from the spaces returned by search.")
        return options[0]
    previous: Final = await get(auth, "fact/" + memory_id)
    if not previous or not previous.can_edit:
        raise HTTPException(404, "Memory not found or not editable.")
    return previous


async def save(auth: UserAPIKeyAuth, request: EditMemory, memory_id: str) -> MemoryFact:
    destination: Final = await _destination(auth, request, memory_id)
    scope, scope_id = destination.scope, destination.scope_id
    vector: Final = await embed(request.content, auth)
    remote: Final = bool(vector and litellm.memory_s3_vector_index)
    key: Final = str(uuid.uuid4()) if remote else None
    indexed: Final = (
        await s3(
            "PutVectors",
            {"vectors": [{"key": key, "data": {"float32": vector}, "metadata": {"space": space_tag(scope, scope_id)}}]},
        )
        if key
        else None
    )
    try:
        async with db_span("upsert", "LiteLLM_MemoryTable", "insert" if isinstance(request, SaveMemory) else "update"):
            result: Final = await database(auth).query_first(
                _INSERT if isinstance(request, SaveMemory) else _UPDATE,
                auth.user_id,
                memory_id,
                request.content,
                scope,
                scope_id,
                litellm.memory_embedding_model if vector and (not remote or indexed) else None,
                pg_vector(vector if not remote else ()),
                key if indexed else None,
            )
        if not result:
            raise HTTPException(409, "Memory or membership changed. Refresh and retry.")
    except Exception:
        if indexed:
            await s3("DeleteVectors", {"keys": [key]})
        raise
    if result.get("old_vector"):
        await s3("DeleteVectors", {"keys": [result["old_vector"]]})
    return MemoryFact(
        memory_id=memory_id,
        key="fact/" + memory_id,
        value=request.content,
        scope=scope,
        scope_id=scope_id,
        can_edit=True,
    )


async def delete(auth: UserAPIKeyAuth, key: str) -> MemoryDeleteResponse:
    async with db_span("delete", "LiteLLM_MemoryTable"):
        row: Final = await database(auth).query_first(_DELETE, auth.user_id, key)
    if not row:
        raise HTTPException(404, "Memory not found or not editable.")
    if row.get("vector_key"):
        await s3("DeleteVectors", {"keys": [row["vector_key"]]})
    return MemoryDeleteResponse(key=key, deleted=True)
