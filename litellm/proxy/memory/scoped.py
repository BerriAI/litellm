"""/v1/memory content operations shared by REST and the native MCP tools."""

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Final, Literal, TypeAlias

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, TypeAdapter

import litellm
from litellm._uuid import uuid
from litellm.proxy._types import UserAPIKeyAuth
from litellm.proxy.common_utils.semantic_text_index import Embedder, router_embedder
from litellm.proxy.db.db_span import db_span
from litellm.proxy.memory.search import embed, pg_vector, s3, space_tag
from litellm.types.memory_management import LiteLLM_MemoryRow, MemoryDeleteResponse

if TYPE_CHECKING:
    from litellm.proxy.db.prisma_client import PrismaWrapper

MEMORY_PROOF_HEADER: Final = "x-litellm-memory-proof"
Scope: TypeAlias = Literal["personal", "team", "org", "agent"]


class EditMemory(BaseModel, frozen=True, extra="forbid"):
    content: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]


class SaveMemory(EditMemory, frozen=True):
    scope: Scope | None = None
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


_SPACE_LIST: Final = TypeAdapter(tuple[MemorySpace, ...])

# Check membership in the statement that reads or modifies the row, even for cached keys and JWTs.
_SPACES: Final = """
WITH caller AS (
    SELECT $1::text AS user_id, $2::text AS agent_id, $3::text AS team_id, $4::text AS agent_space
    WHERE $2::text IS NULL OR $5::boolean OR EXISTS (
        SELECT 1 FROM "LiteLLM_AgentsTable" WHERE agent_id=$2 AND enabled
    )
), teams AS (
    SELECT t.team_id, t.team_alias, t.organization_id,
           t.members_with_roles @> jsonb_build_array(jsonb_build_object('user_id',u.user_id,'role','admin')) AS admin
    FROM caller c JOIN "LiteLLM_UserTable" u USING(user_id)
    JOIN "LiteLLM_TeamTable" t ON t.team_id=ANY(u.teams)
    WHERE (c.agent_space IS NULL OR t.team_id=c.team_id) AND NOT t.blocked
      AND t.members_with_roles @> jsonb_build_array(jsonb_build_object('user_id',u.user_id))
), spaces(scope, scope_id, name, admin) AS (
    SELECT 'personal', user_id, 'Personal', true FROM caller JOIN "LiteLLM_UserTable" USING(user_id)
    WHERE agent_space IS NULL
    UNION ALL
    SELECT 'agent', agent_space, 'Agent', true FROM caller
    WHERE agent_space IS NOT NULL AND (team_id IS NULL OR EXISTS (SELECT 1 FROM teams))
      AND (agent_id IS NOT NULL OR EXISTS (SELECT 1 FROM "LiteLLM_UserTable" u WHERE u.user_id=caller.user_id))
    UNION ALL
    SELECT 'team', team_id, coalesce(team_alias,team_id), admin FROM teams
    UNION ALL
    SELECT 'org', m.organization_id, o.organization_alias, coalesce(m.user_role='org_admin',false)
    FROM caller c JOIN "LiteLLM_OrganizationMembership" m USING(user_id)
    JOIN "LiteLLM_OrganizationTable" o USING(organization_id)
    WHERE c.agent_space IS NULL OR m.organization_id IN (SELECT organization_id FROM teams)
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


_SEARCH: Final = (
    _VISIBLE
    + """
, candidates AS NOT MATERIALIZED (
    SELECT * FROM visible WHERE ($6::text IS NULL OR scope=$6) AND ($7::text IS NULL OR scope_id=$7)
), words AS (
    SELECT memory_id, ts_rank_cd(to_tsvector('english',value),q) AS score
    FROM candidates, plainto_tsquery('english',$8) q
    WHERE $8<>'' AND to_tsvector('english',value) @@ q
    ORDER BY score DESC, memory_id LIMIT 20
), nearest AS (
    SELECT memory_id, (SELECT sum(x*y) FROM unnest(embedding,$9::text::float8[]) AS pair(x,y)) AS score
    FROM candidates WHERE embedding_model=$10 AND cardinality(embedding)=cardinality($9::text::float8[])
    UNION ALL
    SELECT c.memory_id, -hit.value::float8 FROM jsonb_each_text($11::text::jsonb) hit JOIN candidates c ON c.vector_key=hit.key
    ORDER BY score DESC, memory_id LIMIT 20
), ranks AS (
    SELECT memory_id, rank() OVER (ORDER BY score DESC) AS position FROM words
    UNION ALL SELECT memory_id, rank() OVER (ORDER BY score DESC) FROM nearest
    UNION ALL SELECT memory_id, 1 FROM candidates WHERE $8=''
), scores AS (
    SELECT memory_id, sum(1.0/(60+position)) AS score FROM ranks GROUP BY memory_id
), page AS (
    SELECT """
    + _FIELDS
    + """, score FROM candidates JOIN scores USING(memory_id)
    ORDER BY score DESC, updated_at DESC, memory_id LIMIT $12 OFFSET $13
)
SELECT page.*, totals.total, totals.spaces FROM (
    SELECT count(*) AS total,
           (SELECT jsonb_agg(jsonb_build_object('scope', scope, 'scope_id', scope_id, 'name', name)
                             ORDER BY scope,name) FROM spaces) AS spaces
    FROM scores
) totals
LEFT JOIN page ON true ORDER BY score DESC, updated_at DESC, memory_id
"""
)


_INSERT: Final = (
    _SPACES
    + """
INSERT INTO "LiteLLM_MemoryTable" (memory_id, key, value, scope, scope_id, created_by, updated_by, updated_at, embedding_model, embedding, vector_key)
SELECT $6, 'fact/' || $6, $7, scope, scope_id, coalesce($1,$2), coalesce($1,$2), NOW() AT TIME ZONE 'UTC', $10, $11::text::float8[], $12
FROM spaces WHERE scope=$8 AND scope_id=$9 RETURNING NULL::text AS old_vector
"""
)
_UPDATE: Final = (
    _VISIBLE
    + """
UPDATE "LiteLLM_MemoryTable" m SET value=$7, updated_by=coalesce($1,$2), updated_at=NOW() AT TIME ZONE 'UTC',
    embedding_model=$10, embedding=$11::text::float8[], vector_key=$12
FROM visible v WHERE m.memory_id=v.memory_id AND v.memory_id=$6 AND v.scope=$8 AND v.scope_id=$9 AND v.can_edit
  AND m.vector_key IS NOT DISTINCT FROM v.vector_key
RETURNING v.vector_key AS old_vector
"""
)
_DELETE: Final = (
    _VISIBLE
    + """
DELETE FROM "LiteLLM_MemoryTable" m USING visible v
WHERE m.memory_id=v.memory_id AND v.key=$6 AND v.can_edit RETURNING m.vector_key
"""
)


def has_identity(auth: UserAPIKeyAuth) -> bool:
    if auth.agent_id is None:
        return bool(auth.authenticated_user_id)
    if auth.managed_agent_policy is not None:
        return auth.managed_agent_policy.agent_id == auth.agent_id
    return bool(auth.authenticated_user_id and auth.jwt_agent_id == auth.agent_id)


async def _app_space(auth: UserAPIKeyAuth, headers: Mapping[str, str], method: str, path: str) -> str | None:
    from litellm.proxy import proxy_server
    from litellm.proxy.auth.auth_utils import bearer_credential
    from litellm.proxy.mcp_server.gateway_dcr_flow import require_client_thumbprint

    signed: Final = headers.get(MEMORY_PROOF_HEADER)
    if signed is None:
        return None
    token: Final = headers.get("x-litellm-api-key") or bearer_credential(headers.get("authorization", ""))
    if not token or auth.agent_id is not None:
        raise HTTPException(403, "Memory proofs require a user credential.")
    thumbprint: Final = await require_client_thumbprint(
        signed, method=method, url=f"urn:litellm:{path}", access_token=token, cache=proxy_server.mcp_state_cache
    )
    return f"app:{thumbprint}"


async def store_for(auth: UserAPIKeyAuth, headers: Mapping[str, str], method: str, path: str) -> "MemoryStore":
    from litellm.proxy import proxy_server
    from litellm.proxy.agent_endpoints.agent_registry import global_agent_registry

    if not litellm.beta_memory_features_enabled or not has_identity(auth):
        raise HTTPException(403, "Content search requires a gateway user or an authenticated agent.")
    if proxy_server.prisma_client is None:
        raise HTTPException(503, "Memory requires a database.")
    configured: Final = bool(auth.jwt_agent_id and global_agent_registry.is_config_agent(auth.jwt_agent_id))
    if auth.agent_id and auth.managed_agent_policy is None:
        from litellm.proxy.agent_endpoints.auth.agent_permission_handler import verified_human_agent_grants

        if auth.agent_id not in await verified_human_agent_grants(auth.authenticated_user_id, auth.team_id):
            raise HTTPException(403, "The user does not have access to this agent.")
        if configured:
            agent: Final = global_agent_registry.get_agent_by_id(auth.agent_id)
            if agent is None or not agent.enabled:
                raise HTTPException(403, "Agent memory is unavailable.")
    caller: Final = auth.model_copy(update={"user_id": auth.authenticated_user_id})
    model: Final = litellm.memory_embedding_model
    router: Final = proxy_server.llm_router
    return MemoryStore(
        db=proxy_server.prisma_client.writer_db,
        user_id=auth.authenticated_user_id,
        agent_id=auth.agent_id,
        app_space=await _app_space(auth, headers, method, path),
        config_agent=configured,
        team_id=auth.team_id,
        encode=router_embedder(router, model, caller, proxy_server.proxy_logging_obj) if model and router else None,
    )


@dataclass(frozen=True, slots=True)
class MemoryStore:
    db: "PrismaWrapper"
    user_id: str | None
    agent_id: str | None
    config_agent: bool
    team_id: str | None
    encode: Embedder | None
    app_space: str | None = None

    @property
    def _caller(self) -> tuple[str | bool | None, ...]:
        # A shared agent remembers across users of one team. Without a team, keep each user's runs separate.
        context: Final = ("team", self.team_id) if self.team_id else ("user", self.user_id)
        space: Final = (
            hashlib.sha256(json.dumps((self.agent_id, *context)).encode()).hexdigest()
            if self.agent_id
            else self.app_space
        )
        return self.user_id, self.agent_id, self.team_id, space, self.config_agent

    async def spaces(self) -> tuple[MemorySpace, ...]:
        rows: Final = await self.db.query_raw(_SPACES + "SELECT * FROM spaces ORDER BY scope,name", *self._caller)
        return tuple(MemorySpace.model_validate(row) for row in rows)

    async def get(self, key: str) -> MemoryFact | None:
        if not key.startswith("fact/"):
            return None
        async with db_span("find_unique", "LiteLLM_MemoryTable"):
            row: Final = await self.db.query_first(
                _VISIBLE + "SELECT " + _FIELDS + " FROM visible WHERE key=$6", *self._caller, key
            )
        return MemoryFact.model_validate(row) if row else None

    # Reciprocal rank fusion gives keyword and cosine rankings equal weight without comparing their raw scores.
    async def search(self, request: SearchMemory) -> MemorySearchResponse:
        query: Final = request.query.strip()
        vector: Final = await embed(query, self.encode)
        remote: Final = bool(vector and litellm.memory_s3_vector_index)
        allowed: Final = await self.spaces() if remote else ()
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
            rows: Final = await self.db.query_raw(
                _SEARCH,
                *self._caller,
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
            spaces=_SPACE_LIST.validate_python(rows[0]["spaces"] or ()),
        )

    async def _destination(self, request: EditMemory, memory_id: str) -> MemorySpace | MemoryFact:
        if isinstance(request, SaveMemory):
            scope: Final = request.scope or ("agent" if self.agent_id or self.app_space else "personal")
            options: Final = [
                s for s in await self.spaces() if s.scope == scope and request.scope_id in (None, s.scope_id)
            ]
            if len(options) != 1:
                raise HTTPException(403, "Choose one scope_id from the spaces returned by search.")
            return options[0]
        previous: Final = await self.get("fact/" + memory_id)
        if not previous or not previous.can_edit:
            raise HTTPException(404, "Memory not found or not editable.")
        return previous

    async def save(self, request: EditMemory, memory_id: str) -> MemoryFact:
        destination: Final = await self._destination(request, memory_id)
        scope, scope_id = destination.scope, destination.scope_id
        vector: Final = await embed(request.content, self.encode)
        remote: Final = bool(vector and litellm.memory_s3_vector_index)
        key: Final = str(uuid.uuid4()) if remote else None
        indexed: Final = (
            await s3(
                "PutVectors",
                {
                    "vectors": [
                        {"key": key, "data": {"float32": vector}, "metadata": {"space": space_tag(scope, scope_id)}}
                    ]
                },
            )
            if key
            else None
        )
        try:
            async with db_span(
                "upsert", "LiteLLM_MemoryTable", "insert" if isinstance(request, SaveMemory) else "update"
            ):
                result: Final = await self.db.query_first(
                    _INSERT if isinstance(request, SaveMemory) else _UPDATE,
                    *self._caller,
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

    async def delete(self, key: str) -> MemoryDeleteResponse:
        async with db_span("delete", "LiteLLM_MemoryTable"):
            row: Final = await self.db.query_first(_DELETE, *self._caller, key)
        if not row:
            raise HTTPException(404, "Memory not found or not editable.")
        if row.get("vector_key"):
            await s3("DeleteVectors", {"keys": [row["vector_key"]]})
        return MemoryDeleteResponse(key=key, deleted=True)
